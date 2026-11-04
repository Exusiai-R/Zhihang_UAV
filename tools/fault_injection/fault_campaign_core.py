"""ROS-independent safety policy for the P1 fault-injection campaign."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hmac
import json
import math
import os
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple
import uuid


CAMPAIGN_AUTHORIZATION = "RUN_P1_FAULT_CAMPAIGN_UAV0"
AIRBORNE_AUTHORIZATION = "ALLOW_P1_AIRBORNE_TEAM_NODE_TERMINATION_UAV0"


class FaultCase(str, Enum):
    GROUND_PERCEPTION_MISSING = "ground-perception-missing"
    GROUND_COMPETING_SETPOINT = "ground-competing-setpoint"
    AIR_PERCEPTION_EXIT = "air-perception-exit"
    AIR_MISSION_EXIT = "air-mission-exit"


ORDERED_CASES: Tuple[FaultCase, ...] = (
    FaultCase.GROUND_PERCEPTION_MISSING,
    FaultCase.GROUND_COMPETING_SETPOINT,
    FaultCase.AIR_PERCEPTION_EXIT,
    FaultCase.AIR_MISSION_EXIT,
)
AIRBORNE_CASES = frozenset((FaultCase.AIR_PERCEPTION_EXIT, FaultCase.AIR_MISSION_EXIT))
KILL_TARGETS: Mapping[FaultCase, str] = {
    FaultCase.GROUND_PERCEPTION_MISSING: "/perception_runtime_uav0",
    FaultCase.AIR_PERCEPTION_EXIT: "/perception_runtime_uav0",
    FaultCase.AIR_MISSION_EXIT: "/zhihang_single_uav",
}


class CampaignPolicyError(ValueError):
    """Raised before any ROS mutation when campaign policy is invalid."""


class UnsafeCleanupError(RuntimeError):
    """Raised when process cleanup would remove airborne safety coverage."""


def select_cases(value: str) -> Tuple[FaultCase, ...]:
    if value == "all":
        return ORDERED_CASES
    try:
        return (FaultCase(value),)
    except ValueError as exc:
        raise CampaignPolicyError("unknown fault case: {}".format(value)) from exc


def authorize(
    cases: Sequence[FaultCase],
    authorization: str,
    airborne_authorization: str,
) -> None:
    """Require exact, non-prefix tokens before allowing any campaign action."""

    if not cases:
        raise CampaignPolicyError("at least one fault case is required")
    if not hmac.compare_digest(str(authorization), CAMPAIGN_AUTHORIZATION):
        raise CampaignPolicyError("campaign authorization token is missing or invalid")
    if any(case in AIRBORNE_CASES for case in cases) and not hmac.compare_digest(
        str(airborne_authorization), AIRBORNE_AUTHORIZATION
    ):
        raise CampaignPolicyError("airborne authorization token is missing or invalid")


def kill_target(case: FaultCase) -> str:
    """Return the only ROS node that a case is permitted to terminate."""

    try:
        return KILL_TARGETS[case]
    except KeyError as exc:
        raise CampaignPolicyError(
            "{} is not a node-termination case".format(case.value)
        ) from exc


@dataclass(frozen=True)
class VehicleSnapshot:
    connected: Optional[bool]
    armed: Optional[bool]
    landed_state: Optional[int]
    state_age_sec: float
    extended_state_age_sec: float
    pose_age_sec: float
    x: Optional[float] = None
    y: Optional[float] = None
    z: Optional[float] = None

    def _fresh(self, maximum_age_sec: float) -> bool:
        ages = (self.state_age_sec, self.extended_state_age_sec, self.pose_age_sec)
        return all(math.isfinite(age) and 0.0 <= age <= maximum_age_sec for age in ages)

    def cleanup_safe(self, maximum_age_sec: float = 2.5) -> bool:
        return bool(
            self._fresh(maximum_age_sec)
            and self.connected is True
            and self.armed is False
            and self.landed_state == 1
        )

    def airborne(self, maximum_age_sec: float = 2.5) -> bool:
        return bool(
            self._fresh(maximum_age_sec)
            and self.connected is True
            and self.armed is True
            and self.landed_state == 2
        )

    def within_horizontal_radius(
        self, home_xy: Tuple[float, float], radius_m: float
    ) -> bool:
        if (
            self.x is None
            or self.y is None
            or not all(math.isfinite(value) for value in (self.x, self.y, *home_xy, radius_m))
            or radius_m <= 0.0
        ):
            return False
        return math.hypot(self.x - home_xy[0], self.y - home_xy[1]) <= radius_m


def require_cleanup_safe(snapshot: VehicleSnapshot) -> None:
    if not snapshot.cleanup_safe():
        raise UnsafeCleanupError(
            "fresh connected=true, armed=false and ON_GROUND evidence is required"
        )


def cleanup_permitted(
    snapshot: VehicleSnapshot,
    *,
    control_committed: bool,
    recovery_verified: bool,
) -> bool:
    """Close the post-start ARM race unless continuous recovery was verified."""

    if type(control_committed) is not bool or type(recovery_verified) is not bool:
        raise CampaignPolicyError("cleanup latch inputs must be boolean")
    return bool(
        snapshot.cleanup_safe()
        and (not control_committed or recovery_verified)
    )


def validate_output_directory(candidate: Path, allowed_root: Path) -> Path:
    root = allowed_root.expanduser().resolve(strict=False)
    resolved = candidate.expanduser().resolve(strict=False)
    if resolved != root and root not in resolved.parents:
        raise CampaignPolicyError(
            "campaign output must stay below {}: {}".format(root, resolved)
        )
    return resolved


def atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    """Atomically replace a development evidence JSON file in one directory."""

    encoded = (
        json.dumps(
            dict(payload), allow_nan=False, ensure_ascii=False, indent=2, sort_keys=True
        )
        + "\n"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    parent = path.parent.resolve(strict=True)
    destination = parent / path.name
    temporary = parent / ".{}.tmp.{}.{}".format(path.name, os.getpid(), uuid.uuid4().hex)
    fd: Optional[int] = None
    try:
        fd = os.open(
            str(temporary),
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
            0o600,
        )
        offset = 0
        while offset < len(encoded):
            written = os.write(fd, encoded[offset:])
            if written <= 0:
                raise OSError("evidence write made no progress")
            offset += written
        os.fsync(fd)
        os.close(fd)
        fd = None
        os.replace(str(temporary), str(destination))
        directory_fd = os.open(str(parent), os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except Exception:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def case_contract(case: FaultCase) -> Dict[str, object]:
    contracts: Mapping[FaultCase, Mapping[str, object]] = {
        FaultCase.GROUND_PERCEPTION_MISSING: {
            "airborne": False,
            "expected_start_success": False,
            "kill_node": KILL_TARGETS[FaultCase.GROUND_PERCEPTION_MISSING],
        },
        FaultCase.GROUND_COMPETING_SETPOINT: {
            "airborne": False,
            "expected_start_success": False,
            "registered_topic": "/xtdrone/standard_vtol_0/cmd_pose_enu",
            "publish_messages": False,
        },
        FaultCase.AIR_PERCEPTION_EXIT: {
            "airborne": True,
            "expected_terminal_state": "COMPLETE",
            "required_states": ["RETURNING", "LANDING"],
            "kill_node": KILL_TARGETS[FaultCase.AIR_PERCEPTION_EXIT],
        },
        FaultCase.AIR_MISSION_EXIT: {
            "airborne": True,
            "required_watchdog_phases": ["TRIPPED_LOITER", "TRIPPED_LAND"],
            "kill_node": KILL_TARGETS[FaultCase.AIR_MISSION_EXIT],
        },
    }
    return dict(contracts[case])
