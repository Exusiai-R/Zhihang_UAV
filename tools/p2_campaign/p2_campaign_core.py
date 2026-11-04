"""ROS-independent safety and capacity rules for a P2 evidence campaign."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Optional, Sequence


FLEET_TOKEN = "DISPATCH_STANDARD_VTOL_FLEET_012"
CONTROL_TOKENS = tuple("ARM_STANDARD_VTOL_{}".format(index) for index in range(3))
WATCHDOG_TOKENS = tuple("GUARD_STANDARD_VTOL_{}".format(index) for index in range(3))
ADAPTER_TOKENS = tuple("ADAPT_STANDARD_VTOL_{}".format(index) for index in range(3))
TRUTH_TOKEN = "EVALUATE_BAG_ONLY"
EXPECTED_MODEL_SHA256 = (
    "82bdf80ce6744205f6b7316ba2709c7e5a9a24d5bb722d5cca4f89e1a3c1f42b"
)

FULL_CAMPAIGN_MODE = "p2_full_qualification"
SMOKE_CAMPAIGN_MODE = "non_qualification_smoke"


def campaign_mode(smoke_return_after_sim_sec: Optional[float]) -> str:
    """Return the explicit evidence class for a campaign invocation.

    A smoke flight is intentionally a different evidence class.  Even when it
    lands cleanly and produces complete bags, it must never be promoted to a
    full P2 qualification by downstream tooling.
    """

    if smoke_return_after_sim_sec is None:
        return FULL_CAMPAIGN_MODE
    if (
        isinstance(smoke_return_after_sim_sec, bool)
        or not math.isfinite(float(smoke_return_after_sim_sec))
        or float(smoke_return_after_sim_sec) <= 0.0
    ):
        raise ValueError("smoke return time must be positive and finite")
    return SMOKE_CAMPAIGN_MODE


def full_qualification_passed(
    mode: str,
    *,
    fleet_complete: bool,
    grounded: bool,
    error_free: bool,
    vehicle_artifacts_accepted: bool,
    offline_acceptance_passed: bool,
) -> bool:
    """Apply the final fail-closed P2 verdict, including the smoke barrier."""

    flags = (
        fleet_complete,
        grounded,
        error_free,
        vehicle_artifacts_accepted,
        offline_acceptance_passed,
    )
    if any(type(value) is not bool for value in flags):
        raise ValueError("qualification verdict flags must be boolean")
    return mode == FULL_CAMPAIGN_MODE and all(flags)


def smoke_operational_passed(
    mode: str,
    *,
    fleet_complete: bool,
    grounded: bool,
    return_requested: bool,
    return_accepted: bool,
    all_uavs_airborne_proven: bool,
    timer_started_after_airborne: bool,
    error_free: bool,
    team_bag_closed: bool,
    truth_bag_closed: bool,
) -> bool:
    """Fail closed unless the smoke exercised all three aircraft in flight."""

    flags = (
        fleet_complete,
        grounded,
        return_requested,
        return_accepted,
        all_uavs_airborne_proven,
        timer_started_after_airborne,
        error_free,
        team_bag_closed,
        truth_bag_closed,
    )
    if any(type(value) is not bool for value in flags):
        raise ValueError("smoke verdict flags must be boolean")
    return mode == SMOKE_CAMPAIGN_MODE and all(flags)


@dataclass
class StableReadinessGate:
    """Require a predicate to stay true for a continuous wall-time window."""

    required_sec: float
    stable_since: Optional[float] = None
    last_observed_at: Optional[float] = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.required_sec, bool)
            or not math.isfinite(float(self.required_sec))
            or float(self.required_sec) <= 0.0
        ):
            raise ValueError("readiness duration must be positive and finite")
        self.required_sec = float(self.required_sec)

    def observe(self, ready: bool, now: float) -> bool:
        if type(ready) is not bool:
            raise ValueError("ready observation must be boolean")
        if isinstance(now, bool) or not math.isfinite(float(now)):
            raise ValueError("readiness timestamp must be finite")
        timestamp = float(now)
        if self.last_observed_at is not None and timestamp < self.last_observed_at:
            raise ValueError("readiness timestamp moved backwards")
        self.last_observed_at = timestamp
        if not ready:
            self.stable_since = None
            return False
        if self.stable_since is None:
            self.stable_since = timestamp
        return timestamp - self.stable_since >= self.required_sec

    @property
    def observed_duration_sec(self) -> float:
        if self.stable_since is None or self.last_observed_at is None:
            return 0.0
        return max(0.0, self.last_observed_at - self.stable_since)


@dataclass(frozen=True)
class MissionDispatchEvidence:
    """One mission adapter's fail-closed evidence before fleet dispatch.

    Values are intentionally retained without coercion.  A malformed JSON
    payload such as ``"false"`` must not become truthy and accidentally pass
    the pre-arm gate.
    """

    uav_index: int
    mission_state: Any
    preflight_ready: Any
    preflight_stable_sec: Any
    arm_transaction_pending: Any
    age_sec: Any

    def dispatch_ready(
        self,
        *,
        min_preflight_stable_sec: float,
        max_age_sec: float,
    ) -> bool:
        if (
            isinstance(self.uav_index, bool)
            or not isinstance(self.uav_index, int)
            or self.uav_index not in (0, 1, 2)
            or self.mission_state != "WAIT_READY"
            or self.preflight_ready is not True
            or self.arm_transaction_pending is not False
            or isinstance(self.preflight_stable_sec, bool)
            or not isinstance(self.preflight_stable_sec, (int, float))
            or not math.isfinite(float(self.preflight_stable_sec))
            or float(self.preflight_stable_sec) < min_preflight_stable_sec
            or isinstance(self.age_sec, bool)
            or not isinstance(self.age_sec, (int, float))
            or not math.isfinite(float(self.age_sec))
            or not 0.0 <= float(self.age_sec) <= max_age_sec
        ):
            return False
        return True


def mission_dispatch_ready(
    rows: Sequence[MissionDispatchEvidence],
    *,
    min_preflight_stable_sec: float = 4.0,
    max_age_sec: float = 2.0,
) -> bool:
    """Require fresh, stable, transaction-free WAIT_READY from all UAVs."""

    for name, value in (
        ("minimum preflight stability", min_preflight_stable_sec),
        ("mission status maximum age", max_age_sec),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError("{} must be positive and finite".format(name))

    evidence = tuple(rows)
    indices = tuple(row.uav_index for row in evidence)
    if len(evidence) != 3 or set(indices) != {0, 1, 2}:
        return False
    return all(
        row.dispatch_ready(
            min_preflight_stable_sec=float(min_preflight_stable_sec),
            max_age_sec=float(max_age_sec),
        )
        for row in evidence
    )


@dataclass(frozen=True)
class VehicleEvidence:
    uav_index: int
    connected: bool
    armed: bool
    landed_state: int
    state_age_sec: float
    extended_age_sec: float

    def cleanup_safe(
        self, *, max_state_age_sec: float = 6.0, max_extended_age_sec: float = 4.0
    ) -> bool:
        return bool(
            self.uav_index in (0, 1, 2)
            and self.connected
            and not self.armed
            and self.landed_state == 1
            and math.isfinite(self.state_age_sec)
            and math.isfinite(self.extended_age_sec)
            and 0.0 <= self.state_age_sec <= max_state_age_sec
            and 0.0 <= self.extended_age_sec <= max_extended_age_sec
        )

    def fresh_airborne(
        self, *, max_state_age_sec: float = 3.0, max_extended_age_sec: float = 5.0
    ) -> bool:
        """Prove one fresh, armed, explicitly non-ground observation.

        MAVROS ``landed_state == 0`` means undefined, so it is intentionally
        not accepted as airborne evidence.  TAKEOFF, IN_AIR, and LANDING are
        the three positive non-ground states.
        """

        return bool(
            self.uav_index in (0, 1, 2)
            and self.connected
            and self.armed
            and self.landed_state in (2, 3, 4)
            and math.isfinite(self.state_age_sec)
            and math.isfinite(self.extended_age_sec)
            and 0.0 <= self.state_age_sec <= max_state_age_sec
            and 0.0 <= self.extended_age_sec <= max_extended_age_sec
        )


@dataclass
class FleetAirborneTracker:
    """Latch per-UAV airborne proof without requiring simultaneous samples."""

    observed_indices: set = field(default_factory=set)

    def observe(self, rows: Sequence[VehicleEvidence]) -> bool:
        by_index = {row.uav_index: row for row in rows}
        for index in range(3):
            row = by_index.get(index)
            if row is not None and row.fresh_airborne():
                self.observed_indices.add(index)
        return self.complete

    @property
    def complete(self) -> bool:
        return self.observed_indices == {0, 1, 2}

    @property
    def missing_indices(self):
        return tuple(sorted({0, 1, 2} - self.observed_indices))


def fleet_cleanup_safe(rows: Sequence[VehicleEvidence]) -> bool:
    by_index = {row.uav_index: row for row in rows}
    return set(by_index) == {0, 1, 2} and all(
        by_index[index].cleanup_safe() for index in range(3)
    )


@dataclass(frozen=True)
class MissionCleanupEvidence:
    """Fresh per-adapter proof that no late ARM transaction can survive cleanup."""

    uav_index: int
    mission_state: str
    arm_transaction_pending: bool
    arm_request_published: bool
    age_sec: float

    def cleanup_safe(self, fleet_phase: str, *, max_age_sec: float = 2.5) -> bool:
        if (
            self.uav_index not in (0, 1, 2)
            or type(self.arm_transaction_pending) is not bool
            or type(self.arm_request_published) is not bool
            or self.arm_transaction_pending
            or not isinstance(self.mission_state, str)
            or not math.isfinite(self.age_sec)
            or not 0.0 <= self.age_sec <= max_age_sec
        ):
            return False
        state = self.mission_state.strip().upper()
        if state in ("COMPLETE", "ABORTED"):
            return True
        # A server-side rejection before any ARM publication cancels all
        # grounded adapters back to WAIT_READY.  Accept that state only with a
        # fresh explicit manager FAILED_GROUNDED phase and negative ARM proof.
        return bool(
            state == "WAIT_READY"
            and fleet_phase == "FAILED_GROUNDED"
            and not self.arm_request_published
        )


def fleet_adapter_cleanup_safe(
    rows: Sequence[MissionCleanupEvidence], fleet_phase: str
) -> bool:
    if not isinstance(fleet_phase, str):
        return False
    by_index = {row.uav_index: row for row in rows}
    return set(by_index) == {0, 1, 2} and all(
        by_index[index].cleanup_safe(fleet_phase) for index in range(3)
    )


def forecast_evidence(
    *,
    bytes_written: int,
    pilot_wall_sec: float,
    pilot_sim_sec: float,
    expected_remaining_sim_sec: float,
    free_bytes: int,
    reserve_bytes: int,
    safety_factor: float = 1.35,
) -> Mapping[str, float]:
    """Forecast remaining bag bytes from measured byte rate and simulation RTF."""

    numeric = (
        float(bytes_written),
        float(pilot_wall_sec),
        float(pilot_sim_sec),
        float(expected_remaining_sim_sec),
        float(free_bytes),
        float(reserve_bytes),
        float(safety_factor),
    )
    if not all(math.isfinite(value) for value in numeric):
        raise ValueError("capacity forecast inputs must be finite")
    if (
        bytes_written < 0
        or pilot_wall_sec <= 0.0
        or pilot_sim_sec <= 0.0
        or expected_remaining_sim_sec <= 0.0
        or free_bytes < 0
        or reserve_bytes < 0
        or safety_factor < 1.0
    ):
        raise ValueError("capacity forecast inputs are outside their safe domain")
    real_time_factor = pilot_sim_sec / pilot_wall_sec
    predicted_wall_sec = expected_remaining_sim_sec / real_time_factor
    byte_rate = float(bytes_written) / pilot_wall_sec
    predicted_bytes = byte_rate * predicted_wall_sec * safety_factor
    remaining_after = float(free_bytes) - predicted_bytes
    return {
        "real_time_factor": real_time_factor,
        "byte_rate_per_sec": byte_rate,
        "predicted_remaining_wall_sec": predicted_wall_sec,
        "predicted_remaining_bytes": predicted_bytes,
        "remaining_after_forecast_bytes": remaining_after,
        "reserve_bytes": float(reserve_bytes),
        "accepted": remaining_after >= float(reserve_bytes),
    }


def ready_progress(progress) -> bool:
    """Validate a FleetProgress-like object before the first dispatch."""

    if not bool(getattr(progress, "authorized", False)):
        return False
    if str(getattr(progress, "phase", "")) != "WAITING_READY":
        return False
    vehicles = tuple(getattr(progress, "vehicles", ()))
    if len(vehicles) != 3 or {int(row.uav_index) for row in vehicles} != {0, 1, 2}:
        return False
    return all(
        bool(row.connected)
        and bool(row.healthy)
        and not bool(row.armed)
        and bool(row.landed)
        and bool(row.transform_ready)
        and bool(row.perception_ready)
        and not str(row.failure_reason)
        for row in vehicles
    )


def validate_full_flight_artifacts(
    runs: Sequence[Mapping[str, Any]],
    *,
    expected_git_commit: str,
    expected_sim_run_id: str,
    expected_plan_id: str,
    expected_plan_hash: str,
) -> Mapping[str, object]:
    """Validate the closed per-UAV evidence needed by a full P2 campaign.

    ``runs`` contains already-decoded terminal summaries, manifests, and
    single-UAV analyzer verdicts.  The runner owns file discovery and hashing;
    this ROS-independent function owns the fail-closed cross-file contract.
    """

    failures = []
    accepted_rows = []
    if len(runs) != 3:
        failures.append(
            "expected exactly three flight artifact pairs, found {}".format(len(runs))
        )

    seen_indices = []
    generations = []
    for position, run in enumerate(runs):
        label = "artifact {}".format(position)
        if not isinstance(run, Mapping):
            failures.append("{} is not a mapping".format(label))
            continue
        summary = run.get("summary")
        manifest = run.get("manifest")
        analyzer = run.get("analyzer")
        if not isinstance(summary, Mapping):
            failures.append("{} has no decoded mission_summary.json".format(label))
            summary = {}
        if not isinstance(manifest, Mapping):
            failures.append("{} has no decoded run_manifest.json".format(label))
            manifest = {}
        if not isinstance(analyzer, Mapping):
            failures.append("{} has no decoded single-UAV analyzer verdict".format(label))
            analyzer = {}

        uav_index = manifest.get("uav_id")
        if isinstance(uav_index, bool) or not isinstance(uav_index, int):
            failures.append("{} manifest has no integer uav_id".format(label))
            uav_index = -1
        else:
            seen_indices.append(uav_index)
            label = "uav{}".format(uav_index)

        run_id = summary.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            failures.append("{} summary has no run_id".format(label))
        if manifest.get("run_id") != run_id:
            failures.append("{} summary/manifest run_id mismatch".format(label))
        if summary.get("schema_version") != 2 or manifest.get("schema_version") != 2:
            failures.append("{} does not contain current schema-v2 evidence".format(label))
        if summary.get("state") != "COMPLETE":
            failures.append("{} terminal state is not COMPLETE".format(label))
        if summary.get("armed") is not False or summary.get("landed") is not True:
            failures.append("{} lacks disarmed + landed terminal evidence".format(label))

        git = manifest.get("git")
        if not isinstance(git, Mapping):
            failures.append("{} manifest git provenance is missing".format(label))
            git = {}
        if git.get("commit") != expected_git_commit:
            failures.append("{} git commit differs from campaign commit".format(label))
        if git.get("dirty") is not False:
            failures.append("{} manifest is not from a clean worktree".format(label))
        if manifest.get("sim_run_id") != expected_sim_run_id:
            failures.append("{} belongs to a different official simulation run".format(label))

        effective = manifest.get("effective_parameters")
        if not isinstance(effective, Mapping):
            failures.append("{} effective parameters are missing".format(label))
            effective = {}
        if effective.get("control_authorized") is not True:
            failures.append("{} was not recorded under authorized real control".format(label))
        fleet_plan = effective.get("fleet_plan")
        if not isinstance(fleet_plan, Mapping):
            failures.append("{} has no committed fleet plan".format(label))
            fleet_plan = {}
        if fleet_plan.get("plan_id") != expected_plan_id:
            failures.append("{} committed plan_id differs from campaign plan".format(label))
        if fleet_plan.get("plan_hash") != expected_plan_hash:
            failures.append("{} committed plan hash differs from campaign plan".format(label))
        generation = fleet_plan.get("generation")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            failures.append("{} committed plan generation is invalid".format(label))
        else:
            generations.append(generation)

        if analyzer.get("passed") is not True:
            failures.append("{} single-UAV analyzer did not pass".format(label))
        if analyzer.get("run_id") != run_id:
            failures.append("{} analyzer run_id differs from terminal summary".format(label))

        accepted_rows.append(
            {
                "uav_index": uav_index,
                "run_id": run_id if isinstance(run_id, str) else "",
                "path": str(run.get("path", "")),
                "generation": generation if isinstance(generation, int) else None,
            }
        )

    if sorted(seen_indices) != [0, 1, 2]:
        failures.append(
            "flight artifacts must contain uav0/uav1/uav2 exactly once; observed {}".format(
                sorted(seen_indices)
            )
        )
    if generations and (len(generations) != 3 or len(set(generations)) != 1):
        failures.append("the three committed plan generations are inconsistent")

    return {
        "accepted": not failures,
        "failures": tuple(dict.fromkeys(failures)),
        "vehicles": tuple(sorted(accepted_rows, key=lambda row: row["uav_index"])),
    }
