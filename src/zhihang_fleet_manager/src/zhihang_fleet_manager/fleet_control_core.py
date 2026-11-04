"""Fail-closed, ROS-independent P2 fleet dispatch core.

This module deliberately stops at team service actions.  It never imports ROS,
MAVROS, XTDrone, Gazebo, or competition scoring interfaces.  A ROS adapter may
translate :class:`DispatchAction` objects into the strongly typed services in
``zhihang_fleet_msgs`` only when the immutable fleet authorization token is
present.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import string
from types import MappingProxyType
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple


AUTHORIZATION_TOKEN = "DISPATCH_STANDARD_VTOL_FLEET_012"
UAV_INDICES = (0, 1, 2)
TAKEOFF_ORDER = (1, 0, 2)
LANDING_ORDER = (1, 0, 2)
TRANSIT_ALTITUDE_M = {0: 34.0, 1: 30.0, 2: 38.0}
SEARCH_ALTITUDE_M = 26.0
PLAN_FRAME = "map"
PLAN_SCHEMA_VERSION = 5
# The first four visits span each complete 600 m band with a maximum 112.5 m
# distance to a coarse lane, inside the SUV-only 120 m localization gate.  The
# remaining visits fill every 75 m cell.  Mirroring the lower band keeps its
# start and finish near home.  These orders were exhaustively selected from
# all 8! permutations to retain the original 35-minute timing margin.
LANE_VISIT_ORDER_BY_UAV = {
    0: (0, 1, 3, 6, 7, 5, 4, 2),
    # The middle band is time-staggered against the north band.  A 1,000-walk
    # deterministic search reduced the SUV zero-contact rate without adding
    # route length; the outer bands retained their already-optimal v3 orders.
    1: (7, 6, 3, 1, 0, 2, 4, 5),
    2: (7, 6, 4, 1, 0, 2, 3, 5),
}
# A second, perpendicular pass reduces the chance that a 1 m/s mover travels
# between the horizontal sweeps for the whole mission.  The nine global lines
# are interleaved among the aircraft and remain 200 m apart; an SUV is at most
# 100 m from a line, inside its audited 120 m localization range.  This pass is
# independent of simulator truth and applies to every randomized scene.
CROSSHATCH_X_BY_UAV = {
    0: (200.0, 800.0, 1400.0),
    1: (400.0, 1000.0, 1600.0),
    2: (600.0, 1200.0, 1800.0),
}

_BANDS_BY_UAV = {
    2: (-900.0, -300.0),
    1: (-300.0, 300.0),
    0: (300.0, 900.0),
}
_FAULT_STATES = frozenset(
    ("ABORTED", "EMERGENCY_LAND", "FAILSAFE_LATCHED", "INVALID")
)
_GROUNDED_PREARM_STATES = frozenset(
    (
        # ``READY`` is retained for older adapters and the typed ROS test.  The
        # current route adapter reports WAIT_READY before release.
        "READY",
        "SHADOW_READY",
        "WAIT_READY",
        "PRESTREAM",
        "SET_OFFBOARD",
        "PREARM_HOLD",
    )
)
_ROUTE_COMPLETE_STATES = frozenset(("ROUTE_COMPLETE", "WAIT_RETURN"))
_LANDING_WAIT_STATES = frozenset(("WAIT_LAND_CLEARANCE", "RETURN_HOLD"))
_RETURN_ACK_STATES = frozenset(
    (
        "RETURN_TO_HOLD",
        "WAIT_LAND_CLEARANCE",
        "RETURN_HOLD",
        "RETURNING",
        "LANDING",
        "LANDED_WAIT",
        "DISARMING",
        "COMPLETE",
        "ABORTED",
        "EMERGENCY_LAND",
        "FAILSAFE_LATCHED",
    )
)


def validate_release_start_timeouts(
    release_service_timeout_sec: float,
    start_transaction_timeout_sec: float,
) -> None:
    """Reject a release RPC budget that can consume the enclosing START budget."""

    if isinstance(release_service_timeout_sec, bool):
        raise ValueError("release service timeout must be numeric")
    if isinstance(start_transaction_timeout_sec, bool):
        raise ValueError("start transaction timeout must be numeric")
    release_timeout = float(release_service_timeout_sec)
    start_timeout = float(start_transaction_timeout_sec)
    if not math.isfinite(release_timeout) or release_timeout <= 0.0:
        raise ValueError("release service timeout must be positive and finite")
    if not math.isfinite(start_timeout) or start_timeout <= 0.0:
        raise ValueError("start transaction timeout must be positive and finite")
    if release_timeout >= start_timeout:
        raise ValueError(
            "release service timeout must be strictly less than "
            "start transaction timeout"
        )


_GROUND_TERMINAL_STATES = frozenset(("WAIT_READY", "COMPLETE", "ABORTED"))
_POST_RELEASE_GROUND_TERMINAL_STATES = frozenset(("COMPLETE", "ABORTED"))


def _finite(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("{} must be numeric".format(label))
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("{} must be finite".format(label))
    return result


def _uav_index(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in UAV_INDICES:
        raise ValueError("uav_index must be one of 0, 1, 2")
    return value


@dataclass(frozen=True)
class RoutePointPlan:
    x: float
    y: float
    z: float
    yaw: float

    def __post_init__(self) -> None:
        for name in ("x", "y", "z", "yaw"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))


@dataclass(frozen=True)
class CoverageSegmentPlan:
    plan_id: str
    plan_hash: str
    uav_index: int
    lane_id: int
    segment_id: int
    generation: int
    frame_id: str
    transit_altitude_m: float
    estimated_length_m: float
    points: Tuple[RoutePointPlan, ...]

    def __post_init__(self) -> None:
        _uav_index(self.uav_index)
        for name in ("lane_id", "segment_id", "generation"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("{} must be a non-negative integer".format(name))
        if not isinstance(self.plan_id, str) or not self.plan_id:
            raise ValueError("plan_id must not be empty")
        if (
            not isinstance(self.plan_hash, str)
            or len(self.plan_hash) != 64
            or any(character not in string.hexdigits for character in self.plan_hash)
        ):
            raise ValueError("plan_hash must be a SHA256 hex digest")
        if not isinstance(self.frame_id, str) or self.frame_id != PLAN_FRAME:
            raise ValueError("P2 coverage segments must use frame_id='map'")
        object.__setattr__(
            self,
            "transit_altitude_m",
            _finite(self.transit_altitude_m, "transit_altitude_m"),
        )
        length = _finite(self.estimated_length_m, "estimated_length_m")
        if length <= 0.0:
            raise ValueError("estimated_length_m must be positive")
        object.__setattr__(self, "estimated_length_m", length)
        if len(self.points) < 2 or not all(
            isinstance(point, RoutePointPlan) for point in self.points
        ):
            raise ValueError("a coverage segment requires at least two route points")


@dataclass(frozen=True)
class FleetPlan:
    plan_id: str
    plan_hash: str
    frame_id: str
    segments_by_uav: Mapping[int, Tuple[CoverageSegmentPlan, ...]]
    takeoff_order: Tuple[int, ...]
    landing_order: Tuple[int, ...]

    def __post_init__(self) -> None:
        if (
            not self.plan_id
            or len(self.plan_hash) != 64
            or any(character not in string.hexdigits for character in self.plan_hash)
            or self.frame_id != PLAN_FRAME
        ):
            raise ValueError("invalid fleet plan identity")
        if tuple(self.takeoff_order) != TAKEOFF_ORDER:
            raise ValueError("unexpected takeoff order")
        if tuple(self.landing_order) != LANDING_ORDER:
            raise ValueError("unexpected landing order")
        if set(self.segments_by_uav) != set(UAV_INDICES):
            raise ValueError("the fleet plan must contain exactly UAV 0, 1, and 2")
        normalized = {}
        for index in UAV_INDICES:
            segments = tuple(self.segments_by_uav[index])
            if len(segments) != 11 or any(item.uav_index != index for item in segments):
                raise ValueError("each UAV must own exactly eleven matching segments")
            if [item.lane_id for item in segments] != list(range(11)):
                raise ValueError("coverage segment IDs must be exactly 0 through 10")
            if any(
                item.plan_id != self.plan_id or item.plan_hash != self.plan_hash
                for item in segments
            ):
                raise ValueError("segment plan identity does not match its fleet plan")
            normalized[index] = segments
        object.__setattr__(self, "segments_by_uav", MappingProxyType(normalized))


@dataclass(frozen=True)
class UavControlStatus:
    uav_index: int
    received_at: float
    plan_id: str = ""
    plan_hash: str = ""
    lane_id: int = 0
    segment_id: int = 0
    generation: int = 0
    mission_state: str = "UNKNOWN"
    progress_ratio: float = 0.0
    connected: bool = False
    healthy: bool = False
    armed: bool = False
    landed: bool = True
    origin_clear: bool = False
    transform_ready: bool = False
    perception_ready: bool = False
    preflight_ready: bool = False
    preflight_stable_sec: float = 0.0
    position_x: float = 0.0
    position_y: float = 0.0
    position_z: float = 0.0
    failure_reason: str = ""

    def __post_init__(self) -> None:
        _uav_index(self.uav_index)
        timestamp = _finite(self.received_at, "received_at")
        if timestamp < 0.0:
            raise ValueError("received_at cannot be negative")
        object.__setattr__(self, "received_at", timestamp)
        for name in (
            "connected",
            "healthy",
            "armed",
            "landed",
            "origin_clear",
            "transform_ready",
            "perception_ready",
            "preflight_ready",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError("{} must be boolean".format(name))
        for name in ("lane_id", "segment_id", "generation"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("{} must be a non-negative integer".format(name))
        progress = _finite(self.progress_ratio, "progress_ratio")
        if not 0.0 <= progress <= 1.0:
            raise ValueError("progress_ratio must be in [0, 1]")
        object.__setattr__(self, "progress_ratio", progress)
        preflight_stable = _finite(
            self.preflight_stable_sec, "preflight_stable_sec"
        )
        if preflight_stable < 0.0:
            raise ValueError("preflight_stable_sec cannot be negative")
        object.__setattr__(self, "preflight_stable_sec", preflight_stable)
        for name in ("position_x", "position_y", "position_z"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if not isinstance(self.mission_state, str) or not self.mission_state.strip():
            raise ValueError("mission_state must not be empty")
        object.__setattr__(self, "mission_state", self.mission_state.strip().upper())
        for name in ("plan_id", "plan_hash", "failure_reason"):
            if not isinstance(getattr(self, name), str):
                raise ValueError("{} must be a string".format(name))


@dataclass(frozen=True)
class DispatchAction:
    kind: str
    uav_index: int
    reason: str
    segments: Tuple[CoverageSegmentPlan, ...] = ()
    directive: str = ""

    def __post_init__(self) -> None:
        _uav_index(self.uav_index)
        if self.kind not in ("STAGE", "COMMIT", "RELEASE", "DIRECTIVE"):
            raise ValueError("unknown dispatch action")
        if self.kind == "DIRECTIVE" and self.directive not in (
            "HOLD",
            "RESUME",
            "RETURN",
            "CANCEL_GROUNDED",
            "LAND_CLEARANCE",
        ):
            raise ValueError("invalid directive")


@dataclass(frozen=True)
class TransitionResult:
    accepted: bool
    reason: str
    actions: Tuple[DispatchAction, ...] = ()


@dataclass(frozen=True)
class FleetControlSnapshot:
    phase: str
    operational_phase: str
    authorized: bool
    started: bool
    failure_latched: bool
    reason: str
    prearm_hold_active: bool
    prearm_hold_outcome: str
    prearm_hold_operational_phase: str
    prearm_hold_uav_indices: Tuple[int, ...]
    prearm_hold_started_at: Optional[float]
    prearm_hold_deadline: Optional[float]
    prearm_hold_last_observed_at: Optional[float]
    statuses: Tuple[UavControlStatus, ...]


def _polyline_length(points: Sequence[RoutePointPlan]) -> float:
    return sum(
        math.sqrt(
            (second.x - first.x) ** 2
            + (second.y - first.y) ** 2
            + (second.z - first.z) ** 2
        )
        for first, second in zip(points, points[1:])
    )


def _resample_positions(
    positions: Sequence[Tuple[float, float, float]], maximum_segment_m: float = 50.0
) -> Tuple[RoutePointPlan, ...]:
    if len(positions) < 2:
        raise ValueError("at least two positions are required")
    output: List[RoutePointPlan] = []
    for start, end in zip(positions, positions[1:]):
        dx, dy, dz = end[0] - start[0], end[1] - start[1], end[2] - start[2]
        distance = math.sqrt(dx * dx + dy * dy + dz * dz)
        if distance <= 0.0:
            continue
        yaw = math.atan2(dy, dx)
        pieces = int(math.ceil(distance / maximum_segment_m - 1e-12))
        if not output:
            output.append(RoutePointPlan(start[0], start[1], start[2], yaw))
        for piece in range(1, pieces + 1):
            ratio = float(piece) / pieces
            output.append(
                RoutePointPlan(
                    start[0] + dx * ratio,
                    start[1] + dy * ratio,
                    start[2] + dz * ratio,
                    yaw,
                )
            )
    if len(output) < 2:
        raise ValueError("route positions are degenerate")
    return tuple(output)


def _canonical_float(value: float) -> str:
    return (0.0 if value == 0.0 else float(value)).hex()


def build_p2_full_coverage_plan() -> FleetPlan:
    """Return the fixed, audited multirotor P2 plan.

    The 1,800 x 1,800 metre effective envelope is divided into three 600 metre
    Y bands.  Eight centred lanes per band give an actual 75 metre spacing;
    long-lane endpoints are x=120 and x=1880 at z=26 metres.  Every generated
    polyline segment is resampled to no more than 50 metres.  Each aircraft
    first four visits span every aircraft's complete responsibility band with
    a maximum 112.5 metre distance to a coarse lane.  This lets the larger SUV
    use its bounded 120 metre localization gate much earlier under randomized
    layouts.  The later fill pass retains the original 75 metre final coverage
    guarantee.  Sweep direction alternates by visit order so every lane
    transition remains on one edge.  Three truth-free vertical crosshatch
    segments per aircraft then provide a perpendicular dynamic-target revisit
    across the complete search region.  The three independent crossings give
    a moving target multiple observations from different aircraft and times.
    """

    provisional: Dict[int, List[Tuple[int, Tuple[RoutePointPlan, ...], float]]] = {}
    for uav_index in UAV_INDICES:
        y_min, y_max = _BANDS_BY_UAV[uav_index]
        lane_spacing = (y_max - y_min) / 8.0
        lanes: List[Tuple[int, Tuple[RoutePointPlan, ...], float]] = []
        previous_end: Optional[Tuple[float, float, float]] = None
        for lane_id, physical_lane_id in enumerate(
                LANE_VISIT_ORDER_BY_UAV[uav_index]):
            y = y_min + (physical_lane_id + 0.5) * lane_spacing
            start_x, end_x = (
                (120.0, 1880.0)
                if lane_id % 2 == 0
                else (1880.0, 120.0)
            )
            lane_start = (start_x, y, SEARCH_ALTITUDE_M)
            lane_end = (end_x, y, SEARCH_ALTITUDE_M)
            positions = (
                (previous_end, lane_start, lane_end)
                if previous_end is not None
                else (lane_start, lane_end)
            )
            points = _resample_positions(positions)
            lanes.append((lane_id, points, _polyline_length(points)))
            previous_end = lane_end
        for cross_index, x in enumerate(CROSSHATCH_X_BY_UAV[uav_index]):
            segment_id = 8 + cross_index
            start_y, end_y = (
                (-900.0, 900.0) if cross_index % 2 == 0
                else (900.0, -900.0)
            )
            lane_start = (x, start_y, SEARCH_ALTITUDE_M)
            lane_end = (x, end_y, SEARCH_ALTITUDE_M)
            points = _resample_positions((previous_end, lane_start, lane_end))
            lanes.append((segment_id, points, _polyline_length(points)))
            previous_end = lane_end
        provisional[uav_index] = lanes

    canonical = {
        "schema": PLAN_SCHEMA_VERSION,
        "frame_id": PLAN_FRAME,
        "search_altitude_m": _canonical_float(SEARCH_ALTITUDE_M),
        "takeoff_order": list(TAKEOFF_ORDER),
        "landing_order": list(LANDING_ORDER),
        "routes": [
            {
                "uav_index": uav_index,
                "transit_altitude_m": _canonical_float(TRANSIT_ALTITUDE_M[uav_index]),
                "lanes": [
                    {
                        "lane_id": lane_id,
                        "points": [
                            [
                                _canonical_float(point.x),
                                _canonical_float(point.y),
                                _canonical_float(point.z),
                                _canonical_float(point.yaw),
                            ]
                            for point in points
                        ],
                    }
                    for lane_id, points, _length in provisional[uav_index]
                ],
            }
            for uav_index in UAV_INDICES
        ],
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    plan_hash = hashlib.sha256(encoded).hexdigest()
    plan_id = "p2-crosshatch-v5-{}".format(plan_hash[:16])
    segments: Dict[int, Tuple[CoverageSegmentPlan, ...]] = {}
    for uav_index in UAV_INDICES:
        segments[uav_index] = tuple(
            CoverageSegmentPlan(
                plan_id=plan_id,
                plan_hash=plan_hash,
                uav_index=uav_index,
                lane_id=lane_id,
                segment_id=lane_id,
                generation=0,
                frame_id=PLAN_FRAME,
                transit_altitude_m=TRANSIT_ALTITUDE_M[uav_index],
                estimated_length_m=length,
                points=points,
            )
            for lane_id, points, length in provisional[uav_index]
        )
    return FleetPlan(
        plan_id=plan_id,
        plan_hash=plan_hash,
        frame_id=PLAN_FRAME,
        segments_by_uav=segments,
        takeoff_order=TAKEOFF_ORDER,
        landing_order=LANDING_ORDER,
    )


class FleetDispatchCore:
    """Two-phase fleet dispatcher with no reassignment in P2."""

    def __init__(
        self,
        plan: FleetPlan,
        authorization_token: str = "",
        status_timeout_sec: float = 2.5,
        prearm_perception_hold_sec: float = 15.0,
        sequential_release_prearm_hold_sec: Optional[float] = None,
        preflight_stable_duration_sec: float = 4.0,
        mission_time_limit_sec: float = 35.0 * 60.0,
        landing_reserve_sec: float = 5.0 * 60.0,
        active_perception_grace_sec: float = 15.0,
    ) -> None:
        if not isinstance(plan, FleetPlan):
            raise ValueError("plan must be FleetPlan")
        timeout = _finite(status_timeout_sec, "status_timeout_sec")
        if timeout <= 0.0:
            raise ValueError("status_timeout_sec must be positive")
        hold_timeout = _finite(
            prearm_perception_hold_sec, "prearm_perception_hold_sec"
        )
        if hold_timeout <= 0.0:
            raise ValueError("prearm_perception_hold_sec must be positive")
        sequential_hold_timeout = (
            hold_timeout
            if sequential_release_prearm_hold_sec is None
            else _finite(
                sequential_release_prearm_hold_sec,
                "sequential_release_prearm_hold_sec",
            )
        )
        if sequential_hold_timeout <= 0.0:
            raise ValueError(
                "sequential_release_prearm_hold_sec must be positive"
            )
        stable_duration = _finite(
            preflight_stable_duration_sec, "preflight_stable_duration_sec"
        )
        if stable_duration <= 0.0:
            raise ValueError("preflight_stable_duration_sec must be positive")
        active_perception_grace = _finite(
            active_perception_grace_sec, "active_perception_grace_sec"
        )
        if active_perception_grace <= 0.0:
            raise ValueError("active_perception_grace_sec must be positive")
        mission_limit = _finite(mission_time_limit_sec, "mission_time_limit_sec")
        landing_reserve = _finite(landing_reserve_sec, "landing_reserve_sec")
        if mission_limit <= 0.0:
            raise ValueError("mission_time_limit_sec must be positive")
        if landing_reserve <= 0.0 or landing_reserve >= mission_limit:
            raise ValueError(
                "landing_reserve_sec must be positive and below the mission limit"
            )
        self.plan = plan
        self.authorized = authorization_token == AUTHORIZATION_TOKEN
        self.status_timeout_sec = timeout
        self.prearm_perception_hold_sec = hold_timeout
        self.sequential_release_prearm_hold_sec = sequential_hold_timeout
        self.preflight_stable_duration_sec = stable_duration
        self.active_perception_grace_sec = active_perception_grace
        self.mission_time_limit_sec = mission_limit
        self.landing_reserve_sec = landing_reserve
        self.search_time_limit_sec = mission_limit - landing_reserve
        self.phase = "WAITING_READY" if self.authorized else "DISABLED"
        self.reason = (
            "waiting for three healthy grounded vehicles"
            if self.authorized
            else "fleet authorization token is absent or invalid"
        )
        self.failure_latched = False
        self._statuses: Dict[int, UavControlStatus] = {}
        self._last_now: Optional[float] = None
        self._staged: Set[int] = set()
        self._committed: Set[int] = set()
        self._released: Set[int] = set()
        # Crossing a RELEASE RPC boundary has an uncertain outcome until an
        # explicit response and terminal adapter state agree.  A fresh
        # WAIT_READY sample cannot prove that a timed-out remote callback will
        # not begin later.
        self._release_attempted: Set[int] = set()
        self._pending_release: Optional[int] = None
        self._landing_clearance_sent: Set[int] = set()
        self._collision_holds: Set[int] = set()
        self._prearm_hold_active = False
        self._prearm_hold_outcome = "NONE"
        self._prearm_hold_uav_indices: Tuple[int, ...] = ()
        self._prearm_hold_started_at: Optional[float] = None
        self._prearm_hold_deadline: Optional[float] = None
        self._prearm_hold_timeout_sec: Optional[float] = None
        self._prearm_hold_last_observed_at: Optional[float] = None
        self._prearm_hold_operational_phase = ""
        self._prearm_hold_resume_reason = ""
        self._last_mission_elapsed_sec: Optional[float] = None
        self._active_perception_unready_since: Dict[int, float] = {}

    def _accept_now(self, now: float) -> float:
        value = _finite(now, "monotonic time")
        if value < 0.0:
            raise ValueError("monotonic time cannot be negative")
        if self._last_now is not None and value < self._last_now:
            raise ValueError("monotonic time moved backwards")
        self._last_now = value
        return value

    def observe(self, status: UavControlStatus) -> None:
        if not isinstance(status, UavControlStatus):
            raise ValueError("status must be UavControlStatus")
        previous = self._statuses.get(status.uav_index)
        if previous is not None and status.received_at < previous.received_at:
            raise ValueError("UAV status time moved backwards")
        self._statuses[status.uav_index] = status

    def _status_problem(self, now: float, preflight: bool) -> str:
        for index in UAV_INDICES:
            status = self._statuses.get(index)
            if status is None:
                return "uav{} status is missing".format(index)
            if status.received_at > now:
                return "uav{} status timestamp is in the future".format(index)
            if now - status.received_at > self.status_timeout_sec:
                return "uav{} status is stale".format(index)
            if not status.connected:
                return "uav{} is disconnected".format(index)
            if not status.healthy or status.mission_state in _FAULT_STATES:
                return "uav{} is unhealthy: {}".format(
                    index, status.failure_reason or status.mission_state
                )
            if not status.transform_ready:
                return "uav{} map transform is not ready".format(index)
            if not status.perception_ready:
                first_unready = self._active_perception_unready_since.setdefault(
                    index, now
                )
                elapsed = max(0.0, now - first_unready)
                if elapsed >= self.active_perception_grace_sec:
                    return (
                        "uav{} perception remained unavailable for {:.1f}s"
                        .format(index, elapsed)
                    )
            else:
                self._active_perception_unready_since.pop(index, None)
            if status.plan_hash and status.plan_hash != self.plan.plan_hash:
                return "uav{} reports a different plan hash".format(index)
            if preflight and (status.armed or not status.landed):
                return "uav{} must be confirmed landed and disarmed".format(index)
        return ""

    def _returning_health_assessment(self, now: float) -> Tuple[str, str]:
        """Return blocking and advisory health problems during recovery.

        Perception is not required to fly the audited return corridor or to
        land.  Losing it while an aircraft is still airborne invalidates
        qualification, but must not strand otherwise controllable aircraft in
        WAIT_LAND_CLEARANCE.  Once an adapter provides fresh terminal-ground
        evidence, its detector can no longer contribute flight or scoring
        observations, so a later readiness pulse is irrelevant.  Missing,
        stale or disconnected data, an airborne hard fault, transform loss,
        or a plan mismatch remain blocking because another landing clearance
        would then be unsafe.
        """

        advisory = ""
        for index in UAV_INDICES:
            status = self._statuses.get(index)
            if status is None:
                return "uav{} status is missing".format(index), advisory
            if status.received_at > now:
                return (
                    "uav{} status timestamp is in the future".format(index),
                    advisory,
                )
            if now - status.received_at > self.status_timeout_sec:
                return "uav{} status is stale".format(index), advisory
            if not status.connected:
                return "uav{} is disconnected".format(index), advisory

            terminal_grounded = self._terminal_ground_safe(status, now)
            hard_problem = ""
            if not status.healthy or status.mission_state in _FAULT_STATES:
                hard_problem = "uav{} is unhealthy: {}".format(
                    index, status.failure_reason or status.mission_state
                )
            elif not status.transform_ready:
                hard_problem = "uav{} map transform is not ready".format(index)
            elif status.plan_hash and status.plan_hash != self.plan.plan_hash:
                hard_problem = "uav{} reports a different plan hash".format(index)

            if hard_problem:
                if terminal_grounded:
                    advisory = advisory or hard_problem
                else:
                    return hard_problem, advisory
            if not status.perception_ready and not terminal_grounded:
                advisory = advisory or "uav{} perception is not ready".format(index)
        return "", advisory

    def _return_acknowledged(
        self, status: Optional[UavControlStatus], now: float
    ) -> bool:
        if (
            status is None
            or status.received_at > now
            or now - status.received_at > self.status_timeout_sec
            or not status.connected
            or (status.plan_hash and status.plan_hash != self.plan.plan_hash)
        ):
            return False
        if status.mission_state in _GROUND_TERMINAL_STATES:
            return self._terminal_ground_safe(status, now)
        return status.mission_state in _RETURN_ACK_STATES

    def _return_retry_actions(
        self, now: float, reason: str
    ) -> Tuple[DispatchAction, ...]:
        """Retry RETURN only where fresh status has not acknowledged it."""

        actions = []
        for index in UAV_INDICES:
            status = self._statuses.get(index)
            terminal = bool(
                status is not None and self._terminal_ground_safe(status, now)
            )
            collision_held = bool(
                status is not None
                and status.mission_state == "HOLDING"
                and index in self._collision_holds
            )
            if (
                not terminal
                and not collision_held
                and not self._return_acknowledged(status, now)
            ):
                actions.append(
                    DispatchAction(
                        "DIRECTIVE", index, reason, directive="RETURN"
                    )
                )
        return tuple(actions)

    def _prearm_health_assessment(
        self, now: float, require_all_grounded: bool
    ) -> Tuple[str, Tuple[int, ...]]:
        """Return a hard problem and eligible bounded readiness dropouts.

        ``healthy`` is the hard-health signal in this gate; an adapter must not
        clear it solely because ``perception_ready`` is false.  Consequently a
        watchdog, timing, pose, connection, transform, plan, or vehicle fault
        can never enter the grace path.

        Initial START/STAGE/COMMIT/first-RELEASE barriers remain strict for the
        complete ground-readiness contract.  Only after one RELEASE has been
        positively acknowledged may a still-unreleased, landed and disarmed
        adapter use the same bounded hold for a transient
        ``preflight_ready``/stability dropout.  Once a RELEASE RPC boundary has
        been crossed, the pre-arm-only fields no longer gate that vehicle;
        hard health and flight-state checks remain in force.
        """

        soft_readiness = []
        sequential_release_active = self.phase == "RELEASING" and bool(
            self._released
        )
        for index in UAV_INDICES:
            status = self._statuses.get(index)
            if status is None:
                return "uav{} status is missing".format(index), ()
            if status.received_at > now:
                return "uav{} status timestamp is in the future".format(index), ()
            if now - status.received_at > self.status_timeout_sec:
                return "uav{} status is stale".format(index), ()
            if not status.connected:
                return "uav{} is disconnected".format(index), ()
            if not status.healthy or status.mission_state in _FAULT_STATES:
                return "uav{} is hard unhealthy: {}".format(
                    index, status.failure_reason or status.mission_state
                ), ()
            if not status.transform_ready:
                return "uav{} map transform is not ready".format(index), ()
            if status.plan_hash and status.plan_hash != self.plan.plan_hash:
                return "uav{} reports a different plan hash".format(index), ()
            if require_all_grounded and (status.armed or not status.landed):
                return "uav{} must be confirmed landed and disarmed".format(index), ()
            release_permitted = index in self._release_attempted
            if (
                self.phase == "RELEASING"
                and not release_permitted
                and (status.armed or not status.landed)
            ):
                return (
                    "uav{} became armed or airborne before RELEASE authorization"
                    .format(index),
                    (),
                )
            if not status.perception_ready:
                eligible = (
                    not status.armed
                    and status.landed
                    and status.mission_state in _GROUNDED_PREARM_STATES
                )
                if not eligible:
                    return (
                        "uav{} perception loss is not eligible for grounded prearm hold"
                        .format(index),
                        (),
                    )
                soft_readiness.append(index)
                continue
            # ``healthy`` deliberately excludes soft perception readiness and
            # ground-settling time.  Every adapter which is still landed and
            # disarmed must therefore explicitly prove the complete local
            # preflight contract.  Once an aircraft is armed or airborne this
            # pre-arm-only contract no longer applies.
            grounded_prearm = not status.armed and status.landed
            if grounded_prearm and release_permitted:
                continue
            if grounded_prearm and not status.preflight_ready:
                if (
                    sequential_release_active
                    and status.mission_state in _GROUNDED_PREARM_STATES
                ):
                    soft_readiness.append(index)
                    continue
                return "uav{} preflight is not ready".format(index), ()
            if (
                grounded_prearm
                and status.preflight_stable_sec
                < self.preflight_stable_duration_sec
            ):
                if (
                    sequential_release_active
                    and status.mission_state in _GROUNDED_PREARM_STATES
                ):
                    soft_readiness.append(index)
                    continue
                return (
                    "uav{} preflight stable duration {:.3f}s is below "
                    "required {:.3f}s".format(
                        index,
                        status.preflight_stable_sec,
                        self.preflight_stable_duration_sec,
                    ),
                    (),
                )
        return "", tuple(soft_readiness)

    def _start_or_update_prearm_hold(
        self, now: float, uav_indices: Tuple[int, ...]
    ) -> None:
        if not self._prearm_hold_active:
            hold_timeout = (
                self.sequential_release_prearm_hold_sec
                if self.phase == "RELEASING"
                else self.prearm_perception_hold_sec
            )
            self._prearm_hold_started_at = now
            self._prearm_hold_timeout_sec = hold_timeout
            self._prearm_hold_deadline = now + hold_timeout
            self._prearm_hold_operational_phase = self.phase
            self._prearm_hold_resume_reason = self.reason
        self._prearm_hold_active = True
        self._prearm_hold_outcome = "ACTIVE"
        self._prearm_hold_uav_indices = tuple(sorted(uav_indices))
        self._prearm_hold_last_observed_at = now
        elapsed = now - self._prearm_hold_started_at
        remaining = max(0.0, self._prearm_hold_deadline - now)
        self.reason = (
            "grounded prearm readiness hold for uav{}; "
            "elapsed={:.3f}s remaining={:.3f}s deadline={:.6f}"
        ).format(
            ",".join(str(index) for index in self._prearm_hold_uav_indices),
            elapsed,
            remaining,
            self._prearm_hold_deadline,
        )

    def _finish_prearm_hold(self, outcome: str, now: float) -> None:
        if not self._prearm_hold_active:
            return
        self._prearm_hold_active = False
        self._prearm_hold_outcome = outcome
        self._prearm_hold_last_observed_at = now
        if outcome == "RECOVERED":
            self.reason = self._prearm_hold_resume_reason

    def _prearm_gate(
        self, now: float, require_all_grounded: bool
    ) -> Tuple[str, str]:
        """Return ``OK``, ``HOLD``, ``TIMEOUT`` or ``HARD``.

        The deadline is anchored to the first dropout and never extended when
        the affected UAV set changes.
        """

        hard_problem, soft_readiness = self._prearm_health_assessment(
            now, require_all_grounded
        )
        if hard_problem:
            if self._prearm_hold_active:
                self._finish_prearm_hold("HARD_FAILURE", now)
            return "HARD", hard_problem
        # Once a hold exists, its exact monotonic deadline is terminal even if
        # the current sample reports recovery.  Accepting a sample at or after
        # the deadline would make the documented fixed bound dependent
        # on callback ordering.
        if self._prearm_hold_active and now >= self._prearm_hold_deadline:
            reason = (
                "grounded prearm readiness hold timed out after {:.3f}s for uav{}"
            ).format(
                self._prearm_hold_timeout_sec,
                ",".join(str(index) for index in self._prearm_hold_uav_indices),
            )
            self._finish_prearm_hold("TIMED_OUT", now)
            self.reason = reason
            return "TIMEOUT", reason
        if not soft_readiness:
            if self._prearm_hold_active:
                self._finish_prearm_hold("RECOVERED", now)
            return "OK", ""
        self._start_or_update_prearm_hold(now, soft_readiness)
        return "HOLD", self.reason

    def _prearm_failure(
        self, decision: str, reason: str, force_return: bool
    ) -> TransitionResult:
        if decision not in ("HARD", "TIMEOUT"):
            raise ValueError("prearm failure requires HARD or TIMEOUT")
        if force_return or any(
            status.armed or not status.landed for status in self._statuses.values()
        ):
            return self._return_all(reason, failure=True)
        return self._ground_failure(reason)

    def _terminal_ground_safe(self, status: UavControlStatus, now: float) -> bool:
        """Require a fresh explicit transaction-safe terminal state."""

        states = (
            _POST_RELEASE_GROUND_TERMINAL_STATES
            if status.uav_index in self._release_attempted
            else _GROUND_TERMINAL_STATES
        )
        return bool(
            status.received_at <= now
            and now - status.received_at <= self.status_timeout_sec
            and status.connected
            and status.landed
            and not status.armed
            and status.mission_state in states
        )

    def _actions(self, kind: str, reason: str) -> Tuple[DispatchAction, ...]:
        return tuple(
            DispatchAction(
                kind=kind,
                uav_index=index,
                reason=reason,
                segments=self.plan.segments_by_uav[index] if kind == "STAGE" else (),
            )
            for index in UAV_INDICES
        )

    def _direct_all(self, directive: str, reason: str) -> Tuple[DispatchAction, ...]:
        return tuple(
            DispatchAction("DIRECTIVE", index, reason, directive=directive)
            for index in UAV_INDICES
        )

    def _ground_failure(self, reason: str) -> TransitionResult:
        if self._prearm_hold_active:
            self._finish_prearm_hold("HARD_FAILURE", self._last_now or 0.0)
        self.phase = "FAILED_GROUNDED"
        self.reason = reason
        self.failure_latched = True
        self._pending_release = None
        return TransitionResult(False, reason, self._direct_all("CANCEL_GROUNDED", reason))

    def _return_all(self, reason: str, failure: bool) -> TransitionResult:
        if self._prearm_hold_active:
            self._finish_prearm_hold("HARD_FAILURE", self._last_now or 0.0)
        self.phase = "RETURNING"
        self.reason = reason
        self.failure_latched = self.failure_latched or failure
        self._pending_release = None
        # RETURN supersedes any collision HOLD at every adapter.  Retaining a
        # local hold marker would make the next RETURNING tick emit RESUME;
        # an adapter already in RETURN_TO_HOLD correctly rejects that command,
        # creating a permanent retry loop ahead of landing orchestration.
        self._collision_holds.clear()
        return TransitionResult(True, reason, self._direct_all("RETURN", reason))

    def _collision_actions(self) -> Optional[TransitionResult]:
        armed = [
            status for status in self._statuses.values()
            if status.armed and not status.landed
        ]
        caution = []
        warning = False
        for first_index, first in enumerate(armed):
            for second in armed[first_index + 1:]:
                horizontal = math.hypot(
                    first.position_x - second.position_x,
                    first.position_y - second.position_y,
                )
                vertical = abs(first.position_z - second.position_z)
                if horizontal < 15.0 and vertical < 3.0:
                    return self._return_all(
                        "critical fleet separation breach between uav{} and uav{}".format(
                            first.uav_index, second.uav_index
                        ),
                        failure=True,
                    )
                if horizontal < 30.0 and vertical < 3.0:
                    caution.append(max(first.uav_index, second.uav_index))
                if horizontal < 50.0 and vertical < 3.0:
                    warning = True
        actions = []
        for index in sorted(set(caution) - self._collision_holds):
            self._collision_holds.add(index)
            actions.append(DispatchAction(
                "DIRECTIVE", index, "horizontal separation below 30 m",
                directive="HOLD",
            ))
        if not caution and self._collision_holds and not warning:
            for index in sorted(self._collision_holds):
                actions.append(DispatchAction(
                    "DIRECTIVE", index, "horizontal separation restored above 50 m",
                    directive="RESUME",
                ))
            self._collision_holds.clear()
        if warning and not actions:
            self.reason = "fleet separation warning below 50 m"
        return TransitionResult(True, self.reason, tuple(actions)) if actions else None

    def begin(self, now: float) -> TransitionResult:
        timestamp = self._accept_now(now)
        if not self.authorized:
            return TransitionResult(False, self.reason)
        if self.phase != "WAITING_READY":
            return TransitionResult(False, "fleet state is {}".format(self.phase))
        decision, problem = self._prearm_gate(timestamp, require_all_grounded=True)
        if decision == "HOLD":
            return TransitionResult(False, problem)
        if decision in ("HARD", "TIMEOUT"):
            # An ordinary invalid initial preflight remains a local rejection.
            # Once begin() has entered an explicit hold, a subsequent hard
            # fault becomes the required coordinated fleet RETURN.
            if decision == "TIMEOUT":
                return self._prearm_failure(decision, problem, force_return=False)
            if self._prearm_hold_outcome == "HARD_FAILURE":
                return self._prearm_failure(decision, problem, force_return=True)
            self.reason = problem
            return TransitionResult(False, problem)
        self.phase = "STAGING"
        self.reason = "staging the same audited plan on all three vehicles"
        return TransitionResult(True, self.reason, self._actions("STAGE", self.reason))

    def record_stage_result(
        self,
        uav_index: int,
        accepted: bool,
        returned_hash: str,
        reason: str,
        now: float,
    ) -> TransitionResult:
        self._accept_now(now)
        index = _uav_index(uav_index)
        if self.phase != "STAGING" or index in self._staged:
            return self._ground_failure("unexpected stage response from uav{}".format(index))
        if type(accepted) is not bool:
            raise ValueError("accepted must be boolean")
        if not accepted or returned_hash != self.plan.plan_hash:
            return self._ground_failure(
                "uav{} stage failed: {}".format(index, reason or "hash mismatch")
            )
        self._staged.add(index)
        if self._staged == set(UAV_INDICES):
            self.phase = "STAGED"
            self.reason = "all three vehicles staged the identical plan hash"
        return TransitionResult(True, self.reason)

    def begin_commit(self, now: float) -> TransitionResult:
        timestamp = self._accept_now(now)
        if not self.authorized or self.phase != "STAGED":
            return TransitionResult(False, "fleet state is {}".format(self.phase))
        decision, problem = self._prearm_gate(timestamp, require_all_grounded=True)
        if decision == "HOLD":
            return TransitionResult(False, problem)
        if decision in ("HARD", "TIMEOUT"):
            return self._prearm_failure(decision, problem, force_return=False)
        self.phase = "COMMITTING"
        self.reason = "committing the staged plan on all three vehicles"
        return TransitionResult(True, self.reason, self._actions("COMMIT", self.reason))

    def record_commit_result(
        self,
        uav_index: int,
        accepted: bool,
        returned_hash: str,
        reason: str,
        now: float,
    ) -> TransitionResult:
        self._accept_now(now)
        index = _uav_index(uav_index)
        if self.phase != "COMMITTING" or index in self._committed:
            return self._ground_failure("unexpected commit response from uav{}".format(index))
        if type(accepted) is not bool:
            raise ValueError("accepted must be boolean")
        if not accepted or returned_hash != self.plan.plan_hash:
            return self._ground_failure(
                "uav{} commit failed: {}".format(index, reason or "hash mismatch")
            )
        self._committed.add(index)
        if self._committed == set(UAV_INDICES):
            self.phase = "COMMITTED"
            self.reason = "all three vehicles committed the identical plan hash"
        return TransitionResult(True, self.reason)

    def start_release(self, now: float) -> TransitionResult:
        timestamp = self._accept_now(now)
        if not self.authorized or self.phase != "COMMITTED":
            return TransitionResult(False, "fleet state is {}".format(self.phase))
        decision, problem = self._prearm_gate(timestamp, require_all_grounded=True)
        if decision == "HOLD":
            return TransitionResult(False, problem)
        if decision in ("HARD", "TIMEOUT"):
            return self._prearm_failure(decision, problem, force_return=False)
        first = self.plan.takeoff_order[0]
        self.phase = "RELEASING"
        self.reason = "sequential takeoff release started"
        self._pending_release = first
        self._release_attempted.add(first)
        return TransitionResult(
            True,
            self.reason,
            (DispatchAction("RELEASE", first, self.reason),),
        )

    def record_release_result(
        self, uav_index: int, accepted: bool, reason: str, now: float
    ) -> TransitionResult:
        self._accept_now(now)
        index = _uav_index(uav_index)
        if self.phase != "RELEASING" or self._pending_release != index:
            return self._return_all(
                "unexpected release response from uav{}".format(index), failure=True
            )
        self._pending_release = None
        if type(accepted) is not bool:
            raise ValueError("accepted must be boolean")
        if not accepted:
            return self._return_all(
                "uav{} release failed: {}".format(index, reason or "rejected"),
                failure=True,
            )
        self._released.add(index)
        if self._released == set(UAV_INDICES):
            self.phase = "ACTIVE"
            self.reason = "all three vehicles released in the audited order"
        return TransitionResult(True, self.reason)

    def force_return(self, now: float, reason: str) -> TransitionResult:
        self._accept_now(now)
        if not self.authorized:
            return TransitionResult(False, self.reason)
        if self.phase in ("WAITING_READY", "STAGING", "STAGED", "COMMITTING", "COMMITTED"):
            return self._ground_failure(reason or "fleet cancelled before takeoff")
        if self.phase in ("RELEASING", "ACTIVE"):
            return self._return_all(reason or "operator requested fleet return", failure=False)
        if self.phase == "RETURNING":
            return TransitionResult(True, "fleet return is already active")
        return TransitionResult(False, "fleet state is {}".format(self.phase))

    def enforce_mission_budget(self, mission_elapsed_sec: float) -> TransitionResult:
        """Force a normal coordinated return before the competition deadline.

        The caller supplies ROS simulation-time elapsed since the first
        accepted RELEASE.  Health/status freshness deliberately continues to
        use monotonic wall time.  Keeping the clocks separate prevents a slow
        Gazebo GUI from consuming competition time while still detecting a
        stalled ROS process in real time.
        """

        elapsed = _finite(mission_elapsed_sec, "mission_elapsed_sec")
        if elapsed < 0.0:
            raise ValueError("mission_elapsed_sec cannot be negative")
        if (
            self._last_mission_elapsed_sec is not None
            and elapsed < self._last_mission_elapsed_sec
        ):
            return self._return_all(
                "ROS simulation mission clock moved backwards", failure=True
            )
        self._last_mission_elapsed_sec = elapsed
        if (
            self.phase in ("RELEASING", "ACTIVE")
            and elapsed >= self.search_time_limit_sec
        ):
            return self._return_all(
                "search budget reached at {:.1f}s; preserving {:.1f}s for return and landing"
                .format(elapsed, self.landing_reserve_sec),
                failure=False,
            )
        return TransitionResult(True, self.reason)

    def retry_return(
        self, now: float, reason: str, latch_failure: bool = True
    ) -> TransitionResult:
        """Explicitly re-fanout RETURN after a safety-directive RPC failure."""

        self._accept_now(now)
        if type(latch_failure) is not bool:
            raise ValueError("latch_failure must be boolean")
        if not self.authorized:
            return TransitionResult(False, self.reason)
        if self.phase in ("RELEASING", "ACTIVE", "RETURNING"):
            return self._return_all(
                reason or "retrying coordinated fleet return",
                failure=self.failure_latched or latch_failure,
            )
        return self.force_return(now, reason)

    def record_directive_result(
        self,
        action: DispatchAction,
        accepted: bool,
        now: float,
    ) -> TransitionResult:
        """Commit or roll back optimistic directive bookkeeping.

        Directive RPC timeouts have an unknown remote outcome.  All directives
        are idempotent at the vehicle adapter, so rolling local bookkeeping
        back makes the next status-driven tick retry safely.  A late remote
        success is then reconciled from the reported mission state.
        """

        self._accept_now(now)
        if not isinstance(action, DispatchAction) or action.kind != "DIRECTIVE":
            raise ValueError("directive result requires a DIRECTIVE action")
        if type(accepted) is not bool:
            raise ValueError("accepted must be boolean")
        if accepted:
            return TransitionResult(True, self.reason)

        if action.directive == "LAND_CLEARANCE":
            self._landing_clearance_sent.discard(action.uav_index)
        elif action.directive == "HOLD":
            self._collision_holds.discard(action.uav_index)
        elif action.directive == "RESUME":
            self._collision_holds.add(action.uav_index)
        self.failure_latched = True
        self.reason = "uav{} {} directive was rejected or timed out".format(
            action.uav_index, action.directive
        )
        return TransitionResult(False, self.reason)

    def tick(self, now: float) -> TransitionResult:
        timestamp = self._accept_now(now)
        if not self.authorized:
            return TransitionResult(False, self.reason)

        release_readiness_hold_reason = ""
        if self.phase == "WAITING_READY" and self._prearm_hold_active:
            decision, problem = self._prearm_gate(
                timestamp, require_all_grounded=True
            )
            if decision == "HOLD":
                return TransitionResult(True, problem)
            if decision in ("HARD", "TIMEOUT"):
                # A start attempt already entered an auditable hold.  A hard
                # fault during that interval is a coordinated safety event.
                return self._prearm_failure(
                    decision,
                    problem,
                    force_return=decision == "HARD",
                )
        elif self.phase in ("STAGING", "STAGED", "COMMITTING", "COMMITTED"):
            decision, problem = self._prearm_gate(
                timestamp, require_all_grounded=True
            )
            if decision == "HOLD":
                return TransitionResult(True, problem)
            if decision in ("HARD", "TIMEOUT"):
                return self._prearm_failure(decision, problem, force_return=False)
        elif self.phase == "RELEASING":
            decision, problem = self._prearm_gate(
                timestamp, require_all_grounded=False
            )
            if decision == "HOLD":
                # A readiness hold suppresses only the next RELEASE. Collision
                # safety remains higher priority and must still be evaluated
                # for aircraft which have already left the origin.
                release_readiness_hold_reason = problem
            if decision in ("HARD", "TIMEOUT"):
                return self._prearm_failure(decision, problem, force_return=True)
        elif self.phase == "ACTIVE":
            problem = self._status_problem(timestamp, preflight=False)
            if problem:
                self.failure_latched = True
                self.reason = problem
                return self._return_all(problem, failure=True)
        elif self.phase == "RETURNING":
            blocking_problem, advisory_problem = self._returning_health_assessment(
                timestamp
            )
            problem = blocking_problem or advisory_problem
            if problem:
                self.failure_latched = True
                self.reason = problem
            if blocking_problem:
                retry = self._return_retry_actions(timestamp, blocking_problem)
                return TransitionResult(True, self.reason, retry)

        if self.phase in ("RELEASING", "ACTIVE", "RETURNING"):
            collision = self._collision_actions()
            if collision is not None:
                return collision

        if self.phase == "RELEASING" and self._collision_holds:
            # An already-issued collision HOLD remains a release barrier until
            # separation exceeds the 50 m resume threshold.  _collision_actions
            # emits RESUME on that transition, so RELEASE can occur only on a
            # later tick after the directive transaction has been reconciled.
            if release_readiness_hold_reason:
                # Keep the readiness hold's elapsed/deadline evidence visible
                # while also reporting why collision safety is the stronger
                # release barrier on this tick.
                self.reason = (
                    release_readiness_hold_reason
                    + "; collision HOLD remains active"
                )
            return TransitionResult(True, self.reason)

        if release_readiness_hold_reason:
            # Restore the auditable monotonic hold reason if a 30--50 m warning
            # updated the shared reason without producing a collision action.
            self.reason = release_readiness_hold_reason
            return TransitionResult(True, release_readiness_hold_reason)

        if self.phase == "RELEASING" and self._pending_release is None:
            next_position = len(self._released)
            if next_position < len(self.plan.takeoff_order):
                previous = self.plan.takeoff_order[next_position - 1]
                previous_status = self._statuses.get(previous)
                if previous_status is not None and previous_status.origin_clear:
                    next_uav = self.plan.takeoff_order[next_position]
                    self._pending_release = next_uav
                    self._release_attempted.add(next_uav)
                    reason = "uav{} is clear of the origin; releasing uav{}".format(
                        previous, next_uav
                    )
                    self.reason = reason
                    return TransitionResult(
                        True, reason, (DispatchAction("RELEASE", next_uav, reason),)
                    )

        if self.phase == "ACTIVE" and all(
            self._statuses[index].mission_state in _ROUTE_COMPLETE_STATES
            for index in UAV_INDICES
        ):
            return self._return_all("all coverage routes are complete", failure=False)

        if self.phase == "RETURNING":
            if all(
                self._statuses.get(index) is not None
                and self._terminal_ground_safe(self._statuses[index], timestamp)
                for index in UAV_INDICES
            ):
                self.phase = "COMPLETE"
                self.reason = (
                    "all three vehicles landed and disarmed after a latched failure: "
                    + self.reason
                    if self.failure_latched
                    else "all three vehicles landed and disarmed"
                )
                return TransitionResult(True, self.reason)
            # Team service calls can fail transiently while Gazebo is heavily
            # loaded. Reissue RETURN until every airborne adapter reports a
            # return/landing state. Collision-held vehicles remain held until
            # the separation controller explicitly resumes them.
            retry = self._return_retry_actions(
                timestamp,
                "retry coordinated fleet return until acknowledged",
            )
            if retry:
                return TransitionResult(True, self.reason, retry)
            for position, index in enumerate(self.plan.landing_order):
                status = self._statuses.get(index)
                if status is None or (status.landed and not status.armed):
                    continue
                previous_indices = self.plan.landing_order[:position]
                previous_safe = all(
                    self._statuses.get(previous) is not None
                    and self._terminal_ground_safe(
                        self._statuses[previous], timestamp
                    )
                    for previous in previous_indices
                )
                if (
                    previous_safe
                    and status.mission_state in _LANDING_WAIT_STATES
                    and index not in self._landing_clearance_sent
                ):
                    self._landing_clearance_sent.add(index)
                    reason = "sequential landing clearance for uav{}".format(index)
                    return TransitionResult(
                        True,
                        reason,
                        (
                            DispatchAction(
                                "DIRECTIVE",
                                index,
                                reason,
                                directive="LAND_CLEARANCE",
                            ),
                        ),
                    )
                break

        return TransitionResult(True, self.reason)

    def snapshot(self) -> FleetControlSnapshot:
        visible_phase = "PREARM_HOLD" if self._prearm_hold_active else self.phase
        return FleetControlSnapshot(
            phase=visible_phase,
            operational_phase=self.phase,
            authorized=self.authorized,
            started=self.phase not in ("DISABLED", "WAITING_READY"),
            failure_latched=self.failure_latched,
            reason=self.reason,
            prearm_hold_active=self._prearm_hold_active,
            prearm_hold_outcome=self._prearm_hold_outcome,
            prearm_hold_operational_phase=self._prearm_hold_operational_phase,
            prearm_hold_uav_indices=self._prearm_hold_uav_indices,
            prearm_hold_started_at=self._prearm_hold_started_at,
            prearm_hold_deadline=self._prearm_hold_deadline,
            prearm_hold_last_observed_at=self._prearm_hold_last_observed_at,
            statuses=tuple(
                self._statuses[index] for index in UAV_INDICES if index in self._statuses
            ),
        )


def maximum_segment_length(plan: FleetPlan) -> float:
    maximum = 0.0
    for segments in plan.segments_by_uav.values():
        for segment in segments:
            for first, second in zip(segment.points, segment.points[1:]):
                maximum = max(maximum, _polyline_length((first, second)))
    return maximum


def route_length_by_uav(plan: FleetPlan) -> Dict[int, float]:
    return {
        index: sum(item.estimated_length_m for item in plan.segments_by_uav[index])
        for index in UAV_INDICES
    }
