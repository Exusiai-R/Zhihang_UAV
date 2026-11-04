"""Fail-closed map-plan staging and world-to-local conversion for one UAV."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Optional, Sequence, Tuple

from .mission_core import PoseTarget, Waypoint


SEARCH_ALTITUDE_M = 26.0
TRANSIT_ALTITUDES_M = {0: 34.0, 1: 30.0, 2: 38.0}
Y_BANDS = {0: (300.0, 900.0), 1: (-300.0, 300.0), 2: (-900.0, -300.0)}
LANE_VISIT_ORDER_BY_UAV = {
    0: (0, 1, 3, 6, 7, 5, 4, 2),
    1: (7, 6, 3, 1, 0, 2, 4, 5),
    2: (7, 6, 4, 1, 0, 2, 3, 5),
}
CROSSHATCH_X_BY_UAV = {
    0: (200.0, 800.0, 1400.0),
    1: (400.0, 1000.0, 1600.0),
    2: (600.0, 1200.0, 1800.0),
}
# Updated after canonical generation in fleet_control_core.  These constants
# deliberately fail closed if either side of the staged-plan interface drifts.
P2_PLAN_ID = "p2-crosshatch-v5-972779cf5b315bf6"
P2_PLAN_HASH = "972779cf5b315bf6ab047f73e2ceaa4d65c8c9cec5b12feaf0c79f9f82e4c877"
# Dedicated recovery lanes keep all airborne waiting points more than 50 m
# apart.  Every hold remains inside the official 100 m takeoff/landing circle.
RETURN_CORRIDOR_X_M = {0: 80.0, 1: 120.0, 2: 80.0}
RETURN_HOLD_WORLD_XY = {0: (5.0, 55.0), 1: (45.0, 0.0), 2: (5.0, -55.0)}
MAX_ROUTE_STEP_M = 50.0


@dataclass(frozen=True)
class MapPoint:
    x: float
    y: float
    z: float
    yaw: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(float(value)) for value in (self.x, self.y, self.z, self.yaw)):
            raise ValueError("route points must be finite")


@dataclass(frozen=True)
class MapSegment:
    plan_id: str
    plan_hash: str
    uav_index: int
    lane_id: int
    segment_id: int
    generation: int
    frame_id: str
    transit_altitude_m: float
    estimated_length_m: float
    points: Tuple[MapPoint, ...]


@dataclass(frozen=True)
class FrozenLocalPlan:
    plan_id: str
    plan_hash: str
    generation: int
    waypoints: Tuple[Waypoint, ...]
    route_length_m: float


@dataclass(frozen=True)
class RigidTransform:
    """Transform from local ENU coordinates into the world/map frame."""

    translation: Tuple[float, float, float]
    quaternion: Tuple[float, float, float, float]

    def __post_init__(self) -> None:
        values = tuple(self.translation) + tuple(self.quaternion)
        if len(self.translation) != 3 or len(self.quaternion) != 4 or not all(
            math.isfinite(float(value)) for value in values
        ):
            raise ValueError("transform must contain finite xyz and xyzw")
        norm = math.sqrt(sum(float(value) ** 2 for value in self.quaternion))
        if not 0.999 <= norm <= 1.001:
            raise ValueError("transform quaternion must be normalized")

    @property
    def yaw(self) -> float:
        x, y, z, w = self.quaternion
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def world_to_local(self, point: MapPoint) -> MapPoint:
        tx, ty, tz = self.translation
        vector = (point.x - tx, point.y - ty, point.z - tz)
        rotated = _rotate(vector, _conjugate(self.quaternion))
        yaw = math.atan2(math.sin(point.yaw - self.yaw), math.cos(point.yaw - self.yaw))
        return MapPoint(rotated[0], rotated[1], rotated[2], yaw)

    def local_to_world(self, point: MapPoint) -> MapPoint:
        rotated = _rotate((point.x, point.y, point.z), self.quaternion)
        yaw = math.atan2(math.sin(point.yaw + self.yaw), math.cos(point.yaw + self.yaw))
        return MapPoint(
            rotated[0] + self.translation[0],
            rotated[1] + self.translation[1],
            rotated[2] + self.translation[2],
            yaw,
        )


def _conjugate(q):
    return (-q[0], -q[1], -q[2], q[3])


def _multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _rotate(vector, quaternion):
    rotated = _multiply(_multiply(quaternion, (vector[0], vector[1], vector[2], 0.0)), _conjugate(quaternion))
    return rotated[:3]


def _distance(first: MapPoint, second: MapPoint) -> float:
    return math.sqrt((first.x - second.x) ** 2 + (first.y - second.y) ** 2 + (first.z - second.z) ** 2)


def _resample(points: Sequence[MapPoint], maximum_step_m: float = 50.0) -> Tuple[MapPoint, ...]:
    if not math.isfinite(float(maximum_step_m)) or maximum_step_m <= 0.0:
        raise ValueError("maximum_step_m must be positive and finite")
    if not points:
        return ()
    output = [points[0]]
    for first, second in zip(points, points[1:]):
        distance = _distance(first, second)
        if distance <= 1e-9:
            continue
        pieces = int(math.ceil(distance / maximum_step_m - 1e-12))
        yaw = math.atan2(second.y - first.y, second.x - first.x)
        for index in range(1, pieces + 1):
            ratio = float(index) / pieces
            output.append(MapPoint(
                first.x + (second.x - first.x) * ratio,
                first.y + (second.y - first.y) * ratio,
                first.z + (second.z - first.z) * ratio,
                yaw,
            ))
    return tuple(output)


def _validate_digest(value: str) -> None:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError("plan_hash must be 64 hexadecimal characters")
    try:
        int(value, 16)
    except ValueError:
        raise ValueError("plan_hash must be 64 hexadecimal characters")


def _expected_lane_points(uav_index: int, lane_id: int) -> Tuple[MapPoint, ...]:
    if lane_id >= 8:
        cross_index = lane_id - 8
        if cross_index not in (0, 1, 2):
            raise ValueError("crosshatch segment ID must be 8 through 10")
        x = CROSSHATCH_X_BY_UAV[uav_index][cross_index]
        start_y, end_y = (
            (-900.0, 900.0) if cross_index % 2 == 0
            else (900.0, -900.0)
        )
        if cross_index == 0:
            previous_lane = 7
            previous_physical = LANE_VISIT_ORDER_BY_UAV[uav_index][previous_lane]
            y_min, _ = Y_BANDS[uav_index]
            previous_y = y_min + (previous_physical + 0.5) * 75.0
            previous_x = 120.0 if previous_lane % 2 else 1880.0
            previous_end = MapPoint(
                previous_x,
                previous_y,
                SEARCH_ALTITUDE_M,
                math.atan2(start_y - previous_y, x - previous_x),
            )
        else:
            previous_x = CROSSHATCH_X_BY_UAV[uav_index][cross_index - 1]
            previous_y = 900.0 if (cross_index - 1) % 2 == 0 else -900.0
            previous_end = MapPoint(previous_x, previous_y, SEARCH_ALTITUDE_M, 0.0)
        return _resample((
            previous_end,
            MapPoint(x, start_y, SEARCH_ALTITUDE_M, 0.0),
            MapPoint(x, end_y, SEARCH_ALTITUDE_M, 0.0),
        ))
    y_min, _y_max = Y_BANDS[uav_index]
    visit_order = LANE_VISIT_ORDER_BY_UAV[uav_index]
    physical_lane_id = visit_order[lane_id]
    y = y_min + (physical_lane_id + 0.5) * 75.0
    start_x, end_x = (
        (120.0, 1880.0)
        if lane_id % 2 == 0
        else (1880.0, 120.0)
    )
    lane_start = MapPoint(start_x, y, SEARCH_ALTITUDE_M, 0.0)
    lane_end = MapPoint(end_x, y, SEARCH_ALTITUDE_M, 0.0)
    if lane_id == 0:
        return _resample((lane_start, lane_end))
    previous_physical_lane_id = visit_order[lane_id - 1]
    previous_y = y_min + (previous_physical_lane_id + 0.5) * 75.0
    previous_start_x, previous_end_x = (
        (120.0, 1880.0)
        if (lane_id - 1) % 2 == 0
        else (1880.0, 120.0)
    )
    previous_x = previous_end_x
    previous_end = MapPoint(
        previous_x,
        previous_y,
        SEARCH_ALTITUDE_M,
        math.atan2(y - previous_y, 0.0),
    )
    return _resample((previous_end, lane_start, lane_end))


def _same_point(first: MapPoint, second: MapPoint, tolerance: float = 1e-6) -> bool:
    yaw_error = math.atan2(
        math.sin(first.yaw - second.yaw),
        math.cos(first.yaw - second.yaw),
    )
    return (
        abs(first.x - second.x) <= tolerance
        and abs(first.y - second.y) <= tolerance
        and abs(first.z - second.z) <= tolerance
        and abs(yaw_error) <= tolerance
    )


def validate_p2_segments(uav_index: int, segments: Sequence[MapSegment]) -> None:
    if isinstance(uav_index, bool) or not isinstance(uav_index, int) or uav_index not in (0, 1, 2):
        raise ValueError("uav_index must be one of 0, 1, 2")
    if len(segments) != 11:
        raise ValueError("P2 crosshatch coverage requires exactly eleven segments per UAV")
    if {item.lane_id for item in segments} != set(range(11)):
        raise ValueError("segment IDs must be exactly 0 through 10")
    if {item.segment_id for item in segments} != set(range(11)) or any(
        item.segment_id != item.lane_id for item in segments
    ):
        raise ValueError("segment IDs must match lane IDs 0 through 10")
    first = segments[0]
    if not isinstance(first.plan_id, str) or not first.plan_id.strip():
        raise ValueError("plan_id must not be empty")
    _validate_digest(first.plan_hash)
    if first.plan_id != P2_PLAN_ID or first.plan_hash != P2_PLAN_HASH:
        raise ValueError("unsupported P2 plan identity")
    expected_transit = TRANSIT_ALTITUDES_M[uav_index]
    y_min, y_max = Y_BANDS[uav_index]
    for segment in segments:
        if (
            isinstance(segment.generation, bool)
            or not isinstance(segment.generation, int)
            or segment.generation < 0
        ):
            raise ValueError("generation must be a non-negative integer")
        if (
            segment.uav_index != uav_index
            or segment.plan_id != first.plan_id
            or segment.plan_hash != first.plan_hash
            or segment.generation != 0
            or segment.frame_id.lstrip("/") != "map"
        ):
            raise ValueError("segment identity or map frame is inconsistent")
        if not math.isfinite(float(segment.transit_altitude_m)):
            raise ValueError("segment transit altitude must be finite")
        if abs(float(segment.transit_altitude_m) - expected_transit) > 1e-6:
            raise ValueError("segment transit altitude disagrees with the audited UAV layer")
        if (
            not math.isfinite(float(segment.estimated_length_m))
            or segment.estimated_length_m <= 0.0
        ):
            raise ValueError("segment estimated length must be positive and finite")
        if len(segment.points) < 2:
            raise ValueError("every segment must contain at least two points")
        for point in segment.points:
            if segment.lane_id < 8:
                inside = 119.999 <= point.x <= 1880.001 and y_min <= point.y <= y_max
            else:
                inside = 119.999 <= point.x <= 1880.001 and -900.001 <= point.y <= 900.001
            if not inside:
                raise ValueError("search point is outside its audited envelope")
            if abs(point.z - SEARCH_ALTITUDE_M) > 1e-6:
                raise ValueError("search point altitude must be exactly 26 m")
        if any(_distance(a, b) > 50.001 for a, b in zip(segment.points, segment.points[1:])):
            raise ValueError("search polyline contains a segment longer than 50 m")
        measured = sum(_distance(a, b) for a, b in zip(segment.points, segment.points[1:]))
        if abs(measured - segment.estimated_length_m) > max(1.0, 0.01 * measured):
            raise ValueError("segment estimated length disagrees with its polyline")
        expected_points = _expected_lane_points(uav_index, segment.lane_id)
        if len(segment.points) != len(expected_points) or any(
            not _same_point(actual, expected)
            for actual, expected in zip(segment.points, expected_points)
        ):
            raise ValueError("segment polyline does not match the audited P2 plan hash")


def build_local_fleet_plan(
    uav_index: int,
    segments: Sequence[MapSegment],
    transform: RigidTransform,
    local_home: MapPoint,
) -> FrozenLocalPlan:
    ordered = tuple(sorted(segments, key=lambda item: item.lane_id))
    validate_p2_segments(uav_index, ordered)
    search = []
    for segment in ordered:
        for point in segment.points:
            if not search or _distance(search[-1], point) > 1e-6:
                search.append(point)
    search = list(_resample(tuple(search)))
    home_world = transform.local_to_world(local_home)
    transit = TRANSIT_ALTITUDES_M[uav_index]
    corridor_x = RETURN_CORRIDOR_X_M[uav_index]
    hold_x, hold_y = RETURN_HOLD_WORLD_XY[uav_index]
    first = search[0]
    last = search[-1]
    outbound = _resample((
        MapPoint(home_world.x, home_world.y, transit, 0.0),
        MapPoint(hold_x, hold_y, transit, 0.0),
        MapPoint(corridor_x, hold_y, transit, 0.0),
        MapPoint(corridor_x, first.y, transit, 0.0),
        MapPoint(first.x, first.y, transit, 0.0),
        first,
    ))
    # The long east-west inbound leg must use each UAV's own hold_y, not
    # last.y.  All three routes finish at y=900; sharing a single y=900
    # inbound corridor caused a 5.7 m uav0/uav2 collision in the 20260814
    # full-qualification run.  Hold_y values 55/0/-55 keep the long legs
    # separated, and the same corridor_x/transit altitudes retain the
    # audited return geometry.
    inbound = _resample((
        last,
        MapPoint(last.x, last.y, transit, math.pi),
        MapPoint(last.x, hold_y, transit, math.pi),
        MapPoint(corridor_x, hold_y, transit, math.pi),
        MapPoint(hold_x, hold_y, transit, math.pi),
    ))
    world_route = tuple(outbound) + tuple(search[1:]) + tuple(inbound[1:])
    if len(world_route) > 1000 or any(_distance(a, b) > 50.001 for a, b in zip(world_route, world_route[1:])):
        raise ValueError("expanded fleet route exceeds bounded size or target step")
    local_route = tuple(transform.world_to_local(point) for point in world_route)
    waypoints = tuple(Waypoint(point.x, point.y, point.z, point.yaw, 0.0) for point in local_route)
    return FrozenLocalPlan(
        plan_id=ordered[0].plan_id,
        plan_hash=ordered[0].plan_hash,
        generation=ordered[0].generation,
        waypoints=waypoints,
        route_length_m=sum(_distance(a, b) for a, b in zip(world_route, world_route[1:])),
    )


def build_local_return_corridor(
    uav_index: int,
    transform: RigidTransform,
    local_current: MapPoint,
    local_home: MapPoint,
    audited_local_hold: MapPoint,
) -> Tuple[PoseTarget, ...]:
    """Build the bounded, altitude-layered P2 recovery corridor.

    The full search route is immutable, but a safety RETURN may be requested
    from any point along it.  Jumping directly to the fixed inbound hold can
    exceed the command sanitizer's 60 metre target bound.  This deterministic
    construction starts at the freshly observed vehicle pose, climbs in place
    to its audited UAV layer, then uses its dedicated corridor and immutable
    committed-plan hold.  The three holds are separated by more than 50 m and
    remain inside the official 100 m landing circle.  Every generated command
    step is at most 50 metres.  ``local_home`` is the live RELEASE home used
    for recovery envelope checks; it must never redefine the audited endpoint.
    """

    if (
        isinstance(uav_index, bool)
        or not isinstance(uav_index, int)
        or uav_index not in TRANSIT_ALTITUDES_M
    ):
        raise ValueError("uav_index must be one of 0, 1, 2")
    if not isinstance(transform, RigidTransform):
        raise ValueError("return corridor requires a rigid map transform")
    if not all(
        isinstance(point, MapPoint)
        for point in (local_current, local_home, audited_local_hold)
    ):
        raise ValueError(
            "return corridor requires finite local current/home/audited hold poses"
        )
    relative_radius = math.hypot(
        local_current.x - local_home.x,
        local_current.y - local_home.y,
    )
    relative_altitude = local_current.z - local_home.z
    if relative_radius > 2200.0 or not -5.0 <= relative_altitude <= 50.0:
        raise ValueError("current pose is outside the bounded fleet recovery envelope")

    current_world = transform.local_to_world(local_current)
    transit = TRANSIT_ALTITUDES_M[uav_index]
    corridor_x = RETURN_CORRIDOR_X_M[uav_index]
    hold_x, hold_y = RETURN_HOLD_WORLD_XY[uav_index]
    audited_world_hold = transform.local_to_world(audited_local_hold)
    hold_yaw_error = abs(
        math.atan2(
            math.sin(audited_world_hold.yaw - math.pi),
            math.cos(audited_world_hold.yaw - math.pi),
        )
    )
    if (
        abs(audited_world_hold.x - hold_x) > 1e-6
        or abs(audited_world_hold.y - hold_y) > 1e-6
        or abs(audited_world_hold.z - transit) > 1e-6
        or hold_yaw_error > 1e-6
    ):
        raise ValueError(
            "audited return hold must match the UAV's dedicated world hold, "
            "transit altitude, and west-facing yaw"
        )
    world_path = _resample(
        (
            current_world,
            MapPoint(
                current_world.x,
                current_world.y,
                transit,
                current_world.yaw,
            ),
            MapPoint(
                corridor_x,
                current_world.y,
                transit,
                math.pi,
            ),
            MapPoint(
                corridor_x,
                hold_y,
                transit,
                math.pi,
            ),
            audited_world_hold,
        ),
        maximum_step_m=MAX_ROUTE_STEP_M,
    )
    if not 2 <= len(world_path) <= 128:
        raise ValueError("return corridor exceeds its bounded point capacity")
    if any(
        _distance(first, second) > MAX_ROUTE_STEP_M + 1e-3
        for first, second in zip(world_path, world_path[1:])
    ):
        raise ValueError("return corridor contains an oversized target step")
    local_path = list(transform.world_to_local(point) for point in world_path)
    # Preserve the exact immutable float representation consumed by the
    # mission core.  The transformed world endpoint was already validated;
    # replacing its round-trip representation prevents numerical drift from
    # weakening the core's independent 1 mm endpoint invariant.
    local_path[-1] = audited_local_hold
    if any(
        _distance(first, second) > MAX_ROUTE_STEP_M + 1e-3
        for first, second in zip(local_path, local_path[1:])
    ):
        raise ValueError(
            "return corridor contains an oversized local target step"
        )
    if any(
        math.hypot(point.x - local_home.x, point.y - local_home.y) > 2200.0
        or not -0.2 <= point.z - local_home.z <= 45.0
        for point in local_path
    ):
        raise ValueError("return corridor leaves the command safety envelope")
    return tuple(
        PoseTarget(point.x, point.y, point.z, point.yaw) for point in local_path
    )


class FleetPlanStore:
    def __init__(self) -> None:
        self.staged: Optional[FrozenLocalPlan] = None
        self.committed: Optional[FrozenLocalPlan] = None
        self.released = False

    def stage(self, plan: FrozenLocalPlan) -> None:
        if self.committed is not None or self.released:
            raise RuntimeError("a committed/released plan cannot be replaced")
        self.staged = plan

    def commit(self, plan_id: str, plan_hash: str) -> FrozenLocalPlan:
        if self.staged is None or self.staged.plan_id != plan_id or self.staged.plan_hash != plan_hash:
            raise RuntimeError("commit identity does not match the staged plan")
        self.committed = self.staged
        return self.committed

    def validate_release(
        self, plan_id: str, plan_hash: str, generation: int
    ) -> FrozenLocalPlan:
        if self.committed is None:
            raise RuntimeError("no committed plan is available")
        if (
            self.committed.plan_id != plan_id
            or self.committed.plan_hash != plan_hash
            or self.committed.generation != generation
        ):
            raise RuntimeError("release identity does not match the committed plan")
        if self.released:
            raise RuntimeError("plan was already released")
        return self.committed

    def mark_released(
        self, plan_id: str, plan_hash: str, generation: int
    ) -> FrozenLocalPlan:
        plan = self.validate_release(plan_id, plan_hash, generation)
        self.released = True
        return plan

    def release(self, plan_id: str, plan_hash: str, generation: int) -> FrozenLocalPlan:
        """Atomically validate and mark a release for non-ROS callers."""

        return self.mark_released(plan_id, plan_hash, generation)

    def cancel_grounded(self) -> None:
        if self.released:
            raise RuntimeError("a released plan cannot be cancelled")
        self.staged = None
        self.committed = None
