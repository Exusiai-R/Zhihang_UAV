"""ROS-independent deterministic rectangular coverage planning.

No search boundary is hard-coded here.  Planning is refused until the caller
marks a finite rectangular boundary as verified and supplies a non-empty audit
reference.  This keeps现场/manual boundary confirmation outside algorithm code
while still making it part of every deterministic task identity.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from itertools import permutations, product
import json
import math
from typing import Any, Dict, Iterable, List, Sequence, Tuple


PLANNER_SCHEMA_VERSION = 2
UAV_COUNT = 3
MAX_ALLOWED_SEGMENT_M = 50.0
_EPSILON = 1e-9


@dataclass(frozen=True)
class Point2D:
    x: float
    y: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", float(self.x))
        object.__setattr__(self, "y", float(self.y))
        if not math.isfinite(self.x) or not math.isfinite(self.y):
            raise ValueError("route points must contain finite coordinates")


@dataclass(frozen=True)
class RectangleBoundary:
    """Axis-aligned planning boundary whose origin and axes are caller-owned."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    frame_id: str = "map"
    verified: bool = False
    verification_ref: str = ""

    def __post_init__(self) -> None:
        for name in ("x_min", "x_max", "y_min", "y_max"):
            value = float(getattr(self, name))
            object.__setattr__(self, name, value)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.x_max <= self.x_min:
            raise ValueError("x_max must be greater than x_min")
        if self.y_max <= self.y_min:
            raise ValueError("y_max must be greater than y_min")
        if not isinstance(self.verified, bool):
            raise ValueError("verified must be a boolean")
        if not isinstance(self.frame_id, str):
            raise ValueError("frame_id must be a string")
        if not isinstance(self.verification_ref, str):
            raise ValueError("verification_ref must be a string")
        object.__setattr__(self, "frame_id", self.frame_id.strip())
        object.__setattr__(self, "verification_ref", self.verification_ref.strip())
        if not self.frame_id:
            raise ValueError("frame_id must not be empty")

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    def require_verified(self) -> None:
        if not self.verified:
            raise ValueError("coverage planning requires an explicitly verified boundary")
        if not self.verification_ref:
            raise ValueError("verified boundary requires a non-empty verification_ref")

    def contains(self, point: Point2D, tolerance: float = _EPSILON) -> bool:
        return (
            self.x_min - tolerance <= point.x <= self.x_max + tolerance
            and self.y_min - tolerance <= point.y <= self.y_max + tolerance
        )


@dataclass(frozen=True)
class CoverageParameters:
    lane_spacing_m: float
    endpoint_margin_m: float
    cruise_speed_mps: float
    partition_axis: str = "x"
    max_segment_length_m: float = MAX_ALLOWED_SEGMENT_M

    def __post_init__(self) -> None:
        for name in (
            "lane_spacing_m",
            "endpoint_margin_m",
            "cruise_speed_mps",
            "max_segment_length_m",
        ):
            value = float(getattr(self, name))
            object.__setattr__(self, name, value)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.lane_spacing_m <= 0.0:
            raise ValueError("lane_spacing_m must be positive")
        if self.endpoint_margin_m < 0.0:
            raise ValueError("endpoint_margin_m cannot be negative")
        if self.cruise_speed_mps <= 0.0:
            raise ValueError("cruise_speed_mps must be positive")
        if self.max_segment_length_m <= 0.0:
            raise ValueError("max_segment_length_m must be positive")
        if self.max_segment_length_m > MAX_ALLOWED_SEGMENT_M:
            raise ValueError("max_segment_length_m cannot exceed 50 metres")
        axis = str(self.partition_axis).strip().lower()
        object.__setattr__(self, "partition_axis", axis)
        if axis not in ("x", "y"):
            raise ValueError("partition_axis must be 'x' or 'y'")


@dataclass(frozen=True)
class RoutePlan:
    task_id: str
    uav_index: int
    strip_index: int
    strip_boundary: RectangleBoundary
    partition_axis: str
    lane_count: int
    requested_lane_spacing_m: float
    maximum_cross_track_gap_m: float
    endpoint_margin_m: float
    waypoints: Tuple[Point2D, ...]
    route_length_m: float
    estimated_duration_sec: float
    max_segment_length_m: float
    route_reversed: bool = False


@dataclass(frozen=True)
class FleetCoveragePlan:
    boundary: RectangleBoundary
    parameters: CoverageParameters
    routes: Tuple[RoutePlan, ...]
    total_route_length_m: float
    estimated_makespan_sec: float


@dataclass(frozen=True)
class VehicleTerminal:
    """Known map-frame launch/recovery point for one aircraft."""

    uav_index: int
    start: Point2D
    finish: Point2D

    def __post_init__(self) -> None:
        if (
            isinstance(self.uav_index, bool)
            or not isinstance(self.uav_index, int)
            or self.uav_index not in range(UAV_COUNT)
        ):
            raise ValueError("uav_index must be 0, 1, or 2")
        if not isinstance(self.start, Point2D) or not isinstance(self.finish, Point2D):
            raise ValueError("vehicle terminals must be Point2D values")


@dataclass(frozen=True)
class CoverageMissionConstraints:
    """Manual-derived limits used to reject attractive but illegal routes."""

    coverage_radius_m: float
    usable_sensor_swath_m: float
    mission_time_limit_sec: float
    fixed_takeoff_landing_reserve_sec: float

    def __post_init__(self) -> None:
        for name in (
            "coverage_radius_m",
            "usable_sensor_swath_m",
            "mission_time_limit_sec",
            "fixed_takeoff_landing_reserve_sec",
        ):
            value = float(getattr(self, name))
            object.__setattr__(self, name, value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if self.fixed_takeoff_landing_reserve_sec >= self.mission_time_limit_sec:
            raise ValueError("takeoff/landing reserve must be below the mission time limit")


@dataclass(frozen=True)
class OptimizedFleetCoveragePlan:
    """Best deterministic candidate after exhaustive axis/assignment search."""

    plan: FleetCoveragePlan
    strip_by_uav: Tuple[int, int, int]
    reversed_by_uav: Tuple[bool, bool, bool]
    transit_length_by_uav_m: Tuple[float, float, float]
    mission_length_by_uav_m: Tuple[float, float, float]
    estimated_duration_by_uav_sec: Tuple[float, float, float]
    estimated_makespan_sec: float
    time_margin_sec: float
    coverage_guaranteed: bool
    sensor_swath_guaranteed: bool
    time_feasible: bool

    @property
    def formally_feasible(self) -> bool:
        return bool(
            self.coverage_guaranteed
            and self.sensor_swath_guaranteed
            and self.time_feasible
        )


def partition_three_strips(
    boundary: RectangleBoundary,
    partition_axis: str = "x",
) -> Tuple[RectangleBoundary, RectangleBoundary, RectangleBoundary]:
    """Split a verified rectangle into exactly three gap-free strips."""

    boundary.require_verified()
    axis = str(partition_axis).strip().lower()
    if axis not in ("x", "y"):
        raise ValueError("partition_axis must be 'x' or 'y'")

    strips: List[RectangleBoundary] = []
    if axis == "x":
        step = boundary.width / UAV_COUNT
        edges = [boundary.x_min, boundary.x_min + step, boundary.x_min + 2.0 * step, boundary.x_max]
        for index in range(UAV_COUNT):
            strips.append(
                RectangleBoundary(
                    edges[index],
                    edges[index + 1],
                    boundary.y_min,
                    boundary.y_max,
                    frame_id=boundary.frame_id,
                    verified=True,
                    verification_ref=boundary.verification_ref,
                )
            )
    else:
        step = boundary.height / UAV_COUNT
        edges = [boundary.y_min, boundary.y_min + step, boundary.y_min + 2.0 * step, boundary.y_max]
        for index in range(UAV_COUNT):
            strips.append(
                RectangleBoundary(
                    boundary.x_min,
                    boundary.x_max,
                    edges[index],
                    edges[index + 1],
                    frame_id=boundary.frame_id,
                    verified=True,
                    verification_ref=boundary.verification_ref,
                )
            )
    return tuple(strips)  # type: ignore[return-value]


def plan_boustrophedon_route(
    strip: RectangleBoundary,
    parameters: CoverageParameters,
    *,
    uav_index: int,
    strip_index: int,
) -> RoutePlan:
    """Create one alternating-lane route inside a verified strip.

    ``endpoint_margin_m`` applies at both ends of each long sweep lane.  Across
    the strip, lanes are centred in equal-width coverage cells; this avoids two
    neighbouring aircraft sharing the same partition-edge lane while keeping
    the maximum boundary-to-lane distance at half a cell.
    """

    strip.require_verified()
    if not isinstance(uav_index, int) or isinstance(uav_index, bool) or uav_index < 0:
        raise ValueError("uav_index must be a non-negative integer")
    if not isinstance(strip_index, int) or isinstance(strip_index, bool) or strip_index < 0:
        raise ValueError("strip_index must be a non-negative integer")

    if parameters.partition_axis == "x":
        cross_min, cross_max = strip.x_min, strip.x_max
        long_min, long_max = strip.y_min, strip.y_max
    else:
        cross_min, cross_max = strip.y_min, strip.y_max
        long_min, long_max = strip.x_min, strip.x_max

    long_start = long_min + parameters.endpoint_margin_m
    long_end = long_max - parameters.endpoint_margin_m
    if long_end <= long_start + _EPSILON:
        raise ValueError("endpoint margin leaves no positive-length sweep lane")

    cross_span = cross_max - cross_min
    lane_count = max(1, int(math.ceil(cross_span / parameters.lane_spacing_m - _EPSILON)))
    coverage_cell_width = cross_span / lane_count
    cross_positions = tuple(
        cross_min + (index + 0.5) * coverage_cell_width for index in range(lane_count)
    )

    raw: List[Point2D] = []
    for lane_index, cross in enumerate(cross_positions):
        forward = lane_index % 2 == 0
        first_long, second_long = (
            (long_start, long_end) if forward else (long_end, long_start)
        )
        if parameters.partition_axis == "x":
            raw.extend((Point2D(cross, first_long), Point2D(cross, second_long)))
        else:
            raw.extend((Point2D(first_long, cross), Point2D(second_long, cross)))

    waypoints = resample_route(raw, parameters.max_segment_length_m)
    if not waypoints or any(not strip.contains(point) for point in waypoints):
        raise RuntimeError("planner produced a waypoint outside its assigned strip")
    length = route_length(waypoints)
    task_id = _task_id(strip, parameters, uav_index=uav_index, strip_index=strip_index)
    return RoutePlan(
        task_id=task_id,
        uav_index=uav_index,
        strip_index=strip_index,
        strip_boundary=strip,
        partition_axis=parameters.partition_axis,
        lane_count=lane_count,
        requested_lane_spacing_m=parameters.lane_spacing_m,
        maximum_cross_track_gap_m=coverage_cell_width,
        endpoint_margin_m=parameters.endpoint_margin_m,
        waypoints=waypoints,
        route_length_m=length,
        estimated_duration_sec=length / parameters.cruise_speed_mps,
        max_segment_length_m=max_segment_length(waypoints),
        route_reversed=False,
    )


def plan_three_uav_coverage(
    boundary: RectangleBoundary,
    parameters: CoverageParameters,
) -> FleetCoveragePlan:
    """Build three deterministic strip routes and concurrent duration totals."""

    boundary.require_verified()
    strips = partition_three_strips(boundary, parameters.partition_axis)
    routes = tuple(
        plan_boustrophedon_route(
            strip,
            parameters,
            uav_index=index,
            strip_index=index,
        )
        for index, strip in enumerate(strips)
    )
    task_ids = {route.task_id for route in routes}
    if len(task_ids) != UAV_COUNT:
        raise RuntimeError("deterministic task IDs must be unique across the three strips")
    return FleetCoveragePlan(
        boundary=boundary,
        parameters=parameters,
        routes=routes,
        total_route_length_m=sum(route.route_length_m for route in routes),
        estimated_makespan_sec=max(route.estimated_duration_sec for route in routes),
    )


def optimize_three_uav_coverage(
    boundary: RectangleBoundary,
    parameters: CoverageParameters,
    terminals: Sequence[VehicleTerminal],
    constraints: CoverageMissionConstraints,
    *,
    allowed_partition_axes: Sequence[str] = ("x", "y"),
    required_reversals_by_uav: Sequence[object] = (None, None, None),
) -> OptimizedFleetCoveragePlan:
    """Exhaustively minimize concurrent mission time under hard constraints.

    The search covers both partition directions, all six UAV-to-strip
    assignments and both traversal directions for each strip.  Ninety-six
    candidates are sufficient for three aircraft, so the result is exact and
    deterministic rather than heuristic.  The objective first minimizes the
    slowest aircraft, then total fleet distance, then uses stable lexical
    tie-breakers.
    """

    boundary.require_verified()
    if not isinstance(parameters, CoverageParameters):
        raise ValueError("parameters must be CoverageParameters")
    if not isinstance(constraints, CoverageMissionConstraints):
        raise ValueError("constraints must be CoverageMissionConstraints")
    normalized_terminals = tuple(terminals)
    if len(normalized_terminals) != UAV_COUNT or {
        item.uav_index for item in normalized_terminals
    } != set(range(UAV_COUNT)):
        raise ValueError("exactly one terminal is required for UAV 0, 1, and 2")
    terminal_by_uav = {item.uav_index: item for item in normalized_terminals}
    axes = tuple(str(axis).strip().lower() for axis in allowed_partition_axes)
    if not axes or len(set(axes)) != len(axes) or any(
        axis not in ("x", "y") for axis in axes
    ):
        raise ValueError("allowed_partition_axes must contain unique x/y values")
    reversal_requirements = tuple(required_reversals_by_uav)
    if len(reversal_requirements) != UAV_COUNT or any(
        value is not None and type(value) is not bool
        for value in reversal_requirements
    ):
        raise ValueError(
            "required_reversals_by_uav must contain three bool/None values"
        )

    candidates = []
    for axis_rank, axis in enumerate(axes):
        axis_parameters = replace(parameters, partition_axis=axis)
        strips = partition_three_strips(boundary, axis)
        for assignment in permutations(range(UAV_COUNT)):
            for reversals in product((False, True), repeat=UAV_COUNT):
                if any(
                    required is not None and reversals[index] is not required
                    for index, required in enumerate(reversal_requirements)
                ):
                    continue
                routes = []
                transit_lengths = []
                mission_lengths = []
                durations = []
                for uav_index in range(UAV_COUNT):
                    strip_index = assignment[uav_index]
                    route = plan_boustrophedon_route(
                        strips[strip_index],
                        axis_parameters,
                        uav_index=uav_index,
                        strip_index=strip_index,
                    )
                    if reversals[uav_index]:
                        reversed_points = tuple(reversed(route.waypoints))
                        route = replace(
                            route,
                            task_id=_task_id(
                                route.strip_boundary,
                                axis_parameters,
                                uav_index=uav_index,
                                strip_index=strip_index,
                                route_reversed=True,
                            ),
                            waypoints=reversed_points,
                            route_reversed=True,
                        )
                    terminal = terminal_by_uav[uav_index]
                    transit = _distance(terminal.start, route.waypoints[0]) + _distance(
                        route.waypoints[-1], terminal.finish
                    )
                    mission_length = route.route_length_m + transit
                    duration = (
                        mission_length / axis_parameters.cruise_speed_mps
                        + constraints.fixed_takeoff_landing_reserve_sec
                    )
                    routes.append(route)
                    transit_lengths.append(transit)
                    mission_lengths.append(mission_length)
                    durations.append(duration)
                makespan = max(durations)
                objective = (
                    makespan,
                    sum(mission_lengths),
                    axis_rank,
                    tuple(assignment),
                    tuple(reversals),
                )
                candidates.append(
                    (
                        objective,
                        axis_parameters,
                        tuple(routes),
                        tuple(transit_lengths),
                        tuple(mission_lengths),
                        tuple(durations),
                        tuple(assignment),
                        tuple(reversals),
                    )
                )
    if not candidates:
        raise RuntimeError("coverage optimizer produced no candidates")
    (
        objective,
        selected_parameters,
        selected_routes,
        transit_lengths,
        mission_lengths,
        durations,
        assignment,
        reversals,
    ) = min(candidates, key=lambda item: item[0])
    makespan = float(objective[0])
    maximum_gap = max(route.maximum_cross_track_gap_m for route in selected_routes)
    plan = FleetCoveragePlan(
        boundary=boundary,
        parameters=selected_parameters,
        routes=selected_routes,
        total_route_length_m=sum(route.route_length_m for route in selected_routes),
        estimated_makespan_sec=max(
            route.estimated_duration_sec for route in selected_routes
        ),
    )
    return OptimizedFleetCoveragePlan(
        plan=plan,
        strip_by_uav=assignment,
        reversed_by_uav=reversals,
        transit_length_by_uav_m=transit_lengths,
        mission_length_by_uav_m=mission_lengths,
        estimated_duration_by_uav_sec=durations,
        estimated_makespan_sec=makespan,
        time_margin_sec=constraints.mission_time_limit_sec - makespan,
        coverage_guaranteed=(
            maximum_gap <= 2.0 * constraints.coverage_radius_m + _EPSILON
        ),
        sensor_swath_guaranteed=(
            maximum_gap <= constraints.usable_sensor_swath_m + _EPSILON
        ),
        time_feasible=makespan <= constraints.mission_time_limit_sec + _EPSILON,
    )


def resample_route(
    points: Sequence[Point2D],
    maximum_segment_m: float = MAX_ALLOWED_SEGMENT_M,
) -> Tuple[Point2D, ...]:
    """Linearly resample a polyline so every segment is at most 50 metres."""

    maximum_segment_m = float(maximum_segment_m)
    if not math.isfinite(maximum_segment_m) or maximum_segment_m <= 0.0:
        raise ValueError("maximum_segment_m must be positive and finite")
    if maximum_segment_m > MAX_ALLOWED_SEGMENT_M:
        raise ValueError("maximum_segment_m cannot exceed 50 metres")
    normalized = tuple(point if isinstance(point, Point2D) else Point2D(*point) for point in points)
    if not normalized:
        return ()
    output = [normalized[0]]
    for start, end in zip(normalized, normalized[1:]):
        distance = _distance(start, end)
        if distance <= _EPSILON:
            continue
        pieces = max(1, int(math.ceil(distance / maximum_segment_m - _EPSILON)))
        for piece in range(1, pieces + 1):
            ratio = piece / pieces
            output.append(
                Point2D(
                    start.x + (end.x - start.x) * ratio,
                    start.y + (end.y - start.y) * ratio,
                )
            )
    return tuple(output)


def route_length(points: Sequence[Point2D]) -> float:
    normalized = tuple(point if isinstance(point, Point2D) else Point2D(*point) for point in points)
    return sum(_distance(start, end) for start, end in zip(normalized, normalized[1:]))


def max_segment_length(points: Sequence[Point2D]) -> float:
    normalized = tuple(point if isinstance(point, Point2D) else Point2D(*point) for point in points)
    return max((_distance(start, end) for start, end in zip(normalized, normalized[1:])), default=0.0)


def _distance(first: Point2D, second: Point2D) -> float:
    return math.hypot(second.x - first.x, second.y - first.y)


def _canonical_float(value: float) -> str:
    value = 0.0 if value == 0.0 else float(value)
    return value.hex()


def _task_id(
    strip: RectangleBoundary,
    parameters: CoverageParameters,
    *,
    uav_index: int,
    strip_index: int,
    route_reversed: bool = False,
) -> str:
    canonical: Dict[str, Any] = {
        "schema": PLANNER_SCHEMA_VERSION,
        "uav_index": uav_index,
        "strip_index": strip_index,
        "frame_id": strip.frame_id,
        "verification_ref": strip.verification_ref,
        "boundary": [
            _canonical_float(strip.x_min),
            _canonical_float(strip.x_max),
            _canonical_float(strip.y_min),
            _canonical_float(strip.y_max),
        ],
        "lane_spacing_m": _canonical_float(parameters.lane_spacing_m),
        "endpoint_margin_m": _canonical_float(parameters.endpoint_margin_m),
        "cruise_speed_mps": _canonical_float(parameters.cruise_speed_mps),
        "partition_axis": parameters.partition_axis,
        "max_segment_length_m": _canonical_float(parameters.max_segment_length_m),
        "route_reversed": bool(route_reversed),
    }
    encoded = json.dumps(canonical, separators=(",", ":"), sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:20]
    return f"coverage-uav{uav_index}-strip{strip_index}-{digest}"
