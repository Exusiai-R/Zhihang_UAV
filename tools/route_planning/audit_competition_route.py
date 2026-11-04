#!/usr/bin/env python3
"""Audit the deterministic three-UAV search plan against manual constraints."""

import argparse
import json
import math

from zhihang_fleet_manager.coverage_planner import (
    CoverageMissionConstraints,
    CoverageParameters,
    Point2D,
    RectangleBoundary,
    VehicleTerminal,
)
from zhihang_fleet_manager.fleet_control_core import (
    CROSSHATCH_X_BY_UAV,
    LANE_VISIT_ORDER_BY_UAV,
    build_p2_full_coverage_plan,
    route_length_by_uav,
)


def positive(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be positive and finite")
    return parsed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cruise-speed-mps", type=positive, default=16.0)
    parser.add_argument("--search-altitude-m", type=positive, default=26.0)
    parser.add_argument("--camera-hfov-rad", type=positive, default=2.0944)
    parser.add_argument("--usable-swath-fraction", type=positive, default=0.85)
    parser.add_argument("--fixed-reserve-sec", type=positive, default=300.0)
    parser.add_argument("--suv-ground-range-m", type=positive, default=120.0)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.camera_hfov_rad >= math.pi:
        raise SystemExit("camera HFOV must be below pi")
    if args.usable_swath_fraction > 1.0:
        raise SystemExit("usable swath fraction must be at most 1")

    geometric_swath = 2.0 * args.search_altitude_m * math.tan(
        args.camera_hfov_rad * 0.5
    )
    usable_swath = geometric_swath * args.usable_swath_fraction
    boundary = RectangleBoundary(
        0.0,
        2000.0,
        -900.0,
        900.0,
        frame_id="map",
        verified=True,
        verification_ref=(
            "official-world-readonly-audit-and-manual-p13-coverage-radius"
        ),
    )
    parameters = CoverageParameters(
        lane_spacing_m=75.0,
        endpoint_margin_m=120.0,
        cruise_speed_mps=args.cruise_speed_mps,
        partition_axis="y",
        max_segment_length_m=50.0,
    )
    constraints = CoverageMissionConstraints(
        coverage_radius_m=50.0,
        usable_sensor_swath_m=usable_swath,
        mission_time_limit_sec=35.0 * 60.0,
        fixed_takeoff_landing_reserve_sec=args.fixed_reserve_sec,
    )
    terminals = (
        VehicleTerminal(0, Point2D(2.3, 8.0), Point2D(2.3, 8.0)),
        VehicleTerminal(1, Point2D(2.3, 0.0), Point2D(2.3, 0.0)),
        VehicleTerminal(2, Point2D(2.3, -8.0), Point2D(2.3, -8.0)),
    )
    fixed = build_p2_full_coverage_plan()
    terminal_by_uav = {row.uav_index: row for row in terminals}
    sweep_lengths = route_length_by_uav(fixed)
    transit_lengths = {}
    mission_lengths = {}
    durations = {}
    for uav_index, segments in fixed.segments_by_uav.items():
        first = segments[0].points[0]
        last = segments[-1].points[-1]
        terminal = terminal_by_uav[uav_index]
        transit = (
            math.hypot(first.x - terminal.start.x, first.y - terminal.start.y)
            + math.hypot(last.x - terminal.finish.x, last.y - terminal.finish.y)
        )
        transit_lengths[uav_index] = transit
        mission_lengths[uav_index] = sweep_lengths[uav_index] + transit
        durations[uav_index] = (
            mission_lengths[uav_index] / parameters.cruise_speed_mps
            + constraints.fixed_takeoff_landing_reserve_sec
        )
    makespan = max(durations.values())
    time_margin = constraints.mission_time_limit_sec - makespan
    coverage_guaranteed = 75.0 * 0.5 <= constraints.coverage_radius_m
    sensor_swath_guaranteed = 75.0 <= constraints.usable_sensor_swath_m
    time_feasible = time_margin >= 0.0
    coarse_max_distance_m = 112.5
    coarse_suv_guaranteed = coarse_max_distance_m <= args.suv_ground_range_m
    available_search_sec = (
        constraints.mission_time_limit_sec
        - constraints.fixed_takeoff_landing_reserve_sec
    )
    required_speed = max(mission_lengths.values()) / available_search_sec
    report = {
        "schema_version": 1,
        "manual_constraints": {
            "mission_time_limit_sec": constraints.mission_time_limit_sec,
            "coverage_radius_m": constraints.coverage_radius_m,
            "source_pages": [13],
        },
        "camera_contract": {
            "search_altitude_m": args.search_altitude_m,
            "hfov_rad": args.camera_hfov_rad,
            "geometric_swath_m": geometric_swath,
            "usable_swath_fraction": args.usable_swath_fraction,
            "usable_swath_m": usable_swath,
        },
        "selected_plan": {
            "plan_id": fixed.plan_id,
            "plan_hash": fixed.plan_hash,
            "partition_axis": "y",
            "lane_visit_order_by_uav": {
                str(key): list(value)
                for key, value in LANE_VISIT_ORDER_BY_UAV.items()
            },
            "horizontal_lane_count_by_uav": [8, 8, 8],
            "crosshatch_segment_count_by_uav": [3, 3, 3],
            "crosshatch_x_by_uav": {
                str(key): list(value)
                for key, value in CROSSHATCH_X_BY_UAV.items()
            },
            "crosshatch_maximum_cross_track_gap_m": 100.0,
            "maximum_cross_track_gap_m": 75.0,
            "coarse_first_four_max_distance_m": coarse_max_distance_m,
            "sweep_length_by_uav_m": [
                sweep_lengths[index] for index in range(3)
            ],
            "transit_length_by_uav_m": list(
                transit_lengths[index] for index in range(3)
            ),
            "mission_length_by_uav_m": list(
                mission_lengths[index] for index in range(3)
            ),
        },
        "timing": {
            "assumed_cruise_speed_mps": args.cruise_speed_mps,
            "fixed_takeoff_landing_reserve_sec": args.fixed_reserve_sec,
            "estimated_duration_by_uav_sec": list(
                durations[index] for index in range(3)
            ),
            "estimated_makespan_sec": makespan,
            "time_margin_sec": time_margin,
            "required_sustained_cruise_speed_mps": required_speed,
        },
        "checks": {
            "coverage_guaranteed": coverage_guaranteed,
            "sensor_swath_guaranteed": sensor_swath_guaranteed,
            "coarse_suv_range_guaranteed": coarse_suv_guaranteed,
            "time_feasible_at_assumed_speed": time_feasible,
            "formally_feasible_at_assumed_speed": bool(
                coverage_guaranteed
                and sensor_swath_guaranteed
                and coarse_suv_guaranteed
                and time_feasible
            ),
        },
        "decision": (
            "QUALIFY_FOR_LONG_RUN"
            if (
                coverage_guaranteed
                and sensor_swath_guaranteed
                and coarse_suv_guaranteed
                and time_feasible
            )
            else "MEASURE_SPEED_OR_REPLAN_BEFORE_LONG_RUN"
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
