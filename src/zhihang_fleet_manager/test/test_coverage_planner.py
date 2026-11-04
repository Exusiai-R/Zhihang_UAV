import math
from pathlib import Path
import unittest

from zhihang_fleet_manager.coverage_planner import (
    CoverageMissionConstraints,
    CoverageParameters,
    MAX_ALLOWED_SEGMENT_M,
    Point2D,
    RectangleBoundary,
    VehicleTerminal,
    max_segment_length,
    optimize_three_uav_coverage,
    partition_three_strips,
    plan_boustrophedon_route,
    plan_three_uav_coverage,
    resample_route,
    route_length,
)


def verified_boundary(**updates):
    values = {
        "x_min": 0.0,
        "x_max": 120.0,
        "y_min": -30.0,
        "y_max": 90.0,
        "frame_id": "map",
        "verified": True,
        "verification_ref": "manual-and-live-audit-v1",
    }
    values.update(updates)
    return RectangleBoundary(**values)


def parameters(**updates):
    values = {
        "lane_spacing_m": 15.0,
        "endpoint_margin_m": 5.0,
        "cruise_speed_mps": 5.0,
        "partition_axis": "x",
        "max_segment_length_m": 50.0,
    }
    values.update(updates)
    return CoverageParameters(**values)


class CoveragePlannerTest(unittest.TestCase):
    def test_boundary_must_be_finite_non_degenerate_and_explicitly_verified(self) -> None:
        with self.assertRaises(ValueError):
            RectangleBoundary(math.nan, 1.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            RectangleBoundary(1.0, 1.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            RectangleBoundary(0.0, 1.0, 2.0, 1.0)
        with self.assertRaises(ValueError):
            RectangleBoundary(0.0, 1.0, 0.0, 1.0, frame_id="")
        with self.assertRaises(ValueError):
            RectangleBoundary(0.0, 1.0, 0.0, 1.0, frame_id=None)

        unverified = RectangleBoundary(0.0, 10.0, 0.0, 10.0)
        with self.assertRaisesRegex(ValueError, "explicitly verified"):
            plan_three_uav_coverage(unverified, parameters())
        missing_reference = RectangleBoundary(0, 10, 0, 10, verified=True)
        with self.assertRaisesRegex(ValueError, "verification_ref"):
            partition_three_strips(missing_reference)

    def test_x_partition_is_three_equal_gap_free_strips(self) -> None:
        boundary = verified_boundary(x_min=-15.0, x_max=75.0)
        strips = partition_three_strips(boundary, "x")
        self.assertEqual(len(strips), 3)
        self.assertAlmostEqual(strips[0].x_min, -15.0)
        self.assertAlmostEqual(strips[-1].x_max, 75.0)
        self.assertAlmostEqual(strips[0].x_max, strips[1].x_min)
        self.assertAlmostEqual(strips[1].x_max, strips[2].x_min)
        self.assertTrue(all(strip.y_min == boundary.y_min for strip in strips))
        self.assertTrue(all(strip.y_max == boundary.y_max for strip in strips))
        self.assertTrue(all(strip.verified for strip in strips))

    def test_y_partition_is_three_equal_gap_free_strips(self) -> None:
        boundary = verified_boundary(y_min=-60.0, y_max=30.0)
        strips = partition_three_strips(boundary, "Y")
        self.assertAlmostEqual(strips[0].y_min, -60.0)
        self.assertAlmostEqual(strips[-1].y_max, 30.0)
        self.assertAlmostEqual(strips[0].y_max, strips[1].y_min)
        self.assertAlmostEqual(strips[1].y_max, strips[2].y_min)
        self.assertTrue(all(strip.x_min == boundary.x_min for strip in strips))
        self.assertTrue(all(strip.x_max == boundary.x_max for strip in strips))

    def test_boustrophedon_alternates_and_respects_endpoint_margin(self) -> None:
        strip = verified_boundary(x_min=0.0, x_max=30.0, y_min=0.0, y_max=100.0)
        route = plan_boustrophedon_route(strip, parameters(lane_spacing_m=10.0), uav_index=0, strip_index=0)
        self.assertEqual(route.lane_count, 3)
        # Raw lane endpoints are retained because all lane lengths are exactly
        # two 45 m pieces after resampling.
        endpoints = [point for point in route.waypoints if point.y in (5.0, 95.0)]
        self.assertIn(Point2D(5.0, 5.0), endpoints)
        self.assertIn(Point2D(5.0, 95.0), endpoints)
        self.assertIn(Point2D(15.0, 95.0), endpoints)
        self.assertIn(Point2D(15.0, 5.0), endpoints)
        self.assertIn(Point2D(25.0, 5.0), endpoints)
        self.assertIn(Point2D(25.0, 95.0), endpoints)
        self.assertAlmostEqual(route.maximum_cross_track_gap_m, 10.0)
        self.assertTrue(all(strip.contains(point) for point in route.waypoints))

    def test_long_segments_are_resampled_to_no_more_than_fifty_metres(self) -> None:
        original = (Point2D(0.0, 0.0), Point2D(0.0, 121.0), Point2D(8.0, 121.0))
        sampled = resample_route(original, 50.0)
        self.assertLessEqual(max_segment_length(sampled), MAX_ALLOWED_SEGMENT_M + 1e-9)
        self.assertAlmostEqual(route_length(sampled), route_length(original), places=9)
        self.assertEqual(sampled[0], original[0])
        self.assertEqual(sampled[-1], original[-1])

    def test_three_routes_have_deterministic_unique_task_ids_and_metrics(self) -> None:
        boundary = verified_boundary()
        params = parameters()
        first = plan_three_uav_coverage(boundary, params)
        second = plan_three_uav_coverage(boundary, params)
        self.assertEqual(
            [route.task_id for route in first.routes],
            [route.task_id for route in second.routes],
        )
        self.assertEqual(len({route.task_id for route in first.routes}), 3)
        self.assertAlmostEqual(
            first.total_route_length_m,
            sum(route.route_length_m for route in first.routes),
        )
        self.assertAlmostEqual(
            first.estimated_makespan_sec,
            max(route.estimated_duration_sec for route in first.routes),
        )
        for route in first.routes:
            self.assertAlmostEqual(
                route.estimated_duration_sec,
                route.route_length_m / params.cruise_speed_mps,
            )
            self.assertLessEqual(route.max_segment_length_m, 50.0 + 1e-9)

        changed = plan_three_uav_coverage(boundary, parameters(lane_spacing_m=14.0))
        self.assertNotEqual(first.routes[0].task_id, changed.routes[0].task_id)

    def test_lane_cells_cover_each_strip_without_shared_partition_lane(self) -> None:
        plan = plan_three_uav_coverage(
            verified_boundary(x_min=0, x_max=90, y_min=0, y_max=80),
            parameters(lane_spacing_m=12, endpoint_margin_m=4),
        )
        first_lane_x = []
        for route in plan.routes:
            self.assertLessEqual(route.maximum_cross_track_gap_m, 12.0 + 1e-9)
            first_lane_x.append(route.waypoints[0].x)
            self.assertTrue(all(route.strip_boundary.contains(point) for point in route.waypoints))
        self.assertEqual(len(set(first_lane_x)), 3)
        self.assertFalse(any(math.isclose(x, 30.0) or math.isclose(x, 60.0) for x in first_lane_x))

    def test_small_strip_still_has_one_centered_lane(self) -> None:
        strip = verified_boundary(x_min=1.0, x_max=4.0, y_min=10.0, y_max=30.0)
        route = plan_boustrophedon_route(
            strip,
            parameters(lane_spacing_m=20.0, endpoint_margin_m=2.0),
            uav_index=2,
            strip_index=2,
        )
        self.assertEqual(route.lane_count, 1)
        self.assertTrue(all(math.isclose(point.x, 2.5) for point in route.waypoints))

    def test_parameter_and_margin_validation_fails_closed(self) -> None:
        for overrides in (
            {"lane_spacing_m": 0.0},
            {"lane_spacing_m": math.inf},
            {"endpoint_margin_m": -1.0},
            {"cruise_speed_mps": 0.0},
            {"max_segment_length_m": 50.1},
            {"partition_axis": "diagonal"},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    parameters(**overrides)

        short = verified_boundary(x_min=0, x_max=30, y_min=0, y_max=10)
        with self.assertRaisesRegex(ValueError, "no positive-length"):
            plan_three_uav_coverage(short, parameters(endpoint_margin_m=5.0))

    @staticmethod
    def _competition_terminals():
        return (
            VehicleTerminal(0, Point2D(2.3, 8.0), Point2D(2.3, 8.0)),
            VehicleTerminal(1, Point2D(2.3, 0.0), Point2D(2.3, 0.0)),
            VehicleTerminal(2, Point2D(2.3, -8.0), Point2D(2.3, -8.0)),
        )

    @staticmethod
    def _competition_constraints():
        return CoverageMissionConstraints(
            coverage_radius_m=50.0,
            usable_sensor_swath_m=90.0,
            mission_time_limit_sec=35.0 * 60.0,
            fixed_takeoff_landing_reserve_sec=300.0,
        )

    def test_optimizer_exhaustively_selects_nearest_y_bands(self) -> None:
        boundary = verified_boundary(
            x_min=0.0,
            x_max=2000.0,
            y_min=-900.0,
            y_max=900.0,
            verification_ref="manual-p13-radius-and-official-world-audit",
        )
        optimized = optimize_three_uav_coverage(
            boundary,
            parameters(
                lane_spacing_m=75.0,
                endpoint_margin_m=120.0,
                cruise_speed_mps=9.0,
                partition_axis="y",
            ),
            self._competition_terminals(),
            self._competition_constraints(),
        )
        self.assertEqual(optimized.plan.parameters.partition_axis, "y")
        self.assertEqual(optimized.strip_by_uav, (2, 1, 0))
        self.assertEqual(optimized.reversed_by_uav, (False, False, False))
        self.assertTrue(optimized.coverage_guaranteed)
        self.assertTrue(optimized.sensor_swath_guaranteed)
        self.assertTrue(optimized.time_feasible)
        self.assertTrue(optimized.formally_feasible)
        self.assertGreater(optimized.time_margin_sec, 0.0)
        self.assertTrue(all(route.lane_count == 8 for route in optimized.plan.routes))
        self.assertEqual(len({route.task_id for route in optimized.plan.routes}), 3)

    def test_optimizer_reports_time_infeasible_without_hiding_other_guarantees(self) -> None:
        boundary = verified_boundary(
            x_min=0.0, x_max=2000.0, y_min=-900.0, y_max=900.0
        )
        optimized = optimize_three_uav_coverage(
            boundary,
            parameters(
                lane_spacing_m=75.0,
                endpoint_margin_m=120.0,
                cruise_speed_mps=6.0,
                partition_axis="y",
            ),
            self._competition_terminals(),
            self._competition_constraints(),
        )
        self.assertTrue(optimized.coverage_guaranteed)
        self.assertTrue(optimized.sensor_swath_guaranteed)
        self.assertFalse(optimized.time_feasible)
        self.assertFalse(optimized.formally_feasible)
        self.assertLess(optimized.time_margin_sec, 0.0)

    def test_optimizer_can_require_temporal_direction_diversity(self) -> None:
        optimized = optimize_three_uav_coverage(
            verified_boundary(
                x_min=0.0,
                x_max=2000.0,
                y_min=-900.0,
                y_max=900.0,
            ),
            parameters(
                lane_spacing_m=75.0,
                endpoint_margin_m=120.0,
                cruise_speed_mps=9.0,
                partition_axis="y",
            ),
            self._competition_terminals(),
            self._competition_constraints(),
            required_reversals_by_uav=(None, None, True),
        )
        self.assertTrue(optimized.reversed_by_uav[2])
        self.assertTrue(optimized.formally_feasible)

        with self.assertRaisesRegex(ValueError, "three bool/None"):
            optimize_three_uav_coverage(
                verified_boundary(),
                parameters(),
                self._competition_terminals(),
                self._competition_constraints(),
                required_reversals_by_uav=(None, True),
            )

    def test_optimizer_rejects_incomplete_terminals_and_invalid_axes(self) -> None:
        boundary = verified_boundary()
        with self.assertRaisesRegex(ValueError, "exactly one terminal"):
            optimize_three_uav_coverage(
                boundary,
                parameters(),
                self._competition_terminals()[:2],
                self._competition_constraints(),
            )
        with self.assertRaisesRegex(ValueError, "unique x/y"):
            optimize_three_uav_coverage(
                boundary,
                parameters(),
                self._competition_terminals(),
                self._competition_constraints(),
                allowed_partition_axes=("y", "y"),
            )

    def test_production_source_has_no_truth_or_score_topic_dependency(self) -> None:
        package = Path(__file__).resolve().parents[1]
        forbidden = (
            "/gazebo/model_states",
            "/zhihang2026/static_targets/pose",
            "/zhihang2026/dynamic_targets/pose",
            "GENERATE_DATASET_ONLY",
            "gazebo_msgs",
            "custom_msgs",
        )
        production_files = [
            package / "src/zhihang_fleet_manager/coverage_planner.py",
            package / "src/zhihang_fleet_manager/__init__.py",
            package / "CMakeLists.txt",
            package / "package.xml",
            package / "setup.py",
        ]
        for path in production_files:
            text = path.read_text(encoding="utf-8")
            for fragment in forbidden:
                self.assertNotIn(fragment, text, f"forbidden production dependency in {path}")


if __name__ == "__main__":
    unittest.main()
