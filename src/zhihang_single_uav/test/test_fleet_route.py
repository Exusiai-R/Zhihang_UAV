import math
import unittest

from zhihang_fleet_manager.fleet_control_core import build_p2_full_coverage_plan

from zhihang_single_uav.fleet_route import (
    FleetPlanStore,
    MapPoint,
    MapSegment,
    P2_PLAN_HASH,
    P2_PLAN_ID,
    RETURN_HOLD_WORLD_XY,
    RigidTransform,
    build_local_fleet_plan,
    build_local_return_corridor,
    validate_p2_segments,
)
from zhihang_single_uav.mission_core import MissionController, MissionParameters, PoseTarget


def _segments(uav=1):
    plan = build_p2_full_coverage_plan()
    return tuple(
        MapSegment(
            item.plan_id,
            item.plan_hash,
            item.uav_index,
            item.lane_id,
            item.segment_id,
            item.generation,
            item.frame_id,
            item.transit_altitude_m,
            item.estimated_length_m,
            tuple(MapPoint(point.x, point.y, point.z, point.yaw) for point in item.points),
        )
        for item in plan.segments_by_uav[uav]
    )


class FleetRouteTest(unittest.TestCase):
    def test_adapter_identity_matches_the_dispatcher_plan(self):
        plan = build_p2_full_coverage_plan()
        self.assertEqual(P2_PLAN_ID, plan.plan_id)
        self.assertEqual(P2_PLAN_HASH, plan.plan_hash)

    def test_transform_round_trip_and_bounded_route(self):
        transform = RigidTransform((2.3, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        plan = build_local_fleet_plan(1, _segments(), transform, MapPoint(0, 0, 0, 0))
        self.assertGreater(len(plan.waypoints), 20)
        self.assertTrue(all(
            math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) <= 50.001
            for a, b in zip(plan.waypoints, plan.waypoints[1:])
        ))
        world = MapPoint(100, -20, 26, 0.3)
        local = transform.world_to_local(world)
        recovered = transform.local_to_world(local)
        self.assertAlmostEqual(recovered.x, world.x)
        self.assertAlmostEqual(recovered.y, world.y)

    def test_far_field_return_corridor_is_layered_bounded_and_ends_at_hold(self):
        transform = RigidTransform(
            (2.3, -1.0, 0.5),
            (0.0, 0.0, math.sin(0.15), math.cos(0.15)),
        )
        local_home = MapPoint(0.0, 0.0, 0.0, 0.0)
        for uav_index, world_y in ((0, 862.5), (1, 262.5), (2, -862.5)):
            with self.subTest(uav_index=uav_index):
                plan = build_local_fleet_plan(
                    uav_index,
                    _segments(uav_index),
                    transform,
                    local_home,
                )
                current_world = MapPoint(1880.0, world_y, 26.0, math.pi)
                local_current = transform.world_to_local(current_world)
                expected = plan.waypoints[-1]
                audited_hold = MapPoint(
                    expected.x,
                    expected.y,
                    expected.z,
                    expected.yaw,
                )
                # RELEASE may occur after a small grounded estimator drift.
                # The live home still defines the recovery envelope but must
                # not move the immutable committed route endpoint.
                release_home = MapPoint(0.25, -0.35, 0.1, 0.05)
                corridor = build_local_return_corridor(
                    uav_index,
                    transform,
                    local_current,
                    release_home,
                    audited_hold,
                )
                self.assertAlmostEqual(corridor[0].x, local_current.x, places=9)
                self.assertAlmostEqual(corridor[0].y, local_current.y, places=9)
                self.assertAlmostEqual(corridor[0].z, local_current.z, places=9)
                self.assertAlmostEqual(corridor[0].yaw, local_current.yaw, places=9)
                self.assertLessEqual(len(corridor), 128)
                self.assertTrue(
                    all(
                        math.dist(
                            (first.x, first.y, first.z),
                            (second.x, second.y, second.z),
                        )
                        <= 50.001
                        for first, second in zip(corridor, corridor[1:])
                    )
                )
                self.assertEqual(
                    corridor[-1],
                    PoseTarget(
                        expected.x,
                        expected.y,
                        expected.z,
                        expected.yaw,
                    ),
                )

    def test_return_corridor_rejects_a_noncanonical_audited_hold(self):
        yaw = math.radians(11.0)
        transform = RigidTransform(
            (2.3, -1.0, 0.5),
            (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5)),
        )
        uav_index = 1
        stage_home = MapPoint(0.1, -0.2, -0.5, 0.0)
        plan = build_local_fleet_plan(
            uav_index,
            _segments(uav_index),
            transform,
            stage_home,
        )
        expected = plan.waypoints[-1]
        audited_world = transform.local_to_world(
            MapPoint(expected.x, expected.y, expected.z, expected.yaw)
        )
        local_current = transform.world_to_local(
            MapPoint(500.0, 100.0, 26.0, math.pi)
        )
        release_home = MapPoint(0.3, -0.4, -0.45, 0.0)
        hold_x, hold_y = RETURN_HOLD_WORLD_XY[uav_index]
        invalid_world_holds = (
            MapPoint(hold_x + 0.01, hold_y, 30.0, math.pi),
            MapPoint(hold_x, hold_y + 0.01, 30.0, math.pi),
            MapPoint(hold_x, hold_y, 30.01, math.pi),
            MapPoint(hold_x, hold_y, 30.0, math.pi - 0.01),
        )
        for invalid_world in invalid_world_holds:
            with self.subTest(invalid_world=invalid_world), self.assertRaises(
                ValueError
            ):
                build_local_return_corridor(
                    uav_index,
                    transform,
                    local_current,
                    release_home,
                    transform.world_to_local(invalid_world),
                )

    def test_recovery_holds_are_inside_landing_circle_and_well_separated(self):
        holds = tuple(RETURN_HOLD_WORLD_XY[index] for index in (0, 1, 2))
        nominal_homes = ((2.3, 8.0), (2.3, 0.0), (2.3, -8.0))
        self.assertTrue(all(math.hypot(x, y) < 100.0 for x, y in holds))
        self.assertTrue(
            all(
                math.dist(hold, home) < 50.0
                for hold, home in zip(holds, nominal_homes)
            )
        )
        self.assertTrue(
            all(
                math.dist(first, second) > 50.0
                for offset, first in enumerate(holds)
                for second in holds[offset + 1 :]
            )
        )
        # Landing order is 1, 0, 2.  Aircraft still waiting in the air must
        # remain outside the 50 m warning radius of the active landing site.
        self.assertGreater(math.dist(holds[0], nominal_homes[1]), 50.0)
        self.assertGreater(math.dist(holds[2], nominal_homes[1]), 50.0)
        self.assertGreater(math.dist(holds[2], nominal_homes[0]), 50.0)

        transform = RigidTransform((2.3, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        for index in (0, 1, 2):
            plan = build_local_fleet_plan(
                index, _segments(index), transform, MapPoint(0, 0, 0, 0)
            )
            world_hold = transform.local_to_world(
                MapPoint(
                    plan.waypoints[-1].x,
                    plan.waypoints[-1].y,
                    plan.waypoints[-1].z,
                    plan.waypoints[-1].yaw,
                )
            )
            self.assertEqual(
                (world_hold.x, world_hold.y), RETURN_HOLD_WORLD_XY[index]
            )

    def test_level_yaw_only_transform_makes_all_three_full_plans_releasable(self):
        yaw = math.radians(-12.0)
        transform = RigidTransform(
            (2.3, 8.0, 0.31),
            (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5)),
        )
        for uav_index in (0, 1, 2):
            with self.subTest(uav_index=uav_index):
                home = MapPoint(0.17, -0.09, -0.31, 0.0)
                plan = build_local_fleet_plan(
                    uav_index,
                    _segments(uav_index),
                    transform,
                    home,
                )
                relative_altitudes = tuple(
                    waypoint.z - home.z for waypoint in plan.waypoints
                )
                self.assertGreaterEqual(min(relative_altitudes), 26.0 - 1e-9)
                self.assertLessEqual(max(relative_altitudes), 38.0 + 1e-9)
                params = MissionParameters(
                    waypoints=plan.waypoints,
                    waypoints_relative=False,
                    takeoff_altitude={0: 34.0, 1: 30.0, 2: 38.0}[uav_index],
                    return_altitude={0: 34.0, 1: 30.0, 2: 38.0}[uav_index],
                    max_mission_radius=2200.0,
                    max_altitude=45.0,
                    require_landing_clearance=True,
                )
                controller = MissionController(params)
                controller.begin(
                    1.0, PoseTarget(home.x, home.y, home.z, home.yaw)
                )
                self.assertEqual(controller.home.z, home.z)

    def test_wrong_band_and_commit_identity_fail_closed(self):
        rows = list(_segments())
        bad = rows[0]
        rows[0] = MapSegment(
            bad.plan_id, bad.plan_hash, bad.uav_index, bad.lane_id,
            bad.segment_id, bad.generation, bad.frame_id,
            bad.transit_altitude_m, bad.estimated_length_m,
            (MapPoint(120, 500, 26, 0), MapPoint(160, 500, 26, 0)),
        )
        with self.assertRaises(ValueError):
            build_local_fleet_plan(
                1, rows, RigidTransform((0, 0, 0), (0, 0, 0, 1)),
                MapPoint(0, 0, 0, 0),
            )
        plan = build_local_fleet_plan(
            1, _segments(), RigidTransform((0, 0, 0), (0, 0, 0, 1)),
            MapPoint(0, 0, 0, 0),
        )
        store = FleetPlanStore()
        store.stage(plan)
        with self.assertRaises(RuntimeError):
            store.commit("wrong", plan.plan_hash)
        store.commit(plan.plan_id, plan.plan_hash)
        store.release(plan.plan_id, plan.plan_hash, plan.generation)
        with self.assertRaises(RuntimeError):
            store.cancel_grounded()

    def test_nonfinite_lengths_empty_identity_and_wrong_segment_ids_fail_closed(self):
        for replacement in (
            {"plan_id": ""},
            {"estimated_length_m": float("nan")},
            {"transit_altitude_m": float("nan")},
            {"segment_id": 7},
        ):
            with self.subTest(replacement=replacement):
                rows = list(_segments())
                source = rows[0]
                values = {
                    "plan_id": source.plan_id,
                    "plan_hash": source.plan_hash,
                    "uav_index": source.uav_index,
                    "lane_id": source.lane_id,
                    "segment_id": source.segment_id,
                    "generation": source.generation,
                    "frame_id": source.frame_id,
                    "transit_altitude_m": source.transit_altitude_m,
                    "estimated_length_m": source.estimated_length_m,
                    "points": source.points,
                }
                values.update(replacement)
                rows[0] = MapSegment(**values)
                with self.assertRaises(ValueError):
                    validate_p2_segments(1, rows)

    def test_release_validation_does_not_consume_a_retry(self):
        plan = build_local_fleet_plan(
            1,
            _segments(),
            RigidTransform((0, 0, 0), (0, 0, 0, 1)),
            MapPoint(0, 0, 0, 0),
        )
        store = FleetPlanStore()
        store.stage(plan)
        store.commit(plan.plan_id, plan.plan_hash)
        self.assertIs(store.validate_release(plan.plan_id, plan.plan_hash, 0), plan)
        self.assertFalse(store.released)
        self.assertIs(store.mark_released(plan.plan_id, plan.plan_hash, 0), plan)
        self.assertTrue(store.released)
        with self.assertRaises(RuntimeError):
            store.validate_release(plan.plan_id, plan.plan_hash, 0)


if __name__ == "__main__":
    unittest.main()
