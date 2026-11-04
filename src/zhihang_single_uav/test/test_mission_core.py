#!/usr/bin/env python3

import math
import unittest

from zhihang_single_uav.mission_core import (
    MissionController,
    MissionParameters,
    MissionState,
    PoseTarget,
    RosTimeStampGuard,
    Telemetry,
    Waypoint,
)


class MissionFollowTest(unittest.TestCase):
    def _mission_controller(self, **overrides):
        params = MissionParameters(
            waypoints=(
                Waypoint(600.0, 0.0, 26.0, 0.0),
                Waypoint(1200.0, 0.0, 26.0, 0.0),
            ),
            waypoints_relative=False,
            takeoff_altitude=26.0,
            max_altitude=45.0,
            max_mission_radius=2200.0,
            follow_altitude=15.0,
            follow_max_sec=60.0,
            follow_stale_sec=5.0,
            follow_enabled=overrides.pop("follow_enabled", True),
            **overrides,
        )
        controller = MissionController(params)
        controller.begin(100.0, PoseTarget(0.0, 0.0, 0.0, 0.0))
        controller._transition(MissionState.MISSION, 200.0)
        return controller

    @staticmethod
    def _telemetry(x=0.0, y=0.0, z=20.0):
        return Telemetry(
            pose=PoseTarget(x, y, z, 0.0),
            connected=True,
            armed=True,
            mode="OFFBOARD",
            landed=False,
            ground_motion_stable=True,
        )

    def test_follow_interrupts_mission_and_times_out_back(self):
        controller = self._mission_controller()
        controller.set_follow_target(300.0, PoseTarget(700.0, 50.0, 0.0, 0.0))
        output = controller.update(301.0, self._telemetry(600.0, 0.0), True, True)
        self.assertEqual(output.state, MissionState.FOLLOWING)
        self.assertIsNotNone(output.target)
        self.assertEqual(output.target.z, 26.0)
        # Stale target returns the aircraft to the route.
        output = controller.update(310.0, self._telemetry(700.0, 50.0), True, True)
        self.assertEqual(output.state, MissionState.MISSION)

    def test_follow_budget_prediction_and_delayed_descent(self):
        controller = self._mission_controller()
        controller.set_follow_target(
            300.0,
            PoseTarget(700.0, 50.0, 0.0, 0.0),
            velocity_xy=(1.0, 0.0),
            budget_sec=10.0,
        )
        output = controller.update(
            301.0, self._telemetry(600.0, 0.0), True, True)
        self.assertEqual(output.state, MissionState.FOLLOWING)
        self.assertEqual(output.target.z, 26.0)
        self.assertAlmostEqual(output.target.x, 701.0)
        controller.set_follow_target(
            305.0,
            PoseTarget(705.0, 50.0, 0.0, 0.0),
            velocity_xy=(1.0, 0.0),
            budget_sec=5.0,
        )
        output = controller.update(
            307.0, self._telemetry(703.0, 50.0), True, True)
        self.assertEqual(output.target.z, 15.0)
        self.assertAlmostEqual(output.target.x, 707.0)
        output = controller.update(
            310.0, self._telemetry(707.0, 50.0), True, True)
        self.assertEqual(output.state, MissionState.MISSION)

    def test_follow_ignored_when_disabled(self):
        controller = self._mission_controller(follow_enabled=False)
        controller.set_follow_target(300.0, PoseTarget(700.0, 50.0, 0.0, 0.0))
        output = controller.update(201.0, self._telemetry(600.0, 0.0), True, True)
        self.assertEqual(output.state, MissionState.MISSION)


class MissionControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.home = PoseTarget(2.3, 8.0, 0.0, 0.0)
        self.params = MissionParameters(
            waypoints=(Waypoint(5.0, 0.0, 10.0, hold=0.2),),
            prestream_duration=1.0,
            takeoff_altitude=10.0,
            return_altitude=10.0,
            takeoff_hold=0.2,
            return_hold=0.2,
            landed_hold=0.2,
            command_retry_interval=0.5,
            mode_timeout=2.0,
            arm_timeout=2.0,
            max_mission_radius=60.0,
            max_altitude=20.0,
            failsafe_land_delay=5.0,
        )
        self.controller = MissionController(self.params)

    @staticmethod
    def telemetry(
        pose: PoseTarget,
        *,
        connected: bool = True,
        armed: bool = False,
        mode: str = "AUTO.LOITER",
        landed=None,
        ground_motion_stable: bool = True,
    ) -> Telemetry:
        return Telemetry(
            pose, connected, armed, mode, landed, ground_motion_stable
        )

    def advance_to_takeoff(self) -> None:
        self.controller.begin(0.0, self.home)
        output = self.controller.update(
            0.0, self.telemetry(self.home, landed=True), True, True
        )
        self.assertEqual(output.command, "HOVER")
        output = self.controller.update(
            1.1, self.telemetry(self.home, landed=True), True, True
        )
        self.assertEqual(output.state, MissionState.SET_OFFBOARD)
        self.assertEqual(output.command, "OFFBOARD")
        output = self.controller.update(
            1.2,
            self.telemetry(self.home, mode="OFFBOARD", landed=True),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.ARMING)
        self.assertEqual(output.command, "ARM")
        self.controller.note_arm_request_published(1.2)
        self.assertEqual(self.controller.state, MissionState.ARM_ACK_HOLD)
        self.assertTrue(self.controller.arm_transaction_pending)
        output = self.controller.update(
            1.3,
            self.telemetry(self.home, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.ARM_ACK_HOLD)
        self.assertEqual(output.target, PoseTarget(self.home.x, self.home.y, 10.0))
        output = self.controller.update(
            1.31,
            self.telemetry(self.home, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.TAKEOFF)
        self.assertEqual(output.target, PoseTarget(self.home.x, self.home.y, 10.0))
        self.assertFalse(self.controller.arm_transaction_pending)
        self.assertTrue(self.controller.arm_transaction_acknowledged)

    def advance_to_mission(self) -> None:
        self.advance_to_takeoff()
        takeoff = PoseTarget(self.home.x, self.home.y, 10.0)
        self.controller.update(
            1.4,
            self.telemetry(takeoff, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        output = self.controller.update(
            1.7,
            self.telemetry(takeoff, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.MISSION)

    def test_construction_and_updates_cannot_start_mission(self) -> None:
        for now in (0.0, 1.0, 100.0):
            output = self.controller.update(
                now, self.telemetry(self.home, landed=True), True, True
            )
            self.assertEqual(output.state, MissionState.WAIT_READY)
            self.assertIsNone(output.target)
            self.assertIsNone(output.command)

    def test_arm_is_withheld_until_ground_motion_is_stable(self) -> None:
        self.controller.begin(0.0, self.home)
        self.controller.update(
            0.0, self.telemetry(self.home, landed=True), True, True
        )
        self.controller.update(
            1.1, self.telemetry(self.home, landed=True), True, True
        )
        output = self.controller.update(
            1.2,
            self.telemetry(
                self.home,
                mode="OFFBOARD",
                landed=True,
                ground_motion_stable=False,
            ),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.SET_OFFBOARD)
        self.assertNotEqual(output.command, "ARM")

        output = self.controller.update(
            1.3,
            self.telemetry(
                self.home,
                mode="OFFBOARD",
                landed=True,
                ground_motion_stable=True,
            ),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.ARMING)
        self.assertEqual(output.command, "ARM")

    def test_home_outside_takeoff_circle_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.controller.begin(0.0, PoseTarget(101.0, 0.0, 0.0))

    def test_nonfinite_and_unsafe_waypoints_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MissionParameters(waypoints=(Waypoint(math.nan, 0.0, 1.0),))
        with self.assertRaises(ValueError):
            MissionParameters(
                waypoints=(Waypoint(90.0, 0.0, 1.0),), max_mission_radius=80.0
            )
        with self.assertRaises(ValueError):
            MissionParameters(
                waypoints=(Waypoint(1.0, 0.0, 31.0),), max_altitude=30.0
            )
        with self.assertRaises(ValueError):
            MissionParameters(yaw_tolerance=math.pi + 0.01)

    def test_nominal_state_sequence_requires_feedback(self) -> None:
        self.advance_to_mission()
        waypoint = PoseTarget(self.home.x + 5.0, self.home.y, 10.0)
        self.controller.update(
            1.8,
            self.telemetry(waypoint, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        output = self.controller.update(
            2.1,
            self.telemetry(waypoint, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.RETURNING)

        home_air = PoseTarget(self.home.x, self.home.y, 10.0)
        self.controller.update(
            2.2,
            self.telemetry(home_air, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        output = self.controller.update(
            2.5,
            self.telemetry(home_air, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.LANDING)

        ground = PoseTarget(self.home.x, self.home.y, 0.1)
        self.controller.update(
            2.6,
            self.telemetry(ground, armed=True, mode="OFFBOARD", landed=True),
            True,
            True,
        )
        output = self.controller.update(
            2.9,
            self.telemetry(ground, armed=True, mode="OFFBOARD", landed=True),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.DISARMING)
        self.assertEqual(output.command, "DISARM")

        output = self.controller.update(
            3.0,
            self.telemetry(ground, armed=False, mode="OFFBOARD", landed=True),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.COMPLETE)

    def test_fleet_route_waits_for_explicit_landing_clearance(self) -> None:
        self.params = MissionParameters(
            waypoints=(Waypoint(5.0, 0.0, 10.0, hold=0.0),),
            prestream_duration=1.0,
            takeoff_altitude=10.0,
            return_altitude=10.0,
            takeoff_hold=0.2,
            max_mission_radius=60.0,
            max_altitude=20.0,
            require_landing_clearance=True,
        )
        self.controller = MissionController(self.params)
        self.advance_to_mission()
        waypoint = PoseTarget(self.home.x + 5.0, self.home.y, 10.0)
        output = self.controller.update(
            1.8,
            self.telemetry(waypoint, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.WAIT_LAND_CLEARANCE)
        self.assertEqual(output.target, waypoint)
        with self.assertRaises(ValueError):
            self.controller.grant_landing_clearance(float("nan"))
        self.assertTrue(self.controller.grant_landing_clearance(2.0))
        self.assertEqual(self.controller.state, MissionState.RETURNING)

    def test_early_fleet_return_reaches_layered_hold_before_home(self) -> None:
        self.params = MissionParameters(
            waypoints=(
                Waypoint(20.0, 0.0, 10.0, hold=0.0),
                Waypoint(40.0, -8.0, 14.0, hold=0.0),
            ),
            prestream_duration=1.0,
            takeoff_altitude=10.0,
            return_altitude=10.0,
            takeoff_hold=0.2,
            return_hold=0.2,
            max_mission_radius=60.0,
            max_altitude=20.0,
            require_landing_clearance=True,
        )
        self.controller = MissionController(self.params)
        self.advance_to_mission()
        current = PoseTarget(self.home.x + 5.0, self.home.y, 10.0, 0.0)
        expected_hold = PoseTarget(
            self.home.x + 40.0,
            self.home.y - 8.0,
            self.home.z + 14.0,
            0.0,
        )
        self.assertTrue(
            self.controller.request_fleet_return(
                2.0,
                True,
                current,
                "fleet fault",
                return_path=(current, expected_hold),
            )
        )
        self.assertEqual(self.controller.state, MissionState.RETURN_TO_HOLD)
        output = self.controller.update(
            2.1,
            self.telemetry(current, armed=True, mode="OFFBOARD", landed=False),
            True,
            False,
        )
        self.assertEqual(output.state, MissionState.RETURN_TO_HOLD)
        self.assertEqual(output.target, current)
        self.assertNotEqual(output.target, PoseTarget(self.home.x, self.home.y, 10.0, 0.0))
        output = self.controller.update(
            2.4,
            self.telemetry(current, armed=True, mode="OFFBOARD", landed=False),
            True,
            False,
        )
        self.assertEqual(output.target, expected_hold)
        self.controller.update(
            2.5,
            self.telemetry(expected_hold, armed=True, mode="OFFBOARD", landed=False),
            True,
            False,
        )
        output = self.controller.update(
            2.8,
            self.telemetry(expected_hold, armed=True, mode="OFFBOARD", landed=False),
            True,
            False,
        )
        self.assertEqual(output.state, MissionState.WAIT_LAND_CLEARANCE)
        self.assertEqual(output.target, expected_hold)
        self.assertTrue(self.controller.grant_landing_clearance(2.9))
        self.assertEqual(self.controller.state, MissionState.RETURNING)
        self.assertTrue(
            self.controller.request_fleet_return(
                3.0, True, expected_hold, "late duplicate RETURN"
            )
        )
        self.assertEqual(self.controller.state, MissionState.RETURNING)
        self.assertTrue(self.controller.landing_clearance_granted)

    def test_fleet_return_holds_first_corridor_point_before_fly_through(self) -> None:
        params = MissionParameters(
            waypoints=(Waypoint(40.0, 0.0, 10.0, hold=0.0),),
            prestream_duration=1.0,
            takeoff_altitude=10.0,
            return_altitude=10.0,
            takeoff_hold=0.2,
            return_hold=0.2,
            fly_through_radius=8.0,
            max_mission_radius=60.0,
            max_altitude=20.0,
            require_landing_clearance=True,
        )
        self.controller = MissionController(params)
        self.controller.fleet_return_path = (
            PoseTarget(20.0, 0.0, 10.0, 0.0),
            PoseTarget(40.0, 0.0, 10.0, 0.0),
            PoseTarget(60.0, 0.0, 10.0, 0.0),
        )
        self.controller.fleet_return_index = 0
        # The first corridor point is the observed handoff pose and must be
        # published/held before the index advances; a fly-through here caused
        # a 73 m sanitizer false trip in the 20260814 smoke.
        self.assertFalse(
            self.controller._return_path_point_reached(
                1.0,
                PoseTarget(13.0, 0.0, 10.0, 0.0),
                self.controller.fleet_return_path[0],
            )
        )
        # Subsequent collinear corridor points still use fly-through.
        self.controller.fleet_return_index = 1
        self.assertTrue(
            self.controller._return_path_point_reached(
                1.0,
                PoseTarget(33.0, 0.0, 10.0, 0.0),
                self.controller.fleet_return_path[1],
            )
        )

    def test_fleet_perception_loss_does_not_bypass_landing_serialization(self) -> None:
        self.params = MissionParameters(
            waypoints=(Waypoint(20.0, 0.0, 10.0, hold=0.0),),
            prestream_duration=1.0,
            takeoff_altitude=10.0,
            return_altitude=10.0,
            takeoff_hold=0.2,
            max_mission_radius=60.0,
            max_altitude=20.0,
            require_landing_clearance=True,
        )
        self.controller = MissionController(self.params)
        self.advance_to_mission()
        hold = PoseTarget(
            self.home.x + 20.0,
            self.home.y,
            self.home.z + 10.0,
            0.0,
        )
        self.controller.prepare_fleet_return_path(self.home, (self.home, hold))
        output = self.controller.update(
            2.0,
            self.telemetry(self.home, armed=True, mode="OFFBOARD", landed=False),
            True,
            False,
        )
        self.assertEqual(output.state, MissionState.RETURN_TO_HOLD)
        self.controller.landing_wait_target = output.target
        self.controller._transition(MissionState.WAIT_LAND_CLEARANCE, 2.1)
        output = self.controller.update(
            2.2,
            self.telemetry(self.home, armed=True, mode="OFFBOARD", landed=False),
            True,
            False,
        )
        self.assertEqual(output.state, MissionState.WAIT_LAND_CLEARANCE)

    def test_low_altitude_without_extended_state_never_disarms(self) -> None:
        self.advance_to_mission()
        self.controller.request_return(2.0, True, "test return")
        home_air = PoseTarget(self.home.x, self.home.y, 10.0)
        self.controller.update(
            2.1,
            self.telemetry(home_air, armed=True, mode="OFFBOARD", landed=None),
            True,
            True,
        )
        self.controller.update(
            2.4,
            self.telemetry(home_air, armed=True, mode="OFFBOARD", landed=None),
            True,
            True,
        )
        ground = PoseTarget(self.home.x, self.home.y, 0.1)
        self.controller.update(
            2.5,
            self.telemetry(ground, armed=True, mode="OFFBOARD", landed=None),
            True,
            True,
        )
        output = self.controller.update(
            2.8,
            self.telemetry(ground, armed=True, mode="OFFBOARD", landed=None),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.FAILSAFE_LATCHED)
        self.assertNotEqual(output.command, "DISARM")
        output = self.controller.update(
            4.0,
            self.telemetry(ground, armed=True, mode="OFFBOARD", landed=None),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.FAILSAFE_LATCHED)
        self.assertEqual(output.command, "AUTO.LOITER")
        self.assertNotEqual(output.command, "DISARM")

    def test_low_altitude_hands_touchdown_to_px4_before_disarm(self) -> None:
        self.advance_to_mission()
        self.controller.request_return(2.0, True, "test return")
        home_air = PoseTarget(self.home.x, self.home.y, 10.0)
        self.controller.update(
            2.1,
            self.telemetry(home_air, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        self.controller.update(
            2.4,
            self.telemetry(home_air, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        ground = PoseTarget(self.home.x, self.home.y, 0.1)
        self.controller.update(
            2.5,
            self.telemetry(ground, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        output = self.controller.update(
            2.8,
            self.telemetry(ground, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.LANDED_WAIT)
        self.assertEqual(output.command, "AUTO.LAND")
        self.assertNotEqual(output.command, "DISARM")

        output = self.controller.update(
            3.4,
            self.telemetry(ground, armed=True, mode="AUTO.LAND", landed=True),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.DISARMING)
        self.assertEqual(output.command, "DISARM")

        output = self.controller.update(
            3.5,
            self.telemetry(ground, armed=False, mode="AUTO.LAND", landed=True),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.COMPLETE)

    def test_critical_loss_is_latched_and_does_not_resume(self) -> None:
        self.advance_to_mission()
        airborne = PoseTarget(self.home.x, self.home.y, 10.0)
        output = self.controller.update(
            2.0,
            self.telemetry(airborne, connected=False, armed=True, mode="OFFBOARD"),
            False,
            True,
        )
        self.assertEqual(output.state, MissionState.FAILSAFE_LATCHED)
        self.assertEqual(output.command, "HOVER")
        self.assertEqual(output.target, airborne)

        output = self.controller.update(
            2.1,
            self.telemetry(airborne, connected=True, armed=True, mode="OFFBOARD"),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.FAILSAFE_LATCHED)
        self.assertEqual(output.target, airborne)
        self.assertIsNone(output.command)

        output = self.controller.update(
            2.6,
            self.telemetry(airborne, connected=True, armed=True, mode="OFFBOARD"),
            True,
            True,
        )
        self.assertEqual(output.command, "AUTO.LOITER")
        self.controller.request_return(3.0, True, "must not resume")
        self.assertEqual(self.controller.state, MissionState.FAILSAFE_LATCHED)

        output = self.controller.update(
            7.1,
            self.telemetry(airborne, connected=True, armed=True, mode="AUTO.LOITER"),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.EMERGENCY_LAND)
        self.assertEqual(output.command, "AUTO.LAND")

    def test_post_terminal_arm_preserves_original_failure_reason(self) -> None:
        self.controller.begin(0.0, self.home)
        output = self.controller.update(
            0.1,
            self.telemetry(self.home, connected=False, armed=False, landed=True),
            False,
            True,
        )
        self.assertEqual(output.state, MissionState.ABORTED)
        original = output.reason
        output = self.controller.update(
            0.2,
            self.telemetry(
                self.home,
                connected=True,
                armed=True,
                mode="OFFBOARD",
                landed=False,
            ),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.FAILSAFE_LATCHED)
        self.assertIn(original, output.reason)
        self.assertIn("original terminal reason", output.reason)

    def test_unexpected_mode_change_is_latched(self) -> None:
        self.advance_to_mission()
        output = self.controller.update(
            2.0,
            self.telemetry(self.home, armed=True, mode="AUTO.LOITER", landed=False),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.FAILSAFE_LATCHED)
        self.assertEqual(output.command, "HOVER")

    def test_camera_only_loss_returns_home(self) -> None:
        self.advance_to_mission()
        output = self.controller.update(
            2.0,
            self.telemetry(self.home, armed=True, mode="OFFBOARD", landed=False),
            True,
            False,
        )
        self.assertEqual(output.state, MissionState.RETURNING)
        self.assertIn("camera", output.reason)

    def test_waypoint_hold_requires_yaw_alignment(self) -> None:
        params = MissionParameters(
            waypoints=(Waypoint(5.0, 0.0, 10.0, yaw=math.pi / 2.0, hold=0.2),),
            prestream_duration=1.0,
            takeoff_altitude=10.0,
            return_altitude=10.0,
            takeoff_hold=0.2,
            yaw_tolerance=0.1,
            max_mission_radius=60.0,
            max_altitude=20.0,
        )
        self.controller = MissionController(params)
        self.params = params
        self.advance_to_mission()
        position = PoseTarget(self.home.x + 5.0, self.home.y, 10.0, 0.0)
        output = self.controller.update(
            2.0,
            self.telemetry(position, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.MISSION)
        aligned = PoseTarget(
            self.home.x + 5.0, self.home.y, 10.0, math.pi / 2.0
        )
        self.controller.update(
            2.1,
            self.telemetry(aligned, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        output = self.controller.update(
            2.4,
            self.telemetry(aligned, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.RETURNING)

    def test_collinear_zero_hold_waypoint_uses_bounded_fly_through_radius(self) -> None:
        params = MissionParameters(
            waypoints=(
                Waypoint(20.0, 0.0, 10.0, yaw=0.0, hold=0.0),
                Waypoint(40.0, 0.0, 10.0, yaw=0.0, hold=0.0),
            ),
            prestream_duration=1.0,
            takeoff_altitude=10.0,
            return_altitude=10.0,
            takeoff_hold=0.2,
            fly_through_radius=8.0,
            max_mission_radius=60.0,
            max_altitude=20.0,
        )
        self.controller = MissionController(params)
        self.params = params
        self.advance_to_mission()

        seven_metres_short = PoseTarget(
            self.home.x + 13.0, self.home.y, 10.0, 0.0
        )
        output = self.controller.update(
            2.0,
            self.telemetry(
                seven_metres_short, armed=True, mode="OFFBOARD", landed=False
            ),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.MISSION)
        self.assertEqual(output.waypoint_index, 1)
        self.assertEqual(output.target.x, self.home.x + 40.0)

    def test_fly_through_never_cuts_a_route_turn(self) -> None:
        params = MissionParameters(
            waypoints=(
                Waypoint(20.0, 0.0, 10.0, yaw=0.0, hold=0.0),
                Waypoint(20.0, 20.0, 10.0, yaw=math.pi / 2.0, hold=0.0),
            ),
            prestream_duration=1.0,
            takeoff_altitude=10.0,
            return_altitude=10.0,
            takeoff_hold=0.2,
            fly_through_radius=8.0,
            max_mission_radius=60.0,
            max_altitude=20.0,
        )
        self.controller = MissionController(params)
        self.params = params
        self.advance_to_mission()

        seven_metres_short = PoseTarget(
            self.home.x + 13.0, self.home.y, 10.0, 0.0
        )
        output = self.controller.update(
            2.0,
            self.telemetry(
                seven_metres_short, armed=True, mode="OFFBOARD", landed=False
            ),
            True,
            True,
        )
        self.assertEqual(output.waypoint_index, 0)
        self.assertEqual(output.target.x, self.home.x + 20.0)

    def test_bounded_corner_handover_avoids_full_stop(self) -> None:
        params = MissionParameters(
            waypoints=(
                Waypoint(20.0, 0.0, 10.0, yaw=0.0, hold=0.0),
                Waypoint(20.0, 20.0, 10.0, yaw=math.pi / 2.0, hold=0.0),
            ),
            prestream_duration=1.0,
            takeoff_altitude=10.0,
            return_altitude=10.0,
            takeoff_hold=0.2,
            fly_through_radius=8.0,
            corner_fly_through_radius=10.0,
            max_mission_radius=60.0,
            max_altitude=20.0,
        )
        self.controller = MissionController(params)
        self.params = params
        self.advance_to_mission()

        nine_metres_short = PoseTarget(
            self.home.x + 11.0, self.home.y, 10.0, 0.0
        )
        output = self.controller.update(
            2.0,
            self.telemetry(
                nine_metres_short, armed=True, mode="OFFBOARD", landed=False
            ),
            True,
            True,
        )
        self.assertEqual(output.waypoint_index, 1)
        self.assertEqual(output.target.y, self.home.y + 20.0)

    def test_navigation_progress_stall_returns_in_simulation_time(self) -> None:
        params = MissionParameters(
            waypoints=(Waypoint(20.0, 0.0, 10.0, hold=0.2),),
            prestream_duration=1.0,
            takeoff_altitude=10.0,
            return_altitude=10.0,
            takeoff_hold=0.2,
            progress_timeout=2.0,
            progress_min_delta=0.5,
            max_mission_radius=60.0,
            max_altitude=20.0,
        )
        self.controller = MissionController(params)
        self.params = params
        self.advance_to_mission()
        hover = PoseTarget(self.home.x, self.home.y, 10.0)
        self.controller.update(
            2.0,
            self.telemetry(hover, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
            command_now=100.0,
        )
        output = self.controller.update(
            3.9,
            self.telemetry(hover, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
            command_now=200.0,
        )
        self.assertEqual(output.state, MissionState.MISSION)
        output = self.controller.update(
            4.1,
            self.telemetry(hover, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
            command_now=201.0,
        )
        self.assertEqual(output.state, MissionState.RETURNING)
        self.assertIn("no measurable progress", output.reason)

    def test_progress_watchdog_resets_for_every_waypoint_leg(self) -> None:
        self.params = MissionParameters(
            waypoints=(
                Waypoint(5.0, 0.0, 10.0, hold=0.2),
                Waypoint(5.0, 5.0, 10.0, hold=0.2),
            ),
            prestream_duration=1.0,
            takeoff_altitude=10.0,
            return_altitude=10.0,
            takeoff_hold=0.2,
            progress_timeout=1.0,
            progress_min_delta=0.1,
            max_mission_radius=60.0,
            max_altitude=20.0,
        )
        self.controller = MissionController(self.params)
        self.advance_to_mission()
        first = PoseTarget(self.home.x + 5.0, self.home.y, 10.0)
        self.controller.update(
            1.8,
            self.telemetry(first, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        output = self.controller.update(
            2.1,
            self.telemetry(first, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.MISSION)
        self.assertEqual(output.waypoint_index, 1)
        self.assertIsNone(self.controller.best_target_distance)
        self.assertIsNone(self.controller.last_progress_at)

        # More than one second elapses on the second leg.  Each sample moves
        # closer, so no timeout may be inherited from waypoint zero.
        for now, y_offset in ((2.2, 1.0), (2.8, 2.0), (3.4, 3.0)):
            pose = PoseTarget(self.home.x + 5.0, self.home.y + y_offset, 10.0)
            output = self.controller.update(
                now,
                self.telemetry(pose, armed=True, mode="OFFBOARD", landed=False),
                True,
                True,
            )
            self.assertEqual(output.state, MissionState.MISSION)
            self.assertEqual(output.waypoint_index, 1)

    def test_actual_pose_geofence_violation_latches_failsafe(self) -> None:
        self.advance_to_mission()
        outside = PoseTarget(
            self.home.x + self.params.max_mission_radius + self.params.geofence_margin + 0.1,
            self.home.y,
            10.0,
        )
        output = self.controller.update(
            2.0,
            self.telemetry(outside, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.FAILSAFE_LATCHED)
        self.assertIn("geofence", output.reason)

    def test_emergency_land_retries_use_command_clock_without_attempt_cap(self) -> None:
        params = MissionParameters(
            waypoints=(Waypoint(5.0, 0.0, 10.0),),
            prestream_duration=1.0,
            takeoff_altitude=10.0,
            return_altitude=10.0,
            takeoff_hold=0.2,
            progress_timeout=1.0,
            command_retry_interval=0.5,
            max_command_attempts=1,
            max_mission_radius=60.0,
            max_altitude=20.0,
        )
        self.controller = MissionController(params)
        self.params = params
        self.advance_to_takeoff()
        stuck = self.home
        self.controller.update(
            2.0,
            self.telemetry(stuck, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
            command_now=10.0,
        )
        first = self.controller.update(
            3.1,
            self.telemetry(stuck, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
            command_now=11.0,
        )
        self.assertEqual(first.state, MissionState.EMERGENCY_LAND)
        self.assertEqual(first.command, "AUTO.LAND")
        second = self.controller.update(
            3.1,
            self.telemetry(stuck, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
            command_now=11.6,
        )
        self.assertEqual(second.command, "AUTO.LAND")
        confirmed = self.controller.update(
            3.1,
            self.telemetry(stuck, armed=True, mode="AUTO.LAND", landed=False),
            True,
            True,
            command_now=12.2,
        )
        self.assertIsNone(confirmed.command)

    def test_prearm_critical_loss_never_emits_arm(self) -> None:
        self.controller.begin(0.0, self.home)
        output = self.controller.update(
            0.1,
            self.telemetry(self.home, connected=False, armed=False, landed=True),
            False,
            True,
        )
        self.assertEqual(output.state, MissionState.ABORTED)
        self.assertIsNone(output.command)

    def test_prearm_camera_loss_aborts_before_offboard_or_arm(self) -> None:
        self.controller.begin(0.0, self.home)
        output = self.controller.update(
            0.1,
            self.telemetry(self.home, connected=True, armed=False, landed=True),
            True,
            False,
        )
        self.assertEqual(output.state, MissionState.ABORTED)
        self.assertIsNone(output.command)

    def test_published_arm_enters_observable_non_retrying_ack_hold(self) -> None:
        self.controller.begin(0.0, self.home)
        self.controller.update(
            0.0, self.telemetry(self.home, landed=True), True, True
        )
        self.controller.update(
            1.1, self.telemetry(self.home, landed=True), True, True
        )
        arm = self.controller.update(
            1.2,
            self.telemetry(self.home, mode="OFFBOARD", landed=True),
            True,
            True,
        )
        self.assertEqual(arm.command, "ARM")

        self.controller.note_arm_request_published(1.2)
        hold = self.controller.update(
            1.3,
            self.telemetry(self.home, mode="OFFBOARD", landed=True),
            True,
            True,
        )
        self.assertEqual(hold.state, MissionState.ARM_ACK_HOLD)
        self.assertIsNone(hold.command)
        self.assertEqual(hold.target, PoseTarget(self.home.x, self.home.y, 10.0))
        with self.assertRaises(RuntimeError):
            self.controller.note_arm_request_published(1.4)

    def test_arm_ack_hold_perception_loss_latches_and_never_resumes_takeoff(self) -> None:
        self.controller.begin(0.0, self.home)
        self.controller.update(0.0, self.telemetry(self.home, landed=True), True, True)
        self.controller.update(1.1, self.telemetry(self.home, landed=True), True, True)
        self.controller.update(
            1.2, self.telemetry(self.home, mode="OFFBOARD", landed=True), True, True
        )
        self.controller.note_arm_request_published(1.2)

        unhealthy = self.controller.update(
            1.3,
            self.telemetry(
                self.home, armed=False, mode="OFFBOARD", landed=True
            ),
            True,
            False,
        )
        self.assertEqual(unhealthy.state, MissionState.FAILSAFE_LATCHED)
        self.assertFalse(self.controller.terminal)
        self.assertTrue(self.controller.arm_transaction_pending)

        acknowledged_while_unhealthy = self.controller.update(
            1.4,
            self.telemetry(
                self.home, armed=True, mode="OFFBOARD", landed=False
            ),
            True,
            False,
        )
        self.assertEqual(
            acknowledged_while_unhealthy.state, MissionState.FAILSAFE_LATCHED
        )
        self.assertFalse(self.controller.arm_transaction_pending)
        self.assertTrue(self.controller.arm_transaction_acknowledged)

        recovered = self.controller.update(
            1.5,
            self.telemetry(
                self.home, armed=True, mode="OFFBOARD", landed=False
            ),
            True,
            True,
        )
        self.assertEqual(recovered.state, MissionState.FAILSAFE_LATCHED)

    def test_hard_failure_during_pending_arm_latches_even_while_disarmed(self) -> None:
        self.controller.begin(0.0, self.home)
        self.controller.update(0.0, self.telemetry(self.home, landed=True), True, True)
        self.controller.update(1.1, self.telemetry(self.home, landed=True), True, True)
        self.controller.update(
            1.2, self.telemetry(self.home, mode="OFFBOARD", landed=True), True, True
        )
        self.controller.note_arm_request_published(1.2)

        failed = self.controller.update(
            1.3,
            self.telemetry(
                self.home, connected=False, armed=False, mode="OFFBOARD", landed=True
            ),
            False,
            True,
            critical_health_reason="critical health failed: state_fresh",
        )
        self.assertEqual(failed.state, MissionState.FAILSAFE_LATCHED)
        self.assertTrue(self.controller.arm_transaction_pending)
        still_latched = self.controller.update(
            20.0,
            self.telemetry(
                self.home, connected=True, armed=False, mode="OFFBOARD", landed=True
            ),
            True,
            True,
        )
        self.assertEqual(still_latched.state, MissionState.FAILSAFE_LATCHED)
        self.assertEqual(still_latched.target, self.home)
        self.assertIsNone(still_latched.command)

    def test_arm_ack_timeout_and_late_ack_never_resume_takeoff(self) -> None:
        self.controller.begin(0.0, self.home)
        self.controller.update(0.0, self.telemetry(self.home, landed=True), True, True)
        self.controller.update(1.1, self.telemetry(self.home, landed=True), True, True)
        self.controller.update(
            1.2, self.telemetry(self.home, mode="OFFBOARD", landed=True), True, True
        )
        self.controller.note_arm_request_published(1.2)

        timed_out = self.controller.update(
            3.21,
            self.telemetry(self.home, armed=False, mode="OFFBOARD", landed=True),
            True,
            True,
        )
        self.assertEqual(timed_out.state, MissionState.FAILSAFE_LATCHED)
        self.assertIn("timed out", timed_out.reason)
        self.assertTrue(self.controller.arm_transaction_pending)

        late = self.controller.update(
            3.3,
            self.telemetry(self.home, armed=True, mode="OFFBOARD", landed=False),
            True,
            True,
        )
        self.assertEqual(late.state, MissionState.FAILSAFE_LATCHED)
        self.assertEqual(late.command, "HOVER")
        self.assertFalse(self.controller.arm_transaction_pending)
        self.assertTrue(self.controller.arm_transaction_acknowledged)

    def test_arm_ack_hold_still_enforces_the_actual_pose_geofence(self) -> None:
        self.controller.begin(0.0, self.home)
        self.controller.update(0.0, self.telemetry(self.home, landed=True), True, True)
        self.controller.update(1.1, self.telemetry(self.home, landed=True), True, True)
        self.controller.update(
            1.2, self.telemetry(self.home, mode="OFFBOARD", landed=True), True, True
        )
        self.controller.note_arm_request_published(1.2)
        outside = PoseTarget(
            self.home.x + self.params.max_mission_radius + self.params.geofence_margin + 1.0,
            self.home.y,
            self.home.z,
            self.home.yaw,
        )
        failed = self.controller.update(
            1.3,
            self.telemetry(outside, armed=False, mode="OFFBOARD", landed=True),
            True,
            True,
        )
        self.assertEqual(failed.state, MissionState.FAILSAFE_LATCHED)
        self.assertIn("geofence", failed.reason)

    def test_external_arm_before_arming_latches_failsafe(self) -> None:
        self.controller.begin(0.0, self.home)
        output = self.controller.update(
            0.1,
            self.telemetry(
                self.home,
                connected=True,
                armed=True,
                mode="OFFBOARD",
                landed=False,
            ),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.FAILSAFE_LATCHED)
        self.assertEqual(output.command, "HOVER")

    def test_ros_stamp_guard_rejects_frozen_stale_and_backwards_stamps(self) -> None:
        guard = RosTimeStampGuard()
        self.assertFalse(guard.healthy(10.0, 1.0, 0.5, 0.5))
        guard.observe(1.0, 10.0)
        self.assertTrue(guard.healthy(10.1, 1.1, 0.5, 0.5))
        guard.observe(1.0, 10.4)
        self.assertFalse(guard.healthy(10.6, 1.2, 0.5, 0.5))
        guard.observe(1.3, 10.6)
        self.assertTrue(guard.healthy(10.7, 1.4, 0.5, 0.5))
        guard.observe(1.2, 10.8)
        self.assertFalse(guard.healthy(10.8, 1.4, 0.5, 0.5))

        future = RosTimeStampGuard()
        future.observe(2.0, 20.0)
        self.assertFalse(future.healthy(20.0, 1.8, 0.5, 0.5))
        self.assertTrue(future.healthy(20.0, 1.8, 0.5, 0.5, 0.25))

    def test_adapter_critical_reason_is_preserved_by_failsafe(self) -> None:
        self.controller.begin(0.0, self.home)
        output = self.controller.update(
            0.1,
            self.telemetry(self.home, connected=True, armed=True, mode="OFFBOARD"),
            False,
            True,
            critical_health_reason="critical health failed: pose_stamp_ok",
        )
        self.assertEqual(output.state, MissionState.FAILSAFE_LATCHED)
        self.assertEqual(output.reason, "critical health failed: pose_stamp_ok")

    def test_return_request_is_rejected_outside_takeoff_or_mission(self) -> None:
        self.controller.begin(0.0, self.home)
        for state in (
            MissionState.PRESTREAM,
            MissionState.SET_OFFBOARD,
            MissionState.ARMING,
            MissionState.LANDING,
            MissionState.LANDED_WAIT,
            MissionState.DISARMING,
        ):
            self.controller.state = state
            self.assertFalse(self.controller.request_return(1.0, True, "illegal return"))
            self.assertEqual(self.controller.state, state)

    def test_prearm_abort_cannot_become_a_return_or_takeoff(self) -> None:
        self.controller.begin(0.0, self.home)
        self.controller.abort(0.1, False, self.home, "command guard rejected")
        self.assertEqual(self.controller.state, MissionState.ABORTED)
        output = self.controller.update(
            1.0,
            self.telemetry(self.home, connected=True, armed=False, landed=True),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.ABORTED)
        self.assertIsNone(output.command)
        self.assertIsNone(output.target)

    def test_terminal_state_without_home_preserves_original_reason(self) -> None:
        for state, reason in (
            (MissionState.ABORTED, "preflight is not healthy"),
            (MissionState.COMPLETE, "mission completed before home capture"),
        ):
            with self.subTest(state=state):
                controller = MissionController(self.params)
                controller.state = state
                controller.reason = reason

                output = controller.update(
                    0.1,
                    self.telemetry(self.home, connected=True, armed=False, landed=True),
                    True,
                    True,
                )

                self.assertEqual(output.state, state)
                self.assertEqual(output.reason, reason)
                self.assertIsNone(output.command)
                self.assertIsNone(output.target)

    def test_late_arm_after_prehome_abort_enters_and_remains_in_failsafe(self) -> None:
        self.controller.abort(0.1, False, self.home, "preflight is not healthy")
        self.assertIsNone(self.controller.home)
        self.assertEqual(self.controller.state, MissionState.ABORTED)

        first = self.controller.update(
            0.2,
            self.telemetry(
                self.home,
                connected=True,
                armed=True,
                mode="OFFBOARD",
                landed=False,
            ),
            True,
            True,
        )
        self.assertEqual(first.state, MissionState.FAILSAFE_LATCHED)
        self.assertEqual(first.command, "HOVER")
        self.assertEqual(first.target, self.home)
        self.assertIn("original terminal reason: preflight is not healthy", first.reason)

        second = self.controller.update(
            0.3,
            self.telemetry(
                self.home,
                connected=True,
                armed=True,
                mode="OFFBOARD",
                landed=False,
            ),
            True,
            True,
        )
        self.assertEqual(second.state, MissionState.FAILSAFE_LATCHED)
        self.assertEqual(second.reason, first.reason)
        self.assertEqual(second.target, self.home)

    def test_late_arm_feedback_after_abort_enters_failsafe(self) -> None:
        self.controller.begin(0.0, self.home)
        self.controller.abort(0.1, False, self.home, "prearm abort")
        output = self.controller.update(
            0.2,
            self.telemetry(
                self.home,
                connected=True,
                armed=True,
                mode="OFFBOARD",
                landed=False,
            ),
            True,
            True,
        )
        self.assertEqual(output.state, MissionState.FAILSAFE_LATCHED)
        self.assertEqual(output.command, "HOVER")


if __name__ == "__main__":
    unittest.main()
