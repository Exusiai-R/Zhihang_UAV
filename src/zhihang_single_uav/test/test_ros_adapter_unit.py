#!/usr/bin/env python3

import importlib.util
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import time

from geometry_msgs.msg import TwistStamped
from mavros_msgs.msg import State
from std_msgs.msg import Bool
from zhihang_perception_msgs.msg import TargetTrack, TargetTrackArray

from zhihang_single_uav.mission_core import (
    MissionController,
    MissionOutput,
    MissionParameters,
    MissionState,
    PoseTarget,
    RosTimeStampGuard,
    Telemetry,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "single_uav_adapter",
    str(PACKAGE_ROOT / "scripts" / "single_uav_mission_node.py"),
)
ADAPTER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(ADAPTER)
NODE = ADAPTER.SingleUavMissionNode

VEHICLE = "/standard_vtol_0"
BASE = "/xtdrone/standard_vtol_0"
OWN = "/zhihang_single_uav"
BRIDGE = "/standard_vtol_0_communication"
COMPETITOR = "/competing_controller"
CONTROL_TOPICS = tuple(
    BASE + suffix
    for suffix in (
        "/cmd_pose_flu",
        "/cmd_pose_enu",
        "/cmd_vel_flu",
        "/cmd_vel_enu",
        "/cmd_accel_flu",
        "/cmd_accel_enu",
        "/cmd",
    )
)


class RosAdapterUnitTest(unittest.TestCase):
    def test_dynamic_world_target_is_converted_to_local_before_follow(self):
        node = object.__new__(NODE)
        node.lock = threading.RLock()
        node.params = Mock(follow_enabled=True)
        node.controller = Mock(state=MissionState.MISSION)
        node.world_from_local = ADAPTER.RigidTransform(
            (100.0, 200.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        node.follow_band_min = -1000.0
        node.follow_band_max = 1000.0
        node.uav_id = 0
        node.follow_max_covariance_std_m = 5.0
        node.follow_optional_budget_sec = 20.0
        node.follow_min_budget_sec = 10.0
        track = TargetTrack()
        track.class_id = 7
        track.state = TargetTrack.STATE_CONFIRMED
        track.hit_count = 8
        track.position_enu.x = 110.0
        track.position_enu.y = 220.0
        track.covariance_xy = [1.0, 0.0, 0.0, 1.0]
        message = TargetTrackArray(tracks=[track])

        with patch.object(ADAPTER.rospy.Time, "now") as now:
            now.return_value.to_sec.return_value = 50.0
            node._dynamic_tracks_cb(message)

        target = node.controller.set_follow_target.call_args.args[1]
        self.assertEqual((10.0, 20.0, 0.0), (target.x, target.y, target.z))

    def test_source_owned_person_candidate_gets_only_bounded_follow(self):
        node = object.__new__(NODE)
        node.lock = threading.RLock()
        node.params = Mock(follow_enabled=True)
        node.controller = Mock(state=MissionState.MISSION)
        node.world_from_local = ADAPTER.RigidTransform(
            (100.0, 200.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        node.uav_id = 2
        node.follow_max_covariance_std_m = 5.0
        node.follow_optional_budget_sec = 40.0
        node.follow_min_budget_sec = 10.0
        node.provisional_follow_duration_sec = 8.0
        node.provisional_follow_min_hits = 2
        track = TargetTrack()
        track.class_id = 7
        track.state = TargetTrack.STATE_TENTATIVE
        track.hit_count = 2
        track.position_enu.x = 112.0
        track.position_enu.y = 218.0
        track.covariance_xy = [1.0, 0.0, 0.0, 1.0]

        with patch.object(ADAPTER.rospy.Time, "now") as now, \
                patch.object(ADAPTER.rospy, "loginfo_throttle"):
            now.return_value.to_sec.return_value = 60.0
            node._provisional_dynamic_cb(TargetTrackArray(tracks=[track]))

        call = node.controller.set_follow_target.call_args
        target = call.args[1]
        self.assertEqual((12.0, 18.0, 0.0), (target.x, target.y, target.z))
        self.assertEqual(call.kwargs["budget_sec"], 8.0)

    @staticmethod
    def _velocity_gate_node():
        node = object.__new__(NODE)
        node.lock = threading.RLock()
        node.velocity_msg = None
        node.last_velocity_mono = None
        node.velocity_timeout = 1.0
        node.stamp_future_tolerance = 0.25
        node.prearm_velocity_stable_duration = 2.0
        node.prearm_velocity_xy_tolerance = 0.05
        node.prearm_velocity_z_tolerance = 0.03
        node.prearm_velocity_xy_exit_tolerance = 0.10
        node.prearm_velocity_z_exit_tolerance = 0.10
        node.prearm_velocity_z_pose_corroborated_exit_tolerance = 0.15
        node.prearm_velocity_ready_since = None
        node.prearm_velocity_stable_latched = False
        node.velocity_stamp_guard = RosTimeStampGuard()
        node._vertical_velocity_exit_pose_corroborated = Mock(
            return_value=(False, {})
        )
        return node

    @staticmethod
    def _push_velocity(
        node,
        received_at: float,
        ros_stamp: float,
        x: float,
        y: float = 0.0,
        z: float = 0.0,
    ):
        msg = TwistStamped()
        msg.header.stamp = ADAPTER.rospy.Time.from_sec(ros_stamp)
        msg.twist.linear.x = x
        msg.twist.linear.y = y
        msg.twist.linear.z = z
        with patch.object(ADAPTER.time, "monotonic", return_value=received_at):
            node._velocity_cb(msg)
        return node._ground_motion_status(received_at, ros_stamp)

    def _latch_velocity_gate(self):
        node = self._velocity_gate_node()
        for offset in (0.0, 1.0, 2.0):
            stable, details = self._push_velocity(
                node,
                received_at=10.0 + offset,
                ros_stamp=100.0 + offset,
                x=0.05,
                z=0.03,
            )
        self.assertTrue(stable, details)
        self.assertTrue(node.prearm_velocity_stable_latched)
        return node, details

    def test_prearm_velocity_schmitt_latch_and_strict_reentry(self) -> None:
        node, details = self._latch_velocity_gate()
        self.assertEqual(details["ground_motion_gate_state"], "LATCHED")
        self.assertEqual(details["ground_motion_active_threshold_band"], "exit")
        self.assertEqual(details["ground_motion_active_xy_tolerance_mps"], 0.10)
        self.assertEqual(details["ground_motion_active_z_tolerance_mps"], 0.10)

        # Both exit boundaries are inclusive after the strict dwell has latched.
        stable, details = self._push_velocity(node, 12.25, 102.25, 0.10, z=0.10)
        self.assertTrue(stable)
        self.assertFalse(details["ground_motion_within_entry_threshold"])
        self.assertTrue(details["ground_motion_within_exit_threshold"])

        # Crossing either exit threshold clears the latch immediately.
        stable, details = self._push_velocity(node, 12.5, 102.5, 0.100001)
        self.assertFalse(stable)
        self.assertFalse(node.prearm_velocity_stable_latched)
        self.assertEqual(
            details["ground_motion_gate_state"], "EXIT_THRESHOLD_EXCEEDED"
        )
        self.assertEqual(details["ground_motion_active_threshold_band"], "entry")

        # Returning only to the hysteresis band cannot restore the latch.
        stable, details = self._push_velocity(node, 12.75, 102.75, 0.08, z=0.04)
        self.assertFalse(stable)
        self.assertEqual(
            details["ground_motion_gate_state"], "STRICT_REENTRY_REQUIRED"
        )

        # The exact entry boundaries must remain continuous for a fresh 2 s.
        for received_at, ros_stamp in (
            (13.0, 103.0),
            (14.0, 104.0),
            (15.0, 105.0),
        ):
            stable, details = self._push_velocity(
                node, received_at, ros_stamp, 0.05, z=0.03
            )
        self.assertTrue(stable)
        self.assertEqual(details["ground_motion_stable_sec"], 2.0)
        self.assertTrue(details["ground_motion_stable_latched"])

        stable, details = self._push_velocity(node, 15.25, 105.25, 0.0, z=0.100001)
        self.assertFalse(stable)
        self.assertFalse(details["ground_motion_stable_latched"])
        self.assertEqual(
            details["ground_motion_gate_state"], "EXIT_THRESHOLD_EXCEEDED"
        )

    def test_prearm_velocity_metadata_failures_are_fail_closed(self) -> None:
        scenarios = ("fresh", "stamp", "finite")
        for scenario in scenarios:
            with self.subTest(scenario=scenario):
                node, _details = self._latch_velocity_gate()
                if scenario == "fresh":
                    stable, details = node._ground_motion_status(13.001, 103.001)
                    self.assertFalse(details["velocity_fresh"])
                    expected_state = "STALE"
                elif scenario == "stamp":
                    node.velocity_stamp_guard.fault = True
                    stable, details = node._ground_motion_status(12.1, 102.1)
                    self.assertFalse(details["velocity_stamp_ok"])
                    expected_state = "STAMP_INVALID"
                else:
                    stable, details = self._push_velocity(
                        node, 12.1, 102.1, float("nan")
                    )
                    self.assertFalse(details["velocity_valid"])
                    expected_state = "NONFINITE"

                self.assertFalse(stable)
                self.assertFalse(node.prearm_velocity_stable_latched)
                self.assertIsNone(node.prearm_velocity_ready_since)
                self.assertEqual(details["ground_motion_gate_state"], expected_state)
                self.assertEqual(
                    details["ground_motion_active_threshold_band"], "entry"
                )

    def test_vertical_velocity_wider_exit_requires_pose_corroboration(self) -> None:
        node, _details = self._latch_velocity_gate()
        node._vertical_velocity_exit_pose_corroborated.return_value = (
            True,
            {
                "ground_motion_corroboration_landed": True,
                "ground_motion_corroboration_position_drift_m": 0.08,
                "ground_motion_corroboration_yaw_drift_rad": 0.01,
            },
        )

        stable, details = self._push_velocity(
            node, 12.1, 102.1, x=0.04, z=0.15
        )
        self.assertTrue(stable, details)
        self.assertTrue(details["ground_motion_vertical_pose_corroborated"])
        self.assertEqual(details["ground_motion_active_z_tolerance_mps"], 0.15)

        # Corroboration loss restores the ordinary 0.10 m/s exit immediately.
        node._vertical_velocity_exit_pose_corroborated.return_value = (False, {})
        stable, details = self._push_velocity(
            node, 12.2, 102.2, x=0.04, z=0.100001
        )
        self.assertFalse(stable)
        self.assertEqual(
            details["ground_motion_gate_state"], "EXIT_THRESHOLD_EXCEEDED"
        )

    def test_vertical_velocity_pose_corroboration_is_fail_closed(self) -> None:
        node = self._pose_gate_node()
        node.preflight_anchor = PoseTarget(0.0, 0.0, 0.0, 0.0)
        node.preflight_pose_stable_latched = True
        node._landed = Mock(return_value=True)

        node._current_pose.return_value = PoseTarget(0.08, 0.0, 0.0, 0.01)
        corroborated, details = node._vertical_velocity_exit_pose_corroborated(
            10.0, 100.0
        )
        self.assertTrue(corroborated)
        self.assertAlmostEqual(
            details["ground_motion_corroboration_position_drift_m"], 0.08
        )

        for landed, pose in (
            (False, PoseTarget(0.08, 0.0, 0.0, 0.01)),
            (None, PoseTarget(0.08, 0.0, 0.0, 0.01)),
            (True, PoseTarget(0.100001, 0.0, 0.0, 0.01)),
            (True, PoseTarget(0.08, 0.0, 0.0, 0.200001)),
        ):
            with self.subTest(landed=landed, pose=pose):
                node._landed.return_value = landed
                node._current_pose.return_value = pose
                corroborated, _details = (
                    node._vertical_velocity_exit_pose_corroborated(10.1, 100.1)
                )
                self.assertFalse(corroborated)

    def test_prearm_velocity_sample_gap_requires_full_strict_reentry(self) -> None:
        node, _details = self._latch_velocity_gate()

        # A new sample after the one-second continuity bound cannot retain the
        # latch, even when its value is still inside the wider exit band.
        stable, details = self._push_velocity(node, 14.0, 104.0, 0.08, z=0.04)
        self.assertFalse(stable)
        self.assertFalse(details["ground_motion_stable_latched"])
        self.assertIsNone(node.prearm_velocity_ready_since)
        self.assertEqual(
            details["ground_motion_gate_state"], "STRICT_REENTRY_REQUIRED"
        )

        # Only a new uninterrupted two-second entry-band dwell can relatch.
        for offset in (0.0, 0.5, 1.0, 1.5, 2.0):
            stable, details = self._push_velocity(
                node,
                received_at=14.5 + offset,
                ros_stamp=104.5 + offset,
                x=0.05,
                z=0.03,
            )
            self.assertEqual(stable, offset == 2.0)
        self.assertEqual(details["ground_motion_stable_sec"], 2.0)
        self.assertTrue(details["ground_motion_stable_latched"])

    @staticmethod
    def _pose_gate_node():
        node = object.__new__(NODE)
        node.preflight_ready_since = None
        node.preflight_anchor = None
        node.preflight_pose_stable_latched = False
        node.preflight_stable_duration = 4.0
        node.preflight_position_tolerance = 0.05
        node.preflight_position_exit_tolerance = 0.10
        node.preflight_yaw_tolerance = 0.20
        node._current_pose = Mock(return_value=PoseTarget(0.0, 0.0, 0.0, 0.0))
        return node

    def test_preflight_pose_schmitt_latch_and_strict_reentry(self) -> None:
        node = self._pose_gate_node()

        details = node._update_preflight_pose_gate(10.0, True)
        self.assertEqual(details["preflight_pose_gate_state"], "QUALIFYING_ENTRY")
        self.assertFalse(details["preflight_pose_stable_latched"])

        # Crossing the strict entry boundary restarts the complete dwell.
        node._current_pose.return_value = PoseTarget(0.050001, 0.0, 0.0, 0.0)
        details = node._update_preflight_pose_gate(12.0, True)
        self.assertEqual(
            details["preflight_pose_gate_state"], "ENTRY_THRESHOLD_EXCEEDED"
        )
        self.assertEqual(node.preflight_ready_since, 12.0)

        # Remaining inside the strict band for four seconds latches the gate.
        node._current_pose.return_value = PoseTarget(0.050001, 0.0, 0.0, 0.0)
        details = node._update_preflight_pose_gate(16.0, True)
        self.assertEqual(details["preflight_pose_gate_state"], "LATCHED")
        self.assertTrue(details["preflight_pose_stable_latched"])
        self.assertEqual(details["preflight_pose_active_threshold_band"], "exit")
        self.assertTrue(node._preflight_contract(16.0, True)[0])

        # Bounded drift inside the wider exit band remains qualified.
        node._current_pose.return_value = PoseTarget(0.150000, 0.0, 0.0, 0.0)
        details = node._update_preflight_pose_gate(16.1, True)
        self.assertEqual(details["preflight_pose_gate_state"], "LATCHED")

        # Exceeding the exit boundary clears the latch and restarts strict dwell.
        node._current_pose.return_value = PoseTarget(0.150002, 0.0, 0.0, 0.0)
        details = node._update_preflight_pose_gate(16.2, True)
        self.assertEqual(
            details["preflight_pose_gate_state"], "EXIT_THRESHOLD_EXCEEDED"
        )
        self.assertFalse(details["preflight_pose_stable_latched"])
        self.assertFalse(node._preflight_contract(20.199, True)[0])

        node._current_pose.return_value = PoseTarget(0.150002, 0.0, 0.0, 0.0)
        details = node._update_preflight_pose_gate(20.2, True)
        self.assertTrue(details["preflight_pose_stable_latched"])

    def test_preflight_pose_gate_raw_failure_and_missing_pose_are_fail_closed(self):
        node = self._pose_gate_node()
        node._update_preflight_pose_gate(1.0, True)
        node._update_preflight_pose_gate(5.0, True)
        self.assertTrue(node.preflight_pose_stable_latched)

        details = node._update_preflight_pose_gate(5.1, False)
        self.assertEqual(details["preflight_pose_gate_state"], "RAW_PREFLIGHT_INVALID")
        self.assertFalse(node.preflight_pose_stable_latched)
        self.assertIsNone(node.preflight_ready_since)
        self.assertIsNone(node.preflight_anchor)

        node._current_pose.return_value = None
        details = node._update_preflight_pose_gate(6.0, True)
        self.assertEqual(details["preflight_pose_gate_state"], "POSE_MISSING")
        self.assertFalse(node.preflight_pose_stable_latched)

    def test_control_boolean_parameters_are_strict(self) -> None:
        for value in (True, False):
            with patch.object(ADAPTER.rospy, "get_param", return_value=value):
                self.assertIs(ADAPTER.strict_bool_param("~gate", False), value)
        for value in ("true", "false", 0, 1, None, [], {}):
            with self.subTest(value=value):
                with patch.object(ADAPTER.rospy, "get_param", return_value=value):
                    with self.assertRaises(ValueError):
                        ADAPTER.strict_bool_param("~gate", False)

    @staticmethod
    def _graph_node():
        node = object.__new__(NODE)
        node.command_ns = BASE
        node.vehicle_ns = VEHICLE
        node.uav_id = 0
        node.lock = threading.RLock()
        return node

    def _refresh_graph(self, competing_topic=None, extra_setpoint_owner=False):
        node = self._graph_node()
        publishers = {
            VEHICLE + "/mavros/setpoint_raw/local": [BRIDGE],
            BASE + "/cmd_pose_enu": [OWN],
            BASE + "/cmd": [OWN],
        }
        if competing_topic is not None:
            publishers.setdefault(competing_topic, []).append(COMPETITOR)
        if extra_setpoint_owner:
            publishers[VEHICLE + "/mavros/setpoint_raw/local"].append(COMPETITOR)
        subscribers = {topic: [BRIDGE] for topic in CONTROL_TOPICS}
        master = Mock()
        master.getSystemState.return_value = (
            list(publishers.items()),
            list(subscribers.items()),
            [],
        )
        with patch.object(ADAPTER.rosgraph, "Master", return_value=master):
            with patch.object(ADAPTER.rospy, "get_name", return_value=OWN):
                node._refresh_graph()
        return node

    def test_all_xtdrone_control_inputs_are_owned_exclusively(self) -> None:
        self.assertTrue(self._refresh_graph().interface_ok)
        for topic in CONTROL_TOPICS:
            with self.subTest(topic=topic):
                node = self._refresh_graph(competing_topic=topic)
                self.assertFalse(node.interface_ok)
                self.assertIn(COMPETITOR, node.other_control_publishers[topic])
        self.assertFalse(self._refresh_graph(extra_setpoint_owner=True).interface_ok)

    @staticmethod
    def _return_node(state: MissionState, armed: bool):
        node = object.__new__(NODE)
        node.lock = threading.RLock()
        node.control_authorized = True
        node.state_msg = State(connected=True, armed=armed, mode="OFFBOARD")
        node.controller = MissionController(MissionParameters())
        node.params = node.controller.params
        node.controller.home = PoseTarget(0.0, 0.0, 0.0)
        node.controller.state = state
        node._current_pose = Mock(return_value=PoseTarget(1.0, 0.0, 5.0, 0.0))
        node.fleet_return_phase = False
        node._update_clock_guard = Mock(return_value=True)
        node.last_ros_time = 1.0
        node._health = Mock(return_value=(True, False, True, {}))
        return node

    def test_return_service_state_and_armed_guards(self) -> None:
        allowed = {
            MissionState.TAKEOFF,
            MissionState.MISSION,
            MissionState.HOLDING,
            MissionState.RETURN_TO_HOLD,
            MissionState.WAIT_LAND_CLEARANCE,
        }
        for state in MissionState:
            with self.subTest(state=state):
                node = self._return_node(state, True)
                response = node._return_service(None)
                self.assertEqual(response.success, state in allowed)
                expected = MissionState.RETURNING if state in allowed else state
                self.assertEqual(node.controller.state, expected)
        for state in allowed:
            with self.subTest(disarmed_state=state):
                node = self._return_node(state, False)
                response = node._return_service(None)
                self.assertFalse(response.success)
                self.assertEqual(node.controller.state, state)

    def test_tripped_watchdog_blocks_every_command(self) -> None:
        node = object.__new__(NODE)
        node.control_authorized = True
        node.state_msg = State(connected=True, armed=True, mode="OFFBOARD")
        node.watchdog_tripped = threading.Event()
        node.watchdog_tripped.set()
        for command in ("HOVER", "OFFBOARD", "ARM", "DISARM", "AUTO.LOITER", "AUTO.LAND"):
            with self.subTest(command=command):
                self.assertFalse(node._command_safe(command, True, True))

    def test_lost_watchdog_blocks_normal_control_but_not_failsafe_modes(self) -> None:
        node = object.__new__(NODE)
        node.control_authorized = True
        node.state_msg = State(connected=True, armed=True, mode="OFFBOARD")
        node.watchdog_tripped = threading.Event()
        node._watchdog_ok = Mock(return_value=False)
        node.controller = Mock()
        node.controller.state = MissionState.FAILSAFE_LATCHED
        self.assertTrue(node._command_safe("HOVER", False, False))
        self.assertTrue(node._command_safe("AUTO.LOITER", False, False))
        node.controller.state = MissionState.EMERGENCY_LAND
        self.assertTrue(node._command_safe("AUTO.LAND", False, False))
        node.controller.state = MissionState.SET_OFFBOARD
        self.assertFalse(node._command_safe("OFFBOARD", True, True))

    def test_normal_auto_land_is_guarded_by_low_home_local_pose(self) -> None:
        node = object.__new__(NODE)
        node.control_authorized = True
        node.state_msg = State(connected=True, armed=True, mode="OFFBOARD")
        node.watchdog_tripped = threading.Event()
        node._watchdog_ok = Mock(return_value=True)
        node.controller = MissionController(
            MissionParameters(position_tolerance=1.0, landed_altitude_tolerance=0.35)
        )
        node.controller.home = PoseTarget(2.0, 3.0, 0.0, 0.0)
        node.controller.state = MissionState.LANDED_WAIT
        node.params = node.controller.params

        node._current_pose = Mock(return_value=PoseTarget(2.2, 3.1, 0.1, 0.0))
        self.assertTrue(node._command_safe("AUTO.LAND", True, True))

        node._current_pose.return_value = PoseTarget(2.2, 3.1, 1.0, 0.0)
        self.assertFalse(node._command_safe("AUTO.LAND", True, True))

        node._current_pose.return_value = PoseTarget(4.0, 3.0, 0.1, 0.0)
        self.assertFalse(node._command_safe("AUTO.LAND", True, True))

    def test_ready_to_not_ready_transition_latches_watchdog_trip(self) -> None:
        node = object.__new__(NODE)
        node.lock = threading.RLock()
        node.watchdog_ready = True
        node.watchdog_was_ready = True
        node.watchdog_tripped = threading.Event()
        node._watchdog_ready_cb(Bool(data=False))
        self.assertTrue(node.watchdog_tripped.is_set())

    def test_pipeline_health_gate_is_fresh_fail_closed_and_optional(self) -> None:
        node = object.__new__(NODE)
        node.require_pipeline_health = True
        node.pipeline_health_timeout = 1.0
        node.pipeline_ready = False
        node.pipeline_was_ready = False
        node.last_pipeline_ready_mono = None
        node.last_pipeline_health_mono = None
        node.pipeline_health_state = "LOST"
        node.pipeline_health_mission_state = ""
        node.pipeline_health_contract_faulted = True
        node.controller = MissionController(MissionParameters())
        self.assertFalse(node._pipeline_ok(10.0))

        with patch.object(ADAPTER.time, "monotonic", return_value=10.0):
            node.lock = threading.RLock()
            node._pipeline_ready_cb(Bool(data=True))
        self.assertTrue(node._pipeline_ok(10.9))
        self.assertFalse(node._pipeline_ok(11.01))

        node.require_pipeline_health = False
        self.assertTrue(node._pipeline_ok(9999.0))

    def test_pipeline_phase_lag_waiver_is_exact_and_bounded_to_arm_ack(self) -> None:
        node = object.__new__(NODE)
        node.require_pipeline_health = True
        node.pipeline_health_timeout = 1.0
        node.pipeline_ready = False
        node.pipeline_was_ready = True
        node.last_pipeline_ready_mono = 10.0
        node.last_pipeline_health_mono = 10.0
        node.pipeline_health_state = "LOST"
        node.pipeline_health_mission_state = "ARMING"
        node.pipeline_health_contract_faulted = False
        node.controller = MissionController(MissionParameters())
        node.controller.state = MissionState.ARM_ACK_HOLD

        self.assertTrue(node._pipeline_ok(10.5))
        node.pipeline_health_mission_state = "ARM_ACK_HOLD"
        self.assertFalse(node._pipeline_ok(10.5))
        node.pipeline_health_mission_state = "ARMING"
        node.pipeline_health_contract_faulted = True
        self.assertFalse(node._pipeline_ok(10.5))
        node.pipeline_health_contract_faulted = False
        self.assertFalse(node._pipeline_ok(11.01))
        node.last_pipeline_health_mono = 11.0
        node.controller.state = MissionState.TAKEOFF
        self.assertFalse(node._pipeline_ok(11.1))

    def test_start_evidence_work_never_holds_the_telemetry_lock(self) -> None:
        node = object.__new__(NODE)
        node.lock = threading.RLock()
        node.start_in_progress = False
        node.start_reservation_epoch = 0
        node.active_start_reservation_epoch = None
        node.start_reservation_cancelled = False
        node.start_reservation_cancel_reason = ""
        node.start_reservation_plan_identity = None
        node.control_authorized = True
        node.started_armed_fault = False
        node.controller = Mock()
        node.controller.state = MissionState.WAIT_READY
        node.preflight_ready_since = 1.0
        node.preflight_stable_duration = 0.25
        node.state_msg = State(connected=True, armed=False, mode="MANUAL")
        node._current_pose = Mock(return_value=PoseTarget(0.0, 0.0, 0.0, 0.0))

        telemetry_callback_completed = threading.Event()

        def slow_evidence_work():
            def telemetry_callback():
                with node.lock:
                    telemetry_callback_completed.set()

            worker = threading.Thread(target=telemetry_callback)
            worker.start()
            self.assertTrue(
                telemetry_callback_completed.wait(0.5),
                "provenance work starved telemetry callbacks",
            )
            worker.join(timeout=0.5)
            return ""

        node._start_flight_evidence = slow_evidence_work
        with patch.object(ADAPTER.time, "monotonic", return_value=10.0), patch.object(
            ADAPTER.rospy.Time,
            "now",
            return_value=ADAPTER.rospy.Time.from_sec(10.0),
        ):
            response = node._start_service(None)

        self.assertTrue(response.success, response.message)
        self.assertFalse(node.start_in_progress)
        node.controller.begin.assert_called_once_with(
            10.0, PoseTarget(0.0, 0.0, 0.0, 0.0)
        )

    def test_start_reservation_rejects_a_concurrent_start(self) -> None:
        node = object.__new__(NODE)
        node.lock = threading.RLock()
        node.start_in_progress = True
        node.start_reservation_epoch = 1
        node.active_start_reservation_epoch = 1
        node.start_reservation_cancelled = False
        node.start_reservation_cancel_reason = ""
        node.start_reservation_plan_identity = None
        node.control_authorized = True
        node.started_armed_fault = False
        node.controller = Mock()
        node.controller.state = MissionState.WAIT_READY
        node.preflight_ready_since = 1.0
        node.preflight_stable_duration = 0.25
        node.state_msg = State(connected=True, armed=False, mode="MANUAL")
        node._current_pose = Mock(return_value=PoseTarget(0.0, 0.0, 0.0, 0.0))
        node._start_flight_evidence = Mock(return_value="")

        response = node._start_service(None)
        self.assertFalse(response.success)
        self.assertIn("already in progress", response.message)
        node._start_flight_evidence.assert_not_called()

    @staticmethod
    def _prearm_hold_node(state: MissionState):
        node = object.__new__(NODE)
        node.controller = Mock()
        node.controller.state = state
        node.state_msg = State(connected=True, armed=False, mode="OFFBOARD")
        node.prearm_unhealthy_since = None
        node.prearm_health_loss_grace = 4.0
        return node

    @staticmethod
    def _healthy_hard_guards():
        return {
            "pose_valid": True,
            "use_sim_time": True,
            "interface_ok": True,
            "watchdog_ok": True,
            "watchdog_tripped": False,
            "started_armed_fault": False,
        }

    def test_transient_freshness_loss_holds_only_before_arming(self) -> None:
        for state in (MissionState.PRESTREAM, MissionState.SET_OFFBOARD):
            with self.subTest(state=state):
                node = self._prearm_hold_node(state)
                details = self._healthy_hard_guards()
                self.assertTrue(
                    node._prearm_health_hold(10.0, False, True, details)
                )
                self.assertTrue(details["prearm_health_hold"])
                self.assertTrue(
                    node._prearm_health_hold(13.9, False, True, details)
                )
                self.assertFalse(
                    node._prearm_health_hold(14.0, False, True, details)
                )

        for state in (MissionState.ARMING, MissionState.TAKEOFF, MissionState.MISSION):
            with self.subTest(state=state):
                node = self._prearm_hold_node(state)
                self.assertFalse(
                    node._prearm_health_hold(
                        10.0, False, True, self._healthy_hard_guards()
                    )
                )

    def test_transient_perception_loss_holds_without_masking_timeout(self) -> None:
        node = self._prearm_hold_node(MissionState.PRESTREAM)
        details = self._healthy_hard_guards()
        self.assertTrue(node._prearm_health_hold(10.0, True, False, details))
        self.assertEqual(details["prearm_health_hold_reason"], "perception")
        self.assertTrue(node._prearm_health_hold(13.99, True, False, details))
        self.assertFalse(node._prearm_health_hold(14.0, True, False, details))

    def test_prearm_hold_never_masks_a_hard_guard_failure(self) -> None:
        for key in (
            "pose_valid",
            "use_sim_time",
            "interface_ok",
            "watchdog_ok",
        ):
            with self.subTest(key=key):
                node = self._prearm_hold_node(MissionState.PRESTREAM)
                details = self._healthy_hard_guards()
                details[key] = False
                self.assertFalse(
                    node._prearm_health_hold(10.0, False, True, details)
                )

        node = self._prearm_hold_node(MissionState.PRESTREAM)
        node.state_msg.connected = False
        self.assertFalse(
            node._prearm_health_hold(
                10.0, False, True, self._healthy_hard_guards()
            )
        )

    def test_recovered_health_clears_prearm_hold(self) -> None:
        node = self._prearm_hold_node(MissionState.PRESTREAM)
        details = self._healthy_hard_guards()
        self.assertTrue(node._prearm_health_hold(10.0, False, True, details))
        self.assertFalse(node._prearm_health_hold(11.0, True, True, details))
        self.assertIsNone(node.prearm_unhealthy_since)

    def test_only_first_guarded_arm_request_is_published(self) -> None:
        node = object.__new__(NODE)
        node.arm_request_published = False
        node._command_safe = Mock(return_value=True)
        self.assertEqual(node._command_disposition("ARM", True, True), "publish")
        node.arm_request_published = True
        node._command_safe.reset_mock()
        self.assertEqual(node._command_disposition("ARM", True, True), "suppress")
        node._command_safe.assert_not_called()

    def test_first_unsafe_arm_and_non_arm_commands_are_never_suppressed(self) -> None:
        node = object.__new__(NODE)
        node.arm_request_published = False
        node._command_safe = Mock(return_value=False)
        self.assertEqual(node._command_disposition("ARM", False, True), "reject")
        node.arm_request_published = True
        self.assertEqual(node._command_disposition("OFFBOARD", False, True), "reject")

    def test_successful_arm_publish_commits_pending_transaction_once(self) -> None:
        node = object.__new__(NODE)
        node.controller = MissionController(MissionParameters())
        home = PoseTarget(0.0, 0.0, 0.0, 0.0)
        node.controller.home = home
        node.controller.state = MissionState.ARMING
        node.arm_request_published = False
        output = MissionOutput(MissionState.ARMING, home, "ARM", 0)

        committed = node._commit_arm_publication(2.0, home, output)
        self.assertTrue(node.arm_request_published)
        self.assertTrue(node.controller.arm_transaction_pending)
        self.assertEqual(node.controller.state, MissionState.ARM_ACK_HOLD)
        self.assertEqual(committed.state, MissionState.ARMING)
        self.assertEqual(committed.command, "ARM")

        node._command_safe = Mock(return_value=True)
        self.assertEqual(node._command_disposition("ARM", True, True), "suppress")
        node._command_safe.assert_not_called()

    def test_recorder_refuses_terminal_summary_while_arm_is_pending(self) -> None:
        node = object.__new__(NODE)
        node.flight_recorder = Mock()
        node.flight_recorder.record_event.return_value = True
        node.flight_recorder.write_terminal_summary.return_value = True
        node.controller = MissionController(MissionParameters())
        node.controller.arm_transaction_pending = True
        node.params = node.controller.params
        node.last_recorded_state = MissionState.ARM_ACK_HOLD.value
        node.last_event_publish = 0.0
        node.terminal_summary_requested = False
        telemetry = Telemetry(
            PoseTarget(0.0, 0.0, 0.0, 0.0),
            connected=True,
            armed=False,
            mode="OFFBOARD",
            landed=True,
        )
        output = MissionOutput(
            MissionState.ABORTED,
            None,
            None,
            0,
            "synthetic pending-transaction regression",
        )

        node._record_output(
            now_mono=10.0,
            mission_now=2.0,
            telemetry=telemetry,
            output=output,
            disposition=None,
            details={},
        )
        node.flight_recorder.write_terminal_summary.assert_not_called()
        self.assertFalse(node.terminal_summary_requested)

        node.controller.arm_transaction_pending = False
        node._record_output(
            now_mono=11.1,
            mission_now=3.0,
            telemetry=telemetry,
            output=output,
            disposition=None,
            details={},
        )
        node.flight_recorder.write_terminal_summary.assert_called_once()
        self.assertTrue(node.terminal_summary_requested)

    def test_fleet_hard_health_is_independent_from_perception_readiness(self) -> None:
        node = object.__new__(NODE)
        node.fleet_status_pub = Mock()
        node.fleet_store = Mock(committed=None, staged=None)
        node.params = MissionParameters()
        node.controller = MissionController(node.params)
        node.controller.home = PoseTarget(0.0, 0.0, 0.0, 0.0)
        node.controller.state = MissionState.ARM_ACK_HOLD
        node.uav_id = 0
        node.fleet_return_phase = False
        node.state_msg = State(connected=True, armed=False, mode="OFFBOARD")
        node.world_from_local = None
        node.watchdog_tripped = threading.Event()
        node.timing_fault = False
        node.preflight_ready_since = None
        node.preflight_stable_duration = 4.0
        node._landed = Mock(return_value=True)
        node._current_pose = Mock(return_value=PoseTarget(0.0, 0.0, 0.0, 0.0))

        with patch.object(
            ADAPTER.rospy.Time,
            "now",
            return_value=ADAPTER.rospy.Time.from_sec(10.0),
        ):
            node._publish_fleet_status(
                10.0,
                perception=False,
                details={"critical_health": True},
            )

        message = node.fleet_status_pub.publish.call_args.args[0]
        self.assertTrue(message.healthy)
        self.assertFalse(message.perception_ready)
        self.assertFalse(message.preflight_ready)
        self.assertEqual(message.preflight_stable_sec, 0.0)
        self.assertEqual(message.failure_reason, "")

    def test_fleet_preflight_contract_requires_current_full_stability_window(self):
        node = object.__new__(NODE)
        node.preflight_ready_since = 5.0
        node.preflight_stable_duration = 4.0

        warming, warming_sec = node._preflight_contract(8.999, True)
        ready, stable_sec = node._preflight_contract(9.0, True)
        lost, lost_sec = node._preflight_contract(10.0, False)

        self.assertFalse(warming)
        self.assertAlmostEqual(warming_sec, 3.999)
        self.assertTrue(ready)
        self.assertEqual(stable_sec, 4.0)
        self.assertFalse(lost)
        self.assertEqual(lost_sec, 0.0)


if __name__ == "__main__":
    unittest.main()
