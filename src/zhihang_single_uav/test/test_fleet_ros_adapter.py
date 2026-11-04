#!/usr/bin/env python3

import importlib.util
import math
from dataclasses import replace
from pathlib import Path
import threading
import unittest
from unittest.mock import Mock, patch

from mavros_msgs.msg import State
from std_srvs.srv import TriggerResponse
from zhihang_fleet_msgs.msg import CoverageSegment, RoutePoint
from zhihang_fleet_msgs.srv import (
    CommitPlanRequest,
    DirectiveRequest,
    ReleaseRequest,
    StagePlanRequest,
)
from zhihang_fleet_manager.fleet_control_core import build_p2_full_coverage_plan

from zhihang_single_uav.fleet_route import (
    FleetPlanStore,
    MapPoint,
    RigidTransform,
)
from zhihang_single_uav.mission_core import MissionController, MissionParameters, MissionState, PoseTarget


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "single_uav_fleet_adapter",
    str(PACKAGE_ROOT / "scripts" / "single_uav_mission_node.py"),
)
ADAPTER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(ADAPTER)
NODE = ADAPTER.SingleUavMissionNode


def _segment_message(segment):
    message = CoverageSegment()
    message.header.frame_id = segment.frame_id
    message.plan_id = segment.plan_id
    message.plan_hash = segment.plan_hash
    message.uav_index = segment.uav_index
    message.lane_id = segment.lane_id
    message.segment_id = segment.segment_id
    message.generation = segment.generation
    message.transit_altitude_m = segment.transit_altitude_m
    message.estimated_length_m = segment.estimated_length_m
    message.points = [
        RoutePoint(x=point.x, y=point.y, z=point.z, yaw=point.yaw)
        for point in segment.points
    ]
    return message


def _request_for(uav_index):
    plan = build_p2_full_coverage_plan()
    request = StagePlanRequest()
    request.plan_id = plan.plan_id
    request.plan_hash = plan.plan_hash
    request.uav_index = uav_index
    request.segments = [
        _segment_message(segment) for segment in plan.segments_by_uav[uav_index]
    ]
    return plan, request


def _ground_node(uav_index=1):
    node = object.__new__(NODE)
    node.lock = threading.RLock()
    node.uav_id = uav_index
    node.fleet_interface_authorized = True
    node.fleet_store = FleetPlanStore()
    node.fleet_return_phase = False
    node.base_params = MissionParameters()
    node.params = node.base_params
    node.controller = MissionController(node.params)
    node.last_recorded_state = node.controller.state.value
    node.control_authorized = True
    node.started_armed_fault = False
    node.preflight_ready_since = 0.0
    node.preflight_stable_duration = 0.0
    node.fleet_origin_clear_vertical_m = 12.0
    node.start_in_progress = False
    node.start_reservation_epoch = 0
    node.active_start_reservation_epoch = None
    node.start_reservation_cancelled = False
    node.start_reservation_cancel_reason = ""
    node.start_reservation_plan_identity = None
    node.state_msg = State(connected=True, armed=False, mode="OFFBOARD")
    node.world_from_local = RigidTransform((2.3, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    node.max_target_step = 60.0
    node.follow_max_step_m = 300.0
    node.last_actual_target = None
    node.last_actual_target_state = None
    node._landed = Mock(return_value=True)
    node._current_pose = Mock(return_value=PoseTarget(0.0, 0.0, 0.0, 0.0))
    node._start_flight_evidence = Mock(return_value="")
    return node


def _stage_and_commit(node):
    plan, stage_request = _request_for(node.uav_id)
    staged = node._fleet_stage_service(stage_request)
    assert staged.accepted, staged.reason
    committed = node._fleet_commit_service(
        CommitPlanRequest(
            plan_id=plan.plan_id,
            plan_hash=plan.plan_hash,
            uav_index=node.uav_id,
        )
    )
    assert committed.accepted, committed.reason
    return plan


class FleetRosAdapterUnitTest(unittest.TestCase):
    def test_adapter_authorization_requires_every_exact_gate(self):
        for uav_index in range(3):
            token = "ADAPT_STANDARD_VTOL_{}".format(uav_index)
            self.assertTrue(
                ADAPTER.fleet_adapter_is_authorized(uav_index, True, True, token)
            )
            for enabled, control, candidate in (
                (False, True, token),
                (True, False, token),
                (True, True, ""),
                (True, True, token + "_WRONG"),
            ):
                self.assertFalse(
                    ADAPTER.fleet_adapter_is_authorized(
                        uav_index, enabled, control, candidate
                    )
                )
        self.assertFalse(
            ADAPTER.fleet_adapter_is_authorized(3, True, True, "ADAPT_STANDARD_VTOL_3")
        )
        self.assertFalse(
            ADAPTER.fleet_adapter_is_authorized(0, 1, True, "ADAPT_STANDARD_VTOL_0")
        )

    def test_stage_commit_and_release_are_identity_checked(self):
        node = _ground_node(1)
        plan, request = _request_for(1)

        request.uav_index = 0
        rejected = node._fleet_stage_service(request)
        self.assertFalse(rejected.accepted)
        self.assertIsNone(node.fleet_store.staged)
        request.uav_index = 1

        staged = node._fleet_stage_service(request)
        self.assertTrue(staged.accepted, staged.reason)
        self.assertEqual(staged.staged_plan_hash, plan.plan_hash)
        wrong_commit = node._fleet_commit_service(
            CommitPlanRequest(plan_id=plan.plan_id, plan_hash="0" * 64, uav_index=1)
        )
        self.assertFalse(wrong_commit.accepted)
        committed = node._fleet_commit_service(
            CommitPlanRequest(
                plan_id=plan.plan_id,
                plan_hash=plan.plan_hash,
                uav_index=1,
            )
        )
        self.assertTrue(committed.accepted, committed.reason)
        self.assertEqual(
            node.params.return_timeout,
            ADAPTER.FLEET_RETURN_TIMEOUT_SEC,
        )
        self.assertEqual(node.params.return_timeout, 1800.0)
        self.assertEqual(
            node.params.waypoint_timeout,
            ADAPTER.FLEET_WAYPOINT_TIMEOUT_SEC,
        )
        self.assertEqual(node.params.waypoint_timeout, 900.0)
        self.assertEqual(
            node.params.progress_timeout,
            ADAPTER.FLEET_PROGRESS_TIMEOUT_SEC,
        )
        self.assertEqual(node.params.progress_timeout, 300.0)

        release = ReleaseRequest(
            plan_id=plan.plan_id,
            plan_hash=plan.plan_hash,
            uav_index=1,
            generation=0,
        )
        node._start_flight_evidence.side_effect = (
            "preflight is not yet stable",
            "",
        )
        node.preflight_anchor = PoseTarget(0.19, 0.0, 0.0, 0.0)
        node.preflight_pose_stable_latched = True
        with patch.object(
            ADAPTER.rospy.Time,
            "now",
            return_value=ADAPTER.rospy.Time.from_sec(10.0),
        ):
            first = node._fleet_release_service(release)
            self.assertFalse(first.accepted)
            self.assertFalse(node.fleet_store.released)
            second = node._fleet_release_service(release)
        self.assertTrue(second.accepted, second.reason)
        self.assertTrue(node.fleet_store.released)
        self.assertEqual(node.preflight_anchor, PoseTarget(0.0, 0.0, 0.0, 0.0))
        self.assertTrue(node.preflight_pose_stable_latched)
        third = node._fleet_release_service(release)
        self.assertFalse(third.accepted)
        self.assertEqual(node.start_reservation_epoch, 2)
        self.assertEqual(node.controller.state, MissionState.PRESTREAM)

    def test_return_cancels_a_late_release_before_controller_begin(self):
        node = _ground_node(1)
        plan = _stage_and_commit(node)
        evidence_entered = threading.Event()
        evidence_continue = threading.Event()

        def delayed_evidence():
            evidence_entered.set()
            self.assertTrue(evidence_continue.wait(1.0))
            return ""

        node._start_flight_evidence.side_effect = delayed_evidence
        release = ReleaseRequest(
            plan_id=plan.plan_id,
            plan_hash=plan.plan_hash,
            uav_index=1,
            generation=0,
        )
        directive = DirectiveRequest(
            plan_id=plan.plan_id,
            plan_hash=plan.plan_hash,
            uav_index=1,
            directive=DirectiveRequest.RETURN,
            reason="manager release outcome unknown",
        )
        result = {}

        def invoke_release():
            result["response"] = node._fleet_release_service(release)

        with patch.object(
            ADAPTER.rospy.Time,
            "now",
            return_value=ADAPTER.rospy.Time.from_sec(10.0),
        ):
            worker = threading.Thread(target=invoke_release)
            worker.start()
            self.assertTrue(evidence_entered.wait(0.5))
            cancelled = node._fleet_directive_service(directive)
            self.assertTrue(cancelled.accepted, cancelled.reason)
            self.assertTrue(node.start_in_progress)
            self.assertTrue(node.start_reservation_cancelled)
            evidence_continue.set()
            worker.join(timeout=1.0)

        self.assertFalse(worker.is_alive())
        self.assertFalse(result["response"].accepted)
        self.assertIn("cancelled before control transition", result["response"].reason)
        self.assertEqual(node.controller.state, MissionState.ABORTED)
        self.assertFalse(node.fleet_store.released)
        self.assertIsNone(node.fleet_store.committed)
        self.assertFalse(node.start_in_progress)

    def test_return_after_release_boundary_aborts_instead_of_only_latching(self):
        node = _ground_node(1)
        plan = _stage_and_commit(node)
        identity = (plan.plan_id, plan.plan_hash, 0)

        # Reproduce the narrow scheduling window after controller.begin and
        # mark_released have completed under the telemetry lock, but before the
        # release callback's finally block clears start_in_progress.
        node.controller.begin(10.0, node._current_pose())
        node.fleet_store.mark_released(*identity)
        node.start_reservation_epoch = 1
        node.active_start_reservation_epoch = 1
        node.start_reservation_plan_identity = identity
        node.start_in_progress = True

        directive = DirectiveRequest(
            plan_id=plan.plan_id,
            plan_hash=plan.plan_hash,
            uav_index=1,
            directive=DirectiveRequest.RETURN,
            reason="manager shutdown crossed the release response boundary",
        )
        with patch.object(
            ADAPTER.rospy.Time,
            "now",
            return_value=ADAPTER.rospy.Time.from_sec(10.1),
        ):
            returned = node._fleet_directive_service(directive)

        self.assertTrue(returned.accepted, returned.reason)
        self.assertEqual(returned.reason, "prearm mission safely cancelled")
        self.assertEqual(node.controller.state, MissionState.ABORTED)
        self.assertTrue(node.fleet_store.released)
        self.assertTrue(node.fleet_return_phase)
        self.assertFalse(node.start_reservation_cancelled)

    def test_fleet_status_exposes_unresolved_release_reservation(self):
        node = _ground_node(1)
        _stage_and_commit(node)
        node.fleet_status_pub = Mock()
        node.watchdog_tripped = threading.Event()
        node.timing_fault = False
        node.start_in_progress = True
        node.start_reservation_plan_identity = (
            node.fleet_store.committed.plan_id,
            node.fleet_store.committed.plan_hash,
            node.fleet_store.committed.generation,
        )

        with patch.object(
            ADAPTER.rospy.Time,
            "now",
            return_value=ADAPTER.rospy.Time.from_sec(10.0),
        ):
            node._publish_fleet_status(10.0, True, {"critical_health": True})

        message = node.fleet_status_pub.publish.call_args.args[0]
        self.assertEqual(message.mission_state, "RELEASE_PENDING")
        self.assertTrue(message.preflight_ready)
        self.assertGreaterEqual(message.preflight_stable_sec, 10.0)

    def test_hold_resume_and_return_latch_are_plan_scoped(self):
        node = _ground_node(1)
        plan = _stage_and_commit(node)
        node.state_msg.armed = True
        node._landed.return_value = False
        node.controller.home = PoseTarget(0.0, 0.0, 0.0, 0.0)
        node.controller.state = MissionState.MISSION
        current = PoseTarget(1877.7, 260.0, 25.5, 0.0)
        node._current_pose.return_value = current

        def directive(value, plan_hash=None):
            return DirectiveRequest(
                plan_id=plan.plan_id,
                plan_hash=plan.plan_hash if plan_hash is None else plan_hash,
                uav_index=1,
                directive=value,
                reason="unit test",
            )

        with patch.object(
            ADAPTER.rospy.Time,
            "now",
            return_value=ADAPTER.rospy.Time.from_sec(10.0),
        ):
            mismatch = node._fleet_directive_service(
                directive(DirectiveRequest.HOLD, plan_hash="0" * 64)
            )
            self.assertFalse(mismatch.accepted)
            held = node._fleet_directive_service(directive(DirectiveRequest.HOLD))
            self.assertTrue(held.accepted, held.reason)
            self.assertEqual(node.controller.state, MissionState.HOLDING)
            resumed = node._fleet_directive_service(directive(DirectiveRequest.RESUME))
            self.assertTrue(resumed.accepted, resumed.reason)
            self.assertEqual(node.controller.state, MissionState.MISSION)
            returned = node._fleet_directive_service(directive(DirectiveRequest.RETURN))
            self.assertTrue(returned.accepted, returned.reason)
            self.assertEqual(node.controller.state, MissionState.RETURN_TO_HOLD)
            self.assertTrue(node.fleet_return_phase)
            self.assertEqual(node.controller.fleet_return_path[0], current)
            node.last_actual_target = PoseTarget(
                current.x + 40.0, current.y, current.z, current.yaw
            )
            for target in node.controller.fleet_return_path:
                self.assertTrue(node._target_safe(target))
                node.last_actual_target = target

            # Service retries are idempotent after landing clearance and must
            # never send the aircraft back to the return hold.
            node.controller.state = MissionState.WAIT_LAND_CLEARANCE
            cleared = node._fleet_directive_service(
                directive(DirectiveRequest.LAND_CLEARANCE)
            )
            self.assertTrue(cleared.accepted, cleared.reason)
            self.assertEqual(node.controller.state, MissionState.RETURNING)
            duplicate = node._fleet_directive_service(
                directive(DirectiveRequest.LAND_CLEARANCE)
            )
            self.assertTrue(duplicate.accepted, duplicate.reason)
            self.assertEqual(node.controller.state, MissionState.RETURNING)

    def test_target_sanitizer_reports_coordinate_failure_separately(self):
        node = _ground_node(0)
        node.controller.home = PoseTarget(0.0, 0.0, 0.0, 0.0)
        node.last_actual_target = None
        self.assertIsNone(
            node._target_rejection_reason(PoseTarget(1.0, 2.0, 10.0, 0.0))
        )
        self.assertEqual(
            "non-finite coordinate",
            node._target_rejection_reason(PoseTarget(float("nan"), 0.0, 10.0, 0.0)),
        )
        self.assertEqual(
            "outside mission radius",
            node._target_rejection_reason(
                PoseTarget(node.params.max_mission_radius + 1.0, 0.0, 10.0, 0.0)
            ),
        )

    def test_target_sanitizer_allows_follow_to_route_handoff(self):
        node = _ground_node(0)
        node.controller.home = PoseTarget(0.0, 0.0, 0.0, 0.0)
        node.params = replace(node.params, max_mission_radius=2000.0)
        node.controller.params = node.params
        node.last_actual_target = PoseTarget(250.0, 0.0, 25.0, 0.0)
        node.last_actual_target_state = MissionState.FOLLOWING
        node.controller.state = MissionState.MISSION

        # Returning to the suspended route is a semantic task handoff, not a
        # corrupt ordinary-route waypoint jump.  Either side of a FOLLOWING
        # transition therefore uses the separately bounded follow limit.
        self.assertIsNone(
            node._target_rejection_reason(PoseTarget(100.0, 0.0, 25.0, 0.0))
        )
        node.last_actual_target_state = MissionState.MISSION
        self.assertIn(
            "exceeds 60.00 m",
            node._target_rejection_reason(PoseTarget(100.0, 0.0, 25.0, 0.0)),
        )

    def test_target_sanitizer_allows_return_corridor_to_hold_observed_pose(self):
        node = _ground_node(1)
        current = PoseTarget(1000.0, 250.0, 30.0, 0.0)
        node.controller.home = PoseTarget(0.0, 0.0, 0.0, 0.0)
        node.params = replace(node.params, max_mission_radius=2200.0)
        node.controller.params = node.params
        node.controller.state = MissionState.RETURN_TO_HOLD
        node.controller.fleet_return_index = 0
        node._current_pose.return_value = current
        node.last_actual_target = PoseTarget(1069.7, 250.0, 30.0, 0.0)
        node.last_actual_target_state = MissionState.MISSION

        self.assertIsNone(node._target_rejection_reason(current))
        # The exception cannot authorize an arbitrary first return target.
        self.assertIn(
            "exceeds 60.00 m",
            node._target_rejection_reason(
                PoseTarget(1000.0, 252.0, 30.0, 0.0)),
        )
        # It cannot authorize a later corridor point either.
        node.controller.fleet_return_index = 1
        self.assertIn(
            "exceeds 60.00 m",
            node._target_rejection_reason(current),
        )

    def test_operator_return_builds_a_fresh_corridor_from_all_entry_states(self):
        for state in (
            MissionState.TAKEOFF,
            MissionState.MISSION,
            MissionState.HOLDING,
        ):
            with self.subTest(state=state):
                node = _ground_node(1)
                _stage_and_commit(node)
                node.state_msg.armed = True
                node._landed.return_value = False
                node.controller.home = PoseTarget(0.0, 0.0, 0.0, 0.0)
                node.controller.state = state
                current = PoseTarget(1877.7, 260.0, 25.5, 0.0)
                node._current_pose.return_value = current
                node._update_clock_guard = Mock(return_value=True)
                node._health = Mock(return_value=(True, False, True, {}))
                node.last_ros_time = 10.0
                response = node._return_service(None)
                self.assertTrue(response.success, response.message)
                self.assertEqual(
                    node.controller.state, MissionState.RETURN_TO_HOLD
                )
                self.assertEqual(node.controller.fleet_return_path[0], current)
                self.assertTrue(node.fleet_return_phase)

    def test_return_uses_committed_hold_after_stage_release_home_drift(self):
        node = _ground_node(1)
        plan = _stage_and_commit(node)
        node.fleet_store.mark_released(plan.plan_id, plan.plan_hash, 0)
        committed_hold = node.fleet_store.committed.waypoints[-1]

        # STAGE observed (0, 0), while RELEASE captured this later home.  The
        # 2 mm real-campaign drift which exposed the bug is intentionally
        # exceeded so this test cannot pass via the core's 1 mm tolerance.
        node.controller.home = PoseTarget(0.25, -0.35, 0.1, 0.04)
        node.controller.state = MissionState.MISSION
        node.state_msg.armed = True
        node._landed.return_value = False
        current = PoseTarget(500.0, 100.0, 26.0, math.pi)
        node._current_pose.return_value = current
        request = DirectiveRequest(
            plan_id=plan.plan_id,
            plan_hash=plan.plan_hash,
            uav_index=1,
            directive=DirectiveRequest.RETURN,
            reason="regression: return after grounded home drift",
        )

        with patch.object(
            ADAPTER.rospy.Time,
            "now",
            return_value=ADAPTER.rospy.Time.from_sec(10.0),
        ):
            returned = node._fleet_directive_service(request)

        self.assertTrue(returned.accepted, returned.reason)
        self.assertEqual(node.controller.state, MissionState.RETURN_TO_HOLD)
        self.assertEqual(node.controller.fleet_return_path[0], current)
        self.assertEqual(
            node.controller.fleet_return_path[-1],
            PoseTarget(
                committed_hold.x,
                committed_hold.y,
                committed_hold.z,
                committed_hold.yaw,
            ),
        )
        self.assertTrue(
            all(
                math.dist(
                    (first.x, first.y, first.z),
                    (second.x, second.y, second.z),
                )
                <= 50.001
                for first, second in zip(
                    node.controller.fleet_return_path,
                    node.controller.fleet_return_path[1:],
                )
            )
        )

    def test_fleet_return_latches_a_pending_arm_transaction(self):
        node = _ground_node(1)
        plan = _stage_and_commit(node)
        node.controller.home = PoseTarget(0.0, 0.0, 0.0, 0.0)
        node.controller.state = MissionState.ARMING
        node.controller.note_arm_request_published(10.0)
        self.assertTrue(node.controller.arm_transaction_pending)
        request = DirectiveRequest(
            plan_id=plan.plan_id,
            plan_hash=plan.plan_hash,
            uav_index=1,
            directive=DirectiveRequest.RETURN,
            reason="fleet fault during ARM acknowledgement",
        )

        with patch.object(
            ADAPTER.rospy.Time,
            "now",
            return_value=ADAPTER.rospy.Time.from_sec(10.1),
        ):
            returned = node._fleet_directive_service(request)

        self.assertTrue(returned.accepted, returned.reason)
        self.assertEqual(node.controller.state, MissionState.FAILSAFE_LATCHED)
        self.assertTrue(node.controller.arm_transaction_pending)
        self.assertTrue(node.fleet_return_phase)

    def test_fleet_return_safely_accepts_an_unreleased_vehicle_without_a_plan(self):
        node = _ground_node(0)
        plan = build_p2_full_coverage_plan()
        request = DirectiveRequest(
            plan_id=plan.plan_id,
            plan_hash=plan.plan_hash,
            uav_index=0,
            directive=DirectiveRequest.RETURN,
            reason="fleet pre-stage hard fault",
        )
        with patch.object(
            ADAPTER.rospy.Time,
            "now",
            return_value=ADAPTER.rospy.Time.from_sec(5.0),
        ):
            returned = node._fleet_directive_service(request)
        self.assertTrue(returned.accepted, returned.reason)
        self.assertEqual(node.controller.state, MissionState.WAIT_READY)
        self.assertTrue(node.fleet_return_phase)

    def test_fleet_status_contains_world_position_and_return_wait_state(self):
        node = _ground_node(0)
        plan = _stage_and_commit(node)
        node.fleet_status_pub = Mock()
        node.watchdog_tripped = threading.Event()
        node.timing_fault = False
        node.world_from_local = RigidTransform(
            (10.0, 20.0, 3.0), (0.0, 0.0, 0.0, 1.0)
        )
        node._current_pose.return_value = PoseTarget(150.0, 5.0, 23.0, 0.0)
        node.controller.home = PoseTarget(0.0, 0.0, 0.0, 0.0)
        node.controller.state = MissionState.WAIT_LAND_CLEARANCE
        node.fleet_return_phase = True
        node.state_msg = State(connected=True, armed=True, mode="OFFBOARD")
        node._landed.return_value = False

        with patch.object(
            ADAPTER.rospy.Time,
            "now",
            return_value=ADAPTER.rospy.Time.from_sec(10.0),
        ):
            node._publish_fleet_status(
                10.0,
                True,
                {"critical_health": True},
            )
        message = node.fleet_status_pub.publish.call_args.args[0]
        self.assertEqual(message.plan_id, plan.plan_id)
        self.assertEqual(message.plan_hash, plan.plan_hash)
        self.assertEqual(message.mission_state, "WAIT_LAND_CLEARANCE")
        self.assertTrue(message.origin_clear)
        self.assertTrue(message.healthy)
        self.assertAlmostEqual(message.position_map.x, 160.0)
        self.assertAlmostEqual(message.position_map.y, 25.0)
        self.assertAlmostEqual(message.position_map.z, 26.0)

    def test_vertical_origin_clear_requires_airborne_launch_state_and_threshold(self):
        node = _ground_node(0)
        _stage_and_commit(node)
        node.fleet_status_pub = Mock()
        node.watchdog_tripped = threading.Event()
        node.timing_fault = False
        node.controller.home = PoseTarget(0.0, 0.0, 0.0, 0.0)
        node.state_msg = State(connected=True, armed=True, mode="OFFBOARD")
        node._landed.return_value = False

        def publish(pose, state):
            node._current_pose.return_value = pose
            node.controller.state = state
            with patch.object(
                ADAPTER.rospy.Time,
                "now",
                return_value=ADAPTER.rospy.Time.from_sec(10.0),
            ):
                node._publish_fleet_status(
                    10.0,
                    True,
                    {"critical_health": True},
                )
            return node.fleet_status_pub.publish.call_args.args[0]

        below = publish(PoseTarget(0.0, 0.0, 11.999, 0.0), MissionState.MISSION)
        self.assertFalse(below.origin_clear)

        takeoff_below = publish(
            PoseTarget(0.0, 0.0, 11.999, 0.0), MissionState.TAKEOFF
        )
        self.assertFalse(takeoff_below.origin_clear)

        takeoff_clear = publish(
            PoseTarget(0.0, 0.0, 12.0, 0.0), MissionState.TAKEOFF
        )
        self.assertTrue(takeoff_clear.origin_clear)

        clear = publish(PoseTarget(0.0, 0.0, 12.0, 0.0), MissionState.MISSION)
        self.assertTrue(clear.origin_clear)

        node._landed.return_value = True
        landed = publish(PoseTarget(0.0, 0.0, 20.0, 0.0), MissionState.MISSION)
        self.assertFalse(landed.origin_clear)


if __name__ == "__main__":
    unittest.main()
