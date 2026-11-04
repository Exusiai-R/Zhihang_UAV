#!/usr/bin/env python3

import threading
import time
import unittest

import rospy
import rostest
from rosgraph_msgs.msg import Clock
from std_srvs.srv import Trigger
from zhihang_fleet_msgs.msg import FleetProgress, FleetUavStatus
from zhihang_fleet_msgs.srv import (
    CommitPlan,
    CommitPlanResponse,
    Directive,
    DirectiveRequest,
    DirectiveResponse,
    Release,
    ReleaseResponse,
    StagePlan,
    StagePlanResponse,
)


class FleetControlTransactionRosTest(unittest.TestCase):
    def setUp(self):
        self.lock = threading.RLock()
        self.events = []
        self.return_entry_times = {}
        self.rows = {}
        self.clock_pub = rospy.Publisher("/clock", Clock, queue_size=1, latch=True)
        frozen_clock = Clock()
        frozen_clock.clock = rospy.Time.from_sec(123.0)
        self.clock_pub.publish(frozen_clock)
        self.publishers = [
            rospy.Publisher(
                "/team/uav{}/fleet/status".format(index),
                FleetUavStatus,
                queue_size=1,
                latch=True,
            )
            for index in range(3)
        ]
        self.services = []
        for index in range(3):
            self.services.extend(
                (
                    rospy.Service(
                        "/team/uav{}/fleet/stage_plan".format(index),
                        StagePlan,
                        lambda request, uav=index: self._stage(request, uav),
                    ),
                    rospy.Service(
                        "/team/uav{}/fleet/commit_plan".format(index),
                        CommitPlan,
                        lambda request, uav=index: self._commit(request, uav),
                    ),
                    rospy.Service(
                        "/team/uav{}/fleet/release".format(index),
                        Release,
                        lambda request, uav=index: self._release(request, uav),
                    ),
                    rospy.Service(
                        "/team/uav{}/fleet/directive".format(index),
                        Directive,
                        lambda request, uav=index: self._directive(request, uav),
                    ),
                )
            )
            self.rows[index] = self._status(index)

    @staticmethod
    def _status(index):
        message = FleetUavStatus()
        message.header.frame_id = "map"
        message.uav_index = index
        message.mission_state = "READY"
        message.connected = True
        message.healthy = True
        message.armed = False
        message.landed = True
        message.origin_clear = False
        message.transform_ready = True
        message.perception_ready = True
        message.preflight_ready = True
        message.preflight_stable_sec = 4.0
        message.position_map.x = float(index * 100)
        message.position_map.z = 26.0
        return message

    def _record(self, kind, index):
        with self.lock:
            self.events.append((kind, index))

    def _stage(self, request, index):
        self.assertEqual(request.uav_index, index)
        self.assertEqual(len(request.segments), 11)
        self.assertTrue(all(item.header.frame_id == "map" for item in request.segments))
        self.assertTrue(all(item.plan_hash == request.plan_hash for item in request.segments))
        self._record("stage", index)
        return StagePlanResponse(
            accepted=True,
            reason="staged",
            staged_plan_hash=request.plan_hash,
        )

    def _commit(self, request, index):
        self.assertEqual(request.uav_index, index)
        with self.lock:
            self.assertEqual(self.events[:3], [("stage", 0), ("stage", 1), ("stage", 2)])
        self._record("commit", index)
        return CommitPlanResponse(
            accepted=True,
            reason="committed",
            committed_plan_hash=request.plan_hash,
        )

    def _release(self, request, index):
        self.assertEqual(request.uav_index, index)
        self._record("release", index)
        # The real adapter's release handler includes its prearm manifest and
        # transaction setup.  Exceed the common two-second RPC budget here to
        # prove RELEASE alone receives the dedicated longer wall-clock bound.
        if index == 1:
            time.sleep(2.20)
        return ReleaseResponse(accepted=True, reason="released")

    def _directive(self, request, index):
        self.assertEqual(request.uav_index, index)
        name = {
            DirectiveRequest.HOLD: "hold",
            DirectiveRequest.RESUME: "resume",
            DirectiveRequest.RETURN: "return",
            DirectiveRequest.CANCEL_GROUNDED: "cancel",
            DirectiveRequest.LAND_CLEARANCE: "land",
        }[request.directive]
        if name == "return":
            with self.lock:
                self.return_entry_times.setdefault(index, time.monotonic())
        self._record(name, index)
        # A deliberately slow first adapter proves that coordinated RETURN is
        # fanned out instead of serially delaying uav1/uav2 behind uav0.
        if name == "return" and index == 0:
            time.sleep(0.40)
        return DirectiveResponse(accepted=True, reason="accepted")

    def _publish_all(self):
        for index, publisher in enumerate(self.publishers):
            row = self.rows[index]
            row.header.stamp = rospy.Time.now()
            publisher.publish(row)

    def _wait(self, predicate, timeout=6.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not rospy.is_shutdown():
            self._publish_all()
            with self.lock:
                if predicate(list(self.events)):
                    return
            time.sleep(0.05)
        with self.lock:
            self.fail("fleet transaction predicate timed out; events={!r}".format(self.events))

    def test_two_phase_order_and_fault_return(self):
        rospy.wait_for_service("/team/fleet/start", timeout=8.0)
        deadline = time.monotonic() + 5.0
        progress = None
        while time.monotonic() < deadline:
            self._publish_all()
            progress = rospy.wait_for_message(
                "/team/fleet/progress", FleetProgress, timeout=1.0
            )
            if progress.authorized and len(progress.vehicles) == 3:
                break
        self.assertIsNotNone(progress)
        self.assertTrue(progress.authorized)
        self.assertEqual(len(progress.vehicles), 3)
        self.assertEqual(
            {
                int(row.uav_index): float(row.position_map.x)
                for row in progress.vehicles
            },
            {0: 0.0, 1: 100.0, 2: 200.0},
        )

        start_called_at = time.monotonic()
        response = rospy.ServiceProxy("/team/fleet/start", Trigger)()
        start_elapsed = time.monotonic() - start_called_at
        self.assertTrue(response.success, response.message)
        self.assertGreaterEqual(start_elapsed, 2.10)
        self.assertLess(start_elapsed, 4.0)
        with self.lock:
            self.assertEqual(
                self.events,
                [
                    ("stage", 0),
                    ("stage", 1),
                    ("stage", 2),
                    ("commit", 0),
                    ("commit", 1),
                    ("commit", 2),
                    ("release", 1),
                ],
            )

        self.rows[1].mission_state = "TRANSIT"
        self.rows[1].armed = True
        self.rows[1].landed = False
        self.rows[1].origin_clear = True
        self.rows[0].mission_state = "PREARM_HOLD"
        self.rows[0].perception_ready = False
        hold_deadline = time.monotonic() + 3.0
        hold_seen = False
        while time.monotonic() < hold_deadline and not rospy.is_shutdown():
            self._publish_all()
            progress = rospy.wait_for_message(
                "/team/fleet/progress", FleetProgress, timeout=1.0
            )
            if progress.phase == "PREARM_HOLD":
                hold_seen = True
                break
        self.assertTrue(hold_seen, "grounded perception dropout was not audited as a hold")
        with self.lock:
            self.assertNotIn(("release", 0), self.events)
            self.assertFalse(progress.failure_latched)

        self.rows[0].mission_state = "WAIT_READY"
        self.rows[0].perception_ready = True
        self._wait(lambda events: ("release", 0) in events)

        self.rows[0].mission_state = "TRANSIT"
        self.rows[0].armed = True
        self.rows[0].landed = False
        self.rows[0].origin_clear = True
        self._wait(lambda events: ("release", 2) in events)

        self.rows[2].mission_state = "TRANSIT"
        self.rows[2].armed = True
        self.rows[2].landed = False
        self.rows[2].origin_clear = True
        self.rows[2].healthy = False
        self.rows[2].failure_reason = "synthetic perception loss"
        self._wait(
            lambda events: all(("return", index) in events for index in range(3))
        )
        for row in self.rows.values():
            row.mission_state = "RETURNING"
        self._publish_all()
        time.sleep(0.6)

        with self.lock:
            self.assertEqual(
                [event for event in self.events if event[0] == "release"],
                [("release", 1), ("release", 0), ("release", 2)],
            )
            return_events = [
                event for event in self.events if event[0] == "return"
            ]
            self.assertEqual(len(return_events), 3)
            self.assertEqual(
                sorted(return_events),
                [("return", 0), ("return", 1), ("return", 2)],
            )
            self.assertEqual(set(self.return_entry_times), {0, 1, 2})
            self.assertLess(
                max(self.return_entry_times.values())
                - min(self.return_entry_times.values()),
                0.20,
                "coordinated RETURN service entry was serialized",
            )
            self.assertEqual(len([event for event in self.events if event[0] == "stage"]), 3)


if __name__ == "__main__":
    rospy.init_node("fleet_control_transaction_test")
    rostest.rosrun(
        "zhihang_fleet_manager",
        "fleet_control_transaction",
        FleetControlTransactionRosTest,
    )
