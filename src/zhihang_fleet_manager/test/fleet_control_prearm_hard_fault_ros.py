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


class FleetPrearmHardFaultRosTest(unittest.TestCase):
    def setUp(self):
        self.lock = threading.Lock()
        self.events = []
        self.rows = {index: self._status(index) for index in range(3)}
        self.clock_pub = rospy.Publisher("/clock", Clock, queue_size=1, latch=True)
        frozen = Clock()
        frozen.clock = rospy.Time.from_sec(789.0)
        self.clock_pub.publish(frozen)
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

    @staticmethod
    def _status(index):
        message = FleetUavStatus()
        message.uav_index = index
        message.mission_state = "WAIT_READY"
        message.connected = True
        message.healthy = True
        message.armed = False
        message.landed = True
        message.transform_ready = True
        message.perception_ready = True
        message.preflight_ready = True
        message.preflight_stable_sec = 4.0
        return message

    def _record(self, kind, index):
        with self.lock:
            self.events.append((kind, index))

    def _stage(self, request, index):
        self._record("stage", index)
        return StagePlanResponse(True, "staged", request.plan_hash)

    def _commit(self, request, index):
        self._record("commit", index)
        return CommitPlanResponse(True, "committed", request.plan_hash)

    def _release(self, request, index):
        self._record("release", index)
        return ReleaseResponse(True, "released")

    def _directive(self, request, index):
        self.assertEqual(request.directive, DirectiveRequest.RETURN)
        self._record("return", index)
        return DirectiveResponse(True, "return accepted")

    def _publish_all(self):
        for index, publisher in enumerate(self.publishers):
            self.rows[index].header.stamp = rospy.Time.now()
            publisher.publish(self.rows[index])

    def test_hard_fault_during_sync_hold_returns_without_stage_misdispatch(self):
        rospy.wait_for_service("/team/fleet/start", timeout=8.0)
        for index in range(3):
            for suffix in ("stage_plan", "commit_plan", "release", "directive"):
                rospy.wait_for_service(
                    "/team/uav{}/fleet/{}".format(index, suffix), timeout=8.0
                )
        self.rows[0].mission_state = "PREARM_HOLD"
        self.rows[0].perception_ready = False
        for _ in range(5):
            self._publish_all()
            time.sleep(0.05)

        result = {}
        completed = threading.Event()

        def call_start():
            try:
                result["response"] = rospy.ServiceProxy("/team/fleet/start", Trigger)()
            except BaseException as exc:
                result["error"] = exc
            finally:
                completed.set()

        caller = threading.Thread(target=call_start, daemon=True)
        caller.start()
        hold_seen = False
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not hold_seen:
            self._publish_all()
            progress = rospy.wait_for_message(
                "/team/fleet/progress", FleetProgress, timeout=1.0
            )
            hold_seen = progress.phase == "PREARM_HOLD"
        self.assertTrue(hold_seen)

        self.rows[0].healthy = False
        self.rows[0].failure_reason = "synthetic hard watchdog fault"
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not completed.is_set():
            self._publish_all()
            time.sleep(0.05)
        self.assertTrue(completed.is_set(), "fleet start did not leave the prearm hold")
        self.assertNotIn("error", result)
        self.assertFalse(result["response"].success)

        for row in self.rows.values():
            row.mission_state = "ABORTED"
            row.healthy = True
            row.perception_ready = True
        self._publish_all()
        time.sleep(0.2)

        with self.lock:
            events = list(self.events)
        self.assertEqual(
            sorted(event for event in events if event[0] == "return"),
            [("return", 0), ("return", 1), ("return", 2)],
        )
        self.assertFalse(any(kind in ("stage", "commit", "release") for kind, _ in events))


if __name__ == "__main__":
    rospy.init_node("fleet_control_prearm_hard_fault_test")
    rostest.rosrun(
        "zhihang_fleet_manager",
        "fleet_control_prearm_hard_fault",
        FleetPrearmHardFaultRosTest,
    )
