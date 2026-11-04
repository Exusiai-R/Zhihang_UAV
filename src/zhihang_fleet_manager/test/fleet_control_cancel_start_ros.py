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


class FleetCancelStartRosTest(unittest.TestCase):
    def setUp(self):
        self.lock = threading.Lock()
        self.events = []
        self.stage_entered = threading.Event()
        self.stage_returned = threading.Event()
        self.clock_pub = rospy.Publisher("/clock", Clock, queue_size=1, latch=True)
        frozen = Clock()
        frozen.clock = rospy.Time.from_sec(654.0)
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
            stage_handler = self._blocking_stage if index == 0 else self._unexpected_stage
            self.services.extend(
                (
                    rospy.Service(
                        "/team/uav{}/fleet/stage_plan".format(index),
                        StagePlan,
                        lambda request, uav=index, handler=stage_handler: handler(
                            request, uav
                        ),
                    ),
                    rospy.Service(
                        "/team/uav{}/fleet/commit_plan".format(index),
                        CommitPlan,
                        lambda request, uav=index: self._unexpected_commit(request, uav),
                    ),
                    rospy.Service(
                        "/team/uav{}/fleet/release".format(index),
                        Release,
                        lambda request, uav=index: self._unexpected_release(request, uav),
                    ),
                    rospy.Service(
                        "/team/uav{}/fleet/directive".format(index),
                        Directive,
                        lambda request, uav=index: self._directive(request, uav),
                    ),
                )
            )

    def _record(self, kind, index):
        with self.lock:
            self.events.append((kind, index, time.monotonic()))

    def _blocking_stage(self, request, index):
        self._record("stage_enter", index)
        self.stage_entered.set()
        time.sleep(2.0)
        self._record("stage_return", index)
        self.stage_returned.set()
        return StagePlanResponse(True, "late stage response", request.plan_hash)

    def _unexpected_stage(self, request, index):
        self._record("unexpected_stage", index)
        return StagePlanResponse(True, "unexpected stage", request.plan_hash)

    def _unexpected_commit(self, request, index):
        self._record("unexpected_commit", index)
        return CommitPlanResponse(True, "unexpected commit", request.plan_hash)

    def _unexpected_release(self, _request, index):
        self._record("unexpected_release", index)
        return ReleaseResponse(True, "unexpected release")

    def _directive(self, request, index):
        self.assertEqual(request.uav_index, index)
        self.assertEqual(request.directive, DirectiveRequest.CANCEL_GROUNDED)
        self._record("cancel_enter", index)
        time.sleep(0.25)
        self._record("cancel_exit", index)
        return DirectiveResponse(True, "cancelled")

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

    def _publish_all(self):
        for index, publisher in enumerate(self.publishers):
            row = self._status(index)
            row.header.stamp = rospy.Time.now()
            publisher.publish(row)

    def test_return_interrupts_blocked_start_without_later_release(self):
        rospy.wait_for_service("/team/fleet/start", timeout=8.0)
        rospy.wait_for_service("/team/fleet/return_home", timeout=8.0)
        for index in range(3):
            for suffix in ("stage_plan", "commit_plan", "release", "directive"):
                rospy.wait_for_service(
                    "/team/uav{}/fleet/{}".format(index, suffix), timeout=8.0
                )

        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            self._publish_all()
            progress = rospy.wait_for_message(
                "/team/fleet/progress", FleetProgress, timeout=1.0
            )
            if len(progress.vehicles) == 3:
                break
            time.sleep(0.05)
        self.assertEqual(len(progress.vehicles), 3)

        start_result = {}
        start_done = threading.Event()

        def call_start():
            try:
                start_result["response"] = rospy.ServiceProxy(
                    "/team/fleet/start", Trigger
                )()
            except BaseException as exc:
                start_result["error"] = exc
            finally:
                start_done.set()

        threading.Thread(target=call_start, daemon=True).start()
        self.assertTrue(
            self.stage_entered.wait(3.0), "start never entered the blocking STAGE RPC"
        )

        return_started = time.monotonic()
        returned = rospy.ServiceProxy("/team/fleet/return_home", Trigger)()
        return_elapsed = time.monotonic() - return_started
        self.assertTrue(returned.success, returned.message)
        self.assertLess(return_elapsed, 1.5, returned.message)
        self.assertTrue(start_done.wait(1.0), "cancelled start callback did not return")
        self.assertNotIn("error", start_result)
        self.assertFalse(start_result["response"].success)
        self.assertIn("operator requested fleet return", start_result["response"].message)

        # The old RPC is allowed to finish in its original daemon, but that
        # late result must not restart the transaction or dispatch a RELEASE.
        self.assertTrue(self.stage_returned.wait(3.0))
        time.sleep(0.2)
        with self.lock:
            events = list(self.events)
        kinds = [kind for kind, _index, _stamp in events]
        self.assertNotIn("unexpected_stage", kinds)
        self.assertNotIn("unexpected_commit", kinds)
        self.assertNotIn("unexpected_release", kinds)
        cancel_entries = [event for event in events if event[0] == "cancel_enter"]
        self.assertEqual(sorted(event[1] for event in cancel_entries), [0, 1, 2])
        spread = max(event[2] for event in cancel_entries) - min(
            event[2] for event in cancel_entries
        )
        self.assertLess(spread, 0.20, "fail-closed directives were not concurrent")


if __name__ == "__main__":
    rospy.init_node("fleet_control_cancel_start_test")
    rostest.rosrun(
        "zhihang_fleet_manager",
        "fleet_control_cancel_start",
        FleetCancelStartRosTest,
    )
