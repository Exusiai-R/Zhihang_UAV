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


class FleetHungRpcRosTest(unittest.TestCase):
    def setUp(self):
        self.lock = threading.Lock()
        self.events = []
        self.clock_pub = rospy.Publisher("/clock", Clock, queue_size=1, latch=True)
        frozen = Clock()
        frozen.clock = rospy.Time.from_sec(456.0)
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
            stage_handler = self._hung_stage if index == 0 else self._stage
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
                        lambda request, uav=index: CommitPlanResponse(
                            accepted=True,
                            reason="unexpected commit",
                            committed_plan_hash=request.plan_hash,
                        ),
                    ),
                    rospy.Service(
                        "/team/uav{}/fleet/release".format(index),
                        Release,
                        lambda request, uav=index: ReleaseResponse(
                            accepted=True, reason="unexpected release"
                        ),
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
            self.events.append((kind, index))

    def _hung_stage(self, request, index):
        self._record("hung_stage_entered", index)
        time.sleep(2.0)
        self._record("hung_stage_returned", index)
        return StagePlanResponse(
            accepted=True,
            reason="late response must be ignored",
            staged_plan_hash=request.plan_hash,
        )

    def _stage(self, request, index):
        self._record("unexpected_stage", index)
        return StagePlanResponse(
            accepted=True,
            reason="unexpected stage",
            staged_plan_hash=request.plan_hash,
        )

    def _directive(self, request, index):
        self.assertEqual(request.uav_index, index)
        self.assertEqual(request.directive, DirectiveRequest.CANCEL_GROUNDED)
        self._record("cancel", index)
        return DirectiveResponse(accepted=True, reason="cancelled")

    @staticmethod
    def _status(index):
        message = FleetUavStatus()
        message.uav_index = index
        message.mission_state = "READY"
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

    def test_registered_but_hung_service_is_wall_bounded_and_cancels_all(self):
        rospy.wait_for_service("/team/fleet/start", timeout=8.0)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            self._publish_all()
            progress = rospy.wait_for_message(
                "/team/fleet/progress", FleetProgress, timeout=1.0
            )
            if len(progress.vehicles) == 3:
                break
            time.sleep(0.05)
        self.assertEqual(len(progress.vehicles), 3)

        started = time.monotonic()
        response = rospy.ServiceProxy("/team/fleet/start", Trigger)()
        elapsed = time.monotonic() - started
        self.assertFalse(response.success)
        self.assertLess(elapsed, 1.5, response.message)
        self.assertIn("outcome is unknown", response.message)
        self.assertIn("0.300s wall-time bound", response.message)

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with self.lock:
                if all(("cancel", index) in self.events for index in range(3)):
                    break
            time.sleep(0.02)
        with self.lock:
            events = list(self.events)
        self.assertIn(("hung_stage_entered", 0), events)
        self.assertNotIn(("unexpected_stage", 1), events)
        self.assertNotIn(("unexpected_stage", 2), events)
        self.assertEqual(
            sorted(event for event in events if event[0] == "cancel"),
            [("cancel", 0), ("cancel", 1), ("cancel", 2)],
        )


if __name__ == "__main__":
    rospy.init_node("fleet_control_hung_rpc_test")
    rostest.rosrun(
        "zhihang_fleet_manager",
        "fleet_control_hung_rpc",
        FleetHungRpcRosTest,
    )
