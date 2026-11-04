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


class FleetReleaseCancelRosTest(unittest.TestCase):
    def setUp(self):
        self.lock = threading.RLock()
        self.events = []
        self.release_entered = threading.Event()
        self.return_entered = threading.Event()
        self.release_exited = threading.Event()
        self.stop_publishing = threading.Event()
        self.first_return_at = None
        self.slow_release_exit_at = None
        self.simulated_controller_begin = False

        self.clock_pub = rospy.Publisher("/clock", Clock, queue_size=1, latch=True)
        frozen = Clock()
        frozen.clock = rospy.Time.from_sec(987.0)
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
        self.rows = {index: self._status(index) for index in range(3)}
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
        self.publisher_worker = threading.Thread(
            target=self._publish_loop,
            name="release_cancel_status_publisher",
            daemon=True,
        )
        self.publisher_worker.start()

    def tearDown(self):
        self.stop_publishing.set()
        self.publisher_worker.join(1.0)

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
        message.preflight_stable_sec = 2.0
        message.position_map.x = float(index * 100)
        message.position_map.z = 26.0
        return message

    def _record(self, kind, index):
        with self.lock:
            self.events.append((kind, index, time.monotonic()))

    def _stage(self, request, index):
        self._record("stage", index)
        return StagePlanResponse(
            accepted=True,
            reason="staged",
            staged_plan_hash=request.plan_hash,
        )

    def _commit(self, request, index):
        self._record("commit", index)
        return CommitPlanResponse(
            accepted=True,
            reason="committed",
            committed_plan_hash=request.plan_hash,
        )

    def _release(self, _request, index):
        self._record("release_enter", index)
        if index == 0:
            self.release_entered.set()
            if not self.return_entered.wait(5.0):
                # This represents the unsafe controller.begin side effect that
                # the reservation epoch must make unreachable after RETURN.
                self.simulated_controller_begin = True
                response = ReleaseResponse(True, "unsafe late begin")
            else:
                response = ReleaseResponse(False, "reservation cancelled by RETURN")
            with self.lock:
                self.slow_release_exit_at = time.monotonic()
            self._record("release_exit", index)
            self.release_exited.set()
            return response
        return ReleaseResponse(True, "released")

    def _directive(self, request, index):
        self._record("directive", index)
        if request.directive == DirectiveRequest.RETURN:
            if index == 0:
                with self.lock:
                    if self.first_return_at is None:
                        self.first_return_at = time.monotonic()
                # Emulate the same adapter's cancellation epoch winning
                # before its reserved RELEASE transaction can call
                # controller.begin(). A RETURN accepted by another UAV must
                # not be allowed to unblock this handler.
                self.return_entered.set()
            row = self.rows[index]
            if row.armed and not row.landed:
                row.mission_state = "RETURNING"
            else:
                row.mission_state = "ABORTED"
        return DirectiveResponse(True, "accepted")

    def _publish_loop(self):
        while not self.stop_publishing.is_set() and not rospy.is_shutdown():
            for index, publisher in enumerate(self.publishers):
                row = self.rows[index]
                row.header.stamp = rospy.Time.now()
                publisher.publish(row)
            self.stop_publishing.wait(0.03)

    def _wait_ready(self):
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not rospy.is_shutdown():
            progress = rospy.wait_for_message(
                "/team/fleet/progress", FleetProgress, timeout=1.0
            )
            if progress.authorized and len(progress.vehicles) == 3:
                return progress
        self.fail("fleet manager did not observe all three adapters")

    def test_operator_return_preempts_normal_tick_release(self):
        rospy.wait_for_service("/team/fleet/start", timeout=8.0)
        self._wait_ready()
        started = rospy.ServiceProxy("/team/fleet/start", Trigger)()
        self.assertTrue(started.success, started.message)

        # The first audited release is uav1. Mark it airborne/origin-clear so
        # a normal wall tick starts the deliberately blocked uav0 RELEASE.
        self.rows[1].mission_state = "TRANSIT"
        self.rows[1].armed = True
        self.rows[1].landed = False
        self.rows[1].origin_clear = True
        self.assertTrue(
            self.release_entered.wait(3.0),
            "normal tick never entered the slow uav0 RELEASE",
        )

        return_called_at = time.monotonic()
        returned = rospy.ServiceProxy("/team/fleet/return_home", Trigger)()
        return_elapsed = time.monotonic() - return_called_at
        self.assertTrue(returned.success, returned.message)
        self.assertTrue(self.return_entered.wait(0.5))
        self.assertTrue(self.release_exited.wait(1.0))

        with self.lock:
            release_indices = [
                index for kind, index, _ in self.events if kind == "release_enter"
            ]
            return_indices = {
                index
                for kind, index, _ in self.events
                if kind == "directive"
            }
            first_return_at = self.first_return_at
            slow_release_exit_at = self.slow_release_exit_at
        self.assertEqual(release_indices, [1, 0])
        self.assertNotIn(2, release_indices)
        self.assertEqual(return_indices, {0, 1, 2})
        self.assertFalse(self.simulated_controller_begin)
        self.assertIsNotNone(first_return_at)
        self.assertIsNotNone(slow_release_exit_at)
        self.assertLess(first_return_at, slow_release_exit_at)
        self.assertLess(first_return_at - return_called_at, 0.75)
        self.assertLess(return_elapsed, 1.25)

        progress = rospy.wait_for_message(
            "/team/fleet/progress", FleetProgress, timeout=2.0
        )
        self.assertEqual(progress.phase, "RETURNING")
        self.assertTrue(progress.failure_latched)


if __name__ == "__main__":
    rospy.init_node("fleet_control_release_cancel_test")
    rostest.rosrun(
        "zhihang_fleet_manager",
        "fleet_control_release_cancel",
        FleetReleaseCancelRosTest,
    )
