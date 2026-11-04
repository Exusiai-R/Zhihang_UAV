#!/usr/bin/env python3

import json
import threading
import time
import unittest

import rospy
import rostest
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Bool, String
from zhihang_perception_msgs.msg import PipelineHealth


class PipelineHealthRosTest(unittest.TestCase):
    def setUp(self):
        self.lock = threading.Lock()
        self.last_health = None
        self.last_ready = None
        self.clock_pub = rospy.Publisher("/clock", Clock, queue_size=1, latch=True)
        self.clock_pub.publish(Clock(clock=rospy.Time.from_sec(10.0)))
        self.runtime_pub = rospy.Publisher(
            "/pipeline_test/runtime_ready", Bool, queue_size=1, latch=True
        )
        self.localizer_pub = rospy.Publisher(
            "/pipeline_test/localizer_ready", Bool, queue_size=1, latch=True
        )
        self.fusion_pub = rospy.Publisher(
            "/pipeline_test/fusion_ready", Bool, queue_size=1, latch=True
        )
        self.mission_pub = rospy.Publisher(
            "/pipeline_test/mission_state", String, queue_size=1, latch=True
        )
        self.health_sub = rospy.Subscriber(
            "/pipeline_test/health", PipelineHealth, self._health_cb, queue_size=1
        )
        self.ready_sub = rospy.Subscriber(
            "/pipeline_test/ready", Bool, self._ready_cb, queue_size=1
        )

    def _health_cb(self, message):
        with self.lock:
            self.last_health = message

    def _ready_cb(self, message):
        with self.lock:
            self.last_ready = message.data

    def _publish_dependencies(self, runtime=True):
        self.runtime_pub.publish(Bool(data=runtime))
        self.localizer_pub.publish(Bool(data=True))
        self.fusion_pub.publish(Bool(data=True))

    def _wait_for(self, predicate, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not rospy.is_shutdown():
            with self.lock:
                health = self.last_health
                ready = self.last_ready
            if predicate(health, ready):
                return health
            time.sleep(0.02)
        self.fail("timed out waiting for pipeline-health state")

    def test_ready_degraded_lost_sequence(self):
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if all(
                publisher.get_num_connections() > 0
                for publisher in (
                    self.runtime_pub,
                    self.localizer_pub,
                    self.fusion_pub,
                    self.mission_pub,
                )
            ):
                break
            time.sleep(0.02)

        for _ in range(5):
            self._publish_dependencies(runtime=True)
            self.mission_pub.publish(String(data="WAIT_READY"))
            time.sleep(0.08)
        ready_health = self._wait_for(
            lambda health, ready: health is not None
            and ready is True
            and health.state == PipelineHealth.STATE_READY
        )
        self.assertTrue(ready_health.runtime_ready)
        self.assertTrue(ready_health.localization_ready)
        self.assertTrue(ready_health.fusion_ready)

        self._publish_dependencies(runtime=False)
        self.mission_pub.publish(String(data='{"state":"MISSION"}'))
        degraded = self._wait_for(
            lambda health, ready: health is not None
            and ready is True
            and health.state == PipelineHealth.STATE_DEGRADED
        )
        reason = json.loads(degraded.reason)
        self.assertEqual(reason["dependencies"]["runtime"], "not_ready")
        self.assertTrue(reason["in_flight"])

        time.sleep(0.45)
        self.mission_pub.publish(String(data="MISSION"))
        lost = self._wait_for(
            lambda health, ready: health is not None
            and ready is False
            and health.state == PipelineHealth.STATE_LOST
        )
        self.assertFalse(lost.runtime_ready)


if __name__ == "__main__":
    rospy.init_node("pipeline_health_ros_test")
    rostest.rosrun(
        "zhihang_single_uav", "pipeline_health_ros", PipelineHealthRosTest
    )
