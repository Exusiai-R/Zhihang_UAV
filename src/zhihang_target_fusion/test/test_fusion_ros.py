#!/usr/bin/env python3
import threading
import time
import unittest

import rospy
import rostest
from std_msgs.msg import Bool
from zhihang_perception_msgs.msg import (
    TargetTrack,
    TargetTrackArray,
    WorldObservation,
    WorldObservationArray,
)


class FusionRosContractTest(unittest.TestCase):
    def setUp(self):
        self.lock = threading.Lock()
        self.static_messages = []
        self.dynamic_messages = []
        self.ready_values = []
        self.batch_pub = rospy.Publisher(
            "/test/localization/batches", WorldObservationArray, queue_size=2)
        self.static_sub = rospy.Subscriber(
            "/test/fusion/static", TargetTrackArray, self._static_cb, queue_size=10)
        self.dynamic_sub = rospy.Subscriber(
            "/test/fusion/dynamic", TargetTrackArray, self._dynamic_cb, queue_size=10)
        self.ready_sub = rospy.Subscriber(
            "/test/fusion/ready", Bool, self._ready_cb, queue_size=10)

    def _static_cb(self, msg):
        with self.lock:
            self.static_messages.append(msg)

    def _dynamic_cb(self, msg):
        with self.lock:
            self.dynamic_messages.append(msg)

    def _ready_cb(self, msg):
        with self.lock:
            self.ready_values.append(bool(msg.data))

    @staticmethod
    def _wait_until(predicate, timeout_sec, description):
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline and not rospy.is_shutdown():
            if predicate():
                return
            time.sleep(0.05)
        raise AssertionError("timed out waiting for {}".format(description))

    @staticmethod
    def _observation(stamp, class_id, class_name, x, y):
        value = WorldObservation()
        value.header.stamp = stamp
        value.header.frame_id = "map"
        value.uav_id = "uav0"
        value.class_id = class_id
        value.class_name = class_name
        value.confidence = 0.8
        value.position_enu.x = x
        value.position_enu.y = y
        value.covariance_xy = [0.25, 0.0, 0.0, 0.25]
        return value

    def _publish(self, second, include_targets=True):
        stamp = rospy.Time.from_sec(float(second))
        batch = WorldObservationArray()
        batch.header.stamp = stamp
        batch.header.frame_id = "map"
        batch.uav_id = "uav0"
        batch.sync_valid = True
        batch.pose_match_gap_ms = 10.0
        if include_targets:
            batch.observations = [
                self._observation(stamp, 0, "prius_hybrid", 10.0, 20.0),
                self._observation(stamp, 7, "person_red", float(second), 0.0),
            ]
            batch.input_detection_count = 2
        self.batch_pub.publish(batch)

    def test_confirmation_arrays_and_dynamic_coasting_state(self):
        self._wait_until(
            lambda: self.batch_pub.get_num_connections() > 0,
            10.0,
            "fusion input subscriber",
        )
        for second in (1, 2, 3):
            self._publish(second)
            time.sleep(0.15)

        self._wait_until(
            lambda: self.static_messages and len(self.static_messages[-1].tracks) == 1,
            5.0,
            "confirmed static track",
        )
        self._wait_until(
            lambda: self.dynamic_messages and len(self.dynamic_messages[-1].tracks) == 1,
            5.0,
            "confirmed dynamic track",
        )
        with self.lock:
            static_track = self.static_messages[-1].tracks[0]
            dynamic_track = self.dynamic_messages[-1].tracks[0]
            static_header = self.static_messages[-1].header
        self.assertEqual(static_header.frame_id, "map")
        self.assertEqual(static_track.hit_count, 3)
        self.assertEqual(static_track.state, TargetTrack.STATE_CONFIRMED)
        self.assertEqual(dynamic_track.hit_count, 3)
        self.assertEqual(dynamic_track.state, TargetTrack.STATE_CONFIRMED)
        self.assertAlmostEqual(dynamic_track.first_position_enu.x, 1.0)
        self.assertAlmostEqual(dynamic_track.first_position_enu.y, 0.0)
        self.assertAlmostEqual(dynamic_track.last_observed_position_enu.x, 3.0)
        self.assertAlmostEqual(dynamic_track.last_observed_position_enu.y, 0.0)
        self.assertAlmostEqual(
            static_track.first_position_enu.x, static_track.position_enu.x
        )
        self.assertAlmostEqual(
            static_track.last_observed_position_enu.y, static_track.position_enu.y
        )
        self.assertGreater(dynamic_track.covariance_xy[0], 0.0)

        self._wait_until(
            lambda: any(self.ready_values),
            5.0,
            "fusion readiness after valid batches",
        )
        with self.lock:
            self.ready_values = []
        rejected = WorldObservationArray()
        rejected.header.stamp = rospy.Time.from_sec(3.5)
        rejected.header.frame_id = "map"
        rejected.uav_id = "uav0"
        rejected.sync_valid = False
        rejected.pose_match_gap_ms = -1.0
        self.batch_pub.publish(rejected)
        self._wait_until(
            lambda: bool(self.ready_values),
            2.0,
            "fusion readiness after one rejected batch",
        )
        time.sleep(0.6)
        with self.lock:
            self.assertTrue(all(self.ready_values), self.ready_values)

        # A source-contract violation remains an immediate fail-closed error;
        # only an isolated synchronization miss receives liveness tolerance.
        with self.lock:
            self.ready_values = []
        malformed = WorldObservationArray()
        malformed.header.stamp = rospy.Time.from_sec(3.6)
        malformed.header.frame_id = "map"
        malformed.uav_id = "wrong_source"
        malformed.sync_valid = True
        self.batch_pub.publish(malformed)
        self._wait_until(
            lambda: False in self.ready_values,
            2.0,
            "fusion fail-closed readiness after a source-contract violation",
        )

        self._publish(4, include_targets=False)
        self._wait_until(
            lambda: self.dynamic_messages
            and self.dynamic_messages[-1].tracks
            and self.dynamic_messages[-1].tracks[0].miss_count == 1,
            5.0,
            "coasting dynamic track",
        )
        with self.lock:
            coasting = self.dynamic_messages[-1].tracks[0]
        self.assertEqual(coasting.state, TargetTrack.STATE_COASTING)


if __name__ == "__main__":
    rospy.init_node("fusion_ros_contract_test")
    rostest.rosrun(
        "zhihang_target_fusion", "fusion_ros_contract", FusionRosContractTest)
