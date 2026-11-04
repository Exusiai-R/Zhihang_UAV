#!/usr/bin/env python3
import threading
import time
import unittest

import rospy
import rostest
from std_msgs.msg import Bool
from zhihang_perception_msgs.msg import (
    TargetTrackArray,
    WorldObservation,
    WorldObservationArray,
)


class ThreeSourceFusionRosTest(unittest.TestCase):
    def setUp(self):
        self.lock = threading.Lock()
        self.static_messages = []
        self.dynamic_messages = []
        self.global_ready = False
        self.source_ready = {"uav0": False, "uav1": False, "uav2": False}
        self.publishers = {
            source_id: rospy.Publisher(
                "/test/localization/{}/batches".format(source_id),
                WorldObservationArray,
                queue_size=2,
            )
            for source_id in self.source_ready
        }
        rospy.Subscriber(
            "/test/fusion/three/static",
            TargetTrackArray,
            self._static_cb,
            queue_size=10,
        )
        rospy.Subscriber(
            "/test/fusion/three/dynamic",
            TargetTrackArray,
            self._dynamic_cb,
            queue_size=10,
        )
        rospy.Subscriber(
            "/test/fusion/three/ready", Bool, self._global_ready_cb, queue_size=10)
        self.ready_subscribers = [
            rospy.Subscriber(
                "/test/fusion/{}/ready".format(source_id),
                Bool,
                self._source_ready_cb,
                callback_args=source_id,
                queue_size=10,
            )
            for source_id in self.source_ready
        ]

    def _static_cb(self, msg):
        with self.lock:
            self.static_messages.append(msg)

    def _dynamic_cb(self, msg):
        with self.lock:
            self.dynamic_messages.append(msg)

    def _global_ready_cb(self, msg):
        with self.lock:
            self.global_ready = bool(msg.data)

    def _source_ready_cb(self, msg, source_id):
        with self.lock:
            self.source_ready[source_id] = bool(msg.data)

    @staticmethod
    def _wait_until(predicate, timeout_sec, description):
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline and not rospy.is_shutdown():
            if predicate():
                return
            time.sleep(0.05)
        raise AssertionError("timed out waiting for {}".format(description))

    def _publish(self, source_id, second, x_offset):
        stamp = rospy.Time.from_sec(float(second))
        observation = WorldObservation()
        observation.header.stamp = stamp
        observation.header.frame_id = "map"
        observation.uav_id = source_id
        observation.class_id = 0
        observation.class_name = "prius_hybrid"
        observation.confidence = 0.8
        observation.position_enu.x = 10.0 + x_offset
        observation.position_enu.y = 20.0
        observation.covariance_xy = [0.25, 0.0, 0.0, 0.25]
        batch = WorldObservationArray()
        batch.header.stamp = stamp
        batch.header.frame_id = "map"
        batch.uav_id = source_id
        batch.input_detection_count = 1
        batch.sync_valid = True
        batch.pose_match_gap_ms = 10.0
        batch.observations = [observation]
        self.publishers[source_id].publish(batch)

    def _publish_dynamic_epoch(self, second, with_observation):
        stamp = rospy.Time.from_sec(float(second))
        for source_id, publisher in self.publishers.items():
            batch = WorldObservationArray()
            batch.header.stamp = stamp
            batch.header.frame_id = "map"
            batch.uav_id = source_id
            batch.sync_valid = True
            batch.pose_match_gap_ms = 10.0
            if source_id == "uav0" and with_observation:
                observation = WorldObservation()
                observation.header.stamp = stamp
                observation.header.frame_id = "map"
                observation.uav_id = source_id
                observation.class_id = 7
                observation.class_name = "person_red"
                observation.confidence = 0.9
                observation.position_enu.x = float(second)
                observation.position_enu.y = 5.0
                observation.covariance_xy = [0.25, 0.0, 0.0, 0.25]
                batch.input_detection_count = 1
                batch.observations = [observation]
            publisher.publish(batch)
        time.sleep(0.15)

    def test_equal_stamp_cross_uav_evidence_is_one_track_and_three_epochs(self):
        self._wait_until(
            lambda: all(pub.get_num_connections() > 0 for pub in self.publishers.values()),
            10.0,
            "three fusion input subscribers",
        )
        for second in (1, 2, 3):
            # Intentionally not UAV index order.
            self._publish("uav2", second, -0.1)
            self._publish("uav0", second, 0.0)
            self._publish("uav1", second, 0.1)
            time.sleep(0.15)
        self._wait_until(
            lambda: self.static_messages and len(self.static_messages[-1].tracks) == 1,
            5.0,
            "one confirmed cross-UAV static track",
        )
        self._wait_until(
            lambda: self.global_ready and all(self.source_ready.values()),
            5.0,
            "global and per-source ready",
        )
        with self.lock:
            track = self.static_messages[-1].tracks[0]
        self.assertEqual(track.hit_count, 3)
        self.assertEqual(track.state, track.STATE_CONFIRMED)
        self.assertAlmostEqual(track.position_enu.x, 10.0, places=2)

        # Confirm one internal track, let it expire, then confirm a newly
        # allocated internal track. Competition output must retain one stable
        # class identity across the reacquisition.
        for second in (4, 5, 6):
            self._publish_dynamic_epoch(second, True)
        self._wait_until(
            lambda: any(message.tracks for message in self.dynamic_messages),
            5.0,
            "first confirmed dynamic output",
        )
        for second in (7, 8, 9, 10):
            self._publish_dynamic_epoch(second, False)
        for second in (11, 12, 13):
            self._publish_dynamic_epoch(second, True)
        self._wait_until(
            lambda: sum(bool(message.tracks) for message in self.dynamic_messages) >= 2,
            5.0,
            "reacquired dynamic output",
        )
        with self.lock:
            published_ids = {
                track.track_id
                for message in self.dynamic_messages
                for track in message.tracks
            }
        self.assertEqual(published_ids, {8})


if __name__ == "__main__":
    rospy.init_node("fusion_three_ros_contract_test")
    rostest.rosrun(
        "zhihang_target_fusion",
        "fusion_three_ros_contract",
        ThreeSourceFusionRosTest,
    )
