#!/usr/bin/env python3
import threading
import time
import unittest

import rospy
import rostest
from custom_msgs.msg import CategoryInfo
from std_srvs.srv import Trigger
from zhihang_fleet_msgs.msg import FleetProgress
from zhihang_perception_msgs.msg import TargetTrack, TargetTrackArray


class ScoreShadowRosTest(unittest.TestCase):
    def setUp(self):
        self.static_messages = []
        self.dynamic_messages = []
        self.event = threading.Event()
        self.static_sub = rospy.Subscriber(
            "/team/score/static_final", CategoryInfo, self._static_callback,
            queue_size=2,
        )
        self.dynamic_sub = rospy.Subscriber(
            "/team/score/dynamic_final", CategoryInfo, self._dynamic_callback,
            queue_size=2,
        )
        self.static_pub = rospy.Publisher(
            "/team/fusion/static_targets", TargetTrackArray, queue_size=1,
        )
        self.dynamic_pub = rospy.Publisher(
            "/team/fusion/dynamic_tracks", TargetTrackArray, queue_size=1,
        )
        self.progress_pub = rospy.Publisher(
            "/team/fleet/progress", FleetProgress, queue_size=1,
        )

    def _static_callback(self, message):
        self.static_messages.append(message)
        if self.dynamic_messages:
            self.event.set()

    def _dynamic_callback(self, message):
        self.dynamic_messages.append(message)
        if self.static_messages:
            self.event.set()

    @staticmethod
    def _track(track_id, class_id, name):
        track = TargetTrack()
        track.track_id = track_id
        track.class_id = class_id
        track.class_name = name
        track.state = TargetTrack.STATE_CONFIRMED
        track.first_seen_ns = 100_000_000
        track.last_seen_ns = 900_000_000
        track.position_enu.x = 100.0 + track_id
        track.position_enu.y = 200.0
        track.first_position_enu.x = 1.0
        track.first_position_enu.y = 2.0
        track.last_observed_position_enu.x = 2.0
        track.last_observed_position_enu.y = 2.0
        track.hit_count = 3
        track.confidence = 0.8
        return track

    def test_successful_complete_publishes_shadow_exactly_once(self):
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if (
                self.static_pub.get_num_connections()
                and self.dynamic_pub.get_num_connections()
                and self.progress_pub.get_num_connections()
            ):
                break
            time.sleep(0.05)
        self.assertGreater(self.progress_pub.get_num_connections(), 0)

        topics = dict(rospy.get_published_topics())
        self.assertNotIn("/zhihang2026/static_targets/pose", topics)
        self.assertNotIn("/zhihang2026/dynamic_targets/pose", topics)

        progress = FleetProgress()
        progress.header.stamp = rospy.Time.from_sec(1.0)
        progress.phase = "ACTIVE"
        progress.failure_latched = False

        # Empty arrays before any useful observation must stay closed and
        # quiet.
        self.static_pub.publish(TargetTrackArray())
        self.dynamic_pub.publish(TargetTrackArray())
        time.sleep(0.2)
        for _ in range(3):
            self.progress_pub.publish(progress)
        time.sleep(0.3)
        self.assertEqual([], self.static_messages)
        self.assertEqual([], self.dynamic_messages)

        static = TargetTrackArray()
        static.header.stamp = rospy.Time.from_sec(0.8)
        static.tracks = []
        for class_id in range(6):
            candidate = self._track(
                class_id + 1, class_id, "static_{}".format(class_id))
            candidate.hit_count = 8
            static.tracks.append(candidate)
        dynamic = TargetTrackArray()
        # A mismatched half-update must not combine with the new static list.
        dynamic.header.stamp = rospy.Time.from_sec(0.7)
        dynamic.tracks = [
            self._track(7, 6, "suv_camo"),
        ]
        self.static_pub.publish(static)
        self.dynamic_pub.publish(dynamic)
        time.sleep(0.2)
        self.assertEqual([], self.static_messages)
        self.assertEqual([], self.dynamic_messages)
        dynamic.header.stamp = static.header.stamp
        self.dynamic_pub.publish(dynamic)
        time.sleep(0.2)

        # The live tracker expires a moving target after it leaves the camera.
        # A later synchronized empty dynamic array must not erase the endpoint
        # history accumulated above.
        static.header.stamp = rospy.Time.from_sec(0.9)
        dynamic = TargetTrackArray()
        dynamic.header.stamp = static.header.stamp
        self.static_pub.publish(static)
        self.dynamic_pub.publish(dynamic)
        time.sleep(0.2)

        progress.phase = "COMPLETE"
        self.progress_pub.publish(progress)
        self.assertTrue(self.event.wait(5.0))

        self.assertEqual(1, len(self.static_messages))
        self.assertEqual(1, len(self.dynamic_messages))
        static_result = self.static_messages[0]
        dynamic_result = self.dynamic_messages[0]
        self.assertEqual("static_target", static_result.categories[0].model_name)
        self.assertEqual(101.0, static_result.categories[0].x)
        self.assertEqual("static_target", static_result.categories[5].model_name)
        self.assertEqual("suv_camo", dynamic_result.categories[0].model_name)
        self.assertEqual("suv_camo", dynamic_result.categories[1].model_name)
        self.assertEqual("person_red", dynamic_result.categories[2].model_name)
        self.assertEqual("person_red", dynamic_result.categories[3].model_name)
        # person_red was never confirmed, so the completion fallback still
        # supplies a legal, ordered endpoint pair at mission completion.
        self.assertLess(
            dynamic_result.categories[2].timestamp,
            dynamic_result.categories[3].timestamp,
        )
        self.assertEqual((1100.0, -300.0), (
            dynamic_result.categories[2].x,
            dynamic_result.categories[2].y,
        ))
        self.assertTrue(all(
            item.model_name == "static_target"
            for item in static_result.categories[:6]
        ))
        self.assertTrue(all(
            item.model_name == "" for item in static_result.categories[6:]
        ))

        for _ in range(3):
            self.progress_pub.publish(progress)
        time.sleep(0.5)
        self.assertEqual(1, len(self.static_messages))
        self.assertEqual(1, len(self.dynamic_messages))

        rospy.wait_for_service("/team/score/freeze_and_publish", timeout=5.0)
        repeated = rospy.ServiceProxy("/team/score/freeze_and_publish", Trigger)()
        self.assertFalse(repeated.success)
        self.assertIn("already", repeated.message)


if __name__ == "__main__":
    rospy.init_node("score_shadow_ros_test", anonymous=True)
    rostest.rosrun(
        "zhihang_score_adapter", "score_shadow_ros", ScoreShadowRosTest
    )
