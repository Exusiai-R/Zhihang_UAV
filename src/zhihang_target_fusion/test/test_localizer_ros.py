#!/usr/bin/env python3
import threading
import time
import unittest

import rospy
import rostest
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import CameraInfo
from zhihang_perception_msgs.msg import (
    Detection2D,
    Detection2DArray,
    WorldObservation,
    WorldObservationArray,
)


class LocalizerRosContractTest(unittest.TestCase):
    def setUp(self):
        self.lock = threading.Lock()
        self.observations = []
        self.batches = []
        self.info_pub = rospy.Publisher(
            "/test/camera/camera_info", CameraInfo, queue_size=1)
        self.pose_pub = rospy.Publisher(
            "/test/mavros/local_position/pose", PoseStamped, queue_size=10)
        self.detection_pub = rospy.Publisher(
            "/test/perception/detections", Detection2DArray, queue_size=1)
        self.observation_sub = rospy.Subscriber(
            "/test/localization/observations", WorldObservation,
            self._observation_cb, queue_size=10)
        self.batch_sub = rospy.Subscriber(
            "/test/localization/observation_batches", WorldObservationArray,
            self._batch_cb, queue_size=10)

    def _observation_cb(self, msg):
        with self.lock:
            self.observations.append(msg)

    def _batch_cb(self, msg):
        with self.lock:
            self.batches.append(msg)

    @staticmethod
    def _wait_until(predicate, timeout_sec, description):
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline and not rospy.is_shutdown():
            if predicate():
                return
            time.sleep(0.05)
        raise AssertionError("timed out waiting for {}".format(description))

    @staticmethod
    def _pose(stamp, x, y, z):
        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = "map"
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.position.z = z
        msg.pose.orientation.w = 1.0
        return msg

    def test_timestamp_interpolation_and_center_ray_projection(self):
        self._wait_until(
            lambda: self.info_pub.get_num_connections() > 0
            and self.pose_pub.get_num_connections() > 0
            and self.detection_pub.get_num_connections() > 0,
            10.0,
            "localizer input subscribers",
        )
        base = rospy.Time.now() + rospy.Duration(0.1)
        after = base + rospy.Duration(0.05)
        middle = base + rospy.Duration(0.025)

        info = CameraInfo()
        info.header.stamp = base
        info.header.frame_id = "camera_link"
        info.width = 1280
        info.height = 720
        info.K = [369.502083, 0.0, 640.0,
                  0.0, 369.502083, 360.0,
                  0.0, 0.0, 1.0]
        self.info_pub.publish(info)
        self.pose_pub.publish(self._pose(base, 10.0, 20.0, 10.0))
        self.pose_pub.publish(self._pose(after, 12.0, 20.0, 10.0))
        time.sleep(0.1)

        detection = Detection2D()
        detection.class_id = 0
        detection.class_name = "prius_hybrid"
        detection.confidence = 0.9
        detection.x1 = 630.0
        detection.y1 = 350.0
        detection.x2 = 650.0
        detection.y2 = 370.0
        batch = Detection2DArray()
        batch.header.stamp = middle
        batch.header.frame_id = "camera_link"
        batch.image_width = 1280
        batch.image_height = 720
        batch.uav_id = "uav0"
        batch.model_sha256 = (
            "82bdf80ce6744205f6b7316ba2709c7e5a9a24d5bb722d5cca4f89e1a3c1f42b")
        batch.detections = [detection]
        self.detection_pub.publish(batch)

        self._wait_until(
            lambda: bool(self.observations), 5.0, "WorldObservation output")
        self._wait_until(
            lambda: bool(self.batches), 5.0, "WorldObservationArray output")
        with self.lock:
            output = self.observations[-1]
            output_batch = self.batches[-1]
        self.assertEqual(output.header.stamp, middle)
        self.assertEqual(output.header.frame_id, "map")
        self.assertEqual(output.class_id, 0)
        self.assertEqual(output.class_name, "prius_hybrid")
        self.assertAlmostEqual(output.position_enu.x, 11.0, places=4)
        self.assertAlmostEqual(output.position_enu.y, 20.0, places=4)
        self.assertAlmostEqual(output.position_enu.z, 0.0, places=4)
        self.assertGreater(output.covariance_xy[0], 0.0)
        self.assertGreater(output.covariance_xy[3], 0.0)
        self.assertEqual(output_batch.header.stamp, middle)
        self.assertEqual(output_batch.header.frame_id, "map")
        self.assertEqual(output_batch.input_detection_count, 1)
        self.assertEqual(output_batch.rejected_count, 0)
        self.assertTrue(output_batch.sync_valid)
        self.assertEqual(len(output_batch.observations), 1)


if __name__ == "__main__":
    rospy.init_node("localizer_ros_contract_test")
    rostest.rosrun(
        "zhihang_target_fusion", "localizer_ros_contract", LocalizerRosContractTest)
