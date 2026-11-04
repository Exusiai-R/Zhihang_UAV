#!/usr/bin/env python3
import json
import threading
import time
import unittest

import rospy
import rostest
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, String
from zhihang_perception_msgs.msg import Detection2DArray


EXPECTED_SHA = "82bdf80ce6744205f6b7316ba2709c7e5a9a24d5bb722d5cca4f89e1a3c1f42b"


class RuntimeRosContractTest(unittest.TestCase):
    def setUp(self):
        self.lock = threading.Lock()
        self.ready_values = []
        self.detections = []
        self.status = None
        self.image_pub = rospy.Publisher(
            "/test/camera/image_raw", Image, queue_size=1)
        self.info_pub = rospy.Publisher(
            "/test/camera/camera_info", CameraInfo, queue_size=1)
        self.ready_sub = rospy.Subscriber(
            "/team/perception/uav0/ready", Bool, self._ready_cb, queue_size=10)
        self.detection_sub = rospy.Subscriber(
            "/team/perception/uav0/detections", Detection2DArray,
            self._detection_cb, queue_size=10)
        self.status_sub = rospy.Subscriber(
            "/team/perception/uav0/status", String, self._status_cb, queue_size=10)

    def _ready_cb(self, msg):
        with self.lock:
            self.ready_values.append(bool(msg.data))

    def _detection_cb(self, msg):
        with self.lock:
            self.detections.append(msg)

    def _status_cb(self, msg):
        with self.lock:
            self.status = json.loads(msg.data)

    @staticmethod
    def _wait_until(predicate, timeout_sec, description):
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline and not rospy.is_shutdown():
            if predicate():
                return
            time.sleep(0.05)
        raise AssertionError("timed out waiting for {}".format(description))

    def _publish_frame(self, sequence):
        stamp = rospy.Time.now()
        info = CameraInfo()
        info.header.seq = sequence
        info.header.stamp = stamp
        info.header.frame_id = "camera_link"
        info.width = 1280
        info.height = 720
        info.K = [369.502083, 0.0, 640.0,
                  0.0, 369.502083, 360.0,
                  0.0, 0.0, 1.0]
        image = Image()
        image.header = info.header
        image.width = info.width
        image.height = info.height
        image.encoding = "bgr8"
        image.is_bigendian = False
        image.step = image.width * 3
        image.data = bytes(image.step * image.height)
        self.info_pub.publish(info)
        self.image_pub.publish(image)

    def test_real_model_header_health_and_dropout_contract(self):
        self._wait_until(
            lambda: self.image_pub.get_num_connections() > 0
            and self.info_pub.get_num_connections() > 0,
            15.0,
            "runtime input subscribers",
        )
        for sequence in range(20):
            self._publish_frame(sequence)
            time.sleep(0.1)

        self._wait_until(
            lambda: any(self.ready_values), 10.0, "ready=true")
        self._wait_until(
            lambda: bool(self.detections), 10.0, "Detection2DArray output")
        self._wait_until(
            lambda: self.status is not None, 3.0, "runtime status JSON")
        with self.lock:
            output = self.detections[-1]
            status = dict(self.status or {})
        self.assertEqual(output.image_width, 1280)
        self.assertEqual(output.image_height, 720)
        self.assertEqual(output.header.frame_id, "camera_link")
        self.assertGreater(output.header.stamp.to_nsec(), 0)
        self.assertEqual(output.model_sha256, EXPECTED_SHA)
        self.assertEqual(status.get("model_sha256"), EXPECTED_SHA)
        self.assertLessEqual(status.get("queue_depth", 99), 1)

        false_count_before = sum(not value for value in self.ready_values)
        self._wait_until(
            lambda: sum(not value for value in self.ready_values) > false_count_before,
            2.0,
            "ready=false after camera dropout",
        )


if __name__ == "__main__":
    rospy.init_node("runtime_ros_contract_test")
    rostest.rosrun(
        "zhihang_perception_runtime", "runtime_ros_contract", RuntimeRosContractTest)
