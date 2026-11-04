#!/usr/bin/env python3
"""Publish rate-bounded raw camera JPEGs for offline dataset collection only.

This node intentionally has no Gazebo, truth, control, or score interfaces.
It republishes a sampled copy of the camera stream; target selection happens
only after a closed bag is paired with isolated offline truth evidence.
"""

import cv2
from cv_bridge import CvBridge
import rospy
from sensor_msgs.msg import CompressedImage, Image


TOKEN = "RECORD_DATASET_DEVELOPMENT_ONLY"


class DatasetFrameRecorderNode:
    def __init__(self) -> None:
        if rospy.get_param("~development_authorization", "") != TOKEN:
            raise RuntimeError("dataset image recording authorization failed")
        self.quality = int(rospy.get_param("~jpeg_quality", 85))
        self.maximum_hz = float(rospy.get_param("~maximum_hz", 5.0))
        if not 70 <= self.quality <= 95:
            raise ValueError("jpeg_quality must be in [70, 95]")
        if not 0.1 <= self.maximum_hz <= 15.0:
            raise ValueError("maximum_hz must be in [0.1, 15]")
        self.bridge = CvBridge()
        self.last_stamp_ns = None
        image_topic = str(rospy.get_param("~image_topic"))
        output_topic = str(rospy.get_param("~output_topic"))
        if not image_topic.startswith("/") or not output_topic.startswith("/"):
            raise ValueError("dataset recorder topics must be absolute")
        self.publisher = rospy.Publisher(output_topic, CompressedImage, queue_size=2)
        rospy.Subscriber(image_topic, Image, self._image_cb, queue_size=2, tcp_nodelay=True)

    def _allowed(self, stamp_ns: int) -> bool:
        if self.last_stamp_ns is None:
            return True
        minimum_delta_ns = int(round(1_000_000_000.0 / self.maximum_hz))
        return stamp_ns - self.last_stamp_ns >= minimum_delta_ns

    def _image_cb(self, message: Image) -> None:
        stamp_ns = int(message.header.stamp.secs) * 1_000_000_000 + int(message.header.stamp.nsecs)
        if not self._allowed(stamp_ns):
            return
        try:
            bgr = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
            ok, encoded = cv2.imencode(
                ".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.quality]
            )
            if not ok:
                raise ValueError("cv2.imencode returned false")
            output = CompressedImage()
            output.header = message.header
            output.format = "jpeg; bgr8"
            output.data = encoded.tobytes()
            self.publisher.publish(output)
            self.last_stamp_ns = stamp_ns
        except Exception as exc:
            rospy.logerr_throttle(5.0, "dataset frame encoding failed: %s", exc)


def main() -> None:
    rospy.init_node("zhihang_dataset_frame_recorder")
    DatasetFrameRecorderNode()
    rospy.spin()


if __name__ == "__main__":
    main()
