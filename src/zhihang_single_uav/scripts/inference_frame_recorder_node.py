#!/usr/bin/env python3
"""Publish exact detector input frames as JPEG for development bags only."""

import threading

import cv2
from cv_bridge import CvBridge
import rospy
from sensor_msgs.msg import CompressedImage, Image
from zhihang_perception_msgs.msg import Detection2DArray

from zhihang_single_uav.debug_frame_cache import ExactFrameCache, FrameKey


TOKEN = "RECORD_DEVELOPMENT_ONLY"


def _key(header) -> FrameKey:
    return FrameKey(int(header.stamp.secs), int(header.stamp.nsecs), str(header.frame_id))


class InferenceFrameRecorderNode:
    def __init__(self) -> None:
        if rospy.get_param("~development_authorization", "") != TOKEN:
            raise RuntimeError("development image recording authorization failed")
        quality = int(rospy.get_param("~jpeg_quality", 90))
        if quality < 70 or quality > 95:
            raise ValueError("jpeg_quality must be in [70, 95]")
        self.quality = quality
        self.bridge = CvBridge()
        self.cache = ExactFrameCache(capacity=int(rospy.get_param("~cache_size", 3)))
        self.lock = threading.Lock()
        self.matched = 0
        self.missed = 0
        image_topic = str(rospy.get_param("~image_topic"))
        detections_topic = str(rospy.get_param("~detections_topic"))
        output_topic = str(rospy.get_param("~output_topic"))
        if any(not value.startswith("/") for value in (image_topic, detections_topic, output_topic)):
            raise ValueError("all debug recorder topics must be absolute")
        self.publisher = rospy.Publisher(output_topic, CompressedImage, queue_size=2)
        rospy.Subscriber(image_topic, Image, self._image_cb, queue_size=3, tcp_nodelay=True)
        rospy.Subscriber(
            detections_topic, Detection2DArray, self._detections_cb,
            queue_size=2, tcp_nodelay=True,
        )

    def _image_cb(self, message: Image) -> None:
        with self.lock:
            self.cache.put(_key(message.header), message)

    def _detections_cb(self, message: Detection2DArray) -> None:
        with self.lock:
            image = self.cache.pop(_key(message.header))
        if image is None:
            self.missed += 1
            rospy.logwarn_throttle(5.0, "exact inference image was no longer in the bounded cache")
            return
        try:
            bgr = self.bridge.imgmsg_to_cv2(image, desired_encoding="bgr8")
            ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if not ok:
                raise ValueError("cv2.imencode returned false")
            output = CompressedImage()
            output.header = message.header
            output.format = "jpeg; bgr8"
            output.data = encoded.tobytes()
            self.publisher.publish(output)
            self.matched += 1
        except Exception as exc:
            rospy.logerr_throttle(5.0, "development inference frame encoding failed: %s", exc)


def main() -> None:
    rospy.init_node("zhihang_inference_frame_recorder")
    InferenceFrameRecorderNode()
    rospy.spin()


if __name__ == "__main__":
    main()
