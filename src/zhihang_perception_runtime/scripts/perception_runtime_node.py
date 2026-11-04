#!/usr/bin/env python3
"""Latest-frame ROS adapter around the strict native ONNX detector."""

import json
import math
import os
import threading
import time
from pathlib import Path

import rospy
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, String
from zhihang_perception_msgs.msg import Detection2D, Detection2DArray
from zhihang_runtime_common import WallPeriodicTask

from zhihang_perception_runtime.latest_frame import LatestFrameBuffer, LatestFrameClosed
from zhihang_perception_runtime.model_contract import (
    DEFAULT_MODEL_CONTRACT,
    audited_model_contract,
)
from zhihang_perception_runtime.onnx_detector import OnnxDetector
from zhihang_perception_runtime.runtime_health import RuntimeHealth
from zhihang_perception_runtime.target_semantics import CLASS_NAMES


def _stamp_seconds(stamp) -> float:
    return float(stamp.secs) + float(stamp.nsecs) * 1e-9


def _positive_param(name: str, default: float) -> float:
    value = float(rospy.get_param(name, default))
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("{} must be positive and finite".format(name))
    return value


class PerceptionRuntimeNode:
    def __init__(self) -> None:
        self.uav_id = str(rospy.get_param("~uav_id", "uav0"))
        self.model_path = Path(rospy.get_param("~model_path"))
        self.max_inference_hz = _positive_param("~max_inference_hz", 5.0)
        self.max_frame_age_sec = _positive_param("~max_frame_age_sec", 0.5)
        self.future_tolerance_sec = _positive_param("~future_tolerance_sec", 0.1)
        self.shutdown_join_sec = _positive_param("~shutdown_join_sec", 2.0)
        liveness_timeout = _positive_param("~liveness_timeout_sec", 1.0)
        confidence_threshold = float(rospy.get_param("~confidence_threshold", 0.25))
        iou_threshold = float(rospy.get_param("~iou_threshold", 0.50))
        cross_class_iou_threshold = float(
            rospy.get_param("~cross_class_iou_threshold", 0.90))
        intra_threads = int(rospy.get_param("~intra_op_num_threads", 4))
        inter_threads = int(rospy.get_param("~inter_op_num_threads", 1))
        warmup_runs = int(rospy.get_param("~warmup_runs", 1))
        execution_provider = str(rospy.get_param(
            "~execution_provider", "cpu")).strip().lower()

        contract = self._validate_frozen_contract()
        self.health = RuntimeHealth(liveness_timeout_sec=liveness_timeout)
        self.buffer = LatestFrameBuffer()
        self.bridge = CvBridge()
        self.stop_event = threading.Event()
        self.shutdown_lock = threading.Lock()
        self.shutdown_started = False
        self.fatal_task_error = False
        self.stats_lock = threading.Lock()
        self.last_result = None
        self.last_frame_age_ms = 0.0
        self.dropped_stale_frames = 0
        self.dropped_future_frames = 0
        self.timestamp_regressions = 0
        self.conversion_errors = 0
        self.last_image_stamp = None

        self.detector = OnnxDetector(
            self.model_path,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            cross_class_iou_threshold=cross_class_iou_threshold,
            intra_op_num_threads=intra_threads,
            inter_op_num_threads=inter_threads,
            execution_provider=execution_provider,
            contract=contract,
        )
        self.detector.warmup(warmup_runs)
        self.model_sha256 = self.detector.model_sha256
        self.health.set_detector_ready(True)

        detections_topic = rospy.get_param(
            "~detections_topic", "/team/perception/uav0/detections")
        ready_topic = rospy.get_param("~ready_topic", "/team/perception/uav0/ready")
        status_topic = rospy.get_param("~status_topic", "/team/perception/uav0/status")
        image_topic = rospy.get_param(
            "~image_topic", "/standard_vtol_0/camera/image_raw")
        camera_info_topic = rospy.get_param(
            "~camera_info_topic", "/standard_vtol_0/camera/camera_info")

        self.detections_pub = rospy.Publisher(
            detections_topic, Detection2DArray, queue_size=2)
        self.ready_pub = rospy.Publisher(ready_topic, Bool, queue_size=1, latch=True)
        self.status_pub = rospy.Publisher(status_topic, String, queue_size=1)
        self.ready_pub.publish(Bool(data=False))
        self.image_sub = rospy.Subscriber(
            image_topic, Image, self._image_cb, queue_size=1, buff_size=16 * 1024 * 1024,
            tcp_nodelay=True)
        self.camera_info_sub = rospy.Subscriber(
            camera_info_topic, CameraInfo, self._camera_info_cb, queue_size=1,
            tcp_nodelay=True)

        self.worker = threading.Thread(
            target=self._worker_loop, name="zhihang_onnx_worker", daemon=True)
        self.worker.start()
        self.status_task = WallPeriodicTask(
            0.2,
            lambda: self._status_timer(None),
            name="zhihang_runtime_status_{}".format(self.uav_id),
            on_error=self._wall_task_error,
        )
        self.status_task.start()
        rospy.on_shutdown(self.shutdown)
        rospy.loginfo(
            "perception runtime ready to receive frames: model=%s sha256=%s provider=%s rate=%.1fHz",
            self.model_path, self.detector.model_sha256,
            self.detector.execution_provider, self.max_inference_hz)

    def _validate_frozen_contract(self):
        configured_sha = str(rospy.get_param(
            "~expected_model_sha256", DEFAULT_MODEL_CONTRACT.sha256))
        configured_filename = str(rospy.get_param(
            "~expected_model_filename", DEFAULT_MODEL_CONTRACT.filename))
        configured_input = tuple(int(value) for value in rospy.get_param(
            "~expected_input_shape", list(DEFAULT_MODEL_CONTRACT.input_shape)))
        configured_output = tuple(int(value) for value in rospy.get_param(
            "~expected_output_shape", list(DEFAULT_MODEL_CONTRACT.output_shape)))
        configured_classes = tuple(str(value) for value in rospy.get_param(
            "~class_names", list(CLASS_NAMES)))
        mismatches = []
        contract = audited_model_contract(configured_filename, configured_sha)
        for label, configured, frozen in (
                ("model SHA256", configured_sha, contract.sha256),
                ("model filename", configured_filename, contract.filename),
                ("input shape", configured_input, contract.input_shape),
                ("output shape", configured_output, contract.output_shape),
                ("class order", configured_classes, CLASS_NAMES)):
            if configured != frozen:
                mismatches.append("{}: configured={!r}, frozen={!r}".format(
                    label, configured, frozen))
        if mismatches:
            raise ValueError("runtime contract mismatch: " + "; ".join(mismatches))
        return contract

    def _camera_info_cb(self, msg: CameraInfo) -> None:
        try:
            values = (float(msg.K[0]), float(msg.K[4]), float(msg.K[2]), float(msg.K[5]))
            if msg.width <= 0 or msg.height <= 0 or not all(math.isfinite(v) for v in values):
                raise ValueError("invalid dimensions or K matrix")
            if values[0] <= 0.0 or values[1] <= 0.0:
                raise ValueError("camera focal length must be positive")
        except (IndexError, TypeError, ValueError) as exc:
            self.health.set_error("invalid CameraInfo: {}".format(exc))
            return
        self.health.record_camera_info()

    def _image_cb(self, msg: Image) -> None:
        stamp = _stamp_seconds(msg.header.stamp)
        if not math.isfinite(stamp) or stamp <= 0.0:
            self.health.set_error("image timestamp must be positive and finite", fatal=True)
            self.stop_event.set()
            self.buffer.close(drop_pending=True)
            return
        with self.stats_lock:
            if self.last_image_stamp is not None and stamp <= self.last_image_stamp:
                self.timestamp_regressions += 1
                self.health.set_error(
                    "image timestamp repeated or moved backwards", fatal=True)
                self.stop_event.set()
                self.buffer.close(drop_pending=True)
                return
            self.last_image_stamp = stamp
        try:
            self.buffer.put(msg, stamp)
        except LatestFrameClosed:
            return
        self.health.record_image()

    def _worker_loop(self) -> None:
        self.health.set_worker_alive(True)
        period = 1.0 / self.max_inference_hz
        next_allowed = time.monotonic()
        try:
            while not self.stop_event.is_set() and not rospy.is_shutdown():
                wait_time = max(0.0, next_allowed - time.monotonic())
                if self.stop_event.wait(wait_time):
                    break
                try:
                    record = self.buffer.take(timeout=0.2)
                except LatestFrameClosed:
                    break
                if record is None:
                    continue
                now_ros = rospy.Time.now().to_sec()
                capture_age = now_ros - record.timestamp_seconds
                if capture_age > self.max_frame_age_sec:
                    with self.stats_lock:
                        self.dropped_stale_frames += 1
                    continue
                if capture_age < -self.future_tolerance_sec:
                    with self.stats_lock:
                        self.dropped_future_frames += 1
                    self.health.set_error("image stamp is ahead of ROS time")
                    continue
                inference_started_wall = time.monotonic()
                try:
                    image = self.bridge.imgmsg_to_cv2(record.value, desired_encoding="bgr8")
                except CvBridgeError as exc:
                    with self.stats_lock:
                        self.conversion_errors += 1
                    self.health.set_error("CvBridge conversion failed: {}".format(exc))
                    continue
                result = self.detector.detect(image)
                completed_ros = rospy.Time.now().to_sec()
                frame_age_ms = max(0.0, (completed_ros - record.timestamp_seconds) * 1000.0)
                self._publish_result(record.value, result, frame_age_ms)
                with self.stats_lock:
                    self.last_result = result
                    self.last_frame_age_ms = frame_age_ms
                self.health.record_output()
                # Readiness is based on monotonic wall-clock ages.  Publish an
                # event-driven heartbeat with each real output so a slow
                # /clock (GUI low-RTF simulation) cannot make a healthy worker
                # appear stale merely because rospy.Timer follows sim time.
                with self.shutdown_lock:
                    if not self.shutdown_started and not self.fatal_task_error:
                        self.ready_pub.publish(
                            Bool(data=self.health.snapshot().ready)
                        )
                # Limit inference start-to-start frequency.  This avoids both
                # the old post-inference extra delay and a burst after idle.
                next_allowed = inference_started_wall + period
        except Exception as exc:
            self.health.set_error("inference worker stopped: {}".format(exc), fatal=True)
            rospy.logerr("perception inference worker stopped: %s", exc)
        finally:
            self.health.set_worker_alive(False)

    def _publish_result(self, source: Image, result, frame_age_ms: float) -> None:
        output = Detection2DArray()
        output.header = source.header
        output.image_width = result.image_width
        output.image_height = result.image_height
        output.uav_id = self.uav_id
        output.model_name = result.model_name
        output.model_sha256 = result.model_sha256
        output.preprocess_ms = result.preprocess_ms
        output.inference_ms = result.inference_ms
        output.postprocess_ms = result.postprocess_ms
        output.frame_age_ms = frame_age_ms
        for detection in result.detections:
            item = Detection2D()
            item.class_id = detection.class_id
            item.class_name = detection.class_name
            item.confidence = detection.confidence
            item.x1, item.y1 = detection.x1, detection.y1
            item.x2, item.y2 = detection.x2, detection.y2
            output.detections.append(item)
        self.detections_pub.publish(output)

    @staticmethod
    def _rss_mib() -> float:
        try:
            import psutil
            return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
        except Exception:
            return -1.0

    def _status_timer(self, _event) -> None:
        with self.shutdown_lock:
            if self.shutdown_started or self.fatal_task_error:
                return
        health = self.health.snapshot()
        stats = self.buffer.stats
        with self.stats_lock:
            result = self.last_result
            payload = {
                "camera_info_age_sec": health.camera_info_age_sec,
                "conversion_errors": self.conversion_errors,
                "dropped_future_frames": self.dropped_future_frames,
                "dropped_stale_frames": self.dropped_stale_frames,
                "frame_age_ms": self.last_frame_age_ms,
                "image_age_sec": health.image_age_sec,
                "inference_ms": 0.0 if result is None else result.inference_ms,
                "input_fps": health.input_fps,
                "last_error": health.last_error,
                "model_sha256": self.model_sha256,
                "execution_provider": self.detector.execution_provider,
                "output_fps": health.output_fps,
                "output_age_sec": health.output_age_sec,
                "overwritten_frames": stats.overwritten,
                "postprocess_ms": 0.0 if result is None else result.postprocess_ms,
                "preprocess_ms": 0.0 if result is None else result.preprocess_ms,
                "queue_depth": stats.queue_depth,
                "ready": health.ready,
                "rss_mib": self._rss_mib(),
                "timestamp_regressions": self.timestamp_regressions,
                "uav_id": self.uav_id,
                "worker_alive": health.worker_alive,
            }
        with self.shutdown_lock:
            if self.shutdown_started or self.fatal_task_error:
                return
            self.ready_pub.publish(Bool(data=health.ready))
            self.status_pub.publish(String(data=json.dumps(payload, sort_keys=True)))

    def _wall_task_error(self, error: BaseException) -> None:
        rospy.logfatal("runtime wall-clock status task stopped: %s", error)
        self.health.set_error(
            "wall-clock status task stopped: {}".format(error), fatal=True
        )
        self.stop_event.set()
        self.buffer.close(drop_pending=True)
        with self.shutdown_lock:
            self.fatal_task_error = True
            if not self.shutdown_started:
                self.ready_pub.publish(Bool(data=False))

    def shutdown(self) -> None:
        with self.shutdown_lock:
            if self.shutdown_started:
                return
            self.shutdown_started = True
            # The status task takes this same lock for its final publish.  A
            # latched false here therefore orders strictly after any in-flight
            # true and before the potentially slow worker joins below.
            self.ready_pub.publish(Bool(data=False))
        task = getattr(self, "status_task", None)
        if task is not None:
            task.request_stop()
        self.stop_event.set()
        self.buffer.close(drop_pending=True)
        if task is not None and not task.close(self.shutdown_join_sec):
            rospy.logerr("runtime wall-clock status task did not stop")
        worker = getattr(self, "worker", None)
        if worker is not None and worker.is_alive():
            worker.join(timeout=self.shutdown_join_sec)
            if worker.is_alive():
                rospy.logerr("ONNX worker did not stop within %.1f seconds", self.shutdown_join_sec)
        if worker is None or not worker.is_alive():
            self.detector = None
        self.ready_pub.publish(Bool(data=False))


def main() -> None:
    rospy.init_node("zhihang_perception_runtime")
    try:
        PerceptionRuntimeNode()
    except Exception as exc:
        rospy.logfatal("perception runtime initialization failed: %s", exc)
        raise
    rospy.spin()


if __name__ == "__main__":
    main()
