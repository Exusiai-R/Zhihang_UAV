#!/usr/bin/env python3
"""One ONNX Runtime session serving three latest-only UAV camera streams."""

import json
import math
import os
import threading
import time
from pathlib import Path

import rospy
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Bool, String
from zhihang_perception_msgs.msg import Detection2D, Detection2DArray
from zhihang_runtime_common import WallPeriodicTask

from zhihang_perception_runtime.fair_scheduler import (
    FairLatestFrameScheduler,
    FairSchedulerClosed,
)
from zhihang_perception_runtime.model_contract import (
    DEFAULT_MODEL_CONTRACT,
    audited_model_contract,
)
from zhihang_perception_runtime.onnx_detector import OnnxDetector
from zhihang_perception_runtime.runtime_health import RuntimeHealth
from zhihang_perception_runtime.source_config import (
    validate_debug_recording,
    validate_runtime_sources,
)
from zhihang_perception_runtime.target_semantics import CLASS_NAMES


def _stamp_seconds(stamp) -> float:
    return float(stamp.secs) + float(stamp.nsecs) * 1e-9


def _positive_param(name: str, default: float) -> float:
    value = float(rospy.get_param(name, default))
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("{} must be positive and finite".format(name))
    return value


class _SourceRuntime:
    def __init__(self, config, liveness_timeout_sec: float) -> None:
        self.config = config
        self.health = RuntimeHealth(liveness_timeout_sec=liveness_timeout_sec)
        self.lock = threading.Lock()
        self.last_image_stamp = None
        self.last_result = None
        self.last_frame_age_ms = 0.0
        self.dropped_stale_frames = 0
        self.dropped_future_frames = 0
        self.timestamp_regressions = 0
        self.conversion_errors = 0


class CentralPerceptionRuntimeNode:
    """ROS adapter with one detector, one worker and exactly three frame slots."""

    def __init__(self) -> None:
        raw_sources = rospy.get_param("~sources")
        if not isinstance(raw_sources, list):
            raise ValueError("sources must be a list")
        configs = validate_runtime_sources(raw_sources)
        self.model_path = Path(rospy.get_param("~model_path"))
        self.max_inference_hz = _positive_param("~max_inference_hz", 5.0)
        self.max_frame_age_sec = _positive_param("~max_frame_age_sec", 0.75)
        self.future_tolerance_sec = _positive_param("~future_tolerance_sec", 0.1)
        self.shutdown_join_sec = _positive_param("~shutdown_join_sec", 2.0)
        liveness_timeout = _positive_param("~liveness_timeout_sec", 2.0)
        starvation = _positive_param("~max_starvation_sec", 0.75)
        confidence_threshold = float(rospy.get_param("~confidence_threshold", 0.25))
        iou_threshold = float(rospy.get_param("~iou_threshold", 0.50))
        cross_class_iou_threshold = float(
            rospy.get_param("~cross_class_iou_threshold", 0.90))
        intra_threads = int(rospy.get_param("~intra_op_num_threads", 4))
        inter_threads = int(rospy.get_param("~inter_op_num_threads", 1))
        warmup_runs = int(rospy.get_param("~warmup_runs", 1))
        execution_provider = str(rospy.get_param(
            "~execution_provider", "cpu")).strip().lower()
        self.publish_debug_image, self.jpeg_quality = validate_debug_recording(
            rospy.get_param("~publish_debug_image", False),
            rospy.get_param("~debug_authorization", ""),
            rospy.get_param("~jpeg_quality", 80),
        )
        self.cv2 = __import__("cv2") if self.publish_debug_image else None
        contract = self._validate_frozen_contract()

        self.sources = {
            config.uav_id: _SourceRuntime(config, liveness_timeout)
            for config in configs
        }
        self.scheduler = FairLatestFrameScheduler(
            tuple(config.uav_id for config in configs),
            max_starvation_seconds=starvation,
        )
        self.bridge = CvBridge()
        self.stop_event = threading.Event()
        self.shutdown_lock = threading.Lock()
        self.shutdown_started = False
        self.fatal_task_error = False
        self.worker_alive = False
        self.worker_error = ""
        self.worker_lock = threading.Lock()

        # This is intentionally the only detector construction in this node.
        # OnnxDetector owns exactly one InferenceSession.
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
        for source in self.sources.values():
            source.health.set_detector_ready(True)

        self.detection_pubs = {}
        self.ready_pubs = {}
        self.status_pubs = {}
        self.debug_image_pubs = {}
        self.subscribers = []
        for source_id, source in self.sources.items():
            config = source.config
            self.detection_pubs[source_id] = rospy.Publisher(
                config.detections_topic, Detection2DArray, queue_size=2)
            self.ready_pubs[source_id] = rospy.Publisher(
                config.ready_topic, Bool, queue_size=1, latch=True)
            self.status_pubs[source_id] = rospy.Publisher(
                config.status_topic, String, queue_size=1, latch=True)
            if self.publish_debug_image:
                self.debug_image_pubs[source_id] = rospy.Publisher(
                    config.debug_image_topic, CompressedImage, queue_size=1)
            self.ready_pubs[source_id].publish(Bool(data=False))
            self.subscribers.append(rospy.Subscriber(
                config.image_topic,
                Image,
                self._image_cb,
                callback_args=source_id,
                queue_size=1,
                buff_size=16 * 1024 * 1024,
                tcp_nodelay=True,
            ))
            self.subscribers.append(rospy.Subscriber(
                config.camera_info_topic,
                CameraInfo,
                self._camera_info_cb,
                callback_args=source_id,
                queue_size=1,
                tcp_nodelay=True,
            ))

        global_ready_topic = rospy.get_param(
            "~global_ready_topic", "/team/perception/ready")
        global_status_topic = rospy.get_param(
            "~global_status_topic", "/team/perception/status")
        self.global_ready_pub = rospy.Publisher(
            global_ready_topic, Bool, queue_size=1, latch=True)
        self.global_status_pub = rospy.Publisher(
            global_status_topic, String, queue_size=1, latch=True)
        self.global_ready_pub.publish(Bool(data=False))

        self.worker = threading.Thread(
            target=self._worker_loop,
            name="zhihang_central_onnx_worker",
            daemon=True,
        )
        self.worker.start()
        self.status_task = WallPeriodicTask(
            0.2,
            lambda: self._status_timer(None),
            name="zhihang_central_runtime_status",
            on_error=self._wall_task_error,
        )
        self.status_task.start()
        rospy.on_shutdown(self.shutdown)
        rospy.loginfo(
            "central perception accepts uav0/uav1/uav2: model=%s sha256=%s provider=%s aggregate=%.1fHz",
            self.model_path,
            self.model_sha256,
            self.detector.execution_provider,
            self.max_inference_hz,
        )

    def _validate_frozen_contract(self):
        configured = (
            str(rospy.get_param("~expected_model_sha256", DEFAULT_MODEL_CONTRACT.sha256)),
            str(rospy.get_param("~expected_model_filename", DEFAULT_MODEL_CONTRACT.filename)),
            tuple(int(value) for value in rospy.get_param(
                "~expected_input_shape", list(DEFAULT_MODEL_CONTRACT.input_shape))),
            tuple(int(value) for value in rospy.get_param(
                "~expected_output_shape", list(DEFAULT_MODEL_CONTRACT.output_shape))),
            tuple(str(value) for value in rospy.get_param(
                "~class_names", list(CLASS_NAMES))),
        )
        contract = audited_model_contract(configured[1], configured[0])
        frozen = (
            contract.sha256,
            contract.filename,
            contract.input_shape,
            contract.output_shape,
            CLASS_NAMES,
        )
        labels = ("model SHA256", "model filename", "input shape", "output shape", "class order")
        mismatches = [
            "{}: configured={!r}, frozen={!r}".format(label, value, expected)
            for label, value, expected in zip(labels, configured, frozen)
            if value != expected
        ]
        if mismatches:
            raise ValueError("runtime contract mismatch: " + "; ".join(mismatches))
        return contract

    def _camera_info_cb(self, msg: CameraInfo, source_id: str) -> None:
        source = self.sources[source_id]
        try:
            frame = str(msg.header.frame_id).lstrip("/")
            values = (float(msg.K[0]), float(msg.K[4]), float(msg.K[2]), float(msg.K[5]))
            if frame != source.config.expected_camera_frame:
                raise ValueError("CameraInfo frame_id disagrees with configuration")
            if msg.width <= 0 or msg.height <= 0 or not all(math.isfinite(v) for v in values):
                raise ValueError("invalid dimensions or K matrix")
            if values[0] <= 0.0 or values[1] <= 0.0:
                raise ValueError("camera focal length must be positive")
        except (IndexError, TypeError, ValueError) as exc:
            source.health.set_error("invalid CameraInfo: {}".format(exc))
            return
        source.health.record_camera_info()

    def _image_cb(self, msg: Image, source_id: str) -> None:
        source = self.sources[source_id]
        stamp = _stamp_seconds(msg.header.stamp)
        frame = str(msg.header.frame_id).lstrip("/")
        if frame != source.config.expected_camera_frame:
            source.health.set_error("image frame_id disagrees with configuration", fatal=True)
            return
        if not math.isfinite(stamp) or stamp <= 0.0:
            source.health.set_error("image timestamp must be positive and finite", fatal=True)
            return
        with source.lock:
            if source.last_image_stamp is not None and stamp <= source.last_image_stamp:
                source.timestamp_regressions += 1
                source.health.set_error(
                    "image timestamp repeated or moved backwards", fatal=True)
                return
            source.last_image_stamp = stamp
        try:
            self.scheduler.put(source_id, msg, stamp)
        except FairSchedulerClosed:
            return
        source.health.record_image()

    def _worker_loop(self) -> None:
        with self.worker_lock:
            self.worker_alive = True
        for source in self.sources.values():
            source.health.set_worker_alive(True)
        period = 1.0 / self.max_inference_hz
        next_allowed = time.monotonic()
        try:
            while not self.stop_event.is_set() and not rospy.is_shutdown():
                if self.stop_event.wait(max(0.0, next_allowed - time.monotonic())):
                    break
                try:
                    record = self.scheduler.take(timeout=0.2)
                except FairSchedulerClosed:
                    break
                if record is None:
                    continue
                source = self.sources[record.source_id]
                now_ros = rospy.Time.now().to_sec()
                capture_age = now_ros - record.timestamp_seconds
                if capture_age > self.max_frame_age_sec:
                    with source.lock:
                        source.dropped_stale_frames += 1
                    continue
                if capture_age < -self.future_tolerance_sec:
                    with source.lock:
                        source.dropped_future_frames += 1
                    source.health.set_error("image stamp is ahead of ROS time")
                    continue
                inference_started_wall = time.monotonic()
                try:
                    image = self.bridge.imgmsg_to_cv2(record.value, desired_encoding="bgr8")
                except CvBridgeError as exc:
                    with source.lock:
                        source.conversion_errors += 1
                    source.health.set_error("CvBridge conversion failed: {}".format(exc))
                    continue
                result = self.detector.detect(image)
                completed_ros = rospy.Time.now().to_sec()
                frame_age_ms = max(
                    0.0, (completed_ros - record.timestamp_seconds) * 1000.0)
                self._publish_result(record.source_id, record.value, result, frame_age_ms)
                if self.publish_debug_image:
                    self._publish_debug_image(record.source_id, record.value, image)
                with source.lock:
                    source.last_result = result
                    source.last_frame_age_ms = frame_age_ms
                source.health.record_output()
                self._publish_ready_heartbeats()
                next_allowed = inference_started_wall + period
        except Exception as exc:
            with self.worker_lock:
                self.worker_error = "inference worker stopped: {}".format(exc)
            for source in self.sources.values():
                source.health.set_error(self.worker_error, fatal=True)
            rospy.logerr("central perception worker stopped: %s", exc)
        finally:
            with self.worker_lock:
                self.worker_alive = False
            for source in self.sources.values():
                source.health.set_worker_alive(False)

    def _publish_result(self, source_id: str, image: Image, result, frame_age_ms: float) -> None:
        output = Detection2DArray()
        output.header = image.header
        output.image_width = result.image_width
        output.image_height = result.image_height
        output.uav_id = source_id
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
        self.detection_pubs[source_id].publish(output)

    def _publish_debug_image(self, source_id: str, source: Image, image) -> None:
        assert self.cv2 is not None
        ok, encoded = self.cv2.imencode(
            ".jpg", image, [int(self.cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            self.sources[source_id].health.set_error("debug JPEG encoding failed")
            return
        output = CompressedImage()
        # Copy the source header verbatim.  Detection2DArray uses the exact same
        # header, so offline evidence can join by (seq, stamp, frame_id).
        output.header = source.header
        output.format = "jpeg"
        output.data = encoded.tobytes()
        self.debug_image_pubs[source_id].publish(output)

    @staticmethod
    def _rss_mib() -> float:
        try:
            import psutil
            return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
        except Exception:
            return -1.0

    def _source_payload(self, source_id: str, scheduler_stats) -> dict:
        source = self.sources[source_id]
        health = source.health.snapshot()
        queue = next(item for item in scheduler_stats.sources if item.source_id == source_id)
        with source.lock:
            result = source.last_result
            return {
                "camera_info_age_sec": health.camera_info_age_sec,
                "conversion_errors": source.conversion_errors,
                "dropped_future_frames": source.dropped_future_frames,
                "dropped_stale_frames": source.dropped_stale_frames,
                "frame_age_ms": source.last_frame_age_ms,
                "image_age_sec": health.image_age_sec,
                "inference_ms": 0.0 if result is None else result.inference_ms,
                "input_fps": health.input_fps,
                "last_error": health.last_error,
                "output_age_sec": health.output_age_sec,
                "output_fps": health.output_fps,
                "overwritten_frames": queue.overwritten,
                "queue_depth": queue.queue_depth,
                "ready": health.ready,
                "service_wait_sec": queue.waiting_seconds,
                "timestamp_regressions": source.timestamp_regressions,
                "uav_id": source_id,
            }

    def _publish_ready_heartbeats(self) -> None:
        """Publish liveness on actual wall-clock-paced inference progress."""

        with self.shutdown_lock:
            if self.shutdown_started or self.fatal_task_error:
                return
        ready = {
            source_id: source.health.snapshot().ready
            for source_id, source in self.sources.items()
        }
        with self.worker_lock:
            worker_alive = self.worker_alive
        with self.shutdown_lock:
            if self.shutdown_started or self.fatal_task_error:
                return
            for source_id, value in ready.items():
                self.ready_pubs[source_id].publish(Bool(data=value))
            self.global_ready_pub.publish(
                Bool(data=worker_alive and all(ready.values()))
            )

    def _status_timer(self, _event) -> None:
        with self.shutdown_lock:
            if self.shutdown_started or self.fatal_task_error:
                return
        scheduler_stats = self.scheduler.stats
        payloads = {
            source_id: self._source_payload(source_id, scheduler_stats)
            for source_id in sorted(self.sources)
        }
        with self.worker_lock:
            worker_alive = self.worker_alive
            worker_error = self.worker_error
        global_ready = worker_alive and all(payload["ready"] for payload in payloads.values())
        global_payload = {
            "aggregate_output_fps": sum(value["output_fps"] for value in payloads.values()),
            "execution_provider": self.detector.execution_provider,
            "last_error": worker_error,
            "model_sha256": self.model_sha256,
            "publish_debug_image": self.publish_debug_image,
            "jpeg_quality": self.jpeg_quality if self.publish_debug_image else None,
            "queue_depth": scheduler_stats.queue_depth,
            "ready": global_ready,
            "rss_mib": self._rss_mib(),
            "session_count": 1,
            "sources": payloads,
            "worker_alive": worker_alive,
        }
        with self.shutdown_lock:
            if self.shutdown_started or self.fatal_task_error:
                return
            for source_id, payload in payloads.items():
                self.ready_pubs[source_id].publish(Bool(data=payload["ready"]))
                self.status_pubs[source_id].publish(
                    String(data=json.dumps(payload, sort_keys=True)))
            self.global_ready_pub.publish(Bool(data=global_ready))
            self.global_status_pub.publish(
                String(data=json.dumps(global_payload, sort_keys=True)))

    def _wall_task_error(self, error: BaseException) -> None:
        rospy.logfatal("central runtime wall-clock status task stopped: %s", error)
        message = "wall-clock status task stopped: {}".format(error)
        with self.worker_lock:
            self.worker_error = message
        for source in self.sources.values():
            source.health.set_error(message, fatal=True)
        self.stop_event.set()
        self.scheduler.close(drop_pending=True)
        with self.shutdown_lock:
            self.fatal_task_error = True
            if not self.shutdown_started:
                self.global_ready_pub.publish(Bool(data=False))
                for publisher in self.ready_pubs.values():
                    publisher.publish(Bool(data=False))

    def shutdown(self) -> None:
        with self.shutdown_lock:
            if self.shutdown_started:
                return
            self.shutdown_started = True
            self.global_ready_pub.publish(Bool(data=False))
            for publisher in self.ready_pubs.values():
                publisher.publish(Bool(data=False))
        task = getattr(self, "status_task", None)
        if task is not None:
            task.request_stop()
        self.stop_event.set()
        self.scheduler.close(drop_pending=True)
        if task is not None and not task.close(self.shutdown_join_sec):
            rospy.logerr("central runtime wall-clock status task did not stop")
        worker = getattr(self, "worker", None)
        if worker is not None and worker.is_alive():
            worker.join(timeout=self.shutdown_join_sec)
            if worker.is_alive():
                rospy.logerr(
                    "central ONNX worker did not stop within %.1f seconds",
                    self.shutdown_join_sec,
                )
        if worker is None or not worker.is_alive():
            self.detector = None
        self.global_ready_pub.publish(Bool(data=False))
        for publisher in self.ready_pubs.values():
            publisher.publish(Bool(data=False))


def main() -> None:
    rospy.init_node("zhihang_central_perception_runtime")
    try:
        CentralPerceptionRuntimeNode()
    except Exception as exc:
        rospy.logfatal("central perception initialization failed: %s", exc)
        raise
    rospy.spin()


if __name__ == "__main__":
    main()
