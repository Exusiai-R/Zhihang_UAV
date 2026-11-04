#!/usr/bin/env python3
"""Three-camera latest-frame client for an upper-host GPU detector."""

import json
import math
import os
from pathlib import Path
import threading
import time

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
from zhihang_perception_runtime.remote_inference import (
    RemoteInferenceClient,
    RemoteInferenceError,
)
from zhihang_perception_runtime.onnx_detector import OnnxDetector
from zhihang_perception_runtime.model_contract import (
    DEFAULT_MODEL_CONTRACT,
    audited_model_contract,
)
from zhihang_perception_runtime.person_tile_scan import PersonTileScanner
from zhihang_perception_runtime.runtime_health import RuntimeHealth
from zhihang_perception_runtime.source_config import (
    validate_debug_recording,
    validate_runtime_sources,
)


def _positive_param(name, default):
    value = float(rospy.get_param(name, default))
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("{} must be positive and finite".format(name))
    return value


def _stamp_ns(stamp):
    return int(stamp.secs) * 1_000_000_000 + int(stamp.nsecs)


class _SourceRuntime:
    def __init__(self, config, liveness_timeout_sec):
        self.config = config
        self.health = RuntimeHealth(liveness_timeout_sec=liveness_timeout_sec)
        self.lock = threading.Lock()
        self.last_image_stamp_ns = None
        self.last_result = None
        self.last_frame_age_ms = 0.0
        self.last_round_trip_ms = 0.0
        self.dropped_stale_frames = 0
        self.dropped_stale_results = 0
        self.dropped_future_frames = 0
        self.timestamp_regressions = 0
        self.conversion_errors = 0
        self.jpeg_errors = 0
        self.remote_errors = 0
        self.person_scan_input_frames = 0
        self.person_scan_frames = 0
        self.person_scan_candidates = 0
        self.person_scan_inference_ms = 0.0
        self.person_scan_errors = 0


class RemotePerceptionRuntimeNode:
    def __init__(self):
        configs = validate_runtime_sources(rospy.get_param("~sources"))
        self.server_url = str(rospy.get_param("~server_url")).rstrip("/")
        self.request_timeout_sec = _positive_param("~request_timeout_sec", 0.30)
        self.health_check_interval_sec = _positive_param(
            "~health_check_interval_sec", 2.0)
        self.max_inference_hz = _positive_param("~max_inference_hz", 15.0)
        self.max_frame_age_sec = _positive_param("~max_frame_age_sec", 0.50)
        self.max_result_age_sec = _positive_param("~max_result_age_sec", 0.50)
        self.future_tolerance_sec = _positive_param("~future_tolerance_sec", 0.10)
        self.shutdown_join_sec = _positive_param("~shutdown_join_sec", 2.0)
        liveness_timeout = _positive_param("~liveness_timeout_sec", 2.0)
        starvation = _positive_param("~max_starvation_sec", 0.75)
        self.publish_debug_image, self.jpeg_quality = validate_debug_recording(
            rospy.get_param("~publish_debug_image", False),
            rospy.get_param("~debug_authorization", ""),
            rospy.get_param("~jpeg_quality", 90),
        )

        contract = audited_model_contract(
            rospy.get_param(
                "~expected_model_filename", DEFAULT_MODEL_CONTRACT.filename),
            rospy.get_param(
                "~expected_model_sha256", DEFAULT_MODEL_CONTRACT.sha256),
        )
        self.client = RemoteInferenceClient(
            self.server_url,
            timeout_sec=self.request_timeout_sec,
            contract=contract,
        )
        self.cv2 = __import__("cv2")
        self.bridge = CvBridge()
        self.person_scan_enabled = bool(rospy.get_param(
            "~person_scan_enabled", False))
        self.person_scan_backend = str(rospy.get_param(
            "~person_scan_backend", "remote")).strip().lower()
        if self.person_scan_backend not in ("local", "remote"):
            raise ValueError("person_scan_backend must be local or remote")
        self.person_scan_every_n_frames = int(rospy.get_param(
            "~person_scan_every_n_frames", 1))
        if self.person_scan_every_n_frames < 1:
            raise ValueError("person_scan_every_n_frames must be positive")
        self.person_scanner = None
        if self.person_scan_enabled:
            detector = None
            if self.person_scan_backend == "local":
                model_path = Path(str(rospy.get_param(
                    "~person_scan_model_path", ""))).expanduser()
                if not str(model_path) or not model_path.is_file():
                    raise ValueError(
                        "person_scan_model_path must name an existing model")
                detector = OnnxDetector(
                    model_path,
                    confidence_threshold=float(rospy.get_param(
                        "~person_scan_confidence_threshold", 0.05)),
                    iou_threshold=float(rospy.get_param(
                        "~person_scan_iou_threshold", 0.50)),
                    cross_class_iou_threshold=float(rospy.get_param(
                        "~person_scan_cross_class_iou_threshold", 0.90)),
                    intra_op_num_threads=int(rospy.get_param(
                        "~person_scan_intra_op_threads", 4)),
                    inter_op_num_threads=1,
                )
                detector.warmup()
            self.person_scanner = PersonTileScanner(
                detector,
                self.cv2,
                min_red_fraction=float(rospy.get_param(
                    "~person_scan_min_red_fraction", 0.08)),
                max_box_width_px=float(rospy.get_param(
                    "~person_scan_max_box_width_px", 70.0)),
                max_box_height_px=float(rospy.get_param(
                    "~person_scan_max_box_height_px", 90.0)),
                vehicle_confidence=float(rospy.get_param(
                    "~person_scan_vehicle_confidence", 0.25)),
                vehicle_area_ratio=float(rospy.get_param(
                    "~person_scan_vehicle_area_ratio", 2.0)),
            )
        self.sources = {
            item.uav_id: _SourceRuntime(item, liveness_timeout) for item in configs
        }
        self.scheduler = FairLatestFrameScheduler(
            tuple(item.uav_id for item in configs),
            max_starvation_seconds=starvation)
        self.stop_event = threading.Event()
        self.shutdown_lock = threading.Lock()
        self.shutdown_started = False
        self.worker_lock = threading.Lock()
        self.worker_alive = False
        self.worker_error = ""
        self.remote_ready = False
        self.remote_provider = ""
        self.last_health_wall = None

        self.detection_pubs = {}
        self.debug_image_pubs = {}
        self.ready_pubs = {}
        self.status_pubs = {}
        self.subscribers = []
        for source_id, source in self.sources.items():
            config = source.config
            self.detection_pubs[source_id] = rospy.Publisher(
                config.detections_topic, Detection2DArray, queue_size=2)
            if self.publish_debug_image:
                self.debug_image_pubs[source_id] = rospy.Publisher(
                    config.debug_image_topic, CompressedImage, queue_size=1)
            self.ready_pubs[source_id] = rospy.Publisher(
                config.ready_topic, Bool, queue_size=1, latch=True)
            self.status_pubs[source_id] = rospy.Publisher(
                config.status_topic, String, queue_size=1, latch=True)
            self.ready_pubs[source_id].publish(Bool(data=False))
            self.subscribers.append(rospy.Subscriber(
                config.image_topic, Image, self._image_cb,
                callback_args=source_id, queue_size=1,
                buff_size=16 * 1024 * 1024, tcp_nodelay=True))
            self.subscribers.append(rospy.Subscriber(
                config.camera_info_topic, CameraInfo, self._camera_info_cb,
                callback_args=source_id, queue_size=1, tcp_nodelay=True))

        self.global_ready_pub = rospy.Publisher(
            rospy.get_param("~global_ready_topic", "/team/perception_remote/ready"),
            Bool, queue_size=1, latch=True)
        self.global_status_pub = rospy.Publisher(
            rospy.get_param("~global_status_topic", "/team/perception_remote/status"),
            String, queue_size=1, latch=True)
        self.global_ready_pub.publish(Bool(data=False))

        self.worker = threading.Thread(
            target=self._worker_loop, name="zhihang_remote_gpu_worker", daemon=True)
        self.worker.start()
        self.status_task = WallPeriodicTask(
            0.2, lambda: self._status_timer(None),
            name="zhihang_remote_runtime_status",
            on_error=self._wall_task_error)
        self.status_task.start()
        rospy.on_shutdown(self.shutdown)
        rospy.loginfo(
            "remote perception interface ready: server=%s aggregate=%.1fHz jpeg=%d",
            self.server_url, self.max_inference_hz, self.jpeg_quality)

    def _camera_info_cb(self, msg, source_id):
        source = self.sources[source_id]
        try:
            frame = str(msg.header.frame_id).lstrip("/")
            intrinsics = (msg.K[0], msg.K[4], msg.K[2], msg.K[5])
            if frame != source.config.expected_camera_frame:
                raise ValueError("CameraInfo frame_id disagrees with configuration")
            if msg.width <= 0 or msg.height <= 0:
                raise ValueError("camera dimensions must be positive")
            if not all(math.isfinite(float(value)) for value in intrinsics):
                raise ValueError("camera K matrix must be finite")
            if intrinsics[0] <= 0.0 or intrinsics[1] <= 0.0:
                raise ValueError("camera focal length must be positive")
        except (IndexError, TypeError, ValueError) as exc:
            source.health.set_error("invalid CameraInfo: {}".format(exc))
            return
        source.health.record_camera_info()

    def _image_cb(self, msg, source_id):
        source = self.sources[source_id]
        stamp_ns = _stamp_ns(msg.header.stamp)
        if str(msg.header.frame_id).lstrip("/") != source.config.expected_camera_frame:
            source.health.set_error("image frame_id disagrees with configuration", fatal=True)
            return
        if stamp_ns <= 0:
            source.health.set_error("image timestamp must be positive", fatal=True)
            return
        with source.lock:
            if source.last_image_stamp_ns is not None and stamp_ns <= source.last_image_stamp_ns:
                source.timestamp_regressions += 1
                source.health.set_error(
                    "image timestamp repeated or moved backwards", fatal=True)
                return
            source.last_image_stamp_ns = stamp_ns
        try:
            self.scheduler.put(source_id, msg, stamp_ns * 1e-9)
        except FairSchedulerClosed:
            return
        source.health.record_image()

    def _set_remote_ready(self, ready, provider="", error_message=""):
        with self.worker_lock:
            self.remote_ready = bool(ready)
            if provider:
                self.remote_provider = str(provider)
            if error_message:
                self.worker_error = str(error_message)
            elif ready:
                self.worker_error = ""
            self.last_health_wall = time.monotonic()
        for source in self.sources.values():
            source.health.set_detector_ready(bool(ready))
            if error_message:
                source.health.set_error(error_message)

    def _refresh_remote_health(self):
        try:
            health = self.client.health()
            if not health.ready:
                raise RemoteInferenceError("upper-host health reports not ready")
            self._set_remote_ready(True, provider=health.provider)
            return True
        except RemoteInferenceError as exc:
            self._set_remote_ready(False, error_message=str(exc))
            return False

    def _worker_loop(self):
        with self.worker_lock:
            self.worker_alive = True
        for source in self.sources.values():
            source.health.set_worker_alive(True)
        period = 1.0 / self.max_inference_hz
        next_allowed = time.monotonic()
        next_health = 0.0
        try:
            while not self.stop_event.is_set() and not rospy.is_shutdown():
                now = time.monotonic()
                if now >= next_health:
                    self._refresh_remote_health()
                    next_health = now + self.health_check_interval_sec
                with self.worker_lock:
                    remote_ready = self.remote_ready
                if not remote_ready:
                    self.stop_event.wait(min(0.2, max(0.0, next_health - time.monotonic())))
                    continue
                if self.stop_event.wait(max(0.0, next_allowed - time.monotonic())):
                    break
                try:
                    record = self.scheduler.take(timeout=0.2)
                except FairSchedulerClosed:
                    break
                if record is None:
                    continue
                source = self.sources[record.source_id]
                capture_age = rospy.Time.now().to_sec() - record.timestamp_seconds
                if capture_age > self.max_frame_age_sec:
                    with source.lock:
                        source.dropped_stale_frames += 1
                    continue
                if capture_age < -self.future_tolerance_sec:
                    with source.lock:
                        source.dropped_future_frames += 1
                    source.health.set_error("image stamp is ahead of ROS time")
                    continue
                started = time.monotonic()
                try:
                    image = self.bridge.imgmsg_to_cv2(record.value, desired_encoding="bgr8")
                except CvBridgeError as exc:
                    with source.lock:
                        source.conversion_errors += 1
                    source.health.set_error("CvBridge conversion failed: {}".format(exc))
                    continue
                ok, encoded = self.cv2.imencode(
                    ".jpg", image,
                    [int(self.cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
                if not ok:
                    with source.lock:
                        source.jpeg_errors += 1
                    source.health.set_error("JPEG encoding failed")
                    continue
                encoded_bytes = encoded.tobytes()
                try:
                    result = self.client.infer(
                        uav_id=record.source_id,
                        stamp_ns=_stamp_ns(record.value.header.stamp),
                        image_width=int(record.value.width),
                        image_height=int(record.value.height),
                        jpeg=encoded_bytes)
                except RemoteInferenceError as exc:
                    with source.lock:
                        source.remote_errors += 1
                    source.health.set_error(str(exc))
                    self._set_remote_ready(False, error_message=str(exc))
                    next_health = time.monotonic() + self.health_check_interval_sec
                    continue
                extra_detections = ()
                if self.person_scanner is not None:
                    with source.lock:
                        scan_this_frame = (
                            source.person_scan_input_frames
                            % self.person_scan_every_n_frames == 0
                        )
                        source.person_scan_input_frames += 1
                    if scan_this_frame:
                        try:
                            if self.person_scan_backend == "remote":
                                bounds = self.person_scanner.next_tile(
                                    record.source_id, image)
                                x0, y0, x1, y1 = bounds
                                tile = image[y0:y1, x0:x1]
                                tile_ok, tile_encoded = self.cv2.imencode(
                                    ".jpg", tile,
                                    [int(self.cv2.IMWRITE_JPEG_QUALITY),
                                     self.jpeg_quality])
                                if not tile_ok:
                                    raise RemoteInferenceError(
                                        "person tile JPEG encoding failed")
                                tile_result = self.client.infer(
                                    uav_id=record.source_id,
                                    stamp_ns=_stamp_ns(record.value.header.stamp),
                                    image_width=int(x1 - x0),
                                    image_height=int(y1 - y0),
                                    jpeg=tile_encoded.tobytes())
                                extra_detections, scan_stats = (
                                    self.person_scanner.filter_result(
                                        image, result.detections, tile_result,
                                        bounds))
                            else:
                                extra_detections, scan_stats = (
                                    self.person_scanner.scan(
                                        record.source_id, image,
                                        result.detections))
                        except (RemoteInferenceError, ValueError) as exc:
                            with source.lock:
                                source.person_scan_errors += 1
                            source.health.set_error(
                                "supplemental person scan failed: {}".format(exc))
                            rospy.logwarn_throttle(
                                5.0, "supplemental person scan failed for %s: %s",
                                record.source_id, exc)
                            extra_detections = ()
                            scan_stats = None
                        with source.lock:
                            source.person_scan_frames += 1
                            source.person_scan_candidates += len(extra_detections)
                            if scan_stats is not None:
                                source.person_scan_inference_ms = (
                                    scan_stats.inference_ms)
                completed_ros = rospy.Time.now().to_sec()
                frame_age_ms = max(
                    0.0, (completed_ros - record.timestamp_seconds) * 1000.0)
                if frame_age_ms > self.max_result_age_sec * 1000.0:
                    with source.lock:
                        source.dropped_stale_results += 1
                    source.health.set_error("upper-host result exceeded maximum frame age")
                    continue
                self._publish_result(
                    record.source_id, record.value, result, frame_age_ms,
                    extra_detections)
                if self.publish_debug_image:
                    self._publish_debug_image(
                        record.source_id, record.value, encoded_bytes)
                with source.lock:
                    source.last_result = result
                    source.last_frame_age_ms = frame_age_ms
                    source.last_round_trip_ms = result.round_trip_ms
                source.health.record_output()
                next_allowed = started + period
        except Exception as exc:
            message = "remote inference worker stopped: {}".format(exc)
            with self.worker_lock:
                self.worker_error = message
            for source in self.sources.values():
                source.health.set_error(message, fatal=True)
            rospy.logerr("%s", message)
        finally:
            with self.worker_lock:
                self.worker_alive = False
                self.remote_ready = False
            for source in self.sources.values():
                source.health.set_worker_alive(False)
                source.health.set_detector_ready(False)

    def _publish_result(
            self, source_id, image, result, frame_age_ms,
            extra_detections=()):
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
        for detection in tuple(result.detections) + tuple(extra_detections):
            item = Detection2D()
            item.class_id = detection.class_id
            item.class_name = detection.class_name
            item.confidence = detection.confidence
            item.x1, item.y1 = detection.x1, detection.y1
            item.x2, item.y2 = detection.x2, detection.y2
            output.detections.append(item)
        self.detection_pubs[source_id].publish(output)

    def _publish_debug_image(self, source_id, source, jpeg):
        output = CompressedImage()
        # The bytes are exactly the full-frame JPEG sent to the upper host.  The
        # copied header lets offline tools join image, detection and pose
        # without guessing timestamps.
        output.header = source.header
        output.format = "jpeg"
        output.data = jpeg
        self.debug_image_pubs[source_id].publish(output)

    @staticmethod
    def _rss_mib():
        try:
            import psutil
            return float(psutil.Process(os.getpid()).memory_info().rss) / 1024.0 ** 2
        except Exception:
            return -1.0

    def _source_payload(self, source_id, scheduler_stats):
        source = self.sources[source_id]
        health = source.health.snapshot()
        queue = next(row for row in scheduler_stats.sources if row.source_id == source_id)
        with source.lock:
            result = source.last_result
            return {
                "camera_info_age_sec": health.camera_info_age_sec,
                "conversion_errors": source.conversion_errors,
                "dropped_future_frames": source.dropped_future_frames,
                "dropped_stale_frames": source.dropped_stale_frames,
                "dropped_stale_results": source.dropped_stale_results,
                "frame_age_ms": source.last_frame_age_ms,
                "image_age_sec": health.image_age_sec,
                "inference_ms": 0.0 if result is None else result.inference_ms,
                "input_fps": health.input_fps,
                "jpeg_errors": source.jpeg_errors,
                "last_error": health.last_error,
                "output_age_sec": health.output_age_sec,
                "output_fps": health.output_fps,
                "person_scan_candidates": source.person_scan_candidates,
                "person_scan_errors": source.person_scan_errors,
                "person_scan_frames": source.person_scan_frames,
                "person_scan_input_frames": source.person_scan_input_frames,
                "person_scan_inference_ms": source.person_scan_inference_ms,
                "overwritten_frames": queue.overwritten,
                "queue_depth": queue.queue_depth,
                "ready": health.ready,
                "remote_errors": source.remote_errors,
                "round_trip_ms": source.last_round_trip_ms,
                "timestamp_regressions": source.timestamp_regressions,
                "uav_id": source_id,
            }

    def _status_timer(self, _event):
        with self.shutdown_lock:
            if self.shutdown_started:
                return
        stats = self.scheduler.stats
        payloads = {
            source_id: self._source_payload(source_id, stats)
            for source_id in sorted(self.sources)
        }
        with self.worker_lock:
            worker_alive = self.worker_alive
            remote_ready = self.remote_ready
            provider = self.remote_provider
            error = self.worker_error
        global_ready = worker_alive and remote_ready and all(
            value["ready"] for value in payloads.values())
        global_payload = {
            "aggregate_output_fps": sum(v["output_fps"] for v in payloads.values()),
            "jpeg_quality": self.jpeg_quality,
            "publish_debug_image": self.publish_debug_image,
            "last_error": error,
            "mode": "REMOTE_GPU",
            "person_scan_enabled": self.person_scan_enabled,
            "person_scan_backend": self.person_scan_backend,
            "person_scan_every_n_frames": self.person_scan_every_n_frames,
            "queue_depth": stats.queue_depth,
            "ready": global_ready,
            "remote_provider": provider,
            "remote_ready": remote_ready,
            "rss_mib": self._rss_mib(),
            "server_url": self.server_url,
            "sources": payloads,
            "worker_alive": worker_alive,
        }
        for source_id, payload in payloads.items():
            self.ready_pubs[source_id].publish(Bool(data=payload["ready"]))
            self.status_pubs[source_id].publish(
                String(data=json.dumps(payload, sort_keys=True)))
        self.global_ready_pub.publish(Bool(data=global_ready))
        self.global_status_pub.publish(
            String(data=json.dumps(global_payload, sort_keys=True)))

    def _wall_task_error(self, error):
        message = "remote runtime status task stopped: {}".format(error)
        rospy.logfatal("%s", message)
        with self.worker_lock:
            self.worker_error = message
        self.stop_event.set()
        self.scheduler.close(drop_pending=True)

    def shutdown(self):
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
        if task is not None:
            task.close(self.shutdown_join_sec)
        worker = getattr(self, "worker", None)
        if worker is not None and worker.is_alive():
            worker.join(timeout=self.shutdown_join_sec)
            if worker.is_alive():
                rospy.logerr("remote inference worker did not stop in time")


def main():
    rospy.init_node("zhihang_remote_perception_runtime")
    try:
        RemotePerceptionRuntimeNode()
    except Exception as exc:
        rospy.logfatal("remote perception initialization failed: %s", exc)
        raise
    rospy.spin()


if __name__ == "__main__":
    main()
