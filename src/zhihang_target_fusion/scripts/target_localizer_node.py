#!/usr/bin/env python3
"""Fail-closed timestamp-aligned 2D detection to world-ENU observations."""

import json
import math
import threading
import time
from typing import Optional

import rospy
from geometry_msgs.msg import PoseStamped, TransformStamped
from mavros_msgs.msg import ExtendedState, State
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Bool, Header, String
from zhihang_perception_msgs.msg import (
    Detection2DArray,
    WorldObservation,
    WorldObservationArray,
)
from zhihang_runtime_common import WallPeriodicTask

from zhihang_target_fusion.frame_transform import PoseFrameCalibrator
from zhihang_target_fusion.geometry import (
    CameraIntrinsics,
    CameraMount,
    apparent_box_diagonal_m,
    pixel_to_ground,
)
from zhihang_target_fusion.pose_buffer import PoseBuffer, TimedPose
from zhihang_target_fusion.observation_gate import ObservationGate
from zhihang_target_fusion.semantics import MODEL_CLASSES, validate_class


def _stamp_ns(stamp) -> int:
    return int(stamp.secs) * 1_000_000_000 + int(stamp.nsecs)


def _finite_vector_param(name, default, length):
    values = rospy.get_param(name, default)
    if not isinstance(values, list) or len(values) != length:
        raise ValueError("{} must be a list of length {}".format(name, length))
    result = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in result):
        raise ValueError("{} must contain finite values".format(name))
    return result


def _normalized_frame(value: str) -> str:
    return str(value).lstrip("/")


class TargetLocalizerNode:
    def __init__(self):
        self.uav_id = str(rospy.get_param("~uav_id", "uav0"))
        self.world_frame = str(rospy.get_param("~world_frame", "map"))
        self.expected_camera_frame = _normalized_frame(
            rospy.get_param("~expected_camera_frame", "camera_link"))
        self.expected_pose_frame = _normalized_frame(
            rospy.get_param("~expected_pose_frame", "map"))
        self.expected_model_sha256 = str(rospy.get_param("~expected_model_sha256"))
        if len(self.expected_model_sha256) != 64:
            raise ValueError("expected_model_sha256 must be a 64-character digest")
        self.ground_z = float(rospy.get_param("~ground_z", 0.0))
        self.maximum_ground_range_m = float(rospy.get_param(
            "~maximum_ground_range_m", 90.0))
        raw_ranges = rospy.get_param("~maximum_ground_range_by_class_m", {})
        if not isinstance(raw_ranges, dict):
            raise ValueError(
                "maximum_ground_range_by_class_m must be a class-name mapping")
        unknown_ranges = sorted(set(raw_ranges) - set(MODEL_CLASSES))
        if unknown_ranges:
            raise ValueError(
                "maximum_ground_range_by_class_m has unknown classes: {}".format(
                    ", ".join(unknown_ranges)))
        self.maximum_ground_range_by_class_m = {}
        for class_name in MODEL_CLASSES:
            value = float(raw_ranges.get(class_name, self.maximum_ground_range_m))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    "maximum_ground_range_by_class_m values must be positive and finite")
            self.maximum_ground_range_by_class_m[class_name] = value
        raw_offsets = rospy.get_param("~localization_pixel_offset_by_class", {})
        if not isinstance(raw_offsets, dict) or set(raw_offsets) - set(MODEL_CLASSES):
            raise ValueError("localization_pixel_offset_by_class contains unknown classes")
        self.localization_pixel_offset_by_class = {}
        for class_name in MODEL_CLASSES:
            values = raw_offsets.get(class_name, [0.0, 0.0])
            if not isinstance(values, list) or len(values) != 2:
                raise ValueError("localization pixel offsets must contain dx and dy")
            offset = tuple(float(value) for value in values)
            if not all(math.isfinite(value) for value in offset):
                raise ValueError("localization pixel offsets must be finite")
            self.localization_pixel_offset_by_class[class_name] = offset
        self.minimum_downward_component = float(rospy.get_param(
            "~minimum_downward_component", 0.20))
        self.observation_gate = ObservationGate(
            world_bounds_xy=rospy.get_param(
                "~search_bounds_xy", [-25.0, 2025.0, -1025.0, 1025.0]),
            maximum_speed_by_class_mps=rospy.get_param(
                "~dynamic_maximum_speed_by_class_mps",
                {"suv_camo": 1.5, "person_red": 1.5}),
            jump_slack_m=float(rospy.get_param("~dynamic_jump_slack_m", 12.0)),
            reset_after_sec=float(rospy.get_param("~dynamic_jump_reset_sec", 30.0)),
        )
        self.max_pose_gap_ns = int(float(rospy.get_param("~max_pose_gap_sec", 0.10)) * 1e9)
        self.pose_wait_wall_sec = float(rospy.get_param("~pose_wait_wall_sec", 0.05))
        self.sync_liveness_sec = float(rospy.get_param("~sync_liveness_sec", 2.0))
        buffer_ns = int(float(rospy.get_param("~pose_buffer_sec", 10.0)) * 1e9)
        self.pixel_sigma = float(rospy.get_param("~pixel_sigma", 2.0))
        self.base_sigma_m = float(rospy.get_param("~base_sigma_m", 0.75))
        raw_heights = rospy.get_param("~target_center_height_m", {})
        if not isinstance(raw_heights, dict):
            raise ValueError("target_center_height_m must be a class-name mapping")
        unknown_heights = sorted(set(raw_heights) - set(MODEL_CLASSES))
        if unknown_heights:
            raise ValueError("target_center_height_m has unknown classes: {}".format(
                ", ".join(unknown_heights)))
        self.target_center_height_m = {}
        for class_name in MODEL_CLASSES:
            value = float(raw_heights.get(class_name, 0.0))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    "target_center_height_m values must be finite and non-negative")
            self.target_center_height_m[class_name] = value
        raw_extents = rospy.get_param("~target_max_apparent_diagonal_m", {})
        if not isinstance(raw_extents, dict):
            raise ValueError(
                "target_max_apparent_diagonal_m must be a class-name mapping")
        unknown_extents = sorted(set(raw_extents) - set(MODEL_CLASSES))
        if unknown_extents:
            raise ValueError(
                "target_max_apparent_diagonal_m has unknown classes: {}".format(
                    ", ".join(unknown_extents)))
        self.target_max_apparent_diagonal_m = {}
        for class_name in MODEL_CLASSES:
            value = float(raw_extents.get(class_name, float("inf")))
            if value <= 0.0 or math.isnan(value):
                raise ValueError(
                    "target_max_apparent_diagonal_m values must be positive")
            self.target_max_apparent_diagonal_m[class_name] = value
        scalars = (
            self.ground_z, self.maximum_ground_range_m,
            self.pixel_sigma, self.base_sigma_m,
            self.pose_wait_wall_sec, self.sync_liveness_sec)
        if not all(math.isfinite(value) for value in scalars):
            raise ValueError("localization scalar parameters must be finite")
        if self.pose_wait_wall_sec < 0.0 or self.sync_liveness_sec <= 0.0:
            raise ValueError("pose wait and sync liveness parameters are invalid")
        if self.maximum_ground_range_m <= 0.0:
            raise ValueError("maximum_ground_range_m must be positive")
        self.mount = CameraMount(
            _finite_vector_param("~camera_mount_xyz", [0.0, 0.0, -0.03], 3),
            _finite_vector_param("~camera_mount_rpy", [0.0, 1.5707963, 0.0], 3),
        )

        self.enable_calibration = bool(rospy.get_param(
            "~enable_world_from_local_calibration", True))
        self.require_grounded_calibration = bool(rospy.get_param(
            "~require_disarmed_ground_calibration", True))
        self.calibration_state_timeout_sec = float(rospy.get_param(
            "~calibration_state_timeout_sec", 2.5))
        if (
            not math.isfinite(self.calibration_state_timeout_sec)
            or self.calibration_state_timeout_sec <= 0.0
        ):
            raise ValueError("calibration_state_timeout_sec must be positive")
        self.calibrator = None
        if self.enable_calibration:
            rotate_position_axes = rospy.get_param(
                "~rotate_position_axes", False)
            if type(rotate_position_axes) is not bool:
                raise ValueError("rotate_position_axes must be boolean")
            self.calibrator = PoseFrameCalibrator(
                _finite_vector_param("~world_spawn_position", [2.3, 8.0, 0.0], 3),
                _finite_vector_param("~world_spawn_rpy", [0.0, 0.0, 0.0], 3),
                sample_count=int(rospy.get_param("~calibration_samples", 20)),
                max_position_spread_m=float(rospy.get_param(
                    "~calibration_max_position_spread_m", 0.5)),
                max_orientation_spread_deg=float(rospy.get_param(
                    "~calibration_max_orientation_spread_deg", 10.0)),
                # ``local_position/pose`` orientation describes the vehicle
                # body, not a tilt between the two ENU coordinate frames.
                # Navigation consumes this latched transform over a 2 km route,
                # so its roll and pitch must remain exactly zero.
                yaw_only=True,
                # Both map and MAVROS local_position are ENU.  The resting
                # body yaw is an estimator heading offset, not a rotation of
                # the position axes.  Correct camera/body orientation without
                # rotating the coverage plan and every localized target.
                rotate_position_axes=rotate_position_axes,
            )

        self.lock = threading.Lock()
        self.shutdown_lock = threading.Lock()
        self.shutdown_started = False
        self.fatal_task_error = False
        self.pose_condition = threading.Condition(self.lock)
        self.poses = PoseBuffer(buffer_ns)
        self.intrinsics: Optional[CameraIntrinsics] = None
        self.calibration_failed = False
        self.vehicle_state = None
        self.extended_state = None
        self.last_vehicle_state_wall = None
        self.last_extended_state_wall = None
        self.transform_published = False
        self.localized = 0
        self.rejected_no_pose = 0
        self.rejected_apparent_size = 0
        self.rejected_geometry = 0
        self.rejected_observation_gate = 0
        self.rejected_contract = 0
        self.aligned_frames = 0
        self.published_batches = 0
        self.last_pose_match_gap_ms = None
        self.last_world_pose_position = None
        self.last_detection_wall = None
        self.last_aligned_wall = None
        self.last_error = ""

        detections_topic = rospy.get_param(
            "~detections_topic", "/team/perception/uav0/detections")
        camera_info_topic = rospy.get_param(
            "~camera_info_topic", "/standard_vtol_0/camera/camera_info")
        pose_topic = rospy.get_param(
            "~pose_topic", "/standard_vtol_0/mavros/local_position/pose")
        observations_topic = rospy.get_param(
            "~observations_topic", "/team/localization/uav0/observations")
        observation_batches_topic = rospy.get_param(
            "~observation_batches_topic",
            "/team/localization/uav0/observation_batches")
        status_topic = rospy.get_param(
            "~status_topic", "/team/localization/uav0/status")
        ready_topic = rospy.get_param(
            "~ready_topic", "/team/localization/uav0/ready")
        transform_topic = rospy.get_param(
            "~transform_topic", "/team/localization/uav0/world_from_local")
        state_topic = rospy.get_param(
            "~state_topic", "/standard_vtol_0/mavros/state")
        extended_state_topic = rospy.get_param(
            "~extended_state_topic", "/standard_vtol_0/mavros/extended_state")
        self.local_frame = str(rospy.get_param("~local_frame", self.uav_id + "_local_enu"))

        self.observation_pub = rospy.Publisher(
            observations_topic, WorldObservation, queue_size=20)
        self.batch_pub = rospy.Publisher(
            observation_batches_topic, WorldObservationArray, queue_size=2)
        self.status_pub = rospy.Publisher(
            status_topic, String, queue_size=1, latch=True)
        self.ready_pub = rospy.Publisher(
            ready_topic, Bool, queue_size=1, latch=True)
        self.transform_pub = rospy.Publisher(
            transform_topic, TransformStamped, queue_size=1, latch=True)
        self.ready_pub.publish(Bool(data=False))
        rospy.Subscriber(
            camera_info_topic, CameraInfo, self._camera_info_cb, queue_size=1,
            tcp_nodelay=True)
        rospy.Subscriber(
            pose_topic, PoseStamped, self._pose_cb, queue_size=100,
            tcp_nodelay=True)
        rospy.Subscriber(
            detections_topic, Detection2DArray, self._detections_cb, queue_size=1,
            tcp_nodelay=True)
        if self.enable_calibration and self.require_grounded_calibration:
            rospy.Subscriber(
                state_topic, State, self._state_cb, queue_size=1, tcp_nodelay=True)
            rospy.Subscriber(
                extended_state_topic,
                ExtendedState,
                self._extended_state_cb,
                queue_size=1,
                tcp_nodelay=True,
            )
        self.status_task = WallPeriodicTask(
            0.5,
            lambda: self._status_timer(None),
            name="zhihang_localizer_status_{}".format(self.uav_id),
            on_error=self._wall_task_error,
        )
        self.status_task.start()
        rospy.on_shutdown(self.shutdown)

    @property
    def calibration_ready(self) -> bool:
        return not self.enable_calibration or (
            self.calibrator is not None and self.calibrator.ready)

    def _world_header(self, source) -> Header:
        output = Header()
        output.seq = source.seq
        output.stamp = source.stamp
        output.frame_id = self.world_frame
        return output

    def _camera_info_cb(self, msg: CameraInfo) -> None:
        if _normalized_frame(msg.header.frame_id) != self.expected_camera_frame:
            self.last_error = "CameraInfo frame_id disagrees with configuration"
            return
        try:
            candidate = CameraIntrinsics(
                float(msg.K[0]), float(msg.K[4]), float(msg.K[2]), float(msg.K[5]),
                int(msg.width), int(msg.height),
            )
        except (ValueError, IndexError) as exc:
            self.last_error = "invalid CameraInfo: {}".format(exc)
            return
        with self.lock:
            self.intrinsics = candidate

    def _state_cb(self, msg: State) -> None:
        with self.lock:
            self.vehicle_state = msg
            self.last_vehicle_state_wall = time.monotonic()

    def _extended_state_cb(self, msg: ExtendedState) -> None:
        with self.lock:
            self.extended_state = msg
            self.last_extended_state_wall = time.monotonic()

    def _calibration_gate_ready(self, now: Optional[float] = None) -> bool:
        if not self.enable_calibration or not self.require_grounded_calibration:
            return True
        now = time.monotonic() if now is None else now
        with self.lock:
            state = self.vehicle_state
            extended = self.extended_state
            state_age = (
                float("inf")
                if self.last_vehicle_state_wall is None
                else max(0.0, now - self.last_vehicle_state_wall)
            )
            extended_age = (
                float("inf")
                if self.last_extended_state_wall is None
                else max(0.0, now - self.last_extended_state_wall)
            )
        return (
            state is not None
            and extended is not None
            and state_age <= self.calibration_state_timeout_sec
            and extended_age <= self.calibration_state_timeout_sec
            and bool(state.connected)
            and not bool(state.armed)
            and extended.landed_state == ExtendedState.LANDED_STATE_ON_GROUND
        )

    def _publish_transform(self, stamp) -> None:
        if (
            self.transform_published
            or self.calibrator is None
            or not self.calibrator.ready
        ):
            return
        translation = self.calibrator.world_from_local_translation
        quaternion = self.calibrator.world_from_local_quaternion
        if translation is None or quaternion is None:
            return
        output = TransformStamped()
        output.header.stamp = stamp
        output.header.frame_id = self.world_frame
        output.child_frame_id = self.local_frame
        output.transform.translation.x = translation[0]
        output.transform.translation.y = translation[1]
        output.transform.translation.z = translation[2]
        output.transform.rotation.x = quaternion[0]
        output.transform.rotation.y = quaternion[1]
        output.transform.rotation.z = quaternion[2]
        output.transform.rotation.w = quaternion[3]
        self.transform_pub.publish(output)
        self.transform_published = True

    def _pose_cb(self, msg: PoseStamped) -> None:
        if _normalized_frame(msg.header.frame_id) != self.expected_pose_frame:
            self.last_error = "pose frame_id disagrees with configuration"
            return
        p, q = msg.pose.position, msg.pose.orientation
        try:
            local_pose = TimedPose.create(
                _stamp_ns(msg.header.stamp),
                (p.x, p.y, p.z),
                (q.x, q.y, q.z, q.w),
            )
            if self.enable_calibration:
                if self.calibration_failed:
                    return
                if not self.calibrator.ready and not self._calibration_gate_ready():
                    if self.calibrator.samples_collected:
                        self.calibrator.reset()
                    self.last_error = (
                        "world calibration requires fresh connected, disarmed, ON_GROUND state"
                    )
                    return
                pose = self.calibrator.add(local_pose)
            else:
                pose = local_pose
        except (TypeError, ValueError) as exc:
            self.calibration_failed = self.enable_calibration
            self.last_error = "invalid/calibration pose: {}".format(exc)
            return
        if pose is None:
            return
        if self.enable_calibration:
            self._publish_transform(msg.header.stamp)
        with self.pose_condition:
            self.poses.add(pose)
            self.last_world_pose_position = tuple(pose.position)
            self.pose_condition.notify_all()

    def _input_contract_error(self, msg: Detection2DArray, intrinsics) -> Optional[str]:
        if msg.uav_id != self.uav_id:
            return "detection uav_id disagrees with localizer"
        if msg.model_sha256 != self.expected_model_sha256:
            return "detection model SHA256 is not approved"
        if _normalized_frame(msg.header.frame_id) != self.expected_camera_frame:
            return "detection frame_id disagrees with camera frame"
        if intrinsics is None:
            return "CameraInfo unavailable"
        if (int(msg.image_width), int(msg.image_height)) != (
                intrinsics.width, intrinsics.height):
            return "detection image dimensions disagree with CameraInfo"
        if not self.calibration_ready:
            return "world-from-local calibration is not ready"
        return None

    def _detections_cb(self, msg: Detection2DArray) -> None:
        with self.shutdown_lock:
            if self.shutdown_started or self.fatal_task_error:
                return
        received_wall = time.monotonic()
        self.last_detection_wall = received_wall
        stamp_ns = _stamp_ns(msg.header.stamp)
        if stamp_ns <= 0:
            self.rejected_contract += 1
            self.last_error = "detection timestamp must be positive"
            self._publish_batch(msg, (), len(msg.detections), False, None)
            return

        deadline = time.monotonic() + self.pose_wait_wall_sec
        with self.pose_condition:
            intrinsics = self.intrinsics
            contract_error = self._input_contract_error(msg, intrinsics)
            match = None
            while contract_error is None:
                match = self.poses.interpolate_with_quality(
                    stamp_ns, self.max_pose_gap_ns)
                if match is not None or time.monotonic() >= deadline:
                    break
                self.pose_condition.wait(max(0.0, deadline - time.monotonic()))
        if contract_error is not None:
            self.rejected_contract += 1
            self.last_error = contract_error
            self._publish_batch(msg, (), len(msg.detections), False, None)
            return
        if match is None:
            self.rejected_no_pose += len(msg.detections)
            self.last_error = "no timestamp-bracketing pose"
            self._publish_batch(msg, (), len(msg.detections), False, None)
            return

        pose_gap_ms = float(match.max_bracket_gap_ns) / 1e6
        self.last_pose_match_gap_ms = pose_gap_ms
        self.last_aligned_wall = time.monotonic()
        self.aligned_frames += 1
        if not msg.detections:
            self.last_error = ""
            self._publish_batch(msg, (), 0, True, pose_gap_ms)
            return

        now_ns = _stamp_ns(rospy.Time.now())
        age_ms = max(0.0, float(now_ns - stamp_ns) / 1e6)
        observations = []
        rejected = 0
        for detection in msg.detections:
            try:
                validate_class(int(detection.class_id), str(detection.class_name))
                class_name = str(detection.class_name)
                pixel_offset = self.localization_pixel_offset_by_class[class_name]
                result = pixel_to_ground(
                    ((float(detection.x1) + float(detection.x2)) * 0.5
                     + pixel_offset[0],
                     (float(detection.y1) + float(detection.y2)) * 0.5
                     + pixel_offset[1]),
                    intrinsics,
                    match.pose,
                    self.mount,
                    ground_z=self.ground_z,
                    pixel_sigma=self.pixel_sigma,
                    base_sigma_m=self.base_sigma_m,
                    target_center_height_m=self.target_center_height_m[class_name],
                    minimum_downward_component=self.minimum_downward_component,
                    maximum_ground_range_m=(
                        self.maximum_ground_range_by_class_m[class_name]),
                )
                apparent_diagonal = apparent_box_diagonal_m(
                    (float(detection.x1), float(detection.y1),
                     float(detection.x2), float(detection.y2)),
                    intrinsics,
                    result.ray_distance_m,
                )
                if apparent_diagonal > self.target_max_apparent_diagonal_m[class_name]:
                    self.rejected_apparent_size += 1
                    raise ValueError(
                        "detection box implies an implausibly large target")
                gate = self.observation_gate.evaluate(
                    stamp_ns, int(detection.class_id), class_name,
                    result.position_enu[:2])
                if not gate.accepted:
                    self.rejected_observation_gate += 1
                    raise ValueError(gate.reason)
            except ValueError as exc:
                self.rejected_geometry += 1
                rejected += 1
                self.last_error = str(exc)
                continue
            output = WorldObservation()
            output.header = self._world_header(msg.header)
            output.uav_id = self.uav_id
            output.class_id = detection.class_id
            output.class_name = detection.class_name
            output.confidence = detection.confidence
            output.position_enu.x, output.position_enu.y, output.position_enu.z = (
                result.position_enu)
            output.covariance_xy = list(result.covariance_xy)
            output.localization_age_ms = age_ms
            self.observation_pub.publish(output)
            observations.append(output)
            self.localized += 1
            self.last_error = ""
        self._publish_batch(msg, observations, rejected, True, pose_gap_ms)

    def _publish_batch(self, source: Detection2DArray, observations, rejected: int,
                       sync_valid: bool, pose_gap_ms: Optional[float]) -> None:
        output = WorldObservationArray()
        output.header = self._world_header(source.header)
        output.uav_id = self.uav_id
        output.input_detection_count = len(source.detections)
        output.rejected_count = int(rejected)
        output.sync_valid = bool(sync_valid)
        output.pose_match_gap_ms = -1.0 if pose_gap_ms is None else float(pose_gap_ms)
        output.observations = list(observations)
        self.batch_pub.publish(output)
        self.published_batches += 1

        # The periodic status timer follows ROS simulation time.  Under a low
        # GUI real-time factor its wall-clock interval can exceed the pipeline
        # freshness bound even while batches are flowing.  Tie the lightweight
        # readiness heartbeat to each actual localization batch as well.
        _, _, _, _, sync_ready = self._sync_health(time.monotonic())
        with self.shutdown_lock:
            if not self.shutdown_started and not self.fatal_task_error:
                self.ready_pub.publish(Bool(data=sync_ready))

    def _sync_health(self, now: float):
        with self.lock:
            pose_count = len(self.poses)
            camera_ready = self.intrinsics is not None
        detection_age = (
            None if self.last_detection_wall is None
            else max(0.0, now - self.last_detection_wall))
        aligned_age = (
            None if self.last_aligned_wall is None
            else max(0.0, now - self.last_aligned_wall))
        sync_ready = (
            camera_ready
            and self.calibration_ready
            and not self.calibration_failed
            and detection_age is not None
            and aligned_age is not None
            and detection_age <= self.sync_liveness_sec
            and aligned_age <= self.sync_liveness_sec)
        return pose_count, camera_ready, detection_age, aligned_age, sync_ready

    def _status_timer(self, _event) -> None:
        with self.shutdown_lock:
            if self.shutdown_started or self.fatal_task_error:
                return
        now = time.monotonic()
        pose_count, camera_ready, detection_age, aligned_age, sync_ready = (
            self._sync_health(now)
        )
        calibration_samples = 0 if self.calibrator is None else self.calibrator.samples_collected
        local_origin = None if self.calibrator is None else self.calibrator.local_origin_position
        frame_rotation = (
            None if self.calibrator is None
            else self.calibrator.world_from_local_quaternion)
        payload = {
            "aligned_frames": self.aligned_frames,
            "calibration_failed": self.calibration_failed,
            "calibration_ready": self.calibration_ready,
            "calibration_samples": calibration_samples,
            "calibration_gate_ready": self._calibration_gate_ready(now),
            "local_origin_position": local_origin,
            "world_from_local_quaternion": frame_rotation,
            "camera_ready": camera_ready,
            "last_aligned_age_sec": aligned_age,
            "last_detection_age_sec": detection_age,
            "last_error": self.last_error,
            "last_pose_match_gap_ms": self.last_pose_match_gap_ms,
            "last_world_pose_position": self.last_world_pose_position,
            "localized": self.localized,
            "pose_buffer_size": pose_count,
            "published_batches": self.published_batches,
            "rejected_apparent_size": self.rejected_apparent_size,
            "rejected_contract": self.rejected_contract,
            "rejected_geometry": self.rejected_geometry,
            "rejected_no_pose": self.rejected_no_pose,
            "rejected_observation_gate": self.rejected_observation_gate,
            "sync_ready": sync_ready,
            "uav_id": self.uav_id,
            "world_frame": self.world_frame,
        }
        with self.shutdown_lock:
            if self.shutdown_started or self.fatal_task_error:
                return
            self.ready_pub.publish(Bool(data=sync_ready))
            self.status_pub.publish(String(data=json.dumps(payload, sort_keys=True)))

    def _wall_task_error(self, error: BaseException) -> None:
        rospy.logfatal("localizer wall-clock status task stopped: %s", error)
        self.calibration_failed = True
        self.last_error = "wall-clock status task stopped: {}".format(error)
        with self.shutdown_lock:
            self.fatal_task_error = True
            if not self.shutdown_started:
                self.ready_pub.publish(Bool(data=False))

    def shutdown(self) -> None:
        with self.shutdown_lock:
            if self.shutdown_started:
                return
            self.shutdown_started = True
            self.ready_pub.publish(Bool(data=False))
        task = getattr(self, "status_task", None)
        if task is not None:
            task.request_stop()
            if not task.close(2.0):
                rospy.logerr("localizer wall-clock status task did not stop")
        self.ready_pub.publish(Bool(data=False))


def main():
    rospy.init_node("zhihang_target_localizer")
    TargetLocalizerNode()
    rospy.spin()


if __name__ == "__main__":
    main()
