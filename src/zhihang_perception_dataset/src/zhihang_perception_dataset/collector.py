"""ROS/Gazebo collectors. This module is intentionally offline-only."""

import json
import math
import random
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import rospy
import yaml
from cv_bridge import CvBridge
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import GetLinkState, SetModelState, SpawnModel
from geometry_msgs.msg import Pose
from mavros_msgs.msg import ExtendedState, State
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, String

from . import MODEL_CLASSES, OFFLINE_AUTHORIZATION
from .bounds import load_bounds
from .geometry import Box2D, CameraModel, project_aabb, visible_mask_from_pair
from .models import MODEL_SPECS, clone_sdf
from .storage import DatasetWriter, atomic_write


NEGATIVE_TYPES = ("person_yellow", "suv", "ambulance")
PARK_POSITION = (0.0, 0.0, -100.0)


def quaternion_from_euler(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def pose_dict(position: Sequence[float], quaternion: Sequence[float]) -> Dict[str, List[float]]:
    return {"position": [float(v) for v in position], "quaternion": [float(v) for v in quaternion]}


def simple_rle(mask: np.ndarray) -> Dict[str, object]:
    flat = np.asarray(mask > 0, dtype=np.uint8).flatten(order="F")
    counts = []
    previous = 0
    run = 0
    for value in flat:
        value = int(value)
        if value == previous:
            run += 1
        else:
            counts.append(run)
            run = 1
            previous = value
    counts.append(run)
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


class ImageBuffer:
    def __init__(self, topic: str):
        self.bridge = CvBridge()
        self.condition = threading.Condition()
        self.image: Optional[np.ndarray] = None
        self.stamp = -1.0
        self.subscriber = rospy.Subscriber(topic, Image, self._callback, queue_size=1)

    def _callback(self, message: Image) -> None:
        image = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        with self.condition:
            self.image = np.asarray(image).copy()
            self.stamp = message.header.stamp.to_sec()
            self.condition.notify_all()

    def after(self, stamp: float, timeout: float = 20.0) -> Tuple[np.ndarray, float]:
        deadline = time.monotonic() + timeout
        with self.condition:
            while self.image is None or self.stamp <= stamp:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("camera frame timeout")
                self.condition.wait(remaining)
            return self.image.copy(), self.stamp


class GazeboClones:
    def __init__(self):
        rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=20.0)
        rospy.wait_for_service("/gazebo/set_model_state", timeout=20.0)
        self.spawn = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
        self.set_state = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
        self.names: Dict[str, str] = {}

    def ensure(self, visual_types: Sequence[str]) -> None:
        for visual_type in visual_types:
            if visual_type in self.names:
                continue
            name = "team_dataset_" + visual_type
            response = self.spawn(name, clone_sdf(name, visual_type), "", Pose(), "world")
            if not response.success and "already exists" not in response.status_message.lower():
                raise RuntimeError(f"failed to spawn {name}: {response.status_message}")
            self.names[visual_type] = name
            self.move(visual_type, PARK_POSITION, (0, 0, 0, 1))

    def move(self, visual_type: str, position: Sequence[float], quaternion: Sequence[float]) -> None:
        # This is a hard ownership boundary: collection code may only ever
        # move models it created under the team_dataset_ prefix.  In
        # particular it can never reposition an official competition target.
        model_name = self.names[visual_type]
        if not model_name.startswith("team_dataset_"):
            raise RuntimeError("refusing to move a model outside the team dataset namespace")
        state = ModelState(model_name=model_name, reference_frame="world")
        state.pose.position.x, state.pose.position.y, state.pose.position.z = position
        state.pose.orientation.x, state.pose.orientation.y = quaternion[0], quaternion[1]
        state.pose.orientation.z, state.pose.orientation.w = quaternion[2], quaternion[3]
        response = self.set_state(state)
        if not response.success:
            raise RuntimeError(f"failed to move {visual_type}: {response.status_message}")

    def park_all(self) -> None:
        for visual_type in self.names:
            try:
                self.move(visual_type, PARK_POSITION, (0, 0, 0, 1))
            except rospy.ServiceException:
                if not rospy.is_shutdown():
                    raise
                return


class ControlledCollector:
    def __init__(self):
        rospy.init_node("zhihang_controlled_dataset_collector")
        if rospy.get_param("~offline_truth_authorization", "") != OFFLINE_AUTHORIZATION:
            raise RuntimeError("offline dataset authorization token is required")
        config_path = Path(rospy.get_param("~config"))
        config = yaml.safe_load(config_path.read_text())
        self.base_seed = int(rospy.get_param("~seed", config["seed"]))
        self.rng = random.Random(self.base_seed)
        self.target_count = int(rospy.get_param("~target_count", config["controlled_target_count"]))
        self.output_root = Path(rospy.get_param("~output_root", config["output_root"]))
        self.writer = DatasetWriter(
            self.output_root,
            int(rospy.get_param("~jpeg_quality", config["jpeg_quality"])),
            float(config["minimum_free_gib"]),
        )
        camera_cfg = config["camera"]
        self.camera = CameraModel(**{key: camera_cfg[key] for key in
                                    ("width", "height", "fx", "fy", "cx", "cy", "near")})
        bounds_path = Path(rospy.get_param("~bounds"))
        self.bounds = load_bounds(bounds_path)
        self.link_name = str(camera_cfg["link_name"])
        self.sampling = config["sampling"]
        self.images = ImageBuffer(rospy.get_param("~image_topic", "/team/dataset/camera/image_raw"))
        rospy.wait_for_service("/gazebo/get_link_state", timeout=20.0)
        self.get_link = rospy.ServiceProxy("/gazebo/get_link_state", GetLinkState)
        camera_deadline = time.monotonic() + 60.0
        while time.monotonic() < camera_deadline and not rospy.is_shutdown():
            if self.get_link(self.link_name, "world").success:
                break
            rospy.rostime.wallsleep(0.25)
        else:
            raise RuntimeError(f"team capture camera link did not appear: {self.link_name}")
        self.clones = GazeboClones()
        self.clones.ensure(tuple(MODEL_CLASSES) + NEGATIVE_TYPES)
        self.preview_interval = int(rospy.get_param("~preview_interval", 100))
        self.instance_counts = {name: 0 for name in MODEL_CLASSES}
        balance_all_records = bool(rospy.get_param("~balance_all_records", False))
        self.start_index = 0
        self.existing_count = 0
        for record_path in sorted(self.writer.record_dir.glob("controlled_*.json")):
            record = json.loads(record_path.read_text())
            self.existing_count += 1
            try:
                self.start_index = max(self.start_index, int(record["sample_id"].rsplit("_", 1)[1]) + 1)
            except (KeyError, ValueError):
                continue
            for obj in record.get("objects", []):
                name = obj.get("model_name")
                if name in self.instance_counts:
                    self.instance_counts[name] += 1
        if balance_all_records:
            for record_path in sorted(self.writer.record_dir.glob("flight_*.json")):
                record = json.loads(record_path.read_text())
                for obj in record.get("objects", []):
                    name = obj.get("model_name")
                    if name in self.instance_counts:
                        self.instance_counts[name] += 1
        self.positive_scene_count = ((self.start_index // 8) * 6
                                     + min(self.start_index % 8, 6))

    def _camera_pose(self):
        response = self.get_link(self.link_name, "world")
        if not response.success:
            raise RuntimeError(response.status_message)
        p, q = response.link_state.pose.position, response.link_state.pose.orientation
        return (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)

    def _set_camera(self, position, quaternion):
        state = ModelState(model_name="team_capture_camera", reference_frame="world")
        state.pose.position.x, state.pose.position.y, state.pose.position.z = position
        state.pose.orientation.x, state.pose.orientation.y = quaternion[0], quaternion[1]
        state.pose.orientation.z, state.pose.orientation.w = quaternion[2], quaternion[3]
        response = self.clones.set_state(state)
        if not response.success:
            raise RuntimeError(response.status_message)

    def _wait_frame(self, previous_stamp: float = -1.0):
        rospy.sleep(float(self.sampling["settle_sec"]))
        # The GUI can make callbacks trail /clock substantially on this VM.
        # Waiting relative to the last captured sensor stamp is sufficient
        # because the settle interval has already elapsed in simulation time.
        return self.images.after(previous_stamp)

    def _ground_z(self, visual_type: str) -> float:
        if visual_type in self.bounds:
            return max(0.05, float(-self.bounds[visual_type][0][2] + 0.02))
        return 0.05

    def _scene(self, index: int):
        self.rng = random.Random(self.base_seed ^ (index * 0x9E3779B1))
        # Exact repeating quota: six target, one distractor and one empty scene
        # per eight independent scene seeds (75 / 12.5 / 12.5 percent).
        quota_slot = index % 8
        positive = quota_slot < 6
        negative = quota_slot == 6
        height = self.rng.uniform(float(self.sampling["height_min"]), float(self.sampling["height_max"]))
        center = (self.rng.uniform(150.0, 1250.0), self.rng.uniform(-800.0, 800.0))
        jitter = math.radians(float(self.sampling["attitude_jitter_deg"]))
        camera_q = quaternion_from_euler(
            self.rng.uniform(-jitter, jitter),
            math.pi / 2 + self.rng.uniform(-jitter, jitter),
            self.rng.uniform(-math.pi, math.pi),
        )
        self.clones.park_all()
        self._set_camera((center[0], center[1], height), camera_q)
        placed = []
        visual_types = []
        occluded_scene = False
        if positive:
            # Pick the classes with the fewest *successfully visible* labels.
            # Random tie breakers preserve scene diversity while adaptive
            # feedback compensates for occlusion and out-of-frame rejection.
            count = self.rng.randint(1, 4)
            occluded_scene = self.positive_scene_count % 4 == 0
            self.positive_scene_count += 1
            if occluded_scene:
                count = max(2, count)
            ranked = sorted(MODEL_CLASSES,
                            key=lambda name: (self.instance_counts[name], self.rng.random()))
            visual_types = ranked[:count]
        elif negative:
            visual_types = self.rng.sample(list(NEGATIVE_TYPES), self.rng.randint(1, 3))
        for ordinal, visual_type in enumerate(visual_types):
            angle = 2.0 * math.pi * ordinal / max(1, len(visual_types)) + self.rng.uniform(-0.3, 0.3)
            radius = self.rng.uniform(0.08 * height, 0.42 * height)
            if occluded_scene and ordinal == 1:
                anchor = placed[0][1]
                position = (anchor[0] + self.rng.uniform(-0.25, 0.25),
                            anchor[1] + self.rng.uniform(-0.25, 0.25),
                            self._ground_z(visual_type))
            else:
                position = (center[0] + radius * math.cos(angle), center[1] + radius * math.sin(angle),
                            self._ground_z(visual_type))
            quaternion = quaternion_from_euler(0, 0, self.rng.uniform(-math.pi, math.pi))
            self.clones.move(visual_type, position, quaternion)
            placed.append((visual_type, position, quaternion))
        foreground, foreground_stamp = self._wait_frame()
        camera_position, camera_quaternion = self._camera_pose()
        projected = []
        for visual_type, position, quaternion in placed:
            if visual_type not in MODEL_CLASSES:
                continue
            lo, hi = self.bounds[visual_type]
            box = project_aabb(self.camera, camera_position, camera_quaternion,
                               position, quaternion, lo, hi)
            if box is not None:
                projected.append((visual_type, position, quaternion, box))
        # Capture a separate paired image for every target with only that clone
        # removed.  This isolates its visible pixels even when another object
        # overlaps the amodal box.
        paired_backgrounds = {}
        pair_stamp = foreground_stamp
        for visual_type, position, quaternion, _ in projected:
            self.clones.move(visual_type, PARK_POSITION, (0, 0, 0, 1))
            paired_backgrounds[visual_type], pair_stamp = self._wait_frame(pair_stamp)
            self.clones.move(visual_type, position, quaternion)
            _, pair_stamp = self._wait_frame(pair_stamp)
        self.clones.park_all()
        objects = []
        preview = foreground.copy()
        for visual_type, position, quaternion, amodal in projected:
            background = paired_backgrounds[visual_type]
            mask, visible, visibility = visible_mask_from_pair(foreground, background, amodal)
            # A projected but visually absent object must never become an
            # amodal training label.  This also filters clones hidden by world
            # geometry or by another clone.
            if visible is None:
                continue
            label_box = visible
            objects.append({
                "model_name": visual_type,
                "model_pose": pose_dict(position, quaternion),
                "amodal_box": [amodal.xmin, amodal.ymin, amodal.xmax, amodal.ymax],
                "visible_box": None if visible is None else [visible.xmin, visible.ymin, visible.xmax, visible.ymax],
                "visibility": visibility,
                "visible_rle": simple_rle(mask) if visible is not None else None,
                "yolo_box": list(label_box.yolo(self.camera.width, self.camera.height)),
            })
            self.instance_counts[visual_type] += 1
            cv2.rectangle(preview, (int(label_box.xmin), int(label_box.ymin)),
                          (int(label_box.xmax), int(label_box.ymax)), (0, 255, 0), 2)
            cv2.putText(preview, visual_type, (int(label_box.xmin), max(15, int(label_box.ymin))),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
        sample_id = f"controlled_{index:06d}"
        record = {
            "scenario_id": sample_id,
            "source": "controlled",
            "scene_kind": "target" if positive else ("distractor" if negative else "empty"),
            "seed": self.rng.getrandbits(63),
            "occlusion_requested": occluded_scene,
            "ros_time_ns": int(foreground_stamp * 1e9),
            "camera": {
                "K": [self.camera.fx, 0, self.camera.cx, 0, self.camera.fy, self.camera.cy, 0, 0, 1],
                "pose": pose_dict(camera_position, camera_quaternion),
            },
            "objects": objects,
        }
        written = self.writer.write(sample_id, foreground, record)
        if written and (index < 20 or index % self.preview_interval == 0):
            ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                atomic_write(self.output_root / "previews" / f"{sample_id}.jpg", encoded.tobytes())
        return written, len(objects)

    def run(self):
        written = self.existing_count
        index = self.start_index
        while written < self.target_count and not rospy.is_shutdown():
            did_write, object_count = self._scene(index)
            written += int(did_write)
            index += 1
            if written % 25 == 0:
                rospy.loginfo("controlled dataset: %d/%d frames", written, self.target_count)
        self.clones.park_all()
        rospy.loginfo("controlled collection complete: %d frames", written)


class FlightCollector:
    """Passive real-camera sampler; it never publishes a flight-control command."""

    def __init__(self):
        rospy.init_node("zhihang_flight_dataset_collector")
        if rospy.get_param("~offline_truth_authorization", "") != OFFLINE_AUTHORIZATION:
            raise RuntimeError("offline dataset authorization token is required")
        config = yaml.safe_load(Path(rospy.get_param("~config")).read_text())
        self.writer = DatasetWriter(
            Path(rospy.get_param("~output_root", config["output_root"])),
            int(rospy.get_param("~jpeg_quality", config["jpeg_quality"])),
            float(rospy.get_param("~minimum_free_gib", config["minimum_free_gib"])),
        )
        self.bounds = load_bounds(Path(rospy.get_param("~bounds")))
        camera_cfg = config["camera"]
        self.camera = CameraModel(**{key: camera_cfg[key] for key in
                                    ("width", "height", "fx", "fy", "cx", "cy", "near")})
        self.images = ImageBuffer(rospy.get_param("~image_topic", "/standard_vtol_0/camera/image_raw"))
        camera_info = rospy.wait_for_message(
            rospy.get_param("~camera_info_topic", "/standard_vtol_0/camera/camera_info"),
            CameraInfo, timeout=20.0)
        if camera_info.width != self.camera.width or camera_info.height != self.camera.height:
            raise RuntimeError("flight camera resolution differs from the audited configuration")
        actual = (camera_info.K[0], camera_info.K[4], camera_info.K[2], camera_info.K[5])
        expected = (self.camera.fx, self.camera.fy, self.camera.cx, self.camera.cy)
        if any(abs(float(a) - float(b)) > 1.0 for a, b in zip(actual, expected)):
            raise RuntimeError(f"flight camera intrinsics differ: actual={actual}, expected={expected}")
        self.camera = CameraModel(camera_info.width, camera_info.height,
                                  actual[0], actual[1], actual[2], actual[3], self.camera.near)
        self.link_name = rospy.get_param("~camera_link", "standard_vtol_0::monocular_camera::link")
        self.get_link = rospy.ServiceProxy("/gazebo/get_link_state", GetLinkState)
        self.target_count = int(rospy.get_param("~target_count", 600))
        self.run_id = str(rospy.get_param("~run_id", "run0"))
        self.last_saved = -1.0
        existing_records = sorted(self.writer.record_dir.glob(f"flight_{self.run_id}_*.json"))
        self.existing_count = len(existing_records)
        self.next_index = 0
        if existing_records:
            self.next_index = max(int(path.stem.rsplit("_", 1)[1]) for path in existing_records) + 1
        self.seen_hashes = set()
        global_dedup = bool(rospy.get_param("~global_flight_dedup", True))
        hash_records = (sorted(self.writer.record_dir.glob("flight_*.json"))
                        if global_dedup else existing_records)
        for record_path in hash_records:
            sample_id = record_path.stem
            image = cv2.imread(str(self.writer.raw_images / f"{sample_id}.jpg"))
            if image is None:
                raise RuntimeError(f"existing flight image cannot be decoded: {sample_id}")
            self.seen_hashes.add(self.perceptual_hash(image))
        self.rejected_near_duplicate = 0
        self.dedup_hamming_threshold = int(rospy.get_param("~dedup_hamming_threshold", 1))
        if not 0 <= self.dedup_hamming_threshold <= 8:
            raise ValueError("dedup_hamming_threshold must be in [0, 8]")
        self.mission_started = False
        self.clone_poses = []
        self.mission_state = ""
        self.vehicle_state = None
        self.extended_state = None
        self.status_subscribers = [
            rospy.Subscriber("/team/single_uav/mission_state", String,
                             lambda message: setattr(self, "mission_state", message.data), queue_size=1),
            rospy.Subscriber("/standard_vtol_0/mavros/state", State,
                             lambda message: setattr(self, "vehicle_state", message), queue_size=1),
            rospy.Subscriber("/standard_vtol_0/mavros/extended_state", ExtendedState,
                             lambda message: setattr(self, "extended_state", message), queue_size=1),
        ]
        self.clones = GazeboClones()
        rospy.wait_for_service("/gazebo/get_link_state", timeout=20.0)
        initial = self.get_link(self.link_name, "world")
        if not initial.success:
            raise RuntimeError(initial.status_message)
        home = initial.link_state.pose.position
        self.clone_profile = str(rospy.get_param("~clone_profile", "all"))
        profiles = config.get("flight_clone_profiles", {})
        if self.clone_profile not in profiles:
            raise RuntimeError("unknown flight clone profile: {}".format(self.clone_profile))
        profile = profiles[self.clone_profile]
        if not isinstance(profile, dict) or not profile:
            raise RuntimeError("flight clone profile must be a non-empty model-to-offset mapping")
        unknown = sorted(set(profile) - set(MODEL_CLASSES))
        if unknown:
            raise RuntimeError("flight clone profile contains unknown model(s): {}".format(", ".join(unknown)))
        if len(profile) != len(set(profile)):
            raise RuntimeError("flight clone profile contains duplicate model names")
        self.clone_types = tuple(profile.keys())
        # A targeted supplement is valuable only when the intended clone is
        # actually in view.  Keep the old all-class collector capable of
        # recording negative frames, but make close-range profiles fail closed
        # against accidental empty-label collection.
        self.require_visible_targets = bool(rospy.get_param(
            "~require_visible_targets", self.clone_profile != "all"))
        self.minimum_target_pixels = float(rospy.get_param(
            "~minimum_target_pixels", 3.0 if self.clone_profile == "all" else 12.0))
        if self.minimum_target_pixels < 3.0:
            raise ValueError("minimum_target_pixels must be at least 3")
        self.clones.ensure(self.clone_types)
        rospy.on_shutdown(self.clones.park_all)
        self.layout_attempt = str(rospy.get_param("~layout_attempt", "0"))
        layout_rng = random.Random(
            f"{self.run_id}:{self.next_index}:{self.layout_attempt}:layout")
        for model_name in self.clone_types:
            offset = profile[model_name]
            if not isinstance(offset, (list, tuple)) or len(offset) != 2:
                raise RuntimeError("flight clone offset for {} must be [x, y]".format(model_name))
            position = (home.x + float(offset[0]) + layout_rng.uniform(-3.0, 3.0),
                        home.y + float(offset[1]) + layout_rng.uniform(-3.0, 3.0),
                        max(0.05, float(-self.bounds[model_name][0][2] + 0.02)))
            quaternion = quaternion_from_euler(0.0, 0.0, self.run_yaw(model_name))
            self.clones.move(model_name, position, quaternion)
            self.clone_poses.append((model_name, position, quaternion))
        self.clone_link_names = {
            model_name: self.clones.names[model_name] + "::link"
            for model_name in self.clone_types
        }
        self.ready_publisher = rospy.Publisher("/team/dataset/flight_collector_ready", Bool,
                                               queue_size=1, latch=True)
        self.ready_publisher.publish(Bool(data=True))

    def run_yaw(self, model_name: str) -> float:
        """Stable per-run yaw without relying on Python's randomized hash()."""
        seed_text = self.run_id + model_name + self.layout_attempt
        seed = sum(ord(value) for value in seed_text) + self.next_index * 1009
        return random.Random(seed).uniform(-math.pi, math.pi)

    @staticmethod
    def perceptual_hash(image: np.ndarray) -> int:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        reduced = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        bits = (reduced[:, 1:] > reduced[:, :-1]).reshape(-1)
        value = 0
        for bit in bits:
            value = (value << 1) | int(bit)
        return value

    @staticmethod
    def hash_distance(left: int, right: int) -> int:
        return bin(left ^ right).count("1")

    def _check_mission_terminal(self, written: int) -> None:
        active = {"PRESTREAM", "SET_OFFBOARD", "ARMING", "ARM_ACK_HOLD", "TAKEOFF", "MISSION",
                  "RETURNING", "LANDING", "LANDED_WAIT", "DISARMING"}
        if self.mission_state in active:
            self.mission_started = True
        if not self.mission_started:
            return
        if self.mission_state in {"ABORTED", "FAILSAFE_LATCHED", "EMERGENCY_LAND"}:
            raise RuntimeError(f"flight mission failed in state {self.mission_state}")
        if self.mission_state == "COMPLETE" and written < self.target_count:
            raise RuntimeError(
                f"INSUFFICIENT_UNIQUE_FRAMES: {written}/{self.target_count}; "
                f"near_duplicate_rejections={self.rejected_near_duplicate}")

    def run(self):
        written = self.existing_count
        rospy.loginfo("flight collection resumed: run=%s existing=%d target=%d unique_hashes=%d",
                      self.run_id, written, self.target_count, len(self.seen_hashes))
        while written < self.target_count and not rospy.is_shutdown():
            image, stamp = self.images.after(self.last_saved)
            if stamp - self.last_saved < 0.2:
                continue
            self.last_saved = stamp
            self._check_mission_terminal(written)
            image_hash = self.perceptual_hash(image)
            if any(self.hash_distance(image_hash, previous) <= self.dedup_hamming_threshold
                   for previous in self.seen_hashes):
                self.rejected_near_duplicate += 1
                if self.rejected_near_duplicate % 100 == 0:
                    rospy.loginfo("flight dedup: accepted=%d rejected=%d state=%s",
                                  written, self.rejected_near_duplicate, self.mission_state)
                continue
            response = self.get_link(self.link_name, "world")
            if not response.success:
                continue
            p, q = response.link_state.pose.position, response.link_state.pose.orientation
            camera_position = (p.x, p.y, p.z)
            camera_quaternion = (q.x, q.y, q.z, q.w)
            objects = []
            # Motion profiles may reposition team-owned clones while the UAV
            # is flying. Read only their link poses at this exact image stamp;
            # never use /gazebo/model_states or any official target state.
            for model_name in self.clone_types:
                link = self.get_link(self.clone_link_names[model_name], "world")
                if not link.success:
                    continue
                p, q = link.link_state.pose.position, link.link_state.pose.orientation
                position = (p.x, p.y, p.z)
                quaternion = (q.x, q.y, q.z, q.w)
                lo, hi = self.bounds[model_name]
                box = project_aabb(self.camera, camera_position, camera_quaternion,
                                   position, quaternion, lo, hi)
                if (box is None
                        or min(box.width, box.height) < self.minimum_target_pixels):
                    continue
                objects.append({
                    "model_name": model_name,
                    "model_pose": pose_dict(position, quaternion),
                    "amodal_box": [box.xmin, box.ymin, box.xmax, box.ymax],
                    "visible_box": [box.xmin, box.ymin, box.xmax, box.ymax],
                    "visibility": None,
                    "visible_rle": None,
                    "yolo_box": list(box.yolo(self.camera.width, self.camera.height)),
                })
            if self.require_visible_targets and not objects:
                continue
            sample_id = f"flight_{self.run_id}_{self.next_index:06d}"
            record = {
                "scenario_id": f"flight_{self.run_id}", "source": "flight",
                "clone_profile": self.clone_profile,
                "require_visible_targets": self.require_visible_targets,
                "minimum_target_pixels": self.minimum_target_pixels,
                "ros_time_ns": int(stamp * 1e9),
                "camera": {"K": [self.camera.fx, 0, self.camera.cx, 0, self.camera.fy,
                                   self.camera.cy, 0, 0, 1],
                           "pose": pose_dict(camera_position, camera_quaternion)},
                "objects": objects,
                "annotation_status": "team_clone_geometry_amodal",
            }
            did_write = self.writer.write(sample_id, image, record)
            written += int(did_write)
            if did_write:
                self.next_index += 1
                self.seen_hashes.add(image_hash)
                if written % 25 == 0 or written == self.target_count:
                    rospy.loginfo("flight dataset: run=%s %d/%d rejected=%d state=%s",
                                  self.run_id, written, self.target_count,
                                  self.rejected_near_duplicate, self.mission_state)
                if written <= self.existing_count + 10 or written % 25 == 0:
                    preview = image.copy()
                    for obj in objects:
                        x0, y0, x1, y1 = map(int, obj["visible_box"])
                        cv2.rectangle(preview, (x0, y0), (x1, y1), (0, 255, 0), 2)
                        cv2.putText(preview, obj["model_name"], (x0, max(15, y0)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
                    ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ok:
                        atomic_write(self.writer.root / "previews" / f"{sample_id}.jpg",
                                     encoded.tobytes())
        deadline = time.monotonic() + float(rospy.get_param("~terminal_timeout", 300.0))
        while not rospy.is_shutdown() and time.monotonic() < deadline:
            terminal = (self.mission_state == "COMPLETE" and self.vehicle_state is not None
                        and not self.vehicle_state.armed and self.extended_state is not None
                        and self.extended_state.landed_state == ExtendedState.LANDED_STATE_ON_GROUND)
            if terminal:
                break
            rospy.rostime.wallsleep(0.25)
        else:
            raise RuntimeError("flight run did not finish as COMPLETE + disarmed + ON_GROUND")
        completion_marker = str(rospy.get_param("~completion_marker", ""))
        if completion_marker:
            payload = {"run_id": self.run_id, "target_count": self.target_count,
                       "written": written, "mission_state": self.mission_state,
                       "armed": bool(self.vehicle_state.armed),
                       "landed_state": int(self.extended_state.landed_state),
                       "near_duplicate_rejections": self.rejected_near_duplicate}
            atomic_write(Path(completion_marker),
                         (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8"))
        # A completed collector should leave no visible team clone behind when
        # an operator keeps Gazebo open for inspection or a subsequent run.
        self.clones.park_all()
        rospy.loginfo("flight collection complete: %d frames", written)
