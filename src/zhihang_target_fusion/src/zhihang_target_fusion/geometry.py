"""Camera-ray to ENU ground-plane localization without simulator truth."""

from dataclasses import dataclass
from math import acos, cos, sin, tan
from typing import Sequence, Tuple

import numpy as np

from .pose_buffer import TimedPose, normalize_quaternion


def quaternion_matrix(quaternion_xyzw: Sequence[float]) -> np.ndarray:
    x, y, z, w = normalize_quaternion(quaternion_xyzw)
    return np.asarray([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    if not np.all(np.isfinite([roll, pitch, yaw])):
        raise ValueError("mount RPY must be finite")
    cr, sr = cos(roll), sin(roll)
    cp, sp = cos(pitch), sin(pitch)
    cy, sy = cos(yaw), sin(yaw)
    rx = np.asarray([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.asarray([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.asarray([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def __post_init__(self):
        if not np.all(np.isfinite([self.fx, self.fy, self.cx, self.cy])):
            raise ValueError("camera intrinsics must be finite")
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError("camera focal lengths must be positive")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera dimensions must be positive")


@dataclass(frozen=True)
class CameraMount:
    translation_body: Tuple[float, float, float] = (0.0, 0.0, -0.03)
    rpy_body_from_link: Tuple[float, float, float] = (0.0, 1.5707963, 0.0)

    def __post_init__(self):
        if len(self.translation_body) != 3 or len(self.rpy_body_from_link) != 3:
            raise ValueError("camera mount vectors must contain three values")
        if not np.all(np.isfinite(self.translation_body + self.rpy_body_from_link)):
            raise ValueError("camera mount values must be finite")


@dataclass(frozen=True)
class LocalizationResult:
    position_enu: Tuple[float, float, float]
    covariance_xy: Tuple[float, float, float, float]
    ray_world: Tuple[float, float, float]
    ray_distance_m: float


def apparent_box_diagonal_m(
    box_xyxy: Sequence[float],
    intrinsics: CameraIntrinsics,
    ray_distance_m: float,
) -> float:
    """Estimate the physical diagonal subtended by one detector box."""

    box = np.asarray(box_xyxy, dtype=np.float64)
    if box.shape != (4,) or not np.all(np.isfinite(box)):
        raise ValueError("box must contain four finite coordinates")
    x1, y1, x2, y2 = box
    if x1 < 0.0 or y1 < 0.0 or x2 > intrinsics.width or y2 > intrinsics.height:
        raise ValueError("box lies outside the image")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("box must have positive width and height")
    distance = float(ray_distance_m)
    if not np.isfinite(distance) or distance <= 0.0:
        raise ValueError("ray_distance_m must be positive and finite")

    def ray(u, v):
        value = np.asarray([
            (u - intrinsics.cx) / intrinsics.fx,
            (v - intrinsics.cy) / intrinsics.fy,
            1.0,
        ], dtype=np.float64)
        return value / np.linalg.norm(value)

    diagonals = ((ray(x1, y1), ray(x2, y2)),
                 (ray(x1, y2), ray(x2, y1)))
    angle = max(acos(float(np.clip(first @ second, -1.0, 1.0)))
                for first, second in diagonals)
    return float(2.0 * distance * tan(0.5 * angle))


def pixel_to_ground(
    pixel: Sequence[float],
    intrinsics: CameraIntrinsics,
    vehicle_pose: TimedPose,
    mount: CameraMount,
    ground_z: float = 0.0,
    pixel_sigma: float = 2.0,
    base_sigma_m: float = 0.5,
    target_center_height_m: float = 0.0,
    minimum_downward_component: float = 1e-3,
    maximum_ground_range_m: float = None,
) -> LocalizationResult:
    """Intersect a ROS optical-frame pixel ray with a horizontal ENU plane.

    ROS optical coordinates are x-right, y-down, z-forward.  The Gazebo camera
    link uses x-forward, y-left, z-up, hence ``[z, -x, -y]`` before applying
    the SDF mount rotation to the vehicle body frame.
    """

    uv = np.asarray(pixel, dtype=np.float64)
    if uv.shape != (2,) or not np.all(np.isfinite(uv)):
        raise ValueError("pixel must contain two finite coordinates")
    if not np.isfinite(ground_z) or not np.isfinite(pixel_sigma) or not np.isfinite(base_sigma_m) or not np.isfinite(target_center_height_m):
        raise ValueError("localization parameters must be finite")
    if pixel_sigma < 0.0 or base_sigma_m < 0.0 or target_center_height_m < 0.0 or minimum_downward_component <= 0.0:
        raise ValueError("localization uncertainty parameters are invalid")
    if maximum_ground_range_m is not None and (
        not np.isfinite(maximum_ground_range_m) or maximum_ground_range_m <= 0.0
    ):
        raise ValueError("maximum ground range must be positive and finite")

    x_optical = (uv[0] - intrinsics.cx) / intrinsics.fx
    y_optical = (uv[1] - intrinsics.cy) / intrinsics.fy
    ray_link = np.asarray([1.0, -x_optical, -y_optical], dtype=np.float64)
    body_from_link = rpy_matrix(*mount.rpy_body_from_link)
    world_from_body = quaternion_matrix(vehicle_pose.quaternion_xyzw)
    ray_world = world_from_body @ body_from_link @ ray_link
    ray_world /= np.linalg.norm(ray_world)

    body_position = np.asarray(vehicle_pose.position, dtype=np.float64)
    origin_world = body_position + world_from_body @ np.asarray(mount.translation_body)
    if ray_world[2] >= -minimum_downward_component:
        raise ValueError("camera ray does not point sufficiently toward the ground")
    # A detector box centre normally observes the visual centre of a target,
    # not its contact point on the ground.  Intersecting that ray directly
    # with z=0 pushes tall objects away from the camera.  Use the configured
    # visual-centre plane for XY, while continuing to report the target's
    # ground-level model origin on Z.
    intersection_z = float(ground_z) + float(target_center_height_m)
    distance = (intersection_z - origin_world[2]) / ray_world[2]
    if distance <= 0.0 or not np.isfinite(distance):
        raise ValueError("ground intersection lies behind the camera")
    point = origin_world + distance * ray_world
    ground_range = float(np.linalg.norm(point[:2] - origin_world[:2]))
    if (
        maximum_ground_range_m is not None
        and ground_range > float(maximum_ground_range_m)
    ):
        raise ValueError("ground intersection exceeds maximum camera range")

    point[2] = float(ground_z)
    altitude = max(0.0, origin_world[2] - intersection_z)
    angular_sigma = pixel_sigma / min(intrinsics.fx, intrinsics.fy)
    sigma_xy = base_sigma_m + altitude * angular_sigma
    variance = float(sigma_xy * sigma_xy)
    return LocalizationResult(
        tuple(float(value) for value in point),
        (variance, 0.0, 0.0, variance),
        tuple(float(value) for value in ray_world),
        float(distance),
    )
