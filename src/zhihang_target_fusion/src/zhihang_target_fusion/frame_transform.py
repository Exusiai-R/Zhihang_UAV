"""Calibrate a fixed world-from-MAVROS-local transform at the known spawn."""

from math import atan2, cos, sin
from typing import Optional, Sequence

import numpy as np

from .geometry import quaternion_matrix
from .pose_buffer import TimedPose, normalize_quaternion


def quaternion_multiply(left: Sequence[float], right: Sequence[float]) -> np.ndarray:
    lx, ly, lz, lw = normalize_quaternion(left)
    rx, ry, rz, rw = normalize_quaternion(right)
    return normalize_quaternion((
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    ))


def quaternion_inverse(value: Sequence[float]) -> np.ndarray:
    x, y, z, w = normalize_quaternion(value)
    return np.asarray((-x, -y, -z, w), dtype=np.float64)


def quaternion_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = cos(roll * 0.5), sin(roll * 0.5)
    cp, sp = cos(pitch * 0.5), sin(pitch * 0.5)
    cy, sy = cos(yaw * 0.5), sin(yaw * 0.5)
    return normalize_quaternion((
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ))


class PoseFrameCalibrator:
    """Anchor MAVROS local ENU to a launch-defined world spawn pose.

    The calibrator observes only the team's own local pose while the vehicle is
    stationary.  The world anchor comes from the official launch parameters;
    it never reads target or vehicle simulator truth at runtime.
    """

    def __init__(self, world_origin_position: Sequence[float],
                 world_origin_rpy: Sequence[float], sample_count: int = 20,
                 max_position_spread_m: float = 0.5,
                 max_orientation_spread_deg: float = 10.0,
                 yaw_only: bool = False,
                 rotate_position_axes: bool = True) -> None:
        position = np.asarray(world_origin_position, dtype=np.float64)
        rpy = np.asarray(world_origin_rpy, dtype=np.float64)
        if position.shape != (3,) or rpy.shape != (3,):
            raise ValueError("world origin position and RPY must have three values")
        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(rpy)):
            raise ValueError("world origin values must be finite")
        if not isinstance(sample_count, int) or isinstance(sample_count, bool) or sample_count < 2:
            raise ValueError("calibration sample_count must be at least two")
        if not np.isfinite(max_position_spread_m) or max_position_spread_m <= 0.0:
            raise ValueError("max_position_spread_m must be positive")
        if not np.isfinite(max_orientation_spread_deg) or not 0.0 < max_orientation_spread_deg < 180.0:
            raise ValueError("max_orientation_spread_deg must be in (0, 180)")
        if type(yaw_only) is not bool:
            raise ValueError("yaw_only must be boolean")
        if type(rotate_position_axes) is not bool:
            raise ValueError("rotate_position_axes must be boolean")
        self.world_origin_position = position
        self.world_origin_quaternion = quaternion_from_rpy(*rpy)
        self.sample_count = sample_count
        self.max_position_spread_m = float(max_position_spread_m)
        self.minimum_orientation_dot = cos(
            np.deg2rad(max_orientation_spread_deg) * 0.5)
        # A generic rigid-frame calibration may retain full 3-D orientation.
        # The published map<-MAVROS-local navigation transform selects this
        # option explicitly because both frames are ENU: a resting vehicle's
        # body roll/pitch is not a tilt of either coordinate frame.  Propagating
        # that body tilt over the two-kilometre P2 route would turn a constant
        # world altitude into a large local altitude ramp.
        self.yaw_only = yaw_only
        # MAVROS ``local_position`` is already expressed in an ENU navigation
        # frame.  Its vehicle quaternion can nevertheless contain a small
        # estimator heading offset while the aircraft is sitting at a launch
        # pose whose world heading is known.  That offset must correct camera
        # and body orientation, but it must not rotate kilometre-scale ENU
        # positions.  Keep the legacy rigid-transform behaviour as the
        # default; production localization explicitly disables position-axis
        # rotation.
        self.rotate_position_axes = rotate_position_axes
        self._samples = []
        self._local_origin_position: Optional[np.ndarray] = None
        self._world_from_local_quaternion: Optional[np.ndarray] = None
        self._orientation_correction_quaternion: Optional[np.ndarray] = None

    @property
    def samples_collected(self) -> int:
        return len(self._samples)

    @property
    def ready(self) -> bool:
        return self._world_from_local_quaternion is not None

    @property
    def local_origin_position(self):
        if self._local_origin_position is None:
            return None
        return tuple(float(value) for value in self._local_origin_position)

    @property
    def world_from_local_quaternion(self):
        if self._world_from_local_quaternion is None:
            return None
        return tuple(float(value) for value in self._world_from_local_quaternion)

    @property
    def world_from_local_translation(self):
        """Translation ``t`` for ``p_world = R * p_local + t``."""

        if not self.ready or self._local_origin_position is None:
            return None
        rotation = quaternion_matrix(self._world_from_local_quaternion)
        translation = self.world_origin_position - rotation @ self._local_origin_position
        return tuple(float(value) for value in translation)

    def reset(self) -> None:
        """Discard an incomplete calibration after its safety gate is broken."""

        if self.ready:
            raise RuntimeError("a completed world-frame calibration is immutable")
        self._samples = []
        self._local_origin_position = None
        self._world_from_local_quaternion = None
        self._orientation_correction_quaternion = None

    def add(self, pose: TimedPose) -> Optional[TimedPose]:
        if not isinstance(pose, TimedPose):
            raise TypeError("pose must be TimedPose")
        if self.ready:
            return self.transform(pose)
        self._samples.append(pose)
        if len(self._samples) < self.sample_count:
            return None
        self._finish()
        return self.transform(pose)

    def _finish(self) -> None:
        positions = np.asarray([sample.position for sample in self._samples], dtype=np.float64)
        origin = np.mean(positions, axis=0)
        spread = float(np.max(np.linalg.norm(positions - origin, axis=1)))
        if spread > self.max_position_spread_m:
            raise ValueError(
                "vehicle moved {:.3f} m during world-frame calibration".format(spread))

        reference = normalize_quaternion(self._samples[0].quaternion_xyzw)
        quaternions = []
        for sample in self._samples:
            quaternion = normalize_quaternion(sample.quaternion_xyzw)
            if float(np.dot(reference, quaternion)) < 0.0:
                quaternion = -quaternion
            if abs(float(np.dot(reference, quaternion))) < self.minimum_orientation_dot:
                raise ValueError("vehicle rotated during world-frame calibration")
            quaternions.append(quaternion)
        local_origin_quaternion = normalize_quaternion(np.mean(quaternions, axis=0))
        self._local_origin_position = origin
        if self.yaw_only:
            world_yaw = _quaternion_yaw(self.world_origin_quaternion)
            local_yaw = _quaternion_yaw(local_origin_quaternion)
            orientation_correction = quaternion_from_rpy(
                0.0, 0.0, world_yaw - local_yaw
            )
        else:
            orientation_correction = quaternion_multiply(
                self.world_origin_quaternion,
                quaternion_inverse(local_origin_quaternion),
            )
        self._orientation_correction_quaternion = orientation_correction
        self._world_from_local_quaternion = (
            orientation_correction
            if self.rotate_position_axes
            else quaternion_from_rpy(0.0, 0.0, 0.0)
        )

    def transform(self, pose: TimedPose) -> TimedPose:
        if not self.ready or self._local_origin_position is None:
            raise RuntimeError("world-frame calibrator is not ready")
        rotation = quaternion_matrix(self._world_from_local_quaternion)
        local_position = np.asarray(pose.position, dtype=np.float64)
        world_position = (
            self.world_origin_position
            + rotation @ (local_position - self._local_origin_position))
        if self._orientation_correction_quaternion is None:
            raise RuntimeError("world-frame orientation calibration is not ready")
        world_orientation = quaternion_multiply(
            self._orientation_correction_quaternion, pose.quaternion_xyzw)
        return TimedPose.create(pose.stamp_ns, world_position, world_orientation)


def _quaternion_yaw(value: Sequence[float]) -> float:
    """Return the Z-axis heading of an XYZW quaternion."""

    x, y, z, w = normalize_quaternion(value)
    return atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
