"""Timestamp-ordered vehicle pose buffer with linear/SLERP interpolation."""

from bisect import bisect_left
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


def _vector(values: Sequence[float], size: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain {size} finite values")
    return array


def normalize_quaternion(quaternion: Sequence[float]) -> np.ndarray:
    result = _vector(quaternion, 4, "quaternion")
    norm = float(np.linalg.norm(result))
    if norm < 1e-12:
        raise ValueError("quaternion norm is zero")
    return result / norm


def slerp(left: Sequence[float], right: Sequence[float], ratio: float) -> np.ndarray:
    if not 0.0 <= ratio <= 1.0 or not np.isfinite(ratio):
        raise ValueError("SLERP ratio must be in [0, 1]")
    q0 = normalize_quaternion(left)
    q1 = normalize_quaternion(right)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        return normalize_quaternion(q0 + ratio * (q1 - q0))
    angle = float(np.arccos(dot))
    sine = float(np.sin(angle))
    return (np.sin((1.0 - ratio) * angle) / sine) * q0 + (np.sin(ratio * angle) / sine) * q1


@dataclass(frozen=True)
class TimedPose:
    stamp_ns: int
    position: Tuple[float, float, float]
    quaternion_xyzw: Tuple[float, float, float, float]

    @classmethod
    def create(cls, stamp_ns: int, position: Sequence[float], quaternion: Sequence[float]):
        if not isinstance(stamp_ns, int) or isinstance(stamp_ns, bool) or stamp_ns < 0:
            raise ValueError("stamp_ns must be a non-negative integer")
        p = _vector(position, 3, "position")
        q = normalize_quaternion(quaternion)
        return cls(stamp_ns, tuple(float(v) for v in p), tuple(float(v) for v in q))


@dataclass(frozen=True)
class PoseInterpolation:
    pose: TimedPose
    max_bracket_gap_ns: int


class PoseBuffer:
    def __init__(self, duration_ns: int):
        if not isinstance(duration_ns, int) or duration_ns <= 0:
            raise ValueError("duration_ns must be a positive integer")
        self.duration_ns = duration_ns
        self._poses: List[TimedPose] = []

    def __len__(self) -> int:
        return len(self._poses)

    def clear(self) -> None:
        self._poses.clear()

    def add(self, pose: TimedPose) -> None:
        if not isinstance(pose, TimedPose):
            raise TypeError("pose must be TimedPose")
        if self._poses and pose.stamp_ns < self._poses[-1].stamp_ns:
            # A backwards simulation-time jump denotes a new run.  Carrying
            # old-run poses across it would silently corrupt localization.
            self.clear()
        if self._poses and pose.stamp_ns == self._poses[-1].stamp_ns:
            self._poses[-1] = pose
        else:
            self._poses.append(pose)
        newest = self._poses[-1].stamp_ns
        cutoff = max(0, newest - self.duration_ns)
        first = bisect_left([item.stamp_ns for item in self._poses], cutoff)
        if first:
            del self._poses[:first]

    def interpolate(self, stamp_ns: int, max_bracket_gap_ns: int) -> Optional[TimedPose]:
        match = self.interpolate_with_quality(stamp_ns, max_bracket_gap_ns)
        return None if match is None else match.pose

    def interpolate_with_quality(
        self, stamp_ns: int, max_bracket_gap_ns: int
    ) -> Optional[PoseInterpolation]:
        if not isinstance(stamp_ns, int) or stamp_ns < 0:
            raise ValueError("stamp_ns must be a non-negative integer")
        if not isinstance(max_bracket_gap_ns, int) or max_bracket_gap_ns <= 0:
            raise ValueError("max_bracket_gap_ns must be a positive integer")
        if not self._poses:
            return None
        stamps = [item.stamp_ns for item in self._poses]
        index = bisect_left(stamps, stamp_ns)
        if index < len(self._poses) and self._poses[index].stamp_ns == stamp_ns:
            return PoseInterpolation(self._poses[index], 0)
        if index == 0 or index == len(self._poses):
            return None
        left, right = self._poses[index - 1], self._poses[index]
        if stamp_ns - left.stamp_ns > max_bracket_gap_ns:
            return None
        if right.stamp_ns - stamp_ns > max_bracket_gap_ns:
            return None
        interval = right.stamp_ns - left.stamp_ns
        if interval <= 0:
            return None
        ratio = float(stamp_ns - left.stamp_ns) / float(interval)
        position = (1.0 - ratio) * np.asarray(left.position) + ratio * np.asarray(right.position)
        quaternion = slerp(left.quaternion_xyzw, right.quaternion_xyzw, ratio)
        return PoseInterpolation(
            TimedPose.create(stamp_ns, position, quaternion),
            max(stamp_ns - left.stamp_ns, right.stamp_ns - stamp_ns),
        )
