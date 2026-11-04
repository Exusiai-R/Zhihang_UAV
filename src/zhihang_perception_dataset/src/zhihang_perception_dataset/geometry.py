"""Small, deterministic geometry kernel for Gazebo camera annotations."""

from dataclasses import dataclass
from itertools import product
from math import isfinite
from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraModel:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    near: float = 0.1


@dataclass(frozen=True)
class Box2D:
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    def yolo(self, image_width: int, image_height: int) -> Tuple[float, float, float, float]:
        return (
            (self.xmin + self.xmax) / (2.0 * image_width),
            (self.ymin + self.ymax) / (2.0 * image_height),
            self.width / image_width,
            self.height / image_height,
        )


def quaternion_matrix(quaternion: Sequence[float]) -> np.ndarray:
    """Return a 3x3 rotation matrix for ROS/Gazebo (x,y,z,w)."""
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError("quaternion must contain four finite values")
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError("zero quaternion")
    x, y, z, w = q / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def aabb_corners(bounds_min: Sequence[float], bounds_max: Sequence[float]) -> np.ndarray:
    lo = np.asarray(bounds_min, dtype=np.float64)
    hi = np.asarray(bounds_max, dtype=np.float64)
    if lo.shape != (3,) or hi.shape != (3,) or not np.all(np.isfinite([lo, hi])):
        raise ValueError("bounds must be finite xyz triples")
    if np.any(hi <= lo):
        raise ValueError("bounds max must exceed min")
    return np.array(list(product(*zip(lo, hi))), dtype=np.float64)


def project_aabb(
    camera: CameraModel,
    camera_position: Sequence[float],
    camera_quaternion: Sequence[float],
    model_position: Sequence[float],
    model_quaternion: Sequence[float],
    bounds_min: Sequence[float],
    bounds_max: Sequence[float],
    padding_fraction: float = 0.03,
    minimum_pixels: float = 3.0,
) -> Optional[Box2D]:
    """Project a model AABB using Gazebo camera axes (+X forward, +Y left, +Z up)."""
    if not all(isfinite(v) for v in (camera.fx, camera.fy, camera.cx, camera.cy)):
        raise ValueError("invalid camera intrinsics")
    corners = aabb_corners(bounds_min, bounds_max)
    model_r = quaternion_matrix(model_quaternion)
    camera_r = quaternion_matrix(camera_quaternion)
    world = (model_r @ corners.T).T + np.asarray(model_position, dtype=np.float64)
    local = (camera_r.T @ (world - np.asarray(camera_position, dtype=np.float64)).T).T
    visible = local[:, 0] > camera.near
    if not np.any(visible):
        return None
    local = local[visible]
    u = camera.cx - camera.fx * local[:, 1] / local[:, 0]
    v = camera.cy - camera.fy * local[:, 2] / local[:, 0]
    xmin, xmax = float(np.min(u)), float(np.max(u))
    ymin, ymax = float(np.min(v)), float(np.max(v))
    pad_x = (xmax - xmin) * padding_fraction
    pad_y = (ymax - ymin) * padding_fraction
    xmin = max(0.0, xmin - pad_x)
    ymin = max(0.0, ymin - pad_y)
    xmax = min(float(camera.width), xmax + pad_x)
    ymax = min(float(camera.height), ymax + pad_y)
    box = Box2D(xmin, ymin, xmax, ymax)
    if box.width < minimum_pixels or box.height < minimum_pixels:
        return None
    return box


def visible_mask_from_pair(
    foreground: np.ndarray,
    background: np.ndarray,
    box: Box2D,
    threshold: int = 18,
) -> Tuple[np.ndarray, Optional[Box2D], float]:
    """Extract visible changed pixels inside an amodal projection box."""
    if foreground.shape != background.shape or foreground.ndim != 3:
        raise ValueError("paired images must be same-size color images")
    height, width = foreground.shape[:2]
    x0, y0 = max(0, int(box.xmin)), max(0, int(box.ymin))
    x1, y1 = min(width, int(np.ceil(box.xmax))), min(height, int(np.ceil(box.ymax)))
    mask = np.zeros((height, width), dtype=np.uint8)
    if x1 <= x0 or y1 <= y0:
        return mask, None, 0.0
    diff = cv2.absdiff(foreground[y0:y1, x0:x1], background[y0:y1, x0:x1])
    changed = (np.max(diff, axis=2) >= threshold).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, kernel)
    changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, kernel)
    ys, xs = np.nonzero(changed)
    if len(xs) < 9:
        return mask, None, 0.0
    mask[y0:y1, x0:x1] = changed
    visible_box = Box2D(float(x0 + xs.min()), float(y0 + ys.min()),
                        float(x0 + xs.max() + 1), float(y0 + ys.max() + 1))
    visibility = min(1.0, float(len(xs)) / max(1.0, box.area))
    return mask, visible_box, visibility
