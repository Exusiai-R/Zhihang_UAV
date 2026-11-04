"""Low-rate tiled recovery for tiny moving-person detections.

The primary upper-host detector remains authoritative.  This module only
recovers tiny candidates which the full-frame pass can lose during resize.
It never consumes simulator truth and deliberately rejects candidates inside
an already-detected vehicle.  Color filtering is optional because the official
render can make a very small red texture appear dark or blue after compression.
"""

from dataclasses import dataclass
import math
from typing import Mapping, Sequence, Tuple

import numpy as np

from .onnx_detector import Detection


VEHICLE_CLASS_IDS = frozenset((0, 1, 2, 4, 5, 6))
PERSON_RED_CLASS_ID = 7


@dataclass(frozen=True)
class PersonTileScanStats:
    inference_ms: float
    raw_candidates: int
    accepted_candidates: int


def _iou(first, second):
    left = max(first.x1, second.x1)
    top = max(first.y1, second.y1)
    right = min(first.x2, second.x2)
    bottom = min(first.y2, second.y2)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = (first.x2 - first.x1) * (first.y2 - first.y1)
    second_area = (second.x2 - second.x1) * (second.y2 - second.y1)
    union = first_area + second_area - intersection
    return 0.0 if union <= 0.0 else intersection / union


class PersonTileScanner:
    """Scan one image quadrant per source and return person-red candidates.

    The downstream world-coordinate motion gate is the final protection
    against stationary small objects being published as a dynamic person.
    """

    def __init__(
        self,
        detector,
        cv2_module,
        *,
        min_red_fraction: float = 0.08,
        max_box_width_px: float = 70.0,
        max_box_height_px: float = 90.0,
        vehicle_confidence: float = 0.25,
        vehicle_area_ratio: float = 2.0,
    ):
        values = (
            min_red_fraction,
            max_box_width_px,
            max_box_height_px,
            vehicle_confidence,
            vehicle_area_ratio,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("person scan parameters must be finite")
        if not 0.0 <= min_red_fraction <= 1.0:
            raise ValueError("min_red_fraction must be in [0, 1]")
        if max_box_width_px <= 0.0 or max_box_height_px <= 0.0:
            raise ValueError("person scan box limits must be positive")
        if not 0.0 <= vehicle_confidence <= 1.0:
            raise ValueError("vehicle_confidence must be in [0, 1]")
        if vehicle_area_ratio <= 1.0:
            raise ValueError("vehicle_area_ratio must exceed one")
        self.detector = detector
        self.cv2 = cv2_module
        self.min_red_fraction = float(min_red_fraction)
        self.max_box_width_px = float(max_box_width_px)
        self.max_box_height_px = float(max_box_height_px)
        self.vehicle_confidence = float(vehicle_confidence)
        self.vehicle_area_ratio = float(vehicle_area_ratio)
        self._next_tile_by_source = {}

    @staticmethod
    def _tiles(width: int, height: int):
        half_width = width // 2
        half_height = height // 2
        return (
            (0, 0, half_width, half_height),
            (half_width, 0, width, half_height),
            (0, half_height, half_width, height),
            (half_width, half_height, width, height),
        )

    def _red_fraction(self, image_bgr, box):
        height, width = image_bgr.shape[:2]
        x1 = max(0, min(width, int(math.floor(box.x1))))
        y1 = max(0, min(height, int(math.floor(box.y1))))
        x2 = max(0, min(width, int(math.ceil(box.x2))))
        y2 = max(0, min(height, int(math.ceil(box.y2))))
        if x2 <= x1 or y2 <= y1:
            return 0.0
        hsv = self.cv2.cvtColor(
            image_bgr[y1:y2, x1:x2], self.cv2.COLOR_BGR2HSV)
        hue = hsv[:, :, 0]
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        red = (((hue < 12) | (hue > 170)) & (saturation > 80) & (value > 45))
        return float(np.mean(red))

    def scan(
        self,
        source_id: str,
        image_bgr: np.ndarray,
        primary_detections: Sequence,
    ) -> Tuple[Tuple[Detection, ...], PersonTileScanStats]:
        if not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3:
            raise ValueError("image_bgr must be an HxWx3 numpy array")
        if self.detector is None:
            raise ValueError("a local detector is required by scan")
        x0, y0, x1, y1 = self.next_tile(source_id, image_bgr)
        result = self.detector.detect(image_bgr[y0:y1, x0:x1])
        return self.filter_result(
            image_bgr, primary_detections, result, (x0, y0, x1, y1))

    def next_tile(self, source_id: str, image_bgr: np.ndarray):
        if not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3:
            raise ValueError("image_bgr must be an HxWx3 numpy array")
        height, width = image_bgr.shape[:2]
        if width < 2 or height < 2:
            raise ValueError("image is too small for a four-quadrant scan")
        tile_index = self._next_tile_by_source.get(source_id, 0)
        self._next_tile_by_source[source_id] = (tile_index + 1) % 4
        return self._tiles(width, height)[tile_index]

    def filter_result(
        self,
        image_bgr: np.ndarray,
        primary_detections: Sequence,
        result,
        tile_bounds,
    ) -> Tuple[Tuple[Detection, ...], PersonTileScanStats]:
        if not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3:
            raise ValueError("image_bgr must be an HxWx3 numpy array")
        if len(tile_bounds) != 4:
            raise ValueError("tile_bounds must contain four values")
        x0, y0, x1, y1 = (int(value) for value in tile_bounds)
        height, width = image_bgr.shape[:2]
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("tile_bounds lie outside the image")

        strong_vehicles = tuple(
            row for row in primary_detections
            if row.class_id in VEHICLE_CLASS_IDS
            and row.confidence >= self.vehicle_confidence
        )
        accepted = []
        for row in result.detections:
            mapped = Detection(
                class_id=PERSON_RED_CLASS_ID,
                class_name="person_red",
                confidence=float(row.confidence),
                x1=float(row.x1 + x0),
                y1=float(row.y1 + y0),
                x2=float(row.x2 + x0),
                y2=float(row.y2 + y0),
            )
            box_width = mapped.x2 - mapped.x1
            box_height = mapped.y2 - mapped.y1
            if box_width > self.max_box_width_px or box_height > self.max_box_height_px:
                continue
            if self._red_fraction(image_bgr, mapped) < self.min_red_fraction:
                continue
            center_x = 0.5 * (mapped.x1 + mapped.x2)
            center_y = 0.5 * (mapped.y1 + mapped.y2)
            candidate_area = box_width * box_height
            if any(
                vehicle.x1 <= center_x <= vehicle.x2
                and vehicle.y1 <= center_y <= vehicle.y2
                and (vehicle.x2 - vehicle.x1) * (vehicle.y2 - vehicle.y1)
                    > candidate_area * self.vehicle_area_ratio
                for vehicle in strong_vehicles
            ):
                continue
            if any(_iou(mapped, existing) > 0.5 for existing in accepted):
                continue
            if any(
                row.class_id == PERSON_RED_CLASS_ID and _iou(mapped, row) > 0.3
                for row in primary_detections
            ):
                continue
            accepted.append(mapped)
        stats = PersonTileScanStats(
            inference_ms=float(result.inference_ms),
            raw_candidates=len(result.detections),
            accepted_candidates=len(accepted),
        )
        return tuple(accepted), stats
