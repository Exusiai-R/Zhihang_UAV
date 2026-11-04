"""Crash-safe dataset storage and label serialization."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import cv2
import numpy as np

from . import MODEL_CLASSES, STATIC_CLASSES


def atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class DatasetWriter:
    def __init__(self, root: Path, jpeg_quality: int = 85, minimum_free_gib: float = 5.0):
        self.root = Path(root).resolve()
        self.jpeg_quality = int(jpeg_quality)
        self.minimum_free_bytes = int(float(minimum_free_gib) * 1024 ** 3)
        if not 70 <= self.jpeg_quality <= 100:
            raise ValueError("jpeg quality must be in [70, 100]")
        self.raw_images = self.root / "raw" / "images"
        self.raw_model = self.root / "raw" / "labels_model8"
        self.raw_coarse = self.root / "raw" / "labels_coarse2"
        self.metadata = self.root / "metadata" / "frames.jsonl"
        self.record_dir = self.root / "metadata" / "records"
        for directory in (self.raw_images, self.raw_model, self.raw_coarse,
                          self.metadata.parent, self.record_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def _check_space(self) -> None:
        if shutil.disk_usage(self.root).free < self.minimum_free_bytes:
            raise RuntimeError("dataset disk guard: minimum free space would be violated")

    @staticmethod
    def _labels(objects: Iterable[Dict[str, object]], coarse: bool) -> str:
        lines = []
        for obj in objects:
            model_name = str(obj["model_name"])
            if model_name not in MODEL_CLASSES:
                continue
            if coarse:
                class_id = 0 if model_name in STATIC_CLASSES else 1
            else:
                class_id = MODEL_CLASSES.index(model_name)
            x, y, w, h = (float(v) for v in obj["yolo_box"])
            if not all(0.0 <= v <= 1.0 for v in (x, y, w, h)) or w <= 0.0 or h <= 0.0:
                raise ValueError("invalid normalized label")
            lines.append(f"{class_id} {x:.8f} {y:.8f} {w:.8f} {h:.8f}")
        return ("\n".join(lines) + "\n") if lines else ""

    def write(self, sample_id: str, image: np.ndarray, record: Dict[str, object]) -> bool:
        if not sample_id or "/" in sample_id or ".." in sample_id:
            raise ValueError("unsafe sample id")
        image_path = self.raw_images / f"{sample_id}.jpg"
        record_path = self.record_dir / f"{sample_id}.json"
        expected = (image_path, self.raw_model / f"{sample_id}.txt",
                    self.raw_coarse / f"{sample_id}.txt", record_path)
        if all(path.exists() for path in expected):
            return False
        if any(path.exists() for path in expected):
            raise RuntimeError(f"incomplete existing sample requires audit: {sample_id}")
        self._check_space()
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        image_bytes = encoded.tobytes()
        record = dict(record)
        record["sample_id"] = sample_id
        record["image_sha256"] = hashlib.sha256(image_bytes).hexdigest()
        record["image_width"] = int(image.shape[1])
        record["image_height"] = int(image.shape[0])
        objects = list(record.get("objects", []))
        atomic_write(image_path, image_bytes)
        atomic_write(self.raw_model / f"{sample_id}.txt", self._labels(objects, False).encode())
        atomic_write(self.raw_coarse / f"{sample_id}.txt", self._labels(objects, True).encode())
        line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
        # The per-frame record is the crash-safe source of truth.  frames.jsonl
        # remains a convenient streaming index and is rebuilt atomically by
        # finalize_dataset.py before splitting.
        atomic_write(record_path, line.encode("utf-8"))
        with self.metadata.open("ab") as stream:
            stream.write(line.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        return True
