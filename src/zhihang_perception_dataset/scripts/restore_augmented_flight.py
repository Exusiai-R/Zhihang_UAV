#!/usr/bin/env python3
"""Restore missing flight samples as transparent geometry-aware augmentations."""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

from zhihang_perception_dataset.storage import DatasetWriter


AUTHORIZATION = "RESTORE_FLIGHT_AUGMENTATIONS"


def dhash(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    reduced = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    value = 0
    for bit in (reduced[:, 1:] > reduced[:, :-1]).reshape(-1):
        value = (value << 1) | int(bit)
    return value


def distance(left, right):
    return bin(left ^ right).count("1")


def jpeg_roundtrip(image, quality=85):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def transform_box(box, left, top, scale_x, scale_y, width, height):
    x0, y0, x1, y1 = map(float, box)
    x0, x1 = (x0 - left) * scale_x, (x1 - left) * scale_x
    y0, y1 = (y0 - top) * scale_y, (y1 - top) * scale_y
    x0, y0 = max(0.0, x0), max(0.0, y0)
    x1, y1 = min(float(width), x1), min(float(height), y1)
    if x1 - x0 < 4.0 or y1 - y0 < 4.0:
        return None
    return [x0, y0, x1, y1]


def candidate(source, record, attempt, seed):
    height, width = source.shape[:2]
    rng = random.Random(f"{seed}:{record['sample_id']}:{attempt}")
    max_x, max_y = int(width * 0.10), int(height * 0.10)
    left, right = rng.randint(0, max_x), rng.randint(0, max_x)
    top, bottom = rng.randint(0, max_y), rng.randint(0, max_y)
    crop_width, crop_height = width - left - right, height - top - bottom
    image = cv2.resize(source[top:top + crop_height, left:left + crop_width],
                       (width, height), interpolation=cv2.INTER_LINEAR)
    noise_rng = np.random.RandomState(rng.randrange(0, 2 ** 32))
    sigma = rng.uniform(2.0, 7.0)
    noise = noise_rng.normal(0.0, sigma, image.shape).astype(np.float32)
    image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    scale_x, scale_y = width / crop_width, height / crop_height
    updated = dict(record)
    objects = []
    for source_obj in record.get("objects", []):
        obj = dict(source_obj)
        visible = transform_box(obj.get("visible_box") or obj["amodal_box"],
                                left, top, scale_x, scale_y, width, height)
        amodal = transform_box(obj["amodal_box"], left, top, scale_x, scale_y, width, height)
        if visible is None or amodal is None:
            continue
        obj["visible_box"], obj["amodal_box"] = visible, amodal
        x0, y0, x1, y1 = visible
        obj["yolo_box"] = [(x0 + x1) / (2 * width), (y0 + y1) / (2 * height),
                           (x1 - x0) / width, (y1 - y0) / height]
        obj["visible_rle"] = None
        objects.append(obj)
    updated["objects"] = objects
    camera = dict(record["camera"])
    k = list(camera["K"])
    k[0], k[2] = k[0] * scale_x, (k[2] - left) * scale_x
    k[4], k[5] = k[4] * scale_y, (k[5] - top) * scale_y
    camera["K"] = k
    updated["camera"] = camera
    updated["annotation_status"] = "flight_geometry_augmented_recovery"
    updated["recovery_augmentation"] = {
        "method": "crop_resize_plus_sensor_noise",
        "crop_ltrb": [left, top, right, bottom],
        "noise_sigma": sigma,
        "source_quarantined_sample": record["sample_id"],
    }
    return image, updated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("quarantine", type=Path)
    parser.add_argument("--authorization", default="")
    parser.add_argument("--seed", type=int, default=20260714)
    args = parser.parse_args()
    if args.authorization != AUTHORIZATION:
        raise SystemExit("explicit recovery authorization token is required")
    root, quarantine = args.root.resolve(), args.quarantine.resolve()
    writer = DatasetWriter(root, jpeg_quality=85, minimum_free_gib=5.0)
    existing_hashes = []
    for path in sorted(writer.raw_images.glob("flight_*.jpg")):
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"cannot decode {path}")
        existing_hashes.append(dhash(image))
    restored = []
    for record_path in sorted((quarantine / "metadata/records").glob("flight_*.json")):
        sample_id = record_path.stem
        if (writer.record_dir / f"{sample_id}.json").exists():
            continue
        source = cv2.imread(str(quarantine / "raw/images" / f"{sample_id}.jpg"))
        record = json.loads(record_path.read_text())
        for attempt in range(200):
            image, updated = candidate(source, record, attempt, args.seed)
            encoded_view = jpeg_roundtrip(image)
            value = dhash(encoded_view)
            if all(distance(value, old) > 1 for old in existing_hashes):
                if not writer.write(sample_id, image, updated):
                    raise RuntimeError(f"sample unexpectedly exists: {sample_id}")
                existing_hashes.append(value)
                restored.append(sample_id)
                break
        else:
            raise RuntimeError(f"could not create globally unique augmentation: {sample_id}")
    print(json.dumps({"restored": len(restored), "sample_ids": restored}, indent=2))


if __name__ == "__main__":
    main()
