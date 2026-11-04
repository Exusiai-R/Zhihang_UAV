"""Export development-only inference frames from a closed P2 team bag.

The exported detections are deliberately review metadata, not training labels.
This tool never reads the separately recorded truth bag and cannot be imported by
the qualification runtime.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Tuple


DEBUG_TOPIC_TEMPLATE = "/team/qualification/{}/inference_image/compressed"
DATASET_TOPIC_TEMPLATE = "/team/dataset/{}/image/compressed"
DETECTION_TOPIC_TEMPLATE = "/team/perception/{}/detections"
UAV_IDS = ("uav0", "uav1", "uav2")


def stamp_ns(message) -> int:
    return int(message.header.stamp.secs) * 1_000_000_000 + int(message.header.stamp.nsecs)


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


def detection_record(message) -> Dict[str, object]:
    return {
        "stamp_ns": stamp_ns(message),
        "uav_id": str(message.uav_id),
        "image_width": int(message.image_width),
        "image_height": int(message.image_height),
        "model_name": str(message.model_name),
        "model_sha256": str(message.model_sha256),
        "frame_age_ms": float(message.frame_age_ms),
        "inference_ms": float(message.inference_ms),
        "detections": [
            {
                "class_id": int(item.class_id),
                "class_name": str(item.class_name),
                "confidence": float(item.confidence),
                "xyxy": [float(item.x1), float(item.y1), float(item.x2), float(item.y2)],
            }
            for item in message.detections
        ],
        "review_required": True,
        "training_label": False,
    }


def should_export(record: Mapping[str, object], empty_index: int, empty_stride: int) -> bool:
    if record.get("detections"):
        return True
    if empty_stride <= 0:
        return False
    return empty_index % empty_stride == 0


def export_closed_bag(team_bag: Path, output_root: Path, empty_stride: int = 10) -> Dict[str, object]:
    import rosbag

    team_bag = Path(team_bag).resolve()
    output_root = Path(output_root).resolve()
    if team_bag.name.endswith(".active") or not team_bag.is_file():
        raise ValueError("a closed team.bag is required")
    if empty_stride < 0:
        raise ValueError("empty_stride must be non-negative")

    detection_topics = {DETECTION_TOPIC_TEMPLATE.format(uav): uav for uav in UAV_IDS}
    image_topics = {DEBUG_TOPIC_TEMPLATE.format(uav): uav for uav in UAV_IDS}
    detections: Dict[Tuple[str, int], Dict[str, object]] = {}
    with rosbag.Bag(str(team_bag), "r") as bag:
        for topic, message, _ in bag.read_messages(topics=list(detection_topics)):
            uav = detection_topics[topic]
            record = detection_record(message)
            if record["uav_id"] != uav:
                raise RuntimeError("detection topic/uav_id mismatch")
            detections[(uav, int(record["stamp_ns"]))] = record

    rows = []
    empty_seen = {uav: 0 for uav in UAV_IDS}
    matched = 0
    unmatched_images = 0
    with rosbag.Bag(str(team_bag), "r") as bag:
        for topic, message, _ in bag.read_messages(topics=list(image_topics)):
            uav = image_topics[topic]
            key = (uav, stamp_ns(message))
            record = detections.get(key)
            if record is None:
                unmatched_images += 1
                continue
            matched += 1
            if not record["detections"]:
                index = empty_seen[uav]
                empty_seen[uav] += 1
            else:
                index = 0
            if not should_export(record, index, empty_stride):
                continue
            payload = bytes(message.data)
            name = "{}_{}.jpg".format(uav, key[1])
            relative = Path("images") / uav / name
            row = dict(record)
            row["image"] = relative.as_posix()
            row["image_sha256"] = hashlib.sha256(payload).hexdigest()
            atomic_write(output_root / relative, payload)
            rows.append(row)

    rows.sort(key=lambda row: (int(row["stamp_ns"]), str(row["uav_id"])))
    jsonl = b"".join(
        (json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        for row in rows
    )
    atomic_write(output_root / "review_metadata.jsonl", jsonl)
    report = {
        "schema_version": 1,
        "source_team_bag": str(team_bag),
        "source_team_bag_sha256": file_sha256(team_bag),
        "exported_frames": len(rows),
        "exported_detection_frames": sum(bool(row["detections"]) for row in rows),
        "exported_empty_frames": sum(not row["detections"] for row in rows),
        "matched_image_detection_pairs": matched,
        "unmatched_images": unmatched_images,
        "unmatched_detections": max(0, len(detections) - matched),
        "empty_stride": empty_stride,
        "warning": "Predictions require human or offline-truth review; they are not training labels.",
    }
    atomic_write(output_root / "export_report.json", json.dumps(report, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    return report


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
