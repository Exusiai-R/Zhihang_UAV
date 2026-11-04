#!/usr/bin/env python3
"""Create a focused, non-destructive review queue for one detector class."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


CLASS_NAMES = (
    "prius_hybrid", "car_lexus", "car_opel", "person_white",
    "prius_hybrid_camo", "fire_truck", "suv_camo", "person_red",
)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp",
                                     dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def link_or_copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(str(source), str(destination))
    except OSError:
        shutil.copy2(str(source), str(destination))


def boxes_from_objects(objects):
    return [{"class_id": int(row["class_id"]),
             "xyxy": [float(value) for value in row["xyxy"]]}
            for row in objects]


def has_class(rows, class_id):
    return any(int(row.get("class_id", -1)) == class_id for row in rows)


def box_reasons(objects, class_id, prefix, width, height, minimum_px):
    reasons = []
    for row in objects:
        if int(row.get("class_id", -1)) != class_id:
            continue
        x1, y1, x2, y2 = (float(value) for value in row["xyxy"])
        if min(x2 - x1, y2 - y1) < minimum_px:
            reasons.append(prefix + "_tiny_projection")
        if x1 <= 1.0 or y1 <= 1.0 or x2 >= width - 1.0 or y2 >= height - 1.0:
            reasons.append(prefix + "_edge_projection")
    return reasons


def build_queue(handoff, workspace, source_name, class_id,
                background_count=200, minimum_px=6.0):
    handoff = Path(handoff).resolve()
    workspace = Path(workspace).resolve()
    class_id = int(class_id)
    if class_id < 0 or class_id >= len(CLASS_NAMES):
        raise ValueError("class_id must be between 0 and 7")
    class_name = CLASS_NAMES[class_id]
    destination = workspace / "review" / source_name
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("destination review queue already exists and is not empty")

    metadata = read_jsonl(handoff / "review_metadata.jsonl")
    proposals = read_jsonl(handoff / "truth_proposals.jsonl")
    proposal_by_key = {
        (str(row["uav_id"]), int(row["stamp_ns"])): row for row in proposals
    }
    selected = []
    backgrounds = []
    for row in metadata:
        key = (str(row["uav_id"]), int(row["stamp_ns"]))
        proposal = proposal_by_key.get(key)
        if proposal is None:
            continue
        truth_objects = proposal.get("objects", [])
        predictions = row.get("detections", [])
        truth_target = has_class(truth_objects, class_id)
        predicted_target = has_class(predictions, class_id)
        value = (row, proposal, truth_target, predicted_target)
        if truth_target or predicted_target:
            selected.append(value)
        else:
            backgrounds.append(value)

    # Hash ordering makes the background sample reproducible.
    backgrounds.sort(key=lambda value: str(value[0]["image_sha256"]))
    selected.extend(backgrounds[:max(0, int(background_count))])
    selected.sort(key=lambda value: (int(value[0]["stamp_ns"]),
                                     str(value[0]["uav_id"])))

    review_rows = []
    prediction_rows = []
    proposal_rows = []
    counts = {
        "projected_target": 0,
        "predicted_target": 0,
        "target_missed_by_model": 0,
        "target_false_positive_candidate": 0,
        "background_sample": 0,
        "tiny_projection": 0,
        "edge_projection": 0,
    }
    prefix = class_name
    for row, proposal, truth_target, predicted_target in selected:
        source_image = (handoff / str(row["image"])).resolve()
        try:
            source_image.relative_to(handoff)
        except ValueError as exc:
            raise ValueError("source image escapes handoff directory") from exc
        if not source_image.is_file() or source_image.is_symlink():
            raise ValueError("source image is missing or unsafe: {}".format(source_image))
        if file_sha256(source_image) != str(row["image_sha256"]):
            raise ValueError("source image hash mismatch: {}".format(source_image))
        relative_image = Path("review") / source_name / "images" / str(row["uav_id"]) \
            / source_image.name
        link_or_copy(source_image, workspace / relative_image)

        reasons = []
        if truth_target:
            reasons.append(prefix + "_truth_proposal")
            counts["projected_target"] += 1
        if predicted_target:
            reasons.append(prefix + "_model_prediction")
            counts["predicted_target"] += 1
        if truth_target and not predicted_target:
            reasons.append(prefix + "_missed_by_model")
            counts["target_missed_by_model"] += 1
        if predicted_target and not truth_target:
            reasons.append(prefix + "_false_positive_candidate")
            counts["target_false_positive_candidate"] += 1
        if not truth_target and not predicted_target:
            reasons.append(prefix + "_background_sample")
            counts["background_sample"] += 1
        extra = box_reasons(
            proposal.get("objects", []), class_id, prefix,
            int(row["image_width"]), int(row["image_height"]),
            float(minimum_px))
        reasons.extend(extra)
        counts["tiny_projection"] += int(prefix + "_tiny_projection" in extra)
        counts["edge_projection"] += int(prefix + "_edge_projection" in extra)

        proposal_boxes = boxes_from_objects(proposal.get("objects", []))
        prediction_boxes = boxes_from_objects(row.get("detections", []))
        sample_id = "{}_{}".format(row["uav_id"], row["stamp_ns"])
        review_rows.append({
            "class_id": class_id,
            "class_name": class_name,
            "image_height": int(row["image_height"]),
            "image_path": relative_image.as_posix(),
            "image_sha256": str(row["image_sha256"]),
            "image_width": int(row["image_width"]),
            "initial_boxes": proposal_boxes,
            "item_id": "{}:{}".format(source_name, sample_id),
            "original_label_path": None,
            "prediction_boxes": prediction_boxes,
            "proposal_boxes": proposal_boxes,
            "reasons": sorted(set(reasons)),
            "sample_id": sample_id,
            "source": source_name,
            "split": "unassigned",
            "stamp_ns": int(row["stamp_ns"]),
            "status": "pending",
            "uav_id": str(row["uav_id"]),
        })
        prediction_rows.append(row)
        proposal_rows.append(proposal)

    def encode(rows):
        return b"".join((json.dumps(row, sort_keys=True) + "\n").encode("utf-8")
                        for row in rows)

    atomic_write(destination / "review_items.jsonl", encode(review_rows))
    atomic_write(destination / "predictions.jsonl", encode(prediction_rows))
    atomic_write(destination / "truth_proposals.jsonl", encode(proposal_rows))
    report = {
        "schema_version": 1,
        "class_id": class_id,
        "class_name": class_name,
        "source_handoff": str(handoff),
        "source_name": source_name,
        "review_items": len(review_rows),
        "minimum_projected_box_px": float(minimum_px),
        "manual_review_required": True,
        "counts": counts,
        "warning": "Truth projection does not prove visibility or occlusion.",
    }
    atomic_write(destination / "target_review_report.json",
                 (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("handoff", type=Path)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("source_name")
    parser.add_argument("--class-id", type=int, required=True)
    parser.add_argument("--background-count", type=int, default=200)
    parser.add_argument("--minimum-px", type=float, default=6.0)
    args = parser.parse_args()
    if args.background_count < 0:
        parser.error("--background-count must be non-negative")
    if args.minimum_px <= 0:
        parser.error("--minimum-px must be positive")
    print(json.dumps(build_queue(
        args.handoff, args.workspace, args.source_name, args.class_id,
        args.background_count, args.minimum_px), indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
