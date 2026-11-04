#!/usr/bin/env python3
"""Validate the compact dataset workspace without modifying it."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from zhihang_perception_dataset import MODEL_CLASSES


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path):
    values = []
    with path.open(encoding="utf-8") as stream:
        for ordinal, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                values.append(json.loads(line))
            except ValueError as exc:
                raise ValueError("{}:{} invalid JSON: {}".format(path, ordinal, exc))
    return values


def check_label(path):
    for ordinal, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError("{}:{} must have five columns".format(path, ordinal))
        class_id = int(parts[0])
        values = [float(value) for value in parts[1:]]
        if class_id < 0 or class_id >= len(MODEL_CLASSES):
            raise ValueError("{}:{} class out of range".format(path, ordinal))
        if not all(0.0 <= value <= 1.0 for value in values):
            raise ValueError("{}:{} coordinate out of range".format(path, ordinal))
        if values[2] <= 0.0 or values[3] <= 0.0:
            raise ValueError("{}:{} empty box".format(path, ordinal))


def validate_workspace(workspace):
    workspace = Path(workspace).resolve()
    failures = []
    stats = Counter()
    split_hashes = {}
    try:
        summary = json.loads(
            (workspace / "metadata/source_summary.json").read_text(encoding="utf-8"))
        records = read_jsonl(workspace / "base8/metadata/frames.jsonl")
        stats["metadata_records"] = len(records)
        for split in ("train", "val", "test"):
            image_dir = workspace / "base8/images" / split
            label_dir = workspace / "base8/labels" / split
            images = sorted(image_dir.glob("*.jpg"))
            labels = sorted(label_dir.glob("*.txt"))
            stats[split + "_images"] = len(images)
            stats[split + "_labels"] = len(labels)
            if {path.stem for path in images} != {path.stem for path in labels}:
                failures.append("{} image/label stems differ".format(split))
            hashes = set()
            for image in images:
                with Image.open(str(image)) as opened:
                    opened.verify()
                hashes.add(sha256(image))
            split_hashes[split] = hashes
            for label in labels:
                check_label(label)
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = split_hashes[left] & split_hashes[right]
            if overlap:
                failures.append("{} and {} share {} image hashes".format(
                    left, right, len(overlap)))
        official_images = sorted(
            (workspace / "review/official_flight_20260722/images").glob("*/*.jpg"))
        stats["official_images"] = len(official_images)
        official_items = read_jsonl(
            workspace / "review/official_flight_20260722/review_items.jsonl")
        legacy_items = read_jsonl(
            workspace / "review/legacy_auto_labels/review_items.jsonl")
        stats["official_review_items"] = len(official_items)
        stats["legacy_review_items"] = len(legacy_items)
        reasons = Counter(
            reason for item in official_items for reason in item.get("reasons", []))
        stats["truth_proposal_frames"] = reasons["truth_proposal"]
        stats["prediction_frames"] = reasons["old_model_prediction"]
        stats["negative_candidates"] = reasons["negative_candidate"]
        expected = {
            "train_images": 9600,
            "train_labels": 9600,
            "val_images": 1200,
            "val_labels": 1200,
            "test_images": 1200,
            "test_labels": 1200,
            "metadata_records": 12000,
            "official_images": 1437,
            "official_review_items": 1437,
            "truth_proposal_frames": 53,
            "prediction_frames": 143,
            "negative_candidates": 200,
        }
        for key, value in expected.items():
            if stats[key] != value:
                failures.append("{} expected {}, got {}".format(key, value, stats[key]))
        if summary["base8"]["controlled"] != 9600:
            failures.append("controlled source count must be 9600")
        if summary["base8"]["flight"] != 2400:
            failures.append("flight source count must be 2400")
        manifest = read_jsonl(workspace / "metadata/dataset_manifest.jsonl")
        if len(manifest) != 13437:
            failures.append("manifest must contain 13437 images")
        for item in official_items:
            image = workspace / item["image_path"]
            if not image.is_file():
                failures.append("missing official review image " + item["image_path"])
                break
        if not (workspace / "review/official_flight_20260722/predictions.jsonl").is_file():
            failures.append("official predictions are missing")
        if not (workspace / "review/official_flight_20260722/truth_proposals.jsonl").is_file():
            failures.append("official truth proposals are missing")
    except Exception as exc:
        failures.append(str(exc))
    return {
        "passed": not failures,
        "failures": failures,
        "stats": dict(stats),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    result = validate_workspace(args.workspace)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
