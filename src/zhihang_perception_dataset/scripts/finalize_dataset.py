#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import yaml

from zhihang_perception_dataset import MODEL_CLASSES
from zhihang_perception_dataset.storage import atomic_write


def split_assignments(records):
    """Deterministically balance whole scenario groups to 80/10/10."""
    groups = defaultdict(list)
    for sample_id, record in records.items():
        groups[record["scenario_id"]].append(sample_id)
    total = len(records)
    targets = {"train": int(total * 0.8), "val": int(total * 0.1)}
    targets["test"] = total - targets["train"] - targets["val"]
    assigned = {name: 0 for name in targets}
    rank = {"train": 0, "val": 1, "test": 2}
    result = {}
    ordered = sorted(groups.items(), key=lambda item: (
        -len(item[1]), hashlib.sha256(item[0].encode()).hexdigest()))
    for _group, sample_ids in ordered:
        split = min(("train", "val", "test"),
                    key=lambda name: (assigned[name] / targets[name], rank[name]))
        for sample_id in sample_ids:
            result[sample_id] = split
        assigned[split] += len(sample_ids)
    return result


def link_or_copy(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    records = {}
    record_files = sorted((root / "metadata/records").glob("*.json"))
    if not record_files:
        raise RuntimeError("no crash-safe metadata records found")
    jsonl = bytearray()
    for record_file in record_files:
        payload = record_file.read_bytes()
        record = json.loads(payload)
        records[record["sample_id"]] = record
        jsonl.extend(payload.rstrip(b"\n") + b"\n")
    atomic_write(root / "metadata/frames.jsonl", bytes(jsonl))
    for derived in ("images", "labels_model8", "labels_coarse2", "annotations", "crops"):
        path = root / derived
        if path.exists():
            shutil.rmtree(path)
    assignments = split_assignments(records)
    coco = {split: {"images": [], "annotations": [],
                    "categories": [{"id": i + 1, "name": name} for i, name in enumerate(MODEL_CLASSES)]}
            for split in ("train", "val", "test")}
    annotation_id = 1
    counts = defaultdict(int)
    for sample_id, record in sorted(records.items()):
        split = assignments[sample_id]
        source_image = root / "raw/images" / f"{sample_id}.jpg"
        source_model = root / "raw/labels_model8" / f"{sample_id}.txt"
        source_coarse = root / "raw/labels_coarse2" / f"{sample_id}.txt"
        if not all(path.exists() for path in (source_image, source_model, source_coarse)):
            raise RuntimeError(f"incomplete sample: {sample_id}")
        link_or_copy(source_image, root / "images" / split / source_image.name)
        link_or_copy(source_model, root / "labels_model8" / split / source_model.name)
        link_or_copy(source_coarse, root / "labels_coarse2" / split / source_coarse.name)
        image_id = len(coco[split]["images"]) + 1
        coco[split]["images"].append({"id": image_id, "file_name": source_image.name,
                                      "width": record["image_width"], "height": record["image_height"]})
        image = None
        for ordinal, obj in enumerate(record.get("objects", [])):
            name = obj["model_name"]
            if name not in MODEL_CLASSES:
                continue
            box = obj.get("visible_box") or obj["amodal_box"]
            x0, y0, x1, y1 = map(float, box)
            annotation = {"id": annotation_id, "image_id": image_id,
                          "category_id": MODEL_CLASSES.index(name) + 1,
                          "bbox": [x0, y0, x1 - x0, y1 - y0],
                          "area": (x1 - x0) * (y1 - y0), "iscrowd": 0}
            if obj.get("visible_rle"):
                annotation["segmentation"] = obj["visible_rle"]
            coco[split]["annotations"].append(annotation)
            annotation_id += 1
            counts[name] += 1
            if image is None:
                image = cv2.imread(str(source_image))
            crop = image[max(0, int(y0)):min(image.shape[0], int(y1)),
                         max(0, int(x0)):min(image.shape[1], int(x1))]
            if crop.size:
                crop_path = root / "crops" / name / f"{sample_id}_{ordinal}.jpg"
                crop_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    for split, payload in coco.items():
        atomic_write(root / "annotations" / f"instances_{split}.json",
                     json.dumps(payload, separators=(",", ":")).encode())
    dataset_yaml = {"path": str(root), "train": "images/train", "val": "images/val",
                    "test": "images/test", "names": {i: name for i, name in enumerate(MODEL_CLASSES)}}
    atomic_write(root / "dataset.yaml", yaml.safe_dump(dataset_yaml, sort_keys=False).encode())
    report = {"frames": len(records), "instances": dict(counts),
              "splits": {key: len(value["images"]) for key, value in coco.items()},
              "sources": dict(Counter(
                  record.get("source", "unknown") for record in records.values()))}
    atomic_write(root / "reports/finalize.json", json.dumps(report, indent=2).encode())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
