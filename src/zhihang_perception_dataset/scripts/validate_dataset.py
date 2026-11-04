#!/usr/bin/env python3
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2

from zhihang_perception_dataset import MODEL_CLASSES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--expected", type=int, default=0)
    parser.add_argument("--class-balance-tolerance", type=float, default=0.0)
    args = parser.parse_args()
    root = args.root.resolve()
    errors = []
    records = {}
    metadata = root / "metadata/frames.jsonl"
    if not metadata.exists():
        raise SystemExit("metadata missing")
    for number, line in enumerate(metadata.read_text().splitlines(), 1):
        try:
            record = json.loads(line)
            records[record["sample_id"]] = record
        except Exception as exc:
            errors.append(f"metadata line {number}: {exc}")
    record_dir = root / "metadata/records"
    if record_dir.exists():
        safe_ids = {path.stem for path in record_dir.glob("*.json")}
        missing_from_stream = safe_ids - set(records)
        if missing_from_stream:
            errors.append(f"frames.jsonl missing {len(missing_from_stream)} crash-safe records; run finalize")
    class_counts = Counter()
    hashes = set()
    flight_dhashes = {}
    for sample_id, record in records.items():
        image = root / "raw/images" / f"{sample_id}.jpg"
        labels = root / "raw/labels_model8" / f"{sample_id}.txt"
        coarse = root / "raw/labels_coarse2" / f"{sample_id}.txt"
        if not image.exists() or not labels.exists() or not coarse.exists():
            errors.append(f"incomplete files: {sample_id}")
            continue
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        if digest != record.get("image_sha256"):
            errors.append(f"sha256 mismatch: {sample_id}")
        if digest in hashes:
            errors.append(f"exact duplicate image: {sample_id}")
        hashes.add(digest)
        if record.get("source") == "flight":
            pixels = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
            if pixels is None:
                errors.append(f"undecodable flight image: {sample_id}")
            else:
                reduced = cv2.resize(pixels, (9, 8), interpolation=cv2.INTER_AREA)
                value = 0
                for bit in (reduced[:, 1:] > reduced[:, :-1]).reshape(-1):
                    value = (value << 1) | int(bit)
                if value in flight_dhashes:
                    errors.append(
                        f"same flight dHash: {sample_id} and {flight_dhashes[value]}")
                flight_dhashes[value] = sample_id
        for line in labels.read_text().splitlines():
            fields = line.split()
            if len(fields) != 5:
                errors.append(f"bad label field count: {sample_id}")
                continue
            class_id = int(fields[0])
            values = list(map(float, fields[1:]))
            if not 0 <= class_id < len(MODEL_CLASSES) or not all(0 < v <= 1 for v in values[2:]) or not all(0 <= v <= 1 for v in values[:2]):
                errors.append(f"bad normalized label: {sample_id}")
            else:
                class_counts[MODEL_CLASSES[class_id]] += 1
    if args.expected and len(records) != args.expected:
        errors.append(f"expected {args.expected} frames, found {len(records)}")
    balance = None
    if class_counts:
        values = [class_counts[name] for name in MODEL_CLASSES]
        mean = sum(values) / len(values)
        balance = {name: (class_counts[name] - mean) / mean for name in MODEL_CLASSES}
        if args.class_balance_tolerance and any(
                abs(value) > args.class_balance_tolerance for value in balance.values()):
            errors.append("class instance deviation exceeds tolerance")
    controlled = [record for record in records.values() if record.get("source") == "controlled"]
    scene_counts = Counter(record.get("scene_kind", "legacy") for record in controlled)
    target_records = [record for record in controlled if record.get("scene_kind") == "target"]
    requested_occlusion = (sum(bool(record.get("occlusion_requested")) for record in target_records)
                           / len(target_records) if target_records else None)
    measured_occlusion = (sum(any(obj.get("visibility") is not None and obj["visibility"] < 0.9
                                  for obj in record.get("objects", [])) for record in target_records)
                          / len(target_records) if target_records else None)
    report = {"frames": len(records), "instances": dict(class_counts),
              "class_deviation_from_mean": balance, "errors": errors,
              "unique_flight_dhashes": len(flight_dhashes)}
    report["controlled_scene_counts"] = dict(scene_counts)
    report["requested_occlusion_frame_fraction"] = requested_occlusion
    report["measured_occlusion_frame_fraction"] = measured_occlusion
    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports/validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
