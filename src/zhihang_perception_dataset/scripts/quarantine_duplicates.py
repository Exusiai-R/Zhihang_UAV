#!/usr/bin/env python3
"""Audit and reversibly quarantine duplicate raw dataset samples."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2


AUTHORIZATION = "QUARANTINE_TEAM_DATASET_DUPLICATES"


def dhash(path: Path) -> int:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"cannot decode {path}")
    reduced = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    value = 0
    for bit in (reduced[:, 1:] > reduced[:, :-1]).reshape(-1):
        value = (value << 1) | int(bit)
    return value


def distance(left: int, right: int) -> int:
    return bin(left ^ right).count("1")


def duplicate_ids(root: Path, threshold: int):
    records = root / "metadata/records"
    images = root / "raw/images"
    drop = []
    exact = {}
    for record_path in sorted(records.glob("controlled_*.json")):
        sample_id = record_path.stem
        digest = hashlib.sha256((images / f"{sample_id}.jpg").read_bytes()).hexdigest()
        if digest in exact:
            drop.append({"sample_id": sample_id, "kept": exact[digest], "reason": "exact_sha256"})
        else:
            exact[digest] = sample_id

    kept = []
    for record_path in sorted(records.glob("flight_*.json")):
        sample_id = record_path.stem
        value = dhash(images / f"{sample_id}.jpg")
        match = next(((other_id, other_hash) for other_id, other_hash in kept
                      if distance(value, other_hash) <= threshold), None)
        if match:
            drop.append({"sample_id": sample_id, "kept": match[0],
                         "reason": f"flight_dhash_le_{threshold}"})
        else:
            kept.append((sample_id, value))
    return drop


def move_sample(root: Path, quarantine: Path, sample_id: str) -> None:
    candidates = [
        root / "metadata/records" / f"{sample_id}.json",
        root / "raw/images" / f"{sample_id}.jpg",
        root / "raw/labels_model8" / f"{sample_id}.txt",
        root / "raw/labels_coarse2" / f"{sample_id}.txt",
        root / "previews" / f"{sample_id}.jpg",
    ]
    for source in candidates:
        if not source.exists():
            continue
        destination = quarantine / source.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise RuntimeError(f"quarantine collision: {destination}")
        shutil.move(str(source), str(destination))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--threshold", type=int, default=1)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--authorization", default="")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 8:
        raise SystemExit("threshold must be in [0, 8]")
    root = args.root.resolve()
    duplicates = duplicate_ids(root, args.threshold)
    report = {
        "applied": bool(args.apply),
        "threshold": args.threshold,
        "count": len(duplicates),
        "by_prefix": dict(Counter(item["sample_id"].split("_")[1]
                                  if item["sample_id"].startswith("flight_")
                                  else "controlled" for item in duplicates)),
        "duplicates": duplicates,
    }
    if args.apply:
        if args.authorization != AUTHORIZATION:
            raise SystemExit("explicit quarantine authorization token is required")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        quarantine = root / "quarantine" / f"duplicates_{stamp}"
        for item in duplicates:
            move_sample(root, quarantine, item["sample_id"])
        quarantine.mkdir(parents=True, exist_ok=True)
        (quarantine / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        report["quarantine"] = str(quarantine)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
