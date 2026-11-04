#!/usr/bin/env python3
import argparse
import json
import os
import random
import shutil
from pathlib import Path

from zhihang_perception_dataset import MODEL_CLASSES


def link(source, destination):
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
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--negatives", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260713)
    args = parser.parse_args()
    root = args.root.resolve()
    rng = random.Random(args.seed)
    records = [json.loads(path.read_text()) for path in sorted((root / "metadata/records").glob("*.json"))]
    chosen = {}
    for name in MODEL_CLASSES:
        candidates = [record for record in records
                      if any(obj.get("model_name") == name for obj in record.get("objects", []))]
        rng.shuffle(candidates)
        if len(candidates) < args.per_class:
            raise SystemExit(f"insufficient audit images for {name}: {len(candidates)}")
        for record in candidates[:args.per_class]:
            chosen.setdefault(record["sample_id"], {"record": record, "reasons": []})["reasons"].append(name)
    negatives = [record for record in records if not record.get("objects")]
    rng.shuffle(negatives)
    if len(negatives) < args.negatives:
        raise SystemExit(f"insufficient negative audit images: {len(negatives)}")
    for record in negatives[:args.negatives]:
        chosen.setdefault(record["sample_id"], {"record": record, "reasons": []})["reasons"].append("negative")
    audit = root / "reports/audit"
    if audit.exists():
        shutil.rmtree(audit)
    manifest = []
    for sample_id, item in sorted(chosen.items()):
        link(root / "raw/images" / f"{sample_id}.jpg", audit / "images" / f"{sample_id}.jpg")
        manifest.append({"sample_id": sample_id, "reasons": item["reasons"],
                         "objects": item["record"].get("objects", [])})
    (audit / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (audit / "README.txt").write_text(
        "Import images into CVAT/Label Studio, label all eight classes, export COCO as manual_coco.json.\n")
    print(json.dumps({"audit_images": len(manifest), "per_class": args.per_class,
                      "negatives": args.negatives}, indent=2))


if __name__ == "__main__":
    main()
