#!/usr/bin/env python3
import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--total-frames", type=int, default=12000)
    parser.add_argument("--minimum-free-gib", type=float, default=5.0)
    args = parser.parse_args()
    root = args.root.resolve()
    images = list((root / "raw/images").glob("*.jpg"))
    if not images:
        raise SystemExit("no sample images")
    current_bytes = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    image_bytes = sum(path.stat().st_size for path in images)
    average_image = image_bytes / len(images)
    average_total = current_bytes / len(images)
    projected = int(average_total * args.total_frames)
    free = shutil.disk_usage(root).free
    reserve = int(args.minimum_free_gib * 1024 ** 3)
    report = {
        "sample_frames": len(images),
        "average_jpeg_bytes": round(average_image, 1),
        "average_total_bytes_per_frame": round(average_total, 1),
        "projected_dataset_gib": round(projected / 1024 ** 3, 3),
        "current_free_gib": round(free / 1024 ** 3, 3),
        "projected_free_gib": round((free - projected) / 1024 ** 3, 3),
        "minimum_free_gib": args.minimum_free_gib,
        "pass": free - projected >= reserve,
    }
    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports/capacity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["pass"] else 2)


if __name__ == "__main__":
    main()
