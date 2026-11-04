#!/usr/bin/env python3
import argparse
import json
import statistics
from pathlib import Path

from zhihang_perception_dataset import MODEL_CLASSES


def iou(a, b):
    ax, ay, aw, ah = map(float, a)
    bx, by, bw, bh = map(float, b)
    x0, y0, x1, y1 = max(ax, bx), max(ay, by), min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("manual_coco", type=Path)
    args = parser.parse_args()
    manifest = {item["sample_id"] + ".jpg": item for item in json.loads(args.manifest.read_text())}
    coco = json.loads(args.manual_coco.read_text())
    images = {item["id"]: item["file_name"] for item in coco["images"]}
    manual = {}
    for annotation in coco["annotations"]:
        manual.setdefault(images[annotation["image_id"]], []).append(annotation)
    overlaps, missed, wrong, false_positive, total = [], 0, 0, 0, 0
    for filename, item in manifest.items():
        available = []
        for obj in item["objects"]:
            if obj.get("model_name") not in MODEL_CLASSES:
                continue
            box = obj.get("visible_box") or obj["amodal_box"]
            available.append({"bbox": [box[0], box[1], box[2] - box[0], box[3] - box[1]],
                              "category_id": MODEL_CLASSES.index(obj["model_name"]) + 1})
        for truth in manual.get(filename, []):
            total += 1
            if not available:
                missed += 1
                continue
            best = max(range(len(available)), key=lambda index: iou(truth["bbox"], available[index]["bbox"]))
            match = available.pop(best)
            overlap = iou(truth["bbox"], match["bbox"])
            if overlap < 0.1:
                missed += 1
                continue
            overlaps.append(overlap)
            if match["category_id"] != truth["category_id"]:
                wrong += 1
        false_positive += len(available)
    overlaps.sort()
    report = {"matched": len(overlaps), "auto_instances": total,
              "median_iou": statistics.median(overlaps) if overlaps else 0.0,
              "p10_iou": overlaps[int(0.1 * (len(overlaps) - 1))] if overlaps else 0.0,
              "wrong_class_rate": wrong / total if total else 0.0,
              "miss_rate": missed / total if total else 0.0,
              "false_positive_count": false_positive}
    report["pass"] = (report["median_iou"] >= 0.85 and report["p10_iou"] >= 0.65
                      and report["wrong_class_rate"] < 0.01 and report["miss_rate"] < 0.02)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["pass"] else 2)


if __name__ == "__main__":
    main()
