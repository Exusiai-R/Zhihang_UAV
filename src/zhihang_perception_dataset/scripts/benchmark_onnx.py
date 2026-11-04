#!/usr/bin/env python3
import argparse
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import psutil


def preprocess(path: Path, size: int):
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(path)
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    resized = cv2.resize(image, (round(w * scale), round(h * scale)))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    y, x = (size - resized.shape[0]) // 2, (size - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    images = sorted((args.dataset / "images/val").glob("*.jpg"))[:args.limit]
    if not images:
        raise SystemExit("validation images missing")
    rss0 = psutil.Process().memory_info().rss
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    timings = []
    for ordinal, path in enumerate(images):
        tensor = preprocess(path, args.imgsz)
        start = time.perf_counter()
        session.run(None, {name: tensor})
        elapsed = (time.perf_counter() - start) * 1000.0
        if ordinal >= 5:
            timings.append(elapsed)
    timings.sort()
    report = {"model": str(args.model), "images": len(images),
              "median_ms": statistics.median(timings),
              "p95_ms": timings[min(len(timings) - 1, int(len(timings) * 0.95))],
              "peak_rss_delta_mib": (psutil.Process().memory_info().rss - rss0) / 1024 ** 2,
              "provider": session.get_providers()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
