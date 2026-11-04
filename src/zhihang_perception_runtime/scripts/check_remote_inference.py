#!/usr/bin/env python3
"""Standalone lower-host acceptance check for the upper-host GPU service."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2

from zhihang_perception_runtime.remote_inference import (
    RemoteInferenceClient,
    RemoteInferenceError,
)
from zhihang_perception_runtime.model_contract import (
    DEFAULT_MODEL_CONTRACT,
    audited_model_contract,
)


def _percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(len(ordered) * fraction)))
    return ordered[index]


def main():
    parser = argparse.ArgumentParser(
        description="Validate health, protocol, model contract and real JPEG inference")
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--timeout-sec", type=float, default=0.30)
    parser.add_argument("--jpeg-quality", type=int, default=80)
    parser.add_argument("--p95-limit-ms", type=float, default=100.0)
    parser.add_argument(
        "--model-name", default=DEFAULT_MODEL_CONTRACT.filename,
        help="audited ONNX filename expected from the upper host",
    )
    parser.add_argument(
        "--model-sha256", default=DEFAULT_MODEL_CONTRACT.sha256,
        help="audited ONNX SHA256 expected from the upper host",
    )
    args = parser.parse_args()
    if args.requests < 1:
        parser.error("--requests must be positive")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be in [1, 100]")

    image = cv2.imread(str(args.image))
    if image is None:
        print(json.dumps({"passed": False, "error": "cannot decode test image"}))
        return 3
    height, width = image.shape[:2]
    ok, encoded = cv2.imencode(
        ".jpg", image,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)])
    if not ok:
        print(json.dumps({"passed": False, "error": "JPEG encoding failed"}))
        return 3

    try:
        contract = audited_model_contract(args.model_name, args.model_sha256)
        client = RemoteInferenceClient(
            args.server_url, timeout_sec=args.timeout_sec, contract=contract)
        health = client.health()
        if not health.ready:
            raise RemoteInferenceError("upper-host health reports not ready")
        if health.provider != "CUDAExecutionProvider":
            raise RemoteInferenceError(
                "upper host is not using CUDAExecutionProvider: {}".format(
                    health.provider))

        rows = []
        for index in range(args.requests):
            # Standalone check does not depend on roscore. A fresh positive
            # nanosecond stamp still exercises exact request/response identity.
            stamp_ns = time.time_ns() + index
            result = client.infer(
                uav_id="uav{}".format(index % 3),
                stamp_ns=stamp_ns,
                image_width=width,
                image_height=height,
                jpeg=encoded.tobytes())
            rows.append({
                "request_id": result.request_id,
                "uav_id": result.uav_id,
                "stamp_ns": result.stamp_ns,
                "round_trip_ms": result.round_trip_ms,
                "inference_ms": result.inference_ms,
                "detection_count": len(result.detections),
                "classes": sorted(set(item.class_name for item in result.detections)),
            })
        round_trips = [row["round_trip_ms"] for row in rows]
        inferences = [row["inference_ms"] for row in rows]
        p95 = _percentile(round_trips, 0.95)
        report = {
            "passed": p95 <= args.p95_limit_ms,
            "server_url": args.server_url,
            "provider": health.provider,
            "model_name": health.model_name,
            "model_sha256": health.model_sha256,
            "image": str(args.image.resolve()),
            "image_width": width,
            "image_height": height,
            "jpeg_bytes": len(encoded),
            "request_count": len(rows),
            "round_trip_median_ms": statistics.median(round_trips),
            "round_trip_p95_ms": p95,
            "inference_median_ms": statistics.median(inferences),
            "inference_p95_ms": _percentile(inferences, 0.95),
            "p95_limit_ms": args.p95_limit_ms,
            "last_result": rows[-1],
        }
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if report["passed"] else 2
    except Exception as exc:
        print(json.dumps({
            "passed": False,
            "server_url": args.server_url,
            "error": str(exc),
        }, ensure_ascii=False, indent=2, sort_keys=True))
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
