#!/usr/bin/env python3
"""CUDA-only upper-host detector implementing the audited Zhihang HTTP API."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
import threading
from typing import Mapping

import cv2
import numpy as np


WORKSPACE = Path(__file__).resolve().parents[2]
RUNTIME_SRC = WORKSPACE / "src/zhihang_perception_runtime/src"
LOCAL_RUNTIME_SRC = Path(__file__).resolve().parent / "runtime_src"
for candidate in (LOCAL_RUNTIME_SRC, RUNTIME_SRC):
    if candidate.is_dir():
        sys.path.insert(0, str(candidate))
        break

from zhihang_perception_runtime.model_contract import audited_model_contract
from zhihang_perception_runtime.onnx_detector import OnnxDetector


PROTOCOL_VERSION = 1
MAX_JPEG_BYTES = 8 * 1024 * 1024
REQUEST_ID_RE = re.compile(r"^[0-9a-f]{32}$")


class RequestError(ValueError):
    pass


def _required(headers: Mapping[str, str], name: str) -> str:
    value = str(headers.get(name, "")).strip()
    if not value:
        raise RequestError("missing header {}".format(name))
    return value


def _positive_int(headers: Mapping[str, str], name: str) -> int:
    raw = _required(headers, name)
    try:
        value = int(raw)
    except ValueError as exc:
        raise RequestError("{} must be an integer".format(name)) from exc
    if value <= 0:
        raise RequestError("{} must be positive".format(name))
    return value


def parse_request_headers(headers: Mapping[str, str], model_sha256: str):
    if _required(headers, "X-Zhihang-Protocol") != str(PROTOCOL_VERSION):
        raise RequestError("protocol version mismatch")
    request_id = _required(headers, "X-Zhihang-Request-Id")
    if not REQUEST_ID_RE.fullmatch(request_id):
        raise RequestError("request id must be 32 lowercase hexadecimal characters")
    uav_id = _required(headers, "X-Zhihang-Uav-Id")
    if uav_id not in ("uav0", "uav1", "uav2"):
        raise RequestError("unknown UAV id")
    expected_sha = _required(headers, "X-Zhihang-Expected-Model-Sha256")
    if expected_sha != model_sha256:
        raise RequestError("model SHA256 mismatch")
    return {
        "request_id": request_id,
        "uav_id": uav_id,
        "stamp_ns": _positive_int(headers, "X-Zhihang-Stamp-Ns"),
        "image_width": _positive_int(headers, "X-Zhihang-Image-Width"),
        "image_height": _positive_int(headers, "X-Zhihang-Image-Height"),
    }


class InferenceState:
    def __init__(self, model_path: Path, confidence: float, iou: float):
        path = Path(model_path).resolve()
        contract = audited_model_contract(path.name, _sha256(path))
        self.detector = OnnxDetector(
            path,
            confidence_threshold=confidence,
            iou_threshold=iou,
            cross_class_iou_threshold=0.90,
            intra_op_num_threads=1,
            inter_op_num_threads=1,
            execution_provider="cuda",
            contract=contract,
        )
        self.detector.warmup(2)
        self.contract = contract
        self.lock = threading.Lock()
        self.provider = self.detector.execution_provider

    def common(self):
        return {
            "protocol_version": PROTOCOL_VERSION,
            "model_name": self.contract.filename,
            "model_sha256": self.contract.sha256,
            "class_names": list(self.contract.class_names),
            "input_shape": list(self.contract.input_shape),
            "output_shape": list(self.contract.output_shape),
        }

    def infer(self, image):
        # A single audited session is shared by all HTTP worker threads.
        with self.lock:
            return self.detector.detect(image)


def _sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ZhihangInference/1"

        def _json(self, status, payload):
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/v1/health":
                self._json(404, {"error": "not found"})
                return
            payload = state.common()
            payload.update(ready=True, provider=state.provider)
            self._json(200, payload)

        def do_POST(self):
            if self.path != "/v1/infer":
                self._json(404, {"error": "not found"})
                return
            try:
                request_meta = parse_request_headers(
                    self.headers, state.contract.sha256)
                if self.headers.get_content_type() != "image/jpeg":
                    raise RequestError("Content-Type must be image/jpeg")
                length = _positive_int(self.headers, "Content-Length")
                if length > MAX_JPEG_BYTES:
                    raise RequestError("JPEG exceeds size limit")
                body = self.rfile.read(length)
                if len(body) != length or not body.startswith(b"\xff\xd8") \
                        or not body.endswith(b"\xff\xd9"):
                    raise RequestError("invalid JPEG payload")
                image = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise RequestError("JPEG decode failed")
                height, width = image.shape[:2]
                if (width, height) != (
                        request_meta["image_width"], request_meta["image_height"]):
                    raise RequestError("decoded image dimensions disagree with headers")
                result = state.infer(image)
                payload = state.common()
                payload.update(request_meta)
                payload.update(
                    preprocess_ms=result.preprocess_ms,
                    inference_ms=result.inference_ms,
                    postprocess_ms=result.postprocess_ms,
                    detections=[{
                        "class_id": row.class_id,
                        "class_name": row.class_name,
                        "confidence": row.confidence,
                        "x1": row.x1, "y1": row.y1,
                        "x2": row.x2, "y2": row.y2,
                    } for row in result.detections],
                )
                self._json(200, payload)
            except RequestError as exc:
                self._json(400, {"error": str(exc)})
            except Exception as exc:
                self._json(500, {"error": "inference failed: {}".format(exc)})

        def log_message(self, fmt, *args):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    return Handler


def create_server(bind: str, port: int, state):
    server = ThreadingHTTPServer((bind, port), make_handler(state))
    server.daemon_threads = True
    return server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be in 1..65535")
    state = InferenceState(args.model, args.confidence, args.iou)
    print(json.dumps({
        "ready": True,
        "bind": args.bind,
        "port": args.port,
        "provider": state.provider,
        "model_name": state.contract.filename,
        "model_sha256": state.contract.sha256,
    }, indent=2))
    create_server(args.bind, args.port, state).serve_forever()


if __name__ == "__main__":
    main()
