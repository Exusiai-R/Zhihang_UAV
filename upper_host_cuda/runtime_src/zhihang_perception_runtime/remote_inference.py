"""Strict HTTP/JPEG contract for an optional upper-host GPU detector."""

from dataclasses import dataclass
import json
import math
import time
from typing import Callable, Mapping, Optional, Sequence, Tuple
from urllib import error, parse, request
import uuid

from .model_contract import DEFAULT_MODEL_CONTRACT, ModelContract
from .target_semantics import CLASS_NAMES


PROTOCOL_VERSION = 1
MAX_RESPONSE_BYTES = 1024 * 1024


class RemoteInferenceError(RuntimeError):
    """Network, server, or response-contract failure."""


@dataclass(frozen=True)
class RemoteDetection:
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class RemoteResult:
    uav_id: str
    stamp_ns: int
    request_id: str
    detections: Tuple[RemoteDetection, ...]
    image_width: int
    image_height: int
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    round_trip_ms: float
    model_name: str
    model_sha256: str


@dataclass(frozen=True)
class RemoteHealth:
    ready: bool
    provider: str
    model_name: str
    model_sha256: str


Transport = Callable[[str, str, Mapping[str, str], bytes, float, int], Tuple[int, bytes]]


def _default_transport(method: str, url: str, headers: Mapping[str, str],
                       body: bytes, timeout_sec: float,
                       max_response_bytes: int) -> Tuple[int, bytes]:
    req = request.Request(url, data=body if method != "GET" else None,
                          headers=dict(headers), method=method)
    try:
        with request.urlopen(req, timeout=timeout_sec) as response:
            payload = response.read(max_response_bytes + 1)
            if len(payload) > max_response_bytes:
                raise RemoteInferenceError("upper-host response exceeds size limit")
            return int(response.status), payload
    except RemoteInferenceError:
        raise
    except error.HTTPError as exc:
        detail = exc.read(512).decode("utf-8", errors="replace")
        raise RemoteInferenceError(
            "upper-host HTTP {}: {}".format(exc.code, detail)) from exc
    except (error.URLError, OSError, TimeoutError) as exc:
        raise RemoteInferenceError("upper-host request failed: {}".format(exc)) from exc


def _finite_number(payload, key: str, *, minimum: float = 0.0) -> float:
    value = payload.get(key)
    if isinstance(value, bool):
        raise RemoteInferenceError("response {} must be numeric".format(key))
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise RemoteInferenceError("response {} must be numeric".format(key)) from exc
    if not math.isfinite(result) or result < minimum:
        raise RemoteInferenceError("response {} is outside its valid range".format(key))
    return result


def _integer(payload, key: str, *, minimum: int = 0) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RemoteInferenceError("response {} must be an integer >= {}".format(
            key, minimum))
    return value


def _json_object(body: bytes):
    try:
        value = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RemoteInferenceError("upper-host response is not valid UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise RemoteInferenceError("upper-host response root must be an object")
    return value


class RemoteInferenceClient:
    """Send JPEG frames and reject stale, mismatched, or malformed results."""

    def __init__(self, base_url: str, timeout_sec: float = 0.30,
                 contract: ModelContract = DEFAULT_MODEL_CONTRACT,
                 transport: Optional[Transport] = None) -> None:
        value = str(base_url).rstrip("/")
        parsed = parse.urlsplit(value)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("base_url cannot contain credentials, query, or fragment")
        if not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
            raise ValueError("timeout_sec must be positive and finite")
        self.base_url = value
        self.timeout_sec = float(timeout_sec)
        self.contract = contract
        self._transport = transport or _default_transport

    def health(self) -> RemoteHealth:
        status, body = self._transport(
            "GET", self.base_url + "/v1/health",
            {"Accept": "application/json", "X-Zhihang-Protocol": str(PROTOCOL_VERSION)},
            b"", self.timeout_sec, MAX_RESPONSE_BYTES)
        if status != 200:
            raise RemoteInferenceError("upper-host health returned HTTP {}".format(status))
        payload = _json_object(body)
        self._validate_common_contract(payload)
        ready = payload.get("ready")
        if type(ready) is not bool:
            raise RemoteInferenceError("health ready must be boolean")
        provider = str(payload.get("provider", "")).strip()
        if not provider:
            raise RemoteInferenceError("health provider must be non-empty")
        return RemoteHealth(
            ready, provider, str(payload["model_name"]),
            str(payload["model_sha256"]))

    def infer(self, *, uav_id: str, stamp_ns: int, image_width: int,
              image_height: int, jpeg: bytes) -> RemoteResult:
        if uav_id not in ("uav0", "uav1", "uav2"):
            raise ValueError("uav_id must be uav0, uav1, or uav2")
        if isinstance(stamp_ns, bool) or not isinstance(stamp_ns, int) or stamp_ns <= 0:
            raise ValueError("stamp_ns must be a positive integer")
        if image_width <= 0 or image_height <= 0:
            raise ValueError("image dimensions must be positive")
        if not isinstance(jpeg, bytes) or len(jpeg) < 4:
            raise ValueError("jpeg must be non-empty bytes")
        if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
            raise ValueError("jpeg does not have valid JPEG boundary markers")
        request_id = uuid.uuid4().hex
        headers = {
            "Accept": "application/json",
            "Content-Type": "image/jpeg",
            "Content-Length": str(len(jpeg)),
            "X-Zhihang-Protocol": str(PROTOCOL_VERSION),
            "X-Zhihang-Request-Id": request_id,
            "X-Zhihang-Uav-Id": uav_id,
            "X-Zhihang-Stamp-Ns": str(stamp_ns),
            "X-Zhihang-Image-Width": str(image_width),
            "X-Zhihang-Image-Height": str(image_height),
            "X-Zhihang-Expected-Model-Sha256": self.contract.sha256,
        }
        started = time.monotonic()
        status, body = self._transport(
            "POST", self.base_url + "/v1/infer", headers, jpeg,
            self.timeout_sec, MAX_RESPONSE_BYTES)
        round_trip_ms = (time.monotonic() - started) * 1000.0
        if status != 200:
            raise RemoteInferenceError("upper-host inference returned HTTP {}".format(status))
        payload = _json_object(body)
        self._validate_common_contract(payload)
        expected = {
            "request_id": request_id,
            "uav_id": uav_id,
            "stamp_ns": stamp_ns,
            "image_width": image_width,
            "image_height": image_height,
        }
        for key, wanted in expected.items():
            if payload.get(key) != wanted:
                raise RemoteInferenceError(
                    "response {} does not match request".format(key))
        rows = payload.get("detections")
        if not isinstance(rows, list) or len(rows) > self.contract.output_shape[1]:
            raise RemoteInferenceError("response detections must be a bounded list")
        detections = tuple(
            self._parse_detection(row, image_width, image_height) for row in rows)
        return RemoteResult(
            uav_id=uav_id,
            stamp_ns=stamp_ns,
            request_id=request_id,
            detections=detections,
            image_width=image_width,
            image_height=image_height,
            preprocess_ms=_finite_number(payload, "preprocess_ms"),
            inference_ms=_finite_number(payload, "inference_ms"),
            postprocess_ms=_finite_number(payload, "postprocess_ms"),
            round_trip_ms=round_trip_ms,
            model_name=str(payload["model_name"]),
            model_sha256=str(payload["model_sha256"]),
        )

    def _validate_common_contract(self, payload) -> None:
        if _integer(payload, "protocol_version", minimum=1) != PROTOCOL_VERSION:
            raise RemoteInferenceError("upper-host protocol version mismatch")
        if payload.get("model_name") != self.contract.filename:
            raise RemoteInferenceError("upper-host model filename mismatch")
        if payload.get("model_sha256") != self.contract.sha256:
            raise RemoteInferenceError("upper-host model SHA256 mismatch")
        if payload.get("class_names") != list(CLASS_NAMES):
            raise RemoteInferenceError("upper-host class order mismatch")
        if payload.get("input_shape") != list(self.contract.input_shape):
            raise RemoteInferenceError("upper-host input shape mismatch")
        if payload.get("output_shape") != list(self.contract.output_shape):
            raise RemoteInferenceError("upper-host output shape mismatch")

    @staticmethod
    def _parse_detection(row, width: int, height: int) -> RemoteDetection:
        if not isinstance(row, dict):
            raise RemoteInferenceError("each detection must be an object")
        class_id = _integer(row, "class_id")
        if class_id >= len(CLASS_NAMES) or row.get("class_name") != CLASS_NAMES[class_id]:
            raise RemoteInferenceError("detection class ID/name mismatch")
        confidence = _finite_number(row, "confidence")
        if confidence > 1.0:
            raise RemoteInferenceError("detection confidence exceeds one")
        x1 = _finite_number(row, "x1")
        y1 = _finite_number(row, "y1")
        x2 = _finite_number(row, "x2")
        y2 = _finite_number(row, "y2")
        if not (x1 < x2 <= width and y1 < y2 <= height):
            raise RemoteInferenceError("detection box is empty or outside the image")
        return RemoteDetection(
            class_id, CLASS_NAMES[class_id], confidence, x1, y1, x2, y2)

