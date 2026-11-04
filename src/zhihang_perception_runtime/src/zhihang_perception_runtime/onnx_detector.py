"""Native ONNX Runtime detector with strict preprocessing and output checks."""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from .letterbox import LetterboxTransform, preprocess_bgr
from .model_contract import DEFAULT_MODEL_CONTRACT, ModelContract, ModelContractError
from .target_semantics import class_name


class OnnxDetectorError(RuntimeError):
    """Raised for detector construction or inference failures."""


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class DetectorResult:
    detections: Tuple[Detection, ...]
    image_width: int
    image_height: int
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    model_name: str
    model_sha256: str


def _create_session(model_path: Path, intra_op_num_threads: int,
                    inter_op_num_threads: int,
                    execution_provider: str) -> Tuple[Any, str]:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise OnnxDetectorError(
            "onnxruntime is required in the isolated inference environment") from exc

    requested = str(execution_provider).strip().lower()
    if requested not in ("cpu", "cuda", "auto"):
        raise ValueError("execution_provider must be cpu, cuda, or auto")
    available = tuple(ort.get_available_providers())
    if requested == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise OnnxDetectorError(
                "CUDAExecutionProvider was requested but is unavailable; "
                "install a compatible onnxruntime-gpu build and NVIDIA driver")
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        selected = "CUDAExecutionProvider"
    elif requested == "auto" and "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        selected = "CUDAExecutionProvider"
    else:
        providers = ["CPUExecutionProvider"]
        selected = "CPUExecutionProvider"

    options = ort.SessionOptions()
    options.intra_op_num_threads = intra_op_num_threads
    options.inter_op_num_threads = inter_op_num_threads
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3
    try:
        session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=providers)
    except Exception as exc:
        raise OnnxDetectorError("failed to open ONNX model: {}".format(exc)) from exc
    active = tuple(session.get_providers())
    if selected not in active:
        raise OnnxDetectorError(
            "ONNX Runtime did not activate requested provider {} (active={})".format(
                selected, active))
    return session, selected


class OnnxDetector:
    """Synchronous detector core; scheduling belongs to the ROS adapter."""

    def __init__(self, model_path: Path, confidence_threshold: float = 0.25,
                 iou_threshold: float = 0.50,
                 cross_class_iou_threshold: float = 0.90,
                 intra_op_num_threads: int = 4, inter_op_num_threads: int = 1,
                 execution_provider: str = "cpu",
                 contract: ModelContract = DEFAULT_MODEL_CONTRACT,
                 session: Optional[Any] = None) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0, 1]")
        if not 0.0 < iou_threshold < 1.0:
            raise ValueError("iou_threshold must be in (0, 1)")
        if not iou_threshold <= cross_class_iou_threshold < 1.0:
            raise ValueError(
                "cross_class_iou_threshold must be in [iou_threshold, 1)")
        if intra_op_num_threads < 1 or inter_op_num_threads < 1:
            raise ValueError("ONNX Runtime thread counts must be positive")

        self.model_path = Path(model_path)
        self.contract = contract
        self.model_sha256 = contract.validate_file(self.model_path)
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.cross_class_iou_threshold = float(cross_class_iou_threshold)
        if session is None:
            self._session, self.execution_provider = _create_session(
                self.model_path, intra_op_num_threads, inter_op_num_threads,
                execution_provider)
        else:
            requested = str(execution_provider).strip().lower()
            if requested not in ("cpu", "cuda", "auto"):
                raise ValueError("execution_provider must be cpu, cuda, or auto")
            self._session = session
            providers = tuple(
                session.get_providers() if hasattr(session, "get_providers") else ())
            self.execution_provider = (
                providers[0] if providers else "injected-test-session")
        try:
            self._input_name, self._output_name = contract.validate_session(self._session)
        except ModelContractError:
            raise
        except Exception as exc:
            raise OnnxDetectorError("failed to inspect ONNX session: {}".format(exc)) from exc

    def warmup(self, runs: int = 1) -> None:
        if runs < 1:
            raise ValueError("warmup runs must be positive")
        tensor = np.zeros(self.contract.input_shape, dtype=np.float32)
        for _ in range(runs):
            outputs = self._session.run([self._output_name], {self._input_name: tensor})
            self._extract_output(outputs)

    def detect(self, image_bgr: np.ndarray) -> DetectorResult:
        if not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3:
            raise OnnxDetectorError("image_bgr must be an HxWx3 numpy array")
        image_height, image_width = image_bgr.shape[:2]

        started = time.perf_counter()
        tensor, transform = preprocess_bgr(
            image_bgr, new_shape=self.contract.input_shape[2:])
        preprocessed = time.perf_counter()
        try:
            outputs = self._session.run(
                [self._output_name], {self._input_name: tensor})
        except Exception as exc:
            raise OnnxDetectorError("ONNX inference failed: {}".format(exc)) from exc
        inferred = time.perf_counter()
        output = self._extract_output(outputs)
        detections = self._postprocess(output, transform)
        finished = time.perf_counter()

        return DetectorResult(
            detections=detections,
            image_width=int(image_width),
            image_height=int(image_height),
            preprocess_ms=(preprocessed - started) * 1000.0,
            inference_ms=(inferred - preprocessed) * 1000.0,
            postprocess_ms=(finished - inferred) * 1000.0,
            model_name=self.model_path.name,
            model_sha256=self.model_sha256,
        )

    def _extract_output(self, outputs: Sequence[np.ndarray]) -> np.ndarray:
        if not isinstance(outputs, (list, tuple)) or len(outputs) != 1:
            raise ModelContractError("runtime must return exactly one output tensor")
        return self.contract.validate_output(outputs[0])

    def _postprocess(self, output: np.ndarray,
                     transform: LetterboxTransform) -> Tuple[Detection, ...]:
        rows = output[0]
        selected = rows[rows[:, 4] >= self.confidence_threshold]
        if selected.size == 0:
            return tuple()

        class_values = selected[:, 5]
        rounded = np.rint(class_values)
        if not np.allclose(class_values, rounded, rtol=0.0, atol=1e-4):
            raise ModelContractError("runtime output contains non-integral class IDs")
        class_ids = rounded.astype(np.int64)
        if np.any(class_ids < 0) or np.any(class_ids >= len(self.contract.class_names)):
            raise ModelContractError("runtime output contains an out-of-range class ID")
        confidences = selected[:, 4]
        if np.any(confidences < 0.0) or np.any(confidences > 1.0):
            raise ModelContractError("runtime output confidence is outside [0, 1]")

        boxes = transform.inverse_xyxy(selected[:, :4], clip=True)
        candidates = []
        for box, confidence, class_id_value in zip(boxes, confidences, class_ids):
            x1, y1, x2, y2 = (float(value) for value in box)
            if x2 <= x1 or y2 <= y1:
                continue
            normalized_id = int(class_id_value)
            candidates.append(Detection(
                class_id=normalized_id,
                class_name=class_name(normalized_id),
                confidence=float(confidence),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            ))
        return self._non_maximum_suppression(candidates)

    @staticmethod
    def _intersection_over_union(first: Detection, second: Detection) -> float:
        left = max(first.x1, second.x1)
        top = max(first.y1, second.y1)
        right = min(first.x2, second.x2)
        bottom = min(first.y2, second.y2)
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        first_area = (first.x2 - first.x1) * (first.y2 - first.y1)
        second_area = (second.x2 - second.x1) * (second.y2 - second.y1)
        union = first_area + second_area - intersection
        return 0.0 if union <= 0.0 else intersection / union

    def _non_maximum_suppression(
            self, detections: Sequence[Detection]) -> Tuple[Detection, ...]:
        """Remove duplicate boxes even when the exported model leaves them in.

        Same-class duplicates use the normal IoU threshold.  Near-identical
        boxes with conflicting classes use a stricter threshold so one object
        cannot become two scored targets while genuine overlaps are retained.
        Sorting is explicit to make bag replay deterministic.
        """

        ordered = sorted(
            enumerate(detections),
            key=lambda row: (-row[1].confidence, row[1].class_id, row[0]),
        )
        kept = []
        for _index, candidate in ordered:
            duplicate = False
            for existing in kept:
                threshold = (
                    self.iou_threshold
                    if candidate.class_id == existing.class_id
                    else self.cross_class_iou_threshold
                )
                if self._intersection_over_union(candidate, existing) > threshold:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(candidate)
        return tuple(kept)
