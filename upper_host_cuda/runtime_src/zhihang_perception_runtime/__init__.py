"""Production perception runtime primitives.

This package deliberately contains no dataset-generation or simulator-truth
dependency.  ROS adapters should remain thin wrappers around these testable
Python components.
"""

from .model_contract import DEFAULT_MODEL_CONTRACT, ModelContract, ModelContractError
from .onnx_detector import Detection, DetectorResult, OnnxDetector
from .remote_inference import (
    PROTOCOL_VERSION,
    RemoteDetection,
    RemoteHealth,
    RemoteInferenceClient,
    RemoteInferenceError,
    RemoteResult,
)
from .target_semantics import CLASS_NAMES, TargetKind, target_kind

__all__ = [
    "CLASS_NAMES",
    "DEFAULT_MODEL_CONTRACT",
    "Detection",
    "DetectorResult",
    "ModelContract",
    "ModelContractError",
    "OnnxDetector",
    "PROTOCOL_VERSION",
    "RemoteDetection",
    "RemoteHealth",
    "RemoteInferenceClient",
    "RemoteInferenceError",
    "RemoteResult",
    "TargetKind",
    "target_kind",
]
