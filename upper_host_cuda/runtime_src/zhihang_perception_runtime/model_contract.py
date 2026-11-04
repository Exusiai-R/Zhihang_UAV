"""Fail-closed validation for the deployed ONNX model contract."""

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

from .target_semantics import CLASS_NAMES, TargetSemanticError, validate_class_names


class ModelContractError(RuntimeError):
    """Raised when a model artifact/session is not the approved deployment model."""


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    model_path = Path(path)
    if not model_path.is_file():
        raise ModelContractError("model file does not exist: {}".format(model_path))
    digest = hashlib.sha256()
    with model_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _static_shape(shape: Sequence[Any], label: str) -> Tuple[int, ...]:
    try:
        normalized = tuple(int(value) for value in shape)
    except (TypeError, ValueError):
        raise ModelContractError("{} must be a fully static integer shape, got {!r}".format(
            label, shape))
    if any(isinstance(value, bool) for value in shape):
        raise ModelContractError("{} contains an invalid boolean dimension".format(label))
    return normalized


def _metadata_names(metadata: Mapping[str, str]) -> Optional[Tuple[str, ...]]:
    encoded = metadata.get("names")
    if encoded is None:
        return None
    try:
        value = ast.literal_eval(encoded)
    except (ValueError, SyntaxError) as exc:
        raise ModelContractError("invalid ONNX class metadata: {}".format(exc))
    if isinstance(value, dict):
        try:
            ordered = tuple(value[index] for index in range(len(value)))
        except (KeyError, TypeError):
            raise ModelContractError("ONNX class metadata keys must be contiguous integers")
    elif isinstance(value, (list, tuple)):
        ordered = tuple(value)
    else:
        raise ModelContractError("ONNX class metadata must be a list or integer-keyed dict")
    try:
        return validate_class_names(ordered)
    except TargetSemanticError as exc:
        raise ModelContractError(str(exc))


@dataclass(frozen=True)
class ModelContract:
    """Immutable description of the only supported online detector interface."""

    filename: str
    sha256: str
    input_shape: Tuple[int, int, int, int] = (1, 3, 960, 960)
    output_shape: Tuple[int, int, int] = (1, 300, 6)
    input_dtype: str = "tensor(float)"
    output_dtype: str = "tensor(float)"
    class_names: Tuple[str, ...] = CLASS_NAMES

    def __post_init__(self) -> None:
        if len(self.sha256) != 64 or any(char not in "0123456789abcdef" for char in self.sha256):
            raise ModelContractError("sha256 must be a lowercase 64-character hexadecimal digest")
        try:
            validate_class_names(self.class_names)
        except TargetSemanticError as exc:
            raise ModelContractError(str(exc))

    def validate_file(self, path: Path) -> str:
        model_path = Path(path)
        if model_path.name != self.filename:
            raise ModelContractError("unexpected model filename {!r}; expected {!r}".format(
                model_path.name, self.filename))
        actual = sha256_file(model_path)
        if actual != self.sha256:
            raise ModelContractError(
                "model SHA256 mismatch: expected {}, got {}".format(self.sha256, actual))
        return actual

    def validate_session(self, session: Any) -> Tuple[str, str]:
        inputs = tuple(session.get_inputs())
        outputs = tuple(session.get_outputs())
        if len(inputs) != 1 or len(outputs) != 1:
            raise ModelContractError(
                "model must expose exactly one input and one output; got {} and {}".format(
                    len(inputs), len(outputs)))

        input_arg, output_arg = inputs[0], outputs[0]
        actual_input_shape = _static_shape(input_arg.shape, "input shape")
        actual_output_shape = _static_shape(output_arg.shape, "output shape")
        if actual_input_shape != self.input_shape:
            raise ModelContractError("input shape mismatch: expected {}, got {}".format(
                self.input_shape, actual_input_shape))
        if actual_output_shape != self.output_shape:
            raise ModelContractError("output shape mismatch: expected {}, got {}".format(
                self.output_shape, actual_output_shape))
        if input_arg.type != self.input_dtype:
            raise ModelContractError("input dtype mismatch: expected {}, got {}".format(
                self.input_dtype, input_arg.type))
        if output_arg.type != self.output_dtype:
            raise ModelContractError("output dtype mismatch: expected {}, got {}".format(
                self.output_dtype, output_arg.type))

        get_modelmeta = getattr(session, "get_modelmeta", None)
        if get_modelmeta is not None:
            model_meta = get_modelmeta()
            metadata = getattr(model_meta, "custom_metadata_map", {}) or {}
            parsed_names = _metadata_names(metadata)
            if parsed_names is None:
                raise ModelContractError("ONNX model is missing required class-name metadata")
        return input_arg.name, output_arg.name

    def validate_output(self, output: np.ndarray) -> np.ndarray:
        array = np.asarray(output)
        if array.shape != self.output_shape:
            raise ModelContractError("runtime output shape mismatch: expected {}, got {}".format(
                self.output_shape, array.shape))
        if array.dtype.kind not in "fc":
            raise ModelContractError("runtime output must be floating point, got {}".format(
                array.dtype))
        if not np.isfinite(array).all():
            raise ModelContractError("runtime output contains NaN or infinite values")
        return array


DEFAULT_MODEL_CONTRACT = ModelContract(
    filename="yolo26n_best_fp32_960.onnx",
    sha256="82bdf80ce6744205f6b7316ba2709c7e5a9a24d5bb722d5cca4f89e1a3c1f42b",
)


REALVIEW_V2_MODEL_CONTRACT = ModelContract(
    filename="yolo26s_realview_v2_epoch60.onnx",
    sha256="d17a08d93d28d7f988d4f548f2a65ea3ec8ec3013013361132a771577d435fc9",
)


AUDITED_MODEL_CONTRACTS = {
    (DEFAULT_MODEL_CONTRACT.filename, DEFAULT_MODEL_CONTRACT.sha256):
        DEFAULT_MODEL_CONTRACT,
    (REALVIEW_V2_MODEL_CONTRACT.filename, REALVIEW_V2_MODEL_CONTRACT.sha256):
        REALVIEW_V2_MODEL_CONTRACT,
}


def audited_model_contract(filename: str, sha256: str) -> ModelContract:
    """Return an explicitly audited contract; reject arbitrary model pairs."""

    key = (str(filename).strip(), str(sha256).strip().lower())
    try:
        return AUDITED_MODEL_CONTRACTS[key]
    except KeyError:
        raise ModelContractError(
            "model filename/SHA256 pair is not in the audited deployment registry")
