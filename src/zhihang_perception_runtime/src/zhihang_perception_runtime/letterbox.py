"""Ultralytics-compatible centered letterbox without an Ultralytics dependency."""

from dataclasses import dataclass
from typing import Sequence, Tuple, Union

import cv2
import numpy as np


Shape = Union[int, Tuple[int, int]]


class LetterboxError(ValueError):
    """Raised for an invalid image or resize request."""


@dataclass(frozen=True)
class LetterboxTransform:
    original_height: int
    original_width: int
    input_height: int
    input_width: int
    resized_height: int
    resized_width: int
    gain: float
    left: int
    top: int

    @property
    def right(self) -> int:
        return self.input_width - self.resized_width - self.left

    @property
    def bottom(self) -> int:
        return self.input_height - self.resized_height - self.top

    def inverse_xyxy(self, boxes: np.ndarray, clip: bool = True) -> np.ndarray:
        result = np.asarray(boxes, dtype=np.float32).copy()
        if result.shape[-1:] != (4,):
            raise LetterboxError("boxes must have final dimension 4, got {}".format(result.shape))
        result[..., (0, 2)] = (result[..., (0, 2)] - float(self.left)) / self.gain
        result[..., (1, 3)] = (result[..., (1, 3)] - float(self.top)) / self.gain
        if clip:
            result[..., (0, 2)] = np.clip(
                result[..., (0, 2)], 0.0, float(self.original_width))
            result[..., (1, 3)] = np.clip(
                result[..., (1, 3)], 0.0, float(self.original_height))
        return result

    def forward_xyxy(self, boxes: np.ndarray) -> np.ndarray:
        result = np.asarray(boxes, dtype=np.float32).copy()
        if result.shape[-1:] != (4,):
            raise LetterboxError("boxes must have final dimension 4, got {}".format(result.shape))
        result[..., (0, 2)] = result[..., (0, 2)] * self.gain + float(self.left)
        result[..., (1, 3)] = result[..., (1, 3)] * self.gain + float(self.top)
        return result


def _normalize_shape(new_shape: Shape) -> Tuple[int, int]:
    if isinstance(new_shape, bool):
        raise LetterboxError("new_shape must contain positive integers")
    if isinstance(new_shape, int):
        normalized = (new_shape, new_shape)
    elif isinstance(new_shape, Sequence) and len(new_shape) == 2:
        normalized = (new_shape[0], new_shape[1])
    else:
        raise LetterboxError("new_shape must be an int or (height, width)")
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer))
           for value in normalized):
        raise LetterboxError("new_shape must contain integer dimensions")
    result = (int(normalized[0]), int(normalized[1]))
    if min(result) <= 0:
        raise LetterboxError("new_shape dimensions must be positive")
    return result


def letterbox(image: np.ndarray, new_shape: Shape = (960, 960),
              color: Tuple[int, int, int] = (114, 114, 114),
              scale_up: bool = True) -> Tuple[np.ndarray, LetterboxTransform]:
    """Resize and symmetrically pad an HWC image to ``new_shape``.

    Padding rounding intentionally mirrors Ultralytics (`round(d - 0.1)` on the
    leading side), which matters when an odd number of pixels is required.
    """
    if not isinstance(image, np.ndarray):
        raise LetterboxError("image must be a numpy array")
    if image.ndim != 3 or image.shape[2] != 3:
        raise LetterboxError("image must have shape HxWx3, got {}".format(image.shape))
    original_height, original_width = int(image.shape[0]), int(image.shape[1])
    if min(original_height, original_width) <= 0:
        raise LetterboxError("image dimensions must be positive")
    input_height, input_width = _normalize_shape(new_shape)

    gain = min(input_height / original_height, input_width / original_width)
    if not scale_up:
        gain = min(gain, 1.0)
    resized_width = int(round(original_width * gain))
    resized_height = int(round(original_height * gain))
    pad_width = input_width - resized_width
    pad_height = input_height - resized_height
    left = int(round(pad_width / 2.0 - 0.1))
    right = int(round(pad_width / 2.0 + 0.1))
    top = int(round(pad_height / 2.0 - 0.1))
    bottom = int(round(pad_height / 2.0 + 0.1))

    resized = image
    if (resized_width, resized_height) != (original_width, original_height):
        resized = cv2.resize(image, (resized_width, resized_height),
                             interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    if padded.shape[:2] != (input_height, input_width):
        raise LetterboxError("internal padding error produced shape {}".format(padded.shape))

    transform = LetterboxTransform(
        original_height=original_height,
        original_width=original_width,
        input_height=input_height,
        input_width=input_width,
        resized_height=resized_height,
        resized_width=resized_width,
        gain=float(gain),
        left=left,
        top=top,
    )
    return padded, transform


def preprocess_bgr(image: np.ndarray, new_shape: Shape = (960, 960)) \
        -> Tuple[np.ndarray, LetterboxTransform]:
    """Convert an OpenCV BGR image to normalized contiguous RGB NCHW FP32."""
    padded, transform = letterbox(image, new_shape=new_shape)
    rgb_chw = padded[:, :, ::-1].transpose(2, 0, 1)
    tensor = np.ascontiguousarray(rgb_chw, dtype=np.float32)[None, ...]
    tensor *= np.float32(1.0 / 255.0)
    return tensor, transform
