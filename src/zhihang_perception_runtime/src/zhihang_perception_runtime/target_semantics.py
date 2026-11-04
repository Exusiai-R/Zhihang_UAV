"""Frozen eight-class target semantics used by production perception."""

from enum import Enum
from typing import Iterable, Tuple


CLASS_NAMES: Tuple[str, ...] = (
    "prius_hybrid",
    "car_lexus",
    "car_opel",
    "person_white",
    "prius_hybrid_camo",
    "fire_truck",
    "suv_camo",
    "person_red",
)

STATIC_CLASS_IDS = frozenset(range(0, 6))
DYNAMIC_CLASS_IDS = frozenset((6, 7))


class TargetKind(str, Enum):
    STATIC = "static"
    DYNAMIC = "dynamic"


class TargetSemanticError(ValueError):
    """Raised when a class ID/name violates the frozen runtime mapping."""


def validate_class_id(class_id: int) -> int:
    """Return a normalized class ID or reject non-integral/out-of-range input."""
    if isinstance(class_id, bool) or not isinstance(class_id, int):
        raise TargetSemanticError("class_id must be an integer, got {!r}".format(class_id))
    if not 0 <= class_id < len(CLASS_NAMES):
        raise TargetSemanticError("class_id {} is outside [0, {}]".format(
            class_id, len(CLASS_NAMES) - 1))
    return class_id


def class_name(class_id: int) -> str:
    return CLASS_NAMES[validate_class_id(class_id)]


def class_id(name: str) -> int:
    if not isinstance(name, str):
        raise TargetSemanticError("class name must be a string, got {!r}".format(name))
    try:
        return CLASS_NAMES.index(name)
    except ValueError:
        raise TargetSemanticError("unknown target class {!r}".format(name))


def target_kind(class_id_value: int) -> TargetKind:
    normalized = validate_class_id(class_id_value)
    if normalized in STATIC_CLASS_IDS:
        return TargetKind.STATIC
    if normalized in DYNAMIC_CLASS_IDS:
        return TargetKind.DYNAMIC
    raise AssertionError("validated class ID has no target kind")


def validate_class_names(names: Iterable[str]) -> Tuple[str, ...]:
    normalized = tuple(names)
    if normalized != CLASS_NAMES:
        raise TargetSemanticError(
            "class order mismatch: expected {!r}, got {!r}".format(CLASS_NAMES, normalized))
    return normalized
