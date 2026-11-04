"""ROS-independent metric and evidence guards for P2 evaluation."""

from .guard import EvidenceError, validate_evidence
from .metrics import (
    BoxDetection,
    PointTarget,
    TrackSample,
    class_hungarian_boxes,
    evaluate_dynamic_tracks,
    evaluate_static_tracks,
)

__all__ = [
    "EvidenceError",
    "validate_evidence",
    "BoxDetection",
    "PointTarget",
    "TrackSample",
    "class_hungarian_boxes",
    "evaluate_dynamic_tracks",
    "evaluate_static_tracks",
]
