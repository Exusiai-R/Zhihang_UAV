"""Offline-only cache for throttling Gazebo model-state commands."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, Mapping, Tuple


@dataclass(frozen=True)
class TruthPose:
    name: str
    position: Tuple[float, float, float]
    orientation: Tuple[float, float, float, float]


class TruthPoseCache:
    def __init__(self, accepted_names: Iterable[str]) -> None:
        names = tuple(str(value).strip() for value in accepted_names)
        if not names or any(not value for value in names) or len(set(names)) != len(names):
            raise ValueError("accepted truth model names must be unique and non-empty")
        self._accepted = frozenset(names)
        self._poses: Dict[str, TruthPose] = {}

    def update(self, name: str, position, orientation) -> bool:
        if name not in self._accepted:
            return False
        p = tuple(float(value) for value in position)
        q = tuple(float(value) for value in orientation)
        if len(p) != 3 or len(q) != 4 or not all(math.isfinite(value) for value in p + q):
            raise ValueError("truth pose must be finite")
        norm = math.sqrt(sum(value * value for value in q))
        if not 0.9 <= norm <= 1.1:
            raise ValueError("truth orientation is not normalized")
        self._poses[name] = TruthPose(name, p, q)
        return True

    def snapshot(self) -> Tuple[TruthPose, ...]:
        return tuple(self._poses[name] for name in sorted(self._poses))
