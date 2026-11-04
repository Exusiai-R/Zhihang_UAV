"""Early, source-owned dynamic candidates for bounded reactive follow.

This module is deliberately independent of ROS and simulator truth.  It sits
before the conservative public-track gate so a short person observation can
ask the camera that actually saw it for a second look.  Public scoring output
continues to use the normal motion gate and EKF tracker.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
import math
from typing import Dict, Iterable, Mapping, Sequence, Tuple

from .dynamic_tracker import DynamicMeasurement


@dataclass(frozen=True)
class ProvisionalCandidate:
    class_id: int
    class_name: str
    source_id: str
    position_xy: Tuple[float, float]
    covariance_xy: Tuple[float, float, float, float]
    confidence: float
    hits: int
    first_stamp_ns: int
    last_stamp_ns: int


class ProvisionalCandidateArbiter:
    """Confirm a short local sequence and grant one source temporary ownership."""

    def __init__(
        self,
        source_ids: Sequence[str],
        *,
        enabled_class_ids=(7,),
        required_hits: int = 2,
        association_radius_m: float = 8.0,
        maximum_gap_sec: float = 0.8,
        ownership_timeout_sec: float = 6.0,
        minimum_confidence: float = 0.25,
        maximum_covariance_std_m: float = 5.0,
        static_clearance_m: float = 50.0,
    ):
        self.source_ids = tuple(str(value) for value in source_ids)
        if not self.source_ids or len(set(self.source_ids)) != len(self.source_ids):
            raise ValueError("source_ids must be unique and non-empty")
        self.enabled_class_ids = frozenset(int(value) for value in enabled_class_ids)
        if not self.enabled_class_ids:
            raise ValueError("enabled_class_ids must not be empty")
        if isinstance(required_hits, bool) or int(required_hits) < 2:
            raise ValueError("required_hits must be at least two")
        self.required_hits = int(required_hits)
        values = (
            association_radius_m, maximum_gap_sec, ownership_timeout_sec,
            maximum_covariance_std_m, static_clearance_m,
        )
        if not all(math.isfinite(float(value)) and float(value) > 0.0 for value in values):
            raise ValueError("candidate distance and time limits must be positive")
        if not math.isfinite(float(minimum_confidence)) or not 0.0 <= minimum_confidence <= 1.0:
            raise ValueError("minimum_confidence must be in [0, 1]")
        self.association_radius_m = float(association_radius_m)
        self.maximum_gap_ns = int(float(maximum_gap_sec) * 1e9)
        self.ownership_timeout_ns = int(float(ownership_timeout_sec) * 1e9)
        self.minimum_confidence = float(minimum_confidence)
        self.maximum_covariance_std_m = float(maximum_covariance_std_m)
        self.static_clearance_m = float(static_clearance_m)
        self._history = defaultdict(lambda: deque(maxlen=self.required_hits))
        self._owners = {}

    @staticmethod
    def _static_positions(static_snapshots) -> Tuple[Tuple[float, float], ...]:
        return tuple(
            (float(row.position_xy[0]), float(row.position_xy[1]))
            for row in static_snapshots
            if bool(row.confirmed)
        )

    def update(
        self,
        stamp_ns: int,
        measurements: Iterable[DynamicMeasurement],
        static_snapshots=(),
    ) -> Mapping[str, Tuple[ProvisionalCandidate, ...]]:
        stamp_ns = int(stamp_ns)
        static_positions = self._static_positions(static_snapshots)
        for class_id, (_owner, last_ns) in tuple(self._owners.items()):
            if stamp_ns - last_ns > self.ownership_timeout_ns:
                del self._owners[class_id]

        qualified = []
        for row in measurements:
            if row.class_id not in self.enabled_class_ids:
                continue
            covariance_std = math.sqrt(max(
                0.0, float(row.covariance_xy[0]) + float(row.covariance_xy[3])))
            if row.confidence < self.minimum_confidence or covariance_std > self.maximum_covariance_std_m:
                continue
            if any(math.hypot(
                    row.position_xy[0] - point[0],
                    row.position_xy[1] - point[1]) < self.static_clearance_m
                   for point in static_positions):
                self._history[(row.class_id, row.source_id)].clear()
                if self._owners.get(row.class_id, (None,))[0] == row.source_id:
                    del self._owners[row.class_id]
                continue
            key = (row.class_id, row.source_id)
            history = self._history[key]
            if history and (
                row.stamp_ns - history[-1].stamp_ns > self.maximum_gap_ns
                or math.hypot(
                    row.position_xy[0] - history[-1].position_xy[0],
                    row.position_xy[1] - history[-1].position_xy[1],
                ) > self.association_radius_m
            ):
                history.clear()
            history.append(row)
            if len(history) >= self.required_hits:
                qualified.append(tuple(history))

        output: Dict[str, list] = {source_id: [] for source_id in self.source_ids}
        for history in sorted(
                qualified,
                key=lambda rows: (-sum(row.confidence for row in rows), rows[-1].source_id)):
            latest = history[-1]
            current_owner = self._owners.get(latest.class_id)
            if current_owner is not None and current_owner[0] != latest.source_id:
                continue
            self._owners[latest.class_id] = (latest.source_id, stamp_ns)
            count = float(len(history))
            output[latest.source_id].append(ProvisionalCandidate(
                class_id=latest.class_id,
                class_name=latest.class_name,
                source_id=latest.source_id,
                position_xy=(
                    sum(row.position_xy[0] for row in history) / count,
                    sum(row.position_xy[1] for row in history) / count,
                ),
                covariance_xy=tuple(
                    sum(row.covariance_xy[index] for row in history) / count
                    for index in range(4)
                ),
                confidence=sum(row.confidence for row in history) / count,
                hits=len(history),
                first_stamp_ns=history[0].stamp_ns,
                last_stamp_ns=latest.stamp_ns,
            ))
        return {key: tuple(value) for key, value in output.items()}
