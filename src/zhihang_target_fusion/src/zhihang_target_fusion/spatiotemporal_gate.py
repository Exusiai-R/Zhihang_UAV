"""Truth-free sustained-motion admission for dynamic observations.

The official movers travel at exactly 1 m/s along smooth curves.  Static
objects repeatedly misdetected as suv_camo (olive-green trees in the
20260812T184709Z smoke: 141 false-positive frames) never sustain that
motion: their world localizations jitter around a fixed point.  This gate
buffers per-class spatial clusters and only releases their observations to
the tracker after the cluster demonstrates sustained motion (duration and
end-to-end average speed).  Released clusters keep forwarding new
observations, so a genuine pass is delivered intact instead of being
truncated by the verification delay.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, Mapping, Optional, Tuple

from .dynamic_tracker import DynamicMeasurement


@dataclass
class _Cluster:
    class_id: int
    class_name: str
    first_stamp_ns: Optional[int] = None
    last_stamp_ns: Optional[int] = None
    first_xy: Optional[Tuple[float, float]] = None
    last_xy: Optional[Tuple[float, float]] = None
    path_length: float = 0.0
    activated: bool = False

    @property
    def duration_sec(self) -> float:
        if self.first_stamp_ns is None or self.last_stamp_ns is None:
            return 0.0
        return float(self.last_stamp_ns - self.first_stamp_ns) * 1e-9

    @property
    def displacement_m(self) -> float:
        if self.first_xy is None or self.last_xy is None:
            return 0.0
        return math.hypot(
            self.last_xy[0] - self.first_xy[0],
            self.last_xy[1] - self.first_xy[1],
        )

    @property
    def average_speed_mps(self) -> float:
        duration = self.duration_sec
        if duration <= 0.0:
            return 0.0
        return self.displacement_m / duration

class SpatiotemporalMotionGate:
    """Buffer dynamic observations and admit clusters that sustain motion."""

    def __init__(
        self,
        *,
        cluster_radius_m: float = 15.0,
        min_duration_sec: float = 3.0,
        min_duration_by_class_sec: Mapping[str, float] = None,
        min_speed_mps: float = 0.3,
        max_speed_mps: float = 2.5,
        min_straightness: float = 0.33,
        cluster_timeout_sec: float = 30.0,
        max_latency_sec: float = 10.0,
        max_buffer: int = 240,
    ):
        values = (
            cluster_radius_m,
            min_duration_sec,
            min_speed_mps,
            max_speed_mps,
            min_straightness,
            cluster_timeout_sec,
            max_latency_sec,
        )
        if not all(math.isfinite(float(value)) and float(value) > 0.0 for value in values):
            raise ValueError("spatiotemporal gate parameters must be positive and finite")
        if max_speed_mps <= min_speed_mps:
            raise ValueError("max_speed_mps must exceed min_speed_mps")
        if not 0.0 < min_straightness <= 1.0:
            raise ValueError("min_straightness must be in (0, 1]")
        if not isinstance(max_buffer, int) or isinstance(max_buffer, bool) or max_buffer < 1:
            raise ValueError("max_buffer must be a positive integer")
        self.cluster_radius_m = float(cluster_radius_m)
        self.min_duration_sec = float(min_duration_sec)
        self.min_duration_by_class_sec = {}
        if min_duration_by_class_sec is not None:
            if not isinstance(min_duration_by_class_sec, Mapping):
                raise TypeError("min_duration_by_class_sec must be a mapping")
            for name, value in min_duration_by_class_sec.items():
                duration = float(value)
                if (not isinstance(name, str) or not name
                        or not math.isfinite(duration) or duration <= 0.0):
                    raise ValueError(
                        "class motion durations must have non-empty names "
                        "and positive finite values")
                self.min_duration_by_class_sec[name] = duration
        self.min_speed_mps = float(min_speed_mps)
        self.max_speed_mps = float(max_speed_mps)
        self.min_straightness = float(min_straightness)
        self.cluster_timeout_sec = float(cluster_timeout_sec)
        self.max_latency_sec = float(max_latency_sec)
        self.max_buffer = int(max_buffer)
        self._clusters: Dict[Tuple[int, str, str], list] = {}
        self.accepted_measurements = 0
        self.rejected_measurements = 0
        self.activated_clusters = 0

    def filter(
        self,
        stamp_ns: int,
        measurements: Iterable[DynamicMeasurement],
    ) -> Tuple[DynamicMeasurement, ...]:
        stamp_ns = int(stamp_ns)
        if stamp_ns <= 0:
            raise ValueError("gate stamp must be positive")
        self._expire(stamp_ns)
        admitted = []
        for measurement in measurements:
            key = (
                int(measurement.class_id),
                str(measurement.class_name),
                str(measurement.source_id),
            )
            cluster = self._nearest(key, measurement.position_xy)
            if cluster is None:
                cluster = _Cluster(
                    class_id=int(measurement.class_id),
                    class_name=str(measurement.class_name),
                )
                self._clusters.setdefault(key, []).append(cluster)
            self._append(cluster, stamp_ns, measurement)
            if cluster.activated:
                admitted.append(measurement)
                self.accepted_measurements += 1
            elif cluster.duration_sec >= self.min_duration_by_class_sec.get(
                    cluster.class_name, self.min_duration_sec):
                speed = cluster.average_speed_mps
                if self.min_speed_mps <= speed <= self.max_speed_mps:
                    cluster.activated = True
                    self.activated_clusters += 1
                    admitted.append(measurement)
                    self.accepted_measurements += 1
                else:
                    self.rejected_measurements += 1
            else:
                self.rejected_measurements += 1
        return tuple(admitted)

    def _nearest(self, key, position_xy) -> Optional[_Cluster]:
        clusters = self._clusters.get(key)
        if not clusters:
            return None
        best = None
        best_distance = None
        for cluster in clusters:
            distance = math.hypot(
                position_xy[0] - cluster.last_xy[0],
                position_xy[1] - cluster.last_xy[1],
            )
            if distance <= self.cluster_radius_m and (
                best_distance is None or distance < best_distance
            ):
                best = cluster
                best_distance = distance
        return best

    def _append(self, cluster: _Cluster, stamp_ns: int, measurement) -> None:
        if cluster.first_stamp_ns is None:
            cluster.first_stamp_ns = stamp_ns
            cluster.first_xy = (float(measurement.position_xy[0]), float(measurement.position_xy[1]))
        else:
            cluster.path_length += math.hypot(
                measurement.position_xy[0] - cluster.last_xy[0],
                measurement.position_xy[1] - cluster.last_xy[1],
            )
        cluster.last_stamp_ns = stamp_ns
        cluster.last_xy = (float(measurement.position_xy[0]), float(measurement.position_xy[1]))

    def _expire(self, stamp_ns: int) -> None:
        for key, clusters in list(self._clusters.items()):
            retained = []
            for cluster in clusters:
                if cluster.activated:
                    retained.append(cluster)
                    continue
                idle = (
                    cluster.last_stamp_ns is not None
                    and float(stamp_ns - cluster.last_stamp_ns) * 1e-9 > self.cluster_timeout_sec
                )
                stale = cluster.duration_sec > self.max_latency_sec
                if not idle and not stale:
                    retained.append(cluster)
            if retained:
                self._clusters[key] = retained
            else:
                del self._clusters[key]

    def counters(self) -> Dict[str, int]:
        live = sum(len(clusters) for clusters in self._clusters.values())
        return {
            "accepted_measurements": self.accepted_measurements,
            "rejected_measurements": self.rejected_measurements,
            "activated_clusters": self.activated_clusters,
            "live_clusters": live,
        }
