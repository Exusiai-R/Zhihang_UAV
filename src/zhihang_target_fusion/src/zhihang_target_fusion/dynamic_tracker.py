"""Class-aware constant-velocity EKF tracker for dynamic target classes."""

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

from .semantics import DYNAMIC_CLASS_IDS, validate_class
from .static_fusion import _confidence, _covariance_xy, _position_xy, _stamp_ns


@dataclass(frozen=True)
class DynamicMeasurement:
    stamp_ns: int
    class_id: int
    class_name: str
    position_xy: Tuple[float, float]
    covariance_xy: Tuple[float, float, float, float]
    confidence: float = 1.0
    source_id: str = ""

    def __post_init__(self):
        validate_class(self.class_id, self.class_name)
        if self.class_id not in DYNAMIC_CLASS_IDS:
            raise ValueError("dynamic tracker accepts only class IDs 6 and 7")
        _stamp_ns(self.stamp_ns)
        _position_xy(self.position_xy)
        _covariance_xy(self.covariance_xy)
        _confidence(self.confidence)
        if not isinstance(self.source_id, str):
            raise TypeError("source_id must be a string")

    @classmethod
    def create(
        cls,
        stamp_ns: int,
        class_id: int,
        class_name: str,
        position_xy: Sequence[float],
        covariance_xy: Sequence[float],
        confidence: float = 1.0,
        source_id: str = "",
    ):
        position = _position_xy(position_xy)
        covariance = _covariance_xy(covariance_xy)
        return cls(
            _stamp_ns(stamp_ns),
            class_id,
            class_name,
            tuple(float(value) for value in position),
            tuple(float(value) for value in covariance.reshape(-1)),
            _confidence(confidence),
            str(source_id),
        )


@dataclass(frozen=True)
class DynamicTrackSnapshot:
    track_id: int
    class_id: int
    class_name: str
    position_xy: Tuple[float, float]
    velocity_xy: Tuple[float, float]
    covariance: Tuple[float, ...]
    confidence: float
    hits: int
    misses: int
    confirmed: bool
    first_stamp_ns: int
    first_position_xy: Tuple[float, float]
    last_observation_stamp_ns: int
    last_observed_position_xy: Tuple[float, float]
    state_stamp_ns: int


@dataclass
class _DynamicTrack:
    track_id: int
    class_id: int
    class_name: str
    state: np.ndarray
    covariance: np.ndarray
    confidence: float
    hits: int
    misses: int
    first_stamp_ns: int
    first_position: np.ndarray
    last_observation_stamp_ns: int
    last_observed_position: np.ndarray
    state_stamp_ns: int


class DynamicTargetTracker:
    """Track class 6/7 targets using a world-XY constant-velocity EKF.

    ``step`` consumes all observations belonging to one timestamp.  Timestamps
    must be strictly increasing, which prevents old simulation runs or delayed
    frames from corrupting live tracks.
    """

    _H = np.asarray([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    _I = np.eye(4, dtype=np.float64)

    def __init__(
        self,
        process_acceleration_std: float = 1.5,
        initial_velocity_std: float = 5.0,
        mahalanobis_gate_sq: float = 9.21,
        confirm_hits: int = 3,
        max_misses: int = 3,
        max_coast_sec: Optional[float] = None,
    ):
        positive_values = (process_acceleration_std, initial_velocity_std, mahalanobis_gate_sq)
        if not all(np.isfinite(value) and value > 0.0 for value in positive_values):
            raise ValueError("tracker noise and gate values must be positive and finite")
        if not isinstance(confirm_hits, int) or isinstance(confirm_hits, bool) or confirm_hits < 3:
            raise ValueError("confirm_hits must be an integer of at least three")
        if (
            not isinstance(max_misses, int)
            or isinstance(max_misses, bool)
            or max_misses not in (2, 3)
        ):
            raise ValueError("max_misses must be either two or three")
        self.process_acceleration_std = float(process_acceleration_std)
        self.initial_velocity_std = float(initial_velocity_std)
        self.mahalanobis_gate_sq = float(mahalanobis_gate_sq)
        self.confirm_hits = confirm_hits
        self.max_misses = max_misses
        self.max_coast_sec = (
            float(max_misses) if max_coast_sec is None else float(max_coast_sec))
        if not np.isfinite(self.max_coast_sec) or self.max_coast_sec <= 0.0:
            raise ValueError("max_coast_sec must be positive and finite")
        # ``misses`` remains a compact diagnostic/state field.  Deletion is
        # based solely on ROS elapsed time, not on how many source batches were
        # empty.  This prevents three cameras from aging a track three times as
        # fast as the original single-camera runtime.
        self._miss_period_sec = self.max_coast_sec / float(self.max_misses)
        self._tracks: Dict[int, _DynamicTrack] = {}
        self._next_track_id = 1
        self._last_step_stamp_ns = None

    def __len__(self) -> int:
        return len(self._tracks)

    def clear(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1
        self._last_step_stamp_ns = None

    def step(
        self,
        stamp_ns: int,
        measurements: Iterable[DynamicMeasurement],
    ) -> Tuple[DynamicTrackSnapshot, ...]:
        stamp_ns = _stamp_ns(stamp_ns)
        if self._last_step_stamp_ns is not None and stamp_ns <= self._last_step_stamp_ns:
            raise ValueError("dynamic tracker timestamps must be strictly increasing")
        items = tuple(measurements)
        for measurement in items:
            if not isinstance(measurement, DynamicMeasurement):
                raise TypeError("measurements must contain DynamicMeasurement values")
            if measurement.stamp_ns != stamp_ns:
                raise ValueError("all measurements must match the step timestamp")

        # Validation above is intentionally complete before any state mutation.
        for track in self._tracks.values():
            self._predict(track, stamp_ns)

        associations = self._associate(items)
        matched_tracks = set()
        matched_track_sources = set()
        matched_measurements = set()
        for _, track_id, measurement_index in associations:
            measurement = items[measurement_index]
            pair = (track_id, measurement.source_id)
            if pair in matched_track_sources or measurement_index in matched_measurements:
                continue
            self._correct(self._tracks[track_id], measurement)
            matched_tracks.add(track_id)
            matched_track_sources.add(pair)
            matched_measurements.add(measurement_index)

        for index, measurement in enumerate(items):
            if index in matched_measurements:
                continue
            late_candidates = []
            for track in self._tracks.values():
                pair = (track.track_id, measurement.source_id)
                if pair in matched_track_sources or track.class_id != measurement.class_id:
                    continue
                mahalanobis_sq = self._mahalanobis_sq(track, measurement)
                if mahalanobis_sq <= self.mahalanobis_gate_sq:
                    late_candidates.append((mahalanobis_sq, track.track_id))
            if late_candidates:
                _, track_id = min(late_candidates)
                self._correct(self._tracks[track_id], measurement)
            else:
                self._create_track(measurement)
                track_id = self._next_track_id - 1
            matched_tracks.add(track_id)
            matched_track_sources.add((track_id, measurement.source_id))

        for track_id, track in list(self._tracks.items()):
            if track_id in matched_tracks:
                continue
            coast_sec = float(stamp_ns - track.last_observation_stamp_ns) * 1e-9
            if coast_sec > self.max_coast_sec:
                del self._tracks[track_id]
                continue
            track.misses = min(
                self.max_misses,
                int(coast_sec / self._miss_period_sec),
            )

        self._last_step_stamp_ns = stamp_ns
        return self.export_snapshot(confirmed_only=False)

    def export_snapshot(self, confirmed_only: bool = True) -> Tuple[DynamicTrackSnapshot, ...]:
        snapshots = []
        for track_id in sorted(self._tracks):
            snapshot = self._snapshot(self._tracks[track_id])
            if confirmed_only and not snapshot.confirmed:
                continue
            snapshots.append(snapshot)
        return tuple(snapshots)

    def _predict(self, track: _DynamicTrack, stamp_ns: int) -> None:
        dt = float(stamp_ns - track.state_stamp_ns) * 1e-9
        if dt <= 0.0:
            raise ValueError("track prediction requires positive elapsed time")
        transition = np.asarray([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        dt2 = dt * dt
        acceleration_map = np.asarray([
            [0.5 * dt2, 0.0],
            [0.0, 0.5 * dt2],
            [dt, 0.0],
            [0.0, dt],
        ], dtype=np.float64)
        process_noise = (
            self.process_acceleration_std * self.process_acceleration_std
        ) * (acceleration_map @ acceleration_map.T)
        track.state = transition @ track.state
        track.covariance = transition @ track.covariance @ transition.T + process_noise
        track.covariance = 0.5 * (track.covariance + track.covariance.T)
        track.state_stamp_ns = stamp_ns

    def _associate(self, measurements: Tuple[DynamicMeasurement, ...]):
        candidates = []
        for track in self._tracks.values():
            for index, measurement in enumerate(measurements):
                if track.class_id != measurement.class_id:
                    continue
                mahalanobis_sq = self._mahalanobis_sq(track, measurement)
                if mahalanobis_sq <= self.mahalanobis_gate_sq:
                    candidates.append((mahalanobis_sq, track.track_id, index))
        candidates.sort(key=lambda value: (value[0], value[1], value[2]))
        return candidates

    def _mahalanobis_sq(
        self, track: _DynamicTrack, measurement: DynamicMeasurement
    ) -> float:
        innovation = (
            np.asarray(measurement.position_xy, dtype=np.float64)
            - self._H @ track.state
        )
        observed_covariance = np.asarray(
            measurement.covariance_xy, dtype=np.float64
        ).reshape(2, 2)
        innovation_covariance = (
            self._H @ track.covariance @ self._H.T + observed_covariance)
        return float(
            innovation.T @ np.linalg.solve(innovation_covariance, innovation))

    def _correct(self, track: _DynamicTrack, measurement: DynamicMeasurement) -> None:
        is_new_epoch = measurement.stamp_ns > track.last_observation_stamp_ns
        position = np.asarray(measurement.position_xy, dtype=np.float64)
        observed_covariance = np.asarray(measurement.covariance_xy, dtype=np.float64).reshape(2, 2)
        innovation = position - self._H @ track.state
        innovation_covariance = self._H @ track.covariance @ self._H.T + observed_covariance
        gain = np.linalg.solve(innovation_covariance, self._H @ track.covariance).T
        track.state = track.state + gain @ innovation
        # Joseph form preserves positive semi-definiteness under roundoff.
        residual_operator = self._I - gain @ self._H
        covariance = (
            residual_operator @ track.covariance @ residual_operator.T
            + gain @ observed_covariance @ gain.T
        )
        track.covariance = 0.5 * (covariance + covariance.T)
        track.confidence = 1.0 - (1.0 - track.confidence) * (1.0 - measurement.confidence)
        # Cross-UAV observations at one timestamp refine one epoch; temporal
        # confirmation still requires distinct frames.
        if is_new_epoch:
            track.hits += 1
        track.misses = 0
        track.last_observation_stamp_ns = measurement.stamp_ns
        track.last_observed_position = position

    def _create_track(self, measurement: DynamicMeasurement) -> None:
        observed_covariance = np.asarray(measurement.covariance_xy, dtype=np.float64).reshape(2, 2)
        covariance = np.zeros((4, 4), dtype=np.float64)
        covariance[:2, :2] = observed_covariance
        covariance[2:, 2:] = np.eye(2) * self.initial_velocity_std * self.initial_velocity_std
        position = np.asarray(measurement.position_xy, dtype=np.float64)
        track = _DynamicTrack(
            track_id=self._next_track_id,
            class_id=measurement.class_id,
            class_name=measurement.class_name,
            state=np.asarray([position[0], position[1], 0.0, 0.0], dtype=np.float64),
            covariance=covariance,
            confidence=measurement.confidence,
            hits=1,
            misses=0,
            first_stamp_ns=measurement.stamp_ns,
            first_position=position.copy(),
            last_observation_stamp_ns=measurement.stamp_ns,
            last_observed_position=position.copy(),
            state_stamp_ns=measurement.stamp_ns,
        )
        self._tracks[track.track_id] = track
        self._next_track_id += 1

    def _snapshot(self, track: _DynamicTrack) -> DynamicTrackSnapshot:
        return DynamicTrackSnapshot(
            track_id=track.track_id,
            class_id=track.class_id,
            class_name=track.class_name,
            position_xy=(float(track.state[0]), float(track.state[1])),
            velocity_xy=(float(track.state[2]), float(track.state[3])),
            covariance=tuple(float(value) for value in track.covariance.reshape(-1)),
            confidence=float(track.confidence),
            hits=track.hits,
            misses=track.misses,
            confirmed=track.hits >= self.confirm_hits,
            first_stamp_ns=track.first_stamp_ns,
            first_position_xy=tuple(float(value) for value in track.first_position),
            last_observation_stamp_ns=track.last_observation_stamp_ns,
            last_observed_position_xy=tuple(
                float(value) for value in track.last_observed_position
            ),
            state_stamp_ns=track.state_stamp_ns,
        )
