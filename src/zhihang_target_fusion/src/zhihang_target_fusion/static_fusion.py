"""Class-aware static-target fusion for world-frame XY observations.

This module deliberately contains no ROS or simulator dependencies.  It is a
small, deterministic baseline that can be exercised with recorded
``WorldObservation`` values before a ROS node is added around it.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np

from .semantics import STATIC_CLASS_IDS, validate_class


# Two separately confirmed vehicle centres cannot physically occupy nearly the
# same point.  The smaller person radius deliberately preserves people standing
# close together.  This is a final defence against one object spawning two
# tracks after a temporary projection jump; it is not the normal association
# gate.
_DUPLICATE_MERGE_DISTANCE_BY_CLASS_M = {
    0: 3.0,
    1: 3.0,
    2: 3.0,
    3: 0.75,
    4: 3.0,
    5: 3.5,
}
_DUPLICATE_MAX_TIME_GAP_NS = 2_000_000_000


def _position_xy(values: Sequence[float]) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (2,) or not np.all(np.isfinite(result)):
        raise ValueError("position_xy must contain two finite values")
    return result


def _covariance_xy(values: Sequence[float]) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.shape == (4,):
        result = result.reshape(2, 2)
    if result.shape != (2, 2) or not np.all(np.isfinite(result)):
        raise ValueError("covariance_xy must contain a finite 2x2 matrix")
    result = 0.5 * (result + result.T)
    if float(np.min(np.linalg.eigvalsh(result))) <= 0.0:
        raise ValueError("covariance_xy must be positive definite")
    return result


def _stamp_ns(value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("stamp_ns must be a non-negative integer")
    return value


def _confidence(value: float) -> float:
    result = float(value)
    if not np.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError("confidence must be finite and in [0, 1]")
    return result


@dataclass(frozen=True)
class StaticMeasurement:
    stamp_ns: int
    class_id: int
    class_name: str
    position_xy: Tuple[float, float]
    covariance_xy: Tuple[float, float, float, float]
    confidence: float = 1.0
    source_id: str = ""

    def __post_init__(self):
        validate_class(self.class_id, self.class_name)
        if self.class_id not in STATIC_CLASS_IDS:
            raise ValueError("static fusion accepts only class IDs 0 through 5")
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
class StaticTargetSnapshot:
    track_id: int
    class_id: int
    class_name: str
    position_xy: Tuple[float, float]
    covariance_xy: Tuple[float, float, float, float]
    confidence: float
    hits: int
    confirmed: bool
    first_stamp_ns: int
    last_stamp_ns: int
    source_count: int = 1
    mean_confidence: float = 1.0


@dataclass
class _StaticTrack:
    track_id: int
    class_id: int
    class_name: str
    position: np.ndarray
    covariance: np.ndarray
    confidence: float
    hits: int
    first_stamp_ns: int
    last_stamp_ns: int
    confidence_sum: float
    measurement_count: int
    source_ids: set


class StaticTargetFusion:
    """Fuse repeated, same-class observations into stable target snapshots."""

    def __init__(self, distance_gate_m: float = 2.5, confirm_hits: int = 3):
        if not np.isfinite(distance_gate_m) or distance_gate_m <= 0.0:
            raise ValueError("distance_gate_m must be positive and finite")
        if not isinstance(confirm_hits, int) or isinstance(confirm_hits, bool) or confirm_hits < 3:
            raise ValueError("confirm_hits must be an integer of at least three")
        self.distance_gate_m = float(distance_gate_m)
        self.confirm_hits = confirm_hits
        self._tracks: Dict[int, _StaticTrack] = {}
        # Track pairs observed as distinct detections by the same camera in a
        # single frame are real separate objects.  Preserve that evidence for
        # the lifetime of the tracks so the overlap clean-up cannot collapse
        # two closely parked vehicles.
        self._coobserved_pairs = set()
        self._next_track_id = 1
        self._last_update_stamp_ns = None

    def __len__(self) -> int:
        return len(self._tracks)

    def clear(self) -> None:
        self._tracks.clear()
        self._coobserved_pairs.clear()
        self._next_track_id = 1
        self._last_update_stamp_ns = None

    def add(self, measurement: StaticMeasurement) -> StaticTargetSnapshot:
        """Add one observation from a strictly newer frame.

        Use :meth:`step` when a frame contains multiple static observations;
        that path performs one-to-one association and prevents two nearby
        objects in one image from counting as repeated confirmation hits.
        """
        if not isinstance(measurement, StaticMeasurement):
            raise TypeError("measurement must be StaticMeasurement")
        self._validate_new_stamp(measurement.stamp_ns)

        observed_position = np.asarray(measurement.position_xy, dtype=np.float64)
        candidates = []
        for track in self._tracks.values():
            if track.class_id != measurement.class_id:
                continue
            distance = float(np.linalg.norm(track.position - observed_position))
            if distance <= self.distance_gate_m:
                candidates.append((distance, track.track_id))

        if candidates:
            _, track_id = min(candidates)
            track = self._tracks[track_id]
            self._fuse(track, measurement)
        else:
            track = self._create_track(measurement)
        self._consolidate_confirmed_duplicates()
        self._last_update_stamp_ns = measurement.stamp_ns
        # Consolidation always retains the lower track ID.  Resolve the track
        # containing this measurement after a possible merge.
        if track.track_id not in self._tracks:
            track = min(
                (
                    item for item in self._tracks.values()
                    if item.class_id == measurement.class_id
                ),
                key=lambda item: float(np.linalg.norm(
                    item.position - observed_position)),
            )
        return self._snapshot(track)

    def step(self, stamp_ns: int, measurements: Iterable[StaticMeasurement]) \
            -> Tuple[StaticTargetSnapshot, ...]:
        """Fuse one frame as a class-aware, one-to-one association batch."""
        normalized_stamp = _stamp_ns(stamp_ns)
        self._validate_new_stamp(normalized_stamp)
        items = tuple(measurements)
        for measurement in items:
            if not isinstance(measurement, StaticMeasurement):
                raise TypeError("measurements must contain StaticMeasurement values")
            if measurement.stamp_ns != normalized_stamp:
                raise ValueError("all measurements must match the step timestamp")

        candidates = []
        for track in self._tracks.values():
            for index, measurement in enumerate(items):
                if track.class_id != measurement.class_id:
                    continue
                position = np.asarray(measurement.position_xy, dtype=np.float64)
                distance = float(np.linalg.norm(track.position - position))
                if distance <= self.distance_gate_m:
                    candidates.append((distance, track.track_id, index))
        candidates.sort(key=lambda value: (value[0], value[1], value[2]))

        # A track may receive simultaneous independent evidence from multiple
        # UAVs, but never two detections from the same source/frame.  This keeps
        # nearby same-class objects in one image distinct while allowing true
        # cross-UAV fusion at an identical simulation timestamp.
        matched_track_sources = set()
        matched_measurements = set()
        measurement_tracks = {}
        for _, track_id, measurement_index in candidates:
            measurement = items[measurement_index]
            pair = (track_id, measurement.source_id)
            if pair in matched_track_sources or measurement_index in matched_measurements:
                continue
            self._fuse(self._tracks[track_id], measurement)
            matched_track_sources.add(pair)
            matched_measurements.add(measurement_index)
            measurement_tracks[measurement_index] = track_id
        for index, measurement in enumerate(items):
            if index in matched_measurements:
                continue
            observed_position = np.asarray(measurement.position_xy, dtype=np.float64)
            late_candidates = []
            for track in self._tracks.values():
                pair = (track.track_id, measurement.source_id)
                if pair in matched_track_sources or track.class_id != measurement.class_id:
                    continue
                distance = float(np.linalg.norm(track.position - observed_position))
                if distance <= self.distance_gate_m:
                    late_candidates.append((distance, track.track_id))
            if late_candidates:
                _, track_id = min(late_candidates)
                self._fuse(self._tracks[track_id], measurement)
            else:
                track_id = self._create_track(measurement).track_id
            matched_track_sources.add((track_id, measurement.source_id))
            measurement_tracks[index] = track_id

        # Same-source, same-frame detections assigned to distinct tracks are
        # direct visual proof that those tracks represent different objects.
        tracks_by_source = defaultdict(set)
        for measurement_index, track_id in measurement_tracks.items():
            tracks_by_source[items[measurement_index].source_id].add(track_id)
        for track_ids in tracks_by_source.values():
            for first_id, second_id in combinations(sorted(track_ids), 2):
                self._coobserved_pairs.add((first_id, second_id))
        self._consolidate_confirmed_duplicates()
        self._last_update_stamp_ns = normalized_stamp
        return self.export_snapshot(confirmed_only=False)

    def _consolidate_confirmed_duplicates(self) -> None:
        """Merge only physically impossible same-class confirmed overlaps."""

        while True:
            candidates = []
            tracks = tuple(self._tracks.values())
            for offset, first in enumerate(tracks):
                if first.hits < self.confirm_hits:
                    continue
                for second in tracks[offset + 1:]:
                    if (
                        second.hits < self.confirm_hits
                        or first.class_id != second.class_id
                    ):
                        continue
                    protected_pair = tuple(sorted(
                        (first.track_id, second.track_id)))
                    if protected_pair in self._coobserved_pairs:
                        continue
                    # A projection jump can end one track and start another on
                    # the next camera frame.  Permit only overlapping lives or
                    # a short hand-off; unrelated visits minutes apart must not
                    # be collapsed merely because their final positions agree.
                    overlap_end = min(
                        first.last_stamp_ns, second.last_stamp_ns)
                    overlap_start = max(
                        first.first_stamp_ns, second.first_stamp_ns)
                    if overlap_start > overlap_end:
                        time_gap_ns = overlap_start - overlap_end
                    else:
                        time_gap_ns = 0
                    if time_gap_ns > _DUPLICATE_MAX_TIME_GAP_NS:
                        continue
                    distance = float(np.linalg.norm(
                        first.position - second.position))
                    threshold = _DUPLICATE_MERGE_DISTANCE_BY_CLASS_M[
                        first.class_id]
                    if distance <= threshold:
                        candidates.append((distance, first.track_id, second.track_id))
            if not candidates:
                return
            _distance, first_id, second_id = min(candidates)
            primary_id, duplicate_id = sorted((first_id, second_id))
            primary = self._tracks[primary_id]
            duplicate = self._tracks[duplicate_id]
            first_weight = float(primary.hits)
            second_weight = float(duplicate.hits)
            total_weight = first_weight + second_weight
            position = (
                first_weight * primary.position
                + second_weight * duplicate.position
            ) / total_weight
            first_delta = primary.position - position
            second_delta = duplicate.position - position
            # A covariance mixture keeps the disagreement visible instead of
            # claiming false precision from correlated duplicate detections.
            covariance = (
                first_weight * (
                    primary.covariance + np.outer(first_delta, first_delta))
                + second_weight * (
                    duplicate.covariance + np.outer(second_delta, second_delta))
            ) / total_weight
            primary.position = position
            primary.covariance = 0.5 * (covariance + covariance.T)
            primary.confidence = max(primary.confidence, duplicate.confidence)
            primary.confidence_sum += duplicate.confidence_sum
            primary.measurement_count += duplicate.measurement_count
            primary.source_ids.update(duplicate.source_ids)
            primary.hits = max(primary.hits, duplicate.hits)
            primary.first_stamp_ns = min(
                primary.first_stamp_ns, duplicate.first_stamp_ns)
            primary.last_stamp_ns = max(
                primary.last_stamp_ns, duplicate.last_stamp_ns)
            del self._tracks[duplicate_id]
            remapped_pairs = set()
            for first, second in self._coobserved_pairs:
                first = primary_id if first == duplicate_id else first
                second = primary_id if second == duplicate_id else second
                if first != second:
                    remapped_pairs.add(tuple(sorted((first, second))))
            self._coobserved_pairs = remapped_pairs

    def _validate_new_stamp(self, stamp_ns: int) -> None:
        if (self._last_update_stamp_ns is not None
                and stamp_ns <= self._last_update_stamp_ns):
            raise ValueError("static fusion timestamps must be strictly increasing")

    def export_snapshot(self, confirmed_only: bool = True) -> Tuple[StaticTargetSnapshot, ...]:
        snapshots = []
        for track_id in sorted(self._tracks):
            snapshot = self._snapshot(self._tracks[track_id])
            if confirmed_only and not snapshot.confirmed:
                continue
            snapshots.append(snapshot)
        return tuple(snapshots)

    def _create_track(self, measurement: StaticMeasurement) -> _StaticTrack:
        track = _StaticTrack(
            track_id=self._next_track_id,
            class_id=measurement.class_id,
            class_name=measurement.class_name,
            position=np.asarray(measurement.position_xy, dtype=np.float64),
            covariance=np.asarray(measurement.covariance_xy, dtype=np.float64).reshape(2, 2),
            confidence=measurement.confidence,
            hits=1,
            first_stamp_ns=measurement.stamp_ns,
            last_stamp_ns=measurement.stamp_ns,
            confidence_sum=measurement.confidence,
            measurement_count=1,
            source_ids={measurement.source_id} if measurement.source_id else set(),
        )
        self._tracks[track.track_id] = track
        self._next_track_id += 1
        return track

    @staticmethod
    def _fuse(track: _StaticTrack, measurement: StaticMeasurement) -> None:
        is_new_epoch = measurement.stamp_ns > track.last_stamp_ns
        observed_position = np.asarray(measurement.position_xy, dtype=np.float64)
        observed_covariance = np.asarray(measurement.covariance_xy, dtype=np.float64).reshape(2, 2)
        track_information = np.linalg.inv(track.covariance)
        observed_information = np.linalg.inv(observed_covariance)
        covariance = np.linalg.inv(track_information + observed_information)
        position = covariance @ (
            track_information @ track.position + observed_information @ observed_position
        )

        track.position = position
        track.covariance = 0.5 * (covariance + covariance.T)
        # Independent-evidence confidence union; bounded and monotonic.
        track.confidence = 1.0 - (1.0 - track.confidence) * (1.0 - measurement.confidence)
        track.confidence_sum += measurement.confidence
        track.measurement_count += 1
        if measurement.source_id:
            track.source_ids.add(measurement.source_id)
        # Multiple UAVs at one timestamp improve covariance/confidence but count
        # as one temporal confirmation epoch.  Correlated model errors must not
        # become confirmed from a single camera instant.
        if is_new_epoch:
            track.hits += 1
        track.first_stamp_ns = min(track.first_stamp_ns, measurement.stamp_ns)
        track.last_stamp_ns = max(track.last_stamp_ns, measurement.stamp_ns)

    def _snapshot(self, track: _StaticTrack) -> StaticTargetSnapshot:
        return StaticTargetSnapshot(
            track_id=track.track_id,
            class_id=track.class_id,
            class_name=track.class_name,
            position_xy=tuple(float(value) for value in track.position),
            covariance_xy=tuple(float(value) for value in track.covariance.reshape(-1)),
            confidence=float(track.confidence),
            hits=track.hits,
            confirmed=track.hits >= self.confirm_hits,
            first_stamp_ns=track.first_stamp_ns,
            last_stamp_ns=track.last_stamp_ns,
            source_count=max(1, len(track.source_ids)),
            mean_confidence=(
                track.confidence_sum / float(track.measurement_count)),
        )
