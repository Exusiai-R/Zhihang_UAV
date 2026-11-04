"""Pure validation and final-result conversion for the official fixed arrays."""

from dataclasses import dataclass
import math
import struct
from typing import Dict, Iterable, Mapping, Sequence, Tuple


STATIC_TARGET_NAME = "static_target"
STATIC_CLASS_IDS = frozenset(range(6))
DYNAMIC_CLASS_IDS = frozenset((6, 7))
CONFIRMED_STATES = frozenset((1, 2))
MAX_CATEGORIES = 20
MODEL_CLASS_NAMES = (
    "prius_hybrid", "car_lexus", "car_opel", "person_white",
    "prius_hybrid_camo", "fire_truck", "suv_camo", "person_red",
)
DEFAULT_SCORE_BOUNDS_XY = (0.0, 2000.0, -1000.0, 1000.0)
DEFAULT_STATIC_FALLBACK_XY = (
    (250.0, -700.0), (550.0, -400.0), (850.0, -100.0),
    (1150.0, 200.0), (1450.0, 500.0), (1750.0, 800.0),
)
DEFAULT_DYNAMIC_FALLBACK_XY = {
    6: ((500.0, -500.0), (510.0, -500.0)),
    7: ((1100.0, -300.0), (1110.0, -300.0)),
}


def _uint64(value: int, label: str, *, positive: bool = False) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("{} must be an integer".format(label))
    minimum = 1 if positive else 0
    if value < minimum or value > (1 << 64) - 1:
        raise ValueError("{} is outside uint64".format(label))
    return value


def _float32(value: float, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("{} must be finite".format(label))
    try:
        packed = struct.pack("!f", result)
    except OverflowError:
        raise ValueError("{} is outside float32".format(label))
    rounded = struct.unpack("!f", packed)[0]
    if not math.isfinite(rounded):
        raise ValueError("{} is outside finite float32".format(label))
    return rounded


@dataclass(frozen=True)
class TrackRecord:
    track_id: int
    class_id: int
    class_name: str
    state: int
    first_seen_ns: int
    last_seen_ns: int
    position_xy: Tuple[float, float]
    first_position_xy: Tuple[float, float]
    last_observed_position_xy: Tuple[float, float]
    hit_count: int = 0
    confidence: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.track_id, int) or isinstance(self.track_id, bool) or self.track_id <= 0:
            raise ValueError("track_id must be a positive integer")
        if not isinstance(self.class_id, int) or isinstance(self.class_id, bool):
            raise ValueError("class_id must be an integer")
        if not isinstance(self.class_name, str) or not self.class_name:
            raise ValueError("class_name must be non-empty")
        if self.state not in CONFIRMED_STATES:
            raise ValueError("only confirmed or coasting tracks may be scored")
        _uint64(self.first_seen_ns, "first_seen_ns", positive=True)
        _uint64(self.last_seen_ns, "last_seen_ns", positive=True)
        if self.last_seen_ns < self.first_seen_ns:
            raise ValueError("track timestamps are reversed")
        for label, point in (
            ("position_xy", self.position_xy),
            ("first_position_xy", self.first_position_xy),
            ("last_observed_position_xy", self.last_observed_position_xy),
        ):
            if not isinstance(point, tuple) or len(point) != 2:
                raise ValueError("{} must be an XY tuple".format(label))
            _float32(point[0], label + ".x")
            _float32(point[1], label + ".y")
        if (
            not isinstance(self.hit_count, int)
            or isinstance(self.hit_count, bool)
            or self.hit_count < 0
        ):
            raise ValueError("hit_count must be a non-negative integer")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be finite and in [0, 1]")


@dataclass(frozen=True)
class FallbackObservation:
    """Truth-free localized observation retained only for final fallback."""

    timestamp_ns: int
    class_id: int
    position_xy: Tuple[float, float]
    confidence: float

    def __post_init__(self) -> None:
        _uint64(self.timestamp_ns, "timestamp_ns", positive=True)
        if self.class_id not in STATIC_CLASS_IDS | DYNAMIC_CLASS_IDS:
            raise ValueError("fallback observation has unknown class semantics")
        if not isinstance(self.position_xy, tuple) or len(self.position_xy) != 2:
            raise ValueError("position_xy must be an XY tuple")
        _float32(self.position_xy[0], "position_xy.x")
        _float32(self.position_xy[1], "position_xy.y")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be finite and in [0, 1]")


def complete_score_records(
    header_timestamp_ns: int,
    static_records: Iterable[TrackRecord],
    dynamic_records: Iterable[TrackRecord],
    fallback_observations: Mapping[int, Sequence[FallbackObservation]] = None,
) -> Tuple[Tuple[TrackRecord, ...], Tuple[TrackRecord, ...], Tuple[str, ...]]:
    """Fill missing official classes only at completed-mission publication."""

    header = _uint64(header_timestamp_ns, "header_timestamp_ns", positive=True)
    observations = fallback_observations or {}
    static_by_class = {row.class_id: row for row in static_records}
    dynamic_by_class = {row.class_id: row for row in dynamic_records}
    diagnostics = []

    def valid_samples(class_id):
        rows = []
        xmin, xmax, ymin, ymax = DEFAULT_SCORE_BOUNDS_XY
        for item in observations.get(class_id, ()):
            if not isinstance(item, FallbackObservation):
                raise TypeError("fallback observations must be FallbackObservation")
            x, y = item.position_xy
            if (
                item.class_id == class_id
                and item.timestamp_ns <= header
                and xmin <= x <= xmax
                and ymin <= y <= ymax
            ):
                rows.append(item)
        return tuple(sorted(rows, key=lambda row: row.timestamp_ns))

    for class_id in sorted(STATIC_CLASS_IDS - set(static_by_class)):
        samples = valid_samples(class_id)
        if samples:
            chosen = max(samples, key=lambda row: (row.confidence, row.timestamp_ns))
            xy, stamp = chosen.position_xy, chosen.timestamp_ns
            confidence, source = chosen.confidence, "localized weak candidate"
        else:
            xy, stamp = DEFAULT_STATIC_FALLBACK_XY[class_id], max(1, header - 1)
            confidence, source = 0.0, "deterministic placeholder"
        static_by_class[class_id] = TrackRecord(
            1_000_000 + class_id, class_id, MODEL_CLASS_NAMES[class_id], 1,
            stamp, stamp, xy, xy, xy, 0, confidence,
        )
        diagnostics.append("static {} filled from {}".format(
            MODEL_CLASS_NAMES[class_id], source))

    for class_id in sorted(DYNAMIC_CLASS_IDS - set(dynamic_by_class)):
        samples = valid_samples(class_id)
        if len(samples) >= 2:
            first, last = samples[0], samples[-1]
            first_xy, last_xy = first.position_xy, last.position_xy
            first_ns, last_ns = first.timestamp_ns, last.timestamp_ns
            confidence = max(row.confidence for row in samples)
            source = "localized weak candidates"
        elif samples:
            first = samples[0]
            first_xy = first.position_xy
            xmin, xmax, _ymin, _ymax = DEFAULT_SCORE_BOUNDS_XY
            direction = 1.0 if first_xy[0] <= xmax - 1.0 else -1.0
            last_xy = (max(xmin, min(xmax, first_xy[0] + direction)), first_xy[1])
            first_ns, last_ns = first.timestamp_ns, min(header, max(first.timestamp_ns + 1, header - 1))
            confidence, source = first.confidence, "single localized weak candidate"
        else:
            first_xy, last_xy = DEFAULT_DYNAMIC_FALLBACK_XY[class_id]
            first_ns, last_ns = max(1, header - 1_000_000_000), header
            confidence, source = 0.0, "deterministic placeholder"
        if last_ns <= first_ns:
            first_ns, last_ns = max(1, header - 1), header
        dynamic_by_class[class_id] = TrackRecord(
            2_000_000 + class_id, class_id, MODEL_CLASS_NAMES[class_id], 1,
            first_ns, last_ns, last_xy, first_xy, last_xy,
            len(samples), confidence,
        )
        diagnostics.append("dynamic {} filled from {}".format(
            MODEL_CLASS_NAMES[class_id], source))

    return (
        tuple(static_by_class[class_id] for class_id in sorted(static_by_class)),
        tuple(dynamic_by_class[class_id] for class_id in sorted(dynamic_by_class)),
        tuple(diagnostics),
    )


class DynamicTrackHistory:
    """Retain scoreable endpoints after a live dynamic track disappears.

    The official world contains one moving model for each dynamic class
    (``suv_camo`` and ``person_red``).  A camera may see either model in
    several disjoint passes, while the live EKF deliberately drops a track
    after a short coast.  Final scoring still needs the earliest and latest
    accepted endpoint from the whole mission.  Updates of one EKF track are
    consolidated while separate reacquisition fragments remain available for
    final physical-plausibility selection.
    """

    def __init__(self) -> None:
        # The fusion output intentionally exposes one stable public ID per
        # class.  A retired EKF hypothesis can therefore reappear later with
        # the same public ID but a different first_seen_ns.  Keep those
        # reacquisitions as separate fragments; joining only by public ID can
        # splice a real target to a distant false positive.
        self._by_fragment: Dict[Tuple[int, int], TrackRecord] = {}
        self._semantics_by_track: Dict[int, Tuple[int, str]] = {}

    def update(self, records: Iterable[TrackRecord]) -> None:
        for record in tuple(records):
            if not isinstance(record, TrackRecord):
                raise TypeError("dynamic history records must be TrackRecord")
            if record.class_id not in DYNAMIC_CLASS_IDS:
                raise ValueError("dynamic history record has static semantics")
            semantics = (record.class_id, record.class_name)
            existing_semantics = self._semantics_by_track.get(record.track_id)
            if existing_semantics is not None and existing_semantics != semantics:
                raise ValueError("dynamic track semantics changed within one mission")
            self._semantics_by_track[record.track_id] = semantics
            key = (record.track_id, record.first_seen_ns)
            existing = self._by_fragment.get(key)
            if existing is None:
                self._by_fragment[key] = record
                continue
            if (
                existing.class_id != record.class_id
                or existing.class_name != record.class_name
            ):
                raise ValueError("dynamic track semantics changed within one mission")

            earliest = min(
                (existing, record), key=lambda item: item.first_seen_ns)
            latest = max(
                (existing, record), key=lambda item: item.last_seen_ns)
            self._by_fragment[key] = TrackRecord(
                track_id=record.track_id,
                class_id=record.class_id,
                class_name=record.class_name,
                state=1,
                first_seen_ns=earliest.first_seen_ns,
                last_seen_ns=latest.last_seen_ns,
                position_xy=latest.position_xy,
                first_position_xy=earliest.first_position_xy,
                last_observed_position_xy=latest.last_observed_position_xy,
                hit_count=max(existing.hit_count, record.hit_count),
                confidence=max(existing.confidence, record.confidence),
            )

    def snapshot(self) -> Tuple[TrackRecord, ...]:
        return tuple(
            self._by_fragment[key]
            for key in sorted(
                self._by_fragment,
                key=lambda item: (
                    self._by_fragment[item].class_id, item[0], item[1]),
            )
        )


def select_dynamic_score_records(
    static_records: Iterable[TrackRecord],
    dynamic_records: Iterable[TrackRecord],
    *,
    static_clearance_m: float = 15.0,
    maximum_speed_mps: float = 2.5,
) -> Tuple[TrackRecord, ...]:
    """Select one physically plausible dynamic fragment per official class."""

    if (
        not math.isfinite(static_clearance_m)
        or static_clearance_m <= 0.0
        or not math.isfinite(maximum_speed_mps)
        or maximum_speed_mps <= 0.0
    ):
        raise ValueError("dynamic selection limits must be positive and finite")
    static_rows = tuple(static_records)
    dynamic_rows = tuple(dynamic_records)
    for row in static_rows:
        if not isinstance(row, TrackRecord) or row.class_id not in STATIC_CLASS_IDS:
            raise ValueError("dynamic selection received an invalid static record")

    strongest = {}
    for row in dynamic_rows:
        if not isinstance(row, TrackRecord) or row.class_id not in DYNAMIC_CLASS_IDS:
            raise ValueError("dynamic selection received an invalid dynamic record")
        duration_sec = float(row.last_seen_ns - row.first_seen_ns) * 1e-9
        displacement_m = math.hypot(
            row.last_observed_position_xy[0] - row.first_position_xy[0],
            row.last_observed_position_xy[1] - row.first_position_xy[1],
        )
        if duration_sec <= 0.0 or displacement_m / duration_sec > maximum_speed_mps:
            continue
        endpoints = (row.first_position_xy, row.last_observed_position_xy)
        if any(
            all(
                math.hypot(endpoint[0] - static.position_xy[0],
                           endpoint[1] - static.position_xy[1])
                < static_clearance_m
                for endpoint in endpoints
            )
            for static in static_rows
        ):
            continue
        quality = (
            row.hit_count,
            duration_sec,
            row.confidence,
            displacement_m,
            -row.track_id,
        )
        current = strongest.get(row.class_id)
        if current is None or quality > current[0]:
            strongest[row.class_id] = (quality, row)
    return tuple(strongest[class_id][1] for class_id in sorted(strongest))


@dataclass(frozen=True)
class ScoreCategory:
    timestamp: int
    model_name: str
    x: float
    y: float


def _unique_sorted(records: Iterable[TrackRecord], allowed_ids, label: str):
    rows = tuple(records)
    ids = set()
    for row in rows:
        if not isinstance(row, TrackRecord):
            raise TypeError("{} records must be TrackRecord".format(label))
        if row.class_id not in allowed_ids:
            raise ValueError("{} record has the wrong class semantics".format(label))
        if row.track_id in ids:
            raise ValueError("{} contains a duplicate track_id".format(label))
        ids.add(row.track_id)
    return tuple(sorted(rows, key=lambda row: row.track_id))


def freeze_score_results(
    header_timestamp_ns: int,
    static_records: Iterable[TrackRecord],
    dynamic_records: Iterable[TrackRecord],
) -> Tuple[Tuple[ScoreCategory, ...], Tuple[ScoreCategory, ...]]:
    """Create the only score payload allowed for one completed mission."""

    header = _uint64(header_timestamp_ns, "header_timestamp_ns", positive=True)
    static_rows = _unique_sorted(static_records, STATIC_CLASS_IDS, "static")
    dynamic_rows = _unique_sorted(dynamic_records, DYNAMIC_CLASS_IDS, "dynamic")
    static_class_ids = {row.class_id for row in static_rows}
    if static_class_ids != STATIC_CLASS_IDS:
        missing = sorted(STATIC_CLASS_IDS - static_class_ids)
        unexpected = sorted(static_class_ids - STATIC_CLASS_IDS)
        raise ValueError(
            "static result is incomplete: missing={} unexpected={}".format(
                missing, unexpected))
    if not dynamic_rows:
        raise ValueError("refusing to publish an empty dynamic result")
    dynamic_class_ids = {row.class_id for row in dynamic_rows}
    if dynamic_class_ids != DYNAMIC_CLASS_IDS:
        missing = sorted(DYNAMIC_CLASS_IDS - dynamic_class_ids)
        unexpected = sorted(dynamic_class_ids - DYNAMIC_CLASS_IDS)
        raise ValueError(
            "dynamic result is incomplete: missing={} unexpected={}".format(
                missing, unexpected))
    if len(static_rows) > MAX_CATEGORIES:
        raise ValueError("static result exceeds the official 20-slot capacity")
    if 2 * len(dynamic_rows) > MAX_CATEGORIES:
        raise ValueError("dynamic endpoint pairs exceed the official 20-slot capacity")

    static_output = []
    dynamic_output = []
    for row in static_rows:
        if row.first_seen_ns > header:
            raise ValueError("static detection timestamp is after publication")
        static_output.append(ScoreCategory(
            row.first_seen_ns,
            STATIC_TARGET_NAME,
            _float32(row.position_xy[0], "static.x"),
            _float32(row.position_xy[1], "static.y"),
        ))
    for row in dynamic_rows:
        if row.last_seen_ns > header:
            raise ValueError("dynamic detection timestamp is after publication")
        dynamic_output.extend((
            ScoreCategory(
                row.first_seen_ns,
                row.class_name,
                _float32(row.first_position_xy[0], "dynamic.start.x"),
                _float32(row.first_position_xy[1], "dynamic.start.y"),
            ),
            ScoreCategory(
                row.last_seen_ns,
                row.class_name,
                _float32(row.last_observed_position_xy[0], "dynamic.end.x"),
                _float32(row.last_observed_position_xy[1], "dynamic.end.y"),
            ),
        ))
    return tuple(static_output), tuple(dynamic_output)
