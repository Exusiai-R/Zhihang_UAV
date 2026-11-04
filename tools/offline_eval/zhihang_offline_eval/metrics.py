"""Deterministic class-aware P2 metrics with no ROS dependency."""

from __future__ import annotations

from dataclasses import dataclass
from bisect import bisect_left
import math
from statistics import median
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class BoxDetection:
    class_name: str
    box: Tuple[float, float, float, float]
    confidence: float = 1.0


@dataclass(frozen=True)
class PointTarget:
    class_name: str
    x: float
    y: float
    object_id: str = ""


@dataclass(frozen=True)
class TrackSample:
    stamp_ns: int
    track_id: int
    class_name: str
    x: float
    y: float


def _finite(values: Iterable[float]) -> bool:
    return all(math.isfinite(float(value)) for value in values)


def box_iou(first: Sequence[float], second: Sequence[float]) -> float:
    if len(first) != 4 or len(second) != 4 or not _finite(tuple(first) + tuple(second)):
        raise ValueError("boxes must have four finite coordinates")
    ax1, ay1, ax2, ay2 = (float(value) for value in first)
    bx1, by1, bx2, by2 = (float(value) for value in second)
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        raise ValueError("boxes must have positive area")
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union


def _hungarian(cost: Sequence[Sequence[float]]) -> Tuple[Tuple[int, int], ...]:
    """Minimum-cost rectangular assignment using the O(n^3) potential method."""

    if not cost or not cost[0]:
        return ()
    rows, columns = len(cost), len(cost[0])
    if any(len(row) != columns for row in cost):
        raise ValueError("cost matrix must be rectangular")
    transposed = rows > columns
    matrix = [list(map(float, row)) for row in cost]
    if transposed:
        matrix = [list(row) for row in zip(*matrix)]
        rows, columns = columns, rows
    u = [0.0] * (rows + 1)
    v = [0.0] * (columns + 1)
    p = [0] * (columns + 1)
    way = [0] * (columns + 1)
    for i in range(1, rows + 1):
        p[0] = i
        j0 = 0
        minimum = [float("inf")] * (columns + 1)
        used = [False] * (columns + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, columns + 1):
                if used[j]:
                    continue
                current = matrix[i0 - 1][j - 1] - u[i0] - v[j]
                if current < minimum[j]:
                    minimum[j] = current
                    way[j] = j0
                if minimum[j] < delta:
                    delta, j1 = minimum[j], j
            for j in range(columns + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minimum[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = [(p[j] - 1, j - 1) for j in range(1, columns + 1) if p[j]]
    if transposed:
        pairs = [(column, row) for row, column in pairs]
    return tuple(sorted(pairs))


def class_hungarian_boxes(
    predictions: Sequence[BoxDetection],
    truth: Sequence[BoxDetection],
    *,
    iou_threshold: float = 0.5,
) -> Mapping[str, object]:
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")
    matches: List[Tuple[int, int, float]] = []
    classes = sorted({item.class_name for item in tuple(predictions) + tuple(truth)})
    for class_name in classes:
        pred_indices = [i for i, item in enumerate(predictions) if item.class_name == class_name]
        truth_indices = [i for i, item in enumerate(truth) if item.class_name == class_name]
        costs = [
            [1.0 - box_iou(predictions[i].box, truth[j].box) for j in truth_indices]
            for i in pred_indices
        ]
        for pi, ti in _hungarian(costs):
            iou = 1.0 - costs[pi][ti]
            if iou >= iou_threshold:
                matches.append((pred_indices[pi], truth_indices[ti], iou))
    tp = len(matches)
    fp = len(predictions) - tp
    fn = len(truth) - tp
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "matches": tuple(matches),
    }


def _percentile(values: Sequence[float], fraction: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = min(len(ordered) - 1, max(0, int(math.ceil(fraction * len(ordered))) - 1))
    return ordered[index]


def _point_pairs(
    predicted: Sequence[PointTarget], truth: Sequence[PointTarget]
) -> Tuple[Tuple[int, int, float], ...]:
    matches: List[Tuple[int, int, float]] = []
    classes = sorted({item.class_name for item in tuple(predicted) + tuple(truth)})
    for class_name in classes:
        pi = [i for i, item in enumerate(predicted) if item.class_name == class_name]
        ti = [i for i, item in enumerate(truth) if item.class_name == class_name]
        costs = [
            [math.hypot(predicted[i].x - truth[j].x, predicted[i].y - truth[j].y) for j in ti]
            for i in pi
        ]
        for row, column in _hungarian(costs):
            matches.append((pi[row], ti[column], costs[row][column]))
    return tuple(matches)


def evaluate_static_tracks(
    predicted: Sequence[PointTarget], truth: Sequence[PointTarget], *, merge_gate_m: float = 8.0
) -> Mapping[str, object]:
    if merge_gate_m <= 0.0 or not math.isfinite(merge_gate_m):
        raise ValueError("merge_gate_m must be positive and finite")
    pairs = _point_pairs(predicted, truth)
    accepted = [pair for pair in pairs if pair[2] <= merge_gate_m]
    errors = [pair[2] for pair in accepted]
    matched_truth = {pair[1] for pair in accepted}
    matched_pred = {pair[0] for pair in accepted}
    duplicates = max(0, len(predicted) - len(matched_pred))
    wrong_merge = max(0, len(truth) - len(matched_truth))
    denominator_pred = max(1, len(predicted))
    denominator_truth = max(1, len(truth))
    return {
        "truth_count": len(truth),
        "predicted_count": len(predicted),
        "confirmed_count": len(matched_truth),
        "duplicate_count": duplicates,
        "wrong_merge_count": wrong_merge,
        "duplicate_rate": duplicates / denominator_pred,
        "wrong_merge_rate": wrong_merge / denominator_truth,
        "localization_median_m": median(errors) if errors else None,
        "localization_p90_m": _percentile(errors, 0.90),
        "matches": tuple(accepted),
    }


def evaluate_dynamic_tracks(
    samples: Sequence[TrackSample],
    truth: Mapping[int, Sequence[PointTarget]],
    *,
    gate_m: float = 8.0,
    alignment_tolerance_ns: int = 150_000_000,
) -> Mapping[str, object]:
    """Measure assignment switches/fragments against timestamp-indexed truth."""

    if alignment_tolerance_ns < 0:
        raise ValueError("alignment_tolerance_ns cannot be negative")
    by_object: Dict[str, List[Tuple[int, int, str]]] = {}
    total_associations = 0
    truth_stamps = sorted(truth)
    samples_by_stamp: Dict[int, List[TrackSample]] = {}
    for sample in samples:
        samples_by_stamp.setdefault(sample.stamp_ns, []).append(sample)

    def nearest_truth_stamp(stamp_ns: int) -> Optional[int]:
        if not truth_stamps:
            return None
        position = bisect_left(truth_stamps, stamp_ns)
        candidates = []
        if position < len(truth_stamps):
            candidates.append(truth_stamps[position])
        if position:
            candidates.append(truth_stamps[position - 1])
        return min(candidates, key=lambda value: (abs(value - stamp_ns), value))

    for stamp_ns in sorted(samples_by_stamp):
        predicted = samples_by_stamp[stamp_ns]
        if not truth_stamps:
            continue
        truth_stamp = nearest_truth_stamp(stamp_ns)
        assert truth_stamp is not None
        if abs(truth_stamp - stamp_ns) > alignment_tolerance_ns:
            continue
        actual = tuple(truth[truth_stamp])
        pred_points = tuple(PointTarget(item.class_name, item.x, item.y, str(item.track_id)) for item in predicted)
        for pi, ti, distance in _point_pairs(pred_points, actual):
            if distance > gate_m:
                continue
            object_id = actual[ti].object_id or "{}:{}".format(actual[ti].class_name, ti)
            by_object.setdefault(object_id, []).append(
                (stamp_ns, predicted[pi].track_id, predicted[pi].class_name)
            )
            total_associations += 1
    switches = 0
    fragments = 0
    confirmed_classes = set()
    for object_id, rows in by_object.items():
        ids = [track_id for _stamp, track_id, _class_name in sorted(rows)]
        switches += sum(a != b for a, b in zip(ids, ids[1:]))
        fragments += max(0, len(set(ids)) - 1)
        confirmed_classes.update(class_name for _stamp, _track, class_name in rows)
    denominator = max(1, total_associations)
    return {
        "associated_samples": total_associations,
        "tracked_objects": len(by_object),
        "id_switches": switches,
        "fragments": fragments,
        "id_switch_rate": switches / denominator,
        "fragmentation_rate": fragments / max(1, len(by_object)),
        "confirmed_classes": tuple(sorted(confirmed_classes)),
    }
