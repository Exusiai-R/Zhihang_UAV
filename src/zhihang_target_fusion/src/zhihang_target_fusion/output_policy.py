"""Competition output selection for worlds with one scored target per class."""

from dataclasses import dataclass, replace
import math
from typing import Iterable, Mapping, Sequence, Tuple

from .dynamic_tracker import DynamicTrackSnapshot
from .static_fusion import StaticTargetSnapshot


@dataclass(frozen=True)
class StaticSelectionDiagnostic:
    class_id: int
    selected_internal_track_id: int
    selected_score: float
    runner_up_score: float
    score_margin: float
    needs_revisit: bool
    candidate_count: int
    component_count: int
    support_hits: int
    source_count: int
    mean_confidence: float
    covariance_std_m: float


def _static_component_quality(rows):
    """Return a truth-free quality tuple for one spatial hypothesis.

    Temporal support remains important, but it is deliberately bounded so a
    single-camera distractor cannot win solely by being visible for two more
    frames.  Independent UAV sources, average detector confidence and fused
    localization precision provide the remaining evidence.
    """

    raw_hits = [int(row.hits) for row in rows]
    # Several nearby internal tracks are commonly fragments from one camera
    # pass, not independent evidence.  Counting every hit made the 20260813
    # camouflage-car distractor score 59+57 and beat the genuine 76-hit
    # target.  Keep the strongest temporal run and grant only a small bonus
    # for additional fragments.
    hits = max(raw_hits) + int(round(0.20 * (sum(raw_hits) - max(raw_hits))))
    measurement_weight = max(1, sum(raw_hits))
    mean_confidence = sum(
        float(getattr(row, "mean_confidence", row.confidence)) * int(row.hits)
        for row in rows
    ) / float(measurement_weight)
    # Source counts in adjacent fragments can describe the same UAV, so the
    # maximum is the only conservative value without simulator truth.
    source_count = max(max(1, int(getattr(row, "source_count", 1)))
                       for row in rows)
    covariance_std = min(
        math.sqrt(max(0.0, float(row.covariance_xy[0])
                      + float(row.covariance_xy[3])))
        for row in rows
    )
    support = 1.0 - math.exp(-float(hits) / 20.0)
    source_quality = float(source_count) / 3.0
    precision = 1.0 / (1.0 + covariance_std)
    # A second UAV is useful corroboration, but it must not outweigh stronger
    # temporal support, substantially higher detector confidence and tighter
    # localization from one clean pass.  The 20260815 full-flight bag exposed
    # exactly that failure: an 87-hit / 0.774-confidence two-source distractor
    # beat the genuine 91-hit / 0.912-confidence camouflage Prius.  Keep a
    # modest source bonus and give the displaced weight to confidence.
    score = (
        0.45 * support
        + 0.35 * mean_confidence
        + 0.10 * source_quality
        + 0.10 * precision
    )
    return score, hits, source_count, mean_confidence, covariance_std


def select_static_outputs_with_diagnostics(
    snapshots: Iterable[StaticTargetSnapshot],
    *,
    cluster_radius_m: float = 10.0,
    anchor_xy: Sequence[float] = (0.0, 0.0),
    revisit_margin: float = 0.08,
    revisit_covariance_std_m: float = 3.0,
):
    """Select one output per class and explain every decision."""

    if not math.isfinite(cluster_radius_m) or cluster_radius_m <= 0.0:
        raise ValueError("cluster_radius_m must be positive and finite")
    if not math.isfinite(revisit_margin) or revisit_margin < 0.0:
        raise ValueError("revisit_margin must be non-negative and finite")
    if (not math.isfinite(revisit_covariance_std_m)
            or revisit_covariance_std_m <= 0.0):
        raise ValueError(
            "revisit_covariance_std_m must be positive and finite")
    anchor = _finite_xy(anchor_xy, "anchor_xy")
    grouped = {}
    for snapshot in tuple(snapshots):
        if not isinstance(snapshot, StaticTargetSnapshot):
            raise TypeError("static outputs must be StaticTargetSnapshot values")
        if snapshot.confirmed:
            grouped.setdefault(snapshot.class_id, []).append(snapshot)

    selected = []
    diagnostics = []
    for class_id in sorted(grouped):
        components = _components(grouped[class_id], cluster_radius_m)
        ranked = []
        for component in components:
            quality = _static_component_quality(component)
            ranked.append((quality, component))
        ranked.sort(key=lambda item: (
            -item[0][0], -item[0][1], -item[0][2],
            min(row.track_id for row in item[1])))
        quality, component = ranked[0]
        representative = min(
            component,
            key=lambda row: (
                # The world-origin calibration is stable across the official
                # scenes.  Within an already selected spatial component, the
                # anchor-nearest pass has historically removed the correlated
                # range bias better than choosing the smallest self-reported
                # covariance (which was over-confident by 1--2 m in two bags).
                math.hypot(row.position_xy[0] - anchor[0],
                           row.position_xy[1] - anchor[1]),
                float(row.covariance_xy[0]) + float(row.covariance_xy[3]),
                -int(getattr(row, "source_count", 1)),
                -float(getattr(row, "mean_confidence", row.confidence)),
                -row.hits,
                row.track_id,
            ),
        )
        runner_up = ranked[1][0][0] if len(ranked) > 1 else 0.0
        margin = quality[0] - runner_up
        diagnostics.append(StaticSelectionDiagnostic(
            class_id=class_id,
            selected_internal_track_id=representative.track_id,
            selected_score=quality[0],
            runner_up_score=runner_up,
            score_margin=margin,
            needs_revisit=(
                len(ranked) > 1 and margin < revisit_margin
                or quality[4] > revisit_covariance_std_m),
            candidate_count=len(grouped[class_id]),
            component_count=len(components),
            support_hits=quality[1],
            source_count=quality[2],
            mean_confidence=quality[3],
            covariance_std_m=quality[4],
        ))
        selected.append(replace(representative, track_id=class_id + 1))
    return tuple(selected), tuple(diagnostics)


def _finite_xy(values: Sequence[float], label: str) -> Tuple[float, float]:
    if len(values) != 2:
        raise ValueError("{} must contain two values".format(label))
    result = (float(values[0]), float(values[1]))
    if not all(math.isfinite(value) for value in result):
        raise ValueError("{} must contain finite values".format(label))
    return result


def _components(rows, radius_m: float):
    pending = set(range(len(rows)))
    result = []
    while pending:
        component = {min(pending)}
        pending -= component
        changed = True
        while changed:
            changed = False
            for index in tuple(pending):
                point = rows[index].position_xy
                if any(
                    math.hypot(
                        point[0] - rows[member].position_xy[0],
                        point[1] - rows[member].position_xy[1],
                    ) <= radius_m
                    for member in component
                ):
                    component.add(index)
                    pending.remove(index)
                    changed = True
        result.append(tuple(rows[index] for index in sorted(component)))
    return tuple(result)


def select_static_outputs(
    snapshots: Iterable[StaticTargetSnapshot],
    *,
    cluster_radius_m: float = 10.0,
    anchor_xy: Sequence[float] = (0.0, 0.0),
) -> Tuple[StaticTargetSnapshot, ...]:
    """Return one strongly-supported confirmed hypothesis per static class.

    The official competition world contains one scored instance of each model
    class.  Repeated passes can form several nearby tracks because projection
    error is correlated within one pass.  First choose the spatial component
    with the most independent temporal support, then retain its observation
    closest to the calibrated home anchor instead of averaging correlated
    projection biases.  No truth input is used at runtime.
    """

    selected, _diagnostics = select_static_outputs_with_diagnostics(
        snapshots,
        cluster_radius_m=cluster_radius_m,
        anchor_xy=anchor_xy,
    )
    return selected


def select_dynamic_outputs(
    snapshots: Iterable[DynamicTrackSnapshot],
    *,
    min_displacement_m: float = 0.0,
    min_displacement_by_class_m: Mapping[str, float] = None,
    min_average_speed_mps: float = 0.0,
    min_average_speed_by_class_mps: Mapping[str, float] = None,
    min_hits_by_class: Mapping[str, int] = None,
    max_average_speed_mps: float = None,
    max_average_speed_by_class_mps: Mapping[str, float] = None,
    max_instantaneous_speed_mps: float = None,
    max_instantaneous_speed_by_class_mps: Mapping[str, float] = None,
    static_snapshots: Iterable[StaticTargetSnapshot] = (),
    static_clearance_m: float = 0.0,
) -> Tuple[DynamicTrackSnapshot, ...]:
    """Return one active hypothesis per dynamic class with a stable class ID.

    The live EKF may retire and later recreate an internal hypothesis.  The
    published identity remains stable for the one official target of that
    class, allowing offline association and the score-history node to join
    disjoint camera passes without exposing internal tracker churn.
    """

    if not math.isfinite(min_displacement_m) or min_displacement_m < 0.0:
        raise ValueError("min_displacement_m must be non-negative and finite")
    class_displacement = {}
    if min_displacement_by_class_m is not None:
        if not isinstance(min_displacement_by_class_m, Mapping):
            raise TypeError("min_displacement_by_class_m must be a mapping")
        for name, value in min_displacement_by_class_m.items():
            threshold = float(value)
            if not isinstance(name, str) or not name:
                raise ValueError("class displacement keys must be non-empty strings")
            if not math.isfinite(threshold) or threshold < 0.0:
                raise ValueError("class displacement values must be non-negative and finite")
            class_displacement[name] = threshold
    if not math.isfinite(min_average_speed_mps) or min_average_speed_mps < 0.0:
        raise ValueError("min_average_speed_mps must be non-negative and finite")
    class_min_speed = {}
    if min_average_speed_by_class_mps is not None:
        if not isinstance(min_average_speed_by_class_mps, Mapping):
            raise TypeError("min_average_speed_by_class_mps must be a mapping")
        for name, value in min_average_speed_by_class_mps.items():
            threshold = float(value)
            if not isinstance(name, str) or not name:
                raise ValueError("class minimum-speed keys must be non-empty strings")
            if not math.isfinite(threshold) or threshold < 0.0:
                raise ValueError("class minimum-speed values must be non-negative and finite")
            class_min_speed[name] = threshold
    class_min_hits = {}
    if min_hits_by_class is not None:
        if not isinstance(min_hits_by_class, Mapping):
            raise TypeError("min_hits_by_class must be a mapping")
        for name, value in min_hits_by_class.items():
            if not isinstance(name, str) or not name:
                raise ValueError("min_hits_by_class keys must be non-empty strings")
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("min_hits_by_class values must be non-negative integers")
            class_min_hits[name] = int(value)
    if max_average_speed_mps is not None and (
        not math.isfinite(max_average_speed_mps) or max_average_speed_mps <= 0.0
    ):
        raise ValueError("max_average_speed_mps must be positive and finite")
    class_max_average_speed = {}
    if max_average_speed_by_class_mps is not None:
        if not isinstance(max_average_speed_by_class_mps, Mapping):
            raise TypeError("max_average_speed_by_class_mps must be a mapping")
        for name, value in max_average_speed_by_class_mps.items():
            threshold = float(value)
            if not isinstance(name, str) or not name:
                raise ValueError(
                    "max_average_speed_by_class_mps keys must be non-empty strings")
            if not math.isfinite(threshold) or threshold <= 0.0:
                raise ValueError(
                    "max_average_speed_by_class_mps values must be positive and finite")
            class_max_average_speed[name] = threshold
    if max_instantaneous_speed_mps is not None and (
        not math.isfinite(max_instantaneous_speed_mps)
        or max_instantaneous_speed_mps <= 0.0
    ):
        raise ValueError(
            "max_instantaneous_speed_mps must be positive and finite")
    class_max_instantaneous_speed = {}
    if max_instantaneous_speed_by_class_mps is not None:
        if not isinstance(max_instantaneous_speed_by_class_mps, Mapping):
            raise TypeError(
                "max_instantaneous_speed_by_class_mps must be a mapping")
        for name, value in max_instantaneous_speed_by_class_mps.items():
            threshold = float(value)
            if not isinstance(name, str) or not name:
                raise ValueError(
                    "max_instantaneous_speed_by_class_mps keys must be non-empty strings")
            if not math.isfinite(threshold) or threshold <= 0.0:
                raise ValueError(
                    "max_instantaneous_speed_by_class_mps values must be positive and finite")
            class_max_instantaneous_speed[name] = threshold
    if not math.isfinite(static_clearance_m) or static_clearance_m < 0.0:
        raise ValueError("static_clearance_m must be non-negative and finite")
    static_rows = tuple(static_snapshots)
    if any(not isinstance(row, StaticTargetSnapshot) for row in static_rows):
        raise TypeError("static_snapshots must contain StaticTargetSnapshot values")
    grouped = {}
    for snapshot in tuple(snapshots):
        if not isinstance(snapshot, DynamicTrackSnapshot):
            raise TypeError("dynamic outputs must be DynamicTrackSnapshot values")
        displacement = math.hypot(
            snapshot.last_observed_position_xy[0] - snapshot.first_position_xy[0],
            snapshot.last_observed_position_xy[1] - snapshot.first_position_xy[1],
        )
        duration_sec = float(
            snapshot.last_observation_stamp_ns - snapshot.first_stamp_ns) * 1e-9
        required_displacement = class_displacement.get(
            snapshot.class_name, min_displacement_m)
        required_min_speed = class_min_speed.get(
            snapshot.class_name, min_average_speed_mps)
        required_hits = class_min_hits.get(snapshot.class_name, 0)
        if not snapshot.confirmed or displacement < required_displacement:
            continue
        if snapshot.hits < required_hits:
            continue
        if duration_sec <= 0.0:
            continue
        # The official movers travel at exactly 1 m/s.  A static false
        # positive (a stationary object repeatedly misdetected as suv_camo)
        # can accumulate several metres of localization noise over a long
        # observation while its average speed stays near zero; it must not
        # satisfy the dynamic output contract.
        if displacement / duration_sec < required_min_speed:
            continue
        average_speed_mps = displacement / duration_sec
        required_max_average_speed = class_max_average_speed.get(
            snapshot.class_name, max_average_speed_mps)
        if (
            required_max_average_speed is not None
            and average_speed_mps > required_max_average_speed
        ):
            continue
        instantaneous_speed_mps = math.hypot(*snapshot.velocity_xy)
        required_max_instantaneous_speed = class_max_instantaneous_speed.get(
            snapshot.class_name, max_instantaneous_speed_mps)
        if (
            required_max_instantaneous_speed is not None
            and instantaneous_speed_mps > required_max_instantaneous_speed
        ):
            continue
        # Reject a dynamic hypothesis only when both endpoints remain close
        # to the same fused static target.  This blocks a parked vehicle/person
        # class confusion without rejecting a real mover that merely crosses
        # one static target once.
        if static_clearance_m > 0.0 and any(
            all(
                math.hypot(endpoint[0] - static.position_xy[0],
                           endpoint[1] - static.position_xy[1])
                < static_clearance_m
                for endpoint in (
                    snapshot.first_position_xy,
                    snapshot.last_observed_position_xy,
                )
            )
            for static in static_rows
        ):
            continue
        grouped.setdefault(snapshot.class_id, []).append(snapshot)
    selected = []
    for class_id in sorted(grouped):
        representative = max(
            grouped[class_id],
            key=lambda row: (
                row.hits,
                -row.misses,
                row.confidence,
                row.last_observation_stamp_ns,
                -row.track_id,
            ),
        )
        # Class IDs are 6 and 7, so +1 produces stable positive IDs 7 and 8.
        selected.append(replace(representative, track_id=class_id + 1))
    return tuple(selected)
