"""Read closed ROS bags into normalized static/dynamic evidence."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

from .guard import EvidenceError, require_topics
from .metrics import PointTarget, TrackSample


STATIC_TOPIC = "/team/fusion/static_targets"
DYNAMIC_TOPIC = "/team/fusion/dynamic_tracks"
TRUTH_TOPIC = "/team/offline_eval/target_truth"
OBSERVATION_TOPICS = tuple(
    "/team/localization/uav{}/observation_batches".format(index)
    for index in range(3)
)

# ROS subscriber callbacks and rosbag recording are separate threads.  Even
# when a producer processes event time monotonically, two adjacent messages
# can reach the recorder in the opposite order.  Accept only a small,
# explicitly bounded transport reorder; larger regressions remain invalid
# evidence.
MAX_TRANSPORT_REORDER_NS = 100_000_000


def _advance_bounded_stamp(previous_maximum: int, stamp_ns: int) -> int:
    if stamp_ns < previous_maximum - MAX_TRANSPORT_REORDER_NS:
        raise EvidenceError("team topic time moved backwards beyond transport bound")
    return max(previous_maximum, stamp_ns)


def _stamp_ns(message, bag_time) -> int:
    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is not None and (int(stamp.secs) or int(stamp.nsecs)):
        return int(stamp.secs) * 1_000_000_000 + int(stamp.nsecs)
    return int(bag_time.to_nsec())


def inspect_bag(path: Path) -> Tuple[Tuple[str, ...], int, int]:
    try:
        import rosbag
    except ImportError as exc:
        raise EvidenceError("ROS rosbag Python module is unavailable: {}".format(exc))
    try:
        with rosbag.Bag(str(path), "r") as bag:
            info = bag.get_type_and_topic_info().topics
            topics = tuple(sorted(info))
            start_ns = int(bag.get_start_time() * 1e9)
            end_ns = int(bag.get_end_time() * 1e9)
    except Exception as exc:
        raise EvidenceError("cannot inspect bag {}: {}".format(path, exc))
    if end_ns <= start_ns:
        raise EvidenceError("bag has no positive time extent: {}".format(path))
    return topics, start_ns, end_ns


def load_team_tracks(path: Path) -> Tuple[Tuple[PointTarget, ...], Tuple[TrackSample, ...]]:
    import rosbag

    topics, _start, _end = inspect_bag(path)
    require_topics(topics, (STATIC_TOPIC, DYNAMIC_TOPIC))
    latest_static: Dict[int, PointTarget] = {}
    latest_static_stamp: Dict[int, int] = {}
    dynamic: List[TrackSample] = []
    maximum_stamp: Dict[str, int] = {}
    with rosbag.Bag(str(path), "r") as bag:
        for topic, message, bag_time in bag.read_messages(topics=[STATIC_TOPIC, DYNAMIC_TOPIC]):
            stamp_ns = _stamp_ns(message, bag_time)
            previous_maximum = maximum_stamp.get(topic, -1)
            try:
                maximum_stamp[topic] = _advance_bounded_stamp(
                    previous_maximum, stamp_ns)
            except EvidenceError as exc:
                raise EvidenceError("{}: {}".format(exc, topic))
            for track in message.tracks:
                point = PointTarget(
                    str(track.class_name), float(track.position_enu.x),
                    float(track.position_enu.y), str(int(track.track_id)),
                )
                if topic == STATIC_TOPIC:
                    track_id = int(track.track_id)
                    if stamp_ns >= latest_static_stamp.get(track_id, -1):
                        latest_static[track_id] = point
                        latest_static_stamp[track_id] = stamp_ns
                else:
                    dynamic.append(TrackSample(
                        stamp_ns, int(track.track_id), str(track.class_name),
                        float(track.position_enu.x), float(track.position_enu.y),
                    ))
    dynamic.sort(key=lambda sample: (sample.stamp_ns, sample.track_id))
    return tuple(latest_static.values()), tuple(dynamic)


def load_truth(path: Path, target_names: Sequence[str]) -> Mapping[int, Tuple[PointTarget, ...]]:
    import rosbag

    topics, _start, _end = inspect_bag(path)
    require_topics(topics, (TRUTH_TOPIC,))
    accepted = set(target_names)
    result: Dict[int, Tuple[PointTarget, ...]] = {}
    last_stamp = -1
    with rosbag.Bag(str(path), "r") as bag:
        for _topic, message, bag_time in bag.read_messages(topics=[TRUTH_TOPIC]):
            stamp_ns = _stamp_ns(message, bag_time)
            if stamp_ns < last_stamp:
                raise EvidenceError("truth time moved backwards")
            last_stamp = stamp_ns
            points: List[PointTarget] = []
            if hasattr(message, "name") and hasattr(message, "pose"):
                for name, pose in zip(message.name, message.pose):
                    if name in accepted:
                        points.append(PointTarget(name, pose.position.x, pose.position.y, name))
            elif hasattr(message, "model_name") and hasattr(message, "pose"):
                if message.model_name in accepted:
                    points.append(PointTarget(
                        message.model_name, message.pose.position.x,
                        message.pose.position.y, message.model_name,
                    ))
            else:
                raise EvidenceError("truth topic has an unsupported message shape")
            if points:
                result[stamp_ns] = tuple(points)
    if not result:
        raise EvidenceError("truth bag contains no accepted target samples")
    return result


def _nearest_rank(values: Sequence[float], fraction: float):
    if not values:
        return None
    import math

    ordered = sorted(float(value) for value in values)
    index = min(
        len(ordered) - 1,
        max(0, int(math.ceil(float(fraction) * len(ordered))) - 1),
    )
    return ordered[index]


def load_sync_metrics(path: Path) -> Mapping[str, object]:
    """Audit every localizer batch, including empty and invalid batches."""

    import math
    import rosbag

    topics, _start, _end = inspect_bag(path)
    require_topics(topics, OBSERVATION_TOPICS)
    total = 0
    valid = 0
    pose_gaps = []
    per_topic = {
        topic: {"total": 0, "valid": 0, "last_stamp_ns": -1}
        for topic in OBSERVATION_TOPICS
    }
    with rosbag.Bag(str(path), "r") as bag:
        for topic, message, bag_time in bag.read_messages(topics=OBSERVATION_TOPICS):
            stamp_ns = _stamp_ns(message, bag_time)
            row = per_topic[topic]
            if stamp_ns < row["last_stamp_ns"]:
                raise EvidenceError(
                    "localization batch time moved backwards: {}".format(topic)
                )
            row["last_stamp_ns"] = stamp_ns
            row["total"] += 1
            total += 1
            if bool(message.sync_valid):
                row["valid"] += 1
                valid += 1
                gap = float(message.pose_match_gap_ms)
                if math.isfinite(gap) and gap >= 0.0:
                    pose_gaps.append(gap)
    if total <= 0:
        raise EvidenceError("localization topics contain no observation batches")
    return {
        "batch_count": total,
        "valid_count": valid,
        "sync_valid_rate": float(valid) / total,
        "pose_gap_sample_count": len(pose_gaps),
        "pose_gap_p50_ms": _nearest_rank(pose_gaps, 0.50),
        "pose_gap_p95_ms": _nearest_rank(pose_gaps, 0.95),
        "pose_gap_max_ms": max(pose_gaps) if pose_gaps else None,
        "per_topic": {
            topic: {
                "total": int(row["total"]),
                "valid": int(row["valid"]),
                "sync_valid_rate": (
                    float(row["valid"]) / row["total"]
                    if row["total"] else 0.0
                ),
            }
            for topic, row in sorted(per_topic.items())
        },
    }
