#!/usr/bin/env python3
"""Audit dynamic observations/tracks against isolated bag truth.

This development-only tool never belongs to the competition runtime.  It
requires the explicit offline authorization token and rejects a team bag that
contains simulator truth topics.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


AUTHORIZATION = "EVALUATE_BAG_ONLY"
TRUTH_TOPIC = "/team/offline_eval/target_truth"
DYNAMIC_TOPIC = "/team/fusion/dynamic_tracks"
OBSERVATION_TOPICS = tuple(
    "/team/localization/uav{}/observation_batches".format(index)
    for index in range(3)
)
DYNAMIC_CLASSES = ("suv_camo", "person_red")
FORBIDDEN_TEAM_TOPICS = {
    "/gazebo/model_states",
    "/gazebo/set_model_states",
    TRUTH_TOPIC,
}


def stamp_ns(message, bag_time) -> int:
    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is not None and (int(stamp.secs) or int(stamp.nsecs)):
        return int(stamp.secs) * 1_000_000_000 + int(stamp.nsecs)
    return int(bag_time.to_nsec())


def nearest_stamp(
    stamps: Sequence[int], target_ns: int, tolerance_ns: int
) -> Optional[int]:
    if not stamps:
        return None
    position = bisect_left(stamps, target_ns)
    candidates = []
    if position < len(stamps):
        candidates.append(stamps[position])
    if position:
        candidates.append(stamps[position - 1])
    selected = min(candidates, key=lambda value: (abs(value - target_ns), value))
    if abs(selected - target_ns) > tolerance_ns:
        return None
    return selected


def percentile(values: Sequence[float], fraction: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = min(
        len(ordered) - 1,
        max(0, int(math.ceil(float(fraction) * len(ordered))) - 1),
    )
    return ordered[index]


def summarize(rows: Sequence[Mapping[str, object]], gate_m: float) -> Mapping[str, object]:
    errors = [float(row["error_m"]) for row in rows]
    dx = [float(row["dx_m"]) for row in rows]
    dy = [float(row["dy_m"]) for row in rows]
    track_ids = sorted({int(row["track_id"]) for row in rows if row.get("track_id") is not None})
    return {
        "sample_count": len(rows),
        "within_gate_count": sum(value <= gate_m for value in errors),
        "within_gate_rate": (
            float(sum(value <= gate_m for value in errors)) / len(errors)
            if errors else 0.0
        ),
        "error_min_m": min(errors) if errors else None,
        "error_median_m": percentile(errors, 0.50),
        "error_p90_m": percentile(errors, 0.90),
        "error_max_m": max(errors) if errors else None,
        "signed_dx_median_m": percentile(dx, 0.50),
        "signed_dy_median_m": percentile(dy, 0.50),
        "track_ids": track_ids,
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _truth_rows(message) -> Mapping[str, Tuple[float, float]]:
    result = {}
    for name, pose in zip(message.name, message.pose):
        if name in DYNAMIC_CLASSES:
            result[str(name)] = (float(pose.position.x), float(pose.position.y))
    return result


def audit(
    team_bag: Path,
    truth_bag: Path,
    *,
    tolerance_ns: int = 150_000_000,
    gate_m: float = 8.0,
) -> Mapping[str, object]:
    import rosbag

    with rosbag.Bag(str(team_bag), "r") as bag:
        team_topics = set(bag.get_type_and_topic_info().topics)
    leaked = sorted(team_topics.intersection(FORBIDDEN_TEAM_TOPICS))
    if leaked:
        raise ValueError("team bag contains forbidden truth topics: " + ", ".join(leaked))
    required = set(OBSERVATION_TOPICS) | {DYNAMIC_TOPIC}
    missing = sorted(required - team_topics)
    if missing:
        raise ValueError("team bag lacks required topics: " + ", ".join(missing))

    truth: Dict[int, Mapping[str, Tuple[float, float]]] = {}
    with rosbag.Bag(str(truth_bag), "r") as bag:
        topics = set(bag.get_type_and_topic_info().topics)
        if topics != {TRUTH_TOPIC}:
            raise ValueError("truth bag must contain only {}".format(TRUTH_TOPIC))
        for _topic, message, bag_time in bag.read_messages(topics=[TRUTH_TOPIC]):
            rows = _truth_rows(message)
            if rows:
                truth[stamp_ns(message, bag_time)] = rows
    stamps = sorted(truth)
    if not stamps:
        raise ValueError("truth bag contains no dynamic targets")

    observation_rows = defaultdict(list)
    track_rows = defaultdict(list)
    topic_to_uav = {
        topic: "uav{}".format(index)
        for index, topic in enumerate(OBSERVATION_TOPICS)
    }
    with rosbag.Bag(str(team_bag), "r") as bag:
        for topic, message, bag_time in bag.read_messages(
            topics=list(OBSERVATION_TOPICS) + [DYNAMIC_TOPIC]
        ):
            current_ns = stamp_ns(message, bag_time)
            selected_ns = nearest_stamp(stamps, current_ns, tolerance_ns)
            if selected_ns is None:
                continue
            actual = truth[selected_ns]
            if topic == DYNAMIC_TOPIC:
                items = message.tracks
                source = "public_track"
            else:
                items = message.observations
                source = topic_to_uav[topic]
            for item in items:
                class_name = str(item.class_name)
                if class_name not in actual:
                    continue
                predicted_x = float(item.position_enu.x)
                predicted_y = float(item.position_enu.y)
                truth_x, truth_y = actual[class_name]
                dx = predicted_x - truth_x
                dy = predicted_y - truth_y
                row = {
                    "stamp_ns": current_ns,
                    "source": source,
                    "track_id": (
                        int(item.track_id) if topic == DYNAMIC_TOPIC else None
                    ),
                    "predicted_xy": [predicted_x, predicted_y],
                    "truth_xy": [truth_x, truth_y],
                    "dx_m": dx,
                    "dy_m": dy,
                    "error_m": math.hypot(dx, dy),
                }
                if topic == DYNAMIC_TOPIC:
                    track_rows[class_name].append(row)
                else:
                    observation_rows[class_name].append(row)

    result = {
        "schema_version": 1,
        "authorization": AUTHORIZATION,
        "gate_m": gate_m,
        "alignment_tolerance_ns": tolerance_ns,
        "team_bag": str(team_bag.resolve()),
        "truth_bag": str(truth_bag.resolve()),
        "team_bag_sha256": sha256(team_bag),
        "truth_bag_sha256": sha256(truth_bag),
        "classes": {},
    }
    for class_name in DYNAMIC_CLASSES:
        observations = observation_rows[class_name]
        tracks = track_rows[class_name]
        by_source = {
            source: summarize(
                [row for row in observations if row["source"] == source], gate_m
            )
            for source in sorted({str(row["source"]) for row in observations})
        }
        result["classes"][class_name] = {
            "observations": summarize(observations, gate_m),
            "observations_by_uav": by_source,
            "public_tracks": summarize(tracks, gate_m),
            "first_public_track_sample": tracks[0] if tracks else None,
            "last_public_track_sample": tracks[-1] if tracks else None,
        }
    return result


def atomic_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--team-bag", required=True, type=Path)
    parser.add_argument("--truth-bag", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--authorization", required=True)
    parser.add_argument("--alignment-tolerance-sec", type=float, default=0.15)
    parser.add_argument("--gate-m", type=float, default=8.0)
    args = parser.parse_args()
    if args.authorization != AUTHORIZATION:
        parser.error("authorization must be {}".format(AUTHORIZATION))
    if args.alignment_tolerance_sec < 0.0 or args.gate_m <= 0.0:
        parser.error("alignment tolerance and gate are invalid")
    if args.output.exists():
        parser.error("output already exists; refusing to overwrite evidence")
    report = audit(
        args.team_bag,
        args.truth_bag,
        tolerance_ns=int(args.alignment_tolerance_sec * 1e9),
        gate_m=float(args.gate_m),
    )
    atomic_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
