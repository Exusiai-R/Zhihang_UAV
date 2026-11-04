#!/usr/bin/env python3
"""Replay localized observations and describe internal dynamic candidates."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import rosbag


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/zhihang_target_fusion/src"))

from zhihang_target_fusion.dynamic_tracker import DynamicMeasurement, DynamicTargetTracker


AUTHORIZATION = "EVALUATE_BAG_ONLY"
TOPICS = tuple(
    "/team/localization/uav{}/observation_batches".format(index)
    for index in range(3)
)
DYNAMIC_CLASS_IDS = {6, 7}


def snapshot_row(snapshot):
    displacement = math.hypot(
        snapshot.last_observed_position_xy[0] - snapshot.first_position_xy[0],
        snapshot.last_observed_position_xy[1] - snapshot.first_position_xy[1],
    )
    duration_sec = (
        snapshot.last_observation_stamp_ns - snapshot.first_stamp_ns
    ) * 1e-9
    return {
        "internal_track_id": snapshot.track_id,
        "class_id": snapshot.class_id,
        "class_name": snapshot.class_name,
        "hits": snapshot.hits,
        "misses": snapshot.misses,
        "confirmed": snapshot.confirmed,
        "first_stamp_ns": snapshot.first_stamp_ns,
        "last_observation_stamp_ns": snapshot.last_observation_stamp_ns,
        "duration_sec": duration_sec,
        "first_xy": list(snapshot.first_position_xy),
        "last_observed_xy": list(snapshot.last_observed_position_xy),
        "displacement_m": displacement,
        "endpoint_average_speed_mps": (
            displacement / duration_sec if duration_sec > 0.0 else None
        ),
        "ekf_velocity_mps": math.hypot(*snapshot.velocity_xy),
    }


def audit(team_bag: Path):
    grouped = defaultdict(list)
    total_batches = 0
    with rosbag.Bag(str(team_bag), "r") as bag:
        topics = set(bag.get_type_and_topic_info().topics)
        missing = sorted(set(TOPICS) - topics)
        if missing:
            raise ValueError("team bag lacks observation topics: " + ", ".join(missing))
        if "/team/offline_eval/target_truth" in topics or "/gazebo/model_states" in topics:
            raise ValueError("team bag contains forbidden truth")
        for _topic, message, _time in bag.read_messages(topics=list(TOPICS)):
            total_batches += 1
            if not bool(message.sync_valid):
                continue
            stamp = (
                int(message.header.stamp.secs) * 1_000_000_000
                + int(message.header.stamp.nsecs)
            )
            for observation in message.observations:
                if int(observation.class_id) not in DYNAMIC_CLASS_IDS:
                    continue
                grouped[stamp].append(DynamicMeasurement.create(
                    stamp,
                    int(observation.class_id),
                    str(observation.class_name),
                    (observation.position_enu.x, observation.position_enu.y),
                    tuple(observation.covariance_xy),
                    float(observation.confidence),
                    str(message.uav_id),
                ))

    tracker = DynamicTargetTracker(
        process_acceleration_std=1.5,
        initial_velocity_std=5.0,
        mahalanobis_gate_sq=9.21,
        confirm_hits=3,
        max_misses=3,
        max_coast_sec=3.0,
    )
    latest = {}
    for stamp in sorted(grouped):
        snapshots = tracker.step(stamp, grouped[stamp])
        for snapshot in snapshots:
            previous = latest.get(snapshot.track_id)
            row = snapshot_row(snapshot)
            if previous is None or row["last_observation_stamp_ns"] >= previous["last_observation_stamp_ns"]:
                latest[snapshot.track_id] = row

    candidates = sorted(
        (row for row in latest.values() if row["confirmed"]),
        key=lambda row: (row["class_id"], row["first_stamp_ns"], row["internal_track_id"]),
    )
    return {
        "schema_version": 1,
        "authorization": AUTHORIZATION,
        "total_batches": total_batches,
        "measurement_stamps": len(grouped),
        "confirmed_candidate_count": len(candidates),
        "confirmed_candidates": candidates,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--team-bag", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--authorization", required=True)
    args = parser.parse_args()
    if args.authorization != AUTHORIZATION:
        parser.error("authorization must be {}".format(AUTHORIZATION))
    if args.output.exists():
        parser.error("output already exists; refusing to overwrite evidence")
    report = audit(args.team_bag)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name("." + args.output.name + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
