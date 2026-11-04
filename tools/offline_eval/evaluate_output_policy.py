#!/usr/bin/env python3
"""Evaluate the competition output policy against immutable P2 bags."""

import argparse
import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(WORKSPACE / "devel/lib/python3/dist-packages"))
sys.path.insert(0, str(
    WORKSPACE / "src/zhihang_target_fusion/src"))

from zhihang_offline_eval.bag_adapter import (
    DYNAMIC_TOPIC,
    STATIC_TOPIC,
    inspect_bag,
    load_sync_metrics,
    load_truth,
)
from zhihang_offline_eval.guard import EvidenceError, validate_evidence
from zhihang_offline_eval.metrics import (
    PointTarget,
    TrackSample,
    evaluate_dynamic_tracks,
    evaluate_static_tracks,
)
from zhihang_target_fusion.dynamic_tracker import DynamicTrackSnapshot
from zhihang_target_fusion.output_policy import (
    select_dynamic_outputs,
    select_static_outputs,
)
from zhihang_target_fusion.static_fusion import StaticTargetSnapshot


def _load_yaml(path):
    import yaml
    result = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise EvidenceError("configuration root must be a mapping")
    return result


def _stamp_ns(message, bag_time):
    value = message.header.stamp.to_nsec()
    return int(value if value else bag_time.to_nsec())


def _static_snapshot(track):
    return StaticTargetSnapshot(
        int(track.track_id), int(track.class_id), str(track.class_name),
        (float(track.position_enu.x), float(track.position_enu.y)),
        tuple(float(value) for value in track.covariance_xy),
        float(track.confidence), int(track.hit_count), int(track.state) == 1,
        int(track.first_seen_ns), int(track.last_seen_ns),
    )


def _dynamic_snapshot(track, stamp_ns):
    covariance = [0.0] * 16
    covariance[0] = float(track.covariance_xy[0])
    covariance[1] = float(track.covariance_xy[1])
    covariance[4] = float(track.covariance_xy[2])
    covariance[5] = float(track.covariance_xy[3])
    covariance[10] = covariance[15] = 1.0
    return DynamicTrackSnapshot(
        int(track.track_id), int(track.class_id), str(track.class_name),
        (float(track.position_enu.x), float(track.position_enu.y)),
        (float(track.velocity_enu.x), float(track.velocity_enu.y)),
        tuple(covariance), float(track.confidence), int(track.hit_count),
        int(track.miss_count), int(track.state) in (1, 2),
        int(track.first_seen_ns),
        (float(track.first_position_enu.x), float(track.first_position_enu.y)),
        int(track.last_seen_ns),
        (float(track.last_observed_position_enu.x),
         float(track.last_observed_position_enu.y)),
        int(stamp_ns),
    )


def _load_policy_tracks(
    team_bag,
    cluster_radius_m,
    anchor_xy,
    dynamic_min_displacement_m=0.0,
    dynamic_max_average_speed_mps=None,
    dynamic_max_instantaneous_speed_mps=None,
):
    import rosbag

    latest_static = {}
    latest_static_stamp = {}
    dynamic = []
    with rosbag.Bag(str(team_bag), "r") as bag:
        for topic, message, bag_time in bag.read_messages(
            topics=[STATIC_TOPIC, DYNAMIC_TOPIC]
        ):
            stamp_ns = _stamp_ns(message, bag_time)
            if topic == STATIC_TOPIC:
                selected = select_static_outputs(
                    tuple(_static_snapshot(track) for track in message.tracks),
                    cluster_radius_m=cluster_radius_m,
                    anchor_xy=anchor_xy,
                )
                for track in selected:
                    if stamp_ns >= latest_static_stamp.get(track.class_id, -1):
                        latest_static[track.class_id] = PointTarget(
                            track.class_name, track.position_xy[0],
                            track.position_xy[1], str(track.track_id))
                        latest_static_stamp[track.class_id] = stamp_ns
            else:
                selected = select_dynamic_outputs(
                    tuple(_dynamic_snapshot(track, stamp_ns)
                          for track in message.tracks),
                    min_displacement_m=dynamic_min_displacement_m,
                    max_average_speed_mps=dynamic_max_average_speed_mps,
                    max_instantaneous_speed_mps=(
                        dynamic_max_instantaneous_speed_mps),
                )
                dynamic.extend(
                    TrackSample(
                        stamp_ns, track.track_id, track.class_name,
                        track.position_xy[0], track.position_xy[1],
                    )
                    for track in selected
                )
    dynamic.sort(key=lambda row: (row.stamp_ns, row.track_id))
    return tuple(latest_static.values()), tuple(dynamic)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--team-bag", required=True, type=Path)
    parser.add_argument("--truth-bag", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--offline-truth-authorization", required=True)
    parser.add_argument("--cluster-radius-m", type=float, default=10.0)
    parser.add_argument("--anchor-x", type=float, default=2.3)
    parser.add_argument("--anchor-y", type=float, default=8.0)
    parser.add_argument("--dynamic-min-displacement-m", type=float, default=0.0)
    parser.add_argument("--dynamic-max-average-speed-mps", type=float)
    parser.add_argument("--dynamic-max-instantaneous-speed-mps", type=float)
    args = parser.parse_args()

    manifest, hashes = validate_evidence(
        args.team_bag, args.truth_bag, args.manifest,
        args.offline_truth_authorization)
    config = _load_yaml(args.config)
    inspect_bag(args.team_bag)
    static_tracks, dynamic_samples = _load_policy_tracks(
        args.team_bag,
        args.cluster_radius_m,
        (args.anchor_x, args.anchor_y),
        args.dynamic_min_displacement_m,
        args.dynamic_max_average_speed_mps,
        args.dynamic_max_instantaneous_speed_mps,
    )
    names = tuple(config["static_classes"]) + tuple(config["dynamic_classes"])
    truth_by_time = load_truth(args.truth_bag, names)
    latest_truth = truth_by_time[max(truth_by_time)]
    static_truth = tuple(
        row for row in latest_truth if row.class_name in set(config["static_classes"]))
    dynamic_truth = {
        stamp: tuple(
            row for row in rows if row.class_name in set(config["dynamic_classes"]))
        for stamp, rows in truth_by_time.items()
    }
    dynamic_truth = {stamp: rows for stamp, rows in dynamic_truth.items() if rows}
    static_metrics = evaluate_static_tracks(static_tracks, static_truth)
    dynamic_metrics = evaluate_dynamic_tracks(
        dynamic_samples, dynamic_truth,
        alignment_tolerance_ns=int(
            float(config.get("alignment_tolerance_sec", 0.15)) * 1e9))
    sync = load_sync_metrics(args.team_bag)
    limits = config["limits"]
    checks = {
        "static_count": static_metrics["confirmed_count"] >= int(limits["static_required_count"]),
        "static_median": static_metrics["localization_median_m"] is not None and static_metrics["localization_median_m"] <= float(limits["localization_median_m"]),
        "static_p90": static_metrics["localization_p90_m"] is not None and static_metrics["localization_p90_m"] <= float(limits["localization_p90_m"]),
        "static_duplicates": static_metrics["duplicate_rate"] <= float(limits["static_duplicate_rate"]),
        "static_wrong_merge": static_metrics["wrong_merge_rate"] <= float(limits["static_wrong_merge_rate"]),
        "dynamic_switches": dynamic_metrics["id_switch_rate"] <= float(limits["dynamic_id_switch_rate"]),
        "dynamic_fragments": dynamic_metrics["fragmentation_rate"] <= float(limits["dynamic_fragmentation_rate"]),
        "dynamic_classes": set(config["dynamic_classes"]).issubset(dynamic_metrics["confirmed_classes"]),
        "sync_valid_rate": sync["sync_valid_rate"] >= float(limits["sync_valid_rate"]),
        "pose_gap_p95": sync["pose_gap_p95_ms"] is not None and sync["pose_gap_p95_ms"] <= float(limits["pose_gap_p95_ms"]),
    }
    report = {
        "schema_version": 1,
        "policy": {
            "name": "single_scored_target_per_class_v1",
            "static_cluster_radius_m": args.cluster_radius_m,
            "static_anchor_xy": [args.anchor_x, args.anchor_y],
            "dynamic_min_displacement_m": args.dynamic_min_displacement_m,
            "dynamic_max_average_speed_mps": args.dynamic_max_average_speed_mps,
            "dynamic_max_instantaneous_speed_mps": (
                args.dynamic_max_instantaneous_speed_mps),
        },
        "manifest_run_id": manifest.get("run_id"),
        "evidence_sha256": hashes,
        "checks": checks,
        "passed": all(checks.values()),
        "static": static_metrics,
        "dynamic": dynamic_metrics,
        "synchronization": sync,
    }
    output = args.output.resolve()
    if output.exists():
        raise EvidenceError("output path already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name("." + output.name + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"passed": False, "error": str(exc)}, sort_keys=True), file=sys.stderr)
        raise SystemExit(3)
