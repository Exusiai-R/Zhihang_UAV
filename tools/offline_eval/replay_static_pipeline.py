#!/usr/bin/env python3
"""Replay production static fusion against immutable observation bags."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import sys

import rosbag
import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/offline_eval"))
sys.path.insert(0, str(ROOT / "src/zhihang_target_fusion/src"))

from zhihang_offline_eval.bag_adapter import (  # noqa: E402
    OBSERVATION_TOPICS,
    load_truth,
)
from zhihang_offline_eval.metrics import (  # noqa: E402
    PointTarget,
    evaluate_static_tracks,
)
from zhihang_target_fusion.output_policy import (  # noqa: E402
    select_static_outputs_with_diagnostics,
)
from zhihang_target_fusion.semantics import STATIC_CLASS_IDS  # noqa: E402
from zhihang_target_fusion.static_fusion import (  # noqa: E402
    StaticMeasurement,
    StaticTargetFusion,
)


AUTHORIZATION = "EVALUATE_BAG_ONLY"


def replay(team_bag: Path, truth_bag: Path, fusion_config: Path,
           acceptance_config: Path):
    fusion = yaml.safe_load(fusion_config.read_text(encoding="utf-8"))
    acceptance = yaml.safe_load(acceptance_config.read_text(encoding="utf-8"))
    grouped = defaultdict(list)
    with rosbag.Bag(str(team_bag), "r") as bag:
        for topic, message, bag_time in bag.read_messages(
                topics=OBSERVATION_TOPICS):
            if not bool(message.sync_valid):
                continue
            stamp_ns = int(message.header.stamp.to_nsec() or bag_time.to_nsec())
            for observation in message.observations:
                class_id = int(observation.class_id)
                if class_id not in STATIC_CLASS_IDS:
                    continue
                grouped[stamp_ns].append(StaticMeasurement.create(
                    stamp_ns,
                    class_id,
                    str(observation.class_name),
                    (float(observation.position_enu.x),
                     float(observation.position_enu.y)),
                    tuple(float(value) for value in observation.covariance_xy),
                    float(observation.confidence),
                    str(observation.uav_id),
                ))

    engine = StaticTargetFusion(
        distance_gate_m=float(fusion["static_distance_gate_m"]),
        confirm_hits=int(fusion["confirm_hits"]),
    )
    for stamp_ns in sorted(grouped):
        engine.step(stamp_ns, grouped[stamp_ns])
    selected, diagnostics = select_static_outputs_with_diagnostics(
        engine.export_snapshot(),
        cluster_radius_m=float(fusion["static_output_cluster_radius_m"]),
        anchor_xy=fusion["static_output_anchor_xy"],
        revisit_margin=float(fusion.get("static_revisit_score_margin", 0.08)),
        revisit_covariance_std_m=float(fusion.get(
            "static_revisit_covariance_std_m", 3.0)),
    )
    names = tuple(acceptance["static_classes"]) + tuple(
        acceptance["dynamic_classes"])
    truth_by_time = load_truth(truth_bag, names)
    latest_truth = truth_by_time[max(truth_by_time)]
    static_names = set(acceptance["static_classes"])
    truth = tuple(row for row in latest_truth if row.class_name in static_names)
    predictions = tuple(PointTarget(
        row.class_name, row.position_xy[0], row.position_xy[1],
        str(row.track_id)) for row in selected)
    metrics = evaluate_static_tracks(predictions, truth)
    limits = acceptance["limits"]
    checks = {
        "static_count": metrics["confirmed_count"] >= int(
            limits["static_required_count"]),
        "static_median": metrics["localization_median_m"] is not None
        and metrics["localization_median_m"] <= float(
            limits["localization_median_m"]),
        "static_p90": metrics["localization_p90_m"] is not None
        and metrics["localization_p90_m"] <= float(
            limits["localization_p90_m"]),
        "static_duplicates": metrics["duplicate_rate"] <= float(
            limits["static_duplicate_rate"]),
        "static_wrong_merge": metrics["wrong_merge_rate"] <= float(
            limits["static_wrong_merge_rate"]),
    }
    return {
        "schema_version": 1,
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": metrics,
        "selection": [asdict(row) for row in diagnostics],
        "predictions": [
            {"class_name": row.class_name, "track_id": row.track_id,
             "x": row.position_xy[0], "y": row.position_xy[1]}
            for row in selected
        ],
        "truth": [
            {"class_name": row.class_name, "x": row.x, "y": row.y}
            for row in truth
        ],
        "input_epoch_count": len(grouped),
        "internal_confirmed_count": len(engine.export_snapshot()),
        "internal_snapshots": [
            {
                "track_id": row.track_id,
                "class_id": row.class_id,
                "class_name": row.class_name,
                "x": row.position_xy[0],
                "y": row.position_xy[1],
                "hits": row.hits,
                "source_count": row.source_count,
                "mean_confidence": row.mean_confidence,
                "covariance_xy": list(row.covariance_xy),
            }
            for row in engine.export_snapshot()
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--team-bag", required=True, type=Path)
    parser.add_argument("--truth-bag", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--authorization", required=True)
    parser.add_argument("--fusion-config", type=Path, default=(
        ROOT / "src/zhihang_target_fusion/config/fusion_three_uav.yaml"))
    parser.add_argument("--acceptance-config", type=Path, default=(
        ROOT / "tools/offline_eval/config/p2_acceptance.yaml"))
    args = parser.parse_args()
    if args.authorization != AUTHORIZATION:
        parser.error("authorization must be {}".format(AUTHORIZATION))
    if args.output.exists():
        parser.error("output already exists; refusing to overwrite evidence")
    report = replay(
        args.team_bag.resolve(), args.truth_bag.resolve(),
        args.fusion_config.resolve(), args.acceptance_config.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name("." + args.output.name + ".tmp")
    temporary.write_text(json.dumps(
        report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
