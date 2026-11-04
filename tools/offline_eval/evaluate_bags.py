#!/usr/bin/env python3
"""Fail-closed CLI for P2 bag evaluation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from zhihang_offline_eval.bag_adapter import (
    inspect_bag,
    load_sync_metrics,
    load_team_tracks,
    load_truth,
)
from zhihang_offline_eval.guard import EvidenceError, validate_evidence
from zhihang_offline_eval.metrics import evaluate_dynamic_tracks, evaluate_static_tracks


def _load_yaml(path: Path):
    try:
        import yaml
    except ImportError as exc:
        raise EvidenceError("PyYAML is unavailable: {}".format(exc))
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise EvidenceError("acceptance config root must be a mapping")
    return data


def _atomic_json(path: Path, payload) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--team-bag", required=True, type=Path)
    parser.add_argument("--truth-bag", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--offline-truth-authorization", required=True)
    args = parser.parse_args()
    try:
        manifest, hashes = validate_evidence(
            args.team_bag, args.truth_bag, args.manifest,
            args.offline_truth_authorization,
        )
        config = _load_yaml(args.config)
        team_topics, team_start, team_end = inspect_bag(args.team_bag)
        truth_topics, truth_start, truth_end = inspect_bag(args.truth_bag)
        forbidden_team_topics = {
            "/gazebo/model_states",
            "/gazebo/set_model_states",
            "/team/offline_eval/target_truth",
        }
        leaked = sorted(forbidden_team_topics.intersection(team_topics))
        if leaked:
            raise EvidenceError("team bag contains forbidden truth topics: " + ", ".join(leaked))
        unexpected_truth = sorted(set(truth_topics) - {"/team/offline_eval/target_truth"})
        if unexpected_truth:
            raise EvidenceError("truth bag is not isolated: " + ", ".join(unexpected_truth))
        overlap_start, overlap_end = max(team_start, truth_start), min(team_end, truth_end)
        if overlap_end <= overlap_start:
            raise EvidenceError("team and truth bags have no time overlap")

        static_tracks, dynamic_samples = load_team_tracks(args.team_bag)
        target_names = tuple(config.get("static_classes", ())) + tuple(config.get("dynamic_classes", ()))
        truth_by_time = load_truth(args.truth_bag, target_names)
        latest_truth = truth_by_time[max(truth_by_time)]
        static_truth = tuple(item for item in latest_truth if item.class_name in set(config["static_classes"]))
        static_metrics = evaluate_static_tracks(static_tracks, static_truth)
        dynamic_truth = {
            stamp: tuple(item for item in rows if item.class_name in set(config["dynamic_classes"]))
            for stamp, rows in truth_by_time.items()
        }
        dynamic_truth = {stamp: rows for stamp, rows in dynamic_truth.items() if rows}
        dynamic_metrics = evaluate_dynamic_tracks(
            dynamic_samples,
            dynamic_truth,
            alignment_tolerance_ns=int(float(config.get("alignment_tolerance_sec", 0.15)) * 1e9),
        )
        sync_metrics = load_sync_metrics(args.team_bag)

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
            "sync_valid_rate": sync_metrics["sync_valid_rate"] >= float(limits["sync_valid_rate"]),
            "pose_gap_p95": sync_metrics["pose_gap_p95_ms"] is not None and sync_metrics["pose_gap_p95_ms"] <= float(limits["pose_gap_p95_ms"]),
        }
        report = {
            "schema_version": 1,
            "passed": all(checks.values()),
            "checks": checks,
            "manifest_run_id": manifest.get("run_id"),
            "evidence_sha256": hashes,
            "time_overlap_ns": [overlap_start, overlap_end],
            "topics": {"team": team_topics, "truth": truth_topics},
            "static": static_metrics,
            "dynamic": dynamic_metrics,
            "synchronization": sync_metrics,
        }
        output = args.output.resolve()
        if output.exists() and any(output.iterdir()):
            raise EvidenceError("output directory must be new or empty")
        output.mkdir(parents=True, exist_ok=True)
        _atomic_json(output / "report.json", report)
        lines = ["# P2 offline acceptance", "", "Result: **{}**".format("PASS" if report["passed"] else "FAIL"), "", "## Checks", ""]
        lines.extend("- [{}] {}".format("x" if value else " ", key) for key, value in checks.items())
        (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        with (output / "acceptance.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("check", "passed"))
            writer.writerows(sorted(checks.items()))
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
        return 0 if report["passed"] else 2
    except Exception as exc:
        print(json.dumps({"passed": False, "error": str(exc)}, ensure_ascii=False, sort_keys=True), file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
