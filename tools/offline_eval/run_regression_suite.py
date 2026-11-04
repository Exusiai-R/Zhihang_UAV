#!/usr/bin/env python3
"""Run the production fusion pipeline over the fixed closed-bag corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import yaml


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from replay_dynamic_pipeline import replay as replay_dynamic  # noqa: E402
from replay_static_pipeline import replay as replay_static  # noqa: E402


AUTHORIZATION = "EVALUATE_BAG_ONLY"


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _dynamic_selected_classes(report):
    return sorted(
        name for name, row in report["stages"].items()
        if int(row["continuity_passed_snapshots"]) > 0)


def run_case(case, campaigns_root, fusion_config, localizer_config,
             acceptance_config):
    started = time.monotonic()
    run_id = str(case["run_id"])
    root = campaigns_root / run_id
    team_bag = root / "team.bag"
    truth_bag = root / "truth.bag"
    missing = [str(path) for path in (team_bag, truth_bag) if not path.is_file()]
    if missing:
        return {"name": case["name"], "run_id": run_id, "passed": False,
                "error": "missing evidence: " + ", ".join(missing)}
    result = {"name": case["name"], "run_id": run_id, "checks": {}}
    if bool(case.get("static", False)):
        result["static"] = replay_static(
            team_bag, truth_bag, fusion_config, acceptance_config)
        if bool(case.get("require_static_pass", False)):
            result["checks"]["static_pass"] = bool(
                result["static"]["passed"])
    if bool(case.get("dynamic", False)):
        result["dynamic"] = replay_dynamic(
            team_bag, truth_bag, localizer_config, fusion_config)
        selected = set(_dynamic_selected_classes(result["dynamic"]))
        required = set(str(value) for value in case.get(
            "require_dynamic_classes", ()))
        forbidden = set(str(value) for value in case.get(
            "forbid_dynamic_classes", ()))
        if required:
            result["checks"]["required_dynamic_classes"] = required.issubset(
                selected)
        if forbidden:
            result["checks"]["forbidden_dynamic_classes"] = not bool(
                forbidden.intersection(selected))
        result["selected_dynamic_classes"] = sorted(selected)
    result["elapsed_sec"] = time.monotonic() - started
    result["passed"] = all(result["checks"].values())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorization", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cases", type=Path, default=(
        SCRIPT_DIR / "config/regression_cases.yaml"))
    parser.add_argument("--campaigns-root", type=Path, default=(
        ROOT / "output/p2_campaigns"))
    parser.add_argument("--fusion-config", type=Path, default=(
        ROOT / "src/zhihang_target_fusion/config/fusion_three_uav.yaml"))
    parser.add_argument("--localizer-config", type=Path, default=(
        ROOT / "src/zhihang_target_fusion/config/localizer_uav0.yaml"))
    parser.add_argument("--acceptance-config", type=Path, default=(
        SCRIPT_DIR / "config/p2_acceptance.yaml"))
    parser.add_argument("--model", type=Path, default=(
        ROOT / "train_result/8.11/zhihang_model8_v2_realview_train_result_20260811"
        "/models/yolo26s_realview_v2_epoch60.onnx"))
    args = parser.parse_args()
    if args.authorization != AUTHORIZATION:
        parser.error("authorization must be {}".format(AUTHORIZATION))
    if args.output.exists():
        parser.error("output already exists; refusing to overwrite evidence")
    config = yaml.safe_load(args.cases.read_text(encoding="utf-8"))
    started = time.monotonic()
    cases = [run_case(
        case, args.campaigns_root.resolve(), args.fusion_config.resolve(),
        args.localizer_config.resolve(), args.acceptance_config.resolve())
        for case in config["cases"]]
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    report = {
        "schema_version": 1,
        "passed": all(row["passed"] for row in cases),
        "elapsed_sec": time.monotonic() - started,
        "git_commit": git_commit,
        "config_sha256": {
            "cases": _sha256(args.cases),
            "fusion": _sha256(args.fusion_config),
            "localizer": _sha256(args.localizer_config),
            "acceptance": _sha256(args.acceptance_config),
        },
        "model_sha256": _sha256(args.model) if args.model.is_file() else None,
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name("." + args.output.name + ".tmp")
    temporary.write_text(json.dumps(
        report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({
        "passed": report["passed"],
        "elapsed_sec": report["elapsed_sec"],
        "output": str(args.output),
        "cases": [{"name": row["name"], "passed": row["passed"]}
                  for row in cases],
    }, ensure_ascii=False, sort_keys=True))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
