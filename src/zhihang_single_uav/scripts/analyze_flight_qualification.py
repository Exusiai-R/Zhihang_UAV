#!/usr/bin/env python3
"""Evaluate one flight-recorder directory and print a stable JSON verdict."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from zhihang_single_uav.qualification import QualificationLimits, evaluate_qualification


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--loop-p95-ms", type=float, default=120.0)
    parser.add_argument("--setpoint-p95-ms", type=float, default=120.0)
    parser.add_argument(
        "--allow-historical-v1",
        action="store_true",
        help="audit old schema-v1 logs; they are never current-code evidence",
    )
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    try:
        summary = _load_json(run_dir / "mission_summary.json")
        events = [
            json.loads(line)
            for line in (run_dir / "flight_events.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        limits = QualificationLimits(
            loop_p95_ms=args.loop_p95_ms,
            setpoint_p95_ms=args.setpoint_p95_ms,
            allow_historical_v1=args.allow_historical_v1,
        )
        result = evaluate_qualification(summary, events, limits)
        print(json.dumps(asdict(result), ensure_ascii=False, sort_keys=True, indent=2))
        return 0 if result.passed else 2
    except Exception as exc:
        print(
            json.dumps(
                {"passed": False, "failures": ["qualification input error: {}".format(exc)]},
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
        )
        return 3


if __name__ == "__main__":
    sys.exit(main())
