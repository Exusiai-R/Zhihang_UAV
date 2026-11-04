#!/usr/bin/env python3
"""CLI for exporting review frames from a closed P2 team bag."""

import argparse
import json
from pathlib import Path

from debug_frame_handoff import export_closed_bag


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("team_bag", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--empty-stride", type=int, default=10,
                        help="keep every Nth frame with no detections; 0 disables")
    args = parser.parse_args()
    print(json.dumps(export_closed_bag(args.team_bag, args.output, args.empty_stride), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

