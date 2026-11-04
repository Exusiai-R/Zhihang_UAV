#!/usr/bin/env python3
"""Render filtered final situation maps from one closed P2 team bag."""

import argparse
import json
import sys
from pathlib import Path

import rosbag


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/zhihang_score_adapter/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from situation_map import render_situation_maps
from zhihang_score_adapter.score_core import (
    DynamicTrackHistory,
    TrackRecord,
    select_dynamic_score_records,
)


STATIC_TOPIC = "/team/fusion/static_targets"
DYNAMIC_TOPIC = "/team/fusion/dynamic_tracks"


def record(track):
    return TrackRecord(
        track_id=int(track.track_id), class_id=int(track.class_id),
        class_name=str(track.class_name), state=int(track.state),
        first_seen_ns=int(track.first_seen_ns), last_seen_ns=int(track.last_seen_ns),
        position_xy=(float(track.position_enu.x), float(track.position_enu.y)),
        first_position_xy=(float(track.first_position_enu.x),
                           float(track.first_position_enu.y)),
        last_observed_position_xy=(float(track.last_observed_position_enu.x),
                                   float(track.last_observed_position_enu.y)),
        hit_count=int(track.hit_count), confidence=float(track.confidence),
    )


def read_tracks(team_bag):
    strongest_static = {}
    history = DynamicTrackHistory()
    dynamic_points = {}
    with rosbag.Bag(str(team_bag), "r") as bag:
        for topic, message, _ in bag.read_messages(
                topics=[STATIC_TOPIC, DYNAMIC_TOPIC]):
            rows = []
            for track in message.tracks:
                if int(track.state) not in (1, 2):
                    continue
                row = record(track)
                rows.append(row)
                if topic == STATIC_TOPIC:
                    quality = (row.hit_count, row.confidence, -row.track_id)
                    old = strongest_static.get(row.class_id)
                    if old is None or quality > old[0]:
                        strongest_static[row.class_id] = (quality, row)
                else:
                    key = (row.class_id, row.track_id, row.first_seen_ns)
                    dynamic_points.setdefault(key, {})[row.last_seen_ns] = (
                        row.last_observed_position_xy[0],
                        row.last_observed_position_xy[1])
            if topic == DYNAMIC_TOPIC:
                history.update(rows)
    static_rows = tuple(strongest_static[key][1] for key in sorted(strongest_static))
    selected = select_dynamic_score_records(static_rows, history.snapshot())
    return static_rows, selected, dynamic_points


def build_rows(static_records, dynamic_records, dynamic_points):
    static_rows = [{
        "class_id": row.class_id, "class_name": row.class_name,
        "x": row.position_xy[0], "y": row.position_xy[1],
        "first_seen_ns": row.first_seen_ns, "confidence": row.confidence,
    } for row in static_records]
    dynamic_rows = []
    for row in dynamic_records:
        key = (row.class_id, row.track_id, row.first_seen_ns)
        points = dynamic_points.get(key, {})
        points.setdefault(row.first_seen_ns, row.first_position_xy)
        points.setdefault(row.last_seen_ns, row.last_observed_position_xy)
        dynamic_rows.append({
            "class_id": row.class_id, "class_name": row.class_name,
            "track_id": row.track_id,
            "points": [(stamp, xy[0], xy[1])
                       for stamp, xy in sorted(points.items())],
        })
    return static_rows, dynamic_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("team_bag", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.team_bag.name.endswith(".active") or not args.team_bag.is_file():
        parser.error("team_bag must be a closed bag")
    static, dynamic, points = read_tracks(args.team_bag)
    static_rows, dynamic_rows = build_rows(static, dynamic, points)
    report = render_situation_maps(static_rows, dynamic_rows, args.output)
    report["source_team_bag"] = str(args.team_bag.resolve())
    (args.output / "situation_map_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())

