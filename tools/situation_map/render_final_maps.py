#!/usr/bin/env python3
"""Reproduce the two maps delivered for campaign 20260815T120025Z."""

import json
from pathlib import Path

from situation_map import render_situation_maps


STATIC_ROWS = [
    {"class_id": 0, "class_name": "prius_hybrid", "x": 454.0079650878906,
     "y": 732.9691772460938, "first_seen_ns": 2015415000000, "confidence": None},
    {"class_id": 1, "class_name": "car_lexus", "x": 1587.4390869140625,
     "y": -76.94087219238281, "first_seen_ns": 1594545000000, "confidence": None},
    {"class_id": 2, "class_name": "car_opel", "x": 663.7560424804688,
     "y": -296.2449645996094, "first_seen_ns": 1321848000000, "confidence": None},
    {"class_id": 3, "class_name": "person_white", "x": 511.4266052246094,
     "y": -223.64337158203125, "first_seen_ns": 1791029000000, "confidence": None},
    {"class_id": 4, "class_name": "prius_hybrid_camo", "x": 1549.0068359375,
     "y": -379.0592346191406, "first_seen_ns": 1437934000000, "confidence": None},
    {"class_id": 5, "class_name": "fire_truck", "x": 513.4581909179688,
     "y": 894.4171142578125, "first_seen_ns": 1823106000000, "confidence": None},
]

DYNAMIC_ROWS = [
    {"class_id": 7, "class_name": "person_red", "track_id": 8,
     "points": [
         [1358553000000, 1260.86572265625, -300.2178039550781],
         [1360221000000, 1259.937255859375, -303.3380432128906],
     ]},
    {"class_id": 6, "class_name": "suv_camo", "track_id": 2000006,
     "points": [
         [1281945000000, 377.11700439453125, 374.96856689453125],
         [2937743000000, 1399.461669921875, -133.0304412841797],
     ]},
]


def main():
    output = Path(__file__).resolve().parents[1] / "01_正式提交材料" / "态势图"
    report = render_situation_maps(STATIC_ROWS, DYNAMIC_ROWS, output)
    source = {
        "campaign_id": "20260815T120025Z",
        "score_bag_sha256": "85911a57afe99b4b80f273456dfccd8f8a97bd8ab318e75106ca613004db66d1",
        "static_source": "first official score message, restored class names by fixed class order",
        "dynamic_source": "first official score message endpoints",
        "person_red_quality": "actual public track; offline median error 5.08 m",
        "suv_camo_quality": "completion fallback from weak localized candidates; not a valid public track",
        "static_rows": STATIC_ROWS,
        "dynamic_rows": DYNAMIC_ROWS,
        "renderer_report": report,
    }
    (output / "map_source_and_quality.json").write_text(
        json.dumps(source, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
