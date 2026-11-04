#!/usr/bin/env python3

import json
import tempfile
import unittest
from pathlib import Path
import sys

from PIL import Image


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from situation_map import render_situation_maps, world_to_pixel


class SituationMapTest(unittest.TestCase):
    def test_world_coordinate_orientation(self):
        top_left = world_to_pixel(0, 1000, (1400, 1000))
        bottom_right = world_to_pixel(2000, -1000, (1400, 1000))
        self.assertLess(top_left[0], bottom_right[0])
        self.assertLess(top_left[1], bottom_right[1])

    def test_renders_complete_full_and_dynamic_maps(self):
        static = [{"class_id": 0, "class_name": "prius_hybrid",
                   "x": 300, "y": 400, "first_seen_ns": 1_000_000_000,
                   "confidence": 0.9}]
        dynamic = [
            {"class_id": 6, "class_name": "suv_camo", "track_id": 7,
             "points": [(1_000_000_000, 100, -100),
                        (2_000_000_000, 110, -100)]},
            {"class_id": 7, "class_name": "person_red", "track_id": 8,
             "points": [(1_000_000_000, 500, 200),
                        (2_000_000_000, 500, 210)]},
        ]
        with tempfile.TemporaryDirectory() as value:
            output = Path(value)
            report = render_situation_maps(static, dynamic, output)
            self.assertTrue(report["complete"])
            for name in ("full_situation_map.png", "dynamic_situation_map.png"):
                with Image.open(output / name) as image:
                    self.assertEqual(image.size, (1400, 1000))
                    image.verify()
            stored = json.loads(
                (output / "situation_map_report.json").read_text())
            self.assertEqual(stored["dynamic_classes"], ["person_red", "suv_camo"])

    def test_incomplete_map_is_explicit(self):
        with tempfile.TemporaryDirectory() as value:
            report = render_situation_maps([], [], Path(value))
            self.assertFalse(report["complete"])


if __name__ == "__main__":
    unittest.main()
