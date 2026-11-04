#!/usr/bin/env python3

import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "extract_truth_target_frames.py"
SPEC = importlib.util.spec_from_file_location("extract_truth_target_frames", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class TargetCandidateTest(unittest.TestCase):
    def test_selects_matching_target_at_required_scale_and_distance(self):
        rows = [{"class_name": "suv_camo", "short_side_px": 18.0, "distance_m": 92.0}]
        selected, reason = MODULE.target_candidate(rows, "suv_camo", 12.0, 150.0)
        self.assertEqual(reason, "selected")
        self.assertIs(selected, rows[0])

    def test_rejects_tiny_and_far_projection(self):
        tiny = [{"class_name": "suv_camo", "short_side_px": 5.0, "distance_m": 80.0}]
        self.assertEqual(MODULE.target_candidate(tiny, "suv_camo", 12.0, 150.0)[1],
                         "below_minimum_px")
        far = [{"class_name": "person_red", "short_side_px": 20.0, "distance_m": 180.0}]
        self.assertEqual(MODULE.target_candidate(far, "person_red", 12.0, 150.0)[1],
                         "beyond_maximum_distance")
        edge = [{"class_name": "suv_camo", "short_side_px": 20.0,
                 "distance_m": 80.0, "edge_clipped": True}]
        self.assertEqual(MODULE.target_candidate(edge, "suv_camo", 12.0, 150.0)[1],
                         "edge_clipped")

    def test_rate_limit_is_per_source_timestamp(self):
        self.assertTrue(MODULE.rate_allowed(None, 1_000_000_000, 5.0))
        self.assertFalse(MODULE.rate_allowed(1_000_000_000, 1_100_000_000, 5.0))
        self.assertTrue(MODULE.rate_allowed(1_000_000_000, 1_200_000_000, 5.0))

    def test_nearest_index_reuses_sorted_timestamp_table(self):
        index = MODULE.NearestIndex(((100, "a"), (200, "b"), (300, "c")))
        self.assertEqual(index.nearest(240, 50), ("b", 40))
        self.assertEqual(index.nearest(260, 50), ("c", 40))
        self.assertEqual(index.nearest(400, 50), (None, 100))


if __name__ == "__main__":
    unittest.main()
