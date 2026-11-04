#!/usr/bin/env python3
import unittest

from zhihang_target_fusion.dynamic_continuity import DynamicOutputContinuity
from zhihang_target_fusion.dynamic_tracker import DynamicTrackSnapshot


SECOND = 1_000_000_000


def snapshot(stamp, xy, class_id=6, track_id=1):
    name = "suv_camo" if class_id == 6 else "person_red"
    return DynamicTrackSnapshot(
        track_id, class_id, name, xy, (1.0, 0.0), tuple([1.0] * 16),
        0.9, 10, 0, True, SECOND, (0.0, 0.0), stamp, xy, stamp)


class DynamicOutputContinuityTest(unittest.TestCase):
    def test_two_consecutive_far_tracks_never_replace_public_endpoint(self):
        policy = DynamicOutputContinuity(1.5, 12.0)
        self.assertEqual(len(policy.filter((snapshot(SECOND, (10.0, 10.0)),))), 1)
        self.assertEqual(policy.filter((snapshot(2 * SECOND, (100.0, 100.0), track_id=2),)), ())
        self.assertEqual(policy.filter((snapshot(3 * SECOND, (101.0, 100.0), track_id=2),)), ())
        self.assertEqual(policy.rejected, 2)

    def test_reacquired_track_may_continue_at_official_speed(self):
        policy = DynamicOutputContinuity(1.5, 12.0)
        policy.filter((snapshot(SECOND, (10.0, 10.0)),))
        rows = policy.filter((snapshot(21 * SECOND, (38.0, 10.0), track_id=7),))
        self.assertEqual(len(rows), 1)

    def test_classes_have_independent_anchors(self):
        policy = DynamicOutputContinuity()
        rows = policy.filter((
            snapshot(SECOND, (10.0, 10.0), class_id=6),
            snapshot(SECOND, (1000.0, 500.0), class_id=7),
        ))
        self.assertEqual(len(rows), 2)


if __name__ == "__main__":
    unittest.main()
