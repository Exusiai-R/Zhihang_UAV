#!/usr/bin/env python3

import math
import unittest

import numpy as np

from zhihang_target_fusion.pose_buffer import PoseBuffer, TimedPose


class PoseBufferTest(unittest.TestCase):
    def test_interpolates_position_and_yaw(self):
        buffer = PoseBuffer(10_000_000_000)
        buffer.add(TimedPose.create(1_000_000_000, (0, 0, 10), (0, 0, 0, 1)))
        buffer.add(TimedPose.create(3_000_000_000, (2, 4, 10), (0, 0, 1, 0)))
        result = buffer.interpolate(2_000_000_000, 1_100_000_000)
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result.position, (1, 2, 10), atol=1e-9)
        self.assertAlmostEqual(abs(result.quaternion_xyzw[2]), math.sqrt(0.5), places=6)
        self.assertAlmostEqual(abs(result.quaternion_xyzw[3]), math.sqrt(0.5), places=6)
        quality = buffer.interpolate_with_quality(2_000_000_000, 1_100_000_000)
        self.assertEqual(quality.max_bracket_gap_ns, 1_000_000_000)

    def test_rejects_unbracketed_or_stale_pose(self):
        buffer = PoseBuffer(10_000_000_000)
        buffer.add(TimedPose.create(1_000, (0, 0, 1), (0, 0, 0, 1)))
        buffer.add(TimedPose.create(3_000, (0, 0, 1), (0, 0, 0, 1)))
        self.assertIsNone(buffer.interpolate(500, 1_000))
        self.assertIsNone(buffer.interpolate(2_000, 999))

    def test_time_reset_clears_previous_run(self):
        buffer = PoseBuffer(10_000)
        buffer.add(TimedPose.create(5_000, (0, 0, 1), (0, 0, 0, 1)))
        buffer.add(TimedPose.create(100, (1, 0, 1), (0, 0, 0, 1)))
        self.assertEqual(len(buffer), 1)


if __name__ == "__main__":
    unittest.main()
