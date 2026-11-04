#!/usr/bin/env python3
import math
import unittest

import numpy as np

from zhihang_target_fusion.frame_transform import PoseFrameCalibrator, quaternion_from_rpy
from zhihang_target_fusion.pose_buffer import TimedPose


class PoseFrameCalibratorTest(unittest.TestCase):
    def test_translation_anchor_maps_local_origin_to_official_spawn(self):
        calibrator = PoseFrameCalibrator((2.3, 8.0, 0.0), (0.0, 0.0, 0.0), sample_count=2)
        self.assertIsNone(calibrator.add(TimedPose.create(
            1, (-0.04, 0.01, -0.08), (0.0, 0.0, 0.0, -1.0))))
        origin = calibrator.add(TimedPose.create(
            2, (-0.04, 0.01, -0.08), (0.0, 0.0, 0.0, -1.0)))
        np.testing.assert_allclose(origin.position, (2.3, 8.0, 0.0), atol=1e-9)
        np.testing.assert_allclose(
            calibrator.world_from_local_translation,
            (2.34, 7.99, 0.08),
            atol=1e-9,
        )
        moved = calibrator.add(TimedPose.create(
            3, (0.96, 2.01, 9.92), (0.0, 0.0, 0.0, -1.0)))
        np.testing.assert_allclose(moved.position, (3.3, 10.0, 10.0), atol=1e-9)

    def test_orientation_anchor_rotates_local_axes(self):
        local_yaw_90 = quaternion_from_rpy(0.0, 0.0, math.pi / 2.0)
        calibrator = PoseFrameCalibrator((0, 0, 0), (0, 0, 0), sample_count=2)
        calibrator.add(TimedPose.create(1, (0, 0, 0), local_yaw_90))
        calibrator.add(TimedPose.create(2, (0, 0, 0), local_yaw_90))
        moved = calibrator.add(TimedPose.create(3, (1, 0, 0), local_yaw_90))
        np.testing.assert_allclose(moved.position, (0.0, -1.0, 0.0), atol=1e-9)
        self.assertAlmostEqual(abs(moved.quaternion_xyzw[3]), 1.0, places=7)

    def test_yaw_only_alignment_keeps_two_kilometre_map_level(self):
        local_origin_position = np.asarray((0.17, -0.09, -0.31))
        body_at_rest = quaternion_from_rpy(
            math.radians(1.0), math.radians(-1.0), math.radians(12.0)
        )
        calibrator = PoseFrameCalibrator(
            (2.3, 8.0, 0.0),
            (0.0, 0.0, 0.0),
            sample_count=2,
            yaw_only=True,
        )
        calibrator.add(TimedPose.create(
            1, local_origin_position, body_at_rest
        ))
        calibrator.add(TimedPose.create(
            2, local_origin_position, body_at_rest
        ))

        transform_q = calibrator.world_from_local_quaternion
        self.assertAlmostEqual(transform_q[0], 0.0, places=12)
        self.assertAlmostEqual(transform_q[1], 0.0, places=12)

        rotation = np.asarray([
            calibrator.transform(TimedPose.create(
                10 + axis,
                local_origin_position + offset,
                body_at_rest,
            )).position
            for axis, offset in enumerate(
                (np.asarray((1.0, 0.0, 0.0)),
                 np.asarray((0.0, 1.0, 0.0)),
                 np.asarray((0.0, 0.0, 1.0)))
            )
        ]) - np.asarray((2.3, 8.0, 0.0))
        rotation = rotation.T
        translation = np.asarray(calibrator.world_from_local_translation)
        local_home = local_origin_position
        for world_x in (120.0, 1880.0):
            for world_y in (-900.0, 900.0):
                world = np.asarray((world_x, world_y, 26.0))
                local = rotation.T @ (world - translation)
                self.assertAlmostEqual(
                    local[2] - local_home[2], 26.0, places=9
                )
                recovered = rotation @ local + translation
                np.testing.assert_allclose(recovered, world, atol=1e-9)

    def test_enu_position_axes_stay_fixed_while_body_yaw_is_corrected(self):
        local_origin = np.asarray((0.17, -0.09, -0.31))
        body_at_rest = quaternion_from_rpy(0.0, 0.0, math.radians(-3.4))
        calibrator = PoseFrameCalibrator(
            (2.3, 8.0, 0.0),
            (0.0, 0.0, 0.0),
            sample_count=2,
            yaw_only=True,
            rotate_position_axes=False,
        )
        calibrator.add(TimedPose.create(1, local_origin, body_at_rest))
        origin = calibrator.add(TimedPose.create(2, local_origin, body_at_rest))

        np.testing.assert_allclose(origin.position, (2.3, 8.0, 0.0), atol=1e-9)
        np.testing.assert_allclose(
            calibrator.world_from_local_quaternion,
            (0.0, 0.0, 0.0, 1.0),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            calibrator.transform(TimedPose.create(
                3,
                local_origin + np.asarray((1000.0, 250.0, 26.0)),
                body_at_rest,
            )).position,
            (1002.3, 258.0, 26.0),
            atol=1e-9,
        )
        corrected = calibrator.transform(TimedPose.create(
            4, local_origin, body_at_rest
        )).quaternion_xyzw
        np.testing.assert_allclose(corrected, (0.0, 0.0, 0.0, 1.0), atol=1e-9)

    def test_rotate_position_axes_must_be_boolean(self):
        with self.assertRaisesRegex(ValueError, "rotate_position_axes"):
            PoseFrameCalibrator(
                (0, 0, 0), (0, 0, 0), rotate_position_axes=1
            )

    def test_motion_during_calibration_is_rejected(self):
        calibrator = PoseFrameCalibrator(
            (0, 0, 0), (0, 0, 0), sample_count=2, max_position_spread_m=0.1)
        calibrator.add(TimedPose.create(1, (0, 0, 0), (0, 0, 0, 1)))
        with self.assertRaisesRegex(ValueError, "moved"):
            calibrator.add(TimedPose.create(2, (1, 0, 0), (0, 0, 0, 1)))

    def test_incomplete_calibration_can_reset_but_completed_is_immutable(self):
        calibrator = PoseFrameCalibrator((0, 0, 0), (0, 0, 0), sample_count=2)
        calibrator.add(TimedPose.create(1, (1, 2, 3), (0, 0, 0, 1)))
        self.assertEqual(calibrator.samples_collected, 1)
        calibrator.reset()
        self.assertEqual(calibrator.samples_collected, 0)
        calibrator.add(TimedPose.create(2, (0, 0, 0), (0, 0, 0, 1)))
        calibrator.add(TimedPose.create(3, (0, 0, 0), (0, 0, 0, 1)))
        with self.assertRaisesRegex(RuntimeError, "immutable"):
            calibrator.reset()


if __name__ == "__main__":
    unittest.main()
