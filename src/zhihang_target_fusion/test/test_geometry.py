#!/usr/bin/env python3

import math
import unittest

from zhihang_target_fusion.geometry import (
    CameraIntrinsics,
    CameraMount,
    apparent_box_diagonal_m,
    pixel_to_ground,
)
from zhihang_target_fusion.pose_buffer import TimedPose


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.camera = CameraIntrinsics(400.0, 400.0, 640.0, 360.0, 1280, 720)
        self.mount = CameraMount((0.0, 0.0, 0.0), (0.0, math.pi / 2.0, 0.0))
        self.pose = TimedPose.create(1, (10.0, 20.0, 10.0), (0.0, 0.0, 0.0, 1.0))

    def test_center_pixel_projects_below_vehicle(self):
        result = pixel_to_ground((640.0, 360.0), self.camera, self.pose, self.mount)
        self.assertAlmostEqual(result.position_enu[0], 10.0, places=6)
        self.assertAlmostEqual(result.position_enu[1], 20.0, places=6)
        self.assertAlmostEqual(result.position_enu[2], 0.0, places=6)
        self.assertLess(result.ray_world[2], -0.999)
        self.assertAlmostEqual(result.ray_distance_m, 10.0, places=6)

    def test_apparent_box_size_uses_range_and_perspective(self):
        nearby = apparent_box_diagonal_m(
            (620.0, 340.0, 660.0, 380.0), self.camera, 10.0)
        distant = apparent_box_diagonal_m(
            (620.0, 340.0, 660.0, 380.0), self.camera, 80.0)
        large_background = apparent_box_diagonal_m(
            (900.0, 0.0, 1280.0, 410.0), self.camera, 80.0)
        self.assertAlmostEqual(distant, 8.0 * nearby, places=6)
        self.assertLess(nearby, 2.0)
        self.assertGreater(large_background, 50.0)

    def test_apparent_box_size_rejects_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "positive width"):
            apparent_box_diagonal_m(
                (100.0, 100.0, 100.0, 120.0), self.camera, 10.0)
        with self.assertRaisesRegex(ValueError, "outside"):
            apparent_box_diagonal_m(
                (-1.0, 10.0, 20.0, 30.0), self.camera, 10.0)
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            apparent_box_diagonal_m(
                (10.0, 10.0, 20.0, 30.0), self.camera, 0.0)

    def test_right_image_pixel_maps_to_body_right(self):
        result = pixel_to_ground((1040.0, 360.0), self.camera, self.pose, self.mount)
        self.assertAlmostEqual(result.position_enu[0], 10.0, places=6)
        self.assertAlmostEqual(result.position_enu[1], 10.0, places=6)

    def test_visual_center_height_corrects_xy_but_reports_ground_z(self):
        pixel = (1040.0, 360.0)
        ground = pixel_to_ground(pixel, self.camera, self.pose, self.mount)
        raised = pixel_to_ground(
            pixel,
            self.camera,
            self.pose,
            self.mount,
            target_center_height_m=1.5,
        )
        self.assertEqual(raised.position_enu[2], 0.0)
        self.assertLess(
            abs(raised.position_enu[1] - self.pose.position[1]),
            abs(ground.position_enu[1] - self.pose.position[1]),
        )

    def test_visual_center_height_must_be_non_negative(self):
        with self.assertRaisesRegex(ValueError, "parameters are invalid"):
            pixel_to_ground(
                (640.0, 360.0), self.camera, self.pose, self.mount,
                target_center_height_m=-0.1,
            )

    def test_rejects_ground_intersection_beyond_configured_range(self):
        with self.assertRaisesRegex(ValueError, "exceeds maximum camera range"):
            pixel_to_ground(
                (1040.0, 360.0), self.camera, self.pose, self.mount,
                maximum_ground_range_m=5.0,
            )
        accepted = pixel_to_ground(
            (1040.0, 360.0), self.camera, self.pose, self.mount,
            maximum_ground_range_m=11.0,
        )
        self.assertAlmostEqual(accepted.position_enu[1], 10.0, places=6)

    def test_maximum_ground_range_is_validated(self):
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            pixel_to_ground(
                (640.0, 360.0), self.camera, self.pose, self.mount,
                maximum_ground_range_m=0.0,
            )

    def test_rejects_horizontal_camera(self):
        horizontal = CameraMount((0, 0, 0), (0, 0, 0))
        with self.assertRaisesRegex(ValueError, "does not point"):
            pixel_to_ground((640, 360), self.camera, self.pose, horizontal)


if __name__ == "__main__":
    unittest.main()
