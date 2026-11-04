#!/usr/bin/env python3
import math
import tempfile
import unittest

import numpy as np
from pathlib import Path

from zhihang_perception_dataset.collector import FlightCollector, quaternion_from_euler
from zhihang_perception_dataset.geometry import (
    Box2D,
    CameraModel,
    project_aabb,
    quaternion_matrix,
    visible_mask_from_pair,
)
from zhihang_perception_dataset.bounds import mesh_bounds


def test_collada_unit_metadata_is_applied():
    try:
        import trimesh  # noqa: F401
    except ImportError:
        return  # Optional collector dependency lives in dataset_py38.
    with tempfile.TemporaryDirectory() as directory:
        dae = Path(directory) / "unit.dae"
        dae.write_text("""<?xml version='1.0'?>
<COLLADA xmlns='http://www.collada.org/2005/11/COLLADASchema' version='1.4.1'>
<asset><unit meter='0.01' name='centimeter'/><up_axis>Z_UP</up_axis></asset>
<library_geometries><geometry id='g'><mesh>
<source id='p'><float_array id='pa' count='9'>0 0 0 100 0 0 0 100 100</float_array>
<technique_common><accessor source='#pa' count='3' stride='3'><param name='X' type='float'/><param name='Y' type='float'/><param name='Z' type='float'/></accessor></technique_common></source>
<vertices id='v'><input semantic='POSITION' source='#p'/></vertices>
<triangles count='1'><input semantic='VERTEX' source='#v' offset='0'/><p>0 1 2</p></triangles>
</mesh></geometry></library_geometries>
<library_visual_scenes><visual_scene id='s'><node><instance_geometry url='#g'/></node></visual_scene></library_visual_scenes>
<scene><instance_visual_scene url='#s'/></scene></COLLADA>""")
        lo, hi = mesh_bounds(dae, (1, 1, 1))
        assert np.allclose(lo, (0, 0, 0))
        assert np.allclose(hi, (1, 1, 1))


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.camera = CameraModel(1280, 720, 369.502083, 369.502083, 640, 360)

    def test_down_camera_projects_world_origin_to_image_center(self):
        q = quaternion_from_euler(0.0, math.pi / 2.0, 0.0)
        box = project_aabb(self.camera, (0, 0, 10), q, (0, 0, 0), (0, 0, 0, 1),
                           (-0.5, -0.5, 0.0), (0.5, 0.5, 1.0), padding_fraction=0.0)
        self.assertIsNotNone(box)
        self.assertAlmostEqual((box.xmin + box.xmax) / 2.0, 640.0, delta=2.5)
        self.assertAlmostEqual((box.ymin + box.ymax) / 2.0, 360.0, delta=2.5)

    def test_behind_camera_is_rejected(self):
        box = project_aabb(self.camera, (0, 0, 0), (0, 0, 0, 1), (-10, 0, 0),
                           (0, 0, 0, 1), (-1, -1, -1), (1, 1, 1))
        self.assertIsNone(box)

    def test_pair_difference_returns_visible_box(self):
        background = np.zeros((100, 120, 3), dtype=np.uint8)
        foreground = background.copy()
        foreground[30:60, 40:80] = (0, 200, 100)
        mask, visible, ratio = visible_mask_from_pair(foreground, background, Box2D(35, 25, 85, 65))
        self.assertIsNotNone(visible)
        self.assertEqual(int(mask.sum() / 255), 1200)
        self.assertGreater(ratio, 0.5)

    def test_quaternion_matrix_is_orthonormal(self):
        matrix = quaternion_matrix(quaternion_from_euler(0.2, -0.4, 1.1))
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-9)

    def test_flight_perceptual_hash_is_stable_and_detects_change(self):
        image = np.zeros((72, 128, 3), dtype=np.uint8)
        image[:, 64:] = 255
        same = image.copy()
        changed = np.zeros_like(image)
        changed[36:] = 255
        first = FlightCollector.perceptual_hash(image)
        self.assertEqual(first, FlightCollector.perceptual_hash(same))
        self.assertEqual(FlightCollector.hash_distance(first, first), 0)
        self.assertGreater(FlightCollector.hash_distance(
            first, FlightCollector.perceptual_hash(changed)), 1)


if __name__ == "__main__":
    unittest.main()
