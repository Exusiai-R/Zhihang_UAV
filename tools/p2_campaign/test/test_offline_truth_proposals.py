import sys
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


P2_TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P2_TOOLS))

from build_offline_truth_proposals import camera_world_pose, nearest, validate_review_row


def vector(x, y, z, w=None):
    values = {"x": x, "y": y, "z": z}
    if w is not None:
        values["w"] = w
    return SimpleNamespace(**values)


class OfflineTruthProposalTest(unittest.TestCase):
    def test_nearest_enforces_the_time_limit(self):
        rows = [(100, "a"), (200, "b"), (400, "c")]
        self.assertEqual(nearest(rows, 180, 30), ("b", 20))
        self.assertEqual(nearest(rows, 300, 99), (None, 100))
        self.assertEqual(nearest([], 1, 1), (None, None))

    def test_camera_pose_applies_world_transform_and_fixed_mount(self):
        pose = SimpleNamespace(pose=SimpleNamespace(
            position=vector(1.0, 2.0, 3.0),
            orientation=vector(0.0, 0.0, 0.0, 1.0)))
        transform = SimpleNamespace(transform=SimpleNamespace(
            translation=vector(10.0, 20.0, 30.0),
            rotation=vector(0.0, 0.0, 0.0, 1.0)))
        position, quaternion = camera_world_pose(pose, transform)
        np.testing.assert_allclose(position, [11.0, 22.0, 32.97], atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.norm(quaternion)), 1.0)

    def test_review_image_must_be_hashed_and_confined(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            image = root / "images/uav0/uav0_1.jpg"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"jpeg")
            row = {"uav_id": "uav0", "image": "images/uav0/uav0_1.jpg",
                   "image_sha256": hashlib.sha256(b"jpeg").hexdigest()}
            self.assertEqual(validate_review_row(row, root), image)
            row["image_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "SHA256"):
                validate_review_row(row, root)
            row.update(image_sha256=hashlib.sha256(b"jpeg").hexdigest(),
                       image="../escape.jpg")
            with self.assertRaisesRegex(ValueError, "unsafe"):
                validate_review_row(row, root)


if __name__ == "__main__":
    unittest.main()
