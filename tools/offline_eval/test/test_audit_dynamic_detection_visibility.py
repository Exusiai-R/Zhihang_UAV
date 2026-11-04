import importlib.util
from pathlib import Path
import unittest


MODULE_PATH = Path(__file__).resolve().parents[1] / "audit_dynamic_detection_visibility.py"
SPEC = importlib.util.spec_from_file_location("audit_dynamic_detection_visibility", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class DynamicDetectionVisibilityAuditTest(unittest.TestCase):
    def test_nearest_index_is_bounded_and_tie_breaks_earlier(self):
        index = MODULE.NearestIndex(((100, "a"), (200, "b"), (300, "c")))
        self.assertEqual(index.nearest(150, 50), ("a", 50))
        self.assertEqual(index.nearest(260, 50), ("c", 40))
        self.assertEqual(index.nearest(351, 50), (None, 51))

    def test_iou(self):
        self.assertEqual(MODULE.box_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(MODULE.box_iou((0, 0, 2, 2), (3, 3, 4, 4)), 0.0)
        self.assertAlmostEqual(
            MODULE.box_iou((0, 0, 2, 2), (1, 1, 3, 3)), 1.0 / 7.0
        )

    def test_empty_summary(self):
        result = MODULE._summarize(MODULE._new_counter())
        self.assertEqual(result["projected_frames"], 0)
        self.assertEqual(result["recall_iou_0_30"], 0.0)
        self.assertIsNone(result["short_side_px"]["median"])


if __name__ == "__main__":
    unittest.main()
