#!/usr/bin/env python3
import unittest
from pathlib import Path


class ProductionBoundaryTest(unittest.TestCase):
    def test_offline_package_never_references_scoring_topics(self):
        root = Path(__file__).resolve().parents[1]
        forbidden = ("/zhihang2026/static_targets/pose", "/zhihang2026/dynamic_targets/pose")
        for path in list((root / "src").rglob("*.py")) + list((root / "scripts").glob("*.py")):
            text = path.read_text()
            for topic in forbidden:
                self.assertNotIn(topic, text, str(path))

    def test_single_uav_package_does_not_import_dataset_truth_tools(self):
        sibling = Path(__file__).resolve().parents[2] / "zhihang_single_uav"
        for path in sibling.rglob("*.py"):
            self.assertNotIn("zhihang_perception_dataset", path.read_text(), str(path))


if __name__ == "__main__":
    unittest.main()
