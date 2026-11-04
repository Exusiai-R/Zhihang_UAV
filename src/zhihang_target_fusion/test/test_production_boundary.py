#!/usr/bin/env python3

from pathlib import Path
import unittest


class ProductionBoundaryTest(unittest.TestCase):
    def test_no_truth_or_official_scoring_dependency(self):
        root = Path(__file__).resolve().parents[1]
        forbidden = (
            "/gazebo/model_states",
            "/zhihang2026/static_targets/pose",
            "/zhihang2026/dynamic_targets/pose",
            "GENERATE_DATASET_ONLY",
            "custom_msgs",
            "gazebo_msgs",
            "zhihang_perception_dataset",
        )
        violations = []
        paths = [root / "CMakeLists.txt", root / "package.xml", root / "setup.py"]
        for directory in (root / "src", root / "scripts", root / "launch", root / "config"):
            paths.extend(path for path in directory.rglob("*") if path.is_file())
        for path in paths:
            if path.suffix == ".pyc":
                continue
            text = path.read_text(encoding="utf-8")
            for token in forbidden:
                if token in text:
                    violations.append(f"{path.relative_to(root)}: {token}")
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
