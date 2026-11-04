#!/usr/bin/env python3
import unittest
from pathlib import Path


class ProductionBoundaryTest(unittest.TestCase):
    def test_runtime_core_contains_no_truth_or_scoring_dependencies(self):
        package_root = Path(__file__).resolve().parents[1]
        prohibited_fragments = (
            "/gazebo/" + "model_states",
            "/zhihang2026/" + "static_targets/pose",
            "/zhihang2026/" + "dynamic_targets/pose",
            "GENERATE_" + "DATASET_ONLY",
            "gazebo_" + "msgs",
            "zhihang_perception_" + "dataset",
        )
        candidates = [
            package_root / "CMakeLists.txt",
            package_root / "package.xml",
            package_root / "setup.py",
        ]
        for directory in ("src", "scripts", "launch", "config"):
            candidates.extend(
                path for path in (package_root / directory).rglob("*") if path.is_file())
        for path in candidates:
            if path.suffix == ".pyc":
                continue
            text = path.read_text(encoding="utf-8")
            for fragment in prohibited_fragments:
                self.assertNotIn(fragment, text, "{} contains {}".format(path, fragment))


if __name__ == "__main__":
    unittest.main()
