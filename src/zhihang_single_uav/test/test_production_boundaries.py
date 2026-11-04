#!/usr/bin/env python3

from pathlib import Path
import unittest


class ProductionBoundaryTest(unittest.TestCase):
    def test_no_truth_scoring_or_custom_message_dependency(self) -> None:
        package_root = Path(__file__).resolve().parents[1]
        roots = [
            package_root / "scripts",
            package_root / "src",
            package_root / "launch",
            package_root / "config",
        ]
        forbidden = (
            "/gazebo/model_states",
            "/zhihang2026/static_targets/pose",
            "/zhihang2026/dynamic_targets/pose",
            "custom_msgs",
        )
        violations = []
        for root in roots:
            for path in root.rglob("*"):
                if not path.is_file() or path.suffix == ".pyc":
                    continue
                text = path.read_text(encoding="utf-8")
                for token in forbidden:
                    if token in text:
                        violations.append(f"{path.relative_to(package_root)}: {token}")
        self.assertEqual(violations, [], "production boundary violations: " + "; ".join(violations))


if __name__ == "__main__":
    unittest.main()
