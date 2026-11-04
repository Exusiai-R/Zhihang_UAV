"""Unit smoke tests for the route-vs-dynamic-target simulator."""

import importlib.util
import json
import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "simulate_dynamic_visibility.py"
SPEC = importlib.util.spec_from_file_location(
    "simulate_dynamic_visibility", MODULE_PATH
)
SIM = importlib.util.module_from_spec(SPEC)
sys.modules["simulate_dynamic_visibility"] = SIM
SPEC.loader.exec_module(SIM)


class SimulateVisibilityTest(unittest.TestCase):
    def test_v5_adds_three_interleaved_vertical_passes_per_uav(self) -> None:
        routes = SIM.build_v5_route(16.0)
        expected_x = {
            0: (200.0, 800.0, 1400.0),
            1: (400.0, 1000.0, 1600.0),
            2: (600.0, 1200.0, 1800.0),
        }
        for uav_index, route in routes.items():
            tail = route.points[-6:]
            self.assertEqual(tuple(point[0] for point in tail[::2]),
                             expected_x[uav_index])
            self.assertEqual(tuple(point[1] for point in tail),
                             (-900.0, 900.0, 900.0, -900.0, -900.0, 900.0))

    def test_nominal_overflight_produces_usable_frames(self) -> None:
        vehicles = SIM.apply_start_offsets(
            SIM.build_v3_route(9.5), {0: 1261.0, 1: 1236.0, 2: 1280.0}
        )
        # A target parked 10 m off UAV1's first lane (y=-262.5) at x=640.
        # The forward-tilted camera sees it while the UAV is 20-45 m behind,
        # which places the box mid-image with a >=12 px short side.
        target = np.asarray((640.0, -252.5, 0.2))
        samples = [
            (sim_time, target)
            for sim_time in np.arange(1220.0, 1500.0, 1.0)
        ]
        camera = SIM.CameraModel(1280, 720, 369.502083, 369.502083, 640.0, 360.0, 0.1)
        raw = __import__("yaml").safe_load(
            SIM.MODEL_BOUNDS.read_text(encoding="utf-8")
        )["models"]
        bounds = {name: (row["min"], row["max"]) for name, row in raw.items()}
        counts = SIM.count_usable_frames(
            vehicles, {"suv_camo": samples}, camera, bounds
        )["suv_camo"]
        self.assertGreater(counts["usable_12px_frames"], 0)
        self.assertGreaterEqual(counts["bursts"], 1)

    def test_far_target_never_projects(self) -> None:
        vehicles = SIM.apply_start_offsets(
            SIM.build_v3_route(9.5), {0: 1261.0, 1: 1236.0, 2: 1280.0}
        )
        # The target sits well outside every lane's across-track window.
        target = np.asarray((1000.0, 950.0, 0.2))
        samples = [
            (sim_time, target)
            for sim_time in np.arange(1220.0, 1500.0, 1.0)
        ]
        camera = SIM.CameraModel(1280, 720, 369.502083, 369.502083, 640.0, 360.0, 0.1)
        raw = __import__("yaml").safe_load(
            SIM.MODEL_BOUNDS.read_text(encoding="utf-8")
        )["models"]
        bounds = {name: (row["min"], row["max"]) for name, row in raw.items()}
        counts = SIM.count_usable_frames(
            vehicles, {"person_red": samples}, camera, bounds
        )["person_red"]
        self.assertEqual(counts["projected_frames"], 0)
        self.assertEqual(counts["usable_12px_frames"], 0)

    def test_synthetic_batch_returns_aggregate_statistics(self) -> None:
        summary = SIM.run_synthetic_batch(
            20260812, 4, 9.5, {0: 1258.0, 1: 1232.0, 2: 1274.0}
        )
        for class_name in ("suv_camo", "person_red"):
            row = summary[class_name]
            self.assertEqual(row["layout_count"], 4)
            self.assertLessEqual(row["p_zero"], 1.0)
            self.assertTrue(0.0 <= row["usable_frames_median"])


if __name__ == "__main__":
    unittest.main()
