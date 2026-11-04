import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest


MODULE_PATH = Path(__file__).resolve().parents[1] / "audit_dynamic_candidates.py"
SPEC = importlib.util.spec_from_file_location("audit_dynamic_candidates", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class DynamicCandidateAuditTest(unittest.TestCase):
    def test_snapshot_summary(self):
        snapshot = SimpleNamespace(
            track_id=3,
            class_id=6,
            class_name="suv_camo",
            hits=4,
            misses=0,
            confirmed=True,
            first_stamp_ns=1_000_000_000,
            last_observation_stamp_ns=6_000_000_000,
            first_position_xy=(0.0, 0.0),
            last_observed_position_xy=(3.0, 4.0),
            velocity_xy=(0.6, 0.8),
        )
        row = MODULE.snapshot_row(snapshot)
        self.assertEqual(row["duration_sec"], 5.0)
        self.assertEqual(row["displacement_m"], 5.0)
        self.assertEqual(row["endpoint_average_speed_mps"], 1.0)
        self.assertEqual(row["ekf_velocity_mps"], 1.0)


if __name__ == "__main__":
    unittest.main()
