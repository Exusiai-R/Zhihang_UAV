import importlib.util
from pathlib import Path
import unittest


MODULE_PATH = Path(__file__).resolve().parents[1] / "audit_dynamic_localization.py"
SPEC = importlib.util.spec_from_file_location("audit_dynamic_localization", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class DynamicLocalizationAuditTest(unittest.TestCase):
    def test_nearest_stamp_is_deterministic_and_bounded(self):
        stamps = (100, 200, 300)
        self.assertEqual(MODULE.nearest_stamp(stamps, 150, 50), 100)
        self.assertEqual(MODULE.nearest_stamp(stamps, 260, 50), 300)
        self.assertIsNone(MODULE.nearest_stamp(stamps, 351, 50))

    def test_summary_reports_gate_rate_and_signed_bias(self):
        rows = (
            {"error_m": 5.0, "dx_m": 3.0, "dy_m": 4.0, "track_id": 7},
            {"error_m": 10.0, "dx_m": 6.0, "dy_m": 8.0, "track_id": 7},
        )
        result = MODULE.summarize(rows, 8.0)
        self.assertEqual(result["sample_count"], 2)
        self.assertEqual(result["within_gate_count"], 1)
        self.assertEqual(result["within_gate_rate"], 0.5)
        self.assertEqual(result["track_ids"], [7])
        self.assertEqual(result["signed_dx_median_m"], 3.0)
        self.assertEqual(result["signed_dy_median_m"], 4.0)

    def test_empty_summary_is_explicit(self):
        result = MODULE.summarize((), 8.0)
        self.assertEqual(result["sample_count"], 0)
        self.assertEqual(result["within_gate_rate"], 0.0)
        self.assertIsNone(result["error_median_m"])


if __name__ == "__main__":
    unittest.main()
