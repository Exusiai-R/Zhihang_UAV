import unittest

from zhihang_offline_eval.bag_adapter import (
    MAX_TRANSPORT_REORDER_NS,
    _advance_bounded_stamp,
)
from zhihang_offline_eval.guard import EvidenceError


class BagAdapterPolicyTest(unittest.TestCase):
    def test_transport_reorder_bound_is_small_and_positive(self):
        self.assertGreater(MAX_TRANSPORT_REORDER_NS, 0)
        self.assertLessEqual(MAX_TRANSPORT_REORDER_NS, 100_000_000)

    def test_small_transport_reorder_preserves_high_water_mark(self):
        high = 2_000_000_000
        self.assertEqual(
            _advance_bounded_stamp(high, high - MAX_TRANSPORT_REORDER_NS), high)

    def test_large_time_regression_is_rejected(self):
        high = 2_000_000_000
        with self.assertRaises(EvidenceError):
            _advance_bounded_stamp(high, high - MAX_TRANSPORT_REORDER_NS - 1)


if __name__ == "__main__":
    unittest.main()
