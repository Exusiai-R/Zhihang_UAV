#!/usr/bin/env python3

import unittest

from zhihang_target_fusion.liveness import successful_batch_is_live


class SuccessfulBatchLivenessTest(unittest.TestCase):
    def test_recent_success_stays_live_across_rejected_frames(self):
        # Rejected-frame state is deliberately not an input: a valid batch
        # within the timeout keeps the usable fusion stream alive.
        self.assertTrue(
            successful_batch_is_live(
                processed_batches=4,
                last_processed_wall=10.0,
                now=11.99,
                timeout_sec=2.0,
            )
        )

    def test_sustained_rejection_expires_last_success(self):
        self.assertFalse(
            successful_batch_is_live(
                processed_batches=4,
                last_processed_wall=10.0,
                now=12.001,
                timeout_sec=2.0,
            )
        )

    def test_missing_or_malformed_evidence_fails_closed(self):
        cases = (
            dict(processed_batches=0, last_processed_wall=10.0, now=10.0, timeout_sec=2.0),
            dict(processed_batches=1, last_processed_wall=None, now=10.0, timeout_sec=2.0),
            dict(processed_batches=True, last_processed_wall=10.0, now=10.0, timeout_sec=2.0),
            dict(processed_batches=1, last_processed_wall=11.0, now=10.0, timeout_sec=2.0),
            dict(processed_batches=1, last_processed_wall=10.0, now=10.0, timeout_sec=0.0),
            dict(processed_batches=1, last_processed_wall=10.0, now=float("nan"), timeout_sec=2.0),
        )
        for values in cases:
            with self.subTest(values=values):
                self.assertFalse(successful_batch_is_live(**values))


if __name__ == "__main__":
    unittest.main()
