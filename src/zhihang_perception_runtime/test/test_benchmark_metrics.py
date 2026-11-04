#!/usr/bin/env python3
import unittest

from zhihang_perception_runtime.benchmark_metrics import evaluate, percentile, summarize


def sample(index, **overrides):
    value = {
        "ready": True,
        "input_fps": 4.0,
        "output_fps": 3.5,
        "inference_ms": 120.0,
        "frame_age_ms": 100.0,
        "queue_depth": index % 2,
        "rss_mib": 380.0 + index,
        "dropped_stale_frames": index,
        "overwritten_frames": 2 * index,
        "conversion_errors": 0,
        "timestamp_regressions": 0,
        "worker_alive": True,
        "last_error": "",
        "model_sha256": "approved",
    }
    value.update(overrides)
    return value


class BenchmarkMetricsTest(unittest.TestCase):
    def test_percentile_interpolates(self):
        self.assertEqual(percentile([0.0, 10.0], 0.5), 5.0)

    def test_passing_summary(self):
        summary = summarize([sample(i) for i in range(10)], 10.0)
        passed, failures = evaluate(summary)
        self.assertTrue(passed)
        self.assertEqual(failures, ())
        self.assertEqual(summary["queue_depth_max"], 1)
        self.assertEqual(summary["rss_growth_mib"], 9.0)

    def test_failures_are_reported(self):
        values = [sample(i, output_fps=2.0, ready=False) for i in range(3)]
        passed, failures = evaluate(summarize(values, 3.0))
        self.assertFalse(passed)
        self.assertIn("output_fps_p10 below threshold", failures)
        self.assertIn("ready fraction below threshold", failures)


if __name__ == "__main__":
    unittest.main()
