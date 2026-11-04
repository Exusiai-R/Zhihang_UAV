#!/usr/bin/env python3
import unittest

from zhihang_perception_runtime.latest_frame import LatestFrameBuffer, LatestFrameClosed


class LatestFrameBufferTest(unittest.TestCase):
    def test_overwrite_retains_only_newest_frame(self):
        buffer = LatestFrameBuffer()
        buffer.put("old", 1.0)
        sequence = buffer.put("new", 2.0)
        record = buffer.take(timeout=0.0)
        self.assertEqual(record.value, "new")
        self.assertEqual(record.sequence, sequence)
        self.assertEqual(buffer.stats.received, 2)
        self.assertEqual(buffer.stats.overwritten, 1)
        self.assertEqual(buffer.stats.consumed, 1)
        self.assertEqual(buffer.stats.queue_depth, 0)

    def test_stale_frame_is_counted_and_dropped(self):
        buffer = LatestFrameBuffer()
        buffer.put("stale", 10.0)
        self.assertIsNone(buffer.take(timeout=0.0, max_age_seconds=0.5, now_seconds=11.0))
        self.assertEqual(buffer.stats.dropped_stale, 1)
        self.assertEqual(buffer.stats.consumed, 0)

    def test_freshness_requires_explicit_clock_value(self):
        buffer = LatestFrameBuffer()
        with self.assertRaises(ValueError):
            buffer.take(timeout=0.0, max_age_seconds=1.0)

    def test_close_wakes_empty_consumer_semantics(self):
        buffer = LatestFrameBuffer()
        buffer.close()
        with self.assertRaises(LatestFrameClosed):
            buffer.take(timeout=0.0)
        with self.assertRaises(LatestFrameClosed):
            buffer.put("late", 1.0)


if __name__ == "__main__":
    unittest.main()
