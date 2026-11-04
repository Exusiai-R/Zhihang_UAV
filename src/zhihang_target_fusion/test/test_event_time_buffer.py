#!/usr/bin/env python3
import unittest

from zhihang_target_fusion.event_time_buffer import EventTimeBuffer


class FakeClock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += float(seconds)


class EventTimeBufferTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.buffer = EventTimeBuffer(
            ("uav0", "uav1", "uav2"), max_wait_sec=1.5, clock=self.clock)

    def test_watermark_orders_cross_source_arrivals_and_groups_equal_stamps(self):
        self.buffer.push("uav0", 30, "a")
        self.buffer.push("uav1", 10, "b")
        self.assertEqual(self.buffer.pop_ready_group(), ())
        self.buffer.push("uav2", 20, "c")
        self.assertEqual([item.value for item in self.buffer.pop_ready_group()], ["b"])
        self.buffer.push("uav1", 20, "d")
        group = self.buffer.pop_ready_group()
        self.assertEqual({item.value for item in group}, {"c", "d"})

    def test_wait_bound_flushes_when_a_source_is_silent(self):
        self.buffer.push("uav0", 10, "waiting")
        self.clock.advance(1.49)
        self.assertEqual(self.buffer.pop_ready_group(), ())
        self.clock.advance(0.01)
        self.assertEqual(self.buffer.pop_ready_group()[0].value, "waiting")

    def test_per_source_regression_is_rejected_and_late_cross_source_is_dropped(self):
        self.buffer.push("uav0", 20, "first")
        self.clock.advance(1.5)
        self.assertEqual(self.buffer.pop_ready_group()[0].value, "first")
        with self.assertRaisesRegex(ValueError, "uav0 timestamps"):
            self.buffer.push("uav0", 20, "duplicate")
        self.buffer.push("uav1", 10, "too-late")
        self.buffer.push("uav1", 30, "new")
        self.clock.advance(1.5)
        self.assertEqual(self.buffer.pop_ready_group()[0].value, "new")
        self.assertEqual(self.buffer.stats.dropped_late, 1)


if __name__ == "__main__":
    unittest.main()
