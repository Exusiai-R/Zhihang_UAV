#!/usr/bin/env python3
import threading
import time
import unittest

from zhihang_perception_runtime.fair_scheduler import (
    FairLatestFrameScheduler,
    FairSchedulerClosed,
)


class FakeClock:
    def __init__(self, initial=0.0):
        self.value = float(initial)

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += float(seconds)


class FairLatestFrameSchedulerTest(unittest.TestCase):
    def test_requires_exactly_three_unique_sources(self):
        with self.assertRaises(ValueError):
            FairLatestFrameScheduler(("uav0", "uav1"))
        with self.assertRaises(ValueError):
            FairLatestFrameScheduler(("uav0", "uav0", "uav2"))

    def test_overwrite_keeps_latest_and_counts_per_source(self):
        clock = FakeClock()
        scheduler = FairLatestFrameScheduler(clock=clock)
        scheduler.put("uav1", "old", 1.0)
        sequence = scheduler.put("uav1", "new", 2.0)

        record = scheduler.take(timeout=0.0)

        self.assertEqual(record.source_id, "uav1")
        self.assertEqual(record.value, "new")
        self.assertEqual(record.sequence, sequence)
        stats = scheduler.stats
        source = {item.source_id: item for item in stats.sources}["uav1"]
        self.assertEqual(stats.received, 2)
        self.assertEqual(stats.overwritten, 1)
        self.assertEqual(source.received, 2)
        self.assertEqual(source.overwritten, 1)
        self.assertEqual(source.consumed, 1)

    def test_equal_weights_are_strict_round_robin_under_continuous_load(self):
        clock = FakeClock()
        scheduler = FairLatestFrameScheduler(clock=clock)
        for source_id in scheduler.source_ids:
            scheduler.put(source_id, source_id + "-0", 0.0)

        selected = []
        for index in range(6):
            record = scheduler.take(timeout=0.0)
            selected.append(record.source_id)
            clock.advance(0.01)
            scheduler.put(record.source_id, record.source_id + "-next", clock.value)

        self.assertEqual(selected, ["uav0", "uav1", "uav2", "uav0", "uav1", "uav2"])

    def test_temporary_weight_prioritizes_but_starvation_overrides_it(self):
        clock = FakeClock()
        scheduler = FairLatestFrameScheduler(
            clock=clock, max_starvation_seconds=1.0, max_weight=4.0)
        scheduler.set_temporary_weight("uav0", weight=4.0, duration_seconds=10.0)
        scheduler.put("uav0", "priority", 0.0)
        scheduler.put("uav1", "waiting", 0.0)
        self.assertEqual(scheduler.take(timeout=0.0).source_id, "uav0")

        clock.advance(0.1)
        scheduler.put("uav0", "priority-again", 0.1)
        clock.advance(1.0)
        # uav1 has continuously waited past the hard limit.  Its selection is
        # mandatory even while uav0's temporary weight remains active.
        self.assertEqual(scheduler.take(timeout=0.0).source_id, "uav1")

    def test_temporary_weight_expires_and_is_bounded(self):
        clock = FakeClock()
        scheduler = FairLatestFrameScheduler(clock=clock, max_weight=3.0)
        with self.assertRaises(ValueError):
            scheduler.set_temporary_weight("uav2", 4.0, 1.0)
        scheduler.set_temporary_weight("uav2", 3.0, 0.5)
        clock.advance(0.6)
        for source_id in scheduler.source_ids:
            scheduler.put(source_id, source_id, clock.value)
        self.assertEqual(scheduler.take(timeout=0.0).source_id, "uav0")
        source = {item.source_id: item for item in scheduler.stats.sources}["uav2"]
        self.assertEqual(source.effective_weight, 1.0)

    def test_concurrent_producers_preserve_one_latest_slot_each(self):
        scheduler = FairLatestFrameScheduler()

        def produce(source_id):
            for value in range(100):
                scheduler.put(source_id, value, float(value))

        threads = [
            threading.Thread(target=produce, args=(source_id,))
            for source_id in scheduler.source_ids
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2.0)
            self.assertFalse(thread.is_alive())

        stats = scheduler.stats
        self.assertEqual(stats.received, 300)
        self.assertEqual(stats.overwritten, 297)
        self.assertEqual(stats.queue_depth, 3)
        records = [scheduler.take(timeout=0.0) for _ in range(3)]
        self.assertEqual({record.source_id for record in records}, set(scheduler.source_ids))
        self.assertTrue(all(record.value == 99 for record in records))

    def test_close_wakes_waiter_and_rejects_late_put(self):
        scheduler = FairLatestFrameScheduler()
        started = threading.Event()
        finished = threading.Event()
        errors = []

        def consume():
            started.set()
            try:
                scheduler.take()
            except Exception as exc:  # captured for assertion in the main thread
                errors.append(exc)
            finally:
                finished.set()

        thread = threading.Thread(target=consume)
        thread.start()
        self.assertTrue(started.wait(1.0))
        time.sleep(0.02)
        scheduler.close(drop_pending=True)
        self.assertTrue(finished.wait(1.0))
        thread.join(timeout=1.0)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], FairSchedulerClosed)
        with self.assertRaises(FairSchedulerClosed):
            scheduler.put("uav0", "late", 1.0)

    def test_close_can_drain_pending_or_drop_it(self):
        draining = FairLatestFrameScheduler()
        draining.put("uav0", "kept", 1.0)
        draining.close()
        self.assertEqual(draining.take(timeout=0.0).value, "kept")
        with self.assertRaises(FairSchedulerClosed):
            draining.take(timeout=0.0)

        dropping = FairLatestFrameScheduler()
        dropping.put("uav0", "a", 1.0)
        dropping.put("uav1", "b", 1.0)
        dropping.close(drop_pending=True)
        self.assertEqual(dropping.stats.dropped_on_close, 2)
        self.assertEqual(dropping.stats.queue_depth, 0)
        with self.assertRaises(FairSchedulerClosed):
            dropping.take(timeout=0.0)


if __name__ == "__main__":
    unittest.main()
