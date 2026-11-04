#!/usr/bin/env python3

import threading
import time
import unittest

from zhihang_runtime_common.wall_periodic import WallPeriodicTask


class WallPeriodicTaskTest(unittest.TestCase):
    def test_runs_on_wall_time_and_closes_idempotently(self):
        calls = []
        task = WallPeriodicTask(
            0.02,
            lambda: calls.append(time.monotonic()),
            name="wall-periodic-basic",
        )
        self.assertTrue(task.start())
        self.assertFalse(task.start())
        deadline = time.monotonic() + 0.5
        while len(calls) < 3 and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertGreaterEqual(len(calls), 3)
        self.assertTrue(task.close(0.5))
        count = len(calls)
        time.sleep(0.04)
        self.assertEqual(len(calls), count)
        self.assertTrue(task.close(0.0))

    def test_slow_callback_skips_periods_without_a_catchup_burst(self):
        calls = []

        def slow_callback():
            calls.append(time.monotonic())
            time.sleep(0.07)

        task = WallPeriodicTask(0.02, slow_callback, name="wall-periodic-slow")
        task.start()
        time.sleep(0.24)
        self.assertTrue(task.close(0.5))
        self.assertGreaterEqual(len(calls), 2)
        self.assertLessEqual(len(calls), 4)
        intervals = [later - earlier for earlier, later in zip(calls, calls[1:])]
        self.assertTrue(all(value >= 0.06 for value in intervals), intervals)

    def test_exception_stops_and_reports_once(self):
        errors = []
        called = threading.Event()

        def fail():
            called.set()
            raise RuntimeError("expected")

        task = WallPeriodicTask(
            0.01,
            fail,
            name="wall-periodic-error",
            on_error=errors.append,
        )
        task.start()
        self.assertTrue(called.wait(0.5))
        self.assertTrue(task.close(0.5))
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(task.error, RuntimeError)

    def test_invalid_contract_and_close_before_start(self):
        for value in (0.0, -1.0, float("nan"), True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    WallPeriodicTask(value, lambda: None, name="bad")
        task = WallPeriodicTask(1.0, lambda: None, name="never-started")
        self.assertTrue(task.close(0.0))
        self.assertFalse(task.start())


if __name__ == "__main__":
    unittest.main()
