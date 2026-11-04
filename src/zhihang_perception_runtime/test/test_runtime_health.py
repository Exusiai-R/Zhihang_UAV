#!/usr/bin/env python3
import unittest

from zhihang_perception_runtime.runtime_health import RuntimeHealth


class RuntimeHealthTest(unittest.TestCase):
    def test_ready_requires_detector_worker_camera_and_image(self):
        health = RuntimeHealth(liveness_timeout_sec=1.0)
        health.set_detector_ready(True)
        health.set_worker_alive(True)
        self.assertFalse(health.snapshot(now=10.0).ready)
        health.record_camera_info(now=10.0)
        health.record_image(now=10.0)
        self.assertFalse(health.snapshot(now=10.5).ready)
        health.record_output(now=10.0)
        self.assertTrue(health.snapshot(now=10.5).ready)

    def test_camera_or_image_dropout_clears_ready_within_timeout(self):
        health = RuntimeHealth(liveness_timeout_sec=1.0)
        health.set_detector_ready(True)
        health.set_worker_alive(True)
        health.record_camera_info(now=20.0)
        health.record_image(now=20.0)
        health.record_output(now=20.0)
        self.assertFalse(health.snapshot(now=21.01).ready)

    def test_fatal_worker_error_is_latched(self):
        health = RuntimeHealth(liveness_timeout_sec=1.0)
        health.set_detector_ready(True)
        health.set_worker_alive(True)
        health.record_camera_info(now=1.0)
        health.record_image(now=1.0)
        health.record_output(now=1.0)
        health.set_error("bad output", fatal=True)
        health.record_output(now=1.1)
        snapshot = health.snapshot(now=1.2)
        self.assertFalse(snapshot.ready)
        self.assertEqual(snapshot.last_error, "bad output")


if __name__ == "__main__":
    unittest.main()
