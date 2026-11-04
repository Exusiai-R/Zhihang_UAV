#!/usr/bin/env python3
import unittest

from zhihang_perception_runtime.source_config import (
    validate_debug_recording,
    validate_runtime_sources,
)


def source(index):
    return {
        "uav_id": "uav{}".format(index),
        "image_topic": "/camera/{}/image".format(index),
        "camera_info_topic": "/camera/{}/info".format(index),
        "detections_topic": "/detections/{}".format(index),
        "ready_topic": "/ready/{}".format(index),
        "status_topic": "/status/{}".format(index),
        "expected_camera_frame": "/camera_link",
    }


class RuntimeSourceConfigTest(unittest.TestCase):
    def test_debug_recording_is_default_off_and_token_gated(self):
        self.assertEqual(validate_debug_recording(False, "", 80), (False, 80))
        self.assertEqual(
            validate_debug_recording(True, "RECORD_DEVELOPMENT_ONLY", 90),
            (True, 90),
        )
        with self.assertRaisesRegex(ValueError, "RECORD_DEVELOPMENT_ONLY"):
            validate_debug_recording(True, "", 80)
        with self.assertRaisesRegex(ValueError, "jpeg_quality"):
            validate_debug_recording(False, "", 0)

    def test_accepts_exact_three_and_normalizes_frame(self):
        values = validate_runtime_sources([source(2), source(0), source(1)])
        self.assertEqual({value.uav_id for value in values}, {"uav0", "uav1", "uav2"})
        self.assertTrue(all(value.expected_camera_frame == "camera_link" for value in values))

    def test_rejects_missing_duplicate_or_wrong_source_set(self):
        with self.assertRaisesRegex(ValueError, "exactly three"):
            validate_runtime_sources([source(0), source(1)])
        duplicate = [source(0), source(1), source(2)]
        duplicate[2]["image_topic"] = duplicate[1]["image_topic"]
        with self.assertRaisesRegex(ValueError, "image_topic"):
            validate_runtime_sources(duplicate)
        wrong = [source(0), source(1), source(2)]
        wrong[2]["uav_id"] = "uav3"
        with self.assertRaisesRegex(ValueError, "uav0, uav1, and uav2"):
            validate_runtime_sources(wrong)


if __name__ == "__main__":
    unittest.main()
