import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import sys


P2_TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P2_TOOLS))

from debug_frame_handoff import atomic_write, detection_record, should_export, stamp_ns


class DebugFrameHandoffTest(unittest.TestCase):
    @staticmethod
    def message(detections=()):
        header = SimpleNamespace(stamp=SimpleNamespace(secs=12, nsecs=345))
        return SimpleNamespace(
            header=header, uav_id="uav1", image_width=1280, image_height=720,
            model_name="model.onnx", model_sha256="a" * 64,
            frame_age_ms=20.0, inference_ms=80.0, detections=detections,
        )

    def test_stamp_and_detection_metadata_are_exact(self):
        item = SimpleNamespace(class_id=2, class_name="car_opel", confidence=0.8,
                               x1=1.0, y1=2.0, x2=3.0, y2=4.0)
        message = self.message([item])
        self.assertEqual(stamp_ns(message), 12_000_000_345)
        record = detection_record(message)
        self.assertEqual(record["uav_id"], "uav1")
        self.assertEqual(record["detections"][0]["xyxy"], [1.0, 2.0, 3.0, 4.0])
        self.assertTrue(record["review_required"])
        self.assertFalse(record["training_label"])

    def test_all_detection_frames_and_sampled_empty_frames_are_kept(self):
        detected = {"detections": [{"class_id": 0}]}
        empty = {"detections": []}
        self.assertTrue(should_export(detected, 1, 10))
        self.assertTrue(should_export(empty, 0, 10))
        self.assertFalse(should_export(empty, 1, 10))
        self.assertFalse(should_export(empty, 0, 0))

    def test_atomic_write_replaces_a_complete_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "record.json"
            atomic_write(path, b"first")
            atomic_write(path, b"second")
            self.assertEqual(path.read_bytes(), b"second")
            self.assertFalse(list(path.parent.glob("*.tmp")))


if __name__ == "__main__":
    unittest.main()
