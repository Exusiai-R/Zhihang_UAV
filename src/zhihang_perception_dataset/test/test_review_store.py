import json
import tempfile
import unittest
from pathlib import Path

from zhihang_perception_dataset.review_store import (
    ReviewError,
    ReviewStore,
    validate_boxes,
    xyxy_to_yolo,
)


CLASSES = ("a", "b")


class ReviewStoreTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        queue = self.root / "review" / "legacy"
        (queue / "images").mkdir(parents=True)
        (queue / "images" / "one.jpg").write_bytes(b"image")
        item = {
            "item_id": "legacy:one",
            "source": "legacy",
            "image_path": "review/legacy/images/one.jpg",
            "image_sha256": "abc",
            "image_width": 100,
            "image_height": 50,
            "reasons": ["test"],
            "initial_boxes": [{"class_id": 0, "xyxy": [1, 2, 30, 40]}],
        }
        (queue / "review_items.jsonl").write_text(json.dumps(item) + "\n")
        self.store = ReviewStore(self.root, CLASSES)

    def tearDown(self):
        self.temporary.cleanup()

    def test_save_reload_undo_and_export(self):
        decision = self.store.save({
            "item_id": "legacy:one",
            "status": "corrected",
            "boxes": [{"class_id": 1, "xyxy": [2, 3, 40, 45]}],
            "reviewer": "tester",
        })
        self.assertEqual(decision["status"], "corrected")
        reloaded = ReviewStore(self.root, CLASSES)
        self.assertEqual(reloaded.materialize("legacy:one")["current_boxes"], decision["boxes"])
        report = reloaded.export()
        self.assertEqual(report["exported_images"], 1)
        label = next((self.root / "review/exports/current/labels").glob("*.txt"))
        self.assertTrue(label.read_text().startswith("1 "))
        self.assertIsNone(reloaded.undo("legacy:one"))
        self.assertEqual(reloaded.materialize("legacy:one")["status"], "pending")

    def test_negative_must_have_no_boxes(self):
        with self.assertRaises(ReviewError):
            self.store.save({
                "item_id": "legacy:one",
                "status": "negative_confirmed",
                "boxes": [{"class_id": 0, "xyxy": [1, 2, 3, 4]}],
            })

    def test_original_queue_is_never_modified(self):
        queue = self.root / "review/legacy/review_items.jsonl"
        before = queue.read_bytes()
        self.store.save({
            "item_id": "legacy:one",
            "status": "approved",
            "boxes": [{"class_id": 0, "xyxy": [1, 2, 30, 40]}],
        })
        self.assertEqual(queue.read_bytes(), before)

    def test_bounds_and_yolo_conversion(self):
        box = validate_boxes(
            [{"class_id": 1, "xyxy": [0, 0, 100, 50]}], 100, 50, 2)[0]
        self.assertEqual(xyxy_to_yolo(box, 100, 50), "1 0.50000000 0.50000000 1.00000000 1.00000000")
        with self.assertRaises(ReviewError):
            validate_boxes([{"class_id": 2, "xyxy": [0, 0, 1, 1]}], 100, 50, 2)
        with self.assertRaises(ReviewError):
            validate_boxes([{"class_id": 0, "xyxy": [-1, 0, 1, 1]}], 100, 50, 2)


if __name__ == "__main__":
    unittest.main()
