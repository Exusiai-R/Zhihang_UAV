#!/usr/bin/env python3

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_target_review_queue.py"
SPEC = importlib.util.spec_from_file_location("prepare_target_review_queue", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class PrepareTargetReviewQueueTest(unittest.TestCase):
    def test_builds_person_red_queue(self):
        with tempfile.TemporaryDirectory() as root_value:
            root = Path(root_value)
            handoff = root / "handoff"
            metadata = []
            proposals = []
            cases = (
                (1, [], [{"class_id": 7, "xyxy": [10, 20, 14, 24]}]),
                (2, [{"class_id": 7, "xyxy": [50, 50, 100, 100]}], []),
                (3, [], []),
            )
            for stamp, detections, objects in cases:
                relative = Path("images/uav0/uav0_{}.jpg".format(stamp))
                image = handoff / relative
                image.parent.mkdir(parents=True, exist_ok=True)
                image.write_bytes(("jpeg{}".format(stamp)).encode())
                digest = hashlib.sha256(image.read_bytes()).hexdigest()
                metadata.append({
                    "uav_id": "uav0", "stamp_ns": stamp,
                    "image": relative.as_posix(), "image_sha256": digest,
                    "image_width": 1280, "image_height": 720,
                    "detections": detections,
                })
                proposals.append({
                    "uav_id": "uav0", "stamp_ns": stamp,
                    "objects": objects,
                })
            write_jsonl(handoff / "review_metadata.jsonl", metadata)
            write_jsonl(handoff / "truth_proposals.jsonl", proposals)

            report = MODULE.build_queue(
                handoff, root / "workspace", "red_run", 7,
                background_count=1, minimum_px=6.0)
            self.assertEqual(report["review_items"], 3)
            self.assertEqual(report["class_name"], "person_red")
            self.assertEqual(report["counts"]["target_missed_by_model"], 1)
            self.assertEqual(
                report["counts"]["target_false_positive_candidate"], 1)
            rows = MODULE.read_jsonl(
                root / "workspace/review/red_run/review_items.jsonl")
            self.assertTrue(any("person_red_missed_by_model" in row["reasons"]
                                for row in rows))
            self.assertTrue(all(row["class_id"] == 7 for row in rows))

    def test_rejects_invalid_class_id(self):
        with tempfile.TemporaryDirectory() as root_value:
            with self.assertRaises(ValueError):
                MODULE.build_queue(
                    Path(root_value) / "handoff", Path(root_value) / "workspace",
                    "bad", 8)


if __name__ == "__main__":
    unittest.main()
