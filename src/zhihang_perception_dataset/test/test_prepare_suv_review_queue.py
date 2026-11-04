#!/usr/bin/env python3

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_suv_review_queue.py"
SPEC = importlib.util.spec_from_file_location("prepare_suv_review_queue", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class PrepareSuvReviewQueueTest(unittest.TestCase):
    def test_separates_miss_false_positive_and_background(self):
        with tempfile.TemporaryDirectory() as root_value:
            root = Path(root_value)
            handoff = root / "handoff"
            workspace = root / "workspace"
            metadata = []
            proposals = []
            cases = (
                (1, [], [{"class_id": 6, "xyxy": [10, 20, 14, 24]}]),
                (2, [{"class_id": 6, "xyxy": [50, 50, 100, 100]}], []),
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
                handoff, workspace, "suv_run", background_count=1,
                minimum_px=6.0)
            self.assertEqual(report["review_items"], 3)
            self.assertEqual(report["counts"]["suv_missed_by_model"], 1)
            self.assertEqual(
                report["counts"]["suv_false_positive_candidate"], 1)
            self.assertEqual(report["counts"]["background_sample"], 1)
            self.assertEqual(report["counts"]["tiny_projection"], 1)
            rows = MODULE.read_jsonl(
                workspace / "review/suv_run/review_items.jsonl")
            self.assertTrue(all((workspace / row["image_path"]).is_file()
                                for row in rows))
            missed = next(row for row in rows
                          if "suv_missed_by_model" in row["reasons"])
            self.assertEqual(missed["initial_boxes"][0]["class_id"], 6)

    def test_refuses_to_overwrite_existing_queue(self):
        with tempfile.TemporaryDirectory() as root_value:
            root = Path(root_value)
            destination = root / "workspace/review/existing"
            destination.mkdir(parents=True)
            (destination / "keep").write_text("owned", encoding="utf-8")
            with self.assertRaises(ValueError):
                MODULE.build_queue(root / "handoff", root / "workspace", "existing")

    def test_refuses_image_path_outside_handoff(self):
        with tempfile.TemporaryDirectory() as root_value:
            root = Path(root_value)
            handoff = root / "handoff"
            outside = root / "outside.jpg"
            outside.write_bytes(b"jpeg")
            digest = hashlib.sha256(outside.read_bytes()).hexdigest()
            write_jsonl(handoff / "review_metadata.jsonl", [{
                "uav_id": "uav0", "stamp_ns": 1,
                "image": "../outside.jpg", "image_sha256": digest,
                "image_width": 1280, "image_height": 720,
                "detections": [{"class_id": 6, "xyxy": [1, 1, 2, 2]}],
            }])
            write_jsonl(handoff / "truth_proposals.jsonl", [{
                "uav_id": "uav0", "stamp_ns": 1, "objects": [],
            }])
            with self.assertRaisesRegex(ValueError, "escapes"):
                MODULE.build_queue(
                    handoff, root / "workspace", "unsafe", background_count=0)


if __name__ == "__main__":
    unittest.main()
