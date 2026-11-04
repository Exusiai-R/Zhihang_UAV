#!/usr/bin/env python3
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from zhihang_perception_dataset.storage import DatasetWriter, atomic_write


class StorageTest(unittest.TestCase):
    def test_atomic_write_replaces_complete_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested/value.txt"
            atomic_write(path, b"first")
            atomic_write(path, b"second")
            self.assertEqual(path.read_bytes(), b"second")
            self.assertFalse(list(path.parent.glob("*.tmp")))

    def test_writer_serializes_model_and_coarse_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writer = DatasetWriter(root, minimum_free_gib=0)
            image = np.zeros((32, 64, 3), dtype=np.uint8)
            objects = [
                {"model_name": "prius_hybrid", "yolo_box": [0.5, 0.5, 0.25, 0.25]},
                {"model_name": "suv_camo", "yolo_box": [0.7, 0.6, 0.2, 0.2]},
                {"model_name": "person_red", "yolo_box": [0.2, 0.3, 0.1, 0.2]},
            ]
            self.assertTrue(writer.write("sample_1", image, {"scenario_id": "s1", "objects": objects}))
            self.assertFalse(writer.write("sample_1", image, {"scenario_id": "s1", "objects": objects}))
            model_ids = [
                line.split()[0]
                for line in (root / "raw/labels_model8/sample_1.txt").read_text().splitlines()
            ]
            self.assertEqual(model_ids, ["0", "6", "7"])
            coarse_ids = [
                line.split()[0]
                for line in (root / "raw/labels_coarse2/sample_1.txt").read_text().splitlines()
            ]
            self.assertEqual(coarse_ids, ["0", "1", "1"])
            record = json.loads((root / "metadata/frames.jsonl").read_text())
            self.assertEqual(record["sample_id"], "sample_1")


if __name__ == "__main__":
    unittest.main()
