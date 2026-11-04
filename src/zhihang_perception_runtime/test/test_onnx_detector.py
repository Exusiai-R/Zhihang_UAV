#!/usr/bin/env python3
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from zhihang_perception_runtime.model_contract import ModelContract, ModelContractError
from zhihang_perception_runtime.onnx_detector import OnnxDetector
from zhihang_perception_runtime.target_semantics import CLASS_NAMES


class _Arg:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape
        self.type = "tensor(float)"


class _Metadata:
    custom_metadata_map = {"names": repr(dict(enumerate(CLASS_NAMES)))}


class _FakeSession:
    def __init__(self, output=None):
        self.input = _Arg("images", (1, 3, 960, 960))
        self.output_arg = _Arg("output0", (1, 300, 6))
        self.output = np.zeros((1, 300, 6), dtype=np.float32) if output is None else output
        self.last_tensor = None

    def get_inputs(self):
        return [self.input]

    def get_outputs(self):
        return [self.output_arg]

    def get_modelmeta(self):
        return _Metadata()

    def run(self, output_names, feeds):
        self.last_tensor = feeds["images"]
        return [self.output]


class OnnxDetectorTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "model.onnx"
        self.path.write_bytes(b"fake-model-for-unit-test")
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.contract = ModelContract(filename="model.onnx", sha256=digest)

    def tearDown(self):
        self.directory.cleanup()

    def test_detection_is_filtered_and_mapped_to_original_image(self):
        output = np.zeros((1, 300, 6), dtype=np.float32)
        # Original box [100, 200, 300, 400] -> x*.75, y*.75 + 210.
        output[0, 0] = (75.0, 360.0, 225.0, 510.0, 0.9, 6.0)
        output[0, 1] = (0.0, 210.0, 75.0, 285.0, 0.1, 0.0)
        session = _FakeSession(output)
        detector = OnnxDetector(self.path, contract=self.contract, session=session)
        result = detector.detect(np.zeros((720, 1280, 3), dtype=np.uint8))

        self.assertEqual(len(result.detections), 1)
        detection = result.detections[0]
        self.assertEqual(detection.class_id, 6)
        self.assertEqual(detection.class_name, "suv_camo")
        np.testing.assert_allclose(
            (detection.x1, detection.y1, detection.x2, detection.y2),
            (100.0, 200.0, 300.0, 400.0), atol=1e-4)
        self.assertEqual(session.last_tensor.shape, (1, 3, 960, 960))
        self.assertEqual(session.last_tensor.dtype, np.float32)

    def test_invalid_high_confidence_class_id_fails_closed(self):
        output = np.zeros((1, 300, 6), dtype=np.float32)
        output[0, 0] = (1, 1, 2, 2, 0.9, 8)
        detector = OnnxDetector(
            self.path, contract=self.contract, session=_FakeSession(output))
        with self.assertRaises(ModelContractError):
            detector.detect(np.zeros((720, 1280, 3), dtype=np.uint8))

    def test_duplicate_export_rows_are_suppressed_before_publication(self):
        output = np.zeros((1, 300, 6), dtype=np.float32)
        # Regression values are the near-identical boxes observed in the
        # 20260722T054346Z three-UAV bag before this second NMS boundary.
        output[0, 0] = (214.87042, 325.01510, 251.91321, 356.54822, 0.64358, 4)
        output[0, 1] = (214.88544, 324.90707, 251.81877, 356.58704, 0.55822, 4)
        detector = OnnxDetector(
            self.path, contract=self.contract, session=_FakeSession(output))
        result = detector.detect(np.zeros((960, 960, 3), dtype=np.uint8))
        self.assertEqual(1, len(result.detections))
        self.assertAlmostEqual(0.64358, result.detections[0].confidence, places=5)

    def test_cross_class_only_suppresses_near_identical_boxes(self):
        output = np.zeros((1, 300, 6), dtype=np.float32)
        output[0, 0] = (100, 100, 200, 200, 0.9, 0)
        output[0, 1] = (101, 101, 199, 199, 0.8, 1)
        output[0, 2] = (150, 150, 250, 250, 0.7, 1)
        detector = OnnxDetector(
            self.path, contract=self.contract, session=_FakeSession(output))
        result = detector.detect(np.zeros((960, 960, 3), dtype=np.uint8))
        self.assertEqual([0, 1], [item.class_id for item in result.detections])
        self.assertAlmostEqual(150.0, result.detections[1].x1)

    def test_nms_thresholds_are_validated(self):
        with self.assertRaises(ValueError):
            OnnxDetector(
                self.path, iou_threshold=0.0,
                contract=self.contract, session=_FakeSession())
        with self.assertRaises(ValueError):
            OnnxDetector(
                self.path, iou_threshold=0.5, cross_class_iou_threshold=0.4,
                contract=self.contract, session=_FakeSession())
        with self.assertRaisesRegex(ValueError, "execution_provider"):
            OnnxDetector(
                self.path, execution_provider="magic",
                contract=self.contract, session=_FakeSession())

    def test_warmup_validates_runtime_shape(self):
        output = np.zeros((1, 299, 6), dtype=np.float32)
        detector = OnnxDetector(
            self.path, contract=self.contract, session=_FakeSession(output))
        with self.assertRaises(ModelContractError):
            detector.warmup()


if __name__ == "__main__":
    unittest.main()
