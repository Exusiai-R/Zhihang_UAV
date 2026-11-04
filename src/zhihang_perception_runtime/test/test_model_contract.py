#!/usr/bin/env python3
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from zhihang_perception_runtime.model_contract import ModelContract, ModelContractError
from zhihang_perception_runtime.target_semantics import CLASS_NAMES


class _Arg:
    def __init__(self, name, shape, dtype="tensor(float)"):
        self.name = name
        self.shape = shape
        self.type = dtype


class _Metadata:
    custom_metadata_map = {"names": repr(dict(enumerate(CLASS_NAMES)))}


class _Session:
    def __init__(self, input_shape=(1, 3, 960, 960), output_shape=(1, 300, 6)):
        self.input = _Arg("images", input_shape)
        self.output = _Arg("output0", output_shape)

    def get_inputs(self):
        return [self.input]

    def get_outputs(self):
        return [self.output]

    def get_modelmeta(self):
        return _Metadata()


class ModelContractTest(unittest.TestCase):
    def _artifact(self):
        directory = tempfile.TemporaryDirectory()
        path = Path(directory.name) / "model.onnx"
        path.write_bytes(b"approved-test-model")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return directory, path, ModelContract(filename="model.onnx", sha256=digest)

    def test_file_and_session_are_validated(self):
        directory, path, contract = self._artifact()
        try:
            self.assertEqual(contract.validate_file(path), contract.sha256)
            self.assertEqual(contract.validate_session(_Session()), ("images", "output0"))
        finally:
            directory.cleanup()

    def test_wrong_sha_is_rejected(self):
        directory, path, contract = self._artifact()
        try:
            path.write_bytes(b"tampered")
            with self.assertRaises(ModelContractError):
                contract.validate_file(path)
        finally:
            directory.cleanup()

    def test_wrong_session_shapes_are_rejected(self):
        directory, _, contract = self._artifact()
        try:
            with self.assertRaises(ModelContractError):
                contract.validate_session(_Session(input_shape=(1, 3, 640, 640)))
            with self.assertRaises(ModelContractError):
                contract.validate_session(_Session(output_shape=(1, 84, 18900)))
        finally:
            directory.cleanup()

    def test_invalid_runtime_output_is_rejected(self):
        directory, _, contract = self._artifact()
        try:
            with self.assertRaises(ModelContractError):
                contract.validate_output(np.zeros((1, 299, 6), dtype=np.float32))
            invalid = np.zeros((1, 300, 6), dtype=np.float32)
            invalid[0, 0, 0] = np.nan
            with self.assertRaises(ModelContractError):
                contract.validate_output(invalid)
        finally:
            directory.cleanup()


if __name__ == "__main__":
    unittest.main()
