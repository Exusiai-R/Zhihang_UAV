#!/usr/bin/env python3
import threading
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from server import RequestError, create_server, parse_request_headers
from zhihang_perception_runtime.model_contract import DEFAULT_MODEL_CONTRACT
from zhihang_perception_runtime.remote_inference import RemoteInferenceClient


SHA = "d17a08d93d28d7f988d4f548f2a65ea3ec8ec3013013361132a771577d435fc9"


def headers():
    return {
        "X-Zhihang-Protocol": "1",
        "X-Zhihang-Request-Id": "a" * 32,
        "X-Zhihang-Uav-Id": "uav2",
        "X-Zhihang-Stamp-Ns": "123",
        "X-Zhihang-Image-Width": "1280",
        "X-Zhihang-Image-Height": "720",
        "X-Zhihang-Expected-Model-Sha256": SHA,
    }


class ServerContractTest(unittest.TestCase):
    def test_valid_headers_preserve_identity(self):
        value = parse_request_headers(headers(), SHA)
        self.assertEqual(value["uav_id"], "uav2")
        self.assertEqual(value["stamp_ns"], 123)

    def test_wrong_model_fails_closed(self):
        value = headers()
        value["X-Zhihang-Expected-Model-Sha256"] = "0" * 64
        with self.assertRaisesRegex(RequestError, "SHA256"):
            parse_request_headers(value, SHA)

    def test_unknown_uav_fails_closed(self):
        value = headers()
        value["X-Zhihang-Uav-Id"] = "uav9"
        with self.assertRaisesRegex(RequestError, "UAV"):
            parse_request_headers(value, SHA)

    def test_http_server_is_compatible_with_lower_host_client(self):
        contract = DEFAULT_MODEL_CONTRACT

        class State:
            provider = "CUDAExecutionProvider"

            def __init__(self):
                self.contract = contract

            def common(self):
                return {
                    "protocol_version": 1,
                    "model_name": contract.filename,
                    "model_sha256": contract.sha256,
                    "class_names": list(contract.class_names),
                    "input_shape": list(contract.input_shape),
                    "output_shape": list(contract.output_shape),
                }

            @staticmethod
            def infer(_image):
                return SimpleNamespace(
                    preprocess_ms=1.0, inference_ms=2.0, postprocess_ms=0.5,
                    detections=())

        server = create_server("127.0.0.1", 0, State())
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            client = RemoteInferenceClient(
                "http://127.0.0.1:{}".format(server.server_port),
                timeout_sec=2.0,
            )
            self.assertTrue(client.health().ready)
            ok, encoded = cv2.imencode(".jpg", np.zeros((10, 12, 3), np.uint8))
            self.assertTrue(ok)
            result = client.infer(
                uav_id="uav0", stamp_ns=123,
                image_width=12, image_height=10,
                jpeg=encoded.tobytes(),
            )
            self.assertEqual(result.detections, ())
            self.assertEqual(result.model_sha256, contract.sha256)
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
