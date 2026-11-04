#!/usr/bin/env python3

import json
import unittest

from zhihang_perception_runtime.model_contract import DEFAULT_MODEL_CONTRACT
from zhihang_perception_runtime.remote_inference import (
    PROTOCOL_VERSION,
    RemoteInferenceClient,
    RemoteInferenceError,
)
from zhihang_perception_runtime.target_semantics import CLASS_NAMES


def _contract_fields():
    return {
        "protocol_version": PROTOCOL_VERSION,
        "model_name": DEFAULT_MODEL_CONTRACT.filename,
        "model_sha256": DEFAULT_MODEL_CONTRACT.sha256,
        "class_names": list(CLASS_NAMES),
        "input_shape": list(DEFAULT_MODEL_CONTRACT.input_shape),
        "output_shape": list(DEFAULT_MODEL_CONTRACT.output_shape),
    }


class _Transport:
    def __init__(self, mutate=None):
        self.calls = []
        self.mutate = mutate

    def __call__(self, method, url, headers, body, timeout, limit):
        self.calls.append((method, url, dict(headers), body, timeout, limit))
        payload = _contract_fields()
        if method == "GET":
            payload.update(ready=True, provider="CUDAExecutionProvider")
        else:
            payload.update(
                request_id=headers["X-Zhihang-Request-Id"],
                uav_id=headers["X-Zhihang-Uav-Id"],
                stamp_ns=int(headers["X-Zhihang-Stamp-Ns"]),
                image_width=int(headers["X-Zhihang-Image-Width"]),
                image_height=int(headers["X-Zhihang-Image-Height"]),
                preprocess_ms=1.5,
                inference_ms=12.25,
                postprocess_ms=0.5,
                detections=[{
                    "class_id": 7,
                    "class_name": "person_red",
                    "confidence": 0.8,
                    "x1": 10.0,
                    "y1": 20.0,
                    "x2": 30.0,
                    "y2": 60.0,
                }],
            )
        if self.mutate is not None:
            self.mutate(payload, method)
        return 200, json.dumps(payload).encode("utf-8")


class RemoteInferenceTest(unittest.TestCase):
    def test_health_requires_exact_model_contract(self):
        transport = _Transport()
        health = RemoteInferenceClient(
            "http://192.168.137.1:8765", transport=transport).health()
        self.assertTrue(health.ready)
        self.assertEqual(health.provider, "CUDAExecutionProvider")
        self.assertEqual(transport.calls[0][0], "GET")
        self.assertTrue(transport.calls[0][1].endswith("/v1/health"))

    def test_infer_preserves_identity_and_returns_validated_boxes(self):
        transport = _Transport()
        client = RemoteInferenceClient("http://upper-host:8765", transport=transport)
        jpeg = b"\xff\xd8payload\xff\xd9"
        result = client.infer(
            uav_id="uav2", stamp_ns=123456789,
            image_width=1280, image_height=720, jpeg=jpeg)
        self.assertEqual(result.uav_id, "uav2")
        self.assertEqual(result.stamp_ns, 123456789)
        self.assertEqual(result.model_sha256, DEFAULT_MODEL_CONTRACT.sha256)
        self.assertEqual(result.detections[0].class_name, "person_red")
        call = transport.calls[0]
        self.assertEqual(call[0], "POST")
        self.assertEqual(call[3], jpeg)
        self.assertEqual(call[2]["Content-Type"], "image/jpeg")
        self.assertEqual(call[2]["X-Zhihang-Uav-Id"], "uav2")
        self.assertEqual(call[2]["X-Zhihang-Stamp-Ns"], "123456789")

    def test_rejects_response_for_another_timestamp(self):
        def mutate(payload, method):
            if method == "POST":
                payload["stamp_ns"] += 1

        client = RemoteInferenceClient(
            "http://upper-host:8765", transport=_Transport(mutate))
        with self.assertRaisesRegex(RemoteInferenceError, "stamp_ns"):
            client.infer(
                uav_id="uav0", stamp_ns=1, image_width=10, image_height=10,
                jpeg=b"\xff\xd8x\xff\xd9")

    def test_rejects_wrong_model_or_class_order(self):
        def wrong_model(payload, _method):
            payload["model_sha256"] = "0" * 64

        with self.assertRaisesRegex(RemoteInferenceError, "SHA256"):
            RemoteInferenceClient(
                "http://upper-host:8765",
                transport=_Transport(wrong_model)).health()

        def wrong_classes(payload, _method):
            payload["class_names"] = list(reversed(CLASS_NAMES))

        with self.assertRaisesRegex(RemoteInferenceError, "class order"):
            RemoteInferenceClient(
                "http://upper-host:8765",
                transport=_Transport(wrong_classes)).health()

    def test_rejects_out_of_image_box(self):
        def mutate(payload, method):
            if method == "POST":
                payload["detections"][0]["x2"] = 1281.0

        client = RemoteInferenceClient(
            "http://upper-host:8765", transport=_Transport(mutate))
        with self.assertRaisesRegex(RemoteInferenceError, "outside"):
            client.infer(
                uav_id="uav1", stamp_ns=2, image_width=1280, image_height=720,
                jpeg=b"\xff\xd8x\xff\xd9")

    def test_input_validation_fails_before_network(self):
        client = RemoteInferenceClient(
            "http://upper-host:8765", transport=_Transport())
        with self.assertRaisesRegex(ValueError, "JPEG boundary"):
            client.infer(
                uav_id="uav0", stamp_ns=1, image_width=10, image_height=10,
                jpeg=b"not-jpeg")
        with self.assertRaisesRegex(ValueError, "base_url"):
            RemoteInferenceClient("upper-host:8765")


if __name__ == "__main__":
    unittest.main()

