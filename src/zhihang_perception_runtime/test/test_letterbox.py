#!/usr/bin/env python3
import unittest

import numpy as np

from zhihang_perception_runtime.letterbox import letterbox, preprocess_bgr


class LetterboxTest(unittest.TestCase):
    def test_baseline_1280_by_720_transform(self):
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        padded, transform = letterbox(image)
        self.assertEqual(padded.shape, (960, 960, 3))
        self.assertAlmostEqual(transform.gain, 0.75)
        self.assertEqual(transform.left, 0)
        self.assertEqual(transform.top, 210)
        self.assertEqual(transform.right, 0)
        self.assertEqual(transform.bottom, 210)

    def test_box_forward_inverse_roundtrip(self):
        image = np.zeros((719, 1279, 3), dtype=np.uint8)
        _, transform = letterbox(image)
        original = np.array([[0.2, 4.1, 1278.3, 718.4],
                             [100.0, 200.0, 300.0, 400.0]], dtype=np.float32)
        recovered = transform.inverse_xyxy(transform.forward_xyxy(original), clip=False)
        np.testing.assert_allclose(recovered, original, atol=1e-4)

    def test_preprocess_converts_bgr_to_normalized_rgb(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        image[:, :] = (10, 20, 30)
        tensor, _ = preprocess_bgr(image, new_shape=(2, 2))
        self.assertEqual(tensor.shape, (1, 3, 2, 2))
        self.assertEqual(tensor.dtype, np.float32)
        np.testing.assert_allclose(tensor[0, :, 0, 0],
                                   np.array([30, 20, 10], dtype=np.float32) / 255.0)
        self.assertTrue(tensor.flags.c_contiguous)


if __name__ == "__main__":
    unittest.main()
