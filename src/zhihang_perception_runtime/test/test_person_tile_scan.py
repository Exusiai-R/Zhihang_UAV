#!/usr/bin/env python3
import unittest

import cv2
import numpy as np

from zhihang_perception_runtime.onnx_detector import Detection, DetectorResult
from zhihang_perception_runtime.person_tile_scan import PersonTileScanner


class FakeDetector:
    def __init__(self, detections):
        self.detections = tuple(detections)

    def detect(self, image):
        return DetectorResult(
            self.detections, image.shape[1], image.shape[0],
            1.0, 2.0, 3.0, "fake.onnx", "0" * 64,
        )


def detection(class_id, confidence, box):
    names = {1: "car_lexus", 2: "car_opel", 6: "suv_camo", 7: "person_red"}
    return Detection(class_id, names[class_id], confidence, *box)


class PersonTileScannerTest(unittest.TestCase):
    def red_image(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        image[10:30, 10:30] = (0, 0, 255)
        image[10:30, 110:130] = (0, 0, 255)
        return image

    def test_round_robin_maps_each_source_independently(self):
        scanner = PersonTileScanner(
            FakeDetector((detection(2, 0.4, (10, 10, 30, 30)),)), cv2)
        first, _ = scanner.scan("uav0", self.red_image(), ())
        second, _ = scanner.scan("uav0", self.red_image(), ())
        other, _ = scanner.scan("uav1", self.red_image(), ())
        self.assertEqual((first[0].x1, first[0].y1), (10.0, 10.0))
        self.assertEqual((second[0].x1, second[0].y1), (110.0, 10.0))
        self.assertEqual((other[0].x1, other[0].y1), (10.0, 10.0))
        self.assertTrue(all(row.class_id == 7 for row in first + second + other))

    def test_rejects_candidate_inside_strong_large_vehicle(self):
        scanner = PersonTileScanner(
            FakeDetector((detection(2, 0.4, (10, 10, 30, 30)),)), cv2)
        vehicle = detection(6, 0.9, (0, 0, 60, 60))
        result, stats = scanner.scan("uav0", self.red_image(), (vehicle,))
        self.assertEqual(result, ())
        self.assertEqual(stats.raw_candidates, 1)
        self.assertEqual(stats.accepted_candidates, 0)

    def test_rejects_non_red_and_oversized_candidates(self):
        black = np.zeros((100, 200, 3), dtype=np.uint8)
        scanner = PersonTileScanner(
            FakeDetector((detection(2, 0.4, (10, 10, 30, 30)),)), cv2)
        self.assertEqual(scanner.scan("uav0", black, ())[0], ())
        scanner = PersonTileScanner(
            FakeDetector((detection(2, 0.4, (0, 0, 90, 95)),)), cv2)
        self.assertEqual(scanner.scan("uav0", self.red_image(), ())[0], ())

    def test_rejects_duplicate_primary_red_detection(self):
        scanner = PersonTileScanner(
            FakeDetector((detection(2, 0.4, (10, 10, 30, 30)),)), cv2)
        primary = detection(7, 0.8, (11, 11, 31, 31))
        self.assertEqual(scanner.scan("uav0", self.red_image(), (primary,))[0], ())

    def test_validates_configuration(self):
        with self.assertRaises(ValueError):
            PersonTileScanner(FakeDetector(()), cv2, min_red_fraction=1.1)
        with self.assertRaises(ValueError):
            PersonTileScanner(FakeDetector(()), cv2, vehicle_area_ratio=1.0)

    def test_remote_result_can_be_filtered_and_mapped_without_local_detector(self):
        scanner = PersonTileScanner(None, cv2, min_red_fraction=0.0)
        image = self.red_image()
        bounds = scanner.next_tile("uav2", image)
        result = FakeDetector((
            detection(2, 0.6, (10, 10, 30, 30)),
        )).detect(image[:50, :100])
        rows, stats = scanner.filter_result(image, (), result, bounds)
        self.assertEqual((rows[0].x1, rows[0].y1), (10.0, 10.0))
        self.assertEqual(stats.accepted_candidates, 1)

    def test_local_scan_requires_detector(self):
        scanner = PersonTileScanner(None, cv2)
        with self.assertRaisesRegex(ValueError, "local detector"):
            scanner.scan("uav0", self.red_image(), ())


if __name__ == "__main__":
    unittest.main()
