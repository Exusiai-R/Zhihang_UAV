#!/usr/bin/env python3
import unittest

from zhihang_perception_runtime.target_semantics import (
    CLASS_NAMES,
    TargetKind,
    TargetSemanticError,
    class_id,
    class_name,
    target_kind,
    validate_class_names,
)


class TargetSemanticsTest(unittest.TestCase):
    def test_frozen_class_order(self):
        self.assertEqual(CLASS_NAMES, (
            "prius_hybrid", "car_lexus", "car_opel", "person_white",
            "prius_hybrid_camo", "fire_truck", "suv_camo", "person_red"))
        self.assertEqual(validate_class_names(CLASS_NAMES), CLASS_NAMES)

    def test_static_and_dynamic_boundary(self):
        for value in range(6):
            self.assertEqual(target_kind(value), TargetKind.STATIC)
        self.assertEqual(target_kind(6), TargetKind.DYNAMIC)
        self.assertEqual(target_kind(7), TargetKind.DYNAMIC)

    def test_suv_camo_regression_is_dynamic(self):
        self.assertEqual(class_id("suv_camo"), 6)
        self.assertEqual(class_name(6), "suv_camo")
        self.assertEqual(target_kind(class_id("suv_camo")), TargetKind.DYNAMIC)

    def test_unknown_and_boolean_ids_are_rejected(self):
        for value in (-1, 8, True, 1.5):
            with self.assertRaises(TargetSemanticError):
                target_kind(value)
        with self.assertRaises(TargetSemanticError):
            class_id("suv")


if __name__ == "__main__":
    unittest.main()
