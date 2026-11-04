#!/usr/bin/env python3

import unittest

from zhihang_target_fusion.semantics import DYNAMIC_CLASS_IDS, STATIC_CLASS_IDS, validate_class


class SemanticsTest(unittest.TestCase):
    def test_official_static_dynamic_split(self):
        self.assertEqual(STATIC_CLASS_IDS, frozenset(range(6)))
        self.assertEqual(DYNAMIC_CLASS_IDS, frozenset((6, 7)))

    def test_class_name_must_match_id(self):
        validate_class(6, "suv_camo")
        validate_class(7, "person_red")
        with self.assertRaises(ValueError):
            validate_class(6, "fire_truck")


if __name__ == "__main__":
    unittest.main()
