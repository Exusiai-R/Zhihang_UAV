import unittest

from zhihang_offline_eval.truth_cache import TruthPoseCache


class TruthPoseCacheTest(unittest.TestCase):
    def test_filters_and_orders_targets(self):
        cache = TruthPoseCache(("b", "a"))
        self.assertFalse(cache.update("noise", (0, 0, 0), (0, 0, 0, 1)))
        self.assertTrue(cache.update("b", (2, 0, 0), (0, 0, 0, 1)))
        self.assertTrue(cache.update("a", (1, 0, 0), (0, 0, 0, 1)))
        self.assertEqual([item.name for item in cache.snapshot()], ["a", "b"])

    def test_rejects_invalid_quaternion(self):
        cache = TruthPoseCache(("a",))
        with self.assertRaises(ValueError):
            cache.update("a", (0, 0, 0), (0, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
