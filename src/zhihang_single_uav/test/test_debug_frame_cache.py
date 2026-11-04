import unittest

from zhihang_single_uav.debug_frame_cache import ExactFrameCache, FrameKey


class ExactFrameCacheTest(unittest.TestCase):
    def test_is_bounded_and_exact(self):
        cache = ExactFrameCache(capacity=2)
        first = FrameKey(1, 0, "camera")
        second = FrameKey(2, 0, "camera")
        third = FrameKey(3, 0, "camera")
        cache.put(first, "one")
        cache.put(second, "two")
        cache.put(third, "three")
        self.assertIsNone(cache.pop(first))
        self.assertEqual(cache.pop(second), "two")
        self.assertEqual(cache.pop(third), "three")

    def test_frame_id_is_part_of_identity(self):
        cache = ExactFrameCache()
        cache.put(FrameKey(1, 2, "a"), 5)
        self.assertIsNone(cache.pop(FrameKey(1, 2, "b")))


if __name__ == "__main__":
    unittest.main()
