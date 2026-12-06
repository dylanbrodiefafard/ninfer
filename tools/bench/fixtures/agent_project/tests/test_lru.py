import unittest

from minikit.lru import LRUCache


class LRUCacheTest(unittest.TestCase):
    def test_evicts_least_recent(self):
        cache = LRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)
        self.assertNotIn("a", cache)
        self.assertEqual(cache.get("b"), 2)

    def test_get_refreshes(self):
        cache = LRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertEqual(cache.get("a"), 1)
        cache.put("c", 3)
        self.assertIn("a", cache)
        self.assertNotIn("b", cache)

    def test_put_refreshes(self):
        cache = LRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("a", 10)
        cache.put("c", 3)
        self.assertEqual(cache.get("a"), 10)
        self.assertNotIn("b", cache)

    def test_len_and_default(self):
        cache = LRUCache(3)
        cache.put(1, "x")
        self.assertEqual(len(cache), 1)
        self.assertIsNone(cache.get(2))
        self.assertEqual(cache.get(2, "d"), "d")

    def test_capacity(self):
        with self.assertRaises(ValueError):
            LRUCache(0)
