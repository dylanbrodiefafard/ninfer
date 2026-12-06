import unittest

from minikit.semver import compare, parse


class SemverTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse("1.20.3"), (1, 20, 3))
        for bad in ("1.2", "1.2.3.4", "a.b.c", "1.-2.3", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(bad)

    def test_numeric_ordering(self):
        self.assertEqual(compare("1.10.0", "1.9.0"), 1)
        self.assertEqual(compare("1.9.9", "1.10.0"), -1)
        self.assertEqual(compare("2.0.0", "10.0.0"), -1)

    def test_equal(self):
        self.assertEqual(compare("3.4.5", "3.4.5"), 0)
