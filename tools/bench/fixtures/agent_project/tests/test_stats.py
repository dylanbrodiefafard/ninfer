import unittest

from minikit.stats import mean, median, mode


class StatsTest(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(mean([1, 2, 3, 4]), 2.5)

    def test_median_odd(self):
        self.assertEqual(median([5, 1, 3]), 3)

    def test_median_even(self):
        self.assertEqual(median([4, 1, 3, 2]), 2.5)

    def test_mode(self):
        self.assertEqual(mode([3, 1, 3, 2]), 3)

    def test_mode_tie_takes_smallest(self):
        self.assertEqual(mode([5, 2, 5, 2, 9]), 2)

    def test_empty(self):
        for function in (mean, median, mode):
            with self.subTest(function=function.__name__), self.assertRaises(ValueError):
                function([])
