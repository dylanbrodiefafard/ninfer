import unittest

from minikit.intervals import merge_intervals, total_length


class MergeIntervalsTest(unittest.TestCase):
    def test_overlapping(self):
        self.assertEqual(merge_intervals([(5, 8), (1, 3), (2, 4)]), [(1, 4), (5, 8)])

    def test_touching_intervals_merge(self):
        self.assertEqual(merge_intervals([(1, 3), (3, 5)]), [(1, 5)])

    def test_contained(self):
        self.assertEqual(merge_intervals([(1, 10), (2, 3), (4, 5)]), [(1, 10)])

    def test_empty(self):
        self.assertEqual(merge_intervals([]), [])


class TotalLengthTest(unittest.TestCase):
    def test_union_length(self):
        self.assertEqual(total_length([(1, 3), (2, 6), (10, 11)]), 6)

    def test_points_have_zero_length(self):
        self.assertEqual(total_length([(4, 4), (7, 7)]), 0)

    def test_empty(self):
        self.assertEqual(total_length([]), 0)
