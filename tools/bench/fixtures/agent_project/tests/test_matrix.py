import unittest

from minikit.matrix import multiply, shape, transpose


class MatrixTest(unittest.TestCase):
    def test_shape(self):
        self.assertEqual(shape([[1, 2, 3], [4, 5, 6]]), (2, 3))
        for bad in ([], [[]], [[1], [2, 3]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                shape(bad)

    def test_transpose_rectangular(self):
        self.assertEqual(transpose([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]])

    def test_multiply(self):
        self.assertEqual(multiply([[1, 2], [3, 4]], [[5], [6]]), [[17], [39]])

    def test_multiply_mismatch(self):
        with self.assertRaises(ValueError):
            multiply([[1, 2]], [[1, 2]])
