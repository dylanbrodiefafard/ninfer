import unittest

from minikit.roman import from_roman, to_roman


class ToRomanTest(unittest.TestCase):
    def test_values(self):
        cases = {
            1: "I",
            4: "IV",
            9: "IX",
            14: "XIV",
            40: "XL",
            90: "XC",
            400: "CD",
            1994: "MCMXCIV",
            3999: "MMMCMXCIX",
        }
        for number, text in cases.items():
            with self.subTest(number=number):
                self.assertEqual(to_roman(number), text)

    def test_range(self):
        for bad in (0, 4000, -1, 2.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                to_roman(bad)


class FromRomanTest(unittest.TestCase):
    def test_round_trip(self):
        for number in range(1, 4000):
            self.assertEqual(from_roman(to_roman(number)), number)

    def test_rejects_non_canonical(self):
        for bad in ("", "IIII", "IC", "VX", "MMMM", "abc", "XIIV"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                from_roman(bad)
