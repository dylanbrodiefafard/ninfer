import unittest

from solution import parse_duration


class ParseDurationTest(unittest.TestCase):
    def test_single_units(self):
        self.assertEqual(parse_duration("45s"), 45)
        self.assertEqual(parse_duration("2d"), 172800)
        self.assertEqual(parse_duration("3m"), 180)
        self.assertEqual(parse_duration("1h"), 3600)

    def test_combinations(self):
        self.assertEqual(parse_duration("1h30m"), 5400)
        self.assertEqual(parse_duration("1d2h3m4s"), 93784)
        self.assertEqual(parse_duration("1h 5s"), 3605)
        self.assertEqual(parse_duration("0m"), 0)
        self.assertEqual(parse_duration("10d 0h 1s"), 864001)

    def test_returns_int(self):
        self.assertIs(type(parse_duration("90s")), int)

    def test_rejects(self):
        for bad in (
            "",
            " ",
            "5",
            "h",
            "1x",
            "1h1h",
            "1s1m",
            "-1s",
            "1.5h",
            "1h  5s",
            " 1h",
            "1h ",
            "1 h",
            "+1s",
            "1H",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_duration(bad)
