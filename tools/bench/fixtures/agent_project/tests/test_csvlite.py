import unittest

from minikit.csvlite import parse_line


class ParseLineTest(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(parse_line("a,b,,c"), ["a", "b", "", "c"])

    def test_quoted_comma(self):
        self.assertEqual(parse_line('x,"y,z",w'), ["x", "y,z", "w"])

    def test_doubled_quote(self):
        self.assertEqual(parse_line('"say ""hi""",2'), ['say "hi"', "2"])

    def test_empty_quoted(self):
        self.assertEqual(parse_line('"",""""'), ["", '"'])

    def test_unterminated(self):
        with self.assertRaises(ValueError):
            parse_line('"open,field')
