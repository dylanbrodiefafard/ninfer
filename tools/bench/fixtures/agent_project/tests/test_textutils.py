import unittest

from minikit.textutils import count_words, slugify, wrap


class SlugifyTest(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(slugify("Hello, World!"), "hello-world")

    def test_runs_collapse(self):
        self.assertEqual(slugify("a  --  b__c"), "a-b-c")

    def test_edges(self):
        self.assertEqual(slugify("  --Trim me--  "), "trim-me")


class CountWordsTest(unittest.TestCase):
    def test_count(self):
        self.assertEqual(count_words(" one two\tthree\nfour "), 4)


class WrapTest(unittest.TestCase):
    def test_greedy(self):
        self.assertEqual(wrap("the quick brown fox jumps", 10), ["the quick", "brown fox", "jumps"])

    def test_exact_fit(self):
        self.assertEqual(wrap("aaaa bbbbb", 10), ["aaaa bbbbb"])

    def test_long_word(self):
        self.assertEqual(wrap("tiny enormousword x", 5), ["tiny", "enormousword", "x"])

    def test_whitespace_collapses(self):
        self.assertEqual(wrap("  a \n b  ", 3), ["a b"])

    def test_empty(self):
        self.assertEqual(wrap("", 4), [])

    def test_bad_width(self):
        with self.assertRaises(ValueError):
            wrap("a", 0)
