import itertools
import json
import re
import tempfile
import unittest
from pathlib import Path

from ninfer_eval.ladder.tasks import (
    LADDER_FAMILIES,
    ExternalFamily,
    ExternalSetError,
    extract_answer,
    grade,
    make_item,
)


def _solve_hampath(payload):
    links = {frozenset(link) for link in payload["links"]}
    for route in itertools.permutations(payload["stations"]):
        if all(frozenset(step) in links for step in itertools.pairwise(route)):
            return list(route)
    raise AssertionError("no route")


def _solve_subset(payload):
    numbers = payload["numbers"]
    for size in range(1, len(numbers) + 1):
        for chosen in itertools.combinations(numbers, size):
            if sum(chosen) == payload["target"]:
                return list(chosen)
    raise AssertionError("no subset")


def _solve_sat(payload):
    count = payload["switches"]
    for bits in itertools.product((False, True), repeat=count):
        if all(any(bits[abs(lit) - 1] == (lit > 0) for lit in rule) for rule in payload["rules"]):
            return [index + 1 for index, on in enumerate(bits) if on]
    raise AssertionError("no setting")


class ExtractAnswerTest(unittest.TestCase):
    def test_last_answer_line_wins_and_wrappers_are_stripped(self):
        self.assertEqual(extract_answer("ANSWER: 1\nmore\n**ANSWER:** `42`"), "42")
        self.assertEqual(extract_answer("answer: 7 8 9\n"), "7 8 9")
        self.assertIsNone(extract_answer("The answer is 42."))


class LadderFamiliesTest(unittest.TestCase):
    def test_items_are_a_pure_function_of_seed_level_and_index(self):
        for family in LADDER_FAMILIES.values():
            first = make_item(family, 11, 3, 5)
            self.assertEqual(first, make_item(family, 11, 3, 5))
            self.assertNotEqual(first.prompt, make_item(family, 11, 3, 6).prompt)
            other_seed = make_item(family, 12, 3, 5)
            self.assertNotEqual(first.prompt, other_seed.prompt)
            self.assertNotEqual(first.item_id, other_seed.item_id)
            json.dumps(first.payload)

    def test_trace_reference_is_what_the_displayed_program_returns(self):
        family = LADDER_FAMILIES["trace"]
        for index in range(20):
            item = make_item(family, 1, 8, index)
            source = item.prompt.split("```python\n")[1].split("\n```")[0]
            namespace = {}
            exec(source, namespace)
            expected = " ".join(str(value) for value in namespace["f"]())
            self.assertTrue(grade(family, item, f"ANSWER: {expected}").correct)
            self.assertFalse(grade(family, item, "ANSWER: 1 2").correct)
            self.assertEqual(source.count("range(1, 17)"), 1)

    def test_mult_level_adds_one_three_digit_group_to_the_long_operand(self):
        family = LADDER_FAMILIES["mult"]
        for level in (1, 4, 17):
            for index in range(10):
                item = make_item(family, 1, level, index)
                left, right = re.fullmatch(
                    r"Compute the exact product (\d+) × (\d+)\.\n\n.*", item.prompt, re.DOTALL
                ).groups()
                self.assertEqual((len(left), len(right)), (3 * (level + 1), 6))
                self.assertTrue(grade(family, item, f"ANSWER: {int(left) * int(right)}").correct)

    def test_mult_accepts_the_product_with_separators_only(self):
        family = LADDER_FAMILIES["mult"]
        item = make_item(family, 1, 6, 0)
        product = int(item.payload)
        self.assertTrue(grade(family, item, f"ANSWER: {product:,}").correct)
        self.assertFalse(grade(family, item, f"ANSWER: {product + 1}").correct)
        self.assertFalse(grade(family, item, f"ANSWER: about {product}").correct)

    def test_hampath_accepts_any_valid_route_and_rejects_invalid_ones(self):
        family = LADDER_FAMILIES["hampath"]
        for index in range(10):
            item = make_item(family, 1, 2, index)
            route = _solve_hampath(item.payload)
            self.assertTrue(grade(family, item, "ANSWER: " + " -> ".join(route)).correct)
            self.assertTrue(grade(family, item, "ANSWER: " + " ".join(reversed(route))).correct)
            self.assertFalse(grade(family, item, "ANSWER: " + " ".join(route[:-1])).correct)
            self.assertFalse(
                grade(family, item, "ANSWER: " + " ".join([route[0], *route[:-1]])).correct
            )

    def test_hampath_rejects_a_step_that_is_not_a_link(self):
        family = LADDER_FAMILIES["hampath"]
        payload = {"stations": ["A", "B", "C"], "links": [["A", "B"], ["B", "C"]]}
        self.assertTrue(family.check(payload, "A B C"))
        self.assertFalse(family.check(payload, "B A C"))

    def test_subset_is_solvable_and_checks_membership_and_sum(self):
        family = LADDER_FAMILIES["subset"]
        for index in range(10):
            item = make_item(family, 1, 6, index)
            self.assertEqual(len(set(item.payload["numbers"])), 10)
            chosen = _solve_subset(item.payload)
            answer = " + ".join(str(number) for number in chosen)
            self.assertTrue(grade(family, item, f"ANSWER: {answer}").correct)
        payload = {"numbers": [120, 230, 350, 410], "target": 580}
        self.assertTrue(family.check(payload, "230 350"))
        self.assertTrue(family.check(payload, "350 + 230 = 580"))
        self.assertFalse(family.check(payload, "120 230"))
        self.assertFalse(family.check(payload, "290 290"))
        self.assertFalse(family.check(payload, "580"))
        self.assertFalse(family.check(payload, "230, 350 and nothing else"))

    def test_sat_is_satisfiable_and_checks_every_rule(self):
        family = LADDER_FAMILIES["sat"]
        for index in range(5):
            item = make_item(family, 1, 1, index)
            on = _solve_sat(item.payload)
            answer = " ".join(str(switch) for switch in on) or "NONE"
            self.assertTrue(grade(family, item, f"ANSWER: {answer}").correct)
        payload = {"switches": 3, "rules": [[1, 2, 3], [-1, -2, -3]]}
        self.assertTrue(family.check(payload, "1"))
        self.assertFalse(family.check(payload, "NONE"))
        self.assertFalse(family.check(payload, "1 2 3"))
        self.assertFalse(family.check(payload, "1 1"))
        self.assertFalse(family.check(payload, "4"))


class ExternalFamilyTest(unittest.TestCase):
    def test_answer_types_and_line_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "set.jsonl"
            rows = [
                {"id": "q1", "prompt": "2+2?", "answer": 4},
                {"prompt": "pi?", "answer": "3.14159", "type": "number"},
                {"prompt": "pick", "answer": "B", "type": "choice"},
                {"prompt": "capital?", "answer": "Paris", "type": "text"},
            ]
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            family = ExternalFamily("custom", path)
            items = family.items()
            self.assertEqual([item.item_id for item in items], [f"custom/L0/{i}" for i in range(4)])
            self.assertIn("ANSWER: <value>", items[0].prompt)
            self.assertTrue(grade(family, items[0], "ANSWER: \\boxed{4}").correct)
            self.assertFalse(grade(family, items[0], "ANSWER: 5").correct)
            self.assertTrue(grade(family, items[1], "ANSWER: 3.141590").correct)
            self.assertTrue(grade(family, items[2], "ANSWER: (b)").correct)
            self.assertTrue(grade(family, items[3], "ANSWER:  paris ").correct)
            path.write_text('{"prompt": "x", "answer": "four"}\n', encoding="utf-8")
            with self.assertRaises(ExternalSetError):
                ExternalFamily("custom", path).items()


if __name__ == "__main__":
    unittest.main()
