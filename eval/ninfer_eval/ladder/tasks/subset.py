"""Subset sum: choose listed numbers that add up to a target.

This is a search task. A planted subset guarantees a solution. The numbers are distinct and
drawn from a range that grows with their count, at least as fast as the number of subsets, so
the planted subset stays close to the only solution at every level and has to be found rather
than guessed. Any subset with the right sum is accepted. The level sets the number count:
`4 + level`.
"""

from __future__ import annotations

import random
from typing import Any

from .base import ANSWER_INSTRUCTION, parse_int_list


class SubsetFamily:
    name = "subset"

    def generate(self, level: int, rng: random.Random) -> tuple[str, Any]:
        count = 4 + level
        # With a fixed range, more numbers would mean more subsets per possible sum and an
        # easier item. Doubling the range with each number keeps other solutions rare.
        upper = max(1000, 2**count)
        numbers = sorted(rng.sample(range(upper // 10, upper), count))
        # Between a third and two thirds of the numbers, where the subsets are most numerous.
        size = rng.randrange(max(2, count // 3), max(3, 2 * count // 3) + 1)
        target = sum(rng.sample(numbers, size))
        prompt = (
            f"Numbers: {', '.join(str(number) for number in numbers)}\n"
            f"Target: {target}\n\n"
            "Choose some of the listed numbers, each at most once, so that they add up to "
            "exactly the target.\n\n"
            + ANSWER_INSTRUCTION.format(form="the chosen numbers separated by spaces")
        )
        return prompt, {"numbers": numbers, "target": target}

    def check(self, payload: Any, answer: str) -> bool:
        chosen = parse_int_list(answer.split("=")[0].replace("+", " "))
        if chosen is None or len(set(chosen)) != len(chosen):
            return False
        return set(chosen) <= set(payload["numbers"]) and sum(chosen) == payload["target"]
