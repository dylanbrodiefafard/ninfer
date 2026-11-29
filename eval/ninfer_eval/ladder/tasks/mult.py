"""Exact product of a long integer and a six-digit integer.

A model multiplies in three-digit groups, so the group is the unit in which this family's work
is counted. The long operand has `level + 1` whole groups and the other operand always two, so
every level adds two partial products and the precision chain grows linearly: the digit
products and the carries must all be right.

Two properties of that choice matter for the ladder. A level that added one digit would leave
the work unchanged within a group and only make the leading group ragged. Growing both operands
makes the work quadratic, so one more group per operand moves the task from fitting a fixed
reasoning budget to exceeding it, with no level in between.
"""

from __future__ import annotations

import random
from typing import Any

from .base import ANSWER_INSTRUCTION, parse_int

_GROUP_DIGITS = 3
_SHORT_OPERAND_GROUPS = 2


def _operand(rng: random.Random, groups: int) -> int:
    """A uniform integer of exactly `groups` three-digit groups, the leading group included."""
    digits = _GROUP_DIGITS * groups
    return rng.randrange(10 ** (digits - 1), 10**digits)


class MultFamily:
    name = "mult"

    def generate(self, level: int, rng: random.Random) -> tuple[str, Any]:
        left = _operand(rng, level + 1)
        right = _operand(rng, _SHORT_OPERAND_GROUPS)
        prompt = f"Compute the exact product {left} × {right}.\n\n" + ANSWER_INSTRUCTION.format(
            form="the product as a plain integer"
        )
        # A product can exceed the 53-bit integers JSON readers preserve, so it is kept as text.
        return prompt, str(left * right)

    def check(self, payload: Any, answer: str) -> bool:
        return parse_int(answer) == int(payload)
