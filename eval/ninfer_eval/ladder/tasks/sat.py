"""Constraint satisfaction: find a switch setting that satisfies every three-condition rule.

This is a search task: a planted random 3-SAT instance at four rules per switch, which leaves
few satisfying settings, phrased as switches and rules. Any satisfying setting is accepted,
checked directly against the rules. The level sets the switch count: `3 + level`.
"""

from __future__ import annotations

import random
from typing import Any

from .base import ANSWER_INSTRUCTION, parse_int_list

_RULES_PER_SWITCH = 4


class SatFamily:
    name = "sat"

    def generate(self, level: int, rng: random.Random) -> tuple[str, Any]:
        count = 3 + level
        planted = [rng.random() < 0.5 for _ in range(count)]
        # A rule is three signed switch numbers: positive means ON, negative means OFF.
        rules: list[list[int]] = []
        while len(rules) < _RULES_PER_SWITCH * count:
            switches = rng.sample(range(1, count + 1), 3)
            rule = [switch if rng.random() < 0.5 else -switch for switch in switches]
            if any(planted[abs(literal) - 1] == (literal > 0) for literal in rule):
                rules.append(rule)
        lines = [
            f"{number}. "
            + " or ".join(f"switch {abs(lit)} is {'ON' if lit > 0 else 'OFF'}" for lit in rule)
            for number, rule in enumerate(rules, start=1)
        ]
        prompt = (
            f"There are {count} switches, numbered 1 to {count}. Each switch is ON or OFF.\n"
            "Every rule below must hold. A rule holds when at least one of its three conditions "
            "is true.\n\n" + "\n".join(lines) + "\n\n"
            "Find a setting of all the switches that satisfies every rule.\n\n"
            + ANSWER_INSTRUCTION.format(
                form="the numbers of the switches that are ON separated by spaces, "
                "or NONE if every switch is OFF"
            )
        )
        return prompt, {"switches": count, "rules": rules}

    def check(self, payload: Any, answer: str) -> bool:
        if answer.strip().upper() == "NONE":
            on: set[int] = set()
        else:
            numbers = parse_int_list(answer)
            if numbers is None or len(set(numbers)) != len(numbers):
                return False
            on = set(numbers)
            if not all(1 <= number <= payload["switches"] for number in on):
                return False
        return all(
            any((abs(literal) in on) == (literal > 0) for literal in rule)
            for rule in payload["rules"]
        )
