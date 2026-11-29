"""Program-trace prediction: report what a generated Python function returns.

This is a precision chain. Every loop iteration is a few exact modular-arithmetic steps and one
slip anywhere corrupts the answer, so success probability decays with the iteration count. The
level sets that count: `2 * level` iterations over three state variables.
"""

from __future__ import annotations

import itertools
import random
from typing import Any

from .base import ANSWER_INSTRUCTION, parse_int_list

_VARIABLES = ("a", "b", "c")
_MODULI = (11, 13, 17, 19, 23, 29, 31)
_ITERATIONS_PER_LEVEL = 2
# A program whose state stops changing is trivially predictable regardless of its length. A
# candidate is kept only when at least this fraction of iterations changes the state.
_MIN_CHANGING_FRACTION = 0.75
_MAX_ATTEMPTS = 64


def _statement(rng: random.Random, target: str) -> str:
    others = [name for name in _VARIABLES if name != target]
    rng.shuffle(others)
    y, z = others
    k = rng.randrange(2, 8)
    m = rng.choice(_MODULI)
    forms = (
        f"{target} = ({target} * {k} + {y}) % {m}",
        f"{target} = ({target} + {y} * i) % {m}",
        f"{target} = ({target} * {y} + {k}) % {m}",
        f"{target} = ({target} - {y} + {z}) % {m}",
        f"{target}, {y} = {y}, ({target} + {k}) % {m}",
    )
    return rng.choice(forms)


def _source(rng: random.Random, iterations: int) -> str:
    initial = [rng.randrange(1, 20) for _ in _VARIABLES]
    targets = list(_VARIABLES)
    rng.shuffle(targets)
    x, y = rng.sample(_VARIABLES, 2)
    modulus = rng.choice((3, 4, 5))
    threshold = rng.randrange(1, modulus)
    condition = rng.choice(
        (
            f"({x} + i) % {modulus} < {threshold}",
            f"({x} + {y}) % {modulus} < {threshold}",
            f"({x} * i + {y}) % {modulus} < {threshold}",
        )
    )
    return "\n".join(
        (
            "def f():",
            f"    a, b, c = {initial[0]}, {initial[1]}, {initial[2]}",
            f"    for i in range(1, {iterations + 1}):",
            f"        if {condition}:",
            f"            {_statement(rng, targets[0])}",
            "        else:",
            f"            {_statement(rng, targets[1])}",
            f"        {_statement(rng, targets[2])}",
            "    return a, b, c",
        )
    )


def _run(source: str) -> tuple[int, int, int]:
    # The source is assembled above from fixed templates and integers; it contains nothing a
    # model or a data file supplied. Executing the exact text shown to the model makes the Python
    # interpreter the oracle, so the expected answer cannot drift from the displayed program.
    namespace: dict[str, Any] = {}
    exec(compile(source, "<ladder-trace>", "exec"), {"__builtins__": {"range": range}}, namespace)
    return namespace["f"]()


def _changing_fraction(source: str, iterations: int) -> float:
    lines = source.split("\n")
    probe = "\n".join(
        (
            lines[0],
            "    states = []",
            *lines[1:-1],
            "        states.append((a, b, c))",
            "    return states",
        )
    )
    namespace: dict[str, Any] = {}
    exec(
        compile(probe, "<ladder-trace-probe>", "exec"),
        {"__builtins__": {"range": range}},
        namespace,
    )
    states = namespace["f"]()
    changes = sum(1 for before, after in itertools.pairwise(states) if before != after)
    return changes / max(1, iterations - 1)


class TraceFamily:
    name = "trace"

    def generate(self, level: int, rng: random.Random) -> tuple[str, Any]:
        iterations = _ITERATIONS_PER_LEVEL * level
        source = _source(rng, iterations)
        for _ in range(_MAX_ATTEMPTS):
            if _changing_fraction(source, iterations) >= _MIN_CHANGING_FRACTION:
                break
            source = _source(rng, iterations)
        expected = list(_run(source))
        prompt = (
            "Consider this Python function:\n\n"
            f"```python\n{source}\n```\n\n"
            "What does `f()` return? Work it out exactly.\n\n"
            + ANSWER_INSTRUCTION.format(form="the three returned integers separated by spaces")
        )
        return prompt, expected

    def check(self, payload: Any, answer: str) -> bool:
        return parse_int_list(answer) == payload
