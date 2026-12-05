"""Hamiltonian-path search: visit every station once along the listed links.

This is a search task. A planted path guarantees a solution; the same number of decoy links is
added on top, so most partial routes dead-end and have to be abandoned. Any valid route is
accepted, checked directly against the link list. The level sets the station count: `5 + level`.
"""

from __future__ import annotations

import itertools
import random
import re
from typing import Any

from .base import ANSWER_INSTRUCTION

_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _labels(count: int) -> list[str]:
    if count <= len(_LETTERS):
        return list(_LETTERS[:count])
    return [f"S{index}" for index in range(1, count + 1)]


class HamPathFamily:
    name = "hampath"

    def generate(self, level: int, rng: random.Random) -> tuple[str, Any]:
        count = 5 + level
        labels = _labels(count)
        order = labels[:]
        rng.shuffle(order)
        links = {frozenset(pair) for pair in itertools.pairwise(order)}
        # Decoys double the link count where the graph has room for them.
        wanted = min(len(links) + count, count * (count - 1) // 2)
        while len(links) < wanted:
            links.add(frozenset(rng.sample(labels, 2)))
        listed = []
        for link in sorted(links, key=sorted):
            ends = sorted(link)
            rng.shuffle(ends)
            listed.append(ends)
        rng.shuffle(listed)
        prompt = (
            f"A network has {count} stations: {', '.join(labels)}.\n"
            "Direct links, each usable in both directions:\n"
            f"{', '.join(f'{a}-{b}' for a, b in listed)}\n\n"
            "Find a route that visits every station exactly once and moves only along direct "
            "links. The route may start at any station.\n\n"
            + ANSWER_INSTRUCTION.format(form="the stations in visiting order separated by spaces")
        )
        return prompt, {"stations": labels, "links": [sorted(link) for link in listed]}

    def check(self, payload: Any, answer: str) -> bool:
        route = [token.upper() for token in re.split(r"[\s,>→-]+", answer) if token]
        if sorted(route) != sorted(payload["stations"]):
            return False
        links = {frozenset(link) for link in payload["links"]}
        return all(frozenset(step) in links for step in itertools.pairwise(route))
