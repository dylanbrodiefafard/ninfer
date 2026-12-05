"""A fixed external question set read from a JSON Lines file.

Each line is an object with a `prompt`, an `answer`, and optionally an `id` and an answer `type`:

- `integer` (default): the reply's integer equals the reference integer;
- `number`: the reply parses as a number within relative 1e-6 of the reference;
- `choice`: one option letter, case-insensitive;
- `text`: equal after case folding and whitespace normalization.

The standard `ANSWER:` instruction is appended to every prompt, so a file holds only the question
text. This is how a public exact-answer set (competition mathematics, multiple choice) runs
under the same arms, statistics, and performance capture as the procedural families without its
data being committed to this repository.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from .base import ANSWER_INSTRUCTION, Item, parse_int

_FORMS = {
    "integer": "the final answer as a plain integer",
    "number": "the final answer as a plain decimal number",
    "choice": "the letter of the correct option",
    "text": "the final answer alone",
}


class ExternalSetError(ValueError):
    """Raised when an external question file does not satisfy its line contract."""


def _normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def _parse_number(text: str) -> float | None:
    cleaned = re.sub(r"[,_\s]", "", text)
    try:
        return float(cleaned)
    except ValueError:
        return None


class ExternalFamily:
    def __init__(self, name: str, path: Path):
        self.name = name
        self._path = path
        self._items: list[Item] | None = None

    def items(self) -> list[Item]:
        if self._items is None:
            self._items = self._load()
        return self._items

    def _load(self) -> list[Item]:
        try:
            lines = self._path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise ExternalSetError(f"cannot read question set {self._path}: {exc}") from exc
        items: list[Item] = []
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            where = f"{self._path}:{number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ExternalSetError(f"{where}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ExternalSetError(f"{where}: each line must be an object")
            prompt = row.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ExternalSetError(f"{where}: `prompt` must be a non-empty string")
            kind = row.get("type", "integer")
            if kind not in _FORMS:
                raise ExternalSetError(f"{where}: `type` must be one of {', '.join(_FORMS)}")
            answer = row.get("answer")
            if isinstance(answer, bool) or not isinstance(answer, (str, int, float)):
                raise ExternalSetError(f"{where}: `answer` must be a string or a number")
            answer = str(answer)
            if kind == "integer" and parse_int(answer) is None:
                raise ExternalSetError(f"{where}: `answer` is not an integer")
            if kind == "number" and _parse_number(answer) is None:
                raise ExternalSetError(f"{where}: `answer` is not a number")
            items.append(
                Item(
                    family=self.name,
                    level=0,
                    ident=str(len(items)),
                    prompt=f"{prompt.strip()}\n\n{ANSWER_INSTRUCTION.format(form=_FORMS[kind])}",
                    payload={"type": kind, "answer": answer, "id": row.get("id")},
                )
            )
        if not items:
            raise ExternalSetError(f"question set {self._path} contains no items")
        return items

    def check(self, payload: Any, answer: str) -> bool:
        kind = payload["type"]
        reference = payload["answer"]
        if kind == "integer":
            return parse_int(answer) == parse_int(reference)
        if kind == "number":
            value = _parse_number(answer)
            expected = _parse_number(reference)
            return (
                value is not None
                and expected is not None
                and math.isclose(value, expected, rel_tol=1e-6, abs_tol=1e-9)
            )
        if kind == "choice":
            return answer.strip("()[]. \t").casefold() == reference.strip().casefold()
        return _normalize_text(answer) == _normalize_text(reference)
