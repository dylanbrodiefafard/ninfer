"""Item, grading, and answer-extraction contracts shared by every ladder task family."""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from typing import Any, Protocol

# The final answer is the last `ANSWER:` line of the content channel. Markdown emphasis around
# the marker and code/math delimiters around the value are tolerated because they carry no
# information about the answer itself; anything else on the line is the answer text.
_ANSWER_LINE = re.compile(r"^[\s>*_`#-]*ANSWER\s*[:：]\s*(.*?)\s*$", re.IGNORECASE | re.MULTILINE)
_WRAPPERS = "*_`$ \t"

# The reply is asked to be the answer line alone: working belongs to the reasoning channel, and
# a model that restates it in the reply pays for those tokens a second time.
ANSWER_INSTRUCTION = (
    "Reply with a single line of the form `ANSWER: <value>`, where <value> is {form}. "
    "Do not repeat your working in the reply."
)


@dataclass(frozen=True)
class Item:
    """One generated or loaded question.

    `ident` distinguishes the item within its family and level. A generated item's ident
    carries the suite seed, so jobs run with different seeds hold disjoint items instead of
    different questions under one id. `payload` is the family-private grading input; it must
    be JSON-serializable so an item can be inspected.
    """

    family: str
    level: int
    ident: str
    prompt: str
    payload: Any

    @property
    def item_id(self) -> str:
        return f"{self.family}/L{self.level}/{self.ident}"

    @property
    def digest(self) -> str:
        """Prompt identity used to refuse joining jobs whose generators disagree on an item."""
        return hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Grade:
    correct: bool
    # Normalized answer text, or None when the reply has no `ANSWER:` line (a format failure).
    parsed: str | None


class Family(Protocol):
    """A task family: an item source plus an instant offline grader.

    `check` receives the text after `ANSWER:` and must not raise on malformed model output;
    malformed means incorrect.
    """

    name: str

    def check(self, payload: Any, answer: str) -> bool: ...


class LadderFamily(Family, Protocol):
    """A procedural family whose difficulty rises without bound in `level` (level >= 1).

    `generate` must depend only on `level` and the supplied generator, never on global state, so
    an item is a pure function of (suite seed, family, level, index).
    """

    def generate(self, level: int, rng: random.Random) -> tuple[str, Any]: ...


class FixedFamily(Family, Protocol):
    """A fixed external question set. It has no difficulty ladder and no placement."""

    def items(self) -> list[Item]: ...


def make_item(family: LadderFamily, suite_seed: int, level: int, index: int) -> Item:
    prompt, payload = family.generate(level, item_rng(suite_seed, family.name, level, index))
    return Item(
        family=family.name,
        level=level,
        ident=f"{suite_seed}-{index}",
        prompt=prompt,
        payload=payload,
    )


def item_rng(suite_seed: int, family: str, level: int, index: int) -> random.Random:
    """Independent generator per item, stable across processes and Python builds."""
    material = f"{suite_seed}/{family}/{level}/{index}".encode()
    return random.Random(int.from_bytes(hashlib.sha256(material).digest()[:8], "big"))


def request_seed(suite_seed: int, item_id: str, arm_id: str) -> int:
    """Sampling seed for one trial. 31 bits keeps it valid for every OpenAI-compatible server."""
    material = f"{suite_seed}/{item_id}/{arm_id}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:4], "big") & 0x7FFFFFFF


def extract_answer(content: str) -> str | None:
    """Return the text of the last `ANSWER:` line, or None when the reply has none."""
    matches = _ANSWER_LINE.findall(content)
    if not matches:
        return None
    return matches[-1].strip(_WRAPPERS)


def grade(family: Family, item: Item, content: str) -> Grade:
    answer = extract_answer(content)
    if answer is None:
        return Grade(correct=False, parsed=None)
    return Grade(correct=family.check(item.payload, answer), parsed=answer)


def parse_int(text: str) -> int | None:
    """Parse one integer, accepting digit-group separators and a `\\boxed{}` wrapper."""
    cleaned = text.strip()
    boxed = re.fullmatch(r"\\boxed\{(.*)\}", cleaned)
    if boxed:
        cleaned = boxed.group(1)
    cleaned = re.sub(r"[,_\s]", "", cleaned)
    if not re.fullmatch(r"[+-]?\d+", cleaned):
        return None
    return int(cleaned)


def parse_int_list(text: str) -> list[int] | None:
    """Parse integers separated by spaces, commas, or semicolons; None if anything else remains."""
    tokens = [token for token in re.split(r"[\s,;]+", text.strip("()[] \t")) if token]
    if not tokens or not all(re.fullmatch(r"[+-]?\d+", token) for token in tokens):
        return None
    return [int(token) for token in tokens]
