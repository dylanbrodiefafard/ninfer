"""Ladder task families: difficulty-indexed procedural items with instant offline grading."""

from __future__ import annotations

from .base import (
    Family,
    FixedFamily,
    Grade,
    Item,
    LadderFamily,
    extract_answer,
    grade,
    make_item,
    request_seed,
)
from .external import ExternalFamily, ExternalSetError
from .hampath import HamPathFamily
from .mult import MultFamily
from .sat import SatFamily
from .subset import SubsetFamily
from .trace import TraceFamily

# The two precision families punish a single wrong token anywhere in a long exact chain; the
# three search families reward abandoning a dead end and trying something else. A sampler
# setting has to do well on both to score well overall.
LADDER_FAMILIES: dict[str, LadderFamily] = {
    family.name: family
    for family in (TraceFamily(), MultFamily(), HamPathFamily(), SubsetFamily(), SatFamily())
}

__all__ = [
    "LADDER_FAMILIES",
    "ExternalFamily",
    "ExternalSetError",
    "Family",
    "FixedFamily",
    "Grade",
    "Item",
    "LadderFamily",
    "extract_answer",
    "grade",
    "make_item",
    "request_seed",
]
