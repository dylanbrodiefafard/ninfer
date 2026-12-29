"""List a Mistral 5 Nano server's expert use and make a default placement from chosen intervals.

`list` prints one line per interval of an --expert-counts-history file. `combine` weights groups of
them independently of their original volume and writes a file that --expert-counts reads:

    expert_counts_history.py list history.jsonl
    expert_counts_history.py combine history.jsonl --group 60:3-10,14 --group 40:20-25 \\
        --output default.counts

Every interval counts by its columns within its group, and every group by its weight alone, however
much traffic it had. Only decode and verification counts enter, as in the server's own file: the
columns routed to each expert, or with --by uses the rounds that used it at all, which is closer to
what an expert costs. The draft head has no choice of place, and prefill follows the placement
chosen for decode; both are in the history for study. Stdlib only.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import struct
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

VERSION = 1
# The --expert-counts file (src/targets/mistral5/impl/runtime/expert_counts_file.cpp): little-endian
# U64 words, the magic "NIXCOUNT", layers, experts, top_k, then the counts by layer.
COUNTS_MAGIC = 0x544E554F4358494E
# Its limit per layer (ExpertCountsFile::kMaxCountedColumns).
MAX_COLUMNS = 1_000_000


class HistoryError(ValueError):
    """The file or the selection cannot be used."""


def decode_table(text: str) -> list[int]:
    """The counts of a table: base64 of LEB128 numbers. Raises HistoryError for another text."""
    try:
        data = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as error:
        raise HistoryError(f"broken table: {error}") from None
    counts = []
    count = shift = 0
    for byte in data:
        count |= (byte & 127) << shift
        shift += 7
        if byte < 128:
            counts.append(count)
            count = shift = 0
    return counts


@dataclass(frozen=True)
class Band:
    """The rounds of lanes[0] to lanes[1] decoding requests."""

    lanes: tuple[int, int]
    rounds: int
    columns: int
    mean_lanes: float
    routes: str
    uses: str


@dataclass(frozen=True)
class Interval:
    """One record; its tables are read with decode_table."""

    start: int
    end: int
    layers: int
    experts: int
    top_k: int
    bands: tuple[Band, ...]
    draft_columns: int
    draft_routes: str
    draft_uses: str
    prefill_tokens: int
    prefill_routes: str

    @property
    def rounds(self) -> int:
        return sum(band.rounds for band in self.bands)

    @property
    def columns(self) -> int:
        return sum(band.columns for band in self.bands)

    @property
    def mean_lanes(self) -> float:
        return sum(band.mean_lanes * band.rounds for band in self.bands) / self.rounds

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.layers, self.experts, self.top_k

    def trunk(self, table: str) -> list[list[int]]:
        """The counts of every band's `table`, "routes" or "uses", added up, by layer."""
        total = [0] * (self.layers * self.experts)
        for band in self.bands:
            counts = decode_table(getattr(band, table))
            if len(counts) != len(total):
                raise HistoryError("a table has not one count per expert")
            total = [a + b for a, b in zip(total, counts, strict=True)]
        return [total[i : i + self.experts] for i in range(0, len(total), self.experts)]


def parse_interval(record: dict) -> Interval:
    """The record as an Interval; raises KeyError, TypeError or ValueError for a broken one."""
    fields = {name: record[name] for name in Interval.__dataclass_fields__}
    bands = [{name: band[name] for name in Band.__dataclass_fields__} for band in record["bands"]]
    interval = Interval(**{**fields, "bands": tuple(Band(**band) for band in bands)})
    if min(interval.shape) <= 0 or interval.rounds <= 0:
        raise ValueError("an interval without rounds")
    return interval


def read_history(path: Path) -> tuple[list[Interval], int]:
    """The intervals in file order and the number of broken lines, which an interrupted write leaves.

    Raises HistoryError for a file that is not a history or holds counts of two models.
    """
    intervals: list[Interval] = []
    broken = 0
    with path.open("rb") as lines:
        for number, line in enumerate(lines):
            try:
                record = json.loads(line)
                kind = record["type"]
                if kind == "expert_counts":
                    intervals.append(parse_interval(record))
                    continue
            except (ValueError, KeyError, TypeError, IndexError):
                if number == 0:
                    raise HistoryError(f"{path}: not an expert counts history") from None
                broken += 1
                continue
            if kind != "session" or record.get("version") != VERSION:
                raise HistoryError(f"{path}: line {number + 1} is not of history version {VERSION}")
    if len({interval.shape for interval in intervals}) > 1:
        raise HistoryError(f"{path}: the intervals are of different models")
    return intervals, broken


def parse_group(text: str) -> tuple[float, list[int]]:
    """`WEIGHT:INTERVALS`, such as 60:3-10,14, as the weight and the interval numbers."""
    try:
        weight_text, _, selection = text.partition(":")
        weight = float(weight_text)
        numbers: list[int] = []
        for part in selection.split(","):
            first, dash, last = part.partition("-")
            numbers.extend(range(int(first), int(last if dash else first) + 1))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not WEIGHT:INTERVALS") from None
    if not 0 < weight < float("inf") or not numbers or len(set(numbers)) != len(numbers):
        raise argparse.ArgumentTypeError(
            f"{text!r} needs a positive weight and intervals, each named once"
        )
    return weight, numbers


def combine(
    intervals: list[Interval], groups: list[tuple[float, list[int]]], columns: int, table: str
) -> list[list[int]]:
    """Counts of `columns` columns per layer whose shares are the weighted mean of the groups'.

    The shares are those of `table`, "routes" or "uses".
    """
    total_weight = sum(weight for weight, _ in groups)
    layers, experts, top_k = intervals[0].shape
    mixed = [[0.0] * experts for _ in range(layers)]
    for weight, numbers in groups:
        for number in numbers:
            if not 0 <= number < len(intervals):
                raise HistoryError(f"there is no interval {number}")
        chosen = [intervals[number].trunk(table) for number in numbers]
        for layer, mixed_row in enumerate(mixed):
            rows = [counts[layer] for counts in chosen]
            scale = weight / total_weight * columns * top_k / sum(map(sum, rows))
            for expert, counts in enumerate(zip(*rows, strict=True)):
                mixed_row[expert] += scale * sum(counts)
    return [[round(count) for count in row] for row in mixed]


def write_counts(path: Path, counts: list[list[int]], top_k: int) -> None:
    """Writes a new --expert-counts file; an existing file is refused with FileExistsError."""
    words = [COUNTS_MAGIC, len(counts), len(counts[0]), top_k]
    for row in counts:
        words.extend(row)
    with path.open("xb") as out:
        out.write(struct.pack(f"<{len(words)}Q", *words))


def print_intervals(intervals: list[Interval]) -> None:
    print(
        "   no  start             minutes    columns  lanes  draft cols  prefill tokens"
        "   rounds by decoding requests"
    )
    for number, i in enumerate(intervals):
        start = datetime.fromtimestamp(i.start, UTC).astimezone().strftime("%Y-%m-%d %H:%M")
        rounds = ", ".join(f"{b.lanes[0]}-{b.lanes[1]}: {b.rounds}" for b in i.bands)
        print(
            f"{number:5}  {start}  {(i.end - i.start) / 60:7.1f} {i.columns:10} "
            f"{i.mean_lanes:6.1f} {i.draft_columns:11} {i.prefill_tokens:15}   {rounds}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    list_parser = commands.add_parser("list", help="one line per interval")
    combine_parser = commands.add_parser("combine", help="write an --expert-counts file")
    for command in (list_parser, combine_parser):
        command.add_argument("history", type=Path)
    combine_parser.add_argument(
        "--group",
        type=parse_group,
        action="append",
        required=True,
        metavar="WEIGHT:INTERVALS",
        help="interval numbers of `list`, such as 60:3-10,14; once per kind of work",
    )
    combine_parser.add_argument(
        "--columns",
        type=int,
        default=MAX_COLUMNS,
        help="columns the file stands for against the compiled counts (100,000) and the server's "
        "later traffic; at most and by default %(default)s",
    )
    combine_parser.add_argument(
        "--by",
        choices=("routes", "uses"),
        default="routes",
        help="weigh an expert by its columns, as the server does, or by the rounds that used it, "
        "scaled to the same sum; default %(default)s",
    )
    combine_parser.add_argument("--output", type=Path, required=True, help="a file to create")
    args = parser.parse_args(argv)
    try:
        intervals, broken = read_history(args.history)
        if broken:
            print(f"skipped {broken} broken line(s)", file=sys.stderr)
        if args.command == "list":
            print_intervals(intervals)
            return 0
        if not 0 < args.columns <= MAX_COLUMNS:
            raise HistoryError(f"--columns must be in 1..{MAX_COLUMNS}")
        if not intervals:
            raise HistoryError(f"{args.history}: no intervals")
        write_counts(
            args.output, combine(intervals, args.group, args.columns, args.by), intervals[0].top_k
        )
    except (HistoryError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
