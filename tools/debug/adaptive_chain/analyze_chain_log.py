#!/usr/bin/env python3
"""Summarize the adaptive chain controller's numeric speculation log (schema 2).

Reads the JSONL a qwen4-35b-a3b or mistral5-nano Engine writes with --speculation-log
(src/runtime/generation/chain_log.h) and reports, per session: published tokens per second of
round service time by compact batch size and arm, the share of rounds and time each decision role
took (exploration overhead), expected versus published tokens of completely observed walks by
arm, and the join and drop checks a qualification run must pass. Stdlib only; run with
python3 -I.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA_VERSION = 2
# Roles that spend rounds on measurement rather than on the best-known arm.
EXPLORATION_ROLES = ("anchor", "learn", "challenge", "audit", "confirm", "reference", "acceptance")


@dataclass
class Cell:
    rounds: int = 0
    seconds: float = 0.0
    published: int = 0

    def add(self, seconds: float, published: int) -> None:
        self.rounds += 1
        self.seconds += seconds
        self.published += published

    def rate(self) -> float:
        return self.published / self.seconds if self.seconds > 0 else 0.0


@dataclass
class Calibration:
    walks: int = 0
    predicted: float = 0.0
    published: int = 0


@dataclass
class Session:
    start: dict | None = None
    batches: int = 0
    rows: int = 0
    unjoined_rows: int = 0
    discarded: int = 0
    excluded: int = 0
    incomplete_rows: int = 0
    invalid_masks: int = 0
    # Batches in which no row had room to draft (compulsory K0), and any that still drafted.
    roomless: int = 0
    roomless_drafting: int = 0
    requests: collections.Counter = field(default_factory=collections.Counter)
    drops: int = 0
    gaps: int = 0
    cells: dict = field(default_factory=lambda: collections.defaultdict(Cell))
    roles: dict = field(default_factory=lambda: collections.defaultdict(Cell))
    calibration: dict = field(default_factory=lambda: collections.defaultdict(Calibration))
    total: Cell = field(default_factory=Cell)


def records(paths: list[Path]):
    """Yields each parsed line; a torn or non-object line yields a gap."""
    for path in paths:
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    yield {"type": "gap"}
                    continue
                yield value if isinstance(value, dict) and "type" in value else {"type": "gap"}


def analyze(paths: list[Path]) -> list[Session]:
    sessions: list[Session] = []
    current: Session | None = None
    batch: dict | None = None
    published = 0
    max_cap = 0

    def close_batch() -> None:
        nonlocal batch, published, max_cap
        if batch is None or current is None:
            return
        if max_cap == 0:
            current.roomless += 1
            current.roomless_drafting += batch["arm"] != 0
        seconds = float(batch["seconds"])
        key = (batch["c"], batch["selection"], batch["arm"])
        current.cells[key].add(seconds, published)
        current.total.add(seconds, published)
        if batch["selection"] == "adaptive":
            current.roles[batch["role"]].add(seconds, published)
            current.excluded += batch["role"] == "excluded"
        current.discarded += bool(batch["discarded"])
        batch = None
        published = 0
        max_cap = 0

    for record in records(paths):
        kind = record["type"]
        if kind == "session":
            close_batch()
            if record.get("version") != SCHEMA_VERSION:
                raise ValueError(f"unsupported speculation log schema {record.get('version')}")
            current = Session()
            sessions.append(current)
            continue
        if current is None:
            raise ValueError("a record precedes the session header")
        if kind == "gap":
            current.gaps += 1
        elif kind == "start":
            current.start = record
        elif kind == "batch":
            close_batch()
            batch = record
            current.batches += 1
        elif kind == "row":
            current.rows += 1
            if batch is None or record["batch"] != batch["batch"]:
                current.unjoined_rows += 1
                continue
            published += record["published"]
            max_cap = max(max_cap, record["cap"])
            current.invalid_masks += not record["mask_valid"]
            if record["published"] > 0 and not record["complete"]:
                current.incomplete_rows += 1
            if record["complete"] and batch["selection"] != "fixed":
                cal = current.calibration[batch["arm"]]
                cal.walks += 1
                cal.predicted += record["predicted"]
                cal.published += record["published"]
        elif kind == "request":
            current.requests[record["outcome"]] += 1
        elif kind == "drops":
            current.drops = record["count"]
    close_batch()
    return sessions


def report(sessions: list[Session], out=sys.stdout) -> None:
    for index, session in enumerate(sessions):
        start = session.start or {}
        print(
            f"session {index}: backend={start.get('backend', '?')} "
            f"selection={start.get('selection', '?')} ceiling={start.get('ceiling', '?')} "
            f"lanes={start.get('lanes', '?')} context={start.get('context_tokens', '?')}",
            file=out,
        )
        print(
            f"  batches={session.batches} rows={session.rows} requests={dict(session.requests)} "
            f"drops={session.drops} gaps={session.gaps} unjoined_rows={session.unjoined_rows} "
            f"discarded={session.discarded} excluded={session.excluded} "
            f"incomplete_rows={session.incomplete_rows} invalid_masks={session.invalid_masks} "
            f"roomless={session.roomless} roomless_drafting={session.roomless_drafting}",
            file=out,
        )
        print(
            f"  total: {session.total.published} tokens in {session.total.seconds:.3f} s "
            f"= {session.total.rate():.1f} tok/s over {session.total.rounds} rounds",
            file=out,
        )
        print("  c  selection  arm  rounds  share   ms/round  tok/round  tok/s", file=out)
        for (c, selection, arm), cell in sorted(session.cells.items()):
            share = cell.rounds / session.total.rounds if session.total.rounds else 0.0
            print(
                f"  {c:>2} {selection:>9} {arm:>4} {cell.rounds:>7} {share:6.1%} "
                f"{1e3 * cell.seconds / cell.rounds:10.3f} {cell.published / cell.rounds:10.3f} "
                f"{cell.rate():7.1f}",
                file=out,
            )
        if session.roles:
            rounds = sum(cell.rounds for cell in session.roles.values())
            seconds = sum(cell.seconds for cell in session.roles.values())
            explore = [session.roles[role] for role in EXPLORATION_ROLES if role in session.roles]
            print(
                f"  exploration: {sum(c.rounds for c in explore) / rounds:.1%} of adaptive rounds, "
                f"{sum(c.seconds for c in explore) / seconds:.1%} of their time",
                file=out,
            )
            for role, cell in sorted(session.roles.items(), key=lambda item: -item[1].seconds):
                print(
                    f"    {role:>11}: {cell.rounds:>7} rounds {cell.seconds / seconds:6.1%} time "
                    f"{cell.rate():7.1f} tok/s",
                    file=out,
                )
        if session.calibration:
            print("  complete walks: arm walks predicted published", file=out)
            for arm, cal in sorted(session.calibration.items()):
                print(
                    f"    {arm:>3} {cal.walks:>7} {cal.predicted / cal.walks:9.3f} "
                    f"{cal.published / cal.walks:9.3f}",
                    file=out,
                )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logs", nargs="+", type=Path, help="speculation log files, in order")
    args = parser.parse_args()
    report(analyze(args.logs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
