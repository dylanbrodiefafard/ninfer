#!/usr/bin/env python3
"""Apply the rule of the overlap probe to a results folder: report.py RESULTS.

The rule is in RUN.md and was fixed before the run. Score of a run together = prefill chunks/s over
those alone + decode rounds/s over those alone; taking turns gives 1. Call ratio = mean time of a
decode call together over alone. A setting is the priority of the decode streams.
"""

import re
import statistics
import sys
from pathlib import Path
from typing import NamedTuple

MIN_SCORE, MAX_CALL_RATIO = 1.05, 3.0
WIDTHS, MODES = (5, 13), ("normal", "high")
KINDS = {"R9700s": ("hot", "cold"), "5090": ("5090",)}

# The server today, from the scheduler model of plans/deepseek-1214-speed-after-b.md: requests,
# tokens/s of all replies together without prefill, and tokens per round and reply.
SERVED = {5: (1, 187.0, 2.85), 13: (4, 350.0, 2.55)}
STEP_TOKENS, STEP_MS, STEP_ROUNDS = 16384, 4 * 1064.0, 12
# The last 128 prompt tokens and the first sample, which stay alone in way B.
TAIL_MS = 45.0
LAYERS = 40


class Cell(NamedTuple):
    """One setting at one decode size on one card."""

    score: float
    ratio: float
    round_ms: tuple[float, float]  # alone, together
    chunk_ms: tuple[float, float]
    call_us: float  # mean, alone
    call_p95_us: float  # together


Cells = dict[tuple[str, int], Cell]


def mean(rows: list, key: str) -> float:
    return statistics.fmean(row[key] for row in rows)


def read_card(folder: Path, card: str) -> Cells | None:
    """Print a card's results; its cells without those of blocking settings, None if incomplete."""
    path = folder / f"{card}.log"
    text = path.read_text() if path.exists() else ""
    runs: dict = {}
    independent: dict = {}
    for line in text.splitlines():
        values = dict(re.findall(r"(\w+)=(\S+)", line))
        if line.startswith("run "):
            key = (line.split()[1], int(values["columns"]))
            runs.setdefault(key, []).append({k: float(v) for k, v in values.items()})
        elif line.startswith("independent "):
            independent[values["mode"], values["waiting"]] = values["ok"] == "1"
    complete = text.rstrip().endswith("DONE") and len(independent) == 4
    print(f"\n{card}{'' if complete else ': INCOMPLETE'}")
    cells: Cells = {}
    for mode in MODES:
        blocked = [w for w in ("prefill", "decode") if independent.get((mode, w)) is False]
        for waiting in blocked:
            print(f"  {mode}: the other side stands still while {waiting} waits (shared queue)")
        for t in WIDTHS:
            together = runs.get((f"together-{mode}", t), [])
            prefill = runs.get(("prefill-alone", t), [])
            decode = runs.get((f"decode-alone-{mode}", t), [])
            if blocked:
                continue
            if not (together and prefill and decode):
                print(f"  {mode:6} {t:2} columns: no data")
                complete = False
                continue
            p, d = mean(prefill, "prefill_per_s"), mean(decode, "decode_per_s")
            p2, d2 = mean(together, "prefill_per_s"), mean(together, "decode_per_s")
            scores = [r["prefill_per_s"] / p + r["decode_per_s"] / d for r in together]
            cell = Cell(
                score=statistics.fmean(scores),
                ratio=mean(together, "call_mean_us") / mean(decode, "call_mean_us"),
                round_ms=(1e3 / d, 1e3 / d2 if d2 else float("inf")),
                chunk_ms=(1e3 / p, 1e3 / p2 if p2 else float("inf")),
                call_us=mean(decode, "call_mean_us"),
                call_p95_us=mean(together, "call_p95_us"),
            )
            cells[mode, t] = cell
            print(
                f"  {mode:6} {t:2} columns ({SERVED[t][0]} req): score {cell.score:.3f}"
                f" ({min(scores):.3f}..{max(scores):.3f}), prefill kept {p2 / p:.3f},"
                f" decode kept {d2 / d:.3f}, call x{cell.ratio:.2f}"
                f" (p95 {mean(decode, 'call_p95_us'):.0f} -> {cell.call_p95_us:.0f} us)"
            )
    for t in WIDTHS:
        alone = runs.get(("decode-alone-normal", t), [])
        if alone:
            print(
                f"  alone, {t} columns: {1000 / mean(alone, 'decode_per_s'):.1f} ms per round,"
                f" of which calls {LAYERS * mean(alone, 'call_mean_us') / 1000:.1f} ms"
            )
    alone = [r for t in WIDTHS for r in runs.get(("prefill-alone", t), [])]
    if alone:
        print(f"  alone, prefill: {1000 / mean(alone, 'prefill_per_s'):.0f} ms per chunk")
    return cells if complete else None


def good(cells: Cells, mode: str, t: int) -> bool:
    return (mode, t) in cells and cells[mode, t].score >= MIN_SCORE


def choose(cards: list[Cells]) -> tuple[str, bool] | None:
    """The setting for a kind of card with a good score everywhere, and whether calls are slow.

    A setting without slow calls comes first, then the higher mean score.
    """
    options = []
    for mode in MODES:
        if all(good(cells, mode, t) for cells in cards for t in WIDTHS):
            used = [cells[mode, t] for cells in cards for t in WIDTHS]
            slow = any(cell.ratio > MAX_CALL_RATIO for cell in used)
            options.append((not slow, statistics.fmean(cell.score for cell in used), mode))
    if not options:
        return None
    best = max(options)
    return best[2], not best[0]


def print_meaning(cards: dict[str, Cells], modes: dict[str, str]) -> None:
    """What a running reply gets beside a prefill: the delays of both kinds of card added.

    Delays on different cards can overlap, which makes the sum too slow; each card was measured
    with undisturbed answers of the others, which makes it too fast.
    """
    print("\nA running answer beside a prefill, estimated for the settings", modes)
    for t in WIDTHS:
        requests, total, per_round = SERVED[t]
        served_ms = 1e3 * requests * per_round / total
        round_ms, worst_ms, chunk = served_ms, served_ms + TAIL_MS, 1.0
        for kind, names in KINDS.items():
            cells = [cards[name][modes[kind], t] for name in names]
            round_ms += max(c.round_ms[1] - c.round_ms[0] for c in cells)
            worst_ms += max(LAYERS * (c.call_p95_us - c.call_us) / 1e3 for c in cells)
            chunk += max(c.chunk_ms[1] / c.chunk_ms[0] - 1 for c in cells)
        today_ms = STEP_MS + STEP_ROUNDS * served_ms
        combined = served_ms / round_ms + 1 / chunk
        if combined < 1:
            print(
                f"  WARNING, {requests} req: with both kinds of card the estimate is below 1, less"
                " total work than taking turns"
            )
        print(
            f"  {requests} request{'s' if requests > 1 else ''}, tokens/s per answer:"
            f" {1e3 * per_round / round_ms:.0f} beside the prefill,"
            f" {1e3 * STEP_ROUNDS * per_round / today_ms:.0f} today on average over a step and its"
            f" {STEP_ROUNDS} rounds, {total / requests:.0f} without prefill\n"
            f"    prompt tokens/s: {1e3 * STEP_TOKENS / STEP_MS / chunk:.0f} beside decode,"
            f" {1e3 * STEP_TOKENS / today_ms:.0f} today\n"
            f"    pause between tokens: {round_ms:.0f} ms on average; longest not measured, about"
            f" {max(worst_ms, round_ms + TAIL_MS):.0f} ms if all {LAYERS} layers are as slow as"
            f" their slowest 5%; today {STEP_MS:.0f} ms\n"
            f"    both kinds of card together: score about {combined:.2f}"
            " (rough estimate, not a bound and not part of the rule)"
        )


def main() -> None:
    folder = Path(sys.argv[1])
    cards = {name: read_card(folder, name) for names in KINDS.values() for name in names}
    print("\nExpected alone (plan, calculated): R9700 calls 7.1 ms at 1 request, 14.3 at 4;")
    print("5090 outside the experts 6.5 and 9.7 ms, with drafting, which this probe leaves out;")
    print("a 4,096-token prefill step about 1,060 ms including its Engram gathering and tail.\n")
    complete = {name: cells for name, cells in cards.items() if cells is not None}
    hopeless = [
        name
        for name, cells in complete.items()
        if not any(good(cells, mode, t) for mode in MODES for t in WIDTHS)
    ]
    if hopeless:
        reason = "no setting reaches the score, or all settings block"
        print(f"VERDICT: STOP way B ({', '.join(hopeless)}: {reason})")
        return
    if len(complete) < len(cards):
        print(f"NO VERDICT: {', '.join(n for n in cards if n not in complete)} incomplete")
        return
    chosen = {kind: choose([complete[n] for n in names]) for kind, names in KINDS.items()}
    unclear = [kind for kind, choice in chosen.items() if choice is None]
    if unclear:
        print(
            f"VERDICT: UNCLEAR ({', '.join(unclear)}: a good score, but no setting has it at both"
            " decode sizes on every card)"
        )
        return
    choices = {kind: choice for kind, choice in chosen.items() if choice is not None}
    slow = any(is_slow for _, is_slow in choices.values())
    print("VERDICT: PASS, SLOW DECODE" if slow else "VERDICT: PASS")
    print_meaning(complete, {kind: mode for kind, (mode, _) in choices.items()})


if __name__ == "__main__":
    main()
