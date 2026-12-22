#!/usr/bin/env python3
"""Apply the stop rule of the overlap probe to a results folder: report.py RESULTS.

Fixed before the run. Score of a run together = prefill chunks/s over those alone + decode rounds/s
over those alone; taking turns gives 1. Call ratio = mean time of a decode call together over alone.
A stream mode (normal or high decode priority) passes on a card if, at 5 and at 13 columns, the mean
score is at least 1.05, the call ratio at most 3, and neither side blocks the other. The R9700s need
one mode that passes on both cards, the 5090 one that passes on it. Way B stops if complete results
show that either has none; missing results give no verdict.
"""

import re
import statistics
import sys
from pathlib import Path

MIN_SCORE, MAX_CALL_RATIO = 1.05, 3.0
WIDTHS, MODES = (5, 13), ("normal", "high")
REQUESTS = {5: 1, 13: 4}


def read(path: Path) -> tuple[dict, dict, bool]:
    runs: dict = {}
    independent: dict = {}
    text = path.read_text() if path.exists() else ""
    for line in text.splitlines():
        values = dict(re.findall(r"(\w+)=(\S+)", line))
        if line.startswith("run "):
            key = (line.split()[1], int(values["columns"]))
            runs.setdefault(key, []).append({k: float(v) for k, v in values.items()})
        elif line.startswith("independent "):
            independent[values["mode"], values["waiting"]] = values["ok"] == "1"
    return runs, independent, text.rstrip().endswith("DONE")


def mean(rows: list, key: str) -> float:
    return statistics.fmean(row[key] for row in rows)


def card_modes(folder: Path, card: str) -> set | None:
    runs, independent, complete = read(folder / f"{card}.log")
    print(f"\n{card}{'' if complete else ': INCOMPLETE'}")
    for (mode, waiting), ok in independent.items():
        if not ok:
            print(f"  {mode}: the other side stands still while {waiting} waits (shared queue)")
    passed = set(MODES)
    for mode in MODES:
        if not all(independent.get((mode, w), False) for w in ("prefill", "decode")):
            passed.discard(mode)
        for t in WIDTHS:
            together = runs.get((f"together-{mode}", t), [])
            prefill = runs.get(("prefill-alone", t), [])
            decode = runs.get((f"decode-alone-{mode}", t), [])
            if not (together and prefill and decode):
                print(f"  {mode:6} {t:2} columns: no data")
                passed.discard(mode)
                continue
            p, d = mean(prefill, "prefill_per_s"), mean(decode, "decode_per_s")
            scores = [r["prefill_per_s"] / p + r["decode_per_s"] / d for r in together]
            ratio = mean(together, "call_mean_us") / mean(decode, "call_mean_us")
            ok = statistics.fmean(scores) >= MIN_SCORE and ratio <= MAX_CALL_RATIO
            if not ok:
                passed.discard(mode)
            print(
                f"  {mode:6} {t:2} columns ({REQUESTS[t]} req): score {statistics.fmean(scores):.3f}"
                f" ({min(scores):.3f}..{max(scores):.3f}), prefill kept"
                f" {mean(together, 'prefill_per_s') / p:.3f}, decode kept"
                f" {mean(together, 'decode_per_s') / d:.3f}, call x{ratio:.2f}"
                f" (p95 {mean(decode, 'call_p95_us'):.0f} -> {mean(together, 'call_p95_us'):.0f} us)"
                f" {'pass' if ok else 'FAIL'}"
            )
    for t in WIDTHS:
        alone = runs.get(("decode-alone-normal", t), [])
        if alone:
            print(
                f"  alone, {t} columns: {1000 / mean(alone, 'decode_per_s'):.1f} ms per round,"
                f" of which calls {40 * mean(alone, 'call_mean_us') / 1000:.1f} ms"
            )
    alone = [r for t in WIDTHS for r in runs.get(("prefill-alone", t), [])]
    if alone:
        print(f"  alone, prefill: {1000 / mean(alone, 'prefill_per_s'):.0f} ms per chunk")
    return passed if complete else None


def main() -> None:
    folder = Path(sys.argv[1])
    modes = {card: card_modes(folder, card) for card in ("hot", "cold", "5090")}
    missing = [card for card, passed in modes.items() if passed is None]
    # An incomplete card may still pass in any mode.
    hot, cold, primary = (set(MODES) if m is None else m for m in modes.values())
    r9700 = hot & cold
    print("\nExpected alone (plan, calculated): R9700 calls 7.1 ms at 1 request, 14.3 at 4;")
    print("5090 outside the experts 6.5 and 9.7 ms, with drafting, which this probe leaves out;")
    print("a 4,096-token prefill step about 1,060 ms including its Engram gathering and tail.")
    for card, passed in modes.items():
        print(f"{card}: {'incomplete' if passed is None else sorted(passed) or 'no mode passes'}")
    if not r9700 or not primary:
        print("VERDICT: STOP way B")
    elif missing:
        print(f"NO VERDICT: {', '.join(missing)} incomplete")
    else:
        print("VERDICT: CONTINUE with way B")


if __name__ == "__main__":
    main()
