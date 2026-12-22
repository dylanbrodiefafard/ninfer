#!/usr/bin/env python3
"""Measure on all three GPUs what --prefill-step does to running replies and to arriving prompts.

  engine   the Engine tests of interrupted and cancelled prefills, with steps of 4,096 and 16,384
  sweep    one server per setting on the production command, every setting twice in mirrored order.
           With 1, 2, 4 and 8 running replies, prompts of about 14,000 tokens arrive one after
           another, each when the one before it has its first token

The sweep's table gives, for each setting and number of replies:
  total    the work done per second as a share of full speed: reply tokens over the rate of the same
           number of replies without prompts (all visits, where the setting has no effect), plus
           prompt tokens over the rate of prompts without replies (production's setting). It can
           exceed 100%, since prompts and replies overlap on the GPUs. Its 95%
           interval resamples whole prompt cycles and the reply rates. It does not cover
           differences between servers, which the two visits show, nor that replies are measured
           alone at their start and beside prompts later in their text, where drafts may be
           accepted at another rate. So differences of a few points decide nothing
  pauses   times of at least 0.25 s in which a reply gets no text; the wait of a new reply, which
           replaces one that ended, counts too
  prompts  how many completed, and the median and longest time to their first token

`total` says how much work gets done, not who gets it: read it together with the replies' tokens per
second, their longest pause and the prompts' median time to the first token.

Without --execute this prints the container command. `sweep` holds the TIMED-RUN mark.
"""

import http.client
import json
import os
import random
import statistics
import sys
import threading
import time
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import deepseek_main_gate as gate
import deepseek_message_checkpoint_check as base

BUILD = Path("/build/deepseek-1214-anon-mailbox")
# --prefill-step and --mixed-forward-rounds; the first is production's setting.
SETTINGS = ((16384, 12), (4096, 2), (4096, 12), (4096, 25))
REPLIES = (1, 2, 4, 8)
ALONE_SECONDS = 15
WINDOW_SECONDS = 60
PROMPT_TOKENS = 14_000
PAUSE_SECONDS = 0.25
RESAMPLES = 2000
# Fewer whole cycles in a visit give no usable rate.
MINIMUM_CYCLES = 3
# A total this close to production's, with an overlapping interval, or with visits that do not both
# lie on the same side of both production visits, is undecided.
UNDECIDED_POINTS = 3
DECODED = "ninfer_engine_committed_decode_tokens_total"

base.ROOT = gate.CHECKOUT / "out/tmp-prod/deepseek-1214-anon-mailbox-prefill-step"
base.BUILDS = {"after": BUILD}
base.NAME = "ninfer-deepseek-prefill-step"
base.MINUTES = {"engine": (12, 30), "sweep": (68, 110)}
base.TESTS = {"engine": [gate.ENGINE_TEST, "--prefill", "--prefill-mode", "replay"]}
base.ENTRY = base.codec.ENTRY.replace("deepseek_codec_gate.py", Path(__file__).name)


class Cycle(NamedTuple):
    """The time from one prompt's first token to the next one's, and the tokens done in it."""

    seconds: float
    replied: float
    prefilled: int


def decoded():
    connection = http.client.HTTPConnection("127.0.0.1", base.PORT, timeout=30)
    connection.request("GET", "/metrics")
    text = connection.getresponse().read().decode()
    connection.close()
    for line in text.splitlines():
        if line.startswith(DECODED + " "):
            return float(line.split()[1])
    raise RuntimeError(f"/metrics has no {DECODED}")


class Load:
    """Running replies and one prompt at a time."""

    def __init__(self, tag):
        self.tag = tag
        self.stop = threading.Event()
        self.gaps = []  # (end, seconds) between two pieces of text of one reply slot
        self.restarts = 0
        self.prompts = []  # (time of the first token, reply tokens so far, tokens, seconds to it)
        self.errors = []
        self.started = threading.Semaphore(0)

    def reply(self, index):
        last = None
        serial = 0
        while not self.stop.is_set():
            text = f"[{self.tag}-{index}-{serial}] Write a very long, detailed story about a lighthouse."
            value = base.body([base.message("user", text)], tokens=16384)
            connection, response = base.post(value | {"stream": True, "temperature": 1.0})
            for line in response:
                if not line.startswith(b"data: {"):
                    continue
                now = time.monotonic()
                if last is None:
                    self.started.release()
                else:
                    self.gaps.append((now, now - last))
                last = now
                if self.stop.is_set():
                    break
            else:
                self.restarts += 1
            response.close()
            connection.close()
            serial += 1

    def prompt_loop(self):
        serial = 0
        while not self.stop.is_set():
            text = base.log_text(PROMPT_TOKENS, f"{self.tag}-p{serial}")
            row = base.measure(base.body([base.message("user", text + "\nSummarise.")], tokens=1))
            tokens = row["prompt"] - row["cached"]
            self.prompts.append((time.monotonic(), decoded(), tokens, row["first_token_seconds"]))
            serial += 1

    def guard(self, work, *args):
        try:
            work(*args)
        except (OSError, RuntimeError, ValueError, http.client.HTTPException) as error:
            if not self.stop.is_set():
                self.errors.append(repr(error))
                self.started.release()

    def cycles(self, end):
        """The whole cycles until `end`, when the replies stop."""
        # The first prompt met no other prompt; its first token starts the first whole cycle.
        prompts = self.completed(end)
        return [
            Cycle(after[0] - before[0], after[1] - before[1], after[2])
            for before, after in pairwise(prompts)
        ]

    def completed(self, end):
        return [prompt for prompt in self.prompts if prompt[0] <= end]


def cell(replies, tag):
    """Run `replies` replies alone and then beside prompts; none runs the prompts alone."""
    load = Load(tag)
    threads = [threading.Thread(target=load.guard, args=(load.reply, n)) for n in range(replies)]
    for thread in threads:
        thread.start()
    for _ in range(replies):
        if not load.started.acquire(timeout=60):
            raise RuntimeError("a reply did not start")
    alone = None
    if replies:
        begin, before = time.monotonic(), decoded()
        time.sleep(ALONE_SECONDS)
        alone = (decoded() - before) / (time.monotonic() - begin)
    begin = time.monotonic()
    threads.append(threading.Thread(target=load.guard, args=(load.prompt_loop,)))
    threads[-1].start()
    time.sleep(WINDOW_SECONDS if replies else WINDOW_SECONDS / 2)
    end = time.monotonic()
    load.stop.set()
    for thread in threads:
        thread.join(timeout=120)
    if load.errors:
        raise RuntimeError(load.errors[0])
    return {
        "replies": replies,
        "alone": alone,
        "cycles": load.cycles(end),
        "pauses": [s for at, s in load.gaps if begin <= at <= end and s >= PAUSE_SECONDS],
        "first_tokens": [seconds for _, _, _, seconds in load.completed(end)],
        "restarts": load.restarts,
    }


def rates(cycles):
    seconds = sum(cycle.seconds for cycle in cycles)
    return (
        sum(cycle.replied for cycle in cycles) / seconds,
        sum(cycle.prefilled for cycle in cycles) / seconds,
    )


def total_share(cycles, reply_speed, prompt_speed):
    replied, prefilled = rates(cycles)
    return replied / reply_speed + prefilled / prompt_speed


def summarize(cells):
    """One row per setting and number of replies, over both visits."""
    production = [cell for cell in cells if cell["setting"] == SETTINGS[0]]
    prompts_only = [c for cell in production if not cell["replies"] for c in cell["cycles"]]
    prompt_speed = rates(prompts_only)[1]
    rows = []
    for replies in REPLIES:
        alone = [c["alone"] for c in cells if c["replies"] == replies]
        reply_speed = statistics.mean(alone)
        for setting in SETTINGS:
            visits = [c for c in cells if (c["setting"], c["replies"]) == (setting, replies)]
            row = {"replies": replies, "prefill_step": setting[0], "rounds": setting[1]}
            rows.append(row)
            if len(visits) < 2 or min(len(c["cycles"]) for c in visits) < MINIMUM_CYCLES:
                row["problem"] = "too few prompts"
                continue
            shares = [total_share(c["cycles"], reply_speed, prompt_speed) for c in visits]
            draw = random.Random(1)
            resampled = sorted(
                total_share(
                    [
                        cycle
                        for c in visits
                        for cycle in draw.choices(c["cycles"], k=len(c["cycles"]))
                    ],
                    statistics.mean(draw.choices(alone, k=len(alone))),
                    prompt_speed,
                )
                for _ in range(RESAMPLES)
            )
            cycles = [cycle for c in visits for cycle in c["cycles"]]
            pauses = [seconds for c in visits for seconds in c["pauses"]]
            waits = [seconds for c in visits for seconds in c["first_tokens"]]
            replied, prefilled = rates(cycles)
            interval = [resampled[int(share * RESAMPLES)] for share in (0.025, 0.975)]
            row |= {
                "total_pct": round(100 * total_share(cycles, reply_speed, prompt_speed), 1),
                "total_pct_interval": [round(100 * value, 1) for value in interval],
                "total_pct_visits": [round(100 * value, 1) for value in shares],
                "pause_average": round(statistics.mean(pauses), 2) if pauses else 0,
                "pause_longest": round(max(pauses, default=0), 2),
                "each_reply": round(replied / replies, 1),
                "each_reply_alone": round(reply_speed / replies, 1),
                "prompt_tokens_per_second": round(prefilled),
                "prompts": len(waits),
                "first_token_median": round(statistics.median(waits), 2),
                "first_token_longest": round(max(waits), 2),
                "reply_restarts": sum(c["restarts"] for c in visits),
            }
            today = next(other for other in rows if other["replies"] == replies)
            if row is today:
                continue
            if "problem" in today:
                row["mark"] = "no comparison"
                continue
            apart = all(
                min(row[key]) > max(today[key]) or max(row[key]) < min(today[key])
                for key in ("total_pct_interval", "total_pct_visits")
            )
            if not apart or abs(row["total_pct"] - today["total_pct"]) < UNDECIDED_POINTS:
                row["mark"] = "undecided"
    return rows


def span(values, unit):
    low, high = min(values), max(values)
    return f"{low} {unit}" if low == high else f"{low} to {high} {unit}"


def pause(seconds):
    return f"{seconds} s" if seconds else f"under {PAUSE_SECONDS} s"


def table(rows):
    """The rows side by side for each number of replies, then one sentence per setting."""
    lines = [
        (
            "| Replies | Step, rounds | Total (95%) | Each reply, tokens/s (alone) | "
            "Longest pause seen, average | First token, median |"
        ),
        "|---:|---|---|---:|---:|---:|",
    ]
    for row in rows:
        start = f"| {row['replies']} | {row['prefill_step']}, {row['rounds']} | "
        if "problem" in row:
            lines.append(f"{start}{row['problem']} | | | |")
            continue
        low, high = row["total_pct_interval"]
        mark = f", {row['mark']}" if "mark" in row else ""
        lines.append(
            f"{start}{row['total_pct']}% ({low} to {high}){mark} | "
            f"{row['each_reply']} ({row['each_reply_alone']}) | "
            f"{pause(row['pause_longest'])}, {pause(row['pause_average'])} | "
            f"{row['first_token_median']} s |"
        )
    lines += [
        "",
        (
            '"Undecided": the total is not clearly different from the production setting, listed '
            'first. Pauses and speeds can still differ. "No comparison": production had too few '
            "prompts."
        ),
        "",
        (
            f"Measured with prompts of about {PROMPT_TOKENS:,} tokens, one after another; several "
            "at once wait longer. The ranges run over the numbers of running answers."
        ),
        "",
    ]
    for step, rounds in SETTINGS:
        good = [
            row
            for row in rows
            if (row["prefill_step"], row["rounds"]) == (step, rounds) and "problem" not in row
        ]
        if not good:
            continue
        answers = ", ".join(str(row["replies"]) for row in good)
        longest = [row["pause_longest"] for row in good]
        seen = span(longest, "s") if min(longest) else f"{pause(0)} to {pause(max(longest))}"
        if not max(longest):
            seen = pause(0)
        lines.append(
            f"- {step}, {rounds}: with {answers} running answers, the longest pause seen in an "
            f"answer was {seen}, and each answer wrote "
            f"{span([row['each_reply'] for row in good], 'tokens/s')}. A new prompt typically "
            f"started its reply after {span([row['first_token_median'] for row in good], 's')}."
        )
    return "\n".join(lines)


def sweep(output):
    cells = []
    for visit, order in enumerate((SETTINGS, SETTINGS[::-1])):
        for step, rounds in order:
            argv = [
                *("nice", "-n", "-10", *base.server_argv("after")),
                *("--prefill-step", str(step), "--mixed-forward-rounds", str(rounds)),
            ]
            name = f"v{visit}-step{step}-rounds{rounds}"
            env = base.codec.rocr_environment(argv, os.environ)
            with gate.workload(argv, output / f"{name}.log", env=env) as process:
                base.wait_ready(process)
                for replies in (0, *REPLIES):
                    measured = cell(replies, f"{name}-c{replies}")
                    cells.append({"visit": visit, "setting": (step, rounds), **measured})
                    print(name, replies, "replies:", len(measured["cycles"]), "cycles", flush=True)
            # Every finished server's data stays, whatever happens to a later one.
            (output / "cells.json").write_text(json.dumps(cells) + "\n")
    rows = summarize(cells)
    (output / "table.md").write_text(table(rows) + "\n")
    print(table(rows), flush=True)
    problems = [
        f"{row['prefill_step']}, {row['rounds']} with {row['replies']} replies: {row['problem']}"
        for row in rows
        if "problem" in row
    ]
    return rows, problems


base.SERVED = {"sweep": sweep}

if __name__ == "__main__":
    sys.exit(base.main(__doc__))
