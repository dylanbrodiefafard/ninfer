#!/usr/bin/env python3
"""Measure on all three GPUs what --prefill-step does to running replies and to arriving prompts.

  engine   the Engine tests of interrupted and cancelled prefills, with steps of 4,096 and 16,384
  sweep    one server per setting on the production command, every setting twice in mirrored order.
           With 1, 2, 4 and 8 running replies, prompts of about 14,000 tokens arrive one after
           another, each when the one before it has its first token

The sweep's table gives, for each setting and number of replies:
  total    the work done per second as a share of full speed: reply tokens over the rate of the same
           replies without prompts, plus prompt tokens over the rate of prompts without replies,
           both measured on production's setting. Its 95% interval resamples whole prompt cycles
           and does not cover differences between servers, which the two visits show
  pauses   times of at least 0.25 s in which a reply gets no text; the wait of a new reply, which
           replaces one that ended, counts too
  prompts  how many completed, and the median and longest time to their first token

Without --execute this prints the container command. `sweep` holds the TIMED-RUN mark.
"""

import http.client
import json
import random
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import NamedTuple

import deepseek_main_gate as gate
import deepseek_message_checkpoint_check as base

BUILD = Path("/build/deepseek-1214-prefill-step")
# --prefill-step and --mixed-forward-rounds; the first is production's setting.
SETTINGS = ((16384, 12), (4096, 2), (4096, 12), (4096, 25))
REPLIES = (1, 2, 4, 8)
ALONE_SECONDS = 15
WINDOW_SECONDS = 60
PROMPT_TOKENS = 14_000
PAUSE_SECONDS = 0.25
RESAMPLES = 2000
DECODED = "ninfer_engine_committed_decode_tokens_total"

base.ROOT = gate.CHECKOUT / "out/tmp-prod/deepseek-1214-prefill-step"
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

    def cycles(self):
        # The first prompt met no other prompt; its end starts the first whole cycle.
        return [
            Cycle(after[0] - before[0], after[1] - before[1], after[2])
            for before, after in zip(self.prompts, self.prompts[1:], strict=False)
        ]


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
    cycles = load.cycles()
    if len(cycles) < 3:
        raise RuntimeError(f"only {len(cycles)} prompt cycles with {replies} replies")
    return {
        "replies": replies,
        "alone": alone,
        "cycles": cycles,
        "pauses": [s for at, s in load.gaps if begin <= at <= end and s >= PAUSE_SECONDS],
        "first_tokens": [seconds for _, _, _, seconds in load.prompts],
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
    prompt_speed = rates([c for cell in production if not cell["replies"] for c in cell["cycles"]])[
        1
    ]
    rows = []
    for replies in REPLIES:
        reply_speed = statistics.mean(c["alone"] for c in production if c["replies"] == replies)
        for setting in SETTINGS:
            visits = [c for c in cells if (c["setting"], c["replies"]) == (setting, replies)]
            shares = [total_share(c["cycles"], reply_speed, prompt_speed) for c in visits]
            draw = random.Random(1)
            resampled = sorted(
                total_share(
                    [
                        cycle
                        for c in visits
                        for cycle in draw.choices(c["cycles"], k=len(c["cycles"]))
                    ],
                    reply_speed,
                    prompt_speed,
                )
                for _ in range(RESAMPLES)
            )
            cycles = [cycle for c in visits for cycle in c["cycles"]]
            pauses = [seconds for c in visits for seconds in c["pauses"]]
            waits = [seconds for c in visits for seconds in c["first_tokens"]]
            replied, prefilled = rates(cycles)
            interval = [resampled[int(share * RESAMPLES)] for share in (0.025, 0.975)]
            rows.append(
                {
                    "replies": replies,
                    "prefill_step": setting[0],
                    "rounds": setting[1],
                    "total_pct": round(100 * total_share(cycles, reply_speed, prompt_speed), 1),
                    "total_pct_interval": [round(100 * value, 1) for value in interval],
                    "total_pct_visits": [round(100 * value, 1) for value in shares],
                    "pause_average": round(statistics.mean(pauses), 2) if pauses else 0,
                    "pause_longest": round(max(pauses, default=0), 2),
                    "reply_tokens_per_second": round(replied, 1),
                    "prompt_tokens_per_second": round(prefilled),
                    "prompts": len(waits),
                    "first_token_median": round(statistics.median(waits), 2),
                    "first_token_longest": round(max(waits), 2),
                    "reply_restarts": sum(c["restarts"] for c in visits),
                }
            )
    return rows


def sweep(output):
    cells = []
    for visit, order in enumerate((SETTINGS, SETTINGS[::-1])):
        for step, rounds in order:
            argv = [
                *("nice", "-n", "-10", *base.server_argv("after")),
                *("--prefill-step", str(step), "--mixed-forward-rounds", str(rounds)),
            ]
            name = f"v{visit}-step{step}-rounds{rounds}"
            with gate.workload(argv, output / f"{name}.log") as process:
                base.wait_ready(process)
                for replies in (0, *REPLIES):
                    measured = cell(replies, f"{name}-c{replies}")
                    cells.append({"visit": visit, "setting": (step, rounds), **measured})
                    print(name, replies, "replies:", len(measured["cycles"]), "cycles", flush=True)
            # Every finished server's data stays, whatever happens to a later one.
            (output / "cells.json").write_text(json.dumps(cells) + "\n")
    rows = summarize(cells)
    for row in rows:
        print(json.dumps(row), flush=True)
    return rows, []


base.SERVED = {"sweep": sweep}

if __name__ == "__main__":
    sys.exit(base.main(__doc__))
