#!/usr/bin/env python3
"""Measure on all three GPUs what --prefill-step does to running replies and to arriving prompts.

  engine   the Engine test of interrupted prefills: replies with steps of 4,096 and 16,384 tokens
  sweep    one server per setting on the production command. For 1, 2, 4 and 8 running replies,
           prompts of about 14,000 tokens arrive one after another, each when the one before it has
           its first token. The table gives the replies' rate and longest pauses, the prompts' rate
           and the time to their first token

Without --execute this prints the container command. `sweep` holds the TIMED-RUN mark.
"""

import http.client
import json
import statistics
import sys
import threading
import time
from pathlib import Path

import deepseek_main_gate as gate
import deepseek_message_checkpoint_check as base

BUILD = Path("/build/deepseek-1214-prefill-step")
# --prefill-step and --mixed-forward-rounds; the first is production's setting.
SETTINGS = ((16384, 12), (4096, 2), (4096, 12), (4096, 25), (4096, 50))
REPLIES = (1, 2, 4, 8)
WINDOW_SECONDS = 40
PROMPT_TOKENS = 14_000
# The server's counters of appended prompt tokens and published reply tokens.
PREFILLED = "ninfer_engine_computed_prefill_tokens_total"
DECODED = "ninfer_engine_committed_decode_tokens_total"

base.ROOT = gate.CHECKOUT / "out/tmp-prod/deepseek-1214-prefill-step"
base.BUILDS = {"after": BUILD}
base.NAME = "ninfer-deepseek-prefill-step"
base.MINUTES = {"engine": (9, 25), "sweep": (30, 50)}
base.TESTS = {"engine": [gate.ENGINE_TEST, "--prefill", "--prefill-mode", "replay"]}
base.ENTRY = base.codec.ENTRY.replace("deepseek_codec_gate.py", Path(__file__).name)


class Load:
    """Running replies and one prompt at a time, with the arrival time of every streamed token."""

    def __init__(self, tag):
        self.tag = tag
        self.stop = threading.Event()
        self.gaps = []  # (end of the gap, seconds) between two pieces of one reply
        self.prompts = []  # (time of the first token, prompt tokens, seconds to it)
        self.errors = []
        self.ready = threading.Semaphore(0)

    def reply(self, index):
        serial = 0
        while not self.stop.is_set():
            text = f"[{self.tag}-{index}-{serial}] Write a very long, detailed story about a lighthouse."
            serial += 1
            value = base.body([base.message("user", text)], tokens=16384)
            value |= {"stream": True, "temperature": 1.0}
            connection, response = base.post(value)
            last = None
            for line in response:
                if not line.startswith(b"data: {"):
                    continue
                now = time.monotonic()
                if last is None:
                    self.ready.release()
                else:
                    self.gaps.append((now, now - last))
                last = now
                if self.stop.is_set():
                    break
            response.close()
            connection.close()

    def prompt_loop(self):
        serial = 0
        while not self.stop.is_set():
            text = base.log_text(PROMPT_TOKENS, f"{self.tag}-p{serial}")
            serial += 1
            row = base.measure(base.body([base.message("user", text + "\nSummarise.")], tokens=1))
            computed = row["prompt"] - row["cached"]
            self.prompts.append((time.monotonic(), computed, row["first_token_seconds"]))

    def guard(self, work, *args):
        try:
            work(*args)
        except (OSError, RuntimeError, http.client.HTTPException) as error:
            if not self.stop.is_set():
                self.errors.append(repr(error))
                self.ready.release()


def counters():
    connection = http.client.HTTPConnection("127.0.0.1", base.PORT, timeout=10)
    connection.request("GET", "/metrics")
    text = connection.getresponse().read().decode()
    connection.close()
    values = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            name, _, value = line.rpartition(" ")
            values[name] = float(value)
    return values


def percentile(values, share):
    ranked = sorted(values)
    return ranked[min(len(ranked) - 1, int(share * len(ranked)))]


def time_share_percentile(gaps, share):
    """The pause length that a randomly chosen moment lies in, at `share` of the time."""
    ranked = sorted(gaps)
    limit, passed = share * sum(ranked), 0.0
    for gap in ranked:
        passed += gap
        if passed >= limit:
            return gap
    return ranked[-1]


def cell(replies, tag):
    load = Load(tag)
    threads = [threading.Thread(target=load.guard, args=(load.reply, n)) for n in range(replies)]
    for thread in threads:
        thread.start()
    for _ in range(replies):
        if not load.ready.acquire(timeout=60):
            raise RuntimeError("a reply did not start")
    prompts = threading.Thread(target=load.guard, args=(load.prompt_loop,))
    prompts.start()
    time.sleep(5)  # The first prompt meets the replies at their start.
    before, begin = counters(), time.monotonic()
    time.sleep(WINDOW_SECONDS)
    after, end = counters(), time.monotonic()
    load.stop.set()
    for thread in (*threads, prompts):
        thread.join(timeout=120)
    if load.errors:
        raise RuntimeError(load.errors[0])
    gaps = [seconds for at, seconds in load.gaps if begin <= at <= end]
    waits = [seconds for at, _, seconds in load.prompts if begin <= at <= end]
    rate = {
        kind: (after[name] - before[name]) / (end - begin)
        for kind, name in (("decode", DECODED), ("prefill", PREFILLED))
    }
    return {
        "replies": replies,
        "decode_tokens_per_second": round(rate["decode"], 1),
        "prefill_tokens_per_second": round(rate["prefill"]),
        "pause_p95_of_time": round(time_share_percentile(gaps, 0.95), 2),
        "pause_p99_of_time": round(time_share_percentile(gaps, 0.99), 2),
        "longest_pause": round(max(gaps), 2),
        "prompts": len(waits),
        "first_token_median": round(statistics.median(waits), 2) if waits else None,
        "first_token_p95": round(percentile(waits, 0.95), 2) if waits else None,
    }


def sweep(output):
    rows = []
    for step, rounds in SETTINGS:
        argv = [
            *("nice", "-n", "-10", *base.server_argv("after")),
            *("--prefill-step", str(step), "--mixed-forward-rounds", str(rounds)),
        ]
        with gate.workload(argv, output / f"step-{step}-{rounds}.log") as process:
            base.wait_ready(process)
            for replies in REPLIES:
                row = {"prefill_step": step, "rounds": rounds}
                row |= cell(replies, f"s{step}r{rounds}c{replies}")
                rows.append(row)
                print(json.dumps(row), flush=True)
    problems = [
        f"no prompt finished with {row['replies']} replies at {row['prefill_step']}, {row['rounds']}"
        for row in rows
        if not row["prompts"]
    ]
    return rows, problems


base.SERVED = {"sweep": sweep}

if __name__ == "__main__":
    sys.exit(base.main(__doc__))
