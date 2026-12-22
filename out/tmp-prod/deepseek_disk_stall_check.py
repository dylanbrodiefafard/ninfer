#!/usr/bin/env python3
"""Check on all three GPUs that a stalled disk read pauses the server and a hung R9700 still stops it.

  mailbox   the mailbox test: a hung R9700 found after 5 s, expired request waits, sealed slots, the
            round bound
  slow      the mailbox test's request that arrives 70 s late
  fault     the mailbox test's 5090 fault in the middle of a round, reported within seconds
  mapped    the failure cases of the mapped import that production uses
  stall     one server on the production command with four running replies. One read of the Engram
            table sleeps 70 s; every reply must pause that long and then finish

Without --execute this prints the container command. The parts that this server has passed are not
run again.
"""

import http.client
import json
import os
import sys
import threading
import time
from pathlib import Path

import deepseek_main_gate as gate
import deepseek_message_checkpoint_check as base

BUILD = Path("/build/deepseek-1214-disk-stall")
STALL_SECONDS = 70
REPLIES = 4
REPLY_TOKENS = 3000
GATHERS = "ninfer_engram_decode_gather_seconds_bucket"
MAILBOX = "tests/ninfer_expert_mailbox_test"

base.ROOT = gate.CHECKOUT / "out/tmp-prod/deepseek-1214-disk-stall"
base.BUILDS = {"after": BUILD}
base.NAME = "ninfer-deepseek-disk-stall"
base.MINUTES = {
    "mailbox": (3, 8),
    "slow": (2, 4),
    "fault": (1, 3),
    "mapped": (1, 3),
    "stall": (5, 12),
}
base.TESTS = {
    "mailbox": [MAILBOX],
    "slow": [MAILBOX, "slow-request"],
    "fault": [MAILBOX, "late-cuda-fault"],
    "mapped": [MAILBOX, "iq-mapped-failures"],
}
base.ENTRY = base.codec.ENTRY.replace("deepseek_codec_gate.py", Path(__file__).name)


def get(path):
    connection = http.client.HTTPConnection("127.0.0.1", base.PORT, timeout=30)
    connection.request("GET", path)
    response = connection.getresponse()
    text = response.read().decode()
    connection.close()
    return response.status, text


def gathers_up_to(bound):
    for line in get("/metrics")[1].splitlines():
        if line.startswith(f'{GATHERS}{{le="{bound}"}} '):
            return int(float(line.split()[1]))
    raise RuntimeError(f"/metrics has no {GATHERS} up to {bound} s")


def reply(index, started, results):
    """Stream one reply; keep its longest gap between two pieces of text and how it finished."""
    text = f"[{index}] Write a very long, detailed story about a lighthouse."
    value = base.body([base.message("user", text)], tokens=REPLY_TOKENS)
    row = results[index] = {"longest_gap": 0.0, "finish": None, "error": None}
    try:
        connection, response = base.post(value | {"stream": True, "temperature": 1.0})
        last = None
        for line in response:
            if not line.startswith(b"data: {"):
                continue
            now = time.monotonic()
            if last is None:
                started.release()
            else:
                row["longest_gap"] = round(max(row["longest_gap"], now - last), 2)
            last = now
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(str(event["error"])[:200])
            for choice in event.get("choices", []):
                row["finish"] = choice.get("finish_reason") or row["finish"]
        connection.close()
    except (OSError, RuntimeError, ValueError, http.client.HTTPException) as error:
        row["error"] = repr(error)
        started.release()


def stall(output):
    trigger = Path("/tmp/stall-one-read")
    env = os.environ | {
        "LD_PRELOAD": str(BUILD / "tests/libninfer_slow_pread.so"),
        "NINFER_STALL_FILE": str(trigger),
        "NINFER_STALL_SECONDS": str(STALL_SECONDS),
    }
    problems = []
    argv = ["nice", "-n", "-10", *base.server_argv("after")]
    with gate.workload(argv, output / "server.log", env=env) as process:
        base.wait_ready(process)
        started = threading.Semaphore(0)
        results = [None] * REPLIES
        threads = [
            threading.Thread(target=reply, args=(n, started, results)) for n in range(REPLIES)
        ]
        for thread in threads:
            thread.start()
        for _ in range(REPLIES):
            if not started.acquire(timeout=60):
                raise RuntimeError("a reply did not start")
        time.sleep(2)
        trigger.touch()
        for thread in threads:
            thread.join(timeout=400)
        after = base.measure(base.body([base.message("user", "Name three colours.")]))
        health = get("/health")[0]
        slow = gathers_up_to(120) - gathers_up_to(60)
    for index, row in enumerate(results):
        if row["error"] or row["finish"] is None:
            problems.append(f"reply {index} did not finish: {row['error']}")
        elif row["longest_gap"] < STALL_SECONDS - 1:
            problems.append(f"reply {index} did not meet the stall: {row['longest_gap']} s")
    if trigger.exists():
        problems.append("no read was stalled")
    if health != 200:
        problems.append(f"/health answers {health}")
    if slow != 1:
        problems.append(f"the metrics count {slow} gathers of 60 to 120 s instead of 1")
    print(json.dumps(results, indent=1), flush=True)
    return {"replies": results, "after": after, "gathers_60_to_120_s": slow}, problems


base.SERVED = {"stall": stall}

if __name__ == "__main__":
    os.environ["NINFER_EXPERT_MAILBOX_HELPER_PCI"] = gate.HELPERS[0]
    sys.exit(base.main(__doc__))
