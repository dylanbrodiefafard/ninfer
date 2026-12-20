#!/usr/bin/env python3.11
"""Fenced, synthetic numerical smoke for the Engine probe worker."""

import argparse
import json
import os
import resource
import signal
import sys
from pathlib import Path

import engine_score as score


def payloads():
    # P=130 enters actual replay, unlike the <=128-token full-forward fast path.
    prompt = [0] + [100 + i % 19 for i in range(129)]
    p = len(prompt)
    # The first branch finishes at P. The second consumes EOS at P, then moves
    # from compact decode column 1 to column 0 at P+1.
    branches = [
        [[203], [[p, [1]]]],
        [[1, 211], [[p, [1, 128822, 211]], [p + 1, [128825, 0, 129279, 1, 1]]]],
    ]
    return {
        mode: json.dumps(
            [[[prompt, [[first, [1, 100]], [p - 1, [1, 128822, 128825, 203]]]], branches]]
        ).encode()
        for mode, first in (("full", 0), ("replay", p - score.REPLAY_TAIL))
    }


def run(args):
    requests = payloads()
    if args.cpu_check:
        responses = {
            mode: score.call_worker([args.engine, mode, "--dry-run"], payload)
            for mode, payload in requests.items()
        }
    else:
        responses, _, _ = score.live_workers(args, requests, worker_options=("--live-head-smoke",))
    for startup, placement, [(elapsed, rows)] in responses.values():
        score.finite_seconds(startup)
        score.finite_seconds(elapsed)
        if args.cpu_check:
            score.require(placement is None, "dry worker returned live placement")
        else:
            score.validate_placement(placement)
        for row, width in zip(rows, (2, 4, 1, 3, 5), strict=True):
            score.require(len(row) == width, "wrong smoke score row width")
            for value in row:
                score.lp(value)
        score.require(rows[-1][-2] == rows[-1][-1], "duplicate target scores differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--cpu-check", action="store_true")
    for option in ("engram", "artifact", "pack-seal"):
        parser.add_argument(f"--{option}", type=Path)
    args = parser.parse_args()
    live_paths = (args.engram, args.artifact, args.pack_seal)
    if (args.cpu_check and any(live_paths)) or (not args.cpu_check and not all(live_paths)):
        parser.error(
            "live smoke requires Engram, artifact and seal; CPU check takes only the worker"
        )
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    def cancelled(_signal, _frame):
        raise score.Invalid("live-head smoke interrupted")

    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, cancelled)
    try:
        run(args)
    except score.Invalid as error:
        sys.exit(str(error))
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, OverflowError, IndexError):
        sys.exit("live-head smoke failed: invalid worker result, seal, or host resources")
    print("Smoke transport passed (CPU only)." if args.cpu_check else "Live-head smoke passed.")


if __name__ == "__main__":
    main()
