"""Build private, token-only Engram policy replay input from Pi session journals.

Run with chrt --idle 0 ionice -c 3 python3. Use the offline tokenizer copy, not
an inference artifact. The scratch directory must be owner-only and inside --private.
The binary layout is documented by the writers below and consumed by
engram_policy_sim.cpp. No journal contents or per-request results go to stdout.
"""

from __future__ import annotations

import argparse
import array
import json
import os
import re
import resource
import signal
import stat
import struct
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

MAX_AS = 12 << 30
FLOOR_KIB = (30 << 30) // 1024
HISTORY_IDS = 384 << 10
KINDS = re.compile(rb'^\s*\{\s*"type"\s*:\s*"(session|message|message_end|compaction)"')
START = "<｜begin▁of▁sentence｜>"
END = "<｜end▁of▁sentence｜>"
ASSISTANT = "<｜Assistant｜>"
ROLES = {"system", "user", "toolResult", "assistant"}
SOURCES = (
    ("native-pi-1214-intake", {"gateway:deepseek-flash"}, 0),
    ("native-pi-1214-five", {"gateway:deepseek-flash"}, 0),
    ("valcraft/deepseek", {"gateway:deepseek-api/deepseek-flash", "gateway:deepseek-flash"}, 1),
    (
        "fl-hosted-1214-20261219/raw",
        {"gateway:deepseek-api/deepseek-flash", "gateway:deepseek-flash"},
        1,
    ),
)


def check_memory(*_):
    with open("/proc/meminfo", encoding="ascii") as mem:
        for line in mem:
            if line.startswith("MemAvailable:"):
                if int(line.split()[1]) < FLOOR_KIB:
                    raise SystemExit("MemAvailable below 30 GiB; stopping replay preparation")
                return
    raise SystemExit("Cannot read MemAvailable")


def setup():
    if os.sched_getscheduler(0) != os.SCHED_IDLE:
        raise SystemExit("Use chrt --idle 0 ionice -c 3")
    os.umask(0o077)
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = MAX_AS if hard == resource.RLIM_INFINITY else min(MAX_AS, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    signal.signal(signal.SIGALRM, check_memory)
    check_memory()
    signal.setitimer(signal.ITIMER_REAL, 0.5, 0.5)


def journal(path):
    """Yield one journal dialect, not both persisted and streamed final messages."""
    with path.open("rb") as stream:
        dialect = None
        for line in stream:
            match = KINDS.match(line[:128])
            if not match:
                continue
            kind = match[1]
            if kind in {b"message", b"message_end"}:
                if dialect is None:
                    dialect = kind
                if dialect != kind:
                    continue
            try:
                yield json.loads(line)
            except (UnicodeError, ValueError):
                continue


def milliseconds(value, default):
    if isinstance(value, (int, float)):
        return int(value)
    if not value:
        return default
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return int(stamp.timestamp() * 1000)


def extract(args):
    # Import tokenization only after the scheduling, memory and thread limits are in place.
    from .engram_hot_rank import model_alias, native_tokenizer, parts, render_calls

    tokenizer, consts = native_tokenizer(args.tokenizer)
    table = array.array("I", consts.token_map.tolist())
    pad = consts.pad_id
    seen_sessions, seen_responses = set(), set()
    stats = Counter()
    with (
        (args.scratch / "turns.bin").open("xb") as index,
        (args.scratch / "tokens.bin").open("xb") as tokens,
        (args.scratch / "hash.bin").open("xb") as hashing,
    ):
        # LE uint64: pad, then (multiplier[4], prime[24], offset[24]) for each module.
        values = [pad]
        for module in range(2):
            values.extend(consts.multipliers[module])
            values.extend(consts.primes[module])
            values.extend(consts.offsets[module])
        hashing.write(struct.pack(f"<{len(values)}Q", *values))

        def encode(text):
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            return array.array("I", (table[i] for i in ids))

        paths = [
            (path.resolve(), aliases, source)
            for root, aliases, source in SOURCES
            for path in sorted((args.private / root).rglob("*.jsonl"))
        ]
        for session, (path, aliases, source) in enumerate(paths, 1):
            if not path.is_relative_to(args.private):
                raise ValueError("A journal points outside the private root")
            stream = journal(path)
            first = next(stream, {})
            if first.get("type") != "session" or first.get("id") in seen_sessions:
                stats["skipped_file"] += 1
                continue
            seen_sessions.add(first.get("id"))
            session_ms = milliseconds(first.get("timestamp"), 0)
            history = encode(START)
            prior_role = ""
            for event in stream:
                if event["type"] == "compaction":
                    # The retained recent turns are still at the end of history. Do not
                    # invent a missing compaction summary at the beginning of a suffix.
                    stats["compactions"] += 1
                    continue
                message = event.get("message", {})
                role = message.get("role")
                if role not in ROLES:
                    continue
                text, reasoning, calls = parts(message)
                if role != "assistant":
                    if text:
                        lead = (
                            "<｜System｜>"
                            if role == "system"
                            else ("\n\n" if prior_role in {"user", "toolResult"} else "<｜User｜>")
                        )
                        body = (
                            f"<tool_result>{text}</tool_result>" if role == "toolResult" else text
                        )
                        history.extend(encode(lead + body))
                        if len(history) > HISTORY_IDS:
                            del history[:-HISTORY_IDS]
                        prior_role = role
                    continue
                if message.get("stopReason") in {"error", "aborted"} or not (
                    text or reasoning or calls
                ):
                    stats["no_completed_body"] += 1
                    continue
                thinking = bool(reasoning)
                history.extend(encode(ASSISTANT + ("<think>" if thinking else "</think>")))
                decoded = encode(
                    (reasoning + "</think>" if thinking else "")
                    + text
                    + (render_calls(calls) if calls else "")
                )
                usage = message.get("usage") or {}
                # Pi's input excludes cached reads and cache writes. Cache writes still
                # execute. Select from the right, preserving the hash's three predecessors.
                uncached = int(usage.get("input") or 0) + int(usage.get("cacheWrite") or 0)
                reported = uncached + int(usage.get("cacheRead") or 0)
                response = message.get("responseId")
                start = milliseconds(
                    message.get("timestamp"), milliseconds(event.get("timestamp"), session_ms)
                )
                duration = int(message.get("durationMs") or 0)
                if model_alias(message) not in aliases:
                    stats["other_models"] += 1
                elif response and response in seen_responses:
                    stats["duplicate_response"] += 1
                elif not reported or not decoded or duration <= 0 or not start:
                    stats["missing_usage_or_time"] += 1
                elif not args.start <= start < args.end:
                    stats["outside_window"] += 1
                else:
                    if response:
                        seen_responses.add(response)
                    n = min(uncached, len(history))
                    if len(history) < uncached:
                        stats["short_suffix_turns"] += 1
                        stats["missing_suffix_positions"] += uncached - n
                    stats["prompt_tokens_reported"] += reported
                    stats["uncached_positions_reported"] += uncached
                    stats["output_tokens_reported"] += int(usage.get("output") or 0)
                    first_id = len(history) - n
                    prefix = history[max(0, first_id - 3) :]
                    preceding = max(0, 3 - first_id)
                    # LE: byte offset, start ms, duration ms, session, prefill ids,
                    # decode ids, source (0 work, 1 hosted). Payload begins with 3 priors.
                    index.write(
                        struct.pack(
                            "<QQIIIII",
                            tokens.tell(),
                            start,
                            duration,
                            session,
                            n,
                            len(decoded),
                            source,
                        )
                    )
                    array.array("I", [pad] * preceding).tofile(tokens)
                    prefix.tofile(tokens)
                    decoded.tofile(tokens)
                    stats["turns"] += 1
                    stats[f"source_{source}_turns"] += 1
                    stats["prefill_positions"] += n
                    stats["decode_positions"] += len(decoded)
                history.extend(decoded)
                history.extend(encode(END))
                if len(history) > HISTORY_IDS:
                    del history[:-HISTORY_IDS]
                prior_role = role
    print(json.dumps(stats, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--scratch", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--start", type=lambda s: milliseconds(s, 0), default=0)
    parser.add_argument("--end", type=lambda s: milliseconds(s, 0), default=(1 << 63) - 1)
    args = parser.parse_args()
    setup()
    info = args.scratch.stat()
    if (
        args.scratch == args.private
        or not args.scratch.is_relative_to(args.private)
        or not stat.S_ISDIR(info.st_mode)
        or info.st_mode & 0o077
        or info.st_uid != os.getuid()
    ):
        parser.error("scratch must be an owner-only directory inside --private")
    if sys.byteorder != "little" or array.array("I").itemsize != 4:
        parser.error("requires little-endian 32-bit unsigned ints")
    extract(args)


if __name__ == "__main__":
    main()
