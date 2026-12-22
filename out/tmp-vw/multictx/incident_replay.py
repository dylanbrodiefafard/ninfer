#!/usr/bin/env python3
"""Replay the private incident panel on isolated DeepSeek 1214 servers and count repeated failures.

Custody comes from the reviewed production gate (deepseek-main-next, deepseek_main_gate.py), in the
way the reviewed News case uses it: refuse while production is up, need 30 GiB of free host RAM,
take both GPU locks inside a container without a network, run private copies of hashed binaries,
verify the pack and the Engram table, cap the whole run and stop the server. This file adds the
panel, the draws and the labels. Prompts and replies stay in the panel's private directory; the
report has anonymous case names and counts only.

Arms, all on the 03u4n superset file with production's settings:
  prod   the server binary that produced the incidents, --expert-profile decomp
  cal1   the same binary, --expert-profile cal1: isolates the expert profile
  next   the gate's deepseek-main-next build, --expert-profile decomp: isolates the server build

usage: incident_replay.py --dry-run | --execute | --report  [--arm prod --arm cal1 --arm next]
A rerun of --execute resumes at the first missing draw.

Reading the counts: a case repeats if `prod` fails in several of its draws. The first seed is the
logged one, but batching and drafting differ, so even that draw is not a bit-exact replay. The loop
cases are turns of one conversation, and the later ones carry earlier loops in their prompt, so
their draws are not independent. Four draws per case show only large differences between arms.
The report shows draw 0 apart, because its seed was selected for failing on `prod`. Seeds do not pair
across arms: drafting and batching consume them differently, so compare arms as independent samples.
"""

import argparse
import fcntl
import hashlib
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CHECKOUT = Path("/ssdpool2nvme/local_llm/ninfer-dylan")
# The launcher runs on the host and again inside the container, where the gate is at /gate.
GATE = Path("/gate")
if not GATE.is_dir():
    GATE = CHECKOUT / "out/worktrees/deepseek-main-next/out/tmp-prod"
sys.path[:0] = [str(HERE), str(GATE)]
import deepseek_main_gate as gate  # noqa: E402
from signals import cycle, text_signals  # noqa: E402

PANEL = Path("/home/battlefront/ai/deepseek-1214-calib/private/prod-incidents/replay-20261221")
ROOT = PANEL / "runs"
CASES = "cases.json"
CASES_SHA = "1e5a3082149e5b776692840c7a45b997318e41a60fc1d8d305bca77e477cb80c"
SERVER_SHA = "36c7503ca4f38e20cc95450b37961e1eee4cedb5be4e1c63060efa3d4f9f9059"
NAME = "ninfer-deepseek-incident-replay"
ARMS = {
    "prod": ("production", "decomp"),
    "cal1": ("production", "cal1"),
    "next": ("main", "decomp"),
}
SOURCES = ("incident_replay.py", "signals.py")
# Estimated and maximum minutes.
VERIFY_MIN = (3, 6)
ARM_MIN = (14, 18)
LANES = 8  # Half of the server's 16, so the warmed prompts can stay retained beside the draws.
# Longest silent wait. The server sends a tool call only when it is complete, so an argument loop is
# silent until its token cap, behind cold prefills. The arm deadline bounds the wait as well.
STALL_SECONDS = 900
VISIBLE_CHARS = 1000  # Text before a tool call; production had 13,632 and 9,957 characters.


def sources():
    return {name: gate.digest(HERE / name) for name in SOURCES}


def plan():
    config = gate.plan()
    if config["release_sha256"] != SERVER_SHA:
        raise RuntimeError("the gate now pins another server than this panel was prepared for")
    if gate.digest(PANEL / CASES) != CASES_SHA:
        raise RuntimeError("the private panel does not match its pin")
    draws = {c["name"]: c["draws"] for c in json.loads((PANEL / CASES).read_bytes())}
    return config | {"panel": {"sources": sources(), "cases_sha256": CASES_SHA, "draws": draws}}


def cap_minutes(arms):
    return VERIFY_MIN[1] + ARM_MIN[1] * len(arms)


def launch_argv(config, arms):
    """The gate's container with the panel's directories, entry script, name and cap."""
    gate.ROOT, gate.NAME = ROOT, NAME
    argv = gate.launch_argv(config, [])
    image = argv.index(config["image"])
    argv, tail = argv[:image], argv[image:]
    # The gate hashes its recovery cases there; this run must not be able to write to them.
    private = f"type=bind,src={gate.RECOVERY},dst={gate.PRIVATE}"
    argv[argv.index(private)] = private + ",readonly"
    entry = tail[2].replace("/gate/deepseek_main_gate.py", "/case/incident_replay.py")
    if entry == tail[2] or tail[1] != "-ec" or tail[3:] != ["sh", "0"]:
        raise RuntimeError("the gate's container entry changed; review this launcher against it")
    return [
        *argv,
        "--mount",
        f"type=bind,src={HERE},dst=/case,readonly",
        "--mount",
        f"type=bind,src={PANEL / CASES},dst=/panel/{CASES},readonly",
        tail[0],
        "-ec",
        entry,
        "sh",
        str(cap_minutes(arms) * 60),
        *(f"--arm={arm}" for arm in arms),
    ]


def draw_path(root, arm, name, index):
    return root / "draws" / arm / f"{name}-{index:02d}.json"


def unfinished_path(output, name, index):
    """Beside the draws, one file per attempt, so a rerun neither counts nor overwrites it."""
    root = output.parent.parent
    return root / "unfinished" / output.name / f"{name}-{index:02d}-{output.parent.name}.json"


def missing(root, arm, config):
    return [
        (name, index)
        for name, draws in config["panel"]["draws"].items()
        for index in range(draws)
        if not draw_path(root, arm, name, index).is_file()
    ]


def preview(config, arms):
    print(
        json.dumps(
            {
                "servers": {k: config[k] for k in ("production_sha256", "release_sha256")},
                "pack_sha256": config["artifact_sha256"],
                "panel": config["panel"],
                "missing_draws": {arm: len(missing(ROOT, arm, config)) for arm in arms},
                "estimate_min": VERIFY_MIN[0] + ARM_MIN[0] * len(arms),
                "cap_min": cap_minutes(arms),
                "docker": launch_argv(config, arms),
            },
            indent=1,
        )
    )


def host(dry_run, arms):
    if not dry_run:
        gate.check_production()
    gate.check_memory()
    config = plan()
    if dry_run:
        preview(config, arms)
        return
    ROOT.mkdir(mode=0o700, exist_ok=True)
    with (ROOT / "campaign.lock").open("a") as campaign:
        fcntl.flock(campaign, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = ROOT / "plan.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise RuntimeError(f"{path} has different inputs; archive {ROOT} before a new campaign")
        if not path.exists():
            gate.atomic_json(path, config)
        while todo := [arm for arm in arms if missing(ROOT, arm, config)]:
            gate.check_production()
            gate.check_memory()
            if not gate.locks_free():
                time.sleep(5)
                continue
            gate.check_production()
            code = subprocess.run(launch_argv(config, todo), check=False).returncode
            if code == 75:
                # Another job took a lock between the probe and the container.
                time.sleep(5)
                continue
            if code or any(missing(ROOT, arm, config) for arm in todo):
                raise RuntimeError(f"stopped ({code}); see {ROOT}. Rerun to resume")
    report()


@contextmanager
def arm_server(output, config, arm, deadline):
    """The gate's panel_server for either binary and expert profile (that one accepts only decomp)."""
    gate.check_memory()
    output.mkdir()
    binary, profile = ARMS[arm]
    argv = list(config["argv"])
    argv[0] = str(gate.VERIFIED / f"{binary}-ninfer-serve")
    for key, value in {
        "--expert-profile": profile,
        "--host": "127.0.0.1",
        "--speculation-log": str(output / "speculation.jsonl"),
        "--expert-route-profile": str(output / "routes.json"),
        "--request-log-jsonl": str(output / "requests.jsonl"),
    }.items():
        argv[argv.index(key) + 1] = value
    print(f"Starting {arm}: {output}", flush=True)
    with gate.workload(["nice", "-n", "-10", *argv], output / "server.log") as server:
        gate.ready(server, min(deadline, time.monotonic() + 5 * 60))
        (snapshot,) = output.glob("routes.json.*/routes-000000-*.json")
        placement = json.loads(snapshot.read_text())
        if (placement["checkpoint"], placement["expert_profile"]) != ("1214", profile):
            raise RuntimeError(f"unexpected startup route snapshot: {snapshot}")
        yield int(argv[argv.index("--port") + 1])
        if server.poll() is not None:
            raise RuntimeError(f"the server exited during the run: {server.returncode}")


def seed_of(case, index):
    """The logged seed first, then a fixed sequence shared by every arm."""
    if index == 0:
        return case["seed"]
    return int.from_bytes(hashlib.sha256(f"{case['name']}/{index}".encode()).digest()[:8]) >> 1


# Sockets of the requests in flight. Shutting them down wakes a reader that waits for silent output.
LIVE = set()


def exchange(port, body, deadline, events, started=None, sink=None):
    """Post one streamed request and append its events, which stay with the caller on a failure.

    Sets `started` at the first output.
    """
    limit = min(STALL_SECONDS, gate.remaining(deadline))
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=limit)
    sock = None
    try:
        conn.request(
            "POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}
        )
        sock = conn.sock
        LIVE.add(sock)
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}")
            while line := response.readline():
                gate.remaining(deadline)
                if sink:
                    sink.write(line)
                if line.rstrip() == b"data: [DONE]":
                    return
                if not line.startswith(b"data: "):
                    continue
                events.append(json.loads(line[6:]))
                deltas = [choice.get("delta") or {} for choice in events[-1].get("choices", ())]
                if started and any(delta.keys() - {"role"} for delta in deltas):
                    started.set()
        if events and "error" in events[-1]:
            return
        raise RuntimeError("the stream ended without [DONE]")
    finally:
        LIVE.discard(sock)
        conn.close()


def logged(path, response_id, deadline):
    """The terminal record of one request, and its recovery and tool-grammar records."""
    until = min(deadline, time.monotonic() + 10)
    while time.monotonic() < until:
        rows = [json.loads(s) for s in path.read_text().splitlines(True) if s.endswith("\n")]
        for row in rows:
            request = row.get("request", {})
            if (
                row["event"] in ("request_done", "request_error")
                and request.get("response_id") == response_id
            ):
                number = request["request_id"]
                return row, [
                    r
                    for r in rows
                    if r["event"] in ("recovery", "tool_grammar") and r["request"]["id"] == number
                ]
        time.sleep(0.1)
    raise RuntimeError("missing terminal request record")


def valid_call(name, arguments, tools):
    schemas = {t["function"]["name"]: t["function"].get("parameters") or {} for t in tools}
    value = gate.call_arguments(arguments)
    return (
        name in schemas
        and value is not None
        and set(schemas[name].get("required", ())) <= set(value)
    )


def score(case, events, record, notes):
    """Numbers and labels of one reply, without its text.

    `notes` are the request's recovery and tool-grammar records.
    """
    text, calls = defaultdict(str), defaultdict(lambda: ["", ""])
    finish = error = None
    for event in events:
        if "error" in event:
            error = event["error"].get("code") or event["error"].get("type")
        for choice in event.get("choices", ()):
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            for key in ("content", "reasoning_content"):
                text[key] += delta.get(key) or ""
            for call in delta.get("tool_calls") or ():
                function = call.get("function", {})
                calls[call["index"]][0] += function.get("name") or ""
                calls[call["index"]][1] += function.get("arguments") or ""
    content, reasoning = text["content"], text["reasoning_content"]
    arguments = "\n".join(
        str(value)
        for _, raw in calls.values()
        for value in (gate.call_arguments(raw) or {"raw": raw}).values()
    )
    result, limit = record.get("result", {}), record.get("reasoning_limit", {})
    # A call cut by the token cap is not published. The log keeps the last tokens before the cut.
    truncated = [
        row for row in notes if row["event"] == "tool_grammar" and row["cause"] == "truncated"
    ]
    open_loop = any(
        len(row["token_ids"]) >= 16 and len(set(row["token_ids"])) <= 4 for row in truncated
    )
    cut_call = finish == "length" and bool(truncated)
    causes = sorted(
        {r["cause"] for r in notes if r["event"] == "recovery" and r["kind"] == "retry_triggered"}
    )
    attempts = record.get("recovery", {}).get("attempts")
    row = {
        "finish": finish,
        "error": error,
        "stop_cause": (result or record.get("error", {})).get("stop_cause"),
        "tokens": result.get("completion_tokens"),
        "reasoning_tokens": limit.get("total_used_tokens"),
        "content_chars": len(content),
        "calls": len(calls),
        "reasoning_cycle": cycle(reasoning),
        "content_cycle": cycle(content),
        "argument_cycle": cycle(arguments),
        "deliberation": text_signals(content, "", "stop", None)["deliberation"],
        "recovery_attempts": attempts,
        "recovery_causes": causes,
        "reasoning_limit": bool(limit.get("forced_closes")),
    }
    row["failures"] = [
        name
        for name, failed in {
            "reasoning-loop": row["reasoning_cycle"] or "repeated_reasoning" in causes,
            "content-loop": row["content_cycle"] or "repeated_content" in causes,
            "other-recovery": set(causes) - {"repeated_reasoning", "repeated_content"}
            or (attempts and not causes),
            # The production loop probably began beyond the cap that fits the time budget. For that
            # case a call still open at the cap counts, since only 2 of 4,584 production replies
            # with calls had more non-reasoning tokens than the cap.
            "argument-loop": row["argument_cycle"]
            or open_loop
            or (cut_call and case["kind"] == "argument-loop"),
            "call-open-at-cap": cut_call,
            "call-inside-argument": "DSML" in arguments
            or not all(valid_call(*call, case["body"]["tools"]) for call in calls.values()),
            "visible-reasoning": row["deliberation"]
            or (not case["thinking"] and len(content) >= VISIBLE_CHARS and bool(calls)),
            "reasoning-limit": row["reasoning_limit"],
            "server-error": error,
            "token-cap": finish == "length",
        }.items()
        if failed
    ]
    return row


def draw(port, output, arm, case, index, deadline, started):
    path = draw_path(output.parent.parent, arm, case["name"], index)
    body = case["body"] | {
        "seed": seed_of(case, index),
        "max_completion_tokens": case["cap"],
        "ninfer": {"cache_write": False},
    }
    stream = output / f"{case['name']}-{index:02d}.sse"
    identity = {
        "arm": arm,
        "case": case["name"],
        "index": index,
        "seed": body["seed"],
        "stream": str(stream.relative_to(output.parent.parent)),
    }
    clock = time.monotonic()
    events = []
    try:
        with stream.open("wb") as sink:
            exchange(port, body, deadline, events, started, sink)
    except (OSError, RuntimeError, ValueError, http.client.HTTPException) as error:
        stalled = isinstance(error, TimeoutError) and time.monotonic() < deadline
        row = score(case, events, {}, []) | identity
        row["seconds"] = round(time.monotonic() - clock, 1)
        if stalled:
            # A silent request is an ending of its own. Repeating the seed could hide it.
            row["failures"].append("stalled")
        else:
            # The arm ran out of time or stopped. A rerun repeats this draw, so keep what it showed.
            path = unfinished_path(output, case["name"], index)
            row["interrupted_by"] = type(error).__name__
        path.parent.mkdir(parents=True, exist_ok=True)
        gate.atomic_json(path, row)
        print(arm, case["name"], index, "stalled" if stalled else "unfinished", flush=True)
        if stalled:
            return
        raise
    finally:
        started.set()  # A failed draw must not hold the next prompt back.
    response_id = next(event["id"] for event in events if event.get("id"))
    record, notes = logged(output / "requests.jsonl", response_id, deadline)
    result, request = record.get("result", {}), record["request"]
    if (
        request["sampling"]["seed"] != body["seed"]
        or request["enable_thinking"] != case["thinking"]
        or result.get("prompt_tokens", case["prompt_tokens"]) != case["prompt_tokens"]
    ):
        raise RuntimeError(f"{case['name']}: the server saw another request than the panel pins")
    row = score(case, events, record, notes) | identity
    row["cached_tokens"] = result.get("prefix_cache_hit_tokens")
    row["seconds"] = round(time.monotonic() - clock, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    gate.atomic_json(path, row)
    print(arm, case["name"], index, row["tokens"], row["failures"], flush=True)


def run(port, output, arm, cases, todo, deadline):
    """Prefill each prompt once and leave it retained, then fork its draws from that state.

    The next prompt may extend the same retained lane, so it waits until every draw of the current
    prompt has produced output and thus owns its fork.
    """
    lanes = threading.BoundedSemaphore(LANES)
    tasks = []

    def failed():
        for task in tasks:
            if task.done():
                task.result()

    def lane():
        while not lanes.acquire(timeout=1):
            failed()
            gate.remaining(deadline)

    with ThreadPoolExecutor(LANES) as pool:
        try:
            for case in cases:
                indices = [index for name, index in todo if name == case["name"]]
                if not indices:
                    continue
                lane()
                try:
                    warm = {"seed": 0, "max_completion_tokens": 1, "ninfer": {"cache_write": True}}
                    exchange(port, case["body"] | warm, deadline, [])
                finally:
                    lanes.release()
                events = []
                for index in indices:
                    lane()
                    events.append(threading.Event())
                    task = pool.submit(draw, port, output, arm, case, index, deadline, events[-1])
                    task.add_done_callback(lambda _: lanes.release())
                    tasks.append(task)
                for event in events:
                    while not event.wait(timeout=1):
                        gate.remaining(deadline)
            for task in tasks:
                task.result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            for sock in list(LIVE):
                with suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
            raise


def worker(arms):
    deadline = time.monotonic() + cap_minutes(arms) * 60 - 30
    os.umask(0o022)  # The host user owns the private 0700 directory above these files.
    for fd, lock in zip(gate.FDS, ("queue", "gpu"), strict=True):
        if not os.path.samestat(os.fstat(fd), Path(f"/locks/{lock}").stat()):
            raise RuntimeError(f"GPU lock FD {fd} not inherited")
    root = Path("/ab")
    config = json.loads((root / "plan.json").read_text())
    panel = Path("/panel") / CASES
    if config["panel"]["sources"] != sources() or gate.digest(panel) != CASES_SHA:
        raise RuntimeError("the launcher or the panel changed after the plan was saved")
    cases = json.loads(panel.read_bytes())
    gate.verify_inputs(config)
    output = Path(tempfile.mkdtemp(prefix="attempt-", dir=root))
    output.chmod(0o755)
    unfinished = []
    for arm in arms:
        started = time.monotonic()
        arm_deadline = min(deadline, started + 60 * ARM_MIN[1])
        try:
            with arm_server(output / arm, config, arm, arm_deadline) as port:
                run(port, output / arm, arm, cases, missing(root, arm, config), arm_deadline)
        except TimeoutError:
            # One slow arm must not take the time of the others. A rerun fills the gaps.
            unfinished.append(arm)
        print(f"{arm} finished in {(time.monotonic() - started) / 60:.1f} min", flush=True)
    if unfinished:
        raise RuntimeError(f"time limit reached in {unfinished}; rerun to resume")


def report():
    """Failures of each case's production type, then every failure type, by arm. Counts only."""
    cases = json.loads((PANEL / CASES).read_bytes())
    arms = [arm for arm in ARMS if any((ROOT / d / arm).is_dir() for d in ("draws", "unfinished"))]
    rows, unfinished = defaultdict(list), defaultdict(list)
    for arm in arms:
        for folder, target in (("draws", rows), ("unfinished", unfinished)):
            for path in sorted((ROOT / folder / arm).glob("*.json")):
                row = json.loads(path.read_text())
                target[arm, row["case"]].append(row)
    print("Each arm: draw 0 | the other draws, failed/finished. Draw 0 has the seed that failed in")
    print("production, so read it apart. Seeds do not pair across arms or builds: compare arms as")
    print("independent samples.")
    print(f"\n{'case':14}{'type in production':24}" + "".join(f"{arm:>14}" for arm in arms))
    pooled = Counter()
    for case in cases:
        line = f"{case['name']:14}{case['kind']:24}"
        # The control has no failure of its own; count any loop in it.
        kind = "reasoning-loop" if case["kind"] == "control" else case["kind"]
        for arm in arms:
            cells = []
            for first in (True, False):
                draws = [row for row in rows[arm, case["name"]] if (row["index"] == 0) == first]
                hits = sum(kind in row["failures"] for row in draws)
                pooled[arm, case["kind"], first, "hits"] += hits
                pooled[arm, case["kind"], first, "draws"] += len(draws)
                cells.append(f"{hits}/{len(draws)}")
            line += f"{' | '.join(cells):>14}"
        print(line)
    print("\nPooled by type:")
    for kind in dict.fromkeys(case["kind"] for case in cases):
        line = f"{'':14}{kind:24}"
        for arm in arms:
            cells = (
                f"{pooled[arm, kind, first, 'hits']}/{pooled[arm, kind, first, 'draws']}"
                for first in (True, False)
            )
            line += f"{' | '.join(cells):>14}"
        print(line)
    print("\nargument-loop includes calls still open at the token cap (call-open-at-cap below).")
    for arm in arms:
        every = [row for (name, _), draws in rows.items() if name == arm for row in draws]
        print(f"\n{arm}: all failures {dict(Counter(f for row in every for f in row['failures']))}")
        print(f"  tokens {sum(row['tokens'] or 0 for row in every)}, draws {len(every)}")
        for row in (row for (name, _), cut in unfinished.items() if name == arm for row in cut):
            print(
                f"  unfinished: {row['case']} draw {row['index']} after {row['seconds']} s, "
                f"seen so far {row['failures']}, {row['stream']}"
            )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--report", action="store_true")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--arm", action="append", choices=ARMS)
    args = parser.parse_args()
    arms = [arm for arm in ARMS if args.arm is None or arm in args.arm]
    if args.worker:

        def stop(signum, _frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, stop)
        worker(arms)
    elif args.report:
        report()
    else:
        os.umask(0o077)
        try:
            host(args.dry_run, arms)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            parser.exit(1, f"Incident replay: {error}\n")


if __name__ == "__main__":
    main()
