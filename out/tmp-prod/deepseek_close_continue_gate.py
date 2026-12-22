#!/usr/bin/env python3
"""Check the hidden-close rule of one deepseek-1214-close-continue build on the GPUs.

Reuses the plan, container and stream code of deepseek_short_loops_gate.py, and keeps its own
build, pins, receipts and container name. The parts are separate, so that each fits a short window:

  loops           the short-loop checks of the base branch, on this build
  close           forced closes on synthetic prompts, with controls that must end
  private         the twelve recorded prompts that production ended on a close, drawn again
  private-forced  the same prompts, each with a close forced after its first sentence
"""

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import deepseek_main_gate as gate
import deepseek_short_loops_gate as loops
from engram_ab_worker import atomic_json, connection

ROOT = gate.CHECKOUT / "out/tmp-prod/deepseek-1214-close-continue-gate"
# Recorded prompts, their replies and those servers' logs stay under this private directory.
CASES_DIR = Path("/home/battlefront/ai/deepseek-1214-calib/private/nothink-close-ab")
RUNS_DIR = CASES_DIR / "close-continue-runs"
PRIVATE_CASES = "close-continue-cases.json"
# The server of the build under test; a new build needs a new value.
SERVER_SHA = "a12df2aad0a0475a68a5547b28efd4886c4550f9cbb013e37924bf76f67340f7"
# Estimated and maximum minutes after both locks are acquired. A launch also verifies its inputs
# once, which takes about 3 of these minutes.
PARTS = {"loops": (7, 10), "close": (5, 10), "private": (11, 15), "private-forced": (9, 13)}
DEFAULT_PARTS = ("loops", "close")
FORCE = "NINFER_DEEPSEEK_FORCE_CONTENT_CLOSE"
# New private draws start only this long after the first ones, which also prefill the prompts.
PRIVATE_DRAW_SECONDS = 5 * 60
PRIVATE_TOKENS = 4096
PROTOCOLS = ("chat", "responses", "messages")
PATHS = {"chat": "/v1/chat/completions", "responses": "/v1/responses", "messages": "/v1/messages"}
SCHEMA = {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "required": ["path"],
    "additionalProperties": False,
}
# Two sentences, because the close is forced only after a token that ends in ".", "!" or "?". The
# usual token between the last sentence and a call also holds the line breaks, so it does not match.
WORK = {
    "read": (
        "The build of src/parser.c fails. Say in two short sentences what you will do first and "
        "why, then call read_file on that file."
    ),
    "config": (
        "Find out which port the service in config/server.toml uses. Say in two short sentences "
        "what you will do and why, then use your tool."
    ),
}
# Tasks that the tool result already answers.
DONE = {
    "port": "Which port does config/server.toml set? Answer in one short sentence.",
    "host": "Which host does config/server.toml set? Tell me in one sentence; that is all I need.",
    "count": "How many settings does the server section of config/server.toml have?",
    "check": "Read config/server.toml and say whether it sets a port. Change nothing.",
}
QUESTION = "Name the largest city in Norway in one short sentence, then add one more fact about it."
FILE = "[server]\nport = 8450\nhost = localhost\n"

# loops.plan(), launch_argv() and run_phases() read these from their own module. This process never
# runs the base branch's gate, so binding them once is safe.
loops.ROOT, loops.BUILD = ROOT, Path("/build/deepseek-1214-close-continue")
loops.NAME, loops.SERVER_SHA = "ninfer-deepseek-1214-close-continue-gate", SERVER_SHA
loops.ENTRY = gate.ENTRY.replace("deepseek_main_gate.py", Path(__file__).name)
base_gate_sources = loops.gate_sources


def gate_sources():
    return base_gate_sources() | {Path(__file__).name: gate.digest(Path(__file__).resolve())}


loops.gate_sources = gate_sources


class Case:
    """One synthetic request. `kind` says what a close after its first sentence must lead to.

    work      a call is still due, so the withheld text and the call should follow
    done      the tool answered the question, so the turn should end at the close; a further call is
              the model's choice, so it is listed and not judged
    no-tools  the rule does not apply, and the close ends the turn as before
    thinking  the same, for a request that opened with thinking on
    """

    def __init__(self, kind, protocol, name):
        self.kind, self.protocol, self.prompt = kind, protocol, name
        self.name = f"{kind}-{protocol}-{name}"
        self.tools = kind != "no-tools"
        self.hides = kind in ("work", "done")

    def turns(self):
        """The conversation as (role, value) pairs; a call is (path, result)."""
        if self.kind == "work":
            return [("user", WORK[self.prompt])]
        if self.kind == "done":
            return [
                ("user", DONE[self.prompt]),
                ("call", ("config/server.toml", FILE)),
            ]
        return [("user", QUESTION)]

    def request(self, extra=(), attempt=0):
        # A repeated run draws again, also where the request names its seed.
        seed = f"{self.name}-{attempt}" if attempt else self.name
        return PATHS[self.protocol], body(
            self.protocol, [*self.turns(), *extra], self.tools, self.kind == "thinking", seed
        )


def body(protocol, turns, tools, thinking, name):
    out = {"model": "deepseek", "stream": True}
    tool = {"name": "read_file", "description": "Read a workspace file."}
    items = []
    for index, (role, value) in enumerate(turns):
        if role != "call":
            items.append({"role": role, "content": value})
            continue
        path, result = value
        arguments, call_id = {"path": path}, f"call_{index}"
        if protocol == "messages":
            use = {"type": "tool_use", "id": call_id, "name": "read_file", "input": arguments}
            block = {"type": "tool_result", "tool_use_id": call_id, "content": result}
            text = []
            if items and items[-1]["role"] == "assistant":
                text = [{"type": "text", "text": items.pop()["content"]}]
            items += [
                {"role": "assistant", "content": [*text, use]},
                {"role": "user", "content": [block]},
            ]
        elif protocol == "responses":
            call = {"type": "function_call", "call_id": call_id, "name": "read_file"}
            items += [
                call | {"arguments": json.dumps(arguments)},
                {"type": "function_call_output", "call_id": call_id, "output": result},
            ]
        else:
            function = {"name": "read_file", "arguments": json.dumps(arguments)}
            call = {"id": call_id, "type": "function", "function": function}
            text = None
            if items and items[-1]["role"] == "assistant":
                text = items.pop()["content"]
            items += [
                {"role": "assistant", "content": text, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call_id, "content": result},
            ]
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4]) >> 1
    if protocol == "messages":
        out |= {"max_tokens": 1024, "messages": items}
        out["thinking"] = (
            {"type": "enabled", "budget_tokens": 512} if thinking else {"type": "disabled"}
        )
        if tools:
            out["tools"] = [tool | {"input_schema": SCHEMA}]
    elif protocol == "responses":
        out |= {"max_output_tokens": 1024, "input": items, "store": False}
        out["reasoning"] = {"effort": "medium" if thinking else "none"}
        if tools:
            out["tools"] = [{"type": "function", **tool, "parameters": SCHEMA}]
    else:
        out |= {"max_tokens": 1024, "messages": items, "seed": seed, "logprobs": True}
        out |= {"enable_thinking": thinking, "stream_options": {"include_usage": True}}
        if tools:
            out["tools"] = [{"type": "function", "function": tool | {"parameters": SCHEMA}}]
    return out


CASES = [
    *(Case("work", protocol, name) for protocol in PROTOCOLS for name in WORK),
    *(Case("done", protocol, "port") for protocol in PROTOCOLS),
    *(Case("no-tools", protocol, "city") for protocol in PROTOCOLS),
    *(Case("thinking", protocol, "city") for protocol in ("chat", "messages")),
]
# These follow in a second wave, so that every case of the first keeps a lane of its own.
MORE_DONE = [
    Case("done", protocol, name) for protocol in PROTOCOLS for name in DONE if name != "port"
]


def read_reply(protocol, events):
    """The response ID, visible text, calls and ending of one stream, in protocol-neutral form."""
    reply = {"id": None, "finish": None, "error": None, "text_after_call": False}
    text, scored, calls = "", bytearray(), {}
    for event in events:
        kind = event.get("type")
        if event.get("error"):
            reply["error"] = event["error"].get("code") or event["error"].get("type")
            continue
        piece = ""
        if protocol == "chat":
            reply["id"] = event.get("id") or reply["id"]
            for choice in event["choices"]:
                delta = choice.get("delta") or {}
                piece += delta.get("content") or ""
                for score in (choice.get("logprobs") or {}).get("content") or []:
                    scored += bytes(score["bytes"])
                for call in delta.get("tool_calls") or []:
                    name, arguments = calls.get(call["index"], ("", ""))
                    function = call.get("function", {})
                    calls[call["index"]] = (
                        name + (function.get("name") or ""),
                        arguments + (function.get("arguments") or ""),
                    )
                reply["finish"] = choice.get("finish_reason") or reply["finish"]
        elif protocol == "responses":
            if kind == "response.output_text.delta":
                piece = event["delta"]
            elif kind == "response.output_item.done" and event["item"]["type"] == "function_call":
                calls[event["output_index"]] = (event["item"]["name"], event["item"]["arguments"])
            elif "response" in event:
                reply["id"] = event["response"]["id"]
                if kind not in ("response.created", "response.in_progress"):
                    reply["finish"] = event["response"]["status"]
                    reply["error"] = (event["response"].get("error") or {}).get("code")
        elif kind == "message_start":
            reply["id"] = event["message"]["id"]
        elif kind == "content_block_start" and event["content_block"]["type"] == "tool_use":
            calls[event["index"]] = (event["content_block"]["name"], "")
        elif kind == "content_block_delta":
            delta = event["delta"]
            piece = delta.get("text", "")
            if "partial_json" in delta:
                name, arguments = calls[event["index"]]
                calls[event["index"]] = (name, arguments + delta["partial_json"])
        elif kind == "message_delta":
            reply["finish"] = event["delta"]["stop_reason"]
        reply["text_after_call"] |= bool(piece and calls)
        text += piece
    return reply | {
        "text": text,
        # The scores of a turn with a call also cover the framing that opens it.
        "scores_match_text": protocol != "chat"
        or (bytes(scored).startswith(text.encode()) if calls else bytes(scored) == text.encode()),
        "calls": [(name, gate.call_arguments(arguments)) for name, arguments in calls.values()],
    }


def server_view(path):
    """What the server logged for each response ID: its ending, cache hit and hidden close."""
    done, closes = {}, {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        request = record.get("request", {}).get("id")
        if record["event"] == "recovery" and record["kind"].startswith("close_"):
            closes.setdefault(request, []).append(
                {key: record[key] for key in ("kind", "cause", "hidden_close")}
            )
        elif record["event"] == "request_done":
            result = record["result"]
            done[record["request"]["response_id"]] = {
                "request": request,
                "stop_cause": result["stop_cause"],
                "prompt_tokens": result["prompt_tokens"],
                "cached_tokens": result["prefix_cache_hit_tokens"],
                "completion_tokens": result["completion_tokens"],
            }
    return {
        key: value | {"closes": closes.get(value["request"], [])} for key, value in done.items()
    }


def rule_problem(hides, tools, reply, log):
    """Why one reply breaks the rule, or None. `tools` maps declared names to required keys."""
    if reply["error"]:
        return f"server error {reply['error']}"
    if not reply["finish"]:
        return "the stream ended without a finish reason"
    if reply["text_after_call"]:
        return "answer text followed the tool call"
    kinds = [close["kind"] for close in log["closes"]]
    if not hides:
        return "a close was hidden where the rule does not apply" if kinds else None
    if not kinds:
        return None
    if kinds not in (["close_hidden", "close_released"], ["close_hidden", "close_dropped"]):
        return f"a hidden close has no single outcome: {kinds}"
    called = reply["finish"] in ("tool_calls", "tool_use") or (
        reply["finish"] == "completed" and bool(reply["calls"])
    )
    if kinds[1] == "close_released":
        valid = all(
            name in tools and arguments is not None and set(tools[name]) <= set(arguments)
            for name, arguments in reply["calls"]
        )
        return None if called and reply["calls"] and valid else "a release without a valid call"
    if reply["calls"] or log["stop_cause"] != "content_close":
        return "a dropped close did not end like a content close"
    if reply["finish"] not in ("stop", "end_turn", "completed"):
        return f"a dropped close finished as {reply['finish']}"
    return None


def problem(case, reply, log):
    """The rule, and what a forced close adds: it must have happened, after one sentence."""
    if found := rule_problem(case.hides, {"read_file": ["path"]}, reply, log):
        return found
    if not reply["scores_match_text"]:
        return "Chat logprobs do not match the published text"
    if case.hides and not log["closes"]:
        # No token matched, so the reply shows nothing about the rule; missing_evidence() covers it.
        return None
    if not case.hides and log["stop_cause"] != "content_close":
        return "the forced close did not end the turn"
    ended_at_close = not case.hides or log["closes"][-1]["kind"] == "close_dropped"
    if ended_at_close and not reply["text"].endswith((".", "!", "?")):
        return "text after the close reached the client"
    return None


def missing_evidence(results):
    """What no reply exercised; the model decides whether a call follows."""
    missing = [
        f"no call followed a hidden close on {protocol}"
        for protocol in PROTOCOLS
        if not any(
            result["outcome"] == "close_released"
            for name, result in results.items()
            if name.startswith(f"work-{protocol}")
        )
    ]
    if not any(result["outcome"] for name, result in results.items() if name.startswith("done-")):
        missing.append("no close was forced in a finished task")
    if not any(result.get("next_cached") for result in results.values()):
        missing.append("no next turn checked the prefix cache")
    return missing


@contextmanager
def server(output, config, force, deadline):
    gate.check_memory()
    output.mkdir()
    argv = [str(gate.VERIFIED / "ninfer-serve"), *config["argv"][1:]]
    env = {k: v for k, v in os.environ.items() if not k.startswith("NINFER_DEEPSEEK_")}
    if force:
        env[FORCE] = "1"
    for key, value in {
        "--host": "127.0.0.1",
        "--speculation-log": str(output / "speculation.jsonl"),
        "--expert-route-profile": str(output / "routes.json"),
        "--request-log-jsonl": str(output / "requests.jsonl"),
    }.items():
        argv[argv.index(key) + 1] = value
    print(f"Starting the {'forcing' if force else 'production'} server: {output}", flush=True)
    with gate.workload(["nice", "-n", "-10", *argv], output / "server.log", env=env) as process:
        gate.ready(process, min(deadline, time.monotonic() + 3 * 60))
        yield
        if process.poll() is not None:
            raise RuntimeError(f"server exited during the run: {process.returncode}")


def exchange(protocol, request, path, deadline):
    url, payload = request
    with connection(url, deadline) as conn:
        conn.request("POST", url, json.dumps(payload), {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            raw = response.read()
            if response.status != 200:
                raise RuntimeError(f"{path.name}: HTTP {response.status}")
    path.write_bytes(raw)
    return read_reply(protocol, gate.stream_events(raw))


def next_turn(case, reply, attempt=0):
    """The request a client sends after running the released call; it never saw the close."""
    text = [("assistant", reply["text"])] if reply["text"] else []
    path = reply["calls"][0][1]["path"]
    return case.request([*text, ("call", (path, FILE))], attempt)


def summary(reply, log):
    """Counts and labels only."""
    outcome = log["closes"][-1] if log["closes"] else {}
    return {
        "finish": reply["finish"],
        "error": reply["error"],
        "stop_cause": log["stop_cause"],
        "text_bytes": len(reply["text"].encode()),
        "calls": len(reply["calls"]),
        "completion_tokens": log["completion_tokens"],
        "outcome": outcome.get("kind"),
        "cause": outcome.get("cause"),
        "tokens_after_close": outcome.get("hidden_close", {}).get("following_tokens"),
    }


def finished_task(reply, log):
    """What one finished-task control did after its answer, for reading; the prompts are synthetic."""
    return {
        "went_on_to_call": bool(reply["calls"]),
        "calls": [{"tool": name, "arguments": arguments} for name, arguments in reply["calls"]],
        "outcome": log["closes"][-1]["kind"] if log["closes"] else "no close",
        "text": reply["text"],
    }


def close_part(output, config, deadline, attempt=0):
    """Force closes. The model's own choices are reported apart from the failures."""
    results, finished = {}, {}
    log_path = output / "requests.jsonl"
    with server(output, config, True, deadline):
        limit = min(deadline - 20, time.monotonic() + 120)

        def run(case):
            path = output / f"{case.name}.sse"
            reply = exchange(case.protocol, case.request(attempt=attempt), path, limit)
            follow = None
            if case.kind == "work" and len(reply["calls"]) == 1 and reply["calls"][0][1]:
                path = output / f"{case.name}-next.sse"
                follow = exchange(case.protocol, next_turn(case, reply, attempt), path, limit)
            return reply, follow

        # One case per lane: the next turn then finds the lane of its own previous turn retained.
        lanes = int(config["argv"][config["argv"].index("--max-concurrency") + 1])
        with ThreadPoolExecutor(lanes) as pool:
            replies = dict(zip((case.name for case in CASES), pool.map(run, CASES), strict=True))
            replies |= zip((case.name for case in MORE_DONE), pool.map(run, MORE_DONE), strict=True)
    # The server has stopped, so its log is complete.
    logged = server_view(log_path)
    for case in [*CASES, *MORE_DONE]:
        reply, follow = replies[case.name]
        log = logged.get(reply["id"])
        if log is None:
            results[case.name] = {"outcome": None, "problem": f"not completed: {reply['error']}"}
            continue
        result = summary(reply, log) | {"problem": problem(case, reply, log)}
        if follow and (after := logged.get(follow["id"])):
            # The next prompt diverges from the lane at the hidden close, so it must resume at the
            # turn checkpoint: the previous prompt without its last token.
            result["next_cached"] = after["cached_tokens"]
            expected = log["prompt_tokens"] - 1
            if result["outcome"] == "close_released" and after["cached_tokens"] != expected:
                result["problem"] = result["problem"] or (
                    f"the next turn reused {after['cached_tokens']} tokens, not {expected}"
                )
        results[case.name] = result
        print(f"{case.name}: {result}", flush=True)
        if case.kind == "done":
            finished[case.name] = finished_task(reply, log)
    called = [name for name, task in finished.items() if task["went_on_to_call"]]
    print(f"Finished tasks that went on to a call: {len(called)} of {len(finished)}")
    for name, task in finished.items():
        print(f"  {name}: {task['outcome']}, calls {task['calls']}, text {task['text']!r}")
    failed = [f"{name}: {r['problem']}" for name, r in results.items() if r["problem"]]
    missing = missing_evidence(results)
    if missing:
        print(f"NOT EXERCISED, run the part again: {'; '.join(missing)}", flush=True)
    return {"cases": results, "finished_tasks": finished, "not_exercised": missing}, failed


def private_draws(name, case, prompt, output, start, deadline):
    """Draws of one prompt: the recorded seed first, then seeds derived from it."""
    replies, began = [], None
    while began is None or time.monotonic() < min(began + PRIVATE_DRAW_SECONDS, deadline - 150):
        index = len(replies)
        if began is None:
            start.wait(timeout=30)
            began = time.monotonic()
        seed = case["seed"] if index == 0 else (case["seed"] + index * 7919) % 2**63
        payload = prompt | {"seed": seed, "max_tokens": PRIVATE_TOKENS, "stream": True}
        payload["stream_options"] = {"include_usage": True}
        path = output / f"{name}-{index:02}.sse"
        replies.append(exchange("chat", (PATHS["chat"], payload), path, deadline))
        if case["single"]:
            break
    return replies


def private_part(output, config, deadline, force):
    """Draw the recorded prompts; only counts and labels leave the private directory."""
    cases = json.loads(Path("/private-cases", PRIVATE_CASES).read_bytes())
    prompts = {}
    for name, case in cases.items():
        raw = Path("/private-cases", f"{name}.request.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != case["sha256"]:
            raise RuntimeError(f"recorded request {name} changed")
        prompts[name] = json.loads(raw)
    output = Path("/private-runs", output.name)
    with server(output, config, force, deadline):
        limit = deadline - 20
        start = threading.Barrier(len(cases))
        with ThreadPoolExecutor(len(cases)) as pool:
            tasks = {
                name: pool.submit(
                    private_draws,
                    name,
                    case | {"single": force},
                    prompts[name],
                    output,
                    start,
                    limit,
                )
                for name, case in cases.items()
            }
            replies = {name: task.result() for name, task in tasks.items()}
    logged = server_view(output / "requests.jsonl")
    draws, failed = {}, []
    for name, drawn in replies.items():
        tools = {
            tool["function"]["name"]: tool["function"].get("parameters", {}).get("required", [])
            for tool in prompts[name]["tools"]
        }
        for index, reply in enumerate(drawn):
            label = f"{name}-{index:02}"
            if (log := logged.get(reply["id"])) is None:
                failed.append(f"{label}: not completed: {reply['error']}")
                continue
            draws[label] = summary(reply, log)
            if found := rule_problem(True, tools, reply, log):
                failed.append(f"{label}: {found}")
    totals = Counter(
        f"{draw['outcome']} ({draw['cause']})" if draw["outcome"] else "no close"
        for draw in draws.values()
    )
    print(f"{len(draws)} draws: {dict(totals)}; replies in {RUNS_DIR / output.name}", flush=True)
    if force and not any(draw["outcome"] for draw in draws.values()):
        failed.append("no close was forced")
    return {"totals": dict(totals), "draws": draws}, failed


def loops_part(output, config, deadline):
    output.mkdir()
    results, log = loops.run_phases(output, config, deadline)
    failed = [f"{name}: {r['problem']}" for name, r in results.items() if r["problem"]]
    return {"cases": results, "loop_events": log}, failed + loops.missing_evidence(results)


def run_part(part, output, config, deadline):
    if part == "loops":
        return loops_part(output, config, deadline)
    if part == "close":
        return close_part(output, config, deadline)
    return private_part(output, config, deadline, part == "private-forced")


def launch_argv(config, parts):
    argv = loops.launch_argv(config)
    image = argv.index(config["image"])
    mounts = []
    if any(part.startswith("private") for part in parts):
        for source, inside, mode in (
            (CASES_DIR, "/private-cases", ",readonly"),
            (RUNS_DIR, "/private-runs", ""),
        ):
            mounts += ["--mount", f"type=bind,src={source},dst={inside}{mode}"]
    cap = 60 * sum(PARTS[part][1] for part in parts)
    # The last argument of the base command is its own time limit.
    return [
        *argv[:image],
        *mounts,
        *argv[image:-1],
        str(cap),
        *(f"--only={part}" for part in parts),
    ]


def host(dry_run, parts):
    def unfinished():
        return [part for part in parts if not (ROOT / f"{part}.json").is_file()]

    if not dry_run and unfinished():
        gate.check_production()
    gate.check_memory()
    config = loops.plan()
    if dry_run:
        report = {
            "plan": config,
            "parts": {
                part: dict(zip(("estimate_min", "cap_min"), PARTS[part], strict=True))
                for part in parts
            },
            "close_cases": [case.name for case in CASES],
            "docker": launch_argv(config, parts),
        }
        print(json.dumps(report, indent=2))
        return
    os.umask(0o077)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "campaign.lock").open("a") as campaign:
        fcntl.flock(campaign, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = ROOT / "plan.json"
        if not path.exists():
            atomic_json(path, config)
        elif json.loads(path.read_text()) != config:
            raise RuntimeError(
                "saved campaign has different inputs; archive it before starting another"
            )
        if any(part.startswith("private") for part in parts):
            RUNS_DIR.mkdir(exist_ok=True)
        while todo := unfinished():
            gate.check_production()
            gate.check_memory()
            if not gate.locks_free():
                time.sleep(5)
                continue
            code = subprocess.run(launch_argv(config, todo), check=False).returncode
            if code == 75:
                time.sleep(5)
                continue
            if code != 0 or unfinished():
                raise RuntimeError(f"gate stopped ({code}) in {', '.join(todo)}; see {ROOT}")
        for part in parts:
            print(ROOT / f"{part}.json")


def worker(parts, root=Path("/ab")):
    started = time.monotonic()
    os.umask(0o022)
    for fd, lock in zip(gate.FDS, ("queue", "gpu"), strict=True):
        if not os.path.samestat(os.fstat(fd), Path(f"/locks/{lock}").stat()):
            raise RuntimeError(f"GPU lock FD {fd} not inherited")
    gate.check_memory()
    config = json.loads((root / "plan.json").read_text())
    if config["gate_sha256"] != gate_sources():
        raise RuntimeError("campaign gate scripts changed")
    copy = gate.VERIFIED / "ninfer-serve"
    copy.write_bytes((loops.BUILD / gate.SERVER).read_bytes())
    copy.chmod(0o555)
    for path, key in (
        (copy, "server_sha256"),
        (config["argv"][1], "artifact_sha256"),
        (config["engram"], "engram_sha256"),
    ):
        print(f"Verifying {path}", flush=True)
        if gate.digest(path) != config[key]:
            raise RuntimeError(f"SHA-256 mismatch: {path}")
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=root))
    failures = []
    limit = started - 30
    for part in parts:
        # Time that an earlier part did not use stays available.
        limit += 60 * PARTS[part][1]
        if part.startswith("private"):
            os.umask(0o077)
        output = attempt.with_name(f"{attempt.name}-{part}")
        result, failed = run_part(part, output, config, limit)
        atomic_json(attempt / f"{part}.json", result | {"problems": failed})
        if failed:
            failures += [f"{part}: {item}" for item in failed]
        else:
            atomic_json(
                root / f"{part}.json", {"status": "pass", "attempt": attempt.name, **result}
            )
    print(f"finished in {(time.monotonic() - started) / 60:.1f} min", flush=True)
    if failures:
        raise RuntimeError(f"close-continue check failed ({'; '.join(failures)}); see {attempt}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--only",
        action="append",
        choices=PARTS,
        help=f"run only this part; repeatable (default: {', '.join(DEFAULT_PARTS)})",
    )
    args = parser.parse_args()
    parts = [part for part in PARTS if part in (args.only or DEFAULT_PARTS)]
    if args.worker:

        def stop(signum, _frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, stop)
        worker(parts)
        return
    try:
        host(args.dry_run, parts)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"DeepSeek close-continue gate: {error}\n")


if __name__ == "__main__":
    main()
