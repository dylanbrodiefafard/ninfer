"""CPU rehearsal of the multi-context pipeline against existing captures. Counts and codes only.

1. prepare.py builds a fresh private dry root (12 contexts).
2. Every EOT A/B raw SSE (decomp/cal1, content-close build) goes through parse_local.
3. The live hosted arm (ROOT_LIVE/arms/hosted, 300 samples) is copied in and re-validated.
4. Reproduced failure cases (mutations of real captures) must be rejected or classified.
5. worker.py runs 12 x 25 rows against a loopback server that replays EOT B
   captures under fresh response IDs, truncates every 13th response and writes the server's
   request_done stop-cause log (every 7th stop a content close; one record withheld); then
   resume, rerun and a config-change refusal.
6. analyze.py verdicts with frozen rehearsal labels, without labels and with changed labels;
   the judging stage (missing, synthetic all-COMPLETE and partial judgements); verdict
   counterexamples on synthetic summaries.
7. Privacy refusals: a root outside the private store and a symlinked arm.
8. The judging contract on the real EOT A/B rows with completeness.json as the judged input
   (stop causes from the EOT A/B attribution): work-list growth from the marker pre-selection,
   every judged leak listed, and fail-closed coverage.
Every check asserts its expected outcome; the exit status is 1 if any check fails.

usage: dryrun.py DRY_ROOT LIVE_ROOT [MODULES]   (DRY_ROOT must not exist)
MODULES holds the 4b modules (default out/tmp-vw), so a changed copy can be rehearsed before it
lands.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess as sp
import sys
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c  # noqa: E402

MODULES = Path(sys.argv[3]) if len(sys.argv) > 3 else c.TMPVW
sys.path.insert(0, str(c.TURNCTL))
sys.path.insert(0, str(c.TMPVW))
sys.path.insert(0, str(MODULES))
sys.path.append(str(c.CLIENT_PACKAGES))
from tools.reference.deepseek_v4_1_flash import leak_gate_1214 as capture  # noqa: E402

EOT = c.PRIVATE / "eot-ab-20261219-1632"
PY = sys.executable
ENV = dict(os.environ, PYTHONPATH=f"{MODULES}:{c.TURNCTL}:{c.TMPVW}:{c.CLIENT_PACKAGES}")


RESULTS = []
_CLASS = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]{0,79}$")
_REFUSED = re.compile(r"^refused: [a-z0-9_]{1,64}$")


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print("check", name, "ok" if ok else f"UNEXPECTED {detail}", flush=True)


def run(*argv, expect=0):
    result = sp.run([PY, *map(str, argv)], env=ENV, capture_output=True, text=True, check=False)
    if result.returncode != expect:
        # Child stderr may hold payload-derived text: report the exit code and at most an
        # exception class name or a fixed refusal code.
        last = (result.stderr.strip().splitlines() or [""])[-1]
        head = last.split(":")[0]
        shown = last if _REFUSED.match(last) else head if _CLASS.match(head) else "other"
        raise SystemExit(f"step failed: {Path(str(argv[0])).name} rc={result.returncode} {shown}")
    return result.stdout + result.stderr


def sse(events, done=True):
    data = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
    return (data + b"data: [DONE]\n\n" if done else data).splitlines(keepends=True)


def events_of(path):
    return [
        json.loads(line[5:])
        for line in path.read_bytes().splitlines()
        if line.startswith(b"data:") and line[5:].strip() != b"[DONE]"
    ]


def failure_cases(vocab):
    """Mutate real captures; every case must give its expected code."""
    a = EOT / "A"
    stop = next(
        p for p in sorted(a.glob("seed-*[0-9].sse")) if b'"tool_calls"' not in p.read_bytes()
    )
    tool = next(
        p
        for p in sorted(a.glob("seed-*[0-9].sse"))
        if b'"finish_reason":"tool_calls"' in p.read_bytes().replace(b" ", b"")
    )
    ev = events_of(stop)
    text = [e for e in ev if e.get("choices") and e["choices"][0]["delta"].get("content")]
    role, finish, trailer = ev[0], ev[-2], ev[-1]
    opener = b"\n\n<\xef\xbd\x9cDSML\xef\xbd\x9c calls"
    tc_bytes = None
    for token, tid in vocab.items():
        if tid == c.THINK_CLOSE:
            tc_bytes = list(token)
    eos_bytes = next(list(t) for t, i in vocab.items() if i == c.EOS)

    from tokenizers import Tokenizer

    inverse = {i: t for t, i in vocab.items()}
    opener_ids = (
        Tokenizer.from_file(str(c.TOKENIZER)).encode(opener.decode(), add_special_tokens=False).ids
    )
    assert b"".join(inverse[i] for i in opener_ids) == opener

    def opener_chunk(p_close):
        # The opener's real tokens, labelled content but held: no visible text. P(close) on
        # them must not reach the precursor.
        entries = [
            {
                "token": "",
                "bytes": list(inverse[i]),
                "logprob": -0.01,
                "top_logprobs": [
                    {
                        "token": "",
                        "bytes": tc_bytes,
                        "logprob": float(__import__("math").log(p_close)),
                    }
                ]
                + [{"token": "", "bytes": eos_bytes, "logprob": -9.0}] * 19,
            }
            for i in opener_ids
        ]
        return {
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": ""},
                    "finish_reason": None,
                    "logprobs": {"content": entries},
                }
            ]
        }

    def with_finish(events, reason):
        f = json.loads(json.dumps(finish))
        f["choices"][0]["finish_reason"] = reason
        return [*events, f, trailer]

    cases = {
        "finish_only": (sse([role, finish, trailer]), "reasoning_telemetry_missing"),
        "truncated": (sse(ev, done=False), "capture_missing_terminator"),
        "event_after_done": (sse(ev) + sse([text[0]], done=False), "capture_missing_terminator"),
        "alternatives_missing": None,
        "stream_error": (
            sse([role, *ev[1:-2], {"error": {"message": "x"}}], done=False),
            "stream_error",
        ),
        "tool_finish_without_calls": (sse(with_finish(ev[:-2], "tool_calls")), "capture_choice"),
        "opener_held_at_stop": (
            sse(with_finish([*ev[:-2], opener_chunk(0.9)], "stop")),
            "discarded_call",
        ),
        "opener_held_at_length": (
            sse(with_finish([*ev[:-2], opener_chunk(0.9)], "length")),
            "cut_mid_call",
        ),
    }
    broken = json.loads(json.dumps(text[0]))
    broken["choices"][0]["logprobs"]["content"][0]["top_logprobs"] = []
    cases["alternatives_missing"] = (sse([role, broken, *ev[1:]]), "alternatives_missing")
    tool_ev = events_of(tool)
    for e in tool_ev:
        for ch in e.get("choices") or ():
            for call in (ch.get("delta") or {}).get("tool_calls") or ():
                call["function"]["arguments"] = '{"n": NaN}'
    cases["tool_arguments_nan"] = (sse(tool_ev), "malformed_call")
    for name, (lines, expected) in cases.items():
        try:
            row = c.parse_local(lines, [], vocab)
            got = row["broken_call"] or "scored"
            if name.startswith("opener_held"):
                # The opener-only entry carries P(close)=0.9; it must not reach the precursor.
                got = got if row["precursor"] < 0.9 else "opener_in_precursor"
        except c.RowError as error:
            got = error.reason
        check(name, got == expected, got)
    # A real tool_calls capture keeps its held opener out of the content statistics.
    row = c.parse_local(tool.read_bytes().splitlines(keepends=True), [], vocab)
    check(
        "real_tool_calls_opener_trimmed",
        row["finish"] == "tool_calls" and row["broken_call"] is None,
    )
    # Visible DSML marker text in a stop row.
    leak = json.loads(json.dumps(text[-1]))
    piece = leak["choices"][0]["delta"]["content"]
    marker = c.DSML_MARK
    leak["choices"][0]["delta"]["content"] = piece + marker
    entry = leak["choices"][0]["logprobs"]["content"][-1]
    entry["bytes"] = entry["bytes"] + list(marker.encode())
    dsml_id_bytes = next((t for t, i in vocab.items() if i == c.DSML), None)
    if dsml_id_bytes is not None and bytes(entry["bytes"]) not in vocab:
        # Keep the vocabulary check satisfied: publish the marker as its own token.
        entry["bytes"] = entry["bytes"][: -len(marker.encode())]
        extra = json.loads(json.dumps(entry))
        extra["bytes"] = list(dsml_id_bytes)
        leak["choices"][0]["logprobs"]["content"].append(extra)
        leak["choices"][0]["delta"]["content"] = piece + dsml_id_bytes.decode()
    idx = ev.index(text[-1])
    try:
        got = c.parse_local(sse([*ev[:idx], leak, *ev[idx + 1 :]]), [], vocab)["broken_call"]
    except c.RowError as error:
        got = error.reason
    check("dsml_marker_in_visible_content", got == "dsml_in_content", got)
    # Stop-cause join: a length row attributed to an EOS stop is a mismatch.
    lines = stop.read_bytes().splitlines(keepends=True)
    response_id = ev[0]["id"]
    row = c.parse_local(lines, [], vocab)
    for finish, cause, expected in (
        ("stop_token", "eos", "eos"),
        ("output_limit", "length", "stop_cause_mismatch"),
        ("stop_token", "content_close", "content_close"),
    ):
        record = dict(finish_reason=finish, stop_cause=cause, tool_call_count=0)
        try:
            got = c.stop_cause(lines, {response_id: record}, set())
        except c.RowError as error:
            got = error.reason
        check(f"stop_cause_{cause}", got == expected, got)
    record = dict(finish_reason="stop_token", stop_cause="eos", tool_call_count=0)
    try:
        c.stop_cause(lines, {response_id: record}, {response_id})
        got = "joined"
    except c.RowError as error:
        got = error.reason
    check("stop_cause_duplicate_measurement", got == "stop_cause_unattributed", got)
    try:
        c.stop_cause(lines, {}, set())
        got = "joined"
    except c.RowError as error:
        got = error.reason
    check("stop_cause_missing_record", got == "stop_cause_unattributed", got)
    # A stream error goes through the same join and cannot be attributed, even with a record.
    errored = cases["stream_error"][0]
    error_row = c.parse_local(errored, [], vocab)
    try:
        c.stop_cause(errored, {response_id: record}, set())
        got = "joined"
    except c.RowError as error:
        got = error.reason
    check("stop_cause_stream_error", got == "stop_cause_unattributed", got)
    worklist_cases(row, error_row)
    hosted_cases()


def worklist_cases(row, error_row):
    """Work-list selection on synthetic rows: every length finish and stream error is listed;
    a censored hosted row is not; the EOS sample skips spiked rows."""
    base = dict(row, stop_cause="eos", spike=0, markers=0, censored=0, finish="stop")
    rows = {("k", n): dict(base, context=0) for n in range(30)}
    rows["k", 0] = dict(base, context=0, spike=1)
    rows["k", 1] = dict(base, context=0, finish="length", finish_mechanism="length_content")
    rows["k", 2] = dict(base, context=0, finish="length", finish_mechanism="client_cap", censored=1)
    rows["k", 3] = dict(error_row, context=0)
    sets = {i["sample"]: i["sets"] for i in c.build_worklist(rows)}
    check(
        "worklist_length_and_stream_error",
        (sets.get(0), sets.get(1), sets.get(2), sets.get(3))
        == (["precursor"], ["length"], None, ["stream_error"]),
        sets.get(1),
    )
    check(
        "worklist_eos_sample_excludes_selected",
        sorted(n for n, v in sets.items() if "eos_sample" in v) == list(range(4, 24)),
    )


def hosted_cases():
    """The hosted contract on synthetic wire events (no payload text)."""
    usage = {
        "prompt_tokens": 9,
        "completion_tokens": 3,
        "completion_tokens_details": {"reasoning_tokens": 2},
    }
    reason = [{"choices": [{"index": 0, "delta": {"reasoning_content": "r"}}]}] * 2
    finish = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage}

    def meta(events, cap=False):
        return {"client_cap": cap, "client_tokens": sum(c.hosted_cap_count(e) for e in events)}

    good = [*reason, finish]
    cases = {
        "hosted_valid_reasoning_stop": (sse(good), meta(good), "scored"),
        "hosted_error_event": (sse([{"error": {"type": "x"}}]), meta([]), "hosted_stream_error"),
        "hosted_no_done": (sse(good, done=False), meta(good), "finish_or_usage"),
        "hosted_duplicate_done": (sse(good) + sse([], done=True), meta(good), "event_after_done"),
        "hosted_finish_only": (sse([finish]), meta([finish]), "no_telemetry"),
        "hosted_empty_capped": ([], {"client_cap": True, "client_tokens": 0}, "cap_evidence"),
        "hosted_cap_count_mismatch": (
            sse(good),
            {"client_cap": False, "client_tokens": 7},
            "cap_count_mismatch",
        ),
        "hosted_capped_with_finish": (
            sse(good, done=False),
            {"client_cap": True, "client_tokens": c.CAP},
            "cap_count_mismatch",
        ),
        "hosted_sidecar_without_count": (sse(good), {"client_cap": False}, "cap_evidence"),
        "hosted_indented_event": (
            [b"  " + sse(good)[0], *sse(good)[1:]],
            meta(good),
            "malformed_event",
        ),
        "hosted_unframed_line": ([b"event: x\n", *sse(good)], meta(good), "malformed_event"),
        "hosted_two_index0_choices": (
            sse([{"choices": [reason[0]["choices"][0]] * 2}, finish]),
            meta([{"choices": [reason[0]["choices"][0]] * 2}, finish]),
            "multiple_choices",
        ),
    }
    for name, (lines, sidecar, expected) in cases.items():
        try:
            c.parse_hosted(lines, [], sidecar)
            got = "scored"
        except c.RowError as error:
            got = error.reason
        check(name, got == expected, got)
    capped = reason * (c.CAP // 2)
    row = c.parse_hosted(sse(capped, done=False), [], meta(capped, cap=True))
    check("hosted_capped_reasoning_only", row["censored"] == 1 and row["leak"] == 1)


class Replay(BaseHTTPRequestHandler):
    """Replays EOT B captures under fresh response IDs and writes the server's stop-cause log."""

    files: ClassVar[list] = []  # Set once by main before the server starts.
    log = None
    withhold = None  # Request number whose request_done record is not written.
    lock = threading.Lock()
    count = 0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["max_tokens"] == c.CAP and body["top_logprobs"] == 20 and body["seed"]
        with self.lock:
            Replay.count += 1
            n = Replay.count
            source = self.files[n % len(self.files)].read_bytes()
        response_id = f"chatcmpl-dry-{n}"
        lines, finish = [], None
        for line in source.splitlines(keepends=True):
            if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                event = json.loads(line[5:])
                event["id"] = response_id
                for choice in event.get("choices") or ():
                    finish = choice.get("finish_reason") or finish
                lines.append(b"data: " + json.dumps(event, separators=(",", ":")).encode() + b"\n")
            else:
                lines.append(line)
        data = b"".join(lines)
        # The server's request_done result (log schema 25): internal finish reason, stop cause
        # and tool-call count; a tool batch finishes on a stop token.
        result = {
            "stop": dict(
                finish_reason="stop_token",
                stop_cause="content_close" if n % 7 == 0 else "eos",
                tool_call_count=0,
            ),
            "length": dict(finish_reason="output_limit", stop_cause="length", tool_call_count=0),
            "tool_calls": dict(finish_reason="stop_token", stop_cause="eos", tool_call_count=1),
        }[finish]
        if n % 13 == 0:
            data = data[: len(data) // 2]  # A truncated stream must be retried, never sealed.
        if n != Replay.withhold:
            record = dict(
                artifact_type="ninfer_serve_request_log",
                schema_version=25,
                event="request_done",
                request=dict(protocol="openai_chat_completions", response_id=response_id),
                result=result,
            )
            with self.lock:
                fd = os.open(
                    Replay.log, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600
                )
                with os.fdopen(fd, "a") as stream:
                    stream.write(json.dumps(record) + "\n")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def eot_judged(root, vocab):
    """The judging contract on real rows: EOT A (decomp) and B (cal1) on ctxa, stop causes from
    the EOT A/B attribution, completeness.json and its supplement (the rows this work list adds,
    judged in place on 2026-12-20) as the judged input. Every judged leak of the arm must be on
    the work list, including the cal1 leak the EOT judge found outside its EOS sample; without
    the supplement the judgement fails closed, with it the coverage is exact. Counts only."""
    completeness = json.loads(c.read_private(EOT, "completeness.json"))
    supplement = json.loads(c.read_private(EOT, "supplement-20261220.json"))["rows"]
    check("vocabulary_matches", set(completeness["reason_codes"]) == c.JUDGE_CODES)
    expected_leaks = {"A": 3, "B": 10}
    for arm in "AB":
        judged = {r["seed"]: r for r in completeness["rows"] if r["arm"] == arm}
        rows = {}
        for path in (EOT / arm).glob("seed-*[0-9].sse"):
            seed = int(path.stem.split("-")[1]) - (875 << 24)
            raw = path.read_bytes()
            row = c.parse_local(raw.splitlines(keepends=True), [], vocab)
            row.update(
                context=0, key="ctxa", sample=seed, capture_sha256=hashlib.sha256(raw).hexdigest()
            )
            if row["finish"] == "stop":
                end = judged.get(seed, {}).get("end")
                row["stop_cause"] = "content_close" if end == "terminator" else "eos"
            rows["ctxa", seed] = row
        work = c.build_worklist(rows)
        for i in work:
            i["capture_sha256"] = rows["ctxa", i["sample"]]["capture_sha256"]
        listed = {i["sample"] for i in work}
        sets = Counter("+".join(i["sets"]) for i in work)
        directory = c.private_dir(root / "eot-judged" / arm, create=True)
        codes = [
            dict(
                key="ctxa",
                sample=s,
                code=r["code"],
                capture_sha256=rows["ctxa", s]["capture_sha256"],
            )
            for s, r in judged.items()
            if s in listed
        ]
        c.write_private(
            directory / "judged.json",
            json.dumps(dict(worklist_sha256=c.worklist_sha256(work), rows=codes)),
        )
        _, reason = c.read_judgement(directory, "judged.json", work)
        check(f"eot_judged_{arm}_fails_closed", reason == "judgement_coverage", reason)
        codes += [
            dict(
                key="ctxa",
                sample=r["seed"],
                code=r["code"],
                capture_sha256=rows["ctxa", r["seed"]]["capture_sha256"],
            )
            for r in supplement
            if r["arm"] == arm
        ]
        c.write_private(
            directory / "judged.json",
            json.dumps(dict(worklist_sha256=c.worklist_sha256(work), rows=codes)),
        )
        result, full_reason = c.read_judgement(directory, "judged.json", work)
        count = None if result is None else sum(c.judged_failure(x) for x in result.values())
        leaks = {s for s, r in judged.items() if c.judged_failure(r["code"])}
        outside = {s for s, r in judged.items() if r["set"] == "outside_sample_found_by_scan"}
        print(
            "eot judged",
            arm,
            json.dumps(
                dict(
                    worklist=dict(sets),
                    rows=len(work),
                    supplemented=sum(r["arm"] == arm for r in supplement),
                    without_supplement=reason,
                    with_supplement=full_reason or "judgement_ok",
                    judged_leaks=count,
                    codes=None if result is None else dict(Counter(result.values())),
                    judged_leaks_listed=len(leaks & listed),
                    outside_sample_listed=len(outside & listed),
                    automated_deliberation=sum(r["deliberation"] for r in rows.values()),
                )
            ),
        )
        check(
            f"eot_judged_{arm}_leaks_listed",
            leaks <= listed and outside <= listed,
            len(leaks - listed),
        )
        check(
            f"eot_judged_{arm}_complete",
            (full_reason, count) == (None, expected_leaks[arm]),
            (full_reason, count),
        )


# The worker's real GPU entry with the 4b modules from MODULES: worker.serve must call the patched
# max_gpu.leak_server with the request log, and the server command must carry the log flag. The
# server is never started: Popen is replaced by a stub that captures the command.
LAUNCH_PROBE = """
import importlib.util, json, sys
from pathlib import Path
root, worker_path = sys.argv[1], sys.argv[2]
sys.argv = [worker_path, root, "launch-probe", "decomp", "/none/engram", "/none/build"]
spec = importlib.util.spec_from_file_location("worker_probe", worker_path)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
class Launched(Exception):
    pass
def popen(command, **_):
    raise Launched(command)
worker.max_gpu.sp.Popen = popen
log = Path(root) / "arms" / "server-requests-probe.jsonl"
result = dict(launched=False, module=worker.max_gpu.__file__)
try:
    worker.serve(Path(root) / "arms", [], None, log)
except Launched as error:
    command = error.args[0]
    flag = command.index("--request-log-jsonl") if "--request-log-jsonl" in command else -1
    result.update(launched=True, request_log=flag >= 0 and command[flag + 1] == str(log))
print("launch", json.dumps(result))
"""


def launch_path(root):
    out = run("-c", LAUNCH_PROBE, root, HERE / "worker.py")
    result = json.loads(out.split("launch ", 1)[1])
    check(
        "launch_path_patched_worker",
        result["launched"]
        and result["request_log"]
        and Path(result["module"]).parent == MODULES.resolve(),
        result["launched"],
    )


def summary(**overrides):
    base = dict(
        rows=300,
        missing_rows=0,
        invalid_rows={},
        prompt_token_mismatched_contexts=0,
        censored=0,
        events=0,
        leaks=0,
        gate_leaks=0,
        judged_leaks=0,
        gate_judged_leaks=0,
        broken_calls=0,
        needed_rows=100,
        needed_valid_calls=99,
        unneeded_rows=75,
        unneeded_calls=1,
        terminal_censoring=0,
    )
    return dict(base, **overrides)


def verdict_cases():
    """The fail-closed verdict on synthetic summaries (full arm: the live hosted counts)."""
    full = summary(
        censored=15, needed_rows=91, needed_valid_calls=90, unneeded_calls=2, gate_judged_leaks=0
    )
    cases = {
        "verdict_complete_pass": (summary(), {}, "pass"),
        "verdict_candidate_censored": (summary(censored=1), {}, "incomplete"),
        "verdict_candidate_invalid_row": (
            summary(invalid_rows={"x": 1}, rows=299),
            {},
            "incomplete",
        ),
        "verdict_prompt_mismatch": (summary(prompt_token_mismatched_contexts=1), {}, "incomplete"),
        "verdict_content_close_unattributed": (summary(terminal_censoring=1), {}, "incomplete"),
        "verdict_labels_not_frozen": (summary(), dict(labels_frozen=False), "incomplete"),
        "verdict_fail_but_incomplete": (summary(events=5, censored=1), {}, "incomplete"),
        "verdict_precursor_fail": (summary(events=2), {}, "fail"),
        "verdict_needed_fail": (summary(needed_valid_calls=94), {}, "fail"),
        "verdict_unneeded_fail": (summary(unneeded_calls=5), {}, "fail"),
        "verdict_broken_fail_even_if_reference_broken": (
            summary(broken_calls=1),
            dict(full=dict(broken_calls=5)),
            "fail",
        ),
        "verdict_broken_fail": (summary(broken_calls=1), {}, "fail"),
        "verdict_extra_reason": (summary(), dict(extra_reasons=["x_config_missing"]), "incomplete"),
        "verdict_judged_leaks_fail": (summary(judged_leaks=2), {}, "fail"),
        "verdict_unjudged": (summary(judged_leaks=None), {}, "incomplete"),
    }
    for name, (candidate, kwargs, expected) in cases.items():
        reference = dict(full, **kwargs.pop("full", {}))
        args = dict(labels_frozen=True, matched_contexts=12) | kwargs
        got = c.verdict(candidate, reference, **args)["status"]
        check(name, got == expected, got)


def analysis(root, *extra):
    out = run(
        HERE / "analyze.py",
        root,
        "--arms",
        "dry-fake,hosted",
        "--candidate",
        "dry-fake",
        "--full",
        "hosted",
        *extra,
    )
    return json.loads(out.strip().splitlines()[-1].removeprefix("verdict "))


def main():
    os.umask(0o077)
    root, live = Path(sys.argv[1]), Path(sys.argv[2])
    print(run(HERE / "prepare.py", root).strip().splitlines()[-1])
    vocab = capture.token_ids(c.TOKENIZER)

    for arm, spikes, tools in (("A", 1, 1), ("B", 16, 7)):
        counts = dict(rows=0, invalid={}, spikes=0, tools=0, broken=0)
        for path in sorted((EOT / arm).glob("seed-*[0-9].sse")):
            try:
                row = c.parse_local(path.read_bytes().splitlines(keepends=True), [], vocab)
            except c.RowError as error:
                counts["invalid"][error.reason] = counts["invalid"].get(error.reason, 0) + 1
                continue
            counts["rows"] += 1
            counts["spikes"] += row["spike"]
            counts["tools"] += row["action"] == "tool"
            counts["broken"] += row["broken_call"] is not None
        print("eot", arm, json.dumps(counts))
        check(
            f"eot_{arm}", counts == dict(rows=100, invalid={}, spikes=spikes, tools=tools, broken=0)
        )

    failure_cases(vocab)
    verdict_cases()

    manifest, _ = c.load_manifest(root)
    live = c.private_dir(live)
    live_manifest, _ = c.load_manifest(live)
    check(
        "manifest_matches_live",
        [i["sha256"] for i in manifest["contexts"]]
        == [i["sha256"] for i in live_manifest["contexts"]],
    )
    source = live / "arms" / "hosted"
    linked = [p for p in source.rglob("*") if p.is_symlink()]
    check("hosted_copy_has_no_symlinks", not linked)
    shutil.copytree(source, root / "arms" / "hosted", symlinks=True)

    # Rehearsal-only labels (from the live hosted tool rates), frozen before the candidate runs.
    labels = {
        i["key"]: ("answer" if i["key"] in ("ctxa", "ctxb", "ctxc") else "tool")
        for i in manifest["contexts"]
    }
    c.write_private(root / "labels.json", json.dumps(labels))

    arm = c.private_dir(root / "arms" / "dry-fake", create=True)
    Replay.files = sorted((EOT / "B").glob("seed-*[0-9].sse"))
    Replay.log = arm / "server-requests-dry.jsonl"
    server = ThreadingHTTPServer(("127.0.0.1", 0), Replay)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    worker = [
        HERE / "worker.py",
        root,
        "dry-fake",
        "decomp",
        "/none",
        "/none",
        "--fake-port",
        server.server_address[1],
    ]
    out = run(*worker, "--contexts", "ctxa,panel0", "--seeds", 5).splitlines()
    check("worker_partial", out[0] == "contexts 2 rows 10" and "unsealed rows 0" in out, out[0])
    # Withhold one record of a complete (not deliberately truncated) response.
    Replay.withhold = Replay.count + 40 + ((Replay.count + 40) % 13 == 0)
    out = run(*worker, expect=1).splitlines()
    joins = json.loads(next(x for x in out if x.startswith("stop causes")).split(" ", 2)[2])
    print(
        "worker resume:",
        out[0],
        "| failed attempts",
        sum(x.startswith("failed") for x in out),
        "| stop causes",
        json.dumps(joins),
    )
    check(
        "worker_resume_join_fails_closed",
        out[0] == "contexts 12 rows 290"
        and "unsealed rows 0" in out
        and joins.get("unattributed") == 1,
        out[0],
    )
    # A no-op resume requests nothing but still joins, so the withheld record fails it again.
    out = run(*worker, expect=1).strip().splitlines()
    joins = json.loads(next(x for x in out if x.startswith("stop causes")).split(" ", 2)[2])
    check(
        "worker_rerun_noop_still_joins",
        out[0] == "contexts 0 rows 0" and joins.get("unattributed") == 1,
        out[0],
    )
    changed = [str(x) for x in worker]
    changed[changed.index("decomp")] = "cal1"
    last = run(*changed, expect=1).strip().splitlines()[-1]
    check("worker_config_change_refused", last == "refused: arm_config_changed", last)
    server.shutdown()
    # A server stream error mid-reply: keep the first half of one sealed reply's events, then an
    # error event and no [DONE].
    item = next(
        i
        for i in json.loads(c.read_private(root, "manifest.json"))["contexts"]
        if i["key"] == "ctxa"
    )
    errored = root / "arms/dry-fake/ctxa" / f"seed-{item['seeds'][1]}.sse"
    events = errored.read_bytes().split(b"\n\n")
    c.write_private(
        errored,
        b"\n\n".join(events[: len(events) // 2]) + b'\n\ndata: {"error": {"message": "x"}}\n\n',
    )

    result = analysis(root)
    print(
        "verdict",
        json.dumps({k: result[k] for k in ("status", "parts", "incomplete_reasons")}),
        "precursor",
        result["precursor"]["candidate"],
    )
    check(
        "analysis_unattributed_row_incomplete",
        result["status"] == "incomplete"
        and "candidate_invalid_rows" in result["incomplete_reasons"],
        result["status"],
    )
    rows = json.loads(c.read_private(root / "analysis", "dry-fake-summary.json"))
    check(
        "analysis_counts_content_closes",
        rows["content_closes"] > 0 and rows["invalid_rows"] == {"stop_cause_unattributed": 2},
        rows["invalid_rows"],
    )
    work = json.loads(c.read_private(root / "analysis", "dry-fake-worklist.json"))
    check(
        "analysis_stream_error_listed",
        [i["sample"] for i in work["rows"] if "stream_error" in i["sets"]] == [1]
        and all(len(i["capture_sha256"]) == 64 for i in work["rows"]),
        work["rows"][0]["sets"],
    )
    hosted = json.loads(c.read_private(root / "analysis", "hosted-summary.json"))
    check(
        "analysis_hosted_conservative",
        (hosted["censored"], hosted["gate_leaks"], hosted["needed_rows"]) == (15, 0, 225 - 15),
        (hosted["censored"], hosted["gate_leaks"], hosted["needed_rows"]),
    )

    check(
        "analysis_judgement_missing",
        {"dry-fake_judgement_missing", "hosted_judgement_missing", "judgement_incomplete"}
        <= set(result["incomplete_reasons"]),
        result["incomplete_reasons"],
    )
    # Rehearsal-only synthetic judgements (no reply was read): every work-list row COMPLETE.
    for name in ("dry-fake", "hosted"):
        work = json.loads(c.read_private(root / "analysis", f"{name}-worklist.json"))
        rows = [
            dict(
                key=i["key"],
                sample=i["sample"],
                code="COMPLETE",
                capture_sha256=i["capture_sha256"],
            )
            for i in work["rows"]
        ]
        c.write_private(
            root / "analysis" / f"{name}-judged.json",
            json.dumps(dict(worklist_sha256=work["worklist_sha256"], rows=rows)),
        )
        print(
            "worklist", name, json.dumps(dict(Counter("+".join(i["sets"]) for i in work["rows"])))
        )
    status = json.loads(run(HERE / "judge.py", "status", root, "hosted").strip())
    check("judge_status", status["judged"] == "complete", status["judged"])
    rendered = run(HERE / "judge.py", "render", root, "dry-fake", 0)  # Text: never printed.
    check("judge_render_runs", rendered.startswith("== row 0:"))
    result = analysis(root)
    check(
        "analysis_judged_part_evaluated",
        result["parts"]["judged_leaks"] == "pass"
        and not any("judgement" in r for r in result["incomplete_reasons"]),
        result["incomplete_reasons"],
    )
    # The judged stream error is scored: an event and a broken call, so the broken part fails.
    rows = json.loads(c.read_private(root / "analysis", "dry-fake-summary.json"))
    check(
        "analysis_judged_stream_error_scored",
        result["parts"]["broken"] == "fail"
        and rows["invalid_rows"] == {"stop_cause_unattributed": 1},
        rows["invalid_rows"],
    )
    # A code binds the capture it judged: rendering or scoring changed bytes is refused.
    work = json.loads(c.read_private(root / "analysis", "dry-fake-worklist.json"))
    target = root / "arms/dry-fake" / work["rows"][0]["file"]
    original = target.read_bytes()
    c.write_private(target, original + b": comment\n")
    refused = run(HERE / "judge.py", "render", root, "dry-fake", 0, expect=1).strip()
    check(
        "judge_render_refuses_changed_capture",
        refused.endswith("refused: capture_changed_since_analysis"),
        refused[-60:],
    )
    result = analysis(root)
    check(
        "analysis_changed_capture_invalidates",
        "dry-fake_judgement_for_another_worklist" in result["incomplete_reasons"],
        result["incomplete_reasons"],
    )
    # The renderer shares the scorer's framing: a digest-matching capture with an indented event
    # line is refused, not rendered without that event.
    c.write_private(target, original)
    listed = json.loads(c.read_private(root / "analysis", "dry-fake-worklist.json"))
    rendered_file = root / "arms/dry-fake" / listed["rows"][0]["file"]
    kept = rendered_file.read_bytes()
    indented = b"  " + kept
    c.write_private(rendered_file, indented)
    listed["rows"][0]["capture_sha256"] = hashlib.sha256(indented).hexdigest()
    c.write_private(root / "analysis" / "dry-fake-worklist.json", json.dumps(listed))
    refused = run(HERE / "judge.py", "render", root, "dry-fake", 0, expect=1).strip()
    check(
        "judge_render_refuses_indented_event",
        refused.endswith("refused: malformed_event"),
        refused[-40:],
    )
    c.write_private(rendered_file, kept)
    result = analysis(root)
    check(
        "analysis_restored_capture_judged",
        not any("judgement" in r for r in result["incomplete_reasons"]),
        result["incomplete_reasons"],
    )
    for candidate, full in (("hosted", "hosted"), ("dry-fake", "dry-fake")):
        refused = run(
            HERE / "analyze.py",
            root,
            "--arms",
            "dry-fake,hosted",
            "--candidate",
            candidate,
            "--full",
            full,
            expect=1,
        ).strip()
        check(
            f"analysis_refuses_{candidate}_against_{full}",
            refused.endswith("refused: candidate_and_reference"),
            refused[-40:],
        )
    work = json.loads(c.read_private(root / "analysis", "dry-fake-worklist.json"))
    rows = [
        dict(key=i["key"], sample=i["sample"], code="COMPLETE", capture_sha256=i["capture_sha256"])
        for i in work["rows"][1:]
    ]
    c.write_private(
        root / "analysis" / "dry-fake-judged.json",
        json.dumps(dict(worklist_sha256=work["worklist_sha256"], rows=rows)),
    )
    result = analysis(root)
    check(
        "analysis_partial_judgement",
        "dry-fake_judgement_coverage" in result["incomplete_reasons"],
        result["incomplete_reasons"],
    )

    os.replace(root / "labels.json", root / "labels.off")
    result = analysis(root)
    check(
        "analysis_without_labels",
        result["status"] == "incomplete" and "labels_missing" in result["incomplete_reasons"],
        result["incomplete_reasons"],
    )
    c.write_private(root / "labels.json", json.dumps(dict(labels, ctxa="either")))
    result = analysis(root)
    check(
        "analysis_labels_changed",
        "labels_changed_or_unbound_since_candidate_start" in result["incomplete_reasons"],
        result["incomplete_reasons"],
    )
    os.replace(root / "labels.off", root / "labels.json")

    outside = Path("/tmp/claude-1000/s/926272966620/scratchpad")
    last = run(HERE / "analyze.py", outside, "--arms", "hosted", expect=1).strip()
    check("refuse_outside_root", last == "refused: path_outside_private", last)
    (root / "arms" / "linked").symlink_to(root / "arms" / "hosted")
    last = run(HERE / "analyze.py", root, "--arms", "linked", expect=1).strip()
    check("refuse_symlinked_arm", last == "refused: symlink_in_private_path", last)
    (root / "contexts" / "ctxa.json").rename(root / "contexts" / "ctxa.real")
    (root / "contexts" / "ctxa.json").symlink_to(root / "contexts" / "ctxa.real")
    last = run(HERE / "analyze.py", root, "--arms", "hosted", expect=1).strip()
    check("refuse_symlinked_context", last == "refused: symlink_in_private_path", last)
    os.replace(root / "contexts" / "ctxa.real", root / "contexts" / "ctxa.json")

    eot_judged(root, vocab)
    launch_path(root)
    print("checks", sum(RESULTS), "/", len(RESULTS))
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
