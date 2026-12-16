#!/usr/bin/env python3
"""Prepare or replay three captured requests without executing any tool calls."""

import json
import signal
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

HERE = Path(__file__).resolve().parent
PROGRESS = HERE.parents[2] / "deepseek-loop-progress/out/tmp-progress"
sys.dont_write_bytecode = True
sys.path.insert(0, str(PROGRESS))
# The private fixture reader lives in the neighboring worktree, not on the standard path.
from progress_replay import request_body, run_arms  # noqa: E402

CASES = ("loopa", "loopb", "loopc")
SEED = 2026121601


def requests(model):
    for name in CASES:
        body = request_body(name, False, "xhigh", "plain")
        body.update(
            model=model,
            max_tokens=16384,
            stream=True,
            seed=SEED,
            stream_options={"include_usage": True},
        )
        body.setdefault("thinking_token_budget", 8192)
        yield name, body


def dry_run():
    for name, body in requests("deepseek-refund-offline"):
        print(
            f"{name}: {len(body['messages'])} messages, output {body['max_tokens']}, "
            f"thinking {body['thinking_token_budget']}, seed {SEED}"
        )


def stream_records(response):
    yield {"status": response.status}
    if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
        text = response.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None
        if isinstance(payload, dict) and payload.get("error") is not None:
            yield {"event": payload}
        else:
            yield {"error": f"expected an SSE response (HTTP {response.status}): {text}"}
        return
    for kind, event in run_arms.sse_data(response):
        if event == "[DONE]":
            yield {"done": True}
            return
        payload = json.loads(event)
        if not isinstance(payload, dict):
            raise ValueError("expected a Chat Completions event object")
        yield {"event": payload, "event_name": kind}
        if payload.get("error") is not None:
            return


def sample(body, open_response):
    payload = json.dumps(body, allow_nan=False).encode("utf-8")
    sent_at = datetime.now(UTC)
    started = monotonic()
    # The dedicated stage's main thread also bounds a stream that never goes idle.
    signal.alarm(run_arms.TIMEOUT_SECONDS)
    try:
        with open_response(payload, run_arms.TIMEOUT_SECONDS) as response:
            records = list(stream_records(response))
    finally:
        signal.alarm(0)
    elapsed = monotonic() - started
    received_at = datetime.now(UTC)
    return {
        **run_arms.parse_stream(records, temperature=body.get("temperature", 1.0)),
        "wall_seconds": elapsed,
        "sent_at": sent_at.isoformat(),
        "received_at": received_at.isoformat(),
        "body_bytes": len(payload),
    }


def request_deadline(_sig, _frame):
    raise TimeoutError("private replay exceeded its request deadline")


def replay(path, model, open_response):
    previous_handler = signal.signal(signal.SIGALRM, request_deadline)
    try:
        with path.open("x") as output:
            for name, body in requests(model):
                result = sample(body, open_response)
                output.write(json.dumps({"fixture": name, "seed": SEED, **result}) + "\n")
                output.flush()
                usage = result.get("usage") or {}
                recovery = result.get("recovery") or result.get("error_recovery") or {}
                print(
                    name,
                    "finish=",
                    result.get("finish_reason"),
                    "error=",
                    bool(result.get("error")),
                    "completion=",
                    usage.get("completion_tokens"),
                    "attempts=",
                    recovery.get("attempts"),
                    "discarded=",
                    recovery.get("discarded_output_tokens"),
                    flush=True,
                )
    finally:
        signal.signal(signal.SIGALRM, previous_handler)


if __name__ == "__main__":
    if sys.argv[1:] != ["--dry-run"]:
        raise SystemExit(
            "Use gpu_gate.py for live replay or pass --dry-run for fixture preparation."
        )
    dry_run()
