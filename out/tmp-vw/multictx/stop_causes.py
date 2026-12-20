"""Join sealed local measurement rows to ninfer-serve's request_done JSONL records.

Launch the server with --request-log-jsonl FILE and keep the log across resumes.
Run this after the server exits, or import load_completions and join_row in the analyzer.
"""

import argparse
import json
from pathlib import Path

SCHEMA_VERSION = 25
ARTIFACT_TYPE = "ninfer_serve_request_log"
FINISH_CAUSES = {
    "stop_token": ("eos", "content_close", "other"),
    "stop_string": ("stop_string",),
    "output_limit": ("length",),
    "context_capacity": ("length",),
    "cancelled": ("cancelled",),
    "none": ("other",),
}


def load_completions(paths):
    """Index v25 OpenAI Chat completions by the client-visible ID, not the server counter."""
    completions = {}
    for path in paths:
        with path.open(encoding="utf-8") as log:
            for number, line in enumerate(log, 1):
                try:
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        raise ValueError("expected a log object")
                    if event.get("artifact_type") != ARTIFACT_TYPE:
                        continue
                    version = event.get("schema_version")
                    if type(version) is not int or not 0 < version <= SCHEMA_VERSION:
                        raise ValueError(f"unsupported log schema_version: {version!r}")
                    if version < SCHEMA_VERSION or event.get("event") != "request_done":
                        continue
                    request = event["request"]
                    if request["protocol"] != "openai_chat_completions":
                        continue
                    response_id = request.get("response_id")
                    if not isinstance(response_id, str) or not response_id.strip():
                        raise ValueError("missing request_done response ID")
                    if response_id in completions:
                        raise ValueError(f"duplicate completion for {response_id}")
                    result = event["result"]
                    if result["stop_cause"] not in FINISH_CAUSES.get(result["finish_reason"], ()):
                        raise ValueError(f"invalid finish reason or stop cause for {response_id}")
                    count = result["tool_call_count"]
                    if type(count) is not int or count < 0:
                        raise ValueError(f"invalid tool_call_count for {response_id}")
                    completions[response_id] = result
                except (AttributeError, KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
    return completions


def join_row(lines, completions, *, seen_ids=None):
    """Validate one sealed Chat SSE row and join it to its unique completion log record."""
    response_id = finish = None
    trailer = done = False
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith(b":"):
            continue
        if done or not line.startswith(b"data:"):
            raise ValueError("unexpected SSE event")
        payload = line[5:].strip()
        if payload == b"[DONE]":
            done = True
            continue
        event = json.loads(payload)
        if not isinstance(event, dict) or event.get("object") != "chat.completion.chunk":
            raise ValueError("expected a Chat completion chunk")
        chunk_id = event.get("id")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("missing SSE response ID")
        if response_id is not None and response_id != chunk_id:
            raise ValueError("multiple SSE response IDs")
        choices = event.get("choices")
        if not isinstance(choices, list) or trailer:
            raise ValueError("unexpected Chat choices")
        if not choices:
            if finish is None or not isinstance(event.get("usage"), dict):
                raise ValueError("unexpected Chat usage trailer")
            trailer = True
            continue
        if (
            finish is not None
            or len(choices) != 1
            or not isinstance(choice := choices[0], dict)
            or choice.get("index") != 0
            or not isinstance(delta := choice.get("delta"), dict)
            or "finish_reason" not in choice
        ):
            raise ValueError("invalid Chat choice or chunk after terminal finish")
        if response_id is None and (delta.get("role") != "assistant" or choice["finish_reason"]):
            raise ValueError("missing initial assistant role chunk")
        response_id = chunk_id
        finish = choice["finish_reason"]
        if finish is not None and finish not in ("stop", "length", "tool_calls"):
            raise ValueError("invalid Chat finish reason")
    if not done or not trailer:
        raise ValueError("unsealed Chat SSE row (expected terminal finish, usage, and [DONE])")
    result = completions.get(response_id)
    if result is None:
        raise ValueError(f"no attributable request_done for {response_id}")
    wire_finish = (
        "tool_calls"
        if result["tool_call_count"]
        else "length"
        if result["stop_cause"] == "length"
        else "stop"
    )
    if finish != wire_finish:
        raise ValueError(f"wire finish disagrees with request_done for {response_id}")
    if seen_ids is not None:
        if response_id in seen_ids:
            raise ValueError(f"duplicate measurement for {response_id}")
        seen_ids.add(response_id)
    return dict(
        response_id=response_id,
        finish_reason=result["finish_reason"],
        stop_cause=result["stop_cause"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm_dir", type=Path, help="Local arms/<arm> directory")
    parser.add_argument("logs", nargs="+", type=Path, help="Server request JSONL files")
    args = parser.parse_args()
    try:
        completions = load_completions(args.logs)
        rows = []
        seen_ids = set()
        for path in sorted(args.arm_dir.glob("*/seed-*.sse")):
            if not path.stem.removeprefix("seed-").isdecimal():
                continue  # Failed attempts and warmups are not measurement rows.
            try:
                with path.open("rb") as stream:
                    attribution = join_row(stream, completions, seen_ids=seen_ids)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            rows.append(dict(row=str(path.relative_to(args.arm_dir)), **attribution))
        if not rows:
            raise ValueError(f"{args.arm_dir}: no sealed measurement rows")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    for row in rows:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
