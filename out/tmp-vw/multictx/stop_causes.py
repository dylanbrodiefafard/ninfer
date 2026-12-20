"""Join sealed local measurement rows to ninfer-serve's request_done JSONL records.

Launch the server with --request-log-jsonl FILE and keep the log across resumes.
Run this after the server exits, or import load_completions and join_row in the analyzer.
"""

import argparse
import json
from pathlib import Path

CAUSES = {"eos", "content_close", "stop_string", "length", "tool_calls", "other"}


def load_completions(paths):
    """Index OpenAI Chat completions by the client-visible ID, not the server counter."""
    completions = {}
    for path in paths:
        with path.open(encoding="utf-8") as log:
            for line in log:
                event = json.loads(line)
                if (
                    event.get("artifact_type") != "ninfer_serve_request_log"
                    or event.get("event") != "request_done"
                    or event["request"]["protocol"] != "openai_chat_completions"
                ):
                    continue
                response_id = event["request"].get("response_id")
                if not response_id:
                    continue  # Old log entries cannot satisfy a join.
                if response_id in completions:
                    raise ValueError(f"{path}: duplicate completion for {response_id}")
                completions[response_id] = event["result"]
    return completions


def join_row(lines, completions):
    """Return stop attribution for one sealed OpenAI SSE row; fail on a missing join."""
    ids = set()
    for raw in lines:
        line = raw.strip()
        if line.startswith(b"data:") and (payload := line[5:].strip()) != b"[DONE]":
            ids.add(json.loads(payload)["id"])
    if len(ids) != 1:
        raise ValueError("expected one response ID in the SSE row")
    (response_id,) = ids
    result = completions.get(response_id)
    if result is None or result.get("stop_cause") not in CAUSES:
        raise ValueError(f"no attributable request_done for {response_id}")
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
        for path in sorted(args.arm_dir.glob("*/seed-*.sse")):
            if not path.stem.removeprefix("seed-").isdecimal():
                continue  # Failed attempts and warmups are not measurement rows.
            try:
                with path.open("rb") as stream:
                    attribution = join_row(stream, completions)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
            rows.append(dict(row=str(path.relative_to(args.arm_dir)), **attribution))
        if not rows:
            raise ValueError(f"{args.arm_dir}: no sealed measurement rows")
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    for row in rows:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
