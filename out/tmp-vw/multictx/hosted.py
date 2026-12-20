"""Hosted full DeepSeek-V4.1-Flash 1214 arm through the local Gateway route used by HOSTED-4B.

The user approved sending these private contexts to the hosted 1214 API for measurement only;
outputs stay private. What the route or the provider retains is outside this tool's control.

Transport is the HOSTED-4B client's endpoint (the key is read at runtime and never written; no
configuration changes). Each sample is validated with common.parse_hosted before sealing: its
metadata JSON is written first and its SSE file last, so a resume skips only complete pairs.
Failures keep only a fixed reason code and the provider's error type/code strings. The client
enforces the token cap because upstream ignores max_tokens: it counts content logprob entries
plus reasoning deltas (one delta is one token on this route, verified by the HOSTED-4B probe)
and closes the stream at the cap; such a row is a censored length row. One writer per arm.

usage: hosted.py ROOT [--probe] [--contexts K,K] [--samples N<=25] [--width W<=4]
  --probe: one sample per context with a 32-token client cap, to check acceptance per context.
"""

import argparse
import http.client
import json
import os
import re
import ssl
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

sys.path.insert(0, str(c.PRIVATE / "hosted-4b-20261219T2223Z"))
from client import endpoint

# The API treats an empty reasoning_content as absent; one space is the minimal stand-in.
PLACEHOLDER = " "
DROP = (
    "model",
    "max_tokens",
    "max_completion_tokens",
    "enable_thinking",
    "chat_template_kwargs",
    "seed",
    "top_k",
    "n",
)
CODE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def passback(messages):
    """The hosted API rejects a thinking-mode tool loop whose assistant turns after the last user
    turn lack reasoning_content, and treats an empty one as absent. Locally such a turn renders
    without reasoning; a one-space PLACEHOLDER is the closest hosted stand-in (ctxb: 1 turn,
    ctxi: 5). Returns the messages and the number of turns filled."""
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    filled, out = 0, []
    for i, message in enumerate(messages):
        if i > last_user and message["role"] == "assistant" and "reasoning_content" not in message:
            out.append(dict(message, reasoning_content=PLACEHOLDER))
            filled += 1
        else:
            out.append(message)
    return out, filled


def body(request, cap):
    result = {k: v for k, v in request.items() if k not in DROP}
    result["messages"], _ = passback(result["messages"])
    return dict(
        result,
        model="deepseek-flash",
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=cap,  # Not enforced upstream; the client enforces it.
        temperature=1.0,
        top_p=1.0,
        logprobs=True,
        top_logprobs=c.ALTERNATIVES,
        thinking={"type": "enabled"},
    )


def code(value):
    return value if isinstance(value, str) and CODE.match(value) else None


def one(request, cap, tools, directory, name):
    host, base, key = endpoint()
    started = time.time()
    raw, tokens, client_cap, status, reason, provider = [], 0, False, None, None, {}
    conn = http.client.HTTPSConnection(host, timeout=900, context=ssl.create_default_context())
    try:
        conn.request(
            "POST",
            base + "/chat/completions",
            json.dumps(request),
            {"Content-Type": "application/json", "Authorization": "Bearer " + key},
        )
        response = conn.getresponse()
        status = response.status
        if status != 200:
            try:
                error = json.loads(response.read()).get("error") or {}
                provider = dict(type=code(error.get("type")), code=code(error.get("code")))
            except (ValueError, AttributeError):
                pass
            reason = f"http_{status}"
        else:
            finished = False
            for line in response:
                raw.append(line)
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                event = json.loads(line[5:])
                for choice in event.get("choices") or ():
                    finished |= bool(choice.get("finish_reason"))
                tokens += c.hosted_cap_count(event)
                if not finished and tokens >= cap:
                    client_cap = True
                    break
    except (OSError, http.client.HTTPException, ValueError, AttributeError) as exc:
        reason = f"transport_{type(exc).__name__}"
    finally:
        conn.close()
    meta = dict(
        status=status,
        client_cap=client_cap,
        client_tokens=tokens,
        seconds=round(time.time() - started, 1),
    )
    if reason is None:
        try:
            c.parse_hosted(raw, tools, meta, cap=cap)
        except c.RowError as error:
            reason = error.reason
    if reason is None:
        c.write_private(c.private_file(directory, f"{name}.meta.json"), json.dumps(meta))
        c.write_private(c.private_file(directory, f"{name}.sse"), b"".join(raw))
        return True, reason
    stamp = int(started * 1000)
    c.write_private(
        c.private_file(directory, f"{name}.failed-{stamp}.json"),
        json.dumps(dict(meta, reason=reason, provider=provider)),
    )
    return False, reason


def sealed(directory, name, tools, cap):
    """A sample is done only when both files exist and the capture still meets the contract."""
    files = (f"{name}.meta.json", f"{name}.sse")
    if not all(c.private_file(directory, f).exists() for f in files):
        return False
    try:
        c.parse_hosted(
            c.read_private(directory, files[1]).splitlines(keepends=True),
            tools,
            json.loads(c.read_private(directory, files[0])),
            cap=cap,
        )
    except c.RowError:
        return False
    return True


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--contexts")
    p.add_argument("--samples", type=int, default=c.SEEDS_PER_CONTEXT)
    p.add_argument("--width", type=int, default=4)
    args = p.parse_args()
    if not (1 <= args.width <= 4 and 1 <= args.samples <= c.SEEDS_PER_CONTEXT):
        raise SystemExit("width or samples out of range")
    root = c.private_dir(args.root)
    manifest, manifest_sha = c.load_manifest(root)
    chosen = None if args.contexts is None else set(args.contexts.split(","))
    arm = c.private_dir(root / "arms" / ("hosted-probe" if args.probe else "hosted"), create=True)
    cap = 32 if args.probe else c.CAP
    with c.writer_lock(arm):
        c.bind_config(
            arm,
            dict(
                route="gateway/deepseek-flash",
                manifest_sha256=manifest_sha,
                cap=cap,
                alternatives=c.ALTERNATIVES,
                placeholder=PLACEHOLDER,
                drop=list(DROP),
                cap_count="content_logprobs+reasoning_deltas",
            ),
        )
        jobs = []
        for item in manifest["contexts"]:
            if chosen is not None and item["key"] not in chosen:
                continue
            directory = c.private_dir(arm / c.safe_key(item["key"]), create=True)
            context = c.load_context(root, item)
            request = body(context, cap)
            for k in range(1 if args.probe else args.samples):
                name = f"sample-{k:03d}"
                if not sealed(directory, name, context["tools"], cap):
                    jobs.append((item["index"], k, request, context["tools"], directory, name))
        print("hosted jobs", len(jobs), flush=True)
        errors = 0
        with ThreadPoolExecutor(max_workers=args.width) as pool:
            futures = {pool.submit(one, r, cap, t, d, n): (i, k) for i, k, r, t, d, n in jobs}
            for future in as_completed(futures):
                ok, reason = future.result()
                i, k = futures[future]
                errors += not ok
                print("sample", i, k, int(ok), reason or "ok", flush=True)
                if errors >= 5:
                    print("stopping: 5 errors", flush=True)
                    for f in futures:
                        f.cancel()
                    break


if __name__ == "__main__":
    try:
        main()
    except c.RowError as error:
        raise SystemExit(f"refused: {error.reason}") from None
