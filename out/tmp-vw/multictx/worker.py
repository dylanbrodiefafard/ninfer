"""Multi-context incident screen: one arm on one server, raw SSE sealed privately (in-container).

The server starts exactly as 4b starts it (max_gpu.leak_server over stage1_gpu.server_command:
16 lanes, DSpark adaptive, replay prefill, both helpers, static residency, nice -10, its output
drained and never logged) and must report the 4b live settings. Each context gets one warmup
request that primes the retained lane (excluded from the rows); its seeds then run through a
rolling pool of 8 concurrent requests.

Stop cause: the server also gets `--request-log-jsonl ARM/server-requests-<start>.jsonl` (one
file per server start, so a resume keeps every earlier record); each request_done record carries
the response ID and stop cause (eos, content_close, stop_string, length, tool_calls, other).
After the server exits, every row sealed so far must join its record, or the worker exits
non-zero; the analyzer repeats the join and counts content closes as events. The server binary
must be common.SERVER_SHA256 (the build with that log).

Sealing: a row is validated with common.parse_local before it is sealed. Its metadata JSON is
written first and its SSE file last; the SSE rename is the commit point. A resume skips a row
only when both files exist and the SSE still parses. A row failing the contract is kept privately as `.failed-<time>` with a
fixed reason code and is retried once in the same run and again on resume. The arm directory has
one writer at a time, and `config.json` binds the arm to its profile, server binary, artifact,
Engram, manifest, schedule, stop-cause mode and the sha256 of ROOT/labels.json (the label
freeze); a resume under another configuration is refused.

Prints only context indices, seed offsets, fixed status codes and counts.

usage: worker.py ROOT ARM PROFILE ENGRAM BUILD
                 [--contexts K,K] [--seeds N] [--fake-port PORT] [--check]
"""

import argparse
import http.client
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

sys.path.insert(0, "/multictx")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

ATTEMPTS = 2


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm")
    p.add_argument("profile", choices=("decomp", "cal1"))
    p.add_argument("engram")
    p.add_argument("build", type=Path)
    p.add_argument("--contexts")
    p.add_argument("--seeds", type=int, default=c.SEEDS_PER_CONTEXT)
    p.add_argument("--fake-port", type=int)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not 1 <= args.seeds <= c.SEEDS_PER_CONTEXT:
        raise SystemExit("seeds out of range")
    return args


ARGS = parse_args()
os.umask(0o077)
if ARGS.fake_port is None:
    sys.path.insert(0, "/")
    import max_gpu
    from max_inputs import file_stamp

    gpu = max_gpu.gpu
    gpu.BUILD = ARGS.build
    gpu.PORT = 18079
    PORT = gpu.PORT
    TOKENIZER = Path("/input/tokenizer.json")
else:
    max_gpu = gpu = file_stamp = None
    PORT = ARGS.fake_port
    TOKENIZER = c.TOKENIZER


def body(request, seed):
    result = dict(
        request,
        model="deepseek",
        seed=seed,
        n=1,
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=c.CAP,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        logprobs=True,
        top_logprobs=c.ALTERNATIVES,
    )
    result.pop("max_completion_tokens", None)
    return result


def fetch(request, seed):
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=900)
    raw, t_send = [], time.time()
    try:
        connection.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(body(request, seed)),
            {"Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            status = response.status
            raw = response.readlines() if status == 200 else []
            if status != 200:
                response.read()
    finally:
        connection.close()
    return status, raw, t_send, time.time()


def check():
    """CPU-only in-image check: imports, server binary, options, superset, Engram, contexts."""
    import subprocess as sp

    sha = max_gpu.server_sha256()
    command = gpu.server_command(ARGS.profile, ARGS.engram)
    # Without devices the CUDA driver library is absent, so --help may fail to load (127).
    result = sp.run([str(command[0]), "--help"], capture_output=True, text=True, check=False)
    missing = (
        None
        if result.returncode
        else [o for o in map(str, command[2:]) if o.startswith("--") and o not in result.stdout]
    )
    manifest, _ = c.load_manifest(ARGS.root)
    readable = sum(1 for item in manifest["contexts"] if c.load_context(ARGS.root, item))
    print(
        json.dumps(
            dict(
                server_sha256=sha,
                pinned=sha == c.SERVER_SHA256,
                help_status=result.returncode,
                missing_options=missing,
                superset=Path(gpu.SUPER).is_file(),
                engram=Path(ARGS.engram).is_file(),
                contexts=readable,
            )
        )
    )


def main():
    from tools.reference.deepseek_v4_1_flash import leak_gate_1214 as capture

    root = c.private_dir(ARGS.root)
    if ARGS.check:
        check()
        return
    out = c.private_dir(root / "arms" / c.safe_key(ARGS.arm), create=True)
    manifest, manifest_sha = c.load_manifest(root)
    vocab = capture.token_ids(TOKENIZER)
    chosen = None if ARGS.contexts is None else set(ARGS.contexts.split(","))
    with c.writer_lock(out):
        config = dict(
            arm=ARGS.arm,
            profile=ARGS.profile,
            manifest_sha256=manifest_sha,
            cap=c.CAP,
            width=c.WIDTH,
            alternatives=c.ALTERNATIVES,
            first_seed=c.FIRST_SEED,
            stop_cause="log",
            labels_sha256=c.file_sha256(root, "labels.json"),
        )
        if max_gpu is not None:
            if max_gpu.server_sha256() != c.SERVER_SHA256:
                raise c.RowError("server_sha256_not_pinned")
            config.update(
                server_sha256=max_gpu.server_sha256(),
                superset=file_stamp(Path(gpu.SUPER)),
                engram=file_stamp(Path(ARGS.engram)),
            )
        else:
            config.update(server_sha256="fake")
        c.bind_config(out, config)
        plan = []
        for item in manifest["contexts"]:
            if chosen is not None and item["key"] not in chosen:
                continue
            directory = c.private_dir(out / c.safe_key(item["key"]), create=True)
            todo = [s for s in item["seeds"][: ARGS.seeds] if not sealed(directory, s, item, vocab)]
            if todo:
                plan.append((item, directory, c.load_context(root, item), todo))
        print("contexts", len(plan), "rows", sum(len(t) for *_, t in plan), flush=True)
        if plan and max_gpu is None:
            run(plan, vocab)  # The replay server writes its own request log.
        elif plan:
            serve(
                out, plan, vocab, c.private_file(out, f"server-requests-{int(time.time())}.jsonl")
            )
        # Every run, a no-op resume included, joins every sealed row to the server's records.
        joined = join_check(out, manifest)
        print("stop causes", json.dumps(joined), flush=True)
        if joined.get("unattributed") or joined.get("log_invalid"):
            raise SystemExit("stop-cause join failed")
    print("done", flush=True)


def serve(out, plan, vocab, request_log):
    """Run the plan against the 4b leak server, which writes request_done records (stop causes)
    to request_log, one file per server start."""
    with max_gpu.leak_server(ARGS.profile, ARGS.engram, f"multictx-{ARGS.arm}", request_log) as log:
        settings = max_gpu.leak_settings(ARGS.profile, log)
        c.write_private(
            c.private_file(out, f"settings-{int(time.time())}.json"), json.dumps(settings)
        )
        print("server ready", ARGS.profile, flush=True)
        run(plan, vocab)


def sealed(directory, s, item, vocab):
    """A row is done only when both files exist, its sidecar names this context and seed, and its
    SSE still meets the contract. The stop-cause join runs over all sealed rows afterwards."""
    names = (f"seed-{s}.json", f"seed-{s}.sse")
    if not all(c.private_file(directory, n).exists() for n in names):
        return False
    try:
        meta = json.loads(c.read_private(directory, names[0]))
        if (meta.get("context"), meta.get("seed"), meta.get("warmup")) != (item["key"], s, False):
            return False
        row = c.parse_local(
            c.read_private(directory, names[1]).splitlines(keepends=True),
            json.loads(
                c.read_private(c.private_dir(ARGS.root / "contexts"), f"{item['key']}.json")
            )["tools"],
            vocab,
        )
        if row["finish_mechanism"] == "stream_error":
            return False  # A server stream error is refetched; the new capture replaces it.
    except (c.RowError, ValueError, AttributeError):
        return False
    return True


def join_check(out, manifest):
    """Counts of sealed rows joined to the server's stop-cause records (no text)."""
    from collections import Counter

    import stop_causes

    try:
        completions, _ = c.load_stop_causes(out)
    except c.RowError:
        return dict(log_invalid=1)
    counts = Counter()
    seen_ids = set()
    for item in manifest["contexts"]:
        directory = out / item["key"]
        for s in item["seeds"]:
            if not c.private_file(directory, f"seed-{s}.sse").exists():
                continue
            lines = c.read_private(directory, f"seed-{s}.sse").splitlines(keepends=True)
            try:
                joined = stop_causes.join_row(lines, completions, seen_ids=seen_ids)
                counts[joined["stop_cause"]] += 1
            except (KeyError, TypeError, ValueError):
                counts["unattributed"] += 1
    return dict(counts)


def run(plan, vocab):
    primed = {item["key"]: Event() for item, *_ in plan}

    def seal(item, directory, request, s, *, warmup):
        name = f"seed-{s}{'-warmup' if warmup else ''}"
        for _ in range(ATTEMPTS):
            raw = []
            try:
                status, raw, t_send, t_end = fetch(request, s)
            except (OSError, http.client.HTTPException) as error:
                reason = f"transport_{type(error).__name__}"
            else:
                reason = None if status == 200 else f"http_{status}"
                if reason is None:
                    try:
                        c.parse_local(raw, request["tools"], vocab)
                    except c.RowError as error:
                        reason = error.reason
            stamp = int(time.time() * 1000)
            if reason is None:
                meta = dict(context=item["key"], seed=s, warmup=warmup, t_send=t_send, t_end=t_end)
                c.write_private(c.private_file(directory, f"{name}.json"), json.dumps(meta))
                c.write_private(c.private_file(directory, f"{name}.sse"), b"".join(raw))
                return True
            c.write_private(
                c.private_file(directory, f"{name}.failed-{stamp}.json"),
                json.dumps(dict(reason=reason)),
            )
            if raw:
                c.write_private(
                    c.private_file(directory, f"{name}.failed-{stamp}.sse"), b"".join(raw)
                )
            print("failed", item["index"], s - c.FIRST_SEED, reason, flush=True)
        return False

    def warm(item, directory, request):
        try:
            ok = seal(item, directory, request, c.warmup_seed(item["index"]), warmup=True)
        finally:
            primed[item["key"]].set()
        print("warmup", item["index"], int(ok), flush=True)

    def row(item, directory, request, s):
        primed[item["key"]].wait()
        ok = seal(item, directory, request, s, warmup=False)
        print("row", item["index"], s - c.FIRST_SEED, int(ok), flush=True)
        return ok

    failures = 0
    with ThreadPoolExecutor(max_workers=c.WIDTH) as pool:
        futures = []
        for item, directory, request, todo in plan:
            # The next context's warmup overlaps the previous context's tail.
            futures.append(pool.submit(warm, item, directory, request))
            futures.extend(pool.submit(row, item, directory, request, s) for s in todo)
        for future in futures:
            failures += future.result() is False
    print("unsealed rows", failures, flush=True)


if __name__ == "__main__":
    try:
        main()
    except c.RowError as error:
        raise SystemExit(f"refused: {error.reason}") from None
