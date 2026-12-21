"""Synthetic SSE workload and CUDA graph-node accounting for the 1214 profile."""

import bisect
import http.client
import json
import os
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

PORT = 8002
SESSION = "ninfer-1214-profile"
START_TRACE_FLAGS = ("--sample=none", "--cpuctxsw=none", "--export=sqlite")
CONCURRENCIES = (1, 8, 12, 16)
CAPTURE_SECONDS = 3.5
JOIN = "pair_mailbox_acquire_join"
COMMIT = "kv_compress_commit_kernel"
ACCEPT = "speculative_sampling_partial_topk_kernel"


def nsys(*args):
    env = os.environ.copy()
    prior = env.get("LD_LIBRARY_PATH")
    env["LD_LIBRARY_PATH"] = "/src/out/nsyslibs" + (f":{prior}" if prior else "")
    subprocess.run(["nsys", *args], env=env, timeout=100, check=True)


def stream_request(concurrency, index, gate, ready, stop):
    # Distinguish each stream's prefix from other cells without depending on attempt order.
    prompt = (
        f"C{concurrency} case {index + 1}. Chapter {300 + index}, subject {10007 + 113 * index}: "
        "Write a long, detailed textbook chapter explaining the design and implementation of "
        "an incremental build system. Include careful examples of quiet failures, dependency "
        "tracking, cache invalidation, and distributed execution. Use full prose and long "
        "concrete examples. Introduce a distinct case study for each section. Aim for at "
        "least 5000 words; keep writing until the length limit."
    )
    body = dict(
        model="deepseek",
        messages=[dict(role="user", content=prompt)],
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=3072,
        seed=3301 + index,
        ninfer={"cache_write": False},
    )
    with closing(http.client.HTTPConnection("127.0.0.1", PORT, timeout=40)) as conn:
        conn.connect()
        gate.wait(timeout=20)
        conn.request(
            "POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}
        )
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(
                    f"stream {index}: HTTP {response.status}: {response.read(4096)!r}"
                )
            count = 0
            cached_tokens = None
            while not stop.is_set():
                line = response.readline()
                if not line:
                    raise RuntimeError(f"stream {index}: ended without [DONE]")
                if line.rstrip() == b"data: [DONE]":
                    if cached_tokens is None:
                        raise RuntimeError(f"stream {index}: missing prefix reuse usage")
                    return count, cached_tokens
                if not line.startswith(b"data: "):
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError(f"stream {index}: {event['error']}")
                if (usage := event.get("usage")) is not None:
                    cached_tokens = usage.get("prompt_tokens_details", {}).get("cached_tokens")
                    if type(cached_tokens) is not int or cached_tokens != 0:
                        raise RuntimeError(
                            f"stream {index}: expected zero cached tokens, got {cached_tokens!r}"
                        )
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    if delta.get("content") or delta.get("reasoning_content"):
                        count += 1
                if count >= 4:
                    ready.set()


def capture(concurrency, dest):
    gate = threading.Barrier(concurrency)
    stop = threading.Event()
    ready = [threading.Event() for _ in range(concurrency)]
    with ThreadPoolExecutor(concurrency) as pool:
        futures = [
            pool.submit(stream_request, concurrency, i, gate, ready[i], stop)
            for i in range(concurrency)
        ]
        try:
            deadline = time.monotonic() + 60
            while not all(event.is_set() for event in ready):
                if any(future.done() for future in futures) or time.monotonic() >= deadline:
                    for future in futures:
                        if future.done():
                            future.result()
                    raise RuntimeError(f"C{concurrency} did not get all streams into decode")
                stop.wait(0.04)
            nsys(
                "start",
                f"--session={SESSION}",
                *START_TRACE_FLAGS,
                "-o",
                str(dest),
            )
            time.sleep(CAPTURE_SECONDS)
            nsys("stop", f"--session={SESSION}")
            for suffix in (".nsys-rep", ".sqlite"):
                if not dest.with_suffix(suffix).stat().st_size:
                    raise RuntimeError(f"empty Nsight export: {dest.with_suffix(suffix)}")
            # Usage arrives at completion. Resume only after exports and all cold-prefix
            # observations are recorded; the drain is outside the measured window.
            counts, cached_tokens = zip(*(future.result() for future in futures), strict=True)
            receipt = dest.with_name("flushed.tmp")
            receipt.write_text(json.dumps(cached_tokens) + "\n")
            receipt.replace(dest.with_name("flushed"))
        finally:
            stop.set()
        print(f"C{concurrency} SSE chunks: {list(counts)}", flush=True)


def settlements(kernels, api, dtoh):
    """Yield (active C, settled timestamp) in target graph order, including incomplete rounds."""
    by_correlation = defaultdict(list)
    for kernel in kernels:
        by_correlation[kernel[2]].append(kernel)
    workers = defaultdict(list)
    for end, corr, name, thread in api:
        workers[thread].append((end, corr, name))
    streams = []
    for worker in workers.values():
        graphs = [i for i, (_, _, name) in enumerate(worker) if name.startswith("cudaGraphLaunch")]
        if not graphs:
            continue
        rounds = []
        for i, j in zip(graphs, [*graphs[1:], len(worker)], strict=True):
            target = by_correlation[worker[i][1]]
            joins = [x for _, _, _, name, x, _ in target if name == JOIN]
            if len(joins) != 40 or len(set(joins)) != 1:
                continue
            widths = [y for _, _, _, name, _, y in target if name == ACCEPT]
            if len(widths) > 1 or (widths and widths[0] < 2):
                raise ValueError("unexpected DSpark verifier shape")
            width = widths[0] if widths else 1
            concurrency, extra = divmod(joins[0], width)
            if extra or concurrency < 1:
                raise ValueError("inconsistent DSpark graph width")
            suffix = worker[i + 1 : j]
            if widths:
                # A verify is not settled until all three eager compressor commits join.
                commits = [
                    pos
                    for pos, (_, corr, name) in enumerate(suffix)
                    if "LaunchKernel" in name
                    for kernel in by_correlation[corr]
                    if kernel[3] == COMMIT
                ]
                settled_after = commits[-1] if len(commits) == 3 else None
            else:
                # K0 commits in the target graph. Readback copies one int32 per lane.
                settled_after = next(
                    (
                        pos
                        for pos, (_, corr, name) in enumerate(suffix)
                        if name.startswith("cudaMemcpyAsync") and 4 * concurrency in dtoh[corr]
                    ),
                    None,
                )
            end = (
                None
                if settled_after is None
                else next(
                    (
                        end
                        for end, _, name in suffix[settled_after + 1 :]
                        if name.startswith("cudaStreamSynchronize")
                    ),
                    None,
                )
            )
            rounds.append((concurrency, end))
        if rounds:
            streams.append(rounds)
    if len(streams) != 1:
        raise ValueError(f"expected one target graph worker, found {len(streams)}")
    return streams[0]


def analyze(path, concurrency):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError(f"invalid Nsight export: {path}")
        kernels = db.execute(
            """SELECT k.start,k.end,k.correlationId,s.value,k.gridX,k.gridY
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id ORDER BY k.start"""
        ).fetchall()
        api = db.execute(
            """SELECT r.end,r.correlationId,s.value,r.globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON r.nameId=s.id ORDER BY r.start"""
        ).fetchall()
        dtoh = defaultdict(set)
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_MEMCPY'"
        ).fetchone():
            for corr, size in db.execute(
                "SELECT correlationId,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=2"
            ):
                dtoh[corr].add(size)

    rounds = settlements(kernels, api, dtoh)
    starts = [kernel[0] for kernel in kernels]
    durations = []
    tally = Counter()
    for (previous, lo), (current, hi) in pairwise(rounds):
        if (
            previous != concurrency
            or current != concurrency
            or lo is None
            or hi is None
            or hi <= lo
        ):
            continue
        window = kernels[bisect.bisect_left(starts, lo) : bisect.bisect_left(starts, hi)]
        if sum(name == JOIN for _, _, _, name, _, _ in window) != 40:
            continue
        if sum(name == COMMIT for _, _, _, name, _, _ in window) != 3:
            continue
        if any(end > hi for _, end, *_ in window):
            continue
        durations.append(hi - lo)
        for start, end, _, name, _, _ in window:
            tally[name] += end - start
    if not durations:
        raise ValueError(f"{path}: no complete C{concurrency} decode rounds")
    total = sum(durations)
    return dict(
        concurrency=concurrency,
        rounds=len(durations),
        mean_ms=statistics.mean(durations) / 1e6,
        median_ms=statistics.median(durations) / 1e6,
        p95_ms=statistics.quantiles(durations, n=100, method="inclusive")[94] / 1e6
        if len(durations) > 1
        else durations[0] / 1e6,
        helper_share=100 * tally[JOIN] / total,
        top_kernels=[(name, 100 * ns / total) for name, ns in tally.most_common(5)],
    )


if __name__ == "__main__":
    operation, *args = sys.argv[1:]
    if operation == "ready":
        try:
            with urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as response:
                raise SystemExit(0 if response.status == 200 else 1)
        except (URLError, TimeoutError):
            raise SystemExit(1) from None
    if operation == "capture":
        concurrency, dest = args
        capture(int(concurrency), Path(dest))
    else:
        raise SystemExit(f"unknown internal operation: {operation}")
