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
from typing import NamedTuple
from urllib.error import URLError
from urllib.request import urlopen

PORT = 8002
SESSION = "ninfer-1214-profile"
START_TRACE_FLAGS = ("--sample=none", "--cpuctxsw=none", "--export=sqlite")


class Cell(NamedTuple):
    concurrency: int
    context: int
    timeout: int  # Whole worker: preparation, readiness, capture, export and drain.
    max_tokens: int = 3072
    warmup: int = 0  # Seconds of full-batch decode before the trace starts.


CELLS = {
    "c1": Cell(1, 0, 270),
    "c8": Cell(8, 0, 270),
    "c12": Cell(12, 0, 270),
    "c16": Cell(16, 0, 270),
    "c6-100k": Cell(6, 100_000, 720, 768),
    "c6-190k": Cell(6, 190_000, 1080, 768),
}
# A drafting build captures each graph shape on first use and starts its draft-length picker
# from priors. The warm-up moves most of both out of the trace; the longer outputs cover it at
# drafting speed.
OVERRIDE_CELLS = {
    "c4": Cell(4, 0, 270, warmup=5),
    "c1": Cell(1, 0, 270, 4096, warmup=5),
    "c8": Cell(8, 0, 270, warmup=5),
    "c12": Cell(12, 0, 270, warmup=5),
    "c6-100k": Cell(6, 100_000, 720, 1536, warmup=5),
    "c6-190k": Cell(6, 190_000, 1080, 1536, warmup=5),
}
CAPTURE_SECONDS = 3.5
JOIN = "pair_mailbox_acquire_join"
COMMIT = "kv_compress_commit_kernel"
ACCEPT = "speculative_sampling_partial_topk_kernel"
METRICS_BEFORE = "server-metrics-before.prom"
METRICS_AFTER = "server-metrics-after.prom"
SCRAPE_CLOCK = "nsight_scrape_monotonic_seconds"  # Prepended to each saved scrape.
GATHER = "ninfer_engram_decode_gather_seconds"  # Observed once per decode or verify round.
ENGRAM_COLUMN_BYTES = 24 * 144  # One upload per module, with IQ4_NL rows.
DRAFT_MARKERS = {"dspark_markov_topk_kernel", "dspark_draft_merge_kernel"}

# Generic kernels without a recognizable phase remain in other_cuda.
KERNEL_PHASES = {
    "attention": ("sparse_mqa_", "swa_", "kv_compress_", "index_slice_", "index_merge_"),
    "moe_expert": (
        "iq_gate_up_",
        "iq_down_",
        "iq_expert_",
        "sqrt_softplus_route_",
        "pair_mailbox_",
        "pair_round_partition",
        "moe_partition_",
        "moe_route_",
        "moe_group_kernel",
        "moe_merge_kernel",
    ),
    "sampling_dspark": (
        "sample_row_",
        "sampling_",
        "speculative_",
        "dspark_",
        "argmax_",
        "token_logprob",
    ),
    "engram_compute": ("engram_",),
}


def nsys(*args):
    env = os.environ.copy()
    prior = env.get("LD_LIBRARY_PATH")
    env["LD_LIBRARY_PATH"] = "/src/out/nsyslibs" + (f":{prior}" if prior else "")
    subprocess.run(["nsys", *args], env=env, timeout=100, check=True)


def request_body(cell, index, prefix=None, *, prime=False):
    # Keep the short workload cold; only the long cells share a system prefix.
    prompt = (
        f"C{cell.concurrency} case {index + 1}. Chapter {300 + index}, subject {10007 + 113 * index}: "
        "Write a long, detailed textbook chapter explaining the design and implementation of "
        "an incremental build system. Include careful examples of quiet failures, dependency "
        "tracking, cache invalidation, and distributed execution. Use full prose and long "
        "concrete examples. Introduce a distinct case study for each section. Aim for at "
        "least 5000 words; keep writing until the length limit."
    )
    messages = [dict(role="system", content=prefix)] if prefix is not None else []
    messages.append(dict(role="user", content=prompt))
    return dict(
        model="deepseek",
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=1 if prime else cell.max_tokens,
        seed=3301 + index,
        ninfer={"cache_write": prime},
    )


def archive_sections(context):
    """Yield deterministic public-domain synthetic issue notes and code, one module at a time."""
    yield f"Build system field manual: synthetic {context}-token casebook.\n"
    modules = ("parser", "renderer", "toolchain", "indexer", "release", "docs", "assets")
    notes = (
        (
            "Dependency scan",
            (
                "A cold build succeeded because it never consulted the saved dependency ledger. "
                "Read the ledger only under the current workspace generation. If the generations "
                "disagree, leave the saved result intact for investigation."
            ),
            (
                "def dependencies(ledger, workspace):\n"
                "    record = ledger.lookup(workspace.target)\n"
                "    if record is None or record.generation != workspace.generation:\n"
                "        return workspace.scan_inputs()\n"
                "    return workspace.resolve(record.dependencies)"
            ),
        ),
        (
            "Artifact publication",
            (
                "A failed job left a valid manifest next to an incomplete output. Readers may retry "
                "a missing generation, but must never see a partially published one. Publish the "
                "directory before advancing the visible generation pointer."
            ),
            (
                "def publish(store, staged, generation):\n"
                "    directory = store.path_for(generation)\n"
                "    staged.replace(directory)\n"
                "    store.write_current_atomically(directory.name)"
            ),
        ),
        (
            "Parallel scheduler",
            (
                "The retry passed on one worker but failed under load. Two jobs were using the same "
                "scratch output directory. Key temporary paths by run as well as target; cleaning up "
                "a failed retry must not remove another worker's files."
            ),
            (
                "def run_job(job, scratch, run_id):\n"
                "    workdir = scratch / run_id / job.target\n"
                "    workdir.mkdir(parents=True)\n"
                "    return job.execute(workdir=workdir)"
            ),
        ),
    )
    changes = (
        "rename one input",
        "modify a generated header",
        "remove a rule",
        "move the workspace",
    )
    for i in range(1, context):
        title, note, code = notes[i % len(notes)]
        module = modules[(i // len(notes)) % len(modules)]
        change = changes[(i // (len(modules) * len(notes))) % len(changes)]
        yield (
            f"\n### Issue {i}: {title} in {module}\n"
            f"{note}\n\n```python\n{code}\n```\n"
            f"Regression check: build `examples/{module}/case_{i}` twice, {change}, and verify "
            "that the next build replaces just the affected output.\n"
        )


def count_prompt_tokens(body):
    # Anthropic's count endpoint uses the same DeepSeek frontend without running a forward.
    system, user = body["messages"]
    payload = dict(model=body["model"], system=system["content"], messages=[user], max_tokens=1)
    with closing(http.client.HTTPConnection("127.0.0.1", PORT, timeout=40)) as conn:
        conn.request(
            "POST",
            "/v1/messages/count_tokens",
            json.dumps(payload),
            {"Content-Type": "application/json"},
        )
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"count_tokens: HTTP {response.status}: {response.read(4096)!r}")
            count = json.load(response).get("input_tokens")
            if type(count) is not int or count <= 0:
                raise RuntimeError(f"invalid input_tokens: {count!r}")
            return count


def near_context(cell, tokens):
    return abs(tokens - cell.context) <= cell.context // 100


def long_prefix(cell):
    sections = archive_sections(cell.context)
    parts = [next(sections)]
    n = 64
    for _ in range(4):
        while len(parts) < n + 1:
            parts.append(next(sections))
        prefix = "".join(parts[: n + 1])
        count = count_prompt_tokens(request_body(cell, -1, prefix, prime=True))
        if near_context(cell, count):
            return prefix
        n = min(cell.context - 1, max(1, round(n * cell.context / count)))
    raise RuntimeError(f"could not size the synthetic prompt to {cell.context} tokens")


def validate_usage(cell, prompt_tokens, cached_tokens, *, prime=False):
    if type(cached_tokens) is not int:
        raise ValueError(f"invalid cached token count: {cached_tokens!r}")
    if type(prompt_tokens) is not int or prompt_tokens <= 0:
        raise ValueError(f"invalid prompt token count: {prompt_tokens!r}")
    if cell.context and not near_context(cell, prompt_tokens):
        raise ValueError(f"expected about {cell.context} prompt tokens, got {prompt_tokens!r}")
    if prime or not cell.context:
        if cached_tokens != 0:
            raise ValueError(f"expected zero cached tokens, got {cached_tokens!r}")
    elif not prompt_tokens - 256 <= cached_tokens <= prompt_tokens:
        raise ValueError(
            f"expected shared prefix reuse, got {cached_tokens}/{prompt_tokens} tokens"
        )


def stream_request(body, gate, ready, stop, *, timeout=40):
    with closing(http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)) as conn:
        conn.connect()
        if gate is not None:
            gate.wait(timeout=20)
        conn.request(
            "POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}
        )
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {response.read(4096)!r}")
            count = 0
            token_usage = None
            while not stop.is_set():
                line = response.readline()
                if not line:
                    raise RuntimeError("stream ended without [DONE]")
                if line.rstrip() == b"data: [DONE]":
                    if token_usage is None:
                        raise RuntimeError("stream ended without prompt usage")
                    return count, token_usage
                if not line.startswith(b"data: "):
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError(f"stream error: {event['error']}")
                if (usage := event.get("usage")) is not None:
                    token_usage = [
                        usage.get("prompt_tokens"),
                        usage.get("prompt_tokens_details", {}).get("cached_tokens"),
                    ]
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    if delta.get("content") or delta.get("reasoning_content"):
                        count += 1
                if count >= 4:
                    ready.set()


def save_server_metrics(path):
    """Save one /metrics scrape. A failure is logged and must not cost the capture."""
    try:
        with urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=5) as response:
            text = response.read().decode()
        path.write_text(f"{SCRAPE_CLOCK} {time.monotonic()}\n{text}")
    except (OSError, http.client.HTTPException, ValueError) as exc:
        print(f"{path.name}: /metrics scrape failed: {exc!r}", flush=True)


def read_server_metrics(path):
    samples = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            series, value = line.rsplit(" ", 1)
            samples[series] = float(value)
    return samples


def histogram_delta(name, delta, rounds):
    """Per-round host time of one histogram, or None if the server does not export it."""
    count = delta(f"{name}_count")
    total = delta(f"{name}_sum")
    if count is None or total is None:
        return None
    prefix = f'{name}_bucket{{le="'
    p95_at_most_ms = None
    if count:
        for series in delta.after:
            if series.startswith(prefix) and delta(series) >= 0.95 * count:
                bound = series[len(prefix) :].partition('"')[0]
                p95_at_most_ms = None if bound == "+Inf" else 1e3 * float(bound)
                break
    return dict(
        observations=count,
        ms_per_round=1e3 * total / rounds,
        mean_ms=1e3 * total / count if count else None,
        p95_at_most_ms=p95_at_most_ms,
    )


class CounterDelta(NamedTuple):
    before: dict
    after: dict

    def __call__(self, series):
        if series not in self.before or series not in self.after:
            return None
        return self.after[series] - self.before[series]


def server_metrics_delta(before, after):
    """Compare two saved scrapes per decode round. Never raises for a missing or bad scrape."""
    try:
        delta = CounterDelta(read_server_metrics(before), read_server_metrics(after))
        rounds = delta(f"{GATHER}_count")
        if rounds is None:
            return dict(status="not exposed")
        if rounds <= 0:
            return dict(status="no decode rounds between scrapes")

        def per_round(series):
            value = delta(series)
            return None if value is None else value / rounds

        return dict(
            status="measured",
            window_seconds=delta(SCRAPE_CLOCK),
            decode_rounds=rounds,
            rows_per_round={
                outcome: per_round(f'ninfer_engram_row_lookups_total{{outcome="{outcome}"}}')
                for outcome in ("ram_hot", "row_cache", "disk_read")
            },
            disk_bytes_per_round=per_round("ninfer_engram_disk_read_bytes_total"),
            disk_batch=histogram_delta("ninfer_engram_disk_read_batch_seconds", delta, rounds),
            gather=histogram_delta(GATHER, delta, rounds),
            helper_host_join=histogram_delta(
                "ninfer_expert_helper_decode_host_join_phase_seconds", delta, rounds
            ),
        )
    except (OSError, ValueError) as exc:
        return dict(status="scrape failed", error=str(exc))


def capture(name, dest, cells):
    cell = cells[name]
    stop = threading.Event()
    prefix = None
    if cell.context:
        prefix = long_prefix(cell)
        _, usage = stream_request(
            request_body(cell, -1, prefix, prime=True),
            None,
            threading.Event(),
            stop,
            timeout=cell.timeout,
        )
        validate_usage(cell, *usage, prime=True)
        print(f"{name}: primed system prefix ({usage[0]} prompt tokens)", flush=True)
    gate = threading.Barrier(cell.concurrency)
    ready = [threading.Event() for _ in range(cell.concurrency)]
    with ThreadPoolExecutor(cell.concurrency) as pool:
        futures = [
            pool.submit(stream_request, request_body(cell, i, prefix), gate, event, stop)
            for i, event in enumerate(ready)
        ]
        try:
            deadline = time.monotonic() + 60
            while not all(event.is_set() for event in ready):
                if any(future.done() for future in futures) or time.monotonic() >= deadline:
                    for future in futures:
                        if future.done():
                            future.result()
                    raise RuntimeError(f"{name} did not get all streams into decode")
                stop.wait(0.04)
            time.sleep(cell.warmup)
            save_server_metrics(dest.with_name(METRICS_BEFORE))
            nsys(
                "start",
                f"--session={SESSION}",
                *START_TRACE_FLAGS,
                "-o",
                str(dest),
            )
            time.sleep(CAPTURE_SECONDS)
            # Scrape before stopping: nsys exports for seconds while decoding continues.
            save_server_metrics(dest.with_name(METRICS_AFTER))
            nsys("stop", f"--session={SESSION}")
            for suffix in (".nsys-rep", ".sqlite"):
                if not dest.with_suffix(suffix).stat().st_size:
                    raise RuntimeError(f"empty Nsight export: {dest.with_suffix(suffix)}")
            # Usage arrives only after draining outside the measured window.
            counts, usages = zip(*(future.result() for future in futures), strict=True)
            for usage in usages:
                validate_usage(cell, *usage)
            receipt = dest.with_name("flushed.tmp")
            receipt.write_text(json.dumps(usages) + "\n")
            receipt.replace(dest.with_name("flushed"))
        finally:
            stop.set()
        print(f"{name} SSE chunks: {list(counts)}", flush=True)


def settlements(kernels, api, dtoh):
    """Identify target graphs and their settlement, including incomplete rounds."""
    by_correlation = defaultdict(list)
    for kernel in kernels:
        by_correlation[kernel[2]].append(kernel)
    workers = defaultdict(list)
    for start, end, corr, name, thread in api:
        workers[thread].append((start, end, corr, name))
    streams = []
    for worker in workers.values():
        graphs = [
            i for i, (_, _, _, name) in enumerate(worker) if name.startswith("cudaGraphLaunch")
        ]
        if not graphs:
            continue
        rounds = []
        for i, j in zip(graphs, [*graphs[1:], len(worker)], strict=True):
            launch, _, target_corr, _ = worker[i]
            target = by_correlation[target_corr]
            joins = [x for _, _, _, name, x, *_ in target if name == JOIN]
            if len(joins) != 40 or len(set(joins)) != 1:
                continue
            widths = [y for _, _, _, name, _, y, _ in target if name == ACCEPT]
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
                    for pos, (_, _, corr, name) in enumerate(suffix)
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
                        for pos, (_, _, corr, name) in enumerate(suffix)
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
                        for _, end, _, name in suffix[settled_after + 1 :]
                        if name.startswith("cudaStreamSynchronize")
                    ),
                    None,
                )
            )
            rounds.append((concurrency, width, launch, target_corr, end))
        if rounds:
            streams.append(rounds)
    if len(streams) != 1:
        raise ValueError(f"expected one target graph worker, found {len(streams)}")
    return streams[0]


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            lo, hi = merged[-1]
            merged[-1] = lo, max(hi, end)
        else:
            merged.append((start, end))
    return merged


def span(intervals):
    return sum(hi - lo for lo, hi in intervals)


def clip(intervals, lo, hi):
    return [(max(lo, start), min(hi, end)) for start, end in intervals if start < hi and end > lo]


def is_shared_expert(name, grid_x, signature):
    if name == "i8g32_produce_kernel":
        return "I8G32ClampedSwigluSource" in signature
    if "S8A8Q5kWeights" not in signature:
        return False
    # Decode fuses the two 2304-row gate/up projections at 16 rows per CTA.
    # Shared down and attention output both launch 320 CTAs; only shared down
    # uses programmatic launch (the final boolean template argument).
    if name == "s8_a8_linear_kernel":
        return grid_x == 288 or (grid_x == 320 and "(bool)1>" in signature)
    # Staged gate and up launch separately at 64 rows per CTA; down uses 128.
    return name == "s8_a8_staged_kernel" and grid_x in (36, 40)


def phase(name, corr, grid_x, signature, target_corr, drafts):
    if name == JOIN:
        return "helper_join"
    if corr in drafts:
        return "sampling_dspark"
    if corr == target_corr and is_shared_expert(name, grid_x, signature):
        return "moe_expert"
    for label, prefixes in KERNEL_PHASES.items():
        if name.startswith(prefixes):
            return label
    return "other_cuda"


def round_shares(lo, hi, launch, target_corr, columns, kernels, copies, memsets, masks, drafts):
    groups = defaultdict(list)
    for start, end, corr, name, grid_x, _, signature in kernels:
        groups[phase(name, corr, grid_x, signature, target_corr, drafts)].append((start, end))

    # Feeder callbacks run serially on a transfer branch. CUDA does not time the
    # gathers themselves: graph submission and the first H2D's end bound the two
    # callback starts from below; each H2D start bounds its callback end from above.
    uploads = [
        (start, end, stream)
        for start, end, corr, kind, size, stream in copies
        if corr == target_corr
        and kind == 1
        and size == columns * ENGRAM_COLUMN_BYTES
        and launch <= start
        and end <= hi
    ]
    eng = None
    if len(uploads) == 2 and uploads[0][2] == uploads[1][2]:
        (start0, end0, _), (start1, end1, _) = uploads
        if end0 <= start1:
            eng = [(launch, start0), (end0, start1)]
            groups["engram_h2d"] = [(start0, end0), (start1, end1)]

    busy = union(
        [(start, end) for start, end, *_ in kernels]
        + clip([(start, end) for start, end, *_ in copies], lo, hi)
        + clip(memsets, lo, hi)
    )
    idle = [(end, start) for (_, end), (start, _) in pairwise([(lo, lo), *busy, (hi, hi)])]
    shares_ns = {
        name: span(union(groups[name])) for name in (*KERNEL_PHASES, "helper_join", "other_cuda")
    }
    shares_ns.update(
        gpu_idle=span(idle),
        gpu_idle_before_target=span(clip(idle, lo, launch)),
        grammar_masks_nvtx=span(union(clip(masks, lo, hi))) if masks else None,
        engram_h2d=None if eng is None else span(groups["engram_h2d"]),
        engram_pre_h2d_window=None if eng is None else span(eng),
        engram_pre_h2d_gpu_idle=None
        if eng is None
        else sum(span(clip(idle, start, end)) for start, end in eng),
    )
    return {name: (None if ns is None else 100 * ns / (hi - lo)) for name, ns in shares_ns.items()}


def graph_builds(api, lo, hi):
    """Count graph instantiations in a round: first captures, and recaptures after an eviction."""
    return sum(
        name.startswith("cudaGraphInstantiate") and lo <= start < hi for start, _, _, name, _ in api
    )


def ungraphed_forwards(kernels, rounds):
    """Count forwards issued without a target graph, which have no attributable round."""
    targets = {corr for _, _, _, corr, _ in rounds}
    return sum(k[3] == JOIN and k[2] not in targets for k in kernels) // 40


def distribution(durations):
    return dict(
        mean_ms=statistics.mean(durations),
        median_ms=statistics.median(durations),
        p95_ms=statistics.quantiles(durations, n=100, method="inclusive")[94]
        if len(durations) > 1
        else durations[0],
    )


def median_shares(measurements):
    medians = {}
    coverage = {}
    for name in measurements[0]["share_pct"]:
        values = [m["share_pct"][name] for m in measurements if m["share_pct"][name] is not None]
        coverage[name] = len(values)
        medians[name] = statistics.median(values) if values else None
    return dict(median_round_share_pct=medians, attribution_rounds=coverage)


def by_draft_length(measurements):
    """Summarize each draft length over its replayed rounds; count graph-building rounds apart."""
    groups = defaultdict(list)
    for m in measurements:
        groups[m["verify_width"] - 1].append(m)
    rows = []
    for length, group in sorted(groups.items()):
        replayed = [m for m in group if not m["graph_builds"]]
        row = dict(
            draft_length=length,
            rounds=len(group),
            graph_build_rounds=len(group) - len(replayed),
            replayed_rounds=len(replayed),
        )
        if replayed:
            row.update(
                distribution([m["duration_ms"] for m in replayed]),
                median_before_target_ms=statistics.median(m["before_target_ms"] for m in replayed),
                median_target_ms=statistics.median(m["target_ms"] for m in replayed),
                **median_shares(replayed),
            )
        rows.append(row)
    return rows


def analyze(path, concurrency):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError(f"invalid Nsight export: {path}")
        kernels = db.execute(
            """SELECT k.start,k.end,k.correlationId,s.value,k.gridX,k.gridY,d.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
            JOIN StringIds d ON k.demangledName=d.id ORDER BY k.start"""
        ).fetchall()
        api = db.execute(
            """SELECT r.start,r.end,r.correlationId,s.value,r.globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON r.nameId=s.id ORDER BY r.start"""
        ).fetchall()
        tables = {
            name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        copies = []
        dtoh = defaultdict(set)
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            copies = db.execute(
                """SELECT start,end,correlationId,copyKind,bytes,streamId
                FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start"""
            ).fetchall()
            for _, _, corr, kind, size, _ in copies:
                if kind == 2:
                    dtoh[corr].add(size)
        memsets = []
        if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
            memsets = db.execute(
                "SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMSET ORDER BY start"
            ).fetchall()
        masks = []
        if "NVTX_EVENTS" in tables:
            masks = db.execute(
                """SELECT n.start,n.end FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
                WHERE COALESCE(n.text,s.value)='token_grammar.masks' AND n.end > n.start"""
            ).fetchall()

    rounds = settlements(kernels, api, dtoh)
    starts = [kernel[0] for kernel in kernels]
    graphs = {corr for _, _, corr, name, _ in api if name.startswith("cudaGraphLaunch")}
    drafts = {corr for _, _, corr, name, *_ in kernels if name in DRAFT_MARKERS and corr in graphs}
    measurements = []
    tally = Counter()
    for (previous, _, _, _, lo), (current, width, launch, corr, hi) in pairwise(rounds):
        if (
            previous != concurrency
            or current != concurrency
            or lo is None
            or hi is None
            or not lo <= launch < hi
        ):
            continue
        window = kernels[bisect.bisect_left(starts, lo) : bisect.bisect_left(starts, hi)]
        if sum(name == JOIN for _, _, _, name, *_ in window) != 40:
            continue
        if sum(name == COMMIT for _, _, _, name, *_ in window) != 3:
            continue
        if any(end > hi for _, end, *_ in window):
            continue
        measurements.append(
            dict(
                duration_ms=(hi - lo) / 1e6,
                before_target_ms=(launch - lo) / 1e6,
                target_ms=(hi - launch) / 1e6,
                verify_width=width,
                graph_builds=graph_builds(api, lo, hi),
                share_pct=round_shares(
                    lo, hi, launch, corr, current * width, window, copies, memsets, masks, drafts
                ),
            )
        )
        for start, end, _, name, *_ in window:
            tally[name] += end - start
    if not measurements:
        raise ValueError(f"{path}: no complete C{concurrency} decode rounds")
    durations = [m["duration_ms"] for m in measurements]
    total = 1e6 * sum(durations)
    return dict(
        concurrency=concurrency,
        rounds=len(measurements),
        **distribution(durations),
        **median_shares(measurements),
        draft_lengths=by_draft_length(measurements),
        ungraphed_forwards=ungraphed_forwards(kernels, rounds),
        decode_rounds=measurements,
        engram_disk_rows_per_round=None,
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
        name, dest, *plan = args
        if plan not in ([], ["override"]):
            raise SystemExit(f"unknown capture plan: {plan}")
        capture(name, Path(dest), OVERRIDE_CELLS if plan else CELLS)
    else:
        raise SystemExit(f"unknown internal operation: {operation}")
