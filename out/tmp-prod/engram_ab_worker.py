"""Isolated 1214 A/B workload and restart-level decode analysis (standard library only)."""

import errno
import hashlib
import http.client
import json
import math
import os
import re
import socket
import statistics as stats
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from itertools import pairwise
from pathlib import Path

CONCURRENCIES = (1, 4, 8, 12)
BLOCKS = ("ABBA", "BAAB")
PASSES = "".join(BLOCKS)
TOKENS = 1280
WARMUP_TOKENS = 96
SCRAPE_SECONDS = 15
CELL_SECONDS = 90
READY_SECONDS = 90
PORT = 8002
LOCK_FDS = (8, 9)
DEADLINE_EXIT = 124
ROWS = "ninfer_engram_row_lookups_total"
BYTES = "ninfer_engram_disk_read_bytes_total"
DISK = "ninfer_engram_disk_read_batch_seconds"
GATHER = "ninfer_engram_decode_gather_seconds"
JOIN = "ninfer_expert_helper_decode_host_join_phase_seconds"
HISTOGRAMS = (DISK, GATHER, JOIN)
BUCKETS_NS = (
    1000,
    5000,
    10000,
    25000,
    50000,
    100000,
    250000,
    500000,
    1000000,
    2500000,
    5000000,
    10000000,
    25000000,
    50000000,
    100000000,
    1000000000,
)
OUTCOMES = ("ram_hot", "row_cache", "disk_read")


def cell_plan(block):
    order = CONCURRENCIES if block == 0 else CONCURRENCIES[::-1]
    return [(f"{i + 1:02d}-{arm}", arm, order) for i, arm in enumerate(BLOCKS[block])]


def receipt_paths(directory, block):
    return [directory / name / f"c{c}.json" for name, _, order in cell_plan(block) for c in order]


def require_receipts(directory, block):
    for path in receipt_paths(directory, block):
        if not path.is_file():
            raise ValueError(f"missing expected receipt: {path}")


def completed_blocks(root):
    """A block is usable only after a single session publishes its commit marker."""
    blocks = {}
    for block, order in enumerate(BLOCKS):
        markers = list(root.glob(f"attempt-*/block-{block + 1}-{order}/complete.json"))
        if len(markers) > 1:
            raise ValueError(f"multiple committed sessions for block {block + 1}")
        if markers:
            directory = markers[0].parent
            require_receipts(directory, block)
            blocks[block] = directory
    return blocks


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    tmp.replace(path)


class DeadlineReached(RuntimeError):
    pass


@contextmanager
def connection(path, deadline):
    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError(f"{path}: I/O deadline expired")
        return left

    with closing(http.client.HTTPConnection("127.0.0.1", PORT, timeout=remaining())) as conn:
        conn.connect()
        # A per-read timeout cannot stop a peer trickling an incomplete SSE line. Shut
        # down the socket at the absolute deadline, even if HTTPConnection has handed
        # ownership of its descriptor over to the response's buffered reader.
        with conn.sock.dup() as interrupt:
            expired = threading.Event()

            def expire():
                expired.set()
                try:
                    interrupt.shutdown(socket.SHUT_RDWR)
                except OSError as exc:
                    if exc.errno != errno.ENOTCONN:
                        raise

            timer = threading.Timer(remaining(), expire)
            timer.start()
            try:
                yield conn
                remaining()
            except (OSError, http.client.HTTPException, RuntimeError) as exc:
                if expired.is_set():
                    raise TimeoutError(f"{path}: I/O deadline expired") from exc
                raise
            finally:
                timer.cancel()
                timer.join()


def get(path, deadline):
    with connection(path, deadline) as conn:
        conn.request("GET", path)
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"{path}: HTTP {response.status}")
            return response.read().decode()


def read_metrics(text, changed):
    samples = {}
    for line in text.splitlines():
        if line.startswith((ROWS, BYTES, *HISTOGRAMS)):
            key, value = line.split()
            if key in samples:
                raise ValueError(f"duplicate metric {key}")
            samples[key] = value
    if not changed:
        if samples:
            raise ValueError("new Engram series appeared on the base server")
        return {}

    for key in [BYTES, *(f'{ROWS}{{outcome="{outcome}"}}' for outcome in OUTCOMES)]:
        samples[key] = int(samples[key])
    if samples[BYTES] % 4096:
        raise ValueError("Engram disk bytes are not whole 4096-byte pages")
    for family in HISTOGRAMS:
        count_key, sum_key = f"{family}_count", f"{family}_sum"
        count, seconds = int(samples[count_key]), float(samples[sum_key])
        samples[count_key], samples[sum_key] = count, seconds
        buckets = []
        for key in samples:
            if key.startswith(f"{family}_bucket"):
                match = re.fullmatch(r'\{le="([^\"]+)"\}', key.removeprefix(f"{family}_bucket"))
                if not match:
                    raise ValueError(f"invalid bucket labels: {key}")
                samples[key] = int(samples[key])
                buckets.append((float(match[1]), samples[key]))
        buckets.sort()
        if (
            [bound for bound, _ in buckets] != [*(ns / 1e9 for ns in BUCKETS_NS), math.inf]
            or buckets[-1][1] != count
            or not math.isfinite(seconds)
            or any(a[1] > b[1] for a, b in pairwise(buckets))
        ):
            raise ValueError(f"inconsistent histogram: {family}")
    if any(not isinstance(value, (int, float)) or value < 0 for value in samples.values()):
        raise ValueError("invalid Engram sample")
    return samples


def check_idle(before, after, logged_batches):
    if not after:
        return
    delta = {key: value - before[key] for key, value in after.items()}
    pages = delta[BYTES] // 4096
    disk_rows = delta[f'{ROWS}{{outcome="disk_read"}}']
    batches = delta[f"{DISK}_count"]
    if not 0 <= batches <= pages <= disk_rows or not (
        bool(batches) == bool(pages) == bool(disk_rows)
    ):
        raise ValueError("quiescent Engram disk batches, pages and logical misses disagree")
    if sum(delta[f'{ROWS}{{outcome="{outcome}"}}'] for outcome in OUTCOMES) <= 0:
        raise ValueError("Engram logical lookups did not advance with the workload")
    for family in (GATHER, JOIN):
        if delta[f"{family}_count"] < logged_batches or delta[f"{family}_sum"] <= 0:
            raise ValueError(f"{family} did not advance with the workload")
    if pages and delta[f"{DISK}_sum"] <= 0:
        raise ValueError("disk reads did not advance the disk batch timer")


class Scrapes:
    """One scrape clock per server. Sample idle boundaries on that clock, not in bursts."""

    def __init__(self, directory, changed):
        self.directory = directory
        self.changed = changed
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.error = None
        self.latest = (-math.inf, {})
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        due = time.monotonic()
        previous = None
        try:
            index = 0
            while not self.stop.wait(max(0, due - time.monotonic())):
                started = time.monotonic()
                text = get("/metrics", started + 3)
                (self.directory / f"metrics-{index:03d}.prom").write_text(text)
                row = read_metrics(text, self.changed)
                if previous is not None and (
                    row.keys() != previous.keys()
                    or any(row[key] < old for key, old in previous.items())
                ):
                    raise ValueError("Engram series changed or cumulative samples decreased")
                previous = row
                with self.condition:
                    self.latest = (started, row)
                    self.condition.notify_all()
                due = started + SCRAPE_SECONDS
                index += 1
        except (OSError, ValueError, KeyError, RuntimeError, http.client.HTTPException) as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()

    def after(self, when, deadline):
        with self.condition:
            while self.latest[0] < when and self.error is None:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise RuntimeError("no scheduled metrics scrape before cell deadline")
                self.condition.wait(left)
            if self.error is not None:
                raise RuntimeError(f"metrics scrape failed: {self.error}") from self.error
            return self.latest[1]

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.stop.set()
        self.thread.join()


def request_body(c, index, tokens, *, warm):
    case = 10007 + 113 * index + 139 * c + (71 if warm else 0)
    prompt = (
        f"Synthetic case {case}. Write a long textbook chapter about incremental build systems. "
        "Explain dependency tracking, cache invalidation, quiet failures, and distributed execution "
        "in detailed prose. Give a different worked example in every section. Continue with concrete "
        "examples for at least 5000 words; do not conclude early."
    )
    return {
        "model": "deepseek",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": tokens,
        "seed": case,
        "ninfer": {"cache_write": False},
    }


def request(c, index, tokens, gate, deadline, *, warm):
    with connection("/v1/chat/completions", deadline) as conn:
        gate.wait(timeout=min(10, max(0, deadline - time.monotonic())))
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(request_body(c, index, tokens, warm=warm)),
            {"Content-Type": "application/json"},
        )
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(
                    f"synthetic request HTTP {response.status}: {response.read(2048)!r}"
                )
            usage = finish = None
            while line := response.readline():
                if line.rstrip() == b"data: [DONE]":
                    break
                if not line.startswith(b"data: "):
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError(f"synthetic stream: {event['error']}")
                if event.get("usage") is not None:
                    usage = event["usage"]
                for choice in event["choices"]:
                    finish = choice.get("finish_reason") or finish
            else:
                raise RuntimeError("synthetic stream ended before [DONE]")
            if (
                finish != "length"
                or not usage
                or usage["completion_tokens"] != tokens
                or usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) != 0
            ):
                raise RuntimeError(
                    f"expected an uncached {tokens}-token completion, got {finish}: {usage}"
                )
            return usage["prompt_tokens"]


def wave(c, tokens, deadline, *, warm):
    gate = threading.Barrier(c)
    with ThreadPoolExecutor(c) as pool:
        tasks = [
            pool.submit(request, c, row, tokens, gate, deadline, warm=warm) for row in range(c)
        ]
        return sorted(task.result() for task in tasks)


def log_wave(path, offset, last_batch, c, tokens, deadline, *, startup=False):
    """Return one complete wave; wait for the asynchronous speculation writer to flush."""
    while time.monotonic() < deadline:
        with path.open("rb") as stream:
            stream.seek(offset)
            data = stream.read()
        end = data.rfind(b"\n") + 1
        records = [json.loads(line) for line in data[:end].splitlines()]
        if any(row["type"] == "drops" and row["count"] for row in records):
            raise ValueError("speculation log dropped records")
        done = [row for row in records if row["type"] == "request"]
        if len(done) == c:
            min_tokens = 0 if startup else tokens
            if len({row["id"] for row in done}) != c or any(
                row["outcome"] != 0 or not min_tokens <= row["output_tokens"] <= tokens
                for row in done
            ):
                raise ValueError("speculation log did not confirm the expected completions")
            batches = [row["batch"] for row in records if row["type"] == "timing"]
            if (not batches and not startup) or batches != list(
                range(last_batch + 1, last_batch + len(batches) + 1)
            ):
                raise ValueError("missing or out-of-order batch in speculation log")
            return offset + end, last_batch + len(batches), records
        if len(done) > c:
            raise ValueError("unexpected request in speculation log")
        time.sleep(0.05)
    raise RuntimeError("speculation log did not flush the entire wave before the deadline")


def timings(records, c):
    """Keep fixed-width, fully walked interior rounds; stratify by work and context progress."""
    requests = {row["id"] for row in records if row["type"] == "request"}
    lanes = defaultdict(list)
    batches = []
    output = Counter()
    kept = []
    for row in records:
        if row["type"] == "round":
            lanes[row["batch"]].append(row)
        elif row["type"] == "timing":
            batches.append(row)
    seen = set()
    for batch in batches:
        number, width, k = batch["batch"], batch["c"], batch["k"]
        rows = lanes.pop(number)
        ids = {row["id"] for row in rows}
        ms = batch["replay_ms"]
        if (
            number in seen
            or len(rows) != width
            or len(ids) != width
            or not ids <= requests
            or not batch["valid"]
            or not batch["helper"]
            or not math.isfinite(ms)
            or ms <= 0
            or not 1 <= width <= c
            or not 0 <= k <= 5
            or any(
                row["k"] != k
                or row["c"] != width
                or not row["helper"]
                or not 0 <= row["accepted"] <= row["extent"] <= k
                or not row["accepted"] <= row["published"] <= k + 1
                for row in rows
            )
        ):
            raise ValueError(f"invalid speculation records for batch {number}")
        seen.add(number)
        progress = max(output[identifier] for identifier in ids)
        for row in rows:
            output[row["id"]] += row["published"]
        if (
            width == c
            and 32 <= progress < TOKENS - 32
            and all(row["full_walk"] and row["published"] > 0 for row in rows)
        ):
            accepted = sum(row["accepted"] for row in rows)
            extent = sum(row["extent"] for row in rows)
            published = sum(row["published"] for row in rows)
            shape = [2 * progress // TOKENS, k, extent // c, 2 * accepted // c]
            kept.append([shape, ms, accepted, extent, published])
    if lanes or set(output) != requests or len(kept) < 100:
        raise ValueError(f"incomplete timing log or fewer than 100 interior C{c} rounds")
    return kept, len(batches)


def check_window(deadline, seconds):
    if time.monotonic() + seconds >= deadline:
        raise DeadlineReached(
            "not enough time for the next start or cell; rerun to restart the incomplete block"
        )


def check_ready(server, deadline):
    ready_by = min(deadline, time.monotonic() + READY_SECONDS)
    while time.monotonic() < ready_by:
        if server.poll() is not None:
            raise RuntimeError(f"server exited ({server.returncode}); inspect server.log")
        try:
            get("/health", min(time.monotonic() + 3, ready_by))
        except (OSError, RuntimeError, http.client.HTTPException):
            time.sleep(1)
        else:
            return
    raise RuntimeError("isolated server did not become ready")


def run_pass(directory, name, arm, order, argv, executable, deadline):
    check_window(deadline, READY_SECONDS + CELL_SECONDS)
    directory.mkdir()
    started = {"arm": arm, "concurrency_order": order, "started_at": time.time()}
    atomic_json(directory / "start.json", started)
    log = directory / "speculation.jsonl"
    argv = list(argv)
    for key, value in {
        "--host": "127.0.0.1",
        "--expert-route-profile": str(directory / "routes.json"),
        "--speculation-log": str(log),
        "--request-log-jsonl": str(directory / "requests.jsonl"),
    }.items():
        argv[argv.index(key) + 1] = value
    # The campaign root is private, but its owner can read the synthetic evidence
    # without Docker/root even when the server would create these files with mode 0600.
    for path in (log, directory / "requests.jsonl"):
        path.touch(exist_ok=False)
        path.chmod(0o644)
    with (directory / "server.log").open("w") as console:
        print(f"Starting {name}: {directory}", flush=True)
        # Execute the verified open inode, not a later lookup of its volume pathname.
        server = subprocess.Popen(
            ["nice", "-n", "-10", f"/proc/self/fd/{executable.fileno()}", *argv[1:]],
            stdout=console,
            stderr=subprocess.STDOUT,
            pass_fds=(*LOCK_FDS, executable.fileno()),
        )
        try:
            check_ready(server, deadline)
            with Scrapes(directory, arm == "B") as scrapes:
                startup_end = min(deadline, time.monotonic() + 5)
                before = scrapes.after(0, startup_end)
                # The server's built-in four-token warm-up runs before /health is available.
                # Skip its log records and use the already-warmed counters as the idle baseline.
                offset, last_batch, _ = log_wave(log, 0, 0, 1, 4, startup_end, startup=True)
                for c in order:
                    check_window(deadline, CELL_SECONDS)
                    cell_started = time.time()
                    cell_end = time.monotonic() + CELL_SECONDS
                    print(f"{name} C{c}", flush=True)
                    wave(c, WARMUP_TOKENS, cell_end, warm=True)
                    offset, warm_end, _ = log_wave(
                        log, offset, last_batch, c, WARMUP_TOKENS, cell_end
                    )
                    prompts = wave(c, TOKENS, cell_end, warm=False)
                    offset, batch_end, measured = log_wave(
                        log, offset, warm_end, c, TOKENS, cell_end
                    )
                    rounds, count = timings(measured, c)
                    after = scrapes.after(time.monotonic(), cell_end)
                    check_idle(before, after, batch_end - last_batch)
                    last_batch = batch_end
                    before = after
                    atomic_json(
                        directory / f"c{c}.json",
                        {
                            "started_at": cell_started,
                            "finished_at": time.time(),
                            "rounds": rounds,
                            "batches": count,
                            "prompts": prompts,
                            "tokens": c * TOKENS,
                            "metrics_checked": True,
                        },
                    )
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    if server.wait(timeout=15) != 0:
                        raise RuntimeError("isolated server exited unsuccessfully on shutdown")
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
                    raise RuntimeError("isolated server did not shut down cleanly") from None
        if server.returncode != 0:
            raise RuntimeError(f"isolated server exited unsuccessfully ({server.returncode})")
    atomic_json(directory / "finish.json", {"finished_at": time.time()})


def snapshot(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def file_digest(stream):
    # OpenSSL avoids Python overhead on the two large files; they are on different storage.
    digest = subprocess.run(
        ["openssl", "dgst", "-sha256", "-r"],
        stdin=stream,
        text=True,
        capture_output=True,
        check=True,
    )
    return digest.stdout.split()[0]


def verify(path, expected):
    before = snapshot(path)
    with path.open("rb") as source:
        if file_digest(source) != expected or snapshot(path) != before:
            raise ValueError(f"SHA-256 mismatch or input changed: {path}")
    print(f"SHA-256 PASS: {path}", flush=True)
    return before


def run_worker(run):
    if os.getpid() == 1 or any(
        not os.path.samefile(f"/proc/self/fd/{fd}", lock)
        for fd, lock in zip(LOCK_FDS, ("/locks/gpu-queue", "/locks/gpu"), strict=True)
    ):
        raise RuntimeError("worker must be supervised and inherit both GPU locks")
    root = run.parent
    plan = json.loads((run / "plan.json").read_text())
    deadline = time.monotonic() + (plan["deadline"] - time.time())
    inputs = {Path(path): pin for path, pin in plan["inputs"].items()}
    with ThreadPoolExecutor(2) as pool:
        futures = {path: pool.submit(verify, path, pin) for path, pin in inputs.items()}
        snapshots = {path: future.result() for path, future in futures.items()}
    finished = completed_blocks(root)
    for block, sequence in enumerate(BLOCKS):
        if block in finished:
            continue
        directory = run / f"block-{block + 1}-{sequence}"
        passes = cell_plan(block)
        atomic_json(
            directory / "start.json",
            {"session": run.name, "started_at": time.time(), "starts": passes},
        )
        for name, arm, order in passes:
            if any(snapshot(path) != state for path, state in snapshots.items()):
                raise ValueError("mounted pack or Engram changed after verification")
            binary, pin = plan["servers"][arm]
            with Path(binary).open("rb") as executable:
                if hashlib.file_digest(executable, "sha256").hexdigest() != pin:
                    raise ValueError(f"server SHA-256 mismatch: {binary}")
                if not os.access(f"/proc/self/fd/{executable.fileno()}", os.X_OK):
                    raise RuntimeError(f"pinned server is not executable: {binary}")
                run_pass(directory / name, name, arm, order, plan["argv"], executable, deadline)
        require_receipts(directory, block)
        atomic_json(directory / "complete.json", {"finished_at": time.time()})


def standardize(cells):
    """Use the same overlap weights in all eight restarts, without pooling their errors."""
    groups = []
    for cell in cells:
        grouped = defaultdict(list)
        for shape, ms, *_ in cell["rounds"]:
            grouped[tuple(shape)].append(ms)
        groups.append(grouped)
    shared = set.intersection(*(set(group) for group in groups))
    weights = {
        key: min(
            len(group[key]) / len(cell["rounds"]) for group, cell in zip(groups, cells, strict=True)
        )
        for key in sorted(shared)
    }
    overlap = sum(weights.values())
    if overlap < 0.60:
        raise ValueError(f"only {overlap:.1%} common acceptance/shape/progress support (<60%)")
    means = [
        sum(weight * stats.mean(group[key]) for key, weight in weights.items()) / overlap
        for group in groups
    ]
    return means, overlap


def block_effects(means):
    """Log B/A contrasts, orthogonal to each block's intercept and linear drift."""
    logs = [math.log(mean) for mean in means]
    if len(logs) != len(PASSES):
        raise ValueError("contrast requires both complete blocks")
    return [
        sum(
            y * (0.5 if arm == "B" else -0.5) for arm, y in zip(order, logs[i : i + 4], strict=True)
        )
        for i, order in zip((0, 4), BLOCKS, strict=True)
    ]


def percent(log_ratio):
    return 100 * math.expm1(log_ratio)


def contrast(effects):
    estimate = stats.mean(effects)
    # Use block-to-block spread, not the number of logged rounds, for uncertainty.
    half = 12.706205 * stats.stdev(effects) / math.sqrt(len(effects))
    return estimate, estimate - half, estimate + half, half


def report(root, status):
    finished = completed_blocks(root)
    lines = [
        "# DeepSeek 1214 Engram metrics: decode A/B",
        "",
        f"Run status: **{status}**.",
        "Latency comparison under the same submitted load; not an equal-work instrumentation",
        "cost measurement. Positive change means B is slower.",
        "",
    ]
    for block, order in enumerate(BLOCKS):
        if block in finished:
            directory = finished[block].relative_to(root)
            lines.append(f"- Block {block + 1} ({order}): `{directory}`.")
        else:
            lines.append(f"- Block {block + 1} ({order}): pending; no committed block.")
    lines.extend(
        [
            "",
            "Run/session, block, start and cell timestamps are recorded with the evidence. Only",
            "committed blocks contribute to estimates; incomplete attempts are diagnostic only.",
            "The pooled interval is a two-sided 95% t interval (one df), using the spread of",
            "the two block contrasts as if they were independent Gaussian estimates of one",
            "effect. With two blocks this is a noisy, conditional sensitivity check, not a",
            "bound on order drift or a simultaneous interval across concurrency levels.",
            "",
            "| C | Timed rounds A/B | Draft acceptance A/B | Common support | Round ms A/B | Raw change | Adjusted ABBA / BAAB | Pooled adjusted [95% CI] | Spread sensitivity (+ margin) |",
            "|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
        ]
    )
    for c in CONCURRENCIES:
        if len(finished) != len(BLOCKS):
            lines.append(f"| {c} | pending | | | | | | | |")
            continue
        cells = [
            json.loads((finished[block] / name / f"c{c}.json").read_text())
            for block in range(len(BLOCKS))
            for name, _, _ in cell_plan(block)
        ]
        if (
            any(cell["tokens"] != c * TOKENS for cell in cells)
            or len({tuple(cell["prompts"]) for cell in cells}) != 1
        ):
            raise ValueError(f"C{c}: completion quota or prompt token counts differ")
        arms = [
            [
                row
                for arm, cell in zip(PASSES, cells, strict=True)
                if arm == want
                for row in cell["rounds"]
            ]
            for want in "AB"
        ]
        counts = "/".join(str(len(rows)) for rows in arms)
        acceptance = []
        for rows in arms:
            total = sum(row[3] for row in rows)
            acceptance.append(f"{sum(row[2] for row in rows) / total:.2%}" if total else "K0 only")
        raw = [stats.mean(row[1] for row in cell["rounds"]) for cell in cells]
        raw_change = percent(stats.mean(block_effects(raw)))
        left = f"| {c} | {counts} | {' / '.join(acceptance)} |"
        try:
            means, support = standardize(cells)
        except ValueError as exc:
            lines.append(f"{left} {exc} | — | {raw_change:+.4f}% | — | not estimable | — |")
            continue
        speed = [
            stats.geometric_mean(ms for arm, ms in zip(PASSES, means, strict=True) if arm == want)
            for want in "AB"
        ]
        effects = block_effects(means)
        change, lo, hi, margin = map(percent, contrast(effects))
        by_block = " / ".join(f"{percent(effect):+.4f}%" for effect in effects)
        lines.append(
            f"{left} {support:.1%} | {speed[0]:.4f} / {speed[1]:.4f} | {raw_change:+.4f}% | "
            f"{by_block} | {change:+.4f}% [{lo:+.4f}%, {hi:+.4f}%] | {margin:.4g}% |"
        )
    lines.extend(
        [
            "",
            "Shape adjustment: reweight to the common distribution of context half, K,",
            "mean draft extent (whole token bins) and mean accepted drafts (half-token bins).",
            "Uses only full-concurrency, untruncated interior DSpark Program rounds, with",
            f"{TOKENS} requested completion tokens per lane per cell (warm-up excluded).",
            "Neither raw nor adjusted timings establish matching tokens, routes or rounds.",
            "Spread sensitivity is the upward CI margin relative to the pooled ratio. Compare",
            "the upper endpoint against the ~1% slowdown of interest; an interval reaching",
            "that threshold, or lack of common support, leaves the comparison inconclusive.",
            "Receipts imply scheduled Prometheus scrapes passed for that cell; raw scrapes,",
            "speculation and server request logs are in the same start directory.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    try:
        run_worker(Path(sys.argv[1]))
    except DeadlineReached as exc:
        print(f"CANCELLED: {exc}", file=sys.stderr)
        raise SystemExit(DEADLINE_EXIT) from None
    except (
        OSError,
        KeyError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
        http.client.HTTPException,
    ) as exc:
        raise SystemExit(f"ERROR: {exc}") from None
