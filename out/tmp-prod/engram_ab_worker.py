"""Isolated 1214 A/B workload and restart-level decode analysis (standard library only)."""

import hashlib
import http.client
import json
import math
import os
import re
import statistics as stats
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import pairwise
from pathlib import Path

CONCURRENCIES = (1, 4, 8, 12)
PASSES = "ABBAABBA"
TOKENS = 1280
WARMUP_TOKENS = 96
SCRAPE_SECONDS = 15
CELL_SECONDS = 90
READY_SECONDS = 90
PORT = 8002
LOCK_FDS = (8, 9)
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


def cell_plan():
    for index, arm in enumerate(PASSES):
        order = CONCURRENCIES if index < 4 else CONCURRENCIES[::-1]
        yield f"{index + 1:02d}-{arm}", arm, order


def complete(root, name, c):
    return (root / name / f"c{c}.json").is_file()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    tmp.replace(path)


def get(path):
    with closing(http.client.HTTPConnection("127.0.0.1", PORT, timeout=3)) as conn:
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
                text = get("/metrics")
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
    left = deadline - time.monotonic()
    if left <= 0:
        raise RuntimeError("cell deadline reached before request")
    with closing(http.client.HTTPConnection("127.0.0.1", PORT, timeout=min(25, left))) as conn:
        conn.connect()
        gate.wait(timeout=10)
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
                if time.monotonic() >= deadline:
                    raise RuntimeError("cell deadline reached during generation")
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
                raise ValueError("speculation log did not confirm expected completed work")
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
        raise RuntimeError(
            "not enough time to finish the next cell before the deadline; rerun to resume"
        )


def check_ready(server, deadline):
    ready_by = min(deadline, time.monotonic() + READY_SECONDS)
    while time.monotonic() < ready_by:
        if server.poll() is not None:
            raise RuntimeError(f"server exited ({server.returncode}); inspect server.log")
        try:
            get("/health")
        except (OSError, RuntimeError, http.client.HTTPException):
            time.sleep(1)
        else:
            return
    raise RuntimeError("isolated server did not become ready")


def run_pass(root, run, name, arm, order, argv, executable, deadline):
    pending = [i for i, c in enumerate(order) if not complete(root, name, c)]
    if not pending:
        return
    check_window(deadline, READY_SECONDS + CELL_SECONDS)
    directory = run / name
    directory.mkdir()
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
                # Replay completed predecessors to restore the same per-start cache history.
                for c in order[: max(pending) + 1]:
                    check_window(deadline, CELL_SECONDS)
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
                    if not complete(root, name, c):
                        atomic_json(
                            root / name / f"c{c}.json",
                            {
                                "rounds": rounds,
                                "batches": count,
                                "prompts": prompts,
                                "tokens": c * TOKENS,
                                "evidence": str(directory.relative_to(root)),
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
    for name, arm, order in cell_plan():
        if all(complete(root, name, c) for c in order):
            continue
        if any(snapshot(path) != state for path, state in snapshots.items()):
            raise ValueError("mounted pack or Engram changed after verification")
        binary, pin = plan["servers"][arm]
        with Path(binary).open("rb") as executable:
            if hashlib.file_digest(executable, "sha256").hexdigest() != pin:
                raise ValueError(f"server SHA-256 mismatch: {binary}")
            if not os.access(f"/proc/self/fd/{executable.fileno()}", os.X_OK):
                raise RuntimeError(f"pinned server is not executable: {binary}")
            run_pass(root, run, name, arm, order, plan["argv"], executable, deadline)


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


def contrast(means):
    """OLS on log round means: a separate intercept and linear order drift per ABBA block."""
    logs = [math.log(mean) for mean in means]
    treatment = [-0.5, 0.5, 0.5, -0.5] * 2
    drift = [-1.5, -0.5, 0.5, 1.5]
    # Treatment is orthogonal to both intercepts and both drift terms.
    estimate = sum(y * x for y, x in zip(logs, treatment, strict=True)) / 2
    rss = 0.0
    for i in (0, 4):
        block = logs[i : i + 4]
        intercept = stats.mean(block)
        slope = sum(t * y for t, y in zip(drift, block, strict=True)) / 5
        rss += sum(
            (y - intercept - slope * t - estimate * x) ** 2
            for y, t, x in zip(block, drift, treatment[i : i + 4], strict=True)
        )
    se = math.sqrt(rss / (3 * 2))
    # Two-sided 95% t critical and 80%-power noncentrality for three residual degrees of freedom.
    half = 3.182446 * se
    return [100 * math.expm1(v) for v in (estimate, estimate - half, estimate + half, 4.2559 * se)]


def report(root):
    lines = [
        "# DeepSeek 1214 Engram metrics: decode A/B",
        "",
        "Two ABBA blocks, eight server starts. Positive change means B is slower.",
        "Individual two-sided 95% CIs and plug-in 80%-power minimum detectable slowdown (MDE)",
        "use restart-level variation, assuming independent Gaussian log-latency errors after",
        "removing block intercepts and linear order trends (3 residual df). They do not account",
        "for nonlinear drift or imply equivalence. Four CIs are not a simultaneous interval.",
        "",
        "| C | Timed rounds A/B | Draft acceptance A/B | Common support | Round ms A/B | Raw change | Adjusted change [95% CI] | Observed-noise MDE |",
        "|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for c in CONCURRENCIES:
        ready = [
            root / name / f"c{c}.json" for name, _, _ in cell_plan() if complete(root, name, c)
        ]
        if len(ready) != len(PASSES):
            lines.append(f"| {c} | pending ({len(ready)}/{len(PASSES)} starts) | | | | | | |")
            continue
        cells = [json.loads(path.read_text()) for path in ready]
        if len({(tuple(cell["prompts"]), cell["tokens"]) for cell in cells}) != 1:
            raise ValueError(f"C{c}: generated work or prompt token counts differ")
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
        raw_change = contrast(raw)[0]
        left = f"| {c} | {counts} | {' / '.join(acceptance)} |"
        try:
            means, support = standardize(cells)
        except ValueError as exc:
            lines.append(f"{left} {exc} | — | {raw_change:+.4f}% | not estimable | — |")
            continue
        speed = [
            stats.geometric_mean(ms for arm, ms in zip(PASSES, means, strict=True) if arm == want)
            for want in "AB"
        ]
        change, lo, hi, mde = contrast(means)
        mde_time_ns = speed[0] * mde * 1e4
        lines.append(
            f"{left} {support:.1%} | {speed[0]:.4f} / {speed[1]:.4f} | {raw_change:+.4f}% | "
            f"{change:+.4f}% [{lo:+.4f}%, {hi:+.4f}%] | {mde:.4g}% ({mde_time_ns:.3g} ns) |"
        )
    lines.extend(
        [
            "",
            "Shape adjustment: reweight to the common distribution of context half, K,",
            "mean draft extent (whole token bins) and mean accepted drafts (half-token bins).",
            "Uses only full-concurrency, untruncated interior DSpark Program rounds. Equal",
            f"work is {TOKENS} reported completion tokens per lane per cell (warm-up excluded).",
            "Raw timing includes changes in the work mix. A wide CI or MDE above the expected",
            "108-178 ns is not evidence of no cost. Conditioning does not remove route differences.",
            "A validated receipt implies scheduled Prometheus scrapes passed for that cell; raw",
            "scrapes and speculation/HTTP logs are in its attempt directory.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    try:
        run_worker(Path(sys.argv[1]))
    except (
        OSError,
        KeyError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
        http.client.HTTPException,
    ) as exc:
        raise SystemExit(f"ERROR: {exc}") from None
