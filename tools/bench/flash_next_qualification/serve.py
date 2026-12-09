#!/usr/bin/env python3
"""Loopback-only Flash-Next qualification client. All processes are owned by this run."""

import json
import subprocess
import time
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier
from urllib.error import URLError
from urllib.request import Request, urlopen

from compare import CELLS, GENRES, panel_requests

PORT = 18092
CHAT = (
    "Find and prove all integer solutions of 3x + 7y = 100 with x and y positive.",
    "A fair coin is tossed until two consecutive heads appear. Derive the expected number of tosses.",
    "Prove that the square of every odd integer is 1 modulo 8, then give a geometric interpretation.",
    "Implement and test a stable merge for two sorted Python iterators without materializing them first.",
    "Implement a bounded Rust LRU cache and discuss ownership and tests for eviction.",
    "Explain why a solar eclipse does not occur at every new moon. Address one common misconception.",
)


PROSE_TOPICS = (
    "barrier islands",
    "tidal salt marshes",
    "reef atolls",
    "volcanic lakes",
    "alpine scree fields",
    "urban tree canopies",
    "prairie potholes",
    "river deltas",
    "mangroves",
    "Mediterranean scrub",
    "temperate bogs",
    "desert washes",
    "kelp forests",
    "sand dune succession",
    "glacial retreat",
    "monsoon forests",
)
CODE_TOPICS = (
    "a persistent interval index",
    "a CSV dialect detector",
    "an LRU cache with TTL",
    "a streaming median",
    "a parallel task dependency scheduler",
    "a JSON patch interpreter",
    "a fixed-capacity circular log",
    "a small backtracking parser",
    "a trie with prefix search",
    "a merge iterator for sorted streams",
    "a time-series resampler",
    "a durable key/value journal",
    "a bounded in-memory packet queue",
    "a directed graph with cycle diagnostics",
    "a histogram with variable-width buckets",
    "a weighted fair queue",
)


def panel(genre, c, waves):
    topics = PROSE_TOPICS if genre == "prose" else CODE_TOPICS
    angle = (
        "a standalone introduction",
        "a worked example",
        "a comparison of two approaches",
        "an analysis of common mistakes",
    )
    prompts = []
    for i in range(c * waves):
        topic = topics[i % len(topics)]
        setting = angle[i // len(topics) % len(angle)]
        if genre == "prose":
            prompts.append(
                f"Write a detailed natural-history essay about {topic}, as {setting}. "
                "Use continuous prose and discuss both short-term and long-term change."
            )
        else:
            prompts.append(
                f"Write a complete Python implementation of {topic} using only the "
                f"standard library. Include tests and documentation, with {setting}."
            )
    if len(set(prompts)) != len(prompts):
        raise ValueError("requested more unique prompts than the panel contains")
    return [prompts[i : i + c] for i in range(0, len(prompts), c)]


def request(path, body=None, timeout=90):
    data = None if body is None else json.dumps(body).encode()
    req = Request(
        f"http://127.0.0.1:{PORT}{path}", data=data, headers={"Content-Type": "application/json"}
    )
    with urlopen(req, timeout=timeout) as response:
        return response.read()


@contextmanager
def server(args, output, c):
    common = [
        str(args.binary),
        str(args.weights),
        "--ngram-table",
        str(args.ngram_table),
        "--ngram-ram-capacity",
        "4096",
        "--expert-prefill-activation",
        "a8",
        "--kv-dtype",
        "nvfp4",
        "--kv-ram-capacity",
        "12288",
        "--max-concurrency",
        str(c),
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--model-id",
        "qwen",
        "--temperature",
        "1.0",
        "--default-thinking-token-budget",
        "8192",
        "--preserve-thinking",
    ]
    if args.helper_pci:
        common += [
            "--expert-helper-pci",
            args.helper_pci,
            "--expert-residency",
            "adaptive",
        ]
    if args.mode == "memory":
        # Auto policy is sensitive to configured C; this common context leaves C12 at 983040.
        common += ["--kv-capacity", "auto", "--max-context", "81920"]
    else:
        common += [
            "--kv-capacity",
            "600000" if args.qwen4 else "1000000",
            "--max-context",
            "131072" if args.qwen4 else "260000",
            "--speculation-log",
            str(output.with_suffix(".spec.jsonl")),
        ]
    fixed_k = 3 if args.mode == "tap" else args.fixed_k
    if fixed_k is not None:
        common += ["--spec", "dflash", "--draft-tokens", str(fixed_k)]
    if args.confidence is not None:
        common += [
            "--spec",
            "dflash",
            "--draft-tokens",
            "7" if args.helper_pci else "3",
            "--adaptive-draft",
        ]
        if args.confidence == "on":
            common += ["--dflash-confidence-gate"]
    # Refuse another listener rather than accidentally sending requests to it.
    try:
        request("/health", timeout=1)
    except URLError as error:
        if not isinstance(error.reason, ConnectionRefusedError):
            raise
    else:
        raise RuntimeError(f"port {PORT} already in use")
    with output.with_suffix(".serve.log").open("x") as log:
        log.write(json.dumps(common) + "\n")
        log.flush()
        with subprocess.Popen(common, stdout=log, stderr=subprocess.STDOUT) as child:
            try:
                deadline = time.monotonic() + 145
                while True:
                    if child.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError(f"{args.binary} not ready; see {log.name}")
                    try:
                        request("/health", timeout=1)
                        if child.poll() is None:
                            break
                    except (URLError, TimeoutError, ConnectionError):
                        time.sleep(0.5)
                yield
                if child.poll() is not None:
                    raise RuntimeError(f"{args.binary} exited during test; see {log.name}")
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=12)
                    except subprocess.TimeoutExpired as error:
                        child.kill()
                        child.wait()
                        raise RuntimeError(
                            f"{args.binary} did not drain; see {log.name}"
                        ) from error
            if child.returncode != 0:
                raise RuntimeError(f"{args.binary} exit {child.returncode}; see {log.name}")


def wave(prompts, greedy, thinking, length):
    barrier = Barrier(len(prompts))

    def one(task):
        index, prompt = task
        body = {
            "model": "qwen",
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "seed": 104729 + index,
            "max_tokens": length,
            "enable_thinking": thinking,
            "ninfer": {"cache_write": False},
        }
        if greedy:
            body["temperature"] = 0
        barrier.wait(timeout=6)
        started = time.monotonic()
        response = json.loads(request("/v1/chat/completions", body))
        choice = response["choices"][0]
        if choice["finish_reason"] not in ("length", "stop"):
            raise ValueError(f"failed generation: {choice}")
        return dict(
            message=choice["message"],
            finish=choice["finish_reason"],
            usage=response["usage"],
            seconds=time.monotonic() - started,
        )

    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        return list(pool.map(one, enumerate(prompts)))


def save(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n")


def partition(path, waves):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    # The log closes with a drops row even when its count is zero.
    if any(r["type"] == "drops" and r["count"] != 0 for r in records):
        raise ValueError(f"dropped telemetry: {path}")
    requests = [r for r in records if r["type"] == "request"]
    expected = sum(n for _, n, _ in waves)
    # Helper startup issues its own short warm-up requests before the measured waves.
    while len(requests) > expected and requests[0]["output_tokens"] <= 8:
        requests.pop(0)
    ids = [r["id"] for r in requests]
    if len(ids) != expected or len(set(ids)) != len(ids):
        raise ValueError(f"unexpected logged requests in {path}: {ids}")
    pos = 0
    for target, n, wave_index in waves:
        mine = set(ids[pos : pos + n])
        pos += n
        batches = {r["batch"] for r in records if r["type"] == "round" and r["id"] in mine}
        if any(
            r["type"] == "round" and r["id"] not in mine and r["batch"] in batches for r in records
        ):
            raise ValueError(f"waves overlapped in {path}")
        subset = [
            dict(r, wave=wave_index) if r["type"] == "request" else r
            for r in records
            if (r["type"] in ("request", "round") and r["id"] in mine)
            or (r["type"] == "timing" and r["batch"] in batches)
        ]
        target.with_suffix(".spec.jsonl").write_text("".join(json.dumps(r) + "\n" for r in subset))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("speed", "tap", "memory"))
    parser.add_argument("binary", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--ngram-table", type=Path, required=True)
    parser.add_argument("--helper-pci")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--fixed-k", type=int, choices=range(8))
    parser.add_argument("--concurrency", nargs="+", type=int, choices=range(1, 13))
    parser.add_argument("--tokens", type=int, default=384)
    parser.add_argument("--genres", nargs="+", choices=GENRES, default=GENRES)
    parser.add_argument(
        "--prompts-per-genre", type=int, help="override request count in fixed-arm panels"
    )
    parser.add_argument("--qwen4", action="store_true")
    parser.add_argument("--confidence", choices=("off", "on"))
    args = parser.parse_args()
    if args.confidence is not None and (
        args.mode != "speed" or args.fixed_k is not None or args.qwen4
    ):
        parser.error("--confidence requires the adaptive Flash-Next speed panel")
    if args.tokens < 1 or (args.qwen4 and args.helper_pci):
        parser.error("need a positive token limit and no helper for Qwen4")
    args.root.mkdir(parents=True, exist_ok=False)
    if args.mode == "memory":
        for c in (1, 8, 12):
            with server(args, args.root / f"c{c}", c):
                pass
    elif args.mode == "tap":
        stem = args.root / "tap"
        waves = []
        with server(args, stem, 1):
            for i, prompt in enumerate(CHAT):
                target = args.root / f"chat{i}"
                save(target.with_suffix(".json"), wave([prompt], True, True, 768))
                waves.append((target, 1, i))
        partition(stem.with_suffix(".spec.jsonl"), waves)
    else:
        cells = list(args.concurrency or CELLS["on" if args.helper_pci else "off"])
        if args.prompts_per_genre is not None and any(
            args.prompts_per_genre < c or args.prompts_per_genre % c for c in cells
        ):
            parser.error(
                "--prompts-per-genre must fund whole waves at every configured concurrency"
            )
        genres = list(args.genres)
        if args.reverse:
            cells.reverse()
            genres.reverse()
        for c in cells:
            stem = args.root / f"c{c}"
            manifest = []
            with server(args, stem, c):
                for genre in genres:
                    groups = panel(genre, c, (args.prompts_per_genre or panel_requests(c)) // c)
                    for i, prompts in enumerate(groups):
                        target = args.root / f"c{c}-{genre}-w{i:02}"
                        save(target.with_suffix(".json"), wave(prompts, False, False, args.tokens))
                        manifest.append((target, c, i))
            partition(stem.with_suffix(".spec.jsonl"), manifest)
            for genre in genres:
                wave_logs = [
                    target.with_suffix(".spec.jsonl")
                    for target, _, _ in manifest
                    if target.name.startswith(f"c{c}-{genre}-")
                ]
                (args.root / f"c{c}-{genre}.spec.jsonl").write_text(
                    "".join(p.read_text() for p in wave_logs)
                )


if __name__ == "__main__":
    main()
