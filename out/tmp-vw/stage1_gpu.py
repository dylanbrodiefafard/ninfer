"""Numeric and synthetic serving workloads inside a disposable, offline GPU container."""

import argparse
import ast
import concurrent.futures as cf
import filecmp
import http.client
import json
import math
import os
import random
import re
import statistics
import subprocess as sp
import threading
import time
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from uuid import uuid4

BUILD = Path("/build/deepseek-1214-varwidth")
INCUMBENT = Path("/build/deepseek-1214-prod")
TARGET = "src/targets/deepseek_v4_1_flash/ninfer_deepseek_v4_1_flash_"
SUPER = "/input/superset.ninfer"
WORK = Path("/qualification")
HOT, COLD = "0000:03:00.0", "0000:16:00.0"
PAIR = ["--expert-helper-pci", HOT, "--expert-helper-pci", COLD]
HELPERS = ("GPU-61cf1f37e8b26ed6", "GPU-c2146e1b61370523")
TESTS = (
    "sqrt_softplus_route",
    "bf16_projection",
    "iq_pair_round_partition",
    "iq_pair_mailbox",
    "iq_expert_partition",
    "iq_clamped_experts",
)
ENGINE = "deepseek_v4_1_flash_engine_real"
PORT = 18914


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def test(name):
    return BUILD / f"tests/ninfer_{name}_test"


def note():
    (WORK / "heartbeat").touch()


def run(*argv, **kwargs):
    note()
    print("Running", " ".join(map(str, argv[:3])), flush=True)
    sp.run(argv, check=True, stdin=sp.DEVNULL, **kwargs)
    note()


def server_command(profile, model, engram, c, draft, mode):
    return [
        BUILD / "apps/ninfer-serve",
        SUPER,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--model-id",
        model,
        "--max-concurrency",
        str(c),
        "--max-context",
        "1048576",
        "--kv-capacity",
        "2970048",
        "--ngram-table",
        engram,
        *PAIR,
        "--expert-helper-roles",
        "ordered",
        "--expert-residency",
        "static",
        "--spec",
        "dspark",
        "--no-thinking",
        "--no-prefix-reuse",
        "--expert-profile",
        profile,
        "--draft-tokens",
        str(draft),
        *(["--adaptive-draft"] if mode == "adaptive" else []),
    ]


def dry_run(step):
    need(
        not any(Path(name).exists() for name in ("/dev/kfd", "/dev/nvidia0", "/dev/nvidiactl")),
        "dry-run container exposes GPUs",
    )
    if step == 3:
        bins = [
            *(test(name) for name in (*TESTS, "iq_clamped_experts_helper", ENGINE)),
            BUILD / (TARGET + "p5"),
            *(path / (TARGET + "parity") for path in (BUILD, INCUMBENT)),
        ]
        for path in bins:
            need(os.access(path, os.X_OK), f"missing executable: {path}")
        p5_usage = sp.run([bins[-3]], capture_output=True, text=True, timeout=10, check=False)
        need(
            p5_usage.returncode == 1
            and "missing or invalid options" in p5_usage.stderr
            and "--check-stocked-copies" in p5_usage.stderr,
            "unexpected P5 usage",
        )
        for path, flags in (
            (bins[-2], {"--expert-profile", "--state-taps", "--logit-stride"}),
            (bins[-1], {"--state-taps", "--logit-stride", "--routes"}),
        ):
            help_text = sp.check_output([path, "--help"], text=True, timeout=10)
            need(all(flag in help_text for flag in flags), f"unexpected help from {path}")
        sp.run(["compute-sanitizer", "--version"], check=True, timeout=10)
    else:
        command = server_command("code", "preflight", "/input/engram", 16, 5, "adaptive")
        help_text = sp.check_output([command[0], "--help"], text=True, timeout=10)
        flags = set(re.findall(r"--[\w-]+", help_text))
        need(
            ({s for s in command[2:] if s.startswith("--")} | {"--prefill-mode"}) <= flags,
            "server lacks an A/B option",
        )


def numeric(base, engram):
    env = os.environ | {
        f"NINFER_DEEPSEEK_V4_1_FLASH_{key}": val
        for key, val in (
            ("WEIGHTS", SUPER),
            ("ENGRAM", engram),
            ("HELPER_PCI", HOT),
            ("HELPER_COLD_PCI", COLD),
        )
    }
    for name in TESTS:
        run(test(name))
    for sanitizer in ("memcheck", "racecheck"):
        for name in TESTS:
            if name == "bf16_projection":
                continue
            subset = (
                ["--sanitizer"] if name in ("sqrt_softplus_route", "iq_clamped_experts") else []
            )
            run(
                "compute-sanitizer",
                "--tool",
                sanitizer,
                "--error-exitcode",
                "1",
                test(name),
                *subset,
            )
    for uuid in HELPERS:
        run(test("iq_clamped_experts_helper"), env=os.environ | {"ROCR_VISIBLE_DEVICES": uuid})
    for args in (
        ("--expert-profiles",),
        ("--expert-profiles", "--prefill-mode", "replay"),
        ("--dspark-logprobs",),
    ):
        run(test(ENGINE), *args, env=env)

    panels = []
    for lane in range(12):
        path = WORK / f"lane{lane}.json"
        rng = random.Random(1214 + lane)
        path.write_text(json.dumps([0] + [rng.randrange(1000, 100000) for _ in range(4608)]))
        panels.append(path)
    for arm, path, weights, profile in (
        ("incumbent", INCUMBENT, base, []),
        ("cal1", BUILD, SUPER, ["--expert-profile", "cal1"]),
    ):
        common = [
            "--weights",
            weights,
            "--engram-tier",
            engram,
            *PAIR,
            *profile,
            "--out",
            WORK / arm,
            panels[0],
        ]
        run(
            path / (TARGET + "parity"),
            "--route",
            "decode",
            "--routes",
            "--logit-stride",
            "32",
            *common,
        )
        run(
            path / (TARGET + "parity"),
            "--prefill-mode",
            "replay",
            "--state-taps",
            "--tail",
            "9",
            *common,
        )
    old, new = WORK / "incumbent", WORK / "cal1"
    for tag in ("decode", "step-replay"):
        a, b = (json.loads((d / f"summary.{tag}.json").read_text()) for d in (old, new))
        keys = ("helper_pcis", "owner_digest", "hot_bytes", "cold_bytes")
        need(all(a[k] == b[k] for k in keys), "cal1 identity not tested: unmatched placement")
        files = sorted(p.name for p in old.glob(f"lane0.{tag}.*"))
        need(
            bool(files) and files == sorted(p.name for p in new.glob(f"lane0.{tag}.*")),
            f"missing bit-identity taps: {tag}",
        )
        need(
            all(filecmp.cmp(old / file, new / file, shallow=False) for file in files),
            f"cal1 bit-identity failure: {tag}",
        )
        print(
            f"cal1 {tag}: {len(files)} exact outputs at owner digest {a['owner_digest']}",
            flush=True,
        )
    run(
        BUILD / (TARGET + "p5"),
        "--weights",
        SUPER,
        "--engram-tier",
        engram,
        *PAIR,
        "--kv-capacity",
        "2970048",
        "--pair-placement",
        "ranked-mirrors",
        "--check-stocked-copies",
        "--speed-rounds",
        "0",
        "--out",
        WORK / "stocked-copies.json",
        *panels,
    )
    run(
        BUILD / (TARGET + "p5"),
        "--weights",
        SUPER,
        "--engram-tier",
        engram,
        *PAIR,
        "--kv-capacity",
        "2970048",
        "--pair-placement",
        "ranked-mirrors",
        "--prompt",
        "256",
        "--steps",
        "8",
        "--speed-rounds",
        "0",
        "--out",
        WORK / "graph-verify.json",
        *panels,
    )


@contextmanager
def request(path, body=None, timeout=90, expected=(200,)):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    try:
        conn.request(
            "GET" if body is None else "POST",
            path,
            None if body is None else json.dumps(body),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        need(response.status in expected, f"{path}: HTTP {response.status}")
        yield response
    finally:
        conn.close()


@contextmanager
def serve(profile, engram, c, draft, mode, tag, replay=False):
    note()
    model = f"stage1-{uuid4().hex}"
    cmd = server_command(profile, model, engram, c, draft, mode)
    if replay:
        cmd += ["--prefill-mode", "replay"]
    # No request logging or port publication. This localhost exists only inside the container.
    log_path = WORK / f"{tag}.server.log"
    with (
        log_path.open("x") as log,
        sp.Popen(cmd, stdout=log, stderr=sp.STDOUT, stdin=sp.DEVNULL) as server,
    ):
        try:
            end = time.monotonic() + 600
            while True:
                need(server.poll() is None and time.monotonic() < end, f"server not ready: {tag}")
                try:
                    with request("/health", timeout=3, expected=(200, 503)) as response:
                        ready = response.status == 200
                    if ready:
                        with request("/v1/models", timeout=3) as response:
                            need(
                                [r["id"] for r in json.load(response)["data"]] == [model],
                                "foreign server",
                            )
                        break
                except (OSError, http.client.HTTPException):
                    pass
                time.sleep(1)
            with log_path.open() as startup:
                digests = [
                    line.rsplit("core_digest=", 1)[-1].strip()
                    for line in startup
                    if line.startswith("deepseek expert owner map=served-ranked-mirrors ")
                ]
            need(
                len(digests) == 1 and re.fullmatch(r"[0-9a-f]{16}", digests[0]),
                "missing served ranked-mirror core owner identity",
            )
            note()
            yield model, digests[0]
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=30)
                except sp.TimeoutExpired:
                    server.kill()
                    server.wait()
                    raise
    note()


def wave(model, c, repeat, long):
    barrier = threading.Barrier(c)

    def one(lane):
        text = (
            f"Test {repeat}/{lane}. "
            + "def f(x): return x + 3\n" * (2700 if long else 9)
            + "Write a complete Python module of independent number theory implementations, with tests."
        )
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": 512,
            "cache_write": False,
            "temperature": 0.7,
            "seed": 5371 + lane + 31 * repeat,
        }
        barrier.wait(timeout=30)
        start, stamps, usage, done = time.monotonic(), [], None, False
        with request("/v1/chat/completions", payload, timeout=120) as response:
            need(
                response.getheader("Content-Type", "").startswith("text/event-stream"),
                "expected SSE",
            )
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                need(not done, "SSE after DONE")
                if line[6:].strip() == b"[DONE]":
                    done = True
                    continue
                frame = json.loads(line[6:])
                need(frame.get("model") == model, "unexpected stream model or error event")
                if frame.get("usage"):
                    usage = frame["usage"]["completion_tokens"]
                if any(
                    d.get("content") or d.get("reasoning_content")
                    for d in (choice["delta"] for choice in frame["choices"])
                ):
                    stamps.append(time.monotonic())
        need(done and usage and len(stamps) >= 2, "incomplete SSE timing sample")
        return usage, start, stamps

    with cf.ThreadPoolExecutor(c) as pool:
        rows = list(pool.map(one, range(c)))
    gaps = sorted(b - a for _, _, s in rows for a, b in pairwise(s))
    wall = max(s[-1] for _, _, s in rows) - min(start for _, start, _ in rows)
    tokens = sum(n for n, _, _ in rows)
    return {
        "repeat": repeat,
        "published": tokens,
        "tok_s": tokens / wall,
        "p95_sse_ms": 1000 * gaps[math.ceil(0.95 * len(gaps)) - 1],
    }


def smoke(model):
    tool = {
        "type": "function",
        "function": {
            "name": "poll_status",
            "description": "Get worker status",
            "parameters": {
                "type": "object",
                "properties": {"job": {"type": "string", "enum": ["demo"]}},
                "required": ["job"],
                "additionalProperties": False,
            },
        },
    }

    def chat(messages, **fields):
        note()
        with request(
            "/v1/chat/completions",
            {
                "model": model,
                "messages": messages,
                "temperature": 0,
                "seed": 1214,
                "max_tokens": 512,
                **fields,
            },
        ) as response:
            data = json.load(response)
        need(
            data["model"] == model and data["usage"]["completion_tokens"] > 0,
            "incomplete smoke reply",
        )
        return data["choices"][0]

    code = chat(
        [{"role": "user", "content": "Return only valid Python: define square(x) returning x*x."}]
    )
    text = code["message"]["content"].strip()
    if text.startswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    try:
        body = ast.parse(text).body
    except SyntaxError:
        raise RuntimeError("code smoke returned invalid Python") from None
    need(
        code["finish_reason"] == "stop"
        and len(body) == 1
        and ast.dump(body[0]) == ast.dump(ast.parse("def square(x): return x*x").body[0]),
        "code smoke returned the wrong function",
    )

    messages = [
        {
            "role": "user",
            "content": "Poll job 'demo' twice. If it is still pending, "
            "summarize the status once you have enough information and stop.",
        }
    ]
    seen = 0
    for _ in range(8):
        reply = chat(messages, tools=[tool], tool_choice="required" if seen < 2 else "auto")
        message = reply["message"]
        if reply["finish_reason"] == "stop" and message.get("content"):
            break
        calls = message.get("tool_calls", [])
        need(
            reply["finish_reason"] == "tool_calls" and len(calls) == 1, "invalid tool/loop framing"
        )
        call = calls[0]
        try:
            args = json.loads(call["function"]["arguments"])
        except json.JSONDecodeError:
            raise RuntimeError("invalid tool arguments") from None
        need(
            call["function"]["name"] == "poll_status" and args == {"job": "demo"}, "wrong tool call"
        )
        seen += 1
        messages += [
            {"role": "assistant", "content": message.get("content"), "tool_calls": calls},
            {"role": "tool", "tool_call_id": call["id"], "content": "pending (unchanged)"},
        ]
    else:
        raise RuntimeError("identical-result polling did not terminate")
    need(seen >= 2, "no repeated-result tool roundtrip")
    print(f"served code/tool/identical-result polling smoke passed ({seen} polls)", flush=True)


def qualify(engram, repeats):
    bands_ok = True
    cells = [(c, mode, False, False) for c in (1, 8, 12, 16) for mode in ("fixed", "adaptive")]
    cells += [(8, "adaptive", True, replay) for replay in (False, True)]
    with (WORK / "speed.jsonl").open("x", buffering=1) as out:
        for index, (c, mode, long, replay) in enumerate(cells):
            k = 5 if mode == "adaptive" or c == 1 else 4 if c == 8 else 2
            cell = f"c{c}-{mode}-{'long' if long else 'short'}-{'replay' if replay else 'full'}"
            rows, digests = {}, {}
            for arm in ("cal1", "code") if index % 2 == 0 else ("code", "cal1"):
                rows[arm] = []
                with serve(arm, engram, c, k, mode, f"{cell}-{arm}", replay) as (model, digest):
                    digests[arm] = digest
                    for repeat in range(repeats + 1):
                        sample = wave(model, c, repeat, long)
                        print(
                            json.dumps(dict(sample, cell=cell, arm=arm, warmup=repeat == 0)),
                            file=out,
                        )
                        if repeat:
                            rows[arm].append(sample)
                        note()
            paired = {
                key: [b[key] / a[key] for a, b in zip(rows["cal1"], rows["code"], strict=True)]
                for key in ("tok_s", "p95_sse_ms")
            }
            # A straddling observed range is inconclusive, not evidence for promotion.
            matched = digests["cal1"] == digests["code"]
            passes = matched and min(paired["tok_s"]) >= 0.97 and max(paired["p95_sse_ms"]) <= 1.03
            print(
                json.dumps(
                    {
                        "cell": cell,
                        "passed": passes,
                        "ratios": paired,
                        "core_digests": digests,
                        "median": {key: statistics.median(vals) for key, vals in paired.items()},
                    }
                ),
                file=out,
            )
            bands_ok &= passes
    with serve("code", engram, 1, 5, "adaptive", "smoke", replay=True) as (model, _):
        smoke(model)
    if bands_ok:
        (WORK / "speed.pass").touch()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, choices=(3, 4))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("repeats", type=int, nargs="?")
    parser.add_argument("base", nargs="?")
    parser.add_argument("engram", nargs="?")
    args = parser.parse_args()
    if args.dry_run:
        dry_run(args.step)
    elif not (args.repeats and args.base and args.engram):
        parser.error("workload needs repeats, base and Engram")
    elif args.step == 3:
        numeric(args.base, args.engram)
    else:
        qualify(args.engram, args.repeats)


if __name__ == "__main__":
    main()
