"""Run hardware numerics, production identity, speed and smoke inside the max runner."""

import argparse
import http.client
import json
import os
import random
import re
import shutil
import signal
import socket
import subprocess as sp
import sys
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, "/repo/out/tmp-vw")
import stage1_gpu as gpu
import stage2_served as served

BUILD = Path("/build/deepseek-1214-maxprofile")
PROD = "/input/prod.ninfer"
KV = 2_970_000


def ready(process, tag):
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline and process.poll() is None:
        try:
            with gpu.request("/health", timeout=3, expected=(200, 503)) as response:
                healthy = response.status == 200
            if healthy:
                with gpu.request("/v1/models", timeout=3) as response:
                    gpu.need(
                        [item["id"] for item in json.load(response)["data"]] == ["deepseek"],
                        "foreign server",
                    )
                return
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(1)
    raise RuntimeError(f"server not ready: {tag}")


@contextmanager
def serve(command, tag, *, debugger_pid=None):
    path = gpu.WORK / f"{tag}.server.log"
    gpu.note()
    with path.open("x") as log, sp.Popen(command, stdout=log, stderr=sp.STDOUT) as job:
        try:
            ready(job, tag)
            gpu.verify_helper_roles(path)
            yield path
        finally:
            if job.poll() is None:
                if debugger_pid is None:
                    job.terminate()
                elif debugger_pid.is_file():
                    os.kill(int(debugger_pid.read_text()), signal.SIGTERM)
                else:
                    job.terminate()
                try:
                    job.wait(timeout=60)
                except sp.TimeoutExpired:
                    job.kill()
                    job.wait()
                    raise
    gpu.note()


@contextmanager
def speed_server(profile, engram, tag):
    command = [*gpu.NICE_SERVER, *gpu.server_command(profile, engram)]
    with serve(command, tag) as log:
        ids = re.findall(
            r"^deepseek expert placement owner=([0-9a-f]{16}) "
            r"hot=([0-9a-f]{16}) cold=([0-9a-f]{16})$",
            log.read_text(),
            re.MULTILINE,
        )
        gpu.need(len(ids) == 1, "missing full placement fingerprint for speed arm")
        yield "deepseek", "/".join(ids[0])


def planner_symbol(server):
    with sp.Popen(
        ["nm", "--defined-only", "--extern-only", server], stdout=sp.PIPE, text=True
    ) as symbols:
        matches = [
            name
            for line in symbols.stdout
            if len(parts := line.split()) == 3
            and parts[1] == "T"
            and "19plan_iq_helper_pair" in (name := parts[2])
            and "." not in name
        ]
        gpu.need(symbols.wait() == 0 and len(matches) == 1, "need the exact pair planner symbol")
    return matches[0]


def debugger(command, tag):
    # SysV x86-64: the hidden result pointer names the incumbent vector owner and two
    # libstdc++ vector<bool> objects. Span checks precede every readback.
    pid = gpu.WORK / f"{tag}.pid"
    script = gpu.WORK / f"{tag}.gdb"
    spans = (("owner", 0, 8, 7680), ("hot", 48, 64, 960), ("cold", 88, 104, 960))
    lines = [
        "set disable-randomization off",
        "set startup-with-shell off",
        "set print frame-arguments none",
        "handle SIGTERM nostop noprint pass",
        f"tbreak *{planner_symbol(command[0])}",
        "run",
        "set $result = (char *)$rdi",
        "finish",
    ]
    maps = []
    for name, begin, end, size in spans:
        path = gpu.WORK / f"{tag}.{name}.bin"
        maps.append(path)
        lines += [
            f"set $begin = *(char **)($result + {begin})",
            f"if *(char **)($result + {end}) - $begin != {size}",
            "  quit 1",
            "end",
            f"dump binary memory {path} $begin $begin+{size}",
        ]
    lines += [f"python open('{pid}', 'x').write(str(gdb.selected_inferior().pid))", "continue"]
    script.write_text("\n".join(lines) + "\n")
    return ["gdb", "--nx", "--batch", "-x", script, "--args", *command], pid, maps


def check_rounds(path):
    with path.open() as stream:
        records = [json.loads(line) for line in stream]
    requests = {row["id"] for row in records if row["type"] == "round"}
    verified = {
        row["id"]
        for row in records
        if row["type"] == "round" and row["k"] > 0 and row["extent"] > 0
    }
    gpu.need(len(requests) == 2 and requests == verified, "both requests must verify live DSpark")


def identity(engram, prod_kv, cal1_kv):
    vocab = served.vocabulary(PROD)
    gpu.need(vocab == served.vocabulary(gpu.SUPER), "artifact vocabularies differ")
    ids = served.ids_by_bytes(vocab)
    for mode in ("full", "replay"):
        reference_maps = reference_outputs = None
        for arm, bin_dir, weights, kv, profile in (
            ("prod", gpu.INCUMBENT, PROD, prod_kv, []),
            ("cal1", BUILD, gpu.SUPER, cal1_kv, ["--expert-profile", "cal1"]),
        ):
            tag = f"{mode}-{arm}"
            spec = gpu.WORK / f"{tag}.spec.jsonl"
            argv = [
                bin_dir / "apps/ninfer-serve",
                weights,
                "--host",
                "127.0.0.1",
                "--port",
                str(gpu.PORT),
                "--model-id",
                "deepseek",
                "--max-concurrency",
                "16",
                "--max-context",
                "262144",
                "--kv-capacity",
                str(kv),
                "--prefill-mode",
                mode,
                "--ngram-table",
                engram,
                "--ngram-ram-capacity",
                "4096",
                *gpu.PAIR,
                "--expert-residency",
                "static",
                "--spec",
                "dspark",
                "--draft-tokens",
                "4",
                "--greedy",
                "--no-p-less-sampling",
                "--speculation-log",
                spec,
                *profile,
            ]
            command, pid, maps = debugger(argv, tag)
            with serve(command, tag, debugger_pid=pid) as log:
                gpu.need(
                    "deepseek expert owner map=served-ranked-mirrors " in log.read_text(),
                    "not production RankedMirrors",
                )
                packed = tuple(path.read_bytes() for path in maps)
                gpu.need(
                    tuple(map(len, packed)) == (7680, 960, 960) and any(map(any, packed[1:])),
                    "missing exact placement or no stocked mirrors",
                )
                if reference_maps is not None:
                    gpu.need(packed == reference_maps, f"{mode}: placement differs; inconclusive")
                output = json.dumps(list(served.collect(gpu.PORT, ids)))
                (gpu.WORK / f"{tag}.json").write_text(output + "\n")
                if reference_outputs is not None:
                    gpu.need(output == reference_outputs, f"{mode}: token IDs or logprobs differ")
                reference_maps, reference_outputs = packed, output
            check_rounds(spec)


def numeric(engram, prod_kv, cal1_kv):
    env = os.environ | {
        f"NINFER_DEEPSEEK_V4_1_FLASH_{key}": value
        for key, value in (
            ("WEIGHTS", gpu.SUPER),
            ("ENGRAM", engram),
            ("HELPER_PCI", gpu.HOT),
            ("HELPER_COLD_PCI", gpu.COLD),
        )
    }
    for name in gpu.TESTS:
        gpu.run(gpu.test(name))
    for sanitizer in ("memcheck", "racecheck"):
        for name in gpu.TESTS:
            subset = (
                ["--sanitizer"] if name in ("sqrt_softplus_route", "iq_clamped_experts") else []
            )
            gpu.run(
                "compute-sanitizer",
                "--tool",
                sanitizer,
                "--error-exitcode",
                "1",
                gpu.test(name),
                *subset,
            )
    for uuid in gpu.HELPERS:
        gpu.run(
            gpu.test("iq_clamped_experts_helper"),
            env=os.environ
            | {
                "ROCR_VISIBLE_DEVICES": uuid,
                "HIP_VISIBLE_DEVICES": "0",
            },
        )
    for args in (
        ("--expert-profiles",),
        ("--expert-profiles", "--prefill-mode", "replay"),
        ("--dspark-logprobs",),
    ):
        gpu.run(gpu.test(gpu.ENGINE), *args, env=env)
    identity(engram, prod_kv, cal1_kv)
    panels = []
    for lane in range(12):
        path = gpu.WORK / f"lane{lane}.json"
        rng = random.Random(1214 + lane)
        path.write_text(json.dumps([0] + [rng.randrange(1000, 100000) for _ in range(4608)]))
        panels.append(path)
    for profile, checks in (
        ("cal1", ["--check-stocked-copies"]),
        ("decomp", ["--prompt", "256", "--steps", "8"]),
    ):
        gpu.run(
            BUILD / (gpu.TARGET + "p5"),
            "--weights",
            gpu.SUPER,
            "--engram-tier",
            engram,
            *gpu.PAIR,
            "--expert-profile",
            profile,
            "--kv-capacity",
            str(KV),
            "--pair-placement",
            "ranked-mirrors",
            "--speed-rounds",
            "0",
            *checks,
            "--out",
            gpu.WORK / f"{profile}-p5.json",
            *panels,
        )


def dry_run(step, require_gdb):
    gpu.need(
        not any(Path(device).exists() for device in ("/dev/kfd", "/dev/nvidiactl")),
        "dry run exposes GPU devices",
    )
    if step == 3:
        for name in (*gpu.TESTS, gpu.ENGINE, "iq_clamped_experts_helper"):
            gpu.need(os.access(gpu.test(name), os.X_OK), f"missing {gpu.test(name)}")
        gpu.need(os.access(BUILD / (gpu.TARGET + "p5"), os.X_OK), "missing P5")
        for directory in (gpu.INCUMBENT, BUILD):
            planner_symbol(directory / "apps/ninfer-serve")
        sp.run(["compute-sanitizer", "--version"], check=True)
        if require_gdb:
            sp.run(["gdb", "--nx", "--batch", "-ex", "python print(1)"], check=True)
        elif shutil.which("gdb") is None:
            print("Step 3 requires an approved runner image with Python-enabled GDB.")
    else:
        command = gpu.server_command("decomp", "/in/engram")
        help_text = sp.check_output([command[0], "--help"], text=True)
        gpu.need(
            {s for s in command[2:] if s.startswith("--")}
            <= set(re.findall(r"--[\w-]+", help_text)),
            "server lacks an A/B option",
        )


def main():
    os.umask(0o077)
    gpu.BUILD = BUILD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, choices=(3, 4, 5))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--require-gdb", action="store_true")
    parser.add_argument("--engram")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--prod-kv", type=int, default=KV)
    parser.add_argument("--cal1-kv", type=int, default=KV)
    parser.add_argument("--port", type=int, default=gpu.PORT)
    parser.add_argument("--control-port", type=int)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--request-sha256")
    parser.add_argument("--leak-out", type=Path)
    parser.add_argument("--client-python", type=Path)
    args = parser.parse_args()
    gpu.PORT = args.port
    if args.dry_run:
        dry_run(args.step, args.require_gdb)
    elif args.step == 3:
        sp.run(["gdb", "--nx", "--batch", "-ex", "python print(1)"], check=True)
        numeric(args.engram, args.prod_kv, args.cal1_kv)
    elif args.step == 4:
        gpu.qualify(
            args.engram,
            args.repeats,
            candidate="decomp",
            serve_arm=speed_server,
            sampled_smoke=True,
        )
    else:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", gpu.PORT))
        with speed_server("decomp", args.engram, "leak"):
            command = [
                args.client_python,
                "-m",
                "tools.reference.deepseek_v4_1_flash.leak_gate_1214",
                "--tokenizer",
                "/input/tokenizer.json",
                "--request",
                args.request,
                "--request-sha256",
                args.request_sha256,
                "--candidate-port",
                str(gpu.PORT),
                "--cal1-port",
                str(args.control_port),
                "--width",
                "8",
                "--timeout",
                "180",
                "--deadline",
                "3600",
            ]
            env = os.environ | {"PYTHONPATH": "/turnctl"}
            gpu.run(*command, "--preflight", "--out", args.leak_out / "preflight", env=env)
            gpu.run(*command, "--out", args.leak_out / "gate", env=env)


if __name__ == "__main__":
    main()
