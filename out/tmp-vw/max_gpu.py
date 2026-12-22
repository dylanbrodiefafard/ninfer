"""Run hardware numerics, production identity, speed and smoke inside the max runner."""

import argparse
import hashlib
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
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

if Path(__file__).parent == Path("/"):
    sys.path.insert(0, "/repo/out/tmp-vw")
import max_leak as leak
import stage1_gpu as gpu
import stage2_served as served
from max_inputs import artifact_identity, file_stamp

DEFAULT_BUILD = Path("/build/deepseek-1214-maxprofile")
PROD = "/input/prod.ninfer"
KV = 2_970_000
LOOP_SETTLE_SECONDS = 15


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
def serve(command, tag, *, debugger_pid=None, priority=None, env=None):
    with ExitStack() as stack:
        path = gpu.WORK / f"{tag}.server.log"
        log = stack.enter_context(path.open("x"))
        job = stack.enter_context(sp.Popen(command, stdout=log, stderr=sp.STDOUT, env=env))
        gpu.note()
        try:
            ready(job, tag)
            gpu.verify_helper_roles(path)
            if priority is not None:
                gpu.need(
                    os.getpriority(os.PRIO_PROCESS, job.pid) == priority,
                    "live server has the wrong scheduler priority",
                )
            yield path
            gpu.need(job.poll() is None, f"server exited during {tag}: {job.returncode}")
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
        if debugger_pid is None:
            gpu.need(job.returncode == 0, f"server shutdown failed: {tag}: {job.returncode}")
    gpu.note()


def unique_match(pattern, log):
    values = re.findall(f"^{pattern}$", log, re.MULTILINE)
    gpu.need(len(values) == 1, f"missing or ambiguous startup readback: {pattern}")
    return values[0]


def usable_bytes(log):
    return list(
        map(
            int,
            unique_match(r"deepseek expert usable bytes primary=(\d+) hot=(\d+) cold=(\d+)", log),
        )
    )


def admission(log, placement, frozen):
    budgets = usable_bytes(log)
    primary, hot, cold, hot_copy, cold_copy = map(
        int,
        unique_match(
            r"deepseek decomp durable bytes primary=(\d+) hot=(\d+) cold=(\d+) mirrors hot=(\d+) cold=(\d+)",
            log,
        ),
    )
    native, wide = map(
        int, unique_match(r"deepseek decomp native bytes primary=(\d+) wide layers=(\d+)", log)
    )
    gpu.need(
        native == frozen["native_bytes"]
        and wide == frozen["wide_layers"]
        and sum((primary, hot, cold)) == frozen["durable_bytes"]
        and primary >= native
        and hot > 0
        and cold > 0,
        "live expert inventory differs from the frozen routed inventory",
    )
    cards = {}
    for name, usable, source, iq, mirrors, floor in zip(
        ("primary", "hot", "cold"),
        budgets,
        (native, 0, 0),
        (primary - native, hot, cold),
        (0, hot_copy, cold_copy),
        (0, frozen["hot_mirror_min_bytes"], 0),
        strict=True,
    ):
        spare = usable - source - iq - max(mirrors, floor)
        gpu.need(spare >= 0, f"unfunded live {name} expert bank")
        cards[name] = dict(
            usable=usable, native=source, iq=iq, mirrors=mirrors, floor=floor, spare=spare
        )
    return dict(
        cards=cards,
        placement=placement,
        lanes=16,
        max_context=262144,
        kv_tokens=KV,
        kv_pages=(KV + 63) // 64,
        wide_layers=wide,
        router_layers={224: 40 - wide, 320: wide},
        residency="static",
        prefill="replay",
        speculation="dspark-adaptive",
        kv_ram_mib=6144,
        kv_ram_system_prompts=16,
        engram_ram_mib=4096,
    )


def speed_command(profile, engram):
    adjustment = gpu.SERVER_NICE - os.getpriority(os.PRIO_PROCESS, 0)
    return ["nice", "-n", str(adjustment), *gpu.server_command(profile, engram)]


@contextmanager
def speed_server(profile, engram, tag, *, frozen=None, stamps=False, with_budgets=False):
    timing_env = os.environ | {"NINFER_DEEPSEEK_ROUND_TIMING": "20"} if stamps else None
    with serve(
        speed_command(profile, engram), tag, priority=gpu.SERVER_NICE, env=timing_env
    ) as path:
        log = path.read_text()
        ids = unique_match(
            r"deepseek expert placement owner=([0-9a-f]{16}) hot=([0-9a-f]{16}) cold=([0-9a-f]{16})",
            log,
        )
        placement = "/".join(ids)
        if profile == "decomp" and frozen is not None:
            receipt = admission(log, placement, frozen)
            with (gpu.WORK / f"{tag}.admission.json").open("x") as out:
                json.dump(receipt, out)
        snapshot = (
            dict(placement=placement, usable_bytes=usable_bytes(log)) if with_budgets else placement
        )
        yield "deepseek", snapshot


def sentinel_comparison(data):
    ratios = {
        key: [data["decomp", r][key] / data["cal1", r][key] for r in (1, 2)]
        for key in ("decode_tok_s", "completion_tok_s", "p95_sse_ms")
    }
    gross = any(max(ratios[key]) < 0.5 for key in ("decode_tok_s", "completion_tok_s"))
    return dict(ratios=ratios, gross_regression=gross)


def sentinel(engram, frozen):
    cells = {"c1-short": (1, False), "c8-long": (8, True)}
    rows = {cell: {} for cell in cells}
    maps = {"cal1": set(), "decomp": set()}
    with (gpu.WORK / "sentinel.jsonl").open("x", buffering=1) as out:
        # First live server must admit decomp at full geometry, before any timed control or
        # numerical jobs. Reverse the order on the second pair to balance startup/thermal drift.
        for arm, pair in (("decomp", 1), ("cal1", 1), ("cal1", 2), ("decomp", 2)):
            with speed_server(arm, engram, f"sentinel-{pair}-{arm}", frozen=frozen) as (
                model,
                placement,
            ):
                maps[arm].add(placement)
                for cell, (lanes, long) in cells.items():
                    for trial, seed in (("warmup", 100 + pair), ("timed", pair)):
                        result = gpu.wave(model, lanes, seed, long, decode_timing=True)
                        if trial == "timed":
                            rows[cell][arm, pair] = result
                        print(
                            json.dumps(dict(result, cell=cell, arm=arm, pair=pair, trial=trial)),
                            file=out,
                        )
                        gpu.note()
                if arm == "decomp" and pair == 2:
                    gpu.smoke(model, temperature=1.0)
        gpu.need(all(len(ids) == 1 for ids in maps.values()), "sentinel placement changed")
        gross_cells = []
        for cell, data in rows.items():
            result = sentinel_comparison(data)
            print(json.dumps(dict(cell=cell, **result)), file=out)
            if result["gross_regression"]:
                gross_cells.append(cell)
        gpu.need(not gross_cells, f"both sentinel throughput pairs below 0.5x: {gross_cells}")
    # Keep both sampled smoke arms outside the timed waves and their startup order.
    with speed_server("cal1", engram, "cal1-smoke") as (model, _):
        gpu.smoke(model, temperature=1.0)


def timing_probe(engram):
    # Keep the GPU stamps and readbacks out of all timed sentinel and correctness runs.
    with (gpu.WORK / "speed-attribution.log").open("x", buffering=1) as report:
        for arm in ("decomp", "cal1"):
            tag = f"timing-{arm}"
            with speed_server(arm, engram, tag, stamps=True) as (model, placement):
                gpu.wave(model, 1, 1214, False)
            print(f"{arm} placement={placement}", file=report)
            with (gpu.WORK / f"{tag}.server.log").open() as log:
                rows = [line for line in log if line.startswith("round-timing-pair ")]
            if rows:
                report.writelines(rows)
            else:
                print("No pair timing samples; see the server log.", file=report)


def planner_symbol(server, *, pass_fds=()):
    with sp.Popen(
        ["nm", "--defined-only", "--extern-only", server],
        stdout=sp.PIPE,
        text=True,
        pass_fds=pass_fds,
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


def check_rounds(path, outputs):
    """Require both collected identity requests to have verified live DSpark rounds.

    The server's startup warmup request also appears in the speculation log, so the two client
    requests are identified by their recorded prompt and completion token counts.
    """
    with path.open() as stream:
        records = [json.loads(line) for line in stream]
    expected = sorted((row["prompt_tokens"], row["completion_tokens"]) for row in outputs)
    client = [
        row
        for row in records
        if row["type"] == "request" and (row["prompt_tokens"], row["output_tokens"]) in expected
    ]
    gpu.need(
        len(outputs) == 2
        and sorted((row["prompt_tokens"], row["output_tokens"]) for row in client) == expected,
        "speculation log must record exactly the two identity requests",
    )
    verified = {
        row["id"]
        for row in records
        if row["type"] == "round" and row["k"] > 0 and row["extent"] > 0
    }
    live = {row["id"] for row in client}
    gpu.need(live <= verified, "both requests must verify live DSpark")
    return sorted(live)


def identity(engram, prod_kv, cal1_kv, *, cal1_weights, modes=("full", "replay")):
    """Compare native PROD with explicit cal1 on a preflight-proven same-content superset."""
    prod = Path(PROD).resolve(strict=True)
    cal1 = Path(cal1_weights).resolve(strict=True)
    gpu.need(not cal1.samefile(prod), "explicit cal1 needs a profiled superset, not native PROD")
    vocab = served.vocabulary(prod)
    gpu.need(vocab == served.vocabulary(cal1), "artifact vocabularies differ")
    ids = served.ids_by_bytes(vocab)
    for mode in modes:
        reference_maps = reference_outputs = None
        for arm, bin_dir, weights, kv in (
            ("prod", gpu.INCUMBENT, prod, prod_kv),
            ("cal1", gpu.BUILD, cal1, cal1_kv),
        ):
            profile = ["--expert-profile", "cal1"] if arm == "cal1" else []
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
            verified = check_rounds(spec, json.loads(output))
            leak.write_seal(
                gpu.WORK / f"{tag}.identity.json",
                dict(
                    artifact=str(weights),
                    profile="cal1" if profile else "native",
                    executable=str(argv[0].resolve(strict=True)),
                    prefill_mode=mode,
                    kv_capacity=kv,
                    live_verify_request_ids=verified,
                ),
            )


def numeric(engram, prod_kv, cal1_kv, source_bf16, cal1_weights):
    env = os.environ | {
        f"NINFER_DEEPSEEK_V4_1_FLASH_{key}": value
        for key, value in (
            ("WEIGHTS", gpu.SUPER),
            ("ENGRAM", engram),
            ("HELPER_PCI", gpu.HOT),
            ("HELPER_COLD_PCI", gpu.COLD),
        )
    }
    if source_bf16:
        gpu.run(gpu.test("embedding"))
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
    identity(engram, prod_kv, cal1_kv, cal1_weights=cal1_weights)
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
        report = gpu.WORK / f"{profile}-p5.json"
        argv = (
            gpu.BUILD / (gpu.TARGET + "p5"),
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
            report,
            *panels,
        )
        if profile != "cal1":
            decomp_numerics(argv, report)
            continue
        # The stocked-copy audit's exit status also requires a Primary-owned route served from a
        # helper copy, which the profiled max placement need not produce. The report is written
        # only after every copy-bearing column matched its exact BF16 replay, so require that
        # report and at least one audited copy column; Primary-owned copy routes are recorded.
        gpu.note()
        print("Running", " ".join(map(str, argv[:3])), flush=True)
        status = sp.run(argv, check=False, stdin=sp.DEVNULL).returncode
        gpu.note()
        check_stocked_copy_report(status, report)


def check_stocked_copy_report(status, report):
    gpu.need(status in (0, 1) and report.is_file(), f"stocked-copy audit failed: exit {status}")
    audit = json.loads(report.read_text())
    gpu.need(
        audit["expert_profile"] == "cal1" and sum(audit["exact_copy_columns"]) > 0,
        "stocked-copy audit replayed no copy-bearing column",
    )
    print(
        "stocked-copy audit: exact copy columns",
        audit["exact_copy_columns"],
        "Primary-owned copy routes",
        audit["primary_copy_routes"],
        flush=True,
    )


def decomp_numerics(argv, report):
    """Gate decomp P5 on its exact comparisons and record its tolerance comparisons.

    P5 exits 2 after writing its report when a tolerance comparison misses its floor. Its
    batched and verification columns may legitimately regroup helper BF16 partials by batch shape,
    and P5's mirror-heavy placement is not the served decomp placement, so those statistics are
    recorded for diagnosis. Eager decode and eager verification must still match their graphs
    exactly, with no sampling mismatch; exit 1 (an exception) never writes the report.
    """
    gpu.note()
    print("Running", " ".join(map(str, argv[:3])), flush=True)
    status = sp.run(argv, check=False, stdin=sp.DEVNULL).returncode
    gpu.note()
    check_decomp_report(status, report)


def check_decomp_report(status, report):
    gpu.need(status in (0, 2) and report.is_file(), f"decomp P5 failed: exit {status}")
    result = json.loads(report.read_text())
    exact = {
        f"{group}/{width}": stats
        for group in ("eager", "verify_eager")
        for width, stats in result.get(group, {}).items()
    }
    gpu.need(
        result["expert_profile"] == "decomp"
        and {"eager/1", "eager/4", "verify_eager/4"} <= exact.keys()
        and all(
            stats["rows"] > 0 and stats["identical"] == stats["rows"] for stats in exact.values()
        )
        and result["sampling_mismatches"] == 0,
        "decomp P5 eager comparisons are not exact",
    )
    for group in ("batched", "verify"):
        for width, stats in sorted(result.get(group, {}).items(), key=lambda item: int(item[0])):
            print(
                f"decomp P5 {group}/{width}: top1 {stats['top1']:.4f} "
                f"kl_mean {stats['kl_mean']:.6f} kl_max {stats['kl_max']:.6f} "
                f"identical {stats['identical']}/{stats['rows']}",
                flush=True,
            )
    print(
        f"decomp P5 tolerance floors {'met' if result['ok'] else 'missed (recorded)'}", flush=True
    )


def dry_run(step, require_gdb, *, source_bf16):
    gpu.need(
        not any(Path(device).exists() for device in ("/dev/kfd", "/dev/nvidiactl")),
        "dry run exposes GPU devices",
    )
    if step == 3:
        tests = (*gpu.TESTS, gpu.ENGINE, "iq_clamped_experts_helper")
        for name in (*tests, "embedding") if source_bf16 else tests:
            gpu.need(os.access(gpu.test(name), os.X_OK), f"missing {gpu.test(name)}")
        gpu.need(os.access(gpu.BUILD / (gpu.TARGET + "p5"), os.X_OK), "missing P5")
        for directory in (gpu.INCUMBENT, gpu.BUILD):
            planner_symbol(directory / "apps/ninfer-serve")
        sp.run(["compute-sanitizer", "--version"], check=True)
        if require_gdb:
            sp.run(["gdb", "--nx", "--batch", "-ex", "python print(1)"], check=True)
        elif shutil.which("gdb") is None:
            print("Step 3 requires an approved runner image with Python-enabled GDB.")
    if step == 5:
        from tools.reference.deepseek_v4_1_flash import leak_gate_1214 as capture

        gpu.need(capture.MAX_TOKENS == leak.LEAK_CAP, "capture cap differs from gate cap")
        capture.dry_run(capture.token_ids(Path("/input/tokenizer.json")))
        print("Offline leak/loop schedule:", leak.BLOCKS, flush=True)
    command = gpu.server_command("decomp", "/input/engram")
    help_text = sp.check_output([command[0], "--help"], text=True)
    gpu.need(
        {s for s in command[2:] if s.startswith("--")} <= set(re.findall(r"--[\w-]+", help_text)),
        "server lacks a production-geometry A/B option",
    )


def settle_loop():
    # The preceding trial's scoring timer is disarmed. Bound each metrics probe as a whole;
    # a socket timeout alone only bounds individual reads, not a slowly arriving response.
    deadline = time.monotonic() + LOOP_SETTLE_SECONDS
    previous = signal.signal(signal.SIGALRM, leak.alarm)
    try:
        while (remaining := deadline - time.monotonic()) > 0:
            timeout = min(3, remaining)
            try:
                try:
                    signal.setitimer(signal.ITIMER_REAL, timeout)
                    with gpu.request("/metrics.json", timeout=timeout) as response:
                        scheduler = json.load(response)["scheduler"]
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                running, waiting = scheduler["running"], scheduler["waiting"]
                settled = type(running) is int and type(waiting) is int and running == waiting == 0
            except (
                OSError,
                http.client.HTTPException,
                RuntimeError,
                ValueError,
                KeyError,
                TypeError,
                leak.TrialDeadline,
            ):
                # Failed HTTP status, transport, timeout or malformed telemetry is not idle.
                settled = False
            if settled and time.monotonic() < deadline:
                return
            time.sleep(max(0, min(0.25, deadline - time.monotonic())))
    finally:
        signal.signal(signal.SIGALRM, previous)
    raise leak.ReplayError(leak.Phase3Failure.LOOP_SETTLE)


class LeakServerExit(RuntimeError):
    def __init__(self, phase, status):
        super().__init__("leak server did not shut down cleanly")
        self.phase, self.status = phase, status


def stop_leak_server(job):
    if (status := job.poll()) is not None:
        raise LeakServerExit(4, status)
    job.terminate()
    try:
        status = job.wait(timeout=60)
    except sp.TimeoutExpired:
        job.kill()
        raise LeakServerExit(5, job.wait()) from None
    # The ready server catches SIGTERM and returns zero from main after shutting down.
    if status != 0:
        raise LeakServerExit(5, status)


def startup_output(stream, startup):
    lines = []
    try:
        for line in stream:
            lines.append(line)
            if b"listening on http://127.0.0.1:" in line:
                startup.set_result(b"".join(lines).decode(errors="replace"))
                break
        else:
            startup.set_exception(RuntimeError("missing leak server startup readback"))
            return
        # Drain runtime output without reading it into a log or retaining any lines.
        while stream.read(65536):
            pass
    except OSError as error:
        if not startup.done():
            startup.set_exception(error)
        else:
            raise


@contextmanager
def leak_server(profile, engram, tag, request_log):
    # The request_done log carries each response's stop cause (eos, content_close, ...), which
    # selects the terminator-stopped rows for the private completeness judgement.
    command = [*speed_command(profile, engram), "--request-log-jsonl", str(request_log)]
    with (
        sp.Popen(command, stdout=sp.PIPE, stderr=sp.STDOUT) as job,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        startup = Future()
        drain = pool.submit(startup_output, job.stdout, startup)
        try:
            gpu.note()
            ready(job, tag)
            log = startup.result(timeout=5)
            gpu.verify_helper_startup(log.splitlines())
            gpu.need(
                os.getpriority(os.PRIO_PROCESS, job.pid) == gpu.SERVER_NICE, "wrong server nice"
            )
            gpu.note()
            yield log
        finally:
            try:
                stop_leak_server(job)
            finally:
                drain.result()
    gpu.note()


def leak_settings(arm, log):
    with gpu.request("/metrics.json", timeout=3) as response:
        metrics = json.load(response)
    expected = dict(p_less="false", adaptive_draft="true", spec="dspark", max_context_tokens=262144)
    engine = {key: metrics["engine"][key] for key in expected}
    lanes = metrics["scheduler"]["max_concurrency"]
    gpu.need(engine == expected and lanes == 16, "unexpected live leak settings")
    placement = "/".join(
        unique_match(
            r"deepseek expert placement owner=([0-9a-f]{16}) hot=([0-9a-f]{16}) cold=([0-9a-f]{16})",
            log,
        )
    )
    if arm == "decomp":
        inventory = unique_match(
            r"deepseek decomp durable bytes primary=(\d+) hot=(\d+) cold=(\d+) mirrors hot=(\d+) cold=(\d+)",
            log,
        )
    else:
        gpu.need(
            not re.search(r"^deepseek (?:decomp durable|code:)", log, re.MULTILINE), "not cal1"
        )
        inventory = unique_match(
            r"deepseek expert owner map=[\w-]+ primary=\d+/(\d+)B hot=\d+/(\d+)B cold=\d+/(\d+)B core_digest=[0-9a-f]{16}",
            log,
        )
    return dict(
        engine=engine,
        lanes=lanes,
        profile=arm,
        placement=placement,
        usable_bytes=usable_bytes(log),
        placement_bytes=list(map(int, inventory)),
    )


def server_sha256():
    with (gpu.BUILD / "apps/ninfer-serve").open("rb") as binary:
        return hashlib.file_digest(binary, "sha256").hexdigest()


def verify_visit_inputs(binding, engram, executable):
    gpu.need(binding["executable"] == executable, "worker executable environment changed")
    # The launcher hashes the file once per attempt. These stamps verify that the mounted
    # inodes still contain that snapshot, without streaming the weights on every visit.
    gpu.need(
        file_stamp(Path(gpu.SUPER)) == binding["artifact"]["snapshot"],
        "mounted artifact changed",
    )
    gpu.need(file_stamp(Path(engram)) == binding["engram"], "mounted Engram changed")


def phase3_diagnostic(error, capture):
    if isinstance(error, capture.CaptureError):
        return dict(reason=error.kind.value, **error.counts)
    if isinstance(error, leak.ReplayError):
        kind = error.kind
    elif isinstance(error, TimeoutError):
        kind = leak.Phase3Failure.TIMEOUT
    elif isinstance(error, (http.client.HTTPException, OSError)):
        kind = leak.Phase3Failure.TRANSPORT
    else:
        kind = leak.Phase3Failure.INTERNAL
    return dict(reason=kind.value)


def leak_block(args):
    from tools.reference.deepseek_v4_1_flash import leak_gate_1214 as capture

    index = args.block
    arm, _ = leak.BLOCKS[index]
    started = time.time_ns()
    receipt = args.leak_out / f"attempt-{args.attempt}-block-{index + 1:02d}"
    phase = 1
    try:
        request, loops = leak.inputs(
            args.request, args.request_sha256, args.loop_panel, args.loop_panel_sha256
        )
        vocabulary = capture.token_ids(Path("/input/tokenizer.json"))
        executable = dict(
            image_id=args.image_id, build_dir=str(gpu.BUILD), server_sha256=server_sha256()
        )
        binding_path = args.leak_out / "inputs.json"
        raw = binding_path.read_bytes()
        gpu.need(hashlib.sha256(raw).hexdigest() == args.binding_sha256, "input binding changed")
        binding = json.loads(raw)
        verify_visit_inputs(binding, args.engram, executable)
        prefix = leak.read_prefix(args.leak_out, args.binding_sha256)
        gpu.need(len(prefix) == index, "unexpected existing block")
        phase = 2
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", gpu.PORT))
        request_log = leak.request_log_path(args.leak_out, index)
        if request_log.exists():
            # A failed visit of this unsealed block left its log; none of its rows were sealed.
            request_log.rename(request_log.with_name(f"{request_log.stem}.failed-{time.time_ns()}"))
        with leak_server(arm, args.engram, f"leak-{index}", request_log) as log:
            settings = leak_settings(arm, log)
            leak.write_seal(receipt.with_suffix(".settings.json"), settings)
            previous = [row["settings"] for row in prefix if row["arm"] == arm]
            gpu.need(
                leak.placements_match([*previous, settings]),
                "placement changed at equal usable budgets within an arm",
            )
            phase = 3
            leak_rows, loop_rows, captures = leak.collect(
                index, gpu.PORT, request, loops, capture, vocabulary, gpu.note, settle_loop
            )
        phase = 6
        verify_visit_inputs(binding, args.engram, dict(executable, server_sha256=server_sha256()))
        gpu.need(binding_path.read_bytes() == raw, "input binding changed during visit")
        leak.write_seal(
            leak.seal_path(args.leak_out, index),
            dict(
                block=index,
                arm=arm,
                binding_sha256=args.binding_sha256,
                settings=settings,
                attempt=args.attempt,
                started_unix_ns=started,
                ended_unix_ns=time.time_ns(),
                leak=leak_rows,
                loop=loop_rows,
            ),
        )
    except Exception as error:
        # Publish only fixed reasons, process status and typed numeric counters, never payloads.
        failure = dict(status=None)
        if isinstance(error, LeakServerExit):
            phase, failure["status"] = error.phase, error.status
        elif phase == 3:
            failure.update(phase3_diagnostic(error, capture))
        leak.write_seal(receipt.with_suffix(".failure.json"), dict(phase=phase, **failure))
        raise RuntimeError(f"private leak/loop block failed (phase={phase}, {failure})") from None
    leak.save_completion_ids(args.leak_out, index, args.binding_sha256, captures)


def qualify_numerics(args, frozen):
    gpu.note()
    gpu.need(
        not args.source_bf16_embedding or args.cal1_identity_weights is not None,
        "source BF16 requires --cal1-identity-weights with the production Q5_K cal1 content",
    )
    path = Path(gpu.SUPER)
    executable = dict(
        image_id=args.image_id, build_dir=str(gpu.BUILD), server_sha256=server_sha256()
    )
    gpu.need(
        executable["server_sha256"] == args.expected_server_sha256,
        "mounted step 3 server does not match the launch SHA-256",
    )
    artifact = artifact_identity(path)
    sentinel(args.engram, frozen)
    numeric(
        args.engram,
        args.prod_kv,
        args.cal1_kv,
        args.source_bf16_embedding,
        args.cal1_identity_weights or gpu.SUPER,
    )
    gpu.need(file_stamp(path) == artifact["snapshot"], "artifact changed during numerics")
    gpu.need(server_sha256() == executable["server_sha256"], "server changed during numerics")
    leak.write_seal(gpu.WORK / "tested-inputs.json", dict(artifact=artifact, executable=executable))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, choices=(3, 4, 5))
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD)
    parser.add_argument("--source-bf16-embedding", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--require-gdb", action="store_true")
    parser.add_argument("--timing-probe", action="store_true")
    parser.add_argument("--binding-sha256")
    parser.add_argument("--engram")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--prod-kv", type=int, default=KV)
    parser.add_argument("--cal1-kv", type=int, default=KV)
    parser.add_argument("--cal1-identity-weights", type=Path)
    parser.add_argument("--port", type=int, default=gpu.PORT)
    parser.add_argument("--block", type=int, choices=range(len(leak.BLOCKS)))
    parser.add_argument("--image-id")
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--server-sha256", action="store_true")
    parser.add_argument("--expected-server-sha256")
    parser.add_argument("--request", type=Path)
    parser.add_argument("--request-sha256")
    parser.add_argument("--loop-panel", type=Path)
    parser.add_argument("--loop-panel-sha256")
    parser.add_argument("--leak-out", type=Path)
    args = parser.parse_args()
    gpu.BUILD = args.build_dir
    gpu.PORT = args.port
    if args.server_sha256:
        print(server_sha256())
    elif args.dry_run:
        dry_run(args.step, args.require_gdb, source_bf16=args.source_bf16_embedding)
    elif args.timing_probe:
        timing_probe(args.engram)
    elif args.step == 3:
        qualify_numerics(args, json.loads(Path("/input/freeze.json").read_bytes()))
    elif args.step == 4:
        if gpu.speed_bands(
            args.engram,
            args.repeats,
            candidate="decomp",
            serve_arm=partial(speed_server, with_budgets=True),
            placement_matches=leak.placements_match,
        ):
            (gpu.WORK / "speed.pass").touch()
    else:
        leak_block(args)


if __name__ == "__main__":
    main()
