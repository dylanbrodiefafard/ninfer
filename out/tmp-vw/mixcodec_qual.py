#!/usr/bin/env python3.11
"""Run the 1214 mixed-codec qualification, one atomic evidence cell at a time."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess as sp
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = "src/targets/deepseek_v4_1_flash/ninfer_deepseek_v4_1_flash_"
TEST = "tests/ninfer_"
KV = 2_970_000
MODES = ("replay", "full")
PROFILES = ("decomp", "cal1", "code", "native")


@dataclass(frozen=True)
class Cell:
    name: str
    minutes: int
    prerequisites: tuple[str, ...] = ()


# Target times are in the plan; these are whole-cell admission caps, not its duration estimate.
DEFERRED = {
    "C-full-decode-verify-and-copies": "owner 2026-12-21: retain only the full Program prefill cell",
    "D-full-tiers": "owner 2026-12-21: production uses replay",
    "D-full-trace": "owner 2026-12-21: production uses replay",
    "D-replay-code-namespace": "owner 2026-12-21: keep only the cal1 foreign seed",
    "D-replay-partial-submit-fault": "owner 2026-12-21: later booking",
    "E-full-identity": "owner 2026-12-21: production uses replay",
    "F-full-w0-abba-and-deployed": "owner 2026-12-21: production uses replay",
}


def campaign():
    return (
        Cell("A-incumbent", 8),
        Cell("A-cuda", 2),
        Cell("A-hip", 2),
        *(Cell(f"A-{tool}", 3) for tool in ("memcheck", "racecheck", "initcheck")),
        Cell("A-wire-hot", 3),
        Cell("A-wire-cold", 3),
        Cell("A-incumbent-engine", 6),
        Cell("E-admission", 3),
        Cell("C-replay", 12),
        Cell("D-tiers-replay", 12, ("C-replay",)),
        Cell("D-trace-replay", 6, ("D-tiers-replay",)),
        Cell("C-full-prefill", 3),
        *(Cell(f"B-w0-{mode}", 5) for mode in MODES),
        *(Cell(f"B-durable-{p}", 4, ("B-w0-full",) if p == "decomp" else ()) for p in PROFILES),
        *(Cell(f"B-inactive-{p}", 2, (f"B-durable-{p}",)) for p in ("cal1", "code")),
        *(Cell(f"B-live-{p}-{mode}", 3) for p in PROFILES for mode in MODES),
        Cell("E-identity-replay", 5),
        Cell("E-sentinel", 10),
        Cell("E-waves", 8),
        Cell("F-w0-replay", 7, ("B-w0-replay",)),
        Cell("F-op-cuda", 3),
        Cell("F-op-hip", 3),
        Cell("F-deployed", 6),
    )


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def load(path):
    return json.loads(path.read_text())


def write(path, data):
    temporary = path.with_suffix(".tmp")
    with temporary.open("x") as out:
        json.dump(data, out, indent=2)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    temporary.replace(path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_identity(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def stamp(path):
    return file_identity(path.stat())[1:]


def identical(left, right):
    require(left.stat().st_size > 0, f"empty evidence: {left}")
    sp.run(["cmp", "--", left, right], check=True)


class Interrupted(Exception):
    pass


def terminate(signum, _frame):
    raise Interrupted(signal.Signals(signum).name)


class Attempt:
    def __init__(self, out, deadline):
        self.out = out
        self.deadline = deadline
        self.commands = []

    def run(self, label, *args, env=None):
        left = self.deadline - time.time()
        if left <= 0:
            raise Interrupted("cell deadline reached")
        argv = list(map(str, args))
        self.commands.append(dict(label=label, argv=argv, env=env or {}))
        write(self.out / "commands.json", self.commands)
        with (self.out / f"{label}.log").open("xb") as log:
            process = sp.Popen(
                argv,
                stdout=log,
                stderr=sp.STDOUT,
                env=os.environ | (env or {}),
                start_new_session=True,
            )
            try:
                status = process.wait(timeout=left)
            except (Interrupted, sp.TimeoutExpired) as error:
                self.drain(process)
                raise Interrupted(f"{label}: {error}") from error
            except BaseException:
                self.drain(process)
                raise
            # By contract these are foreground fixtures. A leaked worker is a failing teardown.
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                pass
            else:
                self.drain(process)
                raise ValueError(f"{label} left a live process group")
            require(status == 0, f"{label} exited {status}: {log.name}")
        return (self.out / f"{label}.log").read_text(errors="replace")

    @staticmethod
    def drain(process):
        previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            until = time.monotonic() + 10
            while time.monotonic() < until:
                process.poll()
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
        finally:
            signal.signal(signal.SIGTERM, previous)


class Qualification:
    def __init__(self, seal, root):
        self.seal = seal
        self.root = root
        self.files = {key: Path(entry["path"]) for key, entry in seal["files"].items()}
        self.fixture = load(self.files["fixture"])
        self.build = Path(seal["build"])
        self.base = Path(seal["base_build"])
        self.roles = seal["roles"]
        self.pair = [
            arg for r in ("hot", "cold") for arg in ("--expert-helper-pci", self.roles[r]["pci"])
        ]
        self.roles_env = {
            "HOT_PCI": self.roles["hot"]["pci"],
            "COLD_PCI": self.roles["cold"]["pci"],
        }
        self.weights = {
            "decomp": self.files["w0"],
            "cal1": self.files["w0"],
            "native": self.files["prod"],
            "code": self.files["code"],
        }

    def result(self, cell):
        return self.root / "passed" / f"{cell}.json"

    def prior(self, cell):
        passed = load(self.result(cell))
        attempt = self.root / passed["attempt"]
        for name, identity in passed["artifacts"].items():
            require(stamp(attempt / name) == identity, f"passing evidence changed: {cell}/{name}")
        return attempt

    def p5(self, a, tag, build, weights, profile, mode, *, pinned=None, kind="numeric", kv=KV):
        out = a.out / tag
        out.mkdir()
        args = [
            build / (TARGET + "p5"),
            "--weights",
            weights,
            "--engram-tier",
            self.files["engram"],
            "--prefill-mode",
            mode,
            "--kv-capacity",
            kv,
            "--lanes",
            16,
            "--prompt",
            self.fixture["p5_prompt"],
            "--steps",
            self.fixture["p5_steps"],
            "--pair-placement",
            "ranked-mirrors",
            *self.pair,
            "--out",
            out / "p5.json",
            "--expert-map-out",
            out / "map.json",
        ]
        if profile != "native":
            args += ["--expert-profile", profile]
        if pinned is not None:
            args += ["--expert-map-in", pinned]
        args += [
            "--mirror-dispatch",
            "use" if kind in ("program", "prefill", "deployed") else "durable",
        ]
        if kind in ("speed", "deployed"):
            args += ["--speed-only", "--teacher-forced-speed", "--speed-rounds", 64]
        else:
            args += ["--speed-rounds", 0]
            if kind == "prefill":
                args += ["--prefill-only", "--check-prefill-append"]
            else:
                args += ["--logit-output", out / "logits.f32"]
            if build != self.base:
                args += ["--frontier-output", out / "frontier.f32"]
            if kind == "program":
                args += ["--check-stocked-copies", "--check-prefill-append"]
        a.run(tag, *args, *self.fixture["panels"])
        report = load(out / "p5.json")
        require(report["ok"] is True, f"{tag}: P5 did not pass")
        if pinned:
            identical(out / "map.json", pinned)
        return out

    @staticmethod
    def parity(left, right, *, frontier=False, same_reserves=True):
        for filename in ("map.json", "logits.f32", *(["frontier.f32"] if frontier else [])):
            identical(left / filename, right / filename)
        baseline, candidate = (load(x / "p5.json") for x in (left, right))
        require(
            (not same_reserves or baseline["experts"] == candidate["experts"])
            and baseline["kv_capacity_pages"] == candidate["kv_capacity_pages"],
            "P5 reserve/placement accounting differs",
        )

    def dspark(self, a, mode):
        a.run(
            "dspark",
            self.build / (TARGET + "dspark"),
            "--weights",
            self.files["candidate"],
            "--engram-tier",
            self.files["engram"],
            "--expert-profile",
            "decomp",
            *self.pair,
            "--prefill-mode",
            mode,
            "--kv-capacity",
            self.fixture["program_kv"][mode],
            "--ranked-mirror-parity",
            a.out / "dspark.f32",
            "--out",
            a.out / "dspark.json",
            *self.fixture["dspark_prompts"],
        )
        report = load(a.out / "dspark.json")
        verify = report["ranked_mirror_parity"]["verify"]
        require(
            report["ok"] is True
            and verify["copy_routes"] > 0
            and len(verify["mixed_packets_by_bank"]) == 2
            and sum(verify["mixed_packets_by_bank"]) > 0
            and verify["checked_logprobs"] > 0
            and 0 <= verify["logprob_max_abs_error"] <= 1e-4,
            "DSpark did not witness qualified live verify on both banks",
        )

    def backend(self, a, step):
        cuda = self.build / (TEST + "iq_clamped_experts_test")
        helper = self.build / (TEST + "iq_clamped_experts_helper_test")
        hot_env = {"ROCR_VISIBLE_DEVICES": self.roles["hot"]["uuid"]}
        if step == "incumbent":
            # The seal records which historical receipts were accepted and which controls remain.
            for name, argv, env in self.seal["incumbent_controls"]:
                a.run(name, *argv, env=env)
        elif step == "incumbent-engine":
            log = a.run(
                "legacy-w0-engine",
                *self.seal["incumbent_engine"],
                env=self.seal["incumbent_engine_env"] | {"TMPDIR": str(a.out)},
            )
            require(
                "PASS" in log.splitlines() and "active=decomp foreign=cal1" in log,
                "missing incumbent W0 replay Engine receipt",
            )
        elif step == "cuda":
            a.run(step, cuda, "--mixed")
        elif step == "hip":
            a.run(step, helper, "--mixed", env=hot_env)
        elif step.startswith("wire-"):
            role = self.roles[step.removeprefix("wire-")]
            tests = ["iq-geometry", "iq-mapped", "prefill", "prefill-sparse"]
            if step == "wire-hot":
                tests.append("prefill-cancel")
            for test in tests:
                a.run(
                    test,
                    self.build / (TEST + "expert_mailbox_test"),
                    test,
                    env={
                        "ROCR_VISIBLE_DEVICES": role["uuid"],
                        "NINFER_EXPERT_MAILBOX_HELPER_PCI": role["pci"],
                    },
                )
        else:
            for binary, flag in (
                (cuda, "--mixed-sanitizer"),
                *(
                    (self.build / (TEST + name + "_test"), "--sanitizer")
                    for name in ("iq_pair_round_partition", "iq_pair_mailbox")
                ),
            ):
                log = a.run(
                    binary.name,
                    "compute-sanitizer",
                    "--tool",
                    step,
                    "--error-exitcode",
                    1,
                    binary,
                    flag,
                )
                require("ERROR SUMMARY: 0 errors" in log, f"no clean {step} receipt")

    def legacy(self, a, step):
        cell, name, *rest = step.split("-")
        if cell == "live":
            (mode,) = rest
            cfg = self.fixture["live"][name][mode]
            a.run(
                "live-parity",
                "bash",
                HERE / "live_legacy_parity.sh",
                self.base,
                self.build,
                self.weights[name],
                name,
                mode,
                self.files["engram"],
                a.out / "parity",
                *self.fixture["dspark_prompts"],
                env=self.roles_env
                | {
                    "AUDIT_KV": str(cfg["audit_kv"]),
                    "LIVE_KV": str(cfg.get("start_kv", KV)),
                },
            )
            require((a.out / "parity/passed-kv").is_file(), "missing passing live KV")
        elif cell == "w0":
            left = self.p5(a, "legacy", self.build, self.files["w0"], "decomp", name)
            right = self.p5(
                a,
                "marked",
                self.build,
                self.files["marked_w0"],
                "decomp",
                name,
                pinned=left / "map.json",
            )
            self.parity(left, right, frontier=True, same_reserves=False)
            require(load(right / "p5.json")["mixed_inventory"] is True, "marked W0 did not bind")
        elif cell == "durable":
            left = self.p5(a, "base", self.base, self.weights[name], name, "full")
            right = (
                self.prior("B-w0-full") / "legacy"
                if name == "decomp"
                else self.p5(a, "reviewed", self.build, self.weights[name], name, "full")
            )
            self.parity(left, right)
        else:
            left = self.prior(f"B-durable-{name}") / "reviewed"
            weight = self.files["marked_code" if name == "code" else "marked_w0"]
            right = self.p5(a, "marked", self.build, weight, name, "full")
            self.parity(left, right, frontier=True)
            require(load(right / "p5.json")["mixed_inventory"] is False, "inactive marker executed")

    def engine(self, a, step):
        test, mode = step.split("-")
        env = {
            f"NINFER_DEEPSEEK_V4_1_FLASH_{key}": str(value)
            for key, value in {
                "WEIGHTS": self.files["candidate"],
                "ENGRAM": self.files["engram"],
                "HELPER_PCI": self.roles["hot"]["pci"],
                "HELPER_COLD_PCI": self.roles["cold"]["pci"],
            }.items()
        } | {"TMPDIR": str(a.out)}
        if test == "tiers":
            log = a.run(
                "tiers",
                self.build / (TEST + "deepseek_v4_1_flash_engine_real_test"),
                "--decomp-cal1-tier",
                "--prefill-mode",
                "replay",
                env=env,
            )
            require(
                "SSD namespace rejection: active=decomp foreign=cal1 "
                "frontier=pass checkpoint=pass" in log,
                "missing cal1 SSD witness",
            )
        else:
            from mixcodec_dma import correlate_capture

            flags = ["--marked-replay-prefill-trace"]
            trace = a.out / "sdk"
            log = a.run(
                "trace",
                self.seal["rocprof"],
                "--selected-regions",
                "--hip-runtime-trace",
                "--marker-trace",
                "--memory-copy-trace",
                "--kernel-trace",
                "--output-format",
                "csv",
                "--output-directory",
                trace,
                "--",
                self.build / (TEST + "deepseek_v4_1_flash_helper_real_test"),
                *flags,
                env=env | {"NINFER_QUAL_ROCTX": "1"},
            )
            require(
                "marked prefill: teardown completed" in log, "missing independent teardown witness"
            )
            write(a.out / "overlap.json", correlate_capture(trace, log, self.roles, mode))
        require("PASS" in log.splitlines(), f"missing settled Engine {step} PASS")

    def served(self, a, step):
        import sys

        a.run(
            "served",
            sys.executable,
            HERE / "mixcodec_served.py",
            step,
            self.seal["seal_path"],
            a.out,
        )

    def speed(self, a, step):
        if step.startswith("w0-"):
            mode = step.removeprefix("w0-")
            pinned = self.prior(f"B-w0-{mode}") / "legacy/map.json"
            for i, key in enumerate(("w0", "marked_w0", "marked_w0", "w0")):
                self.p5(
                    a,
                    f"{i}-{key}",
                    self.build,
                    self.files[key],
                    "decomp",
                    mode,
                    pinned=pinned,
                    kind="speed",
                )
        elif step == "deployed":
            for key in ("candidate", "w0"):
                self.p5(
                    a,
                    f"replay-{key}",
                    self.build,
                    self.files[key],
                    "decomp",
                    "replay",
                    kind="deployed",
                )
        else:
            backend = step.removeprefix("op-")
            stem = "iq_clamped_experts"
            env = {}
            if backend == "hip":
                stem += "_helper"
                env["ROCR_VISIBLE_DEVICES"] = self.roles["hot"]["uuid"]
            log = a.run(
                "fixed-route", self.build / (TEST + stem + "_test"), "--mixed-speed", env=env
            )
            rows = [line for line in log.splitlines() if line.startswith("graph T=")]
            require(len(rows) == 25, f"{backend}: incomplete fixed-route graph timing block")

    def check_node(self):
        nvidia = sp.check_output(
            [
                "nvidia-smi",
                "-i",
                self.roles["cuda_uuid"],
                "--query-gpu=uuid,name",
                "--format=csv,noheader",
            ],
            text=True,
        )
        require(
            nvidia.splitlines() == [self.roles["cuda_uuid"] + ", NVIDIA GeForce RTX 5090"],
            "CUDA UUID is not the sealed RTX 5090",
        )
        info = sp.check_output(["rocminfo"], text=True)
        for name in ("hot", "cold"):
            entry = self.roles[name]
            fields = [int(part, 16) for part in re.split("[:.]", entry["pci"])]
            domain, bus, device, function = fields
            matches = []
            for agent in re.split(r"(?m)^Agent\s+\d+\s*$", info):
                data = dict(re.findall(r"(?m)^\s*(Name|Uuid|BDFID|Domain):\s*([^\n]+)", agent))
                if data.get("Uuid", "").strip().lower() == entry["uuid"].lower():
                    matches.append(data)
            require(
                len(matches) == 1
                and matches[0]["Name"].strip() == "gfx1201"
                and int(matches[0]["BDFID"].strip(), 10) == (bus << 8 | device << 3 | function)
                and int(matches[0].get("Domain", "0").strip(), 10) == domain,
                f"ROCr UUID is not the sealed {name} gfx1201 PCI device",
            )
        node = self.root / "node"
        node.mkdir(exist_ok=True)
        receipt = node / f"{time.time_ns()}.json"
        write(receipt, {"cuda": nvidia, "rocr": info})

    def run(self, cell, attempt):
        section, step = cell.name.split("-", 1)
        if cell.name == "C-full-prefill":
            report = load(
                self.p5(
                    attempt,
                    "prefill",
                    self.build,
                    self.files["candidate"],
                    "decomp",
                    "full",
                    kind="prefill",
                    kv=self.fixture["program_kv"]["full"],
                )
                / "p5.json"
            )
            require(
                report["mixed_inventory"] is True and report["split_append_frontier"]["rows"] > 0,
                "missing full mixed prefill frontier witness",
            )
        elif section == "C":
            report = load(
                self.p5(
                    attempt,
                    "program",
                    self.build,
                    self.files["candidate"],
                    "decomp",
                    step,
                    kind="program",
                    kv=self.fixture["program_kv"][step],
                )
                / "p5.json"
            )
            require(report["mixed_inventory"] is True, "not a mixed Program")
            for phase in ("copy_decode", "copy_verify"):
                counts = report[phase]["mixed_copy_packets_by_bank"]
                require(len(counts) == 2 and min(counts) > 0, f"{phase}: missing mixed copies")
            self.dspark(attempt, step)
        else:
            {
                "A": self.backend,
                "B": self.legacy,
                "D": self.engine,
                "E": self.served,
                "F": self.speed,
            }[section](attempt, step)


def run_booking(
    root, seal_path, cells, through, retry, qualification=Qualification, *, check_node=False
):
    root.mkdir(exist_ok=True, parents=True)
    with (root / "ledger.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run_booking(root, seal_path, cells, through, retry, qualification, check_node)


def _run_booking(root, seal_path, cells, through, retry, qualification, check_node):
    seal = load(seal_path)
    ledger = root / "ledger.json"
    identity = {
        "seal": sha(seal_path),
        "cells": [cell.name for cell in cells],
        "deferred": DEFERRED,
    }
    if ledger.exists():
        require(load(ledger) == identity, "ledger belongs to different inputs or campaign")
    else:
        write(ledger, identity)
    (root / "passed").mkdir(exist_ok=True)
    qual = qualification(seal, root)
    # Never hash weights while the booking holds the GPU locks.
    for entry in seal["files"].values():
        require(
            stamp(Path(entry["path"])) == entry["stat"], f"sealed file changed: {entry['path']}"
        )
    require(
        seal["roles"]["cuda_uuid"] == os.getenv("CUDA_VISIBLE_DEVICES")
        and ",".join(seal["roles"][r]["uuid"] for r in ("hot", "cold"))
        == os.getenv("ROCR_VISIBLE_DEVICES"),
        "booking visibility differs from the seal",
    )
    launch = int(os.environ["NINFER_QUAL_STOP_LAUNCH_EPOCH"])
    end = int(os.environ["NINFER_QUAL_BOOKING_END_EPOCH"])
    require(0 < end - time.time() <= 120 * 60 and launch <= end - 60, "invalid booking envelope")
    if check_node:
        for entry in seal["incarnation"]["binaries"].values():
            require(
                stamp(Path(entry["path"])) == entry["stat"], f"sealed ELF changed: {entry['path']}"
            )
        qual.check_node()
    for cell in cells:
        if not qual.result(cell.name).exists():
            # End the active child before the host booking's TERM, leaving time to seal/drain.
            now = time.time()
            deadline = end - 75
            if now >= launch or now + cell.minutes * 60 > deadline:
                print(
                    f"PENDING {cell.name}: needs {cell.minutes} min intact; resume here", flush=True
                )
                return
            for pre in cell.prerequisites:
                require(qual.result(pre).is_file(), f"{cell.name}: missing prerequisite {pre}")
            location = root / "attempts" / cell.name
            location.mkdir(parents=True, exist_ok=True)
            previous = sorted(location.glob("*/outcome.json"))
            if previous and load(previous[-1])["status"] == "failed":
                require(retry == cell.name, f"{cell.name} failed: diagnose offline before --retry")
            attempt = location / str(time.time_ns())
            attempt.mkdir()
            print(f"START {cell.name} {attempt}", flush=True)
            outcome = {
                "cell": cell.name,
                "attempt": str(attempt.relative_to(root)),
                "seal": identity["seal"],
                "roles": seal["roles"],
                "started": now,
            }
            try:
                qual.run(cell, Attempt(attempt, min(deadline, now + cell.minutes * 60)))
            except Interrupted as error:
                write(
                    attempt / "outcome.json", outcome | {"status": "pending", "error": str(error)}
                )
                print(f"PENDING {cell.name}: {error}", flush=True)
                return
            except Exception as error:
                write(attempt / "outcome.json", outcome | {"status": "failed", "error": str(error)})
                raise
            outcome |= {
                "status": "pass",
                "ended": time.time(),
                "artifacts": {
                    str(path.relative_to(attempt)): stamp(path)
                    for path in sorted(attempt.rglob("*"))
                    if path.is_file()
                },
            }
            write(attempt / "outcome.json", outcome)
            write(qual.result(cell.name), outcome)
            print(f"PASS {cell.name}", flush=True)
        if cell.name == through:
            return
    print("Replay-scoped cells passed; owner-deferred cells were not run.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list", action="store_true", help="list ordered cells without GPU or inputs"
    )
    parser.add_argument("--check-node", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--through", choices=[cell.name for cell in campaign()])
    parser.add_argument("--retry", choices=[cell.name for cell in campaign()])
    args = parser.parse_args()
    if args.list:
        for cell in campaign():
            print(f"{cell.name:22} {cell.minutes:3} min cap")
        for name, reason in DEFERRED.items():
            print(f"{name:22} DEFERRED: {reason}")
        return
    if not args.seal or not args.results:
        parser.error("booking requires --seal and --results")
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    if not args.check_node:
        parser.error("use the locked mixcodec_container.sh runner")
    run_booking(
        args.results.resolve(),
        args.seal.resolve(),
        campaign(),
        args.through,
        args.retry,
        check_node=True,
    )


if __name__ == "__main__":
    main()
