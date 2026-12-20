"""Private DeepSeek 1214 probe scoring. The anonymous worker pipe is the only ID transport."""

import argparse
import hashlib
import json
import math
import os
import random
import resource
import signal
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from max_inputs import pack_content, require_artifact, verified_stream

PRIVATE = Path("/home/battlefront/ai/deepseek-1214-calib/private")
DECISIONS = {1: "eos", 128822: "think_close", 128825: "dsml"}
DIAGNOSTICS = {"spike", "spike_window", "content0", "answer_end_window", "split"}
FIELDS = ("eos", "tc", "dsml", "target")
DECISION_COLUMN = {token: column for column, token in enumerate(DECISIONS)}
CLASSES = (
    *DECISIONS.values(),
    "spike",
    "spike_window",
    "content0",
    "answer_end_window",
    "split",
    "other",
)
VOCAB, CONTEXT, REPLAY_TAIL, LANES = 129280, 262144, 128, 16
PAGE_TOKENS, KV_TOKENS = 64, 2_970_000
VERSION = 2
MODES = ("full", "replay")
VISITS = ("c2", "c2_repeat", "w0", "candidate")
WORKER_ERRORS = {
    2: "scoring worker rejected input framing",
    3: "scoring worker failed to start the Engine",
    4: "scoring worker rejected startup placement or KV capacity",
    5: "scoring worker rejected a probe request",
    6: "scoring worker failed during execution or cleanup",
    7: "scoring worker failed to write the response",
}


class Invalid(ValueError):
    """Only constant, input-independent diagnostics may leave the scorer."""


def require(condition, message):
    if not condition:
        raise Invalid(message)


def private_path(path, suffix, root, *, exists=True):
    raw = Path(path)
    resolved = (raw if raw.is_absolute() else root / raw).resolve(strict=exists)
    require(resolved.is_relative_to(root) and resolved.suffix == suffix, "invalid private path")
    return resolved


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def publish(path, value):
    # Publish only complete numeric results and never overwrite a prior visit.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.link(stream.name, path)


def integer(value, lo, hi):
    require(type(value) is int and lo <= value <= hi, "invalid integer extent or ID")
    return value


def tokens(path, length, root):
    data = private_path(path, ".u32", root).read_bytes()
    require(len(data) == 4 * length, "token file length differs from manifest")
    ids = struct.unpack(f"<{length}I", data)
    require(max(ids) < VOCAB, "token file has an out-of-range ID")
    return ids


@dataclass(frozen=True)
class Probe:
    group: str
    seq: str
    pos: int
    target: int
    label: str

    @property
    def key(self):
        return f"{self.seq}@{self.pos}"

    @property
    def cls(self):
        if self.label in DIAGNOSTICS:
            return self.label
        return DECISIONS.get(self.target, "other")


@dataclass(frozen=True)
class Panel:
    payloads: dict
    probes: tuple
    binding: list
    workload: list
    group_ends: list
    index: list


def parse_panel(manifest, root):
    requests, probes, workload, sequences = [], [], [], set()
    ends, index = [], []

    def stream(group, seq, ids, entries, lo, branch):
        require(
            isinstance(seq, str) and seq and "@" not in seq and seq not in sequences,
            "invalid or duplicate sequence name",
        )
        sequences.add(seq)
        rows = []
        for p in sorted(entries, key=lambda item: item["pos"]):
            pos = integer(p["pos"], lo, len(ids) - 2)
            target = integer(p["target"], 0, VOCAB - 1)
            require(target == ids[pos + 1], "probe is not aligned to its next token")
            require(not rows or rows[-1][0] != pos, "duplicate probe position")
            require(isinstance(p["label"], str), "invalid probe label")
            probe = Probe(group, seq, pos, target, p["label"])
            probes.append(probe)
            index.append([len(requests), branch, pos, CLASSES.index(probe.cls)])
            rows.append([pos, [*DECISIONS, target]])
        return rows

    for g in manifest["groups"]:
        name, replay = g["name"], g["replay"]
        require(type(replay) is bool, "invalid prefill mode")
        length = integer(g["prompt_length"], 1, CONTEXT)
        prompt = tokens(g["prompt"], length, root)
        first = max(0, length - REPLAY_TAIL) if replay else 0
        rows = stream(name, name, prompt, g.get("probes", []), first, 0)
        branches, steps, decode_rows = [], 0, 0
        pages = (length + PAGE_TOKENS - 1) // PAGE_TOKENS
        continuations = g["continuations"]
        require(
            len(continuations) < LANES and (not continuations or length % 2 == 0),
            "continuations exceed lane geometry or start inside a compressed pair",
        )
        for c in continuations:
            n = integer(c["length"], length + 2, CONTEXT)
            ids = tokens(c["path"], n, root)
            require(ids[:length] == prompt, "continuation has a different prompt prefix")
            branch = stream(name, c["name"], ids, c["probes"], length, len(branches) + 1)
            require(branch, "continuation has no probes")
            steps = max(steps, branch[-1][0] + 1 - length)
            decode_rows += branch[-1][0] + 1 - length
            pages += branch[-1][0] // PAGE_TOKENS + 1
            branches.append([ids[length:], branch])
        require(
            pages <= (KV_TOKENS + PAGE_TOKENS - 1) // PAGE_TOKENS,
            "group exceeds the deployed KV capacity",
        )
        require(rows or branches, "group has no probes")
        requests.append([replay, [prompt, rows], branches])
        workload.append([int(replay), length, len(branches), steps, decode_rows])
        ends.append(len(probes))
    require(probes, "empty panel")
    payloads = {}
    for mode, name in enumerate(MODES):
        groups = [group[1:] for group in requests if group[0] == mode]
        if groups:
            payloads[name] = json.dumps(groups, separators=(",", ":")).encode("ascii")
    metadata = [(p.group, p.seq, p.pos, p.target, p.label) for p in probes]
    bound = json.dumps([requests, metadata], separators=(",", ":")).encode("ascii")
    return Panel(
        payloads, tuple(probes), list(hashlib.sha256(bound).digest()), workload, ends, index
    )


def lp(value):
    require(
        type(value) in (int, float) and math.isfinite(value) and value <= 0,
        "invalid log probability",
    )
    return value


def finite_seconds(value):
    require(
        type(value) in (float, int) and math.isfinite(value) and value >= 0, "invalid worker timing"
    )
    return value


def read_reference(panel, records, *, allow_missing=False):
    expected = {p.key: p for p in panel.probes}
    found = {}
    for record in records:
        workers = record.get("workers", [])
        backends = [worker["backend"] for worker in workers]
        if "backend" in record:
            backends.append(record["backend"])
        require(all(b in ("cuda", "rocm") for b in backends), "unknown reference backend")
        require(
            record["head"].keys() == record["probes"].keys(),
            "reference head and probe metadata disagree",
        )
        for key, arms in record["head"].items():
            require(key in expected, "reference contains a probe outside the panel")
            p, meta = expected[key], record["probes"][key]
            require(
                all(meta[k] == getattr(p, k) for k in ("group", "seq", "pos", "target", "label")),
                "reference probe differs from the manifest",
            )
            pair = []
            for arm in ("full", "packed"):
                if arm not in arms:
                    continue
                require(arm in record["arms"], "reference row has an undeclared arm")
                row = [lp(arms[arm][field]) for field in FIELDS]
                if (column := DECISION_COLUMN.get(p.target)) is not None:
                    require(row[3] == row[column], "reference target column is misaligned")
                pair.append(row)
            # Full-only alternates are not a source of packed calibration. Never splice arms
            # across separate reference runs, even if the probes align.
            if len(pair) == 2:
                require(
                    key not in found or pair == found[key], "conflicting duplicate reference row"
                )
                found[key] = pair
    require(
        found and (allow_missing or found.keys() == expected.keys()),
        "reference does not cover every probe",
    )
    return {i: found[p.key] for i, p in enumerate(panel.probes) if p.key in found}


def validate_placement(placement):
    profile, pages, budgets, digest = placement
    require(profile == 2, "worker did not use the decomp expert profile")
    require(pages == (KV_TOKENS + PAGE_TOKENS - 1) // PAGE_TOKENS, "wrong worker KV page count")
    require(len(budgets) == 3, "wrong number of expert budgets")
    for size in budgets:
        integer(size, 1, 2**64 - 1)
    integer(digest, 0, 2**64 - 1)


def receipt(panel, responses, stamp, *, dry, seal=None):
    require(responses.keys() == panel.payloads.keys(), "worker mode coverage differs from manifest")
    startup, placement, groups = {}, {}, [None] * len(panel.workload)
    for mode, (elapsed, assigned, output) in responses.items():
        startup[mode] = finite_seconds(elapsed)
        placement[mode] = assigned
        if not dry:
            validate_placement(assigned)
        indices = [i for i, group in enumerate(panel.workload) if MODES[group[0]] == mode]
        require(len(output) == len(indices), "worker group count differs from manifest")
        for i, value in zip(indices, output, strict=True):
            groups[i] = value
    rows, seconds = [], []
    for group, (elapsed, output) in enumerate(groups):
        # The panel digest binds the order, and group cardinalities catch dropped rows.
        seconds.append(finite_seconds(elapsed))
        rows.extend(output)
        require(all(len(row) == len(FIELDS) for row in output), "worker row width differs")
        require(len(rows) == panel.group_ends[group], "worker group probe count differs")
    return {
        "version": VERSION,
        "dry": int(dry),
        "panel": panel.binding,
        "stamp": stamp,
        "pack_seal": seal,
        "visit_ns": time.time_ns(),
        "startup_seconds": startup,
        "placement": placement,
        "group_seconds": seconds,
        "index": panel.index,
        "logp": validate_rows(panel, rows),
    }


def validate_rows(panel, rows):
    require(len(rows) == len(panel.probes), "wrong number of score rows")
    for p, row in zip(panel.probes, rows, strict=True):
        require(len(row) == len(FIELDS), "wrong score row width")
        for value in row:
            lp(value)
        if (column := DECISION_COLUMN.get(p.target)) is not None:
            require(row[3] == row[column], "score target is misaligned")
    return rows


def stats(signed):
    return {
        "mean_gap": fmean(signed),
        "mean_abs_gap": fmean(map(abs, signed)),
        "max_abs_gap": max(map(abs, signed)),
    }


def percentile(sorted_values, p):
    i = p * (len(sorted_values) - 1)
    j = int(i)
    return sorted_values[j] + (i - j) * (sorted_values[math.ceil(i)] - sorted_values[j])


def recovery(base, candidate, floor, sequences, *, boots):
    # A sampled sequence carries all its probes. Keep the c3 probe weighting (sums of
    # probe gaps, not means of context means), including when contexts have unequal sizes.
    clusters = defaultdict(lambda: [0.0, 0.0])
    for b, c, n, seq in zip(base, candidate, floor, sequences, strict=True):
        clusters[seq][0] += b - c
        clusters[seq][1] += b - n
    totals = [clusters[seq] for seq in sorted(clusters)]
    num, den = map(math.fsum, zip(*totals, strict=True))
    result = {"contexts": len(totals), "defined_bootstraps": 0}
    if den <= 0:
        return result
    result["net_recovery"] = num / den
    rng = random.Random(0)
    sampled = []
    for _ in range(boots):
        drawn = rng.choices(totals, k=len(totals))
        n, d = map(math.fsum, zip(*drawn, strict=True))
        if d > 0:
            sampled.append(n / d)
    result["defined_bootstraps"] = len(sampled)
    if sampled:
        sampled.sort()
        result["net_ci90"] = [percentile(sampled, p) for p in (0.05, 0.95)]
    return result


def visit_artifact_matches(recorded, sealed):
    if isinstance(recorded, list):
        # Old visits did not publish SHA-256 directly. Their unchanged pack seal digest
        # connects the original stat key to the now-verified content.
        return recorded == sealed.get("snapshot")
    return recorded == pack_content(sealed)


def validate_visits(panel, visits, seals):
    require(
        len({(seal[0]["size"], seal[0]["sha256"]) for seal in seals}) == len(seals),
        "expected distinct sealed artifacts",
    )
    c2a, c2b = visits[:2]
    expected_seals = (seals[0], *seals)
    for visit, (artifact, seal) in zip(visits, expected_seals, strict=True):
        require(
            visit["version"] == VERSION
            and visit["panel"] == panel.binding
            and visit["dry"] == 0
            and visit["index"] == panel.index,
            "score provenance does not match the comparison",
        )
        require(len(visit["stamp"]) == 3, "invalid visit input stamps")
        require(
            visit_artifact_matches(visit["stamp"][0], artifact) and visit["pack_seal"] == seal,
            "visit does not match its arm's pack seal",
        )
        require(visit["stamp"][1:] == c2a["stamp"][1:], "worker or Engram changed across visits")
        require(visit["placement"].keys() == panel.payloads.keys(), "wrong startup mode coverage")
        for placement in visit["placement"].values():
            validate_placement(placement)
        validate_rows(panel, visit["logp"])
    require(
        len({visit["visit_ns"] for visit in visits}) == len(visits),
        "each arm needs a separate visit",
    )
    validate_repeat_placement(c2a, c2b)


def validate_repeat_placement(c2a, c2b):
    require(set(c2a["placement"]) == set(c2b["placement"]), "wrong startup mode coverage")
    for mode, placement in c2a["placement"].items():
        require(
            placement[3] == c2b["placement"][mode][3],
            "c2 repeat changed the realized expert placement",
        )


def compare(panel, ref, c2a, c2b, w0, candidate=None, *, seals, boots=2000):
    visits = (c2a, c2b, w0) if candidate is None else (c2a, c2b, w0, candidate)
    validate_visits(panel, visits, seals)
    arms = dict(zip(VISITS[: len(visits)], (visit["logp"] for visit in visits), strict=True))
    a, b = arms["c2"], arms["c2_repeat"]
    bias_a = {
        i: [x - y for x, y in zip(a[i], packed, strict=True)] for i, (_, packed) in ref.items()
    }
    bias_b = {
        i: [x - y for x, y in zip(b[i], packed, strict=True)] for i, (_, packed) in ref.items()
    }
    delta = [
        [y - x for x, y in zip(first, second, strict=True)]
        for first, second in zip(a, b, strict=True)
    ]
    floor = [[abs(value) for value in row] for row in delta]
    # analyze.py's implementation (not its docstring) alternates sorted sequence names
    # in the reference selection. Unmatched probes have no full law to compare against.
    halves = {seq: i % 2 for i, seq in enumerate(sorted({panel.probes[i].seq for i in ref}))}
    cells = defaultdict(list)
    for i in ref:
        p = panel.probes[i]
        for j in (3,) if p.cls in DECISIONS.values() else (1, 0, 3):
            cells[p.cls, j].append(i)
    summaries = {}
    baselines = ("c2", "w0") if candidate is not None else ()
    for (cls, j), indices in sorted(cells.items()):
        seqs = [panel.probes[i].seq for i in indices]
        held = [k for k, seq in enumerate(seqs) if halves[seq]]
        full = [ref[i][0][j] for i in indices]
        packed_gap = [abs(ref[i][1][j] - ref[i][0][j]) for i in indices]
        gaps = {
            name: [rows[i][j] - f for i, f in zip(indices, full, strict=True)]
            for name, rows in arms.items()
        }
        noise = [floor[i][j] for i in indices]
        entry = {
            "n": len(indices),
            "n_heldout": len(held),
            "full_mean_lp": fmean(full),
            "ref_packed_mean_abs_gap": fmean(packed_gap),
            "calibration": {
                "c2_vs_ref_packed": stats([bias_a[i][j] for i in indices]),
                "repeat_vs_ref_packed": stats([bias_b[i][j] for i in indices]),
            },
            "repeat_minus_c2": stats([delta[i][j] for i in indices]),
            "floor_mean": fmean(noise),
            "floor_max": max(noise),
            **{name: stats(gap) for name, gap in gaps.items()},
        }
        for baseline in baselines:
            arm = entry["candidate_vs_" + baseline] = {}
            for subset, selection in (("all", range(len(indices))), ("heldout", held)):
                if not selection:
                    continue
                base = [abs(gaps[baseline][k]) for k in selection]
                cand = [abs(gaps["candidate"][k]) for k in selection]
                subset_floor = [noise[k] for k in selection]
                relief = fmean(base) - fmean(cand)
                report = arm[subset] = {
                    "mean_abs_gap_relieved": relief,
                    "relief_exceeds_repeat_floor": int(relief > fmean(subset_floor)),
                }
                if fmean(base) > 0:
                    report["recovery"] = 1 - fmean(cand) / fmean(base)
                    report["floor_over_base_abs"] = fmean(subset_floor) / fmean(base)
                report.update(
                    recovery(
                        base,
                        cand,
                        subset_floor,
                        [seqs[k] for k in selection],
                        boots=boots,
                    )
                )
        summaries[f"{cls}/{FIELDS[j]}"] = entry
    pending = [i for i in range(len(panel.probes)) if i not in ref]
    return {
        "version": VERSION,
        "panel": panel.binding,
        "index": panel.index,
        "visits": {
            name: {key: visit[key] for key in ("stamp", "pack_seal", "visit_ns", "placement")}
            for name, visit in zip(arms, visits, strict=True)
        },
        "cells": summaries,
        "reference_rows": list(ref),
        "pending_reference_rows": pending,
        "missing_reference_probes": len(pending),
        "per_probe": {
            "calibration": {
                "c2_minus_packed": list(bias_a.values()),
                "repeat_minus_packed": list(bias_b.values()),
            },
            "repeat_minus_c2": delta,
            "floor": floor,
        },
    }


def stamp(path):
    info = path.stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def pack_identity(verdict):
    from max_profile import (
        UNBOUND_PACK_SEAL_CAMPAIGN,
        read_published_verdict,
        require_published_pack,
    )

    verdict = verdict.resolve(strict=True)
    require(verdict.name == "verdict", "expected an explicit pack verdict")
    raw, seal, verified = require_published_pack(verdict)
    artifact = verdict.with_name("superset.ninfer").resolve(strict=True)
    original = seal.get("artifact")
    if verdict.parent.parent.name == UNBOUND_PACK_SEAL_CAMPAIGN:
        # Keep the historical scorer's seal digest so existing visits still validate.
        from max_profile import pass_receipt

        tested = read_published_verdict(verdict.parent.parent / "step3-attempt-9/verdict")
        original = pass_receipt(tested)["artifact"]
        raw += b"\0" + tested
    snapshot = original if isinstance(original, list) else original.get("snapshot")
    identity = dict(pack_content(verified), snapshot=snapshot)
    return artifact, (identity, list(hashlib.sha256(raw).digest()))


def call_worker(command, payload, *, locks=(), check=lambda: None, timeout=1800, gpu=False):
    if gpu:
        from stage1_priority import gpu_command

        command = gpu_command(command, quiet=True)
    deadline = time.monotonic() + timeout
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None if gpu else subprocess.DEVNULL,
        pass_fds=tuple(locks),
    ) as job:
        try:
            while time.monotonic() < deadline:
                check()
                try:
                    output, _ = job.communicate(payload, timeout=1)
                except subprocess.TimeoutExpired:
                    payload = None
                    continue
                check()
                require(
                    job.returncode == 0, WORKER_ERRORS.get(job.returncode, "scoring worker failed")
                )
                return json.loads(output)
            raise Invalid("scoring worker timed out")
        finally:
            if job.poll() is None:
                job.kill()
                job.wait()


def live_workers(args, payloads, *, worker_options=()):
    import stage1

    locks = stage1.inherited_gpu_locks()
    require(len(locks) == 2, "scoring requires both inherited GPU locks")
    engine, artifact, engram = (
        p.resolve(strict=True) for p in (args.engine, args.artifact, args.engram)
    )
    _, seal = pack_identity(args.pack_seal)
    verified = require_artifact(artifact, seal[0])
    files = (engine, engram)
    before = [stamp(p) for p in files]
    os.environ["PYTHONPATH"] = str(stage1.MEASURE)
    os.environ["CUDA_VISIBLE_DEVICES"] = stage1.UUID
    # Leave the 20 GiB operating floor intact through startup's 6 GiB KV RAM and
    # 4 GiB Engram tier, plus staging. Check the floor each second while the child lives.
    responses = {}
    for mode, payload in payloads.items():
        stage1.check_idle(32 * stage1.GIB, 16 * stage1.GIB, check=lambda: None)
        require(before == [stamp(p) for p in files], "scoring inputs changed before execution")
        with verified_stream(artifact, verified) as stream:
            fd = stream.fileno()
            responses[mode] = call_worker(
                [engine, mode, f"/proc/self/fd/{fd}", engram, *worker_options],
                payload,
                locks=(*locks, fd),
                check=lambda: stage1.check_ram(20 * stage1.GIB),
                gpu=True,
            )
        require(before == [stamp(p) for p in files], "scoring inputs changed during execution")
    require(pack_identity(args.pack_seal)[1] == seal, "pack seal changed")
    require_artifact(artifact, verified)
    return responses, [pack_content(verified), *before], seal[1]


def execute(args):
    root = PRIVATE.resolve(strict=True)

    def path(value):
        return private_path(value, ".json", root)

    panel = parse_panel(read_json(path(args.manifest)), root)
    out = private_path(args.out, ".json", root, exists=False)
    require(not out.exists(), "output already exists")
    if args.command == "score":
        require(args.execute_reviewed, "GPU scoring requires explicit read-only review approval")
        responses, before, seal_digest = live_workers(args, panel.payloads)
        publish(out, receipt(panel, responses, before, dry=False, seal=seal_digest))
    else:
        ref = read_reference(
            panel,
            [read_json(path(p)) for p in args.reference],
            allow_missing=args.allow_missing_reference,
        )
        if args.command == "dry-run":
            worker = args.engine.resolve(strict=True)
            responses = {
                mode: call_worker([worker, mode, "--dry-run"], payload)
                for mode, payload in panel.payloads.items()
            }
            receipt(panel, responses, [], dry=True)
            # Dry-run probabilities are not measurements. Record only coverage and the schedule.
            publish(
                out,
                {
                    "version": VERSION,
                    "dry": 1,
                    "workload": panel.workload,
                    "probes": len(panel.probes),
                    "matched_reference_probes": len(ref),
                    "pending_reference_probes": len(panel.probes) - len(ref),
                },
            )
        else:
            visit_paths = (args.c2_first, args.c2_repeat, args.w0)
            seal_paths = (args.c2_seal, args.w0_seal)
            if args.candidate is not None:
                visit_paths += (args.candidate,)
                seal_paths += (args.candidate_seal,)
            visits = [read_json(path(p)) for p in visit_paths]
            seals = [pack_identity(p)[1] for p in seal_paths]
            publish(out, compare(panel, ref, *visits, seals=seals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("score", "report", "dry-run"):
        mode = sub.add_parser(command)
        mode.add_argument("--manifest", required=True)
        mode.add_argument("--out", required=True)
        if command != "score":
            mode.add_argument("--reference", action="append", required=True)
            mode.add_argument("--allow-missing-reference", action="store_true")
        if command != "report":
            mode.add_argument("--engine", type=Path, required=True)
        if command == "report":
            for visit in ("c2-first", "c2-repeat", "w0", "candidate"):
                mode.add_argument(f"--{visit}", required=visit != "candidate")
            for arm in ("c2", "w0", "candidate"):
                mode.add_argument(f"--{arm}-seal", type=Path, required=arm != "candidate")
        if command == "score":
            mode.add_argument("--execute-reviewed", action="store_true")
            mode.add_argument("--artifact", type=Path, required=True)
            mode.add_argument("--pack-seal", type=Path, required=True)
            mode.add_argument("--engram", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "report" and (args.candidate is None) != (args.candidate_seal is None):
        parser.error("--candidate and --candidate-seal must be supplied together")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    def cancelled(_signal, _frame):
        raise Invalid("scoring interrupted")

    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, cancelled)
    try:
        execute(args)
    except Invalid as error:
        sys.exit(str(error))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, OverflowError, IndexError):
        sys.exit("scoring failed: invalid input, unavailable host resources, or worker failure")


if __name__ == "__main__":
    main()
