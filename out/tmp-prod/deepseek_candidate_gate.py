#!/usr/bin/env python3
"""Qualify the deepseek-main-cand1222 build and decide its expert pair split.

Runs the parts of deepseek_main_gate.py, deepseek_short_loops_gate.py and deepseek_balance_gate.py
on one build, with one set of pins, receipts and one container name:

  parity    P5 logits of the ranked split against the layer-balanced split
  timing    which GPU is late in each layer, once with each split
  ab        paired served comparison of the two splits; its verdict selects the split
  engine    sampler regression, then the replay and profile/SSD Engine tests
  recovery  recorded answer loops, normal turns and two synthetic loops
  loops     forced short loops and controls
  c16       graph residency at 16 lanes

The last four run with the selected split, so they need the verdict of `ab`, or `--keep-ranked`.
"""

import argparse
import fcntl
import json
import math
import os
import random
import shutil
import signal
import statistics
import subprocess
import tempfile
import time
from array import array
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import deepseek_balance_gate as balance
import deepseek_main_gate as gate
import deepseek_short_loops_gate as loops
from deepseek_main_lineage import LEGACY_SHA
from deepseek_main_lineage import verify as verify_lineage
from engram_ab_worker import atomic_json

ROOT = gate.CHECKOUT / "out/tmp-prod/deepseek-main-cand1222-gate"
BUILD = Path("/build/deepseek-main-cand1222")
NAME = "ninfer-deepseek-main-cand1222-gate"
P5 = "src/targets/deepseek_v4_1_flash/ninfer_deepseek_v4_1_flash_p5"
# The binaries of the build under test; a new build needs new values.
PINS = {
    gate.SERVER: "eadee16ace5c1270a50fe995291bb3520844c5eba7839a35baa955846e09ef73",
    gate.ENGINE_TEST: "121880eda1671d5ddfbb88515a39b62653dbdc17a25fb17619a9cdf32c1578c9",
    gate.SAMPLER_TEST: "ac377147c6dc69f762097e7da451343097f3d265226838038c8ca76ee8198454",
    P5: "4e1f9bd54bb605681325965ebdb6805238d0fbb4fc7ea25488399dcbb740d1c4",
}
# Estimated and maximum minutes after both locks are acquired, in running order. Each launch
# hashes the inputs once (about 3 of these minutes).
PARTS = {
    "parity": (7, 12),
    "timing": (8, 10),
    "ab": (46, 60),
    "engine": (16, 22),
    "recovery": (8, 10),
    "loops": (7, 10),
    "c16": (9, 13),
}
SPLIT_PARTS = ("parity", "timing", "ab")
TIMED = ("timing", "ab")
RANKED, BALANCED = balance.SPLITS
# Builders and other heavy CPU work wait while this file exists.
TIMED_RUN = gate.CHECKOUT / "out/tmp-prod/TIMED-RUN"
BUILD_WAIT_S = 25 * 60
# The deepseek-main-next campaign ran the same prompts and seeds, hours earlier.
MAIN_NEXT = gate.CHECKOUT / "out/tmp-prod/deepseek-main-next-gate/ab.json"

P5_LANES, P5_PROMPT, P5_STEPS, P5_TOKENS = 12, 256, 8, 360
P5_VOCAB = 129280
P5_SPLITS = {RANKED: "ranked-mirrors", BALANCED: "layer-balanced"}
P5_SECONDS = 4 * 60
PARITY_KL = 0.025
PARITY_TOP1 = 0.95
# On random-token prompts, batching alone changes the top token more often than PARITY_TOP1 allows
# (0.92 agreement on decomp). The splits may then differ by that much, plus two standard errors.
PARITY_TOP1_SLACK = 0.03

# launch_argv() and cap_seconds() read these from their own module. This process never runs the
# pair-split branch's gate, so binding them once is safe.
balance.ROOT, balance.BUILD, balance.NAME, balance.PARTS = ROOT, BUILD, NAME, PARTS
balance.ENTRY = gate.ENTRY.replace("deepseek_main_gate.py", Path(__file__).name)


def gate_sources():
    here = Path(__file__).resolve().parent
    names = {Path(__file__).name, Path(loops.__file__).name, *balance.gate_sources()}
    return {name: gate.digest(here / name) for name in sorted(names)}


def plan():
    checks = json.loads(gate.MANIFEST.read_text())
    argv = checks["server_argv"]
    if (checks["pack"], checks["server_sha256"], argv[1]) != (
        gate.PACK,
        LEGACY_SHA,
        checks["artifact_path"],
    ):
        raise RuntimeError("unexpected production manifest")
    for flag, value in {
        "--kv-capacity": gate.C16_CAPACITY,
        "--max-concurrency": "16",
        "--max-context": "262144",
        "--expert-residency": "static",
    }.items():
        if argv[argv.index(flag) + 1] != value:
            raise RuntimeError(f"unexpected production {flag}")
    if {"--expert-pair-split", "--frequency-penalty", "--no-generation-recovery"} & set(argv):
        raise RuntimeError("the production command changed the split, penalties or recovery")
    revision, server_sha = gate.run(
        "docker", "exec", gate.BUILDER, "cat", str(BUILD / "source-revision")
    ).split()
    revision = verify_lineage(str(gate.CHECKOUT), gate.INCIDENTS, revision, False)
    built = gate.run(
        "docker", "exec", gate.BUILDER, "sha256sum", *(str(BUILD / path) for path in PINS)
    ).split()[::2]
    if built != list(PINS.values()) or server_sha != PINS[gate.SERVER]:
        raise RuntimeError("the build's SHA-256 values are not the ones pinned in this gate")
    image = checks["image_id"]
    if gate.run("docker", "image", "inspect", "-f", "{{.Id}}", image) != image:
        raise RuntimeError("production image unavailable")
    return {
        "version": 1,
        "source_revision": revision,
        "production_sha256": LEGACY_SHA,
        "release_sha256": server_sha,
        "binaries": PINS,
        "recovery_cases_sha256": gate.digest(gate.RECOVERY / gate.RECOVERY_CASES),
        "artifact_sha256": checks["artifact_sha256"],
        "engram_sha256": checks["engram_sha256"],
        "image": image,
        "argv": argv,
        "engram": checks["engram_path"],
        "gate_sha256": gate_sources(),
    }


def launch_argv(config, parts):
    argv = balance.launch_argv(config, parts)
    private = ["--mount", f"type=bind,src={gate.RECOVERY},dst={gate.PRIVATE}"]
    at = argv.index(config["image"])
    return argv[:at] + private + argv[at:]


def selected_split(root):
    """The split to qualify and deploy, or None before the comparison has decided it."""
    if (root / "keep-ranked.json").is_file():
        return RANKED
    if not all((root / f"{part}.json").is_file() for part in SPLIT_PARTS):
        return None
    verdict = json.loads((root / "ab.json").read_text())["verdict"]
    return BALANCED if verdict["result"] == "pass" else RANKED


def part_root(root, part):
    """Where a part keeps its receipts: those that depend on the split have one place per split."""
    if part in SPLIT_PARTS:
        return root
    split = selected_split(root)
    return None if split is None else root / split


def unfinished(root, parts):
    kept = (root / "keep-ranked.json").is_file()
    todo = []
    for part in parts:
        if kept and part in SPLIT_PARTS:
            continue
        place = part_root(root, part)
        if place is None or not (place / f"{part}.json").is_file():
            todo.append(part)
    return todo


def require_order(root, todo):
    """Refuse parts that need the split unless it is known or this launch decides it."""
    if selected_split(root) is not None or set(todo) <= set(SPLIT_PARTS):
        return
    missing = [p for p in SPLIT_PARTS if p not in todo and not (root / f"{p}.json").is_file()]
    if missing:
        raise RuntimeError(
            f"the split is undecided: run {', '.join(missing)} first, or use --keep-ranked"
        )


def main_next_drift(pairs):
    """Compare the ranked visits with deepseek-main-next's visits on the same prompts and seeds.

    The two campaigns ran hours apart, so this can show a large regression but proves no small one.
    """
    old = [pair["main"]["cells"] for pair in json.loads(MAIN_NEXT.read_text())["pairs"]]
    new = [pair[RANKED]["cells"] for pair in pairs]
    report = {}
    for c in balance.WIDTHS:
        names = [cell.name for cell in balance.CELLS if cell.c == c]
        ratios = [
            statistics.fmean(
                math.log(b[name]["full_width_tok_s"] / a[name]["full_width_tok_s"])
                for name in names
            )
            for a, b in zip(old, new, strict=True)
            if all(name in a for name in names)
        ]
        if ratios:
            report[f"C{c}"] = gate.paired_interval(ratios, balance.TARGET_PCT)
    return report


def finish(root, config):
    """Combine the parts once every one that the selected split needs exists."""
    if unfinished(root, PARTS):
        return
    split = selected_split(root)
    kept = (root / "keep-ranked.json").is_file()
    values = {
        part: json.loads((part_root(root, part) / f"{part}.json").read_text())
        for part in PARTS
        if not (kept and part in SPLIT_PARTS)
    }
    digests = {part: values[part]["placement_digest"] for part in ("recovery", "loops", "c16")}
    if not kept:
        digests["ab"] = values["ab"]["snapshot_digests"][split]
    for part, value in digests.items():
        gate.require_placement(digests["c16"], value, f"{part} against C16")
    reason = "kept by the operator" if kept else f"A/B verdict: {values['ab']['verdict']['result']}"
    atomic_json(
        root / "complete.json",
        config
        | {"status": "complete", "expert_pair_split": split, "split_reason": reason, **values},
    )
    print(f"{root / 'complete.json'}: production starts with the {split} split ({reason})")


def builds_running():
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            words = path.read_bytes().split(b"\0")
        except OSError:
            continue
        if words[:2] == [b"cmake", b"--build"] and words[2].startswith(b"/build/"):
            return True
    return False


@contextmanager
def timed_run(parts):
    """Announce a timed run to the host's builders, and wait for a build that already started."""
    if not set(parts) & set(TIMED):
        yield
        return
    with TIMED_RUN.open("x") as stream:
        json.dump({"by": NAME, "pid": os.getpid(), "parts": parts, "since": time.ctime()}, stream)
    try:
        deadline = time.monotonic() + BUILD_WAIT_S
        while builds_running():
            if time.monotonic() > deadline:
                raise RuntimeError("a build is still running; a timed part cannot start")
            time.sleep(5)
        yield
    finally:
        shutil.move(TIMED_RUN, ROOT / f"timed-run-{time.strftime('%Y%m%dT%H%M%S')}.json")


def launch(config, parts):
    """Run one container; stop it if this process is told to stop."""
    with subprocess.Popen(launch_argv(config, parts)) as client:
        try:
            return client.wait()
        except BaseException:
            subprocess.run(["docker", "stop", "--time", "40", NAME], check=False)
            raise


@contextmanager
def campaign(config):
    os.umask(0o077)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = ROOT / "plan.json"
        if not path.exists():
            atomic_json(path, config)
        elif json.loads(path.read_text()) != config:
            raise RuntimeError(
                "saved campaign has different inputs; archive it before starting another"
            )
        yield


def keep_ranked():
    """Give up the split comparison: qualify and deploy the ranked split."""
    config = plan()
    with campaign(config):
        atomic_json(ROOT / "keep-ranked.json", {"since": time.ctime()})
        print("The remaining parts and production use the ranked split.")
        finish(ROOT, config)


def host(dry_run, parts):
    if not dry_run and unfinished(ROOT, parts):
        gate.check_production()
    gate.check_memory()
    config = plan()
    if dry_run:
        report = {
            "plan": config,
            "parts": {
                part: dict(zip(("estimate_min", "cap_min"), PARTS[part], strict=True))
                | {"timed": part in TIMED, "split": "both" if part in SPLIT_PARTS else "selected"}
                for part in parts
            },
            "estimate_min": sum(PARTS[part][0] for part in parts),
            "cap_min": balance.cap_seconds(parts) // 60,
            "selected_split": selected_split(ROOT),
            "unfinished": unfinished(ROOT, parts),
            "engine": gate.ENGINE_CASES,
            "recovery_cases": gate.recovery_plan(
                json.loads((gate.RECOVERY / gate.RECOVERY_CASES).read_bytes())
            ),
            "loops": {
                phase: [case.name for case in cases] for phase, cases in loops.PHASES.items()
            },
            "ab_pairs": [balance.pair_order(pair) for pair in range(balance.PAIRS)],
            "docker": launch_argv(config, parts),
        }
        print(json.dumps(report, indent=2))
        return
    with campaign(config):
        while todo := unfinished(ROOT, parts):
            require_order(ROOT, todo)
            gate.check_production()
            gate.check_memory()
            if not gate.locks_free():
                time.sleep(5)
                continue
            with timed_run(todo):
                code = launch(config, todo)
            if code == 75:
                time.sleep(5)
                continue
            if code != 0 or unfinished(ROOT, parts):
                raise RuntimeError(
                    f"gate stopped ({code}) in {', '.join(todo)}; see {ROOT}. "
                    "Rerun to resume unfinished work"
                )
        if "ab" in parts and (ROOT / "ab.json").is_file():
            print_split(json.loads((ROOT / "ab.json").read_text()))
        finish(ROOT, config)


def print_split(ab):
    before = json.loads(MAIN_NEXT.read_text())["placement_digests"]["main"]
    if ab["snapshot_digests"][RANKED] != before:
        print("FLAG: ranked places experts differently from deepseek-main-next")
    for width, entry in main_next_drift(ab["pairs"]).items():
        low, high = entry["ci95_pct"]
        print(
            f"ranked against deepseek-main-next (hours apart, report only) {width}: "
            f"{entry['delta_pct']:+.1f}% [{low:+.1f}, {high:+.1f}]"
        )
    print(f"Selected split: {selected_split(ROOT)}")


def p5_panel(lane):
    """Token IDs of one lane: BOS, then uniform draws, as in the earlier P5 qualifications."""
    draw = random.Random(f"p5-{lane}")
    return [0, *(draw.randrange(1000, 100_000) for _ in range(P5_TOKENS - 1))]


def p5_rows():
    """Whether each logit row that P5 writes belongs to the token stream, in file order.

    Decode rows always do. A verify round's rejected columns carry a distractor token.
    """
    lanes = P5_LANES
    # Solo lanes, batches of 2 and 4, graph and eager at 4 and 1, then batches of 8 and 12.
    rows = [True] * (P5_STEPS * (lanes + 2 + 4 + 4 + 4 + 1 + 1 + 8 + lanes))
    for width in (2, 4, 4, 4, 8):
        step = accepted = 0
        while step + width <= P5_STEPS:
            accepted = accepted % width + 1
            rows += ([True] * accepted + [False] * (width - accepted)) * 2
            step += accepted
    return rows


def row_distance(job):
    """Compare one logit row of two files: whether it is identical, KL(a || b), and top-1."""
    paths, index = job
    a, b = array("f"), array("f")
    for path, row in zip(paths, (a, b), strict=True):
        with open(path, "rb") as stream:
            stream.seek(4 * P5_VOCAB * index)
            row.fromfile(stream, P5_VOCAB)
    if a == b:
        return True, 0.0, True
    high_a, high_b = max(a), max(b)
    p = [math.exp(x - high_a) for x in a]
    sum_a, sum_b = math.fsum(p), math.fsum(math.exp(y - high_b) for y in b)
    shift = high_b + math.log(sum_b) - high_a - math.log(sum_a)
    kl = math.fsum(w * (x - y + shift) for w, x, y in zip(p, a, b, strict=True)) / sum_a
    return False, kl, a.index(high_a) == b.index(high_b)


def p5_problem(summary):
    """What makes one P5 run unusable. Its own route floors only describe the pack."""
    exact = [*summary["eager"].values(), *summary["verify_eager"].values()]
    if summary["expert_profile"] != "decomp":
        return "P5 ran another expert profile"
    if any(cell["identical"] != cell["rows"] for cell in exact):
        return "graph and eager logits differ"
    if summary["sampling_mismatches"]:
        return "greedy sampling disagrees with the logits"
    return None


def parity_verdict(distances, summaries):
    batched = [cell for run in summaries.values() for cell in run["batched"].values()]
    own_rows = sum(cell["rows"] for cell in batched)
    own_top1 = sum(cell["top1"] * cell["rows"] for cell in batched) / own_rows
    kl = statistics.fmean(kl for _, kl, _ in distances)
    top1 = statistics.fmean(same for _, _, same in distances)
    limit = min(PARITY_TOP1, own_top1 - PARITY_TOP1_SLACK)
    return {
        "rows": len(distances),
        "identical_rows": sum(identical for identical, _, _ in distances),
        "kl_mean": kl,
        "kl_max": max(kl for _, kl, _ in distances),
        "kl_limit": PARITY_KL,
        "top1": top1,
        "top1_limit": limit,
        "batching_alone": {
            "top1": own_top1,
            "kl_mean": sum(cell["kl_mean"] * cell["rows"] for cell in batched) / own_rows,
        },
        "ok": kl <= PARITY_KL and top1 >= limit,
    }


def parity_part(_root, output, config, deadline):
    """Decode the same teacher-forced tokens with each split and compare the logits."""
    panels = []
    for lane in range(P5_LANES):
        panels.append(output / f"p5-lane{lane}.json")
        panels[-1].write_text(json.dumps(p5_panel(lane)))
    accepted = p5_rows()
    logits, summaries, owners = {}, {}, {}
    for split, placement in P5_SPLITS.items():
        gate.check_memory()
        logits[split] = output / f"p5-{split}.bin"
        report, log = output / f"p5-{split}.json", output / f"p5-{split}.log"
        command = [
            str(gate.VERIFIED / Path(P5).name),
            *("--weights", config["argv"][1], "--engram-tier", config["engram"]),
            *("--expert-helper-pci", gate.HELPERS[0], "--expert-helper-pci", gate.HELPERS[1]),
            *("--expert-profile", "decomp", "--pair-placement", placement),
            *("--kv-capacity", gate.C16_CAPACITY, "--prefill-mode", "replay"),
            *("--lanes", str(P5_LANES), "--prompt", str(P5_PROMPT), "--steps", str(P5_STEPS)),
            *("--speed-rounds", "0", "--logit-output", str(logits[split]), "--out", str(report)),
            *map(str, panels),
        ]
        print(f"P5 {split}: {log}", flush=True)
        with gate.workload(command, log) as test:
            # P5 returns 2 when batching alone exceeds its route floor, which decomp does.
            if test.wait(timeout=min(P5_SECONDS, gate.remaining(deadline))) not in (0, 2):
                raise RuntimeError(f"P5 failed ({test.returncode}): {log}")
        summaries[split] = json.loads(report.read_text())
        if problem := p5_problem(summaries[split]):
            raise RuntimeError(f"P5 {split}: {problem}; see {log}")
        owners[split] = balance.owner_map(log.read_text())
        balance.require_owner_map(owners[split], split)
        if logits[split].stat().st_size != 4 * P5_VOCAB * len(accepted):
            raise RuntimeError(f"P5 wrote an unexpected number of logit rows: {logits[split]}")
    jobs = [(tuple(logits.values()), row) for row, used in enumerate(accepted) if used]
    with ProcessPoolExecutor(8) as pool:
        distances = list(pool.map(row_distance, jobs, chunksize=8))
    verdict = parity_verdict(distances, summaries)
    print(f"P5 ranked against layer-balanced: {verdict}", flush=True)
    for path in logits.values():
        path.unlink()
    if not verdict["ok"]:
        raise RuntimeError(f"the splits' logits differ by more than the limits: {verdict}")
    return {"status": "pass", **verdict, "placement": owners, "p5": summaries}


def snapshot_digest(directory):
    """The placement digest of a server's startup route snapshot."""
    (snapshot,) = directory.glob("routes.json.*/routes-000000-*.json")
    return json.loads(snapshot.read_text())["static_placement_digest"]


def ab_part(root, output, config, deadline):
    value = balance.ab_part(root, output, config, deadline)
    digests = {}
    for split in balance.SPLITS:
        found = {snapshot_digest((root / pair[split]["log"]).parent) for pair in value["pairs"]}
        if len(found) != 1:
            raise RuntimeError(f"the {split} placement changed between restarts: {sorted(found)}")
        digests[split] = found.pop()
    return value | {"snapshot_digests": digests}


def engine_part(root, output, config, deadline):
    split = config["argv"][-1]
    os.environ["NINFER_DEEPSEEK_V4_1_FLASH_PAIR_SPLIT"] = split
    try:
        value = gate.engine_gate(root, output, config, deadline)
    finally:
        del os.environ["NINFER_DEEPSEEK_V4_1_FLASH_PAIR_SPLIT"]
    log = root / json.loads((root / "engine-profile-tiers.json").read_text())["log"]
    if (used := balance.owner_map(log.read_text())["map"]) != split:
        raise RuntimeError(f"the Engine tests used the {used} split: {log}")
    return value | {"split": split}


def loops_part(_root, output, config, deadline):
    directory = output / "loops"
    directory.mkdir()
    results, log = loops.run_phases(directory, config, deadline)
    atomic_json(directory / "results.json", {"cases": results, "loop_events": log})
    failed = [f"{name}: {r['problem']}" for name, r in results.items() if r["problem"]]
    failed += loops.missing_evidence(results)
    if failed:
        raise RuntimeError(f"short-loop check failed ({'; '.join(failed)}); see {directory}")
    digests = {snapshot_digest(directory / phase) for phase in loops.PHASES}
    if len(digests) != 1:
        raise RuntimeError(f"the placement changed between servers: {sorted(digests)}")
    return {
        "status": "pass",
        "placement_digest": digests.pop(),
        "cases": results,
        "loop_events": log,
    }


RUN = {
    "parity": parity_part,
    "timing": balance.timing_part,
    "ab": ab_part,
    "engine": engine_part,
    "recovery": gate.recovery_gate,
    "loops": loops_part,
    "c16": gate.c16_gate,
}


def verify_inputs(config):
    if config["gate_sha256"] != gate_sources():
        raise RuntimeError("campaign gate scripts changed")
    for source, expected in config["binaries"].items():
        # Hash the private copy that will run, not the shared source it came from.
        copy = gate.VERIFIED / Path(source).name
        shutil.copyfile(BUILD / source, copy)
        copy.chmod(0o555)
        if gate.digest(copy) != expected:
            raise RuntimeError(f"SHA-256 mismatch: {source}")
    # deepseek_main_gate.py starts its servers under an arm's name.
    os.link(gate.VERIFIED / "ninfer-serve", gate.VERIFIED / "main-ninfer-serve")
    gate.VERIFIED.chmod(0o555)
    for path, key in (
        (config["argv"][1], "artifact_sha256"),
        (config["engram"], "engram_sha256"),
        (gate.PRIVATE / gate.RECOVERY_CASES, "recovery_cases_sha256"),
    ):
        print(f"Verifying {path}", flush=True)
        if gate.digest(path) != config[key]:
            raise RuntimeError(f"SHA-256 mismatch: {path}")


def require_locks():
    for fd, lock in zip(gate.FDS, ("queue", "gpu"), strict=True):
        if not os.path.samestat(os.fstat(fd), Path(f"/locks/{lock}").stat()):
            raise RuntimeError(f"GPU lock FD {fd} not inherited")


def worker(parts, root=Path("/ab")):
    started = time.monotonic()
    deadline = started + balance.cap_seconds(parts) - 30
    os.umask(0o022)
    require_locks()
    gate.check_memory()
    config = json.loads((root / "plan.json").read_text())
    verify_inputs(config)
    for part in parts:
        place, settings = part_root(root, part), config
        if place is None:
            raise RuntimeError(f"{part} needs a selected split")
        if part not in SPLIT_PARTS:
            place.mkdir(exist_ok=True)
            settings = config | {"argv": [*config["argv"], "--expert-pair-split", place.name]}
        output = Path(tempfile.mkdtemp(prefix=f"attempt-{part}-", dir=place))
        output.chmod(0o755)
        limit = min(deadline, started + 60 * PARTS[part][1])
        atomic_json(place / f"{part}.json", RUN[part](place, output, settings, limit))
        print(f"{part} finished in {(time.monotonic() - started) / 60:.1f} min", flush=True)
        started = time.monotonic()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument(
        "--keep-ranked",
        action="store_true",
        help="skip or overrule the split comparison: qualify and deploy the ranked split",
    )
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--only",
        action="append",
        choices=PARTS,
        help="run or resume one part as its own step (repeatable; default: every part)",
    )
    args = parser.parse_args()
    parts = [part for part in PARTS if args.only is None or part in args.only]

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    if args.worker:
        worker(parts)
        return
    try:
        if args.keep_ranked:
            keep_ranked()
        else:
            host(args.dry_run, parts)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"DeepSeek candidate gate: {error}\n")


if __name__ == "__main__":
    main()
