#!/usr/bin/env python3
"""Qualify the deepseek-main-cand1222-loop build and decide its expert pair split.

Runs the parts of deepseek_main_gate.py, deepseek_short_loops_gate.py, deepseek_close_continue_gate.py
and deepseek_balance_gate.py on one build, with one set of pins, receipts and one container name:

  parity    P5 logits of the ranked split against the layer-balanced split
  timing    which GPU is late in each layer, once with each split
  ab        paired served comparison of the two splits; its verdict selects the split
  engine    sampler regression, then the replay and profile/SSD Engine tests
  recovery  recorded answer loops, normal turns and two synthetic loops
  loops     forced short loops and controls
  close     closes forced after one sentence: unfinished and finished tasks, and controls
  c16       graph residency at 16 lanes
  longctx   a needle test near the context limit, with short requests beside its prefill
  private   optional: recorded prompts that production ended on a close, drawn again

All parts after `ab` run with the selected split, so they need `parity` and `ab`, or `--keep-ranked`.
"""

import argparse
import fcntl
import json
import math
import os
import random
import re
import shutil
import signal
import statistics
import subprocess
import tempfile
import threading
import time
from array import array
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path

import deepseek_balance_gate as balance
import deepseek_close_continue_gate as close
import deepseek_main_gate as gate
import deepseek_short_loops_gate as loops
from deepseek_main_lineage import LEGACY_SHA
from deepseek_main_lineage import verify as verify_lineage
from engram_ab_worker import atomic_json, connection, get

ROOT = gate.CHECKOUT / "out/tmp-prod/deepseek-main-cand1222-loop-gate"
BUILD = Path("/build/deepseek-main-cand1222-loop")
NAME = "ninfer-deepseek-main-cand1222-loop-gate"
P5 = "src/targets/deepseek_v4_1_flash/ninfer_deepseek_v4_1_flash_p5"
# The binaries of the build under test; a new build needs new values.
PINS = {
    gate.SERVER: "2b158878f3ff107ce3aed06076ec4ec1845c82d0720d3c667e85c33b8774308c",
    gate.ENGINE_TEST: "f3b24e09a575126a79b7d81861f2f436ae12e6192d6489ee1876c9acbe84af2d",
    gate.SAMPLER_TEST: "b3319f8002ad9349ce2581b4fba5ec6820998f765822afb332e8827de1279812",
    P5: "634c3b0bd398b490a5ffd34f0ce2e42a515d8d116ef2a6ff032199a4c83afafa",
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
    "close": (6, 10),
    "c16": (9, 13),
    "longctx": (8, 12),
    "private": (11, 15),
}
# Runs only when named, and completion does not need it.
OPTIONAL_PARTS = ("private",)
DEFAULT_PARTS = tuple(part for part in PARTS if part not in OPTIONAL_PARTS)
SPLIT_PARTS = ("parity", "timing", "ab")
# The receipts that select the split. `timing` only explains the result.
DECIDING_PARTS = ("parity", "ab")
TIMED = ("timing", "ab")
# The later parts that record the placement of their servers.
LATER_DIGESTS = ("recovery", "loops", "close", "c16", "longctx")
# The model decides whether a call follows a forced close. Without one, the part draws once more.
CLOSE_ATTEMPTS = 2
RANKED, BALANCED = balance.SPLITS
# Builders and other heavy CPU work wait while this file exists.
TIMED_RUN = gate.CHECKOUT / "out/tmp-prod/TIMED-RUN"
BUILD_LOCK = Path("/tmp/ninfer-build.lock")
BUILD_WAIT_S = 25 * 60
COMPILERS = {
    *(b"ninja", b"cmake", b"nvcc", b"cicc", b"cudafe++", b"ptxas", b"fatbinary", b"cc1plus"),
    *(b"c++", b"g++", b"gcc", b"clang++", b"clang", b"lld", b"ld"),
}
# If the A/B is inconclusive at C4 but its estimate is positive, one more round of pairs follows:
# 4 keeps both orders balanced. Estimated and maximum minutes.
EXTRA_PAIRS = 4
EXTRA_MIN = (29, 36)
# The deepseek-main-next campaign ran the same prompts and seeds, hours earlier.
MAIN_NEXT = gate.CHECKOUT / "out/tmp-prod/deepseek-main-next-gate/ab.json"

# Production's limit for this build; the recorded production command still has the older one.
MAX_CONTEXT = 409_600
RECORDED_CONTEXT = "262144"
LONG_TOKENS = 390_000
LONG_RANGE = (380_000, 400_000)
LONG_OVER = 411_000
# Each needle's depot, its phrase, and its place as a fraction of the prompt.
NEEDLES = (
    ("Norrland", "copper-heron-4821", 0.03),
    ("Vestfjord", "amber-lantern-7306", 0.5),
    ("Ostermark", "silver-thistle-1954", 0.97),
)
# Seconds after the long prompt at which a short request arrives.
SHORT_STARTS = (5, 20, 35, 50, 65)

P5_LANES, P5_PROMPT, P5_STEPS, P5_TOKENS = 12, 256, 8, 360
P5_VOCAB = 129280
P5_SPLITS = {RANKED: "ranked-mirrors", BALANCED: "layer-balanced"}
P5_SECONDS = 4 * 60
PARITY_KL = 0.025
PARITY_TOP1 = 0.95
# On random-token prompts, batching alone changes the top token more often than PARITY_TOP1 allows
# (0.92 agreement on decomp). The splits may then differ by that much, plus about one standard error.
PARITY_TOP1_SLACK = 0.03
# About twice the KL of batching alone: within the limit, but worth a look at the logits.
PARITY_KL_INSPECT = 0.018

# launch_argv() and cap_seconds() read these from their own module. This process never runs the
# pair-split branch's gate, so binding them once is safe.
balance.ROOT, balance.BUILD, balance.NAME, balance.PARTS = ROOT, BUILD, NAME, PARTS
balance.ENTRY = gate.ENTRY.replace("deepseek_main_gate.py", Path(__file__).name)
BASE_PAIRS = balance.PAIRS
gate.T95[BASE_PAIRS + EXTRA_PAIRS - 1] = 2.262


def gate_sources():
    here = Path(__file__).resolve().parent
    modules = {Path(module.__file__).name for module in (loops, close)}
    names = {Path(__file__).name, *modules, *balance.gate_sources()}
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
        "--max-context": RECORDED_CONTEXT,
        "--expert-residency": "static",
    }.items():
        if argv[argv.index(flag) + 1] != value:
            raise RuntimeError(f"unexpected production {flag}")
    if {"--expert-pair-split", "--frequency-penalty", "--no-generation-recovery"} & set(argv):
        raise RuntimeError("the production command changed the split, penalties or recovery")
    argv[argv.index("--max-context") + 1] = str(MAX_CONTEXT)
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
        "close_cases_sha256": gate.digest(close.CASES_DIR / close.PRIVATE_CASES),
        "artifact_sha256": checks["artifact_sha256"],
        "engram_sha256": checks["engram_sha256"],
        "image": image,
        "argv": argv,
        "engram": checks["engram_path"],
        "gate_sha256": gate_sources(),
    }


def cap_seconds(parts):
    return balance.cap_seconds(parts) + (60 * EXTRA_MIN[1] if "ab" in parts else 0)


def launch_argv(config, parts, stop_at=None):
    argv = balance.launch_argv(config, parts)
    # The container's own time limit follows its entry script and "sh".
    cap = argv.index(balance.ENTRY) + 2
    seconds = cap_seconds(parts)
    if stop_at is not None:
        seconds = min(seconds, max(1, int(stop_at - time.time())))
        argv.append(f"--stop-at={stop_at:.0f}")
    argv[cap] = str(seconds)
    private = ["--mount", f"type=bind,src={gate.RECOVERY},dst={gate.PRIVATE}"]
    if "private" in parts:
        for mount in (
            f"src={close.CASES_DIR},dst=/private-cases,readonly",
            f"src={close.RUNS_DIR},dst=/private-runs",
        ):
            private += ["--mount", f"type=bind,{mount}"]
    at = argv.index(config["image"])
    return argv[:at] + private + argv[at:]


def parse_until(text, now=None):
    """Read HH:MM, or a full local date and time, as seconds since the epoch.

    HH:MM is the nearest such time, so that a command repeated after it fails instead of running
    for a day.
    """
    now = now or datetime.now().astimezone()
    if re.fullmatch(r"\d{1,2}:\d{2}", text):
        hour, minute = map(int, text.split(":"))
        until = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        until += timedelta(days=round((now - until) / timedelta(days=1)))
    else:
        until = datetime.fromisoformat(text).astimezone()
    if until <= now:
        raise ValueError(f"--until {text} has already passed")
    return until.timestamp()


def minutes_needed(root, part):
    """The estimated minutes of a part, less the A/B pairs that already have receipts."""
    if part != "ab":
        return PARTS[part][0]
    done = sum((root / "ab" / f"pair-{pair}.json").is_file() for pair in range(BASE_PAIRS))
    return PARTS["ab"][0] * (1 - done / BASE_PAIRS) + (3 if done else 0)


def require_time(root, part, stop_at):
    if stop_at is None:
        return
    needed, left = minutes_needed(root, part), (stop_at - time.time()) / 60
    if left < needed:
        raise TimeoutError(
            f"{part} needs about {needed:.0f} min and only {max(left, 0):.0f} remain before --until"
        )


def selected_split(root):
    """The split to qualify and deploy, or None before the comparison has decided it."""
    if (root / "keep-ranked.json").is_file():
        return RANKED
    if not all((root / f"{part}.json").is_file() for part in DECIDING_PARTS):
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
    missing = [p for p in DECIDING_PARTS if p not in todo and not (root / f"{p}.json").is_file()]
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
            # Extra pairs have no counterpart there.
            for a, b in zip(old, new, strict=False)
            if all(name in a for name in names)
        ]
        if ratios:
            report[f"C{c}"] = gate.paired_interval(ratios, balance.TARGET_PCT)
    return report


def finish(root, config):
    """Combine the parts once every one that the selected split needs exists."""
    if [part for part in unfinished(root, DEFAULT_PARTS) if part != "timing"]:
        return
    split = selected_split(root)
    kept = (root / "keep-ranked.json").is_file()
    values = {
        part: json.loads((part_root(root, part) / f"{part}.json").read_text())
        for part in DEFAULT_PARTS
        if not (kept and part in SPLIT_PARTS)
        and (part != "timing" or (root / "timing.json").is_file())
    }
    digests = {part: values[part]["placement_digest"] for part in LATER_DIGESTS}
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


def is_build(command):
    """Whether a process's NUL-separated command line belongs to a NInfer build.

    The build trees are mounted at /build in the container. A bare ninja names only its targets.
    """
    words = command.split(b"\0")
    program = words[0].rsplit(b"/", 1)[-1]
    if program not in COMPILERS and not program.startswith(b"clang-"):
        return False
    return re.search(rb"(?:^|[\0 =,]|-[IoL])/build/", command) is not None or (
        program == b"ninja" and any(word.startswith(b"ninfer") for word in words[1:])
    )


def builds_running():
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if is_build(path.read_bytes()):
                return True
        except OSError:
            continue
    return False


@contextmanager
def timed_run(parts, stop_at=None):
    """Keep NInfer builds off the host while a timed part runs.

    Builders hold the build lock while they wait for TIMED_RUN to disappear, so the lock comes
    first: with the other order, each side would wait for the other. Small compiles do not take
    the lock; those that already run are waited for.
    """
    if not set(parts) & set(TIMED):
        yield
        return
    wait = BUILD_WAIT_S if stop_at is None else min(BUILD_WAIT_S, stop_at - time.time())
    deadline = time.monotonic() + wait
    with BUILD_LOCK.open("a") as lock:
        print(f"Waiting up to {wait / 60:.0f} min for {BUILD_LOCK}", flush=True)
        # flock(1) locks this open file, and queues behind the builders that already wait.
        queued = ["flock", "--wait", str(max(1, int(wait))), str(lock.fileno())]
        if subprocess.run(queued, pass_fds=[lock.fileno()], check=False).returncode:
            raise RuntimeError("a build still holds the build lock; a timed part cannot start")
        with TIMED_RUN.open("x") as stream:
            owner = {"by": NAME, "pid": os.getpid(), "parts": parts, "since": time.ctime()}
            json.dump(owner, stream)
        try:
            while builds_running():
                if time.monotonic() > deadline:
                    raise RuntimeError("a build is still running; a timed part cannot start")
                time.sleep(5)
            yield
        finally:
            shutil.move(TIMED_RUN, ROOT / f"timed-run-{time.strftime('%Y%m%dT%H%M%S')}.json")


def launch(config, parts, stop_at):
    """Run one container; stop it if this process is told to stop."""
    with subprocess.Popen(launch_argv(config, parts, stop_at)) as client:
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
        # A balanced receipt must not start production any more.
        if (ROOT / "complete.json").is_file():
            (ROOT / "complete.json").replace(ROOT / "complete-overruled.json")
        print("The remaining parts and production use the ranked split.")
        finish(ROOT, config)


def host(dry_run, parts, stop_at):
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
            "extra_ab_pairs": {"pairs": EXTRA_PAIRS, "estimate_min": EXTRA_MIN[0]},
            "until": None if stop_at is None else time.ctime(stop_at),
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
            "docker": launch_argv(config, parts, stop_at),
        }
        print(json.dumps(report, indent=2))
        return
    with campaign(config):
        if "private" in parts:
            close.RUNS_DIR.mkdir(exist_ok=True)
        while todo := unfinished(ROOT, parts):
            require_order(ROOT, todo)
            require_time(ROOT, todo[0], stop_at)
            gate.check_production()
            gate.check_memory()
            if not gate.locks_free():
                time.sleep(5)
                continue
            with timed_run(todo, stop_at):
                require_time(ROOT, todo[0], stop_at)
                code = launch(config, todo, stop_at)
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
    # Only the ranked run may set the limit: a faulty balanced run would lower its own.
    batched = summaries[RANKED]["batched"].values()
    own_rows = sum(cell["rows"] for cell in batched)
    own_top1 = sum(cell["top1"] * cell["rows"] for cell in batched) / own_rows
    kl = statistics.fmean(kl for _, kl, _ in distances)
    top1 = statistics.fmean(same for _, _, same in distances)
    limit = min(PARITY_TOP1, own_top1 - PARITY_TOP1_SLACK)
    inspect = []
    if limit - PARITY_TOP1_SLACK <= top1 < limit and kl <= PARITY_KL:
        inspect.append(
            f"top-1 agreement {top1:.3f} is just below the limit {limit:.3f} while the KL is low; "
            "a sound split can miss it by chance"
        )
    if kl > PARITY_KL_INSPECT:
        inspect.append(f"mean KL {kl:.4f} is above {PARITY_KL_INSPECT}, twice that of batching")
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
        "inspect": inspect,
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
    atomic_json(output / "parity-verdict.json", verdict)
    for note in verdict["inspect"]:
        print(f"INSPECT the logits: {note}", flush=True)
    if not verdict["ok"]:
        raise RuntimeError(
            f"the splits' logits differ by more than the limits; the logits stay in {output}"
        )
    for path in logits.values():
        path.unlink()
    return {"status": "pass", **verdict, "placement": owners, "p5": summaries}


def snapshot_digest(directory):
    """The placement digest of a server's startup route snapshot."""
    (snapshot,) = directory.glob("routes.json.*/routes-000000-*.json")
    return json.loads(snapshot.read_text())["static_placement_digest"]


def wants_extra_pairs(report):
    """Whether more pairs could settle an A/B that is inconclusive at C4 with a positive estimate."""
    widths = {name: report["widths"][name] for name in report["verdict"]["unmet"]}
    return (
        "C4" in widths
        and widths["C4"]["full_width_tok_s"]["delta_pct"] > 0
        and all(
            entry["full_width_tok_s"]["delta_pct"] > entry["lower_bound_must_exceed_pct"]
            for entry in widths.values()
        )
    )


def extra_pairs_fit(stop_at):
    """Whether the extra pairs and then every part that needs the split fit before the stop time."""
    later = sum(PARTS[part][1] for part in DEFAULT_PARTS if part not in SPLIT_PARTS)
    return stop_at is None or stop_at - time.time() >= 60 * (EXTRA_MIN[1] + later)


def compared_pairs(root, output, config, deadline, stop_at):
    value = balance.ab_part(root, output, config, deadline)
    if not wants_extra_pairs(value):
        return value | {"extra_pairs": "not needed"}
    if not extra_pairs_fit(stop_at):
        print("No time for extra pairs before --until: ranked stays", flush=True)
        return value | {"extra_pairs": "no time"}
    print(f"Inconclusive at C4 with a positive estimate: {EXTRA_PAIRS} more pairs", flush=True)
    balance.PAIRS = BASE_PAIRS + EXTRA_PAIRS
    try:
        limit = time.monotonic() + 60 * EXTRA_MIN[1]
        return balance.ab_part(root, output, config, limit) | {"extra_pairs": "run"}
    except TimeoutError as error:
        print(f"The extra pairs did not finish ({error}): ranked stays", flush=True)
        return value | {"extra_pairs": "unfinished"}
    finally:
        balance.PAIRS = BASE_PAIRS


def ab_part(root, output, config, deadline):
    value = compared_pairs(root, output, config, deadline, config.get("stop_at"))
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


def close_part(_root, output, config, deadline):
    """Force closes until each protocol released a call; what the model chose never fails the part."""
    results, missing = [], None
    for attempt in range(CLOSE_ATTEMPTS):
        # A repetition starts another server and takes about a minute and a half.
        if attempt and gate.remaining(deadline) < 3 * 60:
            break
        directory = output / f"close-{attempt}"
        result, failed = close.close_part(directory, config, deadline, attempt)
        atomic_json(directory / "results.json", result | {"problems": failed})
        if failed:
            raise RuntimeError(f"forced-close check failed ({'; '.join(failed)}); see {directory}")
        results.append(result | {"placement_digest": snapshot_digest(directory)})
        now = set(result["not_exercised"])
        missing = now if missing is None else missing & now
        if not missing:
            break
    digests = {result["placement_digest"] for result in results}
    if len(digests) != 1:
        raise RuntimeError(f"the placement changed between servers: {sorted(digests)}")
    if missing:
        print(f"NOT EXERCISED in {len(results)} runs: {'; '.join(sorted(missing))}", flush=True)
    return {
        "status": "pass",
        "placement_digest": digests.pop(),
        "not_exercised": sorted(missing),
        "runs": results,
    }


def private_part(_root, output, config, deadline):
    """Draw the recorded prompts. Replies and logs stay private; the receipt holds only counts."""
    if gate.digest(Path("/private-cases", close.PRIVATE_CASES)) != config["close_cases_sha256"]:
        raise RuntimeError("the recorded close cases changed")
    previous = os.umask(0o077)
    try:
        result, failed = close.private_part(output, config, deadline, False)
    finally:
        os.umask(previous)
    if failed:
        raise RuntimeError(f"recorded prompts broke the close rule ({'; '.join(failed)})")
    return {"status": "pass", **result}


def log_lines(tag, count):
    """Synthetic station records: every line differs, and none reads like a needle."""
    draw = random.Random(tag)
    stations = ("Alder", "Birch", "Cedar", "Dogwood", "Elm", "Fir", "Gorse", "Hazel")
    states = ("normal", "under review", "cleaned", "rising slowly", "falling slowly")
    return [
        f"Record {i}: station {draw.choice(stations)} reports level {draw.randrange(100, 999)}, "
        f"flow {draw.randrange(10, 99)} and status {draw.choice(states)}."
        for i in range(count)
    ]


def long_messages(tag, lines):
    """One user turn: records with the needles among them, then the question."""
    text = log_lines(tag, lines)
    for depot, phrase, place in reversed(NEEDLES):
        at = int(place * lines)
        text.insert(at, f"Note: the access phrase of depot {depot} is {phrase}.")
    depots = ", ".join(depot for depot, _, _ in NEEDLES)
    question = f"Give the access phrase of each of these depots, one per line: {depots}."
    return [{"role": "user", "content": "\n".join([*text, "", question])}]


def count_tokens(messages, deadline):
    path = "/v1/messages/count_tokens"
    body = {"model": "deepseek", "messages": messages, "thinking": {"type": "disabled"}}
    with connection(path, deadline) as conn:
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"{path}: HTTP {response.status}: {response.read(512)!r}")
            return json.load(response)["input_tokens"]


def chat(messages, tokens, deadline):
    """Stream one greedy reply without thinking; return its text, usage and timing."""
    path = "/v1/chat/completions"
    body = {
        "model": "deepseek",
        "messages": messages,
        "enable_thinking": False,
        "temperature": 0,
        "max_tokens": tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    text, arrivals, usage, finish = "", [], None, None
    started = time.monotonic()
    with connection(path, deadline) as conn:
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                return {"status": response.status, "error": json.load(response)["error"]}
            while line := response.readline():
                if line.rstrip() == b"data: [DONE]":
                    break
                if not line.startswith(b"data: "):
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError(f"stream error: {event['error']}")
                usage = event.get("usage") or usage
                for choice in event["choices"]:
                    finish = choice.get("finish_reason") or finish
                    if content := (choice.get("delta") or {}).get("content"):
                        text += content
                        arrivals.append(time.monotonic())
            else:
                raise RuntimeError("missing [DONE]")
    if not usage or not arrivals:
        raise RuntimeError("a reply ended without usage or text")
    gaps = [b - a for a, b in pairwise(arrivals)]
    return {
        "status": 200,
        "text": text,
        "finish": finish,
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "ttft_s": arrivals[0] - started,
        "total_s": time.monotonic() - started,
        "max_gap_s": max(gaps, default=0.0),
    }


def longctx_problems(long, over, follow, shorts):
    """What the long-context replies got wrong. Waiting times are reported, not judged."""
    problems = []
    if not LONG_RANGE[0] <= long["prompt_tokens"] <= LONG_RANGE[1]:
        problems.append(f"the long prompt has {long['prompt_tokens']} tokens")
    lost = [depot for depot, phrase, _ in NEEDLES if phrase not in long["text"]]
    if lost:
        problems.append(f"needles not found: {', '.join(lost)}")
    error = over.get("error") or {}
    if (over["status"], error.get("code")) != (400, "context_length_exceeded"):
        problems.append(f"the oversized prompt got {over['status']} {error.get('code')}")
    elif f"max_context {MAX_CONTEXT}" not in error["message"]:
        problems.append(f"the error names another limit: {error['message']}")
    # The next turn resumes at the turn checkpoint or later: all but the prompt's last token.
    if follow["cached_tokens"] < long["prompt_tokens"] - 1:
        problems.append(f"the next turn reused only {follow['cached_tokens']} tokens")
    if NEEDLES[1][1] not in follow["text"]:
        problems.append("the next turn lost the middle needle")
    if any(short["finish"] != "stop" for short in shorts):
        problems.append("a short request did not end by itself")
    if not any(short["during_prefill"] for short in shorts):
        problems.append("no short request arrived during the long prefill")
    return problems


def longctx_part(_root, output, config, deadline):
    """Read a prompt near the limit while short requests arrive, then reuse it from the cache."""
    directory = output / "longctx"
    with loops.server(directory, config, "plain", deadline):
        # The records differ only in their numbers, so tokens grow linearly with the lines.
        limit = min(deadline, time.monotonic() + 60)
        small = count_tokens(long_messages("long", 2000), limit)
        per_line = (count_tokens(long_messages("long", 12000), limit) - small) / 10000
        lines = 2000 + round((LONG_TOKENS - small) / per_line)
        messages = long_messages("long", lines)
        print(f"{lines} lines, {per_line:.2f} tokens each", flush=True)
        limit = min(deadline - 20, time.monotonic() + 5 * 60)
        first_token = threading.Event()

        def short(delay):
            if first_token.wait(delay):
                return None
            started = time.monotonic()
            ask = [{"role": "user", "content": f"In one sentence, what is {delay} plus 3?"}]
            return chat(ask, 60, limit) | {"arrived_s": delay, "started": started}

        with ThreadPoolExecutor(len(SHORT_STARTS)) as pool:
            tasks = [pool.submit(short, delay) for delay in SHORT_STARTS]
            began = time.monotonic()
            try:
                long = chat(messages, 120, limit)
            finally:
                first_token.set()
            shorts = [reply for task in tasks if (reply := task.result())]
        if long["status"] != 200:
            raise RuntimeError(f"the long prompt was rejected: {long['error']}")
        for reply in shorts:
            reply["during_prefill"] = reply.pop("started") < began + long["ttft_s"]
        over_lines = lines + round((LONG_OVER - long["prompt_tokens"]) / per_line)
        over = chat(long_messages("over", over_lines), 8, limit)
        turns = [
            *messages,
            {"role": "assistant", "content": long["text"]},
            {"role": "user", "content": f"Repeat only the phrase of depot {NEEDLES[1][0]}."},
        ]
        follow = chat(turns, 40, min(deadline - 15, time.monotonic() + 60))
        get("/health", min(deadline, time.monotonic() + 5))
    result = {
        "prefill_tok_s": long["prompt_tokens"] / long["ttft_s"],
        "long": long,
        "short": shorts,
        "over_limit": over,
        "next_turn": follow,
    }
    atomic_json(directory / "results.json", result)
    print(
        f"long prompt: {long['prompt_tokens']} tokens, first token after {long['ttft_s']:.0f} s; "
        f"next turn reused {follow['cached_tokens']} and answered after {follow['ttft_s']:.1f} s"
    )
    for reply in shorts:
        print(
            f"short request at {reply['arrived_s']} s: first token after {reply['ttft_s']:.1f} s, "
            f"longest gap {reply['max_gap_s']:.1f} s",
            flush=True,
        )
    if problems := longctx_problems(long, over, follow, shorts):
        raise RuntimeError(f"long-context check failed ({'; '.join(problems)}); see {directory}")
    return {"status": "pass", "placement_digest": snapshot_digest(directory), **result}


RUN = {
    "parity": parity_part,
    "timing": balance.timing_part,
    "ab": ab_part,
    "engine": engine_part,
    "recovery": gate.recovery_gate,
    "loops": loops_part,
    "close": close_part,
    "c16": gate.c16_gate,
    "longctx": longctx_part,
    "private": private_part,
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


def worker(parts, stop_at=None, root=Path("/ab")):
    started = time.monotonic()
    deadline = started + cap_seconds(parts) - 30
    if stop_at is not None:
        # Leave time to stop the server before the container's own limit.
        deadline = min(deadline, started + stop_at - time.time() - 30)
    os.umask(0o022)
    require_locks()
    gate.check_memory()
    config = json.loads((root / "plan.json").read_text())
    verify_inputs(config)
    for part in parts:
        require_time(root, part, stop_at)
        place, settings = part_root(root, part), config | {"stop_at": stop_at}
        if place is None:
            raise RuntimeError(f"{part} needs a selected split")
        if part not in SPLIT_PARTS:
            place.mkdir(exist_ok=True)
            settings |= {"argv": [*config["argv"], "--expert-pair-split", place.name]}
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
        help="run or resume one part as its own step (repeatable; default: all but private)",
    )
    parser.add_argument(
        "--until",
        metavar="HH:MM",
        help="start no part that needs longer than this local time allows, and stop there",
    )
    parser.add_argument("--stop-at", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    parts = [part for part in PARTS if part in (args.only or DEFAULT_PARTS)]

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    if args.worker:
        worker(parts, args.stop_at)
        return
    try:
        if args.keep_ranked:
            keep_ranked()
        else:
            host(args.dry_run, parts, parse_until(args.until) if args.until else None)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"DeepSeek candidate gate: {error}\n")


if __name__ == "__main__":
    main()
