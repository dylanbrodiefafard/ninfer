#!/usr/bin/env python3
"""Qualify one new 1214 expert pack against 03u4n on the build deepseek-1214-anon-mailbox.

Both packs run on the same build in the same session. Parts, in running order:
  correct  whole-model logits in three placements, one with every record moved to another card, then
           the Engine tests
  startup  16 lanes with each draft setting: start-up, memory, graph residency
  speed    restart pairs of the two packs at C1, C4, C6 and C8, and long prompts
  coding   reference scoring of recorded coding turns, every plane read from the pack
  leaks    more seeds of the decisions that leaked or looped before
  replies  thinking off (hosted holdout set) and the water-cannon request
  turns    twelve recorded agent decisions with new seeds: tool calls, leaks, loops, broken calls
  longctx  a needle test near the 409,600-token limit
  server   loop recovery, short loops and forced closes of this build
  starts   reference scoring of first turns with thinking off, and of turn control
  speed-2 to speed-4  two more restart pairs each: about +/-3% with all, instead of +/-6%

`correct`, `startup`, `longctx` and `server` must pass. The others are measured: --report shows them
beside 03u4n with 95% intervals, and the owner decides. Coding clearly worse than 03u4n is reported as
STOP. start-deepseek-1214.sh starts the pack only from the receipt complete.json, with the split and pins
that ran here. The receipt needs every part but speed-2 to speed-4, the codec gate, and the passes in
BUILD_CHECKS of deepseek_helper_check.py and deepseek_message_checkpoint_check.py on this very server. When the owner decides to start without a
measured part, --finish --without PART --reason TEXT names it in the receipt.

An evening runs both packs with one command: --pack ID --backup ID --execute --play-from HH:MM. From then
on people play on this host and may use every CPU, so no timed part starts that would run into it. --play-over,
given as a command of its own at any moment, says that they have stopped: the timed parts that are left come
next. --play-on takes it back, or says that people play again; with --play-from since when. If nobody says
anything, the timed parts run from --speed-latest on. --report decides on the quiet pairs alone and shows
the others apart. The evening also runs the codec gate of this build (seal it first: deepseek_codec_gate.py
--build deepseek-1214-anon-mailbox --seal); without its pass there is no receipt. The codec gate sealed in
the worktree deepseek-1214-release-mailbox runs only from there: finish all its parts, `margin` too, before
an evening from another worktree.

What a finished campaign of the same pack on deepseek-1214-c4-v9k measured is taken over where it holds for
this build too, if both campaigns have the same files, settings and helper scripts. `coding` and `starts`
score the pack's own bytes without the server. `leaks`, `turns` and `replies` are taken over only from a
build that splits prompts in the same way, which c4-v9k does not, and need the part `program` of the codec
gates of both builds: it shows that this build computes the base build's logits bit for bit. Speed,
start-up, memory, long contexts, loop recovery and the correctness of the pack run on this build.

--backup ID seals a second pack for the same session. The first pack's scoring runs score it too. When
it runs, it takes over what the first pack's campaign finished on the same build and settings: those
scores, 03u4n's replies, and `server`, which tests the program and not the pack. The rest is its own:
every other blocking part, speed pairs of its own beside 03u4n, and its own replies.

Steps end early only when their output is silent for the stall time, or at a backstop of about three
times the estimate. A repeated command skips finished steps. No part starts while production is up, and
with --until none that is estimated to end later; a part that has started is never cut off for it. The
parts that can block the pack run first. The extra speed pairs run last, whenever they fit: never decide
on them by the first result.

usage: deepseek_pack_gate.py --pack ID [--backup ID] [--split S] [--pins P] --seal          CPU, hashes the build
       deepseek_pack_gate.py --pack ID --dry-run | --execute [--only PART]... [--until HH:MM]
       deepseek_pack_gate.py --pack ID --backup ID --execute --play-from HH:MM [--speed-latest HH:MM]
       deepseek_pack_gate.py --play-over | --play-on [--play-from HH:MM]
       deepseek_pack_gate.py --pack ID --report | --finish [--without PART]... [--reason TEXT]
The water-cannon story is a test only: never fit a pack to it.
"""

import argparse
import fcntl
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path

import deepseek_balance_gate as balance
import deepseek_candidate_gate as cand
import deepseek_codec_gate as codec
import deepseek_main_gate as gate
from deepseek_codec_gate import Limit
from deepseek_main_lineage import verify as verify_lineage
from engram_ab_worker import atomic_json, connection

BUILD = Path("/build/deepseek-1214-anon-mailbox")
RUNS = gate.CHECKOUT / f"out/tmp-prod/{BUILD.name}-packs"
# The build whose campaigns take_earlier() reads.
EARLIER_BUILD = "deepseek-1214-c4-v9k"
EARLIER_RUNS = gate.CHECKOUT / "out/tmp-prod/deepseek-pack-gate"
PACKS = gate.CHECKOUT / "models/deepseek-1214-packs"
NAME = "ninfer-deepseek-pack-gate"
PINS = ("auto", "none")
# The server's default --expert-helper-margin, MiB. pack.py marks a pack that needs a smaller one.
DEFAULT_MARGIN = 512
MARGIN_BUILDS = ("deepseek-1214-c4-v9k", "deepseek-1214-anon-mailbox")
BINARIES = (gate.SERVER, gate.ENGINE_TEST, codec.P5)
PRIVATE = Path("/home/battlefront/ai/deepseek-1214-calib/private")
# Replies to recorded requests, by pack, of this build's campaigns and of the earlier build's.
REPLIES = PRIVATE / f"pack-gate-{BUILD.name}"
EARLIER_REPLIES = PRIVATE / "pack-gate"
CONTEXTS = PRIVATE / "multictx-20261219T2350Z"
HOLDOUT = PRIVATE / "hosted-off-set-20261221"
CASE = gate.CHECKOUT / "out/sol/quality-cases"
C4 = Path(__file__).resolve().parents[1] / "tmp-vw"
SCORES = PRIVATE / "c4x-20261221"
# deliberation and repetition rules of the 4b leak gate, and their Python packages
SCORER_PATH = (
    gate.CHECKOUT / "out/worktrees/deepseek-1214-turnctl",
    C4 / "multictx",
    C4,
    gate.CHECKOUT
    / "out/worktrees/deepseek-1214-measure/out/tmp-measure/.venv/lib/python3.11/site-packages",
)
ARMS = ("03u4n", "new")
BASELINE = "/packs/03u4n.ninfer"
CANDIDATE = "/packs/new.ninfer"
# The file of --expert-placement-counts, in the container.
COUNTS = "/packs/placement-counts.txt"
P5_LANES = codec.LANES
# deepseek-main-next's six pairs gave about +/-4% at C4: four give about +/-6%, ten about +/-3%.
SPEED_PAIRS = 4
# These run whenever they fit before --until, whatever the first pairs showed: pairs added only after an
# unclear result would make the 95% interval too narrow.
EXTRA_SPEED = {"speed-2": (4, 5), "speed-3": (6, 7), "speed-4": (8, 9)}
PLANNED_PAIRS = SPEED_PAIRS + sum(map(len, EXTRA_SPEED.values()))
SPEED_PAIR_MINUTES = 9.5
SEEDS_PER_BLOCK = 5
TURN_BLOCKS = 2
# ctxa is the request of the 4b leak screen; the panels are its recorded loops.
LEAK_SEEDS = {"ctxa": 48, "panel0": 8, "panel1": 8, "panel2": 8}
# Disjoint from the seeds of the earlier screens, 875 << 24 and 876 << 24.
FIRST_SEED = {"turns": 877 << 24, "leaks": 878 << 24}
REPLY_TOKENS = 12288
REPLY_LANES = 8
WATER_DRAWS = 24
HOLDOUT_SAMPLES = 2


def in_order(name, limit):
    """The two arms of every block, in ABBA order."""
    order = [arm for block in range(TURN_BLOCKS) for arm in ARMS[:: 1 if block % 2 == 0 else -1]]
    return {f"{name}-{index}-{arm}": limit for index, arm in enumerate(order)}


SPEED_PAIR = Limit(SPEED_PAIR_MINUTES, 4, 30)
# Minutes. Silence is long only where a program prints nothing: P5 while it loads, Engine tests, and
# the scoring runs, which watch their own log.
STEPS = {
    "correct": {
        # It prints nothing while it reads and compares 82 GB, and has not been timed.
        "resident": Limit(5, 15, 20),
        "p5-served": Limit(3, 6, 10),
        "p5-swapped": Limit(3, 6, 10),
        "p5-third": Limit(3, 6, 10),
        "engine-replay": Limit(7, 8, 21),
        "engine-profile": Limit(6, 8, 18),
    },
    "startup": {"c16": Limit(9, 4, 27)},
    "speed": {f"pair-{pair}": SPEED_PAIR for pair in range(SPEED_PAIRS)},
    # A reply prints only when it is complete; the longest silence so far was 219 s.
    "turns": in_order("turns", Limit(16, 12, 48)),
    "leaks": in_order("leaks", Limit(10, 12, 30)),
    "replies": {f"replies-{arm}": Limit(13, 12, 40) for arm in ARMS},
    "longctx": {"longctx": Limit(6, 5, 18)},
    "server": {
        "recovery": Limit(6, 8, 18),
        "loops": Limit(5, 5, 15),
        "close": Limit(4, 5, 12),
    },
} | {part: {f"pair-{pair}": SPEED_PAIR for pair in pairs} for part, pairs in EXTRA_SPEED.items()}
# Reference scoring runs on the host through c4x/run.sh, which has its own container, locks, stall
# watch and resume. Minutes for two arms at the rate of 2026-12-21.
SCORING = {"coding": (("coding",), 40), "starts": (("start", "turns"), 80)}
REQUIRED = ("correct", "startup", "speed", "longctx", "server", "coding", "leaks", "replies", "turns",
            "starts")  # fmt: skip
PARTS = (*REQUIRED, *EXTRA_SPEED)
REPLY_PARTS = ("leaks", "turns", "replies")
# What two builds' plans of a pack must share before one takes over measurements of the other, and
# the scripts that may differ: each names its build.
EARLIER_SAME = ("artifact_sha256", "expert_list_sha256", "inventory", "expert_pair_split",
                "expert_primary_pins", "helper_margin_mib", "baseline_split", "engram_sha256", "image",
                "max_context", "contexts_sha256", "case_sha256")  # fmt: skip
# How many system prompts the RAM tier keeps decides what is computed again, not any reply.
EARLIER_IGNORED = "--kv-ram-system-prompts"
# The container limits of start-deepseek-1214.sh: with equal values the kernel may not swap. `correct` also
# runs programs that read the whole pack back, which a server never does.
MEMORY_LIMIT = ("--memory", "64g", "--memory-swap", "64g")
LIMITED_PARTS = tuple(part for part in STEPS if part != "correct")
PORTED_SCRIPTS = ("deepseek_pack_gate.py", "deepseek_codec_gate.py", "deepseek_main_lineage.py",
                  "start-deepseek-1214.sh")  # fmt: skip
# The parts of a plan that decide the replies.
REPLY_SOURCE = ("release_sha256", "artifact_sha256", "argv", "contexts_sha256", "case_sha256")
BLOCKING = ("correct", "startup", "longctx", "server")
VERIFY_MINUTES = (1, 5)
TIMED = ("speed", *EXTRA_SPEED)
# What the container leaves of `correct`, and its P5 runs whose logits judge() compares.
CORRECT_RUNS = "correct-runs.json"
P5_RUNS = ("p5-served", "p5-swapped", "p5-third")
# Both packs of an evening: (whether it is the backup, part). The first entry that may run is next, so the
# timed parts stand before everything that can wait for them. None runs before its pack's `correct`.
EVENING = (
    (False, "correct"),
    *((False, part) for part in ("speed", "speed-2")),
    ("codec", "served"),
    (True, "speed"),
    *((False, part) for part in ("speed-3", "speed-4")),
    *((True, part) for part in EXTRA_SPEED),
    *((False, part) for part in ("startup", "longctx", "server")),
    *(("codec", part) for part in ("primary", "program")),
    *((True, part) for part in ("correct", "startup", "longctx", "server")),
    *((False, part) for part in ("coding", "leaks", "replies", "turns", "starts")),
    *((True, part) for part in ("coding", "leaks", "replies", "turns", "starts")),
)
# The codec gate of this very build. Its race check is not repeated: the one of the build whose kernels
# tested_kernels() requires counts.
CODEC_PARTS = tuple(part for owner, part in EVENING if owner == "codec")
CODEC_MINUTES = {
    part: codec.minutes(part)[0] for part in CODEC_PARTS
}  # Before STEPS is replaced below.
CODEC_ROOT = codec.results_root(BUILD.name)
# The receipts of deepseek_helper_check.py and deepseek_message_checkpoint_check.py that a release needs. Each
# names the server it ran with. A build without one of the branch's changes needs a shorter list.
HELPER_PARTS = ("kernels", "op", "sanitizer", "disk", "feeder", "ahead", "engine", "decode", "failed",
                "recheck", "tiers", "replay", "mailbox", "mailbox-speed")  # fmt: skip
MESSAGES = Path(f"{codec.HELPER_CHECK}-messages")
BUILD_CHECKS = {part: codec.HELPER_CHECK / f"{part}.json" for part in HELPER_PARTS} | {
    "message check program": MESSAGES / "program/result.json"
}
# `mailbox-speed` must have run, but judges nothing: the owner reads its changes.
# Measured or unused in production: reported, but no condition.
OPTIONAL_CHECKS = {part: codec.HELPER_CHECK / f"{part}.json" for part in ("load", "full")} | {
    "message check served": MESSAGES / "served/result.json"
}
PLAY = RUNS / "play.json"
FAILED = gate.CHECKOUT / "out/tmp-prod/evening-FAILED"  # A line for each failed part, at once.
PACK_PARTS = tuple(part for part in PARTS if part in STEPS)

# These modules read their settings from their own globals.
codec.STEPS = STEPS
balance.BUILD, balance.NAME = BUILD, NAME
balance.CELLS = [*balance.CELLS, gate.Cell("code", 12, 1, 288, 128)]
balance.WIDTHS = (*balance.WIDTHS, 12)
balance.LOWER_BOUND_PCT = balance.LOWER_BOUND_PCT | {12: 0}
# Two-sided 95% Student t quantiles by degrees of freedom.
gate.T95 |= {3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
balance.ENTRY = gate.ENTRY.replace("deepseek_main_gate.py", Path(__file__).name)


def minutes(part):
    if part in SCORING:
        return SCORING[part][1], 3 * SCORING[part][1]
    limits = STEPS[part].values()
    return (
        VERIFY_MINUTES[0] + sum(limit.estimate for limit in limits),
        VERIFY_MINUTES[1] + sum(limit.cap for limit in limits),
    )


balance.PARTS = {part: minutes(part) for part in PACK_PARTS}


def gate_sources():
    here = Path(__file__).resolve().parent
    names = {*cand.gate_sources(), "deepseek_codec_gate.py", Path(__file__).name}
    return {name: gate.digest(here / name) for name in sorted(names)}


def case_sources():
    names = ("news_local.py", "news_classify.py", "news_holdout.py", "news-attribution-20261221.json",
             "holdout-rendered-tokens.json")  # fmt: skip
    return {name: gate.digest(CASE / name) for name in names}


def pack_file(pack):
    return next(
        path
        for path in (PACKS / pack / "superset.ninfer", PACKS / pack / "step2/superset.ninfer")
        if path.is_file()
    )


def verified_pack(path, pins):
    """The checksum that pack.py verify gave this exact file, built for these pins."""
    verified = json.loads(path.with_name("verified.json").read_text())
    receipt = json.loads(path.with_name("receipt.json").read_text())
    now = path.stat()
    # The change time shows a rewrite that restored the modification time.
    if verified["artifact"][1:] != [now.st_ino, now.st_size, now.st_mtime_ns, now.st_ctime_ns]:
        raise RuntimeError(f"{path} changed after pack.py verify")
    if receipt["list_sha256"] != verified["list_sha256"]:
        raise RuntimeError("the pack's receipt and its verification name different expert lists")
    if receipt["primary_pins"] == "none" and pins != "none":
        raise RuntimeError("the pack was built for released pins; use --pins none")
    return verified["sha256"], receipt["list_sha256"], receipt["inventory"]


def settings(argv, artifact, split, pins, margin=DEFAULT_MARGIN, counts=None):
    """The served command for one pack. Only the artifact, the split, the pins, the margin and the
    placement counts differ.
    The context limit and the system-prompt entries are start-deepseek-1214.sh's, not the served ones."""
    argv = [str(BUILD / gate.SERVER), artifact, *argv[2:]]
    argv[argv.index("--max-context") + 1] = str(cand.MAX_CONTEXT)
    argv[argv.index("--kv-ram-system-prompts") + 1] = "48"
    argv += ["--expert-pair-split", split]
    if pins != "auto":
        argv += ["--expert-primary-pins", pins]
    return argv + margin_option(margin) + counts_option(counts)


def margin_option(margin):
    return [] if margin == DEFAULT_MARGIN else ["--expert-helper-margin", str(margin)]


def counts_value(counts):
    """The option's value: the server itself refuses other contents and another pack's experts."""
    return f"{counts['sha256']}:{COUNTS}"


def counts_option(counts):
    return ["--expert-placement-counts", counts_value(counts)] if counts else []


def pinned_codecs(pins):
    """The codecs whose records these pins keep on the 5090, from the codec table of the build."""
    if pins == "none":
        return []
    header = BUILD / "source/include/ninfer/ops/iq_expert_record.h"
    table = gate.run("docker", "exec", gate.BUILDER, "cat", str(header))
    rows = re.findall(r'\{"(\w+)", \d+, \d+, (?:true|false), (true|false)\}', table)
    codecs = dict(rows)
    if set(codecs) != set(codec.BLOCK_BYTES):
        raise RuntimeError(f"unexpected codec table in {header}")
    if codecs["mxb3"] != "true":
        raise RuntimeError("this build keeps MXB3 on the 5090 by default; build a newer revision")
    return [slug for slug, default in rows if default == "false"]


def tested_build():
    """Require that the codec gate sealed exactly these programs and that their kernels were tested."""
    plan = CODEC_ROOT / "plan.json"
    if not plan.is_file():
        raise RuntimeError(f"no {plan}: seal the codec gate first")
    config = json.loads(plan.read_text())
    sealed = config["binaries"]["codec"]
    paths = [str(BUILD / name) for name in sealed]
    now = gate.run("docker", "exec", gate.BUILDER, "sha256sum", *paths).split()[::2]
    if now != list(sealed.values()):
        raise RuntimeError(f"{BUILD} changed after the codec gate sealed it")
    if config["rocr_driver_memory"] != codec.ROCR_DRIVER_MEMORY:
        raise RuntimeError("the codec gate was sealed with the other ROCr setting: seal it again")
    if not (CODEC_ROOT / "racecheck.json").is_file():
        raise RuntimeError(f"no racecheck.json in {CODEC_ROOT}: these kernels passed no race check")
    codec.require_helper_check(config)


def counted_experts(text):
    """The (layer, source ID) of every line of a placement counts file."""
    keys = [line.split()[0] for line in text.splitlines() if line and not line.startswith("#")]
    experts = {tuple(map(int, key.split(":"))) for key in keys}
    if len(experts) != len(keys):
        raise RuntimeError("the placement counts name an expert twice")
    return experts


def seal(pack, split, pins, baseline_split, allow_rollback=False, counts=None):
    checks = json.loads(gate.MANIFEST.read_text())
    argv = checks["server_argv"]
    if checks["pack"] != gate.PACK or argv[1] != checks["artifact_path"]:
        raise RuntimeError("unexpected production manifest")
    if {"--expert-pair-split", "--expert-primary-pins", "--expert-placement-counts"} & set(argv):
        raise RuntimeError("the production command already sets the split, the pins or the counts")
    path = pack_file(pack)
    digest, expert_list, inventory = verified_pack(path, pins)
    if inventory == "shared" and pins != "auto":
        # The Engine tests load this pack's cal1 profile too, which accepts no pins.
        raise RuntimeError("a pack with cal1's planes needs --pins auto")
    identity = gate.run(
        "docker", "exec", gate.BUILDER, "cat", str(BUILD / "source-revision")
    ).split()
    if len(identity) != 2:
        raise RuntimeError(f"{BUILD}/source-revision needs the commit and the server's SHA-256")
    revision, server = identity
    revision = verify_lineage(str(gate.CHECKOUT), gate.INCIDENTS, revision, allow_rollback)
    hashes = gate.run(
        *("docker", "exec", gate.BUILDER, "sha256sum"),
        *(str(BUILD / name) for name in BINARIES),
    ).split()[::2]
    if hashes[0] != server:
        raise RuntimeError("the build's server is not the one it published")
    tested_build()
    pinned = pinned_codecs(pins)
    receipt = json.loads(path.with_name("receipt.json").read_text())
    layers = receipt["layers"]
    if "vq4b6_planes" not in receipt:
        raise RuntimeError("an older checkout assembled this pack: assemble and verify it again")
    print(f"{pack}: VQ4B6 planes {receipt['vq4b6_planes']}")
    margin = receipt.get("helper_margin_mib", DEFAULT_MARGIN)
    if margin != DEFAULT_MARGIN and BUILD.name not in MARGIN_BUILDS:
        raise RuntimeError(
            f"{pack} needs --expert-helper-margin {margin}, which {BUILD.name} lacks"
        )
    if "vq4b6" in pinned and any(
        "vq4b6" in record["new"] for layer in layers for record in layer["records"].values()
    ):
        raise RuntimeError("this build keeps VQ4B6 on the 5090, where the pack does not fit")
    if counts is not None:
        experts = {(layer["layer"], int(source)) for layer in layers for source in layer["records"]}
        if counted_experts(counts.read_text()) != experts:
            raise RuntimeError(f"{counts} does not count exactly the experts of {pack}")
        counts = {"path": str(counts), "sha256": gate.digest(counts)}
    files = {
        "03u4n": (gate.CHECKOUT / argv[1][1:], checks["artifact_sha256"]),
        "new": (path, digest),
        "engram": (Path("/home/battlefront" + checks["engram_path"]), checks["engram_sha256"]),
    }
    # pack.py verify hashed the pack, and the codec gates production's files. Others are hashed again.
    hashed = [[digest, codec.stamp(path)]]
    known = json.loads((CODEC_ROOT / "plan.json").read_text())["files"].values()
    hashed += [[value["sha256"], value["stamp"]] for value in known]
    return {
        "version": 1,
        "pack": pack,
        "expert_list_sha256": expert_list,
        "inventory": inventory,
        "expert_pair_split": split,
        "expert_primary_pins": pins,
        "helper_margin_mib": margin,
        "placement_counts": counts,
        "pinned_codecs": pinned,
        "baseline_split": baseline_split,
        "source_revision": revision,
        "release_sha256": server,
        "binaries": dict(zip(BINARIES, hashes, strict=True)),
        "artifact_sha256": digest,
        "engram_sha256": checks["engram_sha256"],
        "image": checks["image_id"],
        "rocr_driver_memory": codec.ROCR_DRIVER_MEMORY,
        "engram": checks["engram_path"],
        "max_context": cand.MAX_CONTEXT,
        "argv": {
            "03u4n": settings(argv, BASELINE, baseline_split, "auto"),
            "new": settings(argv, CANDIDATE, split, pins, margin, counts),
        },
        "files": {
            name: {
                "path": str(file),
                "sha256": value,
                "stamp": codec.stamp(file),
                "hashed": [value, codec.stamp(file)] in hashed,
            }
            for name, (file, value) in files.items()
        },
        "recovery_cases_sha256": gate.digest(gate.RECOVERY / gate.RECOVERY_CASES),
        "contexts_sha256": gate.digest(CONTEXTS / "manifest.json"),
        "case_sha256": case_sources(),
        "gate_sha256": gate_sources(),
    }


SESSION = ("rocr_driver_memory", "source_revision", "release_sha256", "binaries", "image", "engram_sha256", "max_context",
           "baseline_split", "contexts_sha256", "case_sha256", "gate_sha256")  # fmt: skip


def seal_both(pack, backup, *settings):
    """The plans of two packs that share a session, by pack."""
    first, second = seal(pack, *settings), seal(backup, *settings)
    first["backup"] = {"pack": backup, "path": second["files"]["new"]["path"]}
    return {pack: first, backup: second | {"shared": pack}}


def shared_session(config):
    """The campaign whose finished work a backup pack may take over, or None."""
    if "shared" not in config:
        return None
    root = RUNS / config["shared"]
    plan = root / "plan.json"
    if not plan.is_file():
        return None
    other = json.loads(plan.read_text())
    same = (
        all(other[key] == config[key] for key in SESSION)
        and other["argv"]["03u4n"] == config["argv"]["03u4n"]
        and other["files"]["03u4n"] == config["files"]["03u4n"]
    )
    if not same:
        raise RuntimeError(f"{plan} is another session; its work cannot be shared")
    return root


def take_shared(root, config, part):
    """Take over what the first pack's campaign finished of this part."""
    other = shared_session(config)
    if other is None or (root / f"{part}.json").is_file():
        return
    source = {"from_pack": config["shared"]}
    done = other / f"{part}.json"
    if part == "server" and done.is_file():
        atomic_json(root / f"{part}.json", json.loads(done.read_text()) | source)
    elif part in SCORING and done.is_file():
        value = json.loads(done.read_text())
        if value.get("backup") == config["pack"]:
            taken = {"status": "measured", "readout": value["readout"], "arm": "backup"}
            atomic_json(root / f"{part}.json", taken | source)
    elif part in REPLY_PARTS:
        steps = [f"step-{name}.json" for name in STEPS[part] if name.endswith("-03u4n")]
        marker = root / f"shared-{part}.json"
        own = any((root / step).is_file() for step in steps)
        if not all((other / step).is_file() for step in steps) or (own and not marker.is_file()):
            return
        # The marker comes first: with it, a repeated command completes the copies.
        atomic_json(marker, source)
        for step in steps:
            atomic_json(root / step, json.loads((other / step).read_text()) | source)
    else:
        return
    print(f"{part}: took over the finished work of {config['shared']}", flush=True)


def earlier_campaign(config, part):
    """The same pack's campaign on the earlier build, or None without a comparable one.

    Reference scoring reads the pack without a server, so the placement counts do not matter to it.
    Replies come from the served placement: with other counts they are not comparable.
    """
    root = EARLIER_RUNS / config["pack"]
    if not (root / "plan.json").is_file():
        return None
    other = json.loads((root / "plan.json").read_text())
    differs = [key for key in EARLIER_SAME if other[key] != config[key]]

    def served(argv):
        if part in SCORING and "--expert-placement-counts" in argv:
            at = argv.index("--expert-placement-counts")
            argv = argv[:at] + argv[at + 2 :]
        at = argv.index(EARLIER_IGNORED) if EARLIER_IGNORED in argv else len(argv)
        return argv[1:at] + argv[at + 2 :]  # Without the build's server.

    differs += [
        f"argv {arm}" for arm in ARMS if served(other["argv"][arm]) != served(config["argv"][arm])
    ]
    names = (other["gate_sha256"].keys() | config["gate_sha256"].keys()) - set(PORTED_SCRIPTS)
    differs += [
        name
        for name in sorted(names)
        if other["gate_sha256"].get(name) != config["gate_sha256"].get(name)
    ]
    if differs:
        print(f"nothing is taken over from {root}: other {', '.join(differs)}", flush=True)
        return None
    return root


def splits_at_the_last_message(revision):
    """Whether the server of this commit ends a prompt's prefill at its last message first.

    Such a server computes the few tokens behind the message in a pass of their own, so its logits
    and replies differ from those of a server that prefills the prompt as one append. `program` of
    the codec gate prefills without that split and cannot show the difference.
    """
    source = "src/targets/deepseek_v4_1_flash/impl/engine/engine_program.cpp"
    return "turn_frontier" in gate.run(
        "git", "-C", str(gate.CHECKOUT), "show", f"{revision}:{source}"
    )


def take_earlier(root, config, part):
    """Take over what this pack's campaign on the earlier build measured, where it holds here too."""
    begun = any((root / f"step-{name}.json").is_file() for name in STEPS.get(part, ()))
    if part not in (*SCORING, *REPLY_PARTS) or begun or (root / f"{part}.json").is_file():
        return
    other = earlier_campaign(config, part)
    if other is None or not (other / f"{part}.json").is_file():
        return
    if part in REPLY_PARTS:
        before = json.loads((other / "plan.json").read_text())["source_revision"]
        if splits_at_the_last_message(before) != splits_at_the_last_message(
            config["source_revision"]
        ):
            print(f"{part}: not taken over, {EARLIER_BUILD} splits prompts differently", flush=True)
            return
        if not codec_part_done("program", codec.results_root(EARLIER_BUILD)):
            print(f"{part}: not taken over, {EARLIER_BUILD} has not passed `program`", flush=True)
            return
        if not codec_part_done("program"):
            raise RuntimeError(
                f"run the codec gate's part program first: it decides whether {part} can be taken over"
            )
    done = other / f"{part}.json"
    origin = {"from_build": EARLIER_BUILD, "from_sha256": gate.digest(done)}
    value = json.loads(done.read_text())
    # This campaign cannot vouch for the bytes of the backup that those runs scored too.
    value.pop("backup", None)
    atomic_json(root / f"{part}.json", value | origin)
    print(f"{part}: took over the finished work on {EARLIER_BUILD}", flush=True)


def private_root(config):
    """Replies to recorded requests stay in the private store."""
    return REPLIES / config["pack"]


def claim_replies(config):
    """Bind the pack's private replies to what draws them. Only missing replies are drawn, so those of
    another server or pack would otherwise count as this campaign's."""
    place = private_root(config)
    source = {key: config[key] for key in REPLY_SOURCE}
    record = place / "source.json"
    if record.is_file():
        same = json.loads(record.read_text()) == source
    else:
        same = not place.is_dir() or not any(place.iterdir())
    if not same:
        raise RuntimeError(
            f"{place} has replies of another build or pack; move it within {PRIVATE}"
        )
    place.mkdir(parents=True, exist_ok=True)
    atomic_json(record, source)


def arm_pack(root, config, part, arm):
    """The pack in whose campaign this arm's replies were drawn."""
    marker = root / f"shared-{part}.json"
    return config["shared"] if arm == "03u4n" and marker.is_file() else config["pack"]


def taken_over(root, part):
    """Whether the part's result is the earlier build's."""
    path = root / f"{part}.json"
    return path.is_file() and "from_build" in json.loads(path.read_text())


def reply_source(root, config, part, arm):
    """Where the campaign that drew this arm's replies keeps its results and its private replies."""
    runs, private = RUNS, REPLIES
    if taken_over(root, part):
        runs, private = EARLIER_RUNS, EARLIER_REPLIES
        root = runs / config["pack"]
        config = json.loads((root / "plan.json").read_text())
    pack = arm_pack(root, config, part, arm)
    return runs / pack, private / pack


def arm_replies(root, config, kind, arm):
    part = "replies" if kind == "holdout" else kind
    return reply_source(root, config, part, arm)[1] / kind / arm


def arm_config(config, arm):
    """One arm in the form that the imported gates use: the served command is config["argv"]."""
    return config | {"argv": config["argv"][arm]}


def launch_argv(config, root, part):
    balance.ROOT = root
    base = {"argv": ["", "/unused"], "engram": config["engram"], "image": config["image"]}
    argv = balance.launch_argv(base, [part])

    def bind(host, inside, mode=",readonly"):
        return ["--mount", f"type=bind,src={host},dst={inside}{mode}"]

    unused = bind(gate.CHECKOUT / "unused", "/unused")
    at = argv.index(unused[1]) - 1
    argv[at : at + 2] = [
        *bind(config["files"]["03u4n"]["path"], BASELINE),
        *bind(config["files"]["new"]["path"], CANDIDATE),
    ]
    if config["placement_counts"]:
        argv[at:at] = bind(config["placement_counts"]["path"], COUNTS)
    extra = []
    if part == "correct":
        extra += bind(codec.PANELS, "/panels")
        extra += bind(
            Path(config["files"]["new"]["path"]).with_name("receipt.json"), "/receipt.json"
        )
    if part == "server":
        extra += bind(gate.RECOVERY, gate.PRIVATE, "")
    if part in REPLY_PARTS:
        extra += bind(private_root(config), "/replies", "")
        extra += bind(CONTEXTS, "/contexts")
        extra += [*bind(CASE, "/case"), *bind(HOLDOUT, "/holdout")]
    if part in LIMITED_PARTS:
        extra += MEMORY_LIMIT
    if config["rocr_driver_memory"]:
        # Every program here is of this build.
        for name, value in codec.ROCR_VARIABLES.items():
            extra += ["-e", f"{name}={value}"]
    at = argv.index(config["image"])
    return argv[:at] + extra + argv[at:]


# --- inside the container


def copy_binaries(config):
    if config["gate_sha256"] != gate_sources():
        raise RuntimeError("the gate scripts changed after sealing")
    for source, expected in config["binaries"].items():
        copy = gate.VERIFIED / Path(source).name
        shutil.copyfile(BUILD / source, copy)
        copy.chmod(0o555)
        if gate.digest(copy) != expected:
            raise RuntimeError(f"SHA-256 mismatch: {source}")
    # deepseek_main_gate.py starts its servers under an arm's name.
    os.link(gate.VERIFIED / "ninfer-serve", gate.VERIFIED / "main-ninfer-serve")
    gate.VERIFIED.chmod(0o555)


def check_files(config, root):
    """Compare size, time and inode of the packs and the Engram table with the sealed ones, and hash
    each file once that --seal did not find hashed in exactly this state."""
    inside = {"03u4n": BASELINE, "new": CANDIDATE, "engram": config["engram"]}
    for name, path in inside.items():
        if codec.stamp(path) != config["files"][name]["stamp"]:
            raise RuntimeError(f"{name} changed after sealing")
    receipt = root / "inputs.json"
    if receipt.is_file():
        return
    todo = {name: path for name, path in inside.items() if not config["files"][name]["hashed"]}
    found = {name: config["files"][name]["sha256"] for name in inside.keys() - todo.keys()}
    print(f"Hashing {', '.join(todo) or 'nothing: every file is unchanged'}", flush=True)
    with ThreadPoolExecutor(len(inside)) as pool:
        found |= zip(todo, pool.map(gate.digest, todo.values()), strict=True)
    for name, value in found.items():
        if value != config["files"][name]["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch: {name}")
    atomic_json(receipt, found)


def option(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def run_p5(directory, config, placement, *extra):
    """Run P5 on the new pack; return its exit code, report and placement."""
    report = directory / "report.json"
    argv = [
        gate.VERIFIED / Path(codec.P5).name,
        *("--weights", CANDIDATE, "--engram-tier", config["engram"], "--expert-profile", "decomp"),
        *("--expert-helper-pci", gate.HELPERS[0], "--expert-helper-pci", gate.HELPERS[1]),
        *("--pair-placement", placement),
        *("--prefill-mode", "replay", "--kv-capacity", codec.KV_TOKENS, "--lanes", P5_LANES),
        *("--prompt", cand.P5_PROMPT, "--steps", cand.P5_STEPS, "--speed-rounds", 0),
        *("--expert-primary-pins", config["expert_primary_pins"], "--out", report),
        *margin_option(config["helper_margin_mib"]),
        *counts_option(config["placement_counts"]),
        *extra,
        *(f"/panels/p{lane:02}.json" for lane in range(P5_LANES)),
    ]
    log = directory / "p5.log"
    with gate.workload([str(item) for item in argv], log) as process:
        code = process.wait()
    # P5 returns 2 when batching alone exceeds its route floor, which this pack may do.
    if code not in (0, 2):
        raise RuntimeError(f"P5 failed ({code}): {log}")
    return code, json.loads(report.read_text()), codec.placement(log.read_text())


def resident(directory, config, _root):
    """Read every expert record back from the card that holds it and compare it with the pack."""
    placement = cand.P5_SPLITS[config["expert_pair_split"]]
    code, summary, placed = run_p5(directory, config, placement, "--resident-only")
    if code != 0:
        raise RuntimeError(f"the resident check returned {code}")
    return {"placement": placed, "resident_records": summary["resident_records"]}


def p5(directory, config, placement, *extra):
    """P5's own checks on the new pack: graph against eager, sampling, and its logits to a file."""
    extra += ("--logit-output", directory / "logits.bin")
    extra += ("--expert-map-out", directory / "map.json")
    _, summary, placed = run_p5(directory, config, placement, *extra)
    if problem := cand.p5_problem(summary):
        raise RuntimeError(f"P5: {problem}; see {directory}")
    if summary.get("mixed_inventory") is not True:
        raise RuntimeError("the pack was not loaded as a typed inventory")
    return {"placement": placed, "summary": summary}


def p5_served(directory, config, _root):
    placement = cand.P5_SPLITS[config["expert_pair_split"]]
    return p5(directory, config, placement)


def finished(root, name):
    """The directory and the result of a finished step."""
    value = json.loads((root / f"step-{name}.json").read_text())["result"]
    return root / value["directory"], value


def swapped_map(assignment, receipt, usable, pinned):
    """codec.swapped_map() for all but the pinned records, which stay on the 5090."""
    kept, stays, row = [], [], 0
    layers = []
    for layer in receipt["layers"]:
        records = layer["records"]
        layers.append({"records": {}})
        for source in assignment["source_ids"][row : row + len(records)]:
            codecs = records[str(source)]["new"]
            stays.append(not set(pinned).isdisjoint(codecs))
            if stays[-1]:
                sizes = zip(codec.PLANE_BLOCKS, codecs, strict=True)
                kept.append(
                    sum(
                        blocks * codec.BLOCK_BYTES[name] + codec.TABLE_BYTES.get(name, 0)
                        for blocks, name in sizes
                    )
                )
            else:
                layers[-1]["records"][str(source)] = records[str(source)]
        row += len(records)
    if row != len(assignment["owners"]):
        raise RuntimeError("the receipt and the placement map list different records")
    moving = {
        name: [value for value, stay in zip(assignment[name], stays, strict=True) if not stay]
        for name in ("source_ids", "owners")
    }
    moved = codec.swapped_map(moving, {"layers": layers}, [usable[0] - sum(kept), *usable[1:]])
    owners = iter(moved["owners"])
    return moved | {
        "source_ids": assignment["source_ids"],
        "owners": [0 if stay else next(owners) for stay in stays],
    }


def p5_swapped(directory, config, root):
    """The same tokens with every record that may leave the 5090 on an R9700, and as many the other
    way."""
    source, served = finished(root, "p5-served")
    receipt = json.loads(Path("/receipt.json").read_text())
    # A later start may measure slightly less free memory; the pack leaves little room for more.
    usable = [size - (16 << 20) for size in served["placement"]["usable_bytes"]]
    assignment = json.loads((source / "map.json").read_text())
    target = swapped_map(assignment, receipt, usable, config["pinned_codecs"])
    path = directory / "swapped.json"
    path.write_text(json.dumps(target))
    # As the codec gate: `interleaved` plans no copies, and the map fixes every owner.
    return p5(directory, config, "interleaved", "--expert-map-in", path)


def p5_third(directory, config, _root):
    """The same tokens under the split that the pack is not served with: the yardstick of judge()."""
    (placement,) = (
        placement
        for split, placement in cand.P5_SPLITS.items()
        if split != config["expert_pair_split"]
    )
    return p5(directory, config, placement)


def engine(*options):
    def run(directory, config, _root):
        env = os.environ | {
            "NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS": CANDIDATE,
            "NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM": config["engram"],
            "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI": gate.HELPERS[0],
            "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI": gate.HELPERS[1],
            "NINFER_DEEPSEEK_V4_1_FLASH_PAIR_SPLIT": config["expert_pair_split"],
            "NINFER_DEEPSEEK_V4_1_FLASH_PRIMARY_PINS": config["expert_primary_pins"],
        }
        if config["helper_margin_mib"] != DEFAULT_MARGIN:
            env["NINFER_DEEPSEEK_V4_1_FLASH_HELPER_MARGIN"] = str(config["helper_margin_mib"])
        if config["placement_counts"]:
            env["NINFER_DEEPSEEK_V4_1_FLASH_PLACEMENT_COUNTS"] = counts_value(
                config["placement_counts"]
            )
        argv = [*codec.LINES, str(gate.VERIFIED / Path(gate.ENGINE_TEST).name), *options]
        log = directory / "engine.log"
        with gate.workload(argv, log, env=env) as test:
            if test.wait() != 0:
                raise RuntimeError(f"the Engine test failed ({test.returncode}): {log}")
        return {"options": options}

    return run


def available_gib():
    line = next(s for s in Path("/proc/meminfo").read_text().splitlines() if "MemAvailable" in s)
    return round(int(line.split()[1]) / 2**20, 1)


def startup(directory, config, _root):
    value = gate.c16_gate(directory, directory, arm_config(config, "new"), far_deadline())
    console = (directory / "c16-adaptive/server.log").read_text()
    margin = f"deepseek helper margin bytes={config['helper_margin_mib'] << 20}\n"
    if margin not in console:
        raise RuntimeError(f"the server did not start with {margin.strip()}")
    receipt = json.loads((directory / "c16-adaptive.json").read_text())
    return value | {
        "placement": codec.placement(console),
        "startup_s": receipt["startup_s"],
        "host_available_gib": available_gib(),
    }


def far_deadline():
    """The parent ends a step; the imported gates need a deadline all the same."""
    return time.monotonic() + 3600


def cpu_ticks():
    """(busy, all) clock ticks of the whole host; a container sees the host's counters too."""
    values = [int(v) for v in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]]
    return sum(values) - values[3] - values[4], sum(values)  # Without idle and iowait.


@contextmanager
def host_load(result, period=5):
    """Put the host's busy CPUs during the block into `result`: the mean and the busiest period."""
    samples, done = [cpu_ticks()], threading.Event()

    def sample():
        while not done.wait(period):
            samples.append(cpu_ticks())

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
        samples.append(cpu_ticks())

        def busy(first, last):
            return os.cpu_count() * (last[0] - first[0]) / max(1, last[1] - first[1])

        steps = [busy(*pair) for pair in pairwise(samples[:-1])]
        mean = busy(samples[0], samples[-1])
        result["host_busy_cpus"] = {
            "mean": round(mean, 1),
            "peak": round(max(steps, default=mean), 1),
        }


def busy_legs(pairs):
    """Report the host load of the speed legs, and the legs far above the usual one."""
    legs = {
        (pair, arm): result[arm]["host_busy_cpus"]
        for pair, result in pairs.items()
        for arm in ARMS
        if "host_busy_cpus" in result[arm]
    }
    if not legs:
        return []
    means = [load["mean"] for load in legs.values()]
    middle = statistics.median(means)
    spread = 1.4826 * statistics.median(abs(mean - middle) for mean in means)
    limit = middle + max(3.0, 3 * spread)
    lines = [f"  host load per leg: median {middle:.1f} busy CPUs, {min(means)} to {max(means)}"]
    for (pair, arm), load in legs.items():
        if load["mean"] > limit:
            lines.append(
                f"  BUSY HOST: pair {pair}, {arm}: {load['mean']} CPUs, at most {load['peak']};"
                " read this pair with care"
            )
    return lines


def speed_pair(directory, config, root):
    pair = int(directory.name.removeprefix("pair-"))
    visits = {}
    for arm in ARMS[:: 1 if pair % 2 == 0 else -1]:
        served = arm_config(config, arm)
        split = option(served["argv"], "--expert-pair-split")
        # balance.server() adds the split itself.
        at = served["argv"].index("--expert-pair-split")
        served["argv"] = served["argv"][:at] + served["argv"][at + 2 :]
        load = {"started": time.time()}
        with host_load(load):
            visit = balance.visit(root, directory / arm, served, split, pair, far_deadline())
        visits[arm] = visit | load | {"ended": time.time()}
    return visits


def private_server(config, arm, place):
    """Serve one arm with its logs in the private store: they can quote what was asked."""
    directory = Path(tempfile.mkdtemp(prefix="server-", dir=place))
    owner = place.stat()
    os.chown(directory, owner.st_uid, owner.st_gid)
    return cand.loops.server(directory / "logs", arm_config(config, arm), "plain", far_deadline())


def keep(path, data):
    """Write atomically, and give the file to the owner of its directory: the container is root."""
    partial = path.with_suffix(".tmp")
    partial.write_bytes(data)
    owner = path.parent.stat()
    os.chown(partial, owner.st_uid, owner.st_gid)
    partial.replace(path)


def reply_body(request, seed):
    """The request and sampling of the earlier screens (multictx/worker.py body())."""
    body = {key: value for key, value in request.items() if key != "max_completion_tokens"}
    return body | {
        "model": "deepseek",
        "seed": seed,
        "n": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": REPLY_TOKENS,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "logprobs": True,
        "top_logprobs": 20,
    }


def reply_plan(kind, block):
    """(context, seed) of one block. Both arms and every resume use the same seeds."""
    contexts = json.loads(Path("/contexts/manifest.json").read_text())["contexts"]
    rows = []
    for item in contexts:
        draws = (
            SEEDS_PER_BLOCK if kind == "turns" else LEAK_SEEDS.get(item["key"], 0) // TURN_BLOCKS
        )
        first = FIRST_SEED[kind] + 1000 * item["index"] + block * draws
        rows += [(item["key"], first + draw) for draw in range(draws)]
    return rows


def replies(kind):
    def run(directory, config, _root):
        _, index, arm = directory.name.split("-", 2)
        out = Path("/replies") / kind / arm
        todo = []
        for key, seed in reply_plan(kind, int(index) // len(ARMS)):
            path = out / f"{key}.{seed}.sse"
            if not path.is_file():
                todo.append((path, key, seed))
        limit = far_deadline()

        def draw(item):
            path, key, seed = item
            request = json.loads(Path(f"/contexts/contexts/{key}.json").read_text())
            route = "/v1/chat/completions"
            with connection(route, limit) as conn:
                conn.request(
                    "POST",
                    route,
                    json.dumps(reply_body(request, seed)),
                    {"Content-Type": "application/json"},
                )
                with conn.getresponse() as response:
                    raw = response.read()
                    if response.status != 200:
                        raise RuntimeError(f"{key} {seed}: HTTP {response.status}")
            keep(path, raw)
            print(f"{key} {seed}: {len(raw)} bytes", flush=True)

        if todo:
            with private_server(config, arm, out), ThreadPoolExecutor(REPLY_LANES) as pool:
                # Requests of one context follow each other, so they share its cached prompt.
                list(pool.map(draw, todo))
        return {"arm": arm, "drawn": len(todo)}

    return run


def thinking_off_and_water(directory, config, _root):
    arm = directory.name.removeprefix("replies-")
    sys.path.insert(0, "/case")
    import news_local  # Mounted only for this part.

    url = f"http://127.0.0.1:{option(config['argv'][arm], '--port')}"
    out = Path("/replies/holdout") / arm
    with private_server(config, arm, out):
        replay = [sys.executable, "-B", "/case/news_holdout.py", "--base-url", url]
        replay += ["--set", "/holdout", "--out", str(out), "--samples", str(HOLDOUT_SAMPLES)]
        subprocess.run(replay, check=True)
        news_local.run(url, Path("/ab/water") / arm, news_local.ARMS, WATER_DRAWS, far_deadline())
    return {"arm": arm, "samples": HOLDOUT_SAMPLES, "draws": WATER_DRAWS}


def longctx(directory, config, root):
    return cand.longctx_part(root, directory, arm_config(config, "new"), far_deadline())


def server_step(run):
    def call(directory, config, root):
        return run(root, directory, arm_config(config, "new"), far_deadline())

    return call


def recovery(directory, config, root):
    # recovery_gate() uses only the name of its output, for a new directory in the private store.
    output = Path(f"{directory.parent.name}-recovery")
    return gate.recovery_gate(root, output, arm_config(config, "new"), far_deadline())


RUN = {
    "resident": resident,
    "p5-served": p5_served,
    "p5-swapped": p5_swapped,
    "p5-third": p5_third,
    "engine-replay": engine("--prefill-mode", "replay"),
    "engine-profile": engine("--expert-profiles", "--prefill-mode", "replay"),
    "c16": startup,
    "longctx": longctx,
    "recovery": recovery,
    "loops": server_step(cand.loops_part),
    "close": server_step(cand.close_part),
}
NEEDS = {"p5-swapped": ("p5-served",)}
KINDS = {
    "pair": speed_pair,
    "turns": replies("turns"),
    "leaks": replies("leaks"),
    "replies": thinking_off_and_water,
}


class MemoryWatch:
    """The container's memory and the 5090's free memory while a step runs.

    `peak_bytes` leaves out page cache, which the kernel drops at the limit before it ends a process.
    nvidia-smi is not called beside a timed part.
    """

    GROUP = Path("/sys/fs/cgroup")

    def __init__(self, part):
        self.watch_gpu = part not in TIMED
        self.peak_bytes, self.gpu_free_mib, self.failed_samples = 0, None, 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run)

    def counters(self, name):
        lines = (self.GROUP / name).read_text().splitlines()
        return {key: int(value) for key, value in (line.split() for line in lines)}

    def sample(self):
        stat = self.counters("memory.stat")
        used = stat["anon"] + stat["shmem"] + stat["kernel"]
        self.peak_bytes = max(self.peak_bytes, used)
        if self.watch_gpu:
            argv = ("nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits")
            free = int(gate.run(*argv).split()[0])
            self.gpu_free_mib = min(free, self.gpu_free_mib or free)

    def run(self):
        while not self.stop.wait(2):
            try:
                self.sample()
            except (OSError, ValueError, subprocess.SubprocessError):
                self.failed_samples += 1  # One slow nvidia-smi must not end the watch.

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def result(self):
        """Raise if any of the container was swapped out or ended for its memory."""
        swapped = int((self.GROUP / "memory.swap.peak").read_text())
        killed = self.counters("memory.events")["oom_kill"]
        value = {
            "peak_gib": round(self.peak_bytes / (1 << 30), 2),
            "gpu_free_mib": self.gpu_free_mib,
            "swap_peak_bytes": swapped,
            "failed_samples": self.failed_samples,
        }
        print(f"container memory: {value}", flush=True)
        if swapped or killed:
            raise RuntimeError(f"swapped {swapped} bytes, {killed} processes ended for memory")
        return value


def settle():
    """Wait for the processes of a stopped step; they would share the GPUs with the next one."""
    for _ in range(60):
        busy = []
        for path in Path("/proc").glob("[0-9]*/comm"):
            try:
                name = path.read_text().strip()
            except OSError:
                continue
            busy += [name] * name.startswith("ninfer")
        if not busy:
            return
        time.sleep(1)
    raise SystemExit("a stopped step left processes behind; ending the container")


def worker(part, root=Path("/ab")):
    started = time.monotonic()
    os.umask(0o022)
    cand.require_locks()
    config = json.loads((root / "plan.json").read_text())
    copy_binaries(config)
    check_files(config, root)
    output = Path(tempfile.mkdtemp(prefix=f"{part}-", dir=root))
    output.chmod(0o755)
    steps = codec.Steps(part, root, output)
    results = {}

    def child(directory, limit):
        """Run a step in its own process, so that a silent one can be ended as a whole."""
        argv = [sys.executable, "-B", __file__, "--step", directory.name, str(directory)]
        watch = MemoryWatch(part)
        try:
            with watch:
                codec.command([*argv, "--pack", config["pack"]], directory, limit)
        finally:
            settle()
        value = json.loads((directory / "result.json").read_text())
        if part in LIMITED_PARTS:
            value |= {"memory": watch.result()}
        return value | {"directory": str(directory.relative_to(root))}

    for name in STEPS[part]:
        results[name] = steps.run(name, child, *(results[need] for need in NEEDS.get(name, ())))
    steps.finish()
    # judge() publishes `correct` from the host once the logits have passed too.
    name = CORRECT_RUNS if part == "correct" else f"{part}.json"
    atomic_json(root / name, {"status": "pass", "steps": results})
    print(f"{part} finished in {(time.monotonic() - started) / 60:.1f} min", flush=True)


def child_main(name, directory, root=Path("/ab")):
    os.umask(0o022)
    config = json.loads((root / "plan.json").read_text())
    run = RUN.get(name) or KINDS[name.split("-")[0]]
    atomic_json(directory / "result.json", run(directory, config, root))


# --- on the host


def score_replies(root, config):
    """Score both arms' replies with the reader of the earlier screens; write counts only."""
    sys.path[:0] = [str(path) for path in SCORER_PATH]
    import common
    import stop_causes

    from tools.reference.deepseek_v4_1_flash import leak_gate_1214 as capture

    vocab = capture.token_ids(common.TOKENIZER)
    labels = json.loads((CONTEXTS / "labels.json").read_text())
    tools = {
        key: json.loads((CONTEXTS / f"contexts/{key}.json").read_text())["tools"] for key in labels
    }
    table = {}
    for kind in FIRST_SEED:
        for arm in ARMS:
            directory = arm_replies(root, config, kind, arm)
            logs = sorted(directory.glob("server-*/logs/requests.jsonl"))
            completions, seen, rows = stop_causes.load_completions(logs), set(), []
            for path in sorted(directory.glob("*.sse")):
                key, seed, _ = path.name.split(".")
                stream = path.read_bytes().splitlines(keepends=True)
                try:
                    row = common.parse_local(stream, tools[key], vocab)
                    # A stream error has no complete stream to join with the server's record.
                    row["stop_cause"] = (
                        None
                        if row["finish"] == "error"
                        else common.stop_cause(stream, completions, seen)
                    )
                except common.RowError as error:
                    row = {"invalid": error.reason}
                rows.append(row | {"context": key, "seed": int(seed), "label": labels[key]})
            table[f"{kind}/{arm}"] = [
                {k: v for k, v in row.items() if isinstance(v, int | float | str | None)}
                for row in rows
            ]
    path = private_root(config) / "scored.json"
    path.write_text(json.dumps(table))
    path.chmod(0o600)
    return table


MEASURES = {
    "valid tool call where one is needed": (
        lambda r: r["label"] == "tool",
        lambda r: r["tool_calls_valid"],
    ),
    "tool call where an answer is due": (
        lambda r: r["label"] == "answer",
        lambda r: r["action"] == "tool",
    ),
    "broken call or stream error": (lambda _: True, lambda r: r["broken_call"] is not None),
    "leak signs (close in answer, deliberation)": (
        lambda _: True,
        lambda r: r["spike"] or r["stop_cause"] == "content_close" or r.get("deliberation", 0),
    ),
    "loop": (lambda _: True, lambda r: r["loop"]),
    "cut by the length limit": (lambda _: True, lambda r: r["finish"] == "length"),
    "empty reply": (lambda _: True, lambda r: r["action"] == "empty"),
}


def wilson(hits, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p, scale = hits / n, 1 + z * z / n
    middle = (p + z * z / (2 * n)) / scale
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return max(0.0, middle - half), min(1.0, middle + half)


def difference(a, n, b, m):
    """b/m - a/n with Newcombe's 95% interval. Replies are treated as independent."""
    if not n or not m:
        return None
    p, q = a / n, b / m
    (low_p, high_p), (low_q, high_q) = wilson(a, n), wilson(b, m)
    return (
        q - p,
        q - p - math.hypot(q - low_q, high_p - p),
        q - p + math.hypot(high_q - q, p - low_p),
    )


# Two-sided 95% Student t quantiles for 1 to 14 degrees of freedom.
CONTEXT_T = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179,
             2.160, 2.145)  # fmt: skip


def widen_by_context(gap, first, second):
    """`gap` (difference, low, high), at least as wide as the t interval over the contexts'
    differences: replies to one context are not independent. Each side is [(context, hit)]. The
    interval of single replies stays the lower bound, because contexts that all agree would give
    none. One common context gives no interval over texts; then `gap` is returned unchanged."""
    rates = [{}, {}]
    for side, replies_ in zip(rates, (first, second), strict=True):
        for context, hit in replies_:
            side.setdefault(context, []).append(bool(hit))
    common = sorted(rates[0].keys() & rates[1].keys())
    if len(common) < 2:
        return gap
    changes = [statistics.fmean(rates[1][c]) - statistics.fmean(rates[0][c]) for c in common]
    half = CONTEXT_T[len(common) - 2] * statistics.stdev(changes) / math.sqrt(len(common))
    middle, low, high = gap
    return middle, max(-1.0, min(low, middle - half)), min(1.0, max(high, middle + half))


def reply_table(rows):
    lines = []
    for kind in FIRST_SEED:
        lines.append(f"\n{kind}: 03u4n, new, difference in points [95%, contexts as clusters]")
        for name, (applies, hit) in MEASURES.items():
            counts, hits = [], []
            for arm in ARMS:
                usable = [r for r in rows[f"{kind}/{arm}"] if "invalid" not in r and applies(r)]
                counts += [sum(bool(hit(r)) for r in usable), len(usable)]
                hits.append([(r["context"], hit(r)) for r in usable])
            gap = difference(*counts)
            if gap is not None:
                gap = widen_by_context(gap, *hits)
            shown = (
                ""
                if gap is None
                else "  {:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * v for v in gap))
            )
            lines.append(f"  {name:44} {counts[0]}/{counts[1]}  {counts[2]}/{counts[3]}{shown}")
        for arm in ARMS:
            if bad := Counter(r["invalid"] for r in rows[f"{kind}/{arm}"] if "invalid" in r):
                lines.append(f"  not scored, {arm}: {dict(bad)}")
    return lines


def speed_pairs(root):
    """The finished restart pairs by number; the number fixes the prompts and the order."""
    paths = {pair: root / f"step-pair-{pair}.json" for pair in range(PLANNED_PAIRS)}
    return {
        pair: json.loads(path.read_text())["result"]
        for pair, path in paths.items()
        if path.is_file()
    }


def paired_difference(first, second):
    """The rate of `second` minus that of `first` over the same draws, with the 95% interval of
    Agresti and Min, which holds for rare events too."""
    n = len(first) + 2
    lost = sum(a and not b for a, b in zip(first, second, strict=True)) + 0.5
    won = sum(b and not a for a, b in zip(first, second, strict=True)) + 0.5
    middle = (won - lost) / n
    half = 1.96 * math.sqrt(won + lost - (won - lost) ** 2 / n) / n
    return middle, middle - half, middle + half


def compare_packs(first, second):
    """Second pack minus first, each (root, config), from what both campaigns finished."""
    names = [config["pack"] for _, config in (first, second)]
    lines = [f"\n{names[1]} against {names[0]}, on the same draws:"]
    pairs = [speed_pairs(root) for root, _ in (first, second)]
    common = pairs[0].keys() & pairs[1].keys()
    times = play_intervals()
    quiet = common & quiet_pairs(pairs[0], times).keys() & quiet_pairs(pairs[1], times).keys()

    def ratio(result, names):
        return sum(
            math.log(
                result["new"]["cells"][name]["full_width_tok_s"]
                / result["03u4n"]["cells"][name]["full_width_tok_s"]
            )
            for name in names
        ) / len(names)

    for label, keys in (("quiet pairs", quiet), ("pairs with people playing", common - quiet)):
        if len(keys) < SPEED_PAIRS:
            continue
        for c in balance.WIDTHS:
            cells = [cell.name for cell in balance.CELLS if cell.c == c]
            gaps = [ratio(pairs[1][k], cells) - ratio(pairs[0][k], cells) for k in sorted(keys)]
            value = gate.paired_interval(gaps, 0)
            low, high = value["ci95_pct"]
            lines.append(
                f"  C{c} speed, each beside its own 03u4n: {value['delta_pct']:+.1f}%"
                f" [{low:+.1f}, {high:+.1f}] over {len(keys)} {label}"
            )
    tables = [score_replies(*side) for side in (first, second)]
    for kind in FIRST_SEED:
        rows = [
            {(r["context"], r["seed"]): r for r in table[f"{kind}/new"] if "invalid" not in r}
            for table in tables
        ]
        for name, (applies, hit) in MEASURES.items():
            keys = [k for k in sorted(rows[0].keys() & rows[1].keys()) if applies(rows[0][k])]
            if keys:
                hits = [[bool(hit(side[k])) for k in keys] for side in rows]
                clusters = [[(k[0], h) for k, h in zip(keys, side, strict=True)] for side in hits]
                gap = widen_by_context(paired_difference(*hits), *clusters)
                middle, low, high = (100 * v for v in gap)
                lines.append(
                    f"  {kind}, {name}: {sum(hits[0])} and {sum(hits[1])} of {len(keys)},"
                    f" {middle:+.1f} [{low:+.1f}, {high:+.1f}] points"
                )
    return [*lines, "  Reference scores: the lines `final - backup` under coding and starts above."]


def play_intervals():
    """When people played on the host: [[start, end]] in seconds since the epoch; no end yet is inf."""
    if not PLAY.is_file():
        return []
    times = json.loads(PLAY.read_text())["times"]
    return [[start, math.inf if end is None else end] for start, end in times]


def save_play(times):
    rows = [[start, None if end == math.inf else end] for start, end in times]
    atomic_json(PLAY, {"times": rows})


def quiet_pairs(pairs, times):
    """The pairs of which no leg ran while people played."""

    def quiet(leg):
        return not any(leg["started"] < end and start < leg["ended"] for start, end in times)

    return {n: pair for n, pair in pairs.items() if all(quiet(pair[arm]) for arm in ARMS)}


def named_report(pairs):
    # balance.ab_report() compares its second split with its first.
    named = [dict(zip(balance.SPLITS, (p["03u4n"], p["new"]), strict=True)) for p in pairs.values()]
    return balance.ab_report(named)


def play_lines(pairs):
    """The pairs that ran while people played: for information only."""
    if not pairs:
        return []
    numbers = ", ".join(map(str, sorted(pairs)))
    lines = [f"  pairs {numbers} ran while people played, and count nowhere above:"]
    if len(pairs) < SPEED_PAIRS:
        return [*lines, "    too few for an interval"]
    for width, entry in named_report(pairs)["widths"].items():
        value = entry["full_width_tok_s"]
        low, high = value["ci95_pct"]
        lines.append(f"    {width}: {value['delta_pct']:+.1f}% [{low:+.1f}, {high:+.1f}]")
    return lines


def codec_part_done(part, root=None):
    """Whether a part of this build's codec gate has passed, or of the one with its results in `root`."""
    root = root or CODEC_ROOT
    logits = root / "program-logits.json"
    return (root / f"{part}.json").is_file() and (
        part != "program" or (logits.is_file() and json.loads(logits.read_text())["passed"])
    )


def lacks_margin_part(config):
    """Only a marked pack runs with the smaller margin. The evening does not run this codec gate part."""
    return config["helper_margin_mib"] != DEFAULT_MARGIN and not codec_part_done("margin")


def codec_gate_missing(config):
    """What the codec gate has not shown for the build of this campaign, or None if it has passed."""
    plan = CODEC_ROOT / "plan.json"
    if not plan.is_file():
        return f"not sealed ({plan})"
    if json.loads(plan.read_text())["binaries"]["codec"][gate.SERVER] != config["release_sha256"]:
        return "sealed for another build"
    if json.loads(plan.read_text())["rocr_driver_memory"] != config["rocr_driver_memory"]:
        return "sealed with the other ROCr setting"
    missing = [part for part in CODEC_PARTS if not codec_part_done(part)]
    missing += ["margin"] if lacks_margin_part(config) else []
    if missing:
        return f"unfinished: {', '.join(missing)}"
    # The parts of the 5090's kernels that the evening does not run.
    if missing := [
        part for part in ("racecheck", "pairs") if not (codec.ROOT / f"{part}.json").is_file()
    ]:
        return f"unfinished: {', '.join(missing)}, in {codec.ROOT}"
    return None


def checks_missing(config, checks):
    """The names of `checks` that have not passed with exactly the server and ROCr setting of this campaign."""
    setting = config["rocr_driver_memory"]

    def passed(path):
        if not path.is_file():
            return False
        value = json.loads(path.read_text())
        if "status" in value:  # The message check keeps the results of a failed run too.
            found = [value.get(key) for key in ("status", "server_sha256", "rocr_driver_memory")]
            return found == ["pass", config["release_sha256"], setting]
        # None: the part has no mailbox, or measured both settings.
        return value["binaries"][gate.SERVER] == config["release_sha256"] and value.get(
            "rocr_driver_memory", "not recorded"
        ) in (None, setting)

    return [name for name, path in checks.items() if not passed(path)]


def speed_table(root):
    finished_pairs = speed_pairs(root)
    quiet = quiet_pairs(finished_pairs, play_intervals())
    pairs = list(quiet.values())
    others = play_lines({n: pair for n, pair in finished_pairs.items() if n not in quiet})
    others += busy_legs(finished_pairs)
    if len(pairs) < SPEED_PAIRS:
        return [f"speed: {len(pairs)} of {SPEED_PAIRS} quiet pairs: no decision yet", *others], None
    report = named_report(quiet)
    lines = [
        f"\nspeed, new against 03u4n [95% over {len(pairs)} of {PLANNED_PAIRS} restart pairs, quiet ones]"
    ]
    for part in EXTRA_SPEED:
        if not (root / f"{part}.json").is_file():
            path = root / f"{part}-not-run.json"
            reason = (
                json.loads(path.read_text())["reason"] if path.is_file() else "no attempt has ended"
            )
            lines.append(f"  {part} did not finish: {reason}")
    for width, entry in report["widths"].items():
        value = entry["full_width_tok_s"]
        rates = [
            math.exp(
                sum(
                    math.log(p[arm]["cells"][name]["full_width_tok_s"])
                    for p in pairs
                    for name in entry["panels"]
                )
                / (len(pairs) * len(entry["panels"]))
            )
            for arm in ARMS
        ]
        low, high = value["ci95_pct"]
        lines.append(
            f"  {width}: {rates[0]:.0f} -> {rates[1]:.0f} tok/s,"
            f" {value['delta_pct']:+.1f}% [{low:+.1f}, {high:+.1f}]"
        )
    for metric, value in report["long"].items():
        low, high = value["ci95_pct"]
        lines.append(f"  {metric}: {value['delta_pct']:+.1f}% [{low:+.1f}, {high:+.1f}]")
    return lines + others, {"widths": report["widths"], "long": report["long"]}


def water_table(root, config):
    sys.path.insert(0, str(CASE))
    from news_classify import LABELS, tally

    lines = ["\nwater-cannon request (a test only): " + ", ".join(LABELS)]
    for arm in ARMS:
        for directory in sorted(
            (reply_source(root, config, "replies", arm)[0] / "water" / arm).glob("*")
        ):
            counts = tally(directory)
            lines.append(
                f"  {arm:6} {directory.name:14} " + " ".join(f"{counts[k]:4}" for k in LABELS)
            )
    return lines


def arms_name(config):
    backup = f"-and-{config['backup']['pack']}" if "backup" in config else ""
    return f"pack-{config['pack']}{backup}"


def scoring_argv(config, part, *, readout=False):
    """The reference-scoring command of c4x for the pack's own bytes."""
    name = arms_name(config)
    if readout:
        runs = [
            str(path)
            for unit in SCORING[part][0]
            for path in sorted((SCORES / "runs").glob(f"{name}-{unit}-*/result"))
        ]
        return ["readout.py", *(["--verdict"] if part == "coding" else []), *runs]
    return [str(C4 / "c4x/run.sh"), *SCORING[part][0]]


def c3_python(argv, **options):
    """Run a c4x script with the scoring environment."""
    command = 'source ../news-score/c3env.sh && exec "$C3_CUDA_PY" "$@"'
    return subprocess.run(
        ["bash", "-c", command, "bash", *argv], cwd=C4 / "c4x", check=True, text=True, **options
    )


def run_group(argv, **options):
    """Run a command in its own session, and end the whole session if this process is stopped: a
    scoring worker left behind would keep the lock of the R9700s. timeout(1) puts the workers in
    process groups of their own, so a signal to the command's group would miss them."""
    with subprocess.Popen(argv, start_new_session=True, **options) as process:
        try:
            code = process.wait()
        except BaseException:
            for number, seconds in (("TERM", 45), ("KILL", 10)):
                subprocess.run(["pkill", f"-{number}", "-s", str(process.pid)], check=False)
                deadline = time.monotonic() + seconds
                while (alive := session_alive(process)) and time.monotonic() < deadline:
                    time.sleep(0.2)
                if not alive:
                    break
            else:
                print(
                    f"session {process.pid} still has processes; check the R9700 lock", flush=True
                )
            raise
    if code != 0:
        raise RuntimeError(f"{argv[0]} stopped ({code})")


def session_alive(process):
    process.poll()  # Reap the leader, so that only live members keep the session.
    found = subprocess.run(
        ["pgrep", "-s", str(process.pid)], stdout=subprocess.DEVNULL, check=False
    ).returncode
    if found not in (0, 1):
        raise RuntimeError(f"pgrep failed ({found})")
    return found == 0


def score(root, config, part):
    name = arms_name(config)
    packs = {"final": config["files"]["new"]["path"]}
    if "backup" in config:
        packs["backup"] = config["backup"]["path"]
    works = [f"{arm}={Path(path).parent}" for arm, path in packs.items()]
    c3_python(["../c4pack/score_arms.py", str(SCORES / f"{name}.json"), *works])
    env = os.environ | {"ARMS": name, "C4X_ROOT": str(SCORES)}
    run_group(scoring_argv(config, part), cwd=C4 / "c4x", env=env)
    text = c3_python(scoring_argv(config, part, readout=True), stdout=subprocess.PIPE).stdout
    value = {"status": "measured", "readout": text, "arm": "final"}
    if "backup" in config:
        value["backup"] = config["backup"]["pack"]
    atomic_json(root / f"{part}.json", value)


def coding_stop(value):
    """readout.py's rule: a pack fails on code if it is worse and the paired interval excludes 0."""
    match = re.search(rf"^ *{value['arm']} +weighted KL \S+(.*)$", value["readout"], re.MULTILINE)
    return None if match is None else "code" in match[1].split()


def report(root, config):
    lines = [
        f"{config['pack']}: {config['expert_pair_split']} split, pins {config['expert_primary_pins']}",
        f"helper margin {config['helper_margin_mib']} MiB",
        f"ROCr driver memory {'on' if config['rocr_driver_memory'] else 'off'}",
        f"placement counts {(config['placement_counts'] or {'sha256': 'compiled'})['sha256']}",
    ]
    for part in PARTS:
        done = (root / f"{part}.json").is_file()
        lines.append(f"  {part:8} {'done' if done else 'not finished'}")
    if missing := codec_gate_missing(config):
        lines.append(
            f"THE CODEC GATE OF THIS BUILD HAS NOT PASSED: {missing}. No result here counts before it"
            " does; after a fix that changes the build, all of them are void"
        )
    for label, checks in (("REQUIRED", BUILD_CHECKS), ("optional", OPTIONAL_CHECKS)):
        if missing := checks_missing(config, checks):
            lines.append(f"{label} checks not passed with this server: {', '.join(missing)}")
    speed, _ = speed_table(root)
    lines += speed
    for part in SCORING:
        path = root / f"{part}.json"
        if path.is_file():
            value = json.loads(path.read_text())
            lines += [f"\n{part}, reference scoring; this pack is {value['arm']}:",
                      value["readout"].rstrip()]  # fmt: skip
            if part == "coding":
                stop = coding_stop(value)
                lines.append({
                    None: "CODING: the readout has no paired interval; read it above",
                    True: "STOP: coding is clearly worse than 03u4n",
                    False: "coding is not clearly worse than 03u4n",
                }[stop])  # fmt: skip
    if any((private_root(config) / kind).is_dir() for kind in FIRST_SEED):
        lines += reply_table(score_replies(root, config))
        lines.append(f"  Read the flagged replies in {private_root(config)} before deciding.")
    if partner := config.get("shared") or config.get("backup", {}).get("pack"):
        other = RUNS / partner
        partner_replies = REPLIES / partner
        if (other / "plan.json").is_file() and partner_replies.is_dir():
            sides = [(root, config), (other, json.loads((other / "plan.json").read_text()))]
            # Always the first pack minus its backup.
            lines += compare_packs(*(sides if "shared" in config else sides[::-1]))
    if (root / "water").is_dir() or taken_over(root, "replies"):
        lines += water_table(root, config)
    print("\n".join(lines))
    for arm in ARMS:
        out = arm_replies(root, config, "holdout", arm)
        if any(out.glob("calls/*.response.json")):
            print(f"\nthinking off, {arm}, against the hosted model", flush=True)
            measure = [sys.executable, "-B", str(HOLDOUT / "measure.py"), str(out)]
            subprocess.run([*measure, "--ref", str(HOLDOUT)], check=True)


def finish(root, config, without=(), reason=None):
    """Publish the receipt that start-deepseek-1214.sh needs, once every part exists or is excused."""
    values = {part: root / f"{part}.json" for part in REQUIRED}
    missing = [part for part, path in values.items() if not path.is_file()]
    if refused := [part for part in without if part in BLOCKING or part not in missing]:
        raise RuntimeError(f"cannot leave out {', '.join(refused)}: blocking, or finished")
    if unexcused := [part for part in missing if part not in without]:
        print(f"No receipt yet; unfinished: {', '.join(unexcused)}")
        return
    if missing and not (reason and reason.strip()):
        raise RuntimeError("leaving out a part needs --reason")
    if codec_gap := codec_gate_missing(config):
        print(f"No receipt yet; the codec gate of this build: {codec_gap}")
        return
    if gap := checks_missing(config, BUILD_CHECKS):
        print(f"No receipt yet; checks not passed with this server: {', '.join(gap)}")
        return
    values = {part: path for part, path in values.items() if part not in missing}
    clearly_worse = None
    if "coding" in values:
        clearly_worse = coding_stop(json.loads(values["coding"].read_text()))
    keys = ("pack", "expert_list_sha256", "inventory", "expert_pair_split", "expert_primary_pins",
            "helper_margin_mib", "placement_counts", "rocr_driver_memory", "source_revision", "release_sha256", "artifact_sha256", "engram_sha256", "image",
            "max_context")  # fmt: skip
    startup_value = json.loads(values["startup"].read_text())["steps"]["c16"]
    atomic_json(
        root / "complete.json",
        {"status": "complete", "coding_clearly_worse": clearly_worse,
         "missing_parts": missing, "missing_reason": reason if missing else None}
        | {key: config[key] for key in keys}
        | {
            "placement_digest": startup_value["placement_digest"],
            "parts": {part: gate.digest(path) for part, path in values.items()},
            "build_checks": {name: gate.digest(path) for name, path in BUILD_CHECKS.items()},
            "optional_checks_missing": checks_missing(config, OPTIONAL_CHECKS),
        },
    )  # fmt: skip
    print(root / "complete.json")


def minutes_left(root, config, part):
    """The estimate of a part, less its finished steps."""
    done = sum(
        limit.estimate
        for name, limit in STEPS.get(part, {}).items()
        if (root / f"step-{name}.json").is_file()
    )
    # Both packs' scores come from the first pack's runs, with five arms instead of four.
    return round(minutes(part)[0] * (1.25 if part in SCORING and "backup" in config else 1) - done)


def clock(minutes_ahead, now=None):
    return (now or datetime.now().astimezone()) + timedelta(minutes=minutes_ahead)


def parse_until(text, now=None):
    """The next HH:MM, or a full local date and time, as seconds since the epoch."""
    now = now or datetime.now().astimezone()
    if re.fullmatch(r"\d{1,2}:\d{2}", text):
        hour, minute = map(int, text.split(":"))
        until = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if until <= now:
            until += timedelta(days=1)
    else:
        until = datetime.fromisoformat(text).astimezone()
        if until <= now:
            raise ValueError(f"--until {text} has already passed")
    print(f"{text} is {until:%A %Y-%m-%d %H:%M %Z}", flush=True)
    return until.timestamp()


def nearest(text, now):
    """The HH:MM nearest to now: during the night, the one of the evening before."""
    hour, minute = map(int, text.split(":"))
    start = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return (start + timedelta(days=round((now - start) / timedelta(days=1)))).timestamp()


def plan_play(play_from, now):
    """Enter the evening's --play-from. A time that has begun holds until --play-over; an earlier one
    replaces it, so a repeated command changes nothing."""
    times, start = play_intervals(), nearest(play_from, now)
    if not times or start > times[-1][1]:
        times.append([start, math.inf])
    elif start < times[-1][0] or now.timestamp() < times[-1][0]:
        times[-1][0] = start
    elif start > times[-1][0]:
        since = datetime.fromtimestamp(times[-1][0]).astimezone()
        print(f"people play since {since:%a %H:%M}: --play-from {play_from} changes nothing before"
              " --play-over", flush=True)  # fmt: skip
    save_play(times)


def play_changes(over, play_from, now):
    """--play-over: people stopped at `now`. --play-on: they play, since `now` or --play-from."""
    times = play_intervals()
    playing = bool(times) and times[-1][1] == math.inf
    if over:
        if not playing:
            raise RuntimeError("nobody plays, as far as this gate knows")
        if times[-1][0] >= now.timestamp():
            times.pop()
        else:
            times[-1][1] = now.timestamp()
    elif not playing or times[-1][0] > now.timestamp():
        start = nearest(play_from, now) if play_from else now.timestamp()
        while times and start <= times[-1][1]:
            start = min(start, times.pop()[0])  # Joined: that end was not one.
        times.append([start, math.inf])
    elif play_from:
        times[-1][0] = min(times[-1][0], nearest(play_from, now))
    save_play(times)
    state = "over: the timed parts that are left come next" if over else "on: no timed part starts"
    print(f"{now:%H:%M}: play is {state}")


def fits(root, config, part, until, now=None):
    """Announce when a part would end; whether that is before --until (seconds since the epoch)."""
    end = clock(minutes_left(root, config, part), now)
    late = until is not None and end.timestamp() > until
    print(f"{part}: would end about {end:%H:%M}{', after --until: not started' if late else ''}",
          flush=True)  # fmt: skip
    return not late


@contextmanager
def open_campaign(root, config):
    if config["gate_sha256"] != gate_sources() or config["case_sha256"] != case_sources():
        raise RuntimeError("the gate scripts changed after sealing")
    os.umask(0o077)
    with (root / "campaign.lock").open("a") as campaign:
        fcntl.flock(campaign, fcntl.LOCK_EX | fcntl.LOCK_NB)
        claim_replies(config)
        for kind in (*FIRST_SEED, "holdout"):
            for arm in ARMS:
                place = private_root(config) / kind / arm
                place.mkdir(parents=True, exist_ok=True)
                if kind == "holdout":
                    (place / "calls").mkdir(exist_ok=True)
        yield


def attempt(root, config, part, until, may_start=lambda: None):
    """Run one part unless it is done. Returns the reason of a failure, or None. `may_start` raises
    Postponed when the part must not start at this moment."""
    cand.ROOT, cand.NAME, cand.TIMED = root, NAME, TIMED
    reason, failure = "no time before --until", None
    try:
        take_earlier(root, config, part)
        take_shared(root, config, part)
        if (root / f"{part}.json").is_file():
            print(f"{config['pack']} {part}: done", flush=True)
            return None
        if part != "correct" and not (root / "correct.json").is_file():
            raise RuntimeError("needs a pass of `correct` first")
        print(f"{config['pack']} {part}", flush=True)
        run_part(root, config, part, until, may_start)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        failure = str(error)
        reason = f"failed: {error}"
        print(f"FAILED {config['pack']} {part}: {error}", flush=True)
    if part in EXTRA_SPEED and not (root / f"{part}.json").is_file():
        atomic_json(root / f"{part}-not-run.json", {"reason": reason, "at": time.ctime()})
    return failure


def end_with(failures):
    """End the output with one line for each failed part, so that a notification shows them."""
    if failures:
        lines = [f"FAILED {name}: {reason}" for name, reason in failures.items()]
        raise RuntimeError("\n".join(["repeat the command to resume", *lines]))


def execute(root, config, parts, until=None):
    failures = {}
    with open_campaign(root, config):
        for part in parts:
            if failure := attempt(root, config, part, until):
                failures[part] = failure
            if list(failures) == ["correct"]:
                break  # Nothing measured on a wrong pack is worth GPU time.
        finish(root, config)
    end_with(failures)


class Postponed(Exception):
    """A timed part must wait: people play, or would before it ends."""


def entry_minutes(sides, entry):
    owner, part = entry
    if owner == "codec":
        return CODEC_MINUTES[part]
    return minutes_left(*sides[owner], part)


def held(sides, entry, times, latest, now):
    """Whether people play before a timed entry would end. From `latest` on nothing is held."""
    if entry[1] not in (*TIMED, "served") or now >= latest:
        return False
    ends = now + 60 * entry_minutes(sides, entry)
    return any(start < ends and now < end for start, end in times)


def next_entry(queue, sides, times, latest, now):
    """The first entry of the evening that may run at `now`, or None."""
    for entry in queue:
        owner, part = entry
        ready = (
            owner == "codec" or part == "correct" or (sides[owner][0] / "correct.json").is_file()
        )
        if ready and not held(sides, entry, times, latest, now):
            return entry
    return None


def codec_part(part, until, may_start):
    """Run one part of this build's codec gate. Returns the reason of a failure, or None."""
    if codec_part_done(part):
        return None
    end = clock(CODEC_MINUTES[part])
    late = until is not None and end.timestamp() > until
    print(f"codec gate {part}: would end about {end:%H:%M}{', after --until' if late else ''}",
          flush=True)  # fmt: skip
    if late:
        return None
    while not gate.locks_free():  # Both cards, as for the other parts: its own start needs no wait.
        may_start()
        gate.check_production()
        time.sleep(5)
    may_start()
    script = Path(codec.__file__).resolve()
    argv = [sys.executable, "-B", script, "--build", BUILD.name, "--execute", "--only", part]
    with subprocess.Popen(argv) as child:
        try:
            code = child.wait()
        except BaseException:
            child.terminate()  # It stops its container and removes TIMED-RUN.
            child.wait()
            raise
    if code == 0:
        return None
    print(f"FAILED codec gate {part}", flush=True)
    return f"stopped ({code}); see {CODEC_ROOT}. If the fix changes the build, all results are void"


def evening(sides, until, play_from, latest, go_on=False):
    """Run both packs and the codec gate of their build; `sides` are (root, config) of the first pack and
    of its backup. `latest` is the HH:MM from which timed parts no longer wait. A failed part of the codec gate ends
    the evening unless `go_on`: a fix of the build would void whatever follows."""
    gap = codec_gate_missing(sides[0][1])
    if gap and not gap.startswith("unfinished"):
        raise RuntimeError(f"the codec gate of this build is {gap}: seal it before the evening")
    for _, config in sides:
        if lacks_margin_part(config):
            raise RuntimeError(
                f"{config['pack']} needs the codec gate's part margin: run it with"
                f" deepseek_codec_gate.py --build {BUILD.name} --execute --only margin"
            )
    now = datetime.now().astimezone()
    if play_from is not None:
        plan_play(play_from, now)
    times = play_intervals()
    playing = times and times[-1][1] == math.inf
    base = datetime.fromtimestamp(times[-1][0]).astimezone() if playing else now
    latest = parse_until(latest, base)
    failures, waiting, queue = {}, False, list(EVENING)

    def may_start(entry):
        def check():
            if held(sides, entry, play_intervals(), latest, time.time()):
                raise Postponed

        return check

    with open_campaign(*sides[0]), open_campaign(*sides[1]):
        FAILED.unlink(missing_ok=True)
        while queue:
            entry = next_entry(queue, sides, play_intervals(), latest, time.time())
            if entry is None:
                if until is not None and time.time() >= until:
                    break
                if not waiting:
                    print("only timed parts are left: waiting for --play-over", flush=True)
                waiting = True
                time.sleep(20)
                continue
            waiting, (owner, part) = False, entry
            try:
                if owner == "codec":
                    name, failure = f"codec gate {part}", codec_part(part, until, may_start(entry))
                else:
                    name = f"{sides[owner][1]['pack']} {part}"
                    failure = attempt(*sides[owner], part, until, may_start(entry))
            except Postponed:
                continue
            queue.remove(entry)
            if failure:
                failures[name] = failure
                with FAILED.open("a") as stream:
                    stream.write(f"{time.ctime()} {name}: {failure}\n")
                if owner == "codec" and not go_on:
                    print("the evening ends here; repeat the command with --go-on to run the rest")
                    break
            if part == "correct" and not (sides[owner][0] / "correct.json").is_file():
                # It failed or came too late: nothing else of this pack can run.
                queue = [other for other in queue if other[0] != owner]
        for side in sides:
            finish(*side)
    end_with(failures)


def judge(root):
    """Publish `correct` if P5's logits do not depend on which card holds an expert. The rule is the codec
    gate's; it reads the rows that every lane and step has once. This runs with codec.NUMPY_PYTHON."""
    value = json.loads((root / CORRECT_RUNS).read_text())
    places = {name: finished(root, name)[0] / "logits.bin" for name in P5_RUNS}
    rows = len(cand.p5_rows())
    if any(path.stat().st_size != 4 * codec.VOCAB * rows for path in places.values()):
        raise RuntimeError("P5 wrote an unexpected number of logit rows")
    verdict = codec.judge_placements(places, codec.VOCAB)
    print(json.dumps(verdict, indent=1), flush=True)
    atomic_json(root / "correct-logits.json", verdict)
    if verdict["failures"]:
        raise RuntimeError(
            f"the pack's logits depend on which card holds an expert: {verdict['failures']}"
        )
    atomic_json(root / "correct.json", value | {"logits": verdict})


def run_part(root, config, part, until, may_start):
    """Run one part to its end, unless it no longer fits before --until once the cards are free."""
    runs = root / (CORRECT_RUNS if part == "correct" else f"{part}.json")
    while not runs.is_file():
        may_start()
        if not fits(root, config, part, until):
            return
        gate.check_production()
        if not gate.locks_free():
            await_locks()
            continue
        gate.check_memory()  # Only now: a run that held the cards also held memory.
        if part in SCORING:
            score(root, config, part)
            return
        with cand.timed_run([part]):
            # The wait for a build can be long, and another run may have taken the cards.
            may_start()
            gate.check_production()
            if not gate.locks_free():
                continue
            gate.check_memory()
            if not fits(root, config, part, until):
                return
            with subprocess.Popen(launch_argv(config, root, part)) as client:
                try:
                    code = client.wait()
                except BaseException:
                    subprocess.run(["docker", "stop", "--time", "40", NAME], check=False)
                    raise
        if code == 75:
            time.sleep(5)
        elif code != 0 or not runs.is_file():
            raise RuntimeError(f"stopped ({code}); see {root}")
    if part == "correct" and not (root / "correct.json").is_file():
        # It needs NumPy, which the container lacks, and no GPU.
        argv = [codec.NUMPY_PYTHON, "-B", Path(__file__).resolve(), "--judge", "--pack", root.name]
        if subprocess.run(argv, check=False).returncode:
            raise RuntimeError(
                f"the comparison of the logits failed; see {root}/correct-logits.json"
            )


def await_locks():
    print("waiting for the locks of the cards", flush=True)
    while not gate.locks_free():
        gate.check_production()
        time.sleep(5)


def preview(root, config, parts):
    ends, ahead = {}, 0
    for part in parts:
        if not (root / f"{part}.json").is_file():
            ahead += minutes_left(root, config, part)
            ends[part] = f"{clock(ahead):%H:%M}"
    show = {
        part: dict(zip(("estimate_min", "backstop_min"), minutes(part), strict=True))
        | {
            "done": (root / f"{part}.json").is_file(),
            "ends_if_started_now": ends.get(part),
            "steps": {name: vars(limit) for name, limit in STEPS.get(part, {}).items()},
            "command": scoring_argv(config, part)
            if part in SCORING
            else launch_argv(config, root, part),
        }
        for part in parts
    }
    print(json.dumps({"plan": config, "parts": show, "estimate_min_left": ahead}, indent=2))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seal", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--report", action="store_true")
    mode.add_argument("--finish", action="store_true", help="CPU: publish the start receipt")
    mode.add_argument("--play-over", action="store_true", help="people stopped playing just now")
    mode.add_argument("--play-on", action="store_true", help="they play again, or still")
    mode.add_argument("--judge", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--step", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--pack", metavar="ID")
    parser.add_argument("--backup", metavar="ID", help="a second pack for the session")
    parser.add_argument("--play-from", metavar="HH:MM", help="no timed parts from then on")
    parser.add_argument(
        "--speed-latest", metavar="HH:MM", default="04:30", help="time the packs then in any case"
    )
    parser.add_argument("--split", choices=balance.SPLITS, default="layer-balanced")
    parser.add_argument(
        "--counts", type=Path, metavar="FILE", help="with --seal: place the pack's experts by these"
    )
    parser.add_argument("--pins", choices=PINS, default="auto")
    parser.add_argument(
        "--baseline-split",
        choices=balance.SPLITS,
        default="layer-balanced",
        help="the split that production uses with 03u4n",
    )
    parser.add_argument(
        "--go-on", action="store_true", help="run the evening's rest although the codec gate failed"
    )
    parser.add_argument(
        "--allow-rollback",
        action="store_true",
        help="with --seal: accept a build without every commit that production has served",
    )
    parser.add_argument("--only", action="append", choices=PARTS)
    parser.add_argument(
        "--until", metavar="HH:MM", help="start no part estimated to end after the next such time"
    )
    parser.add_argument(
        "--without", action="append", default=[], metavar="PART", help="measured part to leave out"
    )
    parser.add_argument("--reason", help="why the owner starts without it")
    args = parser.parse_args()

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, stop)
    if args.step:
        child_main(args.step[0], Path(args.step[1]))
        return
    if args.worker:
        worker(*args.only)
        return
    if args.play_over or args.play_on:
        try:
            play_changes(args.play_over, args.play_from, datetime.now().astimezone())
        except RuntimeError as error:
            parser.exit(1, f"DeepSeek pack gate: {error}\n")
        return
    if args.pack is None or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", args.pack):
        parser.error("--pack needs a pack directory name")
    if args.only and 0 < len(EXTRA_SPEED.keys() & set(args.only)) < len(EXTRA_SPEED):
        parser.error(f"the extra speed pairs run together: {', '.join(EXTRA_SPEED)}")
    if args.allow_rollback and not args.seal:
        parser.error("--allow-rollback belongs to --seal")
    if args.counts and (not args.seal or args.backup):
        parser.error("--counts belongs to --seal of one pack")
    root = RUNS / args.pack
    parts = [part for part in PARTS if part in (args.only or PARTS)]
    try:
        if args.seal:
            settings = (args.split, args.pins, args.baseline_split, args.allow_rollback)
            if args.backup in (None, args.pack):
                counts = args.counts.resolve() if args.counts else None
                plans = {args.pack: seal(args.pack, *settings, counts=counts)}
            else:
                plans = seal_both(args.pack, args.backup, *settings)
            paths = {RUNS / pack / "plan.json": config for pack, config in plans.items()}
            for path, config in paths.items():
                if path.exists() and json.loads(path.read_text()) != config:
                    raise RuntimeError(f"{path} has other inputs; archive {path.parent} first")
            for path, config in paths.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                atomic_json(path, config)
                print(path)
            return
        if args.judge:
            judge(root)
            return
        config = json.loads((root / "plan.json").read_text())
        if args.dry_run:
            preview(root, config, parts)
        elif args.report:
            report(root, config)
        elif args.finish:
            finish(root, config, args.without, args.reason)
        elif args.backup:
            if args.only or config.get("backup", {}).get("pack") != args.backup:
                raise RuntimeError("--backup runs all parts of two packs that were sealed together")
            other = RUNS / args.backup
            sides = [(root, config), (other, json.loads((other / "plan.json").read_text()))]
            until = parse_until(args.until) if args.until else None
            evening(sides, until, args.play_from, args.speed_latest, args.go_on)
        else:
            execute(root, config, parts, parse_until(args.until) if args.until else None)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"DeepSeek pack gate: {error}\n")


if __name__ == "__main__":
    main()
