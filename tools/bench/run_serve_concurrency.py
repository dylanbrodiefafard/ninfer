#!/usr/bin/env python3
"""Measure saturated decode scaling and fixed-corpus serving makespan."""

from __future__ import annotations

import argparse
import collections
import csv
import dataclasses
import hashlib
import http.client
import json
import math
import os
import queue
import random
import shlex
import statistics
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.bench import run_serve_corpus as corpus  # noqa: E402
from tools.debug.adaptive_chain import analyze_chain_log  # noqa: E402

SUITES = ("decode-saturation", "decode-wave", "corpus-makespan")
# One request per slot from simultaneous release. decode-saturation requires every request to
# reach its output limit and scores the full-batch steady interval; decode-wave lets requests stop
# early (independent prompt pairs under greedy) and also scores the whole wave.
WAVE_SUITES = ("decode-saturation", "decode-wave")
DEFAULT_STATS_INTERVAL_MS = 1000
PENDING_TIMEOUT_MS = 24 * 60 * 60 * 1000
SATURATION_FIXTURE = "long_decode_aime26_15"
SATURATION_SEEDS = (
    7632647173703958409,
    7968175640111700217,
    912910298659544128,
    9060622443728853932,
    4939353812939007330,
    3141592653589793238,
    2718281828459045235,
    1618033988749894848,
    1414213562373095048,
    1732050807568877293,
    2236067977499789696,
    5772156649015328606,
    6931471805599453094,
    2645751311064590590,
    3316624790355399849,
    1202056903159594285,
)
CORPUS_ORDER_SEED = 20260811


@dataclasses.dataclass(frozen=True)
class TargetProfile:
    """What the bench may run on one registered target."""

    model_id: str
    # The speculative backend its non-ordinary modes use.
    speculative_backend: str
    default_modes: tuple[str, ...]
    # KV storage values ninfer-serve accepts for it; the first is its default.
    kv_dtypes: tuple[str, ...]
    # Whether its DFlash2 companion takes --lm-head-draft (the optimized proposal head).
    optimized_proposal_head: bool = False
    # Whether it requires --ngram-table (the Qwen4 family's 8-bit n-gram table).
    ngram_table: bool = False
    # Whether its drafting writes the adaptive chain controller's numeric log (schema 3).
    chain_log: bool = False
    # Whether it runs under CUDA Graphs (mistral5-nano runs without them).
    cuda_graph: bool = True
    # The most requests ninfer-serve admits at once for it (--max-concurrency).
    max_concurrency: int = 12


TARGETS = {
    "qwen3_8_27b": TargetProfile(
        model_id=corpus.TARGET_MODEL_IDS["qwen3_8_27b"],
        speculative_backend="dflash",
        default_modes=corpus.DEFAULT_MODES,
        kv_dtypes=("nvfp4", "int8", "bf16"),
        optimized_proposal_head=True,
    ),
    "qwen4_35b_a3b": TargetProfile(
        model_id="qwen4-35b-a3b",
        speculative_backend="dflash",
        default_modes=("ordinary", "dflash7"),
        kv_dtypes=("nvfp4", "bf16"),
        ngram_table=True,
        chain_log=True,
    ),
    "mistral5_nano": TargetProfile(
        model_id="mistral5-nano",
        speculative_backend="mtp",
        default_modes=("ordinary", "mtp3"),
        kv_dtypes=("fp8",),
        chain_log=True,
        cuda_graph=False,
        max_concurrency=24,
    ),
}
SPECULATIVE_MODES = {
    **corpus.SPECULATIVE_MODES,
    "mtp1": ("mtp", 1, 0),
    "mtp2": ("mtp", 2, 0),
    "mtp3": ("mtp", 3, 0),
}
KV_DTYPES = (*corpus.KV_DTYPES, "fp8")
KV_CACHE_LOG_NAMES = {**corpus.KV_CACHE_LOG_NAMES, "fp8": "fp8"}
POINT_ARTIFACT_TYPE = "ninfer_serve_concurrency_bench_point"
SUMMARY_ARTIFACT_TYPE = "ninfer_serve_concurrency_bench_summary"
SCHEMA_VERSION = 3


@dataclasses.dataclass(frozen=True)
class Point:
    target: str
    model_id: str
    artifact: Path
    speculative_mode: str
    speculative_backend: str
    draft_tokens: int
    sampling_mode: str
    suite: str
    concurrency: int
    kv_dtype: str
    streaming: bool = False
    adaptive_draft: bool = False
    # The qualification width every adaptive round verifies (--qualify-draft-tokens), or None.
    forced_draft_tokens: int | None = None

    @property
    def key(self) -> str:
        adaptive = "_adaptive" if self.adaptive_draft else ""
        if self.forced_draft_tokens is not None:
            adaptive += f"_forced{self.forced_draft_tokens}"
        delivery = "_stream" if self.streaming else ""
        return (
            f"{self.target}_{self.speculative_mode}{adaptive}{delivery}_{self.sampling_mode}_"
            f"{self.suite.replace('-', '_')}_c{self.concurrency}"
        )


@dataclasses.dataclass(frozen=True)
class Job:
    index: int
    case_index: int
    fixture: corpus.Fixture
    seed: int
    max_tokens: int


@dataclasses.dataclass(frozen=True)
class ClientResult:
    job: Job
    started_at: float
    finished_at: float
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    content_sha256: str = ""
    reasoning_sha256: str = ""
    content_bytes: int = 0
    reasoning_bytes: int = 0
    first_output_at: float | None = None
    output_event_count: int = 0
    max_output_gap_seconds: float | None = None

    @property
    def elapsed_seconds(self) -> float:
        return self.finished_at - self.started_at


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--serve",
        type=Path,
        default=REPO_ROOT / "build/apps/ninfer-serve",
        help="ninfer-serve executable",
    )
    parser.add_argument(
        "--artifact",
        action="append",
        required=True,
        metavar="TARGET=PATH",
        help="artifact for a registered target; repeat to benchmark multiple targets",
    )
    parser.add_argument(
        "--mode",
        action="append",
        choices=tuple(SPECULATIVE_MODES),
        help="speculative mode; repeat to select multiple (default: ordinary and the target's "
        "deepest fixed draft, dflash7 or mtp3); dflash modes need qwen3_8_27b or "
        "qwen4_35b_a3b, mtp modes mistral5_nano",
    )
    parser.add_argument(
        "--sampling",
        choices=corpus.SAMPLING_MODES,
        default="stochastic",
        help="sampling profile for all requests (default: stochastic)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="stochastic temperature override (default: 0.6, published method)",
    )
    parser.add_argument(
        "--p-less-draft-temperature",
        type=float,
        default=None,
        help="pinned DFlash2 p-less draft temperature passed to ninfer-serve "
        "(default: the server's online calibration)",
    )
    parser.add_argument(
        "--p-less-temperature",
        type=float,
        default=None,
        help="p-less sampling temperature passed to ninfer-serve (default: the server's own)",
    )
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=1.0)
    parser.add_argument("--frequency-penalty", type=float, default=0.0)
    parser.add_argument(
        "--suite",
        action="append",
        required=True,
        choices=SUITES,
        help="measurement suite; repeat to run both",
    )
    parser.add_argument(
        "--concurrency",
        action="append",
        required=True,
        type=int,
        metavar="N",
        help="startup max concurrency and client worker count; repeat to sweep",
    )
    parser.add_argument(
        "--decode-tokens",
        type=int,
        default=8192,
        help="per-request output budget for decode-saturation (default: 8192)",
    )
    parser.add_argument(
        "--saturation-fixture",
        action="append",
        dest="saturation_fixtures",
        default=None,
        help="decode-saturation fixture; repeat for mixed C=N (one fixture per slot, or one for all)",
    )
    parser.add_argument(
        "--saturation-messages",
        type=Path,
        default=None,
        help="optional Chat Completions messages JSON used instead of --saturation-fixture",
    )
    parser.add_argument(
        "--saturation-panel",
        type=Path,
        default=None,
        help="JSON panel of different conversations (tools/bench/make_concurrency_panel.py) used "
        "instead of --saturation-fixture: slot i sends conversation i, so a smaller C runs a "
        "prefix of a larger one's",
    )
    parser.add_argument(
        "--saturation-thinking",
        action="store_true",
        help="override fixture thinking for decode-saturation (default: fixture/manifest value)",
    )
    parser.add_argument("--max-context", type=int, default=262144)
    parser.add_argument(
        "--kv-capacity",
        default="262144",
        metavar="N|auto",
        help="shared Main KV capacity passed to ninfer-serve (default: 262144)",
    )
    parser.add_argument("--prefill-chunk", type=int, default=4096)
    parser.add_argument(
        "--log-stats-interval-ms",
        type=int,
        default=DEFAULT_STATS_INTERVAL_MS,
        help="server throughput-log interval; 0 disables periodic logging (default: 1000)",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="measure the Chat Completions SSE path instead of the non-streaming response path",
    )
    parser.add_argument(
        "--kv-dtype",
        choices=KV_DTYPES,
        help="KV storage for the server process (default: the target's, nvfp4 or fp8)",
    )
    parser.add_argument(
        "--adaptive-draft",
        action="store_true",
        help="pass --adaptive-draft (live K); requires a speculative --mode",
    )
    parser.add_argument(
        "--qualify-draft-tokens",
        type=int,
        default=None,
        metavar="K",
        help="qualification control: pass --qualify-draft-tokens K, so every adaptive round "
        "verifies width K in [0, the mode's ceiling]; requires --adaptive-draft",
    )
    parser.add_argument(
        "--seed-block",
        type=int,
        default=0,
        metavar="N",
        help="seed block of decode-saturation, decode-wave and corpus-makespan: 0 is the published "
        "seed set (and corpus order), each other N an "
        "independent reproducible set (default: 0)",
    )
    parser.add_argument(
        "--speculation-log",
        action="store_true",
        help="write each speculative point's numeric chain log (qwen4_35b_a3b, mistral5_nano) "
        "beside its server log, require it complete, and check forced controls against it",
    )
    parser.add_argument(
        "--ngram-table",
        type=Path,
        default=None,
        help="the 8-bit n-gram table qwen4_35b_a3b requires",
    )
    parser.add_argument("--output", type=Path, required=True, help="benchmark output directory")
    parser.add_argument("--port", type=int, default=8080, help="loopback serving port")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    parser.add_argument(
        "--proposal-head",
        choices=("optimized", "full"),
        default="optimized",
        help="DFlash proposal head: optimized (--lm-head-draft) or full vocab (default: optimized)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print point commands and request counts only"
    )
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if args.qualify_draft_tokens is not None and (
        not args.adaptive_draft or args.qualify_draft_tokens < 0
    ):
        raise corpus.CampaignError("--qualify-draft-tokens needs --adaptive-draft and K >= 0")
    if args.seed_block < 0:
        raise corpus.CampaignError("--seed-block must be nonnegative")
    if args.port < 1 or args.port > 65535:
        raise corpus.CampaignError("--port must be in [1, 65535]")
    if args.device < 0:
        raise corpus.CampaignError("--device must be nonnegative")
    if args.max_context <= 0:
        raise corpus.CampaignError("--max-context must be positive")
    if args.decode_tokens <= 0:
        raise corpus.CampaignError("--decode-tokens must be positive")
    if args.prefill_chunk <= 0 or args.prefill_chunk % 128 != 0:
        raise corpus.CampaignError("--prefill-chunk must be a positive multiple of 128")
    if args.log_stats_interval_ms < 0:
        raise corpus.CampaignError("--log-stats-interval-ms must be nonnegative")
    if args.kv_capacity != "auto":
        if not args.kv_capacity.isdigit() or int(args.kv_capacity) <= 0:
            raise corpus.CampaignError("--kv-capacity must be a positive integer or auto")
        if int(args.kv_capacity) < args.max_context:
            raise corpus.CampaignError("--kv-capacity must be at least --max-context")
    if len(args.concurrency) != len(set(args.concurrency)):
        raise corpus.CampaignError("duplicate --concurrency value")
    for concurrency in args.concurrency:
        if concurrency < 1:
            raise corpus.CampaignError("--concurrency must be positive")
    if len(args.suite) != len(set(args.suite)):
        raise corpus.CampaignError("duplicate --suite value")


def parse_artifacts(values: Sequence[str]) -> list[tuple[str, Path]]:
    parsed: dict[str, Path] = {}
    for value in values:
        target, separator, raw_path = value.partition("=")
        if not separator or not target or not raw_path:
            raise corpus.CampaignError(f"invalid --artifact value {value!r}; expected TARGET=PATH")
        if target not in TARGETS:
            expected = ", ".join(TARGETS)
            raise corpus.CampaignError(
                f"unsupported artifact target {target!r}; expected {expected}"
            )
        if target in parsed:
            raise corpus.CampaignError(f"duplicate artifact target: {target}")
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise corpus.CampaignError(f"artifact not found: {path}")
        parsed[target] = path
    return [(target, parsed[target]) for target in TARGETS if target in parsed]


def build_points(artifacts: Sequence[tuple[str, Path]], args: argparse.Namespace) -> list[Point]:
    if args.mode is not None and len(args.mode) != len(set(args.mode)):
        raise corpus.CampaignError("duplicate --mode value")

    points: list[Point] = []
    for target, artifact in artifacts:
        profile = TARGETS[target]
        if max(args.concurrency) > profile.max_concurrency:
            raise corpus.CampaignError(
                f"--concurrency for {target} must be in [1, {profile.max_concurrency}]"
            )
        kv_dtype = args.kv_dtype or profile.kv_dtypes[0]
        if kv_dtype not in profile.kv_dtypes:
            raise corpus.CampaignError(
                f"--kv-dtype {kv_dtype} is not supported by {target}; expected "
                + ", ".join(profile.kv_dtypes)
            )
        mode_names = args.mode or list(profile.default_modes)
        if getattr(args, "adaptive_draft", False) and all(
            SPECULATIVE_MODES[name][0] == "none" for name in mode_names
        ):
            raise corpus.CampaignError("--adaptive-draft requires a speculative --mode")
        if profile.ngram_table and getattr(args, "ngram_table", None) is None:
            raise corpus.CampaignError(f"{target} requires --ngram-table")
        forced = getattr(args, "qualify_draft_tokens", None)
        for mode_name in mode_names:
            backend, draft_tokens, _verify_width = SPECULATIVE_MODES[mode_name]
            if backend not in ("none", profile.speculative_backend):
                raise corpus.CampaignError(f"--mode {mode_name} does not apply to {target}")
            if forced is not None and backend != "none" and forced > draft_tokens:
                raise corpus.CampaignError(
                    f"--qualify-draft-tokens {forced} exceeds the {mode_name} ceiling"
                )
            # The fixed corpus is defined per backend (run_serve_corpus.block_fixture_names).
            if "corpus-makespan" in args.suite and backend not in ("none", "dflash", "mtp"):
                raise corpus.CampaignError(f"corpus-makespan has no corpus for --mode {mode_name}")
            for suite in args.suite:
                for concurrency in args.concurrency:
                    points.append(
                        Point(
                            target=target,
                            model_id=profile.model_id,
                            artifact=artifact,
                            speculative_mode=mode_name,
                            speculative_backend=backend,
                            draft_tokens=draft_tokens,
                            sampling_mode=args.sampling,
                            suite=suite,
                            concurrency=concurrency,
                            kv_dtype=kv_dtype,
                            streaming=bool(args.stream),
                            adaptive_draft=bool(getattr(args, "adaptive_draft", False))
                            and backend != "none",
                            forced_draft_tokens=forced if backend != "none" else None,
                        )
                    )
    return points


def panel_fixtures(path: Path, max_new: int, concurrency: int) -> list[corpus.Fixture]:
    """The first C conversations of a saturation panel, one per slot and all different."""
    try:
        slots = json.loads(path.expanduser().read_text(encoding="utf-8"))["slots"]
        resolved = [
            corpus.Fixture(
                name=slot["name"],
                messages=slot["messages"],
                thinking=True,
                max_new=max_new,
                suite="panel",
                category=slot["kind"],
                tools=slot.get("tools"),
            )
            for slot in slots[:concurrency]
        ]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise corpus.CampaignError(f"failed to read --saturation-panel: {exc!r}") from exc
    if len(resolved) != concurrency:
        raise corpus.CampaignError(
            f"--saturation-panel holds {len(resolved)} conversations, C={concurrency} needs one each"
        )
    if len({json.dumps(fixture.messages) for fixture in resolved}) != concurrency:
        raise corpus.CampaignError("--saturation-panel repeats a conversation")
    return resolved


def saturation_job_fixtures(
    fixtures: dict[str, corpus.Fixture], args: argparse.Namespace, concurrency: int
) -> list[corpus.Fixture]:
    panel = getattr(args, "saturation_panel", None)
    if panel is not None:
        if getattr(args, "saturation_fixtures", None) or args.saturation_messages is not None:
            raise corpus.CampaignError(
                "--saturation-panel excludes --saturation-fixture and --saturation-messages"
            )
        return panel_fixtures(panel, args.decode_tokens, concurrency)
    names = getattr(args, "saturation_fixtures", None)
    if not names:
        legacy = getattr(args, "saturation_fixture", None)
        names = [legacy] if legacy else [SATURATION_FIXTURE]
    if args.saturation_messages is not None:
        path = args.saturation_messages.expanduser().resolve()
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise corpus.CampaignError(f"failed to read --saturation-messages: {exc}") from exc
        # A plain message list, or a captured request object {"messages": [...], "tools": [...]}.
        tools = None
        messages = loaded
        if isinstance(loaded, dict):
            messages = loaded.get("messages")
            tools = loaded.get("tools") or None
        if not isinstance(messages, list) or not messages:
            raise corpus.CampaignError(
                "--saturation-messages must be a non-empty message list or {messages, tools}"
            )
        one = corpus.Fixture(
            name=path.stem,
            messages=messages,
            thinking=bool(args.saturation_thinking),
            max_new=args.decode_tokens,
            suite="long_niah",
            category=None,
            tools=tools,
        )
        return [one] * concurrency
    resolved: list[corpus.Fixture] = []
    for name in names:
        if name not in fixtures:
            raise corpus.CampaignError(f"unknown --saturation-fixture: {name}")
        fixture = fixtures[name]
        if args.saturation_thinking and not fixture.thinking:
            fixture = dataclasses.replace(fixture, thinking=True)
        resolved.append(fixture)
    if len(resolved) == 1:
        return resolved * concurrency
    if len(resolved) == concurrency:
        return resolved
    raise corpus.CampaignError(
        f"decode-saturation needs 1 or C={concurrency} --saturation-fixture values, got {len(resolved)}"
    )


def saturation_seed(slot: int, block: int) -> int:
    """Slot's request seed in an independent seed block; block 0 is the published seed set.

    Each later block offsets every slot by a multiple of the 64-bit golden-ratio constant, so
    blocks share no seed and remain reproducible.
    """
    return (SATURATION_SEEDS[slot] + block * 0x9E3779B97F4A7C15) % (1 << 64)


def build_jobs(
    point: Point, fixtures: dict[str, corpus.Fixture], args: argparse.Namespace
) -> list[Job]:
    if point.suite in WAVE_SUITES:
        slot_fixtures = saturation_job_fixtures(fixtures, args, point.concurrency)
        return [
            Job(
                index=index,
                case_index=index,
                fixture=slot_fixtures[index],
                seed=saturation_seed(index, getattr(args, "seed_block", 0)),
                max_tokens=args.decode_tokens,
            )
            for index in range(point.concurrency)
        ]

    # Block 0 is the published stream; each later seed block is a separate stream of the same
    # fixtures with its own request seeds and order.
    block = getattr(args, "seed_block", 0)
    names = corpus.block_fixture_names(point.speculative_backend)
    cases = [
        (
            fixture_index * len(corpus.SEEDS) + seed_index,
            name,
            (seed + block * 0x9E3779B97F4A7C15) % (1 << 64),
        )
        for fixture_index, name in enumerate(names)
        for seed_index, seed in enumerate(corpus.SEEDS)
    ]
    random.Random(corpus_order_seed(block)).shuffle(cases)
    return [
        Job(
            index=index,
            case_index=case_index,
            fixture=fixtures[name],
            seed=seed,
            max_tokens=fixtures[name].max_new,
        )
        for index, (case_index, name, seed) in enumerate(cases)
    ]


def corpus_order_seed(block: int) -> int:
    """The corpus shuffle seed of a seed block; block 0 is the published order."""
    return CORPUS_ORDER_SEED + block


def workload_order(point: Point, block: int = 0) -> dict[str, Any]:
    if point.suite == "corpus-makespan":
        return {
            "kind": "fixed_shuffle",
            "seed": corpus_order_seed(block),
            "dispatch": "ordered_http_send",
        }
    return {
        "kind": "fixed_wave",
        "dispatch": "concurrent_http_send",
    }


def workload_order_label(point: Point, block: int = 0) -> str:
    order = workload_order(point, block)
    if "seed" in order:
        return f"{order['kind']} seed={order['seed']}"
    return str(order["kind"])


def request_payload(point: Point, job: Job) -> dict[str, Any]:
    payload = corpus.request_payload(point.model_id, job.fixture, job.seed)
    payload["max_completion_tokens"] = job.max_tokens
    payload["stream"] = point.streaming
    if point.streaming:
        payload["stream_options"] = {"include_usage": True}
    return payload


def chain_log_path(point: Point, server_log: Path, args: argparse.Namespace) -> Path | None:
    """Where a speculative point's chain log goes when --speculation-log asks for one."""
    if not getattr(args, "speculation_log", False) or point.speculative_backend == "none":
        return None
    if not TARGETS[point.target].chain_log:
        raise corpus.CampaignError(f"{point.target} writes no chain log")
    return server_log.with_suffix(".chain.jsonl")


def chain_log_report(path: Path, point: Point, totals: dict[str, Any]) -> dict[str, Any]:
    """Summarizes one point's chain log and rejects an incomplete log or a mismatched control.

    The log must pass the analyzer's integrity checks (every batch with exactly its c rows,
    unbroken numbering, a terminal drops record, published tokens reconciled with the request
    records) and its last requests, the measured ones after the server's warm-up, must account for
    the point's completion tokens. A forced control must verify its width on every batch in which
    some row has room to draft (a batch with none is compulsory K0) and on at least one; an
    adaptive point must choose on at least one clean batch: either running as the other would
    make the comparison meaningless.
    """
    sessions = analyze_chain_log.analyze([path])
    if len(sessions) != 1:
        raise corpus.CampaignError(f"{path}: expected one logged session, found {len(sessions)}")
    (session,) = sessions
    if errors := session.integrity_errors():
        raise corpus.CampaignError(f"{path}: incomplete chain log ({'; '.join(errors)})")
    measured = session.request_outputs[-int(totals["requests"]) :]
    if len(measured) != totals["requests"] or sum(measured) != totals["completion_tokens"]:
        raise corpus.CampaignError(
            f"{path}: logged requests do not reconcile with the point's "
            f"{totals['requests']} requests and {totals['completion_tokens']} completion tokens"
        )
    expected = (
        "forced"
        if point.forced_draft_tokens is not None
        else "adaptive"
        if point.adaptive_draft
        else "fixed"
    )
    rounds_by_arm: collections.Counter[int] = collections.Counter()
    for (_c, selection, arm), cell in session.cells.items():
        if selection != expected:
            raise corpus.CampaignError(f"{path}: {selection} batches in a {expected} point")
        rounds_by_arm[arm] += cell.rounds
    # Width checks cover the batches that served a measured request: warm-up batches can neither
    # satisfy nor break them.
    measured_ids = set(session.request_ids[-int(totals["requests"]) :])
    measured = [batch for batch in session.batch_summaries if batch.requests & measured_ids]
    if point.forced_draft_tokens is not None:
        forced = point.forced_draft_tokens
        if off := [batch.arm for batch in measured if batch.room > 0 and batch.arm != forced]:
            raise corpus.CampaignError(
                f"{path}: forced K{forced} control verified K{off[0]} in a measured batch with room"
            )
        if not any(batch.room > 0 and batch.arm == forced for batch in measured):
            raise corpus.CampaignError(
                f"{path}: forced K{forced} control never verified its width in a measured batch "
                "with room"
            )
    elif point.adaptive_draft and not any(
        batch.room > 0 and batch.clean and batch.role not in ("excluded", "compulsory")
        for batch in measured
    ):
        raise corpus.CampaignError(f"{path}: adaptive point made no clean measured choice")
    adaptive_rounds = sum(cell.rounds for cell in session.roles.values())
    adaptive_seconds = sum(cell.seconds for cell in session.roles.values())
    explore = [
        session.roles[role] for role in analyze_chain_log.EXPLORATION_ROLES if role in session.roles
    ]
    return {
        "path": str(path),
        "batches": session.batches,
        "rows": session.rows,
        "discarded": session.discarded,
        "roomless": session.roomless,
        "rounds_by_arm": {str(arm): rounds for arm, rounds in sorted(rounds_by_arm.items())},
        "rounds_by_role": {role: cell.rounds for role, cell in sorted(session.roles.items())},
        "exploration_round_share": (
            sum(cell.rounds for cell in explore) / adaptive_rounds if adaptive_rounds else None
        ),
        "exploration_time_share": (
            sum(cell.seconds for cell in explore) / adaptive_seconds if adaptive_seconds else None
        ),
    }


def proposal_head(point: Point, args: argparse.Namespace) -> str:
    """The DFlash proposal head the point runs: optimized only where the target offers it."""
    if point.speculative_backend != "dflash":
        return "none"
    if not TARGETS[point.target].optimized_proposal_head:
        return "full"
    return getattr(args, "proposal_head", "optimized")


def server_command(
    serve: Path,
    point: Point,
    server_log: Path,
    args: argparse.Namespace,
) -> list[str]:
    command = [
        str(serve),
        str(point.artifact),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--model-id",
        point.model_id,
        "--max-context",
        str(args.max_context),
        "--kv-capacity",
        args.kv_capacity,
        "--max-concurrency",
        str(point.concurrency),
        "--max-pending-requests",
        "1",
        "--pending-timeout-ms",
        str(PENDING_TIMEOUT_MS),
        "--prefill-chunk",
        str(args.prefill_chunk),
        "--log-stats-interval-ms",
        str(getattr(args, "log_stats_interval_ms", DEFAULT_STATS_INTERVAL_MS)),
        "--device",
        str(args.device),
        "--request-log-jsonl",
        str(server_log),
        "--kv-dtype",
        point.kv_dtype,
        "--no-prefix-reuse",
    ]
    if TARGETS[point.target].ngram_table:
        command.extend(["--ngram-table", str(args.ngram_table)])
    if chain_log_path(point, server_log, args) is not None:
        command.extend(["--speculation-log", str(chain_log_path(point, server_log, args))])
    if point.speculative_backend != "none":
        command.extend(
            [
                "--spec",
                point.speculative_backend,
                "--draft-tokens",
                str(point.draft_tokens),
            ]
        )
        if proposal_head(point, args) == "optimized":
            command.append("--lm-head-draft")
        if point.adaptive_draft:
            command.append("--adaptive-draft")
        if point.forced_draft_tokens is not None:
            command.extend(["--qualify-draft-tokens", str(point.forced_draft_tokens)])
    else:
        # An omitted --spec selects the artifact's default drafter, so ordinary decoding says so.
        command.extend(["--spec", "none"])
    if point.sampling_mode == "p-less" and getattr(args, "p_less_temperature", None) is not None:
        command.extend(["--temperature", str(args.p_less_temperature)])
    if getattr(args, "p_less_draft_temperature", None) is not None:
        command.extend(["--dflash-p-less-draft-temperature", str(args.p_less_draft_temperature)])
    if point.sampling_mode == "greedy":
        command.extend(["--greedy", "--no-p-less-sampling"])
    elif point.sampling_mode == "stochastic":
        # Defaults match the published concurrency method. Callers may override.
        command.extend(
            [
                "--no-p-less-sampling",
                "--temperature",
                str(getattr(args, "temperature", 0.6)),
                "--top-p",
                str(getattr(args, "top_p", 0.95)),
                "--top-k",
                str(getattr(args, "top_k", 20)),
                "--min-p",
                str(getattr(args, "min_p", 0.0)),
                "--presence-penalty",
                str(getattr(args, "presence_penalty", 1.0)),
                "--frequency-penalty",
                str(getattr(args, "frequency_penalty", 0.0)),
            ]
        )
    return command


def validate_server_start(
    event: dict[str, Any], point: Point, args: argparse.Namespace
) -> tuple[str, str]:
    corpus.require_server_log_identity(event, "server_start")
    engine = event.get("engine", {})
    expected = {
        "device": args.device,
        "max_context": args.max_context,
        "kv_capacity_mode": "auto" if args.kv_capacity == "auto" else "explicit",
        "max_concurrency": point.concurrency,
        "max_pending_requests": 1,
        "pending_timeout_ms": PENDING_TIMEOUT_MS,
        "prefill_chunk": args.prefill_chunk,
        "log_stats_interval_ms": getattr(args, "log_stats_interval_ms", DEFAULT_STATS_INTERVAL_MS),
        "kv_cache": KV_CACHE_LOG_NAMES[point.kv_dtype],
        "cuda_graph": TARGETS[point.target].cuda_graph,
        "prefix_reuse": False,
        "speculative_backend": point.speculative_backend,
        "speculative_draft_window": point.draft_tokens,
        "speculative_adaptive": point.adaptive_draft,
        "speculative_forced_draft_tokens": point.forced_draft_tokens,
        "proposal_head": proposal_head(point, args),
    }
    actual = {name: engine.get(name) for name in expected}
    if actual != expected:
        raise corpus.CampaignError(f"server_start Engine configuration mismatch: {actual!r}")
    if event.get("sampling_defaults", {}).get("greedy") != (point.sampling_mode == "greedy"):
        raise corpus.CampaignError("server_start sampling mode does not match the point")
    p_less = event.get("sampling_defaults", {}).get("server_overrides", {}).get("p_less")
    if p_less != (point.sampling_mode == "p-less"):
        raise corpus.CampaignError("server_start p-less mode does not match the point")
    if event.get("artifact", {}).get("target") != point.target:
        raise corpus.CampaignError("loaded artifact target does not match the point")
    if event.get("server", {}).get("public_model_id") != point.model_id:
        raise corpus.CampaignError("server public model id does not match the point")

    server_instance_id = event.get("server_instance_id")
    weights_id = event.get("artifact", {}).get("weights_id")
    if not isinstance(server_instance_id, str) or not server_instance_id:
        raise corpus.CampaignError("server_start has no server_instance_id")
    if not isinstance(weights_id, str) or not weights_id:
        raise corpus.CampaignError("server_start has no canonical weights_id")
    return server_instance_id, weights_id


def parse_client_response(
    job: Job, response: dict[str, Any], started_at: float, finished_at: float
) -> ClientResult:
    try:
        usage = response["usage"]
        choices = response["choices"]
        prompt_tokens = int(usage["prompt_tokens"])
        completion_tokens = int(usage["completion_tokens"])
        finish_reason = str(choices[0]["finish_reason"])
        message = choices[0]["message"]
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        if not isinstance(content, str) or not isinstance(reasoning, str):
            raise TypeError("assistant output is not text")
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise corpus.CampaignError(f"invalid Chat Completions response: {exc}") from exc
    return ClientResult(
        job=job,
        started_at=started_at,
        finished_at=finished_at,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
        content_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        reasoning_sha256=hashlib.sha256(reasoning.encode("utf-8")).hexdigest(),
        content_bytes=len(content.encode("utf-8")),
        reasoning_bytes=len(reasoning.encode("utf-8")),
    )


def receive_stream(
    connection: http.client.HTTPConnection, job: Job, started_at: float
) -> ClientResult:
    try:
        response = connection.getresponse()
    except (OSError, http.client.HTTPException) as exc:
        raise corpus.CampaignError(f"HTTP request failed: {exc}") from exc
    if response.status != 200:
        detail = response.read().decode("utf-8", errors="replace")
        raise corpus.CampaignError(f"HTTP {response.status} {response.reason}: {detail}")

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    first_output_at: float | None = None
    previous_output_at: float | None = None
    max_output_gap_seconds: float | None = None
    output_event_count = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    saw_done = False
    try:
        while True:
            raw_line = response.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            if not line.startswith("data:"):
                raise corpus.CampaignError(f"invalid SSE field: {line!r}")
            data = line[5:].lstrip()
            if data == "[DONE]":
                saw_done = True
                break
            event = json.loads(data)
            if not isinstance(event, dict):
                raise corpus.CampaignError("SSE data is not a JSON object")
            usage = event.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage["prompt_tokens"])
                completion_tokens = int(usage["completion_tokens"])
            choices = event.get("choices", [])
            if not isinstance(choices, list):
                raise corpus.CampaignError("SSE choices is not a JSON list")
            for choice in choices:
                if not isinstance(choice, dict):
                    raise corpus.CampaignError("SSE choice is not a JSON object")
                if choice.get("finish_reason") is not None:
                    finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta", {})
                if not isinstance(delta, dict):
                    raise corpus.CampaignError("SSE delta is not a JSON object")
                if any(
                    delta.get(name) not in (None, "") for name in ("content", "reasoning_content")
                ):
                    now = time.monotonic()
                    if first_output_at is None:
                        first_output_at = now
                    if previous_output_at is not None:
                        gap = now - previous_output_at
                        max_output_gap_seconds = max(max_output_gap_seconds or 0.0, gap)
                    previous_output_at = now
                    output_event_count += 1
                content = delta.get("content")
                reasoning = delta.get("reasoning_content")
                if content is not None:
                    if not isinstance(content, str):
                        raise TypeError("streamed content is not text")
                    content_parts.append(content)
                if reasoning is not None:
                    if not isinstance(reasoning, str):
                        raise TypeError("streamed reasoning is not text")
                    reasoning_parts.append(reasoning)
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        raise corpus.CampaignError(f"invalid Chat Completions SSE response: {exc}") from exc

    finished_at = time.monotonic()
    if not saw_done:
        raise corpus.CampaignError("Chat Completions SSE response ended before [DONE]")
    if prompt_tokens is None or completion_tokens is None:
        raise corpus.CampaignError("Chat Completions SSE response has no terminal usage")
    if finish_reason is None:
        raise corpus.CampaignError("Chat Completions SSE response has no finish reason")
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    return ClientResult(
        job=job,
        started_at=started_at,
        finished_at=finished_at,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
        content_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        reasoning_sha256=hashlib.sha256(reasoning.encode("utf-8")).hexdigest(),
        content_bytes=len(content.encode("utf-8")),
        reasoning_bytes=len(reasoning.encode("utf-8")),
        first_output_at=first_output_at,
        output_event_count=output_event_count,
        max_output_gap_seconds=max_output_gap_seconds,
    )


def run_clients(
    point: Point, jobs: Sequence[Job], port: int
) -> tuple[list[ClientResult], float, float]:
    pending: queue.Queue[Job] = queue.Queue()
    for job in jobs:
        pending.put(job)

    ready: queue.Queue[Exception | None] = queue.Queue()
    start_event = threading.Event()
    failed = threading.Event()
    result_lock = threading.Lock()
    ordered_dispatch = point.suite == "corpus-makespan"
    dispatch_condition = threading.Condition()
    next_dispatch_index = 0
    results: list[ClientResult] = []
    errors: list[Exception] = []

    def record_failure(error: Exception) -> None:
        with result_lock:
            errors.append(error)
        failed.set()
        with dispatch_condition:
            dispatch_condition.notify_all()

    def dispatch_turn_reached(job_index: int) -> bool:
        # Reads the live shared counter; call only while holding dispatch_condition.
        return failed.is_set() or job_index == next_dispatch_index

    def worker() -> None:
        nonlocal next_dispatch_index
        connection = http.client.HTTPConnection(
            "127.0.0.1", port, timeout=corpus.REQUEST_TIMEOUT_SECONDS
        )
        try:
            connection.connect()
        except Exception as exc:
            ready.put(exc)
            connection.close()
            return
        ready.put(None)
        start_event.wait()
        try:
            while not failed.is_set():
                try:
                    job = pending.get_nowait()
                except queue.Empty:
                    return
                try:
                    payload = request_payload(point, job)
                    if ordered_dispatch:
                        with dispatch_condition:
                            dispatch_condition.wait_for(
                                lambda job_index=job.index: dispatch_turn_reached(job_index)
                            )
                            if failed.is_set():
                                return
                            started_at = time.monotonic()
                            corpus.send_json(connection, payload)
                            next_dispatch_index += 1
                            dispatch_condition.notify_all()
                        if point.streaming:
                            result = receive_stream(connection, job, started_at)
                        else:
                            response = corpus.receive_json(connection)
                    else:
                        started_at = time.monotonic()
                        if point.streaming:
                            corpus.send_json(connection, payload)
                            result = receive_stream(connection, job, started_at)
                        else:
                            response = corpus.post_json(connection, payload)
                    if not point.streaming:
                        finished_at = time.monotonic()
                        result = parse_client_response(job, response, started_at, finished_at)
                except Exception as exc:
                    record_failure(exc)
                    return
                with result_lock:
                    results.append(result)
        finally:
            connection.close()

    threads = [
        threading.Thread(target=worker, name=f"bench-client-{index}")
        for index in range(point.concurrency)
    ]
    for thread in threads:
        thread.start()

    readiness_errors = [error for error in (ready.get() for _ in threads) if error is not None]
    if readiness_errors:
        failed.set()
        start_event.set()
        for thread in threads:
            thread.join()
        raise corpus.CampaignError(f"failed to connect benchmark clients: {readiness_errors[0]}")

    campaign_start = time.monotonic()
    start_event.set()
    for thread in threads:
        thread.join()

    if errors:
        error = errors[0]
        if isinstance(error, corpus.CampaignError):
            raise error
        raise corpus.CampaignError(f"concurrent request failed: {error}") from error
    if len(results) != len(jobs):
        raise corpus.CampaignError(
            f"completed {len(results)} client request(s), expected {len(jobs)}"
        )
    campaign_end = max(result.finished_at for result in results)
    return sorted(results, key=lambda result: result.job.index), campaign_start, campaign_end


def load_server_events(path: Path, server_instance_id: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("server_instance_id") != server_instance_id:
                    continue
                event_name = event.get("event")
                if not isinstance(event_name, str):
                    raise corpus.CampaignError(f"{path}:{line_number}: event name is missing")
                corpus.require_server_log_identity(event, event_name)
                # Step telemetry is not used for the request or throughput aggregates.
                if event_name != "prefill_step":
                    events.append(event)
    except (OSError, json.JSONDecodeError) as exc:
        raise corpus.CampaignError(f"failed to read serving events from {path}: {exc}") from exc
    return events


def sum_request_done(events: Sequence[dict[str, Any]]) -> dict[str, int | float | None]:
    prompt_tokens = 0
    completion_tokens = 0
    computed_prefill_tokens = 0
    speculative_rounds = 0
    drafted_tokens = 0
    accepted_tokens = 0
    fallback_steps = 0
    decode_tokens = 0
    for event in events:
        try:
            result = event["result"]
            speculative = event["speculative"]
            prompt_tokens += int(result["prompt_tokens"])
            request_completion_tokens = int(result["completion_tokens"])
            completion_tokens += request_completion_tokens
            decode_tokens += max(request_completion_tokens - 1, 0)
            computed_prefill_tokens += int(result["computed_prefill_tokens"])
            speculative_rounds += int(speculative["rounds"])
            drafted_tokens += int(speculative["drafted_tokens"])
            accepted_tokens += int(speculative["accepted_tokens"])
            fallback_steps += int(speculative["fallback_steps"])
        except (KeyError, TypeError, ValueError) as exc:
            raise corpus.CampaignError(f"request_done event is missing metrics: {exc}") from exc
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "decode_tokens": decode_tokens,
        "computed_prefill_tokens": computed_prefill_tokens,
        "speculative_rounds": speculative_rounds,
        "drafted_tokens": drafted_tokens,
        "accepted_tokens": accepted_tokens,
        "speculative_acceptance": (
            accepted_tokens / drafted_tokens if drafted_tokens > 0 else None
        ),
        "fallback_steps": fallback_steps,
    }


def sum_throughput(events: Sequence[dict[str, Any]]) -> dict[str, int | float | None]:
    computed_prefill_tokens = 0
    committed_decode_tokens = 0
    decode_rounds = 0
    decode_row_rounds = 0
    for event in events:
        try:
            computed_prefill_tokens += int(event["tokens"]["computed_prefill"])
            committed_decode_tokens += int(event["tokens"]["committed_decode"])
            decode_rounds += int(event["decode_batch"]["rounds"])
            decode_row_rounds += int(event["decode_batch"]["row_rounds"])
        except (KeyError, TypeError, ValueError) as exc:
            raise corpus.CampaignError(f"throughput event is missing counters: {exc}") from exc
    return {
        "computed_prefill_tokens": computed_prefill_tokens,
        "committed_decode_tokens": committed_decode_tokens,
        "decode_rounds": decode_rounds,
        "decode_row_rounds": decode_row_rounds,
        "average_decode_batch": (decode_row_rounds / decode_rounds if decode_rounds > 0 else None),
    }


def is_steady_interval(event: dict[str, Any], concurrency: int) -> bool:
    try:
        tokens = event["tokens"]
        batch = event["decode_batch"]
        scheduler = event["scheduler"]
        rounds = int(batch["rounds"])
        return (
            int(tokens["computed_prefill"]) == 0
            and rounds > 0
            and int(batch["row_rounds"]) == concurrency * rounds
            and int(scheduler["running"]) == concurrency
            and int(scheduler["prefilling"]) == 0
            and int(scheduler["decode_ready"]) == concurrency
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise corpus.CampaignError(
            f"throughput event is missing steady-state fields: {exc}"
        ) from exc


def request_done_decode_metrics(
    events: Sequence[dict[str, Any]], makespan: float
) -> dict[str, Any]:
    decode_tokens = 0
    decode_seconds = 0.0
    per_request: list[float] = []
    for event in events:
        try:
            completion = int(event["result"]["completion_tokens"])
            seconds = float(event["timings_seconds"]["decode"])
        except (KeyError, TypeError, ValueError) as exc:
            raise corpus.CampaignError(
                f"request_done event is missing decode timings: {exc}"
            ) from exc
        tokens = max(completion - 1, 0)
        decode_tokens += tokens
        decode_seconds += seconds
        if seconds <= 0.0:
            raise corpus.CampaignError("request_done decode duration is not positive")
        per_request.append(tokens / seconds)
    if makespan <= 0.0:
        raise corpus.CampaignError("campaign makespan is not positive")
    return {
        "source": "request_done",
        "intervals": 0,
        "seconds": decode_seconds / len(events),
        "committed_decode_tokens": decode_tokens,
        "decode_rounds": None,
        "decode_row_rounds": None,
        "average_decode_batch": None,
        "decode_tokens_per_second": statistics.mean(per_request),
        "per_request_decode_tokens_per_second": per_request,
        "aggregate_decode_tokens_per_second": decode_tokens / makespan,
    }


def steady_or_request_done_metrics(
    throughput: Sequence[dict[str, Any]],
    request_done: Sequence[dict[str, Any]],
    concurrency: int,
    makespan: float,
) -> dict[str, Any]:
    try:
        metrics = steady_metrics(throughput, concurrency)
        metrics["source"] = "steady_interval"
        return metrics
    except corpus.CampaignError as exc:
        if "no complete full-batch decode interval" not in str(exc):
            raise
        fallback = request_done_decode_metrics(request_done, makespan)
        fallback["steady_interval_error"] = str(exc)
        return fallback


def steady_metrics(events: Sequence[dict[str, Any]], concurrency: int) -> dict[str, int | float]:
    selected = [event for event in events if is_steady_interval(event, concurrency)]
    if not selected:
        raise corpus.CampaignError(
            f"concurrency {concurrency} produced no complete full-batch decode interval; "
            "increase --decode-tokens"
        )
    duration = sum(float(event["interval_seconds"]) for event in selected)
    tokens = sum(int(event["tokens"]["committed_decode"]) for event in selected)
    rounds = sum(int(event["decode_batch"]["rounds"]) for event in selected)
    row_rounds = sum(int(event["decode_batch"]["row_rounds"]) for event in selected)
    if duration <= 0.0 or rounds <= 0:
        raise corpus.CampaignError("steady decode interval has no measurable duration or rounds")
    return {
        "intervals": len(selected),
        "seconds": duration,
        "committed_decode_tokens": tokens,
        "decode_rounds": rounds,
        "decode_row_rounds": row_rounds,
        "average_decode_batch": row_rounds / rounds,
        "decode_tokens_per_second": tokens / duration,
    }


def client_records(results: Sequence[ClientResult], campaign_start: float) -> list[dict[str, Any]]:
    return [
        {
            "index": result.job.index,
            "case_index": result.job.case_index,
            "fixture": result.job.fixture.name,
            "seed": result.job.seed,
            "requested_output_tokens": result.job.max_tokens,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "finish_reason": result.finish_reason,
            "content_sha256": result.content_sha256,
            "reasoning_sha256": result.reasoning_sha256,
            "content_bytes": result.content_bytes,
            "reasoning_bytes": result.reasoning_bytes,
            "start_offset_seconds": result.started_at - campaign_start,
            "finish_offset_seconds": result.finished_at - campaign_start,
            "elapsed_seconds": result.elapsed_seconds,
            "first_output_seconds": (
                None
                if result.first_output_at is None
                else result.first_output_at - result.started_at
            ),
            "output_event_count": result.output_event_count,
            "max_output_gap_seconds": result.max_output_gap_seconds,
        }
        for result in results
    ]


def analyze_point(
    point: Point,
    command: Sequence[str],
    server_log: Path,
    server_start: dict[str, Any],
    weights_id: str,
    events: Sequence[dict[str, Any]],
    results: Sequence[ClientResult],
    campaign_start: float,
    campaign_end: float,
) -> dict[str, Any]:
    errors = [event for event in events if event.get("event") == "request_error"]
    if errors:
        message = errors[0].get("error", {}).get("message", "unknown request error")
        raise corpus.CampaignError(f"serving request failed: {message}")
    request_done = [event for event in events if event.get("event") == "request_done"]
    throughput = [event for event in events if event.get("event") == "throughput"]
    if len(request_done) != len(results):
        raise corpus.CampaignError(
            f"server recorded {len(request_done)} completed request(s), expected {len(results)}"
        )

    done_totals = sum_request_done(request_done)
    runtime_totals = sum_throughput(throughput)
    client_prompt = sum(result.prompt_tokens for result in results)
    client_completion = sum(result.completion_tokens for result in results)
    if (
        client_prompt != done_totals["prompt_tokens"]
        or client_completion != done_totals["completion_tokens"]
    ):
        raise corpus.CampaignError("client usage and request_done token totals differ")
    if runtime_totals["computed_prefill_tokens"] != done_totals["computed_prefill_tokens"]:
        raise corpus.CampaignError("throughput and request_done prefill token totals differ")
    if runtime_totals["committed_decode_tokens"] != done_totals["decode_tokens"]:
        raise corpus.CampaignError("throughput and request_done decode token totals differ")

    makespan = campaign_end - campaign_start
    if makespan <= 0.0:
        raise corpus.CampaignError("campaign makespan is not positive")
    metrics: dict[str, Any]
    if point.suite in WAVE_SUITES:
        if point.suite == "decode-saturation" and any(
            event.get("result", {}).get("finish_reason") != "output_limit" for event in request_done
        ):
            raise corpus.CampaignError("decode-saturation request stopped before its output limit")
        metrics = {
            "wave_makespan_seconds": makespan,
            "wave_decode_tokens_per_second": int(done_totals["decode_tokens"]) / makespan,
            "steady": steady_or_request_done_metrics(
                throughput, request_done, point.concurrency, makespan
            ),
        }
    else:
        metrics = {
            "makespan_seconds": makespan,
            "requests_per_second": len(results) / makespan,
            "computed_prefill_tokens_per_second": (
                int(done_totals["computed_prefill_tokens"]) / makespan
            ),
            "decode_tokens_per_second": int(done_totals["decode_tokens"]) / makespan,
        }

    return {
        "artifact_type": POINT_ARTIFACT_TYPE,
        "schema_version": SCHEMA_VERSION,
        "target": point.target,
        "weights_id": weights_id,
        "model": point.model_id,
        "artifact_path": str(point.artifact),
        "speculative_mode": point.speculative_mode,
        "speculative_backend": point.speculative_backend,
        "draft_tokens": point.draft_tokens,
        "adaptive_draft": point.adaptive_draft,
        "forced_draft_tokens": point.forced_draft_tokens,
        "kv_dtype": point.kv_dtype,
        "sampling_mode": point.sampling_mode,
        "suite": point.suite,
        "streaming": point.streaming,
        "workload_order": workload_order(point),
        "concurrency": point.concurrency,
        "request_count": len(results),
        "command": list(command),
        "server_log": str(server_log),
        "engine": server_start.get("engine", {}),
        "memory": server_start.get("memory", {}),
        "environment": server_start.get("environment", {}),
        "totals": done_totals,
        "decode_batch": {
            "rounds": runtime_totals["decode_rounds"],
            "row_rounds": runtime_totals["decode_row_rounds"],
            "average_size": runtime_totals["average_decode_batch"],
        },
        "metrics": metrics,
        "requests": client_records(results, campaign_start),
    }


def run_point(
    serve: Path,
    point: Point,
    fixtures: dict[str, corpus.Fixture],
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    jobs = build_jobs(point, fixtures, args)
    server_log = output_dir / "server" / f"{point.key}.jsonl"
    command = server_command(serve, point, server_log, args)
    print(
        f"start {point.target}/{point.speculative_mode}/{point.suite} "
        f"C={point.concurrency} requests={len(jobs)} "
        f"order={workload_order_label(point, getattr(args, 'seed_block', 0))}",
        flush=True,
    )

    # The server appends to its speculation log, so a rerun point must not inherit an earlier
    # attempt's session.
    stale_log = chain_log_path(point, server_log, args)
    if stale_log is not None:
        stale_log.unlink(missing_ok=True)
    with corpus.RunningServer(command, "127.0.0.1", args.port, server_log) as server:
        server_start = server.wait_until_ready()
        server_instance_id, weights_id = validate_server_start(server_start, point, args)
        results, campaign_start, campaign_end = run_clients(point, jobs, args.port)

    events = load_server_events(server_log, server_instance_id)
    report = analyze_point(
        point,
        command,
        server_log,
        server_start,
        weights_id,
        events,
        results,
        campaign_start,
        campaign_end,
    )
    report["seed_block"] = getattr(args, "seed_block", 0)
    if getattr(args, "saturation_panel", None) is not None:
        report["saturation_panel_sha256"] = hashlib.sha256(
            args.saturation_panel.expanduser().read_bytes()
        ).hexdigest()
    report["workload_order"] = workload_order(point, report["seed_block"])
    log_path = chain_log_path(point, server_log, args)
    if log_path is not None:
        report["speculation_log"] = chain_log_report(
            log_path,
            point,
            {"requests": len(results), "completion_tokens": report["totals"]["completion_tokens"]},
        )
    point_path = output_dir / "points" / f"{point.key}.json"
    point_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if point.suite in WAVE_SUITES:
        steady = report["metrics"]["steady"]
        batch = steady.get("average_decode_batch")
        batch_text = "n/a" if batch is None else f"{batch:.2f}"
        result_text = (
            f"decode={steady['decode_tokens_per_second']:.1f}tok/s "
            f"source={steady.get('source', 'steady_interval')} batch={batch_text}"
        )
        if point.suite == "decode-wave":
            result_text += (
                f" wave={report['metrics']['wave_decode_tokens_per_second']:.1f}tok/s "
                f"makespan={report['metrics']['wave_makespan_seconds']:.2f}s"
            )
    else:
        result_text = (
            f"makespan={report['metrics']['makespan_seconds']:.2f}s "
            f"batch={report['decode_batch']['average_size']:.2f}"
        )
    print(f"done {point.key}: {result_text} ({point_path})", flush=True)
    return report


def decode_saturation_tok_s(report: dict[str, Any]) -> float:
    steady = report["metrics"]["steady"]
    if steady.get("source") == "request_done":
        aggregate = steady.get("aggregate_decode_tokens_per_second")
        if aggregate is not None:
            return float(aggregate)
    return float(steady["decode_tokens_per_second"])


def wave_comparison_tok_s(report: dict[str, Any]) -> float:
    """The rate a wave suite's speedup compares: decode-saturation's steady rate, or a decode
    wave's whole-wave rate, whose drain (requests finishing at different times) is part of what
    the wave measures."""
    if report["suite"] == "decode-wave":
        return float(report["metrics"]["wave_decode_tokens_per_second"])
    return decode_saturation_tok_s(report)


def add_speedups(reports: Sequence[dict[str, Any]]) -> None:
    baselines: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for report in reports:
        key = (
            str(report["target"]),
            str(report["weights_id"]),
            str(report["speculative_mode"]),
            str(report["sampling_mode"]),
            str(report["suite"]),
        )
        if int(report["concurrency"]) == 1:
            baselines[key] = report

    for report in reports:
        key = (
            str(report["target"]),
            str(report["weights_id"]),
            str(report["speculative_mode"]),
            str(report["sampling_mode"]),
            str(report["suite"]),
        )
        baseline = baselines.get(key)
        if baseline is None:
            continue
        if report["suite"] in WAVE_SUITES:
            current = wave_comparison_tok_s(report)
            reference = wave_comparison_tok_s(baseline)
            report["speedup_vs_c1"] = current / reference
        else:
            current = float(report["metrics"]["makespan_seconds"])
            reference = float(baseline["metrics"]["makespan_seconds"])
            report["speedup_vs_c1"] = reference / current


SUMMARY_FIELDS = (
    "suite",
    "target",
    "weights_id",
    "speculative_mode",
    "sampling_mode",
    "corpus_order_seed",
    "concurrency",
    "request_count",
    "prompt_tokens",
    "computed_prefill_tokens",
    "decode_tokens",
    "average_decode_batch",
    "steady_seconds",
    "steady_decode_tokens_per_second",
    "wave_decode_tokens_per_second",
    "makespan_seconds",
    "requests_per_second",
    "workload_prefill_tokens_per_second",
    "workload_decode_tokens_per_second",
    "speedup_vs_c1",
)


def summary_row(report: dict[str, Any]) -> dict[str, Any]:
    row = {
        "suite": report["suite"],
        "target": report["target"],
        "weights_id": report["weights_id"],
        "speculative_mode": report["speculative_mode"],
        "sampling_mode": report["sampling_mode"],
        "corpus_order_seed": report.get("workload_order", {}).get("seed"),
        "concurrency": report["concurrency"],
        "request_count": report["request_count"],
        "prompt_tokens": report["totals"]["prompt_tokens"],
        "computed_prefill_tokens": report["totals"]["computed_prefill_tokens"],
        "decode_tokens": report["totals"]["decode_tokens"],
        "average_decode_batch": report["decode_batch"]["average_size"],
        "steady_seconds": None,
        "steady_decode_tokens_per_second": None,
        "wave_decode_tokens_per_second": None,
        "makespan_seconds": None,
        "requests_per_second": None,
        "workload_prefill_tokens_per_second": None,
        "workload_decode_tokens_per_second": None,
        "speedup_vs_c1": report.get("speedup_vs_c1"),
    }
    if report["suite"] in WAVE_SUITES:
        row["average_decode_batch"] = report["metrics"]["steady"]["average_decode_batch"]
        if row["average_decode_batch"] is None:
            row["average_decode_batch"] = report["decode_batch"]["average_size"]
        row["steady_seconds"] = report["metrics"]["steady"]["seconds"]
        row["steady_decode_tokens_per_second"] = decode_saturation_tok_s(report)
        row["wave_decode_tokens_per_second"] = report["metrics"]["wave_decode_tokens_per_second"]
        row["makespan_seconds"] = report["metrics"]["wave_makespan_seconds"]
    else:
        row["makespan_seconds"] = report["metrics"]["makespan_seconds"]
        row["requests_per_second"] = report["metrics"]["requests_per_second"]
        row["workload_prefill_tokens_per_second"] = report["metrics"][
            "computed_prefill_tokens_per_second"
        ]
        row["workload_decode_tokens_per_second"] = report["metrics"]["decode_tokens_per_second"]
    return row


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        raise corpus.CampaignError("summary contains a non-finite value")
    return value


def format_number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    header = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join((header, divider, *body))


def write_summaries(reports: Sequence[dict[str, Any]], output_dir: Path) -> None:
    rows = [summary_row(report) for report in reports]
    summary = {
        "artifact_type": SUMMARY_ARTIFACT_TYPE,
        "schema_version": SCHEMA_VERSION,
        "points": list(reports),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(
            {field: csv_value(row.get(field)) for field in SUMMARY_FIELDS} for row in rows
        )

    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            str(row["target"]),
            str(row["weights_id"]),
            str(row["speculative_mode"]),
            str(row["suite"]),
        )
        groups.setdefault(key, []).append(row)

    sections: list[str] = []
    for (target, weights_id, mode, suite), group in groups.items():
        group.sort(key=lambda row: int(row["concurrency"]))
        title = f"## {target} / {weights_id} / {mode} / {suite}"
        if suite in WAVE_SUITES:
            table = markdown_table(
                (
                    "C",
                    "Requests",
                    "Steady s",
                    "Avg batch",
                    "Steady tok/s",
                    "Makespan s",
                    "Wave tok/s",
                    "Speedup",
                ),
                [
                    (
                        str(row["concurrency"]),
                        str(row["request_count"]),
                        format_number(row["steady_seconds"]),
                        format_number(row["average_decode_batch"]),
                        format_number(row["steady_decode_tokens_per_second"], 1),
                        format_number(row["makespan_seconds"]),
                        format_number(row["wave_decode_tokens_per_second"], 1),
                        format_number(row["speedup_vs_c1"]),
                    )
                    for row in group
                ],
            )
        else:
            table = markdown_table(
                (
                    "C",
                    "Requests",
                    "Makespan s",
                    "Requests/s",
                    "Prefill tok/s",
                    "Decode tok/s",
                    "Avg batch",
                    "Speedup",
                ),
                [
                    (
                        str(row["concurrency"]),
                        str(row["request_count"]),
                        format_number(row["makespan_seconds"]),
                        format_number(row["requests_per_second"], 4),
                        format_number(row["workload_prefill_tokens_per_second"], 1),
                        format_number(row["workload_decode_tokens_per_second"], 1),
                        format_number(row["average_decode_batch"]),
                        format_number(row["speedup_vs_c1"]),
                    )
                    for row in group
                ],
            )
        sections.append(f"{title}\n\n{table}")

    corpus_order_note = ""
    if any(report["suite"] == "corpus-makespan" for report in reports):
        corpus_order_note = (
            f" Corpus-makespan uses fixed shuffle seed {CORPUS_ORDER_SEED} and ordered HTTP sends."
        )
    markdown = (
        "# Concurrent serving benchmark\n\n"
        "Steady decode rates use only complete intervals whose decode batch equals the "
        "configured concurrency; decode-wave speedups compare whole-wave rates, drain included. Corpus makespan spans simultaneous client release through the "
        f"last complete HTTP response.{corpus_order_note}\n\n" + "\n\n".join(sections) + "\n"
    )
    (output_dir / "summary.md").write_text(markdown, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    validate_args(args)
    artifacts = parse_artifacts(args.artifact)
    fixtures = corpus.load_fixtures()
    points = build_points(artifacts, args)
    output_dir = args.output.expanduser().resolve()

    serve = args.serve.expanduser().resolve()
    if not args.dry_run:
        if not serve.is_file():
            raise corpus.CampaignError(f"ninfer-serve executable not found: {serve}")
        if not os.access(serve, os.X_OK):
            raise corpus.CampaignError(f"ninfer-serve is not executable: {serve}")
        (output_dir / "server").mkdir(parents=True, exist_ok=True)
        (output_dir / "points").mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        for point in points:
            log_path = output_dir / "server" / f"{point.key}.jsonl"
            jobs = build_jobs(point, fixtures, args)
            print(
                f"# {point.key}: {len(jobs)} request(s), "
                f"order={workload_order_label(point, getattr(args, 'seed_block', 0))}"
            )
            print(shlex.join(server_command(serve, point, log_path, args)))
        return 0

    reports: list[dict[str, Any]] = []
    for point in points:
        reports.append(run_point(serve, point, fixtures, output_dir, args))

    add_speedups(reports)
    write_summaries(reports, output_dir)
    print(f"summary: {output_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except corpus.CampaignError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        raise SystemExit(130) from None
