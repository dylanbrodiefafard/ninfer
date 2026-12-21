"""Rank 1214 Engram rows by private traffic and evaluate them on later decode spans."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import mmap
import os
import re
import resource
import struct
from collections import Counter
from contextlib import ExitStack, closing
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer

from tools.convert.deepseek_v4_1_flash.engram_tier import ROW_BYTES

from .engram import (
    COLUMNS,
    MAX_NGRAM,
    NUM_EMBEDDINGS,
    build_compressed_token_map,
    derive_constants,
    hash_rows,
)

ROWS = sum(NUM_EMBEDDINGS)
# The 1017 and 1214 serving artifacts have byte-identical BPE vocabularies and
# addressing tensors; derivation from this native tokenizer reproduces those tensors.
TOKENIZER_1214_SHA256 = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
ARTIFACT_BINDING = (
    "tensor-sha256-v1:83cf600a6b99aad01c3b3f48cfc189b4d16f9f38138fed7ca8c26f955e6e1cad"
)

WEIGHTS = (0, 0.1, 0.25, 0.5)
DECODE_WEIGHT = 4
CAPACITIES = (4, 8)
SCAN_ROWS = 4 << 20
HASH_TOKENS = 1 << 16
RUN_ENTRY = struct.Struct("<dI")
RUN_DTYPE = np.dtype([("score", "<f8"), ("row", "<u4")])
MAX_ADDRESS_BYTES = 4 << 30
EVENT_TYPE = re.compile(rb'^\s*\{\s*"type"\s*:\s*"([a-z_]+)"')
ROLES = {"system", "user", "toolResult", "assistant"}
WORK_CAL1_FROM = datetime.fromisoformat("2026-12-18T15:30:00+00:00")
WORK_B_FROM = datetime.fromisoformat("2026-12-21T14:55:00+00:00")
TRAFFIC_SOURCES = ("work_1017", "work_1214_cal1", "work_1214_b", "hosted_1214")


def parse_date(value: str) -> datetime:
    date = datetime.fromisoformat(value)
    return date.replace(tzinfo=UTC) if date.tzinfo is None else date


def records(path: Path, events: set[bytes]):
    with path.open("rb") as stream:
        for line in stream:
            kind = EVENT_TYPE.match(line[:128])
            if kind and kind[1] not in events:
                continue
            try:
                value = json.loads(line)
            except (ValueError, UnicodeError):
                continue  # Some event journals carry non-JSON header lines.
            if isinstance(value, dict) and str(value.get("type", "")).encode() in events:
                yield value


def sessions(private, roots):
    paths = {path.resolve() for root in roots for path in root.rglob("*.jsonl")}
    if any(not path.is_relative_to(private) for path in paths):
        raise ValueError("traffic files cannot link outside the private root")
    for path in sorted(paths):
        with closing(records(path, {b"session", b"message", b"message_end"})) as stream:
            first = next(stream, {})
        if first.get("type") == "session":
            yield parse_date(first["timestamp"]), path


def model_alias(message):
    return f"{message.get('provider', '')}:{message.get('model', '')}"


def load_messages(path, aliases):
    messages = []
    journal = False
    for event in records(path, {b"message", b"message_end"}):
        message = event.get("message")
        if not isinstance(message, dict) or message.get("role") not in ROLES:
            continue
        # Some captures include both the streamed final and the persisted message.
        if event["type"] == "message_end" and not journal:
            journal = True
            messages.clear()
        if not journal or event["type"] == "message_end":
            messages.append((message, event.get("timestamp")))
    assistants = [model_alias(m) for m, _ in messages if m["role"] == "assistant"]
    return messages if assistants and all(alias in aliases for alias in assistants) else []


def traffic_source(hosted, stamp):
    if hosted:
        return "hosted_1214"
    if stamp >= WORK_B_FROM:
        return "work_1214_b"
    return "work_1214_cal1" if stamp >= WORK_CAL1_FROM else "work_1017"


def native_tokenizer(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TOKENIZER_1214_SHA256:
        raise ValueError("expected the native 1214 tokenizer JSON")
    token_map, _ = build_compressed_token_map(path)
    return Tokenizer.from_buffer(raw), derive_constants(np.asarray(token_map))


def parts(message):
    content = message.get("content")
    if isinstance(content, str):
        return content, "", []
    text, reasoning, calls = [], [], []
    for block in content or []:
        if not isinstance(block, dict):
            continue
        match block.get("type"):
            case "text":
                text.append(block.get("text", ""))
            case "thinking":
                reasoning.append(block.get("thinking", ""))
            case "toolCall":
                calls.append(block)
    return "\n".join(text), "\n".join(reasoning), calls


def render_calls(calls):
    invocations = []
    for call in calls:
        args = call.get("arguments", {})
        if not isinstance(args, dict):
            args = {"arguments": args}
        params = []
        for key, value in args.items():
            typ = "true" if isinstance(value, str) else "false"
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            params.append(
                f'<｜DSML｜ parameter name="{key}" string="{typ}">{text}</｜DSML｜ parameter>'
            )
        invocations.append(
            f'<｜DSML｜ invoke name="{call["name"]}">\n'
            + "\n".join(params)
            + "\n</｜DSML｜ invoke>"
        )
    return "\n\n<｜DSML｜ calls>\n" + "\n".join(invocations) + "\n</｜DSML｜ calls>"


def spans(messages, session_date, cutoff, hosted):
    """Attribute pending input to the serving checkpoint that generated its assistant turn."""
    heldout = session_date >= cutoff
    previous = ""
    pending = []
    for message, event_date in messages:
        role = message["role"]
        text, reasoning, calls = parts(message)
        if role == "assistant":
            stamp = message.get("timestamp")
            if isinstance(stamp, (int, float)):
                stamp = datetime.fromtimestamp(stamp / 1000, tz=UTC)
            else:
                stamp = parse_date(event_date) if event_date else session_date
            source = traffic_source(hosted, stamp)
            active = (stamp >= cutoff) == heldout
            if not (text or reasoning or calls):
                continue
            thinking = bool(reasoning)
            pending.append("<｜Assistant｜>" + ("<think>" if thinking else "</think>"))
            for prompt in pending:
                yield prompt, "prompt" if active else "history", source
            pending.clear()
            body = (reasoning + "</think>" if thinking else "") + text
            if calls:
                body += render_calls(calls)
            yield body, "decode" if active else "history", source
            # The sampled stop is not a decode input, but does condition any next prompt.
            yield "<｜end▁of▁sentence｜>", "history", source
        elif role == "system" and text:
            pending.append("<｜System｜>" + text)
        elif role in {"user", "toolResult"} and text:
            lead = "\n\n" if previous in {"user", "toolResult"} else "<｜User｜>"
            if role == "toolResult":
                text = "<tool_result>" + text + "</tool_result>"
            pending.append(lead + text)
        previous = role


def cap_address_space():
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = min(n for n in (soft, hard, MAX_ADDRESS_BYTES) if n != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


class RowCounts:
    def __init__(self, consts, path):
        self.consts = consts
        self.path = path
        self.positions = 0
        self.batches = []
        self.pending = 0
        with path.open("xb") as stream:
            stream.truncate(ROWS * 4)

    def add(self, ids, history, weight=1):
        self.positions += len(ids) * weight
        if self.positions > np.iinfo(np.uint32).max:
            raise OverflowError("weighted position count does not fit uint32")
        for start in range(0, len(ids), HASH_TOKENS):
            batch = ids[start : start + HASH_TOKENS]
            self.batches.append((hash_rows(self.consts, batch, history), weight))
            self.pending += len(batch)
            if self.pending >= HASH_TOKENS:
                self.flush()
            history = (history + batch)[1 - MAX_NGRAM :]

    def flush(self):
        if not self.batches:
            return
        weights = np.concatenate(
            [np.full(rows.shape[0], w, dtype=np.uint32) for rows, w in self.batches]
        )
        with self.path.open("r+b", buffering=0) as stream:
            for (module, head), off in np.ndenumerate(self.consts.offsets):
                size = int(self.consts.primes[module, head])
                start = int(off) * 4
                aligned = start - start % mmap.ALLOCATIONGRANULARITY
                with mmap.mmap(stream.fileno(), start - aligned + size * 4, offset=aligned) as buf:
                    counts = np.ndarray(size, dtype="<u4", buffer=buf, offset=start - aligned)
                    indices = np.concatenate([r[:, module, head] for r, _ in self.batches]) - off
                    np.add.at(counts, indices, weights)
                    del counts
        self.batches.clear()
        self.pending = 0


def traffic(tokenizer, sources, cutoff, aliases, train, evaluate):
    seen = set()
    stats = {split: {s: Counter() for s in TRAFFIC_SOURCES} for split in ("train", "heldout")}
    for session_date, path, hosted in sorted(sources):
        messages = load_messages(path, aliases[hosted])
        if not messages:
            continue
        heldout = session_date >= cutoff
        split = stats["heldout" if heldout else "train"]
        history = [0]  # BOS is never a decode lookup.
        encoded_spans = spans(messages, session_date, cutoff, hosted)
        while batch := list(islice(encoded_spans, 16)):
            encodings = tokenizer.encode_batch(
                [text for text, _, _ in batch], add_special_tokens=False
            )
            for (_, kind, source), encoding in zip(batch, encodings, strict=True):
                ids = encoding.ids
                if kind != "history" and (not heldout or kind == "decode"):
                    # Last three IDs fully determine the span's incoming Engram state.
                    key = hashlib.blake2b(
                        np.asarray([*history, -1, *ids], dtype="<i4").tobytes(), digest_size=16
                    ).digest()
                    # Do not alias prompt and decode observations of the same text.
                    item = (kind, key)
                    if item not in seen:
                        seen.add(item)
                        split[source][kind] += len(ids)
                        if heldout:
                            evaluate.add(ids, history)
                        else:
                            train.add(ids, history, DECODE_WEIGHT if kind == "decode" else 1)
                    else:
                        split[source]["duplicate_tokens"] += len(ids)
                history = (history + ids)[1 - MAX_NGRAM :]
    return stats


def corpus_documents(path):
    with path.open(encoding="utf-8") as source:
        if path.suffix == ".jsonl":
            for line in source:
                yield json.loads(line)["text"]
        else:
            yield source.read()


def count_corpus(tokenizer, paths, counts):
    seen = set()
    for path in sorted(set(paths)):
        for text in corpus_documents(path):
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if not ids:
                continue
            digest = hashlib.blake2b(np.asarray(ids, dtype="<i4").tobytes()).digest()
            if digest not in seen:
                seen.add(digest)
                counts.add(ids, [0])
    if not counts.positions:
        raise ValueError("prior corpus contains no tokens")


def slot_counts(rows=ROWS, row_bytes=ROW_BYTES):
    # PagedRowStore::resident_index_bytes: uint64 bitmap + uint32 prefix per word.
    index_bytes = ((rows + 63) // 64) * 12
    return [(gib * 2**30 - index_bytes) // row_bytes for gib in CAPACITIES]


def write_runs(directory, train, priors, weight, limit, rows=ROWS):
    with ExitStack() as stack:
        counts = stack.enter_context(train.path.open("rb"))
        sources = [
            (stack.enter_context(p.path.open("rb")), weight * train.positions / (2 * p.positions))
            for p in priors
            if weight
        ]
        for start in range(0, rows, SCAN_ROWS):
            count = min(rows - start, SCAN_ROWS)
            score = -np.fromfile(counts, dtype="<u4", count=count).astype(np.float64)
            for stream, factor in sources:
                score -= np.fromfile(stream, dtype="<u4", count=count) * factor
            if score.size != count:
                raise ValueError("truncated traffic counts")
            order = np.argsort(score, kind="stable")[:limit]
            run = np.empty(order.size, dtype=RUN_DTYPE)
            run["score"], run["row"] = score[order], start + order
            path = directory / f"{start}.run"
            run.tofile(path)
            yield path


def run_entries(stream):
    while block := stream.read(RUN_ENTRY.size * 4096):
        yield from RUN_ENTRY.iter_unpack(block)


def evaluate_runs(runs, heldout, slots, output):
    # Each run orders by negative score and absolute row; merge in that same total order.
    with ExitStack() as stack:
        merged = heapq.merge(*(run_entries(stack.enter_context(r.open("rb"))) for r in runs))
        with output.open("wb") as stream:
            cumulative = 0
            hits = []
            previous = 0
            for limit in slots:
                left = limit - previous
                while left:
                    take = min(left, HASH_TOKENS)
                    ids = np.fromiter((row for _, row in islice(merged, take)), dtype="<u4")
                    if ids.size != take:
                        raise ValueError("rank runs contain too few rows")
                    cumulative += int(heldout[ids].sum(dtype=np.uint64))
                    ids.tofile(stream)
                    left -= take
                hits.append(cumulative)
                previous = limit
    return hits


def main():
    cap_address_space()
    os.umask(0o077)
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production-down", action="store_true", required=True)
    for flag in ("tokenizer-json", "private-root", "out-dir"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    for origin in ("work", "hosted"):
        parser.add_argument(f"--{origin}-traffic", action="append", type=Path, default=[])
        parser.add_argument(
            f"--{origin}-alias", action="append", default=[], metavar="PROVIDER:MODEL"
        )
    parser.add_argument("--holdout-from", type=parse_date, required=True)
    parser.add_argument("--english", action="append", type=Path, default=[])
    parser.add_argument("--code", action="append", type=Path, default=[])
    args = parser.parse_args()
    private = args.private_root.resolve(strict=True)
    roots = [*args.work_traffic, *args.hosted_traffic]
    if not roots or any(not path.is_dir() for path in roots):
        parser.error("supply existing work and/or hosted traffic roots")
    if any(not path.resolve().is_relative_to(private) for path in [*roots, args.out_dir]):
        parser.error("traffic roots and output must be below --private-root")
    if bool(args.english) != bool(args.code):
        parser.error("supply both prior corpora or neither")
    sources, aliases = [], {}
    for hosted, paths, names in (
        (False, args.work_traffic, args.work_alias),
        (True, args.hosted_traffic, args.hosted_alias),
    ):
        if paths and not names:
            parser.error("each supplied traffic source needs its exact provider:model aliases")
        aliases[hosted] = set(names)
        sources.extend((date, path, hosted) for date, path in sessions(private, paths))
    if len(sources) != len({path for _, path, _ in sources}):
        parser.error("work and hosted traffic cannot share files")
    args.out_dir.mkdir(mode=0o700)
    slots, hits = slot_counts(), {}
    tokenizer, consts = native_tokenizer(args.tokenizer_json)
    with TemporaryDirectory(dir=args.out_dir) as tmp:
        work = Path(tmp)
        train = RowCounts(consts, work / "train.u32")
        evaluate = RowCounts(consts, args.out_dir / "heldout-lookups.u32")
        stats = traffic(tokenizer, sources, args.holdout_from, aliases, train, evaluate)
        if not (any(s["decode"] for s in stats["train"].values()) and evaluate.positions):
            raise ValueError("both time splits must contain matching decode traffic")
        train.flush()
        evaluate.flush()
        print("Traffic token counts:", json.dumps(stats), flush=True)
        priors = []
        if args.english:
            for name, paths in (("english", args.english), ("code", args.code)):
                prior = RowCounts(consts, work / f"{name}.u32")
                count_corpus(tokenizer, paths, prior)
                prior.flush()
                priors.append(prior)
        denominator = evaluate.positions * 2 * COLUMNS
        heldout = np.memmap(evaluate.path, mode="r", dtype="<u4", shape=(ROWS,))
        winner, best = None, (-1, -1)
        for w in WEIGHTS:
            if w and not priors:
                hits[str(w)] = None
                continue
            with TemporaryDirectory(dir=work) as tmp_runs:
                runs = list(write_runs(Path(tmp_runs), train, priors, w, max(slots)))
                candidate = work / "candidate.u32"
                hits[str(w)] = evaluate_runs(runs, heldout, slots, candidate)
                if tuple(hits[str(w)]) > best:
                    winner, best = w, tuple(hits[str(w)])
                    candidate.replace(args.out_dir / "ranked-rows.u32")
                print(f"w={w} hits: {hits[str(w)]}", flush=True)
        del heldout
    report = {
        "artifact_binding": ARTIFACT_BINDING,
        "holdout_from_utc": args.holdout_from.isoformat(),
        "traffic_tokens": stats,
        "verified_shared_1017_tokenizer_and_rows": True,
        "prompt_weight": 1,
        "decode_weight": DECODE_WEIGHT,
        "prior_tokens_english_code": [prior.positions for prior in priors],
        "capacity_gib": CAPACITIES,
        "resident_slots": slots,
        "admitted_rows": {w: None if result is None else slots for w, result in hits.items()},
        "heldout_decode_lookups": denominator,
        "hits": hits,
        "hit_rates": {
            k: None if v is None else [n / denominator for n in v] for k, v in hits.items()
        },
        "selected_w": winner,
        "ranked_rows": max(slots),
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
