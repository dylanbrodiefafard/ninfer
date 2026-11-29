"""Engram row popularity from local coding traffic, and the RAM-tier hit-rate curve (plan §2.5, Q7).

Engram row ids depend only on token ids, so counting the rows that local agent transcripts and
source trees hash to measures row popularity without running the model. Each document is
tokenized into a chat-like stream (BOS, then per message its role token and text; EOS after an
assistant message) and hashed with `engram.hash_rows`; every position contributes 24 rows per
Engram layer. Documents are split by a stable hash of their path into a ranking half and a
held-out half, so the curve reports out-of-sample hit rates (a ranking learned from one half of the
traffic, scored on the other) next to the in-sample ones.

Outputs in --out-dir (local only: the corpus is private):
- `counts_rank.u32.npy`, `counts_heldout.u32.npy`: uint32 counts per table row (`.npy`)
  (768,022,850 rows each), the sum of which is the full corpus count for the hot-row section;
- `summary.json`: corpus sizes, distinct rows and the hit-rate curves by capacity.

Tokenization uses HF `tokenizers` on the base `tokenizer.json` for speed, after checking the
reference tokenizer (built from the GGUF) against it on `--verify-bytes` of the corpus text.

    python3 -m tools.reference.deepseek_v4_1_flash.engram_counts \
        --tokenizer-json PATH --gguf-dir DIR --out-dir DIR \
        --repo . --claude-projects ~/.claude/projects --pi-sessions ~/.pi/agent/sessions
"""

import os

os.environ.setdefault("RAYON_NUM_THREADS", "8")

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from .engram import COLUMNS, ENGRAM_LAYERS, NUM_EMBEDDINGS, EngramConstants, hash_rows
from .gguf_read import GGUFModel, coder_shards
from .tokenizer import BOS_ID, EOS_ID, Tokenizer

TOTAL_ROWS = sum(NUM_EMBEDDINGS)
ROW_BYTES = 144
ROLE_TOKENS = {"system": "<｜System｜>", "user": "<｜User｜>", "assistant": "<｜Assistant｜>"}
TEXT_KEYS = {"text", "thinking", "content", "input", "arguments", "output", "result"}
CAPACITIES_GIB = (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 103)


def _texts(node, out):
    if isinstance(node, str):
        if node:
            out.append(node)
    elif isinstance(node, list):
        for item in node:
            _texts(item, out)
    elif isinstance(node, dict):
        for key, value in node.items():
            if key not in TEXT_KEYS:
                continue
            if key in ("input", "arguments") and not isinstance(value, str):
                out.append(json.dumps(value, ensure_ascii=False))
            else:
                _texts(value, out)


def transcript_messages(path: Path):
    """(role, text) per message of a Claude Code or pi session transcript (JSON lines)."""
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            msg = record.get("message") if isinstance(record, dict) else None
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            role = role if role in ROLE_TOKENS else "user"  # tool results and others read as input
            pieces: list[str] = []
            _texts(msg.get("content"), pieces)
            if pieces:
                yield role, "\n".join(pieces)


def repo_documents(root: Path):
    files = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True
    ).stdout.split(b"\0")
    for name in files:
        if not name:
            continue
        path = root / name.decode()
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        yield str(path), [("user", text)]


def transcript_documents(root: Path):
    for path in sorted(root.rglob("*.jsonl")):
        messages = list(transcript_messages(path))
        if messages:
            yield str(path), messages


def heldout(doc_id: str) -> bool:
    return hashlib.sha1(doc_id.encode()).digest()[0] & 1 == 1


class Counter:
    """Per-row counts of one split, accumulated per table column with bincount."""

    def __init__(self, path: Path, consts: EngramConstants):
        self.counts = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.uint32, shape=(TOTAL_ROWS,)
        )
        self.consts = consts
        self.pending: list[np.ndarray] = []
        self.pending_tokens = 0
        self.tokens = 0

    def add(self, rows: np.ndarray):
        self.pending.append(rows.astype(np.uint32))  # every row id is below 2^30
        self.pending_tokens += rows.shape[0]
        self.tokens += rows.shape[0]
        if self.tokens >= 2**32:
            raise OverflowError("split too large for uint32 row counts")
        if self.pending_tokens >= 8_000_000:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        rows = np.concatenate(self.pending)  # [N, 2, 24]
        self.pending, self.pending_tokens = [], 0
        # A row count never exceeds the split's positions, which add() keeps below 2^32.
        for e in range(len(ENGRAM_LAYERS)):
            for c in range(COLUMNS):
                off, prime = int(self.consts.offsets[e, c]), int(self.consts.primes[e, c])
                hist = np.bincount(rows[:, e, c] - np.uint32(off), minlength=prime)
                self.counts[off : off + prime] += hist.astype(np.uint32)


def hit_curve(rank_counts: np.ndarray, eval_counts: np.ndarray, module_split: int):
    """Hit rate of a tier holding the top-N rows by rank_counts, scored on eval_counts. Rows are
    ranked by count, module 0 (rows below module_split) ahead of module 1 on equal counts; the
    order inside one (count, module) group is arbitrary, so a partially taken group contributes
    its proportional share of hits. Rows never seen in the ranking counts come last."""
    groups = []  # (count, module, rows, eval hits)
    for module, part in enumerate((slice(0, module_split), slice(module_split, rank_counts.size))):
        c = np.asarray(rank_counts[part])
        rows = np.bincount(c)
        hits = np.bincount(c, weights=np.asarray(eval_counts[part], dtype=np.float64))
        for value in np.flatnonzero(rows):
            groups.append((int(value), module, int(rows[value]), float(hits[value])))
    seen = sorted((g for g in groups if g[0] > 0), key=lambda g: (-g[0], g[1]))
    unseen_rows = sum(g[2] for g in groups if g[0] == 0)
    unseen_hits = sum(g[3] for g in groups if g[0] == 0)
    total = sum(g[3] for g in groups)
    curve = []
    for gib in CAPACITIES_GIB:
        n = int(gib * 2**30 // ROW_BYTES)
        got, left = 0.0, n
        for _, _, rows, hits in seen:
            take = min(left, rows)
            got += hits * take / rows
            left -= take
            if left == 0:
                break
        if left and unseen_rows:
            got += unseen_hits * min(left, unseen_rows) / unseen_rows
        curve.append({"capacity_gib": gib, "rows": n, "hit_rate": got / total if total else 0.0})
    return curve


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--gguf-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path, action="append", default=[])
    parser.add_argument("--claude-projects", type=Path, action="append", default=[])
    parser.add_argument("--pi-sessions", type=Path, action="append", default=[])
    parser.add_argument("--verify-bytes", type=int, default=32 << 20)
    parser.add_argument(
        "--max-documents", type=int, default=0, help="stop after N documents (0: all)"
    )
    args = parser.parse_args()

    from tokenizers import Tokenizer as HFTokenizer

    model = GGUFModel(coder_shards(args.gguf_dir))
    consts = EngramConstants.from_gguf_metadata(model.metadata)
    ref = Tokenizer.from_gguf_metadata(model.metadata)
    hf = HFTokenizer.from_file(str(args.tokenizer_json))
    role_ids = {role: ref.added[tok] for role, tok in ROLE_TOKENS.items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        "rank": Counter(args.out_dir / "counts_rank.u32.npy", consts),
        "heldout": Counter(args.out_dir / "counts_heldout.u32.npy", consts),
    }
    sources = [("repo", repo_documents(r)) for r in args.repo]
    sources += [("claude", transcript_documents(r)) for r in args.claude_projects]
    sources += [("pi", transcript_documents(r)) for r in args.pi_sessions]

    verified = {"bytes": 0, "texts": 0, "mismatches": 0}
    stats = {"documents": 0, "messages": 0, "text_bytes": 0, "by_source": {}}
    t0 = time.time()
    for kind, docs in sources:
        src = stats["by_source"].setdefault(kind, {"documents": 0, "tokens": 0})
        for doc_id, messages in docs:
            texts = [text for _, text in messages]
            encoded = hf.encode_batch(texts, add_special_tokens=False)
            ids = [BOS_ID]
            for (role, text), enc in zip(messages, encoded, strict=True):
                if verified["bytes"] < args.verify_bytes:
                    verified["bytes"] += len(text.encode("utf-8"))
                    verified["texts"] += 1
                    if ref.encode(text) != enc.ids:
                        verified["mismatches"] += 1
                ids.append(role_ids[role])
                ids.extend(enc.ids)
                if role == "assistant":
                    ids.append(EOS_ID)
                stats["text_bytes"] += len(text.encode("utf-8"))
            stats["documents"] += 1
            stats["messages"] += len(messages)
            src["documents"] += 1
            src["tokens"] += len(ids)
            splits["heldout" if heldout(doc_id) else "rank"].add(hash_rows(consts, ids))
            if stats["documents"] % 200 == 0:
                print(
                    f"{stats['documents']} docs, {sum(s.tokens for s in splits.values())} tokens, {time.time() - t0:.0f} s",
                    flush=True,
                )
            if args.max_documents and stats["documents"] >= args.max_documents:
                break
    for s in splits.values():
        s.flush()
        s.counts.flush()
    if verified["mismatches"]:
        raise SystemExit(
            f"reference tokenizer differs from HF tokenizers on {verified['mismatches']} texts"
        )

    rank, held = splits["rank"].counts, splits["heldout"].counts
    both = rank.astype(np.uint64) + held
    module_split = NUM_EMBEDDINGS[0]
    summary = {
        "corpus": stats,
        "tokenizer_check": verified,
        "tokens": {k: s.tokens for k, s in splits.items()},
        "lookups_per_token": 2 * COLUMNS,
        "distinct_rows": {
            "rank": int(np.count_nonzero(rank)),
            "heldout": int(np.count_nonzero(held)),
            "all": int(np.count_nonzero(both)),
        },
        "row_bytes_for_capacity": ROW_BYTES,
        "curve_heldout": hit_curve(rank, held, module_split),
        "curve_in_sample": hit_curve(both, both, module_split),
        "seconds": round(time.time() - t0),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(
        json.dumps({k: summary[k] for k in ("tokens", "distinct_rows", "curve_heldout")}, indent=1)
    )


if __name__ == "__main__":
    main()
