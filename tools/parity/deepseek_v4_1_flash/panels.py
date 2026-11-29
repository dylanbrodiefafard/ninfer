"""Build the DeepSeek-V4.1-Flash model-gate panels (P3 short, P4 long) as token-id JSON files.

Input is one or more JSON-lines corpora of `{"id": ..., "text": ...}` records of coding text (agent
conversations rendered in the identity's chat format, or source code); special-token spans in the
text are recognised, as the reference tokenizer does. Every panel sequence starts with BOS:

- P3 (`--short-count` sequences of `--short-tokens`): BOS followed by a slice of one record, taken
  after the record's first `--short-offset` tokens so that the shared system prompt of templated
  conversations is not repeated in every sequence.
- P4 (one sequence of `--long-tokens`): BOS followed by the records that P3 did not use,
  concatenated in corpus order without their own leading BOS.

Run from the repository root:

    python3 -m tools.parity.deepseek_v4_1_flash.panels \
        --gguf-dir /home/battlefront/ai/deepseek-v4.1-flash-gsq-rco-coder-gguf \
        --corpus teacher.jsonl gen.jsonl --out-dir panels/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.reference.deepseek_v4_1_flash.gguf_read import GGUFModel, coder_shards
from tools.reference.deepseek_v4_1_flash.tokenizer import BOS_ID, Tokenizer


def encode_body(tok: Tokenizer, text: str) -> list[int]:
    """Token ids of a record without a leading BOS."""
    ids = tok.encode(text)
    return ids[1:] if ids and ids[0] == BOS_ID else ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gguf-dir", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--short-count", type=int, default=8)
    parser.add_argument("--short-tokens", type=int, default=1024)
    parser.add_argument("--short-offset", type=int, default=1024)
    parser.add_argument("--long-tokens", type=int, default=40960)
    args = parser.parse_args()

    tok = Tokenizer.from_gguf_metadata(GGUFModel(coder_shards(args.gguf_dir)).metadata)
    records = [
        json.loads(line)
        for corpus in args.corpus
        for line in corpus.read_text().splitlines()
        if line.strip()
    ]
    bodies = [(r["id"], encode_body(tok, r["text"])) for r in records]

    body = args.short_tokens - 1
    short, used = [], set()
    for name, ids in bodies:
        if len(short) == args.short_count:
            break
        if len(ids) < args.short_offset + body:
            continue
        short.append({"id": name, "offset": args.short_offset})
        short[-1]["token_ids"] = [BOS_ID, *ids[args.short_offset : args.short_offset + body]]
        used.add(name)
    if len(short) < args.short_count:
        raise SystemExit(f"only {len(short)} records hold {args.short_offset + body} tokens")

    long_ids, sources = [BOS_ID], []
    for name, ids in bodies:
        if name in used or len(long_ids) >= args.long_tokens:
            continue
        long_ids.extend(ids[: args.long_tokens - len(long_ids)])
        sources.append(name)
    if len(long_ids) < args.long_tokens:
        raise SystemExit(f"the unused records hold only {len(long_ids)} tokens")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for i, seq in enumerate(short):
        (args.out_dir / f"p3_{i}.json").write_text(json.dumps(seq["token_ids"]))
    (args.out_dir / "p4.json").write_text(json.dumps(long_ids))
    manifest = {
        "corpus": [str(c) for c in args.corpus],
        "p3": [
            {"id": s["id"], "offset": s["offset"], "tokens": len(s["token_ids"])} for s in short
        ],
        "p4": {"sources": sources, "tokens": len(long_ids)},
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
