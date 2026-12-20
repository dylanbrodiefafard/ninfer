"""Writes tests/fixtures/frontend/mistral5_small_tekken.json: a Tekken v15 tokenizer with the
checkpoint's 1,000 special tokens (so every special ID matches the model's) and its first
`--ranks` vocabulary ranks (the 256 single bytes, then the most frequent merges). Frontend tests
build the Mistral v15 frontend from it without the 15 MB checkpoint file; token IDs of ordinary
text differ from the model's beyond the kept ranks, so it serves grammar and framing tests, not
tokenizer goldens."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tekken", type=Path, required=True, help="the checkpoint's tekken.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1024)
    args = parser.parse_args()

    source = json.loads(args.tekken.read_text(encoding="utf-8"))
    config = source["config"]
    specials = source["special_tokens"]
    if config["version"] != "v15" or len(specials) != config["default_num_special_tokens"]:
        raise SystemExit("expected a Tekken v15 file with its full special-token table")
    vocab = source["vocab"][: args.ranks]
    if [item["rank"] for item in vocab] != list(range(args.ranks)) or args.ranks <= 256:
        raise SystemExit("the vocabulary must start with consecutive ranks beyond the 256 bytes")

    small = {
        "config": {
            "pattern": config["pattern"],
            "num_vocab_tokens": len(specials) + args.ranks,
            "default_vocab_size": len(specials) + args.ranks,
            "default_num_special_tokens": len(specials),
            "version": config["version"],
        },
        "vocab": [{"rank": item["rank"], "token_bytes": item["token_bytes"]} for item in vocab],
        "special_tokens": [
            {"rank": item["rank"], "token_str": item["token_str"], "is_control": item["is_control"]}
            for item in specials
        ],
    }
    args.out.write_text(
        json.dumps(small, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
