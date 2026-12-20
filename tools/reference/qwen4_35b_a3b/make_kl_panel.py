"""Builds the deterministic KL panel of the Qwen4-35B-A3B conversion qualification.

Sixteen 2048-token rows from in-repo text at the checked-out commit: rows 0-7 are prose (the
documentation and README), rows 8-15 code (C++ and CUDA sources). Each source concatenates its
files in sorted path order, separated by a blank line, and is tokenized as one string without
special tokens; its ids are cut into consecutive 2048-token windows, of which windows
floor(i * W / 8) for i = 0..7 are kept. Writes panel.npy [16, 2048] and panel_b{0..3}.npy (rows
4b .. 4b + 3), all int32, and panel.json with the commit and window counts.

Usage: make_kl_panel.py --tokenizer TOKENIZER_JSON --out OUT_DIR
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROWS_PER_SOURCE = 8
WINDOW_TOKENS = 2048
BATCH_ROWS = 4
SOURCES = (
    ("prose", ("docs/*.md", "README.md")),
    ("code", ("src/*.cpp", "src/*.cu", "src/*.h")),
)


def git(*args):
    return subprocess.run(("git", *args), check=True, capture_output=True, text=True).stdout


def source_rows(tokenizer, pathspecs):
    paths = sorted(git("ls-files", "--", *pathspecs).split())
    text = "\n\n".join(Path(path).read_text(encoding="utf-8") for path in paths)
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    windows = len(ids) // WINDOW_TOKENS
    if windows < ROWS_PER_SOURCE:
        raise SystemExit(f"{pathspecs} yields only {windows} windows of {WINDOW_TOKENS} tokens")
    rows = [
        ids[w * WINDOW_TOKENS : (w + 1) * WINDOW_TOKENS]
        for w in (i * windows // ROWS_PER_SOURCE for i in range(ROWS_PER_SOURCE))
    ]
    return rows, {"files": len(paths), "tokens": len(ids), "windows": windows}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rows, record = [], {"commit": git("rev-parse", "HEAD").strip(), "sources": {}}
    for name, pathspecs in SOURCES:
        source, stats = source_rows(tokenizer, pathspecs)
        rows += source
        record["sources"][name] = {"pathspecs": list(pathspecs), **stats}
    panel = np.asarray(rows, dtype=np.int32)

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "panel.npy", panel)
    for batch in range(panel.shape[0] // BATCH_ROWS):
        np.save(
            args.out / f"panel_b{batch}.npy", panel[batch * BATCH_ROWS : (batch + 1) * BATCH_ROWS]
        )
    (args.out / "panel.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
