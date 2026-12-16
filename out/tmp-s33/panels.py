"""Prepare public CPython coding panels without touching a device."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.reference.deepseek_v4_1_flash.gguf_read import GGUFModel, coder_shards
from tools.reference.deepseek_v4_1_flash.tokenizer import BOS_ID, Tokenizer

parser = argparse.ArgumentParser()
parser.add_argument("gguf", type=Path)
parser.add_argument("cpython", type=Path)
parser.add_argument("out", type=Path)
a = parser.parse_args()
tok = Tokenizer.from_gguf_metadata(GGUFModel(coder_shards(a.gguf)).metadata)
a.out.mkdir(parents=True, exist_ok=True)
stdlib = a.cpython / "Lib"
modules = [path for path in sorted(stdlib.glob("*.py")) if path.is_file()]
if len(modules) < 100:
    raise SystemExit("CPython 3.12 source tree is required")


def code(path):
    return f"\n# CPython Lib/{path.name}\n" + path.read_text(encoding="utf-8")


for i, (stem, length) in enumerate(
    zip(
        ("code2k", "code4k", "code8k", "code32k", "code100k", "split4146"),
        (2048, 4096, 8192, 32768, 102400, 4146),
        strict=True,
    )
):
    ids = [BOS_ID]
    offset = i * 17
    for path in modules[offset:] + modules[:offset]:
        ids.extend(tok.encode(code(path)))
        if len(ids) >= length:
            break
    if len(ids) < length:
        raise SystemExit(f"insufficient code for {stem}")
    (a.out / f"{stem}.json").write_text(json.dumps(ids[:length]))

long = json.loads((a.out / "code100k.json").read_text())
for i in range(12):
    offset = 1 + i * 2240
    ids = [BOS_ID, *long[offset : offset + 2239]]
    (a.out / f"control{i:02d}.json").write_text(json.dumps(ids))
