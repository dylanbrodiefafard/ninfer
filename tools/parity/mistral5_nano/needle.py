"""Long-context retrieval (needle in a haystack) for the NInfer Mistral 5 Nano driver.

`build` writes a chat prompt of about --tokens tokens: distinct repository text (the tracked
documentation, then the tracked sources) with one passphrase sentence inserted at the line nearest
--depth of the way through, followed by a question asking for the passphrase, encoded with
mistral_common (Tekken v15, reasoning effort low, the lowest the model accepts). Beside OUT.i32 it
writes OUT.json with the passphrase. `check` decodes the "generated:" ids of a driver --generate log
and reports whether the answer contains the passphrase. See README.md for the commands.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from pathlib import Path

import numpy as np
from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest, ReasoningEffort
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

_REPO = Path(__file__).resolve().parents[3]
_SUFFIXES = (".md", ".h", ".cpp", ".cu", ".cuh", ".py")
_QUESTION = (
    "What is the secret passphrase for the vault mentioned in the text above? "
    "Reply with the passphrase only."
)
_WORDS = ("amber", "cobalt", "falcon", "granite", "harbor", "juniper", "lantern", "meadow")


def _corpus_lines() -> list[str]:
    files = subprocess.run(
        ["git", "ls-files", "docs", "src", "include", "tools"],
        cwd=_REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    lines: list[str] = []
    for name in sorted(files, key=lambda f: (not f.startswith("docs/"), f)):
        if name.endswith(_SUFFIXES):
            lines.extend((_REPO / name).read_text(encoding="utf-8").splitlines())
    return lines


def _beside(path: Path, suffix: str) -> Path:
    # Appends rather than replaces, so stems such as "needle-d0.5" keep their last dot.
    return path.with_name(path.name + suffix)


def _encode(tokenizer: MistralTokenizer, content: str) -> list[int]:
    request = ChatCompletionRequest(
        messages=[UserMessage(content=content)], reasoning_effort=ReasoningEffort.low
    )
    return tokenizer.encode_chat_completion(request).tokens


def build(args: argparse.Namespace) -> None:
    tokenizer = MistralTokenizer.from_file(str(args.checkpoint / "tekken.json"))
    raw = tokenizer.instruct_tokenizer.tokenizer
    rng = random.Random(args.seed)
    passphrase = f"{rng.choice(_WORDS)}-{rng.choice(_WORDS)}-{rng.randrange(1000, 10000)}"
    needle = f"The secret passphrase for the vault is {passphrase}."
    lines = _corpus_lines()
    # Per-line counts locate the cut; the final encoding is exact and trimmed if it overshoots.
    budget = args.tokens - len(_encode(tokenizer, needle + "\n\n" + _QUESTION))
    total, count = 0, 0
    for line in lines:
        cost = len(raw.encode(line + "\n", bos=False, eos=False))
        if total + cost > budget:
            break
        total += cost
        count += 1
    if count == len(lines):
        raise SystemExit(f"the corpus holds only {total} tokens")
    while True:
        haystack = lines[:count]
        at = round(args.depth * count)
        text = "\n".join([*haystack[:at], needle, *haystack[at:]])
        tokens = _encode(tokenizer, text + "\n\n" + _QUESTION)
        if len(tokens) <= args.tokens:
            break
        count -= max(1, (len(tokens) - args.tokens) // 8)
    np.asarray(tokens, dtype=np.int32).tofile(_beside(args.out, ".i32"))
    meta = {"passphrase": passphrase, "depth": args.depth, "tokens": len(tokens), "line": at}
    _beside(args.out, ".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


def check(args: argparse.Namespace) -> None:
    tokenizer = MistralTokenizer.from_file(str(args.checkpoint / "tekken.json"))
    meta = json.loads(_beside(args.prompt, ".json").read_text())
    generated = next(
        line.split(":", 1)[1].split()
        for line in args.log.read_text().splitlines()
        if line.startswith("generated:")
    )
    answer = tokenizer.decode([int(token) for token in generated])
    found = meta["passphrase"] in answer
    print(json.dumps({**meta, "found": found, "answer": answer}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    making = commands.add_parser("build", help="write a needle prompt")
    making.add_argument("--checkpoint", type=Path, required=True, help="holds tekken.json")
    making.add_argument("--tokens", type=int, required=True)
    making.add_argument("--depth", type=float, required=True, help="needle position in [0, 1]")
    making.add_argument("--seed", type=int, default=0)
    making.add_argument("--out", type=Path, required=True, help="OUT.i32 and OUT.json")
    checking = commands.add_parser("check", help="score a driver --generate log")
    checking.add_argument("--checkpoint", type=Path, required=True)
    checking.add_argument("--prompt", type=Path, required=True, help="the build --out path")
    checking.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        build(args)
    else:
        check(args)


if __name__ == "__main__":
    main()
