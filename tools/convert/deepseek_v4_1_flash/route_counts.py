"""Compile DeepSeek-V4.1-Flash routed-expert lookup counts into the target's placement header.

Each input is a route dump directory holding `meta.json` (`layers` 40, `topk` 6) and
`routes.i16`, the int16 [tokens, 40, 6] routed-expert ids (kept-expert order, 0..191) of every
evaluated token, as the M0 llama.cpp dump tool or the parity driver's route profile writes them.
The header holds count[layer][expert], the number of tokens whose route names the expert; a token
names an expert at most once, so this is also its distinct-hit count at one column per round. The
counts are placement policy only, not model weights.

    python3 -I tools/convert/deepseek_v4_1_flash/route_counts.py \
        --dump DIR [--dump DIR ...] \
        --output src/targets/deepseek_v4_1_flash/impl/runtime/expert_route_counts.h
"""

import argparse
import hashlib
import json
import shlex
from pathlib import Path

import numpy as np

LAYERS = 40
EXPERTS = 192
TOPK = 6


def read_dump(directory: Path) -> tuple[np.ndarray, str, int]:
    meta = json.loads((directory / "meta.json").read_text())
    if meta.get("layers") != LAYERS or meta.get("topk") != TOPK:
        raise ValueError(f"{directory}: expected layers {LAYERS} and topk {TOPK}")
    raw = (directory / "routes.i16").read_bytes()
    routes = np.frombuffer(raw, dtype="<i2")
    if routes.size % (LAYERS * TOPK):
        raise ValueError(f"{directory}: routes.i16 is not whole [tokens, {LAYERS}, {TOPK}] rows")
    routes = routes.reshape(-1, LAYERS, TOPK)
    if routes.min() < 0 or routes.max() >= EXPERTS:
        raise ValueError(f"{directory}: route id outside [0, {EXPERTS})")
    counts = np.zeros((LAYERS, EXPERTS), dtype=np.uint64)
    for layer in range(LAYERS):
        counts[layer] = np.bincount(routes[:, layer].reshape(-1), minlength=EXPERTS)
    return counts, hashlib.sha256(raw).hexdigest(), routes.shape[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dump", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    counts = np.zeros((LAYERS, EXPERTS), dtype=np.uint64)
    sources = []
    for directory in args.dump:
        layer_counts, digest, tokens = read_dump(directory)
        counts += layer_counts
        sources.append(f"// {directory}/routes.i16")
        sources.append(f"//   {tokens} tokens, SHA256={digest}")
    recipe = " ".join(
        ["python3 -I tools/convert/deepseek_v4_1_flash/route_counts.py"]
        + [f"--dump {shlex.quote(str(d))}" for d in args.dump]
        + [f"--output {shlex.quote(str(args.output))}"]
    )
    lines = [
        "#pragma once",
        "",
        "// Compiled routed-expert lookup counts (tokens naming each expert, per layer); placement",
        "// policy only, not model weights. Generator: tools/convert/deepseek_v4_1_flash/route_counts.py.",
        "// Sources:",
        *sources,
        "// Recipe (join wrapped lines with spaces):",
    ]
    words, line = recipe.split(" "), "//"
    for word in words:
        if len(line) + 1 + len(word) > 99:
            lines.append(line)
            line = "//"
        line += " " + word
    lines.append(line)
    lines += [
        "",
        "#include <array>",
        "#include <cstdint>",
        "",
        "namespace ninfer::targets::deepseek_v4_1_flash {",
        "",
        f"inline constexpr std::array<std::uint64_t, {LAYERS} * {EXPERTS}> kExpertRouteCounts = {{",
    ]
    flat = [f"{int(v)}ULL," for v in counts.reshape(-1)]
    for i in range(0, len(flat), 8):
        lines.append("    " + " ".join(flat[i : i + 8]))
    lines += ["};", "", "} // namespace ninfer::targets::deepseek_v4_1_flash", ""]
    args.output.write_text("\n".join(lines))
    print(f"wrote {args.output}: {int(counts.sum())} lookups")


if __name__ == "__main__":
    main()
