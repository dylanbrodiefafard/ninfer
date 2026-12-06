"""Compile DeepSeek-V4.1-Flash routed-expert lookup counts into the target's placement header.

One kind of input, summed over its sources (the two count different rounds, a dump one column per
token and a served round every column of its batch, so they are not mixed):

- `--dump DIR`: a route dump directory holding `meta.json` (`layers` 40, `topk` 6) and
  `routes.i16`, the int16 [tokens, 40, 6] routed-expert ids (kept-expert order, 0..191) of every
  evaluated token, as the M0 llama.cpp dump tool or the parity driver's route profile writes them.
  It counts the tokens whose route names each expert; a token names an expert at most once, so
  this is also its distinct-hit count at one column per round.
- `--profile PATH`: a served `--expert-route-profile` snapshot of this identity, or a per-start
  snapshot directory (its newest snapshot, the whole start). Its `decode_lookups[40][192]` count
  the distinct hits of each decode or verification round, the quantity the placement prices at
  any batch width; give one input per serving start.

The header holds count[layer][expert]. The counts are placement policy only, not model weights.

    python3 -I tools/convert/deepseek_v4_1_flash/route_counts.py \
        (--dump DIR ... | --profile PATH ...) \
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
IDENTITY = {"model_id": "deepseek-v4.1-flash", "weights_id": "gsq-rco-coder"}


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


def read_profile(path: Path) -> tuple[np.ndarray, Path, str, int]:
    """The decode lookups of one route profile snapshot (a directory: its newest snapshot)."""
    if path.is_dir():
        # Zero-padded write sequences order the names; the newest snapshot is cumulative.
        snapshots = sorted(path.glob("routes-*.json"))
        if not snapshots:
            raise ValueError(f"{path}: no route profile snapshot")
        path = snapshots[-1]
    raw = path.read_bytes()
    profile = json.loads(raw)
    matrix = profile.get("decode_lookups")
    if (
        profile.get("version") != 1
        or profile.get("identity") != IDENTITY
        or not isinstance(matrix, list)
        or len(matrix) != LAYERS
        or any(not isinstance(layer, list) or len(layer) != EXPERTS for layer in matrix)
        or any(type(n) is not int or n < 0 for layer in matrix for n in layer)
    ):
        raise ValueError(f"{path}: not a version-1 {IDENTITY['model_id']} route profile")
    return (
        np.array(matrix, dtype=np.uint64),
        path,
        hashlib.sha256(raw).hexdigest(),
        int(profile["rounds"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dump", type=Path, action="append", default=[])
    parser.add_argument("--profile", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.dump) == bool(args.profile):
        parser.error("give --dump directories or --profile snapshots, not both")

    counts = np.zeros((LAYERS, EXPERTS), dtype=np.uint64)
    sources = []
    for directory in args.dump:
        layer_counts, digest, tokens = read_dump(directory)
        counts += layer_counts
        sources.append(f"// {directory}/routes.i16")
        sources.append(f"//   {tokens} tokens, SHA256={digest}")
    for given in args.profile:
        layer_counts, path, digest, rounds = read_profile(given)
        counts += layer_counts
        sources.append(f"// {path}")
        sources.append(f"//   {rounds} served rounds, SHA256={digest}")
    recipe = " ".join(
        ["python3 -I tools/convert/deepseek_v4_1_flash/route_counts.py"]
        + [f"--dump {shlex.quote(str(d))}" for d in args.dump]
        + [f"--profile {shlex.quote(str(p))}" for p in args.profile]
        + [f"--output {shlex.quote(str(args.output))}"]
    )
    lines = [
        "#pragma once",
        "",
        "// Compiled routed-expert lookup counts per layer (dump tokens naming each expert, or served",
        "// rounds' distinct hits); placement policy only, not model weights. Generator:",
        "// tools/convert/deepseek_v4_1_flash/route_counts.py.",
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
