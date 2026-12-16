"""Compile DeepSeek-V4.1-Flash routed-expert lookup counts into the target's placement header.

One kind of input (the two count different rounds, a dump one column per
token and a served round every column of its batch, so they are not mixed):

- `--dump DIR`: a route dump directory holding `meta.json` (`layers` 40, `topk` 6) and
  `routes.i16`, the int16 [tokens, 40, 6] routed-expert ids (kept-expert order, 0..191) of every
  evaluated token, as the M0 llama.cpp dump tool or the parity driver's route profile writes them.
  It counts the tokens whose route names each expert; a token names an expert at most once, so
  this is also its distinct-hit count at one column per round.
- `--profile PATH`: a served `--expert-route-profile` snapshot of this identity, or a per-start
  snapshot directory (its newest snapshot, the whole start). Its `decode_lookups[40][192]` count
  the distinct hits of each decode or verification round, the quantity the placement prices at
  any batch width; give one input per serving start. Each start's volume is discounted by
  its age relative to the newest snapshot, with a 24-hour half-life by default.

The header holds count[layer][expert]. The counts are placement policy only, not model weights.

    python3 -I tools/convert/deepseek_v4_1_flash/route_counts.py \
        (--dump DIR ... | --profile PATH ...) \
        --output src/targets/deepseek_v4_1_flash/impl/runtime/expert_route_counts.h
"""

import argparse
import hashlib
import json
import math
import re
import shlex
import sys
from array import array
from pathlib import Path

LAYERS = 40
EXPERTS = 192
TOPK = 6
IDENTITY = {"model_id": "deepseek-v4.1-flash", "weights_id": "gsq-rco-coder"}
SNAPSHOT = re.compile(r"routes-(\d+)-(\d+)\.json")
UINT64_MAX = (1 << 64) - 1
WEIGHT_SCALE = 1 << 32


def read_dump(directory: Path) -> tuple[list[int], str, int]:
    meta = json.loads((directory / "meta.json").read_text())
    if meta.get("layers") != LAYERS or meta.get("topk") != TOPK:
        raise ValueError(f"{directory}: expected layers {LAYERS} and topk {TOPK}")
    raw = (directory / "routes.i16").read_bytes()
    if not raw or len(raw) % (2 * LAYERS * TOPK):
        raise ValueError(f"{directory}: routes.i16 is not whole [tokens, {LAYERS}, {TOPK}] rows")
    routes = array("h", raw)
    if sys.byteorder != "little":
        routes.byteswap()
    counts = [0] * (LAYERS * EXPERTS)
    for index, expert in enumerate(routes):
        if not 0 <= expert < EXPERTS:
            raise ValueError(f"{directory}: route id outside [0, {EXPERTS})")
        counts[(index // TOPK % LAYERS) * EXPERTS + expert] += 1
    return counts, hashlib.sha256(raw).hexdigest(), len(routes) // (LAYERS * TOPK)


def read_profile(path: Path) -> tuple[list[int], Path, str, int, int]:
    """Read the highest write sequence of one start, or a named snapshot of that start."""
    if path.is_dir():
        snapshots = [p for p in path.iterdir() if SNAPSHOT.fullmatch(p.name)]
        if not snapshots:
            raise ValueError(f"{path}: no route profile snapshot")
        path = max(snapshots, key=lambda p: int(p.name.split("-")[1]))
    match = SNAPSHOT.fullmatch(path.name)
    if match is None:
        raise ValueError(f"{path}: expected routes-SEQUENCE-UNIXTIME.json")
    raw = path.read_bytes()
    profile = json.loads(raw)
    matrix = profile.get("decode_lookups")
    rounds = profile.get("rounds")
    if (
        profile.get("version") != 1
        or profile.get("identity") != IDENTITY
        or not isinstance(matrix, list)
        or len(matrix) != LAYERS
        or any(not isinstance(layer, list) or len(layer) != EXPERTS for layer in matrix)
        or type(rounds) is not int
        or rounds < 0
        or any(type(n) is not int or not 0 <= n <= UINT64_MAX for layer in matrix for n in layer)
    ):
        raise ValueError(f"{path}: not a version-1 {IDENTITY['model_id']} route profile")
    return (
        [n for layer in matrix for n in layer],
        path,
        hashlib.sha256(raw).hexdigest(),
        rounds,
        int(match[2]),
    )


def merge_profiles(paths: list[Path], half_life_hours: float) -> tuple[list[int], list[str]]:
    if not math.isfinite(half_life_hours) or half_life_hours <= 0:
        raise ValueError("profile half-life must be finite and positive")
    profiles = sorted((read_profile(path) for path in paths), key=lambda p: (p[4], p[1]))
    if len({p[1].resolve().parent for p in profiles}) != len(profiles):
        raise ValueError("give only one cumulative snapshot per serving start")
    newest = max(p[4] for p in profiles)
    total = [0] * (LAYERS * EXPERTS)
    sources = []
    for matrix, path, digest, rounds, timestamp in profiles:
        weight = math.exp2(-(newest - timestamp) / (3600 * half_life_hours))
        # A fixed-point weight preserves full integer counts at weight 1 and rounds only
        # once after summing all sources. Use wide integers for intermediate products.
        fixed_weight = round(weight * WEIGHT_SCALE)
        for record, count in enumerate(matrix):
            total[record] += count * fixed_weight
        sources.extend(
            (f"// {path}", f"//   {rounds} rounds, weight={weight:.6f}, SHA256={digest}")
        )
    total = [(n + WEIGHT_SCALE // 2) // WEIGHT_SCALE for n in total]
    if max(total) > UINT64_MAX or not any(total):
        raise ValueError("weighted profiles must have nonzero lookups fitting uint64 per record")
    return total, sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dump", type=Path, action="append", default=[])
    parser.add_argument("--profile", type=Path, action="append", default=[])
    parser.add_argument("--profile-half-life-hours", type=float, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.dump) == bool(args.profile):
        parser.error("give either --dump directories or --profile snapshots")

    counts = [0] * (LAYERS * EXPERTS)
    sources = []
    for directory in args.dump:
        layer_counts, digest, tokens = read_dump(directory)
        counts = [a + b for a, b in zip(counts, layer_counts, strict=True)]
        sources.append(f"// {directory}/routes.i16")
        sources.append(f"//   {tokens} tokens, SHA256={digest}")
    if args.profile:
        try:
            counts, sources = merge_profiles(args.profile, args.profile_half_life_hours)
        except ValueError as error:
            parser.error(str(error))
    recipe = " ".join(
        ["python3 -I tools/convert/deepseek_v4_1_flash/route_counts.py"]
        + [f"--dump {shlex.quote(str(d))}" for d in args.dump]
        + [f"--profile {shlex.quote(str(p))}" for p in args.profile]
        + ([f"--profile-half-life-hours {args.profile_half_life_hours:g}"] if args.profile else [])
        + [f"--output {shlex.quote(str(args.output))}"]
    )
    lines = [
        "#pragma once",
        "",
        "// Compiled routed-expert lookup counts per layer (dump tokens naming each expert, or served",
        "// rounds' age-weighted distinct hits); placement policy only, not model weights. Generator:",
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
    flat = [f"{int(v)}ULL," for v in counts]
    for i in range(0, len(flat), 8):
        lines.append("    " + " ".join(flat[i : i + 8]))
    lines += ["};", "", "} // namespace ninfer::targets::deepseek_v4_1_flash", ""]
    args.output.write_text("\n".join(lines))
    print(f"wrote {args.output}: {sum(counts)} lookups")


if __name__ == "__main__":
    main()
