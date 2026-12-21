"""Compile DeepSeek-V4.1-Flash routed-expert lookup counts into the target's placement header.

Use one input kind; token counts and distinct served-round lookups are not mixed:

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
- `--calibration DIR --kept-experts PATH`: 1214 teacher-forced pruned counts at every
  position (one column per position), joined by source expert ID to the packed keep order.
  There is no served-round deduplication or recency weighting.
- `--full-1214 DIR`: sealed v4 full-model teacher-forced counts, indexed by source ID.
  The expanded planner restricts this prior to its selected router rows.
- `--generated-routing SUMMARY`: the 1214 pruned routing-pass summary. Only rows predicting
  assistant reasoning, visible text or a tool call are compiled, in the summary's packed keep
  order. This is the deployed one-column 1214 prior.

The header holds count[layer][expert]. The counts are placement policy only, not model weights.

    python3 -I tools/convert/deepseek_v4_1_flash/route_counts.py \
        (--dump DIR ... | --profile PATH ... | --generated-routing SUMMARY) \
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
SOURCE_EXPERTS = 384
TOPK = 6
IDENTITY = {"model_id": "deepseek-v4.1-flash", "weights_id": "gsq-rco-coder"}
SNAPSHOT = re.compile(r"routes-(\d+)-(\d+)\.json")
UINT64_MAX = (1 << 64) - 1
WEIGHT_SCALE = 1 << 32
GENERATED_ROLES = ("assistant_reasoning", "assistant_text", "assistant_tool_call")
ROLES = ("non_generated", *GENERATED_ROLES)
RoutingPass = dict[str, tuple[int, list[int]]]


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


def read_profile(path: Path) -> tuple[list[int], Path, str, int, int, tuple | None]:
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
    source_ids = profile.get("source_ids")
    keep_identity = None
    if source_ids is not None:
        checkpoint = profile.get("checkpoint")
        label = profile.get("expert_profile")
        if (
            checkpoint not in {"1017", "1214"}
            or label not in {"native", "cal1"}
            or not isinstance(source_ids, list)
            or len(source_ids) != LAYERS
            or any(
                not isinstance(row, list)
                or len(row) != EXPERTS
                or any(type(e) is not int or not 0 <= e < SOURCE_EXPERTS for e in row)
                or len(set(row)) != EXPERTS
                for row in source_ids
            )
        ):
            raise ValueError(f"{path}: does not describe a supported 192-wide placement prior")
        keep_identity = (checkpoint, label, tuple(tuple(row) for row in source_ids))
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
        keep_identity,
    )


def merge_profiles(paths: list[Path], half_life_hours: float) -> tuple[list[int], list[str]]:
    if not math.isfinite(half_life_hours) or half_life_hours <= 0:
        raise ValueError("profile half-life must be finite and positive")
    profiles = sorted((read_profile(path) for path in paths), key=lambda p: (p[4], p[1]))
    if len({p[1].resolve().parent for p in profiles}) != len(profiles):
        raise ValueError("give only one cumulative snapshot per serving start")
    if len({p[5] for p in profiles}) != 1:
        raise ValueError("cannot combine profiles with different or unverified keep identities")
    newest = max(p[4] for p in profiles)
    total = [0] * (LAYERS * EXPERTS)
    sources = []
    for matrix, path, digest, rounds, timestamp, _keep in profiles:
        weight = math.exp2(-(newest - timestamp) / (3600 * half_life_hours))
        # A fixed-point weight preserves full integer counts at weight 1 and rounds only
        # once after summing all sources. Use wide integers for intermediate products.
        fixed_weight = round(weight * WEIGHT_SCALE)
        for record, count in enumerate(matrix):
            total[record] += count * fixed_weight
        sources.extend(
            (f"// {path}", f"//   {rounds} served rounds, weight={weight:.6f}, SHA256={digest}")
        )
    total = [(n + WEIGHT_SCALE // 2) // WEIGHT_SCALE for n in total]
    if max(total) > UINT64_MAX or not any(total):
        raise ValueError("weighted profiles must have nonzero lookups fitting uint64 per record")
    return total, sources


def read_calibration(directory: Path, keep_path: Path) -> tuple[list[int], list[int], list[str]]:
    keep_data = json.loads(keep_path.read_text())
    table = keep_data.get("kept_experts", keep_data)
    if set(table) != {str(layer) for layer in range(LAYERS)}:
        raise ValueError(f"{keep_path}: expected keep IDs for layers 0..{LAYERS - 1}")
    counts = []
    kept = []
    tokens = 0
    for layer in range(LAYERS):
        ids = table[str(layer)]
        if (
            len(ids) != EXPERTS
            or any(type(i) is not int or not 0 <= i < SOURCE_EXPERTS for i in ids)
            or sorted(set(ids)) != ids
        ):
            raise ValueError(f"{keep_path}: invalid packed keep IDs at layer {layer}")
        path = directory / f"layer-{layer:02d}.json"
        data = json.loads(path.read_text())
        row = data["coverage"]["pruned_counts_by_source_expert"]
        if (
            data["layer"] != layer
            or len(row) != SOURCE_EXPERTS
            or any(type(n) is not int or not 0 <= n <= UINT64_MAX for n in row)
        ):
            raise ValueError(f"{path}: invalid pruned counts")
        packed = [row[i] for i in ids]
        total = sum(row)
        if not total or total % TOPK or sum(packed) != total or (layer and total != tokens * TOPK):
            raise ValueError(f"{path}: expected six kept routes per position at every layer")
        tokens = total // TOPK
        counts.extend(packed)
        kept.extend(ids)
    sources = [f"// {directory}: {tokens} teacher-forced positions", f"// {keep_path}"]
    return counts, kept, sources


def read_full_1214(directory: Path) -> tuple[list[int], list[str]]:
    summary = (directory / "summary.json").resolve(strict=True)
    raw = summary.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    seal = json.loads((directory / "manifest-audit-result.json").read_bytes())
    data = json.loads(raw)
    if (
        not (directory / "gate-passed").is_file()
        or seal["summary"]["passed"] != 1
        or seal["bindings"].get(str(summary)) != digest
        or data["status"] != "complete"
        or data["variants"] != ["full"]
    ):
        raise ValueError("expected sealed 1214 full-model routing counts")
    counts = [0] * (LAYERS * SOURCE_EXPERTS)
    rows = 0
    for group in data["routing_mass"].values():
        matrix = group["counts_by_source_expert"]
        n = group["positions"]
        if type(n) is not int or n < 0 or len(matrix) != LAYERS:
            raise ValueError("invalid full routing group")
        for layer, row in enumerate(matrix):
            if (
                len(row) != SOURCE_EXPERTS
                or any(type(x) is not int or not 0 <= x <= n for x in row)
                or sum(row) != n * TOPK
            ):
                raise ValueError("expected six full-model routes per counted row")
            for expert, x in enumerate(row):
                counts[layer * SOURCE_EXPERTS + expert] += x
        rows += n
    if rows != 983_091:
        raise ValueError("expected the audited v4 fit population")
    return counts, [f"// Audited v4 full/summary.json, {rows} rows, SHA-256:", f"// {digest}"]


def read_generated_routing(path: Path) -> tuple[list[RoutingPass], list[int]]:
    """Validate counts and their packed-slot binding before selecting generated roles."""
    summary = json.loads(path.read_text())
    routing = summary["routing"]
    if summary["status"] != "complete" or routing["version"] != 1:
        raise ValueError(f"{path}: expected a complete version-1 routing summary")
    keep = routing["kept_experts"]
    if len(keep) != LAYERS or any(
        len(ids) != EXPERTS
        or any(type(i) is not int or not 0 <= i < SOURCE_EXPERTS for i in ids)
        or sorted(set(ids)) != ids
        for ids in keep
    ):
        raise ValueError(f"{path}: invalid packed keep IDs")
    passes = []
    for sweep in routing["passes"]:
        if set(sweep) != set(ROLES):
            raise ValueError(f"{path}: unexpected routing roles")
        roles = {}
        for role in ROLES:
            n = sweep[role]["positions"]
            rows = sweep[role]["counts_by_source_expert"]
            if type(n) is not int or n < 0 or len(rows) != LAYERS:
                raise ValueError(f"{path}: invalid {role} position count or layer count")
            counts = []
            for row, ids in zip(rows, keep, strict=True):
                if len(row) != SOURCE_EXPERTS or any(
                    type(c) is not int or not 0 <= c <= n for c in row
                ):
                    raise ValueError(f"{path}: invalid {role} expert counts")
                packed = [row[i] for i in ids]
                if sum(packed) != sum(row) or sum(packed) != n * TOPK:
                    raise ValueError(f"{path}: expected six kept routes per {role} position")
                counts.extend(packed)
            roles[role] = n, counts
        passes.append(roles)
    if not passes or sum(n for sweep in passes for n, _ in sweep.values()) != summary["tokens"]:
        raise ValueError(f"{path}: route counts do not cover the sample")
    return passes, [i for ids in keep for i in ids]


def generated_counts(passes: list[RoutingPass]) -> tuple[int, list[int]]:
    n = sum(sweep[role][0] for sweep in passes for role in GENERATED_ROLES)
    counts = [
        sum(hits)
        for hits in zip(
            *(sweep[role][1] for sweep in passes for role in GENERATED_ROLES), strict=True
        )
    ]
    return n, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dump", type=Path, action="append", default=[])
    parser.add_argument("--profile", type=Path, action="append", default=[])
    parser.add_argument("--profile-half-life-hours", type=float, default=24)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--generated-routing", type=Path)
    parser.add_argument("--kept-experts", type=Path)
    parser.add_argument("--full-1214", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        sum(
            map(
                bool,
                (args.dump, args.profile, args.calibration, args.full_1214, args.generated_routing),
            )
        )
        != 1
    ):
        parser.error(
            "give one of --dump, --profile, --calibration, --full-1214 or --generated-routing"
        )
    if bool(args.calibration) != bool(args.kept_experts):
        parser.error("--calibration and --kept-experts must be given together")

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
    kept = []
    if args.calibration:
        try:
            counts, kept, sources = read_calibration(args.calibration, args.kept_experts)
        except (ValueError, OSError, KeyError, TypeError) as error:
            parser.error(str(error))
    if args.full_1214:
        try:
            counts, sources = read_full_1214(args.full_1214)
        except (ValueError, OSError, KeyError, TypeError) as error:
            parser.error(str(error))
    if args.generated_routing:
        try:
            passes, kept = read_generated_routing(args.generated_routing)
            positions, counts = generated_counts(passes)
            if not positions or max(counts) > UINT64_MAX:
                raise ValueError("generated positions must contribute nonzero uint64 counts")
            sources = [f"// {args.generated_routing}: {positions} assistant-generated positions"]
        except (ValueError, OSError, KeyError, TypeError) as error:
            parser.error(str(error))
    recipe = " ".join(
        ["python3 -I tools/convert/deepseek_v4_1_flash/route_counts.py"]
        + [f"--dump {shlex.quote(str(d))}" for d in args.dump]
        + [f"--profile {shlex.quote(str(p))}" for p in args.profile]
        + ([f"--profile-half-life-hours {args.profile_half_life_hours:g}"] if args.profile else [])
        + (
            [
                f"--calibration {shlex.quote(str(args.calibration))}",
                f"--kept-experts {shlex.quote(str(args.kept_experts))}",
            ]
            if args.calibration
            else []
        )
        + (["--full-1214 <audited-v4-full-dir>"] if args.full_1214 else [])
        + (
            [f"--generated-routing {shlex.quote(str(args.generated_routing))}"]
            if args.generated_routing
            else []
        )
        + [f"--output {shlex.quote(str(args.output))}"]
    )
    position_kind = "assistant-generated" if args.generated_routing else "teacher-forced"
    description = (
        [
            "// 1214 pruned expert counts in packed order.",
            f"// Each {position_kind} position contributes six routes per layer, not distinct",
            "// hits per served decode or verification round.",
            "// The keep IDs bind these policy counts to the calibrated artifact's local slot order.",
        ]
        if kept
        else [
            "// Compiled routed-expert lookup counts per layer (dump tokens naming each expert, or served",
            "// rounds' age-weighted distinct hits); placement policy only, not model weights. Generator:",
            "// tools/convert/deepseek_v4_1_flash/route_counts.py.",
        ]
    )
    if args.full_1214:
        description = ["// Full 1214 teacher-forced route counts by layer and native source ID."]
    lines = [
        "#pragma once",
        "",
        *description,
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
    name = (
        "kFullRouteCounts1214"
        if args.full_1214
        else ("kExpertRouteCounts1214" if kept else "kExpertRouteCounts")
    )
    width = SOURCE_EXPERTS if args.full_1214 else EXPERTS
    lines += [
        "",
        "#include <array>",
        "#include <cstdint>",
        "",
        "namespace ninfer::targets::deepseek_v4_1_flash {",
        "",
        f"inline constexpr std::array<std::uint64_t, {LAYERS} * {width}> {name} = {{",
    ]
    flat = [f"{int(v)}ULL," for v in counts]
    for i in range(0, len(flat), 8):
        lines.append("    " + " ".join(flat[i : i + 8]))
    lines += ["};", ""]
    if kept:
        lines.append(
            f"inline constexpr std::array<std::int32_t, {LAYERS} * {EXPERTS}> kExpertKeep1214 = {{"
        )
        for i in range(0, len(kept), 16):
            lines.append("    " + " ".join(f"{n}," for n in kept[i : i + 16]))
        lines += ["};", ""]
    lines += ["} // namespace ninfer::targets::deepseek_v4_1_flash", ""]
    args.output.write_text("\n".join(lines))
    print(f"wrote {args.output}: {sum(counts)} lookups")


if __name__ == "__main__":
    main()
