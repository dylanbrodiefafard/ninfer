#!/usr/bin/env python3
"""Compile the DeepSeek placement analysis's same_layer rows into a pair policy header."""

import argparse
import csv
import hashlib
from pathlib import Path

LAYERS = 40
EXPERTS = 192
PLAN = "same_layer"
OWNER = "owner_0primary_1hot_2cold"


def generate(source: Path) -> str:
    owners = {}
    strides = {}
    with source.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        required = {"plan", "layer", "expert", OWNER, "bytes"}
        try:
            header = next(rows, [])
            if len(header) != len(set(header)):
                raise ValueError("duplicate CSV header")
            if not required.issubset(header):
                raise ValueError(f"expected columns {', '.join(sorted(required))}")
            for fields in rows:
                if len(fields) != len(header):
                    raise ValueError(f"expected {len(header)} CSV fields, got {len(fields)}")
                row = dict(zip(header, fields, strict=True))
                if row["plan"] != PLAN:
                    continue
                layer, expert, owner, stride = (
                    int(row[key]) for key in ("layer", "expert", OWNER, "bytes")
                )
                if not (0 <= layer < LAYERS and 0 <= expert < EXPERTS and 0 <= owner < 3):
                    raise ValueError("out-of-range layer, expert or owner")
                if not 0 < stride < 2**32 or stride % 256:
                    raise ValueError("invalid record stride")
                if (layer, expert) in owners:
                    raise ValueError(f"duplicate layer {layer}, expert {expert}")
                if strides.setdefault(layer, stride) != stride:
                    raise ValueError(f"inconsistent strides at layer {layer}")
                owners[layer, expert] = owner
        except (csv.Error, ValueError) as error:
            raise ValueError(f"{source}:{rows.line_num}: {error}") from error
    if len(owners) != LAYERS * EXPERTS:
        raise ValueError(f"{source}: missing records in {PLAN}: {len(owners)}/{LAYERS * EXPERTS}")

    digest = hashlib.sha256()
    entries = []
    for layer in range(LAYERS):
        masks = [[0] * (EXPERTS // 64) for _ in range(3)]
        digest.update(strides[layer].to_bytes(4, "little"))
        for expert in range(EXPERTS):
            owner = owners[layer, expert]
            digest.update(bytes([owner]))
            masks[owner][expert // 64] |= 1 << (expert % 64)
        sides = ["{" + ", ".join(f"0x{word:016x}ULL" for word in mask) + "}" for mask in masks]
        words = ",\n       ".join(sides)
        entries.append(f"    {{{strides[layer]},\n     {{{{{words}}}}}}},")

    return (
        "#pragma once\n\n"
        "// Generated from owners.csv (same_layer) by\n"
        "// tools/convert/deepseek_v4_1_flash/static_pair_owners.py.\n\n"
        '#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"\n\n'
        "namespace ninfer::targets::deepseek_v4_1_flash {\n\n"
        f'inline constexpr char kStaticPairOwnerMapId[] = "{PLAN}-{digest.hexdigest()[:16]}";\n'
        "inline constexpr std::array<StaticPairLayerOwners, 40> kStaticPairOwners{{\n"
        + "\n".join(entries)
        + "\n}};\n\n} // namespace ninfer::targets::deepseek_v4_1_flash\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owners", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        args.output.write_text(generate(args.owners), encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
