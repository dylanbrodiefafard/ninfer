"""Compile Mistral 5 Nano routed-expert lookup counts into the leaf's placement prior (stdlib only).

The prior ranks the 14,336 trunk records for the startup placement of the routed-expert residency
(src/targets/mistral5/impl/runtime/expert_residency.h): the hottest fill the VRAM slots, the next
the pinned host pool, the copy slots warm with the hottest host records, and the rest stay in the
artifact. The MTP head's records rank by class, not by count. It is performance policy, not model
weights.

Inputs, summed record by record: `ninfer_mistral5_nano_parity --route-counts` files, little-endian
U64 [29, 512] (the trunk's 28 MoE layers, then the MTP head's), each the unique decode lookups per
round of one run. The MTP row is dropped.
"""

import argparse
import hashlib
import shlex
import struct
import sys
import textwrap
from pathlib import Path

TRUNK_LAYERS, ROUTED_LAYERS, EXPERTS = 28, 29, 512
COUNT_LIMIT = (1 << 32) - 1
COLUMNS = 100  # the repository's clang-format ColumnLimit


def comment(text: str, indent: str = "") -> list[str]:
    """`text` as // comment lines within COLUMNS, broken only at spaces."""
    return textwrap.wrap(
        text,
        COLUMNS,
        initial_indent="// " + indent,
        subsequent_indent="// " + indent,
        break_long_words=False,
        break_on_hyphens=False,
    )


def read_counts(path: Path) -> tuple[list[int], str]:
    raw = path.read_bytes()
    if len(raw) != ROUTED_LAYERS * EXPERTS * 8:
        raise ValueError(f"{path}: expected U64 [{ROUTED_LAYERS}, {EXPERTS}], got {len(raw)} bytes")
    counts = [entry[0] for entry in struct.iter_unpack("<Q", raw)]
    return counts[: TRUNK_LAYERS * EXPERTS], hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("inputs", nargs="+", type=Path, help="driver --route-counts files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--workload", required=True, help="one sentence naming the traffic the inputs counted"
    )
    args = parser.parse_args()

    total = [0] * (TRUNK_LAYERS * EXPERTS)
    sources = []
    for path in args.inputs:
        counts, digest = read_counts(path)
        total = [a + b for a, b in zip(total, counts, strict=True)]
        sources += [f"//   {path}", f"//     SHA256={digest}"]
    if max(total) > COUNT_LIMIT:
        raise ValueError("a summed count exceeds uint32")
    rows = [
        "    " + ", ".join(f"{value}U" for value in total[i : i + 8]) + ","
        for i in range(0, len(total), 8)
    ]
    provenance = [
        *comment(
            f"Compiled routed-expert lookup counts of the trunk, layer-major [{TRUNK_LAYERS}, "
            f"{EXPERTS}]: the prior that ranks the residency's startup placement "
            "(expert_residency.h). Performance policy, not model weights. "
            f"Workload: {args.workload}"
        ),
        "// Sources, summed:",
        *sources,
        "// Generator: tools/convert/mistral5_nano/generate_expert_placement_prior.py",
        "// Recipe (join the wrapped lines with single spaces):",
        *comment(shlex.join(["python3", "-I", *sys.argv]), "  "),
    ]
    args.output.write_text(
        "#pragma once\n\n" + "\n".join(provenance) + "\n\n#include <array>\n#include <cstdint>\n\n"
        "namespace ninfer::targets::mistral5_nano {\n\n"
        "// Generated data, eight records per row (64 rows per layer); the formatter keeps it.\n"
        "// clang-format off\n"
        f"inline constexpr std::array<std::uint32_t, {TRUNK_LAYERS} * {EXPERTS}> "
        "kExpertRouteCounts = {\n" + "\n".join(rows) + "\n};\n"
        "// clang-format on\n\n"
        "} // namespace ninfer::targets::mistral5_nano\n"
    )
    print(
        f"records={len(total)} total={sum(total)} zero={sum(v == 0 for v in total)} "
        f"inputs={len(args.inputs)}"
    )


if __name__ == "__main__":
    main()
