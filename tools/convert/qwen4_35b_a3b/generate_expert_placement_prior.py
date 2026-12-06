"""Compile Qwen4-35B-A3B routed-expert lookup counts into the leaf's placement prior (stdlib only).

The prior ranks the 10,240 routed records for the resident placement's host tail: when the device
budget cannot hold every record, the coldest records by this count are read from mapped host
memory (src/targets/qwen4/impl/runtime/resident_experts.h). It is performance policy, not model
weights.

Inputs, summed record by record (layer-major, [40, 256]):
- route-profile JSON snapshots (version 1, identity qwen4-35b-a3b/nvfp4-fp8, `decode_lookups`
  [40][256]): unique decode and verification lookups per round;
- reference-harness `routing_counts.npy` arrays (C-order little-endian integers, [40, 256]): top-8
  selections per position (tools/reference/qwen4_35b_a3b/route_profile.py).
"""

import argparse
import ast
import hashlib
import json
import shlex
import struct
import sys
import textwrap
from pathlib import Path

LAYERS, EXPERTS = 40, 256
IDENTITY = {"model_id": "qwen4-35b-a3b", "weights_id": "nvfp4-fp8"}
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


NPY_CODES = {"i8": "q", "u8": "Q", "i4": "i", "u4": "I", "i2": "h", "u2": "H"}


def read_npy(raw: bytes, path: Path) -> list[int]:
    if raw[6:8] not in (b"\x01\x00", b"\x02\x00"):
        raise ValueError(f"{path}: expected an NPY v1/v2 array")
    width = 2 if raw[6] == 1 else 4
    start = 8 + width
    length = int.from_bytes(raw[8:start], "little")
    header = ast.literal_eval(raw[start : start + length].decode("latin1"))
    if header["shape"] != (LAYERS, EXPERTS) or header["fortran_order"]:
        raise ValueError(f"{path}: expected a C-order [{LAYERS}, {EXPERTS}] array")
    descr = header["descr"]
    if descr[0] != "<" or descr[1:] not in NPY_CODES:
        raise ValueError(f"{path}: expected little-endian integers, got {descr}")
    payload = raw[start + length :]
    if len(payload) != LAYERS * EXPERTS * int(descr[2:]):
        raise ValueError(f"{path}: payload has the wrong byte length")
    return [entry[0] for entry in struct.iter_unpack("<" + NPY_CODES[descr[1:]], payload)]


def read_profile(raw: bytes, path: Path) -> list[int]:
    profile = json.loads(raw)
    if profile.get("version") != 1:
        raise ValueError(f"{path}: expected route-profile version 1")
    if profile.get("identity") != IDENTITY:
        raise ValueError(f"{path}: expected identity {IDENTITY}, got {profile.get('identity')}")
    rows = profile["decode_lookups"]
    if (
        not isinstance(rows, list)
        or len(rows) != LAYERS
        or any(not isinstance(row, list) or len(row) != EXPERTS for row in rows)
    ):
        raise ValueError(f"{path}: decode_lookups must have shape [{LAYERS}, {EXPERTS}]")
    return [value for row in rows for value in row]


def read_counts(path: Path) -> tuple[list[int], str]:
    raw = path.read_bytes()
    counts = read_npy(raw, path) if raw[:6] == b"\x93NUMPY" else read_profile(raw, path)
    if any(type(value) is not int or value < 0 for value in counts):
        raise ValueError(f"{path}: counts must be nonnegative integers")
    return counts, hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("inputs", nargs="+", type=Path, help="route-profile JSON or NPY files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--workload", required=True, help="one sentence naming the traffic the inputs counted"
    )
    args = parser.parse_args()

    total = [0] * (LAYERS * EXPERTS)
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
            "Compiled routed-expert lookup counts, layer-major [40, 256]: the resident "
            "placement's prior for which records form the host tail (resident_experts.h). "
            f"Performance policy, not model weights. Workload: {args.workload}"
        ),
        "// Sources, summed:",
        *sources,
        "// Generator: tools/convert/qwen4_35b_a3b/generate_expert_placement_prior.py",
        "// Recipe (join the wrapped lines with single spaces):",
        *comment(shlex.join(["python3", "-I", *sys.argv]), "  "),
    ]
    args.output.write_text(
        "#pragma once\n\n" + "\n".join(provenance) + "\n\n#include <array>\n#include <cstdint>\n\n"
        "namespace ninfer::targets::qwen4_35b_a3b {\n\n"
        "// Generated data, eight records per row (32 rows per layer); the formatter keeps it.\n"
        "// clang-format off\n"
        f"inline constexpr std::array<std::uint32_t, {LAYERS} * {EXPERTS}> "
        "kExpertRouteCounts = {\n" + "\n".join(rows) + "\n};\n"
        "// clang-format on\n\n"
        "} // namespace ninfer::targets::qwen4_35b_a3b\n"
    )
    print(
        f"records={len(total)} total={sum(total)} zero={sum(v == 0 for v in total)} "
        f"inputs={len(args.inputs)}"
    )


if __name__ == "__main__":
    main()
