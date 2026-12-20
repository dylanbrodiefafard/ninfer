"""Precision audit of Mistral 5 Nano's routed experts (plans/mistral5-nano.md, Section 11).

The checkpoint stores every routed expert in MXFP4 (E2M1 codes, one UE8M0 exponent per 32
values) and ships no higher-precision copy, so this audit describes what the stored format
holds; it cannot measure what quantization lost. Per record (expert e of MoE ordinal m, ordinal
28 being the MTP layer) and per matrix (up `w1` [4096,768], down `w2` [768,4096]) it records:

- the block exponent range (e - 127), whose spread shows how much of a matrix the block scale
  carries;
- the share of blocks whose largest code magnitude is 6, the E2M1 maximum, the only blocks in
  which a value could have been clipped (OCP scaling maps the block maximum into [4, 8) times
  the scale, and [6, 8) saturates to 6), and the share whose largest magnitude is 3 or less,
  which use at most half the code range;
- the share of zero codes;
- the exact largest magnitude and Frobenius norm of the decoded matrix.

Routing frequency comes from the route counts that `format_study` saved for its panels
(`oracle-a-routes.pt`, the panels' lookups per [28, 512] ordinal and expert). The MTP layer's
counts are not in that file and are reported as absent. The report ranks the records by
routing frequency and by each statistic within their layer, and gives the Spearman rank
correlation between frequency and each statistic, so experts that are both hot and unusual
in precision stand out.

    ~/venvs/mistral5/bin/python -m tools.reference.mistral5_nano.expert_audit \\
        --checkpoint $MODEL --routes /srv/bulk/ai-models/mistral5/s2/oracle-a-routes.pt \\
        --out /srv/bulk/ai-models/mistral5/s11/expert-audit.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from tools.reference.mistral5_nano.checkpoint import _E2M1_VALUES, MX_BLOCK, Checkpoint

MOE_ORDINALS = 28
EXPERTS = 512
MATRICES = ("w1", "w2")
STATISTICS = (
    "exponent_min",
    "exponent_max",
    "saturated_block_share",
    "narrow_block_share",
    "zero_code_share",
    "max_abs",
    "frobenius",
)

# Per stored byte (two codes): the larger code magnitude index (0..7, 7 meaning 6.0), the sum
# of the two squared code values, and the number of zero codes.
_MAGNITUDE = torch.tensor([max(b & 7, (b >> 4) & 7) for b in range(256)], dtype=torch.uint8)
_SQUARES = torch.tensor(
    [_E2M1_VALUES[b & 15] ** 2 + _E2M1_VALUES[b >> 4] ** 2 for b in range(256)],
    dtype=torch.float64,
)
_ZEROS = torch.tensor([int(b & 7 == 0) + int((b >> 4) & 7 == 0) for b in range(256)])
_MAGNITUDE_VALUE = torch.tensor([abs(v) for v in _E2M1_VALUES[:8]], dtype=torch.float64)
_UE8M0_BIAS = 127


def matrix_statistics(codes: torch.Tensor, scales: torch.Tensor) -> dict[str, float]:
    """The audit statistics of one MXFP4 matrix (codes U8 [rows, K/2], scales U8 [rows, K/32])."""
    rows, half_k = codes.shape
    blocks = half_k * 2 // MX_BLOCK
    if scales.shape != (rows, blocks):
        raise ValueError(f"scale shape {tuple(scales.shape)} does not match {tuple(codes.shape)}")
    if bool((scales == 255).any()):
        raise ValueError("UE8M0 scale 0xFF encodes NaN")
    grouped = codes.reshape(rows, blocks, MX_BLOCK // 2).long()
    block_magnitude = _MAGNITUDE[grouped].amax(dim=2)
    block_squares = _SQUARES[grouped].sum(dim=2)
    exponents = scales.to(torch.int64) - _UE8M0_BIAS
    # Every term is an exact power of two times a small integer multiple of 0.25, so FP64 holds
    # the squared sum exactly at these sizes.
    squares = torch.ldexp(block_squares, 2 * exponents).sum().item()
    largest = torch.ldexp(_MAGNITUDE_VALUE[block_magnitude.long()], exponents).max().item()
    total_blocks = rows * blocks
    return {
        "exponent_min": int(exponents.min()),
        "exponent_max": int(exponents.max()),
        "saturated_block_share": int((block_magnitude == 7).sum()) / total_blocks,
        "narrow_block_share": int((block_magnitude <= 5).sum()) / total_blocks,
        "zero_code_share": int(_ZEROS[codes.long()].sum()) / (rows * half_k * 2),
        "max_abs": largest,
        "frobenius": math.sqrt(squares),
    }


def ranks(values: list[float]) -> list[float]:
    """Average ranks (1-based) of values, ties sharing their mean rank."""
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for position in range(start, end + 1):
            result[order[position]] = (start + end) / 2 + 1
        start = end + 1
    return result


def spearman(left: list[float], right: list[float]) -> float | None:
    a, b = ranks(left), ranks(right)
    mean_a, mean_b = sum(a) / len(a), sum(b) / len(b)
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b, strict=True))
    var_a = sum((x - mean_a) ** 2 for x in a)
    var_b = sum((y - mean_b) ** 2 for y in b)
    if var_a == 0 or var_b == 0:
        return None
    return cov / math.sqrt(var_a * var_b)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--routes", type=Path, required=True, help="format_study route counts")
    parser.add_argument("--out", type=Path, required=True, help="JSON report")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    checkpoint = Checkpoint(args.checkpoint)
    moe_prefixes = [block.mixer_prefix for block in checkpoint.blocks if block.ffn == "moe"]
    if len(moe_prefixes) != MOE_ORDINALS:
        raise ValueError(f"expected {MOE_ORDINALS} MoE blocks, found {len(moe_prefixes)}")
    prefixes = [*moe_prefixes, "mtp_layers.0."]

    panels = torch.load(args.routes)["route_counts"]
    counts = sum(panel.to(torch.float64) for panel in panels.values())
    if counts.shape != (MOE_ORDINALS, EXPERTS):
        raise ValueError(f"route counts have shape {tuple(counts.shape)}")
    frequency = counts / counts.sum(dim=1, keepdim=True)

    records: list[dict[str, object]] = []
    for ordinal, prefix in enumerate(prefixes):
        for expert in range(EXPERTS):
            record: dict[str, object] = {
                "ordinal": ordinal,
                "expert": expert,
                "route_share": float(frequency[ordinal, expert])
                if ordinal < MOE_ORDINALS
                else None,
            }
            for matrix in MATRICES:
                name = f"{prefix}experts.{expert}.{matrix}"
                record[matrix] = matrix_statistics(
                    checkpoint.get(f"{name}.weight"), checkpoint.get(f"{name}.weight_scale")
                )
            records.append(record)
        print(f"ordinal {ordinal} ({prefix}) audited", flush=True)

    correlations: dict[str, dict[str, float | None]] = {}
    for matrix in MATRICES:
        for statistic in STATISTICS:
            per_layer = []
            for ordinal in range(MOE_ORDINALS):
                layer = [r for r in records if r["ordinal"] == ordinal]
                per_layer.append(
                    spearman(
                        [float(r["route_share"]) for r in layer],
                        [float(r[matrix][statistic]) for r in layer],
                    )
                )
            valid = [value for value in per_layer if value is not None]
            correlations[f"{matrix}.{statistic}"] = {
                "mean": sum(valid) / len(valid) if valid else None,
                "min": min(valid) if valid else None,
                "max": max(valid) if valid else None,
            }

    def total(matrix: str, statistic: str, reduce: str) -> float:
        values = [float(r[matrix][statistic]) for r in records]
        if reduce == "min":
            return min(values)
        if reduce == "max":
            return max(values)
        return sum(values) / len(values)

    summary = {
        matrix: {
            "exponent_min": total(matrix, "exponent_min", "min"),
            "exponent_max": total(matrix, "exponent_max", "max"),
            "saturated_block_share_mean": total(matrix, "saturated_block_share", "mean"),
            "saturated_block_share_max": total(matrix, "saturated_block_share", "max"),
            "narrow_block_share_mean": total(matrix, "narrow_block_share", "mean"),
            "zero_code_share_mean": total(matrix, "zero_code_share", "mean"),
            "max_abs_max": total(matrix, "max_abs", "max"),
        }
        for matrix in MATRICES
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "panels": {name: int(panel.sum()) for name, panel in panels.items()},
                "summary": summary,
                "frequency_correlation": correlations,
                "records": records,
            },
            indent=1,
        )
    )
    print(json.dumps({"summary": summary, "frequency_correlation": correlations}, indent=1))


if __name__ == "__main__":
    main()
