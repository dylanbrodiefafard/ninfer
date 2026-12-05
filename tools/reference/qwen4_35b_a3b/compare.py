#!/usr/bin/env python3
"""Compare forward dumps (hf_forward.py layout) against a reference dump.

Each directory holds tokens.npy [S, T], residuals.npy [L, S, T, W] and logprobs.npy
[S, T - 1, V]. For every candidate this reports, against --reference:

- per layer: the relative L2 error ||c - r|| / ||r|| of the residual and its max abs error;
- the next-token distribution at every position: KL(reference || candidate) (mean, max and per
  sequence), top-1 agreement, and the max abs log-probability error of the reference's top-1
  token.

Sums accumulate in float64. Output: a JSON report on stdout and, with --json, in a file.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def load(directory: Path) -> dict[str, np.ndarray]:
    return {
        name: np.load(directory / f"{name}.npy", mmap_mode="r")
        for name in ("tokens", "residuals", "logprobs")
    }


def residual_errors(ref: np.ndarray, cand: np.ndarray) -> list[dict]:
    out = []
    for layer in range(ref.shape[0]):
        r = np.asarray(ref[layer], dtype=np.float64)
        c = np.asarray(cand[layer], dtype=np.float64)
        diff = c - r
        out.append(
            {
                "layer": layer,
                "rel_l2": float(np.linalg.norm(diff) / np.linalg.norm(r)),
                "max_abs": float(np.abs(diff).max()),
                "ref_max_abs": float(np.abs(r).max()),
            }
        )
    return out


def distribution_errors(ref: np.ndarray, cand: np.ndarray) -> dict:
    kl_rows, top1, top1_lp_err = [], [], []
    for s in range(ref.shape[0]):
        r = np.asarray(ref[s], dtype=np.float64)
        c = np.asarray(cand[s], dtype=np.float64)
        kl_rows.append((np.exp(r) * (r - c)).sum(-1))
        arg = r.argmax(-1)
        top1.append(arg == c.argmax(-1))
        rows = np.arange(r.shape[0])
        top1_lp_err.append(np.abs(r[rows, arg] - c[rows, arg]))
    kl = np.stack(kl_rows)
    agree = np.stack(top1)
    return {
        "positions": int(kl.size),
        "kl_mean": float(kl.mean()),
        "kl_max": float(kl.max()),
        "kl_per_seq": [float(v) for v in kl.mean(1)],
        "top1_agree": float(agree.mean()),
        "top1_mismatches": [[int(s), int(p)] for s, p in zip(*np.nonzero(~agree), strict=True)],
        "top1_logprob_max_abs_err": float(np.stack(top1_lp_err).max()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, action="append", required=True)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    ref = load(args.reference)
    report = {"reference": str(args.reference), "candidates": {}}
    for directory in args.candidate:
        cand = load(directory)
        if not np.array_equal(ref["tokens"], cand["tokens"]):
            raise ValueError(f"{directory}: tokens differ from the reference")
        for name in ("residuals", "logprobs"):
            if ref[name].shape != cand[name].shape:
                raise ValueError(
                    f"{directory}: {name} shape {cand[name].shape} != {ref[name].shape}"
                )
        report["candidates"][str(directory)] = {
            "residuals": residual_errors(ref["residuals"], cand["residuals"]),
            "logprobs": distribution_errors(ref["logprobs"], cand["logprobs"]),
        }
    text = json.dumps(report, indent=2) + "\n"
    if args.json:
        args.json.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
