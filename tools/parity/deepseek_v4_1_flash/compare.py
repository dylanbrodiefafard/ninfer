"""Model gate and route comparisons for DeepSeek-V4.1-Flash (plans/deepseek-v4.1-flash.md Section 6.2).

`gate` evaluates the P3/P4 model gate per panel set: the envelope E is the reference FP8-activation
profile against the exact oracle (both from `tools.reference.deepseek_v4_1_flash.forward`, files
`STEM.exact.npz` and `STEM.ref_fp8.npz`), and NInfer (`STEM.TAG.logits.npy` from the parity driver)
passes when its mean KL(oracle || NInfer) <= 1.10 E, its p99 <= 1.25 x the profile's p99, and its
top-1 agreement with the oracle >= the profile's minus 0.5 points. KL(ref_fp8 || NInfer) and the
teacher-forced NLL of every profile are printed beside it.

`pair` compares two NInfer runs of the same panels (P5: chunked prefill against decode, sub-chunk
sizes): KL(A || B) mean, p99 and max, top-1 agreement, the largest absolute logit difference and the
number of bit-identical positions.

Logits are compared at the positions both files hold (the reference keeps `logit_positions`; the
driver keeps every `--stride`-th position, or, for its `--prefill-mode` runs, the positions listed
in `STEM.TAG.positions.npy`). A bounded-replay run (`step-replay`) gates against a reference
evaluated with `forward.py --replay-prompt`. Run from the repository root:

    python3 -m tools.parity.deepseek_v4_1_flash.compare gate --ref-dir REF --engine-dir OUT \
        --tag prefill4096 p3_0 p3_1 ...
    python3 -m tools.parity.deepseek_v4_1_flash.compare pair --engine-dir OUT \
        --tags prefill4096 decode p3_0 ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CHUNK = 64


def log_softmax(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z -= z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def kl_rows(p_logits: np.ndarray, q_logits: np.ndarray) -> np.ndarray:
    """KL(P || Q) per row, in nats."""
    out = np.empty(p_logits.shape[0])
    for r0 in range(0, p_logits.shape[0], CHUNK):
        lp = log_softmax(p_logits[r0 : r0 + CHUNK])
        lq = log_softmax(q_logits[r0 : r0 + CHUNK])
        out[r0 : r0 + CHUNK] = (np.exp(lp) * (lp - lq)).sum(axis=-1)
    return out


def nll(logits: np.ndarray, positions: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    """Teacher-forced NLL of the next token at each position that has one."""
    keep = positions + 1 < tokens.size
    out = []
    for r0 in range(0, logits.shape[0], CHUNK):
        lp = log_softmax(logits[r0 : r0 + CHUNK])
        pos = positions[r0 : r0 + CHUNK]
        ok = keep[r0 : r0 + CHUNK]
        out.append(-lp[np.flatnonzero(ok), tokens[pos[ok] + 1]])
    return np.concatenate(out)


def engine_logits(path: Path, stride: int, n_tokens: int) -> tuple[np.ndarray, np.ndarray]:
    """The driver's rows are positions 0, stride, ..., or those of its positions file; a run over
    a prefix of the reference tokens holds fewer rows, which compare against the same reference
    positions (the forward is causal)."""
    logits = np.load(path, mmap_mode="r")
    listed = path.with_name(path.name.removesuffix(".logits.npy") + ".positions.npy")
    if listed.exists():
        positions = np.load(listed)
        if positions.shape != (logits.shape[0],):
            raise SystemExit(f"{listed}: {positions.size} positions for {logits.shape[0]} rows")
    else:
        positions = np.arange(logits.shape[0]) * stride
    if positions.size == 0:
        raise SystemExit(f"{path}: no logits")
    if positions[-1] >= n_tokens:
        raise SystemExit(f"{path}: {logits.shape[0]} rows at stride {stride} exceed the panel")
    return logits, positions


def select(logits: np.ndarray, positions: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    index = np.searchsorted(positions, wanted)
    if np.any(index >= positions.size) or np.any(positions[index] != wanted):
        raise SystemExit("position sets do not align")
    return np.asarray(logits[index])


def stats(kl: np.ndarray, top1: np.ndarray) -> dict:
    return {
        "kl_mean": float(kl.mean()),
        "kl_p99": float(np.quantile(kl, 0.99)),
        "kl_max": float(kl.max()),
        "top1": float(top1.mean()),
        "positions": int(kl.size),
    }


def gate(args: argparse.Namespace) -> None:
    envelope_kl, envelope_top1, ninfer_kl, ninfer_top1, fp8_kl = [], [], [], [], []
    nlls = {"exact": [], "ref_fp8": [], "ninfer": []}
    for stem in args.stems:
        exact = np.load(args.ref_dir / f"{stem}.exact.npz")
        fp8 = np.load(args.ref_dir / f"{stem}.ref_fp8.npz")
        tokens = exact["token_ids"]
        ref_positions = exact["logit_positions"]
        if not np.array_equal(ref_positions, fp8["logit_positions"]) or not np.array_equal(
            tokens, fp8["token_ids"]
        ):
            raise SystemExit(f"{stem}: the two reference profiles cover different positions")
        logits, positions = engine_logits(
            args.engine_dir / f"{stem}.{args.tag}.logits.npy", args.stride, tokens.size
        )
        wanted = np.intersect1d(ref_positions, positions)
        e = select(exact["logits"], ref_positions, wanted)
        f = select(fp8["logits"], ref_positions, wanted)
        n = select(logits, positions, wanted)
        kl_e = kl_rows(e, f)
        kl_n = kl_rows(e, n)
        top_e = e.argmax(axis=1)
        envelope_kl.append(kl_e)
        envelope_top1.append(f.argmax(axis=1) == top_e)
        ninfer_kl.append(kl_n)
        ninfer_top1.append(n.argmax(axis=1) == top_e)
        fp8_kl.append(kl_rows(f, n))
        for name, values in (("exact", e), ("ref_fp8", f), ("ninfer", n)):
            nlls[name].append(nll(values, wanted, tokens))
        print(
            f"{stem}: E {kl_e.mean():.5f} NInfer {kl_n.mean():.5f} "
            f"top-1 E {envelope_top1[-1].mean():.4f} NInfer {ninfer_top1[-1].mean():.4f}"
        )
    envelope = stats(np.concatenate(envelope_kl), np.concatenate(envelope_top1))
    ninfer = stats(np.concatenate(ninfer_kl), np.concatenate(ninfer_top1))
    passed = {
        "mean": ninfer["kl_mean"] <= 1.10 * envelope["kl_mean"],
        "p99": ninfer["kl_p99"] <= 1.25 * envelope["kl_p99"],
        "top1": ninfer["top1"] >= envelope["top1"] - 0.005,
    }
    result = {
        "envelope_ref_fp8": envelope,
        "ninfer": ninfer,
        "kl_ref_fp8_ninfer_mean": float(np.concatenate(fp8_kl).mean()),
        "nll": {k: float(np.concatenate(v).mean()) for k, v in nlls.items()},
        "criteria": passed,
        "pass": all(passed.values()),
    }
    print(json.dumps(result, indent=1))


def pair(args: argparse.Namespace) -> None:
    a_tag, b_tag = args.tags
    all_kl, all_top1, identical, max_diff = [], [], 0, 0.0
    for stem in args.stems:
        a = np.load(args.engine_dir / f"{stem}.{a_tag}.logits.npy", mmap_mode="r")
        b = np.load(args.engine_dir / f"{stem}.{b_tag}.logits.npy", mmap_mode="r")
        if a.shape != b.shape:
            raise SystemExit(f"{stem}: shapes {a.shape} and {b.shape} differ")
        kl = kl_rows(a, b)
        top1 = np.asarray(a).argmax(axis=1) == np.asarray(b).argmax(axis=1)
        for r0 in range(0, a.shape[0], CHUNK):
            da = np.asarray(a[r0 : r0 + CHUNK])
            db = np.asarray(b[r0 : r0 + CHUNK])
            identical += int(np.all(da.view(np.uint32) == db.view(np.uint32), axis=1).sum())
            max_diff = max(max_diff, float(np.abs(da - db).max()))
        print(f"{stem}: KL mean {kl.mean():.3e} max {kl.max():.3e} top-1 {top1.mean():.4f}")
        all_kl.append(kl)
        all_top1.append(top1)
    result = stats(np.concatenate(all_kl), np.concatenate(all_top1))
    result.update({"bit_identical_positions": identical, "max_abs_logit_diff": max_diff})
    print(json.dumps(result, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--ref-dir", type=Path, required=True)
    g.add_argument("--engine-dir", type=Path, required=True)
    g.add_argument("--tag", required=True)
    g.add_argument("--stride", type=int, default=1, help="the driver's --logit-stride")
    g.add_argument("stems", nargs="+")
    p = sub.add_parser("pair")
    p.add_argument("--engine-dir", type=Path, required=True)
    p.add_argument("--tags", nargs=2, required=True)
    p.add_argument("stems", nargs="+")
    args = parser.parse_args()
    gate(args) if args.command == "gate" else pair(args)


if __name__ == "__main__":
    main()
