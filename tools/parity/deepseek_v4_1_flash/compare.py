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


S33_TAGS = ("step-full", "step-replay")


def s33_pair_reports(directory: Path) -> tuple[dict, dict]:
    full, replay = [json.loads((directory / f"summary.{tag}.json").read_text()) for tag in S33_TAGS]
    placement = ("helper_pcis", "owner_digest", "hot_bytes", "cold_bytes", "chunk")
    if (
        len(set(full["helper_pcis"])) != 2
        or not full["hot_bytes"]
        or not full["cold_bytes"]
        or not full["static_residency"]
        or not replay["static_residency"]
        or any(full[key] != replay[key] for key in placement)
    ):
        raise SystemExit("S33 needs the same actual static helper pair and ownership in both arms")
    return full, replay


def s33_drift(args: argparse.Namespace) -> None:
    full, replay = s33_pair_reports(args.engine_dir)
    expected_lengths = {2048, 4096, 8192, 32768, 102400}
    records = [{panel["panel"]: panel for panel in run["panels"]} for run in (full, replay)]
    if any(not set(args.stems) <= set(run) for run in records) or len(set(args.stems)) != 5:
        raise SystemExit("S33 needs exactly five matched panels")
    report = {}
    for stem in args.stems:
        paths = [args.engine_dir / f"{stem}.{tag}" for tag in S33_TAGS]
        lengths = [run[stem]["prompt_tokens"] for run in records]
        if lengths[0] != lengths[1] or lengths[0] not in expected_lengths:
            raise SystemExit(f"{stem}: incorrect or repeated prompt length {lengths}")
        prompt = lengths[0]
        expected_lengths.remove(prompt)
        tokens = json.loads((args.panel_dir / f"{stem}.json").read_text())
        inputs = [json.loads(Path(f"{p}.inputs.json").read_text()) for p in paths]
        greedy = json.loads(Path(f"{paths[0]}.tokens.json").read_text())
        if (
            len(tokens) != prompt
            or len(greedy) != 32
            or any(seq != tokens + greedy[:-1] for seq in inputs)
        ):
            raise SystemExit(f"{stem}: not teacher-forced on the full arm's token chain")
        for p in paths:
            if not np.array_equal(
                np.load(f"{p}.positions.npy"), np.arange(prompt - 1, prompt + 31)
            ):
                raise SystemExit(f"{p}: incomplete or misaligned positions")
        a, b = (np.load(f"{p}.logits.npy", mmap_mode="r") for p in paths)
        if any(x.shape != (32, 129280) or not np.isfinite(x).all() for x in (a, b)):
            raise SystemExit(f"{stem}: missing or invalid logits")
        if not np.array_equal(greedy, a.argmax(axis=1)):
            raise SystemExit(f"{stem}: the full arm was not greedy")
        divergence = kl_rows(a, b)
        agree = a.argmax(axis=1) == b.argmax(axis=1)
        report[stem] = {
            **stats(divergence, agree),
            "first_kl": float(divergence[0]),
            "first_top1": bool(agree[0]),
        }
    print(json.dumps({"informational": True, "positions": 160, "panels": report}, indent=1))


def s33_state(args: argparse.Namespace) -> None:
    full, replay = s33_pair_reports(args.engine_dir)
    paths = [args.engine_dir / f"{args.stem}.{tag}" for tag in S33_TAGS]
    inputs = [json.loads(Path(f"{p}.inputs.json").read_text()) for p in paths]
    panels = [
        next((p for p in run["panels"] if p["panel"] == args.stem), None) for run in (full, replay)
    ]
    tokens = json.loads((args.panel_dir / f"{args.stem}.json").read_text())
    prompt = len(tokens)
    if (
        prompt <= 128
        # With one step, the matching sub-chunk size and prompt imply the same geometry.
        or any(p is None or p["prompt_tokens"] != prompt or p["prefill_steps"] != 1 for p in panels)
        or any(ids[:prompt] != tokens for ids in inputs)
    ):
        raise SystemExit("state taps are not from the same complete prompt")
    full_phases, replay_phases = (p["prefill_phases_seconds"] for p in panels)
    if not (
        full_phases["full_forward"] > 0
        and full_phases["encoder"] == full_phases["tail"] == 0
        and replay_phases["full_forward"] == 0
        and replay_phases["encoder"] > 0
        and replay_phases["tail"] > 0
        and full_phases["helper_wait"] > 0
        and replay_phases["helper_wait"] > 0
    ):
        raise SystemExit("expected the full and bounded-replay DMA prefill paths")

    def taps(name, shape, dtype):
        arrays = [np.load(f"{p}.{name}.npy") for p in paths]
        if any(a.shape != shape or a.dtype != np.dtype(dtype) for a in arrays):
            raise SystemExit(f"{name}: incomplete state tap or incorrect dtype")
        return arrays

    def equal(name, arrays):
        if not np.array_equal(arrays[0].view(np.uint8), arrays[1].view(np.uint8)):
            raise SystemExit(f"{name} differs at the same ownership and chunking")

    for name, shape, dtype in (
        ("main", (prompt, 288), "u1"),
        ("keys", (prompt, 64), "u1"),
        ("key_scales", (prompt, 4), "u1"),
        ("encoder", (20, 128, 528), "u1"),
        ("history", (3,), "<i4"),
    ):
        values = taps(name, shape, dtype)
        equal(name, values)
        if name == "history" and values[0].tolist() != tokens[-3:]:
            raise SystemExit("Engram history is not the prompt's last three tokens")
    # The first decoder ring is projected before truncated attention can affect its inputs.
    # The deeper rings and DSpark instead use the same-truncation Program control.
    equal("layer-20 SWA", [a[0] for a in taps("decoder", (20, 128, 528), "u1")])
    taps("dspark", (3, 128, 528), "u1")
    if prompt % 2:
        equal("pending pairs", taps("pending", (3, 2, 512), "<f4"))
    pending = ", pending pairs" if prompt % 2 else ""
    print(
        f"{args.stem}: matched layer-20 rows/keys and SWA, encoder rings, "
        f"Engram history{pending} at P={prompt}"
    )


def s33_envelope(args: argparse.Namespace) -> None:
    from tools.artifact.numeric import decode_e2m1_word, decode_e4m3fn_word

    e2m1 = np.array([decode_e2m1_word(i) for i in range(16)])
    e4m3 = np.array([decode_e4m3fn_word(i) for i in range(256)])

    def unpack(x):
        return e2m1[np.stack((x & 15, x >> 4), axis=-1)].reshape(*x.shape[:-1], -1)

    def rings(x):
        return e4m3[x[..., :512]] * np.repeat(np.exp2(x[..., 512:].astype(int) - 127), 32, axis=-1)

    def load(prefix, name):
        return np.load(f"{prefix}.{name}.npy")

    replay = args.engine_dir / f"{args.stem}.step-replay"
    main, keys, scales = [load(replay, name) for name in ("main", "keys", "key_scales")]
    prompt = len(main)
    inputs = json.loads(Path(f"{replay}.inputs.json").read_text())[:prompt]
    exact, fp8 = (
        np.load(args.ref_dir / f"{args.stem}.{profile}.npz") for profile in ("exact", "ref_fp8")
    )
    for ref in (exact, fp8):
        if (
            ref["replay_prompt"] != prompt
            or not np.array_equal(ref["token_ids"], inputs)
            or not np.array_equal(ref["logit_positions"], np.arange(max(0, prompt - 128), prompt))
        ):
            raise SystemExit("state reference is not the same complete replay append")
    represented = {
        "main": unpack(main[:, :256]) * np.repeat(e4m3[main[:, 256:]], 16, axis=-1),
        "keys": unpack(keys) * np.repeat(np.exp2(scales.astype(int) - 127), 32, axis=-1),
        "decoder": rings(load(replay, "decoder")),
        "dspark": rings(load(replay, "dspark")),
    }
    outside_envelope = []
    for name, actual in represented.items():
        expected = exact[name]
        alternate = fp8[name]
        if (
            actual.shape != expected.shape
            or actual.shape != alternate.shape
            or not all(np.isfinite(x).all() for x in (actual, expected, alternate))
        ):
            raise SystemExit(f"{name}: incomplete or invalid state")
        rms = np.linalg.norm(expected, axis=-1)
        if np.any(rms == 0) or np.any(np.linalg.norm(actual, axis=-1) == 0):
            raise SystemExit(f"{name}: empty row in live state")
        delta = np.linalg.norm(actual - expected, axis=-1) / rms
        envelope = np.linalg.norm(alternate - expected, axis=-1) / rms
        # Report every row and aggregate trajectory error. The independent FP8 profile does
        # not model A8 and BF16 pair reduction, so neither threshold is a replay veto.
        outliers = np.count_nonzero(delta > 2 * envelope + 0.30)
        print(
            f"{name}: relative L2 mean/max {delta.mean():.4f}/{delta.max():.4f} "
            f"(FP8 envelope {envelope.mean():.4f}/{envelope.max():.4f}); "
            f"{outliers}/{delta.size} rows outside the envelope"
        )
        if delta.mean() > 1.25 * envelope.mean() + 0.08 or outliers:
            outside_envelope.append(name)
    print(json.dumps({"informational": True, "outside_envelope": outside_envelope}))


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
    d = sub.add_parser("s33-drift", help="informational full/replay KL and top-1")
    d.add_argument("--engine-dir", type=Path, required=True)
    d.add_argument("--panel-dir", type=Path, required=True)
    d.add_argument("stems", nargs=5)
    s = sub.add_parser("s33-state", help="blocking matched-geometry state comparison")
    s.add_argument("--engine-dir", type=Path, required=True)
    s.add_argument("--panel-dir", type=Path, required=True)
    s.add_argument("stem")
    e = sub.add_parser(
        "s33-envelope", help="informational replay state versus independent references"
    )
    e.add_argument("--engine-dir", type=Path, required=True)
    e.add_argument("--ref-dir", type=Path, required=True)
    e.add_argument("stem")
    args = parser.parse_args()
    commands = {
        "gate": gate,
        "pair": pair,
        "s33-drift": s33_drift,
        "s33-state": s33_state,
        "s33-envelope": s33_envelope,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
