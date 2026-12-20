"""Finite-difference check of attr.backward on CPU in smooth float64 mode (no rounding steps,
discrete routes and index selections frozen from the base run). Prints numbers only.

Part A (--part a): layers 0-3 (SWA-only, Engram, KV+index source at ratio 2, a consumer of the
  compressed rows and selection), full prefill.
Part B (--part b): layers 0-21 forward, backward and FD over layers 20-21 with replay prefill
  starting at --replay (decoder rows only from there; earlier rows reach layer 20+ only through
  layer 20's compressed rows), covering ratio-1 compression and the candidate pool.

Checks: <grad, v> against central differences for random directions v on each checked layer's
input residual and pre-mix, on the MoE output tap, and the attribution of IQ and pruned routed
units against a central difference of injecting their exact MoE-output delta.

usage: fdcheck.py --tokens FILE --T 48 --part a|b [--replay 16]
"""

import argparse
import json
import time
from argparse import Namespace

import attr as A
import bank as B
import numpy as np
import seqs as S
import torch

import core

ref = B.ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--T", type=int, default=48)
    ap.add_argument("--part", choices=("a", "b"), default="a")
    ap.add_argument("--replay", type=int, default=16)
    ap.add_argument("--eps", type=float, default=1e-4)
    ap.add_argument("--out")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--units", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(0)
    core.CFG.quant = False
    core.CFG.dtype = torch.float64
    T = args.T
    if args.part == "a":
        layers, stop, replay = 4, 0, 0
    else:
        layers, stop, replay = 22, 20, args.replay
    probes = [
        {"pos": p, "target": S.TC if p % 2 else S.EOS, "label": "fd"} for p in range(T - 4, T)
    ]
    seq = S.Seq("fd", args.tokens, T, replay, probes)
    specs = ["tc", "eos"]
    run = Namespace(layers=layers, stop=stop, check_native=False, no_dense=False, chunk=args.chunk)
    t0 = time.time()

    def log(m):
        print(f"{time.time() - t0:7.1f}s {m}", flush=True)

    report = {"part": args.part, "T": T, "layers": layers, "replay": replay, "checks": []}
    with B.Model(torch.device(args.device)) as model:
        model.cache_banks = set(range(stop, layers))
        store = A.Store("ram", None)
        states, engram = A.forward(model, [seq], store, run, log)
        saved = dict(store.mem)
        units = A.Units(len(specs))
        taps = {}
        X_fin, pre_fin, _ = states[seq.name]
        final = (X_fin.clone(), pre_fin.clone())
        A.backward(model, [seq], store, states, engram, specs, run, log, units, taps)
        dev = model.device
        wts = torch.as_tensor(A.metric_weights(seq, specs), device=dev)
        rows = torch.as_tensor(seq.probe_rows(), device=dev)
        targets = torch.tensor([p["target"] for p in probes], device=dev)
        head = model.head(True)

        def metric(X, pre):
            return (wts * A.head_terms(X, pre, rows, targets, *head)[None]).sum((1, 2))

        def run_from(L0, X, pre, inject=None):
            """Forward layers L0.. with frozen decisions; inject: (layer, kind, tensor)."""
            st = state_at(L0)
            for L in range(L0, layers):
                rec = {
                    k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
                    for k, v in saved[f"L{L:02d}-fd"].items()
                }
                first, rp = A.rows_at(seq, L)
                if inject and inject[0] == L and inject[1] == "X":
                    X = X + inject[2]
                if inject and inject[0] == L and inject[1] == "pre":
                    pre = pre + inject[2]
                frozen = core.Frozen(ids=rec["ids"].long(), selected=rec.get("selected"))
                o = core.layer(
                    model.bank(L),
                    model.packed_policy(L),
                    X,
                    pre,
                    st,
                    first_position=first,
                    replay_start=rp,
                    engram=eng_at(L),
                    frozen=frozen,
                    inject_out=inject[2]
                    if inject and inject[0] == L and inject[1] == "out"
                    else None,
                )
                X, pre, st = o.X, o.pre, o.state
            return metric(X, pre)

        def eng_at(L):
            e = engram.get((L, "fd"))
            return e.to(dev) if e is not None else None

        def state_at(L0):
            st = core.State()
            if ref.COMPRESS_RATIOS[L0]:
                src = A.last_source(L0, ref.KV_SOURCES)
                if src is not None and src < L0:
                    st.main = saved[f"L{src:02d}-fd"]["main"].to(dev, torch.float64)
                isrc = A.last_source(L0, ref.INDEX_SOURCES)
                if isrc is not None:
                    st.selected = saved[f"L{isrc:02d}-fd"]["selected"].to(dev)
            return st

        def inputs(L0):
            rec = saved[f"L{L0:02d}-fd"]
            return rec["X"].to(dev, torch.float64), rec["pre"].to(dev, torch.float64)

        def fd(L0, kind, v):
            X, pre = inputs(L0)
            with torch.no_grad():
                v = v.to(X.device)
                plus = run_from(L0, X, pre, (L0, kind, args.eps * v))
                minus = run_from(L0, X, pre, (L0, kind, -args.eps * v))
            return ((plus - minus) / (2 * args.eps)).cpu().numpy()

        def record(name, analytic, numeric):
            analytic, numeric = np.asarray(analytic, float), np.asarray(numeric, float)
            rel = float(np.max(np.abs(analytic - numeric)) / max(np.max(np.abs(numeric)), 1e-30))
            report["checks"].append(
                {
                    "check": name,
                    "analytic": analytic.tolist(),
                    "fd": numeric.tolist(),
                    "rel_err": rel,
                }
            )
            log(f"{name}: analytic {analytic} fd {numeric} rel {rel:.2e}")

        # Base metric reproduces from the checkpoint (sanity).
        with torch.no_grad():
            X0, p0 = inputs(stop)
            again = run_from(stop, X0, p0)
            base = metric(*final)
        record("replay-from-checkpoint", base.cpu().numpy(), again.cpu().numpy())
        for L in range(stop, layers):
            tp = taps[(L, "fd")]
            X, pre = inputs(L)
            v = torch.randn(X.shape, dtype=torch.float64)
            record(f"L{L} dX", torch.einsum("thd,kthd->k", v, tp["gX"].double()), fd(L, "X", v))
            v = torch.randn(pre.shape, dtype=torch.float64)
            record(f"L{L} dpre", torch.einsum("th,kth->k", v, tp["gpre"].double()), fd(L, "pre", v))
            v = torch.randn(len(tp["G"][0]), ref.DIM, dtype=torch.float64)
            record(f"L{L} dout", torch.einsum("td,ktd->k", v, tp["G"].double()), fd(L, "out", v))
            if replay and L == ref.DECODER_FIRST_LAYER:
                v = torch.randn(X.shape, dtype=torch.float64)
                v[replay:] = 0
                record(
                    f"L{L} dX prefix rows only (via compressed rows)",
                    torch.einsum("thd,kthd->k", v, tp["gX"].double()),
                    fd(L, "X", v),
                )
        # Routed units: exact MoE-output delta, injected linearly.
        for L in range(stop, layers):
            pruned = [
                k for k, u in units.data.items() if u["kind"] == "pruned" and k.startswith(f"{L}:")
            ]
            iq = [k for k, u in units.data.items() if u["kind"] == "iq" and k.startswith(f"{L}:")]
            pick = sorted(pruned, key=lambda k: -abs(units.data[k]["est"][0]))[: args.units]
            pick += sorted(iq, key=lambda k: -abs(units.data[k]["est"][0]))[: args.units]
            for key in pick:
                e = int(key.split(":")[1])
                delta = unit_delta(
                    model, L, e, units.data[key]["kind"], saved, seq, eng_at, state_at, inputs
                ).cpu()
                record(
                    f"unit {key} ({units.data[key]['kind']})",
                    units.data[key]["est"],
                    fd(L, "out", delta / args.eps * args.eps),
                )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f)
    worst = max(c["rel_err"] for c in report["checks"])
    print(f"worst rel err {worst:.2e} over {len(report['checks'])} checks")


@torch.no_grad()
def unit_delta(model, L, e, kind, saved, seq, eng_at, state_at, inputs):
    """Exact MoE-output change at layer L (packed input) of restoring record e."""
    X, pre = inputs(L)
    rec = {
        k: (v.to(X.device) if isinstance(v, torch.Tensor) else v)
        for k, v in saved[f"L{L:02d}-fd"].items()
    }
    first, rp = A.rows_at(seq, L)
    bank = model.bank(L)
    pol = model.packed_policy(L)
    frozen = core.Frozen(ids=rec["ids"].long(), selected=rec.get("selected"))
    o = core.layer(
        bank,
        pol,
        X,
        pre,
        state_at(L),
        first_position=first,
        replay_start=rp,
        engram=eng_at(L),
        frozen=frozen,
    )
    if kind == "iq":
        p2 = core.Policy(pol.dense_src, pol.allowed, pol.src_experts | {e}, pol.natives)
        out2, _ = core.moe(bank, p2, o.y, o.ids, o.weights)
    else:
        p2 = core.Policy(pol.dense_src, pol.allowed | {e}, pol.src_experts | {e}, pol.natives)
        g, b = bank.router()
        score, biased = core.routing_scores(o.y, g, b)
        ids2 = core.select(biased, bank.allowed_mask(p2))
        out2, _ = core.moe(bank, p2, o.y, ids2, ref.routed_weights(score.gather(1, ids2)))
    out1, _ = core.moe(bank, pol, o.y, o.ids, o.weights)
    return out2 - out1


if __name__ == "__main__":
    main()
