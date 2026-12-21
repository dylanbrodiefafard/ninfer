"""Attribution patching for the 1214 c2 (decomp) build on teacher-forced decision metrics.

One packed forward (layer-streamed, every sequence per resident layer) stores each layer's input
residual, hyper-connection pre-mix and the discrete decisions (routes, index top-k), plus each KV
source's compressed rows. The metric head runs on the decision rows. Layers are then reloaded in
reverse and recomputed under autograd from their checkpoints; the gradient of every metric with
respect to the layer's inputs (residual, pre-mix, compressed rows) is propagated to the previous
layer, and every unit of the layer is scored as

    est = <(source activation - packed activation), d metric / d activation>

with the activation taken where the unit enters: the MoE output for routed records, the layer's
output state (residual, pre-mix, compressed rows) for dense classes (exact within the layer, by
re-running it with that class at source precision and the packed run's routes and selections),
the logits for the head (exact), the layer-0 residual for the embedding.

Routed units (per layer):
- iq record e: restore to source MXFP4; delta = w * (f_src(y) - f_iq(y)) on its routed rows.
- pruned record e: add back at source MXFP4 with the router over keep + {e}. At every token where
  e would enter the top-6, delta = w'_e f_e(y) (direct) + sum_j (w'_j / w_j - 1) r_j - r_6
  (redistribution: the five remaining routes' gates renormalize and the sixth is displaced).
  r_j are the packed per-slot contributions; scaling r_j by the gate ratio ignores the FP8
  rounding change of the rescaled down-projection input.
- native records equal source and score 0 (checked once per layer when --check-native).
Dense classes: engram, hc (mixes and the two norms), attn, compressor (KV sources), shexp.
Indexer weights only move the discrete top-k, which attribution holds fixed: they score 0 here
and are measured by add-back instead. Router rows equal source on every kept row (checked).

usage: attr.py --contexts a,b --out DIR [--metrics tc,eos] [--device cuda] [--ckpt ram|disk]
"""

import argparse
import json
import os
import time
from pathlib import Path

import bank as B
import numpy as np
import seqs as S
import torch

import core

ref = B.ref
SOURCE_EXPERTS = B.SOURCE_EXPERTS


# ---------------------------------------------------------------- metrics


def metric_weights(seq, specs):
    """[K, P, 3] weights on (log P(tc), log P(eos), log P(probe target)) per probe row."""
    out = np.zeros((len(specs), len(seq.probes), 3))
    for k, spec in enumerate(specs):
        kind, _, labels = spec.partition(":")
        allowed = set(labels.split("+")) if labels else None
        for i, p in enumerate(seq.probes):
            if allowed is not None and p["label"] not in allowed:
                continue
            out[k, i, {"tc": 0, "eos": 1, "target": 2}[kind]] = 1.0
    return out


def head_logits(X, pre, norm_w, head_w):
    """Unmasked vocabulary logits for the supplied rows at the reference head boundary."""
    Xf = X.float() if core.CFG.quant else X.to(core.CFG.dtype)
    nw = norm_w if core.CFG.quant else norm_w.to(core.CFG.dtype)
    h = core.norm(ref.hc_pre(Xf, pre), nw)
    return core.mm(core.lp(h), head_w.T if core.CFG.quant else head_w.to(core.CFG.dtype).T)


def logp_terms(logp, targets):
    return torch.stack(
        (logp[:, S.TC], logp[:, S.EOS], logp.gather(1, targets[:, None])[:, 0]), dim=1
    )


def head_terms(X, pre, rows, targets, norm_w, head_w):
    """[P, 3]: log P(tc), log P(eos), log P(probe target) at the probe rows."""
    return logp_terms(
        torch.log_softmax(head_logits(X[rows], pre[rows], norm_w, head_w), -1), targets
    )


# ---------------------------------------------------------------- checkpoint store


class Store:
    def __init__(self, mode, directory):
        self.mode, self.dir, self.mem = mode, directory, {}
        if mode == "disk":
            (directory / "ckpt").mkdir(mode=0o700, exist_ok=True)

    def put(self, key, value):
        value = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in value.items()
        }
        if self.mode == "ram":
            self.mem[key] = value
        else:
            torch.save(value, self.dir / "ckpt" / f"{key}.pt")

    def get(self, key, device):
        value = (
            self.mem[key]
            if self.mode == "ram"
            else torch.load(self.dir / "ckpt" / f"{key}.pt", weights_only=True)
        )
        return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in value.items()}

    def drop(self, key):
        if self.mode == "ram":
            self.mem.pop(key, None)
        else:
            (self.dir / "ckpt" / f"{key}.pt").unlink(missing_ok=True)


def last_source(L, sources):
    prior = [s for s in sources if s <= L]
    return prior[-1] if prior else None


# ---------------------------------------------------------------- forward


def rows_at(seq, L):
    """(first_position, replay_start argument) for layer L of seq."""
    if seq.replay_start and L > ref.DECODER_FIRST_LAYER:
        return seq.replay_start, 0
    if seq.replay_start and L == ref.DECODER_FIRST_LAYER:
        return 0, seq.replay_start
    return 0, 0


def forward(model, seqs, store, args, log):
    dev = model.device
    states = {}
    for s in seqs:
        ids = s.ids()
        X = model.embedding(ids, True)[:, None, :].expand(-1, ref.HC, -1).contiguous()
        pre = torch.zeros((s.length, ref.HC), device=dev)
        pre[:, 0] = 1
        states[s.name] = (X, pre, core.State())
    engram = {}
    for L in range(args.layers):
        t0 = time.time()
        bank = model.bank(L)
        tl = time.time() - t0
        pol = model.packed_policy(L)
        for s in seqs:
            X, pre, st = states[s.name]
            first, replay = rows_at(s, L)
            eng = None
            if L in ref.ENGRAM_LAYERS:
                eng = model.engram_rows(L, s.path, s.length)
                engram[(L, s.name)] = eng.cpu()
            with torch.no_grad():
                o = core.layer(
                    bank,
                    pol,
                    X,
                    pre,
                    st,
                    first_position=first,
                    replay_start=replay,
                    engram=eng,
                    chunk=args.chunk,
                    fields=("X", "pre", "ids"),
                )
            rec = {
                "X": X.to(torch.bfloat16) if core.CFG.quant else X,
                "pre": pre,
                "ids": o.ids.to(torch.int16),
            }
            if L in ref.INDEX_SOURCES:
                rec["selected"] = o.state.selected
            if o.main_out is not None:
                rec["main"] = o.main_out.to(torch.bfloat16) if core.CFG.quant else o.main_out
            store.put(f"L{L:02d}-{s.name}", rec)
            if not (torch.isfinite(o.X).all() and torch.isfinite(o.pre).all()):
                raise FloatingPointError(f"{s.name}: non-finite residual after layer {L}")
            states[s.name] = (o.X, o.pre, o.state)
        del bank
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        log(f"fwd L{L:02d} load {tl:.1f}s total {time.time() - t0:.1f}s")
    return states, engram


# ---------------------------------------------------------------- backward + attribution


class Units:
    """Accumulates per-unit estimates [K] (est, direct, redistribution, rows)."""

    def __init__(self, K):
        self.K, self.data = K, {}

    def add(self, key, kind, est, direct=None, redist=None, rows=0):
        d = self.data.setdefault(
            key,
            {
                "kind": kind,
                "est": np.zeros(self.K),
                "direct": np.zeros(self.K),
                "redist": np.zeros(self.K),
                "rows": 0,
            },
        )
        d["est"] += np.asarray(est, dtype=np.float64)
        if direct is not None:
            d["direct"] += np.asarray(direct, dtype=np.float64)
        if redist is not None:
            d["redist"] += np.asarray(redist, dtype=np.float64)
        d["rows"] += int(rows)

    def dump(self):
        return {
            k: {
                **v,
                "est": v["est"].tolist(),
                "direct": v["direct"].tolist(),
                "redist": v["redist"].tolist(),
            }
            for k, v in self.data.items()
        }


@torch.no_grad()
def expert_units(bank, pol, L, o, G, units):
    """Routed units for one chunk. o: phase-2 values (y, ids, weights, rows); G [K, T, DIM] =
    d metric / d MoE output."""
    y, ids, w, rows = o["y"], o["ids"], o["weights"], o["rows"]
    z = core.act(y)
    c = torch.einsum("tjd,ktd->ktj", rows, G)  # c[k, t, j] = r_j(t) . G_k(t)
    # Kept IQ records: restore to source precision (same route, same gate).
    flat = ids.flatten()
    is_iq = torch.tensor(
        [pol.kind(e) == "iq" and e in pol.allowed for e in range(SOURCE_EXPERTS)], device=y.device
    )
    take_iq = torch.nonzero(is_iq[flat]).flatten()
    order = take_iq[torch.argsort(flat[take_iq], stable=True)]
    experts, counts = torch.unique_consecutive(flat[order], return_counts=True)
    off = 0
    for e, cnt in zip(experts.tolist(), counts.tolist(), strict=True):
        take = order[off : off + cnt]
        off += cnt
        tok = take // ref.TOP_K
        r_src = core.fl(core.expert_fn(bank, "src", e)(z[tok], w.flatten()[take]))
        delta = r_src - rows.view(-1, ref.DIM)[take]
        units.add(
            f"{L}:{e}", "iq", torch.einsum("rd,krd->k", delta, G[:, tok]).cpu().numpy(), rows=cnt
        )
    # Pruned records: individual add-back with the router over keep + {e}.
    gate_w, bias = bank.router()
    score, biased = core.routing_scores(y, gate_w, bias)
    allowed = bank.allowed_mask(pol)
    sixth = biased.gather(1, ids[:, -1:])  # the packed top-6 is sorted by biased score
    # e enters the top-6 if its biased score beats the sixth's, or ties it with a lower ID
    # (select's stable descending sort over ascending source IDs).
    ids6 = ids[:, -1:]
    lower = torch.arange(SOURCE_EXPERTS, device=y.device)[None] < ids6
    enter = ((biased > sixth) | ((biased == sixth) & lower)) & ~allowed[None]
    tok_all, e_all = torch.nonzero(enter, as_tuple=True)
    s5 = score.gather(1, ids[:, :5])
    for e in torch.unique(e_all).tolist():
        tok = tok_all[e_all == e]
        se = score[tok, e]
        denom = s5[tok].sum(1) + se + 1e-20
        w_e = se / denom * ref.ROUTE_SCALE
        ratio = (s5[tok] / denom[:, None] * ref.ROUTE_SCALE) / w[tok, :5] - 1
        r_e = core.fl(core.expert_fn(bank, "src", e)(z[tok], w_e))
        direct = torch.einsum("rd,krd->k", r_e, G[:, tok])
        redist = (ratio[None] * c[:, tok, :5]).sum((1, 2)) - c[:, tok, 5].sum(1)
        units.add(
            f"{L}:{e}",
            "pruned",
            (direct + redist).cpu().numpy(),
            direct.cpu().numpy(),
            redist.cpu().numpy(),
            rows=len(tok),
        )


@torch.no_grad()
def shexp_unit(bank, L, o, G, units):
    """Shared expert: its output enters the MoE output linearly, so <delta shared, G> is exact
    within the layer (routes held fixed)."""
    y = o["y"]
    shared = []
    for src in (False, True):
        W = core.Weights(bank, core.Policy(frozenset({"shexp"}) if src else frozenset()))
        g = core.project(W, "ffn_gate_shexp.weight", y, True)
        u = core.project(W, "ffn_up_shexp.weight", y, True)
        shared.append(core.project(W, "ffn_down_shexp.weight", ref.swiglu(g, u, torch.tanh), True))
    units.add(
        f"{L}:shexp",
        "dense",
        torch.einsum("td,ktd->k", core.fl(shared[1] - shared[0]), G).cpu().numpy(),
    )


@torch.no_grad()
def dense_units(bank, pol, L, call, base, gX_out, gpre_out, gmain_ext, units, chunk):
    """Exact within-layer weight swap per dense class (packed routes and selections), linear
    downstream through the layer's outputs: residual, pre-mix and produced compressed rows."""
    X, pre, st, frozen, first, replay, eng = call
    bX, bpre, bmain = base
    dev = X.device
    classes = ["hc", "attn"]
    if L in ref.ENGRAM_LAYERS:
        classes.append("engram")
    if L in ref.KV_SOURCES:
        classes.append("compressor")
    for c in classes:
        p = core.Policy(pol.dense_src | {c}, pol.allowed, pol.src_experts, pol.natives)
        oc = core.layer(
            bank,
            p,
            X,
            pre,
            st,
            first_position=first,
            replay_start=replay,
            engram=eng,
            frozen=frozen,
            chunk=chunk,
            fields=("Xu", "pre"),
        )
        est = 0
        for a, b in core.chunks(0, len(bX), chunk):
            dX = core.fl(oc.X_unrounded[a:b] - bX[a:b].to(dev))
            dpre = core.fl(oc.pre[a:b] - bpre[a:b].to(dev))
            est = est + torch.einsum("thd,kthd->k", dX, gX_out[:, a:b].to(dev))
            est = est + torch.einsum("th,kth->k", dpre, gpre_out[:, a:b].to(dev))
        if gmain_ext is not None and bmain is not None:
            est = est + torch.einsum("rd,krd->k", core.fl(oc.main_out - bmain), gmain_ext.to(dev))
        units.add(f"{L}:{c}", "dense", est.cpu().numpy())
        del oc


def backward(model, seqs, store, states, engram, specs, args, log, units, taps=None):
    dev = model.device
    K = len(specs)
    grads = {}
    metrics = {}
    head_pk, head_src = model.head(True), model.head(False)
    for s in seqs:
        X, pre, _ = states.pop(s.name)
        rows = torch.as_tensor(s.probe_rows(), device=dev)
        targets = torch.tensor([p["target"] for p in s.probes], device=dev)
        wts = torch.as_tensor(metric_weights(s, specs), device=dev)
        Xl = core.fl(X.detach()).requires_grad_()
        pl = core.fl(pre.detach()).requires_grad_()
        with torch.enable_grad():
            terms = head_terms(Xl, pl, rows, targets, *head_pk)
            M = (wts.to(terms.dtype) * terms[None]).sum((1, 2))
            gx, gp = [], []
            for k in range(K):
                a, b = torch.autograd.grad(M[k], (Xl, pl), retain_graph=k < K - 1)
                gx.append(a.cpu())
                gp.append(b.cpu())
        with torch.no_grad():
            terms_src = head_terms(X, pre, rows, targets, *head_src)
            M_src = (wts.to(terms.dtype) * terms_src[None]).sum((1, 2))
        units.add("head", "head", (M_src - M).detach().cpu().numpy())
        metrics[s.name] = {
            "M": M.detach().cpu().tolist(),
            "terms": terms.detach().cpu().tolist(),
            "terms_src_head": terms_src.cpu().tolist(),
        }
        grads[s.name] = [torch.stack(gx), torch.stack(gp), None]
    for L in reversed(range(getattr(args, "stop", 0), args.layers)):
        t0 = time.time()
        bank = model.bank(L)
        tl = time.time() - t0
        pol = model.packed_policy(L)
        if args.check_native and model.natives[L]:
            check_native(bank, model.natives[L])
        ratio = ref.COMPRESS_RATIOS[L]
        for s in seqs:
            rec = store.get(f"L{L:02d}-{s.name}", dev)
            first, replay = rows_at(s, L)
            gX_out, gpre_out, gmain = grads[s.name]
            st = core.State()
            if ratio:
                src = last_source(L, ref.KV_SOURCES)
                if src != L:
                    st.main = core.fl(store.get(f"L{src:02d}-{s.name}", dev)["main"])
                isrc = last_source(L, ref.INDEX_SOURCES)
                st.selected = (
                    rec["selected"]
                    if isrc == L
                    else store.get(f"L{isrc:02d}-{s.name}", dev)["selected"]
                )
            frozen = core.Frozen(ids=rec["ids"].long(), selected=rec.get("selected"))
            eng = engram.get((L, s.name))
            eng = eng.to(dev) if eng is not None else None
            X_in, pre_in = core.fl(rec["X"]), core.fl(rec["pre"])

            # Called synchronously inside this iteration; the defaults pin its loop values.
            def on_chunk(o, G, _r0, _r1, bank=bank, pol=pol, L=L, s=s):
                expert_units(bank, pol, L, o, G, units)
                if not args.no_dense:
                    shexp_unit(bank, L, o, G, units)
                if taps is not None:
                    taps.setdefault((L, s.name), {}).setdefault("G", []).append(G.cpu())

            produced = L in ref.KV_SOURCES and ratio
            gX_in, gpre_in, gmain_in, base = core.layer_bwd(
                bank,
                pol,
                X_in,
                pre_in,
                st,
                frozen,
                gX_out,
                gpre_out,
                gmain if produced else None,
                first_position=first,
                replay_start=replay,
                engram=eng,
                chunk=args.chunk,
                on_chunk=on_chunk,
            )
            if not args.no_dense:
                dense_units(
                    bank,
                    pol,
                    L,
                    (X_in, pre_in, st, frozen, first, replay, eng),
                    base,
                    gX_out,
                    gpre_out,
                    gmain if produced else None,
                    units,
                    args.chunk,
                )
            if produced:
                gmain = None  # consumed by its producer
            if gmain_in is not None:
                gmain = gmain_in.cpu() if gmain is None else gmain + gmain_in.cpu()
            if taps is not None:
                t = taps.setdefault((L, s.name), {})
                t.update(gX=gX_in, gpre=gpre_in, G=torch.cat(t.get("G", []), dim=1))
            if L == 0:
                emb_src = core.fl(model.embedding(s.ids(), False)[:, None, :]).cpu()
                d = emb_src - X_in.cpu()
                units.add("embed", "embed", torch.einsum("thd,kthd->k", d, gX_in).numpy())
            grads[s.name] = [gX_in, gpre_in, gmain]
            store.drop(f"L{L:02d}-{s.name}")
        del bank
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        log(f"bwd L{L:02d} load {tl:.1f}s total {time.time() - t0:.1f}s")
    return metrics, grads


def check_native(bank, natives):
    for e in sorted(natives)[:2]:
        a = bank.expert(e, "native")
        b = bank.expert(e, "src")
        if not all(torch.equal(x, y) for x, y in zip(a, b, strict=True)):
            raise ValueError(f"{bank.layer}:{e} native record differs from source")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--metrics", default="tc,eos")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ckpt", choices=("ram", "disk"), default="ram")
    ap.add_argument("--layers", type=int, default=ref.N_LAYERS)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--labels", default="")
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--check-native", action="store_true")
    ap.add_argument("--chunk", type=int, default=4096, help="rows per chunk (even)")
    args = ap.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    specs = args.metrics.split(",")
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    else:
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    seqs = S.load(
        args.contexts.split(","),
        max_tokens=args.max_tokens,
        labels=set(args.labels.split(",")) if args.labels else None,
    )
    logf = (args.out / "log.txt").open("a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log(
        f"contexts {len(seqs)} tokens {sum(s.length for s in seqs)} probes {sum(len(s.probes) for s in seqs)} metrics {specs}"
    )
    units = Units(len(specs))
    with B.Model(dev) as model:
        store = Store(args.ckpt, args.out)
        states, engram = forward(model, seqs, store, args, log)
        metrics, _ = backward(model, seqs, store, states, engram, specs, args, log, units)
    result = {
        "metrics": specs,
        "contexts": [s.name for s in seqs],
        "values": metrics,
        "layers": args.layers,
        "units": units.dump(),
    }
    (args.out / "attr.json").write_text(json.dumps(result))
    log("done")


if __name__ == "__main__":
    main()
