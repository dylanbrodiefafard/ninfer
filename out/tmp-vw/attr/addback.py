"""Verified add-back: measured metric effect of restoring candidate units in the packed c2 model.

All arms run in one layer-streamed pass. The packed baseline is computed at every layer; an arm
branches from the baseline at its first modified layer and from then on carries its own state
(residual, pre-mix, compressed rows, index keys, selections, candidate pool, routes), so every
discrete decision downstream of the change is recomputed (nothing is frozen or linearized).

Arm grammar (comma-separated arms; '+' joins modifications within one arm):
  L:e        routed record e at layer L at source MXFP4 (a pruned record is added to the router's
             routable set; an IQ record is replaced; a native record is unchanged)
  L:class    dense class at layer L at source precision (engram, hc, attn, compressor, indexer,
             shexp)
  head       output norm and head at source precision
  embed      token embedding at source precision
  full       the full source model (every layer, embedding and head)
  null       no change, own state from layer 0 (the run-to-run floor of the measurement)
  noise      the full source model with its input embedding scaled elementwise by 1 + d * 2^-7,
             d uniform in {-1, 0, 1}: c3fwd's `null` arm, the reference floor of net recovery.
             The draws replay c3fwd's seed-0 CPU stream exactly: every manifest group whose name
             starts with --noise-groups, in manifest order, one [rows, DIM] draw per stream
             (prompt, then each continuation), consumed also for groups and turns not selected
An arm may be named with name=mods.

usage: addback.py --contexts a,b --arms "14:199,16:3,full" --out DIR [--metrics tc,eos]
"""

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import attr as A
import bank as B
import seqs as S
import torch

import core

ref = B.ref


@dataclass
class Arm:
    name: str
    mods: list = field(default_factory=list)
    experts: dict = field(default_factory=dict)  # L -> set(e)
    dense: dict = field(default_factory=dict)  # L -> set(class)
    head: bool = False
    embed: bool = False
    full: bool = False
    null: bool = False  # packed policy, own state from layer 0: measures the run-to-run floor
    noise: bool = False  # full model with a BF16-level embedding perturbation (c3fwd's null)

    @property
    def branch(self):
        if self.full or self.embed or self.null or self.noise:
            return 0
        layers = list(self.experts) + list(self.dense)
        return min(layers) if layers else ref.N_LAYERS

    def policy(self, model, L):
        if self.full or self.noise:
            return model.full_policy(L)
        p = model.packed_policy(L)
        add = self.experts.get(L, set())
        return core.Policy(
            p.dense_src | self.dense.get(L, set()),
            p.allowed | add,
            p.src_experts | (add - p.natives),
            p.natives,
        )


def parse(spec):
    arms = []
    for item in filter(None, spec.split(",")):
        name, _, mods = item.rpartition("=")
        arm = Arm(name or item.replace(":", "_"))
        for m in (mods or item).split("+"):
            arm.mods.append(m)
            if m in ("head", "embed", "full", "null", "noise"):
                setattr(arm, m, True)
                continue
            L, _, what = m.partition(":")
            L = int(L)
            if what.isdigit():
                arm.experts.setdefault(L, set()).add(int(what))
            elif what in core.DENSE_CLASSES:
                arm.dense.setdefault(L, set()).add(what)
            else:
                raise ValueError(f"bad modification {m}")
        arms.append(arm)
    return arms


def pack(o, host=False):
    """Carry state between layers in exact BF16 storage (arms: in host RAM)."""
    st = o.state.copy()
    if st.main is not None:
        st.main = st.main.to(torch.bfloat16)
    X, pre = o.X.to(torch.bfloat16), o.pre
    if host:
        X, pre = X.cpu(), pre.cpu()
        for k in ("main", "keys", "selected", "pool"):
            if getattr(st, k) is not None:
                setattr(st, k, getattr(st, k).cpu())
    return X, pre, st


def state_to(st, dev):
    st = st.copy()
    for k in ("main", "keys", "selected", "pool"):
        if getattr(st, k) is not None:
            setattr(st, k, getattr(st, k).to(dev))
    return st


def noise_draws(manifest, prefixes, wanted):
    """c3fwd's `null_draws` for the sequences in `wanted`: {name: int8 [length, DIM]}.

    c3fwd draws one tensor per stream in panel order: a group's prompt rows [0, P), then each
    continuation's rows [P, length). A sequence here spans rows [0, length), so its draw is the
    group's prompt draw followed by its own continuation draw (full prefill: the prompt draw)."""
    gen = torch.Generator(device="cpu").manual_seed(0)
    out = {}
    groups = json.loads(Path(manifest).read_text())["groups"]
    for g in groups:
        if not g["name"].startswith(tuple(prefixes.split(","))):
            continue
        prompt = torch.randint(-1, 2, (g["prompt_length"], ref.DIM), generator=gen).to(torch.int8)
        if g["name"] in wanted:
            out[g["name"]] = prompt
        for c in g["continuations"]:
            shape = (c["length"] - g["prompt_length"], ref.DIM)
            cont = torch.randint(-1, 2, shape, generator=gen).to(torch.int8)
            if c["name"] in wanted:
                out[c["name"]] = torch.cat([prompt, cont])
    missing = set(wanted) - set(out)
    if missing:
        raise ValueError(f"noise draws: {sorted(missing)} not in groups starting with {prefixes}")
    return out


def classify(model, arms, log):
    """Per arm: every routed modification must change something (IQ record -> source, pruned
    record -> routable at source); a native record is a no-op and is refused."""
    kinds = {}
    for a in arms:
        recs = [(L, e) for L, es in a.experts.items() for e in es]
        for L, e in recs:
            if e in model.natives[L]:
                raise ValueError(f"arm {a.name}: {L}:{e} is native in the base, a no-op")
        iq = sorted((L, e) for L, e in recs if e in model.keep[L])
        pruned = sorted((L, e) for L, e in recs if e not in model.keep[L])
        layers = sorted({L for L, _ in recs})
        kinds[a.name] = {
            "iq": len(iq),
            "pruned": len(pruned),
            "layers": [layers[0], layers[-1]] if layers else [],
        }
        log(f"arm {a.name}: {kinds[a.name]}")
    return kinds


def check_expect(kinds, expect):
    """--expect NAME=N[:LO-HI]: the arm modifies exactly N routed records, all in layers LO-HI."""
    for item in filter(None, expect.split(",")):
        name, _, spec = item.partition("=")
        n, _, rng = spec.partition(":")
        k = kinds[name]
        if k["iq"] + k["pruned"] != int(n):
            raise ValueError(f"arm {name}: {k['iq'] + k['pruned']} records, expected {n}")
        if rng:
            lo, hi = map(int, rng.split("-"))
            if k["layers"] and not (lo <= k["layers"][0] and k["layers"][1] <= hi):
                raise ValueError(f"arm {name}: layers {k['layers']} outside {lo}-{hi}")


def run(model, seqs, arms, specs, args, log):
    dev = model.device
    base = {}
    own = {}  # (arm, seq) -> state
    draws = (
        noise_draws(args.manifest, args.noise_groups, {s.name for s in seqs})
        if any(a.noise for a in arms)
        else None
    )
    # Every residual [rows, HC, DIM] lives in host RAM; core.layer moves one chunk at a time.
    for s in seqs:
        ids = s.ids()
        pre = torch.zeros((s.length, ref.HC))
        pre[:, 0] = 1
        X = model.embedding(ids, True).cpu()[:, None, :].expand(-1, ref.HC, -1).contiguous()
        base[s.name] = (X, pre, core.State())
        for a in arms:
            if a.branch == 0:
                Xa = X
                if a.full or a.embed or a.noise:
                    emb = model.embedding(ids, False).cpu()
                    if a.noise:
                        d = draws[s.name][: s.length].to(torch.float32)
                        emb = (emb.float() * (1 + d * 2.0**-7)).to(torch.bfloat16)
                    Xa = emb[:, None, :].expand(-1, ref.HC, -1).contiguous()
                own[(a.name, s.name)] = (Xa, pre.clone(), core.State())
    for L in range(args.layers):
        t0 = time.time()
        bank = model.bank(L)
        tl = time.time() - t0
        n = 0
        for s in seqs:
            first, replay = A.rows_at(s, L)
            eng = model.engram_rows(L, s.path, s.length) if L in ref.ENGRAM_LAYERS else None
            X, pre, st = base[s.name]
            with torch.no_grad():
                for a in arms:
                    if a.branch == L and (a.name, s.name) not in own:
                        own[(a.name, s.name)] = (X, pre, st.copy())
                    if (a.name, s.name) in own:
                        # Rows stay in host RAM; core.layer moves one chunk at a time to the
                        # device and collects the outputs on the host (47k-row contexts).
                        Xa, pa, sa = own[(a.name, s.name)]
                        oa = core.layer(
                            bank,
                            a.policy(model, L),
                            Xa,
                            pa,
                            state_to(sa, dev),
                            first_position=first,
                            replay_start=replay,
                            engram=eng,
                            chunk=args.chunk,
                            fields=("X", "pre"),
                            out_device="cpu",
                        )
                        own[(a.name, s.name)] = pack(oa, host=True)
                        n += 1
                o = core.layer(
                    bank,
                    model.packed_policy(L),
                    X,
                    pre,
                    st,
                    first_position=first,
                    replay_start=replay,
                    engram=eng,
                    chunk=args.chunk,
                    fields=("X", "pre"),
                    out_device="cpu",
                )
                base[s.name] = pack(o)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        log(f"L{L:02d} load {tl:.1f}s arms run {n} total {time.time() - t0:.1f}s")
    head_pk, head_src = model.head(True), model.head(False)
    out = {}
    for s in seqs:
        rows = torch.as_tensor(s.probe_rows())  # host index into the host residuals
        at = torch.arange(len(rows), device=dev)  # the gathered probe rows, in order
        targets = torch.tensor([p["target"] for p in s.probes], device=dev)
        wts = torch.as_tensor(A.metric_weights(s, specs), device=dev)
        with torch.no_grad():
            X, pre, _ = base[s.name]
            tb = A.head_terms(X[rows].to(dev), pre[rows].to(dev), at, targets, *head_pk).double()
            Mb = (wts * tb[None]).sum((1, 2))
            res = {"base": {"M": Mb.tolist(), "terms": tb.tolist()}}
            for a in arms:
                Xa, pa, _ = own.get((a.name, s.name), base[s.name])
                head = head_src if (a.head or a.full or a.noise) else head_pk
                ta = A.head_terms(Xa[rows].to(dev), pa[rows].to(dev), at, targets, *head).double()
                Ma = (wts * ta[None]).sum((1, 2))
                res[a.name] = {"M": Ma.tolist(), "effect": (Ma - Mb).tolist(), "terms": ta.tolist()}
        out[s.name] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--metrics", default="tc,eos")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--layers", type=int, default=ref.N_LAYERS)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--labels", default="")
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=S.PANEL / "manifest.json",
        help="panel manifest (manifest-replay.json: calibration turns in served replay)",
    )
    ap.add_argument(
        "--noise-groups",
        default="cal",
        help="group-name prefixes of the c3fwd panel whose null draws `noise` replays",
    )
    ap.add_argument(
        "--run",
        type=Path,
        default=B.RUN,
        help="packed build: step1/keep.json and step2/superset.ninfer (the base arm)",
    )
    ap.add_argument(
        "--expect-kept", type=int, help="assert the base keeps exactly this many records"
    )
    ap.add_argument("--expect", default="", help="NAME=N[:LO-HI],...: assert arm record counts")
    ap.add_argument("--check-only", action="store_true", help="validate arms and stop (no forward)")
    args = ap.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    else:
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    specs = args.metrics.split(",")
    seqs = S.load(
        args.contexts.split(","),
        manifest=args.manifest,
        max_tokens=args.max_tokens,
        labels=set(args.labels.split(",")) if args.labels else None,
    )
    arms = parse(args.arms)
    logf = (args.out / "addback-log.txt").open("a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log(f"contexts {len(seqs)} arms {len(arms)} metrics {specs}")
    with B.Model(dev, run=args.run) as model:
        kept = sum(len(k) for k in model.keep)
        log(f"base {args.run.name}: {kept} kept records, {sum(map(len, model.natives))} native")
        if args.expect_kept is not None and kept != args.expect_kept:
            raise ValueError(f"base keeps {kept} records, expected {args.expect_kept}")
        kinds = classify(model, arms, log)
        check_expect(kinds, args.expect)
        if args.check_only:
            return
        result = run(model, seqs, arms, specs, args, log)
    doc = {
        "metrics": specs,
        "arms": [a.name for a in arms],
        "mods": {a.name: a.mods for a in arms},
        "kinds": kinds,
        "layers": args.layers,
        "run": str(args.run),
        "manifest": str(args.manifest),
        "labels": args.labels,
        "max_tokens": args.max_tokens,
        "values": result,
    }
    (args.out / "addback.json").write_text(json.dumps(doc))
    log("done")


if __name__ == "__main__":
    main()
