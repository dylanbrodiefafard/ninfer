"""CPU check: core.layer (packed and full policies) against the sealed reference Block.window and
the bos14 per-token MoE, on the first T tokens of one private panel sequence. Prints numbers only.

usage: test_ref.py <tokens.u32> <T> <layers comma list>
"""

import sys

import bank as B
import numpy as np
import torch

import core

sys.path.insert(0, "/tmp/claude-1000/s/926272966620/scratchpad")
import bos14

ref = B.ref


def main():
    path, T, layers = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]
    torch.set_num_threads(8)
    dev = torch.device("cpu")
    with B.Model(dev) as model, torch.no_grad():
        ids = np.fromfile(path, dtype="<u4", count=T).astype(np.int64)
        assert len(ids) == T
        for arm in sys.argv[4].split(","):
            X = (
                model.embedding(ids, arm == "packed")[:, None, :]
                .expand(-1, ref.HC, -1)
                .contiguous()
            )
            pre = torch.zeros((T, ref.HC))
            pre[:, 0] = 1
            st = core.State()
            ctx = bos14.Ctx()
            for L in range(max(layers) + 1):
                bank = B.Bank(model, L)
                pol = model.packed_policy(L) if arm == "packed" else model.full_policy(L)
                eng = model.engram_rows(L, path, T) if L in ref.ENGRAM_LAYERS else None
                o = core.layer(bank, pol, X, pre, st, engram=eng)
                if L in layers:
                    # Reference window with the same inputs.
                    lw = bos14.LW(model.source, model.quant, L, dev, model.decode)
                    packed = set(bos14.COMPONENTS) if arm == "packed" else set()
                    keep_ids = model.keep[L] if arm == "packed" else None
                    blk = bos14.Hybrid(lw, packed, keep_ids or list(range(384)))
                    swa = base_swa(dev)
                    ratio = blk.ratio
                    main = keys = None
                    if ratio:
                        count = T // ratio
                        main = torch.empty((count, ref.HEAD_DIM), dtype=torch.bfloat16)
                        keys = torch.empty((count, ref.INDEX_DIM), dtype=torch.bfloat16)
                        if L not in ref.KV_SOURCES:
                            main[:] = ctx.main[:count]
                            keys[:] = ctx.keys[:count]
                    selected = ctx.selected if (ratio and L not in ref.INDEX_SOURCES) else None
                    _h, y, before, _post, _mix, sel, _pool = blk.window(
                        X.float(), pre, eng, swa, main, keys, selected, None
                    )
                    if L in ref.INDEX_SOURCES:
                        ctx.selected = sel
                    if L in ref.KV_SOURCES and ratio:
                        ctx.main, ctx.keys = main, keys
                    dy = float((o.y - y).abs().max() / y.abs().max())
                    dpre = float((o.pre - before).abs().max())
                    msg = f"{arm} L{L}: y rel {dy:.2e} pre {dpre:.2e}"
                    if sel is not None and L in ref.INDEX_SOURCES:
                        msg += f" sel equal {bool(torch.equal(sel, o.state.selected))}"
                    if ratio and L in ref.KV_SOURCES:
                        msg += f" main rel {float((main.float() - o.state.main.float()).abs().max() / main.float().abs().max()):.2e}"
                    # MoE reference on our y (per token, bos14.step semantics).
                    ys = y[:6]
                    ref_out = ref_moe(blk, lw, ys, arm, model, L)
                    mine_out, _ = core.moe(bank, pol, ys, *route_ids(bank, pol, ys))
                    g = blk.project("ffn_gate_shexp.weight", y, True)
                    u = blk.project("ffn_up_shexp.weight", y, True)
                    g = blk.project("ffn_gate_shexp.weight", ys, True)
                    u = blk.project("ffn_up_shexp.weight", ys, True)
                    shared = blk.project(
                        "ffn_down_shexp.weight", ref.swiglu(g, u, torch.tanh), True
                    )
                    dm = float((mine_out + shared - ref_out).abs().max() / ref_out.abs().max())
                    print(msg + f" moe rel {dm:.2e}", flush=True)
                    del lw, blk
                else:
                    # Keep the reference context in step for later compared layers.
                    if L in ref.INDEX_SOURCES:
                        ctx.selected = o.state.selected
                    if L in ref.KV_SOURCES:
                        ctx.main, ctx.keys = o.state.main, o.state.keys
                X, pre, st = o.X, o.pre, o.state
                del bank


def route_ids(bank, pol, y):
    g, b = bank.router()
    score, biased = core.routing_scores(y, g, b)
    ids = core.select(biased, bank.allowed_mask(pol))
    return ids, ref.routed_weights(score.gather(1, ids))


def ref_moe(blk, lw, y, arm, model, L):
    router = (
        blk.source_router if blk.source_router is not None else tuple(blk.w(n) for n in B.ROUTER)
    )
    ids, weights = bos14.routing(y, router[0], router[1])
    if blk.source_slots is not None:
        ids = blk.source_slots[ids]
    xr = blk.act(y)
    out = torch.zeros((len(y), ref.DIM))
    kept = set(model.keep[L]) if arm == "packed" else set(range(384))
    for t in range(len(y)):
        for e, wt in zip(ids[t].tolist(), weights[t].tolist(), strict=True):
            W, _status = bos14.expert_weights(lw, e, arm == "packed", model.natives[L], kept)
            gg, uu = bos14.mm(xr[t : t + 1][None], W[0]), bos14.mm(xr[t : t + 1][None], W[1])
            hh = ref.swiglu(gg, uu, torch.tanh) * wt
            out[t] += bos14.mm(blk.act(hh), W[2])[0, 0]
    g = blk.project("ffn_gate_shexp.weight", y, True)
    u = blk.project("ffn_up_shexp.weight", y, True)
    return out + blk.project("ffn_down_shexp.weight", ref.swiglu(g, u, torch.tanh), True)


def base_swa(dev):
    return B.base.Swa(torch.empty((0, ref.HEAD_DIM), dtype=torch.bfloat16, device=dev))


if __name__ == "__main__":
    main()
