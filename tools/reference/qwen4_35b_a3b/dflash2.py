#!/usr/bin/env python3
"""Independent CPU oracle of the Qwen4-35B-A3B causal DFlash2 drafter and its greedy acceptance.

The drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, `DFlash2DraftModel`) is evaluated from its BF16
checkpoint with the target's BF16 embedding and output head, in FP32 arithmetic with BF16
rounding at every projection, norm and residual boundary (the BF16 checkpoint's represented
values; no production staging is copied). Semantics, from upstream ninfer `cb6b94f05`/`edee54290`
and the checkpoint config:

- Context. For committed positions p, the five target taps (zero-based layers
  [19,23,27,31,35]) are concatenated into a [10240] feature, projected by `fc`, normalized by
  `hidden_norm`, and projected independently into every layer's K (k_norm, NeoX RoPE over the
  whole 128-wide head, theta 1e7) and V. The context is not run through the draft layers.
- Block. Column 0 holds the anchor (the token at the frontier position f), columns 1..K the mask
  token 248077, at positions f..f+K. Each of the five layers is
  `x += conv1(o_proj(attn(conv0(norm(x)))))` then `x += conv1(down(silu(gate) * up)(conv0(norm(x))))`
  with the grouped dynamic convolution (group 16, two taps: current and previous block column,
  phase 0 before the projection, phase 1 on its output). Attention is causal sliding-window GQA
  (16 query / 2 KV heads): a query at p_i sees a key at p_j iff 0 <= p_i - p_j < 2048, context
  and block columns 0..i alike.
- Proposal. The final norm of columns 1..K feeds the head; the candidate selector takes the
  top-16 logits over the token domain [0, 248077) and scores
  `logit + <predecessor[prev] * hidden_projection(h), successor[candidate]>`, greedily walking
  from the anchor (ties to the lowest token id).

Target features come from engine residual dumps (`ninfer_qwen4_35b_a3b_parity --mode prefill
--residuals`, BF16 [T,4,2048] after each layer). Two tap definitions are evaluated:
  stream-mean  the plain mean of the four hyper-connection streams after layer L;
  hc-read      the hyper-connection read of layer L+1's attention (`attn_hyper_connection`,
               HF `Qwen4Moe` semantics): the mixer input of layer L+1, which upstream ninfer
               `edee54290` captures.

Greedy acceptance on a target-greedy token panel: at every frontier f in the decode region the
anchor is tokens[f] and hop j is accepted when the first j proposals equal tokens[f+1..f+j].

Run from the repository root with a Python that has torch, numpy and safetensors, e.g.
  python3 -I -c 'import runpy, sys; from pathlib import Path; sys.path.insert(0, str(Path.cwd())); runpy.run_module("tools.reference.qwen4_35b_a3b.dflash2", run_name="__main__")' \
      --drafter $MODELS/qwen4-35b-a3b-dflash2 --checkpoint $MODELS/qwen4-35b-a3b-bf16 \
      --dump DIR --tokens FILE --sequences 3 --first 4096 --K 7 --out report.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

BF = torch.bfloat16
HIDDEN, STREAMS, LAYERS = 2048, 4, 5
QH, KVH, HD, WINDOW, GROUP = 16, 2, 128, 2048, 16
THETA, EPS, MASK, DOMAIN, TOPK, RANK = 1.0e7, 1e-6, 248077, 248077, 16, 256
TAPS = (19, 23, 27, 31, 35)


def bf(x):
    return x.to(BF).float()


def norm(x, w, eps=EPS):
    x = x.float()
    return bf(x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w.float())


def linear(x, w):
    return bf(x.float() @ w.float().t())


def rope(x, pos):
    """NeoX rotation over the whole head; x [..., T, H, 128], pos [T]."""
    inv = THETA ** (-torch.arange(0, HD, 2, dtype=torch.float64) / HD)
    angle = pos.double()[:, None] * inv
    co = angle.cos().float()[:, None, :]
    si = angle.sin().float()[:, None, :]
    a, b = x.float().chunk(2, -1)
    return bf(torch.cat((a * co - b * si, b * co + a * si), -1))


def load_drafter(drafter_dir):
    with safe_open(str(drafter_dir / "model.safetensors"), framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118 -- safe_open is not a dict


def load_target(checkpoint_dir, names):
    index = json.loads((checkpoint_dir / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for name in names:
        with safe_open(str(checkpoint_dir / index[name]), framework="pt") as f:
            out[name] = f.get_tensor(name)
    return out


def check_config(drafter_dir):
    c = json.loads((drafter_dir / "config.json").read_text())
    d = c["dflash_config"]
    assert c["is_causal"] and c["hidden_size"] == HIDDEN and c["num_hidden_layers"] == LAYERS
    assert (c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]) == (QH, KVH, HD)
    assert c["sliding_window"] == WINDOW and c["rope_theta"] == THETA and c["rms_norm_eps"] == EPS
    assert c["rope_parameters"]["partial_rotary_factor"] == 1.0 and c["is_neox_style"]
    assert tuple(d["target_layer_ids"]) == TAPS and d["mask_token_id"] == MASK
    assert (d["conv_kernel_size"], d["conv_group_size"]) == (2, GROUP)
    assert (d["selector_rank"], d["selector_top_k"]) == (RANK, TOPK)
    assert d["output_multiplier"] == 1.0 and d["final_logit_softcapping"] is None
    assert not d["attention_sink_bias"] and d["attention_value_scale"] is None


def conv(x, base, dynamic, phase):
    """Grouped dynamic convolution over block columns: tap 0 current, tap 1 previous column."""
    dyn = dynamic.float().repeat_interleave(GROUP, -1)
    prev = F.pad(x[:-1].float(), (0, 0, 1, 0))
    return bf(
        (base[phase, 0].float() + dyn[:, 0]) * x.float()
        + (base[phase, 1].float() + dyn[:, 1]) * prev
    )


def prepare(x, w, prefix):
    dynamic = linear(x, w[prefix + ".kernel_projection.weight"]).reshape(
        x.shape[0], 2, 2, HIDDEN // GROUP
    )
    return conv(x, w[prefix + ".base_kernel"], dynamic[:, 0], 0), dynamic[:, 1]


class Drafter:
    def __init__(self, drafter_dir, checkpoint_dir):
        check_config(drafter_dir)
        self.w = load_drafter(drafter_dir)
        t = load_target(
            checkpoint_dir, ["model.language_model.embed_tokens.weight", "lm_head.weight"]
        )
        self.embed = t["model.language_model.embed_tokens.weight"]
        self.head = t["lm_head.weight"][:DOMAIN].float()

    def context(self, features):
        """features [T,10240] BF16 for positions 0..T-1 -> per layer (K [T,2,128], V [T,2,128])."""
        w, T = self.w, features.shape[0]
        h = norm(linear(features, w["fc.weight"]), w["hidden_norm.weight"])
        pos = torch.arange(T)
        out = []
        for layer in range(LAYERS):
            a = f"layers.{layer}.self_attn."
            k = rope(
                norm(linear(h, w[a + "k_proj.weight"]).view(T, KVH, HD), w[a + "k_norm.weight"]),
                pos,
            )
            v = linear(h, w[a + "v_proj.weight"]).view(T, KVH, HD)
            out.append((k, v))
        return out

    def hidden(self, cache, anchor, f, K):
        """Draft hidden [K,2048] (after the final norm) for the anchor at frontier position f."""
        w, W = self.w, K + 1
        ids = torch.full((W,), MASK, dtype=torch.long)
        ids[0] = anchor
        x = bf(self.embed[ids].float())
        pos = f + torch.arange(W)
        first = max(0, f + K - (WINDOW - 1))
        for layer in range(LAYERS):
            p, a = f"layers.{layer}.", f"layers.{layer}.self_attn."
            z, dyn = prepare(norm(x, w[p + "input_layernorm.weight"]), w, p + "attention_conv")
            q = rope(
                norm(linear(z, w[a + "q_proj.weight"]).view(W, QH, HD), w[a + "q_norm.weight"]), pos
            )
            k = rope(
                norm(linear(z, w[a + "k_proj.weight"]).view(W, KVH, HD), w[a + "k_norm.weight"]),
                pos,
            )
            v = linear(z, w[a + "v_proj.weight"]).view(W, KVH, HD)
            ck, cv = (t[first:f] for t in cache[layer])
            keys = torch.cat((ck, k), 0)
            values = torch.cat((cv, v), 0)
            kpos = torch.cat((torch.arange(first, f), pos))
            distance = pos[:, None] - kpos[None, :]
            visible = (distance >= 0) & (distance < WINDOW)
            qh = q.permute(1, 0, 2)  # [16,W,128]
            kh = keys.permute(1, 0, 2).repeat_interleave(QH // KVH, 0)
            vh = values.permute(1, 0, 2).repeat_interleave(QH // KVH, 0)
            scores = (qh @ kh.transpose(1, 2)) / HD**0.5
            scores = scores.masked_fill(~visible[None], float("-inf"))
            att = bf((scores.softmax(-1) @ vh).permute(1, 0, 2).reshape(W, QH * HD))
            delta = linear(att, w[a + "o_proj.weight"])
            x = bf(x + conv(delta, w[p + "attention_conv.base_kernel"], dyn, 1))
            z, dyn = prepare(norm(x, w[p + "post_attention_layernorm.weight"]), w, p + "mlp_conv")
            gate = linear(z, w[p + "mlp.gate_proj.weight"])
            up = linear(z, w[p + "mlp.up_proj.weight"])
            delta = linear(bf(F.silu(gate) * up), w[p + "mlp.down_proj.weight"])
            x = bf(x + conv(delta, w[p + "mlp_conv.base_kernel"], dyn, 1))
        return norm(x[1:], w["norm.weight"])

    def propose(self, h, anchor):
        """Greedy selector walk; returns (drafts [K], head-top1 [K], logits [K,DOMAIN])."""
        w = self.w
        logits = h @ self.head.t()
        values, ids = logits.topk(TOPK, -1)
        projected = linear(h, w["candidate_selector.hidden_projection.weight"])
        pred, succ = (
            w["candidate_selector.predecessor_codebook"],
            w["candidate_selector.successor_codebook"],
        )
        prev, drafts = int(anchor), []
        for j in range(h.shape[0]):
            score = values[j] + (succ[ids[j]].float() @ (pred[prev].float() * projected[j]))
            best = score.max()
            prev = int(ids[j][score == best].min())
            drafts.append(prev)
        return drafts, logits.argmax(-1).tolist(), logits


def stream_mean(residual):
    return bf(residual.float().mean(1))


def hc_read(residual, w, layer):
    """HF Qwen4Moe hyper-connection read of `layer`'s attention input from R [T,4,2048]."""
    prefix = f"model.language_model.layers.{layer}.attn_hyper_connection."
    T = residual.shape[0]
    R = residual.float()
    g = (1.0 + w[prefix + "hc_norm.weight"].float()).view(STREAMS, HIDDEN)
    Rhat = R * torch.rsqrt(R.square().mean(-1, keepdim=True) + EPS) * g
    flat = Rhat.reshape(T, STREAMS * HIDDEN)
    low = F.silu(linear(flat, w[prefix + "input_mix_weight_down.weight"]) / STREAMS)
    G = torch.sigmoid(linear(low, w[prefix + "input_mix_weight_up.weight"])).view(
        T, STREAMS, HIDDEN
    )
    return bf((G * Rhat).mean(1))


def residual(dump, sequence, layer, T):
    raw = np.fromfile(dump / f"residual_s{sequence}_l{layer}.bf16", dtype=np.uint16)
    assert raw.size == T * STREAMS * HIDDEN, (raw.size, T)
    return torch.from_numpy(raw.view(np.int16)).view(BF).view(T, STREAMS, HIDDEN)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--drafter",
        type=Path,
        required=True,
        help="RadixArk/Qwen4-35B-A3B-Dflash2 checkpoint directory",
    )
    ap.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Qwen/Qwen4-35B-A3B BF16 checkpoint directory",
    )
    ap.add_argument("--dump", type=Path, required=True, help="engine residual dump directory")
    ap.add_argument("--tokens", type=Path, required=True, help="raw I32 [S,T] target-greedy panel")
    ap.add_argument("--sequences", type=int, required=True, help="sequences in --tokens")
    ap.add_argument("--use", type=int, help="evaluate only the first N sequences")
    ap.add_argument("--first", type=int, required=True, help="first frontier (start of decode)")
    ap.add_argument("--K", type=int, default=7)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--taps", default="stream-mean,hc-read")
    ap.add_argument("--save-logits", type=Path, help="write per-frontier top-16 ids and logits")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    tokens = np.fromfile(args.tokens, dtype="<i4").reshape(args.sequences, -1)
    T = tokens.shape[1]
    drafter = Drafter(args.drafter, args.checkpoint)
    hc = None
    if "hc-read" in args.taps:
        names = [
            f"model.language_model.layers.{L + 1}.attn_hyper_connection.{n}.weight"
            for L in TAPS
            for n in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up")
        ]
        hc = load_target(args.checkpoint, names)
    report = {"K": args.K, "first": args.first, "stride": args.stride, "variants": {}}
    saved = {}
    for tap in args.taps.split(","):
        reached, accepted, top1_reached, top1_accepted = ([0] * args.K for _ in range(4))
        lengths = []
        start = time.time()
        for s in range(args.use or args.sequences):
            parts = []
            for L in TAPS:
                R = residual(args.dump, s, L, T)
                parts.append(stream_mean(R) if tap == "stream-mean" else hc_read(R, hc, L + 1))
            cache = drafter.context(torch.cat(parts, -1))
            seq = tokens[s]
            for f in range(args.first, T - args.K, args.stride):
                h = drafter.hidden(cache, int(seq[f]), f, args.K)
                drafts, top1, logits = drafter.propose(h, seq[f])
                if args.save_logits is not None:
                    v, i = logits.topk(TOPK, -1)
                    saved.setdefault(tap, []).append((s, f, i.numpy(), v.numpy(), drafts))
                n = 0
                while n < args.K and drafts[n] == seq[f + 1 + n]:
                    n += 1
                for j in range(min(n + 1, args.K)):
                    reached[j] += 1
                    accepted[j] += j < n
                m = 0
                while m < args.K and top1[m] == seq[f + 1 + m]:
                    m += 1
                for j in range(min(m + 1, args.K)):
                    top1_reached[j] += 1
                    top1_accepted[j] += j < m
                lengths.append(n)
        hops = [a / r if r else None for a, r in zip(accepted, reached, strict=True)]
        report["variants"][tap] = {
            "frontiers": len(lengths),
            "mean_accepted": float(np.mean(lengths)),
            "reached": reached,
            "accepted": accepted,
            "conditional_hops": hops,
            "head_top1_conditional_hops": [
                a / r if r else None for a, r in zip(top1_accepted, top1_reached, strict=True)
            ],
            "mean_accepted_capped": {
                str(k): float(np.mean(np.minimum(lengths, k))) for k in (3, 5, 7) if k <= args.K
            },
            "seconds": time.time() - start,
        }
        print(tap, json.dumps(report["variants"][tap]), flush=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    if args.save_logits is not None:
        np.savez(
            args.save_logits,
            **{
                f"{tap}_{name}": np.stack([row[k] for row in rows])
                for tap, rows in saved.items()
                for k, name in enumerate(("sequence", "frontier", "ids", "logits", "drafts"))
            },
        )


if __name__ == "__main__":
    main()
