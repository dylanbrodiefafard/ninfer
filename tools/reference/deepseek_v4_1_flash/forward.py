"""Independent CPU reference forward of DeepSeek-V4.1-Flash (the GSQ-RCO Coder GGUF weights).

Written from DeepSeek's reference `inference/model.py`, `kernel.py` and `engram.py` at revision
08c8657f and the formulas of `out/sol/deepseek-v41/model/README.md`; it shares no code with
production. It evaluates one token sequence from position 0 with every position's causal context
(the reference's `start_pos == 0` prefill), which by the per-query rule of the model equals decode
and chunked prefill at every position.

Numerics profiles:

- `exact`: the logical formulas in FP64 from the exactly decoded GGUF weights. The persistent state
  codecs are applied as specified state (SWA KV FP8 E4M3 / UE8M0-32, main compressed KV E2M1 /
  E4M3-16, index K and index Q E2M1 / UE8M0-32; `state_codecs.py`). Nothing else is rounded.
- `ref_fp8`: the same plus the reference's activation profile: every GEMM whose weight is FP8 or
  FP4 in the base checkpoint (wq_a, wq_b, wkv, wo_b, indexer.wq_b, the routed and shared experts
  and Engram wkv) takes its activation through the FP8 E4M3 / UE8M0-32 quant-dequant, and the
  attention output goes through it before wo_a. The BF16 weights (compressor, indexer wk and
  weights_proj, router, head) take unquantized activations, as in `model.py`'s `linear()`.

RoPE angles are position * frequency in FP64 (the logical formula); the reference forms them in
FP32, which differs by up to about 2e-3 rad for the fastest pair at position 40K, so long-panel
comparisons must state which angle precision they use.

`--replay-prompt P` evaluates decoder SWA bounded replay ([TR] Section 3.2.2, plan Section 4.3) of a
prompt of P tokens followed by the rest of the sequence as its teacher-forced continuation: the
encoder (layers 0-19) and layer 20's compressed rows and index keys run over every position, the
decoder (layers 20-39) over positions s = max(0, P - 128) onward, every decoder window truncated
at s. A continuation position p >= P sees the window [p - 127, p] >= s, so this is also what decode
after a replayed prefill computes; only logits at positions s and later exist.

`--matmul-dtype float32` runs the weight GEMMs in FP32 (norms, softmaxes, scores and state stay
FP64), the plan's configuration for the 40K-token panel.

Weights are streamed one layer at a time: the dense tensors of the layer are decoded, then each
routed expert that receives tokens is decoded, applied and dropped (at most `--threads` at once).
Engram rows are read from shard 6 by offset. Host memory is a few GB for short panels.

Run from the repository root, with the thread count capped for the shared host:

    python3 -m tools.reference.deepseek_v4_1_flash.forward \
        --gguf-dir /home/battlefront/ai/deepseek-v4.1-flash-gsq-rco-coder-gguf \
        --text "def fib(n):" --profile exact --out /path/out.npz
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "8")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from . import codecs, state_codecs  # noqa: E402
from .engram import ENGRAM_LAYERS, EngramConstants, hash_rows  # noqa: E402
from .gguf_read import GGUFModel, coder_shards  # noqa: E402

# Model constants (config.json text_config at 08c8657f; GGUF metadata is validated against them).
DIM = 5120
N_LAYERS = 40
VOCAB = 129280
N_HEADS = 64
HEAD_DIM = 512
ROPE_DIM = 64
Q_LORA = 1280
O_GROUPS = 8
O_LORA = 1024
WINDOW = 128
COMPRESS_RATIOS = (0, 0) + (2,) * 18 + (1,) * 20
KV_SOURCES = (2, 8, 14, 20)
INDEX_SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)
CANDIDATE_SOURCE = 20
DECODER_FIRST_LAYER = 20  # the causal encoder is layers 0-19 ([TR] Section 2.2)
CANDIDATE_BLOCKS = 2048
CANDIDATE_BLOCK_SIZE = 8
INDEX_HEADS = 32
INDEX_DIM = 128
INDEX_TOPK = 512
N_EXPERTS = 192
TOP_K = 6
INTER = 2304
ROUTE_SCALE = 1.5
SWIGLU_LIMIT = 10.0
HC = 4
SINKHORN_ITERS = 20
HC_EPS = 1e-6
NORM_EPS = 1e-20
ROPE_THETA = 10000.0
COMPRESS_ROPE_THETA = 160000.0
YARN_FACTOR = 16.0
YARN_ORIGINAL = 65536
YARN_BETA_FAST = 32
YARN_BETA_SLOW = 1
ENGRAM_DIM = 256
DSPARK_TARGET_LAYERS = (37, 38, 39)
PROFILES = ("exact", "ref_fp8")


def check_metadata(meta):
    """Closed check of the hyperparameters this reference hard-codes."""
    p = "deepseek41."
    expect = {
        p + "block_count": N_LAYERS,
        p + "embedding_length": DIM,
        p + "attention.head_count": N_HEADS,
        p + "attention.head_count_kv": 1,
        p + "attention.key_length": HEAD_DIM,
        p + "attention.value_length": HEAD_DIM,
        p + "rope.dimension_count": ROPE_DIM,
        p + "attention.q_lora_rank": Q_LORA,
        p + "attention.output_group_count": O_GROUPS,
        p + "attention.output_lora_rank": O_LORA,
        p + "attention.sliding_window": WINDOW,
        p + "expert_count": N_EXPERTS,
        p + "expert_used_count": TOP_K,
        p + "expert_feed_forward_length": INTER,
        p + "expert_gating_func": 4,
        p + "expert_shared_count": 1,
        p + "attention.indexer.head_count": INDEX_HEADS,
        p + "attention.indexer.key_length": INDEX_DIM,
        p + "attention.indexer.top_k": INDEX_TOPK,
        p + "attention.indexer.candidate_source_layer": CANDIDATE_SOURCE,
        p + "attention.indexer.candidate_top_k_blocks": CANDIDATE_BLOCKS,
        p + "attention.indexer.candidate_block_size": CANDIDATE_BLOCK_SIZE,
        p + "hyper_connection.count": HC,
        p + "hyper_connection.sinkhorn_iterations": SINKHORN_ITERS,
        p + "rope.scaling.original_context_length": YARN_ORIGINAL,
    }
    for key, value in expect.items():
        if int(meta[key]) != value:
            raise ValueError(f"{key} = {meta[key]}, expected {value}")
    close = {
        p + "expert_weights_scale": ROUTE_SCALE,
        p + "rope.freq_base": ROPE_THETA,
        p + "attention.compress_rope_freq_base": COMPRESS_ROPE_THETA,
        p + "rope.scaling.factor": YARN_FACTOR,
        p + "rope.scaling.yarn_beta_fast": YARN_BETA_FAST,
        p + "rope.scaling.yarn_beta_slow": YARN_BETA_SLOW,
        p + "attention.layer_norm_rms_epsilon": NORM_EPS,
        p + "hyper_connection.epsilon": HC_EPS,
    }
    for key, value in close.items():
        if not math.isclose(float(meta[key]), value, rel_tol=1e-6):
            raise ValueError(f"{key} = {meta[key]}, expected {value}")
    lists = {
        p + "attention.compress_ratios": (*COMPRESS_RATIOS, 0, 0, 0),
        p + "attention.kv_source_layers": KV_SOURCES,
        p + "attention.indexer.source_layers": INDEX_SOURCES,
        p + "ple.layers": ENGRAM_LAYERS,
    }
    for key, value in lists.items():
        if tuple(int(v) for v in meta[key]) != value:
            raise ValueError(f"{key} = {list(meta[key])}, expected {list(value)}")
    for key in ("swiglu_clamp_exp", "swiglu_clamp_shexp"):
        clamps = [float(v) for v in meta[p + key]]
        if len(clamps) < N_LAYERS or any(c != SWIGLU_LIMIT for c in clamps[:N_LAYERS]):
            raise ValueError("unexpected SwiGLU clamp")
    if not bool(meta[p + "expert_weights_norm"]):
        raise ValueError("expected normalized routing weights")


class Weights:
    """Decoded views of the GGUF tensors. A 2-D tensor with GGUF ne = (K, N) is returned as the
    row-major [N, K] matrix (torch's [out, in]); values are the codec's exact float32."""

    def __init__(self, model: GGUFModel):
        self.model = model

    def info(self, name):
        return self.model.tensors[name]

    def vec(self, name) -> np.ndarray:
        info = self.info(name)
        return codecs.decode(info.type_name, self.model.raw(name)).astype(np.float64)

    def mat(self, name) -> np.ndarray:
        info = self.info(name)
        k, n = info.ne[0], info.n_elems // info.ne[0]
        return codecs.decode(info.type_name, self.model.raw(name)).reshape(n, k)

    def rows(self, name, row_ids) -> np.ndarray:
        info = self.info(name)
        rb = self.model.row_bytes(name)
        row_ids = np.asarray(row_ids, dtype=np.int64)
        byte_index = row_ids[:, None] * rb + np.arange(rb)[None, :]
        raw = self.model.gather(name, byte_index.reshape(-1))
        return codecs.decode(info.type_name, raw).reshape(row_ids.size, info.ne[0])

    def expert(self, name, e) -> np.ndarray:
        """Expert e of a stacked [E, N, K] tensor (ne = (K, N, E)), as [N, K]."""
        info = self.info(name)
        k, n, experts = info.ne
        size = info.nbytes // experts
        raw = np.asarray(self.model.raw(name, e * size, size))
        return codecs.decode(info.type_name, raw).reshape(n, k)


@dataclass
class Numerics:
    profile: str = "exact"
    matmul_dtype: type = np.float64

    def act(self, x):
        """The reference FP8 activation quant-dequant, in the ref_fp8 profile only."""
        return state_codecs.fp8_ue8m0(x, 32) if self.profile == "ref_fp8" else x

    def linear(self, x, w, quantized_activation):
        """y = x @ w.T for w [N, K]; the activation is FP8-quantized first when the base
        checkpoint's weight is FP8/FP4 (quantized_activation) and the profile asks for it."""
        if quantized_activation:
            x = self.act(x)
        dt = self.matmul_dtype
        return (np.asarray(x, dtype=dt) @ w.astype(dt, copy=False).T).astype(np.float64)


def rmsnorm(x, weight):
    return weight * (x / np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + NORM_EPS))


def rope_freqs(ratio):
    """Per-pair frequencies of the trailing 64 dims: theta 160000 with YaRN at ratio > 0,
    theta 10000 without YaRN in the SWA-only layers."""
    i = np.arange(0, ROPE_DIM, 2, dtype=np.float64)
    if ratio == 0:
        return ROPE_THETA ** (-i / ROPE_DIM)
    base = COMPRESS_ROPE_THETA
    freqs = base ** (-i / ROPE_DIM)

    def corrected_dim(rotations):
        return ROPE_DIM * math.log(YARN_ORIGINAL / (rotations * 2 * math.pi)) / (2 * math.log(base))

    low = max(math.floor(corrected_dim(YARN_BETA_FAST)), 0)
    high = min(math.ceil(corrected_dim(YARN_BETA_SLOW)), ROPE_DIM - 1)
    ramp = np.clip((np.arange(ROPE_DIM // 2, dtype=np.float64) - low) / max(high - low, 1e-3), 0, 1)
    return freqs / YARN_FACTOR * ramp + freqs * (1 - ramp)


def rope(x, positions, freqs, inverse=False):
    """Rotate the trailing 64 dims of x [..., D] as interleaved pairs (2i, 2i+1) by
    positions * freqs[i]; `positions` broadcasts against x's leading dims (one per row)."""
    out = np.array(x, dtype=np.float64, copy=True)
    angle = np.asarray(positions, dtype=np.float64)[..., None] * freqs  # [..., 32]
    if inverse:
        angle = -angle
    while angle.ndim < out.ndim:
        angle = angle[..., None, :]
    cos, sin = np.cos(angle), np.sin(angle)
    tail = out[..., -ROPE_DIM:]
    a, b = tail[..., 0::2].copy(), tail[..., 1::2].copy()
    tail[..., 0::2] = a * cos - b * sin
    tail[..., 1::2] = a * sin + b * cos
    return out


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def hc_mixes(X, fn, scale, base):
    """pre [T, 4], post [T, 4], comb [T, 4, 4] from the stream X [T, 4, D] (kernel.py
    hc_split_sinkhorn): m = (fn . flat(X)) * rsqrt(mean(flat(X)^2) + eps); comb is a row softmax
    plus eps, a column normalization, then 19 row/column passes."""
    x = X.reshape(X.shape[0], HC * DIM)
    m = (x @ fn.T) / np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + NORM_EPS)
    pre = sigmoid(m[:, :HC] * scale[0] + base[:HC]) + HC_EPS
    post = 2.0 * sigmoid(m[:, HC : 2 * HC] * scale[1] + base[HC : 2 * HC])
    comb = (m[:, 2 * HC :] * scale[2] + base[2 * HC :]).reshape(-1, HC, HC)
    comb = np.exp(comb - comb.max(axis=-1, keepdims=True))
    comb = comb / comb.sum(axis=-1, keepdims=True) + HC_EPS
    comb = comb / (comb.sum(axis=-2, keepdims=True) + HC_EPS)
    for _ in range(SINKHORN_ITERS - 1):
        comb = comb / (comb.sum(axis=-1, keepdims=True) + HC_EPS)
        comb = comb / (comb.sum(axis=-2, keepdims=True) + HC_EPS)
    return pre, post, comb


def hc_pre(X, mix):
    return (mix[:, None, :] @ X)[:, 0, :]


def hc_post(f, X, post, comb):
    """X'_k = post_k * f + sum_j comb[j, k] * X_j."""
    return post[:, :, None] * f[:, None, :] + np.swapaxes(comb, 1, 2) @ X


@dataclass
class SourceState:
    """What a KV source layer publishes to its consumers: the main compressed rows (after RoPE and
    the E2M1/E4M3-16 codec) and the index keys (after RoPE and MXFP4), one row per group."""

    ratio: int
    main: np.ndarray  # [G, 512]
    index_k: np.ndarray  # [G, 128]


@dataclass
class Trace:
    """Per-layer diagnostics and the outputs other tools consume."""

    routes: list = field(default_factory=list)  # [layer] -> (ids [T, 6], weights [T, 6])
    layer_rms: list = field(default_factory=list)  # [layer] -> rms of X after the block, per token
    finite: list = field(default_factory=list)
    dspark_features: list = field(default_factory=list)  # means of the inputs to layers 37-39
    replay_source: SourceState | None = None
    decoder_swa: list = field(default_factory=list)


class Reference:
    def __init__(
        self,
        model: GGUFModel,
        numerics: Numerics,
        threads: int = 8,
        query_chunk: int = 64,
        row_block: int = 1024,
    ):
        check_metadata(model.metadata)
        self.w = Weights(model)
        self.num = numerics
        self.threads = threads
        self.query_chunk = query_chunk
        self.row_block = row_block
        self.engram = EngramConstants.from_gguf_metadata(model.metadata)

    # ---------------------------------------------------------------- attention pieces

    def _compressor(self, L, x, positions):
        """Compressed latents of source layer L (pre-RoPE), one per complete group, with the
        group's RoPE position j * ratio."""
        ratio = COMPRESS_RATIOS[L]
        pre = f"blk.{L}."
        wkv = self.w.mat(pre + "attn_compressor_kv.weight")
        norm = self.w.vec(pre + "attn_compressor_norm.weight")
        kv = self.num.linear(x, wkv, False)
        if ratio == 1:
            return rmsnorm(kv, norm), positions.copy()
        score = self.num.linear(x, self.w.mat(pre + "attn_compressor_gate.weight"), False)
        groups = x.shape[0] // ratio
        kv = kv[: groups * ratio].reshape(groups, ratio, HEAD_DIM)
        score = score[: groups * ratio].reshape(groups, ratio, HEAD_DIM)
        p = np.exp(score - score.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)  # per-channel softmax over the group's tokens
        latent = (p * kv).sum(axis=1)
        return rmsnorm(latent, norm), np.arange(groups) * ratio

    def _source(self, L, x, positions, freqs):
        latent, group_pos = self._compressor(L, x, positions)
        pre = f"blk.{L}."
        wk = self.w.mat(pre + "indexer.attn_k.weight")
        k_norm = self.w.vec(pre + "indexer.k_norm.weight")
        ik = rmsnorm(self.num.linear(latent, wk, False), k_norm)
        ik = state_codecs.fp4_ue8m0(rope(ik, group_pos, freqs), 32)
        main = state_codecs.fp4_e4m3(rope(latent, group_pos, freqs), 16)
        return SourceState(COMPRESS_RATIOS[L], main, ik)

    def _index_select(self, L, x, qr, positions, freqs, source, candidates):
        """Top-k compressed rows per query (sorted, -1 padded) at index layer L, and at the
        candidate source layer the per-query pool of 8-row blocks."""
        pre = f"blk.{L}."
        T = x.shape[0]
        G = source.index_k.shape[0]
        ratio = source.ratio
        topk = np.full((T, INDEX_TOPK), -1, dtype=np.int64)
        pool = None
        if G == 0:
            return topk, pool
        iq = self.num.linear(qr, self.w.mat(pre + "indexer.attn_q_b.weight"), True)
        iq = rope(iq.reshape(T, INDEX_HEADS, INDEX_DIM), positions[:, None], freqs)
        iq = state_codecs.fp4_ue8m0(iq, 32)
        weights = self.num.linear(x, self.w.mat(pre + "indexer.proj.weight"), False)
        weights *= INDEX_DIM**-0.5 * INDEX_HEADS**-0.5
        n_blocks = -(-G // CANDIDATE_BLOCK_SIZE)
        if L == CANDIDATE_SOURCE:
            pool = np.zeros((T, n_blocks), dtype=bool)
        ik = source.index_k
        for q0 in range(0, T, self.query_chunk):
            q1 = min(T, q0 + self.query_chunk)
            score = np.zeros((q1 - q0, G))
            for h in range(INDEX_HEADS):
                score += np.maximum(iq[q0:q1, h] @ ik.T, 0.0) * weights[q0:q1, h, None]
            visible = (positions[q0:q1] + 1) // ratio  # [Q]
            score[np.arange(G)[None, :] >= visible[:, None]] = -np.inf
            if L == CANDIDATE_SOURCE:
                padded = np.full((q1 - q0, n_blocks * CANDIDATE_BLOCK_SIZE), -np.inf)
                padded[:, :G] = score
                block = padded.reshape(q1 - q0, n_blocks, CANDIDATE_BLOCK_SIZE).max(axis=-1)
                last = (visible - 1) // CANDIDATE_BLOCK_SIZE
                has_last = visible > 0
                block[np.flatnonzero(has_last), last[has_last]] = np.inf
                keep = min(CANDIDATE_BLOCKS, n_blocks)
                order = _top_indices(block, keep)
                rows = np.arange(q1 - q0)[:, None]
                pool[q0:q1][rows, order] = block[rows, order] > -np.inf
            elif candidates is not None:
                allowed = np.repeat(candidates[q0:q1], CANDIDATE_BLOCK_SIZE, axis=1)[:, :G]
                score[~allowed] = -np.inf
            k = np.minimum(INDEX_TOPK, visible)
            kmax = int(k.max()) if k.size else 0
            if kmax == 0:
                continue
            order = _top_indices(score, kmax)
            picked = np.take_along_axis(score, order, axis=1)
            order = np.where(
                (np.arange(kmax)[None, :] < k[:, None]) & np.isfinite(picked), order, -1
            )
            order = np.sort(np.where(order < 0, np.iinfo(np.int64).max, order), axis=1)
            topk[q0:q1, :kmax] = np.where(order == np.iinfo(np.int64).max, -1, order)
        return topk, pool

    def _attention(self, L, x, positions, state, own_source=True, capture=None):
        """Layer L's attention output for rows x at the consecutive positions `positions`; each
        row's window is truncated at positions[0] (0 for a full forward, the replay start for a
        decoder tail). own_source=False keeps the source state the caller already set."""
        pre = f"blk.{L}."
        T = x.shape[0]
        ratio = COMPRESS_RATIOS[L]
        freqs = rope_freqs(ratio)
        qr = rmsnorm(
            self.num.linear(x, self.w.mat(pre + "attn_q_a.weight"), True),
            self.w.vec(pre + "attn_q_a_norm.weight"),
        )
        kv = rmsnorm(
            self.num.linear(x, self.w.mat(pre + "attn_kv.weight"), True),
            self.w.vec(pre + "attn_kv_a_norm.weight"),
        )
        kv = state_codecs.fp8_ue8m0(rope(kv, positions, freqs), 32)
        if capture is not None:
            capture.decoder_swa.append(kv[-WINDOW:].astype(np.float32))

        main = None
        topk = None
        if ratio:
            if L in KV_SOURCES and own_source:
                state["source"] = self._source(L, x, positions, freqs)
            source = state["source"]
            if capture is not None and L == DECODER_FIRST_LAYER:
                capture.replay_source = source
            if L in INDEX_SOURCES:
                topk, pool = self._index_select(
                    L, x, qr, positions, freqs, source, state.get("candidates")
                )
                if pool is not None:
                    state["candidates"] = pool
                state["topk"] = topk
            topk = state["topk"]
            main = source.main

        sink = self.w.vec(pre + "attn_sinks.weight")
        wq_b = self.w.mat(pre + "attn_q_b.weight")
        wo_a = self.w.mat(pre + "attn_output_a.weight").reshape(O_GROUPS, O_LORA, -1)
        wo_b = self.w.mat(pre + "attn_output_b.weight")
        scale = HEAD_DIM**-0.5
        out = np.empty((T, DIM))
        # The per-head queries and outputs ([T, 64, 512] each) are formed one block of rows at a
        # time, so memory stays bounded at long panels; every row's arithmetic is independent of
        # the blocking (the activation codec groups along the feature axis only).
        for b0 in range(0, T, self.row_block):
            b1 = min(T, b0 + self.row_block)
            q = self.num.linear(qr[b0:b1], wq_b, True).reshape(b1 - b0, N_HEADS, HEAD_DIM)
            q = rope(q, positions[b0:b1, None], freqs)
            o = np.empty((b1 - b0, N_HEADS, HEAD_DIM))
            for q0 in range(b0, b1, self.query_chunk):
                q1 = min(b1, q0 + self.query_chunk)
                t = positions[q0:q1]
                win = t[:, None] - (WINDOW - 1) + np.arange(WINDOW)[None, :]  # [Q, 128]
                win_ok = win >= positions[0]
                keys = kv[np.maximum(win - positions[0], 0)]  # [Q, 128, 512]
                valid = win_ok
                if main is not None:
                    sel = topk[q0:q1]
                    keys = np.concatenate([keys, main[np.maximum(sel, 0)]], axis=1)
                    valid = np.concatenate([win_ok, sel >= 0], axis=1)
                s = (q[q0 - b0 : q1 - b0] @ np.swapaxes(keys, 1, 2)) * scale
                s = np.where(valid[:, None, :], s, -np.inf)
                m = np.maximum(s.max(axis=-1), sink[None, :])  # [Q, H]
                p = np.exp(s - m[..., None])
                denom = p.sum(axis=-1) + np.exp(sink[None, :] - m)
                o[q0 - b0 : q1 - b0] = (p @ keys) / denom[..., None]
            o = rope(o, positions[b0:b1, None], freqs, inverse=True)
            o = self.num.act(o.reshape(b1 - b0, O_GROUPS, (N_HEADS // O_GROUPS) * HEAD_DIM))
            o2 = np.concatenate(
                [self.num.linear(o[:, g], wo_a[g], False) for g in range(O_GROUPS)], axis=1
            )
            out[b0:b1] = self.num.linear(o2, wo_b, True)
        return out

    # ---------------------------------------------------------------- MoE

    def _expert(self, x, w1, w3, w2, route_weight):
        g = self.num.linear(x, w1, True)
        u = self.num.linear(x, w3, True)
        u = np.clip(u, -SWIGLU_LIMIT, SWIGLU_LIMIT)
        g = np.minimum(g, SWIGLU_LIMIT)
        h = g * sigmoid(g) * u
        if route_weight is not None:
            h = h * route_weight[:, None]
        return self.num.linear(h, w2, True)

    def _moe(self, L, y, trace):
        pre = f"blk.{L}."
        logits = self.num.linear(y, self.w.mat(pre + "ffn_gate_inp.weight"), False)
        scores = np.sqrt(np.logaddexp(0.0, logits))
        biased = scores + self.w.vec(pre + "exp_probs_b.bias")[None, :]
        ids = _top_indices(biased, TOP_K)
        weights = np.take_along_axis(scores, ids, axis=1)
        weights = weights / (weights.sum(axis=1, keepdims=True) + 1e-20) * ROUTE_SCALE
        trace.routes.append((ids.astype(np.int16), weights.astype(np.float32)))

        out = self._expert(
            y,
            self.w.mat(pre + "ffn_gate_shexp.weight"),
            self.w.mat(pre + "ffn_up_shexp.weight"),
            self.w.mat(pre + "ffn_down_shexp.weight"),
            None,
        )

        def run(e):
            tok, slot = np.nonzero(ids == e)
            w1 = self.w.expert(pre + "ffn_gate_exps.weight", e)
            w3 = self.w.expert(pre + "ffn_up_exps.weight", e)
            w2 = self.w.expert(pre + "ffn_down_exps.weight", e)
            return tok, self._expert(y[tok], w1, w3, w2, weights[tok, slot])

        experts = sorted(set(ids.reshape(-1).tolist()))
        with ThreadPoolExecutor(max_workers=self.threads) as pool:
            for tok, contrib in pool.map(run, experts):  # map preserves expert order
                out[tok] += contrib  # a token routes to an expert at most once
        return out

    # ---------------------------------------------------------------- Engram

    def _engram_rows(self, rows):
        """IQ4_NL rows [T, 24] of the concatenated table as decoded values [T, 24 * 256]."""
        name = "per_layer_token_embd.weight"
        flat = rows.reshape(-1)
        return self.w.rows(name, flat).reshape(rows.shape[0], -1).astype(np.float64)

    def _engram(self, L, X, rows):
        pre = f"blk.{L}."
        e = self._engram_rows(rows)
        kv = self.num.linear(e, self.w.mat(pre + "engram_kv.weight"), True)  # [T, 5 * 5120]
        key = kv[:, : HC * DIM].reshape(-1, HC, DIM)
        value = kv[:, HC * DIM :]
        gate_w = self.w.mat(pre + "engram_gate.weight").astype(np.float64)  # [4, 5120]
        rstd = 1.0 / np.sqrt(np.mean(np.square(X), axis=-1) + NORM_EPS)
        rstd = rstd / np.sqrt(np.mean(np.square(key), axis=-1) + NORM_EPS)
        dot = np.sum(X * gate_w[None] * key, axis=-1) * rstd * DIM**-0.5
        gate = sigmoid(np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot))
        return X + gate[..., None] * value[:, None, :]

    # ---------------------------------------------------------------- full forward

    def forward(
        self, token_ids, log=print, logit_positions=None, replay_prompt=None, state_taps=False
    ):
        """Logits [P, vocab] at `logit_positions` (every position when None) and the trace; the
        DSpark features are kept at the same positions. With replay_prompt, the decoder runs
        bounded replay of that prompt length (module docstring); logit positions must then lie
        at or after the replay start, and route ids of positions the decoder skips are -1."""
        token_ids = np.asarray(token_ids, dtype=np.int64)
        T = token_ids.size
        start = 0 if replay_prompt is None else max(0, int(replay_prompt) - WINDOW)
        keep = np.arange(start, T) if logit_positions is None else np.asarray(logit_positions)
        if keep.size and keep.min() < start:
            raise ValueError(f"logit positions before the replay start {start}")
        positions = np.arange(T)
        trace = Trace()
        emb = self.w.rows("token_embd.weight", token_ids).astype(np.float64)
        X = np.repeat(emb[:, None, :], HC, axis=1)
        engram_rows = hash_rows(self.engram, token_ids)  # [T, 2, 24]
        pre_prev = np.zeros((T, HC))
        pre_prev[:, 0] = 1.0
        state = {}
        base = 0  # the position of row 0 of X
        for L in range(N_LAYERS):
            t0 = time.time()
            pre = f"blk.{L}."
            own_source = True
            if L == DECODER_FIRST_LAYER and start > 0:
                # The decoder's global KV from every position's layer-20 attention input, then
                # the decoder over the replay rows only.
                x_all = rmsnorm(hc_pre(X, pre_prev), self.w.vec(pre + "attn_norm.weight"))
                state["source"] = self._source(L, x_all, positions, rope_freqs(COMPRESS_RATIOS[L]))
                own_source = False
                X, pre_prev, positions, base = X[start:], pre_prev[start:], positions[start:], start
            if L in ENGRAM_LAYERS:
                X = self._engram(L, X, engram_rows[:, ENGRAM_LAYERS.index(L)])
            if L in DSPARK_TARGET_LAYERS:
                trace.dspark_features.append(X[keep - base].mean(axis=1).astype(np.float32))
            a_pre, a_post, a_comb = hc_mixes(
                X,
                self.w.mat(pre + "hc_attn_fn.weight").astype(np.float64),
                self.w.vec(pre + "hc_attn_scale.weight"),
                self.w.vec(pre + "hc_attn_base.weight"),
            )
            x = rmsnorm(hc_pre(X, pre_prev), self.w.vec(pre + "attn_norm.weight"))
            capture = trace if state_taps and L >= DECODER_FIRST_LAYER else None
            X = hc_post(
                self._attention(L, x, positions, state, own_source, capture), X, a_post, a_comb
            )
            f_pre, f_post, f_comb = hc_mixes(
                X,
                self.w.mat(pre + "hc_ffn_fn.weight").astype(np.float64),
                self.w.vec(pre + "hc_ffn_scale.weight"),
                self.w.vec(pre + "hc_ffn_base.weight"),
            )
            y = rmsnorm(hc_pre(X, a_pre), self.w.vec(pre + "ffn_norm.weight"))
            X = hc_post(self._moe(L, y, trace), X, f_post, f_comb)
            if base > 0:
                ids, weights = trace.routes[-1]
                padded_ids = np.full((T, TOP_K), -1, dtype=ids.dtype)
                padded_weights = np.zeros((T, TOP_K), dtype=weights.dtype)
                padded_ids[base:], padded_weights[base:] = ids, weights
                trace.routes[-1] = (padded_ids, padded_weights)
            pre_prev = f_pre
            rms = np.sqrt(np.mean(np.square(X), axis=(1, 2)))
            if base > 0:  # positions the decoder skips have no residual: NaN
                rms = np.concatenate([np.full(base, np.nan), rms])
            trace.layer_rms.append(rms.astype(np.float32))
            finite = bool(np.isfinite(X).all())
            trace.finite.append(finite)
            log(
                f"layer {L:2d}: rms mean {np.nanmean(rms):.4g} max {np.nanmax(rms):.4g} finite {finite} ({time.time() - t0:.1f} s)"
            )
            if not finite:
                raise FloatingPointError(f"non-finite residual after layer {L}")
        h = rmsnorm(hc_pre(X[keep - base], pre_prev[keep - base]), self.w.vec("output_norm.weight"))
        logits = self._head(h)
        return logits, trace

    def _head(self, h, rows_per_chunk=8192):
        name = "output.weight"
        info = self.w.info(name)
        rb = self.w.model.row_bytes(name)
        n = info.ne[1]
        out = np.empty((h.shape[0], n), dtype=np.float32)
        for r0 in range(0, n, rows_per_chunk):
            r1 = min(n, r0 + rows_per_chunk)
            raw = np.asarray(self.w.model.raw(name, r0 * rb, (r1 - r0) * rb))
            w = codecs.decode(info.type_name, raw).reshape(r1 - r0, info.ne[0])
            out[:, r0:r1] = self.num.linear(h, w, False)  # FP32 head of the reference, unquantized
        return out


def _top_indices(score, k):
    """Indices of the k largest entries per row, ties broken toward the lower index (torch.topk
    leaves ties unspecified, so comparisons against this oracle use near-tie margins)."""
    order = np.argsort(-score, axis=1, kind="stable")
    return order[:, :k]


def dspark_window(artifact_path, features, positions):
    """Project the reference features from the represented DSpark weights, then apply SWA's codec."""
    from tools.artifact.container import Artifact

    from .ninfer_decode import decode_w8_row_split

    def weight(artifact, name, rows, cols):
        return decode_w8_row_split(
            np.frombuffer(artifact.payload(name), dtype=np.uint8), rows, cols
        )

    def norm(artifact, name):
        return np.frombuffer(artifact.payload(name), dtype="<f4").copy()

    with Artifact(artifact_path) as artifact:
        x = features.reshape(len(features), 3 * DIM).astype(np.float32)
        x = x @ weight(artifact, "dspark/main_proj", DIM, 3 * DIM).T
        x = rmsnorm(x, norm(artifact, "dspark/main_norm"))
        rings = []
        for stage in range(3):
            prefix = f"dspark/stages/{stage}/attention/"
            kv = rmsnorm(
                x @ weight(artifact, prefix + "kv", HEAD_DIM, DIM).T,
                norm(artifact, prefix + "kv_norm"),
            )
            rings.append(state_codecs.fp8_ue8m0(rope(kv, positions, rope_freqs(0)), 32))
        return np.asarray(rings, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash CPU reference forward")
    parser.add_argument("--gguf-dir", type=Path, required=True)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="raw text; BOS is prepended and special tokens are recognised")
    src.add_argument("--token-ids", type=Path, help="JSON list of token ids (used as given)")
    parser.add_argument("--profile", choices=PROFILES, default="exact")
    parser.add_argument("--matmul-dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--logit-stride",
        type=int,
        default=1,
        help="keep the logits and DSpark features of every n-th position only (long panels)",
    )
    parser.add_argument(
        "--replay-prompt",
        type=int,
        help="decoder bounded replay of a prompt of this many tokens (module docstring)",
    )
    parser.add_argument("--state-artifact", type=Path, help="DSpark .ninfer for replay state taps")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    model = GGUFModel(coder_shards(args.gguf_dir))
    if args.text is not None:
        from .tokenizer import BOS_ID, Tokenizer

        tok = Tokenizer.from_gguf_metadata(model.metadata)
        ids = [BOS_ID, *tok.encode(args.text)]
    else:
        tok = None
        ids = json.loads(args.token_ids.read_text())
    numerics = Numerics(args.profile, np.float64 if args.matmul_dtype == "float64" else np.float32)
    ref = Reference(model, numerics, threads=args.threads)
    t0 = time.time()
    first = 0 if args.replay_prompt is None else max(0, args.replay_prompt - WINDOW)
    logit_positions = np.arange(first, len(ids), args.logit_stride)
    if args.state_artifact is not None and (
        args.replay_prompt != len(ids) or args.logit_stride != 1
    ):
        parser.error(
            "--state-artifact needs --replay-prompt of exactly the input length and stride 1"
        )
    logits, trace = ref.forward(
        ids,
        logit_positions=logit_positions,
        replay_prompt=args.replay_prompt,
        state_taps=args.state_artifact is not None,
    )
    features = np.stack(trace.dspark_features, axis=1)
    state = {}
    if args.state_artifact is not None:
        source = trace.replay_source
        state = {
            "main": source.main.astype(np.float32),
            "keys": source.index_k.astype(np.float32),
            "decoder": np.stack(trace.decoder_swa),
            "dspark": dspark_window(args.state_artifact, features, logit_positions),
        }
    print(f"forward of {len(ids)} tokens in {time.time() - t0:.0f} s")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        token_ids=np.asarray(ids, dtype=np.int64),
        logit_positions=logit_positions,
        logits=logits,
        route_ids=np.stack([r[0] for r in trace.routes]),
        route_weights=np.stack([r[1] for r in trace.routes]),
        layer_rms=np.stack(trace.layer_rms),
        dspark_features=features,
        profile=np.array(args.profile),
        replay_prompt=np.array(-1 if args.replay_prompt is None else args.replay_prompt),
        matmul_dtype=np.array(args.matmul_dtype),
        **state,
    )
    if args.logit_stride == 1 and args.replay_prompt is None:
        summarize(ids, logits, tok)


def summarize(ids, logits, tok=None, print_fn=print):
    """Teacher-forced next-token statistics and the top tokens of the last positions."""
    lg = logits.astype(np.float64)
    lse = np.log(np.exp(lg - lg.max(axis=1, keepdims=True)).sum(axis=1)) + lg.max(axis=1)
    nxt = np.asarray(ids[1:])
    nll = lse[:-1] - lg[np.arange(len(nxt)), nxt]
    top1 = lg[:-1].argmax(axis=1) == nxt
    print_fn(
        f"teacher-forced: mean NLL {nll.mean():.3f} nats, top-1 {top1.mean() * 100:.1f}% over {len(nxt)} tokens"
    )
    for t in range(max(0, len(ids) - 4), len(ids)):
        best = np.argsort(-lg[t])[:5]
        names = [repr(tok.decode([int(b)])) if tok else str(int(b)) for b in best]
        print_fn(f"pos {t}: top-5 {', '.join(names)}")


if __name__ == "__main__":
    main()
