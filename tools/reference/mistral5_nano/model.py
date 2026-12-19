"""Layer-streamed reference forward of the Mistral 5 Nano text trunk.

Implements plans/mistral5-nano/reference-spec.md Sections 1-5 (section numbers below refer to
it) for a batch of independent sequences that each start at position 0. Blocks run one at a time
over the whole batch, so a block's weights are loaded once per panel and the 28 routed-expert
banks (48 GB) are never resident together.

Every value is FP32 unless a `Profile` field names a semantic cast: the oracle evaluates the
logical formula from the represented inputs (BF16 or MXFP4 weights, decoded exactly) and applies
only the casts a profile selects. The two profiles of spec Section 5.4 are:

  oracle B  `Profile()`: BF16 linears, exact KV and indexer values.
  oracle A  `Profile.served()`: the reference's served function: MXFP8 W8A8 for the linears that
            carry a `qscale_weight`, FP8 KV and FP8 indexer rows.

The remaining fields describe the product formats the S2 format study weighs against oracle A
(plan Section 4): MXFP8 for linears the reference serves in BF16, NVFP4 KV, and BF16 activations
for the MXFP8 linears.

Routed-expert activations stay exact in both (the reference's SM90 W4A16 route); the residual
streams are FP32, where the reference rounds them to BF16 (spec Section 8, item 1).
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .checkpoint import (
    Block,
    Checkpoint,
    ceil_pow2_scale,
    decode_mxfp4,
    mx_group_quantize,
    mxfp8_weight,
    nvfp4_g16_quantize,
)

_RMS_EPS = 1e-5
_L2_EPS = 1e-6
_INDEXER_LN_EPS = 1e-6
_ACT_CLAMP = 16.0  # squared_relu_tanh_clamp_scale
_GDP_UPDATES = 3  # gdp.num_householder
_KV_GROUP = 128
_INDEXER_GROUP = 128


class KvFormat(enum.Enum):
    """Stored format of the sparse-MQA K and V rows (the MTP's KV is BF16 in every profile)."""

    EXACT = "exact"
    FP8_G128 = "fp8-g128"  # the trained format: E4M3 with a ceil-power-of-two scale per 128
    NVFP4_G16 = "nvfp4-g16"  # NInfer's QSA format: E2M1 with an E4M3 amax/6 scale per 16


class Mxfp8Class(enum.Enum):
    """Linears the reference serves in BF16 that a profile may store as MXFP8, with power-of-two
    scales computed by the served linears' own rule (plan Section 4)."""

    GDP = "gdp"  # wq, wk, wv, wo_gate, w_decay, w_beta and wo of the 32 GDP mixers
    LATENT = "latent"  # routed_expert_down_proj and routed_expert_up_proj of every MoE


@dataclass(frozen=True)
class Profile:
    """Which semantic casts the forward applies (see the module docstring)."""

    mxfp8_linears: bool = False  # the linears that carry a stored qscale_weight
    mxfp8_extra: frozenset[Mxfp8Class] = frozenset()
    mxfp8_activations: bool = True  # quantize an MXFP8 linear's input (W8A8); False is W8A16
    kv: KvFormat = KvFormat.EXACT
    fp8_indexer: bool = False

    @staticmethod
    def served() -> Profile:
        return Profile(mxfp8_linears=True, kv=KvFormat.FP8_G128, fp8_indexer=True)


@dataclass
class Outputs:
    """Per-panel results: final normed hidden states, and route counts [28, 512]."""

    hidden: torch.Tensor | None = None
    route_counts: torch.Tensor | None = None
    block_streams_rms: list[float] = field(default_factory=list)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = _RMS_EPS) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), weight, bias, _INDEXER_LN_EPS)


def clamped_relu2(h: torch.Tensor) -> torch.Tensor:
    """act(h) = relu(16 tanh(h/16))^2 (spec Section 4.1)."""
    return torch.relu(_ACT_CLAMP * torch.tanh(h / _ACT_CLAMP)).square()


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(dim=-1, keepdim=True) + _L2_EPS)


class Trunk:
    """The 40-block trunk with its embedding, readout and head."""

    def __init__(self, checkpoint: Checkpoint, profile: Profile, device: torch.device):
        self.ckpt = checkpoint
        self.profile = profile
        self.device = device
        params = checkpoint.params
        self.dim = params["dim"]
        self.vocab = params["vocab_size"]
        moe = params["moe"]
        self.experts = moe["num_experts"]
        self.top_k = moe["num_experts_per_tok"]
        self.routed_scale = moe["routed_scale"]
        gdp = params["gdp"]
        self.gdp_heads = gdp["n_qk_heads"]
        self.gdp_dk = gdp["qk_head_dim"]
        self.gdp_dv = gdp["v_head_dim"]
        if gdp["num_householder"] != _GDP_UPDATES or gdp["n_v_heads"] != self.gdp_heads:
            raise ValueError("unsupported GDP geometry")
        self.heads = params["n_heads"]
        self.head_dim = params["head_dim"]
        if params["n_kv_heads"] != 1:
            raise ValueError("the sparse attention is MQA with one KV head")
        dsa = params["dsa"]
        self.index_heads = dsa["n_heads"]
        self.index_dim = dsa["head_dim"]
        self.index_topk = dsa["topk"]
        self.streams = params["residual"]["wide_residual"]["num_residuals"]
        self.max_forget = params["residual"]["wide_residual"]["retention"]["max_forget"]

    # -- weights ---------------------------------------------------------------------------------

    def _w(self, name: str) -> torch.Tensor:
        return self.ckpt.float32(name, self.device)

    def _linear(self, x: torch.Tensor, name: str, extra: Mxfp8Class | None = None) -> torch.Tensor:
        """y = W x, with W MXFP8 when the profile stores this linear so: a linear with a stored
        qscale_weight under `mxfp8_linears`, or one of class `extra` in `mxfp8_extra`, whose
        scales follow the same ceil-power-of-two rule from the BF16 weight. An MXFP8 linear's
        input is the dynamically quantized BF16 activation unless `mxfp8_activations` is off
        (spec Section 5.2)."""
        weight = self._w(name + ".weight")
        scale_name = name + ".qscale_weight"
        if self.profile.mxfp8_linears and self.ckpt.has(scale_name):
            weight = mxfp8_weight(weight, self._w(scale_name))
        elif extra is not None and extra in self.profile.mxfp8_extra:
            amax = weight.reshape(weight.shape[0], -1, 32).abs().amax(dim=-1)
            weight = mxfp8_weight(weight, ceil_pow2_scale(amax))
        else:
            return x @ weight.T
        if self.profile.mxfp8_activations:
            x = mx_group_quantize(x.to(torch.bfloat16), 32)
        return x @ weight.T

    # -- wide residual (spec Sections 1.2, 1.3) --------------------------------------------------

    def _read(self, streams: torch.Tensor, logit_name: str, norm_name: str) -> torch.Tensor:
        gates = torch.sigmoid(self._w(logit_name))
        mix = torch.einsum("s,s...->...", gates, streams)
        return rms_norm(mix, self._w(norm_name))

    def _write(self, streams: torch.Tensor, update: torch.Tensor, prefix: str) -> torch.Tensor:
        write = 2.0 * torch.sigmoid(self._w(prefix + "write_logit"))
        retain = 1.0 - self.max_forget * torch.sigmoid(
            -self._w(prefix + "discount.retention_logit")
        )
        shape = (self.streams,) + (1,) * update.dim()
        return retain.view(shape) * streams + write.view(shape) * update.unsqueeze(0)

    # -- GDP mixer (spec Section 2) --------------------------------------------------------------

    def _gdp(self, x: torch.Tensor, p: str) -> torch.Tensor:
        n, t, _ = x.shape
        h, dk, dv = self.gdp_heads, self.gdp_dk, self.gdp_dv
        u = _GDP_UPDATES
        q_raw = self._linear(x, p + "attention.wq", Mxfp8Class.GDP)
        k_raw = self._linear(x, p + "attention.wk", Mxfp8Class.GDP)
        v_raw = self._linear(x, p + "attention.wv", Mxfp8Class.GDP)
        z = self._linear(x, p + "attention.wo_gate", Mxfp8Class.GDP)
        a = self._linear(x, p + "attention.w_decay", Mxfp8Class.GDP)
        b = self._linear(x, p + "attention.w_beta", Mxfp8Class.GDP)

        qkv = torch.cat((q_raw, k_raw, v_raw), dim=-1)  # [n, t, 16896]
        conv_w = torch.cat(
            [self._w(p + f"attention.{s}_conv1d.weight") for s in ("q", "k", "v")], dim=0
        )  # [16896, 4]
        width = conv_w.shape[1]
        padded = F.pad(qkv.transpose(1, 2), (width - 1, 0))
        conv = F.silu(F.conv1d(padded, conv_w.unsqueeze(1), groups=conv_w.shape[0])).transpose(1, 2)
        qd, kd = h * dk, h * u * dk
        q = conv[..., :qd].reshape(n, t, h, dk)
        k = conv[..., qd : qd + kd].reshape(n, t, h, u, dk)
        v = conv[..., qd + kd :].reshape(n, t, h, u, dv)
        beta = torch.sigmoid(b).reshape(n, t, h, u)
        a_log = self._w(p + "attention.decay.A_log")
        dt_bias = self._w(p + "attention.decay.dt_bias")
        decay = torch.exp(-torch.exp(a_log) * F.softplus(a + dt_bias))  # exp(g), [n, t, h]

        k = l2_normalize(k)
        q = l2_normalize(q) * dk**-0.5
        state = torch.zeros(n, h, dv, dk, device=self.device)  # S, value x key
        out = torch.empty(n, t, h, dv, device=self.device)
        for step in range(t):
            state = state * decay[:, step, :, None, None]
            for j in range(u):
                kj = k[:, step, :, j]  # [n, h, dk]
                residual = v[:, step, :, j] - torch.einsum("nhvk,nhk->nhv", state, kj)
                state = (
                    state
                    + beta[:, step, :, j, None, None] * residual[..., None] * kj[:, :, None, :]
                )
            out[:, step] = torch.einsum("nhvk,nhk->nhv", state, q[:, step])

        y = out.reshape(n, t, h * dv) * F.silu(z)  # gate, then norm (spec Section 2.6)
        y = y.reshape(n, t, h, dv)
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + _RMS_EPS)
        y = y.reshape(n, t, h * dv) * self._w(p + "attention.o_norm.weight")
        return self._linear(y, p + "attention.wo", Mxfp8Class.GDP)

    # -- sparse MQA (spec Section 3) -------------------------------------------------------------

    def _selection(self, x: torch.Tensor, p: str) -> torch.Tensor | None:
        """Boolean [n, t, t] mask of the indexer's top-k keys per query, or None when every query
        sees at most top-k tokens and selection is the whole causal prefix (spec Section 3.4)."""
        n, t, _ = x.shape
        if t <= self.index_topk:
            return None
        ip = p + "attention.indexer."
        normed = layer_norm(
            x, self._w(ip + "q_input_norm.weight"), self._w(ip + "q_input_norm.bias")
        )
        qi = self._linear(normed, ip + "wq_b").reshape(n, t, self.index_heads, self.index_dim)
        ki = layer_norm(
            x @ self._w(ip + "wk.weight").T,
            self._w(ip + "k_norm.weight"),
            self._w(ip + "k_norm.bias"),
        )
        weights = x @ self._w(ip + "weights_proj.weight").T  # [n, t, heads]
        if self.profile.fp8_indexer:
            qi = mx_group_quantize(qi, _INDEXER_GROUP)
            ki = mx_group_quantize(ki, _INDEXER_GROUP)
        scale = 1.0 / (math.sqrt(self.index_dim) * math.sqrt(self.index_heads))
        dots = torch.relu(torch.einsum("nqhd,nkd->nhqk", qi, ki))
        scores = torch.einsum("nqh,nhqk->nqk", weights * scale, dots)
        causal = torch.ones(t, t, dtype=torch.bool, device=self.device).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
        top = scores.topk(self.index_topk, dim=-1).indices
        selected = torch.zeros(n, t, t, dtype=torch.bool, device=self.device)
        selected.scatter_(-1, top, True)
        return selected & causal

    def _attention(self, x: torch.Tensor, p: str) -> torch.Tensor:
        n, t, _ = x.shape
        q = self._linear(x, p + "attention.wq").reshape(n, t, self.heads, self.head_dim)
        k = self._linear(x, p + "attention.wk")  # [n, t, 256], one KV head
        v = self._linear(x, p + "attention.wv")
        if self.profile.kv is KvFormat.FP8_G128:
            k, v = mx_group_quantize(k, _KV_GROUP), mx_group_quantize(v, _KV_GROUP)
        elif self.profile.kv is KvFormat.NVFP4_G16:
            k, v = nvfp4_g16_quantize(k), nvfp4_g16_quantize(v)
        mask = self._selection(x, p)
        if mask is None:
            mask = torch.ones(t, t, dtype=torch.bool, device=self.device).tril().expand(n, t, t)
        logits = torch.einsum("nqhd,nkd->nhqk", q, k) * self.head_dim**-0.5
        logits = logits.masked_fill(~mask[:, None], float("-inf"))
        out = torch.einsum("nhqk,nkd->nqhd", torch.softmax(logits, dim=-1), v)
        return self._linear(out.reshape(n, t, self.heads * self.head_dim), p + "attention.wo")

    # -- FFNs (spec Section 4) -------------------------------------------------------------------

    def _dense(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        return self._linear(clamped_relu2(self._linear(x, prefix + "w1")), prefix + "w2")

    def _routed(self, x_sc: torch.Tensor, p: str, counts: torch.Tensor) -> torch.Tensor:
        shape = x_sc.shape
        flat = x_sc.reshape(-1, shape[-1])
        logits = flat @ self._w(p + "gate.weight").T
        scores = torch.sigmoid(logits)
        keys = scores + self._w(p + "router_biases")  # bias selects only (spec Section 4.2)
        top = keys.topk(self.top_k, dim=-1).indices  # [tokens, k]
        chosen = scores.gather(-1, top)
        gates = chosen / chosen.sum(dim=-1, keepdim=True) * self.routed_scale
        counts += torch.bincount(top.reshape(-1), minlength=self.experts).to(counts.dtype)

        latent = self._linear(
            flat, p + "routed_expert_down_proj", Mxfp8Class.LATENT
        )  # [tokens, 768]
        mixed = torch.zeros_like(latent)
        for expert in torch.unique(top).tolist():
            rows, slot = (top == expert).nonzero(as_tuple=True)
            ep = f"{p}experts.{expert}."
            w1 = decode_mxfp4(self.ckpt.get(ep + "w1.weight", self.device),
                              self.ckpt.get(ep + "w1.weight_scale", self.device))  # fmt: skip
            w2 = decode_mxfp4(self.ckpt.get(ep + "w2.weight", self.device),
                              self.ckpt.get(ep + "w2.weight_scale", self.device))  # fmt: skip
            y = clamped_relu2(latent[rows] @ w1.T) @ w2.T
            mixed.index_add_(0, rows, gates[rows, slot, None] * y)
        normed = rms_norm(mixed, self._w(p + "routed_expert_norm.weight"))
        routed = self._linear(normed, p + "routed_expert_up_proj", Mxfp8Class.LATENT)
        return routed.reshape(shape)

    # -- forward ---------------------------------------------------------------------------------

    def forward(self, tokens: torch.Tensor) -> Outputs:
        """Runs the trunk over tokens I64 [n, t]; returns the final normed hidden [n, t, 3072]."""
        result = Outputs(route_counts=torch.zeros(
            sum(b.ffn == "moe" for b in self.ckpt.blocks), self.experts, dtype=torch.int64,
            device=self.device))  # fmt: skip
        embedding = self.ckpt.get("tok_embeddings.weight")  # BF16, host
        x0 = embedding[tokens.cpu()].float().to(self.device)
        streams = x0.unsqueeze(0).expand(self.streams, *x0.shape).contiguous()
        moe_index = 0
        for block in self.ckpt.blocks:
            streams, moe_index = self._block(block, streams, result, moe_index)
            result.block_streams_rms.append(float(streams.pow(2).mean().sqrt()))
        readout = torch.einsum(
            "s,s...->...", torch.sigmoid(self._w("wide_residual_readout.read_logit")), streams
        )
        result.hidden = rms_norm(readout, self._w("norm.weight"))
        return result

    def _block(self, block: Block, streams: torch.Tensor, result: Outputs, moe_index: int):
        p = block.mixer_prefix
        x_mix = self._read(
            streams, p + "attention_connection.reader.read_logit", p + "attention_norm.weight"
        )
        x_sc = None
        if block.ffn == "moe":
            x_sc = self._read(
                streams, p + "shortcut_moe_reader.read_logit", p + "shortcut_moe_pre_norm.weight"
            )
        u_mix = self._gdp(x_mix, p) if block.mixer == "gdp" else self._attention(x_mix, p)
        streams = self._write(streams, u_mix, p + "attention_connection.writer.")
        if block.ffn is None:
            return streams, moe_index
        f = block.ffn_prefix
        x_ffn = self._read(streams, f + "ffn_connection.reader.read_logit", f + "ffn_norm.weight")
        if block.ffn == "dense":
            u_ffn = self._dense(x_ffn, f + "ffn.ffn.")
        else:
            routed = self._routed(x_sc, f, result.route_counts[moe_index])
            u_ffn = routed + self._dense(x_ffn, f + "shared_experts.")
            moe_index += 1
        return self._write(streams, u_ffn, f + "ffn_connection.writer."), moe_index

    def head(self) -> torch.Tensor:
        """The output head widened exactly to FP32 [262144, 3072] on the device (3 GiB)."""
        return self._w("output.weight")


class MtpDrafter:
    """The MTP head of spec Section 6 and the sequential drafting of Section 6.1, evaluated
    teacher-forced for every base position of one sequence at once.

    Row s of the drafter's KV is the history row M(h_target[s], embed(token[s+1])). A round whose
    last committed position is P drafts d1 from row P, then d2 at P+1 and d3 at P+2 from the fed-
    back normed output and the previous draft; the depth-2 and depth-3 queries see the history rows
    0..P and the round's own earlier draft rows. Every query must see at most top-k rows, so the
    indexer selects every causal row and is not evaluated (spec Section 3.4).

    The MTP KV cache is BF16 in the served function (spec Section 6), so no profile quantizes it;
    `kv_fp8` stores its rows with the trunk's FP8 G128 rule instead, the NInfer drafter's format.
    Its linears follow the trunk's profile, and `shortcut` selects the routed-expert input: "x0"
    (the spec) or "r1" (the fork's possible in-place aliasing, spec Section 6).
    """

    _P = "mtp_layers.0."

    def __init__(self, trunk: Trunk, shortcut: str = "x0", kv_fp8: bool = False):
        if shortcut not in ("x0", "r1"):
            raise ValueError(f"unknown shortcut input {shortcut}")
        self.trunk = trunk
        self.shortcut = shortcut
        self.kv_fp8 = kv_fp8
        self.counts = torch.zeros(1, trunk.experts, dtype=torch.int64, device=trunk.device)

    def _stem(self, hidden: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """x0 = mtp_linear [norm_e(embed(token)); norm_h(hidden)] for rows [..., 3072]."""
        t = self.trunk
        embedded = t.ckpt.get("tok_embeddings.weight")[tokens.cpu()].float().to(t.device)
        joined = torch.cat((rms_norm(embedded, t._w("mtp_norm_e.weight")),
                            rms_norm(hidden, t._w("mtp_norm_h.weight"))), dim=-1)  # fmt: skip
        return t._linear(joined, "mtp_linear")

    def _qkv(self, x0: torch.Tensor):
        t, p = self.trunk, self._P
        a = rms_norm(x0, t._w(p + "attention_norm.weight"))
        q = t._linear(a, p + "attention.wq").reshape(*x0.shape[:-1], t.heads, t.head_dim)
        k, v = t._linear(a, p + "attention.wk"), t._linear(a, p + "attention.wv")
        if self.kv_fp8:
            k, v = mx_group_quantize(k, _KV_GROUP), mx_group_quantize(v, _KV_GROUP)
        return q, k, v

    def _finish(self, x0: torch.Tensor, attended: torch.Tensor) -> torch.Tensor:
        """The normed output `out` from x0 and the per-head attention output [rows, 16, 256]."""
        t, p = self.trunk, self._P
        r1 = x0 + t._linear(
            attended.reshape(*x0.shape[:-1], t.heads * t.head_dim), p + "attention.wo"
        )
        f = rms_norm(r1, t._w(p + "ffn_norm.weight"))
        source = x0 if self.shortcut == "x0" else r1
        routed = t._routed(
            rms_norm(source, t._w(p + "shortcut_moe_pre_norm.weight")), p, self.counts[0]
        )
        return rms_norm(r1 + routed + t._dense(f, p + "shared_experts."), t._w("mtp_norm.weight"))

    def drafts(
        self, hidden: torch.Tensor, tokens: torch.Tensor, head: torch.Tensor, depth: int = 3
    ):
        """Greedy drafts D [depth, t-1] for one sequence: D[i, P] is draft i+1 of the round whose
        last committed position is P, predicting token P+2+i.

        hidden is the target's final normed hidden [t, 3072]; tokens is I64 [t]; head is the FP32
        output head on the device.
        """
        t = self.trunk
        rows = tokens.shape[0] - 1
        if rows + depth > t.index_topk:
            raise ValueError("teacher-forced drafting is evaluated only within the dense regime")
        scale = t.head_dim**-0.5
        x0 = self._stem(hidden[:rows], tokens[1:])
        q, k_hist, v_hist = self._qkv(x0)
        history = torch.ones(
            rows, rows, dtype=torch.bool, device=t.device
        ).tril()  # base P sees rows 0..P
        own_k, own_v = [], []
        drafts = []
        out = hidden[:rows]  # replaced by each depth's normed output before the next depth reads it
        for step in range(depth):
            if step:
                x0 = self._stem(out, drafts[-1])
                q, k_new, v_new = self._qkv(x0)
                own_k.append(k_new)
                own_v.append(v_new)
            # history logits [rows, heads, rows]; a depth-1 query is the history row itself
            logits = torch.einsum("qhd,kd->qhk", q, k_hist) * scale
            logits = logits.masked_fill(~history[:, None], float("-inf"))
            extra = [torch.einsum("qhd,qd->qh", q, k)[..., None] * scale for k in own_k]
            weights = torch.softmax(torch.cat([logits, *extra], dim=-1), dim=-1)
            attended = torch.einsum("qhk,kd->qhd", weights[..., :rows], v_hist)
            for i, v in enumerate(own_v):
                attended = attended + weights[..., rows + i, None] * v[:, None]
            out = self._finish(x0, attended)
            drafts.append(
                torch.cat([(out[i : i + 256] @ head.T).argmax(-1) for i in range(0, rows, 256)])
            )
        return torch.stack(drafts)
