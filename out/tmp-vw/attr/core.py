"""Differentiable layer math for DeepSeek-V4.1-Flash 1214 attribution patching.

The forward mirrors `measure_forward.Block.window/attention/compressed/index/route` and
`moe_tile` (sealed measurement worktree) operation for operation, with three differences that do
not change forward values:

- every rounding step (FP8 activation quant-dequant, the SWA/main/index state codecs, the BF16
  operand and residual casts) is a straight-through estimator: forward value of the reference,
  identity gradient;
- discrete decisions (routed top-6 IDs, index top-512 rows, the layer-20 candidate pool) can be
  replayed from a recording, so the recomputed layer is a smooth function of its inputs;
- large intermediates are recomputed in backward (`Recompute`) instead of being saved, so one
  layer of an 8k-token context fits on the 5090 under autograd.

`CFG.quant = False` turns every rounding step into the identity and computes in `CFG.dtype`
(float64 for the finite-difference check). Weights are never differentiated.
"""

from dataclasses import dataclass, field

import torch
from tools.reference.deepseek_v4_1_flash.measure_math import rank_keys, ranked_rows, rope

from tools.reference.deepseek_v4_1_flash import forward as ref
from tools.reference.deepseek_v4_1_flash import measure_math as mmath


class Cfg:
    quant = True
    dtype = torch.float32


CFG = Cfg()


class _Ste(torch.autograd.Function):
    """Forward value q exactly; identity gradient to x."""

    @staticmethod
    def forward(_ctx, _x, q):
        return q.clone()

    @staticmethod
    def backward(_ctx, g):
        return g, None


def fl(x):
    """Working float type: FP32, or CFG.dtype in smooth mode."""
    return x.float() if CFG.quant else x.to(CFG.dtype)


def ste(x, q):
    if torch.is_grad_enabled() and x.requires_grad:
        return _Ste.apply(x, q)
    return q


def lp(x):
    """BF16 rounding of the reference, kept in an FP32 tensor (every consumer is an mm that casts
    to BF16, or a .float()), so gradients stay FP32. Identity in smooth mode."""
    if not CFG.quant:
        return x.to(CFG.dtype)
    return ste(x.float(), x.detach().to(torch.bfloat16).float())


def squant(x, mode):
    """Reference state_quant value, straight-through gradient."""
    if not CFG.quant:
        return x.to(CFG.dtype)
    return ste(x.float(), mmath.state_quant(x.detach(), mode))


def act(x):
    return lp(squant(x, "fp8"))


class _MM(torch.autograd.Function):
    """Reference mm (BF16 operands, FP32 accumulate) with FP32 operand gradients."""

    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return mmath.mm(a, b)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        ga = gb = None
        if ctx.needs_input_grad[0]:
            ga = (g @ b.float().transpose(-1, -2)).to(a.dtype)
        if ctx.needs_input_grad[1]:
            gb = (a.float().transpose(-1, -2) @ g).to(b.dtype)
        return ga, gb


def mm(a, b):
    if not CFG.quant:
        return a.to(CFG.dtype) @ b.to(CFG.dtype)
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        return _MM.apply(a, b)
    return mmath.mm(a, b)


class Recompute(torch.autograd.Function):
    """Run fn without saving its intermediates; rerun it under autograd in backward.

    Inputs are saved (they are small relative to fn's intermediates). Works with repeated
    backward calls (retain_graph) because the inputs, not the recomputed graph, are retained.
    """

    @staticmethod
    def forward(ctx, fn, *args):
        ctx.fn = fn
        ctx.save_for_backward(*args)
        with torch.no_grad():
            return fn(*args)

    @staticmethod
    def backward(ctx, g):
        args = ctx.saved_tensors
        need = ctx.needs_input_grad[1:]
        inputs = [a.detach().requires_grad_(n) for a, n in zip(args, need, strict=True)]
        with torch.enable_grad():
            out = ctx.fn(*inputs)
        wrt = [x for x, n in zip(inputs, need, strict=True) if n]
        grads = iter(torch.autograd.grad(out, wrt, g, allow_unused=True)) if wrt else iter(())
        return (None, *[next(grads) if n else None for n in need])


def recompute(fn, *args):
    if torch.is_grad_enabled() and any(
        isinstance(a, torch.Tensor) and a.requires_grad for a in args
    ):
        return Recompute.apply(fn, *args)
    return fn(*args)


def norm(x, w):
    return ref.rmsnorm(x, w, torch.sqrt)


def hc_mixes(X, fn, scale, base):
    return ref.hc_mixes(
        X, fn, scale, base, exp=torch.exp, tanh=torch.tanh, amax=torch.amax, sqrt=torch.sqrt
    )


# ---------------------------------------------------------------- weight classes

DENSE_CLASSES = ("engram", "hc", "attn", "compressor", "indexer", "shexp", "router")


def dense_class(suffix):
    if "engram" in suffix:
        return "engram"
    if suffix.startswith("hc_") or suffix in ("attn_norm.weight", "ffn_norm.weight"):
        return "hc"
    if "shexp" in suffix:
        return "shexp"
    if suffix.startswith(("ffn_gate_inp", "exp_probs")):
        return "router"
    if suffix.startswith("indexer."):
        return "indexer"
    if suffix.startswith("attn_compressor"):
        return "compressor"
    return "attn"


@dataclass
class Policy:
    """Which weights one arm uses at one layer.

    dense_src: dense classes taken at source precision (all others from the packed artifact).
    allowed: routable source expert IDs (None = all 384).
    src_experts: expert IDs evaluated at source MXFP4 (others: native record or IQ record).
    """

    dense_src: frozenset = frozenset()
    allowed: frozenset | None = None
    src_experts: frozenset = frozenset()
    natives: frozenset = frozenset()

    def kind(self, e):
        if e in self.src_experts:
            return "src"
        if e in self.natives:
            return "native"
        return "iq"


@dataclass
class State:
    """What a layer reads besides X/pre: compressed rows, index keys, selections, pool."""

    main: torch.Tensor | None = None
    keys: torch.Tensor | None = None
    selected: torch.Tensor | None = None
    pool: torch.Tensor | None = None
    extra: dict = field(default_factory=dict)

    def copy(self):
        return State(self.main, self.keys, self.selected, self.pool, dict(self.extra))


class Weights:
    """Dense weights of one layer under one policy, cast for the active numerics."""

    def __init__(self, bank, policy):
        self.bank, self.policy = bank, policy

    def __call__(self, suffix):
        packed = dense_class(suffix) not in self.policy.dense_src
        w = self.bank.dense(suffix, packed)
        return w if CFG.quant else w.to(CFG.dtype)


def project(W, name, x, quant_act):
    w = W(name)
    x = act(x) if quant_act else lp(x)
    return mm(x, w.T)


# ---------------------------------------------------------------- attention pieces


def compressed(W, L, x, pos, freqs):
    ratio = ref.COMPRESS_RATIOS[L]
    if len(x) < ratio:
        return x.new_empty((0, ref.HEAD_DIM)), x.new_empty((0, ref.INDEX_DIM))
    kv = project(W, "attn_compressor_kv.weight", x, False)
    if ratio == 2:
        groups = len(kv) // 2
        gate = project(W, "attn_compressor_gate.weight", x, False)[: 2 * groups]
        gates = gate.reshape(groups, 2, ref.HEAD_DIM).softmax(dim=1)
        kv = (gates * kv[: 2 * groups].reshape_as(gates)).sum(dim=1)
        pos = pos[: 2 * groups : 2]
    kv = norm(kv, W("attn_compressor_norm.weight"))
    with torch.no_grad():
        ik = norm(project(W, "indexer.attn_k.weight", kv, False), W("indexer.k_norm.weight"))
        keys = lp(squant(rope(ik, pos, freqs), "index"))
    main = lp(squant(rope(kv, pos, freqs), "main"))
    return main, keys


@torch.no_grad()
def index(W, L, x, qr, pos, keys, candidates, freqs, first_position):
    """Block.index: top-512 compressed rows per query (sorted, -1 padded) and, at layer 20,
    the candidate pool. Discrete; never differentiated."""
    n = len(keys)
    device = x.device
    selected = torch.full((len(x), ref.INDEX_TOPK), -1, device=device, dtype=torch.int32)
    save_pool = L == ref.CANDIDATE_SOURCE
    pool = (
        torch.full((len(x), ref.CANDIDATE_BLOCKS), -1, device=device, dtype=torch.int32)
        if save_pool
        else None
    )
    if not n:
        return selected, pool
    iq = project(W, "indexer.attn_q_b.weight", qr, True).reshape(-1, ref.INDEX_HEADS, ref.INDEX_DIM)
    iq = lp(squant(rope(iq, pos, freqs), "index"))
    weights = (
        project(W, "indexer.proj.weight", x, False) * (ref.INDEX_DIM * ref.INDEX_HEADS) ** -0.5
    )
    block = ref.CANDIDATE_BLOCK_SIZE
    lane = torch.arange(block, device=device)
    for lo in range(0, len(x), 32):
        hi = min(lo + 32, len(x))
        visible = (pos[lo:hi, None] + 1) // ref.COMPRESS_RATIOS[L]
        upper = min(n, (first_position + hi) // ref.COMPRESS_RATIOS[L])
        q = iq[lo:hi]
        best, best_blocks = None, None
        columns = (upper + block - 1) // block
        if candidates is not None:
            columns = min(columns, candidates.shape[1])
        step = 128 if candidates is not None else 512
        for start in range(0, columns, step):
            end = min(start + step, columns)
            if candidates is None:
                rows = torch.arange(start * block, end * block, device=device)[None]
                dots = mm(q.flatten(0, 1), keys[rows[0].clamp_max(upper - 1)].T)
                dots = dots.reshape(hi - lo, ref.INDEX_HEADS, -1)
            else:
                allowed = candidates[lo:hi, start:end].long()
                rows = (allowed[..., None] * block + lane).flatten(1)
                dots = mm(q, keys[rows.clamp(0, upper - 1)].transpose(1, 2))
            reduce = W.bank.decode.index_scores if x.is_cuda else mmath.index_scores
            scores = reduce(dots.float(), weights[lo:hi].float(), rows, visible)
            best = mmath_merge(best, rank_keys(scores, rows), ref.INDEX_TOPK)
            if save_pool:
                ids = rows[:, ::block] // block
                maxima = scores.reshape(hi - lo, -1, block).amax(dim=-1)
                maxima.masked_fill_((visible > 0) & (ids == (visible - 1) // block), torch.inf)
                best_blocks = mmath_merge(best_blocks, rank_keys(maxima, ids), ref.CANDIDATE_BLOCKS)
        if best is not None:
            selected[lo:hi, : best.shape[1]] = ranked_rows(best).sort(dim=1).values.int()
        if best_blocks is not None:
            pool[lo:hi, : best_blocks.shape[1]] = ranked_rows(best_blocks).int()
    return selected, pool


def mmath_merge(previous, current, k):
    if previous is not None:
        current = torch.cat((previous, current), dim=1)
    return current.topk(min(k, current.shape[1]), dim=1).values


def attention_block(W, _L, freqs, pos, start, sel_block):
    """Return fn(qr_block, kv, main) -> attention output rows [rows, DIM] for one 256-row
    block; pos are the block's absolute positions, start the absolute position of kv row 0."""
    win_columns = torch.arange(ref.WINDOW, device=pos.device) - (ref.WINDOW - 1)

    def fn(qr, kv, main):
        sink = W("attn_sinks.weight")
        sink = sink.float() if CFG.quant else sink
        q = project(W, "attn_q_b.weight", qr, True).reshape(-1, ref.N_HEADS, ref.HEAD_DIM)
        q = lp(rope(q, pos[:, None], freqs))
        outs = []
        for first in range(0, len(qr), 32):
            end = min(len(qr), first + 32)
            win = pos[first:end, None] + win_columns - start
            gathered = kv[win.clamp_min(0)]
            valid = win >= 0
            if sel_block is not None and main is not None and len(main):
                indices = sel_block[first:end].long()
                gathered = torch.cat((gathered, main[indices.clamp_min(0)]), dim=1)
                valid = torch.cat((valid, indices >= 0), dim=1)
            score = mm(q[first:end], gathered.transpose(1, 2)) * ref.HEAD_DIM**-0.5
            score = score.masked_fill(~valid[:, None], -torch.inf)
            prob = torch.cat((score, sink[None, :, None].expand(end - first, -1, -1)), dim=-1)
            outs.append(mm(prob.softmax(dim=-1)[..., :-1], gathered))
        o = torch.cat(outs)
        o = rope(o, pos[:, None], freqs, inverse=True)
        grouped = act(o.reshape(len(qr), ref.O_GROUPS, -1)).transpose(0, 1)
        wa = W("attn_output_a.weight").reshape(ref.O_GROUPS, ref.O_LORA, -1)
        y = mm(grouped, wa.transpose(1, 2)).transpose(0, 1).flatten(1)
        return project(W, "attn_output_b.weight", y, True)

    return fn


# ---------------------------------------------------------------- MoE


def routing_scores(y, gate_w, bias):
    """sqrt-softplus scores over all 384 source experts (unbiased) and the biased keys."""
    score = torch.logaddexp(y @ gate_w.T.to(y.dtype), y.new_zeros(())).sqrt()
    return score, score + bias.to(score.dtype)


def select(biased, allowed_mask):
    """Top-6 by biased score among allowed experts, sorted by biased score. Equals the
    reference's restricted router (rows in ascending source order, stable sort) including ties."""
    keyed = biased.masked_fill(~allowed_mask, -torch.inf)
    return torch.argsort(keyed, dim=1, descending=True, stable=True)[:, : ref.TOP_K]


def expert_fn(bank, kind, e):
    def fn(z, w):
        W1, W3, W2 = bank.expert(e, kind)
        g, u = mm(z, W1), mm(z, W3)
        h = ref.swiglu(g, u, torch.tanh) * w[:, None]
        return mm(act(h), W2)

    return fn


def moe(bank, policy, y, ids, weights, *, keep_rows=False):
    """Routed sum over the selected (token, slot) pairs. Returns out [T, DIM] and, with
    keep_rows, the per-slot weighted contributions r [T, 6, DIM] (detached, FP32)."""
    z = act(y)
    flat = ids.flatten()
    order = torch.argsort(flat, stable=True)
    experts, counts = torch.unique_consecutive(flat[order], return_counts=True)
    offsets = torch.cumsum(counts, 0) - counts
    wflat = weights.flatten()
    results, takes = [], []
    for e, off, cnt in zip(experts.tolist(), offsets.tolist(), counts.tolist(), strict=True):
        take = order[off : off + cnt]
        results.append(
            recompute(expert_fn(bank, policy.kind(e), e), z[take // ref.TOP_K], wflat[take])
        )
        takes.append(take)
    take = torch.cat(takes)
    r = torch.cat(results)
    out = r.new_zeros((len(y), ref.DIM)).index_add(0, take // ref.TOP_K, r)
    rows = None
    if keep_rows:
        rows = torch.zeros((len(y) * ref.TOP_K, ref.DIM), device=y.device, dtype=r.dtype)
        rows[take] = r.detach()
        rows = rows.view(len(y), ref.TOP_K, ref.DIM)
    return out, rows


# ---------------------------------------------------------------- one layer


@dataclass
class Frozen:
    ids: torch.Tensor | None = None
    selected: torch.Tensor | None = None
    pool: torch.Tensor | None = None


@dataclass
class LayerOut:
    X: torch.Tensor
    pre: torch.Tensor
    state: State
    out: torch.Tensor  # MoE output (shared + routed) before hc_post
    y: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor
    rows: torch.Tensor | None
    main_out: torch.Tensor | None  # compressed rows this layer produced (KV sources)
    X_unrounded: torch.Tensor  # X before the BF16 residual cast (for weight-swap deltas)


def _rows_in(W, _L, X, pre, engram):
    """Row-local part before attention: Engram injection, attention mixes, attention input."""
    Xf, pre = fl(X), fl(pre)
    if engram is not None:
        kv = project(W, "engram_kv.weight", engram, True)
        Xf = ref.engram_inject(
            Xf,
            kv,
            W("engram_gate.weight"),
            copysign=torch.copysign,
            sqrt=torch.sqrt,
            tanh=torch.tanh,
        )
    ap, ao, ac = hc_mixes(
        Xf, W("hc_attn_fn.weight"), W("hc_attn_scale.weight"), W("hc_attn_base.weight")
    )
    x = norm(ref.hc_pre(Xf, pre), W("attn_norm.weight"))
    return Xf, ap, ao, ac, x


def _kv(W, x, pos, freqs):
    kv = norm(project(W, "attn_kv.weight", x, True), W("attn_kv_a_norm.weight"))
    return lp(squant(rope(kv, pos, freqs), "fp8"))


@dataclass
class Geometry:
    """Row layout of one layer call. X covers absolute positions [x0, x0 + len(X)); the
    attention rows (queries, SWA keys) are X[dec:], starting at absolute position start."""

    x0: int
    dec: int
    start: int
    n: int

    @staticmethod
    def of(L, n, first_position, replay_start):
        if replay_start and L == ref.DECODER_FIRST_LAYER:
            return Geometry(0, replay_start, replay_start, n)
        return Geometry(first_position, 0, first_position, n)


def chunks(lo, hi, size):
    return [(a, min(hi, a + size)) for a in range(lo, hi, size)]


def phase1(W, L, freqs, X, pre, engram, geo, chunk, *, want_main):
    """Row-local producers of shared attention state: SWA kv rows for X[dec:], and (KV sources)
    the compressed rows and index keys over every row of X. X, pre and engram may live on the
    host; each chunk's rows are moved to the layer's device (freqs.device) as it is consumed."""
    dev = freqs.device
    kvs, mains, keys = [], [], []
    for a, b in chunks(0, geo.n, chunk):
        need_kv = b > geo.dec
        if not need_kv and not want_main:
            continue
        _, _, _, _, x = _rows_in(
            W,
            L,
            X[a:b].to(dev),
            pre[a:b].to(dev),
            engram[a:b].to(dev) if engram is not None else None,
        )
        pos = torch.arange(geo.x0 + a, geo.x0 + b, device=x.device)
        if need_kv:
            lo = max(a, geo.dec) - a
            kvs.append(_kv(W, x[lo:], pos[lo:], freqs))
        if want_main:
            m, k = compressed(W, L, x, pos, freqs)
            mains.append(m)
            keys.append(k)
    kv = torch.cat(kvs)
    if want_main:
        return kv, torch.cat(mains), torch.cat(keys)
    return kv, None, None


def phase2(
    bank,
    W,
    policy,
    L,
    X,
    pre,
    engram,
    kv,
    main,
    keys,
    pos,
    start,
    sel,
    pool_in,
    ids,
    *,
    keep_rows=False,
    inject_out=None,
):
    """Attention (queries at absolute positions pos) and FFN for one chunk of rows."""
    ratio = ref.COMPRESS_RATIOS[L]
    freqs = bank.freqs
    Xf, ap, ao, ac, x = _rows_in(W, L, X, pre, engram)
    qr = norm(project(W, "attn_q_a.weight", x, True), W("attn_q_a_norm.weight"))
    pool = None
    if ratio and L in ref.INDEX_SOURCES and sel is None:
        visible = (int(pos[-1]) + 1) // ratio
        sel, pool = index(
            W,
            L,
            x.detach(),
            qr.detach(),
            pos,
            keys[:visible],
            pool_in if L > ref.CANDIDATE_SOURCE else None,
            freqs,
            int(pos[0]),
        )
    parts = []
    for lo in range(0, len(x), 256):
        hi = min(len(x), lo + 256)
        fn = attention_block(
            W, L, freqs, pos[lo:hi], start, sel[lo:hi] if (ratio and sel is not None) else None
        )
        if main is None or not ratio:
            parts.append(recompute(lambda a, b, f=fn: f(a, b, None), qr[lo:hi], kv))
        else:
            parts.append(recompute(fn, qr[lo:hi], kv, main))
    attention = torch.cat(parts)
    Xh = ref.hc_post(attention, Xf, ao, ac)
    fpre, fpost, fcomb = hc_mixes(
        Xh, W("hc_ffn_fn.weight"), W("hc_ffn_scale.weight"), W("hc_ffn_base.weight")
    )
    y = norm(ref.hc_pre(Xh, ap), W("ffn_norm.weight"))
    gate_w, bias = bank.router()
    score, biased = routing_scores(y, gate_w, bias)
    if ids is None:
        ids = select(biased.detach(), bank.allowed_mask(policy))
    weights = ref.routed_weights(score.gather(1, ids))
    g = project(W, "ffn_gate_shexp.weight", y, True)
    u = project(W, "ffn_up_shexp.weight", y, True)
    shared = project(W, "ffn_down_shexp.weight", ref.swiglu(g, u, torch.tanh), True)
    routed, rows = moe(bank, policy, y, ids, weights, keep_rows=keep_rows)
    out = shared + routed
    if inject_out is not None:
        out = out + inject_out
    Xu = ref.hc_post(out, Xh, fpost, fcomb)
    return dict(
        X=lp(Xu),
        Xu=Xu,
        pre=fpre,
        out=out,
        y=y,
        ids=ids,
        weights=weights,
        rows=rows,
        sel=sel,
        pool=pool,
    )


def _prepare(bank, policy, X, pre, state, first_position, replay_start, engram, chunk):
    L = bank.layer
    W = Weights(bank, policy)
    ratio = ref.COMPRESS_RATIOS[L]
    geo = Geometry.of(L, len(X), first_position, replay_start)
    chunk = chunk or geo.n
    if chunk < geo.n and chunk % 2:
        raise ValueError("chunk must be even (ratio-2 compression pairs rows)")
    want_main = bool(ratio) and L in ref.KV_SOURCES
    kv, main_new, keys_new = phase1(
        W, L, bank.freqs, X, pre, engram, geo, chunk, want_main=want_main
    )
    st = state.copy()
    if want_main:
        st.main, st.keys = main_new, keys_new
    return L, W, ratio, geo, chunk, kv, main_new, st


def layer(
    bank,
    policy,
    X,
    pre,
    state,
    *,
    first_position=0,
    replay_start=0,
    engram=None,
    frozen=None,
    keep_rows=False,
    inject_out=None,
    chunk=None,
    fields=None,
    out_device=None,
    shared_prefix=None,
    residual_bf16=False,
):
    """One layer over rows X [n, HC, DIM] (BF16-valued), pre [n, HC]. Decoder layers under replay
    prefill get X from replay_start on (first_position = replay_start); the decoder's first
    layer gets every row and replay_start, and returns only the decoder rows. Rows are processed
    in chunks of `chunk` (two-phase: row-local SWA/compressed producers, then attention and FFN
    per chunk); results do not depend on the chunking. Differentiable when chunk is None.
    fields limits which per-row outputs are kept (memory at long contexts); others are None.
    X, pre and engram may live on the host: each chunk is moved to the bank's device as it is
    consumed. out_device (e.g. "cpu") collects every per-row output there, chunk by chunk, in its
    own dtype (default: the bank's device), so whole-sequence outputs never occupy the GPU;
    state (compressed rows, selections, pool) stays on the bank's device either way.
    `shared_prefix=(end, donor)` may reuse whole phase-2 chunks from a sequence with identical
    causal inputs and policy before absolute row `end`. The caller owns that invariant; donor
    fields must match this call. Phase 1 still produces this branch's attention inputs.
    In quantized inference, `residual_bf16` streams the already BF16-rounded X directly into
    one host allocation, including the donor rows. It does not change the represented values.
    """
    if residual_bf16 and (
        torch.is_grad_enabled()
        or not CFG.quant
        or out_device != "cpu"
        or (fields is not None and "X" not in fields)
    ):
        raise ValueError("BF16 residual storage requires quantized host-output inference")
    L, W, ratio, geo, chunk, kv, main_new, st = _prepare(
        bank, policy, X, pre, state, first_position, replay_start, engram, chunk
    )
    main = fl(st.main) if (ratio and st.main is not None) else None
    outs = []
    sels, pools = [], []
    begin = geo.dec
    residual = (
        torch.empty((geo.n - geo.dec, *X.shape[1:]), dtype=torch.bfloat16, device="cpu")
        if residual_bf16
        else None
    )
    if shared_prefix is not None:
        end, donor = shared_prefix
        begin = end - geo.x0
        rows = begin - geo.dec
        if not (rows > 0 and begin < geo.n and rows % chunk == 0):
            raise ValueError("shared prefix must end at a phase-2 chunk boundary before the tail")
        if residual is not None:
            residual[:rows].copy_(donor.X[:rows])
        outs.append(
            {
                k: v[:rows] if v is not None and (k != "X" or residual is None) else None
                for k, v in (
                    (k, getattr(donor, "X_unrounded" if k == "Xu" else k))
                    for k in ("X", "Xu", "pre", "out", "y", "ids", "weights", "rows")
                )
            }
        )
        if ratio and L in ref.INDEX_SOURCES:
            sels.append(donor.state.selected[:rows])
            pools.append(donor.state.pool[:rows] if donor.state.pool is not None else None)
    for a, b in chunks(begin, geo.n, chunk):
        r0, r1 = a - geo.dec, b - geo.dec
        pos = torch.arange(geo.x0 + a, geo.x0 + b, device=bank.device)
        sel = None
        if ratio:
            if L in ref.INDEX_SOURCES:
                sel = (
                    frozen.selected[r0:r1]
                    if (frozen is not None and frozen.selected is not None)
                    else None
                )
            else:
                sel = st.selected[r0:r1]
        pool_in = st.pool[r0:r1] if (st.pool is not None and L > ref.CANDIDATE_SOURCE) else None
        ids = frozen.ids[r0:r1] if (frozen is not None and frozen.ids is not None) else None
        o = phase2(
            bank,
            W,
            policy,
            L,
            X[a:b].to(bank.device),
            pre[a:b].to(bank.device),
            engram[a:b].to(bank.device) if engram is not None else None,
            kv,
            main,
            st.keys,
            pos,
            geo.start,
            sel,
            pool_in,
            ids,
            keep_rows=keep_rows,
            inject_out=inject_out[r0:r1] if inject_out is not None else None,
        )
        if residual is not None:
            residual[r0:r1].copy_(o.pop("X"))
        if fields is not None:
            o = {k: (v if k in fields or k in ("sel", "pool") else None) for k, v in o.items()}
        if out_device is not None:
            o = {
                k: (v.to(out_device) if (v is not None and k not in ("sel", "pool")) else v)
                for k, v in o.items()
            }
        outs.append(o)
        sels.append(o["sel"])
        pools.append(o["pool"])
    if ratio and L in ref.INDEX_SOURCES:
        st.selected = torch.cat(sels)
        if L == ref.CANDIDATE_SOURCE:
            st.pool = (
                torch.cat(pools) if pools[0] is not None else (frozen.pool if frozen else None)
            )

    def cat(k):
        if fields is not None and k not in fields:
            return None
        return torch.cat([o[k] for o in outs]) if outs[0][k] is not None else None

    return LayerOut(
        residual if residual is not None else cat("X"),
        cat("pre"),
        st,
        cat("out"),
        cat("y"),
        cat("ids"),
        cat("weights"),
        cat("rows"),
        main_new,
        cat("Xu"),
    )


def layer_bwd(
    bank,
    policy,
    X,
    pre,
    state,
    frozen,
    gX_out,
    gpre_out,
    gmain_ext,
    *,
    first_position=0,
    replay_start=0,
    engram=None,
    chunk=4096,
    on_chunk=None,
):
    """Vector-Jacobian products of one layer for K metrics, chunked.

    gX_out [K, rows, HC, DIM], gpre_out [K, rows, HC]: gradients at this layer's outputs (any
    device); gmain_ext [K, m, HEAD_DIM]: gradient at this layer's compressed rows from later
    layers (KV sources only). Discrete decisions come from `frozen` (index layers) and state.
    SWA kv rows and compressed rows are leaves of the per-chunk attention/FFN graphs; their
    accumulated gradients are pushed through the row-local producers afterwards.
    Calls on_chunk(o, G, r0, r1) with the chunk's forward values and G [K, rows, DIM] =
    d metric / d MoE output. Returns gX_in, gpre_in (CPU, all input rows), gmain_in (gradient at
    the compressed rows this layer read but did not produce, else None), and the layer's base
    outputs (X_unrounded, pre, main_out) for dense-class deltas.
    """
    dev = X.device
    K = gX_out.shape[0]
    with torch.no_grad():
        L, W, ratio, geo, chunk, kv, main_new, st = _prepare(
            bank, policy, X, pre, state, first_position, replay_start, engram, chunk
        )
    produced = main_new is not None
    kv_leaf = kv.detach().requires_grad_()
    main_val = main_new if produced else (st.main if ratio else None)
    main_leaf = fl(main_val).detach().requires_grad_() if main_val is not None else None
    gX = torch.zeros((K, *X.shape), dtype=gX_out.dtype)
    gpre = torch.zeros((K, *pre.shape), dtype=gX_out.dtype)
    gkv = torch.zeros((K, *kv.shape), device=dev, dtype=kv.dtype)
    gmain = (
        torch.zeros((K, *main_leaf.shape), device=dev, dtype=main_leaf.dtype)
        if main_leaf is not None
        else None
    )
    base_X, base_pre = [], []
    for a, b in chunks(geo.dec, geo.n, chunk):
        r0, r1 = a - geo.dec, b - geo.dec
        pos = torch.arange(geo.x0 + a, geo.x0 + b, device=dev)
        sel = (frozen.selected if L in ref.INDEX_SOURCES else st.selected)[r0:r1] if ratio else None
        Xc = fl(X[a:b]).detach().requires_grad_()
        pc = fl(pre[a:b]).detach().requires_grad_()
        with torch.enable_grad():
            o = phase2(
                bank,
                W,
                policy,
                L,
                Xc,
                pc,
                engram[a:b] if engram is not None else None,
                kv_leaf,
                main_leaf,
                None,
                pos,
                geo.start,
                sel,
                None,
                frozen.ids[r0:r1],
                keep_rows=True,
            )
            inputs = [Xc, pc, kv_leaf, o["out"]] + ([main_leaf] if main_leaf is not None else [])
            G = []
            for k in range(K):
                go = [gX_out[k, r0:r1].to(dev), gpre_out[k, r0:r1].to(dev)]
                gk = torch.autograd.grad(
                    [o["Xu"], o["pre"]], inputs, go, retain_graph=k < K - 1, allow_unused=True
                )
                gX[k, a:b] += gk[0].cpu()
                gpre[k, a:b] += gk[1].cpu()
                if gk[2] is not None:
                    gkv[k] += gk[2]
                G.append(gk[3])
                if main_leaf is not None and gk[4] is not None:
                    gmain[k] += gk[4]
        base_X.append(o["Xu"].detach().cpu())
        base_pre.append(o["pre"].detach().cpu())
        if on_chunk is not None:
            on_chunk(
                {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in o.items()},
                torch.stack(G).detach(),
                r0,
                r1,
            )
        del o
    # Row-local producers: SWA kv (X[dec:]) and, for KV sources, compressed rows (every row).
    gm_total = None
    if produced:
        gm_total = gmain if gmain_ext is None else gmain + gmain_ext.to(dev)
    for a, b in chunks(0, geo.n, chunk):
        need_kv = b > geo.dec
        if not need_kv and not produced:
            continue
        Xc = fl(X[a:b]).detach().requires_grad_()
        pc = fl(pre[a:b]).detach().requires_grad_()
        with torch.enable_grad():
            _, _, _, _, x = _rows_in(W, L, Xc, pc, engram[a:b] if engram is not None else None)
            pos = torch.arange(geo.x0 + a, geo.x0 + b, device=dev)
            outs, gos = [], []
            if need_kv:
                lo = max(a, geo.dec) - a
                outs.append(_kv(W, x[lo:], pos[lo:], bank.freqs))
                gos.append([gkv[k, a + lo - geo.dec : b - geo.dec] for k in range(K)])
            if produced:
                m, _ = compressed(W, L, x, pos, bank.freqs)
                m0 = a // ratio
                outs.append(m)
                gos.append([gm_total[k, m0 : m0 + len(m)] for k in range(K)])
            for k in range(K):
                gk = torch.autograd.grad(
                    outs, [Xc, pc], [g[k] for g in gos], retain_graph=k < K - 1, allow_unused=True
                )
                if gk[0] is not None:
                    gX[k, a:b] += gk[0].cpu()
                if gk[1] is not None:
                    gpre[k, a:b] += gk[1].cpu()
    gmain_in = None if produced else gmain
    base = (torch.cat(base_X), torch.cat(base_pre), main_new)
    return gX, gpre, gmain_in, base


def head_logprobs(h_X, h_pre, out_norm, head_w, targets):
    """log P(target) per (row, target) for decision rows: X [P, HC, DIM], pre [P, HC]."""
    Xf = h_X.float() if CFG.quant else h_X.to(CFG.dtype)
    h = norm(ref.hc_pre(Xf, h_pre), out_norm if CFG.quant else out_norm.to(CFG.dtype))
    logits = mm(h, head_w.T if CFG.quant else head_w.to(CFG.dtype).T)
    return torch.log_softmax(logits, dim=-1)[:, targets]
