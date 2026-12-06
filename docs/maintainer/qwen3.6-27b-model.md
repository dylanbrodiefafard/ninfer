# Qwen3.6-Family 27B Model Reference

Current product execution supports ordinary decoding and DFlash2 only. MTP execution is
rejected at Engine admission. MTP algorithms and layouts below describe dormant private
machinery, not an available product backend.

This reference records the exact Text, MTP, Vision, multimodal-position, numeric, and persistent-state
semantics of the Qwen3.6-family 27B architecture used by the registered Qwen3.8-27B target. Fixed
dimensions are encoded in the target's `impl/config.h`; artifact assignment and binding are
defined in [`qwen3.8-27b-artifact.md`](qwen3.8-27b-artifact.md).

## 1. Model identity

The registered checkpoint using this architecture is Qwen3.8-27B (`qwen3.8-27b`). The
architecture is the Qwen3.6-family 27B shape, which uses the `qwen3_5` / `qwen3_5_text`
architecture names in Hugging Face implementations. It is a dense multimodal model with three
runtime components:

- a 64-layer hybrid Text decoder;
- a one-layer MTP draft model;
- a 27-layer Vision transformer and patch merger.

Qwen3.8-27B NVFP4 may additionally bind an optional DFlash2 companion when `dflash/` objects are
present.
The Qwen3.8 mixed FP8/NVFP4 storage inventory and its qualified projection
profiles are defined in `qwen3.8-27b-artifact.md`. It uses this same family
runtime, state semantics and frontend; storage selection does not introduce a
second model execution schedule or sampling implementation.

The implementation is fixed to this checkpoint shape. A different layer count, hidden size, head
layout, or Vision tower is a different model implementation rather than a runtime configuration.

## 2. Global dimensions

### 2.1 Text decoder

| Field | Value |
|---|---:|
| hidden size | 5120 |
| decoder layers | 64 |
| intermediate size | 17408 |
| output/embedding matrix rows | 248320 |
| tokenizer-addressable token IDs | 248077 (`0..248076`) |
| full-attention interval | 4 |
| full-attention layers | 16 |
| Gated DeltaNet layers | 48 |
| RMSNorm epsilon | `1e-6` |
| RoPE theta | `1e7` |
| checkpoint position capacity | 262144 |
| MTP layers | 1 |

Layer `i` is full attention exactly when `(i + 1) % 4 == 0`; all other layers are GDN. The model
has a dense SwiGLU MLP in every layer.

### 2.2 Full attention

| Field | Value |
|---|---:|
| query heads | 24 |
| KV heads | 4 |
| head dimension | 256 |
| Q width | 6144 |
| K/V width | 1024 each |
| rotated dimensions per head | 64 |
| Q heads per KV head | 6 |
| attention scale | `1/sqrt(256) = 0.0625` |

Each query projection also produces a 256-dimensional per-head output gate. Q and K use
zero-centered `(1+w)` RMSNorm before partial NeoX RoPE. The attention result is multiplied by
`sigmoid(gate)` before the output projection.

### 2.3 Gated DeltaNet

| Field | Value |
|---|---:|
| Q/K heads | 16 |
| Q/K head dimension | 128 |
| V heads | 48 |
| V head dimension | 128 |
| Q width | 2048 |
| K width | 2048 |
| V width | 6144 |
| Z output-gate width | 6144 |
| A/B gate width | 48 each |
| causal convolution width | 4 |
| recurrent state dtype | FP32 |
| delta-rule scale | `1/sqrt(128)` |

Every group of three V heads shares one Q/K head. GDN state size is fixed per layer and does not grow
with context length.

### 2.4 Vision

| Field | Value |
|---|---:|
| transformer depth | 27 |
| hidden size | 1152 |
| intermediate size | 4304 |
| attention heads | 16 |
| head dimension | 72 |
| spatial patch | 16 × 16 |
| temporal patch | 2 frames |
| flattened patch width | `3 × 2 × 16 × 16 = 1536` |
| spatial merge | 2 × 2 patches |
| merger input width | 4608 |
| merger output width | 5120 |
| position table | 48 × 48 |
| Vision RoPE theta | 10000 |

### 2.5 Runtime extents

`T` denotes the Text/MTP token extent supplied to an Op. It is any positive tensor extent that
fits the applicable storage or explicit state capacity. Decode (`T=1`), verification-sized calls,
and prefill chunks are workload points and private implementation routes, not different Op domains.
The configured prefill chunk controls target workspace and request decomposition; its default is
4096. An explicit 8192 maximum uses one unit for aligned extents through 8192. When a remaining
unit under that larger maximum exceeds 4096 but is not a multiple of the 128-token kernel
alignment, the Program processes 4096 first so the smaller tail, rather than every large
projection, owns the remainder schedule. This private decomposition does not cap an Op's `T`.

Vision uses different axes. `P` is the aggregate raw-patch count and must be a positive multiple of
4 because of the 2x2 spatial merge; `V=P/4` is the aggregate merged-token count. The registered 27B
processor/implementation envelope is `4<=P<=131072` and `1<=V<=32768`, with the frontend's media,
attention-pair, and prompt budgets imposing any additional request-specific restriction. These
Vision columns are not Text token `T` and are not expanded beyond that envelope.

### 2.6 DFlash2 companion (Qwen3.8-27B)

Qwen3.8-27B may carry an optional DFlash2 draft companion. The values
below are from Hugging Face `z-lab/Qwen3.8-27B-DFlash2` revision
`50307d4c4cde6860d4eee73e2547cd786fe8e8a4` and pinned `z-lab/dflash` `model.py`
`95c8aeca5e4b4c4f9c0c967c05ab89fa3ed24f4c` (`DFlash2DraftModel`). It is not a DSpark drafter.

| Field | Value |
|---|---:|
| draft hidden layers | 5, all sliding |
| hidden size | 5120 |
| dense SwiGLU intermediate size | 17408 |
| query heads | 32 |
| KV heads | 8 |
| head dimension | 128 |
| Q width | 4096 |
| K/V width | 1024 each |
| attention scale | `1/sqrt(128)` |
| SWA window | 2048 |
| SWA inequality | `abs(q−k) < 2048` (both directions; `is_causal=false`) |
| RMSNorm epsilon | `1e-6` |
| RoPE theta | `1e7` (`rope_type=default`) |
| native total block length | 8 |
| parallel mask proposals per native block | 7 |
| mask token | 248070 (tokenizer-addressable) |
| target feature layers, zero-based | `5, 19, 33, 47, 61` |
| feature concat width | `5 × 5120 = 25600` |
| conv | kernel 2, group 16, two-tap dynamic |
| selector | rank 256, rank-ordered top-16 |
| full-context DFlash KV pool | none (`full_layers=0`) |

The companion is five dense Qwen3 decoder blocks at 27B width, not a copy of the target's hybrid
GDN/full-attention topology. It contains no embedding table, output head, Vision tower, GDN state,
or projection bias. It reuses the target input embedding and independent target `lm_head` (or the
`[131072,5120]` Q4 shortlist on the product `--lm-head-draft` path). Internal mask id 248070 is a
legal tokenizer id used only as the padded query token; it is not a sampled draft.

## 3. Shared decoder layer skeleton

Both Text layer types use a pre-norm residual structure:

```text
h = RMSNorm(x, input_norm, unit_offset=true)
x = x + mixer(h)
h = RMSNorm(x, post_attention_norm, unit_offset=true)
x = x + down_proj(SiLU(gate_proj(h)) * up_proj(h))
```

The registered `.ninfer` target stores some projection groups as fused logical views, and its
private kernels may fuse projection, activation, or residual work. Those are storage/execution
choices; the mathematical result remains the schedule above.

All ordinary layer norms and Q/K norms use zero-centered weights: the effective scale is `(1+w)`.
The GDN internal gated norm is a plain ones-initialized RMSNorm and does not use the unit offset.

## 4. Full-attention layer

For normalized input `h[5120,T]`:

```text
q, gate = q_gate_projection(h)        # [24,256,T] each
k       = k_projection(h)             # [4,256,T]
v       = v_projection(h)             # [4,256,T]

q = RMSNorm(q, q_norm, unit_offset=true)
k = RMSNorm(k, k_norm, unit_offset=true)
q, k = partial_mrope(q, k, rotary_dims=64)

a = causal_gqa(q, k, v, scale=1/sqrt(256), kv_cache)
a = a * sigmoid(gate)
x = x + o_projection(a)
```

Prefill appends all K/V columns and evaluates causal attention for the chunk. Decode appends one
column and attends over the resident prefix. KV storage may be BF16 or INT8-G64. The exact runtime
cache codec and the common ideal attention oracle are defined by the repository-internal
[`gqa_attention.h`](../../include/ninfer/ops/gqa_attention.h) contract. Both cache formats and their
optimized compute profiles are judged by that one oracle construction rather than by
implementation-mirroring references.

Text-only positions use the same scalar position for temporal, height, and width MRoPE sections.
Multimodal prefill supplies distinct three-axis positions. Only 64 of each 256-dimensional head are
rotated, divided across the model's interleaved MRoPE sections `[11,11,10]`.

For the registered RTX 5090 implementation, `attn_input_proj` consumes the physical
`query_key [7168,5120]` Q4 parent and `gate_value [7168,5120]` Q5 parent directly. At
`T=1..16`, one Q4 projection writes Q/K through a split epilogue and one Q5 projection writes
Gate/V through a split epilogue, so a full-attention layer issues exactly two input-projection
kernels. The `T>=17` route likewise evaluates the two homogeneous parents with grouped MMA
launches. This is an implementation profile; Q, Gate, K, and V remain the four logical Op outputs.

## 5. Gated DeltaNet layer

The normalized input produces Q, K, V, Z, and per-V-head A/B controls:

```text
q = in_q(h)       # [16,128,T]
k = in_k(h)       # [16,128,T]
v = in_v(h)       # [48,128,T]
z = in_z(h)       # [48,128,T]
a = in_a(h)       # [48,T]
b = in_b(h)       # [48,T]
```

The input projection materializes concatenated Q/K/V as `[10240,T]`. Prefill applies the depthwise
causal width-4 convolution and SiLU while storing the three channel ranges directly into compact
Q/K/V planes; it does not materialize and then split a second interleaved tensor. Q and K are then
L2-normalized per head with epsilon `1e-6`. The production GDN Op always receives raw BF16
convolution outputs. Its recurrent implementation keeps normalized values in FP32 registers; when
it selects the chunked implementation (T >= 60, the last chunk possibly partial), it privately
materializes normalized FP16 q/k for it. The decay and update controls `g` and `beta` are
observable FP32 values with the logical formula:

```text
g    = -exp(A_log) * softplus(a + dt_bias)
beta = sigmoid(b)
```

For `T=1..16`, the registered `gdn_input_proj` implementation keeps QK and V as two independent
projections but gives each launcher a row slice of the final `[10240,T]` tensor with leading
dimension 10240. It therefore allocates no concat workspace and performs no input-projection D2D
copy. The grouped `T>=17` route is unchanged. Public `linear` output remains contiguous-only; the
pitched row slices are private to this Op implementation.

Ordinary width-one decode invokes the shared `gdn_input_proj_conv_snapshot` contract with the
initial and destination selectors both set to the lane's current slot. This is an in-place state
update and does not retain a speculative trajectory. MTP target verification instead invokes
`gdn_input_proj_conv_record`: the Q4/Q5 leaf combines projection, causal convolution, SiLU, direct
q/k/v placement, and publication of the represented convolution column to the Program-owned
ReplaySSM record row while leaving persistent state unchanged. The recurrent stage likewise emits
raw key/value/gate records; after output resolution, one all-layer Fold applies only the committed
record prefix to the lane's current state.

The eliminated qkv intermediate is not a semantic cast boundary; each exact route uses its
directly oracle-qualified private precision and staging. The separate Z projection remains in the
target output-gate leaf.

For V head `j`, let `q` and `k` come from Q/K head `j // 3`. With recurrent state
`S[128,128]`, one token performs:

```text
k  = k / ||k||
q  = q / ||q||
S  = exp(g) * S
Sk = S @ k
u  = beta * (v - Sk)
S  = S + u outer k
o  = (S @ q) * (1/sqrt(128))
```

The CUDA recurrence uses an algebraically equivalent ordering appropriate to the kernel. Prefill
uses chunked parallel state passing for large T and recurrent/small-T paths where appropriate;
ordinary decode uses the width-one in-place path, while MTP verification records T=W transitions
for Fold and carries each row's state in registers through the width-one transition for packed
`out`, so each verify column matches ordinary decode. Fold applies the same finite-precision recurrent transition.

The per-head output is normalized and gated before projection:

```text
on = gated_rmsnorm(o, gdn_norm, z)    # RMSNorm(o) * SiLU(z)
x  = x + out_projection(on)
```

For `C=max_concurrency`, the Program reserves `C` complete all-layer GDN state slots when speculation
is off, and `C+1` when MTP or DFlash is on:

- `[0,C)` is the current committed convolution history and FP32 recurrent checkpoint for each lane;
  DFlash also owns the accepted history described below, so its logical current state may be deferred;
- slot `C` (MTP or DFlash) is Engine-wide GDN storage: the hot turn-rollback occupant, borrowed by
  prefill context-checkpoint freeze (then reloaded). Staging hidden is a separate `[5120,1]` BF16
  tensor, not `[5120,C]`.

The turn (rewrite) checkpoint used by thinking-aware prefix reuse is not a device slot. Each lane owns
one pinned host image of the GDN slot (and, under DFlash, its cyclic local lane). When a chunk ends at
the checkpoint frontier, MTP/DFlash prefill copies the current slot into the Engine-wide staging slot
and drains it to the image on `copy_stream`; a rewrite restore copies staging back while it still holds
that image, else H2Ds the image into the current slot. Without MTP/DFlash there is no staging slot and
capture D2Hs on the compute stream. Only its `[5120,1]` hidden stays on the device. DFlash2 checkpoint heads snapshot cyclic through
  a matching 1-lane Engine-wide staging window (D2D live→staging on compute, D2H from staging on
  `copy_stream`) so suffix prefill can mutate live local; restore writes the host image back and
  sets `dflash_context_frontier` to `F`.

When MTP is enabled, a separate Program-owned ReplaySSM arena holds `C` physical record rows of
width `draft_window+1` for every GDN layer. Records are pending-round scratch, not sequence state or
additional checkpoint slots.

For DFlash, current recurrent state is represented by a dense FP32 checkpoint and a bounded
accepted history. Capacity four stores FP32 normalized keys shared across each three value
heads, FP32 innovations and decay per value head, and one length per lane shared by all 48 GDN
layers. The closed record Op derives these private values from represented BF16 raw K/V and
FP32 controls and the actual parent state. A selected commit includes the anchor and consumes
only an ancestor-complete path from that invocation. Retained corrections apply sequentially as
`S = alpha*S + u outer k`, including zero decay without division. A total retained-plus-accepted
length of at least four flushes the complete checkpoint and resets length to zero; smaller totals
remain deferred. Every observable readout and materialized FP32 state is qualified directly
against the complete naive FP64 recurrence. Raw BF16 records remain observable, and convolution
history commits every round. MTP keeps its native dense replay-fold state transition.

Dense consumers and prefix/snapshot exports materialize accepted history first. Restore and
slot reset install dense state and clear the length. The Program startup arena owns both the
capacity-eight history and provisional derived records at the maximum verify width; neither is
a checkpoint staging slot. All-layer commit precedes a separate ordered count publication on
the main stream, preserving stable CUDA Graph addresses and compact-row-to-lane ownership.

## 6. Text prefill and decode

### Prefill

1. gather quantized token embeddings into `[5120,T]`;
2. replace placeholder columns with Vision merger output when input is multimodal;
3. run the 64 decoder layers in aligned chunks while carrying KV/GDN state;
4. retain the hidden columns required by MTP preparation;
5. apply final `(1+w)` RMSNorm to the last required column;
6. evaluate the full `lm_head[248320,5120]`;
7. select the first generated token with greedy or configured sampling.

Chunking limits workspace. It does not reset positions or state between chunks.

### Ordinary decode

1. embed the current token;
2. run all 64 layers for one position;
3. apply final norm and full `lm_head`;
4. sample the next token;
5. commit updated KV/GDN state and position.

The eager and CUDA Graph record/replay paths execute the same model schedule.

## 7. MTP draft model

The checkpoint contains one MTP decoder layer. It is a small draft model conditioned on both the
target hidden state and the token that follows it; it is not another `lm_head` attached directly to
the main decoder.

The MTP stem is:

```text
e = RMSNorm(embed(token), pre_fc_norm_embedding, unit_offset=true)
h = RMSNorm(target_hidden, pre_fc_norm_hidden, unit_offset=true)
x = fc(concat(e, h))
attention_residual = RMSNorm(x, input_norm, unit_offset=true)
```

The single MTP layer is a full-attention layer with the same 24 Q heads, 4 KV heads, 256 head
dimension, Q/K norm, partial MRoPE, gated output, and 17408-wide SwiGLU MLP as a Text full-attention
layer. It has its own one-layer KV cache. A final MTP norm produces the draft hidden state.

MTP reuses the Text embedding and full `lm_head` semantics; the checkpoint does not contain a tied
MTP embedding/head pair. At proposal sites the runtime may instead use the optional
`[131072,5120]` Q4 shortlisted head and remap its row index to a real vocabulary id. Target
verification always uses the full `lm_head`.

## 8. DFlash2 block-diffusion draft model

DFlash2 replaces repeated autoregressive draft steps with one masked-block forward. Prefill
captures the five target residuals after completing layers `5, 19, 33, 47, 61` (Hugging Face
`hidden_states[layer_id+1]`), projects them with `fc` + `hidden_norm`, and writes cyclic K/V for
all five draft layers. Decode appends only newly committed target features. Rejected query K/V is
not context. There is no growing DFlash Full pool.

For a multimodal prompt, capture occurs after token embeddings and Vision merger embeddings have
been composed, so the companion receives the same selected target residuals as text-only prefill.
The companion keeps absolute positions for its own context/proposal model. Target verification has
a separate position panel and applies the request's saved `rope_delta`; cache writes remain at
absolute token positions while Text RoPE follows the post-Vision MRoPE sequence.

One propose block:

1. Query rows are the anchor embedding plus `k` MASK embeddings (id **248070**) at positions
   `E .. E+k`. `input_embedding_scale` is 1.0.
2. For each of the five layers, from pinned `Qwen3DFlashDecoderLayer`:
   - `h = RMSNorm(residual, input_norm)`
   - `h, attn_k1 = attention_conv.prepare(h)`
   - Q = `q_proj(h)` then RMSNorm per head; K/V = `cat(proj(target_hidden), proj(h))` then K
     RMSNorm; V unnormalized
   - RoPE covers context-concat + query; Q uses the last `q_len` of cos/sin; K uses the full
     concat. Cached context K is stored already RoPE'd.
   - Symmetric SWA-2048 GQA, scale `1/sqrt(128)`, cyclic capacity 2048
   - `o_proj` then `attention_conv.finish` on the 5120-d residual stream; residual add
   - `h = RMSNorm(residual, post_attention_norm)`
   - `h, mlp_k1 = mlp_conv.prepare(h)`; SiLU-GLU MLP; `mlp_conv.finish`; residual add
3. Final RMSNorm → draft-head logits on the `k` mask columns (not the anchor).
   DFlash2 proposes all compact rows in one batched pass. Packed Linear calls retain the
   original sequence width when resolving their qualified routes; SWA is invoked separately
   for each row. Eager SWA resolves its direct/split route from that row's frontier rather than
   the batch maximum; graph replay retains the fixed profile envelope.
   The normalized `[5120,width*B]` panel lives outside attention/MLP arena scopes. The first
   layer performs input RMS once; the closed `grouped_dynamic_conv_finish_residual_rmsnorm`
   Op publishes attention's BF16 residual plus post-attention RMS, then each nonfinal MLP's
   BF16 residual plus the next layer's input RMS. Finish BF16 rounding is the qualified private
   arithmetic profile, kept in registers. The final MLP performs finish/residual only, so final
   normalization remains restricted to emitted columns. Both tree proposal passes rebind
   current-width views of the same outer panel; startup workspace planning uses that ownership.
4. Path selector (`dflash2_path_select`): rank-ordered top-16 of those logits, then the Markov score
   `score = unary + ⟨pred_code(prev) ⊙ W_h h_t , succ_code(cand)⟩`. Greedy chooses the maximum.
   Sampling draws from the temperature-scaled 16-way distribution and retains that row as `q`.
   Under p-less the target temperature is not reused for drafting: drafting at the p-less target
   temperature itself accepts less than greedy. The selector draws at the row's
   `draft_temperature` (0 is greedy, one-hot `q`), and chain accept uses the recorded `q`, which
   is exact for any proposal law. `--dflash-p-less-draft-temperature` pins it; unset, the
   Program calibrates it online (§8.2).
   Selector RNG is keyed by request seed and absolute token position, independent of compact batch
   row. `--lm-head-draft` runs top-16 on the shortlist and gathers codebooks by token id.
   A tree round (the adaptive tree arm, §8.1) instead runs `dflash2_tree_select`: each parent's
   16 children are scored with the same Markov score and log-softmax normalized per parent; the
   selector repeatedly adds the frontier node of greatest path log-probability until the tree
   has `tree_verify_width` (12) columns, which is the prefix-closed tree of greatest summed path
   probability under the Markov model. Columns are emitted in depth-first preorder with children
   in descending path probability, so the greedy Markov chain is the contiguous spine. Tree drafts
   are deterministic and verified by sample-then-descend, which is exact for every sampler.
5. The 27B target verifies the chain (`W=k+1`) in one
   causal forward for the compact batch. Concurrent C>1 keeps that forward packed (`B=batch`)
   so CUDA graphs capture one 27B verify rather than a serial host loop. The leaf selects
   precision from the request-local width through `packed_route_tokens`: W=2..3 retains A16,
   while the selected policy permits A8 for ordinary and GDN verification projections at
   W=4/5/6, independently of concurrency. Prefill and ordinary decode retain their text policy.
   Qualified NVFP4 MLP, attention-input and residual projections aggregate for every chain or
   tree width while the packed extent `W*B` stays within one M48 A8 tile
   (`kVerifyAggregateMaxTokens`); larger extents run per-request panels.
   **Batch-size consistency.** A request's precision profile must not depend on the batch size or
   on co-scheduled requests, so batched decode is never less accurate than C=1. The profile covers
   the weight format and the precision at which weights are decoded for the multiply (for example
   W8 codes kept exact with the scale applied in FP32, not rounded to BF16 after scaling), the
   activation format (A16/A8/A4), the accumulator precision, and every explicit cast, quantization
   and state boundary.
   Reduction order, tile shape, split count and kernel selection may vary with the batch. Such
   rounding-level differences are accepted when every route passes its Op's mathematical oracle and
   the change shows no quality loss on teacher-forced NLL and retrieval checks. Bit parity between
   a packed aggregate and its per-request panels is not required.
   BF16 MMA keeps one K-ordered accumulator per output under every tile, and every BF16 verify
   width runs MMA, so BF16 attention input and residuals aggregate for every W; each request keeps
   its panel's exact output. The W8 vocabulary and Q4 draft heads share one
   weight pass of at most 48 columns with the panel reduction. GDN control uses its
   packed-sequence Op.
   SmallT
   GQA uses one batched launch with request-indexed partial CTAs and a batched reduction without
   taking the generic `MultiBatch=true` route; for NVFP4 KV windows up to 32K the split count is sized
   per batch to one resident wave, a rounding-only difference. ReplaySSM records
   are `layer(g, 0, B)`.
   Packed NVFP4 GDN conv-record runs A8 at every verify width and aggregates projections while
   preserving FP32 current input to convolution and BF16 saved history. A8 uses E4M3 activations
   and separately scaled K16 partials without requantizing the NVFP4 weights. The selected A8/A8
   quality/performance tradeoff is recorded in the performance reference. Launches with W*B<=48
   fuse projection and convolution/record publication using a CTA-local FP32 tile; the tile
   reuses completed weight staging after the final K-loop barrier. Wider launches retain global
   FP32 staging.
   The family passes post-normalization parameters and caller-owned normalized scratch to the
   post-mixer leaf. Eligible NVFP4/A8 verification uses `rmsnorm_linear_swiglu`: RMSNorm's BF16
   rounding is preserved in registers before FP8 quantization and the gate/up projection.
   The down projection remains separate. Other profiles materialize the ordinary RMSNorm result.
   Packed GDN recurrence uses one
   fused scratch-SSM pass to publish raw replay records and produce T=1 snapshot `out`. Greedy
   accepts the matching prefix. A tree round first compiles each row's parent indices into a step
   list (`gated_delta_net_tree_schedule`, once per round); every GDN layer's record kernel then
   keeps the checkpoint state in registers, continues along the spine in place, saves branch
   states in three shared-memory slots, and replays a root path when the slots are exhausted, so
   every column is bit-identical to sequential record over its root path and no column state is
   materialized. Attention masks by ancestor; commit folds the accepted root path.
   Truncated sampling uses Leviathan `min(1,p/q)` on every hop. P-less uses block verification
   (Sun et al. 2024) over the chain with the recorded selector `q`: it accepts the longest prefix
   the block test admits, which is exact and never shorter in expectation than per-hop Leviathan,
   and samples the correction from `max(p_τ p' − q, 0)` or the bonus from its column's p-less
   distribution. DFlash2 p-less drafts are sampled at the row's calibrated or pinned draft
   temperature (§8.2). Draft and
   block-accept uniforms are keyed by the round's first position and the hop, so a round never
   reuses a uniform the previous round's acceptance conditioned on.
   A cycle exclusion affects hop 0 only. ReplaySSM Fold commits the corresponding sequential prefix. The RTX 5090
   single-request recommendation is k=4 (W=5, one SmallT GQA tile); concurrent long-reasoning
   settings are measured in [performance.md](../performance.md#dflash2-concurrent-long-reasoning-decode-2026-09-22).
   Maximum k=7 (W=8). `--adaptive-draft` picks live k in `{3..N}` for `--draft-tokens N>=5`, plus
   k=2 at batch sizes of nine or more, as in
   [§8.1](#81-adaptive-draft-length). Frozen
   `--draft-tokens 4` stays `{4}`. CUDA graphs capture one graph per k; the next k is chosen
   after the round (lagged one round, no post-draft host seam).

`GroupedDynamicCausalConv` is grouped size-16, kernel 2, left-padded (causal along the query
block): `prepare` before the sublayer on the pre-norm hidden, `finish` on that sublayer's output.

### 8.1 Adaptive draft length

`--adaptive-draft` is a **policy**, not a latch. It does not freeze k for the process or for
the whole request. The picker **recomputes after every speculative round** and uses that k on
the **next** round. “Lock” means: do not mix k as a bandit; take the current
`argmax E[Y]/T` and stay unless that ranking actually flips.

| State | Lifetime | Role |
|---|---|---|
| CUDA graphs for DFlash arms (chains `{3..N}`, a k=2 chain from batch 9, and the tree arm) or MTP `{3,4,5}` | once per Engine launch | the captured round shapes; DFlash below a configured maximum of 5 stays fixed (chain `N` plus the tree arm) |
| `T(k,C,L)` | Engine lifetime: one table per concurrency C, a line in verify tokens through each table's fresh cells, and the model's tracked error | seconds for a k-round at this batch size and length |
| DFlash hop hazards `H[law][k][i]` | Engine lifetime | block-length acceptance, learned from exploration rounds |
| hazard evidence `θ_i` (DFlash) / hop chances `r_i` (MTP) | one request | how far down the draft this prompt still matches |
| `live_k` | chosen after each round, used next round | which graph to run |

A decode is many rounds. Round *n* runs the `live_k` picked after round *n−1*. Near the end of
a request, remaining-token budget can clamp k down (hists can be almost all k=4 while the row
ends `live_k=3`).

Throughput of a round is expected tokens kept divided by expected seconds. The denominator is
hardware. Drafting 5 tokens is a bigger kernel than drafting 3, and attention grows with
sequence length L, so

`T(arm,C,L) = a_{C,arm} + c_C L`

by exponentially forgetting least squares (every round at a batch size discounts every arm's
statistics in its table by `1 - 1/512`): shared slope in L, per-arm intercept, one table per C,
so round time tracks drift in load and context. The tables are **shared across requests** on
this server.

**Arms.** A DFlash arm is a round shape: draft window k verified as a chain (`W=k+1`), or the
packed best-first draft tree of the full window (`W=tree_verify_width`). The tree arm is captured
for every batch size whose packed verify extent fits the aggregated-verify limit
(`kVerifyAggregateMaxTokens`, the single M48 A8 tile: B<=4 at W=12); beyond it every projection
would split into per-request weight passes. Which arm wins at a batch size is learned from
measured round time and acceptance; on the RTX 5090 the tree wins in one-request rounds and is a
wash in larger batches.

An arm's weight says how recent its evidence is; below one quarter (about 710 rounds after its
last observation at that batch size) the cell has expired. A cell with weight at least 1.5 is
*measured*. A fresh cell below that, one sample's worth, is *provisional*: delays are one-sided,
so its second sample keeps the smaller of the two, and until then it cannot exclude an arm that
the batch size's own line through its other cells predicts faster. An arm without a fresh cell
is *modelled*: round time is close to linear in verify tokens `v = k + 1` at a fixed batch size,
so an unweighted least-squares line `T = α + β·v` through the batch size's fresh chain cells
predicts it; a batch size without two such cells takes the nearest batch size's line (ties to
the larger) at the same total verify tokens `C·v/C'`, shifted by the residual of its one fresh
chain cell when it has one. K0 takes the line at `v = 1` minus the tracked drafter pass it skips.
Selection divides by a modelled value times `1 − 2σ`, where σ is the root mean square of the
model's recent relative errors against the rounds that followed its predictions (prior 10%,
memory about ten residuals). A modelled arm therefore runs exactly when the model cannot exclude
that it is the best, and its measurement then replaces the prediction; where round time is not
smooth in k (verify routes and tiles change with `T = W×C`: a C=4 k=4 round is cheaper than k=3
or k=5), the errors keep σ large and every competitive arm is measured. An arm nothing models (a
cold engine, or a tree arm without a fresh cell) runs first, in bootstrap order: the smallest
chain arm within the cap, then the largest, then the rest. A cold engine thus spends two forced
rounds, a new batch size none, and an expired cell falls back to the model. Fallback rounds with
draft extent 0 do not update T.

The numerator is the prompt. A draft of k proposes a chain; hop i can succeed only if hops
`0..i-1` already matched (Leviathan nested survival):

`r_i = P(accept hop i | prefix accepted)`, `q_i = r_0 ⋯ r_i`,
`E[Y(k)] = 1 + q_0 + ⋯ + q_{k-1}`

(The leading 1 is the bonus target token.)

**DFlash.** The drafter attends bidirectionally inside its block, so hop acceptance depends on the
block length k as well as on the prompt. The picker factors the two:

`r_{k,i} = clamp(1 − θ_i · ρ_{k,i}, 0, 0.995)`, with `ρ_{k,i} = H[law][k][i] / P_i`

`H` is an engine-global rejection hazard per draft law (greedy, p-less, or temperature-sampled
drafts), block length, and hop. The tree arm has one depth cell per law and hop; it starts at the
chain hazard of the same block length and learns from every full-depth tree round (16 prior
trials), not only exploration rounds, because one arm has no cross-k selection effect to remove;
it decays like the chain cells. `H` is learned only from
exploration rounds: one decode round in 32, chosen by a hash of a Program-wide counter (so
independent of content), runs a uniformly drawn captured k within the round's cap as a one-round
override that leaves the incumbent k and its switch cost untouched. Only
full-extent rows count. Randomizing k gives every k the same content mix; learning `H` from the
picked rounds instead would credit long k with the easy content that made the picker choose it.
`H` shrinks in three levels from a cold start: a pooled hop hazard `P_i` over every k (prior 0.35),
a block-length ratio `ρ_k` = failures over expected failures `Σ trials·P_i` (prior 64 expected
failures), and `H_{k,i} = (failures + 256·ρ_k·P_i)/(trials + 256)`. Measured per-k differences
are at most about a tenth of the hazard (greedy: flat in k; p-less: hop 0 fails about 10% more often
at k=6/7), while content moves it several-fold, and with lighter shrinkage the learned ratios
were mostly noise. A request predicts its own hazard in absolute units:
`θ_i = (F_i + p_i)/(X_i + 1/P_i)`, where `F_i` is its discounted failures at hop i and `X_i` its
discounted exposure, the sum of `ρ` over its trials at the ratio in force before each round. The
prior, one expected failure at `P_i` (weight `1/P_i` trials), has factor `p_i`, which inherits
half of the previous hop's departure `θ_{i−1}/P_{i−1} − 1`. With a constant table this equals a
content factor of failures over expected failures applied to `H`; keeping exposure instead means
a move of the engine-global table, such as the first exploration round after a cold start
(the pooled prior counts 16 trials, more than one full batch), changes a request's prediction
only through its prior and `ρ`, never by rescaling the evidence it has accumulated. Every round
decays all of a request's hops, including a round in which the request drafts nothing, so a hop
the picker stops reaching relaxes to its prior. A new request has no evidence, so it scores the
learned hazards.

**MTP** drafts autoregressively, so hop i does not depend on k. Each `r_i` is a discounted
Beta-Bernoulli per request, updated only if the prefix reached i, and `E[Y]` truncates at the
first unseen hop: MTP draft cost grows with k, the truncation lands on its cheapest arm k=3,
which is also its best fixed k on most prompts, and counting unseen hops measured 5% slower at
C=1.

Then `k* = argmax_k E[Y(k)] / T(k,C,L)`. Switching charges that arm an extra 1 ms so a
coin-flip lead does not thrash graphs; the margin is this Program's (the Qwen4 family uses
none), and after a round whose arm was not measured no arm is the incumbent. Ties keep the
smaller k. At C≥2 the batch has one k:
hops are observed per row; the next k is one number written onto every row.

A mixing bandit would keep sampling 3, 4, and 5. Mixing k forks the greedy CUDA-graph path
and, at C≥2, makes every row wait on the same k. The policy takes the current argmax over
measured times and the optimistic bound of modelled ones, except that DFlash spends one round in
32 on a uniformly drawn k to learn `H`. That is sticky; it may still move if hops really change,
or if budget cannot afford the locked k.

On a long-lived serve, T is known after the first requests and `H` keeps learning across
requests. Host tests cover hop updates, the hazard hierarchy, table moves, exploration,
dominance, the round-time model (bootstrap, transfer, provisional cells, expiry, a round-time
table that is not smooth in k), the warm-server start, and shared batch k. DFlash captures
`{3..N}` (bounded by the adaptive maximum of 7): on the A8 verify routes k=1/2
never beat k=3 at any C=1..6 (C=1 round time
is nearly flat in k, 14.6 ms at k=1 to 15.3–15.8 ms at k=3–5; at C≥4 a k=4 round is cheaper than a
k=1 round), see [performance.md](../performance.md#adaptive-draft-start-and-k-set-2026-09-27).
From batch 9 the packed verify width decides instead: the projections are tensor-issue bound and
pay for whole 16-token (N<=6144) or 8-token token tiles, so k=3 at B=9/10 (36/40 columns) costs a
48-column tile while k=2 (27/30) fits one 32-column tile. DFlash2 therefore also captures a k=2
chain for B>=9 and lets the round-time model choose; see
[performance.md](../performance.md#c9c12-aggregate-scaling-2026-11-08).
Under p-less the block length also moves the best proposal temperature (the drafter's
bidirectional block attention flattens per-position selector laws at k=6/7); §8.2 calibrates it per
draft length, and `ρ_k` absorbs the remaining differences.

### 8.2 P-less proposal calibration

Unless `--dflash-p-less-draft-temperature` pins it, the Program chooses each p-less chain round's
draft temperature `T_d` online (`p_less_draft_calibration.h`). A p-less row draws hop j from
`q_j = softmax(score_j / T_d)` over its 16 selector candidates, so re-tempering the recorded `q_j`
gives any other temperature's proposal without drafter work: `q'_j ∝ q_j^(T_d/T')`. The chain
accept op scores the grid `T' ∈ {0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25}` on every round:
`α_j(T') = Σ_c min(p'_j(c), q'_j(c))`, with `p'_j` the represented p-less target law of verify
column j (typical exclusion at hop 0 only). The values reach the host in the round's egress.

Per p-less target temperature (eight tracked, least recently observed replaced), the Program keeps
discounted sums (memory 256 rounds) of the prefix acceptance `S_j(T') = Π_{i≤j} α_i(T')` over rounds
that drafted hop j, predicts a k-draft chain's committed length `1 + Σ_{j<k} mean S_j(T')`, and
drafts the next round at the grid temperature with the greatest prediction for that round's k.
Every candidate is scored on the same verified content, so the choice needs no exploration and
carries no selection bias. The prediction scores token verification of the drafted prefix; block
verification accepts at least as much, and the prediction's argmax sits at the measured optimum
at both T=1.5 and T=2 ([measurements](../performance.md#dflash2-p-less-calibration-under-cuda-graphs-2026-10-06)).
The exact block-verification acceptance is also computable per round,
`P(τ ≥ j) = E[W_{j−1} · Σ_c min(q'_j(c), p_{j−1} p'_j(c))]` with `p` the verifier's carried weight
and `W` the importance weight of the realized prefix under `T'`, but its per-round spread is about
ten times that of the α product, and within a 256-round memory it selects worse. Until a
temperature has eight discounted rounds, the Variant prior applies:
`clamp(0.8·(T−1), 0.2, 1.25)` for 27B, which passes through the measured optima at T=1.5 and T=2;
predictions the evidence does not separate resolve to the grid temperature nearest that prior.

The scoring launch is part of every DFlash2 chain round, captured or eager, whenever the
temperature is not pinned: it is a startup property of the Program, because a captured graph fixes
whether the kernel exists. The Program poisons the calibration egress with NaN at startup and each
scoring launch rewrites what the host reads, so a round without the kernel fails the request rather
than calibrating on unwritten values. The temperature in use is reported as
`SpeculativeStats::p_less_draft_temperature` and in the serve request log.
Packed-tree rounds draw at the Variant tree temperature and contribute no calibration. The
calibration changes only which valid proposal is drawn; output remains the p-less target
distribution. Like adaptive k, it makes a request's realized sample (for a fixed seed) depend on
what the Engine verified before, including co-scheduled requests; pin the temperature where
seed-level reproducibility across batch compositions matters.

## 9. Speculative round semantics

For `k` configured draft tokens, the runtime prepares a candidate window, runs target verification,
and accepts only the prefix licensed by the target distribution.

In greedy mode, MTP and DFlash2 accept the longest draft prefix matching the target argmax. In
sampling mode both use chain rejection sampling against the represented target distribution. A bad
draft therefore reduces acceptance and throughput; it must not change the distribution of emitted
target tokens. Under p-less, DFlash2 drafts are drawn at the calibrated or pinned draft temperature
(§8.2) and chain accept uses their recorded proposal `q` at every hop (one-hot for greedy drafts, as for MTP);
speculative rejection sampling is exact for any proposal law, so the draft temperature changes
only acceptance. Each hop uses its own represented
p-less distribution, and the bonus samples its own column's distribution. Cycle-exit exclusion
affects the root only; later hops are not silently changed to greedy sampling. DFlash2
differs by producing the whole candidate chain in one masked-block forward. Packed GDN conv-record uses a T=1-reduction, BF16-history SmallT launch at B=2..4; packed
GDN recurrent applies the width-one transition to register-resident state per column, so those
packed logits match width-one decode. Fold still consumes the T=W records.

Target verification writes candidate KV into provisioned but unpublished extents. After the final
per-row output prefix is known, one all-layer Fold commits the accepted sequential prefix into the
lane's current state. The transaction trims rejected KV, commits continuation hidden and MTP or
DFlash cyclic state, and only then advances the authoritative frontier and publishes output. Near
context capacity, the Engine falls back to the one-token target path when a complete safe round
does not fit.

Declared tool constraints intersect the target token domain before sampling on ordinary,
chain and tree routes. The family frontend owns compilation, transactional grammar matching,
canonical Qwen LF framing and schema-aware typed publication. The grammar's free-text dispatch excludes
orphan Qwen closing delimiters and the observed legacy `</invoke>` closer, without applying
those closing-tag exclusions to reasoning or schema-valid parameter values. The reasoning
region separately excludes `<tool_call>`; closing reasoning normally licenses the actual
call grammar, rather than promoting reasoning text into calls. Per-node masks use the actual
verification parent relation, not chain depth. Draft proposals never advance grammar state;
only the accepted output transaction does. The runtime owns bounded repeated-reasoning/duplicate-call recovery
and restores a checkpoint prefix before prefilling the recovery suffix, as specified in the concurrent inference architecture. Neither
grammar constraints nor loop recovery authorize execution of a generated tool.

## 10. Vision preprocessing

The native processor accepts structured text/image/video message parts. For each media item it:

1. consumes media bytes already acquired by the CLI or serving layer;
2. decodes the image or samples video frames;
3. chooses dimensions aligned to the 32-pixel merge factor;
4. bicubic-resizes and normalizes RGB values;
5. packs channel-major `2 × 16 × 16` temporal-spatial patches into FP32 rows of width 1536;
6. expands the chat-template placeholders and records the token spans;
7. constructs Vision grids, timestamps, token types, and three-axis text positions;
8. computes `rope_delta` for subsequent Text decode positions.

Images repeat a frame to form the temporal pair. Videos are sampled at the configured rate and
packed in temporal pairs. Source bytes, decoded pixels, media count, raw patches, and Vision-token
budgets reject oversized media work before Vision execution. The computed attention-pair count is
diagnostic rather than an admission limit. The processor does not impose a separate prompt-token
ceiling; Engine `max_context` admits the complete rendered text-plus-media prompt.

## 11. Vision tower

Patch rows are converted to BF16 and projected into `[1152,P]`. The bilinearly interpolated learned
48×48 position value is cast to BF16 before the BF16 residual add, matching the checkpoint's
explicit position-embedding cast boundary.

Each of the 27 transformer blocks performs:

```text
h = LayerNorm(x)
q, k, v = qkv_projection(h) + bias
q, k = vision_rope(q, k, 2D patch positions)
a = segmented_flash_attention(q, k, v, cu_seqlens)
x = x + projection(a) + bias

h = LayerNorm(x)
h = GELU_tanh(fc1(h) + bias)
x = x + fc2(h) + bias
```

Attention is segmented by image or video frame grid using cumulative sequence lengths; unrelated
media/frame segments do not attend to each other.

The merger applies LayerNorm, groups each spatial 2×2 patch block into width 4608, then computes:

```text
visual = fc2(GELU_exact(fc1(merged) + bias)) + bias    # [5120,V]
```

The result replaces the matching placeholder embedding columns before Text prefill. Vision state is
not retained for autoregressive decode.

## 12. Multimodal positions

The family prepared prompt's `positions` value is axis-major `[3,T]` in temporal, height, width
order.

- ordinary text tokens advance all three axes together;
- image/video placeholder tokens receive positions derived from the merged Vision grid;
- following text resumes after the maximum multimodal position;
- `rope_delta = next_multimodal_position - token_count` converts later scalar decode indices into
  the correct MRoPE position.

The Text RoPE kernel consumes these positions during multimodal prefill and uses the saved
`rope_delta` during decode. This is why Vision can disappear after prefill while Text positions
remain consistent.

## 13. Precision and oracle boundaries

- activations are BF16 at public model/operator boundaries;
- ordinary and Q/K norm oracles evaluate their reductions in FP32/FP64 and compare the declared
  BF16 outputs; production reduction and staging are route-private choices;
- GDN `g`, `beta`, and recurrent state are FP32;
- the ideal GQA oracle evaluates dot products, stable softmax, and value reduction in FP64 from
  BF16 Q and logical cache values; the BF16 Op output is promoted to FP64 for comparison;
- low-bit weight storage changes representation, not the intended dequantized matrix;
- INT8-G64 KV stores FP16 scales and signed codes, and its ideal logical K/V values are their FP32
  decode;
- the target's INT8 attention path intentionally quantizes Q to Q8-G64 for production computation;
  this native compute profile does not replace BF16 Q in the common ideal oracle, and its delta is
  accepted through the separate named INT8-cache compute-profile criterion;
- the full target `lm_head` is used for prefill, verification, and ordinary decode regardless of
  draft-head mode.

These points define public representations and mathematical oracles, not a mandatory kernel
operation order. Private accumulator precision, Tensor Core operand staging, intermediate
materialization, workspace dtype, and reduction association are selected by each implementation
route and accepted against the Op's criterion for that implementation profile.

GQA numerical qualification covers the registered geometry, supported prompt and small-T
regimes, the maintained conformance matrix, and target-representative activation ranges. Its
BF16-cache and INT8-cache compute-profile criteria are explicitly named in the GQA conformance
suite; they are not claimed as pointwise bounds for every arbitrary or adversarial BF16 tensor. A1
append-and-attend and A3 cached-only attention are each checked directly against the common ideal
oracle. Equality between those different numerical paths is not a contract or acceptance test.

## 14. State inventory

Let `C=max_concurrency`.

| State | Shape basis | Lifetime |
|---|---|---|
| Text GQA KV | 16 layers × context × 4 heads × 256 | active sequence |
| MTP KV | 1 layer × context × 4 heads × 256 | active sequence when MTP enabled |
| GDN convolution history | 48 layers × 10240 × 3 × `C` BF16, plus one staging slot when MTP or DFlash is on | Program lifetime; current and checkpoint staging slots |
| GDN recurrent matrices | 48 layers × 48 heads × 128 × 128 × `C` FP32, plus one staging slot when MTP or DFlash is on | Program lifetime; current and checkpoint staging slots |
| Turn-checkpoint host image | per lane: one GDN slot (146.8 MiB) plus, under DFlash, one local K/V lane (40 MiB), pinned host | lane lifetime after its first capture or tier restore |
| DFlash accepted history | 48 layers × `C` × capacity 4 normalized keys/innovations/decay, plus provisional derived records at the verify-width ceiling | Program lifetime; one retained length per lane; main-stream commit/materialize |
| ReplaySSM records | 48 layers × `C` rows × `dflash_verify_width` (`draft_window+1` for chain verify) convolution/key/value/gate columns | Program lifetime when MTP or DFlash enabled; one pending round |
| DFlash2 local K/V | current: 5 layers × 2048 × 8 heads × 128 × 2 planes × `C` lanes; plus one 1-lane checkpoint staging window | Program lifetime when DFlash enabled |
| DFlash2 target features | prefill `[25600,P]` plus pending `[25600,dflash_verify_width,C]` BF16 | Program lifetime when DFlash enabled |
| Continuation hidden | current and turn-checkpoint `[5120,C]` BF16 stores; MTP/DFlash staging `[5120,1]` | Program lifetime |
| Text step buffers | token, positions, logits, verify/draft/sampling tensors | Program lifetime |
| Program scratch | Text/MTP/Vision phase temporaries | one phase in the shared workspace arena |
| Vision request transient | encoded Vision output `[8192,V]` | active prefix during request begin |

KV memory grows with configured context. The fixed GDN state pool depends on `C` and, when MTP or
DFlash is on, one extra staging slot; it is independent of the speculative window. Enabling MTP
or DFlash adds the separate ReplaySSM arena, whose capacity is `C*dflash_verify_width` record columns
per GDN layer. DFlash2 adds five cyclic windows of capacity 2048
(current, `C` lanes) plus one Engine-wide 1-lane staging window for context-checkpoint
D2H, and does not allocate a growing
DFlash Full pool. Turn-checkpoint GDN and DFlash local state live in lane-owned pinned host images
and do not reduce the device KV budget.

The Program freezes its feature set and memory plan at startup. The Qwen3.6 family builds named
Text-prefill, ordinary-round, MTP-prefill, MTP-round, and Vision phase capacities from the
configured execution domains and reserves the maximum as one pure scratch arena. Sequential
phases and scoped child Ops reuse it. Prefill allocations use
`min(prefill_chunk,max_context)`; Vision is bounded by both the registered frontend geometry and
`max_context`.

Vision encoded output is not part of that arena: its separate request-transient allocation is
reserved at startup and only an active prefix is exposed to a request. A zero MTP draft window has no MTP weight view, MTP KV cache, or optimized proposal head. A DFlash
Engine without `dflash/` objects fails at bind. With Vision disabled, it has no
Vision weight view, Vision scratch phase, or request-transient allocation; media is rejected by the
matching Frontend. CUDA Graph driver allowance is budgeted separately from both arenas. The
complete artifact inventory is still validated before these resident views are published.

## 15. Implementation map

| Model concern | Source |
|---|---|
| exact dimensions/layer counts and family hybrid-layer mapping | `src/targets/qwen3_6_27b/impl/config.h`, `src/targets/qwen3_6/export/ninfer/targets/qwen3_6/hybrid_topology.h` |
| immutable Text/MTP/Vision/DFlash2 bindings | `src/targets/qwen3_6_27b/impl/load/` |
| split attention projection, staged GDN projection/control, dense post-mixer leaves, leaf workspace, and graph frontier ranges | `src/targets/qwen3_6_27b/impl/variant.h`, `impl/variant.cpp` |
| Text/MTP/Vision execution, planning, Program lifecycle, workspace composition, prefix/state transactions, and graph mechanics | `src/targets/qwen3_6/impl/runtime/` |
| tokenizer, template, multimodal processing, output decoder | `src/targets/qwen3_6/impl/frontend/` |
| DFlash2 SWA-2048, grouped dynamic conv, and path selector | `include/ninfer/ops/swa.h`, `include/ninfer/ops/grouped_dynamic_conv.h`, `include/ninfer/ops/dflash2_path_select.h` |
| Qwen3.8 NVFP4 DFlash2 conversion | [`qwen3.8-27b-artifact.md`](qwen3.8-27b-artifact.md), `tools/convert/qwen3_8_27b/convert_nvfp4.py` |
| growing GQA paged cache pools, allocations, and per-layer views | `src/core/paged_kv_cache.*` |
| GDN layout/views/reset/copy and Text/MTP/GDN composition | `src/targets/qwen3_6/export/ninfer/targets/qwen3_6/decoder_state.h`, `src/targets/qwen3_6/impl/state/decoder_state.cpp` |
| DFlash checkpoint/accepted-history physical planes and closed transition | `src/core/gdn_history.*`, `include/ninfer/ops/gdn_history.h`, `src/ops/linear_attention/gated_delta_net/history.*` |
| fixed all-layer GDN state pool, ReplaySSM record arena, and Fold contract | `src/core/linear_attention_state.*`, `src/core/gdn_replay_records.*`, `include/ninfer/ops/gdn_replay.h`, `src/ops/linear_attention/gated_delta_net/replay.cpp` |
| generated-round buffer schema, MTP alignment, and Vision control | `src/targets/qwen3_6/export/ninfer/targets/qwen3_6/`, `src/targets/qwen3_6/impl/state/round_state.cpp`, `src/targets/qwen3_6/impl/vision/control.cpp` |
| `.ninfer` tensor assignment and binding | [`qwen3.8-27b-artifact.md`](qwen3.8-27b-artifact.md), `src/targets/qwen3_6_27b/impl/load/` |
| native `.ninfer` converters | `tools/convert/qwen3_8_27b` entry points over the shared family conversion helpers in `tools/convert/qwen3_6_27b` |
| artifact-native Python Vision reference and Vision parity | `tools/reference/qwen3_6_27b`, `tools/parity/qwen3_6_27b` |

The Python Vision reference is an independent executable implementation for Vision artifact
inspection and parity diagnosis; it is not the per-Op mathematical oracle and does not prescribe
private C++ kernel precision. Each Op is checked against its own naive FP32/FP64 or exact oracle.
The C++ target implements the complete Text, Vision, and DFlash2 product over `.ninfer` through
the closed Engine architecture.

## 16. Family runtime and Variant structure

The 27B execution package (`src/targets/qwen3_6_27b`), which registers the `qwen3.8-27b/nvfp4`
identity, is the compile-time Variant of the identity-free Qwen3.6 family runtime
(`src/targets/qwen3_6`).

The family owns the shared `SequencePlan<Variant>`, `RequestPlan<Variant>`, and `Program<Variant>`
algorithms; frontend and output semantics; Text/Vision/speculative schedules; state transactions;
workspace composition; and CUDA Graph capture/replay mechanics. The package owns its
registered artifact identities and bindings, immutable model view, dimensions/storage facts, three
closed execution-leaf families (attention projection, GDN projection/control, post-mixer), graph
frontier data, and Program instance bytes.

Invariants: no mutable state or device allocation is shared between Programs, and there is no
runtime family selection or target-dependent branch inside family scheduling. Each artifact embeds
its own six frontend resources, and a prepared prompt carries no exact-target tag.
