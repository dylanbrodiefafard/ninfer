# Mistral 5 Nano artifact

The `mistral5-nano/mxfp4-mxfp8` `.ninfer` artifact: identity, formats, object inventory, conversion
and binding. Model mathematics and the reference behaviour are in
[`mistral5-nano-model.md`](mistral5-nano-model.md) (cited as "spec"). The generic container, layout and format contracts are
[`artifact-container.md`](artifact-container.md), [`storage-layouts.md`](storage-layouts.md) and
[`tensor-formats.md`](tensor-formats.md).

## 1. Identity

| Field | Value |
|---|---|
| model id | `mistral5-nano` |
| weights id | `mxfp4-mxfp8` |
| source | `mistralai/NemoChonk-Nano-95B-A7B-Preview`, revision `8b1fcd46`, consolidated safetensors |
| converter | `tools/convert/mistral5_nano` |

The artifact holds the text model and its MTP head (spec Section 6), the identity's only drafter;
vision is not in scope.

## 2. Fixed target facts

D = 3072; 40 blocks (spec Section 0): GDP mixers in 32 blocks, sparse-MQA attention in blocks 3, 7,
12, 17, 22, 27, 32 and 36; dense FFNs in blocks 0, 1, 38 and 39; no FFN in blocks 2, 6, 11, 16, 21,
26, 31 and 35; a MoE FFN in the other 28 blocks. MoE ordinal `m` numbers the MoE blocks in block
order (`m = 0` is block 3, `m = 27` is block 37), and `m = 28` is the MTP head's MoE layer.
Vocabulary 262,144. 512 routed experts per MoE layer, top 10, latent width 768, expert
intermediate 4096. The MTP head is one layer: a sparse-MQA attention with its own indexer and a
MoE FFN with a shortcut router, without a wide residual; it shares the token embedding and the
output head.

Checkpoint tensors are named by sublayer index (spec Section 0); the converter maps them to blocks:
a dense FFN's tensors are under its own sublayer, every MoE tensor under its mixer's sublayer.

## 3. Numeric formats

| Format | Use |
|---|---|
| `FP8_E4M3FN_G32_UE8M0` / `row-group-scale-v1` | every MXFP8 matrix (Section 5) |
| `E2M1G32_UE8M0` / `moe-expert-tiles-ungated-v2` | the routed experts (Section 6) |
| `NVFP4` / `blockscale-k16-m128x4-v1` | the output head's copy, `mtp/draft_head` (Section 5) |
| `BF16`, `FP32` / `contiguous-le-v1` | everything else |

**`FP8_E4M3FN_G32_UE8M0`** (MXFP8). For a matrix `[N,K]`, `W[n,k] = decode_e4m3fn(c[n,k]) *
2^(s[n,floor(k/32)] - 127)` with UE8M0 scale bytes `s` in `[10,246]` (the A16 routes' exactness
range, `src/ops/linear/fp8/fp8_format.h`). K is a multiple of 256. Codes are finite E4M3FN words
(NaN codes 0x7f and 0xff are forbidden).

- Matrices with a stored `qscale_weight` (attention q/k/v/o, indexer `wq_b`, shared experts, dense
  FFNs, the MTP input projection): `s = 127 + log2(qscale)`, which the converter checks is an exact power of two equal to
  the ceil-power-of-two rule below; codes `c = e4m3_rne(clamp(W / 2^(s-127), +-448))` from the BF16
  weight.
- Matrices without one (GDP projections and the latent projections, S2's adoption): the same rule
  computed from the BF16 weight, `s = 127 + ceil(log2(amax / 448))` per 1x32 block, where `amax`
  is the block's largest magnitude. A block with `amax = 0` gets `s = 127` and zero codes.
- A scale outside `[10,246]` fails the conversion.

**`row-group-scale-v1`.** For logical `[N,K]`: codes `[N,K]` row-major in the first `N*K` bytes,
then the scale bytes `[N,K/32]` row-major from `align_up(N*K,256)`. Encoded size
`align_up(N*K,256) + N*K/32`; the gap is zero. This is `QType::FP8_E4M3FN_G32_UE8M0` with
`QuantLayout::RowGroupScale` in memory, bound without a copy.

**`E2M1G32_UE8M0`** (MXFP4). For a matrix `[N,K]`, `W[n,k] = decode_e2m1(c[n,k]) *
2^(s[n,floor(k/32)] - 127)` with scale bytes in `[2,252]` (no matrix multiplier). The checkpoint's
codes and scales are copied exactly.

**`NVFP4`** ([`tensor-formats.md`](tensor-formats.md), Section 3.3). `mtp/draft_head` is the only
NVFP4 object. Its words come from the BF16 output head by the two-level max-abs encoder
(`tools/convert/common/nvfp4_quantize.py`): divisor `d_w = 6 * 448 / amax` over the whole matrix,
per 16-element group the E4M3FN round-to-nearest-even scale `min(group_amax * d_w / 6, 448)`, and
each code a nearest E2M1 value to the FP32 evaluation of `(W * d_w) / scale` (either neighbour at
an exact midpoint). It is a lossy copy; Section 8
describes how the two heads work together.

**`moe-expert-tiles-ungated-v2`.** The logical shape `[E,H,I]` is `E` routed experts without a
gate: up `U` `[I,H]` and down `D` `[H,I]`. Record `e` is at `e * record_bytes`. It starts with the
up plane, a sequence of 2,176-byte chunks, each 32 rows by 128 consecutive K; the down plane follows,
column by column:

```text
up chunk   (r, q) at (r * H/128 + q) * 2176,                      r in [0, I/32), q in [0, H/128)
down plane        at (I/32) * (H/128) * 2176,                 (H/32) * (I/128) * 2176 bytes
record_bytes = align_up(((I/32) * (H/128) + (H/32) * (I/128)) * 2176, 256)
```

Local row `rho` of an up chunk is up row `32 r + rho`. Lane `L = 4 g + c` owns local rows
`rho_k = g + 8 k` (`k` in `[0,4)`) and K offsets `32 c + i`:

```text
byte 4 L + k                                          UE8M0 scale of row rho_k, K offsets
                                                      32 c .. 32 c + 31       (bytes [0,128))
byte 128 + 16 (32 j + L) + 4 k + b, j, b in [0,4)     codes of row rho_k at K offset 32 c + 8 j + 2 b
                                                      (low nibble) and the next K (high nibble)
```

Down row `128 R + g + 8 m` (`R` in `[0,H/128)`, `g` in `[0,8)`, `m` in `[0,16)`), offsets from the
down plane:

```text
byte (H/2) k + 64 R + 8 g + b, b in [0,8)             codes of column k in rows m = 2 b (low nibble)
                                                      and m = 2 b + 1 (high nibble)
byte (H/2) I + 512 (R * I/128 + q) + 16 (4 g + c) + m   UE8M0 scale of the row, K 128 q + 32 c .. + 31
```

The clamped ReLU² leaves most of an expert's intermediate values zero, and a whole column of codes is
skipped when its value is zero for every token.

This is the `Mxfp4G32` record of `include/ninfer/ops/moe_experts.h`; for Nano (H = 768, I = 4096) a
record has up and down planes of 1,671,168 bytes each, 3,342,336 bytes, the checkpoint's bytes rearranged.

## 4. Object order and frontend resources

1. `frontend/tekken.json`: the checkpoint's `tekken.json`, raw bytes;
2. `text/token_embedding`;
3. blocks `0..39` (Section 5);
4. `text/final_read/{logits,norm}`;
5. `text/output_head`;
6. the MTP head (Section 5, **MTP head**);
7. `text/routed_experts/records`.

## 5. Inventory

Shapes are `[out,in]` for matrices. Connection logits are the checkpoint's BF16 `[3]` vectors
widened exactly to FP32. Prefix `text/blocks/{b}/`.

**Every block.**

| Object | Shape | Format | Source (`layers.{sublayer}.`) |
|---|---|---|---|
| `mixer_read/logits` | `[3]` | FP32 | `attention_connection.reader.read_logit` |
| `mixer_read/norm` | `[3072]` | BF16 | `attention_norm.weight` |
| `mixer_write/write_logits` | `[3]` | FP32 | `attention_connection.writer.write_logit` |
| `mixer_write/retention_logits` | `[3]` | FP32 | `attention_connection.writer.discount.retention_logit` |

**GDP blocks.** `query_key_value` rows are `[q 3072 | k 9216 | v 4608]` (16,896), the head-major
channel order of spec Section 2.3, and `convolution` columns follow them: it is stored tap-major
(`[4,16896]`, tap `j` of channel `c` at element `16896 j + c`), the layout `causal_conv1d_silu`
reads, so the checkpoint's `[C,4]` kernels are concatenated and transposed; `gate_decay_beta` rows are
`[z 1536 | a 24 | b 72]` (1,632). The two projections are separate so that the convolution reads
its channels contiguously per token.

| Object | Shape | Format | Source (`layers.{s}.attention.`) |
|---|---|---|---|
| `gdp/query_key_value` | `[16896,3072]` | MXFP8 | `wq`, `wk`, `wv` |
| `gdp/gate_decay_beta` | `[1632,3072]` | MXFP8 | `wo_gate`, `w_decay`, `w_beta` |
| `gdp/convolution` | `[4,16896]` | BF16 | `q_conv1d`, `k_conv1d`, `v_conv1d` (transposed) |
| `gdp/a_log` | `[24]` | FP32 | `decay.A_log` (BF16, widened) |
| `gdp/dt_bias` | `[24]` | FP32 | `decay.dt_bias` (BF16, widened) |
| `gdp/output_norm` | `[1536]` | BF16 | `o_norm.weight` |
| `gdp/output` | `[3072,1536]` | MXFP8 | `wo` |

**Attention blocks.** `key_value` rows are `[k 256 | v 256]`; `indexer/key_weights` rows are
`[wk 128 | weights_proj 4]`.

| Object | Shape | Format | Source (`layers.{s}.attention.`) |
|---|---|---|---|
| `attention/query` | `[4096,3072]` | MXFP8 | `wq` |
| `attention/key_value` | `[512,3072]` | MXFP8 | `wk`, `wv` |
| `attention/output` | `[3072,4096]` | MXFP8 | `wo` |
| `indexer/query_norm` | `[3072]` | BF16 | `indexer.q_input_norm.weight` |
| `indexer/query_norm_bias` | `[3072]` | BF16 | `indexer.q_input_norm.bias` |
| `indexer/query` | `[512,3072]` | MXFP8 | `indexer.wq_b` |
| `indexer/key_weights` | `[132,3072]` | BF16 | `indexer.wk`, `indexer.weights_proj` |
| `indexer/key_norm` | `[128]` | BF16 | `indexer.k_norm.weight` |
| `indexer/key_norm_bias` | `[128]` | BF16 | `indexer.k_norm.bias` |

**Blocks with an FFN** (the read and write around it).

| Object | Shape | Format | Source |
|---|---|---|---|
| `ffn_read/logits` | `[3]` | FP32 | `ffn_connection.reader.read_logit` |
| `ffn_read/norm` | `[3072]` | BF16 | `ffn_norm.weight` |
| `ffn_write/write_logits` | `[3]` | FP32 | `ffn_connection.writer.write_logit` |
| `ffn_write/retention_logits` | `[3]` | FP32 | `ffn_connection.writer.discount.retention_logit` |

**Dense-FFN blocks.**

| Object | Shape | Format | Source |
|---|---|---|---|
| `ffn/up` | `[12288,3072]` | MXFP8 | `ffn.ffn.w1` |
| `ffn/down` | `[3072,12288]` | MXFP8 | `ffn.ffn.w2` |

**MoE blocks.**

| Object | Shape | Format | Source |
|---|---|---|---|
| `moe/shortcut_read/logits` | `[3]` | FP32 | `shortcut_moe_reader.read_logit` |
| `moe/shortcut_read/norm` | `[3072]` | BF16 | `shortcut_moe_pre_norm.weight` |
| `moe/router` | `[512,3072]` | BF16 | `gate.weight` |
| `moe/router_bias` | `[512]` | FP32 | `router_biases` |
| `moe/latent_down` | `[768,3072]` | MXFP8 | `routed_expert_down_proj` |
| `moe/latent_norm` | `[768]` | BF16 | `routed_expert_norm.weight` |
| `moe/latent_up` | `[3072,768]` | MXFP8 | `routed_expert_up_proj` |
| `moe/shared_up` | `[4096,3072]` | MXFP8 | `shared_experts.w1` |
| `moe/shared_down` | `[3072,4096]` | MXFP8 | `shared_experts.w2` |

**Head.**

| Object | Shape | Format | Source |
|---|---|---|---|
| `text/token_embedding` | `[262144,3072]` | BF16 | `tok_embeddings.weight` |
| `text/final_read/logits` | `[3]` | FP32 | `wide_residual_readout.read_logit` |
| `text/final_read/norm` | `[3072]` | BF16 | `norm.weight` |
| `text/output_head` | `[262144,3072]` | BF16 | `output.weight` |

**MTP head.** Prefix `mtp/`. `input/projection` takes `[embedding half 3072 | hidden half 3072]`
columns, the checkpoint's order (spec Section 6). The attention and indexer objects have the
attention blocks' shapes, formats and row orders, from `mtp_layers.0.attention.`; the MoE objects
have the MoE blocks' (without the shortcut read's logits), from `mtp_layers.0.`; its routed experts
are records of MoE ordinal 28 (Section 6).

| Object | Shape | Format | Source |
|---|---|---|---|
| `input/embedding_norm` | `[3072]` | BF16 | `mtp_norm_e.weight` |
| `input/hidden_norm` | `[3072]` | BF16 | `mtp_norm_h.weight` |
| `input/projection` | `[3072,6144]` | MXFP8 | `mtp_linear` |
| `attention_norm` | `[3072]` | BF16 | `mtp_layers.0.attention_norm.weight` |
| `attention/{query,key_value,output}`, `indexer/*` | as attention blocks | | `mtp_layers.0.attention.` |
| `ffn_norm` | `[3072]` | BF16 | `mtp_layers.0.ffn_norm.weight` |
| `moe/shortcut_norm` | `[3072]` | BF16 | `mtp_layers.0.shortcut_moe_pre_norm.weight` |
| `moe/{router,router_bias,latent_down,latent_norm,latent_up,shared_up,shared_down}` | as MoE blocks | | `mtp_layers.0.` |
| `output_norm` | `[3072]` | BF16 | `mtp_norm.weight` |
| `draft_head` | `[262144,3072]` | NVFP4 | `output.weight` (Section 3) |

## 6. Routed experts

| Object | Shape | Format |
|---|---|---|
| `text/routed_experts/records` | `[14848,768,4096]` | `E2M1G32_UE8M0` / `moe-expert-tiles-ungated-v2` |

Record `512 m + e` is expert `e` of MoE ordinal `m` (ordinal 28 under `mtp_layers.0.`): up from `experts.{e}.w1.{weight,weight_scale}`,
down from `experts.{e}.w2.{weight,weight_scale}` (spec Section 5.3: byte `j` of a row holds K
`2j` in its low nibble). There are no matrix multipliers; `moe_experts`' `matrix_scales` input is
all ones, which the binder supplies.

## 7. Conversion and validation

```bash
python3.11 -m tools.convert.mistral5_nano.convert \
  --model /srv/bulk/ai-models/mistral5/NemoChonk-Nano-95B-A7B-Preview \
  --out /srv/bulk/ai-models/mistral5/mistral5-nano-mxfp4-mxfp8.ninfer
```

The output must not exist. The converter re-reads the artifact and validates every object against
its sources: exact words for BF16, FP32 and expert records (decoded back to the checkpoint's code
and scale bytes), for MXFP8 the stored scale rule and every code against an independent
re-encode, and for the NVFP4 draft head the divisor, every scale word and the nearest-code property
of every code (Section 3).

## 8. Binding

The binder (`src/targets/mistral5_nano/impl/load/binder.{h,cpp}`) binds every object of Sections 4
to 6 by name, format, layout and shape and rejects another identity and any missing, extra or
mismatched object. The token embedding and `text/output_head` are bound in device-mapped pinned host
memory (1.5 GiB each), every other dense object in device memory. The routed
records are not materialized by the binder: the Program reads each record once into its placement.

**The output head.** A sampled or verified column takes its logits from the NVFP4 copy
`mtp/draft_head`; `ops::rescore_logits` then replaces the at most 64 largest of them, chosen among
the tokens the column's eligibility mask allows, by the BF16 head's, reading only those rows of
`text/output_head` over PCIe. When a round reports log probabilities, which describe the unmasked
distribution, for a masked row, the 64 best of all tokens are replaced as well. Because the exact
part depends on the mask, a lane retains the head's input for its last token, not its logits. Greedy
draft steps use the NVFP4 logits alone, and teacher-forced scoring (`Program::score`) uses the BF16
head alone.

Against the BF16 head on the same hidden states, over 81,915 positions of recorded agent sessions,
no column changes its most probable token (the NVFP4 copy alone changes 4.9% of them). The total
variation between the two distributions at temperature 1 averages 0.04% where Nano generated the
text and 0.8% over all of it, tool outputs included; what remains is the error of the tokens outside
the 64, which enter only the normalizer. Under the p-less rule, over 8,192 generated positions, the
candidate set never contained a token outside the 64 and differed from the BF16 head's in 3.
