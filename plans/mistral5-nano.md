# Mistral 5 Nano target plan (2026-12-18)

Bring-up plan for `mistralai/NemoChonk-Nano-95B-A7B-Preview` ("Mistral 5 Nano", released
2026-12-17, Hugging Face revision `8b1fcd46`) on one RTX 5090. The model's mathematics is in
[`mistral5-nano/reference-spec.md`](mistral5-nano/reference-spec.md), the oracle definition this
plan builds on; this file holds the decisions, budgets and stages. It is a temporary plan: an
artifact contract and a model document replace it as stages land.

## 0. Status

S0 (2026-12-18): reference semantics settled (spec Sections 6.1 and 9), upstream NInfer and
other engines surveyed (Sections 2, 3.1, 4.1). The checkpoint is in
`/srv/bulk/ai-models/mistral5/NemoChonk-Nano-95B-A7B-Preview`, every shard and `tekken.json`
matching the revision's published SHA-256. Revision
`8b1fcd46` is the newest; every commit after the weights' upload (`9cd610c3`) changes only the
model card. S1 (2026-12-18): the reference harness `tools/reference/mistral5_nano/` agrees with
llama.cpp within llama.cpp's own numerical noise (Section 9.1). S2 (2026-12-18): formats settled
(Section 9.2). S3 (in progress): Op status in Section 9.3. S5: the artifact and converter exist
(2026-12-19). M1 (2026-12-19): an eager single-sequence forward pass over the artifact matches
the S1 panels (Section 9.4); DSA sparse attention replaces its dense attention and lifts the
2048-position bound (Section 9.5); its chunked-prefill and long-context retrieval gates of S6
pass on the eager forward (Section 9.6). Engine registration (Section 7.1, 2026-12-19): the
identity is registered and served through the CLI and server with 1-12 lanes, retention, RAM/SSD
tiers and live suspension. S7 (2026-12-19): the MTP drafter runs through the Engine, fixed or
adaptive K0-3, and drafts what the harness drafts (Section 9.7). S8 (in progress): C1 greedy decode
211 tok/s with adaptive MTP and the NVFP4 draft head, 151 without drafting (Section 9.8). S9: native
prompt rendering, JSON responses and tool calls are done (Section 7). KV-extent lending is done
(Section 6.2, 2026-12-19): idle KV pages hold expert copies, so a 1M-token pool no longer slows
C1 decode.
Settled so far:

- MTP execution is supported for this identity (user decision, 2026-12-18; Section 8).
- Routed experts stay in their native MXFP4 format; nothing in the expert bank is re-quantized
  (Section 4).
- The MTP shortcut reads `x0`, the spec's reading: it drafts 2.69 tokens per round against 2.55
  for the aliased `r1` (Section 9.1).
- GDP and latent projections are stored MXFP8; the sparse-MQA KV stays FP8-G128 (Section 9.2).

## 1. Model facts

From `params.json`, the tensor headers and the reference code (spec Sections 0–6):

| Fact | Value |
|---|---:|
| parameters | 95.2B total, 6.7B active; 63.3 GB checkpoint |
| hidden width | 3072 |
| blocks | 40 (72 Megatron sublayers): 32 GDP mixers, 8 sparse MQA mixers, 28 MoE FFNs, 4 dense FFNs |
| residual | three BF16 streams, sigmoid-gated reads (each followed by RMSNorm) and retention-discounted writes |
| GDP mixer | gated DeltaProduct, 24 heads, dk 128, dv 64, 3 Householder updates per token, FP32 state [24,64,128], conv 4 + SiLU, gate-then-norm output |
| sparse MQA | 16 query heads, 1 KV head, width 256, no RoPE, scale 1/16; trained with an FP8 KV cache (per-128 power-of-two scales) |
| indexer | DSA lightning indexer, 4 heads x 128, per-token ReLU scores weighted by `weights_proj`, top 2048 (dense below 2048 tokens), FP8 q/k; every attention block owns one |
| MoE | 512 routed experts, top 10, sigmoid scores with a score-space selection bias, renormalized, x3.16; one shared expert |
| expert shape | latent MoE: 3072 -> 768 down projection, experts 768 -> 4096 -> 768 with `relu(16 tanh(h/16))^2` (no gate), RMSNorm, 768 -> 3072 up projection |
| shortcut MoE | router and routed experts read the **block-start** streams, before the mixer; the shared expert reads the post-mixer streams |
| vocabulary | 262,144 (Tekken tokenizer `tekken.json`, "n4-v6"), untied head computed in FP32 |
| context | 1,048,576 tokens |
| MTP | one shared MoE layer with sparse MQA (BF16 KV), applied three times; 512 MXFP4 experts of its own |
| Vision | 30-layer Pixtral-style tower, 3.3 GB BF16 |
| recommended sampling | temperature 1.0, top_p 1.0, min_p 0.005; `reasoning_effort` low/high/max |
| license | Mistral 5 Ecosystem Open-Weight License (MIT-derived; separate agreement above $1B revenue or for model-as-a-service businesses) |

The checkpoint stores MoE tensors under their mixer's sublayer index (`layers.5` holds attention
block 3 and its MoE; `layers.6` does not exist). The converter maps by block (spec Section 0).

## 2. Reference implementations

Mistral's vLLM fork `mistral/Mistral5-NemoChonk-Preview` (`vllm/models/mistral/mistral_large5/`)
defines the served function. Its fast paths target SM90/SM100 (FlashMLA, CuTe-DSL, DeepGEMM);
SM120 runs only through its Hopper path (W4A16 experts, Triton sparse MQA), and it needs the whole
model in device memory, so it cannot run on the 5090 without CPU offload. S1 builds an independent
PyTorch harness from the spec.

llama.cpp merged Nano support on 2026-12-17/18 (ggml-org/llama.cpp #35028: text, DSA, vision;
#35052: built-in MTP, `--spec-type draft-mtp`). Its converter (`conversion/nemochonk.py`) and graph
(`src/models/nemochonk.cpp`) independently confirm the spec's wide-residual constants, head-major
GDP channel order, GDP as three GDN substeps, gate-then-norm output, score-space router bias, the
16 tanh clamp, the per-head indexer ReLU and the MTP chaining. It runs here with expert offload and
mmap, so it is S1's local golden: a GGUF that keeps the dense weights BF16 and the experts MXFP4
gives oracle B (BF16 linears) logits on this machine. Differences to account for: llama.cpp keeps
the residual streams in FP32 and requantizes MXFP8-served linears only when asked (Q8_0). A golden
run of the fork itself (rented H100/H200) remains the only check of oracle A, the MXFP8 function.

### 2.1 Published numbers on a 5090 (2026-12-18, self-reported, unverified)

| Engine | Setup | C1 decode |
|---|---|---:|
| FLARE (`JMNI-Labs/NemoChonk-Nano-95B-A7B-FLARE`, NVIDIA hyperflare) | 16.9 GiB VRAM hot-expert pool, 44.6 GiB RAM pool (120 GiB host), learned prefetch predictor, FP8 KV, NVFP4 draft head | 165–173 tok/s (512K KV), 147 (1M) |
| Logestix (C++/CUDA) | 46% of experts in VRAM slots, one cache-friendly prompt | 133 tok/s |

FLARE's expert-offload code is not in the public hyperflare repository. These are the numbers to
beat, as Qwen4's goals were set against published 5090 numbers.

## 3. Architecture

Nano shares none of the Qwen families' layer mathematics, so it gets its own runtime, laid out
like Qwen4: a family runtime `src/targets/mistral5` (Program, State, Forward, `EngineProgram`)
compiled at the leaf's geometry, and a leaf `src/targets/mistral5_nano` (identity, registry
entry, binder, `LoadedModel`, geometry, compiled placement prior). Mistral 5 Flash shares the
architecture but is not in scope; the split follows the existing ownership table, not a
hypothetical second leaf.

What carries over unchanged: the Engine and `ConcurrentExecutor`, the paged KV pool and its
retention, RAM and SSD continuation tiers, speculative chain verification and accept/commit,
p-less block verification, the shared adaptive picker (`src/runtime/generation/adaptive_draft.h`),
`HostPinnedArena`, and the serving layers.

What moves: the routed-expert residency (host store, expert directory, slot cache, movement,
route profile; about 9K lines in `src/targets/qwen4/impl/runtime/expert_*`) belongs to the
Qwen4 family today. Nano needs the same machinery, so it is extracted into a shared module (S4)
rather than included across families or copied. Its geometry constants (`kLayers`,
`kMoeExperts`) become template or leaf parameters; 512 experts at top 10 already match
Flash-Next.

### 3.1 Op decisions

| Area | Existing Op | Nano requirement | Decision |
|---|---|---|---|
| routed experts | `moe_experts`, NVFP4/F3 records, SwiGLU, H 2560/2048 | MXFP4 records, no gate, clamped ReLU², H 768 I 4096, weights after GEMM2 | add codec `Mxfp4G32` (E2M1, UE8M0 per 32) and a non-GLU activation profile; register the geometry; A8 prefill on the mixed E2M1 x E4M3 block-scaled MMA (Section 4.1) |
| routing | `moe_route`: softmax top-k, shared-gate row | sigmoid, score-space bias for selection only, renormalize, x3.16, no shared gate | add a routing rule to the Op; upstream master `topk_sigmoid_route` (`include/ninfer/ops/moe.h`) has exactly these semantics and is the reference |
| latent path | `linear`, `rmsnorm` | 3072 -> 768, RMSNorm 768, 768 -> 3072, BF16 | register shapes; candidate for fusion into the expert Op later |
| MXFP8 linears | FP8 row-scaled (`FP8_E4M3FN_ROW_BF16S`) | E4M3 with UE8M0 per 1x32 along K, dynamic per-32 activation quantization | new tensor format `FP8_E4M3FN_G32_UE8M0` and linear route: A8 on `kind::mxf8f6f4.block_scale` with both per-32 scale bytes fed to the MMA (no epilogue rescale), A16 dequantization for decode widths; the per-32 scales cannot be folded into row scales exactly. Upstream's MXFP8 linears (master `src/ops/linear/kernels/mxfp8/`, architecture-v2 `src/ops/shared/sm12x/linear/mxfp8/`) are the kernel reference, and its activation quantizer (`src/ops/common/quant/fp8.cuh`) computes Nano's `2^ceil(log2(amax/448))` rule bit for bit |
| GDP recurrence | `gated_delta_net` (dk = dv = 128, GQA) | dv 64, three rank-1 updates per token, decay once, read once | new decode Op `gated_delta_product`; prefill uses the chunked GDN over the interleaved 3T sequence (the reference's own method), which needs dv 64 support; upstream architecture-v2's chunked recurrence already splits value rows into DV=32/64 stripes and is the reference for that |
| GDP output | `gated_rmsnorm` (norm, then gate) | gate, then RMSNorm over groups of 64 | add the gate-then-norm order |
| GDP input | `gdn_input_proj` with convolution, `causal_conv1d_silu` | `[16896+1536,3072]` BF16 projection, conv over 16896 channels | register the shape; fuse as Flash-Next's FP8 GDN projection does |
| residual | `hyper_connection` (Qwen4 HC: rank-projected mixing) | three-stream sigmoid read + RMSNorm, per-stream retention write | new small Op pair, fused with RMSNorm and the MXFP8 activation quantization where the next linear is MXFP8; upstream master `weighted_sum_rmsnorm` matches the read except Nano's BF16 rounding of the mix before the norm |
| sparse attention | `qsa` (2 KV heads, RoPE, indexer scores blocks of 4 tokens) | 1 KV head, no RoPE, per-token indexer with learned head weights and LayerNorm, FP8 KV and indexer keys | `qsa_selected_attention` is selection-agnostic (it attends over a listed slot set): generalize it to one KV head (group 16) and an FP8-G128 KV format. The QSA indexer (pooled 4-token blocks, MRoPE) does not fit; add `dsa_state_append` and a per-token `dsa_index_select` designed after upstream architecture-v2's `sparse_block_indexer` (scores streamed into an L2-resident slab, radix top-k, tree merge; its fast paths do not cover 4 heads at top 2048). K/V and indexer keys use upstream master's FP8 G128 UE8M0 KV codec (`src/ops/kv_cache/kernels/fp8.cuh`), which yields the trained values with one-byte scales |
| head | BF16/FP8 projection with FP32 accumulation | FP32 head | BF16 weights with FP32 accumulation over the BF16-rounded hidden; S2 measures the difference against the FP32 head |

## 4. Numeric formats

The checkpoint fixes most of this; quantization choices exist only where the reference serves
BF16.

| Tensor class | Format | Basis |
|---|---|---|
| routed experts (main and MTP) | MXFP4 record, exact repack of the checkpoint bytes | trained with MXFP4 fake-quant; conversion to NVFP4 is inexact (sampled w1 scale exponents span 2^-63..2^-5, about 2% of blocks outside one tensor's E4M3 window) |
| attention q/k/v/o, indexer `wq_b`, shared experts, dense FFNs, `mtp_linear` and MTP attention/shared expert | `FP8_E4M3FN_G32_UE8M0`, quantized from the BF16 master weights with the stored power-of-two scales (round to nearest even) | the reference serves exactly this (MXFP8 W8A8) and Mistral states MXFP8 training; the BF16 values are not on the FP8 grid (6% exact), so this is the served function, not a lossless copy |
| GDP projections (`wq`, `wk`, `wv`, `wo_gate`, `w_decay`, `w_beta`, `wo`), latent down/up | `FP8_E4M3FN_G32_UE8M0`, quantized from BF16 by the served linears' own ceil-power-of-two rule | served BF16 by the reference; S2 adopted MXFP8 (Section 9.2): NLL +0.0026 +- 0.0015, 1.90 GiB freed |
| router, indexer `wk`/`weights_proj` | BF16 | served BF16; small |
| output head | BF16, FP32 accumulation; never quantized for verification | served in FP32; quantizing it broke tool-call JSON (fork issue #20) |
| token embedding | BF16, mapped host memory | as Qwen4 |
| sparse-MQA KV | FP8 with power-of-two scale per 128 values, the trained format, stored with one-byte UE8M0 scales (about 5,160 B per token with indexer keys; the reference stores FP32 scales, 5,280 B) | NVFP4 KV (3,360 B per token), the product default elsewhere, was rejected in S2 (Section 9.2): the largest NLL cost measured, +0.0036 +- 0.0015, for 0.45 GiB at 256K |
| MTP KV | BF16, as the reference | 1,156 B per token |

Expert activations: the reference uses MXFP8 activations on SM100 and BF16 on SM90. Decode and
verification use the A16 profile (MXFP4 code x 2^e is exact in BF16; the scale is applied as an
exponent add, since an FP16 conversion cannot hold scales down to 2^-63); prefill may use A8
through `kind::mxf8f6f4` with both scale vectors UE8M0.

MXFP8 linear activations: A8 (dynamic per-32 MXFP8, the served function) and A16 (BF16
activations against dequantized MXFP8 weights) are both qualified; S2 measured A16 closer to the
BF16 model than the served A8 function is (Section 9.2), so each route chooses by speed alone.

### 4.1 Block-scaled FP8 MMA rate

A throughput probe on this RTX 5090 (CUDA 13.1, `sm_120a`, 2026-12-18; m16n8k32, FP32
accumulation, 340 x 256 threads, eight independent accumulators) measured:

| Instruction | TFLOP/s |
|---|---:|
| BF16 `m16n8k16` (control) | 221 |
| plain `kind::f8f6f4` E4M3 x E4M3 | 443 |
| `kind::mxf8f6f4.block_scale.scale_vec::1X` E4M3 x E4M3, unit UE8M0 scales | 883 |
| the same, E2M1 x E4M3 (MXFP4 weights, FP8 activations) | 883 |

So the block-scaled form runs at twice the plain form's rate, which is upstream's finding
(`docs/designs/inkling2-new-ops-rtx5090.md`, 838 TFLOP/s; upstream commit `909fb087` adopted the
unit-scale form), and the mixed MXFP4 x MXFP8 form Nano's expert prefill needs assembles and runs
at the same rate. Every Nano A8 route uses the block-scaled form. The existing FP8 A8 routes still
use the plain form (`src/ops/common/mma.cuh`, `mma_fp8_e4m3`); switching them is a separate change
outside this plan.

The quantization study (S2, results in Section 9.2) covered: MXFP8 (round to nearest from BF16 with
per-32 power-of-two scales, the served linears' own rule) for the GDP and latent projections
(3.67 -> 1.89 GiB for GDP), NVFP4 against FP8 KV, and the activation profile of the MXFP8 linears.
Each saved GiB holds about 320 more expert records in VRAM, so S2 weighs KL against the measured
hit-rate gain, not against bytes alone. Evidence so far: on B200, MXFP8 GDP and latent
projections cost NLL +0.008 and gave +12% batch-1 decode on SM120 (fork issue #20); SGLang
measured equal GSM8K with FP8 and BF16 KV (#59290), which says nothing about NVFP4.

The target head stays BF16 with FP32 accumulation: quantizing it tripled the NLL cost and broke
tool-call JSON (fork issue #20). Rounding its input hidden state to BF16 costs KL 3e-6 against
the reference's FP32 head (S2), so the head reads the BF16 hidden.

## 5. VRAM budget (estimate): C4, 256K shared context, FP8 KV, MTP on

| Item | GiB |
|---|---:|
| CUDA context and driver [est] | 0.60 |
| GDP projections, MXFP8 | 1.89 |
| attention and indexer, MXFP8 | 0.22 |
| shared experts and dense FFNs, MXFP8 | 0.97 |
| latent projections (MXFP8) and router (BF16) | 0.21 |
| output head, BF16 | 1.50 |
| MTP dense weights | 0.08 |
| sparse-MQA KV, 256K x 5,280 B | 1.29 |
| MTP KV, 256K x 1,156 B | 0.28 |
| 4 lanes: GDP state and convolution 28.4 MB each, verification snapshots [est] | 0.50 |
| workspace [est] | 1.60 |
| CUDA graphs [est] | 0.35 |
| **allocated before experts** | **9.49** |
| **expert slots (fixed and flex)** | **22.35** |
| **total** | **31.84** |

22.35 GiB holds about 7,180 of the 14,848 records (48%: 28 x 512 main plus 512 MTP, 3,342,336 B
each, 46.2 GiB in all), including the about 610 records that MXFP8 GDP and latent projections
free (S2); an NVFP4 draft head (Section 8) costs 0.42 GiB, about 135 records.
Every value marked [est] is replaced by S8's measured layout, as on Qwen4 (§9.15 there).

## 6. Expert residency

The whole bank does not fit in VRAM, and this host cannot pin all of it in RAM either: 60 GiB
total, about 14 GiB used by other processes on 2026-12-18. Flash-Next without the helper pins
every record in host memory and caches copies in VRAM; that needs 46.2 GiB of pinned RAM here.
Nano therefore keeps **one durable copy per record**, the rule Flash-Next already applies in
helper mode:

- **Fixed VRAM slots** hold the hottest records by a compiled placement prior (decode and
  verification lookup counts from `--expert-route-profile` snapshots, as Qwen4's prior). The MTP
  bank is in this set by construction (every drafted token uses it): with its experts offloaded,
  llama.cpp's MTP on a W7800 lowered decode from 50 to 37–41 tok/s (HF discussion #49).
- **Pinned host tail** holds every other record once (about 26–30 GiB depending on the fixed/flex
  split), device-mapped, so a miss never waits for the host: `moe_experts` reads a non-resident
  record through its mapped address at PCIe rate (Flash-Next measured 52.9 GB/s on Gen5 x16;
  this 5090 reports a Gen5 x16 link).
- **Flex VRAM slots** cache tail records, filled by Flash-Next's admit/fill/commit Ops with its
  GCLOCK policy. Flash-Next's simulation shows recency dominates (93.9% hits at C1 with 40% of
  its bank cached), and its measured Gen5 hit rate was 98.7% at C1 and 85.1% at C4. llama.cpp's
  expert cache on Flash-Next found a decaying-frequency class policy 6–7% faster than SLRU and
  Belady at about half SLRU's misses (#31233); S8 replays Nano's route traces against GCLOCK, that
  policy and Belady before tuning.

**Shortcut-MoE lookahead.** Nano's router reads the block-start streams, so block b's ten experts
per token are exactly known before mixer b runs, and the routed result is needed only at block
b's FFN write. Admission and fills for block b can start at block start and overlap the mixer,
its write, the FFN read and the shared expert; the reference runs its routed experts on a side
stream for the same reason. Flash-Next has no such window (its fill overlaps only the resident
experts' compute). At C1 decode the window covers roughly one or two 3.3 MB fills per layer
[est], which is the expected miss count at Flash-Next-like hit rates. Routing for block b+1 is
not known before block b ends; any earlier prefetch would be speculative and is not planned.

Prefill keeps Flash-Next's split: from a few hundred tokens a chunk touches nearly every expert,
so non-resident records stream through a double-buffered window per layer, which the shortcut
lets start one mixer earlier.

Computing missed experts on the CPU (upstream's `src/comm/moe/local_offload.cpp` design) is not
planned: Flash-Next measured host RAM reads at about 51 GB/s with eight AVX-512 threads, below the
Gen5 link's 52.9 GB/s, and dropped the lever (`docs/maintainer/qwen3.8-flash-next-plan.md`,
"PCIe Gen5"); CPU reads would also compete with the mapped tail reads for the same host memory
bandwidth.

### 6.1 Two-tier residency (2026-12-19)

The user chose the full pinned tail (2026-12-19): VRAM and one pinned, device-mapped host pool
hold every record exactly once, so the file is read only at startup; running Nano needs the
other large RAM user on this host paused. Route traces of 1,064 greedy decode tokens (S1 code and
prose prompts) replayed against VRAM policies at about 7,000 VRAM records show why VRAM must be a
cache rather than a fixed placement: a fixed top-7,000 set by the S1 route counts misses 90-107
records per token, an LRU cache 4-14 once warm. With the host pool as the exclusive victim tier
(a record leaving VRAM moves into the host slot of the record that replaced it), the replay
needs 0.3-0.9 ms of PCIe transfer per token and no file reads.

`src/targets/mistral5/impl/runtime/expert_residency.h` implements that: VRAM is a recency cache
over the bank with 20 spare slots; at a decode-width call (at most 16 tokens) a routed host
record is copied into a spare slot on the copy stream while the block's mixer and shared expert
run, and moe_experts reads it there through its deferral; the least recently used VRAM record
the call does not route moves into the vacated host slot. Prefill leaves recency alone. At 4,096
tokens or more, it temporarily stages up to 20 host records with the most routes in the existing
spare slots, provided each record has more than one 64-token expert job. The other host records are
read in place. The forward pass enqueues the
router at block start and waits for the routed ids only after enqueuing the mixer and shared
expert, so the host's table work overlaps them. A host pool smaller than the remainder (used
while the tail cannot be pinned) drops its least recently used record for a file read.
Placement does not change any output bit: greedy output is identical at 1,842, 4,412 and 7,304
VRAM records, and the teacher-forced panel's hidden states equal M1's bit for bit.

Measured greedy decode (code prompt, 399 tokens, 7,304 VRAM records, host pool capped at 10 GiB
so 3,840 records still come from the file): 85.7 tok/s, from M1's 11; 15 promotions and 6 file
reads per token.

The routed ids (down) and the expert tables (up) travel on a control stream, so the copy
engine's 6-9 us latency per transfer never sits in the compute stream, which waits on events
only. A decode trace with the host pool capped at 10 GiB (prose prompt, 300 tokens) then shows
the compute stream busy 6.0 ms of a 9.9 ms token: 3.2 ms of the gaps are host stalls on the
capped pool's synchronous file reads (about five per token), 0.25 ms waits for the table upload
and 0.2 ms is the driver's logits read-back. The full pinned tail removes the file reads.

### 6.2 KV extents as copy slots (2026-12-19)

The automatic pool reserves every lane's whole context (a C4 server at 256K holds 6.2 GiB of DSA
pages), and the VRAM slots take only what the pool leaves, so a large configured context slowed
decode even while requests used a few thousand tokens of it. `impl/runtime/kv_extents.h` lends the
idle pages to the residency, as Flash-Next lends its QSA pages:

- **Extents of 408 pages (26,112 tokens).** A record (3,342,336 B) is exactly 204 pages of a DSA
  code plane (16,384 B per page) and 408 of the index-code plane (8,192 B), so an extent holds two
  records in each code plane and one in the index-code plane: five per DSA layer, 98.2% of the
  layer's bytes, 40 per extent without the MTP head's planes and 45 with them. Flash-Next's
  256-page extent would hold one per code plane and waste 20%.
- **Copies, not durable homes.** A copy slot holds a copy of a host-pool record, which keeps its
  host slot. Taking an extent back therefore only drops copies: no device-to-host transfer, so a
  lane that takes back 16 extents does not first evict 2.4 GB to the host. With the full pinned
  tail every record outside VRAM has a host slot anyway; with a capped pool, a host record dropped
  for a file read takes its copy with it.
- **One recency order.** VRAM and copy slots form one LRU. A decode-width promotion fills a free
  copy slot (highest first, since the pool takes the lowest extents back first); otherwise it
  replaces the least recently used record the call does not route, overwriting its copy slot in
  place or, for a VRAM record, taking a spare and evicting that record to the host as before.
  Prefill reads copies where they exist and stages only in the spare VRAM slots. Startup warms the
  copy slots with the next-ranked host records, the hottest in the highest extent.
- **Ordering.** Lane operations take extents back (lowest first, until the pool has the pages the
  lane maps) before State::open or a growing resize, and lend fully free extents back (highest
  first, keeping one spare extent of free pages) after close or a shrinking resize. Taking an
  extent back makes the compute stream wait for the latest promotion, so no copy into the extent
  lands after its KV writes; readers of a dropped copy precede them on the compute stream. A
  returned slot is written only by a later promotion, after the host's wait on that call's routed
  ids, which follows the tier-copy fences and unmap on the compute stream. The DSA Ops read no slot
  before writing it (the indexer scores only each query's appended prefix and attention reads only
  selected slots), so pages taken back need no zeroing.
- **Idle eviction.** The flex demand is the routable records outside the VRAM placement in whole
  extents, capped at the region; it exceeds any pool that fits, so with a RAM tier the Engine
  expires idle retention (except the most recent lane) after `--kv-idle-timeout`, as on
  Flash-Next.

Checks: `ninfer_mistral5_nano_program_real_test` gains `lend` on a six-extent pool: a short lane
takes back extent 0, a lane over a whole lane's capacity maps pages that held copies, both close
and the extents return, then a third lane decodes; each continuation equals the solo reference
bitwise, and copy slots serve routed records. With the borrow's copy drop removed, three of its
checks fail. The 13 Nano Engine tests (retention, RAM, SSD and live tiers, MTP, tools) pass.

C1 greedy decode, 512 tokens of a code-and-prose answer at reasoning effort low, full pinned tail,
RTX 5090 (one run each):

| configuration | before | after |
|---|---:|---:|
| `--max-context 4096`, `--spec none` | 150.9 | 151.2 |
| `--max-context 262144 --kv-capacity 1048576`, `--spec none` | 137.0 | 153.3 |
| `--max-context 4096`, adaptive MTP | 209.7 | 209.3 |
| `--max-context 262144 --kv-capacity 1048576`, adaptive MTP | 161.4 | 218.6 |

The 1M-token pool (40 extents, 1,600 or 1,800 copy slots) cost 9% of decode speed without drafting
and 23% with it, because verification rounds route more records outside VRAM; lending recovers
all of it, and with the request holding one extent the copies give slightly more cache than the
4,096-token configuration's VRAM slots alone.

## 7. Frontend and serving

The Qwen3.6 frontend does not apply. Nano needs its own, specified in spec Section 9 from
`mistral_common` 2.0.0rc1 (the fork's pin) and the checkpoint's `tekken.json`: the Tekken `v15`
tokenizer (1,000 special ids, then BPE ranks), the control-token prompt layout (`[SYSTEM_PROMPT]`,
`[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]` carrying `reasoning_effort` low/high/max, `[INST]`,
`[THINK]`, `[TOOL_CALLS]…[ARGS]`, `[TOOL_RESULTS]`), and one parser state machine for reasoning and
tool calls. Goldens come from `mistral_common`'s encoder. Serving maps OpenAI and Anthropic
requests onto it, with the external-contract schema tests that implies.

Two reference behaviours matter for the Engine:

- **Prefix reuse.** `[MODEL_SETTINGS]` precedes the first user turn, so changing
  `reasoning_effort` changes the prompt from there on. And the reference re-serializes tool-call
  arguments from parsed JSON when it renders history, so a later turn need not reproduce the
  tokens the model generated, which defeats exact-prefix KV reuse in agent loops. The frontend
  renders an assistant turn it produced from its committed token IDs, not from the re-dumped JSON,
  so retained lanes keep matching.
- **Reasoning effort.** `mistral_common`'s settings builder defaults to `high` (spec Section 9),
  as the model card says; the fork README's "defaults to `low`" describes its server, not the
  format. `high` can spend tens of thousands of tokens reasoning (HF discussion #49), so the
  existing reasoning-token budget applies unchanged.
- **Constrained decoding.** S9 matches the reference for tools and JSON responses, as selected
  in review. Use the optional Tekken thinking block and the tool or JSON answer grammar. Keep
  plain text free of the structured-output grammar.

### S9 implementation handoff

- The native prompt renderer and four reference goldens are on the branch in `f945cd066`.
  They cover tool declarations, reordered parallel results, JSON object settings and JSON schema
  settings. The real Tekken frontend fixture passed.
- JSON responses are done. The Tekken grammar compiler is built with the `[THINK]`/`[/THINK]`
  IDs: every special token gets a vocabulary entry led by byte 0xFF, which no UTF-8 rule can
  match, so specials are reachable only through token transitions (XGrammar rejects empty entries
  even on a token transition). A response grammar is mistral-common's
  `think? SAFE_WS? %json{schema}`: an optional `[THINK]` block of at least one non-special token,
  up to eight whitespace characters, then the value. `json_object` and a non-strict schema
  (OpenAI's default) enforce a JSON object or array; the schema is always in `[MODEL_SETTINGS]`.
  EBNF grammars are rejected. Constrained content is published byte-exact, so the whitespace gap
  stays in the content, as Qwen's framing newlines do. Evidence: the frontend regression covers
  masks for optional thinking, the forced close, specials inside JSON strings, non-strict arrays
  and a committed `[THINK]…[/THINK] {json}</s>` publication; real CLI runs (adaptive MTP) gave
  `{"value":56}` after natural thinking, `{"value":2}` after an 8-token cap forced `[/THINK]`,
  and `{"primes":[2,3,5]}` for `--json-object`.
- Tool calls are done. The Tekken compiler also takes the `[TOOL_CALLS]`/`[ARGS]` IDs; a tool
  grammar is mistral-common's `think? (content | content? fcall+)` with
  `fcall = [TOOL_CALLS] SAFE_WS? name [ARGS] SAFE_WS? %json SAFE_WS?` as one structural tag
  (`or`/`plus` over token, const-string and JSON-schema elements). Policy follows the reference:
  only a `strict` tool's schema is enforced (relaxed as for Qwen, properties in any order);
  others take any JSON object. Parallel calls are always allowed; single-call requests and
  forced tool choices are S12 (Section 7.2). The output session frames calls by ID: `[TOOL_CALLS]` ends reasoning or text and opens a
  call whose bytes are never published; `ToolPublication` decodes each call from the round's
  tokens and completes the last one only at EOS. Without declared tools the two tokens are
  ordinary specials. Evidence: frontend regression (parallel calls with reasoning and text, an
  interrupted call, masks for call names, strict and non-strict arguments);
  `ninfer_mistral5_nano_tool_calls_real_test` (greedy `get_weather{"city": "Paris"}` identical
  with K0 and fixed K3, 63 drafted / 31 accepted, and the follow-up turn answers from the
  result); a live server returned parallel calls on Chat (plain and streamed), a `tool_use`
  block on Anthropic Messages and a `function_call` item on Responses, and answered a streamed
  follow-up with reordered results.
- Forced tool choice is S12 (Section 7.2).

### 7.2 Forced tool choice (S12, implemented 2026-12-19; real-model checks pending)

User decision (2026-12-19): enforce a forced tool call for every target, not only Nano. Before
S12 no protocol enforced one: Chat Completions and Anthropic ran `required`/`any` as `auto` and
narrowed the prompt's tools for a named choice, and Responses rejected both; every tool grammar
admitted a text-only answer.

The reference (mistral-common's grammar factory) forces calls by grammar alone: `required` and
`any` give `think? content? fcall+`; a named choice narrows a local copy of the tools for the
grammar only, while the prompt encoder still sees every tool; `none` gives `think? content`. vLLM
likewise forces tool choice with constrained decoding.

Design:

- **Engine interface.** `ninfer::ToolChoice` (`Auto`, `Required`, `Named` with
  `function_name`) is a `PromptOptions` field in `include/ninfer/types.h`; `none` stays "no
  tools". Invalid choices are typed `invalid_tool_schema` errors (no tools, an undeclared or
  empty name, a name on a non-named choice, no generation prompt); tools with a JSON response
  stay `invalid_output_constraint`.
- **A named choice narrows the grammar, not the prompt.** Serving passes every tool and the
  choice; the compiler validates every declaration and compiles only the named one. This
  matches the reference and OpenAI's documentation and keeps the rendered prompt, and so the KV
  prefix an agent reuses across turns, independent of the choice.
- **One compiler, two dialects.** All four targets build their tool grammar in the shared
  `TokenGrammarCompiler`; the frontend passes the choice on every compile, recovery splices
  included. Mistral (ID framing): the reference's `think? content? fcall+`. Qwen (text framing):
  reasoning stays free and keeps excluding `<tool_call`; after the reasoning close the answer is
  one or more `<tool_call>` blocks, each after up to two whitespace characters (the close's LFs
  before the first; Qwen3.6 templates put one LF between calls and Qwen4 none), then up to four.
  A reasoning close forced by `thinking_token_budget` leads straight into a call; EOS is allowed
  only after a complete call.
- **Serving.** Chat Completions and Anthropic pass the choice through; Responses accepts
  `required` and `{"type":"function","name":...}`, echoes the choice, and still rejects hosted,
  MCP, custom and `allowed_tools` choices (`tool_choice_not_supported`). The schema tests and
  `docs/serving.md` change together, since these are external contracts.
- **Interrupted calls.** A forced call cut off by the output limit publishes no call and finishes
  with `length`, as an interrupted call under `auto` does.
- **Single-call requests are rejected, not enforced** (user decision, 2026-12-19).
  `parallel_tool_calls: false` (Chat Completions, Responses) and Anthropic
  `tool_choice.disable_parallel_tool_use: true` return HTTP 400
  `parallel_tool_calls_not_supported` whenever they are sent, with or without tools; `true` and
  an omitted field are accepted, and parallel calls stay the only mode. Enforcement (one call
  instead of one or more in the grammar) costs no decode speed but has no client here: pi never
  sends the field and runs multiple calls itself.

Coverage added with it (the user asked for strong grammar and tool-speed coverage, since tool
use has regressed before):

- The Mistral framing, JSON-response and tool-call frontend tests skipped unless
  `NINFER_MISTRAL5_FRONTEND_DIR` was set, so the fast suite never ran them. They now run on
  `tests/fixtures/frontend/mistral5_small_tekken.json` (94 KB: the checkpoint's 1,000 special
  tokens and first 1,024 ranks, `tools/reference/mistral5_nano/small_tekken.py`) and on the real
  `tekken.json` when the variable is set; both pass. A call directly after `[/THINK]`, which the
  reference admits, is now covered too.
- Forced grammars: compiler-level Qwen cases (both separators, prose and EOS rejected, named
  narrowing, the mask after a committed reasoning close, typed errors); frontend Qwen and Mistral
  cases (prompt identity across choices, root and post-close masks, the budget-forced close,
  publication of a forced call, rejection of a text-only answer and of an unnamed tool). Mutation
  check: ignoring `forced` in either dialect or dropping the named narrowing fails both layers.
- `ninfer_qwen3_6_tool_grammar_cost_test` (0.9 s): pi 1.0.2's eight tool declarations
  (`tests/fixtures/frontend/pi_coding_tools.json`) on synthetic tokenizers at full vocabulary
  size (Qwen 248K, Mistral 262K). It bounds first compiles (5 s), repeated compiles (below a
  quarter of the first, so a cache miss fails even where a recompile is cheap), compiled size
  (64 MiB), and per-round mask host time for the root and a K7 chain (1 ms and 4 ms, and no
  growth from 64 to 16,384 committed tokens) in free text and in a `write` content argument
  under `auto`, `required` and named. Measured: first compiles 45 ms (`auto`), 6-8 ms
  (`required`), 2-3 ms (named), repeats 0.1-0.5 ms, 0.1-2.7 MiB; Qwen rounds 2-3 us (K7
  16-22 us); Mistral rounds 6 us in text and 27-38 us in a JSON string (K7 0.2-0.3 ms).
- With the real Tekken tokenizer a Mistral draft node inside a JSON string costs about 21 us
  (6 us in text), about 85 us of host time per lane and round at K3, about 1.5% of a C1 round.
  Not a regression; noted as the largest host cost of Mistral tool use.
- `ninfer_mistral5_nano_engine_real_test --tool-calls` adds a probe the model answers in text
  under `auto`, then `required`, `get_time` named, and `required` with a one-token reasoning
  budget, each greedy at K0 and fixed K3 with identical tokens.

Pending (the S10 ladder holds the GPU): the real-model checks (Nano `--tool-calls`; one Qwen
artifact through the server), the fast suite's GPU tests, and the Engine tests.

### 7.1 Engine registration (design, 2026-12-19)

Registration carries the full Qwen4-family contract (user decision, 2026-12-19): 1-12 lanes,
exact-prefix retention, RAM/SSD continuation tiers, funded output windows and live suspension.

**Why it is expensive today.** The Engine's contract lives in each family's adapter rather than in
shared code, and the frontend vocabulary is one family's:

- `targets/qwen4/impl/engine` (the EngineProgram surface, 2,661 lines with the tier and window
  parts) implements request bookkeeping, admission, retention, the RAM/SSD tiers, windows,
  suspension and recovery over the Qwen4 Program. About 150 of those lines concern Qwen4 features
  (DFlash, the n-gram table, expert flex demand and refill, the helper); the rest is Engine
  semantics over three things any paged recurrent Program has: a `PagedKVPool`, a fixed-size
  per-lane continuation image (`pack/unpack_continuation`, `copy_prefix`), and a lane API of about
  25 calls (`open/close/reuse/restore/resize_lane`, `prefill_step`, `finish_prompt`,
  `decode_round`, `resolve_round`, `set_sampling`, `set_allowed_tokens`, `score`, `memory`, ...).
  The tier stores themselves (`qwen3_6/impl/runtime/kv_{ram,disk}_cache`) already work on any
  `PagedKVPool` plus continuation images.
- The executor and the Engine use the Qwen3.6 frontend's types directly (`PreparedPrompt`,
  `OutputSession`, `PublishedOutput`, generation recovery; about 40 sites). Those types are
  model-neutral in shape; what is Qwen-specific is inside them: the tokenizer, the chat template
  renderer, and the output parser's framing strings (`<think>`, `<tool_call>`).

A third family would copy the adapter, and a second frontend would have to fork the executor.

**Refactor, in order (each step is a commit with its own checks):**

1. Lift the adapter out of `targets/qwen4/impl/engine` into shared runtime code compiled per leaf
   against a documented Program contract, with the Qwen4-only parts (option mapping, startup
   report, DFlash/n-gram/select-budget disk identity, helper memory report) as hooks in the
   family's program adapter header. Check: the Qwen4-35B Engine tests unchanged (Flash-Next
   builds; no artifact here). Done (2026-12-19): `runtime/engine/paged_program/` holds the
   surface and its definitions; `targets/qwen4/impl/engine/program_adapter.h` holds the Qwen4
   hooks; the 17 Qwen4-35B tests (Program, Engine, retained, RAM, disk and live tiers) pass.
2. Make the frontend vocabulary model-neutral: the shared frontend module keeps `PreparedPrompt`,
   `OutputSession`, `PublishedOutput` and recovery, and its tokenizer, renderer and output framing
   become one of two closed dialects chosen when the frontend is built (Qwen: the existing BPE,
   template and `<think>`/`<tool_call>` framing; Mistral: Tekken). The executor is unchanged
   apart from names. Check: the frontend and serving tests unchanged for Qwen.
3. Mistral dialect: Tekken `v15` tokenizer (special ids, then BPE ranks, its pre-tokenizer
   pattern), the prompt layout with `[MODEL_SETTINGS]` reasoning effort, and `[THINK]` framing;
   goldens from `mistral_common`. Tool calls (`[TOOL_CALLS]...[ARGS]`) follow in S9.

   Steps 2 and 3 done together (2026-12-19). The dialect is chosen by the resources the frontend
   is built from: `make_frontend(MistralFrontendResources)` (the artifact's `frontend/tekken.json`)
   builds a Tekken `Tokenizer` (`TekkenResources`, the `TekkenV15` pre-tokenizer, pairs derived
   from the ranks, whole-word rank lookup as tiktoken does), the `MistralV15` renderer, and output
   sessions that start in content and frame reasoning by the `[THINK]`/`[/THINK]` token IDs alone,
   so ordinary text never forms a marker. The executor needed no change: it already speaks only
   `PreparedPrompt`/`OutputSession`. Decisions:
   - Reasoning effort renders `low`, `high` (the format default) and `max`; the other public
     efforts are rejected and reasoning cannot be disabled. (Step 5 added the public `High` and
     `Max` efforts these names need.)
   - History always carries its reasoning (the reference normalizer never strips it), so the
     replay checkpoint is the prompt frontier and `preserve_thinking` has no effect.
   - Tools and JSON response constraints are accepted since S9 (Section 7); generation recovery
     (clean retries) is off, since the format has no assistant prologue to splice feedback after.
   - The shared frontend stays in `targets/qwen3_6`; moving it to a neutral module is a pure
     rename, left to step 5's ownership update.

   Checks: `mistral5_goldens.json` (13 texts, 9 chats from
   `tools/reference/mistral5_nano/frontend_goldens.py`) reproduce token for token, and a one-off
   3,000-string randomized mixed-script comparison against `mistral_common` matched; the fast
   suite and the Qwen4-35B bind and Engine tests pass.
4. `mistral5` Program and State over the lift's Program contract: one shared `PagedKVPool` with
   the DSA planes, per-lane GDP recurrent and convolution slots and tail logits as the
   continuation image, lane-batched decode (the DSA and GDP Ops are already lane-batched),
   super-chunk prefill, score, and KV-extent lending to the VRAM expert tier. Check: the S6
   panels through the Engine, lane-batched decode against single-lane decode, and continuation
   round trips (retained, RAM, SSD) byte-identical.

   Done without the lending (2026-12-19): `targets/mistral5/impl/runtime/{state,forward,program}`.
   The State holds one allocation: the 32 GDP slots per lane (`LinearAttentionStatePool`), a
   PageMajor pool of the 8 attention blocks' DSA planes, sampling counts, eligibility masks and
   BF16 tail logits; a continuation image is the lane's GDP slots and tail logits (16.9 MB). The
   Forward appends one lane's chunk with the in-place convolution and GDP Ops on its slots, and a
   decode round of B lanes as B columns with `causal_conv1d_silu_snapshot_split` (new: the fused
   convolution writing the q/k/v partition directly) and `gated_delta_product_snapshot` over the
   slot pools, both reading and rewriting each lane's own slot, and the DSA Ops over each lane's
   block-table row. The Program follows the Qwen4 non-speculative semantics (a round runs at once,
   `resolve_round` only settles it). Decisions:
   - The head is BF16 into the tail logits (`bf16_projection` at K = 3072 now outputs BF16 for
     every N but 512); sampling and log probabilities read them.
   - Forward calls take the `ExpertResidency` per call, so the Program measures free memory after
     the State and Forward allocate and gives the VRAM slots everything beyond
     `Program::kDeviceReserveBytes` (1 GiB) and the `--kv-capacity-headroom` bytes. The automatic
     pool is every lane's context; `expert_host_bytes` caps the pinned host pool (needed while
     host RAM is shared).
   - Prefill interrupts at `prefill_chunk_tokens` boundaries (one forward call each). Decode width
     is 1 until MTP (S7).
   - The contract's vocabulary types moved to `runtime/engine/paged_program/program_types.h`, and
     the speculation-log and per-request log lines became hooks
     (`program_speculation_logging`, `log_program_request`).
   - **4b: KV-extent lending**, done after registration (Section 6.2).

   Checks (RTX 5090, `--host-gib 10`): greedy generation through `prefill_step`/`decode_round`
   reproduces llama.cpp's 48 prose tokens exactly (66 tok/s; 4 lanes in shared rounds give the
   same tokens on every lane); the 4K teacher-forced panel's hidden states are bitwise identical
   to the eager forward's (`m1/dsa-4k`), so the S6 results carry over;
   `ninfer_mistral5_nano_program_real_test` passes: a lane decoding teacher-forced among two
   others keeps the solo argmax at every step within 0.0075 of the step's largest logit, and a
   fork (`copy_prefix`) and a rewind from a packed image (`reuse_lane`) repeat the solo
   continuation bitwise. RAM and SSD round trips run through the Engine in step 5.
5. Registration: package, binder hook-up, registry entry, CLI/serve validation, `README.md`,
   `docs/cli.md`, `AGENTS.md` contract and ownership table. Check: Engine tests with the Nano
   artifact; OpenAI/Anthropic schema tests.

   Done (2026-12-19): `targets/mistral5_nano/{export,impl}` holds the package, its
   `EngineProgram` instantiation and registry entry; `targets/mistral5/impl/engine/program_adapter.h`
   the family hooks. Decisions:
   - The registry's construction templates are paged-Program generic
     (`targets/registry_paged_program.h`: `LoadedPagedProgramTarget`, `PagedProgramInstance`).
     The adapter's prefill interruption unit became the `prefill_step_tokens` hook (Qwen4: the
     super-chunk; Mistral: `--prefill-chunk`, at most 16,384), and its assertion that the token
     domain is the Qwen frontend's moved to the Qwen4 adapter; the Nano package checks instead
     that `tekken.json` defines exactly the head's 262,144 ids (`Frontend::has_exact_token_domain`).
   - The public `ReasoningEffort` gains `High` and `Max` with capability flags, so OpenAI and
     Anthropic `high`/`max` reach the templates that name them: Nano offers low, high (default)
     and max; Qwen4 now also names its default, high.
   - `KvCacheStorage::Fp8` names Nano's DSA KV, the only format it accepts; no other target
     accepts it. CLI and server resolve an omitted `--kv-dtype` from the artifact
     (`product::resolve_kv_cache_startup`: fp8 for Nano, nvfp4 otherwise), as they resolve the
     speculative default (`StartupSelection`, formerly `SpeculativeSelection`).
   - `--expert-ram-capacity all|N` (`EngineOptions::expert_ram_capacity_bytes`) sizes the pinned
     host pool; `all` (the default) pins every record outside VRAM. The memory summary reports the
     records read from the artifact (`expert_file_bytes`).
   - Idle-KV expiry options accept every paged-Program identity; with zero flex demand Nano's
     expiry is gated by the headroom alone.
   - Tools return the typed `invalid_tool_schema` error; `--no-cuda-graph` is accepted and changes
     nothing (the family captures no graphs).
   - The live resume passes the request's cumulative speculative statistics; the Mistral
     `restore_lane` accepts them on a decoding restore when they record no speculation.

   Checks (RTX 5090, host pool 8-10 GiB): CLI greedy and sampled chat answers are correct;
   `ninfer_mistral5_nano_engine_real_test` passes all five modes (`--engine`: C=4, solo and seeded
   repeatability, prefill interruption, cancellation, a v15 chat; `--retained`: exact and suffix
   reuse, output tail, disposable fork, cancellation frontiers, interleaved C=4 turns, page
   pressure; `--ram-tiers` and `--disk-tiers`: rollback, suffix decode, disposable preservation and
   the `[/SYSTEM_PROMPT]` anchor restored exactly; `--live-tiers`: cross-lane live RAM resume
   repeats all 16 sampled tokens); a server smoke run answers OpenAI `max`/`high` (streamed) and
   Anthropic `low` requests and rejects `none`, `medium` and tools; the OpenAI, Responses and
   Anthropic schema tests and the frontend tests (with the Mistral goldens, now including explicit
   `high`) pass. First speed, short prompts: about 70-90 tok/s through the CLI and 120-127 through
   the server for one request.

## 8. Drafter

No DFlash2 companion exists for Nano, so its built-in MTP head is the drafter (user decision,
2026-12-18). This changes the product contract for this identity only: the 27B and Qwen4
identities keep MTP disabled, and `AGENTS.md`, `README.md`, `docs/cli.md` and Engine admission
change together when S7 lands.

The fork's sequential proposer settles the semantics (spec Section 6.1):

- The MTP KV row at position s always holds `M(h_target[s], embed(token[s+1]))`: after every
  target forward (prompt chunk or verification window), the drafter recomputes rows for the whole
  window from the target's normed final hidden states, overwriting rows the rejected drafts wrote.
  It does so even when the round drafts nothing.
- Draft 1 comes from the last accepted row; drafts 2 and 3 feed back the previous step's normed
  output with the embedding of the previous draft, at positions P+1 and P+2, and their KV rows are
  overwritten by the next round.
- Drafts are greedy by default, and verification treats the draft distribution as one-hot, which
  fits the existing chain verification and p-less acceptance.

**History-only rows.** The MTP is a single layer, so its KV and indexer-key row at s depends only
on its input `x0 = mtp_linear([norm_e(e); norm_h(h)])`. Rows that produce no draft therefore need
only the stem and the K/V/indexer-key projections; the MTP attention output, MoE and head run only
for the one row that seeds draft 1 and for depth steps 2 and 3. Prompt prefill thus touches none
of the 512 MTP experts, and a round touches them for at most three tokens per lane. Upstream's
GLM5-Next MTP prefill (`src/models/glm5next/execution/mtp.cpp`) uses the same split.

**Draft head.** Drafts are greedy, so a draft step needs only the argmax of its logits. The
draft steps read a separate NVFP4 copy of the output head (0.42 GiB) while verification keeps
the BF16 head; the fork measured +15% decode for this (PR #18), where the BF16 head was about 21%
of C1 decode time. S7 checks that acceptance is unchanged.

**Shortcut input.** The fork's MTP shortcut may read `x0 + attn` through an aliasing in-place
norm (spec Section 6); the spec takes `x0`. Reported mean accepted lengths at three drafts are
2.60–2.66 (SGLang, greedy) and 2.59 (fork with `x0`). The harness measured both on the same
greedy chains: `x0` drafts 2.69 tokens per round, `r1` 2.55, worst at depth 3 (Section 9.1), so
the drafter reads `x0`.

The forward is new code built from the same layer Ops; the speculative round, verification,
commit and the shared adaptive picker (choosing K0–K3) are reused. The Qwen3.6 MTP implementation
(`mtp_impl.h`) does not apply.

## 9. Stages

| Stage | Work | Gate |
|---|---|---|
| S0 | Download the checkpoint (63.3 GB) to `/srv/bulk/ai-models/mistral5`; read the fork's MTP proposer and tokenizer/template code; read `qsa` and decide the sparse-attention Op split; survey upstream NInfer and other engines | done: spec Sections 6.1 and 9, Sections 2, 3.1, 4.1, 7 and 8 here; checkpoint SHA-256 verified |
| S1 | Layer-streamed PyTorch reference harness from the spec (served-function oracle A: MXFP8 linears, exact MXFP4 experts; and BF16 oracle B): teacher logits, residual dumps, route counts, MTP acceptance | done (Section 9.1): oracle B within llama.cpp's self-noise; no fork golden run, so oracle A's MXFP8 function is checked only through its exact scale rule (the limitation) |
| S2 | Format study (Section 4): FP8 GDP projections and head, NVFP4 against FP8 KV, MXFP8 activation profile | done (Section 9.2): MXFP8 GDP and latent projections adopted, FP8 KV kept, A8 and A16 both qualified, BF16 head input |
| S3 | Ops of Section 3.1 at Nano shapes (Section 9.3) | done except the GDP chunked prefill and MXFP8 A8 prefill routes (Section 9.3): independent FP64 oracle per Op, exact codec oracle for MXFP4/MXFP8, compute-sanitizer memcheck and racecheck on new kernels |
| S4 | Extract the routed-expert residency from `src/targets/qwen4` into a shared module; add single-copy placement without a helper and the block-start fill window | superseded (Section 6.1): Qwen4's cache keeps every record in host memory, so Nano owns its single-copy two-tier residency in `src/targets/mistral5`; the block-start fill window is in place |
| S5 | Artifact contract, converter (exact MXFP4 repack, MXFP8 quantization from the stored scales), binder, identity registration, frontend (Section 7) | done: exact codec oracle on every converted tensor class, binder contract tests, the real artifact binds (recipe `-v3`, 56.96 GB), tokenizer and template goldens (Section 7.1) |
| S6 | Text path | done (Sections 9.4-9.6): teacher-forced parity against the harness, chunked prefill against single steps, retrieval at 32K, 128K, 260K, 600K and 1M |
| S7 | MTP drafter (Section 8) and the contract change; NVFP4 draft head | done; the NVFP4 draft head landed with S8 (Section 9.8): greedy speculative output equals solo greedy output, fixed and adaptive, alone and batched; a discarded round leaves the continuation image byte-identical; retained, RAM, SSD and live-suspension suites pass with the drafter; teacher-forced acceptance 2.689 tokens per round against the harness's 2.700 |
| S8 | Measure workspace and graph memory, finalize fixed/flex split, placement prior, KV default | in progress (Section 9.8): control transfers off the copy engines, NVFP4 draft head, MTP placement; Section 5 table replaced by measurement; p-less decode speed at C1–C4 and prefill at 4K–128K |
| S9 | Serving: reasoning effort, tool calls | fork parser goldens; OpenAI and Anthropic schema tests |
| S10 | P-less temperature by the ladder benchmark (Section 9.9) | a recommended p-less temperature from the ladder's plateau rule, the model-card sampler compared on the same items, Nano's ladder positions recorded beside Qwen3.8-27B's in `docs/maintainer/ladder-benchmark.md` |
| S11 | Identify super experts and test selective higher precision (Section 11) | a reproducible held-out quality gain over native MXFP4 and a same-budget control, within the RTX 5090 memory and latency budgets |
| S12 | Forced tool choice for every target; single-call requests rejected (Section 7.2) | `required` and named choices return a call on Qwen and Mistral dialects (mask tests and one real-model check each); `parallel_tool_calls: false` and `disable_parallel_tool_use: true` return 400 on every protocol; Chat, Anthropic and Responses schema tests and `docs/serving.md` updated together |

Vision is not in this plan; it can follow S9 as its own stage if wanted.

### 9.1 S1 results (2026-12-18)

RTX 5090, torch 2.14.1+cu130 with TF32 off; llama.cpp `e922afc6e` built for `sm_120a`, run from
a GGUF of BF16 dense weights and the checkpoint's MXFP4 experts (`--no-mtp`), experts in host
memory. Commands are in `tools/reference/mistral5_nano/README.md`; outputs, including the
routed-expert counts for S2 and S8, are in `/srv/bulk/ai-models/mistral5/s1`.

Teacher-forced logits on repository text, KL(llama || reference) over llama-perplexity's scored
second half of each chunk:

| Panel | Profile | KL mean | KL p99 | Top-1 | PPL reference / llama |
|---|---|---|---|---|---|
| 4 × 1024 (dense attention) | oracle B | 0.0168 | 0.116 | 94.4% | 4.32 / 4.34 |
| 4 × 1024 | oracle A | 0.0201 | 0.141 | 93.6% | 4.34 / 4.34 |
| 1 × 4096 (indexer selecting) | oracle B | 0.0187 | 0.172 | 94.3% | 3.99 / 4.03 |
| 1 × 4096 | oracle A | 0.0226 | 0.212 | 92.7% | 3.99 / 4.03 |

- **The gap is llama.cpp's noise, not a semantic difference.** llama.cpp against itself, with
  only the micro-batch changed from 512 to 1024 tokens, gives KL 0.0203 and top-1 94.3% on the
  1K panel; oracle B's gap to either configuration is smaller (0.0168, 0.0171). The model is
  numerically sensitive: oracle A against oracle B, a much larger perturbation per operation,
  gives KL 0.0062 and top-1 96.5%.
- **Every block agrees locally.** Given llama.cpp's own input streams (full tensors dumped at 23
  tokens), each of the 40 oracle-B blocks reproduces llama.cpp's update within 1.4e-3 to 7.7e-3
  relative (BF16 activation rounding); oracle A's FP8 casts put it at 1.2e-2 to 6.8e-2.
- **The indexer agrees; logits cannot test it here.** From llama.cpp's mixer input at 4K, the
  indexer scores of blocks 3 and 36 match within 1.5e-3 and 4.7e-4 relative, and the top-2048
  sets overlap 99.97% on average (worst query 99.8%; 99.3% with oracle A's FP8 rows). Dense
  attention in place of the selection changes the 4K panel's KL by under 1%, so at 4K the
  selected half carries nearly all attention mass; long-context retrieval (S6) is the test that
  exercises selection.
- **Generation and MTP.** On two chat prompts (code and prose, reasoning effort high) llama.cpp's
  greedy continuations (1432 generated tokens) are coherent and correctly terminated, and the
  reference's own argmax agrees at 98.3% (oracle B) and 96.9% (oracle A) of the generated steps.
  Teacher-forced greedy MTP drafting at depth 3 from every generated position:

  | Profile | Shortcut | Tokens per round | Acceptance at depth 1 / 2 / 3 |
  |---|---|---|---|
  | oracle A | `x0` | 2.69 | 76.6% / 71.9% / 68.5% |
  | oracle A | `r1` | 2.55 | 73.7% / 69.4% / 59.5% |
  | oracle B | `x0` | 2.72 | |
  | oracle B | `r1` | 2.55 | |

  The `x0` figure matches the published 2.59–2.66 (Section 8). A draft counts only where the
  reference's own greedy choice agrees with the chain, so these are slight underestimates.
- **Limitation.** No fork golden run exists, so oracle A's MXFP8 function is verified only
  through its parts: the ceil-power-of-two rule reproduces the stored `qscale_weight` exactly on
  every block of the tensors checked, and oracle A lands where its casts predict.

### 9.2 S2 results (2026-12-18)

Same setup as Section 9.1. Held-out panels, none used in S1 except the two chat continuations:
four 2048-token text windows (two maintainer documents and a CUDA source), one 6144-token
document (the indexer selecting), and the two chat continuations scored over their generated
tokens; 15,763 scored positions. Every variant is oracle A with one change, scored against oracle
A; the NLL change is a paired mean with its standard error (positions within a sequence are
correlated, so the true uncertainty is somewhat larger).

| Variant | KL mean | KL p99 | Top-1 | NLL change |
|---|---|---|---|---|
| oracle B (all BF16, exact KV), for scale | 0.0086 | 0.058 | 95.4% | -0.0007 +- 0.0012 |
| A16 activations for the MXFP8 linears | 0.0056 | 0.039 | 96.4% | -0.0018 +- 0.0010 |
| MXFP8 latent projections | 0.0097 | 0.066 | 95.4% | +0.0015 +- 0.0013 |
| MXFP8 GDP projections | 0.0112 | 0.073 | 94.6% | +0.0015 +- 0.0014 |
| MXFP8 GDP and latent projections | 0.0132 | 0.090 | 94.4% | +0.0026 +- 0.0015 |
| NVFP4-G16 KV in place of FP8-G128 | 0.0121 | 0.085 | 95.0% | +0.0036 +- 0.0015 |
| GDP and latent MXFP8, NVFP4 KV, A16 | 0.0126 | 0.082 | 94.6% | +0.0032 +- 0.0015 |

- **KL does not rank these variants.** Every perturbation, even oracle B, lands at KL
  0.006-0.013 from oracle A, the model's sensitivity floor seen in S1, so the NLL change is the
  quality signal. All the changes are small: the largest is +0.36% perplexity.
- **MXFP8 GDP and latent projections are adopted.** Their cost, +0.0026 +- 0.0015, is below the
  fork's own +0.008 on B200 (issue #20); they free 1.90 GiB (about 610 expert records) and cut
  the dense bytes a decode step reads by about 30%.
- **FP8 KV is kept.** NVFP4 KV is the costliest single change and saves only 0.45 GiB at 256K
  (about 145 records); its error compounds with context beyond these panels.
- **A16 is free.** BF16 activations against MXFP8 weights are closer to the BF16 model than the
  served A8 function, so each MXFP8 route chooses A8 or A16 by speed.
- **The head reads the BF16 hidden.** BF16 rounding of the head input costs KL 3e-6 and top-1
  99.8-99.95% against the FP32 head (S1 oracle A hidden states, 1K and 4K panels).

Static placement of the N most frequent main-bank records by the S1 panels' counts (oracle A),
evaluated on these panels' lookups (share of lookups served from VRAM):

| Main-bank slots | 4,000 | 5,000 | 6,058 | 6,668 | 6,813 | 8,000 | 10,000 |
|---|---|---|---|---|---|---|---|
| text (4 x 2048) | 68.5% | 75.6% | 82.0% | 85.2% | 85.9% | 91.1% | 96.9% |
| long document (6144) | 66.7% | 74.4% | 81.2% | 84.7% | 85.4% | 90.7% | 96.7% |
| chat, code answer | 38.9% | 47.7% | 55.8% | 61.0% | 62.2% | 71.3% | 84.5% |
| chat, prose answer | 44.5% | 52.3% | 59.9% | 63.9% | 65.0% | 72.0% | 83.5% |

6,058 is the estimated slot count before S2 (Section 5, less the 512 MTP records), 6,668 adds the
MXFP8 projections' 610, and 6,813 would have added NVFP4 KV's 145. A prior from documents serves
reasoning-heavy chat traffic far worse than documents, so the compiled placement prior (S8) must
come from chat and agent traces, and the dynamic flex cache carries most of the decode hit rate;
these static figures are a lower bound on it.

### 9.3 S3 Op status

Each Op lands with its contract in `include/ninfer/ops/`, an independent FP64 (or exact) oracle
test under `tests/ops/` at Nano shapes, and compute-sanitizer memcheck, racecheck and synccheck on
its `--sanitizer` cases. Order: the GDP recurrence first (no existing Op covers it), then the
formats every linear needs, then the expert, routing and residual Ops, then sparse attention.

| Op | Status |
|---|---|
| `gated_delta_product` (in-place, distinct-state) and `gated_delta_product_snapshot` (B <= 12, W <= 16) | done: sequential route, sharing GDN's register-tile transition; FP64 oracle at H 24, T 1 to 300, partitions, B 1 to 12 snapshots and own-slot writes; worst output 75% and state 8% of their criteria; sanitizers clean |
| GDP chunked prefill route | open: the FP32 sequential prefill schedule now uses 16-lane reductions at T ≥ 16 (Section 9.8). A chunked route over the interleaved 3T sequence with dv 64 stripes still needs to meet the state criterion |
| `FP8_E4M3FN_G32_UE8M0` format and its A16 Linear routes | done: the eight plain projections at every T (small-T MMA through T 96, A16 GEMM beyond), the FP8 small-T and GEMM kernels taking a row or group scale policy; FP64 oracle over the exact decode at every tile tier and GEMM boundary, a fixture whose scales differ per row and group (three scale-misapplication mutations each caught); FP8 row-scaled tests unchanged; sanitizers clean |
| MXFP8 A8 prefill route | open: the A16 GEMM reaches about 170 TFLOP/s (BF16 MMA), the block-scaled MMA 883 |
| MXFP4 expert codec, non-GLU clamped-ReLU² profile, Nano MoE geometry | done in `moe_experts` (A16 and A8, deferral, graphs): record codec `Mxfp4G32`, activation `ClampedRelu2`, no shared expert, registered as `kNanoMoe`; FP64 oracle at T 1 to 16384 over three UE8M0 scale ranges and pre-activations reaching the tanh clamp, worst A16 0.64 and A8 0.44 of their criteria; three codec/activation mutations each caught; sanitizers clean. The expert-cache Ops stay Flash-Next/Qwen4 until S4 |
| sigmoid routing rule in `moe_route` | done: the geometry's `MoeRoutingRule::BiasedSigmoid` with routed scale 3.16 (keys sigmoid(r) + bias in FP32, weights from the unbiased scores), `router_bias` FP32 [512], no shared scale; FP64 oracle with a 1e-6 key-rank tolerance and exact (logit, bias) ties, packed graph replay, rejection of missing or misplaced operands; three rule mutations each caught; sanitizers clean. `moe_route_count` serves Nano through Flash-Next's identical E and k. The router's own [512,3072] BF16 projection with FP32 output is the S6 layer's |
| gate-then-norm output and GDP gating | done as `gdp_gating` (g and beta from the fused z\|a\|b projection's a and b rows, beta already in `gated_delta_product`'s order) and `gdp_gated_norm` (SiLU gate, RMSNorm per 64-value head, plain [1536] weight): FP64 oracles at T 1 to 300 including softplus's linear range and saturated sigmoids, worst norm 0.99 of one BF16 rounding, gating 0.17 of its FP32 bound; beta-order and gate-function mutations each caught; sanitizers clean. The a and b rows reach it through the MXFP8 projection's BF16 output, where Flash-Next keeps its gate inputs FP32; S6 parity judges the cost |
| wide-residual read/write pair | done as `wide_residual_{broadcast,read,write}` over BF16 [3072,3,T] streams: read = RMSNorm(BF16(sum sigmoid(a_i) S_i)), write = BF16(rho_i S_i + omega_i (u1 + u2)) with the routed and shared MoE updates summed in FP32, in place or distinct; FP64 oracles (the read allows the one-ulp flip of the mix's semantic BF16 cast), saturated gates; retention-sign and read-gate mutations each caught; sanitizers clean. Not yet fused with the following MXFP8 activation quantization |
| DSA sparse attention | done as the `dsa` family (`include/ninfer/ops/dsa.h`) over a paged PageMajor state (64-token pages: E4M3 K/V codes with a UE8M0 byte per 128 values, E4M3 indexer key with one byte per token, lane-batched columns): `dsa_state_append` (the trained FP8-G128 KV codec with the exponent clamped at -127, and the key LayerNorm fused: FP32, rounded to BF16, then one FP8 group), `dsa_index_select` (BF16 head weights from x_mix with exact FP32 rounding, per-head FP8 queries, a streaming FP32 scorer of four queries per CTA over the code rows, and the radix top-2048 with ties to the lower slot, the whole prefix listed while it holds at most 2048 tokens) and `dsa_selected_attention` (the shared selected-attention kernel of `qsa_selected_attention` with a one-KV-head FP8 policy). The radix select and the attention kernel moved verbatim from `qsa.cu` into `src/ops/kernel/sparse_topk.cuh` and `sparse_selected_attention.cuh`, behind a KV policy; `ninfer_qsa_test` passes unchanged. Exact codec oracle with ambiguous-LayerNorm rounding accounted for, FP64 selection oracle (tie window 1e-5 of the largest per-slot term; exact tie groups must take the lowest slots) to 131,072 tokens over two score chunks and both select routes, FP64 attention oracle at S 64 to 2048 with split and unsplit launches; lane-batched selection equals per-row calls bit for bit; five codec, scale and head-weight mutations each caught; memcheck, racecheck, synccheck and initcheck clean on DSA and QSA. `bf16_projection` admits the indexer key [128,3072] (BF16 output) |
| dense FFN and shared-expert activation, BF16 router and head | done: in-place `clamped_relu2` (FP64 oracle at 4096 and 12288 rows); `bf16_projection` admits the router [512,3072] and the head [262144,3072], both FP32 output (the head on the GEMV at T 1 and the GEMM beyond), with the output dtype a function of (N, K) |

**MXFP8 linear design.** The format stores E4M3 codes `[N,K]` and one UE8M0 byte per row and 32
columns, `[N,K/32]` row-major, behind the codes at a 256-byte boundary; the converter writes the
checkpoint's stored scales (and, for GDP and latent, the same ceil-power-of-two rule) as bytes.
Row-major scales serve both route kinds: an A16 tile reads its rows' bytes per 32 columns, and an
A8 tile of 128 columns reads 4 contiguous bytes per row. The family is `src/ops/linear/mxfp8/`,
built from NInfer's own qualified kernels rather than a port of upstream's: upstream's MXFP8
stack (master `src/ops/linear/kernels/mxfp8/`, about 4.7K lines with its dependencies) brings a
parallel set of CUDA helpers (MMA, pipeline, conversion) that NInfer already has, and upstream's
code is the reference for the format's quantizer and scale semantics only.

- A16 (decode and verification widths): the FP8 small-T and GEMM MMA kernels with the scale moved
  from the row epilogue into the code widening. An E4M3 value times a power of two is exactly
  a normal BF16 for scale bytes 10 to 246 (2^-117 to 2^119: below, the smallest subnormal code,
  2^-9, times the scale is BF16-subnormal, which the MMA path need not preserve; above, 448 times
  the scale overflows), a range the converter enforces; the widened operand is then the exact
  weight, and the route has the A16 profile of the row-scaled family.
- A8 (prefill): a sibling of the NVFP4 W4A4 TMA kernel on `mma.sync ... kind::mxf8f6f4
  .block_scale.scale_vec::1X` with both operands' UE8M0 bytes fed to the MMA (no epilogue
  rescale), 883 TFLOP/s measured (Section 4.1), and a per-32 activation quantizer computing
  `2^ceil(log2(amax/448))`, upstream's `src/ops/common/quant/fp8.cuh` rule.
- Problems are registered per Nano shape, as the FP8 family registers its own; the fused Ops
  (GDP input with convolution, attention input, FFN) take the same format through their own
  parents when S3 reaches them.

Measured MXFP8 A16 Linear times (RTX 5090, 2026-12-18, cold L2, launch included): T 1 takes 8 us
at [768,3072] and [3072,768] (48 and 192 CTAs, latency-bound), 16 to 21 us at the 4096- and
6144-column problems, 33 to 37 us at the dense FFN (1.0 to 1.2 TB/s of weight); T 4096 at
[12288,3072] takes 1.82 ms (170 TFLOP/s).

Measured Nano `moe_experts` times (RTX 5090, 2026-12-18, 512 device-resident records, distinct
top-10 routing, cold L2, launch included): A16 T 1 40 us (the two matmuls 19 us each, 0.88 TB/s
of the 33.4 MB touched; group and merge about 7 us), T 16 330 us, T 256 1.13 ms, T 4096 3.4 ms
(150 TFLOP/s); A8 T 4096 2.4 ms (213 TFLOP/s). Qwen4's recorded decode step reads at 0.76 TB/s, so
the route matches the family; the C = 16 schedules were swept (the comment at the Nano
schedules in `moe_experts.cu`).

Measured `gated_delta_product` times (RTX 5090, H 24, 2026-12-18): decode snapshot 2.3 us at B 1
(96 CTAs, latency-bound) and 6.3 us at B 12; verification B 12 x W 4 18 us; sequential prefill
0.9 us per token while operands stay in L2, 1.4 us at T 4096.

### 9.4 M1 forward pass (2026-12-19)

`src/targets/mistral5` (family: leaf selection, model view, Forward, expert residency) and
`src/targets/mistral5_nano` (geometry, binder, `LoadedModel`) run the artifact eagerly for one
sequence: wide residual, GDP mixers (MXFP8 input projections, split convolution, gating,
`gated_delta_product`, gate-then-norm), dense FP8-KV attention, dense FFNs, and MoE FFNs whose
routed path reads the block-start shortcut, all with A16 activations. Contexts are bounded by the
indexer's top-k (2048), where dense attention is the model's attention exactly. The driver and
scorer are `tools/parity/mistral5_nano` (README there). RTX 5090, CUDA 13.1, 7,043 static records
(23.5 GB) and a 261-record miss pool:

| check | result |
|---|---|
| greedy, `prompt-prose.i32` (45 tokens), 48 tokens | identical to llama.cpp's greedy continuation (`gen-prose.i32`) |
| teacher-forced 4 x 1024 panel, KL(llama ‖ NInfer), top-1 | mean 0.0197 (p99 0.135), 93.8%; oracle A scores 0.0201, 93.6% |
| same panel, KL(oracle A ‖ NInfer), top-1 | mean 0.0062 (p99 0.048), 96.2% |
| final hidden relative error vs oracle A / oracle B | median 0.087 / 0.089, p99 0.53 / 0.51; oracle A vs oracle B: 0.086, 0.50 |

Oracle A is not this artifact's function (it keeps the GDP and latent projections BF16 and
quantizes activations to MXFP8), so the hidden-state gap is read against the two oracles' own
spread, which it matches; the tail is routing sensitivity to quantization, not a localized error.
Speeds are M1 diagnostics, not targets: a 1024-token chunk takes 2.5-3 s, of which 2.5 s is
reading about 5,000 missed records; greedy decode runs at 11 tok/s with about 145 misses per token.

Open for S6: register the identity (package, Engine program, frontend), CUDA Graph decode,
chunked GDP prefill, MXFP8 A8 prefill, and the S4 residency.

### 9.5 Sparse attention in the forward pass (2026-12-19)

Each attention block runs its indexer and DSA attention over a one-lane paged state (identity
block table) sized for the sequence, to 1,048,576 positions: the BF16 key projection, the query
LayerNorm and MXFP8 projection (skipped while no prefix exceeds 2048 tokens, since selection
does not read them), `dsa_state_append`, `dsa_index_select` and `dsa_selected_attention`. The
dense `mqa_fp8_*` Ops are removed. RTX 5090, 10 GiB host pool (7,304 VRAM records):

| check | result |
|---|---|
| greedy, prose / code prompts, 300 tokens | agrees with llama.cpp's greedy continuation for 52 / 84 tokens, then diverges at llama.cpp's noise level (Section 9.1) |
| teacher-forced 4,096-token panel, positions 2049-4095 (selection active), KL(llama ‖ NInfer), top-1 | mean 0.0233 (p99 0.208), 93.6%; oracle A scores 0.0226, 92.7% |
| same, KL(oracle A ‖ NInfer), top-1 | mean 0.0070 (p99 0.053), 95.4% |
| selections against llama.cpp's indexer scores of blocks 3, 32, 36, ranked rows | top-2048 overlap 99.2% / 97.1% / 97.0%; recall of llama.cpp's top 256 100% / 99.87% / 99.88% |

In blocks 32 and 36 the 2048th score lies deep in the negative bulk (95-99% of a row's scores
are at most zero), so the selection boundary falls among slots the indexer rates irrelevant and
moves with small input differences; the rows with the lowest top-256 recall (75-91%, 40 of 2048)
recur in both blocks and are hidden-state outliers (89th-97th percentile relative error against
oracle A), not selection errors; block 3, whose input is nearly llama.cpp's, recalls all of
llama.cpp's top 1024. Greedy decode runs at 99 tok/s (prose) and 87 tok/s (code), against 105 and
93 with dense attention: the DSA kernels cost about 0.16 ms per token (attention 12 us per block,
which splits over the 2048-slot list at short context as well), against about 0.06 ms dense,
and the eager forward adds 24 launches per token.

### 9.6 S6 gates on the eager forward (2026-12-19)

Both S6 gates that do not need Engine registration pass on the eager single-sequence forward
(RTX 5090, 10 GiB host pool). Chunked prefill: the 4,096-token panel teacher-forced in calls of
1, 333 and 1,024 tokens scores KL(llama ‖ NInfer) 0.0232 / 0.0232 / 0.0233 and top-1 93.3% /
93.4% / 93.6% over positions 2049-4095, and KL(oracle A ‖ NInfer) 0.0068 / 0.0069 / 0.0070; the
final hidden states of the 1- and 333-token runs differ from the 1,024-token run by a median
relative error of about 0.04 (p99 0.3-0.4), inside oracle A's own spread against oracle B (median
0.086, p99 0.50).

Retrieval (`tools/parity/mistral5_nano/needle.py`): a passphrase sentence is placed at a given
depth of repository text, the chat request asks for it at reasoning effort low, and the greedy
answer must contain it. 4,096-token prefill chunks:

| prompt tokens | depths | found | prefill | answer |
|---|---|---|---|---|
| 32,379 | 0.1, 0.5, 0.9 | 3 / 3 | 36.7 s | short reasoning, then the passphrase |
| 129,429 | 0.5 | yes | 160 s | quotes the needle with its neighbouring table rows |
| 259,491 | 0.5 | yes | 338 s | the passphrase alone |
| 608,649 | 0.5 | yes | 833 s | the passphrase alone |
| 1,038,759 | 0.5 | yes | 1,572 s | the passphrase alone |

At 1M tokens expert file reads take 1,089 s of the prefill: with the 10 GiB host pool, 6,089
records live in neither tier. `ninfer_dsa_bench` (cold L2, last W slots of a C-token lane) puts
the indexer's share below that:

| Op | C=32K | C=128K | C=1M |
|---|---|---|---|
| select, W=1 | 33 us | 66 us | 399 us (20% of the DRAM roof) |
| attention, W=1 | 20 us | 20 us | 22 us |
| select, W=4096 | 7.0 ms | 33.5 ms | 284 ms (15.5 TFLOP/s) |
| attention, W=4096 | 1.4 ms | 1.4 ms | 2.1 ms |

A 1M prefill spends about 290 s in selection across the eight attention blocks; at 128K it is about
4 s of 160 s, and expert file reads take 27 of 37 s at 32K and 118 of 160 s at 128K. The score row
workspace (32 MiB) holds 8 queries at 1M, so `stream_score_kernel` rereads every index key once per
8 queries (397 us a chunk, two thirds of the time) and `select_kernel` runs 64 CTAs (201 us a
chunk). At decode the DSA Ops cost about 0.4 ms per token at 32K and 3.4 ms at 1M; the drop from
99 tok/s at short context to 58 / 66 tok/s at 32K / 128K is expert file reads (1,046 and 2,356
during decode, 0.66 of 1.22 s and 1.48 of 3.02 s), not attention.

### 9.7 S7 MTP drafter (2026-12-19)

**Artifact.** The converter keeps `mtp_layers.0.*` (recipe `-v2`): the input projection
`[3072,6144]` as MXFP8, the attention, indexer, router, latent and shared-expert objects as their
trunk counterparts, and the 512 MTP experts as routed layer 28 of the same record bank
(`[14848,768,4096]`, 56.5 GB in all; `docs/maintainer/mistral5-nano-artifact.md`). The residency
caches them like the trunk's.

**State.** With the drafter the GDP pool holds `kVerifyWidth` = 4 snapshot slots per lane after the
lane slots (28.4 MB each). The shared DSA pool gets a ninth plane set: the MTP head's FP8 K/V and
indexer-key rows. The harness measured FP8 MTP KV at 2.700 tokens per round against 2.694 for BF16
(oracle A, both chains, 1,432 tokens). Each lane also holds its pending hidden column BF16 `[3072]`. The continuation
image appends that column and the lane's adaptive evidence; a Checkpoint image drops the evidence.

**Round.** `Forward::speculate` runs, for B rows and K drafts:

1. Draft phase (K > 0): the seed row, the stem over (pending hidden, anchor) at `n - 1`, through
   attention, MoE, the output norm and an argmax of the BF16 head; then depth steps at `n .. n + K
   - 2`, each feeding back the normed output with the previous draft.
2. Verification: K + 1 columns per row (ids from `speculative_prepare_verify_ids`, slots `n + j`
   for valid columns, padding past the row's extent), GDP and convolution states written to the
   snapshot slots, so the lane slot keeps its pre-round state.
3. Acceptance: `speculative_accept_greedy_drafts` with one-hot drafts (or `sample` at K0), then
   `token_logprobs` over the licensed columns.
4. History rows: the stem and K/V/indexer-key projections only, for the verified columns, paired
   with the previous column's hidden state (the pending column for column 0, which the seed row
   already wrote when K > 0).

`settle_round(counts)` copies snapshot `c - 1` into the lane slot (two row-copy launches for every
GDP block: `LinearAttentionStatePool::copy_slot_2d`), and the column's tail logits and hidden
column into the lane. A count of 0 changes nothing. Prompt chunks write the history rows for
their columns the same way; scoring skips them. The MoE call is typed `ExpertTraffic::Decode`
(decode, verification and draft) or `Prefill`; only decode traffic promotes records.

**Picker.** The shared online picker with Program-wide hop hazards and one probe round in 32 (the
Qwen4 primary's mode). The per-request pooled Beta model without probes stalled at K0 once a
batch size's modelled K3 time exceeded its prior expectation: a K0 round yields no trial, so no
evidence ever moved it.

**Numerics.** Teacher-forced on the harness's greedy chains (the S1 prose and code prompts,
1,430 rounds drafting from every generated position, fixed K3): 2.689 tokens per round, depth
acceptance 75.9 / 72.6 / 68.7%, against the harness's 2.700 and 76.6 / 72.3 / 68.6% (oracle A,
FP8 MTP KV). Greedy speculative decoding reproduces the solo greedy tokens alone and at C3.

**Speed (C1, 512 tokens, prose and code prompt at reasoning effort low, 8 GiB host pool: 7,248 of
14,848 records in VRAM).**

| configuration | greedy tok/s | sampled tok/s | tokens per round |
|---|---|---|---|
| `--spec none` | 89.2 | 89.6 | 1 |
| fixed K3 | 85.3 | 83.7 | 2.42 (greedy) |
| adaptive K0-3 | 86.6 | 86.3 | K0 after 8 bootstrap rounds |

A K3 round costs about 2.5 plain steps: its four verified tokens route to about four times the
distinct experts of one token, and about half the records sit in host memory behind mapped reads.
The picker therefore settles at K0, about 3% below `--spec none`, mostly the bootstrap rounds.
Drafting pays only once a verification round's expert traffic grows much more slowly than its
width (S8: prefetch of the routed set known one block ahead, wider promotion, or more records in
VRAM). Section 9.8 measures the full pinned pool, where drafting pays.

### 9.8 S8 decode speed with the full pinned pool (2026-12-19)

Measured with every record outside VRAM pinned (7,474 VRAM slots, 7,394 host slots; nothing else
large on the host), RTX 5090, C1, greedy, 512 tokens of a code-and-prose answer at reasoning
effort low, `--max-context 4096`.

| configuration | before S8 | control transfers on SMs |
|---|---|---|
| `--spec none` | 148.6 | 151.4 |
| fixed K3 (2.42 tokens per round) | 165.5 | 174.8 |
| fixed K1 (1.71) | 174.0 | 181.9 |
| adaptive K0-3 (2.19) | 176.5 | 185.7 |

With the whole remainder of the bank pinned, a verification round's host records cost one
PCIe crossing each and no file read, so drafting pays: adaptive MTP is 23% above `--spec none`.

**Control transfers.** A K3 round's trace (Nsight Systems) showed the GPU idle for 2.7 ms of a
14.0 ms round, always just before an MoE call. A copy engine serves one direction's DMAs in
order, so the 4 KiB expert-table upload waited behind the call's 3.2 MiB promotions (about 60 us
each) and the routed-id readback behind the evictions. The ids are now written to the pinned host
buffer, and the table and deferral slots read from pinned staging, by the row-copy kernel on the
compute stream; evictions run on their own device-to-host stream, and a stream waits for an
eviction only when it reads a host slot that the eviction fills or reuses the VRAM slot it freed.

**Where a K3 round goes (13.3 ms).** Verification 9.6 ms, of which 1.7 ms waits for promotions
the mixer window (about 80 us between a route and its experts) does not cover: a call that
promotes three records needs 180 us of PCIe. The three draft steps take 3.7 ms, of which the BF16
draft head is 2.85 ms; the NVFP4 draft head (Section 8) addresses that.

**NVFP4 draft head (S7c).** Recipe `-v3` adds `mtp/draft_head`, an NVFP4 copy of the output head
(0.38 GiB) by the shared two-level max-abs encoder; verification keeps the BF16 head. Linear
registers it as an A16 problem (GEMV at T=1, streaming MMA above): 295 us at T=1 (86% of DRAM
bandwidth) and about 360 us at T=2-12, against 950 us for the BF16 head. Acceptance is unchanged:
2.47 tokens per fixed-K3 round (148/98/58 accepted at depths 1-3) against 2.42 with the BF16 head.
The recipe also fixes the record bank's direct-I/O alignment in the layout: the
`moe-expert-tiles-ungated-v1` layout registers 4096-byte alignment, which the bank had held only
by the sizes of the objects before it.

**MTP placement.** Startup placement ranks the MTP layer's 512 records first when the drafter runs
(every draft step routes through it) and last when it does not. Placed in record order they started
in host memory, so the first draft rounds promoted most of their experts, and the picker's
round-time model learned K2 and K3 from those cold rounds and settled at K1.

| configuration | control transfers on SMs | + NVFP4 draft head | + MTP placed first |
|---|---|---|---|
| `--spec none` | 151.4 | 151.0 | 150.9 |
| fixed K3 | 174.8 | 205.4 (2.47) | 204.8 (2.47) |
| fixed K1 | 181.9 | 195.0 (1.72) | 194.5 (1.72) |
| adaptive K0-3 | 185.7 | 192.2 (1.74, mostly K1) | 210.8 (2.25, mostly K2) |

**Batched draft layout.** The draft steps wrote each step's argmax step-major while the
verification Ops read drafts row-major (`[K,B]`, row b's drafts at b*K); the two agree only at one
row or one draft, so C1 and K1 were unaffected and every batched K2/K3 row was scored against
mixed rows' drafts. Verification rejected them, so the output stayed the greedy continuation and
only acceptance fell: the Program test's three batched lanes accepted 12 of 97 drafts in 14 rounds
before, 33 of 41 in 5 rounds after (the solo lane 11 of 14). The test now fails a prose row that
accepts under half the solo lane's drafts.

**Next-block route prediction (study, reference trunk, oracle A, the S1 prose and code chains,
1,612 tokens).** Applying MoE block b+1's shortcut reader and router to block b's start streams
recovers 70.8% of block b+1's top-10 with ten guesses, 83.1% with sixteen and 87.0% with twenty
(worst block 55-65%); from block b's post-mixer streams 74.0 / 85.6 / 88.7%.

**Next-block prefetch (measured, rejected).** An engine prototype ranked the next MoE block's
experts at every decode-width MoE block (that block's shortcut read and router over the current
streams, then the 16 best keys per token) and, after the block's own prepare, promoted the
best-ranked host records of the next block, at most L per call, each with its eviction; a call
waited only for the prefetch copies it read. The predictions are good: 70-77% of prefetched
records were routed, and at L = 1 demand promotions fell by 40% (L = 4: by two thirds). C1 greedy
decode, 96 spare slots (20 measure the same):

| configuration | `--spec none` | fixed K3 |
|---|---|---|
| no prediction | 150.4 | 205.2 |
| prediction, L = 0 | 141.8 | 200.1 |
| L = 1 | 141.3 | 200.4 |
| L = 2 | 138.6 | 192.6 |
| L = 4 | 135.1 | 168.7 |

The prediction costs 6% at K0 and 2.5% at K3 on the compute stream, and prefetching recovers
none of it: at L = 1 the traced expert-matmul stall falls from 352 to 247 us per token but compute
time rises by 48 us, and every larger L is slower. Each prefetch is a host-to-device copy plus a
device-to-host eviction (the tiers are exclusive) on copy engines that serve in order; with
prefetching the eviction queue's median delay doubles (250 to 490 us) and the promotions' p90
queueing delay triples (123 to 389 us), so the demand copies that remain wait about as long as the
prefetched ones saved. Even free prediction would leave L = 1 within 0.2% of no prediction at K3.
The prefetch therefore stays out; the decode stall is bounded by the copy engines, not by how early
records are requested.

**Wide prefill with the full pinned pool.** On the RTX 5090, the 4,096-token S1 panel
spent 888 ms of GPU kernel time in the routed expert matmuls and 178 ms in sequential GDP.
Staging the most-used host records once per MoE call reduced panel time from 1.35 s to 1.13 s
(16% lower latency) with byte-identical teacher-forced hidden states and no extra VRAM allocation.
A separate 32,379-token needle prompt retrieved the expected passphrase after 8.39 s of prefill.
An A8 expert trial on the 4,096-token panel took 1.36 s and used about 0.16 GiB more activation
and workspace memory, so prefill keeps the A16 expert route. The separate MXFP8 A8 linear and
chunked GDP routes remain open.

**Chunked GDP screen.** The 64-value GDN reuse prototype, with private FP16 interleaved Q/K
and chunk intermediates, reduced operator latency at H=24, T=4,096 from 5.84 ms to 1.13 ms
on RTX 5090 and required 435 MiB of scratch. Against sequential GDP, output relative L2 was
0.00205, but recurrent-state relative L2 was 0.000813, above the existing FP32 state limit
of 0.0000015. The prototype was rejected. The chunked route still needs a higher-precision
state update and a new accuracy and timing comparison.

**FP32 GDP prefill schedule.** Two 16-lane groups per warp each keep two value rows in
registers. This shortens the reduction and uses more SMs than the four-warp tile at Nano's 24
heads. It serves single-sequence calls at T ≥ 16 with no extra workspace. The original tile
serves smaller calls and all snapshots. At T=4,096 the Op fell from 5.85 ms to 4.30 ms on
RTX 5090, and the full pinned-pool S1 panel fell from 1.15 s to 1.10 s, with the baseline
repeat at 1.15 s. State and output pass the existing FP64 oracle bounds. The reduction order
changes rounding. Across 2,047 scored positions, mean KL against llama.cpp was 0.02329
before and 0.02351 after (top-1 93.60% and 93.11%). Against Oracle A it was 0.00699 and
0.00713 (top-1 95.36% and 95.60%). The 32,379-token needle prompt still recovered its
passphrase, with 8.01 s of prefill.

### 9.9 S10 p-less temperature (planned)

The CLI and server default p-less to T = 1.5, which the ladder benchmark
(`docs/maintainer/ladder-benchmark.md`) chose for Qwen3.8-27B as the top of a plateau from greedy
to 1.5. Nano is a different model with a different reasoning style, so S10 measures its own
plateau with the same instrument and records the result where the other models' results are.

- **Reasoning cap.** The ladder caps every trial's reasoning with `thinking_token_budget`.
  The replay mask uses the 262,144-token Tekken domain, and hypothetical and committed
  `[THINK]` / `[/THINK]` transitions share the same framing rules. A greedy Engine request with a
  one-token budget emitted IDs `34 1073 35 4440 2` and answered `56`. Nano verifies its greedy MTP
  drafts as one-hot proposals. The shared per-prefix mask exchange runs beside target verification
  for session-backed masks. One-shot masks still allow only the root, as do masked rounds with an
  active cycle exclusion. A 256-token greedy request with a 16-token cap matched K0 token for token
  at fixed K1 and K3, including the forced close. The full pinned pool on RTX 5090 gave 1.74 s
  decode at K0, 1.35 s with K1 (108 of 146 drafts accepted), and 1.29 s with K3 (156 of 297).
  A separate seeded p-less request (T = 1.0, fixed K3) closed exactly at the 16-token cap
  and accepted 77 of 148 drafts across 128 generated tokens.
- **Configuration.** `eval/configs/ladder-mistral5_nano.yaml`, derived from
  `ladder-qwen3_8_27b.yaml`: the same five families, the same 4,096-token reasoning cap inside
  5,120 output tokens (ladder positions are comparable only at a shared cap), reasoning effort
  `high` (the identity's default) stated in every request, twelve lanes, adaptive MTP, FP8 KV.
  Nano is placed by its own placement stage, so its level solved half the time per family is its
  score on the same ladder as Qwen3.8-27B's.
- **Arms.** P-less at greedy, T = 1.0, 1.5, 1.75 and 2.0 (the 27B grid; the report's quadratic
  guide decides whether another arm is needed), then a `--no-p-less-sampling` job with the model
  card's sampler (T = 1.0, top-p 1.0, min-p 0.005) on the same items. A llama.cpp reference phase
  with the same sampler is optional: llama.cpp runs Nano with its MTP head (#35028, #35052) from
  the S1 GGUF.
- **Result.** If the plateau rule recommends a temperature other than 1.5, Nano registers its own
  p-less default; otherwise the shared default stands. The results join the ladder document's
  measured results (accuracy by arm, ladder positions against Qwen3.8-27B's, throughput at each
  concurrency).
- **Order.** After S8's decode work, since the campaign is hours of twelve-lane decode and a
  faster Engine makes it proportionally cheaper; it does not depend on S9.

## 10. Risks

- **Reference fidelity.** The harness is written from a spec of an un-run reference. The golden
  run in S1 is the mitigation; without it, a systematic error shared by spec and harness would
  pass parity.
- **Host RAM.** The pinned tail (26–30 GiB) plus the KV RAM tier must fit beside whatever else
  the host runs; the RAM tier's default capacity has to account for the tail.
- **Miss cost at C > 1.** Flash-Next's hit rate fell from 98.7% at C1 to 85% at C4 with a larger
  cache share; Nano's smaller VRAM share may make concurrency PCIe-bound earlier. S8 measures it.
- **Preview weights.** The release is labelled preview; a later checkpoint may change formats,
  which the converter's exact checks would catch.

## 11. S11 selective precision for super experts (planned)

- **Identify candidates.** Collect per-layer expert routing counts and routing-weight mass on a
  representative prompt set. Use teacher-forced ablations to identify experts that make unusually
  large contributions to output quality, including experts that fire rarely but matter for a
  particular task. Rank routing frequency and quality sensitivity separately.
- **Audit their precision.** Record each candidate's checkpoint dtype, quantization group size,
  scale range and saturation. Nano ships native MXFP4 expert weights. If corresponding
  higher-precision weights are available, compare weight error and routed activation error
  against them. Widening the stored MXFP4 values preserves the same values. If the source weights
  are unavailable, record the limit on measuring or recovering lost precision.
- **Test the smallest useful subset.** With genuine higher-precision weights, keep routing and
  the rest of the bank fixed. Compare selected experts in MXFP8 or BF16 with the native MXFP4
  baseline and a same-budget, frequency-matched expert subset. Use held-out logits and task
  quality to decide whether the selected subset recovers a material gain. Measure the added
  artifact bytes, pinned RAM, VRAM, prefill latency and decode throughput on the RTX 5090
  before adopting a mixed-precision bank.

### 11.1 Precision audit (2026-12-20)

`tools/reference/mistral5_nano/expert_audit.py` audits every stored routed-expert matrix (28 x
512 records plus the MTP layer's 512, up `w1` and down `w2`) from its MXFP4 codes on the CPU in
2.5 minutes, and ranks the results against the routing counts of the S2 panels (4.44M lookups
over four panels). Its statistics equal the exact `decode_mxfp4` values field for field on a
sampled expert. Output: `/srv/bulk/ai-models/mistral5/s11/expert-audit.json`.

- **No source to recover precision from.** The checkpoint ships the routed experts in MXFP4
  only, and the model card describes an MXFP4 release of a model trained at MXFP8. Widening the
  stored values preserves them exactly, so the "test the smallest useful subset" step has no
  genuine higher-precision weights until Mistral publishes them. This is the S11 limit, and the
  decision whether to pursue S11 without them is the user's.
- **The stored format is uniform across experts.** Every block uses at least code magnitude 4
  (no block uses half the range or less), consistent with OCP floor scaling. 56% (`w1`) and 59%
  (`w2`) of blocks reach code 6, the only blocks that could have clipped, within 36-63% for every
  matrix. Zero codes are 9-10% of `w1` everywhere; `w2` is 10% in most experts, up to 81% in a
  few early-layer experts (ordinals 0-1) whose norms are ordinary, which concentrates their down
  projection on few intermediate units. 6,690 records have at least one all-zero `w1` block
  (32 input channels of a row, exponent about -60).
- **Precision statistics do not track routing.** Per-layer Spearman correlation between routing
  frequency and each statistic averages between -0.15 (Frobenius norm) and +0.13; no layer
  exceeds |0.62|. Frobenius outliers (|z| > 4 within a layer, 140 matrices) are rarely or never
  routed: the low ones are experts the panels never route (486 of 14,336 records), the high ones
  have under 0.06% of their layer's lookups. The hottest experts take up to 30x the uniform share
  (ordinal 25 expert 189, ordinal 21 expert 118) with ordinary statistics.

So the format offers no static signature of a super expert. Candidates must come from the
quality-sensitivity ablation of the first step (teacher-forced, GPU), and acting on them needs
higher-precision weights that do not exist yet.
