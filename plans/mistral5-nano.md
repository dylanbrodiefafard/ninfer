# Mistral 5 Nano target plan (2026-12-18)

Bring-up plan for `mistralai/NemoChonk-Nano-95B-A7B-Preview` ("Mistral 5 Nano", released
2026-12-17, Hugging Face revision `8b1fcd46`) on one RTX 5090. The model's mathematics is in
[`mistral5-nano/reference-spec.md`](mistral5-nano/reference-spec.md), the oracle definition this
plan builds on; this file holds the decisions, budgets and stages. It is a temporary plan: an
artifact contract and a model document replace it as stages land.

## 0. Status

Planning. No code, artifact or download exists yet. Settled so far:

- MTP execution is supported for this identity (user decision, 2026-12-18; Section 8).
- Routed experts stay in their native MXFP4 format; nothing in the expert bank is re-quantized
  (Section 4).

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

## 2. Reference implementation

Mistral's vLLM fork `mistral/Mistral5-NemoChonk-Preview` (`vllm/models/mistral/mistral_large5/`)
is the only implementation. Its fast paths target SM90/SM100 (FlashMLA, CuTe-DSL, DeepGEMM), and
it needs the whole model in device memory, so it cannot run on the 5090 without CPU offload. The
plan does not depend on running it: S1 builds an independent PyTorch harness from the spec. One
golden run of the fork (rented H100/H200, or `--cpu-offload-gb` here if it fits in 60 GiB of host
RAM) is the external check on that harness; if neither is practical, S1 states the harness's
validation as its limitation.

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
| routed experts | `moe_experts`, NVFP4/F3 records, SwiGLU, H 2560/2048 | MXFP4 records, no gate, clamped ReLU², H 768 I 4096, weights after GEMM2 | add codec `Mxfp4G32` (E2M1, UE8M0 per 32) and a non-GLU activation profile; register the geometry |
| routing | `moe_route`: softmax top-k, shared-gate row | sigmoid, score-space bias for selection only, renormalize, x3.16, no shared gate | add a routing rule to the Op |
| latent path | `linear`, `rmsnorm` | 3072 -> 768, RMSNorm 768, 768 -> 3072, BF16 | register shapes; candidate for fusion into the expert Op later |
| MXFP8 linears | FP8 row-scaled (`FP8_E4M3FN_ROW_BF16S`) | E4M3 with UE8M0 per 1x32 along K, dynamic per-32 activation quantization | new tensor format `FP8_E4M3FN_G32_UE8M0` and linear route (`kind::mxf8f6f4` at prefill widths, dequantize to BF16 for decode); the per-32 scales cannot be folded into row scales exactly |
| GDP recurrence | `gated_delta_net` (dk = dv = 128, GQA) | dv 64, three rank-1 updates per token, decay once, read once | new decode Op `gated_delta_product`; prefill uses the chunked GDN over the interleaved 3T sequence (the reference's own method), which needs dv 64 support |
| GDP output | `gated_rmsnorm` (norm, then gate) | gate, then RMSNorm over groups of 64 | add the gate-then-norm order |
| GDP input | `gdn_input_proj` with convolution, `causal_conv1d_silu` | `[16896+1536,3072]` BF16 projection, conv over 16896 channels | register the shape; fuse as Flash-Next's FP8 GDN projection does |
| residual | `hyper_connection` (Qwen4 HC: rank-projected mixing) | three-stream sigmoid read + RMSNorm, per-stream retention write | new small Op pair, fused with RMSNorm and the MXFP8 activation quantization where the next linear is MXFP8 |
| sparse attention | `qsa` (2 KV heads, RoPE, indexer scores blocks of 4 tokens) | 1 KV head, no RoPE, per-token indexer with learned head weights and LayerNorm, FP8 KV and indexer keys | decide in S3 after reading `qsa`: parameterize where the paged state and the sparse GQA kernel fit, add a per-token indexer select |
| head | BF16/FP8 projection with FP32 accumulation | FP32 head | BF16 weights with FP32 accumulation over the BF16-rounded hidden; S2 measures the difference against the FP32 head |

## 4. Numeric formats

The checkpoint fixes most of this; quantization choices exist only where the reference serves
BF16.

| Tensor class | Format | Basis |
|---|---|---|
| routed experts (main and MTP) | MXFP4 record, exact repack of the checkpoint bytes | trained with MXFP4 fake-quant; conversion to NVFP4 is inexact (sampled w1 scale exponents span 2^-63..2^-5, about 2% of blocks outside one tensor's E4M3 window) |
| attention q/k/v/o, indexer `wq_b`, shared experts, dense FFNs, `mtp_linear` and MTP attention/shared expert | `FP8_E4M3FN_G32_UE8M0`, quantized from the BF16 master weights with the stored power-of-two scales (round to nearest even) | the reference serves exactly this (MXFP8 W8A8) and Mistral states MXFP8 training; the BF16 values are not on the FP8 grid (6% exact), so this is the served function, not a lossless copy |
| GDP projections, latent down/up, router, indexer `wk`/`weights_proj` | BF16 to start; S2 may choose FP8 row-scaled GPTQ for the GDP projections | served BF16 by the reference, no trained FP8 grid |
| output head | BF16 to start; S2 may choose FP8 | served in FP32 |
| token embedding | BF16, mapped host memory | as Qwen4 |
| sparse-MQA KV | FP8 with power-of-two scale per 128 values, the trained format (5,280 B per token with indexer keys) | NVFP4 KV (3,360 B per token) is the product default elsewhere; S2 A/Bs it, and it is adopted only if quality holds |
| MTP KV | BF16, as the reference | 1,156 B per token |

Expert activations: the reference uses MXFP8 activations on SM100 and BF16 on SM90. Decode and
verification use the A16 profile (MXFP4 code x 2^e is exact in BF16); prefill may use A8
through `kind::mxf8f6f4` with both scale vectors UE8M0. The mixed E2M1 x E4M3 operand form of
that instruction is to be confirmed against the PTX ISA in S3.

The quantization study (S2) therefore covers only: FP8 for the GDP projections (3.67 -> 1.84
GiB) and the head (1.50 -> 0.75 GiB), NVFP4 against FP8 KV, and the activation profile of the
MXFP8 linears. Each saved GiB holds about 320 more expert records in VRAM, so S2 weighs KL
against the measured hit-rate gain, not against bytes alone.

## 5. VRAM budget (estimate): C4, 256K shared context, FP8 KV, MTP on

| Item | GiB |
|---|---:|
| CUDA context and driver [est] | 0.60 |
| GDP projections, BF16 | 3.67 |
| attention and indexer, MXFP8 | 0.22 |
| shared experts and dense FFNs, MXFP8 | 0.97 |
| latent projections and router, BF16 | 0.33 |
| output head, BF16 | 1.50 |
| MTP dense weights | 0.08 |
| sparse-MQA KV, 256K x 5,280 B | 1.29 |
| MTP KV, 256K x 1,156 B | 0.28 |
| 4 lanes: GDP state and convolution 28.4 MB each, verification snapshots [est] | 0.50 |
| workspace [est] | 1.60 |
| CUDA graphs [est] | 0.35 |
| **allocated before experts** | **11.39** |
| **expert slots (fixed and flex)** | **20.45** |
| **total** | **31.84** |

20.45 GiB holds about 6,570 of the 14,848 records (43%: 28 x 512 main plus 512 MTP, 3,342,336 B
each, 46.2 GiB in all). FP8 GDP projections and head would raise that to about 7,400 (50%).
Every value marked [est] is replaced by S8's measured layout, as on Qwen4 (§9.15 there).

## 6. Expert residency

The whole bank does not fit in VRAM, and this host cannot pin all of it in RAM either: 60 GiB
total, about 14 GiB used by other processes on 2026-12-18. Flash-Next without the helper pins
every record in host memory and caches copies in VRAM; that needs 46.2 GiB of pinned RAM here.
Nano therefore keeps **one durable copy per record**, the rule Flash-Next already applies in
helper mode:

- **Fixed VRAM slots** hold the hottest records by a compiled placement prior (decode and
  verification lookup counts from `--expert-route-profile` snapshots, as Qwen4's prior). The MTP
  bank is in this set by construction (every drafted token uses it).
- **Pinned host tail** holds every other record once (about 26–30 GiB depending on the fixed/flex
  split), device-mapped, so a miss never waits for the host: `moe_experts` reads a non-resident
  record through its mapped address at PCIe rate (Flash-Next measured 52.9 GB/s on Gen5 x16;
  this 5090 reports a Gen5 x16 link).
- **Flex VRAM slots** cache tail records, filled by Flash-Next's admit/fill/commit Ops with its
  GCLOCK policy. Flash-Next's simulation shows recency dominates (93.9% hits at C1 with 40% of
  its bank cached), and its measured Gen5 hit rate was 98.7% at C1 and 85.1% at C4.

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

## 7. Frontend and serving

The Qwen3.6 frontend does not apply. Nano needs its own: the Tekken tokenizer (`tekken.json`),
Mistral's chat template with system prompt, `reasoning_effort` low/high/max, the reasoning
parser and the tool-call parser, all checked against the fork's tokenizer and parser behaviour
(`--tokenizer-mode mistral`, `--reasoning-parser mistral`, `--tool-call-parser mistral`). Serving
maps OpenAI and Anthropic requests onto them, with the external-contract schema tests that
implies.

## 8. Drafter

No DFlash2 companion exists for Nano, so its built-in MTP head is the drafter (user decision,
2026-12-18). This changes the product contract for this identity only: the 27B and Qwen4
identities keep MTP disabled, and `AGENTS.md`, `README.md`, `docs/cli.md` and Engine admission
change together when S7 lands.

The MTP layer is applied three times on one residual stream: step input
`mtp_linear([norm_e(embed(next token)); norm_h(h)])`, where `h` is the target's final normed
hidden for the first step and the previous step's output afterwards (inferred from the module's
return value; the fork's proposer is to be read in S1 to confirm). It owns a sparse-MQA BF16 KV
cache over all prior positions, so prefill runs it over the prompt. Its forward is new code built
from the same layer Ops; the speculative round, verification, commit and the shared adaptive
picker (choosing K0–K3) are reused. The Qwen3.6 MTP implementation (`mtp_impl.h`) does not apply.

## 9. Stages

| Stage | Work | Gate |
|---|---|---|
| S0 | Download the checkpoint (63.3 GB) to `/srv/bulk/ai-models/mistral5`; read the fork's MTP proposer and tokenizer/template code; read `qsa` and decide the sparse-attention Op split | spec Sections 6 and 8 updated with what the reading settles |
| S1 | Layer-streamed PyTorch reference harness from the spec (served-function oracle A: MXFP8 linears, exact MXFP4 experts; and BF16 oracle B): teacher logits, residual dumps, route counts, MTP acceptance | harness reproduces the fork's logits on a short panel (golden run, Section 2), or the limitation is recorded; perplexity and generation sanity |
| S2 | Format study (Section 4): FP8 GDP projections and head, NVFP4 against FP8 KV, MXFP8 activation profile | paired KL, top-1 and perplexity against oracle A on held-out panels; hit-rate effect from S1 route traces |
| S3 | Ops of Section 3.1 at Nano shapes | independent FP64 oracle per Op, exact codec oracle for MXFP4/MXFP8, compute-sanitizer memcheck and racecheck on new kernels, `tools.kdev` speed sanity |
| S4 | Extract the routed-expert residency from `src/targets/qwen4` into a shared module; add single-copy placement without a helper and the block-start fill window | Qwen4 greedy output and continuation tests bitwise identical; Flash-Next likewise on a machine with its artifact (none here); Nano residency unit tests |
| S5 | Artifact contract, converter (exact MXFP4 repack, MXFP8 quantization from the stored scales), binder, identity registration, frontend (Section 7) | exact codec oracle on every converted tensor class; binder contract tests; the real artifact binds; tokenizer and template goldens from the fork |
| S6 | Text path | teacher-forced parity against the harness on the same weights; chunked prefill against single steps; retrieval at 32K, 128K, 260K, 600K and 1M |
| S7 | MTP drafter (Section 8) and the contract change | fixed-K output identical to adaptive at the same width; rejected rounds leave state byte-identical; retained, RAM and SSD continuation round trips; MTP acceptance against the harness |
| S8 | Measure workspace and graph memory, finalize fixed/flex split, placement prior, KV default | Section 5 table replaced by measurement; p-less decode speed at C1–C4 and prefill at 4K–128K |
| S9 | Serving: reasoning effort, tool calls | fork parser goldens; OpenAI and Anthropic schema tests |

Vision is not in this plan; it can follow S9 as its own stage if wanted.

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
