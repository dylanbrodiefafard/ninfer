# DeepSeek-V4.1-Flash GSQ-RCO Coder: implementation plan

This plan is temporary. It belongs to branch `deepseek-v4.1-flash` (from `qwen3.8-flash-next` at
`da9536d67`) and covers a third NInfer identity, `deepseek-v4.1-flash/gsq-rco-coder`:
DeepSeek-V4.1-Flash-1017 as ISTA-DASLab ships it in `DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF`,
on the RTX 5090, brought up first with a pinned host tail and then with one R9700 expert helper
and later two. When the identity registers, its stable content moves into `AGENTS.md`, the user
documents and two new maintainer references (§1.3); this file is then removed.

This revision answers two reviews of the first version (`f900db85d`) and records the user's
decisions on them; §10 maps every finding to its resolution.

Inputs, read in full and cited by tag:

- **[MODEL]** `out/sol/deepseek-v41/model/README.md`: forward math, KV, Engram, DSpark, chat
  encoding, the reuse map and open questions. Its own sources ([REF] DeepSeek's `inference/` code at
  `08c8657f`, [TR] the technical report, [LCPP] llama.cpp, [DSPARK] arXiv 2607.05147) are cited
  through it, as "[MODEL] §n item m".
- **[FMT]** `out/sol/deepseek-v41/formats/README.md`: the tensor inventory, GGUF codec bit layouts,
  kernel design input, GSQ/RCO, placement and the Engram tier.
- **[FN]** The Flash-Next target (`src/targets/qwen3_8_flash_next`) and its maintainer documents
  (`docs/maintainer/qwen3.8-flash-next-*.md`), `src/ops`, and the HIP and mailbox code in `src/core`.
- **[HF]** Facts fetched for this plan on 2026-11-29 from the Hugging Face API: the base repository's
  `model.safetensors.index.json` and file tree at revision
  `08c8657f02291e11b6f6b63e0e16014f8e748518`, the safetensors headers of its shards 44 to 46
  (HTTP Range reads), and the file list of `neuralll/DeepSeek-V4.1-Flash-1017-GSQ-RCO-DSPARK-GGUF`.
- **[RC]** `out/sol/deepseek-v41/review-correctness.md` and **[RA]**
  `out/sol/deepseek-v41/review-alternatives.md`: the two reviews of `f900db85d`.

GB means 10^9 bytes and GiB 2^30 bytes. "C" is the number of concurrent decoding requests, "T" the
number of token columns in one forward, and "W" the number of columns per lane (K drafts plus one).

## 0. Outcome and key decisions

1. **Identity.** `deepseek-v4.1-flash/gsq-rco-coder`, text only. Its weights are ingested
   losslessly (value-exact) from the GGUF: the records are re-laid out and IQ1_M's scale is
   extracted, but every decoded weight equals the GGUF's. Every GSQ/RCO-learned value is in the
   stored bits ([FMT] §4 items 20–21), so lossless ingest preserves the published weights.
2. **Measurement first.** Stage M0 (§8.1) measures the inputs that decide the speed case before
   any production kernel is written: DSpark acceptance, routing skew and verify-column route
   correlation from llama.cpp dumps (llama.cpp is a development and measurement tool only), the
   fixed per-layer cost calibrated against Flash-Next,
   prototype IQ and Q5_K kernels on both GPUs, and a p-less re-baseline of Flash-Next at C4 and
   C8. Its exit criteria (§8.1) decide whether S1–S5 start.
3. **Bring-up without a helper.** The first token stream runs on the 5090 alone with a static
   placement: the hottest 24.7 GB of experts in 5090 fixed slots and the other 41.3 GB in a
   pinned host tail. That is about 30–50 tok/s at C1 (§7.4), enough for the model gate, a CLI
   stream and helper-off Engine, sanitizer and ASan runs, and it doubles as the second measurement
   vehicle: it re-measures routing, acceptance and fixed cost on NInfer's own traffic (§8.1).
   Helper rounds with one R9700 follow for bring-up (S7c). The deployment requirement is the
   [S12j pair](#s12j-two-helper-program-and-adaptive-layer-balance); the earlier layouts are
   development controls, not optimization targets.
4. **Formats.** Four GGUF codecs become registered NInfer formats: `GGML_IQ1_M`, `GGML_IQ2_XXS`,
   `GGML_IQ2_XS` and `GGML_Q5_K`. Q8_0 maps losslessly onto the existing `W8G32_F16S`. The Engram
   table becomes an external IQ4_NL row file, as Flash-Next's n-gram table is. The DSpark
   drafter's formats are decided by M0 (§3.2): the OCP formats `MXFP8_E4M3` and `MXFP4_E2M1` for
   exact drafter ingest, or the registered `E2M1G16_E4M3FN` and `FP8_E4M3FN_ROW_BF16S`.
5. **Arithmetic.** Every GGUF-coded matrix runs as exact integer weights with int8 activations
   quantized per 32 (A8). A8 is NInfer's chosen implementation profile, qualified against the
   exact oracle (§6). It is not known to be the profile of the published scores: the ISTA card
   does not say which engine produced them (it gives llama.cpp run instructions and names Strata
   as optimized together with the builds), llama.cpp itself mixes profiles (batched IQ1_M through
   dequantize plus FP16 cuBLAS, CPU-resident experts against Q8_K activations), and [REF]
   quantizes activations to FP8 E4M3 per 32 ([RC] H2).
6. **Prefill (D1, decided).** Full prefill follows the reference code and remains the default.
   Decoder bounded replay is DeepSeek's trained-for 8B-active prefill, with 16B-active decode
   unchanged ([TR] pp. 19–20). Replay is opt-in until qualified on this pruned build (S33, §8.4);
   it is then a candidate default with the user's approval (§4.3).
7. **Speculation.** DSpark is the speculation path. Its proposal law at each hop is the softmax at
   the calibrated draft temperature over the 16 top candidates of its logits, recorded exactly in
   the accept Op's selector layout, so block verification keeps the target distribution (§3.3).
   Its weights come from the base checkpoint's shards 44–46 (7.93 GB of `mtp.*`). Its VRAM is a
   budget against expert slots, not a fixed artifact: M0 ranks exact ingest, a pruned expert set,
   registered formats and the Lucebox draft by acceptance per GB (§3.2). Until DSpark works, the
   identity runs without speculation; there is no throwaway fallback drafter.
8. **State.** Request state is small: 890 B/token of global KV plus 5.6 MB per lane. v1 keeps
   retention in VRAM and defers every RAM and SSD KV tier. The sizing model uses 131,072 tokens
   of context. At that context, `auto` capacity is 1,572,864 tokens
   (1.40 GB) at C12 or 2,097,152 tokens (1.87 GB) at C16 (§4.2).
9. **Expected speed** (model, §7; final two-helper layout with time-balanced helpers, DSpark at
   per-hop acceptance 0.70, +25 µs fixed cost per layer, against one provisional p-less Flash-Next
   curve): about 219 tok/s at C1 and 737 at C12, **0.81** of Flash-Next weighted by decode time
   share, in a range of **0.58 to 1.07** over acceptance 0.55–0.80 and fixed cost 0–65 µs per layer.
   The interim one-helper layout is about 175 tok/s at C1 and 0.62 weighted. Without speculation
   C1 is about 134–138 tok/s, so DSpark is required for the goal. The first version's 0.90 rested
   on a fixed cost below Flash-Next's measured one, a lane-split policy Flash-Next does not use and
   a mixed baseline; M0 replaces the central inputs with measurements.
10. **Shared machinery.** Four pieces that DeepSeek shares with Flash-Next move out of the
    Flash-Next and Qwen3.6 packages into shared owners, with their current users moved onto them:
    the core paged row store, the executor frontend types, the expert-offload runtime and the
    speculative policy and calibration (§5.4). The Engine executor takes its frontend types from
    the target instance.
11. **Constrained output (D7, decided).** JSON-schema, `json_object` and grammar-constrained
    output and schema-constrained DSML tool calls are in v1, as stage S7d after the Engine works
    (S7b). S7d starts from every correctness and speed fix Flash-Next's grammar path needed and
    proves each with a test on DeepSeek's tokenizer (§4.7). The S8 frontend code already builds
    token masks over DeepSeek's vocabulary through the shared grammar owner, so S7d adds the DSML
    tool syntax and the Engine wiring without redesigning either.

## 1. Contract changes

### 1.1 `AGENTS.md` product contract

Apply the two-helper requirement at S10b admission and the opt-in placement clauses only as
[S12j](#s12j-two-helper-program-and-adaptive-layer-balance) qualifies them.

Replace the second sentence of the first paragraph ("Flash-Next alone may use one optional
startup-selected gfx1201 expert-compute helper, ...") and the sentence "Two identities are
supported." with:

> Flash-Next may use one optional startup-selected gfx1201 expert-compute helper, and
> DeepSeek-V4.1-Flash requires two, as described below; this is not a general ROCm port or
> multi-GPU Engine. Three identities are supported.

Insert after the Flash-Next paragraph (before "The workload is one NVIDIA primary"):

> The third is `deepseek-v4.1-flash/gsq-rco-coder`, text only: DeepSeek-V4.1-Flash-1017 as
> ISTA-DASLab's GSQ-RCO Coder GGUF quantized and pruned it (192 of 384 routed experts per layer),
> ingested losslessly, with GGUF IQ1_M, IQ2_XXS and IQ2_XS routed experts and Q5_K, Q8_0, BF16 and
> FP32 dense tensors, which run with int8 activations quantized per 32. It requires two
> `--expert-helper-pci` gfx1201 helpers in a HIP-enabled build and its external IQ4_NL Engram table
> (`--ngram-table`), of which `--ngram-ram-capacity` (default 4 GiB) keeps the table's
> highest-ranked rows in unlocked host RAM. Each routed record has exactly one durable copy, in a
> primary fixed slot or a helper bank slot. Startup requires a feasible all-VRAM placement
> balancing the three cards' per-layer busy times. Static is the default. Once qualified, opt-in
> placement may dispatch additional VRAM copies by layer and shape, lend wholly unreserved KV
> extents to reclaimable mirrors, and reallocate durable copies to reduce per-layer completion
> time. There is no host expert tier. Greedy output need not repeat across batches, load or
> request history: serving-side assignments can depend on co-batched routes, KV occupancy and
> the residency established by earlier requests. The primary retains
> embedding, hyper-connection mixing, attention, Engram injection, routing, shared experts, the
> head, drafting and all request state. Each helper returns its FP32 partial rounded to BF16;
> the primary adds the present hot then cold partial to its unrounded local partial in FP32,
> omitting an absent partial rather than adding zero. Request state has model-defined formats:
> FP8 sliding-window rings and compressor, Engram and
> drafter histories in per-lane slots, and FP4 compressed-KV and index-key rows in its paged pool,
> sized by `--kv-capacity` (at most 3,000,000 tokens; `auto` reserves
> `max_concurrency × ceil(max_context / 64)` pages and rejects totals above 46,875 pages);
> `--kv-dtype` accepts only its default `nvfp4`. Prefill runs the full forward of all 40 layers in
> sub-chunks of at most 4,096 tokens and is interrupted only at 16,384-token super-chunk
> boundaries. It serves one to sixteen requests under the same Engine scheduling, retains idle
> lanes in VRAM for exact-prefix reuse at the current frontier, and supports disposable turns; an
> opt-in RAM tier (SSD behind it) stores retained lanes before their release (S21b); it has no
> idle-timeout eviction, live suspension or context checkpoint, and reserves output KV to
> completion. Its optional DSpark companion, converted from
> the base checkpoint's `mtp.*` tensors, enables chain-only K1–5 speculation with block
> verification of its recorded 16-candidate proposal law under the running placement's measured
> per-batch table; without it the identity runs without speculation. Reasoning effort is the
> model's numeric budget (`low` and `medium` 50, the default; `high` and `xhigh` 75; `max` 100;
> `none` disables thinking). Reasoning-token budgets, cycle escape and the shared generation
> recovery apply; framing repair does not exist for this identity. JSON-schema, `json_object` and grammar output constraints and declared
> tool schemas constrain decoding through the shared token-grammar owner over the identity's
> vocabulary, on ordinary and DSpark rounds, with the Flash-Next whitespace, counted-string and
> mask-overlap contracts. It rejects Vision, DFlash2, MTP, sparse or Sage attention and
> context-checkpoint options.

In "The workload is one NVIDIA primary, at most that one startup-selected helper, ...", replace
"at most that one startup-selected helper" with "the startup-selected helpers (up to one for
Flash-Next and exactly two for DeepSeek-V4.1-Flash)". At the reasoning cap, a detected cycle or
any committed cycle exclusion in the attempt prefers a funded ordinary repeated-reasoning retry.
Every replacement refunds discarded reasoning against both allowances even if it streamed, and
unpublished answer and tool tokens against the output allowance, not against completion usage.
It re-funds its completion reservation at the refunded
size, subject to the context limit and peer entitlements. Otherwise the policy forces the native
close, preserves published analysis and forbids ordinary clean retries. A selected
tool-cycle intervention then nudges in native DSML with tools enabled and no new reasoning. If the
replacement repeats and is not allowed to publish, the terminal tool-free attempt is the last
resort. Cycle escape remains active; DeepSeek has no framing replay repair.

The DSpark format clause is added when M0 settles §3.2: "(MXFP8 matrices, MXFP4 experts, BF16
Markov and confidence heads)" for exact ingest, or the registered formats otherwise.

### 1.2 Ownership table

Add a row:

| Module | Owns | Must not own |
|---|---|---|
| `src/targets/deepseek_v4_1_flash` | the DeepSeek-V4.1-Flash identity, binder and `LoadedModel`; its frontend (byte-level BPE tokenizer with the `joyai-llm` pre-tokenizer, the `encoding.py` chat format, reasoning effort, DSML tool-call and reasoning output semantics); its Program (Forward, State, the compressed and indexed attention schedule with source/consumer layer roles, hyper-connection mixing, Engram reader and row feeder, placement inputs and helper round shapes, DSpark); and its `EngineProgram` | Qwen3.6 frontend or family Program types, the Engine scheduler, KV-tier machinery it does not run, speculative policy or calibration machinery; Ops remain in `src/ops` |

Change these rows:

- `src/core`: add "the paged external row store (O_DIRECT whole-page reads, I/O pool, set-associative
  row cache and RAM tier, with no row codec)" to *Owns*.
- New row `src/runtime/expert_offload`. *Owns*: the target-neutral expert-offload runtime, that is
  the helper set and its lifecycle, round submission and join, bank, slot and side directories,
  adaptive residency movement and its policy, primary mirrors and flex refill, parameterized by
  per-layer record byte classes, expert counts and a target-supplied record value. *Must not own*:
  model mathematics, record codecs, routing formulas, a scheduler of its own, or Flash-Next's F3
  tail weighting, flex value and KV-extent lending, which stay Flash-Next parameters and code.
- New row `src/runtime/speculation`. *Owns*: the target-neutral speculative width policy (the
  measured per-batch K table, request-local step-down), the p-less proposal calibration, and the
  chain-commit helpers. *Must not own*: drafter mathematics or target state.
- `src/runtime`: add "the ConcurrentExecutor's frontend, prepared-prompt and output-session types,
  taken from the target instance" and "target-neutral token grammars (`src/runtime/grammar`: tool
  and output schema admission, compilation against a target's vocabulary, matcher state and mask
  fill)" to *Owns*. The grammar owner landed with the S8 frontend code; the Qwen3.6 frontend keeps
  only its tool envelope, reasoning framing and call decoding over it.
- The byte-level BPE merge engine moved from the Qwen3.6 tokenizer to `src/text/byte_level_bpe`
  (S8): the merge loop is identical for both tokenizers (§2.4).
- `src/targets/qwen3_8_flash_next`: replace "expert residency, optional helper placement/round
  scheduling, n-gram reader" with "its expert placement inputs and helper round shapes over
  `src/runtime/expert_offload`, its n-gram row codec over the core row store".
- `src/targets/qwen3_6`: its p-less draft calibration moves to `src/runtime/speculation`.

### 1.3 Documents that change

| Document | Change |
|---|---|
| `README.md`, executable `--help` | the third identity, its artifact and companion sources, the helpers and the Engram table |
| `docs/README.md` | links to the two new maintainer references |
| `docs/cli.md` | per-identity option tables (§1.4); repeatable `--expert-helper-pci`; `--spec dspark`; the identity's `--reasoning-effort` values and default |
| `docs/serving.md` | identity-dependent rejections (images), the identity's constrained-output and DSML tool-grammar behavior (§4.7), `reasoning_effort` values `none`/`low`/`medium`/`high`/`xhigh`/`max` with `medium` mapped to 50 and `xhigh` to 75, DSML tool calls mapped onto the existing OpenAI and Anthropic tool-call schema |
| `docs/performance.md` | the methodology and results once S11 measures them |
| `docs/maintainer/concurrent-inference-architecture.md` | frontend types taken from the instance; DSpark chain rounds; lanes with model-defined state; the shared speculative policy owner |
| `docs/maintainer/paged-kv-cache.md` | the DeepSeek pool planes, per-lane fixed slots and verify and prefill transactions (§4.2) |
| `docs/maintainer/tensor-formats.md` | admission of `GGML_IQ1_M`, `GGML_IQ2_XXS`, `GGML_IQ2_XS`, `GGML_Q5_K` and, if M0 selects them, `MXFP8_E4M3` and `MXFP4_E2M1` (§11 admission record). In §10, the GGUF line narrows to "other GGUF types", the affine line excepts `GGML_Q5_K`'s min term, and the "other FP8, FP4, microscaling, or shared-exponent" line names any admitted MX format |
| `docs/maintainer/storage-layouts.md` | the IQ routed-expert record layout, one contract for both devices, and the Q5_K dense layout |
| new `docs/maintainer/deepseek-v4.1-flash-model.md` | the model mathematics, dimensions and state semantics (from [MODEL], with derived verify, prefill and chunk semantics) |
| new `docs/maintainer/deepseek-v4.1-flash-artifact.md` | inventory, storage profiles, conversion, Engram tier file, DSpark companion, binding |
| `docs/maintainer/qwen3.8-flash-next-expert-helper.md`, `-adaptive-residency.md` | the moved owners (`src/runtime/expert_offload`, the core row store, `src/runtime/speculation`) |
| `include/ninfer/types.h` | `EngineOptions::expert_helper_pci` becomes a list of at most two addresses; the speculative backend enumeration gains `dspark` |

### 1.4 CLI and server options for the identity

| Accepted | Notes |
|---|---|
| `--expert-helper-pci ADDR` (repeat for the second helper) | the planned deployment requires two distinct full PCI addresses; the pair enters S10 link validation but is refused until qualified |
| `--expert-helper-roles auto\|ordered` | with the pair; shared sysfs role rule, then S10 link validation |
| `--expert-residency static\|adaptive` | static by default; opt-in pair adaptive over the shared offload runtime after S12j qualification. Tail-specific tuning and `--expert-residency-gate` are not part of the pair design |
| `--ngram-table PATH` | required; the identity's Engram tier file, validated by its header |
| `--ngram-ram-capacity BYTES` | default 4 GiB (D5); 0 disables |
| `--kv-capacity` (at most 3,000,000), `--max-context` (at most 1,048,576), `--max-concurrency 1..16`, `--prefill-chunk` (at most 4,096) | `auto` = max_concurrency × ceil(max_context / 64) pages, at most 46,875 pages |
| `--spec none\|dspark`, `--draft-tokens 1..5`, `--adaptive-draft` | DSpark when the companion is present, otherwise off |
| sampling options, p-less at temperature 1.5 by default | unchanged semantics |
| `--json-object`, `--json-schema FILE`, `--grammar FILE`; declared tools | constrained decoding from S7d (§4.7); the HTTP `response_format`, `grammar` and `tools` fields likewise |
| `--reasoning-effort none\|low\|medium\|high\|xhigh\|max`, `--no-thinking`, `--thinking-token-budget` | default 50 (D2); `low` and `medium` map to 50, `high` and `xhigh` to 75, `max` to 100 (S34) |
| `--speculation-log` (with `--spec dspark`), `--expert-route-profile` | telemetry in the Flash-Next formats (S25): DeepSeek's timing record carries the round's wall time only, its route snapshots are `[40][192]` with one `iq` codec |
| `--kv-ram-capacity` (at most 16 GiB), `--kv-disk-*`, `--kv-ram-system-prompts` | the opt-in host tiers (S21b) and RAM-only system-prompt entries (S25) |

Rejected with a typed startup error that names the identity: `--kv-dtype` other than its default
`nvfp4` (the model defines its formats), `--vision`, `--context-checkpoints`,
`--capture-context-checkpoint`, `--lm-head-draft`, `--dflash-p-less-draft-temperature`,
`--dflash-verify-width`, `--kv-idle-timeout`, `--kv-idle-headroom`, `--sage`, `--xattn-tau`,
`--keep-frac`, `--qsa-select-budget` and `--expert-prefill-activation`. The identity's activation
profile is fixed at A8.

Vision is deferred, not designed. The mmproj (0.97 GB BF16) and `bias_vl` are not ingested in v1;
the router uses `bias` only, and every token is a text token for Engram. Adding Vision later is a
contract change (it brings the image span's `bias_vl` routing and Engram DEAD rules, [MODEL] §5 item
26 and §6 item 32).

## 2. Artifact

### 2.1 Format admission

`docs/maintainer/tensor-formats.md` §10 currently excludes GGUF I- and K-quants, affine
quantization with zero points, and other microscaling formats. The §11 admission trigger is met for
the GGUF codecs: the selected checkpoint's quality exists only in these exact codes, there is no
lossless mapping onto a registered format (Q5_K is affine, and the IQ codes are E8-lattice
codebooks), and requantization would discard the GSQ/RCO result. The admission record amends all
three exclusion lines (§1.3).

| GGUF type | NInfer format | Roles | Normative value ([FMT] §2) |
|---|---|---|---|
| IQ1_M (29) | new `GGML_IQ1_M` | routed gate/up in 16 layers, down in 28 | `w = d·(2s+1)·(grid+δ)`, with d the FP16 scattered over `scales`, a 3-bit s per 16, δ = ±0.125; exactly `(d·(2s+1)/8)·q8`, q8 ∈ {±1, ±7, ±9}; exact in FP32 |
| IQ2_XXS (16) | new `GGML_IQ2_XXS` | gate/up in 17, down in 8 | `w = d·(2·ls+1)/8·(±grid)`, grid bytes {8, 25, 43}, even-parity 7-bit signs; exact in FP32 |
| IQ2_XS (17) | new `GGML_IQ2_XS` | gate/up in 7, down in 4 | 9-bit grid index, a 4-bit scale per 16; exact in FP32 |
| Q5_K (13) | new `GGML_Q5_K` | `attn_q_b`, `attn_output_a/b`, shared experts, `engram_kv`, `token_embd`, `output` | the correctly rounded FP32 value of `(d·sc)·q − (dmin·m)`, q ∈ [0, 31], 6-bit sc and m per 32, as ggml and gguf-py compute it |
| Q8_0 (8) | existing `W8G32_F16S` | `attn_q_a`, `attn_kv` | `w = d·q`; canonicalized losslessly (below) |
| BF16, F32 | `BF16`, `FP32` | router, compressor, indexer; norms, hyper-connection, sinks, biases, `engram_gate` | direct |
| IQ4_NL (20) | not a `.ninfer` format: the target-owned `iq4nl_row` codec of the Engram tier file (§2.5), as `int8_row` is Flash-Next's | Engram table | `w = d·kvalues[nibble]` per 32, kvalues ∈ [−127, 113] |

The DSpark formats are in §3.2.

- **Constants.** The grids (`iq2xxs_grid`, `iq2xs_grid`, `iq1s_grid`, `ksigns`), the IQ1_M δ and
  `kvalues_iq4nl` are normative constants of these formats, copied into `tensor-formats.md` with
  the ggml revision they come from.
- **Exactness.** The IQ products are exact in FP32 ([FMT] §2), and none of the GGML values is exact
  in BF16. The two Q5_K products are each exact in FP32, but their difference generally is not,
  because d and dmin are independent FP16 values; the normative value is therefore the rounded
  FP32 difference, which is what every consumer of the GGUF computes. The FP64 oracle evaluates
  the same expression in FP64 and rounds once to FP32.
- **Q8_0 canonicalization.** W8G32 forbids code −128, negative scales, −0 and NaN
  (`tensor-formats.md` §5.2, §6.1). A group with a negative scale negates its codes and scale
  together when no code is −128 (exact). A ±0 scale becomes +0 with zero codes. A code −128 with a
  positive scale, or a negative scale with a −128 code, fails conversion.
- **Non-finite scales** fail conversion in every codec, including IQ1_M's scattered d and Q5_K's d
  and dmin.

### 2.2 Storage profiles

| Tensor class | Format | Storage layout |
|---|---|---|
| Routed expert e of layer L | gate/up and down in the layer's codec pair (8 pairs, [FMT] §1.4) | one record per expert: the gate\|up plane, then the down plane, in lane-swizzled SoA chunks. The codes, signs and scales are separated into 16-byte-aligned streams, so the 66-, 74- and 56-byte GGUF blocks need no misaligned loads. The IQ1_M FP16 `d` is extracted from the `scales` nibbles, which removes it from those nibbles and keeps the record's byte count. Record bytes: 7,741,440 to 10,229,760 (mean 8,598,528). The chunk geometry is one contract for the sm_120a and gfx1201 kernels, because residency moves records byte for byte between the devices; M0's prototypes on both devices choose it and `storage-layouts.md` records it before S1 writes records |
| Dense Q5_K | `GGML_Q5_K` | row-major super-blocks (176 B, already 16-byte-aligned); `attn_output_a` as 8 group slices of [1024 rows × 4096 K] (the llama.cpp reshape, [FMT] §2.8 item 12) |
| `attn_q_a`, `attn_kv` | `W8G32_F16S` | the existing W8 layout (separate code and scale planes) |
| `token_embd` | `GGML_Q5_K` rows | row-major, read one row per token from mapped pinned host memory |
| `output` (head) | `GGML_Q5_K` | row-major, VRAM |
| Router, biases, hyper-connection, norms, sinks, compressor, indexer, `engram_gate` | `BF16` / `FP32` | direct |
| Model constants | `I32`/`I64` tensors | `engram.token_map` [129280], multipliers [2, 4] I64, primes and offsets [48] I64, the Engram pad id 2, and `kept_experts` [40, 192] I32 as provenance |

### 2.3 Converter: `tools/convert/deepseek_v4_1_flash/`

1. **Reading.** A self-contained GGUF v3 reader handles the KV metadata, tensor infos, alignment 32
   and the 6 shards (shard 6 may be a link). No gguf-py import is needed at conversion; gguf-py
   serves only as one test cross-check.
2. **Closed validation.** The tensors must be exactly the inventory of [FMT] §1.2: 1,042 backbone
   tensors plus the Engram table, in 1,043 tensor records. Each must have the listed type, `ne` and
   byte count, and the per-layer type map must equal [FMT] §1.4. Every hyperparameter of [FMT] §1.1
   must equal the identity's compile-time constant, including `compress_ratios`,
   `kv_source_layers`, `indexer.source_layers`, `expert_count = 192`, `expert_used_count = 6`,
   `expert_gating_func = 4`, scale 1.5, the clamp 10, `rms_eps = 1e-20`, the rope bases and YaRN.
   Any other value is an error, and nothing in the artifact configures the Program.
3. **llama.cpp conventions**, taken as stored ([FMT] §2.8):
   - `ne0` is the contiguous K.
   - `ffn_*_exps` stacks experts along `ne2`, so expert e is bytes `[e·S, (e+1)·S)` with S = bytes/192.
     It maps w1 to gate, w3 to up and w2 to down.
   - The routed tensors, `ffn_gate_inp` and `exp_probs_b` are already in kept-expert order.
   - `attn_output_a` is sliced by rows into 8 groups.
   - `engram_kv` is N = 5·5120: four per-copy keys, then the value.
   - `engram_gate` is the folded `q_weight ⊙ k_weight` in F32.
   - The Engram tables of layers 1 and 14 are concatenated in layer order, with absolute
     `head_offsets`.
   - There are no rope permutes and no merged QKV.
4. **Kept experts.** `kept_experts[L][j]` is the base expert of GGUF expert j in layer L. The JSON
   must have 40 sorted lists of 192 distinct ids in [0, 384). It is provenance only: the runtime does
   not read it, and it serves later per-expert requantization and route analysis.
5. **Lossless re-layouts only**, as listed in §2.2, plus the Q8_0 canonicalization of §2.1. The
   conversion is offline; runtime repacking stays forbidden.
6. **Value-exactness proof.** Decode every value of every tensor from the `.ninfer` bytes and from
   the GGUF bytes with the independent oracle decoder (§6.1), and require exact equality. The
   `.ninfer` side of that decoder is written from the `storage-layouts.md` record contract and does
   not import converter code. This covers all 72 GB on the CPU in roughly an hour at 8 threads.
   Bit-exact codec agreement with gguf-py's numpy dequantizers is tested on 10^5 random blocks per
   type, plus every block of 40 sampled tensors.
7. **Output.** The artifact is about 72.1 GB, written to a configurable output path (§2.6). It is
   read once sequentially at startup.

### 2.4 Tokenizer and chat encoding

- **Tokenizer resources** come from the GGUF metadata, stored as owning frontend resources in the
  artifact:
  - 129,280 tokens, 127,741 merges and the token types;
  - the specials: BOS 0, EOS 1, the tokenizer pad id 1 ([FMT] §1.1 item 7), `<｜User｜>` 128803,
    `<｜Assistant｜>` 128804, `<｜System｜>` 128799, `<｜latest_reminder｜>` 128828, `<think>` 128821,
    `</think>` 128822 and `｜DSML｜` 128825;
  - the `joyai-llm` pre-tokenizer.

  The tokenizer pad (1) and the Engram hash's `pad_token_id` (2, an artifact model constant, §2.2)
  are separate values with separate owners. The pre-tokenizer regex is the one in the base
  `tokenizer.json` (6.4 MB, revision `08c8657f`). llama.cpp's `llama-vocab.cpp` serves only as a
  cross-check. `add_bos` is false: the encoder inserts BOS.
- **Tokenizer oracle.** HF `tokenizers` on `tokenizer.json` must give exact id equality on a coding
  corpus. The corpus is the repository's source tree plus local agent transcripts, used locally
  only.
- **Chat encoding.** A native C++ implementation of `encoding/encoding.py` is the normative format.
  It covers:
  - BOS, then `[<｜System｜>Reasoning Effort: {b} (range 1-100, the higher the value, the more thorough
    the reasoning)\n\n]{system}<｜User｜>{u}<｜Assistant｜>`;
  - `<think>` (thinking) or `</think>` (chat) to open the assistant turn, and EOS to end it;
  - DSML tool declarations, calls (`<｜DSML｜ calls>`, `invoke`, `parameter`) and `<tool_result>`
    inside user turns;
  - mid-conversation system turns and `drop_thinking`.

  The product's `preserve_thinking` maps onto `drop_thinking`. The default (drop reasoning before
  the latest user turn unless tools are declared) is the encoder's own rule. The oracle is
  `encoding.py` itself, run on a fixture set of conversations; it must give exact prompt-text
  equality and exact token ids, except where client text spells an added token (next item) or a
  historical non-string DSML argument contains U+FF5C. NInfer canonicalizes that bar as `\uff5c`
  in embedded JSON strings and keys to keep the delimiter out of wire text. Compare decoded
  JSON values for that exception; token reuse still requires exact prompt tokens.
- **Client text is literal (decided 2026-11-29).** Control and user-defined tokens come only from
  the encoder's own framing (BOS/EOS, turn markers, `<think>`/`</think>`, the tools and
  response-format templates, DSML tags). Message content, reasoning, tool results, call names,
  argument keys and values, tool schemas and the response format are literal spans that encode
  as ordinary byte-level BPE even when they spell `<｜end▁of▁sentence｜>`, `<think>` or DSML tags,
  as the Qwen frontend treats client text; coding agents routinely pass DeepSeek source and
  documents containing those spellings. Apart from the embedded-JSON exception above, this does
  not change the prompt text. Framing IDs are exact; HF tokenizes content that spells an added
  token as a control token. The fixture `special_token_text_in_content` records
  NInfer's ids with a note giving HF's, cross-checked through HF's pre-tokenizer and BPE model.
- **The GGUF's Jinja template.** The card does not say which engine or template produced ISTA's
  scores; its llama.cpp instructions would render the GGUF's Unsloth-adapted template. S0 renders the same fixtures through that template (with the
  `jinja2` package, as llama.cpp's `--jinja` does) and through `encoding.py`, next to Q4. Any token
  difference is reported to the user before S8 integration; `encoding.py` stays normative unless
  the user decides otherwise.
- **Reasoning effort.** The default is 50 (D2), the effort of the published Coder figures; `low`
  and `medium` render 50, `high` 75 and `max` 100 ([MODEL] §9 item 48). `medium` is mapped rather
  than rejected because it is the most common client default; `xhigh` renders `high`. Only explicit
  `max` selects 100 (S34).
- **Output semantics.** The dedicated `</think>` ID (128822) leaves reasoning without ending the
  turn, including when forced by a reasoning budget. In parsed content, even if thinking was
  disabled, that ID ends the turn like EOS once the answer contains a visible non-whitespace
  character. It is hidden from answer text and logprobs but counts as a generated token. The
  output session maps its grammar eligibility and matcher settlement to EOS, without changing
  the committed ID. An incomplete response document or DSML block admits neither terminator.
  Completed DSML calls still publish as `OutputDelta` tool-call values.
  This does not change prompt encoding, raw output, or reasoning cycle escape. DeepSeek does not
  run the Qwen frontend's framing replay repair.
- **BPE engine.** The merge engine is shared with `qwen3_6` only if the merge loop is identical: it
  moves to a frontend-neutral owner in the same change. The DeepSeek pre-tokenizer and specials
  stay target-owned.
- **Grammar vocabulary.** The tokenizer exposes its vocabulary to the shared token-grammar owner
  as a target-neutral value: the token domain (129,280), the decoded bytes of every token and the
  model stop ids. Mask width follows the domain at run time, not a compile-time Qwen constant, so
  the same compiler, matcher state and mask fill serve Qwen and DeepSeek (§4.7).

### 2.5 Engram tier file

- **Format.** The file is `deepseek-v4.1-engram-iq4nl.bin`, version 1:
  - A 4 KiB JSON header with:
    - the format and version;
    - 768,022,850 rows of 144 B, 28 rows per 4 KiB page and a 64 B zero pad per page;
    - modules {layer 1: 384,006,168 rows from row 0; layer 14: 384,016,682 rows from row
      384,006,168};
    - the 48 heads with their primes and offsets;
    - the SHA-256 of the `.ninfer` Engram constants, which binds the pair;
    - the source shard name, size and SHA-256;
    - the hot-row section's row count, the corpus it was ranked from and its SHA-256.
  - Then 27,429,388 pages: row r lives in page ⌊r/28⌋ at offset 144·(r mod 28). No row crosses a
    page, so each miss costs one page read.
  - Then the **hot-row section**: the 16 GiB of highest-ranked rows in rank order, each stored as
    its 144 B row and its 4 B row id (about 116 M rows). A RAM tier of capacity N loads the
    section's first N bytes sequentially, so startup reads only what the tier holds.
  - Total about 130.3 GB (113.1 GB of pages plus 17.2 GB of hot rows).
- **Ranking from corpus counts.** Row ids depend only on token ids ([MODEL] §6 item 32), so a CPU
  pass over local coding traffic (the tokenizer and the S0 hash over the agent transcripts and the
  repository's sources) counts real row popularity without running the model. The hot-row section
  is built from those counts at the file's first write, with module 0 (layer 1) rows ranked ahead
  of module 1 rows of equal count, because module 0's rows have one layer of slack and module 1's
  have 13 ([FMT] §5.3 item 30). The same pass reports the hit-rate curve against capacity (Q7).
  The scale-magnitude proxy of the first version is dropped: it has no evidence for IQ4_NL rows.
- **Converter.** It streams shard 6 sequentially, writes pages and the hot-row section, and re-reads
  the result for an exhaustive byte-equality check of every row and every hot-row copy.
- **RAM tier.** `--ngram-ram-capacity` defaults to 4 GiB (D5), as Flash-Next's n-gram tier does.
  S11 measures the hit rate and round time at 4 GiB against a 16 GiB tier once, and a larger
  default is proposed only if the speedup is big.
- **Reader.** The page reader, I/O pool, set-associative row cache and RAM tier move to the core
  row store (§5.4). The IQ4_NL decode and the hash are DeepSeek-owned.

### 2.6 File placement (D3, decided)

- **On the SN850X boot disk:** the verified GGUF (shards 1–5 72.13 GB, the Engram shard 110.60 GB,
  mmproj 0.97 GB) at `/home/battlefront/ai/deepseek-v4.1-flash-gsq-rco-coder-gguf/`, and the tier
  file (130.3 GB) at `/home/battlefront/ai/deepseek-v4.1-flash-engram/`. The tier file must live on
  the SN850X: Engram reads are random 4 KiB pages (794K pages/s at 64 threads, [FN] plan "N-gram
  read budget"). The GGUF stays complete there, because the reference (§6.1) and llama.cpp (M0, P6)
  read it.
- **Disk space.** About 152 GB was free after the GGUF move. The user may free about 414 GB (the
  BF16 checkpoint and an old GGUF), which gives about 566 GB before the tier file and about 436 GB
  after it.
- **The converted artifact (72.1 GB, about 80 GB with the DSpark companion)** goes to a configurable
  path. The default is `/home/battlefront/ai/deepseek-v4.1-flash-ninfer/` on the SN850X if at least
  100 GB stay free after it, otherwise `ssdpool2nvme`. On the SN850X its startup read shares the
  disk with the tier's hot-row load; with a 4 GiB tier that adds under a second.
- **The base checkpoint's shards 44–46 and its small files** (§3.1) go to `ssdpool2nvme`.

## 3. DSpark drafter

### 3.1 Source

The ISTA GGUF ships no drafter. Its source is the base checkpoint
`deepseek-ai/DeepSeek-V4.1-Flash-1017` at revision `08c8657f02291e11b6f6b63e0e16014f8e748518`.
According to its `model.safetensors.index.json`, all 2,401 `mtp.*` tensors live in three shards,
which hold nothing else ([HF]):

| File | Bytes | `mtp` tensors | LFS SHA-256 |
|---|---|---|---|
| `model-00044-of-00048.safetensors` | 2,652,728,736 | 801 (stage 0) | `3e8ac315c2bcca3e83c5e6e25c5758a75c03732063a6ff0c1b0e24b9ff49f6e6` |
| `model-00045-of-00048.safetensors` | 2,573,998,176 | 798 (stage 1) | `9c73b27c4343236790008979d5e0b565f687aa64440031b9e096fed1ab8039c5` |
| `model-00046-of-00048.safetensors` | 2,706,402,896 | 802 (stage 2) | `1dccc19a3741972c661de734572dc7d4b899e6e99bfbdf3ae4e057c707e5b339` |
| **Total** | **7,933,129,808** | 2,401 | |

The download also needs `config.json`, `tokenizer.json`, `tokenizer_config.json`, `encoding/` and
`inference/` from the same revision, a few MB in all. All of it goes to `ssdpool2nvme`, in M0.

The tensor payload is 7,932,874,632 B ([HF] headers):

| Per stage | dtype | Bytes |
|---|---|---|
| Attention `wq_a` [1280, 5120], `wq_b` [32768, 1280], `wkv` [512, 5120], `wo_a` [8192, 4096], `wo_b` [5120, 8192] | F8_E4M3 with F8_E8M0 32×32 block scales | 126.7 MB |
| Shared expert w1, w3 [2304, 5120], w2 [5120, 2304] | F8_E4M3 with 32×32 E8M0 | 35.4 MB |
| 128 routed experts, the same shapes | packed E2M1 pairs (`I8`) with one E8M0 per 32 along K | 2,406.5 MB |
| Router `gate.weight` [128, 5120] BF16; `bias`, `bias_vl` [128] F32 | | 1.3 MB |
| `hc_attn_fn`, `hc_ffn_fn` [24, 20480] F32, bases, scales; norms, sinks | | 4.0 MB |
| Stage 0 only: `main_proj` [5120, 15360] F8 with 32×32 E8M0; `main_norm` | | 78.7 MB |
| Stage 2 only: `markov_head.embed` and `.head` [129280, 256] BF16; `confidence_head.proj` [1, 5376] BF16; `norm` | | 132.4 MB |

### 3.2 The drafter as a VRAM budget

Block verification keeps the output exactly the target distribution for any recorded proposal law,
so exact ingest of `mtp.*` protects only acceptance. The drafter's 7.93 GB displaces about 920 hot
expert slots on the 5090, and each 5 points of 5090 lookup share is worth about 6 points of
weighted speed ([RA] §4.3). Its form is therefore chosen by acceptance per GB, measured in M0:

| Candidate | 5090 bytes | Formats | Notes |
|---|---|---|---|
| Exact ingest | 7.93 GB | new `MXFP8_E4M3` (one UE8M0 per 32 along K; the 32×32 block scale replicated over its 32 rows) and `MXFP4_E2M1` (UE8M0 per 32) | `w = e4m3·2^(e−127)` and `w = e2m1·2^(e−127)`; sm_120a block-scaled MMA (`kind::mxf8f6f4`) consumes them directly; two admissions and two kernel families |
| Registered formats | about 8.4 GB | `E2M1G16_E4M3FN` experts (exact where a matrix's E8M0 span fits E4M3, clamped otherwise) and `FP8_E4M3FN_ROW_BF16S` dense (requantized per row) | no new admission; the span check is a CPU scan of the three shards |
| Pruned experts | about 4.3 GB | either of the above | keep only the drafter experts that coding drafts route to (about 64 of 128 per stage) with the router masked, as ISTA pruned the target; the route counts come from M0's numpy drafter |
| `Lucebox-DSpark-draft-Q2K-Q4K` | 4.93 GB | its GGUF K-quants, through the §2.1 codecs where they match | third-party lossy re-quantization with renamed tensors; measured, not assumed |

The decision rule: take the candidate with the highest modeled weighted speed (§7) at its measured
acceptance, with ties going to registered formats. The choice is recorded as D4. The Markov,
confidence, router and norm tensors stay BF16 and the hyper-connection tensors and sinks stay FP32
in every candidate. The append converter `tools/convert/deepseek_v4_1_flash/append_dspark.py` adds a
`dspark/` namespace to the artifact, following the 27B and Flash-Next companion convention. A
partial companion is rejected.

- **Shared tensors.** The drafter shares the target's embedding (Q5_K or BF16 rows) and head (Q5_K) as
  [MODEL] §8 specifies. It reads the GGUF head, not the base FP32 head. That is the head the target
  verifies with, and the difference only moves acceptance.
- **Placement.** All of DSpark sits on the 5090, so drafting needs no helper exchange. In the
  interim layout it displaces backbone experts to the pinned host tail (§4.5); in the final layout
  it costs primary-hot expert slots.
- **Constants**, checked against `inference/model.py` and `config.json` at conversion:
  - block size 5 and noise token 128799;
  - target layers 37–39 (mean over the 4 copies of their inputs);
  - Markov rank 256, 128 experts top-3, θ 10000 without YaRN, SWA window 128;
  - the route scale 1.5, which is inferred from the shared `ModelArgs` and must be confirmed from
    [REF] code before M0's acceptance run (open question Q5).

### 3.3 Draft and verify semantics

[MODEL] §8 items 41–43 govern the drafter's mathematics; the proposal law and the verification rule
are NInfer's, chosen to fit the existing accept Op exactly.

- **Draft block.** It is one parallel forward of three V4.1 blocks over [x_{t+1}, noise×4].
  - Each stage's attention covers its 128-row ring of projected target features plus all 5 block
    positions, bidirectionally within the block.
  - A sequential five-step sampler forms the hop logits `z_i = U_i + B_i` in FP32, with
    `U_i = W_head·norm(h_i)` and the Markov bias `B_i = W2·W1[y_i]` of the previous hop's token.
  - The confidence logit `c_i` is computed and logged.
- **Proposal law.** At hop i the sampler takes the 16 top candidates of z_i (lower id on an exact
  tie), draws y_{i+1} from `softmax(z_i(c)/T_d)` over those 16, and records exactly those ids and
  probabilities as `selector_ids`/`selector_q` [16, K, B], the layout of
  `speculative_accept_greedy_drafts` (`include/ninfer/ops/speculative_round.h`). This is the
  convention of DFlash2 and of the p-less calibration (`p_less_draft_calibration.h`). T_d is the
  request's calibrated draft temperature; calibration uses the same recorded candidates (C ≤ 32).
  The top-16 truncation can lower acceptance slightly against the full softmax, and M0's
  acceptance measurement uses this exact law.
- **Verification** is the existing `speculative_accept_greedy_drafts` Op. For p-less chains it
  applies block verification (Sun et al. 2024, Algorithm 2) to the recorded q, draws the correction
  from the block residual and one bonus token when every draft is accepted, so the output is
  exactly the target's p-less distribution. The head accumulates in FP32 and writes BF16 logits,
  the input type of `sample`, `token_logprobs` and the accept Op.
- **Width policy.** Adaptive DSpark selects a common K0–5 arm online (S30), maximizing the sum of
  each row's expected published tokens divided by the fitted round time at compact batch size
  and longest active context. Each row uses at most its own output limit and KV reservation
  (S28), and explicit fixed arms bypass the picker. The drafter, dense projections and head
  retain the rectangular batch. Attention, index selection and state writes skip padding, and
  in helper-free forwards so do routed experts (S29/S32).
- **Confidence scheduler.** DSpark's scheduler ([MODEL] §8 item 43) is a planned experiment, not a
  late candidate: a verify column costs about 15% of a K0 round here against 8% for Flash-Next, so
  stopping early at low confidence is worth more than it was for DFlash2. S9 logs c_i with every
  hop's acceptance, and S11 evaluates the scheduler offline from those logs against the table
  before any code is written.
- **Drafter state.** The continuation holds the three 128-row rings, the last token and, at an
  exact frontier, request hazard evidence. Draft-temperature calibration is request-local. Every forward that commits a position of a DSpark-enabled lane, whatever
  K the lane used in that round (K0 and plain decode rounds included), captures the `stream_mean`
  of layers 37–39 for its columns. Commit then projects the committed positions through `main_proj`
  and each stage's `wkv`, `kv_norm`, RoPE and FP8 codec into the rings. Rings are written only for
  committed positions, so a rejection needs no rollback. Prefill seeds the rings from the last 128
  prompt positions. The capture and projection cost about 0.06 ms per round, which the K0 rows of
  §7 include.

### 3.4 Without DSpark until it works

An artifact without the `dspark/` companion runs without speculation (`--spec none` behavior); with
it, startup defaults to adaptive DSpark with a K5 ceiling. An n-gram
or prompt-lookup drafter would be a second, superseded path with no product future: AGENTS.md
forbids building it, and its acceptance under p-less sampling at temperature 1.5 is low. Expected
C1 speed (§7): about 118 (interim) and 134–138 (final) tok/s without speculation, and about 175 and
219 with DSpark at per-hop acceptance 0.70.

## 4. Program design

### 4.1 Forward

[MODEL] §1 item 3, §2 item 11 and §10 fix the layer roles and the per-query rule. One forward
processes T columns: decode is T = C, verify is T = Σ_b W_b, and a prefill sub-chunk is T ≤ 4,096.
Column j of lane b at position p sees:

- the SWA rows `[max(0, p−127), p]` of its lane;
- the compressed rows `i < ⌊(p+1)/r⌋` of its source;
- Engram history of the committed tokens and of the earlier drafts in its own block.

Every phase follows this one rule, so decode, chunked prefill and verify share one Forward with
different T and per-column positions.

Per layer L, for all T columns (the residual X is 4 copies × 5120, held in FP32 because its bytes
are negligible):

1. **Engram (L ∈ {1, 14}).** Gather the 24 IQ4_NL rows per column (host-hashed, §4.4). The
   projection `[k_0..3, v] = engram_kv · e` (Q5_K, 6144 → 25,600) takes the rows' IQ4_NL codes
   directly as its int8 activation operand, with each row block's FP16 d as the per-32 activation
   scale: kvalues ∈ [−127, 113] are int8, and the 32-blocks align with the K steps. The activation
   is therefore exact, with no decode pass and no requantization. Q5_K's min term uses the exact
   integer block sums of the codes. Captured decode and verify start the two device projections
   on one side stream as their feeder uploads complete, keeping each result until its injection
   layer. Eager decode and prefill project at injection. In all schedules, apply the per-copy
   gate g_j = σ(sign(dot)·√max(|dot|, 1e-6)) at the injection layer and set X_j += g_j·v.
2. **H_attn(X).** The F32 GEMV 24 × 20,480 with the global RMS, then sigmoid pre/post and the
   20-pass Sinkhorn comb. In captured decode and verify it forks after any Engram injection and
   joins at the attention residual write, which consumes `post` and `comb` and reads the FFN
   input using `a_pre`. Prefill and eager execution keep the serial order.
3. **Attention input.** x = attn_norm(hc_pre(X, pre_prev)), where pre_prev is e0 at layer 0 and the
   previous layer's f_pre otherwise.
4. **Projections.**
   - qr = q_norm(W_qa·x) with Q8_0, then q = W_qb·qr with Q5_K, as [64, 512]. Interleaved RoPE
     rotates dims 448–511.
   - kv = kv_norm(W_kv·x) (Q8_0), with RoPE, then the FP8 E4M3/UE8M0-per-32 state codec. In decode
     and verify the ring append to slot `p mod 256` shares a launch with `qr` normalization and
     I8G32 quantization. Only index layers need the additional BF16 `qr`. Prefill uses the
     separate SWA staging transaction of §4.2.
5. **Source layers (2, 8, 14, 20).**
   - The compressor runs at ratio 2 (FP32 per-channel softmax over the pair, with the pending
     half-group) or ratio 1, followed by `compressor.norm`.
   - The index key is `k_norm(W_k·latent)`, with RoPE at position i·r and the MXFP4 state codec.
   - The main KV gets RoPE at i·r and the E2M1/E4M3-per-16 state codec.
   - Both rows are written to the lane's page row ⌊p/r⌋.
6. **Index layers (2, 8, 14, 20, 24, 28, 32, 36).** One fused `index_select` Op (§5.1):
   - iq = W_iqb·qr with RoPE and the MXFP4 codec. The weights are w = W_proj·x·128^−½·32^−½.
   - Scores are Σ_h ReLU(iq_h·ik_i)·w_h over the visible keys.
   - Layer 20 also selects 8-position blocks (block max, the newest block pinned, top 2,048) into a
     candidate pool of up to 16,384 positions. Layers 24–36 score only inside that pool.
   - Top-k is min(512, visible) and sorted. Consumer layers reuse the latest source's KV and the
     latest index layer's top-k.
   - Scores never materialize beyond a CTA's tile; the workspace is bounded in T and the selection
     sizes, not in the context (§5.1).
   - In captured decode and verify, index layers fork from the attention input before `q_a|kv`.
     On a KV source layer the branch projects and compresses the new rows; on every index layer
     it projects the head weights. The index query projection waits for the BF16 rank from the
     fused SWA append and query-rank normalization, without adding a wait to `q_b`. The branch
     joins before sparse attention reads the selection and reuses the workspace. Eager and
     prefill keep compression and selection on the primary stream.
7. **Sparse core.** 64 heads × 512 against [SWA rows ‖ top-k compressed rows] with K = V, the scale
   512^−½ and the learned sink in the denominator. The output gets the inverse RoPE at p.
8. **Output projection.** `W_oa` as 8 groups of [1024 × 4096] (Q5_K), then `W_ob` (Q5_K). Then
   X' = hc_post(out, X, a_post, a_comb).
9. **H_ffn(X')** uses the same forked stream in captured decode and verify, joining at the FFN
   residual write after the MoE. The router and experts use y = ffn_norm(hc_pre(X', a_pre)),
   independent of H_ffn.
10. **Router.** BF16 weights with FP32 accumulation; s = √softplus(W_g·y); idx = top6(s + bias); the
    weights are s/Σs·1.5. Partition the routes by side.
11. **MoE.**
    - The helper rounds go out first (§4.5).
    - The 5090 runs the shared expert and its local and host-tail experts. The shared Q5_K
      gate/up pair writes FP32 projections for `clamped_swiglu_i8g32`.
    - The mHC write adds the shared FP32 partial to the local routed FP32 partial, then adds
      the widened BF16 helper partial if present, before X'' = hc_post(moe, X', f_post, f_comb).
12. **DSpark features.** At L ∈ {37, 38, 39}, the mean of the 4 FP32 copies of the layer input is
    captured per committing column of every DSpark-enabled lane (a 5120-wide FP32-input instance of
    `stream_mean`, §5.3).

After layer 39 the head runs: logits = W_out·RMSNorm(hc_pre(X_40, f_pre of layer 39)), accumulated
in FP32 over 129,280 ids and written as BF16, followed by sampling, logprobs and acceptance.

**Fixed cost.** The round is dominated by fixed per-layer cost at C1 (§7.1): Flash-Next spends
about 106 µs per layer outside weight bandwidth. S5 therefore designs for a per-layer budget of
35 µs of non-bandwidth critical-path time at C1 (10 µs launch plus 25 µs compute, the central
estimate of §7). The A8 activation quantizers are fused into their producers' epilogues (five per
layer would otherwise be 200 standalone launches per round), and norms, RoPE and the state codecs
are fused into neighbouring kernels. M0 calibrates the budget against Flash-Next's traces.

**Graphs.** Decode and verify run as CUDA Graphs captured per (B, W) arm that the running
placement's table measures. The helper rounds use prequeued HIP graphs per round shape, as in
Flash-Next. PDL and launch fusion keep the node count near the budget above (Flash-Next measured
about 0.6 µs per node).

**Chunked prefill.** It runs in 4,096-token sub-chunks inside a 16,384-token super-chunk.
- SWA follows the staging transaction of §4.2.
- Ratio-2 groups complete inside the sub-chunk from the pending state. The index and main rows of
  the sub-chunk are written before its index scoring, so causal visibility is per column.
- Indexer scoring grows with context: about 1.8 GFLOP per token at 64K and about 21.5 GFLOP at 1M,
  against 32 GFLOP of matmul per token ([MODEL] §11 item 56). It runs on the 5090's FP4 tensor
  cores exactly, because index Q and K are both MXFP4 state values (§5.2).

### 4.2 State and KV layout

**Paged pool** (`PagedKVPool`, P = 64 positions per page, one block-table row per lane):

| Plane (per page) | Rows | Row bytes | Bytes |
|---|---|---|---|
| Main KV, sources 2, 8, 14 (r = 2) | 3 × 32 | 288 (256 B E2M1 codes + 32 B E4M3 scales per 16) | 27,648 |
| Main KV, source 20 (r = 1) | 64 | 288 | 18,432 |
| Index K codes, sources 2, 8, 14 / 20 | 3 × 32 + 64 | 64 | 10,240 |
| Index K scales (UE8M0 per 32) | 3 × 32 + 64 | 4 | 640 |
| **Page** | | | **56,960 B = 890 B/token** |

The index codes and scales are separate planes, so every row stays 16-byte-aligned.

**Capacity.** Output KV is reserved to completion (`prompt + effective_output − 1`,
`concurrent-inference-architecture.md` §6.2), so the pool must hold every active lane's
reservation. The ceiling is 46,875 physical pages (3,000,000 tokens). Auto multiplies the lane
count by the page-rounded context length. At 131,072 context this is 1,572,864 tokens at C12
and 2,097,152 at C16. At C16 the largest automatic context is 187,456 tokens per lane.
A larger context (up to 1,048,576 per lane) needs reduced concurrency or an explicit pool when
`auto` exceeds the ceiling. With an explicit pool, the sum of page-rounded reservations limits
admission independently of the configured lane count.

**Per-lane fixed slots**, a lane-slot arena of max concurrency plus retained lanes, as Flash-Next's
GDN/PLE slots are:

| State | Bytes per lane |
|---|---|
| SWA rings: 40 layers × 256 slots × 528 B (512 E4M3 + 16 UE8M0) | 5,406,720 |
| Compressor pending, 3 ratio-2 sources: kv FP32 [512] and score FP32 [512] | 12,288 |
| Engram history: the last 3 raw token ids | 16 |
| DSpark: 3 rings × 128 slots × 528 B, last token, policy and calibration block | about 203,000 |
| Sampling counts and masks | existing layout |

**Verify-safe rings.** The SWA ring has 256 slots and slot = p mod 256. A forward of W ≤ 128
columns of one lane writes slots p..p+W−1. After commit at frontier f, the next read of a slot
s ≥ f occurs only after a later forward has rewritten it, while every read of the window
[p−127, p] for p ≤ f touches slots that are still valid. A 256-slot ring therefore needs no
rollback in decode and verify. The same holds for compressed rows: row i becomes visible only at
p ≥ (i+1)·r − 1, so a row written by a rejected column is overwritten before it is ever read.

**Prefill SWA transaction.** A prefill sub-chunk of up to 4,096 columns of one lane starting at
position s cannot write the ring directly: positions p and p+256 share a slot, and the first 127
columns read rows of the previous sub-chunk that later columns would overwrite.
1. The sub-chunk's SWA rows, after the FP8 codec, go to a per-layer workspace of T rows (2.2 MB at
   T = 4,096).
2. Attention reads the ring for positions before s and the workspace for positions s and later.
3. After the sub-chunk's attention completes, its last 128 rows are copied into their ring slots.

The ring stays at 256 slots; 128 + W_max would save 2.7 MB per lane, which is not material.

**Compressor transaction.** The forward writes the pending (kv, score) candidate after each even
position into a per-column workspace. `commit_prefix(a)` copies the candidate of the frontier if the
frontier leaves a half-group, and clears pending otherwise. This mirrors Flash-Next's per-column GDN
snapshot commit (`verify_impl.h`). The Engram history commits the same way, and selections are
stateless.

**Retention and forks.** An idle lane keeps its slot and pages. Exact-prefix reuse at the current
frontier needs nothing else, because the state is exactly the stream's. A disposable turn forks the
slot (5.6 MB) and copies the pages into independent allocations, as Flash-Next forks. There are no
rewrite or occupy checkpoints. A post-v1 alternative to checkpoints is in §4.6.

### 4.3 Prefill policy (D1, decided)

| | Full forward (default) | Decoder bounded replay ([MODEL] §7 item 38), opt-in |
|---|---|---|
| What runs | all 40 layers for every prompt token | layers 0–19 plus layer 20's compressor and index K for all tokens; layers 20–39 only for the last 128 prompt tokens, with SWA truncated to the replay segment |
| Relation to the oracle | follows the reference code | DeepSeek's trained-for prefill ([TR] pp. 19–20); the independent replay oracle checks replay state |
| Prefill work | 16 B active params per token | about 8 B per token; about 2× prefill throughput |
| Decode | unaffected | unaffected |
| Retention and reuse | a lane's state equals the stream's; prefix reuse is exact | the state after replay differs from decode-only continuation; reuse semantics need their own definition |
| Qualification | the oracle and the reference FP8 envelope apply directly | S33 state/transport, served performance and a matched task-quality A/B; full/replay logit drift is informational |

Full remains the default. Replay is a candidate default after qualification and only with the
user's approval.

**Implemented as opt-in `--prefill-mode replay` (S20, §8.4).** Decoder SWA bounded replay ([TR]
§2.2 and §3.2.2): every prompt append longer than one window runs the encoder (layers 0–19) and
layer 20's compressed rows and index keys over every token, and layers 20–39 over the append's last
128 tokens only, every decoder window truncated at the first of them. Layer 20's global KV depends
only on the residual entering layer 20 and layer 19's FFN pre mix, which the encoder forwards keep
for the tail in a 128-column buffer; both Engram layers and every pending compressor lie in the
encoder, and mHC carries no state across tokens, so the encoder state and global KV equal the full
forward's. The decoder rings, the DSpark rings (filled from the tail's layer 37–39 features) and
the first sampled distribution can differ from full prefill. A prompt whose last super-chunk would hold
fewer than 128 tokens ends the previous one early. A lane mid-replay (encoded past its decoder
state) refuses every forward but the prompt's next step. An append of at least 128 tokens to a
lane that holds positions replays its own last 128 tokens and reads no older decoder state, so it
equals a replay of the whole sequence; a shorter append to a held lane runs the full forward as
an ordinary continuation: the held lane's decoder rings (from decode or from its last prefill's
tail) are valid for it, whereas replaying it would need the encoder output of held positions, which
the lane does not keep. Prompts of at most 128
tokens, decode, verification, `score` and tooling appends run the full forward. Expected gain (to be
measured, S20 gate): the 128-column tail still reads almost every decoder expert once, and the
host-side Engram gather per sub-chunk is not halved, so about ×1.2–1.4 at 4K and ×1.6–1.9 at
32K–100K rather than 2× (vLLM measured a 30–40% prefill compute cut with CUDA graphs).

Estimated full-forward prefill (model, unmeasured):
- **Final layout:** 4–7K tok/s at 4K–32K. The bounds are the 5090 compute of 0.3–0.5 s per 4,096
  sub-chunk and the x4 helper link: 23.6 MB of A8 activations up and 42 MB of BF16 partials down
  per layer and sub-chunk, 10 ms per layer at 6.5 GB/s, about 0.4 s per sub-chunk, overlapped with
  the next sub-chunk by the two-entry DMA ring.
- **Interim layout:** add the host tail, which a 4,096-token sub-chunk touches almost entirely:
  16.5 GB at 45 GB/s, about 0.37 s per sub-chunk. That gives about 4–6K tok/s.
- **Bring-up:** one pass over the 41.3 GB tail per sub-chunk, about 0.9 s, bounds prefill near
  4.5K tok/s.

### 4.4 Engram reader and RAM tier

- **Hashing on the host** ([MODEL] §6 item 32). The host maps ids through `token_map` and applies
  the DEAD/pad rule (the Engram pad = map[2] = 2 before the sequence start; not the tokenizer pad).
  It computes the rolling XOR products in u64 with the layer multipliers, then
  `row = (r mod prime) + offset` for 24 columns per module. The integer oracle is `engram.py`, and
  the result must be exactly equal.
- **Gathering.** A row feeder over the core row store (§5.4) gathers both modules together for
  each prefill sub-chunk, about 196,608 row lookups per 4,096 tokens before cache hits. Decode and
  verify hash the known columns on the host, then fork a transfer branch at the start of the
  forward. The branch gathers module 0 first and module 1 second, uploading each from pinned
  staging before signaling its own readiness. The forward waits at layers 1 and 14, respectively.
  The Engram activation Op reads the device IQ4_NL rows as int8 codes and FP16 block scales
  (§4.1 step 1).
- **Exposed latency.** Layer 0, including its helper publish, has no dependency on either gather.
  Layer 1 has one layer of slack; layer 14 has thirteen layers of intervening work.
  Decode and verify gather inside the helper round: SSD latency beyond the slack delays the next
  publish and can hit the helper's 5 s mailbox import deadline. A gather or mailbox failure is
  fatal to Engine execution; the forward cannot roll back device state. The RAM tier and module-0
  ranking reduce reads on the critical path.
- **RAM budget** (shared host, 124 GiB, about 30 GB used by other services): the 4 GiB tier
  (D5) plus, in the interim layout, about 16.5 GB of pinned expert tail, and in the bring-up
  layout 41.3 GB (§4.5).
- **Link sharing.** The chipset uplink (Gen4 x4) carries both the SN850X and R9700 #1. Engram decode
  reads are about 0.12 GB/s at 600 tok/s; prefill reads reach about 0.8 GB/s. Both are small
  against the R9700's exchanges, but S11 measures the contention.

### 4.5 mHC, router, MoE and expert residency

- **mHC.** These are DeepSeek-owned Ops (§5.1). Flash-Next's hyper-connection Op is a sigmoid-gated
  read with no stream mixing, a different contract ([MODEL] §12).
- **Router.** Top-6 of 192 with sqrt-softplus scores. The bias selects only; the weights are
  renormalized over the selected 6 and multiplied by 1.5 ([MODEL] §5 items 26 and 29). Near ties
  can flip the selection between routes, and the panel's route-floor rule (§6.2) accounts for that.
- **Records.** A record is one expert's gate, up and down, in the layer's codec pair. There are 8
  byte classes from 7.74 to 10.23 MB, and slots are sized per layer class. Each record has one
  durable copy.

**Placement.** The VRAM budget assumes the C12 `auto` pool of 1,572,864 tokens (§4.2). The 1.5 GB
workspace line is an allowance that S7a replaces with a measured figure, with the difference going
to expert slots; it holds the prefill workspace at T = 4,096, which the fused `index_select` keeps
independent of context (about 60 MB for selection at any context, §5.1).

| Item, GB | 5090 bring-up | Host bring-up | 5090 interim | R9700 #1 interim | Host interim | 5090 final | R9700 #2 (x8) | R9700 #1 (x4) |
|---|---|---|---|---|---|---|---|---|
| Context and reserve | 1.0 | | 1.0 | 1.0 | | 1.0 | 1.0 | 1.0 |
| Dense (without `token_embd`) | 5.63 | | 5.63 | | | 5.63 | | |
| `token_embd` (mapped rows) | | 0.46 | | | 0.46 | | | |
| KV pool (1.57M tokens) + 24 lane slots | 1.53 | | 1.53 | | | 1.53 | | |
| Workspace and graphs | 1.5 | | 1.5 | 0.5 | | 1.5 | 0.5 | 0.5 |
| DSpark (exact ingest; §3.2 may shrink it) | | | 7.93 | | | 7.93 | | |
| Routed experts | **24.7** | **41.3** (pinned tail) | **16.8** | **32.8** | **16.5** (pinned tail) | **16.8** | **32.8** | **32.8** (16.3 of slack over all records) |
| Engram RAM tier | | 4.3 | | | 4.3 | | | |

- **Bring-up host RAM.** 46 GB of pinned tail, embedding rows and Engram tier, on a host with about
  103 GB left after other services: within the 45 GB helper-off floor only when the host is quiet.
  Bring-up runs check `free -g` against that floor per step.
- **Without DSpark,** the interim 5090 holds 24.7 GB of experts and the host tail falls to 8.5 GB.
- **Initial placement.** The one-helper solver includes the host tail in the 5090's busy time.
  S10 uses a separate ranked split for the 5090, hot and cold banks, balancing all three sides'
  modelled times with no tail (§8.2). Both solvers rank by expected distinct hits per round
  (a record is read once however many columns route to it). The initial counts come from M0's
  llama.cpp route dumps on coding prompts; serving traffic may have a different skew (R1).
- **Rounds.**
  - The primary sends a helper's own routes, with 5,760 B of A8 activations and FP32 scales
    plus 48 B of route ids and weights per column. A helper returns 10,240 B of BF16 partials
    per column. Decode and verify use prequeued HIP graphs; prefill uses a two-entry DMA ring
    per helper and full-width requests for participating layers of a sub-chunk of up to 4,096
    tokens.
  - S10 starts with unsplit rounds. The Flash-Next split rule studied in the speed model reads
    the pre-MoE weights twice; DeepSeek qualifies any split separately rather than inheriting
    that rule or paying the extra read by default.
  - Failures poison the Engine with no fallback; S10 orders both mailboxes as in §8.2.
- **Interim adaptive residency (S11a).** The host-tail policy below describes the single-card and
  one-helper bring-up layouts. The no-tail pair uses
  [S12o adaptive pair residency](#s12o-adaptive-pair-residency) over the S12j and S12n mirrors.
  `--expert-residency adaptive` starts from the same solver and
  compiled prior as static. The shared `src/runtime/expert_offload` policy makes settled,
  same-class exchanges between pinned RAM and either GPU. It never exchanges directly between
  GPUs; the startup solver time-balances them, and timing does not gate placement. Every executed decode/verification forward counts distinct routed records per layer, including
  rejected or masked verification columns that ran. Prefill does not train the policy. Rates
  decay over a half-life of 1,048,576 routed-set lookups (move guard: one quarter); the cost model
  uses 6/16/273 µs per primary/helper/mapped lookup. Four pinned slack slots per class let a
  demotion publish before the promoted record reuses its slot. A helper registers the host pool;
  startup reserves that mapping's VRAM before assigning bank slots. No mirrors or flex slots are
  required. Idle polling settles queued exchanges if traffic stops.
- **Round diagnostics (S12b).** In a helper-enabled process, set
  `NINFER_DEEPSEEK_ROUND_TIMING` to the number of decode/verify forwards to skip before measuring
  (`0` measures from the first round). The setting is ignored without a helper. On orderly
  shutdown stderr reports `round-timing` and `round-timing-layer` means per shape, using the same
  device-local mailbox stamps as Flash-Next. `5090-local-us` spans publication to acquire entry:
  it includes the shared and local routed experts, not the dense work before publication.
  `5090-wait-us` includes the ready-response poll but excludes its payload copy. The helper's
  first wait includes launch skew. Later helper waits can include the primary's work between
  layers. `round-timing-tail` counts distinct `(layer, expert)` mapped records before adaptive
  moves, and measures return within 1, 4, 16 and 64 decode/verify forwards; the first 64 timed
  forwards seed the history but do not enter the reuse denominator. `round-timing-tail-layer`
  compares local branch and acquire means with and without a mapped record. None of the rows
  require a profiler. With the variable unset there are no extra CUDA stamps, events, copies or
  host route scans; there is no change to the helper's existing stamps.
- **Mirrors.** Static S10 has no mirrors. The
  [S12j design](#s12j-two-helper-program-and-adaptive-layer-balance) compares H2 copies in H1 slack
  and reclaimable 5090 mirrors in unused KV extents. Dispatch uses a deterministic assignment,
  never completion time; different assignments can change the individual BF16 partials.

### 4.6 Retention, tiers and checkpoints in v1

| Flash-Next feature | v1 | Reason |
|---|---|---|
| C1–C16 Engine scheduling, FIFO ingress, compact batches, prefill interruption at super-chunk boundaries, spare-lane short prefill | yes | the Engine is shared; Qwen remains at C1–C12 |
| Retained idle lanes, exact-prefix reuse at the current frontier | planned, not in the Engine yet (the adapter retains no lane; AGENTS.md) | 890 B/token: a 64K conversation is 58 MB |
| Disposable turns (`cache_write: false`) | yes | fork is 5.6 MB plus page copies |
| Reasoning-token budgets | yes | the close id 128822 |
| Cycle escape, framing repair | absent | Qwen-template-specific recovery; the contract says so |
| Saved rewrite/occupy checkpoints | no | full re-prefill is the behavior; exact truncation reuse (below) is the post-v1 alternative |
| RAM tier, SSD tier, idle-timeout eviction, live suspension, funded output windows | no | the `auto` pool at C12 (1.40 GB) holds every active reservation plus about 420K retained tokens; revisit only if retained-lane slots or retained KV, measured in serving, become the limit |
| KV extents lent to the expert cache (flex slots) | no | the interim layout is temporary and the final one has no tail |
| Adaptive residency | opt-in (S11a) | shared movement runtime; static remains the startup default |
| Mirrors | no in S10 | unique-record capacity and a timing-independent static route; revisit primary mirrors only with measured benefit (§4.5) |
| Speculation log, route-profile telemetry | yes | unchanged contracts |

**Exact truncation reuse (post-v1).** The global KV is append-only and indexed by position, so the
rows below any earlier position p stay valid; only the SWA rings at p are lost. Layer l's ring
over [p−127, p] needs layer l's inputs there, which need layer l−1's ring one window earlier, so
recomputing layer l over [p − 127·(40−l), p] rebuilds every ring exactly: about 2,600
token-layer-forwards, under a second, against 14–25 s to re-prefill 100K tokens. It also rebuilds
the compressor pending state, the Engram history and the DSpark rings, and gives prefix sharing
between lanes for the cost of a page copy. This derivation ([RA] §4.5) needs confirmation against
the reference (P5 against fresh prefill) before it is designed; it argues against designing
context checkpoints for this identity.

### 4.7 Constrained output (D7, decided)

The user decided on 2026-11-29 that JSON-schema, `json_object` and grammar-constrained output and
constrained tool calls are in v1. They land as stage S7d, after the Engine works (S7b), and S7d
must start from every correctness and speed fix that Flash-Next's grammar path needed rather than
rediscover them. It reuses the shared grammar machinery (today
`src/targets/qwen3_6/impl/frontend/token_grammar.*`, the tool grammar and the mask exchange; S8
moves the vocabulary-neutral part to a shared owner) with DeepSeek's tokenizer. Any
DeepSeek-specific code keeps the properties below, each proven by a test before the stage is done.

**Design inputs fixed in S8.**

- The token-grammar compiler, the matcher state and the mask fill take a vocabulary value (domain,
  decoded token bytes, stop ids) and size masks from its domain (§2.4). S8 tests mask construction
  over DeepSeek's 129,280-token vocabulary against an independent mask oracle, including counted
  strings (`maxLength` 120, 500, 4096) and bounded whitespace, and measures the per-round fill time
  on the CPU against Flash-Next's 0.70 ms per C4 K5 round.
- S8 result (2026-11-29, CPU, shared host at load about 16): masks from the shared owner over
  DeepSeek's vocabulary equal an independent byte-level recognizer of the JSON output contract on
  every one of the 129,280 tokens at every checked position, root and K5 chains, for `maxLength`
  120, 500 and 4096 (at the bound and one under), nullable `minLength` 30, a gate-shaped schema
  and gaps at the 65-character limit; XGrammar's byte matcher agrees on the reasoning prologue.
  Four lanes of K5 chains took a mean of 0.62 ms per round (gate-shaped, `maxLength` 120; max
  1.1 ms), 0.70 ms (120/500/4096 nested; max 2.3 ms) and 0.34 ms (`minLength` 30) on a quieter
  host, and 0.8, 1.1–1.5 and 0.4 ms at load 16, when Flash-Next's own gate bench measured
  1.3–1.8 ms alongside (its recorded quiet-host figure is 0.70 ms); no schema fell back to the
  grammar-rule path (`ninfer_deepseek_v4_1_flash_grammar_test --bench`).
- The reasoning prologue is the identity's: free text up to `</think>` (128822), then the
  constrained document. `encoding.py` renders content directly after `</think>`; whether up to two
  framing line feeds stay admitted, as for Qwen, is a measured S7d choice.
- `encoding.py` renders a system message's `response_format` into the prompt (`## Response
  Format:` and the schema). The Qwen frontend does not add the schema to the conversation. S7d
  follows `encoding.py`, the normative format: the request's schema is rendered into the first
  system message, and decoding is constrained as well.
- DSML tool calls need their own structural-tag syntax: `<｜DSML｜ calls>` blocks of `invoke`
  elements with a `name` attribute and `parameter` elements whose `string="true"` values are raw
  text and whose `string="false"` values are JSON, checked against the declared schema. The
  dispatch region reserves the DSML prefixes, as Qwen's grammar reserves `<tool_call` and its
  close tags, and a call is not rehearsed inside reasoning. Declared names are unique in the
  live mask; a repeat of an arbitrary additional name fails completed-argument validation.
  Patterns and recognized formats apply to decoded strings on completion; unknown formats are
  annotations. The [serving contract](../docs/serving.md#constrained-output) specifies remaining
  length checks, trigger truncation, bounded clean retry and framing-mismatch diagnostics.

**Correctness (each with a test on DeepSeek's tokenizer).**

- Bounded JSON whitespace: whitespace is allowed but bounded, so a model cannot emit
  whitespace-only output forever (Flash-Next `521476aaa`, `612755495`; user reproduction:
  thinking-off JSON was 6/6 whitespace-only before the fix, 48/48 valid after).
- Request JSON member order preserved (`c88d194f5`).
- Drafting under tool grammars and reasoning budgets; masked speculative verification compares
  with the reference rather than requiring cross-width greedy identity (`3f87440c3`, `a36408950`,
  `fbc66137b`).
- The mask stream drained on every exception path (`0abfa90de`).
- Mask-oracle tests: an independent oracle for token masks, including counted strings and large
  string boundaries (`d5b0b3744`, `4fe5f7b0c`, `3d06807c2`).

**Speed (stall classes seen in production).**

- Counted JSON strings (`minLength`/`maxLength`) kept in the token-mask FSM: speculative mask
  construction for bounded strings took 1.71 s per 4-lane K5 round before, 0.127 ms after
  (`bbe28208b`).
- `maxLength` above 64 must not fall back to the slow grammar-rule path: scalar per-string
  budgets and shared counted-string generation (`a8d81e94a`, `bedd23c14`; production incident
  2026-11-27 with a `maxLength` 120 schema: decode about 2 tok/s, CPU bench 508 ms per round
  against 0.70 ms).
- Bounded whitespace kept in the FSM (`d268d3863`).
- Tool grammars compiled once and cached (`f4878ff7f`).
- Mask exchange skipped for plain rounds and overlapped with the target forward for grammar
  rounds (`3df0eee4c`, `5f221a947`); masks only gate sampling. Measured on Flash-Next production
  (2026-11-28, `out/sol/mask-overlap`): fill p99 2.4 ms at 12 JSON rows, masks ready about 17 ms
  before the head, 0 late rounds. DeepSeek must show the same: an nsys check that no grammar
  round waits on masks.
- Graph-safe host copies for mask uploads (`8b60bfb05`).

**Acceptance tests for the stage.**

- The Flash-Next grammar test suites ported to DeepSeek's tokenizer (mask oracles, counted
  strings, whitespace bounds, tool calls, member order, exception drain).
- Schemas shaped like the local news app's (bounded strings with `maxLength` 120, 500 and 4096,
  nullable fields, `minLength`) at C1–C12 with DSpark on: all outputs valid, per-round mask fill
  within the overlap slack, decode speed within noise of unconstrained decode.
- Thinking on and off, reasoning budgets, p-less at temperature 1.5.

## 5. Ops and kernels

### 5.1 New Ops and their oracles

Every Op follows `docs/maintainer/op-development.md`: a contract in `include/ninfer/ops/`, an
implementation in `src/ops`, an independent naive FP64 oracle in its test (exact oracles for codecs
and index transforms), and real model shapes. Only the A8 routes are built: §1.4 fixes the profile,
and an A16 route is added only where P3 attribution shows A8 failing for a tensor.

| Op | Contract | Oracle and criterion |
|---|---|---|
| `linear` codec `GGML_Q5_K` (A8) | y = W·x with Q5_K weights, K ∈ {1280, 2304, 4096, 5120, 6144, 8192}, all model N; FP32 or BF16 out; the activation quantizer fused into the producer's epilogue | FP64 decode-and-matmul from the stored codes with FP64 activations; relative error bound for the A8 profile |
| `linear` codec `W8G32_F16S` A8 at K = 5120, N ∈ {512, 1280} | existing format; the A8 route is added if missing | same |
| `grouped_linear` | 8 independent [1024 × 4096] Q5_K blocks over 8 contiguous 4096-slices | FP64 per group |
| `embedding` (`GGML_Q5_K` or `BF16`) | row gather from mapped host rows | exact FP32 decode or widening |
| `engram_project` | `[k_0..3, v] = engram_kv · e` with Q5_K weights and the IQ4_NL row codes as exact int8 activations, FP16 d per 32 as activation scale | FP64 from the decoded rows |
| `engram_gate_inject` | the per-copy gate update ([MODEL] §6 item 33) | FP64 |
| `iq_clamped_experts` (CUDA) and `iq_clamped_experts_helper` (HIP, partial) | y_t = Σ_s W2_{e_s}(w_s·SiLU(min(G x, 10)) ⊙ clamp(U x, ±10)); d = 5120, i = 2304; codecs IQ1_M/IQ2_XXS/IQ2_XS per matrix; geometry (192 experts, top-6) and, for DSpark, (128, top-3) in its §3.2 format. Each block is decoded once and reused for every column routed to the expert | FP64 from the decoded codes; A8 criterion; helper partial against the same oracle after its BF16 rounding |
| `mhc_coefficients` | m = (hc_fn·flat(X))·rsqrt(mean(flat(X)²) + 1e-20); pre = σ(m·s0 + b) + 1e-6; post = 2σ(...); comb = Sinkhorn(20) | FP64; criterion on pre/post/comb |
| `mhc_pre_rmsnorm` | Σ_j a_j X_j then RMSNorm (eps 1e-20) to BF16 | FP64 |
| `mhc_post` | X'_k = post_k·f + Σ_j comb[j,k]·X_j | FP64 |
| `rope_interleaved_tail` (forward and inverse) | interleaved pairs on the trailing 64 dims; θ 160000 with the YaRN ramp (layers 2–39), θ 10000 without (0, 1, DSpark); position j·r for compressed rows | FP64 |
| `swa_kv_append` | kv_norm, RoPE, FP8 E4M3/UE8M0-32 codec; ring write at p mod 256 (decode, verify) or workspace write plus post-attention ring copy (prefill, §4.2) | exact codec oracle (scale 2^⌈log2(max(amax, 1e-4)/448)⌉, RNE, saturation per Q1) |
| `kv_compress` | ratio-2 softmax pooling with pending state, or ratio 1; norm; index K (k_norm, RoPE, MXFP4 codec) and main KV (RoPE, E2M1/E4M3-16 codec); paged write; per-column pending candidates | FP64 latent, then exact codec oracle |
| `index_select` (DeepSeek) | fused: index query projection epilogue, Σ_h ReLU(iq_h·ik)·w_h over the visible rows with MXFP4 inputs on FP4 MMA, and a streaming per-column radix select of the sorted top min(512, visible); an optional candidate-pool mask (layers 24–36); at layer 20 the 8-position block max, the pinned newest block and the top-2,048 block select fused into the same query-tiled pass. Each column's rows are scored in slices of at most 16,384 rows (scores stay in shared memory), each slice selects its own top 512, and a per-column merge kernel selects over the slice candidates (and the block maxima at layer 20). Workspace `index_select_workspace_bytes(columns, state, mode)` holds the candidates of one launch of at most 4,096 slice-columns (wider calls run several launches), zero when one slice covers a column | FP64 scores on the decoded state values; set equality, with tolerance only where the oracle's k-th and (k+1)-th scores are within the route's score error; the block stage by the same rule |
| `sparse_mqa_attention` | 64 heads × 512, K = V rows from a per-column window segment (ring and, in prefill, the staging workspace) plus an index list, scale 512^−½, sink in the denominator, invalid slots excluded; DSpark instance: ring rows plus 5 bidirectional block rows | FP64 from the dequantized state rows |
| `sqrt_softplus_route` | the score, bias top-6, normalization × 1.5 | FP64; selection compared outside near-tie margins |
| `stream_mean` 5120 FP32 instance | the mean of 4 FP32 copies of width 5120 | FP64 |
| `dspark_draft_sample` | five sequential steps: z_i = U_i + W2·W1[y_i] in FP32; top-16 candidates; a draw from softmax(z/T_d) over them; emits `selector_ids`/`selector_q` [16, K, B] in the accept Op's layout, the drafts and c_i | FP64 logits; the recorded (ids, q) equal the oracle's law; under a fixed RNG stream each draft is the inverse-CDF draw from the recorded q; a distribution test over many draws |
| DSpark dense `linear` (format per §3.2) | MXFP8 block-scaled A8 MMA (E4M3 activations with UE8M0 per 32, the reference profile), or the existing FP8 row-scaled route | FP64 |

### 5.2 Kernel strategy

All GGUF integer codes are exact as int8 (IQ1_M after the 8(g+δ) rewrite, IQ2 grid points ±{8, 25,
43}, Q5_K q ∈ [0, 31]). FP8 cannot represent 25 and 43, and the block-scaled FP4 MMA cannot
represent this alphabet ([FMT] §3.3). Int8 is therefore the exact tensor-core operand. Activations
are quantized to int8 per 32 with an FP32 scale. Q5_K's min term also needs the per-32 activation
sum. One kernel structure serves every T: weights are M, K steps are 32, tokens are N. The
in-kernel grid decode stays: every exact layout that removes the grid lookup is 14–50% larger, and
these kernels are bandwidth-bound at T = 1 on both devices ([RA] §4.2).

| Codec | sm_120a decode band (T ≤ 16) | sm_120a wide T, prefill | gfx1201 T ≤ 4 | gfx1201 T > 4, prefill |
|---|---|---|---|---|
| IQ2_XXS | grid (2 KiB) in shared memory; register decode into s8 A fragments; `mma.sync m16n8k32 s8`, one scale per 32 per K step | same kernel, N tiles 64–128 | grid in LDS; decode once per block, then `v_dot4_i32_iu8` per column (SIMT) | `wmma_i32_16x16x16_iu8` |
| IQ2_XS | grid 4 KiB; scale per 16, so `m16n8k16 s8` or a split accumulator | same | SIMT dot4 | iu8 WMMA, two 16-K halves |
| IQ1_M | `iq1s_grid_gpu` 8 KiB; exact q8 = 8(g+δ), so the δ correction disappears; scale per 16 | same | SIMT dot4 | iu8 WMMA |
| Q5_K (dense, 5090 only) | q in s8 fragments; per-32 scale d·sc; min term dmin·m·Σa from activation sums computed in the quantizing epilogue; `m16n8k32 s8` | same | n/a | n/a |
| Q8_0 as W8G32 | existing W8 route at A8, or the same int8 MMA | same | n/a | n/a |
| BF16 router, compressor, indexer projections | existing BF16 projection, FP32 accumulation | same | n/a | n/a |
| F32 `hc_fn` (24 × 20,480) | SIMT FP32 GEMV fused with the RMS and the Sinkhorn epilogue | the same per column | n/a | n/a |
| Index Q·K (MXFP4 state) | `kind::mxf4nvf4` block-scaled MMA with UE8M0 per 32: exact products, FP32 accumulation | same | n/a | n/a |
| Sparse core (FP4/FP8 state rows) | decode rows to BF16 in shared memory (exact); BF16 MMA, 64 heads as M, split-KV over 640 rows | prefill tiles over queries | n/a | n/a |
| DSpark experts and dense | per §3.2: `kind::mxf8f6f4` block-scaled MMA, or the existing FP4 expert and FP8 row routes | same | n/a | n/a |

**Device facts.** The R9700 has more int8 throughput per byte of DRAM bandwidth than the 5090
(about 600 against 470 int8 TOPS per TB/s), and more FP32 and LDS throughput per byte. IQ decode is
not structurally harder there. The R9700 risk is reaching those peaks: vector-ALU dual-issue in the
decode loop, WMMA 16×16×16 tile shapes at per-expert T = 1–3, and LDS bank conflicts in the grid
gathers (risk R2).

**Per-expert T.** Decode rounds run the expert kernels at one to two columns per expert: a C1 K5
verify routes 36 lookups per layer to about 23 distinct experts (1.6 columns each), and C12 K0
gives about 1.2. The floors that matter are therefore at per-expert T = 1, 2 and 3 on both devices,
not at T ≥ 8.

**Bandwidth targets.** These are performance targets, not stage gates: M0's prototypes test them
before any production kernel exists, and the S2–S4 correctness gates do not include them. The
`tools.kdev` bound classifier confirms each kernel's recipe before code ([FMT] §3.3–3.4).

| Kernel | Device | Per-expert T = 1 | T = 2–3 | T ≥ 8 |
|---|---|---|---|---|
| IQ experts | 5090 (1,792 GB/s) | ≥ 65% (1.16 TB/s) | time within 10% of T = 1 | ≥ 80% |
| Dense Q5_K and Q8_0 | 5090 | ≥ 80% (1.43 TB/s) | ≥ 80% at T = 6 | ≥ 85% |
| IQ experts | R9700 (640 GB/s; 620 GB/s measured random-record roof) | ≥ 65% (415 GB/s) | time within 10% of T = 1 | ≥ 75% |
| DSpark experts and dense | 5090 | ≥ 70% | | ≥ 80% |
| Sparse core | 5090 | ≤ 8 µs per layer at C1 | | |

**S2 measured (2026-11-29).** The dense Ops are `linear` over an I8G32 activation (int8 per 32 rows,
FP32 scale, group-major storage) for the GGML_Q5_K and W8G32 problems, `grouped_linear`
(attn_output_a), the GGML_Q5_K embedding (FP32 out), and `i8g32_quantize` with a fusable device
quantizer. There are two routes: a decode band for T ≤ 16 (one 16-row tile per CTA, K split over
warps) and an activation-staged route above that (a cp.async ring shared by 4–8 row warps, token
tiles of up to 72). Rates are model bytes per call on the RTX 5090, CUDA-graph chained over weight
copies larger than the L2 (`ninfer_s8_a8_bench --graph-chain 16`):

| Problem | T = 1 | T = 6 | T = 16 | T = 72 | T = 4096 |
|---|---|---|---|---|---|
| attn_q_a W8 [1280,5120] | 6.4 µs, 61% | 61% | 50% | 31.7 µs | 221 µs |
| attn_kv W8 [512,5120] | 4.5 µs, 35% | 34% | 28% | 29.6 µs | 94 µs |
| attn_q_b [32768,1280] | 19.8 µs, 82% | 82% | 75% | 30.9 µs, 61% | 1.31 ms |
| attn_output_a 8×[1024,4096] | 17.9 µs, 72% | 78% | 72% | 30.0 µs, 51% | 1.25 ms |
| attn_output_b [5120,8192] | 20.6 µs, 78% | 79% | 72% | 49.3 µs, 34% | 1.47 ms |
| shexp gate or up [2304,5120] | 8.0 µs, 57% | 57% | 48% | 31.0 µs | 415 µs |
| shexp_down [5120,2304] | 7.2 µs, 63% | 64% | 52% | 22.8 µs | 364 µs |
| engram_kv [25600,6144] | 71 µs, 85% | 85% | 81% | 124 µs, 51% | 5.30 ms |
| head [129280,5120] | 284 µs, 89% | 90% | 89% | 384 µs, 66% | — |

- One decode step's dense bytes (40 layers, 2 Engram layers and the head, 5.27 GB) run at 72% of
  1,792 GB/s at T = 1. The ≥ 80% target is met by attn_q_b, engram_kv and the head; the small
  problems are below it.
- shexp_down's 55% M0 floor was mostly launch cost: a cold stream-launched call measures 10.2 µs
  (event-timed, launch included), while the graph-chained call measures 7.2 µs (63%). The rest is
  the ramp of an 8 MB kernel; fusing gate|up and stacking q_a|kv (one launch over both tensors,
  M0's 73.5%) are the remaining levers for the small problems.
- The staged route is 4–20× above the s8 MMA issue floor at T = 4096 (q_b 1.31 ms against
  341 µs). The per-sub-block FP32 scale epilogue is about as costly as the MMA, and occupancy is
  one CTA per SM. Prefill tuning is open.
- The embedding from mapped host memory reads 47 GB/s of rows at T = 4096 (PCIe), and 4.9 µs at
  T = 1.
- Every Op passes its FP64 oracle suite at every P2 width and route boundary, both with random
  codes and with the real artifact's tensors (layer 5, the layer-1 Engram, the head and the
  embedding); compute-sanitizer memcheck, racecheck and synccheck are clean.

Register pressure is the main 5090 kernel risk. Flash-Next's F3 C=16 gate|up schedule sits at 214
registers; the IQ grid gather adds about 4 per 8-weight group. S3 starts from the Flash-Next tile
skeleton and re-tunes C.

**Contingency.** If the R9700 prototype stays ALU- or LDS-bound below 55% after tuning, a
helper-side record layout up to 1.3 times larger could live in the final layout's 16.3 GB of helper
slack under static placement. It would break same-codec exchange between devices, so it is held
only as the R2 contingency.

### 5.3 Flash-Next Ops: re-parameterized, not copied

Op ownership follows the mathematical contract, so no Flash-Next Op is copied.

| Flash-Next piece | Treatment |
|---|---|
| `moe_experts` grouping, job claim, persistent grid and deterministic merge (`moe_group_kernel`, the tile skeleton) | the target-neutral parts move to a shared kernel header in `src/ops/kernel/`, parameterized by expert count, top-k, d and i; both expert Ops use it. Flash-Next's `moe_experts` keeps its own contract (unclamped, its codecs) |
| `moe_expert_cache` admit/fill, `moe_expert_partition`, the helper partial/join contract | re-parameterized by record byte class, expert count, top-k and hidden width |
| `qsa_index_select` | unchanged: QSA keeps its fused Op and its production path. Only the radix-select machinery moves to `src/ops/kernel/`, shared by `qsa_index_select` and DeepSeek's `index_select` |
| `sample`, p-less, `speculative_prepare_verify_inputs`, `speculative_accept_greedy_drafts`, `token_logprobs` | reused with token domain 129,280 and BF16 logits |
| `stream_mean` | a new registered geometry: 5120 wide with FP32 input (its registered geometry is BF16 [2560, 4, T]), with its own oracle |
| `embed_gather`, `rmsnorm`, `bf16_projection`, `linear` | reused with new codec instances |
| HIP mailbox, `hip_device`, `expert_mailbox*` in `src/core` | reused unchanged; packets are width-parameterized |
| `ple_inject`, the GDN Ops, QSA attention, `hyper_connection` | not used (different mathematics) |

### 5.4 Extractions done with this target

AGENTS.md forbids duplicated logic, and a second target needs the same mechanisms. Four extractions
therefore land, each with its current users moved onto it in the same series. Their gate is
Flash-Next's helper Engine suite (and the Qwen3.6 Engine suite for the fourth) with exact output
equality and no speed change beyond noise. They are ordered by first need (§8.2).

1. **Core paged row store** (S6a, before S7a, which needs the Engram reader). It comes from
   Flash-Next's `impl/ngram_table.*` without the `int8_row` codec.
2. **Executor frontend types** (S6a, before S7b). `ConcurrentExecutor` names `qwen3_6::Frontend` and
   `OutputSession` directly (34 sites) and `Engine::Impl::frontend()` returns the Qwen type. Both
   take the types from the target instance through a closed variant over the concrete frontends;
   there is no virtual plugin interface. `src/serve` and `apps/cli` are already target-neutral.
3. **`src/runtime/expert_offload`** (S6b, before S7c). Helper set, round submission and join, bank
   and slot directories, residency movement and policy, primary mirrors and flex refill. It starts
   from Flash-Next's `impl/runtime/expert_*` and from the dropped two-instance work on
   `flash-next-dual-helper` (17 commits: `ExpertHelperSet`, the shared HIP host registration, the
   helper-side join; for example `0c4df0ac8`, `2ae8d9283`), which become the two-helper base.
   Flash-Next-specific policy (F3 tail weighting, flex value, KV-extent lending) stays in the
   Flash-Next package as parameters or code; the shared owner takes a record value from the target.
4. **`src/runtime/speculation`** (S6b, before S9). The per-batch K table and request-local
   step-down (`speculative_policy.h`), the target-neutral chain-commit helpers of
   `speculative_impl.h` and `verify_impl.h`, and the p-less proposal calibration
   (`src/targets/qwen3_6/impl/runtime/p_less_draft_calibration.h` and its state in Flash-Next's
   `state.h`). Flash-Next and the Qwen3.6 family move onto it.

## 6. Correctness

### 6.1 Independent reference: `tools/reference/deepseek_v4_1_flash/`

- **Implementation.** Python 3.11 with numpy, run under `python3 -I`. It is written from [REF]
  `model.py`, `kernel.py` and `engram.py` and from the ggml dequantization formulas, and it shares no
  code with production.
  - `gguf_read.py` is the metadata and tensor index reader.
  - `codecs.py` holds exact decoders for IQ1_M, IQ2_XXS, IQ2_XS, Q5_K, Q8_0, IQ4_NL, MXFP4 and
    MXFP8, cross-checked bit-exactly against gguf-py on random and sampled real blocks. Its
    `.ninfer` record decoder is written from `storage-layouts.md`.
  - `state_codecs.py` holds the FP8 SWA, E2M1/E4M3-16 and MXFP4 state quantizers.
  - `engram.py` hashes the rows; its cross-check is the GGUF's `ple.*` constants, already matched in
    [MODEL] §6 item 32.
  - `forward.py` and `dspark.py` are the model and the drafter. `dspark.py` implements the §3.3
    proposal law and serves M0's acceptance measurement.
- **Two numerics profiles.**
  - **Exact** (the oracle): the logical formulas from the decoded weights in FP64, with the
    persistent state codecs applied as specified state.
  - **Reference FP8 activations**: the same, with [REF]'s own activation profile switched on, FP8
    E4M3 with UE8M0 per 32 before every GEMM and FP8 before `wo_a` ([MODEL] §3 item 22). Its KL
    against the exact oracle is the publisher's own numerics envelope, which depends on no other
    engine.
- **Layer streaming.** Weights cannot be held: the kept experts alone are 54 GB per layer in FP64.
  The reference therefore runs one layer at a time for all panel tokens.
  1. It reads the layer's GGUF bytes (about 1.75 GB) and decodes the dense tensors to FP64 (about
     1.4 GB).
  2. It decodes one routed expert at a time (283 MB in FP64) and applies it to the tokens routed to
     it.
  3. It keeps X for every token (160 KB per token in FP64), the sources' compressed rows and the SWA
     rows of the current layer.

  Engram rows are read from shard 6 by offset. Host RAM is about 20 GB for a 32K-token panel,
  within the floors. It uses 8 threads at most, under the shared-host limit.
- **Cost.** The matmul cost is 32 GFLOP per token. A 4 × 1,024-token FP64 panel is about 130 TFLOP,
  roughly 15–30 minutes at 8 threads per profile. The long panel of 40K tokens is about 1.3 PFLOP.
  It runs in FP32 (numpy sgemm with FP64 reductions in norms, softmax and scores), which AGENTS.md
  allows for a naive oracle: about 2–3 hours, once per qualification.
- **Routes.** The reference also writes the routes per token and layer, which confirm M0's
  llama.cpp route counts on the P3 positions.

### 6.2 Panels and gates (D8, decided)

ISTA already benchmarked this quant (SWE-bench Verified 77.0, LiveCodeBench v6 88.57, reasoning
effort 50). The card does not say which engine produced the scores: it gives llama.cpp (b11870 or
later) run instructions and names Strata as optimized together with the builds. NInfer runs no
task benchmark: the gates show that NInfer computes the published model within the numerics
envelope of the publisher's own activation profile. llama.cpp is a secondary comparator for
attribution, not a gate.

| Panel | Content | Gate |
|---|---|---|
| P1 codec | every tensor of the artifact decoded from both files (§2.3 item 6); the tier file byte check | exact |
| P2 Op | each Op of §5.1 against its FP64 oracle at the real shapes, T ∈ {1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48, 72, 4096}, every codec pair; compute-sanitizer memcheck and racecheck on kernels with shared-memory staging; HIP numerical tests on the R9700 | each Op's named criterion; sanitizer clean |
| P3 model, short | teacher-forced 8 × 1,024 tokens of coding text (agent transcript slices and source code) against the exact FP64 reference, with the reference FP8-activation profile, the primary comparator, against the same | the model gate |
| P4 model, long | one 40K-token coding sequence (exercises ratio-2 groups, the 16,384-position candidate pool restriction at layers 24–36 and the 512 top-k) against the FP32 reference, both profiles | the model gate |
| P5 route invariants | chunked prefill against decode; sub-chunk sizes 512/4,096; B = 2, 4, 12 batched against solo; graph against eager (bit-identical); verify of W columns against W sequential decodes; static, mirrored and relocated pair assignments once bring-up is retired; retained-lane reuse and fork against fresh prefill | Bit identity for the same executed route and assignment (graph vs eager); route-floor envelope for batched vs solo, including B = 2, and across pair assignments |
| P6 llama.cpp (secondary) | the same P3/P4 token streams through llama.cpp b11870 or later (CUDA build, the same six shards), logits saved with `llama-perplexity --kl-divergence-base`. The record documents llama.cpp's real per-op numerics: the build and flags (`--n-cpu-moe`, `--no-op-offload` or not), which expert matmuls run on the CPU (Q8_K activations, int8 per 256) and which on the GPU (Q8_1 MMVQ, int8 MMQ, or IQ1_M's dequantize plus FP16 cuBLAS beyond the MMVQ batch), and its KV state types (whether it applies the FP8 SWA, FP4 compressed-KV and MXFP4 index codecs or stores BF16/F16) | recorded, not a gate: llama.cpp's KL against the oracle and NInfer-against-llama.cpp KL and top-1, beside the gate result; a NInfer KL above llama.cpp's triggers per-layer attribution before merge |
| P7 DSpark | drafter Ops against `dspark.py`; the existing lossless distribution test of the accept Op with 16-candidate recorded laws; acceptance per hop on P3 under p-less 1.5 | exact distribution test; acceptance recorded |
| P8 smoke prompts | a few coding prompts through the HTTP server at effort 50: a code-generation task, a multi-turn DSML tool-call exchange (OpenAI and Anthropic), a reasoning-budget cap and a `none` effort turn | well-formed tool calls and reasoning framing, correct code on the generation task |
| Engine and serving | Engine tests with the real artifact; OpenAI and Anthropic schema tests for DSML tool calls, effort values and rejections | pass |

For cross-build comparisons of the same static route, P5's `--speed-rounds 0 --logit-output FILE`
writes the decode and verify logits in run, round, then column order. Compare the files byte for
byte only when both builds use the same `p5.cpp` and run options; adding a cell such as B8
changes the dump layout. Matching aggregate correctness reports alone do not establish bit identity.

**Model gate** (P3 and P4). The envelope E is the reference FP8-activation profile's mean
KL(oracle‖ref-FP8), with its p99 and top-1. Pass when NInfer's mean KL(oracle‖NInfer) ≤ 1.10 × E,
its p99 ≤ 1.25 × the profile's p99, and its top-1 agreement with the oracle ≥ the profile's minus
0.5 points. llama.cpp's KL is not part of the gate: its numerics mix profiles, and its KV state
types may differ from the reference codecs, which P6 records. Where E is below the panel's
resolution, the gate is the route-floor envelope instead: KL
against the oracle within the KL between NInfer's own prefill and decode routes. Flash-Next adopted
that rule after a threshold set below panel resolution failed (phase C, 2026-11-18).

## 7. Speed model

All values are model outputs, not measurements. M0 measures the decisive inputs (§8.1) and the
model is re-evaluated with them before S1–S5.

### 7.1 Assumptions

- **Dense.** 5.63 GB per round (every dense tensor except `token_embd`, read once at any T) at 1.43
  TB/s. Before the MoE: attention projections, `hc_fn` and the router (3.86 GB) plus the indexer,
  compressor and `engram_kv` weights (0.34 GB), 2.94 ms. After it: the shared expert (0.97 GB,
  0.68 ms) and the head with sampling (0.37 ms).
- **Experts.** Records average 8.6 MB. The distinct experts per layer are 192(1 − (1 − d_lane/192)^C),
  where d_lane = 192(1 − (1 − 6/192)^(1+ρ(W−1))) and ρ = 0.6 is the verify-column route
  independence (1 = independent columns). This assumes uniform routing apart from ρ, which is
  pessimistic if coding traffic concentrates.
- **Rates.** 5090 experts run at 1.2 TB/s, R9700 experts at 0.45 TB/s and host-mapped reads at 45
  GB/s (Gen5 x16).
- **Lookup shares** (5090 / helpers / host). Bring-up: 38–70% / none / the rest. Interim with
  DSpark: 50% / 47% / 3%; without: 55% / 43% / 2%. Final with DSpark: 44% / 30% (x8) + 25% (x4);
  without: 51% / 27% + 22%. The final shares are the time-balanced solver's at the model's rates
  (§4.5); the 5090 share is set by its VRAM.
- **Exchange.** 25 µs per layer on x8 and 30 µs on x4 (Flash-Next measured 17–37 µs on x4). The
  payload is 5.76 KB up and 10.24 KB down per column. Links run at 6.5 GB/s on x4 and 26 GB/s on
  x8.
- **Overlap.** Flash-Next's lane-split policy: a split only at C ≥ 5, W ≥ 3 and T ≤ 48. A split round
  is max(5090 busy with the pre-MoE dense read twice, busiest helper) × 1.07 plus the fixed cost.
  Every other round is serial per layer: pre-MoE dense, then max(5090 MoE branch, busiest helper),
  then the head.
- **Fixed cost per round.** 40 layers × (10 µs launch + f) + 20 µs per column (attention core, mHC,
  sampling) + 18 MB per lane of KV and indexer reads at 32K context + 0.19 ms of exposed Engram
  latency + 0.06 ms of DSpark ring maintenance when DSpark is resident. f is the fixed per-layer
  compute beyond launch, **25 µs central**, range 0–65 µs:
  - Flash-Next's measured C1 K0 is 129.5 tok/s, a 7.72 ms round over 48 layers for at most about
    3.5 GB of bytes (a 2 ms floor): about 106 µs per layer is not weight bandwidth, against 41 µs
    in the first version's model (fixed cost plus exchange latency). f = 65 µs is Flash-Next's rate.
  - DeepSeek has more small Ops per layer (two mHC coefficient passes, the A8 quantizers, RoPE
    forward and inverse, the state codecs), so f = 0 needs everything fused. The 25 µs central
    assumes the §4.1 fusion budget; M0 calibrates it.
- **DSpark draft.** 3 stages × (127 MB attention + 35 MB shared + distinct experts of 18.8 MB over
  5C draft positions) + `main_proj` (79 MB) + the head (455 MB) + 5 Markov steps reading
  `markov_head.head` (330 MB), at 1.43 TB/s, plus 0.4 ms latency and 3f. That is 1.98 ms at C1.
  This assumes exact ingest (7.93 GB resident); §3.2's smaller candidates raise the 5090 share.
- **Acceptance.** Per-hop α = 0.55 / 0.70 / 0.80, so τ(K5) = 2.2 / 2.9 / 3.7 tokens per verify. The
  0.70 prior is DFlash2's measured 69–74% on Flash-Next, a different drafter and target; DSpark
  was trained against the unpruned FP8/FP4 model. [DSPARK] reports τ 3.1–6.2 at temperature 1 with
  block 7 on Qwen3. The best arm per C is taken, including K0 with DSpark resident.
- **Flash-Next baseline, one curve.** p-less 1.5 on the current build: C1 250 and C12 1000 tok/s
  (the user's figures). C4 and C8 are provisional at about 665 and 795: the 2026-11-20
  helper-placement table's greedy 554 and 612 raised by 20% and 30%, the gain the current build
  shows at C12 scaled down. M0 measures both under p-less and replaces them.
- **Weights.** Decode time share C1 62%, C2–C4 22% (the C4 row), C5–C10 12% (the C8 row) and
  C11–C12 4%. The weighted figure is the share-weighted mean of the per-C ratios.

### 7.2 Decode throughput, final two-helper layout (aggregate tok/s)

Central assumptions (f = 25 µs, ρ = 0.6, time-balanced helpers, the provisional baseline). The
best arm is in parentheses.

| C | Flash-Next (provisional p-less) | K0, DSpark resident | No DSpark loaded | DSpark α .55 / .70 / .80 | Ratio at α .70 |
|---:|---:|---:|---:|---|---:|
| 1 | 250 | 134 | 138 | 170 (K3) / **219** (K4) / 274 (K5) | 0.88 |
| 4 | ≈665 | 350 | 369 | 360 (K2) / **436** (K3) / 528 (K5) | 0.66 |
| 8 | ≈795 | 491 | 525 | 518 (K2) / **618** (K3) / 745 (K5) | 0.78 |
| 12 | 1000 | 583 | 627 | 609 (K2) / **737** (K3) / 903 (K5) | 0.74 |
| Weighted | 1.00 | 0.55 | 0.57 | 0.64 / **0.81** / 1.00 | **0.81** |

**Central estimate 0.81, range 0.58–1.07.** The range combines the two largest unknowns:

| f per layer | α 0.55 | α 0.70 | α 0.80 |
|---:|---:|---:|---:|
| 0 µs | 0.70 | 0.87 | 1.07 |
| 25 µs (central) | 0.64 | **0.81** | 1.00 |
| 50 µs | 0.60 | 0.76 | 0.94 |
| 65 µs (Flash-Next's rate) | 0.58 | 0.73 | 0.91 |

One-at-a-time sensitivity at the central point:

| Input | Values | Weighted |
|---|---|---|
| Verify-column route independence ρ | 0.3 / 1.0 | 0.95 / 0.70 |
| R9700 expert rate | 0.35 / 0.52 TB/s | 0.72 / 0.86 |
| Helper shares | the first version's 35% / 20% instead of 30% / 25% | 0.75 |
| Baseline | the first version's greedy C4 554 and C8 612 | 0.87 |

What changed against the first version's 0.90: the fixed cost (−0.06 at 25 µs), Flash-Next's split
policy with the doubled pre-MoE read and the omitted 0.34 GB of pre-MoE dense (about −0.04),
DSpark's Markov bytes and ring maintenance (about −0.01), time-balanced helpers (+0.06) and the
consistent baseline (−0.06).

Two consequences:

- **Speculation makes the round helper-bound.** At C1 the K4 verify round reads 7 GB of experts
  against 5.6 GB of dense, so a verify column costs about 0.8–0.95 ms against 0.6 ms for
  Flash-Next. DSpark gives about +63% at C1 at α 0.70, where DFlash2 doubles Flash-Next's C1, and
  the best C1 arm is K4 below α 0.75.
- **DSpark's VRAM matters at high C.** Without DSpark loaded, the 5090 holds 7.9 GB more experts,
  so K0 at C8–C12 is 7% faster than K0 with DSpark resident. C1–C4 carry 84% of the decode time,
  so DSpark stays resident; §3.2's budget candidates recover part of the difference.

### 7.3 Interim one-helper layout

With DSpark resident, 3% of lookups on the 16.5 GB host tail, central f and α 0.70: C1 175 (K4),
C4 316, C8 381, C12 484 tok/s, **0.62** weighted (0.46–0.79 over α 0.55–0.80 and f 0–65 µs). K0 is
118 / 268 / 353 / 406 (0.45). A single x4 R9700 carries 47% of the lookups and bounds every C.
The host tail costs 1.4 ms per round at C1 (62 MB at 45 GB/s) and 13.9 ms at C12 (628 MB); at C1
it hides under the helper branch, and from C4 up it is the largest interim term.

The interim numbers depend on routing skew (K0 / best arm at α 0.70, central f):

| Tail share of lookups | 5090 / R9700 share | C1 | C4 | C8 | C12 |
|---:|---|---:|---:|---:|---:|
| 1% (strong skew) | 55% / 44% | 120 / 181 | 278 / 329 | 369 / 437 | 426 / 509 |
| 3% (assumed) | 50% / 47% | 118 / 175 | 268 / 316 | 353 / 381 | 406 / 484 |
| 8% | 40% / 52% | 100 / 129 | 179 / 203 | 215 / 238 | 239 / 293 |
| 24% (uniform routing) | 30% / 46% | 58 / 67 | 80 / 88 | 90 / 102 | 98 / 119 |

Uniform routing would make the one-helper interim layout unusable. If M0 finds a tail share above
6%, the interim layout drops DSpark, which shrinks the tail to 8.5 GB, and DSpark waits for the
second card (D4).

### 7.4 Bring-up layout (5090 and pinned host tail, no helper)

K0 only, central f. The hottest 24.7 GB of experts are on the 5090 and the other 41.3 GB are read
in place from pinned host memory at 45 GB/s.

| 5090 share of lookups | C1 | C4 | C8 | C12 |
|---:|---:|---:|---:|---:|
| 38% (uniform: the byte share) | 29 | 34 | 37 | 40 |
| 55% | 37 | 45 | 50 | 53 |
| 70% | 49 | 64 | 71 | 76 |

This was a bring-up and qualification layout, not a deployment mode (D9).

### 7.5 Where the time goes

Final layout, K0 rounds with DSpark resident, central f, ms per round:

| | C1 | C4 | C8 | C12 |
|---|---:|---:|---:|---:|
| Dense before the MoE (attention projections, indexer, compressor, `engram_kv`, `hc_fn`, router) | 2.94 | 2.94 | 2.94 | 2.94 |
| 5090 MoE branch (shared expert plus local experts) | 1.44 | 3.57 | 6.11 | 8.35 |
| R9700 #2 branch, x8 (exchange, wire, experts) | 2.40 | 6.35 | 11.07 | 15.25 |
| R9700 #1 branch, x4 | 2.45 | 5.97 | 10.22 | 14.01 |
| Head and sampling | 0.37 | 0.37 | 0.37 | 0.37 |
| Fixed cost (launch, f, per-column compute, KV reads, Engram, ring) | 1.68 | 1.78 | 1.91 | 2.04 |
| **Round** (K0 rounds never split) | **7.44** | **11.44** | **16.29** | **20.59** |
| DSpark draft (when speculating) | 1.98 | 3.33 | 4.51 | 5.25 |
| Distinct expert bytes per round | 2.1 GB | 7.9 GB | 14.8 GB | 20.9 GB |

- **Dense bytes** (5.63 GB) dominate C1, where 70% of the bytes are dense ([FMT] §3.1), and the
  fixed cost is the second term. From C4 up the round is bound by R9700 bandwidth: both helpers
  together give 0.9 TB/s against the 5090's 1.2, and the 5090 holds only 25% of the expert bytes.
- **Engram.** 48 rows per column (6.9 KB device side); about 0.1–0.2 ms exposed at C1 (§4.4).
- **Indexer and KV per lane** (key-scan reads plus the 8.3 MB of SWA and selected rows; [MODEL] §7
  item 37):

  | Context | Reads per lane per round | Time at 1.43 TB/s |
  |---|---|---|
  | 4K | 10 MB | 7 µs |
  | 32K | about 18 MB | 13 µs |
  | 128K | 35 MB | 25 µs |
  | 1M | 191 MB | 0.13 ms |

  At 1M the indexer also costs 22 GFLOP per column on FP4 tensor cores (about 0.03 ms each). Long
  context is cheap per lane in decode, and it matters only at 1M and C12.

### 7.6 Levers, ranked by expected value at the C1-weighted mix

1. **DSpark (S9).** About +63% at C1 at α 0.70.
2. **Fixed-cost fusion (S5).** Each 25 µs per layer is worth about 0.05–0.06 weighted.
3. **The drafter budget (§3.2, decided in M0).** Each 5 points of 5090 lookup share is about +0.06.
4. **Time-balanced placement from measured route profiles (S7c, S10)**, then adaptive residency.
5. **L2 prefetch of the next layer's weights.** Not admitted. S14c (§8.2) confirmed that
   several prefetched projections retain a latency benefit, but every explicit fill policy
   regresses at zero helper wait. Early reads within the existing projection launch (no extra
   weight traffic) pass the replay gate at selected widths; Program qualification is pending.
6. **Confidence scheduler** (S11, from S9 logs). A few percent at C1 when acceptance is uneven.
7. **Dense re-quantization of Q5_K to NVFP4 (lossy, D6).** About −1.0 GB per round, so −0.7 ms at
   every C. It needs quality evidence that does not exist yet.

## 8. Staged implementation order

Rules for every stage:

- **Before GPU time.** A read-only correctness review of the diff comes first (the user's
  instructions). Kernel stages get an Opus review; other stages get a pi Terra review. Each design
  gets two reviews: one for correctness, one that challenges it with alternatives.
- **GPU locks.** 5090 work runs under `flock /tmp/ninfer-gpu-queue.lock` and R9700 work under the
  coordination lock, per step, after a 5-second idle check. Check `free -g` against the floors (20
  GB free with a helper, 45 GB without) first.
- **Builds.** At most 8 jobs (`NINFER_DEV_JOBS=8`) in the `ninfer-builder-dylan` container. One build
  and one GPU job run at a time.
- **Gates.** Stage gates are correctness gates. Speed is measured in M0 (prototypes) and S11 (the
  finished feature in serving).
- **Timing.** The user's merge train has GPU priority. Kernel stages use short slots between its
  steps.

### 8.1 Stage M0: measurement (first, about one week)

M0 builds nothing that ships, and no user-facing llama.cpp serving is planned: agents use
llama.cpp only as a development and measurement tool. Its llama.cpp is a build of b11870 or later with CUDA (and HIP only if
a route needs it), made in its own container from a stock CUDA 13.1 devel image, or in a session
scratchpad, with source and build tree outside the repository; the shared `ninfer-builder` images
are not changed. It builds with `-j 8` while no other build runs. Its GPU runs take the 5090 or
R9700 lock per step, and its CPU-resident expert runs (`--n-cpu-moe`) need about 40 GB of host page
cache (R7), so they run when `free -g` shows the helper-off floor plus that.

| Item | Method | Output | Cost |
|---|---|---|---|
| M0.1 Route dump | a small tool over llama.cpp's eval callback (`cb_eval`) that writes, per token and layer, the MoE top-k ids and weights, the inputs of layers 37–39 (mean over the 4 copies) and the final BF16 logits; run teacher-forced on about 16 local coding-agent conversations (2K–8K tokens, about 64K in all) and on text generated by llama.cpp at the model's recommended sampling | the dump that M0.2–M0.4 read | 1 day; 5090 lock for the runs |
| M0.2 Routing skew | from M0.1: the lookup share of the hottest 16.8 and 24.7 GB of expert bytes (by distinct hits per round) and of the coldest 8.5 and 16.5 GB, per layer and per conversation; per layer, the experts covering 90%, 99% and 99.9% of lookups; a placement trained on half the conversations against hindsight on the other half (Flash-Next's offline counts mispredicted live traffic by 26 points); distinct experts per round at C = 4, 8, 12 from random conversation mixes against the §7.1 formula | the §7 shares; per-layer 5090 slot counts; whether a per-layer kept count below 192 would remove the interim tail (recorded only: a router mask is a model change outside lossless ingest) | CPU, hours |
| M0.3 Verify-column correlation | from M0.1: distinct experts per layer over W consecutive positions, W = 2..6, per side of the M0.2 placement; fit ρ | ρ for the §7 model and the K table's shape | CPU, hours |
| M0.4 DSpark acceptance | download shards 44–46 and the small base files (§3.1); `dspark.py` (from S0's codecs and the §3.3 law) fed the M0.1 layer 37–39 means and target logits; per hop, Σ_c min(p'(c), q(c)) with p' the p-less 1.5 target law and q the 16-candidate law at the calibrated T_d; every §3.2 candidate (exact, registered formats after the span scan, pruned experts with routes counted by the same run, the Lucebox draft through its GGUF); c_i logged with each hop. A llama.cpp `--spec-type draft-dspark` run gives a quick token-match lower bound | α per candidate and per hop; acceptance per GB; the confidence data for S11; the drafter route counts for pruning | 2–3 days, mostly CPU |
| M0.5 Fixed-cost calibration | apply the §7.1 model to Flash-Next's measured rounds (C1 K0 129.5 tok/s and the helper-placement table); price DeepSeek's critical-path kernels per layer from Flash-Next's existing graph node traces, and from one nsys capture of a Flash-Next C1 K0 decode if the traces lack per-node times | f for §7, and the per-layer budget S5 must design to | half a day; at most one short 5090 run |
| M0.6 Kernel prototypes | prototype kernels on synthetic codes at the real record sizes and the candidate record layout: IQ experts for all three codecs at per-expert T = 1, 2, 3, 6 on the 5090 (register decode into s8 MMA) and on the R9700 (decode once, dot4 per column; iu8 WMMA at T = 6); dense Q5_K at T = 1 and 6 on the 5090 | achieved bandwidths against §5.2; the joint record layout (M6) | 3–4 days; short 5090 and R9700 slots |
| M0.7 Flash-Next re-baseline | one `serve_bench.py` run under p-less 1.5 at C4 and C8 on the current Flash-Next build, as the user serves it | the §7 baseline's C4 and C8 cells | about 30 minutes of 5090 + R9700 |

**Exit criteria.** M0 ends with §7 re-evaluated on its measured inputs. S1–S5 start when all of
these hold:

1. **Drafter.** The best §3.2 candidate reaches a mean per-hop acceptance α ≥ 0.60 on coding text
   under p-less 1.5.
2. **Routing.** The hottest 25% of expert bytes take at least 35% of lookups, and ρ ≤ 0.8. For the
   interim layout only: the coldest 16.5 GB take at most 6% of lookups (otherwise D4's no-DSpark
   interim applies; this does not stop the project).
3. **Fixed cost.** The calibrated f is at most 50 µs per layer with the §4.1 fusion plan.
4. **Kernels.** The 5090 IQ prototype reaches 55% of 1,792 GB/s at per-expert T = 1 and the R9700
   prototype 55% of 640 GB/s, both with T = 2–3 within 15% of their T = 1 time; the Q5_K prototype
   reaches 70% at T = 1 and 6.
5. **Overall.** The re-evaluated final-layout weighted ratio against the measured p-less
   Flash-Next curve is at least 0.75, with C1 at least 190 tok/s.

If an item fails, M0 reports the re-evaluated estimate and the failing input, and the user decides
between a re-plan (another drafter, a helper-side layout, more fusion) and stopping. These
thresholds are proposals (D11).

**The bring-up as the second measurement vehicle.** The user allows running the model on the 5090
alone or with the one R9700 during development. Each measurement comes from whichever source gives
it sooner: M0's llama.cpp dumps and prototypes come first, because they need no NInfer kernel; the
NInfer bring-up (S7a on the 5090 with the host tail, S7c with the one R9700) then re-measures on
its own traffic and replaces M0's figures in §7:

| Measurement | First source | Re-measured by the bring-up |
|---|---|---|
| Routing skew, verify-column correlation | M0.1–M0.3 (llama.cpp route dump) | S7a's `--expert-route-profile` on generated coding traffic, including NInfer's own p-less 1.5 generations |
| DSpark acceptance | M0.4 (`dspark.py` on llama.cpp dumps) | S9's speculation log on the 5090 placement, before S7c's helper tables |
| Fixed per-layer cost | M0.5 (Flash-Next calibration) | S7b's graph-captured C1 K0 round on the 5090, measured directly |
| Kernel rates | M0.6 prototypes | S2–S4 kernels inside the S7a/S7c rounds |
| Helper exchange and split behavior | the model | S7c with the one R9700 |

If a bring-up figure moves the re-evaluated weighted ratio below the M0 exit bar, the plan stops
for a user decision before S7c (helper work) or S9 (DSpark integration), whichever comes next.

### 8.2 Stages after M0

| Stage | Content | Correctness gate | GPU | Can start |
|---|---|---|---|---|
| **S0** reference and oracles | `tools/reference/deepseek_v4_1_flash/` (§6.1) with both numerics profiles; the base small files; codec decoders against gguf-py; Engram hash; tokenizer, `encoding.py` and GGUF-Jinja fixtures; quantizer rounding answered from [REF]/tilelang (Q1); panel token streams; the Engram corpus counts and hit-rate curve (§2.5) | bit-exact codec cross-checks; hash equality; tokenizer and encoding exact on fixtures | none | **now** (CPU), in parallel with M0; its codecs and `dspark.py` feed M0.4 |
| **S1** formats and converter | §2.1 admission text in `tensor-formats.md`; storage layouts (the joint record layout from M0.6); GGUF converter with closed validation; the Engram tier file writer with the corpus-ranked hot-row section; the artifact reference document | P1 exact on all 72 GB; tier file exact | none | after M0's exit (CPU); the record writer after the layout is recorded |
| **S2** dense kernels (5090) | `linear` Q5_K A8 with fused activation quantizer, the W8G32 A8 route at the model shapes, `grouped_linear`, Q5_K embedding rows, the Q5_K head with BF16 logits; `tools.kdev` Layer 0–3 | P2 at every dense shape; sanitizer | 5090, short slots | after M0 |
| **S3** IQ expert kernel (5090) | `iq_clamped_experts` for the three codecs and the 8 codec pairs, from the M0.6 prototype and layout; re-parameterized grouping, cache admit/fill and partition | P2 at T = 1–4,096; memcheck/racecheck | 5090 | after S2's linear harness |
| **S4** IQ expert kernel (R9700) | `iq_clamped_experts_helper` (decode-once SIMT dot4, iu8 WMMA), the BF16 partial contract, the packet width at 5120, on the same record layout | P2 on the R9700; HIP sanitizer where available | R9700 (coordination lock) | after M0, in parallel with S2/S3 (one build at a time) |
| **S5** attention, state, mHC, router, Engram Ops (5090) | every remaining §5.1 Op except DSpark's, including the fused `index_select` and the prefill SWA transaction, designed to the per-layer fixed-cost budget | P2; exact state codecs; sanitizer | 5090 | after S2 (shared harness); Op by Op |
| **S6a** row store and frontend extractions | §5.4 items 1 and 2, Flash-Next and the Engine moved onto them | Flash-Next helper Engine suite: exact output equality, speed within noise | 5090 + R9700 (Flash-Next regression) | after the user's current merge train |
| **S7a** Program bring-up | target package, binder, eager Forward at C1 (decode and chunked prefill), State (§4.2), Engram feeder with the 4 GiB tier, the static 5090-plus-tail placement, parity tool; measured workspace | P3, P4 model gate (P6 recorded); P5 chunked prefill against decode; the route-profile re-measurement (§8.1) | 5090 only | after S1–S3, S5, S6a |
| **S7b** batching, verify and Engine | B > 1, verify W, CUDA Graphs, `EngineProgram`, the S8 frontend integration, CLI and server options (§1.4) | P5; Engine tests; helper-off sanitizer and ASan; schema tests | 5090 only | after S7a and the S8 frontend code |
| **S6b** offload and speculation extractions | §5.4 items 3 and 4, Flash-Next and Qwen3.6 moved onto them | Flash-Next helper Engine suite and Qwen3.6 Engine suite: exact output equality, speed within noise | 5090 + R9700 | after S6a |
| **S7c** one helper | helper rounds (decode mailbox, prefill DMA ring), the interim placement from the solver, the split policy | P5 helper invariants; the model gate repeated on the helper route | 5090 + R9700, about 1–2 h per qualification | after S4, S6b, S7b |
| **S8** frontend | tokenizer, encoding, DSML and reasoning output, effort mapping; the grammar vocabulary interface and the shared token-grammar owner, with DeepSeek mask construction tested against an independent oracle and its CPU fill time measured (§4.7); `AGENTS.md` and documents (§1.3) | tokenizer and encoding oracles; mask oracle exact; P8 smoke prompts once integrated | none, then with S7b | frontend code **now** (CPU, against the S0 fixtures); integration in S7b |
| **S7d** constrained output | JSON-schema, `json_object` and grammar constraints, the DSML tool grammar and call decoding, `response_format` rendering, mask exchange overlapped with the target forward, drafting under grammars; every §4.7 item with its test | the §4.7 acceptance tests; Engine tests; schema tests; an nsys check that no grammar round waits on masks | 5090 (helper rounds after S7c) | after S7b; the DSpark cells after S9 |
| **S9** DSpark | the §3.2 candidate M0 chose; its format admission if any; append converter; drafter Ops, `dspark_draft_sample`, the DSpark instance of `sparse_mqa_attention`; drafter Program, chain verify, ring maintenance in every committing forward, the K table per placement; c_i logging | P2; P7; P5 for verify against decode | 5090 (bring-up placement), then + R9700 | kernels after S5; integration after S7b and S6b |
| **S10a** two helpers, CPU | second `--expert-helper-pci`, link-class validation with an execution refusal, three-side IQ placement, shared host round coordination; no mirrors | real record metadata, exact placement (including one-helper identity), synthetic topology and mock mailboxes | none | CPU implementation complete |
| **S10b** static pair | integrate the CPU-reviewed IQ bank and dual-mailbox wiring; qualify the installed 5090 and hot helper at Gen5 x8 and the cold helper at Gen4 x4 | CPU ownership and round mocks; P5, dual-mailbox failure/drain, Engine and served static pair checks | hardware qualification only: 5090 + both R9700s | CPU integration before installation; execution refusal until qualified |
| **S12j** mirror-first adaptive pair | [design and replay](#s12j-two-helper-program-and-adaptive-layer-balance): upload-seeded helper mirrors, then durable moves if justified; no tail | held-out replay, P5, Engine and served code/prose | hardware qualification only: 5090 + both R9700s | establish static S10b before qualifying pair mirrors or movement |
| **S12n** reclaimable primary flex | [KV loan, single-copy refill, and results](#s12n-primary-flex-mirrors): same partition for one or two helpers | CPU and CUDA oracles, P5 pressure/refill, served ABBA | 5090 + one R9700 | correctness passed; opt-in only, pair admission remains closed |
| **S12o** adaptive pair residency | [Three-side timing and settled same-class exchanges](#s12o-adaptive-pair-residency) | exact CPU decisions, bank and flex mocks, P5 controls | CPU first; hardware qualification needs both R9700s | no change to pair admission or default residency |
| **S11** speed qualification and levers | per-batch K tables per placement under p-less 1.5 at C1–C12; L2 prefetch; the confidence-scheduler evaluation from S9 logs; the Engram 4 GiB against 16 GiB measurement; adaptive residency | no regression of P3–P5; speed at the claimed scope | per the qualification time budget (1–2 h per run) | after S9 (interim), again after S10 |
| **Post-v1** | opt-in decoder bounded replay (`--prefill-mode replay`, D1); S33 state, performance and task-quality qualification; exact truncation reuse (§4.6) after the reference confirms it | its own qualification | | after S11 |

**Immediately startable:** M0 (the llama.cpp build and dumps, the base-file download, the
prototypes) and, on the CPU, S0 and the S8 frontend code. **Waits:** S1–S5 for M0's exit, S6a for
the end of the current merge train, S7c for S4 and S6b, and S10b hardware qualification for the
second R9700 and the cable.

**S7a result** (2026-11-29, RTX 5090 alone, eager C1; the parity driver
`ninfer_deepseek_v4_1_flash_parity` and `tools/parity/deepseek_v4_1_flash/compare.py`):

- Placement and memory: 25.09 GB of expert records in 5090 slots (the M0 counts per record byte;
  KV capacity 4K) and 40.94 GB in the pinned host tail; 28.8M Engram rows resident in the 4 GiB
  tier. The measured forward workspace is 1.41 GB at T = 4,096 with a 256-column head and 4K
  capacity, 1.45 GB at 64K capacity (the index-select merge workspace grows with capacity), and
  0.20 GB at T = 512. It replaces the 1.5 GB allowance of Section 4.5.
- Eager C1 throughput, including a full-vocabulary D2H per position: prefill 1,516 tok/s over
  40,960 tokens in 4,096-column sub-chunks (346 tok/s at 512), decode 29–38 tok/s, and 25–27
  tok/s while sampling with p-less 1.5.
- P3 (8 x 1,024 positions, exact FP64 and ref_fp8 references). Mean KL(oracle || ·): envelope E
  0.0343 (p99 0.546, top-1 0.952). NInfer prefill: 0.0245 (p99 0.459, top-1 0.966); NInfer
  decode: 0.0230 (0.427, 0.966). Both pass. Teacher-forced NLL: oracle 1.180, ref_fp8 1.180,
  NInfer prefill 1.191, NInfer decode 1.180 nats.
- Long context (the first 3,072 tokens of the P4 panel, both profiles in FP64): E 0.176 (p99 2.42,
  top-1 0.877). NInfer prefill: 0.130 (1.67, 0.896); decode: 0.134 (1.94, 0.890). Both pass.
  Every route, the ref_fp8 profile included, moves away from the oracle by about 10x once the
  ratio-2 top-512 selection truncates (position 1,024 and beyond). NInfer's NLL equals the
  oracle's (2.22 against 2.22 nats beyond position 1,024), so this is the model's sensitivity to
  selection near-ties, not an implementation drift.
- P4 (40,960 tokens, stride 4, 10,240 positions; exact FP64 and ref_fp8 references, about 2.2 h
  each on the CPU). Envelope E 0.209 (p99 2.88, top-1 0.871). NInfer prefill 4,096: 0.170 (2.37,
  0.886); decode: 0.169 (2.32, 0.881). Both pass. NLL: oracle 1.652, ref_fp8 1.638, NInfer
  prefill 1.638, decode 1.648 nats.
- P5:
  - Prefill in 4,096- and 512-column sub-chunks is bit-identical over all positions (P3 8 x 1,024
    and P4 40,960).
  - Prefill one column per forward (staging) is bit-identical to decode (ring appends).
  - Prefill at 4,096 against decode on P3: KL 0.025 (p99 0.48, top-1 0.964). That is the route
    floor, below either route's distance to the oracle at those positions.
- Routes:
  - NInfer's route sets equal the exact oracle's per token and layer in 59–67% of cases, against
    52–57% for ref_fp8; the overlap is 0.90–0.93 of the six slots.
  - On 6,144 tokens of NInfer's own p-less 1.5 generations from the 12 M0 prompts, the
    M0-trained placement serves 66.2% of lookups at 16.8 GB and 78.1% at 24.7 GB (hindsight
    76.6% and 86.3%; uniform 25.4% and 37.4%).
  - On the P3 teacher-forced text it serves 70.1% and 82.3%, against M0's 71.0% and 82.1%.
- P6 (llama.cpp on the same streams) is not recorded: the M0 dump tool takes text, not token ids.

**S7b result** (2026-11-29, RTX 5090 alone; `ninfer_deepseek_v4_1_flash_p5`, the Engine real test,
`ninfer-serve`):

- P5 on the twelve panels (1,100-token prompts, 32 decode steps): graph and eager decode are
  bit-identical at B = 1 and 4 and for verify 2 x 4; B = 2 is bit-identical to solo; B = 4 and 12
  against solo give mean KL 4.7e-4 and 5.6e-4 (top-1 1.00 and 0.99); verify W = 2, 4 and 8 against
  sequential decode give KL 5–6e-4 (top-1 1.00), with distractor tokens in rejected columns; the
  on-device sampler matches its host reference in every row.
- Program decode with p-less 1.5 after those code prompts: 39, 65, 79 and 84 tok/s at B = 1, 4,
  8 and 12 (S7a eager C1: 25–27).
- Engine: four concurrent greedy requests equal their solo runs; capacity waits, decode and
  prefill cancellation, the reasoning budget's forced close and scoring pass. The server smoke
  (chat, OpenAI and Anthropic tool calls, streaming, `xhigh` rejected) passes.
- Served decode, p-less 1.5, 256-token chat replies with thinking, aggregate over the run
  (including prefill and queueing): 16.3, 37.6, 42.9 and 56.5 tok/s at C1, C4, C8 and C12; per-request
  decode is 21 tok/s at C1 and the steady C12 rate 60–65 tok/s. A CLI A/B at C1 gives 29 tok/s
  continuing a code file and 22 tok/s on an English explanation, so content (the expert-placement
  hit rate) explains most of the gap to the Program measurement; the remainder is unattributed.
- Short-prompt prefill is slow: 43 tokens take 0.78 s (55 tok/s) and 300 tokens 1.7 s, so twelve
  short arrivals queue 5 s of TTFT. S11 owns it.

**S7c result** (2026-11-29, RTX 5090 + one R9700 at 0000:13:00.0; `ninfer_deepseek_v4_1_flash_p5`
and `ninfer_deepseek_v4_1_flash_parity` with `--expert-helper-pci`):

- Shared runtime: the expert mailbox takes a per-family geometry and the expert-offload runtime
  serves the Flash-Next MoE records and DeepSeek's IQ records (40 layers, 5,760-byte A8 columns
  up, 10,240-byte BF16 partials down, eight per-layer byte classes, gate|up and down uploaded as
  two parts). Flash-Next lanes-bench output (C1 and C8; greedy and p-less with and without the
  helper, adaptive K5 with it) is token-identical to the S6b build, and its helper Engine test
  passes.
- Placement (`plan_helper_expert_placement`, the §7.1 rates and decode weights): the tail takes
  the coldest records by weighted distinct-hit probability until the rest fits both GPUs; the
  5090 takes the hottest prefix plus the coldest suffix that fills its budget, the helper the
  middle. At 12 lanes x 4K: 24.9 GB in 5090 slots, 32.5 GB in the R9700 bank (3,778 of 7,680
  records), 8.7 GB in the host tail. The bank leaves 512 MiB of its budget unused: one 33.24 GB
  allocation beside the prefill reserve failed although free.
- Rounds: decode and verification through the decode mailbox (partition, publish, shared and
  local experts, acquire, join); prefill through the DMA ring, one request per layer of each
  sub-chunk (up to 4,096 tokens). Split pipelining stays off: it needs rounds of at least three
  columns per lane, which only speculation (S9) produces. Residency is static.
- P5 on the helper route (twelve panels): graph and eager decode and verify bit-identical; B = 2
  bit-identical to solo; B = 4 and 12 against solo KL 5.3e-4 and 7.3e-4 (top-1 1.00 and 0.99);
  verify W = 2, 4 and 8 KL 6–8e-4; no sampling mismatch.
- P3 model gate on the helper route: prefill 4,096 mean KL 0.0229 (p99 0.407, top-1 0.964) and
  decode 0.0229 (0.411, 0.963) against the envelope 0.0343 (0.546, 0.952); both pass.
- Program decode, p-less 1.5 (P5 speed cells): 109, 274, 401 and 471 tok/s at B = 1, 4, 8 and 12,
  against 39, 65, 79 and 85 on the 5090 alone (same tool and build).
- Prefill of short prompts (parity driver, no logits): 43 tokens in 0.05–0.07 s and 300 tokens in
  0.18 s, against 0.23–0.29 s and 0.85 s on the 5090 alone (S7b's 0.78 s for 43 tokens was
  measured through the Engine).
- With S7d and S9b merged: DSpark rounds use helper rounds of up to six columns per lane. The
  DSpark driver on the helper route passes its greedy gate (verify against decode on four
  prompts); fixed-arm p-less 1.5 Program speed (tok/s, K0 to K5): B = 1 99/121/152/182/205/203,
  B = 4 200/271/302/345/378/370, B = 8 264/351/383/439/469/441, B = 12 318/398/477/498/524/546
  (per-hop acceptance 0.87–0.92 at draft temperature 0.5). The 5090 K table (`dspark_policy.h`)
  still drives adaptive DSpark on the helper route; a helper table is S11's.
- Output contract: a model stop the caller disabled (`include_model_defaults` false) is an ordinary
  generated token with no text; the output session previews and accepts it without ending the
  turn. The DSpark Engine test with the helper had aborted with "output continued after EOS"
  when one C = 4 greedy request, parting from its solo stream at token 3 (helper BF16 partials
  under batching), drew EOS at token 7 in a multi-token verification round; helper-off the same
  requests match their solo runs and draw no EOS. With the fix the DSpark Engine test passes
  helper on and off, and `test_output_session` covers the round.
- An early 20-minute C8 helper soak on a quiet host (adaptive DSpark, 28 waves, 94,920
  tokens) completed without a failed round. Under host memory pressure, other helper runs
  stalled at varying layers and could hit the 5090's 5 s response deadline. The early soak did
  not observe KFD events and does not qualify a host setting or mailbox change.
- **S11m mailbox diagnosis** (2026-12-01, RTX 5090 + R9700, Linux 7.0.0-43, AMD DKMS 7.1.3,
  HIP 7.15.26333): an observed static, non-speculative run with 16 GiB Engram RAM and
  `HSA_USERPTR_FOR_PAGED_MEM=0` failed at layer 24. The same process's R9700 SVM eviction
  was followed by restore retries and no successful restore for 7.498 s; the first success
  was 41 ms before the logged `expert mailbox failure code=2 ... side=1`. Direct compaction
  and direct reclaim were active even with about 73 GiB `MemAvailable`. An earlier run also
  saw substantial eviction time alongside background compaction in C8 windows without a
  measured increase in direct compaction or reclaim. The kernel counters are host-wide;
  neither they nor the SVM event identify the invalidating caller or virtual address.
  Static placement did not HIP-register the expert tail, and the startup upload registration
  was already released. The mailbox was the only remaining project-owned HIP registration.
  A ROCr debug run also showed distinct SVM ranges for queue context-save storage; these
  cannot be excluded. A USERPTR restore warning in an earlier run does not identify its
  allocation or explain the observed SVM episode.
- **Why a CUDA pin does not prevent the pause.** On a discrete GPU with SVM support, ROCr's
  host lock registers a pointer it does not own through KFD `SVM SET_ATTR`, then grants the
  GPU access. The installed ROCr has that path in `hsakmt_fmm_register_memory`; it does not
  inherit the CUDA driver's pin as a KFD mapping. The KFD driver tracks the virtual range
  with an MMU interval notifier. Linux migration can invalidate PTEs before it discovers
  that a pinned physical page cannot migrate. For an overlapping mapped range,
  `svm_range_cpu_invalidate_pagetables` calls `svm_range_evict`, which quiesces the process's
  queues without XNACK, then validates and restores them asynchronously. A protection
  change on just the registered CUDA mailbox test page reproduced that SVM eviction;
  changing a separate unregistered page did not. This proves mailbox susceptibility,
  not the address or stack of the live stall.
- **Operator mitigation, not a product fix.** On the same static DeepSeek binary/configuration,
  eight C1/C8 code/prose waves (36 requests, 9,504 tokens) accumulated 16,387 ms of service
  eviction with `vm.compaction_proactiveness=20`, versus 27 ms at `0`, with no deadlines in
  either replay. Background compaction scans fell to zero in the short `0` service window;
  `0` disables proactive compaction, not all compaction or reclaim. Both observed integration
  soaks (`deepseek-v4.1-flash`, RTX 5090 + R9700, `0` throughout, no speculation, p-less 1.5,
  16 GiB Engram RAM, C8 waves alternating code and prose) passed without a failed round:

  | Residency | Request time | Completions / tokens | R9700 evicted ms, startup + service | R9700 evicted ms after readiness | Longest isolated service eviction |
  |---|---:|---:|---:|---:|---:|
  | Static | 20m 28s | 416 / 212,992 | 11,173 | 7,711 | 2.530 s |
  | Adaptive | 20m 00s | 712 / 364,544 | 11,144 | 1,889 | 1.353 s |

  These are reliability runs, not a residency speed comparison. On this dedicated host,
  persist `vm.compaction_proactiveness = 0` in `/etc/sysctl.d/90-ninfer.conf` and monitor
  long KFD evictions and helper failures. The soaks show the mitigation can keep the tested
  service below the deadline, not that KFD pauses or failures are eliminated. The deadline
  and poison-on-failure behavior are unchanged.
- **Transport options.** The ROCr debug log matched the CUDA probe address to the SVM
  registration. Setting `HSA_USE_SVM=0` instead selected USERPTR: changing protection on that
  same mapping still evicted the queues and took about 82 ms to restore. In a short observed
  replay at `vm.compaction_proactiveness=0`, the flag still produced two USERPTR evictions
  during startup but none in service. It changes the mapping path, not the exposure to
  invalidation. KFD on this gfx1201 does not allow XNACK retry mode.
  SVM preferred-location and access advice configure the GPU map, not Linux CPU migration;
  always-mapped ranges still take the queue-eviction path. Reversing ownership to ordinary
  HIP pinned memory changed the protection test from SVM to USERPTR eviction. HIP GTT
  backing avoided that test's eviction but CUDA rejected registration, and the 5090 does
  not expose the pinned-host DMA-BUF export needed to try the reverse direction. During S11m,
  the host had no reserved hugetlb pages, and an unprivileged 2 MiB allocation failed with `ENOMEM`.
  A privately mapped, CUDA-registered anonymous mailbox is a narrower compaction candidate
  because Linux skips pinned anonymous folios in its compaction scan, but it would still
  have a KFD notifier. Do not replace the backing until the invalidated virtual address
  and migration caller identify the target. A host relay could avoid a shared registration
  but would change the per-layer transport and would not itself remove ROCr's other queue
  mappings. No product fix is qualified.
- **S12l2 mailbox VRAM probe** (2026-12-02, RTX 5090 + R9700, Linux 7.0.0-43, NVIDIA open
  driver 580.178.04, CUDA 13.1 build, HIP 7.15.26333): the existing CUDA-owned pinned-host
  transport passed exact GPU-to-GPU pattern checks over 96 × 16,048 B in each direction and
  12,000 concurrent release/acquire payload exchanges. Flag-only RTT on the CUDA clock was
  3.904 µs median and 5.408 µs p99 over 11,000 post-warmup exchanges. This is round-trip latency,
  not two measured one-way latencies. The subsequent observation step found the R9700 busy
  before launch and stopped the chain; there are no new eviction or panel bandwidth results.
- **Device DMA-BUF does not provide a VRAM mailbox on the tested stack.** The API-only retry
  ran after the chipset R9700 settled, with both GPU locks held. The 5090 reported zero for
  device and host DMA-BUF export support and for both GPUDirect RDMA attributes (116 and 110).
  `cuMemGetHandleForAddressRange` returned `CUDA_ERROR_NOT_SUPPORTED` for all six combinations:
  `cudaMalloc`, `cuMemAlloc` and mapped CUDA VMM, each with default and explicit PCIe export
  flags. AMD exported 2 MiB of VRAM, but CUDA rejected it as a DMA-BUF (`NOT_SUPPORTED`) and
  as an opaque FD (`UNKNOWN`). CUDA 13.1 documents generic DMA-BUF import only on Jetson Thor
  onward. No forward importer was reached, no peer traffic or raw KFD import ran, and all
  readable PCIe Advanced Error Reporting counters were unchanged.
- **Topology is a separate gate.** DRM PRIME attachment may establish a BAR1 mapping without
  traffic. HIP OpaqueFd internally calls ROCr's interop mapping API, and the installed KFD
  metadata check rejects foreign exporters before those APIs reach the raw import/map ioctls.
  The installed R9700 at `0000:13:00.0` is behind the Gen4 x4 chipset uplink and shares IOMMU
  group 21 with storage and networking devices. The pending hot helper in the CPU-connected,
  bifurcated Gen5 x8 slot cannot resolve the tested export failure by changing the importer;
  if export becomes available, its attachment, latency and contention with both helpers need
  separate tests. Raw KFD import and peer traffic are deferred until an operator is available
  and a reboot is acceptable. Protecting a raw import's CPU-only `PROT_NONE` reservation would
  not invalidate the imported BO: that alias has no CPU pages or SVM/userptr notifier. The probe
  does not qualify a production transport or queue-eviction remedy.
- **S17a hugetlb mailbox probe** (2026-12-04, RTX 5090 + chipset R9700, `vm.compaction_proactiveness=0`,
  `HSA_USE_SVM=1`). One 120 s exact bidirectional exchange run per backing, with one
  operator-triggered manual compaction 15 s into each active window. B ran before A; it used a
  reserved 2 MiB hugetlb page registered with CUDA, while A used the production `cudaHostAlloc`
  backing. Logs: `out/tmp-s17a/{a-cuda-svm-2,b-hugetlb-svm}/probe.log`.

  | Backing | Verified exchanges / failures | R9700 Δ `evicted_ms` | CUDA RTT p50 / p99 (µs, bucket upper bounds) | Max RTT (ms) | Host Δ `pgmigrate_success` |
  |---|---:|---:|---:|---:|---:|
  | A: `cudaHostAlloc` | 14,475,264 / 0 | 218 | 7.799 / 8.299 | 12.595 | 236,074 |
  | B: hugetlb | 15,237,120 / 0 | 53 | 7.299 / 8.099 | 7.135 | 185,487 |

  Both eviction counters rose about 16 s into the window. They measure cumulative process queue
  eviction time, not individual stalls or exchange RTT. Host compaction scanned 5.06M pages in A
  versus 2.49M in B; the two triggers did not produce equal host activity. The two unstressed
  `cudaHostAlloc` controls had zero eviction and no compaction; the idle-check refusal never
  launched. These are not additional stressed repeats.

  **Address attribution:** the HSAKMT `Registering to SVM` lines match the mailbox VAs
  (`0x7210a1000000` for A, `0x7242f7e00000` for B; 2 MiB each), and both HIP mappings worked.
  The `_fmm_map_to_gpu_userptr` helper name does not imply the USERPTR ioctl path; no SVM-disabled
  leg ran. Queue setup also logs two separate `SVMSetAttr` calls for context-save/restore (CWSR),
  each `0x1d57000` bytes: A at `0x72107e200000` and `0x72107c400000`, B at `0x7242f4600000`
  and `0x7242eda00000`. The thunk's `Allocating GTT for CWSR` message precedes the anonymous SVM
  allocation in this path; it is not proof of a pinned GTT BO. Other host allocations and GPU
  maps appear at setup, but the log does not label them as particular signals, ring or staging
  buffers. During the active windows, HSAKMT only queried the same host stack result pointer per
  batch; the unmap/deregister lines follow `RESULT` in ordinary teardown. There is no kernel
  invalidation range, eviction trigger or restore trace. **Neither leg's invalidated range can be
  identified**: B's 53 ms cannot be assigned to CWSR, signals, staging, the mailbox or another
  eviction source. NInfer can change backing for buffers it owns, but standard HIP stream and
  event APIs do not let it supply storage for ROCr's own queue, context-save, signal or staging
  allocations. If one of those is implicated, changing its backing requires a supported runtime
  allocator policy or a ROCr/KFD change, not another mailbox allocator.

  **Recommendation:** keep the production backing and operator mitigation. Hugetlb is feasible
  through SVM on this stack, but one stressed run per backing, with unequal migration activity,
  does not qualify an eviction fix. Before rerunning, verify KFD-level device isolation: despite
  the visibility masks, the thunk attempted VM acquisition for `0x5a94` (the iGPU), as well as
  for the R9700 `0x972b` whose counter was sampled. This is not evidence of an iGPU queue
  dispatch, but the masks did not prevent the attempt. Then repeat counterbalanced
  A/B and B/A pairs with comparable fragmentation and migration activity, the same operator
  trigger offset and timestamps, and a stressed A that reproduces the symptom. Capture the
  process's VMA/allocation inventory and a read-only kernel trace of the SVM/USERPTR notifier
  intervals, invalidating range and caller, keyed to the owning process's address space rather
  than the compactor PID. Correlate those with actual KFD eviction/restore events and their cause.
  Require mailbox-overlapping, migration-triggered evictions on A and their absence on B under
  comparable stress, and identify any residual source before changing production.
- **Production deadline of 2026-12-22 and the mailbox backing.** A decode round failed with
  `code=2 layer=35 side=1` while 16 packing workers allocated huge pages. Eviction time was not
  recorded then; 9 minutes later the same load stopped both R9700s for about 19 s in 20 s, in step
  with direct compaction (`vm.compaction_proactiveness` was 0; numpy's `MADV_HUGEPAGE` under
  `defrag=madvise` compacts in the allocating process). The live memory map shows two exposed kinds
  of memory: the two mailboxes (184 MiB each), which `cudaHostAlloc` places in pinned *shared*
  memory, and nine ROCr context-save areas (29 MiB each) in unpinned anonymous memory. Linux 7.0
  skips pinned pages before unmapping them only when they are anonymous; pinned shared pages are
  unmapped, which stops the queues, and then fail to move. The mailbox is therefore private
  anonymous memory pinned with `cudaHostRegister`. For ROCr's memory,
  `start-deepseek-1214.sh` sets `HSA_USE_SVM=0` and `HSA_USERPTR_FOR_PAGED_MEM=0`
  if the release was qualified with them, which by ROCr's source moves it to driver buffers. The new
  mailbox alone does not end the pauses: the save areas stay exposed, so the failure can recur
  until that option is tested and used. It may also change how the mailbox is registered, so the
  mailbox tests, word atomicity above all, must pass with both variables set first. Neither change
  is measured on the cards yet; `out/tmp-prod/kfd_evict_probe.cpp` compares them.
- Served, p-less 1.5, `run_constrained_output.py`, aggregate tok/s constrained / plain, 0 invalid
  everywhere:

  | Configuration | C1 | C4 | C8 | C12 |
  |---|---|---|---|---|
  | helper, `--spec none` | 43.4 / 45.0 | 69.5 / 71.6 | 94.7 / 94.2 | 108.1 / 105.5 |
  | helper, adaptive DSpark (5090 K table) | 37.0 / 36.0 | 61.5 / 61.9 | 84.4 / 81.1 | 90.9 / 89.8 |
  | 5090 alone, adaptive DSpark | 16.1 / 19.8 | 24.6 / 23.9 | 28.9 / 29.3 | 31.1 / 30.2 |

  Adaptive DSpark on the helper route trails `--spec none` because the 5090 K table picks its
  arms; the helper table is S11's.

**S7d result** (2026-11-29, RTX 5090 alone, no speculation; the grammar suites,
`ninfer_deepseek_v4_1_flash_mask_exchange_test`, the Engine real test,
`tools/bench/run_constrained_output.py` against `ninfer-serve`):

- Reasoning is a token-level grammar phase (`TokenReasoningClose`): every token with grammar bytes
  except EOS (and the DSML token under tools) up to 128822, the parser's close. Text spelling
  `</think>` with ordinary tokens stays reasoning in both; the close is admitted mid-UTF-8 and
  at the budget. Framing line feeds after the close: none of 7 unconstrained thinking answers
  (C1-C12, p-less 1.5) began with one, so the document starts at the close (0), as `encoding.py`
  renders it.
- DSML tools: `xgrammar-deepseek-dsml.patch` turns `deepseek_xml` into the V4.1 parameter format
  with the string flag tied to the value form (raw unconstrained strings, JSON otherwise,
  `$ref` rules per level), any order, exact line feeds; the dispatch triggers at
  "\n\n<｜DSML｜", excludes `<｜DSML｜`, `</｜DSML｜`, `</think>` elsewhere, and ends the turn after
  one block. Masks equal an independent DSML recognizer on all 129,280 tokens at every position
  of a two-invoke response; calls are validated against the schema; a repeated declaration set
  compiles from the cache in 0.14 ms. The response format renders into the first system message.
- Mask exchange: a CUDA host node fills the round's masks while the forward runs (decode grammar
  graphs captured at startup, prefill's last step eagerly); plain rounds keep the old graphs.
  GPU test: a 20 ms fill beside a 20 ms stand-in forward adds 0 ms; memcheck clean. nsys at C12
  (524 grammar rounds, node-traced): fill mean 0.33 ms, p99 1.6 ms; masks ready at least 43 ms
  before the forward ended; 0 late rounds.
- Validity and speed (p-less 1.5, news-app schema with maxLength 120/500/4096, nullable
  minLength 30, enum; JSON with thinking and a 256-token budget, JSON without thinking,
  `json_object`, a tool call): 0 invalid constrained outputs at C1, C4, C8 and C12 (25 requests,
  every tool request called); aggregate tok/s constrained against the same prompts unconstrained
  20.3/21.1, 27.2/27.3, 32.2/29.9, 33.7/35.2: within noise. The Engine real test's batch of
  constrained thinking JSON, direct JSON, a tool call and a plain row passes.
- DSpark cells wait for S9. Drafting under a grammar uses the same exchange with a D2H copy of the
  draft ids ahead of the host node and one bitset per chain column from
  `OutputSession::fill_token_masks` (already a tree fill), and withholds calibration past a mask
  clamp per `src/runtime/speculation/chain_round.h`.

**S9 result** (2026-11-29, RTX 5090 alone, static 5090 plus pinned host tail placement; companion
`deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer`, drafter D4 with 64 of 128 experts per stage;
`ninfer_dspark_draft_sample_test`, `ninfer_deepseek_v4_1_flash_dspark` on the twelve M0 coding
prompts of 1.6k-3.9k tokens, the Engine real test, `tools/bench/run_constrained_output.py`):

- `dspark_draft_sample` against its FP64 oracle (Markov bias, top-16 with lower-id ties, NaN
  rows, the degenerate-law guard, confidence): exact draws and selectors; a chi-square over 24,000
  draws of 16.8; memcheck and racecheck clean.
- P5 (verify against decode, greedy, 128 steps on 4 prompts): 2 streams agree in full, 2 part at
  near-ties (top-2 margins 0.125 and 0.0 logits), 4.6-5.5 tokens per K5 round.
- P7 (Program level, p-less 1.5, draft temperature 0.5, 12 rows, 96 K5 rounds): α 0.878 mean
  against M0's 0.803; per hop 0.81, 0.86, 0.90, 0.90, 0.92; 4.23 tokens per round.
- Confidence (c_i, 4,272 drafted hops): accepted at 0.40 for c < 0, 0.72 for 0 <= c < 2 and 0.98
  for c >= 2, a usable signal for the S11 confidence scheduler.
- Decode speed (Program level, same prompts, p-less 1.5, 32 rounds per arm interleaved on the same
  lanes; tok/s without DSpark, then the best arm): C1 30.6/56.7 (K5), C2 44.1/67.5, C3 52.7/70.5,
  C4 57.9/72.8, C5 55.2/72.2, C6 57.2/76.7, C7 55.5/72.5, C8 56.5/80.6, C9 58.3/85.2, C10
  60.3/83.3 (K3), C11 59.6/86.9, C12 63.8/89.2: 1.26-1.85x. A K5 verify round costs 3.1-3.5 K0
  rounds, mostly routed-expert decode kernels over the host tail. `dspark_policy.h` holds the
  measured table (default arms K3-K5).
- Engine: adaptive K5 by default with the companion (`--spec dspark|none`); C4 greedy rows equal
  their solo runs; constrained rows verify under one mask per chain column from
  `OutputSession::fill_token_masks`, and a mask clamp withholds the table observation.
- §4.7 DSpark cells (news-app schemas, server default p-less 1.5): 0 invalid outputs at C1, C4,
  C8 and C12 (25 requests, every tool request called); aggregate tok/s constrained/unconstrained
  15.9/19.8, 24.5/23.8, 23.7/24.1, 27.1/22.3, within the single-wave noise. Without speculation
  in the same build: 13.9/20.9 (C1), 22.5/22.7 (C4), 26.9/29.2 (C12). On this non-coding content,
  acceptance is 25-46% per drafted token, and the coding-ranked VRAM placement sends more routes
  to the host tail, so DSpark is about neutral there. The request step-down
  (`src/runtime/speculation`, below 0.55 of the table's hop acceptance) does not react to an
  acceptance that is merely too low for the arm's root cost.
- Open: DSpark weights are materialized under `--spec none`, and
  `Program::memory` omits them; the W8 A8 config retune; R9700 helper tables (S7c/S11); a
  root-cost-aware step-down (S11). The Engine `--speculation-log` and DSpark logprob rows landed
  in S25.

#### S11b DSpark pricing experiment

The selector evaluated below (`c2bdd4e70`) is not part of the integration executable.

**S11b result** (RTX 5090 with and without the R9700, DSpark D4, static placement):

- The acceptance gap reproduces in `ninfer_deepseek_v4_1_flash_dspark` with the exact served chat
  prompt IDs. On the helper, fixed K5 p-less 1.5 yields 2.76 tokens/round for the first code chat
  prompt at draft temperature 0.4, against 3.02 served with calibrated temperature (0.5 at
  completion). The first-hop rates are 0.719 and 0.717. The reply is all reasoning at the 300-token
  cap. Turning thinking off on that prompt raises the Program result to 3.65 tokens/round and the
  served result to 3.91. On the twelve thinking prompts at fixed draft temperature 0.5, Program
  yields 2.89 tokens/round on code chat and 2.31 on prose; the S7c Program panels yield 4.74.
  The percent in the server log includes all drafted positions in the denominator (the code chat
  C1 result is 41% of drafts versus 72% at hop one), unlike the Program's conditional hop rates.
  This is a content/measurement difference, not evidence of a served DSpark or p-less-path bug.
- `dspark_policy.h` holds K1–K5 round costs relative to K0 for B1–B12. The primary-alone costs are
  the S9 interleaved Program measurements. The helper costs take the maximum of the S7c Program
  measurements and the same interleaved measurement on the S7c served code and prose prompts
  (16 priced rounds per arm on each chat panel). In each run K0 has the drafter resident. Ratios
  round up to hundredths. The width picker requires a predicted 6% win to start and 2% to keep
  drafting. A fresh request's prior can buy a few exploratory rounds. Evidence ages on every
  published round. After 32 rounds at the same width, the picker can probe one arm wider if its
  predicted rate is within 5% of the current arm. At K0 it probes K1 after 32 plain rounds, which
  costs 1.4–1.9% versus resident K0 in the worst case of zero accepted drafts at measured prices.
- Served speed, CUDA 13.1, the S7c code and prose chat panels, thinking on, p-less 1.5 and
  300 generated tokens per request. One simultaneous wave per cell, seeds 1000 plus row, 12
  startup lanes and context 8,192. Aggregate tok/s includes prefill and queueing. Entries are
  **adaptive / resident K0 / `--spec none` on the base artifact**. Resident K0 is a diagnostic
  executable that bypasses drafting but keeps the exact adaptive Program and placement.

  | Placement and panel | C1 | C4 | C8 | C12 |
  |---|---:|---:|---:|---:|
  | RTX 5090 + R9700, code | 84.0 / 69.7 / 83.8 | 152.8 / 128.4 / 174.0 | 192.2 / 180.5 / 239.2 | 234.5 / 209.3 / 280.5 |
  | RTX 5090 + R9700, prose | 34.2 / 32.0 / 35.8 | 58.9 / 64.8 / 62.4 | 84.7 / 89.5 / 93.8 | 79.9 / 96.9 / 114.3 |
  | RTX 5090 alone, code | 27.6 / 22.9 / 26.2 | 37.5 / 35.2 / 39.6 | 45.8 / 40.7 / 46.6 | 50.4 / 47.5 / 54.2 |
  | RTX 5090 alone, prose | 17.0 / 15.9 / 17.3 | 23.9 / 24.4 / 26.7 | 29.0 / 28.7 / 30.1 | 32.9 / 31.2 / 34.4 |

- Adaptive batch counts (K0 through K5; adjacent K0↔K1 transitions in parentheses) from a
  host-only dispatch trace:

  | Placement and panel | C1 | C4 | C8 | C12 |
  |---|---|---|---|---|
  | RTX 5090 + R9700, code | 1/23/0/95/2/4 (1) | 27/41/68/9/19/0 (0) | 3/40/57/36/13/0 (0) | 1/8/122/11/1/4 (1) |
  | RTX 5090 + R9700, prose | 111/94/0/5/6/7 (7) | 87/72/44/1/5/0 (5) | 254/10/5/2/10/0 (11) | 98/42/72/0/0/2 (6) |
  | RTX 5090 alone, code | 0/118/24/4/4/2 (0) | 117/68/10/8/8/0 (9) | 47/93/32/0/11/0 (6) | 61/42/72/8/0/0 (5) |
  | RTX 5090 alone, prose | 161/58/19/0/0/3 (11) | 245/32/0/0/2/0 (14) | 229/40/0/0/1/3 (14) | 101/103/18/1/0/0 (9) |

- **K11 speed gate remains open.** Adaptive is 6–21% faster on code than resident K0 on both
  placements, but loading the drafter displaces about 4.1 GiB of primary target expert records.
  On helper C8 code the base artifact's 239.2 tok/s drops to 180.5 at resident K0, and adaptation
  recovers only to 192.2. Prose on the helper also regresses against resident K0 in the C4–C12
  waves, most at C12 (−18%). Fixed Program cost ratios and live acceptance alone do not establish
  parity for served prose. Distinguish placement cost from the arm's live round price when
  qualifying a follow-up. Both real Engine tests passed (helper on and off); CPU tests cover
  placement-specific pricing, ragged limits, step-down, recovery and climbing. Mask-clamped and
  partially published walks are excluded by the host settlement gate; there is no isolated test
  for the gate.

**S11b follow-up: helper round timing.** The same HTTP C8/C12 waves were repeated with wall-clock
instrumentation from Engine dispatch to publication. A draft-only trace also counted distinct
MXFP4 records across the three stages. The instrumentation was diagnostic, not a product change.

| Panel | C | Repeat tok/s: adaptive / resident K0 | Adaptive batches K0–K5 (K0↔K1 transitions) | Full batch: K0 median ms (resident); K1/K2 median ms and committed tokens per row (adaptive) |
|---|---:|---:|---|---|
| Code | 8 | 196.8 / 137.5 | 1/54/27/59/2/0 (0) | 35.6; 49.0/64.2 ms, 1.72/2.16 tokens |
| Code | 12 | 229.1 / 133.7 | 1/10/130/6/0/0 (1) | 44.0; 52.2/82.8 ms, 1.50/2.23 tokens |
| Prose | 8 | 91.3 / 84.5 | 132/82/7/3/9/0 (10) | 94.9; 129.3/118.8 ms, 1.64/2.02 tokens |
| Prose | 12 | 103.5 / 75.3 | 108/30/79/0/1/1 (7) | 128.3; 184.1/199.1 ms, 1.60/2.00 tokens |

- **No demonstrated C12 policy fault.** The first prose wave's −18% did not reproduce. The
  repeat spent 108 of 219 batches at K0, versus 98 of 214 originally. Forced K0 had one 9.93 s
  stall at C12 prose and one 3.83 s stall at C8 code. Excluding those individual rounds for
  diagnostic purposes changes the respective resident rates to 95.1 and 176.2 tok/s, not to a
  new qualification result. The stall cause and the cause of the original loss are unresolved.
- At B12 prose, the dispatched K1/K2 rounds cost 1.37×/1.48× the median K0 of the adaptive wave
  (134.6 ms), below the table's 1.57×/1.89×, while producing 1.60×/2.00× the committed tokens.
  The B12 code K2 median is 1.88× resident K0, close to its 1.89× price. These are selected,
  unmatched rounds, not paired counterfactuals or grounds to lower the table. The B12 code K1
  and B8 prose K2 measurements had only one and six full-batch samples, respectively.
  Throughput alone cannot distinguish route changes between generated trajectories from a
  mispriced arm.
- The first C12 prose wave had only six adjacent K0↔K1 transitions. The periodic K1 probe
  cannot account for the 7.9 s wall gap at steady round prices: after the initial choice, 98
  K0 rounds fund at most three such probes, even if none accepts. A single perfect K2 row
  among eleven zero-acceptance rows yields only 1.17 tokens per row against a 1.89× batch price;
  the selector does not divide rectangular cost by the number of contributing rows. No masks
  were active in either instrumented adaptive panel. The timing includes graph launch and
  settlement; the highest C12 adaptive prose round was 255 ms, with no multi-second adaptive
  stall in this repeat. The data do not isolate cold verification graph cost in the first wave.
- A forced-K0 A/B that suppressed both feature capture and ring projection, keeping the drafter
  and target placement resident, gave 35.9 ms median at C8 code versus 35.6 ms with the ring.
  There is no material steady-round penalty from the ring on that cell. The next, C8 prose,
  wave failed with helper mailbox code 2, so this does not qualify the ring cost on prose. Base
  `--spec none` also uses smaller verification workspace and helper buffers; it is not an
  identical-placement timing control. No policy or runtime change followed these measurements.

**S11b follow-up: residency alternatives.** The measured helper configuration drops from 23.16
GiB of primary target records on the base artifact to 19.03 GiB with DSpark. DSpark's 192 routed
records are 18,800,640 bytes each, or 3.36 GiB total; moving all of them would recover about 81%
of the displacement, not the dense companion, workspace or ring. The draft trace used about
22/46–57/57–67/68–75 distinct stage-records at B1/B4/B8/B12 and roughly 1.3/2.0–2.4/2.1–2.3/2.9–3.0
ms of current draft time. B1/B4 are sparse observations from the compact tail of the larger waves,
not measured standalone C1/C4 pricing.

- **R9700 bank:** Even the optimistic bandwidth-only estimate (500 vs 1,000 GB/s, plus the
  INT8/scales and BF16 payload at 8 GB/s) adds 0.4/1.0–1.2/1.3–1.5/1.6–1.8 ms per draft before
  the three dependent stage handoffs and MXFP4 decode. The current helper does not execute MXFP4
  experts. The baseline helper is already effectively full: with DSpark, 30.31 GiB holds target
  records and only 0.53 GiB is physically free, including the 0.5 GiB bank margin. Moving the
  whole drafter there therefore displaces roughly as many target bytes as it frees on the
  primary. This is not a contained offload or a demonstrated target throughput win.
- **Pinned host:** With one read per distinct record, a 31.5 GB/s PCIe upper bound gives at
  least 13/27–33/33–39/39–44 ms of incremental draft time at B1/B4/B8/B12, before overhead or
  rereads. Deferring loading does not recover steady residency if the records are all kept
  afterward. A bounded cache is different: a 32-record-per-stage cache frees 1.68 GiB, but the
  ID trace only counted distinct records, so its miss rate is unknown. At C8/C12 helper code a
  cache with that recovery must average fewer than about 14/18 host misses per drafted round
  merely to beat the existing adaptive result at the assumed bandwidth, not to beat the base.
- **Prune to 32 of the current 64 records per stage:** Frees 1.68 GiB without transfers. The
  CPU oracle qualified 64 versus 128 on held-out coding continuations, not 32 versus 64 or any
  prose panel. Rerouting can change acceptance and draft costs. The zero-acceptance-loss estimate
  below still does not reach the base on most helper cells.
- **Startup choice:** Base `--spec none` avoids the displacement and drafting costs entirely.
  In the first sweep it won at C4/C8/C12 on both panels and placements, and on C1 prose; only
  C1 code favored resident adaptive (84.0 vs 83.8 with helper, 27.6 vs 26.2 primary alone).
  The helper C1 margin is within single-wave noise. A startup choice can use a known workload,
  but provisions neither a per-request switch nor a gain on an unknown content mix.

Illustrative served aggregate tok/s from the first sweep, C1/C4/C8/C12 in each cell. The model keeps
observed arm counts and accepted lengths fixed. For a recovery of fraction *f* of the 4.14 GiB, it
credits *f* of the measured resident-K0 wall-time penalty relative to base (zero credit where base
was slower) on the non-draft part of adaptive time, then adds the transfer cost per drafted batch.
This is a sensitivity estimate, not linearity evidence. The helper-bank column grants no net target
placement credit and does not charge for a worse split; the half-residency column assumes zero
cache misses or unchanged acceptance after pruning.

| Placement and panel | R9700 drafter bank | All drafter records on host | Half residency, no draft penalty | Base `--spec none` |
|---|---|---|---|---|
| RTX 5090 + R9700, code | 82.7/149.7/188.9/230.6 | 64.1/111.3/152.9/193.3 | 89.9/170.3/212.8/260.6 | 83.8/174.0/239.2/280.5 |
| RTX 5090 + R9700, prose | 34.1/58.5/84.6/79.5 | 31.8/50.8/85.2/81.6 | 35.8/58.9/86.3/85.1 | 35.8/62.4/93.8/114.3 |
| RTX 5090 alone, code | — | 25.6/37.2/45.9/51.7 | 29.1/39.2/48.3/53.0 | 26.2/39.6/46.6/54.2 |
| RTX 5090 alone, prose | — | 17.1/25.3/29.6/33.9 | 17.6/24.8/29.5/34.2 | 17.3/26.7/30.1/34.4 |

No offload option is both clearly faster and contained. Repeat the targeted helper A/B with
matched target residency, handle helper stalls separately from settled round cost, and collect
paired prices before changing the selector. K11 remains open against base `--spec none`.

**S11b follow-up with S11a adaptive residency (2026-12-01).** RTX 5090 + R9700, CUDA 13.1,
`vm.compaction_proactiveness=0`, both GPU locks and the build lock held. Fresh servers used the
base artifact with `--spec none` or the D4 companion, both with `--expert-residency adaptive`.
ABBA pairs compared base with adaptive DSpark. Where measured, a second ABBA compared forced
resident K0 with forced K0 without feature capture or ring projection. These K0 controls used
the same startup target placement budget, target weights and adaptive residency policy. Decode
rate is committed tokens per second of compact Engine rounds (dispatch through publication); aggregate
rate includes prefill and queueing. Cells are **aggregate / decode tok/s / max TTFT in seconds**,
averaged across completed repeats except the two discordant C12 prose baselines, shown separately.
C4 code used 512 tokens and seed 42 plus row to check S11a's long TTFT; other waves used 300 tokens
and seed 1000 plus row, all thinking on at p-less 1.5. Only the C1 rows use the S11k integration
base (mHC retile and grouped Q5_K output quantization).

| Helper adaptive residency | Base | Adaptive DSpark | Resident K0 | Resident K0 without ring |
|---|---:|---:|---:|---:|
| C1 code (S11k) | 86.0 / 95.8 / 0.35 | 91.5 / 104.3 / 0.40 | — | — |
| C4 code | 211.9 / 245.8 / 1.33 | 186.0 / 214.6 / 1.46 | 164.4 / 186.3 / 1.46 | 164.8 / 187.0 / 1.48 |
| C8 code | 248.8 / 348.0 / 2.70 | 182.5 / 244.8 / 3.35 | 185.8 / 246.9 / 3.20 | 186.1 / 249.2 / 3.26 |
| C12 code | 295.8 / 442.5 / 4.03 | 229.5 / 322.6 / 4.54 | 233.1 / 328.5 / 4.49 | 233.5 / 329.1 / 4.49 |
| C1 prose (S11k) | 45.4 / 46.0 / 0.09 | 35.7 / 36.1 / 0.11 | — | — |
| C8 prose | 131.7 / 135.9 / 0.60 | 86.6 / 89.3 / 0.80 | 96.4 / 99.4 / 0.84 | 95.9 / 99.0 / 0.82 |
| C12 prose | 151.6 / 156.8 / 0.83; 56.0 / 58.2 / 2.59 | 107.8 / 111.4 / 1.17 | 110.9 / 114.7 / 1.15 (one repeat) | 113.8 / 117.7 / 1.13 |

- At C1 code, both DSpark waves beat both base waves: +6.4% aggregate and +8.9% decode on
  the means, at a 53 ms TTFT cost. The C1 prose waves lost 21% in both rates. The respective
  arm counts K0–K5 were `1/49/0/3/21/45` (one K0↔K1 transition) and `152/83/0/2/1/6`
  (nine), identical between the repeats of each panel. This is a win on the tested code wave,
  not a safe C1 default for mixed traffic. There were no mailbox deadline failures.
- C4 code's 12.5 s TTFT from S11a did not reproduce. The smaller reproducible wall loss versus
  base is chiefly decode, not TTFT; DSpark improves on resident K0 there. At C8 and C12 code the
  selector is near resident K0, but both are materially slower than base. The no-ring control
  changes decode by at most 3% across these means, not the 26–29% losses of resident K0 at C8/C12
  code and C8 prose. The base reserves 23.17 GiB of primary target records and the resident
  companion 19.03 GiB. Turning off drafting does not recover the displaced target slots.
- Adaptive counts K0–K5 (K0↔K1 transitions): C4 code `1/56/105/21/50/0` (0); C8 code
  `1/32/19/75/13/2` (1); C12 code `2/10/112/18/0/0` (1); C8 prose `101/50/50/11/1/0` (11) and
  `96/85/13/10/8/0` (5); C12 prose `168/30/41/1/0/2` (10). The two prose C12 repeats agree on
  adaptive throughput and are about 3% behind the completed resident K0 control, not 18%.
  The second base C12 prose wave was slow in both TTFT and decode without a single long round
  (max 248 ms). The source of that variance is unresolved. One resident repeat was stopped by
  the job timeout. There were no helper mailbox deadline failures in these completed comparisons.
- In paired Program K0–K2 replays at B8/B12, each arm sees the same K0-generated anchors and
  positions and the same directory held after 96 plain warmup rounds. With equal starting
  histories, B8 adaptive-residency code K1/K2 cost 1.40×/1.83× resident K0, prose 1.67×/2.01×;
  at B12 the costs are 1.52×/1.88× code and 1.58×/1.93× prose. Drafting is 2.0–2.8 ms; verification
  accounts for most of the price spread (26–40 ms code versus 56–87 ms prose for these arms).
  The measured 0.19–0.24 ms settlement times are upper-bound partial-commit timings for these
  replays: each spec arm publishes only one column. They are not live acceptance or commit costs.
  No masks were active in the timed HTTP batches.

After integrating S11k (mHC retile and grouped Q5_K output quantization), paired replays covered
all six widths at the four headline batch sizes with helper adaptive residency. Costs against
resident K0 were still content-dependent, and the best licensed rate is only a replay estimate
with target placement held, not an Engine speed claim.

| Helper adaptive residency, S11k base | K1–K5 costs in resident K0 units | Best replay licensed rate vs K0 |
|---|---|---:|
| B1 code | 1.35 / 1.54 / 1.64 / 1.81 / 1.95 | 1.58× (K3) |
| B4 code | 1.41 / 1.66 / 1.84 / 2.15 / 2.39 | 1.37× (K3) |
| B8 code | 1.41 / 1.84 / 2.06 / 2.27 / 2.62 | 1.23× (K1) |
| B12 code | 1.63 / 1.98 / 2.45 / 2.90 / 3.12 | 1.11× (K2) |
| B1 prose | 1.59 / 1.88 / 2.15 / 2.56 / 2.70 | 1.16× (K3) |
| B4 prose | 1.58 / 1.99 / 2.51 / 2.84 / 3.03 | 1.18× (K2) |
| B8 prose | 1.64 / 1.99 / 2.49 / 2.75 / 2.94 | 1.20× (K2) |
| B12 prose | 1.63 / 1.97 / 2.34 / 2.72 / 3.12 | 1.21× (K3) |

Locked GPU jobs took about 53 minutes including incomplete runs and 4.6 minutes for the final
C1 ABBA. The post-S11k primary-only paired code run completed B1/B4/B8 but timed out at B12. A
stuck NVML utilization reading blocked subsequent jobs until the idle gate was changed to check
compute PIDs and device memory across five seconds. There is no full per-placement table or
served qualification matrix on S11k. The paired rates support placement-specific pricing against
resident K0, but switching to that K0 does not recover the base-artifact throughput. No selector
change or diagnostic instrumentation is proposed for merge.

#### S10 two helpers

**Admission and startup.** The two full addresses must be distinct. Use the same sysfs resolver
as Flash-Next: `auto` sorts by the bottleneck capacity (max link speed × trained width),
`ordered` rejects a slower first address. Require independent helper paths with minimum link
classes, not exact equality: a Gen5 or faster hot root port of at least x8 and path capacity of
at least Gen5 x8; a cold root port of at least x4 and path capacity of at least Gen4 x4. The target
host has the cold helper behind the chipset. Idle `current_link_speed` does not classify the link.
DeepSeek refuses two-helper execution before creating a CUDA/HIP context or uploading weights,
including through CLI, server, Engine or the P5, parity and DSpark drivers. For qualification also
verify the 5090's independent Gen5 x8 root path, link training under load and both selected
mapped-memory gfx1201 devices. Stop on fallback or link errors; never infer ROCm indices from
role order.

Reuse `ExpertHelperSet`: sequential hot/cold construction and graph reserves, read the usable
bank capacities after accounting for each device's own reservations and the other device's
foreign VRAM deltas, and charge the shared upload registration before committing to bank
capacity. The NVIDIA budget comes after dense weights, workspace, KV and optional DSpark. The
set's custom-bank `place` entry takes one IQ membership mask per helper in role order, and with
S11a also a per-helper host-pool registration span (zeros for this static pair). S10b must make
`ExpertPlacement` upload and populate ownership/address tables for both banks, not assume
`helpers->hot()` or a one-element registration array. S11a's adaptive directory still models
one helper; the pair needs only static ownership. Reuse the set's single registered pinned read
pool and upload each IQ record directly to its sole owner. Flash-Next's `plan_expert_helper_pair`
keeps its hot bank identical to its one-helper bank; DeepSeek reuses that runtime, not its
F3/NVFP4 admission policy.

**Placement objective.** With `q_i = min(1, 6 count_i / layer_count)` within a layer (uniform
when unobserved), a `C`-column round reads record `i` with modelled probability
`h_i(C) = 1 - (1 - q_i)^C`. Rank by the weighted sum of these probabilities at C1/C4/C8/C12
(weights 0.62/0.22/0.12/0.04), then by increasing layer-major id. S10b consumes
`plan_iq_helper_pair`, which seeds with a ranked primary hot prefix, hot bank, cold bank and a
maximal primary cold suffix. For each prefix
scan every feasible hot/cold boundary, keeping both banks nonempty and using encoded record bytes
from the layer's codec pair. Ties keep the longest primary prefix, then the greatest hot bank end.
The scan updates only the moved record's layer. With that primary tier fixed, try the layer-aware
alternative: start with the whole complement on hot and move cold suffixes of each layer in
increasing marginal seconds per byte, considering multi-record steps to amortize the first
exchange (ties: first layer, then shortest extension). Move enough to fit the hot budget, then
apply strictly improving steps while they fit. Accept the suffix assignment only if it fits,
lowers the combined score, and reduces modelled decode time by at least **6%** relative to the
band. This margin keeps small analytical gains from overriding the band, given the model's
nominal overprediction. This is not arbitrary bin packing: refuse an inventory with no feasible ranked
seed instead of spilling to host. Zero- and one-helper placement are unchanged.

Each layer waits before starting the next, so score the **sum of per-layer maxima** over the
three sides' expected busy times, not the maximum of three round totals. For each layer and
shape, sum `h_i(C)` times record bytes per side and divide by its read rate (provisional
1.2 TB/s primary, 0.45 TB/s per R9700). The primary also pays 0.68 ms shared-expert work per
round, spread across layers. Let `m = product(1 - q_i)` over the records on a layer's helper;
charge the 30 µs exchange only with probability `1 - m^C`, and wire time for `C (1 - m)`
expected compact columns at 16,048 B each. This is the conditional wire width times the reach
probability, not a second reach discount on bytes. Both envelopes cross the primary's link.
The compiled counts contain only per-expert marginals, not co-routing or per-layer bank reach;
there is no empirical reach table to substitute at startup. The independence approximation does
not capture top-6 co-routing, SKIP bookkeeping or trained transfer timing. The CPU replay
measures reach from the recorded route sets instead. S10b consumes
`PairExpertPlacementModel::for_links` for provisional bottleneck rates (26 GB/s at Gen5 x8,
6.5 GB/s at Gen4 x4). Verify the trained rates under load and replace these estimates with
concurrent measurements as appropriate, including Engram reads on the chipset.

The prefill term sums the per-layer maxima of full-width DMA plus one read of each side's
records, normalized per column of a 4,096-column sub-chunk. First find the fastest decode-only
band. Weight prefill by at most two columns per decode round, reduced so that the fastest band's
weighted prefill term is at most **1%** of its decode time. Because all prefill costs are
nonnegative, no winning map can trade more than that for faster prefill. Within participating
layers, full-width cold DMA is effectively fixed. These scores rank placements; neither estimates
end-to-end model throughput.

**Round coordination.** Static S10 uses durable-owner masks. With mirrors, one round partition
vector assigns each routed record to exactly one side; it drives the P local mask, both helper
packets, and all per-column absent-add decisions. Address and eligibility tables only say which
sides can serve a record, not which side did. Durable-only prefill uses durable-owner masks. A
helper gets only its assigned routes (sentinel/zero for others),
its own compact map, request/response panels and layer slots, and its own SKIP word when no
column routes to it. Start both mailbox sequences and watchdogs before launching either HIP
graph. For graph replay, launch Hot, enqueue the primary graph, then launch Cold so its launch
overlaps the primary's pre-layer work. For eager decode and verification, launch both helpers
before primary submission: an already submitted Cold acquire can otherwise stall further kernel
enqueues before the host reaches the Cold launch. Use the qualified one-helper
import on hot; on cold qualify a compact mapped import at all widths, reusing the approach of
Flash-Next commit `90488e6a5` if needed to avoid full-width traffic at 48+ columns and multiple
chipset pollers. The WIP `be0d8cb92` and its device-code changes are not part of S10a. No direct
cross-helper dependency, peer transfer or shared publication word is needed. Acquire both
partials before the FFN write. Add the present BF16 partials, promoted to FP32, to the primary's
unrounded routed-plus-shared sum in fixed hot-then-cold order; an absent partial performs no
addition. Each BF16 export has its own rounding error, so use the P5 route-floor criterion when
comparing placements, not bit identity against a different assignment.

For prefill, start both rings for the sub-chunk with one declared request per owned layer on
each helper. Omit the request entirely for a helper with no records in a layer. Enqueue the
participating requests before computing local experts and collecting either packet. Each helper's
two entries and request indices advance independently; an entry is reused only after its own
response is consumed. Start with the current full-width A8 DMA path and serialized DeepSeek
sub-chunks. Use per-column route masks to omit an absent addition. Column-compacted cold prefill
(send only columns with a cold route) is the first S10b lever if the chipset limits prefill;
it is not part of the baseline. Prefill does not use mirrors. S11a host-tail movement does not
apply to the pair.

**Failure and settlement.** Before primary submission, a partial start or either helper launch
failure cancels every started round before draining. A Cold launch failing after enqueue immediately
aborts its mailbox so outstanding primary acquires do not time out; the caller drains the set.
Each helper's watchdog covers only its own sequence: finishing one does not disarm the other.
The host joins both HIP paths before joining the shared CUDA stream; an observed join fault
aborts the peer before its next blocking join. A fatal drain likewise aborts a pending peer
(prefill ticket waits may ignore ordinary cancellation). An unobserved fault remains bounded
by the respective layer deadline/watchdog; no prompt GPU detection is implied by the host
ordering. Prefer the first observed runtime join error over a wire deadline on its peer.
Otherwise track host-induced aborts and cancels explicitly and prefer the first non-induced
cause or independent fatal wire record, even if a benign cancel was cleared during drain.
Settle both sides and publish no request output or state for a failed round. A fatal mailbox is
not reusable; undrainable backing must remain alive. No reroute or retry on a different placement.
Correctable PCIe errors that merely slow the link are a performance/operations issue; the Engine
does not change a static placement or fail a round solely because of a correctable-error storm.

**S10a CPU evidence.** The base GSQ-RCO artifact's directory supplies 80 plane descriptors for
7,680 IQ records and 66,036,695,040 routed bytes; no tensor payload is read. At the plan's
16.8/32.8/32.8 GB budgets the selected band uses 16,794,869,760 / 16,445,583,360 /
32,796,241,920 primary/hot/cold bytes and serves 71.22% / 19.51% / 9.28% of the compiled lookups.
The [conformance oracle](../tools/reference/deepseek_v4_1_flash/expert_pair_placement.py)
reproduces the C++ tier digests at nominal and tight budgets and a reduced cold-link rate.
It checks that the implementation matches the heuristic, not that the heuristic is optimal.
The pre-S10a one-helper solver matches byte for byte at six budget pairs. Startup tests cover
synthetic topology, a direct Engine refusal with absent addresses, and mailbox mocks including
a recovered peer cancel and a cold join failure after a hot watchdog deadline.

S10a's historical M0 replay used disjoint contiguous C1/C4/C8/C12 groups within each sequence,
actual distinct records and compact widths, and the same decode weights. These dumps supply the
compiled counts, so this is not held-out evidence. Reported values are modelled decode
milliseconds, not GPU timings:

| Budget | M0 teacher (66,127 tokens), band → greedy | M0 generation suffixes (2,673 tokens), band → greedy | CPU policy |
|---|---:|---:|---|
| 16.8/32.8/32.8 GB | 4.0053 → 3.9603 ms (−1.1%) | 4.3773 → 4.4218 ms (+1.0%) | band |
| 9.5/31/26 GB | 5.6220 → 5.1228 ms (−8.9%) | 5.7410 → 5.7149 ms (−0.5%) | greedy |

The nominal greedy's analytical decode gain is 5.0%, below the margin; actual C1 cold reach
in the replay **increases** from 15.69 to 17.42 layers (teacher) and from 23.18 to 24.10
(generation). Tight budgets clear the margin (17.9% analytical), but generation gains much less
than the model predicts. The 1 GB/s sensitivity case is outside admitted classes and keeps the
band under the decode-first rule. This is not a served speed claim; no GPU access occurred.

Before lifting the startup refusal, S10b must qualify P5 arithmetic/replay, the cold-only
watchdog/cross-abort, partial launch and prefill ring reuse. The
[S12j gates](#s12j-two-helper-program-and-adaptive-layer-balance) govern deployment. Adopt
layer-aware refinement only if it improves the served weighted mix without a material C1
regression; compare prefill at the same budgets. The analytical margin and M0 replay are not
performance gates.

##### S12j two-helper Program and adaptive layer balance

**Decision (2026-12-02; design, not an execution claim).** DeepSeek deploys on the RTX 5090
(`P`) and **both** R9700s: `H1` is hot (Gen5 x8); `H2` is cold (Gen4 x4 through the chipset shared
with the Engram SSD). Start from `plan_iq_helper_pair`; refuse if the durable inventory does not
fit in VRAM. S10 was the ranked control. The production baseline for S31 uses the measured
same-layer assignment (see the [placement ABBA result](../out/tmp-placement-ab/REPORT.md)).
The S31 startup solver and mirror policy replace that fixed map in the candidate build.
Balance first with additional copies, then change durable ownership over longer periods if it
improves the critical path. A swap is not required to redirect a route to a card that already
has its record.

**Mirrors first.** The S31 static path fills both helpers' startup-budgeted slack with copies
of nonlocal GPU records ranked by modelled service relieved at the durable owner per encoded
byte. Each bank skips records that do not fit and packs aligned slots by actual IQ class. A
single upload staging pass seeds the owner and all stocked destinations; only a checked,
published copy can serve. Each record keeps one durable owner. A single P partition decision
assigns each active record and all its columns to one eligible side per decode or verify layer.
It compares the durable assignment and directed prefixes of eligible moves, pricing distinct
reads, compact columns and first-packet service. Prefill always uses the durable assignment.
The following alternatives describe the older H1-from-H2-only design exploration, not the
static startup or dispatch contract.

- **Always H1** dispatches mirrored H2 experts to H1. A single-copy H1-full band with the
  same P map and the same ranked prefix moved from H2 is its effective-placement control.
- **Rank threshold** extends Flash-Next's `expert_side_class`/`ExpertSideTable` idea to one cutoff
  per layer and `(rows, executed width)` class. A startup-fit prefix of the mirrored ranks runs
  on H1; the rest runs on H2. Copies not present in the current snapshot are ineligible.
- **Per-round water-fill** uses the actual routed set. Start with durable owners; flip one
  eligible active record at a time to the other copy if it most improves the predicted layer
  maximum, using expert ID to break ties. Charge adding the first or dropping the last helper
  packet and changes in compact columns. This is a deterministic greedy local search, not a
  global optimizer. Scoring its own choices is an optimistic gain estimate (a feasible upper
  bound on optimal modelled time), not validation of its cost model or a device speed claim.
  As a cheaper single-edge alternative, rank equal-stride candidates once by initial compact
  column wire delta, then expert ID. Use first/last moved ranks per column to score exact reach
  for each prefix; choose the smallest minimizing `k` including zero. This is a bounded
  rank/scan candidate, not a qualified warp implementation. Skip dispatch scoring when no
  eligible record is routed. Price both alternatives including partition overhead; do not
  implement the rejected dispatch
  variants as product modes. A different batch can change helper BF16 rounding; P5 gates the
  route floor across assignments, not greedy bit identity across different batches or history.

**P flex mirrors.** [S12n](#s12n-primary-flex-mirrors) implements them for static one- and
two-helper layouts. Provision a shared KV pool up to 3M tokens only if S12k qualifies that
capacity and its memory budget (CPU feasibility on branch `deepseek-s12k`). At full reservation
P loses about 1.27 GB of durable slots versus the nominal 1.57M-token plan and lends nothing.
C16 is a separate feasibility decision on that branch, not assumed here.

**Durable reallocation and runtime mirrors.** [S12o](#s12o-adaptive-pair-residency) specifies the
CPU candidate. It uses measured per-layer branch times and decayed distinct hits, not S12e's
one-way whole-round gate. The initial candidate keeps prefill owner counts per layer and per
bank fixed and admits no live cold-link transfer. Price richer counterfactual placement or
expanding the active edges only after the paired calibration and controls.

**S10b and shared ownership.** After replay and review, integrate S10b's CPU-reviewed
`815895757`, `c7b795c7c`, `473d2437f` with S12b behind the existing pre-context refusal, rather
than reimplementing them. Carry both admitted PCI addresses/roles to `ExpertHelperSet`; account
for both devices' mapping and shared registration costs before solving. One upload reads each
record once and fences all staging consumers. `ExpertPlacement` owns the host directory/shadows,
P's local/address table and both helpers' bank address and exclusion tables. Decode and verify
use ring 0 on each helper, not two rings on one helper: start both sequences, launch H1, enqueue
P, launch H2, join both HIP paths and settle P. Each bank gets its own compact request or SKIP.
Prefill sends both participating A8 packets before local work, using independent dense ticket
lists and two entries per helper. Add present BF16 partials in FP32: decode and verify add H1
then H2 to the local routed sum before Shared; pair DMA prefill adds H1 before Shared and H2
after Shared. Skip absent partials. Follow S10's cross-abort, root-fault precedence, no state/output publication
on failure, and retention of undrainable backing. CPU mocks cannot qualify mapping, DMA or
watchdog behavior on the installed hardware.

Reuse `src/runtime/expert_offload` for helper lifecycle, directory and copy/fence machinery.
The S12o device path uses each role's own scoped bank-copy tickets and observes each
bank-entry write synchronously on the consuming stream, rather than routing writes to `hot()`.
Check pre-state against host shadows of **all** address and exclusion tables before each
publish or retire. Tables and masks have stable graph addresses. Start no forward with an
incomplete table update; observe completion on both HIP execution streams and CUDA before
publishing the host snapshot or freeing the former slot. Check encoded bytes before exposing a
copy. Failure before a planned publish may safely leave the old map if it is a benign cancellation;
runtime, checksum and partial table-update failures poison execution. Drain both bulk-copy and
execution streams and retain any undrainable backing. Qualification reads back the three
address tables, all masks and moved payloads rather than relying on device Ops to catch stale
entries. These are single-record publish or retire steps, not an atomic three-way weight swap.

`RoundSides` reports both helper roles independently of split rings: publication stamps, per-bank
compact widths, bytes and SKIPs, per-helper service from acquired import through response
publication, and primary local/ordered acquire wait and copy durations. Validate freshness and
ordering per bank. On the static pair, `NINFER_DEEPSEEK_ROUND_TIMING` also reports per-shape
p50/p90 for the round totals of the local expert span and CTA 0's ordered CUDA acquire spans.
The percentiles use CUDA stamps only, so missing hot split48 HIP stamps do not invalidate them.
An acquire span measures exposed work for CTA 0 at its arrival, not a whole-grid stall, helper
service, or per-card critical-path time. Other CTAs can reach a helper earlier or later or skip
hot; a zero span on CTA 0 does not rule out waits elsewhere. Ordered spans cannot measure helper
slack. Calibrate relative readiness on rounds with a material CTA 0 wait using same-device
durations: subtract helper service from P's publication-to-ready interval,
allowing for poll delay and protocol overhead in the residual; do not compare timestamps across
clocks or charge HIP waiting for publication as compute. Report prefill participation and transfer
and chunk timings separately. Keep static timing-off free of additional observation work. S12b's
one-helper measurements motivate the layer objective, not its pair coefficients.

**Retire bring-up, not shared Flash-Next functionality.** While S10b is unqualified, keep the
existing refusal; when the qualified pair takes over, require two helpers in CLI/server and
Engine startup. In the same change retire DeepSeek's zero/one-helper plan selection, host tail
and mapped IQ dispatch, S11a RAM pool/slack registration, P↔RAM/H↔RAM policy and tuning flags
for this identity, and the corresponding Program branches and parity/Engine/benchmark modes.
Use pair placement for inference diagnostics too; retain independent CPU references and actual
single-device Op tests, not runnable older product paths. Amend `AGENTS.md`, help, active docs
and startup/schema tests with the pair admission. S12e contributes host-staged P/H copy checks,
stream ordering and qualifications; its single-helper rank and round-wide criticality gate do
not carry over. Retain Flash-Next's supported RAM, mirror, flex and one-helper functionality;
extending shared locations, timing and the publication API must be behavior-neutral. Add a
Flash-Next helper-on parity/smoke check if the hardware publication path is shared.

**Order and gates.** (1) Run the sequence-held-out CPU replay below before product code. Compare
S10 band, H1-full/always-H1, per-shape/layer threshold, per-round water-fill, P flex at several
KV reservations, blended S10 prior and a clairvoyant lower bound. Require at least 256 disjoint
rounds per domain and shape for a policy/convergence study, at least four 64-round epochs; this
static counterfactual replay itself cannot show convergence. H2 rates are provisional, the wide
rounds synthetic. (2) Integrate and CPU-test S10b wiring before the card arrives, then stage
only the mirror mechanisms the replay justifies. Exercise topology/refusal, exact owner/mask and
bank upload against real directory bytes, independent role-qualified tickets and both-stream
failure ordering. CPU mocks must check that each routed `(column, record)` selects exactly one
side and that local masks, both packets and absent-add decisions consume that selection; for
static stage 1 the reference partition is the durable owner map. For shared changes run Flash-Next directory, mover, policy, side-table and timing CPU
tests, as well as DeepSeek ownership/dispatch, staged-copy fault/settlement and extent reclaim
mocks, HIP-on/off `-Werror` and changed-line clang-tidy. (3) On the installed topology qualify
static S10b first: both alias nonces, trained links and measured packet/Engram paths, exact
compact/full/SKIP at T1–96 including 48, real dual-mailbox cross-abort/drain and prefill reuse,
memcheck/racecheck and P5 same-route graph/eager identity and different-route floors, plus the
real Engine suite. On H2, `iq-mapped` and `iq-mapped-failures` must exercise mapped payload
visibility across the CTA leader's system acquire and agent release/acquire handoff, and verify
that failure and SKIP handoffs also terminate every copy CTA. On the real pair, explicitly run
P5 eager decode and verify: H2 launches after host enqueue of the whole eager forward, so
verify bounded completion and same-placement graph identity. This is what permits pair admission. (4) Fit coefficients on aligned pair
routes and timings, verify mirror/flex tables, graph reuse, reclaim, and P5 across dispatch
and prefill routes. Compare S10 versus mirrors at equal budgets on served code and prose, p-less
1.5 at C1/C4/C8/C12 and while KV occupancy changes. Include transition waves, refill/partition
cost, prefill/TTFT and Engram gather tails. Only then test durable reallocation above the best
mirror control if replay with measured coefficients still shows a payable margin; require
steady gains without a material C1, prefill or Engram regression. A synthetic or two-card replay
cannot qualify the installed pair.

**CPU mirror candidate.** P5 selects `--pair-placement band` (default), `interleaved`, or
`symmetric-mirrors` with two helpers and static residency. All three arms use the same P budget;
the latter two have identical durable placement. In rank order, assign each remote record to
its less occupied fitting bank, then fill each bank's residual capacity with a prefix of the
peer's hottest records. Both copies use the same artifact read and independent startup upload
fences. Prefill remains durable-only. The pair refusal remains in force.

Decode/verify form one per-layer partition vector (P inclusion, H1 and H2 exclusion) from the
router IDs and immutable eligibility. Gather each distinct expert's column incidence once.
Rank mirrored active records independently in each direction by single-move wire delta and
expert ID, then walk each prefix with exact reach counts. Score the integer-ns maximum of the
three sides with the same coefficient model as replay. Keep the durable assignment unless
strictly improved; on equal improvements prefer H1→H2, then the shorter prefix. A layer never
moves records in both directions in the same round. P and both packet compactions consume the
same partition, so their compact maps also determine which partial additions are absent. This
symmetric directed-prefix search is not the symmetric water-fill arm below. Because another
request in the batch can change the selected partition and the BF16 helper partials, even greedy
output can depend on co-batching. Require exact agreement for a fixed route and batch, but use
the P5 route floors across different batchings or side assignments. Calibrate the fused partition and mailbox
control on the installed pair before making a speed claim.

**S12j single-primary qualification (2026-12-02).** On the RTX 5090 (`sm_120a`, CUDA 13.1),
`ninfer_iq_pair_round_partition_test` matched its exact oracle in CPU and CUDA modes, including
both directions, equal-cost ties, all/one-bank mirrors and widths through 96. Its memcheck,
racecheck, synccheck and initcheck runs were clean; `ninfer_iq_expert_partition_test` and its
memcheck/racecheck runs were clean as well. The CPU placement test used the real GSQ-RCO
directory. The helper-set startup mock calls the production IQ placement entry point, rejects
overlapping durable masks and copies without a peer owner, and checks that the physical
allocation receives both validated copies and the shared upload fences. HIP-on/off `-Werror`
builds, focused CPU tests and changed-line clang-tidy passed. No R9700 upload, PCIe mailbox,
paired model, or throughput qualification was performed. The refusal remains closed.

**S12j CPU replay (2026-12-02).** Run
[`replay_expert_pair.py`](../tools/reference/deepseek_v4_1_flash/replay_expert_pair.py) with the
base GSQ-RCO Coder `.ninfer` directory, M0 `dumps/teacher` and `dumps/gen`, and S7c `gap/gen-h`
(Python 3.11 / NumPy 2.4.6, CPU only). It runs S10's independently checked ranked-band solver on
the exact 7,680-record inventory and encoded per-layer byte strides, with the provisional S10
read/link coefficients. The code prior uses even M0 teacher sequences (30,143 tokens); odd
teacher sequences (35,984 tokens), M0 generated suffixes (2,673), and all four S7c code suffixes
(1,200) are scored separately. Headline code uses generated suffixes, not teacher prompts. M0
has no independent prose: S7c prose sequences 0–1 (600 tokens) fit the equal-domain threshold and
blended prior; sequences 2–3 (600 tokens) are held out. C4/C8/C12 group disjoint positions across
sequences, one column per lane until the requested width is reached. With fewer sequences than
columns, take further sweeps across the available lanes: those cells are width proxies, not true
concurrent C8/C12 measurements. Stop when there are too few lanes, and cap at 1,024 rounds:


| Held-out panel | C1 | C4 | C8 | C12 |
|---|---:|---:|---:|---:|
| M0 code suffix | 1,024 | 668 | 285 | 53 |
| M0 code teacher | 1,024 | 1,024 | 1,024 | 1,024 |
| S7c code | 1,024 | 300 | 150 | 100 |
| S7c prose | 600 | 150 | 75 | 50 |

All arms charge the incremental 3M KV payload to the nominal P budget: usable budgets are
15.530/32.800/32.800 GB and S10 places 15.528/17.716/32.793 GB on P/H1/H2. H1 slack holds
1,758 ranked cold copies (15.084 GB). Simulated P extents are 2,048 pages; packing actual record
strides yields 2.487/1.243/0.231 GB of H1 mirrors at 0/50/90% KV **reservation**. At 100% no
extents are lendable (the H1-only water-fill control). These are budget scenarios, not an
admitted extent size or an allocator measurement. The clairvoyant lower bound minimizes each
layer over all integer counts of distinct records on the three sides, relaxing residency and
co-routing, but charging at least one compact column per six distinct helper experts.

| Modelled MoE ms/round, C1/4/8/12 weighted 0.62/0.22/0.12/0.04 | M0 code suffix | M0 code teacher | S7c code | S7c prose |
|---|---:|---:|---:|---:|
| S10 band | 4.747 | 4.302 | 4.612 | 6.935 |
| H1-full band / always H1 | 5.625 | 4.937 | 5.529 | 6.720 |
| H2-on-H1 rank threshold | 5.354 | 4.796 | 5.361 | 6.311 |
| H2-on-H1 water-fill | 4.505 | 4.257 | 4.552 | 5.653 |
| Perturbed water-fill choices | 4.517 | 4.260 | 4.557 | 5.684 |
| H2-on-H1 k-prefix | 4.506 | 4.257 | 4.552 | 5.654 |
| Interleaved H1/H2, no mirrors | 4.622 | 4.101 | 4.413 | 6.117 |
| Interleaved H1/H2, symmetric mirrors + water-fill | 4.196 | 3.790 | 3.990 | 5.578 |
| Water-fill + P flex, 0% reserved | 4.256 | 3.956 | 4.153 | 5.534 |
| Water-fill + P flex, 50% reserved | 4.369 | 4.085 | 4.351 | 5.587 |
| Water-fill + P flex, 90% reserved | 4.484 | 4.222 | 4.507 | 5.642 |
| Blended S10 band (negative control) | 5.179 | 4.876 | 5.513 | 5.902 |
| Clairvoyant relaxation (not feasible placement) | 3.339 | 3.290 | 3.303 | 3.191 |

**Decision from replay.** H1-only water-fill cuts modelled MoE time 5.1% on code suffixes and
18.5% on the **two-sequence** prose holdout. The k-prefix matches it within 0.001 ms weighted
in every panel. Perturbing decision costs (H1/H2 reach +25%/+50%, H2 wire time +50%) and scoring
those assignments with nominal costs changes their time by at most 0.031 ms; this is sensitivity
to that perturbation, not independent timing. Carry the cheaper prefix into calibration; a
standalone launch per layer could erase the ~1 µs/layer C1 teacher-code gain. Always-H1, rank
threshold and the blended prior trade code for prose.

Interleaving keeps P fixed, assigns ranked remote records to the less-full bank by bytes and
uses both banks' slack for each other's hottest records. Its symmetric water-fill is a
stronger alternative than one-way mirrors in this model (11.6% lower than S10 on code suffixes,
19.6% on prose). Qualify interleaving as a static comparison first; bidirectional dispatch
needs its own bounded, priced implementation if measurements justify it. P flex with the
original band adds 3.0% at 50% reservation and 5.5% at 0% on code suffixes over H1-only
water-fill, a larger incremental lever than refining H1-only dispatch; retain upload-only
mirrors first, then flex. The clairvoyant gap does not establish a case for durable moves.

Wide prose and several suffix cells fall below the 256-round minimum. No convergence,
throughput, prefill or C16 claim follows: the model does not price partition work, DMA/refills
or actual chipset contention. The symmetric interleaved assignment is a trial, not admission.

###### S12n primary flex mirrors

`--expert-flex-mirrors` opts DeepSeek into primary mirrors with static helpers or an
[S12o adaptive pair](#s12o-adaptive-pair-residency). With
one R9700 the primary can take work when the helper is the predicted bottleneck; with two it can
also compete with the existing peer copy. It is not a two-helper admission change. Prefill uses
only durable owners. With no published copies on any side, dispatch uses the durable-only graph
and skips the partition. Otherwise, dispatch keeps one partition vector for each layer: try the two
helper-to-peer and two helper-to-primary prefix directions from the durable baseline, with no
mixing of directions. This bounded prefix policy is not the unrestricted S12j water-fill.
Its 0%/50%/90%-reserved replay establishes the opportunity trend, not S12n throughput, mirror
counts or acceptance thresholds. Both packet compactions and local inclusion consume the same
selection. The primary cost includes distinct mapped-tail reads in the one-helper layout. The
helper adds retain their original BF16/FP32 boundaries and fixed order; moving the route need
not preserve bit identity across placements.

**KV loans.** The pool still stores 64-token pages of 56,960 B across twelve plane-major ranges.
A loan covers 1,024 pages (65,536 tokens) across every plane. Class-sized, 256-byte-aligned
records fit wholly within contiguous plane subranges; slack is not combined across planes, so
these loans need not hold as many copies as the contiguous-budget replay above. Any remainder
below the whole extents belongs to KV. Reserve lowest-free pages to completion, including
unwritten output pages; loan only wholly unreserved extents and reclaim the lowest crossed
extents before changing the KV table. Reclaim drops copies, not durable records. Readers are
already joined at this boundary; it also settles any writer into the retiring extents,
unpublishes their primary addresses and eligibility, and observes the CUDA table completion
before admission maps a page. After release has settled, entirely free extents can lend again.
Release keeps the free list globally sorted even with flex off, so default runs can assign
physical pages in a different order without changing the logical KV layout or numerics.
This takes Flash-Next's ownership and refill ordering, not its F3 admission, GCLOCK or tail cache:
there is no demand replacement in a mirrors-only tier.

**Single-copy refill.** Seed the highest extents first with the highest ranked compatible
helper records, including H2-owned records when present. The startup upload uses the artifact
read already queued to the durable bank, not a second read through the chipset. Fixed slot
classes encode the exact IQ stride. Refill uses volume-decayed counts of distinct executed
routes (not prefill); a replacement has to beat the same-class incumbent by both a ratio and a
margin. One unpublished record uses a single pinned staging allocation registered with both
runtimes. Read bounded slices from its durable helper bank, verify the encoded-part checksums,
then copy into the unpublished primary slot. Only publish after the last CUDA slice completes.
The primary address and eligibility planes stay graph-stable and are edited in place; the
helper address and exclusion tables stay immutable. A copy or publication fault poisons service;
a failed CUDA drain retains staging and the destination KV pool. Live service issues at most
one 1 MiB slice per eight settled rounds across both legs, a candidate ceiling, not measured
headroom. H2 refills are idle-only.
No refill submission or publication while prefill is queued or interrupted; before prefill
starts, settle the issued slice and drop incomplete H2 staging. Decode resuming without prefill
also settles and drops any idle-only H2 refill before considering live work. Reclaim is allowed
with a prefill pending. Membership is frozen through the prefill super-chunk.

**Qualification (2026-12-02, RTX 5090 + one R9700 at `0000:13:00.0`, CUDA 13.1, HIP build).**
The CPU loan/refill mocks and exact CPU/CUDA partition oracles passed, including one- and
two-helper dispatch fixtures. The round partition passed memcheck, racecheck, synccheck, and
initcheck. P5 on the GSQ-RCO Coder base artifact used 196,608 KV tokens, twelve code or prose
panels, a 1,100-token shortest prompt, and 32 teacher-forced decode steps. Both panels matched
held-placement graph/eager logits bit for bit at B1, B4, and B2/W4, with zero sampling
mismatches. Across batched decode and verify, worst mean KL and lowest top-1 were 0.00083 and
98.4% on code, 0.00395 and 97.7% on prose (limits: 0.025 and 95%). Full completion reservation
retired all 15 startup copies; prefill and decode used reclaimed high pages. The no-copy versus
seeded B1 pressure replay was exact on code and had mean KL 0.00038 and 100% top-1 on prose.
Releasing the reservations restored 15 checksum-verified copies in each panel.

**Served comparison.** ABBA on the same build with static residency and identical durable
budgets (3,798 helper records, 21.91 GiB primary). Both arms used 12 startup lanes, 131,072
maximum context, 1,572,864 KV tokens, speculation off, p-less temperature 1.5, seed 7711, and
S7c OpenAI chat code/prose prompts. Fresh server per leg, one 64-token warm wave and three
300-token timed waves per cell; every request returned HTTP 200 and reached the cap. Decode
rates are the mean of each arm's two leg medians of summed request decode tok/s; HTTP delta
uses wall time including prefill. The two pairs agree on the main result.

| Panel | C | Decode tok/s, no flex → flex | Decode delta | HTTP delta |
| --- | ---: | ---: | ---: | ---: |
| Code | 1 | 91.4 → 90.1 | −1.5% | −1.4% |
| Code | 4 | 208.4 → 204.4 | −1.9% | −1.6% |
| Code | 8 | 303.2 → 306.4 | +1.1% | +0.8% |
| Code | 12 | 384.6 → 375.6 | −2.3% | −1.6% |
| Prose | 1 | 39.8 → 38.0 | −4.5% | −4.8% |
| Prose | 4 | 88.8 → 88.2 | −0.7% | −0.7% |
| Prose | 8 | 122.4 → 120.8 | −1.3% | −1.6% |
| Prose | 12 | 136.8 → 136.2 | −0.4% | −0.4% |

Keep primary flex **off by default**. The benefit at code C8 did not generalize; the measured
one-helper path launches a separate partition when copies are published, and these measurements
do not isolate its cost from route changes or refill. Two-helper hardware and live DMA headroom remain
unqualified. GPU execution totaled 26 min 38 s excluding lock waits and idle checks.

###### S13e pair mailbox control

Pair decode and verification use one 5090 launch to publish both compact A8 packets and one to
collect and add both BF16 responses. Each bank has an independent publishing CTA and wire word.
On the mirrored path both CTAs evaluate the same partition without a cross-CTA rendezvous;
only H1's CTA writes P's inclusion mask. The durable path uses its existing exclusion masks.
Publish writes the packet directly into its mapped slot, preserving the Split48 write guard on
H1, mapped import on H2, and SKIP on both. The pair allocates only the compact maps and counts
in primary VRAM for decode transport; one-helper decode and prefill retain their staging. The
acquisition kernel stages H1 then H2 from the
mapped responses in registers and adds them to the local FP32 result in that order, skipping
absent adds. One leader records CUDA failures in that order; host cross-abort and final failure
selection are unchanged. Neither one-helper decode nor either prefill path uses this fusion.

When timing is enabled, each bank keeps its own `RoundSides` samples, clocks and actual import
route. The ordered H2 wait starts after H1 staging on the timing CTA. These are exposed waits on
that CTA, not aggregate or independently measured helper idle times. The separate compaction,
publish, acquire and join Ops serve as the exact comparison in the mapped-host mock; they are
not a pair execution mode. The one-helper control's 91–98% execution fill (S13c) does not support
a launch-spacing speed claim. Price the eliminated copies and concurrent publications on the
actual pair; a 5090-only mock cannot establish PCIe visibility from HIP or real pair speed.

**Qualification (2026-12-02, RTX 5090, `sm_120a`, CUDA 13.1).** At widths spanning 1–96
columns, the CUDA graph mock matched the separate chain on both request words, compact
maps/counts, all four packet planes, the primary mask and ordered FP32 sums. The CPU scalar
oracle independently checked packet formation and the ordered accumulation.
The CUDA test replayed fresh sequences and exercised SKIP, odd widths, mapped and Split48
publication, malformed responses, a simulated host cross-abort and the Hot DMA seal, and checked
independent bank timing stamps. The separate IQ partition tests and five focused CPU tests
passed; the pair mock passed memcheck, racecheck, synccheck and initcheck. HIP-on/off Release
`-Werror` builds and changed-line clang-tidy passed. The six locked 5090 jobs used about 12 s of
execution excluding queue and idle checks. No R9700 ran; pair timing, physical transport and
admission qualification remain pending.

###### S15e pair route selection

At packed widths T ≤ 8, each pair publication CTA independently selects the six routes per
column from the biased router scores. Eight warps build and merge the per-group shortlists;
partition selection and compaction consume the ranks in shared memory. Only Hot writes the
full route IDs and weights for local experts and route counts, and the primary mask when mirrors
are enabled. Pair decode and verification at larger widths still select routes in a separate Op;
prefill and one-helper execution do not use the fused selector.

On the C16 integration head (`deepseek-pair`), S12c's captured coefficient fork already starts
the FFN coefficients on a side stream right after the attention write, with persistent scratch,
so S15e's own pair-only coefficient fork was dropped in the merge; the fused publication only
replaces the router Op. The width cut follows the one-helper crossover; the pair's exact CUDA oracle, sanitizer runs, and static code and prose
P5 ABBA on the physical pair are pending. No two-helper speed or admission claim is made.

###### S12o adaptive pair residency

**Placement and ownership.** DeepSeek's deployment target is the 5090 with both R9700s; the
other layouts remain unmodified bring-up controls until the pair qualifies. Static is unchanged
and remains the default. The adaptive Engine candidate starts from S10's compiled counts with
S12j's symmetric interleaved mirrors. Reserve one rotating unpublished slot per IQ record class
on each card, deducted before solving its durable and mirror budgets. Prefill uses durable
owners. Adaptive candidates exchange two unmirrored records on different sides of the same
layer (therefore the same class), keeping each side's number of durable records and prefill
mailbox tickets unchanged. If the better serving side already has a published copy, the S12j/S12n
partition can redirect it without a durable move. A record with any published mirror is
ineligible for durable movement. KV reclaim, flex replacement, or peer replacement can make it
eligible again by retiring its last mirror. The balancer does not evict a mirror on purpose to
unlock a swap: that could sacrifice the partition's best serving side without a measured
benefit and would require pricing a combined placement change.

**Decision.** Count distinct routed records over executed decode and verification columns (not
prefill). Pair and flex share a score computed from settled lifetime count snapshots. The
score starts from the compiled counts and decays with a default half-life of 1,048,576 distinct
lookups. Sample S12b `RoundSides` in separate role-indexed stamp buffers every eight forwards.
Require at least four valid samples in the observation window (normally 64 forwards). The local
branch spans H2 publication through H1 acquire entry on the P clock. Estimate each helper's
hidden branch from HIP service with a compact-wire floor; a material ordered wait supplies a
P-clock lower bound on its response time. A SKIP contributes no helper busy time. The estimator
does not align clocks or measure hidden slack directly. Startup Op rates price a swap's change
in expected record reads on each card. At C1, charge each helper for creating a packet or credit
it for removing a singleton, proportional to the sampled empty or singleton rate on that layer.
Use a per-slot fixed coefficient estimated from that slot's exposed singleton response time
minus modeled record and wire time. Require 16 samples to update the coefficient; sparse epochs
keep the last qualified estimate, or the startup coefficient until the first qualified epoch.
Sampling only exposed singleton packets biases the estimate toward slower responses and does
not measure hidden service. The primary's shared branch already runs even without local routes,
so no first-packet charge applies to it. Compact widths and packet composition are not
re-simulated. With owners fixed, the two cost branches are monotone in opposite directions in
the score difference. Sort scores per side and walk the crossing and tied interval in linear
time per edge, for O(records × log records) time per layer. The swap lowers the affected layer's maximum, not the
maximum over whole-round side totals. Any card may be the critical source.
Require improvement over 2.5 µs, 5% of the measured bottleneck and amortized serial copy time
within 2,048 forwards. Break ties by record code; guard exchanged records for one quarter of the
count half-life. Recheck against current eligibility and timing before publishing; discard a
superseded result. Do not compound changes against one measured baseline. These are provisional
policy bounds, not hardware-calibrated predictions or convergence claims.

**Settlement.** The shared record-class mover stages both reciprocal legs (or a single peer
mirror refill) using one CUDA-pinned record registered on both helpers. The driver stack tested
in S12l2 cannot export 5090 device memory as DMA-BUF; no pair edge uses peer DMA. H1↔H2 stages
through host just like P↔H1 and P↔H2. Read and validate the encoded parts before filling an
unpublished destination in at most 1 MiB slices. Idle transactions also read back and checksum
each destination before it can be published. Only P↔H1 can issue live, at most one slice per
eight settled decode/verify rounds shared with flex refill; the live path checks the staged
source and the write fence but does not read back the destination. H2 copies and peer refills
are idle-only. Join the issued slice within its original 30 s deadline and discard an
unfinished idle transaction before restarting Engram reads; prefill also interrupts live work.
Both old durable copies survive until both new copies are ready. Verify the primary and both
bank tables and apply the flex rebind before the first device write. Write the graph-stable
address, durable-mask and eligibility tables, and join each changed stream before publishing
the host snapshot or reusing retired slots. A copy timeout, checksum mismatch or publication
failure poisons the worker. No forward can see a partially
published exchange. Peer mirror replacement uses the same counts, same class and a 1.25× plus
16-lookup margin over the incumbent. An adaptive pair and its flex tier serialize use of
staging; a durable exchange rebinds future flex eligibility to the new durable bank. KV reclaim
never waits on pair DMA into a flex extent: pair DMA targets fixed slots only. KV retires flex
copies using S12n's existing fence, even when pair work or prefill is pending.

**Dispatch and S12n attribution.** Decode and verify keep the S12j/S12n partition as the sole
serving-side decision whenever copies are eligible. No copies takes the durable-only graph.
Do not add a busy-time dispatch bypass yet: measured means used to plan durable moves are not a
safe substitute for the routed set, and S12n's served A/B did not isolate the cost. The S12n P5
qualification ran with speed disabled. Use P5 at a fixed placement and KV budget with seeded
copies: `--mirror-dispatch durable` bypasses the partition, `partition-only` executes it but
consumes durable masks, and `use` consumes the partition. `partition-only − durable` prices the
per-layer partition with durable execution; `use − partition-only` includes the dispatch
change and the consequent sampled trajectory. Pair qualification and default changes remain
subject to S12j's gates. On `deepseek-pair`, pair decode uses S13e's fused publication, which
selects the partition inside the publish launch; `partition-only` has no separate launch to
price there, so the Program refuses it with two helpers (`durable` and `use` remain).

**One-helper P5 attribution (2026-12-02).** RTX 5090 and R9700 at `0000:13:00.0`, CUDA 13.1,
HIP `gfx1201`, GSQ-RCO Coder and IQ4_NL Engram. Static S12n flex placement at 1,572,864 KV
tokens, 1,100-token input cap, 32 parity steps and 192 speed rounds per batch, p-less 1.5.
Separate ABBA processes over 12 S7b code and 12 S12c prose streams; each contrast is the change in
mean aggregate decode tok/s between the two pairs of arms (no prefill). All processes
reported 23,524,300,800 primary bytes, 32,494,325,760 helper bytes, 10,018,068,480 host bytes,
and 120 seeded mirrors; all passed their P5 parity gates. The `durable` and `partition-only`
Distance JSON fingerprints matched in each panel, not a bitwise cross-process proof. The
`use` fingerprints differed from `partition-only`, as expected when sums and routing change.

| Panel and contrast | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|
| Code: `durable` → `partition-only` | −1.46% | −1.25% | −0.94% | −0.79% |
| Prose: `durable` → `partition-only` | −0.56% | −0.29% | −0.19% | −0.40% |
| Code: `partition-only` → `use` | +5.47% | −4.61% | +0.26% | +1.53% |
| Prose: `partition-only` → `use` | +14.30% | +1.02% | −1.19% | −5.31% |
| Code: `use` → live refill | −0.14% | +4.97% | −6.18% | −2.77% |
| Prose: `use` → live refill | −0.03% | −1.54% | −0.23% | +4.20% |

Partition overhead is measurable but smaller than the dispatch/trajectory swing at several
shapes. That swing can improve or degrade throughput; a launch-only explanation of S12n's
served result is insufficient, and these P5 contrasts do not decompose served throughput.
Live arms issued 24 slices per batch; held arms issued zero. Each live batch starts from the
preceding batch's flex state, so these sequential results include changes in placement and
trajectory, not isolated DMA service. No dispatch bypass or default change follows.

**CPU review evidence (2026-12-02).** Release `-Werror` builds with HIP on and off, CUDA 13.1
(`sm_120a`) and HIP `gfx1201`. The 13 focused HIP-build and six CUDA-only-build CPU cases
passed with devices hidden. The sorted search matched exhaustive enumeration on synthetic
full-model placement epochs with fixed mirrors and cases where copy payback changes which
exchange wins; singleton tests cover per-slot first-packet creation and removal.
The pair mock covers every directed decision, all three copy edges, reversal with slot reuse,
stale plans, delayed completion, peer refill, flex exclusion/rebind, and no publication after
source or destination checksum failure, deadline or table fault. The existing exact partition
and Flash-Next offload CPU tests passed. No two-helper GPU qualification has run.

On one Ryzen 9 7950X3D core, GCC 13.3 `-O3`, 350 synthetic full-model searches per arm (40 layers
× 192 experts, evenly split; first-packet terms disabled for a like-for-like comparison),
decode search median fell from 1.52–1.53 ms to 42 µs and idle search from 3.10–3.11 ms to 72 µs,
with matching selected pairs. This times the search only, not the full observation or movement
boundary.

#### S11a adaptive expert residency

**S11a result (K12)** (2026-11-30, RTX 5090 and one R9700 at `0000:13:00.0`, CUDA 13.1,
HIP-enabled build; GSQ-RCO Coder base and DSpark companion, 4 GiB Engram RAM):

- Merge candidate for **opt-in** `--expert-residency adaptive`, with or without the helper.
  It uses the shared record-class mover (§4.5), including idle settlement. Keep static as the
  default: moving an expert across the helper's BF16 partial boundary can change greedy output
  even though the record bytes and the model envelope are preserved, and the served matrix does
  not show a wall-throughput win in every code cell.
- The routed-set counter matched the exact oracle at 1–4,096 columns and passed memcheck and
  racecheck. Flash-Next's directory, policy and mover CPU tests passed, as did its helper
  scripted, policy and schedule modes, helper smoke (including a 64-column K7 verify round),
  and the real Engine suite with `--with-helper --adaptive`. The DeepSeek helper adaptive
  Engine passed cancellation, admission, constrained output and DSpark cases. The `-Werror`
  build, changed-line clang-tidy and OpenAI/Anthropic schema tests passed.
- P5 scripted P↔RAM moves gave bit-identical logits, with and without the helper. H↔RAM moves
  gave mean KL 0.00147 and top-1 0.969 one way, and bit-identical logits on return. All 7,680
  records and their tables passed the settled checks. Policy-driven P5 (half-life 65,536,
  hysteresis 1.0) passed both placements: graph/eager bit-identical, batched and verify within
  the route floor, zero sampling mismatches. It completed 477 P↔RAM exchanges without the
  helper and 22 with it before the final drain. The adaptive helper Engine also completed live
  H↔RAM exchanges. The helper's large RAM-pool registration succeeded on the tested layouts.
- P3 helper adaptive decode passed the full model gate across eight 1,024-token panels:
  mean KL 0.02226, p99 0.4066, top-1 0.9644 against the matched FP8 envelope
  0.03426 / 0.5463 / 0.9523. After initial helper mailbox layer deadlines (`code=2`), the
  panels completed across several fresh Program instances. The timed forced decode ran at
  100.7–108.0 tok/s per panel; this is not a paired static comparison or an isolated Op timing.
  Static serving also hit mailbox deadlines. A KFD userptr restore warning coincided with one
  P3 failure; the failures do not establish an adaptive-only regression.
- Served OpenAI chat, p-less 1.5, same code/prose panels as S7c (`out/tmp-s7c/gap/client.py`),
  seed 42 plus row, 512 output tokens per request except repeated 768-token C1 prose waves
  immediately after coding. Each cell is **static → adaptive aggregate tok/s** (wall time
  including prefill); parentheses give **token-weighted per-request decode tok/s**, excluding
  prefill. These are single waves except C1 prose: median of the last three of six waves with
  the helper, and last of three without it. The static non-speculative C8/C12 prose cells and
  both DSpark C12 code and prose series used fresh servers after earlier mailbox faults; the
  DSpark prose series followed C12 code.

  | Helper workload | C1 | C4 | C8 | C12 |
  |---|---:|---:|---:|---:|
  | No speculation, code | 81.5 → 89.7 (86.4 → 95.5) | 185.7 → 222.6 (52.5 → 64.6) | 262.3 → 327.7 (39.2 → 51.5) | 251.2 → 394.2 (24.8 → 43.5) |
  | No speculation, prose | 36.5 → 92.6 (36.6 → 93.4) | 82.1 → 161.0 (20.7 → 41.3) | 82.2 → 257.5 (10.4 → 33.5) | 106.2 → 313.6 (9.0 → 27.5) |
  | Adaptive DSpark, code | 84.5 → 88.9 (91.1 → 97.2) | 165.9 → 97.3 (49.3 → 64.0) | 141.3 → 267.9 (20.4 → 43.7) | 256.8 → 260.4 (27.9 → 28.6) |
  | Adaptive DSpark, prose | 29.7 → 82.4 (29.9 → 85.2) | 52.3 → 104.0 (14.6 → 29.4) | 76.6 → 114.2 (11.0 → 17.5) | 94.0 → 170.6 (8.9 → 17.2) |

  | Primary-only workload | C1 | C8 |
  |---|---:|---:|
  | No speculation, code | 30.0 → 30.2 (32.2 → 32.5) | 53.0 → 60.4 (7.5 → 8.7) |
  | No speculation, prose | 17.6 → 33.4 (17.7 → 33.9) | 31.4 → 45.4 (4.0 → 5.9) |
  | Adaptive DSpark, code | 23.8 → 25.0 (25.4 → 26.8) | 42.3 → 48.3 (6.1 → 7.1) |
  | Adaptive DSpark, prose | 13.8 → 26.0 (13.9 → 26.9) | 23.1 → 29.4 (3.3 → 4.2) |

  After the code-to-prose switch, adaptive C1 decode ran at 49.6, 77.9, 89.5 and 93.4 tok/s over
  its first four waves. The fourth was near the code rate, ending 42 s and 3,072 output tokens
  after the switch; its rate is measured over the entire 768-token wave. Epoch-end mapped
  lookups dropped from a peak of 3,492 per 64 rounds in the first wave to mostly hundreds in
  later waves. This is settling on the repeated C1 prompt, not a general prose convergence
  guarantee. With DSpark, the sixth adaptive C1 prose wave reached 91.2 tok/s. At C4–C12, the
  helper prose waves improved over static but still lagged code in decode. The DSpark C4
  adaptive-residency code wave had 12.5 s max TTFT versus 1.5 s static despite higher decode
  speed, so its lower wall throughput is not a decode slowdown. Without the helper, adaptive
  residency narrowed the prose gap, but DSpark remained slower than plain decode in all four
  matched cells for either residency mode (K11). The completed matrix qualifies the opt-in
  feature for this workload; single-wave gains do not establish sustained helper service.

#### M1 integration qualification (2026-12-01)

Merged S11a's opt-in adaptive residency and shared mover, and cherry-picked the S11d CUDA IQ
lookup-grid alignment fix and exact lane-codec test. Static remains the default. S10a still
validates two-address topology and refuses two-helper execution before allocating device state.
The rejected S11d/e/g/h kernel candidates are not in the resulting tree; §8.3 records their results.

- **Build and unit tests.** The full Release `-Werror` build passed in `/build/deepseek-v41`
  (CUDA 13.1, RTX 5090 `sm_120a`; HIP-enabled for one gfx1201 R9700). Changed clang-tidy against
  `d62f5fa7d` reported zero diagnostics, and pre-commit passed. The fast CTest selection had
  215 passes and one prerequisite skip (27B DFlash load-plan artifact unavailable). CUDA memcheck
  and racecheck were clean on the IQ route-partition/count and exact lane-codec tests.
- **DeepSeek P3.** Teacher-forced helper decode passed all eight 1,024-token panels in both
  static and adaptive mode. Against the exact oracle, both measured mean KL 0.02261, p99 KL
  0.43568 and top-1 agreement 0.96472. The matched FP8 reference envelope measured
  0.03426 / 0.54627 / 0.95227. The adaptive run completed 37 primary↔RAM exchanges.
- **DeepSeek P5.** On the twelve coding panels, adaptive runs with and without the helper had
  bit-identical graph/eager logits from the same residency, batched and verify logits within
  the route floor, zero sampling mismatches, and all 7,680 settled records verified. The
  scripted helper case completed seven primary↔RAM exchanges with exact logits, then seven
  helper↔RAM exchanges with mean KL 0.00074 and full top-1 agreement on 32 positions. The
  reverse exchanges restored exact logits and passed every record check.
- **Engine.** DeepSeek passed with the DSpark companion: primary-only static, helper static
  and helper adaptive, including cancellation, admission, constrained output and speculation.
  The adaptive Engine completed live helper↔RAM exchanges. Flash-Next passed the full
  helper/adaptive Engine suite and its scripted movement, policy and schedule cases; these
  exercised copies between all three locations, verification and in-flight KV reclaim.

The regressions used about 44 minutes of locked GPU jobs, excluding waits. They are correctness
checks, not new speed measurements, and do not close the intermittent helper mailbox deadline
issue observed during S11a.

#### M2 integration qualification (2026-12-01)

S11k merged without conflicts: the compact mHC coefficient retile (`2bffe868c`) and fused
compact grouped Q5_K output quantization (`9d33f43e3`) run on the M1 integration, with S11a
adaptive residency and S10a topology unchanged. The S11k speed measurements and rejected
experiments are recorded in §8.3; M2 ran correctness only.

- **Build and Ops.** All Release targets, including benchmarks, built with `-Werror` (CUDA
  13.1, RTX 5090 `sm_120a`, HIP-enabled for one gfx1201 R9700). The 23 host checks,
  clang-tidy against the M1 base `43af36ed4` (32 translation units, zero diagnostics), and
  pre-commit passed. The fast CUDA/HIP CTest selection had 215 passes and one skip (27B
  DFlash load-plan artifact unavailable). The mHC, grouped linear, S8/A8 linear and linear
  pair, and I8G32 quantization tests passed memcheck and racecheck.
- **DeepSeek P3.** Both static and adaptive helper decode passed all eight 1,024-token
  panels. Mean KL, p99 KL and top-1 agreement against the exact oracle were
  0.02261 / 0.43568 / 0.96472 in both modes, against the matched FP8 envelope of
  0.03426 / 0.54627 / 0.95227. Adaptive residency completed 37 primary↔RAM exchanges.
- **DeepSeek P5.** Adaptive runs on twelve coding panels, with and without the helper and
  `--speed-rounds 0`, had bit-identical graph/eager logits at matched residency, batched
  and verify logits within the route floor, and zero sampling mismatches. Both verified
  all 7,680 settled records after completing 12 and 313 primary↔RAM exchanges, respectively.
- **Engine.** The real suite with the DSpark companion passed primary-only static, helper
  static and helper adaptive, including cancellation, admission, constrained output and
  greedy and p-less DSpark. The adaptive helper run completed live helper↔RAM exchanges.

The regression jobs took about 44 minutes of GPU time, excluding lock waits. No helper
mailbox deadlines occurred in M2; this does not close the intermittent S11a issue.

#### M3 final served qualification (2026-12-01)

RTX 5090 and one R9700 at `0000:13:00.0`, CUDA 13.1 in `ninfer-builder-dual-gpu`.
`vm.compaction_proactiveness=0` on the host. Both GPU locks and the build lock were held
throughout the comparison, including startup and shutdown. Flash-Next prose ran first, then
DeepSeek code and prose on the same server, then Flash-Next code on a fresh server. This
reverses model order by panel while preserving DeepSeek's code-to-prose transition.

- **DeepSeek:** M2 binary `/build/deepseek-v41/apps/ninfer-serve` (unchanged by the S11b docs
  merge), base GSQ-RCO Coder, `--spec none`, `--expert-residency adaptive`, external IQ4_NL
  Engram with its default 4 GiB RAM tier, 12 lanes, 8,192 context, auto KV (98,304 tokens).
- **Flash-Next:** `/build/serve-maxlen/apps/ninfer-serve` and the production arguments in
  `out/sol/serve/start-flash-next-serve.sh`, including adaptive residency and DFlash2. Both
  models used owned port 18743; Flash-Next's two telemetry files were disabled for this run.

One non-streaming OpenAI chat wave per cell from `out/tmp-s7c/gap/client.py`, thinking on,
p-less at temperature 1.5, seed 42 plus row. Each request had a 512-token cap, except C1 prose
at 768. Cells are **aggregate tok/s / per-request decode tok/s / max TTFT (s)**. Aggregate
counts actual completion tokens over client wall time, including queueing and prefill. Decode
is total reported decode tokens divided by summed per-request decode time, as in S11a, not
the compact-round rate in S11b. Every request returned HTTP 200; Flash-Next C8 prose was the
only wave below its total output cap (3,946 of 4,096 tokens).

| Panel | C | DeepSeek | Flash-Next production |
|---|---:|---:|---:|
| Code | 1 | 90.6 / 96.5 / 0.348 | 266.8 / 296.5 / 0.187 |
| Code | 4 | 230.4 / 67.2 / 1.274 | 565.1 / 193.9 / 0.566 |
| Code | 8 | 331.1 / 52.2 / 2.559 | 766.7 / 118.3 / 0.742 |
| Code | 12 | 396.4 / 43.8 / 3.821 | 928.5 / 94.3 / 0.800 |
| Prose | 1 | 53.6 / 53.9 / 0.084 | 196.9 / 200.3 / 0.053 |
| Prose | 4 | 139.1 / 35.5 / 0.301 | 575.4 / 163.7 / 0.148 |
| Prose | 8 | 244.6 / 31.6 / 0.577 | 743.6 / 109.4 / 0.205 |
| Prose | 12 | 310.8 / 27.1 / 0.896 | 948.9 / 92.4 / 0.260 |

**C1 prose discrepancy.** S11b used the same prompts, but reported 45.4 aggregate / 46.0
decode tok/s from fresh, 300-token runs with seed 1000. S11a used seed 42 and reported the
settled median of repeated 768-token waves after code (92.6 aggregate / 93.4 decode); its
first such wave was only 49.3 / 49.6. M3's first wave with S11a's seed and cap still measured
53.6 / 53.9. After the prose panel and two more 768-token warm-up waves on the same prompt,
the same resident server delivered **96.9 / 97.9 / 0.083**, with no prompt tokens reused.
Pinned-tail lookups peaked at 3,397 per 64 rounds on the first wave and fell to mostly low
hundreds on the repeat. The cold-versus-settled expert placement explains the gap; increasing
the output cap alone did not reproduce the settled rate, and the two records did not use
different prose panels. The repeat is prompt-specific, not a general prose speed guarantee.

The locked run took 4 min 16 s excluding waits, including idle checks, startup and shutdown.
No mailbox deadlines occurred or required retries. The intermittent helper failure remains
open; this single-wave matrix is not a reliability qualification. Flash-Next led every cell;
DeepSeek delivered 34–43% of its aggregate code rate and 24–33% of its aggregate prose rate.
DSpark remains off for this one-helper configuration.

#### S12c mHC coefficient overlap (2026-12-01)

Keep the captured decode/verify fork in §4.1. The two coefficient calls per layer each join
before the residual write that consumes their output and overwrites their input. Both calls
reuse one private scratch region (9.6 kB plus alignment at most); the attention and MoE scratch
still alias only on the main stream. Eager and prefill keep the serial schedule. No kernel or
precision boundary changed.

All timing compared `e434acd66` and the fork candidate on RTX 5090 (CUDA 13.1), taking both GPU
locks and the build lock across each ABBA. The Op check used 150 cold-L2 graph samples per leg
at T = 1/4/8/12. Forking reduced total coefficient-plus-projection time in all 16 cases by
2.0–8.2 µs. At T = 1, `q_a|kv`, `q_b`, shared gate/up and shared down saved 4.2, 6.1, 8.2 and
5.9 µs. Nsight node timing put the GEMV durations at 10.94 → 10.91, 24.06 → 25.09,
19.70 → 19.68 and 9.15 → 9.50 µs, respectively. Across all widths the largest GEMV slowdown
was 2.51 µs (shared down at T = 8), less than the combined savings there. The cache flush also
cools the residual, unlike a model layer; Program and served rates control the decision.

**P5 Program decode.** One adaptive R9700 helper (`0000:13:00.0`), base Coder artifact, external
IQ4_NL Engram with its 4 GiB RAM tier, 128 p-less 1.5 timed rounds per batch. Twelve S7b coding
panels and twelve public-domain prose excerpts (Gutenberg), with 1,100-token base prompts and
32 parity steps. Figures are aggregate tok/s, means of the two legs per build. Both individual
candidate legs exceeded both baselines in every cell.

| Panel | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|
| Code | 110.97 → 116.75 (+5.21%) | 291.97 → 299.02 (+2.42%) | 427.99 → 436.62 (+2.02%) | 526.41 → 534.02 (+1.44%) |
| Prose | 87.00 → 90.44 (+3.95%) | 176.35 → 178.97 (+1.48%) | 237.64 → 240.45 (+1.18%) | 306.87 → 309.88 (+0.98%) |

At B1 the Program saves **0.446 ms/token on code and 0.436 ms/token on prose**. Graph/eager logits
were bit-identical at B1, B4 and B2/W4; all non-timing summary fields, including placement byte
counts and adaptive movement counts, matched between builds within each panel family. The prose
B2/W8 comparison against solo scored 53/56 top-1 (94.64%, below the 95% gate) on both baseline
and candidate in both legs, with mean KL 0.00694. This is a baseline cross-route miss, not a
fork-versus-eager mismatch. All other P5 gates passed. The independent mHC and LinearPair FP64
suites passed. The primary-only real-artifact Engine test passed, including constrained JSON and
tool output through the grammar graph, with and without DSpark.

**Served decode.** Same helper and adaptive mode, `--spec none`, 12 lanes, 8,192 context, auto KV,
S7c OpenAI chat panels, p-less 1.5, seed 7711. Each leg started a fresh server, ran matched warm
waves, then three 300-token waves. Warmup was three 512-token waves for code; for prose it was
eight 768-token waves at C1, twelve 512-token waves at C8 and eight 512-token waves at C4/C12.
The results describe those repeated prompts after fixed warmup, not a general residency plateau.
Every wave returned HTTP 200 and met its token cap. Each cell gives leg medians in ABBA order,
with the relative change between the means of the two legs per build. Decode sums the request
decode rates; HTTP includes prefill and queueing. Units are aggregate tok/s.

| Panel | C | Decode | HTTP |
|---|---:|---:|---:|
| Code | 1 | 113.9 / 119.6 / 119.6 / 113.9 (+5.0%) | 102.2 / 106.7 / 106.7 / 102.1 (+4.5%) |
| Code | 4 | 306.4 / 314.4 / 314.4 / 306.4 (+2.6%) | 233.7 / 238.2 / 238.4 / 233.8 (+1.9%) |
| Code | 8 | 468.0 / 481.6 / 485.6 / 470.4 (+3.1%) | 317.7 / 323.6 / 325.6 / 318.7 (+2.0%) |
| Code | 12 | 571.2 / 582.0 / 579.6 / 570.0 (+1.8%) | 360.5 / 365.8 / 364.9 / 360.9 (+1.3%) |
| Prose | 1 | 108.8 / 113.5 / 113.5 / 108.2 (+4.6%) | 106.5 / 111.1 / 111.0 / 105.9 (+4.6%) |
| Prose | 4 | 242.8 / 253.2 / 248.0 / 244.0 (+3.0%) | 230.3 / 239.9 / 234.9 / 231.5 (+2.8%) |
| Prose | 8 | 356.8 / 362.4 / 362.4 / 349.6 (+2.6%) | 325.1 / 330.4 / 330.5 / 319.8 (+2.5%) |
| Prose | 12 | 411.6 / 417.6 / 411.6 / 411.6 (+0.7%) | 368.5 / 374.6 / 370.0 / 369.0 (+1.0%) |

Both candidate decode legs exceeded both baseline legs in seven cells; prose C12 was a tie in
one pair. No standalone prefill speed claim. Total locked GPU jobs: 86 min 39 s, including the
final P5 parity recheck, excluding waits and pre-run idle checks.

**S12g outcome:** Neither R9700 gate/up candidate passed the routed Op gate, so no speed path
changed and neither advanced to P5 or served A/B. The
[C12 helper trace and Op results](#s12g-r9700-iq-chain) separate IQ busy time from launch gaps.

#### M4 integration qualification (2026-12-02)

Merged S12a profiling, S12b telemetry, S12c mHC coefficient overlap, S12d Engram gather
overlap through `32d64a8e7`, S12g HIP comment corrections and results, S12h dense bandwidth
results, and the S12k C16/3M experiment record, in that order. The only conflict was in this plan;
both records were kept. The merge `c5f0bd434` excludes later S12d commits and C16 experiment code.
The tested head `b8988dff4` separately gates P5's scripted expert exchanges on HIP, fixing a
non-HIP link failure already present at the integration base. The non-HIP product CLI rejected
helper-free `--expert-residency adaptive` on the Coder artifact; P5's refusal matches that contract.

- **Build and unit tests.** Full Release builds with and without HIP passed with `-Werror`
  in `ninfer-builder-dual-gpu` (`/build/deepseek-m4` and `/build/deepseek-m4-nohip`; CUDA 13.1.115,
  RTX 5090 `sm_120a`, one gfx1201 R9700 at `0000:13:00.0`). Changed clang-tidy against
  `e434acd66` covered 38 translation units with no diagnostics. Pre-commit and all 23 host checks
  passed, including the DeepSeek grammar suite. `run-unit-tests.sh --fast` in the HIP build,
  split by device use, had 215 passes and one skip (27B DFlash load-plan artifact unavailable).
  The Flash-Next KV tier test needed a shorter `TMPDIR` under the build volume and passed there.
- **DeepSeek P3.** Both helper residency modes (static and adaptive) passed all eight teacher-forced
  1,024-token panels. Mean KL, p99 KL and top-1 agreement against the exact oracle were
  0.02261 / 0.43568 / 0.96472 in both modes, against the matched FP8 envelope of
  0.03426 / 0.54627 / 0.95227. Adaptive residency completed 37 primary↔RAM exchanges.
- **DeepSeek P5.** Both adaptive runs on twelve coding panels (`--speed-rounds 0`) had bitwise
  graph/eager agreement at matched residency, batched and verify logits within the route floor,
  and zero sampling mismatches. Both verified all 7,680 settled records after 14 primary↔RAM
  exchanges with the helper and 313 without. With timing enabled, the helper run reported 672
  valid captured decode/verify forwards and no invalid records.
- **Engine and Flash-Next parity.** The DeepSeek real suite with the DSpark companion passed
  primary-only static, helper static, and helper adaptive, including admission, cancellation,
  constrained JSON and tools, and greedy and p-less DSpark. The adaptive run completed live
  helper↔RAM exchanges. Flash-Next's adaptive helper Engine suite passed and moved records between
  the GPUs. Its C4/K3 fixed-work `lanes-time` smoke produced all four lane count digests, a packet
  digest, and 64 valid two-sided timing records.

The locked GPU jobs took 33 min 37 s, excluding idle checks and lock waits. The last job ended
before 06:00 CST. These are correctness regressions, not speed or mailbox reliability
qualification; no model run hit a mailbox deadline.

#### S13a captured index and Engram overlap (2026-12-02)

Keep the index and Engram projection forks in §4.1. In the captured graph the Engram projection
stream waits on each module's S12d upload; the residual gate and index consumers stay on the
primary stream. The projections reuse one activation scratch region and keep two distinct FP32
outputs, about 20.4 MB total at 96 verify columns. The index branch needs no extra device scratch.
There are no model arithmetic, mailbox, or eager/prefill device schedule changes. The schedule
is independent of helper count; the timed qualification uses one helper.

**Screen.** RTX 5090 (CUDA 13.1), base GSQ-RCO Coder artifact, 32 layers per cold-L2 graph,
80 replays per ABBA leg. Compared separately at T = 1/4/8/12, the shared, index and Engram graphs
saved **269/338/364/427**, **39/45/51/55** and **14/11/11/15 µs** per chain respectively. The
shared chain included router, route formation, partition and local IQ with resident records,
not a live mailbox or host-tail fetch. All three advanced to P5 on `7245f94fd`. One adaptive
R9700 (`0000:13:00.0`), external IQ4_NL tier with 4 GiB in RAM, 12 coding panels or 12
public-domain prose excerpts, 1,100-token base prompts, 32 parity steps, and 96 p-less 1.5
speed rounds per batch. Each ABBA used the same binary and identical layout. Changes in
aggregate tok/s:

| Schedule | Code B1/B4/B8/B12 | Prose B1/B4/B8/B12 |
|---|---|---|
| Shared expert | +0.07% / −0.42% / −0.10% / +0.03% | −1.81% / +0.33% / +0.62% / +1.04% |
| Index | +0.41% / +0.25% / +0.28% / +0.17% | +0.34% / +0.19% / +0.22% / +0.16% |
| Engram | +0.41% / +0.15% / +0.07% / +0.08% | +0.66% / +0.57% / +0.06% / −0.07% |

The shared-expert fork did not pay at B1 with the real helper: code was flat and prose
regressed. It was removed rather than inferring a win from the local chain or the B12 prose cell.

**Composed P5.** Same workload and hardware on integration `b8988dff4` with the S12d feeder.
The control kept the same allocation and placement but disabled the two device forks. The data
measure their combined scheduling gain with S12d, not each fork's marginal gain after S12d or
its scratch cost relative to the stock binary. Means of the two legs per schedule, aggregate
tok/s:

| Panel | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|
| Code | 117.44 → 118.19 (+0.64%) | 309.62 → 311.23 (+0.52%) | 447.52 → 448.71 (+0.27%) | 543.04 → 546.22 (+0.59%) |
| Prose | 86.23 → 86.61 (+0.45%) | 190.08 → 190.79 (+0.37%) | 244.71 → 245.54 (+0.34%) | 316.25 → 315.53 (−0.23%) |

All P5 legs passed. The composed graphs captured and instantiated, with bit-identical graph and
eager logits at B1/B4 and B2/W4; all non-speed summary fields, including residency movement,
matched within each ABBA. The real-artifact primary-only Engine test on the DSpark companion
passed, including constrained JSON and tools through the grammar graph and speculative
verification. HIP and non-HIP Release builds passed.

**Served decode.** Unlike the fixed-layout P5 control, the baseline was the unmodified
`b8988dff4` executable, so this comparison includes the allocation's effect on placement.
One adaptive R9700, `--spec none`, p-less 1.5, seed 7711, 12 lanes, 8,192 context and automatic
KV. Each fresh server ran S7c OpenAI chat panels with three 512-token warmup waves at C1/C4 or
two at C8/C12, then three 300-token timed waves. Every wave returned HTTP 200 and met its cap.
The table gives ABBA leg medians in aggregate tok/s; HTTP includes prefill and queueing.

| Panel | C | Decode | HTTP |
|---|---:|---:|---:|
| Code | 1 | 120.0 / 120.6 / 120.6 / 120.0 (+0.50%) | 107.1 / 107.5 / 107.5 / 107.0 (+0.42%) |
| Code | 4 | 321.2 / 325.6 / 325.6 / 321.2 (+1.37%) | 242.2 / 244.5 / 244.7 / 242.2 (+0.99%) |
| Code | 8 | 481.6 / 488.8 / 494.4 / 487.2 (+1.49%) | 324.2 / 327.0 / 329.6 / 326.3 (+0.94%) |
| Code | 12 | 592.8 / 596.4 / 592.8 / 589.2 (+0.61%) | 369.9 / 371.6 / 370.3 / 368.9 (+0.42%) |
| Prose | 1 | 106.0 / 106.4 / 106.0 / 105.1 (+0.62%) | 104.1 / 104.4 / 104.0 / 103.0 (+0.63%) |
| Prose | 4 | 240.0 / 240.4 / 241.2 / 242.0 (−0.08%) | 228.1 / 229.0 / 229.6 / 230.6 (−0.02%) |
| Prose | 8 | 312.8 / 317.6 / 324.8 / 319.2 (+1.65%) | 293.8 / 297.3 / 304.0 / 299.2 (+1.40%) |
| Prose | 12 | 391.2 / 396.0 / 385.2 / 392.4 (−0.31%) | 359.0 / 363.6 / 354.5 / 359.5 (−0.06%) |

The code C1/C4/C8 decode gains cleared both baseline legs; C12 tied one baseline. The prose
C1/C8 means improved, with overlap or a tie between individual legs; C4 and C12 do not show a
clear change. These results describe fixed-warmup waves, not a general residency plateau. All
speed steps held both GPU locks and the build lock. Total locked GPU jobs: about 100.5 minutes
including Engine correctness, excluding waits and idle checks.

#### S13b R9700 IQ launch and down epilogue (2026-12-02)

Keep the three-launch helper IQ path. The single-launch decode schedule and the standalone down
merge optimization both failed the routed Op speed gate. Neither advanced to P5 or served A/B.

**Dispatch and down attribution.** Using ROCm core-10.0 on the R9700 (`gfx1201`), `rocprofv3`
measured 6.24–6.28 µs from node end to successor start in a graph of three dependent single-wave
word increments. Exact readback passed. In the routed B8/B12 IQ chain the group→gate/up edge was
6.2–6.3 µs and gate/up→down was 10.7–10.9 µs. The first gap exists without IQ arithmetic; the
loaded second edge adds about 4.5 µs. These are profiled timings, not a hardware lower bound or
an estimate of unprofiled decode savings.

An ABBA variant retained the down projection and weighted FP32 contribution stores but omitted
its merge and BF16 stores, including inactive-row stores. Down busy time fell by 5.4–14.3% at
B1 and by 2.8–4.4% for IQ2_XXS and IQ2_XS at B8/B12. For IQ1_M at B8/B12 it changed by −0.3%
to +2.1%; at B12 the full down kernel still took 18.6–19.8% more time per useful record byte than
gate/up. The epilogue is not the source of that wide IQ1_M gap.

**Routed chain gate.** Baseline `7245f94fd`. The public Op bench rotated eight fixed Zipf-like
routings, six routes per token before ownership masking, and timed chains of 48 calls in one
HIP graph without a profiler. Both GPU locks and the build lock covered each ABBA. Each cell is
percent change in latency between the means of the two leg medians, at **30% / 57% helper
ownership**. The 30% cells represent a smaller per-helper load, not a physical two-helper run.

| Candidate | Codec in both projections | B1 | B4 | B8 | B12 |
|---|---|---:|---:|---:|---:|
| One launch | IQ1_M | +18.4 / +15.8 | +7.4 / +12.9 | +12.9 / +14.4 | +13.2 / +15.6 |
| One launch | IQ2_XXS | +3.1 / +3.1 | +2.8 / +6.1 | +7.8 / +8.7 | +9.1 / +10.2 |
| One launch | IQ2_XS | +6.1 / +2.8 | +2.9 / +9.3 | +6.9 / +9.1 | +7.9 / +11.6 |
| Down epilogue | IQ1_M | −1.1 / −0.6 | +1.1 / +1.2 | −0.2 / 0.0 | −0.1 / 0.0 |
| Down epilogue | IQ2_XXS | −1.1 / −0.3 | +2.3 / −0.2 | +1.0 / +0.2 | −0.2 / +0.1 |
| Down epilogue | IQ2_XS | −1.8 / −0.6 | −0.8 / +0.3 | 0.0 / 0.0 | −0.4 / 0.0 |

The **one-launch** candidate makes the first claimant group the routes, then uses one counter to
claim all gate/up row blocks before any down row block. A down block waits only on already
claimed producers of its item, so progress does not require co-residency. It retains A8 casts,
K ranges, LDS-staged activations and BF16 merge. The 16-wave workgroup executes down with 12
compute waves and carries the larger gate/up resource footprint into that phase. Even after
removing both graph edges, both candidate legs lost to both baselines in all 24 cells; for
57%-owned IQ1_M, B12 rose from 486.69 to 562.64 µs. This tests launch removal at normal routed
widths, unlike K4's T=1 grouping bypass, K5's global WMMA A fragments or S12g's gate/up
split-wave and narrower W8 arithmetic variants.

The **down epilogue** candidate keeps all three launches. Grouping emits a route-slot mask for
an ordered multi-route merge without re-reading expert IDs. At item caps up to eight, tokens
with a single active route write BF16 directly, and all-singleton items bypass merge barriers.
The small B1 wins do not extend to wide batches: all B8/B12 changes lie between −0.4% and +1.0%,
and the 30%-owned IQ2_XXS B4 result regressed. Do not retain it as a wide-decode improvement.

**Checks.** Each revision built with `-Werror` and passed the host mailbox-word and DeepSeek
placement tests, plus the 336 synthetic and 144 real-artifact FP64 Op cases on gfx1201. The first
persistent qualification used a 1.5 s device wait watchdog; its speed binary did not. The down
epilogue test compared every BF16 bit against the wide route with mixed single/multiple routes,
an all-singleton W8 item, and signed zero. ROCm device ASan was unavailable on this setup; a
single-CU progress test was deferred. Locked GPU jobs totaled 5 min 35 s, excluding waits. No
product code changed.

#### S13c mailbox control, request transport and L2 prefetch (2026-12-02)

No product change. The CUDA control nodes are not launch-bound, the isolated R9700 request payload
cost falls short of the transport residual, and even an optimistic L2 overlap estimate misses the
C8/C12 gate. The measurements use the RTX 5090 (CUDA 13.1) and, for transport, the one installed
gfx1201 R9700 (`0000:13:00.0`, ROCm 7.15 runtime API 71526333). New timings held both GPU locks
and the build lock; locked jobs took 52 s including the profiler retry. Transport floors and
acquire windows have not been measured with two helpers.

**Mailbox control (item 3).** Complete C1/C8 CUDA Graphs in the K15/S12a code and prose Nsight
captures (static and adaptive helper runs). Divide the sum of a node's duration by the sum of
its spacing from its own start to the immediately following graph node's start. The S12a
adaptive code medians and the fill range across eight cells are:

| Node | C1 duration / spacing (µs) | C8 duration / spacing (µs) | Fill |
|---|---:|---:|---:|
| Top-six selection | 5.408 / 5.504 | 5.504 / 5.600 | 98.3–98.4% |
| Partition | 2.208 / 2.304 | 3.104 / 3.200 | 95.8–97.3% |
| Publish | 3.136 / 3.200 | 3.680 / 3.776 | 97.1–97.8% |
| Join | 1.120 / 1.216 | 1.184 / 1.280 | 91.3–92.0% |

All four exceed the 80% execution-bound threshold, with only 0.06–0.10 µs median gap per node.
This rules out building the proposed fusion as a launch-spacing fix. It does not rule out an
arithmetic or data-movement improvement, or establish the timing of the two-bank graph.

**Request transport (item 4).** Archived S12a ROCprof `import_packet` minima were 8.72–8.76 µs
at W1 and 11.52–12.12 µs at W8 over complete graphs (code and prose). There is no W4. In S12g the
W9–12 grid-class minima were 13.04–14.36 µs; restricting to the last 439 verified C12 rounds per
panel gives 88.16 µs (prose) and 126.80 µs (code). The archives do not record compact counts or
whether the requests were published before import. They cannot determine the ready floor.

A synthetic transport run used unchanged mailbox kernels and the DeepSeek A8 request layout
(5,808 B per compact column). CUDA finished publishing all 40 slots before HIP submission, so
publication was guaranteed. Skip/Full/Full/Skip used the same import grid; each leg measured
16 rounds after two warmups and checked exact compact count and all four payload planes. The
minimum and median are kernel durations pooled across the two legs of each kind:

| Width | Ready Skip min / median (µs) | Ready full min / median (µs) | Full − Skip, min / median (µs) |
|---|---:|---:|---:|
| 1 | 7.16 / 8.68 | 12.52 / 13.40 | 5.36 / 4.72 |
| 4 | 7.16 / 8.72 | 13.56 / 15.12 | 6.40 / 6.40 |
| 8 | 7.28 / 9.00 | 15.20 / 17.42 | 7.92 / 8.42 |
| 12 | 7.20 / 8.92 | 18.24 / 20.20 | 11.04 / 11.28 |

The existing CTA0 entry-to-match clock measured a 6.36–6.48 µs floor, including ingress, first
poll and the acquire fence. The additional 5–11 µs is exposed payload work on a ready packet
(read plus staging), not 25–31 µs of bulk PCIe reads. The remainder is not a measurement of
poll granularity: it includes other request and response work and propagation. Replacing only
bulk request reads is not a supported explanation or remedy for the whole residual.

**Attention cache (item 5).** The existing S11/S12h public-Op benches, same Op and shape per
leg, compared a single replayed weight set with a 32-distinct-weight chain in ABBA order. Times
are means of the per-leg medians (warm / cold in µs, then cold-to-warm ratio):

| Projection | T = 1 | T = 8 |
|---|---:|---:|
| `q_b` | 13.62 / 20.09 (1.48×) | 14.02 / 20.40 (1.46×) |
| `output_b` | 12.36 / 20.20 (1.64×) | 14.44 / 20.51 (1.42×) |
| `output_a` (grouped, fused I8G32 epilogue) | 8.45 / 16.25 (1.92×) | 10.38 / 16.45 (1.58×) |
| `q_a\|kv` | 6.26 / 8.26 (1.32×) | 6.36 / 8.37 (1.32×) |

A second ABBA replayed the 36.8 MiB `q_a|kv` + `q_b` set with the incumbent Ops as the cache
fill, then measured `q_a|kv` → RMSNorm/I8G32 → `q_b`. Each timing leg had 48 samples. The gap
was either empty, the real join and mHC write/read and coefficient Ops, or the Engram transition
with its cold 103.1 MiB projection. Both warm legs matched the cold output bitwise. Nsight
node spans from the first projection to the last give the following retained **latency** benefit
(µs saved, and fraction of the same-width immediate-warm savings):

| Intervening work | T = 4 | T = 8 | T = 12 |
|---|---:|---:|---:|
| None | 4.42 | 4.73 | 8.76 |
| Ordinary join/mHC | 3.86 (87%) | 4.45 (94%) | 4.77 (54%) |
| Engram transition | 1.66 (38%) | 1.54 (32%) | 1.54 (18%) |

These percentages are not cache-line hit rates. Single-metric NCU application replay reported
about 38.6–38.7 MB of demand reads even for the immediate-warm control, so those counters do
not establish physical residency. The unprofiled graph-event timing also showed about 4 µs
savings on ordinary transitions; the node capture resolves the event timer's quantization.

The bounded schedule would fork a low-priority stream after local IQ completes, fill just these
two projection weights during the acquire window, and join before the next `q_a|kv`. Omit the
last layer and both Engram transitions. The fill alone costs at least 23.0 µs at 1,674.5 GB/s;
the full 86.3 MiB of attention weights would take 54 µs before overhead and cannot inherit the
bounded set's survival result. Use S12b's untraced adaptive code replay with one helper, p-less
1.5, no speculation: count the ordinary transitions whose per-layer mean acquire can cover a
fill cost, then multiply by the retained latency above. This is an optimistic overlap estimate:
short individual waits can spill, the transfer itself was not implemented, and stream contention
and join cost are not charged. A 30 µs fill is a sensitivity point, not a measurement.

| Served shape | Baseline replay (ms) | Mean acquire (µs/layer) | Transitions fitting 23 / 30 / 40 µs (of 37) | Estimated save at 23 / 30 / 40 µs (ms/round) |
|---|---:|---:|---:|---:|
| C4 | 12.616 | 48.9 | 30 / 26 / 18 | 0.116 / 0.100 / 0.069 |
| C8 | 16.621 | 84.4 | 34 / 32 / 30 | 0.151 / 0.142 / 0.133 |
| C12 | 20.662 | 117.6 | 35 / 34 / 33 | 0.167 / 0.162 / 0.157 |

Even a fill at the read roof projects only **0.91% at C8 and 0.81% at C12**; at 30 µs these fall
to 0.86% and 0.78%. The `tools.kdev` software-pipeline recipe returns `DRAM / STOP REFUSE` on
the Q5_K/A8 points at T = 1 and 8, and there is no cross-layer prefetch class. The projected gain
does not warrant proposing an admission rule. No kernel, Program integration, P5 or served A/B.

#### M5 integration qualification (2026-12-02)

On `309bb0790`, merged S12d F2 (`ffc77a061`), S13a (`bc417edf8`), and the plan-only S13b
(`3566d4330`), S13c (`856442d85`) and S12l (`92e3275ef`) tips, keeping all plan records.
The tested head `9c01d2a4a` composes the F2 SWA/query and MoE-tail fusions with the S13a index
and Engram forks. The index fork starts after the fused append and rejoins before sparse
attention (§4.1); the Engram projections still wait independently for their feeder uploads.
The shared gate/up and quantized clamped SwiGLU remain separate, as in F2.

- **Build and unit tests.** Full HIP and non-HIP Release builds with `-Werror` passed in
  `ninfer-builder-dual-gpu` (CUDA 13.1, RTX 5090 `sm_120a`, R9700 `gfx1201` at `0000:13:00.0`).
  Changed clang-tidy against `309bb0790` passed on 29 translation units. Host CTests passed
  23/23 with HIP and 20/20 without it. The M4 fast suite partitions had 215 passes and one
  skip (the 27B DFlash load-plan artifact was unavailable).
- **DeepSeek P3/P5.** The eight 1,024-token P3 panels passed with static and adaptive helper
  residency. Both gave mean KL 0.02274, p99 KL 0.42154 and top-1 0.96460 against the exact
  oracle, within the matched FP8 envelope of 0.03426 / 0.54627 / 0.95227. Adaptive P3 completed
  40 primary↔RAM exchanges. On the twelve P5 coding panels, helper-off and helper-on adaptive
  runs had bitwise graph/eager agreement at matched residency, batched and verify logits
  within the route floor, and zero sampling mismatches. Both verified all 7,680 settled
  records after 313 and 11 primary↔RAM exchanges, respectively. The helper timing ledger
  reported 672 valid captured forwards and zero invalid records.
- **Engine and Flash-Next parity.** DeepSeek passed primary-only static, helper static and
  helper adaptive with the DSpark companion, including admission, cancellation, constrained
  JSON and tools, and greedy and p-less DSpark. The adaptive test completed helper↔RAM
  exchanges. Flash-Next's adaptive helper Engine suite passed and moved records between
  GPUs. Its fixed-work C4/K3 smoke produced four lane count digests, a packet digest and
  64 valid two-sided timing records.

**Served sanity.** One coding C8 ABBA cell against `309bb0790`, p-less 1.5, `--spec none`, one
adaptive R9700, seed 7711, 12 configured lanes, 8,192 context and automatic KV. Both GPU locks
and the build lock covered the whole comparison. Each fresh server ran two 512-token warmup
waves and three 300-token timed waves; every request returned HTTP 200 and met its token cap.
Rates are aggregate tok/s; each leg reports the median of its timed waves, and the percentage
compares the means of the two leg medians per build.

| Metric | Base A1 / A2 | Composed B1 / B2 | Change |
|---|---:|---:|---:|
| Decode | 482.4 / 486.4 | 495.2 / 491.2 | +1.82% |
| HTTP, including prefill and queueing | 324.1 / 325.9 | 329.3 / 327.9 | +1.11% |

Both composed legs beat both baseline legs for this cell; it does not qualify other workloads
or mailbox reliability. Locked GPU jobs took 36 min 22 s for correctness and 4 min 45 s for
speed, excluding waits and idle checks. The last job ended at 07:37 CST.

#### S14c L2 survival and dependent launch (2026-12-03)

**No explicit weight fill qualifies.** Programmatic dependent launch (PDL) without a separate
fill qualifies for a **Program candidate only**: the three projections together at T = 1/4/8,
with `q_a|kv` alone as a T = 1 alternative. No production dispatch changed. The decision is
based on measured ABBA critical-path savings beyond drift at every tested cell at a passing
width, including zero helper wait, not on a projected percentage.

RTX 5090, CUDA 13.1.115 (`sm_120a`), graph flags 0 and the default-priority launch stream.
The GPU reported 96 MiB L2. Before each leg, a separate 288 MiB read sweep evicted old lines
without the dirty-cache writeback confound of a memset-only flush. The candidate issued ordered
per-plane reads, farthest use first, on a detached branch joined at the end of the transition.
The synthetic fixture replays seven representative successor layers with real helper-partial
mHC joins, coefficient and index forks, compression, pitched/paged KV reads, attention, output
projections, and router/shared experts. It covers T = 1/4/8/12/16 at 2,048 and 32,768 tokens per
lane, ready and late Engram projections, and matched waits from 0 to 384 µs. The delay is not
helper transport, and the fixture has no concurrent HIP/PCIe traffic or Engram I/O.

The following are signed µs saved (negative is slower). Segment values are medians at 2K over
widths and ordinary successor classes, comparing 384 µs far fill with a direct-at-group-entry
control. They report retained **latency** benefit, not hit rate. Critical-path ranges are the
per-width medians at 2K/32K, from separate graphs without segment events. The 384 µs column is
for ordinary transitions; the zero-wait column includes both Engram placements.

| Fill arm | MiB / isolated fill µs | Group saved far / direct (µs) | Net at 384 µs | Net at zero wait |
|---|---:|---|---:|---:|
| `q_a\|kv` + `q_b` (S13c head) | 36.80 / 30.7 | head 10.8 / 12.0 | −10.3 to −6.2 | −13.4 to −8.3 |
| Full attention | 86.30 / 67.6 | head 10.8 / 12.0; output 16.4 / 16.4 | −2.1 to +12.2 | −34.8 to −19.5 |
| Shared gate/up/down + router | 25.08 / 24.2–24.6 | shared 8.2 / 8.2 | +0.9 to +3.0 | −6.2 to −4.2 |
| Index projections | 10.31 / 12.3 | index path 3.9 / 21.2 | +2.0 to +4.0 | −4.1 to −0.1 |
| Head + shared (density pick) | 61.88 / 51.2–53.3 | head 10.8 / 12.0; shared 8.2 / 8.2 | +10.2 to +14.3 | −18.4 to −13.4 |
| Head + shared + `output_a` + index | 94.19 / 77.8–79.9 on index layers | output 8.2 / 8.2 | +16.3 to +27.6 | −36.9 to −22.6 |
| Full attention + shared (stress) | 111.38 / 88.0–88.1 | output 16.4 / 16.4 | +13.2 to +27.6 | −42.1 to −27.7 |
| Full attention + shared + index (stress) | 121.69 / 98.3 on index layers | index path 11.1 / 21.2 | +14.3 to +28.7 | −45.1 to −36.1 |

**Corrected S13c reference:** at 2K and T = 4/8/12, the head-only fill retains 10.85/11.97/8.54 µs
in the consumer segment on ordinary transitions, and 10.78/10.92/7.11 µs with late Engram. Despite
that, the uninstrumented ordinary transition **loses** 6.24/7.23/10.30 µs at the 384 µs matched wait.
No head-only cell wins. These data supersede the optimistic acquire-window projection, not the
historical isolated warm measurements. No standalone `output_a`, `output_b` or index fill has
positive zero-wait density across its cells, so none is added to the density pick. The bounded
single-output combinations and the over-capacity combinations, with or without PDL, also lose
at zero wait. The timed segment and critical-path spans are not additive across graph forks.

**PDL:** only the first already-required weight chunk moves before the consumer's grid wait;
activation reads remain after the wait. Per-width figures below are the median and range over
18 real-Op fixture cells across both contexts and the Engram arrivals. A positive median alone
is insufficient: T = 12 includes a measured loss, and T = 16 has a cell within ABBA drift.

| T | `q_a\|kv` alone, µs | All three, µs | All three wins / ties / losses |
|---:|---:|---:|---:|
| 1 | +3.85 (+2.05 to +4.10) | +5.46 (+3.97 to +6.13) | 18 / 0 / 0 |
| 4 | +2.02 (0.00 to +2.94) | +4.06 (+1.15 to +5.09) | 18 / 0 / 0 |
| 8 | +2.05 (+1.02 to +4.05) | +3.07 (+2.03 to +4.21) | 18 / 0 / 0 |
| 12 | +2.05 (−2.05 to +6.11) | +2.03 (−3.09 to +5.10) | 9 / 8 / 1 |
| 16 | +2.05 (−1.14 to +4.10) | +3.07 (+1.06 to +7.17) | 17 / 1 / 0 |

Gate/up or down alone clears no width. A follow-up must use the actual helper-publish edge for
shared gate/up (the fixture uses the route kernel) and qualify the T = 1/4/8 dispatch with
paired P5 and served A/B on code and prose, checking the unaffected widths for regressions.

**Informational projections**, code at 2K with Engram ready: each entry is one-helper `ms (%)`
then half-wait sensitivity `ms (%)`. Sum measured signed deltas by layer using S12b one-helper
mean waits for C1/C4/C8/C12 and the S12k 96-round P5 parity slice for experimental C16. Halving
waits is not a physical two-helper test. For example the 94.19 MiB bounded combination projects
+0.577/+0.448 ms at C8/C12 with one helper, but loses 0.981/1.032 ms projected at zero wait; the
positive projection cannot override the measured losses.

| Arm | C1 | C4 | C8 | C12 | C16 |
|---|---|---|---|---|---|
| S13c head | −0.294 (−3.40%) / −0.307 (−3.63%) | −0.269 (−2.13%) / −0.272 (−2.34%) | −0.276 (−1.66%) / −0.279 (−1.87%) | −0.373 (−1.81%) / −0.375 (−2.05%) | −0.381 (−1.38%) / −0.386 (−1.48%) |
| Full attention | −0.473 (−5.46%) / −0.644 (−7.62%) | +0.141 (+1.12%) / −0.131 (−1.12%) | +0.232 (+1.40%) / +0.027 (+0.18%) | −0.091 (−0.44%) / −0.222 (−1.21%) | −0.376 (−1.36%) / −0.603 (−2.31%) |
| Shared + router | −0.038 (−0.44%) / −0.108 (−1.28%) | +0.057 (+0.45%) / +0.034 (+0.29%) | +0.029 (+0.17%) / +0.012 (+0.08%) | +0.047 (+0.23%) / +0.040 (+0.22%) | +0.024 (+0.09%) / +0.014 (+0.05%) |
| Index projections | +0.020 (+0.23%) / +0.017 (+0.20%) | +0.018 (+0.15%) / +0.016 (+0.14%) | +0.017 (+0.10%) / +0.012 (+0.08%) | +0.009 (+0.04%) / +0.013 (+0.07%) | +0.016 (+0.06%) / +0.011 (+0.04%) |
| Head + shared | −0.344 (−3.97%) / −0.439 (−5.20%) | +0.271 (+2.15%) / +0.005 (+0.04%) | +0.371 (+2.23%) / +0.195 (+1.31%) | +0.327 (+1.58%) / +0.229 (+1.25%) | +0.111 (+0.40%) / −0.080 (−0.31%) |
| Full + shared + index (stress) | −0.990 (−11.42%) / −1.107 (−13.08%) | +0.044 (+0.35%) / −0.604 (−5.19%) | +0.446 (+2.68%) / −0.158 (−1.06%) | +0.300 (+1.45%) / −0.155 (−0.85%) | −0.376 (−1.36%) / −0.797 (−3.05%) |
| PDL together | +0.228 (+2.63%) / +0.228 (+2.70%) | +0.141 (+1.11%) / +0.141 (+1.21%) | +0.132 (+0.79%) / +0.132 (+0.88%) | +0.032 (+0.16%) / +0.032 (+0.18%) | +0.151 (+0.55%) / +0.151 (+0.58%) |

With prose waits, the combined PDL projection is +0.228/+0.132/+0.151 ms at C1/C8/C16
(+2.42/+0.58/+0.32% one helper, +2.57/+0.71/+0.34% with halved waits). The prose archive has no
C4/C12 cells. Complete per-context, ready/late, and per-arm tables: S14c worktree
`out/tmp-s14c/{survival.csv,admission.txt,projection.txt}`.

**Checks:** smoke at T1/2K and T12/32K, bitwise fixture output checks in every ABBA arm,
programmatic edge counts, memcheck and racecheck at T1/T12 (zero errors or hazards), and two CPU
CTests passed. The initial smoke rejected a BF16 fixture `output_b`; FP32 matches the Program's
mHC boundary and no timings from the failed capture were used. All timing jobs held both GPU
locks and the build lock; 20 min 24 s of locked subprocess time excluding queue/idle checks.

#### S17b whole-decode attribution, static one-helper (2026-12-04)

`ninfer-serve` built from `8dbcc40f7` (C16 active-row staging and ungated S15c S8 PDL),
RTX 5090 (`sm_120a`, CUDA 13.1), one R9700 (`0000:13:00.0`, `gfx1201`, ROCm core-10.0),
**static** expert residency, base artifact, `--spec none`, p-less 1.5, seed 7711, 4 GiB Engram.
Fresh server per cell; 16 configured lanes at 8,192 max context; 98,304 shared KV tokens at
C1–C12, 131,072 at C16. C1/C8/C12 use the S7c panels from S14d; C16 uses the same first 12
prompts and four distinct additions per panel from S14a. Four code and eight prose warmup waves
of 512 tokens precede the 440-token profile wave (HIP prose C1 uses four). All lanes in the
measured waves reached their cap. Nsight Systems 2025.4.1 used `--cuda-graph-trace=node` inside
the settled decode wave, without round-timing instrumentation. Sampled-token D2H size, sampler
grid, full kernel count and copy sizes identify complete rounds. HTTP throughput is the mean
of the last two warmup waves and includes prefill; traced decode throughput is full-width
tokens divided by mean round time. Neither measurement is a paired speed A/B.

| Served measurements | Code C1 | Code C8 | Code C12 | Code C16 | Prose C1 | Prose C8 | Prose C12 | Prose C16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Complete CUDA rounds | 113 | 153 | 143 | 145 | 138 | 103 | 89 | 81 |
| Warm HTTP client tok/s (incl. prefill) | 93.4 | 280.4 | 333.5 | 381.5 | 40.8 | 132.0 | 145.2 | 151.6 |
| Traced decode tok/s at full width | 91.1 | 309.2 | 384.5 | 470.5 | 34.9 | 119.9 | 135.0 | 147.4 |

**5090 attribution.** Each entry is **ms/round / ms/emitted token**. The graph contains 1,018
kernels at C1/C8, 1,058 at C12 and 978 at C16, plus embedding copies and two Engram uploads.
C12 adds one output quantizer per layer versus C8; C16 retains those quantizers but uses single
cluster coefficient kernels in place of the two-node mHC coefficient path (80 fewer nodes).
Static residency omits the round route tally. As in S14d, charge overlapping nodes only for
the time by which they extend the observed timeline, not their full isolated cost. In
particular, C16's router projection and top-six run under the mHC coefficient branch. Zero
charged router time does not mean free routing: top-six alone is 0.223–0.224 ms/round raw at C16,
and partition still extends some of the timeline. C16 mHC costs 1.28–1.29 ms/round versus
0.81–0.82 at C12, despite fewer nodes.

| Timeline | Code C1 | Code C8 | Code C12 | Code C16 | Prose C1 | Prose C8 | Prose C12 | Prose C16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense projections | 2.495 / 2.495 | 2.566 / 0.321 | 3.074 / 0.256 | 2.902 / 0.181 | 2.490 / 2.490 | 2.563 / 0.320 | 3.079 / 0.257 | 2.913 / 0.182 |
| Shared expert incl. activation | 0.874 / 0.874 | 0.896 / 0.112 | 1.103 / 0.092 | 1.121 / 0.070 | 0.874 / 0.874 | 0.894 / 0.112 | 1.101 / 0.092 | 1.118 / 0.070 |
| Local routed IQ incl. mapped reads | 3.954 / 3.954 | 16.458 / 2.057 | 20.326 / 1.694 | 22.758 / 1.422 | 21.664 / 21.664 | 58.532 / 7.317 | 79.761 / 6.647 | 99.249 / 6.203 |
| mHC | 0.673 / 0.673 | 0.747 / 0.093 | 0.823 / 0.069 | 1.289 / 0.081 | 0.669 / 0.669 | 0.742 / 0.093 | 0.814 / 0.068 | 1.276 / 0.080 |
| Attention, index and state | 0.839 / 0.839 | 1.314 / 0.164 | 1.520 / 0.127 | 1.671 / 0.104 | 0.745 / 0.745 | 1.163 / 0.145 | 1.142 / 0.095 | 1.385 / 0.087 |
| Mailbox partition and publish | 0.218 / 0.218 | 0.280 / 0.035 | 0.321 / 0.027 | 0.243 / 0.015 | 0.230 / 0.230 | 0.301 / 0.038 | 0.345 / 0.029 | 0.262 / 0.016 |
| Exposed acquire | 0.593 / 0.593 | 2.087 / 0.261 | 2.419 / 0.202 | 2.591 / 0.162 | 0.470 / 0.470 | 0.663 / 0.083 | 0.639 / 0.053 | 0.618 / 0.039 |
| Router | 0.172 / 0.172 | 0.161 / 0.020 | 0.259 / 0.022 | 0.000 / 0.000 | 0.173 / 0.173 | 0.160 / 0.020 | 0.260 / 0.022 | 0.000 / 0.000 |
| Head and sampler | 0.306 / 0.306 | 0.319 / 0.040 | 0.339 / 0.028 | 0.344 / 0.021 | 0.304 / 0.304 | 0.319 / 0.040 | 0.339 / 0.028 | 0.342 / 0.021 |
| Engram GPU incl. uploads | 0.147 / 0.147 | 0.149 / 0.019 | 0.161 / 0.013 | 0.162 / 0.010 | 0.148 / 0.148 | 0.150 / 0.019 | 0.161 / 0.013 | 0.165 / 0.010 |
| Graph gaps after embedding starts | 0.057 / 0.057 | 0.060 / 0.007 | 0.062 / 0.005 | 0.058 / 0.004 | 0.058 / 0.058 | 0.060 / 0.007 | 0.062 / 0.005 | 0.059 / 0.004 |
| Graph gaps before embedding | 0.515 / 0.515 | 0.653 / 0.082 | 0.580 / 0.048 | 0.601 / 0.038 | 0.640 / 0.640 | 0.909 / 0.114 | 0.902 / 0.075 | 0.818 / 0.051 |
| Embedding | 0.006 / 0.006 | 0.007 / 0.001 | 0.009 / 0.001 | 0.009 / 0.001 | 0.007 / 0.007 | 0.007 / 0.001 | 0.009 / 0.001 | 0.009 / 0.001 |
| **CUDA graph span** | 10.850 / 10.850 | 25.697 / 3.212 | 30.996 / 2.583 | 33.749 / 2.109 | 28.470 / 28.470 | 66.464 / 8.308 | 88.614 / 7.385 | 108.215 / 6.763 |
| CPU prep to first input upload | 0.005 / 0.005 | 0.018 / 0.002 | 0.030 / 0.002 | 0.032 / 0.002 | 0.008 / 0.008 | 0.027 / 0.003 | 0.044 / 0.004 | 0.045 / 0.003 |
| Input uploads and helper start | 0.021 / 0.021 | 0.028 / 0.004 | 0.029 / 0.002 | 0.034 / 0.002 | 0.027 / 0.027 | 0.044 / 0.005 | 0.044 / 0.004 | 0.048 / 0.003 |
| Submission to first GPU node | 0.032 / 0.032 | 0.054 / 0.007 | 0.074 / 0.006 | 0.107 / 0.007 | 0.037 / 0.037 | 0.065 / 0.008 | 0.086 / 0.007 | 0.142 / 0.009 |
| Graph end to token readback | 0.068 / 0.068 | 0.076 / 0.010 | 0.081 / 0.007 | 0.087 / 0.005 | 0.081 / 0.081 | 0.109 / 0.014 | 0.109 / 0.009 | 0.107 / 0.007 |
| **Total traced** | 10.976 / 10.976 | 25.875 / 3.234 | 31.209 / 2.601 | 34.009 / 2.126 | 28.622 / 28.622 | 66.709 / 8.339 | 88.898 / 7.408 | 108.556 / 6.785 |

**Engram and submission.** CPU prep ends at the first input upload. Captured Engram gathers
are separate; the first-to-last `pread` span after launch averaged 0–0.007 ms/round at C1–C12
and 0.060/0.073 ms at code/prose C16, counting no-read rounds as zero. This is not exposed I/O:
it can overlap submission and GPU work. In graph-level controls, mean `cudaGraphLaunch` API
time fell from 0.707 to 0.116 ms at code C1 and from 1.214 to 0.260 ms at prose C12; full-round
means moved 10.98 → 10.43 and 88.90 → 89.17 ms, respectively. Early graph gaps and API durations
are profiler-sensitive, not independent production savings budgets. Ordinary gaps after
embedding were only 0.057–0.062 ms/round.

**Layer path and helper wait.** Measure from the previous FFN write end (initial attention read
end at layer 0) to this layer's FFN write end. Publish end to acquire start contains the shared
expert and local IQ chain, including mapped reads, while the R9700 runs in parallel. Exposed
acquire extends the 5090 timeline and includes polling and BF16 copy; there is no polling-only
split. The path excluding acquire is the observed remainder, not a replay with the helper
removed. It excludes graph work before the initial read ends and after the final FFN write.
The per-layer files export mean/p50/p95 for every phase and IQ span, and
mean/p10/p50/p90/p95/p99/max for raw acquire.

| Sum over 40 layers, mean ms/round | Code C1 | Code C8 | Code C12 | Code C16 | Prose C1 | Prose C8 | Prose C12 | Prose C16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Layer entry to publish end | 4.199 | 4.871 | 5.802 | 5.914 | 4.111 | 4.736 | 5.447 | 5.645 |
| Publish end to acquire start | 4.842 | 17.369 | 21.443 | 23.894 | 22.552 | 59.441 | 80.876 | 100.381 |
| Exposed acquire | 0.593 | 2.087 | 2.419 | 2.591 | 0.470 | 0.663 | 0.639 | 0.618 |
| Acquire end to FFN write end | 0.229 | 0.231 | 0.231 | 0.225 | 0.227 | 0.227 | 0.228 | 0.225 |
| **5090 layer path excluding acquire** | 9.270 | 22.470 | 27.477 | 30.033 | 26.890 | 64.403 | 86.551 | 106.250 |

| Pooled layer observations | Code C1 | Code C8 | Code C12 | Code C16 | Prose C1 | Prose C8 | Prose C12 | Prose C16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Acquire p10 / p50 / p90 / p95 / p99 (µs) | 0.7 / 6.3 / 43.9 / 51.4 / 77.9 | 4.8 / 5.7 / 158.7 / 198.8 / 273.6 | 5.6 / 6.5 / 206.0 / 258.7 / 362.0 | 6.4 / 8.2 / 223.8 / 276.4 / 382.7 | 3.3 / 3.6 / 45.0 / 57.4 / 95.3 | 5.1 / 5.5 / 6.4 / 15.9 / 315.6 | 6.2 / 6.6 / 7.2 / 13.9 / 306.9 | 8.0 / 8.5 / 9.2 / 15.2 / 316.6 |
| Publish end to acquire start, p50 (µs) | 58.1 | 392.3 | 521.7 | 579.1 | 582.0 | 1,476.4 | 2,016.8 | 2,473.6 |
| Ordinary windows ≥ 23 / 30 / 40 / 54 µs per round | 9.7 / 5.6 / 3.7 / 1.6 | 14.8 / 14.3 / 13.7 / 12.6 | 12.6 / 12.3 / 11.8 / 11.3 | 12.0 / 11.8 / 11.4 / 11.1 | 5.5 / 4.7 / 3.8 / 1.9 | 1.4 / 1.4 / 1.4 / 1.4 | 1.1 / 1.1 / 1.1 / 1.0 | 1.1 / 1.0 / 1.0 / 0.9 |
| Relay sensitivity, 5 / 10 µs (µs/round) | 78 / 138 | 87 / 170 | 75 / 146 | 76 / 145 | 40 / 75 | 14 / 24 | 13 / 21 | 31 / 40 |

Threshold counts use individual occurrences, omitting layers 0, 13 and 39 as in S14d. The
5/10 µs relay sensitivity sums the smaller of the assumed response advance and each acquire
above an illustrative 8 µs allowance; it is not a transport measurement. At C16 code, the
largest mean local IQ span is layer 17 (1,386 µs), while the largest mean acquire is layer 38
(244 µs); at C16 prose the corresponding maxima are layer 39 (4,656 µs) and layer 1 (149 µs).
The static prose medians are only 3.6–8.5 µs of acquire, despite much longer local windows.
This is overlap against the mapped tail, not evidence that transport got faster.

**Resident versus mapped IQ estimate.** Use S14d's grouping-to-merge short-mode cutoffs:
140/275/350 µs at C1/C8/C12, and 400 µs at C16. Replace both local span and same-layer acquire
for slow observations, using the code layer's short mode only when prose has none. Some wide
layers lack a short reference in either panel; exclude those layers from every estimate below,
not from the measured totals. Values are **ms/round / ms/token** except counts. The cutoff
sweep and excluded layer IDs are in the text export. These are timing estimates, not route
counters or a forecast for two helpers. Wide prose relies heavily on code references, which
need not route the same work. Subtracting only the local excess would overstate the benefit
even in this model: referenced code C12 gains 11.73 ms on local IQ but exposes about 2.90 ms
more acquire.

| Timing estimate (referenced layers only) | Code C1 | Code C8 | Code C12 | Code C16 | Prose C1 | Prose C8 | Prose C12 | Prose C16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Slow IQ layers/round (all layers) | 6.03 | 20.90 | 24.61 | 24.81 | 31.02 | 38.04 | 38.66 | 39.38 |
| Code-reference / unmatched layer count | 0 / 0 | 0 / 2 | 0 / 3 | 0 / 4 | 3 / 0 | 29 / 2 | 30 / 3 | 32 / 4 |
| Short-mode local IQ estimate | 1.373 / 1.373 | 4.750 / 0.594 | 5.728 / 0.477 | 7.811 / 0.488 | 1.134 / 1.134 | 4.607 / 0.576 | 5.638 / 0.470 | 7.739 / 0.484 |
| Matched acquire estimate | 0.667 / 0.667 | 3.938 / 0.492 | 5.304 / 0.442 | 5.390 / 0.337 | 1.309 / 1.309 | 4.897 / 0.612 | 6.145 / 0.512 | 5.949 / 0.372 |
| Local IQ excess before acquire offset | 2.581 / 2.581 | 10.230 / 1.279 | 11.733 / 0.978 | 10.627 / 0.664 | 20.529 / 20.529 | 49.393 / 6.174 | 66.624 / 5.552 | 81.778 / 5.111 |
| **Net mapped-tail estimate** | 2.507 / 2.507 | 8.369 / 1.046 | 8.828 / 0.736 | 7.796 / 0.487 | 19.690 / 19.690 | 45.148 / 5.644 | 61.099 / 5.092 | 76.409 / 4.776 |

**R9700 timeline.** Separate `rocprofv3 --kernel-trace` runs for all eight cells. Each final
wave has 439 full-width decode graphs following prefill. Import → group → gate/up → down
including BF16 response publication repeats 40 times. Import includes polling for the 5090,
not just wire transfer. IQ span is the group-through-down envelope; gaps are span minus busy
union, individual kernel times are raw sums. These independent traces cannot be added to CUDA
attribution or used to subtract transport latency. Prose adds 3.86/5.67/6.68 ms of helper IQ
span at C8/C12/C16, mainly gate/up and down, not launch gaps. Long HIP import windows are
consistent with the helper waiting for the tail-bound 5090 to publish the next layer, not slow
imports on the wire.

| R9700 mean ms/round | Code C1 | Code C8 | Code C12 | Code C16 | Prose C1 | Prose C8 | Prose C12 | Prose C16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Import (including wait) | 7.06 | 13.66 | 15.92 | 16.68 | 20.21 | 44.28 | 59.49 | 80.41 |
| Group / gate-up / down and publish | 0.09 / 1.09 / 0.60 | 0.10 / 5.21 / 3.15 | 0.10 / 6.93 / 4.15 | 0.11 / 8.53 / 5.05 | 0.09 / 1.33 / 0.73 | 0.10 / 7.76 / 4.45 | 0.11 / 10.68 / 6.05 | 0.11 / 12.95 / 7.29 |
| IQ span, including gaps | 2.35 | 9.12 | 11.84 | 14.35 | 2.77 | 12.99 | 17.52 | 21.03 |
| IQ gaps only | 0.57 | 0.66 | 0.66 | 0.66 | 0.62 | 0.68 | 0.68 | 0.68 |
| IQ span in layers 30–39 | 0.64 | 2.34 | 3.05 | 3.64 | 0.73 | 3.37 | 4.53 | 5.38 |
| First import through round end | 9.95 | 23.30 | 28.27 | 31.54 | 23.52 | 57.79 | 77.53 | 101.98 |

**Remaining costs, ranked by width.** Local routed IQ (mostly the mapped mode on prose) is the
largest category at every width. This ranking uses observed wall-time charges, not a model for
the two-helper maximum. Small costs inside other intervals are not independent savings.

| Width | Largest charges in order, ms/round (code / prose) |
|---|---|
| C1 | Local IQ **3.95 / 21.66** → dense **2.50 / 2.49** → shared **0.87 / 0.87** → attention/state **0.84 / 0.74** → mHC **0.67 / 0.67**. Acquire **0.59 / 0.47** is smaller. With the local slow mode removed in the timing model, dense leads; local resident IQ is **1.37 / 1.13**. |
| C8 | Local IQ **16.46 / 58.53** → dense **2.57 / 2.56**. Then code: acquire **2.09** → attention/state **1.31** → shared **0.90**; prose: attention/state **1.16** → pre-embedding gap **0.91** → shared **0.89** → mHC **0.74** → acquire **0.66**. |
| C12 | Local IQ **20.33 / 79.76** → dense **3.07 / 3.08**. Then code: acquire **2.42** → attention/state **1.52** → shared **1.10**; prose: attention/state **1.14** → shared **1.10** → pre-embedding gap **0.90** → mHC **0.81** → acquire **0.64**. |
| C16 | Local IQ **22.76 / 99.25** → dense **2.90 / 2.91**. Then code: acquire **2.59** → attention/state **1.67** → mHC **1.29** → shared **1.12**; prose: attention/state **1.39** → mHC **1.28** → shared **1.12** → pre-embedding gap **0.82** → acquire **0.62**. |

After addressing the mapped modes, prioritize the per-layer maximum of resident local IQ and
the helper branch at C8–C16, not the sum of their measured work. A second R9700 sized to absorb
the host tail removes **mapped** IQ reads from the 5090 and splits helper-owned work across two
banks. The new helper work includes the former tail, so halving the one-helper IQ span is not
a valid prediction: the heavier helper, publish/acquire/copy and changed local ownership
determine the exposed branch per layer. Less local work can *increase* exposed acquire until
the helper side is also faster. Resident IQ stays on the 5090 where ownership stays local;
its routed workload can change with placement. Dense, shared, mHC, attention/index/state,
router scores, head/sampler and Engram are topology-independent 5090 work or its existing host
input. They transfer at the same width and shapes; their exposed times can still change with
overlap. Partition, publish, acquire and the partial-aware write are topology-dependent. No
second-helper run or speed forecast is implied.

**Since S14d.** The adaptive measurements at `04813dcc6` (record `260132b23` on `deepseek-s14d`)
are historical, not matched controls. Their code C1/C8/C12 dense charges were 2.67/2.69/3.11 ms
and shared 0.91/0.93/1.12 ms; here they are 2.50/2.57/3.07 and 0.87/0.90/1.10 ms. Do not credit
the full differences to PDL. Static residency, panel sampling windows and the C16 configuration
differ. The large change is the local/helper balance: S14d adaptive prose exposed 1.15/8.89/10.44
ms per round of acquire, versus 0.47/0.66/0.64 here as mapped local work covers it. At C16 the
code/prose traced times per token improve over C12 (2.60 → 2.13 / 7.41 → 6.78 ms), with higher
absolute round time and the expanded panel; this is a width comparison, not an identical-prompt
replay. S15c's three S8 dependents use the programmatic specialization 40 times each at **every**
width. In graph creation order, median consumer start leads producer end by 5.02–5.22 µs
(mHC read → `q_a|kv`), 4.48–4.67 µs (SWA append → `q_b`) and 2.24–2.43 µs (SwiGLU → shared
down) across cells. These are observed overlaps, not marginal gains. The output chain and
publish → shared gate/up stay ordered in S15c.

**Small fusion candidates.** Raw budgets are not measured gains. Keep router top-six + partition
as the first broad candidate (327–416 µs/round of data-path work, only 7–8 µs of gaps through
publish); preserve early publish. At C16 the mHC overlap makes the index chain a larger exposed
candidate on code than the router nodes alone suggest. Next, index head-weight projection →
slice → merge (eight chains; 157–170 µs/round window past `q_b` on code, 76–89 on prose). Third,
pair the compressor projections at layers 2/8/14 (30–35 µs raw, 22–25 past concurrent `q_b`).
Fourth, combine the three compressor commits (3.7–5.0 µs total). Join into FFN write is already
landed; acquire remains separate. The 23 µs prefetch floor has only about 1–1.5 ordinary wide
prose windows per round on this static placement; do not use it to price a tail-free layout.

All capture jobs held the 5090, R9700 and build locks in order. Total all-three-lock time was
**75 min 37 s**, including idle checks, the timed-out first prose C16 attempt and the two
controls, excluding queue waits. The warnings-as-errors `ninfer-serve` build passed. Successful
captures passed full-width and served output-limit checks; all ten SQLite exports passed
`quick_check`. No product code or instrumentation changed. Nsight reports and SQLite exports,
ROCprof CSV traces, per-layer `node-*.critical-path.csv` and `node-*.acquire.csv`, HIP layer
exports and analysis scripts are in `out/tmp-s17b/` in the S17b worktree; use
`node-prose-c16-retry` for the successful C16 prose trace.

### 8.3 S11 kernel backlog (recorded 2026-11-29 from S2–S5b)

Each item is measured at the end-to-end level (decode tok/s or prefill tok/s in the Engine) before
and after; an item that does not move the claimed level is dropped. Status: open unless marked.

| # | Item | Measured today | Target | Levers found so far |
|---|---|---|---|---|
| K1 | 5090 IQ experts, per-expert T = 1 | IQ1_M 67.3%, IQ2_XXS 60.9%, IQ2_XS 67.5% of 1,792 GB/s (S3, graph-chained) | ≥ 70–78%; IQ2_XXS ≥ 65% | instruction-bound weight decode: grid and sign tables in registers or shared memory, fold levels into the int8 A operand, fewer kernel boundaries between gate\|up, down and the merge |
| K2 | 5090 IQ experts, T = 6–8 | 1.18–1.24× T = 1 for IQ1_M and IQ2_XS | ≤ 1.15× | a T ≤ 8 split-halves variant (four-token pairs) instead of two masked MMAs |
| K3 | 5090 IQ experts, prefill T = 4,096 | 2.6–3.9× the int8 MMA floor; issue-bound, about 36 non-MMA instructions per IMMA | ≤ 2× | decode the weight tile once into shared memory and reuse it across column blocks; level folding; 2 CTAs per SM |
| K4 | R9700 IQ experts, T = 1 | Skipping grouping: IQ2_XXS 127.92 → 121.88 µs (449.2 GB/s, 72.4% of the measured 620 GB/s cold-record roof, 70.2% of the 640 GB/s rating) | IQ2_XXS ≥ 75% of 640 GB/s | Candidate dropped: misses the bandwidth target and shows no material C1 decode gain |
| K5 | R9700 IQ experts, T = 7–8 | Global A fragments improved uniform IQ2 T = 7–8 but regressed all routed N = 4/8/12 cells by 0.6–4.2% | ≥ 60% (plan: ≥ 75% at T ≥ 8) | Candidate dropped; keep LDS-staged WMMA. An alternative is to distribute valid WMMA outputs across both wave halves to reduce the per-lane scale epilogue |
| K6 | R9700 IQ prefill | 42–48 ms per 4,096-token sub-chunk if the helper owns all experts; 11–12.5% of iu8 WMMA peak | ≥ 25–30% within the A8 profile | Report only: tune the per-32 scale epilogue and down-kernel per-item issue; qualifying a coarser prefill-only scale (e.g. per 256) requires user approval and P3/P4 evidence |
| K7 | Dense decode, small problems | T = 1: `q_b`, `output_a` and `output_b` reach 85–86% of the sustained read roof; `q_a\|kv`, shared gate\|up and shared down reach 68–72% (S12h). Wide-T router dispatch did not clear isolated P5 ABBA (S11g). | ≥ 70% at T = 1 (open) | Row partitioning, fixed-K preload and a compact single-column K-split epilogue did not qualify. The bandwidth sweep and remaining opportunities are below. |
| K8 | Dense prefill T = 4,096 | 4–20× the MMA floor (S2 staged route) | ≤ 2× | the per-sub-block FP32 scale epilogue and one CTA per SM; S11h staged tile dropped at the Program gate |
| K9 | `index_select` decode | 24.6 µs Full, 30 µs layer 20 at 32K; 17.2 µs at 4K (13.7 before S5b) | ≤ 20 µs at 32K, no 4K regression | fewer scoring-epilogue instructions; a cheaper multi-CTA merge; re-measure with the Engine's maximum-context state |
| K10 | `mhc` coefficient merge and scheduling | S11k qualifies compact L2 exchange at T ≤ 12; wide calls use DSMEM. S12c hides both coefficient calls in the decode/verify graph, saving 0.44 ms/token at B1 in P5. | Move the coefficient calls off the decode critical path without changing arithmetic | The captured fork/join qualifies in §8.2; eager and prefill stay serial. No further coefficient kernel change is required for this schedule. |
| K11 | DSpark on off-domain content | On S11k with one adaptive helper, C1 code gains 8.9% decode but C1 prose loses 21%. Earlier controls show resident K0 losing 26–29% in decode to base `--spec none` at C8/C12 code and C8 prose; removing ring work does not recover it | DSpark never slower than base `--spec none` by more than noise on any tested content | Keep DSpark off with one helper in the final qualification. Pricing cannot recover occupied target slots; require served parity before adopting D4 speculation as the one-helper default (§8.2) |
| K12 | Static placement on non-coding content (R1 realized, 2026-11-30) | `kExpertRouteCounts` comes from M0 coding dumps; prose routes 8.6–30% of helper-on routes to the 8.44 GB pinned host tail (code 0.6–1%). Decode fits ms/token = 10.17 + 0.273 × tail records per token (r 0.997): served C1 prose 40 vs code 92.5 tok/s with the helper; mixing prose counts into the static prior cuts prose tail reads only 23–27% and costs code about 14% | prose decode within noise of code decode once the placement settles; code unchanged | S11a qualified as opt-in (§4.5); keep static as default. Non-speculative helper C1 prose settles at 93.4 decode tok/s vs 36.6 static, near adaptive code at 95.5. The helper DSpark and primary-only cells also show prose gains, but higher-concurrency prose still lags code (§8.2) |
| K13 | Concurrent prompts prefill one at a time | at C8/C12 each 748-token prompt prefills alone (about 330 ms), so the last TTFT reaches 2.6 s (C8) and 4.2 s (C12), about 20% of wall time in 300-token cells | TTFT of a simultaneous burst close to one batched prefill | PARKED 2026-11-30 (user): prefill tok/s long/short ratio, the ceiling of packing's gain, is 2.07x on the 5090 alone but only 1.09x with the R9700 helper (748 vs 6,000 tokens: 2,331 vs 2,551 tok/s); about 1.3x modeled for two helpers. The packed implementation (primary-only P5 bit-exact over 162 rows) stays staged on branch deepseek-s11c, records in 92b48a4f3; revisit only if two-helper measurements reach ~1.3x and burst TTFT matters |
| K14 | Attribute the K12 decode intercept (S11j, 2026-11-30) | Code without the estimated mapped-tail penalty spends 8.75 ms/round (C1) and 15.88 ms/round (C8) in the CUDA graph. At C1 the largest terms are dense projections, the resident MoE branch and mHC, not CPU dispatch or a stalled helper join. | Reduce the measured tail-independent path, not the whole 10.17 ms intercept as if it were unexplained overhead. | Prioritize dense decode and mHC at C1, and the per-layer expert balance at C8 after K12. See the historical attribution below and [S17b](#s17b-whole-decode-attribution-static-one-helper-2026-12-04) for the C1–C16 static refresh. |
| K15 | Re-attribute settled adaptive decode after S11a and S11k (S12a, 2026-12-01) | Code/prose C1 spend 8.54/8.87 ms per token in the graph after the tail adjustment; C8 spends 1.99/2.71. R9700 IQ compute, not extra launch gaps, explains most of the prose C8 helper branch growth. | Reduce dense work at C1 and the per-layer resident MoE maximum at C8. | Use the CUDA and HIP layer evidence below; measure any placement change on both code and prose rather than backing out useful tail exchanges. |
| K16 | Captured decode/verify scheduling | [S13a](#s13a-captured-index-and-engram-overlap-2026-12-02) composes index and Engram projection forks with S12d: served code C1 +0.50%, C4/C8 +1.37–1.49%; prose C1 +0.62% with one tied leg. | Hide independent work without changing arithmetic or disrupting the helper path. | Keep index and Engram; keep the shared expert serial after the local Op gain failed to translate at B1. Two-helper speed is unmeasured. |

**R9700 IQ follow-up (K4–K6).** [S13b](#s13b-r9700-iq-launch-and-down-epilogue-2026-12-02)
rejected merging the three launches into a shared-resource persistent dispatch and bypassing the
single-route merge. The wide IQ1_M down gap survives removing the merge entirely; revisit down
workgroup utilization or record streaming rather than treating the entire gap as BF16 store cost.

**S13c disposition (§8.2).** No launch-spacing fusion for mailbox control (91–98% fill). The
ready R9700 import's incremental payload work is 5–11 µs, so sizing a transport change against
the full residual requires measuring both directions, not treating it as a request read. For K7,
[S14c](#s14c-l2-survival-and-dependent-launch-2026-12-03) rejects explicit weight fills on measured
zero-wait regressions. PDL without an extra fill is a Program candidate at T = 1/4/8 only.

**K14 evidence.** `ninfer-serve` at integration head `d62f5fa7d`, RTX 5090 (CUDA 13.1) and
one R9700 (`0000:13:00.0`, HIP), static placement, base artifact, `--spec none`, p-less 1.5,
12 configured lanes at the server's 8K context default, 4 GiB Engram RAM tier. Nsight Systems
2025.4.1 captured CUDA graph nodes and OS runtime calls after a 128-token warmup using the
S7c code and prose panels (`out/tmp-s7c/gap/client.py`; code prompts 748 tokens, prose 35–40).
Only complete decode rounds at the requested width enter the means. Rates are aggregate;
ms/token divides the round time by the number of sampled tokens (eight at C8).

| Panel | Full rounds | Warmup decode tok/s, not collected | Traced ms/round | Traced ms/token | Traced tok/s |
|---|---:|---:|---:|---:|---:|
| Helper, code C1 | 172 | 85.5 | 13.04 | 13.04 | 76.7 |
| Helper, code C8 | 119 | 329 | 26.94 | 3.37 | 297 |
| Helper, prose C1 | 133 | 44.6 | 28.70 | 28.70 | 34.8 |
| Helper, prose C8 | 91 | 146 | 65.48 | 8.19 | 122 |
| Primary only, code C1 | 115 | 28.9 | 34.41 | 34.41 | 29.1 |

One CUDA Graph per round covers every forward and sampler kernel (1,098 nodes with the helper,
938 without, counting kernels only). Charge overlapping programmatic dependent launches by their
extension of the timeline, not by the sum of their durations: at code C1 the raw IQ node durations
sum to 8.03 ms, but the grouping-to-merge intervals occupy 3.99 ms. The latter include mapped
expert reads, not just IQ arithmetic. Partition/publish/join are separate from the acquire kernel.

| 5090 timeline, mean ms/round | Code C1 | Code C8 | Prose C1 | Prose C8 | Code C1, no helper |
|---|---:|---:|---:|---:|---:|
| Dense attention, indexer and compressor projections | 2.75 | 2.78 | 2.75 | 2.78 | 2.74 |
| Shared expert, including activation | 0.91 | 0.93 | 0.91 | 0.93 | 0.91 |
| mHC coefficients and mix | 1.03 | 0.97 | 1.02 | 0.96 | 1.02 |
| Sparse MQA / index selection / attention state, norms and quantizers | 0.48 / 0.11 / 0.30 | 0.94 / 0.11 / 0.36 | 0.47 / 0.05 / 0.30 | 0.80 / 0.05 / 0.37 | 0.48 / 0.11 / 0.30 |
| Engram activation and projection (injection included in mHC) | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 |
| Router projection and selection | 0.35 | 0.36 | 0.35 | 0.35 | 0.35 |
| Head and sampler | 0.31 | 0.32 | 0.30 | 0.32 | 0.30 |
| Local routed IQ, including mapped reads | 3.99 | 15.41 | 19.67 | 55.72 | 26.92 |
| Mailbox partition/publish/join / acquire | 0.25 / 0.53 | 0.32 / 1.97 | 0.26 / 0.49 | 0.34 / 0.76 | — |
| Embedding, residual add and internal graph gaps | 0.15 | 0.15 | 0.15 | 0.15 | 0.13 |
| **Graph span (including acquire waits)** | **11.29** | **24.76** | **26.86** | **63.69** | **33.41** |
| CPU preparation through first H2D API (includes Engram gather) | 0.20 | 0.62 | 0.27 | 0.41 | 0.17 |
| Input H2D submission and helper start | 0.05 | 0.06 | 0.05 | 0.06 | 0.02 |
| Traced graph submission to first kernel | 1.26 | 1.22 | 1.18 | 1.22 | 0.74 |
| Graph end through sampled-token sync | 0.24 | 0.29 | 0.34 | 0.11 | 0.06 |

- **Mapped reads versus resident work.** The IQ interval has two separated modes: code's short
  layers are below 85 µs at C1 and 240 µs at C8, versus slow layers over 300 µs. The slow mode
  dominates prose and the primary-only control, without a corresponding rise in dense kernels or
  helper waits. The same IQ kernels dereference the mapped expert table; these reads are not
  CUDA memcpy events. Replacing slow IQ layers (>140 µs at C1, >275 µs at C8) by that layer's
  short-mode mean (from code where prose has no short samples), and restoring the corresponding
  short-mode acquire, estimates **net** mapped penalties of **2.54 / 8.89 ms/round for code**
  and **17.79 / 46.56 for prose** (C1 / C8); helper-off C1 code is **25.15 ms**. This is a
  timing-mode estimate, not a PCIe byte or route count. The inferred tail-independent graph
  spans are 8.75 / 15.88 ms for code and 9.07 / 17.13 ms for prose. At code C8, removing the
  slow mode exposes about 1.55 ms more acquire time: a tail improvement does not save the whole
  reduction in local IQ time.
- **Helper.** On actual code rounds, publish-end to acquire-end accumulates 5.50 / 18.38 ms;
  after the short-mode substitution it is 2.95 / 9.50 ms. This is the overlapping branch envelope,
  not R9700 busy time. The exposed acquire within it (poll plus response copy) is 0.53 / 1.97 ms
  as traced and an estimated 0.58 / 3.52 ms without tail stalls. Acquire has a ready-response mode
  near 3–4 µs at C1 and 5–6 µs at C8. CUDA traces cannot split HIP compute, mailbox/wire time and
  idle time behind the local branch; an R9700 optimization needs per-layer device timestamps.
- **CPU boundaries.** Graph-internal launch gaps total about 0.10 ms per round. The 1.2 ms
  submission in the node captures is almost entirely in `cudaGraphLaunch`; the S7c graph-level
  C8 code trace, on an earlier build, measured 0.10 ms in that API. Treat the node-trace number as
  profiler-sensitive, not a production saving. The helper joins before the host enqueues a 4 B
  per lane sampled-token D2H, which takes under 1 µs on average. Most CUDA stream-sync API time
  overlaps the graph; the median entire post-graph interval is 0.10 ms at both code widths (the
  means include a few long stalls). H2D flight is 3–5 µs per round. With no SSD `pread`, the whole
  CPU preparation interval averages 22 / 69 µs for code and 24 / 72 µs for prose; this bounds
  hashing and RAM/row-cache hits together with CPU bookkeeping, not RAM hits separately.
  Engram `pread` spans, including parallel workers and zero-read rounds, average 0.11 / 0.46 ms
  for code and 0.17 / 0.27 ms for prose. `Program::upload_columns` gathers before graph launch,
  not under layer 0 as assumed in §4.4.

**Reconcile with §7.1.** The 10.17 ms K12 intercept is the round with zero *tail* records, not
§7.1's fixed-overhead term. No DSpark ring/draft or verify split applies. In **ms/round**:

| §7.1 term (C1 / C8) | Model | Measured code, tail-adjusted where applicable |
|---|---|---|
| Pre-MoE dense (attention/indexer/compressor, `hc_fn`, router projection, Engram) | 2.94 / 2.94 at 1.43 TB/s | 3.77 / 3.75. The `hc_fn` coefficient kernels alone are 0.75 / 0.69, including reductions and Sinkhorn, versus a 0.11 ms weight-read floor; this row is not pure bandwidth. |
| Per-layer MoE maximum, including shared expert, local IQ and helper | Shared 0.68 plus local IQ at 1.2 TB/s versus helper IQ at 0.45 TB/s, 1.20 ms round of exchange startup plus about 0.10 / 0.79 wire, overlapped. With the model's 55/43/2% shares and uniform distinct-count formula, the no-tail branch maximum is about 3.3 / 16.1. | 3.21 / 9.82 including partition/publish/join. Local IQ alone is 1.39 / 4.98; shared including activation is 0.91 / 0.93. C8 does not realize the modeled uniform helper branch; these traces do not identify achieved per-card bandwidth. |
| Mapped host reads | 45 GB/s; 8.6 MB per average record, about 0.19 ms before overlap | Slow code layers add 2.54 / 8.89 net per round (about 0.47 ms per affected layer at either width); layers can touch multiple records. K12's fitted 0.273 ms/record is separate evidence, not this trace's measured link rate. |
| Head and sampling | 0.37 / 0.37 | 0.31 / 0.32. |
| Launch, fixed compute and attention/KV | 0.40 launch + 1.00 fixed compute + 0.02 / 0.16 column compute + 0.013 / 0.10 KV/index reads at 32K | 1.47 / 1.99 of the graph remains after the dense, MoE and head rows: chiefly attention/index/state (0.89 / 1.40 at these short contexts), mHC mix (0.28 / 0.28) and router selection (0.22 / 0.22), not graph-node gaps. KV-only bandwidth was not isolated. |
| Exposed Engram and host boundary | 0.19 Engram; no separate settle/readback term | Preparation including Engram 0.20 / 0.62; other host boundaries excluding the profiler-sensitive graph submission 0.29 / 0.34, with median post-graph 0.10 / 0.10. |

Thus the tail-adjusted **C1 graph already spends about 7.3 ms on the pre-MoE dense/coefficients,
resident MoE branch and head**, all outside the model's roughly 1.6 ms fixed-overhead line. The
remaining graph and Engram preparation are about 1.7 ms, not an extra 8 ms of idle time. The
larger-than-modeled C1 pre-MoE term and exposed Engram at C8 are genuine differences; the
Flash-Next 4 ms/token reference is not a measurement of this model's non-weight overhead.

**Ranked tail-independent contributors and next experiments.** Values and conditional savings
are **ms per emitted token at C1 / C8** on code. Savings are budgets for experiments, not
predictions to add together; the MoE branches can hide each other's improvements.

| Rank at C1 | Contributor, C1 / C8 | Candidate and saving, C1 / C8 |
|---|---|---|
| 1 | Dense projections and shared GEMVs: 3.59 / 0.45 | Tune the short-column W8/Q5_K A8 paths (K7), starting with `q_b`, `output_a` and `output_b`. A 10–15% shorter sum is 0.36–0.54 / 0.045–0.068 before shared-branch overlap. |
| 2 | Resident local IQ: 1.39 / 0.62 | Tune grouped small-column IQ (K1/K2), then balance the per-layer branch rather than aggregate residency bytes. A 10% shortening gives at most 0.14 / 0.062 locally; count only the portion not replaced by helper wait. |
| 3 | mHC: 1.03 / 0.12 | Retile the 24 coefficient dots over more SMs and test the L2 exchange against DSMEM (K10); preserve the coefficient and mixing semantics. A 25–40% cut to the coefficient kernels alone is 0.19–0.30 / 0.022–0.034. |
| 4 | Attention, index selection and state: 0.89 / 0.18 | Start with the short-context sparse MQA grid and the norm/quantization boundaries. A 20–30% cut is 0.18–0.27 / 0.035–0.053; index selection alone is only 0.11 ms/round here. |
| 5 | Mailbox control and exposed acquire, without tail stalls: 0.83 / 0.48 | Isolate the late layers, then rebalance placement or shorten the helper IQ chain (K4/K5). Saving one quarter of the exposed acquire gives 0.15 / 0.11; do not optimize the host sync as if it paid this cost. |
| 6 | Router 0.35 / 0.045; head/sampler 0.31 / 0.040 | Try a fused small-T router projection/top-six (0.07–0.11 / 0.009–0.013 for a 20–30% cut); the head is already below budget. |
| 7 | CPU preparation including Engram: 0.20 / 0.077 | Use the existing layer-1 and layer-14 slack to overlap the two row gathers and transfers with early forward work. Hiding half to all of the observed SSD-read spans saves about 0.06–0.11 / 0.029–0.057; do not start with the RAM lookup path. |

For prose, K12 remains the first lever: the tail penalties above are 17.79 / 5.82 ms/token, much
larger than every fixed-path candidate. For code C8, the combined resident MoE branch is the
largest tail-independent cost. Measure that branch after changing tail residency, because its
helper wait is partly hidden in the current placement. No implementation changes in S11j.

**S12b, untraced two-card timing after adaptive warmup.** The RTX 5090 (CUDA 13.1) and one
R9700 (gfx1201) served the S7c chat panels with the base GSQ-RCO Coder artifact, 12 startup lanes,
8,192 context, auto KV, default 4 GiB Engram RAM, adaptive residency, `--spec none`, p-less 1.5,
and seed 7711. A fresh server per cell warmed on the same prompt panel for eight waves (24 for
prose C8). Waves capped at 768 tokens per row at C1 and 512 elsewhere; the two measured waves
used caps of 1,024 and 512, respectively. Every request reached its cap. `round-timing` (§4.5)
contains 2,049 full-width C1 rounds and 1,025 per wider cell, including three warm rounds per
cell beyond the programmed skip. All stamps were valid. These are repeated-panel plateaus;
movement remained enabled. Both GPU locks and the build lock covered each job.

| Panel | 5090 replay (ms) | 5090 local / wait (ms) | R9700 busy / wait (ms) | Mapped records/round | Client tok/s |
|---|---:|---:|---:|---:|---:|
| Code C1 | 8.666 | 2.676 / 0.417 | 2.090 / 6.104 | 0.68 | 108.9 |
| Code C4 | 12.616 | 4.824 / 1.957 | 5.766 / 6.357 | 1.50 | 259.9 |
| Code C8 | 16.621 | 6.938 / 3.376 | 9.168 / 6.889 | 2.46 | 365.8 |
| Code C12 | 20.662 | 8.724 / 4.702 | 12.166 / 7.881 | 3.44 | 422.4 |
| Prose C1 | 9.444 | 2.804 / 1.114 | 2.984 / 5.976 | 1.79 | 101.8 |
| Prose C8 | 22.555 | 8.288 / 8.098 | 14.748 / 7.288 | 8.05 | 325.1 |

The 5090 local column is only the overlapping post-publication branch (shared and local routed
experts); primary replay also includes the dense work and head. R9700 wait excludes its first
import (launch and first publication); its later waits include inter-layer primary work and do
not make the primary expert branch critical. For layer attribution, count materially exposed
helper time when the mean 5090 acquire wait is at least **10 µs**, above the usual few-microsecond
ready-response poll. The other layers are primary-side or near balance at that resolution. This
is a layer-mean exposure classification, not a fixed per-round assignment: a mapped record can
make the primary critical on a round that would otherwise wait for the helper.

| Panel | Layers with materially exposed R9700 latency (zero-based) | Other layers | Peak 5090 waits (layer: µs) |
|---|---|---|---|
| Code C1 | 0–2, 12–13, 15, 18–19, 22–23, 27, 33, 35, 37–39 (16) | 3–11, 14, 16–17, 20–21, 24–26, 28–32, 34, 36 | 23: 22; 38: 21; 19: 21 |
| Code C4 | All except 25, 28, 31 (37) | 25, 28, 31 | 38: 111; 19: 100; 23: 100 |
| Code C8 | All except 25 (39) | 25 | 38: 196; 23: 180; 15: 177 |
| Code C12 | All except 25 (39) | 25 | 38: 258; 15: 245; 23: 245 |
| Prose C1 | All except 6 (39) | 6 | 39: 64; 19: 53; 35: 52 |
| Prose C8 | All 40 | None | 38: 330; 35: 308; 19: 308 |

The primary dominates whole-round code C1: the helper is waiting for about three quarters of its
span, and the primary's full set of acquire polls takes only 0.42 ms. At code C8 the helper
exposes 3.38 ms of acquire including polling, and at prose C8 that grows to 8.10 ms across the
model, not just the last layers. A whole-round busy comparison would miss these per-layer
bottlenecks, because the primary also performs the serial dense work. Use exposed waits and the
MoE branch lengths, not the raw gap between the two busy totals, to price a placement change.

- **C1 intercept:** this settled code cell is **8.39 ms tail-free replay + about 0.27 ms net
  mapped penalty**, not 9.2 + 1 ms. The 1,144 actually zero-tail rounds average 8.394 ms; all
  2,049 average 8.666 ms. The last two requests averaged 112.6 decode tok/s excluding prefill
  (about 8.88 ms per emitted token including host boundaries). The CUDA replay excludes Engram
  gather and sampled-token readback; a served token time is not a tail-free graph intercept.
- **K14 slow IQ mode:** for code C1/C8, condition on whether the executed layer routed to at
  least one mapped record, then weight the same-layer means by the count of mapped-active
  rounds. Local branch means go from **61/150 µs resident to 471/592 µs mapped**. The mean
  acquire in those same strata goes from **9.4/86.5 to 1.7/2.4 µs**: the extra time is on
  the primary with mapped records, not a longer helper response. This confirms the mapped-read
  attribution of K14's slow mode without charging CUDA/HIP profiler launch delays. It is not an
  isolated PCIe bandwidth measurement. Replacing each mapped-active layer's local-plus-acquire
  mean with its resident mean estimates net penalties of **0.27 / 0.59 / 0.83 / 1.02 ms**
  for code C1/C4/C8/C12 and **0.65 / 1.46 ms** for prose C1/C8, after accounting for the
  helper wait that the slow local branch hides. These are conditional estimates, not exact
  same-route counterfactuals: resident and mapped samples can have different routed loads.

Tail reuse is the fraction of distinct mapped lookups that saw the same `(layer, expert)` in
pinned RAM in a prior decode round within the window. Denominators start after the first 64
measured forwards. This is temporal locality, not a hit rate for a finite cache with eviction.

| Panel | Tail lookups in denominator | Within 1 round | Within 4 | Within 16 | Within 64 |
|---|---:|---:|---:|---:|---:|
| Code C1 | 1,375 | 5.0% | 11.1% | 19.1% | 34.1% |
| Code C8 | 2,425 | 5.7% | 11.0% | 21.3% | 40.7% |
| Prose C1 | 3,573 | 18.7% | 28.0% | 37.7% | 50.0% |
| Prose C8 | 7,945 | 13.3% | 27.7% | 41.7% | 63.4% |

**S12b qualification.** P5 with timing enabled preserved bitwise graph/eager identity at
B1/B4 decode and W4 verify (32/128/60 rows); no greedy sampling mismatches, and all 7,680
records passed the settled residency checks. All seven timing classes had 40 layers and no
invalid rounds. Timing-off P5 used matched placements and two executions of each build in ABBA
order per panel, 128 speed rounds per cell, p-less 1.5, helper adaptive. Rates are baseline →
telemetry build with the variable unset, aggregate tok/s:

| P5 panel | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|
| Code | 112.43 → 112.38 | 298.87 → 298.73 | 427.40 → 427.61 | 515.18 → 515.35 |
| Prose | 86.42 → 86.61 | 174.55 → 174.65 | 245.25 → 245.49 | 303.98 → 304.80 |

All eight ABBA legs passed P5. The relative differences are −0.05% to +0.27%; there is no
material off-path overhead and no speed gain to promote through a served A/B. The untraced
served cells above measure attribution, not a speedup. Locked job time was 34 min 45 s, including
startup and the readiness-wrapper retry, excluding queue and idle-check time.

**S12k, C16 and 3M shared KV experiment (2026-12-02).** On an RTX 5090 (CUDA 13.1) and one
R9700 (gfx1201, adaptive residency), short-context decode continued to scale from 12 to 16
requests with the base GSQ-RCO Coder artifact and 4 GiB Engram. This was a decode-only,
branch-local build; no DSpark measurements used it. The extra four streams used distinct
sources, not repeats of streams 0–3: P5 used M0 teacher sequences 12–15 for code and four
additional public-domain works for prose. Serving kept the first 12 S7c prompts and added
four different C++ excerpts or four different prose prompts. Rates describe these fixed
panels, not a general traffic distribution.

| Panel | P5 B12 → B16 aggregate tok/s | P5 B12 → B16 ms/round | Served C12 → C16 client tok/s | Served mean TTFT C12 → C16 |
|---|---:|---:|---:|---:|
| Code | 541.3 → 602.8 (+11.4%) | 22.17 → 26.54 | 419.5 → 464.8 (+10.8%) | 2.00 → 2.62 s |
| Prose | 320.9 → 380.2 (+18.5%) | 37.39 → 42.09 | 373.2 → 415.6 (+11.4%) | 0.57 → 0.73 s |

P5 timed graph replay at p-less 1.5, with timing instrumentation off, 128 rounds per batch
and matched startup geometry. Separate parity runs on both panels gave 512/512 bit-identical
B16 graph/eager logit rows at held residency. B16 versus solo stayed inside the route floor:
mean KL 0.00324/0.00640 and top-1 agreement 99.2%/97.9% for code/prose. There were no greedy
sampling mismatches or invalid B16 timing stamps (96 rounds per panel); all 7,680 settled
records passed on each panel. The HTTP cells used fresh servers with the same 16 startup lanes,
8,192 max context, 131,072 shared KV tokens, p-less 1.5 and seed 7711. After 8 code or 24 prose
warm waves, each arm ran two measured 512-token waves, all requests reaching their caps and
all 1,022 measured decode rounds at the requested width. Mean inter-token latency increased
21.4 → 24.8 ms (code) and 30.1 → 35.8 ms (prose). Both device locks and the build lock covered
paired timing; total locked GPU job time was 33 min 55 s, excluding queue and idle checks.

With `--kv-capacity 3000000`, C16 startup allocated 46,875 pages and reported 2.58 GiB of runtime
state. All 16 short code requests completed the 512-token cap in each of three waves, with
511 full-width decode rounds in the last wave and all pages returned. Compared with the
131,072-token pool, primary expert slots fell from 23.13 to 20.75 GiB, the one helper's bank
stayed at about 30.40 GiB, and primary startup free memory was 840.5 MiB. This is an allocation
and serving smoke, not a throughput result at a populated 3M-token pool or a 1M-token request.
The pool is 890 B/token; at the planning table's C12 auto baseline (1,572,864 tokens), the C16
3M pool and four extra lanes add about 1.29 GB before graphs. At the 23.4/32.8/32.8 GB two-helper
budget without DSpark, S10's nominal no-tail map fits all experts; its per-layer model gives
17.54 → 20.88 ms/replay (684 → 766 aggregate tok/s) at short C12 → C16. This is a coding-prior
projection, not measured three-card throughput.

**S14a adoption.** DeepSeek sets a target-local C16/3M ceiling. Auto reserves a page-rounded
max context on each lane and rejects totals above 46,875 pages. The shared executor carries 16
request rows, and mailbox wire v6 carries 128 packed columns (16 × 8) with eight bits each for
width and compact count. Qwen's lane, verify and split geometry is unchanged. DSpark sizes its
staging and fixed-arm graphs for C16; adaptive C13–C16 runs K0 rather than extrapolating the
measured C1–C12 table.

**S14a qualification (2026-12-03, one helper).** RTX 5090 (`sm_120a`, CUDA 13.1) and one R9700
(`gfx1201`, HIP 7.15), adaptive expert residency on the reviewed C16 build. The IQ mailbox
matched payload bytes through T128 including full, partial and empty packets; publication-word
atomicity ran 60 seconds in each direction with zero tears, regressions or timeouts. The IQ
partition exact oracle passed at T16 and T128; the DSpark Op oracle passed B12 and B16 K5, and
both Ops passed memcheck and racecheck. The C16 cancellation/compaction executor test and the
unchanged Flash-Next helper graphs through T96 passed.

P5 used the base GSQ-RCO Coder artifact, 1,100-token prompts and 32 teacher-forced decode steps.
B16 graph/eager matched 512/512 logit rows at held residency for each panel. B16 against solo
had mean KL 0.00212/0.00582 and top-1 agreement 98.83%/96.88% for code/prose. There were no
sampling mismatches; B2 W2/W4/W8 passed the verify route floor, B2 W4 verify graph/eager was
bit-identical, and all 7,680 settled expert records passed on both panels.

The served comparisons used fresh C16-configured servers, 8,192 max context, 131,072 shared KV
tokens, 4 GiB Engram RAM and speculation off, with p-less 1.5 and seed 7711. They used the S12k
panels (first 12 prompts common, four distinct prompts added at C16). Each arm warmed eight
code or 24 prose waves, then measured two waves with a 512-token cap per request. All measured
requests reached their caps, and all 1,022 measured decode rounds per arm ran at the requested
width. Aggregate rates are emitted tokens divided by total client wall time of the two waves;
TTFT and decode latency are server means per request.

| Panel | Client tok/s, C12 → C16 | TTFT, C12 → C16 | Decode ms/token, C12 → C16 |
|---|---:|---:|---:|
| Code | 433.9 → 483.3 (+11.4%) | 2.00 → 2.63 s | 20.44 → 23.38 |
| Prose | 386.2 → 433.3 (+12.2%) | 0.60 → 0.82 s | 28.94 → 33.93 |

The measured-wave ranges did not overlap: 433.7–434.0 vs. 481.5–485.1 tok/s for code and
384.8–387.5 vs. 431.2–435.4 tok/s for prose. C16 raised aggregate throughput on both panels at
higher individual-stream latency. Paired timing held both GPU locks and the build lock;
qualification used 41 min 41 s of device-job time excluding lock waits and idle checks. A natural
stop in a prose warmup exposed an overly strict client assertion; the matched prose pair was
rerun allowing normal stops and counting actual emitted tokens. No product code changed.

At explicit 3M, the server allocated 46,875 pages and 2.58 GiB of runtime state. All 16 code
requests reached the 512-token cap in each of three waves, the last with 511 full-width decode
rounds; all pages were returned. The primary expert allocation was 20.75 GiB (23.13 GiB at
131,072 tokens), the helper bank was 30.40 GiB and 602.5 MiB of primary memory remained free
after startup. With the DSpark companion and the same pool, all 16 constrained requests
returned valid JSON; 44 timed B16 forwards used W1 and no B13–B16 forward used drafting. Fixed
K5 recorded 37 B16 W6 forwards with zero invalid timing stamps, reached 128 tokens on all 16
requests and accepted 1,317 of 3,478 draft tokens across the wave (37.9%). Both runs returned
all KV pages.

A separate C16 auto test at max context 258 resolved 80 pages, not the 65 obtained by rounding
the sum. All 16 equal-length requests held their full reservations, ran 219 full-width decode
rounds and stopped at context capacity (the final emitted token is not entered into KV). The
state/Op boundary fixture used a 3M physical pool and a 1,048,576-position logical table: at
position 1,048,575, compression bytes, selections and attention were identical with physical
page 46,874 versus control page 16,383 for all four sources. It seeded only the last two logical
pages, exercised the pending ratio-2 pair, refused a blocked final-page reservation and a request
past the table limit, readmitted on release, and returned every page. Memcheck found no errors.
This is not a full million-token generation or an occupied-3M throughput measurement. The final
two-R9700 topology still needs its pair Op/transport checks, B16 parity, matched serving and
3M/DSpark smoke after integration.

**S14a non-regression gate (2026-12-03).** A is integration base `04813dcc6`, built separately;
B is the C16 product at `6703f6348` (the product code at `6353d6c53`). Both are CUDA 13.1/HIP
7.15 Release builds on the same RTX 5090/R9700. P5 on each fixed 12-prompt panel used a 12-lane
Program, 1,100-token base prompts, 32 parity steps, and 128 p-less 1.5 rounds per cell (one warmup
excluded) with the base artifact, no DSpark and adaptive expert residency. Timing instrumentation
was off. Both device locks and the build lock covered each ABBA or served pair. All eight P5
legs passed parity and the 7,680 settled-record checks; pre-movement device, helper and host
expert byte totals matched across legs.

| Panel | Batch | A1 / B1 / B2 / A2, ms/round | B vs. A latency | Repeat drift |
|---|---:|---:|---:|---:|
| Code | 1 | 8.411 / 8.417 / 8.400 / 8.408 | −0.01% | 0.20% |
| Code | 4 | 12.992 / 13.019 / 13.007 / 12.998 | **+0.14%** | 0.09% |
| Code | 8 | 17.880 / 17.928 / 17.920 / 17.884 | **+0.23%** | 0.05% |
| Code | 12 | 21.908 / 22.040 / 21.941 / 21.930 | +0.33% | 0.45% |
| Prose | 1 | 11.347 / 11.482 / 11.386 / 11.639 | −0.52% | 2.54% |
| Prose | 4 | 21.466 / 21.835 / 21.548 / 21.672 | +0.57% | 1.33% |
| Prose | 8 | 31.498 / 32.073 / 31.620 / 31.846 | +0.55% | 1.43% |
| Prose | 12 | 37.090 / 37.796 / 37.115 / 37.449 | +0.50% | 1.83% |

Times are wall milliseconds per packed decode round in P5. The latency delta compares the
means of the two legs per build. Drift is the larger same-build leg-to-leg difference divided
by the A mean; it is an observed spread, not a confidence interval. Only code B4 and B8 were
slower beyond this spread, with both B legs slower than both A legs.

The follow-up served C12 A/B used the same first 12 chat prompts in each arm, startup C12,
8,192 max context, 131,072 KV tokens, 4 GiB Engram, speculation off, p-less 1.5 and seed 7711.
After eight code or 24 prose warm waves, both measured waves per arm completed all 12 × 512
output tokens and 1,022 decode rounds at exact width 12.

| Panel | Client tok/s A → B (measured-wave ranges) | Mean TTFT A → B | Mean decode ms/token A → B |
|---|---:|---:|---:|
| Code | 436.9 → 437.5 (+0.13%), 434.8–438.9 vs. 436.7–438.2 | 1.992 → 2.002 s | 20.28 → 20.23 |
| Prose | 380.2 → 387.8 (+1.98%), 377.9–382.5 vs. 386.6–388.9 | 0.578 → 0.580 s | 29.50 → 28.89 |

No served C12 throughput loss appeared in either pair. Those runs do not invalidate the B4
and B8 P5 results, so the strict no-slower-cell gate is not established. Total GPU job time was
35 min 23 s, excluding queue and idle checks. No product code changed.

**S14a attribution (2026-12-03).** With the same code-panel P5 workload, compare A
(`04813dcc6`, v5/T96), C (`6703f6348` product, v6/T128), and V (a separate C scratch build
with `kMaximumConcurrency` and DeepSeek `kMaxLanes` back at 12, still v6/T128). V omits the
four unused DSpark policy entries and preserves the C harness's workload at 12 configured
lanes. Both launch blocks are mirrored: each build's two positions have the same midpoint,
so linear launch-order drift cancels in its mean. The second block rotates the builds to
change which one runs back-to-back. All 12 legs passed parity and matched expert allocation
sizes and movement counts (17 epochs, 76 primary/RAM exchanges, no helper/RAM exchanges,
drops or sampling mismatches, 7,680 settled records verified per leg).

| Code cell | Launch order | ms/round in launch order | C vs. A | V vs. A | C vs. V | Repeat drift |
|---|---|---|---:|---:|---:|---:|
| B4 | A C V V C A | 12.9968 / 13.0305 / 13.0433 / 12.9904 / 12.9863 / 12.9847 | +0.136% | +0.201% | −0.065% | 0.407% |
| B4 | V A C C A V | 12.9714 / 12.9854 / 12.9811 / 13.0138 / 12.9854 / 12.9918 | +0.093% | −0.029% | +0.122% | 0.251% |
| B8 | A C V V C A | 17.9959 / 17.9499 / 17.9301 / 17.9403 / 17.9837 / 17.8767 | +0.170% | −0.006% | +0.176% | 0.665% |
| B8 | V A C C A V | 17.8816 / 17.8867 / 17.9222 / 17.9315 / 17.9239 / 17.9239 | +0.120% | −0.014% | +0.135% | 0.237% |

Drift is the largest of the three same-build repeat differences divided by the A mean.
The C-over-A slowdown recurs in the means of both blocks, but not beyond repeat drift.
B4 does not consistently separate the variants: the C-vs.-V and V-vs.-A signs flip.
At B8, V tracks A in both blocks while C is slower than V by 0.14–0.18%. That pattern
points toward the compiled lane ceiling rather than v6/T128, but is not larger than the
observed repeat spread and does not establish a cause or show that the original result was
solely a cross-build artifact. The attribution run did not clear the strict merge gate.

P5 calls `Program` directly, not the Engine executor. The graph tables, KV state and helper
mailbox allocation already use the configured 12 lanes (a T96 mailbox with the eight-column
verify bound); the v6/T128 builds still change the wire encoding and IQ partition kernel
specialization. The `Forward` commit and iota lists grow from 48 to 64 bytes each, but each
fits one 256-byte-aligned arena slot in either build, so they do not shift subsequent device
buffers. DSpark scratch is not allocated. The remaining lane-dependent layout candidates
are host-side: `Program::decode` value-initializes `kMaxLanes` Engram segments even though
it fills and passes only the active prefix, and `Program::spec_extents_` changes the layout
around the adaptive movement fields. Initializing just the active prefix and sizing
lane-owned staging by the runtime configuration would remove those specific differences in
work and storage, but this experiment does not show either is responsible or that such a
change would recover the B8 time. GPU job time was 18 min 28 s, excluding queue and idle
checks. No product code changed.

**S14a active-row staging gate (2026-12-03, one helper).** `3066db875` writes only active
Engram rows in decode and both verify paths, sizes staging by configured lanes, and packs
DSpark transfers by active shape without changing captured addresses for that shape.
Compare A (`04813dcc6`) against B (`3066db875`, rebuilt with the comment-only `774c3f7af`)
using the same Release CUDA 13.1/HIP 7.15 builds, RTX 5090/R9700, code/prose panels, adaptive
expert residency and 12-lane P5 workload above, with no DSpark or round stamps. All 12 legs
passed P5 parity, had zero sampling mismatches, matched expert allocation and movement
counts within each panel, and verified all 7,680 settled records per leg.

| Panel/block | Batch | ms/round in launch order | B vs. A latency | Repeat drift |
|---|---:|---|---:|---:|
| Code 1, ABBA | 1 | 8.4107 / 8.4066 / 8.4031 / 8.3829 | +0.095% | 0.332% |
| Code 1, ABBA | 4 | 12.9919 / 12.9980 / 12.9906 / 13.0150 | −0.070% | 0.178% |
| Code 1, ABBA | 8 | 17.9084 / 17.8705 / 17.9597 / 17.8853 | +0.102% | 0.499% |
| Code 1, ABBA | 12 | 21.9868 / 21.9492 / 21.9717 / 21.9047 | +0.067% | 0.374% |
| Code 2, BAAB | 1 | 8.3980 / 8.4104 / 8.4103 / 8.4057 | −0.101% | 0.091% |
| Code 2, BAAB | 4 | 12.9948 / 12.9980 / 13.0016 / 13.0145 | +0.037% | 0.151% |
| Code 2, BAAB | 8 | 17.9206 / 17.8703 / 17.9301 / 17.8630 | −0.047% | 0.334% |
| Code 2, BAAB | 12 | 21.8961 / 21.9166 / 21.9227 / 21.9119 | −0.072% | 0.072% |
| Prose 1, ABBA | 1 | 11.4377 / 11.2937 / 11.4961 / 11.4556 | −0.452% | 1.768% |
| Prose 1, ABBA | 4 | 21.3061 / 21.2993 / 21.6829 / 21.3881 | +0.675% | 1.797% |
| Prose 1, ABBA | 8 | 31.1562 / 31.0594 / 31.0554 / 32.0639 | −1.748% | 2.872% |
| Prose 1, ABBA | 12 | 36.8990 / 36.6010 / 36.6167 / 36.7020 | −0.521% | 0.535% |

Latency compares the two-leg means; drift is the largest same-build repeat difference within
each block divided by the A mean. No cell was slower beyond drift. Code B4 and B8 changed
sign between the two blocks, so the approved baseline gate passes without establishing a
speedup or proving the cause of the earlier sub-percent differences.

DSpark B12/B16 K5 proposal oracles passed with clean CUDA memcheck and racecheck. The exact
rollback Op oracle also passed. On the real companion artifact with one helper, a Program
fixture forced singleton target masks and mixed extents at B4 and B16. K5, K2 and K5 graph
replay matched the expected licensed tokens, clamped extents, full penalty-count pool before
and after rollback, and per-lane commit frontiers exactly. The fixture published nonempty
partial prefixes in every round, cancelled one row at each width's final K5 replay, and
returned all pages.

At a 3M pool, three C16 serving waves returned all 46,875 pages and had zero invalid round
stamps. Adaptive constrained prose returned 16 valid JSON objects with 35 B16 W1 forwards
and no B13–B16 drafting. Fixed K5 code reached 128 tokens on all 16 streams, with 37 B16 W6
forwards and 1,317/3,478 drafts accepted, matching its prior aggregate checks. Fixed K5
constrained prose returned 16 valid JSON objects, with 12 B16 W6 forwards and 563/1,730 drafts
accepted. These are correctness and accounting checks, not a served speed claim. The
one-helper staging gate passes; the final pair remains unqualified. GPU job time was
23 min 44 s, excluding queue and idle checks.

**S11k, K14 rank 3 — mHC coefficient retile.** At T = 1–12 a CTA owns one FP32 weight row and
one of eight K slices, reusing the weight slice for up to four columns. A stream-ordered second
launch reduces the partials and evaluates the same coefficient epilogue. Wider calls retain
cluster reduction. The FP32 per-thread dot, warp, and slice accumulation order is preserved, and
the caller supplies at most 9,600 bytes from the forward's existing phase arena.

On the RTX 5090 (CUDA 13.1), the public Op's 64-weight CUDA Graph chain took **8.94 → 7.36 µs** at
T = 1, **8.82/8.86 → 5.76/5.81** at T = 2/3, **8.83 → 6.06** at T = 4,
**8.43 → 7.44** at T = 8 and **12.38 → 8.74** at T = 12. The T = 13/96/4,096 controls changed
less than 0.2%. These are means of two run medians per variant in ABBA order. The independent
FP64 mHC suite passed; memcheck and racecheck were clean. DSpark's B1 greedy checks and B2
p-less acceptance smoke passed with the companion artifact.

P5 with the base GSQ-RCO Coder artifact, 1,100-token base prompts, p-less 1.5, and 128 speed rounds
per width. All invariants and placement byte counts matched, including graph/eager exactness.
Aggregate decode tok/s, means of the isolated ABBA runs:

| Placement | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|
| Primary only | 39.19 → 39.60 | 60.92 → 61.96 | 75.29 → 74.96 | 81.36 → 80.95 |
| One R9700 | 107.67 → 109.02 | 272.44 → 276.08 | 393.22 → 394.14 | 465.66 → 470.34 |

Serving used the K14 static one-helper placement at p-less 1.5, no speculation, with a 128-token
warmup and 300 timed tokens per request. Decode sums the server's rates over the full-width
batch; client throughput also includes prefill. Both use means of the isolated ABBA runs.

| Panel | Concurrency | Decode tok/s | Client tok/s |
|---|---:|---:|---:|
| Code | 1 | 93.85 → 94.95 | 85.75 → 86.65 |
| Code | 8 | 326.0 → 327.2 | 245.70 → 246.05 |
| Prose | 1 | 39.40 → 39.30 | 39.05 → 39.00 |
| Prose | 8 | 130.0 → 130.8 | 126.70 → 127.55 |

The cleared gain is about **1.2% for served code C1**. Primary-only P5 at B8/B12 and the other
served cells show no clear change at the resolution of these repeats. Op, P5 and serving timing
held both GPU locks and the build lock.

**S11k, K14 rank 4 — independent sparse-MQA tiles (not landed).** For selected attention at
T = 1–12, independent compute CTAs skipped fully empty tiles, then a separate launch merged
FP32 softmax state. The FP64 oracle passed, including selection holes and the T = 12/13 dispatch
edge; memcheck, racecheck and synccheck were clean. In isolated ABBA on the RTX 5090 (CUDA 13.1),
warm CUDA Graph Op latency at 1,024 tokens (ratio 2, I8G32) was **11.80 → 13.91 µs** at B1,
**18.05 → 15.86** at B4, **24.12 → 20.89** at B8 and **31.13 → 33.09** at B12. Window-only
and T = 16 warm controls stayed within 0.3%. The B1 penalty held at all tested contexts (64
through 32,768), and both warm and cold B12 latency regressed past short contexts. The B8 gain
at 1,024 tokens removes only about 0.13 ms per round even if every layer benefits, against the
24.76 ms K14 code graph span. The broad route was dropped at the Op gate; no Program or serving
win is claimed.

**S11k, K14 rank 5 — one-helper layer timing.** ROCm core-10.0 kernel traces on the R9700
(`0000:13:00.0`) used unchanged p-less 1.5 code serving with no speculation, the GSQ-RCO Coder
artifact, and the static one-helper placement. Two captures per width contain 289 complete
full-width C1 rounds and 286 C8 rounds each. The sums of the helper's group, gate|up and down
kernel durations are **1.86 / 7.74 ms per round** (C1 / C8); the gate|up alone is 1.14 / 4.73 ms.
The helper's IQ span from group start through down completion, including the gaps between
these launches but not request import, is 2.44 / 8.40 ms. Import includes waiting for the next
CUDA publication; it is not exposed wait or a pure copy cost.

At C8, the largest late-layer IQ spans are 330 µs (layer 38), 294 µs (39), 255 µs (35) and
242 µs (37). Layers 32–39 account for 1.90 ms of the R9700 IQ span and had roughly 0.65 ms of
exposed acquire in the separate K14 CUDA trace (one-third of its total). This does not align
the two device clocks or subtract one trace from the other. Shortening the grouping kernel
alone has at most 0.10 ms per round to save before overlap; the per-layer owner split and
wide IQ gate|up work are more promising than trimming waits after the graph.

**S11k, K14 rank 5 — per-layer placement refinement (not landed).** The candidate kept the host
set and both GPUs' slot counts per layer and changed only which resident experts each owned.
It minimized the modelled sum of the per-layer branch maxima, accounting for the probability
of a mapped-tail stall. The separate additive round-wide report from `model_helper_placement`
is a diagnostic of per-side work, not evidence of a shorter critical path. On two
teacher-forced 1,600-token panels, candidate versus seed mean KL/top-1 was **0.00229/98%** in
decode and **0.00246/99%** in prefill (100 sampled positions for each). Isolated helper-on P5
ABBA passed all invariants with identical byte totals. Aggregate p-less 1.5 decode tok/s was
**109.02 → 106.92** at B1, **275.12 → 276.81** at B4, **391.67 → 391.39** at B8 and
**468.33 → 456.89** at B12. The isolated regressions at B1 and B12 outweighed the B4 gain. The
candidate was dropped at P5; helper-off and static/adaptive served timing were not run.

**S11k, K14 rank 1 — grouped Q5_K projection to I8G32.** At T = 1–8, a CTA owns the 32
`output_a` rows consumed by one I8G32 group. Its four warps use the original signed MMA and
K splits, sum the two FP32 partials in the same order, then write the exact I8G32 codec directly
instead of writing and rereading the FP32 result. Wider calls keep the two-pass path and use
caller-owned scratch. The alternative FP32/BF16 outputs and DSpark W8 dispatch are unchanged.

On the RTX 5090 (CUDA 13.1), the isolated 32-weight CUDA Graph chain measured the projection
**including** quantization. The mean of two ABBA run medians was **17.66 → 16.21 µs** at T = 1,
**17.83 → 16.25** at T = 4 and **17.93 → 16.47** at T = 8. T = 9/12/17 controls stayed
within 0.6%. The independent FP64 oracle and the separate path's byte parity passed for
strided inputs and outputs, including the width boundary. Memcheck, racecheck and synccheck
were clean. A one-helper Program smoke loaded with an eight-token prefill chunk and processed
two such chunks, exercising Forward construction without latent scratch.

P5 used the same 1,100-token base prompts, 128 p-less 1.5 timed rounds per width and isolated
ABBA as the mHC comparison. All correctness fields and expert tier byte totals matched within
each placement. Aggregate decode tok/s:

| Placement | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|
| Primary only | 39.17 → 39.03 | 59.98 → 60.15 | 73.01 → 74.40 | 77.36 → 79.47 |
| One R9700 | 108.93 → 109.68 | 274.76 → 275.85 | 392.03 → 392.95 | 467.42 → 467.15 |

Helper-on B1 improved in both repeats; the primary-only rates fluctuated even at the unchanged
B12 width, so the B12 change is not evidence of a kernel win. Serving used the same static
one-helper setup and workload as the mHC comparison, with the mHC retile in both variants.
The server rates sum decode over the timed batch; client throughput includes prefill.

| Panel | Concurrency | Decode tok/s | Client tok/s |
|---|---:|---:|---:|
| Code | 1 | 94.40 → 95.05 | 86.10 → 86.65 |
| Code | 8 | 325.2 → 325.6 | 244.80 → 245.20 |
| Prose | 1 | 38.35 → 38.85 | 38.05 → 38.55 |
| Prose | 8 | 121.6 → 121.4 | 118.60 → 118.33 |

The cleared incremental gain is **0.69% served code C1 decode**, with both candidate runs
faster than both baseline runs. No change was resolved in the other cells. Prose C8 initially
measured 123.6 → 122.4 decode tok/s, then 119.6 → 120.4 in a second isolated ABBA; the table
pools the two panels. All decision timings held both GPU locks and the build lock.

**K15 fresh attribution (S12a).** Reused M2's `/build/deepseek-v41/apps/ninfer-serve` from
`8a7470411` (execution code unchanged through `e434acd66`). RTX 5090, CUDA 13.1, R9700 at
`0000:13:00.0`, base GSQ-RCO Coder, 12 lanes, 8,192 context, auto KV, 4 GiB Engram RAM,
`--spec none`, p-less 1.5, seed 7711, same S7c prompts as K14. Each cell starts with a fresh
server. All runs held both GPU locks and the build lock. The static C1 control retains K14's
128-token warmup; adaptive uses repeated 768-token waves at C1 and 512 per request at C8.
Settled rates are medians of the last three warm waves, before node collection. Prose C8
needed more than eight waves: waves 12–24 stayed within 319–329 client tok/s, while movement
continued. These are repeated-prompt plateaus, not a claim about unseen prompts or a frozen
placement. Decode rates scale the token-weighted server request rate by the wave width; client
rates include prefill. All reported waves returned HTTP 200 and reached their token caps.

| Helper panel | Warm waves | First wave → settled decode tok/s | First wave → settled client tok/s | Full traced rounds | Traced ms/round | Traced ms/token | Traced tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Code C1 adaptive | 8 | 96.8 → 106.7 | 92.8 → 102.3 | 221 | 10.05 | 10.05 | 99.5 |
| Code C8 adaptive | 8 | 364.8 → 450.4 | 295.3 → 355.3 | 175 | 18.16 | 2.27 | 441 |
| Prose C1 adaptive | 8 | 55.5 → 98.9 | 55.2 → 98.2 | 251 | 10.47 | 10.47 | 95.5 |
| Prose C8 adaptive | 24 | 159.2 → 342.4 | 155.8 → 323.7 | 166 | 23.75 | 2.97 | 337 |
| Code C1 static | 1 | 88.1 warmup | 71.4 warmup | 191 | 11.65 | 11.65 | 85.8 |

Nsight Systems 2025.4.1 captured CUDA graph nodes and OS runtime calls during a subsequent
440-token wave. The means cover only complete rounds at the requested width. As in K14, an
overlapping device node is charged only for its extension of the timeline. CPU preparation
starts at the previous sampled-token sync, so it includes any intervening residency service.

| 5090 timeline, mean ms/round | Code C1 | Code C8 | Prose C1 | Prose C8 | Static code C1 |
|---|---:|---:|---:|---:|---:|
| Dense attention, indexer and compressor projections | 2.75 | 2.78 | 2.75 | 2.78 | 2.75 |
| Shared expert, including activation | 0.91 | 0.93 | 0.91 | 0.93 | 0.91 |
| mHC coefficients and mix | 0.93 | 0.94 | 0.92 | 0.93 | 0.93 |
| Sparse MQA / index selection / attention state, norms and quantizers | 0.48 / 0.12 / 0.24 | 0.94 / 0.12 / 0.30 | 0.48 / 0.05 / 0.24 | 0.86 / 0.06 / 0.31 | 0.48 / 0.11 / 0.24 |
| Engram activation and projection (injection included in mHC) | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 |
| Router projection and selection | 0.34 | 0.35 | 0.34 | 0.35 | 0.34 |
| Head and sampler | 0.31 | 0.32 | 0.31 | 0.32 | 0.31 |
| Local routed IQ, including mapped reads | 1.74 | 5.78 | 1.63 | 6.87 | 3.40 |
| Mailbox partition/publish/join / acquire | 0.25 / 0.46 | 0.32 / 3.53 | 0.26 / 1.12 | 0.33 / 8.78 | 0.25 / 0.41 |
| Embedding, residual add and internal graph gaps | 0.15 | 0.16 | 0.15 | 0.16 | 0.15 |
| Adaptive route count | 0.002 | 0.002 | 0.002 | 0.002 | — |
| **Graph span (including acquire waits)** | **8.82** | **16.62** | **9.31** | **22.83** | **10.42** |
| CPU preparation through first H2D API (includes Engram) | 0.14 | 0.45 | 0.22 | 0.07 | 0.15 |
| Input H2D submission and helper start | 0.03 | 0.04 | 0.03 | 0.03 | 0.03 |
| Traced graph submission to first kernel | 0.88 | 0.97 | 0.77 | 0.75 | 0.88 |
| Graph end through sampled-token sync | 0.18 | 0.07 | 0.14 | 0.07 | 0.17 |

- **Mapped tail versus resident work.** Use K14's 140/275 µs C1/C8 cutoff. Here every layer
  has in-cell short samples, and moving the cutoff within 120–175/240–315 µs leaves the result
  unchanged to 0.01 ms/round. Replace slow IQ layers' publish-end to acquire-end envelopes by
  the same layer's short-mode mean. This includes the helper wait exposed when local IQ is
  shorter; it is not a measured PCIe byte count. The adaptive code/prose panels' first six
  64-round epochs counted **1.55/13.81%** mapped distinct lookups at C1 and **1.25/9.05%** at
  C8; the last six complete epochs counted **0.27/0.45%** and **0.20/0.43%**. In the late C8
  epochs the helper served **40%** of distinct code lookups versus **57%** for prose.

| Tail-mode estimate, mean ms/round except as noted | Code C1 | Code C8 | Prose C1 | Prose C8 | Static code C1 |
|---|---:|---:|---:|---:|---:|
| Slow layers per round | 0.67 | 2.03 | 1.16 | 5.74 | 4.47 |
| Net mapped penalty | 0.28 | 0.72 | 0.45 | 1.17 | 1.91 |
| Resident local IQ / exposed acquire | 1.45 / 0.47 | 4.89 / 3.70 | 1.16 / 1.14 | 4.33 / 10.14 | 1.47 / 0.44 |
| Tail-adjusted publish-end to acquire-end | 2.89 | 9.59 | 3.28 | 15.48 | 2.88 |
| **Tail-adjusted graph** | **8.54** | **15.90** | **8.87** | **21.65** | **8.51** |

- **What changed since K14.** Static code C1's 11.29 → 10.42 ms graph includes a smaller tail
  sample (2.54 → 1.91 ms estimated); the tail-adjusted static graph is 8.75 → 8.51 ms. The
  mHC coefficients alone are about 0.75 → 0.65 ms at C1 and 0.69 → 0.65 at code C8, despite
  two extra nodes per layer. `output_a` plus its quantization is 0.724 → 0.661 ms/round in
  static C1 and 0.732 → 0.669 in code C8. It removes 40 quantizer nodes and moves their work
  from the attention-state row into the dense projection. These are historical trace
  comparisons, not a paired build A/B. Settled adaptive code C8 retains K14's roughly
  15.9 ms tail-independent graph, while prose C8 still costs 21.65 ms even without the
  estimated tail penalty. K14's static prose clean estimate also fell back to code layers
  where no short samples existed. On the new placement, prose C8 exposes 10.14 ms of acquire
  versus 3.70 for code, after short-mode substitution.
- **Host boundaries.** Internal graph gaps remain about 0.10 ms/round, not a per-layer CPU
  launch tax. The 0.75–0.97 ms submission times are profiler-sensitive as in K14.
  Sampled-token D2H takes under 1 µs and the median post-graph interval is 0.07 ms in all
  five cells. Engram `pread` span averages 0.061/0.330 ms for code C1/C8 and 0.143/0 for prose;
  the settled prose C8 window saw no SSD reads. This is not a cold Engram measurement.

**R9700 layer attribution.** Separate ROCm core-10.0 `rocprofv3 --kernel-trace` runs on the
same binary and panels. Each mean uses 439 complete full-width decode graphs from its last
440-token wave. `import_packet` polls for and reads the CUDA request; its duration is not pure
copy time or exposed NVIDIA wait. No cross-device clock alignment or subtraction is used.

| R9700, mean ms/round | Code C1 | Code C8 | Prose C1 | Prose C8 |
|---|---:|---:|---:|---:|
| IQ kernel busy (group, gate/up and down) | 1.78 | 8.47 | 2.43 | 14.07 |
| Of which gate/up | 1.09 | 5.22 | 1.52 | 8.93 |
| IQ span (first group start through down completion) | 2.36 | 9.14 | 3.05 | 14.73 |
| No IQ kernel in flight within the span | 0.58 | 0.67 | 0.62 | 0.66 |
| Import end to group start, uncovered | 0.25 | 0.25 | 0.25 | 0.25 |
| Previous down end to next layer's import start, uncovered | 0.29 | 0.26 | 0.29 | 0.25 |
| Import resident, including polling | 6.03 | 7.27 | 5.80 | 7.46 |

S11k's static code IQ busy was 1.86/7.74 ms at C1/C8. Adaptive code C8's 8.47 ms is larger;
prose C8 adds another 5.60 ms of actual IQ kernels while the dispatch gaps are flat. Layers
38, 19, 23, 39 and 15 have the longest code C8 IQ spans (345, 339, 327, 320 and 304 µs); prose
C8 is heavy throughout, with layers 39, 38, 19, 35 and 18 at 471, 468, 451, 450 and 445 µs.
Layers 32–39 account for 0.88 ms (code) and 2.02 ms (prose) of raw NVIDIA acquire at C8;
restricting a placement experiment to that band would miss substantial exposed wait elsewhere.

Per-layer means below are **IQ busy / uncovered gaps, µs**. Gaps include import-end to
IQ-start and the gaps within the IQ chain; import polling and gaps between layers are excluded.

| Layer | Code C1 | Code C8 | Prose C1 | Prose C8 |
|---:|---:|---:|---:|---:|
| 0 | 40.8 / 23.0 | 217.5 / 28.3 | 51.1 / 25.3 | 258.8 / 23.3 |
| 1 | 48.2 / 23.3 | 252.7 / 23.7 | 59.7 / 24.5 | 315.9 / 22.5 |
| 2 | 49.6 / 22.0 | 230.0 / 22.6 | 56.2 / 23.2 | 291.9 / 22.5 |
| 3 | 41.9 / 20.9 | 197.3 / 22.5 | 59.0 / 22.4 | 325.5 / 22.5 |
| 4 | 43.3 / 20.9 | 232.9 / 22.6 | 58.7 / 22.4 | 335.6 / 22.4 |
| 5 | 43.5 / 20.7 | 222.7 / 22.6 | 61.1 / 22.5 | 347.6 / 22.6 |
| 6 | 29.9 / 19.2 | 154.0 / 22.8 | 40.7 / 20.4 | 271.5 / 22.5 |
| 7 | 42.4 / 20.2 | 193.2 / 22.9 | 54.1 / 21.6 | 311.4 / 22.6 |
| 8 | 41.3 / 20.4 | 188.9 / 22.9 | 52.1 / 21.1 | 328.5 / 22.6 |
| 9 | 29.6 / 19.4 | 168.8 / 22.8 | 47.4 / 21.5 | 315.9 / 22.6 |
| 10 | 38.9 / 20.2 | 171.2 / 22.9 | 61.6 / 21.8 | 365.6 / 22.6 |
| 11 | 40.7 / 20.6 | 188.8 / 22.7 | 62.2 / 21.9 | 411.4 / 22.6 |
| 12 | 54.8 / 21.4 | 273.1 / 22.6 | 53.7 / 21.2 | 420.0 / 22.5 |
| 13 | 51.8 / 21.5 | 238.7 / 22.7 | 63.1 / 22.4 | 371.6 / 22.6 |
| 14 | 43.3 / 20.9 | 208.4 / 22.7 | 49.6 / 21.9 | 340.8 / 22.3 |
| 15 | 61.4 / 21.8 | 287.8 / 22.6 | 76.2 / 21.8 | 378.0 / 22.6 |
| 16 | 34.8 / 20.0 | 172.8 / 22.9 | 42.8 / 20.6 | 308.4 / 22.6 |
| 17 | 42.1 / 20.5 | 204.0 / 22.9 | 64.9 / 21.6 | 371.2 / 22.5 |
| 18 | 49.4 / 21.0 | 236.4 / 22.8 | 67.8 / 22.0 | 428.7 / 22.6 |
| 19 | 65.1 / 21.6 | 322.7 / 22.6 | 82.0 / 21.9 | 434.5 / 22.4 |
| 20 | 34.2 / 19.7 | 177.6 / 22.9 | 42.5 / 20.4 | 287.6 / 22.5 |
| 21 | 34.2 / 19.9 | 196.1 / 22.6 | 51.2 / 21.7 | 285.1 / 22.6 |
| 22 | 50.6 / 21.1 | 206.1 / 22.8 | 77.9 / 21.7 | 358.2 / 22.8 |
| 23 | 68.4 / 21.6 | 310.1 / 22.5 | 82.9 / 21.6 | 423.8 / 22.6 |
| 24 | 42.6 / 20.8 | 183.1 / 22.5 | 64.2 / 21.8 | 394.8 / 22.8 |
| 25 | 25.0 / 18.9 | 125.1 / 22.8 | 54.5 / 21.7 | 348.8 / 22.7 |
| 26 | 31.9 / 19.5 | 166.3 / 22.9 | 58.8 / 21.6 | 396.9 / 22.6 |
| 27 | 52.6 / 21.3 | 218.3 / 22.7 | 67.8 / 21.8 | 384.8 / 22.4 |
| 28 | 29.8 / 19.3 | 131.3 / 22.8 | 53.8 / 21.2 | 313.9 / 22.6 |
| 29 | 34.4 / 19.9 | 172.2 / 22.7 | 42.4 / 20.7 | 319.1 / 22.5 |
| 30 | 27.5 / 19.5 | 139.2 / 22.8 | 37.6 / 20.1 | 273.3 / 22.6 |
| 31 | 23.8 / 19.1 | 142.1 / 22.9 | 60.7 / 21.5 | 255.2 / 22.7 |
| 32 | 48.2 / 21.2 | 193.7 / 22.6 | 65.5 / 21.8 | 372.8 / 22.7 |
| 33 | 50.0 / 21.1 | 213.1 / 22.7 | 74.6 / 21.6 | 356.6 / 22.6 |
| 34 | 46.6 / 21.0 | 189.1 / 22.8 | 53.8 / 21.3 | 361.8 / 22.7 |
| 35 | 57.6 / 21.3 | 260.1 / 22.5 | 83.2 / 21.8 | 434.0 / 22.4 |
| 36 | 42.1 / 20.6 | 195.8 / 22.6 | 66.6 / 22.0 | 329.0 / 22.6 |
| 37 | 57.2 / 21.4 | 256.5 / 22.5 | 57.8 / 21.6 | 338.1 / 22.5 |
| 38 | 68.2 / 21.8 | 328.2 / 22.8 | 76.0 / 22.0 | 451.2 / 22.7 |
| 39 | 63.0 / 21.8 | 303.9 / 22.7 | 91.3 / 21.8 | 454.5 / 22.8 |

**CPU-only launch inventory.** Count launches, not CTAs, following CUDA graph node order
and `Forward`. Counts apply to both widths. Layer numbers are zero-based. K14's helper-off
column differs only by omitting the four mailbox nodes per layer.

| K14 timeline row | Launches per layer, K14 → K15; round-only exceptions |
|---|---|
| Dense projections | 4 → 4 normally; 8 at 2/8/14, 7 at 20, 6 at 24/28/32/36 (183/round) |
| Shared expert including activation | 3 → 3 (paired gate/up, SwiGLU and I8G32, down) |
| mHC coefficients and mix | 4 → 6 normally (two mix nodes and two coefficient calls); one extra mix at 0/1/14 |
| Sparse MQA / index selection / attention state, norms and quantizers | 1 / 0 / 3 → 1 / 0 / 2 normally; 2 index nodes at 2/8/14/20/24/28/32/36, one extra state node at 2/8/14/20, and 3 compressor commits per round |
| Engram activation and projection | 2 at each of 1/14, zero elsewhere; no change |
| Router projection and selection | 2 → 2 |
| Head and sampler | No per-layer launches; 1 head and 3 sampler nodes per round |
| Local routed IQ | 4 → 4 (group, gate/up, down, merge) |
| Mailbox control / acquire | 3 / 1 → 3 / 1 |
| Embedding, residual add and internal graph gaps | 1 residual add per layer, 1 embedding launch and 4 D2D non-kernel nodes per round; gaps are not launches |
| CPU boundaries (prep, H2D/start, submission, sampled-token sync) | No per-layer CUDA launches; 1 CUDA Graph submission per round |
| **Round kernel total** | **1,098 → 1,138 static / 1,139 adaptive** (one adaptive count over all 40 layers) |

Adjacent small-node runs worth pricing; adjacency is not a guarantee that fusion saves time:

- **mHC:** attention and FFN each have mix/read (already fused with RMSNorm and I8G32 where
  needed) → coefficient partials → finish before the next projection. The two-pass retile
  needs reduction across K slices; a fused path must keep enough SMs busy and preserve the
  coefficient arithmetic. After local IQ, residual add → acquire → join → FFN write/next
  read is also contiguous. Join into the write is a candidate only if it preserves the BF16
  helper boundary and can consume a complete residual; do not absorb the polling acquire
  into a wide CTA grid.
- **Attention state:** `q_a|kv` → query-rank RMSNorm/I8G32 → `q_b`; the norm is a possible
  producer/consumer fusion, but it spans the full rank. SWA norm/RoPE/quantization/write is
  already one node after `q_b`. At 2/8/14 the two small compressor BF16 projections are
  adjacent to compression, so a paired projection or producer epilogue can feed the same
  state commit. Layer 20 has one compressor projection immediately before compression.
  Index head-weight projection → index slice → merge is contiguous on the eight index
  layers; for short contexts a cooperative slice/merge may remove a boundary
  if it maintains top-k and pool semantics. The three end-of-round compressor commits can
  share a grid. Sparse MQA and the `q_b` and output GEMVs separate the other small nodes;
  the `output_a` quantizer is already fused. Shared gate/up → SwiGLU/I8G32 → down is also
  contiguous; a gate/up producer epilogue would replace the middle node, which accounts
  for 0.07–0.08 ms/round before overlap.
- **Router:** BF16 projection → sqrt-softplus/top-six → partition → publish is contiguous
  on every layer. Projection/top-six needs a whole-logit reduction; top-six/partition is a
  separate candidate that can save a launch and preserve the early publish. Do not move
  publish past the shared or local expert kernels: this is where helper overlap starts.

**Ranked tail-independent contributors.** Values are **ms per emitted token** and are
non-additive as optimization budgets. Ranks are for code at C1/C8; the prose columns expose
where the priority changes. Mailbox includes the short-mode acquire, not the helper busy
sum a second time. Projections exclude shared activation here, matching the K14 rank table.

| Code rank C1 / C8 | Contributor | K14 code C1 / C8 | K15 code C1 / C8 | K15 prose C1 / C8 |
|---:|---|---:|---:|---:|
| 1 / 3 | Dense and shared projections | 3.59 / 0.45 | 3.59 / 0.455 | 3.58 / 0.455 |
| 2 / 1 | Resident local IQ | 1.39 / 0.62 | 1.45 / 0.611 | 1.16 / 0.541 |
| 3 / 5 | mHC | 1.03 / 0.12 | 0.93 / 0.117 | 0.92 / 0.116 |
| 4 / 4 | Sparse attention, index and state | 0.89 / 0.18 | 0.84 / 0.170 | 0.77 / 0.153 |
| 5 / 2 | Mailbox control and exposed acquire | 0.83 / 0.48 | 0.71 / 0.502 | 1.40 / 1.309 |
| 6 / 7 | Router | 0.35 / 0.045 | 0.34 / 0.044 | 0.34 / 0.044 |
| 7 / 8 | Head and sampler | 0.31 / 0.040 | 0.31 / 0.040 | 0.31 / 0.040 |
| 8 / 6 | CPU preparation including Engram | 0.20 / 0.077 | 0.14 / 0.056 | 0.22 / 0.009 |

At C1, start with `q_b` and `output_b` (about 0.82 ms/round each) and the remaining dense
paths, then resident IQ and mHC. At C8, the whole short-mode MoE contribution, including
shared activation and mailbox, is **1.23 ms/token code and 1.97 ms/token prose**. Improve
helper gate/up or move the per-layer branch maximum, not isolated host sync or grouping.
Any placement change must be priced with the mapped tail and both panels: trading useful
helper residency for a lower busy sum can increase the critical path. An IQ speedup on one
side saves only the part not replaced by wait on the other.

Locked job time was 29 min 17 s excluding lock waits and pre-run idle checks, including the
longer prose warmup and unsuccessful capture attempts. No product code changes.

#### S12g R9700 IQ chain

**C12 baseline, 2026-12-01.** Same executable, RTX 5090 + gfx1201 (ROCm core-10.0), adaptive
placement, model, prompts, flags and seed as K15. The final 440-token wave supplied 438
complete C12 HIP graphs per panel after 8 code or 20 prose warm waves of 512 tokens per request.
The last three warm waves had median client rates of 406.2 code and 364.8 prose tok/s. The
traced wave reached 397.7/368.7 client tok/s and 549.6/397.2 aggregate server decode tok/s
(21.83/30.21 ms per round). These are baseline observations under tracing, not candidate speed.

| R9700 phase, mean ms/round | Code C12 | Prose C12 |
|---|---:|---:|
| Group / gate-up / down busy | 0.11 / 7.04 / 4.20 | 0.11 / 12.15 / 6.77 |
| **Total IQ busy** | **11.34** | **19.03** |
| Import end → group start | 0.25 | 0.25 |
| Group end → gate-up start | 0.25 | 0.25 |
| Gate-up end → down start | 0.41 | 0.41 |
| Previous down end → next import start | 0.25 | 0.25 |
| Import resident, including polling | 8.25 | 8.88 |

The five longest IQ spans (layer ID and µs, group start through down end) were
19:468, 38:449, 39:431, 23:420, 15:409 for code; and 39:642, 19:618, 35:612, 38:611, 23:605
for prose. The last six complete movement epochs averaged 651/1,125 distinct helper lookups
per round. At the artifact's mean record length (8.599 MB), this gives a rough useful-byte
rate of 493/508 GB/s over IQ busy time, 80/82% of the R9700's 620 GB/s cold-record roof. This
estimate uses neither measured DRAM traffic nor the precise codec mix of the routed records.
It does not imply every layer is memory-bound.

The two gaps inside the IQ chain add to 0.66 ms for either panel, as at C8. Eliminating them
without changing compute or overlap would remove at most ~3.0%/2.2% of the respective C12 decode
rounds. Fusing gate/up and down would still have to make every intermediate row of an item
visible; waiting for the existing gate/up grid from down CTAs without guaranteed co-residency
is not a valid fusion. The response already publishes in the last down CTA. Import includes
waiting for the CUDA producer, so its resident duration does not license an 8–9 ms mailbox
copy optimization. A transport change needs separate evidence of exposed payload transfer
or publication time, not the whole poll interval.

**Routed Op gate.** K4 only removed grouping at T = 1; K5 changed the source of WMMA A
fragments and lost at routed widths. S12g kept grouping, the packed record format, LDS-staged
A and the original WMMA atom. The split experiment distributed cap-8 W8 scale and accumulator
work over both wave halves. The narrow experiment kept uniform scalar scale loads and used
a four-column gate/up body for 2–4 live columns (525 of 548 multi-column items in the fixture),
with the original eight-column body for 5–8. R9700 public `ninfer_iq_clamped_experts_helper_bench`,
cold graph chains, fixed seeds, 40% and 57% ownership. Each table value is candidate latency
change relative to baseline, using the midpoint of the two medians from one isolated ABBA per
candidate. Positive is slower. All timing jobs held the 5090, R9700 and build locks.

| Codec in both projections | Split B8, 40% / 57% | Split B12, 40% / 57% | Narrow B8, 40% / 57% | Narrow B12, 40% / 57% |
|---|---:|---:|---:|---:|
| IQ1_M | +2.9% / +2.5% | −0.4% / −1.1% | +4.3% / +2.5% | +3.1% / +4.1% |
| IQ2_XXS | −0.2% / −0.6% | −0.5% / −0.9% | +5.8% / +4.9% | +5.0% / +5.0% |
| IQ2_XS | −0.5% / −1.1% | −0.5% / −0.4% | +12.4% / +11.1% | +11.7% / +11.7% |

B1/B4 were unchanged dispatch controls and moved by up to 1.1%. A uniform per-expert T = 8
IQ1_M win of 11.9% did not carry over to routed B8 for the split. The narrow build with the
original effective eight-wave target consumed 181/180/144 VGPRs in cap-8 gate/up
(IQ1_M/IQ2_XXS/IQ2_XS), versus 179/178/191 for baseline. It raised SGPR spills from 6/3/6 to
7/5/6 at the same allocation of 107 SGPRs per wave. Reducing the effective target to seven
waves left those SGPR counts unchanged and moved VGPRs to 181/209/193 in the timed candidate.
None of the three builds had VGPR spills or private scratch. The narrow timing does not
separate the changed register target from the added path.

Both timed candidates passed 336 synthetic and 144 real-artifact FP64 Op cases. The narrow
candidate matched all 31,211,520 BF16 output bytes against baseline at fixed routing, including
short and full items in cap-8 calls and all eight deployed codec pairs. Each candidate built
with `-Werror` and passed the CPU expert placement and mailbox word checks. ROCm device ASan
is unavailable for this gfx1201 target; no CUDA device code changed. Both candidates were
removed at the Op gate: no P5 or served candidate timings, and no speed claim. Locked GPU
jobs used 14 min 47 s, excluding lock waits and pre-run idle checks.

**S11d K1 experiment (RTX 5090, CUDA 13.1).** A private selector table and two byte permutes
replaced IQ2's sign arithmetic; a separate IQ1_M permutation lost at the Op and was dropped.
In the graph-chained six-expert public Op at per-expert T = 1, median time for IQ2_XXS fell from
50.36 to 43.34 µs (60.7% to 70.4% of 1,792 GB/s), and IQ2_XS from 50.86 to 47.06 µs
(67.3% to 72.8%). NCU cold gate|up DRAM throughput rose from 51.7% to 67.5% for IQ2_XXS and
55.2% to 58.5% for IQ2_XS; down did not improve. At prefill T = 4,096 the same substitution
reduced IQ2_XXS and IQ2_XS Op time by 4% and 5%, respectively. The exact device test compared
every index/sign or index/delta combination in every lane-group position with the GGML formula;
the affected Op passed the synthetic and real-artifact FP64 suites.

P5 Program decode at p-less 1.5 on the twelve coding panels (1,100-token base prompt, 64 speed
rounds; B1/B4/B8/B12) did not show a consistent gain: helper off 37.94/56.56/72.74/78.45 →
37.86/59.46/71.27/73.86 tok/s (one record differed in startup placement); helper on
108.78/278.52/399.23/469.85 → 109.58/279.36/398.28/469.69 tok/s with matched placement. All P5
invariants passed. The IQ2 selector path was dropped on the Program result; the exact device
codec test remains. K1 remains open.

**S11d K2 native-K16 experiment (RTX 5090, CUDA 13.1).** Two S8 `m16n8k16` steps replaced
masked K32 steps for every IQ1_M and IQ2_XS job in calls of 5–48 tokens. The 196 FP64 Op cases
passed and their complete outputs matched the baseline byte for byte. Routed public-Op calls at
total T = 8, 12, 24 and 48 regressed 7–9% for IQ1_M and 10–11% for IQ2_XS. Six-expert uniform
T = 6–8 regressed too. The candidate was removed at the Op gate, without a Program run.

**S11d K2 adjacent-halves experiment (RTX 5090, CUDA 13.1).** In decode calls of
5–48 total tokens, an IQ1_M or IQ2_XS job of up to four columns maps each token's two K halves
onto adjacent output columns of one K32 MMA. A lane combines both sums in int32 before the
existing FP32 FMA. Jobs of five or more columns retain the masked route. This preserves the
record layout and targets the small jobs that dominate batched decode and verification, not
uniform per-expert T = 6–8.

| Routed call T | IQ1_M, baseline → candidate (µs) | IQ2_XS, baseline → candidate (µs) |
|---:|---:|---:|
| 8 | 210.7 → 176.2 | 268.0 → 238.3 |
| 12 | 277.0 → 232.1 | 351.3 → 313.1 |
| 24 | 459.9 → 394.9 | 576.7 → 510.8 |
| 48 | 742.2 → 649.0 | 919.1 → 817.4 |

The table uses the midpoint of two CUDA-event medians in an interleaved A/B of the public Op,
with fixed router-like random routes and 0.28–1.24 GB of weights touched per call (larger than
L2). At T = 12 it reached 95.6% / 93.7% of the 1,674.5 GB/s sustained model-byte roof (baseline
80.1% / 83.5%). Both codecs executed 48% fewer K32 MMA instructions in gate|up and down at
that shape. NCU gate|up DRAM throughput rose from 70.4% to 80.1% for IQ1_M and from 74.4% to
82.7% for IQ2_XS; NCU down-kernel duration did not improve. Uniform per-expert T = 6–8 and
T = 1 Op timings did not materially change.

All 196 synthetic FP64 Op cases passed and their full outputs were bit-identical to the
baseline. All 48 real-artifact cases passed. Memcheck and racecheck were clean on the exact
codec test and the affected Op kernels, including random T = 8 and uniform T = 6.

P5 used the same coding panels, prompt length, speed rounds and sampling as K1 above.
One baseline/candidate/candidate/baseline job per placement held both GPU locks and the build
lock throughout, to isolate PCIe reads from the pinned host tail. This replaces the earlier
unisolated P5 pair. Within each placement, all four runs passed with matching placement byte
totals, identical invariant summaries and no sampling mismatches. Program decode throughput
(two-run ranges in tok/s, baseline → candidate):

| Placement | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|
| RTX 5090 | 37.65–38.55 → 37.89–38.00 | 60.25–61.08 → 61.91–62.73 | 74.04–75.04 → 71.42–73.49 | 78.32–81.36 → 76.67–79.29 |
| RTX 5090 + R9700 | 108.05–108.24 → 108.21–108.45 | 276.60–277.82 → 275.02–276.44 | 394.83–395.37 → 389.35–391.50 | 464.11–468.48 → 460.06–461.14 |

The candidate was dropped. The apparent helper-off B4 gain is in an unchanged cell: four-token
plain decode does not select the candidate. Both candidate runs lost to both baselines at B8 in
each placement and at B12 with the helper. Helper-off B12 ranges overlap but do not show a win.
P5 checked verification correctness but did not time verification separately. K1 and K2 remain
open. K3 did not start because it follows the decode gates.

**S11e results (2026-11-30, R9700 at 0000:13:00.0, gfx1201, ROCm core-10.0).** Paired
`ninfer_iq_clamped_experts_helper_bench` measurements use chained HIP graphs and cold records.
The uniform K4 T = 1 IQ2_XXS case uses six gate/up and down records (54,743,040 bytes), giving an
88.30 µs floor at 620 GB/s. K4 alone reduced chained latency by 4.7% for IQ2_XXS, 8.7% for IQ1_M
(88.54 → 80.85 µs) and 4.9% for IQ2_XS (126.54 → 120.37 µs). Grouped K4-only timings were within
0.7% of baseline across the nine routed cells. An earlier combined K4/K5 experiment reached
470.5 GB/s for IQ2_XXS at T = 1 (75.9% of measured roof); the K4-only repeat did not. Uniform K5
T = 7/8 rates were 62.3%/60.6% for IQ2_XXS and 66.9%/64.4% for IQ2_XS, but IQ1_M regressed at
T = 8. The K5 routed experiment used a Zipf-like six-way route and a 50% ownership mask (N is call
width, not per-expert T):

| Codec in both projections | N = 4 (µs) | N = 8 (µs) | N = 12 (µs) |
|---|---:|---:|---:|
| IQ1_M | 170.19 → 174.08 | 350.85 → 353.96 | 388.75 → 390.95 |
| IQ2_XXS | 210.69 → 212.59 | 364.37 → 372.55 | 538.96 → 547.81 |
| IQ2_XS | 220.77 → 230.01 | 365.08 → 377.80 | 523.46 → 537.23 |

K4 alone passed all 344 synthetic and 144 real-artifact FP64 cases across the eight layer codec
pairs. The exact comparison to baseline matched all 21,954,560 BF16 output bytes (uniform
T = 1–8, routed N = 1–72, including the cap-64 dispatch). Helper-on P5 on twelve panels was
unchanged: graph/eager decode (B = 1 and 4) and verify (W = 4) were bit-identical; B = 2 matched
solo exactly; mean KL was at most 5.90e-4 for B = 4/12 versus solo and 8.36e-4 for W = 2/4/8 versus
sequential decode. There were no sampler mismatches. On the 1,600-token `p00` parity panel, all
routes and sampled logit rows matched baseline exactly for helper decode and for each fixed prefill
chunk size (512 and 4,096). Comparing the two chunk sizes to each other was not bit-identical even
on baseline: the different workspace sizes change startup expert placement. Primary versus helper
decode gave mean KL 0.00315 (p99 0.0306, top-1 98.5%); helper prefill 4,096 versus helper decode gave
0.00324 (0.0229, 99.0%). The full P3 model-oracle panel was not rerun; no changed kernel ships.

Paired RTX 5090 + R9700 speed at p-less 1.5 (tok/s, baseline → K4). Program measures decode; HTTP
uses 300 completion tokens per request, includes prefill, and uses `--spec none` and a common
seed (20261130). All requests returned HTTP 200 and completed 300 tokens.

| Measurement | 1 | 4 | 8 | 12 |
|---|---:|---:|---:|---:|
| Program (batch width) | 108.62 → 108.65 | 279.67 → 279.29 | 401.68 → 400.86 | 474.44 → 473.59 |
| HTTP code (concurrency) | 83.6 → 83.8 | 177.9 → 180.1 | 231.1 → 242.8 | 273.6 → 283.4 |
| HTTP prose (concurrency) | 38.6 → 40.7 | 88.3 → 93.7 | 125.7 → 133.5 | 135.4 → 145.2 |

The C1 coding difference was under 0.3% in both HTTP pairs, and Program throughput was within
0.3% at every width. The unseeded HTTP pair gave smaller or mixed changes (code −0.3% to +1.2%,
prose +2.7% to +6.7%). The aggregate HTTP results do not establish a decode gain from a change
confined to single-column calls. K4 missed its isolated bandwidth target and was reverted; K5
was already dropped and K6 remains report-only. The shipped record layout and A8 activation
codec are unchanged. The reviewed candidate built with `-Werror` and passed the two host tests;
device ASan is unavailable on this gfx1201 setup. GPU jobs used 17 min 25 s of wall time,
excluding lock waits.

**S11g, K7 results (2026-11-30).** RTX 5090, CUDA 13.1.115, public Ops in cold 32-weight
CUDA Graph chains. At T = 1, splitting W8 `q_a|kv` into eight live rows per CTA changed
8.25 to 8.31 µs and also lost at T = 8 and 16. Fixed-K register preload changed Q5_K shared
`gate|up` from 13.54 to 15.05 µs and `down` from 7.13 to 7.77 µs. BF16 router row partitioning
saved 0.19 µs at T = 1 but was neutral at T = 8 and slower at T = 16 and 48. None is retained.
The four Op suites passed their FP64 oracles; the T = 1 and 8 A/B matched all 105,408 FP32 outputs
bitwise. Memcheck and racecheck found no errors in the changed routes.

For `[192,5120]` at T = 49–96 only, extending its existing register-direct warp MMA dispatch
instead of using the staged GEMM gave the following router medians:

| T | Baseline (µs) | Dispatch candidate (µs) |
|---:|---:|---:|
| 49 | 76.448 | 4.607 |
| 64 | 76.544 | 4.799 |
| 72 | 76.576 | 5.439 |
| 96 | 76.704 | 6.271 |

At T = 96, NCU measured three versus 144 CTAs with 2.96 MB of DRAM reads in both profiles. T = 1,
48, 97 and 4,096 were unchanged within noise. The candidate passed the BF16 FP64 suite (including
T = 48/49/95/96/97 at both alignments), memcheck, and racecheck. Across 40 layers the Op result
suggested about 2.8 ms per wide verify round.

**Program gate.** The first A/B was contaminated by concurrent builds and GPU jobs. The
controlling result is helper-off P5 on the RTX 5090, in baseline/candidate/candidate/baseline
order with both GPU locks and the build lock held throughout. P5 used 12 coding panels with
1,100-token prompts, 48 parity steps and 64 p-less 1.5 speed rounds. Each entry is the median
of 19 teacher-forced verify-and-commit rounds on identical token blocks and positions, in
milliseconds. Bold cells exercise the changed dispatch; the rest are controls.

| Shape | Baseline 1 | Candidate 1 | Candidate 2 | Baseline 2 | Candidate vs. baseline mean |
|---|---:|---:|---:|---:|---:|
| B1/W6 | 70.95 | 73.67 | 71.55 | 75.28 | −0.69% |
| B1/W8 | 84.03 | 91.31 | 85.39 | 90.42 | +1.28% |
| B4/W6 | 220.10 | 219.55 | 218.65 | 222.96 | −1.10% |
| B4/W8 | 263.26 | 266.07 | 268.72 | 267.91 | +0.68% |
| B8/W6 | 347.48 | 368.11 | 352.31 | 354.31 | +2.65% |
| **B8/W8** | 430.95 | 460.23 | 437.62 | 440.79 | +3.00% |
| **B12/W6** | 493.22 | 494.66 | 475.36 | 487.84 | −1.13% |
| **B12/W8** | 564.72 | 564.84 | 549.20 | 557.64 | −0.74% |

The unchanged K0 controls averaged 37.98 → 38.38, 61.67 → 61.25, 72.90 → 75.48 and
78.63 → 79.08 aggregate tok/s at B1/B4/B8/B12. B8/W8 was effectively flat relative to B8/W6
(+0.33%). Both B12 widths improved on average, but the ranges overlapped and the gain did not
repeat across the two pairs when normalized to the geometric mean of all five unchanged verify
cells. The dispatch did not clear P5 and was dropped without a served A/B.

All four P5 legs passed: zero greedy sampling mismatches, bitwise graph/eager parity at the
checked cells, and wide W8 verification within the P5 tolerance relative to solo decode. At B8
and B12, W8 top-1 agreement was 99.40% for baseline and 99.70% / 99.80% for the candidate; mean
KL divergence stayed below 0.001. No production kernel change landed in S11g.

**S12h, K7 dense decode (2026-12-01).** RTX 5090, CUDA 13.1.115 (`sm_120a`), baseline
execution as in K15. Public Ops over CUDA Graph chains of 32 distinct weights used the target's
output types, including the grouped I8G32 epilogue and BF16 head. BF16 projection chains were
also flushed before replay. The byte column is compulsory model bytes per call: stored weights
plus `T` times activation and output bytes. Each timing cell is median µs / percentage of the
1,674.5 GB/s sustained read roof. Multiply the percentages by 0.934 for the 1,792 GB/s rating;
these are effective model-byte rates, not hardware counter readings.

| Projection (codec, N × K) | Bytes per call | T = 1 | T = 4 | T = 8 | T = 12 |
|---|---:|---:|---:|---:|---:|
| `q_a\|kv` (W8, 1280\|512 × 5120) | 9,748,480 + 13,568T | 8.26 / 70.6% | 8.32 / 70.4% | 8.38 / 70.3% | 10.89 / 54.3% |
| `q_b` (Q5_K, 32768 × 1280) | 28,835,840 + 132,672T | 20.06 / 86.3% | 20.15 / 87.0% | 20.43 / 87.4% | 22.42 / 81.0% |
| `output_a` (Q5_K, 8192 × 4096, 8 groups) | 23,068,672 + 51,200T | 16.25 / 85.0% | 16.25 / 85.5% | 16.44 / 85.3% | 20.49 / 69.0% |
| `output_b` (Q5_K, 5120 × 8192) | 28,835,840 + 30,720T | 20.16 / 85.5% | 20.31 / 85.2% | 20.47 / 84.8% | 23.46 / 74.3% |
| Shared gate\|up (Q5_K, 2304\|2304 × 5120) | 16,220,160 + 24,832T | 13.57 / 71.5% | 13.63 / 71.5% | 13.81 / 71.0% | 17.39 / 56.7% |
| Shared down (Q5_K, 5120 × 2304) | 8,110,080 + 23,360T | 7.10 / 68.4% | 7.16 / 68.4% | 7.29 / 68.0% | 9.02 / 55.6% |
| Engram (Q5_K, 25600 × 6144) | 108,134,400 + 110,080T | 70.71 / 91.4% | 71.15 / 91.1% | 71.58 / 91.0% | 77.02 / 84.9% |
| LM head (Q5_K, 129280 × 5120) | 455,065,600 + 264,960T | 285.55 / 95.2% | 286.65 / 95.0% | 287.63 / 94.9% | 301.13 / 90.9% |
| Indexer query (BF16, 4096 × 1280) | 10,485,760 + 18,944T | 8.13 / 77.2% | 8.13 / 77.6% | 8.19 / 77.6% | 8.26 / 77.5% |
| Indexer head weights (BF16, 32 × 5120) | 327,680 + 10,368T | 2.94 / 6.9% | 3.01 / 7.3% | 3.14 / 7.8% | 3.39 / 8.0% |
| Compressor KV or gate (BF16, 512 × 5120) | 5,242,880 + 12,288T | 5.25 / 59.8% | 5.25 / 60.2% | 5.25 / 60.8% | 5.31 / 60.6% |
| Router (BF16, 192 × 5120) | 1,966,080 + 11,008T | 3.39 / 34.8% | 3.39 / 35.4% | 3.46 / 35.5% | 3.65 / 34.4% |

`q_b` and `output_b` each cost about 0.81 ms/round at T = 1 across 40 layers, consistent with K15.
Together their gap to the sustained roof is only 0.23 ms/round. Leave those C1 kernels,
`output_a`, Engram and the head unchanged. `q_a` → `q_b` spans a full 1,280-row RMS reduction and
also feeds the BF16 indexer on eight layers. `output_a` already emits compact I8G32; each
`output_b` tile consumes that activation across all eight producer groups, so direct SM-local
fusion would require replicated projection work or a cross-CTA exchange. The small BF16
compressor and indexer calls offer little C1 leverage by themselves. The T = 12 drops coincide
with the second MMA token tile in the integer path or, for `output_a`, leaving the fused
quantizer route; the C1 experiment does not address them.

For `q_a\|kv` and shared down, the `kdev recipe` profiled-overhead gate admitted a single-column
reduction: keep the existing S8 MMA and ascending K sums, and publish just the live partials
contiguously in rows. This neither repartitions rows nor preloads a fixed K. With all three
locks held, the cold public-Op ABBA at T = 1 regressed **8.289 → 9.242 µs (+11.5%)** and
**7.148 → 9.596 µs (+34.2%)**, respectively (means of the two leg medians); T = 2/4/8/12 was
within 0.03 µs. Nsight Compute confirmed zero shared-load bank conflicts (from 3,360 / 2,880 per
launch) and halved the warp shared-store instruction count. Removing those conflicts did not
shorten either Op; the baseline profile was dominated by long-scoreboard stalls, not shared
latency. Both affected FP64 suites, focused memcheck and racecheck, and the bitwise match of all
186,624 FP32 outputs passed. The candidate was removed at the Op gate, so no adaptive P5 or
served A/B was run. Total locked GPU job time was 65 s, excluding lock waits and idle checks.

**S11h result (RTX 5090, CUDA 13.1, `sm_120a`): neither K3 nor K8 ships.**

- **K3, shared weight replay over 96-column routed jobs.** The independent IQ oracle passed
  197/197 cases. At T = 4,096, fixed-route Op ABBA medians for IQ1_M, IQ2_XXS and IQ2_XS were
  9.10 → 11.28 ms, 6.77 → 9.31 ms and 9.70 → 11.60 ms, respectively. T = 2,048 also regressed
  for all three codecs. The candidate took 3.28–5.42× its padded issue floor (including masked
  half-K steps where required); fewer jobs and padded MMA tiles did not translate to lower Op
  latency. Rejected at the Op gate.
- **K8, 64-row × 64-token staged tile with four row warps and no K split.** At T = 4,096, dense Op
  graph-chain-16 ABBA latency fell 7.0% for W8 q_a and 9.2%, 7.5%, and 8.4% for Q5_K grouped
  output_a, output_b, and shared gate/up respectively (7.7–16.4% reductions across these four at
  T = 2,048). The other three tested Q5_K shapes regressed by 7.5–11.0% at T = 4,096 and were
  excluded. The winners were still 4.3–4.5× the calibrated issue floor. The shortlisted Linear,
  LinearPair, and GroupedLinear FP64 suites and the registered pair's memcheck and racecheck
  passed. P5 long-prefill logits against exact base, over 128 sampled positions in two 4,096-token
  panels with matched placement, had mean KL 0.00364 and top-1 agreement 1.00. Primary-only Program
  prefill ABBA (both GPU locks and the build lock, final head only, median after per-panel warmup)
  gave 1,780.0 → 1,778.5 and 1,753.2 → 1,748.3 tok/s for the two panels. The gains reversed sign
  between candidate runs; there was no reproducible Program win. Rejected at the Program speed
  gate; the short-chunk/decode references, decode speed controls, and serving were not run on the
  rejected candidate. The base dispatch is retained for both items.

**S12d, K14 ranks 6–7 and MoE tail — combined P5 gate (not landed).** The candidate folded
the shared FP32 and helper BF16 partials into `mhc_write` with the original FP32 add order,
fused the shared Q5_K gate/up with clamped SwiGLU and I8G32 output at T ≤ 16, and put query
RMSNorm/I8G32 and the SWA ring append in one launch. The router stayed separate: a plain
epilogue does not own all 192 scores in the current row tiling, and the cross-CTA replacement
was refused by `tools.kdev`. For decode and verification, it hashed Engram row IDs on the host,
then gathered and copied each module in a side stream, joined at layer 1 or 14. Prefill still
gathered both modules together. The Engram branch forked before the grammar-mask branch because
CUDA may serialize the host callbacks. Layer 0's helper publish did not wait for rows; if an SSD
read outlasted the available slack, the delayed layer 1 or 14 publish counted against the helper's
5 s mailbox import deadline. An I/O failure was fatal to the Engine because the graph could
already have modified device state before reporting it.

With the GSQ-RCO Coder artifact, RTX 5090 (CUDA 13.1) and R9700 (`0000:13:00.0`), P5 ran the
base (`e434acd66`) and combined candidate in ABBA order under both GPU locks and the build lock.
Each run started with fresh adaptive residency, used 1,100-token prompts and 32 parity steps,
and timed 256 p-less 1.5 decode rounds per width. Code used the S7b panels; prose used twelve
public-domain excerpts. Cells show mean aggregate tok/s over each pair of runs, base → candidate.

| Panel | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|
| Code | 110.38 → 111.25 (+0.79%) | 302.10 → 307.60 (+1.82%) | 432.44 → 394.48 (−8.78%) | 525.14 → 510.94 (−2.70%) |
| Prose | 85.97 → 88.18 (+2.57%) | 180.71 → 202.34 (+11.97%) | 271.91 → 273.04 (+0.42%) | 338.85 → 340.92 (+0.61%) |

Both repeats agreed on the direction in every cell. The B1 savings were 0.07 ms/token on code
and 0.29 on prose, but the repeatable code B8/B12 regressions disqualified the batch. The two
builds had identical startup placement byte totals but different adaptive movement totals, so
these timings do not isolate a kernel or a specific cause of the regressions. No served timing
was run. All eight P5 runs passed the route envelope and sampling checks, verified all 7,680
routed records, and had bit-identical held-residency graph/eager logits within each build at
B1, B4 and 2 × 4 verify. The five affected Op suites passed on the 5090, including FP64/codec
checks; memcheck, racecheck and synccheck were clean on the four affected suites. GPU jobs
took about 16 minutes excluding queue waits. The combined batch was not enabled; the split
follow-up below controls expert placement.

**S12d split attribution — Engram overlap only.** F is the three launch fusions; E is the
Engram feeder, including the captured column-count check and the grammar callback ordering.
F, E and F+E were built separately from the same execution base. These P5 ABBA comparisons used
the same code and prose panels, 1,100-token prompts, eight parity steps and 128 p-less 1.5 speed
rounds per width. All timing held the 5090, R9700 and build locks. The static comparisons started
with identical placement: **24,932,505,600 bytes on the 5090, 32,495,063,040 on the R9700 and
8,609,126,400 in pinned host RAM**. No records moved in static mode. These were also the startup
byte totals in the adaptive comparisons.

Static P5, mean aggregate decode tok/s (base → candidate):

| Candidate / panel | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|
| F / code | 110.02 → 109.23 | 281.46 → 284.34 | 394.86 → 378.49 | 462.35 → 454.43 |
| F / prose | 49.33 → 50.74 | 91.07 → 93.56 | 115.77 → 122.17 | 142.94 → 145.19 |
| E / code | 110.03 → 110.49 | 281.54 → 284.27 | 394.98 → 400.62 | 462.29 → 467.91 |
| E / prose | 49.04 → 49.50 | 90.01 → 91.49 | 114.30 → 115.90 | 141.35 → 143.95 |

Code passed P5. In every static prose run, including the baseline, width-2 verify versus solo
matched 13 of 14 top-1 token IDs (92.86%, below the 95% floor); the route-envelope results matched
exactly between E and base. Held graph/eager and sampling checks passed in every static run.
All adaptive E and base runs passed P5 and verified all 7,680 routed records. The movement totals
matched within each panel (122 code and 545 prose commits per run).

**What changed in sampled code B8.** The Nsight Systems graph-node capture did not reproduce the
regression. The shared gate/up plus SwiGLU was **0.635 → 0.683 ms/round**, while the SWA append
plus query normalization was **0.270 → 0.171 ms/round** on that trace. S12b's per-round telemetry
without the profiler reproduced the end-to-end regression in ABBA:
replay took **19.84 → 20.65 ms/round**, with different sampled input-token histories between the
builds and identical histories between repeats of each build. The 5090 local branch's time in
layers that read at least one RAM-mapped expert rose **7.05 → 8.17 ms/round**, while its time in
resident-only layers fell **5.07 → 4.83 ms/round**. The sampled rounds touched **13.5 → 16.0**
distinct mapped records per round; helper routes rose **493 → 509** and exposed 5090 mailbox
wait rose only **1.39 → 1.45 ms/round**. Host preparation changed **0.33 → 0.38 ms/round**.
The extra time is concentrated in the local routed IQ workload on mapped-tail layers, not an
observed slowdown of an individual fused kernel. Static placement fixes ownership, not which
experts the autoregressive workload selects. F was held out pending the identical-token control
below.

**Adaptive P5 confirmation, E only.** Each entry gives the range of the two ABBA repeats for
aggregate decode tok/s, base → E, then the change of the means:

| Panel | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|
| Code | 109.83–110.12 → 110.49–110.52 (+0.48%) | 287.00–287.02 → 289.60–290.01 (+0.97%) | 407.84–408.13 → 414.04–414.71 (+1.57%) | 499.20–499.60 → 506.27–506.40 (+1.39%) |
| Prose | 65.01–65.10 → 65.76–65.98 (+1.26%) | 144.53–144.92 → 146.61–147.44 (+1.59%) | 174.93–175.12 → 176.91–179.36 (+1.78%) | 242.12–242.95 → 248.36–249.21 (+2.58%) |

**Served confirmation, E only.** Same GPU pair, adaptive residency, p-less 1.5,
`--spec none`, twelve configured lanes and seed 7711. For each concurrency and build a fresh
server ran the S7c code panel then the prose panel, with one 512-token warmup and two 300-token
measured waves per panel. These are repeated-wave results with adaptive residency still learning,
not a settled-placement or cold-start comparison. Decode is the token-weighted server rate
scaled to the wave width; client tok/s includes prefill. Values are means of the two measured
waves, base → E. Every wave returned HTTP 200 and reached its token cap.

| Panel / concurrency | Decode tok/s | Client tok/s |
|---|---:|---:|
| Code C1 | 110.05 → 109.95 | 99.10 → 99.00 |
| Code C4 | 297.00 → 298.60 | 228.45 → 229.45 |
| Code C8 | 452.40 → 462.80 | 310.90 → 315.50 |
| Code C12 | 553.80 → 564.60 | 354.45 → 359.10 |
| Prose C1 | 84.60 → 85.40 | 83.40 → 84.15 |
| Prose C4 | 176.20 → 180.80 | 170.05 → 174.30 |
| Prose C8 | 266.40 → 272.40 | 251.45 → 256.75 |
| Prose C12 | 324.60 → 336.60 | 300.60 → 309.75 |

E is enabled. It was neutral in served code C1 and improved served decode by 0.5–3.7% in the
other cells. An additional helper-on JSON-schema request exercised the grammar graph and
returned the required object. The split follow-up used about 57 minutes of GPU time excluding
queue waits.

**S12d identical-token control — launch fusions qualify.** Base was E; candidate was E+F.
The RTX 5090 and one R9700 used the same static placement bytes as the split attribution above.
Each panel used the same prefix of 1,100 + 8·lane tokens, and `--teacher-forced-speed` submitted
identical continuation blocks at identical positions in both arms. The p-less 1.5 sampler
still ran, but its outputs were not fed back. The speed cells used one warm-up and 191 timed
rounds, with 32 parity steps. Each panel ran ABBA under both GPU locks and the build lock.
All eight runs passed P5, including within-build exact graph/eager logits and sampling checks.

Aggregate decode tok/s, mean of two runs per arm; each repeat pair favored E+F:

| Panel | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|
| Code | 106.38 → 107.30 (+0.87%) | 275.35 → 277.78 (+0.88%) | 395.66 → 398.61 (+0.75%) | 470.70 → 474.79 (+0.87%) |
| Prose | 50.01 → 50.07 (+0.11%) | 84.38 → 84.53 (+0.18%) | 112.06 → 112.15 (+0.08%) | 137.36 → 137.87 (+0.38%) |

Code B8 repeats ranged from 395.20–396.12 tok/s for E and 398.51–398.70 for E+F. Prose B1
and B8 repeat ranges overlap; those small changes are consistent with a small launch saving
under a more expensive routed workload, not separately resolved throughput gains.

A separate Nsight Systems graph-node capture used the first 48 code decode graphs per width
and arm. Raw CUDA kernel durations below are means in **µs per layer**, not critical-path
sums. `mhc_write` counts only the MoE residual write, not the attention write or Engram mix.

| Arm / kernel | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|
| E: Q5_K gate/up pair | 13.740 | 13.859 | 13.954 | 17.273 |
| E: clamped SwiGLU + I8G32 | 1.855 | 1.888 | 1.938 | 1.946 |
| E+F: fused gate/up + SwiGLU + I8G32 | 16.800 | 16.963 | 17.060 | 17.945 |
| E: SWA ring append | 3.347 | 3.627 | 4.752 | 4.584 |
| E: query RMSNorm + I8G32 | 1.994 | 1.991 | 2.006 | 2.019 |
| E+F: fused SWA append + query RMSNorm/I8G32 | 4.247 | 4.268 | 4.283 | 4.265 |
| E: shared residual add | 1.100 | 1.205 | 1.237 | 1.239 |
| E: helper join | 1.064 | 1.205 | 1.204 | 1.188 |
| E: `mhc_write` | 3.322 | 3.401 | 3.373 | 3.301 |
| E+F: `mhc_write` with shared and helper partials | 3.522 | 3.585 | 3.568 | 3.526 |

The fused shared projection was slower than its two kernels at B1/B4/B8; the other fusions
more than offset it. The batch removed 160 kernels per round (four per layer): 1,138 → 978 at
B1/B4/B8 and 1,178 → 1,018 at B12. The corresponding mean graph spans were 9.31 → 9.20,
14.42 → 14.31, 20.03 → 19.86 and 25.43 → 25.26 ms. This qualified F on controlled speed, not
one-helper adaptive serving with a mapped tail. This is not a two-helper speed measurement.
The five affected Op suites passed on the E+F build; the reviewed kernels passed memcheck,
racecheck and synccheck. This follow-up used about 17 minutes of GPU time excluding queue waits.

**S12d F2 — retain the SWA/query and MoE-tail fusions.** F2 restores the FP32 `linear_pair`
followed by `clamped_swiglu_i8g32` and removes the fused shared gate/up path. To compare F2
against both prior arms under the same conditions, the same teacher-forced static P5 workload
ran in nested ABBA order: E, E+F, E+F2, E+F2, E+F, E. It used the same prompts, positions,
continuation IDs, static placement bytes, 191 timed rounds per cell, and three locks as above.

Aggregate decode tok/s, means over two repeats per arm (**E / E+F / E+F2**):

| Panel | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|
| Code | 106.09 / 107.34 / **107.46** | 274.64 / 277.69 / **277.75** | 393.73 / 397.96 / **399.19** | 468.42 / 473.63 / **474.20** |
| Prose | 49.53 / 49.55 / **49.74** | 82.51 / 81.91 / **82.92** | 108.98 / 108.74 / **110.34** | 133.29 / 133.87 / **134.12** |

F2 beat E in both repeats of each cell and tied or beat F. The F2 and F repeat ranges overlap
at code B4 and at B12 on both panels, so those cells do not establish a speedup over F. Both
arms' code B8 repeat ranges are separated (397.59–398.33 for F and 399.13–399.26 for F2).
All twelve P5 runs passed, including the exact within-build graph/eager checks.

Paired Nsight Systems runs captured 48 teacher-forced code graphs per width and arm. Raw CUDA
kernel durations are means in **µs per layer**, not critical-path sums:

| Arm / kernel | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|
| F: fused gate/up + SwiGLU + I8G32 | 16.768 | 16.951 | 17.060 | 17.938 |
| F2: Q5_K gate/up pair | 13.731 | 13.851 | 13.967 | 17.256 |
| F2: clamped SwiGLU + I8G32 | 1.848 | 1.890 | 1.940 | 1.939 |
| F: fused SWA append + query RMSNorm/I8G32 | 4.235 | 4.265 | 4.277 | 4.261 |
| F2: fused SWA append + query RMSNorm/I8G32 | 4.235 | 4.267 | 4.280 | 4.261 |
| F: `mhc_write` with shared and helper partials | 3.510 | 3.578 | 3.557 | 3.519 |
| F2: `mhc_write` with shared and helper partials | 3.507 | 3.573 | 3.555 | 3.516 |

At B12 the unfused shared path takes 1.26 µs/layer longer than F, but the full graph did not
regress: F → F2 mean spans were 9.248 → 9.163, 14.363 → 14.279, 19.934 → 19.893 and
25.352 → 25.330 ms at B1/B4/B8/B12. F2 adds 40 launches relative to F but still saves 120 per
round relative to E. F2 replaces F. All six affected Op suites passed; memcheck, racecheck and
synccheck were clean on the five sanitizer cases. The split used 25.3 minutes of GPU time
excluding queue waits.

### 8.4 Work queue (2026-12-02)

Integration head `04813dcc6`. Production Flash-Next holds both GPUs until the user grants a
whole-night window; until then work is CPU-only. Status: open unless marked.

**User decisions.** C16 is approved. Risky peer-access and raw KFD probes may run while the user
is available for sudo recovery. The CPU relay probe and the L2 prefetch survival tests are
approved. Sub-1% levers are accepted when measured, not projected: a paired ABBA must show a
gain on every tested cell (code and prose, C1–C16) with no cell slower beyond noise; gains below
the noise floor do not count as either. Levers that win only at some widths are dispatched only
there. NVFP4 dense weights: not recommended (user decision pending).

**Sub-1% candidates revived under this rule.** L2 prefetch (projected 0.8–0.9% one-helper upper
bound; measure in S14c), the C1-only singleton down epilogue, and router top-six + partition
fusion. S13d stays conditional on its prose result.

**CPU now (branches off `04813dcc6`).**

| Stage | Work | Next |
|---|---|---|
| S14a | DeepSeek-local C16 and 3M shared-KV ceilings, executor/mailbox bound for 16 columns, DSpark tables, CLI/serve/docs; Qwen limits unchanged | Review point, then P5 B16 parity, served C16 vs C12, 3M smoke |
| S14b | CPU relay into R9700 VRAM: a host thread copies the request into VRAM through a CPU mapping and the R9700 polls locally; costs one spinning core per helper while requests run | One locked probe (≤ 30 min): mapping, pickup, W1–W16 delivery vs host-pinned import. Rough upper bound 1–3% |
| S14c | L2 prefetch survival: full attention set (adds `output_a`/`output_b`), shared expert and router, next index-path weights, programmatic dependent launch for small projections, then the cumulative set at T = 1–16 with real attention, Engram and no-wait cases | ≤ 2 h locked steps; projections for one and two helpers |

**First whole-night single-card window, in order.**

1. Fresh whole-decode Nsight profile of the integration head at C1/C8/C12/C16 (about 20 min),
   then a Fable round-3 targeting review from it. It ranks the unmeasured fusion candidates:
   router top-six + partition, join folded into the FFN write, the index-layer projection →
   slice → merge chain, paired compressor projections at layers 2/8/14 and one grid for the
   end-of-round compressor commits.
2. S14b relay probe.
3. S14c prefetch tests.
4. S14a C16 GPU checks.
5. S13d pre-armed mailbox (`ad8077e8a`, unmerged; code +0.7–1.3%, prose −0.3 to −3.9% in P5):
   repeat with held placement and correlate the prose loss with tail reads per round. Merge
   only if the pair shows gains on both panels.
6. Peer-access and raw KFD probes, user present.
7. 5090 NVML utilization: if it still reads 100% with SM 0% while idle, the user runs
   `nvidia-smi -r` with production stopped.

**Second R9700 (two-helper topology).**

1. Qualify the link and both mailboxes.
2. Static pair (S12j `b859530f0`).
3. Pair-fused mailbox control (S13e `5753f64f4`).
4. Pair adaptive residency (S12o `67115f77e`) and KV-backed 5090 flex mirrors (S12n
   `7bd27966d`, off by default; lost 0.4–4.5% with one helper).
5. S13d decision on the pair (not merged on `deepseek-pair`; see the runbook below); L2
   prefetch re-priced with measured pair acquire windows.
6. DSpark re-priced on the pair.
7. K13 packed concurrent prefill (`deepseek-s11c`; modeled 1.3× for two helpers).
8. C1-only singleton down epilogue (S13b; −0.3 to −1.8% helper chain latency at B1 in the
   standalone test); dispatch it only at batch width 1.
9. Served C16 qualification on the final topology, then product limits.

**Pair bring-up runbook (2026-12-05).** Branch `deepseek-pair` (worktree
`out/worktrees/deepseek-pair`, from `5a783153b`) holds every pair-only item, merged so the day
the second R9700 is installed is spent on GPU qualification. Scripts live in that worktree's
`out/tmp-pair/` (ignored by git; they reference only that worktree, `/build` and `/ai`); the
P5 code and prose panels (16 each) and the S12k served prompts are copied into it, so no other
stage worktree is needed. Every step below is a locked GPU step through `gpu-step.sh`, which takes
the 5090 queue lock, the R9700 coordination lock and the build lock, waits for six idle samples
(the 5090 through `docker exec ninfer-builder-dual-gpu nvidia-smi`, the R9700s through sysfs),
checks host RAM and `GPU-STOP`, and runs its command in the container under `nice -n -10`.

Branch contents, in first-parent order (A/B arms are adjacent commits):

| Commit | Item | Default |
|---|---|---|
| `f0f345293` | pair admission: startup refuses only links below Gen5 x8 hot / Gen4 x4 cold | — |
| `90e3a0ac4` | S12j static pair, symmetric mirrors; C16-wide partition and Mapped import | static pair |
| `847a23938` | S12n KV-backed flex mirrors | off (`--expert-flex-mirrors`) |
| `76d6ac897` | S13e fused pair publish and acquire+join | on (pair decode) |
| `9b5e4593a` | S15e fused route selection at T ≤ 8 | on (pair decode) |
| `89ddc4442` | S12o adaptive pair residency | off (`--expert-residency adaptive`) |
| `87a36a449` | S16a R9700 import/group fusion (pair Mapped and Split48 routes) | on |
| `8941606bf` | S16b captured index hoist | on |
| `3d1cda108` | contract text and this runbook | — |
| `3a9716596` | review fixes: pair timing origin for adaptive residency, help and comment text | — |

Not on the branch: S13d (its prearmed narrow wire is a one-helper mailbox layout that S13e's
fused pair publication bypasses; a pair version would be new design inside
`iq_pair_mailbox_publish`, and it lost prose up to 3.9% on one helper) and S15b (one-helper
fused route select; S15e carries the same ranking kernel, NaN-last fix included, into the pair
publish, and pair P5 cannot exercise the one-helper path). K13 packed concurrent prefill
(`deepseek-s11c`) is 23 staged files on `632e64420`, 109 commits behind; it touches sparse MQA,
the shared executor, Forward and Program and needs a full re-port (after S13a, C16 and the pair
merges) plus helper-on packed P5, real Engine and sparse-MQA GPU checks before any pair timing.
Modeled 1.3× burst TTFT on the pair; it is not part of the first night.

**Before the window (CPU, any time).** Build the A/B arms (P5 only) and the head (all targets)
with `out/tmp-pair/build.sh`, one build at a time (about 12 min per P5 arm and 30 min for the
full head at `-j 8`):

```
cd /ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-pair
out/tmp-pair/build.sh                                         # /build/deepseek-pair (head)
for r in 847a23938 76d6ac897 9b5e4593a 89ddc4442 87a36a449; do out/tmp-pair/build.sh --rev $r ninfer_deepseek_v4_1_flash_p5; done
```

`--rev` exports the commit to `out/tmp-pair/src-<rev>` and builds `/build/deepseek-pair-<rev>`.
The head build is `8941606bf`'s arm plus the review fix, which changes only the adaptive pair's
timing samples (the later of the two concurrent bank publications is each layer's origin; before
it, nearly every sampled round was discarded and adaptive residency never moved a record) and
text; static arms are unaffected. Run S12o's ABBA on the head build only.

**Step 0: install and container (no GPU process, about 10 min).** Stop the production server.
Read the new card from KFD sysfs (no GPU context): `out/tmp-pair/find-helpers.sh` prints each
gfx1201 node's ROCm UUID, PCI address, render node and current link. Cross-check the UUID with
`/opt/rocm/bin/rocminfo | grep -E 'Uuid|gfx1201|BDFID'` (rocminfo prints the BDF as a decimal
`BDFID`: bus × 256 + device × 8 + function). Never use the iGPU at
`7c:00.0`. Then recreate the builder with both helper render nodes, keeping `/src`, `/models`,
`/ai`, the `/build` volume and production's proxy alias and address:

```
out/tmp-pair/recreate-container.sh GPU-<second uuid>
export PAIR_COLD_PCI=<second pci> PAIR_COLD_UUID=GPU-<second uuid>
export NINFER_GPU_NO_START=<ISO date> NINFER_GPU_FINISH=<ISO date>   # the authorized window
```

`recreate-container.sh` runs `scripts/dev-setup-dual-gpu.sh` with
`NINFER_DUAL_HELPER_ROCM_UUID=GPU-c2146e1b61370523,<second>`, `NINFER_DUAL_SERVE_NETWORK=proxy`,
`NINFER_DUAL_SERVE_ALIAS=ninfer` and `NINFER_DUAL_SERVE_IP=172.20.0.19`, and prints the
container's visible-device variables, devices and networks for a check. Put the new card's
render node and UUID into production's own startup before restarting it.

**Step 1: link and both mailboxes (about 15 min, never cut).** The hot card must be on a
Gen5 x8 or wider CPU root and the cold one at least Gen4 x4 on an independent path (startup
refuses otherwise, and `find-helpers.sh` shows the trained links). The mailbox transport test
against each card in turn (`ninfer_expert_mailbox_test` alone honors
`NINFER_EXPERT_MAILBOX_HELPER_PCI`; its siblings use the hot card), then the HIP and pair Ops
(CUDA mapped-host mock and exact oracles), then memcheck on the pair mailbox; never racecheck
cross-device mailbox code:

```
for pci in 0000:13:00.0 $PAIR_COLD_PCI; do
  out/tmp-pair/gpu-step.sh pair 600 env NINFER_EXPERT_MAILBOX_HELPER_PCI=$pci \
    ctest --test-dir /build/deepseek-pair -R '^ninfer_expert_mailbox_test$' --output-on-failure
done
out/tmp-pair/gpu-step.sh pair 900 ctest --test-dir /build/deepseek-pair --output-on-failure \
  -L hip -E 'real|flash_next|^ninfer_expert_mailbox_test$'
out/tmp-pair/gpu-step.sh pair 600 ctest --test-dir /build/deepseek-pair --output-on-failure \
  -R 'ninfer_iq_(pair_mailbox|pair_round_partition|expert_partition|clamped_experts)_test'
out/tmp-pair/gpu-step.sh pair 900 compute-sanitizer --tool memcheck \
  /build/deepseek-pair/tests/ninfer_iq_pair_mailbox_test
```

Pass: every case passes on both cards (word atomicity runs 60 s per direction), and memcheck
reports no error. Stop the night on any failure here.

**Step 2: static pair correctness (about 20 min, never cut).** P5 with both helpers, ranked
band placement, static residency, 16 lanes, 1,100-token prompts, 32 steps, no timing: graph
against eager bit identity (B1/B4/B16 and verify W4), batched and verify columns against solo
within the route floor (mean KL 0.025, top-1 0.95), greedy samples against argmax, and the 7,680
settled records. Then the pair against one helper on the same build (code only), the
cross-topology KL, which changes which records are rounded to BF16 and so is not bitwise:

```
out/tmp-pair/gpu-step.sh pair 900 out/tmp-pair/p5.sh check static code deepseek-pair
out/tmp-pair/gpu-step.sh pair 900 out/tmp-pair/p5.sh check static prose deepseek-pair
out/tmp-pair/gpu-step.sh pair 900 out/tmp-pair/p5.sh check topo-pair code deepseek-pair \
  --logit-output out/tmp-pair/runs/topo-pair/pair.logits
out/tmp-pair/gpu-step.sh single 900 out/tmp-pair/p5.sh check topo-single code deepseek-pair \
  --logit-output out/tmp-pair/runs/topo-single/single.logits
out/tmp-pair/venv/bin/python out/tmp-pair/topology-kl.py out/tmp-pair/runs/topo-single/single.logits \
  out/tmp-pair/runs/topo-pair/pair.logits
```

**Step 3: pair P5 ABBA, ranked by expected value.** Each item is A1 B1 B2 A2 teacher-forced
timing over 16 lanes at B1/B4/B8/B12/B16, p-less 1.5, 128 rounds per cell, code then prose
(`report.py` applies the merge rule: both paired differences positive and their mean beyond the
larger within-arm drift in every cell, none slower). About 8 min code and 13 min prose per item.

| Rank | Item | A arm | B arm | Extra | Cut? |
|---:|---|---|---|---|---|
| 1 | S15e fused route select | `deepseek-pair-76d6ac897` | `deepseek-pair-9b5e4593a` | — | no |
| 2 | S16a import/group fusion | `deepseek-pair-89ddc4442` | `deepseek-pair-87a36a449` | — | no |
| 3 | S12o adaptive residency (prose first) | `deepseek-pair` static | `deepseek-pair` adaptive | `PAIR_B_ARGS='--expert-residency adaptive'` | no |
| 4 | S13e fused control | `deepseek-pair-847a23938` | `deepseek-pair-76d6ac897` | — | yes, first optional |
| 5 | S16b index hoist | `deepseek-pair-87a36a449` | `deepseek-pair` | — | yes |
| 6 | S12n flex mirrors at 3M KV | `deepseek-pair` | `deepseek-pair` flex | `--kv-capacity 3000000`, `PAIR_B_ARGS=--expert-flex-mirrors` | yes, cut first |

```
out/tmp-pair/gpu-step.sh pair 1200 out/tmp-pair/p5.sh abba s15e code deepseek-pair-76d6ac897 deepseek-pair-9b5e4593a
out/tmp-pair/gpu-step.sh pair 1500 out/tmp-pair/p5.sh abba s15e prose deepseek-pair-76d6ac897 deepseek-pair-9b5e4593a
out/tmp-pair/gpu-step.sh pair 1500 env PAIR_B_ARGS='--expert-residency adaptive' \
  out/tmp-pair/p5.sh abba s12o prose deepseek-pair deepseek-pair
out/tmp-pair/gpu-step.sh pair 1500 env PAIR_B_ARGS=--expert-flex-mirrors \
  out/tmp-pair/p5.sh abba s12n code deepseek-pair deepseek-pair --kv-capacity 3000000
```

and likewise for the other rows. Items are stacked: an arm includes every earlier commit, so a
rejected item is reverted (`git revert -m 1 <merge>`) and later arms are rebuilt before their
own ABBA. S15e has the most direct per-layer saving (the router Op leaves the critical path at
B1–B8), S16a won code on one helper at every width with prose inside drift, and S12o decides
the production residency mode: the one-helper prose panel was tail-bound and the pair can hold
every record. S13e is the design base for S15e and is kept unless it is slower beyond drift.
S16b won only code B1/B4 on one helper; S12n lost 0.4–4.5% with one helper.

**Step 4: served C16 (about 25 min, never cut).** Fresh servers on the head build with the
residency chosen in step 3, C16, 8,192 max context, 131,072 shared KV tokens, speculation off,
p-less 1.5, seed 7711, 512-token cap: eight code warm waves then two measured, 24 prose warm
waves then two measured; the measured mean decode width must be at least 15.84:

```
out/tmp-pair/gpu-step.sh pair 2400 out/tmp-pair/serve/serve-run.sh c16 deepseek-pair static code:8:2 prose:24:2
```

Compare with the one-helper S14a record (code 483.3, prose 433.3 client tok/s).

**Budget.** Core (steps 0–2, ranks 1–3 and step 4): about 2 h 10 min of locked GPU time
including startup and teardown. Optional ranks 4–6 add about 1 h 10 min; run them in rank
order while the window allows, and cut from the bottom. Record every result (pass/fail, gains
and drifts, GPU time) under a dated night-window section here, then merge only qualified items.

**Pair bring-up night (2026-12-13/14).** Topology: the 5090 (05:00.0) and R9700 #2 (03:00.0, hot)
share the CPU x8/x8 bifurcation; R9700 #1 (16:00.0, cold) stays behind the chipset at Gen4 x4.
At Gen5 the bifurcated link failed: the 5090 trained only to Gen1 x8 (1.6 GB/s per direction under
load), fell off the bus once (Xid 79) and wedged on the second CUDA context of a boot (Xid 119 GSP
timeout, then Xid 154), while R9700 #2 reached only Gen4. With both halves set to Gen4 in firmware
and persistence mode on, the 5090 held Gen4 x8 at 13.3 GB/s per direction (both directions
concurrently, 4.8 TB in 3 min, no errors). Startup admission therefore takes Gen4 x8 as the floor
for the primary and hot paths (Gen3 x16 is still refused); placement already scales with path
capacity.

Results on head + that change (static pair, ranked band):
- Step 1: both mailboxes pass (including iq T=128 Split48), 14/14 HIP op tests, partition and
  clamped-experts ops, pair mailbox memcheck 0 errors. Open: `ninfer_iq_pair_mailbox_test` fails
  its HotSealed (T=48) timestamp check: the sealed hot slot's `publish_end` is 0 in the first
  round and stamped in the second (3a9716596 stamps sealed publishes). This affects adaptive
  timing samples only; resolve before the S12o ABBA.
- Step 2: static code and prose P5 correctness pass; pair vs one helper (code) 3,684 rows, mean KL
  0.00583, max 0.409, top-1 0.981.
- Step 4, served C16 (speculation off, p-less 1.5, 512-token cap, decode width 16.00): code
  518.1 client tok/s (one-helper S14a 483.3, +7.2%), prose 537.8 (433.3, +24.1%).
- DSpark on the pair. Adaptive DSpark first failed at warm-up (`swa_kv_append` alignment at a
  lane count that is not a multiple of four); the integration fix `dfa0ac34b` and S28's per-row
  widths (`f512a443c`) were cherry-picked. The driver (`ninfer_deepseek_v4_1_flash_dspark`, now
  B = 1..16) ran out of device memory instantiating graphs at B11: the lazily captured verify,
  draft and round graphs (about 5.5 MB each, up to about 200 shapes at 16 lanes) were unbounded
  inside the 1 GiB reserve. `Program::instantiate_within_reserve` now evicts the least recently
  used speculative executable on an instantiation or upload OOM and whenever less than 256 MiB
  stays free; the rerun held 249 MiB free from B7 to B16. Greedy gate: code 4/4; prose 3/4, the
  fourth parting at a top-2 margin of exactly 0.25 logits (the gate's strict bound, two BF16
  steps). On the panels a K5 round costs 1.73 K0 rounds at B1 (the bring-up table: 3.06), and
  drafting beat K0 at every B on code (2.39x at B1, 1.23x at B16) but only up to B3 and at B6 on
  prose (first-hop acceptance about 0.6 against 0.9).
- Served p-less 1.5 cells (client tok/s, code/prose; `--spec none` against adaptive DSpark with
  the provisional K3/K2 defaults): C1 125.0/131.8 against 177.3/135.2 (K5); C2 201.3/205.6
  against 262.7/199.3; C3 251.6/257.9 against 297.1/249.5; C4 300.5/304.7 against 342.6/274.2;
  C8 417.9/418.3 against 428.4/339.4; C12 469.0/477.9 against 465.7/390.5; C16 518.1/537.8
  against 506.0/467.1 (K2). Served chat commits fewer tokens per round than the panels (C8 K3:
  2.66 code, 2.12 prose per row-round), and a prose request never reaches the step-down's 0.55
  acceptance ratio, so `kDsparkPairBatchPolicy` (selected with two helpers) defaults to K5 at C1,
  K3 at C2-C3 and K0 from C4; S30's online picker replaces the static choice.
  With that table the DSpark artifact served C1 176.2/134.8 and C4 294.4/283.1 (every round
  K0): even without drafting it trails the base artifact at C4 by 2% on code and 7% on prose,
  because the drafter's records shrink the 5090's expert placement (more routes to the helpers)
  and every committed token feeds the drafter's feature rings. A picker cannot recover that
  share; a placement that prices the companion's records against the routed ones can.

**S30, online adaptive DSpark drafting (first pair gate failed; rerun pending).** On S31's
served-ranked placement base, `--adaptive-draft` uses the shared online picker from
`qwen3.8-flash-next` (`src/runtime/generation/adaptive_draft.h`). The December 14 pair sweep
(`out/tmp-pair/runs/table-pair`, p-less 1.5) supplies the code/prose mean round times at C1–C16 and
reached-hop-weighted acceptance priors. DSpark uses the picker's causal chain model (rho = 1):
hop hazards pool over K, separately by sampling law, and only full uniform drafting probes
train them. Request evidence predicts but never directly trains the pool. Adjacent probes and
clean ordinary rounds fit the forgetting least-squares time model by batch size and longest
active context; the sweep times are fallbacks, not regression samples. A timing-only probe from
K0 skips a challenger only if both arms have measured timings supported at the current context
and the challenger cannot win even at perfect acceptance. Uniform hazard probes are unchanged.
Draft and verify graphs of one shape stay resident and are evicted together. Destroying a graph
executable does not raise free device memory (249 MiB stayed free from B7 to B16 above), so
evicting until the 256 MiB floor is met emptied the cache at every shape switch: in the December 17
B2 leg, after 31 shapes, 168 of 168 switches recaptured both graphs and none of 577 same-shape
rounds did, at about 5 ms per C1 round. `GraphResidency` replaces one least recently used shape per
new shape instead. On the production cal1 trace (405,151 drafting rounds, 29 shapes) a cache of 25
shapes recaptures 4 times in simulation, against 12,447 for the emptying policy. The shared context
slope
uses only arms with sufficient discounted sample weight and length spread. Each live estimate
stays within its arm's observed length range; without slope support it uses the unadjusted live
mean. All arms are priced at Program settlement: the decode call for K0, the sum of speculate
and resolve for K>0. Graph capture and reinstantiation, overlapping KV copies (including SSD
scatters), and clamped batches are excluded from the fit. K0 ages request evidence.
Constraint-clamped and partly published walks supply no hazard observations. S28's per-row
extents remain funded individually even though a single arm sets the verify rectangle.

Continuation layout 2 replaces DSpark temperature-calibration bytes with the sampler law and
hazard sums at the exact frontier. Calibration resets per request; one quarter of the evidence
survives a same-law exact-frontier append through VRAM, RAM or SSD. Checkpoints carry none and
cancelled prefill restores the original evidence. All pre-layout-2 DeepSeek SSD directories are
incompatible even without speculation; keep those directories intact and use a separate location.

Gate: pair Engine suite (including replay's nonempty frontier carry, checkpoint regeneration and
cancellation) and served ABBA against S31 with a timing-only overlay. Score full-batch settled
Program throughput and wall throughput at C1/C4/C8/C12/C16, code and prose, with the production
launcher's plain sampler (`--no-p-less-sampling`, registered DeepSeek T=1.0 and top-p=1.0),
replay prefill and 2,970,000 KV tokens on both arms. The scorer checks sampler ID 2 and the
resolved settings. The p-less sweep only seeds the picker; live plain acceptance updates the
plain-law hazards. The first gate found a repeatable prose-C1 regression dominated by same-arm
round time; seven other cells were inconclusive from candidate drift. The 60-minute rerun keeps
the same cell lengths and comparability thresholds. See the [runbook](../out/tmp-s30/RUN.md)
and [diagnosis](../out/tmp-s30/DIAGNOSIS.md). Do not qualify or deploy from CPU evidence alone.

**S31, served expert-route profile for placement and mirrors (CPU candidate; GPU gate pending).**
`route_counts.py` compiles the latest cumulative snapshot of each of five production starts
(December 14–15 local time), discounting lookup volume by age with a 24-hour half-life. These
are distinct decode/verification expert hits, not token routes or telemetry about which copy
served a route. Static startup applies the existing ranked critical-path solver with this prior,
measured usable byte budgets after registration/reserves, and the links' provisioned capacities.
It does not equalize durable bytes: the extra Cold work that would impose on the x4 chipset link
cannot be redirected in DMA prefill. Both helper banks independently pack remaining bytes with
nonlocal records ranked by potential service relieved at the durable owner per encoded byte
(expected distinct hits times record-read plus one source link column, if remote). This values
Cold copies even when the Primary's records are hotter. Expert ID breaks ties. Skip records
too large for the remaining bytes. Copies come from the same artifact upload
pass; prefill uses only durable masks and its add order is unchanged.

Decode and verification use the existing fused partition over the actual routed set, extended
to all six directions between the three devices. For each direction the scan prices every
prefix ranked by incremental compact-column cost and expert ID. It chooses the assignment
with the lowest modelled maximum busy time, including distinct reads, fixed packet costs and
actual per-bank column reach, keeping the durable assignment on a tie. This is a bounded
single-direction search, not a global assignment optimizer. Only one copy serves a distinct
record per layer and round. Each helper returns its BF16 partial; primary FP32 join order and
shared-expert placement are unchanged. The split can alter numerical trajectories.

Keep durable residency static by default. S12n lost 0.4–4.5% in one-helper serving and its dispatch
contrasts varied in sign by shape. S12o pair movement remains unqualified; the archived pre-fix
stamp path also discarded nearly every sample. Static copies can balance immediately without
running a mover or reading records back over the chipset. The adaptive candidate uses the same
compiled prior, normalized to the policy's existing live half-life, and remains peer-only for
helper mirrors. P5 can select the static candidate with `--pair-placement ranked-mirrors`.
This is not a claim that the new static placement beats the incumbent:
production's same-layer map already won 0–10% on matched C1–C4 decode against ranked M0, with
2–9% prefill cost. Qualify S31 with the [pair Engine and served ABBA gate](../out/tmp-s31/RUN.md)
against `/build/deepseek-morning` with control map `same_layer-be5b9edda07bdaee`, code and prose
C1/C4/C8/C12/C16, production sampler, replay prefill and 2,970,000 pooled KV tokens on both arms.
Before the served comparison, require real Primary-to-helper stocked routes. On the replay-prefilled
teacher-forced panel, P5 checks the compact packet IDs against the router's columns and requires
bit-identical BF16 partials on every copy-bearing column when replayed on the same helper from
fresh artifact records. The dispatch tests check the CUDA masks and FP32 join separately. Logits
from durable-only dispatch are not an oracle for copy dispatch: a legal durable-only alternative
can diverge more on this panel than copy dispatch does (see [Brief 3](../out/tmp-s31/REPORT.md#brief-3)).

**S32, merge the integration branch into the pair (2026-12-14; GPU gates pending).** The pair's
multi-bank helper paths coexist with S20 bounded replay, S21 retention and RAM/SSD tiers, S24
recovery and interruption, S25 system-prompt entries and DSpark logprobs, S27 fault tests and
S29 padding skip. Replay is helper-free: prefill tickets index full forwards by layer across
all 40 layers. Padding positions reach the router only without helpers because the fused pair
publication and partition kernels require real expert IDs. The helper prefill route-map Op and
shared route counters still understand the inactive sentinel. DeepSeek uses `PagedKVAllocation`
for all lanes, with whole-extent withholding for `--expert-flex-mirrors`; see the [paged KV
contract](../docs/maintainer/paged-kv-cache.md#55-withheld-pages). The pair-specific DSpark table
selects the arms while the S28 per-row extents and S25 logprobs/telemetry use the resulting round.
Qualify pair parity, DSpark greedy, the Engine suite on the pair, and served retention at
production flags before deploying.

Status at deployment, 2026-12-14 09:29:
- **Production.** The merge build serves production on port 8002 at the user's request: static residency, 6 GiB KV RAM tier, route profile and speculation log on.
- **Placement at startup.** The 5090 holds 2,054 records. The hot R9700 holds 1,855 (17.1 GB free). The cold R9700 holds 3,771 (0.58 GB free).
- **DSpark greedy, 128/128.** Code passes 4/4. Prose passes 3/4; prompt 2 diverges at margin 0.25, the strict near-tie boundary, the same class as the pre-merge pair's prompt 3.
- **Production dry run.** Decode is 242–273 tok/s at C1. The second turn is `restore_turn_checkpoint` with 1,844 tokens cached and an 83 ms TTFT.
- **First served requests.** System-prompt reuse comes from `host_ram` (0–1 ms load). Prefill is 1.4–2.2k tok/s on 1.5–3.2k-token prompts.
- **Still pending.** The served speed cells (the first attempt only failed the harness's KV-free assertion, since relaxed for retention) and the Engine suite (base, `--kv-tiers`, `--prefill`, `--dspark-logprobs`).
- **Read-only review.** Two P2 findings are inherited from the integration: a cancel during the final prefill step loses the resumed continuation, and cancelling an admission copy hold can abort an untouched retained source. One P3 is merge-specific: a flex reclaim failure leaves a retained lane half-rewound, because `reopen_lane` mutates state before `reserve_pages`.

**Pair queue order (user, 2026-12-14).** The S32 served cells and Engine suite run first, then S34's remaining served qualification, S33, S35, S31 and S30.

**S34, `xhigh` effort and the tool-loop detector (CPU verification complete; served qualification pending).** Production evidence, 2026-12-14:
- **`xhigh` rejections.** 167 requests from the user's agent client failed with HTTP 400 `reasoning_effort_not_supported` because they sent `xhigh`.
- **Undetected tool loops.** Single-call tool loops repeated unchecked: runs of about 750 identical 93-token turns, about 3,000 in all, and a separate 23-turn run of a 278-token call. No recovery event fired.

The frontend maps `xhigh` to `high` (75). The shared recovery policy proves unchanged calls and
results without requiring reasoning after three complete cycles, permits an affirmed poll after a
nudge, and makes a final tool-free attempt for a matching six-cycle proof or an unnudged matching
proof after both ordinary retries. Sustained cycle exclusions can trigger a reasoning retry, and an edited DeepSeek retry
preserves an independent continuation for the original conversation when cache resources permit.
See [serving recovery](../docs/serving.md#function-tools) for the active contract.

CPU contract, native rendering, grammar, scripted executor, and API tests cover this policy. The
remaining gate is a served multi-turn smoke with a synthetic identical-result tool loop and a
synthetic poller. Do not reuse production traffic.

Served loop replay (2026-12-15, pair, production launcher, recovery on, local git-excluded fixtures, no tool
executed). On `deepseek-loop-recovery` 1c9cf6dd8: 16/16 single-shot trials escaped (15 new calls, one text answer);
8/10 agent trajectories continued, and both Chat H compacted trials exhausted because the compacted nudge needed 964
KV pages against 962 admitted. Integration branch `deepseek-next` (DSML grammar fixes, DeepSeek retry funding from the
KV pool, static pair owner map) e77e2521e: Engine suite PASS; Chat H compacted 4/4 nudged and continued with a new
call; Chat H loop, proof and chat I continued at both efforts; Chat H escalation gave a tool-free answer at
`high`, while at `max` the single tool-free attempt wrote 5,410 tokens of repeated text and ended
`generation_recovery_exhausted` (the contract's terminal outcome; one sample, earlier `max` sample answered). Reasoning
logprobs on these runs show p-less keeping a single token on 86–100% of reasoning positions.

**S35, p-less temperature ladder for DeepSeek (queued 2026-12-14, user request).** Production samples p-less at temperature 1.0, borrowed from Flash-Next's ladder, where 1.5 scored 7.7 points below 1.0. DeepSeek has no ladder of its own. Run the ladder benchmark ([`docs/maintainer/ladder-benchmark.md`](../docs/maintainer/ladder-benchmark.md), `eval/README.md`) on the pair production build, served as production serves it.

Temperatures: 0.6, 0.8, 1.0, 1.2 and 1.5 under p-less, plus a plain-sampling arm (`--no-p-less-sampling`, the model card's recommended preset). Under p-less a confident distribution keeps one token at any reasonable temperature, so the plain arm tests whether p-less's near-greedy behavior inside loops costs quality or causes the reasoning loops of the S34 incidents. Score loop incidence (recovery events per request) alongside accuracy. Throughput per temperature comes from the same run, since DSpark acceptance falls as temperature rises.

Output: the highest temperature with no quality loss beyond the ladder's noise against the best arm, and the speed at each. If the result differs from 1.0, the production temperature changes with the user's approval. Budget: size it with the ladder's own cost estimate before launch, within the GPU-window limits, split into per-temperature steps.

Result (2026-12-15, `/build/deepseek-loops` 1c9cf6dd8, production pair launcher on port 8012, static residency,
adaptive DSpark, C16, 220 matched items per arm over five families at LAD1 levels, `thinking_token_budget` 4096,
`max_tokens` 5120, no request errors):

| Arm | Accuracy [95% CI] | Δ vs best [95% CI], pp | Requests with any recovery event | Decode tok/s C16 | Solved/h |
|---|---|---|---:|---:|---:|
| p-less T=0.6 | 56.4% [50.9, 62.7] | best | 0.9% | 716 | 395 |
| p-less T=0.8 | 53.2% [46.8, 60.0] | −3.2 [−10.9, +5.0] | 1.4% | 715 | 366 |
| p-less T=1.0 (production) | 53.6% [47.3, 60.0] | −2.7 [−10.0, +4.5] | 0.5% | 698 | 365 |
| p-less T=1.2 | 55.5% [49.1, 61.8] | −0.9 [−8.6, +6.8] | 0.5% | 717 | 373 |
| p-less T=1.5 | 54.5% [48.2, 60.9] | −1.8 [−8.6, +5.0] | 0.5% | 713 | 370 |
| plain (model card) | 54.1% [48.2, 60.0] | −2.3 [−10.0, +5.0] | 0.0% | 686 | 344 |

Every arm is on the plateau (paired CI half-widths up to 8 pp); the run resolves no quality loss from 0.6 to 1.5 or
from plain sampling, and no arm exhausted recovery. Under this 4,096-token reasoning cap, loop recovery is rare at
every temperature, so the S34 incidents (8,192-token cap, long agent contexts, tool calls) are not reproduced by
short-context reasoning at T=1.0. The rule's highest plateau temperature is 1.5, but the data cannot distinguish the
arms; production stays at 1.0 unless the user chooses otherwise. Artifacts: `out/tmp-s35/results/` in the
`deepseek-loops` worktree.

**S36, per-layer split of the helper pair (2026-12-21; CPU verified, GPU gate pending).** On the
94 GB 1214 decomp pack the `ranked` split leaves Cold without records in 11 of 40 layers (21-24,
26-28, 30, 31, 33, 34), so Hot does all their helper work. The pack fills both cards (17 copies
fit), so dispatch cannot repair it. The band solver accepts this because it weights one-column
rounds at 62%, where a second exchange costs more than it saves; drafting runs 12-24 columns at
C4-C8.

`--expert-pair-split layer-balanced` keeps the ranked primary set and deals each other record, in
rank order, to the fitting helper with the lower expected busy time in that layer. It uses the
existing prior, round weights and per-card read and link rates, reserves the Hot mirror floor, and
packs ranked copies into the remaining space. Both splits run the same kernels. On the real pack
the planner reproduces both logged `ranked` owner digests and takes 20 ms.

Monte Carlo of routes on the exact maps, fitted to the 2026-12-21 Nsight waits; saved round time as
a share of the traced round (C6 K2: of its served round). The range covers an unflattened prior,
popularity drift and a 17% slower Cold card; a flatter popularity gives more:

| Split against `ranked` | C1 K3 | C4 K2 | C6 K2 | C8 K1 |
|---|---:|---:|---:|---:|
| `Interleaved` planner mode as built | +3.7% | +7.9% | +11.7% | +12.4% |
| `layer-balanced` | +4.0% (3.8-4.2) | +8.3% (6.6-8.7) | +12.2% (9.7-13.0) | +13.0% (8.2-14.2) |

- An exchange search over the expected per-layer maximum of the three GPUs, variance included, with
  4-36 columns, fitted rates and a free primary set, matched `layer-balanced` within 0.5% of a
  round in every case. Changing the round weights or rates did not change that, so no new constants
  are needed. `Interleaved` also ignores link rates and leaves the per-layer balance to chance.
- **Prefill.** Replay runs only layers 0-19 over the whole prompt, and Cold already owns records in
  all of them. Its x4 packets dominate and do not change, so the model gives no loss (under 1%).
  Full prefill would add Cold's packets in 11 decoder layers, about 14% more helper-path time per
  sub-chunk; keep `ranked` for full prefill.

The gate uses one build for both splits and leaves the deepseek-main-next gate untouched. Run it
after production is stopped, from this branch's checkout:

```sh
python3.11 -B out/tmp-prod/deepseek_balance_gate.py --dry-run
python3.11 -B out/tmp-prod/deepseek_balance_gate.py --execute --only engine
python3.11 -B out/tmp-prod/deepseek_balance_gate.py --execute --only timing
python3.11 -B out/tmp-prod/deepseek_balance_gate.py --execute --only ab
```

| Part | Estimate | Cap | Content |
|---|---:|---:|---|
| `engine` | 14 min | 17 min | profile/SSD transitions and the replay suite with `layer-balanced` |
| `timing` | 8 min | 10 min | round stamps at fixed K2, C1/C4/C8/C12, both splits: waits and busy time per card and layer |
| `ab` | 46 min | 60 min | six pairs of fresh servers: C1/C4/C6/C8 code and prose, two 30K-token prefills, one prefill beside four decoding lanes |

Decode decides: the 95% lower bound of the full-width tok/s delta must exceed 0 at C4, C6 and C8 and
-1% at C1. Prefill and mixed results are reported with intervals beside it. Each part resumes by
case, split or pair; receipts are in `out/tmp-prod/deepseek-1214-balance-gate/`.

**S33, decoder bounded replay on the helper pair (implemented; requalification pending).**
DeepSeek-V4.1-Flash was post-trained for 8B-active prefill via 128-token decoder SWA bounded replay
and 16B-active decode ([TR] pp. 19–20; [MODEL] §7 item 38 and §11 item 55). Full is the reference
code's path and remains the default. Opt-in `--prefill-mode replay` supports zero or two helpers.
The encoder runs
layers 0–19 and layer 20's compression for all appended positions, using one durable-only DMA
prefill round per sub-chunk. A separate short DMA round runs layers 20–39 over the 128-column tail.
Tickets start at zero per role and phase, retain absolute layer tags, and omit banks without any
durable owner for the span. The Hot and Cold join order and decode's padding rules are unchanged.

Each completed tail commits decoder and DSpark rings, including at a system-prefix frontier.
Completing steps remain revocable until cancellation is checked; cancellation retains the resumed
checkpoint or closes the lane without resolving the sample. An unused checkpoint image is prepared
in the prefill settlement; replacing a live checkpoint defers its overwrite until acceptance. No
incomplete state crosses a tier boundary. Opt-in request-log phase timings separate host Engram
work, encoder, tail and exposed
CUDA helper acquire waits from total request latency.

Qualification ([runbook](../out/tmp-s33/RUN.md)) keeps transport, cancellation and Engine behavior
blocking, including bytewise replay-to-replay RAM and SSD round trips of live pages and opaque
images at the frontier and turn checkpoint. Gate 3 requires matched-input, matched-geometry
full/replay equality for layer 20's global rows, keys and SWA rows, encoder SWA rings, live
compressor pending pairs and Engram history on the same static pair. Deeper decoder and DSpark
rings use an exact, same-truncation control across cold, full-history and replay-history appends;
they need not match the untruncated full forward. The independent codec/trajectory envelopes and
teacher-forced KL(full‖replay) and top-1 are diagnostics, not replay vetoes. Archived `split4146`
global bytes match despite shared envelope outliers; that archive does not establish the added
state and provenance checks ([CPU report](../out/tmp-s33/REQUAL-REPORT.md)). Keep the uninstrumented
pre-S33 vs S33 full-path control with turn checkpoints and the served ABBA for cold 2K/16K/64K
TTFT/prefill and C1/C8 decode, including the tool/reuse smokes. A repeatable full-path or decode
regression blocks qualification.

After gates 1–5, run a separate bounded task-quality A/B on one build: full vs replay, 220 matched
S35/LAD1 items, C16, p-less T=1.0, `thinking_token_budget: 4096`, `max_tokens: 5120`, otherwise
production. Report macro accuracy and the paired 95% CI for replay minus full. A ±8 pp interval
only rules out large losses; it is not evidence of equivalence. Gates 4–5 and the ladder together
use at most 90 GPU minutes. Replay stays opt-in pending qualification; changing the default then
requires the user's approval.

**Widening past 128 columns (S19, C20 × 8 = 160).** The pair code is written for the C16
width of 128 and has spots that do not conflict textually. The partition's `kPairThreads = 128`
(one thread per column) fails `static_assert(kPairThreads >= kIqPartitionMaxTokens)`; it needs at
least 160 threads (192 keeps whole warps) and `kPairThreads / 32 >= kColumnWords` rechecked,
with `kColumnWords = kIqPartitionMaxTokens / 32` becoming 5. The pair key packs
`kDeltaBias = kIqPartitionMaxTokens × kIqPairMaxColumnNs`, so its two bit-width static_asserts in
`iq_pair_round_partition.h` must be rechecked at 160. The pair mailbox publish sizes its ballots
from the width, and the tests list 128 explicitly. The Mapped import grid grows from 33 to 41 CTAs
of 256 threads (`import_blocks(Mapped, 160)`); the route-plane copy stays at two units per thread.
Mapped copy CTAs spin on CTA 0, which is safe only if the whole grid is co-resident. 41 CTAs is
less than gfx1201's 64 compute units, so an idle device holds the grid in one wave. But
co-residency also depends on what else occupies the R9700 when the import launches, namely the
previous layer's expert kernels on another stream. That argument is unverified at 33 as well and
is cross-device mailbox design: S19 should flag it and qualify it on hardware (the Step 1 mailbox
tests at full width), not assume it. Also update the "T <= 128" strings in
`iq_expert_partition.h`/`.cpp` and "two at 128 columns" in `expert_mailbox.hip`.

**Afterwards.** DSpark re-pricing on the pair, the S13b C1-only singleton down epilogue
(dispatch only at width 1), the K13 re-port, per-layer acquire traces for both helpers, the
3M/DSpark smoke on the pair and product limits follow, in the order of the list above.

**Round-3 targets (2026-12-03).** A Fable review of the S14d profile (`deepseek-s14d`
`260132b23`) ranked items 1–6. Those items are bit-identical and transfer to two helpers. The
durations are raw measurements from the S14d exports; the gains are estimates,
each to be confirmed by its kill test.

1. **S8 second token tile at T 9–16.** Going from C8 to C12 adds 16.4 µs per layer across the
   dense projections, 0.65 ms per round (3.0% of code C12). Give each token tile its own warp
   over the same K ranges, and extend fused `output_a` to 16 columns. Dispatch only at 9–16
   columns. Estimate 0.3–0.5 ms at C12/C16. Kill test: cold public-Op ABBA at T 9/12/16,
   with T = 8 as the unchanged control. **S15a did not pass the Op gate** (results below);
   keep the original dense dispatch and eight-column fused `output_a`.
2. **Pre-dispatch control chain.** Router, top-six, partition and publish take 14.7 µs per
   layer at C1 (6.7%) and 19.3 µs at C12. Two changes:
   - (a) A one-barrier rank select inside the partition/publish CTA, building on S13e. It
     keeps the same tie rule and the same k-order sum. Estimate −5 µs per layer.
   - (b) Start the mHC coefficient fork after publish, since it delays the router projection
     (5.5 vs. 3.46 µs isolated). Estimate −2 µs per layer when wide.

   Kill test: a graph-chain Op bench, then a P5 ABBA.
3. **Engram gather before graph launch (S15d; dropped).** S14d's settled
   node traces show that the delay from submission to the first GPU activity grows from 0.046 ms
   with no preads to 0.36–0.59 ms with 90–235 preads at C8/C12. That first activity was the
   module-0 upload in 1,263 of 1,304 rounds across the six code/prose cells, so in those rounds
   nothing in the graph ran on the GPU while the first panel was read. Embedding has no graph
   dependency on the gathers and sometimes starts before the first upload. The submission delay
   is therefore not all recoverable by moving the reads. The unconditional read-ahead lost at
   B12 in P5 code (results below). The revision probes at prepare time and dispatches read-ahead
   only when at least one row misses both the RAM tier and the cache. All-hit rounds keep the
   in-graph gathers and skip worker dispatch and joins, but still pay for the probe. The two
   cache replays and upload edges stay the same. The revised candidate did not clear drift at
   any width in prose P5; keep the incumbent in-graph gather.
4. **R9700 grouping folded into the import leader workgroup.** Removes one HIP edge, measured
   at about 6.2 µs per layer in the baseline traces (a helper-side ceiling of 0.25 ms per round).
   This differs from the S13b one-launch and from K4. **S16a passed the repeated routed-chain
   slowdown screen and the code P5 gate at every width, but no prose cell cleared drift; it is
   held for pair P5** (results below).
5. **PDL weight prologue for S8 kernels.** Load the first super-block before
   `wait_for_dependencies()`. This reads no extra bytes, unlike L2 prefetch. Estimate
   0.17–0.29 ms; the ceiling is 0.6 ms. S15c keeps the incumbent register tiles and K
   reduction. The initial cold captured public-Op ABBA (RTX 5090, CUDA 13.1, T=1–8, 12 and
   16) found a 2.69–9.30% regression in the sparse attention/output chain, so both output
   projections stay ordered. The restricted candidate (`418acc7d0`) uses only mHC → `q_a|kv`
   in captured decode, fused SWA append/norm → `q_b`, and clamped SwiGLU → shared down.
   The helper's publish → shared gate/up edge remains ordered.

   In the restricted cold ABBA (32 distinct weight copies, T=1–12 and 16), query latency
   fell 1.75–6.99% and shared-expert latency fell 4.35–8.23%, beyond drift at every width.
   Across all four legs, projection, ring and I8G32 output bytes matched. The restored
   output chain used identical GPU instructions and was within drift at every width when
   timed separately from the changed chains. The affected Linear/Grouped Op tests passed,
   and memcheck, racecheck and synccheck were clean. Nsight graph-node traces at T=1 and 16
   showed all three consumers entering 1.25–3.97 µs before their producers ended; none did
   so in the ordered baseline.

   Helper-on P5 (RTX 5090 + static R9700, 128 teacher-forced rounds per cell, p-less 1.5).
   Cells report mean baseline → candidate aggregate decode tok/s and relative gain:

   | Panel | B1 | B4 | B8 | B12 |
   |---|---:|---:|---:|---:|
   | Code | 113.46 → 116.00 (+2.24%) | 285.82 → 289.00 (+1.11%) | 407.94 → 411.84 (+0.96%) | 484.12 → 488.08 (+0.82%) |
   | Prose | 50.48 → 50.87 (+0.77%) | 84.42 → 84.66 (+0.29%) | 113.74 → 114.07 (+0.29%) | 138.19 → 138.14 (−0.04%) |

   All eight P5 runs passed their correctness checks. Every candidate run verified 120
   expected dense programmatic edges in each of the production T=1 and T=12 decode graphs.
   Both paired comparisons improved and mean gain cleared drift in seven of eight cells.
   The initial prose B12 result was inconclusive: the legs disagreed, and the mean
   difference was within 0.39% drift. The width-gated candidate (`ca3d43247`) enabled PDL
   only for decode and verification with at most eight packed columns, leaving B12 as an
   ordered control. The same helper-on P5 ABBA measured:

   | Panel | B1 | B4 | B8 | B12 ordered control |
   |---|---:|---:|---:|---:|
   | Code | 113.49 → 116.07 (+2.27%) | 285.73 → 289.05 (+1.16%) | 408.05 → 411.76 (+0.91%) | 484.89 → 484.37 (−0.11%) |
   | Prose | 50.51 → 50.87 (+0.72%) | 84.40 → 84.76 (+0.43%) | 113.69 → 114.03 (+0.30%) | 138.09 → 138.33 (+0.17%) |

   All eight P5 runs passed correctness with identical non-speed reports within each panel.
   Each candidate run verified 120 dense programmatic edges at T=1 and zero at T=12.
   All six active cells improved beyond drift. Prose B12 was within drift (0.28%), but
   code B12 was 0.11% slower versus 0.04% drift despite using ordered launches. The
   cause was not established. The width-gated candidate did not clear the no-regression
   gate and was reverted in `bf78e79b2`, restoring the implementation of `418acc7d0`.

   A prose-only repeat used two successive blocks (ABBA then BAAB) under the same locks.
   B12 was the primary cell; the narrower cells came from the same launches. Gains in
   aggregate decode tok/s and within-arm B12 drift:

   | Block | B12 baseline → candidate tok/s | B12 gain / drift | B1 gain | B4 gain | B8 gain |
   |---|---:|---:|---:|---:|---:|
   | ABBA | 138.2649 → 138.5182 | +0.183% / 0.169% | +0.92% | +0.34% | +0.31% |
   | BAAB | 138.4113 → 138.5985 | +0.135% / 0.031% | +0.87% | +0.50% | +0.31% |

   Both paired legs improved and the mean gain cleared each block's drift in all cells.
   All eight runs passed correctness with identical non-speed reports, and each candidate
   verified 120 dense programmatic edges at both T=1 and T=12. **Keep the ungated
   three-edge implementation; the output projections stay ordered.** The two-block repeat
   used 16.6 minutes of locked GPU time.
6. **Hoist the index side.** The compressor projections, `kv_compress` and the head-weight
   projection do not need the query rank or SWA ring. Start them beside `q_a|kv`. Estimated
   gain: 0.03–0.1 ms. **S16b cleared the replicated code gate only at B1/B4; held for pair
   re-measurement** (results below).
7. **S16c: split the target shared expert over the 5090 and both R9700s. No-go at current
   pricing.** Keep all widths at zero; collect pair traces before committing kernel work.
   This item changes arithmetic. See the design and pricing below.

**S15a, S8 second token tile (2026-12-03, not landed).** On the RTX 5090 (CUDA 13.1.115,
`sm_120a`), the candidate assigned each eight-column tile its own warp at T = 9–16. The two
warps for a K slice shared a single global weight pass through CTA-local packed-weight staging;
K bounds, FP32 accumulation and split merge order were unchanged. The `output_a` test timed
its complete I8G32 output Op (including the baseline quantizer launch above T = 8). The cold
public-Op CUDA Graph ABBA held both GPU locks and the build lock. Each graph cycled 32 weight
allocations; values below are the two per-arm medians averaged, in µs/call.

| Public Op | T = 8, base → test | T = 9, base → test | T = 12, base → test | T = 16, base → test |
|---|---:|---:|---:|---:|
| `q_a\|kv` | 8.384 → 8.370 | 11.011 → 10.615 | 11.209 → 11.132 | 11.442 → 11.470 |
| `q_b` | 20.404 → 20.402 | 21.715 → 26.277 | 22.462 → 26.485 | 22.588 → 26.976 |
| `output_a` (I8G32) | 16.511 → 16.507 | 20.497 → 22.766 | 20.703 → 22.866 | 21.242 → 23.162 |
| `output_b` | 20.467 → 20.477 | 23.380 → 25.190 | 23.580 → 25.507 | 23.654 → 26.943 |
| Shared gate/up | 13.851 → 13.872 | 17.227 → 20.788 | 17.534 → 21.718 | 17.843 → 22.162 |
| Shared down | 7.293 → 7.294 | 8.834 → 9.934 | 9.095 → 10.162 | 9.303 → 10.573 |

The three FP64 suites and Compute Sanitizer memcheck, racecheck and synccheck passed. Every
output bit matched across all four runs (FP32 and BF16 projections; both grouped I8G32 planes).
The T = 8 control moved at most 0.16%. The five Q5_K Ops lost 7.7–24.2% across the changed
widths. `q_a|kv` improved at T = 9 and T = 12 (3.60% and 0.69%) but did not improve at T = 16
(the candidate was 0.24% slower, with both baseline medians below both candidate medians).
Halving serial MMA issue per warp did not offset the cost of this staging and warp mapping.
No route passed the all-width gate, so the candidate was removed and no Engine P5 ABBA was run.

The review corrects four profile readings:
- mHC is mostly off the critical path; its common-path mix is 0.29 ms.
- The "Router" row understates the control chain.
- Traced rounds include about 5% of node-tracing overhead.
- Prose IQ rows do not predict two-helper behaviour. One-helper adaptive never exchanges
  records between primary and helper, so part of the prose excess comes from policy.

On the pair, first measure the settled per-layer prose maxima under S12o `PairBalance`, then
decide whether anything new is needed. For the C1 dense gap, persistent and stream-K designs
are not credible because the kernels are byte-bound plus 2.2–2.9 µs fixed. Item 5 cleared the helper-on
P5 gate on the tested widths; D6 (NVFP4 dense, lossy) remains the user's decision.

**Night window 2026-12-03, outcome.**

Merged:
- C16 (S14a, `fe3a72d31`) with active-row staging.
- S8 PDL on the `q_a|kv` → `q_b` and shared gate/up → down chains (S15c, `e11e1a8ed`).

Dropped:
- Explicit L2 prefetch (S14c).
- Wide S8 token tiles (S15a).

Held:
- S15b fused route select at T ≤ 8 (`deepseek-s15b`, `528d846ff`). It won on code, but prose B4/B8 stayed inside drift on the tail-bound one-helper prose panel. Requalify it on the pair through S15e.
- S13d, for the pair.

Ready for the next window:
- S15d Engram read-ahead (`deepseek-s15d`, `dff1ee249` on `e11e1a8ed`). It is reviewed; its GPU steps are in its review request.

Ready for the second R9700:
- S15e fused route select in `pair_mailbox_publish` (`deepseek-s15e`, `582966332` on S13e). It is reviewed. Run the pair Op oracle and sanitizers, then pair P5 ABBA against S13e at identical static placement, B1/B4/B8/B12/B16, code and prose.

Remaining round-3 targets: none open. Items 4 (R9700 grouping fold, S16a) and 6 (index
hoist, S16b) were measured in the 2026-12-04 window and are held for the pair; item 7
(pair shared-expert slice, S16c) is no-go at current pricing (results below).

**S15d, Engram read-ahead (2026-12-04, dropped).** P5 code ABBA compared `e11e1a8ed`
with `dff1ee249` on RTX 5090 + one static R9700 with the real IQ4_NL tier (4 GiB resident),
16 code panels, 1,100 prompt tokens and 128 teacher-forced decode rounds per cell, p-less 1.5.
All four runs passed correctness with identical non-speed reports. Throughput is aggregate
settled decode tok/s; drift is the larger within-arm spread relative to the baseline mean.

| Batch | Baseline mean | Candidate mean | Change | Drift |
|---|---:|---:|---:|---:|
| B1 | 115.9782 | 115.9270 | −0.044% | 0.376% |
| B4 | 288.5726 | 288.4055 | −0.058% | 0.118% |
| B8 | 408.3353 | 408.1433 | −0.047% | 0.050% |
| B12 | 483.0404 | 482.5563 | **−0.100%** | 0.051% |
| B16 | 576.2489 | 575.9711 | −0.048% | 0.064% |

B12 lost in both adjacent pairs (−0.111%, −0.089%) and exceeded drift. No cell cleared the
speed gate; the unconditional candidate stopped before prose or served testing.
The code ABBA held both GPU locks and the build lock for 469 s. The B12 loss corresponds to
about 25 µs per round; the P5 reports do not say how many preads the code rounds issued.
On a zero-miss round the unconditional variant never dispatches the O_DIRECT pool. It still
hands the two panels to the CPU worker, publishes each completion to the CUDA callbacks and
checks completion after the forward. There is no extra CUDA stream synchronization on success.
The miss-gated revision tests whether avoiding that host handoff helps without losing overlap
on rounds that need to read from disk.

**Miss-gated revision.** Prose P5 ABBA compared `e11e1a8ed` with `8a13e867d` on the same
placement and 4 GiB tier, using 16 prose panels and the same prompt length and sampling setup.
The first block timed out during its last leg; it is excluded from the results. The full rerun
passed correctness on all four legs with identical non-speed reports.

| Batch | Baseline mean (tok/s) | Candidate mean (tok/s) | Change | Drift |
|---|---:|---:|---:|---:|
| B1 | 50.6359 | 50.6523 | +0.032% | 0.147% |
| B4 | 83.8086 | 83.9425 | +0.160% | 0.415% |
| B8 | 112.6472 | 112.7638 | +0.104% | 0.286% |
| B12 | 135.7124 | 135.7465 | +0.025% | 1.364% |
| B16 | 164.7305 | 164.5575 | −0.105% | 0.178% |

No cell improved beyond drift. B16 was slower in both pairs, but its mean was within drift.
**Do not merge.** The failed prose gate stopped the revised code P5 and served C12 checks.
Both GPU locks and the build lock were held for 787 s in the incomplete block and 790 s in the
full block (1,577 s for the revision; 2,046 s including the original code ABBA).

**S16a, R9700 import/group fusion (2026-12-04, held for the pair).** S14d and S12a ROCprof decode
traces put the import→group and group→gate/up gaps at 6.08–6.16 µs (cell medians) on the
serialized helper queue. The CUDA acquire traces showed only partial exposure behind local
work. The candidate groups routes in the mapped import leader while the other workgroups
copy activation codes. It preserves expert buckets, item sizing, the separate gate/up and down
kernels, and slot-order merge. This avoids S13b's shared compute workgroup and K4's single-column
restriction. Neither the trace gap nor the isolated Op gain measures whole-round savings.

On one R9700 (`gfx1201`, ROCm core-10.0), the S13b routed bench compared separate import/group
against fused import/group on the same already-published host-mapped packets. It rotated eight
Zipf-like routes in 48-call HIP graphs without a profiler. The 5090, R9700 and build locks covered
both ownership sweeps. Partial bytes and response words matched for full, shortened and Skip
packets in all 24 cells. Each cell below is percent change in µs/call from the mean of the two
baseline medians to the mean of the two candidate medians. `*` marks a pass: the slowest candidate
was faster than the fastest baseline by more than the larger within-arm spread.

| Codec pair (same codec in both projections) | Ownership | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|---:|
| IQ1_M | 30% | −7.94%* | −2.73% | −1.49% | −0.78%* |
| IQ2_XXS | 30% | −6.05%* | −3.00% | −1.26%* | −0.44% |
| IQ2_XS | 30% | −7.27%* | −2.72% | −0.38% | −1.13%* |
| IQ1_M | 57% | −4.02%* | −2.21% | −0.12% | −0.84% |
| IQ2_XXS | 57% | −4.68%* | −1.10% | −0.85%* | −0.66% |
| IQ2_XS | 57% | −3.68%* | −1.38% | −0.74%* | −0.75%* |

The initial five-sample comparison established a gain in only 12/24 cells. The Op is a
slowdown screen, not the merge gate. The repeat took 20 samples per leg in four alternating
ABBA/BAAB blocks per cell. An effect cleared the screen's drift test when both legs beat both
opposing legs by more than the larger within-arm spread in at least three blocks. Exactness
passed again. Median block-mean latency fell 3.69–8.57% at B1 and 0.21–3.12% at B4–B12. Gains
cleared drift in 23/24 cells; only 57%-owned IQ1_M B12 (−0.21%) stayed unresolved. No cell
showed a replicated slowdown beyond drift. The HIP FP64 IQ test and CUDA/HIP split and IQ
geometry mailbox tests passed (3/3).

Single-helper P5 ABBA used static placement on the RTX 5090 + R9700, p-less 1.5, and 128
teacher-forced rounds. Cells report mean baseline → candidate aggregate decode tok/s; `*`
means both candidate legs exceeded both baseline legs by more than the larger within-arm spread.

| Panel | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|
| Code | 115.890 → 116.914 (+0.88%)* | 289.299 → 290.857 (+0.54%)* | 410.808 → 413.119 (+0.56%)* | 487.264 → 489.505 (+0.46%)* |
| Prose | 50.641 → 50.693 (+0.10%) | 84.329 → 83.774 (−0.66%) | 113.346 → 113.390 (+0.04%) | 137.798 → 137.986 (+0.14%) |

All eight P5 runs passed parity with identical non-speed reports within each panel. All code
cells cleared drift, but none of the prose cells did. Prose B4's mean fell 0.66%, within the
1.61% within-candidate spread. **Hold for the pair; production keeps the separate grouping launch:** the
one-helper P5 did not establish a whole-decode win on both panels. Physical-pair P5 remains unmeasured; 30% ownership
on one GPU is not a pair result. The candidate and S13e pair port built with HIP and `-Werror`;
the three affected host tests and pair mailbox CPU test passed. Locked GPU time, excluding lock
waits: 17 s initial Op, 120 s repeat, 100 s focused tests, 308 s code P5 and 500 s prose P5
(17 min 25 s total).

**S16b, captured index hoist (2026-12-04, held for the pair).** Compared `8dbcc40f7` with the
`93e364ab2` schedule on RTX 5090 + one static R9700, holding both GPU locks and the build lock
per step. Code graph-node traces had 544 complete rounds per arm at T=1 and 32 at T=12.
The index branch still finished after `q_b` at all eight index layers. Values below sum the
eight index layers per round; join readiness is the later of the index merge and `q_b` ends.

| T | Hoisted nodes overlapping `q_a\|kv` (µs/round, A → B) | `q_a\|kv` duration (µs/round, A → B) | `q_a\|kv` start to join readiness (µs/round, A → B) |
|---:|---:|---:|---:|
| 1 | 0 → 50.71 | 89.76 → 98.09 | 557.18 → 538.39 |
| 12 | 0 → 34.36 | 131.67 → 141.35 | 640.94 → 598.24 |

The trace demonstrates overlap and a shorter join span despite a slower `q_a|kv`; it is not
an end-to-end speed measurement. Every P5 run verified 120 dense programmatic edges at T=1
and T=12. For code and prose separately, all 1,905,070,080 dumped logit bytes per arm matched,
including verification columns. Both arms used the same P5 harness and options.

Untraced code P5 used 128 teacher-forced p-less 1.5 rounds per cell and static placement.
Rates and drift are aggregate tok/s; drift is the larger within-arm leg difference.

| Cell | A mean → B mean | Mean gain | Drift | Clears gate |
|---|---:|---:|---:|---|
| B1 | 115.8566 → 116.2614 | +0.4048 | 0.4813 | No |
| B4 | 288.7596 → 289.2016 | +0.4420 | 0.4604 | No |
| B8 | 408.0694 → 408.5457 | +0.4764 | 0.4453 | Yes |
| B12 | 482.6080 → 483.3710 | +0.7630 | 0.5210 | Yes |
| B16 | 576.1144 → 576.6138 | +0.4994 | 0.4585 | Yes |

Both paired legs improved in every initial code cell, but B1 and B4 did not clear drift.
The follow-up ran two more code ABBAs under one set of locks (ABBAABBA) and one prose ABBA
under its own locks, with the same harness, placement and timing method. The eight-leg gate
required all four paired differences to be positive and their mean to exceed the mean of the
two four-leg drift bounds; the initial code ABBA was not pooled. The prose gate was unchanged.
All timed legs again passed P5, with identical non-speed reports within each panel and 120
dense programmatic edges at T=1 and T=12.

| Cell | Code repeat A mean → B mean | Code gain / drift | Code gate | Prose A mean → B mean | Prose gain / drift | Prose gate |
|---|---:|---:|---|---:|---:|---|
| B1 | 115.9385 → 116.2309 | +0.2924 / 0.2051 | Pass | 50.6163 → 50.6479 | +0.0316 / 0.0589 | Fail |
| B4 | 288.5062 → 289.1071 | +0.6009 / 0.3700 | Pass | 83.9154 → 84.0254 | +0.1100 / 0.0751 | Pass |
| B8 | 407.6770 → 408.5889 | +0.9119 / 1.6165 | Fail | 112.3034 → 112.7839 | +0.4805 / 1.0876 | Fail |
| B12 | 482.9491 → 482.6524 | −0.2967 / 1.7621 | Fail | 136.7664 → 136.2943 | −0.4721 / 1.1126 | Fail |
| B16 | 576.0981 → 575.7147 | −0.3834 / 2.1732 | Fail | 164.7011 → 164.5724 | −0.1286 / 0.4197 | Fail |

Code B1 and B4 improved in all six paired comparisons across the initial and repeat blocks.
B1 passed both repeat blocks individually; B4 passed the eight-leg gate but was still inside
drift in the first repeat block (gain 0.5334 tok/s vs. 0.5842 drift). The wide code cells did
not replicate the initial ABBA gains, and only B4 cleared the prose gate. The negative mean
changes at B12 and B16 were within drift in both panels, not established regressions. Neither
panel cleared the every-cell gate: **do not merge on one helper; re-measure on the pair**.
Two-helper qualification was not run.
Locked GPU time: 29 min 52 s for the follow-up, 49 min 24 s total.

**S16c, shared-expert slice on the pair (2026-12-04, no-go).**

**What can move.** In `forward.cpp`, the FFN read fused into the attention mHC write produces
`ffn_input_i8`; the primary shared `linear_pair`, the primary IQ Op, and the helper publish
all consume it. `iq_expert_partition` just gathers the same 5,120 int8 codes and 160 FP32
scales per included column; it does not requantize. The router consumes the companion BF16
view, not the helper input. A shared intermediate row is independent through
`SiLU(min(gate, 10)) * clamp(up, −10, 10)` and its 32-row A8 group. Take gate/up output rows
and the matching input columns of down in 256-row Q5_K super-block increments, so both the
stored weights and every A8 group remain intact. The Op returns a 5,120-element FP32 down
partial; no change to the model formula or weight values is required.

**No extra bytes is conditional.** Decode/verify publish compacts independently for each
helper, and a helper with zero columns gets SKIP. An ordinary compact packet need not contain
all the shared expert's inputs. For an initial byte-neutral design, assign distinct hot and
cold bands and activate each band's offload only if the corresponding packet already has
all `T` columns; otherwise compute that band on the primary. Use the existing device-local
compact count (`N == T`) as the predicate on both sides, not a host decision, new wire word,
or a race against the response. Put the optional hot prefix and cold suffix at opposite ends of the intermediate so the
primary still projects a single contiguous range. A partial
packet could in principle offload just its existing columns, but the primary must still read
the band's weights for the missing columns. That saves no whole-band read, which is the point
of the lever; do not trade it for masked column compute, extra input copies or a shared-only
packet. Extending a compact packet would also add 5,808 B request and 10,240 B return per added
column on that helper, before protocol overhead. Prefill, DSpark drafting, owner masks, IQ
movement and SKIP stay unchanged. Keep the primary's full weights for fallback and prefill.

**Sum and qualification.** On the baseline, the helper reduces weighted routed contributions
in FP32 and rounds once to BF16 (`down_merge` in `iq_clamped_experts_helper.hip`). The primary
adds its FP32 routed and shared results, widens and adds the present BF16 returns in FP32
(hot then cold on the pair, absent terms omitted), then does the mHC write in FP32. This is not
an FFN-output BF16 cast. The candidate rounds each helper's `IQ + shared band` to BF16, not
`BF16(IQ) + BF16(band)`. The primary uses its residual band, so splitting changes FP32
association and the operands to the BF16 quantizers. Greedy output can change; do not demand
bit identity across these routes.

Use an independent FP64 MoE oracle from the represented A8 input (`code × scale`), exact
registered IQ and Q5_K values, and the original FP32 routing weights. Evaluate the full
clamped SwiGLU and down sum; also evaluate the A8 profile by quantizing each 32-row hidden
block independently, then applying the declared BF16 export and FP32 join boundaries for the
tested placement. Check the dense gate/up and down dots independently with the S8 cancellation-
aware absolute bound (`(2K/32 + 16) × 2^-24 × Σ |affine terms| |a|` for the matching FP32
profile); for down, use the represented hidden codes/scales and separately check the hidden
codec, including one-code ambiguity only at a quantizer boundary. Compare each merged helper
partial against its A8 FP64 reference before transport (the existing IQ profile allowance is
`2e-3` normwise, with `2e-3 × max |ref|` per element, plus the dense dot bounds); check exact
BF16 RNE from the actual FP32 partial, and exact widen/add in the fixed order from these
partials. Do not bound cancellation by the magnitude of the final joined value: at the model
boundary compare against the §6 gates, and at the Op join sum the participating branch error
bounds and the BF16 rounding terms on each exported value. Cover all IQ codec pairs, both
banks, neither/one/both bands active, and the real `[2304,5120]` / `[5120,2304]` shapes and
T = 1/4/8/12/16 plus enabled verify widths. P5 still requires same-placement graph/eager bit
identity and sampling consistency, and compares changed routes by the route floor (mean KL
≤ 0.025, top-1 ≥ 0.95). Require the real-weight model gate separately from the speed gate.

**What the archived one-helper traces can measure.** For complete full-width CUDA graphs take
publish end → acquire entry as the local window and the acquire kernel duration `A` as the
join proxy. A short acquire (`A ≤ 10 µs`) is a *possible* primary-late layer, not proof: it
includes SKIP and ready responses, and the Nsight kernel duration includes payload copy. The
amount of positive primary slack is unobservable in those archives: acquire cannot report how
early a ready packet arrived, and the separate HIP runs use different rounds and clocks. Use
`max(A − 10 µs, 0)` only as a screened measure of exposed helper-side time. S12b device stamps
exclude the copy, but only layer means survive and their HIP busy interval ends at the next
import, not at response visibility. Do not subtract those means to invent a signed slack or
interpret a short layer mean as a per-round count.

| Panel / width | S14d complete rounds | S14d short layers/round at 10 µs (8–15 µs sensitivity) | S14d local / screened acquire (ms/round) | S12b layers with mean wait ≤ 10 µs / screened sum of means (ms) |
|---|---:|---:|---:|---:|
| Code C1 | 245 | 25.22 (20.47–28.35) | 2.704 / 0.305 | 24 / 0.102 |
| Code C4 | — | — | — | 3 / 1.567 |
| Code C8 | 234 | 8.25 (7.99–9.06) | 7.615 / 3.190 | 1 / 2.979 |
| Code C12 | 219 | 6.81 (6.64–7.45) | 9.431 / 4.711 | 1 / 4.303 |
| Prose C1 | 217 | 13.88 (10.48–17.20) | 3.313 / 0.788 | 1 / 0.715 |
| Prose C4 | — | — | — | — |
| Prose C8 | 202 | 6.05 (5.99–6.27) | 8.237 / 8.517 | 0 / 7.698 |
| Prose C12 | 184 | 8.11 (8.04–8.41) | 12.089 / 10.075 | — |

Layer detail matters: at code C8, zero-based layer 25 has 87% short acquires and 3.5 µs
screened helper exposure on average; layer 38 has 7% and 194.8 µs. At late prose C8 the same
layers have 29% / 152.6 µs and 11% / 327.3 µs. The separate S14d helper IQ spans at those
layers are 136.7 / 340.9 µs on code and 370.4 / 468.3 µs on prose; these include gaps within
the IQ chain, not the request/response delays. S12a adaptive repeats the general result:
short layers/round at C1/C8 are 28.0/7.6 code and 12.4/5.1 prose. S11j static gives 26.3/22.2
and 31.0/36.6, respectively, but local windows grow to 16.41 ms at code C8 and 56.71 ms at
prose C8 with the mapped tail: that is not headroom on a tail-free pair. No requested archive
contains a prose C4 branch trace. S14d predates S15c; its raw shared chain is 0.91 ms at C1
(0.93/1.13 at C8/C12 including the quantizer), not all removable by shaving bytes. Use the
pair model's 0.68 ms at C1 as the proportional saving budget and test the larger budget as a
sensitivity, not as a measured post-PDL saving.

**Pair replay, not a speed measurement.** Reuse §4.5/S10's ranked time-balanced placement
and its per-layer cost on actual distinct route sets and exact per-helper compact coverage.
Replay the S7c code and prose route dumps (four 300-token generations each, disjoint groups
within sequences; C1/C4/C8/C12 have 1,200/300/148/100 groups per panel). These are one-helper
generated routes, not a measured pair trajectory and not a proxy for settled S12o `PairBalance`.
The nominal static split is 16.795/16.446/32.796 GB (primary/hot/cold); reserve the maximum
priced 768-row band on each helper and solve again: 16.799/16.768/32.469 GB. The cold bank was
already full to within 3.8 MB, so capacity is not free even though aggregate pair VRAM has
slack. The second bank absorbs the pinned tail; it does not imply the primary's resident bank
shrinks by a fixed amount, nor that prose follows the code prior. For each layer use
`P = 17 µs + local_IQ_bytes/1.2 TB/s + envelopes/26 GB/s` and `H`, `C` from their own
IQ bytes at 450 GB/s, 30 µs on Work, and the respective 26 / 6.5 GB/s link. With eligible
slice fractions `f_h,f_c`, compute the signed saving from
`max(P,H,C) − max(P − 17(f_h+f_c), H + cost_h, C + cost_c)`; sum within each round, then
average. Layer maxima cannot be replaced by a maximum of round totals.

| Panel / width | Layers/round with `P > max(H,C)` | Sum of positive primary margins (µs/round) | Full-packet layers/round, hot / cold | Free HIP compute ceiling, up to 768 rows/side (µs/round) | Both 256 rows, net (µs/round) |
|---|---:|---:|---:|---:|---:|
| Code C1 | 12.60 | 234.8 | 31.46 / 21.18 | 26.2 | −192.8 |
| Code C4 | 9.36 | 213.6 | 18.53 / 5.78 | 5.6 | −114.2 |
| Code C8 | 6.93 | 188.0 | 10.82 / 1.57 | 1.0 | −65.2 |
| Code C12 | 4.98 | 148.4 | 7.05 / 0.52 | 0.2 | −41.7 |
| Prose C1 | 0.25 | 1.9 | 27.99 / 39.05 | 0.5 | −239.6 |
| Prose C4 | 0.02 | 0.2 | 15.30 / 37.19 | <0.1 | −232.0 |
| Prose C8 | 0 | 0 | 9.32 / 35.58 | 0 | −221.4 |
| Prose C12 | 0 | 0 | 6.29 / 34.31 | 0 | −213.3 |

The positive margin is before checking packet eligibility; on code C1 much of it occurs when
neither bank is eligible. The free-compute ceiling clips the margin by eligible primary work.
Even with 640 GB/s slice reads, 15 µs exchange, and 23 µs primary work per layer, the prose
free-compute ceiling is only 9.6/0.3/0/0 µs/round; the both-256 arm still loses
163/163/155/150 µs. Randomizing positions within each sequence does not change the decision.
The best layer/width table on the replay itself takes the best worse-panel mean over
`{0,256,512,768}²`, with 0/3/6 µs of extra HIP cost per active side on top of its reads.
No layer/width buys a positive worse-panel mean even at zero extra cost, allowing one side
alone or requiring both sides in the table. Reserve-only placement movement is not a slice
win: depending on panel and width it changes modelled MoE time by +1 to +45 µs on code and
−7 to −73 µs on prose. Modelled negative gains are not measurements.

**Cost and implementation if pair traces overturn the pricing.** The 40 target layers all use
Q5_K; 176 bytes per 256 weights gives 973,209,600 bytes for shared gate/up/down. A band costs
108.1 / 216.3 / 324.4 MB per helper at 256/512/768 rows (twice that at equal bands on both),
plus per-call scratch and small descriptors; at 256 rows it reads 2.70 MB per participating
layer and helper. This costs at least 4.22 µs at the 640 GB/s nameplate and 6.01 µs at the
IQ model's 450 GB/s before fixed work, versus only 1.89 µs of primary credit per band. Treat
450 GB/s as a proxy, not a Q5_K HIP result. There is no production HIP Q5_K or W8G32_F16S
I8G32 projection in `src/ops/r9700`; M0's Q5_K prototype is CUDA. The helper source's `W8`
is an IQ wave/column path, not support for the W8 weight codec. The three DSpark shared stages
are W8G32_F16S (112.8 MB full across all three, 12.53 MB for a 256-row slice); they use their
own input and are not carried in the target's helper packets. Do not add a W8 path or offload
DSpark drafting for this lever.

A credible Q5_K path would need gfx1201 SIMT dot4 at T=1 and packed int8 WMMA for wider T,
with an affine minimum correction from the group code sum (not sent on the wire), and a
fused clamp/group quantizer. Pack the disjoint gate/up rows and down K-blocks at startup,
charge helper memory before sizing IQ banks, and preserve the no-tail inventory. Reuse the
existing helper IQ gate/up phase for the shared tiles; make shared down an additional
unweighted FP32 contributor to the existing response reduction with a checked publication
order. No second response or extra BF16 boundary. A separate chain adds two dependencies
before the same response; the observed ~6 µs HIP edge alone is comparable to the 256-row
read cost, so it is not the path to qualify. The CUDA primary must actually skip the assigned
range in gate/up and down when eligible (retune split-K and keep the S15c prologue on applicable
routes), not just mask its output. These are changes to two dense device paths, the IQ response
reduction and target placement/graph construction, not a mailbox flag alone. Budget separate
Op oracle and sanitizer work on that path if admitted.

**Policy and kill test.** A startup-frozen table by layer and executed packed width would give
hot/cold rows and use the same per-side rule; no panel detector, completion race, round-to-round
split change, or one-helper dispatch. Select zero for unmeasured widths (including packed
verification widths), non-pair runs and prefill. The current recommendation is zero for
**every** width. After pair topology and S12o settle, trace code and prose C1 first. Obtain
matching per-layer primary branch end, both ready times or conservative bounds, and both
compact counts. A zero-cost ceiling below observed drift kills the lever, regardless of
HIP cost. Only if both panels exhibit enough *coincident* positive slack and coverage after
charging the read floors should C4/C8/C12/C16 be traced for a table. Trace evidence can reject
or justify a prototype; it cannot qualify it. A future merge needs a locked paired ABBA with
measured gains beyond drift in every tested cell and no slower cell on the actual pair.

**Round-4 targets (2026-12-04, Fable review of S17b).** A Fable review of the
[S17b](#s17b-whole-decode-attribution-static-one-helper-2026-12-04) whole-decode
attribution ranked these levers. The gains are the review's estimates, not measurements;
each must pass its own gate.

1. **S16a on the pair.** Pair P5, prose B8/B12 first.
2. **S15e fused route select on the pair.**
3. **Sparse-MQA independent tiles, gated to T 6–8 and 14 (S18a, regated; GPU re-qualification pending).** Estimate 0.09 ms at B4
   and 0.13 ms at B8.
4. **mHC coefficient path at T 13–16 (S18b, building).** Estimate 0.2–0.45 ms at C16.
5. **Excess on the R9700 gate/up → down edge (S18d probe).** About 4 µs per layer, 0.16 ms
   per round.
6. **S16b index hoist, re-measured on the pair.**
7. **`output_a` I8G32 quantizer fusion at T 9–16 (S18c).** Estimate 0.08–0.12 ms at C12/C16.
8. **Cold-link packet cost on the pair.** About 1.2 ms per round at C12 prose if full cold
   packets dominate. Measure before designing.

Pair re-measure order, after S12j and the S13e baseline: S15e (carrying S15b), S16a, S13d,
S16b. Take per-layer acquire traces for both helpers first.

The review flagged these limits of the S17b attribution:
- Overlapping nodes are charged to the earliest node, so the charges are not budgets.
- The net mapped-tail estimate is understated at wide widths, because layer 17 was excluded.
- Wide prose estimates rest on code references.
- Tracing overhead is uncorrected: the code C1 graph-launch control was 5% faster
  (10.98 → 10.43 ms/round).
- Sparse MQA is never separated from attention. It costs 12.0/23.5/30.3/35.6 µs per call at
  C1/C8/C12/C16, 0.48–1.43 ms per round.

**Night window 2026-12-04, outcome.**

Dropped:
- S15d Engram read-ahead (`deepseek-s15d`), including the miss-gated revision.
- S16c shared-expert slice on the pair: no-go at current pricing; revisit only if pair traces
  show coincident primary slack.

Held:
- S16a R9700 import/group fusion (`deepseek-s16a`, `d95ec54bc`), for the pair: code
  +0.46–0.88% beyond drift at every B, prose within drift.
- S16b captured index hoist (`deepseek-s16b`, `93e364ab2`): code B1/B4 beyond drift, wider
  code and prose within drift. Re-measure on the pair.

Inconclusive:
- S17a hugetlb mailbox probe (§8.2): keep the production `cudaHostAlloc` backing and the
  operator mitigation.

Measured:
- S17b whole-decode attribution, static one-helper, C1–C16
  ([§8.2](#s17b-whole-decode-attribution-static-one-helper-2026-12-04)).


**S18d, R9700 gate/up → down edge (2026-12-04, probe only, no change).** A Fable review of the
S17b profile attributed about 4 µs per layer (0.16 ms per round) of excess to this edge: S12g
traced 0.41 ms per round against 0.25 ms for the other helper edges. Without a profiler, that
excess does not exist.

The probe used one R9700 (`gfx1201`, ROCm core-10.0) and the S13b routed chain: 48 calls in one
HIP graph, eight rotating Zipf-like route sets, cold random records and the same codec in both
projections. A probe-only copy of the Op added one `wall_clock64()` stamp (100 MHz) at workgroup
entry and one at exit, after a barrier, in each of the three kernels. An edge is the time from the
last workgroup exit of one kernel to the first workgroup entry of the next. The table gives medians
over 47 calls × 7 repeats. Stamping changed chain latency by at most 1.0%. A second variant
replaced down with an empty kernel of the same grid and block (80 × S workgroups of 384 threads).

| Edge, median µs | 30% ownership, T 1/4/8/12 | 57% ownership, T 1/4/8/12 |
|---|---|---|
| group → gate/up | 2.1–2.2 / 2.4–4.5 / 2.5–4.4 / 2.5–4.2 | 2.1–2.2 / 4.4 / 4.2–4.4 / 2.6–4.2 |
| gate/up → down | 2.2 / 2.2–2.5 / 2.6 / 2.6 | 2.2 / 2.5–6.5 / 2.6 / 2.6–2.7 |
| down → next group | 2.1–2.2 / 2.2–2.6 / 2.5 / 2.6 | 2.1–2.2 / 2.5–2.6 / 2.6 / 2.6–2.7 |

Ranges span the three codecs. The one 6.5 µs median (IQ2_XXS, 57%, T = 4) is an outlier: the
other two codecs measured 2.5 µs at that cell. Across all 24 cells, the mean gate/up → down
edge was 2.63 µs with the real down kernel and 2.63 µs with the empty one. The edge has no
down-specific launch cost. The down kernels use no private segment. Their kernarg segment
matches gate/up's (416 bytes), and their LDS (5–35 KiB at caps ≤ 8) is below gate/up's. The
group → gate/up edge is bimodal at about 2.2 or 4.4 µs.

The same binary under `rocprofv3 --kernel-trace` (IQ2_XXS, 57%, T = 12) reproduced the S13b
figures: dispatch timestamps gave group → gate/up 6.28 µs and gate/up → down 10.76 µs, with
down → group also 10.76 µs. The in-kernel stamps in that profiled run gave 7.4, 11.9 and
11.8 µs. Chain latency rose from 534.9 to 622.9 µs per call. The profiler adds per-dispatch
work, and it adds more after the two wide kernels than after the one-workgroup group kernel.
The traced edge differences are profiler overhead, not decode cost.

Consequences:
- Unprofiled, the three IQ edges cost about 2.2–2.7 µs each, roughly 7.5 µs per layer. Over the
  40 layers, that is about 0.3 ms per round, not the traced 0.91 ms. Gate/up → down has
  no excess to remove, so no change was made.
- Other edge-removal estimates based on traced helper gaps are 2–2.5 times too high. These
  include the 6.2 µs per layer behind round-3 item 4 and S16a.
- At most about 2 µs per layer remains in the occasional 4.4 µs group → gate/up mode.

Probe sources and logs are in `out/tmp-s18d/` of the `deepseek-s18d` worktree and are not
committed. Locked GPU time was 26 s, including one failed profiler start, plus waits.

**S16a, R9700 import/group fusion (2026-12-04, not landed).** S14d and S12a ROCprof decode
traces put the import→group and group→gate/up gaps at 6.08–6.16 µs (cell medians) on the
serialized helper queue. The CUDA acquire traces showed only partial exposure behind local
work. The candidate groups routes in the mapped import leader while the other workgroups
copy activation codes. It preserves expert buckets, item sizing, the separate gate/up and down
kernels, and slot-order merge. This avoids S13b's shared compute workgroup and K4's single-column
restriction. Neither the trace gap nor the isolated Op gain measures whole-round savings.

On one R9700 (`gfx1201`, ROCm core-10.0), the S13b routed bench compared separate import/group
against fused import/group on the same already-published host-mapped packets. It rotated eight
Zipf-like routes in 48-call HIP graphs without a profiler. The 5090, R9700 and build locks covered
both ownership sweeps. Partial bytes and response words matched for full, shortened and Skip
packets in all 24 cells. Each cell below is percent change in µs/call from the mean of the two
baseline medians to the mean of the two candidate medians. `*` marks a pass: the slowest candidate
was faster than the fastest baseline by more than the larger within-arm spread.

| Codec pair (same codec in both projections) | Ownership | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|---:|
| IQ1_M | 30% | −7.94%* | −2.73% | −1.49% | −0.78%* |
| IQ2_XXS | 30% | −6.05%* | −3.00% | −1.26%* | −0.44% |
| IQ2_XS | 30% | −7.27%* | −2.72% | −0.38% | −1.13%* |
| IQ1_M | 57% | −4.02%* | −2.21% | −0.12% | −0.84% |
| IQ2_XXS | 57% | −4.68%* | −1.10% | −0.85%* | −0.66% |
| IQ2_XS | 57% | −3.68%* | −1.38% | −0.74%* | −0.75%* |

The initial five-sample comparison established a gain in only 12/24 cells. The Op is a
slowdown screen, not the merge gate. The repeat took 20 samples per leg in four alternating
ABBA/BAAB blocks per cell. An effect cleared the screen's drift test when both legs beat both
opposing legs by more than the larger within-arm spread in at least three blocks. Exactness
passed again. Median block-mean latency fell 3.69–8.57% at B1 and 0.21–3.12% at B4–B12. Gains
cleared drift in 23/24 cells; only 57%-owned IQ1_M B12 (−0.21%) stayed unresolved. No cell
showed a replicated slowdown beyond drift. The HIP FP64 IQ test and CUDA/HIP split and IQ
geometry mailbox tests passed (3/3).

Single-helper P5 ABBA used static placement on the RTX 5090 + R9700, p-less 1.5, and 128
teacher-forced rounds. Cells report mean baseline → candidate aggregate decode tok/s; `*`
means both candidate legs exceeded both baseline legs by more than the larger within-arm spread.

| Panel | B1 | B4 | B8 | B12 |
|---|---:|---:|---:|---:|
| Code | 115.890 → 116.914 (+0.88%)* | 289.299 → 290.857 (+0.54%)* | 410.808 → 413.119 (+0.56%)* | 487.264 → 489.505 (+0.46%)* |
| Prose | 50.641 → 50.693 (+0.10%) | 84.329 → 83.774 (−0.66%) | 113.346 → 113.390 (+0.04%) | 137.798 → 137.986 (+0.14%) |

All eight P5 runs passed parity with identical non-speed reports within each panel. All code
cells cleared drift, but none of the prose cells did. Prose B4's mean fell 0.66%, within the
1.61% within-candidate spread. **Keep the separate grouping launch:** the isolated gain did not
establish a whole-decode win on both panels. Physical-pair P5 remains unmeasured; 30% ownership
on one GPU is not a pair result. The candidate and S13e pair port built with HIP and `-Werror`;
the three affected host tests and pair mailbox CPU test passed. Locked GPU time, excluding lock
waits: 17 s initial Op, 120 s repeat, 100 s focused tests, 308 s code P5 and 500 s prose P5
(17 min 25 s total).

**Round-5 targets (2026-12-05, CPU-only analysis).** Inputs: the S17b exports
(`deepseek-s17b`, `052fbf612`, `out/tmp-s17b/`, including per-kernel sums from the node-trace
SQLite files), §7, S10a, S12j/S12k, S13b, S13d, S14b, S16c, S11d and the S18a–S18d branch
records. The target is the final topology: the RTX 5090 keeps its fixed slots, the hot (Gen5 x8)
and cold (Gen4 x4, chipset) R9700s own the rest, no host tail, C1–C16 (C20 considered), p-less
1.5. No GPU ran. Gains are estimates to be confirmed by each kill test.

*Pair budget.* The topology-independent 5090 path (dense, shared expert, mHC, attention/index/
state, router and control, head, Engram, gaps) is about 6.4 / 7.3 / 8.6 ms per round at code
C1 / C8 / C16 in S17b. Within it, layer entry to publish (4.2 / 4.9 / 5.9 ms) is on the critical
path for every side. The MoE branch is the per-layer maximum of three sides. S17b's
short-mode resident local IQ (1.37 / 4.75 / 7.81 ms, code) approximates the 5090 side without
the tail. In the S16c pair replay, the 5090 is the slowest side on 12.6 / 6.9 / 5.0 code layers per
round at C1 / C8 / C12 (positive margins 0.23 / 0.19 / 0.15 ms) and almost never on prose; the
helpers dominate the rest. Scaling the one-helper S17b helper spans to the S10a banks instead
puts code C8 within about 10% across all three sides. Either way, a speedup on one side pays
only on layers where that side is critical, unless S12j/S12o dispatch rebalances the work. On the
pair, credit 30–60% of a side's saving at code C8–C16 and less at C1. The S12k pair model gives
17.5 / 20.9 ms per round at code C12 / C16. Below, percentages use about 8.5 / 16 / 22 ms per round at
C1 / C8 / C16 (code; prose rounds are longer).

*Headroom.* The large dense projections are at 85–95% of the sustained read roof. The remaining
pre-publish latency is a tail of items at or under 0.6 ms per round, most of them already queued
(S15b/S15e, S16b, S18a, S18c). Each MoE side runs at about 80% of its byte roof: 5090 routed IQ
at T = 12 is at 80–83% of 1,674.5 GB/s; the R9700 chain is at 493–508 GB/s against the measured
620 GB/s record roof. Without speculation, the kernel and schedule headroom left on the pair is
about **3–6% at C8–C16 and about 1% at C1**, mostly in per-column routed-expert work. The large
remaining levers are already queued structural items: DSpark priced on the pair (the one-helper
failure, lost 5090 slots spilling to the tail, cannot recur with about 23 GB of helper slack);
pair dispatch balance (S12j water-fill models −5% code and −18% prose MoE time, symmetric
interleaving −12% / −20%); and C20 for aggregate throughput.

*Ranked stages.* All four are new or changed relative to §8.2–§8.4. R5a, R5b and R5d keep bitwise
outputs.

1. **R5a: 5090 resident routed IQ, adjacent halves at 5–48-token decode calls (S11d K2,
   re-implemented; the candidate was not committed).**
   - *Cost attacked.* Resident local IQ is 1.37 / 4.75 / 7.81 ms per round at code C1 / C8 / C16
     (prose 1.13 / 4.61 / 7.74), the largest single 5090 cost at C8–C16 once the tail is gone. The
     change applies to IQ1_M and IQ2_XS jobs of up to four columns in calls of more than four
     tokens: gate/up in 23 of 40 layers and down in 32, about two thirds of the IQ bytes.
   - *Mechanism.* Each such sub-block now issues two masked K32 MMAs. The candidate maps a
     token's two K halves onto adjacent output columns of one MMA and combines them in int32:
     48% fewer MMAs, the same weight pass and the same FP32 chain. S11d measured the Op at
     T = 8 / 12 / 48 at −16.4% / −16.2% / −12.6% (IQ1_M) and −11.1% / −10.9% / −11.1% (IQ2_XS).
     At T = 12 it moved from 80.1% / 83.5% to 95.6% / 93.7% of the model-byte roof, and gate/up
     DRAM throughput from 70.4% / 74.4% to 80.1% / 82.7% (NCU). All 196 + 48 FP64 cases passed
     and every output byte matched.
   - *What is different.* S11d dropped the candidate at P5: helper-on B8 went 394.8–395.4 →
     389.4–391.5 tok/s and B12 464.1–468.5 → 460.1–461.1. Both tested placements read 8–41 GB of
     mapped host records through the same kernels. The pair has no mapped records. The stated
     hypothesis, to test first, is that the candidate's issue and register profile reduced
     outstanding PCIe reads on mapped jobs.
   - *kdev card (on paper: the classifier has no IQ qtype).*
     1. Public Op `iq_clamped_experts`, target routing, decode, total T 5–48. Per-expert gate|up
        is [4,608 × 5,120] and down [5,120 × 2,304]; records are 7.74–10.23 MB.
     2. Model bytes are the distinct records plus activations. AI is about 2 × (columns per job)
        / (0.22–0.28 B per weight), roughly 7–25 FLOP/B against an int8 ridge near 1,000:
        **DRAM**.
     3. The measured rate is 80–83% of 1,674.5 GB/s.
     4. Idea `profiled_overhead`, bottleneck `instruction`; the S11d NCU and MMA counts are the
        same-kernel evidence.
     5. Legal: `mma.sync` m16n8k32 s8, no shared-memory change. The candidate must keep the
        launch-bound CTAs per SM.
     6. It stays in the existing family.
     7. Public-Op ABBA first.
     8. If it loses, delete it.

     A proxy `kdev bound --idea profiled_overhead` at a DRAM Linear point returns ALLOW and
     refuses occupancy, tile_shape, software_pipeline and new_family. `profiled_new_family` is
     not admissible at 80% of roof (the limit is 60%). The 5090 down kernel did not improve under
     NCU in S11d. Its short K (three super-blocks per warp) is a separate NCU question: it admits
     a candidate only with same-kernel evidence below 60% of roof. Nothing is proposed for it here.
   - *Estimate.* Local IQ −5–8% from C5 up. Pair-realized: C1 0, C8 0.08–0.25 ms
     (0.5–1.5%), C16 0.12–0.4 ms (0.5–1.8%). If S12n/S12o shift mirrored work to the 5090, the
     upper bound is the full 0.25–0.4 / 0.4–0.6 ms. Prose gains are smaller at C8–C16, where the
     helpers bound it.
   - *Kill test (about 10 min, 5090 only).*
     1. Cold public-Op ABBA on resident records with real S7c route sets at T = 5 / 8 / 12 / 16 /
        20 / 48 (T = 4 is the unchanged control). Kill below −5% at T = 8–16, or on any slower
        cell.
     2. Repeat with 5% and 10% of records host-mapped. A loss only with mapped records confirms
        the stated mechanism and leaves pair P5 as the Engine gate. A gain there as well leaves
        the S11d P5 loss unexplained: stop.
   - *Risk.* Bitwise identical (exact int32 combine, unchanged FP32 order). Register growth could
     cost the T = 1-rate occupancy at T ≤ 4, which takes a different path.

2. **R5b: R9700 down projection, cross-item record prefetch.**
   - *Cost attacked.* Helper down is 0.60 / 3.15 / 5.05 ms per round (code C1 / C8 / C16) and
     0.73 / 4.45 / 7.29 (prose), against gate/up at 1.09 / 5.21 / 8.53 and 1.33 / 7.76 / 12.95 (S17b,
     one helper). S13b: at B12, IQ1_M down takes 18.6–19.8% more time per useful record byte than
     gate/up, and removing the merge and BF16 stores does not change that. IQ1_M is the down codec
     in 28 of 40 layers.
   - *Mechanism.* Down's K = 2,304 gives each of the three K-split waves only three super-blocks.
     Each item loads its first chunk at item start, then runs three LDS barriers and the merge.
     The eight slot workgroups loop about five items each at C16, so the first-chunk latency is
     exposed once per item. Gate/up amortizes it over ten super-blocks per wave. The candidate
     issues the next item's first chunk (and its activation rows) before the current item's
     partial reduction and merge. Bytes, K ranges and summation order are unchanged. This
     differs from S13b (launch fusion, epilogue), K4/K5 (grouping bypass, global A fragments)
     and S12g (gate/up waves).
   - *Estimate.* Closing half the IQ1_M gap takes down −5% and helper IQ busy about −2%. On the
     pair, which is helper-critical on most prose layers and roughly half of code layers at
     C8–C16: C1 ≤ 0.02 ms, C8 0.05–0.2 ms (0.3–1.2%), C16 0.1–0.3 ms (0.5–1.4%). Prose
     sits at the upper end.
   - *Kill test (about 5 min, one R9700; transfers as is).* Routed-chain bench
     (`bench/ops/r9700/iq_clamped_experts_helper_bench.hip`, `--mailbox-repeat`), ABBA at
     30% / 57% ownership, three codecs, B1 / B4 / B8 / B12 / B16, with the exact byte compare. Kill
     if down time per useful byte does not fall at least 4% at B8–B16, or if any cell is slower
     beyond drift.
   - *Risk.* Bitwise identical. VGPR pressure at the 10–12-wave down targets can spill: check
     the ISA.

3. **R5c: sparse MQA at T 9–20, 32 heads per CTA.**
   - *Cost attacked.* 23.5 / 30.3 / 35.6 µs per call at C8 / C12 / C16, which is 0.94 / 1.21 /
     1.43 ms per round. It is pre-publish, so it is critical on every topology. At C16 the grid
     is 128 CTAs (2 splits × 4 head groups × 16 columns; 216 registers and 89,344 B of shared
     memory, so one CTA per SM). Each CTA walks five 64-key chunks serially, and each of a
     column's four head-group CTAs re-decodes the same 640 key rows.
   - *Mechanism.* 32 heads per CTA with 32-key chunks keep shared memory near 74 KB. The O state
     overlays the dead query and key tiles. Key decode per column halves, and five splits fit
     in about 160 CTAs, so the serial chunk chain per CTA shortens.
   - *Estimate.* −20–35% per call: C1 0 (incumbent kept), C8 ≤ 0.1 ms (S18a already owns
     T ≤ 8), C12 0.2–0.4 ms, C16 0.3–0.5 ms (1.3–2.2%), more at C20.
   - *Feasibility risk.* The O accumulators double to about 64 registers per lane, against 216
     today.
   - *Kill test (about 5 min).* Cold public-Op ABBA (`ninfer_sparse_mqa_bench`, S18a setup,
     1,024 and 4,096 tokens) at T = 9 / 12 / 14 / 16 / 20. Kill below −15% at T ≥ 12, or on
     spills.
   - *Risk.* Not bitwise: chunk grouping of the online softmax and the split-merge
     association change. Use the FP64 oracle tolerance and the P5 route floor. Gate it by width.

4. **R5d: wide prearmed requests (S13d) for T 13–20, chipset helper first.**
   - *Cost attacked.* Pinned ready-to-stage on the x4 card is 11.7 / 13.6 / 15.3 / 17.8 / 20.9 µs
     at W1 / W4 / W8 / W12 / W16 (S14b). On the cold side that is up to 0.84 ms per round at C16.
     Prose sends full cold packets on about 34 of 40 layers at C12 (S16c replay), so a wide
     prearmed full-row layout costs no extra bytes there.
   - *Mechanism.* Publish the activation rows before routing and prefetch them on the helper,
     as S13d does for T ≤ 12. This hides the import behind the 5090 router, top-six, partition
     and publish chain (about 15–18 µs per layer). At W12 S13d saved 3.6 / 5.4 µs (min / median)
     per layer.
   - *Estimate.* 3–6 µs per exposed cold layer at W13–W20: C16 0.1–0.2 ms (0.5–1%),
     0 below C13. It is conditional on S13d passing on the pair.
   - *Kill test (under 1 min, the existing chipset R9700 has H2's link class).* The S13d
     ready-packet probe at W13 / W16 / W20, full packets. Kill if the median saving is under
     3 µs at W16. For code, where cold packets are partial, keep the compact layout per bank.
   - *Risk.* Bitwise identical (transport only), but it is mailbox code: no racecheck on
     cross-device mailbox paths. Use the S13d exact-byte and failure-handoff tests.

Not proposed:
- 5090 IQ occupancy, tile, persistent-down or split-K variants: kdev refuses them at a DRAM
  point without same-kernel evidence below 60% of roof.
- `q_a|kv` and shared Q5_K at 68–72% of roof: the S12h variants failed.
- L2 prefetch (S14c), Engram read-ahead (S15d), wide S8 tiles (S15a), the shared slice (S16c),
  the CPU relay (S14b) and compact mHC at T 13–16 (S18b, B16 −1.2%).
- Retained R9700 edge removals: S18d priced them at 2–2.5 times less than the traces.

Carry-overs for the next window:
- S18c prose P5.
- S18a with the gate restricted to T = 6–8 and 14.
- The pair queue above (S15e, S16a, S13d, S16b, S12o, S12n, DSpark).

*C12 → C16 scaling and C20.* P5 C12 → C16 cost 4.37 ms more per round on code (22.17 → 26.54)
and 4.70 ms on prose (37.39 → 42.09). That is 1.1–1.2 ms per added column, against an average
of 1.85 / 3.12 ms per token at B12, for +11.4% / +18.5% aggregate (served +10.8–12.2%, S12k and
S14a). In S17b's traced C12 → C16 code step (+2.80 ms per round):
- Local IQ added 2.43 ms and the R9700 IQ span 2.51 ms, in parallel.
- mHC added 0.47 ms, acquire 0.17 ms and attention 0.15 ms.
- Dense fell by 0.17 ms.

The 5090's non-MoE path is already amortized to about 0.54 ms per token at C16. Past C16,
aggregate throughput is limited by distinct routed-expert bytes on the critical side, which is
the helpers on the pair. Uniform-routing distinct experts per layer go 59.8 → 76.5 → 90.2 at
C12 / C16 / C20, so expert bytes per token fall only about 6% from C16 to C20. Expect roughly
+6–9% aggregate at C20 versus C16, at about 20% higher per-stream latency.

C20 first needs the S14a C16 ceilings raised (lanes, executor rows, 16 × 8-column mailbox,
DSpark tables) and every T ≤ 16 dispatch band re-checked at T 17–20: S8 decode, S18c fused
`output_a`, the sparse MQA splits and the mHC cluster path. Of the targets above, R5a and R5b
help most at C16–C20, because they act on per-column routed work that grows with width; R5c
adds about 0.4–0.6 ms at C20 on the pre-publish path.

**S21, prompt and turn caching (2026-12-05, phase 1 landed CPU-checked; phases 2–3 designed,
not implemented).** Branch `deepseek-s21` off `f3a5c13ae`; GPU gates prepared, not run
(production held both GPUs).

*Phase 1 (landed): VRAM retention, exact-prefix reuse at the current frontier, disposable forks.*
- Complete continuation state of a lane: the 40 SWA ring slices (5,406,720 B), the 3 ratio-2
  compressor pending pairs (12,288 B), the compressed-KV pages of `[0, position)` (890 B/token),
  the 3 DSpark ring slices (405,504 B), host position and Engram history (last 3 tokens), the
  EngineProgram ledger (prompt plus published tokens actually appended) and the DSpark p-less
  calibration. Penalty counts, sampling, the width policy and statistics are per request and reset.
  There are no pending DSpark features: committed columns project into the rings at commit.
- A request that allows prefix reuse keeps its lane at terminal resolution or cancellation (in or
  between rounds; a cancelled round appended its input, so the ledger then holds every published
  token), trimmed to `pages_for(position)`; a cancelled prefill closes. A prompt that extends the
  ledger by at least `Program::minimum_held_append()` tokens reopens the lane (`VramResident`,
  `AppendAtFrontier`). `cache_write: false` forks it (`Program::fork_lane`: slot, DSpark rings,
  `copy_paged_kv_allocation`) into another lane; where no fork can ever fit (one lane, or an
  explicit pool smaller than source plus fork) it plans cold. Release order: disposable, then LRU.
- The compressed-KV pool moved onto the core `PagedKVPool` (twelve storage-only U8 planes,
  `{row bytes × rows / 64, 64, 1, pages}`, viewed by the Ops as `{row bytes, rows, pages}`);
  DeepSeek's own page allocator is gone. This is also what lets the shared tiers carry its pages.
- Chunked execution, funded windows and live suspension stay off (completion reservation): S19's
  20 lanes would make the executor's 2^E victim ranking infeasible, and under `auto` retained plus
  active pages never exceed the pool.
- Checks: -Werror HIP build of everything; clang-tidy 22.1.8 on changed lines 0 diagnostics; CPU
  tests (cpu label, OpenAI/Anthropic schema, admission/kv-pressure/idle-lane/capacity, options)
  pass. Two Opus reviews: correctness found an infeasible-fork failure on small explicit pools
  (fixed: cold plan), a `score()` that released retained lanes before validating (fixed), dead
  code and doc wording (fixed); design review recommended the items below and removing needless
  stream syncs (done).

*Phase 1b (landed 2026-12-05): turn checkpoint.* The prefill step that completes a prompt of P
positions snapshots the fixed slot and DSpark rings as their state at P − 1 into a second slot
image (5.6 MB per lane on the device; 112 MB at 20 lanes, taken from the expert budget). The rings
at P already hold every row an append at P − 1 reads and that append rewrites slot P − 1 first;
the pending pairs are committed from column P − 2 (a one-column last sub-chunk keeps the lane's);
the append-only pool needs no page copy. A prompt that shares the previous prompt only up to its
last token (thinking turns whose reasoning the template drops, clients that drop
`reasoning_content`, re-rendered or regenerated replies) rewinds the retained lane there
(`RestoreTurnCheckpoint`), consumed or forked; the full frontier is preferred when it matches.
`Program::reopen_lane(lane, image, ...)` rewinds and re-reserves in one checked call, returning
the abandoned reply's pages beyond the new reservation. Engine test (run before the retention
case, so idle lanes compete with the checkpoint lane): after a 300-token reply (rings wrapped), a
regenerated prompt reserving less than the retained frontier and two prompts diverging at P − 1
at a sub-chunk boundary equal their cold requests bitwise. The tool-call gate gains `drop`
history legs (checkpoint-only reuse). Correctness review (Opus) verified rings, pending parity
cases, pool visibility, DSpark windows and the commit buffer; its findings were fixed: admission
tested a checkpoint plan against the live frontier (it ran cold whenever another lane was idle),
a rewound lane kept the dropped reply's pages, an unused checkpoint copy on forks, the rewind ran
before the fallible re-reservation, and a one-token prompt recorded a checkpoint at 0.

*Turn frontier (2026-12-22, replaces the P − 1 position).* Production showed that a client that
cancels a reply and drops it (pi) reused only the 1,471 system tokens of a 9,380-token prompt: the
prompt with another user message diverges at the assistant token, P − 2, one position before the
checkpoint. The checkpoint therefore moves to the prompt's turn frontier F
(`PreparedPrompt::turn_frontier`). Consecutive user messages and tool results merge into one user
turn, "\n\n" apart, and the tokenizer joins those line breaks to final punctuation or whitespace,
so F lies before the last word when that word can absorb them: `P − 3` after "." or a tool
result's closing tag. A word that reaches more than 127 tokens before P leaves F at the message's
end. The prefill ends an append at F and runs the rest as a full forward of at most 127 tokens,
which replaces the P − 1 compressor commit and makes a regenerated reply repeat the original's
forwards. Memory and entry formats are unchanged; each prompt pays one short forward (19 ms for six
tokens in the server's request log). A second checkpoint, for example the previous turn's, would
also serve an edited last message; it costs 5.8 MB of VRAM per lane and a third image in every RAM
and SSD entry, and is not implemented. RAM and SSD entries stored before the change keep their
P − 1 checkpoint and serve what they served.

*S20 interaction (decided by the coordinator).* `minimum_held_append()` stays 1 in both prefill
modes. In replay mode a held-lane append shorter than 128 tokens runs as a full-forward
continuation: the held lane's decoder rings are valid (decode or the replayed tail wrote them),
so this is the same arithmetic as multi-token decode after a replayed prefill. S20 implements
that side; S21 keeps the minimum at 1. A checkpoint taken at P − 1 inside a replayed tail holds
the tail's decoder rings; a restore followed by a short full-forward append is the same rule.

*Conflicts.* S19: text conflicts in AGENTS.md, README, cli.md, serving.md (lane and pool numbers
beside the new retention text); no code conflict. S20: AGENTS.md, README, serving.md and
`program.h` (both add Program members). deepseek-pair is not helper-only: its opt-in flex
mirrors lend free KV extents to the expert cache through its own `KvPageInventory` in
`state.{h,cpp}` and `program.cpp`, which conflicts with the `PagedKVPool` move. Resolution for
the merge stage (not merged here): replace `KvPageInventory` with the core pool's loan states, as
Flash-Next does: lowest-free allocation already leaves whole top extents free;
`PagedKVPool::withhold_pages(first, count)` lends a free extent to the mirrors and
`restore_pages` returns it before admission maps it (the reclaim callback of `take()` becomes
the pool owner's restore-before-materialize step); `State::reserve` restores withheld extents its
materialization needs. Retained lanes and turn checkpoints hold pages that are then not
lendable, so with flex mirrors on DeepSeek adopts Flash-Next's idle rule: `--kv-idle-timeout`
releases idle retained lanes (exempting the most recently idle) only while lendable extents are
fewer than flex demand plus `--kv-idle-headroom`; with mirrors off retention is unchanged.

*Next (ranked).*
1. Phase 1b, a generation-opener slot checkpoint (`RestoreTurnCheckpoint`): the global KV is
   append-only and rows past a frontier are invisible until rewritten, so restoring an earlier
   frontier needs only a 5.6 MB slot snapshot, no page copy. It turns thinking turns without
   tools (`drop_thinking` diverges at P − 1), clients that drop `reasoning_content`, re-render
   mismatches and regenerate into reply-sized prefills. Do it before the RAM tier: the tier entry
   must carry the image.
2. Record why reuse misses (longest common prefix against the retained frontier). Known risks:
   non-string DSML parameters re-dumped with different separators, parser-normalized whitespace,
   non-canonical BPE at temperature 1.5.
3. Phases 2–3 (not started; larger than one stage). The shared tiers are family-shaped well
   beyond their interfaces: `kv_ram_cache.cpp` and `kv_disk_cache.cpp` reference GDN state about
   130 times, ladders about 65, tail hidden state about 40 and Flash-Next's images about 45, and
   eight tests plus the 27B and Flash-Next real tests bind them. Work units, each a committed,
   behaviour-preserving step with the kv-tier unit tests and the Flash-Next/27B real tier tests
   (RAM/SSD bitwise restore) as its gate: (a) a neutral owner (`src/runtime/kv_tiers/`) for the
   entry container, index, LRU, pinned arena, spill worker and file format, leaving the family
   payload codecs in `qwen3_6`; (b) token-span `plan_match` and `prefix_hash_chain` with an
   optional resident identity; (c) target-neutral opaque continuation and checkpoint images
   (replacing `flash_next_state`/`flash_next_rewrite`); (d) a fingerprint over an opaque
   target-state descriptor; (e) DeepSeek's single continuation-image owner and its RAM tier;
   (f) its SSD tier; (g) Engine tests and the gate's (c)/(d) variants. Previous design notes:
   generalize, not copy, the shared tiers: `plan_match`/`prefix_hash_chain` over a
   token span, target-neutral opaque continuation images (rename `flash_next_state`), a disk
   fingerprint over an opaque target-state descriptor (layout version, slot bytes, DSpark,
   prefill mode, artifact identity), and a neutral owner outside `qwen3_6::detail`. One
   continuation image with one owner (calibration and ledger now in EngineProgram, Engram history
   in the Program). RAM tier opt-in, recommended 8 GiB (about 85 retained 100K conversations at
   about 95–101 MB each), never above 16 GiB beside the 41 GB pinned host tail; idle timeout 0
   (capture at eviction). SSD mainly survives production restarts. A RAM tier with chunked
   execution off is an executor combination never run before and needs Engine tests.
4. §4.6 exact truncation reuse stays post-v1; its cost is about 104K token-layer-forwards
   (127 × 820), not 2,600, and the recompute must not rewrite compressed rows or pending state.

*GPU gates (`out/tmp-s21/runbook.txt`, all via `gpu-step.sh`).* Engine suite with the helper
(retention: aligned continuation bitwise against the cold whole prompt, fork bitwise against its
consumed source, cancelled-frontier and agent-turn reuse; ~12–16 min) and without it (~15 min);
served multi-turn TTFT at 8K/32K/100K × 4 turns, cached against `--no-prefix-reuse` (public
CPython stdlib prompts; ~15–20 min); multi-turn tool-call gate, cold against retained, OpenAI and
Anthropic, p-less 1.5 C4 and greedy sequential (~50–65 min). Greedy turns after the first are
reported, not required identical to the cold leg: the retained turn's earlier output was appended
by decode rounds, the cold one re-prefills it. RAM and SSD variants wait for phases 2–3.

**S21b, shared host KV tiers generalized and DeepSeek RAM/SSD tiers (2026-12-05, units (a)–(g)
landed CPU-checked; GPU gates pending).** Branch `deepseek-s21b` off `7211a41d5`; no GPU run
(production held both GPUs).

*Landed, each a behaviour-preserving commit.*
- (b) `3dec4bab0`: tier lookups take a `PrefixQuery` (token span, target prefix hash chain,
  backend policy, optional exact identity comparison). Entries store the target identity as an
  opaque packed image (`PrefixIdentityImage`); the disk tier validates, hashes and compares stored
  images through the target's `PrefixIdentityCodec`, or as token ids alone without one (no
  identity object on disk). The Qwen3.6 family supplies an in-place packed comparison and its
  codec; the reuse readiness rule and checkpoint kinds moved with the tiers.
- (a) `b098302a0`: the RAM and SSD tiers (entry container, index, LRU, pinned arena, spill worker,
  file format) moved to `src/runtime/kv_tiers` (`ninfer::runtime::kv_tiers`, library
  `ninfer_kv_tiers` over core containers and zstd); `RewriteCheckpointKind` is the tiers' enum,
  aliased by the Qwen frontend. AGENTS.md lists the new owner.
- (c) `edf5db443`: Flash-Next's images are the neutral `continuation` / `rewrite_continuation`
  (enumerator values and layouts unchanged).
- (d) `9d130bf84`: the disk fingerprint keys on `continuation_bytes` plus an opaque target-state
  descriptor (`TargetStateDescriptor`); Flash-Next writes its n-gram identity and select budget as
  that descriptor, a target without one keeps eight zero bytes, so every existing FINGERPRINT file
  encodes and decodes to identical bytes (a mismatch would stop production at startup).
- The 27B's GDN, hidden and DFlash sections are still transported by the neutral tiers as core
  containers (`LinearAttentionStatePool`, `Tensor`, `CyclicKVCache`); splitting them into family
  codecs is a section-model change of the entry layouts that needs the GPU tier tests to qualify.

*Checks.* -Werror HIP build of everything after each unit; CPU tests (cpu label, runtime
mechanisms, frontends, admission/idle-lane/capacity/kv-pressure, OpenAI/Anthropic/Responses schema,
serve/CLI options) pass; clang-tidy 22.1.8 on changed lines 0 diagnostics (two TUs that include
the generated xgrammar header cannot be analyzed in the tidy container). Opus correctness review of
(a)–(d): no behaviour change for Flash-Next or 27B; its minor findings were fixed (restored identity
unpacked before lane state changes, include order, device-spill contract wording, ownership table).
GPU regression gate (mandatory before merge, ~35–47 min): `out/tmp-s21b/runbook.txt`.

*Landed (e)–(g).*
- Review fixes (follow-up commit): the target-neutral `kv_tiers::HostTiers` owns the RAM and SSD
  tiers, the pending disk ticket and the copy-hold fence, and registers captured entries for
  spilling (`store`); DeepSeek's EngineProgram forwards to it in one line each. Flash-Next keeps
  its own glue for now (its capture interleaves live-credit and extent bookkeeping between the
  store and the spill note); moving it onto `HostTiers` is a byte-identical refactor that needs
  the Flash-Next tier GPU tests and is left for the merge stage. Images are copied once per
  retention on the device stream; the restored position and Engram history length are checked
  against the plan; the Engram identity is the tier header's value-relevant members (format,
  version, codec, artifact binding, source table) as parsed by `EngramFeeder`, so a re-ranked hot
  section keeps the SSD tier. The SSD tier hashes the whole artifact at every start with it (as
  Flash-Next does); its startup cost is to be measured in the GPU step.
- `d70c139a6`: the RAM capture's room-making loop is the shared `kv_tiers::store_in_ram` (Flash-Next
  maps its outcomes unchanged); the disk tier rejects a RAM entry whose identity mode differs from
  its codec when the entry is noted for spilling (the identity-mode guard).
- `29c07b812`: `artifact::Reader::all_tensors_content_identity`, Flash-Next's fingerprint input
  unchanged.
- `0109c3882`: DeepSeek's tiers. A continuation image (`impl/engine/continuation_image.h`, layout
  version 1: 256-byte header with position, Engram history and the DSpark p-less calibration, then
  `Program::save_lane_image`'s slot and DSpark rings, 5.4 MB, 5.8 MB with DSpark) of the frontier
  and, as the TurnClosure rewrite continuation, of the turn checkpoint; lane-owned pinned images
  and fences exist only with the RAM tier. Ledger: retained tokens plus the unappended next input
  (0 when none), token-only identity, backend policy None, no tail logits, so a host plan needs one
  appended token. Capture at admission eviction, the score path's release and shutdown; disposable
  lanes and oversize entries are not stored; preserve-in-RAM of fork sources stays off. A restore
  opens an empty `Restored` lane with the plan's reservation; the tier copies the pages and the
  selected image (the frontier's, or the checkpoint's for `RestoreTurnCheckpoint`; the other one is
  never restored, since the request's completed prompt takes a new checkpoint), and the first
  prefill step loads it. Disk fingerprint: the artifact's tensor content, the pool geometry,
  `continuation_bytes`, and `continuation_state_descriptor` (layout version, lane image bytes,
  DSpark, calibration grid, the Engram tier's content identity; the 129.5 GB table is not hashed). Options:
  RAM opt-in, at most 16 GiB (8 GiB recommended), SSD requires RAM (the Engine's shared check),
  system-prompt entries and idle eviction rejected. Engine tests: `--kv-tiers`
  (`ninfer_deepseek_v4_1_flash_kv_tiers_real_test`). Docs and the AGENTS.md contract updated.
- Left out: S20's prefill mode is not in the target-state descriptor; the merge stage adds it when
  the S20 and S21b branches meet, so entries written under one prefill mode never restore under the
  other.

*Checks (e)–(g).* -Werror HIP build; CPU tests; clang-tidy on the changed lines; correctness and
design reviews (below). GPU gates (`out/tmp-s21b/runbook.txt`): the regression steps 1–4 (step 4 a
FINGERPRINT check of a directory the base build writes in the step), the DeepSeek tier and suite
Engine tests, and the tool-call gate's RAM (c) and SSD (d) legs.

**S24, agent robustness: generation recovery, prefill interruption, cancel revert (2026-12-06,
CPU-checked; GPU gates pending).** Branch `deepseek-s24` off `4a2c4c884` (S21b); no GPU run
(production held both GPUs).

*Landed.*
- `b611cc9f1` refactor: `GenerationRecoveryContext`/`GenerationRecoveryNotice` (the repeated-tool
  cycle proof and the feedback messages) moved from the Qwen3.6 frontend to
  `src/runtime/contract/generation_recovery.{h,cpp}`; Qwen keeps its prologues, suffix check and
  replay sampling. Behaviour unchanged for Flash-Next and the 27B.
- `a2cb131e4` generation recovery: the DeepSeek frontend attaches the context to text-only
  thinking chats and splices retries natively (the failed turn closed as an assistant turn with
  empty reasoning and content, the rejected DSML batch answered by `<tool_result>` feedback, or a
  system-turn notice, then the generation header); each splice equals the encoder's render of the
  conversation with those turns added (reasoning preserved). Output sessions report cycle-exit
  eligibility (never `</think>` 128822, EOS or a stop), support `ReasoningLimitAction::Retry` and
  carry the budget ledger into the retry. The EngineProgram arms the cycle exit for reasoning
  p-less rows (plain and DSpark rounds report `cycle_exclusions`), returns the retained prompt
  (`copy_reusable_prompt`) so a retry resumes at the turn checkpoint P-1 and prefills only the
  splice suffix, and funds the retries' service quanta.
- `be72fd90f` prefill interruption: `prefill_suspendable` is true while prefilling. Every prompt
  state is per lane and each 16,384-token step completes its device work (helper prefill round,
  mask exchange) before returning, so the executor's spare-lane rule applies unchanged.
- `3a08711e1` cancel revert: a cache-writing continuation (VRAM frontier or checkpoint, RAM/SSD
  restore) first copies its resumed state into the lane's turn-checkpoint image
  (`Program::checkpoint_position`, about 5.6 MB D2D); `revert_cancelled_prefill_lane` rewinds to it
  (`Program::retain_at_checkpoint`), trims the pages past it and retains the lane with the resumed
  tokens and next input (restores record the entry's next input). Trade-off: until the prompt
  completes, and after a revert, the lane's turn checkpoint is the resumed state, not the previous
  prompt's P-1, so a reverted frontier continuation loses the regenerate-reply reuse until the
  lane's next completed prompt (alternatives: a third slot image, +5.8 MB VRAM per lane, or a
  per-lane pinned host spill of the old checkpoint, exact at ~0.2 ms; kept as is because only a
  regenerate after a cancelled frontier continuation needs it).
- `2ef8820bf` docs: serving.md, concurrent-inference-architecture.md, AGENTS.md.
- Review fixes (`e74b9d027` and a re-review follow-up): a splice that rewinds its own VRAM lane to
  the turn checkpoint keeps it in its completing step
  (`Program::TurnCheckpoint::KeepExisting`, from `PreparedPrompt::recovery_splice`), so the
  client's next turn, which re-renders the original conversation, still resumes at P-1 instead of
  re-prefilling the whole context; without tools or preserved reasoning the splice rewrites the
  prefix's header token to the closed one, so it equals the encoder's drop-thinking render
  (tested for two attempts; a conversation ending with tool results keeps the reasoning-kept
  splice, since its native render would change the resident prefix); a retry resumed at a
  frontier, host entry or cold captures its own checkpoint; failed rows report no cycle
  exclusion; docs corrected.
- Outside chunked execution the shared executor re-funds the replacement's completion reservation.
  A longer retry prompt can require additional pages even after restoring an exact checkpoint.
  Scripted executor tests model page rounding and distinguish an unfunded replacement from an
  exhausted context.
- S20 replay (not merged here): interruption stays valid (replay buffers live inside the
  completing step; `replay_pending` is per lane); the merge must clear `replay_pending` in
  `retain_at_checkpoint`.
- FX1 (`fdfe442b2`): a trial `git merge-tree` of the stage head with FX1 yields the same five
  conflicts as the base alone (Flash-Next `engine_program.cpp`, Qwen `token_grammar.{h,cpp}`, the
  RAM/disk tier tests); S24 adds none, and its executor-facing hooks need no executor change.

*Checks.* -Werror HIP build of everything; cpu-labelled CTest and the DeepSeek
frontend/grammar/output-session and Qwen recovery-context tests pass; clang-tidy 22.1.8 on the
changed lines 0 diagnostics (the four xgrammar-header TUs cannot be analyzed in the tidy
container, as in S21b); format via the commit hook. Reviews (Opus, read-only): correctness found
no high-severity issue (no state/token divergence; four medium/low: checkpoint loss on revert,
drop-thinking splice, the Retry page limit, failed-row exclusions; all fixed or documented above);
design kept the ownership move, splice shape, revert design and unconditional suspension, and
asked for the kept retry checkpoint and the exact drop-thinking header (both done); the
re-review of the fix found no correctness bug and narrowed both (keep only on a VRAM checkpoint
rewind; no rewrite after tool results), done. GPU gates
(`out/tmp-s24/runbook.txt`, ~56-78 min; Engine tests use the `-dspark` artifact, since the base
artifact has no DSpark companion and the suites open DSpark Engines): device unit tests (the scripted-Program DeepSeek recovery
executor test: duplicate-call, repeated-reasoning and limit retries), `--prefill` (100K
interruption with TTFT and bitwise outputs; cancel revert at frontier and checkpoint, plain and
DSpark), the S21 suite, `--kv-tiers`, the 27B recovery KV test, and a served re-run of the S22 P8
smoke (seeds 8800/9800/10800; S22 had codegen 1/4 at 8800, three runs to 12,288 reasoning tokens).

**S25, cache, telemetry and operational parity (2026-12-06, landed CPU-checked; GPU gates
pending).** Branch `deepseek-s25` off `4a2c4c884` (S21b head); no GPU run (production held both
GPUs, GPU-STOP set).

*Landed.*
- `356fabe44` refactor: the speculation log moved to `src/runtime/speculation`
  (`ninfer_speculation_log`); a timing record may omit the transfer counters a target does not
  measure (Flash-Next's bytes unchanged). The route-profile writer takes the identity, the
  `[layers][experts]` shape and per-codec lookups from its caller. The analyzer accepts C16,
  timing records without transfers and any rectangular route matrix.
- `fef66a758`, `1c575919c` and the review-fix commit: DeepSeek parity.
  - System-prompt entries (`--kv-ram-system-prompts N`). The frontend gives the system-prefix
    frontier F (BOS, the system turn, tools and response format, before the first user token).
    With the RAM tier and a limit, a prefill that starts before F ends a step at F, so the cold
    prefill and a request restored at F run the same later sub-chunk and super-chunk boundaries
    and a hit is bitwise its cold run; the service-work projection counts that step. A cold
    request that may write the cache and reuse prefixes stores F when no entry holds it: the
    lane's pages `[0, F)` and one live continuation image (fresh DSpark calibration), no page
    copy, through the shared `HostTiers` (system entries never spilled to SSD, never consumed;
    LRU among themselves). A restore reports `system_prompt_cache_hit_tokens`.
  - DSpark logprobs: `Program::speculate` runs `ops::token_logprobs` on the verify logits of rows
    that ask (licensed tokens, eager, one small kernel and about 16 KB D2H); the Engine publishes
    them per token, so logprob lanes keep speculation on for their batch.
  - Telemetry: `--speculation-log` (requires DSpark) writes round records (top-1 of the DSpark
    16-candidate law per drafted column), a timing record per batch with the wall time of the
    Program transaction as `replay_ms` and no transfer counters, and request records;
    `--expert-route-profile` writes `[40][192]` snapshots with one `iq` codec. Misses are lookups
    of host-tail records, exact with static residency and attributed per movement epoch with
    adaptive residency. `route_counts.py --profile` compiles served snapshots into placement
    counts (dumps and profiles are not mixed: they count different rounds).
  - Contract: `--kv-dtype` accepts the default `nvfp4` only (it selects nothing); package header,
    README, `docs/cli.md`, `docs/serving.md`, AGENTS.md and §1.4 state the delivered contract.
- Production start script `out/sol/serve/start-deepseek-serve.sh` (main checkout, not in git) and
  `start-deepseek-serve.md` (cutover and rollback): port 8002, model id `deepseek` until agreed
  with the user, C16, 262,144 context, 3,000,000-token pool, adaptive helper, adaptive DSpark,
  4 GiB Engram tier, 8 GiB RAM tier with 16 system-prompt entries, both telemetry files; it fails
  fast while any `ninfer-serve` runs.

*Checks.* -Werror HIP build; CPU tests (cpu label, frontends, DeepSeek output session, schema,
serve/CLI options, product startup, the Flash-Next route-profile test) pass; analyzer and
`route_counts.py` pytest pass; clang-tidy 22.1.8 on changed lines 0 diagnostics (the TUs that
include the generated xgrammar header cannot be analyzed in the tidy container). Opus correctness
review: one medium finding (a hit equalled cold only within one super-chunk), fixed by ending the
step at F and counting it in the service-work projection; capture now requires a cold start;
stalls of the synchronous store with a disk tier and telemetry I/O failures failing decode (as on
Flash-Next) accepted. Opus design review: the always-split design, eager logprobs, wall-time timing
and the shared library confirmed; misses under adaptive residency now attributed per epoch;
dump/profile mixing forbidden; stale references fixed. Left: the analyzer stays under
`tools/debug/qwen3_8_flash_next` and its built-in costs are Flash-Next's (`--costs` for DeepSeek);
the no-consume rule for system entries could move into `KVRamCache`; per-card helper timing
fields from `DecodeRoundTiming`.

*GPU gates (`out/tmp-s25/RUNBOOK.md`, about 70–90 min).* System-prompt hit bitwise against cold,
including a prompt past one super-chunk (`--kv-tiers`); logprobs with DSpark against plain decode
(`--dspark-logprobs`); speculation log and route profile written and parsed (`--telemetry DIR`,
analyzer, `route_counts.py --profile`); the DeepSeek default suite; the Flash-Next adaptive
residency route profile after the move; the start-script dry run with production stopped.

**Merge candidate `deepseek-merge-1207` (2026-12-07, CPU-checked; merged-branch GPU regression
pending).** `deepseek-v4.1-flash` (44bb5d93d) with S21, S21b, S24, S25 and S27 merged in that
order (normal merges). S21b, S24 and S25 fork from S21's `7211a41d5` and S21b's `4a2c4c884`; the
kv_compress_commit column, DSpark row-padding and tiers-test fixes were cherry-picked onto each
with identical patches and merge as one version.
- TurnCheckpoint: one enum `{Capture, KeepExisting, Skip}` (S24's values) with S21's explicit
  form: `Program::prefill_step(lane, remaining, turn_checkpoint, masks, limit)` takes the value as
  a required argument, so no caller captures by default; `append`, the parity tools and S27's
  helper tests pass Skip. S25 re-added S21's two-value enum without a conflict (its own copy of
  the disposable-turn fix); the review caught it and it is removed.
- S24 x S25: the EngineProgram prefill step ends at the system-prefix frontier (S25) and passes
  the entry's Capture, KeepExisting or Skip (S24); recovery retries' service quanta count the
  system-frontier step; RAM restores record both the next input and the system-entry hit. A
  recovery splice carries no system frontier, so a cold spliced retry neither splits nor stores
  the prefix (a missed optimization only; serving.md says so).
- Checks: -Werror HIP build; CPU tests (cpu label and the device-free runtime, frontend, policy,
  schema, option and output-session tests); pre-commit over the merge range; clang-tidy 22.1.8 on
  the changed lines, 0 diagnostics in 108 TUs (the nine that include the generated xgrammar header
  cannot be analyzed in the tidy container, as in S21b-S25). Opus read-only review of the resolutions: one blocker (the duplicate enum),
  fixed; the S24 x S25 interactions (revert after a system capture, KeepExisting with host
  restores, interruption at the frontier step) found correct.
- GPU regression: `out/tmp-merge-1207/runbook.txt` (core ~57-76 min). On a pass,
  `deepseek-v4.1-flash` fast-forwards to the candidate.
- Not in the candidate: S20 (its merge must clear `replay_pending` in `retain_at_checkpoint`) and
  FX1 (`fdfe442b2`): no DeepSeek branch carries it; its port to `src/runtime/grammar`,
  `src/runtime/kv_tiers` and the shared executor is a separate stage.

**Merge candidate `deepseek-s20m` (2026-12-07, CPU-checked; GPU runbook pending).**
`deepseek-merge-1207` (`830793299`) with S20 (`7e5336986`) merged normally; the integration is in
the merge commit.
- System-prefix boundary: S25's `prefill_step(..., limit)` became an optional state `boundary`
  (the tokens before the system-prefix frontier F). A step ends at most one super-chunk later or
  at F; under replay the append the step belongs to ends at F, so the step that reaches it runs
  the prefix's decoder tail without sampling. `capture_system_prefix` therefore stores a complete
  replayed state (a Live image of a lane mid-replay would carry lagging decoder rings), and a
  system hit stays bitwise equal to its cold prefill, which completes the same replay at F. The
  tail-shortening rule and the replay predicate apply to the append's end, so step counts are
  unchanged. Full mode is the merge's behavior.
- `replay_pending`: cleared by `retain_at_checkpoint`, a Checkpoint `reopen_lane` and
  `load_lane_image` (each replaces the live state with a complete one) and by `close_lane`;
  `retain_lane`, `checkpoint_position` and Live `reopen_lane`/`can_reopen`/`fork_lane`/
  `save_lane_image` refuse a lane mid-replay through the same check as the forwards. The Engine
  never reaches those refusals (it retains, forks and saves only lanes whose prompt completed); a
  cancelled continuation mid-replay reverts through `retain_at_checkpoint`.
- Turn checkpoint under replay: the append that ends at the turn frontier completes its replay
  there, and the tokens behind it run a full forward over the tail's decoder rings. A regenerated
  reply repeats that forward from the checkpoint, so it equals the cold prompt bitwise, as do
  continuations of at least 128 tokens.
- Tests: the Program replay test adds the Live refusals, a boundary case (rest equal to an append
  to the completed prefix and to a restore of its live image and compressed-KV pages), the replay
  checkpoint (a 203-token continuation and a regeneration equal to the cold replay)
  and rewinds from mid-replay. The Engine `--prefill-mode replay` mode adds the turn-checkpoint and retention cases,
  the cancelled mid-replay revert and reuse (one-lane DSpark Engine) and the system-prompt entries
  under replay (three Engine starts). S20's tool-call gate max_tokens is 2048.
- Checks: -Werror HIP build; CPU tests (34); clang-tidy 22.1.8 on the changed lines, 0 diagnostics
  in 166 TUs (the ten that include the generated xgrammar header cannot be analyzed there); pre-commit;
  an Opus read-only review (one compile defect in the test-file resolution, fixed; two hardening
  nits taken).
- GPU: `out/tmp-s20m/runbook.txt` (core ~71-94 min: Program replay test, Engine replay suite, the
  merge's suite/tiers/prefill legs, tool-call cold full/replay and RAM replay with DSpark on).

**Pending root actions.** Persist `vm.compaction_proactiveness = 0`; the NVML reset above.

**S18c, fused grouped I8G32 quantizer at T = 9–16 (2026-12-05; merged 2026-12-06).**
`deepseek-s18c`, `90f46ee58` on `a81e7313f`. The `output_a` fused projection/quantizer kernel is
templated on its 8-token MMA tiles and now covers the whole decode band (`kQ5kFusedColumns` 16).
It keeps the incumbent S8 tile (4 warps: 2 row tiles × 2 K slices, register-loaded weights);
S15a's CTA-shared two-warp staging is not used. T = 9–16 therefore no longer writes the FP32
latent to scratch and launches `i8g32_quantize`. The K slices, per-token FP32 chain, split order
and quantizer arithmetic are those of the raw route, so codes and scales are bitwise unchanged;
T ≤ 8 runs the same kernel as before.

RTX 5090, CUDA 13.1.115 (`sm_120a`), all GPU and build locks held. The FP64 oracle suite (fused
versus `i8g32_quantize` byte parity plus the Op oracle at T = 1, 2, 3, 4, 8, 9, 12, 16, 17) and
Compute Sanitizer memcheck, racecheck and synccheck on the fused kernel passed. Cold public-Op
ABBA then BAAB, 32-weight CUDA Graph chains, means of four per-arm medians in µs/call:

| `output_a` (I8G32) | T = 8 | T = 9 | T = 12 | T = 16 |
|---|---:|---:|---:|---:|
| Base | 16.577 | 20.350 | 20.640 | 21.210 |
| Candidate | 16.525 | 17.163 | 17.230 | 17.456 |
| Change | −0.3% | −15.7% | −16.5% | −17.7% |

All eight runs were byte-identical across the complete code and parameter planes. Every
candidate median beat every base median at T = 9–16; T = 8 stayed within its 0.13 µs spread.
The saving, 3.2–3.8 µs per layer or about 0.14 ms/round over 40 layers, is about 0.5% of a B16
round.

P5 (one R9700, helper-on static, teacher-forced p-less 1.5, 128 rounds): the non-speed reports
agreed in every run, including code parity with 120 dense programmatic edges at T = 1 and T = 12.
Host load from other sessions raised within-arm drift to 6–23 tok/s, against under 1 tok/s the
previous night, so no block qualifies. Pooled over one ABBA and one BAAB block per panel
(tok/s, base → candidate, with the largest within-arm range):

| Panel | B1 | B4 | B8 | B12 | B16 |
|---|---:|---:|---:|---:|---:|
| Code | 115.13 → 115.39 | 287.07 → 286.85 | 403.18 → 404.39 | 477.42 → 483.37 (+1.25%) | 567.80 → 574.11 (+1.11%) |
| Code range | 1.1% | 1.6% | 3.0% | 2.3% | 2.6% |
| Prose | 49.56 → 48.16 | 79.86 → 78.85 | 109.11 → 106.17 | 126.24 → 129.06 (+2.2%) | 149.38 → 151.53 (+1.4%) |
| Prose range | 11.8% | 12.7% | 12.6% | 14.6% | 19.9% |

The prose ABBA showed the candidate slower at every width, including B1–B8, whose T ≤ 8 code is
the same in both builds; the counter-ordered BAAB showed it faster. Both P5 panels are
inconclusive (host noise), not a loss. Hold the candidate and rerun P5 code and prose ABBA at
B8/B12/B16 on a quiet host (within-arm drift ≤ 1%), with the timed binaries under `nice -n -10`.
Locked GPU time was 48 minutes (2,888 s), including two 11 s P5 launch failures fixed in the
harness.

**Quiet-host code P5 ABBA: code passes, prose pending (2026-12-05 13:17–13:25 CST).** Production
was stopped; at launch I/O pressure avg10 was 0.13%, vmstat iowait 0% and swap-in negligible
(469 s locked; output `out/tmp-s18c/p5/code-abba`, the noisy run kept as `code-abba-noisy`). All
non-speed reports agreed. Means A → B (tok/s), paired B − A gains, and the larger within-arm
drift:

| Width | A → B | Paired | Drift | Result |
|---|---:|---:|---:|---|
| B1 | 115.98 → 116.02 | +0.07 / +0.01 | 0.23 | identical code, within drift |
| B4 | 288.79 → 288.77 | +0.18 / −0.21 | 0.40 | identical code, within drift |
| B8 | 408.79 → 408.69 | +0.01 / −0.21 | 0.34 | identical code, within drift |
| B12 | 483.88 → 486.97 | +2.47 / +3.71 | 0.91 | gain beyond drift (+0.64%) |
| B16 | 575.85 → 578.73 | +2.33 / +3.44 | 0.56 | gain beyond drift (+0.50%) |

Both widths that take the fused route gain beyond drift in both pairs, matching the Op estimate
of about 0.5% of a B16 round, and no width is slower beyond drift. Hold until prose P5 passes on
a quiet host.

**Quiet-host prose P5 ABBA: passes; merged (2026-12-06 07:50–08:04 CST).** Production was stopped
for the GPU window (788 s locked). All non-speed reports agreed. Means A → B (tok/s), paired B − A
gains, and the larger within-arm drift:

| Width | A → B | Paired | Drift | Result |
|---|---:|---:|---:|---|
| B1 | 50.583 → 50.581 | −0.013 / +0.010 | 0.093 | identical code, within drift |
| B4 | 84.048 → 84.087 | −0.033 / +0.111 | 0.106 | identical code, within drift |
| B8 | 112.912 → 112.991 | +0.109 / +0.049 | 0.148 | identical code, within drift |
| B12 | 136.910 → 137.382 | +0.357 / +0.586 | 0.225 | gain beyond drift (+0.34%) |
| B16 | 164.418 → 165.155 | +1.148 / +0.326 | 0.832 | gain within drift (+0.45%) |

B12 gains beyond drift on both panels and B16 on code; no width is slower beyond drift on either
panel. Merged into `deepseek-v4.1-flash`.


**S18a, width-gated sparse MQA merge launch (2026-12-05; regated to T = 6–8 and 14; merged 2026-12-06).**
The S11k independent-tile code was never committed, so S18a re-implemented the route from its
record (`deepseek-s18a`: `17dfdbe54`, `723cff8d3`, `4d1feae57` on `a81e7313f`, rebased as
`b6b056a1e`, `821bc0f6b`, `f8cc93570` on `5a783153b`; the S18a-regate below replaces this gate). With 640 key
slots (window plus 512 selected), the incumbent wants min(10, 170 / (4 T)) splits per (column,
head group). It shrinks the cluster until the device holds that many clusters at once. On the
RTX 5090 that cuts the splits at T = 3 (10 → 8), 4 (10 → 8), 5 (8 → 7), 6 (7 → 5), 7 (6 → 5),
8 (5 → 4) and 14 (3 → 2); window-only and DSpark block calls are never cut. `SplitMerge::Launch`
runs the wanted count as independent CTAs that only store their FP32 partials. A programmatically
dependent `sparse_mqa_merge_kernel` then merges them with the cluster route's per-group code
(`merge_unit`). `attention_plan` takes Launch at ≤ 16 columns when the cut drops at least a sixth
of the wanted splits (5 wanted ≥ 6 clustered): T = 3, 4, 6–8 and 14. All four instantiations are
configured in the residency initializer, which every caller reaches through workspace sizing before
graph capture.

Correctness on the RTX 5090 (CUDA 13.1, `sm_120a`):
- The FP64 oracle passed. It now has T = 14 (Launch, I8G32) and T = 17 (cluster, BF16) edge cases.
- Compute Sanitizer memcheck, racecheck and synccheck were clean; their cases include Launch at
  T = 4 and T = 6.
- A bytewise dump against `a81e7313f` at T = 1–16 matched exactly at every ungated width.
- In P5 (code panel), B4 batched decode now equals the B1 reference bit for bit (128/128,
  previously KL mean 4.4e-4), because T = 4 now uses the same ten splits as T = 1. Verify W2 is
  likewise identical; verify W4 KL mean moved 5.5e-4 → 7.1e-4. Every P5 gate passed.

Cold Op ABBA of the public Op (`ninfer_sparse_mqa_bench`, attn select, ratio-1 source, I8G32 output,
CUDA Graph of 20 calls with an L2 flush before each, medians of 15). Values are µs/call, the mean of
A1/A2 → the mean of B1/B2, with the larger within-arm drift:

| T | 1,024 tokens | drift | 4,096 tokens | drift |
|---|---:|---:|---:|---:|
| 3 | 10.96 → 7.90 | 0.10 | 11.12 → 7.65 | 0.18 |
| 4 | 9.87 → 8.43 | 0.21 | 11.96 → 7.89 | 0.21 |
| 6 | 11.86 → 9.44 | 0.12 | 11.94 → 10.16 | 0.23 |
| 7 | 11.94 → 10.21 | 0.22 | 11.94 → 10.32 | 0.11 |
| 8 | 15.40 → 11.79 | 0.15 | 16.38 → 11.82 | 0.10 |
| 14 | 28.53 → 22.36 | 0.10 | 28.98 → 22.85 | 0.06 |

Warm (L2-resident) timing also wins at T = 3, 4, 8 and 14 (by 3.0–4.5 µs). It loses 1.2–1.6 µs at
T = 6 and 7, where the incumbent already holds two chunks per CTA and the gain is load
parallelism, which only the cold condition exposes.

The gate comes from a measurement build that forced Launch at every split width ≤ 16. Launch at
uncut widths lost 0.6–2.0 µs cold (the extra launch), and at T = 5 (8 vs 7 splits) it tied at
4,096 tokens. Ungated widths run bitwise-identical code; their warm times agree within ±0.07 µs.
Their cold cells scatter by up to 2 µs between processes in both directions (for example T = 9 at
1,024 tokens: +2.07, but 0.00 at 4,096), which is per-process placement noise, not code. If every
layer benefits, the expected decode saving is roughly 0.1 ms/round at B4 and 0.15 ms/round at B8.

P5 (base GSQ-RCO Coder artifact, one R9700 static, 1,100-token prompts, p-less 1.5, 128
teacher-forced rounds, legs under `nice -n -10`) ran once on the code panel. The host was loaded
by other sessions, so the result is inconclusive. Within-arm drift was 2.0 / 2.4 / 32.4 / 11.7 /
29.6 tok/s at B1/B4/B8/B12/B16, against under 1 tok/s on a quiet host. Means A → B were
115.22 → 115.05, 285.11 → 288.19, 401.10 → 390.50, 469.99 → 456.91 and 567.39 → 553.57.
B12, B16 and B1 run identical attention code, so their shifts are noise. Prose P5 was not run;
timing A/Bs are deferred until the host is quiet. Locked GPU time was 10.5 min (probe 6 s,
correctness and Op ABBA 34 + 34 + 67 s, P5 code 483 s).

Quiet-host code P5 ABBA (2026-12-05 13:01–13:09 CST, same setup; production stopped, I/O pressure
avg10 0.46%, vmstat iowait 0% with no swap-in at launch; 470 s locked). Non-speed reports agreed
within each build. Means A → B (tok/s), paired B − A gains, and the larger within-arm drift:

| Width | A → B | Paired | Drift | Result |
|---|---:|---:|---:|---|
| B1 | 116.01 → 116.04 | −0.18 / +0.23 | 0.29 | identical code, within drift |
| B4 | 288.41 → 290.59 | +2.08 / +2.29 | 0.37 | gain beyond drift (+0.76%) |
| B8 | 408.81 → 409.89 | +0.57 / +1.58 | 0.51 | gain beyond drift (+0.26%) |
| B12 | 484.49 → 482.35 | −3.44 / −0.84 | 3.04 | identical code, within drift |
| B16 | 575.98 → 575.53 | −0.54 / −0.34 | 0.52 | identical code, within drift |

Both gated widths gain beyond drift, and no ungated width moves beyond its drift. B12's 3.0 tok/s
drift is wider than the other cells'. Code passes; prose P5 is pending.

Quiet-host prose P5 ABBA (2026-12-05 13:25–13:39 CST, same setup; I/O pressure avg10 0.05%,
vmstat iowait 0% with no swap-in at launch; 788 s locked). Non-speed reports agreed within each
build:

| Width | A → B | Paired | Drift | Result |
|---|---:|---:|---:|---|
| B1 | 50.578 → 50.595 | +0.009 / +0.024 | 0.012 | identical code, within noise |
| B4 | 84.199 → 83.929 | +0.001 / −0.540 | 0.413 | gated, no gain |
| B8 | 112.924 → 113.301 | +0.333 / +0.421 | 0.067 | gain beyond drift (+0.33%) |
| B12 | 137.260 → 137.177 | +0.038 / −0.204 | 0.121 | identical code, within drift |
| B16 | 164.993 → 165.028 | +0.150 / −0.080 | 0.143 | identical code, within drift |

B8 gains on both panels. B4 gains on code (+0.76%) but not on prose: its mean is within drift,
and its second pair is 0.54 tok/s slower, beyond the 0.41 drift.

Merge recommendation: hold, because the gated B4 cell does not clear the prose gate. A repeat
prose ABBA at B4 would settle whether the second pair was noise. Restricting the gate to
T = 6–8 and 14 would keep only widths that pass both panels.

**S18a-regate (2026-12-05 evening, CPU only; GPU steps ready for the next quiet window).** The
branch was rebased onto `5a783153b` (the base had moved by plan and dual-container script commits
only; no Op source changed). `6dd1ade3a` replaces the cut-ratio rule with an explicit width set:
`attention_plan` takes Launch only when the device cuts the cluster (clustered < wanted) and
T ∈ {6, 7, 8, 14}. Every other width, T = 1–5 included, keeps the incumbent's cluster plan and
code. The evidence per width:

| T | Splits wanted → clustered | Cold Op (1,024 / 4,096 tokens) | Warm Op | P5 | Gate |
|---|---|---:|---:|---|---|
| 3, 4 | 10 → 8 | −1.5 to −4.1 µs | −3.0 to −4.5 µs | B4: code +0.76%, prose pair −0.54 beyond drift | dropped |
| 5 | 8 → 7 | −0.37 / +0.05 µs (forced) | +1.2 µs (forced) | none | never taken |
| 6, 7 | 7 → 5, 6 → 5 | −1.6 to −2.4 µs | +1.2 to +1.6 µs | none | kept (cold wins) |
| 8 | 5 → 4 | −3.6 / −4.6 µs | −3.5 µs | B8: +0.26% code, +0.33% prose | kept |
| 14 | 3 → 2 | −6.2 / −6.1 µs | −4.4 µs | none | kept |

T = 5 was requested with the 5–8 band but is excluded: Launch forced there (the `abba-all`
measurement build) ties or wins by 0.4 µs cold and loses 1.2 µs warm, so no measurement
supports it. T = 14 stays on
its own evidence: the largest cold and warm win of any width at both contexts, with drift at most
0.10 µs, and no condition in which it loses. No P5 width runs T = 6, 7 or 14 (speed rounds decode
at T = B), so their support is the Op ABBA alone; T = 6 and 7 also carry a warm-L2 loss.
The T = 6 and 7 cold margins (1.6–2.4 µs) are close to the cold scatter between processes at
widths with identical plans (up to about 2 µs, T = 9 and 10 above), so step 1 below re-measures
them.

The regate supersedes these earlier claims in this section:
- The test edge cases are now T = 5 (cut, cluster, BF16) and T = 14 (Launch, I8G32), not T = 17.
- The sanitizer cases exercise Launch only at T = 6 (the decode scenario); T = 4 is cluster again.
- B4 batched decode no longer equals the B1 reference bit for bit: T = 4 is back to 8 clustered
  splits, as in the incumbent.
- The merge recommendation waits for the GPU steps below.
With this gate B4 runs the incumbent's code, so its P5 cell must come back within drift, and B8
is the only gated P5 cell.

CPU checks: `-Werror` build of the Op test, bench and P5 tool (`/build/deepseek-s18a`, build lock,
`--parallel 8`, `nice -n 10`); clang-tidy 22.1.8 on `sparse_mqa.cu` and the test, 0 diagnostics
(run in `ninfer-builder-dylan`, the container with the pinned clang-tidy, over the dual build's
compile database); the commit hook's format and lint passed. No CPU-side test covers the
launcher.

GPU steps for the next quiet window (`out/tmp-s18a/run-window.sh`, one step at a time under
`gpu-step.sh`, which now requires `NINFER_GPU_NO_START` and `NINFER_GPU_FINISH`):
1. `op-regate.sh` (about 2.5 min locked): plan probes, the FP64 oracle test, T = 1–16 bytewise
   against the incumbent (asserted identical outside {6, 7, 8, 14}), memcheck, racecheck and
   synccheck, then cold and warm Op ABBA at T = 4–8 and 14.
2. P5 ABBA, one R9700 static, B1/4/8/12/16, code (about 8 min) then prose (about 13.5 min).
Pass rule: B8 gains beyond drift on both panels; B1, B4, B12 and B16 stay within drift.

**S18a-regate GPU results: passes; merged (2026-12-06, production stopped for the GPU window).**
`op-regate.sh` (46 s locked): the plan probes, the FP64 oracle and memcheck, racecheck and synccheck
passed, and T = 1–5, 9–13, 15 and 16 were bytewise identical to the incumbent. P5 ABBA, means A → B
(tok/s), paired B − A gains, and the larger within-arm drift:

| Width | Code A → B | Paired | Drift | Prose A → B | Paired | Drift |
|---|---:|---:|---:|---:|---:|---:|
| B1 | 116.25 → 116.09 | −0.39 / +0.07 | 0.31 | 50.563 → 50.628 | +0.013 / +0.118 | 0.092 |
| B4 | 288.77 → 288.44 | −0.50 / −0.18 | 0.40 | 83.898 → 83.989 | +0.459 / −0.277 | 0.403 |
| B8 | 408.79 → 410.03 | +0.99 / +1.49 | 0.27 | 112.931 → 113.165 | +0.293 / +0.177 | 0.091 |
| B12 | 484.58 → 484.25 | −0.75 / +0.08 | 1.01 | 137.115 → 137.058 | +0.423 / −0.538 | 0.539 |
| B16 | 575.69 → 575.62 | +0.18 / −0.33 | 0.36 | 164.866 → 164.804 | +0.126 / −0.250 | 0.316 |

B8, the only gated P5 width, gains beyond drift on both panels (+0.30% code, +0.21% prose); every
ungated width stays within drift. The pass rule holds, so S18a is merged into
`deepseek-v4.1-flash`.

**S27, helper fault and residency tests, IQ sanitizer cases, gate 5 (2026-12-06, CPU only; GPU
steps pending).** Closes parity-audit items 24 and 25 except the prefill-interruption case, which
belongs with S24/S25. Branch `deepseek-s27` from `44bb5d93d`.
- The DeepSeek helper path already poisons correctly; no product bug was found. A round failure
  (`run_round`, `run_prefill_round`) cancels and drains the helper set and propagates `HipError`
  before any lane advances. The poisoned set then refuses every later round
  (`ExpertHelperSet::check_failure`). `EngineProgram` reclassifies only `RequestError`, so the
  executor fails itself (`fail_executor`, `fail_all`), `available()` turns false, and the server's
  `/health` answers 503 from it.
- `ninfer_deepseek_v4_1_flash_helper_real_test` (HIP builds; four ctests, one process each)
  protects that contract on the real artifact:
  - `engine_fault`: the registered instance and executor, with a join fault armed for the first
    prefill round. Both requests fail with `HipError`, the executor is unavailable, a later submit
    is rejected as Unavailable, and teardown completes.
  - `program_fault`: a faulted decode round commits nothing, and the poisoned helper refuses the
    next decode and prefill.
  - `residency_fault`: an expired x4 copy of a scripted H <-> RAM exchange fails its boundary and
    commits nothing. Teardown retains the RAM pool, the helper set and the placement's pinned
    memory, which a held DMA could still write.
  - `residency_schedule`: adaptive residency with poisoned freed slots across DSpark K3 rounds of
    up to eight lanes and a 40,000-token prefill. It requires finite logits, both exchange kinds,
    exchanges in flight across super-chunk boundaries, and `verify_expert_residency`. This is the
    concurrency stress the P5 `--exchange-test` (bit-exact single exchanges) does not give.
  - `Program::expert_helpers` and `EngineProgram::program` are the qualification accessors the
    cases arm faults through. `captured_stderr` moved to `tests/captured_stderr.h`, shared with
    Flash-Next's test.
- Sanitizer set: `ninfer_iq_clamped_experts_test_sanitizer` covers each route and codec at
  T = 1, 8, 49. It adds local-bitset calls at T = 6 and 300, a mapped-host-record call at T = 8,
  and a hot expert split over several wide jobs at T = 200. `ninfer_iq_expert_partition_test`
  joins `sanitizer` and `racecheck` unchanged. `ninfer_iq_lane_decode_test` stays out, because its
  kernel is a test harness around device functions the clamped-experts cases already run. The
  set's definition now includes other identities' registered Ops.
- Merge gate 5 names every identity's files and variables, and the HIP-tree helper command.
  `run-unit-tests.sh` now prefers `deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer`, which the
  Engine test's DSpark Engine needs.
- Checks:
  - `-Werror` HIP build of `/build/deepseek-s27`.
  - clang-tidy 22.1.8 on the changed TUs: 0 diagnostics.
  - Commit hook: format and lint pass.
  - `ctest -L cpu`: 18 of 18 pass.
  - The new test's usage path (exit 2) and skip path (exit 77) were checked without devices.
- Reviews: two read-only Opus reviews.
  - Correctness: no high or medium findings. Fixed from the low ones: the copy-edge index now
    comes from the enum, a leaked fd on a failed `dup2`, the hold lengthened to 30 s, the gate's
    ctest selection, and the script text.
  - Design: widened the clamped-experts sanitizer cases, corrected the stated reason for one
    process per mode, gave gate 5 a runnable command, dropped the lane-decode label, deduplicated
    `captured_stderr`, and weakened the prefill-boundary commit requirement to exchanges in
    flight.
- Conflicts: S21 (and S24/S25 through S21b) edits `package.h`, where S27 adds one accessor at the
  end of `EngineProgram`. S20 and pair edit `tests/CMakeLists.txt` in other blocks.
  `tests/targets/deepseek_v4_1_flash/test_engine_real.cpp` is untouched.
- GPU steps: `out/tmp-s27/runbook.txt`, about 34 min locked. The sanitizer runs come first
  (`cuda` mode, 5090 only), then the four helper modes.

**S20, decoder bounded-replay prefill (2026-12-05, CPU stage; GPU gates pending).** Branch
`deepseek-s20` from `f3a5c13ae`, commit `44358570a`. Opt-in `--prefill-mode full|replay` (CLI, serve, Engine; other
targets reject it; default `full`). Design in §4.3 ("Implemented as opt-in").

*Sources and resolved facts.* [TR] (the V4.1 technical report, §2.2 CED, §2.3.1, §3.2.1–3.2.2,
pp. 9, 11, 19–20; arXiv 2609.19969), AMD ATOM's DeepSeek-V4.1 runtime notes ("Decoder/Encoder SWA
bounded replay") and the vLLM DeepSeek-V4.1 blog post ("SWA bounded replay"); [REF] does not
implement replay.
- Split: layers 0–19 are the causal encoder, 20–39 the decoder ([TR] Fig. 3, §2.1). Decoder
  global KV is projected from the encoder's output ([TR] eq. 1); in [REF]'s math that is layer 20's
  attention input, the residual entering layer 20 read with layer 19's FFN pre mix, so layer 20's
  compressed rows and index keys run on every token (AMD: compression and index keys only; vLLM runs
  all of layer 20 on every token, equally exact and dearer). Reindex/Reuse layers 24–39 read only
  layer 20's KV and pool, so unreplayed positions are visible to the decoder exactly as in a full
  forward.
- Tail and truncation: the last n_win = 128 prompt tokens; a tail row i reads decoder SWA keys
  [max(s, i−127), i] ([TR] p. 20). Decoder SWA KV from replay is "only for decoding, not for prefix
  caching". Post-training "simulate[s] the same replay"; no quality numbers are published beyond
  "negligible impact" (ambiguous whether encoder, decoder or both are simulated; flagged).
- Engram (layers 1 and 14) and every pending ratio-2 compressor (sources 2, 8, 14) lie in the
  encoder, so both are exact; mHC has no cross-token state (derived from the model math; neither
  runtime documents it; flagged). DSpark's rings come from layers 37–39 features of the tail, which
  fill the drafter's 128-row window (AMD: DSpark follows the decoder).
- Retention: the DeepSeek Engine retains no lane, so no Engine path reuses replayed state. Program
  rules: a lane mid-replay refuses decode, verify, speculate and appends; a replayed append to a
  held lane reads no decoder state older than its own tail, so it equals a cold replay of the whole
  sequence (tested bitwise against replay-, full- and cold-history lanes); an append shorter than
  128 to a held lane runs the full forward as an ordinary continuation over the lane's decoder
  rings, which decode or the last prefill's tail wrote and which are valid for it (tested bitwise
  against a full-forward append of the same suffix to the same history). This departs from [TR]'s
  rule, which replays the last 128 prompt tokens including cached rows (AMD recomputes their
  encoder rows); the lane keeps no encoder output of held positions, and the continuation is the
  exact full forward over a replayed history, so it adds no approximation beyond that history's
  own. S21 (branch deepseek-s21) keeps `minimum_held_append()` at 1 in both modes accordingly.
  Not adopted: a per-lane ring of layer-20 inputs in the decode graphs (10–21 MB per lane and a
  decode-path node), encoder replay for frontier hits.

*Implementation.* `SwaStaging::history` (`SwaHistory::Truncated`) gives `sparse_mqa_attention` a
window floor at the staging start (one comparison in `window_row`). `Forward` runs an encoder span
(layers 0–19, then layer 20's compression; keeps the tail's residual and pre mix, 10.5 MB, only in
replay Programs) and a decoder span (layers 20–39 over the 128-column tail, truncated windows,
ring commit, DSpark features, head input). Helper prefill rounds carry 20 requests per pass,
indexed from 0. `prefill_step` shortens the penultimate super-chunk so the completing step holds
the tail (step counts unchanged). Reference `forward.py --replay-prompt P` is the independent
replay oracle; the parity driver's `--prefill-mode/--tail/--continuation` step mode writes logits,
positions and greedy tokens for the gates.

*Checks (CPU).* -Werror build of the changed targets (dual container, HIP on); pinned clang-tidy
22.1.8 on the lines changed since `f3a5c13ae`, 0 diagnostics after one fix (an optional access in
the new test); pre-commit format and lint; CLI and serve option tests pass. Not run
(GPU-only, production live): the Op test's truncated-window case and sanitizer cases, the
Program-level replay test, the Engine replay suite, the gates.

*Reviews.* Correctness (Opus): no product-path defect; fixed the reference's `layer_rms` stack for
replay (would have crashed after the run), made cross-Program bitwise checks helper-off (a budget
shift can move a record to the helper), a comment on layer 20's inputs, a helper name and a tool
comment. Design alternatives (Opus): added the AGENTS.md contract sentence, a split-tail bitwise
case (4,096 + 50 tokens against 2,000-column sub-chunks), made the reference-replay comparison a
required gate on a prompt whose tail straddles two sub-chunks, stated the keep buffer's single-step
lifetime, widened the KL window to 160 positions with first-position reporting, fixed §4.6's
retention row and the speed claim. The short-append rule first refused such appends; on the
coordinator's decision once S21 (branch deepseek-s21) added retention, it runs them as a
full-forward continuation (the reviewer's preference; see above). An Opus review of that change
found the predicate and the continuation's state sound and the new test's logits comparison
vacuous (the sink-less append runs no head); fixed with a logits sink and an argmax check against
the sampled token. A re-review of the fixes found two low items (a NaN-padded log
line in the reference, a stale test comment), both fixed.

*Original GPU gate proposal (pair qualification uses S33 above; prepared in
`out/worktrees/deepseek-s20/out/tmp-s20`, runbook.txt; about 65–85 min of
GPU plus 30–60 min CPU).* Op test + sanitizers; Program replay test (helper-off); Engine replay
suite; quality legs full/replay/replay-greedy/ref on public CPython 3.12 stdlib coding prompts at
2K/4K/8K/32K/100K and six smoke prompts (gate proposal: per length mean KL ≤ 0.025 nats and top-1 ≥
0.95 over the first 160 generated positions, first position reported separately); the reference
replay oracle (P3 envelope rule); a serve tool-call gate (24 multi-turn conversations, DSpark,
C4; vLLM issue #64584 saw broken tool arguments after prefix hits with replay on, through encoder
replay we do not use); prefill speed ABBA at 4K/32K/100K. Stays opt-in until they pass.

*Expected gain.* About ×1.2–1.4 at 4K and ×1.6–1.9 at 32K–100K (the tail still reads nearly all
decoder experts once; the host Engram gather per sub-chunk is not halved); vLLM measured a 30–40%
prefill compute cut with CUDA graphs and up to 12% slower without them (NInfer's prefill is
weight/compute-bound, not launch-bound; the eager tail is ~20 layers × 30–50 launches).

*Follow-ups.* Layer-39 trim to the head row in both modes (AMD; ~5% of the tail, ~2.5% of full
prefill); overlap the next sub-chunk's Engram gather; if short held appends show a quality gap,
[TR]-style recompute of the encoder rows over [L−128, held) without rewriting global KV (AMD's
path); §4.6
exact truncation reuse, which replay makes cheaper (only the 20 encoder layers' rings plus layer
20's compression need rebuilding, about 127 × 20 rows, then a 128-row decoder tail).

**S26, constrained output slower than plain (2026-12-06/07, diagnosis closed; bench-only branch
`deepseek-s26`, 9676827f0).** S22's served run measured constrained/plain decode tok/s per stream
of 44.6/62.2 (C1), 25.8/44.7 (C4), 21.2/26.1 (C12) and 28.3/32.5 (C16). S26 made
`run_constrained_output.py` counterbalance the kinds (a warmup round, then A B B A waves) and ran
its GPU gate (`out/worktrees/deepseek-s26/out/tmp-s26/RUNBOOK.txt`, results `20261207-043935`)
under adaptive and static residency at C1/C4/C12/C16. Decomposition scripts:
`out/worktrees/deepseek-s26/out/tmp-s26/decompose.py` (per-wave split of step time, tokens per
step, K arms and tail share) and `robust.py` (the comparison after removing the measurement
artifacts below).
- *The gap is content routed to the host tail.* Constrained answers cost about 4–7% more seconds
  per step at every C, in both residency modes. Rows that ran pure K0 in both kinds isolate the
  forward from drafting: constrained/plain rate 0.944 static and 0.955 adaptive. Under adaptive
  residency the tail's share of routed lookups is 0.4–0.8 points higher for constrained waves.
  Schema-conditioned JSON and DSML answers use experts that a placement trained on code and prose
  keeps in the pinned host tail, and each tail lookup costs about one record's PCIe transfer.
- *Measurement artifacts inflate the raw ratio.* Requests that ran to the output limit (runaways);
  plain "tool" prompts, which answer in prose and so are not a matched control; C1, a single
  request per wave; and less reasoning in constrained answers, which shifts the answer share.
- *DSpark acceptance is lower on direct JSON.* Grammar and content cannot be separated there: the
  direct-JSON modes accept less, and the mask cannot be removed without changing the content.
- *The grammar path is not the cause.* The host mask fill costs at most about 1 point of a round.
- Actions: S28 (rows whose ceiling stepped down to K0 draft the round's width; done, below). The
  routing corpus behind the static prior gets schema-JSON and DSML traffic (open). Bench fixes
  (open): a matched plain control carrying the same schema and tool text without the mask,
  exclusion of output-limit runaways, several sequential requests per kind at C1, and the tail
  share per wave in the client report.

**S28, DSpark rows draft the round's width (2026-12-07, CPU-checked; GPU steps pending).** Branch
`deepseek-s28` from `830793299`. S26's constrained-output diagnosis found a row whose request
ceiling stepped down to K0 drafting nothing while the other rows kept the round at five hops: at
static C4 the constrained json row spent 117 of 213 steps that way, at C12 64.
- Cost evidence. The verify forward computes b × (hops + 1) columns, and only sparse MQA, index
  selection and the ring/compressor state writes skip a padding column (position -1). The router,
  routed experts (local and helper send), every projection, mHC and the head run on all of them,
  and the drafter proposes every hop for every row. Making a padding column live adds about
  0.08 ms (the K14 profile: sparse MQA 0.48 to 0.94 ms from C1 to C8, index selection flat at
  0.11 ms), 0.1-0.6% of a K4 round, under 2% at 1M context. The constrained rows' chain-mask fill
  already covers every column.
- S28 made every row draft the rectangular round's width up to its own output limit and KV
  reservation. It kept the table's own-arm observation rule because block verification can
  change acceptance with the verified extent. S30 retains the funded per-row extents, selects
  the common arm by predicted batch yield, and uses a width-independent hazard predictor
  rather than treating a truncated longer walk as an observation of a separate shorter arm.
- Expected gain: about +3-7% constrained C4 (a collapsed row at first-hop acceptance about 0.35
  adds about 0.5 tokens to a 13-token K4 round), less at C12; plain cells unchanged.
- Follow-up: S29 measures and removes padding's routed work without helpers. S30 selects
  the width by predicted batch yield and fitted round time.
- Checks: `-Werror` HIP build of `/build/deepseek-s28`; `ctest -L cpu` including
  `ninfer_deepseek_v4_1_flash_dspark_policy_test`; commit hook; clang-tidy on the changed lines.
  Reviews: Opus correctness (no high findings; docs wording fixed) and design challenge (cost
  confirmed; the own-arm truncated observation was declined for the block-verification bias; the
  padding-skip lever recorded above).
- GPU steps: `out/tmp-s28/runbook.txt` (Engine suite and DSpark logprobs on B, then a served
  p-less ABBA against `830793299` at C1/C4/C12/C16 with S26's constrained client), about 55 min
  locked.

**S29, no routed experts for DSpark verify padding (GPU qualification pending).** On the
qualified stack, one R9700 and static residency, the K4 P5 code probe (200 cycles) measured
43.0/58.8/35.3 ms at B4 and 102.1/111.9/93.3 ms at B12 (uniform/padded/row absent). A padded
column carries a real draft ID through embedding and Engram; its position alone is set to -1
once its extent is known, including any constraint clamp. Skipped attention and state updates
make those residuals different from live drafts, yet the old router treated them as live.
Different experts can increase distinct host-tail records and helper traffic; the probe does
not break down that placement effect. The padded-minus-absent deltas also include the row's
anchor, drafting and commit, and more dense work, so they are not a speedup estimate.

In S32 the target router emits inactive slots for negative positions only without helpers. IQ
grouping schedules no job for them and merge adds no contribution. The standalone helper route
Ops that accept inactive slots pack no compact row for them; helper-enabled DeepSeek forwards
still supply real routes for every column. Flash-Next reads the last valid column's logits for
its padding instead; it does not disable its routes. `(B, width)` graph keys and addresses are
unchanged. Compacting the dense forward would vary `T` and can cross a numerical profile
boundary (e.g. IQ FP32 vs BF16 stored contributions at 48/49). Acceptance, logprobs and commit
use only the row's live prefix.

The compact count `N` describes the rows published by CUDA and processed by HIP. The mapped
request path imports `N` rows; at physical `T >= 48`, HIP issues fixed request DMA for `T` rows
of activations, scales, IDs and weights, even on a skip (`N = 0`). Only `N` result rows return.
The round ledger accounts for this request/response payload, not protocol overhead or actual
bus transactions. Adaptive residency, route profiles and the timing tail ledger instead
count distinct routed records per layer, excluding inactive slots. Multiplying mapped demand
by record size gives logical demand bytes, not physical traffic: e.g. a hot expert dropping
from nine assignments to eight at a decode tile size of eight removes a job but leaves its
one lookup unchanged.

Per-Op regressions check live bits, compact rows and distinct lookups, and memcheck gates
primary execution with expert 0's record unavailable and no live route naming it. The
padding-skip gate compares padded live logit bits to the baseline at identical helper-free
placement with the same B10/K4 graph replayed across three padding patterns (`T = 50`, 46
live). The helper-enabled gate checks the real-ID path separately, including fused pair
publication.

## 9. Risks, open questions and user decisions

### 9.1 Risks

| # | Risk | Effect | Mitigation |
|---|---|---|---|
| R1 | Coding traffic routes uniformly (DeepSeek's bias-balanced routing over a code-selected expert set) | the 5090 share falls toward its 25% byte share; the interim host tail costs several ms per round | M0.2 measures the skew before any kernel; adaptive residency; the final layout has no tail |
| R2 | The R9700 IQ kernel does not reach its peaks (vector-ALU dual-issue in the decode loop, WMMA tile shapes at per-expert T = 1–3, LDS bank conflicts in grid gathers) | every C ≥ 4 slows in proportion | M0.6 prototypes first; decode once per block; the helper-side layout contingency (§5.2) |
| R3 | x4 chipset link latency and bandwidth for R9700 #1, shared with the SN850X | per-layer exchange of about 30 µs; wire time at high T and in prefill | the solver includes link terms; lane-split pipelining where Flash-Next's policy admits it |
| R4 | DSpark acceptance is low under p-less 1.5 with a drafter trained on the unpruned target | weighted ratio falls toward 0.64 | M0.4 measures it before kernels; §3.2 candidates; D4 |
| R5 | Quantizer rounding details of [REF] (tilelang casts) differ from RNE/saturation assumptions | state codec oracle mismatch | Q1 answered in S0 from the code |
| R6 | The extractions touch Flash-Next and Qwen3.6 while the merge train runs | conflicts and regressions in the production targets | S6a/S6b wait for the train; exact-output gates |
| R7 | llama.cpp with CPU-resident experts needs about 40 GB of host page cache | displaces other services during M0 and P6 | run when the host is quiet; per-step `free -g` |
| R8 | Disk space on the SN850X | the GGUF, the 130 GB tier file and possibly the artifact on one disk | the user's 414 GB cleanup; the artifact path falls back to `ssdpool2nvme` (D3) |
| R9 | Frontend scope (DSML parsing, `drop_thinking`, effort, the GGUF-Jinja difference) | tool-call regressions | `encoding.py` and Jinja fixtures, schema tests, P8 smoke prompts |
| R10 | Four to six new formats grow the registry | maintenance | admission record; §3.2 may use registered formats; formats retire with the target |
| R11 | The R9700s are shared: Flash-Next serving and other sessions use them under the coordination lock, and a DeepSeek serve holds its helpers for its whole lifetime | DeepSeek and Flash-Next helper serving cannot run at once; development queues behind serving | bring-up and S7a–S7b run on the 5090 alone; helper qualification runs are scheduled per step |
| R12 | The shared offload owner absorbs Flash-Next-specific policy | DeepSeek inherits F3 tail weighting, flex value and KV lending it does not use | those stay Flash-Next parameters or code (§5.4) |
| R13 | The bring-up layout pins 41.3 GB of host RAM | it fits the 45 GB helper-off floor only on a quiet host | per-step `free -g`; bring-up runs are short |

### 9.2 Open questions (answered in the stage named)

- **Q1 (S0).** E2M1/E4M3 rounding and saturation in [REF]'s tilelang quantizers.
- **Q2 (S0).** The tie rules of torch `topk` for the indexer, candidate blocks and router; the
  oracle comparisons use near-tie margins either way.
- **Q3 (S0).** Whether the GGUF `token_map` equals `build_compressed_token_map` on the base
  tokenizer.
- **Q4 (S0).** Whether the base repository's `chat_template.jinja`, the GGUF's adapted template and
  `encoding.py` agree on the fixtures.
- **Q5 (M0).** The DSpark MoE route scale (1.5 inferred) and whether DSpark uses `bias` only for text.
- **Q6 (M0).** Whether llama.cpp's eval callback exposes the MoE top-k and the layer-37–39 inputs
  under selectable names, and whether the Lucebox DSpark GGUF loads against the Coder.
- **Q7 (S0, S11).** Engram RAM-tier hit rates against capacity, from local traffic counts and then
  from serving.

### 9.3 User decisions

Decided (these replace the first version's D-items):

| # | Decision |
|---|---|
| D1 | Prefill: full follows the reference code and defaults on. DeepSeek's trained-for 8B-active decoder bounded replay is opt-in pending S33 qualification on this pruned build; a default change requires the user's approval |
| D2 | Default reasoning effort 50; `medium` maps to 50 rather than being rejected |
| D3 | The GGUF and the Engram tier file stay on the SN850X; the user may free about 414 GB there (the BF16 checkpoint and an old GGUF); the converted artifact's location is configurable, defaulting to the SN850X if space allows and otherwise `ssdpool2nvme` |
| D5 | Engram RAM tier 4 GiB by default, like Flash-Next's n-gram tier; measure hit rate and round time at 4 GiB against a larger tier once, and propose more only if the speedup is big; the ranking comes from corpus counts |
| D7 | JSON-schema/grammar-constrained output and constrained tool calls are in v1 (2026-11-29), as stage S7d after the Engine works (S7b); S7d starts from every Flash-Next grammar correctness and speed fix and proves each with a test on DeepSeek's tokenizer (§4.7) |
| D8 | No LiveCodeBench gate: ISTA benchmarked this quant (SWE-bench Verified 77.0, LiveCodeBench v6 88.57, effort 50; the card names llama.cpp instructions and Strata but not the scoring engine). The quality gates are the per-Op FP64 oracles, the FP64 reference with the reference's own FP8 activation profile as the primary model-level comparator, and a few coding smoke prompts. llama.cpp on the same GGUF is a secondary comparator (KL and top-1, its mixed per-op numerics documented). The user does not try the model through llama.cpp, and no llama.cpp serving is planned |
| D9 | DeepSeek deploys only with the 5090 and two R9700s (2026-12-01). The 5090-only and one-helper layouts are historical bring-up controls. The [S12j design](#s12j-two-helper-program-and-adaptive-layer-balance) governs the pair; product authorities change with the qualified implementation. |

Open:

| # | Decision | Recommendation |
|---|---|---|
| D4 | The drafter form (§3.2) and DSpark in the interim layout | decide from M0.4's acceptance per GB; drop DSpark from the interim layout if M0.2 finds a tail share above 6% |
| D6 | Lossy NVFP4 re-quantization of the dense Q5_K tensors (about −0.7 ms per round) | no, unless quality evidence appears |
| D10 | The four extractions touch Flash-Next and Qwen3.6 (S6a, S6b) | accept, scheduled after the current merge train |
| D11 | M0's exit thresholds (§8.1) | accept as proposed, or set the bar the identity must reach against Flash-Next |

## 10. Review resolution

### 10.1 Correctness review [RC]

| Finding | Resolution | Where |
|---|---|---|
| H1 DSpark's proposal law does not fit the accept Op | Design change. The proposal is the softmax at T_d over the top-16 candidates of z_i, recorded exactly as `selector_ids`/`selector_q` [16, K, B]; `dspark_draft_sample` emits that layout and its oracle checks that the recorded law is the sampled one; verification is the Op's block verification for p-less chains, not per-hop min(1, p/q); the head writes BF16 logits | §3.3, §5.1, §4.1, P7 |
| H2 The llama.cpp bar does not use the numerics the plan said | Design change. A8 is NInfer's chosen profile, not "the evaluated profile" (the card does not name the scoring engine); the reference gains a second profile with [REF]'s FP8 activations, which is the gate's only envelope; llama.cpp becomes a secondary comparator whose real per-op profile (CPU Q8_K, GPU Q8_1/MMQ, IQ1_M dequantize plus FP16 cuBLAS, op offload) and KV state types P6 documents; LiveCodeBench is dropped (D8) | §0 item 5, §6.1, §6.2 |
| H3 Materialized index scores cannot fit prefill workspace | Design change. DeepSeek's `index_select` is one fused Op (score, ReLU head reduction, streaming two-pass radix select, optional pool mask, layer-20 block stage in the same query-tiled pass) with a workspace bound in columns and selection sizes, about 60 MB at T = 4,096 at any context; `qsa_index_select` is unchanged and only radix-select machinery is shared in `src/ops/kernel/`; the placement budget states the prefill workspace | §4.1 step 6, §5.1, §5.3, §4.5 |
| M1 Prefill SWA ring write unspecified | Design change: staging workspace, attention over ring plus workspace, post-attention copy of the last 128 rows; decode and verify keep the direct write; the ring stays 256 slots | §4.2, §4.1 step 4, §5.1 |
| M2 DSpark ring stale in non-drafting rounds | Design change: every committing forward of a DSpark-enabled lane captures layers 37–39 and commit projects them, at any K; 0.06 ms per round in the model | §3.3, §4.1 step 12, §7.1 |
| M3 `engram_kv` requantizes int8 activations | Design change: `engram_project` takes the IQ4_NL codes as exact int8 activations with d as the activation scale; no decode pass. The reference's BF16 cast of e was exact for the base FP8 table, so the decoded IQ4_NL value is the semantic activation | §4.1 step 1, §5.1 |
| M4 Completion reservation, `auto` and the 1M pool do not fit | Design change: default `--max-context` 131,072, so `auto` at C12 is 1,572,864 tokens (1.40 GB), holding C12 × (64K + 32K) plus about 420K retained tokens; §4.6 restated against active reservations | §4.2, §1.4, §4.5, §4.6 |
| M5 Two-helper placement unbalanced | Design change: a solver minimizes the largest per-side busy time, with the prefill link term; about 30% / 25% in the model, +0.06 weighted | §4.5, §7.1, §7.2 |
| M6 Record layout fixed by S3 alone | Design change: one record contract for both devices, chosen by M0.6's prototypes on both, recorded in `storage-layouts.md` before S1 writes records | §2.2, §8.1, §8.2 |
| M7 Shared speculative machinery has no owner | Design change: a fourth extraction, `src/runtime/speculation` (K table, step-down, p-less calibration, chain-commit helpers), with Flash-Next and Qwen3.6 moved onto it | §1.2, §5.4, S6b |
| M8 Load-balanced mirrors contradict the contract; no helper-to-helper copy path | S10 does not mirror records. A later primary-only experiment would require a startup-fixed per-shape and per-helper side table | §4.5, §8.2 |
| M9 A8 and exactness wording | Fixed: "lossless (value-exact) ingest", "full forward", A8 and MXFP8 as implementation profiles, [REF] quantizes to FP8 | §0, §1.1, §2.3, §4.3 |
| L1 Q5_K not exact in FP32; MX formats exact in BF16 | Fixed: the normative Q5_K value is the correctly rounded FP32 `(d·sc)·q − (dmin·m)`; the BF16 statement is limited to the GGML formats | §2.1 |
| L2 Q8_0 converter fails where it could canonicalize | Design change: negate code and scale together when exact, canonicalize ±0 scales, reject −128 cases and every non-finite scale in every codec | §2.1 |
| L3 Admission amends half the exclusions | Fixed: the admission record amends the GGUF, affine and microscaling lines | §1.3, §2.1 |
| L4 `stream_mean` not reusable as is | Design change: a 5120-wide FP32-input instance with its own oracle | §5.1, §5.3 |
| L5 Indexer FLOP | Fixed: 1.8 GFLOP at 64K and 21.5 at 1M against 32 GFLOP of matmul; not dominant | §4.1 |
| L5 Missing dense bytes | Fixed: the 0.34 GB of indexer, compressor and `engram_kv` weights are in the pre-MoE term (2.94 ms) | §7.1, §7.5 |
| L5 Missing tail in prefill | Fixed: the interim prefill bound includes about 0.37 s per sub-chunk of tail reads; the bring-up bound is stated | §4.3 |
| L5 Inconsistent no-speculation figures | Fixed: the tables give "K0, DSpark resident" and "no DSpark loaded" separately, and the text names which | §0, §3.4, §7.2 |
| L5 Uniform-routing shares | The 30% / 46% row keeps the first version's interim shares, which assume the 5090 keeps its hottest records under any skew; at uniform routing the byte-proportional 25% / 50% is slightly worse, and either value makes the interim unusable, which is the row's point | §7.3 |
| L5 S0b runtime | Does not apply any more: the CPU-reference route pass is replaced by M0.1's llama.cpp route dump; the reference only confirms routes on the P3 positions | §8.1, §6.1 |
| L6 Pad id | Fixed: tokenizer pad 1 and Engram pad 2 are separate values | §2.4, §2.2, §4.4 |
| L6 Chat template | Design change: S0 compares the GGUF's Jinja template with `encoding.py` on the fixtures and reports any difference to the user before S8 integration | §2.4, Q4 |
| L6 Contract text on cycle escape and framing repair | Fixed: the identity's contract says they do not exist, and the general sentence is scoped to the Qwen3.6-frontend identities | §1.1, §2.4 |
| L6 `medium` effort | Design change (D2): `medium` maps to 50 | §1.1, §1.4, §2.4 |
| L7 Shared R9700s | Added as R11; bring-up and S7a–S7b need no helper | §9.1 |
| L7 Flash-Next policy in the shared owner | Added as R12; F3 tail weighting, flex value and KV lending stay Flash-Next code | §1.2, §5.4 |
| L7 Artifact decode check from the layout document | Design change: the `.ninfer` record decoder is written from `storage-layouts.md` | §2.3, §6.1 |

### 10.2 Alternatives review [RA]: ranked changes

| # | Change | Resolution | Where |
|---:|---|---|---|
| 1 | Measurement stage first | Adopted as M0 with the user's item list, a llama.cpp b11870+ CUDA build outside the shared images (a measurement tool only), and exit criteria; the NInfer bring-up re-measures on its own traffic as soon as it runs | §8.1 |
| 2 | Correct the speed model | Adopted: fixed per-layer cost (25 µs central, 0–65 µs), Flash-Next's split policy with the doubled pre-MoE read, one provisional p-less baseline, the tail text; central 0.81, range 0.58–1.07 | §7 |
| 3 | Balance the helpers by time | Adopted: solver over measured rates, about 30% / 25% | §4.5, §7 |
| 4 | Drafter as a VRAM budget | Adopted: four candidates ranked by acceptance per GB in M0.4, ties to registered formats (D4) | §3.2 |
| 5 | Bring up on the 5090 plus host tail | Adopted as the bring-up path (S7a, S7b); D9 later limits deployment to the pair | §0 item 3, §7.4, §8.2 |
| 6 | Per-expert T = 1–3 floors, decode once on the helper, rank by distinct hits | Adopted | §5.1, §5.2, §4.5 |
| 7 | Design for fixed cost in S5 | Adopted: fused quantizers, norms, RoPE and codecs; a 35 µs per-layer budget calibrated in M0.5 | §4.1, S5 |
| 8 | Free 5090 VRAM: smaller default pool, measured workspace | The measured workspace is adopted (S7a). A smaller pool is not: completion reservation needs C12 × (prompt + output) plus retention, so the `auto` pool grows to 1.40 GB (M4); the cost is about 55 slots, about −1 point of 5090 share, which the model includes | §4.2, §4.5 |
| 9 | Confidence-scheduler experiment from the first DSpark logs | Adopted: S9 logs c_i per hop, S11 evaluates offline; M0.4 already yields data | §3.3, S11 |
| 10 | Engram corpus-count priority, small RAM tier | Adopted (D5): 4 GiB default, corpus-ranked hot-row section at first write, one 4 against 16 GiB measurement. The hot-row section also lets a small tier load in under a second instead of streaming the 113 GB file | §2.5, §4.4 |
| 11 | Drop the A16 routes and interim lending | Adopted | §5.1, §4.6 |
| 12 | Exact truncation reuse by triangular SWA replay | Recorded as post-v1, to be confirmed against the reference; no checkpoints are designed | §4.6, §8.2 |
| 13 | Keep the in-kernel IQ decode | Kept; a helper-side layout is the R2 contingency only | §5.2 |
| 14 | Keep the full forward and DSpark as the only drafter | Kept (D1) | §4.3, §3.4 |

### 10.3 Alternatives review [RA]: speed-model corrections and other points

| Point | Resolution | Where |
|---|---|---|
| §2.1 tail cost text (0.4 / 5 ms) | Fixed: 1.4 ms at C1 and 13.9 ms at C12 | §7.3 |
| §2.1 fixed costs against §4.1 and §5.2 | Fixed: the fixed term is 10 µs launch plus f per layer, with f central 25 µs calibrated against Flash-Next's 106 µs | §7.1 |
| §2.1 DSpark Markov bytes | Fixed: 330 MB more per draft, 1.98 ms at C1 | §7.1 |
| §2.2 A fixed per-layer cost | Adopted (range table) | §7.2 |
| §2.2 B lane-split policy and doubled dense read | Adopted: K0 rounds and C4 never split | §7.1, §7.5, §4.5 |
| §2.2 C one baseline | Adopted: one provisional p-less curve, measured in M0.7 | §7.1 |
| §2.2 D helper shares | Adopted (change 3) | §4.5 |
| §2.3 speculation makes the round helper-bound; best C1 arm K4 | Adopted; the model gives K4 at α 0.70 | §7.2 |
| §2.3 per-expert T = 1–3 | Adopted (change 6) | §5.2 |
| §3 cheaper measurements | Adopted in M0; the x4 latency probe is left out (its whole range is 0.87–0.93 in [RA]'s model), and "serve the GGUF from llama.cpp" is not needed for model worth after D8 | §8.1 |
| §4.4 per-layer 90/99/99.9% counts and a kept count below 192 | Measured in M0.2 and recorded; a router mask is not built in v1 | §8.1 |
| §4.4 prefer x8 for prefill | The S10 solver includes the x4 prefill link term and no mirrors | §4.5, §8.2 |
| §4.7 mirrors and adaptive residency not gating the first release | Adopted: static solver placement first | §4.5, §4.6 |
| §4.7 graph capture after eager C1 | Adopted: S7a is eager C1, S7b adds graphs | §8.2 |
| §4.7 D7 second look | Decided by the user (D7): constrained output is in v1 as stage S7d | §4.7, §9.3 |
| Corrected fact: R9700 int8 throughput per byte | The R9700 has about 600 int8 TOPS per TB/s against the 5090's 470, and more FP32 and LDS per byte; no claim of a structural IQ-decode deficit remains, and R2 is about reaching its peaks | §5.2, §9.1 |
