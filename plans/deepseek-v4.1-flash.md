# DeepSeek-V4.1-Flash GSQ-RCO Coder: implementation plan

This plan is temporary. It belongs to branch `deepseek-v4.1-flash` (from `qwen3.8-flash-next` at
`da9536d67`) and covers a third NInfer identity, `deepseek-v4.1-flash/gsq-rco-coder`:
DeepSeek-V4.1-Flash-1017 as ISTA-DASLab ships it in `DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF`,
on the RTX 5090 with one R9700 expert helper now and two later. When the identity registers, its
stable content moves into `AGENTS.md`, the user documents and two new maintainer references
(§1.3); this file is then removed.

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

GB means 10^9 bytes and GiB 2^30 bytes. "C" is the number of concurrent decoding requests and
"T" the number of token columns in one forward.

## 0. Outcome and key decisions

1. **Identity.** `deepseek-v4.1-flash/gsq-rco-coder`, text only. It is converted bit-exactly from the
   GGUF. Every GSQ/RCO-learned value is in the stored bits ([FMT] §4 items 20–21), so exact ingest
   preserves the published quality by construction.
2. **Helpers are required.** The 66.04 GB of routed experts cannot run from the 5090 and host RAM
   alone on this shared host. The identity therefore requires one or two `--expert-helper-pci`
   R9700s in a HIP-enabled build, and has no primary-only placement.
3. **Formats.** Four GGUF codecs become registered NInfer formats: `GGML_IQ1_M`, `GGML_IQ2_XXS`,
   `GGML_IQ2_XS` and `GGML_Q5_K`. Q8_0 maps exactly onto the existing `W8G32_F16S`. The Engram table
   becomes an external IQ4_NL row file, as Flash-Next's n-gram table is. The DSpark companion adds
   the OCP formats `MXFP8_E4M3` and `MXFP4_E2M1`.
4. **Arithmetic.** Every GGUF-coded matrix runs as exact integer weights with int8 activations
   quantized per 32 (A8). This is the activation profile llama.cpp evaluated, and the reference
   itself quantizes activations per 32 ([MODEL] §3 item 22). The kernels are int8 `mma.sync` on
   sm_120a and int8 dot4 or iu8 WMMA on gfx1201.
5. **Prefill.** The recommended prefill is the exact full forward of all 40 layers. DeepSeek's
   decoder bounded replay is approximate and stays a user decision (§4.3, D1).
6. **Speculation.** DSpark is the speculation path. Its weights come from the base checkpoint's
   shards 44–46, which hold only `mtp.*` (7.93 GB), and it runs exactly on the 5090. Until DSpark
   works, the identity runs **without speculation**; there is no throwaway fallback drafter.
7. **State.** Request state is small: 890 B/token of global KV plus 5.6 MB per lane. v1 therefore
   keeps retention in VRAM and defers every RAM and SSD KV tier.
8. **Expected speed** (model, §7; final two-helper layout with DSpark at the middle acceptance
   case): about 233 tok/s at C1 and 672 at C12, against Flash-Next's 250 and 1000. Weighted by
   decode time share this is about 0.90 of Flash-Next. The interim one-helper layout reaches about
   196 tok/s at C1, about 0.72 weighted. Without speculation C1 drops to about 158 (final) and 140
   (interim), so DSpark is required for the goal. The interim figures assume 3% of lookups on the
   pinned host tail. With uniform routing they fall below 125 tok/s at every C, so stage S0b measures
   routing skew on real prompts first (§7.2a).
9. **Shared machinery.** The helper, residency and paged-row-store code that DeepSeek shares with
   Flash-Next moves out of the Flash-Next package into shared owners, and Flash-Next moves onto them
   (§5.4). The Engine executor takes its frontend types from the target instance.

## 1. Contract changes

### 1.1 `AGENTS.md` product contract

Replace the second sentence of the first paragraph ("Flash-Next alone may use one optional
startup-selected gfx1201 expert-compute helper, ...") and the sentence "Two identities are
supported." with:

> Flash-Next may use one optional, and DeepSeek-V4.1-Flash requires one or two, startup-selected
> gfx1201 expert-compute helpers, as described below; this is not a general ROCm port or multi-GPU
> Engine. Three identities are supported.

Insert after the Flash-Next paragraph (before "The workload is one NVIDIA primary"):

> The third is `deepseek-v4.1-flash/gsq-rco-coder`, text only: DeepSeek-V4.1-Flash-1017 as
> ISTA-DASLab's GSQ-RCO Coder GGUF quantized and pruned it (192 of 384 routed experts per layer),
> converted bit-exactly, with GGUF IQ1_M, IQ2_XXS and IQ2_XS routed experts and Q5_K, Q8_0, BF16 and
> FP32 dense tensors. It requires one or two `--expert-helper-pci` gfx1201 helpers in a HIP-enabled
> build and its external IQ4_NL Engram table (`--ngram-table`), of which opt-in
> `--ngram-ram-capacity` keeps a startup-loaded, priority-ranked subset of rows in unlocked host
> RAM (default off). Each routed record has exactly one durable copy, in a primary fixed slot, a
> helper bank slot or, when the banks cannot hold every record, a startup-pinned host tail;
> `--expert-residency` behaves as for Flash-Next. The primary retains embedding, hyper-connection
> mixing, attention, Engram injection, routing, shared experts, the head, drafting and all request
> state; a helper returns its FP32 partial rounded to BF16, which the primary adds to its unrounded
> local partial in FP32. Request state has model-defined formats: FP8 sliding-window rings and
> compressor, Engram and drafter histories in per-lane slots, and FP4 compressed-KV and index-key
> rows in its paged pool, sized by `--kv-capacity`; `--kv-dtype` is rejected. Prefill runs the exact
> forward of all 40 layers in sub-chunks of at most 4,096 tokens and is interrupted only at
> 16,384-token super-chunk boundaries. It serves one to twelve requests under the same Engine
> scheduling, retains idle lanes in VRAM for exact-prefix reuse at the current frontier, and
> supports disposable turns; it has no RAM or SSD continuation tier, idle-timeout eviction, live
> suspension or context checkpoint, and reserves output KV to completion. Its optional DSpark
> companion, converted from the base checkpoint's `mtp.*` tensors (MXFP8 matrices, MXFP4 experts,
> BF16 Markov and confidence heads), enables chain-only K1–5 speculation with lossless verification
> under the running placement's measured per-batch table; without it the identity runs without
> speculation. Reasoning effort is the model's numeric budget (`low` 50, `high` 75, `max` 100;
> `none` disables thinking). It rejects Vision, JSON-schema and grammar constraints, DFlash2, MTP,
> sparse or Sage attention and context-checkpoint options.

In "The workload is one NVIDIA primary, at most that one startup-selected helper, ...", replace
"at most that one startup-selected helper" with "at most the startup-selected helpers (one for
Flash-Next, one or two for DeepSeek-V4.1-Flash)".

### 1.2 Ownership table

Add a row:

| Module | Owns | Must not own |
|---|---|---|
| `src/targets/deepseek_v4_1_flash` | the DeepSeek-V4.1-Flash identity, binder and `LoadedModel`; its frontend (byte-level BPE tokenizer with the `joyai-llm` pre-tokenizer, the `encoding.py` chat format, reasoning effort, DSML tool-call and reasoning output semantics); its Program (Forward, State, the compressed and indexed attention schedule with source/consumer layer roles, hyper-connection mixing, Engram reader and row feeder, placement inputs and helper round shapes, DSpark); and its `EngineProgram` | Qwen3.6 frontend or family Program types, the Engine scheduler, KV-tier machinery it does not run; Ops remain in `src/ops` |

Change these rows:

- `src/core`: add "the paged external row store (O_DIRECT whole-page reads, I/O pool, set-associative
  row cache and RAM tier, with no row codec)" to *Owns*.
- New row `src/runtime/expert_offload`. *Owns*: the target-neutral expert-offload runtime, that is
  the helper set and its lifecycle, round submission and join, bank, slot and side directories,
  adaptive residency movement and its policy, mirrors and flex refill, parameterized by per-layer
  record byte classes and expert counts. *Must not own*: model mathematics, record codecs, routing
  formulas, or a scheduler of its own.
- `src/runtime`: add "the ConcurrentExecutor's frontend, prepared-prompt and output-session types,
  taken from the target instance" to *Owns*.
- `src/targets/qwen3_8_flash_next`: replace "expert residency, optional helper placement/round
  scheduling, n-gram reader" with "its expert placement inputs and helper round shapes over
  `src/runtime/expert_offload`, its n-gram row codec over the core row store".

### 1.3 Documents that change

| Document | Change |
|---|---|
| `README.md`, executable `--help` | the third identity, its artifact and companion sources, the required helpers and the Engram table |
| `docs/README.md` | links to the two new maintainer references |
| `docs/cli.md` | per-identity option tables (§1.4); repeatable `--expert-helper-pci`; `--spec dspark`; the identity's `--reasoning-effort` values |
| `docs/serving.md` | identity-dependent rejections (`response_format` with a JSON schema, `grammar`, images), `reasoning_effort` values `none`/`low`/`high`/`max`, DSML tool calls mapped onto the existing OpenAI and Anthropic tool-call schema |
| `docs/performance.md` | the methodology and results once S11 measures them |
| `docs/maintainer/concurrent-inference-architecture.md` | frontend types taken from the instance; DSpark chain rounds; lanes with model-defined state |
| `docs/maintainer/paged-kv-cache.md` | the DeepSeek pool planes, per-lane fixed slots and verify transactions (§4.2) |
| `docs/maintainer/tensor-formats.md` | admission of `GGML_IQ1_M`, `GGML_IQ2_XXS`, `GGML_IQ2_XS`, `GGML_Q5_K`, `MXFP8_E4M3` and `MXFP4_E2M1` (§11 admission record); §10's exclusion of GGUF I- and K-quants narrows to "other GGUF types" |
| `docs/maintainer/storage-layouts.md` | the IQ routed-expert record layout and the Q5_K dense layout |
| new `docs/maintainer/deepseek-v4.1-flash-model.md` | the model mathematics, dimensions and state semantics (from [MODEL], with derived verify and chunk semantics) |
| new `docs/maintainer/deepseek-v4.1-flash-artifact.md` | inventory, storage profiles, conversion, Engram tier file, DSpark companion, binding |
| `docs/maintainer/qwen3.8-flash-next-expert-helper.md`, `-adaptive-residency.md` | the moved owners (`src/runtime/expert_offload`, the core row store) |
| `include/ninfer/types.h` | `EngineOptions::expert_helper_pci` becomes a list of at most two addresses; the speculative backend enumeration gains `dspark` |

### 1.4 CLI and server options for the identity

| Accepted | Notes |
|---|---|
| `--expert-helper-pci ADDR` (repeat once for a second helper) | required; at most two; distinct full PCI addresses |
| `--expert-residency static\|adaptive` and its tuning options | as for Flash-Next, over the shared offload runtime |
| `--ngram-table PATH` | required; the identity's Engram tier file, validated by its header |
| `--ngram-ram-capacity BYTES` | opt-in RAM tier |
| `--kv-capacity`, `--max-context` (at most 1,048,576), `--max-concurrency 1..12`, `--prefill-chunk` (at most 4,096) | the recommended serve configuration is a shared pool of 1,048,576 tokens, 0.93 GB |
| `--spec none\|dspark`, `--draft-tokens 1..5`, `--adaptive-draft` | DSpark when the companion is present, otherwise off |
| sampling options, p-less at temperature 1.5 by default | unchanged semantics |
| `--reasoning-effort none\|low\|high\|max`, `--no-thinking`, `--thinking-token-budget` | `medium` and `xhigh` are rejected with `reasoning_effort_not_supported` |
| `--speculation-log`, `--expert-route-profile` | telemetry, unchanged |

Rejected with a typed startup error that names the identity: `--kv-dtype`, `--vision`,
`--context-checkpoints`, `--capture-context-checkpoint`, `--lm-head-draft`,
`--dflash-p-less-draft-temperature`, `--dflash-verify-width`, `--kv-ram-capacity`,
`--kv-ram-system-prompts`, `--kv-disk-*`, `--kv-idle-timeout`, `--kv-idle-headroom`, `--sage`,
`--xattn-tau`, `--keep-frac`, `--qsa-select-budget` and `--expert-prefill-activation`. The
identity's activation profile is fixed at A8.

Vision is deferred, not designed. The mmproj (0.97 GB BF16) and `bias_vl` are not ingested in v1;
the router uses `bias` only, and every token is a text token for Engram. Adding Vision later is a
contract change (it brings the image span's `bias_vl` routing and Engram DEAD rules, [MODEL] §5 item
26 and §6 item 32).

## 2. Artifact

### 2.1 Format admission

`docs/maintainer/tensor-formats.md` §10 currently excludes GGUF I- and K-quants. The §11 admission
trigger is met: the selected checkpoint's quality exists only in these exact codes, there is no
lossless mapping onto a registered format (Q5_K is affine, and the IQ codes are E8-lattice
codebooks), and requantization would discard the GSQ/RCO result.

| GGUF type | NInfer format | Roles | Reconstruction oracle ([FMT] §2) |
|---|---|---|---|
| IQ1_M (29) | new `GGML_IQ1_M` | routed gate/up in 16 layers, down in 28 | `w = d·(2s+1)·(grid+δ)`, with d the FP16 scattered over `scales`, a 3-bit s per 16, δ = ±0.125; exactly `(d·(2s+1)/8)·q8`, q8 ∈ {±1, ±7, ±9} |
| IQ2_XXS (16) | new `GGML_IQ2_XXS` | gate/up in 17, down in 8 | `w = d·(2·ls+1)/8·(±grid)`, grid bytes {8, 25, 43}, even-parity 7-bit signs |
| IQ2_XS (17) | new `GGML_IQ2_XS` | gate/up in 7, down in 4 | 9-bit grid index, a 4-bit scale per 16 |
| Q5_K (13) | new `GGML_Q5_K` | `attn_q_b`, `attn_output_a/b`, shared experts, `engram_kv`, `token_embd`, `output` | `w = d·sc·q − dmin·m`, q ∈ [0, 31], 6-bit sc and m per 32 |
| Q8_0 (8) | existing `W8G32_F16S` | `attn_q_a`, `attn_kv` | `w = d·q`; the converter proves that no code is −128 and that every scale is a valid W8G32 scale, and fails otherwise |
| BF16, F32 | `BF16`, `FP32` | router, compressor, indexer; norms, hyper-connection, sinks, biases, `engram_gate` | direct |
| IQ4_NL (20) | not a `.ninfer` format: the target-owned `iq4nl_row` codec of the Engram tier file (§2.5), as `int8_row` is Flash-Next's | Engram table | `w = d·kvalues[nibble]` per 32 |
| FP8 E4M3 with UE8M0 per 32×32 (DSpark) | new `MXFP8_E4M3` (one UE8M0 per 32 along K; the 32×32 block scale is replicated over its 32 rows) | DSpark dense matrices | `w = e4m3·2^(e−127)` |
| FP4 E2M1 with UE8M0 per 32 (DSpark) | new `MXFP4_E2M1` | DSpark routed experts | `w = e2m1·2^(e−127)` |

The grids (`iq2xxs_grid`, `iq2xs_grid`, `iq1s_grid`, `ksigns`), the IQ1_M δ and `kvalues_iq4nl` are
normative constants of these formats, copied into `tensor-formats.md` with the ggml revision they
come from. Each format states its exact FP32 reconstruction: all products are exact in FP32 ([FMT]
§2), and none of them is exact in BF16. The MX formats are the OCP Microscaling definitions, so
sm_120a block-scaled MMA (`kind::mxf8f6f4`, UE8M0 scales) consumes them directly.

DSpark experts in the existing `E2M1G16_E4M3FN` were rejected: they are exact only if each matrix's
E8M0 exponents fit E4M3, which is unverified ([FMT] §8 item 7), and they cost 6% more bytes. DSpark
dense matrices in BF16 were rejected: they are exact but cost twice the VRAM and draft bytes (1.13
against 0.57 GB).

### 2.2 Storage profiles

| Tensor class | Format | Storage layout |
|---|---|---|
| Routed expert e of layer L | gate/up and down in the layer's codec pair (8 pairs, [FMT] §1.4) | one record per expert: the gate\|up plane, then the down plane, in lane-swizzled SoA chunks. The codes, signs and scales are separated into 16-byte-aligned streams, so the 66-, 74- and 56-byte GGUF blocks need no misaligned loads. The IQ1_M FP16 `d` is extracted from the `scales` nibbles, which removes it from those nibbles and keeps the record's byte count. Record bytes: 7,741,440 to 10,229,760 (mean 8,598,528). The chunk geometry is fixed by the S3 kernel and documented with the Op, as `moe_experts` documents F3 ([FN]) |
| Dense Q5_K | `GGML_Q5_K` | row-major super-blocks (176 B, already 16-byte-aligned); `attn_output_a` as 8 group slices of [1024 rows × 4096 K] (the llama.cpp reshape, [FMT] §2.8 item 12) |
| `attn_q_a`, `attn_kv` | `W8G32_F16S` | the existing W8 layout (separate code and scale planes) |
| `token_embd` | `GGML_Q5_K` rows | row-major, read one row per token from mapped pinned host memory |
| `output` (head) | `GGML_Q5_K` | row-major, VRAM |
| Router, biases, hyper-connection, norms, sinks, compressor, indexer, `engram_gate` | `BF16` / `FP32` | direct |
| Model constants | `I32`/`I64` tensors | `engram.token_map` [129280], multipliers [2, 4] I64, primes and offsets [48] I64, pad id, and `kept_experts` [40, 192] I32 as provenance |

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
5. **Lossless re-layouts only**, as listed in §2.2. The conversion is offline; runtime repacking
   stays forbidden.
6. **Exactness proof.** Decode every value of every tensor from the `.ninfer` bytes and from the GGUF
   bytes with the independent oracle decoder (§6.1), and require exact equality. This covers all 72
   GB on the CPU in roughly an hour at 8 threads. Bit-exact codec agreement with gguf-py's numpy
   dequantizers is tested on 10^5 random blocks per type, plus every block of 40 sampled tensors.
7. **Output.** The artifact is about 72.1 GB, written to `ssdpool2nvme`. It is read once
   sequentially at startup (§2.6).

### 2.4 Tokenizer and chat encoding

- **Tokenizer resources** come from the GGUF metadata, stored as owning frontend resources in the
  artifact:
  - 129,280 tokens, 127,741 merges and the token types;
  - the specials: BOS 0, EOS 1, pad 2, `<｜User｜>` 128803, `<｜Assistant｜>` 128804, `<｜System｜>`
    128799, `<｜latest_reminder｜>` 128828, `<think>` 128821, `</think>` 128822 and `｜DSML｜` 128825;
  - the `joyai-llm` pre-tokenizer.

  The pre-tokenizer regex is the one in the base `tokenizer.json` (6.4 MB, revision `08c8657f`).
  llama.cpp's `llama-vocab.cpp` serves only as a cross-check. `add_bos` is false: the encoder
  inserts BOS.
- **Tokenizer oracle.** HF `tokenizers` on `tokenizer.json` must give exact id equality on a coding
  corpus. The corpus is the repository's source tree plus local agent transcripts, used locally
  only.
- **Chat encoding.** A native C++ implementation of `encoding/encoding.py` is the normative format.
  The GGUF's adapted Jinja template is not used. It covers:
  - BOS, then `[<｜System｜>Reasoning Effort: {b} (range 1-100, the higher the value, the more thorough
    the reasoning)\n\n]{system}<｜User｜>{u}<｜Assistant｜>`;
  - `<think>` (thinking) or `</think>` (chat) to open the assistant turn, and EOS to end it;
  - DSML tool declarations, calls (`<｜DSML｜ calls>`, `invoke`, `parameter`) and `<tool_result>`
    inside user turns;
  - mid-conversation system turns and `drop_thinking`.

  The product's `preserve_thinking` maps onto `drop_thinking`. The default (drop reasoning before
  the latest user turn unless tools are declared) is the encoder's own rule. The oracle is
  `encoding.py` itself, run on a fixture set of conversations; it must give exact token-id equality.
- **Output semantics.** Reasoning runs between `<think>` and `</think>`. DSML tool calls become the
  existing `OutputDelta` tool-call values, so the serving schemas stay unchanged. EOS ends the turn.
  A reasoning-budget cap emits 128822. Cycle escape and framing repair of the Qwen frontend are
  deferred: they depend on Qwen's template recovery and have no DeepSeek design yet.
- **BPE engine.** The merge engine is shared with `qwen3_6` only if the merge loop is identical: it
  moves to a frontend-neutral owner in the same change. The DeepSeek pre-tokenizer and specials
  stay target-owned.

### 2.5 Engram tier file

- **Format.** The file is `deepseek-v4.1-engram-iq4nl.bin`, version 1:
  - A 4 KiB JSON header with:
    - the format and version;
    - 768,022,850 rows of 144 B, 28 rows per 4 KiB page and a 64 B zero pad per page;
    - modules {layer 1: 384,006,168 rows from row 0; layer 14: 384,016,682 rows from row
      384,006,168};
    - the 48 heads with their primes and offsets;
    - the SHA-256 of the `.ninfer` Engram constants, which binds the pair;
    - the source shard name, size and SHA-256.
  - Then 27,429,388 pages: row r lives in page ⌊r/28⌋ at offset 144·(r mod 28). No row crosses a
    page, so each miss costs one page read.
  - A priority section of one byte per row (768 MB) at the end.
  - Total 113.1 GB.
- **Converter.** It streams shard 6 sequentially and re-reads the result for an exhaustive
  byte-equality check of every row.
- **Priority.** v1 fills the priority byte from the row's magnitude, the quantized log2 of the sum
  of its 8 FP16 block scales. Flash-Next's ranked tier uses the same kind of proxy. A corpus-count
  priority replaces it in S11. Row ids depend only on token ids ([MODEL] §6 item 32), so a CPU pass
  over local coding traffic can count real row popularity without running the model.
- **RAM tier.** `--ngram-ram-capacity` loads the highest-priority rows by streaming the whole file
  once at startup. That takes about 17 s on the SN850X and overlaps the expert upload, which reads
  from the other disk. A row-sorted file would need a 3 GB index, so the stream is the better
  trade. The capacity is split by module, with module 0 (layer 1) ranked first, because its rows
  have one layer of slack and module 1's have 13 ([FMT] §5.3 item 30).
- **Reader.** The page reader, I/O pool, set-associative row cache and RAM tier move to the core
  row store (§5.4). The IQ4_NL decode and the hash are DeepSeek-owned.

### 2.6 File placement

The downloaded and verified GGUF (shards 1–5 72.13 GB, the Engram file 110.60 GB, mmproj 0.97 GB)
is moving to `/home/battlefront/ai/deepseek-v4.1-flash-gsq-rco-coder-gguf/` on the SN850X boot disk.
Every tool in this plan reads the GGUF from that path. The SN850X had 336 GB free before the move,
so about 152 GB remain after it.

- **The tier file (113.1 GB) must live on the SN850X.** The Engram reads are random 4 KiB pages
  (794K pages/s at 64 threads, [FN] plan "N-gram read budget"). The file goes to
  `/home/battlefront/ai/deepseek-v4.1-flash-engram/` and leaves about 39 GB free.
- **The artifact (72.1 GB) goes to `ssdpool2nvme`** (620 GB free). It is read sequentially once per
  startup, which that pool serves at 5.9–6.7 GB/s with concurrent reads.
- **Disk space.** After the tier file's exhaustive check, GGUF shard 6 (110.6 GB) is needed only by
  the reference (§6.1) and llama.cpp (P6). Keeping it on the SN850X leaves the disk 98% full. Moving
  it to `ssdpool2nvme` and pointing the shard-6 link there frees that space with no runtime effect
  (D3).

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
`inference/` from the same revision, a few MB in all. All of it goes to `ssdpool2nvme`.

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

### 3.2 Precision and placement

- **Formats.** FP8 matrices become `MXFP8_E4M3`. Experts become `MXFP4_E2M1`. The Markov,
  confidence, router and norm tensors stay BF16, and the hyper-connection tensors and sinks stay
  FP32. All of it is exact. The append converter `tools/convert/deepseek_v4_1_flash/append_dspark.py`
  adds a `dspark/` namespace to the artifact, following the 27B and Flash-Next companion
  convention. A partial companion is rejected.
- **Shared tensors.** The drafter shares the target's embedding (Q5_K rows) and head (Q5_K) as
  [MODEL] §8 specifies. It reads the GGUF head, not the base FP32 head. That is the head the target
  verifies with, and the difference only moves acceptance.
- **Placement.** All of DSpark sits on the 5090, 7.93 GB in VRAM, so drafting needs no helper
  exchange.
  - In the interim layout this displaces 7.9 GB of backbone experts to the pinned host tail (§4.5).
  - In the final layout the cards have slack and it costs only primary-hot expert slots.
  - The alternative, the third-party `Lucebox-DSpark-draft-Q2K-Q4K` GGUF (4.93 GB), was rejected
    for v1: it is a lossy re-quantization without published acceptance evidence, with renamed
    tensors. It is the candidate if the interim measurement shows DSpark's VRAM costing more than it
    gains (D4).
- **Constants**, checked against `inference/model.py` and `config.json` at conversion:
  - block size 5 and noise token 128799;
  - target layers 37–39 (mean over the 4 copies of their inputs);
  - Markov rank 256, 128 experts top-3, θ 10000 without YaRN, SWA window 128;
  - the route scale 1.5, which is inferred from the shared `ModelArgs` and must be confirmed from
    [REF] code before S9 (open question Q5).

### 3.3 Draft and verify semantics

[MODEL] §8 items 41–43 govern the draft and verify semantics.

- **Draft block.** It is one parallel forward of three V4.1 blocks over [x_{t+1}, noise×4].
  - Each stage's attention covers its 128-row ring of projected target features plus all 5 block
    positions, bidirectionally within the block.
  - A sequential five-step sampler adds the Markov bias `B_i = W2·W1[y_i]` to `U_i = W_head·norm(h_i)`
    and records the proposal distribution q_i.
  - The confidence logit `c_i` is computed and logged.
- **Verification** is the existing `speculative_accept_greedy_drafts` Op: Leviathan acceptance
  min(1, p/q) with the p-less target distribution, a residual draw on rejection and one bonus token,
  so output stays exactly the target distribution. Draft temperature uses the existing per-request
  p-less proposal calibration.
- **Width policy.** v1 uses Flash-Next's measured per-batch K table with request-local step-down
  over arms K1–K5, measured for each placement. DSpark's confidence scheduler ([MODEL] §8 item 43)
  is an S11 candidate, measured against the table: Flash-Next measured and rejected a confidence
  gate for DFlash2 ([FN] plan, 2026-11-17).
- **Drafter state.** The state is the three 128-row rings, the last token and the policy and
  calibration statistics. Rings are written only for committed positions: the verify forward keeps
  the W columns of layer 37–39 features, and commit projects the accepted columns through `main_proj`
  and each stage's `wkv`. A rejection therefore needs no rollback. Prefill seeds the rings from the
  last 128 prompt positions.

### 3.4 Without DSpark until it works

The identity runs without speculation (`--spec none` behavior) until S9 qualifies DSpark. An n-gram
or prompt-lookup drafter would be a second, superseded path with no product future: AGENTS.md
forbids building it, and its acceptance under p-less sampling at temperature 1.5 is low. Expected
speed (§7): about 140 (interim) and 158 (final) tok/s at C1 without DSpark, and about 196 and 233
with it at the middle acceptance case.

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

1. **Engram (L ∈ {1, 14}).** Gather the 24 IQ4_NL rows per column (host-hashed, §4.4), decode them to
   e ∈ R^6144, then `[k_0..3, v] = engram_kv · e` (Q5_K, 6144 → 25,600). Apply the per-copy gate
   g_j = σ(sign(dot)·√max(|dot|, 1e-6)) and set X_j += g_j·v.
2. **H_attn(X).** The F32 GEMV 24 × 20,480 with the global RMS, then sigmoid pre/post and the
   20-pass Sinkhorn comb. It runs on a forked stream: only `post` and `comb` (after attention) and
   `a_pre` (for the FFN) consume it, so it leaves the critical path.
3. **Attention input.** x = attn_norm(hc_pre(X, pre_prev)), where pre_prev is e0 at layer 0 and the
   previous layer's f_pre otherwise.
4. **Projections.**
   - qr = q_norm(W_qa·x) with Q8_0, then q = W_qb·qr with Q5_K, as [64, 512]. Interleaved RoPE
     rotates dims 448–511.
   - kv = kv_norm(W_kv·x) (Q8_0), with RoPE, then the FP8 E4M3/UE8M0-per-32 state codec. The row is
     written to the lane's ring slot `p mod 256`.
5. **Source layers (2, 8, 14, 20).**
   - The compressor runs at ratio 2 (FP32 per-channel softmax over the pair, with the pending
     half-group) or ratio 1, followed by `compressor.norm`.
   - The index key is `k_norm(W_k·latent)`, with RoPE at position i·r and the MXFP4 state codec.
   - The main KV gets RoPE at i·r and the E2M1/E4M3-per-16 state codec.
   - Both rows are written to the lane's page row ⌊p/r⌋.
6. **Index layers (2, 8, 14, 20, 24, 28, 32, 36).**
   - iq = W_iqb·qr with RoPE and the MXFP4 codec. The weights are w = W_proj·x·128^−½·32^−½.
   - Scores are Σ_h ReLU(iq_h·ik_i)·w_h over the visible keys.
   - Layer 20 also selects 8-position blocks (block max, the newest block pinned, top 2,048) into a
     candidate pool of up to 16,384 positions. Layers 24–36 score only inside that pool.
   - Top-k is min(512, visible) and sorted. Consumer layers reuse the latest source's KV and the
     latest index layer's top-k.
7. **Sparse core.** 64 heads × 512 against [SWA rows ‖ top-k compressed rows] with K = V, the scale
   512^−½ and the learned sink in the denominator. The output gets the inverse RoPE at p.
8. **Output projection.** `W_oa` as 8 groups of [1024 × 4096] (Q5_K), then `W_ob` (Q5_K). Then
   X' = hc_post(out, X, a_post, a_comb).
9. **H_ffn(X')** runs on the forked stream. y = ffn_norm(hc_pre(X', a_pre)).
10. **Router.** BF16 weights with FP32 accumulation; s = √softplus(W_g·y); idx = top6(s + bias); the
    weights are s/Σs·1.5. Partition the routes by side.
11. **MoE.**
    - The helper rounds go out first (§4.5).
    - The 5090 runs the shared expert (Q5_K, clamped SwiGLU) and its local and host-tail experts.
    - The join adds the helper partials (BF16) to the FP32 local partial.
    - X'' = hc_post(moe, X', f_post, f_comb).
12. **DSpark features.** At L ∈ {37, 38, 39}, the mean of the 4 copies of the layer input (the
    existing `stream_mean` Op) is captured per column when DSpark is active.

After layer 39 the head runs: logits = W_out·RMSNorm(hc_pre(X_40, f_pre of layer 39)), in FP32 over
129,280 ids, followed by sampling, logprobs and acceptance.

**Graphs.** Decode and verify run as CUDA Graphs captured per (B, W) arm that the running
placement's table measures. The helper rounds use prequeued HIP graphs per round shape, as in
Flash-Next. A forward has about 32 nodes per layer, about 1,300 in all, so PDL and launch fusion
matter: about 0.6 µs per node, per Flash-Next's measurement.

**Chunked prefill.** It runs in 4,096-token sub-chunks inside a 16,384-token super-chunk.
- SWA uses the sub-chunk's own rows plus the ring's previous 127 rows.
- Ratio-2 groups complete inside the sub-chunk from the pending state. The index and main rows of
  the sub-chunk are written before its index scoring, so causal visibility is per column.
- Indexer scoring at long context is the dominant prefill FLOP at 64K and above (about 1.8 GFLOP
  per token at 64K, [MODEL] §11 item 56). It runs on the 5090's FP4 tensor cores exactly, because
  index Q and K are both MXFP4 state values (§5.2).

### 4.2 State and KV layout

**Paged pool** (`PagedKVPool`, P = 64 positions per page, one block-table row per lane):

| Plane (per page) | Rows | Row bytes | Bytes |
|---|---|---|---|
| Main KV, sources 2, 8, 14 (r = 2) | 3 × 32 | 288 (256 B E2M1 codes + 32 B E4M3 scales per 16) | 27,648 |
| Main KV, source 20 (r = 1) | 64 | 288 | 18,432 |
| Index K codes, sources 2, 8, 14 / 20 | 3 × 32 + 64 | 64 | 10,240 |
| Index K scales (UE8M0 per 32) | 3 × 32 + 64 | 4 | 640 |
| **Page** | | | **56,960 B = 890 B/token** |

The index codes and scales are separate planes, so every row stays 16-byte-aligned. A
1,048,576-token shared pool is 0.93 GB. `auto` capacity keeps its contract
(`max_concurrency × max_context`); the recommended serve setting is an explicit 1,048,576-token
pool.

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
rollback. The same holds for compressed rows: row i becomes visible only at p ≥ (i+1)·r − 1, so a
row written by a rejected column is overwritten before it is ever read.

**Compressor transaction.** The forward writes the pending (kv, score) candidate after each even
position into a per-column workspace. `commit_prefix(a)` copies the candidate of the frontier if the
frontier leaves a half-group, and clears pending otherwise. This mirrors Flash-Next's per-column GDN
snapshot commit (`verify_impl.h`). The Engram history commits the same way, and selections are
stateless.

**Retention and forks.** An idle lane keeps its slot and pages. Exact-prefix reuse at the current
frontier needs nothing else, because the state is exactly the stream's. A disposable turn forks the
slot (5.6 MB) and copies the pages into independent allocations, as Flash-Next forks. There are no
rewrite or occupy checkpoints in v1.

### 4.3 Prefill policy

| | Exact full forward (recommended) | Decoder bounded replay ([MODEL] §7 item 38) |
|---|---|---|
| What runs | all 40 layers for every prompt token | layers 0–19 plus layer 20's compressor and index K for all tokens; layers 20–39 only for the last 128 prompt tokens, with SWA truncated to the replay segment |
| Exactness | equals the reference and llama.cpp | an approximation that [TR] says was adapted in post-training; [REF] does not implement it |
| Prefill work | 16 B active params per token | about 8 B per token; up to about 1.8× prefill throughput |
| Decode | unaffected | unaffected |
| Retention and reuse | a lane's state equals the stream's; prefix reuse is exact | the state after replay differs from decode-only continuation; reuse semantics need their own definition |
| Qualification | the oracle and the llama.cpp comparison apply directly | needs its own quality evidence (none is published for V4.1) |

**Recommendation: exact full forward in v1.**
- It matches the oracle and llama.cpp, on which the published evaluations ran.
- It keeps exact-prefix retention well defined.
- Decode, which is the goal, is unaffected either way.

Bounded replay could later become an opt-in `--prefill-mode` with its own qualification. The
choice is user decision D1.

Estimated exact prefill (model, unmeasured): 4–7K tok/s at 4K–32K. The bounds are the 5090
compute of 0.3–0.5 s per 4,096 sub-chunk and the interim x4 helper link: 23.6 MB of A8 activations
up and 42 MB of BF16 partials down per layer and sub-chunk, 10 ms per layer at 6.5 GB/s. The link
overlaps with the next sub-chunk, as Flash-Next's two-entry DMA ring does.

### 4.4 Engram reader and RAM tier

- **Hashing on the host** ([MODEL] §6 item 32). The host maps ids through `token_map` and applies
  the DEAD/pad rule (pad = map[2] = 2 before the sequence start). It computes the rolling XOR products
  in u64 with the layer multipliers, then `row = (r mod prime) + offset` for 24 columns per module.
  The integer oracle is `engram.py`, and the result must be exactly equal.
- **Gathering.** A row feeder over the core row store (§5.4), structured like Flash-Next's
  `PleRowFeeder`:
  - Prefill prefetches the next sub-chunk's rows while the current one computes, about 196,608 row
    reads per 4,096 tokens before the cache.
  - Decode gathers 48 rows per column after sampling, overlapped with layer 0.
  - Verify gathers the draft columns' rows between the draft graph and the verify graph, as
    Flash-Next's draft-column gather does (`plans/flash-next-ngram-gather.md`).
  - Rows land in a pinned staging buffer that the graph's Engram kernels read; the kernels decode
    IQ4_NL with a 16-entry table.
- **Exposed latency.** Layer 1 needs module 0's 24 rows after about one layer (about 150 µs at C1).
  The RAM tier and module-0 priority exist for that. Layer 14's rows have 13 layers of slack.
- **RAM budget** (shared host, 124 GB, about 30 GB used by other services, and a 20 GB floor with a
  helper): about 24 GiB in the interim layout, which pins about 16 GB of expert tail, and about 40
  GiB in the final one, with no tail. The serve configuration is user decision D5.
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

**Placement.** The VRAM budget assumes the recommended 1M-token pool:

| Item, GB | 5090 interim | R9700 #1 | Host (pinned) interim | 5090 final | R9700 #2 (x8) | R9700 #1 (x4) |
|---|---|---|---|---|---|---|
| Context and reserve | 1.0 | 1.0 | | 1.0 | 1.0 | 1.0 |
| Dense (without `token_embd`) | 5.63 | | | 5.63 | | |
| `token_embd` (mapped rows) | | | 0.46 | | | |
| KV pool (1M tokens) + 24 lane slots | 1.06 | | | 1.06 | | |
| Workspace and graphs | 1.5 | 0.5 | | 1.5 | 0.5 | 0.5 |
| DSpark | 7.93 | | | 7.93 | | |
| Routed experts | **17.2** | **32.8** | **16.0** | **17.2** | **32.8** | **32.8** (16.8 of slack over all records) |

- **Without DSpark,** the interim 5090 holds 25.1 GB of experts and the host tail falls to 8.1 GB.
- **Initial placement.**
  - The hottest experts by route profile go to the 5090's fixed slots, the next to the helper bank,
    and the coldest to the tail. The two-helper layout puts the warmer half on the x8 card.
  - The initial counts come from the S0b routing-skew measurement on real coding prompts and later from
    `--expert-route-profile` traffic. DeepSeek's bias-balanced routing makes concentration lower
    than Qwen's: risk R1.
- **Rounds.**
  - Per layer, the primary packs the columns that route to each helper. A column costs 5,760 B of
    int8 activations with FP32 scales per 32. The primary posts them through the existing mapped
    mailbox, and each helper returns BF16 partials of 10,240 B per column.
  - Decode and verify use the prequeued per-round HIP graphs. Prefill uses the two-entry DMA ring
    per 4,096 sub-chunk.
  - From C4 up, rounds use Flash-Next's lane-split pipelining (expert-helper §12) to overlap one
    half's helper work with the other half's attention.
  - Failures poison the Engine with no fallback, as in Flash-Next.
- **Adaptive residency.** `--expert-residency adaptive` reuses Flash-Next's mechanism, moved into
  `src/runtime/expert_offload`: same-class exchanges at settled boundaries, driven by
  volume-decayed counts.
- **Mirrors.** Mirrors on the second R9700's slack and in the 5090's flex slots arrive with S10.
  They balance the two helpers by routing a mirrored expert to the less-loaded side.

### 4.6 Retention, tiers and checkpoints in v1

| Flash-Next feature | v1 | Reason |
|---|---|---|
| C1–C12 Engine scheduling, FIFO ingress, compact batches, prefill interruption at super-chunk boundaries, spare-lane short prefill | yes | the Engine is shared |
| Retained idle lanes, exact-prefix reuse at the current frontier | yes | 890 B/token: a 64K conversation is 58 MB |
| Disposable turns (`cache_write: false`) | yes | fork is 5.6 MB plus page copies |
| Reasoning-token budgets | yes | the close id 128822 |
| Cycle escape, framing repair | deferred | Qwen-template-specific recovery |
| Saved rewrite/occupy checkpoints | deferred | no DeepSeek design; full re-prefill is the fallback behavior |
| RAM tier, SSD tier, idle-timeout eviction, live suspension, funded output windows | no | the 1M-token pool is 0.93 GB, so VRAM retention holds about 16 retained 64K conversations; revisit only if retained-lane slots, not KV, become the limit |
| KV extents lent to the expert cache (flex slots) | deferred to S11 for the interim layout | records come in 8 byte classes; the final layout has no tail |
| Adaptive residency | yes, after the offload extraction | shared mechanism |
| Mirrors | S10 | value appears with two helpers |
| Speculation log, route-profile telemetry | yes | unchanged contracts |

## 5. Ops and kernels

### 5.1 New Ops and their oracles

Every Op follows `docs/maintainer/op-development.md`: a contract in `include/ninfer/ops/`, an
implementation in `src/ops`, an independent naive FP64 oracle in its test (exact oracles for codecs
and index transforms), and real model shapes.

| Op | Contract | Oracle and criterion |
|---|---|---|
| `linear` codec `GGML_Q5_K` (A8, A16) | y = W·x with Q5_K weights, K ∈ {1280, 2304, 4096, 5120, 6144, 8192}, all model N; FP32 or BF16 out | FP64 decode-and-matmul from the stored codes; relative error bound for the A8 profile (activation int8/32) and the A16 profile |
| `linear` codec `W8G32_F16S` A8 at K = 5120, N ∈ {512, 1280} | existing format; the A8 route is added if missing | same |
| `grouped_linear` | 8 independent [1024 × 4096] Q5_K blocks over 8 contiguous 4096-slices | FP64 per group |
| `embedding` codec `GGML_Q5_K` | row gather from mapped host rows | exact FP32 decode |
| `iq_clamped_experts` (CUDA) and `iq_clamped_experts_helper` (HIP, partial) | y_t = Σ_s W2_{e_s}(w_s·SiLU(min(G x, 10)) ⊙ clamp(U x, ±10)); d = 5120, i = 2304; codecs IQ1_M/IQ2_XXS/IQ2_XS per matrix; geometry instances (192 experts, top-6) and, for DSpark, (128, top-3) with `MXFP4_E2M1` | FP64 from the decoded codes; A8 criterion; helper partial against the same oracle after its BF16 rounding |
| `mhc_coefficients` | m = (hc_fn·flat(X))·rsqrt(mean(flat(X)²) + 1e-20); pre = σ(m·s0 + b) + 1e-6; post = 2σ(...); comb = Sinkhorn(20) | FP64; criterion on pre/post/comb |
| `mhc_pre_rmsnorm` | Σ_j a_j X_j then RMSNorm (eps 1e-20) to BF16 | FP64 |
| `mhc_post` | X'_k = post_k·f + Σ_j comb[j,k]·X_j | FP64 |
| `rope_interleaved_tail` (forward and inverse) | interleaved pairs on the trailing 64 dims; θ 160000 with the YaRN ramp (layers 2–39), θ 10000 without (0, 1, DSpark); position j·r for compressed rows | FP64 |
| `swa_kv_append` | kv_norm, RoPE, FP8 E4M3/UE8M0-32 codec, ring write at p mod 256 | exact codec oracle (scale 2^⌈log2(max(amax, 1e-4)/448)⌉, RNE, saturation per Q1) |
| `kv_compress` | ratio-2 softmax pooling with pending state, or ratio 1; norm; index K (k_norm, RoPE, MXFP4 codec) and main KV (RoPE, E2M1/E4M3-16 codec); paged write; per-column pending candidates | FP64 latent, then exact codec oracle |
| `index_scores` | Σ_h ReLU(iq_h·ik)·w_h over visible rows, MXFP4 inputs | FP64 on the decoded state values; exact for the FP4-MMA route up to FP32 accumulation order |
| `index_topk` (adapted from `qsa_index_select`) | sorted top-k (k = min(512, visible)) per column, optionally restricted to a pool | set equality, with tolerance only where the oracle's k-th and (k+1)-th scores are within the route's score error |
| `candidate_blocks` | block max over 8 positions, pinned newest block, top 2,048 | the same rule |
| `sparse_mqa_attention` | 64 heads × 512, K = V rows from a per-column window segment plus an index list, scale 512^−½, sink in the denominator, invalid slots excluded; DSpark instance: ring rows plus 5 bidirectional block rows | FP64 from the dequantized state rows |
| `sqrt_softplus_route` | the score, bias top-6, normalization × 1.5 | FP64; selection compared outside near-tie margins |
| `engram_inject` | the IQ4_NL row decode and the per-copy gate update ([MODEL] §6 item 33); the Q5_K `engram_kv` projection runs through `linear` | FP64 |
| `dspark_draft_sample` | five sequential steps: logits_i = U_i + W2·W1[y_i]; p-less proposal at the calibrated temperature; records q_i and c_i | FP64 logits; sampling exact under a fixed RNG stream |
| `linear` codec `MXFP8_E4M3` | DSpark dense; block-scaled A8 MMA (MXFP8 activations, the reference profile) and A16 decode | FP64 |

### 5.2 Kernel strategy

All GGUF integer codes are exact as int8 (IQ1_M after the 8(g+δ) rewrite, IQ2 grid points ±{8, 25,
43}, Q5_K q ∈ [0, 31]). FP8 cannot represent 25 and 43, and the block-scaled FP4 MMA cannot
represent this alphabet ([FMT] §3.3). Int8 is therefore the exact tensor-core operand. Activations
are quantized to int8 per 32 with an FP32 scale. Q5_K's min term also needs the per-32 activation
sum. One kernel structure serves every T: weights are M, K steps are 32, tokens are N.

| Codec | sm_120a decode band (T ≤ 16) | sm_120a wide T, prefill | gfx1201 T ≤ 4 | gfx1201 T > 4, prefill |
|---|---|---|---|---|
| IQ2_XXS | grid (2 KiB) in shared memory; register decode into s8 A fragments; `mma.sync m16n8k32 s8`, one scale per 32 per K step | same kernel, N tiles 64–128 | grid in LDS; `v_dot4_i32_iu8` with int8 activations (SIMT) | `wmma_i32_16x16x16_iu8` |
| IQ2_XS | grid 4 KiB; scale per 16, so `m16n8k16 s8` or a split accumulator | same | SIMT dot4 | iu8 WMMA, two 16-K halves |
| IQ1_M | `iq1s_grid_gpu` 8 KiB; exact q8 = 8(g+δ), so the δ correction disappears; scale per 16 | same | SIMT dot4 | iu8 WMMA |
| Q5_K (dense, 5090 only) | q in s8 fragments; per-32 scale d·sc; min term dmin·m·Σa from precomputed activation sums; `m16n8k32 s8` | same | n/a | n/a |
| Q8_0 as W8G32 | existing W8 route at A8, or the same int8 MMA | same | n/a | n/a |
| BF16 router, compressor, indexer projections | existing BF16 projection, FP32 accumulation | same | n/a | n/a |
| F32 `hc_fn` (24 × 20,480) | SIMT FP32 GEMV fused with the RMS and the Sinkhorn epilogue | the same per column | n/a | n/a |
| Index Q·K (MXFP4 state) | `kind::mxf4nvf4` block-scaled MMA with UE8M0 per 32: exact products, FP32 accumulation | same | n/a | n/a |
| Sparse core (FP4/FP8 state rows) | decode rows to BF16 in shared memory (exact); BF16 MMA, 64 heads as M, split-KV over 640 rows | prefill tiles over queries | n/a | n/a |
| MXFP4 experts and MXFP8 dense (DSpark) | `kind::mxf8f6f4` block-scaled MMA, E4M3 activations with UE8M0 per 32 | same | n/a | n/a |
| IQ4_NL Engram rows | 16-entry table in the gather kernel | same | n/a | n/a |

Bandwidth targets. These are acceptance floors; the `tools.kdev` bound classifier confirms each one
before code ([FMT] §3.3–3.4):

| Kernel | Device | T = 1 | T ≥ 8 |
|---|---|---|---|
| IQ experts | 5090 (1,792 GB/s) | ≥ 65% (1.16 TB/s) | ≥ 80% |
| Dense Q5_K and Q8_0 | 5090 | ≥ 80% (1.43 TB/s) | ≥ 85% |
| IQ experts | R9700 (640 GB/s; 620 GB/s measured random-record roof) | ≥ 65% (415 GB/s) | ≥ 75% |
| DSpark MXFP4 and MXFP8 | 5090 | ≥ 70% | ≥ 80% |
| Sparse core | 5090 | ≤ 8 µs per layer at C1 | |

Register pressure is the main kernel risk. Flash-Next's F3 C=16 gate|up schedule sits at 214
registers; the IQ grid gather adds about 4 per 8-weight group. S3 starts from the Flash-Next tile
skeleton and re-tunes C.

### 5.3 Flash-Next Ops: re-parameterized, not copied

Op ownership follows the mathematical contract, so no Flash-Next Op is copied.

| Flash-Next piece | Treatment |
|---|---|
| `moe_experts` grouping, job claim, persistent grid and deterministic merge (`moe_group_kernel`, the tile skeleton) | the target-neutral parts move to a shared kernel header in `src/ops/kernel/`, parameterized by expert count, top-k, d and i; both expert Ops use it. Flash-Next's `moe_experts` keeps its own contract (unclamped, its codecs) |
| `moe_expert_cache` admit/fill, `moe_expert_partition`, the helper partial/join contract | re-parameterized by record byte class, expert count, top-k and hidden width |
| `qsa_index_select` radix top-k (8-CTA cluster, budget 512) | becomes `index_topk` over positions with an optional pool mask; QSA keeps using it over its 4-token blocks |
| `sample`, p-less, `speculative_prepare_verify_inputs`, `speculative_accept_greedy_drafts`, `token_logprobs` | reused with token domain 129,280 |
| `stream_mean` | reused for DSpark features |
| `embed_gather`, `rmsnorm`, `bf16_projection`, `linear` | reused with new codec instances |
| HIP mailbox, `hip_device`, `expert_mailbox*` in `src/core` | reused unchanged; packets are width-parameterized |
| `ple_inject`, the GDN Ops, QSA attention, `hyper_connection` | not used (different mathematics) |

### 5.4 Extractions done with this target

AGENTS.md forbids duplicated logic, and a second target needs the same mechanisms. Three
extractions therefore land, each with Flash-Next moved onto it in the same series. Their gate is
Flash-Next's helper Engine suite with exact output equality and no speed change beyond noise.

1. **`src/runtime/expert_offload`.** Helper set, round submission and join, bank and slot
   directories, residency movement and policy, mirrors and flex refill. It starts from Flash-Next's
   `impl/runtime/expert_*` and from the dropped two-instance work on `flash-next-dual-helper` (17
   commits: `ExpertHelperSet`, the shared HIP host registration, the helper-side join; for example
   `0c4df0ac8`, `2ae8d9283`), which become the two-helper base.
2. **Core paged row store.** It comes from Flash-Next's `impl/ngram_table.*` without the `int8_row`
   codec.
3. **Executor frontend types.** `ConcurrentExecutor` names `qwen3_6::Frontend` and `OutputSession`
   directly (34 sites) and `Engine::Impl::frontend()` returns the Qwen type. Both take the types
   from the target instance through a closed variant over the concrete frontends; there is no
   virtual plugin interface. `src/serve` and `apps/cli` are already target-neutral.

## 6. Correctness

### 6.1 Independent reference: `tools/reference/deepseek_v4_1_flash/`

- **Implementation.** Python 3.11 with numpy, run under `python3 -I`. It is written from [REF]
  `model.py`, `kernel.py` and `engram.py` and from the ggml dequantization formulas, and it shares no
  code with production.
  - `gguf_read.py` is the metadata and tensor index reader.
  - `codecs.py` holds exact decoders for IQ1_M, IQ2_XXS, IQ2_XS, Q5_K, Q8_0, IQ4_NL, MXFP4 and
    MXFP8, cross-checked bit-exactly against gguf-py on random and sampled real blocks.
  - `state_codecs.py` holds the FP8 SWA, E2M1/E4M3-16 and MXFP4 state quantizers.
  - `engram.py` hashes the rows; its cross-check is the GGUF's `ple.*` constants, already matched in
    [MODEL] §6 item 32.
  - `forward.py` and `dspark.py` are the model and the drafter.
- **Numerics.** The reference evaluates the logical formulas from the decoded weights in FP64, with
  the persistent state codecs applied as specified state. It does not apply [REF]'s
  activation-quantization profile (FP8 per 32 before every GEMM, FP8 before `wo_a`): that is an
  implementation profile, not state ([MODEL] §3 item 22), and production and llama.cpp are each
  measured against the exact formula.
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
  roughly 15–30 minutes at 8 threads. The long panel of 40K tokens is about 1.3 PFLOP. It runs in
  FP32 (numpy sgemm with FP64 reductions in norms, softmax and scores), which AGENTS.md allows for a
  naive oracle: about 2–3 hours, once per qualification.
- **Routes.** The reference also writes the routes per token and layer. They are the S0b route counts
  that seed the initial placement.

### 6.2 Panels and gates

| Panel | Content | Gate |
|---|---|---|
| P1 codec | every tensor of the artifact decoded from both files (§2.3 item 6); the tier file byte check | exact |
| P2 Op | each Op of §5.1 against its oracle at the real shapes, T ∈ {1, 2, 4, 6, 8, 12, 16, 24, 36, 48, 72, 4096}, every codec pair; compute-sanitizer memcheck and racecheck on kernels with shared-memory staging; HIP numerical tests on the R9700 | each Op's named criterion; sanitizer clean |
| P3 model, short | teacher-forced 8 × 1,024 tokens of coding text (agent transcript slices and source code) against the FP64 reference | below |
| P4 model, long | one 40K-token coding sequence (exercises ratio-2 groups, the 16,384-position candidate pool restriction at layers 24–36 and the 512 top-k) against the FP32 reference | below |
| P5 route invariants | chunked prefill against decode; sub-chunk sizes 512/4,096; B = 2, 4, 12 batched against solo; graph against eager (bit-identical); verify of W columns against W sequential decodes; helper on one card against mirrors on the other; retained-lane reuse and fork against fresh prefill | Flash-Next's rules: bit-identity where the route is the same, route-floor envelope otherwise |
| P6 llama.cpp | the same P3/P4 token streams through llama.cpp ≥ b11870 (CUDA build, experts in host RAM via `--n-cpu-moe`, the same six shards), logits saved with `llama-perplexity --kl-divergence-base` | it sets the comparison KL |
| P7 DSpark | drafter Ops against `dspark.py`; the lossless test of the accept Op (the existing distribution test); acceptance per hop on P3 under p-less 1.5 | exact distribution test; acceptance recorded |
| P8 task check | LiveCodeBench v6, a 100–200 problem subset at effort 50, served through the HTTP server | within the binomial interval of the card's 88.57 (D8) |
| Engine and serving | Engine tests with the real artifact; OpenAI and Anthropic schema tests for DSML tool calls, effort values and rejections | pass |

**Model gate** (P3 and P4). Pass when NInfer's mean KL(oracle‖NInfer) ≤ 1.10 × llama.cpp's mean
KL(oracle‖llama.cpp), its p99 ≤ 1.25 × llama.cpp's p99, and its top-1 agreement ≥ llama.cpp's
minus 0.5 points. Where llama.cpp's KL is below the panel's resolution, the gate is the route-floor
envelope instead: KL against the oracle within the KL between NInfer's own prefill and decode
routes. Flash-Next adopted that rule after a threshold set below panel resolution failed (phase C,
2026-11-18). Comparison with the published base numbers (SWE-bench Verified 81.20 base and 77.00
Coder; LiveCodeBench v6 89.71 and 88.57, at effort 50) is P8 only. NInfer does not run SWE-bench:
AGENTS.md relies on publisher evidence for model quality.

## 7. Speed model

### 7.1 Assumptions

All values are estimates from the round model below, which the tables evaluate; S0b measures the
routing skew and S2–S4 measure every rate before S7 relies on them.

- **Dense.** 5.63 GB per round (every dense tensor except `token_embd`, read once at any T) at 1.43
  TB/s: 3.93 ms, of which 2.70 ms is before the MoE (attention projections, `hc_fn`, router) and
  the rest is the shared expert and the head.
- **Experts.** Records average 8.6 MB. The distinct experts per layer are 192(1 − (1 − d_lane/192)^C),
  where d_lane = 192(1 − (1 − 6/192)^(1+0.6(W−1))), which assumes uniform routing with correlated
  verify columns. This is pessimistic if coding traffic concentrates.
- **Rates.** 5090 experts run at 1.2 TB/s, R9700 experts at 0.45 TB/s and host-mapped reads at 45
  GB/s (Gen5 x16).
- **Lookup shares** (5090 / helpers / host). Interim with DSpark: 50% / 47% / 3%. Interim without:
  55% / 43% / 2%. Final with DSpark: 45% / 35% (x8) + 20% (x4). Final without: 52% / 30% + 18%.
- **Exchange.** 25 µs per layer exchange on x8 and 30 µs on x4 (Flash-Next measured 17–37 µs on
  x4). The payload is 5.76 KB up and 10.24 KB down per column that touches the helper. Links run at
  6.5 GB/s on x4 and 26 GB/s on x8.
- **Overlap.** From C4 up, lane-split pipelining gives a round of max(5090 busy, helper busy) ×
  1.07. Below C4 the per-layer critical path is serial.
- **Fixed costs.** 10 µs per layer of launch overhead, 20 µs per column of attention core, mHC and
  sampling compute, and 18 MB per lane of KV and indexer reads at 32K context.
- **DSpark draft.** 3 stages × (127 MB attention + 35 MB shared + distinct experts of 18.8 MB) +
  `main_proj` + the head + 5 Markov steps, at 1.43 TB/s, plus 0.4 ms latency.
- **Acceptance.** Per-hop α = 0.55 / 0.70 / 0.80, so τ(K5) = 2.1 / 2.9 / 3.7 tokens per verify. The
  low case reflects p-less sampling at 1.5 and a drafter trained against the unpruned target.
  [DSPARK] reports τ 3.1–6.2 at temperature 1 with block 7 on Qwen3. The best arm per C is taken,
  including K0 with DSpark resident.
- **Flash-Next reference.** C1 250 and C12 1000 tok/s (the user's p-less figures). C4 and C8 are
  554 and 612, from the 2026-11-20 helper-placement table (greedy, an older build).

### 7.2 Decode throughput (aggregate tok/s)

| C | Flash-Next | Interim K0, no DSpark loaded | Interim DSpark (α .55 / .70 / .80) | Final K0, no DSpark loaded | Final DSpark (α .55 / .70 / .80) |
|---:|---:|---:|---:|---:|---:|
| 1 | 250 | 144 | 159 / **196** / 238 | 164 | 185 / **233** / 288 |
| 4 | ≈554 | 324 | 294 / **335** / 391 | 477 | 475 / **475** / 541 |
| 8 | ≈612 | 417 | 375 / **422** / 502 | 633 | 555 / **572** / 683 |
| 12 | 1000 | 476 | 425 / **498** / 611 | 697 | 608 / **672** / 832 |

- **Weighted by decode time share** (C1 62%, C2–C4 22% at the C4 row, C5–C10 12% at the C8 row,
  C11–C12 4%) at α = 0.70: the final layout with DSpark is about **0.90** of Flash-Next and the
  interim layout with DSpark about **0.72**.
- **Without speculation:** final 0.63 and interim 0.58 at C1, which is not acceptable for the C1-heavy
  traffic.
- **DSpark's VRAM matters at high C.** At C8 and C12 the final layout without DSpark (633 and 697)
  beats DSpark at α ≤ 0.70, because DSpark's 7.9 GB displaces hot expert slots. C1–C4 carry 84% of
  the decode time, so DSpark stays resident by default.

### 7.2a DeepSeek with two helpers against today's Flash-Next with one

This is the comparison the user asked for: the final DeepSeek layout (5090 at Gen5 x8, R9700 #2 at
Gen5 x8, R9700 #1 on the chipset x4, DSpark resident) against Flash-Next as it serves today (5090
at Gen5 x16, one R9700, DFlash2, p-less 1.5).

| C | Flash-Next, one helper | DeepSeek, two helpers, DSpark α .55 / .70 / .80 | Ratio at α .70 | DeepSeek, two helpers, no speculation |
|---:|---:|---:|---:|---:|
| 1 | 250 | 185 / 233 / 288 | 0.93 | 158 |
| 4 | ≈554 | 475 / 475 / 541 | 0.86 | 475 |
| 8 | ≈612 | 555 / 572 / 683 | 0.93 | 555 |
| 12 | 1000 | 608 / 672 / 832 | 0.67 | 608 |
| Time-share weighted | 1.00 | 0.78 / 0.90 / 1.10 | **0.90** | 0.71 |

The weights are C1 62%, C2–C4 22% (the C4 row), C5–C10 12% (the C8 row) and C11–C12 4%. The C4 and
C8 Flash-Next cells are older greedy figures, so their ratios are optimistic; S11 re-measures both
engines with the same `serve_bench.py` panel. The C12 gap is structural. The R9700s must stream
about three quarters of a round's distinct experts, at a combined 0.9 TB/s, while Flash-Next's
records are a quarter of the size.

**The interim numbers depend on routing skew.** The table below gives the interim one-helper layout
with DSpark (tok/s at K0 / best arm at α = 0.70), by the share of lookups that falls on the coldest
24% of expert bytes, which sit in the pinned host tail. The 5090 and helper shares move with it.

| Tail share of lookups | 5090 / R9700 share | C1 | C4 | C8 | C12 |
|---:|---|---:|---:|---:|---:|
| 1% (strong skew) | 55% / 44% | 143 / 202 | 377 / 377 | 435 / 452 | 474 / 523 |
| 3% (assumed in §7.2) | 50% / 47% | 140 / 196 | 294 / 335 | 375 / 422 | 425 / 498 |
| 8% | 40% / 52% | 114 / 141 | 190 / 210 | 223 / 254 | 245 / 298 |
| 24% (uniform routing) | 30% / 46% | 63 / 71 | 83 / 90 | 92 / 105 | 99 / 120 |

Uniform routing would make the one-helper interim layout unusable: every C would run below 125
tok/s. That is why stage S0b measures the skew before any interim placement work. If S0b finds a
tail share above 6%, the interim layout drops DSpark, which halves the tail to 8.1 GB, and the DSpark
work waits for the second card (D4).

### 7.3 Where the time goes

Final layout, K0 rounds, ms per round:

| | C1 | C4 | C8 | C12 |
|---|---:|---:|---:|---:|
| Dense before the MoE (attention projections, `hc_fn`, router) | 2.70 | 2.70 | 2.70 | 2.70 |
| 5090 MoE branch (shared expert plus local experts) | 1.45 | 3.63 | 6.24 | 8.53 |
| Busiest helper branch (exchange, wire, R9700 experts) | 2.63 | 7.21 | 12.70 | 17.54 |
| Head and sampling | 0.37 | 0.37 | 0.37 | 0.37 |
| **Round** | **6.32** | **8.42** | **14.42** | **19.73** |
| DSpark draft (when speculating) | 1.74 | 3.03 | 4.32 | 5.27 |
| Distinct expert bytes per round | 2.06 GB | 8.0 GB | 14.8 GB | 21.0 GB |

- **Dense bytes** (5.63 GB) dominate C1, where 70% of the bytes are dense ([FMT] §3.1). From C4 up
  the round is bound by R9700 bandwidth: both helpers together give 0.9 TB/s against the 5090's
  1.2. The 5090 can hold only 26% of the expert bytes, so the helpers must stream about three
  quarters of a round's distinct experts.
- **Engram.** 48 rows per column (6.9 KB device side). With RAM-tier hits it is about 0.1 ms
  exposed at C1, and without a tier up to about 0.2 ms (an SSD read lies between sampling and layer
  1).
- **Indexer and KV per lane** (key-scan reads plus the 8.3 MB of SWA and selected rows; [MODEL] §7
  item 37):

  | Context | Reads per lane per round | Time at 1.43 TB/s |
  |---|---|---|
  | 4K | 10 MB | 7 µs |
  | 32K | about 18 MB | 13 µs |
  | 128K | 35 MB | 25 µs |
  | 1M | 191 MB | 0.13 ms |

  At 1M the indexer also costs 22 GFLOP per column on FP4 tensor cores (about 0.03 ms each).
  Long context is therefore cheap per lane, and it matters only at 1M and C12.
- **Interim specifics.** In the interim layout the host tail costs about 0.4 ms per round at C1 and
  about 5 ms at C12 (3% of lookups at 45 GB/s). A single x4 R9700 carries 47% of the lookups, and
  its branch (3.45–24.2 ms) is the bound at every C.

### 7.4 Levers, ranked by expected value at the C1-weighted mix

1. **DSpark (S9).** +40–75% at C1.
2. **L2 prefetch of the next layer's attention weights while the 5090 waits for the helper at
   C1–C3.** The 96 MB L2 holds one layer's 90 MB of attention projections. This could hide up to
   about 1 ms of the 2.70 ms; to be measured in S11.
3. **Placement balance from real route profiles and adaptive residency** (S7, S10). The shares above
   are assumptions.
4. **R9700 kernel efficiency.** Each 5 points above 70% gives about +4% at C ≥ 4.
5. **Dense re-quantization of Q5_K to NVFP4 (lossy, D6).** About −1.0 GB per round, so −0.7 ms at
   every C. It needs quality evidence that does not exist yet.

### 7.5 Falsifiers

Re-plan before S7 if any of these holds:

- the 5090 IQ expert kernel is below 55% at T = 1;
- the R9700 IQ kernel is below 55%;
- the dense Q5_K kernel is below 70%;
- S0b puts less than 35% of lookups in the hottest 26% of expert bytes, or more than 6% in the coldest
  24% (the interim tail with DSpark).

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
- **Timing.** The user's merge train has GPU priority. Kernel stages use short slots between its
  steps.

| Stage | Content | Correctness gate | GPU | Can start |
|---|---|---|---|---|
| **S0** reference and oracles | `tools/reference/deepseek_v4_1_flash/` (§6.1); download the base `tokenizer.json`, `encoding/`, `inference/` and `config.json`; codec decoders against gguf-py; Engram hash; tokenizer and encoding fixtures; quantizer rounding answered from [REF]/tilelang (Q1); panel token streams | bit-exact codec cross-checks; hash equality; tokenizer and encoding exact on fixtures | none | **now** (CPU); weight-dependent parts once the GGUF move to `/home/battlefront/ai/` completes |
| **S0b** routing skew (early, decides the interim layout) | Real prompts: about 16 local coding-agent conversations, 2K–8K tokens each, about 64K tokens in all. Run them teacher-forced through the CPU reference in FP32, logging routes per token and layer; Flash-Next found that teacher-forced routes predict generated-text routes within 0.4 points. Report: the lookup share of the hottest 17.2 GB (the 5090) and of the coldest 16.0 GB and 8.1 GB of expert bytes (the interim tails with and without DSpark), per layer and per conversation; the per-conversation hindsight placement against a global placement trained on the other half (Flash-Next's offline counts mispredicted live traffic by 26 points); and the distinct experts per round at C = 4, 8 and 12 against the §7.1 uniform formula. If llama.cpp exposes route counts, a llama.cpp run on the same prompts cross-checks them. | the route oracle's router matches the reference on P3 positions; the report fills the §7.2a sensitivity row | none (CPU, 8 threads, about 2–4 h) | **right after S0's codec and forward pieces**, before S7 placement work |
| **S1** formats and converter | §2.1 admission text in `tensor-formats.md`; storage layouts; GGUF converter with closed validation; the Engram tier file writer and its priority section; the artifact reference document | P1 exact on all 72 GB; tier file exact | none | **now** (CPU); the expert record chunk layout is final only after S3 fixes it, so the converter writes it last |
| **S2** dense kernels (5090) | `linear` Q5_K (A8/A16), the W8G32 A8 route at the model shapes, `grouped_linear`, Q5_K embedding rows, the Q5_K head with FP32 logits; `tools.kdev` Layer 0–3 | P2 at every dense shape; sanitizer | 5090, short slots | **now**, on GPU availability |
| **S3** IQ expert kernel (5090) | `iq_clamped_experts` for the three codecs and the 8 codec pairs; record layout; re-parameterized grouping, cache admit/fill and partition | P2 at T = 1–4,096; memcheck/racecheck; bandwidth ≥ §5.2 floors | 5090 | **now**, after S2's linear harness |
| **S4** IQ expert kernel (R9700) | `iq_clamped_experts_helper` (SIMT dot4, iu8 WMMA), the BF16 partial contract, the packet width at 5120 | P2 on the R9700; HIP sanitizer where available; bandwidth floor | R9700 (coordination lock) | **now**, in parallel with S2/S3 (a different GPU, but one build at a time) |
| **S5** attention, state, mHC, router, Engram Ops (5090) | every remaining §5.1 Op except DSpark's | P2; exact state codecs; sanitizer | 5090 | after S2 (shared harness); Op by Op |
| **S6** extractions | `src/runtime/expert_offload` (with the `flash-next-dual-helper` base), core row store, executor frontend types; Flash-Next moved onto them | Flash-Next helper Engine suite: exact output equality, speed within noise | 5090 + R9700 (Flash-Next regression) | after the user's current merge train, to avoid conflicts on the Flash-Next files |
| **S7** Program, one helper | target package, binder, Forward (decode, chunked prefill, verify W), State (§4.2), Engram feeder and RAM tier, interim placement with host tail, helper rounds (decode mailbox, prefill DMA ring), graphs, parity tool | P3, P4, P5, P6 model gate | 5090 + R9700, about 1–2 h per qualification | after S1–S6 |
| **S8** frontend and Engine | tokenizer, encoding, DSML and reasoning output, effort; `EngineProgram`; CLI and server options (§1.4); `AGENTS.md` and documents (§1.3) | Engine tests; schema tests; tokenizer and encoding oracles | 5090 + R9700 | frontend code **now** (CPU, against the S0 fixtures); integration after S7 |
| **S9** DSpark | download shards 44–46 (7.93 GB); `MXFP8_E4M3`/`MXFP4_E2M1` admission; append converter; MXFP8 `linear`, MXFP4 expert instance, `dspark_draft_sample`, the DSpark instance of `sparse_mqa_attention`; drafter Program, chain verify, the K table for the interim placement | P2; P7; P5 for verify against decode | 5090 + R9700 | download **now**; kernels after S5; integration after S8 |
| **S10** two helpers | second `--expert-helper-pci`, three-side placement (x8 warm, x4 cold), mirrors on the slack, link classes, the 5090 at Gen5 x8 (mapped reads halve, with no tail left to read) | P5 helper invariants; Engine suite with two helpers | 5090 + both R9700s | **waits for the second card and the bifurcation cable** |
| **S11** speed qualification and levers | per-batch K tables per placement under p-less 1.5 at C1–C12; L2 prefetch; balance; corpus Engram priorities; confidence scheduler candidate; KV lending if the interim tail warrants it | no regression of P3–P5; speed at the claimed scope | per the qualification time budget (1–2 h per run) | after S9 (interim), again after S10 |

**Immediately startable:** S0, S0b (once the GGUF move completes), S1 and the S8 frontend on the CPU; S2, S3 and S5 kernels on the 5090
in slots the merge train leaves; S4 on the R9700; the S9 download. **Waits:** S6 for the end of the
current merge train, S7 for S1–S6, S10 for the second R9700 and the cable.

## 9. Risks, open questions and user decisions

### 9.1 Risks

| # | Risk | Effect | Mitigation |
|---|---|---|---|
| R1 | Coding traffic routes uniformly (DeepSeek's bias-balanced routing over a code-selected expert set) | the 5090 share falls toward its 26% byte share; the interim host tail costs several ms per round | S0b measures the skew before any interim placement work; adaptive residency; the final layout has no tail |
| R2 | IQ decode is ALU-bound on gfx1201 below the 65% floor | every C ≥ 4 slows in proportion | S4 measures first; WMMA from T ≥ 4; LDS grids |
| R3 | x4 chipset link latency and bandwidth for R9700 #1, shared with the SN850X | C1 per-layer exchange of about 30 µs; wire time at high T | x4 card holds the coldest experts in the final layout; lane-split pipelining |
| R4 | DSpark acceptance is low under p-less 1.5 with a drafter trained on the unpruned target | C1 gain falls toward the α = 0.55 column (+13–17% instead of +40–48%) | measured in S9 before tables; Lucebox draft or no DSpark as D4 alternatives |
| R5 | Quantizer rounding details of [REF] (tilelang casts) differ from RNE/saturation assumptions | state codec oracle mismatch | Q1 answered in S0 from the code |
| R6 | The extractions touch Flash-Next while its merge train runs | conflicts and regressions in the production target | S6 waits for the train; exact-output gate |
| R7 | llama.cpp comparison needs about 40 GB of host page cache for experts | displaces other services during P6 | run P6 when the host is quiet; once per qualification |
| R8 | Disk space on the SN850X | the GGUF and tier file leave about 39 GB free | artifact on `ssdpool2nvme`; shard 6 moved there after conversion (D3) |
| R9 | Frontend scope (DSML parsing, `drop_thinking`, effort) | tool-call regressions | `encoding.py` fixtures, schema tests |
| R10 | Seven new or reused formats grow the registry | maintenance | admission record; formats retire with the target |

### 9.2 Open questions (answered in the stage named)

- **Q1 (S0).** E2M1/E4M3 rounding and saturation in [REF]'s tilelang quantizers.
- **Q2 (S0).** The tie rules of torch `topk` for the indexer, candidate blocks and router; the
  oracle comparisons use near-tie margins either way.
- **Q3 (S0).** Whether the GGUF `token_map` equals `build_compressed_token_map` on the base
  tokenizer.
- **Q4 (S0).** Whether the base repository's `chat_template.jinja` and `encoding.py` agree. The
  answer is informative only: `encoding.py` is normative.
- **Q5 (S9).** The DSpark MoE route scale (1.5 inferred) and whether DSpark uses `bias` only for text.
- **Q6 (S2–S4).** The achieved kernel bandwidths and the §7.5 falsifiers.
- **Q7 (S11).** Engram RAM-tier hit rates against capacity, from local traffic counts.

### 9.3 User decisions

| # | Decision | Recommendation |
|---|---|---|
| D1 | Prefill: exact full forward or decoder bounded replay | exact full forward in v1; bounded replay as a later opt-in mode with its own qualification |
| D2 | Default reasoning effort | 50, the effort the published Coder figures used (DeepSeek's own default is 75) |
| D3 | File placement | GGUF at `/home/battlefront/ai/deepseek-v4.1-flash-gsq-rco-coder-gguf/` (as moved) with the Engram tier file beside it; artifact on `ssdpool2nvme`; after conversion move GGUF shard 6 to `ssdpool2nvme` to free 110 GB on the SN850X |
| D4 | DSpark on the 5090 in the interim layout (it costs 7.9 GB of expert slots) | keep it, and decide from the S9 interim measurement; alternatives are no DSpark until the second card or the 4.9 GB Lucebox draft |
| D5 | Engram RAM tier in the serve configuration | 24 GiB interim, 40 GiB final |
| D6 | Lossy NVFP4 re-quantization of the dense Q5_K tensors (about −0.7 ms per round) | no, unless quality evidence appears |
| D7 | Structured output (JSON schema, grammar) in v1 | rejected in v1; port the token grammar later if needed |
| D8 | P8 task check (LiveCodeBench v6 subset, about 1–2 h of serving) as a merge gate | yes, at the S8 milestone |
| D9 | The identity requires a helper (no primary-only placement) | accept |
| D10 | The three extractions touch Flash-Next (S6) | accept, scheduled after the current merge train |
