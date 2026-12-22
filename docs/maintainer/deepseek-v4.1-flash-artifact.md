# DeepSeek-V4.1-Flash artifact contract

This document defines the `deepseek-v4.1-flash/gsq-rco-coder` artifact and its external Engram
tier file: identity, sources, object names, order, shapes, formats, layouts, source transforms,
conversion, validation, and the facts a binder relies on. Common framing is defined in
[`artifact-container.md`](artifact-container.md), numeric semantics in
[`tensor-formats.md`](tensor-formats.md) (Section 3.6 for the GGUF formats), and byte layouts in
[`storage-layouts.md`](storage-layouts.md) (Sections 7 and 8). The model mathematics belongs to
the target's model reference; this document fixes only what the stored bytes mean.

## 1. Identity

```text
filename   = deepseek-v4.1-flash-gsq-rco-coder.ninfer
model_id   = deepseek-v4.1-flash
weights_id = gsq-rco-coder
```

The source is ISTA-DASLab's `DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF`, IQ2_XXS build: shards
1 to 5 under `IQ2_XXS/` and the shared Engram shard
`DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` (shard 6), plus
`expert-selection/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.kept-experts.json`. It is
DeepSeek-V4.1-Flash-1017 with 192 of 384 routed experts kept per layer, GSQ/RCO-quantized.
The experimental 1214 conversions use the same execution identity and storage map. The dry
build uses the 1017 expert selection and a flat importance matrix; the calibrated build takes
its 1214 expert selection and matching importance statistics as explicit inputs. Both use
llama.cpp quantization, not GSQ/RCO.
The loader and conversion tools identify the checkpoint by the registered `tensor-sha256-v1`
identity of `text/output_norm`, an unquantized FP32 tensor copied from each release. An unknown
fingerprint is rejected rather than inferred from a filename, receipt, vocabulary or Engram hash.
The published base and DSpark artifacts already contain this tensor; no format or metadata update
is needed. This is a release discriminator, not a hash of all model weights.

The artifact holds the text model only: one frontend resource, the token embedding, 40 decoder
layers, the head and the Engram hash constants. Ingest is value-exact: every stored weight
decodes to exactly the GGUF's value. Not stored: the 110.6 GB Engram table (the tier file of
Section 7 carries it), the router's image-token bias `exp_probs_b_vl` and the vision projector
(Vision is deferred), and the GGUF's Jinja chat template (the native `encoding.py` format is
normative). The DSpark drafter is an optional companion: an artifact may append the 78 `dspark/`
objects of Section 10 after these, under the same identity.

### Checkpoint frontend profiles

The 1017 profile keeps the baseline prompt encoding and standard message JSON. All client text,
including assistant reasoning, DSML argument names and values, and image-placeholder spellings,
stays literal. The 1214 profile follows the official `encoding.py` (not Jinja) for prompt spans
and IDs: its eight grounding markers may become added tokens in historical assistant text,
retained reasoning, and DSML parameter names and raw string arguments, including retry suffixes.
Other turn and DSML controls in client text remain literal.

The following boundaries apply to 1214:

- Embedded DSML JSON still escapes U+FF5C as `\uff5c` in keys and values to exclude DSML
  delimiters. Unlike `encoding.py`, a grounding spelling inside serialized JSON does not become
  an added token. The decoded JSON value is unchanged.
- In local `--messages` JSON, consecutive user and tool messages merge into one user turn.
  An explicit empty user `content_blocks` list adds no block. Only if the merged list is empty
  does the first user message's `content` string render as a fallback. A merged list with only
  tool results does not start a new user turn for reasoning retention. On other roles a `content`
  string wins. In rendered text blocks, missing `text` means empty text, but explicit null is rejected.
- The adapter rejects `<｜deepseek_image｜>` in both the original `content` string and text blocks,
  even if one shadows the other. The text-only frontend also rejects it in reasoning and does
  not accept native media blocks.
- Native mixed user `tool_result`/text blocks are outside the local adapter. Use separate `tool`
  messages with `tool_call_id` and string or multi-part text results. The OpenAI and Anthropic
  input schemas are unchanged.

## 2. Fixed target facts

The converter requires every model hyperparameter of the GGUF to equal the identity's compiled
value (`tools/convert/deepseek_v4_1_flash/inventory.py`, `EXPECTED_METADATA`); nothing in the
artifact configures the Program. The values: 40 layers, hidden 5120, vocabulary 129,280; 64 query
heads of 512 with one KV head, rope dimension 64, `q_lora_rank` 1280, 8 output groups of rank
1024, sliding window 128; YaRN factor 16 over 65,536 positions (context 1,048,576) with rope base
10,000 and compressed rope base 160,000; `rms_eps` = binary32(1e-20); 192 routed experts of 2304,
6 used, one shared expert, gating function 4 (sqrt-softplus), routed scale 1.5 with normalization,
SwiGLU clamp 10 for routed and shared experts in every layer; 4 hyper-connections, 20 Sinkhorn
iterations, epsilon binary32(1e-6); compression ratios `[0, 0, 2 x 18, 1 x 20]` for layers 0..39
followed by three zeros for the DSpark stages (43 entries),
KV source layers 2, 8, 14, 20, indexer source layers 2, 8, 14, 20, 24, 28, 32, 36, 32 indexer heads
of 128 with top-k 512, candidate stage at layer 20 with 2048 blocks of 8; Engram layers 1 and 14,
n-gram size 4, 8 heads per order, 256 values per row, pad token id 2; tokenizer `gpt2` with
pre-tokenizer `joyai-llm`, BOS 0, EOS 1, padding 1, no automatic BOS or EOS. The special tokens
`<｜begin▁of▁sentence｜>` 0, `<｜end▁of▁sentence｜>` 1, `<｜System｜>` 128799, `<｜User｜>` 128803, `<｜Assistant｜>` 128804, `<think>` 128821,
`</think>` 128822, `｜DSML｜` 128825 and `<｜latest_reminder｜>` 128828 are checked by id.

## 3. Formats and source transforms

| Source type | Stored as | Transform |
|---|---|---|
| IQ1_M, IQ2_XXS, IQ2_XS routed experts | `GGML_IQ1_M`, `GGML_IQ2_XXS`, `GGML_IQ2_XS`, `iq-lane-tiles-v1` | gate and up fused by 8-row interleave; every bit field copied into lane streams |
| MXFP4 routed experts of the source checkpoint, 3-bit | `MXB3_BOOK64`, `iq-lane-tiles-v1` | the source exponents kept, each 32-weight sub-block's values mapped to one of 64 fixed eight-entry books by the importance-weighted encoder (`mxb3_encode.py`); slug `mxb3` in either plane of a marked record |
| MXFP4 routed experts of the source checkpoint, 1.8-bit | `VQ4B6_BOOK32`, `iq-lane-tiles-v1` | vector-coded by the importance-weighted search encoder (`vq4_encode.py`), the books stored at the end of each plane; slug `vq4b6` in either plane of a marked record |
| MXFP4 routed experts of the source checkpoint, 2-bit | `VQ4B7_BOOK16`, `iq-lane-tiles-v1` | vector-coded by the importance-weighted search encoder (`vq4_encode.py`), the books stored at the end of each plane; slug `vq4b7` in either plane of a marked record |
| Q5_K | `GGML_Q5_K`, `ggml-block-rows-v1` | the GGUF bytes unchanged |
| Q8_0 (`attn_q_a`, `attn_kv`) | `W8G32_F16S`, `row-split-k128-v1` | each block's FP16 `d` and 32 int8 codes become one W8 group (canonicalized, `tensor-formats.md` Section 3.6) |
| BF16, F32 | `BF16`, `FP32`, `contiguous-le-v1` | the GGUF words unchanged |
| integer metadata | `I32`, `contiguous-le-v1` | `token_map` as I32; int64 constants as little-endian (low, high) I32 word pairs |

GGUF `ne` lists the contiguous K first; every stored shape is `ne` reversed (`[rows, K]`). The
llama.cpp conventions taken as stored: `ffn_*_exps` stacks the experts along `ne[2]`, so expert `e`
is bytes `[e S, (e + 1) S)` with `S = bytes / 192`, already in kept-expert order (as are
`ffn_gate_inp` and `exp_probs_b`); gate is w1, up w3, down w2; `attn_output_a` `[8192, 4096]` is 8
row groups of `[1024, 4096]`, stored as `[8, 1024, 4096]`; `engram_kv` produces `5 x 5120`
outputs (four per-stream keys, then the value); `engram_gate` is the folded `q_weight * k_weight`;
there are no rope permutes or merged projections.

Fused gate|up row order: in `routed_experts/gate_up` `[192, 4608, 5120]`, row `16 m + rho` of an
expert is gate row `8 m + rho` for `rho < 8` and up row `8 m + rho - 8` otherwise, so each 16-row
tile yields eight complete intermediate rows. The device record of an expert is its gate|up plane
followed by its down plane (`storage-layouts.md` Section 8.5).

Validation during conversion: every FP16 `d` and `dmin` of every IQ and Q5_K block (IQ1_M's
gathered from its scale words) is finite; every BF16 and F32 word is finite; Q8_0 has no code
−128 after canonicalization (the Coder has no negative or zero Q8_0 scales, so canonicalization
changes no group).

## 4. Object order and frontend resource

Objects are stored in this order: the frontend resource, the root tensors of Section 5, then each
layer 0..39 with its objects in the order of Section 6, routed experts last. The artifact is read
once sequentially at startup.

`frontend/bpe_vocabulary.json` (`raw-bytes-v1`) is one compact UTF-8 JSON object with exactly the
members `tokens` (the 129,280 token strings by id), `token_types` (their ggml token types, 1
normal, 3 control, 4 user-defined) and `merges` (the 127,741 ranked merges, each `"left right"`),
copied from the GGUF's `tokenizer.ggml.*` metadata. The pre-tokenizer and the special-token ids
are frontend code.

## 5. Root tensors

| Name | Shape | Format | Source |
|---|---|---|---|
| `text/token_embedding` | `[129280, 5120]` | `GGML_Q5_K` or `BF16` | GGUF `token_embd.weight` or checkpoint `embed.weight`, respectively |
| `text/output_norm` | `[5120]` | `FP32` | `output_norm.weight` |
| `text/head` | `[129280, 5120]` | `GGML_Q5_K` | `output.weight` |
| `text/engram/token_map` | `[129280]` | `I32` | `deepseek41.engram.token_map` |
| `text/engram/hash_multipliers` | `[2, 4, 2]` | `I32` | `deepseek41.ple.layer_multipliers` (Engram layer, n-gram position, int64 word) |
| `text/engram/head_sizes` | `[2, 24, 2]` | `I32` | `deepseek41.ple.head_vocab_sizes` (layer, column `(n - 2) * 8 + h`, int64 word) |
| `text/engram/head_offsets` | `[2, 24, 2]` | `I32` | `deepseek41.ple.head_offsets`, absolute rows of the concatenated table |
| `text/routed_experts/kept_experts` | `[40, 192]` | `I32` | the kept-experts JSON: base expert id of GGUF expert `j` in layer `L` |

The GGUF and production cal1 artifacts store Q5_K embedding rows. The 1214 max pack can use
`--source-bf16-embedding` to store exact checkpoint BF16 words in `contiguous-le-v1`, in place of
only the embedding. All profiles in that artifact share the table; neither the output head nor
any DSpark object changes. In either format the embedding resides in device-mapped pinned host
memory and the gather produces FP32 columns. BF16 widening is exact and costs 868,761,600 bytes
of additional pinned host memory, not VRAM.

The converter checks that the multipliers are odd and at most `(2^63 - 1) / 99,092` (so every hash
product fits int64), that the head offsets are the prefix sums of the head sizes, that the two
Engram layers hold 384,006,168 and 384,016,682 rows, and that `token_map` spans the 99,092
compressed ids. `kept_experts` records the source ID of each packed router slot. For 1214, the
binder checks the exact ordered IDs before applying the incumbent assistant-generated prior to
cal1 and the teacher-forced pruned prior to code. Decomp uses audited full-model teacher-forced
counts joined by source ID to the active rows. An unrecognized native 1214 keep (including the dry
build's 1017 list) uses uniform counts. The 1017 artifact keeps its served prior. Counts are
placement policy, not stored in the artifact.

### 5.1. 1214 expert profiles

The optional `code` and `decomp` directories require 1214 with the canonical calibrated
`cal1` core. Each profile has its own directory in all 40 layers or none. `--expert-profile`
selects one at startup; the default is `code` when present and `cal1` on a decomp-only superset.
`cal1` selects the original 192 planes and router unchanged. Unprofiled artifacts use their
native packed keep and do not accept the selector. Under each `text/layers/L/`, set `P` to the
profile's name and `X` to `extra` for `code` or `decomp_extra` for `decomp`. The per-layer
projection stride `S` is 224 for widths up to 224 and 320 for wider layers:

| Name | Shape | Format and layout |
|---|---|---|
| `routed_experts/X/source_ids` | `[E-192]` | I32 contiguous, all extra source IDs in increasing order |
| `routed_experts/X/gate_up` | `[IQ_extras,4608,5120]` | Same IQ codec and lane tiles as the core layer |
| `routed_experts/X/down` | `[IQ_extras,5120,2304]` | Same IQ codec and lane tiles as the core layer |
| `routed_experts/decomp_extra/native/source_ids` | `[N]` | Optional I32 contiguous, selected source IDs in increasing order |
| `routed_experts/decomp_extra/native/gate_up` | `[N,4608,5120]` | Source `MXFP4_E2M1` in `iq-lane-tiles-v1` |
| `routed_experts/decomp_extra/native/down` | `[N,5120,2304]` | Source `MXFP4_E2M1` in `iq-lane-tiles-v1` |
| `router/P/rows` | `[E,3]` | I32 contiguous, triples of source ID, physical slot, router row |
| `router/P/gate` | `[S,5120]` | BF16 contiguous text router rows and zero padding |
| `router/P/bias` | `[S]` | FP32 contiguous text bias rows and zero padding |

The audited `code` keep has widths `E` of 193–201 and 181 extra records (1,499,996,160
encoded bytes). `decomp` accepts an externally selected keep with widths from 192 to 320; omit
its extra ID tensor when there are no extras, the IQ planes when all extras use source MXFP4,
and the native directory when `N = 0`. A logical physical slot below 192 names a core ID;
otherwise subtract 192 to index the extra IDs. A matching native source ID replaces its core or
extra IQ record only in decomp. The IQ extra planes omit native IDs and otherwise follow the
extra ID order. Router rows list unique source IDs in ascending order and include every core expert. True width, not the padded projection stride, bounds the stable biased top six;
only the six unbiased sqrt-softplus scores are normalized. DSpark is unchanged. Inactive
records stay on disk. Both expanded profiles require two static helpers without flex mirrors.
Code puts extras on Hot before stocking mirrors. Decomp prices the ragged IQ inventory across
all three banks and allocates optional static helper mirrors last. Source MXFP4 replacements
are primary-only and never mirrored unless `--expert-primary-pins none` or a pin list releases them; the 5090 computes separate IQ and native job groups into the
same per-route contribution slots and merges in router order. The required decomp policy
tensor `text/routed_experts/decomp_hot_mirror_min_bytes` (`I32 [2]`, one nonnegative little-endian
signed 64-bit value) sets the minimum post-durable Hot budget for mirrors. This is a space floor,
not a claim about usefully mirrored records; an explicit zero allows a capacity-ceiling run.
Admission uses actual aligned usable banks after registration, workspaces and margins. It
rejects an unfunded profile rather than shrinking KV, spilling, or silently lowering the floor.

`tools.convert.deepseek_v4_1_flash.pack_1214_delta` collects no data itself. For `code` (the packer
default), `--collection` must be a completed run from `tools/reference/deepseek_v4_1_flash/collect_1214_code.py`, launched
with the measurement checkout first on `PYTHONPATH`. After the watchdog succeeds, the launcher
writes `gate-passed` and `manifest-audit-result.json` in the private run directory, binding the
marker, watchdog report, worker receipt and exact imatrix bytes. This is the same local completion
seal convention used by the measurement tools. A worker receipt alone is not pack input.
Packing verifies the private imatrix snapshot it will quantize and revalidates the measurement
audit, source, recipe and selected expert order.

For `--profile decomp`, use the sealed `--collection` from `calibrate_1214_max.py`, the approved
v4 `--manifest` and `--audit-receipt`, the exact frozen `--keep`, the campaign `--freeze`, the
40-row `--native-keep` table of source MXFP4 IDs, and the frozen `--hot-mirror-min-bytes`. An
empty overlay uses 40 empty rows. The collection receipt binds the freeze and exact native table
bytes. The packer verifies the overlay snapshot before packing and checks its ordered IDs in the
assembled artifact before publication.
The audited worker captures gate/up input and **unweighted** down input under the final router;
exact turn-control rows contribute four times to both sums and counts. The packer checks the
sealed population, ordered IDs, and shared gate/up/down support. For IQ extras it pools each
layer's activation-square mean and adds 128 pseudo-observations of that mean to each record's
sums and count. Unobserved records use that mean rather than fictional samples or a code imatrix.
The experimental marked decomp object set is specified in
[`plans/deepseek-1214-mixcodec.md`](../../plans/deepseek-1214-mixcodec.md). Its marker,
`text/routed_experts/decomp_codec_inventory_version`, is contiguous-le I32 `[1]` with value
1. It replaces the legacy decomp expert planes with typed pair buckets, not the logical
router directory or the cal1/code contents. Any two codecs may share a record, gate and up in one
and down in the other, and any card may own or copy a record when its kernels read both codecs
(`helper` in `kIqExpertCodecs`, `include/ninfer/ops/iq_expert_record.h`); `--expert-primary-pins`
keeps records on the 5090. Marked decomp uses the same two-static-helper,
no-tail admission contract, with per-record byte accounting and per-projection codec schedules.
The primary and each helper reduce their routed contributions once; the helper returns one
BF16 partial per compact column. The marker and the selected typed planes are part of the
marked decomp SSD identity. Cal1 and code validate the extension but exclude it from their
identities and execution paths. Mixed device qualification remains pending; see the
[qualification commands](../../plans/deepseek-1214-mixcodec-qual.md).

Marker value 2 is a separate inventory. Decomp is then the artifact's only expert profile, and the
default one: the artifact has no `routed_experts/{gate_up,down}`, no `code` objects and no
`decomp_extra/source_ids`. A layer names any 6 to 320 experts, in or outside the cal1 core, and every
one has a record in a codec bucket, also in the layer's default codecs. Rows of
`router/decomp/rows` are (source ID, row, row) in ascending ID order; the router uses the 224-row
bucket up to 224 experts and the 320-row bucket above. `kept_experts` and the 192-row router stay
as the checkpoint's canonical cal1 identity; router rows of cal1 experts must equal them.
`tools.convert.deepseek_v4_1_flash.typed_decomp` builds both marked inventories from an expert list.

The code and decomp encodings are independent. A profile may be appended to a canonical cal1
artifact or one already containing the other profile.

The packer quantizes only the introduced experts with the cal1 quantizer and codec map, and
assembles the selected routers with chunked byte copies of the cal1 payloads, including a DSpark
companion if present. The Engram tier is reused. SSD continuations are isolated by the selected
numerical content; the whole superset digest is not a continuation identity. Expanded execution
remains unqualified.

## 6. Layer inventory

Every layer `L` stores, under `text/layers/L/`:

| Name | Shape | Format | Source (`blk.L.`) |
|---|---|---|---|
| `attention_norm` | `[5120]` | `FP32` | `attn_norm.weight` |
| `hc_attention/fn`, `hc_ffn/fn` | `[24, 20480]` | `FP32` | `hc_attn_fn.weight`, `hc_ffn_fn.weight` |
| `hc_attention/base`, `hc_ffn/base` | `[24]` | `FP32` | `hc_attn_base.weight`, `hc_ffn_base.weight` |
| `hc_attention/scale`, `hc_ffn/scale` | `[3]` | `FP32` | `hc_attn_scale.weight`, `hc_ffn_scale.weight` |
| `attention/q_a` | `[1280, 5120]` | `W8G32_F16S` | `attn_q_a.weight` |
| `attention/q_a_norm` | `[1280]` | `FP32` | `attn_q_a_norm.weight` |
| `attention/q_b` | `[32768, 1280]` | `GGML_Q5_K` | `attn_q_b.weight` |
| `attention/kv` | `[512, 5120]` | `W8G32_F16S` | `attn_kv.weight` |
| `attention/kv_norm` | `[512]` | `FP32` | `attn_kv_a_norm.weight` |
| `attention/sinks` | `[64]` | `FP32` | `attn_sinks.weight` |
| `attention/output_a` | `[8, 1024, 4096]` | `GGML_Q5_K` | `attn_output_a.weight` |
| `attention/output_b` | `[5120, 8192]` | `GGML_Q5_K` | `attn_output_b.weight` |
| `ffn_norm` | `[5120]` | `FP32` | `ffn_norm.weight` |
| `router/gate` | `[192, 5120]` | `BF16` | `ffn_gate_inp.weight` |
| `router/bias` | `[192]` | `FP32` | `exp_probs_b.bias` |
| `shared_expert/gate`, `shared_expert/up` | `[2304, 5120]` | `GGML_Q5_K` | `ffn_gate_shexp.weight`, `ffn_up_shexp.weight` |
| `shared_expert/down` | `[5120, 2304]` | `GGML_Q5_K` | `ffn_down_shexp.weight` |
| `routed_experts/gate_up` | `[192, 4608, 5120]` | the layer's gate/up codec | `ffn_gate_exps.weight`, `ffn_up_exps.weight` (fused, Section 3) |
| `routed_experts/down` | `[192, 5120, 2304]` | the layer's down codec | `ffn_down_exps.weight` |

In order, after `attention/sinks`, layers 2, 8, 14 and 20 add `compressor/kv` `[512, 5120]` BF16
(`attn_compressor_kv`), in layers 2, 8 and 14 `compressor/gate` `[512, 5120]` BF16
(`attn_compressor_gate`, ratio-2 layers only), then `compressor/norm` `[512]` FP32,
`indexer/key` `[128, 512]` BF16 (`indexer.attn_k`) and `indexer/key_norm` `[128]` FP32. Layers 2,
8, 14, 20, 24, 28, 32 and 36 then add `indexer/query_b` `[4096, 1280]` BF16
(`indexer.attn_q_b`) and `indexer/head_weights` `[32, 5120]` BF16 (`indexer.proj`). After
`attention/output_b`, layers 1 and 14 add `engram/kv` `[25600, 6144]` `GGML_Q5_K` (`engram_kv`)
and `engram/gate` `[4, 5120]` FP32 (`engram_gate`). The order within a layer is attention norm and
hyper-connection, attention, compressor and indexer, output projections, Engram, then the FFN
objects.

Routed-expert codecs (gate/up, down) and record bytes per expert:

| Gate/up | Down | Record bytes | Layers |
|---|---|---|---|
| IQ1_M | IQ1_M | 7,741,440 | 0–6, 9, 13, 14, 16, 20, 21, 30 |
| IQ1_M | IQ2_XXS | 8,202,240 | 7, 8 |
| IQ2_XXS | IQ1_M | 8,663,040 | 11, 12, 15, 24, 29, 31, 32, 36, 37 |
| IQ2_XXS | IQ2_XXS | 9,123,840 | 10, 18, 22, 25, 28 |
| IQ2_XS | IQ1_M | 9,400,320 | 17, 19, 27, 34, 35 |
| IQ2_XXS | IQ2_XS | 9,492,480 | 23, 26, 33 |
| IQ2_XS | IQ2_XXS | 9,861,120 | 38 |
| IQ2_XS | IQ2_XS | 10,229,760 | 39 |

## 7. Engram tier file

`deepseek-v4.1-engram-iq4nl.bin` holds the two Engram tables of shard 6 (`per_layer_token_embd`,
768,022,850 rows of 256 IQ4_NL values, layer 1's 384,006,168 rows then layer 14's) for random 4 KiB
reads, plus a section of the most used rows for loading a RAM tier. It is not a `.ninfer` file and
is read by the target's row reader. Rows are copied byte for byte; a row is 8 IQ4_NL blocks of
`{f16 d; u8 qs[16]}` (144 bytes), whose value is `d * kvalues_iq4nl[nibble]` with the low nibbles
the first 16 weights of a block.

```text
[0, 4096)                       header: compact UTF-8 JSON, zero-padded to 4096 bytes
[4096, 4096 + 27,429,388 * 4096) pages: row r in page r / 28 at byte 144 (r % 28); bytes
                                 4032..4095 of every page, and the unused slots of the last
                                 page, are zero
[hot.offset, + hot.pages * 4096) hot-row section, 27 entries per page: u32 row ids at byte 0
                                 (entry j at 4 j), zero to byte 112, row of entry j at
                                 112 + 144 j, zero from byte 4000
```

The header members: `format` = `"deepseek-v4.1-engram-iq4nl"`, `version` = 1, `row_codec` =
`"IQ4_NL"`, `row_bytes` 144, `rows` 768,022,850, `page_bytes` 4096, `rows_per_page` 28,
`pages_offset` 4096, `pages` 27,429,388, `modules` (per Engram layer its `layer`, `first_row` and
`rows`), `heads` (48 `[size, offset]` pairs in column order, equal to the artifact's
`head_sizes` and `head_offsets`), `artifact_binding`, `source` (the source GGUF's `name`, `bytes` and
`sha256`), and `hot` (`offset`, `pages`, `rows`, `rows_per_page` 27, `row_offset` 112 and the
`ranking` provenance: the SHA-256 of each of the two count files and the token total). `artifact_binding` is the
`tensor-sha256-v1` content identity (`artifact-container.md` Section 6.1) of
`text/engram/hash_multipliers`, `text/engram/head_offsets`, `text/engram/head_sizes` and
`text/engram/token_map`, so a reader computes it with `Reader::tensor_content_identity` and
rejects a table built for different hash constants. The loader separately requires `source.sha256`
to match the exact source GGUF registered for the artifact's checkpoint, even when the two
checkpoints share identical addressing tensors. It checks the header before reading any rows;
it does not rehash the source or full tier on startup.

Hot rows are ranked by their count in local coding traffic (`engram_counts`: the reference
tokenizer and Engram hash over agent transcripts and repository sources; row ids depend only on
token ids), count descending and row id ascending, so layer 1's rows rank ahead of layer 14's at
equal counts. A RAM tier of `N` bytes loads the first pages of the section sequentially. The
written file has 4,194,304 hot pages (16 GiB, 113,246,208 rows): 129.53 GB in all. The count
files are local data and are never committed; the header records only their digests and token
total.

## 8. Conversion and validation

```text
python3 -m tools.convert.deepseek_v4_1_flash.convert \
  --gguf-dir /home/battlefront/ai/deepseek-v4.1-flash-gsq-rco-coder-gguf \
  --kept-experts /path/to/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.kept-experts.json \
  --out /home/battlefront/ai/deepseek-v4.1-flash-ninfer/deepseek-v4.1-flash-gsq-rco-coder.ninfer

python3 -m tools.convert.deepseek_v4_1_flash.engram_tier \
  --gguf-dir /home/battlefront/ai/deepseek-v4.1-flash-gsq-rco-coder-gguf \
  --artifact /home/battlefront/ai/deepseek-v4.1-flash-ninfer/deepseek-v4.1-flash-gsq-rco-coder.ninfer \
  --counts out/deepseek-v41/engram-counts \
  --out /home/battlefront/ai/deepseek-v4.1-flash-ninfer/deepseek-v4.1-engram-iq4nl.bin
```

Both outputs are create-only. The converter reads the GGUF with its own GGUF v3 reader
(`gguf.py`) and validates the source closed before writing anything: the 1,043 tensors must be
exactly the inventory with the listed ggml types and `ne` (unknown and missing tensors are errors,
and every tensor is either stored or one of the excluded `exp_probs_b_vl` and Engram-table
tensors); every metadata key of every shard must be a checked hyperparameter, a validated data
array (tokenizer, Engram constants) or a named descriptive key (names, licence, imatrix counts,
the Jinja template, shard bookkeeping), and an unknown key is an error. Each writes a descriptive
`<out>.conversion.json` receipt.

For either 1214 build, pass `--source 1214 --gguf-dir TEXT --kept-experts TEXT/kept-experts.json`
to both `convert` and `verify_artifact`. `pack_1214` creates the five
`DeepSeek-V4.1-Flash-1214-Coder-layout-IQ2_XXS` text shards (of a six-shard inventory) from native
1214 safetensors, using one explicit `--keep` list for expert tensors and all router rows and
biases. It publishes that order as `kept-experts.json`. Omit `--imatrix` for uniform importance;
for calibration supply both the llama.cpp collector GGUF and the keep list used to collect it
(`--imatrix-kept`). The GGUF statistics contain local expert slots, not checkpoint expert IDs.
For both Engram commands, replace
`--gguf-dir` with `--engram-1214-dir` pointing to ggml-org's 1214 Q2_K shards 1 (metadata) and 5
(the IQ4_NL table). The tier writer checks the source hash arrays against `--artifact` exactly.
The tier writer accepts only the selected checkpoint's source and records its source SHA-256.
Use the 1214 tier with 1214 weights and the 1017 tier with 1017 weights; either cross-pair is rejected.

The P1 codec gate is independent of both writers:

```text
python3 -m tools.reference.deepseek_v4_1_flash.verify_artifact \
  --gguf-dir DIR --kept-experts KEEP.json --artifact PATH
python3 -m tools.reference.deepseek_v4_1_flash.verify_engram_tier \
  --gguf-dir DIR --artifact PATH --counts DIR --tier PATH
```

`verify_artifact` restates this document's object map, decodes every value of every stored
tensor from the artifact (`ninfer_decode.py`, written from `storage-layouts.md`) and from the GGUF
(`codecs.py`), and requires bit-exact float32 equality; it compares direct words, the I32
constants and the vocabulary exactly. `verify_engram_tier` compares every page row and hot entry
with the source table, the header with the GGUF metadata and the artifact binding, and the hot order with
the counts.

Recorded result (2026-11-29, host CPU, Python 3.11, numpy 2.4): conversion took 434 s and wrote
72,122,124,032 bytes. `verify_artifact` (8 workers, 1,650 s) compared all 968 objects:
135,895,449,600 IQ1_M, 95,126,814,720 IQ2_XXS, 40,768,634,880 IQ2_XS, 7,751,598,080 Q5_K and
367,001,600 W8G32 values, plus 101,187,584 BF16 and 39,863,920 FP32 words, with no difference, and
the constants and vocabulary were exact. The tier writer took 429 s for 129,530,646,528 bytes;
`verify_engram_tier` (591 s) found every one of the 768,022,850 page rows and 113,246,208 hot
entries equal to shard 6, with zero padding and a valid header, binding and ranking (lowest hot
count 24).

## 9. Binding

A binder for this identity requires exactly the 968 objects of Sections 4 to 6 with their shapes,
formats and layouts; the routed-expert formats per layer follow Section 6. It reads the record of
expert `e` of layer `L` as the two spans of Section 3 and places it in a device slot byte for
byte. `GGML_Q5_K` row views are contiguous byte ranges (`storage-layouts.md` Section 7); the
grouped `attention/output_a` is 8 consecutive `[1024, 4096]` matrices. At startup the Engram
reader opens the tier file, parses its header, and requires `artifact_binding` to equal the
artifact's content identity of the four Engram tensors before any row is read.

## 10. DSpark drafter companion

The drafter is the `mtp.0`..`mtp.2` namespace of official DeepSeek-V4.1-Flash-1017 or 1214 (shards
44 to 46, sizes and LFS SHA-256 checked by the converter). Pass `--checkpoint 1214` when appending
the 1214 drafter to a 1214 base; the default uses 1017. The appender checks the base checkpoint
before opening the native draft shards. Both use the form decision D4
of plans/deepseek-v4.1-flash.md Section 3.2 selected: 64 of the 128 routed experts per stage
(pass `tools/convert/deepseek_v4_1_flash/dspark_kept_experts.json` as `--kept-experts`), stored exactly in
`MXFP4_E2M1`; every dense FP8 matrix (E4M3 with UE8M0 32x32 block scales, decoded exactly) requantized
once to `W8G32_F16S` by the registered encoder (`tensor-formats.md` Section 7); BF16 norm vectors
widened exactly to FP32; the router restricted to the kept rows. Not stored: the 64 other experts
per stage and the vision-span router bias `ffn.gate.bias_vl` (drafts are text). The stages share
the target's token embedding and head. The stage keep list is independent of the main model's
40-layer keep list and calibration.

The objects follow the base objects in this order (`s` = stage 0, 1, 2; W8 = `W8G32_F16S`
`row-split-k128-v1`, MXFP4 = `MXFP4_E2M1` `iq-lane-tiles-v1`, others `contiguous-le-v1`):

| Object | Shape | Format | Source (`mtp.<s>.`) |
|---|---|---|---|
| `dspark/main_proj` | [5120, 15360] | W8 | `mtp.0.main_proj` |
| `dspark/main_norm` | [5120] | FP32 | `mtp.0.main_norm.weight` (BF16) |
| `dspark/stages/s/attention_norm` | [5120] | FP32 | `attn_norm.weight` (BF16) |
| `dspark/stages/s/hc_attention/{fn,scale,base}` | [24, 20480], [3], [24] | FP32 | `hc_attn_{fn,scale,base}` |
| `dspark/stages/s/hc_ffn/{fn,scale,base}` | [24, 20480], [3], [24] | FP32 | `hc_ffn_{fn,scale,base}` |
| `dspark/stages/s/attention/q_a` | [1280, 5120] | W8 | `attn.wq_a` |
| `dspark/stages/s/attention/q_a_norm` | [1280] | FP32 | `attn.q_norm.weight` (BF16) |
| `dspark/stages/s/attention/q_b` | [32768, 1280] | W8 | `attn.wq_b` |
| `dspark/stages/s/attention/kv` | [512, 5120] | W8 | `attn.wkv` |
| `dspark/stages/s/attention/kv_norm` | [512] | FP32 | `attn.kv_norm.weight` (BF16) |
| `dspark/stages/s/attention/sinks` | [64] | FP32 | `attn.attn_sink` |
| `dspark/stages/s/attention/output_a` | [8192, 4096] | W8 | `attn.wo_a` (8 groups of [1024, 4096]) |
| `dspark/stages/s/attention/output_b` | [5120, 8192] | W8 | `attn.wo_b` |
| `dspark/stages/s/ffn_norm` | [5120] | FP32 | `ffn_norm.weight` (BF16) |
| `dspark/stages/s/router/gate` | [64, 5120] | BF16 | kept rows of `ffn.gate.weight` |
| `dspark/stages/s/router/bias` | [64] | FP32 | kept entries of `ffn.gate.bias` |
| `dspark/stages/s/shared_expert/{gate,up,down}` | [2304, 5120], [2304, 5120], [5120, 2304] | W8 | `ffn.shared_experts.{w1,w3,w2}` |
| `dspark/stages/s/routed_experts/gate_up` | [64, 4608, 5120] | MXFP4 | kept `ffn.experts.<e>.{w1,w3}`, rows interleaved as `storage-layouts.md` Section 8.5 |
| `dspark/stages/s/routed_experts/down` | [64, 5120, 2304] | MXFP4 | kept `ffn.experts.<e>.w2` |
| `dspark/stages/s/routed_experts/kept_experts` | [64] | I32 | the checkpoint expert id of each local expert, ascending |
| `dspark/norm` | [5120] | FP32 | `mtp.2.norm.weight` (BF16) |
| `dspark/markov_embed` | [129280, 256] | BF16 | `mtp.2.markov_head.embed.weight` |
| `dspark/markov_head` | [129280, 256] | BF16 | `mtp.2.markov_head.head.weight` |
| `dspark/confidence` | [5376] | FP32 | `mtp.2.confidence_head.proj.weight` (BF16 [1, 5376]) |

Local expert `j` of a stage is checkpoint expert `kept_experts[j]`; the router scores and selects
among the 64 local experts only. The routed-expert record of a local expert is Section 3's
gate_up plane followed by its down plane (18,800,640 bytes).

```text
python3 -m tools.convert.deepseek_v4_1_flash.append_dspark \
  --base-artifact BASE.ninfer --dspark-dir DIR --out OUT.ninfer \
  --kept-experts tools/convert/deepseek_v4_1_flash/dspark_kept_experts.json
python3 -m tools.reference.deepseek_v4_1_flash.verify_dspark \
  --dspark-dir DIR --base-artifact BASE.ninfer --artifact OUT.ninfer \
  --kept-experts tools/convert/deepseek_v4_1_flash/dspark_kept_experts.json
```

The converter checks the checkpoint closed (every tensor consumed or one of the excluded ones) and
the configuration against the compiled values, copies the base objects unchanged and writes
create-only. `verify_dspark` is independent of it: a raw safetensors parser and bit-level FP8 and
E2M1 decoders on the checkpoint side, `ninfer_decode.py` on the artifact side. It requires the
MXFP4 values and scale words, copied and widened words and kept rows to be exact, the W8 codes and
scale words to equal the registered encoder law evaluated from the exact FP8 values, and the base
objects to be byte-identical to the base artifact.

Recorded result (2026-11-29): the companion artifact
`deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer` is 76,478,166,016 bytes (4,356,041,984 bytes
over the base). `verify_dspark` (6 workers, 83 s) found no difference in 6,794,772,480 MXFP4
values, 564,658,176 W8 codes, 67,174,400 BF16 and 3,001,378 FP32 words, 192 I32 ids and the
72,121,935,392 base payload bytes.
