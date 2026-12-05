# Qwen4-35B-A3B artifact contract

This document defines the `qwen4-35b-a3b/nvfp4-fp8` artifact and its external n-gram table:
identity, object names, order, shapes, numeric formats, storage layouts, fused row order, source
transforms, the routed-expert records, the two quantization modes, conversion, validation, and
binding.
Common framing is defined in [`artifact-container.md`](artifact-container.md), numeric semantics
in [`tensor-formats.md`](tensor-formats.md), and byte layouts in
[`storage-layouts.md`](storage-layouts.md). The target's design, stages and qualification status
are in the [target plan](../../plans/qwen4-35b-a3b.md).

## 1. Identity

```text
filename   = qwen4-35b-a3b-nvfp4-fp8.ninfer
model_id   = qwen4-35b-a3b
weights_id = nvfp4-fp8
target_key = qwen4_35b_a3b
```

The artifact contains the Text model only: six frontend resources, the token embedding, 40
decoder layers, the final hyper-connection, the output head, and the routed experts. Vision and
MTP tensors are not stored. The 20.5B-parameter n-gram (PLE) table stays outside the artifact
(Section 9); the artifact carries its hash constants (Section 5.2) so they can be checked against
the table header. Every format is fixed by the weights profile; the conversion's quantization mode (Section 3.2)
changes stored words, not formats, and is recorded only in the conversion receipt, since the
directory is a closed schema. An optional complete DFlash2
companion may be appended under `dflash/` (Section 11).

## 2. Fixed target facts

All matrix shapes are logical `[N,K] = [output rows, input columns]`; quantization groups run
along `K`.

| Fact | Value |
|---|---:|
| hidden width | 2048 |
| layers | 40: GDN, except QSA layers `3, 7, ..., 39` (every fourth) |
| vocabulary rows (embedding and head, untied) / tokenizer token domain | 248320 / 248077 |
| hyper-connection streams / rank | 4 / 256 (flat width 8192) |
| GDN key heads x width / value heads x width | 16 x 128 / 32 x 128 |
| GDN convolution channels / taps | 8192 / 4 |
| QSA query heads / KV heads / head width | 16 / 2 / 256 |
| QSA indexer query heads x width / key width | 4 x 128 / 128 |
| routed experts per layer / per token | 256 / 8 |
| expert and shared-expert intermediate width | 512 |
| PLE layer | 1 (zero-based; the checkpoint's `ple_layer_ids` is `[2]`) |
| n-gram heads / row width / rows | 16 / 128 / 160,003,584 |

Layer numbers in object names are unpadded zero-based decimal integers.

## 3. Numeric formats and row order

### 3.1 Format assignment

The format assignment is the S2 quantization study's selection (target plan, Section 9.2).

| Role | Format | Layout |
|---|---|---|
| GDN input `query_key_value_z` `[12288,2048]` | `FP8_E4M3FN_ROW_BF16S` | `row-scale-v1` |
| GDN output `[2048,4096]` | `FP8_E4M3FN_ROW_BF16S` | `row-scale-v1` |
| attention input `query_key_gate_value` `[9216,2048]` | `FP8_E4M3FN_ROW_BF16S` | `row-scale-v1` |
| attention output `[2048,4096]` | `FP8_E4M3FN_ROW_BF16S` | `row-scale-v1` |
| output head `[248320,2048]` | `FP8_E4M3FN_ROW_BF16S` | `row-scale-v1` |
| hyper-connection down `[256,8192]` and up `[8192,256]` | `FP8_E4M3FN_ROW_BF16S` | `row-scale-v1` |
| shared-expert gate and up `[512,2048]`, down `[2048,512]` | `FP8_E4M3FN_ROW_BF16S` | `row-scale-v1` |
| routed-expert records | `E2M1G16_E4M3FN` `[10240,2048,512]` | `moe-expert-tiles-v1` |
| routed-expert matrix multipliers | `FP32` `[40,256,3]` | `contiguous-le-v1` |
| n-gram hash constants | `I32` | `contiguous-le-v1` |
| GDN `a_log`, `dt_bias` | `FP32` (exact widening of the BF16 source) | `contiguous-le-v1` |
| token embedding and every other tensor | `BF16` (exact source words) | `contiguous-le-v1` |

The BF16 tensors are the token embedding, the hyper-connection norms and write projections, the
PLE projections, norms and convolution, the GDN convolution, a|b projection and output norm, the
QSA query/key norms, indexer projections and indexer norms, and the MoE control matrix (router
and shared-expert gate). Norm weights keep their stored values: every norm is zero-centered
(`1 + w`) except the GDN output norm, a plain gamma; the consumers apply the offset.

### 3.2 Quantization modes and FP8 payloads

The converter's `--quant` selects how the FP8 matrices and the routed experts are quantized:

| Mode | FP8 matrices | Routed experts | Inputs |
|---|---|---|---|
| `rtn` (calibration-free) | row round-to-nearest, every row | stored-scale MSE NVFP4 (Section 3.5) | the BF16 checkpoint |
| `gptq` (the S2 recipe) | the study's GPTQ records (Section 3.4), except the attention input's query and key rows, which are round-to-nearest | the study's GPTQ records with MSE block scales (Section 3.4) | the BF16 checkpoint and the S2 study payloads |

The S2 study measured upstream's MSE round-to-nearest experts equal to GPTQ+MSE (target plan,
Section 9.2, Q1); it did not measure dense FP8 round-to-nearest against FP8 GPTQ. `gptq` needs
calibration panels that cannot be published, so `rtn` is the reproducible mode.

Every FP8 matrix decodes to `E4M3FN(code[r,k]) * BF16(multiplier[r])`, with the row multiplier
`BF16(amax_r / 448)` in both modes. Round-to-nearest rows are computed from the BF16 checkpoint
(the S2 study's `encode(w, "fp8_rtn")`): for row `r` with FP32 values `x`,

```text
multiplier[r] = BF16_rne(FP32(max_k |x[r,k]|) / 448)               (FP32 division)
code[r,k]     = E4M3FN_rne(clamp(FP32(x[r,k] / s), -448, 448))      (FP32 division)
s             = FP32(multiplier[r]), or 1e-30 for an all-zero row
```

E4M3FN rounding is to nearest, ties to even. The query and key rows are round-to-nearest in both
modes: GPTQ on q/k broke long-context retrieval on Qwen3.8-27B while short-panel KL did not show
it, so no mode may apply GPTQ to them.

### 3.3 Fused row order

- GDN `query_key_value_z`: `[query 2048, key 2048, value 4096, z 4096]` = `in_proj_qkv` rows then
  `in_proj_z` rows. Value heads stay in the checkpoint's grouped order (value head `h` uses
  query/key head `h / 2`), the order `gated_delta_net` expects.
- GDN `a_b_projection`: `[a 32, b 32]`, the input of `gdn_gating_packed`.
- attention `query_key_gate_value`: `[query 4096, key 512, gate 4096, value 512]`. Each of the 16
  heads of the source `q_proj` stores `[query 256, gate 256]`; query row `256 h + d` is `q_proj`
  row `512 h + d` and gate row `256 h + d` is `q_proj` row `512 h + 256 + d`. Row multipliers move
  with their rows.
- indexer: `index_query` is `index_qk_proj` rows `[0,512)` (four heads of 128), `index_key` rows
  `[512,640)`.
- MoE `control` `[288,2048]`: router rows `0..255`, `shared_expert_gate` as row 256, positive-zero
  rows `257..287` (the `moe_route` contract).
- GDN convolution: tap-major `[4,8192]` (`causal_conv1d_silu` reads `weight[tap * C + c]`).
- PLE convolution: taps fastest `[8192,4]` (`ple_inject` reads `conv[c * 4 + tap]`).

### 3.4 Study payloads (`gptq` mode)

In `gptq` mode the converter copies the S2 study's payloads without requantization. The study
(its calibration code and panels) is not part of this repository, and its chat panels are
private; the layout below is what `--study` must hold:

- **Dense records**, one non-pickle NPZ per matrix and method at
  `quant/dense/{layer}/{hf_key}/fp8_gptq.npz` (`final/` for the final hyper-connection,
  `head/lm_head/` for the head): `q` uint8 E4M3FN codes `[M,N]`, `scale` the BF16 row multiplier
  words as uint16 `[M,1]`, `global_scale` FP32 1.0, `method` `fp8_gptq`, and `damping`. The
  converter requires the method, a global scale of exactly 1.0, the shapes, and the damping that
  `results/calibration.json` (status `complete`) records as `selected_damping.fp8_gptq` of
  `{layer}:{hf_key}`. The consumed records are the GDN `in_proj_qkv`, `in_proj_z` and `out_proj`,
  the attention `v_proj` and `o_proj`, the shared expert's three matrices, the four
  hyper-connection projections of every layer, the final hyper-connection's two and the head.
- **Routed experts**, one NPZ per layer at `quant/experts/gptq_mse/{layer:02d}.npz` with
  `manifest.json` (all 40 layers complete; its `calib_sha256` equals the calibration's
  `token_sha256`): `gu_q` uint8 `[256,1024,1024]` and `dn_q` `[256,2048,256]` packed E2M1 nibbles
  (column `2j` in the low nibble of byte `j`; gate rows `[0,512)` then up rows `[512,1024)`),
  `gu_s` `[256,1024,128]` and `dn_s` `[256,2048,32]` E4M3FN group scales (one per 16 columns),
  and the FP32 matrix multipliers `gu_g` and `dn_g` `[256]`; a decoded value is
  `E2M1 * E4M3FN * multiplier`. Gate and up share one multiplier (`gu_g`).

The receipt `<out>.conversion.json` records the SHA-256 of every consumed study file.

### 3.5 Stored-scale MSE NVFP4 experts (`rtn` mode)

`rtn` mode encodes each routed expert from the checkpoint's `mlp.experts.gate_up_proj`
`[256,1024,2048]` (gate rows `[0,512)`, then up) and `mlp.experts.down_proj` `[256,2048,512]`
with upstream ninfer's stored-scale MSE search (`stored_scale_mse`,
`tools/convert/qwen4_35b_a3b/rtn.py`). A matrix is one expert's fused gate|up, so gate and up
share one multiplier, or its down. For a matrix with FP32 values `x` and `amax = max |x|`:

```text
d          = FP32_rne(FP64(2688) / FP64(amax))        (1 for an all-zero matrix)
multiplier = FP32_rne(FP64(1) / FP64(d))              (stored in matrix_scales)
```

For each group of 16 consecutive columns, `t_j = |x_j * d|` in FP64 (exact). An all-zero group
stores scale word 0 and codes 0. Otherwise, for every E4M3FN word `w` in `1..126` with value `s`,
each `t_j` takes the nearest E2M1 magnitude `m(c_j)` of `t_j / s`, decided by exact FP64
comparison of `t_j` with the midpoints between magnitudes times `s`, ties to the even code; the
error is `sum_j (t_j - m(c_j) * s)^2` in FP64, accumulated in column order `j = 0..15`. The group
stores the word with the smallest error, the smallest word on ties, and codes `c_j | 8` when
`x_j` has its sign bit set. A decoded value is `E2M1(code) * E4M3FN(word) * multiplier`.
Upstream sums the 16 errors in another order, so its words can differ only where two words have
nonzero errors equal up to that rounding.

The encoder issues only IEEE FP64 elementwise operations, exact comparisons and gathers, in a
fixed order, so CPU and CUDA give identical words. `--device` selects where it runs.

## 4. Object order and frontend resources

Objects are written in this order:

1. the six frontend resources: `frontend/tokenizer.json`, `frontend/tokenizer_config.json`,
   `frontend/chat_template.jinja`, `frontend/generation_config.json`,
   `frontend/preprocessor_config.json`, `frontend/video_preprocessor_config.json` (raw source
   bytes; the shared Qwen3.6 frontend binds all six). The first three come from the checkpoint's
   `tokenizer-compat/` directory (the Hugging Face tokenizer files and Jinja template the checkpoint
   ships for ecosystems without its Python chat encoding), the other three from the checkpoint
   root. The shared frontend accepts a chat template only by its registered digest; the
   compatibility template (SHA-256 `33d8fe1c...eb958e0`) is not registered yet, so building the
   Engine frontend from this artifact fails until the Qwen4 template, its reasoning effort and
   tool protocol are registered (target plan, S9);
2. `text/token_embedding`;
3. layers `0..39` (Section 5);
4. `text/final_hyper_connection/{norm,down,up}`;
5. `text/output_head`;
6. the routed-expert objects (Section 6).

Readers bind by name. Object names contain no format spelling.

## 5. Layer inventory

Every layer `l` emits, in order: on layer 1 only the PLE objects (5.2); the mixer
hyper-connection (5.1, prefix `mixer_hyper_connection`); the GDN (5.3) or QSA (5.4) objects; the
MoE hyper-connection (5.1, prefix `moe_hyper_connection`); the MoE objects (5.5).

### 5.1 Hyper-connection

| Object `text/layers/{l}/{prefix}/...` | Shape | Format | Source `model.language_model.layers.{l}.{attn,mlp}_hyper_connection.` |
|---|---|---|---|
| `norm` | `[8192]` | `BF16` | `hc_norm.weight` |
| `down` | `[256,8192]` | `FP8_E4M3FN_ROW_BF16S` | `input_mix_weight_down.weight` (study record) |
| `up` | `[8192,256]` | `FP8_E4M3FN_ROW_BF16S` | `input_mix_weight_up.weight` (study record) |
| `write` | `[4,8192]` | `BF16` | `block_inject_weight.weight` |

`text/final_hyper_connection/{norm,down,up}` come from `model.language_model.hyper_connection_mixer`
(records under `final/`) and have no `write`.

### 5.2 PLE (layer 1)

| Object `text/layers/1/ple/...` | Shape | Format | Source `...layers.1.ple.` |
|---|---|---|---|
| `key_projection` | `[8192,2048]` | `BF16` | `key_proj.weight` |
| `value_projection` | `[2048,2048]` | `BF16` | `value_proj.weight` |
| `key_norm` | `[8192]` | `BF16` | `norm_key.weight` |
| `query_norm` | `[8192]` | `BF16` | `norm_query.weight` |
| `conv_norm` | `[8192]` | `BF16` | `norm_conv.weight` |
| `convolution` | `[8192,4]` | `BF16` | `conv1d.weight` `[8192,1,4]` |
| `ngram_hash_multipliers` | `[3,2]` | `I32` | `ple_embedding.layer_multipliers` (int64 `[3]`) |
| `ngram_head_offsets` | `[16,2]` | `I32` | `ple_embedding.ngram_heads_offsets` (int64 `[16]`) |
| `ngram_head_sizes` | `[16,2]` | `I32` | `ple_embedding.ngram_heads_vocab_sizes` (int64 `[16]`) |

Each int64 constant is stored as its exact little-endian word pair: element `[i,0]` is the low and
`[i,1]` the high 32 bits, so the payload is byte-identical to the source int64 array.

### 5.3 GDN layer

| Object `text/layers/{l}/gdn/...` | Shape | Format | Source `...layers.{l}.linear_attn.` |
|---|---|---|---|
| `query_key_value_z` | `[12288,2048]` | FP8 | `in_proj_qkv.weight`, `in_proj_z.weight` (study records) |
| `convolution` | `[4,8192]` | `BF16` | `conv1d.weight` |
| `a_b_projection` | `[64,2048]` | `BF16` | `in_proj_a.weight`, `in_proj_b.weight` |
| `a_log` | `[32]` | `FP32` | `A_log` |
| `dt_bias` | `[32]` | `FP32` | `dt_bias` |
| `norm` | `[128]` | `BF16` | `norm.weight` |
| `output` | `[2048,4096]` | FP8 | `out_proj.weight` (study record) |

### 5.4 QSA layer

| Object `text/layers/{l}/attention/...` | Shape | Format | Source `...layers.{l}.self_attn.` |
|---|---|---|---|
| `query_key_gate_value` | `[9216,2048]` | FP8 | `q_proj`, `k_proj` (round to nearest, 3.2) and `v_proj` (study record) |
| `query_norm` | `[256]` | `BF16` | `q_norm.weight` |
| `key_norm` | `[256]` | `BF16` | `k_norm.weight` |
| `index_query` | `[512,2048]` | `BF16` | `indexer.index_qk_proj.weight` |
| `index_key` | `[128,2048]` | `BF16` | `indexer.index_qk_proj.weight` |
| `index_query_norm` | `[128]` | `BF16` | `indexer.q_layernorm.weight` |
| `index_key_norm` | `[128]` | `BF16` | `indexer.k_layernorm.weight` |
| `output` | `[2048,4096]` | FP8 | `o_proj.weight` (study record) |

### 5.5 MoE

| Object `text/layers/{l}/moe/...` | Shape | Format | Source `...layers.{l}.mlp.` |
|---|---|---|---|
| `control` | `[288,2048]` | `BF16` | `gate.weight`, `shared_expert_gate.weight` |
| `shared_gate` | `[512,2048]` | FP8 | `shared_expert.gate_proj.weight` (study record) |
| `shared_up` | `[512,2048]` | FP8 | `shared_expert.up_proj.weight` (study record) |
| `shared_down` | `[2048,512]` | FP8 | `shared_expert.down_proj.weight` (study record) |

The shared expert's matrices are `moe_experts`' `shared_gate`, `shared_up` and `shared_down`
(`MoeSharedCodec::Fp8RowScale`); their row multipliers carry the whole scale, so its
`shared_matrix_scales` input is `[1,1,1]`, which the binder supplies and the artifact does not
store.

## 6. Routed experts

| Object | Shape | Format |
|---|---|---|
| `text/routed_experts/records` | `[10240,2048,512]` | `E2M1G16_E4M3FN` / `moe-expert-tiles-v1` |
| `text/routed_experts/matrix_scales` | `[40,256,3]` | `FP32` |

- Record `256 l + e` is expert `e` of layer `l`, 1,769,472 bytes in the `moe-expert-tiles-v1`
  byte order `include/ninfer/ops/moe_experts.h` reads; gate is study rows `gu[0,512)`, up
  `gu[512,1024)`, down `dn`. Every code and scale word is the study's (`gptq`) or the Section 3.5
  encoding of the checkpoint's `gate_up_proj` and `down_proj` (`rtn`).
- `matrix_scales[l,e,m]` is the FP32 multiplier of matrix `m` (0 gate, 1 up, 2 down) of expert
  `(l,e)`: the study's `gu_g`, `gu_g`, `dn_g` word for word (`gptq`) or the Section 3.5
  multipliers (`rtn`), so gate and up are always equal. A layer's
  `[256,3]` view starts at a 3,072-byte (16-byte aligned) offset; it is `moe_experts`'
  `matrix_scales` without a copy.
- There is no codec map and no F3 record: every record is NVFP4G16.

## 7. Inventory summary

| Component | Objects |
|---|---:|
| frontend resources | 6 |
| embedding and head | 2 |
| hyper-connections (`2 x 40 x 4 + 3`) | 323 |
| PLE | 9 |
| GDN layers (`30 x 7`) | 210 |
| QSA layers (`10 x 8`) | 80 |
| MoE control and shared expert (`40 x 4`) | 160 |
| routed experts | 2 |
| total | 792 (786 tensors, 6 resources) |

## 8. Conversion and validation

Run the converter from the repository root with a Python 3.11 or 3.12 interpreter that has
PyTorch, NumPy and `safetensors`; `rtn` mode on CUDA needs a CUDA build of PyTorch that sees the
GPU. `$MODELS` is the directory holding the downloaded checkpoint.

```bash
# Calibration-free (the reproducible mode): about 8-10 minutes of expert search on an RTX 5090
# (estimated, not yet measured) plus the CPU work and validation.
python3 -I -c 'import runpy, sys; from pathlib import Path; sys.path.insert(0, str(Path.cwd())); runpy.run_module("tools.convert.qwen4_35b_a3b.convert", run_name="__main__")' \
  --quant rtn --model $MODELS/qwen4-35b-a3b-bf16 \
  --out models/qwen4-35b-a3b-nvfp4-fp8.ninfer

# The S2 GPTQ recipe, from a study root laid out as Section 3.4 describes.
python3 -I -c '...same runpy prefix...' \
  --quant gptq --study <study-root> --model $MODELS/qwen4-35b-a3b-bf16 \
  --out models/qwen4-35b-a3b-nvfp4-fp8.ninfer
```

`--quant` is required. `--study` is required by `gptq` and rejected by `rtn`. `--device`
(`rtn` only, default `cuda`) selects the expert encoder's device; `cpu` gives the same words but
takes about 5 hours. Inputs are explicit paths; the output must not exist (an interrupted run
leaves a partial file to delete). The converter checks the checkpoint config, every source
tensor's presence and dtype (in `rtn` mode also the routed-expert tensors and their shapes) and,
in `gptq` mode, the calibration and expert manifests and every study record's method, damping and
shape, before creating the output. It streams one tensor or one expert layer at a time; host
memory peaks at about 6 GB in `rtn` mode, and the CUDA encoder uses about 3 GB of device memory.
In `gptq` mode the checkpoint's routed-expert tensors are never read.

After writing, the converter re-reads the artifact and validates it; `--validate-only` (with the
same `--quant`, and `--study` for `gptq`) runs the same validation on an existing `--out` and
writes `<out>.validation.json`. Validation rebuilds the expected inventory and requires an exact
directory match, then checks every object:

- resources and BF16/FP32/I32 tensors equal their sources bit for bit, with row partitions and
  transposes addressed by explicit index formulas;
- every round-to-nearest FP8 row (every row in `rtn` mode, the attention input's query and key
  rows in `gptq` mode) equals an independent round-to-nearest oracle evaluated in NumPy against a
  table of all E4M3FN values; in `gptq` mode every other FP8 row decodes to exactly the words of
  its study record; rows are permuted where Section 3.3 says so;
- for three rows per FP8 object, an independent FP64 decode of the stored words is compared with
  the BF16 checkpoint and its relative error reported;
- every routed-expert record decodes through the layout's index-formula decoder. In `gptq` mode
  its codes and scales equal the study's and the multipliers equal the study's words. In `rtn`
  mode every multiplier word equals an independent NumPy derivation from the checkpoint matrix's
  maximum, and one deterministic row of each of gate, up and down of every expert equals an
  independent exhaustive NumPy search (argmin over all eight magnitudes per element) word for
  word; the sampled rows' relative error against the checkpoint is reported.

The receipt `<out>.conversion.json` holds the quantization mode and recipe id, the source paths
and digests (study files in `gptq` mode), the converter revision and environment, the inventory
and byte summaries, elapsed time, peak RSS and the validation result.
`tests/targets/qwen4_35b_a3b/test_conversion.py` checks both encoders against their oracles on
the CPU, including exact ties, signed zeros, zero groups and chunks that span matrices.

## 9. N-gram table

The n-gram table is an external file of `int8_row` records, read by
`src/targets/qwen4/impl/ngram_table.*` over the core paged row store
(`src/core/paged_row_store.*`), optionally with a RAM-resident subset of rows (target plan,
Section 7.1). Keep it on a fast local NVMe file system (ext4 or XFS; a ZFS pool is slower for its
O_DIRECT 4 KiB random reads), in a directory `$NGRAM_DIR`:

```text
$NGRAM_DIR/ngram_table.int8.bin
```

Layout, little-endian:

- bytes `[0,4096)`: a UTF-8 JSON header, NUL-padded: `format` `"int8_row"`, `rows` 160,003,584,
  `dim` 128, `row_bytes` 130, `rows_per_page` 31, `page_bytes` 4096, `body_offset` 4096,
  `source_dtype` `"BF16"`, and the hash constants `layer_multipliers`, `ngram_heads_offsets` and
  `ngram_heads_vocab_sizes` copied exactly from the checkpoint's int64 tensors;
- the body: 5,161,406 pages of 4096 bytes. Row `r` lives in page `r // 31` at byte
  `(r % 31) * 130`; bytes `[4030,4096)` of every page and the unused records of the last page are
  zero. The file is 21,141,123,072 bytes.

Row `r` is row `r - 1250028 s` of
`model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight` (BF16
`[1250028,128]`) with `s = r // 1250028`. Its record is an FP16 scale and 128 int8 codes:

```text
scale  = FP16_rne(FP32(max_k |x_k|) / 127)                          (FP32 division)
code_k = clamp(round_half_even(FP32(x_k / s)), -127, 127)            (FP32 division)
s      = FP32(scale), or 1 when scale is zero
```

A decoded value is `code_k * FP32(scale)`. This is the Flash-Next table's codec at row width 128.
The 16 heads are contiguous from row 0 and end at row 160,003,086; the last 498 rows pad the
checkpoint's row count to a multiple of 512 and are never addressed by the hash.

```bash
python3 -I -c 'import runpy, sys; from pathlib import Path; sys.path.insert(0, str(Path.cwd())); runpy.run_module("tools.convert.qwen4_35b_a3b.ngram_table", run_name="__main__")' \
  --model $MODELS/qwen4-35b-a3b-bf16 \
  --out $NGRAM_DIR/ngram_table.int8.bin
```

The builder writes `<out>.partial`, renames it on completion, and then verifies the whole file:
the header, every page byte (record bytes and zero padding) and every row against an independent
re-encoding of the checkpoint shards. `--verify-only` repeats the verification on an existing
table. Both write `<out>.receipt.json`.

## 10. Binding

The binder is `src/targets/qwen4_35b_a3b/impl/load/binder.{h,cpp}` (`LoadedModel`). It binds every
object of Sections 4 to 6 by name, format, layout and shape and rejects another identity and any
missing, extra or mismatched object.

- The BF16 token embedding is bound with `TensorPlacement::MappedHost`, in device-mapped pinned
  host memory, since each token reads one 4 KiB row.
- The routed-expert records are not materialized by the binder: `LoadedModel` keeps their file
  range (`ExpertRecordSource`, every codec `Nvfp4G16`) and the Program reads every record once,
  after its placement is final. The matrix multipliers, every FP8 matrix and every BF16/FP32
  tensor are device-resident; the binder checks that gate and up multipliers are equal.
- The shared expert's `shared_matrix_scales` `[1,1,1]` live in one device buffer the
  `LoadedModel` owns, shared by every layer.
- The n-gram hash constants are read on the host (`LoadedModel::ngram_constants`) for comparison
  with the table header.
- The token domain: the leaf's `token_domain` (248077) is the shared Qwen3.6 frontend's registered
  domain; the frontend built from the artifact's tokenizer rejects any other, and the bind test
  checks the artifact tokenizer's domain directly.
- Presence of `dflash/feature_projection` requires all 66 companion objects of Section 11, every
  one device-resident in the same dense materialization (`ModelView::dflash`). The family
  companion binding (`src/targets/qwen4/impl/load/dflash_companion.{h,cpp}`) binds them at the
  leaf's drafter geometry for both Qwen4-family binders. Partial
  companions, extra objects and mismatched descriptors are rejected, as is a companion matrix
  whose stored weight divisor is not finite and positive.

## 11. Optional DFlash2 companion

The causal DFlash2 drafter is appended as in the
[Flash-Next companion](qwen3.8-flash-next-artifact.md#10-optional-dflash2-companion): one `.ninfer`
file with every base object payload unchanged and an appended `dflash/` namespace. Its identity
remains `qwen4-35b-a3b/nvfp4-fp8`; the distinct filename is
`qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer`. The complete artifact holds 858 objects: the 792 base
objects and 66 companion tensors (32 NVFP4 matrices and 34 BF16 tensors).

The drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`) has five causal sliding-attention layers, hidden
width 2048, intermediate width 6144, 16 query heads, two KV heads, head width 128, sliding window
2048, RoPE theta `1e7` over the whole head (NeoX order), RMSNorm epsilon `1e-6`, block width
eight and mask token 248077. Its feature for each zero-based target layer L in `[19,23,27,31,35]`
is the output of layer L + 1's mixer hyper-connection read (the normalized, gated stream mix that
layer's mixer consumes), the five concatenated in that order. The checkpoint names only the
layers; no public source states the stream reduction, so it is established by measurement: on
chat prompts this tap gives greedy K7 acceptance length 4.39 against 3.36 for the four-stream
mean after layer L, consistent with the drafter card (`plans/qwen4-35b-a3b.md`, Section 9.7d).
The `--dflash-acceptance` real-artifact test guards it. The target embedding
and output head are shared. The converter checks these facts, and the selector, convolution and
output-scaling fields of `dflash_config`, against the checkpoint config.

The objects, their order, the fused row order and the direct kernel and codebook layouts are the
Flash-Next companion's at this geometry (Section 10 of that contract): matrix shapes are
rows-first `[N,K]` in `NVFP4/blockscale-k16-m128x4-v1` with their stored positive weight divisor
and no activation divisor; every other tensor is `BF16/contiguous-le-v1`.

| Object under `dflash/` | Shape | Format |
|---|---|---|
| `feature_projection` | `[2048,10240]` | NVFP4 |
| `context_norm`, `layers/i/input_norm`, `layers/i/post_attention_norm`, `final_norm` | `[2048]` | BF16 |
| `layers/i/attention/query_key_value` | `[2560,2048]` (q `[0,2048)`, k `[2048,2304)`, v `[2304,2560)`) | NVFP4 |
| `layers/i/attention/query_norm`, `key_norm` | `[128]` | BF16 |
| `layers/i/attention/output` | `[2048,2048]` | NVFP4 |
| `layers/i/attention_conv/base_kernel`, `mlp_conv/base_kernel` | `[2048,2,2]` (checkpoint `[2,2,2048]` bytes) | BF16 |
| `layers/i/attention_conv/kernel_projection`, `mlp_conv/kernel_projection` | `[512,2048]` | NVFP4 |
| `layers/i/mlp/gate_up` | `[12288,2048]` (gate, then up) | NVFP4 |
| `layers/i/mlp/down` | `[2048,6144]` | NVFP4 |
| `selector/hidden_projection` | `[256,2048]` | NVFP4 |
| `selector/predecessor_codebook`, `successor_codebook` | `[256,248320]` (checkpoint `[248320,256]` bytes) | BF16 |

From the trusted repository root, with a Python 3.11 interpreter that has PyTorch:

```bash
python3 -I -c 'import runpy, sys; from pathlib import Path; sys.path.insert(0, str(Path.cwd())); runpy.run_module("tools.convert.qwen4_35b_a3b.dflash", run_name="__main__")' \
  --base-artifact models/qwen4-35b-a3b-nvfp4-fp8.ninfer \
  --dflash-model $MODELS/qwen4-35b-a3b-dflash2 \
  --out models/qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer
```

The shared transport (`tools/convert/common/dflash2.py`) validates all 81 source tensor
descriptors, fuses the matrices, encodes NVFP4 on the CPU, copies every base payload unchanged and
writes `<out>.conversion.json`. The output must not exist; an interrupted run leaves a partial
file to delete. `tests/targets/qwen4_35b_a3b/test_qwen4_dflash_conversion.py` checks the Qwen4 shapes and
config rejection; the Flash-Next conversion test covers the shared append transport.
