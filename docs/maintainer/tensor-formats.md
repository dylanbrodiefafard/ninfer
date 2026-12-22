# NInfer Persistent Tensor Numeric Formats

This reference defines the fifteen persistent numeric tensor formats accepted by current `.ninfer`
artifacts: their logical words, quantization semantics, canonical reference encoders where
applicable, and conformance boundaries. Container framing, physical byte layouts, checkpoint
assignment, kernels, and runtime-state codecs are defined separately.

## 1. Registered formats

NInfer has exactly fifteen persistent numeric tensor formats in six categories.

Direct scalar formats preserve one logical scalar word per tensor element:

| Canonical name | Category | Logical width | Logical meaning |
|---|---|---:|---|
| `BF16` | direct floating point | 16 | bfloat16 bit encoding |
| `FP32` | direct floating point | 32 | IEEE-754 binary32 |
| `I32` | direct signed integer | 32 | 32-bit two's-complement integer |

Grouped quantized-wnine formats preserve signed codes plus one scale per logical group:

| Canonical name | Code width | Group size | Legal signed codes | Scale | Full-group logical bits/weight |
|---|---:|---:|---:|---|---:|
| `Q4G64_F16S` | 4 | 64 | `[-8, 7]` | one binary16 scale/group | 4.25 |
| `Q5G64_F16S` | 5 | 64 | `[-16, 15]` | one binary16 scale/group | 5.25 |
| `Q6G64_F16S` | 6 | 64 | `[-32, 31]` | one binary16 scale/group | 6.25 |
| `W8G32_F16S` | 8 | 32 | `[-127, 127]` | one binary16 scale/group | 8.50 |

The block-scaled floating-point weight format is:

| Canonical name | Code | K group | Block scale | Global field |
|---|---|---:|---|---|
| `NVFP4` | E2M1, 4 bits/weight | 16 | one E4M3FN word/group | one positive FP32 weight divisor |

The row-scaled floating-point weight format is `FP8_E4M3FN_ROW_BF16S`: one finite
signed E4M3FN code per weight and one BF16 multiplier per row (Section 3.4).

The routed-expert FP4 formats store the experts of the Qwen3.8-Flash-Next study store
(Section 3.5); their per-matrix multiplier and F3 book are separate model-role tensors:

| Canonical name | Code | K group | Block scale | Matrix field |
|---|---|---:|---|---|
| `F3G32_E4M3FN` | 3-bit index into an eight-entry E2M1 book | 32 | one E4M3FN word/group | one FP32 multiplier, one book |
| `E2M1G16_E4M3FN` | E2M1, 4 bits/weight | 16 | one E4M3FN word/group | one FP32 multiplier |

The GGUF block formats admit four ggml codecs exactly, for the routed experts and Q5_K dense
tensors of the DeepSeek-V4.1-Flash GSQ-RCO Coder (Section 3.6, admission record Section 11.3):

| Canonical name | GGUF type | Block | Code | Scales |
|---|---|---|---|---|
| `GGML_IQ1_M` | `IQ1_M` (29) | 56 B per 256 weights | 11-bit index into `iq1s_grid` per 8 weights, a ±1/8 shift | FP16 super-block scale, 3-bit scale per 16 |
| `GGML_IQ2_XXS` | `IQ2_XXS` (16) | 66 B per 256 weights | 8-bit index into `iq2xxs_grid` per 8 weights, 7-bit even-parity signs | FP16 super-block scale, 4-bit scale per 32 |
| `GGML_IQ2_XS` | `IQ2_XS` (17) | 74 B per 256 weights | 9-bit index into `iq2xs_grid` per 8 weights, 7-bit even-parity signs | FP16 super-block scale, 4-bit scale per 16 |
| `GGML_Q5_K` | `Q5_K` (13) | 176 B per 256 weights | unsigned 5-bit code per weight | FP16 `d` and `dmin`, 6-bit scale and min per 32 |

`MXFP4_E2M1` admits the OCP microscaling FP4 element format exactly, for the routed experts of the
DeepSeek-V4.1-Flash DSpark drafter (Section 3.7, admission record Section 11.4):

| Canonical name | Code | K group | Block scale |
|---|---|---:|---|
| `MXFP4_E2M1` | E2M1, 4 bits/weight | 32 | one UE8M0 power of two per group |

`MXB3_BOOK64`, `VQ4B6_BOOK32` and `VQ4B7_BOOK16` are the project's 3-bit, 1.8-bit and 2-bit encodings
of such an MXFP4 matrix, for routed experts of the target that do not keep their source codes
(Sections 3.8 to 3.10, admission records Sections 11.5 to 11.7):

| Canonical name | Code | K group | Block scale |
|---|---|---:|---|
| `MXB3_BOOK64` | 3-bit index into one of 64 fixed eight-entry books | 32 | one power of two and one book per group |
| `VQ4B6_BOOK32` | 6-bit index of four weights into one of the plane's 32 stored books (Section 3.9) | 32 | one gain and one book per group, one scale per 256 weights |
| `VQ4B7_BOOK16` | 7-bit index of four weights into one of the plane's 16 stored books (Section 3.10) | 32 | as `VQ4B6_BOOK32` |

This is a closed registry, not a template from which arbitrary scalar types, bit widths, and group
sizes may be constructed. In particular, `FP16`, `I64`, `Q4G32_F16S`, `Q6G128_F16S`, and
`W8G64_F16S` do not become valid merely because their components look familiar. The use of a
binary16 scale inside the four grouped signed-integer formats does not register `FP16` as a direct
tensor format.

NInfer does not reserve entries for hypothetical formats. A future format is added only for a real
selected checkpoint target, after its numerical contract, cited upstream quality evidence where
quantization is involved, storage path, and useful kernels on the current execution platform are
known. Registry membership
means that a logical representation is allowed; it does not imply that every tensor role, operator,
layout, shape, checkpoint, or GPU can consume it.

The design deliberately preserves the currently used group sizes. Q4, Q5, and Q6 share one G64
group geometry, allowing their converter, codec, and kernel structures to share the same grouping
model. W8 retains the single implemented G32 geometry. The registered Qwen3.8-27B target provides
the current implementation evidence for these choices. These are accepted project geometries, not
claims that G64 or G32 is universally optimal.

NInfer does not undertake an independent model-quality research campaign to qualify formats or
checkpoint recipes. Quantization quality decisions rely on credible evidence from model publishers,
upstream implementations, or existing public evaluations. NInfer remains responsible for local
artifact validation, independent codec and operator correctness, actual loading and execution,
runtime stability, memory use, and end-to-end prefill and decode performance. Those local checks do
not substitute for, or claim to be, an independent model-quality study.

## 2. Terms and ownership

The registry keeps the following concerns separate.

### 2.1 Persistent numeric format

A **persistent numeric format** defines the logical words needed to recover a numeric tensor from
an artifact. The closed registry contains direct scalar formats, grouped signed-integer formats,
the block-scaled `NVFP4` format, row-scaled `FP8_E4M3FN_ROW_BF16S`, the two routed-expert FP4
formats, and the four GGUF block formats.
It does not identify a tensor's model role, physical byte
layout, or supported consumer.

### 2.2 Direct scalar format

A **direct scalar format** assigns one fixed-width logical word to every logical tensor coordinate.
It defines the value of that word without a group, scale, zero point, or reconstruction step. `BF16`,
`FP32`, and `I32` are direct scalar formats.

The adjective “direct” does not require a particular physical layout or prohibit a registered
lossless storage transformation. It means only that layout decoding recovers the original logical
word rather than a quantized approximation of another word.

### 2.3 Quantization scheme

A **quantization scheme** defines only the persistent logical representation of a quantized weight:

- the code domain;
- the group axis and group size;
- the scale type and scale granularity;
- the validity rules for codes and scales;
- the mathematical reconstruction of each represented weight.

The six quantized names above identify schemes in this sense. Their meanings are immutable: a
consumer must not infer a different zero point, scale geometry, code range, or reconstruction rule
from context.

### 2.4 Encoder profile

An **encoder profile** defines how source floating-point values are converted into the codes and
scales of a scheme. Scale selection, rounding order, calibration, clipping, and error optimization
belong here.

NInfer defines one canonical encoder profile for the four grouped signed-integer schemes in
Section 7. That encoder provides their defined baseline and independent artifact oracle. A
checkpoint-specific process may use another documented encoder to produce one of those schemes—for
example, an upstream error-optimized recipe—but that does not create a new quantization scheme if
the resulting persistent codes and binary16 scales obey the same logical contract.

`NVFP4` has the exact decode contract in Section 3.3, but no NInfer-owned canonical source-to-NVFP4
encoder. Its current checkpoint recipe copies already selected E2M1, E4M3FN, and FP32 divisor words
from its fixed source and validates them without requantization. Encoder provenance must not be
confused with decoder semantics.

Direct formats also separate representation from conversion. For example, the `BF16` format does
not decide whether an FP32 source is rounded, truncated, or rejected. Any conversion from a source
type to a different direct format belongs to the checkpoint recipe.

### 2.5 Checkpoint numeric recipe

A **checkpoint numeric recipe** decides which source tensors use which registered direct formats or
quantization schemes and encoder profiles. It also owns source-type conversion, cited upstream
quality evidence, sensitive-tensor selection, mixed-precision policy, tensor-specific value
restrictions, and source-checkpoint identity.

The recipe is checkpoint-specific. Selecting `Q4G64_F16S` for one tensor says nothing about another
tensor, another checkpoint in the same model family, or a differently shaped variant. Choosing
`BF16` for one norm or `I32` for one index tensor likewise says nothing about any other tensor. Role
names such as control, norm, expert map, or recurrent parameter are recipe metadata, not numeric
format variants.

### 2.6 Storage layout

A **storage layout** maps direct logical words or quantized codes and scales to bytes. It owns,
among other things:

- bit and byte packing;
- plane ordering and interleaving;
- row, tile, expert, or kernel-native ordering;
- physical padding and alignment;
- endianness and any layout-specific validation metadata.

One format may have more than one deliberately supported layout, but every layout must decode to
exactly the same direct words or logical codes and scales. The registered layouts are listed in
`storage-layouts.md` Section 1 (for example `contiguous-le-v1` for direct words,
`row-split-k128-v1` for grouped signed-integer formats, and `iq-lane-tiles-v1` for the GGUF IQ
formats). Their byte order, plane packing, padding, swizzle, divisor placement, and alignment rules
belong to the layout registry, not to these fifteen numeric formats.

### 2.7 Compute profile and kernel support

A **compute profile** owns observable input and output types, explicitly semantic casts or
quantization boundaries, determinism requirements, and operator-level numerical tolerances. Kernel
operand and accumulator precision, tiling, Tensor Core use, internal reduction trees, private
staging or materialization, split strategy, fusion schedule, launch geometry, and hardware dispatch
remain implementation choices. Exact or bitwise operations may require an exact observable result;
that requirement does not turn a floating-point oracle into a prescribed internal evaluation order.

Consequently, `W8G32_F16S` means neither W8A8 nor FP16 output, and `F16S` says nothing about the
activation type. A kernel is usable only for an explicitly supported combination of numeric format,
storage layout, operator semantics, shape regime, compute profile, and current execution platform.
This support matrix is a closed whitelist, not the Cartesian product of separately known
components. There is no generic fallback obligation for another combination.

### 2.8 Runtime-state codec

KV-cache quantization, activation quantization, temporary kernel compression, recurrent state, and
communication formats are runtime-state codecs. They are outside this persistent-tensor registry
even if they also use signed integers and grouped scales. In particular, an INT8 KV-cache format
must not be labeled `W8G32_F16S` merely because some of its fields look similar.

The internal `A4Activation` contract in `include/ninfer/ops/a4_activation.h` passes a
caller-owned NVFP4 activation between closed producers and explicit projection consumers.
For represented BF16 values `v` and positive finite divisor `d`, each group of 16 stores
`E4M3FN_satfinite_rn(FP32(d * max(abs(v))) / 6)` and signed
`E2M1_satfinite_rn(FP32(d * v) / decoded_scale)`. Products and divisions round in FP32;
a zero stored scale produces zero codes. Its represented value is signed code times stored
scale divided by `d`. The consumer pairs that divisor with the immutable weight divisor.

Codes pack consecutive logical values low nibble first in token-major order. Scales use the
native token-tile-major `[256 tokens, 16 groups]` layout, with token-major entries within each
tile. Codes cover the real token count; scales cover its rounded-up 256-token extent, and
padding scales are zero. The disjoint spans are 256-byte aligned and remain live through
stream completion. This runtime handoff does not alter persistent NVFP4 weight decoding or
storage. RMS and sigmoid producers declare the BF16 cast before this codec; their complete
independent oracles evaluate the logical formula in FP64 before that explicit boundary.

The Qwen3.8 NVFP4 target uses this handoff for existing AllowA4 tiled attention input projections
at `T == 256` or `T > 384`, and attention residual projections at `T > 512`. The post-mixer selects its packed SwiGLU
output and direct down projection only at the qualified `T == 1024` and `T == 4096` extents;
its native BF16 shared epilogue supplies the explicit BF16 codec boundary. Other token extents
and verify A8 routes retain their native contracts. Selected consumers read the packed value
directly without another quantizer, repacking, or allocation.

## 3. Canonical identities and format semantics

### 3.1 Direct scalar formats

#### BF16

`BF16` is the bfloat16 bit encoding. Its abstract 16-bit word has one sign bit at bit 15, an 8-bit
exponent at bits 14 through 7 with bias 127, and a 7-bit trailing fraction at bits 6 through 0.

Its value classes are:

- exponent zero and fraction zero: positive or negative zero according to the sign bit;
- exponent zero and nonzero fraction: a subnormal value
  `(-1)^sign * fraction * 2^-133`;
- exponent 1 through 254: a normal value
  `(-1)^sign * 2^(exponent-127) * (1 + fraction/2^7)`;
- exponent 255 and fraction zero: positive or negative infinity;
- exponent 255 and nonzero fraction: NaN, including its sign, quiet/signaling bit, and payload.

Equivalently, its exact expansion to binary32 places the 16-bit logical word in the high 16 bits of
a binary32 word and appends 16 zero low bits. `BF16` is not IEEE binary16/FP16.

All 65,536 logical BF16 words are valid at the format layer. Positive and negative zero remain
distinct words. Infinity and NaN are also representable, and a direct layout must recover their
original logical words without canonicalizing a NaN payload or changing its quiet/signaling bit.
Whether a particular model tensor permits non-finite values is a checkpoint-recipe constraint, not
a different BF16 format. A compute operation is not required to preserve a NaN payload unless its
compute profile says so.

#### FP32

`FP32` is IEEE-754 binary32: one sign bit at bit 31, an 8-bit exponent at bits 30 through 23 with
bias 127, and a 23-bit trailing fraction at bits 22 through 0. Its zeros, subnormals, normal values,
infinities, and NaNs have the standard binary32 interpretation; the minimum positive subnormal is
`2^-149`.

All 2^32 logical words are valid at the format layer. As with BF16, signed zeros, infinities, and
NaN payloads remain distinct persistent words. Tensor-specific restrictions on non-finite values
belong to the checkpoint recipe, while compute-time propagation belongs to the compute profile.

#### I32

`I32` is a 32-bit two's-complement signed integer. For an abstract unsigned logical word `u`:

```text
value = u                         if u < 2^31
value = u - 2^32                  otherwise
```

Every 32-bit word is valid, and the value interval is `[-2147483648, 2147483647]`. `I32` has no
scale, zero point, saturation behavior, sentinel convention, or dependency on the host C++ `int`
type. Requirements such as nonnegativity, vocabulary bounds, or the meaning of `-1` belong to the
specific tensor role.

The canonical identifier is `I32`; “INT32” is explanatory prose, not a second accepted name or a
compatibility alias.

#### Common direct-format rules

For a direct tensor, every logical coordinate owns one independent word of the selected format.
Direct formats are shape-agnostic: rank, dimension validity, coordinate traversal, strides,
padding, and alignment are defined by the container and selected layout, not by the scalar format.
Byte order is likewise a layout property and must never be inferred from host-native representation.

Persistence from the same source type is bitwise identity at the logical-word boundary. A conversion
between different source and target types is not implicit. The checkpoint recipe must define it,
including rounding for FP32-to-BF16 and range/integrality checks for any conversion to I32. A
producer must not silently wrap, truncate, or saturate a value merely because the destination word
has a fixed width.

The direct format does not encode a model role. `BF16_CTRL`, `FP32_CTRL`, and `I32_CTRL` are internal
execution `QType` names, not persistent NInfer format identities, and receive no aliases in the
artifact registry. Control parameters, ordinary weights, norms, indexes, and maps use a direct
format plus a separate model-assignment role.

### 3.2 Grouped signed-integer weight identities

The canonical names are closed identifiers with the following readable components:

```text
Q4G64_F16S
│ │   └── one IEEE-754 binary16 scale per logical group
│ └────── 64 logical weights per full group
└──────── 4-bit signed integer weight codes
```

`Q5G64_F16S` and `Q6G64_F16S` follow the same convention. `W8G32_F16S` retains the established W8
spelling for the signed 8-bit weight path. The different leading letter does not imply activation
quantization or a generic family distinction beyond the exact rules in this document.

These four names are identifiers, not a grammar. A parser must compare a name against this closed
registry; it must not accept an unknown combination by splitting a name into components.
Abbreviations such as `Q4`, `Q5`, `Q6`, `W8G32`, and `INT32` may be used in explanatory prose only.

A container representation must resolve its stored identity to exactly one of these canonical names
without constructing or reinterpreting a format. The container contract owns how that identity is
serialized.

### 3.3 `NVFP4`

`NVFP4` is a block-scaled floating-point weight representation, not a signed-integer
`QuantFormat`. For a logical matrix `[N,K]`, every K-axis group contains 16 E2M1 code words and one
E4M3FN scale word. The representation also contains one FP32 serialized weight divisor `d_w` for
the complete matrix.

An E2M1 word has sign bit 3, exponent bits 2:1, and mantissa bit 0. Positive code words `0..7`
decode to:

```text
0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
```

Bit 3 negates that value. Words `0x0` and `0x8` are distinct positive and negative zero words; all
16 code words are valid and must remain bit-exact.

An E4M3FN word has sign bit 7, exponent `e` in bits 6:3, fraction `m` in bits 2:0, and bias 7:

```text
e == 0, m == 0 : signed zero
e == 0, m != 0 : (-1)^sign * m * 2^-9
1 <= e <= 14   : (-1)^sign * (1 + m/8) * 2^(e-7)
e == 15, m < 7 : (-1)^sign * (1 + m/8) * 2^8
e == 15, m == 7: NaN
```

Stored NVFP4 weight scales admit only sign-zero finite words, including positive zero. Negative
values, negative zero, and both NaN words are invalid. The serialized binary32 word `d_w` must be
finite and strictly positive.

For code `c[n,k]`, scale word `s[n,g]`, and `g=floor(k/16)`, the exact represented weight is:

```text
W[n,k] = decode_e2m1(c[n,k]) * decode_e4m3fn(s[n,g]) / d_w
```

The checkpoint recipe copies all three fields from its selected source without requantizing or
canonicalizing them. Activation calibration is not part of this weight format. In particular, a
site-level input divisor used by an NVFP4 execution path is a separate model-role tensor and cannot
be inferred from `NVFP4`, its block scales, or `d_w`.

### 3.4 `FP8_E4M3FN_ROW_BF16S`

For a positive logical matrix [N,K], W[n,k] is the exact signed E4M3FN value
decoded using Section 3.3, multiplied by the exact BF16 row scale s[n].
All 254 finite code words are admitted, including both signs of zero. Both NaN
codes (0x7f, 0xff) are forbidden. Scales must be nonnegative finite BF16 words;
negative zero is forbidden. A zero scale requires only signed-zero codes in that row.
The scale is a multiplier, not a divisor. There is no activation scale, zero point,
extra matrix divisor or implied intermediate BF16 materialization in this format.

The row-scale-v1 codec preserves code and scale words exactly. Selected mixed
Qwen3.8 weights are copied from their source artifact without requantization.
Independent operator oracles decode the code and stored scale mathematically,
then evaluate the complete Op on represented public inputs in FP32/FP64.
Private A8 activation quantization is an implementation profile, not part of this
persistent weight identity. Layout producers check all code and scale values;
the runtime reader checks framing and geometry, as for the other trusted artifacts.

### 3.5 Routed-expert FP4 formats: `F3G32_E4M3FN` and `E2M1G16_E4M3FN`

Both formats represent the matrices of routed SwiGLU experts. For a matrix `[N,K]` with code
`c[n,k]`, E4M3FN scale word `s[n,g]` (group `g = floor(k/G)`), and FP32 matrix multiplier `m`:

```text
E2M1G16_E4M3FN : W[n,k] = decode_e2m1(c[n,k])           * decode_e4m3fn(s[n,g]) * m,  G = 16
F3G32_E4M3FN   : W[n,k] = decode_e2m1(book[c[n,k]])     * decode_e4m3fn(s[n,g]) * m,  G = 32
```

E2M1 and E4M3FN decode as in Section 3.3. An E2M1G16 code is any of the 16 E2M1 words. An F3G32
code is an index `0..7` into the matrix's book of eight E2M1 words; the book word stores entry `v`
in bits `4v..4v+3`. Scale words admit only nonnegative finite E4M3FN words, as for `NVFP4`. The
multiplier `m` is a finite nonnegative FP32 multiplier, not a divisor; unlike `NVFP4`'s `d_w` it is
not part of the tensor payload. The model contract stores the multipliers and books as separate
direct tensors and assigns them to each matrix. The only registered layout is
`moe-expert-tiles-v1`, in which one tensor holds whole experts.

The producer copies codes, scales, multipliers, and books from the selected source quantization
without requantizing or canonicalizing them. The independent decode oracle is the formula above;
an operator oracle starts from it and the represented public activation.

### 3.6 GGUF block formats: `GGML_IQ1_M`, `GGML_IQ2_XXS`, `GGML_IQ2_XS`, `GGML_Q5_K`

These formats represent a matrix `[N,K]` (`K % 256 == 0`) as GGUF super-blocks: block `q` of row
`n` holds weights `256 q .. 256 q + 255`, each block divided into eight 32-weight sub-blocks
`ib`. The logical words are the bit fields of the GGUF block structs of `ggml-common.h`; every
multi-byte field is little-endian and every `d` or `dmin` is an IEEE binary16 value expanded
exactly to binary32. The normative value of each weight is the one ggml's CPU
`dequantize_row_*` computes, stated below in exact form. The storage layouts
(`storage-layouts.md` Sections 7 and 8) may rearrange the fields; they never change a field.

Normative constants, from `ggml/src/ggml-common.h` of llama.cpp tag `b12843` (commit
`918fe468dbaae80bcdaf975c1b368023f2578ead`):

- `iq2xxs_grid[256]`, `iq2xs_grid[512]` and `iq1s_grid[2048]`: u64 entries whose byte `j` is weight
  `j` of an eight-weight group (IQ2 bytes are unsigned magnitudes in {8, 25, 43}; `iq1s_grid` bytes
  are int8 values in {−1, 0, +1}). The project's copy is
  `tools/reference/deepseek_v4_1_flash/ggml_grids.py`; the SHA-256 of each table's little-endian
  u64 entries in index order is `05826b5d3e472a3a78f196be62ac78acf81df0f909626e12ab9fa2a5d490dd54`
  (`iq2xxs_grid`), `06e47aaca60b4dc1d9b5a3f34540437058a6b142b4d7a59d5ded769b4d1bf1de` (`iq2xs_grid`)
  and `07540ffc1aeaf6ad4d97e96b0fcc765aae39671d4ae4a27bbd0e796fde167c6a` (`iq1s_grid`). A kernel's
  derived table (for example the nibble form of `iq1s_grid`) is checked against these.
- `ksigns(s)` for a 7-bit sign index `s` is the byte `s | (popcount(s) & 1) << 7`; bit `j` set
  negates weight `j` of the group, so every group has an even number of negative weights.
- The IQ1_M shift `δ` is `−1/8` when bit 3 of the group's `qh` nibble is set, else `+1/8`.

Block fields and values (`g` = group `0..3` of sub-block `ib`, `j` = weight `0..7` of the group):

```text
GGML_IQ2_XXS  {f16 d; u16 qs[32]}. Sub-block ib owns qs bytes 8 ib .. 8 ib + 7: byte g is the
              grid index i_g, and the u32 of bytes 4..7 holds the sign index s_g at bits
              7 g .. 7 g + 6 and the scale ls at bits 28..31.
              w = (d * (2 ls + 1) / 8) * ksign(s_g, j) * iq2xxs_grid[i_g][j]
GGML_IQ2_XS   {f16 d; u16 qs[32]; u8 scales[8]}. qs[4 ib + g] holds the 9-bit grid index (bits
              0..8) and the 7-bit sign index (bits 9..15); scales[ib] holds the 4-bit scale s of
              groups 0, 1 (low nibble) and 2, 3 (high nibble).
              w = (d * (2 s + 1) / 8) * ksign(s_g, j) * iq2xs_grid[i_g][j]
GGML_IQ1_M    {u8 qs[32]; u8 qh[16]; u8 scales[8]}, no d field. The grid index of group g is
              qs[4 ib + g] | (nibble & 7) << 8 with nibble = qh[2 ib + g / 2] >> 4 (g % 2) & 15.
              The four u16 scale words w0..w3 hold the 3-bit scale s of half h of sub-block ib
              at bits 6 (ib % 2) + 3 h of word ib / 2 (half 0 = groups 0, 1), and bits 12..15 of
              word w are bits 4 w .. 4 w + 3 of the FP16 d.
              w = (d * (2 s + 1) / 8) * q8,  q8 = 8 * (iq1s_grid[i][j] + δ) in {±1, ±7, ±9}
GGML_Q5_K     {f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]}. Sub-block ib has the
              6-bit scale sc and min m of ggml get_scale_min_k4(ib, scales); weight l of
              sub-block ib has q = ((qs[32 (ib / 2) + l] >> 4 (ib % 2)) & 15)
              + 16 * ((qh[l] >> ib) & 1), q in [0, 31].
              w = binary32((d * sc) * q - dmin * m)
```

Exactness. Each IQ value is the product of an FP16 value (11 significant bits), an odd scale
multiplier of at most five bits and an int8 code of at most six significant bits, which is exact in
binary32 (and in binary64); none is generally exact in BF16. The
two Q5_K products `(d*sc)*q` and `dmin*m` are each exact in binary32, but their difference is
not, because `d` and `dmin` are independent FP16 values; the normative value is the correctly
rounded binary32 difference, which is what every consumer of the GGUF computes. An FP64 oracle
evaluates the difference in binary64 and rounds once to binary32; that double rounding equals the
correctly rounded binary32 difference because binary64 has at least 2 * 24 + 2 significand bits
(the innocuous-double-rounding bound for addition of two binary32 operands).

Validity. Every bit pattern of the code, sign and small-scale fields is valid. Every `d` and
`dmin`, including IQ1_M's scattered `d`, must be finite; signed zero and subnormal values are
valid and preserved. Q5_K is the one admitted affine format: its `dmin * m` term is a per-32 offset
that is part of this format's value, not a zero point another format may infer.

The producer copies every block field from the selected GGUF without requantizing or
canonicalizing it. The independent decode oracle is the formula above evaluated from the stored
fields (`tools/reference/deepseek_v4_1_flash/codecs.py`, cross-checked bit-exactly against
gguf-py's numpy dequantizers); an operator oracle starts from it and the represented public
activation. Integer-activation (A8) execution is a private implementation profile, not part of
these formats. GGUF `Q8_0` is not a NInfer format: it maps losslessly onto `W8G32_F16S` (Section
5.2), with a negative scale negating its codes, a signed-zero scale becoming `+0` with zero codes,
and code `−128` or a non-finite scale failing conversion.

### 3.7 Microscaling FP4: `MXFP4_E2M1`

`MXFP4_E2M1` represents a matrix `[N,K]` (`K % 256 == 0`) as row segments of 256 weights: segment
`q` of row `n` holds weights `256 q .. 256 q + 255` in eight 32-weight sub-blocks `ib`, as 136
bytes:

```text
bytes [0, 8)      s[ib], the UE8M0 scale word of sub-block ib
bytes [8, 136)    code pairs: byte 8 + j holds the code of weight 2 j in bits 0..3 and of weight
                  2 j + 1 in bits 4..7 (j in [0, 128))
w = e2m1(code) * 2^(s[ib] - 127)      for weight 32 ib + k
```

`e2m1(c)` is the OCP E2M1 element: sign bit 3, exponent bits 2..1 with bias 1, mantissa bit 0, no
infinities or NaN, so magnitudes `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` and code 8 is −0. `s` in
`[0, 252]` is valid (the scale `2^(s − 127)` spans `2^-127 .. 2^125`); the OCP words 253 and 254,
whose larger codes overflow binary32, and the NaN word 255 are not admitted and fail conversion.
Every value is a signed number of at most two significant bits times a power of two in
`2^-128 .. 2^127`, exact in binary32 (including the binary32 subnormals at `s <= 1`) and in
binary64; the largest magnitude is `6 * 2^125 = 1.5 * 2^127`. The segment is the OCP MX
block in the order of the source checkpoint (a `float4_e2m1fn_x2` byte pair per two weights with
the even weight in the low nibble, and one `float8_e8m0fnu` scale per 32 weights); the producer
copies codes and scale words unchanged, rejecting a scale word above 252. The decode oracle is the
formula above (`tools/reference/deepseek_v4_1_flash/verify_dspark.py` from the checkpoint and
`ninfer_decode.py` from the stored layout); integer-activation (A8) execution is a private
implementation profile.

### 3.8 Book-coded microscaling: `MXB3_BOOK64`

`MXB3_BOOK64` represents a matrix `[N,K]` (`K % 256 == 0`) as row segments of 256 weights: segment
`q` of row `n` holds weights `256 q .. 256 q + 255` in eight 32-weight sub-blocks `ib`, as 105
bytes:

```text
byte 0                 B, the base exponent word, in [8, 252]
byte 1 + ib            sub-block descriptor: book b in bits 0..5, exponent offset o in bits 6..7
bytes 9 + 12 ib .. +11 the 3-bit codes: the code c of weight 32 ib + k in bits 3 k .. 3 k + 2 of
                       this little-endian 96-bit field
w = book[b][c] * 2^(B - o - 131)
```

The 64 books are fixed and normative: `tools/artifact/mxb3.py::BOOKS`. Their entries are int8
integers of magnitude at most 96 in units of 1/16, so an entry is a multiple of the E2M1 unit of the
source (`96 / 16 = 6`), and `B - o` is the UE8M0 exponent word the sub-block has in the source. Every
bit pattern of the descriptors and codes is valid; a base word outside `[8, 252]` is not. Every value
is an integer of at most seven significant bits times a power of two in `2^-126 .. 2^121`, exact in
binary32. The scale also factors as `2^(3 - o) * 2^(B - 134)`: an integer level in {1, 2, 4, 8} and a
normal binary32 factor per row segment.

The producer (`tools/convert/deepseek_v4_1_flash/mxb3_encode.py`) encodes only from source MXFP4
codes. `B` is the largest exponent word of the segment's nonzero sub-blocks (8 if there is none), and
`o` the distance of the sub-block's word below it, at most 3. A sub-block farther below (about one
segment in 200,000 of the target's routed experts has one) keeps `o = 3`: its values are compared with
the entries at that coarser scale, so they lose precision but stay in range. One of zeros uses `o = 3`. The producer then takes the book with the least sum of
importance times squared error over the sub-block, the lower book on a tie, and the nearest entry of
each weight, the lower one on a tie. Importances are first scaled to integers of at most 24 bits per
sub-block, which makes the choice exact. The decode oracle is the formula above
(`tools/reference/deepseek_v4_1_flash/ninfer_decode.py`); integer-activation (A8) execution is a
private implementation profile.

### 3.9 Vector-coded weights: `VQ4B6_BOOK32`

`VQ4B6_BOOK32` represents a matrix `[N,K]` (`K % 256 == 0`) as row segments of 256 weights in eight
32-weight sub-blocks `ib`, each of eight groups `m` of four weights, as 57 bytes:

```text
byte 0                B, the base byte, any value
byte 1 + ib           sub-block descriptor: book b in bits 0..4, twin t in bit 5, gain g in
                      bits 6..7
bytes 9 + 6 ib .. +5  the 6-bit codes: the code of weights 32 ib + 4 m + j, j in [0,4), in bits
                      6 m .. 6 m + 5 of this little-endian 48-bit field; its bits 0..4 are the entry
                      i, bit 5 the complement s
v = T[128 b + 4 i + j]       if s ^ (t and j >= 2) = 0, an int8
v = -1 - T[128 b + 4 i + j]  if s ^ (t and j >= 2) = 1
w = v * (5 + g) * (1 + (B mod 8) / 8) * 2^(floor(B / 8) - 32)
```

`T` is the book table: 32 books of 32 entries of four int8 values, 4096 bytes. It is data, not part of
the format: every stored plane ends with its own (`storage-layouts.md` Section 8.8), any byte values are
valid, and two planes may hold different tables. Better books, or a set per plane type, layer or expert,
therefore change the artifact only. The complement is the bitwise NOT of an int8 value, so an entry read as
one little-endian word gives a code's four weights as `word ^ (s ? 0xffffffff : 0) ^ (t ? 0xffff0000 : 0)`,
in either order: one table of 32 entries serves 64 codes, and the twin of a book is a second book that
takes no storage. Every bit pattern is valid. Every value is an integer of at most 11
significant bits times a base scale of four, exact in binary32, and the scale factors into the
integer level `5 + g` in `[5, 8]` (at most `32 * 128 * 128 * 8 = 2^22` summed with int8 activations
over a sub-block) and a normal binary32 factor per row segment, whose bits are
`(B + 760) << 20`. The format has no exact zero: a segment of zeros takes base 0 and values below
`2^-21`.

The producer (`tools/convert/deepseek_v4_1_flash/vq4_encode.py`, `vq4_encoder.cpp`) encodes from the
represented source values and a column importance with the books `tools/artifact/vq4b6.py::BOOKS`,
which it stores in every plane. The starting scale of a segment is its weighted RMS
times `SCALE_PER_RMS`. For each sub-block it searches every code of every book and twin at every gain and takes
the descriptor with the least weighted squared error, the lowest on a tie. It then stretches the row's
scales so that the weighted projection of the encoded row on its source equals the source, and rounds
them to base bytes, carrying the rounding error of that projection from segment to segment. The decode
oracle is the formula above (`tools/reference/deepseek_v4_1_flash/ninfer_decode.py`).

Given the triangular factor of the correlation of the matrix's inputs, the encoder can also feed errors
back: it takes a row's segments from the last to the first and shifts each one's target to make up for
the output error of the later ones. It then stretches and rounds each segment's scale before it feeds that
segment's error back. This changes the chosen codes only, not the format, and is off by default.

Unlike `MXB3_BOOK64` it does not keep the source's exponents: at this size a free scale per segment
and a gain per sub-block chosen by the encoder take the place of the exponent bits.

### 3.10 Vector-coded weights: `VQ4B7_BOOK16`

`VQ4B7_BOOK16` is `VQ4B6_BOOK32` with one more bit per code and half as many books of twice the size:
65 bytes per row segment of 256 weights, and the same 4096-byte table at the end of every plane.

```text
byte 0                B, the base byte, any value
byte 1 + ib           sub-block descriptor: book b in bits 0..3, twin t0 in bit 4, twin t1 in bit 5,
                      gain g in bits 6..7
bytes 9 + 7 ib .. +6  the 7-bit codes: the code of weights 32 ib + 4 m + j, j in [0,4), in bits
                      7 m .. 7 m + 6 of this little-endian 56-bit field; its bits 0..5 are the entry
                      i, bit 6 the complement s
c = s ^ (t0 and j >= 2) ^ (t1 and j odd)
v = T[256 b + 4 i + j]       if c = 0, an int8
v = -1 - T[256 b + 4 i + j]  if c = 1
w = v * (5 + g) * (1 + (B mod 8) / 8) * 2^(floor(B / 8) - 32)
```

As one little-endian word, a code's four weights are
`word ^ (s ? 0xffffffff : 0) ^ (t0 ? 0xffff0000 : 0) ^ (t1 ? 0xff00ff00 : 0)`, so each stored book serves as
four. `T` is data: 16 books of 64 entries of four int8 values, any bytes valid, and two planes may hold
different tables. Every bit pattern of a segment is valid. Exactness, the bound of `2^22` on a sub-block's
sum, the row factor and its bits, the missing exact zero, the search, the row stretch and the rounding of
the bases are those of Section 3.9. The producer's books are `tools/artifact/vq4b7.py::BOOKS`; the decode
oracle is the formula above (`tools/reference/deepseek_v4_1_flash/ninfer_decode.py`).

## 4. Grouped signed-integer tensor model

### 4.1 Shape and group axis

For the four grouped signed-integer schemes, let a logical quantized weight tensor have rank
`r >= 1`, a positive `K`, and shape:

```text
[D0, D1, ..., D(r-2), K]
```

For `r = 1`, this notation reduces to `[K]` with no leading coordinate.

The last dimension `K` is always the quantization axis. Every coordinate in the leading dimensions
identifies an independent logical row. For a leading coordinate vector `p` and element index `k`:

```text
group(p, k) = (p, floor(k / G))
```

where `G` is 64 for Q4/Q5/Q6 and 32 for W8. A group never crosses a row boundary or any leading
dimension. For a rank-3 expert bank `[E, N, K]`, for example, each `(expert, row)` pair is quantized
independently; a group cannot cross from one expert to another.

The logical scale tensor therefore has shape:

```text
[D0, D1, ..., D(r-2), ceil_div(K, G)]
```

This definition does not assign meanings such as output channel, expert, adapter, or convolution
axis to the leading dimensions. A checkpoint adapter owns any reshape or transpose needed to place
the intended quantization axis last before encoding. It is an abstract scheme definition. The
currently implemented `row-split-k128-v1` layout and canonical producer accept only positive rank-two
matrices `[N,K]`; supporting a higher-rank physical tensor requires an explicitly registered layout
and implementation, or a model recipe that defines a semantics-preserving rank-two reshape.

### 4.2 Final partial group

`K` need not be divisible by `G` at the scheme level. The final group of each row contains
`K - floor(K / G) * G` logical values when that number is nonzero. Its scale and codes are computed
from those logical values only.

A storage layout may physically extend that group or pad the tensor further, subject to all of the
following:

- padding is not part of the logical tensor shape;
- padding must not change any logical scale or code;
- padding must not change any decoded logical value or observable operator result;
- a reader obtains logical and physical extents from its artifact contract and never guesses them
  from payload length.

The scheme does not choose a padded extent, alignment multiple, whether padding is stored, or the
canonical contents of materialized padding. Each storage layout defines those matters and validates
them at its own boundary. A logical encoder produces no physical padding.

## 5. Grouped signed-integer code domains

All four schemes are zero-point-free, weight-only signed-integer schemes. “Symmetric” in this
document means that reconstruction is `scale * signed_code` with zero point zero. It does not mean
that every legal interval has equal positive and negative magnitude.

### 5.1 Q4, Q5, and Q6

The logical code is a two's-complement signed integer of the stated width:

| Scheme | Width | Sign bit | Legal code interval | `qmax` used by reference encoder |
|---|---:|---:|---:|---:|
| `Q4G64_F16S` | 4 | `0x8` | `[-8, 7]` | 7 |
| `Q5G64_F16S` | 5 | `0x10` | `[-16, 15]` | 15 |
| `Q6G64_F16S` | 6 | `0x20` | `[-32, 31]` | 31 |

Every bit pattern of the stated logical width is valid. Conversion between an unsigned logical word
`u` and signed code `q` is:

```text
q = u                         if u < 2^(b - 1)
q = u - 2^b                   otherwise
```

This is not offset binary, sign-magnitude encoding, a codebook index, or an unsigned GPTQ/AWQ
zero-point convention. A storage layout may split or reorder the bits, but after layout decoding the
logical word and signed value must be exactly those defined here.

### 5.2 W8

`W8G32_F16S` uses an 8-bit two's-complement signed code with the deliberately restricted interval
`[-127, 127]`. The byte pattern `0x80`, which would represent `-128`, is outside the valid artifact
language. The project-owned quantizer must never emit it; decoding semantics are defined only for a
valid code stream.

This restriction is part of the scheme, not an encoder preference. A kernel may use a native
signed-byte load because the registered conversion path establishes the code invariant; that
implementation convenience does not make `-128` legal. The trusted local runtime does not rescan
the complete W8 payload solely to prove an invariant already established by its producer.

## 6. Grouped signed-integer scale and reconstruction semantics

### 6.1 Scale representation

Each logical group has exactly one IEEE-754 binary16 scale. It is a dequantization multiplier, not
an inverse scale. There is no zero point, offset, minimum, secondary scale, block exponent, or
codebook.

A valid scale is either:

- positive zero, binary16 bit pattern `0x0000`; or
- a finite positive binary16 normal or subnormal number.

Negative finite values, negative zero, positive or negative infinity, and every NaN are invalid.
Positive binary16 subnormals are valid; consumers must preserve their defined value. In particular,
the minimum positive binary16 scale is `2^-24`, bit pattern `0x0001`.

If a stored scale is positive zero, every logical code in that group must be zero. The converse is
not required: a valid representation may have a positive scale and all-zero codes. The canonical
reference encoder nevertheless emits the unique `scale = +0, codes = 0` representation for an
all-zero source group.

### 6.2 Abstract reconstruction

Let `q[p, k]` be the signed code and `s[p, g]` the binary16 scale for group `g`. The represented
weight is:

```text
g         = floor(k / G)
s32       = exact_binary16_to_binary32(s[p, g])
w_hat[p,k] = binary32(s32 * binary32(q[p, k]))
```

This binary32 expression is the mathematical conformance oracle. Every legal signed code is exactly
representable in binary32, every binary16 value expands exactly to binary32, and their product is
the scheme's represented value. A kernel need not materialize that product or use binary32 at every
stage; its operator-level result is qualified against this oracle with the Op's named criterion for
that implementation profile.

The formula `code / scale` is wrong: the stored scale is a multiplier. An independent scheme decoder
or exact oracle that introduces a zero point, recenters the code interval, or converts the scale
through BF16 implements a different numerical contract. A production kernel may use lower-precision
internal staging, different accumulator precision, or another reduction association; these are
implementation choices, and the observable operator result must pass the Op's named criterion
against the same oracle.

### 6.3 Logical storage cost

For code width `b`, group size `G`, and one 16-bit scale per group, the ideal logical cost for full
groups is:

```text
logical_bits_per_weight = b + 16 / G
```

This produces the values in Section 1. It excludes partial-group overhead, tensor metadata, physical
padding, alignment, indexes, integrity data, and layout-specific duplication. It must not be quoted
as the exact `.ninfer` artifact size.

The apparently finer W8 group is intentional. Q4, Q5, and Q6 retain one shared G64 grouping model
across their existing converter, codec, and kernel paths, while W8G32 is the one current W8
geometry used by the registered Qwen3.8-27B inventory. The assignment of that geometry to model roles
belongs to checkpoint recipes, not to the scheme definition. Its 16-bit scale contributes 0.5 bit
per weight at G32, while the scale contributes 0.25 bit per weight to Q4 at G64; both are 6.25% of
their code payload. This cost calculation explains why the finer W8 grouping is affordable. It is
not independent quality evidence or a claim that G32 is universally optimal.

## 7. Canonical grouped signed-integer reference encoder

### 7.1 Purpose and input boundary

The canonical profile identity is `MAXABS_F16_RECIP_RNE_V1`. NInfer owns exactly one current
canonical profile for the four grouped signed-integer schemes, providing conversion consistency,
converter parity, and artifact verification. It is a per-row, per-group symmetric
maximum-absolute-value encoder. It fixes the arithmetic order used by the registered converter.
Direct division during code selection is not interchangeable with its reciprocal-multiply order at
rounding boundaries. It does not encode `NVFP4`.

The current implementation applies this profile to positive rank-two matrices, rejects non-finite
source values and unrepresentable scales, and defines physical tail padding through
`row-split-k128-v1`.

The checkpoint adapter supplies a logical tensor in the shape and axis convention of Section 4.
Each source value is converted to IEEE-754 binary32 using round-to-nearest, ties-to-even before group
processing. Finite BF16 and binary16 values convert exactly; finite binary32 values are unchanged.
If a source value cannot be represented as finite binary32, the encoder fails. NaN and infinity are
never quantized silently.

All binary32 and binary16 operations below use round-to-nearest, ties-to-even. No flush-to-zero is
permitted where it would change a specified binary16 scale. A bit-level host/software implementation
of this ordered algorithm is the encoder oracle. A production CPU or GPU converter may use faster
arithmetic only after parity with that oracle is established on the conformance boundaries in
Section 12.

### 7.2 Per-group algorithm

For one logical group of finite binary32 values `x[i]`, let `(qmin, qmax)` be the interval for the
selected scheme. The canonical result is:

```text
amax = max_i(abs(x[i]))                         # binary32 values

if amax == +0:
    scale16 = binary16(+0)
    code[i] = 0 for every i
else:
    raw_scale32 = round_f32(amax / binary32(qmax))
    scale16     = round_f16(raw_scale32)

    if scale16 == +0:
        scale16 = binary16_from_bits(0x0001)    # 2^-24 underflow rescue

    if scale16 is not finite and positive:
        fail

    scale32 = exact_binary16_to_binary32(scale16)
    inv32   = round_f32(binary32(1.0) / scale32)

    for every i:
        normalized32 = round_f32(x[i] * inv32)
        rounded       = round_to_integral_ties_to_even(normalized32)
        code[i]       = clamp(rounded, qmin, qmax)
```

`qmax`, not `abs(qmin)`, is the scale denominator. Thus Q4 uses 7, Q5 uses 15, Q6 uses 31, and W8
uses 127. The clamp happens after integral rounding. The W8 result therefore never emits `-128`.

The integral rounding examples are:

```text
+0.5 ->  0       -0.5 ->  0
+1.5 ->  2       -1.5 -> -2
+2.5 ->  2       -2.5 -> -2
```

The sequence `inv32 = round_f32(1 / scale32)` followed by
`normalized32 = round_f32(x * inv32)` is normative for this encoder. Replacing it with
`round_f32(x / scale32)` can select a different integer code even though the real-number
expressions are algebraically equivalent.

If conversion of `raw_scale32` to binary16 produces infinity, encoding fails rather than storing it
or silently clipping the scale. If a nonzero `raw_scale32` rounds to binary16 zero, the explicit
`0x0001` rescue preserves a positive dequantization scale. An all-zero group is handled before the
reciprocal and always produces positive-zero scale and zero codes.

### 7.3 Alternative encoders

The scheme identity is determined by the persistent representation and reconstruction contract,
not by how a converter found its codes. A documented upstream, calibrated, or error-optimized
encoder may emit the same four schemes if all output codes and scales satisfy Sections 4 through 6.

Such an encoder is not an implicit NInfer user option and cannot silently replace the canonical
reference path. Its exact recipe and provenance belong to the selected checkpoint's quantization
policy, and its cited upstream quality evidence applies only to that checkpoint and recipe. If it
needs a zero point, different group geometry, different scale type, codebook, shared exponent, or
different reconstruction equation, it is a different scheme and must pass the admission process in
Section 11.

Any change to the canonical algorithm that can alter a code or scale creates a new encoder-profile
version. It does not change the quantization scheme when the resulting representation still obeys
Sections 4 through 6, but it must be distinguishable in checkpoint provenance and must never replace
`MAXABS_F16_RECIP_RNE_V1` silently. NInfer still exposes only the one profile selected by each
current checkpoint recipe; profile versioning is provenance, not a user-facing quality menu.

## 8. Conformance responsibilities

### 8.1 Producer and encoder

A conforming producer must:

- emit only a registered numeric format;
- preserve each direct logical word exactly when no source-type conversion is requested;
- apply only a source-type conversion explicitly defined by the checkpoint recipe;
- for a quantized format, preserve the logical shape and last-axis group rule;
- for a grouped signed-integer format, emit one valid binary16 scale per logical group and only
  legal signed codes, including never emitting W8 `-128`;
- for `NVFP4`, emit only valid E2M1 code words, nonnegative finite E4M3FN scale words, and one finite
  positive FP32 weight divisor under Section 3.3;
- for `FP8_E4M3FN_ROW_BF16S`, emit finite signed E4M3FN codes and valid nonnegative
  BF16 row multipliers, with positive-zero scales restricted to zero-code rows
  under Section 3.4;
- record enough checkpoint-recipe provenance for the artifact producer to identify how the values
  were derived;
- when an encoder converts floating-point source values, fail rather than silently quantize
  non-finite source data or emit an unrepresentable scale.

Direct BF16 and FP32 formats can represent non-finite words, so their presence is not a producer
error by itself. Whether such a word is allowed in one tensor is a checkpoint-recipe constraint.
Physical padding is produced and validated by the selected storage layout, not by the logical direct
or quantization encoder.

Only a grouped signed-integer encoder claiming canonical-reference parity must reproduce Section 7
bit for bit. Another approved checkpoint recipe may choose different valid words for any
quantization scheme, but it cannot change their registered meaning.

### 8.2 Container and layout

The `.ninfer` container and each registered storage layout must:

- identify the numeric format unambiguously;
- preserve logical shape separately from any physical padded extent;
- reconstruct every direct logical word exactly;
- for grouped signed-integer formats, make the number and ownership of logical groups unambiguous
  and reconstruct every signed code and binary16 scale without inference from a kernel
  implementation;
- for `NVFP4`, reconstruct every E2M1 code word, natural E4M3FN scale word, and the matrix FP32
  divisor under Section 3.3;
- define its canonical physical-padding contents and producer responsibilities, if it materializes
  padding;
- reject unknown formats and unsupported format/layout combinations;
- define the structural checks needed to locate and decode the payload.

The container must not embed an open-ended `(bits, group_size, scale_dtype)` constructor that makes
unregistered combinations valid. Its representation resolves to one closed canonical identity;
that representation belongs to the container contract.

### 8.3 Verifier, loader, and binder

Project-owned producers establish the applicable value invariants while writing the artifact:
direct-word preservation under Section 3.1, legal grouped signed-integer identities, codes, and
scales under Section 3.2 and Sections 4 through 7, and legal `NVFP4` words and divisor under
Section 3.3, and legal row-scaled FP8 words under Section 3.4.
Section 7 governs only a producer claiming the canonical grouped signed-integer encoder
profile. The layout codec
preserves those already selected words and owns canonical physical padding. The offline checkpoint
verifier checks the complete target inventory and representative source-to-artifact values.

The runtime reader establishes numeric-format identity, layout compatibility, logical and physical
extents, encoded size, alignment, and payload bounds. The model binder then establishes the exact
format/layout/consumer/shape/compute-profile/GPU whitelist and any cheap role-specific invariant it
needs directly. The generic parser does not own that target support matrix.

The runtime intentionally does not scan every code, scale, direct word, or padding byte of a locally
generated artifact before upload. Consumers may rely on the registered producer's value contract;
codec and operator tests independently protect the representation and numerical interpretation.

### 8.4 Kernel and operator

A consuming kernel or model component must interpret direct logical words according to Section 3.1,
grouped signed-integer identities, codes, and scales according to Section 3.2 and Sections 5 and 6,
`NVFP4` words and divisor according to Section 3.3, and row-scaled FP8 according
to Section 3.4. It may choose its private fusion, reduction,
staging, and intermediate precision; the observable Op result is qualified against the independent
oracle with the Op's named criterion for that implementation profile. Kernel implementation details
do not alter the persistent format and must not be needed to decode an artifact independently.

There is no mandatory generic unpack-to-dense fallback. If NInfer has not implemented the exact
combination required by a selected target, conversion or loading fails explicitly rather than
changing formats or selecting a slower compatibility path. Whether a container/runtime permits
load-time persistent repacking is outside this numeric-format contract and cannot change the numeric
meanings defined here.

## 9. Checkpoint and model boundary

This registry does not say where any of the fifteen formats are used. A checkpoint numeric-format
document must separately define, for every persisted source tensor or derived tensor:

- its source checkpoint identity and source tensor or derivation;
- its logical shape and axis interpretation;
- its selected registered direct format or quantization scheme;
- any source-type conversion and, for quantization, its encoder-profile provenance;
- any fusion, concatenation, permutation, flattening, or transpose performed before encoding;
- the cited upstream/public evidence and engineering rationale used to select the complete lossy
  checkpoint recipe.

Those facts may differ between exact checkpoints in the same family. Attention and MLP projections,
MTP predictors, vision towers, embeddings, and output heads receive no automatic assignment from
their role names. Section 4 defines grouped signed-integer numerics for any rank, but the row-split
storage implementation is rank two; a higher-rank recipe must explicitly register its physical
layout or define the reshape used by its compiled target.

Similarly, a format's presence in a `.ninfer` artifact does not prove runtime support. The selected
model implementation must bind that tensor to a supported model consumer or operator path on the
current execution platform.

## 10. Explicit exclusions

The registry contains no implicit or reserved support for:

- other direct scalar types, including `FP16`, `FP64`, signed widths other than `I32`, and unsigned
  integers;
- other integer widths, including Q2 and Q3;
- alternate group sizes for the four accepted code widths;
- asymmetric or affine quantization with zero points, other than the per-32 min term of
  `GGML_Q5_K` (Section 3.6);
- per-channel schemes disguised as an arbitrary group size;
- codebook formats such as NF4, other than the three IQ lattice grids of Section 3.6, the 64
  books of `MXB3_BOOK64` (Section 3.8) and the stored books of `VQ4B6_BOOK32` and
  `VQ4B7_BOOK16` (Sections 3.9 and 3.10);
- other GGUF K-quant, I-quant, or legacy types, and GGUF block structures as aliases of another
  scheme; the four `GGML_` formats are exact codecs with their own names;
- GPTQ or AWQ serialization dialects as scheme aliases;
- any other persistent FP8, FP4, microscaling, or shared-exponent format; `NVFP4` registers only
  the exact E2M1/E4M3FN/divisor contract in Section 3.3, the row-scaled FP8 identity
  registers only the E4M3FN/BF16-multiplier contract in Section 3.4, and `MXFP4_E2M1` only the
  E2M1/UE8M0-per-32 contract in Section 3.7 (no MXFP6, MXFP8 or MXINT8), and `MXB3_BOOK64`,
  `VQ4B6_BOOK32` and `VQ4B7_BOOK16` only Sections 3.8 to 3.10;
- activation, KV-cache, or recurrent-state quantization.

These are exclusions, not judgments that the methods are poor. They have materially different
numeric or storage contracts, or no demonstrated need in a selected NInfer target. Their existence
in llama.cpp, TensorRT-LLM, vLLM, a model release, or a hardware library is research evidence only;
it does not create a NInfer registry entry, loader branch, conversion option, or kernel obligation.

Binary16 remains the scale component denoted by `F16S`; that use does not imply a direct `FP16`
format. The internal execution names `BF16_CTRL`, `FP32_CTRL`, and `I32_CTRL` are not persistent
registry identities.

## 11. Admission and retirement

### 11.1 Admission trigger

A new numeric format is considered only when an accepted, measurable requirement of a real selected
checkpoint target cannot be met by the current registry and the candidate has a concrete benefit.
Cartesian completeness, upstream popularity, theoretical elegance, or a desire to reserve future
IDs is insufficient.

The proposal must provide:

- the exact checkpoint tensors that need the format;
- the exact logical-word or code/scale representation and reconstruction oracle;
- any required source conversion or a defined quantization encoder;
- for a lossy format, cited credible upstream/public evidence or implementation precedent supporting
  acceptable quality for that checkpoint;
- the intended persistent layout and validation strategy;
- useful operator and kernel paths for the current execution platform;
- measured local value in model residency, verified context, decode, or prefill, together with the
  cited upstream basis for acceptable quality;
- an explanation of why an existing format cannot provide that value and, if the proposal is
  additive, the unique active tensor role that prevents replacement of an existing format;
- the ongoing converter, verifier, loader, kernel, and documentation cost.

NInfer relies on credible publisher, upstream, or public quality evaluation to select a lossy
candidate; independent model-quality qualification is not a local admission deliverable. NInfer
must still verify the exact artifact's structural correctness, codec reconstruction, operator
numerics, runtime behavior, memory use, and end-to-end performance on its own target.

### 11.2 Review outcome

Admission is an explicit project decision. If accepted, the format receives a new canonical name
whose semantics are fully defined before container and consumer support are merged. No existing name
may be silently reinterpreted.

NInfer prefers replacement to permanent accumulation. A format is retired when a new format
supersedes it for all selected targets, when no active checkpoint recipe uses it, when its sole
target is removed, or when its maintenance cost is no longer justified by an active role. The old
converter, loader, dispatch, kernels, and active requirements are removed together after affected
artifacts are regenerated. The project does not keep aliases, fallback readers, deprecated options,
or compatibility shims solely to preserve a project-owned historical format.

Removing implementation support does not permit old artifacts to be decoded under a different
meaning. A retired canonical name is not reused or reinterpreted for another meaning. Historical
evidence may retain the old definition, while the current registry lists only what the current
NInfer product owns.

### 11.3 Admission record: the GGUF block formats (2026-11-29)

`GGML_IQ1_M`, `GGML_IQ2_XXS`, `GGML_IQ2_XS` and `GGML_Q5_K` are admitted for the
`deepseek-v4.1-flash/gsq-rco-coder` target (`deepseek-v4.1-flash-artifact.md`):

- **Tensors.** The 120 routed-expert matrices of the GSQ-RCO Coder GGUF (gate and up in one codec
  per layer, down in one codec per layer) use the three IQ formats; the attention `q_b` and
  output projections, shared experts, Engram key/value projection, token embedding and head use
  `GGML_Q5_K`.
- **Need.** The checkpoint's quality exists only in these exact codes: GSQ and RCO learned the
  grid indices, signs and scales themselves, and no registered format represents them
  losslessly (the IQ codes are E8-lattice codebook indices, and Q5_K is affine).
  Requantization would discard the published result.
- **Quality basis.** The publisher's own evaluation of this exact quantization (ISTA-DASLab:
  SWE-bench Verified 77.0, LiveCodeBench v6 88.57 at reasoning effort 50). NInfer ingests the
  values unchanged and qualifies its operators against the exact oracle.
- **Representation and oracle.** Section 3.6; the oracle is the stored-field formula, independent
  of production code.
- **Layouts.** `iq-lane-tiles-v1` (a lossless bit rearrangement for the sm_120a and gfx1201 expert
  kernels) and `ggml-block-rows-v1` (the GGUF bytes); `storage-layouts.md` Sections 7 and 8.
- **Kernels.** Exact int8 decoding of every code with int8 activations quantized per 32 on
  sm_120a (mma m16n8k32) and gfx1201 (iu8 WMMA and dot4), prototyped and measured in the
  target's M0 stage.
- **Cost.** One converter, one layout codec, the kernels and these definitions; the formats retire
  with their only target.

### 11.4 Admission record: `MXFP4_E2M1` (2026-11-29)

`MXFP4_E2M1` is admitted for the DSpark drafter of `deepseek-v4.1-flash/gsq-rco-coder`
(`deepseek-v4.1-flash-artifact.md` Section 10, plans/deepseek-v4.1-flash.md decision D4):

- **Tensors.** The routed experts kept by the drafter (64 of 128 per stage, three stages; `w1`,
  `w3` and `w2` of each) of `deepseek-ai/DeepSeek-V4.1-Flash-1017`'s `mtp.*` namespace, which the
  checkpoint stores as MXFP4.
- **Need.** The checkpoint's experts exist only as these codes. `E2M1G16_E4M3FN` represents them
  exactly too (a power-of-two scale is an E4M3FN multiple of two E2M1 groups), but it needs
  4.5 bits per weight, a per-matrix FP32 multiplier spanning the scales' 14-binade range and a
  different kernel; `MXFP4_E2M1` stores the source's 4.25 bits per weight unchanged and fits the
  existing int8 expert kernels with one power-of-two factor per 32 weights.
- **Quality basis.** Lossless ingest of the publisher's checkpoint; the target's M0 stage measured
  the drafter's acceptance with these exact experts (0.803 per-hop on generated coding text
  under p-less 1.5 with the 64-expert pruning, against 0.806 with all 128).
- **Representation and oracle.** Section 3.7.
- **Layout.** `iq-lane-tiles-v1` (`storage-layouts.md` Section 8.6), a lossless rearrangement into
  the routed-expert record of Section 8.5 of that document.
- **Kernels.** The sm_120a `iq_clamped_experts` routes: E2M1 codes decode exactly to int8 twice
  their value, int8 MMA with I8G32 activations, and each 32-weight sum scaled by `2^(s − 128)`.
- **Cost.** One layout codec, one kernel decode and these definitions; the format retires with
  the drafter.

### 11.5 Admission record: `MXB3_BOOK64` (2026-12-21)

`MXB3_BOOK64` is admitted for the routed experts of `deepseek-v4.1-flash` builds from the 1214
checkpoint, one record plane at a time (gate and up together, or down):

- **Need.** The checkpoint stores experts as MXFP4 (136 bytes per 256 weights). The step below it was
  `GGML_IQ2_XS` (74 bytes), and expert precision is the largest source of the build's decision error.
- **Quality basis.** Importance-weighted squared error relative to the source, over 135 matrices of 45
  experts that did not train the books: 0.0124 at 105 bytes, against 0.0816 for `GGML_IQ2_XS`,
  0.0298 for GGUF IQ3_XXS (98 bytes) and 0.0190 for IQ3_S (110 bytes) with the same importances. The
  GGUF formats fit new scales; this one keeps the source's exponents and only merges its 15 values
  into eight.
- **Books.** Weighted k-means over the source values of 177 experts from all 40 layers (one optimal
  eight-level quantizer per book), rounded to 1/16. The drafter's experts were not examined; they keep
  `MXFP4_E2M1`.
- **Representation and oracle.** Section 3.8.
- **Layout.** `iq-lane-tiles-v1` (`storage-layouts.md` Section 8.7).
- **Kernels.** The existing int8 expert kernels: book entries are the int8 weight codes, and the
  exponent offset is an integer level per 32 weights.
- **Cost.** One table, one encoder, one layout codec and one kernel decode per device; the format
  retires with its target.

### 11.6 Admission record: `VQ4B6_BOOK32` (2026-12-21)

`VQ4B6_BOOK32` is admitted for the routed experts of `deepseek-v4.1-flash` builds from the 1214
checkpoint, one record plane at a time (gate and up together, or down):

- **Need.** About two thirds of the build's expert planes are `GGML_IQ1_M` (56 bytes per 256 weights),
  its least exact codec. This one replaces it at 57 bytes plus 4096 bytes per plane.
- **Quality basis.** Both codecs with their best plain encoder. Importance-weighted squared error over
  135 matrices of 45 experts that did not train the books: 0.102 against 0.149. Relative squared error
  of the router-weighted expert output on 2752 captured reply rows of 42 other experts in 14 layers:
  the ratio to `GGML_IQ1_M` has median 0.654 and maximum 0.701. The reply rows come from few sessions.
- **Books.** Weighted vector k-means with a book and a gain chosen per 32 weights, over source rows of
  experts from all 40 layers, rounded to int8.
- **Representation and oracle.** Section 3.9.
- **Layout.** `iq-lane-tiles-v1` with a table after each plane's chunks (`storage-layouts.md`
  Section 8.8).
- **Kernels.** The existing int8 expert kernels: book entries and their complements are the int8 weight
  codes, and the gain is an integer level per 32 weights. The books and their twins are staged in shared memory
  per job and plane.
- **Cost.** One encoder, one layout codec and one kernel decode per device; the format retires with its
  target.

### 11.7 Admission record: `VQ4B7_BOOK16` (2026-12-22)

`VQ4B7_BOOK16` is admitted for the routed experts of `deepseek-v4.1-flash` builds from the 1214
checkpoint, one record plane at a time (gate and up together, or down):

- **Need.** `GGML_IQ2_XXS` planes (66 bytes per 256 weights) are the build's second-largest group. This
  format replaces them at 65 bytes plus 4096 bytes per plane.
- **Quality basis.** All codecs with their best plain encoder. Importance-weighted squared error over 135
  matrices of 45 experts that did not train the books: 0.068, against 0.094 for `GGML_IQ2_XXS` and 0.071
  for `GGML_IQ2_XS`. Relative squared error of the router-weighted expert output on 1296 captured reply rows
  of 17 experts in 7 layers, measured with interim books: the ratio to `GGML_IQ2_XXS` has geometric mean
  0.64 and maximum 0.73, the ratio to `GGML_IQ2_XS` 0.91 and 1.00. The reply rows come from few sessions.
- **Books.** As for `VQ4B6_BOOK32` (Section 11.6).
- **Representation and oracle.** Section 3.10.
- **Layout.** `iq-lane-tiles-v1` with a table after each plane's chunks (`storage-layouts.md`
  Section 8.9).
- **Kernels.** Those of `VQ4B6_BOOK32` with another chunk and code width.
- **Cost.** It shares the encoder source, the table handling and the kernel structure of `VQ4B6_BOOK32`; the
  format retires with its target.

## 12. Required conformance evidence

Implementation of this document is protected at the representation boundary, not by tests that scan
enum spellings or private kernel layout. The retained codec and encoder evidence covers:

- exact representative BF16, FP32, and I32 word round trips, including signed zeros, subnormals, NaN
  payload bits, and integer extrema, plus rejection of implicit cross-type encoding;
- Q4, Q5, Q6, and W8 plane bit order, legal interval endpoints, encoded-size geometry, partial-K zero
  padding, consecutive row views, and arbitrary row gathers;
- all 16 E2M1 words, all 256 E4M3FN words, NVFP4 scale/divisor validity, the exact divisor-based
  reconstruction equation, and known block-scale swizzle offsets;
- canonical binary16 scale rounding, reciprocal-multiply rather than direct division, positive and
  negative ties-to-even, minimum-subnormal rescue, and rejection of non-finite or overflowing source
  groups;
- canonical quantization followed by exact stored code/scale decode for a partially populated group;
- bit-exact agreement of the GGUF block decoders with gguf-py on random and real blocks, the
  `iq-lane-tiles-v1` field placement against a scalar placement written from its definition, and
  the exact decoded-value comparison of a converted artifact against its GGUF source.

For direct formats, the independent decode oracle is the abstract logical word in Section 3.1. For
grouped signed-integer formats, it is the binary32 reconstruction in Section 6.2. Their canonical
encode oracle is a bit-level host/software implementation of the ordered algorithm in Section 7;
production converters claiming that profile require parity against it rather than defining the
oracle through their own arithmetic. The `NVFP4` decode oracle is the E2M1/E4M3FN/FP32 divisor
reconstruction in Section 3.3; its current producer is protected by exact source-word comparison
rather than Section 7. An NVFP4 Op oracle starts from the represented public activation and this
exact-decoded persistent weight. A site-level activation divisor and any private activation
quantization do not alter the ideal Op formula; their numerical effects are covered by the
production route's output criterion rather than reproduced inside the oracle. Numerical operator
tests separately protect the combinations used by the registered target, including their public
input/output formats, output tolerance, and real target shapes. Private activation quantization,
staging, and accumulation remain implementation choices.

## 13. Integration summary

This decision leaves directory, metadata encoding, integrity, sharding, and physical-layout choices
to the container and layout contracts. This numeric-format decision does not leave the following
questions open:

- persistent quantized weights use the four grouped signed-integer identities,
  `NVFP4`, `FP8_E4M3FN_ROW_BF16S`, the two routed-expert FP4 formats, the four GGUF block
  formats, `MXFP4_E2M1`, `MXB3_BOOK64`, `VQ4B6_BOOK32`, or `VQ4B7_BOOK16`; no spelling constructs another scheme;
- direct persistent tensors use only `BF16`, `FP32`, and `I32`, with the exact logical words in
  Section 3.1;
- quantization groups run along the final logical dimension and never cross a leading coordinate;
- the four grouped signed-integer formats use one finite nonnegative binary16 multiplier per group,
  with codes and reconstruction defined in Sections 5 and 6;
- `NVFP4` uses E2M1 codes, one E4M3FN scale per K-axis group of 16, and one positive FP32 matrix
  divisor under Section 3.3;
- the canonical `MAXABS_F16_RECIP_RNE_V1` encoder applies only to the four grouped signed-integer
  formats and uses FP16-rounded scale followed by binary32 reciprocal-multiply;
- the container, checkpoint recipe, compute profile, and runtime-state codecs remain separate
  contracts.

The `.ninfer` container specification references these definitions rather than restating or
specializing them for one model. A model-specific numeric recipe may select and combine the formats,
but it cannot redefine them. This is the boundary that allows NInfer to add deeply optimized
checkpoints without turning the core tensor representation into either one model's artifact or an
unbounded compatibility framework.
