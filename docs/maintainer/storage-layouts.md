# NInfer Persistent Storage Layouts

This reference records the persistent tensor layouts and required-resource encoding used by current
`.ninfer` artifacts, including alignment, byte order, padding, encoded-size rules, and logical
decode. Numeric semantics come from [`tensor-formats.md`](tensor-formats.md); framing and object
ranges come from [`artifact-container.md`](artifact-container.md).

## 1. Registered identities

The storage registry contains exactly these identities:

| Identity | Kind | Compatible numeric formats | Logical shape | Object alignment |
|---|---|---|---|---:|
| `contiguous-le-v1` | tensor layout | `BF16`, `FP32`, `I32` | rank `0..16` | 256 bytes |
| `row-split-k128-v1` | tensor layout | `Q4G64_F16S`, `Q5G64_F16S`, `Q6G64_F16S`, `W8G32_F16S` | rank 2 `[N,K]` | 256 bytes |
| `blockscale-k16-m128x4-v1` | tensor layout | `NVFP4` | rank 2 `[N,K]`, `N % 128 == 0`, `K % 64 == 0` | 256 bytes |
| `raw-bytes-v1` | resource encoding | not applicable | nonempty byte string | 1 byte |
| `row-scale-v1` | tensor layout | `FP8_E4M3FN_ROW_BF16S` | positive rank 2 `[N,K]` | 256 bytes |
| `moe-expert-tiles-v1` | tensor layout | `F3G32_E4M3FN`, `E2M1G16_E4M3FN` | rank 3 `[E,H,I]`, `H % 128 == 0`, `I % 128 == 0` | 256 bytes |
| `ggml-block-rows-v1` | tensor layout | `GGML_Q5_K` | rank 2 `[N,K]` or 3 `[G,N,K]`, `K % 256 == 0` | 256 bytes |
| `iq-lane-tiles-v1` | tensor layout | `GGML_IQ1_M`, `GGML_IQ2_XXS`, `GGML_IQ2_XS`, `MXFP4_E2M1`, `MXB3_BOOK64`, `VQ4B6_BOOK32`, `VQ4B7_BOOK16` | rank 3 `[E,N,K]`, `N % 16 == 0`, `K % 256 == 0` | 256 bytes |

These are closed identities, not templates. A format/layout combination not present in the table is
unsupported. In particular, a direct format cannot use a quantized layout, grouped
signed-integer formats cannot use `contiguous-le-v1`, and `NVFP4` cannot use
`row-split-k128-v1`.

Object alignment applies to the object's payload-relative `offset` in the `.ninfer` JSON. Internal
plane offsets and padding belong to the selected layout. Inter-object padding belongs to the
container and is not included in an object's `bytes`.

The helper used below is:

```text
align_up(x, a) = ceil_div(x, a) * a
```

All formula inputs and intermediate results are nonnegative integers. The container implementation
must reject a shape or calculation that cannot be represented by its file-offset and size types.

## 2. `contiguous-le-v1`

### 2.1 Logical traversal

`contiguous-le-v1` stores direct logical words in C order: the last logical dimension varies
fastest. For shape `[D0, D1, ..., D(r-1)]`, coordinate `[i0, i1, ..., i(r-1)]` has linear index:

```text
index = (((i0 * D1 + i1) * D2 + i2) ... ) * D(r-1) + i(r-1)
```

A rank-zero shape `[]` contains one scalar word. For every other legal shape:

```text
elements = product(shape)
```

The layout performs no reshape, transpose, type conversion, or numerical canonicalization. Those
operations, when required, occur before layout encoding under the model-specific conversion recipe.

### 2.2 Word bytes

Words are serialized least-significant byte first:

| Format | Bytes per element | Stored word |
|---|---:|---|
| `BF16` | 2 | the exact 16-bit bfloat16 logical word, little-endian |
| `FP32` | 4 | the exact 32-bit IEEE-754 binary32 logical word, little-endian |
| `I32` | 4 | the exact 32-bit two's-complement logical word, little-endian |

Signed zero, subnormal, infinity, NaN payload, and integer-word behavior are determined by the
numeric-format contract. The layout only preserves the word bits.

### 2.3 Encoded size

There is no internal prefix, stride table, per-row padding, or trailing padding:

```text
payload_bytes = elements * bytes_per_element(format)
```

The tensor object's JSON `bytes` must equal `payload_bytes` exactly.

## 3. `row-split-k128-v1`

### 3.1 Logical and physical geometry

The logical tensor is a positive rank-two matrix `[N,K]`. The format supplies code width `b` and
group size `G`:

| Format | `b` | `G` | Base bytes per group `B` | High bytes per group `H` |
|---|---:|---:|---:|---:|
| `Q4G64_F16S` | 4 | 64 | 32 | 0 |
| `Q5G64_F16S` | 5 | 64 | 32 | 8 |
| `Q6G64_F16S` | 6 | 64 | 32 | 16 |
| `W8G32_F16S` | 8 | 32 | 32 | 0 |

The layout extends the last axis to a multiple of 128:

```text
K_pad              = align_up(K, 128)
groups_per_row     = K_pad / G
logical_groups     = ceil_div(K, G)
physical_group_cnt = N * groups_per_row
```

`K_pad` is physical geometry and is not added to the JSON `shape`. Because both registered group
sizes divide 128, `groups_per_row` is integral.

For the final partially logical group, lanes whose column is at least `K` have signed code zero. Its
scale remains the scale of the logical group defined by the numeric-format contract. Any complete
physical group after `logical_groups` has scale word `0x0000` and all codes zero. Physical padding
therefore cannot change a decoded logical value.

### 3.2 Payload planes

The payload contains three conceptual planes in this order:

```text
base-code plane
zero padding to a 256-byte boundary
optional high-bit plane
zero padding to a 256-byte boundary
binary16 scale plane
```

Q4 and W8 have no high-bit bytes. They still place the scale plane at the first 256-byte boundary
after the base-code plane. There is no padding after the scale plane inside the object.

Within every plane, traversal order is:

```text
row 0 group 0, row 0 group 1, ..., row 1 group 0, ...
```

Bytes belonging to one group are adjacent.

### 3.3 Base-code plane

For Q4, Q5, and Q6, let `q[i]` be lane `i`'s signed code and let:

```text
u[i] = q[i] modulo 2^b
```

be its unsigned `b`-bit two's-complement word. Each consecutive lane pair occupies one base byte:

```text
base[j] = (u[2*j] & 0x0f) | ((u[2*j + 1] & 0x0f) << 4)
```

Thus the even lane is in the low nibble and the odd lane is in the high nibble. Every G64 group
occupies 32 base bytes.

For W8, each lane occupies one byte containing its exact 8-bit two's-complement word. Lane `i`
occupies byte `i`, so every G32 group occupies 32 base bytes. The numeric-format restriction that
excludes code `-128` remains in force.

The complete base plane is the concatenation of these per-group byte sequences in plane traversal
order.

### 3.4 High-bit plane

Only Q5 and Q6 have a high-bit plane. For each lane:

```text
high[i] = (u[i] >> 4) & ((1 << (b - 4)) - 1)
```

The high-bit stream is lane-major. Within one lane, bit 4 is emitted first, followed by bit 5 for
Q6. Stream bit `t` is stored in bit `(t mod 8)` of byte `floor(t / 8)`; bit zero is therefore the
first bit of every byte.

Equivalently:

- Q5 byte 0 contains the high bit of lanes 0 through 7 in byte bits 0 through 7;
- Q6 byte 0 contains lane 0 bits 4 and 5 in byte bits 0 and 1, lane 1 bits 4 and 5 in byte bits 2
  and 3, and so on.

One Q5 G64 group occupies 8 high bytes. One Q6 G64 group occupies 16 high bytes.

### 3.5 Scale plane

Every physical group owns one 16-bit scale word. Scale words follow the same row/group traversal as
the code planes and are stored little-endian:

```text
scale_index(row, group) = row * groups_per_row + group
```

For a logical group, the word is exactly the binary16 multiplier defined by its numeric format. The
padding rule in Section 3.1 defines the scale words for wholly physical groups.

### 3.6 Plane offsets and encoded size

Let:

```text
base_bytes  = N * groups_per_row * B
high_bytes  = N * groups_per_row * H
scale_bytes = N * groups_per_row * 2

base_offset  = 0
high_offset  = align_up(base_bytes, 256)
scale_offset = high_offset + align_up(high_bytes, 256)

payload_bytes = scale_offset + scale_bytes
```

The byte ranges are:

```text
base  = [base_offset,  base_offset  + base_bytes)
high  = [high_offset,  high_offset  + high_bytes)
scale = [scale_offset, scale_offset + scale_bytes)
```

When `H = 0`, `high_bytes = 0` and `scale_offset = high_offset`. Bytes between the end of the base
plane and `high_offset`, and between the end of a nonempty high plane and `scale_offset`, are zero.

The tensor object's JSON `bytes` must equal `payload_bytes`; it does not include the gap needed to
align the following object.

For example, a Q5 tensor with shape `[2,130]` has `K_pad=256`, four groups per row,
`base_bytes=256`, `high_bytes=64`, `scale_bytes=16`, `high_offset=256`, `scale_offset=512`, and
`payload_bytes=528`.

### 3.7 Row views and row slices

Row addressability is an intrinsic property of this layout. Define:

```text
base_row_bytes  = groups_per_row * B
high_row_bytes  = groups_per_row * H
scale_row_bytes = groups_per_row * 2
```

A non-owning logical view of consecutive rows `[row_begin, row_begin + row_count)` uses:

```text
base_view  = base_offset  + row_begin * base_row_bytes
high_view  = high_offset  + row_begin * high_row_bytes   # absent when H = 0
scale_view = scale_offset + row_begin * scale_row_bytes
```

and spans `row_count * base_row_bytes`, `row_count * high_row_bytes`, and
`row_count * scale_row_bytes` in the respective planes. Its logical shape is `[row_count,K]` and it
retains the parent object's `K_pad` and `groups_per_row`. A row view is therefore three plane spans,
not one assumed-contiguous payload range.

If those rows are materialized as a standalone payload, their three row spans are concatenated in
the same plane order, with the plane offsets and zero padding recomputed from Section 3.6 using
`N=row_count`. This produces another valid `row-split-k128-v1` tensor without decoding or repacking
individual codes.

## 4. `blockscale-k16-m128x4-v1`

This layout stores only rank-two `NVFP4` matrices `[N,K]` satisfying:

```text
N > 0
K > 0
N % 128 == 0
K % 64 == 0
```

It adds no logical padding. Let:

```text
code_plane_bytes      = N * K / 2
scale_plane_offset    = align_up(code_plane_bytes, 256)
scale_plane_bytes     = N * K / 16
weight_divisor_offset = scale_plane_offset + scale_plane_bytes
payload_bytes         = weight_divisor_offset + 4
```

The payload is a row-major E2M1 packed-code plane, zero padding to `scale_plane_offset`, a
swizzled E4M3FN scale plane, and the little-endian FP32 weight-divisor word. Within each packed code
byte, the low nibble is the smaller K coordinate and the high nibble is the next coordinate.

For logical row `n`, scale-group coordinate `g=floor(k/16)`, and `K_tiles=K/64`, define:

```text
row_tile   = floor(n / 128)
row_inner  = n % 128
scale_tile = floor(g / 4)
scale_lane = g % 4
```

The scale word's byte offset within the scale plane is:

```text
(row_tile * K_tiles + scale_tile) * 512
+ (row_inner % 32) * 16
+ floor(row_inner / 32) * 4
+ scale_lane
```

Layout decoding must recover the original packed E2M1 words, natural `[N,K/16]` E4M3FN scale-word
matrix, and exact divisor word. It never decodes and re-encodes either floating-point format.

## 5. `row-scale-v1`

For logical `[N,K]`, the first `N*K` bytes are finite signed E4M3FN codes in
row-major order. BF16 row multipliers begin at `align_up(N*K,256)`; each row has
one little-endian two-byte word. Encoded size is exactly `align_up(N*K,256)+2*N`.
Only the code/scale gap is padded (zero bytes); no per-row or trailing padding is
present. Codes and scales are preserved bit-exactly, including signed-zero codes.
This layout accepts only `FP8_E4M3FN_ROW_BF16S`; it does not transpose or repack at load.

## 6. `moe-expert-tiles-v1`

The logical shape `[E,H,I]` is `E` routed SwiGLU experts of hidden width `H` and intermediate
width `I`. Expert `e` holds gate `G` and up `U`, each `[I,H]` (row = intermediate index, K =
hidden index), and down `D` `[H,I]` (row = hidden index, K = intermediate index). Codes and scales
are the words of Section 3.5 of [`tensor-formats.md`](tensor-formats.md); the multipliers and books
are not in this payload. `include/ninfer/ops/moe_experts.h` is the consumer of this byte order.

The payload is `E` records, record `e` at `e * record_bytes`. A record is a sequence of chunks of
`B` bytes, each covering 32 local rows and 128 consecutive K:

```text
B(E2M1G16) = 4096/16 + 4096/2   = 2304
B(F3G32)   = 4096/32 + 4096*3/8 = 1664

gate|up chunk (r, q) at (r * H/128 + q) * B,                  r in [0, I/16), q in [0, H/128)
down chunk    (r, q) at ((I/16) * (H/128) + r * I/128 + q) * B, r in [0, H/32),  q in [0, I/128)
record_bytes = align_up(((I/16) * (H/128) + (H/32) * (I/128)) * B, 256)
payload_bytes = E * record_bytes
```

Bytes between the last chunk and `record_bytes` are zero. Chunk `(r, q)` covers K `128 q + kappa`,
`kappa` in `[0,128)`. In a gate|up chunk local row `rho < 16` is gate row `16 r + rho` and
`rho >= 16` is up row `16 r + rho - 16`; in a down chunk local row `rho` is down row `32 r + rho`.
Lane `L = 4 g + c` (`L` in `[0,32)`) owns local rows `rho_k = g + 8 k` (`k` in `[0,4)`) and K
offsets `kappa = 32 c + i` (`i` in `[0,32)`).

F3G32 chunk. Each `(rho_k, c)` is one unit of 32 codes, code `i` at K offset `32 c + i`, with one
scale:

```text
byte 4 L + k                                  the unit's E4M3FN scale          (bytes [0,128))
u32 at 128 + 16 (32 j + L) + 4 k, j in [0,3)  code word w_j: nibble n (bits 4n..4n+3) holds code
                                              8 j + n in its low three bits and bit j of code
                                              24 + n in its high bit
```

E2M1G16 chunk. Every 16 consecutive K of a row share one scale:

```text
byte 8 L + 2 k + h                                     scale of row rho_k, K offsets
                                                       32 c + 16 h .. 32 c + 16 h + 15  (bytes [0,256))
byte 256 + 16 (32 j + L) + 4 k + b, j, b in [0,4)      codes of row rho_k at K offset 32 c + 8 j + 2 b
                                                       (low nibble) and the next K (high nibble)
```

Multi-byte words are little-endian. For `H = 2560`, `I = 640` a record has 800 gate|up and 400
down chunks: 1,996,800 bytes for F3G32 and 2,764,800 for E2M1G16, both multiples of 256, so every
record of a 256-byte aligned payload is 256-byte aligned. Layout decoding recovers the natural
`[rows,K]` code and `[rows,K/G]` scale words of each matrix exactly.

## 7. `ggml-block-rows-v1`

The payload is the GGUF super-blocks of `GGML_Q5_K` (`tensor-formats.md` Section 3.6) unchanged:
row `n` of the logical rows in C order (for `[G,N,K]`, row `g * N + n`) is `K/256` consecutive
176-byte blocks, block `q` covering K `256 q .. 256 q + 255`, and the rows follow each other with
no padding:

```text
row_bytes     = (K / 256) * 176
payload_bytes = product(shape[:-1]) * row_bytes
```

Every row starts 16-byte aligned (176 = 11 * 16), and rows `[r, r + c)` are the contiguous span
`[r * row_bytes, (r + c) * row_bytes)`. A rank-three shape names `G` row groups of one tensor
whose consumer applies a separate `[N,K]` matrix to each, as the DeepSeek-V4.1-Flash grouped
attention output does. Layout decoding returns each block's fields exactly.

## 8. `iq-lane-tiles-v1`

### 8.1 Geometry

The logical shape `[E,N,K]` is `E` matrices of `N` rows by `K` in one GGUF IQ format with block
size `B` (56, 66 or 74 bytes per 256 weights), or in `MXFP4_E2M1`, `MXB3_BOOK64`, `VQ4B6_BOOK32` or
`VQ4B7_BOOK16` with its 136-, 105-, 57- or 65-byte row segment (`tensor-formats.md` Sections 3.7 to
3.10) as the block. Matrix `e` is plane `e`; a plane is `N/16` tiles by `K/256` chunks, and chunk `(m, q)` holds the 16 blocks of rows `16 m + rho`
(`rho` in `[0,16)`) for super-block `q`:

```text
chunk_bytes   = 16 * B                      (896, 1056, 1184, 2176, 1680, 912 or 1040)
table_bytes   = 4096 for VQ4B6_BOOK32 and VQ4B7_BOOK16, else 0
plane_bytes   = (N / 16) * (K / 256) * chunk_bytes + table_bytes
chunk (m, q)  at e * plane_bytes + (m * K / 256 + q) * chunk_bytes
payload_bytes = E * plane_bytes
```

A plane's table follows its last chunk (Section 8.8). There is no padding; a chunk holds exactly the bits of its 16 blocks. Chunks are 16-byte
aligned, and every stream below starts 16-byte aligned within its chunk.

Lane `L = 4 g + t` (`L` in `[0,32)`, one 32-lane warp or wave) owns local rows `g` (`r = 0`) and
`g + 8` (`r = 1`) and, in every sub-block `ib` (K offsets `32 ib .. 32 ib + 31` of the chunk), the
eight-weight group `t` (K offsets `32 ib + 8 t .. 32 ib + 8 t + 7`). Entry `e = 2 ib + r` names the
lane's (row, sub-block) pair. All fields below are copies of the block fields of
`tensor-formats.md` Sections 3.6 to 3.9 for row `g + 8 r`; multi-byte stream words are
little-endian.

This ownership is chosen for exact int8 matrix instructions, whose K step sums in int32 and must
not mix weight scales. A sm_120a m16n8k32 step covers one sub-block of 16 rows, and its A
fragment of lane `(g, t)` holds rows `g` and `g + 8` at eight K, which (after the same K
permutation of A and B) is one grid group of each row. A gfx1201 kernel reads the same chunks with
column ownership for the 16x16x16 iu8 WMMA B layout.

### 8.2 `GGML_IQ2_XXS` chunk (1056 bytes)

```text
[0, 512)      byte 16 L + e        grid index of group t, sub-block ib
[512, 1024)   u64 at 512 + 16 L + 8 h, h in {0, 1}:
                bits 7 (2 (ib % 4) + r) .. +6 of word ib / 4    sign index of group t, sub-block ib
                bits 56 + 4 r .. 59 + 4 r of word h             scale ls of sub-block 2 t + h, row g + 8 r
[1024, 1056)  u16 at 1024 + 4 g + 2 r                           d of row g + 8 r
```

### 8.3 `GGML_IQ2_XS` chunk (1184 bytes)

```text
[0, 512)      u16 at 16 L + 2 e, ib < 4            code qs[4 ib + t] (grid index and sign index)
[512, 1024)   u16 at 512 + 16 L + 2 (e - 8), ib >= 4   code qs[4 ib + t]
[1024, 1152)  byte 1024 + 4 L + 2 h + r            scales[2 t + h] of row g + 8 r, h in {0, 1}
[1152, 1184)  u16 at 1152 + 4 g + 2 r              d of row g + 8 r
```

### 8.4 `GGML_IQ1_M` chunk (896 bytes)

```text
[0, 512)      byte 16 L + e                       qs[4 ib + t] (grid index bits 0..7)
[512, 768)    u64 at 512 + 8 L, bits 4 e .. 4 e + 3   qh nibble of group t, sub-block ib
                                                  (grid index bits 8..10 in bits 0..2, δ < 0 in bit 3)
[768, 864)    96-bit value at 768 + 12 g, bits 3 (16 r + 2 ib + h) .. +2
                                                  3-bit scale of half h of sub-block ib, row g + 8 r
[864, 896)    u16 at 864 + 4 g + 2 r              the FP16 d of row g + 8 r
```

IQ1_M's `d`, scattered over bits 12..15 of the four GGUF scale words, is gathered into one FP16
word; the 3-bit scales keep their 48 bits. A chunk therefore has the blocks' byte count.

### 8.5 Routed-expert device record

The DeepSeek-V4.1-Flash target stores a layer's routed experts as two `iq-lane-tiles-v1` tensors,
`routed_experts/gate_up` `[E, 4608, 5120]` and `routed_experts/down` `[E, 5120, 2304]`, each in
the layer's codec for that matrix (`deepseek-v4.1-flash-artifact.md`): E = 192 in an IQ codec
for a target layer, E = 64 in `MXFP4_E2M1` for a DSpark drafter stage. Row `16 m + rho` of the
gate|up matrix is gate row `8 m + rho` for `rho < 8` and up row `8 m + rho - 8` otherwise, so tile
`m` yields eight complete intermediate rows. Marked decomp also uses pairs of these same typed
plane tensors, each homogeneous within a codec pair. Its logical router row selects an inherited
plane slot or a bucket plane slot as specified in the DeepSeek artifact reference; it is not
itself a physical slot in either tensor.

The device record is the selected `gate_up` plane followed by its `down` plane: a byte
copy of two payload spans, `gate_up_plane_bytes + down_plane_bytes` long (7,741,440 to 10,229,760
bytes, the expert's GGUF byte count; 18,800,640 bytes for an MXFP4 drafter expert). It is one
contract for the sm_120a and gfx1201 expert
kernels: residency moves records byte for byte between the devices, and no device repacks them.
The record's down plane starts at a 256-byte multiple (every DeepSeek plane is a multiple of 256
bytes), and each plane's chunks are located by Section 8.1 with its own codec.

### 8.6 `MXFP4_E2M1` chunk (2176 bytes)

```text
[0, 2048)     u32 at 512 (e / 4) + 16 L + 4 (e % 4)   segment bytes 8 + 16 ib + 4 t .. +3 of row
                                                      g + 8 r: the eight codes of group t,
                                                      sub-block ib (code k, weight 32 ib + 8 t + k,
                                                      in bits 4 k .. 4 k + 3)
[2048, 2176)  byte 2048 + 16 g + 8 r + ib              scale word s[ib] of row g + 8 r
```

A lane's four code words of entries `4 j .. 4 j + 3` form one 16-byte load at `512 j + 16 L`, and
quad `g`'s sixteen scale bytes one 16-byte load at `2048 + 16 g`. The chunk holds exactly its 16
segments' bytes.

### 8.7 `MXB3_BOOK64` chunk (1680 bytes)

With sub-block `ib = 4 q + s` (`q` in {0, 1}, `s` in `[0,4)`):

```text
[0, 1536)     u32 at 512 u + 16 L + 4 (2 q + r), u in [0,3)
                bits 4 j .. 4 j + 2   the code of weight 8 t + j of sub-block 4 q + u, row g + 8 r
                bit 4 j + 3           bit u of the code of weight 8 t + j of sub-block 4 q + 3
[1536, 1664)  byte 1536 + 16 g + 8 r + ib   descriptor of sub-block ib of row g + 8 r
[1664, 1680)  byte 1664 + 2 g + r           base word of row g + 8 r
```

The eight codes of a lane's group in sub-blocks `s < 3` are the nibbles of one word with bit 3
masked off; those of sub-block 3 are the three words' top nibble bits, `((u0 >> 3) & 0x11111111) |
((u1 >> 2) & 0x22222222) | ((u2 >> 1) & 0x44444444)`. An sm_120a lane loads 16 bytes at
`16 L` of each code stream, its quad's 16 descriptor bytes and its quad's base words. A gfx1201 lane
loads one source lane's 16 bytes per stream, its own row's 8 descriptor bytes and the quad's base
words, and trades the other row's words with the lane of that row (`src/ops/r9700/mxb3_lane.h`).
The chunk holds exactly
its 16 segments' bytes.

### 8.8 `VQ4B6_BOOK32` chunk (912 bytes)

Row `g + 8 r` of a lane has sixteen codes `n = 2 ib + h`, code `n` holding weights `8 t + 4 h .. + 3`
of sub-block `ib`, in three words:

```text
[0, 512)    u32 at 16 L + 4 (2 u + r), u in [0,2)   word u
[512, 768)  u32 at 512 + 8 L + 4 r                  word 2
              bits 6 i .. 6 i + 5 of word u         code n = 5 u + i, i in [0,5)
              bits 30, 31 of word u                 bits 2 u, 2 u + 1 of code 15
[768, 896)  byte 768 + 16 g + 8 r + ib              descriptor of sub-block ib of row g + 8 r
[896, 912)  byte 896 + 2 g + r                      base byte of row g + 8 r
```

An sm_120a lane loads its 16 and 8 bytes of code words, its quad's 16 descriptor bytes and its quad's
base bytes. A gfx1201 lane loads one source lane's 16 and 8 bytes of code words, its own row's 8
descriptor bytes and the quad's base bytes, and trades the other row's words with the lane of that
row (`src/ops/r9700/vq4_lane.h`). The chunk holds exactly its 16 segments' bytes.

After its last chunk every `VQ4B6_BOOK32` plane stores its book table, 4096 bytes: byte
`128 b + 4 i + j` is the int8 weight `j` of entry `i` of book `b`. The planes of a routed-expert record
(Section 8.5) are then 5,257,216 bytes (gate|up, its table at byte 5,253,120) and 2,630,656 bytes (down,
its table at byte 2,626,560), and stay 256-byte aligned. A record moves with its tables; a kernel takes
the table of the plane it decodes.

### 8.9 `VQ4B7_BOOK16` chunk (1040 bytes)

Row `g + 8 r` of a lane has sixteen codes `n = 2 ib + h`, code `n` holding weights `8 t + 4 h .. + 3`
of sub-block `ib`. They form one 112-bit stream, code `n` in bits `7 n .. 7 n + 6`, stored as three
words and a halfword:

```text
[0, 512)     u32 at 16 L + 4 (2 u + r), u in [0,2)   stream bits 32 u .. 32 u + 31
[512, 768)   u32 at 512 + 8 L + 4 r                  stream bits 64 .. 95
[768, 896)   u16 at 768 + 4 L + 2 r                  stream bits 96 .. 111
[896, 1024)  byte 896 + 16 g + 8 r + ib              descriptor of sub-block ib of row g + 8 r
[1024, 1040) byte 1024 + 2 g + r                     base byte of row g + 8 r
```

The lanes load and exchange these fields as in Section 8.8, with one more word per lane for the last
code bits of its two rows. The chunk holds exactly its 16 segments' bytes.

After its last chunk every `VQ4B7_BOOK16` plane stores its book table, 4096 bytes: byte
`256 b + 4 i + j` is the int8 weight `j` of entry `i` of book `b`. The planes of a routed-expert record
are then 5,994,496 bytes (gate|up, its table at byte 5,990,400) and 2,999,296 bytes (down, its table at
byte 2,995,200), and stay 256-byte aligned.

## 9. `raw-bytes-v1`

`raw-bytes-v1` is a required-resource encoding, not a tensor layout. Its enclosing object payload is
the resource byte string itself:

```text
payload_bytes = resource_length
alignment     = 1
```

It has no embedded length, header, terminator, filename, character encoding, compression, or
trailing padding. The resource object's JSON `bytes` is its exact nonzero length, and a reader
returns the complete span unchanged. A model contract assigns a resource name and interprets those
bytes; the common encoding does not infer that meaning from the name.

## 10. Decode boundary

Layout decoding yields only persistent logical words:

- `contiguous-le-v1` yields the direct BF16, FP32, or I32 words in logical coordinate order;
- `row-split-k128-v1` yields the grouped signed codes and binary16 scales for logical columns
  `0..K-1`, discarding physical columns `K..K_pad-1`;
- `blockscale-k16-m128x4-v1` yields the packed E2M1 words, natural E4M3FN group-scale words, and
  matrix-level FP32 weight divisor;
- `raw-bytes-v1` yields the enclosing resource bytes.
- `row-scale-v1` yields signed E4M3FN code words and exact BF16 row multipliers.
- `moe-expert-tiles-v1` yields each expert's natural-order gate, up, and down code and E4M3FN
  scale words.
- `ggml-block-rows-v1` and `iq-lane-tiles-v1` yield the GGUF block (or microscaling segment) fields of
  every row and super-block exactly.

Dequantized values follow the reconstruction rule in `tensor-formats.md`. This document does
not select a quantization encoder, output dtype, accumulation dtype, kernel, runtime device layout,
or model consumer.
