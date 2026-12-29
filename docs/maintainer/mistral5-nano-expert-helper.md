# Mistral 5 Nano expert helper: the R9700 kernel

Design notes of `moe_helper_experts` at the Nano geometry (`kNanoMoe`). The contract is in
[`moe_helper_experts.h`](../../include/ninfer/ops/moe_helper_experts.h), the mathematics in
[`mistral5-nano-model.md`](mistral5-nano-model.md) (Sections 4.1, 4.3 and 5.3), and the record in
[`mistral5-nano-artifact.md`](mistral5-nano-artifact.md) (Section 3). The mapping of grids, blocks and
waves to data is documented at the kernels. **Nothing here has run on a card.** Every speed below is a
bound or an estimate.

## 1. Bounds

| Limit | Value | Basis |
|---|---|---|
| Record stream | about 0.63 TB/s, 1.58 us per MB, 5.3 us per 3.34 MB expert | Estimate from the Flash-Next kernel benchmark in `plans/mistral5-nano-helper.md`, Section 3.7 |
| Decode arithmetic | about 1050 issue cycles per SIMD and chunk of 2,176 bytes at that rate | 128 SIMDs at the 2.35 GHz game clock |
| Needed by the kernel | about 320 (one token), 400 (two), 640 (3 to 16) | Vector instructions of the compiled gfx1201 code, a WMMA counted as 16 cycles |
| Prefill arithmetic | 191 TFLOP/s | 128 SIMDs x 512 FLOP per cycle at 2.92 GHz; 12.6 MFLOP per route entry |

- **Decode is bound by memory**, with a margin of 1.6 to 3.3 in arithmetic. For small calls, latency decides:
  the launch, the prologue, and in each plane a slice's three (up) or four (down) dependent memory round trips.
- **Prefill is bound by memory below about 82 routes per expert, and by arithmetic above.** Reading one record takes
  5.4 us, in which the card could compute 82 route entries. The record stream alone therefore allows at most 47 TFLOP/s
  at 20 routes per expert, 93 at 40 and 187 at 80. Partly filled 16-token blocks, activations and grouping reduce that
  further, and the BF16 inputs of the down projection (8 KB per route) compete for the L2. 30 to 40 TFLOP/s at 20 routes would be a good result.

## 2. Decisions

1. **Base: the Flash-Next routes.** The tile shape, routes and BF16 activations are the same.
   A route that quantizes decode activations to 8-bit integers would change the function.
2. **The two-table sign trick is not used.** `v_perm_b32` can read the sign from the table index, which saves one
   or two of about 80 instructions per decoded row. BF16 needs two byte planes per value, and the plain form shares its
   table with the wide route.
3. **Narrow route (1 to 48 columns).** Scales are applied in FP32 after each group of 32, so the weights in the
   products are plain E2M1 values. Slices are whole up tiles (six chunks) and quarters of a down tile (eight chunks), so one
   expert gives 128 up and 96 down slices. Two experts keep 256 of the card's 896 waves busy.
4. **Chunk-major loops with a ring of two chunks.** Flash-Next holds a whole slice in registers and decodes
   it again for each token. A down slice is too large for that, and decoding once per row is cheaper from two tokens on.
5. **Wide route (49 columns and more).** The scale is folded into the BF16 weight, exact for scale bytes 2 to 252.
   Each contribution is stored as BF16 before the FP32 sum, as on the RTX 5090.
6. **Clamped ReLU².** `v_exp_f32` and `v_rcp_f32`, with a cubic below h = 1 where the quotient would cancel. The
   relative error is at most 6e-6 with both instructions one ulp off; the next step rounds to 2^-8.
7. **FP32 answers only.** BF16 output and the 8-bit activation profile are rejected at this geometry.

**A compiler trap.** After a refill inside a condition, the compiler cannot know how many loads are outstanding and
waits for all of them, which empties the ring. An exit in the middle of the unrolled ring makes it copy the slots
and spill. The loops therefore refill unconditionally and give the last round its own code. After changes, check
the wait counts and spills in the device assembly.

**To try after the first measurement,** each as an A/B: non-temporal record loads in the wide route, as the narrow
route has them; and requesting the first two down chunks before the wait for the up results, which may save about one
memory round trip in small calls.

## 3. Workspace

| Tokens | 48 | 1,024 | 2,048 | 4,096 | 16,384 |
|---|---:|---:|---:|---:|---:|
| MiB | 5.2 | 100.3 | 195.4 | 385.7 | 1,527.1 |

At 4,096 tokens that is 96.4 KiB per token. The BF16 inputs of the down projection take 80 KiB of it. The size
assumes that all ten routes of every token go to the helper.

## 4. Sources for instructions and interfaces

"ISA" is AMD's ["RDNA4" Instruction Set Architecture](https://docs.amd.com/v/u/en-US/rdna4-instruction-set-architecture),
7 April 2025. "LLVM" is the [AMDGPU backend guide](https://llvm.org/docs/AMDGPUUsage.html), read on 2026-12-23. "HIP" is
`hip_runtime_api.h` of the installed HIP 7.15.

| Used | What the source says | Where |
|---|---|---|
| `v_dot2_f32_bf16` | Two BF16 products added to an FP32 value | ISA, section 16.10 |
| `v_wmma_f32_16x16x16_bf16` | `D = A B + C` with BF16 inputs and FP32 sums | ISA, sections 7.12 and 16.10 |
| WMMA operand layout in wave32 | A: lane {col[3], row}; B: lane {row[3], col}; C and D: lane {row[3], col}, VGPR row[2:0] | ISA, section 7.12.2 |
| `v_perm_b32` | Selectors 0 to 7 pick a byte of {S0, S1}, S0 the upper half | ISA, section 16.12 |
| `v_and_or_b32` | `(S0 & S1) \| S2` | ISA, section 16.12 |
| `v_exp_f32`, `v_rcp_f32` | 1 ulp, denormals flushed; exp2(+inf) = +inf, rcp(+inf) = +0 | ISA, section 16.8 |
| `v_fma_f32` | 0.5 ulp, denormals supported | ISA, section 16.12 |
| 216 registers at seven waves | 1,536 VGPRs per SIMD in blocks of 24 | ISA, section 3.3.2.1 |
| Load order | Vector loads of one wave complete in order | LLVM, "Memory Model GFX12" |
| Non-temporal loads | `!nontemporal` loads become `th:TH_LOAD_NT` | LLVM, "Memory Model GFX12" |
| Agent and system scope | Release and acquire need the listed waits, `global_wb` and `global_inv` | LLVM, "Memory Model GFX12" |
| `amdgpu_waves_per_eu` | An optimization hint | LLVM, function attributes |
| `__builtin_amdgcn_sched_barrier(0)` | No instruction is scheduled across it | LLVM, intrinsics |
| `hipLaunchKernel` | Blocks, threads per block, dynamic LDS bytes, stream; returns the launch's status | HIP |

**What the sources leave open.** The ISA does not say whether the BF16 products of `v_dot2` and WMMA flush
denormals. It does not matter for legal weights: a product becomes denormal only for activations below about 2^-125 in the narrow
route, and in the wide route for products near the smallest FP32 values. Issue cycles of a WMMA are not documented;
16 is the repository's own measurement (`moe_helper_experts_grouped.hip`).

## 5. Checks

| Check | Status |
|---|---|
| CPU: all 16 codes under all 251 legal scales, every element of a record, the clamped ReLU² (`ninfer_moe_mxfp4_decode_test`) | Passed |
| Device assembly: no spills or scratch in any Nano kernel | Passed |
| Card: exact decode, probes per row with planted errors, FP64 oracle at 1 to 16,384 columns, mapped output with signal, graphs (`ninfer_moe_helper_nano_test`) | Not run |
| Card: Flash-Next's own test (`ninfer_moe_helper_experts_test`), because the narrow kernels share the refactored code | Not run |
| Card: speed (`ninfer_moe_helper_nano_bench`) | Not run |

Flash-Next's nine wide-route kernels compile to identical code. Its two narrow kernels keep the same
instruction counts; 8 of 6,884 and 23 of 14,304 lines differ in order or register numbers.
