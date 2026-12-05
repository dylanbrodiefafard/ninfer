#pragma once

// Qwen4-35B-A3B's measured per-batch DFlash2 speculation table, supplied to the Qwen4-family
// speculation policy (NINFER_QWEN4_LEAF_SPECULATION; targets/qwen4/impl/runtime/
// speculative_policy.h validates it).

#include "targets/qwen4/impl/runtime/speculative_batch_policy.h"
#include "targets/startup_options.h"

#include <array>
#include <cstdint>

namespace ninfer::targets::qwen4_35b_a3b::detail {

// Primary only (the leaf has no helper). Fixed-arm fresh-process lanes-bench, one repeat, of C1,
// C4, C8 and C12 at K0..K5 under the product sampler (p-less, temperature 1.5, base seed 7):
// 4096-token prompts, 512 outputs, context 8192, NVFP4 KV (plans/qwen4-35b-a3b.md, Section 9.7).
// Acceptance is conditional per hop; root cost is the round time over the DFlash2 K0 round at the
// same C. The default arm is the fastest; K6 and K7 run only as fixed arms. C2 and C3 use the C4
// row, C5..C10 the C8 row and C11 the C12 row, which are not measured optima there.
inline constexpr std::array<SpeculativeBatchPolicy, 4> kPrimaryOnlyRows{{
    {3,
     {{{0.452},
       {0.474, 0.561},
       {0.673, 0.546, 0.590},
       {0.584, 0.468, 0.585, 0.816},
       {0.625, 0.615, 0.550, 0.682, 0.600},
       {},
       {}}},
     {1.23, 1.29, 1.38, 1.43, 1.49, 0, 0}},
    {2,
     {{{0.520},
       {0.538, 0.507},
       {0.477, 0.568, 0.586},
       {0.525, 0.547, 0.533, 0.510},
       {0.532, 0.574, 0.495, 0.517, 0.461},
       {},
       {}}},
     {1.37, 1.48, 1.67, 1.89, 1.94, 0, 0}},
    {1,
     {{{0.489},
       {0.524, 0.488},
       {0.507, 0.463, 0.439},
       {0.510, 0.486, 0.453, 0.513},
       {0.486, 0.489, 0.438, 0.431, 0.351},
       {},
       {}}},
     {1.33, 1.60, 1.82, 2.16, 2.39, 0, 0}},
    {1,
     {{{0.489},
       {0.488, 0.488},
       {0.492, 0.479, 0.487},
       {0.477, 0.498, 0.426, 0.438},
       {0.481, 0.492, 0.428, 0.412, 0.426},
       {},
       {}}},
     {1.47, 1.85, 2.12, 2.62, 2.92, 0, 0}},
}};
inline constexpr std::array<std::uint8_t, kMaxLanes> kPrimaryOnlyRowOfBatch{0, 1, 1, 1, 2, 2,
                                                                            2, 2, 2, 2, 3, 3};

static_assert(widest_default(kPrimaryOnlyRows) == targets::kQwen4PrimaryDraftCeiling,
              "the product startup ceiling must equal the table's widest default arm");

} // namespace ninfer::targets::qwen4_35b_a3b::detail
