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
// C4 and C8 at K0..K7: greedy, 4096-token prompts, 512 outputs, context 8192, NVFP4 KV
// (plans/qwen4-35b-a3b.md, Section 9.7). Acceptance is conditional per hop; root cost is the
// round time over the DFlash2 K0 round at the same C. The default arm is the fastest; C2 and C3
// use the C4 row and C5..C12 the C8 row, which are not measured optima there.
inline constexpr std::array<SpeculativeBatchPolicy, 3> kPrimaryOnlyRows{{
    {3,
     {{{0.689},
       {0.693, 0.655},
       {0.687, 0.676, 0.571},
       {0.683, 0.652, 0.556, 0.620},
       {0.642, 0.643, 0.602, 0.600, 0.600},
       {0.640, 0.651, 0.598, 0.612, 0.567, 0.588},
       {0.661, 0.656, 0.585, 0.646, 0.581, 0.667, 0.500}}},
     {1.23, 1.30, 1.36, 1.42, 1.48, 1.53, 1.58}},
    {3,
     {{{0.644},
       {0.610, 0.549},
       {0.602, 0.543, 0.581},
       {0.583, 0.570, 0.553, 0.526},
       {0.599, 0.542, 0.530, 0.567, 0.483},
       {0.571, 0.525, 0.539, 0.487, 0.514, 0.526},
       {0.614, 0.557, 0.562, 0.488, 0.537, 0.545, 0.583}}},
     {1.31, 1.53, 1.65, 1.83, 1.98, 2.00, 2.09}},
    {1,
     {{{0.631},
       {0.577, 0.510},
       {0.561, 0.514, 0.504},
       {0.555, 0.499, 0.478, 0.541},
       {0.539, 0.520, 0.504, 0.487, 0.529},
       {0.556, 0.522, 0.529, 0.574, 0.485, 0.630},
       {0.577, 0.494, 0.475, 0.515, 0.493, 0.530, 0.400}}},
     {1.36, 1.65, 1.81, 2.15, 2.37, 2.89, 2.94}},
}};
inline constexpr std::array<std::uint8_t, kMaxLanes> kPrimaryOnlyRowOfBatch{0, 1, 1, 1, 2, 2,
                                                                            2, 2, 2, 2, 2, 2};

static_assert(widest_default(kPrimaryOnlyRows) == targets::kQwen4PrimaryDraftCeiling,
              "the product startup ceiling must equal the table's widest default arm");

} // namespace ninfer::targets::qwen4_35b_a3b::detail
