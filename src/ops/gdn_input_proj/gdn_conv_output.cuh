#pragma once

#include "core/tensor.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ops/gdn_input_proj/gdn_conv.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Format-neutral output policy for a single-parent [query,key,value,z] contraction of a registered
// layout. The contraction owns the represented projected values; this adapter owns only the final
// GDN convolution/state semantics and the physical split between Q/K/V and Z.
template <GdnInputGeometry Layout, int Tokens, class Publish, bool Tree = false>
struct GdnConvOutput {
    static constexpr std::int32_t kChannels = Layout.channels();

    GdnConvEpilogue<Publish, Tree> conv;
    __nv_bfloat16* z;

    __device__ __forceinline__ void store_row(std::int32_t parent_row,
                                              const float (&projected)[Tokens]) const {
        if (parent_row < kChannels) {
            conv.store(parent_row, projected);
            return;
        }
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            z[static_cast<std::int64_t>(token) * Layout.z_rows + parent_row - kChannels] =
                __float2bfloat16_rn(projected[token]);
        }
    }

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                          float projected) const {
        static_assert(Tokens == 1);
        (void)token;
        const float row[1]{projected};
        store_row(parent_row, row);
    }
};

template <GdnInputGeometry Layout, int Tokens, class Publish, bool Tree = false>
GdnConvOutput<Layout, Tokens, Publish, Tree>
make_gdn_conv_output(const Tensor& conv_weight, const Tensor& conv_states,
                     const Tensor& valid_columns, const Tensor& initial_slot, Tensor& query,
                     Tensor& key, Tensor& value, Tensor& z, Publish publish,
                     const std::int32_t* parent_index = nullptr) {
    GdnConvOutput<Layout, Tokens, Publish, Tree> result{
        {
            static_cast<const __nv_bfloat16*>(conv_weight.data),
            static_cast<const __nv_bfloat16*>(conv_states.data),
            static_cast<const std::int32_t*>(initial_slot.data),
            valid_columns.data == nullptr ? nullptr
                                          : static_cast<const std::int32_t*>(valid_columns.data),
            static_cast<__nv_bfloat16*>(query.data),
            static_cast<__nv_bfloat16*>(key.data),
            static_cast<__nv_bfloat16*>(value.data),
            Layout.channels(),
            Layout.query_rows,
            Layout.key_rows,
            Layout.value_rows,
            0,
            Tokens,
            0,
            publish,
        },
        static_cast<__nv_bfloat16*>(z.data),
    };
    if constexpr (Tree) { result.conv.parent_index = parent_index; }
    return result;
}

} // namespace ninfer::ops::detail
