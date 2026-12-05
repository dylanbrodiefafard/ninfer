#pragma once

#include "core/tensor.h"
#include "ops/common/memory.cuh"
#include "ops/linear/fp8/fp8_config.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {

// Split store of an attention-input parent in physical row order query, key, output gate, value,
// with QueryRows query/gate rows and KeyValueRows key/value rows, into four contiguous BF16
// allocations q/gate [QueryRows,T] and k/v [KeyValueRows,T]. A vector store covers eight rows
// starting at a multiple of eight, which never crosses a range boundary, and needs 16-byte-aligned
// bases.
template <std::int32_t QueryRows, std::int32_t KeyValueRows>
struct Fp8AttentionInputOutput {
    static_assert(QueryRows % 8 == 0 && KeyValueRows % 8 == 0);

    static constexpr std::int32_t kQueryRows    = QueryRows;
    static constexpr std::int32_t kKeyValueRows = KeyValueRows;
    static constexpr std::int32_t kKeyBegin     = QueryRows;
    static constexpr std::int32_t kGateBegin    = kKeyBegin + KeyValueRows;
    static constexpr std::int32_t kValueBegin   = kGateBegin + QueryRows;
    static constexpr std::int32_t kParentRows   = kValueBegin + KeyValueRows;

    __nv_bfloat16* query;
    __nv_bfloat16* key;
    __nv_bfloat16* gate;
    __nv_bfloat16* value;

    __device__ __forceinline__ __nv_bfloat16* destination(std::int32_t parent_row,
                                                          std::int32_t token) const {
        if (parent_row < kKeyBegin) {
            return query + static_cast<std::int64_t>(token) * QueryRows + parent_row;
        }
        if (parent_row < kGateBegin) {
            return key + static_cast<std::int64_t>(token) * KeyValueRows + parent_row - kKeyBegin;
        }
        if (parent_row < kValueBegin) {
            return gate + static_cast<std::int64_t>(token) * QueryRows + parent_row - kGateBegin;
        }
        return value + static_cast<std::int64_t>(token) * KeyValueRows + parent_row - kValueBegin;
    }

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                          float result) const {
        *destination(parent_row, token) = __float2bfloat16_rn(result);
    }

    __device__ __forceinline__ void store_vector(std::int32_t parent_row, std::int32_t token,
                                                 uint4 values) const {
        store_vec(destination(parent_row, token), values);
    }

    static Fp8AttentionInputOutput from(Tensor& q, Tensor& gate, Tensor& k, Tensor& v) {
        return {static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data),
                static_cast<__nv_bfloat16*>(gate.data), static_cast<__nv_bfloat16*>(v.data)};
    }
};

// The registered FP8 parents. [14336,5120]: 24 query/gate heads and 4 key/value heads of 256
// rows. Qwen4-35B-A3B [9216,2048]: 16 query/gate heads and 2 key/value heads of 256 rows.
struct Fp8AttnInput5120Parent {
    using Geometry = Fp8AttnInputGeometry;
    using Output   = Fp8AttentionInputOutput<6144, 1024>;
    static_assert(Geometry::kOutputRows == Output::kParentRows);
};

struct Fp8AttnInputQwen4Parent {
    using Geometry = Fp8Qwen4AttnInputGeometry;
    using Output   = Fp8AttentionInputOutput<4096, 512>;
    static_assert(Geometry::kOutputRows == Output::kParentRows);
};

// Invokes visit.template operator()<Parent>() for the registered parent whose input rows equal
// input_rows; any other extent throws std::invalid_argument before a launch.
template <class Visit>
void visit_fp8_attn_input_parent(std::int32_t input_rows, Visit&& visit) {
    switch (input_rows) {
    case Fp8AttnInput5120Parent::Geometry::kInputRows:
        visit.template operator()<Fp8AttnInput5120Parent>();
        return;
    case Fp8AttnInputQwen4Parent::Geometry::kInputRows:
        visit.template operator()<Fp8AttnInputQwen4Parent>();
        return;
    default:
        throw std::invalid_argument("fp8 attn_input_proj: unsupported input rows");
    }
}

} // namespace ninfer::ops::detail
