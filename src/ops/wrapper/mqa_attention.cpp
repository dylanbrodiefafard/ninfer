// ninfer::ops - mqa_attention wrapper: implements the public api, validates parameters, and
// dispatches to the launcher. Host-compiled; never includes the kernel header.
#include "ninfer/ops/mqa_attention.h"

#include "ops/launcher/mqa_attention.h"

#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

[[noreturn]] void reject(const char* op, const std::string& message) {
    throw std::invalid_argument(std::string(op) + ": " + message);
}

bool overlaps(const Tensor& a, const Tensor& b) {
    const auto a_begin = reinterpret_cast<std::uintptr_t>(a.data);
    const auto b_begin = reinterpret_cast<std::uintptr_t>(b.data);
    return a_begin < b_begin + b.bytes() && b_begin < a_begin + a.bytes();
}

// Requires a contiguous, non-null, 16-byte-aligned tensor of exactly this dtype and shape.
void require(const char* op, const Tensor& t, DType dtype, std::initializer_list<std::int64_t> ne,
             const char* name) {
    std::int64_t extents[4] = {1, 1, 1, 1};
    int d                   = 0;
    for (const std::int64_t extent : ne) { extents[d++] = extent; }
    if (t.dtype != dtype || t.ne[0] != extents[0] || t.ne[1] != extents[1] ||
        t.ne[2] != extents[2] || t.ne[3] != extents[3]) {
        reject(op, std::string(name) + " has the wrong dtype or shape");
    }
    if (!t.is_contiguous() || t.data == nullptr ||
        (reinterpret_cast<std::uintptr_t>(t.data) % 16) != 0) {
        reject(op, std::string(name) + " must be contiguous, non-null and 16-byte aligned");
    }
}

// Validates the cache planes and returns its capacity in positions.
std::int64_t require_cache(const char* op, const MqaFp8Cache& cache) {
    const std::int64_t capacity = cache.k_codes.ne[1];
    if (capacity < 1) { reject(op, "cache capacity must be positive"); }
    require(op, cache.k_codes, DType::U8, {kMqaHeadDim, capacity}, "k_codes");
    require(op, cache.v_codes, DType::U8, {kMqaHeadDim, capacity}, "v_codes");
    require(op, cache.k_scales, DType::U8, {kMqaKvGroups, capacity}, "k_scales");
    require(op, cache.v_scales, DType::U8, {kMqaKvGroups, capacity}, "v_scales");
    const Tensor* planes[] = {&cache.k_codes, &cache.v_codes, &cache.k_scales, &cache.v_scales};
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            if (overlaps(*planes[i], *planes[j])) { reject(op, "cache planes overlap"); }
        }
    }
    return capacity;
}

bool overlaps_cache(const Tensor& t, const MqaFp8Cache& cache) {
    return overlaps(t, cache.k_codes) || overlaps(t, cache.v_codes) ||
           overlaps(t, cache.k_scales) || overlaps(t, cache.v_scales);
}

void require_window(const char* op, std::int64_t first_position, std::int64_t tokens,
                    std::int64_t capacity) {
    if (tokens < 1 || first_position < 0 || first_position + tokens > capacity) {
        reject(op, "positions [first_position, first_position + T) must lie in the cache");
    }
}

detail::MqaFp8Planes planes_of(const MqaFp8Cache& cache) {
    return {static_cast<std::uint8_t*>(cache.k_codes.data),
            static_cast<std::uint8_t*>(cache.v_codes.data),
            static_cast<std::uint8_t*>(cache.k_scales.data),
            static_cast<std::uint8_t*>(cache.v_scales.data)};
}

} // namespace

void mqa_fp8_kv_append(const Tensor& kv, std::int32_t first_position, MqaFp8Cache& cache,
                       cudaStream_t stream) {
    constexpr const char* kOp   = "mqa_fp8_kv_append";
    const std::int64_t capacity = require_cache(kOp, cache);
    const std::int64_t tokens   = kv.ne[1];
    require_window(kOp, first_position, tokens, capacity);
    require(kOp, kv, DType::BF16, {2 * kMqaHeadDim, tokens}, "kv");
    if (overlaps_cache(kv, cache)) { reject(kOp, "kv overlaps the cache"); }
    detail::mqa_fp8_kv_append_launch(static_cast<const std::uint16_t*>(kv.data), planes_of(cache),
                                     first_position, static_cast<std::int32_t>(tokens), stream);
}

std::size_t mqa_fp8_attention_workspace_bytes() {
    // T * S <= kMqaAttentionSplitCtas whenever S > 1 (detail::mqa_fp8_attention_split).
    return static_cast<std::size_t>(detail::kMqaAttentionSplitCtas) * kMqaHeads *
               detail::kMqaPartialWords * sizeof(float) +
           256;
}

void mqa_fp8_attention(const Tensor& q, const MqaFp8Cache& cache, std::int32_t first_position,
                       Tensor& out, WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr const char* kOp   = "mqa_fp8_attention";
    const std::int64_t capacity = require_cache(kOp, cache);
    const std::int64_t tokens   = q.ne[2];
    require_window(kOp, first_position, tokens, capacity);
    require(kOp, q, DType::BF16, {kMqaHeadDim, kMqaHeads, tokens}, "q");
    require(kOp, out, DType::BF16, {kMqaHeadDim, kMqaHeads, tokens}, "out");
    if (overlaps(out, q) || overlaps_cache(out, cache)) {
        reject(kOp, "out overlaps q or the cache");
    }
    const auto t                          = static_cast<std::int32_t>(tokens);
    const detail::MqaAttentionSplit split = detail::mqa_fp8_attention_split(first_position, t);
    const WorkspaceArena::Scope scope     = workspace.scope();
    float* partials                       = nullptr;
    if (split.splits > 1) {
        partials = static_cast<float*>(
            workspace.alloc(DType::FP32, {detail::kMqaPartialWords, kMqaHeads, split.splits * t})
                .data);
    }
    detail::mqa_fp8_attention_launch(static_cast<const std::uint16_t*>(q.data), planes_of(cache),
                                     first_position, static_cast<std::uint16_t*>(out.data), t,
                                     partials, stream);
}

} // namespace ninfer::ops
