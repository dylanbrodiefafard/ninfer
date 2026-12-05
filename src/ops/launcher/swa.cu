#include "ops/launcher/swa.h"

#include "core/device.h"
#include "ops/kernel/swa.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

template <class Launch>
void dispatch_tokens(std::int32_t tokens, Launch&& launch) {
    switch (tokens) {
#define NINFER_SWA_TOKEN_CASE(TOKENS)                                                              \
    case TOKENS:                                                                                   \
        launch.template operator()<TOKENS>();                                                      \
        return
        NINFER_SWA_TOKEN_CASE(1);
        NINFER_SWA_TOKEN_CASE(2);
        NINFER_SWA_TOKEN_CASE(3);
        NINFER_SWA_TOKEN_CASE(4);
        NINFER_SWA_TOKEN_CASE(5);
        NINFER_SWA_TOKEN_CASE(6);
        NINFER_SWA_TOKEN_CASE(7);
        NINFER_SWA_TOKEN_CASE(8);
        NINFER_SWA_TOKEN_CASE(9);
        NINFER_SWA_TOKEN_CASE(10);
        NINFER_SWA_TOKEN_CASE(11);
        NINFER_SWA_TOKEN_CASE(12);
        NINFER_SWA_TOKEN_CASE(13);
        NINFER_SWA_TOKEN_CASE(14);
        NINFER_SWA_TOKEN_CASE(15);
        NINFER_SWA_TOKEN_CASE(16);
#undef NINFER_SWA_TOKEN_CASE
    default:
        throw std::invalid_argument("swa: unsupported T");
    }
}

template <class Launch>
void dispatch_geometry(SwaGeometry geometry, Launch&& launch) {
    if (geometry == kQwen38DflashSwa) {
        launch.template operator()<SwaQwen38Kernel>();
    } else if (geometry == kQwen4DflashSwa) {
        launch.template operator()<SwaQwen4Kernel>();
    } else {
        throw std::invalid_argument("swa: unregistered geometry");
    }
}

// Split count of the Qwen4 causal geometry before the context-tile cap: upstream's RTX 5090
// causal sliding-window table (cb6b94f05) for B<=12. Two KV heads leave few (KV head, query tile)
// CTAs per row, so thin batches split the 2047-key window further.
std::int32_t qwen4_split_limit(std::int32_t tokens, std::int32_t batch) {
    if (batch == 1) { return tokens <= 4 ? 48 : 32; }
    if (batch == 2) { return tokens <= 2 ? 64 : (tokens <= 8 ? 32 : 16); }
    if (batch <= 4) { return tokens <= 4 ? 32 : 16; }
    if (batch <= 8) { return tokens <= 8 ? 16 : 8; }
    return tokens <= 2 ? 16 : (tokens <= 8 ? 8 : 4);
}

} // namespace

SwaPlan swa_resolve_plan(SwaGeometry geometry, std::int32_t tokens, std::int32_t batch,
                         SwaContextExecutionEnvelope envelope, std::uint32_t window) {
    if (tokens < 1 || tokens > 16) { throw std::invalid_argument("swa plan: T must be 1..16"); }
    if (batch < 1 || batch > 12) { throw std::invalid_argument("swa plan: B must be 1..12"); }
    if (envelope.min_context > envelope.max_context) {
        throw std::invalid_argument("swa plan: invalid envelope");
    }
    if (!swa_geometry_registered(geometry) || !swa_window_registered(geometry, window)) {
        throw std::invalid_argument("swa plan: unregistered geometry or window");
    }
    // Graph envelopes whose longest context fits three key tiles avoid the second kernel and
    // workspace round trip. At four tiles, split-KV is already faster for every qualified T.
    constexpr std::uint32_t direct_context_limit = 96;
    const bool direct                            = envelope.max_context <= direct_context_limit;
    const std::uint32_t context_rows             = std::min(envelope.max_context, window - 1U);
    const auto context_tiles                     = static_cast<std::int32_t>(
        (context_rows + static_cast<std::uint32_t>(kSwaKeyBlock) - 1U) / kSwaKeyBlock);
    // The Qwen3.8 group-4 geometry splits the window across at most 32 CTAs per KV head.
    const std::int32_t split_limit =
        geometry == kQwen38DflashSwa ? 32 : qwen4_split_limit(tokens, batch);
    std::int32_t warps       = 0;
    std::int32_t query_tiles = 0;
    dispatch_geometry(geometry, [&]<class G>() {
        warps       = G::warps(tokens);
        query_tiles = G::query_tiles(tokens);
    });
    return {
        .geometry       = geometry,
        .route          = direct ? SwaRoute::Direct : SwaRoute::SplitKv,
        .tokens         = tokens,
        .warps          = warps,
        .query_tiles    = query_tiles,
        .split_capacity = direct ? 1 : std::min(split_limit, std::max(1, context_tiles)),
        .max_context    = static_cast<std::int32_t>(envelope.max_context),
    };
}

const char* swa_route_name(SwaRoute route) {
    switch (route) {
    case SwaRoute::Direct:
        return "direct";
    case SwaRoute::SplitKv:
        return "split_kv";
    }
    return "unknown";
}

void swa_launch(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                const Tensor& positions, const Tensor& valid_columns, const Tensor& lanes,
                float scale, const CyclicKVCacheLayerView& context, const SwaPlan& plan,
                Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l, Tensor& out,
                cudaStream_t stream) {
    dispatch_geometry(plan.geometry, [&]<class G>() {
        dispatch_tokens(q.ne[2], [&]<int Tokens>() {
            constexpr int Warps      = G::warps(Tokens);
            constexpr int QueryTiles = G::query_tiles(Tokens);
            const bool direct        = plan.route == SwaRoute::Direct;
            if (plan.warps != Warps || plan.query_tiles != QueryTiles || plan.split_capacity < 1 ||
                plan.split_capacity > kSwaMaxCandidateSplit ||
                (direct && plan.split_capacity != 1)) {
                throw std::invalid_argument("swa: inconsistent plan");
            }
            const int window                = static_cast<int>(context.capacity);
            constexpr int KeyBlock          = kSwaKeyBlock;
            constexpr std::size_t SmemBytes = 2U * KeyBlock * kSwaHeadDim * sizeof(__nv_bfloat16);
            const dim3 partial_grid(G::kKVHeads * QueryTiles, plan.split_capacity, q.ne[3]);
            const auto partial = [&]<bool DirectOutput>() {
                swa_split_partial_kernel<G, Tokens, Warps, KeyBlock, DirectOutput>
                    <<<partial_grid, Warps * 32, SmemBytes, stream>>>(
                        static_cast<const __nv_bfloat16*>(q.data),
                        static_cast<const __nv_bfloat16*>(query_k.data),
                        static_cast<const __nv_bfloat16*>(query_v.data),
                        static_cast<const std::int32_t*>(positions.data),
                        static_cast<const std::int32_t*>(valid_columns.data),
                        static_cast<const std::int32_t*>(lanes.data),
                        static_cast<const __nv_bfloat16*>(context.k.data),
                        static_cast<const __nv_bfloat16*>(context.v.data),
                        static_cast<int>(context.padded_capacity), plan.max_context, window,
                        plan.split_capacity, scale,
                        static_cast<typename G::PartialType*>(partial_acc.data),
                        static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data),
                        static_cast<__nv_bfloat16*>(out.data));
                CUDA_CHECK(cudaGetLastError());
            };
            if (direct) {
                partial.template operator()<true>();
                return;
            }
            partial.template operator()<false>();

            constexpr int ReduceWarps = 1;
            constexpr int ReduceRows  = G::kQHeads * Tokens;
            const dim3 reduce_grid((ReduceRows + ReduceWarps - 1) / ReduceWarps, 1, q.ne[3]);
            swa_reduce_kernel<G, Tokens, KeyBlock, ReduceWarps>
                <<<reduce_grid, ReduceWarps * 32, 0, stream>>>(
                    static_cast<const typename G::PartialType*>(partial_acc.data),
                    static_cast<const float*>(partial_m.data),
                    static_cast<const float*>(partial_l.data),
                    static_cast<const std::int32_t*>(positions.data),
                    static_cast<const std::int32_t*>(valid_columns.data), plan.max_context, window,
                    plan.split_capacity, static_cast<__nv_bfloat16*>(out.data));
            CUDA_CHECK(cudaGetLastError());
        });
    });
}

} // namespace ninfer::ops::detail
