#include "ops/gdn_input_proj/fp8/fp8_gdn_conv_plan.h"

#include "core/device.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_plan.h"
#include "ops/gdn_input_proj/gdn_conv_output.cuh"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_gemv.cuh"
#include "ops/linear/fp8/fp8_small_t.cuh"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace ninfer::ops::detail {
namespace {

using Geometry = Fp8GdnInputGeometry;

// The composed parents' GEMV convolution consumes the same BF16 projection as their materialized
// profile. Round before the epilogue so the record, history and convolution share that value.
template <GdnInputGeometry Layout, class Publish>
struct Fp8GdnBf16DecodeOutput {
    GdnConvOutput<Layout, 1, Publish> destination;

    __device__ __forceinline__ void store(int parent_row, int token, float projected) const {
        destination.store(parent_row, token, __bfloat162float(__float2bfloat16_rn(projected)));
    }
};

// One T=1 GEMV with the convolution epilogue over a composed parent. Both take the Flash-Next
// [16384,2560] GEMV schedule (four warps of two rows, 16-value lanes): Flash-Next launches 2048
// eight-row CTAs and Qwen4 [12288,2048] 1536.
template <class DecodeGeometry, GdnInputGeometry Layout, class Publish>
void launch_composed_decode_gemv(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                 const Tensor& conv_states, const Tensor& valid_columns,
                                 const Tensor& initial_slots, Tensor& query, Tensor& key,
                                 Tensor& value, Tensor& z, Publish publish, cudaStream_t stream) {
    using Schedule = Fp8LinearDecodeProductionSchedule<Fp8FlashNextGdnInputGeometry>::Type;
    static_assert(DecodeGeometry::kOutputRows == Layout.parent_rows() &&
                  DecodeGeometry::kInputRows == Layout.input_rows);
    const Fp8GdnBf16DecodeOutput<Layout, Publish> output{make_gdn_conv_output<Layout, 1>(
        conv_weight, conv_states, valid_columns, initial_slots, query, key, value, z, publish)};
    fp8_gemv_kernel<DecodeGeometry, Schedule>
        <<<DecodeGeometry::kOutputRows / Schedule::kRowsPerCta, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const __nv_bfloat16*>(weight.scales), output);
    CUDA_CHECK(cudaGetLastError());
}

using RecordLaunch = void (*)(const Tensor&, const Weight&, const Tensor&, const Tensor&,
                              const Tensor&, const Tensor&, Tensor&, Tensor&, Tensor&, Tensor&,
                              Tensor&, cudaStream_t, const std::int32_t*);

template <int ActiveTokens, bool Tree = false, class Publish>
void launch_small_t(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                    const Tensor& conv_states, const Tensor& valid_columns,
                    const Tensor& initial_slot, Tensor& query, Tensor& key, Tensor& value,
                    Tensor& z, Publish publish, cudaStream_t stream,
                    const std::int32_t* parent_index = nullptr) {
    using Schedule = typename Fp8LinearSmallTProductionSchedule<Geometry, ActiveTokens>::Type;
    static_assert(Schedule::kTokenTile == ActiveTokens);
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    using Output          = GdnConvOutput<k27bGdnInput, ActiveTokens, Publish, Tree>;
    fp8_small_t_kernel<Geometry, ActiveTokens, Schedule, Output, Fp8IdentityEpilogue,
                       Fp8GemvIdentityRows, false, Fp8SmallTFinalization::RowVector>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const __nv_bfloat16*>(weight.scales),
            make_gdn_conv_output<k27bGdnInput, ActiveTokens, Publish, Tree>(
                conv_weight, conv_states, valid_columns, initial_slot, query, key, value, z,
                publish, parent_index));
    CUDA_CHECK(cudaGetLastError());
}

template <int ActiveTokens, bool Tree>
void launch_record_small_t(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                           const Tensor& conv_states, const Tensor& valid_columns,
                           const Tensor& initial_slot, Tensor& conv_record, Tensor& query,
                           Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream,
                           const std::int32_t* parent_index) {
    launch_small_t<ActiveTokens, Tree>(
        x, weight, conv_weight, conv_states, valid_columns, initial_slot, query, key, value, z,
        RecordColumnPublish{static_cast<__nv_bfloat16*>(conv_record.data), k27bGdnInput.channels(),
                            ActiveTokens},
        stream, parent_index);
}

// The launcher of a fused record width, nullptr elsewhere, so only those widths instantiate.
template <int ActiveTokens, bool Tree>
constexpr RecordLaunch fused_record_launcher() {
    if constexpr (fp8_gdn_fused_record_width(ActiveTokens, Tree)) {
        return &launch_record_small_t<ActiveTokens, Tree>;
    } else {
        return nullptr;
    }
}

template <bool Tree, std::size_t... Offsets>
constexpr auto make_record_launchers(std::index_sequence<Offsets...>) {
    return std::array<RecordLaunch, sizeof...(Offsets)>{
        fused_record_launcher<kFp8FirstSmallT + static_cast<int>(Offsets), Tree>()...};
}

constexpr auto kTreeRecordLaunchers = make_record_launchers<true>(
    std::make_index_sequence<kFp8LinearSmallTMax<Geometry> - kFp8FirstSmallT + 1>{});
constexpr auto kRecordLaunchers = make_record_launchers<false>(
    std::make_index_sequence<kFp8LinearSmallTMax<Geometry> - kFp8FirstSmallT + 1>{});

// The composed parent selected by weight.k; the wrapper has validated its shape.
template <class Publish>
void launch_composed_decode(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                            const Tensor& conv_states, const Tensor& valid_columns,
                            const Tensor& initial_slots, Tensor& query, Tensor& key, Tensor& value,
                            Tensor& z, Publish publish, cudaStream_t stream) {
    switch (weight.k) {
    case kFlashNextGdnInput.input_rows:
        launch_composed_decode_gemv<Fp8FlashNextGdnInputGeometry, kFlashNextGdnInput>(
            x, weight, conv_weight, conv_states, valid_columns, initial_slots, query, key, value, z,
            publish, stream);
        return;
    case kQwen4GdnInput.input_rows:
        launch_composed_decode_gemv<Fp8Qwen4GdnInputGeometry, kQwen4GdnInput>(
            x, weight, conv_weight, conv_states, valid_columns, initial_slots, query, key, value, z,
            publish, stream);
        return;
    default:
        throw std::invalid_argument("fp8 GDN fused decode: unregistered composed parent");
    }
}

} // namespace

void fp8_gdn_snapshot_decode_launch(const Tensor& x, const Weight& weight,
                                    const Tensor& conv_weight, Tensor& conv_states,
                                    const Tensor& valid_columns, const Tensor& initial_slot,
                                    const Tensor& snapshot_base_slot, Tensor& query, Tensor& key,
                                    Tensor& value, Tensor& z, cudaStream_t stream) {
    using Schedule        = typename Fp8LinearDecodeProductionSchedule<Geometry>::Type;
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    fp8_gemv_kernel<Geometry, Schedule><<<kBlocks, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const __nv_bfloat16*>(weight.scales),
        make_gdn_conv_output<k27bGdnInput, 1>(
            conv_weight, conv_states, valid_columns, initial_slot, query, key, value, z,
            SnapshotHistoryPublish{static_cast<__nv_bfloat16*>(conv_states.data),
                                   static_cast<const std::int32_t*>(snapshot_base_slot.data),
                                   k27bGdnInput.channels()}));
    CUDA_CHECK(cudaGetLastError());
}

void fp8_gdn_record_fused_launch(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                 const Tensor& conv_states, const Tensor& valid_columns,
                                 const Tensor& initial_slot, Tensor& conv_record, Tensor& query,
                                 Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream,
                                 const Tensor* parent_index) {
    const auto* parents =
        parent_index == nullptr ? nullptr : static_cast<const std::int32_t*>(parent_index->data);
    if (x.ne[2] != 1 || !fp8_gdn_fused_record_width(x.ne[1], parents != nullptr)) {
        throw std::invalid_argument("fp8 GDN record fused: unregistered B/W/tree shape");
    }
    const auto& launchers = parents == nullptr ? kRecordLaunchers : kTreeRecordLaunchers;
    launchers[static_cast<std::size_t>(x.ne[1] - kFp8FirstSmallT)](
        x, weight, conv_weight, conv_states, valid_columns, initial_slot, conv_record, query, key,
        value, z, stream, parents);
}

void fp8_gdn_snapshot_decode_composed_launch(
    const Tensor& x, const Weight& weight, const Tensor& conv_weight, Tensor& conv_states,
    const Tensor& valid_columns, const Tensor& initial_slots, const Tensor& snapshot_base_slots,
    Tensor& query, Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream) {
    launch_composed_decode(
        x, weight, conv_weight, conv_states, valid_columns, initial_slots, query, key, value, z,
        SnapshotHistoryPublish{static_cast<__nv_bfloat16*>(conv_states.data),
                               static_cast<const std::int32_t*>(snapshot_base_slots.data),
                               conv_states.ne[0]},
        stream);
}

void fp8_gdn_record_decode_composed_launch(const Tensor& x, const Weight& weight,
                                           const Tensor& conv_weight, const Tensor& conv_states,
                                           const Tensor& valid_columns, const Tensor& initial_slots,
                                           Tensor& conv_record, Tensor& query, Tensor& key,
                                           Tensor& value, Tensor& z, cudaStream_t stream) {
    launch_composed_decode(
        x, weight, conv_weight, conv_states, valid_columns, initial_slots, query, key, value, z,
        RecordColumnPublish{static_cast<__nv_bfloat16*>(conv_record.data), conv_record.ne[0], 1},
        stream);
}

} // namespace ninfer::ops::detail
