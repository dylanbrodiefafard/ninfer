#include "ops/launcher/mhc.h"

#include "core/device.h"
#include "ops/common/cluster_launch.cuh"
#include "ops/common/math.h"
#include "ops/kernel/engram.cuh"
#include "ops/kernel/mhc.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

// The compact route covers decode batches up to 12 columns; larger calls amortize the cluster
// reduction.
constexpr int kCoefficientCompactColumns = 12;
constexpr int kEngramThreads             = 256;
constexpr int kEngramGridCap             = 4096;

template <int Columns>
void launch_coefficient_partials(const float* x, const float* fn, float* partials, int columns,
                                 cudaStream_t stream) {
    const dim3 grid(kMhcMixes * kMhcCoeffCtas, static_cast<unsigned>(div_up(columns, Columns)));
    mhc_coefficient_partials_kernel<Columns>
        <<<grid, kMhcCoeffThreads, 0, stream>>>(x, fn, partials, columns);
    CUDA_CHECK(cudaGetLastError());
}

void fill_read(MhcMixArgs& args, const MhcRead* read) {
    if (read == nullptr) { return; }
    args.read_weights = static_cast<const float*>(read->weights.data);
    args.norm_weight  = static_cast<const float*>(read->norm_weight.data);
    if (read->bf16 != nullptr) { args.y_bf16 = static_cast<__nv_bfloat16*>(read->bf16->data); }
    if (read->i8g32 != nullptr) {
        args.y_codes    = static_cast<std::uint8_t*>(read->i8g32->codes.data);
        args.y_params   = static_cast<float2*>(read->i8g32->group_params.data);
        args.y_capacity = read->i8g32->codes.nb[2] / kI8G32GroupRows;
    }
}

template <MhcMixMode Mode>
void launch_mix(const MhcMixArgs& args, std::int32_t columns, cudaStream_t stream) {
    launch_cluster(mhc_mix_kernel<Mode>, dim3(static_cast<unsigned>(columns) * kMhcMixCtas),
                   dim3(kMhcMixThreads), 0, kMhcMixCtas, stream, args);
}

} // namespace

std::int32_t mhc_coefficients_scratch_elems(std::int32_t min_columns, std::int32_t max_columns) {
    if (min_columns > kCoefficientCompactColumns) { return 0; }
    return std::min(max_columns, kCoefficientCompactColumns) * kMhcCoeffCtas * kMhcCoeffSums;
}

void mhc_coefficients_launch(const Tensor& x, const Tensor& fn, const Tensor& scale,
                             const Tensor& base, Tensor& pre, Tensor& post, Tensor& comb,
                             float* partials, cudaStream_t stream) {
    const std::int32_t columns = x.ne[2];
    const auto* xp             = static_cast<const float*>(x.data);
    const auto* fnp            = static_cast<const float*>(fn.data);
    const auto* sp             = static_cast<const float*>(scale.data);
    const auto* bp             = static_cast<const float*>(base.data);
    auto* prep                 = static_cast<float*>(pre.data);
    auto* postp                = static_cast<float*>(post.data);
    auto* combp                = static_cast<float*>(comb.data);
    if (partials != nullptr) {
        if (columns == 1) {
            launch_coefficient_partials<1>(xp, fnp, partials, columns, stream);
        } else {
            launch_coefficient_partials<kMhcCoeffTile>(xp, fnp, partials, columns, stream);
        }
        mhc_coefficients_finish_kernel<<<static_cast<unsigned>(columns), 32, 0, stream>>>(
            partials, sp, bp, prep, postp, combp);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const unsigned tiles = static_cast<unsigned>(div_up(columns, kMhcCoeffTile));
    launch_cluster(mhc_coefficients_cluster_kernel, dim3(tiles * kMhcCoeffCtas),
                   dim3(kMhcCoeffThreads), 0, kMhcCoeffCtas, stream, xp, fnp, sp, bp, prep, postp,
                   combp, columns);
}

void mhc_read_launch(const Tensor& x, const MhcRead& read, cudaStream_t stream) {
    MhcMixArgs args{};
    args.x_in  = static_cast<const float*>(x.data);
    args.x_out = nullptr;
    fill_read(args, &read);
    launch_mix<MhcMixMode::Read>(args, x.ne[2], stream);
}

void mhc_write_launch(const Tensor& f, const Tensor& x_in, const Tensor& post, const Tensor& comb,
                      Tensor& x_out, const MhcRead* then, const MhcWritePartials* partials,
                      cudaStream_t stream) {
    MhcMixArgs args{};
    args.x_in  = static_cast<const float*>(x_in.data);
    args.x_out = static_cast<float*>(x_out.data);
    args.f     = static_cast<const float*>(f.data);
    args.post  = static_cast<const float*>(post.data);
    args.comb  = static_cast<const float*>(comb.data);
    fill_read(args, then);
    if (partials == nullptr) {
        launch_mix<MhcMixMode::Write>(args, x_in.ne[2], stream);
        return;
    }
    args.shared         = static_cast<const float*>(partials->shared.data);
    args.remote         = static_cast<const __nv_bfloat16*>(partials->remote.data);
    args.remote_map     = static_cast<const std::int32_t*>(partials->remote_map.data);
    args.remote_columns = partials->remote.ne[1];
    args.remote_check   = partials->remote_check;
    launch_mix<MhcMixMode::WritePartials>(args, x_in.ne[2], stream);
}

void engram_gate_inject_launch(const Tensor& kv, const Tensor& gate_weight, Tensor& x,
                               const MhcRead* then, cudaStream_t stream) {
    MhcMixArgs args{};
    args.x_in        = static_cast<const float*>(x.data);
    args.x_out       = static_cast<float*>(x.data);
    args.kv          = static_cast<const float*>(kv.data);
    args.gate_weight = static_cast<const float*>(gate_weight.data);
    fill_read(args, then);
    launch_mix<MhcMixMode::Engram>(args, x.ne[2], stream);
}

void engram_activation_launch(const Tensor* rows, const Tensor* table, const Tensor* row_ids,
                              std::int32_t columns, I8G32Activation& out, cudaStream_t stream) {
    const std::int64_t items  = static_cast<std::int64_t>(columns) * kEngramGroups;
    const std::int64_t blocks = std::clamp<std::int64_t>(
        div_up(items, static_cast<std::int64_t>(kEngramThreads)), 1, kEngramGridCap);
    const auto* source =
        static_cast<const std::uint8_t*>(rows != nullptr ? rows->data : table->data);
    engram_activation_kernel<<<static_cast<unsigned>(blocks), kEngramThreads, 0, stream>>>(
        source, rows != nullptr ? rows->nb[1] : 0,
        row_ids != nullptr ? static_cast<const std::int64_t*>(row_ids->data) : nullptr, columns,
        static_cast<std::uint8_t*>(out.codes.data), static_cast<float2*>(out.group_params.data),
        out.codes.nb[2] / kI8G32GroupRows);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
