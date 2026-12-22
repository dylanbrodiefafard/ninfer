#include "ops/launcher/iq_clamped_experts.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/kernel/iq_clamped_experts.cuh"
#include "ops/kernel/moe_grouping.cuh"

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

using TargetGrouping =
    MoeGroupingGeometry<kIqExpertsPerLayer, kIqExpertRoutesPerToken, false, true>;
using DsparkGrouping =
    MoeGroupingGeometry<kDsparkExpertsPerStage, kDsparkExpertRoutesPerToken, false>;
static_assert(TargetGrouping::kSlots == iq_slots(IqExpertRouting::Target) &&
              TargetGrouping::kMaskWords == iq_expert_mask_words(IqExpertRouting::Target));
static_assert(DsparkGrouping::kSlots == iq_slots(IqExpertRouting::Dspark) &&
              DsparkGrouping::kMaskWords == iq_expert_mask_words(IqExpertRouting::Dspark));

using iq_mma::IqLaneIq1M;
using iq_mma::IqLaneIq2Xs;
using iq_mma::IqLaneIq2Xxs;
using iq_mma::IqLaneMxfp4;

// Raises a wide kernel's dynamic shared-memory limit once (the product runs on one device).
template <auto Kernel, std::size_t Bytes>
void enable_shared_bytes() {
    static const bool enabled = [] {
        CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(Bytes)));
        return true;
    }();
    static_cast<void>(enabled);
}

// Every kernel after the grouping is launched as a programmatic dependent of its predecessor
// (core/pdl.cuh): its prologue (grid staging, and in the down projection the first weight chunk)
// overlaps the predecessor's tail, and each waits before reading the predecessor's output.
template <bool Mixed, class... Args>
void launch(void (*kernel)(Args...), dim3 grid, int threads, std::size_t smem, cudaStream_t stream,
            const IqKernelParams& params) {
    if constexpr (Mixed) {
        cudaLaunchConfig_t config{};
        config.gridDim          = grid;
        config.blockDim         = dim3(threads);
        config.dynamicSmemBytes = smem;
        config.stream           = stream;
        CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, params));
    } else {
        CUDA_CHECK(pdl::launch_dependent(pdl::LaunchConfig{grid, dim3(threads), smem, stream},
                                         kernel, params));
    }
}

template <class G, class Codec, bool Mixed = false>
void launch_gate_up(const IqKernelParams& params, std::int32_t token_tile, std::int32_t max_jobs,
                    cudaStream_t stream) {
    const auto jobs = static_cast<unsigned>(max_jobs);
    if (token_tile == kIqWideTokenTile) {
        constexpr auto kernel       = iq_kernel::iq_gate_up_wide_kernel<G, Codec, Mixed>;
        constexpr std::size_t kSmem = iq_kernel::wide_shared_bytes<Codec>();
        enable_shared_bytes<kernel, kSmem>();
        launch<Mixed>(kernel, dim3(iq_kernel::kWideGateUpGroups, jobs), iq_kernel::kWideThreads,
                      kSmem, stream, params);
    } else if (token_tile == 4) {
        launch<Mixed>(iq_kernel::iq_gate_up_decode_kernel<G, Codec, 4, Mixed>,
                      dim3(iq_kernel::kDecodeGateUpGroups, jobs), iq_kernel::kDecodeGateUpThreads,
                      0, stream, params);
    } else {
        launch<Mixed>(iq_kernel::iq_gate_up_decode_kernel<G, Codec, 8, Mixed>,
                      dim3(iq_kernel::kDecodeGateUpGroups, jobs), iq_kernel::kDecodeGateUpThreads,
                      0, stream, params);
    }
}

template <class Codec, bool Mixed = false>
void launch_down(const IqKernelParams& params, std::int32_t token_tile, std::int32_t max_jobs,
                 cudaStream_t stream) {
    const auto jobs = static_cast<unsigned>(max_jobs);
    if (token_tile == kIqWideTokenTile) {
        constexpr auto kernel       = iq_kernel::iq_down_wide_kernel<Codec, Mixed>;
        constexpr std::size_t kSmem = iq_kernel::wide_shared_bytes<Codec>();
        enable_shared_bytes<kernel, kSmem>();
        launch<Mixed>(kernel, dim3(iq_kernel::kWideDownGroups, jobs), iq_kernel::kWideThreads,
                      kSmem, stream, params);
    } else if (token_tile == 4) {
        launch<Mixed>(iq_kernel::iq_down_decode_kernel<Codec, 4, Mixed>,
                      dim3(iq_kernel::kDecodeDownGroups, jobs), iq_kernel::kDecodeDownThreads, 0,
                      stream, params);
    } else {
        launch<Mixed>(iq_kernel::iq_down_decode_kernel<Codec, 8, Mixed>,
                      dim3(iq_kernel::kDecodeDownGroups, jobs), iq_kernel::kDecodeDownThreads, 0,
                      stream, params);
    }
}

// Runs body.template operator()<Lane>() with the lane codec of `codec`, which the wrapper has
// matched to the routing: the GGUF IQ codecs for the target, MXFP4 for DSpark. Each routing
// instantiates only its own codecs.
template <class G, bool Mixed = false, class Body>
void with_codec(IqExpertCodec codec, Body&& body) {
    if constexpr (std::is_same_v<G, DsparkGrouping>) {
        if (codec == IqExpertCodec::Mxfp4) {
            body.template operator()<IqLaneMxfp4>();
            return;
        }
    } else {
        switch (codec) {
        case IqExpertCodec::Iq1M:
            body.template operator()<IqLaneIq1M>();
            return;
        case IqExpertCodec::Iq2Xxs:
            body.template operator()<IqLaneIq2Xxs>();
            return;
        case IqExpertCodec::Iq2Xs:
            body.template operator()<IqLaneIq2Xs>();
            return;
        case IqExpertCodec::Mxfp4:
            if constexpr (Mixed) {
                body.template operator()<IqLaneMxfp4>();
                return;
            }
            break;
        }
    }
    throw std::logic_error("iq_clamped_experts: codec does not belong to the routing");
}

// The grouping CTA supplies one sorted range per expert. Thread e emits that range's jobs
// into both lists, scanning four counts in packed 16-bit lanes (at most 4096 * 6 jobs, so
// carries cannot cross lanes). The scans share one warp-prefix scratch region and barrier
// before each reuse; sorted positions and intermediate activations are not duplicated.
struct EmitProjectionJobs {
    const std::int32_t* codecs;
    MoeJob* down_jobs;
    IqProjectionJobs* projections;

    __device__ void operator()(int expert, int width, int assignments, int jobs, int sorted_base,
                               int tile, MoeJob* gate_up_jobs) const {
        using Packed = unsigned long long;
        static_assert(kIqExpertsMaxTokens * TargetGrouping::kSlots < (1 << 16));
        __shared__ Packed scratch[TargetGrouping::kWarps + 1];
        const auto pair = expert < width ? codecs[expert] : 0;
        for (int projection = 0; projection < 2; ++projection) {
            const int bucket       = (pair >> (8 * projection)) & 3;
            const auto packed_jobs = static_cast<Packed>(jobs) << (16 * bucket);
            Packed total           = 0;
            const auto offset =
                moe_block_exclusive_sum<TargetGrouping::kWarps>(packed_jobs, scratch, total);
            int base = 0;
            for (int c = 0; c < bucket; ++c) { base += (total >> (16 * c)) & 0xffff; }
            if (expert < 4) {
                int prefix = 0;
                for (int c = 0; c < expert; ++c) { prefix += (total >> (16 * c)) & 0xffff; }
                projections[projection].base[expert]  = prefix;
                projections[projection].count[expert] = (total >> (16 * expert)) & 0xffff;
            }
            base += (offset >> (16 * bucket)) & 0xffff;
            auto* list = projection == 0 ? gate_up_jobs : down_jobs;
            for (int job = 0; job < jobs; ++job) {
                list[base + job] =
                    MoeJob{expert, sorted_base + job * tile, min(tile, assignments - job * tile)};
            }
        }
    }
};

void launch_mixed(const IqExpertsOperands& operands, const IqExpertsWorkspace& workspace,
                  IqKernelParams params, std::int32_t token_tile, cudaStream_t stream) {
    using G = TargetGrouping;
    moe_group_kernel<G, false, EmitProjectionJobs><<<1, G::kThreads, 0, stream>>>(
        operands.expert_ids, nullptr, operands.local_experts, operands.tokens, token_tile,
        workspace.sorted, workspace.jobs, nullptr, operands.width, nullptr,
        EmitProjectionJobs{operands.row_codecs, workspace.down_jobs, workspace.projections});
    CUDA_CHECK(cudaGetLastError());
    params.row_codecs         = operands.row_codecs;
    const auto assignments    = operands.tokens * G::kSlots;
    const auto launch_buckets = [&](const auto& eligible, const IqProjectionJobs& schedule,
                                    const auto& project) {
        for (std::size_t bucket = 0; bucket < eligible.size(); ++bucket) {
            if (eligible[bucket] == 0) { continue; }
            const auto jobs = std::min(assignments, assignments / token_tile + eligible[bucket]);
            params.bucket_count = schedule.count + bucket;
            params.bucket_base  = schedule.base + bucket;
            with_codec<G, true>(static_cast<IqExpertCodec>(bucket),
                                [&]<class Codec>() { project.template operator()<Codec>(jobs); });
        }
    };
    launch_buckets(operands.gate_up_eligible, workspace.projections[0], [&]<class Codec>(int jobs) {
        launch_gate_up<G, Codec, true>(params, token_tile, jobs, stream);
    });
    params.jobs = workspace.down_jobs;
    launch_buckets(operands.down_eligible, workspace.projections[1], [&]<class Codec>(int jobs) {
        launch_down<Codec, true>(params, token_tile, jobs, stream);
    });
    // Full stream edges join all contribution writers before merging any original route slot.
    const dim3 grid(kIqExpertHidden / kMoeMergeRowsPerBlock,
                    static_cast<unsigned>(operands.tokens));
    const auto merge = [&]<class Contribution>(const Contribution* contributions) {
        moe_merge_kernel<G, kIqExpertHidden, Contribution><<<grid, kMoeMergeThreads, 0, stream>>>(
            contributions, operands.expert_ids, operands.local_experts, nullptr, operands.y,
            operands.width);
        CUDA_CHECK(cudaGetLastError());
    };
    if (workspace.contributions_bf16 != nullptr) {
        merge(workspace.contributions_bf16);
    } else {
        merge(workspace.contributions);
    }
}

template <class G>
void launch_routing(const IqExpertsOperands& operands, const IqExpertsWorkspace& workspace,
                    cudaStream_t stream) {
    const std::int32_t tokens      = operands.tokens;
    const std::int32_t token_tile  = iq_experts_token_tile(tokens);
    const std::int32_t max_jobs    = iq_experts_max_jobs(operands.routing, tokens);
    const std::int64_t assignments = static_cast<std::int64_t>(tokens) * G::kSlots;

    IqKernelParams params{};
    params.records            = operands.records;
    params.jobs               = workspace.jobs;
    params.schedule           = workspace.schedule;
    params.sorted             = workspace.sorted;
    params.x_codes            = operands.x_codes;
    params.x_params           = operands.x_params;
    params.x_code_stride      = operands.x_code_stride;
    params.x_param_stride     = operands.x_param_stride;
    params.h_codes            = workspace.h_codes;
    params.h_params           = workspace.h_params;
    params.h_code_stride      = 32 * assignments;
    params.h_param_stride     = 2 * assignments;
    params.route_weights      = operands.route_weights;
    params.contributions      = workspace.contributions;
    params.contributions_bf16 = workspace.contributions_bf16;

    if constexpr (std::is_same_v<G, TargetGrouping>) {
        if (operands.row_codecs != nullptr) {
            launch_mixed(operands, workspace, params, token_tile, stream);
            return;
        }
        if (operands.native != nullptr) {
            // Source records are primary-local. Their disjoint job pass writes only their
            // original contribution slots. Reuse grouping and intermediate scratch before
            // merging the IQ and native contributions together in router order.
            moe_group_kernel<G><<<1, G::kThreads, 0, stream>>>(
                operands.expert_ids, nullptr, operands.native, tokens, token_tile, workspace.sorted,
                workspace.jobs, workspace.schedule, operands.width);
            CUDA_CHECK(cudaGetLastError());
            params.down_offset = iq_gate_up_plane_bytes(IqExpertCodec::Mxfp4);
            launch_gate_up<G, IqLaneMxfp4>(params, token_tile, max_jobs, stream);
            launch_down<IqLaneMxfp4>(params, token_tile, max_jobs, stream);
            moe_group_kernel<G, true><<<1, G::kThreads, 0, stream>>>(
                operands.expert_ids, nullptr, operands.local_experts, tokens, token_tile,
                workspace.sorted, workspace.jobs, workspace.schedule, operands.width,
                operands.native);
        }
    }
    if (operands.native == nullptr) {
        moe_group_kernel<G><<<1, G::kThreads, 0, stream>>>(
            operands.expert_ids, nullptr, operands.local_experts, tokens, token_tile,
            workspace.sorted, workspace.jobs, workspace.schedule, operands.width);
    }
    CUDA_CHECK(cudaGetLastError());
    params.down_offset = iq_gate_up_plane_bytes(operands.codecs.gate_up);
    with_codec<G>(operands.codecs.gate_up, [&]<class Codec>() {
        launch_gate_up<G, Codec>(params, token_tile, max_jobs, stream);
    });
    with_codec<G>(operands.codecs.down,
                  [&]<class Codec>() { launch_down<Codec>(params, token_tile, max_jobs, stream); });

    const dim3 merge_grid(kIqExpertHidden / kMoeMergeRowsPerBlock, static_cast<unsigned>(tokens));
    const pdl::LaunchConfig merge{merge_grid, dim3(kMoeMergeThreads), 0, stream};
    if (workspace.contributions_bf16 != nullptr) {
        CUDA_CHECK(pdl::launch_dependent(
            merge, moe_merge_kernel<G, kIqExpertHidden, std::uint16_t>,
            static_cast<const std::uint16_t*>(workspace.contributions_bf16), operands.expert_ids,
            operands.local_experts, static_cast<std::uint16_t*>(nullptr), operands.y,
            operands.width));
    } else {
        CUDA_CHECK(pdl::launch_dependent(merge, moe_merge_kernel<G, kIqExpertHidden, float>,
                                         static_cast<const float*>(workspace.contributions),
                                         operands.expert_ids, operands.local_experts,
                                         static_cast<std::uint16_t*>(nullptr), operands.y,
                                         operands.width));
    }
}

} // namespace

void iq_clamped_experts_launch(const IqExpertsOperands& operands,
                               const IqExpertsWorkspace& workspace, cudaStream_t stream) {
    if (operands.routing == IqExpertRouting::Target) {
        launch_routing<TargetGrouping>(operands, workspace, stream);
    } else {
        launch_routing<DsparkGrouping>(operands, workspace, stream);
    }
}

} // namespace ninfer::ops::detail
