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
                      dim3(iq_kernel::kDecodeDownGroups, jobs),
                      iq_kernel::decode_down_threads<Codec>(), 0, stream, params);
    } else {
        launch<Mixed>(iq_kernel::iq_down_decode_kernel<Codec, 8, Mixed>,
                      dim3(iq_kernel::kDecodeDownGroups, jobs),
                      iq_kernel::decode_down_threads<Codec>(), 0, stream, params);
    }
}

// Whether a call of grouping G launches `codec` as its own projection: DSpark only MXFP4, the
// mixed Target schedule every codec and the homogeneous one every codec but MXFP4, whose records
// it launches as a separate pass (launch_routing).
template <class G, bool Mixed>
constexpr bool launches_codec(IqExpertCodec codec) {
    const bool native = codec == IqExpertCodec::Mxfp4;
    return std::is_same_v<G, DsparkGrouping> ? native : Mixed || !native;
}

// Runs body.template operator()<Lane>() with the lane codec of `codec`, which the wrapper has
// matched to the routing. Each routing instantiates only the codecs it launches.
template <class G, bool Mixed = false, std::size_t Index = 0, class Body>
void with_codec(IqExpertCodec codec, Body&& body) {
    if constexpr (Index == kIqExpertCodecCount) {
        throw std::logic_error("iq_clamped_experts: codec does not belong to the routing");
    } else {
        constexpr auto kCodec = static_cast<IqExpertCodec>(Index);
        if constexpr (launches_codec<G, Mixed>(kCodec)) {
            if (codec == kCodec) {
                body.template operator()<iq_mma::IqLaneFor<kCodec>>();
                return;
            }
        }
        with_codec<G, Mixed, Index + 1>(codec, body);
    }
}

// The grouping CTA supplies one sorted range per expert. Thread e emits that range's jobs
// into both lists, scanning one packed job count per codec slot. The scans share one warp-prefix
// scratch region and barrier before each reuse; sorted positions and intermediate activations are
// not duplicated.
inline constexpr std::int32_t kMaxTargetJobs = [] {
    std::int32_t jobs = 0;
    for (std::int32_t tokens = 1; tokens <= kIqExpertsMaxTokens; ++tokens) {
        jobs = std::max(jobs, iq_experts_max_jobs(IqExpertRouting::Target, tokens));
    }
    return jobs;
}();

struct EmitProjectionJobs {
    const std::int32_t* codecs;
    MoeJob* down_jobs;
    IqProjectionJobs* projections;

    __device__ void operator()(int expert, int width, int assignments, int jobs, int sorted_base,
                               int tile, MoeJob* gate_up_jobs) const {
        using Counts = iq::PackedCodecCounts<kIqPackCodecs>;
        using Packed = typename Counts::Word;
        static_assert(kMaxTargetJobs < (1 << Counts::kBits));
        __shared__ Packed scratch[TargetGrouping::kWarps + 1];
        const auto pair = expert < width ? codecs[expert] : 0;
        for (int projection = 0; projection < 2; ++projection) {
            const int bucket       = iq::tag_slot(pair, projection);
            const auto packed_jobs = Counts::field(jobs, bucket);
            Packed total           = 0;
            const auto offset =
                moe_block_exclusive_sum<TargetGrouping::kWarps>(packed_jobs, scratch, total);
            if (expert < static_cast<int>(kIqPackCodecs)) {
                projections[projection].base[expert]  = Counts::before(total, expert);
                projections[projection].count[expert] = Counts::count(total, expert);
            }
            const int base = Counts::before(total, bucket) + Counts::count(offset, bucket);
            auto* list     = projection == 0 ? gate_up_jobs : down_jobs;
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
        for (std::size_t bucket = 0; bucket < operands.slots.codecs.size(); ++bucket) {
            const auto codec = operands.slots.codecs[bucket];
            const auto rows  = eligible[static_cast<std::size_t>(codec)];
            if (rows == 0) { continue; }
            const auto jobs     = std::min(assignments, assignments / token_tile + rows);
            params.bucket_count = schedule.count + bucket;
            params.bucket_base  = schedule.base + bucket;
            with_codec<G, true>(codec,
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
