// ninfer::ops - iq_clamped_experts wrapper: implements the public api, validates parameters,
// carves the workspace, and dispatches to the launcher. Host-compiled; never includes the kernel
// code.
#include "ninfer/ops/iq_clamped_experts.h"

#include "ops/common/i8g32_activation_check.h"
#include "ops/launcher/iq_clamped_experts.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace ninfer::ops {

namespace {

constexpr const char* kOp             = "iq_clamped_experts";
constexpr std::size_t kWorkspaceAlign = 256;

void require(bool condition, const char* what) {
    if (!condition) { throw std::invalid_argument(std::string(kOp) + ": " + what); }
}

void require_tensor(const Tensor& t, DType dtype, std::int32_t ne0, std::int32_t ne1,
                    const char* what) {
    require(t.dtype == dtype && t.ne[0] == ne0 && t.ne[1] == ne1 && t.ne[2] == 1 && t.ne[3] == 1 &&
                t.is_contiguous() && t.data != nullptr &&
                (reinterpret_cast<std::uintptr_t>(t.data) % 16) == 0,
            what);
}

bool overlaps(const Tensor& a, const Tensor& b) {
    const auto a_begin = reinterpret_cast<std::uintptr_t>(a.data);
    const auto b_begin = reinterpret_cast<std::uintptr_t>(b.data);
    return a_begin < b_begin + b.bytes() && b_begin < a_begin + a.bytes();
}

constexpr std::size_t align_up(std::size_t bytes) {
    return (bytes + kWorkspaceAlign - 1) / kWorkspaceAlign * kWorkspaceAlign;
}

// Region sizes of the workspace layout in detail::IqExpertsWorkspace, in allocation order.
struct WorkspaceBytes {
    std::size_t jobs;
    std::size_t schedule;
    std::size_t down_jobs;
    std::size_t sorted;
    std::size_t h_codes;
    std::size_t h_params;
    std::size_t contributions;
};

[[nodiscard]] constexpr bool bf16_contributions(std::int32_t tokens) {
    return tokens > detail::kIqFp32ContributionMaxTokens;
}

constexpr WorkspaceBytes workspace_bytes(IqExpertRouting routing, std::int32_t tokens,
                                         IqExpertSchedule schedule) {
    const auto assignments =
        static_cast<std::size_t>(tokens) * static_cast<std::size_t>(detail::iq_slots(routing));
    const auto groups = static_cast<std::size_t>(kIqExpertIntermediate / detail::kI8G32GroupRows);
    const auto jobs   = static_cast<std::size_t>(detail::iq_experts_max_jobs(routing, tokens)) *
                        sizeof(detail::MoeJob);
    const bool mixed  = schedule == IqExpertSchedule::Mixed;
    return {jobs,
            mixed ? 2 * sizeof(detail::IqProjectionJobs) : sizeof(detail::MoeJobSchedule),
            mixed ? jobs : 0,
            assignments * sizeof(std::int32_t),
            assignments * kIqExpertIntermediate,
            2 * assignments * groups * sizeof(float),
            assignments * kIqExpertHidden *
                (bf16_contributions(tokens) ? sizeof(std::uint16_t) : sizeof(float))};
}

// High-water bytes from a 256-byte aligned cursor: internal alignment gaps, no trailing padding.
constexpr std::size_t workspace_total(IqExpertRouting routing, std::int32_t tokens,
                                      IqExpertSchedule schedule) {
    const WorkspaceBytes bytes = workspace_bytes(routing, tokens, schedule);
    return align_up(bytes.jobs) + align_up(bytes.schedule) + align_up(bytes.down_jobs) +
           align_up(bytes.sorted) + align_up(bytes.h_codes) + align_up(bytes.h_params) +
           bytes.contributions;
}

} // namespace

std::size_t iq_clamped_experts_workspace_capacity_bytes(IqExpertRouting routing,
                                                        std::int32_t max_tokens,
                                                        IqExpertSchedule schedule) {
    if (max_tokens < 1 || max_tokens > kIqExpertsMaxTokens) {
        throw std::invalid_argument(
            "iq_clamped_experts_workspace_capacity_bytes: max_tokens must be in [1,4096]");
    }
    // The workspace is not monotone in T (the contributions narrow to BF16 above 48 tokens), so
    // take the maximum.
    std::size_t capacity = 0;
    for (std::int32_t tokens = 1; tokens <= max_tokens; ++tokens) {
        capacity = std::max(capacity, workspace_total(routing, tokens, schedule));
    }
    return capacity;
}

void iq_clamped_experts(const I8G32Activation& x, const Tensor& expert_ids,
                        const Tensor& route_weights, const IqExpertTable& experts,
                        const Tensor* local_experts, Tensor& y, WorkspaceArena& workspace,
                        cudaStream_t stream) {
    const std::int32_t tokens = detail::validate_i8g32_activation(x, kIqExpertHidden, kOp);
    require(tokens <= kIqExpertsMaxTokens, "T must be in [1,4096]");
    const IqExpertRouting routing = experts.routing;
    require(routing == IqExpertRouting::Target || routing == IqExpertRouting::Dspark,
            "routing must be Target or Dspark");
    const std::int32_t routes = iq_routing_routes(routing);
    require_tensor(expert_ids, DType::I32, routes, tokens,
                   "expert_ids must be aligned contiguous I32 [K,T]");
    require_tensor(route_weights, DType::FP32, routes, tokens,
                   "route_weights must be aligned contiguous FP32 [K,T]");
    const std::int32_t width = experts.records.ne[0];
    require(routing == IqExpertRouting::Target
                ? width >= kIqCoreExpertsPerLayer && width <= kIqExpertsPerLayer
                : width == kDsparkExpertsPerStage,
            "unsupported record table width");
    require_tensor(experts.records, DType::I64, width, 1,
                   "records must be aligned contiguous I64 [E]");
    const auto schedule = experts.row_codecs.data == nullptr ? IqExpertSchedule::Homogeneous
                                                             : IqExpertSchedule::Mixed;
    if (schedule == IqExpertSchedule::Mixed) {
        require(routing == IqExpertRouting::Target && experts.native.data == nullptr,
                "mixed projection schedule is Target-only and includes its native bucket");
        require_tensor(experts.row_codecs, DType::I32, width, 1,
                       "row_codecs must be aligned contiguous I32 [E]");
        const auto count = [width](const auto& eligible) {
            std::int32_t total = 0;
            for (const auto n : eligible) {
                require(n >= 0 && n <= width - total, "invalid projection bucket eligibility");
                total += n;
            }
            return total;
        };
        require(count(experts.gate_up_eligible) == count(experts.down_eligible),
                "gate/up and down must cover the same eligible rows");
        require(experts.slots.cover(experts.gate_up_eligible) &&
                    experts.slots.cover(experts.down_eligible),
                "an eligible codec has no slot");
        require(!overlaps(y, experts.row_codecs), "y must be disjoint from the row codec table");
    } else {
        for (const IqExpertCodec codec : {experts.codecs.gate_up, experts.codecs.down}) {
            require(static_cast<std::size_t>(codec) < kIqExpertCodecCount &&
                        (codec == IqExpertCodec::Mxfp4) == (routing == IqExpertRouting::Dspark),
                    "a homogeneous call takes MXFP4 for Dspark and any other codec for Target");
        }
    }
    require_tensor(y, DType::FP32, kIqExpertHidden, tokens,
                   "y must be aligned contiguous FP32 [5120,T]");
    for (const Tensor* input :
         {&x.codes, &x.group_params, &expert_ids, &route_weights, &experts.records}) {
        require(!overlaps(y, *input), "y must be disjoint from every input");
    }
    if (experts.native.data != nullptr) {
        require(routing == IqExpertRouting::Target, "native override is Target-only");
        require_tensor(experts.native, DType::I32, kIqExpertMaskWords, 1,
                       "native expert mask must be aligned contiguous I32 [10]");
        require(!overlaps(y, experts.native), "y must be disjoint from the native mask");
    }
    if (local_experts != nullptr) {
        require_tensor(*local_experts, DType::I32, iq_expert_mask_words(routing), 1,
                       "local_experts must be aligned contiguous I32 [E / 32]");
        require(!overlaps(y, *local_experts), "y must be disjoint from local_experts");
    }

    auto scope                 = workspace.scope();
    const WorkspaceBytes bytes = workspace_bytes(routing, tokens, schedule);
    const auto carve           = [&](std::size_t size) {
        return workspace.alloc_bytes(size, kWorkspaceAlign).data;
    };
    detail::IqExpertsWorkspace scratch{};
    scratch.jobs = static_cast<detail::MoeJob*>(carve(bytes.jobs));
    if (schedule == IqExpertSchedule::Mixed) {
        scratch.projections = static_cast<detail::IqProjectionJobs*>(carve(bytes.schedule));
        scratch.down_jobs   = static_cast<detail::MoeJob*>(carve(bytes.down_jobs));
    } else {
        scratch.schedule = static_cast<detail::MoeJobSchedule*>(carve(bytes.schedule));
    }
    scratch.sorted   = static_cast<std::int32_t*>(carve(bytes.sorted));
    scratch.h_codes  = static_cast<std::int8_t*>(carve(bytes.h_codes));
    scratch.h_params = static_cast<float*>(carve(bytes.h_params));
    if (bf16_contributions(tokens)) {
        scratch.contributions_bf16 = static_cast<std::uint16_t*>(carve(bytes.contributions));
    } else {
        scratch.contributions = static_cast<float*>(carve(bytes.contributions));
    }

    detail::IqExpertsOperands operands;
    operands.x_codes       = static_cast<const std::int8_t*>(x.codes.data);
    operands.x_params      = static_cast<const float*>(x.group_params.data);
    operands.x_code_stride = static_cast<std::int64_t>(x.codes.nb[2]);
    operands.x_param_stride =
        static_cast<std::int64_t>(x.group_params.nb[2]) / static_cast<std::int64_t>(sizeof(float));
    operands.expert_ids    = static_cast<const std::int32_t*>(expert_ids.data);
    operands.route_weights = static_cast<const float*>(route_weights.data);
    operands.records       = static_cast<const std::uint64_t*>(experts.records.data);
    operands.routing       = routing;
    operands.codecs        = experts.codecs;
    operands.local_experts =
        local_experts != nullptr ? static_cast<const std::uint32_t*>(local_experts->data) : nullptr;
    operands.native           = static_cast<const std::uint32_t*>(experts.native.data);
    operands.y                = static_cast<float*>(y.data);
    operands.tokens           = tokens;
    operands.width            = width;
    operands.row_codecs       = static_cast<const std::int32_t*>(experts.row_codecs.data);
    operands.slots            = experts.slots;
    operands.gate_up_eligible = experts.gate_up_eligible;
    operands.down_eligible    = experts.down_eligible;
    detail::iq_clamped_experts_launch(operands, scratch, stream);
}

} // namespace ninfer::ops
