// Host side and homogeneous kernels of iq_clamped_experts_helper
// (ninfer/ops/iq_clamped_experts_helper.h) on the R9700; the kernels are described in
// iq_clamped_experts_helper_kernels.cuh.

#include "ninfer/ops/iq_clamped_experts_helper.h"

#include "ops/r9700/iq_clamped_experts_helper_kernels.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

// Grid (H / 512, max_tokens), 128 threads. Each thread merges four rows in one compact
// token. No LDS or atomics: the stream completes all projection grids before this grid.
constexpr int kMixedMergeThreads = 128;
constexpr int kMixedMergeRows    = 4 * kMixedMergeThreads;
static_assert(kHidden % kMixedMergeRows == 0);

__global__ void __launch_bounds__(kMixedMergeThreads) mixed_merge_kernel(const Params p) {
    const int token = static_cast<int>(blockIdx.y);
    if (token >= call_tokens(p)) { return; }
    const int row =
        kMixedMergeRows * static_cast<int>(blockIdx.x) + 4 * static_cast<int>(threadIdx.x);
    merge_rows(p, token, row);
}

// One thread signals after the whole reduction is complete in stream order, including the
// mapped payload's system-scope visibility. Skip/failure has no result rows to publish.
__global__ void mixed_publish_kernel(const Params p) {
    __hip_atomic_store(p.signal_flag, *p.signal_value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

[[noreturn]] void reject(const std::string& what) {
    throw std::invalid_argument("iq_clamped_experts_helper: " + what);
}

void check(hipError_t status, const char* what) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string("iq_clamped_experts_helper: ") + what + ": " +
                                 hipGetErrorString(status));
    }
}

void check_extent(std::int32_t max_tokens, const char* what) {
    if (max_tokens < 1 || max_tokens > kIqHelperMaxTokens) {
        reject(std::string(what) + " must be in [1, " + std::to_string(kIqHelperMaxTokens) + "]");
    }
}

bool aligned(const void* p, std::size_t alignment) {
    return reinterpret_cast<std::uintptr_t>(p) % alignment == 0;
}

struct Span {
    const void* base;
    std::size_t bytes;
};

bool overlaps(const Span& a, const Span& b) {
    if (a.base == nullptr || b.base == nullptr || a.bytes == 0 || b.bytes == 0) { return false; }
    const auto a0 = reinterpret_cast<std::uintptr_t>(a.base);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b.base);
    return a0 < b0 + b.bytes && b0 < a0 + a.bytes;
}

bool valid_codec(IqExpertCodec codec) {
    return static_cast<std::size_t>(codec) < kIqExpertCodecCount && iq_codec_traits(codec).helper;
}

} // namespace

IqClampedExpertsHelperWorkspace::IqClampedExpertsHelperWorkspace(std::int32_t max_tokens,
                                                                 IqExpertSchedule schedule)
    : max_tokens_(max_tokens), schedule_(schedule) {
    check_extent(max_tokens, "workspace max_tokens");
    check(hipGetDevice(&device_), "hipGetDevice");
    void* base = nullptr;
    check(hipMalloc(&base, workspace_layout(max_tokens, schedule).bytes), "workspace allocation");
    base_ = static_cast<std::byte*>(base);
    try {
        reset(nullptr);
        check(hipStreamSynchronize(nullptr), "workspace zeroing");
    } catch (...) {
        static_cast<void>(hipFree(base_));
        throw;
    }
}

IqClampedExpertsHelperWorkspace::~IqClampedExpertsHelperWorkspace() {
    // A failed free surfaces at the owner's next checked call; a destructor cannot propagate it.
    static_cast<void>(hipFree(base_));
}

std::size_t IqClampedExpertsHelperWorkspace::device_bytes(std::int32_t max_tokens,
                                                          IqExpertSchedule schedule) {
    check_extent(max_tokens, "workspace max_tokens");
    return workspace_layout(max_tokens, schedule).bytes;
}

void IqClampedExpertsHelperWorkspace::reset(hipStream_t stream) {
    // control, active and merge are contiguous from the base, ending where the items start.
    check(hipMemsetAsync(base_, 0, workspace_layout(max_tokens_, schedule_).items, stream),
          "workspace counter reset");
}

namespace {
enum class InputStorage { Staged, Mapped };

[[nodiscard]] Params prepare(const IqClampedExpertsHelperArgs& args,
                             IqClampedExpertsHelperWorkspace& workspace, InputStorage storage) {
    const std::int32_t max_tokens = args.max_tokens;
    check_extent(max_tokens, "max_tokens");
    if (max_tokens > workspace.max_tokens()) {
        reject("max_tokens " + std::to_string(max_tokens) + " exceeds the workspace's " +
               std::to_string(workspace.max_tokens()));
    }
    if (args.tokens == nullptr || args.x.codes == nullptr ||
        (storage == InputStorage::Staged && args.x.scales == nullptr) ||
        args.routes.experts == nullptr || args.routes.weights == nullptr ||
        args.bank.records == nullptr || args.bank.width < kIqMinExpertsPerLayer ||
        args.bank.width > kExperts || args.y == nullptr) {
        reject("null operand");
    }
    if (args.bank.row_codecs != nullptr) {
        if (workspace.schedule() != IqExpertSchedule::Mixed || !aligned(args.bank.row_codecs, 4)) {
            reject("mixed dispatch requires typed row tags and mixed workspace");
        }
        const auto count = [&](const auto& buckets) {
            int total = 0;
            for (const auto n : buckets) {
                if (n < 0 || n > args.bank.width - total) { reject("invalid mixed bucket bound"); }
                total += n;
            }
            for (std::size_t c = 0; c < kIqExpertCodecCount; ++c) {
                if (buckets[c] > 0 && !kIqExpertCodecs[c].helper) {
                    reject("a mixed bucket names a codec without gfx1201 kernels");
                }
            }
            return total;
        };
        if (count(args.bank.gate_up_eligible) != count(args.bank.down_eligible)) {
            reject("mixed projections must cover the same eligible rows");
        }
        if (!args.bank.slots.cover(args.bank.gate_up_eligible) ||
            !args.bank.slots.cover(args.bank.down_eligible)) {
            reject("an eligible codec has no slot");
        }
    } else if (!valid_codec(args.bank.codecs.gate_up) || !valid_codec(args.bank.codecs.down)) {
        reject("invalid codec");
    }
    if (!aligned(args.tokens, 4) || !aligned(args.x.codes, 16) || !aligned(args.x.scales, 16) ||
        !aligned(args.routes.experts, 4) || !aligned(args.routes.weights, 4) ||
        !aligned(args.bank.records, 8) || !aligned(args.y, 16)) {
        reject("misaligned operand");
    }
    if (args.completion.flag != nullptr &&
        (args.completion.value == nullptr || !aligned(args.completion.flag, 8) ||
         !aligned(args.completion.value, 8))) {
        reject("a completion signal requires an aligned flag and value");
    }
    const auto rows = static_cast<std::size_t>(max_tokens);
    const Span y{args.y, rows * kHidden * sizeof(std::uint16_t)};
    const Span inputs[] = {
        {args.tokens, sizeof(std::int32_t)},
        {args.x.codes, rows * kHidden},
        {args.x.scales, rows * kHiddenGroups * sizeof(float)},
        {args.routes.experts, rows * kRoutes * sizeof(std::int32_t)},
        {args.routes.weights, rows * kRoutes * sizeof(float)},
        {args.bank.records, static_cast<std::size_t>(args.bank.width) * sizeof(std::uint64_t)},
        {args.bank.row_codecs, static_cast<std::size_t>(args.bank.width) * sizeof(std::int32_t)},
    };
    for (const Span& input : inputs) {
        if (overlaps(y, input)) { reject("y overlaps an input"); }
    }
    if (args.completion.flag != nullptr) {
        const Span flag{args.completion.flag, sizeof(std::uint64_t)};
        const Span value{args.completion.value, sizeof(std::uint64_t)};
        if (overlaps(value, y)) { reject("the completion value overlaps y"); }
        if (overlaps(flag, y) || overlaps(flag, value)) {
            reject("the completion flag overlaps an operand");
        }
        for (const Span& input : inputs) {
            if (overlaps(flag, input)) { reject("the completion flag overlaps an operand"); }
        }
    }
    int device = 0;
    check(hipGetDevice(&device), "hipGetDevice");
    if (device != workspace.device()) { reject("workspace belongs to another device"); }

    const WorkspaceLayout layout = workspace_layout(workspace.max_tokens(), workspace.schedule());
    std::byte* base              = workspace.base();
    Params params{};
    params.tokens        = args.tokens;
    params.max_tokens    = max_tokens;
    params.item_tokens   = item_cap(max_tokens);
    params.x_codes       = args.x.codes;
    params.x_scales      = args.x.scales;
    params.experts       = args.routes.experts;
    params.weights       = args.routes.weights;
    params.records       = args.bank.records;
    params.width         = args.bank.width;
    params.down_offset   = iq_gate_up_plane_bytes(args.bank.codecs.gate_up);
    params.y             = args.y;
    params.signal_flag   = args.completion.flag;
    params.signal_value  = args.completion.value;
    params.control       = reinterpret_cast<std::uint32_t*>(base);
    params.active        = reinterpret_cast<std::uint32_t*>(base + layout.active);
    params.merge         = reinterpret_cast<std::uint32_t*>(base + layout.merge);
    params.items         = reinterpret_cast<Item*>(base + layout.items);
    params.order         = reinterpret_cast<std::int32_t*>(base + layout.order);
    params.gated         = reinterpret_cast<std::int8_t*>(base + layout.gated);
    params.gated_scales  = reinterpret_cast<float*>(base + layout.gated_scales);
    params.x_gathered    = reinterpret_cast<float*>(base + layout.x_gathered);
    params.contributions = reinterpret_cast<float*>(base + layout.contributions);
    params.row_codecs    = args.bank.row_codecs;
    if (params.row_codecs != nullptr) {
        params.control += kMixedOffset;
        params.down_items = reinterpret_cast<Item*>(base + layout.down_items);
    }
    return params;
}

// Whether a mixed call takes the combined kernels, which have no Wb items and fix each bucket's codec.
bool combined_call(const IqHelperExpertBank& bank, int item_tokens) {
    if (item_tokens > kW8MaxTokens) { return false; }
    for (std::size_t bucket = 0; bucket < kIqPackCodecs; ++bucket) {
        if (bank.slots.codecs[bucket] != combined_codec(bucket)) { return false; }
    }
    return true;
}

void launch_projections(Params params, const IqHelperExpertBank& bank, hipStream_t stream) {
    // hipLaunchKernel returns this launch's status, not an earlier error still latched in the
    // runtime's last-error state.
    void* kernel_args[] = {&params};
    // Sums the contributions of a mixed call per token and signals its completion.
    const auto join = [&] {
        check(hipLaunchKernel(reinterpret_cast<const void*>(&mixed_merge_kernel),
                              dim3(kHidden / kMixedMergeRows, params.max_tokens),
                              dim3(kMixedMergeThreads), kernel_args, 0, stream),
              "mixed merge launch");
        if (params.signal_flag != nullptr) {
            check(hipLaunchKernel(reinterpret_cast<const void*>(&mixed_publish_kernel), dim3(1),
                                  dim3(1), kernel_args, 0, stream),
                  "mixed completion launch");
        }
    };
    if (bank.row_codecs != nullptr && combined_call(bank, params.item_tokens)) {
        const auto slots = static_cast<unsigned>(combined_slots(params.max_tokens));
        check(hipLaunchKernel(iq_combined_kernel(false, params.item_tokens),
                              dim3(kGateUpRowBlocks, slots), dim3(GateUpShape::kThreads),
                              kernel_args, 0, stream),
              "combined gate|up launch");
        check(hipLaunchKernel(iq_combined_kernel(true, params.item_tokens),
                              dim3(kDownRowBlocks, slots), dim3(DownShape::kThreads), kernel_args,
                              0, stream),
              "combined down launch");
        join();
        return;
    }
    if (bank.row_codecs != nullptr) {
        const auto project = [&](const auto& eligible, int projection, auto kernel, int rows,
                                 int threads) {
            for (int bucket = 0; bucket < kIqBuckets; ++bucket) {
                const auto codec   = bank.slots.codecs[bucket];
                const auto records = eligible[static_cast<std::size_t>(codec)];
                if (records == 0) { continue; }
                const auto slots = std::min(kItemSlots, max_items(params.max_tokens, records));
                params.bucket    = bucket + projection * kIqBuckets;
                check(hipLaunchKernel(kernel(codec, params.item_tokens),
                                      dim3(rows, slots), dim3(threads), kernel_args, 0, stream),
                      "mixed projection launch");
            }
        };
        project(bank.gate_up_eligible, 0, iq_mixed_gate_up_kernel, kGateUpRowBlocks,
                GateUpShape::kThreads);
        project(bank.down_eligible, 1, iq_mixed_down_kernel, kDownRowBlocks,
                DownShape::kThreads);
        join();
        return;
    }
    const auto slots = static_cast<unsigned>(std::min(kItemSlots, max_items(params.max_tokens)));
    check(hipLaunchKernel(
              projection_kernel_for<false, false>(bank.codecs.gate_up, params.item_tokens),
              dim3(kGateUpRowBlocks, slots), dim3(GateUpShape::kThreads), kernel_args, 0, stream),
          "gate|up launch");
    check(hipLaunchKernel(projection_kernel_for<true, false>(bank.codecs.down, params.item_tokens),
                          dim3(kDownRowBlocks, slots), dim3(DownShape::kThreads), kernel_args, 0,
                          stream),
          "down launch");
}
} // namespace

void iq_clamped_experts_helper(const IqClampedExpertsHelperArgs& args,
                               IqClampedExpertsHelperWorkspace& workspace, hipStream_t stream) {
    auto params         = prepare(args, workspace, InputStorage::Staged);
    void* kernel_args[] = {&params};
    check(hipLaunchKernel(params.row_codecs == nullptr
                              ? reinterpret_cast<const void*>(&group_kernel<false>)
                              : reinterpret_cast<const void*>(&group_kernel<true>),
                          dim3(1), dim3(kGroupThreads), kernel_args, 0, stream),
          "group launch");
    launch_projections(params, args.bank, stream);
}

void validate_iq_mixed_import(ExpertImportRoute route, std::uint32_t max_tokens) {
    int device = 0, max_lds = 0;
    check(hipGetDevice(&device), "mixed importer device");
    check(hipDeviceGetAttribute(&max_lds, hipDeviceAttributeMaxSharedMemoryPerBlock, device),
          "mixed importer LDS limit");
    hipFuncAttributes attributes{};
    const auto* kernel =
        route == ExpertImportRoute::Mapped
            ? reinterpret_cast<const void*>(&import_group_kernel<ExpertImportRoute::Mapped, true>)
            : reinterpret_cast<const void*>(&import_group_kernel<ExpertImportRoute::Split48, true>);
    check(hipFuncGetAttributes(&attributes, kernel), "mixed importer static LDS");
    const auto dynamic = std::min(max_tokens, kExpertMailboxDmaTokens - 1) * kIqScaleBytes;
    if (max_lds <= 0 || attributes.sharedSizeBytes + dynamic > static_cast<std::size_t>(max_lds)) {
        reject("mixed importer static and dynamic LDS exceed the device limit");
    }
}

void iq_clamped_experts_mailbox(const ExpertMailboxView& view, std::uint32_t layer,
                                std::uint32_t tokens, const IqHelperDecodeStaging& staging,
                                IqHelperExpertBank bank, IqClampedExpertsHelperWorkspace& workspace,
                                const HipStream& stream) {
    if (tokens >= kExpertMailboxDmaTokens || view.geometry.routes != kRoutes ||
        view.geometry.scale_bytes != kIqScaleBytes || view.geometry.result_bytes != kHidden * 2) {
        reject("invalid mapped IQ mailbox geometry or width");
    }
    const auto ticks = mailbox_hip::import_deadline_ticks(view, layer, tokens, stream);
    const auto& slot = view.slots[layer];
    auto params =
        prepare({.tokens     = reinterpret_cast<const std::int32_t*>(staging.count),
                 .max_tokens = static_cast<std::int32_t>(tokens),
                 .x          = {.codes = staging.codes},
                 .routes     = {.experts = staging.ids, .weights = staging.weights},
                 .bank       = bank,
                 .y          = static_cast<std::uint16_t*>(slot.partial),
                 .completion = {.flag = &slot.response->word, .value = staging.publication}},
                workspace, InputStorage::Mapped);
    const auto queue    = static_cast<hipStream_t>(stream.get());
    auto packet         = view;
    auto buffers        = staging;
    auto deadline_ticks = ticks;
    void* kernel_args[] = {&packet, &layer, &buffers, &deadline_ticks, &params};
    const auto importer = [&]<bool Mixed>() {
        return view.import_route == ExpertImportRoute::Mapped
                   ? reinterpret_cast<const void*>(
                         &import_group_kernel<ExpertImportRoute::Mapped, Mixed>)
                   : reinterpret_cast<const void*>(
                         &import_group_kernel<ExpertImportRoute::Split48, Mixed>);
    };
    const auto* kernel =
        params.row_codecs == nullptr ? importer.operator()<false>() : importer.operator()<true>();
    check(hipLaunchKernel(kernel, dim3(mailbox_hip::import_blocks(view.import_route, tokens)),
                          dim3(mailbox_hip::kImportThreads), kernel_args, tokens * kIqScaleBytes,
                          queue),
          "mapped import and group launch");
    launch_projections(params, bank, queue);
}

} // namespace ninfer::ops
