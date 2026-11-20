#include "runtime/expert_helper.h"

#include "config.h"
#include "core/arena.h"
#include "core/device.h"
#include "load/binder.h"
#include "ninfer/ops/moe_helper_contract.h"
#include "runtime/expert_helper_device.h"
#include "runtime/expert_helper_profile.h"
#include "runtime/expert_helper_upload.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <optional>
#include <vector>

namespace ninfer::targets::qwen3_8_flash_next {
namespace {
std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// I32 entries of a pipelined half's per-row inputs (lanes, valid columns, PLE snapshot slots).
constexpr std::size_t kHalfRowEntries = kMaxLanes;

// One ring's ExpertRoundPanels for `capacity` packet columns, in allocation order; `split` adds
// the pipelined halves' write scales and round inputs. Each allocation is 256-byte aligned.
template <class Allocate>
ExpertRoundPanels allocate_round_panels(std::uint32_t capacity, bool split, Allocate&& allocate) {
    const std::size_t c = capacity;
    ExpertRoundPanels panels{};
    panels.local_partial   = static_cast<float*>(allocate(c * kExpertPartialBytes));
    panels.remote_partial  = static_cast<float*>(allocate(c * kExpertPartialBytes));
    panels.compact_x       = static_cast<std::uint16_t*>(allocate(c * kExpertActivationBytes));
    panels.compact_ids     = static_cast<std::int32_t*>(allocate(c * (kExpertMetadataBytes / 2)));
    panels.compact_weights = static_cast<float*>(allocate(c * (kExpertMetadataBytes / 2)));
    panels.compact_map     = static_cast<std::int32_t*>(allocate(c * sizeof(std::int32_t)));
    panels.compact_count   = static_cast<std::uint32_t*>(allocate(sizeof(std::uint32_t)));
    if (split) {
        constexpr auto kI32       = sizeof(std::int32_t);
        panels.write_scale        = static_cast<float*>(allocate(c * 4 * sizeof(float)));
        panels.lanes              = static_cast<std::int32_t*>(allocate(kHalfRowEntries * kI32));
        panels.valid_columns      = static_cast<std::int32_t*>(allocate(kHalfRowEntries * kI32));
        panels.ple_snapshot_slots = static_cast<std::int32_t*>(allocate(kHalfRowEntries * kI32));
        panels.slots              = static_cast<std::int32_t*>(allocate(c * kI32));
        panels.qsa_positions      = static_cast<std::int32_t*>(allocate(3 * c * kI32));
        panels.rope_positions     = static_cast<std::int32_t*>(allocate(3 * c * kI32));
    }
    return panels;
}

std::size_t round_panel_bytes(std::uint32_t capacity, bool split) {
    std::size_t bytes = 0;
    static_cast<void>(allocate_round_panels(capacity, split, [&bytes](std::size_t n) -> void* {
        bytes += aligned(n);
        return nullptr;
    }));
    return bytes;
}

std::uint32_t checked_prefill_tokens(std::uint32_t tokens) {
    if (tokens <= static_cast<std::uint32_t>(ops::kMoeHelperPersistentMaxTokens) ||
        tokens > kHelperPrefillMaxTokens) {
        throw std::invalid_argument("expert helper prefill tokens must be in [49,4096]");
    }
    return tokens;
}

std::vector<ops::MoeExpertCodec> codec_map(const ExpertHostStore& store) {
    if (store.layers() != 48) {
        throw std::invalid_argument("expert helper needs all 48 expert layers");
    }
    std::vector<ops::MoeExpertCodec> result;
    result.reserve(48 * 512);
    for (std::int32_t l = 0; l < 48; ++l) {
        for (std::int32_t e = 0; e < 512; ++e) { result.push_back(store.codec(l, e)); }
    }
    return result;
}
} // namespace

struct ExpertHelper::Impl {
    HipDevice device;
    HipDeviceInfo initial;
    HipStream stream;
    void* const cuda_queue;
    HelperPipeline pipeline;
    // Columns of the split ring's packets; 0 when no round shape is pipelined.
    std::uint32_t split_tokens;
    ExpertHelperPlacement placement;
    ExpertSlotPlan primary;
    HipBuffer records, table, scales;
    DeviceArena cuda_storage;
    // Reverse destruction: graphs, mailbox registration/backing, then device banks/panels.
    ExpertMailbox mailbox;
    ExpertHelperCudaView cuda{};
    ExpertHelperMemory memory;
    std::unique_ptr<ExpertHelperExecution> execution;
    // Requests the active prefill round declared; its watchdog completes on the last of them.
    std::uint32_t prefill_requests = 0;

    Impl(const LoadedModel& model, const ExpertSlotPlan& fixed, std::string_view pci,
         std::int32_t lanes, std::int32_t round_width, std::uint32_t prefill_tokens,
         HelperPipeline round_pipeline, void* cuda_stream, std::size_t primary_flex_slots)
        : device(pci), initial(device.info()), cuda_queue(cuda_stream), pipeline(round_pipeline),
          split_tokens(ExpertHelper::split_capacity(round_pipeline, lanes, round_width)),
          placement(plan_expert_helper(codec_map(model.experts()), kExpertHelperCalibCounts,
                                       fixed.slots, initial.free_bytes)),
          // Placement never removes the protected F entries of either codec. Capping the
          // original two-pool plan by remaining counts therefore leaves its capacities intact;
          // re-splitting rounded record bytes would incorrectly discard slot-granularity slack.
          primary(fixed), records(placement.helper_bytes[0] + placement.helper_bytes[1]),
          table(48 * 512 * sizeof(std::uint64_t)), scales(48 * 512 * 3 * sizeof(float)),
          cuda_storage(ExpertHelper::cuda_device_bytes(
              ExpertHelper::round_capacity(lanes, round_width), split_tokens,
              checked_prefill_tokens(prefill_tokens))),
          mailbox(ExpertHelper::round_capacity(lanes, round_width), split_tokens, prefill_tokens) {
        const auto max_t    = ExpertHelper::round_capacity(lanes, round_width);
        const auto allocate = [this](std::size_t bytes) {
            return cuda_storage.alloc_bytes(bytes).data;
        };
        const bool split       = split_tokens != 0;
        cuda.rounds[0]         = allocate_round_panels(max_t, split, allocate);
        cuda.rounds[0].mailbox = mailbox.cuda_view(ExpertDecodeRing::Primary);
        if (split) {
            cuda.rounds[1]         = allocate_round_panels(split_tokens, true, allocate);
            cuda.rounds[1].mailbox = mailbox.cuda_view(ExpertDecodeRing::Split);
            cuda.round_ids         = static_cast<std::int32_t*>(
                cuda_storage.alloc_bytes(max_t * (kExpertMetadataBytes / 2)).data);
        }
        const auto eligibility =
            cuda_storage.alloc_bytes(placement.local_eligibility.size() * sizeof(std::uint32_t));
        cuda.local_eligibility = static_cast<const std::uint32_t*>(eligibility.data);
        const auto admission =
            cuda_storage.alloc_bytes(placement.admission_mask.size() * sizeof(std::uint32_t));
        cuda.admission_eligibility = static_cast<const std::uint32_t*>(admission.data);
        cuda.prefill_tokens        = prefill_tokens;
        cuda.prefill_codes         = static_cast<std::uint8_t*>(
            cuda_storage.alloc_bytes(prefill_tokens * (kExpertActivationBytes / 2)).data);
        cuda.prefill_scales = static_cast<float*>(
            cuda_storage.alloc_bytes(prefill_tokens * kExpertPrefillScaleBytes).data);
        cuda.prefill_ids = static_cast<std::int32_t*>(
            cuda_storage.alloc_bytes(prefill_tokens * kExpertPrefillPlaneBytes).data);
        cuda.prefill_weights = static_cast<float*>(
            cuda_storage.alloc_bytes(prefill_tokens * kExpertPrefillPlaneBytes).data);
        cuda.prefill_remote = static_cast<std::uint16_t*>(
            cuda_storage.alloc_bytes(prefill_tokens * kExpertPrefillResultBytes).data);
        for (std::uint32_t entry = 0; entry < kExpertPrefillRing; ++entry) {
            cuda.prefill_partial[entry] = static_cast<float*>(
                cuda_storage.alloc_bytes(prefill_tokens * kExpertPartialBytes).data);
            cuda.prefill_write_scale[entry] = static_cast<float*>(
                cuda_storage.alloc_bytes(std::size_t{prefill_tokens} * 4 * sizeof(float)).data);
        }
        CUDA_CHECK(cudaMemsetAsync(cuda_storage.base(), 0, cuda_storage.capacity(),
                                   static_cast<cudaStream_t>(cuda_stream)));
        CUDA_CHECK(cudaMemcpyAsync(eligibility.data, placement.local_eligibility.data(),
                                   placement.local_eligibility.size() * sizeof(std::uint32_t),
                                   cudaMemcpyHostToDevice, static_cast<cudaStream_t>(cuda_stream)));
        CUDA_CHECK(cudaMemcpyAsync(admission.data, placement.admission_mask.data(),
                                   placement.admission_mask.size() * sizeof(std::uint32_t),
                                   cudaMemcpyHostToDevice, static_cast<cudaStream_t>(cuda_stream)));
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(cuda_stream)));

        std::vector<ExpertHelperUpload> uploads;
        std::vector<std::uint64_t> addresses(48 * 512, 0);
        std::size_t offset = 0;
        const auto base    = reinterpret_cast<std::uintptr_t>(records.data());
        if (base % 256 != 0) {
            throw HipError("expert helper record allocation is not 256-byte aligned");
        }
        for (std::size_t i = 0; i < addresses.size(); ++i) {
            if (!placement.helper_owns(i)) { continue; }
            const auto l      = static_cast<std::int32_t>(i / 512),
                       e      = static_cast<std::int32_t>(i % 512);
            const auto record = model.experts().record(l, e);
            uploads.push_back({record, offset});
            addresses[i] =
                (base + offset) | static_cast<std::uint64_t>(model.experts().codec(l, e));
            offset += record.size();
        }
        if (offset != records.size() ||
            uploads.size() != static_cast<std::size_t>(placement.helper_counts[0]) +
                                  static_cast<std::size_t>(placement.helper_counts[1])) {
            throw HipError("expert helper record inventory mismatch");
        }
        const auto upload = upload_expert_helper_records(uploads, records, stream);
        std::vector<float> matrix_scales(48 * 512 * 3);
        std::array<ExpertHelperBank, 48> banks{};
        for (std::size_t l = 0; l < 48; ++l) {
            const auto& source = model.view().layers[l].experts;
            CUDA_CHECK(cudaMemcpy(matrix_scales.data() + l * 512 * 3, source.matrix_scales.data,
                                  512 * 3 * sizeof(float), cudaMemcpyDeviceToHost));
            banks[l] = {.records       = static_cast<const std::uint64_t*>(table.data()) + l * 512,
                        .matrix_scales = static_cast<const float*>(scales.data()) + l * 512 * 3,
                        .f3_books      = source.f3_books};
        }
        // Metadata is small, exact and kept alive through stream completion, including unwinds.
        std::vector<std::uint64_t> check_table(addresses.size());
        std::vector<float> check_scales(matrix_scales.size());
        try {
            hip_copy_to_device(table.data(), addresses.data(), table.size(), stream);
            hip_copy_to_device(scales.data(), matrix_scales.data(), scales.size(), stream);
            hip_copy_to_host(check_table.data(), table.data(), table.size(), stream);
            hip_copy_to_host(check_scales.data(), scales.data(), scales.size(), stream);
            stream.synchronize();
            if (check_table != addresses ||
                std::memcmp(check_scales.data(), matrix_scales.data(), scales.size()) != 0) {
                throw HipError("expert helper metadata upload mismatch");
            }
        } catch (...) {
            try {
                stream.synchronize();
            } catch (...) { std::terminate(); }
            throw;
        }
        qualify_expert_mailbox(mailbox, cuda_stream, stream);
        execution = std::make_unique<ExpertHelperExecution>(
            mailbox.hip_view(ExpertDecodeRing::Primary),
            split ? std::optional<ExpertMailboxView>(mailbox.hip_view(ExpertDecodeRing::Split))
                  : std::nullopt,
            mailbox.hip_prefill_view(), banks, lanes, round_width, pipeline, stream);
        const auto after = device.info();
        const auto used =
            initial.free_bytes > after.free_bytes ? initial.free_bytes - after.free_bytes : 0;
        const auto nonrecords = used > records.size() ? used - records.size() : 0;
        if (nonrecords > kHelperReserveBytes - 2 * kHelperUploadStagingBytes) {
            throw HipError("expert helper non-record allocations exceed 1 GiB reserve");
        }
        memory = {.free_at_start_bytes    = initial.free_bytes,
                  .reserve_bytes          = kHelperReserveBytes,
                  .record_bytes           = records.size(),
                  .nonrecord_device_bytes = nonrecords,
                  .prefill_device_bytes   = execution->prefill_device_bytes(),
                  .cuda_device_bytes      = cuda_storage.capacity(),
                  .mailbox_host_bytes     = mailbox.bytes(),
                  .record_counts          = placement.helper_counts};
        std::fprintf(
            stderr,
            "expert-helper pci=%s name=%s arch=%s HIP=%d free=%zu reserve=%zu used=%zu records=%zu "
            "nonrecord=%zu (prefill=%zu, of the %zu allowed) cuda=%zu mailbox=%zu "
            "decode-max=%u split-max=%u transport=decode:T1-%u:mapped,T%u-:DMA "
            "prefill:%u-token DMA ring "
            "upload=%.3fs checksum=ok nonce=ok\n",
            initial.pci.c_str(), initial.name.c_str(), initial.architecture.c_str(),
            initial.runtime_version, initial.free_bytes, kHelperReserveBytes, used, records.size(),
            nonrecords, memory.prefill_device_bytes,
            kHelperReserveBytes - 2 * kHelperUploadStagingBytes, memory.cuda_device_bytes,
            mailbox.bytes(), max_t, split_tokens, kExpertMailboxDmaTokens - 1,
            kExpertMailboxDmaTokens, prefill_tokens, upload.seconds);
        // P, H and T per codec (NVFP4/F3): counts, bytes and CALIB route share. P fills the fixed
        // slots; only the F3 records of T are admitted, into the flex slots.
        std::fprintf(
            stderr,
            "expert-helper tiers P=%d/%d (%zu/%zu B, %llu routes) H=%d/%d (%zu/%zu B, %llu) "
            "T=%d/%d (%zu/%zu B, %llu) of %llu routes; fixed-slots=%d/%d flex-slots-F3=%zu "
            "admit-F3=%d full-coverage=%d\n",
            placement.primary_counts[0], placement.primary_counts[1], placement.primary_bytes[0],
            placement.primary_bytes[1], static_cast<unsigned long long>(placement.primary_routes),
            placement.helper_counts[0], placement.helper_counts[1], placement.helper_bytes[0],
            placement.helper_bytes[1], static_cast<unsigned long long>(placement.helper_routes),
            placement.tail_counts[0], placement.tail_counts[1], placement.tail_bytes[0],
            placement.tail_bytes[1], static_cast<unsigned long long>(placement.tail_routes),
            static_cast<unsigned long long>(placement.total_routes), primary.slots[0],
            primary.slots[1], primary_flex_slots, placement.admission_count,
            placement.full_coverage);
        const auto toolchain = expert_helper_toolchain();
        std::fprintf(stderr,
                     "expert-helper HIP-clang=%.*s primary-flex-F3=%zu remaining-codecs=%d/%d\n",
                     static_cast<int>(toolchain.size()), toolchain.data(), primary_flex_slots,
                     placement.remaining_counts[0], placement.remaining_counts[1]);
        for (std::size_t l = 0; l < 48; ++l) {
            std::fprintf(
                stderr, "expert-helper layer=%zu counts=%d/%d codec-bytes=%zu/%zu\n", l,
                placement.layer_counts[l][0], placement.layer_counts[l][1],
                static_cast<std::size_t>(placement.layer_counts[l][0]) * ops::kMoeNvfp4RecordBytes,
                static_cast<std::size_t>(placement.layer_counts[l][1]) * ops::kMoeF3RecordBytes);
        }
    }
};

ExpertHelper::ExpertHelper(const LoadedModel& model, const ExpertSlotPlan& fixed_primary,
                           std::string_view pci, std::int32_t lanes, std::int32_t round_width,
                           std::uint32_t prefill_tokens, HelperPipeline pipeline, void* cuda_stream,
                           std::size_t primary_flex_slots)
    : impl_(std::make_unique<Impl>(model, fixed_primary, pci, lanes, round_width, prefill_tokens,
                                   pipeline, cuda_stream, primary_flex_slots)) {}

ExpertHelper::~ExpertHelper() {
    cancel_and_drain();
    // Keep banks, graph storage and both runtimes' panels together if a join failed. The
    // mailbox stops its watchdog before retention; no resources can outlive their backing.
    if (!impl_->mailbox.drained()) {
        std::fprintf(stderr, "expert helper retaining unjoined resources %p until process exit\n",
                     static_cast<void*>(impl_.release()));
    }
}

std::uint32_t ExpertHelper::round_capacity(std::int32_t lanes, std::int32_t round_width) {
    if (lanes < 1 || lanes > kMaxLanes || round_width < 1 || round_width > kDflashWidth) {
        throw std::invalid_argument("expert helper lanes must be in [1,12] and round width in "
                                    "[1,8]");
    }
    return static_cast<std::uint32_t>(lanes * round_width);
}

std::uint32_t ExpertHelper::split_capacity(HelperPipeline pipeline, std::int32_t lanes,
                                           std::int32_t round_width) {
    static_cast<void>(round_capacity(lanes, round_width));
    std::uint32_t widest = 0;
    for (std::int32_t width = 1; width <= round_width; ++width) {
        for (std::int32_t rows = 1; rows <= lanes; ++rows) {
            if (helper_round_pipelined(pipeline, rows, width)) {
                widest = std::max(widest, static_cast<std::uint32_t>(
                                              (rows - helper_first_half_rows(rows)) * width));
            }
        }
    }
    return widest;
}

std::size_t ExpertHelper::cuda_device_bytes(std::uint32_t max_tokens, std::uint32_t split_tokens,
                                            std::uint32_t prefill_tokens) {
    if (max_tokens == 0 || max_tokens > kExpertMailboxMaxTokens ||
        split_tokens > kExpertMailboxMaxTokens) {
        throw std::invalid_argument("expert helper CUDA capacities must be in [1,96] and [0,96]");
    }
    const std::size_t prefill = checked_prefill_tokens(prefill_tokens);
    const bool split          = split_tokens != 0;
    return round_panel_bytes(max_tokens, split) +
           (split ? round_panel_bytes(split_tokens, true) +
                        aligned(std::size_t{max_tokens} * (kExpertMetadataBytes / 2))
                  : 0) +
           2 * aligned(48 * 16 * sizeof(std::uint32_t)) +
           aligned(prefill * (kExpertActivationBytes / 2)) +
           aligned(prefill * kExpertPrefillScaleBytes) +
           2 * aligned(prefill * kExpertPrefillPlaneBytes) +
           aligned(prefill * kExpertPrefillResultBytes) +
           kExpertPrefillRing *
               (aligned(prefill * kExpertPartialBytes) + aligned(prefill * 4 * sizeof(float)));
}

const ExpertSlotPlan& ExpertHelper::primary_plan() const noexcept { return impl_->primary; }

const ExpertHelperPlacement& ExpertHelper::placement() const noexcept { return impl_->placement; }

ExpertHelperCudaView ExpertHelper::cuda_view() const noexcept { return impl_->cuda; }

ExpertHelperMemory ExpertHelper::memory() const noexcept { return impl_->memory; }

HelperRoundSplit ExpertHelper::round_split(std::int32_t rows, std::int32_t width) const noexcept {
    return helper_round_pipelined(impl_->pipeline, rows, width) ? HelperRoundSplit::Halves
                                                                : HelperRoundSplit::Whole;
}

std::uint64_t ExpertHelper::begin_round(std::int32_t rows, std::int32_t width,
                                        HelperRoundSplit split) {
    if (rows < 1 || width < 1 ||
        (split == HelperRoundSplit::Halves &&
         round_split(rows, width) != HelperRoundSplit::Halves)) {
        throw std::invalid_argument("expert helper round shape or split outside the policy");
    }
    const auto tokens = static_cast<std::uint32_t>(rows * width);
    const auto first  = split == HelperRoundSplit::Halves
                            ? static_cast<std::uint32_t>(helper_first_half_rows(rows) * width)
                            : 0U;
    impl_->device.bind();
    const auto sequence = impl_->mailbox.begin(tokens, first, impl_->cuda_queue, impl_->stream);
    try {
        impl_->execution->launch(tokens, first);
    } catch (...) {
        cancel_and_drain();
        throw;
    }
    return sequence;
}

void ExpertHelper::finish_round() {
    try {
        impl_->device.bind();
        impl_->mailbox.finish();
        // The stream is already joined; retire the execution's pending event for the next round.
        impl_->execution->join();
        impl_->prefill_requests = 0;
    } catch (...) {
        cancel_and_drain();
        throw;
    }
}

std::uint64_t ExpertHelper::begin_prefill_round(std::uint32_t requests) {
    impl_->device.bind();
    const auto sequence = impl_->mailbox.begin_prefill(requests, impl_->cuda_queue, impl_->stream);
    impl_->prefill_requests = requests;
    return sequence;
}

void ExpertHelper::submit_prefill(const ExpertPrefillShape& shape, const void* activations,
                                  const void* scales, const void* ids, const void* weights) {
    if (shape.request >= impl_->prefill_requests) {
        throw std::logic_error("expert helper prefill request exceeds the round's declared count");
    }
    impl_->device.bind();
    expert_mailbox_cuda_prefill_publish(impl_->mailbox.cuda_prefill_view(), shape, activations,
                                        scales, ids, weights, impl_->cuda_queue);
    // The helper's kernels may start waiting only for work already enqueued ahead of them on the
    // CUDA stream, so the round can never wait on a publication the host has yet to enqueue.
    impl_->execution->launch_prefill(shape);
}

void ExpertHelper::collect_prefill(const ExpertPrefillShape& shape, void* result) {
    if (shape.request >= impl_->prefill_requests) {
        throw std::logic_error("expert helper prefill request exceeds the round's declared count");
    }
    expert_mailbox_cuda_prefill_acquire(impl_->mailbox.cuda_prefill_view(), shape, result,
                                        impl_->cuda_queue);
}

void ExpertHelper::seal_prefill_round() {
    impl_->device.bind();
    impl_->execution->seal_prefill_round();
}

void ExpertHelper::check_failure() const {
    const auto error = impl_->mailbox.failure();
    if (error.code != ExpertWireError::None) {
        throw HipError("expert helper poisoned sequence=" + std::to_string(error.sequence) +
                       " layer=" + std::to_string(error.layer) +
                       " side=" + std::to_string(static_cast<unsigned>(error.side)) +
                       " code=" + std::to_string(static_cast<unsigned>(error.code)));
    }
}

void ExpertHelper::cancel_round() noexcept { impl_->mailbox.cancel(); }

void ExpertHelper::cancel_and_drain() noexcept {
    impl_->prefill_requests = 0;
    impl_->mailbox.cancel_and_drain();
    if (impl_->mailbox.drained()) { impl_->execution->retire_joined_round(); }
}
} // namespace ninfer::targets::qwen3_8_flash_next
