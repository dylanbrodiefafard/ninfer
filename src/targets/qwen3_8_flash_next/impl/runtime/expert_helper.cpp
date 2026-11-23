#include "runtime/expert_helper.h"

#include "config.h"
#include "core/arena.h"
#include "core/device.h"
#include "load/binder.h"
#include "ninfer/ops/moe_helper_contract.h"
#include "runtime/expert_helper_device.h"
#include "runtime/expert_helper_profile.h"
#include "runtime/expert_helper_upload.h"
#include "runtime/expert_residency.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <optional>
#include <thread>
#include <vector>

namespace ninfer::targets::qwen3_8_flash_next {
namespace {
std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// Measure live VRAM use after graph setup and mapped prefill-response warm-up, before placing
// the expert records. At C8 on the R9700, free VRAM was unchanged after the first 22K-token
// prefill. Leave 32 MiB besides upload staging for later checksum/event state, optional mirror
// registration, allocator rounding and runtime growth.
constexpr std::size_t kHelperHeadroomBytes      = std::size_t{32} << 20;
constexpr std::size_t kHelperUploadReserveBytes = 2 * kHelperUploadStagingBytes;

// Each mirror readback has its own deadline, as long as the mailbox's decode-round deadline
// (ExpertMailbox::begin). Discarding a reservation does not change that deadline.
constexpr std::chrono::seconds kMirrorReadbackDeadline{30};
// Sleep between completion queries of a waiting readback.
constexpr std::chrono::microseconds kMirrorReadbackPoll{100};

// I32 entries of a pipelined half's per-row inputs (lanes, valid columns, PLE snapshot slots).
constexpr std::size_t kHalfRowEntries = kMaxLanes;

// One ring's ExpertRoundPanels for `capacity` packet columns, in allocation order; `split` adds
// the pipelined halves' write scales and round inputs. Only the primary ring owns a local
// partial, large enough for the whole round. Each allocation is 256-byte aligned.
template <class Allocate>
ExpertRoundPanels allocate_round_panels(std::uint32_t capacity, ExpertDecodeRing ring, bool split,
                                        Allocate&& allocate) {
    const std::size_t c = capacity;
    ExpertRoundPanels panels{};
    panels.routed_local =
        static_cast<std::uint32_t*>(allocate(ops::kMoeExpertMaskWords * sizeof(std::uint32_t)));
    if (ring == ExpertDecodeRing::Primary) {
        panels.local_partial = static_cast<float*>(allocate(c * kExpertPartialBytes));
    }
    panels.remote_partial =
        static_cast<ExpertDecodeResult*>(allocate(c * kExpertDecodeResultBytes));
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

std::size_t round_panel_bytes(std::uint32_t capacity, ExpertDecodeRing ring, bool split) {
    std::size_t bytes = 0;
    static_cast<void>(
        allocate_round_panels(capacity, ring, split, [&bytes](std::size_t n) -> void* {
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

std::vector<ops::MoeExpertCodec> codec_map(const ExpertRecordSource& records) {
    if (records.layers() != 48) {
        throw std::invalid_argument("expert helper needs all 48 expert layers");
    }
    return {records.codecs().begin(), records.codecs().end()};
}
} // namespace

struct ExpertHelper::Impl {
    HipDevice device;
    HipDeviceInfo initial;
    HipStream stream, prefill_response_stream;
    void* const cuda_queue;
    HelperPipeline pipeline;
    // Columns of the split ring's packets; 0 when no round shape is pipelined.
    std::uint32_t split_tokens;
    ExpertHelperPlacement placement;
    ExpertSlotPlan primary;
    std::optional<HipBuffer> records, table, scales;
    const std::int32_t lanes, round_width;
    DeviceArena cuda_storage;
    // Reverse destruction: graphs, mailbox registration/backing, then device banks/panels.
    ExpertMailbox mailbox;
    ExpertHelperCudaView cuda{};
    ExpertHelperMemory memory;
    std::size_t prepared_bytes = 0;
    std::unique_ptr<ExpertHelperExecution> execution;
    // Requests the active prefill round declared; its watchdog completes on the last of them.
    std::uint32_t prefill_requests = 0;

    // Position of each helper-owned record in the bank: its ordinal in layer-major order and its
    // byte offset; ordinal -1 for every record the helper does not own. Records arrive from the
    // loader in file order, so the bank layout is fixed here, before any record is read.
    struct BankSlot {
        std::int64_t ordinal = -1;
        std::size_t offset   = 0;
    };

    // Host staging for one mirror readback at a time. A draining readback has no CUDA
    // reservation but still owns the staging, the event and its original deadline. The copy
    // stream is destroyed before the registration and the buffer; ExpertResidency is destroyed
    // before the helper and drains the CUDA consumer of the bytes.
    struct MirrorStaging {
        enum class State : std::uint8_t { Idle, Pending, Draining };
        PinnedHostBuffer bytes{ops::kMoeF3RecordBytes};
        HipHostRegistration registration{bytes.data(), bytes.size()};
        HipEvent done;
        HipStream copy_stream;
        std::chrono::steady_clock::time_point deadline{};
        State state = State::Idle;
    };

    std::vector<BankSlot> bank_slots;
    std::unique_ptr<ExpertHelperUploader> uploader;
    std::unique_ptr<MirrorStaging> mirror_staging;
    bool records_uploaded = false;
    // A mirror readback failed or passed its deadline: the helper is poisoned for good.
    bool mirror_failed = false;

    // Poll the event before checking time: prefill may have delayed the poll, not the copy.
    // A failed query or a still-pending copy at expiry poisons the helper.
    [[nodiscard]] bool mirror_readback_finished() {
        MirrorStaging& staging = *mirror_staging;
        if (staging.state == MirrorStaging::State::Idle) { return true; }
        bool finished = false;
        try {
            finished = staging.done.ready();
        } catch (...) {
            mirror_failed = true;
            throw;
        }
        if (finished) {
            staging.state = MirrorStaging::State::Idle;
            return true;
        }
        if (std::chrono::steady_clock::now() >= staging.deadline) {
            mirror_failed = true;
            throw HipError("expert helper mirror readback exceeded its " +
                           std::to_string(kMirrorReadbackDeadline.count()) + " s deadline");
        }
        return false;
    }

    [[nodiscard]] bool finish_mirror_readback(MirrorReadback mode) {
        if (mirror_failed) { throw HipError("expert helper poisoned by a mirror readback"); }
        while (!mirror_readback_finished()) {
            if (mode == MirrorReadback::Poll) { return false; }
            std::this_thread::sleep_for(kMirrorReadbackPoll);
        }
        return true;
    }

    // Teardown: whether no readback can still write the staging or read the bank, waiting at
    // most until the pending one's deadline. Never throws.
    [[nodiscard]] bool mirror_staging_settled() noexcept {
        if (!mirror_staging) { return true; }
        try {
            return finish_mirror_readback(MirrorReadback::Wait);
        } catch (...) { return false; }
    }

    void require_records() const {
        if (!records_uploaded) {
            throw std::logic_error("expert helper round before its records were uploaded");
        }
    }

    Impl(const LoadedModel& model, std::string_view pci, std::int32_t lane_count,
         std::int32_t width, std::uint32_t prefill_tokens, HelperPipeline round_pipeline,
         void* cuda_stream)
        : device(pci), initial(device.info()), cuda_queue(cuda_stream), pipeline(round_pipeline),
          split_tokens(ExpertHelper::split_capacity(round_pipeline, lane_count, width)),
          lanes(lane_count), round_width(width),
          cuda_storage(ExpertHelper::cuda_device_bytes(
              ExpertHelper::round_capacity(lanes, round_width), split_tokens,
              checked_prefill_tokens(prefill_tokens))),
          mailbox(ExpertHelper::round_capacity(lanes, round_width), split_tokens, prefill_tokens) {
        const auto max_t    = ExpertHelper::round_capacity(lanes, round_width);
        const auto allocate = [this](std::size_t bytes) {
            return cuda_storage.alloc_bytes(bytes).data;
        };
        const bool split = split_tokens != 0;
        cuda.rounds[0]   = allocate_round_panels(max_t, ExpertDecodeRing::Primary, split, allocate);
        cuda.rounds[0].mailbox = mailbox.cuda_view(ExpertDecodeRing::Primary);
        if (split) {
            cuda.rounds[1] =
                allocate_round_panels(split_tokens, ExpertDecodeRing::Split, true, allocate);
            cuda.rounds[1].mailbox = mailbox.cuda_view(ExpertDecodeRing::Split);
            cuda.round_ids =
                static_cast<std::int32_t*>(allocate(max_t * (kExpertMetadataBytes / 2)));
            cuda.round_weights = static_cast<float*>(allocate(max_t * (kExpertMetadataBytes / 2)));
            cuda.round_shared_scale = static_cast<float*>(allocate(max_t * sizeof(float)));
        }
        const auto eligibility =
            cuda_storage.alloc_bytes(kLayers * ops::kMoeExpertMaskWords * sizeof(std::uint32_t));
        cuda.local_eligibility = static_cast<const std::uint32_t*>(eligibility.data);
        const auto admission =
            cuda_storage.alloc_bytes(kLayers * ops::kMoeExpertMaskWords * sizeof(std::uint32_t));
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
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(cuda_stream)));
        qualify_expert_mailbox(mailbox, cuda_queue, stream);

        // Graphs capture the stable address and scale tables, not their contents. They cannot
        // execute until the bank's records and metadata are uploaded.
        constexpr std::size_t entries = kLayers * 512;
        table.emplace(entries * sizeof(std::uint64_t));
        scales.emplace(entries * 3 * sizeof(float));
        std::array<ExpertHelperBank, kLayers> banks{};
        for (std::size_t l = 0; l < banks.size(); ++l) {
            banks[l] = {.records       = static_cast<const std::uint64_t*>(table->data()) + l * 512,
                        .matrix_scales = static_cast<const float*>(scales->data()) + l * 512 * 3,
                        .f3_books      = model.view().layers[l].experts.f3_books};
        }
        execution = std::make_unique<ExpertHelperExecution>(
            mailbox.hip_view(ExpertDecodeRing::Primary),
            split ? std::optional<ExpertMailboxView>(mailbox.hip_view(ExpertDecodeRing::Split))
                  : std::nullopt,
            mailbox.hip_prefill_view(), banks, lanes, round_width, pipeline, stream,
            prefill_response_stream);
        prepared_bytes       = used_helper_bytes();
        memory.reserve_bytes = prepared_bytes + kHelperHeadroomBytes + kHelperUploadReserveBytes;
    }

    [[nodiscard]] std::size_t used_helper_bytes() const {
        const auto free = device.info().free_bytes;
        return initial.free_bytes > free ? initial.free_bytes - free : 0;
    }

    [[nodiscard]] ExpertHelperPlacement plan(const LoadedModel& model,
                                             const ExpertSlotPlan& fixed) const {
        return plan_expert_helper(codec_map(model.expert_records()), kExpertHelperCalibCounts,
                                  fixed.slots, initial.free_bytes, memory.reserve_bytes);
    }

    void place(const LoadedModel& model, const ExpertSlotPlan& fixed,
               std::size_t primary_flex_slots) {
        if (records) { throw std::logic_error("expert helper placement is already set"); }
        const auto max_t          = ExpertHelper::round_capacity(lanes, round_width);
        const auto prefill_tokens = cuda.prefill_tokens;
        const auto cuda_stream    = static_cast<cudaStream_t>(cuda_queue);
        const auto codecs         = codec_map(model.expert_records());
        placement                 = plan(model, fixed);
        primary                   = fixed;
        records.emplace(placement.helper_bytes[0] + placement.helper_bytes[1]);
        CUDA_CHECK(cudaMemcpyAsync(const_cast<std::uint32_t*>(cuda.local_eligibility),
                                   placement.local_eligibility.data(),
                                   placement.local_eligibility.size() * sizeof(std::uint32_t),
                                   cudaMemcpyHostToDevice, cuda_stream));
        CUDA_CHECK(cudaMemcpyAsync(const_cast<std::uint32_t*>(cuda.admission_eligibility),
                                   placement.admission_mask.data(),
                                   placement.admission_mask.size() * sizeof(std::uint32_t),
                                   cudaMemcpyHostToDevice, cuda_stream));
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream));

        std::vector<std::uint64_t> addresses(codecs.size(), 0);
        bank_slots.resize(addresses.size());
        std::size_t offset = 0;
        std::int64_t owned = 0;
        const auto base    = reinterpret_cast<std::uintptr_t>(records->data());
        if (base % 256 != 0) {
            throw HipError("expert helper record allocation is not 256-byte aligned");
        }
        for (std::size_t i = 0; i < addresses.size(); ++i) {
            if (!placement.helper_owns(i)) { continue; }
            bank_slots[i] = {owned++, offset};
            addresses[i]  = (base + offset) | static_cast<std::uint64_t>(codecs[i]);
            offset += static_cast<std::size_t>(ops::moe_expert_record_bytes(codecs[i]));
        }
        if (offset != records->size() ||
            static_cast<std::size_t>(owned) !=
                static_cast<std::size_t>(placement.helper_counts[0]) +
                    static_cast<std::size_t>(placement.helper_counts[1])) {
            throw HipError("expert helper record inventory mismatch");
        }
        uploader = std::make_unique<ExpertHelperUploader>(*records, stream,
                                                          static_cast<std::size_t>(owned));
        std::vector<float> matrix_scales(48 * 512 * 3);
        for (std::size_t l = 0; l < kLayers; ++l) {
            const auto& source = model.view().layers[l].experts;
            CUDA_CHECK(cudaMemcpy(matrix_scales.data() + l * 512 * 3, source.matrix_scales.data,
                                  512 * 3 * sizeof(float), cudaMemcpyDeviceToHost));
        }
        // Metadata is small, exact and kept alive through stream completion, including unwinds.
        std::vector<std::uint64_t> check_table(addresses.size());
        std::vector<float> check_scales(matrix_scales.size());
        try {
            hip_copy_to_device(table->data(), addresses.data(), table->size(), stream);
            hip_copy_to_device(scales->data(), matrix_scales.data(), scales->size(), stream);
            hip_copy_to_host(check_table.data(), table->data(), table->size(), stream);
            hip_copy_to_host(check_scales.data(), scales->data(), scales->size(), stream);
            stream.synchronize();
            if (check_table != addresses ||
                std::memcmp(check_scales.data(), matrix_scales.data(), scales->size()) != 0) {
                throw HipError("expert helper metadata upload mismatch");
            }
        } catch (...) {
            try {
                stream.synchronize();
            } catch (...) { std::terminate(); }
            throw;
        }
        if (primary_flex_slots != 0 && placement.mirror_count != 0) {
            mirror_staging = std::make_unique<MirrorStaging>();
        }
        const auto used       = used_helper_bytes();
        const auto nonrecords = used > records->size() ? used - records->size() : 0;
        const auto allowed    = memory.reserve_bytes - kHelperUploadReserveBytes;
        if (nonrecords > allowed) {
            throw HipError("expert helper non-record allocations exceed reserve: " +
                           std::to_string(nonrecords) + " bytes used, " + std::to_string(allowed) +
                           " bytes allowed before upload staging");
        }
        memory = {.free_at_start_bytes    = initial.free_bytes,
                  .reserve_bytes          = memory.reserve_bytes,
                  .record_bytes           = records->size(),
                  .nonrecord_device_bytes = nonrecords,
                  .prefill_device_bytes   = execution->prefill_device_bytes(),
                  .cuda_device_bytes      = cuda_storage.capacity(),
                  .mailbox_host_bytes     = mailbox.bytes(),
                  .record_counts          = placement.helper_counts};
        std::fprintf(
            stderr,
            "expert-helper pci=%s name=%s arch=%s HIP=%d free=%zu reserve=%zu used=%zu records=%zu "
            "nonrecord=%zu (prefill=%zu, of the %zu allowed) cuda=%zu mailbox=%zu "
            "prebank=%zu decode-max=%u split-max=%u transport=decode:T1-%u:mapped,T%u-:DMA "
            "response=BF16 prefill:%u-token DMA ring nonce=ok\n",
            initial.pci.c_str(), initial.name.c_str(), initial.architecture.c_str(),
            initial.runtime_version, initial.free_bytes, memory.reserve_bytes, used,
            records->size(), nonrecords, memory.prefill_device_bytes, allowed,
            memory.cuda_device_bytes, mailbox.bytes(), prepared_bytes, max_t, split_tokens,
            kExpertMailboxDmaTokens - 1, kExpertMailboxDmaTokens, prefill_tokens);
        // P, H and T per codec (NVFP4/F3): counts, bytes and CALIB route share. P fills the fixed
        // slots; the F3 records of T are admitted into the flex slots, and the F3 records of H
        // (the mirror domain) can compete with the tail for cache-held flex slots.
        std::fprintf(
            stderr,
            "expert-helper tiers P=%d/%d (%zu/%zu B, %llu routes) H=%d/%d (%zu/%zu B, %llu) "
            "T=%d/%d (%zu/%zu B, %llu) of %llu routes; fixed-slots=%d/%d flex-slots-F3=%zu "
            "admit-F3=%d mirror-domain-F3=%d full-coverage=%d\n",
            placement.primary_counts[0], placement.primary_counts[1], placement.primary_bytes[0],
            placement.primary_bytes[1], static_cast<unsigned long long>(placement.primary_routes),
            placement.helper_counts[0], placement.helper_counts[1], placement.helper_bytes[0],
            placement.helper_bytes[1], static_cast<unsigned long long>(placement.helper_routes),
            placement.tail_counts[0], placement.tail_counts[1], placement.tail_bytes[0],
            placement.tail_bytes[1], static_cast<unsigned long long>(placement.tail_routes),
            static_cast<unsigned long long>(placement.total_routes), primary.slots[0],
            primary.slots[1], primary_flex_slots, placement.admission_count, placement.mirror_count,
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

ExpertHelper::ExpertHelper(const LoadedModel& model, std::string_view pci, std::int32_t lanes,
                           std::int32_t round_width, std::uint32_t prefill_tokens,
                           HelperPipeline pipeline, void* cuda_stream)
    : impl_(std::make_unique<Impl>(model, pci, lanes, round_width, prefill_tokens, pipeline,
                                   cuda_stream)) {}

ExpertHelperPlacement ExpertHelper::plan(const LoadedModel& model,
                                         const ExpertSlotPlan& fixed_primary) const {
    return impl_->plan(model, fixed_primary);
}

void ExpertHelper::place(const LoadedModel& model, const ExpertSlotPlan& fixed_primary,
                         std::size_t primary_flex_slots) {
    impl_->place(model, fixed_primary, primary_flex_slots);
}

ExpertHelper::~ExpertHelper() {
    cancel_and_drain();
    // Keep banks, graph storage, mirror staging and both runtimes' panels together if a join or
    // a mirror readback failed. The mailbox stops its watchdog before retention; no resources
    // can outlive their backing.
    const bool staging_settled = impl_->mirror_staging_settled();
    if (!impl_->mailbox.drained() || !staging_settled) {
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
    return round_panel_bytes(max_tokens, ExpertDecodeRing::Primary, split) +
           (split ? round_panel_bytes(split_tokens, ExpertDecodeRing::Split, true) +
                        2 * aligned(std::size_t{max_tokens} * (kExpertMetadataBytes / 2)) +
                        aligned(std::size_t{max_tokens} * sizeof(float))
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

void ExpertHelper::upload_record(std::int32_t index, std::span<const std::byte> bytes) {
    const auto at = static_cast<std::size_t>(index);
    if (index < 0 || at >= impl_->bank_slots.size() || impl_->bank_slots[at].ordinal < 0 ||
        impl_->records_uploaded) {
        throw std::logic_error("expert helper upload of a record the helper does not own");
    }
    const Impl::BankSlot& slot = impl_->bank_slots[at];
    // The loader's worker threads each bind the helper device before their first HIP call.
    impl_->device.bind();
    impl_->uploader->add(static_cast<std::size_t>(slot.ordinal), bytes, slot.offset);
}

void ExpertHelper::finish_upload() {
    if (impl_->records_uploaded) { throw std::logic_error("expert helper records uploaded twice"); }
    impl_->device.bind();
    const ExpertHelperUploadStats upload = impl_->uploader->finish();
    impl_->uploader.reset();
    impl_->records_uploaded = true;
    std::fprintf(
        stderr, "expert-helper upload records=%zu bytes=%zu record-pass-seconds=%.3f checksum=ok\n",
        upload.records, upload.bytes, upload.elapsed_seconds);
}

bool ExpertHelper::begin_mirror_readback(std::int32_t index) {
    impl_->require_records();
    const auto code = static_cast<std::size_t>(index);
    if (index < 0 || code >= impl_->bank_slots.size() || !impl_->mirror_staging ||
        (impl_->placement.mirror_mask[code / 32] >> (code % 32) & 1U) == 0) {
        throw std::logic_error("mirror readback needs an F3 record in the helper bank");
    }
    if (impl_->mirror_failed) { throw HipError("expert helper poisoned by a mirror readback"); }
    auto& staging = *impl_->mirror_staging;
    if (staging.state == Impl::MirrorStaging::State::Pending) {
        throw std::logic_error("expert helper mirror readback has not been retired");
    }
    if (!settle_mirror_drain(MirrorReadback::Poll)) { return false; }
    const auto* source =
        static_cast<const std::byte*>(impl_->records->data()) + impl_->bank_slots[code].offset;
    staging.deadline = std::chrono::steady_clock::now() + kMirrorReadbackDeadline;
    try {
        hip_copy_to_host(staging.bytes.data(), source, staging.bytes.size(), staging.copy_stream);
        staging.done.record(staging.copy_stream);
    } catch (...) {
        impl_->mirror_failed = true;
        throw;
    }
    staging.state = Impl::MirrorStaging::State::Pending;
    return true;
}

const void* ExpertHelper::mirror_readback(MirrorReadback mode) {
    if (!impl_->mirror_staging ||
        impl_->mirror_staging->state != Impl::MirrorStaging::State::Pending) {
        throw std::logic_error("no active expert helper mirror readback");
    }
    return impl_->finish_mirror_readback(mode) ? impl_->mirror_staging->bytes.data() : nullptr;
}

void ExpertHelper::abandon_mirror_readback() noexcept {
    auto& staging = *impl_->mirror_staging;
    if (staging.state == Impl::MirrorStaging::State::Pending) {
        staging.state = Impl::MirrorStaging::State::Draining;
    }
}

bool ExpertHelper::settle_mirror_drain(MirrorReadback mode) {
    return !impl_->mirror_staging ||
           impl_->mirror_staging->state != Impl::MirrorStaging::State::Draining ||
           impl_->finish_mirror_readback(mode);
}

std::uint64_t ExpertHelper::begin_round(std::int32_t rows, std::int32_t width,
                                        HelperRoundSplit split) {
    impl_->require_records();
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
    impl_->require_records();
    impl_->device.bind();
    const auto sequence = impl_->mailbox.begin_prefill(requests, impl_->cuda_queue, impl_->stream,
                                                       impl_->prefill_response_stream);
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
    if (impl_->mirror_failed) { throw HipError("expert helper poisoned by a mirror readback"); }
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
    if (impl_->execution && impl_->mailbox.drained()) { impl_->execution->retire_joined_round(); }
}
} // namespace ninfer::targets::qwen3_8_flash_next
