#include "runtime/expert_offload/expert_helper.h"

#include "core/arena.h"
#include "core/device.h"
#include "ninfer/ops/moe_helper_contract.h"
#include "ninfer/ops/moe_route.h"
#include "runtime/expert_offload/expert_helper_device.h"
#include "runtime/expert_offload/expert_helper_upload.h"
#include "runtime/expert_offload/expert_model.h"
#include "runtime/expert_offload/expert_residency.h"
#include "runtime/expert_offload/round_geometry.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::runtime::expert_offload {
namespace {
std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

bool prefill_work_header(const ExpertWireHeader& header, std::uint64_t ticket,
                         const ExpertPrefillShape& shape) {
    return header.sequence == ticket && header.status == ExpertWireStatus::Work &&
           header.version == kExpertWireVersion && header.layer == shape.layer &&
           header.tokens == shape.tokens && header.compact_tokens == shape.tokens;
}

// One capture entry per ticket in a span. Keep the snapshot separate from the reusable wire
// slots; only the CUDA acquire writes it, and the host consumes it after the existing join.
struct PrefillTraceRing {
    using Headers = ExpertPrefillCapture::Headers;

    std::vector<PrefillDmaTrace>& sink;
    std::vector<PrefillDmaTrace> packets;
    std::size_t ids_per_packet;
    PinnedHostBuffer storage;
    std::byte* device_alias = nullptr;
    std::size_t submitted   = 0;

    PrefillTraceRing(std::vector<PrefillDmaTrace>& output, const ExpertPrefillView& view)
        : sink(output), packets(view.geometry.layers),
          ids_per_packet(std::size_t{view.capacity} * view.geometry.routes),
          storage(packets.size() * (sizeof(Headers) + ids_per_packet * sizeof(std::int32_t)),
                  alignof(Headers)) {
        void* alias       = nullptr;
        const auto status = cudaHostGetDevicePointer(&alias, storage.data(), 0);
        if (status != cudaSuccess) {
            throw HipError(std::string("expert prefill trace CUDA alias: ") +
                           cudaGetErrorString(status));
        }
        device_alias    = static_cast<std::byte*>(alias);
        const auto host = entry(static_cast<std::byte*>(storage.data()), 0);
        std::uninitialized_value_construct_n(host.headers, packets.size());
        std::uninitialized_default_construct_n(host.ids, packets.size() * ids_per_packet);
    }

    [[nodiscard]] ExpertPrefillCapture entry(std::byte* base, std::size_t request) const noexcept {
        return {.headers = reinterpret_cast<Headers*>(base + request * sizeof(Headers)),
                .ids     = reinterpret_cast<std::int32_t*>(base + packets.size() * sizeof(Headers) +
                                                           request * ids_per_packet *
                                                               sizeof(std::int32_t))};
    }

    void append_settled(std::uint32_t requests, std::uint32_t routes) {
        if (submitted != requests) { throw std::logic_error("incomplete expert prefill trace"); }
        for (std::size_t i = 0; i < submitted; ++i) {
            auto& packet        = packets[i];
            const auto snapshot = entry(static_cast<std::byte*>(storage.data()), i);
            const auto ticket   = expert_prefill_ticket(packet.round, packet.shape.request);
            if (!prefill_work_header(snapshot.headers->request, ticket, packet.shape) ||
                !prefill_work_header(snapshot.headers->response, ticket, packet.shape)) {
                throw HipError("expert prefill trace did not capture the expected Work ticket");
            }
            const std::span<const std::int32_t> ids(snapshot.ids,
                                                    std::size_t{packet.shape.tokens} * routes);
            auto& records = packet.executed_records;
            std::ranges::copy_if(ids, std::back_inserter(records),
                                 [](std::int32_t id) { return id >= 0; });
            std::ranges::sort(records);
            const auto duplicates = std::ranges::unique(records);
            records.erase(duplicates.begin(), duplicates.end());
            sink.push_back(std::move(packet));
        }
    }
};

// A helper banks records of every layer of its family: the view must describe all of them.
void check_model(const ExpertOffloadModel& model) {
    if (const auto* moe = std::get_if<MoeExpertRecords>(&model.records)) {
        if (moe->layers.size() != static_cast<std::size_t>(kMoeOffloadLayers) ||
            moe->codecs.size() != expert_record_count(model)) {
            throw std::invalid_argument("expert helper needs the records of all 48 expert layers");
        }
        return;
    }
    const auto& iq    = std::get<IqExpertRecords>(model.records);
    const auto layers = iq.layers.size();
    if (layers == 0 || layers > kExpertMailboxMaxLayers ||
        (!iq.ends.empty() && iq.ends.size() != layers) ||
        (!iq.row_pairs.empty() && iq.row_pairs.size() != expert_record_count(model))) {
        throw std::invalid_argument(
            "expert helper needs 1 to 48 IQ expert layers with matching prefixes");
    }
    for (std::size_t layer = 0; layer < layers; ++layer) {
        if (iq.width(layer) < ops::kIqMinExpertsPerLayer ||
            iq.width(layer) > ops::kIqExpertsPerLayer) {
            throw std::invalid_argument("expert helper: invalid IQ expert layer width");
        }
    }
}

// Upload parts of every record of the model (each record has the same number of parts).
std::size_t record_parts(const ExpertOffloadModel& model) {
    return expert_record_parts(model, 0).parts;
}

// The reserve for the helper's non-record device memory is the use measured after graph setup,
// kernel warm-up and the mapped prefill-response warm-up (Impl::measured_use_bytes), plus the
// upload checksums of the largest possible bank (every part of every record), plus 32 MiB of
// headroom for allocator rounding and what no startup step exercises. The upload source (the
// record pass's read slots, which ExpertHelperSet registers before place() measures) and the
// mirror staging are pinned host memory. A mixed IQ helper adds kGraphRebuildReserveBytes.
// The first service rounds report any further device use (Impl::report_service_memory).
constexpr std::size_t kHelperHeadroomBytes = std::size_t{32} << 20;
// The bank is one allocation of at most the device's total VRAM less this many bytes. On the R9700
// (34,208,743,424 bytes, ROCm 7.1) one hipMalloc above about total - 700 MB fails although that
// much is free: the largest that succeeded varied between runs from 33.48 to 33.52 GB, and 33.55 GB
// failed with 340 MB more free. A fixed bound keeps the placement a function of the device and the
// reserve alone, so a restart reproduces it.
constexpr std::size_t kBankUnallocatableBytes = std::size_t{768} << 20;
// One probe registration of host memory; the RAM pool's registration is charged per started unit
// of this size, plus one unit per pinned chunk for each registration's fixed cost.
constexpr std::size_t kRegistrationProbeBytes = std::size_t{256} << 20;

std::size_t units(std::size_t bytes, std::size_t unit) { return (bytes + unit - 1) / unit; }

// Each mirror readback and bank copy has its own deadline. One that completed while a round
// outlasted it still counts as done; one whose stream could not run while the round waited for a
// disk fails. Discarding a reservation does not change the deadline.
constexpr std::chrono::seconds kMirrorReadbackDeadline{30};
// Sleep between completion queries of a waiting readback.
constexpr std::chrono::microseconds kMirrorReadbackPoll{100};

// I32 entries of a pipelined half's per-row inputs (lanes, valid columns, PLE snapshot slots).
constexpr std::size_t kHalfRowEntries = kExpertRoundMaxRows;

// The family's mailbox geometry, size of a per-layer mask and CUDA decode storage contract.
struct PanelShape {
    ExpertMailboxGeometry geometry;
    std::size_t mask_words;
    bool moe;
    ExpertDecodeStorage decode;
};

PanelShape panel_shape(const ExpertOffloadModel& model, ExpertDecodeStorage decode) {
    return {.geometry   = expert_mailbox_geometry(model),
            .mask_words = static_cast<std::size_t>(experts_per_layer(model)) / 32,
            .moe        = moe_family(model),
            .decode     = decode};
}

// FP32 bytes of one MoE local-partial column (hidden 2560).
constexpr std::size_t kMoePartialBytes = static_cast<std::size_t>(ops::kMoeHidden) * sizeof(float);

// One ring's ExpertRoundPanels for `capacity` packet columns, in allocation order; `split` adds
// the pipelined halves' write scales and round inputs. Only the MoE primary ring owns a local
// partial, large enough for the whole round. Each allocation is 256-byte aligned.
template <class Allocate>
ExpertRoundPanels allocate_round_panels(const PanelShape& shape, std::uint32_t capacity,
                                        ExpertDecodeRing ring, bool split, Allocate&& allocate) {
    const std::size_t c           = capacity;
    const auto& geometry          = shape.geometry;
    const std::size_t route_bytes = expert_route_plane_bytes(geometry);
    ExpertRoundPanels panels{};
    if (shape.decode == ExpertDecodeStorage::Staged) {
        panels.routed_local =
            static_cast<std::uint32_t*>(allocate(shape.mask_words * sizeof(std::uint32_t)));
        if (shape.moe && ring == ExpertDecodeRing::Primary) {
            panels.local_partial = static_cast<float*>(allocate(c * kMoePartialBytes));
        }
        panels.remote_partial =
            static_cast<ExpertDecodeResult*>(allocate(c * geometry.result_bytes));
        panels.compact_x = allocate(c * kExpertActivationBytes);
        if (geometry.scale_bytes != 0) {
            panels.compact_scales = static_cast<float*>(allocate(c * geometry.scale_bytes));
        }
        panels.compact_ids     = static_cast<std::int32_t*>(allocate(c * route_bytes));
        panels.compact_weights = static_cast<float*>(allocate(c * route_bytes));
    }
    panels.compact_map   = static_cast<std::int32_t*>(allocate(c * sizeof(std::int32_t)));
    panels.compact_count = static_cast<std::uint32_t*>(allocate(sizeof(std::uint32_t)));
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

std::size_t round_panel_bytes(const PanelShape& shape, std::uint32_t capacity,
                              ExpertDecodeRing ring, bool split) {
    std::size_t bytes = 0;
    static_cast<void>(
        allocate_round_panels(shape, capacity, ring, split, [&bytes](std::size_t n) -> void* {
            bytes += aligned(n);
            return nullptr;
        }));
    return bytes;
}

// The prefill panels of ExpertHelperCudaView for requests of `tokens` columns, in allocation
// order: A8 activation codes and scales, route planes, the remote partial and, for the MoE family,
// both ring entries' local partials and write scales.
template <class Allocate>
void allocate_prefill_panels(const PanelShape& shape, std::uint32_t tokens,
                             ExpertHelperCudaView& cuda, Allocate&& allocate) {
    const std::size_t t           = tokens;
    const auto& geometry          = shape.geometry;
    const std::size_t route_bytes = expert_route_plane_bytes(geometry);
    cuda.prefill_tokens           = tokens;
    cuda.prefill_codes =
        static_cast<std::uint8_t*>(allocate(t * geometry.prefill_a8.activation_bytes));
    cuda.prefill_scales  = static_cast<float*>(allocate(t * geometry.prefill_a8.scale_bytes));
    cuda.prefill_ids     = static_cast<std::int32_t*>(allocate(t * route_bytes));
    cuda.prefill_weights = static_cast<float*>(allocate(t * route_bytes));
    cuda.prefill_remote  = static_cast<std::uint16_t*>(allocate(t * geometry.result_bytes));
    if (!shape.moe) { return; }
    for (std::uint32_t entry = 0; entry < kExpertPrefillRing; ++entry) {
        cuda.prefill_partial[entry]     = static_cast<float*>(allocate(t * kMoePartialBytes));
        cuda.prefill_write_scale[entry] = static_cast<float*>(allocate(t * 4 * sizeof(float)));
    }
}

// A prefill sub-chunk's columns: [49, kHelperPrefillMaxTokens] for the MoE family (its helper Op
// serves prefill on the grouped route, above 48 columns), [1, kHelperPrefillMaxTokens] for IQ.
std::uint32_t checked_prefill_tokens(const ExpertOffloadModel& model, std::uint32_t tokens) {
    const std::uint32_t min =
        moe_family(model) ? static_cast<std::uint32_t>(ops::kMoeHelperPersistentMaxTokens) + 1 : 1;
    if (tokens < min || tokens > kHelperPrefillMaxTokens) {
        throw std::invalid_argument("expert helper prefill tokens outside the helper Op's range");
    }
    return tokens;
}

// Size the same panels the constructor allocates, including alignment. Only a split round
// needs round-wide route ids/weights and shared scales exposed to both halves.
std::size_t cuda_panel_bytes(const PanelShape& shape, std::uint32_t max_tokens,
                             std::uint32_t split_tokens, std::uint32_t prefill_tokens) {
    const bool split          = split_tokens != 0;
    std::size_t prefill_bytes = 0;
    ExpertHelperCudaView unused{};
    allocate_prefill_panels(shape, prefill_tokens, unused,
                            [&prefill_bytes](std::size_t n) -> void* {
                                prefill_bytes += aligned(n);
                                return nullptr;
                            });
    const std::size_t route_bytes = expert_route_plane_bytes(shape.geometry);
    return round_panel_bytes(shape, max_tokens, ExpertDecodeRing::Primary, split) +
           (split ? round_panel_bytes(shape, split_tokens, ExpertDecodeRing::Split, true) +
                        2 * aligned(std::size_t{max_tokens} * route_bytes) +
                        aligned(std::size_t{max_tokens} * sizeof(float))
                  : 0) +
           aligned(kExpertSideClasses * sizeof(ops::MoeMirrorSide)) + prefill_bytes;
}
} // namespace

struct ExpertHelper::Impl {
    HipDevice device;
    ExpertHelperRole role;
    HipDeviceInfo initial;
    HipStream stream, prefill_response_stream;
    void* const cuda_queue;
    HelperPipeline pipeline;
    // Columns of the split ring's packets; 0 when no round shape is pipelined.
    std::uint32_t split_tokens;
    // The family's panel shapes and mailbox geometry, record count and upload parts per record.
    PanelShape shape;
    std::size_t record_count, parts;
    std::optional<HipBuffer> records, table, scales, iq_row_codecs;
    const std::int32_t lanes, round_width;
    DeviceArena cuda_storage;
    // Reverse destruction: graphs, mailbox registration/backing, then device banks/panels.
    ExpertMailbox mailbox;
    ExpertHelperCudaView cuda{};
    ExpertHelperMemory memory;
    // Device bytes of the upload checksums of the largest possible bank.
    std::size_t upload_device_bytes = 0;
    // Startup measurement: the free VRAM of the latest sample, and the measured and requested
    // device bytes before the record bank. foreign_bytes is what another helper's startup steps
    // took on this helper's device since `initial` (ExpertHelperSet attributes it), which this
    // helper's measured use excludes.
    std::size_t sampled_free_bytes = initial.free_bytes;
    std::size_t foreign_bytes      = 0;
    std::size_t prepared_bytes = 0, prepared_requested_bytes = 0;
    ExpertResidencyMode residency;
    // The largest bank: total VRAM less kBankUnallocatableBytes.
    std::size_t bank_limit_bytes = 0;
    // Helper VRAM one kRegistrationProbeBytes registration took (adaptive residency), the
    // registration reserve the placement implies, and what charge_host_registration has
    // charged so far. registration_use_bytes is what other helpers' startup registrations took on
    // this distinct device (add_registration_use), reported with the memory line.
    std::size_t registration_unit_bytes    = 0;
    std::size_t registration_reserve_bytes = 0, registered_bytes = 0;
    std::size_t registration_use_bytes = 0;
    // Free VRAM once the upload released its checksums, and the widest decode packet and
    // whether a prefill round completed since then, for report_service_memory.
    std::size_t serving_free_bytes       = 0;
    std::uint32_t reported_decode_tokens = 0;
    bool reported_prefill                = false;
    // Columns of the active decode round and of its first half (0: unsplit); round_tokens is 0 for
    // a prefill round.
    std::uint32_t round_tokens = 0, round_first_tokens = 0;
    // The mailbox sequence of the last decode round, which its request words carry.
    std::uint64_t round_sequence = 0;
    // A started decode round whose graph launch_round has not launched yet.
    bool launch_pending = false;
    // The R9700 wall-clock rate, ticks per microsecond.
    double wall_clock_ticks_per_us = 0.0;
    std::unique_ptr<ExpertHelperExecution> execution;
    // Requests the active prefill round declared; its watchdog completes on the last of them.
    std::uint32_t prefill_requests = 0;
    std::unique_ptr<PrefillTraceRing> prefill_trace;

    // Position of each helper-owned record in the bank: its ordinal in layer-major order, its
    // byte offset and its upload parts; ordinal -1 for every record the helper does not own.
    // Records arrive from the loader in file order, so the bank layout is fixed here, before any
    // record is read.
    struct BankSlot {
        std::int64_t ordinal = -1;
        std::size_t offset   = 0;
        ExpertRecordParts parts;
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

    // A bulk bank copy queued on the helper's copy stream.
    struct BulkCopy {
        ExpertHelper::BankCopyId id{};
        BankCopy direction{};
        HipEvent done;
        std::chrono::steady_clock::time_point deadline{};
        // Qualification (inject_bulk_copy_fault Expiry): the deadline was moved to the injection
        // time, so expiry does not mean the copy ran for kMirrorReadbackDeadline.
        bool deadline_injected = false;
        bool recorded          = false;
        bool finished          = false;
    };

    std::vector<BankSlot> bank_slots;
    std::uint64_t iq_spare_base = 0;
    // The low bits of every record's bank-table entry: its MoE codec tag, 0 for IQ (whose layer
    // codec pair is the Op's argument).
    std::vector<std::uint8_t> entry_tags;
    std::unique_ptr<ExpertHelperUploader> uploader;
    // The verified upload's figures, from finish_upload until begin_service reports them.
    std::optional<ExpertHelperUploadStats> finished_upload;
    std::unique_ptr<MirrorStaging> mirror_staging;
    // IQ bank copies use a separately registered host pool or primary flex staging.
    std::optional<HipStream> iq_copy_stream;
    // Queued bank copies in queue order; destroyed before their stream.
    std::deque<std::unique_ptr<BulkCopy>> bulk_copies;
    std::uint64_t next_bulk_id = 1;
    bool records_uploaded      = false;
    // A mirror readback or bank copy failed or passed its deadline: the helper is poisoned for
    // good.
    bool mirror_failed = false;
    // Qualification (inject_bulk_copy_fault): the next completion query of a copy fails.
    bool injected_copy_failure = false;

    // The bank's byte offset of a record-sized span at bank_address; std::logic_error unless the
    // span is 256-byte aligned and lies within the bank.
    [[nodiscard]] std::size_t bank_offset(std::uint64_t bank_address, std::size_t bytes) const {
        const auto& bank = records.value();
        const auto base  = reinterpret_cast<std::uintptr_t>(bank.data());
        if (bank_address < base || bank_address % ops::kMoeRecordAlignment != 0 ||
            bank_address - base > bank.size() || bytes > bank.size() - (bank_address - base)) {
            throw std::logic_error("expert helper bank address outside the bank");
        }
        return static_cast<std::size_t>(bank_address - base);
    }

    [[nodiscard]] const HipStream* bank_copy_stream() const noexcept {
        if (mirror_staging) { return &mirror_staging->copy_stream; }
        return iq_copy_stream ? &*iq_copy_stream : nullptr;
    }

    // Polls one bank copy as mirror_readback_finished polls a readback.
    [[nodiscard]] bool bulk_copy_finished(BulkCopy& copy) {
        if (copy.finished) { return true; }
        if (!copy.recorded) { throw HipError("expert helper bank copy has no completion fence"); }
        if (injected_copy_failure) {
            mirror_failed = true;
            throw HipError("expert helper bank copy failed (injected)");
        }
        try {
            copy.finished = copy.done.ready();
        } catch (...) {
            mirror_failed = true;
            throw;
        }
        if (!copy.finished && std::chrono::steady_clock::now() >= copy.deadline) {
            mirror_failed = true;
            throw HipError(copy.deadline_injected
                               ? std::string("expert helper bank copy passed its injected deadline")
                               : "expert helper bank copy exceeded its " +
                                     std::to_string(kMirrorReadbackDeadline.count()) +
                                     " s deadline");
        }
        return copy.finished;
    }

    [[nodiscard]] BulkCopy& bulk_copy(ExpertHelper::BankCopyId id) {
        for (const auto& copy : bulk_copies) {
            if (copy->id == id) { return *copy; }
        }
        throw std::logic_error("expert helper bank copy " +
                               std::to_string(static_cast<std::uint64_t>(id)) + " is not queued");
    }

    void retire_bulk_copy(ExpertHelper::BankCopyId id) {
        std::erase_if(bulk_copies, [id](const auto& copy) { return copy->id == id; });
    }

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
        try {
            return (!mirror_staging || finish_mirror_readback(MirrorReadback::Wait)) &&
                   bulk_copies_settled();
        } catch (...) { return false; }
    }

    // Waits for every queued bank copy until its deadline; false when one failed or expired.
    [[nodiscard]] bool bulk_copies_settled() noexcept {
        try {
            for (const auto& copy : bulk_copies) {
                while (!bulk_copy_finished(*copy)) {
                    std::this_thread::sleep_for(kMirrorReadbackPoll);
                }
            }
            return true;
        } catch (...) { return false; }
    }

    void require_records() const {
        if (!records_uploaded) {
            throw std::logic_error("expert helper round before its records were uploaded");
        }
    }

    Impl(const ExpertOffloadModel& model, std::string_view pci, ExpertHelperRole helper_role,
         std::int32_t lane_count, std::int32_t width, std::uint32_t prefill_tokens,
         HelperPipeline round_pipeline, const ExpertSideTable& sides,
         ExpertResidencyMode residency_mode, ExpertDecodeStorage decode, void* cuda_stream)
        : device(pci), role(helper_role), initial(device.info()), cuda_queue(cuda_stream),
          pipeline(round_pipeline),
          split_tokens(ExpertHelper::split_capacity(round_pipeline, lane_count, width)),
          shape(panel_shape(model, decode)), record_count(expert_record_count(model)),
          parts(record_parts(model)), lanes(lane_count), round_width(width),
          cuda_storage(cuda_panel_bytes(shape, ExpertHelper::round_capacity(lanes, round_width),
                                        split_tokens,
                                        checked_prefill_tokens(model, prefill_tokens))),
          mailbox(shape.geometry, ExpertHelper::round_capacity(lanes, round_width), split_tokens,
                  prefill_tokens,
                  !shape.moe && role == ExpertHelperRole::Cold ? ExpertImportRoute::Mapped
                                                               : ExpertImportRoute::Split48),
          upload_device_bytes(ExpertHelperUploader::device_bytes(record_count * parts)),
          residency(residency_mode) {
        if (initial.wall_clock_khz <= 0) {
            throw HipError("expert helper " + initial.pci + " has no constant wall clock");
        }
        wall_clock_ticks_per_us = static_cast<double>(initial.wall_clock_khz) * 1e-3;
        const auto max_t        = ExpertHelper::round_capacity(lanes, round_width);
        const auto allocate     = [this](std::size_t bytes) {
            return cuda_storage.alloc_bytes(bytes).data;
        };
        const bool split = split_tokens != 0;
        if (!shape.moe && (split || sides.helper_classes() != 0)) {
            throw std::invalid_argument("expert helper: pipelined rounds and mirror side tables "
                                        "serve the MoE family only");
        }
        const std::size_t route_bytes = expert_route_plane_bytes(shape.geometry);
        cuda.rounds[0] =
            allocate_round_panels(shape, max_t, ExpertDecodeRing::Primary, split, allocate);
        cuda.rounds[0].mailbox = mailbox.cuda_view(ExpertDecodeRing::Primary);
        if (split) {
            cuda.rounds[1] =
                allocate_round_panels(shape, split_tokens, ExpertDecodeRing::Split, true, allocate);
            cuda.rounds[1].mailbox  = mailbox.cuda_view(ExpertDecodeRing::Split);
            cuda.round_ids          = static_cast<std::int32_t*>(allocate(max_t * route_bytes));
            cuda.round_weights      = static_cast<float*>(allocate(max_t * route_bytes));
            cuda.round_shared_scale = static_cast<float*>(allocate(max_t * sizeof(float)));
        }
        const auto side_words = sides.words();
        cuda.mirror_sides     = static_cast<const std::int32_t*>(
            cuda_storage.alloc_bytes(side_words.size_bytes()).data);
        allocate_prefill_panels(shape, prefill_tokens, cuda, allocate);
        CUDA_CHECK(cudaMemsetAsync(cuda_storage.base(), 0, cuda_storage.capacity(),
                                   static_cast<cudaStream_t>(cuda_stream)));
        CUDA_CHECK(cudaMemcpyAsync(const_cast<std::int32_t*>(cuda.mirror_sides), side_words.data(),
                                   side_words.size_bytes(), cudaMemcpyHostToDevice,
                                   static_cast<cudaStream_t>(cuda_stream)));
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(cuda_stream)));
        // The classes the round policy runs: for each row count up to `lanes` and width up to
        // `round_width`, the Halves class when the round is pipelined and the Whole class
        // otherwise. (The Whole class of a pipelined shape is reached only by an explicit unsplit
        // schedule.)
        std::int32_t helper_classes = 0, reachable = 0;
        for (std::int32_t rows = 1; shape.moe && rows <= lanes; ++rows) {
            for (std::int32_t columns = 1; columns <= round_width; ++columns) {
                const HelperRoundSplit split_class = helper_round_pipelined(pipeline, rows, columns)
                                                         ? HelperRoundSplit::Halves
                                                         : HelperRoundSplit::Whole;
                ++reachable;
                if (sides.side(rows, columns, split_class) != ops::MoeMirrorSide::Primary) {
                    ++helper_classes;
                }
            }
        }
        if (helper_classes > 0) {
            std::fprintf(stderr,
                         "expert-side: mirrored routes run on their owning helper in %d of %d "
                         "round classes\n",
                         helper_classes, reachable);
        }
        qualify_expert_mailbox(mailbox, cuda_queue, stream);

        // Graphs capture the stable address and scale tables, not their contents. They cannot
        // execute until the bank's records and metadata are uploaded.
        table.emplace(record_count * sizeof(std::uint64_t));
        const auto* entries = static_cast<const std::uint64_t*>(table->data());
        ExpertHelperBanks banks;
        if (const auto* moe = std::get_if<MoeExpertRecords>(&model.records)) {
            scales.emplace(record_count * 3 * sizeof(float));
            constexpr auto kExperts = static_cast<std::size_t>(kMoeOffloadExperts);
            std::vector<ExpertHelperBank> layers(kMoeOffloadLayers);
            for (std::size_t l = 0; l < layers.size(); ++l) {
                layers[l] = {.records = entries + l * kExperts,
                             .matrix_scales =
                                 static_cast<const float*>(scales->data()) + l * kExperts * 3,
                             .f3_books = moe->layers[l].f3_books};
            }
            banks = std::move(layers);
        } else {
            const auto& iq = std::get<IqExpertRecords>(model.records);
            if (!iq.row_pairs.empty()) {
                std::vector<std::int32_t> tags;
                tags.reserve(iq.row_pairs.size());
                const auto slots = iq.codec_slots();
                for (const auto pair : iq.row_pairs) {
                    tags.push_back(ops::iq_expert_codec_tag(pair, slots));
                }
                iq_row_codecs.emplace(tags.size() * sizeof(tags[0]));
                std::vector<std::int32_t> readback(tags.size());
                try {
                    hip_copy_to_device(iq_row_codecs->data(), tags.data(), iq_row_codecs->size(),
                                       stream);
                    hip_copy_to_host(readback.data(), iq_row_codecs->data(), iq_row_codecs->size(),
                                     stream);
                    stream.synchronize();
                } catch (...) {
                    try {
                        stream.synchronize();
                    } catch (...) { std::terminate(); }
                    throw;
                }
                if (readback != tags) {
                    throw HipError("expert helper IQ row metadata upload mismatch");
                }
            }
            banks = iq_banks(iq, nullptr, nullptr);
        }
        execution = std::make_unique<ExpertHelperExecution>(
            mailbox.hip_view(ExpertDecodeRing::Primary),
            split ? std::optional<ExpertMailboxView>(mailbox.hip_view(ExpertDecodeRing::Split))
                  : std::nullopt,
            mailbox.hip_prefill_view(), banks, lanes, round_width, pipeline, stream,
            prefill_response_stream, iq_row_codecs.has_value());
        prepared_requested_bytes = execution_bytes();
        prepared_bytes           = measured_use_bytes(prepared_requested_bytes, "graph setup");
        memory.reserve_bytes     = prepared_bytes + upload_device_bytes + kHelperHeadroomBytes +
                                   (iq_row_codecs ? kGraphRebuildReserveBytes : 0);
        if (residency == ExpertResidencyMode::Adaptive) { probe_registration(); }
        bank_limit_bytes = initial.total_bytes > kBankUnallocatableBytes
                               ? (initial.total_bytes - kBankUnallocatableBytes) / 256 * 256
                               : 0;
    }

    [[nodiscard]] std::size_t execution_bytes() const {
        if (!table) { throw std::logic_error("expert helper reserve requires an address table"); }
        return execution->device_bytes() + table->size() + (scales ? scales->size() : 0) +
               (iq_row_codecs ? iq_row_codecs->size() : 0);
    }

    [[nodiscard]] std::vector<IqHelperBank> iq_banks(const IqExpertRecords& iq,
                                                     const std::vector<bool>* stocked,
                                                     const std::vector<bool>* durable) const {
        if (!table) { throw std::logic_error("IQ schedule requires an address table"); }
        const auto* addresses = static_cast<const std::uint64_t*>(table->data());
        const auto slots      = iq.codec_slots();
        std::vector<IqHelperBank> layers(iq.layers.size());
        for (std::size_t layer = 0; layer < layers.size(); ++layer) {
            const auto begin = iq.begin(layer);
            const auto width = iq.width(layer);
            const auto phase = [&](const std::vector<bool>* eligible) {
                IqHelperBank::Schedule schedule{.codecs = iq.layers[layer], .slots = slots};
                if (!iq_row_codecs) { return schedule; }
                const auto* tags = static_cast<const std::int32_t*>(iq_row_codecs->data()) + begin;
                if (eligible == nullptr) {
                    schedule.row_codecs = tags;
                    // An even share per codec already saturates the eight slots per row block.
                    for (std::size_t c = 0; c < ops::kIqExpertCodecCount; ++c) {
                        if (ops::kIqExpertCodecs[c].helper &&
                            slots.find(static_cast<ops::IqExpertCodec>(c)) < ops::kIqPackCodecs) {
                            schedule.gate_up[c] =
                                static_cast<std::int32_t>(width / ops::kIqPackCodecs);
                        }
                    }
                    schedule.down = schedule.gate_up;
                    return schedule;
                }
                bool heterogeneous = false, first = true;
                for (std::size_t row = begin; row < begin + width; ++row) {
                    if (!eligible->at(row)) { continue; }
                    const auto pair = iq.pair_for(row);
                    if (!ops::iq_reads_pair(ops::kIqHelperCodecs, pair)) {
                        throw std::logic_error(
                            "expert helper: a 5090-only codec was assigned to a helper bank");
                    }
                    heterogeneous |= !first && schedule.codecs != pair;
                    if (first) {
                        schedule.codecs = pair;
                        first           = false;
                    }
                    ++schedule.gate_up.at(static_cast<std::size_t>(pair.gate_up));
                    ++schedule.down.at(static_cast<std::size_t>(pair.down));
                }
                if (heterogeneous) { schedule.row_codecs = tags; }
                return schedule;
            };
            layers[layer] = {.records = addresses + begin,
                             .width   = static_cast<std::int32_t>(width),
                             .decode  = phase(stocked),
                             .prefill = phase(durable)};
        }
        return layers;
    }

    // Replace the provisional maximum graphs before committing record VRAM. Retain their
    // measured envelope rather than spending any savings from smaller exact graphs.
    void finalize_mixed_execution(const IqExpertRecords& iq, const std::vector<bool>& stocked,
                                  const std::vector<bool>& durable, std::size_t bank_bytes) {
        const auto envelope_free = device.info().free_bytes;
        execution.reset();
        execution = std::make_unique<ExpertHelperExecution>(
            mailbox.hip_view(ExpertDecodeRing::Primary), std::nullopt, mailbox.hip_prefill_view(),
            iq_banks(iq, &stocked, &durable), lanes, round_width, pipeline, stream,
            prefill_response_stream);
        const auto exact_free = device.info().free_bytes;
        const auto pending    = memory.reserve_bytes - prepared_bytes;
        std::fprintf(stderr,
                     "expert-helper graph rebuild pci=%s free-before=%zu free-after=%zu "
                     "allowance=%zu bank=%zu pending=%zu\n",
                     initial.pci.c_str(), envelope_free, exact_free, kGraphRebuildReserveBytes,
                     bank_bytes, pending);
        if (!graph_rebuild_fits(envelope_free, exact_free, pending, bank_bytes)) {
            throw HipError("expert helper " + initial.pci +
                           ": the bank does not fit after the mixed graph rebuild (free " +
                           std::to_string(envelope_free) + " -> " + std::to_string(exact_free) +
                           " bytes, allowed shortfall " +
                           std::to_string(kGraphRebuildReserveBytes) + ", bank " +
                           std::to_string(bank_bytes) + ", pending reserve " +
                           std::to_string(pending) + ")");
        }
        prepared_requested_bytes = execution_bytes();
        sampled_free_bytes       = exact_free;
    }

    // Measures the helper VRAM that registering kRegistrationProbeBytes of CUDA-pinned host
    // memory, as the RAM pool's chunks are, takes (GPU page tables of the mapping), then releases
    // it, so free VRAM returns to its sample.
    void probe_registration() {
        PinnedHostBuffer host(kRegistrationProbeBytes, 4096);
        device.bind();
        const auto before = device.info().free_bytes;
        const auto after  = [&] {
            const HipHostRegistration registration(host.data(), kRegistrationProbeBytes);
            return device.info().free_bytes;
        }();
        registration_unit_bytes = before > after ? before - after : 0;
    }

    // Helper VRAM the registration of a RAM pool of `pool_bytes` in `chunks` registrations takes:
    // per started probe unit, plus one unit per chunk for each registration's fixed cost.
    [[nodiscard]] std::size_t registration_bytes(std::size_t pool_bytes, std::size_t chunks) const {
        return (units(pool_bytes, kRegistrationProbeBytes) + chunks) * registration_unit_bytes;
    }

    [[nodiscard]] std::optional<ExpertBankBudget> bank_budget(std::size_t registration) const {
        if (initial.free_bytes < foreign_bytes + registration + memory.reserve_bytes) {
            return std::nullopt;
        }
        return ExpertBankBudget{.free_bytes =
                                    std::min(initial.free_bytes - foreign_bytes - registration,
                                             bank_limit_bytes + memory.reserve_bytes),
                                .reserve_bytes = memory.reserve_bytes};
    }

    // Device memory this helper has taken since construction began: the drop in HIP free VRAM
    // less the foreign use other helpers' startup steps took on this device. Only this process's
    // allocations can lower free VRAM deterministically, so the measurement is refused, with a
    // HipError, when free VRAM grew since the previous sample or this helper's share of the drop
    // is below `requested_bytes`, the requested size of the helper's own live device buffers:
    // both prove that another process released device memory and that the drop understates this
    // helper's use. Another process's allocations can only overstate it (or, inside another
    // helper's step, count as foreign), which keeps the reserve conservative. Every startup
    // sample follows its predecessor's allocations, and no device memory sampled before is
    // released between samples.
    [[nodiscard]] std::size_t measured_use_bytes(std::size_t requested_bytes,
                                                 std::string_view stage) {
        const auto free = device.info().free_bytes;
        if (free > sampled_free_bytes || initial.free_bytes - free < foreign_bytes ||
            initial.free_bytes - free - foreign_bytes < requested_bytes) {
            throw HipError("expert helper " + initial.pci + " free VRAM changed outside this " +
                           "process during " + std::string(stage) + " (free " +
                           std::to_string(sampled_free_bytes) + " -> " + std::to_string(free) +
                           " bytes, " + std::to_string(requested_bytes) +
                           " bytes requested); restart with the helper device otherwise idle");
        }
        sampled_free_bytes = free;
        return initial.free_bytes - free - foreign_bytes;
    }

    // At the first completed prefill round and at each decode round wider than every earlier
    // one, logs free VRAM and the device memory taken since the upload finished. Startup
    // warm-up executed every kernel of those rounds at its widest grid, so the expected growth
    // is zero; a nonzero value names runtime allocations the reserve did not measure, and one
    // beyond the headroom shows the reserve was undersized. Other processes on the device also
    // move this figure, so it is a diagnostic, not a licensing check.
    void report_service_memory() {
        const bool prefill = round_tokens == 0;
        if (prefill ? reported_prefill : round_tokens <= reported_decode_tokens) { return; }
        if (prefill) {
            reported_prefill = true;
        } else {
            reported_decode_tokens = round_tokens;
        }
        const auto free = device.info().free_bytes;
        const auto growth =
            static_cast<long long>(serving_free_bytes) - static_cast<long long>(free);
        std::fprintf(stderr,
                     "expert-helper service-vram round=%s tokens=%u free=%zu "
                     "growth-since-upload=%lld headroom=%zu%s\n",
                     prefill ? "prefill" : "decode", round_tokens, free, growth,
                     kHelperHeadroomBytes,
                     growth > static_cast<long long>(kHelperHeadroomBytes)
                         ? " (exceeds the reserve headroom)"
                         : "");
    }

    void place(const ExpertOffloadModel& model, const std::vector<bool>& owned,
               std::size_t primary_flex_slots, std::size_t registration_reserve,
               std::span<std::byte> upload_source, std::size_t upload_fences,
               std::span<std::byte> iq_readback_staging, std::size_t iq_spare_bytes,
               const std::vector<bool>* iq_durable) {
        if (records) { throw std::logic_error("expert helper placement is already set"); }
        constexpr std::size_t kWarmupBytes = 4096;
        if ((!iq_readback_staging.empty() &&
             (shape.moe || iq_readback_staging.size() < kWarmupBytes)) ||
            (iq_spare_bytes != 0 && (iq_readback_staging.empty() || iq_spare_bytes % 256 != 0))) {
            throw std::invalid_argument("expert helper: invalid IQ staging or spare layout");
        }
        if (owned.size() != record_count || (!shape.moe && primary_flex_slots != 0)) {
            throw std::invalid_argument("expert helper bank must name every record, and only MoE "
                                        "banks have 5090 flex slots");
        }
        // The physical bank includes both durable records and startup mirrors. Every member
        // gets an address and upload ordinal; neither path distinguishes the copy's role.
        std::array<std::int32_t, 2> counts{};
        std::size_t owned_records = 0, bank_bytes = 0;
        const auto* moe = std::get_if<MoeExpertRecords>(&model.records);
        for (std::size_t i = 0; i < record_count; ++i) {
            if (!owned[i]) { continue; }
            ++owned_records;
            bank_bytes += expert_record_bytes(model, i);
            if (moe != nullptr) { ++counts[static_cast<std::size_t>(moe->codecs[i])]; }
        }
        device.bind();
        const auto max_t           = ExpertHelper::round_capacity(lanes, round_width);
        const auto prefill_tokens  = cuda.prefill_tokens;
        registration_reserve_bytes = registration_reserve;
        if (iq_row_codecs) {
            if (iq_durable == nullptr || iq_durable->size() != record_count) {
                throw std::invalid_argument(
                    "mixed IQ bank needs the durable prefill mask before capture");
            }
            finalize_mixed_execution(std::get<IqExpertRecords>(model.records), owned, *iq_durable,
                                     bank_bytes);
        }
        try {
            records.emplace(bank_bytes + iq_spare_bytes);
        } catch (const HipError& error) {
            throw HipError(
                "expert helper " + initial.pci + ": the bank of " + std::to_string(bank_bytes) +
                " bytes (at most total VRAM less " + std::to_string(kBankUnallocatableBytes) +
                " bytes) did not fit; another process may hold helper memory: " + error.what());
        }
        HipBuffer& bank               = records.value();
        const HipBuffer& table_buffer = table.value();

        // MoE encodes the codec in the low bits of each 256-byte aligned address. IQ entries
        // contain only addresses: the phase's Op schedule supplies a homogeneous codec pair or
        // a separate per-row codec table.
        std::vector<std::uint64_t> addresses(record_count, 0);
        bank_slots.resize(addresses.size());
        entry_tags.assign(addresses.size(), 0);
        std::size_t offset   = 0;
        std::int64_t ordinal = 0;
        const auto base      = reinterpret_cast<std::uintptr_t>(bank.data());
        if (base % 256 != 0) {
            throw HipError("expert helper record allocation is not 256-byte aligned");
        }
        for (std::size_t i = 0; i < addresses.size(); ++i) {
            // Every record's parts: adaptive residency may move a record into the bank later.
            bank_slots[i].parts = expert_record_parts(model, i);
            if (!owned[i]) { continue; }
            bank_slots[i].ordinal = ordinal++;
            bank_slots[i].offset  = offset;
            addresses[i]          = base + offset;
            offset += expert_record_bytes(model, i);
        }
        if (offset != bank_bytes || static_cast<std::size_t>(ordinal) != owned_records) {
            throw HipError("expert helper record inventory mismatch");
        }
        if (iq_spare_bytes != 0) { iq_spare_base = base + offset; }
        if (moe != nullptr) {
            for (std::size_t i = 0; i < addresses.size(); ++i) {
                entry_tags[i] = static_cast<std::uint8_t>(moe->codecs[i]);
                if (owned[i]) { addresses[i] |= entry_tags[i]; }
            }
        }
        const std::span stocked_prefix(static_cast<std::byte*>(bank.data()), bank_bytes);
        uploader = std::make_unique<ExpertHelperUploader>(
            stocked_prefix, stream, owned_records * parts, upload_source, upload_fences);
        std::vector<float> matrix_scales;
        if (moe != nullptr) {
            constexpr std::size_t kLayerScales = std::size_t{kMoeOffloadExperts} * 3;
            matrix_scales.resize(record_count * 3);
            for (std::size_t l = 0; l < static_cast<std::size_t>(kMoeOffloadLayers); ++l) {
                CUDA_CHECK(cudaMemcpy(matrix_scales.data() + l * kLayerScales,
                                      moe->layers[l].matrix_scales, kLayerScales * sizeof(float),
                                      cudaMemcpyDeviceToHost));
            }
        }
        // Metadata is small, exact and kept alive through stream completion, including unwinds.
        std::vector<std::uint64_t> check_table(addresses.size());
        std::vector<float> check_scales(matrix_scales.size());
        try {
            hip_copy_to_device(table_buffer.data(), addresses.data(), table_buffer.size(), stream);
            hip_copy_to_host(check_table.data(), table_buffer.data(), table_buffer.size(), stream);
            if (scales) {
                hip_copy_to_device(scales->data(), matrix_scales.data(), scales->size(), stream);
                hip_copy_to_host(check_scales.data(), scales->data(), scales->size(), stream);
            }
            stream.synchronize();
            if (check_table != addresses ||
                (scales &&
                 std::memcmp(check_scales.data(), matrix_scales.data(), scales->size()) != 0)) {
                throw HipError("expert helper metadata upload mismatch");
            }
        } catch (...) {
            try {
                stream.synchronize();
            } catch (...) { std::terminate(); }
            throw;
        }
        // F3 records of this bank are the ones the 5090's flex slots may mirror from it.
        if (shape.moe && (residency == ExpertResidencyMode::Adaptive ||
                          (primary_flex_slots != 0 && counts[1] != 0))) {
            mirror_staging = std::make_unique<MirrorStaging>();
            // One D2H on the readback's own stream, so the measurement below includes that
            // queue's first-copy allocations. The bank is not uploaded yet and the staging is
            // Idle, so the copied bytes are never read.
            hip_copy_to_host(mirror_staging->bytes.data(), bank.data(),
                             mirror_staging->bytes.size(), mirror_staging->copy_stream);
            mirror_staging->copy_stream.synchronize();
        } else if (!shape.moe &&
                   (residency == ExpertResidencyMode::Adaptive || !iq_readback_staging.empty())) {
            iq_copy_stream.emplace();
            // Warm the used directions before measuring the queue. Startup upload overwrites
            // the scratch bytes in the bank; the readback staging has no consumer here.
            const auto warm = [&](void* host, bool to_bank) {
                try {
                    hip_copy_to_host(host, bank.data(), kWarmupBytes, *iq_copy_stream);
                    if (to_bank) {
                        hip_copy_to_device(bank.data(), host, kWarmupBytes, *iq_copy_stream);
                    }
                    iq_copy_stream->synchronize();
                } catch (...) {
                    try {
                        iq_copy_stream->synchronize();
                    } catch (...) { std::terminate(); }
                    throw;
                }
            };
            if (iq_readback_staging.empty()) {
                PinnedHostBuffer warmup(kWarmupBytes);
                const HipHostRegistration registration(warmup.data(), warmup.size());
                warm(warmup.data(), true);
            } else {
                warm(iq_readback_staging.data(), iq_spare_bytes != 0);
            }
        }
        const auto requested  = prepared_requested_bytes + bank.size() +
                                ExpertHelperUploader::device_bytes(owned_records * parts);
        const auto used       = measured_use_bytes(requested, "placement");
        const auto nonrecords = used - bank.size();
        const auto allowed    = memory.reserve_bytes;
        if (nonrecords > allowed) {
            throw HipError("expert helper non-record allocations exceed reserve: " +
                           std::to_string(nonrecords) + " bytes used, " + std::to_string(allowed) +
                           " bytes allowed");
        }
        memory = {.free_at_start_bytes    = initial.free_bytes,
                  .reserve_bytes          = memory.reserve_bytes,
                  .record_bytes           = bank.size(),
                  .nonrecord_device_bytes = nonrecords,
                  .prefill_device_bytes   = execution->prefill_device_bytes(),
                  .cuda_device_bytes      = cuda_storage.capacity(),
                  .mailbox_host_bytes     = mailbox.bytes(),
                  .records                = owned_records,
                  .record_counts          = counts};
        std::fprintf(
            stderr,
            "expert-helper pci=%s name=%s arch=%s HIP=%d free=%zu reserve=%zu used=%zu records=%zu "
            "nonrecord=%zu (requested=%zu, prefill=%zu, of the %zu allowed) cuda=%zu mailbox=%zu "
            "prebank=%zu (requested=%zu) decode-max=%u split-max=%u "
            "transport=decode:%s "
            "response=BF16 prefill:%u-token DMA ring nonce=ok\n",
            initial.pci.c_str(), initial.name.c_str(), initial.architecture.c_str(),
            initial.runtime_version, initial.free_bytes, memory.reserve_bytes, used, bank.size(),
            nonrecords, requested - bank.size(), memory.prefill_device_bytes, allowed,
            memory.cuda_device_bytes, mailbox.bytes(), prepared_bytes, prepared_requested_bytes,
            max_t, split_tokens,
            mailbox.hip_view(ExpertDecodeRing::Primary).import_route == ExpertImportRoute::Mapped
                ? "compact-mapped"
                : "split48",
            prefill_tokens);
        std::fprintf(stderr,
                     "expert-helper memory bank-limit=%zu registration-unit=%zu "
                     "registration-reserve=%zu foreign=%zu shared-registration=%zu\n",
                     bank_limit_bytes, registration_unit_bytes, registration_reserve_bytes,
                     foreign_bytes, registration_use_bytes);
    }

    // After the upload verified every part and before the uploader is released.
    void prepare_bank_check() {
        if (shape.moe || residency != ExpertResidencyMode::Static) { return; }
        const auto checksums = uploader->checksums();
        std::vector<ExpertBankPart> resident;
        resident.reserve(checksums.size());
        for (std::size_t record = 0; record < bank_slots.size(); ++record) {
            const BankSlot& slot = bank_slots[record];
            if (slot.ordinal < 0) { continue; }
            for (std::size_t part = 0; part < slot.parts.parts; ++part) {
                resident.push_back(
                    {.record   = record,
                     .part     = part,
                     .offset   = slot.offset + slot.parts.offsets[part],
                     .bytes    = slot.parts.offsets[part + 1] - slot.parts.offsets[part],
                     .checksum = checksums[static_cast<std::size_t>(slot.ordinal) * parts + part]});
            }
        }
        if (resident.empty()) { return; }
        const auto& bank = records.value();
        bank_check.emplace(std::span(static_cast<const std::byte*>(bank.data()), bank.size()),
                           stream, std::move(resident));
    }

    // Destroyed before the bank and the stream it reads through.
    std::optional<ExpertBankCheck> bank_check;
};

ExpertHelper::ExpertHelper(const ExpertOffloadModel& model, std::string_view pci,
                           ExpertHelperRole role, std::int32_t lanes, std::int32_t round_width,
                           std::uint32_t prefill_tokens, HelperPipeline pipeline,
                           const ExpertSideTable& sides, ExpertResidencyMode residency,
                           ExpertDecodeStorage decode, void* cuda_stream) {
    check_model(model);
    if (decode == ExpertDecodeStorage::Direct &&
        (moe_family(model) || pipeline != HelperPipeline::Disabled)) {
        throw std::invalid_argument("expert helper: direct decode requires the unsplit IQ path");
    }
    impl_ = std::make_unique<Impl>(model, pci, role, lanes, round_width, prefill_tokens, pipeline,
                                   sides, residency, decode, cuda_stream);
}

ExpertHelperRole ExpertHelper::role() const noexcept { return impl_->role; }

std::string_view ExpertHelper::pci() const noexcept { return impl_->initial.pci; }

std::optional<ExpertBankBudget> ExpertHelper::bank_budget(std::size_t registration_bytes) const {
    return impl_->bank_budget(registration_bytes);
}

std::optional<ExpertBankBudget> ExpertHelper::bank_budget_after_upload_registration() const {
    const std::size_t free            = free_device_bytes();
    const std::size_t pending_reserve = impl_->memory.reserve_bytes - impl_->prepared_bytes;
    const std::size_t measured_free   = free + impl_->prepared_bytes;
    const auto budget                 = impl_->bank_budget(0);
    if (!budget || free < pending_reserve) { return std::nullopt; }
    return ExpertBankBudget{.free_bytes    = std::min(budget->free_bytes, measured_free),
                            .reserve_bytes = budget->reserve_bytes};
}

std::size_t ExpertHelper::registration_bytes(std::size_t pool_bytes, std::size_t chunks) const {
    return impl_->registration_bytes(pool_bytes, chunks);
}

std::size_t ExpertHelper::free_device_bytes() const { return impl_->device.info().free_bytes; }

void ExpertHelper::bind_device() const { impl_->device.bind(); }

const HipDevice& ExpertHelper::device() const noexcept { return impl_->device; }

void ExpertHelper::qualify_host_alias(std::span<std::byte> host, const void* alias) {
    qualify_expert_host_alias(host, alias, impl_->stream);
}

void ExpertHelper::add_registration_use(std::size_t bytes) noexcept {
    impl_->registration_use_bytes += bytes;
}

void ExpertHelper::add_foreign_use(std::size_t bytes) noexcept { impl_->foreign_bytes += bytes; }

void ExpertHelper::place(const ExpertOffloadModel& model, const std::vector<bool>& owned,
                         std::size_t primary_flex_slots, std::size_t registration_reserve_bytes,
                         std::span<std::byte> upload_source, std::size_t upload_fences,
                         std::span<std::byte> iq_readback_staging, std::size_t iq_spare_bytes,
                         const std::vector<bool>* iq_durable) {
    check_model(model);
    impl_->place(model, owned, primary_flex_slots, registration_reserve_bytes, upload_source,
                 upload_fences, iq_readback_staging, iq_spare_bytes, iq_durable);
}

ExpertHelper::~ExpertHelper() {
    // Keep banks, graph storage, mirror staging and both runtimes' panels together if a join or
    // a mirror readback failed. The mailbox stops its watchdog before retention; no resources
    // can outlive their backing.
    if (!settle_for_teardown()) {
        std::fprintf(stderr, "expert helper retaining unjoined resources %p until process exit\n",
                     static_cast<void*>(impl_.release()));
    }
}

bool ExpertHelper::settle_for_teardown() noexcept {
    cancel_and_drain();
    const bool staging_settled = impl_->mirror_staging_settled();
    return impl_->mailbox.drained() && staging_settled;
}

std::uint32_t ExpertHelper::round_capacity(std::int32_t lanes, std::int32_t round_width) {
    if (lanes < 1 || lanes > static_cast<std::int32_t>(kMaximumConcurrency) || round_width < 1 ||
        round_width > kExpertRoundMaxWidth) {
        throw std::invalid_argument("expert helper lane count or width outside the round bounds");
    }
    return static_cast<std::uint32_t>(lanes * round_width);
}

std::uint32_t ExpertHelper::split_capacity(HelperPipeline pipeline, std::int32_t lanes,
                                           std::int32_t round_width) {
    static_cast<void>(round_capacity(lanes, round_width));
    if (pipeline == HelperPipeline::Disabled) { return 0; }
    if (lanes > kExpertRoundMaxRows) {
        throw std::invalid_argument("expert helper lane count outside the MoE split-round bounds");
    }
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

ExpertHelperCudaView ExpertHelper::cuda_view() const noexcept { return impl_->cuda; }

void ExpertHelper::charge_host_registration(std::size_t bytes) {
    impl_->registered_bytes += bytes;
    // The probe measures one CUDA-pinned registration, so a chunk's cost can differ by page-table
    // rounding; the reserve's allocator headroom absorbs that, and more is a planning error.
    if (impl_->registered_bytes > impl_->registration_reserve_bytes + kHelperHeadroomBytes) {
        throw HipError("expert helper " + impl_->initial.pci + ": registering the RAM pool took " +
                       std::to_string(impl_->registered_bytes) + " bytes of VRAM, more than the " +
                       std::to_string(impl_->registration_reserve_bytes) + " reserved");
    }
}

std::uint64_t ExpertHelper::bank_record_checksum(std::int32_t code, std::size_t bytes) const {
    impl_->require_records();
    impl_->device.bind();
    const HipBuffer out(sizeof(std::uint64_t));
    launch_bank_record_checksum(static_cast<const std::uint64_t*>(impl_->table->data()),
                                impl_->record_count, code, bytes,
                                static_cast<std::uint64_t*>(out.data()), impl_->stream);
    std::uint64_t value = 0;
    hip_copy_to_host(&value, out.data(), sizeof(value), impl_->stream);
    impl_->stream.synchronize();
    return value;
}

std::vector<std::uint64_t> ExpertHelper::bank_table() const {
    impl_->require_records();
    impl_->device.bind();
    std::vector<std::uint64_t> table(impl_->table->size() / sizeof(std::uint64_t));
    hip_copy_to_host(table.data(), impl_->table->data(), impl_->table->size(), impl_->stream);
    impl_->stream.synchronize();
    return table;
}

std::vector<std::uint64_t> ExpertHelper::bank_addresses() const {
    if (!impl_->records) {
        throw std::logic_error("expert helper bank addresses before placement");
    }
    const auto base = reinterpret_cast<std::uintptr_t>(impl_->records->data());
    std::vector<std::uint64_t> addresses(impl_->bank_slots.size(), 0);
    for (std::size_t code = 0; code < addresses.size(); ++code) {
        if (impl_->bank_slots[code].ordinal >= 0) {
            addresses[code] = base + impl_->bank_slots[code].offset;
        }
    }
    return addresses;
}

ExpertHelperMemory ExpertHelper::memory() const noexcept { return impl_->memory; }

HelperRoundSplit ExpertHelper::round_split(std::int32_t rows, std::int32_t width) const noexcept {
    return helper_round_pipelined(impl_->pipeline, rows, width) ? HelperRoundSplit::Halves
                                                                : HelperRoundSplit::Whole;
}

std::uint64_t ExpertHelper::upload_record(std::int32_t index, std::size_t part,
                                          std::span<const std::byte> bytes) {
    const auto at = static_cast<std::size_t>(index);
    if (index < 0 || at >= impl_->bank_slots.size() || impl_->bank_slots[at].ordinal < 0 ||
        !impl_->uploader) {
        throw std::logic_error("expert helper upload of a record with no slot in this bank");
    }
    const Impl::BankSlot& slot   = impl_->bank_slots[at];
    const ExpertRecordParts& all = slot.parts;
    if (part >= all.parts || bytes.size() != all.offsets[part + 1] - all.offsets[part]) {
        throw std::invalid_argument("expert helper upload part outside the record's layout");
    }
    // The loader's worker threads each bind the helper device before their first HIP call.
    impl_->device.bind();
    return impl_->uploader->add(static_cast<std::size_t>(slot.ordinal) * impl_->parts + part, bytes,
                                slot.offset + all.offsets[part]);
}

std::function<void()> ExpertHelper::upload_fence(std::size_t key) {
    if (!impl_->uploader) {
        throw std::logic_error("expert helper upload fence without an upload");
    }
    impl_->uploader->fence(key);
    return [uploader = impl_->uploader.get(), key] { uploader->wait_fence(key); };
}

void ExpertHelper::settle_upload() noexcept {
    if (impl_->uploader) { impl_->uploader->settle(); }
}

void ExpertHelper::finish_upload() {
    if (impl_->records_uploaded || !impl_->uploader) {
        throw std::logic_error("expert helper records uploaded twice");
    }
    impl_->device.bind();
    impl_->finished_upload = impl_->uploader->finish();
    impl_->prepare_bank_check();
    impl_->uploader.reset();
}

ExpertBankCheck* ExpertHelper::bank_check() noexcept {
    return impl_->bank_check ? &*impl_->bank_check : nullptr;
}

void ExpertHelper::begin_service() {
    if (impl_->records_uploaded || !impl_->finished_upload) {
        throw std::logic_error("expert helper service before its upload finished");
    }
    impl_->records_uploaded               = true;
    impl_->serving_free_bytes             = impl_->device.info().free_bytes;
    const ExpertHelperUploadStats& upload = *impl_->finished_upload;
    std::fprintf(stderr,
                 "expert-helper upload records=%zu bytes=%zu record-pass-seconds=%.3f checksum=ok "
                 "free=%zu\n",
                 upload.parts / impl_->parts, upload.bytes, upload.elapsed_seconds,
                 impl_->serving_free_bytes);
}

void ExpertHelper::release_upload() noexcept {
    // The uploader's destructor joins its stream, so the caller may then end the source's
    // registration; HIP owners rebind their device for the join.
    impl_->uploader.reset();
}

bool ExpertHelper::begin_mirror_readback(std::uint64_t bank_address) {
    impl_->require_records();
    if (!impl_->mirror_staging) {
        throw std::logic_error("mirror readback without a readback stream");
    }
    const std::size_t offset = impl_->bank_offset(bank_address, ops::kMoeF3RecordBytes);
    if (impl_->mirror_failed) { throw HipError("expert helper poisoned by a mirror readback"); }
    auto& staging = *impl_->mirror_staging;
    if (staging.state == Impl::MirrorStaging::State::Pending) {
        throw std::logic_error("expert helper mirror readback has not been retired");
    }
    if (!settle_mirror_drain(MirrorReadback::Poll)) { return false; }
    const auto* source = static_cast<const std::byte*>(impl_->records->data()) + offset;
    staging.deadline   = std::chrono::steady_clock::now() + kMirrorReadbackDeadline;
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

ExpertHelper::BankCopyId ExpertHelper::begin_bank_copy(BankCopy direction,
                                                       std::uint64_t bank_address, void* host,
                                                       std::size_t bytes) {
    impl_->require_records();
    const HipStream* const stream = impl_->bank_copy_stream();
    if (stream == nullptr || host == nullptr) {
        throw std::logic_error("expert helper bank copy without a copy stream or host memory");
    }
    if (impl_->mirror_failed) { throw HipError("expert helper poisoned by an x4 copy"); }
    std::byte* const bank =
        static_cast<std::byte*>(impl_->records->data()) + impl_->bank_offset(bank_address, bytes);
    impl_->device.bind();
    auto copy       = std::make_unique<Impl::BulkCopy>();
    copy->id        = BankCopyId{impl_->next_bulk_id++};
    copy->direction = direction;
    copy->deadline  = std::chrono::steady_clock::now() + kMirrorReadbackDeadline;
    // Track before the first DMA: even a failure to record the event must retain its backing.
    impl_->bulk_copies.push_back(std::move(copy));
    Impl::BulkCopy& queued = *impl_->bulk_copies.back();
    try {
        if (direction == BankCopy::ToHost) {
            hip_copy_to_host(host, bank, bytes, *stream);
        } else {
            hip_copy_to_device(bank, host, bytes, *stream);
        }
        queued.done.record(*stream);
        queued.recorded = true;
    } catch (...) {
        impl_->mirror_failed = true;
        throw;
    }
    return queued.id;
}

bool ExpertHelper::bank_copy_done(BankCopyId id) {
    if (impl_->mirror_failed) { throw HipError("expert helper poisoned by an x4 copy"); }
    Impl::BulkCopy& copy = impl_->bulk_copy(id);
    if (!impl_->bulk_copy_finished(copy)) { return false; }
    if (copy.direction == BankCopy::ToHost) { impl_->retire_bulk_copy(id); }
    return true;
}

void ExpertHelper::retire_bank_write(BankCopyId id) {
    const auto& copy = impl_->bulk_copy(id);
    if (copy.direction != BankCopy::ToBank || !copy.finished) {
        throw std::logic_error("expert helper: retire requires a completed bank write");
    }
    impl_->retire_bulk_copy(id);
}

std::uint64_t ExpertHelper::iq_spare_address() const {
    if (impl_->iq_spare_base == 0) { throw std::logic_error("expert helper: no IQ spares"); }
    return impl_->iq_spare_base;
}

void ExpertHelper::verify_iq_bank_update(std::span<const std::uint64_t> before,
                                         std::span<const std::uint64_t> after) {
    if (impl_->iq_spare_base == 0 || before.size() != impl_->record_count ||
        after.size() != before.size()) {
        throw std::logic_error("expert helper: invalid IQ bank publication");
    }
    if (!std::ranges::equal(bank_table(), before)) {
        throw HipError("expert helper: IQ bank does not match the published snapshot");
    }
    for (std::size_t r = 0; r < before.size(); ++r) {
        if (after[r] != 0 && before[r] != after[r]) {
            const auto& parts = impl_->bank_slots[r].parts;
            static_cast<void>(impl_->bank_offset(after[r], parts.offsets.at(parts.parts)));
        }
    }
    impl_->iq_copy_stream->synchronize();
}

void ExpertHelper::publish_iq_bank(std::span<const std::uint64_t> before,
                                   std::span<const std::uint64_t> after) {
    for (std::size_t r = 0; r < before.size(); ++r) {
        if (before[r] != after[r]) {
            write_bank_entry(static_cast<std::int32_t>(r), after[r], std::nullopt);
        }
    }
    impl_->stream.synchronize();
}

void ExpertHelper::write_bank_entry(std::int32_t code, std::uint64_t bank_address,
                                    std::optional<BankCopyId> after) {
    impl_->require_records();
    if (code < 0 || static_cast<std::size_t>(code) >= impl_->entry_tags.size()) {
        throw std::logic_error("expert helper bank entry of an unknown record");
    }
    const auto at = static_cast<std::size_t>(code);
    if (bank_address != 0) {
        const ExpertRecordParts& parts = impl_->bank_slots[at].parts;
        static_cast<void>(impl_->bank_offset(bank_address, parts.offsets.at(parts.parts)));
    }
    const std::uint64_t entry = bank_address == 0 ? 0 : bank_address | impl_->entry_tags[at];
    impl_->device.bind();
    if (after) {
        Impl::BulkCopy& copy = impl_->bulk_copy(*after);
        if (copy.direction != BankCopy::ToBank || !copy.finished) {
            throw std::logic_error("a bank entry follows only a completed copy into the bank");
        }
        copy.done.wait(impl_->stream);
    }
    write_expert_bank_entry(static_cast<std::uint64_t*>(impl_->table->data()), impl_->record_count,
                            code, entry, impl_->stream);
    if (after) { impl_->retire_bulk_copy(*after); }
}

std::int32_t ExpertHelper::bulk_copies_in_flight() const noexcept {
    const auto* staging = impl_->mirror_staging.get();
    const bool readback = staging != nullptr && staging->state != Impl::MirrorStaging::State::Idle;
    return static_cast<std::int32_t>(impl_->bulk_copies.size()) + (readback ? 1 : 0);
}

void ExpertHelper::inject_bulk_copy_fault(BulkCopyFault fault, std::chrono::microseconds hold) {
    impl_->require_records();
    switch (fault) {
    case BulkCopyFault::Hold: {
        const HipStream* const stream = impl_->bank_copy_stream();
        if (stream == nullptr || hold.count() <= 0) {
            throw std::logic_error("a copy-stream hold needs the copy stream and a duration");
        }
        const auto ticks = static_cast<std::uint64_t>(static_cast<double>(hold.count()) *
                                                      impl_->wall_clock_ticks_per_us);
        hold_stream(*stream, ticks);
        break;
    }
    case BulkCopyFault::Expiry:
        for (const auto& copy : impl_->bulk_copies) {
            copy->deadline          = std::chrono::steady_clock::now();
            copy->deadline_injected = true;
        }
        break;
    case BulkCopyFault::Failure:
        impl_->injected_copy_failure = true;
        break;
    }
}

void ExpertHelper::inject_round_hold(RoundHold stream, std::chrono::microseconds hold) {
    if (hold.count() <= 0) { throw std::invalid_argument("a round hold needs a duration"); }
    const auto ticks = static_cast<std::uint64_t>(static_cast<double>(hold.count()) *
                                                  impl_->wall_clock_ticks_per_us);
    hold_stream(stream == RoundHold::Import ? impl_->stream : impl_->prefill_response_stream,
                ticks);
}

bool ExpertHelper::drain_bulk_copies() noexcept {
    impl_->device.bind();
    return impl_->bulk_copies_settled();
}

bool ExpertHelper::settle_mirror_drain(MirrorReadback mode) {
    return !impl_->mirror_staging ||
           impl_->mirror_staging->state != Impl::MirrorStaging::State::Draining ||
           impl_->finish_mirror_readback(mode);
}

std::uint64_t ExpertHelper::start_round(std::int32_t rows, std::int32_t width,
                                        HelperRoundSplit split) {
    impl_->require_records();
    if (rows < 1 || rows > impl_->lanes || width < 1 || width > impl_->round_width ||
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
    impl_->round_tokens = tokens;
    impl_->round_first_tokens = first;
    impl_->round_sequence     = sequence;
    impl_->launch_pending     = true;
    return sequence;
}

void ExpertHelper::launch_round() {
    if (!impl_->launch_pending) {
        throw std::logic_error("expert helper launch outside a started, unlaunched decode round");
    }
    impl_->launch_pending = false;
    impl_->device.bind();
    impl_->execution->launch(impl_->round_tokens, impl_->round_first_tokens);
}

bool ExpertHelper::join_helper_streams() noexcept { return impl_->mailbox.join_helper_streams(); }

void ExpertHelper::finish_round() {
    impl_->launch_pending = false;
    try {
        impl_->device.bind();
        impl_->mailbox.finish();
        // The stream is already joined; retire the execution's pending event for the next round.
        impl_->execution->join();
        if (impl_->prefill_trace && impl_->prefill_requests != 0) {
            impl_->prefill_trace->append_settled(impl_->prefill_requests,
                                                 impl_->shape.geometry.routes);
        }
        impl_->prefill_requests = 0;
        impl_->report_service_memory();
    } catch (...) {
        cancel_and_drain();
        throw;
    }
}

JoinedA8Packet ExpertHelper::joined_a8_packet(std::uint32_t layer) const {
    const auto& geometry = impl_->shape.geometry;
    if (layer >= geometry.layers) {
        throw std::invalid_argument("expert helper request layer outside the ring");
    }
    if (impl_->shape.moe || impl_->round_tokens == 0 || impl_->round_first_tokens != 0) {
        throw std::logic_error("expert helper packet inspection requires an unsplit A8 round");
    }
    check_failure();
    const auto& view = impl_->mailbox.host_view(ExpertDecodeRing::Primary);
    const auto& slot = view.slots[layer];
    const auto word  = slot.request->word;
    if (expert_decode_sequence(word) != impl_->round_sequence ||
        !expert_decode_packet_valid(word, layer, impl_->round_tokens)) {
        throw HipError("invalid joined expert helper request packet");
    }
    const std::size_t compact = expert_decode_compact(word);
    if (compact != 0 && slot.response->word != word) {
        throw HipError("invalid joined expert helper response packet");
    }
    const auto hidden = geometry.result_bytes / sizeof(ExpertDecodeResult);
    return {
        .extent  = impl_->round_tokens,
        .codes   = {static_cast<const std::int8_t*>(slot.activations), compact * hidden},
        .scales  = {static_cast<const float*>(expert_slot_scales(slot.activations, view.capacity)),
                    compact * (geometry.scale_bytes / sizeof(float))},
        .ids     = {static_cast<const std::int32_t*>(slot.ids), compact * geometry.routes},
        .weights = {static_cast<const float*>(slot.weights), compact * geometry.routes},
        .partial = {static_cast<const ExpertDecodeResult*>(slot.partial), compact * hidden}};
}

const IqHelperBank& ExpertHelper::iq_decode_bank(std::uint32_t layer) const {
    impl_->require_records();
    check_failure();
    return impl_->execution->iq_decode_bank(layer);
}

void ExpertHelper::read_iq_record(std::size_t record, std::span<std::byte> pinned_output) const {
    impl_->require_records();
    check_failure();
    const auto& slot = impl_->bank_slots.at(record);
    if (impl_->shape.moe || slot.ordinal < 0 ||
        pinned_output.size() != slot.parts.offsets[slot.parts.parts]) {
        throw std::invalid_argument(
            "expert helper diagnostic: readback must name one exact resident IQ record");
    }
    impl_->device.bind();
    const auto* table     = static_cast<const std::uint64_t*>(impl_->table->data());
    std::uint64_t address = 0;
    hip_copy_to_host(&address, table + record, sizeof(address), impl_->stream);
    impl_->stream.synchronize();
    const auto* resident = static_cast<const std::byte*>(impl_->records->data()) + slot.offset;
    if (address != reinterpret_cast<std::uintptr_t>(resident)) {
        throw HipError("expert helper diagnostic: resident IQ address mismatch");
    }
    hip_copy_to_host(pinned_output.data(), resident, pinned_output.size(), impl_->stream);
    impl_->stream.synchronize();
}

bool ExpertHelper::damageable_iq_record(std::size_t record) const {
    impl_->require_records();
    const auto& slot = impl_->bank_slots.at(record);
    if (impl_->shape.moe || slot.ordinal < 0) { return false; }
    // Every codec's down plane has its own size.
    using ops::IqExpertCodec;
    const std::size_t bytes = slot.parts.offsets[2] - slot.parts.offsets[1];
    return std::ranges::any_of(
        std::array{IqExpertCodec::Iq1M, IqExpertCodec::Iq2Xxs, IqExpertCodec::Iq2Xs},
        [bytes](IqExpertCodec codec) {
            return bytes == static_cast<std::size_t>(ops::iq_down_plane_bytes(codec));
        });
}

std::vector<std::byte> ExpertHelper::damage_iq_record(std::size_t record, std::uint16_t pattern) {
    if (!damageable_iq_record(record)) {
        throw std::invalid_argument("expert helper: the record has no FP16 down scales here");
    }
    const auto& slot = impl_->bank_slots[record];
    const auto* down =
        static_cast<const std::byte*>(impl_->records->data()) + slot.offset + slot.parts.offsets[1];
    const std::size_t bytes = slot.parts.offsets[2] - slot.parts.offsets[1];
    impl_->device.bind();
    const HipPinnedBuffer staging(bytes);
    hip_copy_to_host(staging.data(), down, bytes, impl_->stream);
    impl_->stream.synchronize();
    const std::span plane(static_cast<const std::byte*>(staging.data()), bytes);
    std::vector<std::byte> previous(plane.begin(), plane.end());
    const std::vector<std::uint16_t> damaged(bytes / sizeof(pattern), pattern);
    restore_iq_record(record, std::as_bytes(std::span(damaged)));
    return previous;
}

void ExpertHelper::restore_iq_record(std::size_t record, std::span<const std::byte> down) {
    impl_->require_records();
    const auto& slot = impl_->bank_slots.at(record);
    if (impl_->shape.moe || slot.ordinal < 0 ||
        down.size() != slot.parts.offsets[2] - slot.parts.offsets[1]) {
        throw std::invalid_argument("expert helper: not the down plane of a resident IQ record");
    }
    impl_->device.bind();
    const HipPinnedBuffer staging(down.size());
    std::ranges::copy(down, static_cast<std::byte*>(staging.data()));
    hip_copy_to_device(static_cast<std::byte*>(impl_->records->data()) + slot.offset +
                           slot.parts.offsets[1],
                       staging.data(), down.size(), impl_->stream);
    impl_->stream.synchronize();
}

RoundSides ExpertHelper::round_sides(RoundShape shape, const ExpertCudaRoundTimes& cuda,
                                     const TailDemand& tail, float replay_ms,
                                     RoundEnds previous) const noexcept {
    // The joined-boundary readers below cannot throw once the mailbox is drained.
    const auto geometry = impl_->shape.geometry;
    const bool joined   = impl_->mailbox.drained() && impl_->round_tokens != 0 && shape.rows > 0 &&
                          shape.width > 0 &&
                          impl_->round_tokens == std::int64_t{shape.rows} * shape.width &&
                          shape.split == (impl_->round_first_tokens != 0);
    // Each ring's request word names its packet's columns and compact count. In both families
    // the route plane holds nonnegative ids for helper records and -1 for routes kept local.
    // A stale sequence, Failed word or wrong packet width cannot belong to a completed round.
    LayerPackets packets{};
    bool headers_valid      = joined;
    const std::size_t rings = shape.split ? 2 : 1;
    for (std::size_t ring = 0; joined && ring < rings; ++ring) {
        const ExpertMailboxView& view =
            impl_->mailbox.host_view(static_cast<ExpertDecodeRing>(ring));
        for (std::size_t layer = 0; layer < geometry.layers; ++layer) {
            const std::uint64_t word = view.slots[layer].request->word;
            const std::uint32_t columns =
                expert_packet_tokens(static_cast<ExpertDecodeRing>(ring), impl_->round_tokens,
                                     impl_->round_first_tokens);
            const std::uint32_t compact = expert_decode_compact(word);
            if (expert_decode_sequence(word) != impl_->round_sequence ||
                !expert_decode_packet_valid(word, static_cast<std::uint32_t>(layer), columns)) {
                headers_valid = false;
                continue;
            }
            const std::span<const std::int32_t> ids(
                static_cast<const std::int32_t*>(view.slots[layer].ids),
                std::size_t{compact} * geometry.routes);
            packets[ring][layer] = {.columns = columns,
                                    .tokens  = compact,
                                    .routes  = static_cast<std::uint32_t>(std::ranges::count_if(
                                        ids, [](std::int32_t id) { return id >= 0; }))};
        }
    }
    const auto route = impl_->mailbox.cuda_view(ExpertDecodeRing::Primary).import_route;
    if (!headers_valid) {
        return invalid_helper_round(shape, packets, tail, geometry, replay_ms, previous, route);
    }
    return helper_round_sides(cuda, impl_->mailbox.hip_round_times(), packets, tail, geometry,
                              shape, impl_->round_first_tokens, impl_->wall_clock_ticks_per_us,
                              replay_ms, previous, route);
}

std::uint64_t ExpertHelper::begin_prefill_round(std::uint32_t requests) {
    impl_->require_records();
    if (auto* trace = impl_->prefill_trace.get()) {
        if (requests > trace->packets.size()) {
            throw std::invalid_argument("expert prefill round exceeds the trace ring");
        }
        trace->submitted = 0;
    }
    impl_->device.bind();
    const auto sequence = impl_->mailbox.begin_prefill(requests, impl_->cuda_queue, impl_->stream,
                                                       impl_->prefill_response_stream);
    impl_->prefill_requests = requests;
    impl_->round_tokens     = 0;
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
    if (auto* trace = impl_->prefill_trace.get()) {
        if (shape.request != trace->submitted) {
            throw std::logic_error("expert prefill trace requires ordered submissions");
        }
        const auto round = impl_->mailbox.host_prefill_view().control->sequence;
        impl_->execution->launch_prefill(shape, round, &trace->packets[shape.request]);
        ++trace->submitted;
    } else {
        impl_->execution->launch_prefill(shape);
    }
}

void ExpertHelper::trace_prefill(std::vector<PrefillDmaTrace>& sink) {
    impl_->prefill_trace =
        std::make_unique<PrefillTraceRing>(sink, impl_->mailbox.host_prefill_view());
}

const PrefillDmaTrace& ExpertHelper::latest_prefill_submission() const {
    const auto* trace = impl_->prefill_trace.get();
    if (trace == nullptr || trace->submitted == 0 || impl_->prefill_requests == 0) {
        throw std::logic_error("no traced submission in the active prefill round");
    }
    return trace->packets[trace->submitted - 1];
}

bool ExpertHelper::mixed_prefill(std::uint32_t layer) const {
    return impl_->execution->mixed_prefill(layer);
}

std::span<const std::int32_t> ExpertHelper::witness_prefill_work(const PrefillDmaTrace& packet) {
    const auto view = impl_->mailbox.host_prefill_view();
    if (packet.round != view.control->sequence || packet.shape.request >= impl_->prefill_requests ||
        packet.slot != packet.shape.request % kExpertPrefillRing) {
        throw std::logic_error("expert prefill witness is not in the active round");
    }
    impl_->device.bind();
    impl_->prefill_response_stream.synchronize();
    check_failure();
    const auto& slot  = view.slots[packet.slot];
    const auto ticket = expert_prefill_ticket(packet.round, packet.shape.request);
    const auto work   = [&](ExpertWireHeader& header) {
        return std::atomic_ref(header.sequence).load(std::memory_order_acquire) == ticket &&
               prefill_work_header(header, ticket, packet.shape);
    };
    if (!work(*slot.request) || !work(*slot.response)) {
        throw HipError("expert prefill witness did not publish the expected Work ticket");
    }
    return {static_cast<const std::int32_t*>(slot.ids),
            std::size_t{packet.shape.tokens} * view.geometry.routes};
}

void ExpertHelper::collect_prefill(const ExpertPrefillShape& shape, void* result,
                                   std::uint64_t* wait_ns) {
    if (shape.request >= impl_->prefill_requests) {
        throw std::logic_error("expert helper prefill request exceeds the round's declared count");
    }
    const auto* trace = impl_->prefill_trace.get();
    expert_mailbox_cuda_prefill_acquire(
        impl_->mailbox.cuda_prefill_view(), shape, result, impl_->cuda_queue, wait_ns,
        trace == nullptr ? ExpertPrefillCapture{}
                         : trace->entry(trace->device_alias, shape.request));
}

void ExpertHelper::seal_prefill_round() {
    impl_->device.bind();
    impl_->execution->seal_prefill_round();
}

void ExpertHelper::check_failure() const {
    if (impl_->mirror_failed) {
        throw HipError("expert helper poisoned by a mirror readback or bank copy");
    }
    const auto error = impl_->mailbox.failure();
    if (error.code != ExpertWireError::None) {
        throw HipError("expert helper poisoned sequence=" + std::to_string(error.sequence) +
                       " layer=" + std::to_string(error.layer) +
                       " side=" + std::to_string(static_cast<unsigned>(error.side)) +
                       " code=" + std::to_string(static_cast<unsigned>(error.code)));
    }
}

ExpertWireFailure ExpertHelper::wire_failure() const { return impl_->mailbox.failure(); }

ExpertWireError ExpertHelper::settled_error() const noexcept {
    return impl_->mailbox.settled_error();
}

std::chrono::microseconds ExpertHelper::import_wait(std::uint32_t layer) const {
    if (layer >= impl_->shape.geometry.layers) {
        throw std::invalid_argument("expert helper import stamp layer outside the ring");
    }
    const auto& stamps = impl_->mailbox.hip_round_times()
                             .hip[static_cast<std::size_t>(ExpertDecodeRing::Primary)][layer];
    const std::uint64_t ticks = stamps.import_acquired > stamps.import_start
                                    ? stamps.import_acquired - stamps.import_start
                                    : 0;
    return std::chrono::microseconds{
        static_cast<std::int64_t>(static_cast<double>(ticks) / impl_->wall_clock_ticks_per_us)};
}

void ExpertHelper::cancel_round() noexcept { impl_->mailbox.cancel(); }

void ExpertHelper::abort_round(ExpertHostAbort cause) noexcept { impl_->mailbox.abort(cause); }

bool ExpertHelper::drained() const noexcept { return impl_->mailbox.drained(); }

bool ExpertHelper::round_poisoned() const noexcept { return impl_->mailbox.poisoned(); }

void ExpertHelper::cancel_and_drain() noexcept {
    impl_->prefill_requests = 0;
    impl_->launch_pending   = false;
    impl_->mailbox.cancel_and_drain();
    if (impl_->execution && impl_->mailbox.drained()) { impl_->execution->retire_joined_round(); }
}
} // namespace ninfer::runtime::expert_offload
