#include "targets/mistral5/impl/runtime/expert_helper.h"

#include "targets/mistral5/impl/runtime/expert_helper_device.h"

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/device_copy.h"
#include "core/expert_mailbox.h"
#include "core/expert_record_checksum.h"
#include "core/hip_device.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

static_assert(static_cast<std::int32_t>(kHelperLayers) == Geometry::moe_blocks &&
                  kHelperMoe == Geometry::moe,
              "the helper serves the trunk's MoE layers at the leaf's expert geometry");

constexpr std::size_t kExperts = static_cast<std::size_t>(Geometry::moe.experts);
constexpr std::size_t kTrunk   = static_cast<std::size_t>(kTrunkRecords);
static_assert(kMaxRoundColumns <= static_cast<std::int32_t>(kHelperRoundTokens),
              "every round the Program forms fits the helper's narrow route");
constexpr std::size_t kRecordBytes = Geometry::moe.record_bytes(Geometry::moe.base_codec());
constexpr std::int32_t kHidden     = Geometry::moe.hidden;
constexpr std::int32_t kTopK       = Geometry::moe.top_k;

// Free helper memory kept beside the measured overhead: allocator rounding, and what no startup
// step exercises.
constexpr std::size_t kHeadroomBytes = std::size_t{32} << 20;
// The bank is one allocation. The R9700 refuses one above about its total memory less 700 MB even
// when that much is free (Flash-Next's helper found the limit); a fixed margin also keeps the
// number of records the same from start to start.
constexpr std::size_t kUnallocatableBytes = std::size_t{768} << 20;
// A checksum kernel's result per record.
constexpr std::size_t kUploadCheckBytes = kTrunk * sizeof(std::uint64_t);

void require(bool condition, const char* what) {
    if (!condition) { throw std::invalid_argument(std::string("expert helper: ") + what); }
}

const ExpertHelperOptions& validated(const ExpertHelperOptions& options) {
    // First of all: the driver reads these settings at the first HIP call.
    require_hip_driver_memory();
    require(
        !options.round_tokens.empty() &&
            std::ranges::all_of(options.round_tokens,
                                [](std::uint32_t t) { return t >= 1 && t <= kHelperRoundTokens; }),
        "every round needs 1 to 48 columns");
    require(options.prefill_tokens >= 1 && options.prefill_tokens <= kHelperPrefillMaxTokens,
            "a prefill sub-chunk has 1 to 4096 columns");
    require(options.matrix_scales.size() == kTrunk * 3, "the matrix scales need [28][512][3]");
    return options;
}

// The ring's tokens per entry: the grouped helper route needs at least kHelperPrefillMinTokens.
std::uint32_t ring_tokens(std::uint32_t prefill_tokens) {
    return std::max(prefill_tokens, kHelperPrefillMinTokens);
}

// A round's operands on the RTX 5090, one set for every layer in stream order: the compact planes
// are the sources of the request copy, the sums the destination of the answer.
struct RoundPanels {
    Tensor routed_local;    // I32 [16]: the partition's copy of its local set, read by nobody
    Tensor compact_map;     // I32 [C]
    Tensor compact_count;   // I32 [1]
    Tensor compact_x;       // BF16 [768,C]
    Tensor compact_ids;     // I32 [10,C]
    Tensor compact_weights; // FP32 [10,C]
    Tensor sums;            // FP32 [768,C]
};

// A prefill's. A link copy runs beside the next sub-chunk's split, so each ring entry has its own
// route planes.
struct PrefillPanels {
    std::array<Tensor, kHelperPrefillEntries> ids;     // I32 [10,P]
    std::array<Tensor, kHelperPrefillEntries> weights; // FP32 [10,P]
    // FP32 [768,P] each: the answers, in the buffer of their sub-chunk.
    std::array<Tensor, ExpertHelpers::kPrefillAnswers> sums;
};

// Each lays its panels out through allocate(dtype, shape); panel_bytes sums the same calls.
template <class Allocate>
RoundPanels lay_out_round(std::uint32_t capacity, Allocate&& allocate) {
    const auto c = static_cast<std::int32_t>(capacity);
    RoundPanels panels;
    panels.routed_local    = allocate(DType::I32, {ops::kMoeExpertMaskWords});
    panels.compact_map     = allocate(DType::I32, {c});
    panels.compact_count   = allocate(DType::I32, {1});
    panels.compact_x       = allocate(DType::BF16, {kHidden, c});
    panels.compact_ids     = allocate(DType::I32, {kTopK, c});
    panels.compact_weights = allocate(DType::FP32, {kTopK, c});
    panels.sums            = allocate(DType::FP32, {kHidden, c});
    return panels;
}

template <class Allocate>
PrefillPanels lay_out_prefill(std::uint32_t tokens, Allocate&& allocate) {
    const auto p = static_cast<std::int32_t>(tokens);
    PrefillPanels panels;
    for (std::size_t entry = 0; entry < kHelperPrefillEntries; ++entry) {
        panels.ids.at(entry)     = allocate(DType::I32, {kTopK, p});
        panels.weights.at(entry) = allocate(DType::FP32, {kTopK, p});
    }
    for (Tensor& sums : panels.sums) { sums = allocate(DType::FP32, {kHidden, p}); }
    return panels;
}

template <class LayOut>
std::size_t panel_bytes(LayOut&& lay_out) {
    std::size_t bytes = 0;
    static_cast<void>(lay_out([&bytes](DType dtype, std::initializer_list<std::int32_t> shape) {
        // A null view knows its size; DeviceArena aligns every allocation to 256 bytes.
        Tensor view(nullptr, dtype, shape);
        bytes += (view.bytes() + 255) / 256 * 256;
        return view;
    }));
    return bytes;
}

// Allocates from `arena` as a lay-out expects.
auto allocate_from(DeviceArena& arena) {
    return [&arena](DType dtype, std::initializer_list<std::int32_t> shape) {
        return arena.alloc(dtype, shape);
    };
}

// The link of the rounds: a mailbox, queue and program of its own, so that a round and a prefill
// can be in flight at once.
struct RoundLink {
    RoundLink(std::vector<std::uint32_t> round_tokens, HipStreamPriority priority, bool measure)
        : stream(priority), widths(std::move(round_tokens)), capacity(std::ranges::max(widths)),
          storage(panel_bytes([&](auto&& allocate) { return lay_out_round(capacity, allocate); })),
          panels(lay_out_round(capacity, allocate_from(storage))),
          mailbox(kHelperGeometry, capacity, 0, {}, ExpertImportRoute::Mapped),
          view(mailbox.cuda_view(ExpertDecodeRing::Primary)) {
        if (!measure) { return; }
        times.emplace();
        CUDA_CHECK(cudaMemset(times->device.p, 0, times->device.bytes));
        view.cuda_times = static_cast<ExpertCudaRoundTimes*>(times->device.p);
    }

    // Queued behind the round's last receive: the stamps of its packets. A kernel writes them,
    // because a copy engine may be busy with a chat's capture to host RAM.
    void fetch_times(cudaStream_t receives) {
        if (!times) { return; }
        const std::size_t bytes = times->host.size();
        copy_device_rows_async(times->host.data(), bytes, times->device.p, bytes, bytes, 1,
                               receives);
        fetched = true;
    }

    // After the join of the round.
    void read_waits() {
        measured = std::exchange(fetched, false);
        if (!measured) { return; }
        const auto* const packets = static_cast<const ExpertCudaPacketTimes*>(times->host.data());
        for (std::size_t layer = 0; layer < waits_us.size(); ++layer) {
            const ExpertCudaPacketTimes& packet = packets[layer];
            waits_us.at(layer) =
                static_cast<float>(packet.acquire_end - packet.acquire_start) * 1e-3F;
        }
    }

    HipStream stream;
    std::vector<std::uint32_t> widths; // the round widths with a graph
    std::uint32_t capacity;
    DeviceArena storage;
    RoundPanels panels;
    ExpertMailbox mailbox;
    ExpertMailboxView view;

    // The stamps that the view's kernels write, and their host copy.
    struct Times {
        DeviceBuffer device{sizeof(ExpertCudaRoundTimes)};
        PinnedHostBuffer host{Geometry::moe_blocks * sizeof(ExpertCudaPacketTimes)};
    };

    std::optional<Times> times;
    std::array<float, Geometry::moe_blocks> waits_us{}; // of the last finished round, if measured
    bool fetched  = false;                              // the open round's stamps
    bool measured = false;
    // Its queued work reads the bank, the tables and the mailbox: destroyed before them.
    std::unique_ptr<ExpertRoundExecution> execution;
    bool open            = false;
    std::uint32_t tokens = 0; // columns of the open round
};

// The link of the prefill rounds. Its mailbox has a decode ring of one column, the least there is.
struct PrefillLink {
    explicit PrefillLink(std::uint32_t ring_columns)
        : tokens(ring_columns),
          storage(panel_bytes([&](auto&& allocate) { return lay_out_prefill(tokens, allocate); })),
          panels(lay_out_prefill(tokens, allocate_from(storage))),
          mailbox(kHelperGeometry, 1, 0, {.tokens = tokens, .entries = kHelperPrefillEntries},
                  ExpertImportRoute::Mapped),
          view(mailbox.cuda_prefill_view()) {}

    HipStream stream, response_stream;
    std::uint32_t tokens; // of a ring entry
    DeviceArena storage;
    PrefillPanels panels;
    ExpertMailbox mailbox;
    ExpertPrefillView view;
    std::unique_ptr<ExpertPrefillExecution> execution; // as RoundLink's
    bool open                = false;
    cudaStream_t answers     = nullptr; // of the open round
    std::uint32_t sub_chunks = 0;       // of the open round

    // Joins the open round's answers and forgets their stream; nothing to do without one. Every
    // queued answer belongs to a queued request, which the helper serves even after a
    // cancellation. The helper's streams are joined first, because that aborts a failed round and
    // so ends the waits for answers that will not come.
    [[nodiscard]] cudaError_t join_answers() noexcept {
        cudaStream_t const queue = std::exchange(answers, nullptr);
        if (queue == nullptr) { return cudaSuccess; }
        static_cast<void>(mailbox.join_helper_streams());
        return cudaStreamSynchronize(queue);
    }

    [[nodiscard]] ExpertPrefillShape shape(std::uint32_t layer, std::uint32_t sub_chunk,
                                           std::uint32_t columns) const {
        require(layer < kHelperLayers && sub_chunk < sub_chunks, "prefill layer or sub-chunk");
        return {.request = layer * sub_chunks + sub_chunk,
                .layer   = layer,
                .tokens  = columns,
                .form    = expert_prefill_a16(kHelperGeometry)};
    }
};

// A run of helper records that lie next to each other in the artifact and in the bank.
struct RecordRun {
    std::size_t first   = 0; // record number
    std::size_t ordinal = 0; // of the first record in the bank
    std::size_t count   = 0;
};

} // namespace

class ExpertHelper::BankReader final : public ExpertBankReader {
public:
    explicit BankReader(const Impl& helper) : helper_(helper) {}

    [[nodiscard]] const std::byte* buffer(std::size_t buffer) const override {
        return position(buffer);
    }

    void read(std::size_t buffer, std::int32_t record) override;

    [[nodiscard]] bool arrived(std::size_t buffer) override { return copied_.at(buffer).ready(); }

    void synchronize() const { stream_.synchronize(); }

private:
    [[nodiscard]] std::byte* position(std::size_t buffer) const {
        if (buffer >= kExpertBankCopies) {
            throw std::out_of_range("expert helper: no such buffer for a bank record");
        }
        return static_cast<std::byte*>(host_.data()) + buffer * kRecordBytes;
    }

    const Impl& helper_;
    // Pinned for both cards, so that neither copy goes through a buffer of its runtime.
    PinnedHostBuffer host_{kExpertBankCopies * kRecordBytes, artifact::Reader::direct_io_alignment};
    HipHostRegistration registration_{host_.data(), host_.size()};
    std::array<HipEvent, kExpertBankCopies> copied_;
    HipStream stream_;
};

struct ExpertHelper::Impl {
    HipDevice device;
    ExpertHelperMemory memory{.free_at_start_bytes = device.info().free_bytes};
    HipBuffer table, scales;
    std::optional<HipBuffer> bank;
    // Their queued work reads the bank and the tables: destroyed before them. The prefill's also
    // reads the busy word of the rounds.
    RoundLink rounds;
    PrefillLink prefill;
    std::unique_ptr<BankReader> reader; // null without bank reads
    std::int64_t record_limit = 0;
    bool loaded               = false;

    std::vector<std::int32_t> bank_position; // per trunk record, or -1

    // The bank check, on the rounds' stream: each bank record's checksum as read from the artifact,
    // the pass's next record and the records whose device checksums are on their way to
    // check_results.
    std::vector<std::uint64_t> checksums;
    std::vector<std::int64_t> bank_order; // the record at each bank position
    std::size_t check_next  = 0;
    std::size_t check_count = 0;
    HipBuffer check_device{kCheckRecords * sizeof(std::uint64_t)};
    HipPinnedBuffer check_results{kCheckRecords * sizeof(std::uint64_t)};
    HipEvent checked;

    explicit Impl(const ExpertHelperOptions& options)
        : device(options.pci), table(kTrunk * sizeof(std::uint64_t)),
          scales(options.matrix_scales.size_bytes()),
          rounds(options.round_tokens,
                 options.prefill_yields ? HipStreamPriority::High : HipStreamPriority::Normal,
                 options.round_waits),
          prefill(ring_tokens(options.prefill_tokens)) {}

    [[nodiscard]] ExpertMailbox& mailbox(ExpertTraffic traffic) noexcept {
        return traffic == ExpertTraffic::Prefill ? prefill.mailbox : rounds.mailbox;
    }

    // Marks the traffic's round as over for the calls that need an open one.
    void close(ExpertTraffic traffic) noexcept {
        (traffic == ExpertTraffic::Prefill ? prefill.open : rounds.open) = false;
    }

    [[nodiscard]] std::string record_name(std::size_t position) const {
        const std::int64_t record = bank_order.at(position);
        return "expert " + std::to_string(record % Geometry::moe.experts) + " of MoE layer " +
               std::to_string(record / Geometry::moe.experts);
    }

    static void require_open(bool open) {
        if (!open) { throw std::logic_error("expert helper: the call needs its open round"); }
    }

    void require_ready(bool open) const {
        if (!loaded) {
            throw std::logic_error("expert helper: a round before the bank was loaded");
        }
        if (open) { throw std::logic_error("expert helper: the previous round was not finished"); }
    }
};

std::size_t ExpertHelper::primary_bytes(std::uint32_t round_capacity,
                                        std::uint32_t prefill_tokens) {
    return panel_bytes([&](auto&& allocate) { return lay_out_round(round_capacity, allocate); }) +
           panel_bytes([&](auto&& allocate) {
               return lay_out_prefill(ring_tokens(prefill_tokens), allocate);
           });
}

ExpertHelper::ExpertHelper(const ExpertHelperOptions& options, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(validated(options))) {
    Impl& self = *impl_;
    qualify_expert_mailbox(self.rounds.mailbox, stream, self.rounds.stream);
    qualify_expert_mailbox(self.prefill.mailbox, stream, self.prefill.stream);

    // The graphs keep the addresses of the tables, whose contents load() writes.
    const HipStream& queue = self.rounds.stream;
    hip_zero(self.table.data(), self.table.size(), queue);
    hip_copy_to_device(self.scales.data(), options.matrix_scales.data(), self.scales.size(), queue);
    queue.synchronize();
    ExpertHelperBanks banks{};
    for (std::size_t layer = 0; layer < banks.size(); ++layer) {
        banks.at(layer) = {
            .records = static_cast<const std::uint64_t*>(self.table.data()) + layer * kExperts,
            .matrix_scales = static_cast<const float*>(self.scales.data()) + layer * kExperts * 3};
    }
    self.rounds.execution = std::make_unique<ExpertRoundExecution>(
        self.rounds.mailbox.hip_view(ExpertDecodeRing::Primary), banks, options.round_tokens,
        self.rounds.stream);
    self.prefill.execution = std::make_unique<ExpertPrefillExecution>(
        self.prefill.mailbox.hip_prefill_view(), banks,
        options.prefill_yields ? self.rounds.execution->busy() : nullptr, self.prefill.stream,
        self.prefill.response_stream);

    // Before the measurement: its queue and the registration take memory of the card.
    if (options.bank_reads) { self.reader = std::make_unique<BankReader>(self); }

    const HipDeviceInfo now     = self.device.info();
    const std::size_t requested = self.rounds.execution->device_bytes() +
                                  self.prefill.execution->device_bytes() + self.table.size() +
                                  self.scales.size();
    if (now.free_bytes > self.memory.free_at_start_bytes ||
        self.memory.free_at_start_bytes - now.free_bytes < requested) {
        throw HipError("expert helper " + now.pci +
                       ": another process released memory while this one measured its own");
    }
    self.memory.overhead_bytes = self.memory.free_at_start_bytes - now.free_bytes;
    self.memory.mailbox_bytes  = self.rounds.mailbox.bytes() + self.prefill.mailbox.bytes();
    const std::size_t kept     = kHeadroomBytes + kUploadCheckBytes;
    const std::size_t space =
        std::min(now.free_bytes > kept ? now.free_bytes - kept : 0,
                 now.total_bytes > kUnallocatableBytes ? now.total_bytes - kUnallocatableBytes : 0);
    self.record_limit = static_cast<std::int64_t>(space / kRecordBytes);
}

ExpertHelper::~ExpertHelper() {
    cancel_and_drain(ExpertTraffic::Decode);
    cancel_and_drain(ExpertTraffic::Prefill);
    // Neither a step of the bank check nor a bank read is part of a round.
    try {
        if (impl_->check_count != 0) { impl_->rounds.stream.synchronize(); }
        if (impl_->reader) { impl_->reader->synchronize(); }
    } catch (...) { std::terminate(); }
}

std::int64_t ExpertHelper::bank_records() const noexcept { return impl_->record_limit; }

const ExpertHelperMemory& ExpertHelper::memory() const noexcept { return impl_->memory; }

void ExpertHelper::load(const ExpertRecordFile& file, const mistral5::ExpertPlacement& placement,
                        mistral5::ExpertHome home) {
    Impl& self = *impl_;
    if (self.bank) { throw std::logic_error("expert helper: the bank is loaded once"); }
    require(helper_of(home).has_value(), "the home of a bank is a helper");
    require(placement.home.size() >= kTrunk &&
                file.range.bytes == static_cast<std::uint64_t>(kRoutedRecords) * kRecordBytes,
            "the placement and the record file must cover every record");

    // Bank order is record order, so records that follow each other in the file do in the bank.
    std::vector<RecordRun> runs;
    std::size_t records = 0;
    for (std::size_t record = 0; record < kTrunk; ++record) {
        if (placement.home[record] != home) { continue; }
        if (runs.empty() || runs.back().first + runs.back().count != record) {
            runs.push_back({.first = record, .ordinal = records, .count = 0});
        }
        ++runs.back().count;
        self.bank_order.push_back(static_cast<std::int64_t>(record));
        ++records;
    }
    require(records != 0 && static_cast<std::int64_t>(records) <= self.record_limit,
            "the records at home on the helper must fit its bank, and there must be one");

    const auto started     = std::chrono::steady_clock::now();
    const HipStream& queue = self.rounds.stream;
    self.device.bind();
    self.bank.emplace(records * kRecordBytes);
    auto* const bank = static_cast<std::byte*>(self.bank->data());
    std::vector<std::uint64_t> addresses(kTrunk, 0);
    std::vector<artifact::StreamRange> ranges;
    ranges.reserve(runs.size());
    for (const RecordRun& run : runs) {
        for (std::size_t i = 0; i < run.count; ++i) {
            addresses[run.first + i] =
                reinterpret_cast<std::uintptr_t>(bank + (run.ordinal + i) * kRecordBytes);
        }
        ranges.push_back({.range      = {.offset = file.range.offset + run.first * kRecordBytes,
                                         .bytes  = run.count * kRecordBytes},
                          .unit_bytes = kRecordBytes});
    }

    // The reader's slots, read by the copies' DMA. The registration ends, and with it any chance
    // that a moved page stops the queues, before the first round.
    constexpr std::size_t kSlotBytes = artifact::Reader::stream_slot_bytes;
    constexpr std::size_t kSlots     = artifact::Reader::stream_slot_count;
    PinnedHostBuffer slot_storage(kSlots * kSlotBytes, artifact::Reader::direct_io_alignment);
    const HipHostRegistration registration(slot_storage.data(), slot_storage.size());
    std::vector<std::span<std::byte>> slots;
    for (std::size_t slot = 0; slot < kSlots; ++slot) {
        slots.emplace_back(static_cast<std::byte*>(slot_storage.data()) + slot * kSlotBytes,
                           kSlotBytes);
    }
    std::vector<HipEvent> copied(kSlots);
    const HipBuffer device_checksums(records * sizeof(std::uint64_t));
    std::vector<std::uint64_t> expected(records);
    std::mutex submission;
    const auto consume = [&](const artifact::StreamChunk& chunk,
                             std::size_t slot) -> artifact::Reader::Completion {
        const RecordRun& run     = runs[chunk.range];
        const std::size_t offset = static_cast<std::size_t>(chunk.payload.absolute_offset -
                                                            ranges[chunk.range].range.offset);
        const std::size_t first  = run.ordinal + offset / kRecordBytes;
        const auto bytes         = chunk.payload.data;
        const std::size_t count  = bytes.size() / kRecordBytes;
        for (std::size_t i = 0; i < count; ++i) {
            expected[first + i] =
                expert_record_checksum(bytes.subspan(i * kRecordBytes, kRecordBytes));
        }
        const std::lock_guard lock(submission);
        try {
            hip_copy_to_device(bank + first * kRecordBytes, bytes.data(), bytes.size(), queue);
            for (std::size_t i = 0; i < count; ++i) {
                expert_mailbox_hip_checksum(
                    bank + (first + i) * kRecordBytes, kRecordBytes,
                    static_cast<std::uint64_t*>(device_checksums.data()) + first + i, queue);
            }
            copied.at(slot).record(queue);
        } catch (...) {
            // The reader may reuse or free the slot after this call.
            queue.synchronize();
            throw;
        }
        return [&copied, slot] { copied.at(slot).synchronize(); };
    };
    try {
        static_cast<void>(artifact::Reader(file.path).stream(ranges, slots, consume));
        const HipPinnedBuffer actual(records * sizeof(std::uint64_t));
        hip_copy_to_host(actual.data(), device_checksums.data(), device_checksums.size(), queue);
        hip_copy_to_device(self.table.data(), addresses.data(),
                           addresses.size() * sizeof(std::uint64_t), queue);
        queue.synchronize();
        const std::span checksums(static_cast<const std::uint64_t*>(actual.data()), records);
        const auto wrong = std::ranges::mismatch(checksums, expected).in1;
        if (wrong != checksums.end()) {
            throw HipError("expert helper: " +
                           self.record_name(static_cast<std::size_t>(wrong - checksums.begin())) +
                           " arrived with another checksum");
        }
    } catch (...) {
        // Queued copies read the slots and the vectors this unwind destroys.
        try {
            queue.synchronize();
        } catch (...) { std::terminate(); }
        throw;
    }
    self.checksums = std::move(expected);
    self.bank_position.assign(kTrunk, -1);
    for (std::size_t position = 0; position < records; ++position) {
        self.bank_position[static_cast<std::size_t>(self.bank_order[position])] =
            static_cast<std::int32_t>(position);
    }
    self.memory.bank_bytes = self.bank->size();
    self.memory.upload_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    self.loaded = true;
}

bool ExpertHelper::check_bank() {
    Impl& self = *impl_;
    self.require_ready(self.rounds.open || self.prefill.open);
    if (self.check_count != 0) {
        if (!self.checked.ready()) { return true; }
        const std::span results(static_cast<const std::uint64_t*>(self.check_results.data()),
                                self.check_count);
        const auto wrong = std::ranges::mismatch(
            results, std::span(self.checksums).subspan(self.check_next, self.check_count));
        if (wrong.in1 != results.end()) {
            throw HipError("expert helper: " +
                           self.record_name(self.check_next +
                                            static_cast<std::size_t>(wrong.in1 - results.begin())) +
                           " changed in the card's memory");
        }
        self.check_next += std::exchange(self.check_count, 0);
        if (self.check_next == self.checksums.size()) {
            self.check_next = 0;
            return false;
        }
    }
    self.device.bind();
    const std::size_t count = std::min(kCheckRecords, self.checksums.size() - self.check_next);
    // Set first: a failure below leaves work queued that the destructor must join.
    self.check_count         = count;
    const auto* const record = static_cast<const std::byte*>(self.bank->data());
    for (std::size_t i = 0; i < count; ++i) {
        expert_mailbox_hip_checksum(record + (self.check_next + i) * kRecordBytes, kRecordBytes,
                                    static_cast<std::uint64_t*>(self.check_device.data()) + i,
                                    self.rounds.stream);
    }
    hip_copy_to_host(self.check_results.data(), self.check_device.data(),
                     count * sizeof(std::uint64_t), self.rounds.stream);
    self.checked.record(self.rounds.stream);
    return true;
}

std::span<const float> ExpertHelper::round_waits_us() const noexcept {
    const RoundLink& link = impl_->rounds;
    return link.measured ? std::span<const float>(link.waits_us) : std::span<const float>();
}

void ExpertHelper::fetch_round_waits(cudaStream_t stream) {
    Impl::require_open(impl_->rounds.open);
    impl_->rounds.fetch_times(stream);
}

ExpertBankReader* ExpertHelper::bank_reader() noexcept { return impl_->reader.get(); }

void ExpertHelper::BankReader::read(std::size_t buffer, std::int32_t record) {
    if (!helper_.loaded) {
        throw std::logic_error("expert helper: a bank read before the bank was loaded");
    }
    std::byte* const host    = position(buffer);
    const std::int32_t place = helper_.bank_position.at(static_cast<std::size_t>(record));
    require(place >= 0, "the record is not in the bank");
    helper_.device.bind();
    hip_copy_to_host(host,
                     static_cast<const std::byte*>(helper_.bank.value().data()) +
                         static_cast<std::size_t>(place) * kRecordBytes,
                     kRecordBytes, stream_);
    copied_.at(buffer).record(stream_);
}

void ExpertHelper::begin_round(std::uint32_t tokens, cudaStream_t stream, cudaStream_t publish) {
    RoundLink& link = impl_->rounds;
    impl_->require_ready(link.open);
    // Before the mailbox opens the round, after which a refusal would leave the helper unusable.
    require(std::ranges::find(link.widths, tokens) != link.widths.end(),
            "a round has one of the widths the helper was built for, never more than 48");
    static_cast<void>(link.mailbox.begin(tokens, 0, stream, link.stream, publish));
    link.open    = true;
    link.tokens  = tokens;
    link.fetched = false;
    try {
        link.execution->launch(tokens);
    } catch (...) {
        link.mailbox.abort(ExpertHostAbort::Runtime);
        throw;
    }
}

void ExpertHelper::send(std::uint32_t layer, const Tensor& x, const Tensor& ids,
                        const Tensor& weights, const Tensor& elsewhere, cudaStream_t publish) {
    RoundLink& link = impl_->rounds;
    Impl::require_open(link.open);
    require(x.ne[1] == static_cast<std::int32_t>(link.tokens),
            "a layer's request has the round's columns");
    RoundPanels& p = link.panels;
    Tensor map     = p.compact_map.slice(0, 0, x.ne[1]);
    ops::moe_expert_partition(x, ids, weights, elsewhere, nullptr, p.routed_local, map,
                              p.compact_count, p.compact_x, p.compact_ids, p.compact_weights,
                              publish);
    expert_mailbox_cuda_publish(
        link.view, layer, p.compact_x.data, nullptr, p.compact_ids.data, p.compact_weights.data,
        static_cast<const std::uint32_t*>(p.compact_count.data), link.tokens, publish);
}

ops::MoeHelperPartial ExpertHelper::receive(std::uint32_t layer, std::uint32_t tokens,
                                            cudaStream_t stream) {
    RoundLink& link = impl_->rounds;
    Impl::require_open(link.open);
    const RoundPanels& p = link.panels;
    expert_mailbox_cuda_acquire(link.view, layer,
                                static_cast<const std::uint32_t*>(p.compact_count.data),
                                p.sums.data, stream);
    const auto columns = static_cast<std::int32_t>(tokens);
    return {.sums            = p.sums.slice(1, 0, columns),
            .column_of_token = p.compact_map.slice(0, 0, columns)};
}

void ExpertHelper::begin_prefill(std::uint32_t sub_chunks, cudaStream_t stream, cudaStream_t link,
                                 cudaStream_t answers) {
    PrefillLink& prefill = impl_->prefill;
    impl_->require_ready(prefill.open);
    require(sub_chunks >= 1 && sub_chunks <= kHelperPrefillEntries,
            "a prefill chunk has 1 to 4 sub-chunks");
    static_cast<void>(prefill.mailbox.begin_prefill(kHelperLayers * sub_chunks, sub_chunks, stream,
                                                    prefill.stream, prefill.response_stream, link));
    prefill.open       = true;
    prefill.sub_chunks = sub_chunks;
    prefill.answers    = answers;
}

void ExpertHelper::select_prefill(std::uint32_t sub_chunk, const Tensor& ids, const Tensor& weights,
                                  const Tensor& elsewhere, cudaStream_t side) {
    PrefillLink& prefill = impl_->prefill;
    Impl::require_open(prefill.open);
    Tensor helper_ids     = prefill.panels.ids.at(sub_chunk).slice(1, 0, ids.ne[1]);
    Tensor helper_weights = prefill.panels.weights.at(sub_chunk).slice(1, 0, ids.ne[1]);
    ops::moe_expert_prefill_routes(ids, weights, elsewhere, helper_ids, helper_weights, side);
}

void ExpertHelper::send_prefill(std::uint32_t layer, std::uint32_t sub_chunk, const Tensor& x,
                                cudaStream_t link) {
    PrefillLink& prefill = impl_->prefill;
    Impl::require_open(prefill.open);
    const ExpertPrefillShape shape =
        prefill.shape(layer, sub_chunk, static_cast<std::uint32_t>(x.ne[1]));
    expert_mailbox_cuda_prefill_publish(prefill.view, shape, x.data, nullptr,
                                        prefill.panels.ids.at(sub_chunk).data,
                                        prefill.panels.weights.at(sub_chunk).data, link);
    prefill.execution->launch(shape);
}

ops::MoeHelperPartial ExpertHelper::receive_prefill(std::uint32_t layer, std::uint32_t sub_chunk,
                                                    std::uint32_t tokens, cudaStream_t answers) {
    PrefillLink& prefill = impl_->prefill;
    Impl::require_open(prefill.open);
    const Tensor& sums = prefill.panels.sums.at(sub_chunk % prefill.panels.sums.size());
    expert_mailbox_cuda_prefill_acquire(prefill.view, prefill.shape(layer, sub_chunk, tokens),
                                        sums.data, answers);
    return {.sums = sums.slice(1, 0, static_cast<std::int32_t>(tokens)), .column_of_token = {}};
}

bool ExpertHelper::join(ExpertTraffic traffic) noexcept {
    return impl_->mailbox(traffic).join_helper_streams();
}

void ExpertHelper::finish(ExpertTraffic traffic) {
    impl_->close(traffic);
    const cudaError_t answered =
        traffic == ExpertTraffic::Prefill ? impl_->prefill.join_answers() : cudaSuccess;
    impl_->mailbox(traffic).finish();
    if (answered != cudaSuccess) {
        throw HipError(std::string("expert helper: the join of the prefill answers: ") +
                       cudaGetErrorString(answered));
    }
    if (traffic == ExpertTraffic::Decode) { impl_->rounds.read_waits(); }
}

void ExpertHelper::abort(ExpertTraffic traffic) noexcept {
    impl_->mailbox(traffic).abort(ExpertHostAbort::OtherHelper);
}

void ExpertHelper::cancel_and_drain(ExpertTraffic traffic) noexcept {
    impl_->close(traffic);
    // The mailbox may take a new round after a plain cancellation, and an answer's wait that began
    // only then would never find its ticket. A lasting CUDA failure is the mailbox's, too.
    if (traffic == ExpertTraffic::Prefill) { static_cast<void>(impl_->prefill.join_answers()); }
    impl_->mailbox(traffic).cancel_and_drain();
}

// --- ExpertHelperSet ----------------------------------------------------------------------------

ExpertHelperSet::ExpertHelperSet(std::vector<std::unique_ptr<ExpertHelper>> helpers)
    : helpers_(std::move(helpers)), checked_(helpers_.size()) {
    if (helpers_.empty() || helpers_.size() > kMaxExpertHelpers ||
        helpers_.size() > static_cast<std::size_t>(ops::kMoeJoinMaxHelpers)) {
        throw std::invalid_argument("expert helpers: one or two helpers");
    }
    round_partials_.resize(helpers_.size());
    for (auto& partials : prefill_partials_) { partials.resize(helpers_.size()); }
}

template <class Begin>
void ExpertHelperSet::begin_all(ExpertTraffic traffic, Begin&& begin) {
    try {
        for (const auto& helper : helpers_) { begin(*helper); }
    } catch (...) {
        // The helpers already begun wait for requests that will not come.
        for (const auto& helper : helpers_) {
            helper->abort(traffic);
            helper->cancel_and_drain(traffic);
        }
        throw;
    }
}

void ExpertHelperSet::begin_round(std::uint32_t tokens, cudaStream_t stream, cudaStream_t side) {
    begin_all(ExpertTraffic::Decode,
              [&](ExpertHelper& helper) { helper.begin_round(tokens, stream, side); });
}

void ExpertHelperSet::send(std::uint32_t layer, const Tensor& x, const Tensor& ids,
                           const Tensor& weights, std::span<const Tensor> elsewhere,
                           cudaStream_t side) {
    for (std::size_t h = 0; h < helpers_.size(); ++h) {
        helpers_[h]->send(layer, x, ids, weights, elsewhere[h], side);
    }
}

std::span<const ops::MoeHelperPartial>
ExpertHelperSet::receive(std::uint32_t layer, std::uint32_t tokens, cudaStream_t stream) {
    for (std::size_t h = 0; h < helpers_.size(); ++h) {
        round_partials_[h] = helpers_[h]->receive(layer, tokens, stream);
    }
    return round_partials_;
}

void ExpertHelperSet::begin_prefill(std::uint32_t sub_chunks, cudaStream_t stream,
                                    cudaStream_t link, cudaStream_t answers) {
    begin_all(ExpertTraffic::Prefill, [&](ExpertHelper& helper) {
        helper.begin_prefill(sub_chunks, stream, link, answers);
    });
}

void ExpertHelperSet::select_prefill(std::uint32_t sub_chunk, const Tensor& ids,
                                     const Tensor& weights, std::span<const Tensor> elsewhere,
                                     cudaStream_t side) {
    for (std::size_t h = 0; h < helpers_.size(); ++h) {
        helpers_[h]->select_prefill(sub_chunk, ids, weights, elsewhere[h], side);
    }
}

void ExpertHelperSet::send_prefill(std::uint32_t layer, std::uint32_t sub_chunk, const Tensor& x,
                                   cudaStream_t link) {
    for (const auto& helper : helpers_) { helper->send_prefill(layer, sub_chunk, x, link); }
}

std::span<const ops::MoeHelperPartial> ExpertHelperSet::receive_prefill(std::uint32_t layer,
                                                                        std::uint32_t sub_chunk,
                                                                        std::uint32_t tokens,
                                                                        cudaStream_t answers) {
    auto& partials = prefill_partials_.at(sub_chunk % prefill_partials_.size());
    for (std::size_t h = 0; h < helpers_.size(); ++h) {
        partials[h] = helpers_[h]->receive_prefill(layer, sub_chunk, tokens, answers);
    }
    return partials;
}

void ExpertHelperSet::finish(ExpertTraffic traffic) {
    // Every helper's streams before the shared RTX 5090 streams: a failed helper must end the
    // others' waits first, or the RTX 5090 would wait for them until their deadlines.
    std::exception_ptr first;
    for (const auto& helper : helpers_) {
        if (helper->join(traffic)) { continue; }
        for (const auto& other : helpers_) {
            if (other != helper) { other->abort(traffic); }
        }
        // The cause: reported before the helpers it aborted.
        try {
            helper->finish(traffic);
        } catch (...) {
            if (!first) { first = std::current_exception(); }
        }
    }
    for (const auto& helper : helpers_) {
        try {
            helper->finish(traffic);
        } catch (...) {
            if (!first) { first = std::current_exception(); }
        }
    }
    if (first) { std::rethrow_exception(first); }
    if (traffic != ExpertTraffic::Decode) { return; }
    round_waits_us_.assign(helpers_.front()->round_waits_us().size(), 0.0F);
    for (const auto& helper : helpers_) {
        std::ranges::transform(round_waits_us_, helper->round_waits_us(), round_waits_us_.begin(),
                               [](float a, float b) { return std::max(a, b); });
    }
}

void ExpertHelperSet::fetch_round_waits(cudaStream_t stream) {
    for (const auto& helper : helpers_) { helper->fetch_round_waits(stream); }
}

void ExpertHelperSet::cancel_and_drain(ExpertTraffic traffic) noexcept {
    // Draining one helper joins the shared RTX 5090 streams, which may hold another one's wait. A
    // single helper keeps the plain cancellation, after which its mailbox may be usable again.
    if (helpers_.size() > 1) {
        for (const auto& helper : helpers_) { helper->abort(traffic); }
    }
    for (const auto& helper : helpers_) { helper->cancel_and_drain(traffic); }
}

void ExpertHelperSet::load(const ExpertRecordFile& file,
                           const mistral5::ExpertPlacement& placement) {
    for (std::size_t h = 0; h < helpers_.size(); ++h) {
        helpers_[h]->load(file, placement, helper_home(h));
    }
}

std::unique_ptr<ExpertHelpers> start_expert_helpers(const ExpertHelpersOptions& options,
                                                    cudaStream_t stream) {
    // Every product of a row count and a width is one graph.
    std::vector<std::uint32_t> round_tokens;
    for (std::int32_t rows = 1; rows <= options.lanes; ++rows) {
        for (std::int32_t width = 1; width <= options.round_width; ++width) {
            const auto columns = static_cast<std::uint32_t>(rows * width);
            // The Program never forms a wider round (round_draft_limit), and begin_round refuses
            // one.
            if (rows * width <= kMaxRoundColumns) { round_tokens.push_back(columns); }
        }
    }
    std::ranges::sort(round_tokens);
    round_tokens.erase(std::ranges::unique(round_tokens).begin(), round_tokens.end());
    std::vector<std::unique_ptr<ExpertHelper>> helpers;
    for (const std::string& pci : options.pci) {
        helpers.push_back(std::make_unique<ExpertHelper>(
            ExpertHelperOptions{.pci          = pci,
                                .round_tokens = round_tokens,
                                .prefill_tokens =
                                    std::min(static_cast<std::uint32_t>(options.prefill_tokens),
                                             kHelperPrefillMaxTokens),
                                .matrix_scales  = options.matrix_scales,
                                .prefill_yields = options.prefill_yields,
                                .bank_reads     = options.bank_reads,
                                .round_waits    = options.round_waits},
            stream));
    }
    return std::make_unique<ExpertHelperSet>(std::move(helpers));
}

bool ExpertHelperSet::check_banks() {
    // A helper with a smaller bank waits for the others, so that the pass ends.
    for (std::size_t h = 0; h < helpers_.size(); ++h) {
        if (!checked_[h]) { checked_[h] = !helpers_[h]->check_bank(); }
    }
    if (std::ranges::find(checked_, false) != checked_.end()) { return true; }
    checked_.assign(checked_.size(), false);
    return false;
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
