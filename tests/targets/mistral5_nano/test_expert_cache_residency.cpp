// The helper mode's expert memory (src/targets/mistral5/impl/runtime/expert_cache_residency.h) on
// the primary, without a helper card. A sparse .ninfer file whose only object is the record range
// stands in for the artifact: only the few records at home on the primary or in host RAM are
// written and read, each filled with its own number.
//
// Four orders between the streams would give wrong answers without an error if they broke. Each is
// tested with the compute or the prefill's stream held by a host function, so that work of an
// earlier round or prefill chunk is still queued when the residency changes slots or tables:
//
//   reuse     a slot emptied by settle, by end_staging or by give_back is written again only after
//             the queued reader of its old bytes;
//   upload    a prefill chunk queued before a reclaim reads its records at the old addresses, the
//             next chunk the moved copies at the new ones;
//   beside    copies that a prefill reads on a stream of its own stay in place while rounds settle;
//   cancel    a background copy into a slot the KV pool takes never lands after KV's own write, nor
//             does one whose record a helper is still copying into host memory.
//
// Also: every table entry leads to its record's bytes after each step of a random walk, the masks
// name exactly the helper records without a mirror, and demand copies reach their readers.

#include "targets/mistral5/impl/runtime/expert_cache_residency.h"

#include "core/device.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::targets::mistral5_nano;
using targets::mistral5::ExpertHome;
using targets::mistral5::ExpertPlacement;
using targets::mistral5::RoundUse;

using Residency                        = ExpertCacheResidency;
constexpr std::int32_t kE              = Residency::kExperts;
constexpr std::int32_t kTrunk          = Residency::kTrunkRecords;
constexpr std::int32_t kLayers         = Geometry::moe_blocks;
constexpr std::size_t kBytes           = Residency::kRecordBytes;
constexpr std::int32_t kSlotsPerExtent = 4, kExtents = 3;
constexpr std::int32_t kFixed = 10, kReady = 3, kStaging = 4;
// Layer 0's experts: [0, 4) at home on the primary, [4, 20) in host RAM, [20, 32) on the helper
// with a copy in host RAM. Layer 1's first experts are in host RAM too. Every other record is only
// on the helper.
constexpr std::int32_t kPrimary = 4, kTail = 16, kMirrored = 12;
constexpr std::int32_t kStored    = kPrimary + kTail + kMirrored;
constexpr std::int32_t kLaterTail = 4;
constexpr std::int32_t kAllFills  = std::numeric_limits<std::int32_t>::max();
// A record of layer 0 that is only in the helper's bank.
constexpr std::int32_t kBanked = kStored + 1;

void check(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

// Every 64-bit word of record r.
std::uint64_t pattern(std::int32_t record) {
    return 0x5EC0'0000'0000'0000ULL | static_cast<std::uint64_t>(record);
}

// A v2 artifact: the magic, the directory's length and the directory, then the payload at the next
// 4096-byte boundary. Its one object is an opaque resource that holds the records of every layer.
class RecordFile {
public:
    RecordFile() {
        const char* directory = std::getenv("TMPDIR");
        path_                 = std::filesystem::path(directory != nullptr ? directory : "/tmp") /
                                ("ninfer-expert-cache-" + std::to_string(::getpid()) + ".bin");
        const std::string directory_json =
            R"({"identity":{"model_id":"test","weights_id":"test"},"objects":[{"name":"experts",)"
            R"("kind":"resource","encoding":"raw-bytes-v1","offset":0,"bytes":)" +
            std::to_string(kRecordRangeBytes) + "}]}";
        constexpr std::array<char, 8> kMagic{'N', 'I', 'N', 'F', 'E', 'R', 0, 2};
        const auto json_bytes = static_cast<std::uint64_t>(directory_json.size());
        static_assert(std::endian::native == std::endian::little);
        check(kMagic.size() + sizeof(json_bytes) + json_bytes <= kPayloadOffset,
              "the artifact directory reaches into the payload");
        std::ofstream file(path_, std::ios::binary);
        file.write(kMagic.data(), kMagic.size());
        file.write(reinterpret_cast<const char*>(&json_bytes), sizeof(json_bytes));
        file.write(directory_json.data(), static_cast<std::streamsize>(directory_json.size()));
        for (std::int32_t i = 0; i < kStored + kLaterTail; ++i) {
            const std::int32_t r = i < kStored ? i : kE + i - kStored;
            file.seekp(static_cast<std::streamoff>(kPayloadOffset) +
                       static_cast<std::streamoff>(r) * static_cast<std::streamoff>(kBytes));
            const std::vector<std::uint64_t> words(kBytes / sizeof(std::uint64_t), pattern(r));
            file.write(reinterpret_cast<const char*>(words.data()),
                       static_cast<std::streamsize>(kBytes));
        }
        file.close();
        if (!file) { throw std::runtime_error("cannot write " + path_.string()); }
        std::filesystem::resize_file(path_, kPayloadOffset + kRecordRangeBytes);
    }

    ~RecordFile() {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }

    RecordFile(const RecordFile&)            = delete;
    RecordFile& operator=(const RecordFile&) = delete;

    [[nodiscard]] ExpertRecordFile file() const {
        return {.path = path_, .range = {.offset = kPayloadOffset, .bytes = kRecordRangeBytes}};
    }

private:
    static constexpr std::uint64_t kPayloadOffset = 4096;
    static constexpr std::uint64_t kRecordRangeBytes =
        static_cast<std::uint64_t>(Residency::kRecords) * kBytes;
    std::filesystem::path path_;
};

ExpertPlacement placement() {
    ExpertPlacement result;
    result.home.assign(static_cast<std::size_t>(Residency::kRecords), ExpertHome::Helper0);
    result.host_copy.assign(static_cast<std::size_t>(Residency::kRecords), false);
    for (std::int32_t r = 0; r < kStored; ++r) {
        const auto i = static_cast<std::size_t>(r);
        if (r < kPrimary) {
            result.home[i] = ExpertHome::Primary;
        } else if (r < kPrimary + kTail) {
            result.home[i] = ExpertHome::Host;
        } else {
            result.host_copy[i] = true;
        }
    }
    std::fill_n(result.home.begin() + kE, kLaterTail, ExpertHome::Host);
    // Without the drafter the draft head's homes are ignored.
    std::fill(result.home.begin() + kTrunk, result.home.end(), ExpertHome::Host);
    return result;
}

// Lower tail experts are used more; mirrors come after the tail.
std::vector<double> rates() {
    std::vector<double> result(static_cast<std::size_t>(kTrunk), 0.0);
    for (std::int32_t r = 0; r < kStored; ++r) {
        result[static_cast<std::size_t>(r)] = 0.5 - 0.01 * r;
    }
    return result;
}

// Blocks a stream until it is opened.
class Gate {
public:
    explicit Gate(cudaStream_t stream) {
        CUDA_CHECK(cudaLaunchHostFunc(stream, &Gate::wait, &open_));
    }

    ~Gate() { open(); }

    Gate(const Gate&)            = delete;
    Gate& operator=(const Gate&) = delete;

    void open() { open_.store(true, std::memory_order_release); }

private:
    static void wait(void* flag) {
        while (!static_cast<std::atomic<bool>*>(flag)->load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }

    std::atomic<bool> open_{false};
};

// A helper's bank without the card: a record arrives in its buffer when the test lets it.
class Bank final : public ExpertBankReader {
public:
    [[nodiscard]] const std::byte* buffer(std::size_t buffer) const override {
        return static_cast<const std::byte*>(host_.data()) + buffer * kBytes;
    }

    void read(std::size_t buffer, std::int32_t record) override {
        check(record >= kStored, "a record with a copy in host RAM is not read from the bank");
        check(reading_.at(buffer) < 0, "a buffer is filled while it is in use");
        reading_.at(buffer) = record;
        ++reads;
        std::memset(static_cast<std::byte*>(host_.data()) + buffer * kBytes, 0xEE, kBytes);
    }

    [[nodiscard]] bool arrived(std::size_t buffer) override {
        if (held) { return false; }
        if (const std::int32_t record = std::exchange(reading_.at(buffer), -1); record >= 0) {
            auto* const words = reinterpret_cast<std::uint64_t*>(
                static_cast<std::byte*>(host_.data()) + buffer * kBytes);
            std::fill_n(words, kBytes / sizeof(std::uint64_t), pattern(record));
        }
        return true;
    }

    [[nodiscard]] std::ptrdiff_t reading() const {
        return std::ranges::count_if(reading_, [](std::int32_t record) { return record >= 0; });
    }

    bool held          = false;
    std::int32_t reads = 0;

private:
    PinnedHostBuffer host_{kExpertBankCopies * kBytes};
    std::array<std::int32_t, kExpertBankCopies> reading_ = [] {
        std::array<std::int32_t, kExpertBankCopies> none{};
        none.fill(-1);
        return none;
    }();
};

class Fixture {
public:
    explicit Fixture(const RecordFile& file, ExpertBankReader* bank = nullptr, bool balance = false)
        : extent_memory_(static_cast<std::size_t>(kExtents) * kSlotsPerExtent * kBytes) {
        std::vector<std::byte*> slots;
        for (std::size_t s = 0; s < static_cast<std::size_t>(kExtents) * kSlotsPerExtent; ++s) {
            slots.push_back(static_cast<std::byte*>(extent_memory_.p) + s * kBytes);
        }
        ExpertCacheOptions options;
        options.primary_slots           = kPrimary + kFixed;
        options.cache.ready_slots       = kReady;
        options.cache.staging_slots     = kStaging;
        options.cache.half_life_columns = 64.0;
        options.cache.fill_cost_us      = 1.0;
        // Mirrors worth nearly as much as tail records, so that both kinds of copies live here.
        options.savings.us[static_cast<std::size_t>(ExpertHome::Helper0)].fill(150.0);
        options.cache.bank_fill_cost_us     = 1.0;
        options.cache.balance_layers        = balance;
        options.cache.wait_half_life_rounds = 4.0;
        std::vector<double> used            = rates();
        if (bank != nullptr) {
            options.bank_readers.push_back(bank);
            // The start finds one of the bank's records worth a slot.
            used[static_cast<std::size_t>(kBanked)] = 0.9;
        }
        residency.emplace(file.file(), placement(), used, options, MtpExecution::Disabled, slots,
                          kSlotsPerExtent, compute.get());
    }

    ~Fixture() { static_cast<void>(cudaStreamSynchronize(compute.get())); }

    Fixture(const Fixture&)            = delete;
    Fixture& operator=(const Fixture&) = delete;

    [[nodiscard]] std::byte* extent_slot(std::int32_t extent, std::int32_t k) const {
        return static_cast<std::byte*>(extent_memory_.p) +
               static_cast<std::size_t>(extent * kSlotsPerExtent + k) * kBytes;
    }

    CudaStream compute;
    // Of run_round. The experts of the other layers change with it, so that with a bank, where they
    // can have mirrors, too, they are not worth the slots of layer 0's.
    std::int32_t rounds = 0;

private:
    DeviceBuffer extent_memory_;

public:
    std::optional<Residency> residency;
};

} // namespace

// tests/targets/mistral5_nano/test_expert_cache_residency_read.cu
void expert_cache_test_read(const std::int64_t* table, const std::int64_t* slots,
                            const std::int32_t* experts, std::int32_t count,
                            std::size_t record_words, std::uint64_t* out, cudaStream_t stream);

namespace {
// What a layer's kernels do, queued: read each expert's record from the slot the deferral names,
// else from the table's address. Addresses are read on the device, so they are the ones in force
// when the work runs.
class Reading {
public:
    Reading(const PreparedExperts& prepared, std::vector<std::int32_t> experts, cudaStream_t stream,
            std::int32_t layer = 0)
        : layer_(layer), experts_(std::move(experts)), ids_(experts_.size() * sizeof(std::int32_t)),
          words_(2 * experts_.size() * sizeof(std::uint64_t)) {
        // Blocking copies of its own stream, so that a held compute stream does not hold them.
        const CudaStream upload;
        CUDA_CHECK(cudaMemcpyAsync(ids_.p, experts_.data(), ids_.bytes, cudaMemcpyHostToDevice,
                                   upload.get()));
        CUDA_CHECK(cudaStreamSynchronize(upload.get()));
        if (prepared.deferred) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, prepared.deferral.ready, 0));
        }
        expert_cache_test_read(
            static_cast<const std::int64_t*>(prepared.table.data),
            prepared.deferred ? static_cast<const std::int64_t*>(prepared.deferral.slots.data)
                              : nullptr,
            static_cast<const std::int32_t*>(ids_.p), static_cast<std::int32_t>(experts_.size()),
            kBytes / sizeof(std::uint64_t), static_cast<std::uint64_t*>(words_.p), stream);
    }

    // After the stream has been joined: every expert's record was whole and its own.
    void expect_right(const std::string& what) const {
        std::vector<std::uint64_t> got(2 * experts_.size());
        CUDA_CHECK(cudaMemcpy(got.data(), words_.p, words_.bytes, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < experts_.size(); ++i) {
            const std::uint64_t want = pattern(layer_ * kE + experts_[i]);
            check(got[2 * i] == want && got[2 * i + 1] == want,
                  what + ": expert " + std::to_string(experts_[i]) + " read other bytes");
        }
    }

private:
    std::int32_t layer_;
    std::vector<std::int32_t> experts_;
    DeviceBuffer ids_, words_;
};

std::vector<std::int32_t> range(std::int32_t first, std::int32_t last) {
    std::vector<std::int32_t> result;
    for (std::int32_t e = first; e < last; ++e) { result.push_back(e); }
    return result;
}

// The records of layer 0 that the primary can read: all but the helper's without a mirror.
std::vector<std::int32_t> readable(const Residency& residency) {
    std::vector<std::int32_t> result = range(0, kPrimary + kTail);
    for (std::int32_t e = kPrimary + kTail; e < kStored; ++e) {
        if (residency.policy().slot_of(e) >= 0) { result.push_back(e); }
    }
    return result;
}

// Four columns, at which mirrors have a value: `layer0` with its first id repeated to fill them,
// and in the other layers `other`, an expert that only the helper has.
targets::mistral5::RoundUse round_use(const std::vector<std::int32_t>& layer0,
                                      std::vector<std::int32_t>& ids,
                                      std::int32_t other = kStored) {
    constexpr std::int32_t kColumns = 4;
    ids                             = layer0;
    while (ids.size() % kColumns != 0) { ids.push_back(layer0.front()); }
    const std::size_t per_layer = ids.size();
    ids.resize(per_layer * kLayers, other);
    return {.columns = kColumns, .expert_ids = ids};
}

// One decode round over layer 0, joined and settled. The primary reads what it can, and the
// helper's records without a mirror are only counted.
// A reading whose buffers outlive the call goes to `kept`: cudaFree may wait for the whole device
// (CUDA runtime documentation), so nothing is freed while a Gate holds another stream.
// Every layer waited wait_us for the helper; a negative one was not measured.
void run_round(Fixture& f, const std::vector<std::int32_t>& routed, bool background,
               std::deque<Reading>* kept = nullptr, float wait_us = -1.0F) {
    Residency& r = *f.residency;
    r.publish(f.compute.get());
    std::vector<std::int32_t> local;
    std::ranges::copy_if(routed, std::back_inserter(local), [&](std::int32_t e) {
        return e < kPrimary + kTail || r.policy().slot_of(e) >= 0;
    });
    const PreparedExperts prepared = r.prepare(0, routed, ExpertTraffic::Decode, f.compute.get());
    std::deque<Reading> own;
    std::deque<Reading>& readings = kept != nullptr ? *kept : own;
    // The helper computes the whole layer while none of its records has a mirror yet.
    if (!local.empty()) { readings.emplace_back(prepared, local, f.compute.get()); }
    CUDA_CHECK(cudaStreamSynchronize(f.compute.get()));
    if (!local.empty()) { readings.back().expect_right("a decode round"); }
    std::vector<std::int32_t> ids;
    targets::mistral5::RoundUse use = round_use(routed, ids, kStored + f.rounds++ % (kE - kStored));
    const std::vector<float> waits(static_cast<std::size_t>(kLayers), wait_us);
    if (wait_us >= 0.0F) { use.waits_us = waits; }
    r.account_round(use);
    r.settle(use.waits_us, background ? kAllFills : 0, f.compute.get());
}

void check_masks(const Residency& r) {
    const auto mask = r.helper_mask(ExpertHome::Helper0);
    check(mask.size() == static_cast<std::size_t>(kLayers) * Residency::kMaskWords, "mask size");
    for (std::int32_t record = 0; record < kTrunk; ++record) {
        const auto e    = static_cast<std::uint32_t>(record % kE);
        const auto l    = static_cast<std::size_t>(record / kE);
        const bool set  = ((mask[l * Residency::kMaskWords + e / 32] >> (e % 32)) & 1U) != 0;
        const bool host = record >= kE && record < kE + kLaterTail;
        const bool want = record >= kPrimary + kTail && !host &&
                          (r.policy().slot_of(record) < 0 || !r.policy().mirror_computes(record));
        check(set == want, "the mask of record " + std::to_string(record));
    }
}

void test_start(const RecordFile& file) {
    check(Residency::host_pool_bytes(placement(), MtpExecution::Disabled) ==
              static_cast<std::size_t>(kTail + kMirrored + kLaterTail) * kBytes,
          "the host pool holds the tail and the host copies only");
    Fixture f(file);
    Residency& r = *f.residency;
    // 22 slots less the ready ones hold the 16 tail records and the 3 best mirrors.
    std::int32_t resident = 0;
    for (std::int32_t e = kPrimary; e < kStored; ++e) { resident += r.policy().slot_of(e) >= 0; }
    check(resident == kFixed + kExtents * kSlotsPerExtent - kReady, "the cache starts full");
    check_masks(r);
    run_round(f, readable(r), true);
    bool refused = false;
    try {
        static_cast<void>(
            r.prepare(kLayers, std::array{0}, ExpertTraffic::Decode, f.compute.get()));
    } catch (const std::logic_error&) { refused = true; }
    check(refused, "a draft step without the drafter");
}

// Slots emptied by settle: the reader of the old bytes is still queued when the next round's demand
// copy wants the slot.
void test_reuse_after_settle(const RecordFile& file) {
    Fixture f(file);
    Residency& r = *f.residency;
    const std::array<std::int32_t, kExtents> all{0, 1, 2};
    r.reclaim(all, f.compute.get()); // ten fixed slots are left, three of them ready
    for (std::int32_t step = 0; step < 6; ++step) {
        r.publish(f.compute.get());
        const std::vector<std::int32_t> before = range(0, kPrimary + kTail);
        Gate gate(f.compute.get());
        // A prefill chunk reads every record where it is now and stays queued.
        const PreparedExperts chunk = r.prepare(0, before, ExpertTraffic::Prefill, f.compute.get());
        const Reading old(chunk, before, f.compute.get());
        r.end_prefill_step();
        // A round is settled that wants three other records. Its own readers are left out: the
        // Program joins them, the chunk is what may still run.
        std::vector<std::int32_t> wanted;
        for (std::int32_t e = kPrimary; e < kPrimary + kTail && wanted.size() < 3; ++e) {
            if (r.policy().slot_of(e) < 0) { wanted.push_back(e); }
        }
        const PreparedExperts first = r.prepare(0, wanted, ExpertTraffic::Decode, f.compute.get());
        check(first.deferred, "absent tail records are copied");
        const Reading arrived(first, wanted, f.compute.get());
        std::vector<std::int32_t> ids;
        const auto accounted = round_use(wanted, ids);
        r.account_round(accounted);
        r.settle(accounted.waits_us, 0, f.compute.get());
        r.publish(f.compute.get());
        // The next round's copies take the slots that settle has just opened.
        std::vector<std::int32_t> next;
        for (std::int32_t e = kPrimary + kTail - 1; e >= kPrimary && next.size() < 3; --e) {
            if (r.policy().slot_of(e) < 0) { next.push_back(e); }
        }
        const PreparedExperts second = r.prepare(0, next, ExpertTraffic::Decode, f.compute.get());
        const Reading following(second, next, f.compute.get());
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        gate.open();
        CUDA_CHECK(cudaStreamSynchronize(f.compute.get()));
        old.expect_right("a chunk queued before settle");
        arrived.expect_right("demand copies");
        following.expect_right("demand copies into slots that settle opened");
        const auto next_round = round_use(next, ids);
        r.account_round(next_round);
        r.settle(next_round.waits_us, 0, f.compute.get());
    }
}

// In a cache without an empty slot the reads of layer 1 take the slots of copies that layer 0 did
// not use, within the round. Layer 0's table must stop naming those slots before its next work.
void test_replacement_within_a_round(const RecordFile& file) {
    Fixture f(file);
    Residency& r = *f.residency;
    const std::array<std::int32_t, kExtents> all{0, 1, 2};
    r.reclaim(all, f.compute.get());
    const std::vector<std::int32_t> tail  = range(kPrimary, kPrimary + kTail);
    const std::vector<std::int32_t> later = range(0, kLaterTail);
    for (std::int32_t step = 0; step < 240; ++step) {
        // The layers take turns in reading their tail records, so each turn finds them absent.
        const bool turn                         = step / 8 % 2 == 0;
        const std::vector<std::int32_t> routed  = turn ? std::vector<std::int32_t>{0} : tail;
        const std::vector<std::int32_t> routed1 = turn ? later : std::vector<std::int32_t>{kStored};
        r.publish(f.compute.get());
        const PreparedExperts first = r.prepare(0, routed, ExpertTraffic::Decode, f.compute.get());
        const Reading reading(first, routed, f.compute.get());
        // The Program has joined a layer's work before it knows the next layer's routes.
        CUDA_CHECK(cudaStreamSynchronize(f.compute.get()));
        reading.expect_right("layer 0 of a round");
        const PreparedExperts second =
            r.prepare(1, routed1, ExpertTraffic::Decode, f.compute.get());
        if (turn) {
            const Reading following(second, later, f.compute.get(), 1);
            CUDA_CHECK(cudaStreamSynchronize(f.compute.get()));
            following.expect_right("layer 1 of a round");
        }
        constexpr std::int32_t kColumns = 4;
        const std::size_t per_layer     = tail.size();
        std::vector<std::int32_t> ids(per_layer * kLayers, kStored);
        for (std::size_t i = 0; i < per_layer; ++i) {
            ids[i]             = routed[i % routed.size()];
            ids[per_layer + i] = routed1[i % routed1.size()];
        }
        const RoundUse accounted{.columns = kColumns, .expert_ids = ids};
        r.account_round(accounted);
        r.settle(accounted.waits_us, 0, f.compute.get());
        r.publish(f.compute.get());
        const PreparedExperts chunk = r.prepare(0, tail, ExpertTraffic::Prefill, f.compute.get());
        const Reading after(chunk, tail, f.compute.get());
        r.end_prefill_step();
        CUDA_CHECK(cudaStreamSynchronize(f.compute.get()));
        after.expect_right("a chunk after a round that replaced copies");
    }
    check(r.policy().stats().replaced > 10, "claims replace copies of an earlier layer: " +
                                                std::to_string(r.policy().stats().replaced));
}

// A mirror that a round drops was the RTX 5090's to compute if its layer had routed it, and is the
// helper's from the next round on. Within the round the mask must not change, or a route of the
// layer would run on both cards or on neither.
void test_mirror_dropped_within_a_round(const RecordFile& file) {
    Fixture f(file);
    Residency& r                             = *f.residency;
    const std::vector<std::int32_t> mirrored = range(kPrimary + kTail, kStored);
    const std::vector<std::int32_t> later    = range(0, kLaterTail);
    const auto on_helper                     = [&](std::int32_t e) {
        const auto word = r.helper_mask(ExpertHome::Helper0)[static_cast<std::size_t>(e) / 32];
        return ((word >> (static_cast<std::uint32_t>(e) % 32)) & 1U) != 0;
    };
    std::int32_t dropped = 0;
    for (std::int32_t step = 0; step < 240; ++step) {
        if (step / 8 % 2 != 0) {
            // Layer 0 uses its records, and mirrors arrive.
            run_round(f, range(kPrimary, kStored), true);
            continue;
        }
        // Layer 0 routes the mirrored experts in every other of these rounds, so that both a used
        // and an unused mirror meet layer 1's claims.
        const std::vector<std::int32_t> routed =
            step % 2 == 0 ? std::vector<std::int32_t>{0} : mirrored;
        r.publish(f.compute.get());
        const auto published = r.helper_mask(ExpertHome::Helper0);
        const std::vector<std::uint32_t> mask(published.begin(), published.end());
        std::vector<std::int32_t> held, local;
        for (const std::int32_t e : mirrored) {
            if (r.policy().slot_of(e) >= 0) { held.push_back(e); }
            check(on_helper(e) == (r.policy().slot_of(e) < 0), "one card has each expert");
        }
        std::ranges::copy_if(routed, std::back_inserter(local),
                             [&](std::int32_t e) { return !on_helper(e); });
        const PreparedExperts first = r.prepare(0, routed, ExpertTraffic::Decode, f.compute.get());
        // The primary computes exactly the routes that the mask leaves it.
        std::optional<Reading> reading;
        if (!local.empty()) { reading.emplace(first, local, f.compute.get()); }
        CUDA_CHECK(cudaStreamSynchronize(f.compute.get()));
        if (reading) { reading->expect_right("a round's mirrors"); }
        const PreparedExperts second = r.prepare(1, later, ExpertTraffic::Decode, f.compute.get());
        const Reading following(second, later, f.compute.get(), 1);
        CUDA_CHECK(cudaStreamSynchronize(f.compute.get()));
        following.expect_right("layer 1 beside dropped mirrors");
        check(std::ranges::equal(r.helper_mask(ExpertHome::Helper0), mask),
              "the helper's mask changed within a round");
        for (const std::int32_t e : held) {
            if (r.policy().slot_of(e) >= 0) { continue; }
            ++dropped;
            check(std::ranges::find(routed, e) == routed.end(), "a routed mirror was dropped");
        }
        std::vector<std::int32_t> ids(mirrored.size() * kLayers, kStored);
        for (std::size_t i = 0; i < mirrored.size(); ++i) {
            ids[i]                   = routed[i % routed.size()];
            ids[mirrored.size() + i] = later[i % later.size()];
        }
        const RoundUse accounted{.columns = 4, .expert_ids = ids};
        r.account_round(accounted);
        r.settle(accounted.waits_us, 0, f.compute.get());
        check_masks(r);
    }
    check(dropped > 5, "mirrors dropped within rounds: " + std::to_string(dropped));
}

// A plan drops copies and starts background copies into their slots at once, while a chunk that
// reads the old copies is queued.
void test_exchange_behind_chunk(const RecordFile& file) {
    Fixture f(file);
    Residency& r = *f.residency;
    const std::array<std::int32_t, kExtents> all{0, 1, 2};
    r.reclaim(all, f.compute.get());
    std::vector<std::int32_t> absent;
    for (std::int32_t e = kPrimary; e < kPrimary + kTail && absent.size() < 4; ++e) {
        if (r.policy().slot_of(e) < 0) { absent.push_back(e); }
    }
    std::uint64_t exchanged = 0;
    std::vector<std::int32_t> ids;
    for (std::int32_t step = 0; step < 40; ++step) {
        r.publish(f.compute.get());
        const std::vector<std::int32_t> before = range(0, kPrimary + kTail);
        Gate gate(f.compute.get());
        const PreparedExperts chunk = r.prepare(0, before, ExpertTraffic::Prefill, f.compute.get());
        const Reading old(chunk, before, f.compute.get());
        r.end_prefill_step();
        // Counted without being read on demand, the absent records become worth a copy.
        const std::uint64_t fills = r.policy().stats().fills;
        const auto accounted      = round_use(absent, ids);
        r.account_round(accounted);
        r.settle(accounted.waits_us, kAllFills, f.compute.get());
        exchanged += r.policy().stats().fills - fills;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        gate.open();
        CUDA_CHECK(cudaStreamSynchronize(f.compute.get()));
        old.expect_right("a chunk queued before an exchange");
    }
    check(exchanged >= absent.size(), "background copies replace others");
}

// The routed ids of a chunk of 4,096 columns: one route to each of `experts`, the rest to expert 0,
// which is at home on the primary.
std::vector<std::int32_t> wide_routes(std::span<const std::int32_t> experts) {
    std::vector<std::int32_t> routed(std::size_t{4096} * Geometry::moe.top_k, 0);
    std::ranges::copy(experts, routed.begin());
    return routed;
}

// Staging ends while its last chunk is queued, as when a prefill is cancelled, and the idle engine
// starts background copies at once.
void test_reuse_after_staging(const RecordFile& file) {
    Fixture f(file);
    Residency& r = *f.residency;
    const std::array<std::int32_t, kExtents> all{0, 1, 2};
    r.reclaim(all, f.compute.get());
    ExpertStaging staging = r.begin_staging(f.compute.get());
    r.publish(f.compute.get());
    std::vector<std::int32_t> absent;
    for (std::int32_t e = kPrimary; e < kPrimary + kTail; ++e) {
        if (r.policy().slot_of(e) < 0) { absent.push_back(e); }
    }
    // The least valuable ones: a background copy of another record must follow into their slots.
    absent.erase(absent.begin(), absent.end() - kStaging);
    Gate gate(f.compute.get());
    const PreparedExperts chunk =
        r.prepare(0, wide_routes(absent), ExpertTraffic::Prefill, f.compute.get());
    check(r.uses(ExpertTraffic::Prefill).demand_copies == kStaging,
          "records with a single route are staged");
    const Reading queued(chunk, absent, f.compute.get());
    r.end_prefill_step();
    staging = {};
    check(r.plan_fills(f.compute.get()), "the freed slots get background copies");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    gate.open();
    CUDA_CHECK(cudaStreamSynchronize(f.compute.get()));
    queued.expect_right("a staged chunk queued before the end of its prefill");
    while (r.plan_fills(f.compute.get())) { std::this_thread::yield(); }
    run_round(f, readable(r), false);
}

// Mirrors of records that only the helper's bank holds: at the start, in a running engine, and one
// whose slot the KV pool takes while the helper still copies the record.
void test_bank_mirrors(const RecordFile& file) {
    Bank bank;
    Fixture f(file, &bank);
    Residency& r = *f.residency;
    check(r.policy().slot_of(kBanked) >= 0 && bank.reads == 1, "the start reads the bank");
    const std::vector<std::int32_t> first = range(kBanked, kBanked + 5);
    const auto resident                   = [&](const std::vector<std::int32_t>& experts) {
        return std::ranges::all_of(experts,
                                   [&](std::int32_t e) { return r.policy().slot_of(e) >= 0; });
    };
    run_round(f, first, true);
    for (std::int32_t step = 0; step < 500 && !resident(first); ++step) {
        run_round(f, first, true);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    check(resident(first), "records of the bank get mirrors");
    run_round(f, first, true);
    check_masks(r);

    const std::array<std::int32_t, kExtents> all{0, 1, 2};
    const std::vector<std::int32_t> second = range(kBanked + 5, kBanked + 12);
    std::ptrdiff_t cancelled               = 0;
    for (std::int32_t step = 0; step < 20; ++step) {
        const std::vector<std::int32_t>& wanted = step % 2 == 0 ? second : first;
        bank.held                               = true;
        for (std::int32_t round = 0; round < 60 && bank.reading() < 2; ++round) {
            run_round(f, wanted, true);
        }
        r.reclaim(all, f.compute.get());
        for (std::int32_t extent = 0; extent < kExtents; ++extent) {
            for (std::int32_t k = 0; k < kSlotsPerExtent; ++k) {
                CUDA_CHECK(
                    cudaMemsetAsync(f.extent_slot(extent, k), 0xAB, kBytes, f.compute.get()));
            }
        }
        const std::ptrdiff_t reading = bank.reading();
        bank.held                    = false;
        // Rounds until the wanted mirrors have displaced those of the other set in the few slots
        // that are left. run_round reads every one that is there.
        const auto mirrored = [&] {
            return std::ranges::count_if(
                wanted, [&](std::int32_t e) { return r.policy().slot_of(e) >= 0; });
        };
        for (std::int32_t round = 0; round < 200 && mirrored() < 3; ++round) {
            run_round(f, wanted, true);
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        check(mirrored() >= 3,
              "mirrors arrive after cancelled ones: " + std::to_string(mirrored()));
        run_round(f, wanted, false);
        while (r.plan_fills(f.compute.get())) { std::this_thread::yield(); }
        CUDA_CHECK(cudaStreamSynchronize(f.compute.get()));
        cancelled += reading;
        std::vector<std::byte> slot(kBytes);
        for (std::int32_t extent = 0; extent < kExtents; ++extent) {
            for (std::int32_t k = 0; k < kSlotsPerExtent; ++k) {
                CUDA_CHECK(cudaMemcpy(slot.data(), f.extent_slot(extent, k), kBytes,
                                      cudaMemcpyDeviceToHost));
                check(std::ranges::all_of(slot, [](std::byte b) { return b == std::byte{0xAB}; }),
                      "a cancelled mirror was written into a page of the KV pool");
            }
        }
        check_masks(r);
        r.return_extents(all, f.compute.get());
    }
    check(cancelled > 0, "the KV pool took slots while the helper was copying");
}

// The helper's mask takes mirrors back while their layer does not wait for the helper, a part at a
// time, and only the mask: the mirrors stay resident.
void test_resting_mirrors(const RecordFile& file) {
    Bank bank;
    Fixture f(file, &bank, true);
    Residency& r        = *f.residency;
    const auto resident = [&] {
        std::int32_t mirrors = 0;
        for (std::int32_t e = kPrimary + kTail; e < kE; ++e) {
            mirrors += r.policy().slot_of(e) >= 0 ? 1 : 0;
        }
        return mirrors;
    };
    const std::vector<std::int32_t> routed = range(kPrimary + kTail, kPrimary + kTail + 60);
    for (std::int32_t cycle = 0; cycle < 3; ++cycle) {
        for (std::int32_t round = 0; round < 60; ++round) {
            run_round(f, routed, true, nullptr, 40.0F);
            check_masks(r);
        }
        while (r.plan_fills(f.compute.get())) { std::this_thread::yield(); }
        run_round(f, routed, false, nullptr, 40.0F);
        check(r.policy().mirror_share(0) == r.policy().kMirrorShares && resident() > 0,
              "mirrors compute while the layer waits for the helper");
        const std::int32_t before = resident();
        bool part                 = false;
        for (std::int32_t round = 0; round < 60; ++round) {
            run_round(f, routed, false, nullptr, 0.0F);
            check_masks(r);
            part = part || (r.policy().mirror_share(0) > 0 &&
                            r.policy().mirror_share(0) < r.policy().kMirrorShares);
        }
        check(part && r.policy().mirror_share(0) == 0 && resident() == before,
              "mirrors rest while the layer does not wait");
    }
}

// KV writes an extent and leaves; the extent's slots take copies again while those writes are
// queued.
void test_reuse_after_give_back(const RecordFile& file) {
    Fixture f(file);
    Residency& r = *f.residency;
    const std::array<std::int32_t, 1> top{2};
    r.reclaim(top, f.compute.get());
    {
        Gate gate(f.compute.get());
        for (std::int32_t k = 0; k < kSlotsPerExtent; ++k) {
            CUDA_CHECK(cudaMemsetAsync(f.extent_slot(2, k), 0xAB, kBytes, f.compute.get()));
        }
        r.return_extents(top, f.compute.get());
        check(r.plan_fills(f.compute.get()), "a returned extent gets background copies");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    while (r.plan_fills(f.compute.get())) { std::this_thread::yield(); }
    run_round(f, readable(r), false);
}

// A reclaim between two chunks of a prefill moves copies that both chunks read.
void test_upload_between_chunks(const RecordFile& file) {
    Fixture f(file);
    Residency& r = *f.residency;
    // Make the slots outside extent 2 worthless enough that its copies move: use what it holds.
    std::vector<std::int32_t> inside;
    for (std::int32_t e = kPrimary; e < kPrimary + kTail; ++e) {
        const std::int32_t slot = r.policy().slot_of(e);
        if (slot >= kFixed + 2 * kSlotsPerExtent) { inside.push_back(e); }
    }
    check(inside.size() == kSlotsPerExtent, "extent 2 starts full");
    for (std::int32_t i = 0; i < 40; ++i) { run_round(f, inside, false); }
    r.publish(f.compute.get());
    const std::vector<std::int32_t> experts = range(0, kPrimary + kTail);
    Gate gate(f.compute.get());
    const PreparedExperts one = r.prepare(0, experts, ExpertTraffic::Prefill, f.compute.get());
    const Reading first(one, experts, f.compute.get());
    r.end_prefill_step();
    const std::array<std::int32_t, 1> top{2};
    r.reclaim(top, f.compute.get());
    for (const std::int32_t e : inside) {
        const std::int32_t slot = r.policy().slot_of(e);
        check(slot >= 0 && slot < kFixed + 2 * kSlotsPerExtent, "a used copy moves");
    }
    for (std::int32_t k = 0; k < kSlotsPerExtent; ++k) {
        CUDA_CHECK(cudaMemsetAsync(f.extent_slot(2, k), 0xAB, kBytes, f.compute.get()));
    }
    r.publish(f.compute.get());
    const PreparedExperts two = r.prepare(0, experts, ExpertTraffic::Prefill, f.compute.get());
    const Reading second(two, experts, f.compute.get());
    r.end_prefill_step();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    gate.open();
    CUDA_CHECK(cudaStreamSynchronize(f.compute.get()));
    first.expect_right("the chunk before the reclaim");
    second.expect_right("the chunk after the reclaim");
}

// The KV pool takes slots into which background copies are running.
void test_cancelled_copies(const RecordFile& file) {
    Fixture f(file);
    Residency& r = *f.residency;
    const std::array<std::int32_t, 1> top{2};
    for (std::int32_t i = 0; i < 20; ++i) {
        r.reclaim(top, f.compute.get());
        r.return_extents(top, f.compute.get());
        static_cast<void>(r.plan_fills(f.compute.get()));
        r.reclaim(top, f.compute.get());
        for (std::int32_t k = 0; k < kSlotsPerExtent; ++k) {
            CUDA_CHECK(cudaMemsetAsync(f.extent_slot(2, k), 0xAB, kBytes, f.compute.get()));
        }
        CUDA_CHECK(cudaStreamSynchronize(f.compute.get()));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<std::uint8_t> page(kBytes);
        for (std::int32_t k = 0; k < kSlotsPerExtent; ++k) {
            CUDA_CHECK(
                cudaMemcpy(page.data(), f.extent_slot(2, k), kBytes, cudaMemcpyDeviceToHost));
            check(std::ranges::all_of(page, [](std::uint8_t b) { return b == 0xAB; }),
                  "a cancelled copy landed after the KV pool's write");
        }
        r.return_extents(top, f.compute.get());
        while (r.plan_fills(f.compute.get())) { std::this_thread::yield(); }
    }
    run_round(f, readable(r), false);
}

// A table that changed since the last upload would lead kernels to old addresses.
void test_forgotten_publish(const RecordFile& file) {
    Fixture f(file);
    Residency& r = *f.residency;
    r.publish(f.compute.get());
    const std::array<std::int32_t, 1> top{2};
    r.reclaim(top, f.compute.get());
    bool refused = false;
    try {
        static_cast<void>(
            r.prepare(0, std::array{kPrimary}, ExpertTraffic::Decode, f.compute.get()));
    } catch (const std::logic_error&) { refused = true; }
    check(refused, "prepare refuses a changed table that was not published");
}

// A prefill step's work is held on a stream of its own while rounds run, settle and exchange
// copies. Every copy it reads stays where it is until the step ends, and its staging slots are its
// own.
void test_prefill_beside_rounds(const RecordFile& file) {
    Fixture f(file);
    Residency& r = *f.residency;
    const std::array<std::int32_t, kExtents> all{0, 1, 2};
    r.reclaim(all, f.compute.get()); // so that the rounds' records compete for the fixed slots
    const CudaStream prefill;
    const CudaEvent settled(cudaEventDisableTiming);
    std::mt19937_64 random(5);
    const std::vector<std::int32_t> tail   = range(0, kPrimary + kTail);
    const std::vector<std::int32_t> routed = wide_routes(tail);
    std::uint64_t moved                    = 0;
    for (std::int32_t step = 0; step < 60; ++step) {
        std::optional<ExpertStaging> staging;
        if (step % 2 == 0) { staging.emplace(r.begin_staging(f.compute.get())); }
        CUDA_CHECK(cudaEventRecord(settled.get(), f.compute.get()));
        CUDA_CHECK(cudaStreamWaitEvent(prefill.get(), settled.get(), 0));
        // Before the gate, which then opens first if a check throws.
        std::deque<Reading> readings;
        Gate gate(prefill.get());
        const PreparedExperts chunk = r.prepare(0, routed, ExpertTraffic::Prefill, prefill.get());
        const Reading& held         = readings.emplace_back(chunk, tail, prefill.get());
        std::vector<std::int32_t> slots;
        for (const std::int32_t e : tail) { slots.push_back(r.policy().slot_of(e)); }
        const auto exchanges = [&] {
            const auto& stats = r.policy().stats();
            return stats.fills + stats.demand_copies;
        };
        const std::uint64_t before = exchanges();
        for (std::int32_t round = 0; round < 3; ++round) {
            std::vector<std::int32_t> experts{0};
            for (std::int32_t e = kPrimary; e < kStored; ++e) {
                if (random() % 3 == 0) { experts.push_back(e); }
            }
            run_round(f, experts, true, &readings);
        }
        moved += exchanges() - before;
        for (std::size_t i = 0; i < tail.size(); ++i) {
            check(slots[i] < 0 || r.policy().slot_of(tail[i]) == slots[i],
                  "a copy left its slot while a prefill read it");
        }
        gate.open();
        CUDA_CHECK(cudaStreamSynchronize(prefill.get()));
        held.expect_right("a prefill beside rounds");
        r.end_prefill_step();
    }
    check(moved > 60, "the rounds exchange copies beside the prefill: " + std::to_string(moved));
}

// While a prefill step is open or a background copy is queued, a round queues no demand copy: it
// reads the record in host RAM. Afterwards it copies again.
void test_no_demand_copy_behind_others(const RecordFile& file) {
    Fixture f(file);
    Residency& r = *f.residency;
    const std::array<std::int32_t, kExtents> all{0, 1, 2};
    r.reclaim(all, f.compute.get());
    const auto absent = [&] {
        std::vector<std::int32_t> records;
        for (std::int32_t e = kPrimary; e < kPrimary + kTail && records.size() < 2; ++e) {
            if (r.policy().slot_of(e) < 0) { records.push_back(e); }
        }
        return records;
    };
    // A round that routes two absent tail records, left open until `finish` has run.
    const auto round = [&](bool in_place, const std::string& what, const auto& finish) {
        const std::vector<std::int32_t> experts = absent();
        check(experts.size() == 2, "two tail records are absent");
        const ExpertCacheUses before = r.uses(ExpertTraffic::Decode);
        const PreparedExperts prepared =
            r.prepare(0, experts, ExpertTraffic::Decode, f.compute.get());
        const Reading reading(prepared, experts, f.compute.get());
        check(r.uses(ExpertTraffic::Decode) == before, "unsettled demand uses are not committed");
        finish();
        CUDA_CHECK(cudaStreamSynchronize(f.compute.get()));
        reading.expect_right(what);
        std::vector<std::int32_t> ids;
        const auto accounted = round_use(experts, ids);
        r.account_round(accounted);
        r.settle(accounted.waits_us, 0, f.compute.get());
        const ExpertCacheUses after = r.uses(ExpertTraffic::Decode);
        const std::uint64_t copied  = in_place ? 0 : experts.size();
        check(after.demand_copies - before.demand_copies == copied &&
                  after.mapped_reads - before.mapped_reads == experts.size() - copied &&
                  prepared.deferred != in_place,
              what + ": " + std::to_string(after.demand_copies - before.demand_copies) +
                  " demand copies");
    };
    const auto nothing = [] {};

    r.publish(f.compute.get());
    r.begin_prefill_step();
    round(true, "a round beside a prefill step", nothing);
    r.end_prefill_step();
    r.publish(f.compute.get());
    round(false, "a round after the step", nothing);

    r.publish(f.compute.get());
    const std::array<std::int32_t, 1> top{2};
    {
        Gate gate(f.compute.get());
        r.return_extents(top, f.compute.get());
        check(r.plan_fills(f.compute.get()), "background copies wait behind the held stream");
        round(true, "a round behind background copies", [&] { gate.open(); });
    }
    while (r.plan_fills(f.compute.get())) { std::this_thread::yield(); }
    // All tail records may be resident now; a smaller cache has absent ones again.
    r.reclaim(top, f.compute.get());
    r.publish(f.compute.get());
    round(false, "a round after the background copies", nothing);
}

// A round fails after its copies were claimed: closing lanes stays possible, and every later use
// reports the first cause.
void test_failure(const RecordFile& file) {
    Fixture f(file);
    Residency& r = *f.residency;
    const std::array<std::int32_t, kExtents> all{0, 1, 2};
    r.reclaim(all, f.compute.get());
    std::vector<std::int32_t> absent;
    for (std::int32_t e = kPrimary; e < kPrimary + kTail; ++e) {
        if (r.policy().slot_of(e) < 0) { absent.push_back(e); }
    }
    r.publish(f.compute.get());
    check(r.prepare(0, absent, ExpertTraffic::Decode, f.compute.get()).deferred, "open claims");
    r.fail(std::make_exception_ptr(std::runtime_error("the round failed")));
    check(r.uses(ExpertTraffic::Decode) == ExpertCacheUses{} &&
              std::ranges::all_of(r.lookup_counts(), [](auto count) { return count == 0; }),
          "a failed demand round contributes no diagnostic or placement counts");
    r.fail(std::make_exception_ptr(std::runtime_error("a later failure")));
    r.return_extents(all, f.compute.get());
    std::string cause;
    try {
        r.reclaim(all, f.compute.get());
    } catch (const std::runtime_error& error) { cause = error.what(); }
    check(cause == "the round failed", "the first failure is the one reported");
}

void test_random_walk(const RecordFile& file) {
    Fixture f(file);
    Residency& r = *f.residency;
    std::mt19937_64 random(11);
    const auto below = [&](std::int32_t n) {
        return static_cast<std::int32_t>(random() % static_cast<std::uint64_t>(n));
    };
    std::array<bool, kExtents> lent{};
    std::optional<ExpertStaging> staging;
    for (std::int32_t step = 0; step < 600; ++step) {
        std::vector<std::int32_t> experts;
        for (std::int32_t e = 0; e < kStored; ++e) {
            if (below(3) == 0) { experts.push_back(e); }
        }
        if (experts.empty()) { experts.push_back(0); }
        run_round(f, experts, below(2) == 0);
        std::vector<std::int32_t> taken, returned;
        for (std::int32_t x = 0; x < kExtents; ++x) {
            if (below(5) != 0) { continue; }
            bool& state = lent[static_cast<std::size_t>(x)];
            (state ? returned : taken).push_back(x);
            state = !state;
        }
        if (!taken.empty()) {
            r.reclaim(taken, f.compute.get());
            for (const std::int32_t x : taken) {
                for (std::int32_t k = 0; k < kSlotsPerExtent; ++k) {
                    CUDA_CHECK(cudaMemsetAsync(f.extent_slot(x, k), 0xAB, kBytes, f.compute.get()));
                }
            }
        }
        if (!returned.empty()) { r.return_extents(returned, f.compute.get()); }
        if (below(6) == 0) {
            if (staging) {
                staging.reset();
            } else {
                staging.emplace(r.begin_staging(f.compute.get()));
            }
        }
        if (below(4) == 0) { static_cast<void>(r.plan_fills(f.compute.get())); }
        check_masks(r);
        // A chunk over everything the primary computes in prefill.
        r.publish(f.compute.get());
        const std::vector<std::int32_t> routed = wide_routes(range(0, kPrimary + kTail));
        const PreparedExperts chunk = r.prepare(0, routed, ExpertTraffic::Prefill, f.compute.get());
        const Reading reading(chunk, range(0, kPrimary + kTail), f.compute.get());
        r.end_prefill_step();
        CUDA_CHECK(cudaStreamSynchronize(f.compute.get()));
        reading.expect_right("a prefill chunk of the walk");
    }
    const auto& decode  = r.uses(ExpertTraffic::Decode);
    const auto& prefill = r.uses(ExpertTraffic::Prefill);
    check(decode.demand_copies > 100 && decode.mirrors > 10 && decode.tail_copies > 100 &&
              prefill.demand_copies > 100 && prefill.mapped_reads > 100,
          "the walk covers every way a record is read: " + std::to_string(decode.demand_copies) +
              " demand copies, " + std::to_string(decode.mirrors) + " mirrors, " +
              std::to_string(decode.tail_copies) + " tail copies; prefill " +
              std::to_string(prefill.demand_copies) + " staged, " +
              std::to_string(prefill.mapped_reads) + " mapped");
}
} // namespace

int main() {
    // Before the first CUDA call: a stream that shares one of the default 8 hardware queues with
    // one that a Gate holds would wait for the gate, too.
    if (setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0) != 0) {
        std::perror("setenv");
        return 1;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "skipped: no CUDA device\n";
        return 77;
    }
    try {
        const RecordFile file;
        // The name first, so that a hang shows where.
        const auto run = [&file](const char* name, void (*test)(const RecordFile&)) {
            std::cout << name << std::endl;
            test(file);
        };
        run("test_start", test_start);
        run("test_reuse_after_settle", test_reuse_after_settle);
        run("test_replacement_within_a_round", test_replacement_within_a_round);
        run("test_mirror_dropped_within_a_round", test_mirror_dropped_within_a_round);
        run("test_exchange_behind_chunk", test_exchange_behind_chunk);
        run("test_reuse_after_staging", test_reuse_after_staging);
        run("test_reuse_after_give_back", test_reuse_after_give_back);
        run("test_bank_mirrors", test_bank_mirrors);
        run("test_resting_mirrors", test_resting_mirrors);
        run("test_upload_between_chunks", test_upload_between_chunks);
        run("test_cancelled_copies", test_cancelled_copies);
        run("test_forgotten_publish", test_forgotten_publish);
        run("test_prefill_beside_rounds", test_prefill_beside_rounds);
        run("test_no_demand_copy_behind_others", test_no_demand_copy_behind_others);
        run("test_failure", test_failure);
        run("test_random_walk", test_random_walk);
    } catch (const std::exception& error) {
        std::cerr << "expert cache residency: " << error.what() << '\n';
        return 1;
    }
    std::cout << "expert cache residency tests passed\n";
    return 0;
}
