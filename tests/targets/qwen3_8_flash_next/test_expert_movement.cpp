// Adaptive residency's executor (runtime/expert_offload/expert_movement.h) against a simulated
// device (docs/maintainer/qwen3.8-flash-next-adaptive-residency.md §17.6, test 2). The simulated
// device keeps every stream as a FIFO of operations that run in a random interleaving, so copies,
// fences and snapshots complete in random order: the CUDA movement stream, the R9700's x4 stream
// and its execution stream, the service stream, and the fill and refill copy streams that read
// mapped host records across boundaries. P and bank slots hold a record identity; RAM slots hold
// real record bytes, which the executor checksums. Rounds between boundaries read records through
// the tables (the service stream, settled at the boundary) and through host addresses (the fill and
// copy streams, unsettled), run R9700 rounds that read the bank table, queue mirror readbacks on
// the x4 stream, and create and drop flex copies (demand admission, refill and KV reclaims), so a
// commit meets records that hold a tail copy or a mirror. The device's commit applies the
// moe_expert_residency_commit contract and refuses a wrong pre-state.
//
// Randomized runs drive the real ExpertMovement::service with the policy's epochs and scripted
// exchanges of every kind, valid or not, and check after every boundary and every device step:
// the directory's validate() (one durable copy per record, slot <-> record bijection), that each
// record's durable slot holds its bytes, the tables and bitsets against the directory, the bank
// table before every R9700 round, that no RAM slot is released while a reader queued before
// its fence is pending, and that every reader saw the record it was queued for
// (freed slots are poisoned). Some runs inject a failed copy, a corrupted copy into RAM or a
// refused commit, which must stop the boundary with nothing committed for the move. Each run
// ends quiescent with every exchange finished, no busy mark and all RAM slack free. Focused cases
// check each exchange kind's edge order, commits and bank entries, the waits for slack behind
// fences, the refusal of a record two queues request, a stale request and the failure paths.
// Busy marks are checked at quiescence and through the refusal of busy records.
//
// The simulated device states the device-side ordering itself (a copy into a P slot after the
// latest commit, fences over the three host-record readers, a synchronous commit), so this test
// covers the executor, not ExpertMovementCudaHip; the real-artifact adaptive-residency Engine
// modes cover that.

#include "runtime/expert_offload_names.h"
#include "runtime/expert_offload/expert_directory.h"
#include "runtime/expert_offload/expert_helper_placement.h"
#include "runtime/expert_offload/expert_movement.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::targets::qwen3_8_flash_next;
using ops::MoeExpertCodec;
using Ticket = ExpertMovementDevice::Ticket;

constexpr std::int32_t kRecords   = ops::kMoeExperts; // one layer
constexpr std::size_t kWords      = kRecords / 32;
constexpr std::int32_t kFlexSlots = 24;
// Word 0 of a record's bytes: the tag in the top 16 bits and the record code below.
constexpr std::uint64_t kStampTag  = 0x5EEDULL << 48;
constexpr std::uint64_t kStampMask = 0xFFFFULL << 48;
// Fake device addresses of P, H and flex slots (never dereferenced).
constexpr std::uint64_t kPrimaryBase = 0x7f0000000000;
constexpr std::uint64_t kHelperBase  = 0x7e0000000000;
constexpr std::uint64_t kFlexBase    = 0x7d0000000000;
constexpr std::uint64_t kSlotSpan    = 0x400000;

void check(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

constexpr std::size_t at(ExpertLocation location) { return static_cast<std::size_t>(location); }

constexpr std::size_t at(MoeExpertCodec codec) { return static_cast<std::size_t>(codec); }

std::size_t bytes_of(MoeExpertCodec codec) {
    return static_cast<std::size_t>(ops::moe_expert_record_bytes(codec));
}

std::uint64_t flex_address(std::int32_t slot) {
    return kFlexBase + static_cast<std::uint64_t>(slot) * kSlotSpan;
}

// Records per location and codec ([location][codec]); RAM gets kMoeRamSlackSlots more slots
// of each codec.
using Counts = std::array<std::array<std::int32_t, kMoeExpertClasses>, kExpertLocations>;

// A placement of one layer: codecs, slot pools and the RAM pool's bytes. Every record's bytes are
// a random template of its codec with word 0 replaced by its stamp.
class World {
public:
    World(std::uint32_t seed, const Counts& counts) {
        std::mt19937_64 rng(seed);
        std::vector<std::int32_t> order(kRecords);
        for (std::int32_t code = 0; code < kRecords; ++code) {
            order[static_cast<std::size_t>(code)] = code;
        }
        std::shuffle(order.begin(), order.end(), rng);
        codecs_.resize(kRecords);
        std::array<std::array<std::vector<std::int32_t>, kMoeExpertClasses>, kExpertLocations>
            members;
        std::size_t next = 0;
        for (std::size_t location = 0; location < kExpertLocations; ++location) {
            for (std::size_t codec = 0; codec < kMoeExpertClasses; ++codec) {
                for (std::int32_t i = 0; i < counts[location][codec]; ++i) {
                    const std::int32_t code                 = order.at(next++);
                    codecs_[static_cast<std::size_t>(code)] = static_cast<MoeExpertCodec>(codec);
                    members[location][codec].push_back(code);
                }
            }
        }
        check(next == order.size(), "counts must place every record");
        std::size_t ram_bytes = 0;
        for (std::size_t codec = 0; codec < kMoeExpertClasses; ++codec) {
            const std::size_t slots = members[at(ExpertLocation::Ram)][codec].size() +
                                      static_cast<std::size_t>(kMoeRamSlackSlots);
            ram_bytes += slots * bytes_of(static_cast<MoeExpertCodec>(codec));
        }
        ram_.assign(ram_bytes + ops::kMoeRecordAlignment, std::byte{0});
        std::byte* host = ram_.data() + (ops::kMoeRecordAlignment -
                                         reinterpret_cast<std::uintptr_t>(ram_.data()) %
                                             ops::kMoeRecordAlignment);
        ram_begin_      = reinterpret_cast<std::uint64_t>(host);
        ram_end_        = ram_begin_ + ram_bytes;
        for (std::size_t codec = 0; codec < kMoeExpertClasses; ++codec) {
            templates_[codec].resize(bytes_of(static_cast<MoeExpertCodec>(codec)) / 8);
            for (std::uint64_t& word : templates_[codec]) { word = rng(); }
        }
        for (auto& location : pools_) { location.resize(kMoeExpertClasses); }
        for (std::size_t location = 0; location < kExpertLocations; ++location) {
            for (std::size_t codec = 0; codec < kMoeExpertClasses; ++codec) {
                const auto loc   = static_cast<ExpertLocation>(location);
                const auto bytes = bytes_of(static_cast<MoeExpertCodec>(codec));
                const std::vector<std::int32_t>& codes = members[location][codec];
                const std::size_t slots =
                    codes.size() +
                    (loc == ExpertLocation::Ram ? static_cast<std::size_t>(kMoeRamSlackSlots) : 0);
                for (std::size_t index = 0; index < slots; ++index) {
                    ExpertSlot slot;
                    slot.record = index < codes.size() ? codes[index] : -1;
                    if (loc == ExpertLocation::Ram) {
                        slot.host    = host;
                        slot.address = reinterpret_cast<std::uint64_t>(host);
                        host += bytes;
                        if (slot.record >= 0) { write(slot.host, slot.record, false); }
                    } else {
                        const std::uint64_t base =
                            loc == ExpertLocation::Primary ? kPrimaryBase : kHelperBase;
                        slot.address = base + (codec * 1024 + index) * kSlotSpan;
                    }
                    pools_[location][codec].push_back(slot);
                }
            }
        }
        std::vector<std::byte> scratch(
            std::max(bytes_of(MoeExpertCodec::F3G32), bytes_of(MoeExpertCodec::Nvfp4G16)));
        checksums_.resize(kRecords);
        for (std::int32_t code = 0; code < kRecords; ++code) {
            write(scratch.data(), code, false);
            checksums_[static_cast<std::size_t>(code)] = expert_record_checksum(
                std::span(scratch.data(), bytes_of(codecs_[static_cast<std::size_t>(code)])));
        }
    }

    World(const World&)            = delete;
    World& operator=(const World&) = delete;

    // A directory of the startup placement, with the RAM pool's bytes restored to it (an
    // earlier directory's moves rewrote them).
    [[nodiscard]] std::unique_ptr<ExpertDirectory> directory() const {
        for (const ExpertSlot& slot : pools_[at(ExpertLocation::Ram)][0]) { restore(slot); }
        for (const ExpertSlot& slot : pools_[at(ExpertLocation::Ram)][1]) { restore(slot); }
        std::vector<ExpertRecordClass> classes;
        classes.reserve(codecs_.size());
        for (const MoeExpertCodec codec : codecs_) { classes.push_back(moe_record_class(codec)); }
        return std::make_unique<ExpertDirectory>(classes, kMoeClassBytes, pools_);
    }

    [[nodiscard]] MoeExpertCodec codec(std::int32_t code) const {
        return codecs_.at(static_cast<std::size_t>(code));
    }

    [[nodiscard]] const std::vector<std::uint64_t>& checksums() const { return checksums_; }

    [[nodiscard]] bool ram(std::uint64_t address) const {
        return address >= ram_begin_ && address < ram_end_;
    }

    // Writes record `code`'s bytes to `host`; corrupt changes one word after the stamp, so the
    // stamp still names the record but its checksum fails. code < 0 writes the poison pattern
    // of `bytes` bytes.
    void write(std::byte* host, std::int32_t code, bool corrupt, std::size_t bytes = 0) const {
        if (code < 0) {
            std::memset(host, 0xFF, bytes);
            return;
        }
        const std::vector<std::uint64_t>& words = templates_[at(codec(code))];
        std::memcpy(host, words.data(), words.size() * sizeof(std::uint64_t));
        const std::uint64_t stamp = kStampTag | static_cast<std::uint64_t>(code);
        std::memcpy(host, &stamp, sizeof(stamp));
        if (corrupt) { host[8] = static_cast<std::byte>(~std::to_integer<int>(host[8])); }
    }

    // The record whose stamp the bytes at `host` carry, -1 for any other contents.
    [[nodiscard]] static std::int32_t read(const std::byte* host) {
        std::uint64_t stamp = 0;
        std::memcpy(&stamp, host, sizeof(stamp));
        if ((stamp & kStampMask) != kStampTag || (stamp & ~kStampMask) >= kRecords) { return -1; }
        return static_cast<std::int32_t>(stamp & ~kStampMask);
    }

private:
    // The RAM pool is the World's own memory, so restoring it does not change the placement.
    void restore(const ExpertSlot& slot) const {
        if (slot.record >= 0) { write(slot.host, slot.record, false); }
    }

    std::vector<MoeExpertCodec> codecs_;
    ExpertDirectory::Pools pools_;
    std::vector<std::byte> ram_;
    std::uint64_t ram_begin_ = 0, ram_end_ = 0;
    std::array<std::vector<std::uint64_t>, kMoeExpertClasses> templates_;
    std::vector<std::uint64_t> checksums_;
};

// The device: streams as FIFO lanes of operations, the record contents of P and bank slots, and
// the tables the executor's commits and bank entries write.
class SimDevice final : public ExpertMovementDevice {
public:
    enum class Lane : std::uint8_t { Movement, X4, HipExec, Service, Fill, Copy };
    static constexpr std::size_t kLanes = 6;

    // A failure to inject at the next opportunity.
    enum class Fault : std::uint8_t { None, CopyFailure, CorruptRamCopy, RefuseCommit };

    SimDevice(const World& world, const ExpertDirectory& directory)
        : world_(world), expert_(kRecords), host_(kRecords), bank_(kRecords, 0),
          slot_index_(kRecords, -1), owner_(kFlexSlots, -1), local_(kWords), eligible_(kWords),
          mirror_(kWords), route_counts_(kRecords, 0) {
        for (std::int32_t code = 0; code < kRecords; ++code) {
            const auto r                = static_cast<std::size_t>(code);
            expert_[r]                  = moe_durable_expert_entry(directory, code);
            host_[r]                    = moe_durable_host_entry(directory, code);
            const ExpertSlotId id       = directory.slot_of(code);
            const std::uint64_t address = directory.slot(id).address;
            if (id.location == ExpertLocation::Helper) {
                bank_[r] = address | static_cast<std::uint64_t>(moe_codec(id.record_class));
            }
            if (id.location != ExpertLocation::Ram) { content_[address] = code; }
        }
        moe_write_bitsets(directory, local_, eligible_, mirror_);
    }

    // ExpertMovementDevice.
    [[nodiscard]] Ticket copy(ExpertMoveEdge edge, const ExpertSlot& from, const ExpertSlot& to,
                              std::size_t bytes) override {
        const bool gen5 =
            edge == ExpertMoveEdge::PrimaryToRam || edge == ExpertMoveEdge::RamToPrimary;
        Op op{.kind = Op::Kind::Copy, .edge = edge, .from = from.address, .to = to.address};
        op.bytes = bytes;
        if (edge == ExpertMoveEdge::RamToPrimary) { op.wait = last_commit_; }
        const Ticket ticket = issue(gen5 ? Lane::Movement : Lane::X4, op);
        copy_tickets_.insert(ticket);
        if (!gen5) { x4_live_.insert(ticket); }
        edges_.push_back(edge);
        return ticket;
    }

    [[nodiscard]] std::int32_t x4_copies_in_flight() const override {
        return static_cast<std::int32_t>(x4_live_.size()) + readbacks_;
    }

    [[nodiscard]] bool done(Ticket ticket) override {
        check(live_.contains(ticket), "done() of an unknown or retired ticket");
        const bool complete = outstanding_.at(ticket) == 0;
        if (complete && fault_ == Fault::CopyFailure && copy_tickets_.contains(ticket)) {
            fault_ = Fault::None;
            throw std::runtime_error("injected copy failure");
        }
        return complete;
    }

    void retire(Ticket ticket) override {
        if (live_.erase(ticket) == 0) { throw std::logic_error("retiring an unknown ticket"); }
        x4_live_.erase(ticket);
        copy_tickets_.erase(ticket);
    }

    void commit(std::span<const ExpertCommit> moves, std::span<const Ticket> after,
                cudaStream_t /*stream*/) override {
        check(!moves.empty() && moves.size() <= kMaxCommitEntries, "commit batch size");
        std::vector<ExpertCommitEntry> entries;
        for (const ExpertCommit& move : moves) { entries.push_back(moe_commit_entry(move)); }
        for (const Ticket ticket : after) {
            check(live_.contains(ticket) && outstanding_.at(ticket) == 0 &&
                      copy_tickets_.contains(ticket),
                  "a commit waits on a copy that is not a done copy");
        }
        // The commit's error read synchronizes the service stream.
        drain(Lane::Service);
        if (fault_ == Fault::RefuseCommit) {
            fault_ = Fault::None;
            throw ExpertMoveError("injected commit refusal");
        }
        ++commit_calls_;
        std::int32_t failed = 0;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (!apply(entries[i]) && failed == 0) { failed = static_cast<std::int32_t>(i) + 1; }
        }
        // The marker stays queued: a copy into a P slot runs only after it.
        if (failed != 0) {
            refused_ = true;
            throw ExpertMoveError("simulated commit refused entry " + std::to_string(failed - 1));
        }
        last_commit_ = encode(issue(Lane::Service, Op{.kind = Op::Kind::Mark}));
    }

    void write_bank_entry(std::int32_t code, std::uint64_t bank_address,
                          std::optional<Ticket> after) override {
        // The helper's MoE entry: address | codec, 0 for a record moved out.
        const std::uint64_t entry =
            bank_address == 0 ? 0 : bank_address | static_cast<std::uint64_t>(world_.codec(code));
        Op op{.kind = Op::Kind::BankEntry, .code = code, .entry = entry};
        if (after) {
            check(x4_live_.contains(*after) && outstanding_.at(*after) == 0,
                  "a bank entry follows a copy that is not a done x4 copy");
            op.wait = encode(*after);
        }
        lanes_[lane(Lane::HipExec)].push_back(op);
        bank_entries_.emplace_back(code, entry);
    }

    [[nodiscard]] Ticket fence_host_readers(cudaStream_t /*stream*/) override {
        const Ticket ticket = issue(Lane::Service, Op{.kind = Op::Kind::Mark});
        for (const Lane reader : {Lane::Fill, Lane::Copy}) {
            lanes_[lane(reader)].push_back(Op{.kind = Op::Kind::Mark, .ticket = encode(ticket)});
            ++outstanding_.at(ticket);
        }
        return ticket;
    }

    [[nodiscard]] Ticket snapshot(cudaStream_t /*stream*/) override {
        return issue(Lane::Service, Op{.kind = Op::Kind::Snapshot});
    }

    [[nodiscard]] std::span<const std::int64_t> snapshot_counts() const override {
        return counts_snapshot_;
    }

    [[nodiscard]] std::span<const std::int32_t> snapshot_slots() const override {
        return slots_snapshot_;
    }

    void synchronize() noexcept override {
        try {
            drain(Lane::Movement);
        } catch (const std::exception& error) { violations_.emplace_back(error.what()); }
    }

    // Test driver.
    void inject(Fault fault) { fault_ = fault; }

    [[nodiscard]] Fault pending_fault() const { return fault_; }

    void freeze(Lane frozen, bool value) { frozen_[lane(frozen)] = value; }

    // Runs one operation of a random unfrozen lane among Movement, X4, Service, Fill and Copy
    // whose head can run; false when none can.
    bool step(std::mt19937& rng) {
        std::vector<Lane> ready;
        for (const Lane candidate :
             {Lane::Movement, Lane::X4, Lane::Service, Lane::Fill, Lane::Copy}) {
            const std::deque<Op>& ops = lanes_[lane(candidate)];
            if (!frozen_[lane(candidate)] && !ops.empty() && can_run(ops.front())) {
                ready.push_back(candidate);
            }
        }
        if (ready.empty()) { return false; }
        run_head(ready[std::uniform_int_distribution<std::size_t>(0, ready.size() - 1)(rng)]);
        return true;
    }

    // Runs every unfrozen lane to empty.
    void drain_all() {
        for (std::size_t i = 0; i < kLanes; ++i) {
            if (!frozen_[i]) { drain(static_cast<Lane>(i)); }
        }
    }

    // A settled boundary: every round's service-stream and R9700 work has completed.
    void settle_rounds() {
        drain(Lane::Service);
        drain(Lane::HipExec);
    }

    // A scripted round: `lookups` routed lookups of `code`, with a flex copy of it when `flex`
    // (whatever its admission set).
    void script_lookups(std::int32_t code, std::int64_t lookups, bool flex) {
        const auto r = static_cast<std::size_t>(code);
        route_counts_[r] += lookups;
        if (!flex) { return; }
        const auto free = std::ranges::find(owner_, -1);
        if (slot_index_[r] >= 0 || free == owner_.end()) {
            throw std::logic_error("script_lookups: no free flex slot or already flex-held");
        }
        const auto slot = static_cast<std::int32_t>(free - owner_.begin());
        *free           = code;
        slot_index_[r]  = slot;
        expert_[r]      = flex_address(slot) | 1U;
    }

    // One round between boundaries: route counts for the policy, flex copies created and dropped,
    // reads of records through the tables (service stream), through host addresses (fill and copy
    // streams), an R9700 round and mirror readbacks.
    void issue_round(std::mt19937& rng, const ExpertDirectory& directory) {
        std::uniform_int_distribution<std::int32_t> record(0, kRecords - 1);
        std::uniform_int_distribution<int> percent(0, 99);
        for (int i = 0; i < 48; ++i) {
            route_counts_[static_cast<std::size_t>(record(rng))] +=
                std::uniform_int_distribution<std::int64_t>(1, 400)(rng);
        }
        for (int i = 0; i < 6; ++i) {
            if (percent(rng) < 50) {
                add_flex(record(rng));
            } else {
                drop_flex(std::uniform_int_distribution<std::int32_t>(0, kFlexSlots - 1)(rng));
            }
        }
        for (int i = 0; i < 8; ++i) {
            const std::int32_t code     = record(rng);
            const auto r                = static_cast<std::size_t>(code);
            const std::uint64_t address = expert_[r] & ~std::uint64_t{1};
            if (slot_index_[r] < 0 && address != 0) {
                lanes_[lane(Lane::Service)].push_back(
                    Op{.kind = Op::Kind::Read, .code = code, .from = address});
            }
        }
        for (const Lane reader : {Lane::Fill, Lane::Copy}) {
            for (int i = 0; i < 3; ++i) {
                const std::int32_t code     = record(rng);
                const std::uint64_t address = host_[static_cast<std::size_t>(code)] & ~1ULL;
                if (address != 0) {
                    lanes_[lane(reader)].push_back(
                        Op{.kind = Op::Kind::Read, .code = code, .from = address});
                }
            }
        }
        lanes_[lane(Lane::HipExec)].push_back(Op{.kind = Op::Kind::HelperRound});
        if (percent(rng) < 30) {
            const std::int32_t code = record(rng);
            if (directory.location(code) == ExpertLocation::Helper) {
                lanes_[lane(Lane::X4)].push_back(
                    Op{.kind = Op::Kind::Readback,
                       .code = code,
                       .from = directory.slot(directory.slot_of(code)).address});
                ++readbacks_;
            }
        }
    }

    // The checks of every step: violations seen by the device, every record's bytes at its
    // durable slot, the tables and bitsets against the directory, and no RAM slot released while
    // a reader queued before its fence is pending.
    void check_state(const ExpertDirectory& directory) const {
        if (!violations_.empty()) { throw std::runtime_error(violations_.front()); }
        directory.validate();
        for (std::int32_t code = 0; code < kRecords; ++code) {
            const auto r              = static_cast<std::size_t>(code);
            const ExpertSlotId id     = directory.slot_of(code);
            const ExpertSlot& durable = directory.slot(id);
            check(content(durable.address) == code,
                  "record " + std::to_string(code) + " is not at its durable slot (location " +
                      std::to_string(at(id.location)) + ", index " + std::to_string(id.index) +
                      ", holding " + std::to_string(content(durable.address)) + ")");
            const std::int32_t flex = slot_index_[r];
            check(flex < 0 ? expert_[r] == moe_durable_expert_entry(directory, code)
                           : expert_[r] == (flex_address(flex) | 1U) &&
                                 owner_[static_cast<std::size_t>(flex)] == code,
                  "expert table of record " + std::to_string(code));
            check(host_[r] == moe_durable_host_entry(directory, code),
                  "host table of record " + std::to_string(code));
        }
        std::vector<std::uint32_t> local(kWords), eligible(kWords), mirror(kWords);
        moe_write_bitsets(directory, local, eligible, mirror);
        check(local == local_ && eligible == eligible_ && mirror == mirror_,
              "device bitsets differ from the directory");
        std::map<std::uint64_t, const ExpertSlot*> ram_slots;
        for (std::size_t codec = 0; codec < kMoeExpertClasses; ++codec) {
            for (const ExpertSlot& slot :
                 directory.pool(ExpertLocation::Ram, static_cast<ExpertRecordClass>(codec))) {
                ram_slots[slot.address] = &slot;
            }
        }
        for (const Lane reader : {Lane::Fill, Lane::Copy}) {
            for (const Op& op : lanes_[lane(reader)]) {
                if (op.kind != Op::Kind::Read) { continue; }
                const ExpertSlot& slot = *ram_slots.at(op.from);
                check(slot.record == op.code || slot.busy,
                      "a RAM slot was released while a reader of record " +
                          std::to_string(op.code) + " queued before its fence is pending");
            }
        }
    }

    // The bank table before an R9700 round: the entry of every H record and 0 elsewhere.
    void check_bank(const ExpertDirectory& directory) const {
        for (std::int32_t code = 0; code < kRecords; ++code) {
            const ExpertSlotId id = directory.slot_of(code);
            const std::uint64_t want =
                id.location == ExpertLocation::Helper
                    ? directory.slot(id).address |
                          static_cast<std::uint64_t>(moe_codec(id.record_class))
                    : 0;
            check(bank_[static_cast<std::size_t>(code)] == want,
                  "bank entry of record " + std::to_string(code));
        }
    }

    [[nodiscard]] const std::vector<ExpertMoveEdge>& edges() const { return edges_; }

    [[nodiscard]] const std::vector<std::pair<std::int32_t, std::uint64_t>>& bank_entries() const {
        return bank_entries_;
    }

    [[nodiscard]] std::int64_t commit_calls() const { return commit_calls_; }

    [[nodiscard]] bool refused() const { return refused_; }

    [[nodiscard]] std::int32_t content(std::uint64_t address) const {
        if (world_.ram(address)) {
            return World::read(reinterpret_cast<const std::byte*>(address)); // NOLINT
        }
        const auto found = content_.find(address);
        return found == content_.end() ? -1 : found->second;
    }

private:
    struct Op {
        enum class Kind : std::uint8_t {
            Copy,
            Mark,
            Snapshot,
            BankEntry,
            Read,
            Readback,
            HelperRound
        };

        Kind kind            = Kind::Mark;
        std::uint64_t ticket = 0; // 0: none; otherwise the ticket value + 1
        std::uint64_t wait   = 0; // as ticket: an operation that must have run first
        ExpertMoveEdge edge  = ExpertMoveEdge::PrimaryToRam;
        std::int32_t code    = -1; // BankEntry, Read and Readback
        std::uint64_t entry  = 0;  // BankEntry
        std::uint64_t from = 0, to = 0;
        std::size_t bytes = 0;
    };

    static constexpr std::size_t lane(Lane value) { return static_cast<std::size_t>(value); }

    // An Op's reference to a ticket (0 is none).
    static constexpr std::uint64_t encode(Ticket ticket) {
        return static_cast<std::uint64_t>(ticket) + 1;
    }

    Ticket issue(Lane target, Op op) {
        const auto ticket    = static_cast<Ticket>(next_ticket_++);
        op.ticket            = encode(ticket);
        outstanding_[ticket] = 1;
        live_.insert(ticket);
        lanes_[lane(target)].push_back(op);
        return ticket;
    }

    [[nodiscard]] bool ran(std::uint64_t encoded) const {
        if (encoded == 0) { return true; }
        const auto found = outstanding_.find(static_cast<Ticket>(encoded - 1));
        return found == outstanding_.end() || found->second == 0;
    }

    [[nodiscard]] bool can_run(const Op& op) const { return ran(op.wait); }

    // Runs the lane's head, first running what it waits for (a stream wait).
    void run_head(Lane target) {
        std::deque<Op>& ops = lanes_[lane(target)];
        const Op op         = ops.front();
        while (!ran(op.wait)) {
            bool progressed = false;
            for (std::size_t i = 0; i < kLanes && !progressed; ++i) {
                for (const Op& queued : lanes_[i]) {
                    if (queued.ticket == op.wait) {
                        run_head(static_cast<Lane>(i));
                        progressed = true;
                        break;
                    }
                }
            }
            check(progressed, "a stream waits on work that is not queued");
        }
        ops.pop_front();
        execute(op);
        if (op.ticket != 0) { --outstanding_.at(static_cast<Ticket>(op.ticket - 1)); }
    }

    void drain(Lane target) {
        while (!lanes_[lane(target)].empty()) { run_head(target); }
    }

    void execute(const Op& op) {
        switch (op.kind) {
        case Op::Kind::Copy: {
            const std::int32_t source = content(op.from);
            if (op.edge == ExpertMoveEdge::PrimaryToRam || op.edge == ExpertMoveEdge::HelperToRam) {
                const bool corrupt = fault_ == Fault::CorruptRamCopy;
                if (corrupt) { fault_ = Fault::None; }
                world_.write(reinterpret_cast<std::byte*>(op.to), source, corrupt, // NOLINT
                             op.bytes);
            } else {
                content_[op.to] = source;
            }
            break;
        }
        case Op::Kind::Mark:
            break;
        case Op::Kind::Snapshot:
            counts_snapshot_ = route_counts_;
            slots_snapshot_  = slot_index_;
            break;
        case Op::Kind::BankEntry:
            bank_[static_cast<std::size_t>(op.code)] = op.entry;
            break;
        case Op::Kind::Readback:
            --readbacks_;
            [[fallthrough]];
        case Op::Kind::Read:
            if (content(op.from) != op.code) {
                violations_.push_back("a reader of record " + std::to_string(op.code) +
                                      " found other bytes");
            }
            break;
        case Op::Kind::HelperRound:
            for (std::int32_t code = 0; code < kRecords; ++code) {
                const auto r              = static_cast<std::size_t>(code);
                const bool local          = ((local_[r / 32] >> (r % 32)) & 1U) != 0;
                const std::uint64_t entry = bank_[r];
                if ((entry != 0) == local ||
                    (entry != 0 && content(entry & ~std::uint64_t{1}) != code)) {
                    violations_.push_back("an R9700 round found a wrong bank entry for record " +
                                          std::to_string(code));
                }
            }
            break;
        }
    }

    [[nodiscard]] bool bit(const std::vector<std::uint32_t>& bits, std::size_t r) const {
        return ((bits[r / 32] >> (r % 32)) & 1U) != 0;
    }

    static void set_bit(std::vector<std::uint32_t>& bits, std::size_t r, bool value) {
        const std::uint32_t mask = 1U << (r % 32);
        bits[r / 32]             = value ? (bits[r / 32] | mask) : (bits[r / 32] & ~mask);
    }

    // ops::moe_expert_residency_commit for one entry; false (nothing changed) on a mismatch.
    bool apply(const ExpertCommitEntry& entry) {
        const auto word = [&entry](ops::MoeResidencyEntryWord w) {
            return static_cast<std::uint64_t>(entry[static_cast<std::size_t>(w)]);
        };
        const auto r            = static_cast<std::size_t>(word(ops::MoeResidencyEntryWord::Code));
        const std::int32_t flex = slot_index_[r];
        const bool pre_state =
            host_[r] == word(ops::MoeResidencyEntryWord::ExpectedHost) &&
            (flex < 0 ? expert_[r] == word(ops::MoeResidencyEntryWord::ExpectedExpert)
                      : expert_[r] == (flex_address(flex) | 1U) &&
                            owner_[static_cast<std::size_t>(flex)] == static_cast<std::int32_t>(r));
        if (!pre_state) { return false; }
        if (flex >= 0) {
            owner_[static_cast<std::size_t>(flex)] = -1;
            slot_index_[r]                         = -1;
        }
        expert_[r]              = word(ops::MoeResidencyEntryWord::Expert);
        host_[r]                = word(ops::MoeResidencyEntryWord::Host);
        const std::uint64_t set = word(ops::MoeResidencyEntryWord::Bits);
        set_bit(local_, r, (set & ops::kMoeResidencyLocal) != 0);
        set_bit(eligible_, r, (set & ops::kMoeResidencyEligible) != 0);
        set_bit(mirror_, r, (set & ops::kMoeResidencyMirror) != 0);
        return true;
    }

    // Demand admission or refill gives an F3 record of the admission set or the mirror domain a
    // flex copy; demand eviction or a KV reclaim drops one.
    void add_flex(std::int32_t code) {
        const auto r = static_cast<std::size_t>(code);
        if (slot_index_[r] >= 0 || !(bit(eligible_, r) || bit(mirror_, r))) { return; }
        const auto free = std::ranges::find(owner_, -1);
        if (free == owner_.end()) { return; }
        const auto slot = static_cast<std::int32_t>(free - owner_.begin());
        *free           = code;
        slot_index_[r]  = slot;
        expert_[r]      = flex_address(slot) | 1U;
    }

    void drop_flex(std::int32_t slot) {
        const std::int32_t code = owner_[static_cast<std::size_t>(slot)];
        if (code < 0) { return; }
        const auto r                           = static_cast<std::size_t>(code);
        owner_[static_cast<std::size_t>(slot)] = -1;
        slot_index_[r]                         = -1;
        expert_[r]                             = host_[r];
    }

    const World& world_;
    std::array<std::deque<Op>, kLanes> lanes_;
    std::array<bool, kLanes> frozen_{};
    std::map<Ticket, std::int32_t> outstanding_;
    std::set<Ticket> live_, x4_live_, copy_tickets_;
    std::uint64_t next_ticket_ = 0;
    std::uint64_t last_commit_ = 0;
    std::int32_t readbacks_    = 0;
    std::map<std::uint64_t, std::int32_t> content_;
    std::vector<std::uint64_t> expert_, host_, bank_;
    std::vector<std::int32_t> slot_index_, owner_;
    std::vector<std::uint32_t> local_, eligible_, mirror_;
    std::vector<std::int64_t> route_counts_, counts_snapshot_;
    std::vector<std::int32_t> slots_snapshot_;
    std::vector<ExpertMoveEdge> edges_;
    std::vector<std::pair<std::int32_t, std::uint64_t>> bank_entries_;
    std::vector<std::string> violations_;
    std::int64_t commit_calls_ = 0;
    bool refused_              = false;
    Fault fault_               = Fault::None;
};

// An executor over a fresh directory of `world` and its simulated device.
struct Rig {
    std::unique_ptr<ExpertDirectory> directory;
    SimDevice* device = nullptr;
    std::unique_ptr<ExpertMovement> movement;

    Rig(const World& world, const ExpertMovementParams& params,
        std::span<const std::uint64_t> prior)
        : directory(world.directory()) {
        auto owned = std::make_unique<SimDevice>(world, *directory);
        device     = owned.get();
        movement   = std::make_unique<ExpertMovement>(
            params, prior,
            ExpertMovement::Resources{.directory     = directory.get(),
                                      .device        = std::move(owned),
                                      .checksums     = world.checksums(),
                                      .record_epochs = true});
    }

    // One boundary with every stream run to completion after it; returns service's result.
    bool eager_boundary() {
        device->settle_rounds();
        const bool outstanding = movement->service(nullptr);
        device->drain_all();
        device->check_state(*directory);
        return outstanding;
    }

    // Boundaries until service reports no outstanding work (at most `limit`).
    void run_to_idle(int limit = 64) {
        for (int i = 0; i < limit; ++i) {
            if (!eager_boundary()) { return; }
        }
        throw std::runtime_error("the executor did not become idle");
    }

    // Idle: no busy mark, every RAM pool has its slack free, each location holds its records.
    void check_quiescent(const Counts& counts) const {
        check(movement->idle(), "executor not idle");
        for (std::int32_t code = 0; code < kRecords; ++code) {
            check(!directory->busy(code), "a busy record at quiescence");
        }
        for (std::size_t location = 0; location < kExpertLocations; ++location) {
            for (std::size_t codec = 0; codec < kMoeExpertClasses; ++codec) {
                std::int32_t held = 0, empty = 0;
                for (const ExpertSlot& slot :
                     directory->pool(static_cast<ExpertLocation>(location),
                                     static_cast<ExpertRecordClass>(codec))) {
                    check(!slot.busy, "a busy slot at quiescence");
                    (slot.record >= 0 ? held : empty) += 1;
                }
                check(held == counts[location][codec], "a location's record count changed");
                check(empty == (location == at(ExpertLocation::Ram) ? kMoeRamSlackSlots : 0),
                      "RAM slack is not all free at quiescence");
            }
        }
    }
};

// The first record of `codec` at `location`, skipping `skip` of them.
std::int32_t find(const ExpertDirectory& directory, ExpertLocation location, MoeExpertCodec codec,
                  std::int32_t skip = 0) {
    for (const ExpertSlot& slot : directory.pool(location, moe_record_class(codec))) {
        if (slot.record >= 0 && skip-- == 0) { return slot.record; }
    }
    throw std::logic_error("no such record");
}

template <typename Error, typename F>
void expect_error(F&& f, const std::string& message) {
    try {
        std::invoke(std::forward<F>(f));
    } catch (const Error&) { return; }
    throw std::runtime_error("expected an error: " + message);
}

constexpr Counts kFocusedCounts{{{{120, 140}}, {{100, 120}}, {{12, 20}}}};

// Each exchange kind and codec alone: its edges in order, its commits and bank entries, the
// swapped slots, and the fenced RAM slot freed at the end.
void focused_kinds(const World& world, std::span<const std::uint64_t> prior) {
    struct Kind {
        ExpertExchangeKind kind;
        ExpertLocation up, down;
        std::vector<ExpertMoveEdge> edges;
        std::int64_t commits;
    };

    const Kind kinds[] = {
        {ExpertExchangeKind::PrimaryRam,
         ExpertLocation::Ram,
         ExpertLocation::Primary,
         {ExpertMoveEdge::PrimaryToRam, ExpertMoveEdge::RamToPrimary},
         2},
        {ExpertExchangeKind::HelperRam,
         ExpertLocation::Ram,
         ExpertLocation::Helper,
         {ExpertMoveEdge::HelperToRam, ExpertMoveEdge::RamToHelper},
         2},
        {ExpertExchangeKind::PrimaryHelper,
         ExpertLocation::Helper,
         ExpertLocation::Primary,
         {ExpertMoveEdge::PrimaryToRam, ExpertMoveEdge::HelperToRam, ExpertMoveEdge::RamToPrimary,
          ExpertMoveEdge::RamToHelper},
         3},
    };
    for (const Kind& kind : kinds) {
        for (const auto codec : {MoeExpertCodec::F3G32, MoeExpertCodec::Nvfp4G16}) {
            Rig rig(world, ExpertMovementParams{}, prior);
            const std::int32_t up        = find(*rig.directory, kind.up, codec);
            const std::int32_t down      = find(*rig.directory, kind.down, codec);
            const ExpertSlotId up_from   = rig.directory->slot_of(up);
            const ExpertSlotId down_from = rig.directory->slot_of(down);
            rig.movement->request({.kind = kind.kind, .up = up, .down = down});
            rig.run_to_idle();
            const std::string label = "kind " + std::to_string(static_cast<int>(kind.kind)) +
                                      " codec " + std::to_string(static_cast<int>(codec));
            check(rig.device->edges() == kind.edges, label + ": edges");
            check(rig.movement->stats().commits == kind.commits &&
                      rig.device->commit_calls() == kind.commits,
                  label + ": commits");
            check(rig.movement->stats().completed[static_cast<std::size_t>(kind.kind)] == 1,
                  label + ": not completed");
            check(rig.directory->slot_of(up) == down_from, label + ": up is not in down's slot");
            const ExpertSlotId down_to = rig.directory->slot_of(down);
            check(kind.kind == ExpertExchangeKind::PrimaryHelper
                      ? down_to == up_from
                      : down_to.location == ExpertLocation::Ram,
                  label + ": down's destination");
            std::vector<std::pair<std::int32_t, std::uint64_t>> bank;
            const auto entry = [&](std::int32_t code) {
                const ExpertSlotId id = rig.directory->slot_of(code);
                return rig.directory->slot(id).address |
                       static_cast<std::uint64_t>(moe_codec(id.record_class));
            };
            if (kind.kind == ExpertExchangeKind::HelperRam) {
                bank = {{down, 0}, {up, entry(up)}};
            } else if (kind.kind == ExpertExchangeKind::PrimaryHelper) {
                bank = {{up, 0}, {down, entry(down)}};
            }
            check(rig.device->bank_entries() == bank, label + ": bank entries");
            rig.device->settle_rounds();
            rig.device->check_bank(*rig.directory);
            rig.check_quiescent(kFocusedCounts);
        }
    }
}

// The epoch's split of RAM lookups into flex-served and mapped, per codec, at the executor: a
// flex-held RAM record counts as flex, an unheld one as mapped, and a mirror (an H record in a
// flex slot) and a P record count for neither; the epoch record then carries the decayed totals.
void focused_ram_split(const World& world, std::span<const std::uint64_t> prior) {
    ExpertMovementParams params;
    params.epoch_rounds = 1;
    Rig rig(world, params, prior);
    const ExpertDirectory& directory = *rig.directory;
    const std::int32_t f3_held   = find(directory, ExpertLocation::Ram, MoeExpertCodec::F3G32, 0);
    const std::int32_t f3_mapped = find(directory, ExpertLocation::Ram, MoeExpertCodec::F3G32, 1);
    const std::int32_t nvfp4     = find(directory, ExpertLocation::Ram, MoeExpertCodec::Nvfp4G16);
    const std::int32_t mirror    = find(directory, ExpertLocation::Helper, MoeExpertCodec::F3G32);
    const std::int32_t primary   = find(directory, ExpertLocation::Primary, MoeExpertCodec::F3G32);
    rig.device->script_lookups(f3_held, 600, true);
    rig.device->script_lookups(f3_mapped, 200, false);
    rig.device->script_lookups(nvfp4, 400, false);
    rig.device->script_lookups(mirror, 300, true);
    rig.device->script_lookups(primary, 500, false);
    rig.movement->note_round({});
    // The first boundary requests the epoch's snapshot, the second reads it and plans.
    for (int boundary = 0; boundary < 2; ++boundary) {
        rig.device->settle_rounds();
        (void)rig.movement->service(nullptr);
        rig.device->drain_all();
    }
    const ExpertMovementTelemetry telemetry = rig.movement->take_telemetry();
    check(telemetry.epochs == 1 && telemetry.recent_epochs.size() == 1, "one epoch");
    const ExpertMovementEpoch& epoch = telemetry.recent_epochs.front();
    // Index 0 is NVFP4 and 1 is F3 (MoeExpertCodec order); the first epoch's totals are undecayed.
    check(epoch.ram_flex[0] == 0.0 && epoch.ram_mapped[0] == 400.0 && epoch.ram_flex[1] == 600.0 &&
              epoch.ram_mapped[1] == 200.0,
          "the epoch's RAM lookups split by flex state and codec");
    check(epoch.lookups[static_cast<std::size_t>(ExpertServedFrom::TailFlex)] == 600 &&
              epoch.lookups[static_cast<std::size_t>(ExpertServedFrom::Mirror)] == 300,
          "the served-from classes agree with the split");
}

// Slack held by fences: with the fill stream stopped no freed RAM slot passes its fence, so an
// exchange beyond the slack waits at the head of its queue (not dropped) and starts once the
// fences pass. A record two queues request is refused the second time, and a request whose
// records are not where its kind says is dropped.
void focused_queues(const World& world, std::span<const std::uint64_t> prior) {
    {
        ExpertMovementParams params;
        params.gen5_starts    = 16;
        params.gen5_in_flight = 16;
        Rig rig(world, params, prior);
        constexpr std::int32_t kExchanges = kMoeRamSlackSlots + 2;
        for (std::int32_t i = 0; i < kExchanges; ++i) {
            rig.movement->request(
                {.kind = ExpertExchangeKind::PrimaryRam,
                 .up   = find(*rig.directory, ExpertLocation::Ram, MoeExpertCodec::F3G32, i),
                 .down = find(*rig.directory, ExpertLocation::Primary, MoeExpertCodec::F3G32, i)});
        }
        rig.device->freeze(SimDevice::Lane::Fill, true);
        for (int i = 0; i < 16; ++i) { check(rig.eager_boundary(), "work is outstanding"); }
        const ExpertMovementStats& stats = rig.movement->stats();
        check(stats.started[0] == kMoeRamSlackSlots && stats.completed[0] == stats.started[0] &&
                  stats.dropped == 0,
              "exchanges beyond the slack must wait for the fences");
        rig.device->freeze(SimDevice::Lane::Fill, false);
        rig.run_to_idle();
        check(stats.completed[0] == kExchanges && stats.dropped == 0,
              "the waiting exchanges must start once the fences pass");
        rig.check_quiescent(kFocusedCounts);
    }
    {
        Rig rig(world, ExpertMovementParams{}, prior);
        const std::int32_t up = find(*rig.directory, ExpertLocation::Ram, MoeExpertCodec::F3G32);
        rig.movement->request(
            {.kind = ExpertExchangeKind::PrimaryRam,
             .up   = up,
             .down = find(*rig.directory, ExpertLocation::Primary, MoeExpertCodec::F3G32)});
        rig.movement->request(
            {.kind = ExpertExchangeKind::HelperRam,
             .up   = up,
             .down = find(*rig.directory, ExpertLocation::Helper, MoeExpertCodec::F3G32)});
        rig.movement->request(
            {.kind = ExpertExchangeKind::HelperRam,
             .up   = find(*rig.directory, ExpertLocation::Helper, MoeExpertCodec::F3G32),
             .down = find(*rig.directory, ExpertLocation::Helper, MoeExpertCodec::F3G32, 1)});
        rig.run_to_idle();
        const ExpertMovementStats& stats = rig.movement->stats();
        check(stats.completed == std::array<std::int64_t, 3>{1, 0, 0} && stats.dropped == 2,
              "a busy record and a stale request must be dropped");
        rig.check_quiescent(kFocusedCounts);
    }
}

// Failures stop the boundary before the move commits: a failed copy propagates its error and a
// corrupted copy into RAM fails its checksum, both with the record still durable at its source;
// a refused commit throws ExpertMoveError.
void focused_failures(const World& world, std::span<const std::uint64_t> prior) {
    const auto run = [&](ExpertExchangeKind kind, ExpertLocation down_at, SimDevice::Fault fault,
                         const auto& expect) {
        Rig rig(world, ExpertMovementParams{}, prior);
        const std::int32_t up   = find(*rig.directory, ExpertLocation::Ram, MoeExpertCodec::F3G32);
        const std::int32_t down = find(*rig.directory, down_at, MoeExpertCodec::F3G32);
        const ExpertSlotId down_from = rig.directory->slot_of(down);
        rig.movement->request({.kind = kind, .up = up, .down = down});
        rig.device->inject(fault);
        expect([&] {
            for (int i = 0; i < 16; ++i) { static_cast<void>(rig.eager_boundary()); }
        });
        if (fault != SimDevice::Fault::RefuseCommit) {
            check(rig.directory->slot_of(down) == down_from && rig.movement->stats().commits == 0,
                  "a failed move must not commit");
            rig.device->check_state(*rig.directory);
        }
    };
    run(ExpertExchangeKind::HelperRam, ExpertLocation::Helper, SimDevice::Fault::CopyFailure,
        [](const auto& f) { expect_error<std::runtime_error>(f, "copy failure"); });
    run(ExpertExchangeKind::PrimaryRam, ExpertLocation::Primary, SimDevice::Fault::CorruptRamCopy,
        [](const auto& f) { expect_error<ExpertMoveError>(f, "corrupted copy"); });
    run(ExpertExchangeKind::HelperRam, ExpertLocation::Helper, SimDevice::Fault::RefuseCommit,
        [](const auto& f) { expect_error<ExpertMoveError>(f, "refused commit"); });
}

// One randomized run: epochs of random route counts, scripted exchanges of every kind (valid,
// stale or overlapping), random device progress and an optional injected failure, then a drain
// to quiescence.
void random_run(std::uint32_t seed, const World& world, const Counts& counts, int boundaries) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> percent(0, 99);
    ExpertMovementParams params;
    params.half_life_lookups = 16384.0;
    params.hysteresis        = 1.0 + 0.25 * (seed % 2);
    params.margin_lookups    = 0.0;
    params.guard_lookups     = seed % 3 == 0 ? 2048.0 : 0.0;
    params.epoch_rounds      = 1 + static_cast<std::int32_t>(seed % 3);
    params.epoch_exchanges   = 4 + static_cast<std::int32_t>(seed % 8);
    params.gen5_starts       = 1 + static_cast<std::int32_t>(seed % 2);
    params.gen5_in_flight    = 1 + static_cast<std::int32_t>(seed % 3);
    params.x4_starts         = 1;
    params.x4_in_flight      = 1 + static_cast<std::int32_t>((seed / 2) % 2);
    params.criticality_gate  = seed % 4 != 0;
    params.poison_freed      = true;
    std::vector<std::uint64_t> prior(kRecords);
    for (std::uint64_t& count : prior) {
        count = std::uniform_int_distribution<std::uint64_t>(0, 1000)(rng);
    }
    Rig rig(world, params, prior);
    // Every third run injects one failure at a random boundary.
    const auto fault =
        seed % 3 == 1 ? static_cast<SimDevice::Fault>(1 + (seed / 3) % 3) : SimDevice::Fault::None;
    const int fault_boundary = std::uniform_int_distribution<int>(1, boundaries / 2)(rng);
    const std::string label  = "seed " + std::to_string(seed);
    // One boundary; nullopt when the injected failure stopped it, which must leave every record
    // durable where the directory says (a refused commit has already moved the host directory).
    const auto boundary = [&]() -> std::optional<bool> {
        rig.device->settle_rounds();
        rig.device->check_bank(*rig.directory);
        bool outstanding = false;
        try {
            outstanding = rig.movement->service(nullptr);
        } catch (const std::exception& error) {
            if (fault == SimDevice::Fault::None ||
                rig.device->pending_fault() != SimDevice::Fault::None || rig.device->refused()) {
                throw std::runtime_error(label + ": " + error.what());
            }
            if (fault != SimDevice::Fault::RefuseCommit) {
                rig.device->check_state(*rig.directory);
            }
            return std::nullopt;
        }
        rig.device->check_state(*rig.directory);
        return outstanding;
    };
    const auto pick = [&](ExpertLocation location) {
        const ExpertSlotId any = rig.directory->slot_of(
            std::uniform_int_distribution<std::int32_t>(0, kRecords - 1)(rng));
        const std::span<const ExpertSlot> pool = rig.directory->pool(location, any.record_class);
        const ExpertSlot& slot =
            pool[std::uniform_int_distribution<std::size_t>(0, pool.size() - 1)(rng)];
        return slot.record;
    };
    std::uniform_int_distribution<std::int32_t> record(0, kRecords - 1);
    for (int round = 0; round < boundaries; ++round) {
        if (fault != SimDevice::Fault::None && round == fault_boundary) {
            rig.device->inject(fault);
        }
        // Scripted exchanges: half at their kind's locations (possibly busy, of two codecs or
        // an empty slot), half anywhere.
        for (int i = 0; i < 2; ++i) {
            if (percent(rng) >= 25) { continue; }
            const auto kind = static_cast<ExpertExchangeKind>(percent(rng) % 3);
            ExpertExchange exchange{.kind = kind, .up = record(rng), .down = record(rng)};
            if (percent(rng) < 50) {
                exchange.up =
                    pick(kind == ExpertExchangeKind::PrimaryHelper ? ExpertLocation::Helper
                                                                   : ExpertLocation::Ram);
                exchange.down =
                    pick(kind == ExpertExchangeKind::HelperRam ? ExpertLocation::Helper
                                                               : ExpertLocation::Primary);
            }
            rig.movement->request(exchange);
        }
        if (!boundary()) { return; }
        const ExpertMovementTelemetry telemetry = rig.movement->take_telemetry();
        for (std::int32_t code = 0; code < kRecords; ++code) {
            check(telemetry.locations[static_cast<std::size_t>(code)] ==
                      static_cast<std::uint8_t>(rig.directory->location(code)),
                  label + ": telemetry location");
        }
        RoundSides sides;
        sides.helper       = true;
        sides.valid        = percent(rng) < 90;
        sides.replay_us    = 1000.0;
        sides.cuda_wait_us = std::uniform_real_distribution<double>(0.0, 400.0)(rng);
        sides.hip_busy_us  = std::uniform_real_distribution<double>(400.0, 900.0)(rng);
        rig.movement->note_round(sides);
        rig.device->issue_round(rng, *rig.directory);
        const int steps = std::uniform_int_distribution<int>(0, 12)(rng);
        for (int i = 0; i < steps && rig.device->step(rng); ++i) {
            rig.device->check_state(*rig.directory);
        }
    }
    // Drain: no more rounds, so no more epochs; planned and scripted work finishes.
    for (int i = 0; i < 4096; ++i) {
        const std::optional<bool> outstanding = boundary();
        if (!outstanding) { return; }
        if (!*outstanding) {
            check(fault == SimDevice::Fault::None ||
                      rig.device->pending_fault() != SimDevice::Fault::None,
                  label + ": an injected failure was absorbed");
            rig.check_quiescent(counts);
            const ExpertMovementStats& stats = rig.movement->stats();
            check(stats.epochs > 0 && stats.commits > 0, label + ": the run moved nothing");
            return;
        }
        while (rig.device->step(rng)) { rig.device->check_state(*rig.directory); }
    }
    throw std::runtime_error(label + ": did not drain");
}

} // namespace

int main() {
    try {
        const World focused(7, kFocusedCounts);
        const std::vector<std::uint64_t> zero(kRecords, 0);
        focused_kinds(focused, zero);
        focused_queues(focused, zero);
        focused_ram_split(focused, zero);
        focused_failures(focused, zero);
        for (std::uint32_t seed = 0; seed < 12; ++seed) {
            const Counts counts{{{{static_cast<std::int32_t>(100 + seed), 140}},
                                 {{100, static_cast<std::int32_t>(130 - seed)}},
                                 {{16, 26}}}};
            const World world(seed, counts);
            random_run(seed, world, counts, 300);
        }
        std::cout << "expert movement executor: ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
