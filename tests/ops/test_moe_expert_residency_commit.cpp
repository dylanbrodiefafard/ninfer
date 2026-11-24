// moe_expert_residency_commit and the self-validating moe_expert_cache_refill_publish against an
// independent host model of their contracts
// (docs/maintainer/qwen3.8-flash-next-adaptive-residency.md §17.3). Random tiered cache states
// over two layers put every record in one durable location (a pinned fixed slot, the helper bank
// or mapped host memory), give flex copies to random mapped F3 records (tail copies) and helper F3
// records (mirrors), and derive the tables, the local, eligible and mirror-domain bitsets and the
// mirror count from that placement. Each round commits a random set of distinct records to random
// other locations, including records that hold a flex copy (which must commit and release their
// slot, counting a mirror out of the domain only from its pre-commit bit), and injects pre-state
// mismatches that must skip their entry and set the error word. The expert, host and slot-index
// tables, every bitset, the pool owners and reference counters and the mirror count are compared
// exactly after every commit. A refill case reserves a tail record and a mirror, commits both away
// and publishes: each reservation must return its slot empty, the mirror with its count. A
// concurrent case queues a commit on one forked stream while another runs a decode layer's demand
// admission, the commit of its fills and a refill select (the same tables, bitset words and mirror
// state); the commit moves NVFP4 records, which neither admission nor refill reads beyond their
// codec, so every interleaving must equal the sequential order: the run's interleaving is
// compared with it exactly. The `--sanitizer` case runs one round of each, the concurrent case
// included (design review H4), for compute-sanitizer; racecheck covers each kernel's shared
// memory, not global-memory races between the streams, which the disjointness argument excludes.

#include "core/device.h"
#include "ninfer/ops/moe_expert_cache.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <iterator>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kLayers  = 2;
constexpr std::int32_t kRecords = kLayers * ops::kMoeExperts;
constexpr std::int32_t kWords   = kLayers * ops::kMoeExpertMaskWords;
constexpr std::int32_t kFlex    = 48;
constexpr std::uint64_t kF3     = 1;

enum class Location : std::uint8_t { Primary, Helper, Ram };

// Addresses are table values only: the Ops never touch record bytes, so they need not be mapped.
constexpr std::uint64_t kPrimaryBase = 0x7f0000000000;
constexpr std::uint64_t kRamBase     = 0x7e0000000000;
constexpr std::uint64_t kFlexBase    = 0x7d0000000000;
constexpr std::uint64_t kRecordSpan  = 0x400000;

std::uint64_t flex_address(std::int32_t slot) {
    return kFlexBase + static_cast<std::uint64_t>(slot) * kRecordSpan;
}

// The host model: placement plus every device array the Ops read or write.
struct Model {
    std::vector<std::uint64_t> codec;
    std::vector<Location> location;
    std::vector<std::uint64_t> expert, host;
    std::vector<std::int32_t> slot_index;
    std::vector<std::int32_t> owner;
    std::vector<std::uint8_t> referenced;
    std::vector<std::uint32_t> local, eligible, domain;
    std::array<std::int32_t, ops::kMoeMirrorActivityEntries> activity{};
    std::int32_t next_primary = 0, next_ram = 0;
    // Each pinned record's slot number, which its fixed-slot address encodes.
    std::vector<std::uint64_t> slot_of;
};

void set_bit(std::vector<std::uint32_t>& bits, std::int32_t code, bool value) {
    const auto word = static_cast<std::size_t>(code / 32);
    const auto bit  = 1U << (code % 32);
    bits[word]      = value ? (bits[word] | bit) : (bits[word] & ~bit);
}

bool bit(const std::vector<std::uint32_t>& bits, std::int32_t code) {
    return ((bits[static_cast<std::size_t>(code / 32)] >> (code % 32)) & 1U) != 0;
}

// The table values and memberships of `code` at `where`, with a fresh slot offset for a pinned or
// mapped destination.
struct Placement {
    std::uint64_t expert, host;
    bool local, eligible, mirror;
};

Placement place(Model& model, std::int32_t code, Location where) {
    const auto at         = static_cast<std::size_t>(code);
    const std::uint64_t c = model.codec[at];
    const bool f3         = c == kF3;
    switch (where) {
    case Location::Primary: {
        model.slot_of[at]          = static_cast<std::uint64_t>(model.next_primary++);
        const std::uint64_t pinned = (kPrimaryBase + model.slot_of[at] * kRecordSpan) | c;
        return {pinned, c, true, false, false};
    }
    case Location::Ram: {
        const std::uint64_t mapped =
            (kRamBase + static_cast<std::uint64_t>(model.next_ram++) * kRecordSpan) | c;
        return {mapped, mapped, true, f3, false};
    }
    case Location::Helper:
        return {c, c, false, false, f3};
    }
    throw std::logic_error("unknown location");
}

void apply(Model& model, std::int32_t code, Location where, const Placement& placement) {
    const auto at      = static_cast<std::size_t>(code);
    model.location[at] = where;
    model.expert[at]   = placement.expert;
    model.host[at]     = placement.host;
    set_bit(model.local, code, placement.local);
    set_bit(model.eligible, code, placement.eligible);
    set_bit(model.domain, code, placement.mirror);
}

Model random_model(std::mt19937& rng) {
    Model model;
    model.codec.resize(kRecords);
    model.location.resize(kRecords);
    model.expert.resize(kRecords);
    model.host.resize(kRecords);
    model.slot_of.assign(kRecords, 0);
    model.slot_index.assign(kRecords, ops::kMoeCacheNoSlot);
    model.owner.assign(kFlex, ops::kMoeCacheEmptySlot);
    model.referenced.assign(kFlex, 0);
    model.local.assign(kWords, 0);
    model.eligible.assign(kWords, 0);
    model.domain.assign(kWords, 0);
    std::uniform_int_distribution<int> pick(0, 9);
    for (std::int32_t code = 0; code < kRecords; ++code) {
        model.codec[static_cast<std::size_t>(code)] = pick(rng) == 0 ? 0 : kF3;
        const int roll                              = pick(rng);
        const Location where                        = roll < 3   ? Location::Primary
                                                      : roll < 8 ? Location::Helper
                                                                 : Location::Ram;
        apply(model, code, where, place(model, code, where));
    }
    // Flex copies of random mapped and helper F3 records: tail copies and mirrors.
    std::vector<std::int32_t> candidates;
    for (std::int32_t code = 0; code < kRecords; ++code) {
        const auto at = static_cast<std::size_t>(code);
        if (model.codec[at] == kF3 && model.location[at] != Location::Primary) {
            candidates.push_back(code);
        }
    }
    std::shuffle(candidates.begin(), candidates.end(), rng);
    for (std::int32_t slot = 0; slot < kFlex - 8; ++slot) {
        const std::int32_t code                     = candidates[static_cast<std::size_t>(slot)];
        model.owner[static_cast<std::size_t>(slot)] = code;
        model.referenced[static_cast<std::size_t>(slot)] = static_cast<std::uint8_t>(1 + slot % 7);
        model.slot_index[static_cast<std::size_t>(code)] = slot;
        model.expert[static_cast<std::size_t>(code)]     = flex_address(slot) | kF3;
        if (model.location[static_cast<std::size_t>(code)] == Location::Helper) {
            ++model.activity[ops::kMoeMirrorSlots];
        }
    }
    model.activity[ops::kMoeMirrorPlacementOpen] = 1;
    return model;
}

// The device copy of a model and its Op views.
class Device {
public:
    explicit Device(const Model& model)
        : expert_(to_device(model.expert)), host_(to_device(model.host)),
          slot_index_(to_device(model.slot_index)), owner_(to_device(model.owner)),
          referenced_(to_device(model.referenced)), flex_(to_device(flex_addresses())),
          local_(to_device(model.local)), eligible_(to_device(model.eligible)),
          domain_(to_device(model.domain)),
          activity_(
              to_device(std::vector<std::int32_t>(model.activity.begin(), model.activity.end()))),
          error_(to_device(std::vector<std::int32_t>{0})),
          state_(to_device(std::vector<std::int32_t>{-1, -1})),
          source_(to_device(std::vector<std::uint64_t>(ops::kMoeExperts, 0))),
          destination_(to_device(std::vector<std::uint64_t>(ops::kMoeExperts, 0))),
          fill_(to_device(std::vector<std::uint64_t>(kRecords, 0))),
          counts_(to_device(std::vector<std::int32_t>(kRecords, 0))),
          lookups_(to_device(std::vector<std::int32_t>{0})),
          hands_(to_device(std::vector<std::int32_t>{0, 0})) {}

    [[nodiscard]] ops::MoeExpertCache cache() const {
        ops::MoeExpertCache cache;
        ops::MoeExpertSlotPool& pool = cache.pools[kF3];
        pool.record_bytes            = ops::kMoeF3RecordBytes;
        pool.flex_address            = Tensor(flex_.p, DType::I64, {kFlex});
        pool.owner                   = Tensor(owner_.p, DType::I32, {kFlex});
        pool.referenced              = Tensor(referenced_.p, DType::U8, {kFlex});
        cache.slot_index      = Tensor(slot_index_.p, DType::I32, {ops::kMoeExperts, kLayers});
        cache.reference_limit = 8;
        return cache;
    }

    [[nodiscard]] ops::MoeMirrorState mirrors() const {
        return {.domain   = Tensor(domain_.p, DType::I32, {ops::kMoeExpertMaskWords, kLayers}),
                .activity = Tensor(activity_.p, DType::I32, {ops::kMoeMirrorActivityEntries})};
    }

    // Queues a commit of `count` entries already on the device, without waiting.
    void queue_commit(const DeviceBuffer& list, std::int32_t count, cudaStream_t stream) {
        Tensor expert   = table(expert_);
        Tensor host     = table(host_);
        Tensor local    = bits(local_);
        Tensor eligible = bits(eligible_);
        Tensor error(error_.p, DType::I32, {1});
        const Tensor rows(list.p, DType::I64, {ops::kMoeResidencyEntryWords, count});
        ops::moe_expert_residency_commit(expert, host, cache(), mirrors(), local, eligible, rows,
                                         error, stream);
    }

    // Queues one decode layer call's demand traffic on layer 0 and the boundary's refill select:
    // admission of `ids` (I32 [10,tokens]) with counted mirror lookups, the commit of its fills
    // (the Ops never touch record bytes, so the fill itself is left out) and a select over every
    // layer, without waiting.
    void queue_demand(const DeviceBuffer& ids, std::int32_t tokens, cudaStream_t stream) {
        Tensor expert              = table(expert_);
        Tensor fill                = table(fill_);
        ops::MoeExpertCache demand = cache();
        demand.clock_hands         = Tensor(hands_.p, DType::I32, {2});
        demand.frequency = {.counts  = Tensor(counts_.p, DType::I32, {ops::kMoeExperts, kLayers}),
                            .lookups = Tensor(lookups_.p, DType::I32, {1}),
                            .halving_lookups = 1 << 20};
        const Tensor routed(ids.p, DType::I32, {ops::kMoeTopK, tokens});
        const Tensor layer_eligible(eligible_.p, DType::I32, {ops::kMoeExpertMaskWords});
        const ops::MoeCacheMirrors admit_mirrors{.state          = mirrors(),
                                                 .lookups        = ops::MoeMirrorLookups::Counted,
                                                 .counters       = {},
                                                 .primary_weight = 4};
        ops::moe_expert_cache_admit(routed, expert, table(host_), fill, demand, 0,
                                    ops::MoeCacheAdmission::EveryMiss, stream, nullptr,
                                    &layer_eligible, nullptr, &admit_mirrors);
        ops::moe_expert_cache_commit(expert, fill, 0, stream);
        Tensor state(state_.p, DType::I32, {2});
        Tensor source(source_.p, DType::I64, {ops::kMoeExperts});
        Tensor destination(destination_.p, DType::I64, {ops::kMoeExperts});
        const Tensor all_eligible = bits(eligible_);
        const ops::MoeRefillMirrors refill_mirrors{
            .state = mirrors(), .min_count = 1, .primary_weight = 4};
        ops::moe_expert_cache_refill_select(expert, table(host_), demand, state, source,
                                            destination, stream, &all_eligible, &refill_mirrors);
    }

    // Every array either Op family writes, for comparing two devices exactly.
    int compare(const Device& other, const std::string& label) const {
        int failures     = 0;
        const auto check = [&](const char* name, const DeviceBuffer& mine,
                               const DeviceBuffer& theirs, std::size_t count, auto element) {
            using T = decltype(element);
            failures += verify_exact((label + " " + name).c_str(), from_device<T>(mine, count),
                                     from_device<T>(theirs, count));
        };
        check("expert", expert_, other.expert_, kRecords, std::uint64_t{});
        check("host", host_, other.host_, kRecords, std::uint64_t{});
        check("slot index", slot_index_, other.slot_index_, kRecords, std::int32_t{});
        check("owner", owner_, other.owner_, kFlex, std::int32_t{});
        check("referenced", referenced_, other.referenced_, kFlex, std::uint8_t{});
        check("local", local_, other.local_, kWords, std::uint32_t{});
        check("eligible", eligible_, other.eligible_, kWords, std::uint32_t{});
        check("domain", domain_, other.domain_, kWords, std::uint32_t{});
        check("activity", activity_, other.activity_, ops::kMoeMirrorActivityEntries,
              std::int32_t{});
        check("error", error_, other.error_, 1, std::int32_t{});
        check("state", state_, other.state_, 2, std::int32_t{});
        check("source", source_, other.source_, ops::kMoeExperts, std::uint64_t{});
        check("destination", destination_, other.destination_, ops::kMoeExperts, std::uint64_t{});
        check("fill", fill_, other.fill_, kRecords, std::uint64_t{});
        check("counts", counts_, other.counts_, kRecords, std::int32_t{});
        check("lookups", lookups_, other.lookups_, 1, std::int32_t{});
        check("hands", hands_, other.hands_, 2, std::int32_t{});
        return failures;
    }

    [[nodiscard]] std::vector<std::uint64_t> expert_values() const {
        return from_device<std::uint64_t>(expert_, kRecords);
    }

    [[nodiscard]] std::vector<std::uint64_t> host_values() const {
        return from_device<std::uint64_t>(host_, kRecords);
    }

    [[nodiscard]] std::vector<std::uint32_t> local_values() const {
        return from_device<std::uint32_t>(local_, kWords);
    }

    [[nodiscard]] std::vector<std::int32_t> owners() const {
        return from_device<std::int32_t>(owner_, kFlex);
    }

    [[nodiscard]] std::vector<std::int32_t> select_state() const {
        return from_device<std::int32_t>(state_, 2);
    }

    void commit(const std::vector<std::int64_t>& entries, cudaStream_t stream) {
        const DeviceBuffer list = to_device(entries);
        queue_commit(list, static_cast<std::int32_t>(entries.size() / ops::kMoeResidencyEntryWords),
                     stream);
        cuda_synchronize(stream);
    }

    // A refill reservation of `code` in flex slot `slot`, as refill_select leaves it.
    void reserve(std::int32_t code, std::int32_t slot, std::uint64_t source) {
        state_.copy_from_host(std::vector<std::int32_t>{code, slot}.data(),
                              2 * sizeof(std::int32_t));
        source_.copy_from_host(&source, sizeof(source));
        const std::int32_t reserved = ops::kMoeCacheBorrowedSlot;
        owner_.copy_from_host(&reserved, sizeof(reserved),
                              static_cast<std::size_t>(slot) * sizeof(std::int32_t));
    }

    void release(cudaStream_t stream) {
        Tensor state(state_.p, DType::I32, {2});
        const Tensor source(source_.p, DType::I64, {ops::kMoeExperts});
        ops::moe_expert_cache_refill_release_mirror(cache(), state, source, mirrors(), stream);
        cuda_synchronize(stream);
    }

    void set_owner(std::int32_t slot, std::int32_t owner) {
        owner_.copy_from_host(&owner, sizeof(owner),
                              static_cast<std::size_t>(slot) * sizeof(std::int32_t));
    }

    void publish(cudaStream_t stream) {
        Tensor expert = table(expert_);
        Tensor state(state_.p, DType::I32, {2});
        const Tensor source(source_.p, DType::I64, {ops::kMoeExperts});
        const ops::MoeMirrorState state_mirrors = mirrors();
        ops::moe_expert_cache_refill_publish(expert, table(host_), cache(), state, source, stream,
                                             &state_mirrors);
        cuda_synchronize(stream);
    }

    void set_activity(const Model& model) {
        activity_.copy_from_host(model.activity.data(), sizeof(model.activity));
    }

    [[nodiscard]] std::int32_t error() const { return from_device<std::int32_t>(error_, 1)[0]; }

    void clear_error() {
        const std::int32_t zero = 0;
        error_.copy_from_host(&zero, sizeof(zero));
    }

    int compare(const Model& model, const std::string& label) const {
        int failures     = 0;
        const auto check = [&](const char* name, const auto& got, const auto& want) {
            failures += verify_exact((label + " " + name).c_str(), got, want);
        };
        check("expert", from_device<std::uint64_t>(expert_, kRecords), model.expert);
        check("host", from_device<std::uint64_t>(host_, kRecords), model.host);
        check("slot index", from_device<std::int32_t>(slot_index_, kRecords), model.slot_index);
        check("owner", from_device<std::int32_t>(owner_, kFlex), model.owner);
        check("referenced", from_device<std::uint8_t>(referenced_, kFlex), model.referenced);
        check("local", from_device<std::uint32_t>(local_, kWords), model.local);
        check("eligible", from_device<std::uint32_t>(eligible_, kWords), model.eligible);
        check("domain", from_device<std::uint32_t>(domain_, kWords), model.domain);
        check("activity", from_device<std::int32_t>(activity_, ops::kMoeMirrorActivityEntries),
              std::vector<std::int32_t>(model.activity.begin(), model.activity.end()));
        return failures;
    }

private:
    static std::vector<std::uint64_t> flex_addresses() {
        std::vector<std::uint64_t> addresses(kFlex);
        for (std::int32_t slot = 0; slot < kFlex; ++slot) {
            addresses[static_cast<std::size_t>(slot)] = flex_address(slot);
        }
        return addresses;
    }

    static Tensor table(const DeviceBuffer& buffer) {
        return Tensor(buffer.p, DType::I64, {ops::kMoeExperts, kLayers});
    }

    static Tensor bits(const DeviceBuffer& buffer) {
        return Tensor(buffer.p, DType::I32, {ops::kMoeExpertMaskWords, kLayers});
    }

    DeviceBuffer expert_, host_, slot_index_, owner_, referenced_, flex_, local_, eligible_,
        domain_, activity_, error_, state_, source_, destination_, fill_, counts_, lookups_, hands_;
};

class Stream {
public:
    Stream() {
        cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
    }

    ~Stream() { static_cast<void>(cudaStreamDestroy(stream_)); }

    Stream(const Stream&)            = delete;
    Stream& operator=(const Stream&) = delete;

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

// Records an event on `from` and makes `to` wait for it.
void join(cudaStream_t from, cudaStream_t to) {
    cudaEvent_t event = nullptr;
    cuda_check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "cudaEventCreate");
    cuda_check(cudaEventRecord(event, from), "cudaEventRecord");
    cuda_check(cudaStreamWaitEvent(to, event, 0), "cudaStreamWaitEvent");
    cuda_check(cudaEventDestroy(event), "cudaEventDestroy");
}

// One commit entry of the Op's layout.
void push_entry(std::vector<std::int64_t>& entries, std::int32_t code,
                std::uint64_t expected_expert, std::uint64_t expected_host,
                const Placement& placement) {
    std::array<std::int64_t, ops::kMoeResidencyEntryWords> entry{};
    const auto word = [&entry](ops::MoeResidencyEntryWord w) -> std::int64_t& {
        return entry[static_cast<std::size_t>(w)];
    };
    word(ops::MoeResidencyEntryWord::Code)           = code;
    word(ops::MoeResidencyEntryWord::ExpectedExpert) = static_cast<std::int64_t>(expected_expert);
    word(ops::MoeResidencyEntryWord::ExpectedHost)   = static_cast<std::int64_t>(expected_host);
    word(ops::MoeResidencyEntryWord::Expert)         = static_cast<std::int64_t>(placement.expert);
    word(ops::MoeResidencyEntryWord::Host)           = static_cast<std::int64_t>(placement.host);
    word(ops::MoeResidencyEntryWord::Bits) = (placement.local ? ops::kMoeResidencyLocal : 0) |
                                             (placement.eligible ? ops::kMoeResidencyEligible : 0) |
                                             (placement.mirror ? ops::kMoeResidencyMirror : 0);
    entries.insert(entries.end(), entry.begin(), entry.end());
}

// Commits `count` random distinct records (flex-held ones first, so every round covers them)
// and checks the device against the model; `mismatches` entries carry a wrong expected host.
int run_commits(std::uint32_t seed, int rounds, std::int32_t count, std::int32_t mismatches,
                cudaStream_t stream) {
    std::mt19937 rng(seed);
    Model model = random_model(rng);
    Device device(model);
    int failures = device.compare(model, "initial");
    for (int round = 0; round < rounds; ++round) {
        std::vector<std::int32_t> held, others;
        for (std::int32_t code = 0; code < kRecords; ++code) {
            (model.slot_index[static_cast<std::size_t>(code)] >= 0 ? held : others).push_back(code);
        }
        std::shuffle(held.begin(), held.end(), rng);
        std::shuffle(others.begin(), others.end(), rng);
        std::vector<std::int32_t> codes(
            held.begin(), held.begin() + std::min<std::ptrdiff_t>(4, std::ssize(held)));
        codes.insert(codes.end(), others.begin(),
                     others.begin() + (count - static_cast<std::int32_t>(codes.size())));
        std::vector<std::int64_t> entries;
        std::vector<int> failing;
        for (std::size_t i = 0; i < codes.size(); ++i) {
            const std::int32_t code = codes[i];
            const auto at           = static_cast<std::size_t>(code);
            const Location from     = model.location[at];
            const auto step         = std::uniform_int_distribution<int>(1, 2)(rng);
            const auto where        = static_cast<Location>((static_cast<int>(from) + step) % 3);
            const std::uint64_t durable_expert =
                from == Location::Ram ? model.host[at]
                : from == Location::Helper
                    ? model.codec[at]
                    : (kPrimaryBase + model.slot_of[at] * kRecordSpan) | model.codec[at];
            const bool mismatch       = static_cast<std::int32_t>(i) >= count - mismatches;
            const Placement placement = place(model, code, where);
            push_entry(entries, code, durable_expert, model.host[at] ^ (mismatch ? 256U : 0U),
                       placement);
            if (mismatch) {
                failing.push_back(static_cast<int>(i) + 1);
                continue;
            }
            const std::int32_t slot = model.slot_index[at];
            if (slot >= 0) {
                const auto s         = static_cast<std::size_t>(slot);
                model.owner[s]       = ops::kMoeCacheEmptySlot;
                model.referenced[s]  = 0;
                model.slot_index[at] = ops::kMoeCacheNoSlot;
                if (bit(model.domain, code)) { --model.activity[ops::kMoeMirrorSlots]; }
            }
            apply(model, code, where, placement);
        }
        device.commit(entries, stream);
        const std::string label =
            "seed " + std::to_string(seed) + " round " + std::to_string(round);
        failures += device.compare(model, label);
        const std::int32_t error = device.error();
        if (failing.empty() ? error != 0 : std::ranges::find(failing, error) == failing.end()) {
            std::cerr << label << ": error word " << error << " does not name a failing entry\n";
            ++failures;
        }
        device.clear_error();
    }
    return failures;
}

// Refill reservations against commits. A tail reservation (selected from a host address) and a
// mirror reservation (selected from a codec tag) whose records commit elsewhere before they settle
// both return their slots empty, the mirror's with its count, whether publish settles them or a
// forced join's release does first: release withdraws exactly the mirror reservations, judged by
// the select's source and not by the record's domain bit now (a tail record moving into the bank
// gains the bit, a mirror moving out loses it). An untouched reservation of each kind publishes.
int run_refill(cudaStream_t stream) {
    std::mt19937 rng(11);
    Model model = random_model(rng);
    Device device(model);
    int failures    = 0;
    const auto find = [&](Location where) {
        for (std::int32_t code = 0; code < kRecords; ++code) {
            const auto at = static_cast<std::size_t>(code);
            if (model.location[at] == where && model.codec[at] == kF3 && model.slot_index[at] < 0) {
                return code;
            }
        }
        throw std::logic_error("no unheld F3 record at the location");
    };
    const auto commit = [&](std::int32_t code, Location where) {
        const auto at = static_cast<std::size_t>(code);
        std::vector<std::int64_t> entries;
        const Placement placement = place(model, code, where);
        push_entry(entries, code, model.expert[at], model.host[at], placement);
        if (model.slot_index[at] >= 0) {
            const auto slot        = static_cast<std::size_t>(model.slot_index[at]);
            model.owner[slot]      = ops::kMoeCacheEmptySlot;
            model.referenced[slot] = 0;
            model.slot_index[at]   = ops::kMoeCacheNoSlot;
            if (bit(model.domain, code)) { --model.activity[ops::kMoeMirrorSlots]; }
        }
        apply(model, code, where, placement);
        device.commit(entries, stream);
    };
    const std::int32_t free_slot = kFlex - 1;

    struct Case {
        Location from;
        std::optional<Location> to; // no commit when empty
        bool release_first;
    };

    const Case cases[] = {
        {Location::Ram, Location::Primary, false},    {Location::Ram, Location::Helper, false},
        {Location::Helper, Location::Primary, false}, {Location::Helper, Location::Ram, false},
        {Location::Ram, Location::Helper, true},      {Location::Helper, Location::Ram, true},
        {Location::Ram, std::nullopt, false},         {Location::Helper, std::nullopt, false},
    };
    for (const Case& test : cases) {
        const std::int32_t code = find(test.from);
        const auto at           = static_cast<std::size_t>(code);
        const bool mirror       = test.from == Location::Helper;
        device.reserve(code, free_slot, model.host[at]);
        model.owner[free_slot] = ops::kMoeCacheBorrowedSlot;
        if (mirror) {
            ++model.activity[ops::kMoeMirrorSlots];
            device.set_activity(model);
        }
        if (test.to) { commit(code, *test.to); }
        const std::string label = std::string(mirror ? "mirror" : "tail") + " reservation " +
                                  (test.to ? "moved" : "kept") +
                                  (test.release_first ? " released" : "");
        failures += device.compare(model, label + " committed");
        if (test.release_first) {
            device.release(stream);
            if (mirror) {
                model.owner[free_slot]      = ops::kMoeCacheEmptySlot;
                model.referenced[free_slot] = 0;
                --model.activity[ops::kMoeMirrorSlots];
            }
            failures += device.compare(model, label + " after release");
        }
        if (test.to) {
            if (!(test.release_first && mirror)) {
                model.owner[free_slot]      = ops::kMoeCacheEmptySlot;
                model.referenced[free_slot] = 0;
                if (mirror) { --model.activity[ops::kMoeMirrorSlots]; }
            }
        } else {
            model.owner[free_slot]      = code;
            model.referenced[free_slot] = 1;
            model.slot_index[at]        = free_slot;
            model.expert[at]            = flex_address(free_slot) | kF3;
        }
        device.publish(stream);
        failures += device.compare(model, label + " published");
        failures += device.error() != 0 ? 1 : 0;
        if (!test.to) {
            // Commit the published record away, which releases its flex copy for the next case.
            commit(code, Location::Primary);
            failures += device.compare(model, label + " returned");
        }
    }
    return failures;
}

// A pre-state the host did not foresee is refused without any change: an expert entry other
// than the durable value of an unheld record, and a held record whose slot names another owner.
int run_mismatches(cudaStream_t stream) {
    std::mt19937 rng(13);
    Model model = random_model(rng);
    Device device(model);
    int failures        = 0;
    std::int32_t unheld = -1, held = -1;
    for (std::int32_t code = 0; code < kRecords; ++code) {
        const auto at = static_cast<std::size_t>(code);
        if (unheld < 0 && model.slot_index[at] < 0 && model.location[at] == Location::Ram) {
            unheld = code;
        }
        if (held < 0 && model.slot_index[at] >= 0) { held = code; }
    }
    {
        std::vector<std::int64_t> entries;
        Model scratch             = model;
        const auto at             = static_cast<std::size_t>(unheld);
        const Placement placement = place(scratch, unheld, Location::Primary);
        push_entry(entries, unheld, model.expert[at] ^ 256U, model.host[at], placement);
        device.commit(entries, stream);
        failures += device.compare(model, "wrong expected expert");
        failures += device.error() == 1 ? 0 : 1;
        device.clear_error();
    }
    {
        const auto at   = static_cast<std::size_t>(held);
        const auto slot = model.slot_index[at];
        // The slot names another record on the device only: an inconsistent cache.
        const std::int32_t other = held == 0 ? 1 : 0;
        device.set_owner(slot, other);
        model.owner[static_cast<std::size_t>(slot)] = other;
        std::vector<std::int64_t> entries;
        Model scratch = model;
        const std::uint64_t durable =
            model.location[at] == Location::Ram ? model.host[at] : model.codec[at];
        const Placement placement = place(scratch, held, Location::Primary);
        push_entry(entries, held, durable, model.host[at], placement);
        device.commit(entries, stream);
        failures += device.compare(model, "flex slot of another owner");
        failures += device.error() == 1 ? 0 : 1;
        device.clear_error();
    }
    return failures;
}

// A commit of NVFP4 records on one forked stream against a decode layer's demand admission, fill
// commit and refill select on another, with nothing ordering the two (design review H4). The
// commit's records are never eligible, mirrors or flex-held, and the demand side routes only F3
// records, so the two touch disjoint table entries and the same bitset words and mirror state, and
// every interleaving equals the sequential order (the commit's bitset and count updates are
// atomic). This compares the one interleaving the device runs; the disjointness is what excludes a
// race. The committed entries must also hold their placements, and the demand side must have
// admitted and reserved.
int run_concurrent(cudaStream_t stream) {
    std::mt19937 rng(17);
    Model model = random_model(rng);
    // Free 16 more flex slots, so that slots stay empty for the select after admission's misses.
    for (std::int32_t slot = 0; slot < 16; ++slot) {
        const auto s            = static_cast<std::size_t>(slot);
        const std::int32_t code = model.owner[s];
        const auto at           = static_cast<std::size_t>(code);
        if (bit(model.domain, code)) { --model.activity[ops::kMoeMirrorSlots]; }
        model.owner[s]       = ops::kMoeCacheEmptySlot;
        model.referenced[s]  = 0;
        model.slot_index[at] = ops::kMoeCacheNoSlot;
        model.expert[at]     = model.host[at];
    }
    Model placed = model;
    std::vector<std::int32_t> nvfp4, routed;
    for (std::int32_t code = 0; code < kRecords; ++code) {
        const bool f3 = model.codec[static_cast<std::size_t>(code)] == kF3;
        (f3 ? routed : nvfp4).push_back(code);
    }
    std::shuffle(nvfp4.begin(), nvfp4.end(), rng);
    std::shuffle(routed.begin(), routed.end(), rng);
    std::erase_if(routed, [](std::int32_t code) { return code >= ops::kMoeExperts; });
    constexpr std::int32_t kTokens = 4;
    routed.resize(static_cast<std::size_t>(ops::kMoeTopK) * static_cast<std::size_t>(kTokens));
    nvfp4.resize(std::min<std::size_t>(nvfp4.size(), 24));
    std::vector<std::int64_t> entries;
    for (const std::int32_t code : nvfp4) {
        const auto at    = static_cast<std::size_t>(code);
        const auto step  = std::uniform_int_distribution<int>(1, 2)(rng);
        const auto where = static_cast<Location>((static_cast<int>(model.location[at]) + step) % 3);
        const Placement placement = place(placed, code, where);
        push_entry(entries, code, model.expert[at], model.host[at], placement);
        apply(placed, code, where, placement);
    }
    const auto count        = static_cast<std::int32_t>(nvfp4.size());
    const DeviceBuffer list = to_device(entries);
    const DeviceBuffer ids  = to_device(routed);

    Device sequential(model);
    sequential.queue_commit(list, count, stream);
    sequential.queue_demand(ids, kTokens, stream);
    cuda_synchronize(stream);

    Device concurrent(model);
    const Stream commit_stream, demand_stream;
    join(stream, commit_stream.get());
    join(stream, demand_stream.get());
    concurrent.queue_demand(ids, kTokens, demand_stream.get());
    concurrent.queue_commit(list, count, commit_stream.get());
    join(commit_stream.get(), stream);
    join(demand_stream.get(), stream);
    cuda_synchronize(stream);

    int failures = concurrent.compare(sequential, "concurrent");
    failures += concurrent.error() != 0 ? 1 : 0;
    // Demand and refill never write host_ptr, the local bits or NVFP4 expert entries.
    failures += verify_exact("concurrent host", concurrent.host_values(), placed.host);
    failures += verify_exact("concurrent local", concurrent.local_values(), placed.local);
    const std::vector<std::uint64_t> expert = concurrent.expert_values();
    for (const std::int32_t code : nvfp4) {
        const auto at = static_cast<std::size_t>(code);
        if (expert[at] != placed.expert[at]) {
            std::cerr << "concurrent: committed record " << code << " has a wrong expert entry\n";
            ++failures;
        }
    }
    if (concurrent.owners() == model.owner) {
        std::cerr << "the concurrent admission admitted nothing\n";
        ++failures;
    }
    if (concurrent.select_state()[0] < 0) {
        std::cerr << "the concurrent refill select reserved nothing\n";
        ++failures;
    }
    return failures;
}

int run_validation(cudaStream_t stream) {
    std::mt19937 rng(3);
    const Model model = random_model(rng);
    Device device(model);
    try {
        device.commit(std::vector<std::int64_t>(ops::kMoeResidencyEntryWords - 1, 0), stream);
    } catch (const std::invalid_argument&) { return 0; }
    std::cerr << "a malformed entry list was accepted\n";
    return 1;
}

} // namespace

int main(int argc, char** argv) {
    if (require_cuda() != 0) { return 1; }
    try {
        DeviceContext context;
        const bool sanitizer = argc == 2 && std::string_view(argv[1]) == "--sanitizer";
        if (argc != 1 && !sanitizer) {
            throw std::invalid_argument("expected no arguments or --sanitizer");
        }
        int failures = run_validation(context.stream);
        failures += run_commits(5, sanitizer ? 1 : 40, 24, 2, context.stream);
        failures += run_commits(9, sanitizer ? 1 : 10, 200, 0, context.stream);
        failures += run_refill(context.stream);
        failures += run_mismatches(context.stream);
        failures += run_concurrent(context.stream);
        if (failures != 0) {
            std::cerr << failures << " failures\n";
            return 1;
        }
        std::cout << "moe_expert_residency_commit: ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
