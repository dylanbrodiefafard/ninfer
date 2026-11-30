#include "runtime/expert_offload/expert_residency.h"
#include "runtime/expert_offload/moe_residency_entries.h"

#include "core/stream_delay.h"

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
#    include "runtime/expert_offload/expert_helper.h"
#endif

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ninfer::runtime::expert_offload {
namespace {

using ops::MoeExpertCodec;

constexpr std::size_t kCodecs = ops::kMoeCacheCodecTags;

constexpr std::size_t tag_of(MoeExpertCodec codec) { return static_cast<std::size_t>(codec); }

// Whether the work before the event's latest record has finished; CUDA failures throw.
bool event_complete(cudaEvent_t event) {
    const cudaError_t status = cudaEventQuery(event);
    if (status == cudaErrorNotReady) { return false; }
    CUDA_CHECK(status);
    return true;
}

bool bit_set(std::span<const std::uint32_t> bits, std::size_t entry) {
    return !bits.empty() && (bits[entry / 32] >> (entry % 32) & 1U) != 0;
}

std::size_t record_bytes(MoeExpertCodec codec) {
    return static_cast<std::size_t>(ops::moe_expert_record_bytes(codec));
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("expert residency: ") + operation + ": " +
                                 cudaGetErrorString(status));
    }
}

std::int32_t checked_layers(std::size_t entries) {
    if (entries == 0 || entries % kRoutedExperts != 0 ||
        entries / kRoutedExperts > static_cast<std::size_t>(kExpertLayers)) {
        throw std::invalid_argument(
            "ExpertHostStore: codecs must hold layers * 512 entries, 1 <= layers <= 48");
    }
    return static_cast<std::int32_t>(entries / kRoutedExperts);
}

// ExpertHostStore's record layout: which records it keeps, each kept record's chunk and offset in
// it, and each chunk's bytes. The kept records are packed in layer-major order, consecutive while
// a chunk stays within chunk_bytes. Record sizes are multiples of 256 and chunks start page
// aligned, so every record is 256-byte aligned.
struct StoreLayout {
    std::vector<bool> kept;
    std::vector<std::size_t> offsets, chunk_of, chunk_sizes;
    std::size_t kept_bytes = 0;
    std::array<std::int32_t, kCodecs> codec_counts{};
};

StoreLayout store_layout(std::span<const MoeExpertCodec> codecs, std::size_t chunk_bytes,
                         std::span<const std::uint32_t> kept) {
    if (!kept.empty() && kept.size() != codecs.size() / 32) {
        throw std::invalid_argument("ExpertHostStore: kept must be empty or U32 [layers, 16]");
    }
    StoreLayout layout{.kept        = std::vector<bool>(codecs.size(), true),
                       .offsets     = std::vector<std::size_t>(codecs.size()),
                       .chunk_of    = std::vector<std::size_t>(codecs.size()),
                       .chunk_sizes = {}};
    for (std::size_t index = 0; index < codecs.size(); ++index) {
        const MoeExpertCodec codec = codecs[index];
        if (codec != MoeExpertCodec::Nvfp4G16 && codec != MoeExpertCodec::F3G32) {
            throw std::invalid_argument("ExpertHostStore: unknown expert codec");
        }
        ++layout.codec_counts[tag_of(codec)];
        if (!kept.empty()) { layout.kept[index] = (kept[index / 32] >> (index % 32) & 1U) != 0; }
    }
    std::vector<std::size_t>& chunks = layout.chunk_sizes;
    std::size_t used                 = 0;
    for (std::size_t index = 0; index < codecs.size(); ++index) {
        if (!layout.kept[index]) { continue; }
        const std::size_t bytes = record_bytes(codecs[index]);
        if (chunks.empty() || used + bytes > chunk_bytes) {
            if (!chunks.empty()) { chunks.back() = used; }
            chunks.push_back(0);
            used = 0;
        }
        layout.offsets[index]  = used;
        layout.chunk_of[index] = chunks.size() - 1;
        used += bytes;
        layout.kept_bytes += bytes;
    }
    if (!chunks.empty()) { chunks.back() = used; }
    return layout;
}

constexpr std::size_t kMetadataAlignment = 256;

// Bytes of one U32 [48,16] bitset of a helper Program's residency.
constexpr std::size_t kHelperBitsetBytes =
    static_cast<std::size_t>(kExpertLayers) * ops::kMoeExpertMaskWords * sizeof(std::uint32_t);

// One layer column of a table: 512 U64 entries.
constexpr std::size_t kTableAlignment = static_cast<std::size_t>(kRoutedExperts) * 8;

// Slots of the pool of codec tag `tag`: its fixed slots and, for F3, the flex slots.
std::size_t pool_slots(const ExpertSlotPlan& plan, std::size_t flex_slots, std::size_t tag) {
    return static_cast<std::size_t>(plan.slots[tag]) +
           (tag == tag_of(MoeExpertCodec::F3G32) ? flex_slots : 0);
}

// Capacity of ExpertResidency's metadata arena, including every alignment gap.
std::size_t metadata_capacity(std::int32_t layers, const ExpertSlotPlan& plan,
                              std::size_t flex_slots) {
    const std::size_t table_bytes =
        static_cast<std::size_t>(layers) * kRoutedExperts * sizeof(std::uint64_t);
    // One term per allocation of the constructor, each with its worst-case alignment gap: three
    // tables, the slot index (I32 per expert), the hands, the frequency counts (I32 per expert)
    // and lookups, the flex address table (U64 per flex slot), then each pool's owner (I32) and
    // reference (U8) arrays over its fixed and flex slots.
    const std::size_t index_bytes = table_bytes / 2;
    std::size_t bytes = 3 * (table_bytes + kTableAlignment) + (index_bytes + kMetadataAlignment) +
                        (kCodecs * sizeof(std::int32_t) + kMetadataAlignment) +
                        (index_bytes + kMetadataAlignment) +
                        (sizeof(std::int32_t) + kMetadataAlignment) +
                        (flex_slots * sizeof(std::uint64_t) + kMetadataAlignment);
    for (std::size_t tag = 0; tag < kCodecs; ++tag) {
        if (plan.slots[tag] < 0) {
            throw std::invalid_argument("ExpertResidency: negative slot count");
        }
        bytes +=
            pool_slots(plan, flex_slots, tag) * (sizeof(std::int32_t) + 1) + 2 * kMetadataAlignment;
    }
    return bytes;
}

Tensor table_view(const DeviceSpan& table, std::int32_t layers) {
    return Tensor(table.data, DType::I64, {kRoutedExperts, layers});
}

} // namespace

ExpertHostStore::ExpertHostStore(std::span<const MoeExpertCodec> codecs, std::size_t chunk_bytes,
                                 std::span<const std::uint32_t> kept)
    : layers_(checked_layers(codecs.size())), codecs_(codecs.begin(), codecs.end()) {
    const StoreLayout layout = store_layout(codecs_, chunk_bytes, kept);
    kept_bytes_              = layout.kept_bytes;
    codec_counts_            = layout.codec_counts;
    chunks_.reserve(layout.chunk_sizes.size());
    std::vector<std::byte*> host_bases;
    std::vector<std::uint64_t> device_bases;
    for (const std::size_t size : layout.chunk_sizes) {
        HostPinnedArena& chunk = chunks_.emplace_back(size);
        void* block = chunk.try_alloc(size, static_cast<std::size_t>(ops::kMoeRecordAlignment));
        if (block == nullptr) {
            throw std::runtime_error("ExpertHostStore: pinned chunk cannot hold its records");
        }
        // HostPinnedArena registers its memory with cudaHostRegisterDefault, which maps it on
        // unified-addressing devices; the device address is queried rather than assumed equal.
        void* device = nullptr;
        check_cuda(cudaHostGetDevicePointer(&device, block, 0), "mapped host address");
        host_bases.push_back(static_cast<std::byte*>(block));
        device_bases.push_back(reinterpret_cast<std::uint64_t>(device));
    }

    records_.assign(codecs_.size(), nullptr);
    device_addresses_.resize(codecs_.size());
    for (std::size_t index = 0; index < codecs_.size(); ++index) {
        // A record that is not kept has no address, only its codec tag.
        if (!layout.kept[index]) {
            device_addresses_[index] = tag_of(codecs_[index]);
            continue;
        }
        records_[index] = host_bases[layout.chunk_of[index]] + layout.offsets[index];
        device_addresses_[index] =
            (device_bases[layout.chunk_of[index]] + layout.offsets[index]) | tag_of(codecs_[index]);
    }
}

std::vector<std::size_t> ExpertHostStore::chunk_sizes(std::span<const MoeExpertCodec> codecs,
                                                      std::size_t chunk_bytes,
                                                      std::span<const std::uint32_t> kept) {
    static_cast<void>(checked_layers(codecs.size()));
    return store_layout(codecs, chunk_bytes, kept).chunk_sizes;
}

std::size_t ExpertHostStore::index(std::int32_t layer, std::int32_t expert) const {
    if (layer < 0 || layer >= layers_ || expert < 0 || expert >= kRoutedExperts) {
        throw std::out_of_range("ExpertHostStore: (layer, expert) out of range");
    }
    return static_cast<std::size_t>(layer) * kRoutedExperts + static_cast<std::size_t>(expert);
}

bool ExpertHostStore::kept(std::int32_t layer, std::int32_t expert) const {
    return records_[index(layer, expert)] != nullptr;
}

std::size_t ExpertHostStore::kept_record_index(std::int32_t layer, std::int32_t expert) const {
    const std::size_t at = index(layer, expert);
    if (records_[at] == nullptr) {
        throw std::out_of_range("ExpertHostStore: the record is not kept");
    }
    return at;
}

void ExpertHostStore::write_record(std::int32_t layer, std::int32_t expert,
                                   std::span<const std::byte> record) {
    const std::size_t at = kept_record_index(layer, expert);
    if (record.size() != record_bytes(codecs_[at])) {
        throw std::invalid_argument("ExpertHostStore: record size does not match its codec");
    }
    std::memcpy(records_[at], record.data(), record.size());
}

std::span<const std::byte> ExpertHostStore::record(std::int32_t layer, std::int32_t expert) const {
    const std::size_t at = kept_record_index(layer, expert);
    return {records_[at], record_bytes(codecs_[at])};
}

std::vector<std::span<std::byte>> ExpertHostStore::chunk_spans() const {
    std::vector<std::span<std::byte>> spans;
    spans.reserve(chunks_.size());
    for (const HostPinnedArena& chunk : chunks_) {
        spans.emplace_back(static_cast<std::byte*>(chunk.base()), chunk.capacity());
    }
    return spans;
}

void ExpertHostStore::release_on_teardown() noexcept {
    // Intentionally leaked: another device may still be copying into these pages.
    auto* kept = new (std::nothrow) std::vector<HostPinnedArena>(std::move(chunks_));
    static_cast<void>(kept);
    std::fprintf(stderr, "expert host store retaining %zu pinned chunks until process exit\n",
                 kept != nullptr ? kept->size() : std::size_t{0});
}

std::span<std::byte> ExpertHostStore::writable_record(std::int32_t layer, std::int32_t expert) {
    const std::size_t at = kept_record_index(layer, expert);
    return {records_[at], record_bytes(codecs_[at])};
}

MoeExpertCodec ExpertHostStore::codec(std::int32_t layer, std::int32_t expert) const {
    return codecs_[index(layer, expert)];
}

std::size_t ExpertSlotPlan::bytes() const noexcept {
    std::size_t total = 0;
    for (std::size_t tag = 0; tag < kCodecs; ++tag) {
        total +=
            static_cast<std::size_t>(slots[tag]) * record_bytes(static_cast<MoeExpertCodec>(tag));
    }
    return total;
}

ExpertSlotPlan plan_expert_slots(std::size_t budget_bytes,
                                 std::array<std::int32_t, ops::kMoeCacheCodecTags> expert_counts) {
    const auto fit = [&expert_counts](std::size_t bytes, MoeExpertCodec codec) {
        const auto limit = static_cast<std::size_t>(std::max(expert_counts[tag_of(codec)], 0));
        return static_cast<std::int32_t>(std::min(bytes / record_bytes(codec), limit));
    };
    const std::size_t nvfp4_record = record_bytes(MoeExpertCodec::Nvfp4G16);
    const std::size_t f3_record    = record_bytes(MoeExpertCodec::F3G32);
    ExpertSlotPlan plan;
    std::int32_t& nvfp4 = plan.slots[tag_of(MoeExpertCodec::Nvfp4G16)];
    std::int32_t& f3    = plan.slots[tag_of(MoeExpertCodec::F3G32)];
    nvfp4               = fit(budget_bytes / 100 * kNvfp4BudgetPercent, MoeExpertCodec::Nvfp4G16);
    f3 = fit(budget_bytes - static_cast<std::size_t>(nvfp4) * nvfp4_record, MoeExpertCodec::F3G32);
    nvfp4 = fit(budget_bytes - static_cast<std::size_t>(f3) * f3_record, MoeExpertCodec::Nvfp4G16);
    return plan;
}

ExpertResidency::ExpertResidency(const ExpertHostStore& store, const ExpertSlotPlan& plan,
                                 std::span<const std::uint64_t> flex_addresses,
                                 std::span<const std::uint64_t> calib_counts, cudaStream_t stream,
                                 const ExpertTiers& tiers)
    : ExpertResidency(store.layers(), tiers.pinned_pools ? ExpertSlotPlan{} : plan, flex_addresses,
                      tiers.helper, tiers.admit_eligibility.size_bytes(),
                      tiers.mirror_domain.size_bytes(), 0) {
    populate(store, plan, calib_counts, stream, tiers);
}

ExpertResidency::ExpertResidency(ExpertHelper& helper,
                                 std::span<const std::uint64_t> flex_addresses)
    : ExpertResidency(kExpertLayers, {}, flex_addresses, &helper, kHelperBitsetBytes,
                      kHelperBitsetBytes, kHelperBitsetBytes) {}

ExpertResidency::ExpertResidency(std::int32_t layers, const ExpertSlotPlan& cache_plan,
                                 std::span<const std::uint64_t> flex_addresses,
                                 ExpertHelper* helper, std::size_t eligibility_bytes,
                                 std::size_t mirror_domain_bytes, std::size_t local_bytes)
    : layers_(layers), cache_plan_(cache_plan),
      metadata_(metadata_capacity(layers_, cache_plan_, flex_addresses.size())), helper_(helper),
      flex_addresses_(flex_addresses) {
    constexpr auto kFlexTag = tag_of(MoeExpertCodec::F3G32);
    if (flex_addresses.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max() -
                                                         cache_plan_.slots[kFlexTag])) {
        throw std::invalid_argument("ExpertResidency: the F3 pool exceeds 2^31 - 1 slots");
    }
    if (std::ranges::any_of(flex_addresses, [](std::uint64_t address) {
            return address == 0 || address % ops::kMoeRecordAlignment != 0;
        })) {
        throw std::invalid_argument("ExpertResidency: flex addresses must be nonzero and 256-byte "
                                    "aligned");
    }
    flex_slots_ = static_cast<std::int32_t>(flex_addresses.size());

    // Graphs keep these views for the life of the Program. Neither P's capacity nor the final
    // eligibility, mirror domain or pointed-to record addresses change their geometry.
    const std::size_t table_bytes =
        static_cast<std::size_t>(layers_) * kRoutedExperts * sizeof(std::uint64_t);
    expert_table_      = metadata_.alloc_bytes(table_bytes, kTableAlignment);
    host_table_        = metadata_.alloc_bytes(table_bytes, kTableAlignment);
    fill_table_        = metadata_.alloc_bytes(table_bytes, kTableAlignment);
    slot_index_        = metadata_.alloc_bytes(table_bytes / 2, kMetadataAlignment);
    clock_hands_       = metadata_.alloc_bytes(kCodecs * sizeof(std::int32_t), kMetadataAlignment);
    frequency_counts_  = metadata_.alloc_bytes(table_bytes / 2, kMetadataAlignment);
    frequency_lookups_ = metadata_.alloc_bytes(sizeof(std::int32_t), kMetadataAlignment);
    if (!flex_addresses.empty()) {
        flex_address_ = metadata_.alloc_bytes(flex_addresses.size_bytes(), kMetadataAlignment);
    }
    for (std::size_t tag = 0; tag < kCodecs; ++tag) {
        const std::size_t slots = pool_slots(cache_plan_, flex_addresses.size(), tag);
        if (slots == 0) { continue; }
        owner_[tag]      = metadata_.alloc_bytes(slots * sizeof(std::int32_t), kMetadataAlignment);
        referenced_[tag] = metadata_.alloc_bytes(slots, kMetadataAlignment);
    }

    constexpr std::size_t kColumnBytes   = kRoutedExperts * sizeof(std::uint64_t);
    const std::size_t state_offset       = 2 * kColumnBytes;
    constexpr std::size_t kStateBytes    = 2 * sizeof(std::int32_t);
    constexpr std::size_t kActivityBytes = ops::kMoeMirrorActivityEntries * sizeof(std::int32_t);
    static_assert(kStateBytes + kActivityBytes <= kMetadataAlignment);
    const auto mask_offset   = state_offset + kMetadataAlignment;
    const auto mirror_offset = mask_offset + eligibility_bytes;
    const auto local_offset  = mirror_offset + mirror_domain_bytes;
    refill_storage_          = DeviceBuffer(local_offset + local_bytes);
    auto* base               = static_cast<std::byte*>(refill_storage_.p);
    refill_source_           = Tensor(base, DType::I64, {kRoutedExperts});
    refill_destination_      = Tensor(base + kColumnBytes, DType::I64, {kRoutedExperts});
    if (eligibility_bytes != 0) {
        refill_eligible_ =
            Tensor(base + mask_offset, DType::I32, {ops::kMoeExpertMaskWords, layers_});
    }
    refill_state_ = Tensor(base + state_offset, DType::I32, {2});
    if (mirror_domain_bytes != 0) {
        refill_mirrors_ =
            Tensor(base + mirror_offset, DType::I32, {ops::kMoeExpertMaskWords, layers_});
        mirror_activity_ =
            Tensor(base + state_offset + kStateBytes, DType::I32, {ops::kMoeMirrorActivityEntries});
    }
    if (local_bytes != 0) {
        local_bits_ = Tensor(base + local_offset, DType::I32, {ops::kMoeExpertMaskWords, layers_});
    }
}

void ExpertResidency::populate_tiers(ExpertHostStore& store, const ExpertSlotPlan& plan,
                                     std::span<const std::uint64_t> calib_counts,
                                     cudaStream_t stream, const ExpertTiers& tiers) {
    if (helper_ == nullptr || tiers.helper != helper_ || tiers.pinned_pools == nullptr ||
        tiers.mirror_domain.size_bytes() != refill_mirrors_.bytes() ||
        tiers.admit_eligibility.size_bytes() != refill_eligible_.bytes() ||
        tiers.bank_addresses.size() != static_cast<std::size_t>(layers_) * kRoutedExperts) {
        throw std::logic_error("ExpertResidency: placement does not match the captured cache");
    }
    populate(store, plan, calib_counts, stream, tiers);
    build_directory(store, tiers);
    std::vector<std::uint32_t> local(local_bits_.bytes() / sizeof(std::uint32_t));
    std::vector<std::uint32_t> eligible(local.size());
    std::vector<std::uint32_t> mirror(local.size());
    moe_write_bitsets(directory_.value(), local, eligible, mirror);
    if (!std::ranges::equal(local, tiers.local) ||
        !std::ranges::equal(eligible, tiers.admit_eligibility) ||
        !std::ranges::equal(mirror, tiers.mirror_domain)) {
        throw std::logic_error("ExpertResidency: the directory disagrees with the tiers' local, "
                               "admission or mirror bitsets");
    }
    check_cuda(cudaMemcpyAsync(local_bits_.data, local.data(), local_bits_.bytes(),
                               cudaMemcpyHostToDevice, stream),
               "local bitset upload");
    check_cuda(cudaStreamSynchronize(stream), "local bitset synchronization");
}

void ExpertResidency::build_directory(ExpertHostStore& store, const ExpertTiers& tiers) {
    ExpertDirectory::Pools pools;
    for (auto& location : pools) { location.resize(kCodecs); }
    for (std::size_t tag = 0; tag < kCodecs; ++tag) {
        const auto fixed = static_cast<std::size_t>(plan_.slots[tag]);
        pools[static_cast<std::size_t>(ExpertLocation::Primary)][tag].resize(fixed);
        for (std::size_t slot = 0; slot < fixed; ++slot) {
            pools[static_cast<std::size_t>(ExpertLocation::Primary)][tag][slot].address =
                reinterpret_cast<std::uint64_t>(slots_[tag].p) +
                slot * record_bytes(static_cast<MoeExpertCodec>(tag));
        }
    }
    const std::span<const std::uint64_t> host = store.device_addresses();
    for (std::size_t code = 0; code < host.size(); ++code) {
        const auto record          = static_cast<std::int32_t>(code);
        const std::size_t tag      = host[code] & 1U;
        const std::int32_t primary = tiers.primary_slots[code];
        if (primary >= 0) {
            pools[static_cast<std::size_t>(ExpertLocation::Primary)][tag]
                 [static_cast<std::size_t>(primary)]
                     .record = record;
        }
        if (tiers.bank_addresses[code] != 0) {
            pools[static_cast<std::size_t>(ExpertLocation::Helper)][tag].push_back(
                {.address = tiers.bank_addresses[code], .record = record});
        }
        const auto layer  = static_cast<std::int32_t>(code / kRoutedExperts);
        const auto expert = static_cast<std::int32_t>(code % kRoutedExperts);
        if (store.kept(layer, expert)) {
            pools[static_cast<std::size_t>(ExpertLocation::Ram)][tag].push_back(
                {.address = host[code] & ~std::uint64_t{1},
                 .host    = store.writable_record(layer, expert).data(),
                 .record  = record});
        }
    }
    for (std::size_t tag = 0; tag < kCodecs; ++tag) {
        auto& ram = pools[static_cast<std::size_t>(ExpertLocation::Ram)][tag];
        ram.insert(ram.end(), tiers.ram_slack[tag].begin(), tiers.ram_slack[tag].end());
    }
    // The constructor rejects a record with no slot or with two.
    std::vector<ExpertRecordClass> classes;
    classes.reserve(store.codecs().size());
    for (const MoeExpertCodec codec : store.codecs()) {
        classes.push_back(moe_record_class(codec));
    }
    directory_.emplace(classes, kMoeClassBytes, std::move(pools));
    commit_host_.emplace(kMaxCommits * sizeof(ExpertCommitEntry) + sizeof(std::int32_t));
    commit_device_ = DeviceBuffer(kMaxCommits * sizeof(ExpertCommitEntry) + 256);
}

Tensor ExpertResidency::flex_slot_index() const {
    return Tensor(slot_index_.data, DType::I32, {kRoutedExperts, layers_});
}

void ExpertResidency::commit_moves(std::span<const ExpertCommit> moves, cudaStream_t stream) {
    if (!directory_ || moves.empty() || moves.size() > kMaxCommits) {
        throw std::invalid_argument("ExpertResidency: a commit needs a directory and 1 to 64 "
                                    "entries");
    }
    std::array<ExpertCommitEntry, kMaxCommits> encoded{};
    for (std::size_t i = 0; i < moves.size(); ++i) { encoded[i] = moe_commit_entry(moves[i]); }
    const std::span<const ExpertCommitEntry> entries(encoded.data(), moves.size());
    auto* host                   = static_cast<std::byte*>(commit_host_.value().data());
    const std::size_t list_bytes = entries.size_bytes();
    std::memcpy(host, entries.data(), list_bytes);
    auto* device_list  = static_cast<std::byte*>(commit_device_.p);
    auto* device_error = device_list + kMaxCommits * sizeof(ExpertCommitEntry);
    // The pinned staging is not rewritten before the synchronization below.
    CUDA_CHECK(cudaMemcpyAsync(device_list, host, list_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(device_error, 0, sizeof(std::int32_t), stream));
    Tensor table    = expert_table();
    Tensor hosts    = host_table();
    Tensor eligible = refill_eligible_;
    Tensor local    = local_bits_;
    const Tensor list(device_list, DType::I64,
                      {ops::kMoeResidencyEntryWords, static_cast<std::int32_t>(entries.size())});
    Tensor error(device_error, DType::I32, {1});
    ops::moe_expert_residency_commit(table, hosts, cache(), mirror_state(), local, eligible, list,
                                     error, stream);
    auto* host_error = host + kMaxCommits * sizeof(ExpertCommitEntry);
    CUDA_CHECK(cudaMemcpyAsync(host_error, device_error, sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(commit_done_.get(), stream));
    CUDA_CHECK(cudaEventSynchronize(commit_done_.get()));
    std::int32_t failed = 0;
    std::memcpy(&failed, host_error, sizeof(failed));
    if (failed != 0) {
        throw ExpertMoveError("expert residency: the device refused the commit of entry " +
                              std::to_string(failed - 1));
    }
    for (const ExpertCommitEntry& entry : entries) {
        const auto code = static_cast<std::size_t>(
            entry[static_cast<std::size_t>(ops::MoeResidencyEntryWord::Code)]);
        const bool mirror = (entry[static_cast<std::size_t>(ops::MoeResidencyEntryWord::Bits)] &
                             ops::kMoeResidencyMirror) != 0;
        const auto bit    = std::uint32_t{1} << (code % 32);
        mirror_bits_[code / 32] =
            mirror ? (mirror_bits_[code / 32] | bit) : (mirror_bits_[code / 32] & ~bit);
    }
    request_refill();
}

void ExpertResidency::populate(const ExpertHostStore& store, const ExpertSlotPlan& plan,
                               std::span<const std::uint64_t> calib_counts, cudaStream_t stream,
                               const ExpertTiers& tiers) {
    if (populated_ || store.layers() != layers_) {
        throw std::logic_error("ExpertResidency: incompatible or repeated population");
    }
    plan_                     = plan;
    populated_                = true;
    const auto flex_addresses = flex_addresses_;
    const std::size_t experts = static_cast<std::size_t>(layers_) * kRoutedExperts;
    if (!calib_counts.empty() && calib_counts.size() != experts) {
        throw std::invalid_argument("ExpertResidency: calib_counts must be empty or [L * 512]");
    }
    const bool tiered = !tiers.primary_slots.empty() || !tiers.admit_eligibility.empty() ||
                        !tiers.mirror_domain.empty();
    if (tiered &&
        (tiers.primary_slots.size() != experts || tiers.admit_eligibility.size() != experts / 32 ||
         (!tiers.mirror_domain.empty() && tiers.mirror_domain.size() != experts / 32))) {
        throw std::invalid_argument("ExpertResidency: tiers must give I32[L*512] primary slots, "
                                    "U32[L,16] eligibility and an empty or U32[L,16] mirror "
                                    "domain");
    }
    if (tiered != (tiers.pinned_pools != nullptr)) {
        throw std::invalid_argument(
            "ExpertResidency: tiers must come with the filled pinned pools, and only tiers do");
    }
    const std::span<const std::uint32_t> admit_eligibility = tiers.admit_eligibility;
    const auto eligible                                    = [&](std::size_t entry) {
        return !tiered || bit_set(admit_eligibility, entry);
    };
    const auto mirrored = [&](std::size_t entry) { return bit_set(tiers.mirror_domain, entry); };
    constexpr auto kFlexTag = tag_of(MoeExpertCodec::F3G32);
    if (std::ranges::any_of(plan_.slots, [](auto count) { return count < 0; })) {
        throw std::invalid_argument("ExpertResidency: negative slot count");
    }
    if (tiers.warm_primary_weight < 1 ||
        tiers.warm_primary_weight > ops::kMoeCacheMaxPrimaryWeight) {
        throw std::invalid_argument("ExpertResidency: warm primary weight out of range");
    }
    refill_primary_weight_ = tiers.warm_primary_weight;
    for (std::size_t entry = 0; entry < experts; ++entry) {
        // Bit 0 of a host address is the record's codec tag.
        const bool f3 = (store.device_addresses()[entry] & 1U) == kFlexTag;
        if (eligible(entry) && f3) { ++admittable_f3_records_; }
        if (mirrored(entry) && (!f3 || eligible(entry) || tiers.primary_slots[entry] >= 0 ||
                                (store.device_addresses()[entry] & ~std::uint64_t{1}) != 0)) {
            throw std::invalid_argument("ExpertResidency: mirrors must be unkept F3 records "
                                        "outside P and admission");
        }
    }
    pinned_ = tiered;
    mirror_bits_.assign(tiers.mirror_domain.begin(), tiers.mirror_domain.end());
    mirrors_enabled_ =
        std::ranges::any_of(mirror_bits_, [](std::uint32_t word) { return word != 0; });
    // Mirror refills copy out of the helper's staging only with a helper, a mirror and a slot.
    if (helper_ != nullptr && mirrors_enabled_ && flex_slots_ != 0) {
        mirror_copy_stream_.emplace();
    }

    // Without tiers, calibration selects nonzero-count records per codec. With tiers the caller
    // already selected both classes together and copied the mirrors into their assigned slots.
    const std::span<const std::uint64_t> host = store.device_addresses();
    std::array<std::vector<std::int32_t>, kCodecs> warm;
    if (!tiered && !calib_counts.empty()) {
        std::vector<std::int32_t> order(experts);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
            return calib_counts[static_cast<std::size_t>(a)] >
                   calib_counts[static_cast<std::size_t>(b)];
        });
        const auto take = [&](std::int32_t code) {
            const std::size_t tag           = host[static_cast<std::size_t>(code)] & 1U;
            std::vector<std::int32_t>& list = warm[tag];
            const std::size_t capacity      = pool_slots(cache_plan_, flex_addresses.size(), tag);
            if (list.size() >= capacity) { return false; }
            list.push_back(code);
            return true;
        };
        for (const std::int32_t code : order) {
            const auto entry = static_cast<std::size_t>(code);
            if (calib_counts[entry] == 0) { break; }
            static_cast<void>(take(code));
        }
    }
    if ((!tiered && !tiers.warm_flex.empty()) ||
        tiers.warm_flex.size() > std::min(experts, flex_addresses.size())) {
        throw std::invalid_argument("ExpertResidency: invalid warm flex plan size");
    }
    warm_mirrors_ = static_cast<std::int32_t>(
        std::ranges::count(tiers.warm_flex, true, &WarmFlexRecord::mirror));
    // Pinned records: the pool slot of each, checked against the fixed capacity before any
    // allocation.
    std::array<std::int32_t, kCodecs> pinned_counts{};
    if (tiered) {
        std::array<std::vector<bool>, kCodecs> taken;
        for (std::size_t tag = 0; tag < kCodecs; ++tag) {
            taken[tag].assign(static_cast<std::size_t>(plan_.slots[tag]), false);
        }
        for (std::size_t entry = 0; entry < experts; ++entry) {
            const std::int32_t slot = tiers.primary_slots[entry];
            if (slot < 0) { continue; }
            const std::size_t tag = host[entry] & 1U;
            const auto position   = static_cast<std::size_t>(slot);
            if (position >= taken[tag].size() || taken[tag][position] ||
                (admit_eligibility[entry / 32] >> (entry % 32) & 1U) != 0) {
                throw std::invalid_argument(
                    "ExpertResidency: a pinned record needs its own fixed slot and no admission");
            }
            taken[tag][position] = true;
            ++pinned_counts[tag];
        }
        if (pinned_counts != plan_.slots) {
            throw std::invalid_argument(
                "ExpertResidency: the pinned records must fill every fixed slot");
        }
    }

    for (std::size_t tag = 0; tag < kCodecs; ++tag) {
        const auto fixed = static_cast<std::size_t>(plan_.slots[tag]);
        const auto bytes = fixed * record_bytes(static_cast<MoeExpertCodec>(tag));
        if (tiered) {
            slots_[tag] = std::move((*tiers.pinned_pools)[tag]);
            if (slots_[tag].bytes != bytes) {
                throw std::invalid_argument(
                    "ExpertResidency: a pinned pool must hold exactly its fixed slots");
            }
        } else if (bytes != 0) {
            slots_[tag] = DeviceBuffer(bytes);
        }
    }

    const bool admits =
        !tiered || std::ranges::any_of(admit_eligibility, [](auto word) { return word != 0; });
    refill_enabled_                      = admits || (helper_ != nullptr && mirrors_enabled_);
    const auto table_bytes               = experts * sizeof(std::uint64_t);
    constexpr std::size_t kActivityBytes = ops::kMoeMirrorActivityEntries * sizeof(std::int32_t);
    if (tiered) {
        check_cuda(cudaMemcpyAsync(refill_eligible_.data, admit_eligibility.data(),
                                   admit_eligibility.size_bytes(), cudaMemcpyHostToDevice, stream),
                   "refill eligibility upload");
    }
    if (!tiers.mirror_domain.empty()) {
        check_cuda(cudaMemcpyAsync(refill_mirrors_.data, tiers.mirror_domain.data(),
                                   tiers.mirror_domain.size_bytes(), cudaMemcpyHostToDevice,
                                   stream),
                   "mirror domain upload");
        // Every flex slot is held until KvExpertExtents reports otherwise.
        placement_open_ = mirror_copy_stream_.has_value();
        const std::array<std::int32_t, ops::kMoeMirrorActivityEntries> activity{
            placement_open_ ? 1 : 0, warm_mirrors_, admits ? 0 : 1};
        check_cuda(cudaMemcpyAsync(mirror_activity_.data, activity.data(), kActivityBytes,
                                   cudaMemcpyHostToDevice, stream),
                   "mirror activity upload");
    }

    // Every allocation precedes the first transfer. Pageable sources are staged before
    // cudaMemcpyAsync returns and warm records live in the store, so unwinding after a failed
    // call frees no host buffer a queued copy still reads.
    std::vector<std::uint64_t> expert_table(host.begin(), host.end());
    std::vector<std::int32_t> slot_index(experts, ops::kMoeCacheNoSlot);
    const std::array<std::int32_t, kCodecs> hands{};
    for (std::size_t entry = 0; tiered && entry < experts; ++entry) {
        if (tiers.primary_slots[entry] < 0) { continue; }
        const auto tag      = host[entry] & 1U;
        const auto record   = record_bytes(static_cast<MoeExpertCodec>(tag));
        expert_table[entry] = (reinterpret_cast<std::uint64_t>(slots_[tag].p) +
                               static_cast<std::size_t>(tiers.primary_slots[entry]) * record) |
                              tag;
    }
    std::array<std::vector<std::int32_t>, kCodecs> owners;
    for (std::size_t tag = 0; tag < kCodecs; ++tag) {
        const auto fixed        = static_cast<std::size_t>(cache_plan_.slots[tag]);
        const std::size_t slots = pool_slots(cache_plan_, flex_addresses.size(), tag);
        if (slots == 0) { continue; }
        const std::size_t record = record_bytes(static_cast<MoeExpertCodec>(tag));
        // Fixed slots lie in this pool's allocation, flex slots at the addresses their owner lent.
        const auto slot_address = [&](std::size_t slot) -> std::uint64_t {
            return slot < fixed ? reinterpret_cast<std::uint64_t>(slots_[tag].p) + slot * record
                                : flex_addresses[slot - fixed];
        };
        // Empty slots first, then the warm experts from coldest to hottest.
        std::vector<std::int32_t>& owner = owners[tag];
        owner.assign(slots, ops::kMoeCacheEmptySlot);
        const auto install = [&](std::int32_t code, std::size_t slot, bool mirror) {
            const auto entry            = static_cast<std::size_t>(code);
            const std::uint64_t address = slot_address(slot);
            if (owner[slot] != ops::kMoeCacheEmptySlot ||
                slot_index[entry] != ops::kMoeCacheNoSlot) {
                throw std::invalid_argument("ExpertResidency: overlapping warm assignment");
            }
            if (!mirror) {
                // NOLINTNEXTLINE(performance-no-int-to-ptr): the selected slot's device address.
                void* const destination = reinterpret_cast<void*>(address);
                check_cuda(cudaMemcpyAsync(
                               destination,
                               store.record(code / kRoutedExperts, code % kRoutedExperts).data(),
                               record, cudaMemcpyHostToDevice, stream),
                           "warm record copy");
            }
            owner[slot]         = code;
            slot_index[entry]   = static_cast<std::int32_t>(slot);
            expert_table[entry] = address | tag;
        };
        for (std::size_t rank = 0; rank < warm[tag].size(); ++rank) {
            install(warm[tag][rank], slots - 1 - rank, false);
        }
        if (tag == kFlexTag) {
            for (const WarmFlexRecord& warm_record : tiers.warm_flex) {
                const auto entry = static_cast<std::size_t>(warm_record.code);
                if (entry >= experts || (host[entry] & 1U) != tag ||
                    !(warm_record.mirror ? mirrored(entry) : eligible(entry)) ||
                    warm_record.flex_slot >= flex_addresses.size()) {
                    throw std::invalid_argument("ExpertResidency: invalid warm flex assignment");
                }
                install(warm_record.code, warm_record.flex_slot, warm_record.mirror);
            }
        }
        check_cuda(cudaMemcpyAsync(owner_[tag].data, owner.data(), owner_[tag].bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "owner upload");
        check_cuda(cudaMemsetAsync(referenced_[tag].data, 0, referenced_[tag].bytes, stream),
                   "reference bit clear");
    }
    check_cuda(cudaMemcpyAsync(slot_index_.data, slot_index.data(), slot_index_.bytes,
                               cudaMemcpyHostToDevice, stream),
               "slot index upload");
    if (!flex_addresses.empty()) {
        check_cuda(cudaMemcpyAsync(flex_address_.data, flex_addresses.data(), flex_address_.bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "flex address upload");
    }
    // Each hand starts at its range's first slot (a pool with an empty range never reads it).
    check_cuda(cudaMemcpyAsync(clock_hands_.data, hands.data(), clock_hands_.bytes,
                               cudaMemcpyHostToDevice, stream),
               "hand upload");
    check_cuda(cudaMemsetAsync(frequency_counts_.data, 0, frequency_counts_.bytes, stream),
               "frequency clear");
    check_cuda(cudaMemsetAsync(frequency_lookups_.data, 0, frequency_lookups_.bytes, stream),
               "frequency lookups clear");
    check_cuda(cudaMemcpyAsync(expert_table_.data, expert_table.data(), table_bytes,
                               cudaMemcpyHostToDevice, stream),
               "expert table upload");
    check_cuda(
        cudaMemcpyAsync(host_table_.data, host.data(), table_bytes, cudaMemcpyHostToDevice, stream),
        "host table upload");
    check_cuda(cudaMemsetAsync(fill_table_.data, 0, table_bytes, stream), "fill table clear");
    // The state is complete for work on any stream once the constructor returns.
    check_cuda(cudaStreamSynchronize(stream), "initial state synchronization");
}

ExpertResidency::~ExpertResidency() {
    // Also covers an exception between queuing a copy and recording its completion event. The
    // mirror copy stream drains in its own destructor.
    if (refill_copy_stream_) {
        // A sticky device fault is reported by execution; teardown cannot propagate it.
        static_cast<void>(cudaStreamSynchronize(*refill_copy_stream_));
    }
}

void ExpertResidency::request_refill() {
    if (!refill_enabled_ || flex_slots_ == 0) { return; }
    refill_requested_ = true;
    ++refill_generation_;
}

void ExpertResidency::note_decode_round(std::int32_t primary_weight) {
    if (primary_weight < 1 || primary_weight > ops::kMoeCacheMaxPrimaryWeight) {
        throw std::invalid_argument("ExpertResidency: primary weight out of range");
    }
    refill_primary_weight_ = primary_weight;
    if (placement_open_) { request_refill(); }
}

void ExpertResidency::set_flex_held(std::int32_t held_slots, cudaStream_t stream) {
    if (held_slots < 0 || held_slots > flex_slots_) {
        throw std::invalid_argument("ExpertResidency: held flex slots out of range");
    }
    const bool open = mirror_copy_stream_.has_value() && held_slots != 0;
    if (open == placement_open_) { return; }
    placement_open_         = open;
    const std::int32_t flag = open ? 1 : 0;
    // A pageable source is staged before cudaMemcpyAsync returns, so the local may go out of scope.
    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::int32_t*>(mirror_activity_.data) +
                                   ops::kMoeMirrorPlacementOpen,
                               &flag, sizeof(flag), cudaMemcpyHostToDevice, stream));
}

ops::MoeMirrorState ExpertResidency::mirror_state() {
    return {.domain = refill_mirrors_, .activity = mirror_activity_};
}

std::int32_t ExpertResidency::resident_mirrors(cudaStream_t stream) {
    constexpr auto kFlexTag = tag_of(MoeExpertCodec::F3G32);
    if (!mirrors_enabled_ || flex_slots_ == 0) { return 0; }
    std::vector<std::int32_t> owners(static_cast<std::size_t>(flex_slots_));
    const auto* flex_owners = static_cast<const std::int32_t*>(owner_[kFlexTag].data);
    CUDA_CHECK(cudaMemcpyAsync(owners.data(), flex_owners, owners.size() * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return static_cast<std::int32_t>(std::ranges::count_if(owners, [&](std::int32_t owner) {
        return owner >= 0 && (mirror_bits_[static_cast<std::size_t>(owner) / 32] >>
                                  (static_cast<std::size_t>(owner) % 32) &
                              1U) != 0;
    }));
}

ExpertResidency::RefillResult ExpertResidency::refill_result() const noexcept {
    RefillResult selected{};
    std::memcpy(&selected, refill_result_.data(), sizeof(selected));
    return selected;
}

bool ExpertResidency::advance_refill() {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (refill_phase_ == RefillPhase::Selection) {
        if (!event_complete(refill_done_.get())) { return false; }
        const RefillResult selected = refill_result();
        // A mirror whose record a commit moved out of the bank since its selection gets no
        // readback: its slot never receives bytes, and publish returns it empty (the record left
        // the domain). A tail selection whose record a commit moved into the bank takes the
        // readback path; publish rejects it on its host_table source all the same.
        if (selected.code < 0 || !bit_set(mirror_bits_, static_cast<std::size_t>(selected.code))) {
            refill_phase_ = RefillPhase::LocalCopy;
            return true;
        }
        // A forced join may have published the previous mirror after a stream wait only, so its
        // CUDA copy can still be reading the staging the readback would overwrite.
        if (!event_complete(mirror_copied_.get())) { return false; }
        const std::int32_t flex_slot = selected.slot;
        if (flex_slot < 0 || flex_slot >= flex_slots_) {
            throw std::logic_error("ExpertResidency: refill reserved slot " +
                                   std::to_string(selected.slot) + " outside the flex range");
        }
        const ExpertDirectory& directory = directory_.value();
        const std::uint64_t bank_address = directory.slot(directory.slot_of(selected.code)).address;
        if (!helper_->begin_mirror_readback(bank_address)) { return false; }
        const std::uint64_t address = flex_addresses_[static_cast<std::size_t>(flex_slot)];
        // NOLINTNEXTLINE(performance-no-int-to-ptr): flex slots are stored as device addresses.
        mirror_destination_ = reinterpret_cast<void*>(address);
        refill_phase_       = RefillPhase::HelperRead;
    }
    if (refill_phase_ == RefillPhase::HelperRead) {
        if (helper_ == nullptr) {
            throw std::logic_error("ExpertResidency: helper readback phase without a helper");
        }
        const void* source = helper_->mirror_readback(MirrorReadback::Poll);
        if (source == nullptr) { return false; }
        auto* const copy_stream = mirror_copy_stream_.value().get();
        CUDA_CHECK(cudaMemcpyAsync(mirror_destination_, source, ops::kMoeF3RecordBytes,
                                   cudaMemcpyHostToDevice, copy_stream));
        CUDA_CHECK(cudaEventRecord(mirror_copied_.get(), copy_stream));
        CUDA_CHECK(cudaEventRecord(refill_done_.get(), copy_stream));
        refill_phase_ = RefillPhase::MirrorCopy;
    }
#endif
    return true;
}

void ExpertResidency::join_refill(cudaStream_t stream) {
    if (refill_phase_ == RefillPhase::Idle) { return; }
    // refill_done_ follows the selection feedback and the tail record's fill (LocalCopy,
    // Selection, HelperRead) or the mirror's CUDA copy (MirrorCopy).
    CUDA_CHECK(cudaStreamWaitEvent(stream, refill_done_.get(), 0));
    Tensor table = expert_table();
    if (refill_phase_ == RefillPhase::Selection || refill_phase_ == RefillPhase::HelperRead) {
        // No CUDA copy of a mirror was queued, so a selected mirror's slot never received bytes:
        // release it on the device; a selected tail record is left for the publish below.
        ops::moe_expert_cache_refill_release_mirror(cache(), refill_state_, refill_source_,
                                                    mirror_state(), stream);
    }
    // Publish validates the reservation against the record's current residency, so a record
    // that a commit moved since its selection returns the slot empty.
    const ops::MoeMirrorState mirrors = mirror_state();
    ops::moe_expert_cache_refill_publish(table, host_table(), cache(), refill_state_,
                                         refill_source_, stream,
                                         mirrors.domain.data != nullptr ? &mirrors : nullptr);
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (refill_phase_ == RefillPhase::HelperRead) {
        // HIP writes only to helper-owned staging, so releasing the CUDA slot needs no HIP wait.
        helper_->abandon_mirror_readback();
    }
#endif
    refill_phase_ = RefillPhase::Idle;
}

ExpertResidency::RefillService
ExpertResidency::service_refill(cudaStream_t stream, cudaStream_t copy_stream, bool allow) {
    if (refill_copy_stream_ && *refill_copy_stream_ != copy_stream) {
        throw std::invalid_argument("ExpertResidency: refill copy stream changed");
    }
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    // Keep polling even if no refill can start, so an idle worker still detects a failed drain.
    if (helper_ != nullptr && !helper_->settle_mirror_drain(MirrorReadback::Poll)) {
        return RefillService::Draining;
    }
#endif
    if (refill_phase_ != RefillPhase::Idle) {
        // The reservation was gated when issued; finish its transfer even if new work arrived.
        if (!advance_refill() || !event_complete(refill_done_.get())) {
            return RefillService::Pending;
        }
        // Feedback belongs to this completed selection. A subsequent give_back must not be
        // lost if this selection found no placement before those slots became available.
        if (refill_result().code < 0 && selected_generation_ == refill_generation_) {
            refill_requested_ = false;
        }
        join_refill(stream);
    }
    if (allow && refill_requested_) {
        Tensor table = expert_table();
        const ops::MoeRefillMirrors mirrors{.state          = mirror_state(),
                                            .min_count      = kMirrorAdmitCount,
                                            .primary_weight = refill_primary_weight_};
        ops::moe_expert_cache_refill_select(
            table, host_table(), cache(), refill_state_, refill_source_, refill_destination_,
            stream, refill_eligible_.data != nullptr ? &refill_eligible_ : nullptr,
            refill_mirrors_.data != nullptr ? &mirrors : nullptr);
        CUDA_CHECK(cudaEventRecord(refill_selected_.get(), stream));
        refill_copy_stream_ = copy_stream;
        CUDA_CHECK(cudaStreamWaitEvent(copy_stream, refill_selected_.get(), 0));
        if (refill_copy_delay_us_ != 0) { delay_stream(copy_stream, refill_copy_delay_us_); }
        ops::moe_expert_cache_fill(refill_source_, refill_destination_, 0, copy_stream,
                                   ops::kMoeStagingFillBlocks);
        CUDA_CHECK(cudaMemcpyAsync(refill_result_.data(), refill_state_.data, sizeof(RefillResult),
                                   cudaMemcpyDeviceToHost, copy_stream));
        CUDA_CHECK(cudaEventRecord(refill_done_.get(), copy_stream));
        selected_generation_ = refill_generation_;
        refill_phase_        = placement_open_ ? RefillPhase::Selection : RefillPhase::LocalCopy;
    }
    return refill_phase_ != RefillPhase::Idle || (allow && refill_requested_)
               ? RefillService::Pending
               : RefillService::Idle;
}

ops::MoeExpertCache ExpertResidency::cache() {
    ops::MoeExpertCache cache;
    constexpr auto kFlexTag       = tag_of(MoeExpertCodec::F3G32);
    std::int64_t admittable_slots = 0;
    for (std::size_t tag = 0; tag < kCodecs; ++tag) {
        const auto slots = static_cast<std::int32_t>(
            pool_slots(cache_plan_, static_cast<std::size_t>(flex_slots_), tag));
        admittable_slots += slots;
        if (slots == 0) { continue; }
        ops::MoeExpertSlotPool& view = cache.pools[tag];
        if (cache_plan_.slots[tag] != 0) { view.slots = {slots_[tag].p, slots_[tag].bytes}; }
        view.record_bytes = record_bytes(static_cast<MoeExpertCodec>(tag));
        if (tag == kFlexTag && flex_slots_ != 0) {
            view.flex_address = Tensor(flex_address_.data, DType::I64, {flex_slots_});
        }
        view.owner      = Tensor(owner_[tag].data, DType::I32, {slots});
        view.referenced = Tensor(referenced_[tag].data, DType::U8, {slots});
    }
    cache.slot_index      = Tensor(slot_index_.data, DType::I32, {kRoutedExperts, layers_});
    cache.clock_hands     = Tensor(clock_hands_.data, DType::I32, {ops::kMoeCacheCodecTags});
    cache.reference_limit = kExpertReferenceLimit;
    cache.frequency       = ops::MoeExpertFrequency{
        .counts  = Tensor(frequency_counts_.data, DType::I32, {kRoutedExperts, layers_}),
        .lookups = Tensor(frequency_lookups_.data, DType::I32, {1}),
        // Without an admittable slot the counts decide nothing (no admit has a victim and refill
        // is off), so the longest period the Op accepts spares the admits a halving pass over
        // every count; the clamp keeps the narrowing exact for any pool size.
        .halving_lookups = admittable_slots == 0 ? ops::kMoeCacheMaxHalvingLookups
                                                 : static_cast<std::int32_t>(std::min<std::int64_t>(
                                                       ops::kMoeCacheMaxHalvingLookups,
                                                       kFrequencyHalvingSlots * admittable_slots)),
    };
    return cache;
}

Tensor ExpertResidency::expert_table() { return table_view(expert_table_, layers_); }

Tensor ExpertResidency::host_table() { return table_view(host_table_, layers_); }

Tensor ExpertResidency::fill_table() { return table_view(fill_table_, layers_); }

} // namespace ninfer::runtime::expert_offload
