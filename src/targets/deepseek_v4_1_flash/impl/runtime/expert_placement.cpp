#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"

#include "artifact/materializer.h"
#include "artifact/reader.h"
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
#    include "runtime/expert_offload/expert_helper_placement.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

constexpr std::size_t kRecords = static_cast<std::size_t>(kLayers) * kExperts;
// Words between consecutive layers' local-expert bitsets: the six words rounded up to 32 bytes, so
// every layer's bitset is 16-byte aligned as the expert Ops require.
constexpr std::size_t kLocalStrideWords = 8;
static_assert(kLocalStrideWords >= ops::kIqExpertMaskWords && kLocalStrideWords * 4 % 16 == 0);

std::uint64_t record_bytes(std::int32_t layer) {
    return static_cast<std::uint64_t>(ops::iq_expert_record_bytes(expert_codecs(layer)));
}

namespace eo = runtime::expert_offload;

constexpr ops::IqExpertCodecPair kDsparkCodecs{ops::IqExpertCodec::Mxfp4,
                                               ops::IqExpertCodec::Mxfp4};
constexpr std::size_t kDsparkRecords = static_cast<std::size_t>(kDsparkStages) * kDsparkExperts;
constexpr auto kDsparkRecordBytes =
    static_cast<std::uint64_t>(ops::iq_expert_record_bytes(kDsparkCodecs));
static_assert(kDsparkRecordBytes % ops::kIqRecordAlignment == 0);

constexpr bool same_pair(ops::IqExpertCodecPair a, ops::IqExpertCodecPair b) {
    return a.gate_up == b.gate_up && a.down == b.down;
}

// Bytes of one record of each class.
std::array<std::size_t, kExpertClassPairs.size()> class_bytes() {
    std::array<std::size_t, kExpertClassPairs.size()> bytes{};
    for (std::size_t c = 0; c < bytes.size(); ++c) {
        bytes[c] = static_cast<std::size_t>(ops::iq_expert_record_bytes(kExpertClassPairs[c]));
    }
    return bytes;
}

} // namespace

eo::ExpertRecordClass expert_record_class(std::int32_t layer) {
    const ops::IqExpertCodecPair pair = expert_codecs(layer);
    for (std::size_t c = 0; c < kExpertClassPairs.size(); ++c) {
        if (same_pair(kExpertClassPairs[c], pair)) { return static_cast<eo::ExpertRecordClass>(c); }
    }
    throw std::logic_error("expert placement: a layer's codec pair has no record class");
}

ExpertPlacementPlan plan_expert_placement(std::span<const std::uint64_t> counts,
                                          std::uint64_t device_budget_bytes) {
    if (counts.size() != kRecords) {
        throw std::invalid_argument("expert placement: counts must be [40 * 192]");
    }
    std::vector<std::size_t> order(kRecords);
    std::iota(order.begin(), order.end(), std::size_t{0});
    // count_a / bytes_a > count_b / bytes_b, compared exactly as count_a * bytes_b against
    // count_b * bytes_a in 128 bits (counts below 2^64, record bytes below 2^24).
    std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) {
        const auto la = static_cast<std::int32_t>(a / kExperts);
        const auto lb = static_cast<std::int32_t>(b / kExperts);
        return static_cast<unsigned __int128>(counts[a]) * record_bytes(lb) >
               static_cast<unsigned __int128>(counts[b]) * record_bytes(la);
    });
    ExpertPlacementPlan plan;
    plan.tiers.assign(kRecords, ExpertTier::Host);
    for (const std::size_t record : order) {
        const auto layer          = static_cast<std::int32_t>(record / kExperts);
        const std::uint64_t bytes = record_bytes(layer);
        if (plan.device_bytes + bytes <= device_budget_bytes) {
            plan.tiers[record] = ExpertTier::Device;
            plan.device_bytes += bytes;
            ++plan.device_records.at(static_cast<std::size_t>(layer));
        } else {
            plan.host_bytes += bytes;
        }
    }
    return plan;
}

namespace {

constexpr std::size_t kRounds = std::tuple_size_v<decltype(HelperPlacementModel{}.rounds)>;

// Every record's distinct-hit probability per round of each modelled column count, and its
// decode-share-weighted sum.
struct HitModel {
    std::vector<std::array<double, kRounds>> hits;
    std::vector<double> weighted;
};

HitModel hit_model(std::span<const std::uint64_t> counts, const HelperPlacementModel& model) {
    HitModel m;
    m.hits.resize(kRecords);
    m.weighted.assign(kRecords, 0.0);
    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        const auto first = static_cast<std::size_t>(layer) * kExperts;
        double total     = 0.0;
        for (std::size_t e = 0; e < static_cast<std::size_t>(kExperts); ++e) {
            total += static_cast<double>(counts[first + e]);
        }
        for (std::size_t e = 0; e < static_cast<std::size_t>(kExperts); ++e) {
            // A layer without counts routes uniformly.
            const double q =
                total > 0.0
                    ? std::min(1.0, kRoutes * static_cast<double>(counts[first + e]) / total)
                    : static_cast<double>(kRoutes) / kExperts;
            for (std::size_t r = 0; r < kRounds; ++r) {
                const double h       = 1.0 - std::pow(1.0 - q, model.rounds[r].columns);
                m.hits[first + e][r] = h;
                m.weighted[first + e] += model.rounds[r].weight * h;
            }
        }
    }
    return m;
}

// Request and response bytes of one helper column per layer: the A8 activation (5,120 codes and
// 160 FP32 scales), six I32 ids and FP32 weights, and the BF16 partial.
constexpr std::int64_t kColumnLinkWholeBytes =
    std::int64_t{kHidden} + std::int64_t{kHidden / 32} * 4 + std::int64_t{2} * 4 * kRoutes +
    std::int64_t{2} * kHidden;
constexpr auto kColumnLinkBytes = static_cast<double>(kColumnLinkWholeBytes);

// The two GPUs' busy seconds of round r for per-tier read bytes (sum of h(C) bytes).
std::pair<double, double> round_seconds(const HelperPlacementModel& model, std::size_t r,
                                        double device, double helper, double host) {
    const double columns = model.rounds[r].columns;
    const double gpu     = model.shared_expert_seconds + device / model.device_bytes_per_second +
                           host / model.host_bytes_per_second;
    const double link = helper == 0.0
                            ? 0.0
                            : kLayers * (model.exchange_seconds +
                                         columns * kColumnLinkBytes / model.link_bytes_per_second);
    return {gpu, helper / model.helper_bytes_per_second + link};
}

} // namespace

ExpertPlacementPlan plan_helper_expert_placement(std::span<const std::uint64_t> counts,
                                                 std::uint64_t device_budget_bytes,
                                                 std::uint64_t helper_budget_bytes,
                                                 const HelperPlacementModel& model) {
    if (counts.size() != kRecords) {
        throw std::invalid_argument("expert placement: counts must be [40 * 192]");
    }
    const HitModel hits = hit_model(counts, model);
    std::vector<std::size_t> order(kRecords);
    std::iota(order.begin(), order.end(), std::size_t{0});
    // Hottest first; equal weights keep the lower index first.
    std::ranges::stable_sort(
        order, [&](std::size_t a, std::size_t b) { return hits.weighted[a] > hits.weighted[b]; });
    const auto bytes_of = [](std::size_t record) {
        return record_bytes(static_cast<std::int32_t>(record / kExperts));
    };
    ExpertPlacementPlan plan;
    plan.tiers.assign(kRecords, ExpertTier::Host);
    // 1. The tail: the coldest records, from the end of the order, until the rest fits both GPUs.
    std::uint64_t resident = 0;
    for (const std::size_t record : order) { resident += bytes_of(record); }
    const std::uint64_t capacity = device_budget_bytes + helper_budget_bytes;
    std::size_t n                = order.size();
    while (n > 0 && resident > capacity) {
        --n;
        resident -= bytes_of(order[n]);
    }
    // 2. For residents [0, n) in rank order, the best split: prefix sums of bytes and per-round
    // read bytes, and the tail's read bytes per round. For each prefix length a, the 5090 takes
    // [0, a) and the coldest suffix [c, n) it can still hold (c never decreases as a grows); the
    // split fits when the middle fits the helper. Record granularity can leave no fitting split,
    // and then the next-coldest resident moves to the tail.
    std::optional<std::pair<std::size_t, std::size_t>> best;
    for (; !best; --n) {
        std::vector<std::uint64_t> bytes(n + 1, 0);
        std::vector<std::array<double, kRounds>> reads(n + 1);
        std::array<double, kRounds> tail{};
        for (std::size_t i = 0; i < order.size(); ++i) {
            const std::size_t record = order[i];
            const auto b             = static_cast<double>(bytes_of(record));
            if (i >= n) {
                for (std::size_t r = 0; r < kRounds; ++r) { tail[r] += hits.hits[record][r] * b; }
                continue;
            }
            bytes[i + 1] = bytes[i] + bytes_of(record);
            for (std::size_t r = 0; r < kRounds; ++r) {
                reads[i + 1][r] = reads[i][r] + hits.hits[record][r] * b;
            }
        }
        std::size_t c    = 0;
        double best_cost = 0.0;
        for (std::size_t a = 0; a <= n; ++a) {
            if (bytes[a] > device_budget_bytes) { break; }
            c = std::max(c, a);
            while (c < n && bytes[a] + (bytes[n] - bytes[c]) > device_budget_bytes) { ++c; }
            if (bytes[c] - bytes[a] > helper_budget_bytes) { continue; }
            double cost = 0.0;
            for (std::size_t r = 0; r < kRounds; ++r) {
                const double device      = reads[a][r] + (reads[n][r] - reads[c][r]);
                const double helper      = reads[c][r] - reads[a][r];
                const auto [gpu, remote] = round_seconds(model, r, device, helper, tail[r]);
                cost += model.rounds[r].weight * std::max(gpu, remote);
            }
            if (!best || cost <= best_cost) {
                best      = {a, c};
                best_cost = cost;
            }
        }
        // n == 0 always fits (a = c = 0), so the loop ends before n wraps.
        if (best) { break; }
    }
    const auto [a, split] = *best;
    for (std::size_t i = 0; i < order.size(); ++i) {
        const std::size_t record = order[i];
        const auto layer         = static_cast<std::size_t>(record / kExperts);
        if (i >= n) {
            plan.host_bytes += bytes_of(record);
        } else if (i < a || i >= split) {
            plan.tiers[record] = ExpertTier::Device;
            plan.device_bytes += bytes_of(record);
            ++plan.device_records.at(layer);
        } else {
            plan.tiers[record] = ExpertTier::Helper;
            plan.helper_bytes += bytes_of(record);
            ++plan.helper_records.at(layer);
        }
    }
    return plan;
}

std::vector<HelperPlacementTimes> model_helper_placement(const ExpertPlacementPlan& plan,
                                                         std::span<const std::uint64_t> counts,
                                                         const HelperPlacementModel& model) {
    if (counts.size() != kRecords || plan.tiers.size() != kRecords) {
        throw std::invalid_argument("expert placement model: plan and counts must be [40 * 192]");
    }
    const HitModel hits = hit_model(counts, model);
    std::vector<HelperPlacementTimes> times;
    for (std::size_t r = 0; r < kRounds; ++r) {
        std::array<double, 3> read{}, lookups{};
        for (std::size_t record = 0; record < kRecords; ++record) {
            const auto tier = static_cast<std::size_t>(plan.tiers[record]);
            read[tier] +=
                hits.hits[record][r] *
                static_cast<double>(record_bytes(static_cast<std::int32_t>(record / kExperts)));
            lookups[tier] += static_cast<double>(counts[record]);
        }
        const double total       = lookups[0] + lookups[1] + lookups[2];
        const auto [gpu, remote] = round_seconds(model, r, read[0], read[1], read[2]);
        times.push_back({.columns        = model.rounds[r].columns,
                         .device_seconds = gpu,
                         .helper_seconds = remote,
                         .device_share   = total > 0 ? lookups[0] / total : 0,
                         .helper_share   = total > 0 ? lookups[1] / total : 0,
                         .host_share     = total > 0 ? lookups[2] / total : 0});
    }
    return times;
}

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
runtime::expert_offload::ExpertOffloadModel
expert_offload_model(std::span<const std::uint64_t> counts) {
    runtime::expert_offload::IqExpertRecords records;
    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        records.layers.push_back(expert_codecs(layer));
    }
    return {.records = std::move(records), .placement_counts = counts};
}
#endif

namespace {

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
// Ends the helper's record upload when the record pass's scope ends
// (ExpertHelperSet::release_upload): nothing after finish_upload; otherwise it joins every upload
// and ends the registration of the read slots, which must outlive this guard.
class UploadRelease {
public:
    explicit UploadRelease(runtime::expert_offload::ExpertHelperSet* helpers) noexcept
        : helpers_(helpers) {}

    UploadRelease(const UploadRelease&)            = delete;
    UploadRelease& operator=(const UploadRelease&) = delete;

    ~UploadRelease() {
        if (helpers_ != nullptr) { helpers_->release_upload(); }
    }

private:
    runtime::expert_offload::ExpertHelperSet* helpers_;
};
#endif

} // namespace

ExpertPlacement::ExpertPlacement(const ExpertRecordFiles& files, const ExpertPlacementPlan& plan,
                                 DeviceContext& device, eo::ExpertResidencyMode residency,
                                 runtime::expert_offload::ExpertHelperSet* helpers,
                                 std::span<const std::uint64_t> counts,
                                 std::size_t registration_reserve_bytes)
    : plan_(plan) {
    if (plan_.tiers.size() != kRecords) {
        throw std::invalid_argument("expert placement: the plan must cover [40 * 192] records");
    }
    if (plan_.helper_bytes != 0 && helpers == nullptr) {
        throw std::invalid_argument("expert placement: helper records need the expert helper");
    }
    const bool adaptive = residency == eo::ExpertResidencyMode::Adaptive;
#ifndef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (adaptive) {
        throw std::invalid_argument("expert placement: adaptive residency requires "
                                    "NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
    }
#endif
    if (plan_.device_bytes != 0) {
        device_records_ = DeviceBuffer(static_cast<std::size_t>(plan_.device_bytes));
    }
    const bool dspark         = files.dspark.has_value();
    const std::size_t records = kRecords + (dspark ? kDsparkRecords : 0);
    if (dspark) { dspark_records_ = DeviceBuffer(static_cast<std::size_t>(dspark_bytes(files))); }
    if (plan_.host_bytes != 0) {
        host_records_ = std::make_unique<PinnedHostBuffer>(
            static_cast<std::size_t>(plan_.host_bytes), ops::kIqRecordAlignment);
    }
    if (adaptive) {
        slack_ = std::make_unique<PinnedHostBuffer>(static_cast<std::size_t>(slack_bytes()),
                                                    ops::kIqRecordAlignment);
    }
    // Records pack in layer-major order on each side; every record size is a multiple of the
    // record alignment, so every record address stays aligned. Helper records have no address
    // here: the helper's bank lays them out (ExpertHelper::place). The DSpark records follow the
    // target's in `address`, 64 per stage, all in their own device allocation.
    std::vector<std::byte*> address(records, nullptr);
    std::uint64_t device_offset = 0, host_offset = 0, helper_total = 0;
    for (std::size_t record = 0; record < kRecords; ++record) {
        const std::uint64_t bytes = record_bytes(static_cast<std::int32_t>(record / kExperts));
        static_assert(ops::kIqRecordAlignment == 256);
        if (bytes % ops::kIqRecordAlignment != 0) {
            throw std::logic_error("expert placement: record size breaks the record alignment");
        }
        switch (plan_.tiers[record]) {
        case ExpertTier::Device:
            address[record] = static_cast<std::byte*>(device_records_.p) + device_offset;
            device_offset += bytes;
            break;
        case ExpertTier::Host:
            address[record] = static_cast<std::byte*>(host_records_->data()) + host_offset;
            host_offset += bytes;
            break;
        case ExpertTier::Helper:
            helper_total += bytes;
            break;
        }
    }
    if (device_offset != plan_.device_bytes || host_offset != plan_.host_bytes ||
        helper_total != plan_.helper_bytes) {
        throw std::invalid_argument("expert placement: plan byte totals differ from its records");
    }
    for (std::size_t j = 0; j < records - kRecords; ++j) {
        address[kRecords + j] = static_cast<std::byte*>(dspark_records_.p) + j * kDsparkRecordBytes;
    }

    // One stream range per record tensor, in plane units; plane j of a tensor is expert j's
    // gate|up or down plane. Range 2 g + {0, 1} is group g's gate|up and down: target layer
    // g < 40, then DSpark stage g - 40.
    std::vector<const ExpertLayerFiles*> groups;
    groups.reserve(files.layers.size() + kDsparkStages);
    for (const ExpertLayerFiles& layer : files.layers) { groups.push_back(&layer); }
    if (dspark) {
        for (const ExpertLayerFiles& stage : *files.dspark) { groups.push_back(&stage); }
    }
    std::vector<artifact::StreamRange> ranges;
    ranges.reserve(2 * groups.size());
    for (const ExpertLayerFiles* group : groups) {
        ranges.push_back({group->gate_up, static_cast<std::size_t>(
                                              ops::iq_gate_up_plane_bytes(group->codecs.gate_up))});
        ranges.push_back(
            {group->down, static_cast<std::size_t>(ops::iq_down_plane_bytes(group->codecs.down))});
    }
    const auto first_record = [](std::size_t group) {
        return group < static_cast<std::size_t>(kLayers)
                   ? group * kExperts
                   : kRecords + (group - kLayers) * static_cast<std::size_t>(kDsparkExperts);
    };
    // Adaptive residency: each target record's two part checksums (gate|up, then down at its
    // word offset), each written once by the chunk that carries the part.
    std::vector<std::uint64_t> part_checksums(adaptive ? 2 * kRecords : 0);
    const artifact::Reader reader(files.artifact);
    artifact::PinnedReadBuffers staging;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    // The read slots are the helper's upload source: place() registers them with HIP, and the
    // guard ends that registration (after joining the uploads) before the slots are freed,
    // including on unwinds.
    const UploadRelease release(plan_.helper_bytes != 0 ? helpers : nullptr);
    runtime::expert_offload::ExpertHelper* helper = nullptr;
    if (plan_.helper_bytes != 0) {
        std::vector<bool> owned(kRecords);
        for (std::size_t record = 0; record < kRecords; ++record) {
            owned[record] = plan_.tiers[record] == ExpertTier::Helper;
        }
        const std::vector<std::vector<bool>> banks{std::move(owned)};
        const std::array registration{registration_reserve_bytes};
        helpers->place(expert_offload_model(counts), banks, registration, staging.block(),
                       staging.slots().size());
        helper = &helpers->hot();
    }
#else
    static_cast<void>(counts);
    static_cast<void>(registration_reserve_bytes);
#endif
    cudaStream_t stream = device.load_stream;
    const auto consume  = [&](artifact::StreamChunk chunk,
                              std::size_t slot) -> artifact::Reader::Completion {
        const std::size_t group         = chunk.range / 2;
        const bool down                 = chunk.range % 2 == 1;
        const ExpertLayerFiles& file    = *groups.at(group);
        const artifact::FileRange range = down ? file.down : file.gate_up;
        const std::size_t plane_bytes   = ranges.at(chunk.range).unit_bytes;
        const std::size_t down_offset =
            static_cast<std::size_t>(ops::iq_gate_up_plane_bytes(file.codecs.gate_up));
        const std::span<const std::byte> data = chunk.payload.data;
        const auto first =
            static_cast<std::size_t>((chunk.payload.absolute_offset - range.offset) / plane_bytes);
        bool copied_to_device          = false;
        [[maybe_unused]] bool uploaded = false;
        try {
            for (std::size_t j = 0; j * plane_bytes < data.size(); ++j) {
                const std::size_t record = first_record(group) + first + j;
                const std::byte* source  = data.data() + j * plane_bytes;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
                if (adaptive && record < kRecords) {
                    part_checksums[2 * record + (down ? 1 : 0)] = eo::expert_record_checksum(
                        std::span(source, plane_bytes), down ? down_offset / 8 : 0);
                }
#endif
                // DSpark records are device records outside the plan.
                switch (record >= kRecords ? ExpertTier::Device : plan_.tiers[record]) {
                case ExpertTier::Device:
                    CUDA_CHECK(cudaMemcpyAsync(address.at(record) + (down ? down_offset : 0),
                                               source, plane_bytes, cudaMemcpyHostToDevice,
                                               stream));
                    copied_to_device = true;
                    break;
                case ExpertTier::Host:
                    std::memcpy(address.at(record) + (down ? down_offset : 0), source, plane_bytes);
                    break;
                case ExpertTier::Helper:
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
                    static_cast<void>(helper->upload_record(static_cast<std::int32_t>(record),
                                                            down ? 1 : 0,
                                                            std::span(source, plane_bytes)));
                    uploaded = true;
#endif
                    break;
                }
            }
        } catch (...) {
            // The copies already enqueued from this slot must finish before the slot is reused;
            // the original failure is the one reported.
            static_cast<void>(cudaStreamSynchronize(stream));
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
            if (uploaded) { helper->settle_upload(); }
#endif
            throw;
        }
        artifact::Reader::Completion cuda = copied_to_device
                                                ? staging.release_after_copies(slot, stream)
                                                : artifact::Reader::Completion{};
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        if (uploaded) {
            // A CUDA failure aborts the process (CUDA_CHECK), so the HIP wait always runs.
            return [cuda = std::move(cuda), hip = helper->upload_fence(slot)] {
                if (cuda) { cuda(); }
                hip();
            };
        }
#endif
        return cuda;
    };
    static_cast<void>(reader.stream(ranges, staging.slots(), consume));
    CUDA_CHECK(cudaStreamSynchronize(stream));
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (helper != nullptr) { helpers->finish_upload(); }
#endif

    std::vector<std::int64_t> words(records, 0);
    std::vector<std::uint32_t> local(static_cast<std::size_t>(kLayers) * kLocalStrideWords, 0);
    for (std::size_t record = 0; record < records; ++record) {
        if (record < kRecords && plan_.tiers[record] == ExpertTier::Helper) { continue; }
        words[record] =
            static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(address[record]));
        if (record >= kRecords) { continue; }
        const std::size_t layer = record / kExperts, expert = record % kExperts;
        local[layer * kLocalStrideWords + expert / 32] |= 1U << (expert % 32);
    }
    addresses_ = DeviceBuffer(records * sizeof(std::int64_t));
    addresses_.copy_from_host(words.data(), records * sizeof(std::int64_t));
    if (dspark) {
        auto& tables = dspark_tables_.emplace();
        for (std::int32_t stage = 0; stage < kDsparkStages; ++stage) {
            tables.at(static_cast<std::size_t>(stage)) = ops::IqExpertTable{
                .records = Tensor(static_cast<std::int64_t*>(addresses_.p) +
                                      static_cast<std::ptrdiff_t>(kRecords) +
                                      static_cast<std::ptrdiff_t>(stage) * kDsparkExperts,
                                  DType::I64, {kDsparkExperts}),
                .codecs  = kDsparkCodecs,
                .routing = ops::IqExpertRouting::Dspark,
            };
        }
    }
    local_experts_ = DeviceBuffer(local.size() * sizeof(std::uint32_t));
    local_experts_.copy_from_host(local.data(), local.size() * sizeof(std::uint32_t));
    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        tables_.at(static_cast<std::size_t>(layer)) = ops::IqExpertTable{
            .records = Tensor(static_cast<std::int64_t*>(addresses_.p) +
                                  static_cast<std::ptrdiff_t>(layer) * kExperts,
                              DType::I64, {kExperts}),
            .codecs  = expert_codecs(layer),
        };
    }
    if (!adaptive) { return; }

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    // The durable residency: P slots at the device records' addresses, H slots at the bank's,
    // RAM slots at the tail records' (the mapped address is the pinned host address, which the
    // table already stores) and the slack's, all by class.
    const auto bytes_of_class = class_bytes();
    eo::ExpertDirectory::Pools pools;
    for (auto& location : pools) { location.resize(kExpertClassPairs.size()); }
    const std::vector<std::uint64_t> bank =
        helper != nullptr ? helper->bank_addresses() : std::vector<std::uint64_t>();
    std::vector<eo::ExpertRecordClass> classes(kRecords);
    for (std::size_t record = 0; record < kRecords; ++record) {
        const eo::ExpertRecordClass c =
            expert_record_class(static_cast<std::int32_t>(record / kExperts));
        classes[record]          = c;
        const auto code          = static_cast<std::int32_t>(record);
        const auto table_address = reinterpret_cast<std::uint64_t>(address[record]);
        switch (plan_.tiers[record]) {
        case ExpertTier::Device:
            pools[static_cast<std::size_t>(eo::ExpertLocation::Primary)][eo::index_of(c)].push_back(
                {.address = table_address, .record = code});
            break;
        case ExpertTier::Host:
            pools[static_cast<std::size_t>(eo::ExpertLocation::Ram)][eo::index_of(c)].push_back(
                {.address = table_address, .host = address[record], .record = code});
            break;
        case ExpertTier::Helper:
            pools[static_cast<std::size_t>(eo::ExpertLocation::Helper)][eo::index_of(c)].push_back(
                {.address = bank.at(record), .record = code});
            break;
        }
        checksums_.push_back(part_checksums[2 * record] + part_checksums[2 * record + 1]);
    }
    auto* slack = static_cast<std::byte*>(slack_->data());
    for (std::size_t c = 0; c < bytes_of_class.size(); ++c) {
        for (std::int32_t slot = 0; slot < kExpertRamSlackSlots; ++slot) {
            pools[static_cast<std::size_t>(eo::ExpertLocation::Ram)][c].push_back(
                {.address = reinterpret_cast<std::uint64_t>(slack), .host = slack});
            slack += bytes_of_class[c];
        }
    }
    directory_.emplace(classes, bytes_of_class, std::move(pools));
    table_shadow_.assign(words.begin(), words.begin() + static_cast<std::ptrdiff_t>(kRecords));
    local_shadow_   = std::move(local);
    commit_staging_ = std::make_unique<PinnedHostBuffer>(
        kRecords * sizeof(std::int64_t) + local_shadow_.size() * sizeof(std::uint32_t));
#endif
}

ExpertPlacement::~ExpertPlacement() {
    if (retain_host_) {
        // A failed helper drain leaves DMA ownership unresolved until process exit.
        const auto* tail  = host_records_.release();
        const auto* slack = slack_.release();
        std::fprintf(stderr, "expert placement retaining %zu pinned bytes until process exit\n",
                     (tail ? tail->size() : 0) + (slack ? slack->size() : 0));
    }
}

std::uint64_t ExpertPlacement::slack_bytes() noexcept {
    std::uint64_t bytes = 0;
    for (const std::size_t record : class_bytes()) {
        bytes += static_cast<std::uint64_t>(kExpertRamSlackSlots) * record;
    }
    return bytes;
}

std::vector<std::uint64_t> ExpertPlacement::take_checksums() {
    if (!directory_ || checksums_.empty()) {
        throw std::logic_error("expert placement: checksums are handed over once, with adaptive "
                               "residency");
    }
    return std::exchange(checksums_, {});
}

std::vector<std::span<std::byte>> ExpertPlacement::ram_chunks() const {
    if (!directory_) { throw std::logic_error("expert placement: a static placement has no pool"); }
    std::vector<std::span<std::byte>> chunks;
    if (host_records_) {
        chunks.emplace_back(static_cast<std::byte*>(host_records_->data()), host_records_->size());
    }
    chunks.emplace_back(static_cast<std::byte*>(slack_->data()), slack_->size());
    return chunks;
}

void ExpertPlacement::commit_moves(std::span<const eo::ExpertCommit> moves, cudaStream_t stream) {
    if (!directory_ || moves.empty() || moves.size() > kMaxCommits) {
        throw std::invalid_argument("expert placement: a commit needs adaptive residency and 1 "
                                    "to 64 moves");
    }
    // A helper record's table entry is 0 and its local bit clear; every other record's entry is
    // its slot's address (device or mapped host) and its bit set.
    const auto entry = [](eo::ExpertLocation location, std::uint64_t address) {
        return location == eo::ExpertLocation::Helper ? std::int64_t{0}
                                                      : static_cast<std::int64_t>(address);
    };
    for (const eo::ExpertCommit& move : moves) {
        if (move.code < 0 || static_cast<std::size_t>(move.code) >= kRecords ||
            table_shadow_[static_cast<std::size_t>(move.code)] !=
                entry(move.from.location, move.from_address)) {
            throw eo::ExpertMoveError("expert placement: record " + std::to_string(move.code) +
                                      " does not hold the table entry its move left");
        }
    }
    for (const eo::ExpertCommit& move : moves) {
        const auto code         = static_cast<std::size_t>(move.code);
        table_shadow_[code]     = entry(move.to.location, move.to_address);
        const std::size_t layer = code / kExperts, expert = code % kExperts;
        std::uint32_t& word     = local_shadow_[layer * kLocalStrideWords + expert / 32];
        const std::uint32_t bit = 1U << (expert % 32);
        word = move.to.location == eo::ExpertLocation::Helper ? word & ~bit : word | bit;
    }
    auto* staging             = static_cast<std::byte*>(commit_staging_->data());
    const std::size_t table   = table_shadow_.size() * sizeof(std::int64_t);
    const std::size_t bitsets = local_shadow_.size() * sizeof(std::uint32_t);
    std::memcpy(staging, table_shadow_.data(), table);
    std::memcpy(staging + table, local_shadow_.data(), bitsets);
    // The staging is rewritten only by the next commit, after this synchronization.
    CUDA_CHECK(cudaMemcpyAsync(addresses_.p, staging, table, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(local_experts_.p, staging + table, bitsets, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void ExpertPlacement::verify_tables(cudaStream_t stream) const {
    if (!directory_) { throw std::logic_error("expert placement: a static placement"); }
    std::vector<std::int64_t> table(kRecords);
    std::vector<std::uint32_t> local(local_shadow_.size());
    CUDA_CHECK(cudaMemcpyAsync(table.data(), addresses_.p, table.size() * sizeof(std::int64_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(local.data(), local_experts_.p, local.size() * sizeof(std::uint32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::uint32_t> want(local.size(), 0);
    for (std::int32_t code = 0; code < directory_->records(); ++code) {
        const eo::ExpertSlotId id = directory_->slot_of(code);
        const bool helper         = id.location == eo::ExpertLocation::Helper;
        const auto at             = static_cast<std::size_t>(code);
        if (table[at] != (helper ? 0 : static_cast<std::int64_t>(directory_->slot(id).address))) {
            throw eo::ExpertMoveError("expert placement: record " + std::to_string(code) +
                                      " has a table entry other than the directory's");
        }
        if (!helper) {
            want[(at / kExperts) * kLocalStrideWords + (at % kExperts) / 32] |=
                1U << ((at % kExperts) % 32);
        }
    }
    if (local != want) {
        throw eo::ExpertMoveError("expert placement: a local bitset differs from the directory");
    }
}

const ops::IqExpertTable& ExpertPlacement::dspark_table(std::int32_t stage) const {
    if (!dspark_tables_) {
        throw std::logic_error("expert placement: the artifact has no DSpark companion");
    }
    return dspark_tables_->at(static_cast<std::size_t>(stage));
}

std::uint64_t ExpertPlacement::dspark_bytes(const ExpertRecordFiles& files) noexcept {
    return files.dspark ? kDsparkRecords * kDsparkRecordBytes : 0;
}

Tensor ExpertPlacement::local_experts(std::int32_t layer) const {
    if (layer < 0 || layer >= kLayers) {
        throw std::invalid_argument("expert placement: layer outside the model");
    }
    return Tensor(static_cast<std::uint32_t*>(local_experts_.p) +
                      static_cast<std::ptrdiff_t>(layer) * kLocalStrideWords,
                  DType::I32, {ops::kIqExpertMaskWords});
}

} // namespace ninfer::targets::deepseek_v4_1_flash
