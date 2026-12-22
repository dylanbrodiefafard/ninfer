#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"

#include "targets/deepseek_v4_1_flash/impl/runtime/flex_mirrors.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/state.h"

#include "artifact/materializer.h"
#include "artifact/reader.h"
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
#    include "runtime/expert_offload/expert_helper_placement.h"
#    include "targets/deepseek_v4_1_flash/impl/runtime/decode_round_timing.h"

#    include <iostream>
#    include <sstream>
#endif


#include <algorithm>
#include <limits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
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
constexpr auto kMaskStrideWords = ExpertOwnership::kMaskStrideWords;
static_assert(kMaskStrideWords >= ops::kIqExpertMaskWords && kMaskStrideWords * 4 % 16 == 0);

std::optional<std::size_t> helper_bank(ExpertTier tier) noexcept {
    if (tier == ExpertTier::Helper) { return 0; }
    if (tier == ExpertTier::ColdHelper) { return 1; }
    return std::nullopt;
}

constexpr std::size_t eligibility_word(std::size_t record, std::size_t plane) noexcept {
    return ((record / kExperts) * ops::kIqPairEligibilityPlanes + plane) * kMaskStrideWords +
           (record % kExperts) / 32;
}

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
constexpr auto kNativeRecordBytes = kDsparkRecordBytes;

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
        if (kExpertClassPairs[c] == pair) { return static_cast<eo::ExpertRecordClass>(c); }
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
    std::vector<double> column_probability;
};

using LayerWidths          = std::array<std::size_t, kLayers>;
constexpr auto kCoreWidths = [] {
    LayerWidths widths{};
    widths.fill(kExperts);
    return widths;
}();

HitModel hit_model(std::span<const std::uint64_t> counts,
                   const std::array<HelperPlacementModel::Round, kRounds>& rounds,
                   const LayerWidths& widths = kCoreWidths) {
    HitModel m;
    m.hits.resize(counts.size());
    m.weighted.assign(counts.size(), 0.0);
    m.column_probability.resize(counts.size());
    std::size_t first = 0;
    for (const auto width : widths) {
        double total = 0.0;
        for (const auto count : counts.subspan(first, width)) {
            total += static_cast<double>(count);
        }
        for (std::size_t e = 0; e < width; ++e) {
            // A layer without counts routes uniformly.
            const double q =
                total > 0.0
                    ? std::min(1.0, kRoutes * static_cast<double>(counts[first + e]) / total)
                    : static_cast<double>(kRoutes) / static_cast<double>(width);
            m.column_probability[first + e] = q;
            for (std::size_t r = 0; r < kRounds; ++r) {
                const double h       = 1.0 - std::pow(1.0 - q, rounds[r].columns);
                m.hits[first + e][r] = h;
                m.weighted[first + e] += rounds[r].weight * h;
            }
        }
        first += width;
    }
    return m;
}

constexpr auto kColumnLinkBytes = static_cast<double>(kIqHelperColumnWireBytes);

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
    const HitModel hits = hit_model(counts, model.rounds);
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
    if (counts.size() != kRecords || plan.tiers.size() != kRecords || plan.cold_helper_bytes != 0) {
        throw std::invalid_argument(
            "one-helper placement model: expected [40 * 192] records without a cold bank");
    }
    const HitModel hits = hit_model(counts, model.rounds);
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

namespace {

void validate_pair_model(const PairExpertPlacementModel& model) {
    const auto positive    = [](double value) { return std::isfinite(value) && value > 0.0; };
    const auto nonnegative = [](double value) { return std::isfinite(value) && value >= 0.0; };
    if (!positive(model.primary_read_bytes_per_second) ||
        !positive(model.primary_link_bytes_per_second) ||
        !nonnegative(model.shared_expert_seconds) ||
        !nonnegative(model.prefill_columns_per_decode_round)) {
        throw std::invalid_argument("expert pair placement: invalid primary or prefill model");
    }
    for (const auto& helper : {model.hot, model.cold}) {
        if (!positive(helper.read_bytes_per_second) || !positive(helper.link_bytes_per_second) ||
            !nonnegative(helper.exchange_seconds)) {
            throw std::invalid_argument("expert pair placement: invalid helper model");
        }
    }
    if (!std::ranges::all_of(model.mixed_projection_launch_seconds, nonnegative) ||
        !std::ranges::all_of(model.mixed_helper_epilogue_launch_seconds, nonnegative)) {
        throw std::invalid_argument("expert pair placement: invalid mixed launch cost");
    }
    for (const auto& round : model.rounds) {
        if (round.columns <= 0 || !positive(round.weight)) {
            throw std::invalid_argument("expert pair placement: invalid round model");
        }
    }
}

// Eligible records by codec of each projection, on one GPU and layer.
struct ProjectionCounts {
    ops::IqCodecCounts gate_up{}, down{};
    std::int32_t native = 0; // records with both planes MXFP4

    void add(ops::IqExpertCodecPair pair, std::int32_t delta) {
        gate_up.at(static_cast<std::size_t>(pair.gate_up)) += delta;
        down.at(static_cast<std::size_t>(pair.down)) += delta;
        if (pair.gate_up == ops::IqExpertCodec::Mxfp4 && pair.down == ops::IqExpertCodec::Mxfp4) {
            native += delta;
        }
    }

    void add(const ProjectionCounts& other, std::int32_t sign) {
        for (std::size_t c = 0; c < gate_up.size(); ++c) {
            gate_up[c] += sign * other.gate_up[c];
            down[c] += sign * other.down[c];
        }
        native += sign * other.native;
    }

    [[nodiscard]] static int open(const ops::IqCodecCounts& counts) {
        return static_cast<int>(std::ranges::count_if(counts, [](auto n) { return n > 0; }));
    }

    // Whether GPU `side` (0 Primary) needs the mixed schedule. A homogeneous call launches one
    // codec pair without MXFP4 and, on the primary, whole MXFP4 records in a separate pass; a
    // helper has no such pass, so its records must share one pair of any codecs.
    [[nodiscard]] bool heterogeneous(std::size_t side) const {
        constexpr auto mxfp4 = static_cast<std::size_t>(ops::IqExpertCodec::Mxfp4);
        if (side != 0) { return open(gate_up) > 1 || open(down) > 1; }
        const bool split_mxfp4 = gate_up[mxfp4] != native || down[mxfp4] != native;
        const int overlay      = native > 0 ? 1 : 0;
        return split_mxfp4 || open(gate_up) - overlay > 1 || open(down) - overlay > 1;
    }

    // Projection kernels the schedule launches per call.
    [[nodiscard]] int projections(std::size_t side) const {
        if (heterogeneous(side)) { return open(gate_up) + open(down); }
        return side == 0 && native > 0 ? 4 : 2;
    }
};

enum class LaunchPhase { DecodeVerify, Prefill };

double mixed_launch_seconds(const PairExpertPlacementModel& model, std::size_t side,
                            const ProjectionCounts& codecs,
                            LaunchPhase phase = LaunchPhase::DecodeVerify) {
    // Decode and verify run fixed projection grids even on Skip.
    const bool heterogeneous = codecs.heterogeneous(side);
    const int projections    = codecs.projections(side);
    double seconds = static_cast<double>(projections) * model.mixed_projection_launch_seconds[side];
    if (heterogeneous && side != 0) {
        const int epilogue_launches = phase == LaunchPhase::Prefill ? 1 : 2;
        seconds += epilogue_launches * model.mixed_helper_epilogue_launch_seconds[side - 1];
    }
    return seconds;
}

// Layer-local totals, also used as prefixes in global rank order. Certain hits are
// separate so a range's log probability never subtracts infinities.
struct BankPrefix {
    void add(const std::array<double, kRounds>& hits, double column_probability) {
        for (std::size_t r = 0; r < kRounds; ++r) { reads[r] += hits[r]; }
        if (column_probability >= 1.0) {
            ++certain;
        } else {
            log_miss += std::log1p(-column_probability);
        }
    }

    std::array<double, kRounds> reads{};
    double log_miss      = 0.0;
    std::int32_t certain = 0;
};

// Seconds per encoded byte of a codec's planes over those of IQ2_XS, on the 5090 and on an R9700.
// The model's read rates are IQ2_XS's.
struct CodecService {
    double primary = 0.0;
    double helper  = 0.0;
};

// In IqExpertCodec order. The 5090 values are the mean at 1 and 4 tokens (2026-12-22): IQ1_M 1.02
// and 1.01, IQ2_XXS 1.08 and 1.09, MXFP4 0.81 and 0.79, VQ4B6 1.08 and 1.10, VQ4B7 1.03 and 1.02.
// MXB3's is from its time per expert at one token (11.6 us, IQ2_XS 9.5). At eight tokens the values
// differ by less than a tenth.
//
// The R9700 values are the mean at 4 and 12 tokens of routed calls with 40 owned experts per layer
// (2026-12-21, VQ4B7 2026-12-22): IQ1_M 1.02 and 1.00, IQ2_XXS 1.01 and 1.08, MXFP4 0.80 and 0.81,
// MXB3 0.83 and 0.83, VQ4B6 0.89 and 0.94, VQ4B7 0.91 and 0.92. One value serves both planes, so a
// lone MXFP4 down plane, 0.74 alone, is charged about 8% too much.
constexpr std::array<CodecService, ops::kIqExpertCodecCount> kCodecService{{
    {1.02, 1.01}, // IQ1_M
    {1.09, 1.05}, // IQ2_XXS
    {1.0, 1.0},   // IQ2_XS
    {0.80, 0.80}, // MXFP4
    {0.86, 0.83}, // MXB3
    {1.09, 0.92}, // VQ4B6
    {1.03, 0.91}, // VQ4B7
}};
// A codec without values here would be free.
static_assert(std::ranges::all_of(kCodecService, [](const CodecService& service) {
    return service.primary > 0.0 && service.helper > 0.0;
}));

// The bytes `side` (0 Primary, 1 Hot, 2 Cold) would read at its rate in the time it serves one
// record: the encoded planes, each scaled by its codec's service factor on that GPU.
double service_bytes(ops::IqExpertCodecPair pair, std::size_t side) {
    const auto factor = [side](ops::IqExpertCodec codec) {
        const auto& service = kCodecService.at(static_cast<std::size_t>(codec));
        return side == 0 ? service.primary : service.helper;
    };
    return static_cast<double>(ops::iq_gate_up_plane_bytes(pair.gate_up)) * factor(pair.gate_up) +
           static_cast<double>(ops::iq_down_plane_bytes(pair.down)) * factor(pair.down);
}

// The summed cost of a set of records in one layer. `service` holds service_bytes on the primary
// and on a helper, `reads` their expected value per round.
struct MixedService {
    std::array<double, 2> service{};
    std::array<std::array<double, kRounds>, 2> reads{};
    BankPrefix coverage;
    std::int64_t bytes = 0;
    ProjectionCounts codecs;

    void add(const MixedService& other, std::int32_t sign) {
        bytes += sign * other.bytes;
        coverage.log_miss += sign * other.coverage.log_miss;
        coverage.certain += sign * other.coverage.certain;
        for (std::size_t gpu = 0; gpu < service.size(); ++gpu) {
            service[gpu] += sign * other.service[gpu];
            for (std::size_t r = 0; r < kRounds; ++r) {
                reads[gpu][r] += sign * other.reads[gpu][r];
            }
        }
        codecs.add(other.codecs, sign);
    }

    [[nodiscard]] double service_on(std::size_t side) const { return service[side == 0 ? 0 : 1]; }

    [[nodiscard]] const std::array<double, kRounds>& reads_on(std::size_t side) const {
        return reads[side == 0 ? 0 : 1];
    }
};

MixedService mixed_service(const ExpertRecordFile& file, const HitModel& hits, std::size_t row) {
    MixedService service;
    service.bytes = static_cast<std::int64_t>(file.gate_up.bytes + file.down.bytes);
    service.codecs.add(file.codecs, 1);
    const auto q = hits.column_probability[row];
    if (q >= 1.0) {
        service.coverage.certain = 1;
    } else {
        service.coverage.log_miss = std::log1p(-q);
    }
    for (std::size_t gpu = 0; gpu < service.service.size(); ++gpu) {
        service.service[gpu] = service_bytes(file.codecs, gpu);
        for (std::size_t r = 0; r < kRounds; ++r) {
            service.reads[gpu][r] = service.service[gpu] * hits.hits[row][r];
        }
    }
    return service;
}

struct RankedLayer {
    std::uint64_t record_bytes = 0;
    std::vector<BankPrefix> prefixes;
    std::vector<MixedService> mixed_prefixes;
    MixedService primary_pinned;

    [[nodiscard]] std::uint64_t bytes_between(std::int32_t a, std::int32_t b) const {
        if (mixed_prefixes.empty()) { return record_bytes * static_cast<std::uint64_t>(b - a); }
        return static_cast<std::uint64_t>(mixed_prefixes[b].bytes - mixed_prefixes[a].bytes);
    }
};

using LayerCuts = std::array<std::int32_t, kLayers>;

// The seconds a read of the record saves on the primary instead of a helper, per byte it takes
// there. Codecs with equal service factors save the same.
double primary_saving_per_byte(const MixedService& record, const PairExpertPlacementModel& model) {
    const auto bytes = static_cast<double>(record.bytes);
    const double helper_seconds_per_byte =
        0.5 * (1.0 / model.hot.read_bytes_per_second + 1.0 / model.cold.read_bytes_per_second);
    return record.service_on(1) / bytes * helper_seconds_per_byte -
           record.service_on(0) / bytes / model.primary_read_bytes_per_second;
}

struct RankedExperts {
    // Orders records by the time each primary byte saves: expected hits, scaled for typed records
    // by their codecs' saving per read byte.
    RankedExperts(const HitModel& hits, const LayerWidths& widths,
                  std::span<const MixedService> rows, std::span<const MixedService> pinned,
                  const PairExpertPlacementModel& model)
        : order(hits.weighted.size()), bytes(order.size() + 1), before(order.size() + 1),
          layers(kLayers), layer_of(order.size()), mixed(rows) {
        std::iota(order.begin(), order.end(), std::size_t{0});
        auto value = hits.weighted;
        for (std::size_t row = 0; row < mixed.size(); ++row) {
            value[row] *= primary_saving_per_byte(mixed[row], model);
        }
        std::ranges::stable_sort(order,
                                 [&](std::size_t a, std::size_t b) { return value[a] > value[b]; });
        std::size_t first = 0;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            layers[i].record_bytes = record_bytes(static_cast<std::int32_t>(i));
            layers[i].prefixes.resize(widths[i] + 1);
            if (!mixed.empty()) {
                layers[i].mixed_prefixes.resize(widths[i] + 1);
                layers[i].primary_pinned = pinned[i];
            }
            std::ranges::fill(std::span{layer_of}.subspan(first, widths[i]), i);
            first += widths[i];
        }
        for (std::size_t i = 0; i < order.size(); ++i) {
            const std::size_t record = order[i];
            const std::size_t layer  = layer_of[record];
            before[i + 1]            = before[i];
            const auto previous      = static_cast<std::size_t>(before[i + 1][layer]++);
            const auto& ranked       = layers[layer];
            bytes[i + 1]             = bytes[i] + bytes_of(record);
            if (!mixed.empty()) {
                auto prefix = ranked.mixed_prefixes[previous];
                prefix.add(mixed[record], 1);
                layers[layer].mixed_prefixes[previous + 1] = prefix;
            }
            BankPrefix next = ranked.prefixes[previous];
            next.add(hits.hits[record], hits.column_probability[record]);
            layers[layer].prefixes[previous + 1] = next;
        }
    }

    std::vector<std::size_t> order;
    std::vector<std::uint64_t> bytes;
    std::vector<LayerCuts> before;
    std::vector<RankedLayer> layers;
    std::vector<std::size_t> layer_of;
    std::span<const MixedService> mixed;

    [[nodiscard]] std::uint64_t bytes_of(std::size_t record) const {
        return mixed.empty() ? layers[layer_of[record]].record_bytes
                             : static_cast<std::uint64_t>(mixed[record].bytes);
    }
};

struct BankCoverage {
    BankCoverage(const BankPrefix& start, const BankPrefix& end)
        : log_miss(end.log_miss - start.log_miss), certain(end.certain != start.certain) {}

    [[nodiscard]] double reaches(double columns) const {
        return certain ? 1.0 : -std::expm1(columns * log_miss);
    }

    double log_miss;
    bool certain;
};

struct PairTime {
    double decode  = 0.0;
    double prefill = 0.0; // per prefill column

    PairTime& operator+=(PairTime other) noexcept {
        decode += other.decode;
        prefill += other.prefill;
        return *this;
    }

    PairTime& operator-=(PairTime other) noexcept {
        decode -= other.decode;
        prefill -= other.prefill;
        return *this;
    }

    [[nodiscard]] double score(double prefill_weight) const noexcept {
        return decode + prefill_weight * prefill;
    }
};

PairTime sum_layer_costs(std::span<const PairTime> layers) {
    PairTime total;
    for (const auto layer : layers) { total += layer; }
    return total;
}

// The next layer depends on both helper responses. The additive cost of a partition is the
// sum of the per-layer critical paths, so changing one boundary record changes just one term.
class PairCost {
public:
    explicit PairCost(const PairExpertPlacementModel& model)
        : model_(model), rounds_(model.rounds),
          shared_seconds_(model.shared_expert_seconds / kLayers),
          read_seconds_per_byte_{1.0 / model.primary_read_bytes_per_second,
                                 1.0 / model.hot.read_bytes_per_second,
                                 1.0 / model.cold.read_bytes_per_second},
          wire_seconds_per_column_{kColumnLinkBytes / model.primary_link_bytes_per_second,
                                   kColumnLinkBytes / model.hot.link_bytes_per_second,
                                   kColumnLinkBytes / model.cold.link_bytes_per_second},
          exchange_seconds_{model.hot.exchange_seconds, model.cold.exchange_seconds} {}

    [[nodiscard]] PairTime layer_seconds(const RankedLayer& layer, std::int32_t first_remote,
                                         std::int32_t first_cold, std::int32_t end_remote) const {
        if (!layer.mixed_prefixes.empty()) {
            const auto& prefix = layer.mixed_prefixes;
            const auto& a      = prefix[first_remote];
            const auto& b      = prefix[first_cold];
            const auto& c      = prefix[end_remote];
            std::array banks{prefix.back(), b, c};
            banks[0].add(a, 1);
            banks[0].add(c, -1);
            banks[0].add(layer.primary_pinned, 1);
            banks[1].add(a, -1);
            banks[2].add(b, -1);
            return mixed_layer_seconds(banks);
        }
        const auto& a      = layer.prefixes[static_cast<std::size_t>(first_remote)];
        const auto& b      = layer.prefixes[static_cast<std::size_t>(first_cold)];
        const auto& c      = layer.prefixes[static_cast<std::size_t>(end_remote)];
        const double bytes = static_cast<double>(layer.record_bytes);
        const BankCoverage hot(a, b), cold(b, c);
        const double hot_per_column  = hot.reaches(1.0);
        const double cold_per_column = cold.reaches(1.0);
        PairTime time{
            .prefill = prefill_seconds(bytes, static_cast<std::int32_t>(layer.prefixes.size() - 1),
                                       first_cold - first_remote, end_remote - first_cold)};
        for (std::size_t r = 0; r < kRounds; ++r) {
            const double columns = rounds_[r].columns;
            const double primary =
                shared_seconds_ +
                bytes * (a.reads[r] + (layer.prefixes.back().reads[r] - c.reads[r])) *
                    read_seconds_per_byte_[0] +
                columns * (hot_per_column + cold_per_column) * wire_seconds_per_column_[0];
            const double hot_seconds =
                helper_seconds(1, bytes * (b.reads[r] - a.reads[r]), hot, hot_per_column, columns);
            const double cold_seconds = helper_seconds(2, bytes * (c.reads[r] - b.reads[r]), cold,
                                                       cold_per_column, columns);
            time.decode += rounds_[r].weight * std::max({primary, hot_seconds, cold_seconds});
        }
        return time;
    }

    // The decode-share-weighted busy time of helper `side` (1 Hot, 2 Cold) in one layer whose
    // `owned` records it holds.
    [[nodiscard]] double bank_seconds(std::size_t side, std::uint64_t record_bytes,
                                      const BankPrefix& owned) const {
        const BankCoverage coverage({}, owned);
        const double per_column = coverage.reaches(1.0);
        double seconds          = 0.0;
        for (std::size_t r = 0; r < kRounds; ++r) {
            seconds += rounds_[r].weight *
                       helper_seconds(side, static_cast<double>(record_bytes) * owned.reads[r],
                                      coverage, per_column, rounds_[r].columns);
        }
        return seconds;
    }

    // As above for records of different codec pairs, each at its own planes' service, plus the
    // side's fixed launches.
    [[nodiscard]] double bank_seconds(std::size_t side, const MixedService& owned) const {
        const double fixed = mixed_launch_seconds(model_, side, owned.codecs);
        const BankCoverage coverage({}, owned.coverage);
        const double per_column = coverage.reaches(1.0);
        double seconds          = 0.0;
        for (std::size_t r = 0; r < kRounds; ++r) {
            seconds +=
                rounds_[r].weight * (fixed + helper_seconds(side, owned.reads_on(side)[r], coverage,
                                                            per_column, rounds_[r].columns));
        }
        return seconds;
    }

    [[nodiscard]] PairTime mixed_layer_seconds(const std::array<MixedService, 3>& banks) const {
        const BankPrefix empty;
        const BankCoverage hot(empty, banks[1].coverage), cold(empty, banks[2].coverage);
        const auto hot_per_column  = hot.reaches(1.0);
        const auto cold_per_column = cold.reaches(1.0);
        std::array<double, 3> fixed{}, prefill{};
        const std::array present{false, banks[1].bytes > 0, banks[2].bytes > 0};
        for (std::size_t side = 0; side < banks.size(); ++side) {
            fixed[side] = mixed_launch_seconds(model_, side, banks[side].codecs);
            const auto prefill_launch =
                side == 0 || present[side]
                    ? mixed_launch_seconds(model_, side, banks[side].codecs, LaunchPhase::Prefill)
                    : 0.0;
            prefill[side] =
                (banks[side].service_on(side) * read_seconds_per_byte_[side] + prefill_launch) /
                kMaxForwardTokens;
        }
        prefill[0] += (static_cast<int>(present[1]) + static_cast<int>(present[2])) *
                      wire_seconds_per_column_[0];
        for (std::size_t side = 1; side < banks.size(); ++side) {
            if (present[side]) { prefill[side] += wire_seconds_per_column_[side]; }
        }
        PairTime time{.prefill = std::ranges::max(prefill)};
        for (std::size_t r = 0; r < kRounds; ++r) {
            const double columns = rounds_[r].columns;
            const double primary =
                shared_seconds_ + fixed[0] + banks[0].reads_on(0)[r] * read_seconds_per_byte_[0] +
                columns * (hot_per_column + cold_per_column) * wire_seconds_per_column_[0];
            const double hot_seconds =
                fixed[1] + helper_seconds(1, banks[1].reads_on(1)[r], hot, hot_per_column, columns);
            const double cold_seconds = fixed[2] + helper_seconds(2, banks[2].reads_on(2)[r], cold,
                                                                  cold_per_column, columns);
            time.decode += rounds_[r].weight * std::max({primary, hot_seconds, cold_seconds});
        }
        return time;
    }

private:
    [[nodiscard]] double helper_seconds(std::size_t side, double read_bytes,
                                        const BankCoverage& coverage, double per_column,
                                        double columns) const {
        return read_bytes * read_seconds_per_byte_[side] +
               coverage.reaches(columns) * exchange_seconds_[side - 1] +
               columns * per_column * wire_seconds_per_column_[side];
    }

    [[nodiscard]] double prefill_seconds(double bytes, std::int32_t width, std::int32_t hot,
                                         std::int32_t cold) const {
        // Current DMA sends full-width packets on participating layers. Model one read of the
        // bank per sub-chunk; divide by the column count before comparing with decode seconds.
        const double per_column = bytes / kMaxForwardTokens;
        const double primary    = (width - hot - cold) * per_column * read_seconds_per_byte_[0] +
                                  (static_cast<int>(hot != 0) + static_cast<int>(cold != 0)) *
                                      wire_seconds_per_column_[0];
        return std::max({primary,
                         hot * per_column * read_seconds_per_byte_[1] +
                             (hot != 0 ? wire_seconds_per_column_[1] : 0.0),
                         cold * per_column * read_seconds_per_byte_[2] +
                             (cold != 0 ? wire_seconds_per_column_[2] : 0.0)});
    }

    const PairExpertPlacementModel& model_;
    std::array<HelperPlacementModel::Round, kRounds> rounds_;
    double shared_seconds_;
    std::array<double, 3> read_seconds_per_byte_;
    std::array<double, 3> wire_seconds_per_column_;
    std::array<double, 2> exchange_seconds_;
};

struct RankedPairCut {
    std::size_t first_remote, first_cold, end_remote;
    PairTime time;
};

RankedPairCut best_ranked_pair(const RankedExperts& inventory, const PairCost& cost,
                               const std::array<std::uint64_t, 3>& budgets, double prefill_weight) {
    const auto& bytes                                    = inventory.bytes;
    const auto [primary_budget, hot_budget, cold_budget] = budgets;
    const std::uint64_t total                            = bytes.back();
    std::optional<RankedPairCut> best;
    std::size_t c = 0;
    for (std::size_t a = 0; a + 2 <= inventory.order.size() && bytes[a] <= primary_budget; ++a) {
        // P = [0, a) union [c, N), with c advancing monotonically as its prefix grows.
        c = std::max(c, a + 2);
        while (total - bytes[c] > primary_budget - bytes[a]) { ++c; }
        const std::uint64_t remote_bytes = bytes[c] - bytes[a];
        // H = [a, b), C = [b, c). Bound the scan using exact encoded byte counts, not record
        // counts.
        const auto cuts = std::span(bytes).subspan(a + 1, c - a - 1);
        const auto first =
            std::ranges::lower_bound(cuts, bytes[c] - std::min(cold_budget, remote_bytes));
        const auto last =
            std::ranges::upper_bound(cuts, bytes[a] + std::min(hot_budget, remote_bytes));
        if (first >= last) { continue; }
        const auto b0            = a + 1 + static_cast<std::size_t>(first - cuts.begin());
        const auto end           = a + 1 + static_cast<std::size_t>(last - cuts.begin());
        const auto layer_seconds = [&](std::size_t layer, std::size_t b) {
            return cost.layer_seconds(inventory.layers[layer], inventory.before[a][layer],
                                      inventory.before[b][layer], inventory.before[c][layer]);
        };
        std::array<PairTime, kLayers> layer_costs{};
        for (std::size_t layer = 0; layer < layer_costs.size(); ++layer) {
            layer_costs[layer] = layer_seconds(layer, b0);
        }
        PairTime time = sum_layer_costs(layer_costs);
        for (std::size_t b = b0; b < end; ++b) {
            if (b > b0) {
                const auto layer = inventory.layer_of[inventory.order[b - 1]];
                time -= layer_costs[layer];
                layer_costs[layer] = layer_seconds(layer, b);
                time += layer_costs[layer];
            }
            // Re-sum possible winners in layer order so scan-update rounding cannot break ties.
            constexpr double scan_roundoff_seconds = 1e-13;
            if (!best || time.score(prefill_weight) <=
                             best->time.score(prefill_weight) + scan_roundoff_seconds) {
                time = sum_layer_costs(layer_costs);
                if (!best || time.score(prefill_weight) <= best->time.score(prefill_weight)) {
                    best = {a, b, c, time};
                }
            }
        }
    }
    if (!best) {
        throw std::invalid_argument("expert pair placement: no full-coverage ranked split with "
                                    "two nonempty banks for primary/hot/cold budgets " +
                                    std::to_string(primary_budget) + "/" +
                                    std::to_string(hot_budget) + "/" + std::to_string(cold_budget) +
                                    " bytes");
    }
    return *best;
}

// Starting with every remote record on hot lets cold enter whole suffixes, even when a single
// record would not repay the first exchange on a layer. Each step takes the best marginal
// seconds/byte among suffix extensions. A feasible global cut protects tight packed budgets.
LayerCuts greedy_cold_pair(const RankedExperts& inventory, const PairCost& cost, RankedPairCut band,
                           const std::array<std::uint64_t, 3>& budgets, double prefill_weight) {
    const auto& a = inventory.before[band.first_remote];
    const auto& c = inventory.before[band.end_remote];
    std::array<std::vector<PairTime>, kLayers> seconds;
    for (std::size_t layer = 0; layer < seconds.size(); ++layer) {
        seconds[layer].resize(static_cast<std::size_t>(c[layer] - a[layer]) + 1);
        for (std::int32_t n = 0; n <= c[layer] - a[layer]; ++n) {
            seconds[layer][static_cast<std::size_t>(n)] =
                cost.layer_seconds(inventory.layers[layer], a[layer], c[layer] - n, c[layer]);
        }
    }
    const auto remote = inventory.bytes[band.end_remote] - inventory.bytes[band.first_remote];
    std::uint64_t cold_bytes = 0;
    LayerCuts cold_counts{};

    struct Step {
        std::size_t layer;
        std::int32_t count;
        std::uint64_t bytes;
        double seconds_per_byte;
    };

    while (cold_bytes < budgets[2]) {
        const auto remaining = std::min(budgets[2] - cold_bytes, remote - cold_bytes - 1);
        std::optional<Step> best;
        for (std::size_t layer = 0; layer < seconds.size(); ++layer) {
            const auto current = cold_counts[layer];
            const double baseline =
                seconds[layer][static_cast<std::size_t>(current)].score(prefill_weight);
            for (auto n = current + 1; n <= c[layer] - a[layer]; ++n) {
                const auto bytes =
                    inventory.layers[layer].bytes_between(c[layer] - n, c[layer] - current);
                if (bytes > remaining) { break; }
                const double slope =
                    (seconds[layer][static_cast<std::size_t>(n)].score(prefill_weight) - baseline) /
                    static_cast<double>(bytes);
                if (!best || slope < best->seconds_per_byte) { best = {layer, n, bytes, slope}; }
            }
        }
        if (!best || (cold_bytes > 0 && remote - cold_bytes <= budgets[1] &&
                      best->seconds_per_byte >= 0.0)) {
            break;
        }
        cold_counts[best->layer] = best->count;
        cold_bytes += best->bytes;
    }
    if (cold_bytes > 0 && remote - cold_bytes <= budgets[1]) {
        PairTime time;
        for (std::size_t layer = 0; layer < seconds.size(); ++layer) {
            time += seconds[layer][static_cast<std::size_t>(cold_counts[layer])];
        }
        // Marginal lookup counts overstate some correlated route gains. Require a clear
        // decode margin before displacing the band even if prefill also improves.
        constexpr double min_decode_gain = 0.06;
        if (time.decode <= (1.0 - min_decode_gain) * band.time.decode &&
            time.score(prefill_weight) < band.time.score(prefill_weight)) {
            LayerCuts first_cold{};
            for (std::size_t layer = 0; layer < first_cold.size(); ++layer) {
                first_cold[layer] = c[layer] - cold_counts[layer];
            }
            return first_cold;
        }
    }
    return inventory.before[band.first_cold];
}

} // namespace

namespace {

// The owners refine_mixed_owners may change: a layer-balanced split keeps the primary's records.
enum class OwnerRefinement : std::uint8_t { AllOwners, HelpersOnly };

// Improve the seed with the best byte-feasible move or exchange within each layer.
// Cross-layer exchanges do not share a launch schedule and are not part of this local pass.
void refine_mixed_owners(PairExpertPlacement& plan, const RankedExperts& inventory,
                         const LayerWidths& widths, const std::array<std::uint64_t, 3>& budgets,
                         const PairCost& cost, double prefill_weight, OwnerRefinement owners) {
    const std::size_t first_side = owners == OwnerRefinement::HelpersOnly ? 1 : 0;
    std::size_t first            = 0;
    for (std::size_t layer = 0; layer < widths.size(); ++layer) {
        const auto end = first + widths[layer];
        std::array<MixedService, 3> banks{inventory.layers[layer].primary_pinned, {}, {}};
        const auto side_of = [&](std::size_t row) {
            return static_cast<std::size_t>(plan.tiers[row]);
        };
        for (auto row = first; row < end; ++row) {
            banks[side_of(row)].add(inventory.mixed[row], 1);
        }
        double best_cost = cost.mixed_layer_seconds(banks).score(prefill_weight);

        struct Edit {
            std::size_t row, destination;
            std::optional<std::size_t> exchange;
        };

        std::optional<Edit> best;
        for (auto row = first; row < end; ++row) {
            const auto source = side_of(row);
            if (source < first_side) { continue; }
            const auto bytes    = inventory.bytes_of(row);
            const auto consider = [&](std::size_t destination,
                                      std::optional<std::size_t> exchange) {
                const auto back_bytes = exchange ? inventory.bytes_of(*exchange) : 0;
                if (bytes > budgets[destination] - plan.bytes[destination] + back_bytes ||
                    back_bytes > budgets[source] - plan.bytes[source] + bytes ||
                    (source != 0 && plan.bytes[source] == bytes && !exchange)) {
                    return;
                }
                auto candidate = banks;
                candidate[source].add(inventory.mixed[row], -1);
                candidate[destination].add(inventory.mixed[row], 1);
                if (exchange) {
                    candidate[source].add(inventory.mixed[*exchange], 1);
                    candidate[destination].add(inventory.mixed[*exchange], -1);
                }
                const auto score = cost.mixed_layer_seconds(candidate).score(prefill_weight);
                if (score + 1e-13 < best_cost) {
                    best_cost = score;
                    best      = Edit{row, destination, exchange};
                }
            };
            for (std::size_t destination = first_side; destination < banks.size(); ++destination) {
                if (source != destination) { consider(destination, std::nullopt); }
            }
            for (auto other = row + 1; other < end; ++other) {
                const auto destination = side_of(other);
                if (destination >= first_side && source != destination) {
                    consider(destination, other);
                }
            }
        }
        if (best) {
            const auto [row, destination, exchange] = *best;
            const auto source                       = side_of(row);
            const auto bytes                        = inventory.bytes_of(row);
            const auto back_bytes                   = exchange ? inventory.bytes_of(*exchange) : 0;
            plan.bytes[source]                      = plan.bytes[source] - bytes + back_bytes;
            plan.bytes[destination]                 = plan.bytes[destination] - back_bytes + bytes;
            plan.tiers[row]                         = static_cast<PairExpertTier>(destination);
            if (exchange) { plan.tiers[*exchange] = static_cast<PairExpertTier>(source); }
        }
        first = end;
    }
}

void stock_mixed_mirrors(PairExpertPlacement& plan, const RankedExperts& inventory,
                         const HitModel& hits, const std::array<std::uint64_t, 3>& budgets,
                         const PairExpertPlacementModel& model, bool peer_only) {
    const std::array read_rates{model.primary_read_bytes_per_second,
                                model.hot.read_bytes_per_second, model.cold.read_bytes_per_second};
    const std::array wire_seconds{0.0, kColumnLinkBytes / model.hot.link_bytes_per_second,
                                  kColumnLinkBytes / model.cold.link_bytes_per_second};
    const double round_weight =
        std::accumulate(model.rounds.begin(), model.rounds.end(), 0.0,
                        [](double sum, const auto& round) { return sum + round.weight; });
    std::array<std::vector<std::size_t>, kLayers> layer_rows;
    std::vector<double> relief(plan.tiers.size());
    for (std::size_t row = 0; row < plan.tiers.size(); ++row) {
        const auto owner = static_cast<std::size_t>(plan.tiers[row]);
        layer_rows[inventory.layer_of[row]].push_back(row);
        relief[row] =
            hits.weighted[row] *
            (inventory.mixed[row].service_on(owner) / read_rates[owner] + wire_seconds[owner]);
    }
    for (std::size_t dst = 0; dst < kMaxExpertHelpers; ++dst) {
        const auto side  = dst + 1;
        const auto local = static_cast<PairExpertTier>(side);
        const auto slack = budgets[side] - plan.bytes[side];
        auto& mirror     = plan.mirrors[dst];
        mirror.resize(plan.tiers.size());
        std::array<MixedService, kLayers> eligible{};
        for (std::size_t row = 0; row < plan.tiers.size(); ++row) {
            if (plan.tiers[row] == local) {
                eligible[inventory.layer_of[row]].add(inventory.mixed[row], 1);
            }
        }

        struct Choice {
            std::size_t row;
            double density;
        };

        std::array<std::optional<Choice>, kLayers> choices;
        const auto choose = [&](std::size_t layer) {
            auto& choice = choices[layer];
            choice.reset();
            const auto base = mixed_launch_seconds(model, side, eligible[layer].codecs);
            for (const auto row : layer_rows[layer]) {
                if (mirror[row] || plan.tiers[row] == local ||
                    (peer_only && plan.tiers[row] == PairExpertTier::Primary)) {
                    continue;
                }
                const auto bytes = inventory.bytes_of(row);
                if (bytes > slack - plan.mirror_bytes[dst]) { continue; }
                auto opened = eligible[layer];
                opened.add(inventory.mixed[row], 1);
                const auto delta = mixed_launch_seconds(model, side, opened.codecs) - base;
                const auto density =
                    (relief[row] - round_weight * delta) / static_cast<double>(bytes);
                if (density > 0 && (!choice || density > choice->density)) {
                    choice = Choice{row, density};
                }
            }
        };
        for (std::size_t layer = 0; layer < choices.size(); ++layer) { choose(layer); }
        for (;;) {
            std::optional<Choice> best;
            for (std::size_t layer = 0; layer < choices.size(); ++layer) {
                const auto& choice = choices[layer];
                if (choice && inventory.bytes_of(choice->row) > slack - plan.mirror_bytes[dst]) {
                    choose(layer);
                }
                if (choice && (!best || choice->density > best->density)) { best = choice; }
            }
            if (!best) { break; }
            const auto row   = best->row;
            const auto layer = inventory.layer_of[row];
            mirror[row]      = true;
            plan.mirror_bytes[dst] += inventory.bytes_of(row);
            eligible[layer].add(inventory.mixed[row], 1);
            choose(layer);
        }
    }
}

PairExpertPlacement plan_ranked_pair(const HitModel& hits, const LayerWidths& widths,
                                     const std::array<std::uint64_t, 3>& budgets,
                                     const PairExpertPlacementModel& model,
                                     ExpertPairPlacementMode mode,
                                     std::uint64_t hot_mirror_min_bytes   = 0,
                                     std::span<const MixedService> mixed  = {},
                                     std::span<const MixedService> pinned = {}) {
    validate_pair_model(model);
    auto durable_budgets = budgets;
    if (hot_mirror_min_bytes > budgets[1]) {
        throw std::invalid_argument("expert pair placement: unfunded Hot mirror floor");
    }
    durable_budgets[1] -= hot_mirror_min_bytes;
    const RankedExperts inventory(hits, widths, mixed, pinned, model);
    const PairCost cost(model);
    const auto fastest = best_ranked_pair(inventory, cost, durable_budgets, 0.0);
    // Relative to the fastest decode band, even zero prefill time must not buy more
    // than 1% of decode time. Every accepted map also improves on the band's blended score.
    constexpr double max_decode_tradeoff = 0.01;
    const double prefill_weight =
        std::min(model.prefill_columns_per_decode_round,
                 max_decode_tradeoff * fastest.time.decode / fastest.time.prefill);
    const auto band       = prefill_weight > 0.0
                                ? best_ranked_pair(inventory, cost, durable_budgets, prefill_weight)
                                : fastest;
    const bool interleave = mode == ExpertPairPlacementMode::Interleaved ||
                            mode == ExpertPairPlacementMode::SymmetricMirrors;
    const bool balance    = mode == ExpertPairPlacementMode::LayerBalanced;
    const auto first_cold =
        interleave || balance
            ? LayerCuts{}
            : greedy_cold_pair(inventory, cost, band, durable_budgets, prefill_weight);
    // The remote records of each layer already given to Hot and Cold.
    std::array<std::array<BankPrefix, kMaxExpertHelpers>, kLayers> dealt{};
    std::array<std::array<MixedService, kMaxExpertHelpers>, kLayers> mixed_dealt{};
    PairExpertPlacement plan{.tiers = std::vector(hits.hits.size(), PairExpertTier::Primary)};
    for (std::size_t i = 0; i < inventory.order.size(); ++i) {
        const std::size_t record = inventory.order[i];
        const auto layer         = inventory.layer_of[record];
        const auto bytes         = inventory.bytes_of(record);
        auto tier                = PairExpertTier::Primary;
        if (i >= band.first_remote && i < band.end_remote) {
            if (interleave || balance) {
                const auto with_record = [&](std::size_t side) {
                    BankPrefix owned = dealt[layer][side - 1];
                    owned.add(hits.hits[record], hits.column_probability[record]);
                    return owned;
                };
                const auto mixed_with_record = [&](std::size_t side) {
                    MixedService owned = mixed_dealt[layer][side - 1];
                    owned.add(mixed[record], 1);
                    return owned;
                };
                const auto seconds_with_record = [&](std::size_t side) {
                    return mixed.empty() ? cost.bank_seconds(side, bytes, with_record(side))
                                         : cost.bank_seconds(side, mixed_with_record(side));
                };
                const bool hot_first = balance ? seconds_with_record(1) <= seconds_with_record(2)
                                               : plan.bytes[1] <= plan.bytes[2];
                std::size_t bank     = hot_first ? 1 : 2;
                const auto fits = [&] { return bytes <= durable_budgets[bank] - plan.bytes[bank]; };
                if (!fits()) { bank = 3 - bank; }
                if (!fits()) {
                    throw std::invalid_argument(
                        "expert pair placement: the divided helper records do not fit");
                }
                if (mixed.empty()) {
                    dealt[layer][bank - 1] = with_record(bank);
                } else {
                    mixed_dealt[layer][bank - 1] = mixed_with_record(bank);
                }
                tier = static_cast<PairExpertTier>(bank);
            } else {
                tier = inventory.before[i][layer] < first_cold[layer] ? PairExpertTier::Hot
                                                                      : PairExpertTier::Cold;
            }
        }
        plan.tiers[record] = tier;
        plan.bytes[static_cast<std::size_t>(tier)] += bytes;
    }
    if (plan.bytes[1] == 0 || plan.bytes[2] == 0) {
        throw std::invalid_argument("expert pair placement: both banks require durable records");
    }
    if (!mixed.empty()) {
        refine_mixed_owners(plan, inventory, widths, durable_budgets, cost, prefill_weight,
                            balance ? OwnerRefinement::HelpersOnly : OwnerRefinement::AllOwners);
        if (mode == ExpertPairPlacementMode::SymmetricMirrors || stocks_ranked_mirrors(mode)) {
            stock_mixed_mirrors(plan, inventory, hits, budgets, model,
                                mode == ExpertPairPlacementMode::SymmetricMirrors);
        }
        return plan;
    }
    if (mode == ExpertPairPlacementMode::SymmetricMirrors || stocks_ranked_mirrors(mode)) {
        const auto bytes_of = [&](std::size_t record) {
            return inventory.layers[inventory.layer_of[record]].record_bytes;
        };
        const bool peer_only = mode == ExpertPairPlacementMode::SymmetricMirrors;
        auto copy_order      = inventory.order;
        if (!peer_only) {
            // Rank useful spare bytes by the service they can relieve at the durable owner.
            // A distinct hit pays one record read and may drop a helper packet column. The
            // dispatch scan, not this optimistic ranking, decides whether the packet changes.
            const std::array read_rates{model.primary_read_bytes_per_second,
                                        model.hot.read_bytes_per_second,
                                        model.cold.read_bytes_per_second};
            const std::array wire_seconds{0.0, kColumnLinkBytes / model.hot.link_bytes_per_second,
                                          kColumnLinkBytes / model.cold.link_bytes_per_second};
            std::vector<double> density(plan.tiers.size());
            for (std::size_t r = 0; r < density.size(); ++r) {
                const auto side = static_cast<std::size_t>(plan.tiers[r]);
                density[r] =
                    hits.weighted[r] * (1.0 / read_rates[side] +
                                        wire_seconds[side] / static_cast<double>(bytes_of(r)));
            }
            std::ranges::sort(copy_order, [&](std::size_t a, std::size_t b) {
                return density[a] == density[b] ? a < b : density[a] > density[b];
            });
        }
        for (std::size_t dst = 0; dst < kMaxExpertHelpers; ++dst) {
            auto& mirror = plan.mirrors[dst];
            mirror.resize(plan.tiers.size());
            const auto local = static_cast<PairExpertTier>(dst + 1);
            const auto slack = budgets[dst + 1] - plan.bytes[dst + 1];
            for (const std::size_t record : copy_order) {
                const auto owner = plan.tiers[record];
                if (owner == local || (peer_only && owner == PairExpertTier::Primary)) { continue; }
                const auto bytes = bytes_of(record);
                if (bytes > slack - plan.mirror_bytes[dst]) { continue; }
                mirror[record] = true;
                plan.mirror_bytes[dst] += bytes;
            }
        }
    }
    return plan;
}

} // namespace

// Retain the serving startup boundary for the exact owner/mirror parity readback.
[[gnu::noinline]] PairExpertPlacement
plan_iq_helper_pair(std::span<const std::uint64_t> counts,
                    const std::array<std::uint64_t, 3>& budgets,
                    const PairExpertPlacementModel& model, ExpertPairPlacementMode mode) {
    if (counts.size() != kRecords) {
        throw std::invalid_argument("expert pair placement: counts must be [40 * 192]");
    }
    return plan_ranked_pair(hit_model(counts, model.rounds), kCoreWidths, budgets, model, mode);
}

namespace {

ExpertPlacementPlan pair_plan(const PairExpertPlacement& pair, const LayerWidths& widths) {
    ExpertPlacementPlan plan;
    plan.tiers.reserve(pair.tiers.size());
    plan.mirrors           = pair.mirrors;
    plan.mirror_bytes      = pair.mirror_bytes;
    plan.device_bytes      = pair.bytes[static_cast<std::size_t>(PairExpertTier::Primary)];
    plan.helper_bytes      = pair.bytes[static_cast<std::size_t>(PairExpertTier::Hot)];
    plan.cold_helper_bytes = pair.bytes[static_cast<std::size_t>(PairExpertTier::Cold)];
    std::size_t first      = 0;
    for (std::size_t layer = 0; layer < widths.size(); ++layer) {
        for (const auto tier : std::span{pair.tiers}.subspan(first, widths[layer])) {
            switch (tier) {
            case PairExpertTier::Primary:
                plan.tiers.push_back(ExpertTier::Device);
                ++plan.device_records[layer];
                break;
            case PairExpertTier::Hot:
                plan.tiers.push_back(ExpertTier::Helper);
                ++plan.helper_records[layer];
                break;
            case PairExpertTier::Cold:
                plan.tiers.push_back(ExpertTier::ColdHelper);
                break;
            }
        }
        first += widths[layer];
    }
    return plan;
}

} // namespace

ExpertPlacementPlan make_expert_placement_plan(const PairExpertPlacement& pair) {
    if (pair.tiers.size() != kRecords) {
        throw std::invalid_argument("expert placement: the pair must cover [40 * 192] records");
    }
    return pair_plan(pair, kCoreWidths);
}

namespace {

// Whether a plane has a codec of more bits than any layer's default (MXFP4 and MXB3). A pack raises
// a few records of a layer to such a codec, so each helper that owns one launches an extra
// projection for it. A smaller codec replaces a default one in most records of a layer instead.
bool has_added_codec(ops::IqExpertCodecPair pair) {
    constexpr auto kAdded = [] {
        std::int64_t largest = 0;
        for (const auto layer_pair : kExpertClassPairs) {
            largest = std::max({largest, ops::iq_codec_traits(layer_pair.gate_up).block_bytes,
                                ops::iq_codec_traits(layer_pair.down).block_bytes});
        }
        ops::IqCodecSet added{};
        for (std::size_t c = 0; c < added.size(); ++c) {
            added[c] = ops::kIqExpertCodecs[c].block_bytes > largest;
        }
        return added;
    }();
    return kAdded[static_cast<std::size_t>(pair.gate_up)] ||
           kAdded[static_cast<std::size_t>(pair.down)];
}

// Whether each layer's records with an added codec may leave the primary, where ExpertRecordFiles
// allows it.
using ReleasedLayers = std::array<bool, kLayers>;

// Plans one choice of released layers (plan_decomp_placement).
ExpertPlacementPlan plan_released_layers(const ExpertRecordFiles& files,
                                         std::span<const std::uint64_t> counts,
                                         const std::array<std::uint64_t, 3>& budgets,
                                         const PairExpertPlacementModel& model,
                                         ExpertPairPlacementMode mode,
                                         const ReleasedLayers& released) {
    const auto primary_only = [&](std::size_t layer, std::size_t expert) {
        return files.primary_only(layer, expert) ||
               (files.mixed_layers && !released[layer] &&
                has_added_codec(files.mixed_layers->at(layer).at(expert).codecs));
    };
    LayerWidths widths{}, iq_widths{};
    for (std::size_t layer = 0; layer < widths.size(); ++layer) {
        widths[layer] = files.active[layer].records.size();
    }
    if (std::accumulate(widths.begin(), widths.end(), std::size_t{0}) != counts.size()) {
        throw std::invalid_argument("expert placement: decomp counts must cover all active rows");
    }
    // Primary-only rows consume some of the six routes even though they cannot enter a band.
    const auto full = hit_model(counts, model.rounds, widths);
    HitModel iq;
    std::vector<MixedService> mixed;
    std::array<MixedService, kLayers> pinned{};
    std::uint64_t native_bytes = 0;
    std::size_t row            = 0;
    for (std::size_t layer = 0; layer < widths.size(); ++layer) {
        for (std::size_t expert = 0; expert < widths[layer]; ++expert) {
            if (!primary_only(layer, expert)) {
                if (files.mixed_layers) {
                    mixed.push_back(
                        mixed_service(files.mixed_layers->at(layer).at(expert), full, row));
                }
                iq.hits.push_back(full.hits[row]);
                iq.weighted.push_back(full.weighted[row]);
                iq.column_probability.push_back(full.column_probability[row]);
                ++iq_widths[layer];
            } else if (files.mixed_layers) {
                const auto service =
                    mixed_service(files.mixed_layers->at(layer).at(expert), full, row);
                pinned[layer].add(service, 1);
                native_bytes += static_cast<std::uint64_t>(service.bytes);
            } else {
                native_bytes += kNativeRecordBytes;
            }
            ++row;
        }
    }
    if (iq.hits.size() < 2) {
        throw std::invalid_argument("expert placement: no records for the helpers");
    }
    if (native_bytes > budgets[0]) {
        throw std::invalid_argument(
            "expert placement: the records that may not leave the primary (--expert-primary-pins, "
            "or codecs the helpers may not own) need " +
            std::to_string(native_bytes) + " of its " + std::to_string(budgets[0]) + " bytes");
    }
    auto remaining = budgets;
    remaining[0] -= native_bytes;
    auto pair = plan_ranked_pair(iq, iq_widths, remaining, model, mode, files.hot_mirror_min_bytes,
                                 mixed, pinned);
    // Reinsert the primary-only records in compact router order before mapping.
    PairExpertPlacement active{
        .tiers = {}, .bytes = pair.bytes, .mirrors = {}, .mirror_bytes = pair.mirror_bytes};
    active.tiers.reserve(row);
    active.bytes[0] += native_bytes;
    std::size_t slot = 0;
    for (std::size_t layer = 0; layer < widths.size(); ++layer) {
        for (std::size_t expert = 0; expert < widths[layer]; ++expert) {
            const bool native = primary_only(layer, expert);
            active.tiers.push_back(native ? PairExpertTier::Primary : pair.tiers[slot]);
            for (std::size_t bank = 0; bank < active.mirrors.size(); ++bank) {
                if (!pair.mirrors[bank].empty()) {
                    active.mirrors[bank].push_back(!native && pair.mirrors[bank][slot]);
                }
            }
            slot += static_cast<std::size_t>(!native);
        }
    }
    return pair_plan(active, widths);
}

} // namespace

ExpertPlacementPlan plan_decomp_placement(const ExpertRecordFiles& files,
                                          std::span<const std::uint64_t> counts,
                                          const std::array<std::uint64_t, 3>& budgets,
                                          const PairExpertPlacementModel& model,
                                          ExpertPairPlacementMode mode) {
    // The bytes of such records each layer could move to a helper, weighted by how seldom a column
    // reads them.
    std::array<double, kLayers> idle_bytes{};
    if (files.mixed_layers) {
        LayerWidths widths{};
        for (std::size_t layer = 0; layer < widths.size(); ++layer) {
            widths[layer] = files.active[layer].records.size();
        }
        if (std::accumulate(widths.begin(), widths.end(), std::size_t{0}) != counts.size()) {
            throw std::invalid_argument(
                "expert placement: decomp counts must cover all active rows");
        }
        const auto hits = hit_model(counts, model.rounds, widths);
        std::size_t row = 0;
        for (std::size_t layer = 0; layer < widths.size(); ++layer) {
            for (std::size_t expert = 0; expert < widths[layer]; ++expert, ++row) {
                const auto& file = files.mixed_layers->at(layer).at(expert);
                if (has_added_codec(file.codecs) && !files.primary_only(layer, expert)) {
                    idle_bytes[layer] += static_cast<double>(file.gate_up.bytes + file.down.bytes) *
                                         std::exp(-hits.weighted[row]);
                }
            }
        }
    }
    std::vector<std::size_t> layers;
    for (std::size_t layer = 0; layer < idle_bytes.size(); ++layer) {
        if (idle_bytes[layer] > 0.0) { layers.push_back(layer); }
    }
    if (layers.empty()) {
        return plan_released_layers(files, counts, budgets, model, mode, ReleasedLayers{});
    }
    std::ranges::stable_sort(
        layers, [&](std::size_t a, std::size_t b) { return idle_bytes[a] > idle_bytes[b]; });
    std::optional<ExpertPlacementPlan> best;
    double best_seconds = 0.0;
    std::string unfunded;
    ReleasedLayers released{};
    for (std::size_t count = 0;;) {
        // A choice that leaves too many bytes on the primary has no plan; a later one may.
        try {
            auto plan = plan_released_layers(files, counts, budgets, model, mode, released);
            const double seconds =
                model_decomp_placement(files, plan, counts, model).decode_seconds;
            if (!best || seconds < best_seconds) {
                best         = std::move(plan);
                best_seconds = seconds;
            }
        } catch (const std::invalid_argument& error) { unfunded = error.what(); }
        if (count == layers.size()) { break; }
        // Steps of a quarter keep the search near a dozen plans.
        const auto next = std::min(layers.size(), count + 1 + count / 4);
        for (; count < next; ++count) { released[layers[count]] = true; }
    }
    if (!best) { throw std::invalid_argument(unfunded); }
    return std::move(*best);
}

PairPlacementTimes model_decomp_placement(const ExpertRecordFiles& files,
                                          const ExpertPlacementPlan& plan,
                                          std::span<const std::uint64_t> counts,
                                          const PairExpertPlacementModel& model) {
    LayerWidths widths{};
    for (std::size_t layer = 0; layer < widths.size(); ++layer) {
        widths[layer] = files.active[layer].records.size();
    }
    const auto hits = hit_model(counts, model.rounds, widths);
    const PairCost cost(model);
    PairTime total;
    std::size_t row = 0;
    for (std::size_t layer = 0; layer < widths.size(); ++layer) {
        std::array<MixedService, 3> banks{};
        for (const auto& file : files.layer_records(layer)) {
            const auto bank = helper_bank(plan.tiers.at(row));
            banks[bank ? 1 + *bank : 0].add(mixed_service(file, hits, row), 1);
            ++row;
        }
        total += cost.mixed_layer_seconds(banks);
    }
    return {.decode_seconds = total.decode, .prefill_seconds_per_column = total.prefill};
}

void require_profile_capacity(const ExpertPlacementPlan& plan,
                              const std::array<std::uint64_t, 3>& budgets, std::string_view profile,
                              std::uint64_t hot_mirror_min_bytes) {
    const std::array used{plan.device_bytes,
                          plan.helper_bytes + std::max(plan.mirror_bytes[0], hot_mirror_min_bytes),
                          plan.cold_helper_bytes + plan.mirror_bytes[1]};
    if (plan.host_bytes != 0 || used[0] > budgets[0] || used[1] > budgets[1] ||
        used[2] > budgets[2]) {
        throw std::invalid_argument("DeepSeek " + std::string(profile) +
                                    " expert profile unfunded at requested KV capacity: " +
                                    "primary/Hot/Cold bytes (including Hot mirror floor) " +
                                    std::to_string(used[0]) + "/" + std::to_string(used[1]) + "/" +
                                    std::to_string(used[2]) + " versus usable " +
                                    std::to_string(budgets[0]) + "/" + std::to_string(budgets[1]) +
                                    "/" + std::to_string(budgets[2]) + "; no host tail allowed");
    }
}

ExpertOwnership expert_ownership(const ExpertPlacementPlan& plan, std::size_t helper_count,
                                 const ExpertRecordFiles* files) {
    const auto total = files == nullptr
                           ? kRecords
                           : static_cast<std::size_t>(files->active.back().active_offset) +
                                 files->active.back().records.size();
    if (plan.tiers.size() != total || helper_count > kMaxExpertHelpers ||
        (plan.helper_bytes != 0) != (helper_count >= 1) ||
        (plan.cold_helper_bytes != 0) != (helper_count == 2) ||
        (helper_count == 2 && plan.host_bytes != 0)) {
        throw std::invalid_argument("expert placement: plan does not match the requested owners");
    }
    ExpertOwnership ownership;
    ownership.offsets.resize(total);
    std::array<std::uint64_t, 4> offsets{};
    for (const auto& mask : plan.mirrors) {
        if (!mask.empty() && (helper_count != kMaxExpertHelpers || mask.size() != total)) {
            throw std::invalid_argument("expert placement: mirrors require both banks");
        }
    }
    std::array<std::uint64_t, kMaxExpertHelpers> mirror_bytes{}, bank_offsets{};
    for (auto& bank : std::span(ownership.banks).first(helper_count)) {
        bank.durable.resize(total);
    }
    std::size_t layer = 0, first = 0;
    for (std::size_t record = 0; record < total; ++record) {
        if (record - first == (files == nullptr ? kExperts : files->active[layer].records.size())) {
            ++layer;
            first = record;
        }
        const ExpertTier tier = plan.tiers[record];
        const auto bank_index = helper_bank(tier);
        const auto expert     = record - first;
        const auto word       = layer * kMaskStrideWords + expert / 32;
        const auto bit        = std::uint32_t{1} << (expert % 32);
        const bool native     = files != nullptr && files->primary_only(layer, expert);
        const auto bytes      = [&] {
            if (files != nullptr && files->mixed_layers) {
                const auto& file = files->mixed_layers->at(layer).at(expert);
                return file.gate_up.bytes + file.down.bytes;
            }
            return native ? kNativeRecordBytes : record_bytes(static_cast<std::int32_t>(layer));
        }();
        if (native && (tier != ExpertTier::Device ||
                       std::ranges::any_of(plan.mirrors, [record](const auto& mask) {
                           return !mask.empty() && mask[record];
                       }))) {
            throw std::invalid_argument("expert placement: a helper cannot read this record");
        }
        static_assert(ops::kIqRecordAlignment == 256);
        if (bytes % ops::kIqRecordAlignment != 0) {
            throw std::logic_error("expert placement: record size breaks the record alignment");
        }
        auto& offset              = offsets.at(static_cast<std::size_t>(tier));
        ownership.offsets[record] = offset;
        offset += bytes;
        if (!bank_index) { ownership.local[word] |= bit; }
        const auto eligibility =
            layer * ops::kIqPairEligibilityPlanes * kMaskStrideWords + expert / 32;
        if (tier == ExpertTier::Host) {
            ownership.eligibility[eligibility + ops::kIqPairHostOwnerPlane * kMaskStrideWords] |=
                bit;
        }
        for (std::size_t i = 0; i < helper_count; ++i) {
            auto& bank        = ownership.banks[i];
            const bool mirror = !plan.mirrors[i].empty() && plan.mirrors[i][record];
            if (mirror) {
                if (bank_index == i || tier == ExpertTier::Host) {
                    throw std::invalid_argument(
                        "expert placement: mirror requires a remote GPU owner");
                }
                mirror_bytes[i] += bytes;
                ownership.eligibility[eligibility + (2 + i) * kMaskStrideWords] |= bit;
            }
            if (bank_index == i) {
                bank.durable[record]      = true;
                ownership.offsets[record] = bank_offsets[i];
                ownership.eligibility[eligibility + i * kMaskStrideWords] |= bit;
                bank.prefill_layers[layer] = true;
            } else {
                bank.excluded[word] |= bit;
            }
            if (mirror || bank.durable[record]) { bank_offsets[i] += bytes; }
        }
    }
    if (mirror_bytes != plan.mirror_bytes ||
        offsets != std::array{plan.device_bytes, plan.helper_bytes, plan.host_bytes,
                              plan.cold_helper_bytes}) {
        throw std::invalid_argument("expert placement: plan byte totals differ from its records");
    }
    if (helper_count == 1) {
        // The one-helper prefill route sends a packet for every layer, even an empty layer.
        ownership.banks.front().prefill_layers.fill(true);
    }
    return ownership;
}

std::array<PrefillSchedule, 3> prefill_schedules(const ExpertOwnership& ownership) {
    std::array<PrefillSchedule, 3> result{};
    constexpr std::array begins{0, 0, kDecoderFirstLayer};
    constexpr std::array ends{kLayers, kDecoderFirstLayer, kLayers};
    for (std::size_t phase = 0; phase < result.size(); ++phase) {
        auto& schedule = result[phase];
        for (std::size_t bank = 0; bank < schedule.counts.size(); ++bank) {
            auto& requests = schedule.requests[bank];
            requests.fill(PrefillSchedule::kNoRequest);
            for (auto layer = begins[phase]; layer < ends[phase]; ++layer) {
                const auto index = static_cast<std::size_t>(layer);
                if (ownership.banks[bank].prefill_layers[index]) {
                    requests[index] = static_cast<std::int32_t>(schedule.counts[bank]++);
                }
            }
        }
    }
    return result;
}

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
PairExpertPlacementModel
PairExpertPlacementModel::for_links(const PciLinkPath& primary,
                                    const ExpertHelperRoleAssignment& helpers) {
    const auto payload = [](const PciLinkPath& path) {
        // The admitted 128b/130b link classes share a provisional payload efficiency,
        // normalized to 26 GB/s at Gen5 x8. This capacity excludes speed downtraining;
        // S10b verifies the trained rate under load before using the placement.
        constexpr double bytes_per_capacity = 26e9 / 2560.0;
        return static_cast<double>(path.capacity()) * bytes_per_capacity;
    };
    PairExpertPlacementModel model;
    model.primary_link_bytes_per_second = payload(primary);
    model.hot.link_bytes_per_second     = payload(helpers.paths[helpers.hot]);
    model.cold.link_bytes_per_second    = payload(helpers.paths[helpers.cold()]);
    return model;
}

runtime::expert_offload::ExpertOffloadModel
expert_offload_model(std::span<const std::uint64_t> counts, const ExpertRecordFiles* files) {
    runtime::expert_offload::IqExpertRecords records;
    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        records.layers.push_back(expert_codecs(layer));
        if (files != nullptr && files->mixed_layers) {
            for (const auto& record : files->mixed_layers->at(layer)) {
                records.row_pairs.push_back(record.codecs);
            }
        }
        if (files != nullptr && files->expanded()) {
            const auto& active = files->active[layer];
            records.ends.push_back(static_cast<std::size_t>(active.active_offset) +
                                   active.records.size());
        }
    }
    return {.records = std::move(records), .placement_counts = counts};
}
#endif

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
std::uint64_t
usable_bank_bytes(const std::optional<runtime::expert_offload::ExpertBankBudget>& bank,
                  std::uint64_t margin_bytes) {
    if (!bank) {
        throw std::runtime_error(
            "DeepSeek program: the expert helper's free VRAM does not cover its reserve");
    }
    const std::uint64_t bytes = bank->free_bytes - bank->reserve_bytes;
    return bytes > margin_bytes
               ? (bytes - margin_bytes) / ops::kIqRecordAlignment * ops::kIqRecordAlignment
               : 0;
}

namespace {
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

const char* pair_map_name(ExpertPairPlacementMode mode) {
    constexpr std::array names{"ranked", "interleaved", "symmetric-mirrors",
                               "served-ranked-mirrors", "layer-balanced"};
    return names.at(static_cast<std::size_t>(mode));
}

// One line per layer with the durable records and bytes of each GPU, then the layers a helper
// leaves to its peer.
void report_decomp_layers(const ExpertPlacementPlan& plan, const ExpertRecordFiles& files,
                          ExpertPairPlacementMode mode) {
    std::array<std::size_t, kMaxExpertHelpers> empty_layers{};
    std::size_t record = 0;
    for (std::size_t layer = 0; layer < files.active.size(); ++layer) {
        std::array<std::size_t, 1 + kMaxExpertHelpers> records{};
        std::array<std::uint64_t, 1 + kMaxExpertHelpers> bytes{};
        for (const auto& file : files.layer_records(layer)) {
            const auto bank = helper_bank(plan.tiers[record++]);
            const auto side = bank ? 1 + *bank : 0;
            ++records[side];
            bytes[side] += file.gate_up.bytes + file.down.bytes;
        }
        for (std::size_t bank = 0; bank < empty_layers.size(); ++bank) {
            empty_layers[bank] += static_cast<std::size_t>(records[1 + bank] == 0);
        }
        std::fprintf(
            stderr,
            "deepseek expert owner layer=%zu primary=%zu/%lluB hot=%zu/%lluB cold=%zu/%lluB\n",
            layer, records[0], static_cast<unsigned long long>(bytes[0]), records[1],
            static_cast<unsigned long long>(bytes[1]), records[2],
            static_cast<unsigned long long>(bytes[2]));
    }
    std::fprintf(stderr, "deepseek decomp owner map=%s layers without records hot=%zu cold=%zu\n",
                 pair_map_name(mode), empty_layers[0], empty_layers[1]);
}

// One line per codec pair of a marked pack with its durable records on each GPU.
void report_decomp_codecs(const ExpertPlacementPlan& plan, const ExpertRecordFiles& files) {
    std::array<std::array<std::size_t, 1 + kMaxExpertHelpers>, kDecompCodecPairs.size()> records{};
    std::size_t record = 0;
    for (const auto& layer : files.mixed_layers.value()) {
        for (const auto& file : layer) {
            const auto pair = static_cast<std::size_t>(
                std::ranges::find(kDecompCodecPairs, file.codecs) - kDecompCodecPairs.begin());
            const auto bank = helper_bank(plan.tiers[record++]);
            ++records.at(pair)[bank ? 1 + *bank : 0];
        }
    }
    for (std::size_t pair = 0; pair < records.size(); ++pair) {
        const auto [primary, hot, cold] = records[pair];
        const auto count                = primary + hot + cold;
        if (count == 0) { continue; }
        const auto bytes =
            count * static_cast<std::size_t>(ops::iq_expert_record_bytes(kDecompCodecPairs[pair]));
        std::fprintf(
            stderr, "deepseek decomp codec %s records=%zu/%zuB primary=%zu hot=%zu cold=%zu\n",
            codec_pair_name(kDecompCodecPairs[pair]).c_str(), count, bytes, primary, hot, cold);
    }
}

void report_pair_maps(const ExpertPlacementPlan& plan) {
    constexpr std::uint64_t basis = 0xcbf29ce484222325ULL;
    constexpr std::uint64_t prime = 0x100000001b3ULL;
    const auto digest             = [](const auto& map) {
        std::uint64_t hash = basis;
        for (const auto item : map) { hash = (hash ^ static_cast<std::uint8_t>(item)) * prime; }
        return static_cast<unsigned long long>(hash);
    };
    std::fprintf(stderr, "deepseek expert placement owner=%016llx hot=%016llx cold=%016llx\n",
                 digest(plan.tiers), digest(plan.mirrors[0]), digest(plan.mirrors[1]));
}

ExpertPlacementPlan pinned_decomp_plan(const ExpertRecordFiles& files,
                                       const ExpertPairAssignment& pinned) {
    PairExpertPlacement plan{.tiers = pinned.owners, .mirrors = pinned.mirrors};
    LayerWidths widths{};
    std::size_t slot = 0;
    for (std::size_t layer = 0; layer < files.active.size(); ++layer) {
        const auto records_on_layer = files.layer_records(layer);
        widths[layer]               = records_on_layer.size();
        for (const auto& record : records_on_layer) {
            const auto owner = static_cast<std::size_t>(plan.tiers.at(slot));
            const auto bytes = record.gate_up.bytes + record.down.bytes;
            plan.bytes.at(owner) += bytes;
            for (std::size_t bank = 0; bank < plan.mirrors.size(); ++bank) {
                if (!plan.mirrors[bank].empty() && plan.mirrors[bank].at(slot)) {
                    plan.mirror_bytes[bank] += bytes;
                }
            }
            ++slot;
        }
    }
    if (slot != plan.tiers.size() || std::ranges::any_of(plan.mirrors, [slot](const auto& mask) {
            return !mask.empty() && mask.size() != slot;
        })) {
        throw std::invalid_argument("DeepSeek qualification map must cover every active row");
    }
    return pair_plan(plan, widths);
}

ExpertPlacementPlan plan_pair_startup(const ExpertHelperStartup& startup,
                                      eo::ExpertHelperSet& helpers,
                                      std::span<const std::uint64_t> counts,
                                      std::span<std::byte> upload_source, std::size_t spare_bytes,
                                      const ExpertRecordFiles& files) {
    helpers.prepare_upload(upload_source);
    const auto hot =
        helpers.helper(eo::ExpertHelperRole::Hot).bank_budget_after_upload_registration();
    const auto cold =
        helpers.helper(eo::ExpertHelperRole::Cold).bank_budget_after_upload_registration();
    const auto budget = [spare_bytes](std::uint64_t available) {
        if (available < spare_bytes) {
            throw std::invalid_argument("expert placement: IQ pair spares do not fit");
        }
        return available - spare_bytes;
    };
    const auto margin = startup.helper_margin_bytes;
    const std::array available{budget(startup.primary_budget_bytes),
                               budget(usable_bank_bytes(hot, margin)),
                               budget(usable_bank_bytes(cold, margin))};
    auto budgets = available;
    if (startup.fixed_budget) {
        const auto& fixed = *startup.fixed_budget;
        budgets           = {fixed.primary_bytes, fixed.hot_bytes, fixed.cold_bytes};
        constexpr std::array roles{"primary", "hot", "cold"};
        for (std::size_t side = 0; side < roles.size(); ++side) {
            if (budgets[side] > available[side]) {
                throw std::invalid_argument(std::string("DeepSeek fixed expert budget: ") +
                                            roles[side] + " requires " +
                                            std::to_string(budgets[side]) + " bytes, only " +
                                            std::to_string(available[side]) + " available");
            }
        }
    }
    std::fprintf(stderr, "deepseek helper margin bytes=%llu\n",
                 static_cast<unsigned long long>(margin));
    std::fprintf(stderr, "deepseek expert usable bytes primary=%llu hot=%llu cold=%llu\n",
                 static_cast<unsigned long long>(budgets[0]),
                 static_cast<unsigned long long>(budgets[1]),
                 static_cast<unsigned long long>(budgets[2]));
    if (files.profile == "decomp") {
        auto plan =
            startup.pinned != nullptr
                ? pinned_decomp_plan(files, *startup.pinned)
                : plan_decomp_placement(files, counts, budgets, startup.pair_model, startup.mode);
        require_profile_capacity(plan, budgets, files.profile, files.hot_mirror_min_bytes);
        std::fprintf(stderr,
                     "deepseek decomp durable bytes primary=%llu hot=%llu cold=%llu "
                     "mirrors hot=%llu cold=%llu\n",
                     static_cast<unsigned long long>(plan.device_bytes),
                     static_cast<unsigned long long>(plan.helper_bytes),
                     static_cast<unsigned long long>(plan.cold_helper_bytes),
                     static_cast<unsigned long long>(plan.mirror_bytes[0]),
                     static_cast<unsigned long long>(plan.mirror_bytes[1]));
        report_decomp_layers(plan, files, startup.mode);
        if (files.mixed_layers) { report_decomp_codecs(plan, files); }
        std::size_t native_records = 0;
        std::size_t wide_layers    = 0;
        std::size_t slot           = 0;
        for (std::size_t layer = 0; layer < files.active.size(); ++layer) {
            for (std::size_t row = 0; row < files.active[layer].records.size(); ++row, ++slot) {
                native_records += static_cast<std::size_t>(files.native_record(layer, row) &&
                                                           plan.tiers[slot] == ExpertTier::Device);
            }
            wide_layers +=
                static_cast<std::size_t>(files.active[layer].router_stride == kWideRouterStride);
        }
        const auto native_bytes = native_records * kNativeRecordBytes;
        std::fprintf(stderr, "deepseek decomp native bytes primary=%zu wide layers=%zu\n",
                     native_bytes, wide_layers);
        report_pair_maps(plan);
        return plan;
    }
    const auto pair = plan_iq_helper_pair(counts, budgets, startup.pair_model, startup.mode);
    std::array<std::size_t, 3> records{};
    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        std::array<std::size_t, 3> layer_records{};
        const auto base = static_cast<std::size_t>(layer) * kExperts;
        for (const auto tier : std::span{pair.tiers}.subspan(base, kExperts)) {
            ++layer_records.at(static_cast<std::size_t>(tier));
        }
        const auto bytes = static_cast<unsigned long long>(record_bytes(layer));
        for (std::size_t role = 0; role < records.size(); ++role) {
            records[role] += layer_records[role];
        }
        std::fprintf(
            stderr,
            "deepseek expert owner layer=%d primary=%zu/%lluB hot=%zu/%lluB cold=%zu/%lluB\n",
            layer, layer_records[0], layer_records[0] * bytes, layer_records[1],
            layer_records[1] * bytes, layer_records[2], layer_records[2] * bytes);
    }
    // This identity covers only the durable cal1 core, before adding any code extras or mirrors.
    std::uint64_t core_digest = 0xcbf29ce484222325ULL;
    for (const auto tier : pair.tiers) {
        core_digest = (core_digest ^ static_cast<std::uint8_t>(tier)) * 0x100000001b3ULL;
    }
    std::fprintf(stderr,
                 "deepseek expert owner map=%s primary=%zu/%lluB hot=%zu/%lluB cold=%zu/%lluB "
                 "core_digest=%016llx\n",
                 pair_map_name(startup.mode), records[0],
                 static_cast<unsigned long long>(pair.bytes[0]), records[1],
                 static_cast<unsigned long long>(pair.bytes[1]), records[2],
                 static_cast<unsigned long long>(pair.bytes[2]),
                 static_cast<unsigned long long>(core_digest));
    std::fprintf(
        stderr, "deepseek expert mirrors hot=%lluB cold=%lluB unused=%lluB/%lluB\n",
        static_cast<unsigned long long>(pair.mirror_bytes[0]),
        static_cast<unsigned long long>(pair.mirror_bytes[1]),
        static_cast<unsigned long long>(budgets[1] - pair.bytes[1] - pair.mirror_bytes[0]),
        static_cast<unsigned long long>(budgets[2] - pair.bytes[2] - pair.mirror_bytes[1]));
    auto core = make_expert_placement_plan(pair);
    if (!files.expanded()) {
        report_pair_maps(core);
        return core;
    }

    ExpertPlacementPlan active;
    active.device_bytes      = core.device_bytes;
    active.helper_bytes      = core.helper_bytes;
    active.cold_helper_bytes = core.cold_helper_bytes;
    active.device_records    = core.device_records;
    active.helper_records    = core.helper_records;
    std::vector<std::size_t> hot_copies;
    std::vector<std::size_t> record_bytes_active;
    std::vector<double> hot_value;
    const auto hits   = hit_model(counts, startup.pair_model.rounds);
    const auto& model = startup.pair_model;
    const std::array rates{model.primary_read_bytes_per_second, model.hot.read_bytes_per_second,
                           model.cold.read_bytes_per_second};
    const std::array wire{0.0, kColumnLinkBytes / model.hot.link_bytes_per_second,
                          kColumnLinkBytes / model.cold.link_bytes_per_second};
    for (std::size_t layer = 0; layer < files.active.size(); ++layer) {
        const auto bytes = record_bytes(static_cast<std::int32_t>(layer));
        for (const auto& ref : files.active[layer].records) {
            const auto record   = active.tiers.size();
            const bool extra    = ref.physical_slot >= kExperts;
            const auto original = layer * kExperts + static_cast<std::size_t>(ref.physical_slot);
            active.tiers.push_back(extra ? ExpertTier::Helper : core.tiers[original]);
            if (extra) {
                active.helper_bytes += bytes;
                ++active.helper_records[layer];
            }
            const bool cold_copy = !extra && !core.mirrors[1].empty() && core.mirrors[1][original];
            active.mirrors[0].push_back(false);
            active.mirrors[1].push_back(cold_copy);
            if (cold_copy) { active.mirror_bytes[1] += bytes; }
            record_bytes_active.push_back(bytes);
            hot_value.push_back(0.0);
            if (!extra && !core.mirrors[0].empty() && core.mirrors[0][original]) {
                const auto side  = static_cast<std::size_t>(pair.tiers[original]);
                hot_value.back() = hits.weighted[original] *
                                   (1.0 / rates[side] + wire[side] / static_cast<double>(bytes));
                hot_copies.push_back(record);
            }
        }
    }
    require_profile_capacity(active, budgets, files.profile, files.hot_mirror_min_bytes);
    std::ranges::sort(hot_copies, [&](std::size_t a, std::size_t b) {
        return hot_value[a] != hot_value[b] ? hot_value[a] > hot_value[b] : a < b;
    });
    for (const auto record : hot_copies) {
        const auto bytes = record_bytes_active[record];
        if (bytes <= budgets[1] - active.helper_bytes - active.mirror_bytes[0]) {
            active.mirrors[0][record] = true;
            active.mirror_bytes[0] += bytes;
        }
    }
    std::fprintf(
        stderr,
        "deepseek %.*s: primary=%lluB Hot=%lluB + %lluB mirrors Cold=%lluB + %lluB mirrors\n",
        static_cast<int>(files.profile.size()), files.profile.data(),
        static_cast<unsigned long long>(active.device_bytes),
        static_cast<unsigned long long>(active.helper_bytes),
        static_cast<unsigned long long>(active.mirror_bytes[0]),
        static_cast<unsigned long long>(active.cold_helper_bytes),
        static_cast<unsigned long long>(active.mirror_bytes[1]));
    report_pair_maps(active);
    return active;
}

ops::IqPairRoundCost pair_layer_cost(const PairExpertPlacementModel& model, std::int32_t layer,
                                     double mapped_bytes_per_second = 0.0) {
    const auto ns = [](double seconds, std::uint32_t max, bool positive) {
        const auto rounded = std::round(seconds * 1e9);
        if (rounded < (positive ? 1.0 : 0.0) || rounded > max) {
            throw std::invalid_argument("expert placement: pair round cost is out of bounds");
        }
        return static_cast<std::uint32_t>(rounded);
    };
    const auto bytes = static_cast<double>(record_bytes(layer));
    const auto side  = [&](double read_rate, double link_rate, double fixed_seconds) {
        return ops::IqPairRoundCost::Side{
            .record_ns = ns(bytes / read_rate, ops::kIqPairMaxServiceNs, true),
            .column_ns = ns(kColumnLinkBytes / link_rate, ops::kIqPairMaxColumnNs, true),
            .fixed_ns  = ns(fixed_seconds, ops::kIqPairMaxServiceNs, false)};
    };
    const auto primary =
        side(model.primary_read_bytes_per_second, model.primary_link_bytes_per_second,
             model.shared_expert_seconds / kLayers);
    const auto mapped = mapped_bytes_per_second > 0
                            ? ns(bytes / mapped_bytes_per_second, ops::kIqPairMaxServiceNs, true)
                            : primary.record_ns;
    return {.primary = primary,
            .hot     = side(model.hot.read_bytes_per_second, model.hot.link_bytes_per_second,
                            model.hot.exchange_seconds),
            .cold    = side(model.cold.read_bytes_per_second, model.cold.link_bytes_per_second,
                            model.cold.exchange_seconds),
            .host_extra_record_ns = std::max(mapped, primary.record_ns) - primary.record_ns};
}

// Mixed pricing keeps distinct reads separate from unconditional launch and first-packet costs.
std::uint32_t mixed_ns(double seconds, bool round_up) {
    const auto ns = round_up ? std::ceil(seconds * 1e9) : std::round(seconds * 1e9);
    if (!std::isfinite(ns) || ns < 0.0 || ns > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("expert placement: mixed round cost is out of bounds");
    }
    return static_cast<std::uint32_t>(ns);
}

ops::IqPairRoundCost mixed_pair_cost(const PairExpertPlacementModel& model,
                                     const std::array<ProjectionCounts, 3>& eligible) {
    const auto wire = [](double rate, double fixed) {
        return ops::IqPairRoundCost::Side{.column_ns = mixed_ns(kColumnLinkBytes / rate, true),
                                          .fixed_ns  = mixed_ns(fixed, false)};
    };
    return {.primary =
                wire(model.primary_link_bytes_per_second, model.shared_expert_seconds / kLayers),
            .hot       = wire(model.hot.link_bytes_per_second, model.hot.exchange_seconds),
            .cold      = wire(model.cold.link_bytes_per_second, model.cold.exchange_seconds),
            .launch_ns = {mixed_ns(mixed_launch_seconds(model, 0, eligible[0]), false),
                          mixed_ns(mixed_launch_seconds(model, 1, eligible[1]), false),
                          mixed_ns(mixed_launch_seconds(model, 2, eligible[2]), false)}};
}
} // namespace

MixedDispatch plan_mixed_dispatch(const ExpertRecordFiles& files, const ExpertPlacementPlan& plan,
                                  const PairExpertPlacementModel& model) {
    if (!files.mixed_layers) {
        throw std::invalid_argument("mixed dispatch: the pack has no typed expert inventory");
    }
    const auto& mixed_layers = *files.mixed_layers;
    const std::array read_rates{model.primary_read_bytes_per_second,
                                model.hot.read_bytes_per_second, model.cold.read_bytes_per_second};
    MixedDispatch dispatch;
    dispatch.slots = files.codec_slots();
    dispatch.tags.resize(ExpertPlacement::kMixedMetadataRows);
    dispatch.service_ns.resize(3 * ExpertPlacement::kMixedMetadataRows);
    for (std::size_t layer = 0; layer < dispatch.layers.size(); ++layer) {
        const auto base              = layer * kWideRouterStride;
        const auto& records_on_layer = mixed_layers.at(layer);
        auto& entry                  = dispatch.layers[layer];
        entry.codecs                 = expert_codecs(static_cast<std::int32_t>(layer));
        std::array<ProjectionCounts, 3> eligible{};
        bool helper_mxfp4 = false;
        for (std::size_t row = 0; row < records_on_layer.size(); ++row) {
            const auto slot = static_cast<std::size_t>(files.active[layer].active_offset) + row;
            const auto pair = records_on_layer[row].codecs;
            dispatch.tags[base + row] = ops::iq_expert_codec_tag(pair, dispatch.slots);
            for (std::size_t side = 0; side < read_rates.size(); ++side) {
                dispatch.service_ns[3 * (base + row) + side] =
                    mixed_ns(service_bytes(pair, side) / read_rates[side], true);
            }
            if (plan.tiers[slot] == ExpertTier::Device) {
                eligible[0].add(pair, 1);
                if (!files.native_record(layer, row)) { entry.codecs = pair; }
            }
            for (std::size_t bank = 0; bank < kMaxExpertHelpers; ++bank) {
                if (helper_bank(plan.tiers[slot]) == bank ||
                    (!plan.mirrors[bank].empty() && plan.mirrors[bank][slot])) {
                    eligible[bank + 1].add(pair, 1);
                    helper_mxfp4 = helper_mxfp4 || files.native_record(layer, row);
                }
            }
        }
        // The primary's separate MXFP4 pass ignores the ownership mask, so it cannot serve a layer
        // where a helper holds such a record. Both schedules launch the same number of kernels.
        entry.native  = eligible[0].native > 0;
        entry.mixed   = eligible[0].heterogeneous(0) || (entry.native && helper_mxfp4);
        entry.gate_up = eligible[0].gate_up;
        entry.down    = eligible[0].down;
        entry.cost    = mixed_pair_cost(model, eligible);
    }
    return dispatch;
}
#endif

ExpertUploadPlan plan_expert_upload(const ExpertRecordFiles& files) {
    // The reader streams runs of selected physical planes. Each run carries an explicit map
    // from plane order in the file to compact active-record order in the placement.
    ExpertUploadPlan upload;
    auto& runs        = upload.runs;
    auto& ranges      = upload.ranges;
    auto& native_mask = upload.native;
    auto& has_native  = upload.has_native;
    const auto append = [&](const ExpertLayerFiles& file, std::span<const std::size_t> slots) {
        constexpr auto omitted = std::numeric_limits<std::size_t>::max();
        const auto gate_bytes =
            static_cast<std::size_t>(ops::iq_gate_up_plane_bytes(file.codecs.gate_up));
        const auto down_bytes =
            static_cast<std::size_t>(ops::iq_down_plane_bytes(file.codecs.down));
        for (std::size_t first = 0; first < slots.size();) {
            if (slots[first] == omitted) {
                ++first;
                continue;
            }
            std::size_t end = first + 1;
            while (end < slots.size() && slots[end] != omitted) { ++end; }
            const auto run = slots.subspan(first, end - first);
            for (const bool down : {false, true}) {
                const auto bytes = down ? down_bytes : gate_bytes;
                const auto range = down ? file.down : file.gate_up;
                ranges.push_back({{range.offset + first * bytes, run.size() * bytes}, bytes});
                runs.push_back({{run.begin(), run.end()}, gate_bytes, down});
            }
            first = end;
        }
    };
    for (std::size_t layer = 0; layer < files.layers.size(); ++layer) {
        const auto& active = files.active[layer];
        if (files.mixed_layers) {
            // Physical order reconstructs the homogeneous runs directly from the selected
            // file slices. An overridden core slot is absent and terminates such a run.
            const auto& selected = files.mixed_layers->at(layer);
            std::vector<std::size_t> order(selected.size());
            std::iota(order.begin(), order.end(), std::size_t{0});
            std::ranges::sort(order, [&](std::size_t a, std::size_t b) {
                return selected[a].gate_up.offset < selected[b].gate_up.offset;
            });
            for (std::size_t first = 0; first < order.size();) {
                const auto& file = selected[order[first]];
                std::vector<std::size_t> slots;
                std::size_t end = first;
                while (end < order.size()) {
                    const auto row   = order[end];
                    const auto& next = selected[row];
                    if (file.codecs != next.codecs ||
                        next.gate_up.offset !=
                            file.gate_up.offset + slots.size() * file.gate_up.bytes ||
                        next.down.offset != file.down.offset + slots.size() * file.down.bytes) {
                        break;
                    }
                    slots.push_back(static_cast<std::size_t>(active.active_offset) + row);
                    if (files.native_record(layer, row)) {
                        native_mask[layer * kMaskStrideWords + row / 32] |= std::uint32_t{1}
                                                                            << (row % 32);
                        has_native[layer] = true;
                    }
                    ++end;
                }
                append({{file.gate_up.offset, slots.size() * file.gate_up.bytes},
                        {file.down.offset, slots.size() * file.down.bytes},
                        file.codecs},
                       slots);
                first = end;
            }
            continue;
        }
        std::array<std::size_t, kExperts> core_slots;
        core_slots.fill(std::numeric_limits<std::size_t>::max());
        std::vector<std::size_t> iq_extras, native_slots;
        for (const auto& ref : active.records) {
            const auto row  = static_cast<std::size_t>(ref.router_row);
            const auto slot = static_cast<std::size_t>(active.active_offset) + row;
            if (ref.native_slot >= 0) {
                native_slots.push_back(slot);
                native_mask[layer * kMaskStrideWords + row / 32] |= std::uint32_t{1} << (row % 32);
                has_native[layer] = true;
            } else if (ref.physical_slot < kExperts) {
                core_slots[ref.physical_slot] = slot;
            } else {
                // Extra planes omit native IDs and otherwise follow source-ID order.
                iq_extras.push_back(slot);
            }
        }
        append(files.layers[layer], core_slots);
        if (!iq_extras.empty()) { append(files.extra_layers[layer], iq_extras); }
        if (!native_slots.empty()) { append(files.native_layers[layer], native_slots); }
    }
    if (files.dspark) {
        const auto& last = files.active.back();
        const auto target_records =
            static_cast<std::size_t>(last.active_offset) + last.records.size();
        std::array<std::size_t, kDsparkExperts> slots{};
        for (std::size_t stage = 0; stage < files.dspark->size(); ++stage) {
            std::iota(slots.begin(), slots.end(), target_records + stage * kDsparkExperts);
            append(files.dspark->at(stage), slots);
        }
    }
    return upload;
}

ExpertPlacement::ExpertPlacement(const ExpertRecordFiles& files,
                                 std::variant<ExpertPlacementPlan, ExpertHelperStartup> placement,
                                 DeviceContext& device, eo::ExpertResidencyMode residency,
                                 runtime::expert_offload::ExpertHelperSet* helpers,
                                 std::span<const std::uint64_t> counts,
                                 std::size_t registration_reserve_bytes, const State* flex_pool) {
    const bool adaptive = residency == eo::ExpertResidencyMode::Adaptive;
    if (files.mixed_layers && (adaptive || flex_pool != nullptr ||
                               !std::holds_alternative<ExpertHelperStartup>(placement))) {
        throw std::invalid_argument(
            "mixed decomp requires two static helpers without flex mirrors");
    }
    const bool adaptive_pair = adaptive && std::holds_alternative<ExpertHelperStartup>(placement);
    const auto sizes         = pair_class_bytes();
    const auto spare_bytes =
        adaptive_pair ? std::accumulate(sizes.begin(), sizes.end(), std::size_t{0}) : 0;
    if (flex_pool != nullptr && (helpers == nullptr || (adaptive && !adaptive_pair))) {
        throw std::invalid_argument(
            "expert placement: primary flex needs static helpers or an adaptive pair");
    }
    // A pair registers its read slots before sampling bank budgets. Keep the source alive until
    // both upload streams have settled and the set has released the registration, also on unwind.
    std::optional<artifact::PinnedReadBuffers> staging;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    const UploadRelease release(helpers);
    if (helpers != nullptr) { helper_count_ = helpers->size(); }
#else
    static_cast<void>(counts);
    static_cast<void>(registration_reserve_bytes);
    if (helpers != nullptr) {
        throw std::invalid_argument("expert placement: expert helpers require a HIP build");
    }
#endif
    if (auto* plan = std::get_if<ExpertPlacementPlan>(&placement)) {
        if (std::ranges::any_of(plan->mirrors, [](const auto& mask) { return !mask.empty(); }) ||
            std::ranges::any_of(plan->mirror_bytes, [](auto bytes) { return bytes != 0; })) {
            throw std::invalid_argument("expert placement: mirrors require pair startup planning");
        }
        plan_ = std::move(*plan);
    } else {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        if (helper_count_ != kMaxExpertHelpers || registration_reserve_bytes != 0) {
            throw std::invalid_argument("expert placement: startup does not match the helper set");
        }
        staging.emplace();
        const auto& startup = std::get<ExpertHelperStartup>(placement);
        plan_ = plan_pair_startup(startup, *helpers, counts, staging->block(), spare_bytes, files);
        if (!files.mixed_layers && (adaptive_pair || flex_pool != nullptr ||
                                    plan_.mirror_bytes[0] != 0 || plan_.mirror_bytes[1] != 0)) {
            for (std::size_t layer = 0; layer < pair_costs_.size(); ++layer) {
                pair_costs_[layer] =
                    pair_layer_cost(startup.pair_model, static_cast<std::int32_t>(layer));
            }
        }
#else
        throw std::invalid_argument("expert placement: expert helpers require a HIP build");
#endif
    }
    auto ownership            = expert_ownership(plan_, helper_count_, &files);
    const auto target_records = plan_.tiers.size();
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (DecodeRoundTiming::attribution_enabled()) {
        if (adaptive || flex_pool != nullptr || helper_count_ != kMaxExpertHelpers ||
            counts.size() != kRecords) {
            throw std::invalid_argument("round attribution requires static pair placement");
        }
        std::ostringstream report;
        report << "round-attribution-prior";
        for (const auto count : counts) { report << ' ' << count; }
        report << "\nround-attribution-owners ";
        for (const auto tier : plan_.tiers) {
            switch (tier) {
            case ExpertTier::Device:
                report << 'P';
                break;
            case ExpertTier::Helper:
                report << 'H';
                break;
            case ExpertTier::ColdHelper:
                report << 'C';
                break;
            case ExpertTier::Host:
                report << 'R';
                break;
            }
        }
        report << "\nround-attribution-record-bytes";
        for (std::int32_t layer = 0; layer < kLayers; ++layer) {
            report << ' ' << record_bytes(layer);
        }
        report << '\n';
        std::clog << report.str();
    }
    if (flex_pool != nullptr) {
        std::vector<FlexExtentRanges> ranges;
        ranges.reserve(flex_pool->flex_extent_count());
        for (std::size_t x = 0; x < flex_pool->flex_extent_count(); ++x) {
            ranges.push_back(flex_pool->flex_ranges(x));
        }
        std::vector<FlexMirrorRecord> candidates(kRecords);
        for (std::size_t r = 0; r < kRecords; ++r) {
            const auto bank = helper_bank(plan_.tiers[r]);
            if (!bank) { continue; }
            const auto layer = static_cast<std::int32_t>(r / kExperts);
            candidates[r]    = {expert_record_class(layer),
                                static_cast<std::size_t>(record_bytes(layer)),
                                *bank == static_cast<std::size_t>(eo::ExpertHelperRole::Cold)};
        }
        primary_mirrors_ = std::make_unique<FlexMirrors>(ranges, candidates, counts);
        if (primary_mirrors_->empty()) {
            throw std::invalid_argument(
                "--expert-flex-mirrors: no helper record fits the KV extents");
        }
        if (helper_count_ == 1) {
            constexpr HelperPlacementModel single;
            constexpr PairExpertPlacementModel dispatch{
                .primary_read_bytes_per_second = single.device_bytes_per_second,
                .primary_link_bytes_per_second = single.link_bytes_per_second,
                .shared_expert_seconds         = single.shared_expert_seconds,
                .hot = {single.helper_bytes_per_second, single.link_bytes_per_second,
                        single.exchange_seconds}};
            for (std::int32_t layer = 0; layer < kLayers; ++layer) {
                pair_costs_.at(static_cast<std::size_t>(layer)) =
                    pair_layer_cost(dispatch, layer, single.host_bytes_per_second);
            }
        }
    }
#endif
#ifndef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (adaptive) {
        throw std::invalid_argument("expert placement: adaptive residency requires "
                                    "NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
    }
#endif
    if (plan_.device_bytes != 0 || adaptive_pair) {
        device_records_ = DeviceBuffer(static_cast<std::size_t>(plan_.device_bytes) + spare_bytes);
    }
    const bool dspark         = files.dspark.has_value();
    const std::size_t records = target_records + (dspark ? kDsparkRecords : 0);
    if (dspark) { dspark_records_ = DeviceBuffer(static_cast<std::size_t>(dspark_bytes(files))); }
    if (plan_.host_bytes != 0) {
        host_records_ = std::make_unique<PinnedHostBuffer>(
            static_cast<std::size_t>(plan_.host_bytes), ops::kIqRecordAlignment);
    }
    if (adaptive && !adaptive_pair) {
        slack_ = std::make_unique<PinnedHostBuffer>(static_cast<std::size_t>(slack_bytes()),
                                                    ops::kIqRecordAlignment);
    }
    // Records pack in layer-major order on each side; every record size is a multiple of the
    // record alignment, so every record address stays aligned. Helper records have no address
    // here: the helper's bank lays them out (ExpertHelper::place). The DSpark records follow the
    // target's in `address`, 64 per stage, all in their own device allocation.
    std::vector<std::byte*> address(records, nullptr);
    for (std::size_t record = 0; record < target_records; ++record) {
        switch (plan_.tiers[record]) {
        case ExpertTier::Device:
            address[record] =
                static_cast<std::byte*>(device_records_.p) + ownership.offsets[record];
            break;
        case ExpertTier::Host:
            address[record] =
                static_cast<std::byte*>(host_records_->data()) + ownership.offsets[record];
            break;
        case ExpertTier::Helper:
        case ExpertTier::ColdHelper:
            if (primary_mirrors_) {
                if (auto* mirror = primary_mirrors_->address(record)) {
                    address[record] = mirror;
                    ownership.eligibility[eligibility_word(record, ops::kIqPairPrimaryCopyPlane)] |=
                        1U << (record % 32);
                }
            }
            break;
        }
    }
    for (std::size_t j = 0; j < records - target_records; ++j) {
        address[target_records + j] =
            static_cast<std::byte*>(dspark_records_.p) + j * kDsparkRecordBytes;
    }

    const auto upload_plan = plan_expert_upload(files);
    const auto& runs       = upload_plan.runs;
    const auto& ranges     = upload_plan.ranges;
    const auto& has_native = upload_plan.has_native;
    // Adaptive residency: each target record's two part checksums (gate|up, then down at its
    // word offset), each written once by the chunk that carries the part.
    std::vector<std::uint64_t> part_checksums(adaptive || primary_mirrors_ ? 2 * kRecords : 0);
    const artifact::Reader reader(files.artifact);
    if (!staging) { staging.emplace(); }
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    std::array<eo::ExpertHelper*, kMaxExpertHelpers> bank_helpers{};
    if (helpers != nullptr) {
        std::array<std::vector<bool>, kMaxExpertHelpers> durable;
        for (std::size_t i = 0; i < helper_count_; ++i) {
            durable[i]      = std::move(ownership.banks[i].durable);
            bank_helpers[i] = &helpers->helper(static_cast<eo::ExpertHelperRole>(i));
        }
        std::array<std::size_t, kMaxExpertHelpers> registration{};
        registration[0] = registration_reserve_bytes;
        helpers->place(expert_offload_model(counts, &files),
                       std::span(durable).first(helper_count_),
                       std::span(plan_.mirrors).first(helper_count_),
                       std::span(registration).first(helper_count_), staging->block(),
                       staging->slots().size(), spare_bytes);
    }
#endif
    cudaStream_t stream = device.load_stream;
    const auto consume  = [&](artifact::StreamChunk chunk,
                              std::size_t slot) -> artifact::Reader::Completion {
        const auto& run                       = runs.at(chunk.range);
        const bool down                       = run.down;
        const auto range                      = ranges.at(chunk.range).range;
        const std::size_t plane_bytes         = ranges[chunk.range].unit_bytes;
        const std::size_t down_offset         = run.down_offset;
        const std::span<const std::byte> data = chunk.payload.data;
        const auto first =
            static_cast<std::size_t>((chunk.payload.absolute_offset - range.offset) / plane_bytes);
        bool copied_to_device = false;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        std::array<bool, kMaxExpertHelpers> uploaded{};
        std::array<artifact::Reader::Completion, kMaxExpertHelpers> hip;
#endif
        artifact::Reader::Completion cuda;
        try {
            for (std::size_t j = 0; j * plane_bytes < data.size(); ++j) {
                const std::size_t record = run.slots.at(first + j);
                const std::byte* source  = data.data() + j * plane_bytes;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
                if (adaptive && record < kRecords) {
                    part_checksums[2 * record + (down ? 1 : 0)] =
                        eo::expert_record_checksum(std::span(source, plane_bytes),
                                                   down && !adaptive_pair ? down_offset / 8 : 0);
                }
#endif
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
                const auto upload = [&](std::size_t bank) {
                    uploaded[bank] = true;
                    return bank_helpers[bank]->upload_record(static_cast<std::int32_t>(record),
                                                             down ? 1 : 0,
                                                             std::span(source, plane_bytes));
                };
                if (record < target_records) {
                    for (std::size_t bank = 0; bank < helper_count_; ++bank) {
                        if (!plan_.mirrors[bank].empty() && plan_.mirrors[bank][record]) {
                            static_cast<void>(upload(bank));
                        }
                    }
                }
#endif
                // DSpark records are device records outside the plan.
                switch (record >= target_records ? ExpertTier::Device : plan_.tiers[record]) {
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
                case ExpertTier::ColdHelper:
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
                    const std::size_t owner = helper_bank(plan_.tiers[record]).value();
                    const auto checksum     = upload(owner);
                    if (primary_mirrors_) {
                        part_checksums[2 * record + (down ? 1 : 0)] = checksum;
                        if (address[record] != nullptr) {
                            CUDA_CHECK(cudaMemcpyAsync(address[record] + (down ? down_offset : 0),
                                                       source, plane_bytes, cudaMemcpyHostToDevice,
                                                       stream));
                            copied_to_device = true;
                        }
                    }
#endif
                    break;
                }
            }
            if (copied_to_device) { cuda = staging->release_after_copies(slot, stream); }
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
            for (std::size_t i = 0; i < helper_count_; ++i) {
                if (uploaded[i]) { hip[i] = bank_helpers[i]->upload_fence(slot); }
            }
            if (std::ranges::any_of(uploaded, [](bool value) { return value; })) {
                return [cuda = std::move(cuda), hip = std::move(hip)] {
                    if (cuda) { cuda(); }
                    // A read slot cannot be recycled until every owner that read it has joined.
                    std::exception_ptr first_failure;
                    for (const auto& fence : hip) {
                        if (!fence) { continue; }
                        try {
                            fence();
                        } catch (...) {
                            if (!first_failure) { first_failure = std::current_exception(); }
                        }
                    }
                    if (first_failure) { std::rethrow_exception(first_failure); }
                };
            }
#endif
        } catch (...) {
            // Join all queued copies before unwinding releases the staging slot. A failed
            // CUDA synchronization is fatal and CUDA_CHECK reports it before aborting.
            CUDA_CHECK(cudaStreamSynchronize(stream));
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
            for (std::size_t i = 0; i < helper_count_; ++i) {
                if (uploaded[i]) { bank_helpers[i]->settle_upload(); }
            }
#endif
            throw;
        }
        return cuda;
    };
    static_cast<void>(reader.stream(ranges, staging->slots(), consume));
    CUDA_CHECK(cudaStreamSynchronize(stream));
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (helpers != nullptr) { helpers->finish_upload(); }
#endif

    std::vector<std::int64_t> words(records, 0);
    for (std::size_t record = 0; record < records; ++record) {
        if (address[record] != nullptr) {
            words[record] =
                static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(address[record]));
        }
    }
    std::array<std::size_t, kLayers> table_offsets{};
    std::size_t dspark_offset = target_records;
    if (files.expanded()) {
        // CUDA record table bases are 16-byte aligned. Only the address table has padding;
        // the encoded records, mirrors, and host placement always use compact offsets.
        std::vector<std::int64_t> aligned;
        aligned.reserve(records + kLayers);
        for (std::size_t layer = 0; layer < files.active.size(); ++layer) {
            const auto& active   = files.active[layer];
            table_offsets[layer] = aligned.size();
            const auto first     = words.begin() + active.active_offset;
            aligned.insert(aligned.end(), first,
                           first + static_cast<std::ptrdiff_t>(active.records.size()));
            if (aligned.size() % 2 != 0) { aligned.push_back(0); }
        }
        dspark_offset = aligned.size();
        aligned.insert(aligned.end(), words.begin() + static_cast<std::ptrdiff_t>(target_records),
                       words.end());
        words = std::move(aligned);
    } else {
        for (std::size_t layer = 0; layer < files.active.size(); ++layer) {
            table_offsets[layer] = static_cast<std::size_t>(files.active[layer].active_offset);
        }
    }
    addresses_ = DeviceBuffer(words.size() * sizeof(std::int64_t));
    addresses_.copy_from_host(words.data(), addresses_.bytes);
    if (dspark) {
        auto& tables = dspark_tables_.emplace();
        for (std::int32_t stage = 0; stage < kDsparkStages; ++stage) {
            tables.at(static_cast<std::size_t>(stage)) = ops::IqExpertTable{
                .records = Tensor(static_cast<std::int64_t*>(addresses_.p) +
                                      static_cast<std::ptrdiff_t>(dspark_offset) +
                                      static_cast<std::ptrdiff_t>(stage) * kDsparkExperts,
                                  DType::I64, {kDsparkExperts}),
                .codecs  = kDsparkCodecs,
                .routing = ops::IqExpertRouting::Dspark,
            };
        }
    }
    const auto upload_mask = [](const ExpertOwnership::Masks& mask) {
        DeviceBuffer buffer(sizeof(mask));
        buffer.copy_from_host(mask.data(), sizeof(mask));
        return buffer;
    };
    local_experts_ = upload_mask(ownership.local);
    if (std::ranges::any_of(has_native, std::identity{})) {
        native_experts_ = upload_mask(upload_plan.native);
    }
    if (adaptive_pair || primary_mirrors_ || plan_.mirror_bytes[0] != 0 ||
        plan_.mirror_bytes[1] != 0) {
        eligibility_ = DeviceBuffer(sizeof(ownership.eligibility));
        eligibility_.copy_from_host(ownership.eligibility.data(), sizeof(ownership.eligibility));
    }
    prefill_schedules_ = prefill_schedules(ownership);
    if (helper_count_ == kMaxExpertHelpers) {
        for (std::size_t i = 0; i < helper_count_; ++i) {
            helper_excluded_[i] = upload_mask(ownership.banks[i].excluded);
        }
    }
    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        tables_.at(static_cast<std::size_t>(layer)) = ops::IqExpertTable{
            .records =
                Tensor(static_cast<std::int64_t*>(addresses_.p) + table_offsets[layer], DType::I64,
                       {static_cast<std::int32_t>(files.active[layer].records.size())}),
            .codecs = expert_codecs(layer),
            .native = has_native[static_cast<std::size_t>(layer)]
                          ? Tensor(static_cast<std::int32_t*>(native_experts_.p) +
                                       static_cast<std::size_t>(layer) * kMaskStrideWords,
                                   DType::I32, {ops::kIqExpertMaskWords})
                          : Tensor{},
        };
    }
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (files.mixed_layers) {
        const auto dispatch =
            plan_mixed_dispatch(files, plan_, std::get<ExpertHelperStartup>(placement).pair_model);
        row_codecs_     = DeviceBuffer(dispatch.tags.size() * sizeof(dispatch.tags[0]));
        row_read_costs_ = DeviceBuffer(dispatch.service_ns.size() * sizeof(dispatch.service_ns[0]));
        for (std::size_t layer = 0; layer < tables_.size(); ++layer) {
            const auto base   = layer * kWideRouterStride;
            const auto& entry = dispatch.layers[layer];
            auto& table       = tables_[layer];
            if (entry.mixed) {
                table.row_codecs       = Tensor(static_cast<std::int32_t*>(row_codecs_.p) + base,
                                                DType::I32, {table.records.ne[0]});
                table.slots            = dispatch.slots;
                table.gate_up_eligible = entry.gate_up;
                table.down_eligible    = entry.down;
                table.native           = {};
            } else {
                table.codecs = entry.codecs;
                if (!entry.native) { table.native = {}; }
            }
            pair_costs_[layer] = entry.cost;
            pair_costs_[layer].mixed_record_ns =
                static_cast<const std::uint32_t*>(row_read_costs_.p) + 3 * base;
        }
        row_codecs_.copy_from_host(dispatch.tags.data(), row_codecs_.bytes);
        row_read_costs_.copy_from_host(dispatch.service_ns.data(), row_read_costs_.bytes);
    }
#endif
    if (primary_mirrors_ || adaptive_pair) {
        eligibility_shadow_ = ownership.eligibility;
        table_shadow_.assign(words.begin(), words.begin() + static_cast<std::ptrdiff_t>(kRecords));
        local_shadow_.assign(ownership.local.begin(), ownership.local.end());
    }
    if (!adaptive) {
        checksums_ = std::move(part_checksums);
        return;
    }

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (adaptive_pair) {
        checksums_        = std::move(part_checksums);
        pair_spare_bytes_ = spare_bytes;
        pair_spare_base_[0] =
            reinterpret_cast<std::uint64_t>(device_records_.p) + plan_.device_bytes;
        std::array<std::vector<std::uint64_t>, kMaxExpertHelpers> banks;
        for (std::size_t i = 0; i < banks.size(); ++i) {
            pair_spare_base_[i + 1] = bank_helpers[i]->iq_spare_address();
            banks[i]                = bank_helpers[i]->bank_addresses();
        }
        pair_records_.reserve(kRecords);
        for (std::size_t r = 0; r < kRecords; ++r) {
            const auto bank = helper_bank(plan_.tiers[r]);
            pair_records_.push_back(
                {.owner     = bank ? static_cast<PairSide>(*bank + 1) : PairSide::Primary,
                 .addresses = {bank ? 0 : reinterpret_cast<std::uint64_t>(address[r]), banks[0][r],
                               banks[1][r]},
                 .flex      = false});
        }
        return;
    }
    // The durable residency: P slots at the device records' addresses, H slots at the bank's,
    // RAM slots at the tail records' (the mapped address is the pinned host address, which the
    // table already stores) and the slack's, all by class.
    const auto bytes_of_class = class_bytes();
    eo::ExpertDirectory::Pools pools;
    for (auto& location : pools) { location.resize(kExpertClassPairs.size()); }
    const std::vector<std::uint64_t> bank =
        helpers != nullptr ? helpers->hot().bank_addresses() : std::vector<std::uint64_t>();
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
        case ExpertTier::ColdHelper:
            throw std::logic_error("expert placement: a cold slot entered legacy residency");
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
    local_shadow_.assign(ownership.local.begin(), ownership.local.end());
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

bool ExpertPlacement::host_resident(std::int32_t record) const {
    if (directory_) { return directory_->location(record) == eo::ExpertLocation::Ram; }
    return plan_.tiers.at(static_cast<std::size_t>(record)) == ExpertTier::Host;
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
        std::uint32_t& word =
            local_shadow_[layer * ExpertOwnership::kMaskStrideWords + expert / 32];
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

void ExpertPlacement::set_primary_mirrors(std::span<const PrimaryMirrorEdit> edits,
                                          cudaStream_t stream) {
    if (!primary_mirrors_ || edits.empty()) {
        throw std::logic_error("expert placement: primary mirror update without flex slots");
    }
    auto table       = table_shadow_;
    auto eligibility = eligibility_shadow_;
    for (const auto& edit : edits) {
        const auto r      = edit.record;
        const auto bank   = helper_bank(plan_.tiers.at(r));
        const auto word   = eligibility_word(r, ops::kIqPairPrimaryCopyPlane);
        const auto bit    = 1U << (r % 32);
        const auto before = reinterpret_cast<std::uintptr_t>(edit.before);
        const auto after  = reinterpret_cast<std::uintptr_t>(edit.after);
        if (!bank || (eligibility[eligibility_word(r, *bank)] & bit) == 0 ||
            (local_shadow_[(r / kExperts) * kMaskStrideWords + (r % kExperts) / 32] & bit) != 0 ||
            (edit.before == nullptr) == (edit.after == nullptr) ||
            after % ops::kIqRecordAlignment != 0 || primary_mirrors_->address(r) != edit.before ||
            table[r] != static_cast<std::int64_t>(before) ||
            ((eligibility[word] & bit) != 0) != (edit.before != nullptr)) {
            throw eo::ExpertMoveError("expert placement: primary mirror pre-state at record " +
                                      std::to_string(r));
        }
        table[r] = static_cast<std::int64_t>(after);
        eligibility[word] ^= bit;
    }
    // Graphs keep both addresses. Only the flex entries and the primary-copy bits change;
    // complete both writes before any forward or reuse of a retired address.
    CUDA_CHECK(cudaMemcpyAsync(addresses_.p, table.data(), table.size() * sizeof(std::int64_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(eligibility_.p, eligibility.data(), sizeof(eligibility),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    table_shadow_.swap(table);
    eligibility_shadow_ = eligibility;
}

std::array<std::size_t, kExpertClassPairs.size()> ExpertPlacement::pair_class_bytes() {
    return class_bytes();
}

std::uint64_t ExpertPlacement::pair_spare_base(PairSide side) const {
    return pair_spare_base_.at(static_cast<std::size_t>(side));
}

void ExpertPlacement::retain_primary_on_teardown() noexcept { device_records_.p = nullptr; }

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
void ExpertPlacement::publish_pair(std::vector<PairRecord> next, eo::ExpertHelperSet& helpers,
                                   cudaStream_t stream) {
    if (pair_records_.size() != kRecords || next.size() != kRecords) {
        throw std::logic_error("expert placement: publication needs a complete IQ pair map");
    }
    verify_tables(stream);
    auto plan  = plan_;
    auto table = table_shadow_;
    std::array<std::vector<std::uint64_t>, kMaxExpertHelpers> before, after;
    std::array<std::pair<std::size_t, FlexMirrorRecord>, 2> rebinds{};
    std::size_t rebind_count = 0;
    for (auto& mask : plan.mirrors) { mask.resize(kRecords); }
    for (std::size_t r = 0; r < kRecords; ++r) {
        const auto& entry = next[r];
        const auto side   = static_cast<std::size_t>(entry.owner);
        const auto layer  = static_cast<std::int32_t>(r / kExperts);
        auto* flex        = primary_mirrors_ ? primary_mirrors_->address(r) : nullptr;
        if (entry.addresses.at(side) == 0 || (flex != nullptr && side == 0)) {
            throw eo::ExpertMoveError(
                "expert placement: invalid durable copy in IQ pair transaction");
        }
        plan.tiers[r] = side == 0 ? ExpertTier::Device
                                  : (side == 1 ? ExpertTier::Helper : ExpertTier::ColdHelper);
        if (entry.owner != pair_records_[r].owner && primary_mirrors_) {
            if (flex || primary_mirrors_->refilling() || rebind_count == rebinds.size()) {
                throw eo::ExpertMoveError("expert placement: invalid IQ pair flex rebind");
            }
            rebinds[rebind_count++] = {
                r,
                {expert_record_class(layer),
                 side == 0 ? 0 : static_cast<std::size_t>(record_bytes(layer)), side == 2}};
        }
        table[r] = static_cast<std::int64_t>(flex ? reinterpret_cast<std::uint64_t>(flex)
                                                  : entry.addresses[0]);
        for (std::size_t bank = 0; bank < helpers.size(); ++bank) {
            before[bank].push_back(pair_records_[r].addresses[bank + 1]);
            after[bank].push_back(entry.addresses[bank + 1]);
            plan.mirrors[bank][r] = side != bank + 1 && after[bank].back() != 0;
        }
    }
    auto ownership = expert_ownership(plan, helpers.size());
    if (prefill_schedules(ownership) != prefill_schedules_) {
        throw eo::ExpertMoveError("expert placement: IQ pair movement changed prefill tickets");
    }
    for (std::size_t r = 0; r < kRecords; ++r) {
        if (primary_mirrors_ && primary_mirrors_->address(r)) {
            ownership.eligibility[eligibility_word(r, ops::kIqPairPrimaryCopyPlane)] |= 1U
                                                                                        << (r % 32);
        }
    }
    for (std::size_t bank = 0; bank < helpers.size(); ++bank) {
        auto& helper = helpers.helper(static_cast<eo::ExpertHelperRole>(bank));
        helper.verify_iq_bank_update(before[bank], after[bank]);
    }
    // All three pre-states are valid. Rebind future flex candidates before the first table
    // write; a failure after that point poisons execution, rather than rolling back a device.
    for (const auto& [record, replacement] : std::span(rebinds).first(rebind_count)) {
        primary_mirrors_->rebind_unmirrored(record, replacement);
    }
    for (std::size_t bank = 0; bank < helpers.size(); ++bank) {
        auto& helper = helpers.helper(static_cast<eo::ExpertHelperRole>(bank));
        helper.publish_iq_bank(before[bank], after[bank]);
    }
    // Stable addresses; the worker cannot enter a forward until both helpers and CUDA settle.
    CUDA_CHECK(cudaMemcpyAsync(addresses_.p, table.data(), table.size() * sizeof(std::int64_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(local_experts_.p, ownership.local.data(), sizeof(ownership.local),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(eligibility_.p, ownership.eligibility.data(),
                               sizeof(ownership.eligibility), cudaMemcpyHostToDevice, stream));
    for (std::size_t bank = 0; bank < helpers.size(); ++bank) {
        const auto& masks = ownership.banks[bank].excluded;
        CUDA_CHECK(cudaMemcpyAsync(helper_excluded_[bank].p, masks.data(), sizeof(masks),
                                   cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    pair_records_ = std::move(next);
    plan_         = std::move(plan);
    table_shadow_ = std::move(table);
    local_shadow_.assign(ownership.local.begin(), ownership.local.end());
    eligibility_shadow_ = ownership.eligibility;
}
#endif

void ExpertPlacement::verify_tables(cudaStream_t stream) const {
    const auto* directory = directory_ ? &*directory_ : nullptr;
    const bool mirrored   = primary_mirrors_ || !pair_records_.empty();
    if (!directory && !mirrored) {
        throw std::logic_error("expert placement: no changing placement to verify");
    }
    std::vector<std::int64_t> table(kRecords);
    std::vector<std::uint32_t> local(local_shadow_.size());
    CUDA_CHECK(cudaMemcpyAsync(table.data(), addresses_.p, table.size() * sizeof(std::int64_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(local.data(), local_experts_.p, local.size() * sizeof(std::uint32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (mirrored) {
        ExpertOwnership::Eligibility eligibility;
        CUDA_CHECK(cudaMemcpyAsync(eligibility.data(), eligibility_.p, sizeof(eligibility),
                                   cudaMemcpyDeviceToHost, stream));
        const auto owners = expert_ownership(plan_, helper_count_);
        std::array<ExpertOwnership::Masks, kMaxExpertHelpers> excluded{};
        for (std::size_t bank = 0; bank < helper_count_ && helper_count_ == kMaxExpertHelpers;
             ++bank) {
            CUDA_CHECK(cudaMemcpyAsync(excluded[bank].data(), helper_excluded_[bank].p,
                                       sizeof(excluded[bank]), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (table != table_shadow_ || local != local_shadow_ ||
            eligibility != eligibility_shadow_) {
            throw eo::ExpertMoveError(
                "expert placement: primary tables differ from placement shadows");
        }
        for (std::size_t bank = 0; bank < helper_count_ && helper_count_ == kMaxExpertHelpers;
             ++bank) {
            if (excluded[bank] != owners.banks[bank].excluded) {
                throw eo::ExpertMoveError("expert placement: helper exclusion mask mismatch");
            }
        }
        auto expected = owners.eligibility;
        for (std::size_t r = 0; r < kRecords; ++r) {
            const auto address = primary_mirrors_ ? primary_mirrors_->address(r) : nullptr;
            if (address != nullptr) {
                expected[eligibility_word(r, ops::kIqPairPrimaryCopyPlane)] |= 1U << (r % 32);
            }
            if (helper_bank(plan_.tiers[r]) &&
                table[r] != static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(address))) {
                throw eo::ExpertMoveError("expert placement: primary mirror directory mismatch");
            }
        }
        if (eligibility != expected) {
            throw eo::ExpertMoveError("expert placement: live eligibility differs from ownership");
        }
        return;
    }
    std::vector<std::uint32_t> want(local.size(), 0);
    for (std::int32_t code = 0; code < directory->records(); ++code) {
        const eo::ExpertSlotId id = directory->slot_of(code);
        const bool helper         = id.location == eo::ExpertLocation::Helper;
        const auto at             = static_cast<std::size_t>(code);
        if (table[at] != (helper ? 0 : static_cast<std::int64_t>(directory->slot(id).address))) {
            throw eo::ExpertMoveError("expert placement: record " + std::to_string(code) +
                                      " has a table entry other than the directory's");
        }
        if (!helper) {
            want[(at / kExperts) * ExpertOwnership::kMaskStrideWords + (at % kExperts) / 32] |=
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

namespace {
Tensor layer_mask(const DeviceBuffer& buffer, std::int32_t layer) {
    if (layer < 0 || layer >= kLayers) {
        throw std::invalid_argument("expert placement: layer outside the model");
    }
    return Tensor(static_cast<std::uint32_t*>(buffer.p) +
                      static_cast<std::ptrdiff_t>(layer) * kMaskStrideWords,
                  DType::I32, {ops::kIqExpertMaskWords});
}
} // namespace

Tensor ExpertPlacement::local_experts(std::int32_t layer) const {
    return layer_mask(local_experts_, layer);
}

Tensor ExpertPlacement::helper_excluded(std::size_t bank, std::int32_t layer) const {
    if (helper_count_ != 2) { throw std::logic_error("expert placement: no helper pair"); }
    return layer_mask(helper_excluded_.at(bank), layer);
}

bool ExpertPlacement::has_active_mirrors() const noexcept {
    return plan_.mirror_bytes[0] != 0 || plan_.mirror_bytes[1] != 0 ||
           (primary_mirrors_ && primary_mirrors_->published() != 0);
}

Tensor ExpertPlacement::mirror_eligibility(std::int32_t layer) const {
    if (eligibility_.p == nullptr) { return {}; }
    if (layer < 0 || layer >= kLayers) {
        throw std::out_of_range("expert placement: mirror eligibility layer");
    }
    constexpr auto row_words = ops::kIqPairMaskStrideWords * ops::kIqPairEligibilityPlanes;
    return Tensor(static_cast<std::int32_t*>(eligibility_.p) + std::ptrdiff_t{layer} * row_words,
                  DType::I32, {ops::kIqPairMaskStrideWords, ops::kIqPairEligibilityPlanes});
}

std::optional<ExpertPlacement::PrefillTicket>
ExpertPlacement::prefill_ticket(LayerSpan span, eo::ExpertHelperRole role,
                                std::int32_t layer) const {
    const auto bank = static_cast<std::size_t>(role);
    if (bank >= helper_count_) { throw std::out_of_range("expert placement: prefill bank"); }
    const auto& requests = prefill_schedules_.at(static_cast<std::size_t>(span)).requests[bank];
    const std::int32_t request = requests.at(static_cast<std::size_t>(layer));
    if (request == PrefillSchedule::kNoRequest) { return std::nullopt; }
    return PrefillTicket{.role    = role,
                         .request = static_cast<std::uint32_t>(request),
                         .layer   = static_cast<std::uint32_t>(layer)};
}

} // namespace ninfer::targets::deepseek_v4_1_flash
