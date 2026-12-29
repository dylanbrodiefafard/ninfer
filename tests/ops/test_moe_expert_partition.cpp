// Expert partitioning and its joined residual injection against exact oracles written from their
// contracts (ninfer/ops/moe_expert_partition.h).
//
// The partition is an exact selection and copy: routed_local, compact_map, the count, every
// compact column below N and the untouched columns at and above N (poisoned beforehand) are
// compared bit for bit. Its local set is the static bitset united with the experts whose expert
// table entry differs from their host record (mirrors); cases vary both, also between graph
// replays, and pass the mirror slot count the cache would hold (the resident experts outside the
// static set), so a count of zero takes the static path, or pass no mirrors at all. With mirrors,
// the side word selects the primary (the union) or the helper (the static set alone), also
// changed between graph replays. The
// join is one FP32 addition followed by one BF16 round-to-nearest-even; the oracle performs that
// host FP32 addition and rounds it with the test's own RNE, so the comparison is exact. Its inputs
// include round-half ties in both directions and signed zeros. The partition runs at both hidden
// widths with a helper split, and moe_expert_join (Nano) has the same exact oracle: FP32 additions
// in helper order, then one BF16 rounding.
#include "core/device.h"
#include "ninfer/ops/moe_expert_cache.h"
#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/moe_expert_partition.h"
#include "ninfer/ops/moe_expert_record.h"
#include "ninfer/ops/rmsnorm.h"
#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kHidden          = ops::kMoeHidden;
constexpr int kNanoHidden      = ops::kNanoMoe.hidden;
constexpr int kRoutes          = ops::kMoeHelperRoutesPerToken;
constexpr int kExperts         = ops::kMoeHelperExperts;
constexpr int kCapacity        = ops::kMoeHelperMaxTokens;
constexpr std::uint8_t kPoison = 0x5a;

// Share of local experts: every expert local (N = 0), none, half, or nine in ten.
enum class Locality : std::uint8_t { All, None, Half, Most };

const char* name(Locality locality) {
    switch (locality) {
    case Locality::All:
        return "all-local";
    case Locality::None:
        return "none-local";
    case Locality::Half:
        return "half-local";
    case Locality::Most:
        return "most-local";
    }
    return "?";
}

std::vector<bool> make_locality(Locality locality, std::mt19937& rng) {
    const double share = locality == Locality::All    ? 1.0
                         : locality == Locality::None ? 0.0
                         : locality == Locality::Half ? 0.5
                                                      : 0.9;
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<bool> local(kExperts);
    for (std::size_t e = 0; e < local.size(); ++e) { local[e] = unit(rng) < share; }
    return local;
}

// Whether the partition receives the cache's mirror state (MoePartitionMirrors) or none, and with
// it the side of the round's mirrored routes.
enum class MirrorArgument : std::uint8_t { Absent, PrimarySide, HelperSide };

const char* name(MirrorArgument argument) {
    switch (argument) {
    case MirrorArgument::Absent:
        return "without mirrors";
    case MirrorArgument::PrimarySide:
        return "primary side";
    case MirrorArgument::HelperSide:
        return "helper side";
    }
    return "?";
}

std::vector<std::int32_t> side_word(MirrorArgument argument) {
    return {static_cast<std::int32_t>(argument == MirrorArgument::HelperSide
                                          ? ops::MoeMirrorSide::Helper0
                                          : ops::MoeMirrorSide::Primary)};
}

// The local set the partition uses: the static bitset, united with the resident experts when the
// mirrors are given and their side is the primary.
std::vector<bool> routed_local(const std::vector<bool>& local, const std::vector<bool>& resident,
                               MirrorArgument argument) {
    if (argument != MirrorArgument::PrimarySide) { return local; }
    std::vector<bool> routed(kExperts);
    for (std::size_t e = 0; e < routed.size(); ++e) { routed[e] = local[e] || resident[e]; }
    return routed;
}

// The layer's host column: distinct 256-byte aligned record addresses with codec bits of both
// kinds; the resident column names a different (slot) address for every resident expert.
std::vector<std::int64_t> host_column() {
    std::vector<std::int64_t> column(kExperts);
    for (std::size_t e = 0; e < column.size(); ++e) {
        column[e] = static_cast<std::int64_t>(((e + 1) << 20) | (e % 3 == 0 ? 1U : 0U));
    }
    return column;
}

std::vector<std::int64_t> resident_column(const std::vector<bool>& resident) {
    std::vector<std::int64_t> column = host_column();
    for (std::size_t e = 0; e < column.size(); ++e) {
        if (resident[e]) {
            column[e] = static_cast<std::int64_t>(((e + 1) << 12) | (column[e] & 1));
        }
    }
    return column;
}

// The cache's mirror activity for this residency: placement closed and, as the slot count, the
// resident experts outside the static set (the mirrors).
std::vector<std::int32_t> activity_words(const std::vector<bool>& local,
                                         const std::vector<bool>& resident) {
    std::vector<std::int32_t> activity(ops::kMoeMirrorActivityEntries, 0);
    for (std::size_t e = 0; e < local.size(); ++e) {
        if (resident[e] && !local[e]) { ++activity[ops::kMoeMirrorSlots]; }
    }
    return activity;
}

std::vector<std::int32_t> locality_words(const std::vector<bool>& local) {
    std::vector<std::uint32_t> words(ops::kMoeExpertMaskWords, 0);
    for (std::size_t e = 0; e < local.size(); ++e) {
        if (local[e]) { words[e / 32] |= 1U << (e % 32); }
    }
    std::vector<std::int32_t> bits(words.size());
    std::memcpy(bits.data(), words.data(), words.size() * sizeof(std::uint32_t));
    return bits;
}

struct RoundInputs {
    int hidden;
    std::vector<std::uint16_t> x;  // BF16 bits [T][hidden]
    std::vector<std::int32_t> ids; // [T][10], ten distinct ids per token
    std::vector<float> weights;    // [T][10]
};

RoundInputs make_round(int tokens, int hidden, std::mt19937& rng) {
    const auto extent = static_cast<std::size_t>(tokens);
    RoundInputs in{hidden, std::vector<std::uint16_t>(extent * static_cast<std::size_t>(hidden)),
                   std::vector<std::int32_t>(extent * kRoutes),
                   std::vector<float>(extent * kRoutes)};
    std::uniform_int_distribution<int> bits(0, 0xffff);
    for (auto& value : in.x) { value = static_cast<std::uint16_t>(bits(rng)); }
    std::uniform_int_distribution<int> expert(0, kExperts - 1);
    std::uniform_real_distribution<float> weight(0.0F, 1.0F);
    for (std::size_t t = 0; t < extent; ++t) {
        for (int j = 0; j < kRoutes; ++j) {
            std::int32_t id = 0;
            bool repeated   = true;
            while (repeated) {
                id       = expert(rng);
                repeated = false;
                for (int i = 0; i < j; ++i) { repeated |= in.ids[t * kRoutes + i] == id; }
            }
            in.ids[t * kRoutes + j]     = id;
            in.weights[t * kRoutes + j] = weight(rng);
        }
    }
    return in;
}

// The partition contract evaluated on the host. Compact columns at and above N keep kPoison.
struct Partition {
    std::vector<std::int32_t> map;
    std::int32_t count = 0;
    std::vector<std::uint8_t> x, ids,
        weights; // raw bytes of [C][hidden] BF16, [C][10] I32 and FP32
};

Partition oracle_partition(const RoundInputs& in, int tokens, const std::vector<bool>& local) {
    const auto row_bytes = static_cast<std::size_t>(in.hidden) * sizeof(std::uint16_t);
    Partition out{std::vector<std::int32_t>(static_cast<std::size_t>(tokens), -1), 0,
                  std::vector<std::uint8_t>(std::size_t{kCapacity} * row_bytes, kPoison),
                  std::vector<std::uint8_t>(std::size_t{kCapacity} * kRoutes * 4, kPoison),
                  std::vector<std::uint8_t>(std::size_t{kCapacity} * kRoutes * 4, kPoison)};
    for (int t = 0; t < tokens; ++t) {
        const auto row = static_cast<std::size_t>(t) * kRoutes;
        bool helper    = false;
        for (int j = 0; j < kRoutes; ++j) {
            helper |= !local[static_cast<std::size_t>(in.ids[row + j])];
        }
        if (!helper) { continue; }
        const auto r                         = static_cast<std::size_t>(out.count++);
        out.map[static_cast<std::size_t>(t)] = static_cast<std::int32_t>(r);
        std::memcpy(out.x.data() + r * row_bytes,
                    in.x.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(in.hidden),
                    row_bytes);
        for (int j = 0; j < kRoutes; ++j) {
            const std::int32_t id  = in.ids[row + j];
            const bool remote      = !local[static_cast<std::size_t>(id)];
            const std::int32_t cid = remote ? id : ops::kMoeHelperInactiveExpert;
            const float cweight    = remote ? in.weights[row + j] : 0.0F;
            std::memcpy(out.ids.data() + (r * kRoutes + j) * 4, &cid, 4);
            std::memcpy(out.weights.data() + (r * kRoutes + j) * 4, &cweight, 4);
        }
    }
    return out;
}

// Device buffers of one round: inputs, the bitset, the table columns, the mirror activity, the
// side word and the partition outputs at capacity 96.
class PartitionRun {
public:
    PartitionRun(const RoundInputs& in, int tokens, const std::vector<bool>& local,
                 const std::vector<bool>& resident, MirrorArgument argument)
        : hidden_(in.hidden), tokens_(tokens), argument_(argument), x_(to_device(in.x)),
          ids_(to_device(in.ids)), weights_(to_device(in.weights)),
          mask_(to_device(locality_words(local))),
          expert_ptr_(to_device(resident_column(resident))), host_ptr_(to_device(host_column())),
          activity_(to_device(activity_words(local, resident))),
          side_(to_device(side_word(argument))), routed_local_(ops::kMoeExpertMaskWords * 4),
          map_(static_cast<std::size_t>(tokens) * 4), count_(4),
          compact_x_(std::size_t{kCapacity} * static_cast<std::size_t>(in.hidden) * 2),
          compact_ids_(std::size_t{kCapacity} * kRoutes * 4),
          compact_weights_(std::size_t{kCapacity} * kRoutes * 4) {}

    // New contents for a replay of the captured call: `argument` may change the side word but not
    // whether the mirrors are given, which capture fixed.
    void upload(const RoundInputs& in, const std::vector<bool>& local,
                const std::vector<bool>& resident, MirrorArgument argument) {
        if ((argument == MirrorArgument::Absent) != (argument_ == MirrorArgument::Absent)) {
            throw std::logic_error("a replay cannot add or remove the mirror argument");
        }
        argument_                            = argument;
        const std::vector<std::int32_t> side = side_word(argument);
        side_.copy_from_host(side.data(), side_.bytes);
        x_.copy_from_host(in.x.data(), x_.bytes);
        ids_.copy_from_host(in.ids.data(), ids_.bytes);
        weights_.copy_from_host(in.weights.data(), weights_.bytes);
        const std::vector<std::int32_t> words = locality_words(local);
        mask_.copy_from_host(words.data(), mask_.bytes);
        const std::vector<std::int64_t> column = resident_column(resident);
        expert_ptr_.copy_from_host(column.data(), expert_ptr_.bytes);
        const std::vector<std::int32_t> activity = activity_words(local, resident);
        activity_.copy_from_host(activity.data(), activity_.bytes);
    }

    void poison() {
        routed_local_.fill(kPoison);
        map_.fill(kPoison);
        count_.fill(kPoison);
        compact_x_.fill(kPoison);
        compact_ids_.fill(kPoison);
        compact_weights_.fill(kPoison);
    }

    void invoke(cudaStream_t stream) {
        const Tensor x(x_.p, DType::BF16, {hidden_, tokens_});
        const Tensor ids(ids_.p, DType::I32, {kRoutes, tokens_});
        const Tensor weights(weights_.p, DType::FP32, {kRoutes, tokens_});
        const Tensor mask(mask_.p, DType::I32, {ops::kMoeExpertMaskWords});
        const ops::MoePartitionMirrors mirrors{
            .expert_ptr = Tensor(expert_ptr_.p, DType::I64, {kExperts}),
            .host_ptr   = Tensor(host_ptr_.p, DType::I64, {kExperts}),
            .activity   = Tensor(activity_.p, DType::I32, {ops::kMoeMirrorActivityEntries}),
            .side       = Tensor(side_.p, DType::I32, {1})};
        Tensor routed(routed_local_.data(), DType::I32, {ops::kMoeExpertMaskWords});
        Tensor map(map_.data(), DType::I32, {tokens_});
        Tensor count(count_.data(), DType::I32, {1});
        Tensor cx(compact_x_.data(), DType::BF16, {hidden_, kCapacity});
        Tensor cids(compact_ids_.data(), DType::I32, {kRoutes, kCapacity});
        Tensor cweights(compact_weights_.data(), DType::FP32, {kRoutes, kCapacity});
        ops::moe_expert_partition(x, ids, weights, mask,
                                  argument_ != MirrorArgument::Absent ? &mirrors : nullptr, routed,
                                  map, count, cx, cids, cweights, stream);
    }

    int verify(const std::string& label, const Partition& want,
               const std::vector<bool>& routed) const {
        int failures = 0;
        failures +=
            verify_exact((label + " routed_local").c_str(),
                         from_device<std::int32_t>(routed_local_.data(), ops::kMoeExpertMaskWords),
                         locality_words(routed));
        failures += verify_exact((label + " compact_map").c_str(),
                                 from_device<std::int32_t>(map_.data(), want.map.size()), want.map);
        failures += verify_exact((label + " compact_count").c_str(),
                                 from_device<std::int32_t>(count_.data(), 1),
                                 std::vector<std::int32_t>{want.count});
        failures +=
            verify_exact((label + " compact_x").c_str(),
                         from_device<std::uint8_t>(compact_x_.data(), want.x.size()), want.x);
        failures +=
            verify_exact((label + " compact_ids").c_str(),
                         from_device<std::uint8_t>(compact_ids_.data(), want.ids.size()), want.ids);
        failures += verify_exact(
            (label + " compact_weights").c_str(),
            from_device<std::uint8_t>(compact_weights_.data(), want.weights.size()), want.weights);
        for (const GuardedDeviceBuffer* buffer :
             {&routed_local_, &map_, &count_, &compact_x_, &compact_ids_, &compact_weights_}) {
            failures += buffer->verify_guards(label);
        }
        return failures;
    }

private:
    int hidden_;
    int tokens_;
    MirrorArgument argument_;
    DeviceBuffer x_, ids_, weights_, mask_, expert_ptr_, host_ptr_, activity_, side_;
    GuardedDeviceBuffer routed_local_, map_, count_, compact_x_, compact_ids_, compact_weights_;
};

// `mirrors` is the share of experts resident in a slot, drawn like a locality share over every
// expert (Locality::None: no mirror; a resident static-local expert stays local). Without the
// mirror argument nothing is resident to the Op, and with the helper's side the mirrored routes
// stay remote, so in both cases its local set is the static one.
int partition_case(int tokens, Locality locality, Locality mirrors, MirrorArgument argument,
                   std::uint32_t seed, cudaStream_t stream, int hidden = kHidden) {
    std::mt19937 rng(seed);
    const std::string label = "moe_expert_partition H=" + std::to_string(hidden) +
                              " T=" + std::to_string(tokens) + " " + name(locality) + " resident " +
                              name(mirrors) + " " + name(argument);
    const RoundInputs in    = make_round(tokens, hidden, rng);
    const std::vector<bool> local    = make_locality(locality, rng);
    const std::vector<bool> resident = make_locality(mirrors, rng);
    const std::vector<bool> routed   = routed_local(local, resident, argument);
    PartitionRun run(in, tokens, local, resident, argument);
    run.poison();
    run.invoke(stream);
    cuda_synchronize(stream);
    return run.verify(label, oracle_partition(in, tokens, routed), routed);
}

// One captured partition replayed with new inputs, a new bitset and a new residency with its
// mirror slot count (the mirrors a refill or KV reclaim changes between rounds: none for three
// replays, then some) and, alternately, the primary's and the helper's side word, uploaded before
// each replay.
int partition_graph_case(int tokens, std::uint32_t seed, cudaStream_t stream,
                         int hidden = kHidden) {
    std::mt19937 rng(seed);
    const std::string label =
        "moe_expert_partition graph H=" + std::to_string(hidden) + " T=" + std::to_string(tokens);
    RoundInputs in             = make_round(tokens, hidden, rng);
    std::vector<bool> local    = make_locality(Locality::Half, rng);
    std::vector<bool> resident = make_locality(Locality::Half, rng);
    PartitionRun run(in, tokens, local, resident, MirrorArgument::PrimarySide);
    cudaGraph_t graph = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    run.invoke(stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    cudaGraphExec_t exec           = nullptr;
    const cudaError_t instantiated = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    cuda_check(instantiated, "graph instantiate");
    int failures = 0;
    for (const Locality next : {Locality::Half, Locality::Most, Locality::All, Locality::None}) {
        for (const MirrorArgument side :
             {MirrorArgument::HelperSide, MirrorArgument::PrimarySide}) {
            in       = make_round(tokens, hidden, rng);
            local    = make_locality(next, rng);
            resident = make_locality(next == Locality::None ? Locality::Half : Locality::None, rng);
            const std::vector<bool> routed = routed_local(local, resident, side);
            run.upload(in, local, resident, side);
            run.poison();
            cuda_check(cudaGraphLaunch(exec, stream), "graph launch");
            cuda_synchronize(stream);
            failures += run.verify(label + " " + name(next) + " " + name(side),
                                   oracle_partition(in, tokens, routed), routed);
        }
    }
    cudaGraphExecDestroy(exec);
    return failures;
}

float from_bits(std::uint32_t bits) {
    float value = 0.0F;
    std::memcpy(&value, &bits, 4);
    return value;
}

std::uint32_t to_bits(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    return bits;
}

// The join contract on the host: one FP32 addition, then BF16 round-to-nearest-even.
std::vector<std::uint16_t> oracle_join(const std::vector<float>& partial,
                                       const std::vector<std::int32_t>& map,
                                       const std::vector<std::uint16_t>& helper) {
    std::vector<std::uint16_t> y(partial.size());
    for (std::size_t t = 0; t < map.size(); ++t) {
        for (std::size_t c = 0; c < kHidden; ++c) {
            float sum = partial[t * kHidden + c];
            if (map[t] >= 0) {
                sum += bf16_to_f32(helper[static_cast<std::size_t>(map[t]) * kHidden + c]);
            }
            y[t * kHidden + c] = f32_to_bf16(sum);
        }
    }
    return y;
}

// Join inputs: partial values on the BF16 grid plus random low bits; for a quarter of the
// elements of participating tokens, a BF16-grid partial and a helper of exactly half its BF16 ulp
// (a tie, signs mixed); for non-participating tokens, ties in the partial itself; and signed
// zeros. Helper columns no token maps to hold NaN. compact_map assigns the participating tokens
// distinct columns in a shuffled order, which the contract allows.
int join_case(int tokens, double participating, std::uint32_t seed, cudaStream_t stream) {
    std::mt19937 rng(seed);
    const std::string label = "joined injection T=" + std::to_string(tokens) +
                              " participating=" + std::to_string(participating);
    const auto extent       = static_cast<std::size_t>(tokens);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<std::int32_t> map(extent, -1);
    std::vector<std::int32_t> columns;
    for (std::size_t t = 0; t < extent; ++t) {
        if (unit(rng) < participating) { columns.push_back(static_cast<std::int32_t>(t)); }
    }
    std::vector<std::int32_t> order = columns;
    std::shuffle(order.begin(), order.end(), rng);
    for (std::size_t i = 0; i < order.size(); ++i) {
        map[static_cast<std::size_t>(order[i])] = static_cast<std::int32_t>(i);
    }
    // Model the BF16 wire representation. The exact join oracle consumes these represented
    // values; unused columns hold BF16 NaNs so accidental reads show in the output.
    std::vector<std::uint16_t> helper(std::size_t{kCapacity} * kHidden, 0x7fc0U);
    std::vector<float> partial(extent * kHidden);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_int_distribution<std::uint32_t> low(0, 0xffff);
    for (std::size_t t = 0; t < extent; ++t) {
        const std::int32_t column = map[t];
        for (std::size_t c = 0; c < kHidden; ++c) {
            const float base  = bf16_to_f32(f32_to_bf16(normal(rng)));
            const double roll = unit(rng);
            float p           = from_bits(to_bits(base) | low(rng));
            float h           = normal(rng);
            if (roll < 0.25) {
                // A tie: half a BF16 ulp of base, exact in FP32 (2^-8 of base's binade).
                const int exponent = std::ilogb(base);
                const float half   = std::ldexp(1.0F, exponent - 8);
                p                  = base;
                h                  = (low(rng) & 1U) != 0 ? half : -half;
                if (column < 0) { p = from_bits(to_bits(base) | 0x8000U); }
            } else if (roll < 0.27) {
                p = (low(rng) & 1U) != 0 ? -0.0F : 0.0F;
                h = (low(rng) & 1U) != 0 ? -0.0F : 0.0F;
            }
            if (c == 0) { p = h = -0.0F; }
            partial[t * kHidden + c] = p;
            if (column >= 0) {
                helper[static_cast<std::size_t>(column) * kHidden + c] = f32_to_bf16(h);
            }
        }
    }
    const DeviceBuffer partial_device = to_device(partial);
    const DeviceBuffer map_device     = to_device(map);
    const DeviceBuffer helper_device  = to_device(helper);
    constexpr auto streams            = ops::kHyperConnectionStreams;
    const auto words                  = extent * kHidden * streams;
    std::vector<std::uint16_t> residual(words);
    for (auto& bits : residual) { bits = f32_to_bf16(normal(rng)); }
    std::vector<float> scales(extent * streams);
    const auto joined = oracle_join(partial, map, helper);
    std::vector<std::uint16_t> expected(words);
    for (std::size_t t = 0; t < extent; ++t) {
        for (int i = 0; i < streams; ++i) {
            const auto s = t * streams + static_cast<std::size_t>(i);
            scales[s] = 0.25F * static_cast<float>(i + 1) + 0.125F * static_cast<float>(unit(rng));
            for (std::size_t c = 0; c < kHidden; ++c) {
                const auto j = s * kHidden + c;
                // A negative-zero residual makes the join's negative zero observable.
                if (c == 0) { residual[j] = 0x8000U; }
                expected[j] = f32_to_bf16(std::fma(scales[s], bf16_to_f32(joined[t * kHidden + c]),
                                                   bf16_to_f32(residual[j])));
            }
        }
    }
    const auto r     = to_device(residual);
    const auto scale = to_device(scales);
    GuardedDeviceBuffer y(words * sizeof(std::uint16_t));
    y.fill(0xff);
    const Tensor partial_view(partial_device.p, DType::FP32, {kHidden, tokens});
    const Tensor map_view(map_device.p, DType::I32, {tokens});
    const Tensor helper_view(helper_device.p, DType::BF16, {kHidden, kCapacity});
    const Tensor scale_view(scale.p, DType::FP32, {streams, tokens});
    Tensor y_view(y.data(), DType::BF16, {kHidden, streams, tokens});
    ops::hyper_connection_inject_joined(Tensor(r.p, DType::BF16, {kHidden, streams, tokens}),
                                        partial_view, map_view, helper_view, scale_view, y_view,
                                        stream);
    cuda_synchronize(stream);
    int failures =
        verify_exact(label.c_str(), from_device<std::uint16_t>(y.data(), words), expected);
    failures += y.verify_guards(label + " y");

    CUDA_CHECK(cudaMemcpyAsync(y.data(), residual.data(), words * sizeof(std::uint16_t),
                               cudaMemcpyHostToDevice, stream));
    ops::hyper_connection_inject_joined(y_view, partial_view, map_view, helper_view, scale_view,
                                        y_view, stream);
    cuda_synchronize(stream);
    failures += verify_exact((label + " in-place").c_str(),
                             from_device<std::uint16_t>(y.data(), words), expected);
    failures += y.verify_guards(label + " in-place y");
    return failures;
}

// moe_expert_prefill_routes: an exact per-entry selection. Entry (j,t) keeps its expert and
// weight bits when the expert is helper-owned, else {-1, +0}.
int prefill_routes_case(int tokens, Locality locality, std::uint32_t seed, cudaStream_t stream) {
    std::mt19937 rng(seed);
    const std::string label =
        std::string("moe_expert_prefill_routes T=") + std::to_string(tokens) + " " + name(locality);
    const auto extent                    = static_cast<std::size_t>(tokens);
    const RoundInputs in                 = make_round(tokens, kHidden, rng);
    const std::vector<bool> local        = make_locality(locality, rng);
    const std::vector<std::int32_t> mask = locality_words(local);
    std::vector<std::int32_t> expected_ids(extent * kRoutes);
    std::vector<std::uint32_t> expected_weights(extent * kRoutes);
    for (std::size_t i = 0; i < expected_ids.size(); ++i) {
        const bool helper   = !local[static_cast<std::size_t>(in.ids[i])];
        expected_ids[i]     = helper ? in.ids[i] : -1;
        expected_weights[i] = helper ? to_bits(in.weights[i]) : 0U;
    }
    const DeviceBuffer ids     = to_device(in.ids);
    const DeviceBuffer weights = to_device(in.weights);
    const DeviceBuffer words   = to_device(mask);
    GuardedDeviceBuffer helper_ids(extent * kRoutes * 4);
    GuardedDeviceBuffer helper_weights(extent * kRoutes * 4);
    helper_ids.fill(kPoison);
    helper_weights.fill(kPoison);
    Tensor ids_view(helper_ids.data(), DType::I32, {kRoutes, tokens});
    Tensor weights_view(helper_weights.data(), DType::FP32, {kRoutes, tokens});
    ops::moe_expert_prefill_routes(Tensor(ids.p, DType::I32, {kRoutes, tokens}),
                                   Tensor(weights.p, DType::FP32, {kRoutes, tokens}),
                                   Tensor(words.p, DType::I32, {ops::kMoeExpertMaskWords}),
                                   ids_view, weights_view, stream);
    cuda_synchronize(stream);
    int failures =
        verify_exact((label + " helper_ids").c_str(),
                     from_device<std::int32_t>(helper_ids.data(), extent * kRoutes), expected_ids);
    failures += verify_exact((label + " helper_weights").c_str(),
                             from_device<std::uint32_t>(helper_weights.data(), extent * kRoutes),
                             expected_weights);
    failures += helper_ids.verify_guards(label + " helper_ids");
    failures += helper_weights.verify_guards(label + " helper_weights");
    return failures;
}

// moe_expert_prefill_join: one FP32 addition of the local partial and the widened BF16 helper
// row, rounded once to BF16 (ties in both directions, signed zeros). The oracle repeats that
// arithmetic on the host.
int prefill_join_case(int tokens, std::uint32_t seed, cudaStream_t stream) {
    std::mt19937 rng(seed);
    const std::string label = "moe_expert_prefill_join T=" + std::to_string(tokens);
    const auto extent       = static_cast<std::size_t>(tokens) * kHidden;
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_int_distribution<std::uint32_t> low(0, 0xffff);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<float> partial(extent);
    std::vector<std::uint16_t> helper(extent);
    for (std::size_t i = 0; i < extent; ++i) {
        const float base  = bf16_to_f32(f32_to_bf16(normal(rng)));
        const double roll = unit(rng);
        partial[i]        = from_bits(to_bits(base) | low(rng));
        helper[i]         = f32_to_bf16(normal(rng));
        if (roll < 0.25) {
            const float half = std::ldexp(1.0F, std::ilogb(base) - 8);
            partial[i]       = base;
            helper[i]        = f32_to_bf16((low(rng) & 1U) != 0 ? half : -half);
        } else if (roll < 0.27) {
            partial[i] = (low(rng) & 1U) != 0 ? -0.0F : 0.0F;
            helper[i]  = (low(rng) & 1U) != 0 ? 0x8000U : 0U;
        }
    }
    std::vector<std::uint16_t> expected(extent);
    for (std::size_t i = 0; i < extent; ++i) {
        expected[i] = f32_to_bf16(partial[i] + bf16_to_f32(helper[i]));
    }
    const DeviceBuffer partial_device = to_device(partial);
    const DeviceBuffer helper_device  = to_device(helper);
    GuardedDeviceBuffer y(extent * 2);
    y.fill(0xff);
    Tensor y_view(y.data(), DType::BF16, {kHidden, tokens});
    ops::moe_expert_prefill_join(Tensor(partial_device.p, DType::FP32, {kHidden, tokens}),
                                 Tensor(helper_device.p, DType::BF16, {kHidden, tokens}), y_view,
                                 stream);
    cuda_synchronize(stream);
    int failures =
        verify_exact(label.c_str(), from_device<std::uint16_t>(y.data(), extent), expected);
    failures += y.verify_guards(label + " y");
    return failures;
}

// The column maps of moe_expert_join's helpers: a compact map, or none (prefill).
enum class JoinMap : std::uint8_t { Compact, Identity };

constexpr float kJoinEps = 1.0e-5F;

std::vector<std::uint16_t> join_norm_weight() {
    std::vector<float> weight(kNanoHidden);
    fill_uniform(weight, 77U, 0.2F, 2.0F);
    std::vector<std::uint16_t> bits(weight.size());
    std::transform(weight.begin(), weight.end(), bits.begin(), f32_to_bf16);
    return bits;
}

// ops::rmsnorm of the exact joined sums, which test_rmsnorm qualifies against its own oracle. The
// join promises these bits.
std::vector<std::uint16_t> normed_sums(const std::vector<std::uint16_t>& sums,
                                       const DeviceBuffer& norm, cudaStream_t stream) {
    const DeviceBuffer input = to_device(sums);
    DeviceBuffer output(input.bytes);
    const auto tokens = static_cast<std::int32_t>(sums.size() / kNanoHidden);
    Tensor view(output.p, DType::BF16, {kNanoHidden, tokens});
    ops::rmsnorm(Tensor(input.p, DType::BF16, {kNanoHidden, tokens}),
                 Tensor(norm.p, DType::BF16, {kNanoHidden}), kJoinEps, false, view, stream);
    cuda_synchronize(stream);
    return from_device<std::uint16_t>(output.p, sums.size());
}

// moe_expert_join with `helpers` helpers against the norm of its exact sums, then again through a
// captured graph after every operand changed. Partials carry random low bits; a quarter of the
// elements put the first helper's value at half a BF16 ulp of a BF16-grid partial (ties in both
// directions), and some are signed zeros. Compact maps leave tokens out (-1), give the others
// shuffled columns, and every column no token names holds NaN.
int join_partials_case(int tokens, int helpers, JoinMap maps, std::uint32_t seed,
                       cudaStream_t stream) {
    const std::string label = "moe_expert_join T=" + std::to_string(tokens) +
                              " helpers=" + std::to_string(helpers) +
                              (maps == JoinMap::Compact ? " compact" : " identity");
    const auto extent       = static_cast<std::size_t>(tokens);
    const auto count        = static_cast<std::size_t>(helpers);
    const int capacity      = tokens + (maps == JoinMap::Compact ? 3 : 0);
    const auto elements     = extent * kNanoHidden;

    struct Operands {
        std::vector<float> partial;
        std::vector<std::vector<float>> sums;
        std::vector<std::vector<std::int32_t>> columns;
        std::vector<std::uint16_t> expected;
    };

    const auto make = [&](std::uint32_t operand_seed) {
        std::mt19937 rng(operand_seed);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        std::uniform_int_distribution<std::uint32_t> low(0, 0xffff);
        Operands out;
        out.partial.resize(elements);
        std::vector<float> tie(elements, 0.0F); // the first helper's tie value, 0 where random
        for (std::size_t i = 0; i < elements; ++i) {
            const float base  = bf16_to_f32(f32_to_bf16(normal(rng)));
            const double roll = unit(rng);
            out.partial[i]    = from_bits(to_bits(base) | low(rng));
            if (roll < 0.25) {
                const float half = std::ldexp(1.0F, std::ilogb(base) - 8);
                out.partial[i]   = base;
                tie[i]           = (low(rng) & 1U) != 0 ? half : -half;
            } else if (roll < 0.27) {
                out.partial[i] = (low(rng) & 1U) != 0 ? -0.0F : 0.0F;
            }
        }
        std::vector<float> total = out.partial;
        for (std::size_t h = 0; h < count; ++h) {
            std::vector<std::int32_t> order(static_cast<std::size_t>(capacity));
            for (std::size_t c = 0; c < order.size(); ++c) {
                order[c] = static_cast<std::int32_t>(c);
            }
            if (maps == JoinMap::Compact) { std::shuffle(order.begin(), order.end(), rng); }
            std::vector<std::int32_t> columns(extent);
            std::vector<float> sums(order.size() * kNanoHidden,
                                    std::numeric_limits<float>::quiet_NaN());
            for (std::size_t t = 0; t < extent; ++t) {
                columns[t] = maps == JoinMap::Compact && unit(rng) < 0.3 ? -1 : order[t];
                if (columns[t] < 0) { continue; }
                for (std::size_t c = 0; c < kNanoHidden; ++c) {
                    const std::size_t i = t * kNanoHidden + c;
                    const double roll   = unit(rng);
                    float value         = normal(rng);
                    if (h == 0 && tie[i] != 0.0F) {
                        value = tie[i];
                    } else if (roll < 0.02 || (h > 0 && tie[i] != 0.0F && roll < 0.5)) {
                        value = (low(rng) & 1U) != 0 ? -0.0F : 0.0F;
                    }
                    sums[static_cast<std::size_t>(columns[t]) * kNanoHidden + c] = value;
                    total[i] += value;
                }
            }
            out.columns.push_back(std::move(columns));
            out.sums.push_back(std::move(sums));
        }
        out.expected.resize(elements);
        std::transform(total.begin(), total.end(), out.expected.begin(), f32_to_bf16);
        return out;
    };

    const Operands first    = make(seed);
    DeviceBuffer partial    = to_device(first.partial);
    const DeviceBuffer norm = to_device(join_norm_weight());
    std::vector<DeviceBuffer> sums;
    std::vector<DeviceBuffer> columns;
    std::vector<ops::MoeHelperPartial> views;
    for (std::size_t h = 0; h < count; ++h) {
        sums.push_back(to_device(first.sums[h]));
        columns.push_back(to_device(first.columns[h]));
        views.push_back({.sums = Tensor(sums.back().p, DType::FP32, {kNanoHidden, capacity}),
                         .column_of_token = maps == JoinMap::Compact
                                                ? Tensor(columns.back().p, DType::I32, {tokens})
                                                : Tensor{}});
    }
    GuardedDeviceBuffer y(elements * sizeof(std::uint16_t));
    const std::vector<std::int32_t> clear(ops::kMoeJoinMaxHelpers, 0);
    DeviceBuffer flags = to_device(clear);
    const auto invoke  = [&](cudaStream_t s) {
        Tensor y_view(y.data(), DType::BF16, {kNanoHidden, tokens});
        Tensor flags_view(flags.p, DType::I32, {ops::kMoeJoinMaxHelpers});
        ops::moe_expert_join(Tensor(partial.p, DType::FP32, {kNanoHidden, tokens}), views,
                             Tensor(norm.p, DType::BF16, {kNanoHidden}), kJoinEps, y_view,
                             flags_view, s);
    };
    y.fill(0xff);
    invoke(stream);
    cuda_synchronize(stream);
    int failures = verify_exact(label.c_str(), from_device<std::uint16_t>(y.data(), elements),
                                normed_sums(first.expected, norm, stream));

    cudaGraph_t graph = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    invoke(stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    cudaGraphExec_t exec           = nullptr;
    const cudaError_t instantiated = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    cuda_check(instantiated, "graph instantiate");
    const Operands next = make(seed + 1000U);
    partial.copy_from_host(next.partial.data(), partial.bytes);
    for (std::size_t h = 0; h < count; ++h) {
        sums[h].copy_from_host(next.sums[h].data(), sums[h].bytes);
        columns[h].copy_from_host(next.columns[h].data(), columns[h].bytes);
    }
    y.fill(0xff);
    cuda_check(cudaGraphLaunch(exec, stream), "graph launch");
    cuda_synchronize(stream);
    cudaGraphExecDestroy(exec);
    failures +=
        verify_exact((label + " graph").c_str(), from_device<std::uint16_t>(y.data(), elements),
                     normed_sums(next.expected, norm, stream));
    failures += y.verify_guards(label + " y");
    // Columns no token names hold NaN and are not judged.
    failures += verify_exact((label + " finite flags").c_str(),
                             from_device<std::int32_t>(flags.p, clear.size()), clear);

    // One infinite or NaN sum that some token reads marks its helper, and only that one.
    for (std::size_t h = 0; h < count; ++h) {
        std::int32_t column = tokens - 1;
        if (maps == JoinMap::Compact) {
            const auto served = std::ranges::max_element(next.columns[h]);
            if (*served < 0) { continue; }
            column = *served;
        }
        for (const float bad :
             {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
              std::numeric_limits<float>::quiet_NaN()}) {
            std::vector<float> damaged = next.sums[h];
            damaged[static_cast<std::size_t>(column) * kNanoHidden + kNanoHidden - 1] = bad;
            sums[h].copy_from_host(damaged.data(), sums[h].bytes);
            flags.copy_from_host(clear.data(), flags.bytes);
            invoke(stream);
            cuda_synchronize(stream);
            std::vector<std::int32_t> marked = clear;
            marked[h]                        = 1;
            failures += verify_exact((label + " damaged helper " + std::to_string(h)).c_str(),
                                     from_device<std::int32_t>(flags.p, clear.size()), marked);
        }
        sums[h].copy_from_host(next.sums[h].data(), sums[h].bytes);
    }
    return failures;
}

int join_partials_invalid_cases() {
    constexpr int kTokens = 4;
    DeviceBuffer partial(std::size_t{kTokens} * kNanoHidden * sizeof(float));
    DeviceBuffer sums(std::size_t{kTokens} * kNanoHidden * sizeof(float));
    DeviceBuffer map(std::size_t{kTokens} * sizeof(std::int32_t));
    DeviceBuffer output(std::size_t{kTokens} * kNanoHidden * sizeof(std::uint16_t));
    DeviceBuffer flags(std::size_t{ops::kMoeJoinMaxHelpers} * sizeof(std::int32_t));
    const DeviceBuffer norm = to_device(join_norm_weight());
    const auto call = [&](std::size_t helpers, DType sums_dtype, int columns, int map_tokens,
                          void* y_data, int flag_words = ops::kMoeJoinMaxHelpers,
                          float eps = kJoinEps) {
        const std::vector<ops::MoeHelperPartial> views(
            helpers, {.sums            = Tensor(sums.p, sums_dtype, {kNanoHidden, columns}),
                      .column_of_token = Tensor(map.p, DType::I32, {map_tokens})});
        Tensor y(y_data, DType::BF16, {kNanoHidden, kTokens});
        Tensor flags_view(flags.p, DType::I32, {flag_words});
        ops::moe_expert_join(Tensor(partial.p, DType::FP32, {kNanoHidden, kTokens}), views,
                             Tensor(norm.p, DType::BF16, {kNanoHidden}), eps, y, flags_view,
                             nullptr);
    };
    int failures = expect_invalid_argument(
        [&] { call(0, DType::FP32, kTokens, kTokens, output.p); }, "join accepted no helper");
    failures += expect_invalid_argument(
        [&] {
            call(std::size_t{ops::kMoeJoinMaxHelpers} + 1, DType::FP32, kTokens, kTokens, output.p);
        },
        "join accepted too many helpers");
    failures += expect_invalid_argument([&] { call(1, DType::BF16, kTokens, kTokens, output.p); },
                                        "join accepted BF16 helper sums");
    failures +=
        expect_invalid_argument([&] { call(1, DType::FP32, kTokens - 1, kTokens, output.p); },
                                "join accepted sums narrower than T");
    failures +=
        expect_invalid_argument([&] { call(1, DType::FP32, kTokens, kTokens - 1, output.p); },
                                "join accepted a map shorter than T");
    failures += expect_invalid_argument([&] { call(1, DType::FP32, kTokens, kTokens, sums.p); },
                                        "join accepted y aliasing the sums");
    failures += expect_invalid_argument(
        [&] { call(1, DType::FP32, kTokens, kTokens, output.p, ops::kMoeJoinMaxHelpers - 1); },
        "join accepted a flag per given helper only");
    failures += expect_invalid_argument([&] { call(1, DType::FP32, kTokens, kTokens, norm.p); },
                                        "join accepted y aliasing the norm");
    failures += expect_invalid_argument(
        [&] { call(1, DType::FP32, kTokens, kTokens, output.p, ops::kMoeJoinMaxHelpers, 0.0F); },
        "join accepted a zero epsilon");
    return failures;
}

// Validation rejects these calls before any device access, so the views only need valid
// addresses.
int invalid_argument_cases() {
    constexpr auto streams = ops::kHyperConnectionStreams;
    const auto call = [](int tokens, int remote_columns, bool alias_remote, bool offset_output,
                         DType remote_dtype = DType::BF16) {
        const auto extent = static_cast<std::size_t>(tokens);
        DeviceBuffer buffer(extent * kHidden * streams * 2 + 16);
        DeviceBuffer partial(extent * kHidden * sizeof(float));
        DeviceBuffer remote(extent * kHidden * sizeof(float));
        DeviceBuffer map(extent * sizeof(std::int32_t));
        DeviceBuffer scale(extent * streams * sizeof(float));
        Tensor y(static_cast<std::byte*>(buffer.p) + (offset_output ? 16 : 0), DType::BF16,
                 {kHidden, streams, tokens});
        ops::hyper_connection_inject_joined(
            Tensor(buffer.p, DType::BF16, {kHidden, streams, tokens}),
            Tensor(partial.p, DType::FP32, {kHidden, tokens}), Tensor(map.p, DType::I32, {tokens}),
            Tensor(alias_remote ? buffer.p : remote.p, remote_dtype, {kHidden, remote_columns}),
            Tensor(scale.p, DType::FP32, {streams, tokens}), y, nullptr);
    };
    int failures = expect_invalid_argument([&] { call(4, 4, true, false); },
                                           "joined inject accepted y aliasing helper");
    failures += expect_invalid_argument([&] { call(4, 3, false, false); },
                                        "joined inject accepted a helper narrower than T");
    failures += expect_invalid_argument([&] { call(kCapacity + 1, kCapacity + 1, false, false); },
                                        "joined inject accepted T=97");
    failures += expect_invalid_argument([&] { call(4, 4, false, true); },
                                        "joined inject accepted partial residual overlap");
    failures += expect_invalid_argument([&] { call(4, 4, false, false, DType::FP32); },
                                        "joined inject accepted FP32 helper data");
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (require_cuda() != 0) { return 1; }
    try {
        DeviceContext context;
        cudaStream_t stream = context.stream;
        int failures        = 0;
        if (sanitizer_scope(argc, argv)) {
            failures += partition_case(96, Locality::Half, Locality::Half,
                                       MirrorArgument::PrimarySide, 101U, stream);
            failures += partition_case(96, Locality::Half, Locality::Half,
                                       MirrorArgument::HelperSide, 102U, stream);
            failures += partition_case(5, Locality::All, Locality::None,
                                       MirrorArgument::PrimarySide, 103U, stream);
            failures += join_case(96, 0.6, 105U, stream);
            failures += prefill_routes_case(517, Locality::Half, 107U, stream);
            failures += prefill_join_case(33, 109U, stream);
            failures += partition_case(96, Locality::Half, Locality::None, MirrorArgument::Absent,
                                       111U, stream, kNanoHidden);
            failures += join_partials_case(48, 2, JoinMap::Compact, 113U, stream);
            failures += join_partials_case(65, 1, JoinMap::Identity, 115U, stream);
        } else {
            failures += invalid_argument_cases();
            failures += join_partials_invalid_cases();
            std::uint32_t seed = 11;
            // Warp-ballot boundaries at 32 and 64, the narrow-route 48 and the widest round 96.
            for (const int tokens : {1, 2, 4, 12, 20, 31, 32, 33, 47, 48, 63, 64, 65, 80, 95, 96}) {
                for (const Locality locality :
                     {Locality::All, Locality::None, Locality::Half, Locality::Most}) {
                    for (const Locality mirrors : {Locality::None, Locality::Half}) {
                        for (const MirrorArgument side :
                             {MirrorArgument::PrimarySide, MirrorArgument::HelperSide}) {
                            failures +=
                                partition_case(tokens, locality, mirrors, side, seed++, stream);
                        }
                    }
                    failures += partition_case(tokens, locality, Locality::Half,
                                               MirrorArgument::Absent, seed++, stream);
                }
            }
            failures += partition_graph_case(20, seed++, stream);
            failures += partition_graph_case(48, seed++, stream);
            failures += partition_graph_case(96, seed++, stream);
            for (const int tokens : {1, 49, 512, 4096}) {
                for (const Locality locality :
                     {Locality::All, Locality::None, Locality::Half, Locality::Most}) {
                    failures += prefill_routes_case(tokens, locality, seed++, stream);
                }
                failures += prefill_join_case(tokens, seed++, stream);
            }
            for (const int tokens : {1, 4, 6, 12, 16, 18, 20, 24, 36, 48, 49, 96}) {
                for (const double participating : {0.0, 0.5, 1.0}) {
                    failures += join_case(tokens, participating, seed++, stream);
                }
            }
            for (const int tokens : {1, 3, 12, 31, 32, 33, 48, 64, 65, 96}) {
                for (const Locality locality :
                     {Locality::All, Locality::None, Locality::Half, Locality::Most}) {
                    failures += partition_case(tokens, locality, Locality::None,
                                               MirrorArgument::Absent, seed++, stream, kNanoHidden);
                }
            }
            failures += partition_graph_case(48, seed++, stream, kNanoHidden);
            for (const int helpers : {1, ops::kMoeJoinMaxHelpers}) {
                for (const int tokens : {1, 2, 3, 12, 48, 64}) {
                    failures +=
                        join_partials_case(tokens, helpers, JoinMap::Compact, seed++, stream);
                }
                for (const int tokens : {1, 49, 517, 4096}) {
                    failures +=
                        join_partials_case(tokens, helpers, JoinMap::Identity, seed++, stream);
                }
            }
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " moe_expert_partition\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "moe_expert_partition: " << error.what() << '\n';
        return 1;
    }
}
