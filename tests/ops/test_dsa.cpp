// DSA Op tests (ninfer/ops/dsa.h) against independent oracles at Mistral 5 Nano's shapes: the KV
// and indexer-key codecs exactly (the key LayerNorm in FP64, rounded to BF16), selection by FP64
// indexer scores over the stored codes, and attention in FP64 over the decoded selected rows.
//
// The selection oracle follows the reference harness (tools/reference/mistral5_nano/model.py,
// `_selection`): per-head FP8 query codes with power-of-two scales, the BF16 head-weight
// projection, score sum_h w[h] * ReLU(q_h . k) / sqrt(512) over the causal prefix, the top 2048
// with ties to the lower slot. The test inputs of the head-weight projection lie on a dyadic grid
// whose FP32 sums are exact, so the oracle's rounding of w to BF16 is that of every accumulation
// order and the remaining kernel difference is the FP32 scoring error.
//
// The state is paged: every lane maps its logical pages to a shuffled set of physical pages, spare
// pages belong to no lane, and the oracles read a lane's state gathered back into slot order.
#include "core/arena.h"
#include "ninfer/ops/dsa.h"
#include "ops/launcher/dsa.h"
#include "ops/launcher/sparse_attention.h"
#include "ops/moe_a8_activation_reference.h"
#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kHeadDim     = ops::kDsaHeadDim;
constexpr int kQueryHeads  = ops::kDsaQueryHeads;
constexpr int kGroup       = ops::kDsaKvGroup;
constexpr int kGroups      = ops::kDsaKvGroups;
constexpr int kIndexDim    = ops::kDsaIndexHeadDim;
constexpr int kIndexHeads  = ops::kDsaIndexHeads;
constexpr int kInputDim    = ops::kDsaIndexInputDim;
constexpr int kTopK        = ops::kDsaTopK;
constexpr int kPageTokens  = ops::kDsaPageTokens;
constexpr int kKvRows      = 2 * kHeadDim;
constexpr double kNormEps  = 1.0e-6;
constexpr double kIndexDiv = 22.627416997969522; // sqrt(512)

// Kernel scores are FP32 sums of exact code products with FP32 scale factors: a relative error of
// about 1e-6 of the score magnitude. A slot may differ from the oracle's choice only when its
// oracle score lies this close to the 2048th.
constexpr double kScoreTieWindow = 1.0e-4;

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

std::vector<float> random_bf16(std::size_t count, std::uint32_t seed, float lo, float hi) {
    std::vector<float> values(count);
    fill_uniform(values, seed, lo, hi);
    round_to_bf16(values);
    return values;
}

struct Upload {
    DeviceBuffer buffer;

    template <typename T>
    explicit Upload(const std::vector<T>& host) : buffer(to_device(host)) {}

    void* data() const { return buffer.p; }
};

// --- FP8 rule oracle ----------------------------------------------------------------------------

// Every finite non-negative E4M3FN value, indexed by code (monotonic in the code).
const std::array<double, 0x7F>& e4m3_magnitudes() {
    static const std::array<double, 0x7F> table = [] {
        std::array<double, 0x7F> values{};
        for (int code = 0; code < 0x7F; ++code) {
            values[code] = moe_a8::e4m3fn_value(static_cast<std::uint8_t>(code));
        }
        return values;
    }();
    return table;
}

// RNE saturating E4M3FN code of a double holding an exact quotient: the nearest finite magnitude,
// the even code on a tie, the input's sign bit (so -0 and negative underflow give 0x80).
std::uint8_t e4m3_code(double value) {
    const auto& table      = e4m3_magnitudes();
    const double magnitude = std::abs(value);
    const auto upper       = std::lower_bound(table.begin(), table.end(), magnitude);
    int code               = 0x7E;
    if (upper != table.end()) {
        code = static_cast<int>(upper - table.begin());
        if (code > 0) {
            const double below = magnitude - table[code - 1];
            const double above = table[code] - magnitude;
            if (below < above || (below == above && ((code - 1) & 1) == 0)) { --code; }
        }
    }
    return static_cast<std::uint8_t>(std::signbit(value) ? code | 0x80 : code);
}

// The FP8 rule of one group of 128 represented BF16 values: the exact exponent of the FP32
// quotient amax / 448 rounded up, 0 for a zero group, clamped below at -127.
struct GroupCodes {
    std::uint8_t scale = 0;
    std::array<std::uint8_t, kGroup> codes{};
};

GroupCodes quantize_group(const float* x) {
    float amax = 0.0F;
    for (int i = 0; i < kGroup; ++i) { amax = std::max(amax, std::abs(x[i])); }
    int exponent = 0;
    if (amax != 0.0F) {
        const float ratio    = amax / 448.0F;
        const float mantissa = std::frexp(ratio, &exponent);
        if (mantissa == 0.5F) { --exponent; }
        exponent = std::max(exponent, -127);
    }
    GroupCodes out;
    out.scale = static_cast<std::uint8_t>(exponent + 127);
    for (int i = 0; i < kGroup; ++i) {
        out.codes[i] = e4m3_code(std::ldexp(static_cast<double>(x[i]), -exponent));
    }
    return out;
}

double decode(std::uint8_t code, std::uint8_t scale) {
    return moe_a8::e4m3fn_value(code) * std::ldexp(1.0, static_cast<int>(scale) - 127);
}

// The BF16 value adjacent to the BF16 value y, above it when `up`.
float bf16_neighbour(float y, bool up) {
    if (y == 0.0F) { return bf16_to_f32(up ? 0x0001 : 0x8001); }
    const std::uint16_t bits = f32_to_bf16(y);
    const bool positive      = (bits & 0x8000U) == 0;
    return bf16_to_f32(static_cast<std::uint16_t>(up == positive ? bits + 1 : bits - 1));
}

// The key LayerNorm in FP64, each output rounded to BF16 (the model's semantic cast). `ambiguous`
// receives the features whose FP64 value lies within FP32 error of a BF16 rounding midpoint, where
// the kernel's FP32 LayerNorm may round the other way, and `alternate` the row with those features
// rounded the other way. (Rounding through FP32 can differ from a direct rounding only at such a
// midpoint, which the window covers.)
std::array<float, kIndexDim> oracle_key_norm(const float* x, const std::vector<float>& weight,
                                             const std::vector<float>& bias,
                                             std::vector<int>& ambiguous,
                                             std::array<float, kIndexDim>& alternate) {
    double mean = 0.0;
    for (int d = 0; d < kIndexDim; ++d) { mean += x[d]; }
    mean /= kIndexDim;
    double variance = 0.0;
    for (int d = 0; d < kIndexDim; ++d) { variance += (x[d] - mean) * (x[d] - mean); }
    const double inverse = 1.0 / std::sqrt(variance / kIndexDim + kNormEps);
    std::array<float, kIndexDim> y{};
    ambiguous.clear();
    for (int d = 0; d < kIndexDim; ++d) {
        const double product = (x[d] - mean) * inverse * weight[d];
        const double value   = product + bias[d];
        y[d]                 = bf16_to_f32(f32_to_bf16(static_cast<float>(value)));
        alternate[d]         = y[d];
        // The BF16 neighbour of y on the side of `value`: the other candidate rounding.
        const float neighbour  = bf16_neighbour(y[d], value >= y[d]);
        const double midpoint  = 0.5 * (static_cast<double>(y[d]) + neighbour);
        const double tolerance = 1.0e-5 * (std::abs(product) + std::abs(bias[d])) + 1.0e-30;
        if (std::abs(value - midpoint) <= tolerance) {
            ambiguous.push_back(d);
            alternate[d] = neighbour;
        }
    }
    return y;
}

// --- paged state ---------------------------------------------------------------------------------

// A row cache of `rows` rows for each of `lanes` lanes of capacity C, every lane reset.
struct RowCache {
    RowCache(int capacity_in, int lanes_in, int rows_in)
        : capacity(capacity_in), lanes(lanes_in), rows(rows_in),
          codes(cells(rows_in, lanes_in) * kKvRows), scales(cells(rows_in, lanes_in) * 2 * kGroups),
          map(cells(capacity_in, lanes_in) * sizeof(std::uint16_t)),
          owners(cells(rows_in, lanes_in) * sizeof(std::int32_t)),
          stamps(cells(rows_in, lanes_in) * sizeof(std::int32_t)),
          clocks(cells(lanes_in, 1) * sizeof(std::int32_t)) {
        auto cache = view();
        for (int lane = 0; lane < lanes; ++lane) { ops::dsa_row_cache_reset(cache, lane, nullptr); }
        cuda_synchronize();
    }

    static std::size_t cells(int a, int b) {
        return static_cast<std::size_t>(a) * static_cast<std::size_t>(b);
    }

    ops::DsaRowCache view() {
        return {.rows   = {.codes  = Tensor(codes.data(), DType::U8, {kKvRows, rows, lanes}),
                           .scales = Tensor(scales.data(), DType::U8, {2 * kGroups, rows, lanes}),
                           .map    = Tensor(map.data(), DType::U8, {2, capacity, lanes})},
                .owners = Tensor(owners.data(), DType::I32, {rows, lanes}),
                .stamps = Tensor(stamps.data(), DType::I32, {rows, lanes}),
                .clocks = Tensor(clocks.data(), DType::I32, {lanes})};
    }

    // Lane `lane`'s slot-to-row map, [C].
    std::vector<std::uint16_t> lane_map(int lane) const {
        const auto all   = from_device<std::uint16_t>(map.data(), cells(capacity, lanes));
        const auto begin = all.begin() + static_cast<std::ptrdiff_t>(lane) * capacity;
        return {begin, begin + capacity};
    }

    int verify_guards(const std::string& label) const {
        int failures = 0;
        for (const auto* plane : {&codes, &scales, &map, &owners, &stamps, &clocks}) {
            failures += plane->verify_guards(label + " row cache");
        }
        return failures;
    }

    int capacity;
    int lanes;
    int rows;
    GuardedDeviceBuffer codes, scales, map, owners, stamps, clocks;
};

// The guarded bytes of one state plane, in the memory ops::dsa_paged_plane_specs places it in.
class StatePlane {
public:
    StatePlane(std::size_t payload_bytes, PagedKVPlacement placement) : bytes_(payload_bytes) {
        if (placement == PagedKVPlacement::Device) {
            device_.emplace(payload_bytes);
            return;
        }
        host_ = std::make_unique<PinnedHostBuffer>(payload_bytes + 2 * kGuardBytes);
        std::memset(host_->data(), kGuard, host_->size());
    }

    void* data() noexcept { return device_ ? device_->data() : payload(); }

    const void* data() const noexcept { return device_ ? device_->data() : payload(); }

    std::size_t bytes() const noexcept { return bytes_; }

    // The caller has no work on the plane in flight.
    void fill(std::uint8_t value) {
        if (device_) {
            device_->fill(value);
        } else {
            std::memset(payload(), value, bytes_);
        }
    }

    int verify_guards(const std::string& label) const {
        if (device_) { return device_->verify_guards(label); }
        cuda_synchronize();
        const auto intact = [](const std::uint8_t* guard) {
            return std::all_of(guard, guard + kGuardBytes,
                               [](std::uint8_t byte) { return byte == kGuard; });
        };
        if (intact(payload() - kGuardBytes) && intact(payload() + bytes_)) { return 0; }
        std::cerr << label << ": host plane guard was overwritten\n";
        return 1;
    }

private:
    static constexpr std::size_t kGuardBytes = 256;
    static constexpr std::uint8_t kGuard     = 0xa5;

    std::uint8_t* payload() const noexcept {
        return static_cast<std::uint8_t*>(host_->data()) + kGuardBytes;
    }

    std::size_t bytes_;
    std::optional<GuardedDeviceBuffer> device_;
    std::unique_ptr<PinnedHostBuffer> host_;
};

// The planes of a paged DSA state of `lanes` block-table rows of capacity C (a multiple of 64)
// each, plus kSparePages pages no lane maps. Physical pages are a seeded permutation, so every
// lane's logical pages are scattered and interleaved with other lanes'. Every byte starts as a
// sentinel so tests see which bytes an Op wrote.
struct State {
    static constexpr std::uint8_t kSentinel = 0xcd;
    static constexpr int kSparePages        = 3;
    static constexpr int kPlanes            = 4;
    // Lead bytes per token of each plane, in DsaPagedState order.
    static constexpr std::array<int, kPlanes> kLead{kKvRows, 2 * kGroups, kIndexDim, 1};

    State(int capacity_in, int lanes_in, std::uint32_t seed, int cached_rows = 64)
        : capacity(capacity_in), lanes(lanes_in), logical_pages(capacity_in / kPageTokens),
          pages(lanes_in * logical_pages + kSparePages), cache(capacity_in, lanes_in, cached_rows),
          table(static_cast<std::size_t>(logical_pages) * lanes_in) {
        if (capacity_in % kPageTokens != 0) {
            throw std::invalid_argument("test state capacity must be whole pages");
        }
        const auto specs = ops::dsa_paged_plane_specs();
        for (int p = 0; p < kPlanes; ++p) {
            planes.emplace_back(static_cast<std::size_t>(kLead[p]) * kPageTokens * pages,
                                specs.at(static_cast<std::size_t>(p)).placement);
            planes.back().fill(kSentinel);
        }
        std::vector<std::int32_t> order(static_cast<std::size_t>(pages));
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 generator(seed);
        std::shuffle(order.begin(), order.end(), generator);
        // Lane r's logical page p is order[r * L + p]; the last kSparePages entries stay unmapped.
        std::copy(order.begin(), order.end() - kSparePages, table.begin());
        spare.assign(order.end() - kSparePages, order.end());
        device_table = to_device(table);
    }

    int page_of(int lane, int slot) const {
        return table[static_cast<std::size_t>(lane) * logical_pages + slot / kPageTokens];
    }

    // Plane p of `lane` gathered into slot order [C][lead], bytes.
    std::vector<std::uint8_t> logical(int p, int lane) const {
        const auto bytes = from_device<std::uint8_t>(planes[p].data(), planes[p].bytes());
        const auto lead  = static_cast<std::size_t>(kLead[p]);
        std::vector<std::uint8_t> out(lead * capacity);
        for (int slot = 0; slot < capacity; ++slot) {
            const std::size_t physical =
                static_cast<std::size_t>(page_of(lane, slot)) * kPageTokens + slot % kPageTokens;
            std::copy_n(bytes.begin() + static_cast<std::ptrdiff_t>(physical * lead), lead,
                        out.begin() + static_cast<std::ptrdiff_t>(slot * lead));
        }
        return out;
    }

    ops::DsaPagedState view() {
        auto plane = [&](int p) {
            return Tensor(planes[p].data(), DType::U8, {kLead[p], kPageTokens, pages});
        };
        return {plane(0), plane(1), plane(2), plane(3),
                Tensor(device_table.p, DType::I32, {logical_pages, lanes})};
    }

    // Guards, and every byte of the spare pages (which no lane maps) is still the sentinel.
    int verify_guards(const std::string& label) const {
        int failures = cache.verify_guards(label);
        for (const auto& plane : planes) {
            failures += plane.verify_guards(label + " state");
            const auto bytes           = from_device<std::uint8_t>(plane.data(), plane.bytes());
            const std::size_t per_page = plane.bytes() / static_cast<std::size_t>(pages);
            for (const int page : spare) {
                const auto begin = bytes.begin() + static_cast<std::ptrdiff_t>(
                                                       per_page * static_cast<std::size_t>(page));
                if (!std::all_of(begin, begin + static_cast<std::ptrdiff_t>(per_page),
                                 [](std::uint8_t b) { return b == kSentinel; })) {
                    std::cerr << label << ": an unmapped page was written\n";
                    return failures + 1;
                }
            }
        }
        return failures;
    }

    int capacity;
    int lanes;
    int logical_pages;
    int pages;
    std::vector<StatePlane> planes;
    RowCache cache;
    std::vector<std::int32_t> table; // [lanes][logical_pages]
    std::vector<std::int32_t> spare;
    DeviceBuffer device_table;
};

// The expected logical contents of one lane: [C][lead] bytes per plane, the sentinel where nothing
// was written, plus the alternate index rows where the key LayerNorm is ambiguous.
struct LaneContents {
    std::array<std::vector<std::uint8_t>, State::kPlanes> planes;
    std::vector<std::vector<GroupCodes>> index_alternates; // per slot; empty when unambiguous

    explicit LaneContents(int capacity) : index_alternates(static_cast<std::size_t>(capacity)) {
        for (int p = 0; p < State::kPlanes; ++p) {
            planes[p].assign(static_cast<std::size_t>(State::kLead[p]) * capacity,
                             State::kSentinel);
        }
    }

    void store(int p, int slot, const GroupCodes& group, int offset) {
        const auto lead = static_cast<std::size_t>(State::kLead[p]);
        std::copy(group.codes.begin(), group.codes.end(),
                  planes[p].begin() + static_cast<std::ptrdiff_t>(slot * lead + offset));
    }
};

// The key/value inputs of one appended token: kv [512] and the raw index key [128].
struct TokenInputs {
    std::vector<float> kv;        // [tokens][512]
    std::vector<float> index_key; // [tokens][128]
};

// Key/value rows whose 128-value groups span 1e-3 to 1e1 in magnitude, so scale exponents vary
// across groups and tokens; every 97th group is zero. Raw index keys are uniform with a per-token
// offset and spread, so the LayerNorm's centring and scaling matter.
TokenInputs make_tokens(int tokens, std::uint32_t seed) {
    TokenInputs in;
    in.kv.resize(static_cast<std::size_t>(kKvRows) * tokens);
    fill_uniform(in.kv, seed, -1.0F, 1.0F);
    for (std::size_t group = 0; group < in.kv.size() / kGroup; ++group) {
        const float magnitude =
            group % 97 == 5 ? 0.0F : std::pow(10.0F, static_cast<float>(group % 5) - 3.0F);
        for (int i = 0; i < kGroup; ++i) { in.kv[group * kGroup + i] *= magnitude; }
    }
    round_to_bf16(in.kv);
    in.index_key.resize(static_cast<std::size_t>(kIndexDim) * tokens);
    fill_uniform(in.index_key, seed + 1, -1.0F, 1.0F);
    for (int t = 0; t < tokens; ++t) {
        const float spread = 0.25F + static_cast<float>(t % 7);
        const float offset = static_cast<float>(t % 5) - 2.0F;
        for (int d = 0; d < kIndexDim; ++d) {
            float& value = in.index_key[static_cast<std::size_t>(t) * kIndexDim + d];
            value        = value * spread + offset;
        }
        // Every third key is spiky: one dominant feature raises its normalized maximum toward
        // sqrt(127), so stored index scales differ across tokens.
        if (t % 3 == 0) {
            in.index_key[static_cast<std::size_t>(t) * kIndexDim + t % kIndexDim] *= 40.0F;
        }
    }
    round_to_bf16(in.index_key);
    return in;
}

struct KeyNorm {
    std::vector<float> weight, bias;
    DeviceBuffer device_weight, device_bias;

    explicit KeyNorm(std::uint32_t seed)
        : weight(random_bf16(kIndexDim, seed, 0.5F, 1.5F)),
          bias(random_bf16(kIndexDim, seed + 1, -0.3F, 0.3F)),
          device_weight(to_device(encode_bf16(weight))), device_bias(to_device(encode_bf16(bias))) {
    }

    Tensor weight_tensor() const { return {device_weight.p, DType::BF16, {kIndexDim}}; }

    Tensor bias_tensor() const { return {device_bias.p, DType::BF16, {kIndexDim}}; }
};

// The oracle of one appended token at `slot` of a lane.
void oracle_append(const TokenInputs& in, int token, int slot, const KeyNorm& norm,
                   LaneContents& lane) {
    for (int plane = 0; plane < 2; ++plane) {
        for (int g = 0; g < kGroups; ++g) {
            const GroupCodes group =
                quantize_group(&in.kv[static_cast<std::size_t>(token) * kKvRows +
                                      static_cast<std::size_t>(plane) * kHeadDim +
                                      static_cast<std::size_t>(g) * kGroup]);
            lane.store(0, slot, group, plane * kHeadDim + g * kGroup);
            lane.planes[1][(static_cast<std::size_t>(slot) * 2 + static_cast<std::size_t>(plane)) *
                               kGroups +
                           static_cast<std::size_t>(g)] = group.scale;
        }
    }
    std::vector<int> ambiguous;
    std::array<float, kIndexDim> alternate{};
    const auto normalized =
        oracle_key_norm(&in.index_key[static_cast<std::size_t>(token) * kIndexDim], norm.weight,
                        norm.bias, ambiguous, alternate);
    const GroupCodes group = quantize_group(normalized.data());
    lane.store(2, slot, group, 0);
    lane.planes[3][static_cast<std::size_t>(slot)] = group.scale;
    auto& alternates = lane.index_alternates[static_cast<std::size_t>(slot)];
    alternates.clear();
    // Every combination of the ambiguous features' two roundings (at most a few per row).
    const auto count = static_cast<int>(ambiguous.size());
    if (count > 8) { throw std::runtime_error("too many ambiguous LayerNorm roundings"); }
    for (int mask = 1; mask < (1 << count); ++mask) {
        std::array<float, kIndexDim> row = normalized;
        for (int i = 0; i < count; ++i) {
            if ((mask >> i & 1) != 0) { row[ambiguous[i]] = alternate[ambiguous[i]]; }
        }
        alternates.push_back(quantize_group(row.data()));
    }
}

// One lane-batched dsa_state_append of B rows of W columns: tokens are packed column t = b*W + j,
// inputs [W*B][...], slots [B][W], lanes [B].
void append_rows(State& state, const TokenInputs& in, const std::vector<std::int32_t>& slots,
                 const std::vector<std::int32_t>& lanes, const KeyNorm& norm) {
    const int rows  = static_cast<int>(lanes.size());
    const int width = static_cast<int>(slots.size()) / rows;
    const Upload dkv(encode_bf16(in.kv)), dkey(encode_bf16(in.index_key)), dslots(slots),
        dlanes(lanes);
    const Tensor kv(dkv.data(), DType::BF16, {kKvRows, width, rows});
    const Tensor key(dkey.data(), DType::BF16, {kIndexDim, width, rows});
    const Tensor slots_t(dslots.data(), DType::I32, {width, rows});
    const Tensor lanes_t(dlanes.data(), DType::I32, {rows});
    auto view  = state.view();
    auto cache = state.cache.view();
    ops::dsa_state_append(kv, key, norm.weight_tensor(), norm.bias_tensor(), slots_t, lanes_t, view,
                          cache, nullptr);
    cuda_synchronize();
}

// Compares one lane's planes exactly with the oracle; an index row may instead match one of its
// ambiguous-rounding alternates.
int verify_lane(const std::string& label, const State& state, int lane, LaneContents expected) {
    int failures = 0;
    static const std::array<const char*, State::kPlanes> kNames{"kv codes", "kv scales",
                                                                "index codes", "index scales"};
    std::array<std::vector<std::uint8_t>, State::kPlanes> actual;
    for (int p = 0; p < State::kPlanes; ++p) { actual[p] = state.logical(p, lane); }
    int alternates_taken = 0;
    for (int slot = 0; slot < state.capacity; ++slot) {
        const auto& options = expected.index_alternates[static_cast<std::size_t>(slot)];
        const auto* codes   = &actual[2][static_cast<std::size_t>(slot) * kIndexDim];
        const auto scale    = actual[3][static_cast<std::size_t>(slot)];
        if (std::equal(codes, codes + kIndexDim,
                       &expected.planes[2][static_cast<std::size_t>(slot) * kIndexDim]) &&
            scale == expected.planes[3][static_cast<std::size_t>(slot)]) {
            continue;
        }
        for (const GroupCodes& option : options) {
            if (std::equal(codes, codes + kIndexDim, option.codes.begin()) &&
                scale == option.scale) {
                // Adopt the alternate so the exact plane comparison below passes.
                std::copy(codes, codes + kIndexDim,
                          expected.planes[2].begin() +
                              static_cast<std::ptrdiff_t>(slot) * kIndexDim);
                expected.planes[3][static_cast<std::size_t>(slot)] = scale;
                ++alternates_taken;
                break;
            }
        }
    }
    for (int p = 0; p < State::kPlanes; ++p) {
        failures +=
            verify_exact((label + " lane " + std::to_string(lane) + " " + kNames[p]).c_str(),
                         actual[p], expected.planes[p]);
    }
    if (alternates_taken != 0) {
        std::cout << label << ": " << alternates_taken
                  << " index rows took the other rounding of an ambiguous LayerNorm value\n";
    }
    return failures;
}

// --- dsa_state_append ----------------------------------------------------------------------------

// Three rows of 40 columns into lanes {2, 0, 3}: row 2's lane is outside the table and writes
// nothing; rows hold padding (-1) and past-capacity slots, which write nothing. Then a one-token
// decode append into lane 1. Token 0 carries a zero key group, a group below the clamp threshold
// and a value group of magnitude 4e30; token 1 a constant raw index key (variance zero).
int append_case() {
    const std::string label = "dsa_state_append";
    constexpr int kCapacity = 320;
    constexpr int kWidth    = 40;
    const KeyNorm norm(31U);
    State state(kCapacity, 3, 37U);
    std::vector<LaneContents> expected(3, LaneContents(kCapacity));

    TokenInputs in = make_tokens(3 * kWidth, 41U);
    for (int i = 0; i < kGroup; ++i) {
        const auto at                     = static_cast<std::size_t>(i);
        in.kv[at]                         = 0.0F;
        in.kv[std::size_t{kGroup} + at]   = std::ldexp(static_cast<float>(i % 7) - 3.0F, -129);
        in.kv[std::size_t{kHeadDim} + at] = -1.0e30F * static_cast<float>(i % 5);
        in.index_key[std::size_t{kIndexDim} + at] = 0.75F;
    }
    round_to_bf16(in.kv);
    std::vector<std::int32_t> slots(static_cast<std::size_t>(3 * kWidth));
    std::mt19937 generator(43U);
    for (int row = 0; row < 3; ++row) {
        std::vector<std::int32_t> order(kCapacity);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), generator);
        std::copy_n(order.begin(), kWidth,
                    slots.begin() + static_cast<std::ptrdiff_t>(row) * kWidth);
    }
    slots[3]                     = -1;
    slots[17]                    = kCapacity;
    slots[kWidth + 9]            = -1;
    const std::vector<int> lanes = {2, 0, 3};
    append_rows(state, in, slots, lanes, norm);
    for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < kWidth; ++column) {
            const int token = row * kWidth + column;
            const int slot  = slots[static_cast<std::size_t>(token)];
            if (slot >= 0 && slot < kCapacity) {
                oracle_append(in, token, slot, norm,
                              expected[static_cast<std::size_t>(lanes[row])]);
            }
        }
    }

    const TokenInputs decode = make_tokens(1, 47U);
    append_rows(state, decode, {5}, {1}, norm);
    oracle_append(decode, 0, 5, norm, expected[1]);

    int failures = 0;
    for (int lane = 0; lane < 3; ++lane) {
        failures += verify_lane(label, state, lane, expected[static_cast<std::size_t>(lane)]);
    }
    return failures + state.verify_guards(label);
}

// --- dsa_index_select ----------------------------------------------------------------------------

// Fills slots [0, tokens) of `lane` in chunks of at most 8192 appends. With `patterns` > 0 every
// token's raw index key repeats pattern slot % patterns' row, so tokens of one pattern store
// identical codes and tie exactly.
void fill_lane(State& state, int lane, int tokens, const KeyNorm& norm, std::uint32_t seed,
               int patterns = 0) {
    constexpr int kChunk           = 8192;
    const TokenInputs pattern_rows = make_tokens(std::max(patterns, 1), seed + 7);
    for (int first = 0; first < tokens; first += kChunk) {
        const int count = std::min(kChunk, tokens - first);
        TokenInputs in  = make_tokens(count, seed + static_cast<std::uint32_t>(first));
        if (patterns > 0) {
            for (int t = 0; t < count; ++t) {
                std::copy_n(pattern_rows.index_key.begin() +
                                static_cast<std::ptrdiff_t>((first + t) % patterns) * kIndexDim,
                            kIndexDim,
                            in.index_key.begin() + static_cast<std::ptrdiff_t>(t) * kIndexDim);
            }
        }
        std::vector<std::int32_t> slots(static_cast<std::size_t>(count));
        std::iota(slots.begin(), slots.end(), first);
        append_rows(state, in, slots, {lane}, norm);
    }
}

// The per-query inputs of a selection: index queries [W*B][4][128] with per-head magnitudes from
// 0.01 to 4, indexer inputs [W*B][3072] and head weights [4][3072] on dyadic grids (multiples of
// 2^-6 in [-2, 2] and [-0.5, 0.5]), whose products are multiples of 2^-12 below 1 in magnitude, so
// every FP32 partial sum of a head weight is exact.
struct QueryInputs {
    std::vector<float> query, input, head_weight;
};

QueryInputs make_queries(int queries, std::uint32_t seed) {
    QueryInputs in;
    in.query =
        random_bf16(static_cast<std::size_t>(queries) * kIndexHeads * kIndexDim, seed, -1.0F, 1.0F);
    for (std::size_t row = 0; row < in.query.size() / kIndexDim; ++row) {
        const float magnitude = std::pow(10.0F, static_cast<float>(row % 4) * 0.8F - 2.0F);
        for (int d = 0; d < kIndexDim; ++d) { in.query[row * kIndexDim + d] *= magnitude; }
    }
    round_to_bf16(in.query);
    std::mt19937 generator(seed + 1);
    std::uniform_int_distribution<int> input_grid(-128, 128);
    std::uniform_int_distribution<int> weight_grid(-32, 32);
    in.input.resize(static_cast<std::size_t>(queries) * kInputDim);
    for (auto& value : in.input) { value = static_cast<float>(input_grid(generator)) / 64.0F; }
    in.head_weight.resize(static_cast<std::size_t>(kIndexHeads) * kInputDim);
    for (auto& value : in.head_weight) {
        value = static_cast<float>(weight_grid(generator)) / 64.0F;
    }
    return in;
}

struct SelectResult {
    std::vector<std::int32_t> ids;   // [W*B][2048]
    std::vector<std::int32_t> count; // [W*B]
};

SelectResult run_select(State& state, const QueryInputs& in, const std::vector<std::int32_t>& slots,
                        const std::vector<std::int32_t>& lanes, int max_visible) {
    const int rows    = static_cast<int>(lanes.size());
    const int width   = static_cast<int>(slots.size()) / rows;
    const int queries = width * rows;
    const Upload dquery(encode_bf16(in.query)), dinput(encode_bf16(in.input)),
        dweight(encode_bf16(in.head_weight)), dslots(slots), dlanes(lanes);
    GuardedDeviceBuffer ids(static_cast<std::size_t>(queries) * kTopK * sizeof(std::int32_t));
    GuardedDeviceBuffer count(static_cast<std::size_t>(queries) * sizeof(std::int32_t));
    ids.fill(0x5a);
    count.fill(0x5a);
    const Tensor query(dquery.data(), DType::BF16, {kIndexDim, kIndexHeads, width, rows});
    const Tensor input(dinput.data(), DType::BF16, {kInputDim, width, rows});
    const Tensor weight(dweight.data(), DType::BF16, {kInputDim, kIndexHeads});
    const Tensor slots_t(dslots.data(), DType::I32, {width, rows});
    const Tensor lanes_t(dlanes.data(), DType::I32, {rows});
    Tensor ids_t(ids.data(), DType::I32, {kTopK, width, rows});
    Tensor count_t(count.data(), DType::I32, {width, rows});
    WorkspaceArena workspace(
        std::max<std::size_t>(ops::dsa_index_select_workspace_bytes(queries, max_visible), 256));
    ops::dsa_index_select(query, input, weight, state.view(), slots_t, lanes_t, max_visible, ids_t,
                          count_t, workspace, nullptr);
    cuda_synchronize();
    if (ids.verify_guards("dsa_index_select ids") + count.verify_guards("dsa_index_select count") !=
        0) {
        throw std::runtime_error("dsa_index_select wrote outside its outputs");
    }
    return {from_device<std::int32_t>(ids.data(), static_cast<std::size_t>(queries) * kTopK),
            from_device<std::int32_t>(count.data(), static_cast<std::size_t>(queries))};
}

// The FP64 scores of query t over its prefix [0, slot] from the lane's stored index codes.
// `magnitude` receives the largest per-slot sum of absolute head terms, the scale of the kernel's
// FP32 error.
std::vector<double> oracle_scores(const QueryInputs& in, int t, int slot,
                                  const std::vector<float>& keys, double& magnitude) {
    std::array<double, kIndexHeads> factor{};
    std::array<std::array<double, kIndexDim>, kIndexHeads> query{};
    for (int h = 0; h < kIndexHeads; ++h) {
        double dot = 0.0;
        for (int k = 0; k < kInputDim; ++k) {
            dot += static_cast<double>(in.input[static_cast<std::size_t>(t) * kInputDim + k]) *
                   in.head_weight[static_cast<std::size_t>(h) * kInputDim + k];
        }
        // dot is a multiple of 2^-12 below 3072 in magnitude: exact in FP32, so this is the
        // correct BF16 rounding of the represented projection.
        const double w = bf16_to_f32(f32_to_bf16(static_cast<float>(dot)));
        const auto group =
            quantize_group(&in.query[(static_cast<std::size_t>(t) * kIndexHeads + h) * kIndexDim]);
        for (int d = 0; d < kIndexDim; ++d) { query[h][d] = decode(group.codes[d], 127); }
        factor[h] = w * std::ldexp(1.0, static_cast<int>(group.scale) - 127) / kIndexDiv;
    }
    std::vector<double> score(static_cast<std::size_t>(slot) + 1);
    magnitude = 0.0;
    for (int p = 0; p <= slot; ++p) {
        const float* key = &keys[static_cast<std::size_t>(p) * kIndexDim];
        double total     = 0.0;
        double absolute  = 0.0;
        for (int h = 0; h < kIndexHeads; ++h) {
            double dot = 0.0;
            for (int d = 0; d < kIndexDim; ++d) { dot += query[h][d] * key[d]; }
            const double term = factor[h] * std::max(dot, 0.0);
            total += term;
            absolute += std::abs(term);
        }
        score[static_cast<std::size_t>(p)] = total;
        magnitude                          = std::max(magnitude, absolute);
    }
    return score;
}

// The lane's stored index keys decoded exactly, [C][128].
std::vector<float> decoded_index_keys(const State& state, int lane) {
    const auto codes  = state.logical(2, lane);
    const auto scales = state.logical(3, lane);
    std::vector<float> keys(codes.size());
    for (std::size_t i = 0; i < keys.size(); ++i) {
        keys[i] = static_cast<float>(decode(codes[i], scales[i / kIndexDim]));
    }
    return keys;
}

// Checks every query of a selection against the oracle. With exact_ties every choice must match;
// otherwise slots whose oracle score lies within the tie window of the 2048th may trade places.
int verify_select(const std::string& label, const State& state, const QueryInputs& in,
                  const std::vector<std::int32_t>& slots, const std::vector<std::int32_t>& lanes,
                  int max_visible, const SelectResult& actual, bool exact_ties) {
    const int rows  = static_cast<int>(lanes.size());
    const int width = static_cast<int>(slots.size()) / rows;
    std::vector<std::vector<float>> keys(static_cast<std::size_t>(state.lanes));
    int failures       = 0;
    int window_swaps   = 0;
    double largest_gap = 0.0; // of the swapped slots, relative to the row's magnitude
    for (int t = 0; t < width * rows; ++t) {
        const std::string column = label + " query " + std::to_string(t);
        const int lane           = lanes[static_cast<std::size_t>(t / width)];
        const int slot           = slots[static_cast<std::size_t>(t)];
        const std::int32_t* ids  = actual.ids.data() + static_cast<std::size_t>(t) * kTopK;
        const std::vector<std::int32_t> listed(ids, ids + kTopK);
        std::vector<std::int32_t> expected(kTopK, -1);
        const bool empty  = lane < 0 || lane >= state.lanes || slot < 0 || slot >= max_visible;
        const int visible = empty ? 0 : slot + 1;
        if (visible <= kTopK) {
            std::iota(expected.begin(), expected.begin() + visible, 0);
            failures += verify_exact((column + " prefix").c_str(), listed, expected);
            if (actual.count[static_cast<std::size_t>(t)] != visible) {
                std::cerr << column << ": count " << actual.count[static_cast<std::size_t>(t)]
                          << " != " << visible << '\n';
                ++failures;
            }
            continue;
        }
        auto& lane_keys = keys[static_cast<std::size_t>(lane)];
        if (lane_keys.empty()) { lane_keys = decoded_index_keys(state, lane); }
        double magnitude = 0.0;
        const auto score = oracle_scores(in, t, slot, lane_keys, magnitude);
        std::vector<int> order(static_cast<std::size_t>(visible));
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return score[a] > score[b]; });
        std::vector<int> chosen(order.begin(), order.begin() + kTopK);
        std::sort(chosen.begin(), chosen.end());
        const double threshold = score[static_cast<std::size_t>(order[kTopK - 1])];
        if (actual.count[static_cast<std::size_t>(t)] != kTopK) {
            std::cerr << column << ": count " << actual.count[static_cast<std::size_t>(t)]
                      << " != " << kTopK << '\n';
            ++failures;
            continue;
        }
        bool well_formed = true;
        for (int j = 0; j < kTopK; ++j) {
            well_formed =
                well_formed && ids[j] >= 0 && ids[j] < visible && (j == 0 || ids[j] > ids[j - 1]);
        }
        if (!well_formed) {
            std::cerr << column << ": malformed selected list\n";
            ++failures;
            continue;
        }
        std::vector<int> difference;
        std::set_symmetric_difference(listed.begin(), listed.end(), chosen.begin(), chosen.end(),
                                      std::back_inserter(difference));
        for (const int p : difference) {
            const double gap = std::abs(score[static_cast<std::size_t>(p)] - threshold);
            if (exact_ties || gap > kScoreTieWindow * magnitude) {
                std::cerr << column << ": slot " << p
                          << " differs from the oracle selection (score "
                          << score[static_cast<std::size_t>(p)] << ", threshold " << threshold
                          << ")\n";
                ++failures;
                break;
            }
            ++window_swaps;
            largest_gap = std::max(largest_gap, gap / magnitude);
        }
    }
    if (window_swaps != 0) {
        std::cout << label << ": " << window_swaps
                  << " slots differ within the score tie window, at most " << largest_gap
                  << " of the row's magnitude from the threshold\n";
    }
    return failures;
}

// A selection over two filled lanes of capacity C: rows read lanes `lanes` (an index outside the
// table gives empty columns), checked against the oracle and, for several rows, bit for bit
// against one call per row. With patterns > 0 the boundary falls inside exact tie groups.
int select_case(const std::string& name, int capacity, int max_visible,
                const std::vector<std::int32_t>& slots, const std::vector<std::int32_t>& lanes,
                std::uint32_t seed, int patterns = 0) {
    const std::string label = "dsa_index_select " + name;
    const KeyNorm norm(seed);
    State state(capacity, 2, seed + 1);
    for (int lane = 0; lane < 2; ++lane) {
        fill_lane(state, lane, std::min(capacity, max_visible + 64), norm,
                  seed + 100U * static_cast<std::uint32_t>(lane + 1), patterns);
    }
    const QueryInputs in      = make_queries(static_cast<int>(slots.size()), seed + 3);
    const SelectResult actual = run_select(state, in, slots, lanes, max_visible);
    int failures = verify_select(label, state, in, slots, lanes, max_visible, actual, patterns > 0);
    const int rows = static_cast<int>(lanes.size());
    if (rows > 1) {
        const int width = static_cast<int>(slots.size()) / rows;
        for (int row = 0; row < rows; ++row) {
            const auto begin = static_cast<std::ptrdiff_t>(row) * width;
            QueryInputs single;
            single.head_weight = in.head_weight;
            single.query.assign(in.query.begin() + begin * kIndexHeads * kIndexDim,
                                in.query.begin() + (begin + width) * kIndexHeads * kIndexDim);
            single.input.assign(in.input.begin() + begin * kInputDim,
                                in.input.begin() + (begin + width) * kInputDim);
            const SelectResult one = run_select(
                state, single,
                std::vector<std::int32_t>(slots.begin() + begin, slots.begin() + begin + width),
                {lanes[static_cast<std::size_t>(row)]}, max_visible);
            failures += verify_exact(
                (label + " row " + std::to_string(row) + " batched ids").c_str(),
                std::vector<std::int32_t>(actual.ids.begin() + begin * kTopK,
                                          actual.ids.begin() + (begin + width) * kTopK),
                one.ids);
        }
    }
    return failures + state.verify_guards(label);
}

// A selection whose row holds two kinds of slots: high(slot) slots score near the queries' maximum,
// each differently, and the others exactly zero (every head's dot is negative). The kernel samples
// every stride-th slot of a CTA's range for a first estimate of the 2048th score, so a pattern in
// step with the sample misleads it, and the selection must not depend on that.
template <class High>
int two_level_case(const std::string& name, int tokens, int queries, std::uint32_t seed,
                   High&& high) {
    const std::string label = "dsa_index_select " + name;
    const KeyNorm norm(seed);
    State state(tokens, 1, seed + 1);
    // The direction (+1, -1, +1, ...) has zero mean, so the key LayerNorm keeps its sign.
    const auto direction = [](std::size_t feature) { return feature % 2 == 0 ? 1.0F : -1.0F; };
    constexpr int kChunk = 8192;
    for (int first = 0; first < tokens; first += kChunk) {
        const int count = std::min(kChunk, tokens - first);
        TokenInputs in  = make_tokens(count, seed + 2 + static_cast<std::uint32_t>(first));
        in.index_key    = random_bf16(in.index_key.size(),
                                      seed + 3 + static_cast<std::uint32_t>(first), -0.1F, 0.1F);
        for (std::size_t i = 0; i < in.index_key.size(); ++i) {
            const int slot = first + static_cast<int>(i / kIndexDim);
            in.index_key[i] += high(slot) ? direction(i) : -direction(i);
        }
        round_to_bf16(in.index_key);
        std::vector<std::int32_t> slots(static_cast<std::size_t>(count));
        std::iota(slots.begin(), slots.end(), first);
        append_rows(state, in, slots, {0}, norm);
    }
    QueryInputs in = make_queries(queries, seed + 4);
    in.query       = random_bf16(in.query.size(), seed + 5, -0.1F, 0.1F);
    for (std::size_t i = 0; i < in.query.size(); ++i) { in.query[i] += direction(i); }
    round_to_bf16(in.query);
    std::fill(in.input.begin(), in.input.end(), 1.0F);
    std::fill(in.head_weight.begin(), in.head_weight.end(), 1.0F / 64.0F);
    const std::vector<std::int32_t> slots(static_cast<std::size_t>(queries), tokens - 1);
    const SelectResult actual = run_select(state, in, slots, {0}, tokens);
    return verify_select(label, state, in, slots, {0}, tokens, actual, false) +
           state.verify_guards(label);
}

// --- dsa_selected_attention ----------------------------------------------------------------------

// The attention output is an FP32-accumulated softmax-weighted sum whose weights carry at most
// 2^-16 relative error (each a sum of two BF16 values), rounded once to BF16 (relative <= 2^-8);
// the absolute term covers FP32 accumulation over at most 2048 decoded values of magnitude <= 10.
constexpr PointwiseCriterion attention_criterion() {
    return {/*absolute*/ 4.0e-4, /*relative*/ 4.0e-3};
}

struct AttentionCase {
    int selected_slots;     // S
    std::vector<int> count; // per query, [W*B] packed; -1 or > S exercises the zero output
    int rows;               // B
    std::uint32_t seed;
    float query_scale = 1.0F;
};

// The form of the rows attention reads: every row of both lanes behind a random slot-to-row map,
// or a window over lane 0, which serves every query row whatever its lane.
enum class RowForm : std::uint8_t { Mapped, Window };

// Two fully appended lanes of capacity 2560; row b reads lane b % 2 (row 2 of three, if present,
// lane 5: outside the table, so zero output). Each query lists `count` distinct random slots in
// random order. Every 13th slot of a mapped lane has no row, and attention skips it.
int attention_case(const AttentionCase& c, RowForm form = RowForm::Mapped) {
    constexpr int kCapacity = 2560;
    const int queries       = static_cast<int>(c.count.size());
    const int width         = queries / c.rows;
    const std::string label = "dsa_selected_attention S=" + std::to_string(c.selected_slots) +
                              " W*B=" + std::to_string(queries) + " q x" +
                              std::to_string(c.query_scale) +
                              (form == RowForm::Window ? " window" : "");
    const KeyNorm norm(c.seed);
    State state(kCapacity, 2, c.seed + 1);
    for (int lane = 0; lane < 2; ++lane) {
        fill_lane(state, lane, kCapacity, norm,
                  c.seed + 10U * static_cast<std::uint32_t>(lane + 1));
    }
    std::vector<std::int32_t> lanes(static_cast<std::size_t>(c.rows));
    for (int row = 0; row < c.rows; ++row) {
        lanes[static_cast<std::size_t>(row)] = row == 2 ? 5 : row % 2;
    }

    std::mt19937 generator(c.seed + 2);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(queries) * c.selected_slots, -1);
    for (int t = 0; t < queries; ++t) {
        std::vector<std::int32_t> order(kCapacity);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), generator);
        const int listed = std::clamp(c.count[static_cast<std::size_t>(t)], 0, c.selected_slots);
        std::copy_n(order.begin(), listed,
                    ids.begin() + static_cast<std::ptrdiff_t>(t) * c.selected_slots);
    }
    std::vector<float> q(static_cast<std::size_t>(queries) * kQueryHeads * kHeadDim);
    fill_uniform(q, c.seed + 3, -c.query_scale, c.query_scale);
    round_to_bf16(q);

    // Oracle over the lanes' stored rows, decoded exactly.
    std::array<std::array<std::vector<std::uint8_t>, 2>, 2> stored;
    for (int lane = 0; lane < 2; ++lane) {
        for (int p = 0; p < 2; ++p) { stored[lane][p] = state.logical(p, lane); }
    }
    const auto absent = [&](int slot) { return form == RowForm::Mapped && slot % 13 == 4; };
    auto value        = [&](int lane, int plane, int slot, int d) {
        if (absent(slot)) { return 0.0; }
        // The slot's row holds the key's features, then the value's.
        const std::size_t half =
            static_cast<std::size_t>(slot) * 2 + static_cast<std::size_t>(plane);
        return decode(stored[lane][0][half * kHeadDim + static_cast<std::size_t>(d)],
                      stored[lane][1][half * kGroups + static_cast<std::size_t>(d / kGroup)]);
    };
    // The device rows attention reads, [lanes][R][lead], and the map [lanes][C].
    const int row_lanes = form == RowForm::Mapped ? 2 : 1;
    std::vector<std::uint8_t> row_codes, row_scales;
    std::vector<std::uint16_t> row_map;
    for (int lane = 0; lane < row_lanes; ++lane) {
        std::vector<int> slot_of(kCapacity);
        std::iota(slot_of.begin(), slot_of.end(), 0);
        if (form == RowForm::Mapped) { std::shuffle(slot_of.begin(), slot_of.end(), generator); }
        std::vector<std::uint16_t> map(kCapacity, 0xFFFF);
        for (int row = 0; row < kCapacity; ++row) {
            const int slot = slot_of[static_cast<std::size_t>(row)];
            if (!absent(slot)) {
                map[static_cast<std::size_t>(slot)] = static_cast<std::uint16_t>(row);
            }
            const auto copy = [&](int plane, int lead, std::vector<std::uint8_t>& to) {
                const auto from =
                    stored[lane][plane].begin() + static_cast<std::ptrdiff_t>(slot) * lead;
                to.insert(to.end(), from, from + lead);
            };
            copy(0, kKvRows, row_codes);
            copy(1, 2 * kGroups, row_scales);
        }
        row_map.insert(row_map.end(), map.begin(), map.end());
    }
    std::vector<double> expected(q.size(), 0.0);
    for (int t = 0; t < queries; ++t) {
        const int lane  = form == RowForm::Window ? 0 : lanes[static_cast<std::size_t>(t / width)];
        const int count = c.count[static_cast<std::size_t>(t)];
        if (lane >= 2 || count <= 0 || count > c.selected_slots) { continue; }
        const std::int32_t* listed = &ids[static_cast<std::size_t>(t) * c.selected_slots];
        for (int h = 0; h < kQueryHeads; ++h) {
            const float* query = &q[(static_cast<std::size_t>(t) * kQueryHeads + h) * kHeadDim];
            std::vector<double> weight(static_cast<std::size_t>(count));
            double maximum = -std::numeric_limits<double>::infinity();
            for (int j = 0; j < count; ++j) {
                double dot = 0.0;
                for (int d = 0; d < kHeadDim; ++d) {
                    dot += query[d] * value(lane, 0, listed[j], d);
                }
                weight[static_cast<std::size_t>(j)] =
                    absent(listed[j]) ? -std::numeric_limits<double>::infinity() : dot / 16.0;
                maximum = std::max(maximum, weight[static_cast<std::size_t>(j)]);
            }
            if (std::isinf(maximum)) { continue; } // no listed slot has a row: zero output
            double total = 0.0;
            for (auto& w : weight) {
                w = std::exp(w - maximum);
                total += w;
            }
            for (int d = 0; d < kHeadDim; ++d) {
                double sum = 0.0;
                for (int j = 0; j < count; ++j) {
                    sum += weight[static_cast<std::size_t>(j)] * value(lane, 1, listed[j], d);
                }
                expected[(static_cast<std::size_t>(t) * kQueryHeads + h) * kHeadDim + d] =
                    sum / total;
            }
        }
    }

    const Upload dq(encode_bf16(q)), dids(ids), dcount(c.count), dlanes(lanes);
    const Upload dcodes(row_codes), dscales(row_scales), dmap(row_map);
    const ops::DsaRows rows{
        .codes  = Tensor(dcodes.data(), DType::U8, {kKvRows, kCapacity, row_lanes}),
        .scales = Tensor(dscales.data(), DType::U8, {2 * kGroups, kCapacity, row_lanes}),
        .map = form == RowForm::Mapped ? Tensor(dmap.data(), DType::U8, {2, kCapacity, row_lanes})
                                       : Tensor()};
    GuardedDeviceBuffer out(q.size() * sizeof(std::uint16_t));
    out.fill(0x7f);
    const Tensor q_t(dq.data(), DType::BF16, {kHeadDim, kQueryHeads, width, c.rows});
    const Tensor ids_t(dids.data(), DType::I32, {c.selected_slots, width, c.rows});
    const Tensor count_t(dcount.data(), DType::I32, {width, c.rows});
    const Tensor lanes_t(dlanes.data(), DType::I32, {c.rows});
    Tensor out_t(out.data(), DType::BF16, {kHeadDim, kQueryHeads, width, c.rows});
    WorkspaceArena workspace(std::max<std::size_t>(
        ops::dsa_selected_attention_workspace_bytes(queries, c.selected_slots), 256));
    ops::dsa_selected_attention(q_t, ids_t, count_t, lanes_t, rows, out_t, workspace, nullptr);
    cuda_synchronize();
    int failures = verify_pointwise(label, from_device_bf16(out.data(), expected.size()), expected,
                                    attention_criterion());
    return failures + out.verify_guards(label + " out") + state.verify_guards(label);
}

// --- dsa_row_fetch -------------------------------------------------------------------------------

// Rounds of W columns over two of three lanes (and one lane outside the table), each listing up to
// S slots drawn from a window of 2 S slots that moves on by `drift` slots a round, so rounds share
// slots and evict old rows. Every fourth round first rewrites some slots, cached ones included.
// After each round the oracle checks, for every lane, that each listed slot has a row with the
// state's exact bytes, that map and owners agree and no row serves two slots, that a slot cached
// before the round and still cached kept its row, that a rewritten slot not listed since has none,
// and that no evicted slot was used more recently than an unused one that stayed.
struct RowFetchCase {
    int slots_per_query;
    int width;
    int cached_rows;
    int rounds;
    int drift;
    int capacity;
    std::uint32_t seed;
};

int row_fetch_case(const RowFetchCase& test) {
    const auto [slots_per_query, width, cached_rows, rounds, drift, capacity, seed] = test;
    constexpr int kLanes                                                            = 3;
    const std::string label = "dsa_row_fetch S=" + std::to_string(slots_per_query) +
                              " W=" + std::to_string(width) + " R=" + std::to_string(cached_rows);
    const KeyNorm norm(seed);
    State state(capacity, kLanes, seed + 1, cached_rows);
    for (int lane = 0; lane < kLanes; ++lane) {
        fill_lane(state, lane, capacity, norm, seed + 10U * static_cast<std::uint32_t>(lane + 1));
    }
    std::mt19937 generator(seed + 2);
    // Per lane and slot, the last round that listed it, and the lane's map after its last round.
    std::vector<std::vector<int>> last_use(kLanes, std::vector<int>(capacity, -1));
    std::vector<std::vector<std::uint16_t>> before;
    before.reserve(kLanes);
    for (int lane = 0; lane < kLanes; ++lane) { before.push_back(state.cache.lane_map(lane)); }
    WorkspaceArena workspace(ops::dsa_row_fetch_workspace_bytes(slots_per_query, width, 3));
    int failures      = 0;
    int evictions     = 0;
    const auto expect = [&](bool condition, int round, const char* what) {
        if (condition || failures > 8) { return; }
        std::cerr << label << " round " << round << ": " << what << '\n';
        ++failures;
    };
    for (int round = 0; round < rounds; ++round) {
        if (round % 4 == 3) {
            std::vector<std::int32_t> rewritten(capacity);
            std::iota(rewritten.begin(), rewritten.end(), 0);
            std::shuffle(rewritten.begin(), rewritten.end(), generator);
            rewritten.resize(300);
            append_rows(state, make_tokens(300, seed + 100U + static_cast<std::uint32_t>(round)),
                        rewritten, {round % kLanes}, norm);
            const auto map = state.cache.lane_map(round % kLanes);
            for (const int slot : rewritten) {
                expect(map[static_cast<std::size_t>(slot)] == 0xFFFF, round,
                       "a rewritten slot kept its cached row");
                before[static_cast<std::size_t>(round % kLanes)][static_cast<std::size_t>(slot)] =
                    0xFFFF;
            }
        }
        const std::vector<std::int32_t> lanes{round % kLanes, 7, (round + 1) % kLanes};
        const int window = std::min(capacity, 2 * slots_per_query);
        std::vector<std::int32_t> ids;
        std::vector<int> counts;
        std::vector<std::vector<bool>> listed(kLanes, std::vector<bool>(capacity, false));
        for (const int lane : lanes) {
            for (int column = 0; column < width; ++column) {
                std::vector<std::int32_t> order(static_cast<std::size_t>(window));
                std::iota(order.begin(), order.end(), round * drift);
                std::shuffle(order.begin(), order.end(), generator);
                // Counts outside [0, S] list nothing.
                const int kind = static_cast<int>(generator() % 8U);
                const int count =
                    kind == 0   ? -1
                    : kind == 1 ? slots_per_query + 1
                                : static_cast<int>(generator() %
                                                   (static_cast<unsigned>(slots_per_query) + 1U));
                counts.push_back(count);
                for (int i = 0; i < slots_per_query; ++i) {
                    const int slot = order[static_cast<std::size_t>(i)] % (capacity + 5);
                    ids.push_back(slot);
                    if (lane < kLanes && slot < capacity && count <= slots_per_query && i < count) {
                        listed[static_cast<std::size_t>(lane)][static_cast<std::size_t>(slot)] =
                            true;
                    }
                }
            }
        }
        const Upload dids(ids), dcounts(counts), dlanes(lanes);
        auto cache = state.cache.view();
        ops::dsa_row_fetch(Tensor(dids.data(), DType::I32, {slots_per_query, width, 3}),
                           Tensor(dcounts.data(), DType::I32, {width, 3}),
                           Tensor(dlanes.data(), DType::I32, {3}), state.view(), cache, workspace,
                           nullptr);
        cuda_synchronize();
        const auto cells = RowCache::cells(cached_rows, kLanes);
        const auto codes =
            from_device<std::uint8_t>(state.cache.codes.data(), cells * std::size_t{kKvRows});
        const auto scales = from_device<std::uint8_t>(state.cache.scales.data(), cells * 4);
        const auto owners = from_device<std::int32_t>(state.cache.owners.data(), cells);
        for (int lane = 0; lane < kLanes; ++lane) {
            const auto at          = static_cast<std::size_t>(lane);
            const auto map         = state.cache.lane_map(lane);
            const auto state_codes = state.logical(0, lane);
            const auto state_scale = state.logical(1, lane);
            const bool served      = lane == lanes[0] || lane == lanes[2];
            std::vector<bool> taken(static_cast<std::size_t>(cached_rows), false);
            int newest_evicted = -1;
            int oldest_kept    = std::numeric_limits<int>::max();
            for (int slot = 0; slot < capacity; ++slot) {
                const auto s   = static_cast<std::size_t>(slot);
                const int row  = map[s];
                const bool was = before[at][s] != 0xFFFF;
                expect(!listed[at][s] || row < cached_rows, round, "a listed slot has no row");
                if (listed[at][s]) { last_use[at][s] = round; }
                if (row == 0xFFFF) {
                    if (was) {
                        newest_evicted = std::max(newest_evicted, last_use[at][s]);
                        ++evictions;
                    }
                    continue;
                }
                if (row >= cached_rows) {
                    expect(false, round, "the map holds an invalid row");
                    continue;
                }
                expect(!taken[static_cast<std::size_t>(row)], round, "a row serves two slots");
                taken[static_cast<std::size_t>(row)] = true;
                expect(was || listed[at][s], round, "an unlisted slot entered the cache");
                expect(!was || before[at][s] == row, round, "a cached slot changed its row");
                if (!listed[at][s]) { oldest_kept = std::min(oldest_kept, last_use[at][s]); }
                const std::size_t physical =
                    at * static_cast<std::size_t>(cached_rows) + static_cast<std::size_t>(row);
                expect(owners[physical] == slot, round, "a row's owner differs from the map");
                expect(
                    std::equal(state_codes.begin() + static_cast<std::ptrdiff_t>(slot) * kKvRows,
                               state_codes.begin() +
                                   static_cast<std::ptrdiff_t>(slot + 1) * kKvRows,
                               codes.begin() + static_cast<std::ptrdiff_t>(physical * kKvRows)) &&
                        std::equal(state_scale.begin() + static_cast<std::ptrdiff_t>(slot) * 4,
                                   state_scale.begin() + static_cast<std::ptrdiff_t>(slot + 1) * 4,
                                   scales.begin() + static_cast<std::ptrdiff_t>(physical * 4)),
                    round, "a cached row differs from the state");
            }
            expect(newest_evicted <= oldest_kept, round, "a recently used row was evicted first");
            expect(served || map == before[at], round, "a lane outside the call changed");
            before[at] = map;
        }
    }
    expect(evictions > 0, rounds, "no round evicted a row");
    return failures + state.verify_guards(label);
}

std::vector<int> random_counts(int queries, int lo, int hi, std::uint32_t seed) {
    std::mt19937 generator(seed);
    std::uniform_int_distribution<int> distribution(lo, hi);
    std::vector<int> counts(static_cast<std::size_t>(queries));
    for (auto& count : counts) { count = distribution(generator); }
    return counts;
}

// --- argument validation -------------------------------------------------------------------------

int invalid_argument_cases() {
    State state(128, 1, 3U);
    const KeyNorm norm(5U);
    GuardedDeviceBuffer buffer(std::size_t{1} << 20);
    const std::vector<std::int32_t> one_slot{0};
    const Upload slots(one_slot), lanes(one_slot);
    const Tensor slots_t(slots.data(), DType::I32, {1, 1});
    const Tensor lanes_t(lanes.data(), DType::I32, {1});
    WorkspaceArena workspace(std::size_t{1} << 20);
    int failures = 0;
    failures += expect_invalid_argument(
        [&] {
            const Tensor kv(buffer.data(), DType::BF16, {kHeadDim, 1, 1});
            const Tensor key(buffer.data(), DType::BF16, {kIndexDim, 1, 1});
            auto view  = state.view();
            auto cache = state.cache.view();
            ops::dsa_state_append(kv, key, norm.weight_tensor(), norm.bias_tensor(), slots_t,
                                  lanes_t, view, cache, nullptr);
        },
        "dsa_state_append accepted a 256-row kv");
    failures += expect_invalid_argument(
        [&] {
            const Tensor kv(buffer.data(), DType::BF16, {kKvRows, 1, 1});
            const Tensor key(state.planes[0].data(), DType::BF16, {kIndexDim, 1, 1});
            auto view  = state.view();
            auto cache = state.cache.view();
            ops::dsa_state_append(kv, key, norm.weight_tensor(), norm.bias_tensor(), slots_t,
                                  lanes_t, view, cache, nullptr);
        },
        "dsa_state_append accepted an input inside the state");
    failures += expect_invalid_argument(
        [&] {
            auto view      = state.view();
            view.kv_scales = view.index_codes.slice(0, 0, 4);
            const Tensor kv(buffer.data(), DType::BF16, {kKvRows, 1, 1});
            const Tensor key(static_cast<std::uint8_t*>(buffer.data()) + 4096, DType::BF16,
                             {kIndexDim, 1, 1});
            auto cache = state.cache.view();
            ops::dsa_state_append(kv, key, norm.weight_tensor(), norm.bias_tensor(), slots_t,
                                  lanes_t, view, cache, nullptr);
        },
        "dsa_state_append accepted aliased state planes");
    failures += expect_invalid_argument(
        [&] {
            auto* base = static_cast<std::uint8_t*>(buffer.data());
            const Tensor query(base, DType::BF16, {kIndexDim, kIndexHeads, 1, 1});
            const Tensor input(base + 4096, DType::BF16, {kInputDim, 1, 1});
            const Tensor weight(base + 16384, DType::BF16, {kInputDim, kIndexHeads});
            Tensor ids(base + 65536, DType::I32, {kTopK, 1, 1});
            Tensor count(base + 131072, DType::I32, {1, 1});
            ops::dsa_index_select(query, input, weight, state.view(), slots_t, lanes_t, 129, ids,
                                  count, workspace, nullptr);
        },
        "dsa_index_select accepted max_visible_tokens past the capacity");
    failures += expect_invalid_argument(
        [&] {
            auto* base = static_cast<std::uint8_t*>(buffer.data());
            const Tensor q(base, DType::BF16, {kHeadDim, kQueryHeads, 1, 1});
            const Tensor ids(base + 16384, DType::I32, {kTopK + 1, 1, 1});
            const Tensor count(base + 65536, DType::I32, {1, 1});
            Tensor out(base + 131072, DType::BF16, {kHeadDim, kQueryHeads, 1, 1});
            ops::dsa_selected_attention(q, ids, count, lanes_t, state.cache.view().rows, out,
                                        workspace, nullptr);
        },
        "dsa_selected_attention accepted 2049 selected slots");
    failures += expect_invalid_argument(
        [&] {
            auto* base = static_cast<std::uint8_t*>(buffer.data());
            const Tensor q(base, DType::BF16, {kHeadDim, kQueryHeads, 1, 1});
            const Tensor ids(base + 16384, DType::I32, {kTopK, 1, 1});
            const Tensor count(base + 65536, DType::I32, {1, 1});
            Tensor out(state.cache.codes.data(), DType::BF16, {kHeadDim, kQueryHeads, 1, 1});
            ops::dsa_selected_attention(q, ids, count, lanes_t, state.cache.view().rows, out,
                                        workspace, nullptr);
        },
        "dsa_selected_attention accepted an output inside the rows");
    failures += expect_invalid_argument(
        [&] {
            auto* base = static_cast<std::uint8_t*>(buffer.data());
            const Tensor ids(base, DType::I32, {65, 1, 1});
            const Tensor count(base + 4096, DType::I32, {1, 1});
            auto cache = state.cache.view();
            ops::dsa_row_fetch(ids, count, lanes_t, state.view(), cache, workspace, nullptr);
        },
        "dsa_row_fetch accepted more slots than the cache holds");
    return failures;
}

// The workspace sizes bound every narrower call and shorter prefix, which a caller that sizes one
// workspace for a range of calls relies on.
int verify_workspace_bounds() {
    int failures = 0;
    for (const std::int32_t queries : {1, 12, 32, 300}) {
        for (const std::int32_t visible : {4096, 94080, 409600}) {
            const std::size_t select  = ops::dsa_index_select_workspace_bytes(queries, visible);
            const std::size_t attend  = ops::dsa_selected_attention_workspace_bytes(queries, kTopK);
            std::size_t select_needed = 0;
            std::size_t attend_needed = 0;
            for (std::int32_t q = 1; q <= queries; ++q) {
                const std::int32_t splits = ops::detail::sparse_attention_splits(1, q, kTopK);
                if (splits > 1) {
                    attend_needed = std::max(attend_needed, static_cast<std::size_t>(q) * 16 *
                                                                static_cast<std::size_t>(splits) *
                                                                258 * sizeof(float));
                }
                for (std::int32_t v = ops::kDsaTopK + 64; v <= visible; v += 4096) {
                    const auto chunk =
                        static_cast<std::size_t>(ops::detail::dsa_score_chunk_queries(q, v));
                    select_needed = std::max(select_needed,
                                             chunk * static_cast<std::size_t>(v) * sizeof(float));
                }
            }
            if (select < select_needed || attend < attend_needed) {
                std::cout << "FAIL workspace bounds at " << queries << " queries, " << visible
                          << " tokens\n";
                ++failures;
            }
        }
    }
    return failures;
}

int run_full() {
    int failures = verify_workspace_bounds();
    failures += append_case();
    // Two rows over both lanes plus padding, a lane outside the table and a slot past
    // max_visible_tokens; prefixes at and around the 2048 boundary and up to 9001 tokens, which a
    // select CTA cluster per query holds in shared memory.
    failures += select_case("boundary", 9216, 9001,
                            {-1, 0,    5,    2047, 2048, 2049, 2050, 4000, 8990, 9000, 9100,
                             3,  2048, 2051, 6000, 7000, 8191, 8192, 8193, 8999, 9000, 9000},
                            {1, 0}, 101U);
    failures += select_case("lane outside the table", 4096, 4096, {4095, 3000}, {7}, 103U);
    // Twenty queries at staggered frontiers and single-query decode at the smallest ranked
    // prefix and the largest unranked one (no workspace).
    {
        std::vector<std::int32_t> slots(20);
        for (int i = 0; i < 20; ++i) { slots[static_cast<std::size_t>(i)] = 2200 + 331 * i; }
        failures += select_case("twenty queries", 9216, 9000, slots, {0}, 107U);
    }
    failures += select_case("decode ranked", 2112, 2049, {2048}, {1}, 109U);
    failures += select_case("decode unranked", 2048, 2048, {2047}, {0}, 113U);
    // The 2048th score inside an exact tie group: the lowest tied slots win, with one CTA (4096
    // tokens) and a cluster over several listing tiles (40000 tokens).
    failures += select_case("ties", 4096, 4096, {2100, 3000, 4095}, {0}, 127U, 6);
    failures += select_case("ties long", 40000, 40000, {39999, 30123, 20000}, {1}, 131U, 7);
    // 70 decode-like queries at 131,072 visible tokens: two score chunks of 64 and 6 queries,
    // selected with clusters of two and eight CTAs per query.
    {
        constexpr int kCapacity = 131072;
        std::vector<std::int32_t> slots(70);
        for (int i = 0; i < 70; ++i) {
            slots[static_cast<std::size_t>(i)] = kCapacity - 1 - 997 * i;
        }
        failures += select_case("two chunks", kCapacity, kCapacity, slots, {0}, 137U);
    }
    // Rows that mislead the sample of every second slot, with one CTA per query (90 queries) and a
    // cluster (one): only sampled slots are high, so too few candidates reach the estimate; only
    // the others are, so a CTA's candidates exceed its shared memory; and one slot in a hundred is
    // high, so the 2048th score is one of thousands of tied zeros, of which a CTA collects 2048.
    const auto even = [](int slot) { return slot % 2 == 0; };
    const auto odd  = [](int slot) { return slot % 2 != 0; };
    const auto rare = [](int slot) { return slot % 100 == 0; };
    failures += two_level_case("too few candidates", 12288, 90, 139U, even);
    failures += two_level_case("too many candidates", 12288, 90, 149U, odd);
    failures += two_level_case("tied zeros", 12288, 90, 151U, rare);
    failures += two_level_case("too few candidates, cluster", 96000, 1, 157U, even);
    failures += two_level_case("too many candidates, cluster", 96000, 1, 163U, odd);
    failures += two_level_case("tied zeros, cluster", 96000, 1, 167U, rare);

    // Few queries split each query's slots across CTAs; 172 queries fill the GPU unsplit.
    failures += attention_case({kTopK, {kTopK, 1}, 2, 401U});
    failures += attention_case({kTopK, {kTopK}, 1, 409U});
    failures += attention_case({520, {520, 64, 65, 127, 128, 129, 1, 0}, 2, 419U});
    failures += attention_case({kTopK, {kTopK, 300, 2}, 3, 421U, 12.0F});
    {
        std::vector<int> counts = random_counts(172, 1, kTopK, 431U);
        counts[3]               = -1;
        counts[17]              = 0;
        counts[40]              = kTopK + 1;
        failures += attention_case({kTopK, counts, 2, 433U});
    }
    failures += attention_case({kTopK, random_counts(16, 1, kTopK, 439U), 2, 443U, 6.0F});
    failures += attention_case({kTopK, {kTopK, 700, 1, 0}, 2, 449U}, RowForm::Window);
    // A cache of exactly the slots a round can list, a roomier one, and the widest fetch.
    failures += row_fetch_case({64, 2, 128, 40, 16, 2560, 601U});
    failures += row_fetch_case({200, 1, 700, 40, 50, 2560, 607U});
    failures += row_fetch_case({kTopK, 4, ops::kDsaMaximumFetch, 8, 2 * kTopK, 20480, 613U});
    failures += invalid_argument_cases();
    return failures;
}

// Reduced cases covering every kernel once for compute-sanitizer.
int run_sanitizer() {
    int failures = verify_workspace_bounds();
    failures += append_case();
    failures += select_case("sanitizer", 3072, 3000, {-1, 7, 2999, 2500}, {0, 1}, 501U);
    // Two queries past one CTA's shared memory: a select CTA cluster per query.
    failures += select_case("sanitizer cluster", 9216, 9100, {9099, 8500}, {1}, 503U, 5);
    // The whole-row fallback with one CTA per query, then with a cluster of two whose CTAs sample
    // their ranges, and that cluster selecting among its candidates.
    const auto even = [](int slot) { return slot % 2 == 0; };
    const auto odd  = [](int slot) { return slot % 2 != 0; };
    failures += two_level_case("sanitizer fallback", 12288, 90, 505U, odd);
    failures += two_level_case("sanitizer cluster fallback", 12800, 43, 507U, even);
    failures += two_level_case("sanitizer cluster candidates", 12800, 43, 513U, odd);
    failures += attention_case({520, {520, 0, 33}, 1, 509U});
    failures += attention_case({64, random_counts(172, 0, 64, 511U), 2, 521U});
    failures += attention_case({64, {64, 9}, 1, 523U}, RowForm::Window);
    failures += row_fetch_case({64, 2, 128, 6, 128, 2560, 541U});
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (require_cuda() != 0) { return 1; }
    try {
        const int failures = sanitizer_scope(argc, argv) ? run_sanitizer() : run_full();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " dsa\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "dsa: " << error.what() << '\n';
        return 1;
    }
}
