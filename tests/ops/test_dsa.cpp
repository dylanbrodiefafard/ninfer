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
#include "ninfer/ops/dsa.h"
#include "ops/launcher/dsa.h"
#include "ops/moe_a8_activation_reference.h"
#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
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

// Device planes of a paged DSA state of `lanes` block-table rows of capacity C (a multiple of 64)
// each, plus kSparePages pages no lane maps. Physical pages are a seeded permutation, so every
// lane's logical pages are scattered and interleaved with other lanes'. Every byte starts as a
// sentinel so tests see which bytes an Op wrote.
struct State {
    static constexpr std::uint8_t kSentinel = 0xcd;
    static constexpr int kSparePages        = 3;
    static constexpr int kPlanes            = 6;
    // Lead bytes per token of each plane, in DsaPagedState order.
    static constexpr std::array<int, kPlanes> kLead{kHeadDim, kHeadDim,  kGroups,
                                                    kGroups,  kIndexDim, 1};

    State(int capacity_in, int lanes_in, std::uint32_t seed)
        : capacity(capacity_in), lanes(lanes_in), logical_pages(capacity_in / kPageTokens),
          pages(lanes_in * logical_pages + kSparePages),
          table(static_cast<std::size_t>(logical_pages) * lanes_in) {
        if (capacity_in % kPageTokens != 0) {
            throw std::invalid_argument("test state capacity must be whole pages");
        }
        for (int p = 0; p < kPlanes; ++p) {
            planes.emplace_back(static_cast<std::size_t>(kLead[p]) * kPageTokens * pages);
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

    void unmap(int lane, int logical_page) {
        table[static_cast<std::size_t>(lane) * logical_pages + logical_page] = -1;
        device_table.copy_from_host(table.data(), device_table.bytes);
    }

    // Overwrites slots [0, scales.size()) of the lane's index key: codes [slots][128], one scale
    // byte per slot.
    void store_index(int lane, const std::vector<std::uint8_t>& codes,
                     const std::vector<std::uint8_t>& scales) {
        for (std::size_t slot = 0; slot < scales.size(); ++slot) {
            const std::size_t physical =
                static_cast<std::size_t>(page_of(lane, static_cast<int>(slot))) * kPageTokens +
                slot % kPageTokens;
            planes[4].copy_from_host(&codes[slot * kIndexDim], kIndexDim, physical * kIndexDim);
            planes[5].copy_from_host(&scales[slot], 1, physical);
        }
    }

    // Plane p of `lane` gathered into slot order [C][lead], bytes; zero in an unmapped page.
    std::vector<std::uint8_t> logical(int p, int lane) const {
        const auto bytes = from_device<std::uint8_t>(planes[p].data(), planes[p].bytes());
        const auto lead  = static_cast<std::size_t>(kLead[p]);
        std::vector<std::uint8_t> out(lead * capacity);
        for (int slot = 0; slot < capacity; ++slot) {
            if (page_of(lane, slot) < 0) { continue; }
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
        return {plane(0),
                plane(1),
                plane(2),
                plane(3),
                plane(4),
                plane(5),
                Tensor(device_table.p, DType::I32, {logical_pages, lanes})};
    }

    // Guards, and every byte of the spare pages (which no lane maps) is still the sentinel.
    int verify_guards(const std::string& label) const {
        int failures = 0;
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
    std::vector<GuardedDeviceBuffer> planes;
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
            lane.store(plane, slot, group, g * kGroup);
            lane.planes[2 + plane][static_cast<std::size_t>(slot) * kGroups + g] = group.scale;
        }
    }
    std::vector<int> ambiguous;
    std::array<float, kIndexDim> alternate{};
    const auto normalized =
        oracle_key_norm(&in.index_key[static_cast<std::size_t>(token) * kIndexDim], norm.weight,
                        norm.bias, ambiguous, alternate);
    const GroupCodes group = quantize_group(normalized.data());
    lane.store(4, slot, group, 0);
    lane.planes[5][static_cast<std::size_t>(slot)] = group.scale;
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
    auto view = state.view();
    ops::dsa_state_append(kv, key, norm.weight_tensor(), norm.bias_tensor(), slots_t, lanes_t, view,
                          nullptr);
    cuda_synchronize();
}

// Compares one lane's planes exactly with the oracle; an index row may instead match one of its
// ambiguous-rounding alternates.
int verify_lane(const std::string& label, const State& state, int lane, LaneContents expected) {
    int failures = 0;
    static const std::array<const char*, State::kPlanes> kNames{
        "k codes", "v codes", "k scales", "v scales", "index codes", "index scales"};
    std::array<std::vector<std::uint8_t>, State::kPlanes> actual;
    for (int p = 0; p < State::kPlanes; ++p) { actual[p] = state.logical(p, lane); }
    int alternates_taken = 0;
    for (int slot = 0; slot < state.capacity; ++slot) {
        const auto& options = expected.index_alternates[static_cast<std::size_t>(slot)];
        const auto* codes   = &actual[4][static_cast<std::size_t>(slot) * kIndexDim];
        const auto scale    = actual[5][static_cast<std::size_t>(slot)];
        if (std::equal(codes, codes + kIndexDim,
                       &expected.planes[4][static_cast<std::size_t>(slot) * kIndexDim]) &&
            scale == expected.planes[5][static_cast<std::size_t>(slot)]) {
            continue;
        }
        for (const GroupCodes& option : options) {
            if (std::equal(codes, codes + kIndexDim, option.codes.begin()) &&
                scale == option.scale) {
                // Adopt the alternate so the exact plane comparison below passes.
                std::copy(codes, codes + kIndexDim,
                          expected.planes[4].begin() +
                              static_cast<std::ptrdiff_t>(slot) * kIndexDim);
                expected.planes[5][static_cast<std::size_t>(slot)] = scale;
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
    const auto codes  = state.logical(4, lane);
    const auto scales = state.logical(5, lane);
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
    int failures     = 0;
    int window_swaps = 0;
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
        auto score       = oracle_scores(in, t, slot, lane_keys, magnitude);
        for (int p = 0; p < visible; ++p) {
            if (state.page_of(lane, p) < 0) {
                score[static_cast<std::size_t>(p)] = -std::numeric_limits<double>::infinity();
            }
        }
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
        }
    }
    if (window_swaps != 0) {
        std::cout << label << ": " << window_swaps << " slots differ within the score tie window\n";
    }
    return failures;
}

// Every query of a call must select exactly what it selects as a row of one column, which is scored
// in scalar FP32.
int verify_columns(const std::string& label, State& state, const QueryInputs& in,
                   const std::vector<std::int32_t>& slots, const std::vector<std::int32_t>& lanes,
                   int max_visible, const SelectResult& actual) {
    const std::size_t width = slots.size() / lanes.size();
    std::vector<std::int32_t> column_lanes(slots.size());
    for (std::size_t t = 0; t < slots.size(); ++t) { column_lanes[t] = lanes[t / width]; }
    const SelectResult columns = run_select(state, in, slots, column_lanes, max_visible);
    return verify_exact((label + " ids against single columns").c_str(), actual.ids, columns.ids) +
           verify_exact((label + " counts against single columns").c_str(), actual.count,
                        columns.count);
}

// A selection over two filled lanes of capacity C: rows read lanes `lanes` (an index outside the
// table gives empty columns), checked against the oracle, exactly against single columns and, for
// several rows, against one call per row. With patterns > 0 the boundary falls inside exact tie
// groups.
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
    failures += verify_columns(label, state, in, slots, lanes, max_visible, actual);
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

// Two fully appended lanes of capacity 2560; row b reads lane b % 2 (row 2 of three, if present,
// lane 5: outside the table, so zero output). Each query lists `count` distinct random slots in
// random order.
int attention_case(const AttentionCase& c) {
    constexpr int kCapacity = 2560;
    const int queries       = static_cast<int>(c.count.size());
    const int width         = queries / c.rows;
    const std::string label = "dsa_selected_attention S=" + std::to_string(c.selected_slots) +
                              " W*B=" + std::to_string(queries) + " q x" +
                              std::to_string(c.query_scale);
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
    std::array<std::array<std::vector<std::uint8_t>, 4>, 2> stored;
    for (int lane = 0; lane < 2; ++lane) {
        for (int p = 0; p < 4; ++p) { stored[lane][p] = state.logical(p, lane); }
    }
    auto value = [&](int lane, int plane, int slot, int d) {
        return decode(
            stored[lane][plane][static_cast<std::size_t>(slot) * kHeadDim + d],
            stored[lane][2 + plane][static_cast<std::size_t>(slot) * kGroups + d / kGroup]);
    };
    std::vector<double> expected(q.size(), 0.0);
    for (int t = 0; t < queries; ++t) {
        const int lane  = lanes[static_cast<std::size_t>(t / width)];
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
                weight[static_cast<std::size_t>(j)] = dot / 16.0;
                maximum = std::max(maximum, weight[static_cast<std::size_t>(j)]);
            }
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
    GuardedDeviceBuffer out(q.size() * sizeof(std::uint16_t));
    out.fill(0x7f);
    const Tensor q_t(dq.data(), DType::BF16, {kHeadDim, kQueryHeads, width, c.rows});
    const Tensor ids_t(dids.data(), DType::I32, {c.selected_slots, width, c.rows});
    const Tensor count_t(dcount.data(), DType::I32, {width, c.rows});
    const Tensor lanes_t(dlanes.data(), DType::I32, {c.rows});
    Tensor out_t(out.data(), DType::BF16, {kHeadDim, kQueryHeads, width, c.rows});
    WorkspaceArena workspace(std::max<std::size_t>(
        ops::dsa_selected_attention_workspace_bytes(queries, c.selected_slots), 256));
    ops::dsa_selected_attention(q_t, ids_t, count_t, lanes_t, state.view(), out_t, workspace,
                                nullptr);
    cuda_synchronize();
    int failures = verify_pointwise(label, from_device_bf16(out.data(), expected.size()), expected,
                                    attention_criterion());
    return failures + out.verify_guards(label + " out") + state.verify_guards(label);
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
            auto view = state.view();
            ops::dsa_state_append(kv, key, norm.weight_tensor(), norm.bias_tensor(), slots_t,
                                  lanes_t, view, nullptr);
        },
        "dsa_state_append accepted a 256-row kv");
    failures += expect_invalid_argument(
        [&] {
            const Tensor kv(buffer.data(), DType::BF16, {kKvRows, 1, 1});
            const Tensor key(state.planes[0].data(), DType::BF16, {kIndexDim, 1, 1});
            auto view = state.view();
            ops::dsa_state_append(kv, key, norm.weight_tensor(), norm.bias_tensor(), slots_t,
                                  lanes_t, view, nullptr);
        },
        "dsa_state_append accepted an input inside the state");
    failures += expect_invalid_argument(
        [&] {
            auto view    = state.view();
            view.v_codes = view.k_codes;
            const Tensor kv(buffer.data(), DType::BF16, {kKvRows, 1, 1});
            const Tensor key(static_cast<std::uint8_t*>(buffer.data()) + 4096, DType::BF16,
                             {kIndexDim, 1, 1});
            ops::dsa_state_append(kv, key, norm.weight_tensor(), norm.bias_tensor(), slots_t,
                                  lanes_t, view, nullptr);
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
            ops::dsa_selected_attention(q, ids, count, lanes_t, state.view(), out, workspace,
                                        nullptr);
        },
        "dsa_selected_attention accepted 2049 selected slots");
    failures += expect_invalid_argument(
        [&] {
            auto* base = static_cast<std::uint8_t*>(buffer.data());
            const Tensor q(base, DType::BF16, {kHeadDim, kQueryHeads, 1, 1});
            const Tensor ids(base + 16384, DType::I32, {kTopK, 1, 1});
            const Tensor count(base + 65536, DType::I32, {1, 1});
            Tensor out(state.planes[0].data(), DType::BF16, {kHeadDim, kQueryHeads, 1, 1});
            ops::dsa_selected_attention(q, ids, count, lanes_t, state.view(), out, workspace,
                                        nullptr);
        },
        "dsa_selected_attention accepted an output inside the state");
    return failures;
}

// The shortest prefix of whole pages, at least 4096 tokens, that a row of `width` columns scores on
// tensor cores; 4096 for a row that never does.
int wide_tokens(int width) {
    for (int tokens = 4096; tokens <= 131072; tokens += kPageTokens) {
        if (ops::detail::dsa_scores_on_tensor_cores(width, tokens)) { return tokens; }
    }
    return 4096;
}

// Columns per row on both sides of the narrow/wide scoring boundary and of each wide tile width.
int select_width_cases() {
    int failures = 0;
    for (const int width : {15, 16, 17, 24, 25, 33, 127, 128}) {
        // The scalar route, then the tensor cores where the width has them.
        for (const int capacity : {4096, wide_tokens(width) + kPageTokens}) {
            std::vector<std::int32_t> slots(static_cast<std::size_t>(2 * width));
            for (int i = 0; i < 2 * width; ++i) {
                slots[static_cast<std::size_t>(i)] = capacity - 7 - 977 * i % (capacity - 2040);
            }
            slots[3] = -1;
            failures += select_case(
                "width " + std::to_string(width) + " of " + std::to_string(capacity), capacity,
                capacity - 6, slots, {1, 0}, 601U + static_cast<std::uint32_t>(width));
        }
    }
    // Prefixes ending at every place of a page.
    const int capacity = wide_tokens(kPageTokens) + kPageTokens;
    std::vector<std::int32_t> slots(static_cast<std::size_t>(kPageTokens));
    std::iota(slots.begin(), slots.end(), capacity - 100);
    return failures + select_case("page ends", capacity, capacity, slots, {0}, 653U);
}

// Unmapped pages inside the prefix are never selected while enough mapped tokens are visible.
int select_unmapped_case(int width, int rows, const std::vector<int>& pages = {0, 1, 17, 40}) {
    const std::string label = "dsa_index_select unmapped pages width " + std::to_string(width) +
                              " rows " + std::to_string(rows);
    const int tokens        = wide_tokens(width);
    State state(tokens, 1, 661U);
    fill_lane(state, 0, tokens, KeyNorm(659U), 673U);
    for (const int page : pages) { state.unmap(0, page); }
    const std::vector<std::int32_t> lanes(static_cast<std::size_t>(rows), 0);
    std::vector<std::int32_t> slots(static_cast<std::size_t>(width) * rows);
    for (int i = 0; i < width * rows; ++i) {
        slots[static_cast<std::size_t>(i)] = tokens - 1 - 9 * (i % width);
    }
    const QueryInputs in      = make_queries(width * rows, 677U);
    const SelectResult actual = run_select(state, in, slots, lanes, tokens);
    return verify_select(label, state, in, slots, lanes, tokens, actual, false) +
           verify_columns(label, state, in, slots, lanes, tokens, actual) +
           state.verify_guards(label);
}

// Three rows of one full wide tile each, on tensor cores, so that a scoring CTA takes at least
// three pages (three tiles over 512 pages or more, for about 510 CTAs) and refills its first key
// stage; once with unmapped pages among them.
int select_page_run_cases(const std::vector<int>& widths) {
    constexpr int kRows = 3;
    int failures        = 0;
    for (const int width : widths) {
        const int tokens = wide_tokens(width);
        std::vector<std::int32_t> slots(static_cast<std::size_t>(width) * kRows);
        for (int i = 0; i < width * kRows; ++i) {
            slots[static_cast<std::size_t>(i)] = tokens - 1 - 41 * i;
        }
        failures += select_case("page runs width " + std::to_string(width), tokens, tokens, slots,
                                {0, 1, 0}, 739U + static_cast<std::uint32_t>(width));
        failures += select_unmapped_case(width, kRows);
    }
    return failures;
}

// Scores that only subnormal codes (magnitude below 2^-6) decide. The query's largest feature
// meets a zero of the key and the key's largest feature a zero of the query; every other product
// has a subnormal factor, in the query or in the key. A kernel that flushed subnormal codes would
// score every token 0 and select the lowest slots.
int select_subnormal_case(int width, bool query_subnormal) {
    const int tokens        = wide_tokens(width);
    const std::string label = "dsa_index_select subnormal " +
                              std::string(query_subnormal ? "query" : "key") + " width " +
                              std::to_string(width);
    std::mt19937 generator(683U);
    std::uniform_int_distribution<int> subnormal(0, 7);
    std::uniform_int_distribution<int> normal(0x08, 0x40);
    const auto code = [&](bool small) {
        return static_cast<std::uint8_t>(small ? subnormal(generator) : normal(generator));
    };
    constexpr std::uint8_t kLargest = 0x7E; // 448, which makes the query's group exponent 0
    State state(tokens, 1, 691U);
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(tokens) * kIndexDim);
    for (std::size_t i = 0; i < codes.size(); ++i) {
        const std::size_t feature = i % kIndexDim;
        codes[i] = feature == 0 ? 0 : (feature == 1 ? kLargest : code(!query_subnormal));
    }
    state.store_index(0, codes, std::vector<std::uint8_t>(tokens, 120));
    QueryInputs in = make_queries(width, 701U);
    for (std::size_t i = 0; i < in.query.size(); ++i) {
        const std::size_t feature = i % kIndexDim;
        in.query[i]               = static_cast<float>(moe_a8::e4m3fn_value(
            feature == 0 ? kLargest : (feature == 1 ? std::uint8_t{0} : code(query_subnormal))));
    }
    std::vector<std::int32_t> slots(static_cast<std::size_t>(width));
    for (int i = 0; i < width; ++i) { slots[static_cast<std::size_t>(i)] = tokens - 1 - 31 * i; }
    const SelectResult actual = run_select(state, in, slots, {0}, tokens);
    return verify_select(label, state, in, slots, {0}, tokens, actual, false) +
           verify_columns(label, state, in, slots, {0}, tokens, actual) +
           state.verify_guards(label);
}

// Keys that share their large features and differ in small ones, so many scores lie within FP32
// error of the 2048th. Copies of one query in one row must select identical lists wherever they
// stand in the row, and distinct queries must select what they select as single columns: the scores
// that decide are those the tensor cores' rounding would reorder.
int select_dense_case(int tokens, int queries) {
    const std::string label = "dsa_index_select dense " + std::to_string(queries) + " of " +
                              std::to_string(tokens) + " tokens";
    const int capacity      = (tokens + kPageTokens - 1) / kPageTokens * kPageTokens;
    constexpr int kShared   = 96; // features equal in every key
    std::mt19937 generator(709U);
    std::uniform_int_distribution<int> large(0x38, 0x47); // [1, 3.75]
    std::uniform_int_distribution<int> small(0x10, 0x17); // [2^-5, 2^-4)
    std::uniform_int_distribution<int> sign(0, 1);
    std::array<std::uint8_t, kShared> shared{};
    for (auto& value : shared) {
        value = static_cast<std::uint8_t>(large(generator) | (sign(generator) << 7));
    }
    State state(capacity, 1, 719U);
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(tokens) * kIndexDim);
    for (std::size_t i = 0; i < codes.size(); ++i) {
        const std::size_t feature = i % kIndexDim;
        codes[i] =
            feature < kShared ? shared[feature] : static_cast<std::uint8_t>(small(generator));
    }
    state.store_index(0, codes, std::vector<std::uint8_t>(tokens, 120));
    const std::vector<std::int32_t> slots(queries, tokens - 1);

    const QueryInputs distinct = make_queries(queries, 727U);
    const SelectResult wide    = run_select(state, distinct, slots, {0}, tokens);
    int failures = verify_select(label, state, distinct, slots, {0}, tokens, wide, false) +
                   verify_columns(label, state, distinct, slots, {0}, tokens, wide);

    constexpr std::size_t kQueryValues = std::size_t{kIndexHeads} * kIndexDim;
    for (int source = 0; source < 8; ++source) {
        QueryInputs copies;
        copies.head_weight = distinct.head_weight;
        for (int i = 0; i < queries; ++i) {
            const auto query =
                distinct.query.begin() + static_cast<std::ptrdiff_t>(kQueryValues) * source;
            const auto input =
                distinct.input.begin() + static_cast<std::ptrdiff_t>(kInputDim) * source;
            copies.query.insert(copies.query.end(), query,
                                query + static_cast<std::ptrdiff_t>(kQueryValues));
            copies.input.insert(copies.input.end(), input, input + kInputDim);
        }
        const SelectResult actual = run_select(state, copies, slots, {0}, tokens);
        const std::vector<std::int32_t> first(actual.ids.begin(), actual.ids.begin() + kTopK);
        for (int i = 1; i < queries; ++i) {
            const auto begin = actual.ids.begin() + static_cast<std::ptrdiff_t>(i) * kTopK;
            failures += verify_exact(
                (label + " query " + std::to_string(source) + " copy " + std::to_string(i)).c_str(),
                std::vector<std::int32_t>(begin, begin + kTopK), first);
        }
    }
    return failures + state.verify_guards(label);
}

// Queries whose every head dot is negative score a token 0. About `nonzero` keys, fewer than 2048,
// have positive dots instead; the cut-off is 0, and the lowest of the tokens that tie there win.
int select_zero_case(int width, int nonzero) {
    const int tokens        = wide_tokens(width);
    const std::string label = "dsa_index_select zero scores width " + std::to_string(width) +
                              " but " + std::to_string(nonzero);
    std::mt19937 generator(751U);
    std::uniform_int_distribution<int> code(0x20, 0x7E);
    State state(tokens, 1, 757U);
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(tokens) * kIndexDim);
    std::bernoulli_distribution positive(static_cast<double>(nonzero) / tokens);
    for (std::size_t token = 0; token < codes.size() / kIndexDim; ++token) {
        const int sign = positive(generator) ? 0x80 : 0;
        for (int i = 0; i < kIndexDim; ++i) {
            codes[token * kIndexDim + static_cast<std::size_t>(i)] =
                static_cast<std::uint8_t>(code(generator) | sign);
        }
    }
    state.store_index(0, codes, std::vector<std::uint8_t>(tokens, 120));
    QueryInputs in = make_queries(width, 761U);
    for (float& value : in.query) { value = -std::abs(value); }
    const std::vector<std::int32_t> slots(static_cast<std::size_t>(width), tokens - 1);
    const SelectResult actual = run_select(state, in, slots, {0}, tokens);
    return verify_select(label, state, in, slots, {0}, tokens, actual, nonzero == 0) +
           verify_columns(label, state, in, slots, {0}, tokens, actual) +
           state.verify_guards(label);
}

// Dots that cancel to 0 or nearly so: the second half of a query's features is the negative of the
// first, and the second half of a key repeats the first but for one feature. Many scores are 0 or
// so small that only the scalar dots tell which are positive, and the cut-off lies among them.
int select_cancelling_case(int width) {
    const int tokens        = wide_tokens(width);
    constexpr int kHalf     = kIndexDim / 2;
    const std::string label = "dsa_index_select cancelling width " + std::to_string(width);
    std::mt19937 generator(769U);
    std::uniform_int_distribution<int> code(0x30, 0x7D);
    std::uniform_int_distribution<int> small(0x00, 0x0F);
    std::uniform_int_distribution<int> position(0, kHalf - 1);
    std::uniform_int_distribution<int> sign(0, 1);
    State state(tokens, 1, 773U);
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(tokens) * kIndexDim);
    for (int token = 0; token < tokens; ++token) {
        std::uint8_t* key = &codes[static_cast<std::size_t>(token) * kIndexDim];
        const int changed = position(generator);
        for (int i = 0; i < kHalf; ++i) {
            const int magnitude = i == changed ? small(generator) : code(generator);
            key[i]              = static_cast<std::uint8_t>(magnitude | (sign(generator) << 7));
            key[kHalf + i]      = key[i];
        }
        // A quarter of the keys cancel exactly.
        if (token % 4 != 0) {
            key[kHalf + changed] =
                static_cast<std::uint8_t>(small(generator) | (key[changed] & 0x80));
        }
    }
    state.store_index(0, codes, std::vector<std::uint8_t>(static_cast<std::size_t>(tokens), 120));
    QueryInputs in = make_queries(width, 787U);
    for (std::size_t i = 0; i < in.query.size(); ++i) {
        if (i % kIndexDim >= static_cast<std::size_t>(kHalf)) {
            in.query[i] = -in.query[i - kHalf];
        }
    }
    const std::vector<std::int32_t> slots(static_cast<std::size_t>(width), tokens - 1);
    const SelectResult actual = run_select(state, in, slots, {0}, tokens);
    return verify_columns(label, state, in, slots, {0}, tokens, actual) +
           state.verify_guards(label);
}

int run_full() {
    int failures = append_case();
    failures += select_width_cases();
    for (const int width : {3, 24, 128}) {
        failures += select_unmapped_case(width, 1);
        failures += select_subnormal_case(width, true);
        failures += select_subnormal_case(width, false);
    }
    // Fewer than 2048 mapped tokens: every one of them wins, then the lowest unmapped slots.
    {
        std::vector<int> pages(static_cast<std::size_t>(wide_tokens(24) / kPageTokens - 24));
        std::iota(pages.begin(), pages.end(), 3);
        failures += select_unmapped_case(24, 1, pages);
    }
    // A select CTA cluster per query at 24 columns, one CTA per query at 1024.
    failures += select_zero_case(24, 0);
    failures += select_zero_case(24, 1000);
    failures += select_zero_case(1024, 1000);
    failures += select_cancelling_case(24);
    failures += select_cancelling_case(1024);
    failures += select_page_run_cases({16, 24, 32});
    // One CTA per query, then a cluster per query.
    failures += select_dense_case(9000, 1024);
    failures += select_dense_case(wide_tokens(16), 16);
    // Two rows over both lanes plus padding, a lane outside the table and a slot past
    // max_visible_tokens; prefixes at and around the 2048 boundary and up to 24001 tokens, more
    // than 1024 per query: a select CTA cluster per query, also for the queries that rank nothing.
    failures += select_case("boundary", 24576, 24001,
                            {-1, 0,    5,    2047, 2048, 2049, 2050, 4000, 23990, 24000, 24100,
                             3,  2048, 2051, 6000, 7000, 8191, 8192, 8193, 23999, 24000, 24000},
                            {1, 0}, 101U);
    failures += select_case("lane outside the table", 4096, 4096, {4095, 3000}, {7}, 103U);
    // A hundred queries past one listing tile (one select CTA per query), and single-query decode
    // at the smallest ranked prefix and the largest unranked one (no workspace).
    {
        std::vector<std::int32_t> slots(100);
        for (int i = 0; i < 100; ++i) { slots[static_cast<std::size_t>(i)] = 2069 + 70 * i; }
        failures += select_case("hundred queries", 9216, 9000, slots, {0}, 107U);
    }
    // Twenty-four queries on both sides of 1024 tokens per query: one CTA each, then a cluster
    // each.
    for (const int visible : {24576, 24577}) {
        std::vector<std::int32_t> slots(24);
        for (int i = 0; i < 24; ++i) { slots[static_cast<std::size_t>(i)] = visible - 1 - 811 * i; }
        failures += select_case("cluster bound " + std::to_string(visible), 24640, visible, slots,
                                {0}, 151U);
    }
    // Sixteen rows of four columns, one of them padding.
    {
        std::vector<std::int32_t> slots(64);
        std::vector<std::int32_t> lanes(16);
        for (int row = 0; row < 16; ++row) {
            lanes[static_cast<std::size_t>(row)] = row % 2;
            for (int column = 0; column < 4; ++column) {
                slots[static_cast<std::size_t>(4 * row + column)] = 2047 + 430 * row + column;
            }
        }
        slots[63] = -1;
        failures += select_case("sixteen rows of four", 9216, 9000, slots, lanes, 139U);
    }
    // Twenty-four rows of two columns, one of them padding.
    {
        std::vector<std::int32_t> slots(48);
        std::vector<std::int32_t> lanes(24);
        for (int row = 0; row < 24; ++row) {
            lanes[static_cast<std::size_t>(row)] = row % 2;
            for (int column = 0; column < 2; ++column) {
                slots[static_cast<std::size_t>(2 * row + column)] = 2047 + 290 * row + column;
            }
        }
        slots[47] = -1;
        failures += select_case("twenty-four rows of two", 9216, 9000, slots, lanes, 149U);
    }
    failures += select_case("decode ranked", 2112, 2049, {2048}, {1}, 109U);
    failures += select_case("decode unranked", 2048, 2048, {2047}, {0}, 113U);
    // The 2048th score inside an exact tie group: the lowest tied slots win, with one CTA (4096
    // tokens) and a cluster over several listing tiles (40000 tokens).
    failures += select_case("ties", 4096, 4096, {2100, 3000, 4095}, {0}, 127U, 6);
    failures += select_case("ties long", 40000, 40000, {39999, 30123, 20000}, {1}, 131U, 7);
    // Exact ties across the places of a page in a row on tensor cores: a select CTA cluster per
    // query at 24 columns, one CTA per query at 40.
    for (const int width : {24, 40}) {
        const int tokens = wide_tokens(width);
        std::vector<std::int32_t> slots(static_cast<std::size_t>(width));
        for (int i = 0; i < width; ++i) {
            slots[static_cast<std::size_t>(i)] = tokens - 1 - 23 * i;
        }
        failures +=
            select_case("ties width " + std::to_string(width), tokens, tokens, slots, {0}, 733U, 7);
    }
    // One 24-column tile over a long prefix: five pages per scoring CTA.
    {
        constexpr int kCapacity = 131072;
        std::vector<std::int32_t> slots(24);
        for (int i = 0; i < 24; ++i) {
            slots[static_cast<std::size_t>(i)] = kCapacity - 1 - 1511 * i;
        }
        failures += select_case("long tile", kCapacity, kCapacity, slots, {0}, 743U);
    }
    // 70 decode-like queries at 131,072 visible tokens: two score chunks of 64 and 6 queries, both
    // selected with a CTA cluster per query. One row of 70 columns scores on tensor cores, 70 rows
    // of one column score in scalar FP32.
    {
        constexpr int kCapacity = 131072;
        std::vector<std::int32_t> slots(70);
        for (int i = 0; i < 70; ++i) {
            slots[static_cast<std::size_t>(i)] = kCapacity - 1 - 997 * i;
        }
        failures += select_case("two chunks", kCapacity, kCapacity, slots, {0}, 137U);
        failures += select_case("two chunks of rows", kCapacity, kCapacity, slots,
                                std::vector<std::int32_t>(70, 0), 137U);
    }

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
    failures += attention_case({kTopK, random_counts(64, 1, kTopK, 449U), 16, 457U});
    failures += invalid_argument_cases();
    return failures;
}

// Reduced cases covering every kernel once for compute-sanitizer.
int run_sanitizer() {
    int failures = append_case();
    failures += select_case("sanitizer", 3072, 3000, {-1, 7, 2999, 2500}, {0, 1}, 501U);
    // Two queries past one listing tile: a select CTA cluster per query.
    failures += select_case("sanitizer cluster", 9216, 9100, {9099, 8500}, {1}, 503U, 5);
    // On tensor cores: tiles of 16 and 24 columns with runs of pages and one select CTA per query,
    // a select CTA cluster per query, then tiles of 32 columns with a last partial one and padding.
    failures += select_page_run_cases({16, 20});
    {
        const int tokens = wide_tokens(16);
        std::vector<std::int32_t> slots(16);
        for (int i = 0; i < 16; ++i) { slots[static_cast<std::size_t>(i)] = tokens - 1 - 800 * i; }
        failures += select_case("sanitizer wide cluster", tokens, tokens, slots, {0}, 547U);
    }
    {
        std::vector<std::int32_t> slots(1040);
        for (int i = 0; i < 1040; ++i) { slots[static_cast<std::size_t>(i)] = 2999 - i % 1000; }
        slots[5] = -1;
        failures += select_case("sanitizer width 1040", 3072, 3000, slots, {1}, 541U);
    }
    failures += attention_case({520, {520, 0, 33}, 1, 509U});
    failures += attention_case({64, random_counts(172, 0, 64, 511U), 2, 521U});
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
