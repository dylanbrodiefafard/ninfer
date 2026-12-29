// moe_experts Op test against an independent FP64 oracle at the three registered geometries
// (Qwen3.8-Flash-Next, Qwen4-35B-A3B and Mistral 5 Nano); the expert-helper split cases run at
// Flash-Next and Nano.
//
// Each test expert is generated as canonical codes and block scales, written into the documented
// record layout by a test-side packer, and read back by an independent reader that locates every
// (matrix, row, K) value from the header's byte formulas; the round trip must be exact. The oracle
// decodes the canonical codes (through the matrix's F3 codebook or as E2M1) times the exact E4M3 or
// UE8M0 scale, applies the FP32 matrix scales and evaluates the complete routed (+ shared) sum of
// the geometry's expert function (SwiGLU, or Nano's clamped ReLU²) in FP64 from the represented
// BF16 x. Both activation profiles are checked against it, each with
// its own criterion; the A8 profile is additionally checked against the same FP64 formula
// evaluated on its represented activations (the host A8 codec of x and of the BF16 gated rows), a
// supplementary control with the tight A16-like criterion.
#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/moe_expert_cache.h"
#include "ninfer/ops/moe_expert_partition.h"
#include "ninfer/ops/moe_experts.h"
#include "ninfer/ops/rmsnorm.h"
#include "ops/moe_a8_activation_reference.h"
#include "ops/moe_expert_record_reference.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"
#include "ops/sanitizer_scope.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

using ops::MoeActivationProfile;
using ops::MoeExpertCodec;

using ops::MoeGeometry;

constexpr int kOracleThreads = 8;

// The expert-helper split exists only at the Flash-Next geometry.
constexpr MoeGeometry kSplitGeometry = ops::kFlashNextMoe;
constexpr int kSplitHidden           = kSplitGeometry.hidden;
constexpr int kSplitTopK             = kSplitGeometry.top_k;
constexpr int kSplitExperts          = kSplitGeometry.experts;

// Criterion. BF16 roundings dominate the error against the FP64 oracle. BF16 keeps 8 significant
// bits, so round-to-nearest has unit roundoff u = 2^-8 (relative error at most u) and, for values
// spread over a binade, a relative RMS error of about 2^-7 / sqrt(12) / 1.5 ~= 1.5e-3. (1) The
// gate/up product enters the down projection rounded to BF16; its independent element errors pass
// through the down matrix with the same gain as the product itself, about 1.5e-3 relative RMS of
// each expert output. (2) y is rounded once to BF16, about 1.5e-3 relative RMS. (3) Above 48
// tokens each of a token's contributions (eleven, nine or ten) is stored rounded to BF16, about
// 1.5e-3 relative RMS of each; the contributions' errors are independent and their energies add as
// those of the contributions themselves, so the sum carries about 1.5e-3 relative RMS of y. FP32
// accumulation over K = H and I (at most 4096) and the FP32 activation (SiLU, or tanhf and a
// square, which at most doubles the pre-activation's relative error) stay below 1e-5. None of these
// terms depends on the geometry beyond K, so one criterion serves all three. The gate/up product of
// (1) is the clamped ReLU² result at Nano. Expected relative L2 is
// about 2.1e-3, or 2.6e-3 with (3); the bound allows 5e-3. Pointwise, (2) is at most u |y|
// <= 3.9e-3 max|y|, and (1) and (3) are Gaussian-like with an RMS near 1.5e-3 rms(y) ~= 4e-4 max|y|
// each, together under 3.4e-3 max|y| beyond six deviations; the gross cap is 8e-3 of the largest
// reference magnitude.
constexpr ReductionCriterion output_criterion() {
    return {/*relative_l2*/ 5.0e-3, /*gross_absolute*/ 0.0,
            /*gross_relative_to_max_reference*/ 8.0e-3};
}

// moe_experts_local_partial keeps the FP32 sum, so only the gate/up product's BF16 rounding (1)
// of the output criterion remains, and above 48 tokens the contributions' BF16 storage (3): about
// 1.5e-3 relative RMS, or 2.1e-3 with (3), bounded at 3e-3 relative L2, and pointwise under
// 3.4e-3 max|y| beyond six deviations, capped at 4e-3 of the largest reference magnitude.
constexpr ReductionCriterion partial_criterion() {
    return {/*relative_l2*/ 3.0e-3, /*gross_absolute*/ 0.0,
            /*gross_relative_to_max_reference*/ 4.0e-3};
}

// A8 criterion against the BF16-input oracle. E4M3 keeps 4 significant bits: round-to-nearest has
// unit roundoff u = 2^-4 per element in the normal range, and an absolute error of at most 2^-10
// scale below it (subnormal codes); with a row scale of max|v| / 448 the subnormal part adds at
// most 2^-10 sqrt(K) / 448 < 1.2e-4 of a row's norm. The rounding error of a value in [2^e,
// 2^(e+1)) is close to uniform on +-2^(e-4), so its relative RMS is 2^-3 / sqrt(12) = 3.6e-2 for a
// value at the bottom of its binade and about 2.6e-2 for values spread over binades (the test's
// uniform x gives 2.55e-2). Errors of distinct K are independent, so a weight row's dot product
// carries the relative RMS e of its input vector: (1) x's rounding gives the gate and up
// pre-activations e_x; (2) the gate/up product h = SiLU(g) u inherits sqrt(kappa^2 + 1) e_x, with
// kappa = d ln SiLU(g) / d ln g = 1 + g (1 - sigma(g)) at most 1.28 for g > 0 and below 1 in
// magnitude where |g| <~ 1 carries the energy; (3) h's own rounding adds e_h; (4) the down rows
// carry the vector error, and the eleven contributions' independent errors keep the relative
// size. Expected: sqrt(2 e^2 + e^2) with e = 2.6e-2 is 4.5e-2; the bound takes e = 3.6e-2 and
// kappa = 1.3: sqrt((1.64 * 3.6e-2)^2 + (3.6e-2)^2) = 6.9e-2; the independent A16 terms (at most
// 2.6e-3) add in quadrature, so relative L2 <= 7e-2. Pointwise the error is Gaussian-like with RMS
// <= 7e-2 rms(y); over the sampled outputs max|y| is about 4 rms(y), so six deviations stay
// below 1.1e-1 max|y|.
constexpr ReductionCriterion swiglu_a8_output_criterion() {
    return {/*relative_l2*/ 7.0e-2, /*gross_absolute*/ 0.0,
            /*gross_relative_to_max_reference*/ 1.1e-1};
}

// The A8 criterion of a clamped ReLU² geometry (Nano), by the same steps: (2) the activation
// act(h) = max(0, 16 tanh(h / 16))^2 has kappa = d ln act / d ln h at most 2 (h^2 near zero, less
// as tanh saturates, no error where act is 0) and no separate up factor, so it inherits kappa e_x;
// (3) its own rounding adds e_h. The bound sqrt((2 * 3.6e-2)^2 + (3.6e-2)^2) = 8.1e-2, with the
// A16 terms in quadrature, gives relative L2 <= 8.2e-2 and, at six deviations over max|y| ~= 4
// rms(y), a pointwise bound of 1.25e-1 max|y|.
constexpr ReductionCriterion clamped_relu2_a8_output_criterion() {
    return {/*relative_l2*/ 8.2e-2, /*gross_absolute*/ 0.0,
            /*gross_relative_to_max_reference*/ 1.25e-1};
}

constexpr ReductionCriterion a8_output_criterion(const MoeGeometry& geometry) {
    return geometry.gated() ? swiglu_a8_output_criterion() : clamped_relu2_a8_output_criterion();
}

// A8 local partial: the FP32 sum loses only the A16 output-rounding term, within the geometry's
// output bound.
constexpr ReductionCriterion a8_partial_criterion(const MoeGeometry& geometry) {
    return a8_output_criterion(geometry);
}

// Supplementary A8 control against the oracle evaluated on the represented activations (the host
// codec of x and of the gated rows rounded to BF16): the activation roundings are shared, leaving
// the A16 terms (y's BF16 rounding, above 48 tokens the contributions' BF16 storage, FP32
// accumulation) plus rare one-ulp differences of a gated BF16 value between the FP32 kernel and
// the FP64 oracle, which can move that value's code or, for a row's largest value, the row's scale
// by about 2^-8 (shifting that row's represented values by about 0.4% plus a few re-rounded
// codes). The output criterion above bounds this.
constexpr ReductionCriterion represented_a8_criterion() { return output_criterion(); }

using moe_record::Expert;
using moe_record::ScaleMode;

// Bit 0 of an expert-table entry naming a record of `codec`: set only for F3G32.
std::uint64_t table_tag(MoeExpertCodec codec) { return codec == MoeExpertCodec::F3G32 ? 1U : 0U; }

const char* geometry_name(const MoeGeometry& geometry) {
    return geometry == ops::kFlashNextMoe ? "" : geometry == ops::kQwen4Moe ? " qwen4" : " nano";
}

// moe_record::make_expert, counting a failed record-layout round trip.
Expert make_expert(const MoeGeometry& geometry, MoeExpertCodec codec, ScaleMode mode,
                   std::uint32_t seed, const std::array<std::uint32_t, 3>& books, int& failures) {
    bool round_trip = true;
    Expert expert   = moe_record::make_expert(codec, mode, seed, books, round_trip, geometry);
    if (!round_trip) {
        std::cerr << "moe_experts: record layout round trip failed (seed " << seed << ")\n";
        ++failures;
    }
    return expert;
}

class PinnedHost {
public:
    explicit PinnedHost(std::size_t bytes) {
        cuda_check(cudaHostAlloc(&host_, bytes, cudaHostAllocMapped), "cudaHostAlloc mapped");
        try {
            cuda_check(cudaHostGetDevicePointer(&device_, host_, 0), "cudaHostGetDevicePointer");
        } catch (...) {
            cudaFreeHost(host_);
            throw;
        }
    }

    ~PinnedHost() { cudaFreeHost(host_); }

    PinnedHost(const PinnedHost&)            = delete;
    PinnedHost& operator=(const PinnedHost&) = delete;

    [[nodiscard]] void* host() const noexcept { return host_; }

    [[nodiscard]] void* device() const noexcept { return device_; }

private:
    void* host_   = nullptr;
    void* device_ = nullptr;
};

// Distinct test records: kStandardRecords wide-scale records (even: F3, odd: NVFP4), then one F3
// and one NVFP4 record each of subnormal and narrow scales; a geometry without F3 records makes
// every one its base codec (Qwen4 NVFP4, Nano MXFP4). Expert ids map onto them per case.
constexpr int kStandardRecords = 12;
constexpr int kSubnormalRecord = kStandardRecords;     // F3, then NVFP4
constexpr int kNarrowRecord    = kStandardRecords + 2; // F3, then NVFP4
constexpr int kRecords         = kStandardRecords + 4;

enum class RecordSet : std::uint8_t { Standard, Subnormal, Narrow };

// A random FP8_E4M3FN_ROW_BF16S RowScale matrix [rows, inputs] (the Weight metadata and plane
// layout of the FP8 Linear fixture). Codes are signed E4M3FN values 2^-4 .. 15, with about one in
// 64 a subnormal, one in 256 the maximum 448 and one in 256 zero; the BF16 multipliers are 8 .. 32
// with random mantissas, so decoded values have an RMS of about 500 and the 3e-5 shared matrix
// scales bring them to the routed experts' magnitude. values holds code x multiplier, exact in
// FP32.
struct Fp8Matrix {
    quantized_weight::PackedWeight packed;
    std::vector<float> values;
};

Fp8Matrix make_fp8_matrix(std::int32_t rows, std::int32_t inputs, std::uint32_t seed) {
    namespace qw = quantized_weight;
    Fp8Matrix matrix{qw::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16S, rows, inputs, seed),
                     std::vector<float>(static_cast<std::size_t>(rows) * inputs)};
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> exponent(3, 10);
    std::uniform_int_distribution<int> mantissa(0, 7);
    std::uniform_int_distribution<int> special(0, 255);
    std::uniform_int_distribution<int> multiplier_mantissa(0, 127);
    std::vector<std::uint8_t>& payload = matrix.packed.payload;
    for (std::int32_t row = 0; row < rows; ++row) {
        // BF16 2^3 or 2^4 with a random mantissa: 8 .. 31.9.
        const auto multiplier_bits =
            static_cast<std::uint16_t>(((130 + (row & 1)) << 7) | multiplier_mantissa(rng));
        qw::detail::store_u16_le(payload,
                                 matrix.packed.scale_plane_offset +
                                     static_cast<std::size_t>(row) * sizeof(std::uint16_t),
                                 multiplier_bits);
        const double multiplier = qw::detail::bf16_to_f32(multiplier_bits);
        for (std::int32_t k = 0; k < inputs; ++k) {
            const int pick  = special(rng);
            const auto sign = static_cast<std::uint8_t>((rng() & 1U) << 7);
            std::uint8_t code =
                pick == 0        ? 0
                : pick == 1      ? 0x7E
                : pick % 64 == 2 ? static_cast<std::uint8_t>(1 + mantissa(rng) % 7)
                                 : static_cast<std::uint8_t>((exponent(rng) << 3) | mantissa(rng));
            code |= sign;
            const std::size_t index = static_cast<std::size_t>(row) * inputs + k;
            payload[index]          = code;
            matrix.values[index] = static_cast<float>(qw::detail::decode_e4m3fn(code) * multiplier);
        }
    }
    return matrix;
}

// Every routed test record of one geometry, each stored once in device memory and once in mapped
// pinned host memory, and the shared expert in device memory in the geometry's codec: an NVFP4G16
// record (Flash-Next) or three FP8 row-scaled matrices (Qwen4), its decoded values in
// shared.values either way; Nano has none.
struct Fixture {
    MoeGeometry geometry{};
    std::array<std::uint32_t, 3> books{};
    std::vector<Expert> experts;
    std::vector<std::size_t> offsets; // byte offset of record r in both stores
    std::size_t store_bytes = 0;
    Expert shared;
    std::array<quantized_weight::PackedWeight, 3> shared_fp8; // Fp8RowScale: gate, up, down
    DeviceBuffer device_records;
    std::unique_ptr<PinnedHost> host_records;
    DeviceBuffer device_shared_record;
    std::array<DeviceBuffer, 3> device_shared_fp8;
};

std::unique_ptr<Fixture> make_fixture(const MoeGeometry& geometry, int& failures) {
    auto fixture      = std::make_unique<Fixture>();
    fixture->geometry = geometry;
    std::mt19937 rng(20261114U);
    // Each F3 book is a permutation of the E2M1 nibbles of +-0.5, +-2, +-4, +-6.
    for (auto& book : fixture->books) {
        std::array<std::uint32_t, 8> entries = {0x1, 0x9, 0x4, 0xC, 0x6, 0xE, 0x7, 0xF};
        std::shuffle(entries.begin(), entries.end(), rng);
        book = 0;
        for (std::size_t v = 0; v < entries.size(); ++v) { book |= entries[v] << (4 * v); }
    }
    for (int r = 0; r < kRecords; ++r) {
        const MoeExpertCodec codec =
            r % 2 == 0 && geometry.f3_records() ? MoeExpertCodec::F3G32 : geometry.base_codec();
        const ScaleMode mode = r < kSubnormalRecord ? ScaleMode::Wide
                               : r < kNarrowRecord  ? ScaleMode::Subnormal
                                                    : ScaleMode::Narrow;
        fixture->experts.push_back(make_expert(geometry, codec, mode,
                                               1000U + static_cast<std::uint32_t>(r),
                                               fixture->books, failures));
        fixture->offsets.push_back(fixture->store_bytes);
        fixture->store_bytes += fixture->experts.back().record.size();
    }
    fixture->device_records = DeviceBuffer(fixture->store_bytes);
    fixture->host_records   = std::make_unique<PinnedHost>(fixture->store_bytes);
    for (std::size_t r = 0; r < fixture->experts.size(); ++r) {
        const auto& record = fixture->experts[r].record;
        fixture->device_records.copy_from_host(record.data(), record.size(), fixture->offsets[r]);
        std::memcpy(static_cast<std::uint8_t*>(fixture->host_records->host()) + fixture->offsets[r],
                    record.data(), record.size());
    }
    if (geometry.shared_codec == ops::MoeSharedCodec::Nvfp4Record) {
        fixture->shared = make_expert(geometry, MoeExpertCodec::Nvfp4G16, ScaleMode::Wide, 2000U,
                                      fixture->books, failures);
        fixture->device_shared_record = to_device(fixture->shared.record);
        return fixture;
    }
    if (!geometry.has_shared_expert()) { return fixture; }
    const std::array<std::array<std::int32_t, 2>, 3> shapes = {
        {{geometry.intermediate, geometry.hidden},
         {geometry.intermediate, geometry.hidden},
         {geometry.hidden, geometry.intermediate}}};
    for (std::size_t m = 0; m < shapes.size(); ++m) {
        Fp8Matrix matrix =
            make_fp8_matrix(shapes[m][0], shapes[m][1], 2000U + static_cast<std::uint32_t>(m));
        fixture->shared.values[m]     = std::move(matrix.values);
        fixture->shared_fp8[m]        = std::move(matrix.packed);
        fixture->device_shared_fp8[m] = to_device(fixture->shared_fp8[m].payload);
    }
    return fixture;
}

// What the expert table and matrix scales say for every id: its record, whether the table points at
// the mapped host copy, and its three FP32 matrix scales; and the shared expert's matrix scales.
// shift remaps ids to records of the other codec.
struct BankState {
    std::vector<int> record;
    std::vector<bool> host_resident;
    std::vector<float> matrix_scales; // [E][3]
    std::array<float, 3> shared_matrix_scales{};
};

BankState make_bank_state(const MoeGeometry& geometry, RecordSet set, int shift, bool mixed,
                          std::uint32_t seed) {
    const int experts = geometry.experts;
    std::mt19937 rng(seed);
    BankState state{std::vector<int>(experts),
                    std::vector<bool>(experts, false),
                    std::vector<float>(static_cast<std::size_t>(experts) * 3),
                    {}};
    // Matrix scales keep weight magnitudes comparable across scale modes (RMS about 0.015). For
    // UE8M0 scales the E2M1 RMS 2.93 times the scale RMS over each mode's binades (2^-15..2^15:
    // 6796; 2^-63..2^-56: 0.408 2^-56; 2^-1..2^1: 1.32) sets the base.
    const bool ue8m0  = geometry.base_codec() == MoeExpertCodec::Mxfp4G32;
    const double base = set == RecordSet::Standard    ? (ue8m0 ? 7.5e-7 : 3.0e-5)
                        : set == RecordSet::Subnormal ? (ue8m0 ? 9.0e14 : 0.6)
                                                      : (ue8m0 ? 3.9e-3 : 1.7e-3);
    // Without a gate the up rows run at 16 times the base, so the pre-activations (RMS about 8)
    // reach the tanh clamp of the clamped ReLU².
    const double up_gain = geometry.gated() ? 1.0 : 16.0;
    std::uniform_real_distribution<double> spread(0.5, 1.5);
    for (int id = 0; id < experts; ++id) {
        const auto index    = static_cast<std::size_t>(id);
        state.record[index] = set == RecordSet::Standard ? (id * 7 + 3 + shift) % kStandardRecords
                              : set == RecordSet::Subnormal ? kSubnormalRecord + (id + shift) % 2
                                                            : kNarrowRecord + (id + shift) % 2;
        state.host_resident[index] = mixed && (rng() & 1U) != 0;
    }
    for (std::size_t i = 0; i < state.matrix_scales.size(); ++i) {
        state.matrix_scales[i] =
            static_cast<float>(base * (i % 3 == 1 ? up_gain : 1.0) * spread(rng));
    }
    // The shared expert has wide scales whatever the routed set (its contribution is off for the
    // subnormal and narrow sets); the FP8 one's multipliers are sized for the same matrix scales.
    for (auto& scale : state.shared_matrix_scales) {
        scale = static_cast<float>(3.0e-5 * spread(rng));
    }
    return state;
}

enum class Routing : std::uint8_t { Skewed, Distinct, Concentrated };

struct Inputs {
    int tokens;
    std::vector<float> x; // [T][H], BF16-representable
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
    std::vector<float> shared_scale;
};

// Route weights are the renormalized softmax of the selected logits, as moe_route produces.
void set_token(Inputs& inputs, int t, const std::vector<int>& ids,
               const std::vector<double>& logits) {
    const double maximum = *std::max_element(logits.begin(), logits.end());
    double total         = 0.0;
    for (const double logit : logits) { total += std::exp(logit - maximum); }
    for (std::size_t j = 0; j < ids.size(); ++j) {
        const std::size_t slot = static_cast<std::size_t>(t) * ids.size() + j;
        inputs.ids[slot]       = ids[j];
        inputs.weights[slot]   = static_cast<float>(std::exp(logits[j] - maximum) / total);
    }
}

// With outliers, every eighth token has one channel at 64 times the uniform range, so most of its
// A8 codes fall in the lower binades and some in the subnormal range.
Inputs make_inputs(const Fixture& fixture, const BankState& state, int tokens, Routing routing,
                   bool shared, std::uint32_t seed, bool outliers = false) {
    const int hidden  = fixture.geometry.hidden;
    const int experts = fixture.geometry.experts;
    const int top_k   = fixture.geometry.top_k;
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    const auto extent = static_cast<std::size_t>(tokens);
    Inputs inputs{tokens, std::vector<float>(extent * hidden),
                  std::vector<std::int32_t>(extent * top_k), std::vector<float>(extent * top_k),
                  std::vector<float>(extent, 0.0F)};
    fill_uniform(inputs.x, seed + 1, -2.0F, 2.0F);
    if (outliers) {
        std::uniform_int_distribution<int> channel(0, hidden - 1);
        for (int t = 0; t < tokens; t += 8) {
            inputs
                .x[static_cast<std::size_t>(t) * hidden + static_cast<std::size_t>(channel(rng))] =
                (t % 16 == 0 ? 128.0F : -128.0F);
        }
    }
    round_to_bf16(inputs.x);
    if (shared) {
        for (auto& scale : inputs.shared_scale) {
            scale = static_cast<float>(1.0 / (1.0 + std::exp(-normal(rng))));
        }
    }
    std::vector<double> bias(experts);
    for (auto& b : bias) { b = normal(rng); }
    std::vector<int> pool(experts);
    std::iota(pool.begin(), pool.end(), 0);
    std::shuffle(pool.begin(), pool.end(), rng);
    for (int t = 0; t < tokens; ++t) {
        std::vector<int> ids;
        std::vector<double> logits;
        if (routing == Routing::Skewed) {
            std::vector<double> all(experts);
            for (std::size_t e = 0; e < all.size(); ++e) {
                all[e] = 2.0 * bias[e] + 1.5 * normal(rng);
            }
            std::vector<int> order(experts);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                return all[static_cast<std::size_t>(a)] > all[static_cast<std::size_t>(b)];
            });
            ids.assign(order.begin(), order.begin() + top_k);
            for (const int id : ids) { logits.push_back(all[static_cast<std::size_t>(id)]); }
        } else {
            // Distinct: k unused experts per token; Concentrated: the same k for every token.
            const int base = routing == Routing::Distinct ? top_k * t : 0;
            ids.assign(pool.begin() + base, pool.begin() + base + top_k);
            std::shuffle(ids.begin(), ids.end(), rng);
            for (int j = 0; j < top_k; ++j) { logits.push_back(-0.3 * j + 0.2 * normal(rng)); }
        }
        set_token(inputs, t, ids, logits);
    }
    std::set<MoeExpertCodec> codecs;
    for (int j = 0; j < top_k; ++j) {
        const int record =
            state.record[static_cast<std::size_t>(inputs.ids[static_cast<std::size_t>(j)])];
        codecs.insert(fixture.experts[static_cast<std::size_t>(record)].codec);
    }
    if (!codecs.contains(fixture.geometry.base_codec()) ||
        (fixture.geometry.f3_records() && !codecs.contains(MoeExpertCodec::F3G32))) {
        throw std::logic_error("moe_experts test: token 0 lacks a codec");
    }
    return inputs;
}

// Which assignments of a token the oracle sums: all of them (moe_experts), the routed ones of
// local experts plus the shared expert (moe_experts_local_partial), or the routed ones of the
// other experts (the helper's share).
enum class Part : std::uint8_t { All, Local, Helper };

// The oracle's activations: the represented BF16 x (the Op's mathematical oracle), or the A8
// profile's represented activations (the supplementary control): x replaced by its A8 codec
// values and each expert's gate/up product rounded to BF16 and replaced by its A8 codec values.
enum class OracleInput : std::uint8_t { Bf16, RepresentedA8 };

// FP64 oracle of one token; `local` (one flag per expert id) selects Local and Helper.
std::vector<double> oracle_token(const Fixture& fixture, const BankState& state,
                                 const Inputs& inputs, int t, Part part = Part::All,
                                 const std::vector<bool>* local = nullptr,
                                 OracleInput input              = OracleInput::Bf16) {
    const int hidden       = fixture.geometry.hidden;
    const int intermediate = fixture.geometry.intermediate;
    const int top_k        = fixture.geometry.top_k;
    const float* row       = inputs.x.data() + static_cast<std::size_t>(t) * hidden;
    std::vector<double> x(row, row + hidden);
    if (input == OracleInput::RepresentedA8) {
        x = moe_a8::decode(moe_a8::encode(std::span<const float>(row, hidden), hidden), hidden);
    }
    std::vector<double> y(hidden, 0.0);
    std::vector<double> gated(intermediate);
    const bool swiglu        = fixture.geometry.gated();
    const auto expert_output = [&](const float* gate, const float* up, const float* down,
                                   const double (&scale)[3], double weight) {
        for (std::size_t i = 0; i < gated.size(); ++i) {
            double u            = 0.0;
            const float* up_row = up + i * hidden;
            for (int k = 0; k < hidden; ++k) { u += static_cast<double>(up_row[k]) * x[k]; }
            u *= scale[1];
            if (!swiglu) {
                const double clamped = std::max(0.0, 16.0 * std::tanh(u / 16.0));
                gated[i]             = clamped * clamped;
                continue;
            }
            double g              = 0.0;
            const float* gate_row = gate + i * hidden;
            for (int k = 0; k < hidden; ++k) { g += static_cast<double>(gate_row[k]) * x[k]; }
            g *= scale[0];
            gated[i] = g / (1.0 + std::exp(-g)) * u;
        }
        if (input == OracleInput::RepresentedA8) {
            std::vector<float> rounded(gated.size());
            for (std::size_t i = 0; i < gated.size(); ++i) {
                rounded[i] = bf16_to_f32(f32_to_bf16(static_cast<float>(gated[i])));
            }
            gated = moe_a8::decode(moe_a8::encode(rounded, intermediate), intermediate);
        }
        for (std::size_t n = 0; n < y.size(); ++n) {
            double sum            = 0.0;
            const float* down_row = down + n * intermediate;
            for (std::size_t i = 0; i < gated.size(); ++i) {
                sum += static_cast<double>(down_row[i]) * gated[i];
            }
            y[n] += weight * scale[2] * sum;
        }
    };
    for (int j = 0; j < top_k; ++j) {
        const std::size_t slot = static_cast<std::size_t>(t) * top_k + j;
        const auto id          = static_cast<std::size_t>(inputs.ids[slot]);
        if (part != Part::All && (*local)[id] != (part == Part::Local)) { continue; }
        const Expert& expert  = fixture.experts[static_cast<std::size_t>(state.record[id])];
        const double scale[3] = {state.matrix_scales[id * 3], state.matrix_scales[id * 3 + 1],
                                 state.matrix_scales[id * 3 + 2]};
        expert_output(expert.values[0].data(), expert.values[1].data(), expert.values[2].data(),
                      scale, inputs.weights[slot]);
    }
    if (part == Part::Helper || !fixture.geometry.has_shared_expert()) { return y; }
    const double shared[3] = {state.shared_matrix_scales[0], state.shared_matrix_scales[1],
                              state.shared_matrix_scales[2]};
    expert_output(fixture.shared.values[0].data(), fixture.shared.values[1].data(),
                  fixture.shared.values[2].data(), shared,
                  inputs.shared_scale[static_cast<std::size_t>(t)]);
    return y;
}

std::vector<int> sample_tokens(int tokens, int samples, std::uint32_t seed) {
    if (tokens <= samples) {
        std::vector<int> all(static_cast<std::size_t>(tokens));
        std::iota(all.begin(), all.end(), 0);
        return all;
    }
    std::set<int> chosen;
    for (int i = 0; i < 4; ++i) {
        chosen.insert(i);
        chosen.insert(tokens - 1 - i);
    }
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> pick(0, tokens - 1);
    while (static_cast<int>(chosen.size()) < samples) { chosen.insert(pick(rng)); }
    return {chosen.begin(), chosen.end()};
}

// The oracle of each token in `tokens`, computed on kOracleThreads threads.
std::vector<std::vector<double>> oracle_tokens(const Fixture& fixture, const BankState& state,
                                               const Inputs& inputs, const std::vector<int>& tokens,
                                               Part part                      = Part::All,
                                               const std::vector<bool>* local = nullptr,
                                               OracleInput input              = OracleInput::Bf16) {
    std::vector<std::vector<double>> expected(tokens.size());
    std::vector<std::jthread> workers;
    workers.reserve(kOracleThreads);
    for (std::size_t w = 0; w < kOracleThreads; ++w) {
        workers.emplace_back([&, w] {
            for (std::size_t i = w; i < tokens.size(); i += kOracleThreads) {
                expected[i] = oracle_token(fixture, state, inputs, tokens[i], part, local, input);
            }
        });
    }
    workers.clear();
    return expected;
}

// Compares the sampled tokens of y (BF16 bits [T][2560]) against the oracle with the profile's
// criterion and, for A8, against the represented-activation control. The split fixture can
// account for the exact error of its synthetic BF16 helper export, indexed like y, without
// widening the tolerance for the local computation or the final join rounding.
int verify_output(const std::string& label, const Fixture& fixture, const BankState& state,
                  const Inputs& inputs, const std::vector<std::uint16_t>& bits,
                  const std::vector<int>& sampled, MoeActivationProfile profile,
                  std::span<const double> export_error = {}) {
    const auto hidden = static_cast<std::size_t>(fixture.geometry.hidden);
    std::vector<double> got;
    for (const int token : sampled) {
        const auto row = static_cast<std::size_t>(token) * hidden;
        for (std::size_t n = 0; n < hidden; ++n) {
            const auto i = row + n;
            got.push_back(bf16_to_f32(bits[i]) - (export_error.empty() ? 0.0 : export_error[i]));
        }
    }
    const auto compare = [&](const std::string& name, OracleInput input,
                             const ReductionCriterion& criterion) {
        const std::vector<std::vector<double>> expected =
            oracle_tokens(fixture, state, inputs, sampled, Part::All, nullptr, input);
        std::vector<double> reference;
        for (const auto& token : expected) {
            reference.insert(reference.end(), token.begin(), token.end());
        }
        return verify_reduction(name, got, reference, criterion);
    };
    if (profile == MoeActivationProfile::A16) {
        return compare(label, OracleInput::Bf16, output_criterion());
    }
    return compare(label, OracleInput::Bf16, a8_output_criterion(fixture.geometry)) +
           compare(label + " represented-A8 control", OracleInput::RepresentedA8,
                   represented_a8_criterion());
}

class Stream {
public:
    Stream() {
        cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
    }

    ~Stream() { cudaStreamDestroy(stream_); }

    Stream(const Stream&)            = delete;
    Stream& operator=(const Stream&) = delete;

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

class Graph {
public:
    template <class Body>
    Graph(cudaStream_t stream, Body&& body) {
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                   "begin capture");
        try {
            body(stream);
        } catch (...) {
            cudaGraph_t discard = nullptr;
            cudaStreamEndCapture(stream, &discard);
            if (discard != nullptr) { cudaGraphDestroy(discard); }
            throw;
        }
        cuda_check(cudaStreamEndCapture(stream, &graph_), "end capture");
        try {
            cuda_check(cudaGraphInstantiate(&exec_, graph_, 0), "graph instantiate");
        } catch (...) {
            cudaGraphDestroy(graph_);
            throw;
        }
    }

    ~Graph() {
        if (exec_ != nullptr) { cudaGraphExecDestroy(exec_); }
        if (graph_ != nullptr) { cudaGraphDestroy(graph_); }
    }

    Graph(const Graph&)            = delete;
    Graph& operator=(const Graph&) = delete;

    void replay(cudaStream_t stream) const {
        cuda_check(cudaGraphLaunch(exec_, stream), "graph launch");
        cuda_synchronize(stream);
    }

private:
    cudaGraph_t graph_    = nullptr;
    cudaGraphExec_t exec_ = nullptr;
};

// Device copies of one case's inputs, expert table and matrix scales, and one Op invocation.
class Run {
public:
    Run(const Fixture& fixture, const Inputs& inputs, MoeActivationProfile profile)
        : fixture_(fixture), profile_(profile), tokens_(inputs.tokens),
          x_(to_device_bf16(inputs.x)), ids_(to_device(inputs.ids)),
          weights_(to_device(inputs.weights)), shared_scale_(to_device(inputs.shared_scale)),
          table_(static_cast<std::size_t>(fixture.geometry.experts) * sizeof(std::int64_t)),
          scales_(static_cast<std::size_t>(fixture.geometry.experts) * 3 * sizeof(float)),
          shared_scales_(3 * sizeof(float)), y_(static_cast<std::size_t>(inputs.tokens) *
                                                fixture.geometry.hidden * sizeof(std::uint16_t)),
          partial_(static_cast<std::size_t>(inputs.tokens) * fixture.geometry.hidden *
                   sizeof(float)),
          workspace_(ops::moe_experts_workspace_capacity_bytes(fixture.geometry, inputs.tokens,
                                                               profile)) {}

    // The table of `state`: every expert's record address with its codec tag in bit 0.
    [[nodiscard]] std::vector<std::int64_t> entries(const BankState& state) const {
        std::vector<std::int64_t> entries(fixture_.geometry.experts);
        for (std::size_t id = 0; id < entries.size(); ++id) {
            const auto record  = static_cast<std::size_t>(state.record[id]);
            auto* base         = state.host_resident[id]
                                     ? static_cast<std::uint8_t*>(fixture_.host_records->device())
                                     : static_cast<std::uint8_t*>(fixture_.device_records.p);
            const auto address = reinterpret_cast<std::uintptr_t>(base + fixture_.offsets[record]);
            entries[id] =
                static_cast<std::int64_t>(address | table_tag(fixture_.experts[record].codec));
        }
        return entries;
    }

    void upload(const BankState& state) {
        const std::vector<std::int64_t> table = entries(state);
        table_.copy_from_host(table.data(), table_.bytes);
        scales_.copy_from_host(state.matrix_scales.data(), scales_.bytes);
        shared_scales_.copy_from_host(state.shared_matrix_scales.data(), shared_scales_.bytes);
    }

    // Overrides expert id's table entry (an address with its codec tag in bit 0).
    void set_entry(int id, std::uint64_t entry) {
        cuda_check(cudaMemcpy(static_cast<std::uint8_t*>(table_.p) +
                                  static_cast<std::size_t>(id) * sizeof(std::uint64_t),
                              &entry, sizeof(entry), cudaMemcpyHostToDevice),
                   "table entry upload");
    }

    [[nodiscard]] ops::MoeExpertBank bank() const {
        ops::MoeExpertBank bank;
        const MoeGeometry& geometry = fixture_.geometry;
        bank.expert_table           = Tensor(table_.p, DType::I64, {geometry.experts});
        bank.matrix_scales          = Tensor(scales_.p, DType::FP32, {3, geometry.experts});
        bank.f3_books               = fixture_.books;
        if (!geometry.has_shared_expert()) { return bank; }
        if (geometry.shared_codec == ops::MoeSharedCodec::Nvfp4Record) {
            bank.shared_record = Tensor(
                fixture_.device_shared_record.p, DType::U8,
                {static_cast<std::int32_t>(geometry.record_bytes(MoeExpertCodec::Nvfp4G16))});
        } else {
            bank.shared_gate =
                fixture_.shared_fp8[0].device_weight(fixture_.device_shared_fp8[0].p);
            bank.shared_up = fixture_.shared_fp8[1].device_weight(fixture_.device_shared_fp8[1].p);
            bank.shared_down =
                fixture_.shared_fp8[2].device_weight(fixture_.device_shared_fp8[2].p);
        }
        bank.shared_matrix_scales = Tensor(shared_scales_.p, DType::FP32, {3});
        return bank;
    }

    // The shared scales, empty without a shared expert.
    [[nodiscard]] Tensor shared_scale() const {
        return fixture_.geometry.has_shared_expert()
                   ? Tensor(shared_scale_.p, DType::FP32, {tokens_})
                   : Tensor{};
    }

    void invoke(cudaStream_t stream, const ops::MoeExpertsDeferral* deferral = nullptr) {
        const int hidden = fixture_.geometry.hidden;
        const int top_k  = fixture_.geometry.top_k;
        Tensor x(x_.p, DType::BF16, {hidden, tokens_});
        Tensor ids(ids_.p, DType::I32, {top_k, tokens_});
        Tensor weights(weights_.p, DType::FP32, {top_k, tokens_});
        const Tensor scale = shared_scale();
        Tensor y(y_.data(), DType::BF16, {hidden, tokens_});
        ops::moe_experts(x, ids, weights, scale, bank(), profile_, y, workspace_, stream, deferral);
    }

    // moe_experts_local_partial into the FP32 partial, local_experts I32 [16].
    void invoke_local(cudaStream_t stream, const DeviceBuffer& local_experts,
                      const ops::MoeExpertsDeferral* deferral = nullptr) {
        const int hidden = fixture_.geometry.hidden;
        const int top_k  = fixture_.geometry.top_k;
        Tensor x(x_.p, DType::BF16, {hidden, tokens_});
        Tensor ids(ids_.p, DType::I32, {top_k, tokens_});
        Tensor weights(weights_.p, DType::FP32, {top_k, tokens_});
        const Tensor scale = shared_scale();
        Tensor mask(local_experts.p, DType::I32, {ops::kMoeExpertMaskWords});
        Tensor partial(partial_.data(), DType::FP32, {hidden, tokens_});
        ops::moe_experts_local_partial(x, ids, weights, scale, bank(), profile_, mask, partial,
                                       workspace_, stream, deferral);
    }

    // Poisons y and the partial and orders the poison before work on any stream.
    void poison_output() {
        y_.fill(0xff);
        partial_.fill(0xff);
        cuda_synchronize();
    }

    [[nodiscard]] std::vector<float> partial_output() const {
        return from_device<float>(partial_.data(),
                                  static_cast<std::size_t>(tokens_) * fixture_.geometry.hidden);
    }

    [[nodiscard]] int verify_partial_guards(const std::string& label) const {
        return partial_.verify_guards(label);
    }

    [[nodiscard]] std::vector<std::uint16_t> output() const {
        return from_device<std::uint16_t>(y_.data(), static_cast<std::size_t>(tokens_) *
                                                         fixture_.geometry.hidden);
    }

    [[nodiscard]] int verify_guards(const std::string& label) const {
        return y_.verify_guards(label);
    }

    // Raw device views for the rejection checks.
    [[nodiscard]] void* x_data() const { return x_.p; }

    [[nodiscard]] void* ids_data() const { return ids_.p; }

    [[nodiscard]] void* weights_data() const { return weights_.p; }

    [[nodiscard]] void* shared_scale_data() const { return shared_scale_.p; }

    [[nodiscard]] void* y_data() { return y_.data(); }

private:
    const Fixture& fixture_;
    MoeActivationProfile profile_;
    int tokens_;
    DeviceBuffer x_, ids_, weights_, shared_scale_, table_, scales_, shared_scales_;
    GuardedDeviceBuffer y_;
    GuardedDeviceBuffer partial_;
    WorkspaceArena workspace_;
};

class Event {
public:
    Event() {
        cuda_check(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming), "cudaEventCreate");
    }

    ~Event() { cudaEventDestroy(event_); }

    Event(const Event&)            = delete;
    Event& operator=(const Event&) = delete;

    [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

// Deferred records: the first `count` routed experts in ascending id (host- and device-resident
// alike; none for count 0, a deferral with nothing deferred) whose expert-table entries name a
// poisoned record (every byte 0x7F: an E4M3 NaN in every scale byte, or at MXFP4G32 scale 1 with
// codes of 6 and -6, wrong values either way; codec tag kept) and whose
// deferral slots start poisoned and receive the true record only from copies on a second stream
// that first sleeps on the host. y is therefore correct only if the Op reads the deferred records
// from the slots, and only after the ready event.
class DeferredRecords {
public:
    static constexpr std::uint8_t kPoison = 0x7F;

    DeferredRecords(const Fixture& fixture, const BankState& state, const Inputs& inputs,
                    std::size_t count)
        : experts_(fixture.geometry.experts),
          poison_(static_cast<std::size_t>(
              fixture.geometry.record_bytes(fixture.geometry.base_codec()))),
          column_(static_cast<std::size_t>(experts_) * sizeof(std::uint64_t)) {
        poison_.fill(kPoison);
        const std::set<int> routed(inputs.ids.begin(), inputs.ids.end());
        std::vector<std::uint64_t> entries(experts_, 0);
        for (const int id : routed) {
            if (ids_.size() == count) { break; }
            const auto& expert =
                fixture
                    .experts[static_cast<std::size_t>(state.record[static_cast<std::size_t>(id)])];
            ids_.push_back(id);
            codecs_.push_back(expert.codec);
            sources_.push_back(
                static_cast<const std::uint8_t*>(fixture.device_records.p) +
                fixture
                    .offsets[static_cast<std::size_t>(state.record[static_cast<std::size_t>(id)])]);
            slots_.push_back(std::make_unique<GuardedDeviceBuffer>(expert.record.size()));
            entries[static_cast<std::size_t>(id)] =
                reinterpret_cast<std::uintptr_t>(slots_.back()->data());
        }
        column_.copy_from_host(entries.data(), column_.bytes);
    }

    // Points every deferred expert's table entry at the poisoned record.
    void poison_table(Run& run) const {
        for (std::size_t i = 0; i < ids_.size(); ++i) {
            run.set_entry(ids_[i],
                          reinterpret_cast<std::uintptr_t>(poison_.p) | table_tag(codecs_[i]));
        }
    }

    void poison_slots() {
        for (const auto& slot : slots_) { slot->fill(kPoison); }
        cuda_synchronize();
    }

    // Enqueues on `copies`: a 30 ms host sleep, the true records into the slots, then ready.
    void enqueue_copies(cudaStream_t copies) {
        cuda_check(cudaLaunchHostFunc(
                       copies,
                       [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(30)); },
                       nullptr),
                   "delay");
        for (std::size_t i = 0; i < ids_.size(); ++i) {
            cuda_check(cudaMemcpyAsync(slots_[i]->data(), sources_[i], slots_[i]->bytes(),
                                       cudaMemcpyDeviceToDevice, copies),
                       "deferred record copy");
        }
        cuda_check(cudaEventRecord(ready_.get(), copies), "ready record");
    }

    [[nodiscard]] ops::MoeExpertsDeferral deferral() const {
        return {Tensor(column_.p, DType::I64, {experts_}), ready_.get()};
    }

    int verify_guards(const std::string& label) const {
        int failures = 0;
        for (const auto& slot : slots_) { failures += slot->verify_guards(label + " slot"); }
        return failures;
    }

private:
    int experts_;
    DeviceBuffer poison_;
    DeviceBuffer column_;
    Event ready_;
    std::vector<int> ids_;
    std::vector<MoeExpertCodec> codecs_;
    std::vector<const std::uint8_t*> sources_;
    std::vector<std::unique_ptr<GuardedDeviceBuffer>> slots_;
};

struct Case {
    int tokens;
    Routing routing;
    bool mixed;
    RecordSet records;
    int samples;
    bool graph;
    int deferred; // routed experts read through a deferral; 0: a deferral defers none; -1: none
    std::uint32_t seed;
    MoeActivationProfile profile = MoeActivationProfile::A16;
    bool outliers                = false; // make_inputs' outlier tokens
};

const char* profile_name(MoeActivationProfile profile) {
    return profile == MoeActivationProfile::A8 ? " a8" : "";
}

std::string describe(const Case& c) {
    const char* routing = c.routing == Routing::Skewed     ? "skewed"
                          : c.routing == Routing::Distinct ? "distinct"
                                                           : "concentrated";
    const char* records = c.records == RecordSet::Standard    ? ""
                          : c.records == RecordSet::Subnormal ? " subnormal-scales"
                                                              : " narrow-scales";
    return "moe_experts" + std::string(profile_name(c.profile)) + " T=" + std::to_string(c.tokens) +
           " " + routing + (c.mixed ? " mixed-host" : " device") + records +
           (c.outliers ? " outliers" : "") + (c.graph ? " graph" : "") +
           (c.deferred < 0 ? "" : " deferred=" + std::to_string(c.deferred));
}

// Runs the Op on the tokens of `inputs` in a random order and compares every token's column of y
// with its column in `bits` exactly: a token's output does not depend on the call's other tokens.
int verify_token_order(const std::string& label, const Fixture& fixture, const BankState& state,
                       const Inputs& inputs, MoeActivationProfile profile,
                       const std::vector<std::uint16_t>& bits, std::uint32_t seed) {
    const auto hidden = static_cast<std::size_t>(fixture.geometry.hidden);
    const auto top_k  = static_cast<std::size_t>(fixture.geometry.top_k);
    const auto tokens = static_cast<std::size_t>(inputs.tokens);
    std::vector<std::size_t> order(tokens);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::mt19937 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    Inputs permuted{inputs.tokens, std::vector<float>(inputs.x.size()),
                    std::vector<std::int32_t>(inputs.ids.size()),
                    std::vector<float>(inputs.weights.size()), std::vector<float>(tokens)};
    std::vector<std::uint16_t> expected(bits.size());
    for (std::size_t t = 0; t < tokens; ++t) {
        const std::size_t source = order[t];
        for (std::size_t k = 0; k < hidden; ++k) {
            permuted.x[t * hidden + k] = inputs.x[source * hidden + k];
            expected[t * hidden + k]   = bits[source * hidden + k];
        }
        for (std::size_t j = 0; j < top_k; ++j) {
            permuted.ids[t * top_k + j]     = inputs.ids[source * top_k + j];
            permuted.weights[t * top_k + j] = inputs.weights[source * top_k + j];
        }
        permuted.shared_scale[t] = inputs.shared_scale[source];
    }
    Run run(fixture, permuted, profile);
    run.upload(state);
    run.poison_output();
    run.invoke(nullptr);
    cuda_synchronize();
    return verify_exact((label + " token order").c_str(), run.output(), expected);
}

int run_case(const Fixture& fixture, const Case& c) {
    const std::string label = describe(c) + geometry_name(fixture.geometry);
    const BankState state   = make_bank_state(fixture.geometry, c.records, 0, c.mixed, c.seed + 5);
    const Inputs inputs     = make_inputs(fixture, state, c.tokens, c.routing,
                                          c.records == RecordSet::Standard, c.seed, c.outliers);
    const std::vector<int> sampled = sample_tokens(c.tokens, c.samples, c.seed + 9);
    Run run(fixture, inputs, c.profile);
    run.upload(state);
    run.poison_output();
    run.invoke(nullptr);
    cuda_synchronize();
    const std::vector<std::uint16_t> bits = run.output();
    int failures = verify_output(label, fixture, state, inputs, bits, sampled, c.profile);
    failures += run.verify_guards(label + " y");
    // Determinism: a second call on the same inputs is bit-identical.
    run.poison_output();
    run.invoke(nullptr);
    cuda_synchronize();
    failures += verify_exact((label + " repeat").c_str(), run.output(), bits);
    if (c.tokens > 1) {
        failures += verify_token_order(label, fixture, state, inputs, c.profile, bits, c.seed + 11);
    }

    if (c.deferred >= 0) {
        // Eager: the copies run on a second stream after a host sleep; the Op's stream waits for
        // ready before the deferred experts. Then a captured fork/join replayed twice, with the
        // slots poisoned again before each replay.
        DeferredRecords deferred(fixture, state, inputs, static_cast<std::size_t>(c.deferred));
        deferred.poison_table(run);
        const Stream main;
        const Stream copies;
        const ops::MoeExpertsDeferral deferral = deferred.deferral();
        deferred.poison_slots();
        run.poison_output();
        deferred.enqueue_copies(copies.get());
        run.invoke(main.get(), &deferral);
        cuda_synchronize();
        failures += verify_exact((label + " eager").c_str(), run.output(), bits);
        failures += run.verify_guards(label + " deferred y");

        const Event fork;
        const Graph graph(main.get(), [&](cudaStream_t s) {
            cuda_check(cudaEventRecord(fork.get(), s), "fork record");
            cuda_check(cudaStreamWaitEvent(copies.get(), fork.get(), 0), "fork wait");
            deferred.enqueue_copies(copies.get());
            run.invoke(s, &deferral);
        });
        for (int replay = 0; replay < 2; ++replay) {
            deferred.poison_slots();
            run.poison_output();
            graph.replay(main.get());
            failures += verify_exact((label + " graph replay " + std::to_string(replay)).c_str(),
                                     run.output(), bits);
        }
        failures += deferred.verify_guards(label);
        run.upload(state);
    }

    if (c.graph) {
        // Capture, replay, then change every table entry (residency and codec) and the matrix
        // scales between replays.
        const Stream stream;
        const Graph graph(stream.get(), [&](cudaStream_t s) { run.invoke(s); });
        run.poison_output();
        graph.replay(stream.get());
        failures += verify_exact((label + " graph replay").c_str(), run.output(), bits);

        BankState changed = make_bank_state(fixture.geometry, c.records, 1, c.mixed, c.seed + 6);
        for (std::size_t id = 0; id < changed.host_resident.size(); ++id) {
            changed.host_resident[id] = !state.host_resident[id];
        }
        run.upload(changed);
        run.poison_output();
        graph.replay(stream.get());
        const std::vector<std::uint16_t> replayed = run.output();
        failures += verify_output(label + " replay after table change", fixture, changed, inputs,
                                  replayed, sampled, c.profile);
        run.poison_output();
        run.invoke(nullptr);
        cuda_synchronize();
        failures +=
            verify_exact((label + " eager after table change").c_str(), run.output(), replayed);
    }
    return failures;
}

// Expert-helper split: which experts are local.
enum class Locality : std::uint8_t { All, None, Random };

std::vector<bool> make_locality(Locality locality, std::uint32_t seed) {
    std::vector<bool> local(kSplitExperts, locality == Locality::All);
    if (locality == Locality::Random) {
        std::mt19937 rng(seed);
        for (std::size_t id = 0; id < local.size(); ++id) { local[id] = (rng() & 1U) != 0; }
    }
    return local;
}

// The I32 [16] bitset of moe_experts_local_partial and moe_expert_partition.
std::vector<std::int32_t> locality_words(const std::vector<bool>& local) {
    std::vector<std::uint32_t> words(ops::kMoeExpertMaskWords, 0);
    for (std::size_t id = 0; id < local.size(); ++id) {
        if (local[id]) { words[id / 32] |= 1U << (id % 32); }
    }
    std::vector<std::int32_t> bits(words.size());
    std::memcpy(bits.data(), words.data(), words.size() * sizeof(std::uint32_t));
    return bits;
}

// An address no allocation ever occupies (below Linux's mmap_min_addr on the host side of the
// unified address space, and outside every device allocation), 256-byte aligned like a record.
constexpr std::uint64_t kUnmappedRecord = 0x100;

// Points every non-local expert's table entry at kUnmappedRecord, keeping its codec bit: any read
// of a non-local record, summed or not, faults and fails the test.
void unmap_remote(Run& run, const Fixture& fixture, const BankState& state,
                  const std::vector<bool>& local) {
    for (int id = 0; id < kSplitExperts; ++id) {
        const auto index = static_cast<std::size_t>(id);
        if (local[index]) { continue; }
        const auto codec = fixture.experts[static_cast<std::size_t>(state.record[index])].codec;
        run.set_entry(id, kUnmappedRecord | table_tag(codec));
    }
}

// Compares the FP32 partial [T][2560] of every token against the Local restriction of the oracle
// with the profile's criterion and, for A8, against the represented-activation control.
int verify_partial(const std::string& label, const Fixture& fixture, const BankState& state,
                   const Inputs& inputs, const std::vector<bool>& local,
                   const std::vector<float>& partial, MoeActivationProfile profile) {
    std::vector<int> tokens(static_cast<std::size_t>(inputs.tokens));
    std::iota(tokens.begin(), tokens.end(), 0);
    const std::vector<double> got(partial.begin(), partial.end());
    const auto compare = [&](const std::string& name, OracleInput input,
                             const ReductionCriterion& criterion) {
        const std::vector<std::vector<double>> expected =
            oracle_tokens(fixture, state, inputs, tokens, Part::Local, &local, input);
        std::vector<double> reference;
        reference.reserve(got.size());
        for (const auto& row : expected) {
            reference.insert(reference.end(), row.begin(), row.end());
        }
        return verify_reduction(name, got, reference, criterion);
    };
    if (profile == MoeActivationProfile::A16) {
        return compare(label, OracleInput::Bf16, partial_criterion());
    }
    return compare(label, OracleInput::Bf16, a8_partial_criterion(fixture.geometry)) +
           compare(label + " represented-A8 control", OracleInput::RepresentedA8,
                   partial_criterion());
}

struct SplitCase {
    int tokens;
    Routing routing;
    Locality locality;
    bool graph;
    int deferred; // routed experts (local or not) read through a deferral; -1: no deferral
    std::uint32_t seed;
    MoeActivationProfile profile = MoeActivationProfile::A16;
};

std::string describe(const SplitCase& c) {
    const char* routing  = c.routing == Routing::Skewed     ? "skewed"
                           : c.routing == Routing::Distinct ? "distinct"
                                                            : "concentrated";
    const char* locality = c.locality == Locality::All    ? "all-local"
                           : c.locality == Locality::None ? "none-local"
                                                          : "random-local";
    return "moe_experts" + std::string(profile_name(c.profile)) +
           " split T=" + std::to_string(c.tokens) + " " + routing + " " + locality +
           (c.graph ? " graph" : "") +
           (c.deferred < 0 ? "" : " deferred=" + std::to_string(c.deferred));
}

// moe_expert_partition over the layer's table columns (resident and host; equal columns mean no
// mirror) and the static bitset, then join `partial` with the helper's share
// given as the BF16 export of its oracle (for A8, of the represented-activation oracle) over the
// complement of `routed`, the local set the partition must report: the routed_local bitset
// exactly, and the joined y against the full oracle.
int partition_and_join(const std::string& label, const Fixture& fixture, const BankState& state,
                       const Inputs& inputs, const SplitCase& c, const Run& run,
                       const DeviceBuffer& mask, const std::vector<std::int64_t>& resident_column,
                       const std::vector<std::int64_t>& host_column,
                       const std::vector<bool>& routed, const std::vector<float>& partial) {
    const auto tokens = static_cast<std::size_t>(c.tokens);
    DeviceBuffer compact_map(tokens * sizeof(std::int32_t));
    DeviceBuffer compact_count(16);
    DeviceBuffer compact_x(tokens * kSplitHidden * sizeof(std::uint16_t));
    DeviceBuffer compact_ids(tokens * kSplitTopK * sizeof(std::int32_t));
    DeviceBuffer compact_weights(tokens * kSplitTopK * sizeof(float));
    DeviceBuffer routed_local(ops::kMoeExpertMaskWords * sizeof(std::int32_t));
    const DeviceBuffer resident = to_device(resident_column);
    const DeviceBuffer host     = to_device(host_column);
    // The cache's mirror activity: placement closed, and a slot count that is nonzero exactly when
    // some expert is resident. It may over-count the mirrors (resident static-local experts), which
    // the partition's contract allows: only a zero count promises that nothing outside the static
    // set is resident.
    std::array<std::int32_t, ops::kMoeMirrorActivityEntries> activity_words{};
    for (std::size_t e = 0; e < resident_column.size(); ++e) {
        if (resident_column[e] != host_column[e]) { ++activity_words[ops::kMoeMirrorSlots]; }
    }
    const DeviceBuffer activity =
        to_device(std::vector<std::int32_t>(activity_words.begin(), activity_words.end()));
    // The round runs its mirrored routes on the primary, so the resident experts are local.
    const DeviceBuffer side = to_device(
        std::vector<std::int32_t>{static_cast<std::int32_t>(ops::MoeMirrorSide::Primary)});
    {
        Tensor x(run.x_data(), DType::BF16, {kSplitHidden, c.tokens});
        Tensor ids(run.ids_data(), DType::I32, {kSplitTopK, c.tokens});
        Tensor weights(run.weights_data(), DType::FP32, {kSplitTopK, c.tokens});
        Tensor bits(mask.p, DType::I32, {ops::kMoeExpertMaskWords});
        const ops::MoePartitionMirrors mirrors{
            .expert_ptr = Tensor(resident.p, DType::I64, {kSplitExperts}),
            .host_ptr   = Tensor(host.p, DType::I64, {kSplitExperts}),
            .activity   = Tensor(activity.p, DType::I32, {ops::kMoeMirrorActivityEntries}),
            .side       = Tensor(side.p, DType::I32, {1})};
        Tensor routed_view(routed_local.p, DType::I32, {ops::kMoeExpertMaskWords});
        Tensor map(compact_map.p, DType::I32, {c.tokens});
        Tensor count(compact_count.p, DType::I32, {1});
        Tensor cx(compact_x.p, DType::BF16, {kSplitHidden, c.tokens});
        Tensor cids(compact_ids.p, DType::I32, {kSplitTopK, c.tokens});
        Tensor cweights(compact_weights.p, DType::FP32, {kSplitTopK, c.tokens});
        ops::moe_expert_partition(x, ids, weights, bits, &mirrors, routed_view, map, count, cx,
                                  cids, cweights, nullptr);
    }
    cuda_synchronize();
    int failures = verify_exact((label + " routed_local").c_str(),
                                from_device<std::int32_t>(routed_local.p, ops::kMoeExpertMaskWords),
                                locality_words(routed));
    const std::vector<std::int32_t> map = from_device<std::int32_t>(compact_map.p, tokens);
    // Compact columns the join must not read hold NaN.
    std::vector<std::uint16_t> helper(tokens * kSplitHidden, 0x7fc0U);
    std::vector<int> participants;
    for (int t = 0; t < c.tokens; ++t) {
        if (map[static_cast<std::size_t>(t)] >= 0) { participants.push_back(t); }
    }
    // The helper's share follows the same activation profile (the R9700 helper's A8 prefill
    // applies the same codec), so for A8 it is the represented-activation oracle.
    const std::vector<std::vector<double>> remote = oracle_tokens(
        fixture, state, inputs, participants, Part::Helper, &routed,
        c.profile == MoeActivationProfile::A8 ? OracleInput::RepresentedA8 : OracleInput::Bf16);
    std::vector<double> export_error(tokens * kSplitHidden);
    for (std::size_t i = 0; i < participants.size(); ++i) {
        const auto token  = static_cast<std::size_t>(participants[i]);
        const auto column = static_cast<std::size_t>(map[token]) * kSplitHidden;
        for (std::size_t n = 0; n < kSplitHidden; ++n) {
            const auto bits                        = f32_to_bf16(static_cast<float>(remote[i][n]));
            helper[column + n]                     = bits;
            export_error[token * kSplitHidden + n] = bf16_to_f32(bits) - remote[i][n];
        }
    }
    const DeviceBuffer helper_device = to_device(helper);
    constexpr auto streams           = ops::kHyperConnectionStreams;
    constexpr auto flat              = kSplitHidden * streams;
    GuardedDeviceBuffer y(tokens * flat * sizeof(std::uint16_t));
    std::mt19937 rng(c.seed + 17);
    std::normal_distribution<float> normal(0.F, 0.25F);
    std::uniform_real_distribution<float> offset(0.F, 0.125F);
    std::vector<std::uint16_t> residual(tokens * flat);
    for (auto& bits : residual) { bits = f32_to_bf16(normal(rng)); }
    std::vector<float> scales(tokens * streams);
    for (std::size_t t = 0; t < tokens; ++t) {
        for (int s = 0; s < streams; ++s) {
            scales[t * streams + static_cast<std::size_t>(s)] =
                0.25F * static_cast<float>(s + 1) + offset(rng);
        }
    }
    const auto r     = to_device(residual);
    const auto scale = to_device(scales);
    y.fill(0xff);
    {
        const DeviceBuffer partial_device = to_device(partial);
        Tensor partial_view(partial_device.p, DType::FP32, {kSplitHidden, c.tokens});
        Tensor map_view(compact_map.p, DType::I32, {c.tokens});
        Tensor helper_view(helper_device.p, DType::BF16, {kSplitHidden, c.tokens});
        Tensor y_view(y.data(), DType::BF16, {kSplitHidden, streams, c.tokens});
        ops::hyper_connection_inject_joined(
            Tensor(r.p, DType::BF16, {kSplitHidden, streams, c.tokens}), partial_view, map_view,
            helper_view, Tensor(scale.p, DType::FP32, {streams, c.tokens}), y_view, nullptr);
        cuda_synchronize();
    }
    std::vector<int> all(tokens);
    std::iota(all.begin(), all.end(), 0);
    // Check the accumulated result against the full expert oracle and separately check every
    // injected word exactly, using the actual local partial and the independent remote partial.
    std::vector<std::uint16_t> joined(tokens * kSplitHidden);
    std::vector<std::uint16_t> expected(tokens * flat);
    for (std::size_t t = 0; t < tokens; ++t) {
        const auto column = map[t];
        for (std::size_t n = 0; n < kSplitHidden; ++n) {
            const auto j = t * kSplitHidden + n;
            float sum    = partial[j];
            if (column >= 0) {
                sum += bf16_to_f32(helper[static_cast<std::size_t>(column) * kSplitHidden + n]);
            }
            joined[j] = f32_to_bf16(sum);
            for (int i = 0; i < streams; ++i) {
                const auto s = t * streams + static_cast<std::size_t>(i);
                const auto k = s * kSplitHidden + n;
                expected[k]  = f32_to_bf16(
                    std::fma(scales[s], bf16_to_f32(joined[j]), bf16_to_f32(residual[k])));
            }
        }
    }
    failures += verify_exact((label + " injected").c_str(),
                             from_device<std::uint16_t>(y.data(), expected.size()), expected);
    failures += verify_output(label + " joined", fixture, state, inputs, joined, all, c.profile,
                              export_error);
    failures += y.verify_guards(label + " joined y");
    return failures;
}

// Mirrors: half of the helper-owned experts get exact VRAM copies of their records, which the
// resident table column names. The partition must make exactly those experts local, the local
// partial reading the copies must equal bit for bit the partial of the same local set over the
// original records (a mirrored route is computed as that record would be), and the join with the
// helper's share of the remaining experts must match the full oracle. Leaves the run's table
// changed.
int run_mirror_split(const std::string& split_label, const Fixture& fixture, const BankState& state,
                     const Inputs& inputs, const SplitCase& c, Run& run,
                     const std::vector<bool>& local) {
    const std::string label = split_label + " mirrors";
    std::mt19937 rng(c.seed + 9);
    std::vector<bool> routed = local;
    std::vector<int> mirrors;
    for (int id = 0; id < kSplitExperts; ++id) {
        if (!local[static_cast<std::size_t>(id)] && (rng() & 1U) != 0) {
            routed[static_cast<std::size_t>(id)] = true;
            mirrors.push_back(id);
        }
    }
    const std::vector<std::int64_t> host_column = run.entries(state);
    std::vector<std::int64_t> resident_column   = host_column;
    std::size_t bytes                           = 0;
    for (const int id : mirrors) {
        bytes += static_cast<std::size_t>(ops::moe_expert_record_bytes(
            static_cast<MoeExpertCodec>(host_column[static_cast<std::size_t>(id)] & 1)));
    }
    DeviceBuffer copies(std::max<std::size_t>(bytes, 256));
    std::size_t offset = 0;
    for (const int id : mirrors) {
        const auto entry  = static_cast<std::uint64_t>(host_column[static_cast<std::size_t>(id)]);
        const auto codec  = static_cast<MoeExpertCodec>(entry & 1U);
        const auto record = static_cast<std::size_t>(ops::moe_expert_record_bytes(codec));
        auto* destination = static_cast<std::uint8_t*>(copies.p) + offset;
        // NOLINTNEXTLINE(performance-no-int-to-ptr): a record address as the table holds it.
        const auto* source = reinterpret_cast<const void*>(entry & ~std::uint64_t{1});
        cuda_check(cudaMemcpy(destination, source, record, cudaMemcpyDefault), "mirror copy");
        resident_column[static_cast<std::size_t>(id)] = static_cast<std::int64_t>(
            reinterpret_cast<std::uintptr_t>(destination) | static_cast<std::uintptr_t>(codec));
        offset += record;
    }

    // The reference: the same local set over the original records.
    run.upload(state);
    unmap_remote(run, fixture, state, routed);
    DeviceBuffer routed_mask = to_device(locality_words(routed));
    run.poison_output();
    run.invoke_local(nullptr, routed_mask);
    cuda_synchronize();
    const std::vector<float> reference = run.partial_output();

    // The mirrored run: the partition's bitset over the copies.
    DeviceBuffer static_mask = to_device(locality_words(local));
    int failures = partition_and_join(label, fixture, state, inputs, c, run, static_mask,
                                      resident_column, host_column, routed, reference);
    for (const int id : mirrors) {
        run.set_entry(id,
                      static_cast<std::uint64_t>(resident_column[static_cast<std::size_t>(id)]));
    }
    run.poison_output();
    run.invoke_local(nullptr, routed_mask);
    cuda_synchronize();
    failures +=
        verify_exact((label + " partial from mirrors").c_str(), run.partial_output(), reference);
    failures +=
        verify_partial(label + " partial", fixture, state, inputs, routed, reference, c.profile);
    return failures;
}

// The Nano split over two helpers: the experts outside `local` are dealt to the helpers at random.
// Each helper's partition (whose local set is every expert the helper does not compute) must select
// exactly its routes, and moe_expert_join of `partial` with each helper's FP64 oracle share, stored
// as FP32 in the compact columns, must equal ops::rmsnorm of the host's FP32 additions in helper
// order exactly. Those sums must meet the full oracle within the output criterion.
int nano_partition_and_join(const std::string& label, const Fixture& fixture,
                            const BankState& state, const Inputs& inputs, const SplitCase& c,
                            const Run& run, const std::vector<bool>& local,
                            const std::vector<float>& partial) {
    constexpr int kHelpers = ops::kMoeJoinMaxHelpers;
    const int hidden       = fixture.geometry.hidden;
    const int top_k        = fixture.geometry.top_k;
    const auto tokens      = static_cast<std::size_t>(c.tokens);
    const auto width       = static_cast<std::size_t>(hidden);
    const auto routes      = static_cast<std::size_t>(top_k);
    std::mt19937 rng(c.seed + 13);
    std::vector<int> owner(kSplitExperts, -1);
    for (std::size_t id = 0; id < owner.size(); ++id) {
        if (!local[id]) { owner[id] = static_cast<int>(rng() % kHelpers); }
    }
    int failures = 0;
    std::vector<float> sum(partial);
    std::vector<DeviceBuffer> maps;
    std::vector<DeviceBuffer> sums;
    std::vector<ops::MoeHelperPartial> helpers;
    for (int h = 0; h < kHelpers; ++h) {
        const std::string name = label + " helper " + std::to_string(h);
        std::vector<bool> elsewhere(kSplitExperts);
        for (std::size_t id = 0; id < elsewhere.size(); ++id) { elsewhere[id] = owner[id] != h; }
        const DeviceBuffer mask = to_device(locality_words(elsewhere));
        DeviceBuffer routed(ops::kMoeExpertMaskWords * sizeof(std::int32_t));
        DeviceBuffer map(tokens * sizeof(std::int32_t));
        DeviceBuffer count(16);
        DeviceBuffer compact_x(tokens * width * sizeof(std::uint16_t));
        DeviceBuffer compact_ids(tokens * routes * sizeof(std::int32_t));
        DeviceBuffer compact_weights(tokens * routes * sizeof(float));
        {
            Tensor routed_view(routed.p, DType::I32, {ops::kMoeExpertMaskWords});
            Tensor map_view(map.p, DType::I32, {c.tokens});
            Tensor count_view(count.p, DType::I32, {1});
            Tensor x_view(compact_x.p, DType::BF16, {hidden, c.tokens});
            Tensor ids_view(compact_ids.p, DType::I32, {top_k, c.tokens});
            Tensor weights_view(compact_weights.p, DType::FP32, {top_k, c.tokens});
            ops::moe_expert_partition(Tensor(run.x_data(), DType::BF16, {hidden, c.tokens}),
                                      Tensor(run.ids_data(), DType::I32, {top_k, c.tokens}),
                                      Tensor(run.weights_data(), DType::FP32, {top_k, c.tokens}),
                                      Tensor(mask.p, DType::I32, {ops::kMoeExpertMaskWords}),
                                      nullptr, routed_view, map_view, count_view, x_view, ids_view,
                                      weights_view, nullptr);
            cuda_synchronize();
        }
        std::vector<std::int32_t> expected_map(tokens, -1);
        std::vector<int> participants;
        for (std::size_t t = 0; t < tokens; ++t) {
            bool participates = false;
            for (std::size_t j = 0; j < routes; ++j) {
                participates |= owner[static_cast<std::size_t>(inputs.ids[t * routes + j])] == h;
            }
            if (!participates) { continue; }
            expected_map[t] = static_cast<std::int32_t>(participants.size());
            participants.push_back(static_cast<int>(t));
        }
        failures += verify_exact((name + " map").c_str(), from_device<std::int32_t>(map.p, tokens),
                                 expected_map);
        failures +=
            verify_exact((name + " count").c_str(), from_device<std::int32_t>(count.p, 1),
                         std::vector<std::int32_t>{static_cast<std::int32_t>(participants.size())});
        // Part::Helper sums the routes outside its local set: this helper's.
        const std::vector<std::vector<double>> share = oracle_tokens(
            fixture, state, inputs, participants, Part::Helper, &elsewhere,
            c.profile == MoeActivationProfile::A8 ? OracleInput::RepresentedA8 : OracleInput::Bf16);
        std::vector<float> columns(tokens * width, std::numeric_limits<float>::quiet_NaN());
        for (std::size_t i = 0; i < participants.size(); ++i) {
            const auto token = static_cast<std::size_t>(participants[i]);
            for (std::size_t n = 0; n < width; ++n) {
                const auto value       = static_cast<float>(share[i][n]);
                columns[i * width + n] = value;
                sum[token * width + n] += value;
            }
        }
        maps.push_back(std::move(map));
        sums.push_back(to_device(columns));
        helpers.push_back({.sums = Tensor(sums.back().p, DType::FP32, {hidden, c.tokens}),
                           .column_of_token = Tensor(maps.back().p, DType::I32, {c.tokens})});
    }
    const DeviceBuffer partial_device = to_device(partial);
    GuardedDeviceBuffer y(tokens * width * sizeof(std::uint16_t));
    y.fill(0xff);
    Tensor y_view(y.data(), DType::BF16, {hidden, c.tokens});
    const std::vector<std::int32_t> clear(ops::kMoeJoinMaxHelpers, 0);
    const DeviceBuffer flags = to_device(clear);
    Tensor flags_view(flags.p, DType::I32, {ops::kMoeJoinMaxHelpers});
    std::vector<std::uint16_t> expected(sum.size());
    std::transform(sum.begin(), sum.end(), expected.begin(), f32_to_bf16);
    constexpr float kEps    = 1.0e-5F;
    const DeviceBuffer norm = to_device(std::vector<std::uint16_t>(width, f32_to_bf16(1.25F)));
    const Tensor norm_view(norm.p, DType::BF16, {hidden});
    const DeviceBuffer sum_device = to_device(expected);
    DeviceBuffer normed(sum_device.bytes);
    Tensor normed_view(normed.p, DType::BF16, {hidden, c.tokens});
    ops::rmsnorm(Tensor(sum_device.p, DType::BF16, {hidden, c.tokens}), norm_view, kEps, false,
                 normed_view, nullptr);
    ops::moe_expert_join(Tensor(partial_device.p, DType::FP32, {hidden, c.tokens}), helpers,
                         norm_view, kEps, y_view, flags_view, nullptr);
    cuda_synchronize();
    failures += verify_exact((label + " finite flags").c_str(),
                             from_device<std::int32_t>(flags.p, clear.size()), clear);
    std::vector<int> all(tokens);
    std::iota(all.begin(), all.end(), 0);
    failures += verify_exact((label + " joined and normed").c_str(),
                             from_device<std::uint16_t>(y.data(), expected.size()),
                             from_device<std::uint16_t>(normed.p, expected.size()));
    failures += verify_output(label + " joined", fixture, state, inputs, expected, all, c.profile);
    failures += y.verify_guards(label + " joined y");
    return failures;
}

// moe_experts_local_partial against the Local oracle (with every non-local record unmapped), then,
// up to kMoeHelperMaxTokens, the geometry's join: at Nano nano_partition_and_join, at Flash-Next
// partition_and_join without mirrors and, for random A16 locality,
// run_mirror_split; above the helper round extents the partial is checked alone. All-local
// partials round to moe_experts' output bit for bit (the same contributions and slot-order sum).
// With graph, a captured local partial is replayed after the bitset and the table change.
int run_split_case(const Fixture& fixture, const SplitCase& c) {
    const bool nano = fixture.geometry == ops::kNanoMoe;
    if (fixture.geometry != kSplitGeometry && !nano) {
        throw std::logic_error("moe_experts test: the geometry has no expert-helper split");
    }
    const std::string label = describe(c) + geometry_name(fixture.geometry);
    const BankState state =
        make_bank_state(fixture.geometry, RecordSet::Standard, 0, true, c.seed + 5);
    const Inputs inputs           = make_inputs(fixture, state, c.tokens, c.routing, true, c.seed);
    const std::vector<bool> local = make_locality(c.locality, c.seed + 7);
    Run run(fixture, inputs, c.profile);
    run.upload(state);
    run.poison_output();
    run.invoke(nullptr);
    cuda_synchronize();
    const std::vector<std::uint16_t> ordinary = run.output();

    unmap_remote(run, fixture, state, local);
    DeviceBuffer mask = to_device(locality_words(local));
    run.poison_output();
    run.invoke_local(nullptr, mask);
    cuda_synchronize();
    const std::vector<float> partial = run.partial_output();
    // Without a local expert Nano, which has no shared expert, computes nothing: exact zeros.
    int failures =
        nano && c.locality == Locality::None
            ? verify_exact((label + " zero partial").c_str(), partial,
                           std::vector<float>(partial.size(), 0.0F))
            : verify_partial(label + " partial", fixture, state, inputs, local, partial, c.profile);
    failures += run.verify_partial_guards(label + " partial");
    if (c.locality == Locality::All) {
        std::vector<std::uint16_t> rounded(partial.size());
        std::transform(partial.begin(), partial.end(), rounded.begin(), f32_to_bf16);
        failures += verify_exact((label + " all-local rounding").c_str(), rounded, ordinary);
    }

    if (nano && c.tokens <= ops::kMoeHelperMaxTokens) {
        failures += nano_partition_and_join(label, fixture, state, inputs, c, run, local, partial);
    } else if (c.tokens <= ops::kMoeHelperMaxTokens) {
        const std::vector<std::int64_t> host_column = run.entries(state);
        failures += partition_and_join(label, fixture, state, inputs, c, run, mask, host_column,
                                       host_column, local, partial);
        if (c.locality == Locality::Random && c.profile == MoeActivationProfile::A16) {
            failures += run_mirror_split(label, fixture, state, inputs, c, run, local);
            run.upload(state);
            unmap_remote(run, fixture, state, local);
        }
    }

    if (c.deferred >= 0) {
        // The deferral of run_case on the local partial: deferred table entries name the poisoned
        // record and their slots receive the true records only after a host sleep on a second
        // stream; non-local deferred experts must stay unread.
        DeferredRecords deferred(fixture, state, inputs, static_cast<std::size_t>(c.deferred));
        deferred.poison_table(run);
        const Stream main;
        const Stream copies;
        const ops::MoeExpertsDeferral deferral = deferred.deferral();
        deferred.poison_slots();
        run.poison_output();
        deferred.enqueue_copies(copies.get());
        run.invoke_local(main.get(), mask, &deferral);
        cuda_synchronize();
        failures += verify_exact((label + " deferred").c_str(), run.partial_output(), partial);
        failures += deferred.verify_guards(label);
        run.upload(state);
        unmap_remote(run, fixture, state, local);
    }

    if (c.graph) {
        const Stream stream;
        const Graph graph(stream.get(), [&](cudaStream_t s) { run.invoke_local(s, mask); });
        run.poison_output();
        graph.replay(stream.get());
        failures += verify_exact((label + " graph replay").c_str(), run.partial_output(), partial);

        const std::vector<bool> changed = make_locality(Locality::Random, c.seed + 8);
        run.upload(state);
        unmap_remote(run, fixture, state, changed);
        const std::vector<std::int32_t> words = locality_words(changed);
        mask.copy_from_host(words.data(), mask.bytes);
        run.poison_output();
        graph.replay(stream.get());
        const std::vector<float> replayed = run.partial_output();
        failures += verify_partial(label + " replay after bitset change", fixture, state, inputs,
                                   changed, replayed, c.profile);
        run.poison_output();
        run.invoke_local(nullptr, mask);
        cuda_synchronize();
        failures += verify_exact((label + " eager after bitset change").c_str(),
                                 run.partial_output(), replayed);
    }
    return failures;
}

// Rejections at the fixture's geometry. The Flash-Next fixture also checks the workspace bounds and
// the local partial's operands; the Qwen4 fixture checks that every operand must match its
// geometry (a Flash-Next k or table length is rejected) and that the local partial, which exists
// only at the Flash-Next geometry, is rejected.
// Nano has no shared expert: a shared operand or another geometry's expert table is rejected, and a
// local partial takes no shared scale.
int nano_invalid_argument_cases(const Fixture& fixture) {
    const MoeGeometry& geometry = fixture.geometry;
    const int hidden            = geometry.hidden;
    const int top_k             = geometry.top_k;
    const BankState state       = make_bank_state(geometry, RecordSet::Standard, 0, false, 3U);
    const Inputs inputs         = make_inputs(fixture, state, 2, Routing::Skewed, false, 3U);
    Run run(fixture, inputs, MoeActivationProfile::A16);
    run.upload(state);
    WorkspaceArena workspace(256);
    const auto call = [&](const Tensor& scale, std::int32_t table_entries, const auto& edit) {
        Tensor x(run.x_data(), DType::BF16, {hidden, 2});
        Tensor ids(run.ids_data(), DType::I32, {top_k, 2});
        Tensor weights(run.weights_data(), DType::FP32, {top_k, 2});
        Tensor y(run.y_data(), DType::BF16, {hidden, 2});
        ops::MoeExpertBank bank = run.bank();
        bank.expert_table       = Tensor(bank.expert_table.data, DType::I64, {table_entries});
        edit(bank);
        ops::moe_experts(x, ids, weights, scale, bank, MoeActivationProfile::A16, y, workspace,
                         nullptr);
    };
    const auto keep = [](ops::MoeExpertBank&) {};
    const Tensor none{};
    int failures = 0;
    failures += expect_invalid_argument(
        [&] { call(Tensor(run.shared_scale_data(), DType::FP32, {2}), geometry.experts, keep); },
        "moe_experts accepted a shared scale at Nano");
    failures += expect_invalid_argument(
        [&] {
            call(none, geometry.experts, [&](ops::MoeExpertBank& bank) {
                bank.shared_matrix_scales = Tensor(run.weights_data(), DType::FP32, {3});
            });
        },
        "moe_experts accepted shared matrix scales at Nano");
    failures += expect_invalid_argument(
        [&] {
            call(none, geometry.experts, [&](ops::MoeExpertBank& bank) {
                bank.shared_record = Tensor(run.weights_data(), DType::U8, {256});
            });
        },
        "moe_experts accepted a shared record at Nano");
    failures += expect_invalid_argument([&] { call(none, ops::kQwen4Moe.experts, keep); },
                                        "moe_experts accepted a Qwen4 expert table with Nano x");
    failures += expect_invalid_argument(
        [&] {
            const DeviceBuffer mask =
                to_device(std::vector<std::int32_t>(ops::kMoeExpertMaskWords, -1));
            Tensor x(run.x_data(), DType::BF16, {hidden, 2});
            Tensor ids(run.ids_data(), DType::I32, {top_k, 2});
            Tensor weights(run.weights_data(), DType::FP32, {top_k, 2});
            Tensor bits(mask.p, DType::I32, {ops::kMoeExpertMaskWords});
            const DeviceBuffer storage(static_cast<std::size_t>(hidden) * 2 * sizeof(float));
            Tensor partial(storage.p, DType::FP32, {hidden, 2});
            const Tensor scale(run.shared_scale_data(), DType::FP32, {2});
            ops::moe_experts_local_partial(x, ids, weights, scale, run.bank(),
                                           MoeActivationProfile::A16, bits, partial, workspace,
                                           nullptr);
        },
        "moe_experts_local_partial accepted a shared scale at Nano");
    return failures;
}

int invalid_argument_cases(const Fixture& fixture) {
    const MoeGeometry& geometry = fixture.geometry;
    const bool flash_next       = geometry == ops::kFlashNextMoe;
    const int hidden            = geometry.hidden;
    const int top_k             = geometry.top_k;
    const BankState state       = make_bank_state(geometry, RecordSet::Standard, 0, false, 3U);
    const Inputs inputs         = make_inputs(fixture, state, 2, Routing::Skewed, true, 3U);
    Run run(fixture, inputs, MoeActivationProfile::A16);
    run.upload(state);
    // Validation rejects these calls before the workspace is used.
    WorkspaceArena workspace(256);
    const auto call = [&](DType id_dtype, void* y_data, std::int32_t id_rows,
                          std::int32_t table_entries) {
        Tensor x(run.x_data(), DType::BF16, {hidden, 2});
        Tensor ids(run.ids_data(), id_dtype, {id_rows, 2});
        Tensor weights(run.weights_data(), DType::FP32, {id_rows, 2});
        Tensor scale(run.shared_scale_data(), DType::FP32, {2});
        Tensor y(y_data, DType::BF16, {hidden, 2});
        ops::MoeExpertBank bank = run.bank();
        bank.expert_table       = Tensor(bank.expert_table.data, DType::I64, {table_entries});
        ops::moe_experts(x, ids, weights, scale, bank, MoeActivationProfile::A16, y, workspace,
                         nullptr);
    };
    int failures = 0;
    failures +=
        expect_invalid_argument([&] { call(DType::FP32, run.y_data(), top_k, geometry.experts); },
                                "moe_experts accepted FP32 expert ids");
    failures +=
        expect_invalid_argument([&] { call(DType::I32, run.x_data(), top_k, geometry.experts); },
                                "moe_experts accepted y aliasing x");
    const auto local_call = [&](DType partial_dtype, std::int32_t mask_words) {
        const DeviceBuffer mask =
            to_device(std::vector<std::int32_t>(ops::kMoeExpertMaskWords, -1)); // all local
        Tensor x(run.x_data(), DType::BF16, {hidden, 2});
        Tensor ids(run.ids_data(), DType::I32, {top_k, 2});
        Tensor weights(run.weights_data(), DType::FP32, {top_k, 2});
        Tensor scale(run.shared_scale_data(), DType::FP32, {2});
        Tensor bits(mask.p, DType::I32, {mask_words});
        Tensor partial(run.y_data(), partial_dtype, {hidden, 2});
        ops::moe_experts_local_partial(x, ids, weights, scale, run.bank(),
                                       MoeActivationProfile::A16, bits, partial, workspace,
                                       nullptr);
    };
    const auto shared_call = [&](const auto& edit) {
        Tensor x(run.x_data(), DType::BF16, {hidden, 2});
        Tensor ids(run.ids_data(), DType::I32, {top_k, 2});
        Tensor weights(run.weights_data(), DType::FP32, {top_k, 2});
        Tensor scale(run.shared_scale_data(), DType::FP32, {2});
        Tensor y(run.y_data(), DType::BF16, {hidden, 2});
        ops::MoeExpertBank bank = run.bank();
        edit(bank);
        ops::moe_experts(x, ids, weights, scale, bank, MoeActivationProfile::A16, y, workspace,
                         nullptr);
    };
    if (!flash_next) {
        failures += expect_invalid_argument(
            [&] { call(DType::I32, run.y_data(), ops::kFlashNextMoe.top_k, geometry.experts); },
            "moe_experts accepted Flash-Next k with Qwen4 x");
        failures += expect_invalid_argument(
            [&] { call(DType::I32, run.y_data(), top_k, ops::kFlashNextMoe.experts); },
            "moe_experts accepted a Flash-Next expert table with Qwen4 x");
        failures += expect_invalid_argument([&] { local_call(DType::FP32, 16); },
                                            "moe_experts_local_partial accepted Qwen4");
        failures += expect_invalid_argument(
            [&] {
                shared_call([&](ops::MoeExpertBank& bank) {
                    bank.shared_record = Tensor(run.x_data(), DType::U8, {256});
                });
            },
            "moe_experts accepted an NVFP4 shared record at Qwen4");
        failures += expect_invalid_argument(
            [&] {
                shared_call(
                    [](ops::MoeExpertBank& bank) { std::swap(bank.shared_up, bank.shared_down); });
            },
            "moe_experts accepted a [H,I] shared up matrix");
        failures += expect_invalid_argument(
            [&] { shared_call([](ops::MoeExpertBank& bank) { bank.shared_gate = Weight{}; }); },
            "moe_experts accepted a missing shared gate matrix");
        return failures;
    }
    failures += expect_invalid_argument(
        [] {
            (void)ops::moe_experts_workspace_capacity_bytes(
                ops::kFlashNextMoe, ops::kMoeMaxTokens + 1, MoeActivationProfile::A8);
        },
        "moe_experts_workspace_capacity_bytes accepted T=16385");
    failures += expect_invalid_argument(
        [] {
            (void)ops::moe_experts_workspace_capacity_bytes(ops::kFlashNextMoe, 0,
                                                            MoeActivationProfile::A16);
        },
        "moe_experts_workspace_capacity_bytes accepted T=0");
    failures += expect_invalid_argument(
        [] {
            constexpr MoeGeometry kUnregistered{256,
                                                8,
                                                2560,
                                                512,
                                                288,
                                                ops::MoeRecordCodecs::Nvfp4G16,
                                                ops::MoeExpertActivation::SwiGlu,
                                                ops::MoeSharedCodec::Fp8RowScale,
                                                ops::MoeRoutingRule::Softmax,
                                                1.0F};
            (void)ops::moe_experts_workspace_capacity_bytes(kUnregistered, 1,
                                                            MoeActivationProfile::A16);
        },
        "moe_experts_workspace_capacity_bytes accepted an unregistered geometry");
    failures += expect_invalid_argument(
        [&] {
            shared_call([&](ops::MoeExpertBank& bank) { bank.shared_down.payload = run.x_data(); });
        },
        "moe_experts accepted an FP8 shared matrix at Flash-Next");
    failures += expect_invalid_argument([&] { local_call(DType::BF16, ops::kMoeExpertMaskWords); },
                                        "moe_experts_local_partial accepted a BF16 partial");
    failures += expect_invalid_argument([&] { local_call(DType::FP32, 8); },
                                        "moe_experts_local_partial accepted an I32 [8] bitset");
    return failures;
}

int run_full_flash_next(const Fixture& fixture) {
    int failures = invalid_argument_cases(fixture);
    // Token-tile route boundaries are at T = 256/257 and 1024/1025; above T = 16 a concentrated
    // routing splits each expert into several jobs. T = 16, 20 and 48 are verification extents
    // (four, five and twelve lanes of four tokens); distinct routing there gives more work items
    // than one wave of CTAs, in the deferred range too when 40 experts are deferred.
    const std::vector<Case> cases = {
        {1, Routing::Skewed, false, RecordSet::Standard, 48, false, -1, 11U},
        {1, Routing::Skewed, true, RecordSet::Standard, 48, false, 6, 13U},
        {1, Routing::Skewed, true, RecordSet::Standard, 48, true, 0, 15U},
        {2, Routing::Skewed, true, RecordSet::Standard, 48, false, -1, 17U},
        {12, Routing::Distinct, true, RecordSet::Standard, 48, true, 6, 19U},
        {12, Routing::Concentrated, true, RecordSet::Standard, 48, false, -1, 23U},
        {16, Routing::Skewed, true, RecordSet::Standard, 48, false, 6, 73U},
        {16, Routing::Distinct, true, RecordSet::Standard, 48, true, 0, 75U},
        {17, Routing::Concentrated, true, RecordSet::Standard, 48, false, 6, 27U},
        {20, Routing::Skewed, true, RecordSet::Standard, 48, false, 0, 77U},
        {20, Routing::Distinct, true, RecordSet::Standard, 48, false, 40, 79U},
        {12, Routing::Skewed, true, RecordSet::Subnormal, 48, false, -1, 25U},
        {48, Routing::Skewed, true, RecordSet::Standard, 48, true, 40, 85U},
        {48, Routing::Distinct, false, RecordSet::Standard, 48, false, 0, 83U},
        {64, Routing::Skewed, true, RecordSet::Standard, 64, false, -1, 29U},
        {65, Routing::Skewed, true, RecordSet::Standard, 65, false, 6, 31U},
        {65, Routing::Skewed, true, RecordSet::Narrow, 65, false, -1, 33U},
        {256, Routing::Skewed, true, RecordSet::Standard, 48, false, -1, 37U},
        {257, Routing::Skewed, true, RecordSet::Standard, 48, false, -1, 41U},
        {300, Routing::Skewed, true, RecordSet::Standard, 48, false, 6, 43U},
        {1000, Routing::Skewed, true, RecordSet::Standard, 48, false, -1, 47U},
        {1024, Routing::Skewed, false, RecordSet::Standard, 48, false, -1, 53U},
        {1025, Routing::Skewed, true, RecordSet::Standard, 48, false, 6, 59U},
        {1025, Routing::Skewed, true, RecordSet::Subnormal, 48, false, -1, 61U},
        {4096, Routing::Skewed, true, RecordSet::Standard, 48, true, -1, 67U},
        {8192, Routing::Skewed, true, RecordSet::Standard, 48, false, -1, 71U},
        {16384, Routing::Skewed, false, RecordSet::Standard, 48, false, -1, 87U},
        // A8 (one 64-token tile at every T): a single token with a deferral, a concentrated
        // routing in one job per expert with a graph replay after a table change and in two jobs
        // per expert (64 + 1) with narrow scales (every block scale within a binade step, so a
        // misapplied block scale is not hidden by the scale spread), subnormal scales, outlier
        // activations (subnormal codes), distinct routing with more deferred work items than one
        // wave, and the prefill extents up to a 16,384-token super-chunk.
        {1, Routing::Skewed, true, RecordSet::Standard, 48, false, 6, 301U,
         MoeActivationProfile::A8},
        {17, Routing::Concentrated, true, RecordSet::Standard, 48, true, -1, 303U,
         MoeActivationProfile::A8},
        {48, Routing::Distinct, true, RecordSet::Standard, 48, false, 40, 305U,
         MoeActivationProfile::A8},
        {65, Routing::Concentrated, true, RecordSet::Narrow, 65, false, 6, 307U,
         MoeActivationProfile::A8},
        {300, Routing::Skewed, true, RecordSet::Subnormal, 48, false, -1, 309U,
         MoeActivationProfile::A8},
        {1025, Routing::Skewed, true, RecordSet::Standard, 48, false, 6, 311U,
         MoeActivationProfile::A8, true},
        {4096, Routing::Skewed, true, RecordSet::Standard, 48, true, 40, 313U,
         MoeActivationProfile::A8},
        {16384, Routing::Skewed, false, RecordSet::Standard, 48, false, -1, 315U,
         MoeActivationProfile::A8},
    };
    for (const Case& c : cases) { failures += run_case(fixture, c); }
    // The helper round's extents: one decode token, a 4-column verify lane, and twelve lanes
    // (moe_expert_partition's range), also under A8; and prefill extents, whose summed
    // contributions are BF16.
    const std::vector<SplitCase> split_cases = {
        {1, Routing::Skewed, Locality::Random, false, 6, 201U},
        {4, Routing::Skewed, Locality::Random, true, -1, 203U},
        {12, Routing::Concentrated, Locality::Random, false, 6, 205U},
        {20, Routing::Distinct, Locality::None, false, -1, 207U},
        {32, Routing::Skewed, Locality::Random, true, 6, 231U},
        {36, Routing::Skewed, Locality::Random, true, 6, 233U},
        {48, Routing::Skewed, Locality::Random, true, 40, 209U},
        {48, Routing::Distinct, Locality::All, false, -1, 211U},
        {48, Routing::Skewed, Locality::Random, true, 40, 213U, MoeActivationProfile::A8},
        {48, Routing::Distinct, Locality::All, false, -1, 215U, MoeActivationProfile::A8},
        {300, Routing::Skewed, Locality::Random, true, 6, 217U},
        {300, Routing::Skewed, Locality::All, false, -1, 219U, MoeActivationProfile::A8},
    };
    for (const SplitCase& c : split_cases) { failures += run_split_case(fixture, c); }
    return failures;
}

// Reduced cases running every token tile, codec, placement, activation profile and contribution
// store (FP32 up to 48 tokens, BF16 above, for every down plan) once, the deferral at a single
// job, at split jobs, with nothing deferred, and with more deferred work items than one wave of
// CTAs, and the expert-helper split at a verify lane, at twelve lanes and at a prefill extent, for
// compute-sanitizer.
int run_sanitizer_flash_next(const Fixture& fixture) {
    const std::vector<Case> cases = {
        {1, Routing::Skewed, true, RecordSet::Standard, 1, false, 6, 101U},
        {16, Routing::Skewed, true, RecordSet::Standard, 4, false, 0, 111U},
        {17, Routing::Concentrated, true, RecordSet::Standard, 4, false, 6, 103U},
        {48, Routing::Distinct, true, RecordSet::Standard, 4, false, 40, 113U},
        {64, Routing::Concentrated, true, RecordSet::Standard, 4, false, -1, 119U},
        {257, Routing::Skewed, true, RecordSet::Standard, 4, false, -1, 107U},
        {1025, Routing::Skewed, true, RecordSet::Standard, 4, false, -1, 109U},
        {65, Routing::Concentrated, true, RecordSet::Standard, 4, false, 6, 115U,
         MoeActivationProfile::A8},
        {300, Routing::Skewed, true, RecordSet::Standard, 4, false, -1, 117U,
         MoeActivationProfile::A8},
    };
    int failures = 0;
    for (const Case& c : cases) { failures += run_case(fixture, c); }
    const std::vector<SplitCase> split_cases = {
        {4, Routing::Skewed, Locality::Random, false, 6, 221U},
        {48, Routing::Distinct, Locality::Random, false, -1, 223U},
        {48, Routing::Distinct, Locality::Random, false, -1, 225U, MoeActivationProfile::A8},
        {64, Routing::Skewed, Locality::Random, false, -1, 227U},
    };
    for (const SplitCase& c : split_cases) { failures += run_split_case(fixture, c); }
    return failures;
}

// Qwen4 (256 experts, eight per token, H 2048, I 512, NVFP4 records only): the decode route (T <=
// 4 without a deferral) under every routing and record set, in and out of a CUDA graph,
// verification widths up to eight lanes of eight columns (T = 64), the FP32/BF16 contribution
// boundary at 48/49, the token-tile boundaries at 256/257 and 1024/1025, and the prefill sub-chunk
// and super-chunk extents, under both activation profiles. Distinct routing gives every token eight
// unused experts, so it stops at T = 32 (all 256 experts).
int run_full_qwen4(const Fixture& fixture) {
    int failures                  = invalid_argument_cases(fixture);
    const std::vector<Case> cases = {
        {1, Routing::Skewed, false, RecordSet::Standard, 48, false, -1, 411U},
        {1, Routing::Distinct, true, RecordSet::Narrow, 48, true, -1, 445U},
        {2, Routing::Concentrated, true, RecordSet::Standard, 48, false, -1, 447U},
        {3, Routing::Distinct, false, RecordSet::Subnormal, 48, true, -1, 449U},
        {4, Routing::Skewed, true, RecordSet::Standard, 48, true, -1, 451U},
        {4, Routing::Concentrated, false, RecordSet::Narrow, 48, false, -1, 453U},
        {1, Routing::Skewed, true, RecordSet::Standard, 48, true, 6, 413U},
        {8, Routing::Distinct, true, RecordSet::Standard, 48, false, -1, 415U},
        {16, Routing::Skewed, true, RecordSet::Standard, 48, true, 0, 417U},
        {17, Routing::Concentrated, true, RecordSet::Standard, 48, false, 6, 419U},
        {32, Routing::Distinct, true, RecordSet::Standard, 48, false, 32, 421U},
        {32, Routing::Skewed, true, RecordSet::Subnormal, 48, false, -1, 423U},
        {48, Routing::Skewed, true, RecordSet::Standard, 48, true, 40, 425U},
        {49, Routing::Skewed, true, RecordSet::Standard, 49, false, 6, 427U},
        {64, Routing::Skewed, true, RecordSet::Standard, 64, false, 0, 429U},
        {64, Routing::Concentrated, true, RecordSet::Narrow, 64, false, -1, 431U},
        {256, Routing::Skewed, true, RecordSet::Standard, 48, false, -1, 433U},
        {257, Routing::Skewed, true, RecordSet::Standard, 48, false, 6, 435U},
        {1024, Routing::Skewed, false, RecordSet::Standard, 48, false, -1, 437U},
        {1025, Routing::Skewed, true, RecordSet::Subnormal, 48, false, -1, 439U},
        {4096, Routing::Skewed, true, RecordSet::Standard, 48, true, -1, 441U},
        {16384, Routing::Skewed, false, RecordSet::Standard, 48, false, -1, 443U},
        {1, Routing::Skewed, true, RecordSet::Standard, 48, false, 6, 501U,
         MoeActivationProfile::A8},
        {17, Routing::Concentrated, true, RecordSet::Standard, 48, true, -1, 503U,
         MoeActivationProfile::A8},
        {32, Routing::Distinct, true, RecordSet::Standard, 48, false, 24, 505U,
         MoeActivationProfile::A8},
        {65, Routing::Concentrated, true, RecordSet::Narrow, 65, false, 6, 507U,
         MoeActivationProfile::A8},
        {300, Routing::Skewed, true, RecordSet::Subnormal, 48, false, -1, 509U,
         MoeActivationProfile::A8},
        {1025, Routing::Skewed, true, RecordSet::Standard, 48, false, 6, 511U,
         MoeActivationProfile::A8, true},
        {4096, Routing::Skewed, true, RecordSet::Standard, 48, true, 40, 513U,
         MoeActivationProfile::A8},
        {16384, Routing::Skewed, false, RecordSet::Standard, 48, false, -1, 515U,
         MoeActivationProfile::A8},
    };
    for (const Case& c : cases) { failures += run_case(fixture, c); }
    return failures;
}

// The Qwen4 counterpart of run_sanitizer_flash_next: the decode route, every token tile, both
// contribution stores, both profiles and the deferral at one job, at split jobs, with nothing
// deferred and with more deferred work items than one wave.
int run_sanitizer_qwen4(const Fixture& fixture) {
    const std::vector<Case> cases = {
        {1, Routing::Skewed, true, RecordSet::Standard, 1, false, 6, 601U},
        {4, Routing::Concentrated, true, RecordSet::Standard, 4, false, -1, 619U},
        {16, Routing::Skewed, true, RecordSet::Standard, 4, false, 0, 603U},
        {17, Routing::Concentrated, true, RecordSet::Standard, 4, false, 6, 605U},
        {32, Routing::Distinct, true, RecordSet::Standard, 4, false, 32, 607U},
        {64, Routing::Concentrated, true, RecordSet::Standard, 4, false, -1, 609U},
        {257, Routing::Skewed, true, RecordSet::Standard, 4, false, -1, 611U},
        {1025, Routing::Skewed, true, RecordSet::Standard, 4, false, -1, 613U},
        {65, Routing::Concentrated, true, RecordSet::Standard, 4, false, 6, 615U,
         MoeActivationProfile::A8},
        {300, Routing::Skewed, true, RecordSet::Standard, 4, false, -1, 617U,
         MoeActivationProfile::A8},
    };
    int failures = 0;
    for (const Case& c : cases) { failures += run_case(fixture, c); }
    return failures;
}

// Mistral 5 Nano (MXFP4G32 records, clamped ReLU², no shared expert): the C = 16 tile through
// T = 256 (decode at one to four tokens, verification extents of up to 48 columns, the
// FP32/BF16 contribution boundary at 48/49), the 32- and 64-token tiles past 256 and 1024, the
// prefill sub-chunk and super-chunk extents, every scale mode, residency mix, deferral and graph
// replay, under both activation profiles. Distinct routing gives every token ten experts no other
// token uses, so it stops at T = 48 (480 of the 512).
int run_full_nano(const Fixture& fixture) {
    int failures                  = nano_invalid_argument_cases(fixture);
    const std::vector<Case> cases = {
        {1, Routing::Skewed, false, RecordSet::Standard, 48, false, -1, 711U},
        {1, Routing::Distinct, true, RecordSet::Narrow, 48, true, -1, 713U},
        {2, Routing::Concentrated, true, RecordSet::Standard, 48, false, -1, 715U},
        {3, Routing::Distinct, false, RecordSet::Subnormal, 48, true, -1, 717U},
        {4, Routing::Skewed, true, RecordSet::Standard, 48, true, 6, 719U},
        {8, Routing::Distinct, true, RecordSet::Standard, 48, false, -1, 721U},
        {16, Routing::Skewed, true, RecordSet::Standard, 48, true, 0, 723U},
        {17, Routing::Concentrated, true, RecordSet::Standard, 48, false, 6, 725U},
        {32, Routing::Skewed, true, RecordSet::Subnormal, 48, false, -1, 727U},
        {48, Routing::Distinct, true, RecordSet::Standard, 48, true, 40, 729U},
        {49, Routing::Skewed, true, RecordSet::Standard, 49, false, 6, 731U},
        {64, Routing::Concentrated, true, RecordSet::Narrow, 64, false, -1, 733U},
        {64, Routing::Skewed, true, RecordSet::Standard, 64, false, 40, 745U},
        {256, Routing::Skewed, true, RecordSet::Standard, 48, false, -1, 735U},
        {257, Routing::Skewed, true, RecordSet::Standard, 48, false, 6, 737U},
        {1025, Routing::Skewed, true, RecordSet::Subnormal, 48, false, -1, 739U},
        {4096, Routing::Skewed, true, RecordSet::Standard, 48, true, -1, 741U},
        {16384, Routing::Skewed, false, RecordSet::Standard, 48, false, -1, 743U},
        {1, Routing::Skewed, true, RecordSet::Standard, 48, false, 6, 801U,
         MoeActivationProfile::A8},
        {17, Routing::Concentrated, true, RecordSet::Standard, 48, true, -1, 803U,
         MoeActivationProfile::A8},
        {65, Routing::Concentrated, true, RecordSet::Narrow, 65, false, 6, 805U,
         MoeActivationProfile::A8},
        {300, Routing::Skewed, true, RecordSet::Subnormal, 48, false, -1, 807U,
         MoeActivationProfile::A8},
        {4096, Routing::Skewed, true, RecordSet::Standard, 48, true, 40, 809U,
         MoeActivationProfile::A8, true},
    };
    for (const Case& c : cases) { failures += run_case(fixture, c); }
    // The expert-helper split: decode and verification extents on both sides of the 48/49
    // contribution boundary, a prefill extent, and calls with no local expert (no job at all).
    const std::vector<SplitCase> split_cases = {
        {1, Routing::Skewed, Locality::Random, true, 6, 751U},
        {1, Routing::Skewed, Locality::None, false, 0, 753U},
        {3, Routing::Distinct, Locality::All, false, -1, 755U},
        {12, Routing::Concentrated, Locality::Random, false, 6, 757U},
        {48, Routing::Distinct, Locality::Random, true, 40, 759U},
        {48, Routing::Skewed, Locality::None, false, -1, 761U},
        {49, Routing::Skewed, Locality::Random, false, -1, 763U},
        {300, Routing::Skewed, Locality::Random, false, 6, 765U},
        {300, Routing::Skewed, Locality::All, false, -1, 767U},
        {64, Routing::Concentrated, Locality::None, false, -1, 769U},
    };
    for (const SplitCase& c : split_cases) { failures += run_split_case(fixture, c); }
    return failures;
}

// Every Nano matmul plan (both C = 16 plans and the 32- and 64-token tiles), both contribution
// stores, both profiles and a deferral.
int run_sanitizer_nano(const Fixture& fixture) {
    const std::vector<Case> cases = {
        {1, Routing::Skewed, true, RecordSet::Standard, 1, false, 6, 901U},
        {17, Routing::Concentrated, true, RecordSet::Standard, 4, false, 6, 903U},
        {64, Routing::Concentrated, true, RecordSet::Standard, 4, false, -1, 905U},
        {257, Routing::Skewed, true, RecordSet::Standard, 4, false, -1, 907U},
        {1025, Routing::Skewed, true, RecordSet::Standard, 4, false, -1, 909U},
        {65, Routing::Concentrated, true, RecordSet::Standard, 4, false, 6, 911U,
         MoeActivationProfile::A8},
    };
    int failures = 0;
    for (const Case& c : cases) { failures += run_case(fixture, c); }
    for (const SplitCase& c : {SplitCase{4, Routing::Skewed, Locality::Random, false, 6, 921U},
                               SplitCase{12, Routing::Skewed, Locality::None, false, -1, 923U}}) {
        failures += run_split_case(fixture, c);
    }
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (require_cuda() != 0) { return 1; }
    try {
        int failures         = 0;
        const bool sanitizer = sanitizer_scope(argc, argv);
        {
            const auto fixture = make_fixture(ops::kFlashNextMoe, failures);
            failures +=
                sanitizer ? run_sanitizer_flash_next(*fixture) : run_full_flash_next(*fixture);
        }
        {
            const auto fixture = make_fixture(ops::kQwen4Moe, failures);
            failures += sanitizer ? run_sanitizer_qwen4(*fixture) : run_full_qwen4(*fixture);
        }
        {
            const auto fixture = make_fixture(ops::kNanoMoe, failures);
            failures += sanitizer ? run_sanitizer_nano(*fixture) : run_full_nano(*fixture);
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " moe_experts\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "moe_experts: " << error.what() << '\n';
        return 1;
    }
}
