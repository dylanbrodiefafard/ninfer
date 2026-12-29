// moe_helper_experts Op test on the R9700 (gfx1201) at the Mistral 5 Nano geometry: routed experts
// of up 4096 x 768 and down 768 x 4096 in MXFP4G32 with a clamped ReLU², at persistent-route
// extents (max_tokens <= 48) and grouped-route extents up to the Op's capacity.
//
// Evidence, sharpest first:
//   device primitives  the shared decode over all 16 codes and every legal scale byte, bit for bit,
//                      and the clamped ReLU² with the hardware exp2 and reciprocal, on the card.
//   probe experts      records whose down (or up) matrix selects single elements, so each output
//                      row exposes one up row (or one down row over known inputs) and is checked
//                      element by element; the same check must reject a record with one wrong scale
//                      byte or two exchanged chunks.
//   random experts     the independent FP64 oracle of the routed sum, from the represented BF16 x,
//                      the exactly decoded weights and the FP32 matrix scales and route weights.
#include "core/hip_device.h"
#include "ninfer/ops/moe_helper_experts.h"
#include "ops/moe_expert_record_reference.h"
#include "ops/op_check.h"
#include "ops/r9700/hip_test_support.h"
#include "ops/r9700/moe_mxfp4_decode.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test::moe_record;
using namespace ninfer::test::r9700;

namespace {

constexpr const ops::MoeGeometry& kGeometry = ops::kNanoMoe;
constexpr std::size_t kHidden               = kGeometry.hidden;
constexpr std::size_t kInter                = kGeometry.intermediate;
constexpr int kExperts                      = kGeometry.experts;
constexpr int kRoutes                       = kGeometry.top_k;
constexpr std::size_t kChunkBytes           = ops::kMoeMxfp4ChunkBytes;
constexpr int kSkip                         = 77;
constexpr int kPrefillCapacity              = 4096;
constexpr std::uint32_t kPoison             = 0xFFFFFFFFU;

// Criterion of the random experts, against the FP64 oracle. The activation result enters the down
// projection rounded to BF16: a relative RMS error of about 1.5e-3, which passes through the down
// matrix with the gain of the values themselves. Above 48 tokens each contribution is stored as
// BF16 too, an independent error of the same size: 2.1e-3 in quadrature. FP32 sums, scales and the
// clamped ReLU² (below 6e-6) add nothing visible. The relative L2 bound is 3e-3. A single element's
// error is Gaussian-like with an RMS near 2.1e-3 rms(y), about 5e-4 max|y|; the gross cap of 4e-3
// max|y| leaves eight deviations. Every token's own relative L2 stays below 1.5 times the bound.
constexpr test::ReductionCriterion kCriterion{3.0e-3, 0.0, 4.0e-3};
constexpr double kRowFactor = 1.5;

// --- Device primitives ---------------------------------------------------------------------------

constexpr std::uint32_t kScaleBytes = 256;

// Thread (scale byte s, first code f) = (i / 16, i % 16) decodes the run whose nibble n holds code
// (f + n) % 16 through s's table into four BF16 pairs.
__global__ void decode_kernel(std::uint32_t* pairs) {
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    std::uint32_t word        = 0;
    for (std::uint32_t n = 0; n < 8; ++n) { word |= ((index % 16 + n) % 16) << (4 * n); }
    ops::detail::decode_mxfp4_run(word, ops::detail::scaled_e2m1_table(index / 16),
                                  pairs + 4 * index);
}

__global__ void activation_kernel(const float* h, float* y, std::uint32_t count) {
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        y[index] = ops::detail::clamped_relu2(
            h[index], [](float v) { return __builtin_amdgcn_exp2f(v); },
            [](float v) { return __builtin_amdgcn_rcpf(v); });
    }
}

int device_primitives() {
    int failures = 0;
    DeviceArray<std::uint32_t> pairs(std::size_t{kScaleBytes} * 16 * 4);
    decode_kernel<<<kScaleBytes * 16 / 256, 256>>>(pairs.data());
    hip_check(hipGetLastError(), "decode kernel");
    hip_check(hipDeviceSynchronize(), "decode kernel");
    const std::vector<std::uint32_t> got          = pairs.download();
    constexpr std::array<std::uint32_t, 8> kOrder = {0, 2, 4, 6, 1, 3, 5, 7};
    for (std::uint32_t s = ops::detail::kMxfp4MinScale; s <= ops::detail::kMxfp4MaxScale; ++s) {
        for (std::uint32_t first = 0; first < 16; ++first) {
            for (std::uint32_t i = 0; i < 8; ++i) {
                const std::uint32_t code = (first + kOrder[i]) % 16;
                const std::uint32_t bits =
                    (got[4 * (16 * s + first) + i / 2] >> (16 * (i % 2))) & 0xFFFFU;
                const double expected = e2m1_value(static_cast<std::uint8_t>(code)) *
                                        ue8m0_value(static_cast<std::uint8_t>(s));
                if (static_cast<double>(bf16_value(static_cast<std::uint16_t>(bits))) != expected ||
                    (bits >> 15) != (code >> 3)) {
                    std::cerr << "decode: code " << code << " scale byte " << s << " gave 0x"
                              << std::hex << bits << std::dec << '\n';
                    return failures + 1;
                }
            }
        }
    }

    std::vector<float> h;
    for (int step = -60 * 1024; step <= 60 * 1024; ++step) {
        const auto value = static_cast<float>(std::exp2(step / 1024.0));
        h.push_back(value);
        h.push_back(-value);
    }
    DeviceArray<float> h_device(h.size());
    DeviceArray<float> y_device(h.size());
    h_device.upload(h);
    activation_kernel<<<static_cast<unsigned>((h.size() + 255) / 256), 256>>>(
        h_device.data(), y_device.data(), static_cast<std::uint32_t>(h.size()));
    hip_check(hipGetLastError(), "activation kernel");
    hip_check(hipDeviceSynchronize(), "activation kernel");
    const std::vector<float> y = y_device.download();
    double worst               = 0.0;
    for (std::size_t i = 0; i < h.size(); ++i) {
        const double clamped  = 16.0 * std::tanh(static_cast<double>(h[i]) / 16.0);
        const double expected = h[i] > 0.0F ? clamped * clamped : 0.0;
        const double error    = expected == 0.0 ? std::fabs(static_cast<double>(y[i]))
                                                : std::fabs(y[i] - expected) / expected;
        worst                 = std::isfinite(error) ? std::max(worst, error) : 1.0;
    }
    constexpr double kActivationBound = 6.0e-6;
    std::printf("device primitives: decode exact, clamped ReLU² worst relative error %.3e "
                "(limit %.1e)\n",
                worst, kActivationBound);
    if (worst > kActivationBound) {
        std::cerr << "clamped ReLU² exceeds its error bound\n";
        ++failures;
    }
    return failures;
}

// --- Fixture -------------------------------------------------------------------------------------

// Records of the store. Random ones by scale mode: Narrow (every block visible in every sum), Wide
// (2^-15 .. 2^15) and Low (the checkpoint's lowest binades, 2^-63 .. 2^-56). Up probes p < 6: a
// random Narrow up matrix, and a down matrix whose row n is 1 at intermediate row
// (768 p + n) % 4096 and 0 elsewhere. The down probe: up row i is 1 at input i % 768 and 0
// elsewhere, and the down matrix is random Narrow.
constexpr int kRandomPerMode  = 4;
constexpr int kNarrowRecord   = 0;
constexpr int kWideRecord     = kNarrowRecord + kRandomPerMode;
constexpr int kLowRecord      = kWideRecord + kRandomPerMode;
constexpr int kUpProbe        = kLowRecord + kRandomPerMode;
constexpr int kUpProbes       = 6;
constexpr int kDownProbe      = kUpProbe + kUpProbes;
constexpr int kRecords        = kDownProbe + 1;
constexpr std::uint8_t kOne   = 2;   // E2M1 code of 1
constexpr std::uint8_t kUnity = 127; // UE8M0 scale byte of 1
static_assert(kUpProbes * kHidden >= kInter);

struct Fixture {
    std::vector<Expert> experts;
    std::vector<double> up_rms;
    std::vector<double> down_rms;
    std::size_t record_bytes = 0;
};

Expert make_record(int record, bool& round_trip) {
    constexpr std::array<std::uint32_t, 3> kNoBooks{};
    const ScaleMode mode = record >= kWideRecord && record < kLowRecord ? ScaleMode::Wide
                           : record >= kLowRecord && record < kUpProbe  ? ScaleMode::Subnormal
                                                                        : ScaleMode::Narrow;
    Canonical canonical  = make_canonical(ops::MoeExpertCodec::Mxfp4G32, mode,
                                          3000U + static_cast<std::uint32_t>(record), kGeometry);
    if (record >= kUpProbe) {
        const std::size_t matrix = record == kDownProbe ? 1 : 2;
        std::ranges::fill(canonical.codes[matrix], std::uint8_t{0});
        std::ranges::fill(canonical.scales[matrix], kUnity);
        if (record == kDownProbe) {
            for (std::size_t i = 0; i < kInter; ++i) {
                canonical.codes[1][i * kHidden + i % kHidden] = kOne;
            }
        } else {
            const auto probe = static_cast<std::size_t>(record - kUpProbe);
            for (std::size_t n = 0; n < kHidden; ++n) {
                canonical.codes[2][n * kInter + (kHidden * probe + n) % kInter] = kOne;
            }
        }
    }
    return pack_expert(canonical, kNoBooks, round_trip);
}

double rms(const std::vector<float>& values) {
    double sum = 0.0;
    for (const float v : values) { sum += static_cast<double>(v) * v; }
    return std::sqrt(sum / static_cast<double>(values.size()));
}

std::unique_ptr<Fixture> make_fixture(bool& round_trip) {
    auto fixture = std::make_unique<Fixture>();
    for (int record = 0; record < kRecords; ++record) {
        fixture->experts.push_back(make_record(record, round_trip));
        fixture->up_rms.push_back(rms(fixture->experts.back().values[1]));
        fixture->down_rms.push_back(rms(fixture->experts.back().values[2]));
    }
    fixture->record_bytes = fixture->experts.front().record.size();
    return fixture;
}

// One layer's bank: the record each helper-owned expert id reads (-1: not owned) and its matrix
// scales.
struct BankState {
    std::vector<int> record;
    std::vector<float> matrix_scales;
};

// Every id not divisible by 3 is owned and reads one of the kRandomPerMode records from `first`.
// The matrix scales bring h to an RMS of about `h_rms` for x uniform in [-2, 2) and each
// contribution near 1; 0.5 .. 1.5 times that, differently per expert and matrix.
BankState make_bank(const Fixture& fixture, int first, double h_rms, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> spread(0.5, 1.5);
    BankState bank{std::vector<int>(kExperts, -1),
                   std::vector<float>(static_cast<std::size_t>(kExperts) * 3, 0.0F)};
    for (std::size_t id = 0; id < bank.record.size(); ++id) {
        if (id % 3 == 0) { continue; }
        const auto record      = static_cast<std::size_t>(first) + (id * 7 + 3) % kRandomPerMode;
        bank.record[id]        = static_cast<int>(record);
        const double x_rms     = 2.0 / std::sqrt(3.0);
        const double up_gain   = fixture.up_rms[record] * std::sqrt(kHidden) * x_rms;
        const double act_rms   = std::min(h_rms * h_rms, 256.0);
        const double down_gain = fixture.down_rms[record] * std::sqrt(kInter) * act_rms;
        // Element 3 e has no meaning without a gate: a NaN must not reach any output.
        bank.matrix_scales[3 * id]     = std::bit_cast<float>(kPoison);
        bank.matrix_scales[3 * id + 1] = static_cast<float>(h_rms / up_gain * spread(rng));
        bank.matrix_scales[3 * id + 2] = static_cast<float>(1.0 / down_gain * spread(rng));
    }
    return bank;
}

// The probes' bank: expert id p reads record kUpProbe + p, all matrix scales 1.
BankState probe_bank() {
    BankState bank{std::vector<int>(kExperts, -1),
                   std::vector<float>(static_cast<std::size_t>(kExperts) * 3, 1.0F)};
    for (int p = 0; p <= kUpProbes; ++p) {
        bank.record[static_cast<std::size_t>(p)] = kUpProbe + p;
    }
    return bank;
}

struct Inputs {
    int tokens;
    int max_tokens;
    std::vector<float> x;              // [max_tokens][768], BF16-representable
    std::vector<std::int32_t> experts; // [max_tokens][10]
    std::vector<float> weights;
};

Inputs empty_inputs(int tokens, int max_tokens) {
    const auto rows = static_cast<std::size_t>(max_tokens);
    return Inputs{tokens, max_tokens, std::vector<float>(rows * kHidden),
                  std::vector<std::int32_t>(rows * kRoutes, ops::kMoeHelperInactiveExpert),
                  // The weight of an inactive entry must not be read into any sum.
                  std::vector<float>(rows * kRoutes, std::bit_cast<float>(kPoison))};
}

// Skewed: each token's ten experts are the top ten of biased random scores, so popular experts
// repeat across tokens. Concentrated: every token routes the same ten experts, in its own order.
// Special: skewed, plus tokens without a helper route (first and last), one of helper routes only,
// one naming an expert twice, one naming an expert seven times and ids at and above 512. Repeated:
// skewed, with token 0 naming one expert seven times, which at max_tokens 2 makes a job longer than
// the kernel's widest v_dot2 block.
enum class Routing : std::uint8_t { Skewed, Concentrated, Special, Repeated };

Inputs make_inputs(const BankState& bank, int tokens, int max_tokens, Routing routing,
                   std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<float> value(-2.0F, 2.0F);
    std::uniform_real_distribution<float> weight(0.05F, 0.6F);
    Inputs inputs = empty_inputs(tokens, max_tokens);
    for (auto& v : inputs.x) { v = bf16_round(value(rng)); }
    std::vector<double> bias(kExperts);
    for (auto& b : bias) { b = 2.0 * normal(rng); }
    const auto top = [&] {
        std::vector<double> score(kExperts);
        for (std::size_t e = 0; e < score.size(); ++e) { score[e] = bias[e] + 1.5 * normal(rng); }
        std::vector<int> order(kExperts);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + kRoutes, order.end(), [&](int a, int b) {
            return score[static_cast<std::size_t>(a)] > score[static_cast<std::size_t>(b)];
        });
        order.resize(kRoutes);
        return order;
    };
    const auto route = [&](int t, const std::vector<int>& ids) {
        for (std::size_t j = 0; j < ids.size(); ++j) {
            const bool owned = ids[j] >= 0 && bank.record[static_cast<std::size_t>(ids[j])] >= 0;
            if (!owned) { continue; }
            const std::size_t entry = static_cast<std::size_t>(t) * kRoutes + j;
            inputs.experts[entry]   = ids[j];
            inputs.weights[entry]   = weight(rng);
        }
    };
    const std::vector<int> common = top();
    for (int t = 0; t < tokens; ++t) {
        std::vector<int> ids = routing == Routing::Concentrated ? common : top();
        if (routing == Routing::Concentrated) { std::ranges::shuffle(ids, rng); }
        if (routing == Routing::Special) {
            if (t == 0 || t == tokens - 1) { ids = {0, 3, 6, 9, 12, 15, 18, 21, 24, 27}; }
            if (t == 1) { ids = {1, 2, 4, 5, 7, 8, 10, 11, 13, 14}; }
            if (t == 2) { ids = {17, 17, -1, 50, 61, -1, 70, 88, 97, 101}; }
            if (t == 3) { ids = {41, 41, 41, 50, 41, 41, 61, 41, 41, 70}; }
        }
        if (routing == Routing::Repeated && t == 0) {
            ids = {41, 41, 41, 50, 41, 41, 61, 41, 41, 70};
        }
        route(t, ids);
        if (routing == Routing::Special && t == 4) {
            inputs.experts[4 * kRoutes + 4] = kExperts;
            inputs.experts[4 * kRoutes + 7] = 0x7FFFFFFF;
        }
    }
    return inputs;
}

bool active(std::int32_t expert) { return expert >= 0 && expert < kExperts; }

bool has_route(const Inputs& inputs, int t) {
    const auto begin = inputs.experts.begin() + static_cast<std::ptrdiff_t>(t) * kRoutes;
    return std::any_of(begin, begin + kRoutes, active);
}

double clamped_relu2_oracle(double h) {
    const double clamped = std::max(0.0, 16.0 * std::tanh(h / 16.0));
    return clamped * clamped;
}

// FP64 oracle of one token: sum over its active entries of w D (act(s_u U x)) s_d.
std::vector<double> oracle_token(const Fixture& fixture, const BankState& bank,
                                 const Inputs& inputs, int t) {
    const float* x = inputs.x.data() + static_cast<std::size_t>(t) * kHidden;
    std::vector<double> y(kHidden, 0.0);
    std::vector<double> inner(kInter);
    for (int j = 0; j < kRoutes; ++j) {
        const std::size_t entry =
            static_cast<std::size_t>(t) * kRoutes + static_cast<std::size_t>(j);
        if (!active(inputs.experts[entry])) { continue; }
        const auto id        = static_cast<std::size_t>(inputs.experts[entry]);
        const Expert& expert = fixture.experts[static_cast<std::size_t>(bank.record[id])];
        for (std::size_t i = 0; i < kInter; ++i) {
            const float* row = expert.values[1].data() + i * kHidden;
            double sum       = 0.0;
            for (std::size_t k = 0; k < kHidden; ++k) { sum += static_cast<double>(row[k]) * x[k]; }
            inner[i] = clamped_relu2_oracle(sum * bank.matrix_scales[3 * id + 1]);
        }
        const double scale = static_cast<double>(bank.matrix_scales[3 * id + 2]) *
                             static_cast<double>(inputs.weights[entry]);
        for (std::size_t n = 0; n < kHidden; ++n) {
            const float* row = expert.values[2].data() + n * kInter;
            double sum       = 0.0;
            for (std::size_t i = 0; i < kInter; ++i) {
                sum += static_cast<double>(row[i]) * inner[i];
            }
            y[n] += scale * sum;
        }
    }
    return y;
}

// --- Calls ---------------------------------------------------------------------------------------

enum class YMemory : std::uint8_t { Device, MappedHost };

// Device bank, inputs and output of one Op invocation; y is FP32 [max_tokens][768].
class Run {
public:
    Run(const Fixture& fixture, const DeviceArray<std::uint8_t>& store, const BankState& bank,
        const Inputs& inputs, YMemory y_memory = YMemory::Device)
        : max_tokens_(inputs.max_tokens), tokens_(1), x_(inputs.x.size()),
          experts_(inputs.experts.size()), weights_(inputs.weights.size()), table_(kExperts),
          scales_(bank.matrix_scales.size()),
          y_(y_memory == YMemory::Device ? inputs.x.size() : 1) {
        if (y_memory == YMemory::MappedHost) {
            mapped_y_ = std::make_unique<MappedHostArray<std::uint32_t>>(inputs.x.size());
        }
        std::vector<std::uint16_t> bits(inputs.x.size());
        std::ranges::transform(inputs.x, bits.begin(), bf16_bits);
        x_.upload(bits);
        experts_.upload(inputs.experts);
        weights_.upload(inputs.weights);
        scales_.upload(bank.matrix_scales);
        tokens_.upload(&inputs.tokens, 1);
        std::vector<std::uint64_t> entries(kExperts, 0);
        for (std::size_t id = 0; id < entries.size(); ++id) {
            if (bank.record[id] < 0) { continue; }
            entries[id] = reinterpret_cast<std::uintptr_t>(
                store.data() + static_cast<std::size_t>(bank.record[id]) * fixture.record_bytes);
        }
        table_.upload(entries);
    }

    [[nodiscard]] ops::MoeHelperExpertsArgs args() const {
        ops::MoeHelperExpertsArgs args;
        args.tokens             = tokens_.data();
        args.max_tokens         = max_tokens_;
        args.x                  = x_.data();
        args.routes             = {.experts = experts_.data(), .weights = weights_.data()};
        args.bank.expert_table  = table_.data();
        args.bank.matrix_scales = scales_.data();
        args.y                  = mapped_y_ ? mapped_y_->data() : y_.data();
        args.output_dtype       = ops::MoeHelperOutputDtype::Fp32;
        return args;
    }

    void poison() {
        if (mapped_y_) {
            mapped_y_->fill_bytes(0xFF);
        } else {
            y_.fill_bytes(0xFF);
        }
        hip_check(hipDeviceSynchronize(), "poison y");
    }

    [[nodiscard]] std::vector<std::uint32_t> output() const {
        return mapped_y_ ? mapped_y_->download() : y_.download();
    }

    std::vector<std::uint32_t> invoke(ops::MoeHelperExpertsWorkspace& workspace) {
        poison();
        ops::moe_helper_experts(args(), workspace, nullptr);
        hip_check(hipDeviceSynchronize(), "moe_helper_experts");
        return output();
    }

private:
    int max_tokens_;
    DeviceArray<std::int32_t> tokens_;
    DeviceArray<std::uint16_t> x_;
    DeviceArray<std::int32_t> experts_;
    DeviceArray<float> weights_;
    DeviceArray<std::uint64_t> table_;
    DeviceArray<float> scales_;
    DeviceArray<std::uint32_t> y_;
    std::unique_ptr<MappedHostArray<std::uint32_t>> mapped_y_;
};

// --- Probes --------------------------------------------------------------------------------------

// Tokens per expert that reach every path: v_dot2 with one and two tokens, WMMA with a partial, a
// full and a second block, and the grouped route with one and several m-blocks and jobs.
constexpr std::array<int, 8> kProbeTokens = {1, 2, 3, 16, 17, 48, 49, 300};

enum class Probe : std::uint8_t { Up, Down };

// Every token routes the plane's probe experts with weight 1.
Inputs probe_inputs(Probe probe, int tokens) {
    std::mt19937 rng(71U);
    std::uniform_real_distribution<float> value(-0.0625F, 0.0625F);
    std::uniform_real_distribution<float> positive(0.5F, 8.0F);
    Inputs inputs = empty_inputs(tokens, tokens);
    // Up: h of RMS about 4 and either sign. Down: the up matrix copies x, positive so that every
    // intermediate row is nonzero and distinct inputs stay distinct.
    for (auto& v : inputs.x) { v = bf16_round(probe == Probe::Up ? value(rng) : positive(rng)); }
    for (std::size_t t = 0; t < static_cast<std::size_t>(tokens); ++t) {
        const int first = probe == Probe::Up ? 0 : kUpProbes;
        const int count = probe == Probe::Up ? kUpProbes : 1;
        for (int p = 0; p < count; ++p) {
            const std::size_t entry =
                t * kRoutes + static_cast<std::size_t>(p + (probe == Probe::Up));
            inputs.experts[entry] = first + p;
            inputs.weights[entry] = 1.0F;
        }
    }
    return inputs;
}

// The number of elements of y outside their bound; one rounding to BF16 changes a value by at most
// u = 2^-8 of it. Up: y[n] sums the BF16 activations of up rows (768 p + n) % 4096, none negative:
// 1.02 u of the reference, twice that on the grouped route, which also stores each contribution as
// BF16, plus 1e-4 for h's FP32 rounding where act is steep relative to its value. Down:
// y[n] = sum_i D[n,i] g_i with g_i = BF16(act(x[i % 768])). About one g per token rounds the other
// way than the oracle's, because act differs in its last FP32 bits; that moves five or six of the
// 4096 terms by 2 u of themselves, at most about 2.4e-5 of the row's absolute sum. The bound is
// 1e-4 of that sum, plus u of the reference on the grouped route.
std::int64_t probe_violations(Probe probe, const Fixture& fixture, const Inputs& inputs,
                              const std::vector<std::uint32_t>& bits) {
    std::int64_t violations = 0;
    const bool grouped      = inputs.max_tokens > ops::kMoeHelperPersistentMaxTokens;
    // Later tokens repeat the same paths; the first and last 40 cover every m-block kind.
    for (int t = 0; t < inputs.tokens; ++t) {
        if (t >= 40 && t < inputs.tokens - 40) { continue; }
        const float* x = inputs.x.data() + static_cast<std::size_t>(t) * kHidden;
        std::vector<double> reference(kHidden, 0.0);
        std::vector<double> bound(kHidden, 0.0);
        if (probe == Probe::Up) {
            for (std::size_t row = 0; row < kUpProbes * kHidden; ++row) {
                const std::size_t p = row / kHidden;
                const std::size_t i = row % kInter;
                const float* up =
                    fixture.experts[static_cast<std::size_t>(kUpProbe) + p].values[1].data() +
                    i * kHidden;
                double h = 0.0;
                for (std::size_t k = 0; k < kHidden; ++k) {
                    h += static_cast<double>(up[k]) * x[k];
                }
                reference[row % kHidden] += clamped_relu2_oracle(h);
            }
            const double roundings = grouped ? 2.04 : 1.02;
            for (std::size_t n = 0; n < kHidden; ++n) {
                bound[n] = roundings * 0x1p-8 * reference[n] + 1.0e-4;
            }
        } else {
            std::vector<double> inner(kInter);
            for (std::size_t i = 0; i < kInter; ++i) {
                inner[i] = bf16_round(static_cast<float>(clamped_relu2_oracle(x[i % kHidden])));
            }
            const auto& down = fixture.experts[static_cast<std::size_t>(kDownProbe)].values[2];
            for (std::size_t n = 0; n < kHidden; ++n) {
                double absolute = 0.0;
                for (std::size_t i = 0; i < kInter; ++i) {
                    const double term = down[n * kInter + i] * inner[i];
                    reference[n] += term;
                    absolute += std::fabs(term);
                }
                bound[n] = 1.0e-4 * absolute + (grouped ? 0x1p-8 * std::fabs(reference[n]) : 0.0);
            }
        }
        for (std::size_t n = 0; n < kHidden; ++n) {
            const double got = bits_float(bits[static_cast<std::size_t>(t) * kHidden + n]);
            if (!(std::fabs(got - reference[n]) <= bound[n])) { ++violations; }
        }
    }
    return violations;
}

// The plane-relative byte of the scale of matrix row `row`, K group `group` (32 K).
std::size_t scale_byte(std::size_t row, std::size_t group, std::size_t k_chunks) {
    const std::size_t lane = 4 * (row % 8) + group % 4;
    return (row / 32 * k_chunks + group / 4) * kChunkBytes + 4 * lane + row % 32 / 8;
}

// A scale byte whose doubling the probe's token 0 must show: the K group with the largest partial
// sum of a row that token exposes, for up a row of probe record kUpProbe + 2 whose h is about 4.
std::size_t visible_scale_byte(Probe probe, const Fixture& fixture) {
    const Inputs inputs = probe_inputs(probe, 1);
    const bool up       = probe == Probe::Up;
    const auto& values  = fixture.experts[static_cast<std::size_t>(up ? kUpProbe + 2 : kDownProbe)]
                              .values[up ? 1 : 2];
    const std::size_t width = up ? kHidden : kInter;
    std::size_t row         = up ? 2 * kHidden : 45;
    std::vector<double> partial(width / 32);
    for (;; ++row) {
        std::ranges::fill(partial, 0.0);
        for (std::size_t k = 0; k < width; ++k) {
            const double x = up ? inputs.x[k] : clamped_relu2_oracle(inputs.x[k % kHidden]);
            partial[k / 32] += values[row * width + k] * x;
        }
        const double h = std::accumulate(partial.begin(), partial.end(), 0.0);
        if (!up || (h > 3.0 && h < 6.0)) { break; }
    }
    const auto largest = std::ranges::max_element(
        partial, [](double a, double b) { return std::fabs(a) < std::fabs(b); });
    return scale_byte(row, static_cast<std::size_t>(largest - partial.begin()), width / 128);
}

int probes(const Fixture& fixture, DeviceArray<std::uint8_t>& store,
           ops::MoeHelperExpertsWorkspace& workspace) {
    const BankState bank  = probe_bank();
    int failures          = 0;
    const auto violations = [&](Probe probe, int tokens) {
        const Inputs inputs = probe_inputs(probe, tokens);
        Run run(fixture, store, bank, inputs);
        return probe_violations(probe, fixture, inputs, run.invoke(workspace));
    };
    // Uploads the plane's probe record with `mutate` applied, and restores it.
    const auto mutated = [&](Probe probe, const char* what, const auto& mutate) {
        const int record              = probe == Probe::Up ? kUpProbe + 2 : kDownProbe;
        const auto& original          = fixture.experts[static_cast<std::size_t>(record)].record;
        std::vector<std::uint8_t> bad = original;
        mutate(bad.data() +
               (probe == Probe::Up
                    ? 0
                    : static_cast<std::size_t>(kGeometry.gate_up_chunks()) * kChunkBytes));
        const std::size_t offset = static_cast<std::size_t>(record) * fixture.record_bytes;
        store.upload(bad.data(), bad.size(), offset);
        for (const int tokens : kProbeTokens) {
            if (violations(probe, tokens) == 0) {
                std::cerr << (probe == Probe::Up ? "up" : "down") << " probe T" << tokens << ": "
                          << what << " was not detected\n";
                ++failures;
            }
        }
        store.upload(original.data(), original.size(), offset);
    };
    for (const Probe probe : {Probe::Up, Probe::Down}) {
        const char* name = probe == Probe::Up ? "up" : "down";
        for (const int tokens : kProbeTokens) {
            const std::int64_t count = violations(probe, tokens);
            std::printf("%s probe T%d: %lld elements outside their bound %s\n", name, tokens,
                        static_cast<long long>(count), count == 0 ? "ok" : "FAIL");
            failures += count == 0 ? 0 : 1;
        }
        const std::size_t byte = visible_scale_byte(probe, fixture);
        mutated(probe, "one wrong scale byte", [&](std::uint8_t* plane) { ++plane[byte]; });
        // The first chunks of two neighbouring row tiles exchanged; up probe record kUpProbe + 2
        // exposes up tiles 48 to 71.
        const auto stride = static_cast<std::ptrdiff_t>(
            (probe == Probe::Up ? kGeometry.gate_up_k_chunks() : kGeometry.down_k_chunks()) *
            static_cast<std::int64_t>(kChunkBytes));
        mutated(probe, "two exchanged row tiles", [&](std::uint8_t* plane) {
            std::uint8_t* tile = plane + (probe == Probe::Up ? 48 : 0) * stride;
            std::swap_ranges(tile, tile + kChunkBytes, tile + stride);
        });
    }
    return failures;
}

// --- Random experts ------------------------------------------------------------------------------

// The FP64 oracle costs 6.3M multiply-adds per route entry: at most this many tokens of a case,
// evenly spaced, are compared.
constexpr std::size_t kOracleTokens = 192;

int verify(const std::string& label, const Fixture& fixture, const BankState& bank,
           const Inputs& inputs, const std::vector<std::uint32_t>& bits) {
    int failures = 0;
    std::vector<int> routed;
    for (int t = 0; t < inputs.max_tokens; ++t) {
        const auto row   = bits.begin() + static_cast<std::ptrdiff_t>(t) * kHidden;
        const bool exact = t >= inputs.tokens || !has_route(inputs, t);
        if (!exact) {
            routed.push_back(t);
            continue;
        }
        const std::uint32_t expected = t >= inputs.tokens ? kPoison : 0U;
        if (std::any_of(row, row + kHidden, [&](std::uint32_t v) { return v != expected; })) {
            std::cerr << label << ": row " << t
                      << (t >= inputs.tokens ? " past N was written\n"
                                             : " without a route is not +0\n");
            ++failures;
        }
    }
    if (routed.empty()) {
        std::printf("%-40s no routed token %s\n", label.c_str(), failures == 0 ? "ok" : "FAIL");
        return failures;
    }
    std::vector<int> sampled;
    const std::size_t count = std::min(routed.size(), kOracleTokens);
    for (std::size_t i = 0; i < count; ++i) {
        sampled.push_back(routed[i * routed.size() / count]);
    }
    std::vector<double> reference(sampled.size() * kHidden);
    std::vector<double> got(reference.size());
    {
        constexpr std::size_t kThreads = 8;
        std::vector<std::jthread> workers;
        workers.reserve(kThreads);
        for (std::size_t w = 0; w < kThreads; ++w) {
            workers.emplace_back([&, w] {
                for (std::size_t i = w; i < sampled.size(); i += kThreads) {
                    const auto y = oracle_token(fixture, bank, inputs, sampled[i]);
                    std::ranges::copy(y,
                                      reference.begin() + static_cast<std::ptrdiff_t>(i * kHidden));
                }
            });
        }
    }
    double worst_row = 0.0;
    for (std::size_t i = 0; i < sampled.size(); ++i) {
        for (std::size_t n = 0; n < kHidden; ++n) {
            got[i * kHidden + n] =
                bits_float(bits[static_cast<std::size_t>(sampled[i]) * kHidden + n]);
        }
        const auto row = test::compute_reduction_stats(got.data() + i * kHidden,
                                                       reference.data() + i * kHidden, kHidden);
        worst_row      = std::max(worst_row, row.relative_l2);
    }
    // Every routed row must be finite, sampled or not.
    const bool finite   = std::ranges::all_of(routed, [&](int t) {
        const auto row = bits.begin() + static_cast<std::ptrdiff_t>(t) * kHidden;
        return std::all_of(row, row + kHidden,
                           [](std::uint32_t v) { return std::isfinite(bits_float(v)); });
    });
    const auto elements = static_cast<std::int64_t>(got.size());
    const auto stats    = test::compute_reduction_stats(got.data(), reference.data(), elements);
    const bool pass     = finite && test::reduction_passes(stats, elements, kCriterion) &&
                          worst_row <= kRowFactor * kCriterion.relative_l2;
    std::printf("%-40s tokens=%zu/%zu rel_l2=%.3e (limit %.1e) row<=%.3e max_abs=%.3e "
                "(limit %.3e) %s\n",
                label.c_str(), sampled.size(), routed.size(), stats.relative_l2,
                kCriterion.relative_l2, worst_row, stats.maximum_absolute_error,
                test::gross_error_limit(stats, kCriterion), pass ? "ok" : "FAIL");
    return failures + (pass ? 0 : 1);
}

struct Case {
    const char* label;
    const BankState* bank;
    int tokens;
    int max_tokens;
    Routing routing;
    std::uint32_t seed;
};

int check_case(const Case& c, const Fixture& fixture, const DeviceArray<std::uint8_t>& store,
               ops::MoeHelperExpertsWorkspace& workspace) {
    const Inputs inputs = make_inputs(*c.bank, c.tokens, c.max_tokens, c.routing, c.seed);
    Run run(fixture, store, *c.bank, inputs);
    const auto bits = run.invoke(workspace);
    int failures    = 0;
    // Every call must find reset counters and reproduce y.
    if (run.invoke(workspace) != bits) {
        std::cerr << c.label << ": repeated call is not bit-identical\n";
        ++failures;
    }
    return failures + verify(c.label, fixture, *c.bank, inputs, bits);
}

// A decode round whose y is mapped host memory: the bits of a device-memory call, and with a
// completion signal the host must read exactly those bits once it acquires the signal, also for an
// empty round, which must signal too.
int mapped_output(const Fixture& fixture, const DeviceArray<std::uint8_t>& store,
                  ops::MoeHelperExpertsWorkspace& workspace, const BankState& bank, int tokens,
                  int max_tokens) {
    const Inputs inputs = make_inputs(bank, tokens, max_tokens, Routing::Skewed, 33U);
    Run device(fixture, store, bank, inputs);
    Run mapped(fixture, store, bank, inputs, YMemory::MappedHost);
    const auto expected             = device.invoke(workspace);
    constexpr std::uint64_t kSignal = 0x9e3779b97f4a7c15ULL;
    MappedHostArray<std::uint64_t> flag(1);
    DeviceArray<std::uint64_t> value(1);
    value.upload(&kSignal, 1);
    flag.fill_bytes(0);
    mapped.poison();
    auto args       = mapped.args();
    args.completion = {.flag = flag.data(), .value = value.data()};
    ops::moe_helper_experts(args, workspace, nullptr);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool signalled      = false;
    while (!signalled && std::chrono::steady_clock::now() < deadline) {
        signalled =
            std::atomic_ref<std::uint64_t>(*flag.host()).load(std::memory_order_acquire) == kSignal;
    }
    const bool matches = signalled && mapped.output() == expected;
    hip_check(hipDeviceSynchronize(), "signalled moe_helper_experts");
    std::printf("N%d of max %d mapped y and signal %s\n", tokens, max_tokens,
                matches ? "ok" : "FAIL");
    return matches ? 0 : 1;
}

// Calls of both routes sharing one workspace without host synchronization, queued on one stream and
// then replayed from one HIP graph: each must reproduce its standalone output bit for bit.
int queued_calls(const Fixture& fixture, const DeviceArray<std::uint8_t>& store,
                 ops::MoeHelperExpertsWorkspace& workspace, const BankState& bank) {
    const std::array<Inputs, 4> inputs = {make_inputs(bank, 20, 20, Routing::Skewed, 31U),
                                          make_inputs(bank, 48, 48, Routing::Special, 32U),
                                          make_inputs(bank, 1, 2, Routing::Skewed, 33U),
                                          make_inputs(bank, 200, 300, Routing::Skewed, 34U)};
    std::vector<std::unique_ptr<Run>> runs;
    std::vector<std::vector<std::uint32_t>> expected;
    for (const Inputs& input : inputs) {
        runs.push_back(std::make_unique<Run>(fixture, store, bank, input));
        expected.push_back(runs.back()->invoke(workspace));
    }
    const Stream stream;
    const auto enqueue = [&] {
        for (const std::size_t r : {0U, 3U, 1U, 2U, 3U, 0U}) {
            ops::moe_helper_experts(runs[r]->args(), workspace, stream.get());
        }
    };
    int failures     = 0;
    const auto check = [&](const char* label) {
        for (std::size_t r = 0; r < runs.size(); ++r) {
            if (runs[r]->output() != expected[r]) {
                std::cerr << label << ": call " << r << " differs from its standalone output\n";
                ++failures;
            }
        }
    };
    const auto poison = [&] {
        for (const auto& run : runs) { run->poison(); }
    };
    poison();
    enqueue();
    hip_check(hipStreamSynchronize(stream.get()), "queued calls");
    check("queued calls");

    hipGraph_t graph = nullptr;
    hip_check(hipStreamBeginCapture(stream.get(), hipStreamCaptureModeThreadLocal), "capture");
    enqueue();
    hip_check(hipStreamEndCapture(stream.get(), &graph), "end capture");
    hipGraphExec_t exec           = nullptr;
    const hipError_t instantiated = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    (void)hipGraphDestroy(graph);
    hip_check(instantiated, "graph instantiate");
    for (int replay = 0; replay < 3; ++replay) {
        poison();
        hip_check(hipGraphLaunch(exec, stream.get()), "graph launch");
        hip_check(hipStreamSynchronize(stream.get()), "graph replay");
        check("graph replay");
    }
    (void)hipGraphExecDestroy(exec);
    std::printf("queued and captured calls %s\n", failures == 0 ? "ok" : "FAIL");
    return failures;
}

// Above 48 tokens a token's row depends only on its own inputs: reversing the tokens reverses y.
int order_independence(const Fixture& fixture, const DeviceArray<std::uint8_t>& store,
                       ops::MoeHelperExpertsWorkspace& workspace, const BankState& bank) {
    const Inputs forward    = make_inputs(bank, 300, 300, Routing::Skewed, 41U);
    Inputs reversed         = forward;
    const auto reverse_rows = [&](auto& values, std::size_t width) {
        for (std::size_t t = 0; t < 150; ++t) {
            const auto first = values.begin() + static_cast<std::ptrdiff_t>(t * width);
            std::swap_ranges(first, first + static_cast<std::ptrdiff_t>(width),
                             values.begin() + static_cast<std::ptrdiff_t>((299 - t) * width));
        }
    };
    reverse_rows(reversed.x, kHidden);
    reverse_rows(reversed.experts, kRoutes);
    reverse_rows(reversed.weights, kRoutes);
    Run a(fixture, store, bank, forward);
    Run b(fixture, store, bank, reversed);
    const auto ya = a.invoke(workspace);
    auto yb       = b.invoke(workspace);
    reverse_rows(yb, kHidden);
    std::printf("reversed token order %s\n", ya == yb ? "ok" : "FAIL");
    return ya == yb ? 0 : 1;
}

// MoeHelperExpertsArgs::yield_while changes no bit of a prefill call: with a word that is always
// set, so that every workgroup that may leave does so after one item, and beside decode calls whose
// busy word it is, queued on a stream of high priority. Two prefill inputs take turns on the
// workspace, so an item that nobody computed would leave the other call's values behind.
int yielding_calls(const Fixture& fixture, const DeviceArray<std::uint8_t>& store,
                   ops::MoeHelperExpertsWorkspace& decode, ops::MoeHelperExpertsWorkspace& prefill,
                   const BankState& bank) {
    const std::array<Inputs, 2> wide = {
        make_inputs(bank, kPrefillCapacity, kPrefillCapacity, Routing::Skewed, 51U),
        make_inputs(bank, kPrefillCapacity, kPrefillCapacity, Routing::Concentrated, 52U)};
    const Inputs narrow = make_inputs(bank, 12, 12, Routing::Skewed, 53U);
    std::array<Run, 2> prefills{Run(fixture, store, bank, wide[0]),
                                Run(fixture, store, bank, wide[1])};
    Run round(fixture, store, bank, narrow);
    const std::array expected     = {prefills[0].invoke(prefill), prefills[1].invoke(prefill)};
    const auto expected_round     = round.invoke(decode);
    const HipStream prefill_queue;
    const HipStream round_queue(HipStreamPriority::High);
    const auto enqueue = [&](std::size_t p, const std::uint32_t* yield_while) {
        auto args        = prefills.at(p).args();
        args.yield_while = yield_while;
        ops::moe_helper_experts(args, prefill, static_cast<hipStream_t>(prefill_queue.get()));
    };
    int failures     = 0;
    const auto check = [&](const char* label) {
        for (std::size_t p = 0; p < prefills.size(); ++p) {
            if (prefills.at(p).output() != expected.at(p)) {
                std::cerr << label << ": prefill call " << p << " is not bit-identical\n";
                ++failures;
            }
            prefills.at(p).poison();
        }
    };
    for (Run& run : prefills) { run.poison(); }

    DeviceArray<std::uint32_t> always(1);
    constexpr std::uint32_t kSet = 1;
    always.upload(&kSet, 1);
    for (const std::size_t p : {0U, 1U, 0U}) { enqueue(p, always.data()); }
    prefill_queue.synchronize();
    check("yielding all the time");

    round.poison();
    for (const std::size_t p : {0U, 1U, 0U, 1U, 0U, 1U}) { enqueue(p, decode.busy()); }
    for (int call = 0; call < 200; ++call) {
        ops::moe_helper_experts(round.args(), decode,
                                static_cast<hipStream_t>(round_queue.get()));
    }
    // The word must be set at times, or nothing yielded.
    const HipStream observer;
    std::uint32_t busy = 0;
    while (busy == 0 && !round_queue.ready()) {
        hip_copy_to_host(&busy, decode.busy(), sizeof(busy), observer);
        observer.synchronize();
    }
    if (busy == 0) {
        std::cerr << "the workspace was never busy during its calls\n";
        ++failures;
    }
    round_queue.synchronize();
    prefill_queue.synchronize();
    check("yielding to decode calls");
    if (round.output() != expected_round) {
        std::cerr << "a decode call beside prefill calls is not bit-identical\n";
        ++failures;
    }
    busy = kSet;
    hip_check(hipMemcpy(&busy, decode.busy(), sizeof(busy), hipMemcpyDeviceToHost), "busy word");
    if (busy != 0) {
        std::cerr << "the workspace is still busy after its last call\n";
        ++failures;
    }
    std::printf("yielding prefill calls %s\n", failures == 0 ? "ok" : "FAIL");
    return failures;
}

int rejections(const Fixture& fixture, const DeviceArray<std::uint8_t>& store,
               ops::MoeHelperExpertsWorkspace& workspace, const BankState& bank) {
    const Inputs inputs = make_inputs(bank, 4, 4, Routing::Skewed, 21U);
    const Run valid(fixture, store, bank, inputs);
    int failures      = 0;
    const auto reject = [&](const char* label, const auto& change) {
        failures += expect_rejected(label, [&] {
            auto args = valid.args();
            change(args);
            ops::moe_helper_experts(args, workspace, nullptr);
        });
    };
    reject("BF16 output", [](auto& args) { args.output_dtype = ops::MoeHelperOutputDtype::Bf16; });
    reject("A8 profile", [&](auto& args) {
        args.activation = ops::MoeHelperActivationProfile::A8;
        args.max_tokens = 64;
        args.x_e4m3     = {.codes  = reinterpret_cast<const std::uint8_t*>(args.x),
                           .scales = args.bank.matrix_scales};
        args.x          = nullptr;
    });
    reject("max_tokens 0", [](auto& args) { args.max_tokens = 0; });
    reject("a decode call that yields",
           [&](auto& args) { args.yield_while = workspace.busy(); });
    reject("max_tokens beyond the workspace",
           [&](auto& args) { args.max_tokens = workspace.max_tokens() + 1; });
    reject("misaligned y", [](auto& args) { args.y = static_cast<std::uint8_t*>(args.y) + 4; });
    // y's four FP32 rows of 768 end 16 bytes into x.
    reject("y ending inside x",
           [](auto& args) { args.y = const_cast<std::uint16_t*>(args.x) - (4 * kHidden * 2 - 8); });
    failures += expect_rejected("unserved geometry", [] {
        const ops::MoeHelperExpertsWorkspace unserved(ops::kQwen4Moe, 4);
    });
    failures += expect_rejected("workspace beyond the capacity", [] {
        const ops::MoeHelperExpertsWorkspace large(kGeometry, ops::kMoeHelperExpertsMaxTokens + 1);
    });
    std::printf("rejections %s\n", failures == 0 ? "ok" : "FAIL");
    return failures;
}

int run() {
    // Never the first card found: a host may have a second one that another process uses.
    const char* pci = std::getenv("NINFER_MISTRAL5_NANO_HELPER_PCI");
    if (pci == nullptr || *pci == '\0') {
        std::printf("SKIP: NINFER_MISTRAL5_NANO_HELPER_PCI is unset\n");
        return kSkip;
    }
    const HipDevice device(pci);
    std::printf("R9700 %s\n", device.info().pci.c_str());
    int failures       = device_primitives();
    bool round_trip    = true;
    const auto fixture = make_fixture(round_trip);
    if (!round_trip) {
        std::cerr << "record layout round trip failed\n";
        return 1;
    }
    DeviceArray<std::uint8_t> store(fixture->record_bytes * kRecords);
    for (std::size_t r = 0; r < fixture->experts.size(); ++r) {
        const auto& record = fixture->experts[r].record;
        store.upload(record.data(), record.size(), r * fixture->record_bytes);
    }
    ops::MoeHelperExpertsWorkspace decode(kGeometry, ops::kMoeHelperPersistentMaxTokens);
    ops::MoeHelperExpertsWorkspace prefill(kGeometry, kPrefillCapacity);
    failures += probes(*fixture, store, prefill);

    // h of RMS 4 exercises the clamped ReLU²'s curved range, 60 its limit (tanh saturates and
    // act is 256 for most positive h).
    const BankState narrow    = make_bank(*fixture, kNarrowRecord, 4.0, 7U);
    const BankState wide      = make_bank(*fixture, kWideRecord, 4.0, 8U);
    const BankState low       = make_bank(*fixture, kLowRecord, 4.0, 9U);
    const BankState saturated = make_bank(*fixture, kNarrowRecord, 60.0, 10U);
    const Case decode_cases[] = {
        {"T1", &narrow, 1, 1, Routing::Skewed, 11U},
        {"T1 of max 48", &narrow, 1, 48, Routing::Skewed, 12U},
        {"T2 concentrated", &narrow, 2, 2, Routing::Concentrated, 13U},
        {"T2 one expert seven times", &narrow, 2, 2, Routing::Repeated, 23U},
        {"T3 concentrated", &narrow, 3, 3, Routing::Concentrated, 14U},
        {"T12", &narrow, 12, 12, Routing::Skewed, 15U},
        {"T17 concentrated", &wide, 17, 17, Routing::Concentrated, 16U},
        {"T24 wide scales", &wide, 24, 24, Routing::Skewed, 17U},
        {"T24 lowest scales", &low, 24, 24, Routing::Skewed, 18U},
        {"T24 saturated", &saturated, 24, 24, Routing::Skewed, 19U},
        {"T48 special routes", &narrow, 48, 48, Routing::Special, 20U},
        {"T48 concentrated", &narrow, 48, 48, Routing::Concentrated, 21U},
        {"N0 of max 48", &narrow, 0, 48, Routing::Skewed, 22U},
    };
    for (const Case& c : decode_cases) { failures += check_case(c, *fixture, store, decode); }
    const Case prefill_cases[] = {
        {"T48 on the prefill workspace", &narrow, 48, 48, Routing::Special, 20U},
        {"T49", &narrow, 49, 49, Routing::Skewed, 25U},
        {"N20 of max 64", &narrow, 20, 64, Routing::Skewed, 26U},
        {"T64 special routes", &narrow, 64, 64, Routing::Special, 27U},
        {"T300 concentrated", &wide, 300, 300, Routing::Concentrated, 28U},
        {"T200 lowest scales", &low, 200, 200, Routing::Skewed, 29U},
        {"T200 saturated", &saturated, 200, 200, Routing::Skewed, 30U},
        {"T2000 of max 4096", &narrow, 2000, kPrefillCapacity, Routing::Skewed, 31U},
        {"T4096", &wide, kPrefillCapacity, kPrefillCapacity, Routing::Skewed, 32U},
        {"N0 of max 4096", &narrow, 0, kPrefillCapacity, Routing::Skewed, 33U},
    };
    for (const Case& c : prefill_cases) { failures += check_case(c, *fixture, store, prefill); }

    for (const auto& [tokens, max_tokens] :
         {std::pair{1, 1}, std::pair{12, 12}, std::pair{48, 48}, std::pair{0, 12}}) {
        failures += mapped_output(*fixture, store, decode, narrow, tokens, max_tokens);
    }
    failures += queued_calls(*fixture, store, prefill, narrow);
    failures += order_independence(*fixture, store, prefill, narrow);
    failures += yielding_calls(*fixture, store, decode, prefill, narrow);
    failures += rejections(*fixture, store, prefill, narrow);
    {
        ops::MoeHelperExpertsWorkspace full(kGeometry, ops::kMoeHelperExpertsMaxTokens);
        failures += check_case({"T16384 (capacity)", &narrow, ops::kMoeHelperExpertsMaxTokens,
                                ops::kMoeHelperExpertsMaxTokens, Routing::Skewed, 34U},
                               *fixture, store, full);
    }
    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}

} // namespace

int main() {
    try {
        return run();
    } catch (const std::exception& error) {
        std::cerr << "moe_helper_nano test: " << error.what() << '\n';
        return 1;
    }
}
