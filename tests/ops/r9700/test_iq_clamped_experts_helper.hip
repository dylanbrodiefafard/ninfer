// iq_clamped_experts_helper Op test on the R9700 (gfx1201) against an independent FP64 oracle at
// the DeepSeek-V4.1-Flash expert geometry (d = 5120, i = 2304, 192 experts, top 6), for every
// layer codec pair of the GGUF, at decode, verification and prefill extents (T = 1 .. 4096).
//
// Test experts are random GGUF super-blocks packed into the record layout by the test-side packer
// and dequantized independently by the ggml formulas (ops/iq_expert_record_reference.h). The
// oracle evaluates the routed clamped SwiGLU sum in FP64 from the represented activations (int8
// code times FP32 scale), the decoded weights and the FP32 route weights; it does not quantize.
//
// Criteria. The A8 profile quantizes h per 32 intermediate rows to int8, the dominant error: a
// uniform rounding error of s / sqrt(12) per element with s = amax / 127 of its group, about
// 1/440 of a group maximum, which for these h (group maxima about three to four times the RMS)
// is about 8e-3 of h's norm and passes through the down projection with the same relative size.
// Per checked token:
//   semantic     ||y - r|| <= 2e-2 ||r||, about twice that expectation, against the unquantized
//                FP64 oracle r;
//   conformance  against the same oracle evaluating the A8 profile in FP64 (h quantized by the
//                same rule, r_q): ||y - r_q|| <= (u + delta) ||r_q|| and, per element,
//                |y_k - r_q,k| <= u |r_q,k| + delta max_k |r_q,k|, where u = 2^-8 is the BF16
//                output rounding and delta = 2e-3 a margin (not derived) over the Op's FP32 sums.
//                Where h / scale lies within kTieWindow of a midpoint, FP32 and FP64 may round to
//                different codes, both correct. One step there is worth w |D| scale in a row, which
//                for a large weight exceeds these limits, so r_q takes at each such tie whichever
//                of the two codes fits y better over all 5120 rows (resolve_ties).
// plus exact checks: rows of tokens without an active entry are +0, rows at or past N are not
// written, a repeated call is bit-identical, a token's row is bit-identical whatever the other
// tokens of the call (solo calls against prefill calls), the token count is clamped to
// [0, max_tokens], IDs outside the bank width are inactive, and the completion signal arrives, also
// on calls without items and on a workspace's later calls.
//
// With --damaged, records and route weights hold NaNs and infinities: every output of a token that
// routes to one must be non-finite, since the RTX 5090 detects a damaged card by it, and every other
// token's output must stay bit-identical. The mode first checks the output rounding on the card for
// all 2^32 FP32 patterns.
//
// With --real, the experts are instead eight records of one layer per codec pair of the real
// artifact named by NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS (planes of routed_experts/gate_up and
// routed_experts/down, storage layout iq-lane-tiles-v1), unpacked by inverting the test packer;
// each must repack to its stored bytes exactly, which binds the Op's record layout to the
// artifact's. The oracle then evaluates the unpacked GGUF blocks under the same criteria.
#include "artifact/reader.h"
#include "core/expert_mailbox.h"
#include "ninfer/ops/iq_clamped_experts_helper.h"
#include "ops/common/bf16_round.h"
#include "ops/iq_expert_graph_timing.h"
#include "ops/iq_expert_record_reference.h"
#include "ops/r9700/iq_clamped_experts_mailbox.h"
#include "ops/r9700/mxb3_lane.h"
#include "ops/r9700/mxfp4_lane.h"
#include "ops/r9700/vq4_lane.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <variant>
#include <vector>

using namespace ninfer;
using ops::IqExpertCodec;
using ops::IqExpertCodecPair;

namespace {

constexpr int kHidden   = ops::kIqExpertHidden;
constexpr int kInter    = ops::kIqExpertIntermediate;
constexpr int kExperts  = ops::kIqExpertsPerLayer;
constexpr int kRoutes   = ops::kIqExpertRoutesPerToken;
constexpr int kGroups   = ops::kIqActivationGroups;
constexpr int kSkip     = 77;
constexpr int kDistinct = 8; // distinct records per bank, spread over the 192 expert ids
constexpr int kThreads  = 8; // oracle threads

constexpr double kUnitRoundoff = 0x1p-8; // BF16 round to nearest even, relative
constexpr double kDelta        = 2.0e-3;
constexpr double kSemantic     = 2.0e-2;
// The distance of h / scale from a rounding midpoint, in codes, below which the Op's FP32 h may
// round the other way: above the largest FP32 deviation of h / scale measured in a CPU model of the
// Op's arithmetic over the --mxfp4 pairs (5.5e-4).
constexpr double kTieWindow = 0x1p-10;

// An extent above the last item cap of 8 (max_tokens 96), whose calls take Wb items.
constexpr int kWideTokens = 128;

void hip_check(hipError_t status, const char* what) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes) {
        hip_check(hipMalloc(&data_, std::max<std::size_t>(bytes, 1)), "hipMalloc");
    }

    ~DeviceBuffer() { static_cast<void>(hipFree(data_)); }

    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    template <class T>
    [[nodiscard]] T* as() const {
        return static_cast<T*>(data_);
    }

    void upload(const void* host, std::size_t bytes, std::size_t offset = 0) const {
        hip_check(hipMemcpy(static_cast<std::uint8_t*>(data_) + offset, host, bytes,
                            hipMemcpyHostToDevice),
                  "upload");
    }

    void download(void* host, std::size_t bytes, std::size_t offset = 0) const {
        hip_check(hipMemcpy(host, static_cast<const std::uint8_t*>(data_) + offset, bytes,
                            hipMemcpyDeviceToHost),
                  "download");
    }

private:
    void* data_ = nullptr;
};

double bf16_value(std::uint16_t bits) {
    const std::uint32_t word = static_cast<std::uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

const char* codec_name(IqExpertCodec codec) {
    switch (codec) {
    case IqExpertCodec::Iq1M:
        return "IQ1_M";
    case IqExpertCodec::Iq2Xxs:
        return "IQ2_XXS";
    case IqExpertCodec::Iq2Xs:
        return "IQ2_XS";
    case IqExpertCodec::Mxfp4:
        return "MXFP4";
    case IqExpertCodec::Mxb3:
        return "MXB3";
    case IqExpertCodec::Vq4b6:
        return "VQ4B6";
    case IqExpertCodec::Vq4b7:
        return "VQ4B7";
    }
    return "?";
}

// --- Bank
// -----------------------------------------------------------------------------------------

// kDistinct experts of one codec pair, their decoded weights, and the device records; expert id e
// maps to distinct record map[e] (a random assignment, so neighbouring ids differ).
struct Bank {
    IqExpertCodecPair pair;
    std::array<int, kExperts> map{};
    std::vector<std::vector<float>> gate, up, down; // [kDistinct] row-major decoded matrices
    std::unique_ptr<DeviceBuffer> records;
    std::unique_ptr<DeviceBuffer> table, row_codecs;
    ops::IqHelperExpertBank metadata;
};

// Distinct expert d of a bank: its GGUF matrices and record bytes. Called concurrently.
using ExpertSource =
    std::function<void(int d, test::iq_record::Expert& expert, std::vector<std::uint8_t>& record)>;

ExpertSource random_experts(IqExpertCodecPair pair, std::uint64_t seed) {
    return [pair, seed](int d, test::iq_record::Expert& expert, std::vector<std::uint8_t>& record) {
        std::mt19937_64 rng(seed * 1000 + static_cast<std::uint64_t>(d));
        expert = test::iq_record::random_expert(pair, rng);
        record = test::iq_record::pack_record(expert);
    };
}

// The codec slots of a mixed bank of kExperts records: slots that differ from the codecs' values, whose
// calls launch each codec on its own, or the packer's, which the combined kernels serve.
enum class WideSlots : std::uint8_t { Rotated, Canonical };

Bank make_bank(IqExpertCodecPair pair, std::uint64_t seed, const ExpertSource& source,
               int width = kExperts, std::span<const IqExpertCodecPair> mixed = {},
               WideSlots wide = WideSlots::Rotated) {
    Bank bank;
    bank.pair = pair;
    bank.gate.resize(kDistinct);
    bank.up.resize(kDistinct);
    bank.down.resize(kDistinct);
    std::array<std::size_t, kDistinct + 1> offsets{};
    for (int d = 0; d < kDistinct; ++d) {
        const auto codecs = mixed.empty() ? pair : mixed[d];
        offsets[d + 1] = offsets[d] + static_cast<std::size_t>(ops::iq_expert_record_bytes(codecs));
    }
    bank.records = std::make_unique<DeviceBuffer>(offsets.back());
    std::vector<std::vector<std::uint8_t>> packed(kDistinct);
    std::vector<std::thread> workers;
    std::vector<std::exception_ptr> errors(kDistinct);
    for (int d = 0; d < kDistinct; ++d) {
        workers.emplace_back([&, d] {
            try {
                test::iq_record::Expert expert;
                if (mixed.empty()) {
                    source(d, expert, packed[d]);
                } else {
                    random_experts(mixed[d], seed)(d, expert, packed[d]);
                }
                if (packed[d].size() != offsets[d + 1] - offsets[d]) {
                    throw std::runtime_error("expert record size");
                }
                bank.gate[d] = test::iq_record::dequantize(expert.gate);
                bank.up[d]   = test::iq_record::dequantize(expert.up);
                bank.down[d] = test::iq_record::dequantize(expert.down);
            } catch (...) { errors[d] = std::current_exception(); }
        });
    }
    for (auto& w : workers) { w.join(); }
    for (const auto& e : errors) {
        if (e) { std::rethrow_exception(e); }
    }
    for (int d = 0; d < kDistinct; ++d) {
        bank.records->upload(packed[d].data(), packed[d].size(), offsets[d]);
    }
    std::mt19937_64 rng(seed);
    std::vector<int> ids(width);
    for (int e = 0; e < width; ++e) { ids[e] = e % kDistinct; }
    std::shuffle(ids.begin(), ids.end(), rng);
    for (int e = 256; e < width; ++e) {
        if (ids[e] == ids[e - 256]) { ids[e] = (ids[e] + 1) % kDistinct; }
    }
    if (!mixed.empty()) { std::iota(ids.end() - kDistinct, ids.end(), 0); }
    std::vector<std::uint64_t> table(width);
    for (int e = 0; e < width; ++e) {
        bank.map[e] = ids[e];
        table[e] =
            reinterpret_cast<std::uint64_t>(bank.records->as<std::uint8_t>()) + offsets[ids[e]];
    }
    const auto table_bytes = table.size() * sizeof(std::uint64_t);
    bank.table             = std::make_unique<DeviceBuffer>(table_bytes);
    bank.table->upload(table.data(), table_bytes);
    bank.metadata = {.records = bank.table->as<std::uint64_t>(), .codecs = pair, .width = width};
    if (!mixed.empty()) {
        const auto slots    = width == ops::kIqExpertsPerLayer && wide == WideSlots::Rotated
                                  ? test::iq_record::rotated_slots(mixed)
                                  : ops::iq_codec_slots(mixed);
        bank.metadata.slots = slots;
        std::vector<std::int32_t> tags;
        tags.reserve(ids.size());
        for (const auto id : ids) {
            const auto codecs = mixed[id];
            tags.push_back(ops::iq_expert_codec_tag(codecs, slots));
            ++bank.metadata.gate_up_eligible.at(static_cast<std::size_t>(codecs.gate_up));
            ++bank.metadata.down_eligible.at(static_cast<std::size_t>(codecs.down));
        }
        const auto bytes = tags.size() * sizeof(tags[0]);
        bank.row_codecs  = std::make_unique<DeviceBuffer>(bytes);
        bank.row_codecs->upload(tags.data(), bytes);
        bank.metadata.row_codecs = bank.row_codecs->as<std::int32_t>();
    }
    return bank;
}

// --- Calls
// ----------------------------------------------------------------------------------------

// One call's host operands: N tokens of A8 activations and route entries.
struct Call {
    int tokens = 0;
    std::vector<std::int8_t> codes;    // [N][5120]
    std::vector<float> scales;         // [N][160]
    std::vector<std::int32_t> experts; // [N][6]
    std::vector<float> weights;        // [N][6]
};

// Unit-normal activations with rare twelve-fold outliers, quantized to int8 per 32 with scale
// amax / 127 (the RTX 5090's A8 rule; any finite codes and scales are valid inputs).
void fill_activations(Call& call, std::mt19937_64& rng) {
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_int_distribution<int> outlier(0, 255);
    const auto n = static_cast<std::size_t>(call.tokens);
    call.codes.assign(n * kHidden, 0);
    call.scales.assign(n * kGroups, 0.0F);
    std::vector<float> v(32);
    for (std::size_t t = 0; t < n; ++t) {
        for (int g = 0; g < kGroups; ++g) {
            float amax = 0.0F;
            for (float& value : v) {
                value = normal(rng) * (outlier(rng) == 0 ? 12.0F : 1.0F);
                amax  = std::max(amax, std::fabs(value));
            }
            const float scale            = amax / 127.0F;
            call.scales[t * kGroups + g] = scale;
            for (int i = 0; i < 32; ++i) {
                const float q = scale == 0.0F ? 0.0F : std::nearbyint(v[i] / scale);
                call.codes[t * kHidden + 32 * g + i] =
                    static_cast<std::int8_t>(std::clamp(q, -127.0F, 127.0F));
            }
        }
    }
}

// Router-like entries: six distinct experts per token drawn with Zipf-like popularity (weight
// 1 / (rank + 4)), an owner mask that keeps about 60% of the experts on the helper (the others
// become inactive entries), and positive weights.
void fill_random_routes(Call& call, std::mt19937_64& rng, const std::array<bool, kExperts>& owned) {
    std::vector<double> popularity(kExperts);
    std::vector<int> rank(kExperts);
    std::iota(rank.begin(), rank.end(), 0);
    std::shuffle(rank.begin(), rank.end(), rng);
    for (int e = 0; e < kExperts; ++e) { popularity[e] = 1.0 / (rank[e] + 4.0); }
    std::uniform_real_distribution<float> weight(0.05F, 0.5F);
    call.experts.assign(static_cast<std::size_t>(call.tokens) * kRoutes,
                        ops::kIqHelperInactiveExpert);
    call.weights.assign(static_cast<std::size_t>(call.tokens) * kRoutes, 0.0F);
    for (int t = 0; t < call.tokens; ++t) {
        std::vector<double> p = popularity;
        for (int j = 0; j < kRoutes; ++j) {
            std::discrete_distribution<int> pick(p.begin(), p.end());
            const int e         = pick(rng);
            p[e]                = 0.0;
            const std::size_t i = static_cast<std::size_t>(t) * kRoutes + j;
            call.experts[i]     = owned[e] ? e : ops::kIqHelperInactiveExpert;
            call.weights[i]     = weight(rng);
        }
    }
}

// Every token routes slot j to expert `fixed[j]` (all owned): each expert gets exactly N columns.
void fill_uniform_routes(Call& call, std::mt19937_64& rng, const std::array<int, kRoutes>& fixed) {
    std::uniform_real_distribution<float> weight(0.05F, 0.5F);
    call.experts.resize(static_cast<std::size_t>(call.tokens) * kRoutes);
    call.weights.resize(static_cast<std::size_t>(call.tokens) * kRoutes);
    for (int t = 0; t < call.tokens; ++t) {
        for (int j = 0; j < kRoutes; ++j) {
            call.experts[static_cast<std::size_t>(t) * kRoutes + j] = fixed[j];
            call.weights[static_cast<std::size_t>(t) * kRoutes + j] = weight(rng);
        }
    }
}

// Device operands of calls up to `capacity` tokens, and the Op's workspace.
struct DeviceCall {
    int capacity;
    DeviceBuffer tokens{sizeof(std::int32_t)};
    DeviceBuffer codes;
    DeviceBuffer scales;
    DeviceBuffer experts;
    DeviceBuffer weights;
    DeviceBuffer y;
    DeviceBuffer signal_value{sizeof(std::uint64_t)};
    ops::IqClampedExpertsHelperWorkspace workspace;

    explicit DeviceCall(int cap,
                        ops::IqExpertSchedule schedule = ops::IqExpertSchedule::Homogeneous)
        : capacity(cap), codes(static_cast<std::size_t>(cap) * kHidden),
          scales(static_cast<std::size_t>(cap) * kGroups * 4),
          experts(static_cast<std::size_t>(cap) * kRoutes * 4),
          weights(static_cast<std::size_t>(cap) * kRoutes * 4),
          y(static_cast<std::size_t>(cap) * kHidden * 2), workspace(cap, schedule) {}
};

constexpr std::uint16_t kSentinel = 0x7FC1; // a BF16 NaN the Op never writes

// A completion flag in mapped host memory: the host alias and the device alias.
struct MappedFlag {
    std::uint64_t* host   = nullptr;
    std::uint64_t* device = nullptr;
};

// Runs `call` with max_tokens on `dev`; returns y [max_tokens][5120] (rows >= N must keep the
// sentinel). With a mapped flag, also checks the completion signal.
// `count` is the device token count (default N; values outside [0, max_tokens] are clamped by
// the Op to the call's N).
std::vector<std::uint16_t> run(const Bank& bank, DeviceCall& dev, const Call& call, int max_tokens,
                               const MappedFlag* flag, std::int32_t count = -1,
                               const ops::IqHelperExpertBank* override_bank = nullptr,
                               const test::IqGraphTiming* timing            = nullptr) {
    const auto n = static_cast<std::size_t>(call.tokens);
    if (count == -1) { count = call.tokens; }
    dev.tokens.upload(&count, sizeof(count));
    dev.codes.upload(call.codes.data(), n * kHidden);
    dev.scales.upload(call.scales.data(), n * kGroups * 4);
    dev.experts.upload(call.experts.data(), n * kRoutes * 4);
    dev.weights.upload(call.weights.data(), n * kRoutes * 4);
    std::vector<std::uint16_t> y(static_cast<std::size_t>(max_tokens) * kHidden, kSentinel);
    dev.y.upload(y.data(), y.size() * 2);
    const std::uint64_t value = 0x5EED0000ULL + n;
    dev.signal_value.upload(&value, sizeof(value));
    if (flag != nullptr) { __atomic_store_n(flag->host, 0, __ATOMIC_RELEASE); }
    const auto launch = [&](hipStream_t stream) {
        ops::iq_clamped_experts_helper(
            ops::IqClampedExpertsHelperArgs{
                .tokens     = dev.tokens.as<std::int32_t>(),
                .max_tokens = max_tokens,
                .x      = {.codes = dev.codes.as<std::int8_t>(), .scales = dev.scales.as<float>()},
                .routes = {.experts = dev.experts.as<std::int32_t>(),
                           .weights = dev.weights.as<float>()},
                .bank   = override_bank != nullptr ? *override_bank : bank.metadata,
                .y      = dev.y.as<std::uint16_t>(),
                .completion = {.flag  = flag != nullptr ? flag->device : nullptr,
                               .value = flag != nullptr ? dev.signal_value.as<std::uint64_t>()
                                                        : nullptr}},
            dev.workspace, stream);
    };
    if (timing != nullptr) {
        const HipStream stream;
        HipGraph replay(stream);
        launch(static_cast<hipStream_t>(stream.get()));
        replay.instantiate();
        timing->measure(max_tokens, [&] { replay.launch(stream); }, [&] { stream.synchronize(); });
        return {};
    }
    launch(nullptr);
    hip_check(hipDeviceSynchronize(), "call");
    if (flag != nullptr && __atomic_load_n(flag->host, __ATOMIC_ACQUIRE) != value) {
        throw std::runtime_error("completion signal missing");
    }
    dev.y.download(y.data(), y.size() * 2);
    return y;
}

// --- Oracle
// ---------------------------------------------------------------------------------------

// One A8 code at a rounding tie: what the other admissible code adds to r_q of checked token
// `token`.
struct Tie {
    std::size_t token;
    std::vector<double> delta; // [5120]
};

// r and r_q of the checked tokens, [checked][5120], and the ties of r_q.
struct Reference {
    std::vector<double> r;
    std::vector<double> rq;
    std::vector<Tie> ties;
};

double dot(const float* w, const double* x, int k) {
    // Eight partial sums (FP64; the association is immaterial at this precision).
    double s[8] = {};
    for (int i = 0; i < k; i += 8) {
        for (int j = 0; j < 8; ++j) { s[j] += static_cast<double>(w[i + j]) * x[i + j]; }
    }
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

// The A8 profile of h in FP64: per 32 rows, scale = amax / 127 and code = rint(h / scale).
void quantize_a8(const std::vector<double>& h, std::vector<double>& hq) {
    hq.resize(h.size());
    for (std::size_t g = 0; g < h.size(); g += 32) {
        double amax = 0.0;
        for (int i = 0; i < 32; ++i) { amax = std::max(amax, std::fabs(h[g + i])); }
        const double scale = amax / 127.0;
        for (int i = 0; i < 32; ++i) {
            hq[g + i] = scale == 0.0
                            ? 0.0
                            : std::clamp(std::nearbyint(h[g + i] / scale), -127.0, 127.0) * scale;
        }
    }
}

// The indices of h whose A8 code is at a tie, with the change of hq that the other code makes.
std::vector<std::pair<int, double>> find_ties(const std::vector<double>& h) {
    std::vector<std::pair<int, double>> ties;
    for (std::size_t g = 0; g < h.size(); g += 32) {
        double amax = 0.0;
        for (std::size_t i = g; i < g + 32; ++i) { amax = std::max(amax, std::fabs(h[i])); }
        const double scale = amax / 127.0;
        for (std::size_t i = g; i < g + 32 && scale > 0.0; ++i) {
            const double q    = h[i] / scale;
            const double low  = std::floor(q);
            const double code = std::nearbyint(q);
            if (std::fabs(q - low - 0.5) < kTieWindow) {
                ties.emplace_back(static_cast<int>(i), (2.0 * low + 1.0 - 2.0 * code) * scale);
            }
        }
    }
    return ties;
}

// Moves r_q of checked token i to the other code at every tie where that lowers ||y - r_q||. Each
// tie is one decision for all 5120 rows, so an error that is not a one-step code change stays.
void resolve_ties(Reference& ref, std::size_t i, const std::uint16_t* y) {
    double* const rq = ref.rq.data() + i * kHidden;
    for (const Tie& tie : ref.ties) {
        if (tie.token != i) { continue; }
        double fit  = 0.0;
        double size = 0.0;
        for (std::size_t k = 0; k < tie.delta.size(); ++k) {
            fit += (bf16_value(y[k]) - rq[k]) * tie.delta[k];
            size += tie.delta[k] * tie.delta[k];
        }
        if (2.0 * fit <= size) { continue; }
        for (std::size_t k = 0; k < tie.delta.size(); ++k) { rq[k] += tie.delta[k]; }
    }
}

Reference oracle(const Bank& bank, const Call& call, const std::vector<int>& checked) {
    const std::size_t c = checked.size();
    // Work units: (checked token index, slot) pairs grouped by distinct record.
    std::vector<std::vector<std::pair<int, int>>> by_record(kDistinct);
    for (std::size_t i = 0; i < c; ++i) {
        for (int j = 0; j < kRoutes; ++j) {
            const std::int32_t e = call.experts[static_cast<std::size_t>(checked[i]) * kRoutes + j];
            if (e >= 0 && e < kExperts) {
                by_record[bank.map[e]].push_back({static_cast<int>(i), j});
            }
        }
    }
    std::vector<Reference> partial(kThreads, Reference{std::vector<double>(c * kHidden, 0.0),
                                                       std::vector<double>(c * kHidden, 0.0),
                                                       {}});
    std::vector<std::thread> workers;
    for (int w = 0; w < kThreads; ++w) {
        workers.emplace_back([&, w] {
            std::vector<double> x(kHidden), h(kInter), hq;
            for (int d = w; d < kDistinct; d += kThreads) {
                const auto& units = by_record[d];
                if (units.empty()) { continue; }
                std::vector<std::vector<double>> hs(units.size()), hqs(units.size());
                for (std::size_t u = 0; u < units.size(); ++u) {
                    const auto t = static_cast<std::size_t>(checked[units[u].first]);
                    for (int k = 0; k < kHidden; ++k) {
                        x[k] = static_cast<double>(call.codes[t * kHidden + k]) *
                               static_cast<double>(call.scales[t * kGroups + k / 32]);
                    }
                    for (int row = 0; row < kInter; ++row) {
                        const double g =
                            dot(bank.gate[d].data() + static_cast<std::size_t>(row) * kHidden,
                                x.data(), kHidden);
                        const double v =
                            dot(bank.up[d].data() + static_cast<std::size_t>(row) * kHidden,
                                x.data(), kHidden);
                        const double gc = std::min(g, 10.0);
                        h[row]          = gc / (1.0 + std::exp(-gc)) * std::clamp(v, -10.0, 10.0);
                    }
                    quantize_a8(h, hq);
                    hs[u]  = h;
                    hqs[u] = hq;
                    const double weight =
                        call.weights[t * kRoutes + static_cast<std::size_t>(units[u].second)];
                    for (const auto& [k, change] : find_ties(h)) {
                        Tie tie{static_cast<std::size_t>(units[u].first),
                                std::vector<double>(kHidden)};
                        for (std::size_t row = 0; row < tie.delta.size(); ++row) {
                            tie.delta[row] =
                                weight * change *
                                static_cast<double>(
                                    bank.down[d][row * kInter + static_cast<std::size_t>(k)]);
                        }
                        partial[w].ties.push_back(std::move(tie));
                    }
                }
                for (int row = 0; row < kHidden; ++row) {
                    const float* dr = bank.down[d].data() + static_cast<std::size_t>(row) * kInter;
                    for (std::size_t u = 0; u < units.size(); ++u) {
                        const auto [i, j]   = units[u];
                        const auto t        = static_cast<std::size_t>(checked[i]);
                        const double weight = call.weights[t * kRoutes + j];
                        partial[w].r[i * kHidden + row] += weight * dot(dr, hs[u].data(), kInter);
                        partial[w].rq[i * kHidden + row] += weight * dot(dr, hqs[u].data(), kInter);
                    }
                }
            }
        });
    }
    for (auto& w : workers) { w.join(); }
    Reference ref{std::vector<double>(c * kHidden, 0.0), std::vector<double>(c * kHidden, 0.0), {}};
    for (Reference& p : partial) {
        std::ranges::move(p.ties, std::back_inserter(ref.ties));
        for (std::size_t i = 0; i < ref.r.size(); ++i) {
            ref.r[i] += p.r[i];
            ref.rq[i] += p.rq[i];
        }
    }
    return ref;
}

// --- Checks
// ---------------------------------------------------------------------------------------

struct Verdict {
    bool ok               = true;
    double worst_semantic = 0.0; // largest ||y - r|| / (2e-2 ||r||) over checked tokens
    double worst_conform  = 0.0; // the same for the conformance norm and elements
    double worst_e_q      = 0.0; // largest e_q / ||r|| (the A8 profile's own error)
    double worst_rel      = 0.0; // largest ||y - r|| / ||r||
    std::string failure;
};

void fail(Verdict& v, const std::string& what) {
    if (v.ok) { v.failure = what; }
    v.ok = false;
}

bool token_active(const Call& call, int t) {
    for (int j = 0; j < kRoutes; ++j) {
        const std::int32_t e = call.experts[static_cast<std::size_t>(t) * kRoutes + j];
        if (e >= 0 && e < kExperts) { return true; }
    }
    return false;
}

void check_numeric(const Bank& bank, const Call& call, const std::vector<std::uint16_t>& y,
                   const std::vector<int>& checked, Verdict& v) {
    Reference ref = oracle(bank, call, checked);
    for (std::size_t i = 0; i < checked.size(); ++i) {
        const auto t = static_cast<std::size_t>(checked[i]);
        if (!token_active(call, checked[i])) { continue; }
        resolve_ties(ref, i, y.data() + t * kHidden);
        double err2 = 0, conform2 = 0, eq2 = 0, r2 = 0, rq2 = 0, rq_max = 0;
        for (int k = 0; k < kHidden; ++k) {
            const double got = bf16_value(y[t * kHidden + k]);
            const double r   = ref.r[i * kHidden + k];
            const double rq  = ref.rq[i * kHidden + k];
            if (!std::isfinite(got)) {
                fail(v, "non-finite output at token " + std::to_string(t));
                return;
            }
            err2 += (got - r) * (got - r);
            conform2 += (got - rq) * (got - rq);
            eq2 += (rq - r) * (rq - r);
            r2 += r * r;
            rq2 += rq * rq;
            rq_max = std::max(rq_max, std::fabs(rq));
        }
        for (int k = 0; k < kHidden; ++k) {
            const double got     = bf16_value(y[t * kHidden + k]);
            const double rq      = ref.rq[i * kHidden + k];
            const double allowed = kUnitRoundoff * std::fabs(rq) + kDelta * rq_max;
            const double ratio   = std::fabs(got - rq) / allowed;
            v.worst_conform      = std::max(v.worst_conform, ratio);
            if (!(ratio <= 1.0)) {
                fail(v, "element " + std::to_string(k) + " of token " + std::to_string(t) +
                            ": got " + std::to_string(got) + ", A8-profile oracle " +
                            std::to_string(rq));
            }
        }
        const double semantic_allowed = kSemantic * std::sqrt(r2);
        const double conform_allowed  = (kUnitRoundoff + kDelta) * std::sqrt(rq2);
        const double semantic         = std::sqrt(err2) / semantic_allowed;
        const double conform          = std::sqrt(conform2) / conform_allowed;
        v.worst_semantic              = std::max(v.worst_semantic, semantic);
        v.worst_conform               = std::max(v.worst_conform, conform);
        v.worst_e_q                   = std::max(v.worst_e_q, std::sqrt(eq2 / r2));
        v.worst_rel                   = std::max(v.worst_rel, std::sqrt(err2 / r2));
        if (!(semantic <= 1.0) || !(conform <= 1.0)) {
            fail(v, "token " + std::to_string(t) + ": relative L2 " +
                        std::to_string(std::sqrt(err2 / r2)) + " (semantic " +
                        std::to_string(semantic) + ", conformance " + std::to_string(conform) +
                        " of allowed)");
        }
    }
}

// Exact row checks: inactive tokens +0, rows >= N untouched.
void check_rows(const Call& call, const std::vector<std::uint16_t>& y, int max_tokens, Verdict& v) {
    for (int t = 0; t < max_tokens; ++t) {
        const std::uint16_t* row = y.data() + static_cast<std::size_t>(t) * kHidden;
        if (t >= call.tokens) {
            if (std::any_of(row, row + kHidden, [](std::uint16_t b) { return b != kSentinel; })) {
                fail(v, "row " + std::to_string(t) + " at or past N was written");
            }
        } else if (!token_active(call, t)) {
            if (std::any_of(row, row + kHidden, [](std::uint16_t b) { return b != 0; })) {
                fail(v, "row of inactive token " + std::to_string(t) + " is not +0");
            }
        }
    }
}

// Tokens of `call` as their own call (the same activations and entries).
Call subset(const Call& call, const std::vector<int>& tokens) {
    Call s;
    s.tokens = static_cast<int>(tokens.size());
    for (const int t : tokens) {
        const auto tt = static_cast<std::size_t>(t);
        s.codes.insert(s.codes.end(), call.codes.begin() + tt * kHidden,
                       call.codes.begin() + (tt + 1) * kHidden);
        s.scales.insert(s.scales.end(), call.scales.begin() + tt * kGroups,
                        call.scales.begin() + (tt + 1) * kGroups);
        s.experts.insert(s.experts.end(), call.experts.begin() + tt * kRoutes,
                         call.experts.begin() + (tt + 1) * kRoutes);
        s.weights.insert(s.weights.end(), call.weights.begin() + tt * kRoutes,
                         call.weights.begin() + (tt + 1) * kRoutes);
    }
    return s;
}

std::vector<int> sample_tokens(int n, int count) {
    std::vector<int> tokens;
    if (n <= count) {
        tokens.resize(static_cast<std::size_t>(n));
        std::iota(tokens.begin(), tokens.end(), 0);
        return tokens;
    }
    for (int i = 0; i < count; ++i) {
        tokens.push_back(static_cast<int>((static_cast<long long>(i) * (n - 1)) / (count - 1)));
    }
    return tokens;
}

// --- Driver
// ---------------------------------------------------------------------------------------

struct Totals {
    int cases    = 0;
    int failures = 0;
};

void report(Totals& totals, const std::string& name, const Verdict& v) {
    ++totals.cases;
    if (!v.ok) { ++totals.failures; }
    std::printf(
        "  %-4s %-44s rel L2 <= %.2e (A8 profile %.2e)  semantic %.3f  conformance %.3f%s%s\n",
        v.ok ? "PASS" : "FAIL", name.c_str(), v.worst_rel, v.worst_e_q, v.worst_semantic,
        v.worst_conform, v.ok ? "" : "  ", v.failure.c_str());
}

void run_pair(IqExpertCodecPair pair, std::uint64_t seed, Totals& totals, const MappedFlag* flag) {
    const std::string pair_name =
        std::string(codec_name(pair.gate_up)) + "/" + codec_name(pair.down);
    std::printf("%s (record %lld bytes)\n", pair_name.c_str(),
                static_cast<long long>(ops::iq_expert_record_bytes(pair)));
    const Bank bank = make_bank(pair, seed, random_experts(pair, seed));
    std::mt19937_64 rng(seed ^ 0xC0FFEEULL);
    std::array<bool, kExperts> owned{};
    for (bool& o : owned) { o = std::uniform_int_distribution<int>(0, 9)(rng) < 6; }

    // Decode and verification extents with router-like routing: max_tokens = N.
    for (const int n : {1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48, 72}) {
        DeviceCall dev(n);
        Call call;
        call.tokens = n;
        fill_activations(call, rng);
        fill_random_routes(call, rng, owned);
        const std::vector<std::uint16_t> y = run(bank, dev, call, n, n == 12 ? flag : nullptr);
        Verdict v;
        check_rows(call, y, n, v);
        check_numeric(bank, call, y, sample_tokens(n, 72), v);
        // The repeat also signals on a workspace whose done counter a signalled call reset.
        if (run(bank, dev, call, n, flag) != y) { fail(v, "repeated call differs"); }
        report(totals, "routed N=" + std::to_string(n), v);
    }

    // Every expert at exactly T columns: each path and item split.
    std::array<int, kRoutes> fixed{};
    {
        std::vector<int> pool;
        for (int e = 0; e < kExperts; ++e) {
            if (owned[e]) { pool.push_back(e); }
        }
        std::shuffle(pool.begin(), pool.end(), rng);
        std::copy_n(pool.begin(), kRoutes, fixed.begin());
    }
    // At max_tokens = T the items are Simt or W8 (T > 8 splits into items of at most 8); at the
    // wide extent (N = T of kWideTokens, item cap 64) T > 8 takes Wb (T > 32 in two passes), T > 64
    // in several items.
    DeviceCall wide(kWideTokens);
    for (const int t : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 32, 33, 64, 65}) {
        DeviceCall dev(t);
        Call call;
        call.tokens = t;
        fill_activations(call, rng);
        fill_uniform_routes(call, rng, fixed);
        const std::vector<std::uint16_t> y = run(bank, dev, call, t, nullptr);
        Verdict v;
        check_rows(call, y, t, v);
        check_numeric(bank, call, y, sample_tokens(t, 12), v);
        report(totals, "per-expert T=" + std::to_string(t), v);
        if (t > 8) {
            const std::vector<std::uint16_t> yw = run(bank, wide, call, kWideTokens, nullptr);
            Verdict vw;
            check_rows(call, yw, kWideTokens, vw);
            check_numeric(bank, call, yw, sample_tokens(t, 12), vw);
            report(totals,
                   "per-expert T=" + std::to_string(t) + " of " + std::to_string(kWideTokens), vw);
        }
    }

    // A workspace wider than the call: max_tokens = 96 (item cap 8) on the wide workspace, with
    // 48 experts of 9 entries (two items each) and 144 of one, 240 items in all, more than a call
    // of the workspace's own extent can have.
    {
        constexpr int kTokens = 96;
        Call call;
        call.tokens = kTokens;
        fill_activations(call, rng);
        fill_uniform_routes(call, rng, fixed);
        for (int i = 0; i < kTokens * kRoutes; ++i) {
            call.experts[static_cast<std::size_t>(i)] = i < 48 * 9 ? i / 9 : 48 + (i - 48 * 9);
        }
        const std::vector<std::uint16_t> y = run(bank, wide, call, kTokens, flag);
        Verdict v;
        check_rows(call, y, kTokens, v);
        check_numeric(bank, call, y, sample_tokens(kTokens, 16), v);
        report(totals, "max_tokens=96 on a workspace of " + std::to_string(kWideTokens), v);
    }

    // Repeated experts in a token: slots 0 and 1 name the same expert (2 T entries for it), in W8
    // items (T = 5: cap 5, two items of 5; T = 20: cap 8, five items of 8) and, at the wide extent,
    // in Wb items in which a token can fill two columns (T = 20: one item of 40; T = 40: two of
    // 40).
    for (const int t : {5, 20, 40}) {
        Call call;
        call.tokens = t;
        fill_activations(call, rng);
        std::array<int, kRoutes> twice = fixed;
        twice[1]                       = twice[0];
        fill_uniform_routes(call, rng, twice);
        if (t <= 20) {
            DeviceCall dev(t);
            const std::vector<std::uint16_t> y = run(bank, dev, call, t, nullptr);
            Verdict v;
            check_rows(call, y, t, v);
            check_numeric(bank, call, y, sample_tokens(t, 8), v);
            report(totals, "repeated expert T=" + std::to_string(t), v);
        }
        if (t >= 20) {
            const std::vector<std::uint16_t> y = run(bank, wide, call, kWideTokens, nullptr);
            Verdict v;
            check_rows(call, y, kWideTokens, v);
            check_numeric(bank, call, y, sample_tokens(t, 8), v);
            report(totals,
                   "repeated expert T=" + std::to_string(t) + " of " + std::to_string(kWideTokens),
                   v);
        }
    }

    // Inactive ids other than -1, token counts outside [0, max_tokens], and calls without items.
    {
        DeviceCall dev(8);
        Call call;
        call.tokens = 8;
        fill_activations(call, rng);
        fill_random_routes(call, rng, owned);
        for (int t = 0; t < call.tokens; ++t) {
            call.experts[static_cast<std::size_t>(t) * kRoutes + 0] = kExperts;
            call.experts[static_cast<std::size_t>(t) * kRoutes + 5] = INT32_MIN;
        }
        // Token 3 has no active entry at all.
        for (int j = 0; j < kRoutes; ++j) { call.experts[3 * kRoutes + j] = 1000 + j; }
        const std::vector<std::uint16_t> y = run(bank, dev, call, 8, flag);
        Verdict v;
        check_rows(call, y, 8, v);
        check_numeric(bank, call, y, sample_tokens(8, 8), v);
        // *tokens = 13 > max_tokens = 8 is N = 8: the same output.
        if (run(bank, dev, call, 8, flag, 13) != y) { fail(v, "token count above max_tokens"); }
        // *tokens = -3 is N = 0: nothing written, the signal still arrives.
        Call none   = call;
        none.tokens = 0;
        if (run(bank, dev, none, 8, flag, -3) !=
            std::vector<std::uint16_t>(8 * kHidden, kSentinel)) {
            fail(v, "a call of N = 0 wrote output");
        }
        // Every entry inactive: zero rows, no items, the signal arrives.
        Call idle = call;
        std::fill(idle.experts.begin(), idle.experts.end(), ops::kIqHelperInactiveExpert);
        const std::vector<std::uint16_t> yi = run(bank, dev, idle, 8, flag);
        check_rows(idle, yi, 8, v);
        report(totals, "inactive ids, token count clamps, no items", v);
    }

    // A prefill sub-chunk: 4096 columns with half of them also routing slot 2 to one hot expert
    // (a job of about 2048 columns), then N = 1000 of a 4096-token extent.
    DeviceCall prefill(ops::kIqHelperMaxTokens);
    {
        Call call;
        call.tokens = ops::kIqHelperMaxTokens;
        fill_activations(call, rng);
        fill_random_routes(call, rng, owned);
        for (int t = 0; t < call.tokens; t += 2) {
            const std::size_t i = static_cast<std::size_t>(t) * kRoutes + 2;
            bool present        = false;
            for (int j = 0; j < kRoutes; ++j) {
                present |= call.experts[static_cast<std::size_t>(t) * kRoutes + j] == fixed[0];
            }
            if (!present) { call.experts[i] = fixed[0]; }
        }
        const std::vector<std::uint16_t> y = run(bank, prefill, call, call.tokens, flag);
        Verdict v;
        check_rows(call, y, call.tokens, v);
        const std::vector<int> checked = sample_tokens(call.tokens, 32);
        check_numeric(bank, call, y, checked, v);
        // The same tokens alone and in threes: rows bit-identical to the prefill call's.
        for (std::size_t i = 0; i + 3 <= checked.size(); i += 3) {
            const std::vector<int> few = {checked[i], checked[i + 1], checked[i + 2]};
            DeviceCall solo(3);
            const std::vector<std::uint16_t> ys = run(bank, solo, subset(call, few), 3, nullptr);
            for (int k = 0; k < 3; ++k) {
                if (!std::equal(ys.begin() + k * kHidden, ys.begin() + (k + 1) * kHidden,
                                y.begin() + static_cast<std::size_t>(few[k]) * kHidden)) {
                    fail(v, "token " + std::to_string(few[k]) + " differs alone");
                }
            }
        }
        report(totals, "prefill N=4096 (hot expert)", v);
    }
    {
        Call call;
        call.tokens = 1000;
        fill_activations(call, rng);
        fill_random_routes(call, rng, owned);
        const std::vector<std::uint16_t> y =
            run(bank, prefill, call, ops::kIqHelperMaxTokens, nullptr);
        Verdict v;
        check_rows(call, y, ops::kIqHelperMaxTokens, v);
        check_numeric(bank, call, y, sample_tokens(call.tokens, 16), v);
        report(totals, "prefill N=1000 of 4096", v);
    }
}

// --- Real artifact
// --------------------------------------------------------------------------------

IqExpertCodec artifact_codec(artifact::NumericFormat format) {
    switch (format) {
    case artifact::NumericFormat::GGML_IQ1_M:
        return IqExpertCodec::Iq1M;
    case artifact::NumericFormat::GGML_IQ2_XXS:
        return IqExpertCodec::Iq2Xxs;
    case artifact::NumericFormat::GGML_IQ2_XS:
        return IqExpertCodec::Iq2Xs;
    default:
        throw std::runtime_error("routed expert tensor: not an IQ format");
    }
}

// One layer's routed-expert planes in the artifact.
struct LayerPlanes {
    IqExpertCodecPair pair;
    artifact::PayloadSpan gate_up;
    artifact::PayloadSpan down;
};

LayerPlanes layer_planes(const artifact::Reader& reader, int layer) {
    const auto tensor = [&](const std::string& name) -> const artifact::TensorDescriptor& {
        const artifact::ObjectDescriptor* object = reader.find(name);
        const auto* t =
            object != nullptr ? std::get_if<artifact::TensorDescriptor>(object) : nullptr;
        if (t == nullptr || t->layout != artifact::StorageLayout::IqLaneTilesV1) {
            throw std::runtime_error(name + ": missing or not iq-lane-tiles-v1");
        }
        return *t;
    };
    const std::string prefix = "text/layers/" + std::to_string(layer) + "/routed_experts/";
    const artifact::TensorDescriptor& gate_up = tensor(prefix + "gate_up");
    const artifact::TensorDescriptor& down    = tensor(prefix + "down");
    const IqExpertCodecPair pair{artifact_codec(gate_up.format), artifact_codec(down.format)};
    if (gate_up.bytes != static_cast<std::uint64_t>(ops::kIqCoreExpertsPerLayer) *
                             ops::iq_gate_up_plane_bytes(pair.gate_up) ||
        down.bytes != static_cast<std::uint64_t>(ops::kIqCoreExpertsPerLayer) *
                          ops::iq_down_plane_bytes(pair.down)) {
        throw std::runtime_error(prefix + ": plane bytes differ from the record contract");
    }
    return {pair, reader.payload(gate_up), reader.payload(down)};
}

// Expert d of the bank is artifact expert 24 d + 7 (spread over the 192).
ExpertSource artifact_experts(const LayerPlanes& planes) {
    return [&planes](int d, test::iq_record::Expert& expert, std::vector<std::uint8_t>& record) {
        const std::size_t e = static_cast<std::size_t>(24 * d + 7);
        const auto gate_up_bytes =
            static_cast<std::size_t>(ops::iq_gate_up_plane_bytes(planes.pair.gate_up));
        const auto down_bytes =
            static_cast<std::size_t>(ops::iq_down_plane_bytes(planes.pair.down));
        record.resize(gate_up_bytes + down_bytes);
        std::memcpy(record.data(), planes.gate_up.data.data() + e * gate_up_bytes, gate_up_bytes);
        std::memcpy(record.data() + gate_up_bytes, planes.down.data.data() + e * down_bytes,
                    down_bytes);
        expert = test::iq_record::unpack_record(planes.pair, record.data());
        if (test::iq_record::pack_record(expert) != record) {
            throw std::runtime_error("artifact expert " + std::to_string(e) +
                                     ": record does not repack exactly");
        }
    };
}

// Decode, verification and prefill extents over one real layer.
void run_artifact_layer(const artifact::Reader& reader, int layer, Totals& totals,
                        const MappedFlag* flag) {
    const LayerPlanes planes = layer_planes(reader, layer);
    const std::string name   = "layer " + std::to_string(layer) + " " +
                               codec_name(planes.pair.gate_up) + "/" + codec_name(planes.pair.down);
    std::printf("%s\n", name.c_str());
    const auto seed = static_cast<std::uint64_t>(layer) + 1;
    const Bank bank = make_bank(planes.pair, seed, artifact_experts(planes));
    std::mt19937_64 rng(seed ^ 0xA77ULL);
    std::array<bool, kExperts> owned{};
    owned.fill(true);
    for (const int n : {1, 3, 8, 48, ops::kIqHelperMaxTokens}) {
        DeviceCall dev(n);
        Call call;
        call.tokens = n;
        fill_activations(call, rng);
        fill_random_routes(call, rng, owned);
        const std::vector<std::uint16_t> y = run(bank, dev, call, n, flag);
        Verdict v;
        check_rows(call, y, n, v);
        check_numeric(bank, call, y, sample_tokens(n, 24), v);
        report(totals, name + " routed N=" + std::to_string(n), v);
    }
    std::array<int, kRoutes> fixed{};
    for (int j = 0; j < kRoutes; ++j) { fixed[j] = 31 * j + 5; }
    DeviceCall wide(kWideTokens);
    for (const int t : {1, 2, 3, 7, 8, 9, 32, 33, 64}) {
        DeviceCall dev(t);
        Call call;
        call.tokens = t;
        fill_activations(call, rng);
        fill_uniform_routes(call, rng, fixed);
        const std::vector<std::uint16_t> y = run(bank, dev, call, t, nullptr);
        Verdict v;
        check_rows(call, y, t, v);
        check_numeric(bank, call, y, sample_tokens(t, 12), v);
        report(totals, name + " per-expert T=" + std::to_string(t), v);
        if (t > 8) {
            const std::vector<std::uint16_t> yw = run(bank, wide, call, kWideTokens, nullptr);
            Verdict vw;
            check_rows(call, yw, kWideTokens, vw);
            check_numeric(bank, call, yw, sample_tokens(t, 12), vw);
            report(totals, name + " per-expert T=" + std::to_string(t) + " of 128", vw);
        }
    }
}

// Pairs of the first codecs with gfx1201 kernels, as many as a pack may use. The routed first six
// use every one of them in both projections, each with a different codec in the other.
constexpr auto kMixedPairs = [] {
    std::array<IqExpertCodec, ops::kIqPackCodecs> codecs{};
    std::size_t count = 0;
    for (std::size_t c = 0; c < ops::kIqExpertCodecCount && count < codecs.size(); ++c) {
        if (ops::kIqHelperCodecs[c]) { codecs[count++] = static_cast<IqExpertCodec>(c); }
    }
    std::array<IqExpertCodecPair, kDistinct> pairs{};
    for (std::size_t d = 0; d < pairs.size(); ++d) {
        pairs[d] = {codecs[d % count], codecs[(d + 1) % count]};
    }
    return pairs;
}();

constexpr auto i1 = IqExpertCodec::Iq1M;
constexpr auto i2 = IqExpertCodec::Iq2Xxs;
constexpr auto i3 = IqExpertCodec::Iq2Xs;
constexpr auto m4 = IqExpertCodec::Mxfp4;
constexpr auto b3 = IqExpertCodec::Mxb3;
constexpr auto v4 = IqExpertCodec::Vq4b6;
constexpr auto v7 = IqExpertCodec::Vq4b7;

// MXFP4 in either plane beside every GGUF codec in the other.
constexpr std::array<IqExpertCodecPair, kDistinct> kMxfp4MixedPairs{{
    {m4, i3},
    {i3, m4},
    {i1, m4},
    {m4, i1},
    {m4, m4},
    {i2, m4},
    {i3, i3},
    {m4, i2},
}};

// MXB3 in either plane beside another codec in the other. The calls route to the first six
// records; the last two only widen the launch bounds, so they leave buckets without items.
constexpr std::array<IqExpertCodecPair, kDistinct> kMxb3MixedPairs{{
    {b3, i3},
    {i3, b3},
    {m4, b3},
    {b3, m4},
    {b3, b3},
    {i1, b3},
    {b3, i1},
    {i2, i2},
}};

// VQ4B6 in either plane beside another codec in the other, as for MXB3.
constexpr std::array<IqExpertCodecPair, kDistinct> kVq4b6MixedPairs{{
    {v4, i3},
    {i3, v4},
    {m4, v4},
    {v4, b3},
    {v4, v4},
    {i1, v4},
    {v4, i1},
    {i2, i2},
}};

// VQ4B6 gate|up beside downs of IQ1_M, IQ2_XXS and VQ4B6, as in a pack that keeps low-bit downs.
constexpr std::array<IqExpertCodecPair, kDistinct> kVq4b6DownPairs{{
    {v4, i1},
    {v4, i2},
    {v4, v4},
    {v4, i2},
    {v4, i1},
    {v4, i1},
    {b3, b3},
    {i3, i3},
}};

// VQ4B7 beside the five other codecs of a pack that has it in place of IQ2_XXS.
constexpr std::array<IqExpertCodecPair, kDistinct> kVq4b7MixedPairs{{
    {v7, i3},
    {i3, v7},
    {m4, v7},
    {v7, b3},
    {v7, v4},
    {i1, v7},
    {v7, v7},
    {v4, i1},
}};

// --- Lane decode ---------------------------------------------------------------------------

// What the Op's Column of a register-decoded codec holds of one chunk: weight[ib][s][0..1] are the
// lane's int8 weights of group 2 s + kh, bytes in the order 0, 2, 4, 6, 1, 3, 5, 7 (VQ4: in
// natural order), and scale[ib] their scale in the row.
struct LaneDecode {
    std::uint32_t weight[8][2][2];
    float scale[8];
};

// One wave per chunk.
__global__ void decode_mxfp4_lanes(const std::uint8_t* chunks, LaneDecode* out) {
    namespace mxfp4   = ops::iq::mxfp4;
    const int lane    = static_cast<int>(threadIdx.x);
    const int g       = lane & 7;
    const int r       = (lane >> 3) & 1;
    const auto* chunk = chunks + static_cast<std::size_t>(blockIdx.x) * ops::iq::Mxfp4Chunk::kBytes;
    mxfp4::Raw raw;
    for (int j = 0; j < mxfp4::kCodeStreams; ++j) {
        const auto* words =
            reinterpret_cast<const std::uint32_t*>(chunk + mxfp4::code_offset(g, r, lane >> 4, j));
        for (int i = 0; i < 4; ++i) { raw.code[j][i] = words[i]; }
    }
    const auto* scales = reinterpret_cast<const std::uint32_t*>(chunk + mxfp4::scale_offset(g, r));
    raw.scale[0]       = scales[0];
    raw.scale[1]       = scales[1];
    const auto rows    = mxfp4::exchange(raw);
    auto& result       = out[32 * static_cast<std::size_t>(blockIdx.x) + lane];
    for (int ib = 0; ib < 8; ++ib) {
        for (int s = 0; s < 2; ++s) {
            mxfp4::decode_word(rows.code[s][ib], result.weight[ib][s][0], result.weight[ib][s][1]);
        }
        result.scale[ib] = mxfp4::sub_scale(rows.scale, ib);
    }
}

// One wave per chunk.
__global__ void decode_mxb3_lanes(const std::uint8_t* chunks, LaneDecode* out) {
    namespace mxb3 = ops::iq::mxb3;
    __shared__ mxb3::Book books[64];
    const int lane = static_cast<int>(threadIdx.x);
    for (int b = lane; b < 64; b += 32) {
        const std::uint64_t entries = ops::iq::kMxb3Books[b];
        books[b] = {static_cast<std::uint32_t>(entries), static_cast<std::uint32_t>(entries >> 32)};
    }
    __syncthreads();
    const int g       = lane & 7;
    const int r       = (lane >> 3) & 1;
    const auto* chunk = chunks + static_cast<std::size_t>(blockIdx.x) * ops::iq::Mxb3Chunk::kBytes;
    mxb3::Raw raw;
    for (int u = 0; u < mxb3::kCodeStreams; ++u) {
        const auto* words =
            reinterpret_cast<const std::uint32_t*>(chunk + mxb3::code_offset(g, r, lane >> 4, u));
        for (int i = 0; i < 4; ++i) { raw.code[u][i] = words[i]; }
    }
    const auto* descriptors =
        reinterpret_cast<const std::uint32_t*>(chunk + mxb3::descriptor_offset(g, r));
    raw.descriptors[0] = descriptors[0];
    raw.descriptors[1] = descriptors[1];
    raw.bases          = *reinterpret_cast<const std::uint16_t*>(chunk + mxb3::base_offset(g));
    const auto rows    = mxb3::exchange(raw, r);
    auto& result       = out[32 * static_cast<std::size_t>(blockIdx.x) + lane];
    for (int ib = 0; ib < 8; ++ib) {
        const auto book = books[mxb3::book_index(rows.descriptors, ib)];
        for (int s = 0; s < 2; ++s) {
            mxb3::decode_word(book, mxb3::code_word(rows.code[s][ib >> 2], ib & 3),
                              result.weight[ib][s][0], result.weight[ib][s][1]);
        }
        result.scale[ib] =
            static_cast<float>(1 << mxb3::level_shift(rows.descriptors, ib)) * rows.d8;
    }
}

// The books of the VQ4 lane checks: random words, the same on both sides.
__host__ __device__ std::uint32_t check_book_word(std::uint32_t i) {
    std::uint32_t z = (i + 1) * 0x9E3779B9U;
    z               = (z ^ (z >> 16)) * 0x85EBCA6BU;
    return z ^ (z >> 13);
}

// One wave per chunk.
template <int Bits>
__global__ void decode_vq4_lanes(const std::uint8_t* chunks, LaneDecode* out) {
    namespace vq4 = ops::iq::vq4;
    __shared__ std::uint32_t table[vq4::kTableWords];
    const int lane = static_cast<int>(threadIdx.x);
    for (int i = lane; i < vq4::kBookWords; i += 32) {
        vq4::store_entry<Bits>(table, i, check_book_word(static_cast<std::uint32_t>(i)));
    }
    __syncthreads();
    const int g  = lane & 7;
    const int r  = (lane >> 3) & 1;
    const int kh = lane >> 4;
    const auto* chunk =
        chunks + static_cast<std::size_t>(blockIdx.x) * vq4::Format<Bits>::Chunk::kBytes;
    const auto* low =
        reinterpret_cast<const std::uint32_t*>(chunk + vq4::code_low_offset(g, r, kh));
    const auto* high =
        reinterpret_cast<const std::uint32_t*>(chunk + vq4::code_high_offset<Bits>(g, r, kh));
    const auto* descriptors =
        reinterpret_cast<const std::uint32_t*>(chunk + vq4::descriptor_offset<Bits>(g, r));
    vq4::Raw<Bits> raw;
    for (int i = 0; i < 2; ++i) {
        raw.code[0][i]     = low[i];
        raw.code[1][i]     = low[2 + i];
        raw.code[2][i]     = high[i];
        raw.descriptors[i] = descriptors[i];
    }
    raw.tail = 0;
    if constexpr (Bits == 7) {
        raw.tail =
            *reinterpret_cast<const std::uint32_t*>(chunk + vq4::code_tail_offset<Bits>(g, r, kh));
    }
    raw.bases       = *reinterpret_cast<const std::uint16_t*>(chunk + vq4::base_offset<Bits>(g));
    const auto rows = vq4::exchange(raw, r);
    auto& result    = out[32 * static_cast<std::size_t>(blockIdx.x) + lane];
    for (int ib = 0; ib < 8; ++ib) {
        const auto book = vq4::book_offset<Bits>(rows.descriptors, ib);
        for (int i = 0; i < 4; ++i) {
            result.weight[ib][i / 2][i % 2] =
                table[vq4::entry_offset<Bits>(rows.code[i / 2], 2 * ib + i % 2, book) / 4];
            if constexpr (Bits == 7) {
                result.weight[ib][i / 2][i % 2] ^= vq4::second_twin_mask(rows.descriptors, ib);
            }
        }
        result.scale[ib] = static_cast<float>(vq4::level<Bits>(rows.descriptors, ib)) * rows.d8;
    }
}

// Every weight of random chunks with scale words over the codec's whole admitted range (MXFP4:
// eight per segment in [0, 252]; MXB3: one base word in [8, 252]; VQ4: any base byte), decoded by
// the gfx1201 instructions the Op uses, against the format's reference: exact.
void check_lanes(Totals& totals, IqExpertCodec codec,
                 void (*kernel)(const std::uint8_t*, LaneDecode*)) {
    constexpr int kChunks = 256;
    constexpr int kRows   = test::iq_record::kTileRows;
    constexpr int kK      = test::iq_record::kSuperK;
    const auto block      = static_cast<std::size_t>(test::iq_record::block_bytes(codec));
    std::mt19937_64 rng(1221);
    std::vector<std::uint8_t> blocks(kRows * block);
    const auto chunk_bytes = static_cast<std::size_t>(ops::iq_expert_chunk_bytes(codec));
    std::vector<std::uint8_t> chunks(kChunks * chunk_bytes);
    std::vector<double> weights(std::size_t{kChunks} * kRows * kK);
    std::uniform_int_distribution<int> any_scale(codec == b3 ? 8 : 0,
                                                 codec == v4 || codec == v7 ? 255 : 252);
    const int scale_words = codec == m4 ? 8 : 1;
    std::array<std::uint32_t, ops::iq::vq4::kBookWords> books{};
    for (std::uint32_t i = 0; i < books.size(); ++i) { books[i] = check_book_word(i); }
    for (int q = 0; q < kChunks; ++q) {
        const std::uint8_t* rows[kRows];
        for (int row = 0; row < kRows; ++row) {
            auto* segment = blocks.data() + static_cast<std::size_t>(row) * block;
            test::iq_record::random_block(codec, rng, segment);
            for (int i = 0; i < scale_words; ++i) {
                segment[i] = static_cast<std::uint8_t>(any_scale(rng));
            }
            rows[row]       = segment;
            double* decoded = weights.data() + (static_cast<std::size_t>(q) * kRows + row) * kK;
            test::iq_record::dequantize_block(codec, segment, decoded,
                                              reinterpret_cast<const std::uint8_t*>(books.data()));
        }
        test::iq_record::pack_chunk(codec, rows,
                                    chunks.data() + static_cast<std::size_t>(q) * chunk_bytes);
    }
    const DeviceBuffer device_chunks(chunks.size());
    device_chunks.upload(chunks.data(), chunks.size());
    std::vector<LaneDecode> lanes(std::size_t{kChunks} * 32);
    const DeviceBuffer device_lanes(lanes.size() * sizeof(LaneDecode));
    const auto* input   = device_chunks.as<std::uint8_t>();
    auto* output        = device_lanes.as<LaneDecode>();
    void* kernel_args[] = {static_cast<void*>(&input), static_cast<void*>(&output)};
    hip_check(hipLaunchKernel(reinterpret_cast<const void*>(kernel), dim3(kChunks), dim3(32),
                              kernel_args, 0, nullptr),
              "lane decode launch");
    hip_check(hipDeviceSynchronize(), "lane decode");
    device_lanes.download(lanes.data(), lanes.size() * sizeof(LaneDecode));
    Verdict v;
    for (std::size_t i = 0; i < lanes.size() * 8 * 16; ++i) {
        const auto wave_lane = i / 128;
        const auto lane      = wave_lane % 32;
        const auto ib        = i / 16 % 8;
        const auto s         = i / 8 % 2;
        const auto byte      = i % 8;
        const auto in_group  = codec == v4 || codec == v7 ? byte : 2 * (byte % 4) + byte / 4;
        const auto k         = 32 * ib + 8 * (2 * s + lane / 16) + in_group;
        const auto word      = lanes[wave_lane].weight[ib][s][byte / 4];
        const auto code =
            static_cast<std::int8_t>(static_cast<std::uint8_t>(word >> (8 * (byte % 4))));
        const double expected = weights[(wave_lane / 32 * kRows + lane % 16) * kK + k];
        if (code * static_cast<double>(lanes[wave_lane].scale[ib]) != expected) {
            fail(v, "chunk " + std::to_string(wave_lane / 32) + " row " +
                        std::to_string(lane % 16) + " weight " + std::to_string(k));
        }
    }
    report(totals, std::string(codec_name(codec)) + " lane decode, exact", v);
}

void run_projection_timing() {
    constexpr IqExpertCodecPair pair{IqExpertCodec::Iq1M, IqExpertCodec::Iq1M};
    constexpr auto width = test::kIqTimingWidth;
    constexpr auto seed  = test::kIqTimingSeed;
    for (const int groups : {1, 2, 3}) {
        const test::IqGraphTiming layout(groups, false);
        const auto bank = make_bank(pair, seed, {}, width, layout.mixed());
        for (const int tokens : {16, 47, 48, 49, 64}) {
            DeviceCall dev(tokens, groups == 1 ? ops::IqExpertSchedule::Homogeneous
                                               : ops::IqExpertSchedule::Mixed);
            for (const bool empty : {false, true}) {
                if (groups == 1 && empty) { continue; }
                std::mt19937_64 rng(seed);
                Call call;
                call.tokens = tokens;
                fill_activations(call, rng);
                fill_uniform_routes(call, rng, {0, 1, 2, 3, 4, 5});
                test::IqGraphTiming timing(groups, empty);
                timing.route(call.experts, ops::kIqHelperInactiveExpert);
                static_cast<void>(run(bank, dev, call, tokens, nullptr, -1, nullptr, &timing));
            }
        }
    }
}

void check_mixed_staged(Totals& totals, const MappedFlag& flag,
                        std::span<const IqExpertCodecPair, kDistinct> pairs,
                        std::initializer_list<int> widths = {224, 320},
                        WideSlots wide                    = WideSlots::Rotated) {
    constexpr auto cap = ops::kIqHelperMaxTokens;
    DeviceCall dev(cap, ops::IqExpertSchedule::Mixed);
    for (const int width : widths) {
        const auto seed = static_cast<std::uint64_t>(width);
        auto bank       = make_bank(pairs.front(), seed, {}, width, pairs, wide);
        std::mt19937_64 rng(seed);
        // Extents 1 to 8 each select their own kernels (item caps 1 to 8).
        for (const int extent : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 47, 48, 49, 96, 97, 4096}) {
            Call call;
            call.tokens = extent;
            fill_activations(call, rng);
            const int e = width - kDistinct;
            fill_uniform_routes(call, rng, {e, e + 4, e + 2, e + 5, e + 1, e + 3});
            for (int t = 1; t < extent; ++t) {
                if (extent == cap && t != extent - 1) {
                    std::fill_n(call.experts.begin() + t * kRoutes + 1, kRoutes - 1,
                                ops::kIqHelperInactiveExpert);
                } else if (t % 4 == 1 && (extent > 8 || width != kExperts)) {
                    // At the wider bank the narrow extents keep every row, so that their items are
                    // as wide as the kernels.
                    std::fill_n(call.experts.begin() + t * kRoutes, kRoutes,
                                ops::kIqHelperInactiveExpert);
                }
            }
            Verdict v;
            const auto empty = run(bank, dev, call, extent, &flag, 0);
            if (!std::ranges::all_of(empty, [](auto bits) { return bits == kSentinel; })) {
                fail(v, "zero-count call altered payload rows");
            }
            const auto y = run(bank, dev, call, extent, &flag);
            check_rows(call, y, extent, v);
            check_numeric(bank, call, y, sample_tokens(extent, 5), v);
            report(totals,
                   "mixed staged E=" + std::to_string(width) + " T=" + std::to_string(extent), v);
            if (extent == 9) {
                // Service can switch to a homogeneous layer immediately after a mixed one.
                // Its completion counter must not inherit a gate or down bucket's item count.
                std::fill(call.experts.begin(), call.experts.end(), ops::kIqHelperInactiveExpert);
                for (int t = 0; t < extent; ++t) { call.experts[t * kRoutes] = e; }
                const ops::IqHelperExpertBank homogeneous{bank.metadata.records, pairs.front(),
                                                          width};
                const auto control = run(bank, dev, call, extent, &flag, -1, &homogeneous);
                Verdict switched;
                check_rows(call, control, extent, switched);
                check_numeric(bank, call, control, sample_tokens(extent, 3), switched);
                report(totals, "homogeneous after mixed E=" + std::to_string(width), switched);
            }
        }
        if (width < kExperts) { continue; }
        // Calls that route one record, so that every other eligible codec has no item: the call must
        // still write the zero rows of the columns without an expert, and signal once.
        for (const int extent : {1, 5, 8, 48}) {
            for (int routed = 0; routed < kDistinct; ++routed) {
                Call call;
                call.tokens = extent;
                fill_activations(call, rng);
                fill_uniform_routes(call, rng, {width - kDistinct + routed, 0, 0, 0, 0, 0});
                for (int t = 0; t < extent; ++t) {
                    const int first = t % 3 == 1 ? 0 : 1;
                    std::fill_n(call.experts.begin() + t * kRoutes + first, kRoutes - first,
                                ops::kIqHelperInactiveExpert);
                }
                const auto y = run(bank, dev, call, extent, &flag);
                Verdict v;
                check_rows(call, y, extent, v);
                check_numeric(bank, call, y, sample_tokens(extent, 3), v);
                report(totals,
                       "mixed one record k=" + std::to_string(routed) +
                           " T=" + std::to_string(extent),
                       v);
            }
        }
        // Random routes over the whole bank: a bucket has more items than the launch has slots, so
        // its workgroups pass from one record to the next, at one column per item and at more.
        std::array<bool, kExperts> owned{};
        owned.fill(true);
        for (const int extent : {4, 8, 48}) {
            Call call;
            call.tokens = extent;
            fill_activations(call, rng);
            fill_random_routes(call, rng, owned);
            const auto y = run(bank, dev, call, extent, &flag);
            Verdict v;
            check_rows(call, y, extent, v);
            check_numeric(bank, call, y, sample_tokens(extent, 8), v);
            report(totals, "mixed routed T=" + std::to_string(extent), v);
        }
    }
}

// Publish a settled request from the host, then exercise the actual HIP import and compute
// paths on either side of the Split48 DMA boundary. No padded record pointers are allocated.
// Grid (65536), 256 threads, 256 patterns each: together every FP32 pattern once. Counts the ones
// whose rounding is not that of the integer formula, which is exact for every non-NaN (tested on
// the CPU, test_bf16_round.cpp), and the NaNs that do not stay one.
__global__ void __launch_bounds__(256) count_rounding_errors(std::uint32_t* wrong) {
    std::uint32_t errors = 0;
    for (std::uint32_t i = 0; i < 256U; ++i) {
        const std::uint32_t bits    = (blockIdx.x << 16) | (threadIdx.x << 8) | i;
        const std::uint32_t rounded = ops::detail::bf16_round_nan(__uint_as_float(bits));
        if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
            errors += (rounded & 0x7FFFU) <= 0x7F80U ? 1U : 0U;
        } else {
            errors += rounded != ((bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16) ? 1U : 0U;
        }
    }
    if (errors != 0) { atomicAdd(wrong, errors); }
}

void check_rounding(Totals& totals) {
    DeviceBuffer wrong(sizeof(std::uint32_t));
    std::uint32_t errors = 0;
    wrong.upload(&errors, sizeof(errors));
    count_rounding_errors<<<65536, 256>>>(wrong.as<std::uint32_t>());
    hip_check(hipGetLastError(), "rounding launch");
    hip_check(hipDeviceSynchronize(), "rounding");
    wrong.download(&errors, sizeof(errors));
    Verdict v;
    if (errors != 0) { fail(v, std::to_string(errors) + " patterns round wrongly"); }
    report(totals, "BF16 rounding of all FP32 patterns", v);
}

// Every output of the tokens in `damaged` is non-finite, every other row equals `clean`.
void check_damage(const std::vector<std::uint16_t>& y, const std::vector<std::uint16_t>& clean,
                  const std::vector<bool>& damaged, Verdict& v) {
    if (std::ranges::none_of(damaged, [](bool d) { return d; })) {
        fail(v, "no token uses the damage");
    }
    for (std::size_t t = 0; t < damaged.size(); ++t) {
        const auto row = std::span(y).subspan(t * kHidden, kHidden);
        if (!damaged[t]) {
            if (!std::ranges::equal(row, std::span(clean).subspan(t * kHidden, kHidden))) {
                fail(v, "undamaged token " + std::to_string(t) + " changed");
            }
            continue;
        }
        const auto finite = std::ranges::count_if(
            row, [](std::uint16_t bits) { return (bits & 0x7F80U) != 0x7F80U; });
        if (finite != 0) {
            fail(v, std::to_string(finite) + " finite outputs of damaged token " +
                        std::to_string(t));
        }
    }
}

// The IQ codecs, whose rows have an FP16 scale: a down plane of any repeated 16-bit NaN or infinity
// has only such weights.
bool half_scales(IqExpertCodec codec) { return codec == i1 || codec == i2 || codec == i3; }

// One bank's damage cases at decode, verification and prefill extents. `mixed` is empty for a
// homogeneous bank.
void check_damaged_bank(Totals& totals, const std::string& name, IqExpertCodecPair pair,
                        std::span<const IqExpertCodecPair> mixed) {
    constexpr int kWidth = 224;
    constexpr std::array kSlots{0, 2, 5}; // the active route slots of every token
    constexpr std::array<std::uint32_t, 6> kWeights{0xFFFFFFFFU, 0x7FFFFFFFU, 0x7FC00000U,
                                                    0xFFC00000U, 0x7F800000U, 0xFF800000U};
    constexpr std::array<std::uint16_t, 5> kScales{0xFFFF, 0x7FFF, 0x7E00, 0x7C00, 0xFC00};
    const Bank bank = make_bank(pair, 7, random_experts(pair, 7), kWidth, mixed);
    // An expert id of each distinct record.
    std::array<int, kDistinct> id{};
    for (int e = 0; e < kWidth; ++e) { id[bank.map[e]] = e; }
    for (const int n : {1, 8, 48, 72, 4096}) {
        std::mt19937_64 rng(static_cast<std::uint64_t>(n));
        DeviceCall dev(n, mixed.empty() ? ops::IqExpertSchedule::Homogeneous
                                        : ops::IqExpertSchedule::Mixed);
        Call call;
        call.tokens = n;
        fill_activations(call, rng);
        call.experts.assign(static_cast<std::size_t>(n) * kRoutes, ops::kIqHelperInactiveExpert);
        call.weights.assign(static_cast<std::size_t>(n) * kRoutes, 0.25F);
        // Token t routes to the distinct records t, t + 1 and t + 2 (mod 8).
        for (int t = 0; t < n; ++t) {
            for (int j = 0; j < static_cast<int>(kSlots.size()); ++j) {
                call.experts[static_cast<std::size_t>(t) * kRoutes + kSlots[j]] =
                    id[(t + j) % kDistinct];
            }
        }
        const auto clean = run(bank, dev, call, n, nullptr);
        std::vector<bool> damaged(static_cast<std::size_t>(n));

        Verdict weights;
        for (int t = 0; t < n; ++t) { damaged[t] = t % 3 == 0; }
        for (const std::uint32_t pattern : kWeights) {
            Call faulty = call;
            for (int t = 0; t < n; t += 3) {
                faulty.weights[static_cast<std::size_t>(t) * kRoutes + kSlots[1]] =
                    std::bit_cast<float>(pattern);
            }
            check_damage(run(bank, dev, faulty, n, nullptr), clean, damaged, weights);
        }
        report(totals, name + " damaged weights N=" + std::to_string(n), weights);

        // The first three records in turn, which token 0 uses, or all eight at the wider extents.
        Verdict scales;
        bool any         = false;
        std::size_t next = 0;
        for (int d = 0; d < std::min(kDistinct, n + 2); ++d) {
            const IqExpertCodecPair codecs = mixed.empty() ? pair : mixed[d];
            const std::size_t down =
                next + static_cast<std::size_t>(ops::iq_gate_up_plane_bytes(codecs.gate_up));
            const auto bytes = static_cast<std::size_t>(ops::iq_down_plane_bytes(codecs.down));
            next += static_cast<std::size_t>(ops::iq_expert_record_bytes(codecs));
            if (!half_scales(codecs.down)) { continue; }
            any = true;
            for (int t = 0; t < n; ++t) {
                damaged[t] = (d - t % kDistinct + kDistinct) % kDistinct <
                             static_cast<int>(kSlots.size());
            }
            std::vector<std::uint8_t> original(bytes);
            bank.records->download(original.data(), bytes, down);
            for (const std::uint16_t pattern : kScales) {
                const std::vector<std::uint16_t> plane(bytes / sizeof(pattern), pattern);
                bank.records->upload(plane.data(), bytes, down);
                check_damage(run(bank, dev, call, n, nullptr), clean, damaged, scales);
            }
            bank.records->upload(original.data(), bytes, down);
        }
        if (any) { report(totals, name + " damaged scales N=" + std::to_string(n), scales); }
        Verdict restored;
        if (run(bank, dev, call, n, nullptr) != clean) {
            fail(restored, "a clean call after damaged ones differs");
        }
        report(totals, name + " clean after damage N=" + std::to_string(n), restored);
    }
}

void check_damaged(Totals& totals) {
    check_rounding(totals);
    for (const auto codec : {i1, i2, i3, m4, b3, v4, v7}) {
        check_damaged_bank(totals, codec_name(codec), {codec, codec}, {});
    }
    for (const auto& pairs : {std::span<const IqExpertCodecPair>{kMixedPairs},
                              std::span<const IqExpertCodecPair>{kVq4b6DownPairs}}) {
        check_damaged_bank(totals, "mixed", pairs.front(), pairs);
    }
}

void check_compact_mailbox(Totals& totals,
                           ops::IqExpertSchedule schedule = ops::IqExpertSchedule::Homogeneous,
                           std::span<const IqExpertCodecPair, kDistinct> pairs = kMixedPairs,
                           std::initializer_list<int> mixed_widths = {224, 320},
                           WideSlots wide = WideSlots::Rotated) {
    constexpr int kCapacity = static_cast<int>(kExpertMailboxDmaTokens);

    struct Packet {
        ExpertWireControl control;
        ExpertWireCancellation cancellation;
        ExpertWireFailure failure, peer_failure;
        ExpertDecodeHeader request, response;
        ExpertHipRoundTimes times;
        alignas(16) std::array<std::int8_t, kCapacity * kHidden> codes;
        alignas(16) std::array<float, kCapacity * kGroups> scales;
        alignas(16) std::array<std::int32_t, kCapacity * kRoutes> ids;
        alignas(16) std::array<float, kCapacity * kRoutes> weights;
        alignas(16) std::array<std::uint16_t, kCapacity * kHidden> partial;
    };

    static_assert(offsetof(Packet, scales) - offsetof(Packet, codes) == kCapacity * kHidden);
    const HipPinnedBuffer storage(sizeof(Packet));
    auto* const host = std::construct_at(static_cast<Packet*>(storage.data()));
    void* mapped     = nullptr;
    hip_check(hipHostGetDevicePointer(&mapped, host, 0), "map compact mailbox packet");
    auto* const alias = static_cast<Packet*>(mapped);
    // The Mapped import uses an agent-scope handoff in VRAM, not in the host packet.
    const HipBuffer import_flag(sizeof(std::uint64_t));
    {
        const HipStream zero;
        hip_zero(import_flag.data(), import_flag.size(), zero);
        zero.synchronize();
    }
    ExpertMailboxView view{};
    view.control               = &alias->control;
    view.cancellation          = &alias->cancellation;
    view.failure               = &alias->failure;
    view.peer_failure          = &alias->peer_failure;
    view.hip_times             = &alias->times;
    view.slots[0]              = {&alias->request,    &alias->response,      alias->codes.data(),
                                  alias->ids.data(),  alias->weights.data(), alias->partial.data(),
                                  host->codes.data(), host->ids.data(),      host->weights.data()};
    view.capacity              = kCapacity;
    view.geometry.layers       = 1;
    view.geometry.routes       = kRoutes;
    view.geometry.scale_bytes  = kGroups * sizeof(float);
    view.geometry.result_bytes = kHidden * sizeof(std::uint16_t);
    view.ring                  = ExpertDecodeRing::Primary;
    constexpr IqExpertCodecPair kPair{IqExpertCodec::Iq2Xxs, IqExpertCodec::Iq1M};
    std::mt19937_64 rng(1214);
    DeviceCall dev(kCapacity, schedule);
    const HipStream stream;
    std::uint64_t next_sequence = 1;
    const bool mixed            = schedule == ops::IqExpertSchedule::Mixed;
    const auto widths = mixed ? std::vector(mixed_widths) : std::vector{193, 201, 257, 309, 320};
    for (const int width : widths) {
        const auto seed     = static_cast<std::uint64_t>(width);
        const Bank bank     = make_bank(kPair, seed, random_experts(kPair, seed), width,
                                        mixed ? std::span<const IqExpertCodecPair>{pairs}
                                              : std::span<const IqExpertCodecPair>{},
                                        wide);
        const auto& records = bank.metadata;

        struct Cell {
            ExpertImportRoute route;
            int extent;
            int tokens;
        };

        constexpr std::array cells{
            Cell{ExpertImportRoute::Split48, kCapacity - 1, 5},
            Cell{ExpertImportRoute::Split48, kCapacity, 5},
            Cell{ExpertImportRoute::Mapped, kCapacity - 1, 5},
            Cell{ExpertImportRoute::Mapped, kCapacity, 5},
            Cell{ExpertImportRoute::Split48, kCapacity - 1, kCapacity - 1},
            Cell{ExpertImportRoute::Split48, kCapacity, kCapacity},
            Cell{ExpertImportRoute::Mapped, kCapacity - 1, kCapacity - 1},
            Cell{ExpertImportRoute::Mapped, kCapacity, kCapacity},
        };
        // Rounds of one or a few requests, whose items have their own caps.
        constexpr std::array narrow_cells{
            Cell{ExpertImportRoute::Split48, 1, 1}, Cell{ExpertImportRoute::Split48, 5, 3},
            Cell{ExpertImportRoute::Split48, 5, 5}, Cell{ExpertImportRoute::Split48, 8, 8},
            Cell{ExpertImportRoute::Mapped, 1, 1},  Cell{ExpertImportRoute::Mapped, 5, 3},
            Cell{ExpertImportRoute::Mapped, 5, 5},  Cell{ExpertImportRoute::Mapped, 8, 8},
        };
        std::vector<Cell> selected(cells.begin(), width == 320 ? cells.end() : cells.begin() + 4);
        if (mixed) { selected.insert(selected.end(), narrow_cells.begin(), narrow_cells.end()); }
        for (const auto& [route, extent, tokens] : selected) {
            view.import_route = route;
            view.import_flags = route == ExpertImportRoute::Mapped
                                    ? static_cast<std::uint64_t*>(import_flag.data())
                                    : nullptr;
            Call call;
            call.tokens = tokens;
            fill_activations(call, rng);
            if (mixed) {
                const int e = width - kDistinct;
                fill_uniform_routes(call, rng, {e, e + 4, e + 2, e + 5, e + 1, e + 3});
            } else if (tokens == extent) {
                // Exercise the multi-batch scale copy and ensure the final live row reaches
                // the highest slot rather than passing on data from the small prefix.
                fill_uniform_routes(call, rng, {191, 0, 7, 31, 129, 190});
                call.experts[static_cast<std::size_t>(tokens - 1) * kRoutes] = width - 1;
            } else {
                fill_uniform_routes(call, rng, {width - 1, 0, 7, 31, 129, 190});
            }
            const auto n             = static_cast<std::uint32_t>(call.tokens);
            const auto t             = static_cast<std::uint32_t>(extent);
            const auto skip_sequence = next_sequence++;
            const auto sequence      = next_sequence++;
            host->control            = {.sequence = sequence, .tokens = t, .first_tokens = 0};
            std::ranges::copy(call.codes, host->codes.begin());
            std::ranges::copy(call.scales, host->scales.begin());
            std::ranges::copy(call.experts, host->ids.begin());
            std::ranges::copy(call.weights, host->weights.begin());
            host->partial.fill(kSentinel);
            const auto word = expert_decode_word(sequence, 0, ExpertDecodeStatus::Work, t, n);
            __atomic_store_n(&host->request.word, word, __ATOMIC_RELEASE);
            const ops::IqHelperDecodeStaging staging{
                dev.codes.as<std::int8_t>(), dev.experts.as<std::int32_t>(),
                dev.weights.as<float>(), dev.tokens.as<std::uint32_t>(),
                dev.signal_value.as<std::uint64_t>()};
            const auto enqueue = [&] {
                if (extent < kCapacity) {
                    ops::iq_clamped_experts_mailbox(view, 0, t, staging, records, dev.workspace,
                                                    stream);
                } else {
                    expert_mailbox_hip_import(view, 0, staging.codes, dev.scales.as<float>(),
                                              staging.ids, staging.weights, staging.count,
                                              staging.publication, t, stream);
                    ops::iq_clamped_experts_helper(
                        {.tokens     = dev.tokens.as<std::int32_t>(),
                         .max_tokens = extent,
                         .x          = {staging.codes, dev.scales.as<float>()},
                         .routes     = {staging.ids, staging.weights},
                         .bank       = records,
                         .y          = alias->partial.data(),
                         .completion = {&alias->response.word, staging.publication}},
                        dev.workspace, static_cast<hipStream_t>(stream.get()));
                }
            };
            std::optional<HipGraph> graph;
            try {
                if (mixed) {
                    graph.emplace(stream);
                    enqueue();
                    graph->instantiate();
                    host->control.sequence = skip_sequence;
                    const auto skip =
                        expert_decode_word(skip_sequence, 0, ExpertDecodeStatus::Skip, t, 0);
                    __atomic_store_n(&host->request.word, skip, __ATOMIC_RELEASE);
                    graph->launch(stream);
                    stream.synchronize();
                    if (__atomic_load_n(&host->response.word, __ATOMIC_ACQUIRE) != skip ||
                        !std::ranges::all_of(host->partial,
                                             [](auto bits) { return bits == kSentinel; })) {
                        throw std::runtime_error("mixed Skip altered payload or response status");
                    }
                    host->control.sequence = sequence;
                    __atomic_store_n(&host->request.word, word, __ATOMIC_RELEASE);
                    graph->launch(stream);
                } else {
                    enqueue();
                }
            } catch (...) {
                stream.synchronize();
                throw;
            }
            stream.synchronize();
            if (__atomic_load_n(&host->response.word, __ATOMIC_ACQUIRE) != word ||
                host->failure.code != ExpertWireError::None) {
                throw std::runtime_error("compact IQ packet did not complete");
            }
            const std::vector<std::uint16_t> y(host->partial.begin(), host->partial.end());
            Verdict v;
            check_rows(call, y, kCapacity, v);
            check_numeric(bank, call, y, sample_tokens(call.tokens, call.tokens), v);
            const std::string path = route == ExpertImportRoute::Split48 ? "Split48" : "Mapped";
            report(totals,
                   path + " width=" + std::to_string(width) + " T=" + std::to_string(t) +
                       " live=" + std::to_string(n),
                   v);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const bool real     = argc > 1 && std::string(argv[1]) == "--real";
        const char* weights = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS");
        if (real && (weights == nullptr || *weights == '\0')) {
            std::printf("SKIP: NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS is not set\n");
            return kSkip;
        }
        int count = 0;
        if (hipGetDeviceCount(&count) != hipSuccess) { count = 0; }
        int device = -1;
        for (int i = 0; i < count && device < 0; ++i) {
            hipDeviceProp_t prop{};
            hip_check(hipGetDeviceProperties(&prop, i), "hipGetDeviceProperties");
            if (std::string(prop.gcnArchName).rfind("gfx1201", 0) == 0) { device = i; }
        }
        if (device < 0) {
            std::printf("SKIP: no gfx1201 device\n");
            return kSkip;
        }
        hip_check(hipSetDevice(device), "hipSetDevice");
        if (argc > 1 && std::string_view(argv[1]) == "--mixed-speed") {
            run_projection_timing();
            return 0;
        }
        MappedFlag flag;
        hip_check(hipHostMalloc(reinterpret_cast<void**>(&flag.host), sizeof(std::uint64_t),
                                hipHostMallocMapped),
                  "hipHostMalloc");
        hip_check(hipHostGetDevicePointer(reinterpret_cast<void**>(&flag.device), flag.host, 0),
                  "hipHostGetDevicePointer");

        // The GGUF's eight layer codec pairs.
        const IqExpertCodecPair pairs[] = {
            {IqExpertCodec::Iq1M, IqExpertCodec::Iq1M},
            {IqExpertCodec::Iq1M, IqExpertCodec::Iq2Xxs},
            {IqExpertCodec::Iq2Xxs, IqExpertCodec::Iq1M},
            {IqExpertCodec::Iq2Xxs, IqExpertCodec::Iq2Xxs},
            {IqExpertCodec::Iq2Xs, IqExpertCodec::Iq1M},
            {IqExpertCodec::Iq2Xxs, IqExpertCodec::Iq2Xs},
            {IqExpertCodec::Iq2Xs, IqExpertCodec::Iq2Xxs},
            {IqExpertCodec::Iq2Xs, IqExpertCodec::Iq2Xs},
        };
        Totals totals;
        if (argc > 1 && std::string_view(argv[1]) == "--mixed") {
            check_mixed_staged(totals, flag, kMixedPairs);
            check_mixed_staged(totals, flag, kMixedPairs, {kExperts}, WideSlots::Canonical);
            check_compact_mailbox(totals, ops::IqExpertSchedule::Mixed);
            check_compact_mailbox(totals, ops::IqExpertSchedule::Mixed, kMixedPairs, {kExperts},
                                  WideSlots::Canonical);
        } else if (argc > 1 && std::string_view(argv[1]) == "--damaged") {
            check_damaged(totals);
        } else if (argc > 1 && std::string_view(argv[1]) == "--narrow") {
            // Banks with fewer experts than the cal1 core, every codec in both planes.
            for (const auto mixed_pairs : {std::span{kMixedPairs}, std::span{kMxfp4MixedPairs},
                                           std::span{kMxb3MixedPairs},
                                           std::span{kVq4b6MixedPairs}}) {
                check_mixed_staged(totals, flag, mixed_pairs, {14, 129, 191});
            }
            check_compact_mailbox(totals, ops::IqExpertSchedule::Mixed, kMxb3MixedPairs,
                                  {129, 191});
        } else if (argc > 1 && std::string_view(argv[1]) == "--vq4b6-downs") {
            check_mixed_staged(totals, flag, kVq4b6DownPairs, {129, 224, 320});
            check_compact_mailbox(totals, ops::IqExpertSchedule::Mixed, kVq4b6DownPairs);
        } else if (argc > 1 && std::string_view(argv[1]) == "--mxfp4") {
            // MXFP4 in one or both planes, homogeneous and in mixed packets with the GGUF codecs.
            check_lanes(totals, m4, &decode_mxfp4_lanes);
            std::uint64_t seed = 20261221;
            for (const IqExpertCodecPair& pair :
                 {IqExpertCodecPair{m4, m4}, IqExpertCodecPair{m4, i3},
                  IqExpertCodecPair{i1, m4}}) {
                run_pair(pair, seed++, totals, &flag);
            }
            check_mixed_staged(totals, flag, kMxfp4MixedPairs);
            check_compact_mailbox(totals, ops::IqExpertSchedule::Mixed, kMxfp4MixedPairs);
        } else if (argc > 1 && (std::string_view(argv[1]) == "--mxb3" ||
                                std::string_view(argv[1]) == "--vq4b6" ||
                                std::string_view(argv[1]) == "--vq4b7")) {
            // MXB3, VQ4B6 or VQ4B7 in one or both planes, homogeneous and in mixed packets with
            // other codecs; a second argument runs one part. Every VQ4 plane has its own books.
            const std::string_view name = argv[1];
            const auto codec            = name == "--vq4b7" ? v7 : name == "--vq4b6" ? v4 : b3;
            const auto& mixed_pairs     = codec == v7   ? kVq4b7MixedPairs
                                          : codec == v4 ? kVq4b6MixedPairs
                                                        : kMxb3MixedPairs;
            const std::string_view part = argc > 2 ? argv[2] : "all";
            if (part != "all" && part != "lanes" && part != "pairs" && part != "mixed") {
                throw std::invalid_argument("--mxb3|--vq4b6|--vq4b7 [lanes|pairs|mixed]");
            }
            if (part == "all" || part == "lanes") {
                check_lanes(totals, codec,
                            codec == v7   ? &decode_vq4_lanes<7>
                            : codec == v4 ? &decode_vq4_lanes<6>
                                          : &decode_mxb3_lanes);
            }
            if (part == "all" || part == "mixed") {
                check_mixed_staged(totals, flag, mixed_pairs);
                check_compact_mailbox(totals, ops::IqExpertSchedule::Mixed, mixed_pairs);
            }
            if (part == "all" || part == "pairs") {
                std::uint64_t seed = 20261222;
                for (const IqExpertCodecPair& pair :
                     {IqExpertCodecPair{codec, codec}, IqExpertCodecPair{codec, i3},
                      IqExpertCodecPair{i1, codec}}) {
                    run_pair(pair, seed++, totals, &flag);
                }
            }
        } else if (real) {
            const artifact::Reader reader{std::filesystem::path(weights)};
            // One layer of each codec pair, in the order of pairs[].
            for (const int layer : {0, 7, 11, 10, 17, 23, 38, 39}) {
                run_artifact_layer(reader, layer, totals, &flag);
            }
        } else if (argc > 1) {
            throw std::invalid_argument(std::string("unknown argument ") + argv[1]);
        } else {
            check_compact_mailbox(totals);
            std::uint64_t seed = 20261129;
            for (const IqExpertCodecPair& pair : pairs) { run_pair(pair, seed++, totals, &flag); }
        }
        static_cast<void>(hipHostFree(flag.host));
        std::printf("%d cases, %d failed\n", totals.cases, totals.failures);
        return totals.failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
