// iq_clamped_experts_helper throughput on the R9700: per call, the time and the percent of
// 640 GB/s that its distinct record bytes take at that time, in two forms (each the median of
// kRepeats timings of kIterations calls):
//   call     one graph launch per call (the Op's three launches captured as one HIP graph);
//   chained  kIterations calls captured in one graph, so host launch overhead is excluded and
//            only the device's work and kernel boundaries remain; also its integer TOPS (two
//            operations per weight per active route entry).
//
// One layer bank holds 192 distinct records of the codec pair. Code bytes are pseudorandom;
// the FP16 scales are finite so the exact check compares meaningful partials. Each timed call uses
// one of kRouteSets route sets naming different experts, rotating between calls, so neither the L2
// nor the 64 MiB last-level cache carries a call's records into the next. Routing modes:
//   uniform  E experts (--experts, default 6) at exactly T columns each: N = T tokens all route
//            slots 0..E-1 to the set's E experts (one layer at per-expert T).
//   routed   router-like decode or verification rounds: N = T tokens, six distinct experts per
//            token by Zipf-like popularity, the helper owning --owned percent of the experts (the
//            other entries inactive).
//
// --mailbox compares separate and fused import on the same host-mapped packets, with exact
// partial and response-word comparison followed by chained ABBA timing. --mailbox-repeat uses
// four blocks in alternating ABBA and BAAB order with 20 samples per leg. Requests are published
// before the graph runs; this measures the helper's work, not the wait for the NVIDIA producer.
//
// --launch-cost times one fixed set of routes to homogeneous records under three schedules: the
// homogeneous one, the mixed one with a single bucket per projection, and the mixed one with a
// second, never routed bucket (another codec) per projection. The records read are the same, so
// the differences are what a layer pays for the mixed schedule and for an extra codec.
//
// --format-cost times calls whose experts have one, two and three of the codecs of --pairs
// (format_cost); --format-cost-uneven gives every codec but the first of a call one expert. Both
// take --tokens for the columns of a call (default 5).
//
// --mixed runs the calls under the mixed schedule, the one the server uses for a layer with several
// codecs, with one bucket per projection. --digest replaces the timing by a hash of each route set's
// output, so that two builds can be compared bit for bit: the records, activations and routes depend
// only on the arguments. With --format-cost it takes random routes (digest_routes).
//
//   ninfer_iq_clamped_experts_helper_bench [--pairs iq1_m/iq1_m,iq2_xxs/iq2_xxs,...]
//       [--mode uniform|routed] [--experts E] [--owned P] [--tokens T ...]
//       [--mailbox|--mailbox-repeat|--launch-cost|--format-cost|--format-cost-uneven]
//       [--mixed] [--digest]
#include "ninfer/ops/iq_clamped_experts_helper.h"

#include "core/expert_mailbox.h"
#include "ops/kernel/iq_expert_common.h"
#include "ops/r9700/iq_clamped_experts_mailbox.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::ops;

constexpr int kRouteSets    = 8;
constexpr int kIterations   = 48;
constexpr int kWarmupRounds = 3;
constexpr int kRepeats      = 5;
constexpr double kPeakGbps  = 640.0;
// Integer operations of one route entry (two per multiply-add): gate and up [2304][5120], down
// [5120][2304].
constexpr double kOpsPerEntry = 2.0 * 3.0 * kIqExpertIntermediate * kIqExpertHidden;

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

    void upload(const void* host, std::size_t bytes) const {
        hip_check(hipMemcpy(data_, host, bytes, hipMemcpyHostToDevice), "upload");
    }

private:
    void* data_ = nullptr;
};

// Pseudo-random words (splitmix64 of the index) over `words` U64 of `out`.
__global__ void fill_random(std::uint64_t* out, std::size_t words, std::uint64_t seed) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < words;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        std::uint64_t z = seed + 0x9E3779B97F4A7C15ULL * (i + 1);
        z               = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z               = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        out[i]          = z ^ (z >> 31);
    }
}

// One thread per chunk across all records; each chunk ends in 16 FP16 D scales (four U64s).
// Keep the random sign and mantissa and use an exponent of -6 instead of random special values.
__global__ void bound_record_scales(std::uint8_t* records, std::size_t stride, std::size_t plane,
                                    std::size_t chunks, std::size_t chunk_bytes,
                                    std::size_t d_offset) {
    const std::size_t idx = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (idx >= chunks * kIqExpertsPerLayer) { return; }
    const auto addr = idx / chunks * stride + plane + idx % chunks * chunk_bytes + d_offset;
    auto* const d   = reinterpret_cast<std::uint64_t*>(records + addr);
    for (int i = 0; i < 4; ++i) { d[i] = (d[i] & 0x83FF83FF83FF83FFULL) | 0x2400240024002400ULL; }
}

// The same for the codecs with power-of-two scales, whose chunks end in one-byte exponent words
// (128 UE8M0 scales of MXFP4, 16 base words of MXB3 and the VQ4 codecs): `words` U64s of them, set to 121 ..
// 124, which also keeps out the words the formats do not admit. The VQ4 books stay random bytes.
__global__ void bound_exponent_words(std::uint8_t* records, std::size_t stride, std::size_t plane,
                                     std::size_t chunks, std::size_t chunk_bytes,
                                     std::size_t offset, int words) {
    const std::size_t idx = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (idx >= chunks * kIqExpertsPerLayer) { return; }
    const auto addr = idx / chunks * stride + plane + idx % chunks * chunk_bytes + offset;
    auto* const s = reinterpret_cast<std::uint64_t*>(records + addr);
    for (int i = 0; i < words; ++i) {
        s[i] = (s[i] & 0x0303030303030303ULL) + 0x7979797979797979ULL;
    }
}

std::size_t scale_offset(IqExpertCodec codec) {
    switch (codec) {
    case IqExpertCodec::Iq1M:
        return iq::Iq1MChunk::kDOffset;
    case IqExpertCodec::Iq2Xxs:
        return iq::Iq2XxsChunk::kDOffset;
    case IqExpertCodec::Iq2Xs:
        return iq::Iq2XsChunk::kDOffset;
    case IqExpertCodec::Mxfp4:
        return iq::Mxfp4Chunk::kScaleOffset;
    case IqExpertCodec::Mxb3:
        return iq::Mxb3Chunk::kBaseOffset;
    case IqExpertCodec::Vq4b6:
        return iq::Vq4b6Chunk::kBaseOffset;
    case IqExpertCodec::Vq4b7:
        return iq::Vq4b7Chunk::kBaseOffset;
    }
    throw std::invalid_argument("unknown bench codec");
}

IqExpertCodec parse_codec(const std::string& name) {
    for (std::size_t c = 0; c < kIqExpertCodecCount; ++c) {
        if (name == kIqExpertCodecs[c].slug) { return static_cast<IqExpertCodec>(c); }
    }
    throw std::invalid_argument("unknown codec " + name);
}

const char* codec_name(IqExpertCodec codec) {
    switch (codec) {
    case IqExpertCodec::Iq1M: return "IQ1_M";
    case IqExpertCodec::Iq2Xxs: return "IQ2_XXS";
    case IqExpertCodec::Iq2Xs: return "IQ2_XS";
    case IqExpertCodec::Mxfp4: return "MXFP4";
    case IqExpertCodec::Mxb3: return "MXB3";
    case IqExpertCodec::Vq4b6: return "VQ4B6";
    case IqExpertCodec::Vq4b7: return "VQ4B7";
    }
    return "?";
}

// The kIqExpertsPerLayer records of `pair` in `records`, `stride` bytes apart: pseudorandom bytes with
// finite scales.
void fill_records(const DeviceBuffer& records, std::size_t stride, IqExpertCodecPair pair,
                  std::uint64_t seed, hipStream_t stream) {
    fill_random<<<1024, 256, 0, stream>>>(records.as<std::uint64_t>(),
                                         stride * kIqExpertsPerLayer / 8, seed);
    hip_check(hipGetLastError(), "fill_random");
    const auto bound_scales = [&](IqExpertCodec codec, std::size_t plane, std::size_t chunks) {
        constexpr auto kThreads = 256U;
        const auto blocks =
            static_cast<unsigned>((chunks * kIqExpertsPerLayer + kThreads - 1) / kThreads);
        const auto chunk_bytes = static_cast<std::size_t>(iq_expert_chunk_bytes(codec));
        const auto offset      = scale_offset(codec);
        if (codec == IqExpertCodec::Mxfp4 || codec == IqExpertCodec::Mxb3 ||
            codec == IqExpertCodec::Vq4b6 || codec == IqExpertCodec::Vq4b7) {
            bound_exponent_words<<<blocks, kThreads, 0, stream>>>(
                records.as<std::uint8_t>(), stride, plane, chunks, chunk_bytes, offset,
                static_cast<int>((chunk_bytes - offset) / sizeof(std::uint64_t)));
            hip_check(hipGetLastError(), "bound exponent words");
            return;
        }
        bound_record_scales<<<blocks, kThreads, 0, stream>>>(
            records.as<std::uint8_t>(), stride, plane, chunks, chunk_bytes, offset);
        hip_check(hipGetLastError(), "bound record scales");
    };
    bound_scales(pair.gate_up, 0, kIqGateUpTiles * kIqGateUpKb);
    bound_scales(pair.down, static_cast<std::size_t>(iq_gate_up_plane_bytes(pair.gate_up)),
                 kIqDownTiles * kIqDownKb);
}

struct RouteSet {
    std::vector<std::int32_t> experts;
    std::vector<float> weights;
    std::size_t record_bytes = 0; // distinct record bytes the set reads
    std::size_t entries      = 0; // active route entries
};

RouteSet uniform_set(int tokens, int experts, int set, IqExpertCodecPair pair) {
    RouteSet r;
    r.experts.assign(static_cast<std::size_t>(tokens) * kIqExpertRoutesPerToken, kIqHelperInactiveExpert);
    r.weights.assign(r.experts.size(), 0.25F);
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < experts; ++j) {
            r.experts[static_cast<std::size_t>(t) * kIqExpertRoutesPerToken + j] =
                (set * experts + j) % kIqExpertsPerLayer;
        }
    }
    r.record_bytes = static_cast<std::size_t>(experts) * static_cast<std::size_t>(iq_expert_record_bytes(pair));
    r.entries      = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(experts);
    return r;
}

RouteSet routed_set(int tokens, int owned_percent, std::mt19937_64& rng, IqExpertCodecPair pair) {
    RouteSet r;
    std::vector<double> popularity(kIqExpertsPerLayer);
    std::vector<int> rank(kIqExpertsPerLayer);
    std::iota(rank.begin(), rank.end(), 0);
    std::shuffle(rank.begin(), rank.end(), rng);
    for (int e = 0; e < kIqExpertsPerLayer; ++e) { popularity[e] = 1.0 / (rank[e] + 4.0); }
    std::vector<bool> owned(kIqExpertsPerLayer);
    for (int e = 0; e < kIqExpertsPerLayer; ++e) {
        owned[e] = std::uniform_int_distribution<int>(0, 99)(rng) < owned_percent;
    }
    std::set<int> distinct;
    for (int t = 0; t < tokens; ++t) {
        std::vector<double> p = popularity;
        for (int j = 0; j < kIqExpertRoutesPerToken; ++j) {
            std::discrete_distribution<int> pick(p.begin(), p.end());
            const int e = pick(rng);
            p[e]        = 0.0;
            r.experts.push_back(owned[e] ? e : kIqHelperInactiveExpert);
            r.weights.push_back(static_cast<float>(j + 1) / 21.0F);
            if (owned[e]) {
                distinct.insert(e);
                ++r.entries;
            }
        }
    }
    r.record_bytes = distinct.size() * static_cast<std::size_t>(iq_expert_record_bytes(pair));
    return r;
}

// A HIP-owned mapped region stands in for the CUDA-owned mapping: both legs read the same
// payload and use the production request acquire, staging and completion code. Only the
// setup/checks touch the host alias, with the HIP stream idle.
class DecodePackets {
public:
    explicit DecodePackets(std::uint32_t tokens)
        : tokens_(tokens), route_stride_((tokens * kRoutesBytes + 15) / 16 * 16),
          result_bytes_(tokens * kResultBytes),
          slot_bytes_(tokens * (kExpertActivationBytes + kScaleBytes) + 2 * route_stride_ +
                      result_bytes_),
          memory_(sizeof(Control) + kRouteSets * slot_bytes_) {
        void* alias = nullptr;
        hip_check(hipHostGetDevicePointer(&alias, memory_.data(), 0), "mailbox bench alias");
        host_              = std::construct_at(static_cast<Control*>(memory_.data()));
        auto* const device = static_cast<Control*>(alias);
        host_->round       = {.sequence = kSequence, .tokens = tokens, .first_tokens = 0};
        view_.control      = &device->round;
        view_.cancellation = &device->cancel;
        view_.failure      = &device->failure;
        view_.peer_failure = &device->peer_failure;
        view_.hip_times    = &device->times;
        view_.geometry     = {.layers       = kRouteSets,
                              .routes       = kIqExpertRoutesPerToken,
                              .scale_bytes  = kScaleBytes,
                              .result_bytes = kResultBytes};
        view_.capacity     = tokens;
        view_.ring         = ExpertDecodeRing::Primary;
        for (std::uint32_t s = 0; s < kRouteSets; ++s) {
            auto* const base = payload(device, s);
            auto* const ids  = base + tokens * (kExpertActivationBytes + kScaleBytes);
            view_.slots[s]   = {.request     = &device->request[s],
                                .response    = &device->response[s],
                                .activations = base,
                                .ids         = ids,
                                .weights     = ids + route_stride_,
                                .partial     = ids + 2 * route_stride_};
        }
    }

    [[nodiscard]] const ExpertMailboxView& view() const { return view_; }

    void fill(std::uint32_t s, const RouteSet& routes, const void* codes,
              const std::vector<float>& scales, std::uint32_t compact) const {
        auto* const base = payload(host_, s);
        auto* const ids  = base + tokens_ * (kExpertActivationBytes + kScaleBytes);
        std::memcpy(base, codes, tokens_ * kExpertActivationBytes);
        std::memcpy(expert_slot_scales(base, tokens_), scales.data(), tokens_ * kScaleBytes);
        std::memcpy(ids, routes.experts.data(), tokens_ * kRoutesBytes);
        std::memcpy(ids + route_stride_, routes.weights.data(), tokens_ * kRoutesBytes);
        host_->request[s].word = expert_decode_word(
            kSequence, s, compact == 0 ? ExpertDecodeStatus::Skip : ExpertDecodeStatus::Work,
            tokens_, compact);
    }

    void clear_response(std::uint32_t s) const {
        host_->response[s].word = 0;
        std::memset(result(s), 0xA5, result_bytes_);
    }

    [[nodiscard]] std::vector<std::byte> read_response(std::uint32_t s) const {
        if (host_->response[s].word != host_->request[s].word ||
            host_->failure.code != ExpertWireError::None) {
            throw std::runtime_error(
                "mailbox bench: unexpected response word or transport failure");
        }
        return {result(s), result(s) + result_bytes_};
    }

private:
    static constexpr std::uint64_t kSequence  = 1;
    static constexpr std::size_t kScaleBytes  = kIqActivationGroups * sizeof(float);
    static constexpr std::size_t kRoutesBytes = kIqExpertRoutesPerToken * sizeof(std::int32_t);
    static constexpr std::size_t kResultBytes = kIqExpertHidden * sizeof(std::uint16_t);

    struct Control {
        ExpertWireControl round{};
        ExpertWireCancellation cancel{};
        ExpertWireFailure failure{.code = ExpertWireError::None, .side = ExpertWireSide::Hip};
        ExpertWireFailure peer_failure{.code = ExpertWireError::None, .side = ExpertWireSide::Cuda};
        ExpertHipRoundTimes times{};
        std::array<ExpertDecodeHeader, kRouteSets> request{}, response{};
    };

    [[nodiscard]] std::byte* payload(Control* control, std::uint32_t s) const {
        return reinterpret_cast<std::byte*>(control) + sizeof(Control) + s * slot_bytes_;
    }

    [[nodiscard]] std::byte* result(std::uint32_t s) const {
        return payload(host_, s) + slot_bytes_ - result_bytes_;
    }

    std::uint32_t tokens_;
    std::size_t route_stride_, result_bytes_, slot_bytes_;
    HipPinnedBuffer memory_;
    Control* host_ = nullptr;
    ExpertMailboxView view_{};
};

enum class MailboxTiming { Off, Once, Counterbalanced };

void mailbox_abba(int t, const std::vector<RouteSet>& sets, const DeviceBuffer& codes,
                  IqHelperExpertBank bank, IqClampedExpertsHelperWorkspace& workspace,
                  const HipStream& stream, hipEvent_t start, hipEvent_t stop,
                  MailboxTiming timing) {
    if (t < 1 || t >= static_cast<int>(kExpertMailboxDmaTokens)) {
        throw std::invalid_argument("mailbox bench requires a mapped packet width");
    }
    const auto tokens = static_cast<std::uint32_t>(t);
    const auto rows   = static_cast<std::size_t>(tokens);
    const auto queue  = static_cast<hipStream_t>(stream.get());
    DecodePackets packets(tokens);
    std::vector<std::int8_t> host_codes(rows * kIqExpertHidden);
    hip_check(hipMemcpy(host_codes.data(), codes.as<std::int8_t>(), host_codes.size(),
                        hipMemcpyDeviceToHost),
              "mailbox bench code readback");
    std::vector<float> scales(rows * kIqActivationGroups);
    for (std::size_t i = 0; i < scales.size(); ++i) {
        scales[i] = static_cast<float>((i * 37) % 251 + 1) / 32768.0F;
    }
    DeviceBuffer imported_codes(host_codes.size()), imported_scales(scales.size() * sizeof(float));
    DeviceBuffer ids(sets.front().experts.size() * sizeof(std::int32_t));
    DeviceBuffer weights(sets.front().weights.size() * sizeof(float));
    DeviceBuffer count(sizeof(std::uint32_t)), publication(sizeof(std::uint64_t));
    const IqHelperDecodeStaging staging{.codes       = imported_codes.as<std::int8_t>(),
                                        .ids         = ids.as<std::int32_t>(),
                                        .weights     = weights.as<float>(),
                                        .count       = count.as<std::uint32_t>(),
                                        .publication = publication.as<std::uint64_t>()};
    enum class Schedule { Separate, Fused };
    const auto call = [&](std::uint32_t s, Schedule schedule) {
        const auto& view = packets.view();
        if (schedule == Schedule::Fused) {
            iq_clamped_experts_mailbox(view, s, tokens, staging, bank, workspace, stream);
            return;
        }
        auto* const x_scales = imported_scales.as<float>();
        expert_mailbox_hip_import(view, s, staging.codes, x_scales, staging.ids, staging.weights,
                                  staging.count, staging.publication, tokens, stream);
        iq_clamped_experts_helper(
            {.tokens     = count.as<std::int32_t>(),
             .max_tokens = t,
             .x          = {.codes = staging.codes, .scales = x_scales},
             .routes     = {.experts = staging.ids, .weights = staging.weights},
             .bank       = bank,
             .y          = static_cast<std::uint16_t*>(view.slots[s].partial),
             .completion = {.flag = &view.slots[s].response->word, .value = staging.publication}},
            workspace, queue);
    };
    bool nonzero           = false;
    const auto check_exact = [&](std::uint32_t s, std::uint32_t compact) {
        packets.fill(s, sets[s], host_codes.data(), scales, compact);
        packets.clear_response(s);
        call(s, Schedule::Separate);
        stream.synchronize();
        const auto expected   = packets.read_response(s);
        const auto live_bytes = std::size_t{compact} * kIqExpertHidden * sizeof(std::uint16_t);
        for (std::size_t i = 0; i < live_bytes; i += sizeof(std::uint16_t)) {
            std::uint16_t value = 0;
            std::memcpy(&value, expected.data() + i, sizeof(value));
            if ((value & 0x7F80U) == 0x7F80U) {
                throw std::runtime_error("mailbox bench: nonfinite BF16 partial");
            }
            nonzero |= (value & 0x7FFFU) != 0;
        }
        packets.clear_response(s);
        call(s, Schedule::Fused);
        stream.synchronize();
        if (packets.read_response(s) != expected) {
            throw std::runtime_error("mailbox bench: partial bytes differ (width " +
                                     std::to_string(t) + ", compact " + std::to_string(compact) +
                                     ", set " + std::to_string(s) + ")");
        }
    };
    for (std::uint32_t s = 0; s < kRouteSets; ++s) { check_exact(s, tokens); }
    check_exact(0, tokens / 2);
    check_exact(0, 0);
    if (!nonzero) { throw std::runtime_error("mailbox bench: no nonzero output to compare"); }
    packets.fill(0, sets.front(), host_codes.data(), scales, tokens);

    const auto capture = [&](Schedule schedule) {
        auto graph = std::make_unique<HipGraph>(stream);
        for (std::uint32_t i = 0; i < kIterations; ++i) { call(i % kRouteSets, schedule); }
        graph->instantiate();
        stream.synchronize();
        return graph;
    };
    const auto separate = capture(Schedule::Separate);
    const auto fused    = capture(Schedule::Fused);
    const bool counterbalanced           = timing == MailboxTiming::Counterbalanced;
    constexpr std::size_t kRepeatSamples = 20;
    const auto repeats                   = counterbalanced ? kRepeatSamples : std::size_t{kRepeats};
    const auto time                      = [&](const HipGraph& graph) {
        for (int w = 0; w < kWarmupRounds; ++w) { graph.launch(stream); }
        std::vector<double> us(repeats);
        for (double& sample : us) {
            hip_check(hipEventRecord(start, queue), "record");
            graph.launch(stream);
            hip_check(hipEventRecord(stop, queue), "record");
            hip_check(hipEventSynchronize(stop), "synchronize");
            float ms = 0.0F;
            hip_check(hipEventElapsedTime(&ms, start, stop), "elapsed");
            sample = 1000.0 * ms / kIterations;
        }
        std::ranges::sort(us);
        return (us[(repeats - 1) / 2] + us[repeats / 2]) / 2;
    };
    const int blocks = counterbalanced ? 4 : 1;
    for (int block = 0; block < blocks; ++block) {
        const bool reversed = block % 2 != 0;
        const auto& outer   = reversed ? *fused : *separate;
        const auto& inner   = reversed ? *separate : *fused;
        const std::array legs{time(outer), time(inner), time(inner), time(outer)};
        const double a0 = legs[reversed ? 1 : 0], a1 = legs[reversed ? 2 : 3];
        const double b0 = legs[reversed ? 0 : 1], b1 = legs[reversed ? 3 : 2];
        const double drift  = std::max(std::abs(a0 - a1), std::abs(b0 - b1));
        const double margin = std::min(a0, a1) - std::max(b0, b1);
        std::printf("  T=%-5d exact; mailbox chained %s %.3f %.3f %.3f %.3f us; "
                    "margin %.3f, drift %.3f\n",
                    t, reversed ? "BAAB" : "ABBA", legs[0], legs[1], legs[2], legs[3], margin,
                    drift);
    }
}

// The mixed-schedule bank of a layer whose records all have `codecs`; `tags` receives its row tags.
IqHelperExpertBank mixed_bank(const std::uint64_t* records, IqExpertCodecPair codecs,
                              const DeviceBuffer& tags) {
    const auto slots = iq_codec_slots(std::array{codecs});
    const std::vector<std::int32_t> rows(kIqExpertsPerLayer, iq_expert_codec_tag(codecs, slots));
    tags.upload(rows.data(), rows.size() * sizeof(std::int32_t));
    IqHelperExpertBank bank{.records = records, .codecs = codecs};
    bank.slots      = slots;
    bank.row_codecs = tags.as<std::int32_t>();
    bank.gate_up_eligible.at(static_cast<std::size_t>(codecs.gate_up)) = kIqExpertsPerLayer;
    bank.down_eligible.at(static_cast<std::size_t>(codecs.down))       = kIqExpertsPerLayer;
    return bank;
}

// FNV-1a over the output's BF16 words.
std::uint64_t digest(const DeviceBuffer& y, std::size_t words) {
    std::vector<std::uint16_t> host(words);
    hip_check(hipMemcpy(host.data(), y.as<void>(), words * sizeof(std::uint16_t),
                        hipMemcpyDeviceToHost),
              "output readback");
    std::uint64_t hash = 0xCBF29CE484222325ULL;
    for (const std::uint16_t word : host) { hash = (hash ^ word) * 0x100000001B3ULL; }
    return hash;
}

struct LaunchCostOperands {
    IqClampedExpertsHelperArgs args; // without bank and completion; routes of each set below
    std::vector<IqHelperRoutes> routes;
    const std::uint64_t* records = nullptr;
    IqExpertCodecPair codecs;
};

// Median chained time per call of the three schedules, each in the first and the second half of a
// forward and reverse order.
void launch_cost(const LaunchCostOperands& operands, const HipStream& stream, hipEvent_t start,
                 hipEvent_t stop) {
    constexpr int kUnrouted = kIqExpertsPerLayer - 1; // no uniform set names it
    static_assert(kUnrouted >= kRouteSets * kIqExpertRoutesPerToken);
    const auto queue  = static_cast<hipStream_t>(stream.get());
    const auto tokens = operands.args.max_tokens;
    const auto other  = operands.codecs.gate_up == IqExpertCodec::Mxfp4 ? IqExpertCodec::Iq2Xs
                                                                        : IqExpertCodec::Mxfp4;
    const IqExpertCodecPair unrouted{other, other};
    const auto slots = iq_codec_slots(std::array{operands.codecs, unrouted});
    std::vector<std::int32_t> tags(kIqExpertsPerLayer, iq_expert_codec_tag(operands.codecs, slots));
    const DeviceBuffer one_codec(tags.size() * sizeof(std::int32_t));
    one_codec.upload(tags.data(), tags.size() * sizeof(std::int32_t));
    tags[kUnrouted] = iq_expert_codec_tag(unrouted, slots);
    const DeviceBuffer two_codecs(tags.size() * sizeof(std::int32_t));
    two_codecs.upload(tags.data(), tags.size() * sizeof(std::int32_t));
    const DeviceBuffer flag(sizeof(std::uint64_t));
    const DeviceBuffer value(sizeof(std::uint64_t));
    const std::uint64_t done = 1;
    value.upload(&done, sizeof(done));

    const IqHelperExpertBank homogeneous{.records = operands.records, .codecs = operands.codecs};
    auto mixed       = homogeneous;
    mixed.slots      = slots;
    mixed.row_codecs = one_codec.as<std::int32_t>();
    mixed.gate_up_eligible.at(static_cast<std::size_t>(operands.codecs.gate_up)) =
        kIqExpertsPerLayer;
    mixed.down_eligible.at(static_cast<std::size_t>(operands.codecs.down)) = kIqExpertsPerLayer;
    auto extra                                                             = mixed;
    extra.row_codecs = two_codecs.as<std::int32_t>();
    --extra.gate_up_eligible.at(static_cast<std::size_t>(operands.codecs.gate_up));
    --extra.down_eligible.at(static_cast<std::size_t>(operands.codecs.down));
    ++extra.gate_up_eligible.at(static_cast<std::size_t>(other));
    ++extra.down_eligible.at(static_cast<std::size_t>(other));

    IqClampedExpertsHelperWorkspace plain(tokens);
    IqClampedExpertsHelperWorkspace typed(tokens, IqExpertSchedule::Mixed);
    const auto capture = [&](const IqHelperExpertBank& bank) {
        auto graph = std::make_unique<HipGraph>(stream);
        for (int i = 0; i < kIterations; ++i) {
            auto args       = operands.args;
            args.routes     = operands.routes[static_cast<std::size_t>(i % kRouteSets)];
            args.bank       = bank;
            args.completion = {.flag  = flag.as<std::uint64_t>(),
                               .value = value.as<std::uint64_t>()};
            iq_clamped_experts_helper(args, bank.row_codecs == nullptr ? plain : typed, queue);
        }
        graph->instantiate();
        stream.synchronize();
        return graph;
    };
    const std::array graphs{capture(homogeneous), capture(mixed), capture(extra)};
    std::array<std::array<double, 2>, 3> us{};
    for (const int leg : {0, 1, 2, 5, 4, 3}) {
        const HipGraph& graph = *graphs[static_cast<std::size_t>(leg % 3)];
        for (int w = 0; w < kWarmupRounds; ++w) { graph.launch(stream); }
        std::array<double, 4 * kRepeats + 1> samples{};
        for (double& sample : samples) {
            hip_check(hipEventRecord(start, queue), "record");
            graph.launch(stream);
            hip_check(hipEventRecord(stop, queue), "record");
            hip_check(hipEventSynchronize(stop), "synchronize");
            float ms = 0.0F;
            hip_check(hipEventElapsedTime(&ms, start, stop), "elapsed");
            sample = 1000.0 * ms / kIterations;
        }
        std::ranges::sort(samples);
        us[static_cast<std::size_t>(leg % 3)][static_cast<std::size_t>(leg / 3)] =
            samples[samples.size() / 2];
    }
    const auto mean = [&](std::size_t schedule) { return (us[schedule][0] + us[schedule][1]) / 2; };
    std::printf("  T=%-5d homogeneous %.2f %.2f  mixed %.2f %.2f  mixed+unrouted %.2f %.2f us;  "
                "mixed schedule %+.2f us, unrouted codec %+.2f us\n",
                tokens, us[0][0], us[0][1], us[1][0], us[1][1], us[2][0], us[2][1],
                mean(1) - mean(0), mean(2) - mean(1));
}

// The widest call of decode and verification rounds (kW8CallTokens of the kernels).
constexpr int kMaxDecodeColumns = 96;

// How format_cost shares a call's experts among its n pairs: Even gives expert k pair k mod n;
// Uneven gives each pair after the first one expert and the first pair the rest.
enum class FormatSplit : std::uint8_t { Even, Uneven };

// Routes of one digest call: every column names six random ones of the first `experts` records, each
// left out with one chance in four, so that experts have several tokens and several items, and column
// 1 names none.
std::vector<std::int32_t> digest_routes(int columns, int experts, std::mt19937_64& rng) {
    std::vector<std::int32_t> ids;
    std::vector<std::int32_t> order(static_cast<std::size_t>(experts));
    std::iota(order.begin(), order.end(), 0);
    for (int column = 0; column < columns; ++column) {
        std::ranges::shuffle(order, rng);
        for (int j = 0; j < kIqExpertRoutesPerToken; ++j) {
            const bool active = column != 1 && rng() % 4 != 0;
            ids.push_back(active ? order[static_cast<std::size_t>(j)] : kIqHelperInactiveExpert);
        }
    }
    return ids;
}

// The cost of having several codecs in one call. A call routes `columns` tokens to `experts` distinct
// records, one token each, as a decode round with drafting does. It runs with every nonempty subset
// of `pairs`, its experts shared by `split`, and with the first pair alone while the others are
// eligible but not routed. All of these use the mixed schedule; every pair alone also runs with the
// homogeneous one, which the server uses for a layer of one pair. A call of several codecs is
// compared with the mean of its codecs' own calls, weighted by their experts: for times linear in the
// experts both read the same bytes, so the difference is what the additional codecs cost.
void format_cost(const std::vector<IqExpertCodecPair>& pairs, FormatSplit split,
                 int column_count, bool digests, const HipStream& stream, hipEvent_t start, hipEvent_t stop) {
    if (column_count < 3 || column_count > kMaxDecodeColumns) {
        throw std::invalid_argument("--format-cost needs 3 to 96 columns for its 15 experts");
    }
    if (pairs.size() < 2 || pairs.size() > 3) {
        throw std::invalid_argument("--format-cost and --format-cost-uneven take two or three pairs");
    }
    const auto queue   = static_cast<hipStream_t>(stream.get());
    const int subsets  = 1 << pairs.size();
    const auto slots   = iq_codec_slots(pairs);
    const auto columns = static_cast<std::size_t>(column_count);

    std::mt19937_64 rng(20261222);
    std::vector<std::unique_ptr<DeviceBuffer>> banks;
    std::vector<std::size_t> strides;
    for (const IqExpertCodecPair& pair : pairs) {
        const auto bytes = static_cast<std::size_t>(iq_expert_record_bytes(pair));
        strides.push_back((bytes + kIqRecordAlignment - 1) / kIqRecordAlignment *
                          kIqRecordAlignment);
        banks.push_back(std::make_unique<DeviceBuffer>(strides.back() * kIqExpertsPerLayer));
        fill_records(*banks.back(), strides.back(), pair, rng(), queue);
    }
    const DeviceBuffer tokens(sizeof(std::int32_t));
    const std::int32_t count = column_count;
    tokens.upload(&count, sizeof(count));
    const DeviceBuffer codes(columns * kIqExpertHidden);
    const DeviceBuffer scales(columns * kIqActivationGroups * sizeof(float));
    fill_random<<<64, 256, 0, queue>>>(codes.as<std::uint64_t>(), columns * kIqExpertHidden / 8,
                                      rng());
    hip_check(hipGetLastError(), "fill_random");
    const std::vector<float> scale_host(columns * kIqActivationGroups, 1.0F / 127.0F);
    scales.upload(scale_host.data(), scale_host.size() * sizeof(float));
    const DeviceBuffer y(columns * kIqExpertHidden * sizeof(std::uint16_t));
    const DeviceBuffer flag(sizeof(std::uint64_t));
    const DeviceBuffer value(sizeof(std::uint64_t));
    const std::uint64_t done = 1;
    value.upload(&done, sizeof(done));
    IqClampedExpertsHelperWorkspace workspace(column_count, IqExpertSchedule::Mixed);

    // One timed table: `used` names the routed pairs by bit; the others are eligible if `open`.
    struct Case {
        int used;
        bool open;
        IqExpertSchedule schedule;
        std::unique_ptr<DeviceBuffer> records, tags;
        IqHelperExpertBank bank;
        std::vector<int> routed; // routed experts of each pair
        std::unique_ptr<HipGraph> graph;
        std::array<double, 2> us{};
    };
    for (const int experts : {6, 15}) {
        const int routed = kRouteSets * experts;
        std::vector<std::unique_ptr<DeviceBuffer>> ids, weights;
        const std::size_t entries = columns * kIqExpertRoutesPerToken;
        for (int set = 0; set < kRouteSets; ++set) {
            std::vector<std::int32_t> experts_host(entries, kIqHelperInactiveExpert);
            for (int k = 0; k < experts; ++k) {
                experts_host.at(static_cast<std::size_t>(k % column_count) * kIqExpertRoutesPerToken +
                                static_cast<std::size_t>(k / column_count)) = set * experts + k;
            }
            if (digests) { experts_host = digest_routes(column_count, experts, rng); }
            const std::vector<float> weights_host(entries, 0.25F);
            ids.push_back(std::make_unique<DeviceBuffer>(entries * sizeof(std::int32_t)));
            weights.push_back(std::make_unique<DeviceBuffer>(entries * sizeof(float)));
            ids.back()->upload(experts_host.data(), entries * sizeof(std::int32_t));
            weights.back()->upload(weights_host.data(), entries * sizeof(float));
        }
        std::vector<Case> cases;
        const auto add = [&](int used, bool open, IqExpertSchedule schedule) {
            Case c{.used = used, .open = open, .schedule = schedule};
            std::vector<std::size_t> own;
            for (std::size_t p = 0; p < pairs.size(); ++p) {
                if ((used >> p & 1) != 0) { own.push_back(p); }
            }
            c.routed.assign(pairs.size(), 0);
            const auto own_pair = [&](int expert) {
                const auto n = static_cast<int>(own.size());
                const int k  = expert % experts;
                return own[static_cast<std::size_t>(
                    split == FormatSplit::Even ? k % n : std::max(0, k - (experts - n)))];
            };
            std::vector<std::uint64_t> table(kIqExpertsPerLayer);
            std::vector<std::int32_t> tags(kIqExpertsPerLayer);
            for (int e = 0; e < kIqExpertsPerLayer; ++e) {
                // Experts past the routed ones hold the pairs that are only eligible.
                const bool spare    = open && e >= routed;
                const std::size_t p = spare ? static_cast<std::size_t>(e) % pairs.size()
                                            : own_pair(e);
                const auto row      = static_cast<std::size_t>(e);
                table[row] = reinterpret_cast<std::uint64_t>(banks[p]->as<std::uint8_t>()) +
                             strides[p] * row;
                tags[row]  = iq_expert_codec_tag(pairs[p], slots);
                ++c.bank.gate_up_eligible.at(static_cast<std::size_t>(pairs[p].gate_up));
                ++c.bank.down_eligible.at(static_cast<std::size_t>(pairs[p].down));
                if (e < experts) { ++c.routed[p]; }
            }
            c.records = std::make_unique<DeviceBuffer>(table.size() * sizeof(std::uint64_t));
            c.records->upload(table.data(), table.size() * sizeof(std::uint64_t));
            c.tags = std::make_unique<DeviceBuffer>(tags.size() * sizeof(std::int32_t));
            c.tags->upload(tags.data(), tags.size() * sizeof(std::int32_t));
            c.bank.records    = c.records->as<std::uint64_t>();
            c.bank.codecs     = pairs[own.front()];
            c.bank.slots      = slots;
            if (schedule == IqExpertSchedule::Mixed) {
                c.bank.row_codecs = c.tags->as<std::int32_t>();
            }
            const auto call = [&](std::size_t set) {
                iq_clamped_experts_helper(
                    {.tokens     = tokens.as<std::int32_t>(),
                     .max_tokens = column_count,
                     .x          = {.codes = codes.as<std::int8_t>(), .scales = scales.as<float>()},
                     .routes     = {.experts = ids[set]->as<std::int32_t>(),
                                    .weights = weights[set]->as<float>()},
                     .bank       = c.bank,
                     .y          = y.as<std::uint16_t>(),
                     .completion = {.flag  = flag.as<std::uint64_t>(),
                                    .value = value.as<std::uint64_t>()}},
                    workspace, queue);
            };
            if (digests) {
                std::printf("  digest used=%d open=%d %s", used, open ? 1 : 0,
                            schedule == IqExpertSchedule::Mixed ? "mixed" : "homogeneous");
                for (std::size_t set = 0; set < static_cast<std::size_t>(kRouteSets); ++set) {
                    // Rows or a completion signal that a call does not write must not pass for those of
                    // the call before.
                    hip_check(hipMemsetAsync(y.as<void>(), 0x7B,
                                             columns * kIqExpertHidden * sizeof(std::uint16_t),
                                             queue),
                              "output fill");
                    hip_check(hipMemsetAsync(flag.as<void>(), 0, sizeof(std::uint64_t), queue),
                              "flag reset");
                    call(set);
                    stream.synchronize();
                    std::uint64_t signal = 0;
                    hip_check(hipMemcpy(&signal, flag.as<void>(), sizeof(signal),
                                        hipMemcpyDeviceToHost),
                              "flag readback");
                    if (signal != done) { throw std::runtime_error("a call did not complete"); }
                    std::printf(" %016llx", static_cast<unsigned long long>(
                                                digest(y, columns * kIqExpertHidden)));
                }
                std::printf("\n");
                return;
            }
            c.graph = std::make_unique<HipGraph>(stream);
            for (int i = 0; i < kIterations; ++i) { call(static_cast<std::size_t>(i % kRouteSets)); }
            c.graph->instantiate();
            stream.synchronize();
            cases.push_back(std::move(c));
        };
        if (digests) { std::printf("%d records, %d columns\n", experts, column_count); }
        for (int used = 1; used < subsets; ++used) { add(used, false, IqExpertSchedule::Mixed); }
        add(1, true, IqExpertSchedule::Mixed);
        for (int used = 1; used < subsets; used *= 2) {
            add(used, false, IqExpertSchedule::Homogeneous);
        }

        if (digests) { continue; }

        const auto time_case = [&](Case& c, std::size_t leg) {
            for (int w = 0; w < kWarmupRounds; ++w) { c.graph->launch(stream); }
            std::array<double, 4 * kRepeats + 1> samples{};
            for (double& sample : samples) {
                hip_check(hipEventRecord(start, queue), "record");
                c.graph->launch(stream);
                hip_check(hipEventRecord(stop, queue), "record");
                hip_check(hipEventSynchronize(stop), "synchronize");
                float ms = 0.0F;
                hip_check(hipEventElapsedTime(&ms, start, stop), "elapsed");
                sample = 1000.0 * ms / kIterations;
            }
            std::ranges::sort(samples);
            c.us[leg] = samples[samples.size() / 2];
        };
        for (Case& c : cases) { time_case(c, 0); }
        for (auto c = cases.rbegin(); c != cases.rend(); ++c) { time_case(*c, 1); }

        std::printf("\n%d experts, one token each, %d columns, %s split, chained us per call\n",
                    experts, column_count, split == FormatSplit::Even ? "even" : "uneven");
        const auto mean = [](const Case& c) { return (c.us[0] + c.us[1]) / 2; };
        for (const Case& c : cases) {
            std::string name;
            double own  = 0.0;
            double megabytes = 0.0;
            for (std::size_t p = 0; p < pairs.size(); ++p) {
                if (c.routed[p] == 0) { continue; }
                name += (name.empty() ? "" : "+") + std::string(codec_name(pairs[p].gate_up)) +
                        "/" + codec_name(pairs[p].down);
                // cases[(1 << p) - 1] routes pair p alone.
                own += mean(cases[(std::size_t{1} << p) - 1]) * c.routed[p] / experts;
                megabytes += 1e-6 * c.routed[p] *
                             static_cast<double>(iq_expert_record_bytes(pairs[p]));
            }
            if (c.open) { name += " (others eligible)"; }
            if (c.schedule == IqExpertSchedule::Homogeneous) { name += " (homogeneous)"; }
            std::printf("  %-52s %8.2f %8.2f  %6.1f MB  against own calls %+7.2f us\n",
                        name.c_str(), c.us[0], c.us[1], megabytes, mean(c) - own);
        }
    }
}

int main_impl(int argc, char** argv) {
    std::vector<IqExpertCodecPair> pairs;
    std::string mode  = "uniform";
    int experts       = 6;
    int owned_percent = 100;
    MailboxTiming mailbox = MailboxTiming::Off;
    bool launches         = false;
    bool mixed            = false;
    bool digests          = false;
    std::optional<FormatSplit> formats;
    std::vector<int> extents;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--pairs" && i + 1 < argc) {
            std::stringstream list(argv[++i]);
            std::string item;
            while (std::getline(list, item, ',')) {
                const auto slash = item.find('/');
                if (slash == std::string::npos) { throw std::invalid_argument("pair " + item); }
                pairs.push_back({parse_codec(item.substr(0, slash)), parse_codec(item.substr(slash + 1))});
            }
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--experts" && i + 1 < argc) {
            experts = std::stoi(argv[++i]);
        } else if (arg == "--owned" && i + 1 < argc) {
            owned_percent = std::stoi(argv[++i]);
        } else if (arg == "--tokens" && i + 1 < argc) {
            extents.push_back(std::stoi(argv[++i]));
        } else if (arg == "--mailbox") {
            mailbox = MailboxTiming::Once;
        } else if (arg == "--mailbox-repeat") {
            mailbox = MailboxTiming::Counterbalanced;
        } else if (arg == "--mixed") {
            mixed = true;
        } else if (arg == "--digest") {
            digests = true;
        } else if (arg == "--launch-cost") {
            launches = true;
        } else if (arg == "--format-cost") {
            formats = FormatSplit::Even;
        } else if (arg == "--format-cost-uneven") {
            formats = FormatSplit::Uneven;
        } else {
            std::cerr << "usage: " << argv[0]
                      << " [--pairs iq1_m/iq1_m,...] [--mode uniform|routed] [--experts E]"
                         " [--owned P] [--tokens T ...] [--mailbox|--mailbox-repeat|--launch-cost|"
                         "--format-cost|--format-cost-uneven] [--mixed] [--digest]\n";
            return 2;
        }
    }
    if ((mode != "uniform" && mode != "routed") || experts < 1 || experts > kIqExpertRoutesPerToken) {
        throw std::invalid_argument("mode uniform|routed, experts 1..6");
    }
    if (launches && (mode != "uniform" || mailbox != MailboxTiming::Off)) {
        throw std::invalid_argument("--launch-cost takes uniform routes and no mailbox");
    }
    if (pairs.empty()) {
        pairs = {{IqExpertCodec::Iq1M, IqExpertCodec::Iq1M},
                 {IqExpertCodec::Iq2Xxs, IqExpertCodec::Iq2Xxs},
                 {IqExpertCodec::Iq2Xs, IqExpertCodec::Iq2Xs}};
    }
    if ((mixed || digests) && (launches || mailbox != MailboxTiming::Off)) {
        throw std::invalid_argument("--mixed and --digest take staged calls");
    }
    if (extents.empty()) {
        extents = formats ? std::vector{5} : std::vector{1, 2, 3, 4, 5, 6, 7, 8};
    }

    int device = -1;
    int count  = 0;
    hip_check(hipGetDeviceCount(&count), "hipGetDeviceCount");
    for (int i = 0; i < count && device < 0; ++i) {
        hipDeviceProp_t prop{};
        hip_check(hipGetDeviceProperties(&prop, i), "hipGetDeviceProperties");
        if (std::string(prop.gcnArchName).rfind("gfx1201", 0) == 0) {
            device = i;
            std::printf("%s (%s)\n", prop.name, prop.gcnArchName);
        }
    }
    if (device < 0) { throw std::runtime_error("no gfx1201 device"); }
    hip_check(hipSetDevice(device), "hipSetDevice");
    const HipStream owned_stream;
    const auto stream = static_cast<hipStream_t>(owned_stream.get());
    hipEvent_t start = nullptr;
    hipEvent_t stop  = nullptr;
    hip_check(hipEventCreate(&start), "hipEventCreate");
    hip_check(hipEventCreate(&stop), "hipEventCreate");

    if (formats) {
        for (const int columns : extents) {
            format_cost(pairs, *formats, columns, digests, owned_stream, start, stop);
        }
        pairs.clear();
    }
    for (const IqExpertCodecPair& pair : pairs) {
        // Reseeded, so that every pair times the same routes and activations.
        std::mt19937_64 rng(20261129);
        const auto record_bytes = static_cast<std::size_t>(iq_expert_record_bytes(pair));
        const std::size_t stride =
            (record_bytes + kIqRecordAlignment - 1) / kIqRecordAlignment * kIqRecordAlignment;
        DeviceBuffer records(stride * kIqExpertsPerLayer);
        fill_records(records, stride, pair, rng(), stream);
        std::vector<std::uint64_t> table(kIqExpertsPerLayer);
        for (int e = 0; e < kIqExpertsPerLayer; ++e) {
            table[e] = reinterpret_cast<std::uint64_t>(records.as<std::uint8_t>()) + stride * e;
        }
        DeviceBuffer table_device(kIqExpertsPerLayer * sizeof(std::uint64_t));
        table_device.upload(table.data(), table.size() * sizeof(std::uint64_t));
        const DeviceBuffer tags(kIqExpertsPerLayer * sizeof(std::int32_t));
        const IqHelperExpertBank bank =
            mixed ? mixed_bank(table_device.as<std::uint64_t>(), pair, tags)
                  : IqHelperExpertBank{.records = table_device.as<std::uint64_t>(), .codecs = pair};
        std::printf("\n%s/%s: record %zu bytes, mode %s%s\n", codec_name(pair.gate_up),
                    codec_name(pair.down), record_bytes, mode.c_str(), mixed ? ", mixed" : "");

        for (const int t : extents) {
            const auto n = static_cast<std::size_t>(t);
            DeviceBuffer tokens(sizeof(std::int32_t));
            const std::int32_t count_value = t;
            tokens.upload(&count_value, sizeof(count_value));
            DeviceBuffer codes(n * kIqExpertHidden);
            DeviceBuffer scales(n * kIqActivationGroups * sizeof(float));
            fill_random<<<64, 256, 0, stream>>>(codes.as<std::uint64_t>(), n * kIqExpertHidden / 8, rng());
            hip_check(hipGetLastError(), "fill_random");
            const std::vector<float> scale_host(n * kIqActivationGroups, 1.0F / 127.0F);
            scales.upload(scale_host.data(), scale_host.size() * sizeof(float));
            DeviceBuffer y(n * kIqExpertHidden * sizeof(std::uint16_t));
            IqClampedExpertsHelperWorkspace workspace(
                t, mixed ? IqExpertSchedule::Mixed : IqExpertSchedule::Homogeneous);

            std::vector<RouteSet> sets;
            std::vector<std::unique_ptr<DeviceBuffer>> set_experts;
            std::vector<std::unique_ptr<DeviceBuffer>> set_weights;
            std::vector<hipGraphExec_t> graphs;
            for (int s = 0; s < kRouteSets; ++s) {
                sets.push_back(mode == "uniform" ? uniform_set(t, experts, s, pair)
                                                 : routed_set(t, owned_percent, rng, pair));
                if (mailbox != MailboxTiming::Off) { continue; }
                set_experts.push_back(std::make_unique<DeviceBuffer>(n * kIqExpertRoutesPerToken * 4));
                set_weights.push_back(std::make_unique<DeviceBuffer>(n * kIqExpertRoutesPerToken * 4));
                set_experts.back()->upload(sets.back().experts.data(), n * kIqExpertRoutesPerToken * 4);
                set_weights.back()->upload(sets.back().weights.data(), n * kIqExpertRoutesPerToken * 4);
            }
            if (mailbox != MailboxTiming::Off) {
                owned_stream.synchronize();
                mailbox_abba(t, sets, codes,
                             {.records = table_device.as<std::uint64_t>(), .codecs = pair},
                             workspace, owned_stream, start, stop, mailbox);
                continue;
            }
            if (launches) {
                LaunchCostOperands operands{
                    .args    = {.tokens     = tokens.as<std::int32_t>(),
                                .max_tokens = t,
                                .x = {.codes = codes.as<std::int8_t>(), .scales = scales.as<float>()},
                                .y = y.as<std::uint16_t>()},
                    .records = table_device.as<std::uint64_t>(),
                    .codecs  = pair};
                for (std::size_t s = 0; s < set_experts.size(); ++s) {
                    operands.routes.push_back({.experts = set_experts[s]->as<std::int32_t>(),
                                               .weights = set_weights[s]->as<float>()});
                }
                launch_cost(operands, owned_stream, start, stop);
                continue;
            }
            const auto call = [&](int s) {
                iq_clamped_experts_helper(
                    IqClampedExpertsHelperArgs{
                        .tokens     = tokens.as<std::int32_t>(),
                        .max_tokens = t,
                        .x          = {.codes = codes.as<std::int8_t>(), .scales = scales.as<float>()},
                        .routes     = {.experts = set_experts[static_cast<std::size_t>(s)]->as<std::int32_t>(),
                                       .weights = set_weights[static_cast<std::size_t>(s)]->as<float>()},
                        .bank       = bank,
                        .y          = y.as<std::uint16_t>()},
                    workspace, stream);
            };
            if (digests) {
                std::printf("  T=%-5d", t);
                for (int s = 0; s < kRouteSets; ++s) {
                    call(s);
                    owned_stream.synchronize();
                    std::printf(" %016llx",
                                static_cast<unsigned long long>(digest(y, n * kIqExpertHidden)));
                }
                std::printf("\n");
                continue;
            }
            const auto capture = [&](int first, int calls) {
                hipGraph_t graph = nullptr;
                hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture");
                for (int i = 0; i < calls; ++i) { call((first + i) % kRouteSets); }
                hip_check(hipStreamEndCapture(stream, &graph), "capture end");
                hipGraphExec_t exec = nullptr;
                hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
                hip_check(hipGraphDestroy(graph), "graph destroy");
                return exec;
            };
            for (int s = 0; s < kRouteSets; ++s) { graphs.push_back(capture(s, 1)); }
            hipGraphExec_t chain = capture(0, kIterations);
            std::size_t bytes   = 0;
            std::size_t entries = 0;
            for (int i = 0; i < kIterations; ++i) {
                bytes += sets[i % kRouteSets].record_bytes;
                entries += sets[i % kRouteSets].entries;
            }
            // Median microseconds per call of kRepeats timings of `body` (kIterations calls).
            const auto time_us = [&](const auto& body) {
                std::vector<double> us;
                for (int r = 0; r < kRepeats; ++r) {
                    hip_check(hipEventRecord(start, stream), "record");
                    body();
                    hip_check(hipEventRecord(stop, stream), "record");
                    hip_check(hipEventSynchronize(stop), "synchronize");
                    float ms = 0.0F;
                    hip_check(hipEventElapsedTime(&ms, start, stop), "elapsed");
                    us.push_back(1000.0 * ms / kIterations);
                }
                std::sort(us.begin(), us.end());
                return us[us.size() / 2];
            };
            for (int w = 0; w < kWarmupRounds; ++w) {
                for (hipGraphExec_t exec : graphs) { hip_check(hipGraphLaunch(exec, stream), "launch"); }
                hip_check(hipGraphLaunch(chain, stream), "launch");
            }
            const double call_us = time_us([&] {
                for (int i = 0; i < kIterations; ++i) {
                    hip_check(hipGraphLaunch(graphs[i % kRouteSets], stream), "launch");
                }
            });
            const double chain_us = time_us([&] { hip_check(hipGraphLaunch(chain, stream), "launch"); });
            const double mb       = static_cast<double>(bytes) / kIterations / 1e6;
            const auto percent    = [&](double us) { return 100.0 * mb / us / (kPeakGbps / 1e3); };
            // Integer operations per call: two per weight per route entry.
            const double ops = static_cast<double>(entries) / kIterations * kOpsPerEntry;
            std::printf("  T=%-5d call %8.2f us %5.1f%%  chained %8.2f us %5.1f%% %6.1f TOPS  (%.1f MB of records)\n",
                        t, call_us, percent(call_us), chain_us, percent(chain_us), ops / chain_us / 1e6, mb);
            hip_check(hipGraphExecDestroy(chain), "exec destroy");
            for (hipGraphExec_t exec : graphs) { hip_check(hipGraphExecDestroy(exec), "exec destroy"); }
        }
    }
    hip_check(hipEventDestroy(start), "event destroy");
    hip_check(hipEventDestroy(stop), "event destroy");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return main_impl(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
