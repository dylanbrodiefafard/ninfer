// dspark_draft_sample against an FP64 oracle at the registered geometry (V = 129280, rank 256):
// the recorded candidates and law of every hop, the inverse-CDF draw under the Op's RNG stream,
// the confidence logits, and a distribution test of the draws over many seeds.
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/dspark_draft_sample.h"
#include "ninfer/ops/speculative_round.h"
#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kVocab = ops::kDsparkVocab;
constexpr std::int32_t kRank  = ops::kDsparkMarkovRank;
constexpr std::int32_t kBlock = ops::kDsparkBlock;
constexpr std::int32_t kC     = ops::kDsparkCandidates;
constexpr std::int32_t kH     = ops::kDsparkHidden;
constexpr std::int32_t kConf  = ops::kDsparkConfidenceWidth;

// FP32 scores are sums of 256 products of magnitude below 0.07 plus U below 14: their error
// against the FP64 oracle stays below 1e-5, so 1e-4 separates real order from near-ties.
constexpr double kTieTolerance = 1.0e-4;

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

// Host image of sampling_uniform (src/ops/kernel/sampling_device.cuh): exact, 24 bits.
double uniform(std::uint64_t seed, int position, int purpose, unsigned int sub) {
    std::uint64_t key =
        splitmix64(seed ^ (static_cast<std::uint64_t>(static_cast<unsigned int>(position)) *
                           0xD1B54A32D192ED03ULL));
    key = splitmix64(key ^ (static_cast<std::uint64_t>(static_cast<unsigned int>(purpose)) << 21U) ^
                     (static_cast<std::uint64_t>(sub) * 0x2545F4914F6CDD1DULL));
    return static_cast<double>(static_cast<unsigned int>(key >> 40U)) / 16777216.0;
}

// The shared model tensors: Markov tables BF16 [V][256] and the confidence weights.
struct Model {
    std::vector<std::uint16_t> embed_bits, head_bits;
    std::vector<double> embed, head;
    std::vector<float> confidence;
    DeviceBuffer embed_dev, head_dev, confidence_dev;
};

Model make_model(std::uint32_t seed) {
    Model m;
    const std::size_t n = static_cast<std::size_t>(kVocab) * kRank;
    std::vector<float> values(n);
    m.embed_bits.resize(n);
    m.head_bits.resize(n);
    m.embed.resize(n);
    m.head.resize(n);
    fill_uniform(values, seed, -0.25F, 0.25F);
    for (std::size_t i = 0; i < n; ++i) {
        m.embed_bits[i] = f32_to_bf16(values[i]);
        m.embed[i]      = bf16_to_f32(m.embed_bits[i]);
    }
    fill_uniform(values, seed + 1, -0.25F, 0.25F);
    // Equal Markov rows for the tie pairs of the tie case (511 = 512, 513 = 600).
    std::copy_n(&values[512 * kRank], kRank, &values[511 * kRank]);
    std::copy_n(&values[600 * kRank], kRank, &values[513 * kRank]);
    for (std::size_t i = 0; i < n; ++i) {
        m.head_bits[i] = f32_to_bf16(values[i]);
        m.head[i]      = bf16_to_f32(m.head_bits[i]);
    }
    m.confidence.resize(kConf);
    fill_uniform(m.confidence, seed + 2, -0.05F, 0.05F);
    m.embed_dev      = to_device(m.embed_bits);
    m.head_dev       = to_device(m.head_bits);
    m.confidence_dev = to_device(m.confidence);
    return m;
}

// U FP32 [V,5,B]: uniform background in [-4,4) plus 48 boosted tokens per column, so the top 16
// spread over several units and the law is neither flat nor one-hot.
std::vector<float> make_logits(std::int32_t batch, std::uint32_t seed) {
    std::vector<float> u(static_cast<std::size_t>(kVocab) * kBlock * batch);
    fill_uniform(u, seed, -4.0F, 4.0F);
    std::mt19937 g(seed + 7);
    std::uniform_int_distribution<int> token(0, kVocab - 1);
    std::uniform_real_distribution<float> boost(4.0F, 10.0F);
    for (std::int32_t col = 0; col < kBlock * batch; ++col) {
        for (int k = 0; k < 48; ++k) {
            u[static_cast<std::size_t>(col) * kVocab + static_cast<std::size_t>(token(g))] +=
                boost(g);
        }
    }
    return u;
}

struct Outputs {
    std::vector<int> drafts, ids;
    std::vector<float> q, confidence;
};

struct Device {
    DeviceBuffer logits, residual, pre, anchors, positions, configs;
    GuardedDeviceBuffer drafts, ids, q, confidence, workspace;
    std::int32_t batch, hops;

    Device(std::int32_t b, std::int32_t k)
        : drafts(static_cast<std::size_t>(k) * b * sizeof(int)),
          ids(static_cast<std::size_t>(kC) * k * b * sizeof(int)),
          q(static_cast<std::size_t>(kC) * k * b * sizeof(float)),
          confidence(static_cast<std::size_t>(k) * b * sizeof(float)),
          workspace(ops::dspark_draft_sample_workspace_bytes(b)), batch(b), hops(k) {}

    Outputs run(const Model& m, cudaStream_t stream = nullptr) {
        Tensor logits_t(logits.p, DType::FP32, {kVocab, kBlock, batch});
        Tensor residual_t(residual.p, DType::FP32, {kH, 4, kBlock * batch});
        Tensor pre_t(pre.p, DType::FP32, {4, kBlock * batch});
        Tensor embed_t(m.embed_dev.p, DType::BF16, {kRank, kVocab});
        Tensor head_t(m.head_dev.p, DType::BF16, {kRank, kVocab});
        Tensor conf_t(m.confidence_dev.p, DType::FP32, {kConf});
        Tensor anchors_t(anchors.p, DType::I32, {batch});
        Tensor positions_t(positions.p, DType::I32, {batch});
        Tensor drafts_t(drafts.data(), DType::I32, {hops, batch});
        Tensor ids_t(ids.data(), DType::I32, {kC, hops, batch});
        Tensor q_t(q.data(), DType::FP32, {kC, hops, batch});
        Tensor confidence_t(confidence.data(), DType::FP32, {hops, batch});
        // Poison every output so an element the Op leaves unwritten cannot pass.
        drafts.fill(0xff);
        ids.fill(0xff);
        q.fill(0xff);
        confidence.fill(0xff);
        DeviceArena arena(DeviceSpan{workspace.data(), workspace.bytes()});
        ops::dspark_draft_sample(logits_t, residual_t, pre_t, embed_t, head_t, conf_t, anchors_t,
                                 positions_t, static_cast<const ops::SamplingConfig*>(configs.p),
                                 hops, drafts_t, ids_t, q_t, confidence_t, arena, stream);
        cuda_synchronize();
        const auto rows = static_cast<std::size_t>(hops) * batch;
        return Outputs{
            from_device<int>(drafts.data(), rows), from_device<int>(ids.data(), rows * kC),
            from_device<float>(q.data(), rows * kC), from_device<float>(confidence.data(), rows)};
    }
};

double draft_temperature(const ops::SamplingConfig& c) {
    return c.p_less != 0 ? c.draft_temperature : c.temperature;
}

struct Case {
    std::string label;
    std::int32_t batch = 1;
    std::int32_t hops  = kBlock;
    // Per row: 0 greedy, 1 p-less (draft temperature 0.5), 2 sampled at temperature 0.8.
    std::vector<int> modes;
    std::uint32_t seed = 1;
    bool ties          = false;
    bool nans          = false;
};

int run_case(const Model& m, const Case& c) {
    const std::int32_t b_count = c.batch;
    std::vector<float> u       = make_logits(b_count, c.seed);
    std::vector<float> residual(static_cast<std::size_t>(kH) * 4 * kBlock * b_count);
    fill_uniform(residual, c.seed + 3, -2.0F, 2.0F);
    std::vector<float> pre(static_cast<std::size_t>(4) * kBlock * b_count);
    fill_uniform(pre, c.seed + 4, 0.0F, 1.0F);
    if (c.ties) {
        // Exact ties: a boosted token's score copied to a lower id in the same chunk (513 below
        // 600) and across a chunk boundary (511 below 512), in every column; the copies need
        // equal W2 rows, so the Markov rows of 511/512 and 513/600 are made equal by the model.
        for (std::int32_t col = 0; col < kBlock * b_count; ++col) {
            float* column = &u[static_cast<std::size_t>(col) * kVocab];
            column[512]   = 30.0F;
            column[511]   = 30.0F;
            column[600]   = 29.0F;
            column[513]   = 29.0F;
        }
    }
    if (c.nans) {
        // NaN logits, including a whole chunk (rows 1024..1535) of NaN, are never candidates.
        for (std::int32_t col = 0; col < kBlock * b_count; ++col) {
            float* column = &u[static_cast<std::size_t>(col) * kVocab];
            for (int v = 1024; v < 1536; ++v) { column[v] = std::nanf(""); }
            column[7]  = std::nanf("");
            column[99] = std::nanf("");
        }
    }
    std::vector<int> anchors(static_cast<std::size_t>(b_count));
    std::vector<int> positions(static_cast<std::size_t>(b_count));
    std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(b_count));
    std::mt19937 g(c.seed + 11);
    for (std::int32_t b = 0; b < b_count; ++b) {
        anchors[b]                  = std::uniform_int_distribution<int>(0, kVocab - 1)(g);
        positions[b]                = std::uniform_int_distribution<int>(0, 1 << 20)(g);
        ops::SamplingConfig& config = configs[b];
        config.seed                 = 0x1234567ULL * (c.seed + 1) + static_cast<unsigned>(b);
        switch (c.modes[static_cast<std::size_t>(b) % c.modes.size()]) {
        case 1:
            config.temperature       = 1.5F;
            config.p_less            = 1;
            config.draft_temperature = 0.5F;
            break;
        case 2:
            config.temperature = 0.8F;
            break;
        default:
            break;
        }
    }
    Device d(b_count, c.hops);
    d.logits          = to_device(u);
    d.residual        = to_device(residual);
    d.pre             = to_device(pre);
    d.anchors         = to_device(anchors);
    d.positions       = to_device(positions);
    d.configs         = to_device(configs);
    const Outputs out = d.run(m);

    int failures = 0;
    std::vector<double> z(static_cast<std::size_t>(kVocab));
    std::vector<int> order(static_cast<std::size_t>(kVocab));
    for (std::int32_t b = 0; b < b_count; ++b) {
        int y             = anchors[b];
        const double temp = draft_temperature(configs[b]);
        for (std::int32_t i = 0; i < c.hops; ++i) {
            const std::size_t at =
                static_cast<std::size_t>(i) + static_cast<std::size_t>(b) * c.hops;
            const double* e     = &m.embed[static_cast<std::size_t>(y) * kRank];
            const float* column = &u[static_cast<std::size_t>(i + kBlock * b) * kVocab];
            for (std::int32_t v = 0; v < kVocab; ++v) {
                const double* w = &m.head[static_cast<std::size_t>(v) * kRank];
                double sum      = column[v];
                for (std::int32_t r = 0; r < kRank; ++r) { sum += w[r] * e[r]; }
                // NaN scores rank below every other value (never candidates).
                z[static_cast<std::size_t>(v)] = std::isnan(sum) ? -1e300 : sum;
            }
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + kC + 1, order.end(),
                              [&](int l, int r) { return z[l] > z[r] || (z[l] == z[r] && l < r); });
            const double cut = z[static_cast<std::size_t>(order[kC - 1])];
            const int* ids   = &out.ids[at * kC];
            const float* q   = &out.q[at * kC];
            // The recorded candidates: distinct, each within tolerance of the oracle's top 16,
            // in non-increasing oracle order up to the tolerance.
            bool set_ok = true;
            for (int k = 0; k < kC; ++k) {
                if (ids[k] < 0 || ids[k] >= kVocab || z[ids[k]] < cut - kTieTolerance ||
                    std::count(ids, ids + kC, ids[k]) != 1 ||
                    (k > 0 && z[ids[k]] > z[ids[k - 1]] + kTieTolerance)) {
                    set_ok = false;
                }
            }
            // Where the oracle's order is separated by the tolerance, it is exact.
            for (int k = 0; k < kC && set_ok; ++k) {
                const double here  = z[static_cast<std::size_t>(order[k])];
                const double above = k > 0 ? z[static_cast<std::size_t>(order[k - 1])] : 1e300;
                const double below = z[static_cast<std::size_t>(order[k + 1])];
                if (above - here > kTieTolerance && here - below > kTieTolerance &&
                    ids[k] != order[k]) {
                    set_ok = false;
                }
            }
            // Exact ties put the lower id first, in adjacent slots.
            if (c.ties) {
                for (const auto& [low, high] : {std::pair{511, 512}, std::pair{513, 600}}) {
                    const int* lo = std::find(ids, ids + kC, low);
                    if (lo == ids + kC || lo + 1 == ids + kC || lo[1] != high) { set_ok = false; }
                }
            }
            // The recorded law against the oracle's softmax over the recorded candidates.
            double law_error = 0.0;
            std::vector<double> ref(kC, 0.0);
            if (temp > 0.0) {
                double total = 0.0;
                for (int k = 0; k < kC; ++k) {
                    ref[k] = std::exp((z[ids[k]] - z[ids[0]]) / temp);
                    total += ref[k];
                }
                for (double& r : ref) { r /= total; }
            } else {
                ref[0] = 1.0;
            }
            for (int k = 0; k < kC; ++k) {
                law_error =
                    std::max(law_error, std::abs(q[k] - ref[k]) / (2.0e-4 + 1.0e-3 * ref[k]));
            }
            // The draw: the inverse CDF of the Op's uniform over the recorded law.
            int pick      = 0;
            bool boundary = false;
            if (temp > 0.0) {
                const double goal =
                    uniform(configs[b].seed, positions[b] + 1, ops::kDsparkDraftSamplePurpose,
                            static_cast<unsigned int>(i));
                double run = 0.0;
                pick       = kC - 1;
                for (int k = 0; k < kC; ++k) {
                    run += q[k];
                    boundary = boundary || std::abs(run - goal) < 1.0e-5;
                    if (goal < run) {
                        pick = k;
                        break;
                    }
                }
            }
            const bool draw_ok = out.drafts[at] == ids[pick] || boundary;
            // The confidence logit.
            double conf = 0.0;
            double mag  = 0.0;
            const std::size_t col =
                static_cast<std::size_t>(i) + static_cast<std::size_t>(kBlock) * b;
            const float* x   = &residual[col * 4 * kH];
            const float* mix = &pre[col * 4];
            for (int k = 0; k < kH; ++k) {
                double h = 0.0;
                for (int j = 0; j < 4; ++j) { h += static_cast<double>(mix[j]) * x[j * kH + k]; }
                conf += static_cast<double>(m.confidence[k]) * h;
                mag += std::abs(static_cast<double>(m.confidence[k]) * h);
            }
            for (int r = 0; r < kRank; ++r) {
                conf += static_cast<double>(m.confidence[kH + r]) * e[r];
                mag += std::abs(static_cast<double>(m.confidence[kH + r]) * e[r]);
            }
            const bool conf_ok = std::abs(out.confidence[at] - conf) <= 1.0e-5 * mag + 1.0e-6;
            if (!set_ok || law_error > 1.0 || !draw_ok || !conf_ok) {
                ++failures;
                std::cerr << c.label << " row " << b << " hop " << i << ": candidates "
                          << (set_ok ? "ok" : "WRONG") << ", law error ratio " << law_error
                          << ", draw " << (draw_ok ? "ok" : "WRONG") << ", confidence "
                          << out.confidence[at] << " vs " << conf << '\n';
            }
            y = out.drafts[at];
        }
    }
    std::cout << (failures == 0 ? "PASS " : "FAIL ") << c.label << '\n';
    return failures == 0 ? 0 : 1;
}

// Hop-0 draws of 12 rows with one law (identical logits and anchors, distinct seeds) over many
// seeds against the recorded q: Pearson chi-square over the candidates with expected count >= 5
// (the rest pooled), failing above 60 (probability below 1e-6 at <= 15 degrees of freedom).
int run_distribution(const Model& m, std::int32_t rounds) {
    // Keep the distribution sweep on the 12-row score-kernel specialization.
    constexpr std::int32_t kRows = 12;
    const std::vector<float> one = make_logits(1, 901U);
    std::vector<float> u(static_cast<std::size_t>(kVocab) * kBlock * kRows);
    for (std::int32_t b = 0; b < kRows; ++b) {
        std::copy(one.begin(), one.end(),
                  u.begin() + static_cast<std::ptrdiff_t>(b) * kVocab * kBlock);
    }
    Device d(kRows, 1);
    d.logits    = to_device(u);
    d.residual  = to_device(std::vector<float>(static_cast<std::size_t>(kH) * 4 * kBlock * kRows));
    d.pre       = to_device(std::vector<float>(static_cast<std::size_t>(4) * kBlock * kRows));
    d.anchors   = to_device(std::vector<int>(kRows, 4242));
    d.positions = to_device(std::vector<int>(kRows, 777));
    std::vector<ops::SamplingConfig> configs(kRows);
    for (ops::SamplingConfig& config : configs) {
        config.temperature       = 1.5F;
        config.p_less            = 1;
        config.draft_temperature = 0.7F;
    }
    d.configs = to_device(configs);
    std::vector<double> counts(kC, 0.0);
    std::vector<int> ids0;
    std::vector<float> q0;
    for (std::int32_t round = 0; round < rounds; ++round) {
        for (std::int32_t b = 0; b < kRows; ++b) {
            configs[b].seed =
                0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(round * kRows + b + 1);
        }
        d.configs.copy_from_host(configs.data(), configs.size() * sizeof(ops::SamplingConfig));
        const Outputs out = d.run(m);
        if (ids0.empty()) {
            ids0.assign(out.ids.begin(), out.ids.begin() + kC);
            q0.assign(out.q.begin(), out.q.begin() + kC);
        }
        for (std::int32_t b = 0; b < kRows; ++b) {
            if (!std::equal(ids0.begin(), ids0.end(),
                            out.ids.begin() + static_cast<std::ptrdiff_t>(b) * kC) ||
                !std::equal(q0.begin(), q0.end(),
                            out.q.begin() + static_cast<std::ptrdiff_t>(b) * kC)) {
                std::cerr << "FAIL dspark_draft_sample distribution: rows record different laws\n";
                return 1;
            }
            const auto it = std::find(ids0.begin(), ids0.end(), out.drafts[b]);
            counts[static_cast<std::size_t>(it - ids0.begin())] += 1.0;
        }
    }
    const double n = static_cast<double>(rounds) * kRows;
    double chi2 = 0.0, pooled_expected = 0.0, pooled_observed = 0.0;
    int bins = 0;
    for (int k = 0; k < kC; ++k) {
        const double expected = n * q0[k];
        if (expected < 5.0) {
            pooled_expected += expected;
            pooled_observed += counts[k];
            continue;
        }
        chi2 += (counts[k] - expected) * (counts[k] - expected) / expected;
        ++bins;
    }
    if (pooled_expected >= 5.0) {
        chi2 += (pooled_observed - pooled_expected) * (pooled_observed - pooled_expected) /
                pooled_expected;
        ++bins;
    }
    const bool ok = bins >= 3 && chi2 < 60.0;
    std::cout << (ok ? "PASS" : "FAIL") << " dspark_draft_sample distribution: " << n << " draws, "
              << bins << " bins, chi2 " << chi2 << '\n';
    return ok ? 0 : 1;
}

int thinking_close_sampling() {
    constexpr int batch  = 2;
    constexpr int hops   = 2;
    constexpr int width  = hops + 1;
    constexpr int close  = 128822;
    constexpr int text   = 42;
    constexpr int length = 40;
    const std::vector<int> positions(batch, length + 1);
    const auto positions_dev = to_device(positions);
    const Tensor position_t(positions_dev.p, DType::I32, {batch});

    // The proposal sees the same dominant close in both rows. Zero Markov tables leave the
    // shortlist law determined by those logits, independently of the previous draft.
    const std::vector<std::uint16_t> markov(std::size_t{kVocab} * kRank, 0);
    Model model;
    model.embed_dev      = to_device(markov);
    model.head_dev       = to_device(markov);
    model.confidence_dev = to_device(std::vector<float>(kConf, 0.0F));
    Device draft(batch, hops);
    std::vector<float> proposal(std::size_t{kVocab} * kBlock * batch, -128.0F);
    for (int col = 0; col < kBlock * batch; ++col) {
        proposal[std::size_t{kVocab} * col + close] = 128.0F;
    }
    draft.logits    = to_device(proposal);
    draft.residual  = to_device(std::vector<float>(std::size_t{kH} * 4 * kBlock * batch, 0.0F));
    draft.pre       = to_device(std::vector<float>(4 * kBlock * batch, 0.0F));
    draft.anchors   = to_device(std::vector<int>(batch, text));
    draft.positions = to_device(std::vector<int>(batch, length));

    std::vector<std::uint16_t> plain(std::size_t{kVocab} * batch, f32_to_bf16(-128.0F));
    std::vector<std::uint16_t> verify(std::size_t{kVocab} * width * batch);
    for (int row = 0; row < batch; ++row) {
        auto column   = plain.begin() + std::ptrdiff_t{kVocab} * row;
        column[close] = f32_to_bf16(128.0F);
        column[text]  = f32_to_bf16(0.0F);
        for (int col = 0; col < width; ++col) {
            auto dst = verify.begin() + std::ptrdiff_t{kVocab} * (row * width + col);
            std::copy_n(column, kVocab, dst);
            if (col == hops) { dst[close] = f32_to_bf16(-128.0F); }
        }
    }
    const auto plain_dev  = to_device(plain);
    const auto verify_dev = to_device(verify);
    const Tensor plain_t(plain_dev.p, DType::BF16, {kVocab, batch});
    const Tensor verify_t(verify_dev.p, DType::BF16, {kVocab, width, batch});
    DeviceBuffer picks(batch * sizeof(int));
    Tensor picks_t(picks.p, DType::I32, {batch});
    DeviceBuffer targets(batch * width * sizeof(int));
    Tensor flat_targets(targets.p, DType::I32, {width * batch});
    const auto extents_dev = to_device(std::vector<int>(batch, hops));
    const Tensor extents(extents_dev.p, DType::I32, {batch});
    DeviceBuffer licensed_dev(width * batch * sizeof(int));
    DeviceBuffer counts_dev(batch * sizeof(int));
    DeviceBuffer accepted_dev(batch * sizeof(int));
    Tensor licensed(licensed_dev.p, DType::I32, {width, batch});
    Tensor counts(counts_dev.p, DType::I32, {batch});
    Tensor accepted(accepted_dev.p, DType::I32, {batch});
    DeviceBuffer sample_storage(ops::sampling_workspace_capacity_bytes(kVocab, batch, batch));
    DeviceBuffer accept_storage(ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
        kVocab, hops, hops, batch, batch));

    // All stochastic cases pin a uniform to exactly zero at the stated purpose and hop.
    struct Draw {
        float temperature;
        int p_less;
        ops::SamplePurpose purpose;
        unsigned int sub;
        std::uint64_t seed;
    };

    constexpr Draw draws[] = {
        {0.0F, 0, ops::kSamplePurposePrefill, 0, 0x53d60d93a4cbe88eULL},
        {1.0F, 0, ops::kSamplePurposeSpeculativeAccept, 0, 0xa5f9bef5655bb160ULL},
        {1.0F, 0, ops::kSamplePurposeSpeculativeCorrection, 0, 0x8a532021766c1f56ULL},
        {1.0F, 1, ops::kSamplePurposeSpeculativeBlockAccept, 1, 0x5a1d1bb5654ae48eULL},
        {1.0F, 1, ops::kSamplePurposeSpeculativeBlockAccept, 2, 0x4c04399743687e27ULL},
    };
    for (const Draw& draw : draws) {
        if (uniform(draw.seed, length + 1, draw.purpose, draw.sub) != 0.0) {
            throw std::logic_error("thinking-close fixture did not pin a zero uniform");
        }
        std::vector<ops::SamplingConfig> configs(batch);
        for (auto& cfg : configs) {
            cfg.temperature       = draw.temperature;
            cfg.p_less            = draw.p_less;
            cfg.draft_temperature = 1.0F;
            cfg.seed              = draw.seed;
        }
        configs[0].suppressed_token_count = 1;
        configs[0].suppressed_tokens[0]   = close;
        draft.configs                     = to_device(configs);
        const auto* cfgs = static_cast<const ops::SamplingConfig*>(draft.configs.p);
        for (const auto purpose : {ops::kSamplePurposePrefill, ops::kSamplePurposeDecode}) {
            DeviceArena workspace(DeviceSpan{sample_storage.p, sample_storage.bytes});
            ops::sample(plain_t, picks_t, kVocab, cfgs, position_t, purpose, workspace, nullptr);
            if (from_device<int>(picks.p, batch) != std::vector<int>{text, close}) {
                std::cerr << "FAIL thinking-close plain sampling, purpose " << purpose << '\n';
                return 1;
            }
        }
        const Outputs proposal_out = draft.run(model);
        if (proposal_out.drafts != std::vector<int>(batch * hops, close)) {
            std::cerr << "FAIL thinking-close fixture did not propose the close on both rows\n";
            return 1;
        }
        ops::argmax(verify_t.view({kVocab, width * batch}), flat_targets, kVocab, cfgs, width,
                    nullptr);
        const Tensor target_t(targets.p, DType::I32, {width, batch});
        const Tensor drafts_t(draft.drafts.data(), DType::I32, {hops, batch});
        const Tensor ids_t(draft.ids.data(), DType::I32, {kC, hops, batch});
        const Tensor q_t(draft.q.data(), DType::FP32, {kC, hops, batch});
        auto lengths_dev = to_device(std::vector<int>(batch, length));
        auto anchors_dev = to_device(std::vector<int>(batch, text));
        Tensor lengths(lengths_dev.p, DType::I32, {batch});
        Tensor anchors(anchors_dev.p, DType::I32, {batch});
        DeviceArena workspace(DeviceSpan{accept_storage.p, accept_storage.bytes});
        ops::speculative_accept_greedy_drafts(target_t, verify_t, drafts_t, extents, lengths,
                                              anchors, licensed, counts, accepted, kVocab, cfgs,
                                              workspace, nullptr, &ids_t, &q_t);
        if (from_device<int>(accepted_dev.p, batch) != std::vector<int>{0, hops} ||
            from_device<int>(counts_dev.p, batch) != std::vector<int>{1, width} ||
            from_device<int>(licensed_dev.p, width * batch) !=
                std::vector<int>{text, 0, 0, close, close, text}) {
            std::cerr << "FAIL thinking-close DSpark verification, temperature " << draw.temperature
                      << ", zero uniform purpose " << draw.purpose << " sub " << draw.sub << '\n';
            return 1;
        }
    }
    std::cout << "PASS thinking-close plain and DSpark sampling\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (const int status = require_cuda(); status != 0) { return status; }
    int failures = 0;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--thinking-close") {
            return thinking_close_sampling();
        }
        const bool sanitizer = sanitizer_scope(argc, argv);
        failures += thinking_close_sampling();
        const Model model = make_model(5U);
        failures += run_case(
            model,
            Case{"dspark_draft_sample B=16 K=5 mixed", ops::kDsparkMaxBatch, 5, {1, 0, 2}, 31U});
        failures +=
            run_case(model, Case{"dspark_draft_sample B=12 K=5 mixed", 12, 5, {1, 0, 2}, 31U});
        if (!sanitizer) {
            failures += run_case(model, Case{"dspark_draft_sample B=1 K=5 p-less", 1, 5, {1}, 32U});
            failures += run_case(model, Case{"dspark_draft_sample B=1 K=1 greedy", 1, 1, {0}, 33U});
            failures +=
                run_case(model, Case{"dspark_draft_sample B=4 K=3 sampled", 4, 3, {2, 1}, 34U});
            failures += run_case(
                model, Case{"dspark_draft_sample B=3 K=2 ties", 3, 2, {0, 1}, 35U, true, false});
            failures += run_case(
                model, Case{"dspark_draft_sample B=2 K=2 NaN", 2, 2, {1, 0}, 36U, false, true});
            failures += run_distribution(model, 2000);
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL dspark_draft_sample: " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
