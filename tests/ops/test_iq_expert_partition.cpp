// iq_expert_partition, iq_expert_prefill_routes, iq_expert_prefill_activation, iq_expert_join and
// iq_expert_route_counts: exact oracles at the DeepSeek-V4.1-Flash helper-split geometry (192
// experts, six routes, rounds up to 128 columns, prefill up to 4096; route counts over 40 layers
// with the Forward's padded layer stride, repeated ids and out-of-range ids).
// Every output byte is compared with the oracle's; compact columns past the participant count
// must keep their sentinel bytes. Local sets cover all-local (no participant), none-local and
// random masks, with inactive slots and out-of-range ids (clamped by contract) in some calls.

#include "ninfer/ops/i8g32_activation.h"
#include "ninfer/ops/iq_clamped_experts.h"
#include "ninfer/ops/iq_expert_partition.h"
#include "ninfer/ops/mhc.h"
#include "ninfer/ops/partial_check.h"
#include "core/arena.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <ranges>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;

namespace {

constexpr int kHidden  = ops::kIqExpertHidden;
constexpr int kGroups  = kHidden / 32;
constexpr int kRoutes  = ops::kIqExpertRoutesPerToken;
constexpr int kExperts = ops::kIqExpertsPerLayer;
constexpr int kWords   = ops::kIqExpertMaskWords;

using test::cuda_check;

template <class T>
void upload(const Tensor& t, const std::vector<T>& host) {
    cuda_check(cudaMemcpy(t.data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
               "upload");
}

template <class T>
std::vector<T> download(const Tensor& t, std::size_t count) {
    std::vector<T> host(count);
    cuda_check(cudaMemcpy(host.data(), t.data, count * sizeof(T), cudaMemcpyDeviceToHost),
               "download");
    return host;
}

void fill_bytes(const Tensor& t, int value) {
    cuda_check(cudaMemset(t.data, value, t.bytes()), "memset");
}

bool local_bit(const std::vector<std::uint32_t>& local, int id) {
    const int e = std::clamp(id, 0, kExperts - 1);
    return ((local[static_cast<std::size_t>(e / 32)] >> (e % 32)) & 1U) != 0;
}

// Random ids (with `wild` out-of-range ids), weights and activation.
struct Inputs {
    int tokens = 0;
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
    std::vector<std::int8_t> codes;   // group-major [160][T][32]
    std::vector<float> params;        // group-major [160][T][2]
    std::vector<std::uint32_t> local; // [6]
};

Inputs make_inputs(int tokens, int local_mode, bool wild, std::mt19937_64& rng) {
    Inputs in;
    in.tokens = tokens;
    std::uniform_int_distribution<int> expert(0, kExperts - 1);
    std::uniform_real_distribution<float> weight(0.05F, 1.0F);
    for (int i = 0; i < tokens * kRoutes; ++i) {
        int id = expert(rng);
        if (wild) {
            if (i / kRoutes % 5 == 1 || i % 13 == 0) {
                id = ops::kInactiveExpertRoute;
            } else if (i % 17 == 3) {
                id = i % 2 == 0 ? -5 : 1000;
            }
        }
        in.ids.push_back(id);
        in.weights.push_back(weight(rng));
    }
    in.codes.resize(static_cast<std::size_t>(kGroups) * tokens * 32);
    for (auto& c : in.codes) { c = static_cast<std::int8_t>(static_cast<int>(rng() % 255) - 127); }
    in.params.resize(static_cast<std::size_t>(kGroups) * tokens * 2);
    for (auto& p : in.params) { p = weight(rng); }
    in.local.assign(kWords, 0);
    for (int w = 0; w < kWords; ++w) {
        in.local[static_cast<std::size_t>(w)] = local_mode == 0 ? 0xFFFFFFFFU
                                                : local_mode == 1
                                                    ? 0U
                                                    : static_cast<std::uint32_t>(rng());
    }
    return in;
}

int check_partition(int tokens, int capacity, int local_mode, bool wild, std::mt19937_64& rng) {
    const Inputs in = make_inputs(tokens, local_mode, wild, rng);
    DeviceArena arena(64ULL << 20);
    ops::I8G32Activation x = ops::allocate_i8g32_activation(arena, kHidden, tokens);
    upload(x.codes, in.codes);
    upload(x.group_params, in.params);
    Tensor ids            = arena.alloc(DType::I32, {kRoutes, tokens});
    Tensor weights        = arena.alloc(DType::FP32, {kRoutes, tokens});
    Tensor local          = arena.alloc(DType::I32, {kWords});
    Tensor routed_local   = arena.alloc(DType::I32, {kWords});
    Tensor compact_map    = arena.alloc(DType::I32, {tokens});
    Tensor compact_count  = arena.alloc(DType::I32, {1});
    Tensor compact_codes  = arena.alloc(DType::I8, {kHidden, capacity});
    Tensor compact_scales = arena.alloc(DType::FP32, {kGroups, capacity});
    Tensor compact_ids    = arena.alloc(DType::I32, {kRoutes, capacity});
    Tensor compact_wts    = arena.alloc(DType::FP32, {kRoutes, capacity});
    upload(ids, in.ids);
    upload(weights, in.weights);
    upload(local, in.local);
    for (const Tensor* t : {&routed_local, &compact_map, &compact_count, &compact_codes,
                            &compact_scales, &compact_ids, &compact_wts}) {
        fill_bytes(*t, 0x5A);
    }
    ops::iq_expert_partition(x, ids, weights, local, routed_local, compact_map, compact_count,
                             compact_codes, compact_scales, compact_ids, compact_wts, nullptr);
    test::cuda_synchronize();

    // Oracle.
    std::vector<std::int32_t> map(static_cast<std::size_t>(tokens), -1);
    std::vector<int> source;
    for (int t = 0; t < tokens; ++t) {
        bool participates = false;
        for (int j = 0; j < kRoutes; ++j) {
            const auto id = in.ids[static_cast<std::size_t>(t) * kRoutes + j];
            participates |= id != ops::kInactiveExpertRoute && !local_bit(in.local, id);
        }
        if (participates) {
            map[static_cast<std::size_t>(t)] = static_cast<int>(source.size());
            source.push_back(t);
        }
    }
    const auto n        = static_cast<int>(source.size());
    const std::size_t c = static_cast<std::size_t>(capacity);
    std::vector<std::int8_t> want_codes(c * kHidden, 0x5A);
    std::vector<std::uint8_t> sentinel4(4, 0x5A);
    float sentinel_f        = 0.0F;
    std::int32_t sentinel_i = 0;
    std::memcpy(&sentinel_f, sentinel4.data(), 4);
    std::memcpy(&sentinel_i, sentinel4.data(), 4);
    std::vector<float> want_scales(c * kGroups, sentinel_f);
    std::vector<std::int32_t> want_ids(c * kRoutes, sentinel_i);
    std::vector<float> want_wts(c * kRoutes, sentinel_f);
    for (int r = 0; r < n; ++r) {
        const auto t  = static_cast<std::size_t>(source[static_cast<std::size_t>(r)]);
        const auto rr = static_cast<std::size_t>(r);
        for (int g = 0; g < kGroups; ++g) {
            for (int i = 0; i < 32; ++i) {
                want_codes[rr * kHidden + static_cast<std::size_t>(32 * g + i)] =
                    in.codes[(static_cast<std::size_t>(g) * tokens + t) * 32 + i];
            }
            want_scales[rr * kGroups + g] =
                in.params[(static_cast<std::size_t>(g) * tokens + t) * 2];
        }
        for (int j = 0; j < kRoutes; ++j) {
            const std::int32_t id = in.ids[t * kRoutes + j];
            const bool helper     = id != ops::kInactiveExpertRoute && !local_bit(in.local, id);
            want_ids[rr * kRoutes + j] =
                helper ? std::clamp(id, 0, kExperts - 1) : ops::kInactiveExpertRoute;
            want_wts[rr * kRoutes + j] = helper ? in.weights[t * kRoutes + j] : 0.0F;
        }
    }
    int failures      = 0;
    const auto expect = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("  FAIL partition T=%d C=%d mode %d%s: %s\n", tokens, capacity, local_mode,
                        wild ? " wild" : "", what);
            ++failures;
        }
    };
    const auto bits_equal = [](const auto& a, const auto& b) {
        return a.size() == b.size() &&
               std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0;
    };
    expect(bits_equal(download<std::uint32_t>(routed_local, kWords), in.local), "routed_local");
    expect(download<std::int32_t>(compact_map, map.size()) == map, "compact_map");
    expect(download<std::int32_t>(compact_count, 1)[0] == n, "compact_count");
    expect(download<std::int8_t>(compact_codes, want_codes.size()) == want_codes, "compact_codes");
    expect(bits_equal(download<float>(compact_scales, want_scales.size()), want_scales),
           "compact_scales");
    expect(download<std::int32_t>(compact_ids, want_ids.size()) == want_ids, "compact_ids");
    expect(bits_equal(download<float>(compact_wts, want_wts.size()), want_wts), "compact_weights");
    if (failures == 0) {
        std::printf("  PASS partition T=%d C=%d mode %d%s: %d participants\n", tokens, capacity,
                    local_mode, wild ? " wild" : "", n);
    }
    return failures;
}

int check_prefill_routes(int tokens, bool wild, bool mapped, std::mt19937_64& rng) {
    Inputs in = make_inputs(tokens, 2, wild, rng);
    // Expert zero is remote, so clamping an inactive slot to zero is observable in the packet.
    if (wild) { in.local.front() &= ~1U; }
    DeviceArena arena(16ULL << 20);
    Tensor ids        = arena.alloc(DType::I32, {kRoutes, tokens});
    Tensor weights    = arena.alloc(DType::FP32, {kRoutes, tokens});
    Tensor local      = arena.alloc(DType::I32, {kWords});
    Tensor helper_ids = arena.alloc(DType::I32, {kRoutes, tokens});
    Tensor helper_wts = arena.alloc(DType::FP32, {kRoutes, tokens});
    upload(ids, in.ids);
    upload(weights, in.weights);
    upload(local, in.local);
    Tensor map = arena.alloc(DType::I32, {tokens});
    ops::iq_expert_prefill_routes(ids, weights, local, helper_ids, helper_wts, nullptr,
                                  mapped ? &map : nullptr);
    test::cuda_synchronize();
    std::vector<std::int32_t> want_map(static_cast<std::size_t>(tokens), -1);
    std::vector<std::int32_t> want_ids(in.ids.size());
    std::vector<float> want_wts(in.ids.size());
    for (std::size_t i = 0; i < in.ids.size(); ++i) {
        const auto id     = in.ids[i];
        const bool helper = id != ops::kInactiveExpertRoute && !local_bit(in.local, id);
        want_ids[i]       = helper ? std::clamp(id, 0, kExperts - 1) : ops::kInactiveExpertRoute;
        want_wts[i]       = helper ? in.weights[i] : 0.0F;
        const auto token  = i / kRoutes;
        if (helper) { want_map[token] = static_cast<std::int32_t>(token); }
    }
    const std::vector<float> got_wts = download<float>(helper_wts, want_wts.size());
    const bool ok = download<std::int32_t>(helper_ids, want_ids.size()) == want_ids &&
                    std::memcmp(got_wts.data(), want_wts.data(), want_wts.size() * 4) == 0 &&
                    (!mapped || download<std::int32_t>(map, want_map.size()) == want_map);
    std::printf("  %s prefill routes T=%d%s%s\n", ok ? "PASS" : "FAIL", tokens, wild ? " wild" : "",
                mapped ? " with-map" : "");
    return ok ? 0 : 1;
}

int check_prefill_activation(int tokens, std::mt19937_64& rng) {
    const Inputs in = make_inputs(tokens, 2, false, rng);
    DeviceArena arena(64ULL << 20);
    ops::I8G32Activation x = ops::allocate_i8g32_activation(arena, kHidden, tokens);
    upload(x.codes, in.codes);
    upload(x.group_params, in.params);
    Tensor codes  = arena.alloc(DType::I8, {kHidden, tokens});
    Tensor scales = arena.alloc(DType::FP32, {kGroups, tokens});
    ops::iq_expert_prefill_activation(x, codes, scales, nullptr);
    test::cuda_synchronize();
    std::vector<std::int8_t> want_codes(static_cast<std::size_t>(kHidden) * tokens);
    std::vector<float> want_scales(static_cast<std::size_t>(kGroups) * tokens);
    for (int t = 0; t < tokens; ++t) {
        const auto tt = static_cast<std::size_t>(t);
        for (int g = 0; g < kGroups; ++g) {
            for (int i = 0; i < 32; ++i) {
                want_codes[tt * kHidden + static_cast<std::size_t>(32 * g + i)] =
                    in.codes[(static_cast<std::size_t>(g) * tokens + tt) * 32 + i];
            }
            want_scales[tt * kGroups + g] =
                in.params[(static_cast<std::size_t>(g) * tokens + tt) * 2];
        }
    }
    const std::vector<float> got_scales = download<float>(scales, want_scales.size());
    const bool ok = download<std::int8_t>(codes, want_codes.size()) == want_codes &&
                    std::memcmp(got_scales.data(), want_scales.data(), want_scales.size() * 4) == 0;
    std::printf("  %s prefill activation T=%d\n", ok ? "PASS" : "FAIL", tokens);
    return ok ? 0 : 1;
}

// BF16 bits of a finite value drawn from a wide range, and their exact FP32 widening.
std::uint16_t bf16_bits(float value) {
    std::uint32_t word = 0;
    std::memcpy(&word, &value, 4);
    return static_cast<std::uint16_t>(word >> 16U);
}

float widen(std::uint16_t bits) {
    const std::uint32_t word = static_cast<std::uint32_t>(bits) << 16U;
    float value              = 0.0F;
    std::memcpy(&value, &word, 4);
    return value;
}

// mapped: a decode round's compact map over `columns` remote columns (entries -1, in range and
// past the panel, which clamp to its last column); otherwise the prefill identity.
int check_join(int tokens, int columns, bool mapped, std::mt19937_64& rng) {
    std::normal_distribution<float> value(0.0F, 3.0F);
    std::vector<float> y(static_cast<std::size_t>(kHidden) * tokens);
    for (auto& v : y) { v = value(rng); }
    std::vector<std::uint16_t> remote(static_cast<std::size_t>(kHidden) * columns);
    for (auto& r : remote) { r = bf16_bits(value(rng)); }
    std::vector<std::int32_t> map(static_cast<std::size_t>(tokens));
    std::uniform_int_distribution<int> pick(-1, columns);
    for (auto& m : map) { m = pick(rng); }
    // y FP32 and remote BF16 at T = 4096: 126 MB.
    DeviceArena arena(160ULL << 20);
    Tensor dy = arena.alloc(DType::FP32, {kHidden, tokens});
    Tensor dr = arena.alloc(DType::BF16, {kHidden, columns});
    Tensor dm = arena.alloc(DType::I32, {tokens});
    upload(dy, y);
    upload(dr, remote);
    upload(dm, map);
    ops::iq_expert_join(dr, mapped ? &dm : nullptr, dy, nullptr);
    test::cuda_synchronize();
    std::vector<float> want = y;
    for (int t = 0; t < tokens; ++t) {
        const int c = mapped ? std::clamp(map[static_cast<std::size_t>(t)], -1, columns - 1) : t;
        if (c < 0) { continue; }
        for (int d = 0; d < kHidden; ++d) {
            const auto at = static_cast<std::size_t>(t) * kHidden + static_cast<std::size_t>(d);
            want[at] =
                y[at] +
                widen(remote[static_cast<std::size_t>(c) * kHidden + static_cast<std::size_t>(d)]);
        }
    }
    const std::vector<float> got = download<float>(dy, want.size());
    const bool ok                = std::memcmp(got.data(), want.data(), want.size() * 4) == 0;
    std::printf("  %s join T=%d C=%d%s\n", ok ? "PASS" : "FAIL", tokens, columns,
                mapped ? " mapped" : "");
    return ok ? 0 : 1;
}

// A prefill packet is full-width, but the two joins must ignore columns without a route.
// At 2^24 the FP32 shared 1 rounds away if added before the BF16 cancellation term.
int check_single_role_prefill_join() {
    constexpr int kTokens  = 3;
    constexpr int kElems   = kHidden * kTokens;
    constexpr float kLocal = 0x1p24F;
    DeviceArena arena(2U << 20);
    const Tensor ids      = arena.alloc(DType::I32, {kRoutes, kTokens});
    const Tensor weights  = arena.alloc(DType::FP32, {kRoutes, kTokens});
    const Tensor excluded = arena.alloc(DType::I32, {kWords});
    Tensor helper_ids     = arena.alloc(DType::I32, {kRoutes, kTokens});
    Tensor helper_weights = arena.alloc(DType::FP32, {kRoutes, kTokens});
    Tensor map            = arena.alloc(DType::I32, {kTokens});
    Tensor routed         = arena.alloc(DType::FP32, {kHidden, kTokens});
    const Tensor shared   = arena.alloc(DType::FP32, {kHidden, kTokens});
    const Tensor remote   = arena.alloc(DType::BF16, {kHidden, kTokens});
    Tensor residual       = arena.alloc(DType::FP32, {kHidden, ops::kMhcCopies, kTokens});
    const Tensor post     = arena.alloc(DType::FP32, {ops::kMhcCopies, kTokens});
    const Tensor comb     = arena.alloc(DType::FP32, {16, kTokens});

    std::vector<std::int32_t> routes(kRoutes * kTokens, ops::kInactiveExpertRoute);
    // Expert 0 is primary-owned. Expert 1 is owned by the active role for this layer.
    routes[0]           = 1;
    routes[kRoutes]     = 0;
    routes[2 * kRoutes] = 1;
    std::vector<std::uint32_t> local(kWords, ~0U);
    local[0] &= ~2U;
    upload(ids, routes);
    upload(weights, std::vector<float>(routes.size(), 1.0F));
    upload(excluded, local);
    upload(shared, std::vector<float>(kElems, 1.0F));
    std::vector<std::uint16_t> reply(kElems, bf16_bits(-kLocal));
    std::fill_n(reply.begin() + 2 * kHidden, kHidden, bf16_bits(-kLocal + 65536.0F));
    upload(remote, reply);
    upload(post, std::vector<float>(ops::kMhcCopies * kTokens, 1.0F));
    upload(comb, std::vector<float>(16 * kTokens, 0.0F));

    int failures = 0;
    for (const bool hot : {true, false}) {
        upload(routed, std::vector<float>(kElems, kLocal));
        upload(residual, std::vector<float>(kElems * ops::kMhcCopies, 0.0F));
        ops::iq_expert_prefill_routes(ids, weights, excluded, helper_ids, helper_weights, nullptr,
                                      &map);
        ops::MhcWritePartials partials{
            .shared = shared, .remote = {}, .remote_map = {}, .remote_check = {}};
        if (hot) {
            ops::iq_expert_join(remote, &map, routed, nullptr);
        } else {
            partials.remote     = remote;
            partials.remote_map = map;
        }
        ops::mhc_write(routed, residual, post, comb, residual, nullptr, nullptr, &partials);
        const auto got = download<float>(residual, kElems * ops::kMhcCopies);
        const std::array expected{hot ? 1.0F : 0.0F, kLocal, hot ? 65537.0F : 65536.0F};
        const bool ok =
            download<std::int32_t>(map, kTokens) == std::vector{0, -1, 2} &&
            std::ranges::equal(got, std::views::iota(std::size_t{0}, got.size()) |
                                        std::views::transform([&](std::size_t i) {
                                            return expected[i / (kHidden * ops::kMhcCopies)];
                                        }));
        std::printf("  %s sparse %s-only prefill join\n", ok ? "PASS" : "FAIL",
                    hot ? "Hot" : "Cold");
        failures += ok ? 0 : 1;
    }
    return failures;
}

// The checks of both prefill joins against a scalar classification of every BF16 bit pattern. The
// remote panel holds all 65,536 patterns; the map drops one column and repeats another, so values
// that no token adds must not count and values added twice count twice. Counters accumulate over
// calls, a clean join leaves both the counters and the host word alone, and the sums are those of
// the unchecked join.
int check_partial_checks() {
    constexpr int kColumns           = 13; // 13 x 5,120 values hold every pattern.
    constexpr std::uint16_t kLimit   = (127 + 30) << 7;
    constexpr std::uint16_t kInf     = ops::kBf16InfinityBits;
    constexpr std::size_t kMhcValues = std::size_t{kHidden} * ops::kMhcCopies * kColumns;
    std::vector<std::uint16_t> patterns(std::size_t{kHidden} * kColumns);
    for (std::size_t i = 0; i < patterns.size(); ++i) {
        patterns[i] = static_cast<std::uint16_t>(i);
    }
    std::vector<std::int32_t> map(kColumns);
    for (int t = 0; t < kColumns; ++t) { map[static_cast<std::size_t>(t)] = t; }
    map[2] = -1;
    map[5] = 6;

    DeviceArena arena(8U << 20);
    Tensor remote     = arena.alloc(DType::BF16, {kHidden, kColumns});
    Tensor dmap       = arena.alloc(DType::I32, {kColumns});
    Tensor y          = arena.alloc(DType::FP32, {kHidden, kColumns});
    const Tensor f    = arena.alloc(DType::FP32, {kHidden, kColumns});
    const Tensor zero = arena.alloc(DType::FP32, {kHidden, kColumns});
    Tensor residual   = arena.alloc(DType::FP32, {kHidden, ops::kMhcCopies, kColumns});
    const Tensor post = arena.alloc(DType::FP32, {ops::kMhcCopies, kColumns});
    const Tensor comb = arena.alloc(DType::FP32, {16, kColumns});
    upload(dmap, map);
    upload(f, std::vector<float>(patterns.size(), 1.0F));
    upload(zero, std::vector<float>(patterns.size(), 0.0F));
    upload(post, std::vector<float>(std::size_t{ops::kMhcCopies} * kColumns, 1.0F));
    upload(comb, std::vector<float>(std::size_t{16} * kColumns, 0.0F));
    DeviceBuffer counts(sizeof(ops::PartialFaultCounts));
    const PinnedHostBuffer raised(sizeof(std::uint32_t));
    auto& word = *static_cast<std::uint32_t*>(raised.data());
    const ops::PartialCheck check{.counts = static_cast<ops::PartialFaultCounts*>(counts.p),
                                  .raised = &word,
                                  .magnitude_limit = kLimit};

    // Runs one join of `panel` and returns its output bits: the routed sum or the residual.
    const auto join = [&](bool write, bool mapped, const std::vector<std::uint16_t>& panel,
                          const ops::PartialCheck& with) {
        upload(remote, panel);
        upload(y, std::vector<float>(patterns.size(), 1.0F));
        upload(residual, std::vector<float>(kMhcValues, 0.0F));
        if (write) {
            const ops::MhcWritePartials partials{.shared       = zero,
                                                 .remote       = remote,
                                                 .remote_map   = mapped ? dmap : Tensor(),
                                                 .remote_check = with};
            ops::mhc_write(f, residual, post, comb, residual, nullptr, nullptr, &partials);
        } else {
            ops::iq_expert_join(remote, mapped ? &dmap : nullptr, y, nullptr, with);
        }
        test::cuda_synchronize();
        return write ? download<std::uint32_t>(residual, kMhcValues)
                     : download<std::uint32_t>(y, patterns.size());
    };
    const auto found = [&] {
        ops::PartialFaultCounts value{};
        counts.copy_to_host(&value, sizeof(value));
        return value;
    };

    int failures = 0;
    for (const bool write : {false, true}) {
        for (const bool mapped : {false, true}) {
            ops::PartialFaultCounts want{};
            std::vector<std::uint16_t> clean = patterns;
            for (int t = 0; t < kColumns; ++t) {
                const int c = mapped ? map[static_cast<std::size_t>(t)] : t;
                for (int d = 0; c >= 0 && d < kHidden; ++d) {
                    const std::uint16_t magnitude = patterns[static_cast<std::size_t>(c) * kHidden +
                                                             static_cast<std::size_t>(d)] &
                                                    0x7FFFU;
                    if (magnitude >= kInf) {
                        ++want.nonfinite;
                    } else if (magnitude > kLimit) {
                        ++want.out_of_range;
                    }
                }
            }
            for (auto& bits : clean) {
                if ((bits & 0x7FFFU) > kLimit) {
                    bits = static_cast<std::uint16_t>((bits & 0x8000U) | kLimit);
                }
            }
            counts.fill();
            word             = 0;
            const bool kept  = join(write, mapped, clean, check) == join(write, mapped, clean, {});
            const auto none  = found();
            const bool quiet = none.nonfinite == 0 && none.out_of_range == 0 && word == 0;
            const bool same =
                join(write, mapped, patterns, check) == join(write, mapped, patterns, {});
            static_cast<void>(join(write, mapped, patterns, check));
            const auto twice   = found();
            const bool counted = twice.nonfinite == 2 * want.nonfinite &&
                                 twice.out_of_range == 2 * want.out_of_range && word == 1;
            const bool ok      = kept && quiet && same && counted;
            std::printf("  %s partial check %s%s: nonfinite=%u out_of_range=%u\n",
                        ok ? "PASS" : "FAIL", write ? "mhc_write" : "iq_expert_join",
                        mapped ? " mapped" : "", want.nonfinite, want.out_of_range);
            failures += ok ? 0 : 1;
        }
    }

    const auto rejects = [&](const ops::PartialCheck& bad) {
        try {
            ops::iq_expert_join(remote, nullptr, y, nullptr, bad);
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    const bool refused =
        rejects({.counts = check.counts, .raised = nullptr, .magnitude_limit = 0}) &&
        rejects({.counts = check.counts, .raised = check.raised, .magnitude_limit = kInf}) &&
        rejects({.counts = nullptr, .raised = check.raised});
    std::printf("  %s invalid partial checks\n", refused ? "PASS" : "FAIL");
    return failures + (refused ? 0 : 1);
}

// Route counts of `layers` layers of `tokens` columns, the ids of layer l at element l * stride,
// counts starting from random values; ids repeat within a layer (a narrow `spread` of experts)
// and some are out of range (clamped by contract). Layer 0 has one live anchor routing to
// nonzero experts and an inactive tail, so routing any inactive slot to expert 0 fails the count
// check. Words between layers must stay untouched.
int check_route_counts(int tokens, int layers, int spread, std::mt19937_64& rng) {
    const std::int64_t stride = (std::int64_t{kRoutes} * tokens + 3) / 4 * 4 + 4;
    std::vector<std::int32_t> ids(static_cast<std::size_t>(stride * layers), -7);
    std::uniform_int_distribution<int> pick(0, spread - 1);
    std::uniform_int_distribution<int> wild(0, 99);
    for (int l = 0; l < layers; ++l) {
        for (int i = 0; i < kRoutes * tokens; ++i) {
            const int roll = wild(rng);
            auto& id       = ids[static_cast<std::size_t>(l * stride + i)];
            if (l == 0) {
                id = i < kRoutes ? 1 + i : ops::kInactiveExpertRoute;
            } else {
                id = roll == 0 ? -3 : roll == 1 ? kExperts + 5 : (pick(rng) * 7 + l) % kExperts;
            }
        }
    }
    std::vector<std::int64_t> counts(static_cast<std::size_t>(kExperts) * layers);
    std::uniform_int_distribution<std::int64_t> start(0, 1LL << 40);
    for (auto& c : counts) { c = start(rng); }
    std::vector<std::int64_t> want = counts;
    for (int l = 0; l < layers; ++l) {
        std::vector<bool> routed(kExperts, false);
        for (int i = 0; i < kRoutes * tokens; ++i) {
            const auto id = ids[static_cast<std::size_t>(l * stride + i)];
            if (id != ops::kInactiveExpertRoute) {
                routed[static_cast<std::size_t>(std::clamp(id, 0, kExperts - 1))] = true;
            }
        }
        for (int e = 0; e < kExperts; ++e) {
            if (routed[static_cast<std::size_t>(e)]) {
                ++want[static_cast<std::size_t>(l) * kExperts + static_cast<std::size_t>(e)];
            }
        }
    }
    DeviceArena arena(static_cast<std::size_t>(ids.size() * 4 + counts.size() * 8) + (1U << 16));
    Tensor dids    = arena.alloc(DType::I32, {static_cast<std::int32_t>(ids.size())});
    Tensor dcounts = arena.alloc(DType::I64, {kExperts, layers});
    upload(dids, ids);
    upload(dcounts, counts);
    Tensor view(dids.data, DType::I32, {kRoutes, tokens, layers});
    view.nb[2] = stride * 4;
    ops::iq_expert_route_counts(view, dcounts, nullptr);
    test::cuda_synchronize();
    const bool ok = download<std::int64_t>(dcounts, counts.size()) == want &&
                    download<std::int32_t>(dids, ids.size()) == ids;
    std::printf("  %s route counts T=%d L=%d spread=%d\n", ok ? "PASS" : "FAIL", tokens, layers,
                spread);
    return ok ? 0 : 1;
}

int check_ragged_route_counts() {
    constexpr int kTokens = 3;
    constexpr std::array<std::int32_t, 6> offsets{0, 193, 450, 759, 1079, 1208};
    constexpr int kLayers = static_cast<int>(offsets.size()) - 1;
    constexpr int kStride = kRoutes * kTokens + 6;
    std::vector<std::int32_t> ids(kStride * kLayers, 77);
    const auto inactive = ops::kInactiveExpertRoute;
    std::vector<std::int64_t> counts(offsets.back());
    std::iota(counts.begin(), counts.end(), std::int64_t{1} << 33);
    auto want = counts;
    for (int layer = 0; layer < kLayers; ++layer) {
        const int last = offsets[layer + 1] - offsets[layer] - 1;
        const std::array row{last, last, -3, last + 10, 9 + layer, inactive};
        for (int t = 0; t < kTokens; ++t) {
            const auto offset = static_cast<std::ptrdiff_t>(layer) * kStride +
                                static_cast<std::ptrdiff_t>(t) * kRoutes;
            std::ranges::copy(row, ids.begin() + offset);
        }
        // Count each distinct live ID once, without writing into the following layer.
        for (const int id : {0, last, 9 + layer}) { want[offsets[layer] + id] += 2; }
    }
    DeviceArena arena(1U << 16);
    Tensor dids     = arena.alloc(DType::I32, {static_cast<std::int32_t>(ids.size())});
    Tensor dcounts  = arena.alloc(DType::I64, {offsets.back()});
    Tensor doffsets = arena.alloc(DType::I32, {kLayers + 1});
    upload(dids, ids);
    upload(dcounts, counts);
    upload(doffsets, std::vector<std::int32_t>(offsets.begin(), offsets.end()));
    Tensor view(dids.data, DType::I32, {kRoutes, kTokens, kLayers});
    view.nb[2] = kStride * sizeof(std::int32_t);
    for (int round = 0; round < 2; ++round) {
        ops::iq_expert_route_counts(view, dcounts, nullptr, doffsets);
    }
    test::cuda_synchronize();
    const bool ok = download<std::int64_t>(dcounts, counts.size()) == want;
    std::printf("  %s ragged route counts (193/257/309/320/129, two rounds)\n",
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

} // namespace

int main() {
    if (const int status = test::require_cuda(); status != 0) { return status; }
    try {
        std::mt19937_64 rng(20261129);
        int failures = check_single_role_prefill_join();
        failures += check_partial_checks();
        for (const int tokens : {1, 5, 16, 31, 32, 33, 64, 96, ops::kIqPartitionMaxTokens}) {
            for (const int mode : {0, 1, 2}) {
                failures += check_partition(tokens, tokens, mode, false, rng);
            }
            failures += check_partition(tokens, tokens + 3, 2, true, rng);
        }
        for (const int tokens : {1, 300, 4096}) {
            failures += check_prefill_routes(tokens, false, false, rng);
            failures += check_prefill_routes(tokens, true, false, rng);
            failures += check_prefill_routes(tokens, true, true, rng);
        }
        for (const int tokens : {1, 37, 4096}) {
            failures += check_prefill_activation(tokens, rng);
        }
        for (const int tokens : {1, 7, ops::kIqPartitionMaxTokens}) {
            failures += check_join(tokens, tokens, true, rng);
        }
        failures += check_join(ops::kIqPartitionMaxTokens, 40, true, rng);
        for (const int tokens : {1, 300, 4096}) {
            failures += check_join(tokens, tokens, false, rng);
        }
        for (const int tokens : {1, 16, 72, ops::kIqPartitionMaxTokens, 4096}) {
            failures += check_route_counts(tokens, 40, 3, rng);
            failures += check_route_counts(tokens, 40, kExperts, rng);
        }
        failures += check_route_counts(1, 1, kExperts, rng);
        failures += check_ragged_route_counts();
        std::printf("%s iq_expert_partition\n", failures == 0 ? "OK" : "FAIL");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "iq_expert_partition: %s\n", e.what());
        return 1;
    }
}
