// Exact pair mailbox qualification. The CPU is the publisher of the two response slots;
// neither a HIP context nor a model is needed. The separate Op/transfer chain is the CUDA
// control, and a scalar per-route gather supplies the exact packets and the FP32 result.
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/expert_mailbox.h"
#include "ninfer/ops/iq_clamped_experts.h"
#include "ninfer/ops/iq_expert_partition.h"
#include "ninfer/ops/partial_check.h"
#include "ninfer/ops/sqrt_softplus_route.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace ninfer;
constexpr int kHidden                  = ops::kIqExpertHidden;
constexpr int kGroups                  = kHidden / 32;
constexpr int kRoutes                  = ops::kIqExpertRoutesPerToken;
constexpr int kExperts                 = ops::kIqExpertsPerLayer;
constexpr float kRouteScale            = 2.5F;
constexpr int kMask                    = ops::kIqExpertMaskWords;
constexpr int kStride                  = ops::kIqPairMaskStrideWords;
constexpr int kCapacity                = ops::kIqPartitionMaxTokens;
constexpr std::uint32_t kLayer         = 1;
constexpr std::uint64_t kFirstSequence = 0x12345678U;
constexpr ops::IqPairRoundCost kCosts{{1, 1, 1}, {2, 2, 2}, {10'000, 10, 100}};
constexpr ExpertMailboxGeometry kGeometry{kLayer + 1,
                                          kRoutes,
                                          kGroups * sizeof(float),
                                          kHidden * sizeof(ExpertDecodeResult),
                                          {kHidden, kGroups * sizeof(float)},
                                          true};

enum class Routes { Both, Mixed, Local, Hot, Cold };
enum class Copy { None, ToPrimary, ToHot, ToCold };
enum class Fault { None, HotInvalidCrossAbort, ColdInvalid, HotSealed };
enum class Publish { Separate, Pair, RankedPair };
enum class Pricing { Layer, Record };
// Damaged puts non-finite and implausible values into both banks' responses.
enum class Response { Clean, Damaged };

constexpr std::uint16_t kPartialLimit = (127 + 30) << 7; // 2^30

void require(bool ok, const char* what) {
    if (!ok) { throw std::runtime_error(what); }
}

int index_of(std::int32_t id) { return std::clamp(id, 0, ops::kIqExpertsPerLayer - 1); }

int durable_owner(int expert) {
    if (expert == 1 || expert == 256 || expert == 275 || expert == 308) { return 1; }
    // Expert 191 wins a route at width 192, keeping Cold active when expert 2 runs on Primary.
    return expert == 2 || expert == 191 || expert == 192 || expert == 200 || expert == 286 ||
                   expert == kExperts - 1
               ? 2
               : 0;
}

// Each copy fixture stocks exactly one candidate and makes the durable owner the bottleneck.
// Moving it saves 10,000 ns in record reads; wire costs cannot erase the saving.
int owner(int expert, Copy copy) {
    if (expert == 2 && copy == Copy::ToPrimary) { return 0; }
    if (expert == 0 && copy == Copy::ToHot) { return 1; }
    if (expert == 0 && copy == Copy::ToCold) { return 2; }
    return durable_owner(expert);
}

bool primary_offload(Copy copy) { return copy == Copy::ToHot || copy == Copy::ToCold; }

struct Input {
    int tokens, group_stride;
    Copy copy;
    std::vector<std::int8_t> codes;
    std::vector<float> params, weights, local;
    std::vector<std::int32_t> ids;

    Input(int columns, Routes pattern, Copy copies)
        : tokens(columns), group_stride(columns + 3), copy(copies),
          codes(static_cast<std::size_t>(group_stride) * kHidden),
          params(static_cast<std::size_t>(group_stride) * kGroups * 2),
          weights(static_cast<std::size_t>(tokens) * kRoutes),
          local(static_cast<std::size_t>(tokens) * kHidden), ids(weights.size()) {
        for (std::size_t i = 0; i < codes.size(); ++i) {
            codes[i] = static_cast<std::int8_t>(static_cast<int>((i * 43 + i / 37) % 255) - 127);
        }
        for (std::size_t i = 0; i < params.size(); i += 2) {
            params[i]     = static_cast<float>(i + 1) * 0x1p-16F;
            params[i + 1] = -params[i]; // Not a wire plane.
        }
        for (int t = 0; t < tokens; ++t) {
            const auto row    = static_cast<std::size_t>(t) * kRoutes;
            const auto routes = pattern == Routes::Both || (pattern == Routes::Mixed && t % 4 == 1)
                                    ? Routes::Both
                                : pattern != Routes::Mixed ? pattern
                                : t % 4 == 0               ? Routes::Local
                                : t % 4 == 2               ? Routes::Cold
                                                           : Routes::Hot;
            const std::array<std::int32_t, kRoutes> column{
                -21,
                routes == Routes::Both || routes == Routes::Hot ? 1 : 0,
                routes == Routes::Both || routes == Routes::Cold ? 2 : 0,
                routes == Routes::Both ? 222 : 0,
                0,
                routes == Routes::Hot ? 1 : 0};
            std::copy(column.begin(), column.end(), ids.data() + row);
        }
        for (std::size_t i = 0; i < weights.size(); ++i) {
            weights[i] = i % 7 == 0 ? -0.0F : static_cast<float>(i + 1) * 0x1p-10F;
        }
        for (std::size_t i = 0; i < local.size(); ++i) {
            local[i] = i % kHidden == 0 ? 1.0F : i % 7 == 0 ? -0.0F : -0.25F;
        }
    }
};

struct RouterInput {
    std::vector<float> logits;
    std::vector<float> bias;
    int width;
    int stride;
};

// Choose inputs with represented scores exactly zero (exp(-128) underflows in FP32) or the
// roots of exact squares large enough for FP32 softplus to be x. The independent full sort
// uses float comparisons, not router keys. Include cross-warp ties, NaNs and ties with unequal
// unbiased scores, including interleaved large and small terms that expose sum order.
RouterInput rank_fixture(Input& in, int width) {
    const int stride = width == 192 ? 192 : width <= 224 ? 224 : kExperts;
    RouterInput router{std::vector<float>(static_cast<std::size_t>(in.tokens) * stride),
                       std::vector<float>(static_cast<std::size_t>(stride)), width, stride};
    for (int e = 0; e < stride; ++e) {
        router.bias[e] = e % 31 == 0 ? -0x1p24F : static_cast<float>(e % 3 - 2);
    }
    router.bias[31] = -0x1p24F + 2.0F;
    router.bias[62] = -0x1p24F + 4.0F;
    router.bias[65] = -10.0F;
    router.bias[97] = router.bias[129] = router.bias[161] = -12.0F;
    if (primary_offload(in.copy)) { router.bias[0] = 0.0F; }
    std::fill(router.bias.begin() + width, router.bias.end(), 1.0e9F);
    for (int t = 0; t < in.tokens; ++t) {
        std::array<float, kExperts> score{};
        std::array<int, kExperts> order{};
        const auto offset = static_cast<std::size_t>(t) * stride;
        for (int e = 0; e < width; ++e) {
            float s = 0.0F;
            if (e == 0 && primary_offload(in.copy)) {
                s = 32.0F;
            } else if (t % 6 == 1 && e % 31 == 0) {
                s = 0x1p24F;
            } else if (t % 6 == 1 && e % 32 == 1) {
                s = 13.0F;
            } else if ((t == 3 || in.tokens == 1) && (e == 1 || e == 2 || e == width - 1)) {
                // Both helper packets must consume the ranks, including the mirrored candidate.
                s = 25.0F;
            } else if (t % 6 >= 2 && (43 * e + 57 * t) % 191 < 87) {
                s = static_cast<float>(12 + ((e ^ t) % 5));
            }
            if (t == 2 && (e == 5 || e == 74)) {
                constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
                s                    = e == 5 ? kNan : -kNan;
            }
            score[e]                  = s;
            router.logits[offset + e] = s == 0.0F ? -128.0F : std::isnan(s) ? s : s * s;
            order[e]                  = e;
        }
        std::stable_sort(order.begin(), order.begin() + width, [&](int a, int b) {
            const float left  = score[a] + router.bias[a];
            const float right = score[b] + router.bias[b];
            return !std::isnan(left) && (std::isnan(right) || left > right);
        });
        const auto winners = std::span(order).first<kRoutes>();
        const float total  = std::accumulate(winners.begin(), winners.end(), 0.0F,
                                             [&](float sum, int e) { return sum + score[e]; });
        for (std::size_t r = 0; r < winners.size(); ++r) {
            const auto i  = static_cast<std::size_t>(t) * kRoutes + r;
            in.ids[i]     = winners[r];
            in.weights[i] = score[winners[r]] / (total + 1e-20F) * kRouteScale;
        }
    }
    return router;
}

using Mask = std::array<std::uint32_t, kMask>;

Mask excluded(int bank) {
    Mask mask{};
    for (int e = 0; e < ops::kIqExpertsPerLayer; ++e) {
        if (durable_owner(e) != bank + 1) { mask[e / 32] |= 1U << (e % 32); }
    }
    return mask;
}

std::uint16_t partial(int bank, int compact, int hidden, bool includes_primary) {
    // (+1 + 2^24) - 2^24 is +0, not +1. Other elements encode the compact row and bank.
    if (hidden == 0) { return bank == 0 ? 0x4b80 : 0xcb80; }
    // Encode the offloaded primary route in the returned BF16 value, not just the row map.
    const auto offloaded = includes_primary ? 0x100U : 0U;
    return static_cast<std::uint16_t>(0x3e00U + offloaded +
                                      (static_cast<unsigned>(compact * 5 + hidden) % 256) +
                                      (bank == 0 ? 0 : 0x8000U));
}

struct DamagedValue {
    int bank, hidden;
    std::uint16_t bits;
};

// In the last compact row of a bank, spread over the first and last lanes and vector units.
constexpr std::array kDamage{
    DamagedValue{0, 0, 0x7fc0},               // NaN
    DamagedValue{0, kHidden - 1, 0xff80},     // -infinity
    DamagedValue{1, 7, 0x7f80},               // +infinity
    DamagedValue{1, 2 * 8 * 256, 0x7f81},     // signalling NaN pattern, third unit of lane 0
    DamagedValue{1, 2048, kPartialLimit + 1}, // smallest implausible magnitude
    DamagedValue{1, 2049, 0xff7f},            // largest finite magnitude, negative
    DamagedValue{1, 2050, kPartialLimit}};    // largest plausible magnitude
constexpr std::array<ops::PartialFaultCounts, 2> kDamageCounts{{{2, 0}, {2, 2}}};

float widened(std::uint16_t bits) { return std::bit_cast<float>(std::uint32_t{bits} << 16U); }

struct Packet {
    std::vector<std::int32_t> map, ids;
    std::vector<float> weights, scales;
    std::vector<std::int8_t> codes;
    std::uint32_t count = 0;

    [[nodiscard]] std::uint64_t word(std::uint64_t sequence, std::uint32_t columns) const {
        return expert_decode_word(sequence, kLayer,
                                  count == 0 ? ExpertDecodeStatus::Skip : ExpertDecodeStatus::Work,
                                  columns, count);
    }
};

Packet expected_packet(const Input& in, int bank) {
    Packet out;
    for (int t = 0; t < in.tokens; ++t) {
        const auto row = static_cast<std::size_t>(t) * kRoutes;
        const std::span column(in.ids.data() + row, kRoutes);
        const auto owned = [&](int id) { return owner(index_of(id), in.copy) == bank + 1; };
        if (!std::ranges::any_of(column, owned)) {
            out.map.push_back(-1);
            continue;
        }
        out.map.push_back(static_cast<std::int32_t>(out.count++));
        for (std::size_t i = 0; i < column.size(); ++i) {
            out.ids.push_back(owned(column[i]) ? index_of(column[i]) : -1);
            out.weights.push_back(owned(column[i]) ? in.weights[row + i] : 0.0F);
        }
        for (int g = 0; g < kGroups; ++g) {
            const auto from   = static_cast<std::size_t>(g) * in.group_stride + t;
            const auto* codes = in.codes.data() + from * 32;
            out.codes.insert(out.codes.end(), codes, codes + 32);
            out.scales.push_back(in.params[from * 2]);
        }
    }
    if (in.copy == (bank == 0 ? Copy::ToHot : Copy::ToCold)) {
        require(std::ranges::find(out.ids, 0) != out.ids.end(),
                "fixture must route the primary record to the stocked helper");
    }
    return out;
}

std::vector<float> expected_output(const Input& in, const std::array<Packet, 2>& packets,
                                   Fault fault) {
    auto out = in.local;
    for (int bank = 0; bank < 2; ++bank) {
        if (fault == Fault::HotInvalidCrossAbort || (fault == Fault::HotSealed && bank == 0) ||
            (fault == Fault::ColdInvalid && bank == 1)) {
            continue;
        }
        for (int t = 0; t < in.tokens; ++t) {
            const auto token = static_cast<std::size_t>(t);
            const auto row   = packets[bank].map[token];
            if (row < 0) { continue; }
            const std::span ids(packets[bank].ids.data() + static_cast<std::size_t>(row) * kRoutes,
                                kRoutes);
            const bool includes_primary = std::ranges::find(ids, 0) != ids.end();
            for (int h = 0; h < kHidden; ++h) {
                out[token * kHidden + h] += widened(partial(bank, row, h, includes_primary));
            }
        }
    }
    return out;
}

// CPU replay of the separate path: compute the selected exclusion bitset, mask all metadata,
// then gather the surviving columns' A8 planes. Do not use the scalar oracle's packet builder.
void check_cpu(const Input& in, const std::array<Packet, 2>& packets) {
    auto y = in.local;
    for (int bank = 0; bank < 2; ++bank) {
        auto mask = excluded(bank);
        if (in.copy == Copy::ToPrimary && bank == 1) { mask[0] |= 1U << 2; }
        if (in.copy == (bank == 0 ? Copy::ToHot : Copy::ToCold)) { mask[0] &= ~1U; }
        const auto& want = packets[bank];
        int compact      = 0;
        for (int t = 0; t < in.tokens; ++t) {
            const auto token = static_cast<std::size_t>(t);
            std::array<std::int32_t, kRoutes> ids{};
            for (std::size_t r = 0; r < ids.size(); ++r) {
                const int e = index_of(in.ids[token * kRoutes + r]);
                ids[r]      = ((mask[e / 32] >> (e % 32)) & 1U) != 0U ? -1 : e;
            }
            if (std::ranges::all_of(ids, [](int id) { return id == -1; })) {
                require(want.map[token] == -1, "CPU absent row");
                continue;
            }
            require(want.map[token] == compact, "CPU compact order");
            const auto row = static_cast<std::size_t>(compact);
            require(std::equal(ids.begin(), ids.end(), want.ids.data() + row * kRoutes),
                    "CPU compact ids");
            for (std::size_t r = 0; r < ids.size(); ++r) {
                const float w = ids[r] == -1 ? 0.0F : in.weights[token * kRoutes + r];
                require(std::bit_cast<std::uint32_t>(w) ==
                            std::bit_cast<std::uint32_t>(want.weights[row * kRoutes + r]),
                        "CPU weight bits");
            }
            const bool includes_primary = std::ranges::find(ids, 0) != ids.end();
            for (int h = 0; h < kHidden; ++h) {
                const auto g            = static_cast<std::size_t>(h / 32);
                const auto group_column = g * in.group_stride + token;
                require(in.codes[group_column * 32 + h % 32] == want.codes[row * kHidden + h],
                        "CPU activation bits");
                require(in.params[group_column * 2] == want.scales[row * kGroups + g],
                        "CPU scale bits");
                y[token * kHidden + h] += widened(partial(bank, compact, h, includes_primary));
            }
            ++compact;
        }
        const auto word = want.word(kFirstSequence + bank, static_cast<std::uint32_t>(in.tokens));
        require(expert_decode_sequence(word) == kFirstSequence + bank &&
                    expert_decode_packet_valid(word, kLayer, in.tokens) &&
                    expert_decode_compact(word) == static_cast<std::uint32_t>(compact),
                "CPU request word");
    }
    const auto want = expected_output(in, packets, Fault::None);
    require(std::memcmp(want.data(), y.data(), y.size() * sizeof(float)) == 0, "CPU join bits");
}

struct alignas(128) WireMemory {
    ExpertWireControl control;
    ExpertWireCancellation cancellation;
    ExpertWireFailure cuda_failure, hip_failure;
    ExpertDecodeHeader request, response;
    alignas(128) std::array<std::int8_t, kCapacity * kHidden> codes;
    alignas(128) std::array<float, kCapacity * kGroups> scales;
    alignas(128) std::array<std::int32_t, kCapacity * kRoutes> ids;
    alignas(128) std::array<float, kCapacity * kRoutes> weights;
    alignas(128) std::array<ExpertDecodeResult, kCapacity * kHidden> partial;
};

static_assert(offsetof(WireMemory, scales) - offsetof(WireMemory, codes) == kCapacity * kHidden);

struct ReleaseMapped {
    void operator()(WireMemory* host) const noexcept {
        if (cudaFreeHost(host) != cudaSuccess) { std::terminate(); }
    }
};

std::unique_ptr<WireMemory, ReleaseMapped> allocate_mapped() {
    void* pointer = nullptr;
    CUDA_CHECK(cudaHostAlloc(&pointer, sizeof(WireMemory), cudaHostAllocMapped));
    return std::unique_ptr<WireMemory, ReleaseMapped>(
        std::construct_at(static_cast<WireMemory*>(pointer)));
}

struct MockBank {
    std::unique_ptr<WireMemory, ReleaseMapped> host = allocate_mapped();
    DeviceBuffer times{sizeof(ExpertCudaRoundTimes)};
    ExpertMailboxView view{};
    Tensor map, count, local, codes, scales, ids, weights, remote;

    MockBank(DeviceArena& arena, int tokens, ExpertImportRoute route)
        : map(arena.alloc(DType::I32, {tokens})), count(arena.alloc(DType::I32, {1})),
          local(arena.alloc(DType::I32, {kMask})),
          codes(arena.alloc(DType::I8, {kHidden, kCapacity})),
          scales(arena.alloc(DType::FP32, {kGroups, kCapacity})),
          ids(arena.alloc(DType::I32, {kRoutes, kCapacity})),
          weights(arena.alloc(DType::FP32, {kRoutes, kCapacity})),
          remote(arena.alloc(DType::BF16, {kHidden, kCapacity})) {
        void* alias = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&alias, host.get(), 0));
        auto* device       = static_cast<WireMemory*>(alias);
        view.control       = &device->control;
        view.cancellation  = &device->cancellation;
        view.failure       = &device->cuda_failure;
        view.peer_failure  = &device->hip_failure;
        view.slots[kLayer] = {&device->request, &device->response, &device->codes,
                              &device->ids,     &device->weights,  &device->partial};
        view.cuda_times    = static_cast<ExpertCudaRoundTimes*>(times.p);
        view.geometry      = kGeometry;
        view.capacity      = kCapacity;
        view.ring          = ExpertDecodeRing::Primary;
        view.import_route  = route;
    }

    [[nodiscard]] ops::IqPairMailboxBank bank() const {
        return {view, static_cast<std::int32_t*>(map.data),
                static_cast<std::uint32_t*>(count.data)};
    }

    void start(std::uint64_t sequence, std::uint32_t columns, bool sealed) {
        host->control      = {sequence, columns, 0};
        host->cancellation = {};
        host->cuda_failure = {ExpertWireError::None, ExpertWireSide::Cuda, 0, 0,
                              ExpertDecodeRing::Primary};
        host->hip_failure  = {ExpertWireError::None, ExpertWireSide::Hip, 0, 0,
                              ExpertDecodeRing::Primary};
        host->request      = {
            .word = expert_decode_word(sequence - 1, kLayer, ExpertDecodeStatus::Skip, columns, 0)};
        host->response = host->request;
        if (sealed) {
            host->hip_failure = {ExpertWireError::Helper, ExpertWireSide::Hip, sequence, kLayer,
                                 ExpertDecodeRing::Primary};
            host->response    = {
                expert_decode_word(sequence, kLayer, ExpertDecodeStatus::Failed, 0, 0), sequence};
        }
        host->codes.fill(0x7e);
        host->scales.fill(-1.0F);
        host->ids.fill(-7);
        host->weights.fill(-1.0F);
        CUDA_CHECK(cudaMemset(remote.data, 0,
                              remote.bytes())); // Separate join output is unlicensed on fault.
        times.fill();
    }

    void respond(const Packet& expected, int role, bool invalid, Response response) const {
        const auto& control = host->control;
        for (std::uint32_t row = 0; row < expected.count && !invalid; ++row) {
            const std::span published_ids(host->ids.data() + std::size_t{row} * kRoutes, kRoutes);
            const bool includes_primary =
                std::ranges::find(published_ids, 0) != published_ids.end();
            for (int h = 0; h < kHidden; ++h) {
                host->partial[std::size_t{row} * kHidden + h] =
                    partial(role, static_cast<int>(row), h, includes_primary);
            }
        }
        if (response == Response::Damaged) {
            for (const auto& [bank, hidden, bits] : kDamage) {
                if (bank != role) { continue; }
                host->partial[std::size_t{expected.count - 1} * kHidden + hidden] = bits;
            }
        }
        const auto word = invalid
                              ? expert_decode_word(control.sequence, 0, ExpertDecodeStatus::Work,
                                                   control.tokens, expected.count)
                              : expected.word(control.sequence, control.tokens);
        std::atomic_ref(host->response.word).store(word, std::memory_order_release);
    }
};

void await(const auto& ready, const char* what) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(4);
    while (!ready()) {
        require(std::chrono::steady_clock::now() < until, what);
        std::this_thread::yield();
    }
}

void check_bank(const MockBank& bank, const Packet& packet, ExpertWireError failure,
                bool write_blocked) {
    const auto& host = *bank.host;
    const auto& ctrl = host.control;
    require(host.request.copy_guard == 0, "request writer guard was not released");
    require(host.cuda_failure.code == failure, "unexpected per-bank CUDA failure");
    if (failure != ExpertWireError::None) {
        require(host.cuda_failure.side == ExpertWireSide::Cuda &&
                    host.cuda_failure.sequence == ctrl.sequence &&
                    host.cuda_failure.layer == kLayer &&
                    host.cuda_failure.ring == ExpertDecodeRing::Primary,
                "failure attribution");
    }
    const auto expected_word = write_blocked
                                   ? expert_decode_word(ctrl.sequence - 1, kLayer,
                                                        ExpertDecodeStatus::Skip, ctrl.tokens, 0)
                                   : packet.word(ctrl.sequence, ctrl.tokens);
    require(host.request.word == expected_word, "request bits");
    const auto check_plane = [write_blocked,
                              count = packet.count](const auto& actual, const auto& prefix,
                                                    std::size_t width, auto untouched) {
        const auto written = write_blocked ? 0 : count * width;
        if (written != 0) {
            require(std::memcmp(actual.data(), prefix.data(), written * sizeof(untouched)) == 0,
                    "compact packet prefix bytes");
        }
        require(std::all_of(actual.begin() + static_cast<std::ptrdiff_t>(written), actual.end(),
                            [untouched](auto value) { return value == untouched; }),
                "publish touched an unused or sealed payload row");
    };
    check_plane(host.codes, packet.codes, kHidden, std::int8_t{0x7e});
    check_plane(host.scales, packet.scales, kGroups, -1.0F);
    check_plane(host.ids, packet.ids, kRoutes, std::int32_t{-7});
    check_plane(host.weights, packet.weights, kRoutes, -1.0F);
    std::vector<std::int32_t> map(packet.map.size());
    std::uint32_t count = 0;
    CUDA_CHECK(cudaMemcpy(map.data(), bank.map.data, bank.map.bytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&count, bank.count.data, sizeof(count), cudaMemcpyDeviceToHost));
    require(map == packet.map && count == packet.count, "compact map/count");
}

void check_device(const DeviceContext& device, const Input& in,
                  const std::array<Packet, 2>& packets, Publish publish, Fault fault,
                  const RouterInput* router = nullptr, Pricing pricing = Pricing::Layer,
                  Response response = Response::Clean) {
    DeviceArena arena(std::size_t{8} << 20);
    auto x                 = ops::allocate_i8g32_activation(arena, kHidden, in.group_stride);
    auto ids               = arena.alloc(DType::I32, {kRoutes, in.tokens});
    auto weights           = arena.alloc(DType::FP32, {kRoutes, in.tokens});
    auto y                 = arena.alloc(DType::FP32, {kHidden, in.tokens});
    auto partition         = arena.alloc(DType::I32, {kStride, ops::kIqPairPartitionPlanes});
    const auto eligibility = arena.alloc(DType::I32, {kStride, ops::kIqPairEligibilityPlanes});
    std::array<MockBank, 2> mock{MockBank(arena, in.tokens, ExpertImportRoute::Split48),
                                 MockBank(arena, in.tokens, ExpertImportRoute::Mapped)};
    const auto upload = [](const Tensor& tensor, const auto& host) {
        CUDA_CHECK(cudaMemcpy(tensor.data, host.data(), tensor.bytes(), cudaMemcpyHostToDevice));
    };
    upload(x.codes, in.codes);
    upload(x.group_params, in.params);
    x = ops::i8g32_activation_columns(x, 0, in.tokens);
    Tensor logits;
    Tensor bias;
    if (router != nullptr) {
        logits = arena.alloc(DType::FP32, {router->stride, in.tokens});
        bias   = arena.alloc(DType::FP32, {router->stride});
        upload(logits, router->logits);
        upload(bias, router->bias);
    } else {
        upload(ids, in.ids);
        upload(weights, in.weights);
    }
    std::array<std::uint32_t, kStride * ops::kIqPairEligibilityPlanes> copies{};
    for (int e = 0; e < kExperts; ++e) {
        const int side = durable_owner(e);
        if (side != 0) { copies[(side - 1) * kStride + e / 32] |= 1U << (e % 32); }
    }
    auto costs        = kCosts;
    const bool mirror = in.copy != Copy::None;
    if (in.copy == Copy::ToPrimary) { copies[ops::kIqPairPrimaryCopyPlane * kStride] = 1U << 2; }
    if (primary_offload(in.copy)) {
        const std::size_t plane = in.copy == Copy::ToHot ? 2 : 3;
        copies[plane * kStride] = 1U;
        costs                   = {{10'000, 1, 1}, {2, 2, 2}, {3, 3, 3}};
    }
    upload(eligibility, copies);
    if (pricing == Pricing::Record) {
        // The single candidate dominates the durable bottleneck. Charging it on the
        // destination instead must select the same exact packet and local mask as the oracle.
        std::array<std::uint32_t, 3 * kExperts> reads;
        for (std::size_t row = 0; row < kExperts; ++row) {
            reads[3 * row]     = costs.primary.record_ns;
            reads[3 * row + 1] = costs.hot.record_ns;
            reads[3 * row + 2] = costs.cold.record_ns;
        }
        reads[3 * 2 + 2]   = 0xfff0'0000U;
        const auto service = arena.alloc(DType::I32, {3, kExperts});
        upload(service, reads);
        costs.mixed_record_ns = static_cast<const std::uint32_t*>(service.data);
        costs.launch_ns[0]    = 3000;
        costs.launch_ns[1]    = 2000;
        costs.launch_ns[2]    = 5000;
    }
    const auto mask = [&](std::size_t plane) {
        return Tensor(static_cast<std::int32_t*>(partition.data) + plane * kStride, DType::I32,
                      {kMask});
    };
    std::array<Tensor, 2> durable{arena.alloc(DType::I32, {kMask}),
                                  arena.alloc(DType::I32, {kMask})};
    for (int bank = 0; bank < 2; ++bank) { upload(durable[bank], excluded(bank)); }
    const ops::IqPairMailbox views{mock[0].bank(), mock[1].bank()};
    const auto primary = mask(0);
    const ops::IqPairMailboxDispatch dispatch =
        mirror ? ops::IqPairMailboxDispatch{ops::IqPairMirrorDispatch{eligibility, costs, primary}}
               : ops::IqPairMailboxDispatch{ops::IqPairDurableMasks{durable}};
    const auto stream = device.stream;
    const auto reject = [](const auto& call, const char* what) {
        try {
            call();
        } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error(what);
    };
    if (publish == Publish::Pair && in.copy == Copy::ToPrimary && in.tokens == 47) {
        auto aliased   = views;
        aliased[1].map = aliased[0].map;
        reject(
            [&] {
                ops::iq_pair_mailbox_publish(x, ids, weights, dispatch, aliased, kLayer, stream);
            },
            "pair publish accepted overlapping bank maps");
        aliased[1].map = views[1].map;
        // The last live group lies beyond the logical byte count of this padded column slice.
        aliased[1].count = reinterpret_cast<std::uint32_t*>(
            static_cast<std::int8_t*>(x.codes.data) + (kGroups - 1) * x.codes.nb[2]);
        reject(
            [&] {
                ops::iq_pair_mailbox_publish(x, ids, weights, dispatch, aliased, kLayer, stream);
            },
            "pair publish accepted a count overlapping the last activation group");
        reject(
            [&] {
                const Tensor bad_primary(eligibility.data, DType::I32, {kMask});
                ops::iq_pair_mailbox_publish(
                    x, ids, weights, ops::IqPairMirrorDispatch{eligibility, kCosts, bad_primary},
                    views, kLayer, stream);
            },
            "pair publish accepted primary output overlapping eligibility");
        aliased[1].count = views[1].count;
        aliased[1].map   = static_cast<std::int32_t*>(y.data);
        reject([&] { ops::iq_pair_mailbox_acquire_join(aliased, kLayer, y, stream); },
               "pair join accepted an output overlapping a bank map");

        constexpr int kWide    = ops::kIqPairRouteMaxTokens + 1;
        const auto wide_logits = arena.alloc(DType::FP32, {kExperts, kWide});
        const auto wide_bias   = arena.alloc(DType::FP32, {kExperts});
        auto wide_ids          = ids.slice(1, 0, kWide);
        auto wide_weights      = weights.slice(1, 0, kWide);
        const auto wide_x      = ops::i8g32_activation_columns(x, 0, kWide);
        reject(
            [&] {
                ops::iq_pair_route_publish(wide_x, wide_logits, wide_bias, kRouteScale, wide_ids,
                                           wide_weights, dispatch, views, kLayer, stream);
            },
            "ranked pair publish accepted T above the fused width limit");
    }
    if (publish == Publish::RankedPair && in.copy == Copy::ToPrimary &&
        in.tokens == ops::kIqPairRouteMaxTokens && fault == Fault::None) {
        Tensor aliased_weights(ids.data, DType::FP32, {kRoutes, in.tokens});
        reject(
            [&] {
                ops::iq_pair_route_publish(x, logits, bias, kRouteScale, ids, aliased_weights,
                                           dispatch, views, kLayer, stream);
            },
            "ranked pair publish accepted overlapping route IDs and weights");
        auto aliased   = views;
        aliased[1].map = static_cast<std::int32_t*>(ids.data);
        reject(
            [&] {
                ops::iq_pair_route_publish(x, logits, bias, kRouteScale, ids, weights, dispatch,
                                           aliased, kLayer, stream);
            },
            "ranked pair publish accepted a Cold map overlapping the Hot route IDs");
    }
    DeviceBuffer fault_counts(kDamageCounts.size() * sizeof(ops::PartialFaultCounts));
    const PinnedHostBuffer raised(sizeof(std::uint32_t));
    auto& raised_word = *static_cast<std::uint32_t*>(raised.data());
    const auto check  = [&](std::size_t bank) {
        return ops::PartialCheck{.counts =
                                     static_cast<ops::PartialFaultCounts*>(fault_counts.p) + bank,
                                 .raised          = &raised_word,
                                 .magnitude_limit = kPartialLimit};
    };
    const std::array checks{check(0), check(1)};
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    definition.capture(stream, [&] {
        if (publish == Publish::RankedPair) {
            ops::iq_pair_route_publish(x, logits, bias, kRouteScale, ids, weights, dispatch, views,
                                       kLayer, stream, router->width);
            ops::iq_pair_mailbox_acquire_join(views, kLayer, y, stream, checks);
        } else if (publish == Publish::Pair) {
            ops::iq_pair_mailbox_publish(x, ids, weights, dispatch, views, kLayer, stream);
            ops::iq_pair_mailbox_acquire_join(views, kLayer, y, stream, checks);
        } else {
            if (router != nullptr) {
                ops::sqrt_softplus_route(logits, bias, kRouteScale, ids, weights, stream, {},
                                         router->width);
            }
            if (mirror) {
                ops::iq_pair_round_partition(ids, eligibility, costs, partition, stream);
            }
            for (int bank = 0; bank < 2; ++bank) {
                auto& m = mock[bank];
                ops::iq_expert_partition(x, ids, weights, mirror ? mask(bank + 1) : durable[bank],
                                         m.local, m.map, m.count, m.codes, m.scales, m.ids,
                                         m.weights, stream);
                expert_mailbox_cuda_publish(m.view, kLayer, m.codes.data, m.scales.data, m.ids.data,
                                            m.weights.data, views[bank].count, in.tokens, stream);
            }
            for (int bank = 0; bank < 2; ++bank) {
                const auto& m = mock[bank];
                expert_mailbox_cuda_acquire(m.view, kLayer, views[bank].count, m.remote.data,
                                            stream);
                ops::iq_expert_join(m.remote, &m.map, y, stream,
                                    checks[static_cast<std::size_t>(bank)]);
            }
        }
    });
    graph.instantiate(definition);
    // Hot's preposted failure installs a seal even in the narrow fixture. Only Split48 DMA
    // honors the seal on publication; a mapped request is written but its response still drains.
    const bool hot_failed = fault == Fault::HotSealed;
    const bool hot_write_blocked =
        hot_failed && in.tokens >= static_cast<int>(kExpertMailboxDmaTokens);
    const bool cross_abort = fault == Fault::HotInvalidCrossAbort;
    std::array<ExpertCudaPacketTimes, 2> previous{};
    for (const auto sequence : {kFirstSequence, kFirstSequence + 3}) {
        for (int bank = 0; bank < 2; ++bank) {
            mock[bank].start(sequence + bank, in.tokens, bank == 0 && hot_failed);
        }
        upload(y, in.local);
        fault_counts.fill();
        raised_word = 0;
        if (router != nullptr) {
            CUDA_CHECK(cudaMemset(ids.data, 0xff, ids.bytes()));
            CUDA_CHECK(cudaMemset(weights.data, 0xff, weights.bytes()));
        }
        // The nonblocking graph stream does not wait for legacy-stream fixture uploads and
        // resets. In particular, a late poison fill can overwrite ranks the graph just wrote.
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
        graph.launch(stream);
        try {
            for (int bank = 0; bank < 2; ++bank) {
                if (bank == 0 && hot_write_blocked) { continue; }
                auto& header = mock[bank].host->request;
                await(
                    [&] {
                        return expert_decode_sequence(
                                   std::atomic_ref(header.word).load(std::memory_order_acquire)) ==
                               sequence + bank;
                    },
                    "CUDA did not publish the current request word");
            }
            // Cold is published first, but cannot outrank Hot's acquire or FP32 add.
            if (!cross_abort) {
                mock[1].respond(packets[1], 1, fault == Fault::ColdInvalid, response);
            }
            if (!hot_failed) { mock[0].respond(packets[0], 0, cross_abort, response); }
            if (cross_abort) {
                auto& failure = mock[0].host->cuda_failure.code;
                await(
                    [&] {
                        return std::atomic_ref(failure).load(std::memory_order_acquire) ==
                               ExpertWireError::Protocol;
                    },
                    "Hot did not latch its root fault");
                auto& cold = *mock[1].host;
                std::atomic_ref(cold.cancellation.sequence)
                    .store(cold.control.sequence, std::memory_order_release);
            }
        } catch (...) {
            for (auto& m : mock) {
                std::atomic_ref(m.host->cancellation.sequence)
                    .store(m.host->control.sequence, std::memory_order_release);
            }
            device.synchronize();
            throw;
        }
        device.synchronize();
        check_bank(mock[0], packets[0],
                   cross_abort ? ExpertWireError::Protocol : ExpertWireError::None,
                   hot_write_blocked);
        check_bank(mock[1], packets[1],
                   cross_abort                   ? ExpertWireError::Cancelled
                   : fault == Fault::ColdInvalid ? ExpertWireError::Protocol
                                                 : ExpertWireError::None,
                   false);
        if (mirror) {
            Mask want{}, actual{};
            for (int e = 0; e < ops::kIqExpertsPerLayer; ++e) {
                if (owner(e, in.copy) == 0) { want[e / 32] |= 1U << (e % 32); }
            }
            CUDA_CHECK(
                cudaMemcpy(actual.data(), primary.data, primary.bytes(), cudaMemcpyDeviceToHost));
            require(actual == want, "primary inclusion bits");
        }
        if (router != nullptr) {
            std::vector<std::int32_t> actual_ids(in.ids.size());
            std::vector<float> actual_weights(in.weights.size());
            CUDA_CHECK(
                cudaMemcpy(actual_ids.data(), ids.data, ids.bytes(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(actual_weights.data(), weights.data, weights.bytes(),
                                  cudaMemcpyDeviceToHost));
            require(actual_ids == in.ids, "selected expert IDs and rank order");
            require(std::memcmp(actual_weights.data(), in.weights.data(), weights.bytes()) == 0,
                    "selected route weight bits");
        }
        if (publish != Publish::Separate || fault == Fault::None) {
            auto want = expected_output(in, packets, fault);
            std::vector<float> actual(want.size());
            CUDA_CHECK(cudaMemcpy(actual.data(), y.data, y.bytes(), cudaMemcpyDeviceToHost));
            if (response == Response::Damaged) {
                // The damaged sums are not licensed; every other element must be unaffected.
                for (const auto& [bank, hidden, bits] : kDamage) {
                    const auto& map = packets[bank].map;
                    const auto row =
                        std::ranges::find(map, static_cast<std::int32_t>(packets[bank].count) - 1);
                    const auto at = static_cast<std::size_t>(row - map.begin()) * kHidden + hidden;
                    want[at]      = actual[at];
                }
            }
            require(std::memcmp(actual.data(), want.data(), y.bytes()) == 0, "CUDA FP32 join bits");
        }
        // A failed bank's payload is never read, so it is never classified either.
        std::array<ops::PartialFaultCounts, 2> found{};
        fault_counts.copy_to_host(found.data(), sizeof(found));
        const bool damaged = response == Response::Damaged;
        for (std::size_t bank = 0; bank < found.size(); ++bank) {
            const auto want = damaged ? kDamageCounts[bank] : ops::PartialFaultCounts{};
            // The separate path joins the zeros of its unlicensed panel on a fault.
            require(found[bank].nonfinite == want.nonfinite &&
                        found[bank].out_of_range == want.out_of_range,
                    "partial check counts");
        }
        require(raised_word == (damaged ? 1U : 0U), "partial check host word");
        std::array<ExpertCudaPacketTimes, 2> stamps{};
        for (int bank = 0; bank < 2; ++bank) {
            ExpertCudaRoundTimes times{};
            mock[bank].times.copy_to_host(&times, sizeof(times));
            stamps[bank]  = times.cuda[0][kLayer];
            const auto& s = stamps[bank];
            require((bank == 0 && hot_write_blocked ? s.publish_end == 0
                                                    : s.publish_end > previous[bank].acquire_end) &&
                        s.acquire_start >= s.publish_end && s.acquire_start <= s.acquire_end &&
                        (packets[bank].count != 0 || s.acquire_start == s.acquire_end),
                    "bank timestamps must be fresh, ordered, and zero-wait for SKIP");
        }
        require(stamps[0].acquire_end <= stamps[1].acquire_start,
                "Hot wait must precede Cold wait");
        previous = stamps;
    }
}

void check_mixed(const DeviceContext& device) {
    Input narrow(ops::kIqPairRouteMaxTokens, Routes::Both, Copy::ToPrimary);
    const auto router = rank_fixture(narrow, 320);
    const std::array ranked{expected_packet(narrow, 0), expected_packet(narrow, 1)};
    check_device(device, narrow, ranked, Publish::RankedPair, Fault::None, &router,
                 Pricing::Record);
    Input wide(49, Routes::Mixed, Copy::ToPrimary);
    const std::array packets{expected_packet(wide, 0), expected_packet(wide, 1)};
    for (const auto path : {Publish::Pair, Publish::Separate}) {
        check_device(device, wide, packets, path, Fault::None, nullptr, Pricing::Record);
    }
}

void check_damaged(const DeviceContext& device) {
    for (const int tokens : {1, ops::kIqPairRouteMaxTokens}) {
        Input narrow(tokens, Routes::Both, Copy::None);
        const auto router = rank_fixture(narrow, 192);
        const std::array ranked{expected_packet(narrow, 0), expected_packet(narrow, 1)};
        check_device(device, narrow, ranked, Publish::RankedPair, Fault::None, &router,
                     Pricing::Layer, Response::Damaged);
    }
    const Input wide(128, Routes::Mixed, Copy::None);
    const std::array packets{expected_packet(wide, 0), expected_packet(wide, 1)};
    for (const auto path : {Publish::Pair, Publish::Separate}) {
        check_device(device, wide, packets, path, Fault::None, nullptr, Pricing::Layer,
                     Response::Damaged);
    }
}

// Layers with fewer experts than the cal1 core, in the smaller router bucket.
void check_narrow(const DeviceContext* device) {
    for (const int width : {129, 173, 191}) {
        for (const int tokens : {4, ops::kIqPairRouteMaxTokens}) {
            Input in(tokens, Routes::Both, Copy::None);
            const auto router = rank_fixture(in, width);
            const std::array packets{expected_packet(in, 0), expected_packet(in, 1)};
            require(std::ranges::all_of(in.ids, [&](int id) { return id < width; }),
                    "a padding row must never win a route");
            if (device == nullptr) {
                check_cpu(in, packets);
            } else {
                check_device(*device, in, packets, Publish::Separate, Fault::None, &router);
                check_device(*device, in, packets, Publish::RankedPair, Fault::None, &router);
            }
        }
    }
}

void run(bool cpu) {
    struct Case {
        int tokens;
        Routes routes;
        Copy copy;
        Fault fault = Fault::None;
    };

    constexpr std::array cases{Case{1, Routes::Both, Copy::None},
                               Case{4, Routes::Local, Copy::None},
                               Case{7, Routes::Hot, Copy::None},
                               Case{12, Routes::Cold, Copy::None},
                               Case{33, Routes::Mixed, Copy::None},
                               Case{47, Routes::Mixed, Copy::ToPrimary},
                               Case{48, Routes::Both, Copy::None},
                               Case{48, Routes::Both, Copy::ToHot},
                               Case{48, Routes::Both, Copy::ToCold},
                               Case{96, Routes::Mixed, Copy::ToPrimary},
                               Case{128, Routes::Mixed, Copy::ToPrimary},
                               Case{128, Routes::Both, Copy::None},
                               Case{17, Routes::Both, Copy::None, Fault::HotInvalidCrossAbort},
                               Case{19, Routes::Both, Copy::None, Fault::ColdInvalid},
                               Case{48, Routes::Both, Copy::None, Fault::HotSealed}};
    const auto check = [&](const DeviceContext* device) {
        for (const auto& [tokens, pattern, copy, fault] : cases) {
            const Input in(tokens, pattern, copy);
            const std::array packets{expected_packet(in, 0), expected_packet(in, 1)};
            if (device == nullptr) {
                check_cpu(in, packets);
            } else {
                check_device(*device, in, packets, Publish::Separate, fault);
                check_device(*device, in, packets, Publish::Pair, fault);
            }
        }
        for (const int width : {257, 276, 287, 309, 320}) {
            Input in(4, Routes::Both, Copy::None);
            const auto router = rank_fixture(in, width);
            const std::array packets{expected_packet(in, 0), expected_packet(in, 1)};
            const auto& high = packets[durable_owner(width - 1) - 1].ids;
            require(std::ranges::find(high, width - 1) != high.end(),
                    "wide last-warp winner must be sent to its helper");
            if (device == nullptr) {
                check_cpu(in, packets);
            } else {
                check_device(*device, in, packets, Publish::Separate, Fault::None, &router);
                check_device(*device, in, packets, Publish::RankedPair, Fault::None, &router);
            }
        }
        for (const int tokens : {1, 4, ops::kIqPairRouteMaxTokens}) {
            for (const Copy copy : {Copy::None, Copy::ToPrimary, Copy::ToHot, Copy::ToCold}) {
                if (primary_offload(copy) && tokens != ops::kIqPairRouteMaxTokens) { continue; }
                Input in(tokens, Routes::Both, copy);
                const auto router = rank_fixture(in, tokens == 1 ? 193 : tokens == 4 ? 201 : 192);
                const std::array packets{expected_packet(in, 0), expected_packet(in, 1)};
                const bool check_faults =
                    tokens == ops::kIqPairRouteMaxTokens && !primary_offload(copy);
                if (check_faults) {
                    require(packets[0].count != 0 && packets[1].count != 0,
                            "ranked fault fixture must reach both banks");
                }
                if (device == nullptr) {
                    check_cpu(in, packets);
                } else {
                    check_device(*device, in, packets, Publish::Separate, Fault::None, &router);
                    check_device(*device, in, packets, Publish::RankedPair, Fault::None, &router);
                    if (check_faults) {
                        for (const Fault fault :
                             {Fault::HotSealed, Fault::HotInvalidCrossAbort, Fault::ColdInvalid}) {
                            check_device(*device, in, packets, Publish::RankedPair, fault, &router);
                        }
                    }
                }
            }
        }
    };
    if (cpu) {
        check(nullptr);
        check_narrow(nullptr);
    } else {
        const DeviceContext device;
        check(&device);
        check_narrow(&device);
        check_mixed(device);
        check_damaged(device);
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool cpu       = argc == 2 && std::string_view(argv[1]) == "--cpu";
        const bool sanitizer = argc == 2 && std::string_view(argv[1]) == "--sanitizer";
        const bool narrow    = argc == 2 && std::string_view(argv[1]) == "--narrow";
        require(argc == 1 || cpu || sanitizer || narrow,
                "usage: ninfer_iq_pair_mailbox_test [--cpu | --sanitizer | --narrow]");
        if (narrow) {
            const DeviceContext device;
            check_narrow(&device);
        } else if (sanitizer) {
            const DeviceContext device;
            check_mixed(device);
            check_damaged(device);
        } else {
            run(cpu);
        }
        std::printf("OK iq_pair_mailbox (%s)\n", cpu ? "CPU" : "CUDA");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "iq_pair_mailbox: %s\n", error.what());
        return 1;
    }
}
