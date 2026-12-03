#include "ninfer/ops/moe_helper_contract.h"
#include "ops/moe_expert_record_reference.h"
#include "runtime/expert_offload/expert_helper.h"
#include "runtime/expert_offload/expert_helper_device.h"
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::runtime::expert_offload;

namespace {
// The MoE family's mailbox geometry (expert_mailbox_geometry): 48 layers, BF16 [2560] activations,
// ten routes, BF16 [2560] partials; A8 prefill is E4M3 [2560] with one FP32 row scale.
constexpr ExpertMailboxGeometry kGeometry{
    .layers       = 48,
    .routes       = 10,
    .scale_bytes  = 0,
    .result_bytes = 5120,
    .prefill_a8   = {.activation_bytes = 2560, .scale_bytes = 4},
    .prefill_a16  = true};
constexpr std::size_t kExpertDecodeResultBytes = kGeometry.result_bytes;
static_assert(!helper_round_pipelined(HelperPipeline::Enabled, 4, 4));
static_assert(helper_round_pipelined(HelperPipeline::Enabled, 5, 3));
static_assert(!helper_round_pipelined(HelperPipeline::Enabled, 5, 2));
static_assert(helper_round_pipelined(HelperPipeline::Enabled, 12, 4));
static_assert(!helper_round_pipelined(HelperPipeline::Enabled, 7, 7));
static_assert(!helper_round_pipelined(HelperPipeline::Disabled, 7, 3));

void check(cudaError_t status) {
    if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}

struct Primary {
    cudaStream_t stream  = nullptr;
    std::uint32_t* count = nullptr;

    Primary() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        try {
            void* allocated = nullptr;
            check(cudaMalloc(&allocated, sizeof(std::uint32_t)));
            count = static_cast<std::uint32_t*>(allocated);
            check(cudaMemsetAsync(count, 0, sizeof(std::uint32_t), stream));
            check(cudaStreamSynchronize(stream));
        } catch (...) {
            if (count != nullptr && cudaFree(count) != cudaSuccess) { std::terminate(); }
            if (cudaStreamDestroy(stream) != cudaSuccess) { std::terminate(); }
            throw;
        }
    }

    ~Primary() {
        if (cudaStreamSynchronize(stream) != cudaSuccess || cudaFree(count) != cudaSuccess ||
            cudaStreamDestroy(stream) != cudaSuccess) {
            std::terminate();
        }
    }
};

struct CudaBuffer {
    void* data = nullptr;

    explicit CudaBuffer(std::size_t bytes) { check(cudaMalloc(&data, bytes)); }

    ~CudaBuffer() {
        if (cudaFree(data) != cudaSuccess) { std::terminate(); }
    }

    CudaBuffer(const CudaBuffer&)            = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;
};

// Zero-job exchange through the production graph: N = T compact tokens whose route entries are
// all inactive, so every layer moves the full request and response payloads while the helper Op
// computes no job and writes exact zero rows. CUDA serializes publish -> acquire per layer, so
// one round is 48 complete exchange round trips with no expert arithmetic on either card. Every
// layer's response rows [0, T) must be exactly zero, and the median round wall time measures the
// exchange floor per layer.
void zero_job_exchange(ExpertMailbox& mailbox, ExpertHelperExecution& execution, Primary& primary,
                       const HipStream& hip) {
    constexpr std::size_t kCapacity = ops::kMoeHelperMaxTokens, kLayers = 48;
    CudaBuffer x(kCapacity * kExpertActivationBytes), ids(kCapacity * 40), weights(kCapacity * 40),
        partial(kLayers * kCapacity * kExpertDecodeResultBytes);
    check(cudaMemset(x.data, 0x3c, kCapacity * kExpertActivationBytes));
    check(cudaMemset(ids.data, 0xff, kCapacity * 40)); // kMoeHelperInactiveExpert in every entry
    check(cudaMemset(weights.data, 0, kCapacity * 40));
    // T4..24 take the mapped request copy and the Op's completion signal; T64 and T96 the request
    // DMA, the grouped route and the mailbox's publish kernel.
    for (const std::uint32_t t : {4U, 16U, 24U, 64U, 96U}) {
        const std::size_t layer_bytes = t * kExpertDecodeResultBytes;
        std::vector<ExpertDecodeResult> response(kLayers * layer_bytes /
                                                 sizeof(ExpertDecodeResult));
        check(cudaMemcpy(primary.count, &t, sizeof(t), cudaMemcpyHostToDevice));
        std::vector<double> rounds;
        for (unsigned round = 0; round < 21; ++round) {
            // Poison both the CUDA output and every response payload, so exact zeros prove that
            // the Op wrote rows [0, T) before the response word published them.
            check(cudaMemset(partial.data, 0x7f, kLayers * layer_bytes));
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                check(cudaMemset(mailbox.cuda_view(ExpertDecodeRing::Primary).slots[l].partial,
                                 0x7f, layer_bytes));
            }
            check(cudaDeviceSynchronize());
            const auto start = std::chrono::steady_clock::now();
            static_cast<void>(mailbox.begin(t, 0, primary.stream, hip));
            try {
                execution.launch(t, 0);
                for (std::uint32_t l = 0; l < kLayers; ++l) {
                    expert_mailbox_cuda_publish(mailbox.cuda_view(ExpertDecodeRing::Primary), l,
                                                x.data, nullptr, ids.data, weights.data,
                                                primary.count, t, primary.stream);
                    expert_mailbox_cuda_acquire(
                        mailbox.cuda_view(ExpertDecodeRing::Primary), l, primary.count,
                        static_cast<std::byte*>(partial.data) + l * layer_bytes, primary.stream);
                }
                execution.join();
                mailbox.finish();
            } catch (...) {
                mailbox.cancel_and_drain();
                throw;
            }
            const auto done = std::chrono::steady_clock::now();
            if (round != 0) {
                rounds.push_back(std::chrono::duration<double, std::micro>(done - start).count());
            }
            check(cudaMemcpy(response.data(), partial.data, kLayers * layer_bytes,
                             cudaMemcpyDeviceToHost));
            if (!std::all_of(response.begin(), response.end(),
                             [](ExpertDecodeResult value) { return value == 0; })) {
                throw std::runtime_error("zero-job helper response is not exactly zero");
            }
        }
        std::nth_element(rounds.begin(), rounds.begin() + rounds.size() / 2, rounds.end());
        const double median = rounds[rounds.size() / 2];
        std::printf("helper zero-job exchange T=%u rounds=%zu round_us=%.1f layer_us=%.2f\n", t,
                    rounds.size(), median, median / kLayers);
    }
    const std::uint32_t zero = 0;
    check(cudaMemcpy(primary.count, &zero, sizeof(zero), cudaMemcpyHostToDevice));
}

// BF16 bits of a value exactly representable in BF16.
std::uint16_t bf16_bits(float value) {
    return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16U);
}

// Payload exchange of pipelined rounds through the production split graphs. The round's columns
// carry distinct activations, and each of their route entries names a distinct expert, every one
// backed by the shared F3 test record, so each expert sees one entry in the split and the unsplit
// round alike. The first half's packet travels on the primary ring and the second half's, its own
// columns, on the split ring, published and acquired in the 5090's skewed order: per layer l the
// first half's acquire of layer l - 1 and publish of layer l, then the second half's. Every column
// of every layer must match the unsplit round within the FP32 summation-order allowance plus
// the BF16 rounding of each response. The transport nonce separately checks the exact bytes.
void split_payload_exchange(ExpertMailbox& mailbox, ExpertHelperExecution& execution,
                            const Primary& primary, const HipStream& hip) {
    constexpr std::size_t kLayers = 48, kRoutes = 10, kMaxT = ops::kMoeHelperMaxTokens;
    CudaBuffer x(kMaxT * kExpertActivationBytes), ids(kMaxT * kRoutes * sizeof(std::int32_t)),
        weights(kMaxT * kRoutes * sizeof(float)), counts(3 * sizeof(std::uint32_t)),
        reference(kLayers * kMaxT * kExpertDecodeResultBytes),
        partial(kLayers * kMaxT * kExpertDecodeResultBytes);
    std::vector<std::uint16_t> host_x(kMaxT * kExpertActivationBytes / sizeof(std::uint16_t));
    for (std::size_t i = 0; i < host_x.size(); ++i) {
        // +-(1 + h mod 127) * 2^-12 with h a per-element hash: seven significant bits, exact.
        const std::uint32_t h = static_cast<std::uint32_t>(i) * 2654435761U;
        const float magnitude = static_cast<float>(1U + (h >> 8U) % 127U) * 0x1p-12F;
        host_x[i]             = bf16_bits((h & 1U) != 0 ? -magnitude : magnitude);
    }
    std::vector<std::int32_t> host_ids(kMaxT * kRoutes);
    std::vector<float> host_weights(kMaxT * kRoutes);
    for (std::size_t entry = 0; entry < host_ids.size(); ++entry) {
        host_ids[entry]     = static_cast<std::int32_t>(entry % 512);
        host_weights[entry] = 0.0625F * static_cast<float>(1 + entry % kRoutes);
    }
    check(
        cudaMemcpy(x.data, host_x.data(), kMaxT * kExpertActivationBytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(ids.data, host_ids.data(), host_ids.size() * sizeof(std::int32_t),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(weights.data, host_weights.data(), host_weights.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    auto* const count_planes = static_cast<std::uint32_t*>(counts.data);
    const auto at            = [](const CudaBuffer& buffer, std::size_t bytes) {
        return static_cast<std::byte*>(buffer.data) + bytes;
    };
    // (rows, width): C7 K3 splits 12+16, C8 K3 splits 16+16, and C12 K2 splits 18+18.
    for (const auto& [rows, width] : {std::pair{7, 4}, std::pair{8, 4}, std::pair{12, 3}}) {
        if (!helper_round_pipelined(HelperPipeline::Enabled, rows, width)) {
            throw std::logic_error("split exchange shape is not pipelined by the policy");
        }
        const auto t     = static_cast<std::uint32_t>(rows * width);
        const auto first = static_cast<std::uint32_t>(helper_first_half_rows(rows) * width);
        const std::array<std::uint32_t, 3> packet{t, first, t - first};
        check(cudaMemcpy(count_planes, packet.data(), sizeof(packet), cudaMemcpyHostToDevice));
        const std::size_t layer_bytes = t * kExpertDecodeResultBytes;
        // The unsplit round of the same packets.
        static_cast<void>(mailbox.begin(t, 0, primary.stream, hip));
        try {
            execution.launch(t, 0);
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                const ExpertMailboxView view = mailbox.cuda_view(ExpertDecodeRing::Primary);
                expert_mailbox_cuda_publish(view, l, x.data, nullptr, ids.data, weights.data,
                                            count_planes, t, primary.stream);
                expert_mailbox_cuda_acquire(view, l, count_planes, at(reference, l * layer_bytes),
                                            primary.stream);
            }
            execution.join();
            mailbox.finish();
        } catch (...) {
            mailbox.cancel_and_drain();
            throw;
        }
        std::vector<ExpertDecodeResult> expected(kLayers * layer_bytes /
                                                 sizeof(ExpertDecodeResult));
        check(cudaMemcpy(expected.data(), reference.data, kLayers * layer_bytes,
                         cudaMemcpyDeviceToHost));
        const auto widen = [](ExpertDecodeResult bits) {
            return std::bit_cast<float>(std::uint32_t{bits} << 16U);
        };
        // Half a BF16 ULP of the represented output (upper-binade bound at a power of two).
        const auto half_ulp = [](ExpertDecodeResult bits) {
            const auto exponent = static_cast<int>((bits >> 7U) & 0xffU);
            return std::ldexp(1.0, std::max(exponent, 1) - 135);
        };
        float scale = 0.0F;
        for (const auto bits : expected) {
            const float value = widen(bits);
            if (!std::isfinite(value)) {
                throw std::runtime_error("unsplit helper payload response is not finite");
            }
            scale = std::max(scale, std::abs(value));
        }
        if (scale == 0.0F) { throw std::runtime_error("unsplit helper payload response is zero"); }
        // The halves: ring r carries columns [offset[r], offset[r] + packet[r + 1]).
        const std::array<ExpertDecodeRing, 2> rings{ExpertDecodeRing::Primary,
                                                    ExpertDecodeRing::Split};
        const std::array<std::size_t, 2> offset{0, first};
        const auto publish = [&](std::size_t r, std::uint32_t l) {
            expert_mailbox_cuda_publish(mailbox.cuda_view(rings[r]), l,
                                        at(x, offset[r] * kExpertActivationBytes), nullptr,
                                        at(ids, offset[r] * kRoutes * sizeof(std::int32_t)),
                                        at(weights, offset[r] * kRoutes * sizeof(float)),
                                        count_planes + 1 + r, packet[r + 1], primary.stream);
        };
        const auto acquire = [&](std::size_t r, std::uint32_t l) {
            expert_mailbox_cuda_acquire(
                mailbox.cuda_view(rings[r]), l, count_planes + 1 + r,
                at(partial, l * layer_bytes + offset[r] * kExpertDecodeResultBytes),
                primary.stream);
        };
        std::vector<ExpertDecodeResult> response(expected.size());
        for (unsigned round = 0; round < 3; ++round) {
            check(cudaMemset(partial.data, 0x7f, kLayers * layer_bytes));
            check(cudaDeviceSynchronize());
            static_cast<void>(mailbox.begin(t, first, primary.stream, hip));
            try {
                execution.launch(t, first);
                for (std::uint32_t l = 0; l < kLayers; ++l) {
                    for (std::size_t r = 0; r < 2; ++r) {
                        if (l != 0) { acquire(r, l - 1); }
                        publish(r, l);
                    }
                }
                acquire(0, kLayers - 1);
                acquire(1, kLayers - 1);
                execution.join();
                mailbox.finish();
            } catch (...) {
                mailbox.cancel_and_drain();
                throw;
            }
            check(cudaMemcpy(response.data(), partial.data, kLayers * layer_bytes,
                             cudaMemcpyDeviceToHost));
            for (std::size_t i = 0; i < response.size(); ++i) {
                const auto actual  = widen(response[i]);
                const auto target  = widen(expected[i]);
                const double limit = 1e-4 * scale + half_ulp(response[i]) + half_ulp(expected[i]);
                if (!std::isfinite(actual) || !(std::abs(double{actual} - target) <= limit)) {
                    throw std::runtime_error("split helper payload response differs from the "
                                             "unsplit round at element " +
                                             std::to_string(i));
                }
            }
        }
        std::printf("helper split payload exchange T=%u first=%u max=%.3g ok\n", t, first,
                    static_cast<double>(scale));
    }
}
} // namespace

int main() {
    try {
        HipDevice device("0000:13:00.0");
        Primary primary;
        HipStream hip, response;
        // Every expert of every layer reads one F3 test record at matrix scale 1/64, so payload
        // exchanges compute real, bounded expert outputs; the other exchanges route no entry.
        const test::moe_record::Canonical canonical = test::moe_record::make_canonical(
            ops::MoeExpertCodec::F3G32, test::moe_record::ScaleMode::Narrow, 7);
        const std::vector<std::uint8_t> packed = test::moe_record::pack_record(canonical);
        HipBuffer record(packed.size()), tables(48 * 512 * 8), scales(48 * 512 * 3 * 4);
        const std::vector<std::uint64_t> table(
            48 * 512, reinterpret_cast<std::uintptr_t>(record.data()) |
                          static_cast<std::uint64_t>(ops::MoeExpertCodec::F3G32));
        const std::vector<float> matrix_scales(48 * 512 * 3, 0.015625F);
        hip_copy_to_device(record.data(), packed.data(), packed.size(), hip);
        hip_copy_to_device(tables.data(), table.data(), tables.size(), hip);
        hip_copy_to_device(scales.data(), matrix_scales.data(), scales.size(), hip);
        hip.synchronize();
        // Twelve requests of eight-column K7 chains: the widest round, whose T49..96 shapes take
        // the DMA request route and the helper Op's grouped route.
        constexpr std::uint32_t kLanes = 12, kWidth = 8, kWidest = kLanes * kWidth;
        ExpertMailbox mailbox(kGeometry, kWidest,
                              ExpertHelper::split_capacity(HelperPipeline::Enabled,
                                                           static_cast<std::int32_t>(kLanes),
                                                           static_cast<std::int32_t>(kWidth)),
                              64);
        std::vector<ExpertHelperBank> banks(48);
        for (std::size_t l = 0; l < 48; ++l) {
            banks[l] = {.records       = static_cast<const std::uint64_t*>(tables.data()) + l * 512,
                        .matrix_scales = static_cast<const float*>(scales.data()) + l * 512 * 3,
                        .f3_books      = {0x76543210U, 0x76543210U, 0x76543210U}};
        }
        ExpertHelperExecution execution(mailbox.hip_view(ExpertDecodeRing::Primary),
                                        mailbox.hip_view(ExpertDecodeRing::Split),
                                        mailbox.hip_prefill_view(), ExpertHelperBanks(banks),
                                        kLanes, kWidth, HelperPipeline::Enabled, hip, response);
        std::set<std::uint32_t> shapes;
        for (std::uint32_t c = 1; c <= kLanes; ++c) {
            for (std::uint32_t w = 1; w <= kWidth; ++w) { shapes.insert(c * w); }
        }
        for (unsigned replay = 0; replay < 2; ++replay) {
            for (const auto t : shapes) {
                const auto start = std::chrono::steady_clock::now();
                static_cast<void>(mailbox.begin(t, 0, primary.stream, hip));
                try {
                    execution.launch(t, 0);
                    const auto queued = std::chrono::steady_clock::now();
                    for (std::uint32_t l = 0; l < 48; ++l) {
                        expert_mailbox_cuda_publish(mailbox.cuda_view(ExpertDecodeRing::Primary), l,
                                                    nullptr, nullptr, nullptr, nullptr,
                                                    primary.count, t, primary.stream);
                    }
                    const auto drain_start = std::chrono::steady_clock::now();
                    execution.join();
                    mailbox.finish();
                    const auto done = std::chrono::steady_clock::now();
                    if (t == 1 || t == 4 || t == 20 || t == 48 || t == 64 || t == kWidest) {
                        std::printf(
                            "helper all-SKIP T=%u replay=%u prequeue_us=%.3f drain_us=%.3f\n", t,
                            replay,
                            std::chrono::duration<double, std::micro>(queued - start).count(),
                            std::chrono::duration<double, std::micro>(done - drain_start).count());
                    }
                } catch (...) {
                    mailbox.cancel_and_drain();
                    throw;
                }
            }
        }
        zero_job_exchange(mailbox, execution, primary, hip);
        split_payload_exchange(mailbox, execution, primary, hip);
        static_cast<void>(mailbox.begin(kWidest, 0, primary.stream, hip));
        try {
            execution.launch(kWidest, 0);
            mailbox.cancel();
            execution.join();
            bool cancelled = false;
            try {
                mailbox.finish();
            } catch (const HipError&) { cancelled = true; }
            if (!cancelled) {
                throw std::runtime_error("helper graph cancellation was not reported");
            }
        } catch (...) {
            mailbox.cancel_and_drain();
            throw;
        }
        mailbox.cancel_and_drain(); // Recover the explicit cancelled finish at its idle boundary.
        execution.retire_joined_round();
        for (const auto tokens : {1U, 48U, kWidest}) {
            bool original = false;
            try {
                try {
                    static_cast<void>(mailbox.begin(tokens, 0, primary.stream, hip));
                    execution.launch(tokens, 0);
                    expert_mailbox_cuda_publish(mailbox.cuda_view(ExpertDecodeRing::Primary), 0,
                                                nullptr, nullptr, nullptr, nullptr, primary.count,
                                                tokens, primary.stream);
                    throw std::runtime_error("injected host gather failure");
                } catch (...) {
                    mailbox.cancel_and_drain();
                    if (mailbox.drained()) { execution.retire_joined_round(); }
                    throw;
                }
            } catch (const std::runtime_error& error) {
                original = std::string(error.what()) == "injected host gather failure";
            }
            if (!original || !mailbox.drained() ||
                mailbox.failure().code != ExpertWireError::None) {
                throw std::runtime_error(
                    "helper host-abort drain lost its cause or stayed poisoned");
            }
            static_cast<void>(mailbox.begin(tokens, 0, primary.stream, hip));
            execution.launch(tokens, 0);
            for (std::uint32_t layer = 0; layer < 48; ++layer) {
                expert_mailbox_cuda_publish(mailbox.cuda_view(ExpertDecodeRing::Primary), layer,
                                            nullptr, nullptr, nullptr, nullptr, primary.count,
                                            tokens, primary.stream);
            }
            mailbox.finish();
            execution.retire_joined_round();
        }
        std::printf(
            "production helper graph shapes=%zu replays=2 layers=48 all-SKIP drain=ok "
            "zero-job exchange=ok split payload exchange=ok cancellation/host-exception reuse=ok\n",
            shapes.size());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
