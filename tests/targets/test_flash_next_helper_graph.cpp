#include "runtime/expert_helper_device.h"
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::targets::qwen3_8_flash_next;

namespace {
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
    constexpr std::size_t kCapacity = kExpertMailboxMaxTokens, kLayers = 48;
    CudaBuffer x(kCapacity * kExpertActivationBytes), ids(kCapacity * 40), weights(kCapacity * 40),
        partial(kLayers * kCapacity * kExpertPartialBytes);
    check(cudaMemset(x.data, 0x3c, kCapacity * kExpertActivationBytes));
    check(cudaMemset(ids.data, 0xff, kCapacity * 40)); // kMoeHelperInactiveExpert in every entry
    check(cudaMemset(weights.data, 0, kCapacity * 40));
    // T4..24 take the mapped request copy and the Op's completion signal; T64 and T96 the request
    // DMA, the grouped route and the mailbox's publish kernel.
    for (const std::uint32_t t : {4U, 16U, 24U, 64U, 96U}) {
        const std::size_t layer_bytes = t * kExpertPartialBytes;
        std::vector<float> response(kLayers * layer_bytes / sizeof(float));
        check(cudaMemcpy(primary.count, &t, sizeof(t), cudaMemcpyHostToDevice));
        std::vector<double> rounds;
        for (unsigned round = 0; round < 21; ++round) {
            // Poison both the CUDA output and every response payload, so exact zeros prove that
            // the Op wrote rows [0, T) before the response sequence published them.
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
                                                x.data, ids.data, weights.data, primary.count,
                                                primary.stream);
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
                             [](float value) { return value == 0.0F; })) {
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

// Zero-job exchange of pipelined rounds through the production split graphs: per layer the first
// half's packet on the primary ring, then the second half's on the split ring, published and
// acquired in the order the 5090's skewed layer loop uses for one layer (both publishes precede
// both acquires). Every response row of both halves must be exactly zero.
void split_zero_job_exchange(ExpertMailbox& mailbox, ExpertHelperExecution& execution,
                             Primary& primary, const HipStream& hip) {
    constexpr std::size_t kLayers = 48;
    CudaBuffer x(kExpertMailboxMaxTokens * kExpertActivationBytes),
        ids(kExpertMailboxMaxTokens * 40), weights(kExpertMailboxMaxTokens * 40),
        partial(2 * kExpertMailboxMaxTokens * kExpertPartialBytes), second_count(4);
    check(cudaMemset(x.data, 0x3c, kExpertMailboxMaxTokens * kExpertActivationBytes));
    check(cudaMemset(ids.data, 0xff, kExpertMailboxMaxTokens * 40));
    check(cudaMemset(weights.data, 0, kExpertMailboxMaxTokens * 40));
    const std::array<ExpertDecodeRing, 2> rings{ExpertDecodeRing::Primary, ExpertDecodeRing::Split};
    // (rows, width): T18 split 6+12, T32 16+16, T36 18+18 (the C3 K5, C8 K3 and C12 K2 shapes).
    for (const auto& [rows, width] : {std::pair{3, 6}, std::pair{8, 4}, std::pair{12, 3}}) {
        if (!helper_round_pipelined(HelperPipeline::Enabled, rows, width)) {
            throw std::logic_error("split exchange shape is not pipelined by the policy");
        }
        const auto t     = static_cast<std::uint32_t>(rows * width);
        const auto first = static_cast<std::uint32_t>(helper_first_half_rows(rows) * width);
        const std::array<std::uint32_t, 2> counts{first, t - first};
        const std::array<std::uint32_t*, 2> count_planes{
            primary.count, static_cast<std::uint32_t*>(second_count.data)};
        for (std::size_t r = 0; r < 2; ++r) {
            check(cudaMemcpy(count_planes[r], &counts[r], 4, cudaMemcpyHostToDevice));
        }
        std::vector<float> response(t * kExpertPartialBytes / sizeof(float));
        for (unsigned round = 0; round < 3; ++round) {
            check(
                cudaMemset(partial.data, 0x7f, 2 * kExpertMailboxMaxTokens * kExpertPartialBytes));
            check(cudaDeviceSynchronize());
            static_cast<void>(mailbox.begin(t, first, primary.stream, hip));
            try {
                execution.launch(t, first);
                for (std::uint32_t l = 0; l < kLayers; ++l) {
                    for (std::size_t r = 0; r < 2; ++r) {
                        expert_mailbox_cuda_publish(mailbox.cuda_view(rings[r]), l, x.data,
                                                    ids.data, weights.data, count_planes[r],
                                                    primary.stream);
                    }
                    // The halves land in one [T] panel at their column offsets.
                    for (std::size_t r = 0; r < 2; ++r) {
                        expert_mailbox_cuda_acquire(mailbox.cuda_view(rings[r]), l, count_planes[r],
                                                    static_cast<std::byte*>(partial.data) +
                                                        (r == 0 ? 0 : first * kExpertPartialBytes),
                                                    primary.stream);
                    }
                }
                execution.join();
                mailbox.finish();
            } catch (...) {
                mailbox.cancel_and_drain();
                throw;
            }
            check(cudaMemcpy(response.data(), partial.data, t * kExpertPartialBytes,
                             cudaMemcpyDeviceToHost));
            if (!std::all_of(response.begin(), response.end(),
                             [](float value) { return value == 0.0F; })) {
                throw std::runtime_error("split zero-job helper response is not exactly zero");
            }
        }
        std::printf("helper split zero-job exchange T=%u first=%u ok\n", t, first);
    }
    const std::uint32_t zero = 0;
    check(cudaMemcpy(primary.count, &zero, sizeof(zero), cudaMemcpyHostToDevice));
}
} // namespace

int main() {
    try {
        HipDevice device("0000:13:00.0");
        Primary primary;
        HipStream hip;
        HipBuffer tables(48 * 512 * 8), scales(48 * 512 * 3 * 4);
        hip_zero(tables.data(), tables.size(), hip);
        hip_zero(scales.data(), scales.size(), hip);
        hip.synchronize();
        // Twelve requests of eight-column K7 chains: the widest round, whose T49..96 shapes take
        // the DMA request route and the helper Op's grouped route.
        constexpr std::uint32_t kLanes = 12, kWidth = 8, kWidest = kLanes * kWidth;
        std::uint32_t split_capacity = 0;
        for (std::uint32_t c = 1; c <= kLanes; ++c) {
            for (std::uint32_t w = 1; w <= kWidth; ++w) {
                const auto rows = static_cast<std::int32_t>(c);
                if (helper_round_pipelined(HelperPipeline::Enabled, rows,
                                           static_cast<std::int32_t>(w))) {
                    split_capacity = std::max(
                        split_capacity,
                        static_cast<std::uint32_t>(rows - helper_first_half_rows(rows)) * w);
                }
            }
        }
        ExpertMailbox mailbox(kWidest, split_capacity, 64);
        std::array<ExpertHelperBank, 48> banks{};
        for (std::size_t l = 0; l < 48; ++l) {
            banks[l] = {.records       = static_cast<const std::uint64_t*>(tables.data()) + l * 512,
                        .matrix_scales = static_cast<const float*>(scales.data()) + l * 512 * 3,
                        .f3_books      = {0x76543210U, 0x76543210U, 0x76543210U}};
        }
        ExpertHelperExecution execution(
            mailbox.hip_view(ExpertDecodeRing::Primary), mailbox.hip_view(ExpertDecodeRing::Split),
            mailbox.hip_prefill_view(), banks, kLanes, kWidth, HelperPipeline::Enabled, hip);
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
                                                    nullptr, nullptr, nullptr, primary.count,
                                                    primary.stream);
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
        split_zero_job_exchange(mailbox, execution, primary, hip);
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
                                                nullptr, nullptr, nullptr, primary.count,
                                                primary.stream);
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
                                            nullptr, nullptr, nullptr, primary.count,
                                            primary.stream);
            }
            mailbox.finish();
            execution.retire_joined_round();
        }
        std::printf("production helper graph shapes=%zu replays=2 layers=48 all-SKIP drain=ok "
                    "zero-job exchange=ok split exchange=ok cancellation/host-exception reuse=ok\n",
                    shapes.size());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
