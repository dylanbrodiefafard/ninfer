#include "core/expert_mailbox.h"
#include "ninfer/ops/moe_helper_contract.h"

#include <cuda_runtime_api.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace ninfer;
void mailbox_test_nonce(const void*, const void*, const void*, void*, const std::uint32_t*,
                        std::uint64_t*, const std::uint64_t*, std::uint32_t*, const HipStream&);
void mailbox_test_delay(const HipStream&);
void mailbox_test_prefill_echo(const void*, void*, const std::uint32_t*, std::uint32_t,
                               const HipStream&);
void mailbox_test_fail(ExpertMailboxView, const HipStream&);
cudaError_t mailbox_test_cuda_error(cudaStream_t);
cudaError_t mailbox_test_claim_writer(ExpertMailboxView, cudaStream_t);

namespace {
constexpr std::uint32_t kLayers = kExpertMailboxLayers;
// Every panel is sized for the widest round; rounds use a prefix of each layer's slice.
constexpr std::uint32_t kTokens = kExpertMailboxMaxTokens;

void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}

void require(bool valid, const char* message) {
    if (!valid) { throw std::runtime_error(message); }
}

struct CudaStream {
    cudaStream_t value = nullptr;

    CudaStream() { cuda_check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }

    ~CudaStream() {
        if (cudaStreamSynchronize(value) != cudaSuccess ||
            cudaStreamDestroy(value) != cudaSuccess) {
            std::terminate();
        }
    }
};

struct CudaBuffer {
    void* data = nullptr;

    explicit CudaBuffer(std::size_t bytes) { cuda_check(cudaMalloc(&data, bytes)); }

    ~CudaBuffer() {
        if (cudaFree(data) != cudaSuccess) { std::terminate(); }
    }
};

struct CudaGraph {
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;

    ~CudaGraph() {
        if (exec != nullptr && cudaGraphExecDestroy(exec) != cudaSuccess) { std::terminate(); }
        if (graph != nullptr && cudaGraphDestroy(graph) != cudaSuccess) { std::terminate(); }
    }
};

struct Panels {
    CudaBuffer x{kLayers * kTokens * kExpertActivationBytes}, ids{kLayers * kTokens * 40},
        weights{kLayers * kTokens * 40}, out{kLayers * kTokens * kExpertPartialBytes}, count{4};
    HipBuffer hx{kTokens * kExpertActivationBytes}, hi{kTokens * 40}, hw{kTokens * 40}, hn{4},
        publication{8}, bad{4};

    void initialize(const HipStream& stream) {
        for (auto* p : {&hx, &hi, &hw, &hn, &publication, &bad}) {
            hip_zero(p->data(), p->size(), stream);
        }
        stream.synchronize();
    }

    void input(std::uint32_t n, std::uint32_t seed) {
        std::vector<std::uint32_t> data(kLayers * kTokens * 1280);
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            for (std::uint32_t i = 0; i < kTokens * 1280; ++i) {
                data[l * kTokens * 1280 + i] = seed ^ (l << 16) ^ i;
            }
        }
        cuda_check(cudaMemcpy(x.data, data.data(), data.size() * 4, cudaMemcpyHostToDevice));
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            for (std::uint32_t i = 0; i < kTokens * 10; ++i) {
                data[l * kTokens * 10 + i] = seed ^ (l << 16) ^ i ^ 0x12340000U;
            }
        }
        cuda_check(
            cudaMemcpy(ids.data, data.data(), kLayers * kTokens * 40, cudaMemcpyHostToDevice));
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            for (std::uint32_t i = 0; i < kTokens * 10; ++i) {
                data[l * kTokens * 10 + i] = seed ^ (l << 16) ^ i ^ 0x56780000U;
            }
        }
        cuda_check(
            cudaMemcpy(weights.data, data.data(), kLayers * kTokens * 40, cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(count.data, &n, 4, cudaMemcpyHostToDevice));
        cuda_check(cudaMemset(out.data, 0xcd, kLayers * kTokens * kExpertPartialBytes));
    }

    void output(std::uint32_t n, std::uint32_t seed, const HipStream& stream,
                std::uint32_t layers = 1) {
        std::uint32_t bad_count = 0;
        hip_copy_to_host(&bad_count, bad.data(), 4, stream);
        stream.synchronize();
        require(bad_count == 0, "HIP input nonce mismatch");
        std::vector<std::uint32_t> data(kLayers * kTokens * 2560);
        cuda_check(cudaMemcpy(data.data(), out.data, data.size() * 4, cudaMemcpyDeviceToHost));
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            for (std::uint32_t i = 0; i < kTokens * 2560; ++i) {
                require(data[l * kTokens * 2560 + i] == (l < layers && i < n * 2560
                                                             ? seed ^ (l << 16) ^ i ^ 0xa5a5a5a5U
                                                             : 0xcdcdcdcdU),
                        "CUDA output nonce/untouched tail mismatch");
            }
        }
    }

    // Layer `layer` of a helper round: the import acquires the request and stages the response,
    // and the nonce kernel stands in for the helper Op, writing the response payload in place
    // through the HIP alias. As production does, rounds of at most
    // ops::kMoeHelperPersistentMaxTokens columns publish it with the Op's completion signal and
    // wider ones with the mailbox's publish kernel queued after the Op.
    void helper(ExpertMailbox& box, std::uint32_t layer, std::uint32_t t, const HipStream& stream) {
        const auto* staged   = static_cast<const std::uint64_t*>(publication.data());
        const bool signalled = t <= static_cast<std::uint32_t>(ops::kMoeHelperPersistentMaxTokens);
        expert_mailbox_hip_import(box.hip_view(ExpertDecodeRing::Primary), layer, hx.data(),
                                  hi.data(), hw.data(), static_cast<std::uint32_t*>(hn.data()),
                                  static_cast<std::uint64_t*>(publication.data()), t, stream);
        mailbox_test_nonce(
            hx.data(), hi.data(), hw.data(),
            box.hip_view(ExpertDecodeRing::Primary).slots[layer].partial,
            static_cast<std::uint32_t*>(hn.data()),
            signalled ? &box.hip_view(ExpertDecodeRing::Primary).slots[layer].response->sequence
                      : nullptr,
            staged, static_cast<std::uint32_t*>(bad.data()), stream);
        if (!signalled) {
            expert_mailbox_hip_publish(box.hip_view(ExpertDecodeRing::Primary), layer, staged, t,
                                       stream);
        }
    }

    void primary(ExpertMailbox& box, std::uint32_t layer, cudaStream_t stream) {
        const auto layer_index = static_cast<std::size_t>(layer);
        expert_mailbox_cuda_publish(
            box.cuda_view(ExpertDecodeRing::Primary), layer,
            static_cast<std::byte*>(x.data) + layer_index * kTokens * kExpertActivationBytes,
            static_cast<std::byte*>(ids.data) + layer_index * kTokens * 40,
            static_cast<std::byte*>(weights.data) + layer_index * kTokens * 40,
            static_cast<std::uint32_t*>(count.data), stream);
        expert_mailbox_cuda_acquire(box.cuda_view(ExpertDecodeRing::Primary), layer,
                                    static_cast<std::uint32_t*>(count.data),
                                    static_cast<std::byte*>(out.data) +
                                        layer_index * kTokens * kExpertPartialBytes,
                                    stream);
    }
};

void replay() {
    CudaStream cuda;
    HipStream hip;
    Panels panels;
    panels.initialize(hip);
    ExpertMailbox box(kTokens, 0, 0);
    qualify_expert_mailbox(box, cuda.value, hip);
    // Changing packed T reuses the same slots/ingress; graph shape is fixed within each replay.
    // 47 is the widest mapped-copy round, 48 the narrowest DMA round and 96 the widest one.
    for (const auto t : {1U, 4U, 20U, 47U, 48U, 60U, kTokens, 4U, 1U}) {
        HipGraph helper(hip);
        for (std::uint32_t l = 0; l < 48; ++l) { panels.helper(box, l, t, hip); }
        helper.instantiate();
        CudaGraph primary;
        cuda_check(cudaStreamBeginCapture(cuda.value, cudaStreamCaptureModeThreadLocal));
        for (std::uint32_t l = 0; l < 48; ++l) { panels.primary(box, l, cuda.value); }
        cuda_check(cudaStreamEndCapture(cuda.value, &primary.graph));
        cuda_check(cudaGraphInstantiate(&primary.exec, primary.graph, 0));
        for (std::uint32_t r = 0; r < 7; ++r) {
            // A DMA round still moves all T rows; a partial N must not license the tail.
            const auto n    = r % 3 == 1 ? (t >= kExpertMailboxDmaTokens ? t - 1 : t) : 0U;
            const auto seed = 0xcab00000U + r;
            panels.input(n, seed);
            const auto sequence = box.begin(t, 0, cuda.value, hip);
            require(sequence > (std::uint64_t{1} << 32), "64-bit sequence high word lost");
            helper.launch(hip);
            cuda_check(cudaGraphLaunch(primary.exec, cuda.value));
            box.finish();
            panels.output(n, seed, hip, 48);
        }
        std::printf("mailbox T=%u graph replays=7 layers=48 SKIP/work/last-slot=ok bytes=%zu\n", t,
                    box.bytes());
    }
}

void failure_case(const std::string& mode, std::uint32_t t = 1) {
    CudaStream cuda;
    HipStream hip;
    Panels panels;
    panels.initialize(hip);
    ExpertMailbox box(t, 0, 0);
    // Above T1, nine compact tokens make three active CTAs (the last partial) of the T20 import's
    // five and of the response acquire's ceil(T / 4), so every failure mode also covers the
    // observing CTAs' exit, those with tokens and those without, without a payload read.
    const std::uint32_t n = t == 1 ? 1 : 9;
    panels.input(mode == "invalid" ? t + 1 : n, 0xabcdef01U);
    const auto start = std::chrono::steady_clock::now();
    static_cast<void>(box.begin(t, 0, cuda.value, hip));
    if (mode == "failed") { mailbox_test_fail(box.hip_view(ExpertDecodeRing::Primary), hip); }
    if (mode == "delayed") { mailbox_test_delay(hip); }
    if (mode == "seal-timeout") {
        cuda_check(mailbox_test_claim_writer(box.cuda_view(ExpertDecodeRing::Primary), cuda.value));
        cuda_check(cudaStreamSynchronize(cuda.value));
        box.cancel();
    }
    if (mode != "cuda-deadline") { panels.helper(box, 0, t, hip); }
    if (mode == "late-cancel") {
        expert_mailbox_cuda_publish(box.cuda_view(ExpertDecodeRing::Primary), 0, panels.x.data,
                                    panels.ids.data, panels.weights.data,
                                    static_cast<std::uint32_t*>(panels.count.data), cuda.value);
        cuda_check(cudaStreamSynchronize(cuda.value));
        hip.synchronize(); // response exists, but CUDA has not acquired it
        box.cancel();
        expert_mailbox_cuda_acquire(box.cuda_view(ExpertDecodeRing::Primary), 0,
                                    static_cast<std::uint32_t*>(panels.count.data), panels.out.data,
                                    cuda.value);
    } else if (mode != "cancel" && mode != "hip-deadline" && mode != "seal-timeout") {
        panels.primary(box, 0, cuda.value);
    }
    if (mode == "cancel") { box.cancel(); }
    if (mode == "hip-deadline") {
        hip.synchronize(); // late CUDA must not write into a failed-acquire fixed DMA source
        panels.primary(box, 0, cuda.value);
    }
    bool threw = false;
    try {
        box.finish();
    } catch (const HipError&) { threw = true; }
    const bool delayed = mode == "delayed";
    require(threw != delayed, "failure/normal completion contract");
    if (delayed) {
        panels.output(n, 0xabcdef01U, hip);
    } else {
        require(box.failure().code != ExpertWireError::None, "failure was not latched");
        if (mode == "seal-timeout") {
            require(box.failure().code == ExpertWireError::Deadline,
                    "seal deadline was hidden by benign cancellation");
            box.cancel_and_drain();
            require(box.failure().code == ExpertWireError::Deadline,
                    "host abort erased a fatal seal deadline");
        }
        bool sticky = false;
        try {
            box.finish();
        } catch (const HipError&) { sticky = true; }
        require(sticky, "joined failure was licensed by a later finish");
        panels.output(0, 0, hip); // failed acquire must not overwrite any output byte
        bool poisoned = false;
        try {
            static_cast<void>(box.begin(1, 0, cuda.value, hip));
        } catch (const HipError&) { poisoned = true; }
        require(poisoned, "failed mailbox reused");
    }
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    require(elapsed < 8.0, "bounded failure took over eight seconds");
    std::printf("mailbox %s T=%u seconds=%.3f status=ok\n", mode.c_str(), t, elapsed);
}

void teardown() {
    CudaStream cuda;
    HipStream hip;
    Panels panels;
    panels.initialize(hip);
    panels.input(1, 0x12345678U);
    {
        ExpertMailbox box(kTokens, 0, 0);
        HipGraph helper(hip);
        for (std::uint32_t l = 0; l < kLayers; ++l) { panels.helper(box, l, kTokens, hip); }
        helper.instantiate();
        static_cast<void>(box.begin(kTokens, 0, cuda.value, hip));
        helper.launch(hip);
        panels.primary(box, 0, cuda.value);
        cuda_check(cudaStreamSynchronize(cuda.value));
        box.cancel_and_drain(); // CUDA graph B never submits layers 1..47
    }
    panels.output(1, 0x12345678U, hip);
    {
        ExpertMailbox box(1, 0, 0);
        static_cast<void>(box.begin(1, 0, cuda.value, hip));
        panels.helper(box, 0, 1, hip);
        // Active destructor must cancel and join before alias unregistration.
    }
    require(hip.ready(), "active teardown left HIP work running");
    std::puts("mailbox missing-graph-B and active cancellation teardown=ok");
}

void host_exception_reuse() {
    CudaStream cuda;
    HipStream hip;
    Panels panels;
    panels.initialize(hip);
    for (const auto tokens : {1U, 48U, kTokens}) {
        ExpertMailbox box(tokens, 0, 0);
        HipGraph helper(hip);
        for (std::uint32_t layer = 0; layer < 48; ++layer) {
            panels.helper(box, layer, tokens, hip);
        }
        helper.instantiate();
        panels.input(1, 0x10203040U);
        bool original = false;
        try {
            try {
                static_cast<void>(box.begin(tokens, 0, cuda.value, hip));
                helper.launch(hip);
                panels.primary(box, 0, cuda.value); // Graph A exists; graph B will not submit.
                throw std::runtime_error("injected host n-gram read failure");
            } catch (...) {
                box.cancel_and_drain();
                throw;
            }
        } catch (const std::runtime_error& error) {
            original = std::string(error.what()) == "injected host n-gram read failure";
        }
        require(original && box.drained() && box.failure().code == ExpertWireError::None,
                "host abort lost its cause or poisoned joined mailbox state");
        panels.input(1, 0x55667788U);
        static_cast<void>(box.begin(tokens, 0, cuda.value, hip));
        helper.launch(hip);
        for (std::uint32_t layer = 0; layer < 48; ++layer) {
            panels.primary(box, layer, cuda.value);
        }
        box.finish();
        panels.output(1, 0x55667788U, hip, 48);
        std::printf("mailbox host exception/cancel/reuse T=%u nonce=ok\n", tokens);
    }
}

void late_finish() {
    CudaStream cuda;
    HipStream hip;
    Panels panels;
    panels.initialize(hip);
    ExpertMailbox box(1, 0, 0);
    panels.input(1, 0x31415926U);
    for (int round = 0; round < 2; ++round) {
        static_cast<void>(box.begin(1, 0, cuda.value, hip));
        for (std::uint32_t layer = 0; layer < 48; ++layer) {
            panels.helper(box, layer, 1, hip);
            panels.primary(box, layer, cuda.value);
        }
        cuda_check(cudaStreamSynchronize(cuda.value));
        hip.synchronize();
        if (round == 0) { std::this_thread::sleep_for(std::chrono::seconds(31)); }
        box.finish();
        require(box.failure().code == ExpertWireError::None,
                "completed round poisoned by host stall");
        panels.output(1, 0x31415926U, hip, 48);
    }
    std::puts("mailbox late finish and persistent-watchdog rearm=ok");
}

void asynchronous_error() {
    // Intentional context poisoning runs in its own CTest process. CUDA handles cannot be
    // destroyed through the failed context; retain them until process exit, as production does
    // for allocations whose runtime join failed. HIP must still drain normally.
    cudaStream_t cuda = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&cuda, cudaStreamNonBlocking));
    HipStream hip;
    {
        ExpertMailbox box(1, 0, 0);
        static_cast<void>(box.begin(1, 0, cuda, hip));
        mailbox_test_delay(hip); // The CUDA fault must still join independently queued HIP work.
        const auto launch = mailbox_test_cuda_error(cuda);
        require(launch == cudaSuccess || launch == cudaErrorIllegalAddress,
                "unexpected fault-injection launch status");
        bool typed = false;
        try {
            box.finish();
        } catch (const HipError&) { typed = true; }
        require(typed && box.failure().code == ExpertWireError::Runtime &&
                    box.failure().side == ExpertWireSide::Host && !box.drained(),
                "asynchronous CUDA error did not become a joined-watchdog Host failure");
        box.cancel_and_drain();
        bool sticky = false;
        try {
            box.finish();
        } catch (const HipError&) { sticky = true; }
        require(sticky, "asynchronous failure was not sticky");
    }
    require(hip.ready(), "asynchronous CUDA error left HIP work pending");
    std::puts("mailbox asynchronous CUDA failure and non-terminating teardown=ok");
}

void round_deadline() {
    CudaStream cuda;
    HipStream hip;
    ExpertMailbox box(1, 0, 0);
    static_cast<void>(box.begin(1, 0, cuda.value, hip));
    std::this_thread::sleep_for(std::chrono::seconds(31));
    bool deadline = false;
    try {
        box.finish();
    } catch (const HipError&) { deadline = box.failure().code == ExpertWireError::Deadline; }
    require(deadline, "round deadline measured from begin was not preserved");
    std::puts("mailbox activation-to-finish round deadline=ok");
}

// A prefill round of six requests of different widths through the two-entry ring, with the
// production schedule (request k collected after request k + 1 was published, entry k % 2 reused
// by k + 2). The HIP side echoes each activation row XOR a per-request seed; every request's
// BF16 result must match its own rows, which exposes ring reuse and ordering errors. The route id
// and weight planes the helper imported last must be the last request's. With
// `inject_failure` the helper latches an error first: finish must throw, the mailbox stays
// poisoned and a new round is refused.
void prefill_round(bool inject_failure) {
    constexpr std::uint32_t kRequests = 6, kCapacity = 64;
    CudaStream cuda;
    HipStream hip;
    ExpertMailbox box(1, 0, kCapacity);
    HipBuffer ax(kCapacity * kExpertActivationBytes), sc(kCapacity * kExpertPrefillScaleBytes),
        hi(kCapacity * kExpertPrefillPlaneBytes), hw(kCapacity * kExpertPrefillPlaneBytes),
        out(kCapacity * kExpertPrefillResultBytes), count(4);
    hip_zero(ax.data(), ax.size(), hip);
    hip_zero(count.data(), 4, hip);
    hip.synchronize();
    std::array<void*, kRequests> input{}, result{}, ids{}, weights{};
    std::array<std::uint32_t, kRequests> width{};
    const auto row_words   = kExpertActivationBytes / 4;
    const auto plane_words = kExpertPrefillPlaneBytes / 4;
    // Word i of request k's id plane, and (with a different tag) of its weight plane.
    const auto route_word = [](std::uint32_t k, std::size_t i, std::uint32_t tag) {
        return static_cast<std::uint32_t>(tag ^ (k << 24U) ^ i);
    };
    for (std::uint32_t k = 0; k < kRequests; ++k) {
        width[k] = 17 + 9 * k;
        std::vector<std::uint32_t> host(width[k] * row_words);
        for (std::size_t i = 0; i < host.size(); ++i) {
            host[i] = (0x13572468U * (k + 1)) + static_cast<std::uint32_t>(i);
        }
        cuda_check(cudaMalloc(&input[k], host.size() * 4));
        cuda_check(cudaMalloc(&result[k], width[k] * kExpertPrefillResultBytes));
        cuda_check(cudaMemset(result[k], 0xcd, width[k] * kExpertPrefillResultBytes));
        cuda_check(cudaMemcpy(input[k], host.data(), host.size() * 4, cudaMemcpyHostToDevice));
        for (auto [plane, tag] :
             {std::pair{&ids[k], 0x1d000000U}, std::pair{&weights[k], 0x3e000000U}}) {
            std::vector<std::uint32_t> words(width[k] * plane_words);
            for (std::size_t i = 0; i < words.size(); ++i) { words[i] = route_word(k, i, tag); }
            cuda_check(cudaMalloc(plane, words.size() * 4));
            cuda_check(cudaMemcpy(*plane, words.data(), words.size() * 4, cudaMemcpyHostToDevice));
        }
    }
    const auto shape = [&](std::uint32_t k) {
        return ExpertPrefillShape{.request              = k,
                                  .layer                = 40 + k,
                                  .tokens               = width[k],
                                  .activation_row_bytes = kExpertActivationBytes,
                                  .row_scales           = false};
    };
    static_cast<void>(box.begin_prefill(kRequests, cuda.value, hip));
    if (inject_failure) { mailbox_test_fail(box.hip_view(ExpertDecodeRing::Primary), hip); }
    for (std::uint32_t k = 0; k < kRequests; ++k) {
        expert_mailbox_cuda_prefill_publish(box.cuda_prefill_view(), shape(k), input[k], nullptr,
                                            ids[k], weights[k], cuda.value);
        expert_mailbox_hip_prefill_import(box.hip_prefill_view(), shape(k), ax.data(), sc.data(),
                                          hi.data(), hw.data(),
                                          static_cast<std::uint32_t*>(count.data()), hip);
        mailbox_test_prefill_echo(ax.data(), out.data(), static_cast<std::uint32_t*>(count.data()),
                                  0xa5a50000U + k, hip);
        expert_mailbox_hip_prefill_export(box.hip_prefill_view(), shape(k), out.data(),
                                          static_cast<std::uint32_t*>(count.data()), hip);
        if (k > 0) {
            expert_mailbox_cuda_prefill_acquire(box.cuda_prefill_view(), shape(k - 1),
                                                result[k - 1], cuda.value);
        }
    }
    expert_mailbox_cuda_prefill_acquire(box.cuda_prefill_view(), shape(kRequests - 1),
                                        result[kRequests - 1], cuda.value);
    bool failed = false;
    try {
        box.finish();
    } catch (const HipError&) { failed = true; }
    if (inject_failure) {
        require(failed && box.failure().code != ExpertWireError::None,
                "a failed prefill round was not reported");
        bool refused = false;
        try {
            static_cast<void>(box.begin_prefill(1, cuda.value, hip));
        } catch (const HipError&) { refused = true; }
        require(refused, "a poisoned mailbox began another prefill round");
        std::puts("mailbox prefill poisoned round=ok");
    } else {
        require(!failed, "a healthy prefill round failed");
        for (std::uint32_t k = 0; k < kRequests; ++k) {
            std::vector<std::uint32_t> got(width[k] * row_words);
            cuda_check(cudaMemcpy(got.data(), result[k], got.size() * 4, cudaMemcpyDeviceToHost));
            for (std::size_t i = 0; i < got.size(); ++i) {
                require(got[i] == (((0x13572468U * (k + 1)) + static_cast<std::uint32_t>(i)) ^
                                   (0xa5a50000U + k)),
                        "prefill ring result mismatch");
            }
        }
        constexpr std::uint32_t kLast = kRequests - 1;
        for (auto [plane, tag] : {std::pair{&hi, 0x1d000000U}, std::pair{&hw, 0x3e000000U}}) {
            std::vector<std::uint32_t> got(width[kLast] * plane_words);
            hip_copy_to_host(got.data(), plane->data(), got.size() * 4, hip);
            hip.synchronize();
            for (std::size_t i = 0; i < got.size(); ++i) {
                require(got[i] == route_word(kLast, i, tag), "prefill route plane mismatch");
            }
        }
        std::printf("mailbox prefill ring requests=%u ok bytes=%zu\n", kRequests, box.bytes());
    }
    for (std::uint32_t k = 0; k < kRequests; ++k) {
        for (void* buffer : {input[k], result[k], ids[k], weights[k]}) {
            cuda_check(cudaFree(buffer));
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        HipDevice device("0000:13:00.0");
        const auto info = device.info();
        std::printf("HIP %s %s %s runtime=%d\n", info.pci.c_str(), info.name.c_str(),
                    info.architecture.c_str(), info.runtime_version);
        if (argc == 2 && std::string(argv[1]) == "round-deadline") {
            round_deadline();
        } else if (argc == 2 && std::string(argv[1]) == "prefill") {
            prefill_round(false);
            prefill_round(true);
        } else if (argc == 2 && std::string(argv[1]) == "late-finish") {
            late_finish();
        } else if (argc == 2 && std::string(argv[1]) == "host-exception-reuse") {
            host_exception_reuse();
        } else if (argc == 2 && std::string(argv[1]) == "async-error") {
            asynchronous_error();
        } else if (argc == 2) {
            failure_case(argv[1]);
        } else if (argc == 3) {
            // One mode at one capacity, e.g. `delayed 48` for a targeted sanitizer run of the
            // multi-CTA acquire without the whole suite's cross-device deadlines.
            failure_case(argv[1], static_cast<std::uint32_t>(std::stoul(argv[2])));
        } else {
            replay();
            prefill_round(false);
            prefill_round(true);
            for (const auto* mode : {"delayed", "failed", "cancel", "late-cancel", "invalid",
                                     "cuda-deadline", "hip-deadline", "seal-timeout"}) {
                failure_case(mode);
                failure_case(mode, 20);
                failure_case(mode, kExpertMailboxDmaTokens);
                failure_case(mode, kTokens);
            }
            teardown();
            host_exception_reuse();
            round_deadline();
            { ExpertMailbox idle(1, 0, 0); }
            std::puts("mailbox idle teardown=ok");
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
}
