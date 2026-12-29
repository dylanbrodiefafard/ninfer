#include "core/anonymous_pinned_memory.h"
#include "core/arena.h"
#include "core/cuda_handles.h"
#include "core/device_copy.h"
#include "core/expert_mailbox.h"
#include "core/expert_stall_watch.h"
#include "core/kfd_queue_evictions.h"
#include "core/unrecoverable_failure.h"
#include "expert_mailbox_word_fuzz.h"
#include "ninfer/ops/moe_expert_partition.h"
#include "ninfer/ops/moe_helper_contract.h"
#include "ninfer/types.h"
#include "targets/mistral5/impl/runtime/route_ids_wait.h"
#include "targets/qwen4/impl/runtime/expert_helper_device.h"

#include <cuda_runtime_api.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using namespace ninfer;
void mailbox_test_nonce(const void*, const void*, const void*, void*, const std::uint32_t*,
                        std::uint64_t*, const std::uint64_t*, std::uint32_t*, const HipStream&);
void mailbox_test_delay(const HipStream&,
                        std::chrono::milliseconds hold = std::chrono::milliseconds(20));
void mailbox_test_prefill_echo(const void*, void*, const std::uint32_t*, std::uint32_t,
                               const HipStream&);
void mailbox_test_nano_answer(const void*, const void*, const void*, void*, const std::uint32_t*,
                              std::uint32_t, const HipStream&, bool finite = false);
void mailbox_test_fail(ExpertMailboxView, const HipStream&);
void mailbox_test_wait_for_cancel(ExpertPrefillView, const HipStream&);
cudaError_t mailbox_test_cuda_error(cudaStream_t);
cudaError_t mailbox_test_cuda_delay(std::uint64_t, cudaStream_t);
cudaError_t mailbox_test_claim_writer(ExpertMailboxView, cudaStream_t);
cudaError_t mailbox_test_fuzz_writer(std::uint64_t*, std::uint64_t*, std::uint64_t, std::uint64_t*,
                                     cudaStream_t);
cudaError_t mailbox_test_fuzz_reader(const std::uint64_t*, const std::uint64_t*, std::uint64_t,
                                     mailbox_fuzz::FuzzResult*, cudaStream_t);
void mailbox_test_fuzz_writer(std::uint64_t*, std::uint64_t*, double, std::uint64_t*,
                              const HipStream&);
void mailbox_test_fuzz_reader(const std::uint64_t*, const std::uint64_t*, double,
                              mailbox_fuzz::FuzzResult*, const HipStream&);
void mailbox_test_hip_copy_loop(const std::atomic<bool>&, const HipStream&);

namespace {
// Flash-Next's mailbox geometry, which every case without another name runs.
constexpr const ExpertMailboxGeometry& kGeometry = targets::qwen3_8_flash_next::kHelperGeometry;
// The widest geometry the transfer kernels serve, with a scale plane: 40 layers, int8 [5120] codes
// with 160 FP32 group scales per column, six routes, BF16 [5120] partials, and prefill in that A8
// form only.
constexpr ExpertMailboxGeometry kIqGeometry{
    .layers           = 40,
    .routes           = 6,
    .activation_bytes = 5120,
    .scale_bytes      = 640,
    .result_bytes     = 10240,
    .prefill_a8       = {.activation_bytes = 5120, .scale_bytes = 640},
    .prefill_a16      = false};
// Mistral 5 Nano's: 28 layers, BF16 [768] latent activations, ten routes, FP32 [768] partials, and
// prefill in BF16 only.
constexpr ExpertMailboxGeometry kNanoGeometry{.layers           = 28,
                                              .routes           = 10,
                                              .activation_bytes = 1536,
                                              .scale_bytes      = 0,
                                              .result_bytes     = 3072,
                                              .prefill_a8       = {},
                                              .prefill_a16      = true};
static_assert(expert_mailbox_geometry_valid(kIqGeometry) &&
              expert_mailbox_geometry_valid(kNanoGeometry));

constexpr ExpertMailboxGeometry without_prefill(ExpertMailboxGeometry geometry) {
    geometry.prefill_a16 = false;
    return geometry;
}

static_assert(!expert_mailbox_geometry_valid(without_prefill(kNanoGeometry)));

constexpr ExpertMailboxGeometry with_result_bytes(ExpertMailboxGeometry geometry,
                                                  std::uint32_t bytes) {
    geometry.result_bytes = bytes;
    return geometry;
}

// No acquire kernel exists for this response width.
static_assert(!expert_mailbox_geometry_valid(with_result_bytes(kNanoGeometry, 4096)));
constexpr std::size_t kActivationBytes    = kGeometry.activation_bytes;
constexpr std::size_t kDecodeResultBytes  = kGeometry.result_bytes;
constexpr std::size_t kPrefillResultBytes = kGeometry.result_bytes;
constexpr std::size_t kPrefillPlaneBytes  = expert_route_plane_bytes(kGeometry);
constexpr std::size_t kPrefillScaleBytes  = kGeometry.prefill_a8.scale_bytes;
// Entries of a two-entry prefill ring, and the helper's result buffers for its response stream.
constexpr std::uint32_t kPrefillEntries = 2;
constexpr std::uint32_t kLayers         = kGeometry.layers;
// Every panel is sized for the widest round; rounds use a prefix of each layer's slice.
constexpr std::uint32_t kTokens = kExpertMailboxMaxTokens;
// The request wait of the cases that let it expire, instead of the default 90 s.
constexpr std::chrono::seconds kShortRequestWait{2};
constexpr double kResponseWaitSeconds = static_cast<double>(kExpertResponseWaitNs) * 1e-9;
constexpr auto kShortRoundBound =
    kShortRequestWait + std::chrono::nanoseconds{kExpertDecodeRoundMarginNs};

constexpr ExpertPrefillRing prefill_ring(std::uint32_t tokens) {
    return {.tokens = tokens, .entries = kPrefillEntries};
}

// Prints before it throws: after a fault of the 5090 the destructors on the way to main's handler
// end the process.
[[noreturn]] void fail(const char* message) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    throw std::runtime_error(message);
}

void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) { fail(cudaGetErrorString(status)); }
}

void require(bool valid, const char* message) {
    if (!valid) { fail(message); }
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

// Whether publishes run on the acquires' CUDA stream or on one of their own.
enum class PublishStream : std::uint8_t { Shared, Own };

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
    static constexpr std::size_t kRows          = std::size_t{kLayers} * kTokens;
    static constexpr std::uint32_t kResultWords = kDecodeResultBytes / sizeof(std::uint32_t);
    CudaBuffer x{kRows * kActivationBytes}, ids{kRows * 40}, weights{kRows * 40},
        out{kRows * kDecodeResultBytes}, count{4};
    HipBuffer hx{std::size_t{kTokens} * kActivationBytes}, hi{std::size_t{kTokens} * 40},
        hw{std::size_t{kTokens} * 40}, hn{4}, publication{8}, bad{4};

    // The CUDA views' round stamps, or null for none (ExpertMailboxView::cuda_times).
    ExpertCudaRoundTimes* stamps = nullptr;

    void initialize(const HipStream& stream) {
        for (auto* p : {&hx, &hi, &hw, &hn, &publication, &bad}) {
            hip_zero(p->data(), p->size(), stream);
        }
        stream.synchronize();
    }

    void input(std::uint32_t n, std::uint32_t seed) {
        std::vector<std::uint32_t> data(kRows * 1280);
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
        cuda_check(cudaMemcpy(ids.data, data.data(), kRows * 40, cudaMemcpyHostToDevice));
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            for (std::uint32_t i = 0; i < kTokens * 10; ++i) {
                data[l * kTokens * 10 + i] = seed ^ (l << 16) ^ i ^ 0x56780000U;
            }
        }
        cuda_check(cudaMemcpy(weights.data, data.data(), kRows * 40, cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(count.data, &n, 4, cudaMemcpyHostToDevice));
        cuda_check(cudaMemset(out.data, 0xcd, kRows * kDecodeResultBytes));
    }

    void output(std::uint32_t n, std::uint32_t seed, const HipStream& stream,
                std::uint32_t layers = 1) {
        std::uint32_t bad_count = 0;
        hip_copy_to_host(&bad_count, bad.data(), 4, stream);
        stream.synchronize();
        require(bad_count == 0, "HIP input nonce mismatch");
        std::vector<std::uint32_t> data(kRows * kResultWords);
        cuda_check(cudaMemcpy(data.data(), out.data, data.size() * 4, cudaMemcpyDeviceToHost));
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            for (std::uint32_t i = 0; i < kTokens * kResultWords; ++i) {
                require(data[std::size_t{l} * kTokens * kResultWords + i] ==
                            (l < layers && i < n * kResultWords ? seed ^ (l << 16) ^ i ^ 0xa5a5a5a5U
                                                                : 0xcdcdcdcdU),
                        "CUDA output nonce/untouched tail mismatch");
            }
        }
    }

    // Layer `layer` of a helper round's packet of `t` columns on `ring`: the import acquires the
    // request and stages the response, and the nonce kernel stands in for the helper Op, writing
    // the response payload in place through the HIP alias. As production does, packets of at most
    // ops::kMoeHelperPersistentMaxTokens columns publish it with the Op's completion signal and
    // wider ones with the mailbox's publish kernel queued after the Op.
    void helper(ExpertMailbox& box, std::uint32_t layer, std::uint32_t t, const HipStream& stream,
                ExpertDecodeRing ring = ExpertDecodeRing::Primary) {
        const ExpertMailboxView view = box.hip_view(ring);
        const auto* staged           = static_cast<const std::uint64_t*>(publication.data());
        const bool signalled = t <= static_cast<std::uint32_t>(ops::kMoeHelperPersistentMaxTokens);
        expert_mailbox_hip_import(view, layer, hx.data(), nullptr, hi.data(), hw.data(),
                                  static_cast<std::uint32_t*>(hn.data()),
                                  static_cast<std::uint64_t*>(publication.data()), t, stream);
        mailbox_test_nonce(hx.data(), hi.data(), hw.data(), view.slots[layer].partial,
                           static_cast<std::uint32_t*>(hn.data()),
                           signalled ? &view.slots[layer].response->word : nullptr, staged,
                           static_cast<std::uint32_t*>(bad.data()), stream);
        if (!signalled) { expert_mailbox_hip_publish(view, layer, staged, t, stream); }
    }

    // Layer `layer`'s request of a packet of `t` columns on `ring`.
    void publish(ExpertMailbox& box, std::uint32_t layer, std::uint32_t t, cudaStream_t stream,
                 ExpertDecodeRing ring = ExpertDecodeRing::Primary) {
        const auto layer_index = static_cast<std::size_t>(layer);
        ExpertMailboxView view = box.cuda_view(ring);
        view.cuda_times        = stamps;
        expert_mailbox_cuda_publish(
            view, layer, static_cast<std::byte*>(x.data) + layer_index * kTokens * kActivationBytes,
            nullptr, static_cast<std::byte*>(ids.data) + layer_index * kTokens * 40,
            static_cast<std::byte*>(weights.data) + layer_index * kTokens * 40,
            static_cast<std::uint32_t*>(count.data), t, stream);
    }

    void acquire(ExpertMailbox& box, std::uint32_t layer, cudaStream_t stream,
                 ExpertDecodeRing ring = ExpertDecodeRing::Primary) {
        ExpertMailboxView view = box.cuda_view(ring);
        view.cuda_times        = stamps;
        expert_mailbox_cuda_acquire(view, layer, static_cast<std::uint32_t*>(count.data),
                                    static_cast<std::byte*>(out.data) +
                                        static_cast<std::size_t>(layer) * kTokens *
                                            kDecodeResultBytes,
                                    stream);
    }

    // Layer `layer`'s exchange of an unsplit round of `t` columns on the primary ring.
    void primary(ExpertMailbox& box, std::uint32_t layer, std::uint32_t t, cudaStream_t stream) {
        publish(box, layer, t, stream);
        acquire(box, layer, stream);
    }
};

// Caller-owned device memory for the CUDA views' round stamps (ExpertCudaRoundTimes).
struct DeviceStamps {
    ExpertCudaRoundTimes* data = nullptr;

    DeviceStamps() {
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&data), sizeof(ExpertCudaRoundTimes)));
        cuda_check(cudaMemset(data, 0, sizeof(ExpertCudaRoundTimes)));
    }

    ~DeviceStamps() { static_cast<void>(cudaFree(data)); }

    DeviceStamps(const DeviceStamps&)            = delete;
    DeviceStamps& operator=(const DeviceStamps&) = delete;
};

// The last checked round's final stamps on each card: the 5090's last acquire end and the
// R9700's round end.
struct StampEnds {
    std::uint64_t cuda = 0, hip = 0;
};

// The device stamps of a joined round: on each card's own clock, every program's stamps follow
// its stream order (publish, acquire start, acquire end on the 5090; import start, import
// acquired on the R9700, in publication order), the HIP round end follows the last import, and
// every stamp is strictly later than the previous round's ends (a stamp this round did not write
// keeps an older value). `rings` is 1 for an unsplit round and 2 for a split one, whose programs
// run per layer on the primary ring and then on the split ring. Advances `previous`.
void require_ordered_times(const ExpertMailbox& box, const DeviceStamps& stamps, std::size_t rings,
                           StampEnds& previous) {
    ExpertCudaRoundTimes cuda{};
    cuda_check(cudaMemcpy(&cuda, stamps.data, sizeof(cuda), cudaMemcpyDeviceToHost));
    const ExpertHipRoundTimes& hip = box.hip_round_times();
    std::uint64_t hip_previous     = previous.hip;
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        for (std::size_t r = 0; r < rings; ++r) {
            const auto& packet = cuda.cuda[r][l];
            require(packet.publish_end > previous.cuda &&
                        packet.publish_end <= packet.acquire_start &&
                        packet.acquire_start <= packet.acquire_end,
                    "5090 packet stamps out of stream order or not rewritten");
            const auto& program = hip.hip[r][l];
            require(hip_previous < program.import_start &&
                        program.import_start <= program.import_acquired,
                    "R9700 import stamps out of stream order or not rewritten");
            hip_previous = program.import_acquired;
        }
    }
    require(hip_previous <= hip.round_end, "R9700 round end precedes the last import");
    previous = {.cuda = cuda.cuda[rings - 1][kLayers - 1].acquire_end, .hip = hip.round_end};
}

void replay() {
    CudaStream cuda;
    HipStream hip;
    Panels panels;
    panels.initialize(hip);
    const DeviceStamps stamps;
    panels.stamps = stamps.data;
    StampEnds ends;
    ExpertMailbox box(kGeometry, kTokens, 0, {});
    qualify_expert_mailbox(box, cuda.value, hip);
    // Changing packed T reuses the same slots/ingress; graph shape is fixed within each replay.
    // 47 is the widest mapped-copy round, 48 the narrowest DMA round and kTokens the widest. On
    // the mapped route 1, 46 and 47 leave one-, two- and three-row last import CTAs, whose batch
    // lanes past the rows reread the last unit and store nothing.
    for (const auto t : {1U, 4U, 20U, 46U, 47U, 48U, 60U, kTokens, 4U, 1U}) {
        HipGraph helper(hip);
        for (std::uint32_t l = 0; l < 48; ++l) { panels.helper(box, l, t, hip); }
        expert_mailbox_hip_round_end(box.hip_view(ExpertDecodeRing::Primary), hip);
        helper.instantiate();
        CudaGraph primary;
        cuda_check(cudaStreamBeginCapture(cuda.value, cudaStreamCaptureModeThreadLocal));
        for (std::uint32_t l = 0; l < 48; ++l) { panels.primary(box, l, t, cuda.value); }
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
            require_ordered_times(box, stamps, 1, ends);
        }
        std::printf("mailbox T=%u graph replays=7 layers=48 SKIP/work/last-slot=ok bytes=%zu\n", t,
                    box.bytes());
    }
}

void failure_case(const std::string& mode, std::uint32_t t = 1) {
    constexpr auto route    = ExpertImportRoute::Split48;
    const bool seal_timeout = mode == "seal-timeout";
    require(!seal_timeout || expert_request_dma(route, t),
            "seal-timeout requires a packet wide enough for request DMA");
    CudaStream cuda;
    HipStream hip;
    Panels panels;
    panels.initialize(hip);
    // The other modes keep the default request wait, which must not hold back their own end.
    ExpertMailbox box(kGeometry, t, 0, {}, route,
                      mode == "hip-deadline" ? std::chrono::nanoseconds{kShortRequestWait}
                                             : std::chrono::nanoseconds{kExpertRequestWaitNs});
    // Above T1, nine compact tokens make three active CTAs (the last partial) of the T20 import's
    // five and of the response acquire's ceil(T / 4), so every failure mode also covers the
    // observing CTAs' exit, those with tokens and those without, without a payload read.
    const std::uint32_t n = t == 1 ? 1 : 9;
    panels.input(mode == "invalid" ? t + 1 : n, 0xabcdef01U);
    const auto start = std::chrono::steady_clock::now();
    static_cast<void>(box.begin(t, 0, cuda.value, hip));
    if (mode == "failed") { mailbox_test_fail(box.hip_view(ExpertDecodeRing::Primary), hip); }
    if (mode == "delayed") { mailbox_test_delay(hip); }
    if (seal_timeout) {
        cuda_check(mailbox_test_claim_writer(box.cuda_view(ExpertDecodeRing::Primary), cuda.value));
        cuda_check(cudaStreamSynchronize(cuda.value));
        box.cancel();
    }
    if (mode != "cuda-deadline") { panels.helper(box, 0, t, hip); }
    if (mode == "late-cancel") {
        expert_mailbox_cuda_publish(box.cuda_view(ExpertDecodeRing::Primary), 0, panels.x.data,
                                    nullptr, panels.ids.data, panels.weights.data,
                                    static_cast<std::uint32_t*>(panels.count.data), t, cuda.value);
        cuda_check(cudaStreamSynchronize(cuda.value));
        hip.synchronize(); // response exists, but CUDA has not acquired it
        box.cancel();
        expert_mailbox_cuda_acquire(box.cuda_view(ExpertDecodeRing::Primary), 0,
                                    static_cast<std::uint32_t*>(panels.count.data), panels.out.data,
                                    cuda.value);
    } else if (mode != "cancel" && mode != "hip-deadline" && !seal_timeout) {
        panels.primary(box, 0, t, cuda.value);
    }
    if (mode == "cancel") { box.cancel(); }
    if (mode == "hip-deadline") {
        hip.synchronize(); // late CUDA must not write into a failed-acquire fixed DMA source
        panels.primary(box, 0, t, cuda.value);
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
        if (mode == "invalid") {
            // The writer publishes a Failed word and the helper's import records the cause.
            require(box.failure().code == ExpertWireError::Protocol &&
                        box.failure().side == ExpertWireSide::Hip,
                    "invalid packet lost its Protocol cause");
        }
        if (mode == "hip-deadline" || mode == "cuda-deadline") {
            require(box.failure().code == ExpertWireError::Deadline &&
                        box.failure().side ==
                            (mode == "hip-deadline" ? ExpertWireSide::Hip : ExpertWireSide::Cuda),
                    "an expired wait lost its cause");
            const std::chrono::duration<double> waited = std::chrono::steady_clock::now() - start;
            require(waited.count() >= (mode == "hip-deadline" ? 1.9 : kResponseWaitSeconds - 0.1),
                    "a wait expired before its bound");
        }
        if (seal_timeout) {
            const auto error = box.failure();
            require(error.code == ExpertWireError::Deadline && error.side == ExpertWireSide::Hip &&
                        error.layer == 0,
                    "missing HIP seal deadline after cancellation");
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
    require(elapsed < (mode == "cuda-deadline" ? kResponseWaitSeconds + 3.0 : 8.0),
            "a bounded failure took over three seconds longer than its waits");
    std::printf("mailbox %s T=%u seconds=%.3f status=ok\n", mode.c_str(), t, elapsed);
}

void teardown() {
    CudaStream cuda;
    HipStream hip;
    Panels panels;
    panels.initialize(hip);
    panels.input(1, 0x12345678U);
    {
        ExpertMailbox box(kGeometry, kTokens, 0, {});
        HipGraph helper(hip);
        for (std::uint32_t l = 0; l < kLayers; ++l) { panels.helper(box, l, kTokens, hip); }
        helper.instantiate();
        static_cast<void>(box.begin(kTokens, 0, cuda.value, hip));
        helper.launch(hip);
        panels.primary(box, 0, kTokens, cuda.value);
        cuda_check(cudaStreamSynchronize(cuda.value));
        box.cancel_and_drain(); // CUDA graph B never submits layers 1..47
    }
    panels.output(1, 0x12345678U, hip);
    {
        ExpertMailbox box(kGeometry, 1, 0, {});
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
        ExpertMailbox box(kGeometry, tokens, 0, {});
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
                panels.primary(box, 0, tokens,
                               cuda.value); // Graph A exists; graph B will not submit.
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
            panels.primary(box, layer, tokens, cuda.value);
        }
        box.finish();
        panels.output(1, 0x55667788U, hip, 48);
        std::printf("mailbox host exception/cancel/reuse T=%u nonce=ok\n", tokens);
    }
}

// Pipelined rounds over both decode rings: the first half's packet on the primary ring and the
// second half's on the split ring, each half with its own panels and seed, so a request or
// response that crosses rings fails the nonce checks.
constexpr std::uint32_t kSplitCapacity = 48;
constexpr std::array<ExpertDecodeRing, 2> kRings{ExpertDecodeRing::Primary,
                                                 ExpertDecodeRing::Split};

std::uint32_t split_seed(std::size_t half, std::uint32_t round) {
    return 0x51700000U ^ (static_cast<std::uint32_t>(half) << 8U) ^ round;
}

// Enqueues every layer's HIP programs, the first half's before the second's, and the CUDA
// publishes and acquires in the 5090's skewed order: per layer l, the first half's acquire of
// layer l - 1 and publish of layer l, then the second half's; the last layer's acquires follow,
// and the HIP round-end stamp follows the helper's last program.
void enqueue_split(ExpertMailbox& box, std::array<Panels, 2>& panels,
                   const std::array<std::uint32_t, 2>& packet, cudaStream_t cuda,
                   const HipStream& hip) {
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        for (std::size_t h = 0; h < 2; ++h) { panels[h].helper(box, l, packet[h], hip, kRings[h]); }
    }
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        for (std::size_t h = 0; h < 2; ++h) {
            if (l != 0) { panels[h].acquire(box, l - 1, cuda, kRings[h]); }
            panels[h].publish(box, l, packet[h], cuda, kRings[h]);
        }
    }
    for (std::size_t h = 0; h < 2; ++h) { panels[h].acquire(box, kLayers - 1, cuda, kRings[h]); }
    expert_mailbox_hip_round_end(box.hip_view(ExpertDecodeRing::Primary), hip);
}

// The startup nonce exchange with its split round, then split rounds of mapped packets (equal and
// unequal halves) and of DMA packets on both rings, with SKIP and partial halves.
void split_rounds() {
    CudaStream cuda;
    HipStream hip;
    std::array<Panels, 2> panels;
    const DeviceStamps stamps;
    for (auto& half : panels) {
        half.initialize(hip);
        half.stamps = stamps.data;
    }
    StampEnds ends;
    ExpertMailbox box(kGeometry, kTokens, kSplitCapacity, {});
    qualify_expert_mailbox(box, cuda.value, hip);
    for (const auto& [t, first] :
         {std::pair{18U, 6U}, std::pair{32U, 16U}, std::pair{40U, 16U}, std::pair{96U, 48U}}) {
        const std::array<std::uint32_t, 2> packet{first, t - first};
        for (std::uint32_t round = 0; round < 3; ++round) {
            // Round 1 skips the first half; round 2 sends one row fewer than the second half's
            // packet, which a DMA packet still moves whole without licensing its tail.
            const std::array<std::uint32_t, 2> n{round == 1 ? 0U : packet[0],
                                                 round == 2 ? packet[1] - 1 : packet[1]};
            for (std::size_t h = 0; h < 2; ++h) { panels[h].input(n[h], split_seed(h, round)); }
            static_cast<void>(box.begin(t, first, cuda.value, hip));
            enqueue_split(box, panels, packet, cuda.value, hip);
            box.finish();
            for (std::size_t h = 0; h < 2; ++h) {
                panels[h].output(n[h], split_seed(h, round), hip, kLayers);
            }
            require_ordered_times(box, stamps, 2, ends);
        }
        std::printf("mailbox split T=%u first=%u rounds=3 layers=48 skewed order=ok\n", t, first);
    }
}

// A failing split round of T32 (16 + 16 columns). split-cancel cancels once the first half's
// layer 0 completed, while the helper waits for the second half's; split-failed latches a helper
// failure on the split ring before any packet; split-unpublished completes the first half's layer
// 0 and never publishes the second half's, so the helper's import on the split ring reaches its
// deadline while no bounded CUDA wait is pending (whose own deadline, on another clock, could
// otherwise fire first and name the primary ring). Each must finish within the
// bounded time with a sticky failure that names the split ring, leave every unacquired output
// untouched, and refuse another round.
void split_failure(const std::string& mode) {
    CudaStream cuda;
    HipStream hip;
    std::array<Panels, 2> panels;
    for (auto& half : panels) { half.initialize(hip); }
    ExpertMailbox box(kGeometry, kTokens, kSplitCapacity, {}, ExpertImportRoute::Split48,
                      kShortRequestWait);
    constexpr std::uint32_t t = 32, first = 16;
    const std::array<std::uint32_t, 2> packet{first, t - first};
    for (std::size_t h = 0; h < 2; ++h) { panels[h].input(packet[h], split_seed(h, 0)); }
    const auto start = std::chrono::steady_clock::now();
    static_cast<void>(box.begin(t, first, cuda.value, hip));
    // Layers of the first half whose response CUDA acquires before the failure.
    std::uint32_t completed = 0;
    if (mode == "split-cancel") {
        for (std::size_t h = 0; h < 2; ++h) { panels[h].helper(box, 0, packet[h], hip, kRings[h]); }
        panels[0].primary(box, 0, packet[0], cuda.value);
        cuda_check(cudaStreamSynchronize(cuda.value));
        box.cancel();
        completed = 1;
    } else if (mode == "split-failed") {
        mailbox_test_fail(box.hip_view(ExpertDecodeRing::Split), hip);
        enqueue_split(box, panels, packet, cuda.value, hip);
    } else if (mode == "split-unpublished") {
        for (std::size_t h = 0; h < 2; ++h) { panels[h].helper(box, 0, packet[h], hip, kRings[h]); }
        panels[0].primary(box, 0, packet[0], cuda.value);
        hip.synchronize();
        completed = 1;
    } else {
        throw std::invalid_argument("unknown split failure mode " + mode);
    }
    bool threw = false;
    try {
        box.finish();
    } catch (const HipError&) { threw = true; }
    const ExpertWireFailure failure = box.failure();
    require(threw && failure.code != ExpertWireError::None, "split failure was not latched");
    require(failure.ring == ExpertDecodeRing::Split && failure.layer == 0,
            "split failure record does not name the split ring's first layer");
    require(mode != "split-unpublished" || failure.code == ExpertWireError::Deadline,
            "unpublished split half did not reach the helper's import deadline");
    bool sticky = false;
    try {
        box.finish();
    } catch (const HipError&) { sticky = true; }
    require(sticky, "joined split failure was licensed by a later finish");
    panels[0].output(completed == 0 ? 0 : packet[0], split_seed(0, 0), hip, completed);
    panels[1].output(0, 0, hip);
    bool poisoned = false;
    try {
        static_cast<void>(box.begin(t, first, cuda.value, hip));
    } catch (const HipError&) { poisoned = true; }
    require(poisoned, "failed split mailbox reused");
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    require(elapsed < 8.0, "bounded split failure took over eight seconds");
    std::printf("mailbox %s T=%u first=%u seconds=%.3f status=ok\n", mode.c_str(), t, first,
                elapsed);
}

// A host exception after both halves' layer 0 of a split round drains through cancel_and_drain
// without poisoning, and recovery resets both rings, so a split and an unsplit round complete.
void split_host_abort() {
    CudaStream cuda;
    HipStream hip;
    std::array<Panels, 2> panels;
    for (auto& half : panels) { half.initialize(hip); }
    ExpertMailbox box(kGeometry, kTokens, kSplitCapacity, {});
    constexpr std::uint32_t t = 32, first = 16;
    const std::array<std::uint32_t, 2> packet{first, t - first};
    for (std::size_t h = 0; h < 2; ++h) { panels[h].input(packet[h], split_seed(h, 0)); }
    bool original = false;
    try {
        try {
            static_cast<void>(box.begin(t, first, cuda.value, hip));
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                for (std::size_t h = 0; h < 2; ++h) {
                    panels[h].helper(box, l, packet[h], hip, kRings[h]);
                }
            }
            for (std::size_t h = 0; h < 2; ++h) {
                panels[h].publish(box, 0, packet[h], cuda.value, kRings[h]);
                panels[h].acquire(box, 0, cuda.value, kRings[h]);
            }
            cuda_check(cudaStreamSynchronize(cuda.value));
            throw std::runtime_error("injected host gather failure");
        } catch (...) {
            box.cancel_and_drain();
            throw;
        }
    } catch (const std::runtime_error& error) {
        original = std::string(error.what()) == "injected host gather failure";
    }
    require(original && box.drained() && box.failure().code == ExpertWireError::None,
            "split host abort lost its cause or poisoned joined mailbox state");
    for (std::size_t h = 0; h < 2; ++h) { panels[h].input(packet[h], split_seed(h, 1)); }
    static_cast<void>(box.begin(t, first, cuda.value, hip));
    enqueue_split(box, panels, packet, cuda.value, hip);
    box.finish();
    for (std::size_t h = 0; h < 2; ++h) {
        panels[h].output(packet[h], split_seed(h, 1), hip, kLayers);
    }
    panels[0].input(t, split_seed(0, 2));
    static_cast<void>(box.begin(t, 0, cuda.value, hip));
    for (std::uint32_t l = 0; l < kLayers; ++l) { panels[0].helper(box, l, t, hip); }
    for (std::uint32_t l = 0; l < kLayers; ++l) { panels[0].primary(box, l, t, cuda.value); }
    box.finish();
    panels[0].output(t, split_seed(0, 2), hip, kLayers);
    std::puts("mailbox split host exception/drain/split and unsplit reuse=ok");
}

// Publication words of earlier rounds, seeded through the host alias at idle boundaries into every
// request and response slot of both rings, never match: an unsplit round and then a split round
// complete with their own counts. The seeds carry other fields and, on even layers, the sequence
// of the next round minus 1024, which only a torn 64-bit read could turn into a match.
void stale_words() {
    CudaStream cuda;
    HipStream hip;
    std::array<Panels, 2> panels;
    for (auto& half : panels) { half.initialize(hip); }
    ExpertMailbox box(kGeometry, kTokens, kSplitCapacity, {});
    qualify_expert_mailbox(box, cuda.value, hip);
    const std::array<ExpertMailboxView, 2> host{box.host_view(ExpertDecodeRing::Primary),
                                                box.host_view(ExpertDecodeRing::Split)};
    const auto seed_words = [&](std::uint64_t previous) {
        for (const auto& view : host) {
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                const std::uint64_t sequence = l % 2 == 0 ? previous + 1 - 1024 : previous;
                for (auto* header : {view.slots[l].request, view.slots[l].response}) {
                    std::atomic_ref<std::uint64_t>(header->word)
                        .store(expert_decode_word(sequence, l, ExpertDecodeStatus::Work, 20, 7),
                               std::memory_order_release);
                }
            }
        }
    };
    constexpr std::uint32_t t = 20, n = 9;
    panels[0].input(t, split_seed(0, 0));
    auto sequence = box.begin(t, 0, cuda.value, hip);
    for (std::uint32_t l = 0; l < kLayers; ++l) { panels[0].helper(box, l, t, hip); }
    for (std::uint32_t l = 0; l < kLayers; ++l) { panels[0].primary(box, l, t, cuda.value); }
    box.finish();
    seed_words(sequence);
    panels[0].input(n, split_seed(0, 1));
    sequence = box.begin(t, 0, cuda.value, hip);
    for (std::uint32_t l = 0; l < kLayers; ++l) { panels[0].helper(box, l, t, hip); }
    for (std::uint32_t l = 0; l < kLayers; ++l) { panels[0].primary(box, l, t, cuda.value); }
    box.finish();
    panels[0].output(n, split_seed(0, 1), hip, kLayers);
    seed_words(sequence);
    constexpr std::uint32_t first = 16, total = 32;
    const std::array<std::uint32_t, 2> packet{first, total - first};
    const std::array<std::uint32_t, 2> counts{5, 11};
    for (std::size_t h = 0; h < 2; ++h) { panels[h].input(counts[h], split_seed(h, 2)); }
    static_cast<void>(box.begin(total, first, cuda.value, hip));
    enqueue_split(box, panels, packet, cuda.value, hip);
    box.finish();
    for (std::size_t h = 0; h < 2; ++h) {
        panels[h].output(counts[h], split_seed(h, 2), hip, kLayers);
    }
    std::puts("mailbox stale publication words rejected=ok");
}

// A Failed response word whose cause the acquire's poll does not observe (here no HIP record at
// all) drains the acquire as Cancelled, never Protocol, and copies nothing. With the host's
// cancellation of the round, as when the helper's import stopped on it, the round is recovered;
// without it, the mailbox refuses reuse.
void failed_response(bool host_cancel) {
    CudaStream cuda;
    HipStream hip;
    Panels panels;
    panels.initialize(hip);
    ExpertMailbox box(kGeometry, 1, 0, {});
    ExpertDecodeHeader* const response = box.host_view(ExpertDecodeRing::Primary).slots[0].response;
    panels.input(1, 0x0badf00dU);
    const auto sequence = box.begin(1, 0, cuda.value, hip);
    std::atomic_ref<std::uint64_t>(response->word)
        .store(expert_decode_word(sequence, 0, ExpertDecodeStatus::Failed, 0, 0),
               std::memory_order_release);
    panels.acquire(box, 0, cuda.value);
    cuda_check(cudaStreamSynchronize(cuda.value));
    if (host_cancel) { box.cancel(); }
    bool threw = false;
    try {
        box.finish();
    } catch (const HipError&) { threw = true; }
    require(threw && box.failure().code == ExpertWireError::Cancelled,
            "Failed response word was licensed or latched a fatal cause");
    panels.output(0, 0, hip);
    if (host_cancel) {
        box.cancel_and_drain();
        require(box.failure().code == ExpertWireError::None, "host-cancelled round not recovered");
        panels.input(1, 0x0d15ea5eU);
        static_cast<void>(box.begin(1, 0, cuda.value, hip));
        panels.helper(box, 0, 1, hip);
        panels.primary(box, 0, 1, cuda.value);
        box.finish();
        panels.output(1, 0x0d15ea5eU, hip);
    } else {
        bool poisoned = false;
        try {
            static_cast<void>(box.begin(1, 0, cuda.value, hip));
        } catch (const HipError&) { poisoned = true; }
        require(poisoned, "uncancelled Failed response let the mailbox be reused");
    }
    std::printf("mailbox Failed response word host-cancel=%d status=ok\n", host_cancel ? 1 : 0);
}

struct CudaPinned {
    void* data = nullptr;

    explicit CudaPinned(std::size_t bytes) { cuda_check(cudaMallocHost(&data, bytes)); }

    ~CudaPinned() {
        if (cudaFreeHost(data) != cudaSuccess) { std::terminate(); }
    }

    CudaPinned(const CudaPinned&)            = delete;
    CudaPinned& operator=(const CudaPinned&) = delete;
};

// Keeps the 5090's link busy until `stop`, as mailbox_test_hip_copy_loop does the R9700's.
void cuda_copy_loop(const std::atomic<bool>& stop) {
    constexpr std::size_t kBytes = std::size_t{64} << 20;
    const CudaStream stream;
    const CudaPinned host(kBytes);
    const CudaBuffer device(kBytes);
    for (bool upload = true; !stop.load(std::memory_order_relaxed); upload = !upload) {
        cuda_check(upload ? cudaMemcpyAsync(device.data, host.data, kBytes, cudaMemcpyHostToDevice,
                                            stream.value)
                          : cudaMemcpyAsync(host.data, device.data, kBytes, cudaMemcpyDeviceToHost,
                                            stream.value));
        cuda_check(cudaStreamSynchronize(stream.value));
    }
}

// The qualification of the publication word's one platform assumption: 8-byte single-copy
// atomicity of racing system-scope reads across both links (expert_mailbox_word_fuzz.h). For
// `seconds` per direction, one device republishes a word of the mailbox's mapped memory while the
// other polls it, beside 64 MiB copy loops on both links; any torn or regressing value fails. The
// writer stores continuously for the reader's whole poll window, so every read races stores in
// flight; the report gives the writer's steps against the reader's reads, changes and skips (a
// change past more than one step: stores kept landing between consecutive reads).
void word_atomicity(double seconds) {
    CudaStream cuda;
    HipStream hip, hip_copies;
    const ExpertMailbox box(kGeometry, 1, 0, {});
    const ExpertMailboxView c = box.cuda_view(ExpertDecodeRing::Primary);
    const ExpertMailboxView h = box.hip_view(ExpertDecodeRing::Primary);
    CudaBuffer cuda_result(sizeof(mailbox_fuzz::FuzzResult)), cuda_steps(sizeof(std::uint64_t));
    const HipBuffer hip_result(sizeof(mailbox_fuzz::FuzzResult)), hip_steps(sizeof(std::uint64_t));
    std::atomic<bool> stop{false};
    std::exception_ptr copy_error;
    std::atomic<bool> copy_failed{false};
    const auto guarded = [&](auto&& body) {
        return [&, body] {
            try {
                body();
            } catch (...) {
                if (!copy_failed.exchange(true)) { copy_error = std::current_exception(); }
            }
        };
    };
    std::thread cuda_copies(guarded([&] { cuda_copy_loop(stop); }));
    std::thread hip_copies_thread(guarded([&] { mailbox_test_hip_copy_loop(stop, hip_copies); }));
    const double timeout  = seconds + 30.0;
    const auto timeout_ns = static_cast<std::uint64_t>(timeout * 1e9);
    std::array<mailbox_fuzz::FuzzResult, 2> results{};
    std::array<std::uint64_t, 2> steps{};
    std::exception_ptr run_error;
    try {
        // CUDA writes slot 0's request word (stop flag: slot 1's), the R9700 reads it.
        mailbox_test_fuzz_reader(&h.slots[0].request->word, &h.slots[1].request->word, timeout,
                                 static_cast<mailbox_fuzz::FuzzResult*>(hip_result.data()), hip);
        cuda_check(mailbox_test_fuzz_writer(&c.slots[0].request->word, &c.slots[1].request->word,
                                            static_cast<std::uint64_t>(seconds * 1e9),
                                            static_cast<std::uint64_t*>(cuda_steps.data),
                                            cuda.value));
        cuda_check(cudaStreamSynchronize(cuda.value));
        hip.synchronize();
        hip_copy_to_host(&results[0], hip_result.data(), sizeof(results[0]), hip);
        hip.synchronize();
        cuda_check(
            cudaMemcpy(&steps[0], cuda_steps.data, sizeof(steps[0]), cudaMemcpyDeviceToHost));
        // The R9700 writes slot 2's request word (stop flag: slot 3's), CUDA reads it.
        cuda_check(mailbox_test_fuzz_reader(
            &c.slots[2].request->word, &c.slots[3].request->word, timeout_ns,
            static_cast<mailbox_fuzz::FuzzResult*>(cuda_result.data), cuda.value));
        mailbox_test_fuzz_writer(&h.slots[2].request->word, &h.slots[3].request->word, seconds,
                                 static_cast<std::uint64_t*>(hip_steps.data()), hip);
        hip.synchronize();
        cuda_check(cudaStreamSynchronize(cuda.value));
        cuda_check(
            cudaMemcpy(&results[1], cuda_result.data, sizeof(results[1]), cudaMemcpyDeviceToHost));
        hip_copy_to_host(&steps[1], hip_steps.data(), sizeof(steps[1]), hip);
        hip.synchronize();
    } catch (...) { run_error = std::current_exception(); }
    stop = true;
    cuda_copies.join();
    hip_copies_thread.join();
    if (run_error) { std::rethrow_exception(run_error); }
    if (copy_error) { std::rethrow_exception(copy_error); }
    const std::array<const char*, 2> names{"cuda->hip", "hip->cuda"};
    for (std::size_t d = 0; d < 2; ++d) {
        const auto& r = results[d];
        std::printf(
            "mailbox word atomicity %s seconds=%.0f writer-steps=%llu reads=%llu "
            "changes=%llu skips=%llu tears=%llu regressions=%llu timed_out=%llu\n",
            names[d], seconds, static_cast<unsigned long long>(steps[d]),
            static_cast<unsigned long long>(r.reads), static_cast<unsigned long long>(r.changes),
            static_cast<unsigned long long>(r.skips), static_cast<unsigned long long>(r.tears),
            static_cast<unsigned long long>(r.regressions),
            static_cast<unsigned long long>(r.timed_out));
        require(r.timed_out == 0, "fuzz reader never saw the writer finish");
        require(r.tears == 0 && r.regressions == 0, "publication word read torn or out of order");
        // Each change is a racing read of a word in flight; too few would exercise nothing.
        require(steps[d] >= 100000 && r.changes >= 100000,
                "fuzz observed too few publications to qualify atomicity");
    }
}

void split_suite() {
    split_rounds();
    for (const auto* mode : {"split-cancel", "split-failed", "split-unpublished"}) {
        split_failure(mode);
    }
    split_host_abort();
}

// The 5090 publishes layer 1 of a round only after `stall`, as when its forward waits for rows from
// disk. The helper's import waits, and the round and the one after it complete exactly.
void slow_request(std::chrono::seconds stall) {
    CudaStream cuda;
    HipStream hip;
    Panels panels;
    panels.initialize(hip);
    ExpertMailbox box(kGeometry, 1, 0, {});
    for (const auto seed : {0x27182818U, 0x31415926U}) {
        panels.input(1, seed);
        const auto start = std::chrono::steady_clock::now();
        static_cast<void>(box.begin(1, 0, cuda.value, hip));
        for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
            panels.helper(box, layer, 1, hip);
            if (layer == 1 && stall.count() != 0) {
                cuda_check(cudaLaunchHostFunc(
                    cuda.value,
                    [](void* wait) {
                        std::this_thread::sleep_for(
                            *static_cast<const std::chrono::seconds*>(wait));
                    },
                    &stall));
            }
            panels.primary(box, layer, 1, cuda.value);
        }
        box.finish();
        const std::chrono::duration<double> taken = std::chrono::steady_clock::now() - start;
        require(taken >= stall, "the stalled round did not wait for its request");
        require(box.failure().code == ExpertWireError::None, "a stalled request failed its round");
        panels.output(1, seed, hip, kLayers);
        std::printf("mailbox slow request stall=%llds seconds=%.3f status=ok\n",
                    static_cast<long long>(stall.count()), taken.count());
        stall = {};
    }
}

void late_finish() {
    CudaStream cuda;
    HipStream hip;
    Panels panels;
    panels.initialize(hip);
    ExpertMailbox box(kGeometry, 1, 0, {}, ExpertImportRoute::Split48, kShortRequestWait);
    panels.input(1, 0x31415926U);
    for (int round = 0; round < 2; ++round) {
        static_cast<void>(box.begin(1, 0, cuda.value, hip));
        for (std::uint32_t layer = 0; layer < 48; ++layer) {
            panels.helper(box, layer, 1, hip);
            panels.primary(box, layer, 1, cuda.value);
        }
        cuda_check(cudaStreamSynchronize(cuda.value));
        hip.synchronize();
        if (round == 0) { std::this_thread::sleep_for(kShortRoundBound + std::chrono::seconds(1)); }
        box.finish();
        require(box.failure().code == ExpertWireError::None,
                "completed round poisoned by host stall");
        panels.output(1, 0x31415926U, hip, 48);
    }
    std::puts("mailbox late finish and persistent-watchdog rearm=ok");
}

// Keep the injected work finite in case the watch fails, but longer than the harness's timeout.
constexpr auto kStallInjection = kExpertStallBound + std::chrono::seconds(10);

enum class StallPoint : std::uint8_t { BeforePublish, AfterPublish, RouteIds, DraftSubmission };

using StallClock = std::chrono::steady_clock;
std::atomic<StallClock::time_point> stall_injected_at{};

void mark_stall_injection() {
    stall_injected_at.store(StallClock::now(), std::memory_order_release);
    std::fputs("stall injection armed\n", stderr);
}

void stall_exit(std::string_view message) noexcept {
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        StallClock::now() - stall_injected_at.load(std::memory_order_acquire));
    std::fprintf(stderr, "%.*s\nstall injection elapsed: %lld ms\n",
                 static_cast<int>(message.size()), message.data(),
                 static_cast<long long>(elapsed.count()));
    std::_Exit(70);
}

[[noreturn]] void stalled_before_mailbox(const CudaStream& cuda, StallPoint point) {
    ExpertMailbox box(kGeometry, 1, 0, {}, ExpertImportRoute::Mapped);
    const ExpertMailboxStallGroup watch(box);
    // The event sits behind work that cannot retire yet, without opening a mailbox round.
    const CudaEvent route_ids(cudaEventDisableTiming);
    cuda_check(cudaLaunchHostFunc(
        cuda.value, [](void*) { std::this_thread::sleep_for(kStallInjection); }, nullptr));
    cuda_check(cudaEventRecord(route_ids.get(), cuda.value));
    mark_stall_injection();
    if (point == StallPoint::RouteIds) {
        targets::mistral5::wait_for_route_ids(route_ids.get(), box.stall_watch());
    } else {
        // Simulate a CUDA runtime call blocked in the draft submission phase. Production
        // does not synchronize this event; it uses the same phase until mailbox begin.
        const ExpertStallWatch::Wait wait(box.stall_watch(), ExpertStallPhase::CudaDraftSubmit);
        cuda_check(cudaEventSynchronize(route_ids.get()));
    }
    fail("unwatched pre-mailbox CUDA stall returned");
}

void progress_stall(StallPoint point) {
    set_unrecoverable_failure_handler(&stall_exit);
    const CudaStream cuda;
    if (point == StallPoint::RouteIds || point == StallPoint::DraftSubmission) {
        stalled_before_mailbox(cuda, point);
    }

    const HipStream hip;
    Panels panels;
    panels.initialize(hip);
    panels.input(1, 0x31415926U);
    ExpertMailbox box(kGeometry, 1, 0, {}, ExpertImportRoute::Mapped);
    const ExpertMailboxStallGroup watch(box);
    const auto& last = box.host_view(ExpertDecodeRing::Primary).slots[kLayers - 1];
    if (point == StallPoint::BeforePublish) { mark_stall_injection(); }
    const auto sequence = box.begin(1, 0, cuda.value, hip);
    if (point == StallPoint::BeforePublish) { mailbox_test_delay(hip, kStallInjection); }
    for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
        panels.helper(box, layer, 1, hip);
        panels.primary(box, layer, 1, cuda.value);
    }
    if (point == StallPoint::AfterPublish) {
        // Retire all CUDA work before injecting a stall in the HIP join.
        cuda_check(cudaStreamSynchronize(cuda.value));
    }
    const auto published = std::atomic_ref(last.response->word).load(std::memory_order_acquire);
    require((expert_decode_sequence(published) == sequence) == (point == StallPoint::AfterPublish),
            "last response was not in the required state before joining");
    if (point == StallPoint::AfterPublish) {
        mailbox_test_delay(hip, kStallInjection);
        mark_stall_injection();
    }
    box.finish();
    fail("unwatched HIP stream join returned");
}

enum class GroupStall : std::uint8_t { None, Peer, PostPublication };

void group_prefill_progress(GroupStall stall) {
    set_unrecoverable_failure_handler(&stall_exit);
    constexpr std::uint32_t kSubChunks = 4;
    constexpr std::uint32_t kRequests  = 2 * kSubChunks;
    const CudaStream cuda;
    const HipStream first_hip;
    const HipStream second_hip;
    const ExpertPrefillRing ring{.tokens = 1, .entries = kSubChunks};
    ExpertMailbox first(kNanoGeometry, 1, 0, ring);
    ExpertMailbox second(kNanoGeometry, 1, 0, ring);
    const ExpertMailboxStallGroup watch(first, &second);
    const auto first_sequence =
        first.begin_prefill(kRequests, kSubChunks, cuda.value, first_hip, first_hip);
    const auto second_sequence =
        second.begin_prefill(kRequests, kSubChunks, cuda.value, second_hip, second_hip);
    // Host stand-ins write the real mailbox tickets. The streams have no expert kernel work:
    // only publication cadence, the inter-layer dependency and the host joins matter here.
    const auto publish = [](ExpertPrefillView view, std::uint64_t sequence, std::uint32_t request) {
        std::atomic_ref(view.slots[request % kSubChunks].response->sequence)
            .store(expert_prefill_ticket(sequence, request), std::memory_order_release);
    };
    const auto fast = first.host_prefill_view();
    const auto slow = second.host_prefill_view();
    if (stall != GroupStall::None) {
        for (std::uint32_t request = 0; request < kRequests; ++request) {
            publish(fast, first_sequence, request);
        }
        if (stall == GroupStall::Peer) {
            require(first.join_helper_streams(), "early helper did not join");
            mark_stall_injection();
            publish(slow, second_sequence, 0);
        } else {
            mark_stall_injection();
            for (std::uint32_t request = 0; request < kRequests; ++request) {
                publish(slow, second_sequence, request);
            }
        }
        // In the post-publication case, the primary stalls before entering an explicit wait.
        std::this_thread::sleep_for(kStallInjection);
        fail("unwatched two-helper prefill stall returned");
    }
    for (std::uint32_t base = 0; base < kRequests; base += kSubChunks) {
        for (std::uint32_t request = base; request < base + kSubChunks; ++request) {
            publish(fast, first_sequence, request);
        }
        std::atomic<bool> answered{false};
        const std::jthread peer([&, base] {
            for (std::uint32_t request = base; request < base + kSubChunks; ++request) {
                std::this_thread::sleep_for(std::chrono::seconds{4});
                publish(slow, second_sequence, request);
            }
            answered.store(true, std::memory_order_release);
            answered.notify_one();
        });
        if (base == 0) {
            // Layer one cannot publish until both helpers' layer-zero answers are consumed.
            const CudaStream dependency;
            const CudaEvent ready(cudaEventDisableTiming);
            cuda_check(cudaLaunchHostFunc(
                dependency.value,
                [](void* context) {
                    static_cast<const std::atomic<bool>*>(context)->wait(false,
                                                                         std::memory_order_acquire);
                },
                &answered));
            cuda_check(cudaEventRecord(ready.get(), dependency.value));
            targets::mistral5::wait_for_route_ids(ready.get(), first.stall_watch());
        }
        // On the final layer the owner is still submitting work; no explicit wait is armed.
    }
    require(first.join_helper_streams() && second.join_helper_streams(), "prefill HIP join failed");
    first.finish();
    second.finish();
}

void asynchronous_error() {
    // Intentional context poisoning runs in its own CTest process. CUDA handles cannot be
    // destroyed through the failed context; retain them until process exit, as production does
    // for allocations whose runtime join failed. HIP must still drain normally.
    cudaStream_t cuda = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&cuda, cudaStreamNonBlocking));
    HipStream hip;
    {
        ExpertMailbox box(kGeometry, 1, 0, {});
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

// Asks the kernel to reclaim the pages of `range`, as a host short of memory would, and returns the
// queue evictions that follow, by the driver's trigger.
[[nodiscard]] KfdQueueEvictionCounts after_reclaim(KfdQueueEvictions& evictions,
                                                   std::span<std::byte> range) {
    const std::optional<KfdQueueEvictionCounts> before = evictions.count();
    if (!before) { throw std::runtime_error("cannot read the driver's queue eviction events"); }
    if (madvise(range.data(), range.size(), MADV_PAGEOUT) != 0) {
        throw std::runtime_error(std::string("MADV_PAGEOUT failed: ") + std::strerror(errno));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const std::optional<KfdQueueEvictionCounts> after = evictions.count();
    if (!after) { throw std::runtime_error("the driver's queue eviction events ended"); }
    return {.userptr = after->userptr - before->userptr, .other = after->other - before->other};
}

// Reclaim of the mailbox's pages, and of a copy buffer as a helper's bank reader has it, must not
// stop the helper's queues, while reclaim of the two backings that are not allowed must: pinned
// shared anonymous memory, and cudaMallocHost memory (PinnedHostBuffer), which the bank reader's
// buffer once was. The controls also show that the event source is not silent. Only evictions with
// the driver's userptr trigger count, the ones that registered host memory causes.
//
// Exposed memory stops the queues on every attempt, while the host may also move ROCr's own pages
// meanwhile, so one quiet attempt of three passes. ROCr's own buffers must be in driver memory
// (require_hip_driver_memory).
//
// What this does not show. It exercises reclaim (MADV_PAGEOUT), not compaction, which only root
// can force (/proc/sys/vm/compact_memory); both skip a pinned private anonymous page before they
// unmap it, and both unmap a pinned shared page first. The private pages are immune only because
// the NVIDIA driver's pin is one the kernel recognises as a pin (FOLL_PIN) and not a plain page
// reference. The counter is the one a helper reports, for the card at `pci`, but its evictions do
// not prove that it found that card: the driver reports each stop on every card of the process.
void reclaim_keeps_queues(std::string_view pci) {
    require_hip_driver_memory();
    CudaStream cuda;
    const HipStream hip;
    ExpertMailbox box(kIqGeometry, kTokens, kTokens, {});
    qualify_expert_mailbox(box, cuda.value, hip); // The helper's queues exist from here on.
    KfdQueueEvictions evictions(pci);
    const auto quiet_after_reclaim = [&](const char* name, std::span<std::byte> range) {
        for (int attempt = 1; attempt <= 3; ++attempt) {
            const KfdQueueEvictionCounts stopped = after_reclaim(evictions, range);
            std::printf("%s reclaim attempt=%d bytes=%zu evictions userptr=%llu other=%llu\n", name,
                        attempt, range.size(), static_cast<unsigned long long>(stopped.userptr),
                        static_cast<unsigned long long>(stopped.other));
            if (stopped.userptr == 0) { return true; }
        }
        return false;
    };
    const bool quiet = quiet_after_reclaim(
        "mailbox", {reinterpret_cast<std::byte*>(box.host_prefill_view().control), box.bytes()});

    constexpr std::size_t kBytes = std::size_t{1} << 20;
    // As the bank reader uses its buffer: the helper copies into `host` by DMA and the primary
    // copies out of it, so both drivers have used their mappings before the reclaim.
    const auto use_as_copy_buffer = [&](void* host) {
        const std::span<std::byte> range(static_cast<std::byte*>(host), kBytes);
        const HipBuffer source(kBytes);
        const DeviceBuffer target(kBytes);
        hip_zero(source.data(), kBytes, hip);
        std::ranges::fill(range, std::byte{0x5a});
        hip_copy_to_host(host, source.data(), kBytes, hip);
        hip.synchronize();
        require(std::ranges::all_of(range, [](std::byte value) { return value == std::byte{}; }),
                "the helper's copy did not reach the copy buffer");
        cuda_check(cudaMemcpyAsync(target.p, host, kBytes, cudaMemcpyHostToDevice, cuda.value));
        cuda_check(cudaStreamSynchronize(cuda.value));
        return range;
    };
    bool copies_quiet = false;
    {
        const AnonymousPinnedMemory copies(kBytes, CudaHostAccess::Copies);
        const HipHostRegistration registration(copies.data(), copies.size());
        copies_quiet = quiet_after_reclaim("copy buffer", use_as_copy_buffer(copies.data()));
    }
    const auto report_control = [](const char* name, const KfdQueueEvictionCounts& stopped) {
        std::printf("%s control evictions userptr=%llu other=%llu\n", name,
                    static_cast<unsigned long long>(stopped.userptr),
                    static_cast<unsigned long long>(stopped.other));
    };
    KfdQueueEvictionCounts allocated;
    {
        // Page-aligned, as MADV_PAGEOUT needs.
        const PinnedHostBuffer copies(kBytes, 4096);
        const HipHostRegistration registration(copies.data(), copies.size());
        allocated = after_reclaim(evictions, use_as_copy_buffer(copies.data()));
    }
    report_control("cudaMallocHost", allocated);

    void* const shared =
        mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    require(shared != MAP_FAILED, "cannot map the shared control");
    cuda_check(cudaHostRegister(shared, kBytes, cudaHostRegisterMapped));
    KfdQueueEvictionCounts control;
    {
        const HipHostRegistration registration(shared, kBytes);
        control = after_reclaim(evictions, {static_cast<std::byte*>(shared), kBytes});
    }
    cuda_check(cudaHostUnregister(shared));
    require(munmap(shared, kBytes) == 0, "cannot unmap the shared control");
    report_control("shared", control);

    require(control.userptr > 0, "reclaim of pinned shared memory did not stop the queues");
    require(allocated.userptr > 0, "reclaim of cudaMallocHost memory did not stop the queues");
    require(quiet, "reclaim of the mailbox stopped the helper's queues");
    require(copies_quiet, "reclaim of the copy buffer stopped the helper's queues");
    qualify_expert_mailbox(box, cuda.value, hip);
}

// The 5090 faults in a decode round after finish has begun to wait for the helper, whose import
// waits for a request that cannot come. The watchdog finds the fault within about a second, far
// inside the request wait. As in asynchronous_error(), the process and the stream are lost.
void late_cuda_fault() {
    // Read by the first CUDA call. By default a kernel's first launch loads it, which may wait for
    // the running host function: the fault would then come before finish.
    require(setenv("CUDA_MODULE_LOADING", "EAGER", 1) == 0, "cannot change the environment");
    cudaStream_t cuda = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&cuda, cudaStreamNonBlocking));
    HipStream hip;
    Panels panels;
    panels.initialize(hip);
    {
        ExpertMailbox box(kGeometry, 1, 0, {});
        static_cast<void>(box.begin(1, 0, cuda, hip));
        panels.helper(box, 0, 1, hip);
        using Seconds     = std::chrono::duration<double>;
        const auto queued = std::chrono::steady_clock::now();
        cuda_check(cudaLaunchHostFunc(
            cuda, [](void*) { std::this_thread::sleep_for(std::chrono::seconds(2)); }, nullptr));
        const auto launch = mailbox_test_cuda_error(cuda);
        require(launch == cudaSuccess || launch == cudaErrorIllegalAddress,
                "unexpected fault-injection launch status");
        const auto start = std::chrono::steady_clock::now();
        bool typed       = false;
        try {
            box.finish();
        } catch (const HipError&) { typed = true; }
        const Seconds launching = start - queued;
        const Seconds taken     = std::chrono::steady_clock::now() - start;
        std::printf("mailbox late CUDA fault launch=%.3f s finish=%.3f s\n", launching.count(),
                    taken.count());
        require(typed, "finish did not report the CUDA fault");
        require(box.failure().code == ExpertWireError::Runtime &&
                    box.failure().side == ExpertWireSide::Host && !box.drained(),
                "a CUDA fault during the helper's wait did not become a Host Runtime failure");
        require(hip.ready(), "an aborted decode round left HIP work pending");
        require(launching.count() < 0.5, "the launch waited, so finish began after the fault");
        require(taken.count() >= 1.5, "finish returned before the CUDA fault");
        require(taken.count() < 6.0, "the helper's wait did not end soon after the CUDA fault");
        std::puts("mailbox late CUDA fault status=ok");
    }
    // The buffers of the failed context cannot be freed.
    std::fflush(stdout);
    std::_Exit(EXIT_SUCCESS);
}

void round_deadline() {
    CudaStream cuda;
    HipStream hip;
    ExpertMailbox box(kGeometry, 1, 0, {}, ExpertImportRoute::Split48, kShortRequestWait);
    static_cast<void>(box.begin(1, 0, cuda.value, hip));
    std::this_thread::sleep_for(kShortRoundBound + std::chrono::seconds(1));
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
    HipStream hip, response;
    ExpertMailbox box(kGeometry, 1, 0, prefill_ring(kCapacity));
    HipBuffer ax(kCapacity * kActivationBytes), sc(kCapacity * kPrefillScaleBytes),
        hi(kCapacity * kPrefillPlaneBytes), hw(kCapacity * kPrefillPlaneBytes),
        out(std::size_t{kPrefillEntries} * kCapacity * kPrefillResultBytes),
        counts(kPrefillEntries * sizeof(std::uint32_t));
    std::array<HipEvent, kPrefillEntries> computed, exported;
    hip_zero(ax.data(), ax.size(), hip);
    hip_zero(out.data(), out.size(), hip);
    hip.synchronize();
    std::array<void*, kRequests> input{}, result{}, ids{}, weights{};
    std::array<std::uint32_t, kRequests> width{};
    const auto row_words   = kActivationBytes / 4;
    const auto plane_words = kPrefillPlaneBytes / 4;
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
        cuda_check(cudaMalloc(&result[k], width[k] * kPrefillResultBytes));
        cuda_check(cudaMemset(result[k], 0xcd, width[k] * kPrefillResultBytes));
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
        return ExpertPrefillShape{.request = k,
                                  .layer   = 40 + k,
                                  .tokens  = width[k],
                                  .form    = expert_prefill_a16(kGeometry)};
    };
    static_cast<void>(box.begin_prefill(kRequests, kPrefillEntries, cuda.value, hip, response));
    if (inject_failure) { mailbox_test_fail(box.hip_view(ExpertDecodeRing::Primary), hip); }
    for (std::uint32_t k = 0; k < kRequests; ++k) {
        expert_mailbox_cuda_prefill_publish(box.cuda_prefill_view(), shape(k), input[k], nullptr,
                                            ids[k], weights[k], cuda.value);
        const auto slot     = k % kPrefillEntries;
        auto* const count   = static_cast<std::uint32_t*>(counts.data()) + slot;
        auto* const partial = static_cast<std::byte*>(out.data()) +
                              std::size_t{slot} * kCapacity * kPrefillResultBytes;
        if (k >= kPrefillEntries) { exported[slot].wait(hip); }
        expert_mailbox_hip_prefill_import(box.hip_prefill_view(), shape(k), ax.data(), sc.data(),
                                          hi.data(), hw.data(), count, hip);
        mailbox_test_prefill_echo(ax.data(), partial, count, 0xa5a50000U + k, hip);
        computed[slot].record(hip);
        computed[slot].wait(response);
        expert_mailbox_hip_prefill_export(box.hip_prefill_view(), shape(k), partial, count,
                                          response);
        exported[slot].record(response);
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
            static_cast<void>(box.begin_prefill(1, kPrefillEntries, cuda.value, hip, response));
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

// Two independent DMA rings share one CUDA queue, as two helpers' would. Wrap each ring
// with distinguishable layer/role payloads, then restart only Cold at request zero. One
// packet omits its second column; its result DMA must leave that destination untouched.
void sparse_prefill_spans(const HipDevice* second) {
    constexpr std::uint32_t kColumns  = 2;
    constexpr std::uint32_t kRequests = 5;
    constexpr auto kBytes             = kColumns * kPrefillResultBytes;

    struct Bank {
        HipStream hip, response;
        ExpertMailbox box{kGeometry, 1, 0, prefill_ring(kColumns)};
        HipBuffer x{kColumns * kActivationBytes}, scales{kColumns * kPrefillScaleBytes},
            ids{kColumns * kPrefillPlaneBytes}, weights{kColumns * kPrefillPlaneBytes},
            reply{kPrefillEntries * kBytes}, counts{kPrefillEntries * sizeof(std::uint32_t)};
        std::array<HipEvent, kPrefillEntries> computed, exported;
        CudaBuffer result{kRequests * kBytes};
    };

    CudaStream cuda;
    Bank first;
    if (second != nullptr) { second->bind(); }
    Bank other;
    std::array banks{&first, &other};
    CudaBuffer x(kColumns * kActivationBytes), ids(kColumns * kPrefillPlaneBytes),
        weights(kColumns * kPrefillPlaneBytes);
    cuda_check(cudaMemsetAsync(x.data, 0, kColumns * kActivationBytes, cuda.value));
    cuda_check(cudaMemsetAsync(ids.data, 0, kColumns * kPrefillPlaneBytes, cuda.value));
    cuda_check(cudaMemsetAsync(weights.data, 0, kColumns * kPrefillPlaneBytes, cuda.value));
    for (const bool decoder : {false, true}) {
        const std::size_t first_bank = decoder ? 1 : 0;
        const auto first_layer       = decoder ? 20U : 0U;
        for (auto* bank : std::span(banks).subspan(first_bank)) {
            cuda_check(cudaMemsetAsync(bank->result.data, 0xcd, kRequests * kBytes, cuda.value));
            static_cast<void>(bank->box.begin_prefill(kRequests, kPrefillEntries, cuda.value,
                                                      bank->hip, bank->response));
        }
        for (std::uint32_t request = 0; request < kRequests; ++request) {
            for (std::size_t role = first_bank; role < banks.size(); ++role) {
                auto& b            = *banks[role];
                const auto slot    = request % kPrefillEntries;
                const auto layer   = first_layer + request;
                const auto columns = role == 1 && request == 3 ? 1U : kColumns;
                const auto tag     = 0x3f803f80U + (static_cast<std::uint32_t>(role) << 16) + layer;
                const ExpertPrefillShape shape{.request = request,
                                               .layer   = layer,
                                               .tokens  = columns,
                                               .form    = expert_prefill_a16(kGeometry)};
                auto* count   = static_cast<std::uint32_t*>(b.counts.data()) + slot;
                auto* partial = static_cast<std::byte*>(b.reply.data()) + slot * kBytes;
                expert_mailbox_cuda_prefill_publish(b.box.cuda_prefill_view(), shape, x.data,
                                                    nullptr, ids.data, weights.data, cuda.value);
                if (request >= kPrefillEntries) { b.exported[slot].wait(b.hip); }
                expert_mailbox_hip_prefill_import(b.box.hip_prefill_view(), shape, b.x.data(),
                                                  b.scales.data(), b.ids.data(), b.weights.data(),
                                                  count, b.hip);
                mailbox_test_prefill_echo(b.x.data(), partial, count, tag, b.hip);
                b.computed[slot].record(b.hip);
                b.computed[slot].wait(b.response);
                expert_mailbox_hip_prefill_export(b.box.hip_prefill_view(), shape, partial, count,
                                                  b.response);
                b.exported[slot].record(b.response);
                expert_mailbox_cuda_prefill_acquire(
                    b.box.cuda_prefill_view(), shape,
                    static_cast<std::byte*>(b.result.data) + request * kBytes, cuda.value);
            }
        }
        for (auto* bank : std::span(banks).subspan(first_bank)) {
            require(bank->box.join_helper_streams(), "sparse prefill HIP join failed");
        }
        for (std::size_t role = first_bank; role < banks.size(); ++role) {
            auto& bank = *banks[role];
            bank.box.finish();
            std::array<std::uint32_t, kRequests * kBytes / 4> got{};
            cuda_check(
                cudaMemcpy(got.data(), bank.result.data, sizeof(got), cudaMemcpyDeviceToHost));
            for (std::uint32_t request = 0; request < kRequests; ++request) {
                const auto tag =
                    0x3f803f80U + (static_cast<std::uint32_t>(role) << 16) + first_layer + request;
                for (std::size_t i = 0; i < kBytes / 4; ++i) {
                    const bool omitted = role == 1 && request == 3 && i >= kBytes / 8;
                    require(got[request * kBytes / 4 + i] == (omitted ? 0xcdcdcdcdU : tag),
                            "sparse prefill reused a stale or aliased DMA payload");
                }
            }
        }
    }
}

// An acquire whose response never comes ends with the host's abort, not at its own deadline.
void prefill_blocked_acquire() {
    CudaStream cuda;
    const HipStream import, response;
    ExpertMailbox box(kIqGeometry, 1, 0, prefill_ring(2));
    constexpr ExpertPrefillShape shape{
        .request = 0, .layer = 20, .tokens = 2, .form = kIqGeometry.prefill_a8};
    const CudaBuffer result(std::size_t{shape.tokens} * kIqGeometry.result_bytes);
    const auto start = std::chrono::steady_clock::now();
    static_cast<void>(box.begin_prefill(1, kPrefillEntries, cuda.value, import, response));
    expert_mailbox_cuda_prefill_acquire(box.cuda_prefill_view(), shape, result.data, cuda.value);
    require(cudaStreamQuery(cuda.value) == cudaErrorNotReady,
            "the acquire settled despite having no response");
    box.abort(ExpertHostAbort::Runtime);
    box.cancel_and_drain();
    require(std::chrono::steady_clock::now() - start < std::chrono::seconds(15),
            "the blocked acquire settled by its deadline rather than the host abort");
    cuda_check(cudaStreamQuery(cuda.value));
    const auto failure = box.failure();
    require(box.drained() && box.poisoned() && import.ready() && response.ready() &&
                failure.code == ExpertWireError::Runtime && failure.side == ExpertWireSide::Host,
            "the host abort did not settle and poison the prefill round");
    std::puts("mailbox blocked prefill acquire: host abort settled it");
}

// Submit only three of six packets, reusing the first slot with the real grouped helper path.
// Hold the third export until cancellation, but let its import and compute finish normally.
void prefill_cancel_mid_round() {
    using namespace targets::qwen3_8_flash_next;
    constexpr std::uint32_t kCapacity = 64, kSubmitted = 3, kLast = kSubmitted - 1;
    constexpr auto kResultBytes = kCapacity * kPrefillResultBytes;
    CudaStream cuda;
    HipStream hip, response;
    HipBuffer table(ops::kMoeHelperExperts * sizeof(std::uint64_t)),
        scales(3 * ops::kMoeHelperExperts * sizeof(float));
    CudaBuffer x(kCapacity * kActivationBytes), ids(kCapacity * kPrefillPlaneBytes),
        weights(kCapacity * kPrefillPlaneBytes), result(kResultBytes),
        unseen_cancel(sizeof(ExpertWireCancellation));
    ExpertMailbox box(kGeometry, 1, 0, prefill_ring(kCapacity));
    const auto cuda_view = box.cuda_prefill_view();
    const auto hip_view  = box.hip_prefill_view();
    // The third acquire models a primary that cannot see the host cancel line yet. It still
    // acquires the real response ticket and uses the real CUDA failure line.
    auto stale_cancel_view         = cuda_view;
    stale_cancel_view.cancellation = static_cast<ExpertWireCancellation*>(unseen_cancel.data);
    cuda_check(cudaMemset(unseen_cancel.data, 0, sizeof(ExpertWireCancellation)));
    cuda_check(cudaMemset(x.data, 0, kCapacity * kActivationBytes));
    cuda_check(cudaMemset(ids.data, 0xff, kCapacity * kPrefillPlaneBytes));
    cuda_check(cudaMemset(weights.data, 0, kCapacity * kPrefillPlaneBytes));
    cuda_check(cudaDeviceSynchronize());
    hip_zero(table.data(), table.size(), hip);
    hip_zero(scales.data(), scales.size(), hip);
    std::array<ExpertHelperBank, kLayers> banks;
    banks.fill({.records       = static_cast<const std::uint64_t*>(table.data()),
                .matrix_scales = static_cast<const float*>(scales.data())});
    ExpertHelperExecution execution(box.hip_view(ExpertDecodeRing::Primary), std::nullopt, hip_view,
                                    banks, 1, 1, HelperPipeline::Disabled, hip, response);
    const auto shape = [](std::uint32_t k) {
        return ExpertPrefillShape{
            .request = k, .layer = k, .tokens = kCapacity, .form = expert_prefill_a16(kGeometry)};
    };
    const auto submit = [&](std::uint32_t k) {
        expert_mailbox_cuda_prefill_publish(cuda_view, shape(k), x.data, nullptr, ids.data,
                                            weights.data, cuda.value);
        execution.launch_prefill(shape(k));
    };
    const auto collect = [&](ExpertPrefillView view, std::uint32_t k) {
        expert_mailbox_cuda_prefill_acquire(view, shape(k), result.data, cuda.value);
    };
    // First inspect the cancellation cause, then exercise the active drain path directly.
    for (const bool inspect_cause : {true, false}) {
        const auto cancelled_round =
            box.begin_prefill(6, kPrefillEntries, cuda.value, hip, response);
        try {
            submit(0);
            submit(1);
            collect(cuda_view, 0);
            mailbox_test_wait_for_cancel(hip_view, response);
            submit(kLast);
            collect(cuda_view, 1);
            // Retire the first lap before cancelling, so only the third acquire can latch it.
            cuda_check(cudaStreamSynchronize(cuda.value));
            collect(stale_cancel_view, kLast);
            hip.synchronize();
            require(!response.ready(), "prefill cancellation missed pending export");
            if (inspect_cause) {
                box.cancel();
                bool cancelled = false;
                try {
                    box.finish();
                } catch (const HipError&) {
                    const auto error = box.failure();
                    cancelled        = error.code == ExpertWireError::Cancelled &&
                                       error.side == ExpertWireSide::Cuda && error.layer == kLast;
                }
                require(cancelled, "CUDA did not classify the acquired prefill cancel status");
            }
            // No seal: only the streams can establish quiescence after partial submission.
            box.cancel_and_drain();
            require(box.drained() && box.failure().code == ExpertWireError::None && hip.ready() &&
                        response.ready(),
                    "partial prefill cancellation did not drain and recover");
            execution.retire_joined_round();

            cuda_check(cudaMemsetAsync(result.data, 0xff, kResultBytes, cuda.value));
            const auto fresh = box.begin_prefill(1, kPrefillEntries, cuda.value, hip, response);
            require(fresh != cancelled_round, "recovery reused the cancelled prefill sequence");
            submit(0);
            collect(cuda_view, 0);
            execution.seal_prefill_round();
            box.finish();
            execution.join();
        } catch (...) {
            box.cancel_and_drain();
            throw;
        }
        std::vector<std::uint16_t> host_result(kResultBytes / sizeof(std::uint16_t));
        cuda_check(
            cudaMemcpy(host_result.data(), result.data, kResultBytes, cudaMemcpyDeviceToHost));
        require(std::ranges::all_of(host_result, [](std::uint16_t value) { return value == 0; }),
                "fresh prefill after cancelling did not return exact zero rows");
    }
    std::puts("mailbox prefill cancel-after-3, partial drain and fresh round=ok");
}

// One shape per request of a fault test round: full 64-token A16 packets, layer k.
ExpertPrefillShape fault_shape(std::uint32_t k) {
    return ExpertPrefillShape{
        .request = k, .layer = k, .tokens = 64, .form = expert_prefill_a16(kGeometry)};
}

// Six requests queued in the production order (publish k, collect k - 1) against a helper that
// never answers, as when a faulted HIP stream runs none of its queued exports. The first acquire
// must latch its own Deadline after one kExpertPrefillWaitNs and every later acquire must stop on
// that fatal record, so the round joins after one wait deadline, not one per queued request.
void prefill_stalled_helper() {
    constexpr std::uint32_t kRequests = 6, kCapacity = 64;
    CudaStream cuda;
    HipStream hip, response;
    ExpertMailbox box(kGeometry, 1, 0, prefill_ring(kCapacity));
    CudaBuffer x(kCapacity * kActivationBytes), ids(kCapacity * kPrefillPlaneBytes),
        weights(kCapacity * kPrefillPlaneBytes), result(kCapacity * kPrefillResultBytes);
    cuda_check(cudaMemset(x.data, 0, kCapacity * kActivationBytes));
    cuda_check(cudaMemset(ids.data, 0xff, kCapacity * kPrefillPlaneBytes));
    cuda_check(cudaMemset(weights.data, 0, kCapacity * kPrefillPlaneBytes));
    cuda_check(cudaDeviceSynchronize());
    const auto start = std::chrono::steady_clock::now();
    static_cast<void>(box.begin_prefill(kRequests, kPrefillEntries, cuda.value, hip, response));
    for (std::uint32_t k = 0; k <= kRequests; ++k) {
        if (k < kRequests) {
            expert_mailbox_cuda_prefill_publish(box.cuda_prefill_view(), fault_shape(k), x.data,
                                                nullptr, ids.data, weights.data, cuda.value);
        }
        if (k > 0) {
            expert_mailbox_cuda_prefill_acquire(box.cuda_prefill_view(), fault_shape(k - 1),
                                                result.data, cuda.value);
        }
    }
    bool failed = false;
    try {
        box.finish();
    } catch (const HipError&) { failed = true; }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto error = box.failure();
    require(failed && error.code == ExpertWireError::Deadline &&
                error.side == ExpertWireSide::Cuda && error.layer == 0,
            "stalled prefill helper did not latch the first acquire's Deadline");
    require(box.drained() && hip.ready() && response.ready(),
            "stalled prefill round did not join both runtimes");
    constexpr double kWaitSeconds = static_cast<double>(kExpertPrefillWaitNs) * 1e-9;
    require(seconds >= kWaitSeconds && seconds < kWaitSeconds + 10.0,
            "queued prefill acquires did not stop on the first acquire's fatal record");
    bool refused = false;
    try {
        static_cast<void>(box.begin_prefill(1, kPrefillEntries, cuda.value, hip, response));
    } catch (const HipError&) { refused = true; }
    require(refused, "a stalled prefill round left the mailbox reusable");
    std::printf("mailbox prefill stalled helper requests=%u seconds=%.2f ok\n", kRequests, seconds);
}

// Six helper requests queued in the production order (import, then export on the response
// stream, entry reuse behind the export events) against a primary that never publishes, as when
// the CUDA side stalls before its first request. The first import must latch its own HIP Deadline
// after one kExpertPrefillWaitNs and every later import must stop on that fatal record, so the
// round joins after one wait deadline, not one per queued request.
void prefill_stalled_primary() {
    constexpr std::uint32_t kRequests = 6, kCapacity = 64;
    CudaStream cuda;
    HipStream hip, response;
    ExpertMailbox box(kGeometry, 1, 0, prefill_ring(kCapacity));
    HipBuffer ax(kCapacity * kActivationBytes), sc(kCapacity * kPrefillScaleBytes),
        hi(kCapacity * kPrefillPlaneBytes), hw(kCapacity * kPrefillPlaneBytes),
        out(std::size_t{kPrefillEntries} * kCapacity * kPrefillResultBytes),
        counts(kPrefillEntries * sizeof(std::uint32_t));
    std::array<HipEvent, kPrefillEntries> computed, exported;
    hip_zero(out.data(), out.size(), hip);
    hip.synchronize();
    const auto start = std::chrono::steady_clock::now();
    static_cast<void>(box.begin_prefill(kRequests, kPrefillEntries, cuda.value, hip, response));
    for (std::uint32_t k = 0; k < kRequests; ++k) {
        const auto slot     = k % kPrefillEntries;
        auto* const count   = static_cast<std::uint32_t*>(counts.data()) + slot;
        auto* const partial = static_cast<std::byte*>(out.data()) +
                              std::size_t{slot} * kCapacity * kPrefillResultBytes;
        if (k >= kPrefillEntries) { exported[slot].wait(hip); }
        expert_mailbox_hip_prefill_import(box.hip_prefill_view(), fault_shape(k), ax.data(),
                                          sc.data(), hi.data(), hw.data(), count, hip);
        computed[slot].record(hip);
        computed[slot].wait(response);
        expert_mailbox_hip_prefill_export(box.hip_prefill_view(), fault_shape(k), partial, count,
                                          response);
        exported[slot].record(response);
    }
    bool failed = false;
    try {
        box.finish();
    } catch (const HipError&) { failed = true; }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto error = box.failure();
    require(failed && error.code == ExpertWireError::Deadline &&
                error.side == ExpertWireSide::Hip && error.layer == 0,
            "stalled prefill primary did not latch the first import's Deadline");
    require(box.drained() && hip.ready() && response.ready(),
            "stalled prefill round did not join both runtimes");
    constexpr double kWaitSeconds = static_cast<double>(kExpertPrefillWaitNs) * 1e-9;
    require(seconds >= kWaitSeconds && seconds < kWaitSeconds + 10.0,
            "queued prefill imports did not stop on the first import's fatal record");
    bool refused = false;
    try {
        static_cast<void>(box.begin_prefill(1, kPrefillEntries, cuda.value, hip, response));
    } catch (const HipError&) { refused = true; }
    require(refused, "a stalled prefill round left the mailbox reusable");
    std::printf("mailbox prefill stalled primary requests=%u seconds=%.2f ok\n", kRequests,
                seconds);
}

// Six helper requests queued (import, then export on the response stream, entry reuse behind the
// export events) while the primary's context faults before it publishes any. finish() sees the
// sticky CUDA error before the HIP join and aborts the round, so every queued import stops at
// once instead of the first one running out its kExpertPrefillWaitNs deadline. Context poisoning
// needs its own process; the CUDA stream is retained as in asynchronous_error().
void prefill_cuda_fault(PublishStream publish_stream) {
    constexpr std::uint32_t kRequests = 6, kCapacity = 64;
    cudaStream_t cuda = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&cuda, cudaStreamNonBlocking));
    // The stream that faults. The acquires' stream stays idle when it is another one.
    cudaStream_t faulted = cuda;
    if (publish_stream == PublishStream::Own) {
        cuda_check(cudaStreamCreateWithFlags(&faulted, cudaStreamNonBlocking));
    }
    HipStream hip, response;
    double seconds = 0;
    {
        ExpertMailbox box(kGeometry, 1, 0, prefill_ring(kCapacity));
        HipBuffer ax(kCapacity * kActivationBytes), sc(kCapacity * kPrefillScaleBytes),
            hi(kCapacity * kPrefillPlaneBytes), hw(kCapacity * kPrefillPlaneBytes),
            out(std::size_t{kPrefillEntries} * kCapacity * kPrefillResultBytes),
            counts(kPrefillEntries * sizeof(std::uint32_t));
        std::array<HipEvent, kPrefillEntries> computed, exported;
        hip_zero(out.data(), out.size(), hip);
        hip.synchronize();
        static_cast<void>(
            box.begin_prefill(kRequests, kPrefillEntries, cuda, hip, response, faulted));
        for (std::uint32_t k = 0; k < kRequests; ++k) {
            const auto slot     = k % kPrefillEntries;
            auto* const count   = static_cast<std::uint32_t*>(counts.data()) + slot;
            auto* const partial = static_cast<std::byte*>(out.data()) +
                                  std::size_t{slot} * kCapacity * kPrefillResultBytes;
            if (k >= kPrefillEntries) { exported[slot].wait(hip); }
            expert_mailbox_hip_prefill_import(box.hip_prefill_view(), fault_shape(k), ax.data(),
                                              sc.data(), hi.data(), hw.data(), count, hip);
            computed[slot].record(hip);
            computed[slot].wait(response);
            expert_mailbox_hip_prefill_export(box.hip_prefill_view(), fault_shape(k), partial,
                                              count, response);
            exported[slot].record(response);
        }
        const auto launch = mailbox_test_cuda_error(faulted);
        require(launch == cudaSuccess || launch == cudaErrorIllegalAddress,
                "unexpected fault-injection launch status");
        // The fault is sticky before finish queries the stream.
        require(cudaStreamSynchronize(faulted) != cudaSuccess,
                "CUDA fault injection did not fault");
        const auto start = std::chrono::steady_clock::now();
        bool typed       = false;
        try {
            box.finish();
        } catch (const HipError&) { typed = true; }
        seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        require(typed && box.failure().code == ExpertWireError::Runtime &&
                    box.failure().side == ExpertWireSide::Host && !box.drained(),
                "CUDA fault during a prefill round did not become a Host Runtime failure");
        require(hip.ready() && response.ready(), "aborted prefill round left HIP work pending");
        require(seconds < 5.0, "queued helper imports did not stop on the host abort");
    }
    std::printf("mailbox prefill CUDA fault requests=%u seconds=%.2f ok\n", kRequests, seconds);
}

// Two helpers' mailboxes in one 5090 round, on one CUDA stream. The
// 5090 publishes layer 0 to mailbox A, whose helper never launched (a failed launch), and waits
// for its response; mailbox B's whole round is queued behind that wait. The host abort of A
// (ExpertHostAbort::Runtime) ends the wait at once, far inside its 20 s response wait, so B's round
// completes exactly; A's finish reports the stated cause on the Host side with both runtimes
// joined, A stays poisoned and refuses the next round, and B, aborted only at idle (a no-op),
// runs another round.
void host_abort() {
    CudaStream cuda;
    HipStream hip_a, hip_b;
    Panels a, b;
    a.initialize(hip_a);
    b.initialize(hip_b);
    ExpertMailbox box_a(kGeometry, kTokens, 0, {}), box_b(kGeometry, kTokens, 0, {});
    constexpr std::uint32_t t = 4;
    a.input(t, 0x0a0b0c0dU);
    b.input(t, 0x1a1b1c1dU);
    static_cast<void>(box_a.begin(t, 0, cuda.value, hip_a));
    static_cast<void>(box_b.begin(t, 0, cuda.value, hip_b));
    for (std::uint32_t l = 0; l < kLayers; ++l) { b.helper(box_b, l, t, hip_b); }
    a.primary(box_a, 0, t, cuda.value);
    for (std::uint32_t l = 0; l < kLayers; ++l) { b.primary(box_b, l, t, cuda.value); }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    require(cudaStreamQuery(cuda.value) == cudaErrorNotReady,
            "the 5090 did not wait for the unlaunched helper's response");
    const auto start = std::chrono::steady_clock::now();
    box_a.abort(ExpertHostAbort::Runtime);
    box_b.finish();
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    b.output(t, 0x1a1b1c1dU, hip_b, kLayers);
    bool typed = false;
    try {
        box_a.finish();
    } catch (const HipError&) {
        typed = box_a.failure().code == ExpertWireError::Runtime &&
                box_a.failure().side == ExpertWireSide::Host;
    }
    require(typed && box_a.drained() && box_a.poisoned(),
            "an aborted round did not report its stated cause or was licensed");
    require(seconds < 2.0, "the 5090's wait did not end on the host abort");
    bool refused = false;
    try {
        static_cast<void>(box_a.begin(t, 0, cuda.value, hip_a));
    } catch (const HipError&) { refused = true; }
    require(refused, "an aborted mailbox began another round");
    box_b.abort(ExpertHostAbort::OtherHelper);
    require(!box_b.poisoned(), "a host abort at idle poisoned the mailbox");
    b.input(t, 0x2a2b2c2dU);
    static_cast<void>(box_b.begin(t, 0, cuda.value, hip_b));
    for (std::uint32_t l = 0; l < kLayers; ++l) { b.helper(box_b, l, t, hip_b); }
    for (std::uint32_t l = 0; l < kLayers; ++l) { b.primary(box_b, l, t, cuda.value); }
    box_b.finish();
    b.output(t, 0x2a2b2c2dU, hip_b, kLayers);
    std::printf("mailbox host abort beside a second mailbox seconds=%.3f ok\n", seconds);
}

// One geometry end to end: decode rounds over its layers, then a prefill round in its own form.
// Every layer's request carries its own activation, scale, id and weight rows, with partial, full
// and empty compact counts; the HIP side records what each import staged (every plane, copied out
// in stream order before the next layer's import reuses the staging) and answers with its own rows
// through expert_mailbox_hip_store_partial. The CUDA acquire must land exactly those rows and leave
// every row past the compact count untouched; the prefill request's planes and response must arrive
// exactly. With PublishStream::Own a second CUDA stream publishes, so publishes and acquires
// overlap.

void geometry_rounds(const char* name, const ExpertMailboxGeometry& g,
                     ExpertImportRoute import_route, PublishStream publish_stream) {
    const std::uint32_t layers         = g.layers;
    const std::size_t activation_bytes = g.activation_bytes;
    const std::size_t scale_bytes      = g.scale_bytes;
    const std::size_t route_bytes      = expert_route_plane_bytes(g);
    const std::size_t result_bytes     = g.result_bytes;
    // A geometry without scales still gets a valid scale buffer.
    const auto scale_buffer = [&](std::size_t count) {
        return std::max<std::size_t>(count * scale_bytes, 16);
    };
    const CudaStream own;
    cudaStream_t const publisher = publish_stream == PublishStream::Own ? own.value : nullptr;
    CudaStream cuda;
    HipStream hip, response;
    constexpr std::uint32_t kPrefill = 64;
    ExpertMailbox box(g, kTokens, 0, prefill_ring(kPrefill), import_route);
    qualify_expert_mailbox(box, cuda.value, hip);
    const std::size_t rows = std::size_t{layers} * kTokens;
    // Plane p of row r (layer-major rows of kTokens) holds words pattern(p, r, i).
    const auto pattern = [](std::uint32_t plane, std::size_t row, std::size_t word,
                            std::uint32_t seed) {
        return static_cast<std::uint32_t>(seed ^ (plane << 28U) ^ (row << 11U) ^ word);
    };
    const std::array<std::size_t, 5> row_bytes = {activation_bytes, scale_bytes, route_bytes,
                                                  route_bytes, result_bytes};
    const auto fill = [&](std::uint32_t plane, std::size_t count, std::uint32_t seed) {
        std::vector<std::uint32_t> words(count * row_bytes[plane] / 4);
        const std::size_t per_row = row_bytes[plane] / 4;
        for (std::size_t i = 0; i < words.size(); ++i) {
            words[i] = pattern(plane, i / per_row, i % per_row, seed);
        }
        return words;
    };
    CudaBuffer x(rows * activation_bytes), sc(scale_buffer(rows)), ids(rows * route_bytes),
        weights(rows * route_bytes), out(rows * result_bytes), count(4);
    HipBuffer hx(kTokens * activation_bytes), hs(scale_buffer(kTokens)), hi(kTokens * route_bytes),
        hw(kTokens * route_bytes), hn(4), publication(8), partials(rows * result_bytes);
    for (const auto t : {1U, 5U, 46U, 47U, 48U, 60U, kTokens}) {
        for (const std::uint32_t n : {t, t - 1, 0U}) {
            const std::uint32_t seed                = 0x5a000000U ^ (t << 8U) ^ n;
            const std::array<CudaBuffer*, 4> planes = {&x, &sc, &ids, &weights};
            for (std::uint32_t p = 0; p < planes.size(); ++p) {
                const auto words = fill(p, rows, seed);
                cuda_check(cudaMemcpy(planes[p]->data, words.data(), words.size() * 4,
                                      cudaMemcpyHostToDevice));
            }
            const auto answer = fill(4, rows, ~seed);
            hip_copy_to_device(partials.data(), answer.data(), answer.size() * 4, hip);
            hip.synchronize();
            cuda_check(cudaMemcpy(count.data, &n, 4, cudaMemcpyHostToDevice));
            cuda_check(cudaMemset(out.data, 0xcd, rows * result_bytes));
            static_cast<void>(box.begin(t, 0, cuda.value, hip, publisher));
            const auto at = [](const CudaBuffer& buffer, std::size_t offset) {
                return static_cast<std::byte*>(buffer.data) + offset;
            };
            for (std::uint32_t l = 0; l < layers; ++l) {
                const std::size_t row        = std::size_t{l} * kTokens;
                const ExpertMailboxView view = box.cuda_view(ExpertDecodeRing::Primary);
                expert_mailbox_cuda_publish(view, l, at(x, row * activation_bytes),
                                            at(sc, row * scale_bytes), at(ids, row * route_bytes),
                                            at(weights, row * route_bytes),
                                            static_cast<std::uint32_t*>(count.data), t,
                                            publisher != nullptr ? publisher : cuda.value);
                expert_mailbox_cuda_acquire(view, l, static_cast<std::uint32_t*>(count.data),
                                            at(out, row * result_bytes), cuda.value);
            }
            // What every layer's import staged, rows [0, n) of each plane.
            std::vector<std::vector<std::uint32_t>> staged(std::size_t{layers} * 4);
            const std::array<const HipBuffer*, 4> staging = {&hx, &hs, &hi, &hw};
            const ExpertMailboxView view                  = box.hip_view(ExpertDecodeRing::Primary);
            for (std::uint32_t l = 0; l < layers; ++l) {
                expert_mailbox_hip_import(view, l, hx.data(), hs.data(), hi.data(), hw.data(),
                                          static_cast<std::uint32_t*>(hn.data()),
                                          static_cast<std::uint64_t*>(publication.data()), t, hip);
                for (std::uint32_t p = 0; p < staging.size(); ++p) {
                    auto& copy = staged[std::size_t{l} * 4 + p];
                    copy.resize(n * row_bytes[p] / 4);
                    if (!copy.empty()) {
                        hip_copy_to_host(copy.data(), staging[p]->data(), copy.size() * 4, hip);
                    }
                }
                expert_mailbox_hip_store_partial(
                    view, l,
                    static_cast<const std::byte*>(partials.data()) +
                        std::size_t{l} * kTokens * result_bytes,
                    static_cast<std::uint32_t*>(hn.data()),
                    static_cast<const std::uint64_t*>(publication.data()), t, hip);
            }
            expert_mailbox_hip_round_end(view, hip);
            box.finish();
            const std::array<std::vector<std::uint32_t>, 4> sent = {
                fill(0, rows, seed), fill(1, rows, seed), fill(2, rows, seed), fill(3, rows, seed)};
            for (std::uint32_t l = 0; l < layers; ++l) {
                for (std::uint32_t p = 0; p < staging.size(); ++p) {
                    const std::size_t first = std::size_t{l} * kTokens * row_bytes[p] / 4;
                    require(std::equal(staged[std::size_t{l} * 4 + p].begin(),
                                       staged[std::size_t{l} * 4 + p].end(),
                                       sent[p].begin() + static_cast<std::ptrdiff_t>(first)),
                            "an import staged other request bytes");
                }
            }
            std::vector<std::uint32_t> landed(rows * result_bytes / 4);
            cuda_check(
                cudaMemcpy(landed.data(), out.data, landed.size() * 4, cudaMemcpyDeviceToHost));
            const std::size_t result_words = result_bytes / 4;
            for (std::size_t r = 0; r < rows; ++r) {
                const bool written = r % kTokens < n;
                for (std::size_t i = 0; i < result_words; ++i) {
                    require(landed[r * result_words + i] ==
                                (written ? answer[r * result_words + i] : 0xcdcdcdcdU),
                            "response rows mismatch or untouched tail written");
                }
            }
        }
        std::printf("mailbox %s T=%u layers=%u counts=T,T-1,0 planes=ok\n", name, t, layers);
    }

    // One prefill request in the geometry's only form: its planes in, result rows out.
    constexpr std::uint32_t kN   = 37;
    const ExpertPrefillForm form = g.prefill_a16 ? expert_prefill_a16(g) : g.prefill_a8;
    const ExpertPrefillShape shape{.request = 0, .layer = layers - 1, .tokens = kN, .form = form};
    CudaBuffer px(kN * activation_bytes), ps(scale_buffer(kN)), pi(kN * route_bytes),
        pw(kN * route_bytes), result(kN * result_bytes);
    HipBuffer ax(kPrefill * activation_bytes), as(scale_buffer(kPrefill)),
        ai(kPrefill * route_bytes), aw(kPrefill * route_bytes), reply(kN * result_bytes), pn(4);
    const std::array<CudaBuffer*, 4> sources = {&px, &ps, &pi, &pw};
    for (std::uint32_t p = 0; p < sources.size(); ++p) {
        const auto words = fill(p, kN, 0x77000000U);
        cuda_check(
            cudaMemcpy(sources[p]->data, words.data(), words.size() * 4, cudaMemcpyHostToDevice));
    }
    const auto answer = fill(4, kN, 0x99000000U);
    hip_copy_to_device(reply.data(), answer.data(), answer.size() * 4, hip);
    hip.synchronize();
    static_cast<void>(box.begin_prefill(1, kPrefillEntries, cuda.value, hip, response, publisher));
    expert_mailbox_cuda_prefill_publish(box.cuda_prefill_view(), shape, px.data, ps.data, pi.data,
                                        pw.data, publisher != nullptr ? publisher : cuda.value);
    expert_mailbox_hip_prefill_import(box.hip_prefill_view(), shape, ax.data(), as.data(),
                                      ai.data(), aw.data(), static_cast<std::uint32_t*>(pn.data()),
                                      hip);
    HipEvent imported;
    imported.record(hip);
    imported.wait(response);
    expert_mailbox_hip_prefill_export(box.hip_prefill_view(), shape, reply.data(),
                                      static_cast<std::uint32_t*>(pn.data()), response);
    expert_mailbox_cuda_prefill_acquire(box.cuda_prefill_view(), shape, result.data, cuda.value);
    box.finish();
    const std::array<const HipBuffer*, 4> imports = {&ax, &as, &ai, &aw};
    for (std::uint32_t p = 0; p < imports.size(); ++p) {
        std::vector<std::uint32_t> got(kN * row_bytes[p] / 4);
        if (got.empty()) { continue; }
        hip_copy_to_host(got.data(), imports[p]->data(), got.size() * 4, hip);
        hip.synchronize();
        require(got == fill(p, kN, 0x77000000U), "prefill request plane mismatch");
    }
    std::vector<std::uint32_t> got(answer.size());
    cuda_check(cudaMemcpy(got.data(), result.data, got.size() * 4, cudaMemcpyDeviceToHost));
    require(got == answer, "prefill response mismatch");
    // The form the geometry lacks is refused before anything is queued.
    const ExpertPrefillForm other =
        g.prefill_a16
            ? ExpertPrefillForm{.activation_bytes = g.activation_bytes / 2, .scale_bytes = 4}
            : ExpertPrefillForm{.activation_bytes = g.activation_bytes, .scale_bytes = 0};
    bool refused = false;
    try {
        expert_mailbox_cuda_prefill_publish(box.cuda_prefill_view(),
                                            {.request = 0, .layer = 0, .tokens = 1, .form = other},
                                            px.data, ps.data, pi.data, pw.data, cuda.value);
    } catch (const std::invalid_argument&) { refused = true; }
    require(refused, "a prefill form outside the geometry passed the shape check");
    std::printf("mailbox %s prefill tokens=%u planes=ok bytes=%zu\n", name, kN, box.bytes());
}

// Exercise the Mapped import's zero-count handoff with more than one copy CTA, at each packet width
// of `widths`. A failed import must leave every payload plane untouched.
void mapped_failures(const char* name, const ExpertMailboxGeometry& geometry,
                     std::span<const std::uint32_t> widths) {
    enum class Trigger { Deadline, Cancel, HostAbort, FailedWord, InvalidPacket, StalledHelper };
    using enum Trigger;
    using enum ExpertWireSide;
    using Error = ExpertWireError;

    struct Case {
        Trigger trigger;
        const char* name;
        ExpertWireError error;
        ExpertWireSide side;
    };

    constexpr std::array cases = {Case{Deadline, "deadline", Error::Deadline, Hip},
                                  Case{Cancel, "cancel", Error::Cancelled, Hip},
                                  Case{HostAbort, "host-abort", Error::Runtime, Host},
                                  Case{FailedWord, "Failed-word", Error::Protocol, Hip},
                                  Case{InvalidPacket, "invalid-packet", Error::Protocol, Hip},
                                  Case{StalledHelper, "stalled-helper", Error::Deadline, Cuda}};
    constexpr auto ring        = ExpertDecodeRing::Primary;
    constexpr std::uint32_t n  = 9;
    for (const auto t : widths) {
        CudaStream cuda;
        const CudaStream publisher;
        HipStream hip;
        const auto plane_bytes = std::size_t{t} * expert_route_plane_bytes(geometry);
        std::array imported{HipBuffer(std::size_t{t} * geometry.activation_bytes),
                            HipBuffer(std::size_t{t} * geometry.scale_bytes),
                            HipBuffer(plane_bytes), HipBuffer(plane_bytes)};
        HipBuffer count(sizeof(std::uint32_t)), publication(sizeof(std::uint64_t));
        CudaBuffer received_count(sizeof(n)), out(std::size_t{t} * geometry.result_bytes);
        cuda_check(cudaMemcpy(received_count.data, &n, sizeof(n), cudaMemcpyHostToDevice));
        // The packet of the invalid-packet case: a compact count one above its width.
        const std::uint32_t excess = t + 1;
        const CudaBuffer x(std::size_t{t} * geometry.activation_bytes),
            scales(std::max<std::size_t>(std::size_t{t} * geometry.scale_bytes, 16)),
            ids(plane_bytes), weights(plane_bytes), excess_count(sizeof(excess));
        cuda_check(cudaMemcpy(excess_count.data, &excess, sizeof(excess), cudaMemcpyHostToDevice));
        const auto out_bytes = std::size_t{t} * geometry.result_bytes;
        for (const auto& test : cases) {
            ExpertMailbox box(geometry, t, 0, {}, ExpertImportRoute::Mapped, kShortRequestWait);
            const auto& slot = box.host_view(ring).slots[0];
            const std::array sources{slot.activations,
                                     expert_slot_scales(geometry, slot.activations, t), slot.ids,
                                     slot.weights};
            for (std::size_t i = 0; i < imported.size(); ++i) {
                std::fill_n(static_cast<std::byte*>(sources[i]), imported[i].size(),
                            std::byte{0x5a});
                if (imported[i].size() != 0) {
                    hip_zero(imported[i].data(), imported[i].size(), hip);
                }
            }
            hip_copy_to_device(count.data(), &n, sizeof(n), hip);
            hip.synchronize();
            cuda_check(cudaMemsetAsync(out.data, 0xcd, out_bytes, cuda.value));
            const auto start    = std::chrono::steady_clock::now();
            const auto sequence = box.begin(t, 0, cuda.value, hip, publisher.value);
            const auto failed   = expert_decode_word(sequence, 0, ExpertDecodeStatus::Failed, 0, 0);
            const auto acquire  = [&] {
                expert_mailbox_cuda_acquire(box.cuda_view(ring), 0,
                                            static_cast<std::uint32_t*>(received_count.data),
                                            out.data, cuda.value);
            };
            if (test.trigger == StalledHelper) {
                // Hold the helper submission until CUDA's acquire has run out of time. A valid
                // request is waiting when HIP starts; the CUDA deadline must prevent its import.
                std::atomic_ref(slot.request->word)
                    .store(expert_decode_word(sequence, 0, ExpertDecodeStatus::Work, t, n),
                           std::memory_order_release);
                acquire();
                cuda_check(cudaStreamSynchronize(cuda.value));
            }
            const auto view = box.hip_view(ring);
            expert_mailbox_hip_import(view, 0, imported[0].data(), imported[1].data(),
                                      imported[2].data(), imported[3].data(),
                                      static_cast<std::uint32_t*>(count.data()),
                                      static_cast<std::uint64_t*>(publication.data()), t, hip);
            expert_mailbox_hip_publish(
                view, 0, static_cast<const std::uint64_t*>(publication.data()), t, hip);
            if (test.trigger != Deadline && test.trigger != StalledHelper) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                require(!hip.ready(), "Mapped import did not wait for the request");
                if (test.trigger == Cancel) {
                    box.cancel();
                } else if (test.trigger == HostAbort) {
                    box.abort(ExpertHostAbort::Runtime);
                } else if (test.trigger == InvalidPacket) {
                    expert_mailbox_cuda_publish(
                        box.cuda_view(ring), 0, x.data, scales.data, ids.data, weights.data,
                        static_cast<std::uint32_t*>(excess_count.data), t, publisher.value);
                } else {
                    std::atomic_ref(slot.request->word).store(failed, std::memory_order_release);
                }
            }
            if (test.trigger != StalledHelper) {
                hip.synchronize(); // Do not introduce a competing CUDA deadline or cause.
                acquire();
            }
            bool threw = false;
            try {
                box.finish();
            } catch (const HipError&) { threw = true; }
            const auto elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            const auto failure = box.failure();
            require(threw && box.drained() && failure.code == test.error &&
                        failure.side == test.side && failure.sequence == sequence,
                    "Mapped import lost its failure cause or failed to drain");
            const bool timed_out = test.error == Error::Deadline;
            require(!timed_out ||
                        elapsed >=
                            (test.trigger == StalledHelper ? kResponseWaitSeconds - 0.1 : 1.9),
                    "a Mapped wait expired before its bound");
            const double bound = test.trigger == StalledHelper ? kResponseWaitSeconds + 3.0 : 8.0;
            require(elapsed < (timed_out ? bound : 2.0),
                    "Mapped import did not drain within its bounded wait");
            require(std::atomic_ref(slot.response->word).load(std::memory_order_acquire) == failed,
                    "Mapped import did not publish the matching Failed response");
            std::uint32_t got_count = n;
            hip_copy_to_host(&got_count, count.data(), sizeof(got_count), hip);
            hip.synchronize();
            require(got_count == 0, "failed Mapped import left live helper work");
            for (const auto& plane : imported) {
                if (plane.size() == 0) { continue; }
                std::vector<std::byte> got(plane.size());
                hip_copy_to_host(got.data(), plane.data(), got.size(), hip);
                hip.synchronize();
                require(std::ranges::all_of(got, [](std::byte b) { return b == std::byte{0}; }),
                        "failed Mapped import wrote to a helper payload plane");
            }
            std::vector<std::byte> got(out_bytes);
            cuda_check(cudaMemcpy(got.data(), out.data, got.size(), cudaMemcpyDeviceToHost));
            require(std::ranges::all_of(got, [](std::byte b) { return b == std::byte{0xcd}; }),
                    "failed Mapped acquire overwrote the result");
            if (test.trigger == Cancel) { box.cancel_and_drain(); }
            bool refused = false;
            try {
                static_cast<void>(box.begin(t, 0, cuda.value, hip, publisher.value));
                box.cancel_and_drain();
            } catch (const HipError&) { refused = true; }
            require(refused == (test.trigger != Cancel), "Mapped mailbox reuse contract");
            std::printf("mailbox %s Mapped %s T=%u seconds=%.3f status=ok\n", name, test.name, t,
                        elapsed);
        }
    }
}

// Nano's prefill schedule over a four-entry ring. A layer's block publishes every sub-chunk on the
// link stream, then acquires every response on the main stream; the next block's publishes wait for
// the last of those acquires, whose entry they reuse. The helper computes strictly in request order
// into two result buffers of its own and exports on its response stream.
class NanoPrefill {
public:
    static constexpr std::uint32_t kSubChunks = 4, kBlocks = 3, kCapacity = 64;
    static constexpr std::uint32_t kRequests = kSubChunks * kBlocks;

    NanoPrefill() {
        for (std::uint32_t k = 0; k < kRequests; ++k) {
            for (std::size_t p = 0; p < 3; ++p) {
                const auto words = plane(k, p);
                cuda_check(cudaMemcpy(at(*planes_[p], k * kCapacity * kRowBytes[p]), words.data(),
                                      words.size() * 4, cudaMemcpyHostToDevice));
            }
        }
        hip_zero(results_.data(), results_.size(), import_);
        import_.synchronize();
    }

    ~NanoPrefill() {
        for (const auto event : joined_) { static_cast<void>(cudaEventDestroy(event)); }
    }

    NanoPrefill(const NanoPrefill&)            = delete;
    NanoPrefill& operator=(const NanoPrefill&) = delete;

    // Three whole blocks of `sub_chunks` requests, each answered exactly. With `late` the helper
    // starts every block's first request 20 ms after it was queued.
    void round(std::uint32_t sub_chunks, bool late) {
        cuda_check(cudaMemset(out_.data, 0xcd, kRequests * kCapacity * kNanoGeometry.result_bytes));
        static_cast<void>(box_.begin_prefill(kBlocks * sub_chunks, sub_chunks, main_.value, import_,
                                             response_, link_.value));
        for (std::uint32_t b = 0; b < kBlocks; ++b) {
            if (late) { mailbox_test_delay(import_); }
            publish_block(b, sub_chunks, sub_chunks);
            acquire_block(b, sub_chunks);
        }
        box_.finish();
        require(box_.failure().code == ExpertWireError::None, "a healthy Nano prefill failed");
        for (std::uint32_t k = 0; k < kBlocks * sub_chunks; ++k) { check(k); }
        std::printf("mailbox nano prefill sub-chunks=%u late=%d ok\n", sub_chunks, late ? 1 : 0);
    }

    // Cancels after the second block published `published` of its four sub-chunks and acquired
    // none. Every published request must drain and the mailbox must serve the next round.
    void cancel_after(std::uint32_t published) {
        static_cast<void>(box_.begin_prefill(kRequests, kSubChunks, main_.value, import_, response_,
                                             link_.value));
        publish_block(0, kSubChunks, kSubChunks);
        acquire_block(0, kSubChunks);
        publish_block(1, kSubChunks, published);
        box_.cancel();
        box_.cancel_and_drain();
        require(box_.drained() && box_.failure().code == ExpertWireError::None && import_.ready() &&
                    response_.ready() && cudaStreamQuery(link_.value) == cudaSuccess,
                "a cancelled Nano prefill did not drain and recover");
        std::printf("mailbox nano prefill cancelled after sub-chunk %u ok\n", published);
        round(kSubChunks, false);
    }

private:
    // Bytes per token of the activation, id, weight and result planes.
    static constexpr std::array<std::size_t, 4> kRowBytes = {
        kNanoGeometry.activation_bytes, expert_route_plane_bytes(kNanoGeometry),
        expert_route_plane_bytes(kNanoGeometry), kNanoGeometry.result_bytes};
    static constexpr std::uint32_t kResultBuffers = 2;

    static std::uint32_t width(std::uint32_t k) { return kCapacity - 3 * k; }

    static std::uint32_t word(std::uint32_t k, std::size_t plane, std::size_t i) {
        return static_cast<std::uint32_t>(0x9e3779b9U * (k + 1) ^ (plane << 28U) ^ i);
    }

    static std::vector<std::uint32_t> plane(std::uint32_t k, std::size_t p) {
        std::vector<std::uint32_t> words(width(k) * kRowBytes[p] / 4);
        for (std::size_t i = 0; i < words.size(); ++i) { words[i] = word(k, p, i); }
        return words;
    }

    static std::byte* at(const CudaBuffer& buffer, std::size_t offset) {
        return static_cast<std::byte*>(buffer.data) + offset;
    }

    static ExpertPrefillShape shape(std::uint32_t k, std::uint32_t sub_chunks) {
        return {.request = k,
                .layer   = k / sub_chunks,
                .tokens  = width(k),
                .form    = expert_prefill_a16(kNanoGeometry)};
    }

    void publish_block(std::uint32_t block, std::uint32_t sub_chunks, std::uint32_t published) {
        if (block > 0) { cuda_check(cudaStreamWaitEvent(link_.value, joined_[block - 1], 0)); }
        for (std::uint32_t c = 0; c < published; ++c) {
            const std::uint32_t k = block * sub_chunks + c;
            const auto request    = shape(k, sub_chunks);
            expert_mailbox_cuda_prefill_publish(
                box_.cuda_prefill_view(), request, at(x_, k * kCapacity * kRowBytes[0]), nullptr,
                at(ids_, k * kCapacity * kRowBytes[1]), at(weights_, k * kCapacity * kRowBytes[2]),
                link_.value);
            const std::uint32_t slot = k % kResultBuffers;
            auto* const count        = static_cast<std::uint32_t*>(counts_.data()) + slot;
            auto* const result       = static_cast<std::byte*>(results_.data()) +
                                       std::size_t{slot} * kCapacity * kRowBytes[3];
            if (k >= kResultBuffers) { exported_[slot].wait(import_); }
            expert_mailbox_hip_prefill_import(box_.hip_prefill_view(), request, hip_x_.data(),
                                              nullptr, hip_ids_.data(), hip_weights_.data(), count,
                                              import_);
            mailbox_test_nano_answer(hip_x_.data(), hip_ids_.data(), hip_weights_.data(), result,
                                     count, k, import_);
            computed_[slot].record(import_);
            computed_[slot].wait(response_);
            expert_mailbox_hip_prefill_export(box_.hip_prefill_view(), request, result, count,
                                              response_);
            exported_[slot].record(response_);
        }
    }

    void acquire_block(std::uint32_t block, std::uint32_t sub_chunks) {
        for (std::uint32_t c = 0; c < sub_chunks; ++c) {
            const std::uint32_t k = block * sub_chunks + c;
            expert_mailbox_cuda_prefill_acquire(box_.cuda_prefill_view(), shape(k, sub_chunks),
                                                at(out_, k * kCapacity * kRowBytes[3]),
                                                main_.value);
        }
        cuda_check(cudaEventRecord(joined_[block], main_.value));
    }

    // Request k's rows hold mailbox_test_nano_answer of its own planes; later rows are untouched.
    void check(std::uint32_t k) const {
        constexpr std::size_t kX = kRowBytes[0] / 4, kRoutes = kRowBytes[1] / 4,
                              kY = kRowBytes[3] / 4;
        std::vector<std::uint32_t> got(kCapacity * kY);
        cuda_check(cudaMemcpy(got.data(), at(out_, k * kCapacity * kRowBytes[3]), got.size() * 4,
                              cudaMemcpyDeviceToHost));
        for (std::size_t row = 0; row < kCapacity; ++row) {
            for (std::size_t i = 0; i < kY; ++i) {
                const std::uint32_t want =
                    row >= width(k)
                        ? 0xcdcdcdcdU
                        : word(k, 0, row * kX + i % kX) ^ word(k, 1, row * kRoutes + i % kRoutes) ^
                              word(k, 2, row * kRoutes + i / kRoutes % kRoutes) ^ (k << 20U) ^
                              static_cast<std::uint32_t>(i);
                require(got[row * kY + i] == want, "Nano prefill answer mismatch");
            }
        }
    }

    CudaStream link_, main_;
    HipStream import_, response_;
    ExpertMailbox box_{kNanoGeometry,
                       1,
                       0,
                       {.tokens = kCapacity, .entries = kSubChunks},
                       ExpertImportRoute::Mapped};
    const ExpertMailboxStallGroup watch_{box_};
    CudaBuffer x_{kRequests * kCapacity * kRowBytes[0]}, ids_{kRequests * kCapacity * kRowBytes[1]},
        weights_{kRequests * kCapacity * kRowBytes[2]}, out_{kRequests * kCapacity * kRowBytes[3]};
    std::array<const CudaBuffer*, 3> planes_{&x_, &ids_, &weights_};
    HipBuffer hip_x_{kCapacity * kRowBytes[0]}, hip_ids_{kCapacity * kRowBytes[1]},
        hip_weights_{kCapacity * kRowBytes[2]}, results_{kResultBuffers * kCapacity * kRowBytes[3]},
        counts_{kResultBuffers * sizeof(std::uint32_t)};
    std::array<HipEvent, kResultBuffers> computed_, exported_;
    std::array<cudaEvent_t, kBlocks> joined_ = [] {
        std::array<cudaEvent_t, kBlocks> events{};
        for (auto& event : events) {
            cuda_check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        }
        return events;
    }();
};

void nano_prefill() {
    NanoPrefill prefill;
    for (std::uint32_t sub_chunks = 1; sub_chunks <= NanoPrefill::kSubChunks; ++sub_chunks) {
        prefill.round(sub_chunks, false);
    }
    prefill.round(NanoPrefill::kSubChunks, true);
    for (std::uint32_t published = 1; published <= NanoPrefill::kSubChunks; ++published) {
        prefill.cancel_after(published);
    }

    // Two entries cannot hold a block's four requests: refused before the round begins.
    const CudaStream cuda;
    const HipStream import, response;
    ExpertMailbox narrow(kNanoGeometry, 1, 0, prefill_ring(NanoPrefill::kCapacity),
                         ExpertImportRoute::Mapped);
    bool refused = false;
    try {
        static_cast<void>(narrow.begin_prefill(NanoPrefill::kRequests, NanoPrefill::kSubChunks,
                                               cuda.value, import, response));
    } catch (const std::invalid_argument&) { refused = true; }
    require(refused && narrow.drained() && narrow.failure().code == ExpertWireError::None,
            "a two-entry ring accepted four outstanding requests");
    std::puts("mailbox nano prefill two-entry ring refused=ok");
}

// Reports how long a second stream's work waits behind a 20 ms kernel of the first one, for each
// runtime: near 20 ms when the streams share a hardware queue, near 0 otherwise. The one-queue
// tests request sharing through environment variables that the runtimes may ignore; this line shows
// it.
void print_queue_sharing() {
    using Clock           = std::chrono::steady_clock;
    const auto elapsed_ms = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    constexpr std::uint64_t kDelayNs = 20'000'000;
    const CudaStream cuda_first, cuda_second;
    const HipStream hip_first, hip_second;
    const CudaBuffer cuda_word(4);
    HipBuffer hip_word(4);
    double cuda_ms = 0, hip_ms = 0;
    // The first pass only loads the kernels.
    for (int pass = 0; pass < 2; ++pass) {
        auto start = Clock::now();
        cuda_check(mailbox_test_cuda_delay(kDelayNs, cuda_first.value));
        cuda_check(mailbox_test_cuda_delay(0, cuda_second.value));
        cuda_check(cudaStreamSynchronize(cuda_second.value));
        cuda_ms = elapsed_ms(start);
        cuda_check(cudaStreamSynchronize(cuda_first.value));
        start = Clock::now();
        mailbox_test_delay(hip_first);
        hip_zero(hip_word.data(), hip_word.size(), hip_second);
        hip_second.synchronize();
        hip_ms = elapsed_ms(start);
        hip_first.synchronize();
    }
    std::printf("mailbox second stream behind a 20 ms kernel: cuda=%.1f ms hip=%.1f ms\n", cuda_ms,
                hip_ms);
}

// Nano's captured decode round: publishes on a side branch, local work and acquires on the main
// one. Layer L's publish follows the acquire of layer L - 1, and its acquire waits for the publish
// (ExpertMailbox::begin). Every replay carries other rows and must land exactly its own answers.
void nano_graph() {
    constexpr const ExpertMailboxGeometry& g = kNanoGeometry;
    constexpr std::uint32_t kReplays         = 3;
    constexpr std::size_t kX = g.activation_bytes / 4, kRoutes = g.routes, kY = g.result_bytes / 4;
    const auto word = [](std::uint32_t seed, std::size_t plane, std::size_t i) {
        return static_cast<std::uint32_t>(0x9e3779b9U * (seed + 1) ^ (plane << 28U) ^ i);
    };
    const CudaStream main, side;
    const HipStream hip;
    for (const auto t : {5U, 48U}) {
        ExpertMailbox box(g, t, 0, {}, ExpertImportRoute::Mapped);
        const ExpertMailboxStallGroup watch(box);
        // A layer's planes start at a multiple of 16 bytes, which the publish needs: two rows of
        // ids or weights take 80.
        const std::size_t stride = t + t % 2;
        const std::size_t rows   = g.layers * stride;
        const CudaBuffer x(rows * g.activation_bytes), ids(rows * kRoutes * 4),
            weights(rows * kRoutes * 4), out(rows * g.result_bytes), count(4),
            local(rows * g.result_bytes);
        HipBuffer hx(std::size_t{t} * g.activation_bytes), hi(t * kRoutes * 4), hw(t * kRoutes * 4),
            hn(4), publication(8);
        const auto at = [](const CudaBuffer& buffer, std::size_t offset) {
            return static_cast<std::byte*>(buffer.data) + offset;
        };
        cudaEvent_t acquired = nullptr, published = nullptr;
        cuda_check(cudaEventCreateWithFlags(&acquired, cudaEventDisableTiming));
        cuda_check(cudaEventCreateWithFlags(&published, cudaEventDisableTiming));
        CudaGraph graph;
        try {
            cuda_check(cudaStreamBeginCapture(main.value, cudaStreamCaptureModeThreadLocal));
            for (std::uint32_t l = 0; l < g.layers; ++l) {
                const std::size_t row = l * stride;
                cuda_check(cudaEventRecord(acquired, main.value));
                cuda_check(cudaStreamWaitEvent(side.value, acquired, 0));
                expert_mailbox_cuda_publish(
                    box.cuda_view(ExpertDecodeRing::Primary), l, at(x, row * g.activation_bytes),
                    nullptr, at(ids, row * kRoutes * 4), at(weights, row * kRoutes * 4),
                    static_cast<std::uint32_t*>(count.data), t, side.value);
                cuda_check(cudaEventRecord(published, side.value));
                // The local experts' stand-in, which may overlap the publish.
                cuda_check(cudaMemsetAsync(at(local, row * g.result_bytes), 0,
                                           std::size_t{t} * g.result_bytes, main.value));
                cuda_check(cudaStreamWaitEvent(main.value, published, 0));
                expert_mailbox_cuda_acquire(box.cuda_view(ExpertDecodeRing::Primary), l,
                                            static_cast<std::uint32_t*>(count.data),
                                            at(out, row * g.result_bytes), main.value);
            }
            cuda_check(cudaStreamEndCapture(main.value, &graph.graph));
            cuda_check(cudaGraphInstantiate(&graph.exec, graph.graph, 0));
            cuda_check(cudaEventDestroy(acquired));
            cuda_check(cudaEventDestroy(published));
            for (std::uint32_t r = 0; r < kReplays; ++r) {
                const std::uint32_t n = t - r;
                const auto seed       = [&](std::uint32_t l) { return r * g.layers + l; };
                const auto fill       = [&](const CudaBuffer& buffer, std::size_t plane,
                                            std::size_t width) {
                    std::vector<std::uint32_t> words(rows * width);
                    for (std::size_t i = 0; i < words.size(); ++i) {
                        const auto l = static_cast<std::uint32_t>(i / (stride * width));
                        words[i]     = word(seed(l), plane, i % (stride * width));
                    }
                    cuda_check(cudaMemcpy(buffer.data, words.data(), words.size() * 4,
                                          cudaMemcpyHostToDevice));
                };
                fill(x, 0, kX);
                fill(ids, 1, kRoutes);
                fill(weights, 2, kRoutes);
                cuda_check(cudaMemcpy(count.data, &n, 4, cudaMemcpyHostToDevice));
                cuda_check(cudaMemset(out.data, 0xcd, rows * g.result_bytes));
                static_cast<void>(box.begin(t, 0, main.value, hip));
                const auto view = box.hip_view(ExpertDecodeRing::Primary);
                for (std::uint32_t l = 0; l < g.layers; ++l) {
                    auto* const live = static_cast<std::uint32_t*>(hn.data());
                    auto* const done = static_cast<std::uint64_t*>(publication.data());
                    expert_mailbox_hip_import(view, l, hx.data(), nullptr, hi.data(), hw.data(),
                                              live, done, t, hip);
                    mailbox_test_nano_answer(hx.data(), hi.data(), hw.data(), view.slots[l].partial,
                                             live, seed(l), hip);
                    expert_mailbox_hip_publish(view, l, done, t, hip);
                }
                cuda_check(cudaGraphLaunch(graph.exec, main.value));
                box.finish();
                std::vector<std::uint32_t> got(rows * kY);
                cuda_check(
                    cudaMemcpy(got.data(), out.data, got.size() * 4, cudaMemcpyDeviceToHost));
                for (std::size_t i = 0; i < got.size(); ++i) {
                    const auto l          = static_cast<std::uint32_t>(i / (stride * kY));
                    const std::size_t row = i / kY % stride, c = i % kY;
                    const std::uint32_t want =
                        row >= n ? 0xcdcdcdcdU
                                 : word(seed(l), 0, row * kX + c % kX) ^
                                       word(seed(l), 1, row * kRoutes + c % kRoutes) ^
                                       word(seed(l), 2, row * kRoutes + c / kRoutes % kRoutes) ^
                                       (seed(l) << 20U) ^ static_cast<std::uint32_t>(c);
                    require(got[i] == want, "captured two-stream round: answer mismatch");
                }
            }
        } catch (const std::exception& error) {
            // After a fault of the 5090 the destructors below end the process.
            std::fprintf(stderr, "mailbox nano graph T=%u: %s\n", t, error.what());
            throw;
        }
        std::printf("mailbox nano graph T=%u replays=%u publishes on a side branch=ok\n", t,
                    kReplays);
    }
}

#include "expert_mailbox_nano_dispatch_cases.h"

// Both ROCr variables must be exactly "0". Runs before the first HIP call and needs no device.
void driver_memory_settings() {
    const auto accepted = [](const char* svm, const char* userptr) {
        for (const auto& [name, value] :
             {std::pair{"HSA_USE_SVM", svm}, std::pair{"HSA_USERPTR_FOR_PAGED_MEM", userptr}}) {
            require((value == nullptr ? unsetenv(name) : setenv(name, value, 1)) == 0,
                    "cannot change the environment");
        }
        try {
            require_hip_driver_memory();
        } catch (const HipError&) { return false; }
        return true;
    };
    require(accepted("0", "0"), "the required settings were refused");
    require(!accepted(nullptr, "0") && !accepted("0", nullptr) && !accepted("1", "0") &&
                !accepted("0", "") && !accepted("00", "0"),
            "a helper start without both settings was accepted");
    std::puts("driver memory settings=ok");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "driver-memory") {
            driver_memory_settings();
            return EXIT_SUCCESS;
        }
        const char* pci = std::getenv("NINFER_EXPERT_MAILBOX_HELPER_PCI");
        HipDevice device(pci != nullptr && *pci != '\0' ? pci : "0000:13:00.0");
        const auto info = device.info();
        std::printf("HIP %s %s %s runtime=%d\n", info.pci.c_str(), info.name.c_str(),
                    info.architecture.c_str(), info.runtime_version);
        const bool skip_hip_deadline =
            argc == 2 && std::string_view(argv[1]) == "skip-hip-deadline";
        if (argc == 2 && std::string(argv[1]) == "round-deadline") {
            round_deadline();
        } else if (argc == 2 && std::string(argv[1]) == "prefill") {
            prefill_round(false);
            prefill_round(true);
        } else if (argc == 2 && std::string_view(argv[1]) == "prefill-sparse") {
            std::optional<HipDevice> second;
            if (const char* address = std::getenv("NINFER_EXPERT_MAILBOX_HELPER2_PCI");
                address != nullptr && *address != '\0') {
                const std::string normalized = normalize_helper_pci(address);
                require(normalized != info.pci, "the second mailbox helper must be distinct");
                second.emplace(normalized);
                device.bind();
            }
            sparse_prefill_spans(second ? &*second : nullptr);
        } else if (argc == 2 && std::string_view(argv[1]) == "prefill-blocked-acquire") {
            prefill_blocked_acquire();
        } else if (argc == 2 && std::string_view(argv[1]) == "prefill-cancel") {
            prefill_cancel_mid_round();
        } else if (argc == 2 && std::string_view(argv[1]) == "prefill-stall") {
            prefill_stalled_helper();
        } else if (argc == 2 && std::string_view(argv[1]) == "prefill-hip-stall") {
            prefill_stalled_primary();
        } else if (argc == 2 && std::string_view(argv[1]) == "prefill-cuda-fault") {
            prefill_cuda_fault(PublishStream::Shared);
        } else if (argc == 2 && std::string_view(argv[1]) == "publish-cuda-fault") {
            prefill_cuda_fault(PublishStream::Own);
        } else if (argc == 2 && std::string_view(argv[1]) == "word-atomicity") {
            word_atomicity(60.0);
        } else if (argc == 2 && std::string_view(argv[1]) == "stale-words") {
            stale_words();
        } else if (argc == 2 && std::string_view(argv[1]) == "failed-response") {
            failed_response(true);
            failed_response(false);
        } else if (argc == 2 && std::string_view(argv[1]) == "slow-request") {
            slow_request(std::chrono::seconds{70});
        } else if (argc == 2 && std::string(argv[1]) == "late-finish") {
            late_finish();
        } else if (argc == 2 && std::string(argv[1]) == "host-exception-reuse") {
            host_exception_reuse();
        } else if (argc == 2 && std::string(argv[1]) == "async-error") {
            asynchronous_error();
        } else if (argc == 2 && std::string_view(argv[1]) == "late-cuda-fault") {
            late_cuda_fault();
        } else if (argc == 2 && std::string_view(argv[1]) == "stall-before-publish") {
            progress_stall(StallPoint::BeforePublish);
        } else if (argc == 2 && std::string_view(argv[1]) == "stall-after-publish") {
            progress_stall(StallPoint::AfterPublish);
        } else if (argc == 2 && std::string_view(argv[1]) == "stall-route-ids") {
            progress_stall(StallPoint::RouteIds);
        } else if (argc == 2 && std::string_view(argv[1]) == "stall-draft-submit") {
            progress_stall(StallPoint::DraftSubmission);
        } else if (argc == 2 && std::string_view(argv[1]) == "group-prefill-progress") {
            group_prefill_progress(GroupStall::None);
        } else if (argc == 2 && std::string_view(argv[1]) == "stall-group-peer") {
            group_prefill_progress(GroupStall::Peer);
        } else if (argc == 2 && std::string_view(argv[1]) == "stall-group-final") {
            group_prefill_progress(GroupStall::PostPublication);
        } else if (argc == 2 && std::string(argv[1]) == "split") {
            split_suite();
        } else if (argc == 2 && std::string_view(argv[1]) == "reclaim") {
            reclaim_keeps_queues(info.pci);
        } else if (argc == 2 && std::string_view(argv[1]) == "host-abort") {
            host_abort();
        } else if (argc == 2 && std::string_view(argv[1]) == "iq-geometry") {
            geometry_rounds("iq", kIqGeometry, ExpertImportRoute::Split48, PublishStream::Shared);
        } else if (argc == 2 && std::string_view(argv[1]) == "iq-mapped") {
            geometry_rounds("iq", kIqGeometry, ExpertImportRoute::Mapped, PublishStream::Shared);
        } else if (argc == 2 && std::string_view(argv[1]) == "iq-mapped-failures") {
            mapped_failures("iq", kIqGeometry, std::array{20U, kTokens});
        } else if (argc == 2 && std::string_view(argv[1]) == "nano-geometry") {
            geometry_rounds("nano", kNanoGeometry, ExpertImportRoute::Mapped, PublishStream::Own);
        } else if (argc == 2 && std::string_view(argv[1]) == "nano-mapped-failures") {
            mapped_failures("nano", kNanoGeometry, std::array{20U, 48U});
        } else if (argc == 2 && std::string_view(argv[1]) == "nano-prefill") {
            print_queue_sharing();
            nano_prefill();
        } else if (argc == 2 && std::string_view(argv[1]) == "nano-graph") {
            print_queue_sharing();
            nano_graph();
        } else if (argc == 2 && (std::string_view(argv[1]) == "nano-paired" ||
                                 std::string_view(argv[1]) == "nano-return" ||
                                 std::string_view(argv[1]) == "nano-return-deadlines" ||
                                 std::string_view(argv[1]) == "nano-routed-prepare")) {
            const char* address = std::getenv("NINFER_EXPERT_MAILBOX_HELPER2_PCI");
            if (address == nullptr || *address == '\0') {
                std::puts("skip: set NINFER_EXPERT_MAILBOX_HELPER2_PCI");
                return 77;
            }
            const auto normalized = normalize_helper_pci(address);
            require(normalized != info.pci, "the second mailbox helper must be distinct");
            const HipDevice second(normalized);
            const std::string_view transport(argv[1]);
            if (transport == "nano-paired") {
                nano_paired_dispatch(device, second);
            } else if (transport == "nano-routed-prepare") {
                nano_routed_prepare(device, second);
            } else {
                nano_returns(device, second, transport == "nano-return-deadlines");
            }
        } else if (argc == 2 && std::string_view(argv[1]) == "seal-timeout") {
            failure_case("seal-timeout", kExpertMailboxDmaTokens);
        } else if (argc == 2 && !skip_hip_deadline) {
            failure_case(argv[1]);
        } else if (argc == 3) {
            // One mode at one capacity, e.g. `delayed 48` for a targeted sanitizer run of the
            // multi-CTA acquire without the whole suite's cross-device deadlines.
            failure_case(argv[1], static_cast<std::uint32_t>(std::stoul(argv[2])));
        } else {
            replay();
            geometry_rounds("iq", kIqGeometry, ExpertImportRoute::Split48, PublishStream::Shared);
            prefill_round(false);
            prefill_round(true);
            prefill_cancel_mid_round();
            for (const auto* mode : {"delayed", "failed", "cancel", "late-cancel", "invalid",
                                     "cuda-deadline", "hip-deadline", "seal-timeout"}) {
                if (skip_hip_deadline && std::string_view(mode) == "hip-deadline") { continue; }
                // The writer guard, and so its seal timeout, exists on the request-DMA route only.
                if (std::string_view(mode) != "seal-timeout") {
                    failure_case(mode);
                    failure_case(mode, 20);
                }
                failure_case(mode, kExpertMailboxDmaTokens);
                failure_case(mode, kTokens);
            }
            teardown();
            host_exception_reuse();
            host_abort();
            split_suite();
            stale_words();
            failed_response(true);
            failed_response(false);
            round_deadline();
            { ExpertMailbox idle(kGeometry, 1, 0, {}); }
            std::puts("mailbox idle teardown=ok");
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
}
