#include "core/expert_mailbox.cuh"
#include "expert_mailbox_word_fuzz.h"

#include <cuda_runtime_api.h>

#include <cstdint>

namespace {
// One thread deliberately faults its isolated test process's CUDA context. No data is consumed;
// the host test checks typed asynchronous failure and teardown, outside sanitizer runs.
__global__ void asynchronous_error(std::uint32_t* destination) { *destination = 1; }

// One thread occupies its stream for `ns`.
__global__ void delay(std::uint64_t ns) {
    const std::uint64_t start = ninfer::expert_wire_cuda::now_ns();
    while (ninfer::expert_wire_cuda::now_ns() - start < ns) {}
}

// One thread leaves an idle stream with a claimed writer, reproducing a missing publication
// without a CUDA runtime fault. HIP's bounded seal wait must report a fatal deadline.
__global__ void claim_writer(ninfer::ExpertMailboxView view) {
    ninfer::expert_wire_cuda::Sequence(view.slots[0].request->copy_guard)
        .store(view.control->sequence, cuda::memory_order_seq_cst);
}

using ninfer::expert_wire_cuda::Sequence;
using ninfer::mailbox_fuzz::FuzzResult;

// One thread: publishes writer steps 0, 1, ... into *word with system-scope release stores, as the
// request publisher does, until `duration_ns` have passed, then release-stores 1 into *stop and
// writes the number of steps to *steps (device memory).
__global__ void fuzz_writer(std::uint64_t* word, std::uint64_t* stop, std::uint64_t duration_ns,
                            std::uint64_t* steps) {
    const std::uint64_t start = ninfer::expert_wire_cuda::now_ns();
    std::uint64_t step        = 0;
    for (; step < ninfer::mailbox_fuzz::kFuzzMaxSteps &&
           ninfer::expert_wire_cuda::now_ns() - start < duration_ns;
         ++step) {
        Sequence(*word).store(ninfer::mailbox_fuzz::fuzz_word(step), cuda::memory_order_release);
    }
    Sequence(*stop).store(1, cuda::memory_order_release);
    *steps = step;
}

// One thread: polls *word with relaxed system-scope loads, as the response acquire does, issuing
// the stop-flag load with each, until it sees the stop flag (then one last read) or
// `timeout_ns` pass. Classifies every changed value (FuzzResult).
__global__ void fuzz_reader(const std::uint64_t* word, const std::uint64_t* stop,
                            std::uint64_t timeout_ns, FuzzResult* result) {
    const std::uint64_t start = ninfer::expert_wire_cuda::now_ns();
    FuzzResult r{};
    std::uint64_t last  = 0;
    std::int64_t newest = -2;
    for (bool done = false;;) {
        const auto seen =
            Sequence(*const_cast<std::uint64_t*>(word)).load(cuda::memory_order_relaxed);
        const auto flag =
            Sequence(*const_cast<std::uint64_t*>(stop)).load(cuda::memory_order_relaxed);
        ++r.reads;
        if (seen != last) {
            ++r.changes;
            const std::int64_t step = ninfer::mailbox_fuzz::fuzz_step(seen);
            if (step == -1) {
                ++r.tears;
            } else if (step < newest) {
                ++r.regressions;
            } else {
                r.skips += step > newest + 1 ? 1 : 0;
                newest = step;
            }
            last = seen;
        }
        if (done) { break; }
        done = flag != 0;
        if (ninfer::expert_wire_cuda::now_ns() - start >= timeout_ns) {
            r.timed_out = 1;
            break;
        }
    }
    *result = r;
}
} // namespace

cudaError_t mailbox_test_fuzz_writer(std::uint64_t* word, std::uint64_t* stop,
                                     std::uint64_t duration_ns, std::uint64_t* steps,
                                     cudaStream_t stream) {
    fuzz_writer<<<1, 1, 0, stream>>>(word, stop, duration_ns, steps);
    return cudaGetLastError();
}

cudaError_t mailbox_test_fuzz_reader(const std::uint64_t* word, const std::uint64_t* stop,
                                     std::uint64_t timeout_ns, FuzzResult* result,
                                     cudaStream_t stream) {
    fuzz_reader<<<1, 1, 0, stream>>>(word, stop, timeout_ns, result);
    return cudaGetLastError();
}

cudaError_t mailbox_test_claim_writer(ninfer::ExpertMailboxView view, cudaStream_t stream) {
    claim_writer<<<1, 1, 0, stream>>>(view);
    return cudaGetLastError();
}

cudaError_t mailbox_test_cuda_delay(std::uint64_t ns, cudaStream_t stream) {
    delay<<<1, 1, 0, stream>>>(ns);
    return cudaGetLastError();
}

cudaError_t mailbox_test_cuda_error(cudaStream_t stream) {
    asynchronous_error<<<1, 1, 0, stream>>>(nullptr);
    return cudaGetLastError();
}
