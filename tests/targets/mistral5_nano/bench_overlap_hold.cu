// The stand-in R9700's time (bench_overlap.cpp), with or without another user of the card.

#include "core/device.h"

#include <cuda/atomic>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
__device__ std::uint64_t now_ns() {
    std::uint64_t result;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(result));
    return result;
}

// Grid 1, block 1. With a lock (one U32 of device memory, zero when free) it waits until the other
// streams' holders are gone; then it stays for `ns`.
__global__ void hold(std::uint32_t* lock, std::uint64_t ns) {
    using Word = cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device>;
    if (lock != nullptr) {
        std::uint32_t expected = 0;
        while (!Word(*lock).compare_exchange_weak(expected, 1U, cuda::memory_order_acquire)) {
            expected = 0;
        }
    }
    const std::uint64_t begin = now_ns();
    while (now_ns() - begin < ns) {}
    if (lock != nullptr) { Word(*lock).store(0U, cuda::memory_order_release); }
}
} // namespace

void overlap_bench_hold(std::uint32_t* lock, std::uint32_t microseconds, cudaStream_t stream) {
    hold<<<1, 1, 0, stream>>>(lock, std::uint64_t{microseconds} * 1000);
    CUDA_CHECK(cudaGetLastError());
}
