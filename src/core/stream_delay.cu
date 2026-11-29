#include "core/stream_delay.h"

#include "core/device.h"

#include <stdexcept>

namespace ninfer {
namespace {

// One thread spins on %globaltimer (nanoseconds) until `nanoseconds` have passed, sleeping between
// polls. No memory is touched and there is no synchronization beyond stream order.
__global__ void delay_kernel(std::uint64_t nanoseconds) {
    const auto timer = [] {
        std::uint64_t value = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
        return value;
    };
    const std::uint64_t start = timer();
    while (timer() - start < nanoseconds) { __nanosleep(1000); }
}

} // namespace

void delay_stream(cudaStream_t stream, std::uint32_t microseconds) {
    if (microseconds < 1 || microseconds > 1000000) {
        throw std::invalid_argument("delay_stream: the delay must be 1 to 1,000,000 microseconds");
    }
    delay_kernel<<<1, 1, 0, stream>>>(std::uint64_t{microseconds} * 1000);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer
