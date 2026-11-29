#pragma once

// CUDA helpers of the sm_120a M0.6 prototypes: error checks, owning device memory, a stream with
// timing events, the record-stream loader of the m0_codecs.h codecs, and the int8 MMA.

#include "m0_codecs.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace m0::cuda {

inline void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

struct DeviceFree {
    // A deleter cannot propagate a failure; a failed free surfaces at the next checked call.
    void operator()(void* p) const { static_cast<void>(cudaFree(p)); }
};

using DeviceBytes = std::unique_ptr<void, DeviceFree>;

inline DeviceBytes device_alloc(std::size_t bytes) {
    void* p = nullptr;
    check(cudaMalloc(&p, bytes), "cudaMalloc");
    return DeviceBytes(p);
}

template <class T>
T* as(const DeviceBytes& b) {
    return static_cast<T*>(b.get());
}

// A non-blocking stream with two events; time_us() returns the mean device time of `iterations`
// calls of body() enqueued on the stream.
class StreamTimer {
public:
    StreamTimer() {
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
        check(cudaEventCreate(&start_), "cudaEventCreate");
        check(cudaEventCreate(&stop_), "cudaEventCreate");
    }

    StreamTimer(const StreamTimer&)            = delete;
    StreamTimer& operator=(const StreamTimer&) = delete;

    // Destruction cannot propagate a failure; the process is ending or already failed.
    ~StreamTimer() {
        static_cast<void>(cudaEventDestroy(start_));
        static_cast<void>(cudaEventDestroy(stop_));
        static_cast<void>(cudaStreamDestroy(stream_));
    }

    [[nodiscard]] cudaStream_t stream() const { return stream_; }

    void synchronize() const { check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize"); }

    template <class Body>
    double time_us(int iterations, Body body) {
        check(cudaEventRecord(start_, stream_), "cudaEventRecord");
        for (int i = 0; i < iterations; ++i) { body(); }
        check(cudaEventRecord(stop_, stream_), "cudaEventRecord");
        check(cudaEventSynchronize(stop_), "cudaEventSynchronize");
        float ms = 0.0F;
        check(cudaEventElapsedTime(&ms, start_, stop_), "cudaEventElapsedTime");
        return 1000.0 * ms / iterations;
    }

private:
    cudaStream_t stream_{};
    cudaEvent_t start_{};
    cudaEvent_t stop_{};
};

// Record streams are read once per call: cache-streaming loads (ld.global.cs). The small shared
// streams (d, scale words) are read by the four lanes of a quad: read-only cached loads.
struct DeviceLoader {
    const std::uint8_t* base;

    __device__ U32x4 stream16(int offset) const {
        const uint4 v = __ldcs(reinterpret_cast<const uint4*>(base + offset));
        return U32x4{v.x, v.y, v.z, v.w};
    }

    __device__ U32x2 stream8(int offset) const {
        const uint2 v = __ldcs(reinterpret_cast<const uint2*>(base + offset));
        return U32x2{v.x, v.y};
    }

    __device__ std::uint32_t word(int offset) const {
        return __ldg(reinterpret_cast<const unsigned int*>(base + offset));
    }
};

// mma.sync.m16n8k32 s8 x s8 -> s32, D += A B (fragment layout: m0_codecs.h, MmaMode).
__device__ __forceinline__ void mma_s8(int (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                       std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                       std::uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

} // namespace m0::cuda
