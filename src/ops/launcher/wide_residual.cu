// ninfer::ops - wide-residual kernels (ninfer/ops/wide_residual.h).
#include "ops/launcher/wide_residual.h"

#include "core/device.h"
#include "ninfer/ops/wide_residual.h"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kStreams = kWideResidualStreams;
// One thread owns one 16-byte word (8 BF16 values) of a token's hidden vector in every kernel.
constexpr int kWords   = kWideResidualHidden / 8;
constexpr int kThreads = kWords;
constexpr int kWarps   = kThreads / kWarpSize;
static_assert(kWideResidualHidden % (8 * kWarpSize) == 0);

__device__ __forceinline__ void unpack_bf16x8(const uint4& packed, float* out) {
    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 values = __bfloat1622float2(pairs[i]);
        out[2 * i]          = values.x;
        out[2 * i + 1]      = values.y;
    }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float* values) {
    std::uint32_t packed[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 pair = __floats2bfloat162_rn(values[2 * i], values[2 * i + 1]);
        packed[i]                 = *reinterpret_cast<const std::uint32_t*>(&pair);
    }
    return make_uint4(packed[0], packed[1], packed[2], packed[3]);
}

// Grid (T), block 384: thread j copies the token's word j into all three streams.
__global__ void __launch_bounds__(kThreads)
    broadcast_kernel(const uint4* __restrict__ embedding, uint4* __restrict__ streams) {
    const std::int64_t token = blockIdx.x;
    const int word           = static_cast<int>(threadIdx.x);
    const uint4 value        = embedding[token * kWords + word];
#pragma unroll
    for (int stream = 0; stream < kStreams; ++stream) {
        streams[(token * kStreams + stream) * kWords + word] = value;
    }
}

// The eight values of one word in each of a token's streams.
using StreamWords = float[kStreams][8];

// One reader's mix of a word, rounded to BF16, and the warp's sum of the squares of its mixes.
// Every lane of the warp calls it.
__device__ __forceinline__ float mix_streams(const StreamWords& values, const float* logits,
                                             float (&mix)[8]) {
    float gate[kStreams];
#pragma unroll
    for (int stream = 0; stream < kStreams; ++stream) { gate[stream] = sigmoid(logits[stream]); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { mix[i] = 0.0F; }
#pragma unroll
    for (int stream = 0; stream < kStreams; ++stream) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { mix[i] = fmaf(gate[stream], values[stream][i], mix[i]); }
    }
    float squares = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        mix[i]  = __bfloat162float(__float2bfloat16_rn(mix[i]));
        squares = fmaf(mix[i], mix[i], squares);
    }
    return warp_reduce_sum(squares);
}

// The normalized word of a mix, given the sums of squares of the token's warps.
__device__ __forceinline__ uint4 normalize_mix(const float (&mix)[8], const float (&sums)[kWarps],
                                               const uint4& norm) {
    float total = 0.0F;
#pragma unroll
    for (int warp = 0; warp < kWarps; ++warp) { total += sums[warp]; }
    const float inverse_rms =
        rsqrtf(total / static_cast<float>(kWideResidualHidden) + kWideResidualNormEps);
    float weight[8];
    unpack_bf16x8(norm, weight);
    float normed[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { normed[i] = mix[i] * inverse_rms * weight[i]; }
    return pack_bf16x8(normed);
}

// Grid (T), block 384 (12 warps): thread j mixes word j of the token's three streams, rounds the
// mix to BF16 and keeps it in registers. The 12 warp sums of squares meet in shared memory
// (sums[12]); after the one barrier every thread adds them in the same order, so every thread
// holds the same inverse RMS without a second barrier.
__global__ void __launch_bounds__(kThreads)
    read_kernel(const uint4* __restrict__ streams, const float* __restrict__ logits,
                const uint4* __restrict__ norm, uint4* __restrict__ x) {
    __shared__ float sums[kWarps];
    const std::int64_t token = blockIdx.x;
    const int word           = static_cast<int>(threadIdx.x);
    StreamWords values;
#pragma unroll
    for (int stream = 0; stream < kStreams; ++stream) {
        unpack_bf16x8(streams[(token * kStreams + stream) * kWords + word], values[stream]);
    }
    float mix[8];
    const float squares = mix_streams(values, logits, mix);
    if ((word & (kWarpSize - 1)) == 0) { sums[word / kWarpSize] = squares; }
    __syncthreads();
    x[token * kWords + word] = normalize_mix(mix, sums, norm[word]);
}

// Updates word `word` of the token's three streams and leaves the stored BF16 values in `values`.
// streams and streams_out may alias exactly: each word has one owning thread, which reads it before
// its store, so neither pointer is __restrict__.
__device__ __forceinline__ void write_word(std::int64_t token, int word, const uint4* streams,
                                           const uint4* update, const uint4* second_update,
                                           const float* write_logits, const float* retention_logits,
                                           uint4* streams_out, StreamWords& values) {
    float u[8];
    unpack_bf16x8(update[token * kWords + word], u);
    if (second_update != nullptr) {
        float second[8];
        unpack_bf16x8(second_update[token * kWords + word], second);
#pragma unroll
        for (int i = 0; i < 8; ++i) { u[i] += second[i]; }
    }
#pragma unroll
    for (int stream = 0; stream < kStreams; ++stream) {
        const float write  = 2.0F * sigmoid(write_logits[stream]);
        const float retain = 1.0F - kWideResidualMaxForget * sigmoid(-retention_logits[stream]);
        const std::int64_t index = (token * kStreams + stream) * kWords + word;
        unpack_bf16x8(streams[index], values[stream]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            values[stream][i] = fmaf(write, u[i], retain * values[stream][i]);
        }
        const uint4 stored = pack_bf16x8(values[stream]);
        streams_out[index] = stored;
        unpack_bf16x8(stored, values[stream]);
    }
}

// Grid (T), block 384: thread j updates word j of the token's three streams (write_word). No shared
// memory or synchronization.
__global__ void __launch_bounds__(kThreads)
    write_kernel(const uint4* streams, const uint4* __restrict__ update,
                 const uint4* __restrict__ second_update, const float* __restrict__ write_logits,
                 const float* __restrict__ retention_logits, uint4* streams_out) {
    StreamWords values;
    write_word(blockIdx.x, static_cast<int>(threadIdx.x), streams, update, second_update,
               write_logits, retention_logits, streams_out, values);
}

// Grid (T), block 384 (12 warps): thread j updates word j of the token's three streams as
// write_kernel does and, from the values it stored, forms word j of each reader's output as
// read_kernel does. The readers' warp sums meet in shared memory (sums[Readers][12]) at the one
// barrier.
template <int Readers>
__global__ void __launch_bounds__(kThreads)
    write_read_kernel(const __grid_constant__ WideResidualWriteReadOperands p) {
    __shared__ float sums[Readers][kWarps];
    const std::int64_t token = blockIdx.x;
    const int word           = static_cast<int>(threadIdx.x);
    StreamWords values;
    write_word(token, word, reinterpret_cast<const uint4*>(p.streams),
               reinterpret_cast<const uint4*>(p.update),
               reinterpret_cast<const uint4*>(p.second_update), p.write_logits, p.retention_logits,
               reinterpret_cast<uint4*>(p.streams_out), values);
    float mix[Readers][8];
#pragma unroll
    for (int r = 0; r < Readers; ++r) {
        const float squares = mix_streams(values, p.readers[r].logits, mix[r]);
        if ((word & (kWarpSize - 1)) == 0) { sums[r][word / kWarpSize] = squares; }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < Readers; ++r) {
        const uint4 norm = reinterpret_cast<const uint4*>(p.readers[r].norm)[word];
        reinterpret_cast<uint4*>(p.readers[r].x)[token * kWords + word] =
            normalize_mix(mix[r], sums[r], norm);
    }
}

} // namespace

void wide_residual_broadcast_launch(const std::uint16_t* embedding, std::uint16_t* streams,
                                    std::int32_t tokens, cudaStream_t stream) {
    broadcast_kernel<<<tokens, kThreads, 0, stream>>>(reinterpret_cast<const uint4*>(embedding),
                                                      reinterpret_cast<uint4*>(streams));
    CUDA_CHECK(cudaGetLastError());
}

void wide_residual_read_launch(const std::uint16_t* streams, const float* logits,
                               const std::uint16_t* norm, std::uint16_t* x, std::int32_t tokens,
                               cudaStream_t stream) {
    read_kernel<<<tokens, kThreads, 0, stream>>>(reinterpret_cast<const uint4*>(streams), logits,
                                                 reinterpret_cast<const uint4*>(norm),
                                                 reinterpret_cast<uint4*>(x));
    CUDA_CHECK(cudaGetLastError());
}

void wide_residual_write_launch(const std::uint16_t* streams, const std::uint16_t* update,
                                const std::uint16_t* second_update, const float* write_logits,
                                const float* retention_logits, std::uint16_t* streams_out,
                                std::int32_t tokens, cudaStream_t stream) {
    write_kernel<<<tokens, kThreads, 0, stream>>>(
        reinterpret_cast<const uint4*>(streams), reinterpret_cast<const uint4*>(update),
        reinterpret_cast<const uint4*>(second_update), write_logits, retention_logits,
        reinterpret_cast<uint4*>(streams_out));
    CUDA_CHECK(cudaGetLastError());
}

void wide_residual_write_read_launch(const WideResidualWriteReadOperands& operands,
                                     std::int32_t tokens, cudaStream_t stream) {
    static_assert(kWideResidualMaxReaders == 2);
    if (operands.reader_count == 1) {
        write_read_kernel<1><<<tokens, kThreads, 0, stream>>>(operands);
    } else {
        write_read_kernel<2><<<tokens, kThreads, 0, stream>>>(operands);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
