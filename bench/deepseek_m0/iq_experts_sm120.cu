// M0.6 IQ expert prototype for the RTX 5090 (sm_120a): one routed-expert layer (gate|up, the
// clamped SwiGLU with its A8 quantization, down) over E experts at per-expert T tokens, on the
// m0_codecs.h record layout, with register decode into int8 m16n8k32 MMA (plan §5.2).
//
// Kernels. A CTA of kTilesPerCta x KSplit warps computes kTilesPerCta 16-row tiles of one expert's
// plane; warp w takes tile w % kTilesPerCta over super-blocks [ks KB / KSplit, (ks + 1) KB /
// KSplit) with ks = w / kTilesPerCta, streaming its chunks with one chunk of register prefetch.
// Per sub-block a lane decodes its group of rows g and g + 8 into the A fragment (grid in shared
// memory), loads its B column (the token's eight int8 activations at the same K) from global
// memory (L1-resident: the expert's activations are 5 KB per token), runs one MMA (two for
// MaskedHalves) and adds the int32 sums into FP32 with weight scale x activation scale. The K
// split is reduced through shared memory.
//   gate|up: grid (72, E), 4 tiles = 32 intermediate rows, KSplit 2. The epilogue (warp n =
//            token n, lane = row) applies the clamped SwiGLU and quantizes the CTA's 32 rows,
//            exactly one down sub-block, to int8 with one FP32 scale.
//   down:    grid (80, E), 4 tiles = 64 output rows, KSplit 3 (three super-blocks per warp); the
//            epilogue multiplies by the route weight and stores FP32 [E][T][5120].
//
// Bench (m0_iq_driver.h). A pool of records larger than the L2 is cycled so that each layer reads
// cold records; rates count record bytes only (activations are 0.1% of them). Unless --no-check is
// given, one layer first runs with debug outputs and every expert is checked against the FP64
// reference (m0_host.h).

#include "m0_codecs.h"
#include "m0_cuda.cuh"
#include "m0_host.h"
#include "m0_iq_driver.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>

using namespace m0;
using namespace m0::bench;
using m0::cuda::DeviceLoader;
using m0::cuda::mma_s8;

namespace {

constexpr int kTilesPerCta  = 4;
constexpr int kGateUpKSplit = 2;
constexpr int kDownKSplit   = 3;
constexpr unsigned kFull    = 0xFFFFFFFFU;

// Copies a grid table into shared memory (16-byte units; every table is a multiple of 16 bytes).
template <class Codec>
__device__ __forceinline__ void stage_grid(typename Codec::GridWord* grid,
                                           const typename Codec::GridWord* source) {
    constexpr int kUnits =
        Codec::kGridWords * static_cast<int>(sizeof(typename Codec::GridWord)) / 16;
    static_assert(Codec::kGridWords * sizeof(typename Codec::GridWord) % 16 == 0);
    for (int i = static_cast<int>(threadIdx.x); i < kUnits; i += static_cast<int>(blockDim.x)) {
        reinterpret_cast<uint4*>(grid)[i] = __ldg(reinterpret_cast<const uint4*>(source) + i);
    }
}

// One warp's share of a tile: `kb_count` chunks from `chunks` (super-blocks kb_first..), against
// activations x [tokens][k_total] (int8) and xs [tokens][k_total / 32]. Returns acc[r][j] =
// partial dot of row g + 8 r with token mma_d_token(Mode, t, j) (SplitHalves: valid in lanes t < 2
// after the exchange).
template <class Codec, MmaMode Mode>
__device__ __forceinline__ void warp_tile(const std::uint8_t* chunks, int kb_first, int kb_count,
                                          const std::int8_t* x, const float* xs, int k_total,
                                          int tokens, const typename Codec::GridWord* grid,
                                          int lane, float (&acc)[2][2]) {
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int groups = k_total / kSubK;
    // Per pass, whether the lane's B column carries a token at the lane's K group, and that token
    // (0 when no pass loads activations, so the address stays inside the expert's rows).
    const bool b_active[2] = {mma_b_token(Mode, g, t, 0, tokens) >= 0,
                              mma_b_token(Mode, g, t, 1, tokens) >= 0};
    const bool b_load      = b_active[0] || b_active[1];
    const int b_token      = !b_load ? 0 : Mode == MmaMode::SplitHalves ? (g & 3) : g;
    const int d_token[2]   = {mma_d_token(Mode, t, 0), mma_d_token(Mode, t, 1)};
    acc[0][0] = acc[0][1] = acc[1][0] = acc[1][1] = 0.0F;

    typename Codec::Raw cur = Codec::load(DeviceLoader{chunks}, lane);
    for (int q = 0; q < kb_count; ++q) {
        typename Codec::Raw next = cur;
        if (q + 1 < kb_count) {
            next = Codec::load(DeviceLoader{chunks + (q + 1) * Codec::kChunkBytes}, lane);
        }
        typename Codec::QuadScales quad{};
        if constexpr (Codec::kQuadScales) {
            const std::uint32_t word = Codec::scale_word(cur);
            std::uint32_t words[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { words[i] = __shfl_sync(kFull, word, (lane & ~3) | i); }
            quad = Codec::quad_scales(words);
        }
        const int kb = kb_first + q;
        // Activation scales of the lane's two D tokens for the super-block's eight sub-blocks.
        float xsv[2][8];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (d_token[j] < tokens) {
                const auto* p = reinterpret_cast<const float4*>(
                    xs + static_cast<std::size_t>(d_token[j]) * groups + kb * 8);
                const float4 lo = __ldg(p);
                const float4 hi = __ldg(p + 1);
                xsv[j][0]       = lo.x;
                xsv[j][1]       = lo.y;
                xsv[j][2]       = lo.z;
                xsv[j][3]       = lo.w;
                xsv[j][4]       = hi.x;
                xsv[j][5]       = hi.y;
                xsv[j][6]       = hi.z;
                xsv[j][7]       = hi.w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) { xsv[j][i] = 0.0F; }
            }
        }
        const std::int8_t* xk =
            x + static_cast<std::size_t>(b_token) * k_total + kb * kSuperK + 8 * t;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            std::uint32_t w[2][2];
            Codec::decode(cur, ib, grid, w);
            uint2 act = make_uint2(0, 0);
            if (b_load) { act = __ldg(reinterpret_cast<const uint2*>(xk + kSubK * ib)); }
#pragma unroll
            for (int pass = 0; pass < mma_passes(Mode); ++pass) {
                const std::uint32_t b0 = b_active[pass] ? act.x : 0U;
                const std::uint32_t b1 = b_active[pass] ? act.y : 0U;
                int c[4]               = {0, 0, 0, 0};
                mma_s8(c, w[0][0], w[1][0], w[0][1], w[1][1], b0, b1);
                const int h = mma_d_half(Mode, t, pass);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float ws = Codec::scale(cur, quad, r, ib, h);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        acc[r][j] =
                            fmaf(static_cast<float>(c[2 * r + j]), ws * xsv[j][ib], acc[r][j]);
                    }
                }
            }
        }
        cur = next;
    }
    if constexpr (Mode == MmaMode::SplitHalves) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int j = 0; j < 2; ++j) { acc[r][j] += __shfl_xor_sync(kFull, acc[r][j], 2); }
        }
    }
}

// Stores a warp's partial sums as partial[rho][token] (8 tokens per row).
template <MmaMode Mode>
__device__ __forceinline__ void store_partial(float* partial, const float (&acc)[2][2], int lane,
                                              int tokens) {
    const int g = lane >> 2;
    const int t = lane & 3;
    if (Mode == MmaMode::SplitHalves && t >= 2) { return; }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int token = 2 * t + j;
            if (token < tokens) { partial[(g + 8 * r) * 8 + token] = acc[r][j]; }
        }
    }
}

template <class Codec, int TMax>
__global__ void __launch_bounds__(32 * kTilesPerCta * kGateUpKSplit)
    gate_up_kernel(LayerArgs args) {
    constexpr MmaMode kMode = mma_mode<Codec, TMax>();
    __shared__ __align__(16) typename Codec::GridWord grid[Codec::kGridWords];
    __shared__ float partial[kGateUpKSplit][kTilesPerCta][kTileRows * 8];
    stage_grid<Codec>(grid, static_cast<const typename Codec::GridWord*>(args.gate_up_grid));
    __syncthreads();

    const int expert         = static_cast<int>(blockIdx.y);
    const int warp           = static_cast<int>(threadIdx.x) >> 5;
    const int lane           = static_cast<int>(threadIdx.x) & 31;
    const int local          = warp % kTilesPerCta;
    const int ks             = warp / kTilesPerCta;
    const int tile           = static_cast<int>(blockIdx.x) * kTilesPerCta + local;
    const int kb0            = ks * kGateUpKb / kGateUpKSplit;
    const int kb1            = (ks + 1) * kGateUpKb / kGateUpKSplit;
    const int tokens         = args.tokens;
    const std::size_t token0 = static_cast<std::size_t>(expert) * tokens;

    const std::uint8_t* chunks =
        args.records[expert] +
        (static_cast<std::size_t>(tile) * kGateUpKb + kb0) * Codec::kChunkBytes;
    float acc[2][2];
    warp_tile<Codec, kMode>(chunks, kb0, kb1 - kb0, args.x + token0 * kHidden,
                            args.xs + token0 * (kHidden / kSubK), kHidden, tokens, grid, lane, acc);
    store_partial<kMode>(partial[ks][local], acc, lane, tokens);
    __syncthreads();

    // Warp n: token n; lane j: intermediate row 32 blockIdx.x + j (tile j / 8, gate row j % 8 and
    // up row j % 8 + 8).
    if (warp < tokens) {
        const int n   = warp;
        const int rho = lane & 7;
        const int tl  = lane >> 3;
        float gate    = 0.0F;
        float up      = 0.0F;
#pragma unroll
        for (int s = 0; s < kGateUpKSplit; ++s) {
            gate += partial[s][tl][rho * 8 + n];
            up += partial[s][tl][(rho + 8) * 8 + n];
        }
        const float h = clamped_swiglu(gate, up);
        float amax    = fabsf(h);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, off));
        }
        const float scale     = a8_scale(amax);
        const std::size_t row = (token0 + n) * kInter + 32 * blockIdx.x + lane;
        args.hq[row]          = static_cast<std::int8_t>(a8_code(h, scale));
        if (lane == 0) { args.hs[(token0 + n) * (kInter / kSubK) + blockIdx.x] = scale; }
        if (args.debug_h != nullptr) {
            args.debug_gate[row] = gate;
            args.debug_up[row]   = up;
            args.debug_h[row]    = h;
        }
    }
}

template <class Codec, int TMax>
__global__ void __launch_bounds__(32 * kTilesPerCta * kDownKSplit) down_kernel(LayerArgs args) {
    constexpr MmaMode kMode = mma_mode<Codec, TMax>();
    __shared__ __align__(16) typename Codec::GridWord grid[Codec::kGridWords];
    __shared__ float partial[kDownKSplit][kTilesPerCta][kTileRows * 8];
    stage_grid<Codec>(grid, static_cast<const typename Codec::GridWord*>(args.down_grid));
    __syncthreads();

    const int expert         = static_cast<int>(blockIdx.y);
    const int warp           = static_cast<int>(threadIdx.x) >> 5;
    const int lane           = static_cast<int>(threadIdx.x) & 31;
    const int local          = warp % kTilesPerCta;
    const int ks             = warp / kTilesPerCta;
    const int tile           = static_cast<int>(blockIdx.x) * kTilesPerCta + local;
    const int kb0            = ks * kDownKb / kDownKSplit;
    const int kb1            = (ks + 1) * kDownKb / kDownKSplit;
    const int tokens         = args.tokens;
    const std::size_t token0 = static_cast<std::size_t>(expert) * tokens;

    const std::uint8_t* chunks =
        args.records[expert] + args.down_offset +
        (static_cast<std::size_t>(tile) * kDownKb + kb0) * Codec::kChunkBytes;
    float acc[2][2];
    warp_tile<Codec, kMode>(chunks, kb0, kb1 - kb0, args.hq + token0 * kInter,
                            args.hs + token0 * (kInter / kSubK), kInter, tokens, grid, lane, acc);
    store_partial<kMode>(partial[ks][local], acc, lane, tokens);
    __syncthreads();

    constexpr int kRows = kTilesPerCta * kTileRows;
    for (int i = static_cast<int>(threadIdx.x); i < kRows * tokens;
         i += static_cast<int>(blockDim.x)) {
        const int row = i % kRows;
        const int n   = i / kRows;
        float sum     = 0.0F;
#pragma unroll
        for (int s = 0; s < kDownKSplit; ++s) {
            sum += partial[s][row / kTileRows][(row % kTileRows) * 8 + n];
        }
        args.y[(token0 + n) * kHidden + kRows * blockIdx.x + row] = sum * args.weights[token0 + n];
    }
}

// --- Backend ------------------------------------------------------------------------------------

class CudaBackend {
public:
    using Buffer = cuda::DeviceBytes;

    Buffer alloc(std::size_t bytes) { return cuda::device_alloc(bytes); }

    void upload(void* device, const void* host, std::size_t bytes) {
        cuda::check(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice), "upload");
    }

    void download(void* host, const void* device, std::size_t bytes) {
        cuda::check(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost), "download");
    }

    void synchronize() { timer_.synchronize(); }

    template <class GateUp, class Down>
    void launch(const LayerArgs& args, bool gate_up, bool down) {
        cudaStream_t stream = timer_.stream();
        if (gate_up) {
            const dim3 grid(kInter / (kTilesPerCta * 8), args.experts);
            constexpr int kThreads = 32 * kTilesPerCta * kGateUpKSplit;
            if (args.tokens <= 4) {
                gate_up_kernel<GateUp, 4><<<grid, kThreads, 0, stream>>>(args);
            } else {
                gate_up_kernel<GateUp, 8><<<grid, kThreads, 0, stream>>>(args);
            }
            cuda::check(cudaGetLastError(), "gate_up_kernel launch");
        }
        if (down) {
            const dim3 grid(kHidden / (kTilesPerCta * kTileRows), args.experts);
            constexpr int kThreads = 32 * kTilesPerCta * kDownKSplit;
            if (args.tokens <= 4) {
                down_kernel<Down, 4><<<grid, kThreads, 0, stream>>>(args);
            } else {
                down_kernel<Down, 8><<<grid, kThreads, 0, stream>>>(args);
            }
            cuda::check(cudaGetLastError(), "down_kernel launch");
        }
    }

    template <class Body>
    double time_us(int iterations, Body body) {
        return timer_.time_us(iterations, body);
    }

    std::string describe() {
        int device = 0;
        cuda::check(cudaGetDevice(&device), "cudaGetDevice");
        cudaDeviceProp prop{};
        cuda::check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
        return std::string(prop.name) + " (PCI bus " + std::to_string(prop.pciBusID) + "), L2 " +
               std::to_string(prop.l2CacheSize >> 20) + " MB";
    }

private:
    cuda::StreamTimer timer_;
};

} // namespace

int main(int argc, char** argv) {
    try {
        const Options opt(argc, argv);
        cuda::check(cudaSetDevice(static_cast<int>(opt.integer("device", 0))), "cudaSetDevice");
        CudaBackend gpu;
        return run_iq_bench(gpu, argc, argv, 1792.0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
