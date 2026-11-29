// M0.6 IQ expert prototype for the R9700 (gfx1201, wave32): the same layer and record layout as
// iq_experts_sm120.cu (m0_codecs.h), with each lane's groups decoded once per sub-block and then
//   T <= 4  SIMT: per token, v_dot4_i32_iu8 of the decoded bytes with the token's int8
//           activations (two per row), FP32 accumulation per (row, token) with weight scale x
//           activation scale; the four lanes of a quad (one K group each) are summed by DPP;
//   T > 4   iu8 WMMA (16x16x16): the wave writes its decoded 16-row x 32-K sub-block to a
//           double-buffered LDS tile with the rows' scales, then runs the sub-block's two WMMA K
//           steps with the tokens as A (rows) and the weight rows as B (columns). A per-16-scale
//           codec scales each K step (one 16-K half) separately; a per-32 codec accumulates both.
//
// Workgroups mirror the CUDA CTAs: kTilesPerGroup x KSplit waves, gate|up grid (72, E) with KSplit
// 2 and the fused clamped-SwiGLU + A8 epilogue over 32 intermediate rows, down grid (80, E) with
// KSplit 3. Activation scales of the expert's tokens are staged in LDS; the grid table is staged
// in LDS. Record streams use non-temporal loads through global-address-space pointers (flat loads
// would also count on the LDS wait counter).

#include "m0_codecs.h"
#include "m0_host.h"
#include "m0_iq_driver.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

using namespace m0;
using namespace m0::bench;

namespace {

constexpr int kTilesPerGroup = 4;
constexpr int kGateUpKSplit  = 2;
constexpr int kDownKSplit    = 3;
constexpr int kMaxTokens     = 8;
// LDS tile row stride (32 bytes + 8): the 16 rows one half-wave's 8-byte B read touches start at
// banks 10 rho mod 32, all distinct.
constexpr int kTileStride = 40;

void hip_check(hipError_t status, const char* what) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(status));
    }
}

struct DeviceFree {
    // A deleter cannot propagate a failure; a failed free surfaces at the next checked call.
    void operator()(void* p) const { static_cast<void>(hipFree(p)); }
};

using DeviceBytes = std::unique_ptr<void, DeviceFree>;

using GlobalBytes = const __attribute__((address_space(1))) std::uint8_t*;
using V4          = std::uint32_t __attribute__((ext_vector_type(4)));
using V2          = std::uint32_t __attribute__((ext_vector_type(2)));
using WmmaI8      = int __attribute__((ext_vector_type(2)));
using WmmaI32     = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ GlobalBytes global_bytes(const std::uint8_t* p) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr): device allocations are global-address-space
    return reinterpret_cast<GlobalBytes>(reinterpret_cast<std::uintptr_t>(p));
}

// Eight activation bytes through a global-address-space pointer (`offset` in bytes, 8-aligned).
__device__ __forceinline__ uint2 load_activations(const std::int8_t* base, std::size_t offset) {
    const V2 v = *reinterpret_cast<const __attribute__((address_space(1))) V2*>(
        global_bytes(reinterpret_cast<const std::uint8_t*>(base)) + offset);
    return make_uint2(v.x, v.y);
}

struct DeviceLoader {
    GlobalBytes base;

    __device__ U32x4 stream16(int offset) const {
        const V4 v = __builtin_nontemporal_load(
            reinterpret_cast<const __attribute__((address_space(1))) V4*>(base + offset));
        return U32x4{v.x, v.y, v.z, v.w};
    }

    __device__ U32x2 stream8(int offset) const {
        const V2 v = __builtin_nontemporal_load(
            reinterpret_cast<const __attribute__((address_space(1))) V2*>(base + offset));
        return U32x2{v.x, v.y};
    }

    __device__ std::uint32_t word(int offset) const {
        return *reinterpret_cast<const __attribute__((address_space(1))) std::uint32_t*>(base +
                                                                                         offset);
    }
};

// Orders one wave's LDS writes before its later LDS reads by other lanes of the same wave.
__device__ __forceinline__ void wave_lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
}

// Hides a register's value from the optimizer at this point: work derived from it cannot move
// above the point and work feeding it cannot move below (volatile asm keeps program order). The
// WMMA path pins each sub-block's decode, LDS tile and accumulation between such points; without
// them the compiler hoists all eight sub-blocks' decodes and activation loads and spills.
__device__ __forceinline__ void launder(float& value) {
    // NOLINTNEXTLINE(portability-no-assembler): an empty asm with a read-write VGPR operand
    asm volatile("" : "+v"(value));
}

__device__ __forceinline__ void launder(std::uint32_t& value) {
    // NOLINTNEXTLINE(portability-no-assembler): an empty asm with a read-write VGPR operand
    asm volatile("" : "+v"(value));
}

// Lane t' of the lane's quad (DPP quad_perm [t', t', t', t']).
template <int Source>
__device__ __forceinline__ std::uint32_t quad_broadcast(std::uint32_t v) {
    return static_cast<std::uint32_t>(
        __builtin_amdgcn_mov_dpp(static_cast<int>(v), Source * 0x55, 0xF, 0xF, false));
}

// Sum over the four lanes of a quad (DPP quad_perm [1,0,3,2] and [2,3,0,1]).
__device__ __forceinline__ float quad_sum(float v) {
    v += __builtin_bit_cast(
        float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0xB1, 0xF, 0xF, false));
    v += __builtin_bit_cast(
        float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x4E, 0xF, 0xF, false));
    return v;
}

__device__ __forceinline__ int dot4(std::uint32_t a, std::uint32_t b, int c) {
    return __builtin_amdgcn_sudot4(true, static_cast<int>(a), true, static_cast<int>(b), c, false);
}

template <class Codec>
__device__ __forceinline__ typename Codec::QuadScales gather_quad(const typename Codec::Raw& raw) {
    if constexpr (Codec::kQuadScales) {
        const std::uint32_t word     = Codec::scale_word(raw);
        const std::uint32_t words[4] = {quad_broadcast<0>(word), quad_broadcast<1>(word),
                                        quad_broadcast<2>(word), quad_broadcast<3>(word)};
        return Codec::quad_scales(words);
    } else {
        return typename Codec::QuadScales{};
    }
}

template <class Codec>
__device__ __forceinline__ void stage_grid(typename Codec::GridWord* grid, const void* source) {
    constexpr int kWords =
        Codec::kGridWords * static_cast<int>(sizeof(typename Codec::GridWord)) / 4;
    const auto* src = static_cast<const std::uint32_t*>(source);
    auto* dst       = reinterpret_cast<std::uint32_t*>(grid);
    for (int i = static_cast<int>(threadIdx.x); i < kWords; i += static_cast<int>(blockDim.x)) {
        dst[i] = src[i];
    }
}

// Per-wave WMMA scratch: double-buffered sub-block tile [2][16][kTileStride] and row scales
// [2][16][2] (FP32, (row, half)); 16-byte aligned for the 8-byte LDS accesses.
struct alignas(16) WaveScratch {
    std::uint8_t tile[2][kTileRows * kTileStride];
    float scales[2][kTileRows][2];
};

// One wave's share of a tile: `kb_count` chunks from `chunks` (super-blocks kb_first..), against
// activations x [tokens][k_total] and LDS-staged scales xs_lds [kMaxTokens][k_total / 32]. Writes
// partial[rho * 8 + token] for tokens < `tokens`.
template <class Codec, int KTotal>
__device__ __forceinline__ void
wave_tile_simt(const std::uint8_t* chunks_generic, int kb_first, int kb_count, const std::int8_t* x,
               const float (*xs_lds)[KTotal / kSubK], int tokens,
               const typename Codec::GridWord* grid, int lane, float* partial) {
    const int g              = lane >> 2;
    const int t              = lane & 3;
    const int h              = Codec::kScalePer16 ? (t >> 1) : 0;
    const GlobalBytes chunks = global_bytes(chunks_generic);
    float acc[2][4]          = {};
    typename Codec::Raw cur  = Codec::load(DeviceLoader{chunks}, lane);
    for (int q = 0; q < kb_count; ++q) {
        typename Codec::Raw next = cur;
        if (q + 1 < kb_count) {
            next = Codec::load(DeviceLoader{chunks + (q + 1) * Codec::kChunkBytes}, lane);
        }
        const auto quad = gather_quad<Codec>(cur);
        const int kb    = kb_first + q;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            std::uint32_t w[2][2];
            Codec::decode(cur, ib, grid, w);
            const float ws[2] = {Codec::scale(cur, quad, 0, ib, h),
                                 Codec::scale(cur, quad, 1, ib, h)};
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                if (n < tokens) {
                    const uint2 a   = load_activations(x, static_cast<std::size_t>(n) * KTotal +
                                                              kb * kSuperK + kSubK * ib + 8 * t);
                    const float xsv = xs_lds[n][kb * 8 + ib];
                    const int s0    = dot4(w[0][0], a.x, dot4(w[0][1], a.y, 0));
                    const int s1    = dot4(w[1][0], a.x, dot4(w[1][1], a.y, 0));
                    acc[0][n]       = fmaf(static_cast<float>(s0), ws[0] * xsv, acc[0][n]);
                    acc[1][n]       = fmaf(static_cast<float>(s1), ws[1] * xsv, acc[1][n]);
                }
            }
        }
        cur = next;
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float sum = quad_sum(acc[r][n]);
            if (t == 0 && n < tokens) { partial[(g + 8 * r) * 8 + n] = sum; }
        }
    }
}

template <class Codec, int KTotal>
__device__ __forceinline__ void wave_tile_wmma(const std::uint8_t* chunks_generic, int kb_first,
                                               int kb_count, const std::int8_t* x,
                                               const float (*xs_lds)[KTotal / kSubK], int tokens,
                                               const typename Codec::GridWord* grid, int lane,
                                               WaveScratch& scratch, float* partial) {
    const int g              = lane >> 2;
    const int t              = lane & 3;
    const int column         = lane % 16; // A row (token) and B column (tile row)
    const int k_half         = lane / 16; // which eight K of each 16-K step
    const GlobalBytes chunks = global_bytes(chunks_generic);
    const bool a_valid       = column < tokens;
    const std::size_t xa     = static_cast<std::size_t>(a_valid ? column : 0) * KTotal + 8 * k_half;
    float acc[8]             = {};
    typename Codec::Raw cur  = Codec::load(DeviceLoader{chunks}, lane);
    for (int q = 0; q < kb_count; ++q) {
        typename Codec::Raw next = cur;
        if (q + 1 < kb_count) {
            next = Codec::load(DeviceLoader{chunks + (q + 1) * Codec::kChunkBytes}, lane);
        }
        const auto quad = gather_quad<Codec>(cur);
        const int kb    = kb_first + q;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int buf = ib & 1;
            // The sub-block starts after the previous one's accumulation (acc laundered there):
            // its activation offset and the raw words it decodes are tied to that point.
            std::uint32_t koff_base = static_cast<std::uint32_t>(kb * kSuperK + kSubK * ib);
            launder(koff_base);
            std::uint32_t w[2][2];
            Codec::decode(cur, ib, grid, w);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                *reinterpret_cast<uint2*>(scratch.tile[buf] + (g + 8 * r) * kTileStride + 8 * t) =
                    make_uint2(w[r][0], w[r][1]);
                if (t == 0) {
                    scratch.scales[buf][g + 8 * r][0] = Codec::scale(cur, quad, r, ib, 0);
                    scratch.scales[buf][g + 8 * r][1] = Codec::scale(cur, quad, r, ib, 1);
                }
            }
            wave_lds_sync();
            WmmaI32 sum{};
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int koff = 16 * s;
                uint2 a        = make_uint2(0, 0);
                if (a_valid) { a = load_activations(x, xa + koff_base + koff); }
                const uint2 b = *reinterpret_cast<const uint2*>(
                    scratch.tile[buf] + column * kTileStride + koff + 8 * k_half);
                const WmmaI8 av{static_cast<int>(a.x), static_cast<int>(a.y)};
                const WmmaI8 bv{static_cast<int>(b.x), static_cast<int>(b.y)};
                if constexpr (Codec::kScalePer16) {
                    const WmmaI32 d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, av, true, bv, WmmaI32{}, false);
                    const float ws = scratch.scales[buf][column][s];
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        const int token = 8 * k_half + v;
                        const float xsv = token < tokens ? xs_lds[token][kb * 8 + ib] : 0.0F;
                        acc[v]          = fmaf(static_cast<float>(d[v]), ws * xsv, acc[v]);
                    }
                } else {
                    sum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, sum,
                                                                           false);
                }
            }
            if constexpr (!Codec::kScalePer16) {
                const float ws = scratch.scales[buf][column][0];
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int token = 8 * k_half + v;
                    const float xsv = token < tokens ? xs_lds[token][kb * 8 + ib] : 0.0F;
                    acc[v]          = fmaf(static_cast<float>(sum[v]), ws * xsv, acc[v]);
                }
            }
#pragma unroll
            for (int v = 0; v < 8; ++v) { launder(acc[v]); }
        }
        cur = next;
    }
    // Lanes 0..15 hold tile row `column` for tokens 0..7.
    if (k_half == 0) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            if (v < tokens) { partial[column * 8 + v] = acc[v]; }
        }
    }
}

template <class Codec, int KTotal, bool Wmma>
__device__ __forceinline__ void
wave_tile(const std::uint8_t* chunks, int kb_first, int kb_count, const std::int8_t* x,
          const float (*xs_lds)[KTotal / kSubK], int tokens, const typename Codec::GridWord* grid,
          int lane, WaveScratch& scratch, float* partial) {
    if constexpr (Wmma) {
        wave_tile_wmma<Codec, KTotal>(chunks, kb_first, kb_count, x, xs_lds, tokens, grid, lane,
                                      scratch, partial);
    } else {
        wave_tile_simt<Codec, KTotal>(chunks, kb_first, kb_count, x, xs_lds, tokens, grid, lane,
                                      partial);
    }
}

// Stages xs [tokens][Groups] of the expert into LDS.
template <int Groups>
__device__ __forceinline__ void stage_scales(float (*xs_lds)[Groups], const float* xs, int tokens) {
    for (int i = static_cast<int>(threadIdx.x); i < tokens * Groups;
         i += static_cast<int>(blockDim.x)) {
        xs_lds[i / Groups][i % Groups] = xs[i];
    }
}

template <class Codec, bool Wmma>
__global__ void __launch_bounds__(32 * kTilesPerGroup * kGateUpKSplit)
    gate_up_kernel(LayerArgs args) {
    constexpr int kWaves = kTilesPerGroup * kGateUpKSplit;
    __shared__ typename Codec::GridWord grid[Codec::kGridWords];
    __shared__ float xs_lds[kMaxTokens][kHidden / kSubK];
    __shared__ float partial[kGateUpKSplit][kTilesPerGroup][kTileRows * 8];
    __shared__ WaveScratch scratch[Wmma ? kWaves : 1];

    const int expert         = static_cast<int>(blockIdx.y);
    const int tokens         = args.tokens;
    const std::size_t token0 = static_cast<std::size_t>(expert) * tokens;
    stage_grid<Codec>(grid, args.gate_up_grid);
    stage_scales<kHidden / kSubK>(xs_lds, args.xs + token0 * (kHidden / kSubK), tokens);
    __syncthreads();

    const int wave  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int local = wave % kTilesPerGroup;
    const int ks    = wave / kTilesPerGroup;
    const int tile  = static_cast<int>(blockIdx.x) * kTilesPerGroup + local;
    const int kb0   = ks * kGateUpKb / kGateUpKSplit;
    const int kb1   = (ks + 1) * kGateUpKb / kGateUpKSplit;
    const std::uint8_t* chunks =
        args.records[expert] +
        (static_cast<std::size_t>(tile) * kGateUpKb + kb0) * Codec::kChunkBytes;
    wave_tile<Codec, kHidden, Wmma>(chunks, kb0, kb1 - kb0, args.x + token0 * kHidden, xs_lds,
                                    tokens, grid, lane, scratch[Wmma ? wave : 0],
                                    partial[ks][local]);
    __syncthreads();

    // Wave n: token n; lane j: intermediate row 32 blockIdx.x + j.
    if (wave < tokens) {
        const int n   = wave;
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
        for (int off = 16; off > 0; off >>= 1) { amax = fmaxf(amax, __shfl_xor(amax, off, 32)); }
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

template <class Codec, bool Wmma>
__global__ void __launch_bounds__(32 * kTilesPerGroup * kDownKSplit) down_kernel(LayerArgs args) {
    constexpr int kWaves = kTilesPerGroup * kDownKSplit;
    __shared__ typename Codec::GridWord grid[Codec::kGridWords];
    __shared__ float xs_lds[kMaxTokens][kInter / kSubK];
    __shared__ float partial[kDownKSplit][kTilesPerGroup][kTileRows * 8];
    __shared__ WaveScratch scratch[Wmma ? kWaves : 1];

    const int expert         = static_cast<int>(blockIdx.y);
    const int tokens         = args.tokens;
    const std::size_t token0 = static_cast<std::size_t>(expert) * tokens;
    stage_grid<Codec>(grid, args.down_grid);
    stage_scales<kInter / kSubK>(xs_lds, args.hs + token0 * (kInter / kSubK), tokens);
    __syncthreads();

    const int wave  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int local = wave % kTilesPerGroup;
    const int ks    = wave / kTilesPerGroup;
    const int tile  = static_cast<int>(blockIdx.x) * kTilesPerGroup + local;
    const int kb0   = ks * kDownKb / kDownKSplit;
    const int kb1   = (ks + 1) * kDownKb / kDownKSplit;
    const std::uint8_t* chunks =
        args.records[expert] + args.down_offset +
        (static_cast<std::size_t>(tile) * kDownKb + kb0) * Codec::kChunkBytes;
    wave_tile<Codec, kInter, Wmma>(chunks, kb0, kb1 - kb0, args.hq + token0 * kInter, xs_lds,
                                   tokens, grid, lane, scratch[Wmma ? wave : 0],
                                   partial[ks][local]);
    __syncthreads();

    constexpr int kRows = kTilesPerGroup * kTileRows;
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

class HipBackend {
public:
    using Buffer = DeviceBytes;

    HipBackend() {
        hip_check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "hipStreamCreate");
        hip_check(hipEventCreate(&start_), "hipEventCreate");
        hip_check(hipEventCreate(&stop_), "hipEventCreate");
    }

    HipBackend(const HipBackend&)            = delete;
    HipBackend& operator=(const HipBackend&) = delete;

    ~HipBackend() {
        static_cast<void>(hipEventDestroy(start_));
        static_cast<void>(hipEventDestroy(stop_));
        static_cast<void>(hipStreamDestroy(stream_));
    }

    Buffer alloc(std::size_t bytes) {
        void* p = nullptr;
        hip_check(hipMalloc(&p, bytes), "hipMalloc");
        return Buffer(p);
    }

    void upload(void* device, const void* host, std::size_t bytes) {
        hip_check(hipMemcpy(device, host, bytes, hipMemcpyHostToDevice), "upload");
    }

    void download(void* host, const void* device, std::size_t bytes) {
        hip_check(hipMemcpy(host, device, bytes, hipMemcpyDeviceToHost), "download");
    }

    void synchronize() { hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize"); }

    template <class GateUp, class Down>
    void launch(const LayerArgs& args, bool gate_up, bool down) {
        if (gate_up) {
            const dim3 grid(kInter / (kTilesPerGroup * 8), args.experts);
            constexpr int kThreads = 32 * kTilesPerGroup * kGateUpKSplit;
            if (args.tokens <= 4) {
                gate_up_kernel<GateUp, false><<<grid, kThreads, 0, stream_>>>(args);
            } else {
                gate_up_kernel<GateUp, true><<<grid, kThreads, 0, stream_>>>(args);
            }
            hip_check(hipGetLastError(), "gate_up_kernel launch");
        }
        if (down) {
            const dim3 grid(kHidden / (kTilesPerGroup * kTileRows), args.experts);
            constexpr int kThreads = 32 * kTilesPerGroup * kDownKSplit;
            if (args.tokens <= 4) {
                down_kernel<Down, false><<<grid, kThreads, 0, stream_>>>(args);
            } else {
                down_kernel<Down, true><<<grid, kThreads, 0, stream_>>>(args);
            }
            hip_check(hipGetLastError(), "down_kernel launch");
        }
    }

    template <class Body>
    double time_us(int iterations, Body body) {
        hip_check(hipEventRecord(start_, stream_), "hipEventRecord");
        for (int i = 0; i < iterations; ++i) { body(); }
        hip_check(hipEventRecord(stop_, stream_), "hipEventRecord");
        hip_check(hipEventSynchronize(stop_), "hipEventSynchronize");
        float ms = 0.0F;
        hip_check(hipEventElapsedTime(&ms, start_, stop_), "hipEventElapsedTime");
        return 1000.0 * ms / iterations;
    }

    std::string describe() {
        int device = 0;
        hip_check(hipGetDevice(&device), "hipGetDevice");
        hipDeviceProp_t prop{};
        hip_check(hipGetDeviceProperties(&prop, device), "hipGetDeviceProperties");
        return std::string(prop.name) + " (" + prop.gcnArchName + ", PCI bus " +
               std::to_string(prop.pciBusID) + "), L2 " + std::to_string(prop.l2CacheSize >> 20) +
               " MB, warp " + std::to_string(prop.warpSize);
    }

private:
    hipStream_t stream_{};
    hipEvent_t start_{};
    hipEvent_t stop_{};
};

} // namespace

int main(int argc, char** argv) {
    try {
        // --device N, or the first gfx1201 device (the host may expose other AMD GPUs).
        const Options opt(argc, argv);
        int device = static_cast<int>(opt.integer("device", -1));
        if (device < 0) {
            int count = 0;
            hip_check(hipGetDeviceCount(&count), "hipGetDeviceCount");
            for (int i = 0; i < count && device < 0; ++i) {
                hipDeviceProp_t prop{};
                hip_check(hipGetDeviceProperties(&prop, i), "hipGetDeviceProperties");
                if (std::string(prop.gcnArchName).rfind("gfx1201", 0) == 0) { device = i; }
            }
            if (device < 0) { throw std::runtime_error("no gfx1201 device"); }
        }
        hip_check(hipSetDevice(device), "hipSetDevice");
        HipBackend gpu;
        return run_iq_bench(gpu, argc, argv, 640.0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
