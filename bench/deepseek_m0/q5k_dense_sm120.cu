// M0.6 dense Q5_K prototype for the RTX 5090 (sm_120a): y[t][n] = sum_k W[n][k] x[t][k] with
// GGUF Q5_K weights in their row-major super-blocks (no relayout, plan §2.2) and int8 activations
// per 32 (A8), at T = 1 and 6 tokens, on the model's dense Q5_K shapes.
//
// Kernel. One CTA of KSplit warps per 16-row tile; warp ks takes super-blocks [ks KB / KSplit,
// (ks + 1) KB / KSplit). Lane (g, t) loads, per super-block, the 16-byte head, qh bytes 8 t..+7
// and qs bytes 32 c + 8 t..+7 (c = 0..3) of rows g and g + 8 (one super-block of register
// prefetch), decodes q in [0, 31] of sub-block j into the m16n8k32 A fragment (the K permutation
// of m0_codecs.h), and accumulates
//   acc += float(sum_k q a) (d sc) s_a - (dmin m) (s_a sum_k a)
// per sub-block, where s_a sum_k a is the quantizer's per-group sum (Activations::sum). The K split
// is reduced in shared memory; KSplit is set per shape from a sweep (--ksplit overrides it).
// Grouped tensors (attn_output_a: 8 groups of 1024 rows x 4096 K) read group (row / group_rows)'s K
// slice of x. A launch may cover two tensors with the same K stacked along N (the shared expert's
// gate and up).
//
// Bench. Each shape is replicated over a pool of copies larger than the L2 and cycled; rates count
// weight bytes. Unless --no-check is given, the bench compares rows [0, 2048) and the last 512 rows
// of every shape against the FP64 reference (m0_host.h).

#include "m0_bench.h"
#include "m0_codecs.h"
#include "m0_cuda.cuh"
#include "m0_host.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace m0;
using namespace m0::bench;
using m0::cuda::as;
using m0::cuda::DeviceBytes;
using m0::cuda::device_alloc;
using m0::cuda::DeviceLoader;
using m0::cuda::mma_s8;

namespace {

struct Q5kArgs {
    // Two row-major Q5_K tensors (blocks [rows][K / 256]) stacked along N: rows [0, split_rows)
    // from `weights`, rows [split_rows, N) from `weights_high` (a single tensor: split_rows = N).
    const std::uint8_t* weights;
    const std::uint8_t* weights_high;
    int split_rows; // a multiple of 16
    int k;          // K of one group
    int n;
    int group_rows;       // rows per group (N for an ungrouped tensor)
    const std::int8_t* x; // [T][groups K]
    const float* xs;      // [T][groups K / 32]
    const float* xsum;    // [T][groups K / 32]
    float* y;             // [T][N]
    int tokens;
};

template <int KSplit>
__global__ void __launch_bounds__(32 * KSplit) q5k_kernel(Q5kArgs a) {
    __shared__ float partial[KSplit][kTileRows * 8];
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int g                 = lane >> 2;
    const int t                 = lane & 3;
    const int kb_total          = a.k / kSuperK;
    const int kb0               = warp * kb_total / KSplit;
    const int kb1               = (warp + 1) * kb_total / KSplit;
    const int row0              = static_cast<int>(blockIdx.x) * kTileRows;
    const int group             = row0 / a.group_rows;
    const int groups            = a.n / a.group_rows;
    const int x_stride          = groups * a.k;     // int8 per token
    const int s_stride          = x_stride / kSubK; // scales per token
    const int x_offset          = group * a.k;
    const std::size_t row_bytes = static_cast<std::size_t>(kb_total) * Q5k::kBlockBytes;
    const std::uint8_t* tensor  = row0 < a.split_rows ? a.weights : a.weights_high;
    const int tensor_row0       = row0 < a.split_rows ? row0 : row0 - a.split_rows;
    const std::uint8_t* rows[2] = {tensor + static_cast<std::size_t>(tensor_row0 + g) * row_bytes,
                                   tensor +
                                       static_cast<std::size_t>(tensor_row0 + g + 8) * row_bytes};
    const int d_token[2]        = {2 * t, 2 * t + 1};

    float acc[2][2] = {};
    Q5k::RowRaw cur[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        cur[r] = Q5k::load_row(DeviceLoader{rows[r]}, kb0 * Q5k::kBlockBytes, t);
    }
    for (int kb = kb0; kb < kb1; ++kb) {
        Q5k::RowRaw next[2] = {cur[0], cur[1]};
        if (kb + 1 < kb1) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                next[r] = Q5k::load_row(DeviceLoader{rows[r]}, (kb + 1) * Q5k::kBlockBytes, t);
            }
        }
        float xsv[2][8];
        float sumv[2][8];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (d_token[j] < a.tokens) {
                const std::size_t base =
                    static_cast<std::size_t>(d_token[j]) * s_stride + x_offset / kSubK + kb * 8;
                const auto* ps  = reinterpret_cast<const float4*>(a.xs + base);
                const auto* pm  = reinterpret_cast<const float4*>(a.xsum + base);
                const float4 s0 = __ldg(ps), s1 = __ldg(ps + 1), m0v = __ldg(pm),
                             m1v = __ldg(pm + 1);
                xsv[j][0]        = s0.x;
                xsv[j][1]        = s0.y;
                xsv[j][2]        = s0.z;
                xsv[j][3]        = s0.w;
                xsv[j][4]        = s1.x;
                xsv[j][5]        = s1.y;
                xsv[j][6]        = s1.z;
                xsv[j][7]        = s1.w;
                sumv[j][0]       = m0v.x;
                sumv[j][1]       = m0v.y;
                sumv[j][2]       = m0v.z;
                sumv[j][3]       = m0v.w;
                sumv[j][4]       = m1v.x;
                sumv[j][5]       = m1v.y;
                sumv[j][6]       = m1v.z;
                sumv[j][7]       = m1v.w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) { xsv[j][i] = sumv[j][i] = 0.0F; }
            }
        }
        const bool b_load = g < a.tokens;
        const std::int8_t* xk =
            a.x + static_cast<std::size_t>(g) * x_stride + x_offset + kb * kSuperK + 8 * t;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            std::uint32_t w0[2];
            std::uint32_t w1[2];
            Q5k::decode(cur[0], j, w0);
            Q5k::decode(cur[1], j, w1);
            uint2 act = make_uint2(0, 0);
            if (b_load) { act = __ldg(reinterpret_cast<const uint2*>(xk + kSubK * j)); }
            int c[4] = {0, 0, 0, 0};
            mma_s8(c, w0[0], w1[0], w0[1], w1[1], act.x, act.y);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float dsc = 0.0F;
                float dm  = 0.0F;
                Q5k::scales(cur[r], j, dsc, dm);
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    acc[r][jj] =
                        fmaf(static_cast<float>(c[2 * r + jj]), dsc * xsv[jj][j], acc[r][jj]);
                    acc[r][jj] = fmaf(-dm, sumv[jj][j], acc[r][jj]);
                }
            }
        }
        cur[0] = next[0];
        cur[1] = next[1];
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            if (d_token[jj] < a.tokens) {
                partial[warp][(g + 8 * r) * 8 + d_token[jj]] = acc[r][jj];
            }
        }
    }
    __syncthreads();
    for (int i = static_cast<int>(threadIdx.x); i < kTileRows * a.tokens;
         i += static_cast<int>(blockDim.x)) {
        const int rho = i % kTileRows;
        const int n   = i / kTileRows;
        float sum     = 0.0F;
#pragma unroll
        for (int s = 0; s < KSplit; ++s) { sum += partial[s][rho * 8 + n]; }
        a.y[static_cast<std::size_t>(n) * a.n + row0 + rho] = sum;
    }
}

struct Shape {
    const char* name;
    int k;
    int n;
    int group_rows;
    int layer_count; // occurrences in one decode step (40 layers; 2 for engram_kv; 1 for the head)
    int split_rows;  // rows of the first of two stacked tensors (n for a single tensor)
    int ksplit;      // warps per CTA along K (the fastest of the M0 sweep over 1..10 at T = 1, 6)
};

// The model's dense Q5_K tensors (formats README §1.2); token_embd is a row gather, not a GEMV.
// The shared expert's gate and up GEMVs read the same activations and run as one launch over
// both tensors (2 x 2304 rows): separately each has 144 tiles for 170 SMs.
const Shape kShapes[] = {
    {"attn_q_b", 1280, 32768, 32768, 40, 32768, 5},
    {"attn_output_a", 4096, 8192, 1024, 40, 8192, 8},
    {"attn_output_b", 8192, 5120, 5120, 40, 5120, 8},
    {"shexp_gate_up", 5120, 4608, 4608, 40, 2304, 3},
    {"shexp_down", 2304, 5120, 5120, 40, 5120, 3},
    {"engram_kv", 6144, 25600, 25600, 2, 25600, 2},
    {"output", 5120, 129280, 129280, 1, 129280, 1},
};

template <int KSplit>
void launch_ksplit(int tiles, cudaStream_t stream, const Q5kArgs& a) {
    q5k_kernel<KSplit><<<tiles, 32 * KSplit, 0, stream>>>(a);
}

void launch(int ksplit, int tiles, cudaStream_t stream, const Q5kArgs& a) {
    switch (ksplit) {
    case 1:
        launch_ksplit<1>(tiles, stream, a);
        break;
    case 2:
        launch_ksplit<2>(tiles, stream, a);
        break;
    case 3:
        launch_ksplit<3>(tiles, stream, a);
        break;
    case 4:
        launch_ksplit<4>(tiles, stream, a);
        break;
    case 5:
        launch_ksplit<5>(tiles, stream, a);
        break;
    case 6:
        launch_ksplit<6>(tiles, stream, a);
        break;
    case 8:
        launch_ksplit<8>(tiles, stream, a);
        break;
    case 9:
        launch_ksplit<9>(tiles, stream, a);
        break;
    case 10:
        launch_ksplit<10>(tiles, stream, a);
        break;
    default:
        throw std::invalid_argument("--ksplit: 1, 2, 3, 4, 5, 6, 8, 9 or 10");
    }
    cuda::check(cudaGetLastError(), "q5k_kernel launch");
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options opt(argc, argv);
        if (opt.flag("help")) {
            std::printf(
                "usage: %s [--tokens 1,6] [--shapes all|name,...] [--ksplit 0 (auto)|1..10]\n"
                "          [--pool-mb 512] [--iterations 50] [--repeats 5] [--peak-gbps 1792]\n"
                "          [--no-check] [--seed N] [--device 0]\n",
                argv[0]);
            return 0;
        }
        const int device = static_cast<int>(opt.integer("device", 0));
        cuda::check(cudaSetDevice(device), "cudaSetDevice");
        const double peak       = opt.real("peak-gbps", 1792.0);
        const auto pool_bytes   = static_cast<std::size_t>(opt.integer("pool-mb", 512)) << 20;
        const int iterations    = static_cast<int>(opt.integer("iterations", 50));
        const int repeats       = static_cast<int>(opt.integer("repeats", 5));
        const int ksplit_option = static_cast<int>(opt.integer("ksplit", 0));
        const bool check        = !opt.flag("no-check");
        const std::string shape_filter      = opt.text("shapes", "all");
        const std::vector<int> token_counts = opt.integers("tokens", {1, 6});
        std::mt19937_64 rng(static_cast<std::uint64_t>(opt.integer("seed", 20261129)));
        cuda::StreamTimer timer;
        cudaStream_t stream = timer.stream();

        bool checks_ok = true;

        struct Total {
            double bytes = 0.0;
            double us    = 0.0;
        };

        std::vector<Total> step(token_counts.size());
        std::printf("Q5_K dense, peak %.0f GB/s\n", peak);
        for (const Shape& s : kShapes) {
            if (shape_filter != "all" &&
                ("," + shape_filter + ",").find("," + std::string(s.name) + ",") ==
                    std::string::npos) {
                continue;
            }
            const int kb            = s.k / kSuperK;
            const int groups        = s.n / s.group_rows;
            const std::size_t bytes = static_cast<std::size_t>(s.n) * kb * Q5k::kBlockBytes;
            const int copies =
                static_cast<int>(std::max<std::size_t>(2, (pool_bytes + bytes - 1) / bytes));
            const int ksplit = ksplit_option > 0 ? ksplit_option : s.ksplit;
            // A base of up to 4096 distinct rows, replicated over all rows and copies.
            const int base_rows             = std::min(s.n, 4096);
            const GgufMatrix<BlockQ5K> base = random_matrix<BlockQ5K>(base_rows, kb, rng);
            const DeviceBytes pool          = device_alloc(bytes * copies);
            for (int c = 0; c < copies; ++c) {
                for (int r0 = 0; r0 < s.n; r0 += base_rows) {
                    const std::size_t rows =
                        static_cast<std::size_t>(std::min(base_rows, s.n - r0));
                    cuda::check(cudaMemcpy(as<std::uint8_t>(pool) + bytes * c +
                                               static_cast<std::size_t>(r0) * kb * Q5k::kBlockBytes,
                                           base.blocks.data(), rows * kb * Q5k::kBlockBytes,
                                           cudaMemcpyHostToDevice),
                                "upload weights");
                }
            }
            std::printf("\n%-14s K=%5d N=%6d groups=%d  %7.1f MB, %d copies, KSplit %d\n", s.name,
                        s.k, s.n, groups, bytes / 1e6, copies, ksplit);
            for (std::size_t ti = 0; ti < token_counts.size(); ++ti) {
                const int tokens = token_counts[ti];
                if (tokens < 1 || tokens > 8) { throw std::invalid_argument("--tokens: 1..8"); }
                const Activations x      = random_activations(tokens, groups * s.k, rng);
                const DeviceBytes d_x    = device_alloc(x.code.size());
                const DeviceBytes d_xs   = device_alloc(x.scale.size() * sizeof(float));
                const DeviceBytes d_xsum = device_alloc(x.sum.size() * sizeof(float));
                const DeviceBytes d_y =
                    device_alloc(static_cast<std::size_t>(tokens) * s.n * sizeof(float));
                cuda::check(
                    cudaMemcpy(d_x.get(), x.code.data(), x.code.size(), cudaMemcpyHostToDevice),
                    "x");
                cuda::check(cudaMemcpy(d_xs.get(), x.scale.data(), x.scale.size() * sizeof(float),
                                       cudaMemcpyHostToDevice),
                            "xs");
                cuda::check(cudaMemcpy(d_xsum.get(), x.sum.data(), x.sum.size() * sizeof(float),
                                       cudaMemcpyHostToDevice),
                            "xsum");
                const auto args = [&](int copy) {
                    const std::uint8_t* tensor = as<std::uint8_t>(pool) + bytes * (copy % copies);
                    return Q5kArgs{tensor,
                                   tensor + static_cast<std::size_t>(s.split_rows) * kb *
                                                Q5k::kBlockBytes,
                                   s.split_rows,
                                   s.k,
                                   s.n,
                                   s.group_rows,
                                   as<std::int8_t>(d_x),
                                   as<float>(d_xs),
                                   as<float>(d_xsum),
                                   as<float>(d_y),
                                   tokens};
                };
                if (check) {
                    launch(ksplit, s.n / kTileRows, stream, args(0));
                    timer.synchronize();
                    std::vector<float> y(static_cast<std::size_t>(tokens) * s.n);
                    cuda::check(cudaMemcpy(y.data(), d_y.get(), y.size() * sizeof(float),
                                           cudaMemcpyDeviceToHost),
                                "y");
                    // Checked rows: [0, 2048) and the last 512, per group of the tensor.
                    std::vector<int> rows;
                    for (int r = 0; r < s.n; ++r) {
                        if (r < 2048 || r >= s.n - 512) { rows.push_back(r); }
                    }
                    VerdictSet set;
                    for (int gi = 0; gi < groups; ++gi) {
                        std::vector<int> group_rows;
                        for (const int r : rows) {
                            if (r / s.group_rows == gi) { group_rows.push_back(r); }
                        }
                        if (group_rows.empty()) { continue; }
                        GgufMatrix<BlockQ5K> sub{static_cast<int>(group_rows.size()), kb, {}};
                        for (const int r : group_rows) {
                            const auto first = base.blocks.begin() +
                                               static_cast<std::ptrdiff_t>(r % base_rows) * kb;
                            sub.blocks.insert(sub.blocks.end(), first, first + kb);
                        }
                        Activations xg{tokens, s.k, {}, {}, {}};
                        for (int t = 0; t < tokens; ++t) {
                            const auto c0 = x.code.begin() +
                                            static_cast<std::ptrdiff_t>(t) * groups * s.k +
                                            gi * s.k;
                            xg.code.insert(xg.code.end(), c0, c0 + s.k);
                            const auto s0 =
                                x.scale.begin() +
                                static_cast<std::ptrdiff_t>(t) * groups * (s.k / kSubK) +
                                gi * (s.k / kSubK);
                            xg.scale.insert(xg.scale.end(), s0, s0 + s.k / kSubK);
                        }
                        xg.fill_sums();
                        const std::vector<float> w    = dequantize(sub);
                        const std::vector<float> mags = q5k_magnitudes(sub);
                        const DotReference ref        = reference_dot(w, sub.rows, s.k, xg, &mags);
                        std::vector<float> got(static_cast<std::size_t>(tokens) * sub.rows);
                        for (int t = 0; t < tokens; ++t) {
                            for (std::size_t i = 0; i < group_rows.size(); ++i) {
                                got[static_cast<std::size_t>(t) * sub.rows + i] =
                                    y[static_cast<std::size_t>(t) * s.n + group_rows[i]];
                            }
                        }
                        set.add(check_dot(
                            std::string("Q5_K ") + s.name + " T=" + std::to_string(tokens),
                            got.data(), ref, fp32_accumulation_tolerance(2 * s.k / kSubK)));
                    }
                    checks_ok = set.print() && checks_ok;
                }
                for (int i = 0; i < 10; ++i) { launch(ksplit, s.n / kTileRows, stream, args(i)); }
                std::vector<double> samples;
                samples.reserve(static_cast<std::size_t>(repeats));
                int copy = 0;
                for (int rep = 0; rep < repeats; ++rep) {
                    samples.push_back(timer.time_us(iterations, [&]() {
                        launch(ksplit, s.n / kTileRows, stream, args(copy++));
                    }));
                }
                const double us   = median(samples);
                const double gbps = static_cast<double>(bytes) / (us * 1e3);
                std::printf("  T=%d  %8.2f us  %7.1f GB/s  %5.1f%% of peak %s\n", tokens, us, gbps,
                            100.0 * gbps / peak, gbps >= 0.70 * peak ? "" : "(below 70%)");
                step[ti].bytes += static_cast<double>(bytes) * s.layer_count;
                step[ti].us += us * s.layer_count;
            }
        }
        std::printf("\nExit criterion 4 (Q5_K): >= 70%% of %.0f GB/s at T=1 and T=6, over one "
                    "decode step's Q5_K "
                    "GEMVs (bytes-weighted)\n",
                    peak);
        bool rates_ok = true;
        for (std::size_t ti = 0; ti < token_counts.size(); ++ti) {
            if (step[ti].us <= 0.0) { continue; }
            const double frac = step[ti].bytes / (step[ti].us * 1e3) / peak;
            const bool ok     = frac >= 0.70;
            rates_ok          = rates_ok && ok;
            std::printf("  T=%d  %.2f GB in %.1f us: %5.1f%% of peak -> %s\n", token_counts[ti],
                        step[ti].bytes / 1e9, step[ti].us, 100.0 * frac, ok ? "PASS" : "FAIL");
        }
        std::printf("checks %s; exit criterion %s\n",
                    check ? (checks_ok ? "PASS" : "FAIL") : "skipped",
                    rates_ok ? "met" : "not met");
        return checks_ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
