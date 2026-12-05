// Performance bench for gdn_gating at the Qwen3.8-27B Gated DeltaNet gate
// shape ([48,T]), or for gdn_gating_packed at H registered heads (--packed 48 for
// Qwen3.8-Flash-Next, --packed 32 for Qwen4-35B-A3B). This binary is the ncu/nsys
// target; the GB/s it prints is informational only -- the gate is ncu sustained
// DRAM % (see docs/op-development.md §8).
//   ./ninfer_gdn_gating_bench [--decode] [--prefill] [--packed 48|32]   (default: both)
#include "ninfer/ops/gdn_gating.h"
#include "ninfer_bench_common.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::bench;

static DeviceBuffer make_f32(std::size_t n, std::uint32_t seed) {
    std::vector<float> h(n);
    std::uint32_t state = seed;
    for (std::size_t i = 0; i < n; ++i) {
        state         = state * 1664525u + 1013904223u;
        const float u = static_cast<float>((state >> 8) & 0x00ffffffu) * (1.0f / 16777216.0f);
        h[i]          = 2.0f * u - 1.0f;
    }
    DeviceBuffer d(n * sizeof(float));
    cudaMemcpy(d.p, h.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    return d;
}

static void run(int t, const char* tag) {
    constexpr int kHeads = 48;
    const auto n         = static_cast<std::size_t>(kHeads) * static_cast<std::size_t>(t);

    DeviceBuffer a       = make_bf16(n);
    DeviceBuffer b       = make_bf16(n);
    DeviceBuffer A_log   = make_f32(kHeads, 0x1234abcdU);
    DeviceBuffer dt_bias = make_f32(kHeads, 0x9876fedcU);
    DeviceBuffer g       = make_zeros(n * sizeof(float));
    DeviceBuffer beta    = make_zeros(n * sizeof(float));

    Tensor ta(a.p, DType::BF16, {kHeads, t});
    Tensor tb(b.p, DType::BF16, {kHeads, t});
    Tensor tA_log(A_log.p, DType::FP32, {kHeads});
    Tensor tdt_bias(dt_bias.p, DType::FP32, {kHeads});
    Tensor tg(g.p, DType::FP32, {kHeads, t});
    Tensor tbeta(beta.p, DType::FP32, {kHeads, t});

    // Dominant HBM traffic per task: read a,b BF16 plus write g,beta FP32.
    // The tiny 48-element A_log/dt_bias vectors are intentionally excluded.
    const double bytes = 2.0 * static_cast<double>(kHeads) * static_cast<double>(t) * 2.0 +
                         2.0 * static_cast<double>(kHeads) * static_cast<double>(t) * 4.0;
    const Result r     = bench_loop(
        [&](cudaStream_t s) { ops::gdn_gating(ta, tb, tA_log, tdt_bias, tg, tbeta, s); }, bytes);
    print_result(tag, r);
}

// The packed FP32 [2H,T] form; traffic is the FP32 a|b read plus the FP32 g/beta write.
static void run_packed(int heads, int t, const char* tag) {
    const auto n         = static_cast<std::size_t>(heads) * static_cast<std::size_t>(t);
    DeviceBuffer ab      = make_f32(2 * n, 0x2468aceU);
    DeviceBuffer A_log   = make_f32(static_cast<std::size_t>(heads), 0x1234abcdU);
    DeviceBuffer dt_bias = make_f32(static_cast<std::size_t>(heads), 0x9876fedcU);
    DeviceBuffer g       = make_zeros(n * sizeof(float));
    DeviceBuffer beta    = make_zeros(n * sizeof(float));
    Tensor tab(ab.p, DType::FP32, {2 * heads, t});
    Tensor tA_log(A_log.p, DType::FP32, {heads});
    Tensor tdt_bias(dt_bias.p, DType::FP32, {heads});
    Tensor tg(g.p, DType::FP32, {heads, t});
    Tensor tbeta(beta.p, DType::FP32, {heads, t});
    const double bytes = 4.0 * static_cast<double>(n) * 4.0;
    const Result r     = bench_loop(
        [&](cudaStream_t s) { ops::gdn_gating_packed(tab, tA_log, tdt_bias, tg, tbeta, s); },
        bytes);
    print_result(tag, r);
}

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 0;
    }

    bool prefill = false, decode = false;
    int packed_heads = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--prefill")) {
            prefill = true;
        } else if (!std::strcmp(argv[i], "--decode")) {
            decode = true;
        } else if (!std::strcmp(argv[i], "--packed") && i + 1 < argc) {
            const char* heads = argv[++i];
            if (!std::strcmp(heads, "48")) {
                packed_heads = ops::kFlashNextGdnGatingHeads;
            } else if (!std::strcmp(heads, "32")) {
                packed_heads = ops::kQwen4GdnGatingHeads;
            } else {
                std::fprintf(stderr, "--packed expects 48 or 32\n");
                return 2;
            }
        }
    }
    if (!prefill && !decode) { prefill = decode = true; }

    if (packed_heads != 0) {
        const std::string decode_tag =
            "gdn_gating_packed decode  H=" + std::to_string(packed_heads);
        const std::string prefill_tag =
            "gdn_gating_packed prefill H=" + std::to_string(packed_heads);
        if (decode) run_packed(packed_heads, 1, decode_tag.c_str());
        if (prefill) run_packed(packed_heads, 4096, prefill_tag.c_str());
        return 0;
    }
    if (decode) run(1, "gdn_gating decode  [48,1]");
    if (prefill) run(4096, "gdn_gating prefill [48,4096]");
    return 0;
}
