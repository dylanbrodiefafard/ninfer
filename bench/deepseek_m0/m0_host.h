#pragma once

// Host side of the M0.6 prototypes: synthetic GGUF codes, the record packer (m0_codecs.h layout),
// the independent dequantize-then-dot reference with its acceptance criteria, and the CPU
// emulation of the sm_120a and gfx1201 kernel decompositions.
//
// The reference decodes the GGUF blocks with the ggml formulas (ggml-quants.c dequantize_row_*)
// straight from the canonical tables in ops/kernel/iq_grids.h; it shares no code with the lane
// decode except FP16 conversion. Dot products run in FP64 from the represented inputs (int8
// activation codes times their FP32 scale).

#include "m0_codecs.h"

#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace m0 {

// The codecs' loader over host bytes (unaligned-safe).
struct HostLoader {
    const std::uint8_t* base;

    [[nodiscard]] U32x4 stream16(int offset) const {
        U32x4 v;
        std::memcpy(&v, base + offset, sizeof(v));
        return v;
    }

    [[nodiscard]] U32x2 stream8(int offset) const {
        U32x2 v;
        std::memcpy(&v, base + offset, sizeof(v));
        return v;
    }

    [[nodiscard]] std::uint32_t word(int offset) const {
        std::uint32_t v;
        std::memcpy(&v, base + offset, sizeof(v));
        return v;
    }
};

// --- Device grid tables (built from the canonical ggml codebooks) -------------------------------

std::vector<std::uint64_t> grid_iq2xxs();
std::vector<std::uint64_t> grid_iq2xs();
std::vector<std::uint32_t> grid_iq1m(); // nibble form: byte b = (g_b + 1) | (g_{b+4} + 1) << 4

template <class Codec>
std::vector<typename Codec::GridWord> make_grid();

// --- GGUF matrices ------------------------------------------------------------------------------

template <class Block>
struct GgufMatrix {
    int rows = 0;
    int kb   = 0; // super-blocks per row
    std::vector<Block> blocks;

    [[nodiscard]] const Block& at(int row, int k_block) const {
        return blocks[static_cast<std::size_t>(row) * static_cast<std::size_t>(kb) +
                      static_cast<std::size_t>(k_block)];
    }

    [[nodiscard]] int k() const { return kb * kSuperK; }
};

template <class Block>
GgufMatrix<Block> random_matrix(int rows, int kb, std::mt19937_64& rng);

// Dequantized values, row-major [rows][K], exact FP32 (the normative value of each format).
std::vector<float> dequantize(const GgufMatrix<BlockIq2Xxs>& m);
std::vector<float> dequantize(const GgufMatrix<BlockIq2Xs>& m);
std::vector<float> dequantize(const GgufMatrix<BlockIq1M>& m);
std::vector<float> dequantize(const GgufMatrix<BlockQ5K>& m);
// Q5_K error scale per weight: |d sc q| + |dmin m| (the two exact products the A8 route sums
// separately).
std::vector<float> q5k_magnitudes(const GgufMatrix<BlockQ5K>& m);

// --- Record packing -----------------------------------------------------------------------------

// The gate|up plane of one expert from its gate and up matrices ([2304][20] blocks each).
template <class Codec>
std::vector<std::uint8_t> pack_gate_up(const GgufMatrix<typename Codec::Block>& gate,
                                       const GgufMatrix<typename Codec::Block>& up);
// The down plane of one expert ([5120][9] blocks).
template <class Codec>
std::vector<std::uint8_t> pack_down(const GgufMatrix<typename Codec::Block>& down);

// --- Activations --------------------------------------------------------------------------------

// int8 activations per 32 with an FP32 scale, token-major: code[t][k], scale[t][k / 32], and
// sum[t][k / 32] = scale * (sum of the group's codes) (the Q5_K min term's input).
struct Activations {
    int tokens = 0;
    int k      = 0;
    std::vector<std::int8_t> code;
    std::vector<float> scale;
    std::vector<float> sum;

    [[nodiscard]] int groups() const { return k / kSubK; }

    [[nodiscard]] double value(int t, int i) const {
        return static_cast<double>(scale[static_cast<std::size_t>(t) * groups() + i / kSubK]) *
               code[static_cast<std::size_t>(t) * k + i];
    }

    void fill_sums();
};

// Quantizes x[t][k] with the A8 quantizer (a8_scale, a8_code).
Activations quantize_activations(const std::vector<float>& x, int tokens, int k);
Activations random_activations(int tokens, int k, std::mt19937_64& rng);

// --- Reference and criteria ---------------------------------------------------------------------

// FP64 reference of y[t][row] = sum_k w[row][k] a[t][k], with mag[t][row] = sum_k |e[row][k]|
// |a[t][k]| where e is `w` or a separate error-scale matrix (Q5_K).
struct DotReference {
    int tokens = 0;
    int rows   = 0;
    std::vector<double> value;
    std::vector<double> magnitude;
};

DotReference reference_dot(const std::vector<float>& w, int rows, int k, const Activations& a,
                           const std::vector<float>* error_scale = nullptr);

// Worst-case relative bound of an FP32 accumulation of `terms` exactly computed int32 sums, each
// scaled by one rounded FP32 product and added with one rounding, relative to the magnitude.
double fp32_accumulation_tolerance(int terms);

struct Verdict {
    std::string what;
    double worst       = 0.0; // largest |error| / allowed over all checked values (<= 1 passes)
    long long failures = 0;
    long long checked  = 0;

    [[nodiscard]] bool ok() const { return failures == 0 && checked > 0; }
};

void print_verdict(const Verdict& v);

// got[t][row] against the reference within tolerance * magnitude; `weights` (route weights per
// token) scales the reference when given.
Verdict check_dot(const std::string& what, const float* got, const DotReference& ref,
                  double tolerance, const float* weights = nullptr);

// Kernel outputs of one expert's gate|up plane for T tokens: gate and up sums [T][2304], h
// [T][2304], and the down plane's A8 input (codes [T][2304], scales [T][72]).
struct GateUpOutputs {
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> h;
    std::vector<std::int8_t> hq;
    std::vector<float> hs;
};

// Checks gate and up against the references, h against the reference propagated from them, and
// hq/hs exactly against the A8 quantizer applied to the kernel's own h.
std::vector<Verdict> check_gate_up(const std::string& what, const GateUpOutputs& got,
                                   const DotReference& gate_ref, const DotReference& up_ref,
                                   double tolerance);

// The down plane's activations as the kernel consumed them.
Activations down_inputs(const GateUpOutputs& got, int tokens);

// --- CPU emulation of the kernel decompositions -------------------------------------------------
//
// Each emulates one 16-row tile over its KB chunks with the lanes' shared decode (m0_codecs.h)
// and an exact model of the matrix instruction, returning out[rho * 8 + t] (FP32 accumulation
// in the kernel's order up to the K split).

enum class Device { Sm120, Gfx1201 };

template <class Codec>
void emulate_tile(Device device, const std::uint8_t* tile_chunks, int kb, const Activations& a,
                  const typename Codec::GridWord* grid, float (&out)[kTileRows * 8]);

void emulate_q5k_tile(const std::uint8_t* matrix, int kb, int tile, const Activations& a,
                      float (&out)[kTileRows * 8]);

// Whole planes from emulated tiles; the gate|up epilogue (clamped SwiGLU, A8 quantizer) is the
// kernels' shared math.
template <class Codec>
GateUpOutputs emulate_gate_up(Device device, const std::vector<std::uint8_t>& plane,
                              const Activations& x);
template <class Codec>
std::vector<float> emulate_down(Device device, const std::vector<std::uint8_t>& plane,
                                const Activations& h, const std::vector<float>& weights);

// The gate|up epilogue of the kernels for token-major gate/up sums.
void gate_up_epilogue(GateUpOutputs& out, int tokens);

} // namespace m0
