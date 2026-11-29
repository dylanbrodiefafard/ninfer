// CPU check of the M0.6 prototypes (no GPU): for IQ1_M, IQ2_XXS and IQ2_XS at the real expert
// shapes and for Q5_K at real dense shapes, on synthetic codes,
//   1. exact decode: every weight the lane decode (m0_codecs.h) produces from the packed record,
//      int8 code times its FP32 scale, equals the independent ggml-formula dequantization of the
//      GGUF blocks bit for bit (so the packer preserves every decoded value);
//   2. emulated kernels: the sm_120a MMA decomposition (all three MMA modes) and the gfx1201 SIMT
//      and WMMA decompositions, with exact models of the matrix instructions, against the FP64
//      dequantize-then-dot reference at per-expert T = 1, 2, 3 and 6 (gate|up, the clamped SwiGLU
//      and its A8 quantization, then down on the quantized intermediate).
// Exit status 0 when every check passes.

#include "m0_host.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace m0;

namespace {

struct Tally {
    int passed = 0;
    int failed = 0;

    void add(const Verdict& v) {
        print_verdict(v);
        (v.ok() ? passed : failed) += 1;
    }
};

// Decodes every weight of a plane through the lane decode and compares it with the reference
// dequantization; row_of(m, rho) returns the reference values of tile m's local row rho.
template <class Codec, class RowOf>
Verdict exact_decode(const std::string& what, const std::vector<std::uint8_t>& plane, int tiles,
                     int kb, RowOf row_of) {
    const auto grid = make_grid<Codec>();
    Verdict v{what};
    for (int m = 0; m < tiles; ++m) {
        for (int q = 0; q < kb; ++q) {
            const HostLoader loader{plane.data() +
                                    (static_cast<std::size_t>(m) * kb + q) * Codec::kChunkBytes};
            typename Codec::Raw raw[kLanes];
            std::uint32_t words[kLanes];
            for (int lane = 0; lane < kLanes; ++lane) {
                raw[lane]   = Codec::load(loader, lane);
                words[lane] = Codec::scale_word(raw[lane]);
            }
            for (int lane = 0; lane < kLanes; ++lane) {
                const int g               = lane >> 2;
                const int t               = lane & 3;
                const int quad_base       = lane & ~3;
                const std::uint32_t w4[4] = {words[quad_base], words[quad_base + 1],
                                             words[quad_base + 2], words[quad_base + 3]};
                const auto quad           = Codec::quad_scales(w4);
                for (int ib = 0; ib < 8; ++ib) {
                    std::uint32_t w[2][2];
                    Codec::decode(raw[lane], ib, grid.data(), w);
                    for (int r = 0; r < 2; ++r) {
                        const float s           = Codec::scale(raw[lane], quad, r, ib, t >> 1);
                        const float* row_values = row_of(m, g + 8 * r);
                        for (int i = 0; i < 8; ++i) {
                            const auto code =
                                static_cast<std::int8_t>(w[r][i / 4] >> (8 * (i % 4)));
                            const float value  = static_cast<float>(code) * s;
                            const float expect = row_values[static_cast<std::size_t>(
                                q * kSuperK + kSubK * ib + 8 * t + i)];
                            ++v.checked;
                            if (!(value == expect)) { ++v.failures; }
                        }
                    }
                }
            }
        }
    }
    v.worst = v.failures > 0 ? 2.0 : 0.0;
    return v;
}

template <class Codec>
void check_codec(Tally& tally, std::mt19937_64& rng) {
    using Block = typename Codec::Block;
    std::printf("%s experts (gate|up [2 x 2304][5120], down [5120][2304])\n", Codec::kName);
    const GgufMatrix<Block> gate                  = random_matrix<Block>(kInter, kGateUpKb, rng);
    const GgufMatrix<Block> up                    = random_matrix<Block>(kInter, kGateUpKb, rng);
    const GgufMatrix<Block> down                  = random_matrix<Block>(kHidden, kDownKb, rng);
    const std::vector<float> gate_w               = dequantize(gate);
    const std::vector<float> up_w                 = dequantize(up);
    const std::vector<float> down_w               = dequantize(down);
    const std::vector<std::uint8_t> gate_up_plane = pack_gate_up<Codec>(gate, up);
    const std::vector<std::uint8_t> down_plane    = pack_down<Codec>(down);
    if (gate_up_plane.size() !=
            static_cast<std::size_t>(2) * kInter * kGateUpKb * Codec::kBlockBytes ||
        down_plane.size() != static_cast<std::size_t>(kHidden) * kDownKb * Codec::kBlockBytes) {
        throw std::logic_error("plane bytes differ from the GGUF bytes");
    }

    tally.add(exact_decode<Codec>(std::string(Codec::kName) + " gate|up exact decode",
                                  gate_up_plane, kGateUpTiles, kGateUpKb, [&](int m, int rho) {
                                      const int row     = 8 * m + (rho & 7);
                                      const float* base = (rho < 8 ? gate_w : up_w).data();
                                      return base + static_cast<std::size_t>(row) * kHidden;
                                  }));
    tally.add(exact_decode<Codec>(std::string(Codec::kName) + " down exact decode", down_plane,
                                  kDownTiles, kDownKb, [&](int m, int rho) {
                                      const int row = kTileRows * m + rho;
                                      return down_w.data() + static_cast<std::size_t>(row) * kInter;
                                  }));

    const double gate_tol = fp32_accumulation_tolerance(2 * kHidden / kSubK);
    const double down_tol = fp32_accumulation_tolerance(2 * kInter / kSubK);
    for (const int tokens : {1, 2, 3, 6}) {
        const Activations x         = random_activations(tokens, kHidden, rng);
        const DotReference gate_ref = reference_dot(gate_w, kInter, kHidden, x);
        const DotReference up_ref   = reference_dot(up_w, kInter, kHidden, x);
        std::vector<float> weights(static_cast<std::size_t>(tokens));
        std::uniform_real_distribution<float> unit(0.05F, 1.0F);
        for (auto& w : weights) { w = unit(rng); }
        for (const Device device : {Device::Sm120, Device::Gfx1201}) {
            const char* path = device == Device::Sm120
                                   ? (Codec::kScalePer16 ? (tokens <= 4 ? "sm120 split-halves MMA"
                                                                        : "sm120 masked-halves MMA")
                                                         : "sm120 MMA")
                                   : (tokens <= 4 ? "gfx1201 SIMT dot4" : "gfx1201 iu8 WMMA");
            const std::string what =
                std::string(Codec::kName) + " T=" + std::to_string(tokens) + " " + path;
            const GateUpOutputs gu = emulate_gate_up<Codec>(device, gate_up_plane, x);
            for (const Verdict& v : check_gate_up(what, gu, gate_ref, up_ref, gate_tol)) {
                tally.add(v);
            }
            const Activations h         = down_inputs(gu, tokens);
            const DotReference down_ref = reference_dot(down_w, kHidden, kInter, h);
            const std::vector<float> y  = emulate_down<Codec>(device, down_plane, h, weights);
            tally.add(check_dot(what + " down * route weight", y.data(), down_ref, down_tol,
                                weights.data()));
        }
    }
}

void check_q5k(Tally& tally, std::mt19937_64& rng) {
    std::printf("Q5_K dense (sm120 MMA)\n");

    struct Shape {
        int k;
        int n;
    };

    for (const Shape shape : {Shape{5120, 2304}, Shape{2304, 5120}, Shape{1280, 1024}}) {
        const int kb                  = shape.k / kSuperK;
        const GgufMatrix<BlockQ5K> m  = random_matrix<BlockQ5K>(shape.n, kb, rng);
        const std::vector<float> w    = dequantize(m);
        const std::vector<float> mags = q5k_magnitudes(m);
        const auto* bytes             = reinterpret_cast<const std::uint8_t*>(m.blocks.data());
        const std::string shape_name =
            "K=" + std::to_string(shape.k) + " N=" + std::to_string(shape.n);

        Verdict exact{"Q5_K " + shape_name + " exact decode"};
        for (int tile = 0; tile < shape.n / kTileRows; ++tile) {
            for (int q = 0; q < kb; ++q) {
                for (int lane = 0; lane < kLanes; ++lane) {
                    for (int r = 0; r < 2; ++r) {
                        const int row = tile * kTileRows + (lane >> 2) + 8 * r;
                        const HostLoader loader{bytes + (static_cast<std::size_t>(row) * kb + q) *
                                                            Q5k::kBlockBytes};
                        const Q5k::RowRaw raw = Q5k::load_row(loader, 0, lane & 3);
                        for (int j = 0; j < 8; ++j) {
                            std::uint32_t code[2];
                            Q5k::decode(raw, j, code);
                            float dsc = 0.0F;
                            float dm  = 0.0F;
                            Q5k::scales(raw, j, dsc, dm);
                            for (int i = 0; i < 8; ++i) {
                                const auto qv =
                                    static_cast<float>((code[i / 4] >> (8 * (i % 4))) & 0xFFU);
                                const float value = dsc * qv - dm;
                                const float expect =
                                    w[static_cast<std::size_t>(row) * shape.k +
                                      static_cast<std::size_t>(q * kSuperK + kSubK * j +
                                                               8 * (lane & 3) + i)];
                                ++exact.checked;
                                if (!(value == expect)) { ++exact.failures; }
                            }
                        }
                    }
                }
            }
        }
        exact.worst = exact.failures > 0 ? 2.0 : 0.0;
        tally.add(exact);

        const double tol = fp32_accumulation_tolerance(2 * shape.k / kSubK);
        for (const int tokens : {1, 6}) {
            const Activations x    = random_activations(tokens, shape.k, rng);
            const DotReference ref = reference_dot(w, shape.n, shape.k, x, &mags);
            std::vector<float> y(static_cast<std::size_t>(tokens) * shape.n, 0.0F);
            for (int tile = 0; tile < shape.n / kTileRows; ++tile) {
                float out[kTileRows * 8];
                emulate_q5k_tile(bytes, kb, tile, x, out);
                for (int rho = 0; rho < kTileRows; ++rho) {
                    for (int t = 0; t < tokens; ++t) {
                        y[static_cast<std::size_t>(t) * shape.n +
                          static_cast<std::size_t>(tile * kTileRows + rho)] = out[rho * 8 + t];
                    }
                }
            }
            tally.add(
                check_dot("Q5_K " + shape_name + " T=" + std::to_string(tokens) + " sm120 MMA",
                          y.data(), ref, tol));
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::uint64_t seed = 20261129;
    if (argc == 3 && std::strcmp(argv[1], "--seed") == 0) {
        seed = std::stoull(argv[2]);
    } else if (argc != 1) {
        std::fprintf(stderr, "usage: %s [--seed N]\n", argv[0]);
        return 2;
    }
    try {
        std::mt19937_64 rng(seed);
        Tally tally;
        check_codec<Iq1M>(tally, rng);
        check_codec<Iq2Xxs>(tally, rng);
        check_codec<Iq2Xs>(tally, rng);
        check_q5k(tally, rng);
        std::printf("%d checks passed, %d failed (seed %llu)\n", tally.passed, tally.failed,
                    static_cast<unsigned long long>(seed));
        return tally.failed == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
