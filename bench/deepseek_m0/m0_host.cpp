#include "m0_host.h"

#include "ops/kernel/iq_grids.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iterator>
#include <stdexcept>

namespace m0 {
namespace {

using ninfer::ops::iq::kIq1sGrid;
using ninfer::ops::iq::kIq2xsGrid;
using ninfer::ops::iq::kIq2xxsGrid;

constexpr double kUnitRoundoff = 5.9604644775390625e-8; // 2^-24

std::uint32_t load_u32(const std::int8_t* p) {
    std::uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

int dot4(std::uint32_t a, std::uint32_t b) {
    int s = 0;
    for (int i = 0; i < 4; ++i) {
        s += static_cast<int>(static_cast<std::int8_t>(a >> (8 * i))) *
             static_cast<int>(static_cast<std::int8_t>(b >> (8 * i)));
    }
    return s;
}

// Independent ksigns_iq2xs entry: the 7 stored sign bits plus an eighth making the count even.
std::uint8_t reference_ksign(int s7) {
    int negatives = 0;
    for (int j = 0; j < 7; ++j) { negatives += (s7 >> j) & 1; }
    return static_cast<std::uint8_t>(s7 | ((negatives % 2) << 7));
}

std::uint8_t grid_byte(std::uint64_t entry, int j) {
    return static_cast<std::uint8_t>(entry >> (8 * j));
}

std::uint16_t random_half(std::mt19937_64& rng, bool allow_negative, int min_exp, int max_exp) {
    std::uniform_int_distribution<int> exponent(min_exp, max_exp);
    std::uniform_int_distribution<int> mantissa(0, 1023);
    std::uniform_int_distribution<int> coin(0, 3);
    const int sign = allow_negative && coin(rng) == 0 ? 1 : 0;
    return static_cast<std::uint16_t>((sign << 15) | (exponent(rng) << 10) | mantissa(rng));
}

template <class T>
void random_bytes(T* data, std::size_t count, std::mt19937_64& rng) {
    std::vector<std::uint8_t> bytes(count * sizeof(T));
    for (auto& b : bytes) { b = static_cast<std::uint8_t>(rng()); }
    std::memcpy(data, bytes.data(), bytes.size());
}

// --- Chunk packers (the m0_codecs.h layout) -----------------------------------------------------

using Rows = const void* const (&)[kTileRows];

void put64(std::uint8_t* out, std::uint64_t v) { std::memcpy(out, &v, sizeof(v)); }

void put32(std::uint8_t* out, std::uint32_t v) { std::memcpy(out, &v, sizeof(v)); }

void put16(std::uint8_t* out, std::uint16_t v) { std::memcpy(out, &v, sizeof(v)); }

std::uint32_t iq2xxs_aux(const BlockIq2Xxs& b, int ib, int word) {
    return static_cast<std::uint32_t>(b.qs[4 * ib + 2 * word]) |
           (static_cast<std::uint32_t>(b.qs[4 * ib + 2 * word + 1]) << 16);
}

void pack_chunk(const Iq2Xxs& /*codec*/, Rows rows_v, std::uint8_t* out) {
    const auto row = [&](int rho) -> const BlockIq2Xxs& {
        return *static_cast<const BlockIq2Xxs*>(rows_v[rho]);
    };
    for (int lane = 0; lane < kLanes; ++lane) {
        const int g           = lane >> 2;
        const int t           = lane & 3;
        std::uint8_t idx[16]  = {};
        std::uint64_t half[2] = {0, 0};
        for (int ib = 0; ib < 8; ++ib) {
            for (int r = 0; r < 2; ++r) {
                const BlockIq2Xxs& b   = row(g + 8 * r);
                const std::uint32_t a0 = iq2xxs_aux(b, ib, 0);
                const std::uint32_t a1 = iq2xxs_aux(b, ib, 1);
                idx[2 * ib + r]        = static_cast<std::uint8_t>(a0 >> (8 * t));
                half[ib >> 2] |= static_cast<std::uint64_t>((a1 >> (7 * t)) & 0x7FU)
                                 << (7 * (2 * (ib & 3) + r));
            }
        }
        for (int k = 0; k < 2; ++k) {
            const int ib = 2 * t + k;
            for (int r = 0; r < 2; ++r) {
                const std::uint32_t ls = iq2xxs_aux(row(g + 8 * r), ib, 1) >> 28;
                half[k] |= static_cast<std::uint64_t>(ls) << (56 + 4 * r);
            }
        }
        std::memcpy(out + static_cast<std::size_t>(16 * lane), idx, sizeof(idx));
        put64(out + static_cast<std::size_t>(Iq2Xxs::kSignOffset + 16 * lane), half[0]);
        put64(out + static_cast<std::size_t>(Iq2Xxs::kSignOffset + 16 * lane + 8), half[1]);
    }
    for (int g = 0; g < 8; ++g) {
        for (int r = 0; r < 2; ++r) {
            put16(out + static_cast<std::size_t>(Iq2Xxs::kDOffset + 4 * g + 2 * r),
                  row(g + 8 * r).d);
        }
    }
}

void pack_chunk(const Iq2Xs& /*codec*/, Rows rows_v, std::uint8_t* out) {
    const auto row = [&](int rho) -> const BlockIq2Xs& {
        return *static_cast<const BlockIq2Xs*>(rows_v[rho]);
    };
    for (int lane = 0; lane < kLanes; ++lane) {
        const int g             = lane >> 2;
        const int t             = lane & 3;
        std::uint16_t codes[16] = {};
        for (int ib = 0; ib < 8; ++ib) {
            for (int r = 0; r < 2; ++r) { codes[2 * ib + r] = row(g + 8 * r).qs[4 * ib + t]; }
        }
        std::uint32_t scale_word = 0;
        for (int k = 0; k < 2; ++k) {
            for (int r = 0; r < 2; ++r) {
                scale_word |= static_cast<std::uint32_t>(row(g + 8 * r).scales[2 * t + k])
                              << (8 * (2 * k + r));
            }
        }
        std::memcpy(out + static_cast<std::size_t>(16 * lane), codes, 16);
        std::memcpy(out + static_cast<std::size_t>(Iq2Xs::kCodeHighOffset + 16 * lane), codes + 8,
                    16);
        put32(out + static_cast<std::size_t>(Iq2Xs::kScaleOffset + 4 * lane), scale_word);
    }
    for (int g = 0; g < 8; ++g) {
        for (int r = 0; r < 2; ++r) {
            put16(out + static_cast<std::size_t>(Iq2Xs::kDOffset + 4 * g + 2 * r),
                  row(g + 8 * r).d);
        }
    }
}

void pack_chunk(const Iq1M& /*codec*/, Rows rows_v, std::uint8_t* out) {
    const auto row = [&](int rho) -> const BlockIq1M& {
        return *static_cast<const BlockIq1M*>(rows_v[rho]);
    };
    for (int lane = 0; lane < kLanes; ++lane) {
        const int g         = lane >> 2;
        const int t         = lane & 3;
        std::uint8_t qs[16] = {};
        std::uint64_t qh    = 0;
        for (int ib = 0; ib < 8; ++ib) {
            for (int r = 0; r < 2; ++r) {
                const BlockIq1M& b         = row(g + 8 * r);
                const int e                = 2 * ib + r;
                qs[e]                      = b.qs[4 * ib + t];
                const std::uint64_t nibble = (b.qh[2 * ib + (t >> 1)] >> (4 * (t & 1))) & 0xFU;
                qh |= nibble << (4 * e);
            }
        }
        std::memcpy(out + static_cast<std::size_t>(16 * lane), qs, sizeof(qs));
        put64(out + static_cast<std::size_t>(Iq1M::kQhOffset + 8 * lane), qh);
    }
    for (int g = 0; g < 8; ++g) {
        std::uint32_t fields[3] = {0, 0, 0};
        for (int r = 0; r < 2; ++r) {
            const BlockIq1M& b = row(g + 8 * r);
            std::uint16_t sc[4];
            std::memcpy(sc, b.scales, sizeof(sc));
            for (int ib = 0; ib < 8; ++ib) {
                for (int h = 0; h < 2; ++h) {
                    const std::uint32_t s = (sc[ib / 2] >> (6 * (ib % 2) + 3 * h)) & 7U;
                    const int p           = 3 * (16 * r + 2 * ib + h);
                    fields[p >> 5] |= s << (p & 31);
                    if ((p & 31) > 29) { fields[(p >> 5) + 1] |= s >> (32 - (p & 31)); }
                }
            }
            put16(out + static_cast<std::size_t>(Iq1M::kDOffset + 4 * g + 2 * r), iq1m_block_d(b));
        }
        for (int i = 0; i < 3; ++i) {
            put32(out + static_cast<std::size_t>(Iq1M::kScaleOffset + 12 * g + 4 * i), fields[i]);
        }
    }
}

template <class Codec>
void pack_plane(
    int tiles, int kb, std::vector<std::uint8_t>& plane,
    const std::function<const typename Codec::Block&(int tile, int rho, int k_block)>& block) {
    plane.assign(static_cast<std::size_t>(tiles) * kb * Codec::kChunkBytes, 0);
    for (int m = 0; m < tiles; ++m) {
        for (int q = 0; q < kb; ++q) {
            const void* rows[kTileRows];
            for (int rho = 0; rho < kTileRows; ++rho) { rows[rho] = &block(m, rho, q); }
            pack_chunk(Codec{}, rows,
                       plane.data() + (static_cast<std::size_t>(m) * kb + q) * Codec::kChunkBytes);
        }
    }
}

// --- Emulated matrix instructions ---------------------------------------------------------------

// Signed byte i of `word` (the int8 operand value).
int byte_of(std::uint32_t word, int i) {
    return static_cast<int>(static_cast<std::int8_t>(word >> (8 * i)));
}

// mma.sync.m16n8k32.row.col.s32.s8.s8 (PTX ISA fragment layout): lane (g, t) holds
// a0 = A[g][4t..], a1 = A[g+8][4t..], a2 = A[g][16+4t..], a3 = A[g+8][16+4t..],
// b0 = B[4t..][g], b1 = B[16+4t..][g], and receives D[g][2t], D[g][2t+1], D[g+8][2t], D[g+8][2t+1].
void mma_m16n8k32(const std::uint32_t (&a)[kLanes][4], const std::uint32_t (&b)[kLanes][2],
                  int (&d)[kLanes][4]) {
    int A[16][32];
    int B[32][8];
    for (int lane = 0; lane < kLanes; ++lane) {
        const int g = lane >> 2;
        const int t = lane & 3;
        for (int i = 0; i < 4; ++i) {
            A[g][4 * t + i]          = byte_of(a[lane][0], i);
            A[g + 8][4 * t + i]      = byte_of(a[lane][1], i);
            A[g][16 + 4 * t + i]     = byte_of(a[lane][2], i);
            A[g + 8][16 + 4 * t + i] = byte_of(a[lane][3], i);
            B[4 * t + i][g]          = byte_of(b[lane][0], i);
            B[16 + 4 * t + i][g]     = byte_of(b[lane][1], i);
        }
    }
    for (int lane = 0; lane < kLanes; ++lane) {
        const int g = lane >> 2;
        const int t = lane & 3;
        for (int e = 0; e < 4; ++e) {
            const int m = g + 8 * (e >> 1);
            const int n = 2 * t + (e & 1);
            int s       = 0;
            for (int k = 0; k < 32; ++k) { s += A[m][k] * B[k][n]; }
            d[lane][e] = s;
        }
    }
}

// gfx12 wave32 v_wmma_i32_16x16x16_iu8 (signed): lane l holds A row l % 16 and B column l % 16 at
// K 8 (l / 16) .. + 7 (byte i of the two words = K 8 (l / 16) + i), and receives D column l % 16
// at rows 8 (l / 16) + v.
void wmma_16x16x16_iu8(const std::uint32_t (&a)[kLanes][2], const std::uint32_t (&b)[kLanes][2],
                       int (&d)[kLanes][8]) {
    int A[16][16];
    int B[16][16];
    for (int lane = 0; lane < kLanes; ++lane) {
        for (int i = 0; i < 8; ++i) {
            A[lane % 16][8 * (lane / 16) + i] = byte_of(a[lane][i / 4], i % 4);
            B[8 * (lane / 16) + i][lane % 16] = byte_of(b[lane][i / 4], i % 4);
        }
    }
    for (int lane = 0; lane < kLanes; ++lane) {
        for (int v = 0; v < 8; ++v) {
            const int m = 8 * (lane / 16) + v;
            const int n = lane % 16;
            int s       = 0;
            for (int k = 0; k < 16; ++k) { s += A[m][k] * B[k][n]; }
            d[lane][v] = s;
        }
    }
}

MmaMode runtime_mma_mode(bool per16, int tokens) {
    if (!per16) { return MmaMode::Plain; }
    return tokens <= 4 ? MmaMode::SplitHalves : MmaMode::MaskedHalves;
}

template <class Codec>
struct ChunkLanes {
    typename Codec::Raw raw[kLanes];
    typename Codec::QuadScales quad[kLanes];

    explicit ChunkLanes(const std::uint8_t* chunk) {
        const HostLoader loader{chunk};
        std::uint32_t words[kLanes];
        for (int lane = 0; lane < kLanes; ++lane) {
            raw[lane]   = Codec::load(loader, lane);
            words[lane] = Codec::scale_word(raw[lane]);
        }
        for (int lane = 0; lane < kLanes; ++lane) {
            const int base            = lane & ~3;
            const std::uint32_t w4[4] = {words[base], words[base + 1], words[base + 2],
                                         words[base + 3]};
            quad[lane]                = Codec::quad_scales(w4);
        }
    }
};

template <class Codec>
void emulate_tile_sm120(const std::uint8_t* chunks, int kb, const Activations& a,
                        const typename Codec::GridWord* grid, float (&out)[kTileRows * 8]) {
    const MmaMode mode      = runtime_mma_mode(Codec::kScalePer16, a.tokens);
    const int passes        = mma_passes(mode);
    float acc[kLanes][2][2] = {};
    for (int q = 0; q < kb; ++q) {
        const ChunkLanes<Codec> lanes(chunks + static_cast<std::size_t>(q) * Codec::kChunkBytes);
        for (int ib = 0; ib < 8; ++ib) {
            std::uint32_t w[kLanes][2][2];
            for (int lane = 0; lane < kLanes; ++lane) {
                Codec::decode(lanes.raw[lane], ib, grid, w[lane]);
            }
            for (int pass = 0; pass < passes; ++pass) {
                std::uint32_t af[kLanes][4];
                std::uint32_t bf[kLanes][2];
                for (int lane = 0; lane < kLanes; ++lane) {
                    const int g = lane >> 2;
                    const int t = lane & 3;
                    // a0 = row g weights 0..3, a1 = row g + 8 weights 0..3, a2 / a3 weights 4..7.
                    af[lane][0]  = w[lane][0][0];
                    af[lane][1]  = w[lane][1][0];
                    af[lane][2]  = w[lane][0][1];
                    af[lane][3]  = w[lane][1][1];
                    const int tk = mma_b_token(mode, g, t, pass, a.tokens);
                    if (tk < 0) {
                        bf[lane][0] = bf[lane][1] = 0;
                    } else {
                        const std::int8_t* p =
                            a.code.data() + static_cast<std::size_t>(tk) * a.k +
                            static_cast<std::size_t>(q * kSuperK + kSubK * ib + 8 * t);
                        bf[lane][0] = load_u32(p);
                        bf[lane][1] = load_u32(p + 4);
                    }
                }
                int d[kLanes][4];
                mma_m16n8k32(af, bf, d);
                for (int lane = 0; lane < kLanes; ++lane) {
                    const int t = lane & 3;
                    for (int r = 0; r < 2; ++r) {
                        const float ws = Codec::scale(lanes.raw[lane], lanes.quad[lane], r, ib,
                                                      mma_d_half(mode, t, pass));
                        for (int j = 0; j < 2; ++j) {
                            const int tk = mma_d_token(mode, t, j);
                            const float xs =
                                tk < a.tokens ? a.scale[static_cast<std::size_t>(tk) * a.groups() +
                                                        static_cast<std::size_t>(q * 8 + ib)]
                                              : 0.0F;
                            acc[lane][r][j] = std::fma(static_cast<float>(d[lane][2 * r + j]),
                                                       ws * xs, acc[lane][r][j]);
                        }
                    }
                }
            }
        }
    }
    std::fill(std::begin(out), std::end(out), 0.0F);
    for (int lane = 0; lane < kLanes; ++lane) {
        const int g = lane >> 2;
        const int t = lane & 3;
        if (mode == MmaMode::SplitHalves && t >= 2) { continue; }
        for (int r = 0; r < 2; ++r) {
            for (int j = 0; j < 2; ++j) {
                float v = acc[lane][r][j];
                if (mode == MmaMode::SplitHalves) { v += acc[lane ^ 2][r][j]; }
                out[(g + 8 * r) * 8 + 2 * t + j] = v;
            }
        }
    }
}

template <class Codec>
void emulate_tile_gfx1201_simt(const std::uint8_t* chunks, int kb, const Activations& a,
                               const typename Codec::GridWord* grid, float (&out)[kTileRows * 8]) {
    float acc[kLanes][2][4] = {};
    for (int q = 0; q < kb; ++q) {
        const ChunkLanes<Codec> lanes(chunks + static_cast<std::size_t>(q) * Codec::kChunkBytes);
        for (int ib = 0; ib < 8; ++ib) {
            for (int lane = 0; lane < kLanes; ++lane) {
                const int t = lane & 3;
                std::uint32_t w[2][2];
                Codec::decode(lanes.raw[lane], ib, grid, w);
                const int h = Codec::kScalePer16 ? (t >> 1) : 0;
                for (int r = 0; r < 2; ++r) {
                    const float ws = Codec::scale(lanes.raw[lane], lanes.quad[lane], r, ib, h);
                    for (int tk = 0; tk < a.tokens; ++tk) {
                        const std::int8_t* p =
                            a.code.data() + static_cast<std::size_t>(tk) * a.k +
                            static_cast<std::size_t>(q * kSuperK + kSubK * ib + 8 * t);
                        const int s = dot4(w[r][0], load_u32(p)) + dot4(w[r][1], load_u32(p + 4));
                        const float xs = a.scale[static_cast<std::size_t>(tk) * a.groups() +
                                                 static_cast<std::size_t>(q * 8 + ib)];
                        acc[lane][r][tk] =
                            std::fma(static_cast<float>(s), ws * xs, acc[lane][r][tk]);
                    }
                }
            }
        }
    }
    std::fill(std::begin(out), std::end(out), 0.0F);
    for (int g = 0; g < 8; ++g) {
        const int quad = g << 2; // first lane of the quad
        for (int r = 0; r < 2; ++r) {
            for (int tk = 0; tk < a.tokens; ++tk) {
                out[(g + 8 * r) * 8 + tk] = (acc[quad][r][tk] + acc[quad + 1][r][tk]) +
                                            (acc[quad + 2][r][tk] + acc[quad + 3][r][tk]);
            }
        }
    }
}

template <class Codec>
void emulate_tile_gfx1201_wmma(const std::uint8_t* chunks, int kb, const Activations& a,
                               const typename Codec::GridWord* grid, float (&out)[kTileRows * 8]) {
    float acc[kLanes][8] = {};
    for (int q = 0; q < kb; ++q) {
        const ChunkLanes<Codec> lanes(chunks + static_cast<std::size_t>(q) * Codec::kChunkBytes);
        for (int ib = 0; ib < 8; ++ib) {
            std::int8_t tile[kTileRows][32];
            float scales[kTileRows][2];
            for (int lane = 0; lane < kLanes; ++lane) {
                const int g = lane >> 2;
                const int t = lane & 3;
                std::uint32_t w[2][2];
                Codec::decode(lanes.raw[lane], ib, grid, w);
                const std::size_t column = 8 * static_cast<std::size_t>(t);
                for (int r = 0; r < 2; ++r) {
                    std::memcpy(&tile[g + 8 * r][column], &w[r][0], 4);
                    std::memcpy(&tile[g + 8 * r][column + 4], &w[r][1], 4);
                    if (t == 0) {
                        for (int h = 0; h < 2; ++h) {
                            scales[g + 8 * r][h] =
                                Codec::scale(lanes.raw[lane], lanes.quad[lane], r, ib, h);
                        }
                    }
                }
            }
            [[maybe_unused]] int sum[kLanes][8] = {};
            for (int s = 0; s < 2; ++s) {
                std::uint32_t af[kLanes][2];
                std::uint32_t bf[kLanes][2];
                for (int lane = 0; lane < kLanes; ++lane) {
                    const int tk   = lane % 16;
                    const int koff = 16 * s + 8 * (lane / 16);
                    if (tk < a.tokens) {
                        const std::int8_t* p =
                            a.code.data() + static_cast<std::size_t>(tk) * a.k +
                            static_cast<std::size_t>(q * kSuperK + kSubK * ib + koff);
                        af[lane][0] = load_u32(p);
                        af[lane][1] = load_u32(p + 4);
                    } else {
                        af[lane][0] = af[lane][1] = 0;
                    }
                    std::memcpy(&bf[lane][0], &tile[lane % 16][koff], 4);
                    std::memcpy(&bf[lane][1], &tile[lane % 16][koff + 4], 4);
                }
                int d[kLanes][8];
                wmma_16x16x16_iu8(af, bf, d);
                for (int lane = 0; lane < kLanes; ++lane) {
                    for (int v = 0; v < 8; ++v) {
                        if constexpr (Codec::kScalePer16) {
                            const int tk = 8 * (lane / 16) + v;
                            const float xs =
                                tk < a.tokens ? a.scale[static_cast<std::size_t>(tk) * a.groups() +
                                                        static_cast<std::size_t>(q * 8 + ib)]
                                              : 0.0F;
                            acc[lane][v] = std::fma(static_cast<float>(d[lane][v]),
                                                    scales[lane % 16][s] * xs, acc[lane][v]);
                        } else {
                            sum[lane][v] += d[lane][v];
                        }
                    }
                }
            }
            if constexpr (!Codec::kScalePer16) {
                for (int lane = 0; lane < kLanes; ++lane) {
                    for (int v = 0; v < 8; ++v) {
                        const int tk   = 8 * (lane / 16) + v;
                        const float xs = tk < a.tokens
                                             ? a.scale[static_cast<std::size_t>(tk) * a.groups() +
                                                       static_cast<std::size_t>(q * 8 + ib)]
                                             : 0.0F;
                        acc[lane][v]   = std::fma(static_cast<float>(sum[lane][v]),
                                                  scales[lane % 16][0] * xs, acc[lane][v]);
                    }
                }
            }
        }
    }
    std::fill(std::begin(out), std::end(out), 0.0F);
    for (int lane = 0; lane < 16; ++lane) {
        for (int v = 0; v < 8; ++v) { out[lane * 8 + v] = acc[lane][v]; }
    }
}

} // namespace

// --- Grids --------------------------------------------------------------------------------------

std::vector<std::uint64_t> grid_iq2xxs() {
    return {std::begin(kIq2xxsGrid), std::end(kIq2xxsGrid)};
}

std::vector<std::uint64_t> grid_iq2xs() { return {std::begin(kIq2xsGrid), std::end(kIq2xsGrid)}; }

std::vector<std::uint32_t> grid_iq1m() {
    std::vector<std::uint32_t> grid(2048);
    for (int i = 0; i < 2048; ++i) {
        std::uint32_t word = 0;
        for (int b = 0; b < 4; ++b) {
            const int lo = static_cast<std::int8_t>(grid_byte(kIq1sGrid[i], b)) + 1;
            const int hi = static_cast<std::int8_t>(grid_byte(kIq1sGrid[i], b + 4)) + 1;
            if (lo < 0 || lo > 2 || hi < 0 || hi > 2) { throw std::logic_error("iq1s_grid value"); }
            word |= static_cast<std::uint32_t>(lo | (hi << 4)) << (8 * b);
        }
        grid[i] = word;
    }
    return grid;
}

template <>
std::vector<std::uint64_t> make_grid<Iq2Xxs>() {
    return grid_iq2xxs();
}

template <>
std::vector<std::uint64_t> make_grid<Iq2Xs>() {
    return grid_iq2xs();
}

template <>
std::vector<std::uint32_t> make_grid<Iq1M>() {
    return grid_iq1m();
}

// --- Synthetic matrices -------------------------------------------------------------------------

// Super-block scales 2^-12 .. 2^-9 keep gate and up sums of O(10), so the SwiGLU clamps are hit
// by some rows and not by others.
template <>
GgufMatrix<BlockIq2Xxs> random_matrix<BlockIq2Xxs>(int rows, int kb, std::mt19937_64& rng) {
    GgufMatrix<BlockIq2Xxs> m{rows, kb,
                              std::vector<BlockIq2Xxs>(static_cast<std::size_t>(rows) * kb)};
    for (auto& b : m.blocks) {
        random_bytes(b.qs, 32, rng);
        b.d = random_half(rng, true, 3, 6);
    }
    return m;
}

template <>
GgufMatrix<BlockIq2Xs> random_matrix<BlockIq2Xs>(int rows, int kb, std::mt19937_64& rng) {
    GgufMatrix<BlockIq2Xs> m{rows, kb,
                             std::vector<BlockIq2Xs>(static_cast<std::size_t>(rows) * kb)};
    for (auto& b : m.blocks) {
        random_bytes(b.qs, 32, rng);
        random_bytes(b.scales, 8, rng);
        b.d = random_half(rng, true, 3, 6);
    }
    return m;
}

template <>
GgufMatrix<BlockIq1M> random_matrix<BlockIq1M>(int rows, int kb, std::mt19937_64& rng) {
    GgufMatrix<BlockIq1M> m{rows, kb, std::vector<BlockIq1M>(static_cast<std::size_t>(rows) * kb)};
    for (auto& b : m.blocks) {
        random_bytes(b.qs, 32, rng);
        random_bytes(b.qh, 16, rng);
        std::uint16_t sc[4];
        random_bytes(sc, 4, rng);
        const std::uint16_t d = random_half(rng, true, 5, 8);
        for (int i = 0; i < 4; ++i) {
            sc[i] = static_cast<std::uint16_t>((sc[i] & 0x0FFF) | (((d >> (4 * i)) & 0xF) << 12));
        }
        std::memcpy(b.scales, sc, sizeof(sc));
        if (iq1m_block_d(b) != d) { throw std::logic_error("IQ1_M d scatter"); }
    }
    return m;
}

template <>
GgufMatrix<BlockQ5K> random_matrix<BlockQ5K>(int rows, int kb, std::mt19937_64& rng) {
    GgufMatrix<BlockQ5K> m{rows, kb, std::vector<BlockQ5K>(static_cast<std::size_t>(rows) * kb)};
    for (auto& b : m.blocks) {
        random_bytes(b.scales, 12, rng);
        random_bytes(b.qh, 32, rng);
        random_bytes(b.qs, 128, rng);
        b.d    = random_half(rng, false, 2, 5);
        b.dmin = random_half(rng, false, 2, 5);
    }
    return m;
}

// --- Reference dequantization (ggml-quants.c) ---------------------------------------------------

std::vector<float> dequantize(const GgufMatrix<BlockIq2Xxs>& m) {
    std::vector<float> w(static_cast<std::size_t>(m.rows) * m.k());
    for (int row = 0; row < m.rows; ++row) {
        for (int q = 0; q < m.kb; ++q) {
            const BlockIq2Xxs& b = m.at(row, q);
            const float d        = half_to_float(b.d);
            float* y             = w.data() + static_cast<std::size_t>(row) * m.k() +
                                   static_cast<std::size_t>(q) * kSuperK;
            for (int ib = 0; ib < 8; ++ib) {
                std::uint32_t aux[2];
                std::memcpy(aux, b.qs + static_cast<std::size_t>(4 * ib), sizeof(aux));
                const float db = d * (0.5F + static_cast<float>(aux[1] >> 28)) * 0.25F;
                for (int l = 0; l < 4; ++l) {
                    const std::uint64_t grid = kIq2xxsGrid[(aux[0] >> (8 * l)) & 0xFF];
                    const std::uint8_t signs =
                        reference_ksign(static_cast<int>((aux[1] >> (7 * l)) & 127));
                    for (int j = 0; j < 8; ++j) {
                        *y++ = db * static_cast<float>(grid_byte(grid, j)) *
                               ((signs >> j) & 1 ? -1.0F : 1.0F);
                    }
                }
            }
        }
    }
    return w;
}

std::vector<float> dequantize(const GgufMatrix<BlockIq2Xs>& m) {
    std::vector<float> w(static_cast<std::size_t>(m.rows) * m.k());
    for (int row = 0; row < m.rows; ++row) {
        for (int q = 0; q < m.kb; ++q) {
            const BlockIq2Xs& b = m.at(row, q);
            const float d       = half_to_float(b.d);
            float* y            = w.data() + static_cast<std::size_t>(row) * m.k() +
                                  static_cast<std::size_t>(q) * kSuperK;
            for (int ib = 0; ib < 8; ++ib) {
                const float db[2] = {d * (0.5F + static_cast<float>(b.scales[ib] & 0xF)) * 0.25F,
                                     d * (0.5F + static_cast<float>(b.scales[ib] >> 4)) * 0.25F};
                for (int l = 0; l < 4; ++l) {
                    const std::uint16_t code = b.qs[4 * ib + l];
                    const std::uint64_t grid = kIq2xsGrid[code & 511];
                    const std::uint8_t signs = reference_ksign(code >> 9);
                    for (int j = 0; j < 8; ++j) {
                        *y++ = db[l / 2] * static_cast<float>(grid_byte(grid, j)) *
                               ((signs >> j) & 1 ? -1.0F : 1.0F);
                    }
                }
            }
        }
    }
    return w;
}

std::vector<float> dequantize(const GgufMatrix<BlockIq1M>& m) {
    std::vector<float> w(static_cast<std::size_t>(m.rows) * m.k());
    for (int row = 0; row < m.rows; ++row) {
        for (int q = 0; q < m.kb; ++q) {
            const BlockIq1M& b = m.at(row, q);
            std::uint16_t sc[4];
            std::memcpy(sc, b.scales, sizeof(sc));
            const float d = half_to_float(iq1m_block_d(b));
            float* y      = w.data() + static_cast<std::size_t>(row) * m.k() +
                            static_cast<std::size_t>(q) * kSuperK;
            for (int ib = 0; ib < 8; ++ib) {
                const float dl[2] = {
                    d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) + 1),
                    d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1)};
                const std::uint8_t* qs = b.qs + static_cast<std::size_t>(4 * ib);
                const std::uint8_t* qh = b.qh + static_cast<std::size_t>(2 * ib);
                const int idx[4] = {qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700),
                                    qs[2] | ((qh[1] << 8) & 0x700), qs[3] | ((qh[1] << 4) & 0x700)};
                const float delta[4] = {
                    qh[0] & 0x08 ? -0.125F : 0.125F, qh[0] & 0x80 ? -0.125F : 0.125F,
                    qh[1] & 0x08 ? -0.125F : 0.125F, qh[1] & 0x80 ? -0.125F : 0.125F};
                for (int l = 0; l < 4; ++l) {
                    for (int j = 0; j < 8; ++j) {
                        const auto g = static_cast<std::int8_t>(grid_byte(kIq1sGrid[idx[l]], j));
                        *y++         = dl[l / 2] * (static_cast<float>(g) + delta[l]);
                    }
                }
            }
        }
    }
    return w;
}

namespace {

void q5k_scale_min(int j, const std::uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

template <class Emit>
void q5k_walk(const GgufMatrix<BlockQ5K>& m, Emit emit) {
    for (int row = 0; row < m.rows; ++row) {
        for (int q = 0; q < m.kb; ++q) {
            const BlockQ5K& b = m.at(row, q);
            const float d     = half_to_float(b.d);
            const float min   = half_to_float(b.dmin);
            std::size_t pos =
                static_cast<std::size_t>(row) * m.k() + static_cast<std::size_t>(q) * kSuperK;
            const std::uint8_t* ql = b.qs;
            int u1                 = 1;
            int u2                 = 2;
            for (int c = 0; c < 4; ++c) {
                int sc = 0;
                int mn = 0;
                q5k_scale_min(2 * c, b.scales, sc, mn);
                const float d1 = d * static_cast<float>(sc);
                const float m1 = min * static_cast<float>(mn);
                q5k_scale_min(2 * c + 1, b.scales, sc, mn);
                const float d2 = d * static_cast<float>(sc);
                const float m2 = min * static_cast<float>(mn);
                for (int l = 0; l < 32; ++l) {
                    emit(pos++, d1, static_cast<float>((ql[l] & 0xF) + (b.qh[l] & u1 ? 16 : 0)),
                         m1);
                }
                for (int l = 0; l < 32; ++l) {
                    emit(pos++, d2, static_cast<float>((ql[l] >> 4) + (b.qh[l] & u2 ? 16 : 0)), m2);
                }
                ql += 32;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }
}

} // namespace

std::vector<float> dequantize(const GgufMatrix<BlockQ5K>& m) {
    std::vector<float> w(static_cast<std::size_t>(m.rows) * m.k());
    q5k_walk(m, [&](std::size_t pos, float dsc, float q, float dm) {
        const float product = dsc * q; // exact
        w[pos]              = product - dm;
    });
    return w;
}

std::vector<float> q5k_magnitudes(const GgufMatrix<BlockQ5K>& m) {
    std::vector<float> w(static_cast<std::size_t>(m.rows) * m.k());
    q5k_walk(m, [&](std::size_t pos, float dsc, float q, float dm) {
        w[pos] = std::fabs(dsc * q) + std::fabs(dm);
    });
    return w;
}

// --- Packing ------------------------------------------------------------------------------------

template <class Codec>
std::vector<std::uint8_t> pack_gate_up(const GgufMatrix<typename Codec::Block>& gate,
                                       const GgufMatrix<typename Codec::Block>& up) {
    if (gate.rows != kInter || up.rows != kInter || gate.kb != kGateUpKb || up.kb != kGateUpKb) {
        throw std::invalid_argument("pack_gate_up: gate and up must be [2304][5120]");
    }
    std::vector<std::uint8_t> plane;
    pack_plane<Codec>(kGateUpTiles, kGateUpKb, plane,
                      [&](int m, int rho, int q) -> const typename Codec::Block& {
                          return rho < 8 ? gate.at(8 * m + rho, q) : up.at(8 * m + rho - 8, q);
                      });
    return plane;
}

template <class Codec>
std::vector<std::uint8_t> pack_down(const GgufMatrix<typename Codec::Block>& down) {
    if (down.rows != kHidden || down.kb != kDownKb) {
        throw std::invalid_argument("pack_down: down must be [5120][2304]");
    }
    std::vector<std::uint8_t> plane;
    pack_plane<Codec>(kDownTiles, kDownKb, plane,
                      [&](int m, int rho, int q) -> const typename Codec::Block& {
                          return down.at(kTileRows * m + rho, q);
                      });
    return plane;
}

template std::vector<std::uint8_t> pack_gate_up<Iq2Xxs>(const GgufMatrix<BlockIq2Xxs>&,
                                                        const GgufMatrix<BlockIq2Xxs>&);
template std::vector<std::uint8_t> pack_gate_up<Iq2Xs>(const GgufMatrix<BlockIq2Xs>&,
                                                       const GgufMatrix<BlockIq2Xs>&);
template std::vector<std::uint8_t> pack_gate_up<Iq1M>(const GgufMatrix<BlockIq1M>&,
                                                      const GgufMatrix<BlockIq1M>&);
template std::vector<std::uint8_t> pack_down<Iq2Xxs>(const GgufMatrix<BlockIq2Xxs>&);
template std::vector<std::uint8_t> pack_down<Iq2Xs>(const GgufMatrix<BlockIq2Xs>&);
template std::vector<std::uint8_t> pack_down<Iq1M>(const GgufMatrix<BlockIq1M>&);

// --- Activations --------------------------------------------------------------------------------

void Activations::fill_sums() {
    sum.assign(static_cast<std::size_t>(tokens) * groups(), 0.0F);
    for (int t = 0; t < tokens; ++t) {
        for (int g = 0; g < groups(); ++g) {
            int s = 0;
            for (int i = 0; i < kSubK; ++i) {
                s +=
                    code[static_cast<std::size_t>(t) * k + static_cast<std::size_t>(g * kSubK + i)];
            }
            sum[static_cast<std::size_t>(t) * groups() + g] =
                scale[static_cast<std::size_t>(t) * groups() + g] * static_cast<float>(s);
        }
    }
}

Activations quantize_activations(const std::vector<float>& x, int tokens, int k) {
    Activations a{tokens,
                  k,
                  std::vector<std::int8_t>(static_cast<std::size_t>(tokens) * k),
                  std::vector<float>(static_cast<std::size_t>(tokens) * (k / kSubK)),
                  {}};
    for (int t = 0; t < tokens; ++t) {
        for (int g = 0; g < k / kSubK; ++g) {
            const float* v =
                x.data() + static_cast<std::size_t>(t) * k + static_cast<std::size_t>(g * kSubK);
            float amax = 0.0F;
            for (int i = 0; i < kSubK; ++i) { amax = std::max(amax, std::fabs(v[i])); }
            const float s                                         = a8_scale(amax);
            a.scale[static_cast<std::size_t>(t) * a.groups() + g] = s;
            for (int i = 0; i < kSubK; ++i) {
                a.code[static_cast<std::size_t>(t) * k + static_cast<std::size_t>(g * kSubK + i)] =
                    static_cast<std::int8_t>(a8_code(v[i], s));
            }
        }
    }
    a.fill_sums();
    return a;
}

Activations random_activations(int tokens, int k, std::mt19937_64& rng) {
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_int_distribution<int> outlier(0, 255);
    std::vector<float> x(static_cast<std::size_t>(tokens) * k);
    for (auto& v : x) { v = normal(rng) * (outlier(rng) == 0 ? 12.0F : 1.0F); }
    return quantize_activations(x, tokens, k);
}

// --- Reference and criteria ---------------------------------------------------------------------

DotReference reference_dot(const std::vector<float>& w, int rows, int k, const Activations& a,
                           const std::vector<float>* error_scale) {
    if (a.k != k) { throw std::invalid_argument("reference_dot: K mismatch"); }
    DotReference ref{a.tokens, rows, std::vector<double>(static_cast<std::size_t>(a.tokens) * rows),
                     std::vector<double>(static_cast<std::size_t>(a.tokens) * rows)};
    std::vector<double> av(static_cast<std::size_t>(k));
    for (int t = 0; t < a.tokens; ++t) {
        for (int i = 0; i < k; ++i) { av[i] = a.value(t, i); }
        for (int row = 0; row < rows; ++row) {
            const float* wr = w.data() + static_cast<std::size_t>(row) * k;
            const float* er = error_scale != nullptr
                                  ? error_scale->data() + static_cast<std::size_t>(row) * k
                                  : wr;
            double s        = 0.0;
            double mag      = 0.0;
            for (int i = 0; i < k; ++i) {
                s += static_cast<double>(wr[i]) * av[i];
                mag += std::fabs(static_cast<double>(er[i]) * av[i]);
            }
            ref.value[static_cast<std::size_t>(t) * rows + row]     = s;
            ref.magnitude[static_cast<std::size_t>(t) * rows + row] = mag;
        }
    }
    return ref;
}

double fp32_accumulation_tolerance(int terms) { return (terms + 16) * kUnitRoundoff; }

void print_verdict(const Verdict& v) {
    std::printf("  %-6s %-58s checked %9lld  worst %.3f of tolerance\n", v.ok() ? "PASS" : "FAIL",
                v.what.c_str(), v.checked, v.worst);
}

namespace {

void record(Verdict& v, double error, double allowed) {
    ++v.checked;
    const double ratio = allowed > 0.0 ? error / allowed : (error > 0.0 ? 1e300 : 0.0);
    v.worst            = std::max(v.worst, ratio);
    if (!(ratio <= 1.0)) { ++v.failures; }
}

} // namespace

Verdict check_dot(const std::string& what, const float* got, const DotReference& ref,
                  double tolerance, const float* weights) {
    Verdict v{what};
    for (int t = 0; t < ref.tokens; ++t) {
        const double w = weights != nullptr ? weights[t] : 1.0;
        for (int row = 0; row < ref.rows; ++row) {
            const std::size_t i  = static_cast<std::size_t>(t) * ref.rows + row;
            const double expect  = w * ref.value[i];
            const double allowed = std::fabs(w) * (tolerance * ref.magnitude[i]) +
                                   2.0 * kUnitRoundoff * std::fabs(expect) + 1e-37;
            record(v, std::fabs(static_cast<double>(got[i]) - expect), allowed);
        }
    }
    return v;
}

std::vector<Verdict> check_gate_up(const std::string& what, const GateUpOutputs& got,
                                   const DotReference& gate_ref, const DotReference& up_ref,
                                   double tolerance) {
    std::vector<Verdict> out;
    out.push_back(check_dot(what + " gate", got.gate.data(), gate_ref, tolerance));
    out.push_back(check_dot(what + " up", got.up.data(), up_ref, tolerance));
    const int tokens = gate_ref.tokens;
    Verdict h{what + " h = SiLU(min(g,10)) * clamp(u,+-10)"};
    for (int t = 0; t < tokens; ++t) {
        for (int row = 0; row < kInter; ++row) {
            const std::size_t i = static_cast<std::size_t>(t) * kInter + row;
            const double g      = std::min(gate_ref.value[i], 10.0);
            const double u      = std::clamp(up_ref.value[i], -10.0, 10.0);
            const double silu_g = g / (1.0 + std::exp(-g));
            const double expect = silu_g * u;
            const double tol_g  = tolerance * gate_ref.magnitude[i] +
                                  2.0 * kUnitRoundoff * std::fabs(gate_ref.value[i]);
            const double tol_u =
                tolerance * up_ref.magnitude[i] + 2.0 * kUnitRoundoff * std::fabs(up_ref.value[i]);
            const double allowed = 1.1 * std::fabs(u) * tol_g + std::fabs(silu_g) * tol_u +
                                   16.0 * kUnitRoundoff * std::fabs(expect) + 1e-37;
            record(h, std::fabs(static_cast<double>(got.h[i]) - expect), allowed);
        }
    }
    out.push_back(h);
    Verdict q{what + " A8(h) codes and scales (exact)"};
    for (int t = 0; t < tokens; ++t) {
        for (int g = 0; g < kInter / kSubK; ++g) {
            const float* hv = got.h.data() + static_cast<std::size_t>(t) * kInter +
                              static_cast<std::size_t>(g * kSubK);
            float amax      = 0.0F;
            for (int i = 0; i < kSubK; ++i) { amax = std::max(amax, std::fabs(hv[i])); }
            const float s = a8_scale(amax);
            record(q, got.hs[static_cast<std::size_t>(t) * (kInter / kSubK) + g] == s ? 0.0 : 1.0,
                   0.0);
            for (int i = 0; i < kSubK; ++i) {
                const std::int8_t code = got.hq[static_cast<std::size_t>(t) * kInter +
                                                static_cast<std::size_t>(g * kSubK + i)];
                record(q, code == a8_code(hv[i], s) ? 0.0 : 1.0, 0.0);
            }
        }
    }
    out.push_back(q);
    return out;
}

Activations down_inputs(const GateUpOutputs& got, int tokens) {
    Activations a{tokens, kInter, got.hq, got.hs, {}};
    a.fill_sums();
    return a;
}

void gate_up_epilogue(GateUpOutputs& out, int tokens) {
    out.h.assign(static_cast<std::size_t>(tokens) * kInter, 0.0F);
    for (std::size_t i = 0; i < out.h.size(); ++i) {
        out.h[i] = clamped_swiglu(out.gate[i], out.up[i]);
    }
    const Activations a = quantize_activations(out.h, tokens, kInter);
    out.hq              = a.code;
    out.hs              = a.scale;
}

// --- Emulation ----------------------------------------------------------------------------------

template <class Codec>
void emulate_tile(Device device, const std::uint8_t* tile_chunks, int kb, const Activations& a,
                  const typename Codec::GridWord* grid, float (&out)[kTileRows * 8]) {
    if (a.tokens < 1 || a.tokens > 8) { throw std::invalid_argument("emulate_tile: 1..8 tokens"); }
    if (device == Device::Sm120) {
        emulate_tile_sm120<Codec>(tile_chunks, kb, a, grid, out);
    } else if (a.tokens <= 4) {
        emulate_tile_gfx1201_simt<Codec>(tile_chunks, kb, a, grid, out);
    } else {
        emulate_tile_gfx1201_wmma<Codec>(tile_chunks, kb, a, grid, out);
    }
}

void emulate_q5k_tile(const std::uint8_t* matrix, int kb, int tile, const Activations& a,
                      float (&out)[kTileRows * 8]) {
    float acc[kLanes][2][2] = {};
    for (int q = 0; q < kb; ++q) {
        Q5k::RowRaw raw[kLanes][2];
        for (int lane = 0; lane < kLanes; ++lane) {
            for (int r = 0; r < 2; ++r) {
                const std::size_t row = static_cast<std::size_t>(tile) * kTileRows +
                                        static_cast<std::size_t>((lane >> 2) + 8 * r);
                const HostLoader loader{matrix + (row * kb + q) * Q5k::kBlockBytes};
                raw[lane][r] = Q5k::load_row(loader, 0, lane & 3);
            }
        }
        for (int j = 0; j < 8; ++j) {
            std::uint32_t af[kLanes][4];
            std::uint32_t bf[kLanes][2];
            for (int lane = 0; lane < kLanes; ++lane) {
                const int g = lane >> 2;
                const int t = lane & 3;
                std::uint32_t w0[2];
                std::uint32_t w1[2];
                Q5k::decode(raw[lane][0], j, w0);
                Q5k::decode(raw[lane][1], j, w1);
                af[lane][0] = w0[0];
                af[lane][1] = w1[0];
                af[lane][2] = w0[1];
                af[lane][3] = w1[1];
                if (g < a.tokens) {
                    const std::int8_t* p =
                        a.code.data() + static_cast<std::size_t>(g) * a.k +
                        static_cast<std::size_t>(q * kSuperK + kSubK * j + 8 * t);
                    bf[lane][0] = load_u32(p);
                    bf[lane][1] = load_u32(p + 4);
                } else {
                    bf[lane][0] = bf[lane][1] = 0;
                }
            }
            int d[kLanes][4];
            mma_m16n8k32(af, bf, d);
            for (int lane = 0; lane < kLanes; ++lane) {
                const int t = lane & 3;
                for (int r = 0; r < 2; ++r) {
                    float dsc = 0.0F;
                    float dm  = 0.0F;
                    Q5k::scales(raw[lane][r], j, dsc, dm);
                    for (int jj = 0; jj < 2; ++jj) {
                        const int tk = 2 * t + jj;
                        if (tk >= a.tokens) { continue; }
                        const std::size_t gi = static_cast<std::size_t>(tk) * a.groups() +
                                               static_cast<std::size_t>(q * 8 + j);
                        float& v             = acc[lane][r][jj];
                        v = std::fma(static_cast<float>(d[lane][2 * r + jj]), dsc * a.scale[gi], v);
                        v = std::fma(-dm, a.sum[gi], v);
                    }
                }
            }
        }
    }
    std::fill(std::begin(out), std::end(out), 0.0F);
    for (int lane = 0; lane < kLanes; ++lane) {
        const int g = lane >> 2;
        const int t = lane & 3;
        for (int r = 0; r < 2; ++r) {
            for (int jj = 0; jj < 2; ++jj) { out[(g + 8 * r) * 8 + 2 * t + jj] = acc[lane][r][jj]; }
        }
    }
}

template <class Codec>
GateUpOutputs emulate_gate_up(Device device, const std::vector<std::uint8_t>& plane,
                              const Activations& x) {
    const auto grid = make_grid<Codec>();
    GateUpOutputs out;
    out.gate.assign(static_cast<std::size_t>(x.tokens) * kInter, 0.0F);
    out.up.assign(out.gate.size(), 0.0F);
    for (int m = 0; m < kGateUpTiles; ++m) {
        float tile[kTileRows * 8];
        emulate_tile<Codec>(
            device, plane.data() + static_cast<std::size_t>(m) * kGateUpKb * Codec::kChunkBytes,
            kGateUpKb, x, grid.data(), tile);
        for (int rho = 0; rho < 8; ++rho) {
            for (int t = 0; t < x.tokens; ++t) {
                out.gate[static_cast<std::size_t>(t) * kInter +
                         static_cast<std::size_t>(8 * m + rho)] = tile[rho * 8 + t];
                out.up[static_cast<std::size_t>(t) * kInter +
                       static_cast<std::size_t>(8 * m + rho)]   = tile[(rho + 8) * 8 + t];
            }
        }
    }
    gate_up_epilogue(out, x.tokens);
    return out;
}

template <class Codec>
std::vector<float> emulate_down(Device device, const std::vector<std::uint8_t>& plane,
                                const Activations& h, const std::vector<float>& weights) {
    const auto grid = make_grid<Codec>();
    std::vector<float> y(static_cast<std::size_t>(h.tokens) * kHidden, 0.0F);
    for (int m = 0; m < kDownTiles; ++m) {
        float tile[kTileRows * 8];
        emulate_tile<Codec>(
            device, plane.data() + static_cast<std::size_t>(m) * kDownKb * Codec::kChunkBytes,
            kDownKb, h, grid.data(), tile);
        for (int rho = 0; rho < kTileRows; ++rho) {
            for (int t = 0; t < h.tokens; ++t) {
                y[static_cast<std::size_t>(t) * kHidden +
                  static_cast<std::size_t>(kTileRows * m + rho)] = weights[t] * tile[rho * 8 + t];
            }
        }
    }
    return y;
}

#define M0_INSTANTIATE(C)                                                                          \
    template void emulate_tile<C>(Device, const std::uint8_t*, int, const Activations&,            \
                                  const C::GridWord*, float (&)[kTileRows * 8]);                   \
    template GateUpOutputs emulate_gate_up<C>(Device, const std::vector<std::uint8_t>&,            \
                                              const Activations&);                                 \
    template std::vector<float> emulate_down<C>(Device, const std::vector<std::uint8_t>&,          \
                                                const Activations&, const std::vector<float>&);
M0_INSTANTIATE(Iq2Xxs)
M0_INSTANTIATE(Iq2Xs)
M0_INSTANTIATE(Iq1M)
#undef M0_INSTANTIATE

} // namespace m0
