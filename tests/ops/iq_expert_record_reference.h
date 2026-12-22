#pragma once

// Test-side reference of the DeepSeek-V4.1-Flash expert record (ninfer/ops/iq_expert_record.h):
// synthetic GGUF super-blocks of IQ1_M, IQ2_XXS and IQ2_XS and MXFP4_E2M1 row segments (eight
// UE8M0 scales, then 128 bytes of E2M1 code pairs; storage-layouts.md Section 8.6), MXB3_BOOK64
// segments (ops/mxb3_record_reference.h), their
// dequantization by the ggml formulas (ggml-quants.c dequantize_row_*) straight from the
// normative codebooks or by the OCP MX formula, and a packer that writes the record's chunk
// streams from the segments as the header lays them out. The dequantizer shares no code with the
// packer or any kernel decode beyond the codebooks and FP16 conversion; the unpacker inverts the
// packer for stored records. Pure host code.

#include "ninfer/ops/iq_expert_record.h"
#include "ops/kernel/iq_grids.h"
#include "ops/mxb3_record_reference.h"
#include "ops/vq4b6_record_reference.h"
#include "ops/vq4b7_record_reference.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <span>
#include <vector>

namespace ninfer::test::iq_record {

using ops::IqExpertCodec;

inline constexpr int kSuperK   = ops::kIqSuperK;
inline constexpr int kTileRows = ops::kIqTileRows;

[[nodiscard]] inline int block_bytes(IqExpertCodec codec) {
    switch (codec) {
    case IqExpertCodec::Iq1M:
        return 56;
    case IqExpertCodec::Iq2Xxs:
        return 66;
    case IqExpertCodec::Iq2Xs:
        return 74;
    case IqExpertCodec::Mxb3:
        return kMxb3SegmentBytes;
    case IqExpertCodec::Vq4b6:
        return kVq4b6SegmentBytes;
    case IqExpertCodec::Vq4b7:
        return kVq4b7SegmentBytes;
    case IqExpertCodec::Mxfp4:
        return 136;
    }
    throw std::invalid_argument("block_bytes: codec");
}

inline double half_value(std::uint16_t h) {
    const int exponent = (h >> 10) & 0x1F;
    const int mantissa = h & 0x3FF;
    const double magnitude =
        exponent == 0 ? std::ldexp(mantissa, -24) : std::ldexp(1024 + mantissa, exponent - 25);
    return (h & 0x8000) != 0 ? -magnitude : magnitude;
}

inline std::uint16_t load16(const std::uint8_t* p) {
    std::uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline std::uint32_t load32(const std::uint8_t* p) {
    std::uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// The ksigns_iq2xs entry: the 7 stored sign bits plus an eighth making the count even.
inline int ksign(int s7) {
    int negatives = 0;
    for (int j = 0; j < 7; ++j) { negatives += (s7 >> j) & 1; }
    return s7 | ((negatives % 2) << 7);
}

inline int grid_byte(std::uint64_t entry, int j) {
    return static_cast<int>((entry >> (8 * j)) & 0xFF);
}

// IQ1_M's FP16 super-block scale, scattered over the top nibbles of its four scale words.
inline std::uint16_t iq1m_d(const std::uint8_t* block) {
    std::uint16_t sc[4];
    std::memcpy(sc, block + 48, sizeof(sc));
    return static_cast<std::uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) |
                                      ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
}

// The 256 weights of one GGUF super-block (ggml-quants.c; every value is exact in double) or other
// row segment. `table` is the decode table of a codec whose planes hold one.
inline void dequantize_block(IqExpertCodec codec, const std::uint8_t* b, double* y,
                             const std::uint8_t* table = nullptr) {
    switch (codec) {
    case IqExpertCodec::Iq2Xxs: {
        // block_iq2_xxs: d, qs[32] (u16); per sub-block aux0 (4 grid indices), aux1 (4 x 7 sign
        // bits, 4-bit scale on top).
        const double d = half_value(load16(b));
        for (int ib = 0; ib < 8; ++ib) {
            const std::uint32_t aux0 = load32(b + 2 + 8 * std::ptrdiff_t{ib});
            const std::uint32_t aux1 = load32(b + 2 + 8 * std::ptrdiff_t{ib} + 4);
            const double db          = d * (0.5 + static_cast<double>(aux1 >> 28)) * 0.25;
            for (int l = 0; l < 4; ++l) {
                const std::uint64_t grid = ops::iq::kIq2xxsGrid[(aux0 >> (8 * l)) & 0xFF];
                const int signs          = ksign(static_cast<int>((aux1 >> (7 * l)) & 127));
                for (int j = 0; j < 8; ++j) {
                    *y++ = db * grid_byte(grid, j) * ((signs >> j) & 1 ? -1.0 : 1.0);
                }
            }
        }
        return;
    }
    case IqExpertCodec::Iq2Xs: {
        // block_iq2_xs: d, qs[32] (u16: 9-bit grid index, 7-bit signs), scales[8].
        const double d = half_value(load16(b));
        for (int ib = 0; ib < 8; ++ib) {
            const int scales   = b[66 + ib];
            const double db[2] = {d * (0.5 + (scales & 0xF)) * 0.25,
                                  d * (0.5 + (scales >> 4)) * 0.25};
            for (int l = 0; l < 4; ++l) {
                const std::uint16_t code = load16(b + 2 + 2 * std::ptrdiff_t{4 * ib + l});
                const std::uint64_t grid = ops::iq::kIq2xsGrid[code & 511];
                const int signs          = ksign(code >> 9);
                for (int j = 0; j < 8; ++j) {
                    *y++ = db[l / 2] * grid_byte(grid, j) * ((signs >> j) & 1 ? -1.0 : 1.0);
                }
            }
        }
        return;
    }
    case IqExpertCodec::Iq1M: {
        // block_iq1_m: qs[32], qh[16], scales[8] (four u16, 3-bit scales and d's nibbles).
        std::uint16_t sc[4];
        std::memcpy(sc, b + 48, sizeof(sc));
        const double d = half_value(iq1m_d(b));
        for (int ib = 0; ib < 8; ++ib) {
            const double dl[2]     = {d * (2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) + 1),
                                      d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1)};
            const std::uint8_t* qs = b + 4 * std::ptrdiff_t{ib};
            const std::uint8_t* qh = b + 32 + 2 * std::ptrdiff_t{ib};
            const int idx[4] = {qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700),
                                qs[2] | ((qh[1] << 8) & 0x700), qs[3] | ((qh[1] << 4) & 0x700)};
            const double delta[4] = {qh[0] & 0x08 ? -0.125 : 0.125, qh[0] & 0x80 ? -0.125 : 0.125,
                                     qh[1] & 0x08 ? -0.125 : 0.125, qh[1] & 0x80 ? -0.125 : 0.125};
            for (int l = 0; l < 4; ++l) {
                for (int j = 0; j < 8; ++j) {
                    const auto g =
                        static_cast<std::int8_t>(grid_byte(ops::iq::kIq1sGrid[idx[l]], j));
                    *y++ = dl[l / 2] * (g + delta[l]);
                }
            }
        }
        return;
    }
    case IqExpertCodec::Mxb3:
        mxb3_dequantize_segment(b, y);
        return;
    case IqExpertCodec::Vq4b6:
        vq4b6_dequantize_segment(b, table, y);
        return;
    case IqExpertCodec::Vq4b7:
        vq4b7_dequantize_segment(b, table, y);
        return;
    case IqExpertCodec::Mxfp4: {
        // OCP MX: weight 32 ib + k is E2M1(code) * 2^(scale[ib] - 127); code of weight j in the
        // low (j even) or high nibble of byte 8 + j / 2.
        static constexpr double kE2m1[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
        for (int j = 0; j < kSuperK; ++j) {
            const unsigned code = (b[8 + j / 2] >> (4 * (j % 2))) & 0xFU;
            const double value  = (code & 8U) != 0 ? -kE2m1[code & 7U] : kE2m1[code & 7U];
            *y++                = std::ldexp(value, static_cast<int>(b[j / 32]) - 127);
        }
        return;
    }
    }
}

// An FP16 value with a random mantissa, exponent field in [min_exp, max_exp] and a quarter of
// them negative.
inline std::uint16_t random_half(std::mt19937_64& rng, int min_exp, int max_exp) {
    std::uniform_int_distribution<int> exponent(min_exp, max_exp);
    std::uniform_int_distribution<int> mantissa(0, 1023);
    std::uniform_int_distribution<int> coin(0, 3);
    return static_cast<std::uint16_t>(((coin(rng) == 0 ? 1 : 0) << 15) | (exponent(rng) << 10) |
                                      mantissa(rng));
}

// A random GGUF super-block. The codes are uniform; the super-block scales (2^-12 .. 2^-9 for
// IQ2, 2^-10 .. 2^-7 for IQ1_M, whose levels are eight times smaller) keep gate and up sums of
// O(10) against unit activations, so the SwiGLU clamps bind for some rows and not others.
//
// An MXFP4 segment takes uniform codes and UE8M0 scales of 2^-6 .. 2^-4 (sums of the same order),
// except that one sub-block in 64 takes 0 or 1 (the subnormal FP32 scales 2^-128, 2^-127), one in
// 64 a scale 2^-12 .. 2^-7 and one in 64 a scale 2^-3 .. 2^0, so the decode of every scale class
// is exercised without the large scales dominating the sums.
inline void random_block(IqExpertCodec codec, std::mt19937_64& rng, std::uint8_t* b) {
    if (codec == IqExpertCodec::Mxb3) {
        mxb3_random_segment(rng, b);
        return;
    }
    if (codec == IqExpertCodec::Vq4b6) {
        vq4b6_random_segment(rng, b);
        return;
    }
    if (codec == IqExpertCodec::Vq4b7) {
        vq4b7_random_segment(rng, b);
        return;
    }
    const int bytes = block_bytes(codec);
    for (int i = 0; i < bytes; ++i) { b[i] = static_cast<std::uint8_t>(rng()); }
    if (codec == IqExpertCodec::Mxfp4) {
        std::uniform_int_distribution<int> roll(0, 63);
        std::uniform_int_distribution<int> typical(121, 123);
        std::uniform_int_distribution<int> small(115, 120);
        std::uniform_int_distribution<int> large(124, 127);
        for (int ib = 0; ib < 8; ++ib) {
            const int r = roll(rng);
            b[ib]       = static_cast<std::uint8_t>(r == 0   ? roll(rng) % 2
                                                    : r == 1 ? small(rng)
                                                    : r == 2 ? large(rng)
                                                             : typical(rng));
        }
        return;
    }
    if (codec == IqExpertCodec::Iq1M) {
        const std::uint16_t d = random_half(rng, 5, 8);
        std::uint16_t sc[4];
        std::memcpy(sc, b + 48, sizeof(sc));
        for (int i = 0; i < 4; ++i) {
            sc[i] = static_cast<std::uint16_t>((sc[i] & 0x0FFF) | (((d >> (4 * i)) & 0xF) << 12));
        }
        std::memcpy(b + 48, sc, sizeof(sc));
    } else {
        const std::uint16_t d = random_half(rng, 3, 6);
        std::memcpy(b, &d, sizeof(d));
    }
}

// One GGUF matrix: rows x kb super-blocks, row-major.
// gate and up are one plane, so they hold the same table.
struct Matrix {
    IqExpertCodec codec = IqExpertCodec::Iq1M;
    int rows            = 0;
    int kb              = 0;
    std::vector<std::uint8_t> blocks;
    std::vector<std::uint8_t> table; // Its plane's decode table; empty for most codecs.

    [[nodiscard]] const std::uint8_t* block(int row, int k_block) const {
        return blocks.data() + (static_cast<std::size_t>(row) * kb + k_block) *
                                   static_cast<std::size_t>(block_bytes(codec));
    }

    [[nodiscard]] int k() const { return kb * kSuperK; }
};

inline Matrix random_matrix(IqExpertCodec codec, int rows, int kb, std::mt19937_64& rng) {
    Matrix m{codec, rows, kb,
             std::vector<std::uint8_t>(static_cast<std::size_t>(rows) * kb * block_bytes(codec)),
             std::vector<std::uint8_t>(
                 static_cast<std::size_t>(ops::iq_codec_traits(codec).table_bytes))};
    if (codec == IqExpertCodec::Vq4b6) { vq4b6_random_table(rng, m.table.data()); }
    if (codec == IqExpertCodec::Vq4b7) { vq4b7_random_table(rng, m.table.data()); }
    for (int row = 0; row < rows; ++row) {
        for (int q = 0; q < kb; ++q) {
            random_block(codec, rng,
                         m.blocks.data() + (static_cast<std::size_t>(row) * kb + q) *
                                               static_cast<std::size_t>(block_bytes(codec)));
        }
    }
    return m;
}

// Row-major FP32 values [rows][K] (each exact: at most 11 significant bits times an FP16 scale).
inline std::vector<float> dequantize(const Matrix& m) {
    std::vector<float> w(static_cast<std::size_t>(m.rows) * m.k());
    double block[kSuperK];
    for (int row = 0; row < m.rows; ++row) {
        for (int q = 0; q < m.kb; ++q) {
            dequantize_block(m.codec, m.block(row, q), block, m.table.data());
            float* out = w.data() + static_cast<std::size_t>(row) * m.k() +
                         static_cast<std::size_t>(q) * kSuperK;
            for (int i = 0; i < kSuperK; ++i) {
                out[i] = static_cast<float>(block[i]);
                if (static_cast<double>(out[i]) != block[i]) {
                    throw std::logic_error("dequantize: weight not exact in FP32");
                }
            }
        }
    }
    return w;
}

// --- Packer (the chunk streams of storage-layouts.md Section 8, iq-lane-tiles-v1) ----------------

inline void put16(std::uint8_t* out, std::uint16_t v) { std::memcpy(out, &v, sizeof(v)); }

inline void put32(std::uint8_t* out, std::uint32_t v) { std::memcpy(out, &v, sizeof(v)); }

inline void put64(std::uint8_t* out, std::uint64_t v) { std::memcpy(out, &v, sizeof(v)); }

// One chunk from its 16 rows' super-blocks (rows[rho] is local row rho's GGUF block).
inline void pack_chunk(IqExpertCodec codec, const std::uint8_t* const (&rows)[kTileRows],
                       std::uint8_t* out) {
    if (codec == IqExpertCodec::Mxb3) {
        mxb3_pack_chunk(rows, out);
        return;
    }
    if (codec == IqExpertCodec::Vq4b6) {
        vq4b6_pack_chunk(rows, out);
        return;
    }
    if (codec == IqExpertCodec::Vq4b7) {
        vq4b7_pack_chunk(rows, out);
        return;
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int t = lane & 3;
        switch (codec) {
        case IqExpertCodec::Mxb3:
        case IqExpertCodec::Vq4b6:
        case IqExpertCodec::Vq4b7:
            break; // packed above
        case IqExpertCodec::Iq2Xxs: {
            std::uint8_t idx[16]  = {};
            std::uint64_t half[2] = {0, 0};
            for (int ib = 0; ib < 8; ++ib) {
                for (int r = 0; r < 2; ++r) {
                    const std::uint8_t* b  = rows[g + 8 * r];
                    const std::uint32_t a0 = load32(b + 2 + 8 * std::ptrdiff_t{ib});
                    const std::uint32_t a1 = load32(b + 2 + 8 * std::ptrdiff_t{ib} + 4);
                    idx[2 * ib + r]        = static_cast<std::uint8_t>(a0 >> (8 * t));
                    half[ib >> 2] |= static_cast<std::uint64_t>((a1 >> (7 * t)) & 0x7FU)
                                     << (7 * (2 * (ib & 3) + r));
                }
            }
            for (int k = 0; k < 2; ++k) {
                for (int r = 0; r < 2; ++r) {
                    const std::uint32_t ls =
                        load32(rows[g + 8 * r] + 2 + 8 * std::ptrdiff_t{2 * t + k} + 4) >> 28;
                    half[k] |= static_cast<std::uint64_t>(ls) << (56 + 4 * r);
                }
            }
            std::memcpy(out + 16 * std::ptrdiff_t{lane}, idx, sizeof(idx));
            put64(out + 512 + 16 * std::ptrdiff_t{lane}, half[0]);
            put64(out + 512 + 16 * std::ptrdiff_t{lane} + 8, half[1]);
            if (t == 0) {
                for (int r = 0; r < 2; ++r) {
                    put16(out + 1024 + 4 * std::ptrdiff_t{g} + 2 * std::ptrdiff_t{r},
                          load16(rows[g + 8 * r]));
                }
            }
            break;
        }
        case IqExpertCodec::Iq2Xs: {
            std::uint16_t codes[16] = {};
            for (int ib = 0; ib < 8; ++ib) {
                for (int r = 0; r < 2; ++r) {
                    codes[2 * ib + r] =
                        load16(rows[g + 8 * r] + 2 + 2 * std::ptrdiff_t{4 * ib + t});
                }
            }
            std::uint32_t scale_word = 0;
            for (int k = 0; k < 2; ++k) {
                for (int r = 0; r < 2; ++r) {
                    scale_word |= static_cast<std::uint32_t>(rows[g + 8 * r][66 + 2 * t + k])
                                  << (8 * (2 * k + r));
                }
            }
            std::memcpy(out + 16 * std::ptrdiff_t{lane}, codes, 16);
            std::memcpy(out + 512 + 16 * std::ptrdiff_t{lane}, codes + 8, 16);
            put32(out + 1024 + 4 * std::ptrdiff_t{lane}, scale_word);
            if (t == 0) {
                for (int r = 0; r < 2; ++r) {
                    put16(out + 1152 + 4 * std::ptrdiff_t{g} + 2 * std::ptrdiff_t{r},
                          load16(rows[g + 8 * r]));
                }
            }
            break;
        }
        case IqExpertCodec::Mxfp4: {
            for (int e = 0; e < 16; ++e) {
                const std::uint8_t* b = rows[g + 8 * (e & 1)];
                const int ib          = e >> 1;
                std::memcpy(out + 512 * std::ptrdiff_t{e >> 2} + 16 * std::ptrdiff_t{lane} +
                                4 * std::ptrdiff_t{e & 3},
                            b + 8 + 16 * std::ptrdiff_t{ib} + 4 * std::ptrdiff_t{t}, 4);
            }
            if (t == 0) {
                for (int r = 0; r < 2; ++r) {
                    for (int ib = 0; ib < 8; ++ib) {
                        out[2048 + 16 * g + 8 * r + ib] = rows[g + 8 * r][ib];
                    }
                }
            }
            break;
        }
        case IqExpertCodec::Iq1M: {
            std::uint8_t qs[16] = {};
            std::uint64_t qh    = 0;
            for (int ib = 0; ib < 8; ++ib) {
                for (int r = 0; r < 2; ++r) {
                    const std::uint8_t* b = rows[g + 8 * r];
                    const int e           = 2 * ib + r;
                    qs[e]                 = b[4 * ib + t];
                    const std::uint64_t nibble =
                        (b[32 + 2 * ib + (t >> 1)] >> (4 * (t & 1))) & 0xFU;
                    qh |= nibble << (4 * e);
                }
            }
            std::memcpy(out + 16 * std::ptrdiff_t{lane}, qs, sizeof(qs));
            put64(out + 512 + 8 * std::ptrdiff_t{lane}, qh);
            if (t == 0) {
                std::uint32_t fields[3] = {0, 0, 0};
                for (int r = 0; r < 2; ++r) {
                    const std::uint8_t* b = rows[g + 8 * r];
                    std::uint16_t sc[4];
                    std::memcpy(sc, b + 48, sizeof(sc));
                    for (int ib = 0; ib < 8; ++ib) {
                        for (int h = 0; h < 2; ++h) {
                            const std::uint32_t s = (sc[ib / 2] >> (6 * (ib % 2) + 3 * h)) & 7U;
                            const int p           = 3 * (16 * r + 2 * ib + h);
                            fields[p >> 5] |= s << (p & 31);
                            if ((p & 31) > 29) { fields[(p >> 5) + 1] |= s >> (32 - (p & 31)); }
                        }
                    }
                    put16(out + 864 + 4 * std::ptrdiff_t{g} + 2 * std::ptrdiff_t{r}, iq1m_d(b));
                }
                for (int i = 0; i < 3; ++i) {
                    put32(out + 768 + 12 * std::ptrdiff_t{g} + 4 * std::ptrdiff_t{i}, fields[i]);
                }
            }
            break;
        }
        }
    }
}

// One expert's GGUF matrices: gate and up [2304][5120], down [5120][2304].
struct Expert {
    Matrix gate;
    Matrix up;
    Matrix down;
};

inline Expert random_expert(ops::IqExpertCodecPair pair, std::mt19937_64& rng) {
    Expert expert{random_matrix(pair.gate_up, ops::kIqExpertIntermediate, ops::kIqGateUpKb, rng),
                  random_matrix(pair.gate_up, ops::kIqExpertIntermediate, ops::kIqGateUpKb, rng),
                  random_matrix(pair.down, ops::kIqExpertHidden, ops::kIqDownKb, rng)};
    expert.up.table = expert.gate.table;
    return expert;
}

// The record bytes of an expert (ninfer/ops/iq_expert_record.h).
inline std::vector<std::uint8_t> pack_record(const Expert& expert) {
    const ops::IqExpertCodecPair pair{expert.gate.codec, expert.down.codec};
    std::vector<std::uint8_t> record(static_cast<std::size_t>(ops::iq_expert_record_bytes(pair)),
                                     0);
    const auto gate_up_chunk = static_cast<std::size_t>(ops::iq_expert_chunk_bytes(pair.gate_up));
    const auto down_chunk    = static_cast<std::size_t>(ops::iq_expert_chunk_bytes(pair.down));
    for (int m = 0; m < ops::kIqGateUpTiles; ++m) {
        for (int q = 0; q < ops::kIqGateUpKb; ++q) {
            const std::uint8_t* rows[kTileRows];
            for (int rho = 0; rho < kTileRows; ++rho) {
                rows[rho] = rho < 8 ? expert.gate.block(8 * m + rho, q)
                                    : expert.up.block(8 * m + rho - 8, q);
            }
            pack_chunk(pair.gate_up, rows,
                       record.data() +
                           (static_cast<std::size_t>(m) * ops::kIqGateUpKb + q) * gate_up_chunk);
        }
    }
    std::uint8_t* down = record.data() + ops::iq_gate_up_plane_bytes(pair.gate_up);
    std::ranges::copy(expert.gate.table, down - expert.gate.table.size());
    std::ranges::copy(expert.down.table,
                      record.data() + (record.size() - expert.down.table.size()));
    for (int m = 0; m < ops::kIqDownTiles; ++m) {
        for (int q = 0; q < ops::kIqDownKb; ++q) {
            const std::uint8_t* rows[kTileRows];
            for (int rho = 0; rho < kTileRows; ++rho) {
                rows[rho] = expert.down.block(kTileRows * m + rho, q);
            }
            pack_chunk(pair.down, rows,
                       down + (static_cast<std::size_t>(m) * ops::kIqDownKb + q) * down_chunk);
        }
    }
    return record;
}

// --- Unpacker ---------------------------------------------------------------------------------
//
// pack_chunk moves every bit of its 16 blocks to exactly one chunk bit (a chunk has the blocks'
// byte count), so its inverse is the bit permutation found by packing each single-bit input. A
// stored record is unpacked through that inverse; repacking the result reproduces it exactly when
// the record follows the packer's layout.

// source[i] is the block bit (16 B x 8 bits, block rho at 8 B rho) that chunk bit i holds.
inline std::vector<std::int32_t> build_chunk_sources(IqExpertCodec codec) {
    const int bytes = kTileRows * block_bytes(codec);
    std::vector<std::uint8_t> blocks(static_cast<std::size_t>(bytes), 0);
    std::vector<std::uint8_t> chunk(static_cast<std::size_t>(bytes));
    const std::uint8_t* rows[kTileRows];
    for (int rho = 0; rho < kTileRows; ++rho) {
        rows[rho] = blocks.data() + std::ptrdiff_t{rho} * block_bytes(codec);
    }
    std::vector<std::int32_t> source(static_cast<std::size_t>(8 * bytes), -1);
    for (int bit = 0; bit < 8 * bytes; ++bit) {
        blocks[static_cast<std::size_t>(bit / 8)] = static_cast<std::uint8_t>(1U << (bit % 8));
        pack_chunk(codec, rows, chunk.data());
        blocks[static_cast<std::size_t>(bit / 8)] = 0;
        int found                                 = -1;
        for (int i = 0; i < bytes; ++i) {
            for (int b = 0; b < 8 && chunk[static_cast<std::size_t>(i)] != 0; ++b) {
                if (((chunk[static_cast<std::size_t>(i)] >> b) & 1U) == 0) { continue; }
                if (found >= 0) {
                    throw std::logic_error("chunk_sources: a block bit maps to two chunk bits");
                }
                found = 8 * i + b;
            }
        }
        if (found < 0 || source[static_cast<std::size_t>(found)] >= 0) {
            throw std::logic_error("chunk_sources: the packer is not a bit permutation");
        }
        source[static_cast<std::size_t>(found)] = bit;
    }
    return source;
}

// The permutations of every codec, built once (a thread-safe static initialization).
inline const std::vector<std::int32_t>& chunk_sources(IqExpertCodec codec) {
    static const auto sources = [] {
        std::array<std::vector<std::int32_t>, ops::kIqExpertCodecCount> built;
        for (std::size_t c = 0; c < built.size(); ++c) {
            built[c] = build_chunk_sources(static_cast<IqExpertCodec>(c));
        }
        return built;
    }();
    return sources[static_cast<std::size_t>(codec)];
}

// The 16 blocks (block rho at rho * block_bytes) of one stored chunk.
inline void unpack_chunk(IqExpertCodec codec, const std::uint8_t* chunk, std::uint8_t* blocks) {
    const std::vector<std::int32_t>& source = chunk_sources(codec);
    const int bytes                         = kTileRows * block_bytes(codec);
    std::memset(blocks, 0, static_cast<std::size_t>(bytes));
    for (int i = 0; i < 8 * bytes; ++i) {
        if (((chunk[i / 8] >> (i % 8)) & 1U) != 0) {
            const int bit = source[static_cast<std::size_t>(i)];
            blocks[bit / 8] |= static_cast<std::uint8_t>(1U << (bit % 8));
        }
    }
}

// The GGUF matrices of a stored record of codec pair `pair`.
inline Expert unpack_record(ops::IqExpertCodecPair pair, const std::uint8_t* record) {
    Expert expert{
        Matrix{pair.gate_up,
               ops::kIqExpertIntermediate,
               ops::kIqGateUpKb,
               std::vector<std::uint8_t>(static_cast<std::size_t>(ops::kIqExpertIntermediate) *
                                         ops::kIqGateUpKb * block_bytes(pair.gate_up)),
               {}},
        Matrix{pair.gate_up,
               ops::kIqExpertIntermediate,
               ops::kIqGateUpKb,
               std::vector<std::uint8_t>(static_cast<std::size_t>(ops::kIqExpertIntermediate) *
                                         ops::kIqGateUpKb * block_bytes(pair.gate_up)),
               {}},
        Matrix{pair.down,
               ops::kIqExpertHidden,
               ops::kIqDownKb,
               std::vector<std::uint8_t>(static_cast<std::size_t>(ops::kIqExpertHidden) *
                                         ops::kIqDownKb * block_bytes(pair.down)),
               {}}};
    const auto unpack_plane = [](IqExpertCodec codec, const std::uint8_t* plane, int tiles, int kb,
                                 const auto& destination) {
        const auto chunk_bytes = static_cast<std::size_t>(ops::iq_expert_chunk_bytes(codec));
        const auto block       = static_cast<std::size_t>(block_bytes(codec));
        std::vector<std::uint8_t> blocks(kTileRows * block);
        for (int m = 0; m < tiles; ++m) {
            for (int q = 0; q < kb; ++q) {
                unpack_chunk(codec, plane + (static_cast<std::size_t>(m) * kb + q) * chunk_bytes,
                             blocks.data());
                for (int rho = 0; rho < kTileRows; ++rho) {
                    std::memcpy(destination(m, rho, q), blocks.data() + rho * block, block);
                }
            }
        }
    };
    const auto mutable_block = [](Matrix& matrix, int row, int q) {
        return matrix.blocks.data() + (static_cast<std::size_t>(row) * matrix.kb + q) *
                                          static_cast<std::size_t>(block_bytes(matrix.codec));
    };
    unpack_plane(pair.gate_up, record, ops::kIqGateUpTiles, ops::kIqGateUpKb,
                 [&](int m, int rho, int q) {
                     return rho < 8 ? mutable_block(expert.gate, 8 * m + rho, q)
                                    : mutable_block(expert.up, 8 * m + rho - 8, q);
                 });
    unpack_plane(pair.down, record + ops::iq_gate_up_plane_bytes(pair.gate_up), ops::kIqDownTiles,
                 ops::kIqDownKb, [&](int m, int rho, int q) {
                     return mutable_block(expert.down, kTileRows * m + rho, q);
                 });
    // A plane ends with its table.
    const auto table = [record](std::int64_t plane_end, IqExpertCodec codec) {
        const std::uint8_t* end = record + plane_end;
        return std::vector<std::uint8_t>(end - ops::iq_codec_traits(codec).table_bytes, end);
    };
    expert.gate.table = table(ops::iq_gate_up_plane_bytes(pair.gate_up), pair.gate_up);
    expert.up.table   = expert.gate.table;
    expert.down.table = table(ops::iq_expert_record_bytes(pair), pair.down);
    return expert;
}

/**
 * Slots for a mixed bank of `pairs` in which no codec has the slot of its own value, so that a
 * kernel that takes a slot for a codec, or for a codec's plane size, reads the wrong bytes.
 */
inline ops::IqCodecSlots rotated_slots(std::span<const ops::IqExpertCodecPair> pairs) {
    auto slots = ops::iq_codec_slots(pairs);
    std::ranges::rotate(slots.codecs, slots.codecs.begin() + 1);
    return slots;
}

} // namespace ninfer::test::iq_record
