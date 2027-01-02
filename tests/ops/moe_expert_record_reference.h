#pragma once

// Test-side reference of the routed-expert record ("Routed-expert record" in
// ninfer/ops/moe_experts.h): canonical codes and block scales, a packer that walks the physical
// layout, an independent reader that locates every (matrix, row, K) value from the header's byte
// formulas, and the exact decoded values, at a registered MoeGeometry. The geometry parameters
// default to Flash-Next, the only geometry of the R9700 helper's tests. Pure host code, shared by
// CUDA and HIP Op tests.

#include "ninfer/ops/moe_expert_record.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace ninfer::test::moe_record {

using ops::MoeExpertCodec;
using ops::MoeGeometry;

inline double e4m3_value(std::uint8_t bits) {
    const int exponent     = (bits >> 3) & 0xF;
    const int mantissa     = bits & 0x7;
    const double magnitude = exponent == 0 ? std::ldexp(mantissa / 8.0, -6)
                                           : std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
    return (bits & 0x80) != 0 ? -magnitude : magnitude;
}

inline double e2m1_value(std::uint8_t nibble) {
    constexpr double kMagnitudes[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double magnitude          = kMagnitudes[nibble & 7];
    return (nibble & 8) != 0 ? -magnitude : magnitude;
}

// 2^(s - 127), the value of a UE8M0 scale byte s in [1, 254].
inline double ue8m0_value(std::uint8_t bits) { return std::ldexp(1.0, bits - 127); }

struct MatrixDims {
    int rows;
    int k;
};

// Gate and up [I,H], down [H,I] (Flash-Next I = 640, H = 2560; Qwen4 I = 512, H = 2048; Nano
// I = 4096, H = 768, whose gate has no rows).
inline constexpr std::array<MatrixDims, 3> matrix_dims(const MoeGeometry& geometry) {
    return {{{geometry.gated() ? geometry.intermediate : 0, geometry.hidden},
             {geometry.intermediate, geometry.hidden},
             {geometry.hidden, geometry.intermediate}}};
}

// Canonical expert: per matrix m, codes [rows][K] (F3: 3-bit book index; NVFP4 and MXFP4: E2M1
// nibble) and block scales [rows][K / group] (E4M3, MXFP4 UE8M0).
struct Canonical {
    MoeGeometry geometry;
    MoeExpertCodec codec;
    std::array<std::vector<std::uint8_t>, 3> codes;
    std::array<std::vector<std::uint8_t>, 3> scales;

    [[nodiscard]] int group() const { return codec == MoeExpertCodec::Nvfp4G16 ? 16 : 32; }
};

// Block-scale distributions. E4M3 scales: Wide: 0.5..448 with occasional zero, subnormal and
// negative scales. Subnormal: only subnormal scales (2^-9 .. 7 * 2^-9), so a wrong subnormal
// decode changes every value. Narrow: 2..4, a single binade step. UE8M0 scales: Wide: 2^-15 ..
// 2^15. Subnormal: the checkpoint's lowest binades, 2^-63 .. 2^-56. Narrow: 2^-1 .. 2^1.
enum class ScaleMode : std::uint8_t { Wide, Subnormal, Narrow };

// A UE8M0 scale byte of `mode`.
inline std::uint8_t ue8m0_scale(ScaleMode mode, std::mt19937& rng) {
    std::uniform_int_distribution<int> wide(112, 142);
    std::uniform_int_distribution<int> low(64, 71);
    std::uniform_int_distribution<int> narrow(126, 128);
    switch (mode) {
    case ScaleMode::Subnormal:
        return static_cast<std::uint8_t>(low(rng));
    case ScaleMode::Narrow:
        return static_cast<std::uint8_t>(narrow(rng));
    case ScaleMode::Wide:
        break;
    }
    return static_cast<std::uint8_t>(wide(rng));
}

inline Canonical make_canonical(MoeExpertCodec codec, ScaleMode mode, std::uint32_t seed,
                                const MoeGeometry& geometry = ops::kFlashNextMoe) {
    std::mt19937 rng(seed);
    Canonical expert{geometry, codec, {}, {}};
    const std::array<MatrixDims, 3> dims = matrix_dims(geometry);
    std::uniform_int_distribution<int> code(0, codec == MoeExpertCodec::F3G32 ? 7 : 15);
    std::uniform_int_distribution<int> normal_scale(0x30, 0x7E); // 0.5 .. 448
    std::uniform_int_distribution<int> subnormal_scale(0x01, 0x07);
    std::uniform_int_distribution<int> narrow_scale(0x40, 0x48); // 2 .. 4
    std::uniform_int_distribution<int> roll(0, 255);
    for (int m = 0; m < 3; ++m) {
        const auto elements = static_cast<std::size_t>(dims[m].rows) * dims[m].k;
        expert.codes[m].resize(elements);
        for (auto& value : expert.codes[m]) { value = static_cast<std::uint8_t>(code(rng)); }
        expert.scales[m].resize(elements / static_cast<std::size_t>(expert.group()));
        for (auto& value : expert.scales[m]) {
            if (codec == MoeExpertCodec::Mxfp4G32) {
                value = ue8m0_scale(mode, rng);
                continue;
            }
            int bits = 0;
            if (mode == ScaleMode::Subnormal) {
                bits = subnormal_scale(rng);
            } else if (mode == ScaleMode::Narrow) {
                bits = narrow_scale(rng);
            } else {
                const int r = roll(rng);
                bits        = r == 0   ? 0
                              : r < 4  ? subnormal_scale(rng)
                              : r < 12 ? 0x80 | normal_scale(rng)
                                       : normal_scale(rng);
            }
            value = static_cast<std::uint8_t>(bits);
        }
    }
    return expert;
}

// Logical location of local row rho of plane tile r.
struct RowRef {
    int matrix;
    int row;
};

inline RowRef plane_row(bool down_plane, int tile, int rho, bool gated) {
    if (down_plane) { return {2, 32 * tile + rho}; }
    if (!gated) { return {1, 32 * tile + rho}; }
    return rho < 16 ? RowRef{0, 16 * tile + rho} : RowRef{1, 16 * tile + rho - 16};
}

inline void write_u32(std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint32_t value) {
    for (int b = 0; b < 4; ++b) { bytes[offset + b] = static_cast<std::uint8_t>(value >> (8 * b)); }
}

inline std::uint32_t read_u32(const std::vector<std::uint8_t>& bytes, std::size_t offset) {
    std::uint32_t value = 0;
    for (int b = 0; b < 4; ++b) {
        value |= static_cast<std::uint32_t>(bytes[offset + b]) << (8 * b);
    }
    return value;
}

// The down plane of an MXFP4G32 record: column by column, the codes of 128-row groups as 8-byte
// words of the rows g + 8 m; then the scales of each row group by 128-column chunk, lane and m.
inline void pack_columns(const Canonical& expert, std::vector<std::uint8_t>& record,
                         std::size_t plane) {
    const auto rows  = static_cast<std::size_t>(expert.geometry.hidden);
    const auto width = static_cast<std::size_t>(expert.geometry.intermediate);
    std::size_t at   = plane;
    for (std::size_t k = 0; k < width; ++k) {
        for (std::size_t first = 0; first < rows; first += 128) {
            for (std::size_t g = 0; g < 8; ++g) {
                for (std::size_t m = 0; m < 16; m += 2) {
                    const auto code = [&](std::size_t step) {
                        return expert.codes[2][(first + g + 8 * step) * width + k];
                    };
                    record[at++] = static_cast<std::uint8_t>(code(m) | (code(m + 1) << 4));
                }
            }
        }
    }
    for (std::size_t first = 0; first < rows; first += 128) {
        for (std::size_t chunk = 0; chunk < width / 128; ++chunk) {
            for (std::size_t lane = 0; lane < 32; ++lane) {
                for (std::size_t m = 0; m < 16; ++m) {
                    const std::size_t row = first + lane / 4 + 8 * m;
                    record[at++] = expert.scales[2][row * (width / 32) + 4 * chunk + lane % 4];
                }
            }
        }
    }
}

// Packer: walks the physical layout (plane, tile, chunk, lane, unit) and writes every byte.
inline std::vector<std::uint8_t> pack_record(const Canonical& expert) {
    const MoeGeometry& geometry          = expert.geometry;
    const std::array<MatrixDims, 3> dims = matrix_dims(geometry);
    const bool f3                        = expert.codec == MoeExpertCodec::F3G32;
    const bool mxfp4                     = expert.codec == MoeExpertCodec::Mxfp4G32;
    const std::size_t unit = static_cast<std::size_t>(ops::moe_expert_chunk_bytes(expert.codec));
    std::vector<std::uint8_t> record(static_cast<std::size_t>(geometry.record_bytes(expert.codec)),
                                     0);
    const int gate_up_tiles = (geometry.gated() ? 2 : 1) * geometry.intermediate / 32;
    for (int plane = 0; plane < 2; ++plane) {
        const bool down  = plane == 1;
        const int tiles  = down ? geometry.hidden / 32 : gate_up_tiles;
        const int chunks = down ? geometry.intermediate / 128 : geometry.hidden / 128;
        const int first  = down ? gate_up_tiles * (geometry.hidden / 128) : 0;
        if (down && mxfp4) {
            pack_columns(expert, record, static_cast<std::size_t>(first) * unit);
            continue;
        }
        for (int tile = 0; tile < tiles; ++tile) {
            for (int q = 0; q < chunks; ++q) {
                const std::size_t base = static_cast<std::size_t>(first + tile * chunks + q) * unit;
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane / 4, c = lane % 4;
                    for (int k = 0; k < 4; ++k) {
                        const RowRef ref   = plane_row(down, tile, g + 8 * k, geometry.gated());
                        const int width    = dims[ref.matrix].k;
                        const int k_base   = 128 * q + 32 * c;
                        const auto& codes  = expert.codes[ref.matrix];
                        const auto& scales = expert.scales[ref.matrix];
                        const auto code_at = [&](int kk) {
                            return codes[static_cast<std::size_t>(ref.row) * width + kk];
                        };
                        if (f3) {
                            record[base + static_cast<std::size_t>(4 * lane + k)] =
                                scales[static_cast<std::size_t>(ref.row) * (width / 32) +
                                       k_base / 32];
                            std::uint32_t words[3] = {0, 0, 0};
                            for (int i = 0; i < 32; ++i) {
                                const std::uint32_t code = code_at(k_base + i);
                                if (i < 24) {
                                    words[i / 8] |= code << (4 * (i % 8));
                                } else {
                                    for (int j = 0; j < 3; ++j) {
                                        words[j] |= ((code >> j) & 1U) << (4 * (i - 24) + 3);
                                    }
                                }
                            }
                            for (int j = 0; j < 3; ++j) {
                                write_u32(record,
                                          base + static_cast<std::size_t>(
                                                     128 + 16 * (32 * j + lane) + 4 * k),
                                          words[j]);
                            }
                        } else {
                            // NVFP4G16 and MXFP4G32 store the codes alike, after 256 or 128
                            // scale bytes.
                            if (mxfp4) {
                                record[base + static_cast<std::size_t>(4 * lane + k)] =
                                    scales[static_cast<std::size_t>(ref.row) * (width / 32) +
                                           k_base / 32];
                            } else {
                                for (int h = 0; h < 2; ++h) {
                                    record[base + static_cast<std::size_t>(8 * lane + 2 * k + h)] =
                                        scales[static_cast<std::size_t>(ref.row) * (width / 16) +
                                               (k_base + 16 * h) / 16];
                                }
                            }
                            const int code_offset = mxfp4 ? 128 : 256;
                            for (int j = 0; j < 4; ++j) {
                                for (int b = 0; b < 4; ++b) {
                                    const int kk = k_base + 8 * j + 2 * b;
                                    record[base + static_cast<std::size_t>(code_offset +
                                                                           16 * (32 * j + lane) +
                                                                           4 * k + b)] =
                                        static_cast<std::uint8_t>(code_at(kk) |
                                                                  (code_at(kk + 1) << 4));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return record;
}

struct CodeAndScale {
    std::uint8_t code;
    std::uint8_t scale;
};

// Independent reader: locates the code and scale of (matrix, row, K) from the header formulas
// (R = 2I / 32 with a gate, I / 32 without; QH = H / 128, QI = I / 128, P = R QH).
inline CodeAndScale read_record(const std::vector<std::uint8_t>& record, MoeExpertCodec codec,
                                int matrix, int row, int k,
                                const MoeGeometry& geometry = ops::kFlashNextMoe) {
    const int qh     = geometry.hidden / 128;
    const int qi     = geometry.intermediate / 128;
    const bool gated = geometry.gated();
    const int planes = (gated ? 2 : 1) * (geometry.intermediate / 32) * qh;
    const bool down  = matrix == 2;
    const bool by_32 = down || !gated;
    const int tile   = by_32 ? row / 32 : row / 16;
    const int rho    = by_32 ? row % 32 : row % 16 + (matrix == 1 ? 16 : 0);
    if (down && codec == MoeExpertCodec::Mxfp4G32) {
        const std::size_t plane = static_cast<std::size_t>(planes) * 2176;
        const int group = row / 128, g = row % 8, m = row % 128 / 8;
        const std::uint8_t byte =
            record[plane + static_cast<std::size_t>(k) * (geometry.hidden / 2) +
                   static_cast<std::size_t>(64 * group + 8 * g + m / 2)];
        const std::uint8_t scale =
            record[plane + static_cast<std::size_t>(geometry.hidden / 2) * geometry.intermediate +
                   static_cast<std::size_t>(512 * (group * qi + k / 128) +
                                            16 * (4 * g + k % 128 / 32) + m)];
        return {static_cast<std::uint8_t>((m % 2) != 0 ? byte >> 4 : byte & 0xF), scale};
    }
    const int chunks = down ? qi : qh;
    const int q = k / 128, kappa = k % 128, c = kappa / 32, i = kappa % 32;
    const int lane = 4 * (rho % 8) + c, unit = rho / 8;
    const std::size_t base = static_cast<std::size_t>((down ? planes : 0) + tile * chunks + q) *
                             static_cast<std::size_t>(ops::moe_expert_chunk_bytes(codec));
    if (codec == MoeExpertCodec::F3G32) {
        const std::uint8_t scale = record[base + static_cast<std::size_t>(4 * lane + unit)];
        const auto word          = [&](int j) {
            return read_u32(record,
                            base + static_cast<std::size_t>(128 + 16 * (32 * j + lane) + 4 * unit));
        };
        if (i < 24) {
            return {static_cast<std::uint8_t>((word(i / 8) >> (4 * (i % 8))) & 7U), scale};
        }
        std::uint32_t code = 0;
        for (int j = 0; j < 3; ++j) { code |= ((word(j) >> (4 * (i - 24) + 3)) & 1U) << j; }
        return {static_cast<std::uint8_t>(code), scale};
    }
    const bool mxfp4 = codec == MoeExpertCodec::Mxfp4G32;
    const std::uint8_t scale =
        mxfp4 ? record[base + static_cast<std::size_t>(4 * lane + unit)]
              : record[base + static_cast<std::size_t>(8 * lane + 2 * unit + i / 16)];
    const int code_offset = mxfp4 ? 128 : 256;
    const std::uint8_t byte =
        record[base + static_cast<std::size_t>(code_offset + 16 * (32 * (i / 8) + lane) + 4 * unit +
                                               (i % 8) / 2)];
    return {static_cast<std::uint8_t>((i % 2) != 0 ? byte >> 4 : byte & 0xF), scale};
}

// One test expert: its record bytes and its decoded values code * block scale (exact in FP32 for
// E4M3 scales; exact in FP64 and held as the nearest FP32, itself exact, for UE8M0 scales),
// matrices [rows][K] in matrix_dims order.
struct Expert {
    MoeExpertCodec codec;
    std::vector<std::uint8_t> record;
    std::array<std::vector<float>, 3> values;
};

// Builds an expert from canonical codes; `round_trip` is cleared when the reader does not recover
// every packed code and scale.
inline Expert make_expert(MoeExpertCodec codec, ScaleMode mode, std::uint32_t seed,
                          const std::array<std::uint32_t, 3>& books, bool& round_trip,
                          const MoeGeometry& geometry = ops::kFlashNextMoe) {
    const Canonical canonical            = make_canonical(codec, mode, seed, geometry);
    const std::array<MatrixDims, 3> dims = matrix_dims(geometry);
    Expert expert{codec, pack_record(canonical), {}};
    for (int m = 0; m < 3; ++m) {
        const int rows = dims[m].rows, width = dims[m].k;
        expert.values[m].resize(static_cast<std::size_t>(rows) * width);
        for (int row = 0; row < rows; ++row) {
            for (int k = 0; k < width; ++k) {
                const std::size_t index = static_cast<std::size_t>(row) * width + k;
                const std::uint8_t code = canonical.codes[m][index];
                const std::uint8_t scale =
                    canonical.scales[m][index / static_cast<std::size_t>(canonical.group())];
                const CodeAndScale read = read_record(expert.record, codec, m, row, k, geometry);
                round_trip &= read.code == code && read.scale == scale;
                const double element =
                    codec == MoeExpertCodec::F3G32
                        ? e2m1_value(static_cast<std::uint8_t>((books[m] >> (4 * code)) & 0xFU))
                        : e2m1_value(code);
                const double block =
                    codec == MoeExpertCodec::Mxfp4G32 ? ue8m0_value(scale) : e4m3_value(scale);
                expert.values[m][index] = static_cast<float>(element * block);
            }
        }
    }
    return expert;
}

} // namespace ninfer::test::moe_record
