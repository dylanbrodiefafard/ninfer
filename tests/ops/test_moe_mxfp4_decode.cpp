// CPU test of the arithmetic the gfx1201 MXFP4G32 expert routes share with the host
// (ops/r9700/moe_mxfp4_decode.h), against independent FP64 definitions: every E2M1 code under every
// scale byte a record may hold, the record offsets and run order of every element of a packed
// chunk, and the clamped ReLU² under one-ulp errors of its exp2 and reciprocal.
#include "ops/moe_expert_record_reference.h"
#include "ops/r9700/moe_mxfp4_decode.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::ops::detail;
using namespace ninfer::test::moe_record;

double bf16_value(std::uint32_t bits) {
    return static_cast<double>(std::bit_cast<float>(bits << 16));
}

// The K offsets of a decoded run's eight BF16 values, low half of pair 0 first.
constexpr std::array<int, 8> kRunOrder = {0, 2, 4, 6, 1, 3, 5, 7};

std::array<std::uint32_t, 8> decode_run(std::uint32_t word, const ScaledE2m1Table& table) {
    std::array<std::uint32_t, 4> pairs{};
    decode_mxfp4_run(word, table, pairs.data());
    std::array<std::uint32_t, 8> values{};
    for (std::size_t i = 0; i < 8; ++i) { values[i] = (pairs[i / 2] >> (16 * (i % 2))) & 0xFFFFU; }
    return values;
}

// Every code at every K offset of a run, under every legal scale byte, both as the wide route
// decodes it (the scale folded into the table) and as the narrow route does (table of scale 1, FP32
// scale applied afterwards). Each value must be exact, and zero or a normal BF16.
int check_codes_and_scales() {
    const ScaledE2m1Table unscaled = scaled_e2m1_table(127);
    for (std::uint32_t scale = kMxfp4MinScale; scale <= kMxfp4MaxScale; ++scale) {
        const ScaledE2m1Table table = scaled_e2m1_table(scale);
        const double power          = ue8m0_value(static_cast<std::uint8_t>(scale));
        if (static_cast<double>(std::bit_cast<float>(ue8m0_bits(scale))) != power) {
            std::printf("scale byte %u: wrong FP32 scale\n", scale);
            return 1;
        }
        for (std::uint32_t first = 0; first < 16; ++first) {
            // Nibble n holds code (first + n) % 16, so every code visits every offset.
            std::uint32_t word = 0;
            for (std::uint32_t n = 0; n < 8; ++n) { word |= ((first + n) % 16) << (4 * n); }
            const auto wide   = decode_run(word, table);
            const auto narrow = decode_run(word, unscaled);
            for (std::size_t i = 0; i < 8; ++i) {
                const std::uint32_t code = (first + static_cast<std::uint32_t>(kRunOrder[i])) % 16;
                const double element     = e2m1_value(static_cast<std::uint8_t>(code));
                const double value       = bf16_value(wide[i]);
                const bool sign          = (wide[i] >> 15) == (code >> 3);
                const bool normal = code % 8 == 0
                                        ? value == 0.0
                                        : std::isfinite(value) && std::fabs(value) >= 0x1p-126;
                if (value != element * power || !sign || !normal ||
                    bf16_value(narrow[i]) != element || (narrow[i] >> 15) != (code >> 3)) {
                    std::printf("code %u scale byte %u: wide %a narrow %a expected %a\n", code,
                                scale, value, bf16_value(narrow[i]), element * power);
                    return 1;
                }
            }
        }
    }
    return 0;
}

std::uint32_t read_word(const std::vector<std::uint8_t>& bytes, std::size_t offset) {
    std::uint32_t word = 0;
    std::memcpy(&word, bytes.data() + offset, sizeof(word));
    return word;
}

// Every element of a packed Nano record, read through the kernels' lane offsets and decode, against
// the independent record reader.
int check_record_layout() {
    constexpr const ops::MoeGeometry& kGeometry = ops::kNanoMoe;
    constexpr std::size_t kChunkBytes           = ops::kMoeMxfp4ChunkBytes;
    const std::vector<std::uint8_t> record      = pack_record(
        make_canonical(ops::MoeExpertCodec::Mxfp4G32, ScaleMode::Wide, 20261223U, kGeometry));
    const auto up_chunks            = static_cast<std::size_t>(kGeometry.gate_up_chunks());
    const std::size_t up_k_chunks   = static_cast<std::size_t>(kGeometry.gate_up_k_chunks());
    const std::size_t down_k_chunks = static_cast<std::size_t>(kGeometry.down_k_chunks());
    if (record.size() != 3342336U || record.size() % kChunkBytes != 0) {
        std::printf("unexpected record size %zu\n", record.size());
        return 1;
    }
    for (std::size_t chunk = 0; chunk < record.size() / kChunkBytes; ++chunk) {
        const bool down            = chunk >= up_chunks;
        const std::size_t in_plane = down ? chunk - up_chunks : chunk;
        const std::size_t tile     = in_plane / (down ? down_k_chunks : up_k_chunks);
        const std::size_t q        = in_plane % (down ? down_k_chunks : up_k_chunks);
        for (std::uint32_t lane = 0; lane < 32; ++lane) {
            const std::size_t base     = chunk * kChunkBytes;
            const std::uint32_t scales = read_word(record, base + mxfp4_scales_offset(lane));
            for (std::size_t k = 0; k < 4; ++k) {
                const std::uint32_t scale = (scales >> (8 * k)) & 0xFFU;
                const int row             = static_cast<int>(32 * tile + lane / 4 + 8 * k);
                for (std::size_t run = 0; run < 4; ++run) {
                    const auto values = decode_run(
                        read_word(record,
                                  base + mxfp4_words_offset(lane, static_cast<std::uint32_t>(run)) +
                                      4 * k),
                        scaled_e2m1_table(scale));
                    for (std::size_t i = 0; i < 8; ++i) {
                        const int column =
                            static_cast<int>(128 * q + 32 * std::size_t{lane % 4} + 8 * run) +
                            kRunOrder[i];
                        const CodeAndScale expected =
                            read_record(record, ops::MoeExpertCodec::Mxfp4G32, down ? 2 : 1, row,
                                        column, kGeometry);
                        if (bf16_value(values[i]) !=
                            e2m1_value(expected.code) * ue8m0_value(expected.scale)) {
                            std::printf("%s row %d K %d: wrong element\n", down ? "down" : "up",
                                        row, column);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

float step_ulps(float value, int ulps) {
    for (; ulps > 0; --ulps) {
        value = std::nextafter(value, std::numeric_limits<float>::infinity());
    }
    for (; ulps < 0; ++ulps) {
        value = std::nextafter(value, -std::numeric_limits<float>::infinity());
    }
    return value;
}

// clamped_relu2 against the FP64 formula over 2^-60 .. 2^60, with exp2 and the reciprocal each one
// ulp low, exact (to FP32 rounding) or one ulp high, within the 6e-6 the header states; and its
// values at the edges of its domain.
int check_activation() {
    constexpr double kBound = 6.0e-6;
    double worst            = 0.0;
    float worst_h           = 0.0F;
    for (int exp2_error = -1; exp2_error <= 1; ++exp2_error) {
        for (int reciprocal_error = -1; reciprocal_error <= 1; ++reciprocal_error) {
            const auto exp2       = [&](float v) { return step_ulps(std::exp2(v), exp2_error); };
            const auto reciprocal = [&](float v) { return step_ulps(1.0F / v, reciprocal_error); };
            const auto act        = [&](float h) { return clamped_relu2(h, exp2, reciprocal); };
            for (int step = -60 * 256; step <= 60 * 256; ++step) {
                const auto h          = static_cast<float>(std::exp2(step / 256.0));
                const double clamped  = 16.0 * std::tanh(static_cast<double>(h) / 16.0);
                const double expected = clamped * clamped;
                const double error    = std::fabs(act(h) - expected) / expected;
                if (!(error <= worst)) {
                    worst   = error;
                    worst_h = h;
                }
                if (std::bit_cast<std::uint32_t>(act(-h)) != 0U) {
                    std::printf("act(%a) is not +0\n", static_cast<double>(-h));
                    return 1;
                }
            }
            const float infinity = std::numeric_limits<float>::infinity();
            if (std::fabs(act(infinity) - 256.0F) > 1.0e-3F ||
                std::fabs(act(std::numeric_limits<float>::max()) - 256.0F) > 1.0e-3F ||
                std::bit_cast<std::uint32_t>(act(-infinity)) != 0U ||
                std::bit_cast<std::uint32_t>(act(0.0F)) != 0U ||
                std::bit_cast<std::uint32_t>(act(-0.0F)) != 0U) {
                std::printf("clamped ReLU² is wrong at an edge of its domain\n");
                return 1;
            }
        }
    }
    std::printf("clamped ReLU²: worst relative error %.3e at h = %a (limit %.1e)\n", worst,
                static_cast<double>(worst_h), kBound);
    return worst <= kBound ? 0 : 1;
}

} // namespace

int main() {
    const int failures = check_codes_and_scales() + check_record_layout() + check_activation();
    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
