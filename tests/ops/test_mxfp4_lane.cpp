// CPU test of the gfx1201 MXFP4 lane decode (ops/r9700/mxfp4_lane.h): the code tables, the stream
// ownership, the word exchange, the byte order shared with the activations and the scales. A host
// model runs the kernel's 32 lanes over chunks that the test packer writes from random row
// segments and compares every weight with the OCP MX formula (iq_expert_record_reference.h), which
// shares no code with the decode. The Op's FP32 accumulation is then run over whole rows against
// FP64 sums of the decoded weights. The cross-lane moves and v_perm_b32 are modelled here by their
// RDNA4 definitions; the gfx1201 Op test covers their lowering.

#include "ops/iq_expert_record_reference.h"
#include "ops/r9700/mxfp4_lane.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace lane_decode = ninfer::ops::iq::mxfp4;
namespace record      = ninfer::test::iq_record;
using ninfer::ops::IqExpertCodec;

constexpr int kLanes      = 32;
constexpr int kSubBlocks  = 8;
constexpr int kChunkBytes = ninfer::ops::iq::Mxfp4Chunk::kBytes;

void require(bool condition, const std::string& what) {
    if (!condition) { throw std::runtime_error(what); }
}

int signed_byte(std::uint32_t word, int b) {
    return static_cast<std::int8_t>(static_cast<std::uint8_t>(word >> (8 * b)));
}

// Every pair of adjacent codes in every byte of a word.
void check_words() {
    constexpr std::array<int, 16> kWeight{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    std::mt19937 rng(1214);
    for (std::uint32_t pair = 0; pair < 256; ++pair) {
        for (int byte = 0; byte < 4; ++byte) {
            const auto word =
                static_cast<std::uint32_t>((rng() & ~(0xFFU << (8 * byte))) | (pair << (8 * byte)));
            std::uint32_t even = 0;
            std::uint32_t odd  = 0;
            lane_decode::decode_word(word, even, odd);
            for (int k = 0; k < 8; ++k) {
                require(signed_byte(k % 2 == 0 ? even : odd, k / 2) ==
                            kWeight[(word >> (4 * k)) & 15U],
                        "decode_word: weight " + std::to_string(k));
            }
        }
    }
}

void check_scales() {
    for (int s = 0; s <= 252; ++s) {
        for (int ib = 0; ib < kSubBlocks; ++ib) {
            std::uint32_t words[2] = {0x5A5A5A5AU, 0xA5A5A5A5U};
            words[ib / 4] &= ~(0xFFU << (8 * (ib % 4)));
            words[ib / 4] |= static_cast<std::uint32_t>(s) << (8 * (ib % 4));
            require(static_cast<double>(lane_decode::sub_scale(words, ib)) ==
                        std::ldexp(1.0, s - 128),
                    "sub_scale of word " + std::to_string(s));
        }
    }
}

// What one lane of the kernel holds of a chunk after its loads and the exchange.
struct Lane {
    std::uint32_t code[2][kSubBlocks]; // [s][ib]: group 2 s + kh of row c
    std::uint32_t scale[2];
};

// The 32 lanes' Column<Mxfp4>::load and prepare. `reads` counts the loads of every chunk byte.
std::array<Lane, kLanes> run_lanes(const std::uint8_t* chunk, std::vector<int>& reads) {
    std::array<lane_decode::Raw, kLanes> raw{};
    const auto load = [&](void* to, int offset, int bytes) {
        require(offset >= 0 && offset + bytes <= kChunkBytes && offset % bytes == 0,
                "load outside the chunk or misaligned");
        std::memcpy(to, chunk + offset, static_cast<std::size_t>(bytes));
        std::for_each_n(reads.begin() + offset, bytes, [](int& count) { ++count; });
    };
    for (int lane = 0; lane < kLanes; ++lane) {
        const int g  = lane & 7;
        const int r  = (lane >> 3) & 1;
        const int kh = lane >> 4;
        for (int j = 0; j < lane_decode::kCodeStreams; ++j) {
            load(raw[lane].code[j], lane_decode::code_offset(g, r, kh, j), 16);
        }
        // Both K halves of a row read its scales.
        load(raw[lane].scale, lane_decode::scale_offset(g, r), 8);
    }
    std::array<Lane, kLanes> lanes{};
    for (int lane = 0; lane < kLanes; ++lane) {
        for (int ib = 0; ib < kSubBlocks; ++ib) {
            const auto word = [&](int from, int row) {
                return raw[static_cast<std::size_t>(from)].code[ib / 2][2 * (ib % 2) + row];
            };
            // A DPP row shift by 8 writes only the lanes whose source is in their 16-lane row.
            const int in_row        = lane % 16;
            lanes[lane].code[0][ib] = in_row >= 8 ? word(lane - 8, 1) : word(lane, 0);
            lanes[lane].code[1][ib] = in_row < 8 ? word(lane + 8, 0) : word(lane, 1);
        }
        std::copy_n(raw[lane].scale, 2, lanes[lane].scale);
    }
    return lanes;
}

struct Chunk {
    std::vector<std::uint8_t> bytes;
    std::vector<double> weights; // [16][256]
};

Chunk random_chunk(std::mt19937_64& rng, bool all_scales) {
    const auto block = static_cast<std::size_t>(record::block_bytes(IqExpertCodec::Mxfp4));
    std::vector<std::uint8_t> blocks(record::kTileRows * block);
    const std::uint8_t* rows[record::kTileRows];
    Chunk chunk{std::vector<std::uint8_t>(kChunkBytes),
                std::vector<double>(std::size_t{record::kTileRows} * record::kSuperK)};
    std::uniform_int_distribution<int> any_scale(0, 252);
    for (int row = 0; row < record::kTileRows; ++row) {
        std::uint8_t* segment = blocks.data() + static_cast<std::size_t>(row) * block;
        record::random_block(IqExpertCodec::Mxfp4, rng, segment);
        if (all_scales) {
            for (int ib = 0; ib < kSubBlocks; ++ib) {
                segment[ib] = static_cast<std::uint8_t>(any_scale(rng));
            }
        }
        rows[row] = segment;
        record::dequantize_block(IqExpertCodec::Mxfp4, segment,
                                 chunk.weights.data() +
                                     static_cast<std::size_t>(row) * record::kSuperK);
    }
    record::pack_chunk(IqExpertCodec::Mxfp4, rows, chunk.bytes.data());
    return chunk;
}

void check_chunks() {
    std::mt19937_64 rng(20261221);
    for (int trial = 0; trial < 64; ++trial) {
        const Chunk chunk = random_chunk(rng, true);
        std::vector<int> reads(kChunkBytes, 0);
        const auto lanes = run_lanes(chunk.bytes.data(), reads);
        for (int byte = 0; byte < kChunkBytes; ++byte) {
            const int expected = byte < ninfer::ops::iq::Mxfp4Chunk::kScaleOffset ? 1 : 2;
            require(reads[static_cast<std::size_t>(byte)] == expected,
                    "chunk byte " + std::to_string(byte) + " is not loaded as documented");
        }
        for (int lane = 0; lane < kLanes; ++lane) {
            const int row = lane & 15;
            const int kh  = lane >> 4;
            for (int ib = 0; ib < kSubBlocks; ++ib) {
                const double scale = lane_decode::sub_scale(lanes[lane].scale, ib);
                for (int s = 0; s < 2; ++s) {
                    std::uint32_t w[2];
                    lane_decode::decode_word(lanes[lane].code[s][ib], w[0], w[1]);
                    for (int i = 0; i < 8; ++i) {
                        // Byte i of {even, odd} is weight 2 (i % 4) + i / 4 of the group.
                        const int k = 32 * ib + 8 * (2 * s + kh) + 2 * (i % 4) + i / 4;
                        require(signed_byte(w[i / 4], i % 4) * scale ==
                                    chunk.weights[static_cast<std::size_t>(row) * record::kSuperK +
                                                  static_cast<std::size_t>(k)],
                                "row " + std::to_string(row) + " weight " + std::to_string(k));
                    }
                }
            }
        }
    }
}

// One tile's rows over `kb` chunks against one activation column, staged and accumulated as the
// kernel does, with its FP32 result within the standard error bound of the FP64 sum.
void check_rows(int kb) {
    std::mt19937_64 rng(static_cast<std::uint64_t>(kb));
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> group_scale(0.002F, 0.05F);
    std::array<float, record::kTileRows> sum{};
    std::array<double, record::kTileRows> exact{};
    std::array<double, record::kTileRows> magnitude{};
    for (int q = 0; q < kb; ++q) {
        const Chunk chunk = random_chunk(rng, false);
        std::vector<int> reads(kChunkBytes, 0);
        const auto lanes = run_lanes(chunk.bytes.data(), reads);
        for (int ib = 0; ib < kSubBlocks; ++ib) {
            std::array<std::int8_t, 32> x;
            for (auto& value : x) { value = static_cast<std::int8_t>(code(rng)); }
            const float xs = group_scale(rng);
            // Staged groups [t], each eight codes in the weights' order.
            std::uint32_t staged[4][2];
            for (int t = 0; t < 4; ++t) {
                std::memcpy(staged[t], x.data() + 8 * std::ptrdiff_t{t}, 8);
                lane_decode::activation_pair(staged[t][0], staged[t][1]);
            }
            for (int row = 0; row < record::kTileRows; ++row) {
                int e = 0;
                for (int kh = 0; kh < 2; ++kh) {
                    const Lane& lane = lanes[16 * kh + row];
                    for (int s = 0; s < 2; ++s) {
                        std::uint32_t w[2];
                        lane_decode::decode_word(lane.code[s][ib], w[0], w[1]);
                        for (int i = 0; i < 8; ++i) {
                            e += signed_byte(w[i / 4], i % 4) *
                                 signed_byte(staged[2 * s + kh][i / 4], i % 4);
                        }
                    }
                }
                const float power = lane_decode::sub_scale(lanes[row].scale, ib);
                sum[row]          = std::fma(static_cast<float>(e), power * xs, sum[row]);
                for (int k = 0; k < 32; ++k) {
                    const double term =
                        chunk.weights[static_cast<std::size_t>(row) * record::kSuperK +
                                      static_cast<std::size_t>(32 * ib + k)] *
                        x[static_cast<std::size_t>(k)] * static_cast<double>(xs);
                    exact[row] += term;
                    magnitude[row] += std::fabs(term);
                }
            }
        }
    }
    for (int row = 0; row < record::kTileRows; ++row) {
        const double bound = 0x1p-24 * (8 * kb + 1) * magnitude[row];
        require(std::fabs(static_cast<double>(sum[row]) - exact[row]) <= bound,
                "row sum over " + std::to_string(kb) + " chunks");
    }
}

} // namespace

int main() {
    try {
        check_words();
        check_scales();
        check_chunks();
        check_rows(ninfer::ops::kIqGateUpKb);
        check_rows(ninfer::ops::kIqDownKb);
        std::printf("mxfp4 lane decode: PASS\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
