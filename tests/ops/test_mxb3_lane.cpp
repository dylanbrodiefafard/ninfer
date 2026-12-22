// CPU test of the gfx1201 MXB3 lane decode (ops/r9700/mxb3_lane.h): the book lookup, the code-word
// assembly, the levels, the stream ownership and the word exchange. A host model runs the kernel's
// 32 lanes over chunks that the test packer writes from random row segments and compares every
// weight, entry * level * row factor, with the format's reference (mxb3_record_reference.h), which
// shares the book table with the decode and no code. Each sub-block's integer sum over staged
// activations is compared exactly with the sum over the reference's integers. The cross-lane moves
// and v_perm_b32 are modelled by their RDNA4 definitions; the gfx1201 Op test covers their
// lowering.

#include "ops/mxb3_record_reference.h"
#include "ops/r9700/mxb3_lane.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace lane_decode = ninfer::ops::iq::mxb3;
namespace record      = ninfer::test::iq_record;
using Chunk           = ninfer::ops::iq::Mxb3Chunk;

constexpr int kLanes     = 32;
constexpr int kRows      = 16;
constexpr int kSuperK    = 256;
constexpr int kSubBlocks = 8;

void require(bool condition, const std::string& what) {
    if (!condition) { throw std::runtime_error(what); }
}

int signed_byte(std::uint32_t word, int b) {
    return static_cast<std::int8_t>(static_cast<std::uint8_t>(word >> (8 * b)));
}

lane_decode::Book book_of(unsigned index) {
    const std::uint64_t entries = ninfer::ops::iq::kMxb3Books[index];
    return {static_cast<std::uint32_t>(entries), static_cast<std::uint32_t>(entries >> 32)};
}

// Every book and code at every position of a group, in each of the four sub-blocks that share the
// three stream words, whose other bits are random.
void check_code_words() {
    std::mt19937 rng(1214);
    for (unsigned index = 0; index < 64; ++index) {
        for (int trial = 0; trial < 8; ++trial) {
            std::uint32_t stream[lane_decode::kCodeStreams] = {};
            std::array<std::array<unsigned, 8>, 4> codes{};
            for (int u = 0; u < 4; ++u) {
                for (int k = 0; k < 8; ++k) {
                    // Eight trials give each position each code.
                    const unsigned code = (static_cast<unsigned>(trial + k + u)) & 7U;
                    codes[u][k]         = code;
                    if (u < 3) {
                        stream[u] |= code << (4 * k);
                    } else {
                        for (int b = 0; b < 3; ++b) {
                            stream[b] |= ((code >> b) & 1U) << (4 * k + 3);
                        }
                    }
                }
            }
            for (int u = 0; u < 4; ++u) {
                std::uint32_t even = 0;
                std::uint32_t odd  = 0;
                lane_decode::decode_word(book_of(index), lane_decode::code_word(stream, u), even,
                                         odd);
                for (int k = 0; k < 8; ++k) {
                    require(signed_byte(k % 2 == 0 ? even : odd, k / 2) ==
                                record::mxb3_entry(index, codes[u][k]),
                            "book " + std::to_string(index) + " code " +
                                std::to_string(codes[u][k]) + " in sub-block " + std::to_string(u));
                }
            }
        }
    }
}

// Every descriptor byte in every sub-block.
void check_descriptors() {
    for (unsigned value = 0; value < 256; ++value) {
        for (int ib = 0; ib < kSubBlocks; ++ib) {
            std::uint32_t words[2] = {0x5AA55AA5U, 0xA55AA55AU};
            words[ib / 4] &= ~(0xFFU << (8 * (ib % 4)));
            words[ib / 4] |= value << (8 * (ib % 4));
            require(lane_decode::book_index(words, ib) == (value & 63U), "book_index");
            require(1 << lane_decode::level_shift(words, ib) == 8 >> (value >> 6), "level_shift");
        }
    }
}

// What one lane of the kernel holds of a chunk after its loads and the exchange.
struct Lane {
    std::uint32_t code[2][2][lane_decode::kCodeStreams]; // [s][q][u]: group 2 s + kh of row c
    std::uint32_t descriptors[2];
    float row_factor;
};

// The 32 lanes' Column<Mxb3>::load and prepare. `reads` counts the loads of every chunk byte.
std::array<Lane, kLanes> run_lanes(const std::uint8_t* chunk, std::vector<int>& reads) {
    std::array<lane_decode::Raw, kLanes> raw{};
    const auto load = [&](void* to, int offset, int bytes) {
        require(offset >= 0 && offset + bytes <= Chunk::kBytes && offset % bytes == 0,
                "load outside the chunk or misaligned");
        std::memcpy(to, chunk + offset, static_cast<std::size_t>(bytes));
        for (int i = 0; i < bytes; ++i) {
            ++reads[static_cast<std::size_t>(offset) + static_cast<std::size_t>(i)];
        }
    };
    for (int lane = 0; lane < kLanes; ++lane) {
        const int g  = lane & 7;
        const int r  = (lane >> 3) & 1;
        const int kh = lane >> 4;
        for (int u = 0; u < lane_decode::kCodeStreams; ++u) {
            load(raw[lane].code[u], lane_decode::code_offset(g, r, kh, u), 16);
        }
        load(raw[lane].descriptors, lane_decode::descriptor_offset(g, r), 8);
        load(&raw[lane].bases, lane_decode::base_offset(g), 2);
    }
    std::array<Lane, kLanes> lanes{};
    for (int lane = 0; lane < kLanes; ++lane) {
        const int in_row = lane % 16;
        for (int q = 0; q < 2; ++q) {
            for (int u = 0; u < lane_decode::kCodeStreams; ++u) {
                const auto word = [&](int from, int row) {
                    return raw[static_cast<std::size_t>(from)].code[u][2 * q + row];
                };
                // A DPP row shift by 8 writes only the lanes whose source is in their 16-lane row.
                lanes[lane].code[0][q][u] = in_row >= 8 ? word(lane - 8, 1) : word(lane, 0);
                lanes[lane].code[1][q][u] = in_row < 8 ? word(lane + 8, 0) : word(lane, 1);
            }
        }
        std::memcpy(lanes[lane].descriptors, raw[lane].descriptors, 8);
        lanes[lane].row_factor =
            ninfer::ops::iq::mxb3_row_scale((raw[lane].bases >> (8 * (in_row / 8))) & 0xFFU);
    }
    return lanes;
}

void check_chunks() {
    std::mt19937_64 rng(20261221);
    std::uniform_int_distribution<int> activation(-128, 127);
    for (int trial = 0; trial < 245; ++trial) {
        std::vector<std::uint8_t> segments(std::size_t{kRows} * record::kMxb3SegmentBytes);
        std::vector<double> weights(std::size_t{kRows} * kSuperK);
        const std::uint8_t* rows[kRows];
        for (int row = 0; row < kRows; ++row) {
            std::uint8_t* segment =
                segments.data() + static_cast<std::ptrdiff_t>(row) * record::kMxb3SegmentBytes;
            record::mxb3_random_segment(rng, segment);
            // Every row takes every admitted base word, 8 .. 252, once.
            segment[0] = static_cast<std::uint8_t>(8 + (trial + 15 * row) % 245);
            record::mxb3_dequantize_segment(
                segment, weights.data() + static_cast<std::ptrdiff_t>(row) * kSuperK);
            rows[row] = segment;
        }
        std::vector<std::uint8_t> chunk(Chunk::kBytes);
        record::mxb3_pack_chunk(rows, chunk.data());

        std::vector<int> reads(Chunk::kBytes, 0);
        const auto lanes = run_lanes(chunk.data(), reads);
        for (int byte = 0; byte < Chunk::kBytes; ++byte) {
            // Both K halves of a row read its descriptors, and the four lanes of a quad its bases.
            const int expected = byte < Chunk::kDescriptorOffset ? 1
                                 : byte < Chunk::kBaseOffset     ? 2
                                                                 : 4;
            require(reads[static_cast<std::size_t>(byte)] == expected,
                    "chunk byte " + std::to_string(byte) + " is not loaded as documented");
        }

        for (int ib = 0; ib < kSubBlocks; ++ib) {
            std::array<std::int8_t, 32> x{};
            for (auto& value : x) { value = static_cast<std::int8_t>(activation(rng)); }
            if (trial == 0) { x.fill(-128); }
            std::uint32_t staged[4][2]; // [t]: the eight codes of group t in the weights' order
            for (int t = 0; t < 4; ++t) {
                std::memcpy(staged[t], x.data() + 8 * static_cast<std::ptrdiff_t>(t), 8);
                ninfer::ops::iq::mxfp4::activation_pair(staged[t][0], staged[t][1]);
            }
            for (int row = 0; row < kRows; ++row) {
                const double* w    = weights.data() + static_cast<std::ptrdiff_t>(row) * kSuperK +
                                     32 * static_cast<std::ptrdiff_t>(ib);
                int sum            = 0;
                double exact       = 0.0;
                const float factor = lanes[static_cast<std::size_t>(row)].row_factor;
                for (int kh = 0; kh < 2; ++kh) {
                    const Lane& lane =
                        lanes[16 * static_cast<std::size_t>(kh) + static_cast<std::size_t>(row)];
                    const int shift = lane_decode::level_shift(lane.descriptors, ib);
                    const auto book = book_of(lane_decode::book_index(lane.descriptors, ib));
                    int partial     = 0;
                    for (int s = 0; s < 2; ++s) {
                        std::uint32_t d[2];
                        lane_decode::decode_word(
                            book, lane_decode::code_word(lane.code[s][ib / 4], ib % 4), d[0], d[1]);
                        for (int i = 0; i < 8; ++i) {
                            // Byte i of {even, odd} is weight 2 (i % 4) + i / 4 of the group.
                            const int k     = 8 * (2 * s + kh) + 2 * (i % 4) + i / 4;
                            const int entry = signed_byte(d[i / 4], i % 4);
                            require(static_cast<double>(static_cast<float>(entry << shift) *
                                                        lane.row_factor) == w[k],
                                    "row " + std::to_string(row) + " weight " +
                                        std::to_string(32 * ib + k));
                            partial += entry * signed_byte(staged[2 * s + kh][i / 4], i % 4);
                        }
                    }
                    sum += partial << shift;
                }
                for (int k = 0; k < 32; ++k) {
                    exact += w[k] / static_cast<double>(factor) * x[static_cast<std::size_t>(k)];
                }
                require(std::abs(sum) < (1 << 23) && static_cast<double>(sum) == exact,
                        "sub-block sum of row " + std::to_string(row));
            }
        }
    }
}

} // namespace

int main() {
    try {
        check_code_words();
        check_descriptors();
        check_chunks();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
