// CPU test of the gfx1201 VQ4B6 and VQ4B7 lane decode (ops/r9700/vq4_lane.h): the staged table, the
// code extraction, the levels, the stream ownership and the word exchange. A host model runs the
// kernel's 32 lanes over chunks that the test packer writes from random row segments, against
// random books, and compares every weight, value * level * row factor, with the format's reference
// (vq4b6_record_reference.h, vq4b7_record_reference.h), which shares no code with the decode. Each
// sub-block's integer sum over activations is compared exactly with the sum over the reference's
// integers. The cross-lane moves are modelled by their RDNA4 definitions; the gfx1201 Op test
// covers their lowering.

#include "ops/r9700/vq4_lane.h"
#include "ops/vq4b6_record_reference.h"
#include "ops/vq4b7_record_reference.h"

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
#include <utility>
#include <vector>

namespace {

namespace lane_decode = ninfer::ops::iq::vq4;
namespace record      = ninfer::test::iq_record;
using Books           = std::array<std::uint32_t, lane_decode::kBookWords>;
using Table           = std::array<std::uint32_t, lane_decode::kTableWords>;

constexpr int kLanes     = 32;
constexpr int kRows      = 16;
constexpr int kSuperK    = 256;
constexpr int kSubBlocks = 8;

// The format's reference and field widths, as the format's definition gives them.
template <int Bits>
struct Reference;

template <>
struct Reference<6> {
    static constexpr int kSegmentBytes = record::kVq4b6SegmentBytes;
    static constexpr int kBookBits     = 5;
    static constexpr int kFirstLevel   = 5;
    static constexpr auto kRandom      = record::vq4b6_random_segment;
    static constexpr auto kDequantize  = record::vq4b6_dequantize_segment;
    static constexpr auto kPack        = record::vq4b6_pack_chunk;
};

template <>
struct Reference<7> {
    static constexpr int kSegmentBytes = record::kVq4b7SegmentBytes;
    static constexpr int kBookBits     = 4;
    static constexpr int kFirstLevel   = 5;
    static constexpr auto kRandom      = record::vq4b7_random_segment;
    static constexpr auto kDequantize  = record::vq4b7_dequantize_segment;
    static constexpr auto kPack        = record::vq4b7_pack_chunk;
};

// Bit b of code n of a row's group: its word and bit. Word 3 of the 7-bit codes has the row's 16
// bits lowest.
template <int Bits>
std::pair<int, int> code_bit(int n, int b) {
    if constexpr (Bits == 6) {
        return n < 15 ? std::pair{n / 5, 6 * (n % 5) + b} : std::pair{b / 2, 30 + b % 2};
    } else {
        return {(7 * n + b) / 32, (7 * n + b) % 32};
    }
}

void require(bool condition, const std::string& what) {
    if (!condition) { throw std::runtime_error(what); }
}

int signed_byte(std::uint32_t word, int b) {
    return static_cast<std::int8_t>(static_cast<std::uint8_t>(word >> (8 * b)));
}

// TableStage::store.
template <int Bits>
Table staged_table(const Books& books) {
    Table table{};
    for (int i = 0; i < lane_decode::kBookWords; ++i) {
        lane_decode::store_entry<Bits>(table.data(), i, books[i]);
    }
    return table;
}

std::uint32_t read_table(const Table& table, std::uint32_t offset) {
    require(offset % 4 == 0 && offset < sizeof(Table), "table offset out of range");
    return table[offset / 4];
}

// Column::decode of one code.
template <int Bits>
std::uint32_t read_word(const Table& table, std::uint32_t offset,
                        const std::uint32_t (&descriptors)[2], int ib) {
    const std::uint32_t word = read_table(table, offset);
    return Bits == 7 ? word ^ lane_decode::second_twin_mask(descriptors, ib) : word;
}

// Every book and code at every one of the sixteen positions of a row's words, whose other bits are
// random.
template <int Bits>
void check_codes(const Books& books, const Table& table) {
    using Ref                   = Reference<Bits>;
    constexpr int kWords        = lane_decode::Format<Bits>::kWords;
    constexpr unsigned kEntries = 1U << (Bits - 1);
    constexpr int kTwinBits     = Bits - 5; // one for 6-bit codes, two for 7-bit codes
    constexpr int kGainBits     = 8 - Ref::kBookBits - kTwinBits;
    std::mt19937 rng(1214);
    for (unsigned book = 0; book < (1U << Ref::kBookBits); ++book) {
        for (unsigned code = 0; code < 2 * kEntries; ++code) {
            for (int n = 0; n < 16; ++n) {
                std::uint32_t words[kWords];
                for (auto& word : words) { word = static_cast<std::uint32_t>(rng()); }
                for (int b = 0; b < Bits; ++b) {
                    const auto [u, bit] = code_bit<Bits>(n, b);
                    words[u]            = (words[u] & ~(1U << bit)) | (((code >> b) & 1U) << bit);
                }
                const int ib                 = n / 2;
                std::uint32_t descriptors[2] = {static_cast<std::uint32_t>(rng()),
                                                static_cast<std::uint32_t>(rng())};
                const unsigned twin = static_cast<unsigned>(rng()) & ((1U << kTwinBits) - 1);
                const unsigned gain = static_cast<unsigned>(rng()) & ((1U << kGainBits) - 1);
                descriptors[ib / 4] &= ~(0xFFU << (8 * (ib % 4)));
                descriptors[ib / 4] |=
                    (book | twin << Ref::kBookBits | gain << (Ref::kBookBits + kTwinBits))
                    << (8 * (ib % 4));
                const std::uint32_t entry = books[kEntries * book + code % kEntries] ^
                                            ((twin & 1U) != 0 ? 0xFFFF0000U : 0U) ^
                                            ((twin & 2U) != 0 ? 0xFF00FF00U : 0U);
                const auto offset         = lane_decode::entry_offset<Bits>(
                    words, n, lane_decode::book_offset<Bits>(descriptors, ib));
                require(read_word<Bits>(table, offset, descriptors, ib) ==
                            (code >= kEntries ? ~entry : entry),
                        std::to_string(Bits) + "-bit book " + std::to_string(book) + " code " +
                            std::to_string(code) + " at position " + std::to_string(n));
                require(lane_decode::level<Bits>(descriptors, ib) ==
                            Ref::kFirstLevel + static_cast<int>(gain),
                        "level");
            }
        }
    }
}

// What one lane of the kernel holds of a chunk after its loads and the exchange.
template <int Bits>
struct Lane {
    std::uint32_t code[2][lane_decode::Format<Bits>::kWords]; // [s][u]: group 2 s + kh of row c
    std::uint32_t descriptors[2];
    float row_factor;
};

// The 32 lanes' Vq4Column::load and prepare. `reads` counts the loads of every chunk byte.
template <int Bits>
std::array<Lane<Bits>, kLanes> run_lanes(const std::uint8_t* chunk, std::vector<int>& reads) {
    using Chunk = typename lane_decode::Format<Bits>::Chunk;
    std::array<lane_decode::Raw<Bits>, kLanes> raw{};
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
        std::uint32_t low[4];
        load(low, lane_decode::code_low_offset(g, r, kh), 16);
        std::memcpy(raw[lane].code, low, sizeof(low));
        load(raw[lane].code[2], lane_decode::code_high_offset<Bits>(g, r, kh), 8);
        if constexpr (Bits == 7) {
            load(&raw[lane].tail, lane_decode::code_tail_offset<Bits>(g, r, kh), 4);
        }
        load(raw[lane].descriptors, lane_decode::descriptor_offset<Bits>(g, r), 8);
        load(&raw[lane].bases, lane_decode::base_offset<Bits>(g), 2);
    }
    std::array<Lane<Bits>, kLanes> lanes{};
    for (int lane = 0; lane < kLanes; ++lane) {
        const int in_row = lane % 16;
        for (int u = 0; u < 3; ++u) {
            const auto word = [&](int from, int row) {
                return raw[static_cast<std::size_t>(from)].code[u][row];
            };
            // A DPP row shift by 8 writes only the lanes whose source is in their 16-lane row.
            lanes[lane].code[0][u] = in_row >= 8 ? word(lane - 8, 1) : word(lane, 0);
            lanes[lane].code[1][u] = in_row < 8 ? word(lane + 8, 0) : word(lane, 1);
        }
        if constexpr (Bits == 7) {
            const auto tail = [&](int from) {
                return raw[static_cast<std::size_t>(from)].tail >> (16 * (in_row / 8));
            };
            lanes[lane].code[0][3] = tail(in_row >= 8 ? lane - 8 : lane);
            lanes[lane].code[1][3] = tail(in_row < 8 ? lane + 8 : lane);
        }
        std::memcpy(lanes[lane].descriptors, raw[lane].descriptors, 8);
        lanes[lane].row_factor =
            ninfer::ops::iq::vq4_row_scale((raw[lane].bases >> (8 * (in_row / 8))) & 0xFFU);
    }
    return lanes;
}

template <int Bits>
void check_chunks(const Books& books, const Table& table) {
    using Ref   = Reference<Bits>;
    using Chunk = typename lane_decode::Format<Bits>::Chunk;
    std::mt19937_64 rng(20261221);
    std::uniform_int_distribution<int> activation(-128, 127);
    std::vector<std::uint8_t> plane_table(record::kVq4b6TableBytes);
    std::memcpy(plane_table.data(), books.data(), sizeof(books));
    for (int trial = 0; trial < 256; ++trial) {
        std::vector<std::uint8_t> segments(std::size_t{kRows} * Ref::kSegmentBytes);
        std::vector<double> weights(std::size_t{kRows} * kSuperK);
        const std::uint8_t* rows[kRows];
        for (int row = 0; row < kRows; ++row) {
            std::uint8_t* segment =
                segments.data() + static_cast<std::ptrdiff_t>(row) * Ref::kSegmentBytes;
            Ref::kRandom(rng, segment);
            // Every row takes every base byte once.
            segment[0] = static_cast<std::uint8_t>(trial + 15 * row);
            Ref::kDequantize(segment, plane_table.data(),
                             weights.data() + static_cast<std::ptrdiff_t>(row) * kSuperK);
            rows[row] = segment;
        }
        std::vector<std::uint8_t> chunk(Chunk::kBytes);
        Ref::kPack(rows, chunk.data());

        std::vector<int> reads(Chunk::kBytes, 0);
        const auto lanes = run_lanes<Bits>(chunk.data(), reads);
        for (int byte = 0; byte < Chunk::kBytes; ++byte) {
            // Both K halves of a row read its descriptors, and the four lanes of a quad its bases.
            const int expected = byte < Chunk::kDescriptorOffset ? 1
                                 : byte < Chunk::kBaseOffset     ? 2
                                                                 : 4;
            require(reads[static_cast<std::size_t>(byte)] == expected,
                    "chunk byte " + std::to_string(byte) + " is not loaded as documented");
        }

        for (int ib = 0; ib < kSubBlocks; ++ib) {
            std::array<int, 32> x{};
            for (auto& value : x) { value = trial == 0 ? -128 : activation(rng); }
            for (int row = 0; row < kRows; ++row) {
                const double* w    = weights.data() + static_cast<std::ptrdiff_t>(row) * kSuperK +
                                     32 * static_cast<std::ptrdiff_t>(ib);
                const float factor = lanes[static_cast<std::size_t>(row)].row_factor;
                int sum            = 0;
                double exact       = 0.0;
                for (int kh = 0; kh < 2; ++kh) {
                    const Lane<Bits>& lane =
                        lanes[16 * static_cast<std::size_t>(kh) + static_cast<std::size_t>(row)];
                    const int level = lane_decode::level<Bits>(lane.descriptors, ib);
                    const auto book = lane_decode::book_offset<Bits>(lane.descriptors, ib);
                    int partial     = 0;
                    for (int i = 0; i < 16; ++i) {
                        const int s     = i / 8;
                        const auto word = read_word<Bits>(
                            table,
                            lane_decode::entry_offset<Bits>(lane.code[s], 2 * ib + i % 8 / 4, book),
                            lane.descriptors, ib);
                        const int k     = 8 * (2 * s + kh) + i % 8;
                        const int value = signed_byte(word, i % 4);
                        require(static_cast<double>(static_cast<float>(value * level) *
                                                    lane.row_factor) == w[k],
                                "row " + std::to_string(row) + " weight " +
                                    std::to_string(32 * ib + k));
                        partial += value * x[static_cast<std::size_t>(k)];
                    }
                    require(std::abs(partial) < (1 << 23), "24-bit partial sum");
                    sum += partial * level;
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
        std::mt19937 rng(4096);
        Books books{};
        for (auto& word : books) { word = static_cast<std::uint32_t>(rng()); }
        books[0] = 0x80808080U; // the largest magnitude, in the sums with x = -128
        check_codes<6>(books, staged_table<6>(books));
        check_chunks<6>(books, staged_table<6>(books));
        check_codes<7>(books, staged_table<7>(books));
        check_chunks<7>(books, staged_table<7>(books));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
