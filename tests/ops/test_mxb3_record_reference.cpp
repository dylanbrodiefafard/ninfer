// The MXB3_BOOK64 test reference (ops/mxb3_record_reference.h) and the kernels' chunk offsets and
// row factor (ops/kernel/iq_expert_common.h) against golden digests. tests/artifact/test_mxb3.py
// computes the same digests with the Python layout codec and value decoder, which binds the C++ and
// Python readings of the format to each other. Host only.
//
// Input: row rho's segment has base word 8 + 16 rho and byte i >= 1 equal to
// (37 rho + 101 i + i i / 7) mod 256. Digests are 64-bit FNV-1a over the chunk's bytes and over the
// little-endian FP32 values of rows 0 .. 15.

#include "ops/kernel/iq_expert_common.h"
#include "ops/mxb3_record_reference.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

namespace {

using namespace ninfer::test::iq_record;
using Chunk = ninfer::ops::iq::Mxb3Chunk;

constexpr std::uint64_t kChunkDigest = 0xdf8d4e8ea9ccdeb4ULL;
constexpr std::uint64_t kValueDigest = 0x6fdb1e0907801b0cULL;

std::uint64_t fnv1a(std::span<const std::uint8_t> bytes) {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (const std::uint8_t byte : bytes) { hash = (hash ^ byte) * 0x100000001b3ULL; }
    return hash;
}

bool expect(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    return ok;
}

// Every weight read back from the chunk through the kernels' constants: entry * level * row factor.
bool chunk_fields_give(const std::vector<std::uint8_t>& chunk, const std::vector<float>& values) {
    for (int rho = 0; rho < 16; ++rho) {
        const int g       = rho % 8;
        const int r       = rho / 8;
        const float scale = ninfer::ops::iq::mxb3_row_scale(chunk[Chunk::kBaseOffset + 2 * g + r]);
        for (int k = 0; k < 256; ++k) {
            const int ib              = k / 32;
            const int nibble          = k % 8;
            const std::ptrdiff_t word = 16 * (4 * g + k % 32 / 8) + 4 * (2 * (ib / 4) + r);
            const auto field          = [&](int stream) {
                return static_cast<unsigned>(
                           chunk[Chunk::kCodeStreamBytes * stream + word + nibble / 2]) >>
                       (4 * (nibble % 2));
            };
            const unsigned code = ib % 4 < 3 ? field(ib % 4) & 7U
                                             : ((field(0) >> 3) & 1U) | ((field(1) >> 2) & 2U) |
                                                   ((field(2) >> 1) & 4U);
            const unsigned descriptor = chunk[Chunk::kDescriptorOffset + 16 * g + 8 * r + ib];
            const int product = mxb3_entry(descriptor & 63U, code) * (8 >> (descriptor >> 6));
            if (static_cast<float>(product) * scale != values[std::size_t{256} * rho + k]) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

int main() {
    std::vector<std::uint8_t> segments(kMxb3ChunkBytes);
    std::array<double, 256> decoded{};
    std::vector<float> values;
    const std::uint8_t* rows[16];
    bool ok = true;
    for (int rho = 0; rho < 16; ++rho) {
        std::uint8_t* segment = segments.data() + std::ptrdiff_t{kMxb3SegmentBytes} * rho;
        segment[0]            = static_cast<std::uint8_t>(8 + 16 * rho);
        for (int i = 1; i < kMxb3SegmentBytes; ++i) {
            segment[i] = static_cast<std::uint8_t>(37 * rho + 101 * i + i * i / 7);
        }
        rows[rho] = segment;
        mxb3_dequantize_segment(segment, decoded.data());
        for (const double value : decoded) {
            ok = ok && static_cast<double>(static_cast<float>(value)) == value;
            values.push_back(static_cast<float>(value));
        }
    }
    ok = expect(ok, "every weight is exact in FP32");
    std::vector<std::uint8_t> chunk(kMxb3ChunkBytes);
    mxb3_pack_chunk(rows, chunk.data());
    ok = expect(fnv1a(chunk) == kChunkDigest, "packed chunk") && ok;
    std::vector<std::uint8_t> value_bytes;
    for (const float value : values) {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        for (int b = 0; b < 4; ++b) {
            value_bytes.push_back(static_cast<std::uint8_t>(bits >> (8 * b)));
        }
    }
    ok = expect(fnv1a(value_bytes) == kValueDigest, "decoded values") && ok;
    ok = expect(chunk_fields_give(chunk, values), "chunk fields give entry * level * factor") && ok;
    return ok ? 0 : 1;
}
