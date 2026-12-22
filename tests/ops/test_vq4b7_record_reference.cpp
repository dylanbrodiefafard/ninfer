// The VQ4B7_BOOK16 test reference (ops/vq4b7_record_reference.h) and the kernels' chunk offsets and
// row factor (ops/kernel/iq_expert_common.h) against golden digests. tests/artifact/test_vq4b7.py
// computes the same digests with the Python layout codec and value decoder, which binds the C++ and
// Python readings of the format to each other. Host only.
//
// Input: row rho's segment has base byte 1 + 17 rho and byte i >= 1 equal to
// (37 rho + 101 i + i i / 7) mod 256, and byte n of the book table is (73 n + n n / 11) mod 256.
// Digests are 64-bit FNV-1a over the chunk's bytes and over the
// little-endian FP32 values of rows 0 .. 15.

#include "ops/kernel/iq_expert_common.h"
#include "ops/vq4b7_record_reference.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <vector>

namespace {

using namespace ninfer::test::iq_record;
using Chunk = ninfer::ops::iq::Vq4b7Chunk;

constexpr std::uint64_t kChunkDigest = 0x0e6fe5a1ccf4d063ULL;
constexpr std::uint64_t kValueDigest = 0x14f796f4d7b03866ULL;

std::uint64_t fnv1a(std::span<const std::uint8_t> bytes) {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (const std::uint8_t byte : bytes) { hash = (hash ^ byte) * 0x100000001b3ULL; }
    return hash;
}

bool expect(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    return ok;
}

// Every weight read back from the chunk through the kernels' constants: value * level * row factor.
bool chunk_fields_give(const std::vector<std::uint8_t>& chunk,
                       const std::vector<std::uint8_t>& table, const std::vector<float>& values) {
    const auto word = [&](int byte) {
        std::uint32_t value;
        std::memcpy(&value, chunk.data() + byte, sizeof(value));
        return value;
    };
    for (int rho = 0; rho < 16; ++rho) {
        const int g       = rho % 8;
        const int r       = rho / 8;
        const float scale = ninfer::ops::iq::vq4_row_scale(chunk[Chunk::kBaseOffset + 2 * g + r]);
        for (int k = 0; k < 256; ++k) {
            const int ib   = k / 32;
            const int lane = 4 * g + k % 32 / 8;
            const int n    = 2 * ib + k % 8 / 4;
            std::uint16_t last;
            const int tail = Chunk::kCodeTailOffset + 4 * lane + 2 * r;
            std::memcpy(&last, chunk.data() + tail, sizeof(last));
            const std::uint64_t low =
                word(16 * lane + 4 * r) | std::uint64_t{word(16 * lane + 8 + 4 * r)} << 32;
            const std::uint64_t high =
                word(Chunk::kCodeHighOffset + 8 * lane + 4 * r) | std::uint64_t{last} << 32;
            const int bit = 7 * n;
            const std::uint64_t code_bits =
                bit >= 64 ? high >> (bit - 64) : low >> bit | (bit > 57 ? high << (64 - bit) : 0);
            const auto code           = static_cast<unsigned>(code_bits & 127U);
            const unsigned descriptor = chunk[Chunk::kDescriptorOffset + 16 * g + 8 * r + ib];
            const int product         = vq4b7_product(table.data(), descriptor, code, k % 4);
            if (static_cast<float>(product) * scale != values[std::size_t{256} * rho + k]) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

int main() {
    std::vector<std::uint8_t> segments(kVq4b7ChunkBytes);
    std::vector<std::uint8_t> table(kVq4b7TableBytes);
    for (int n = 0; n < kVq4b7TableBytes; ++n) {
        table[static_cast<std::size_t>(n)] = static_cast<std::uint8_t>(73 * n + n * n / 11);
    }
    std::array<double, 256> decoded{};
    std::vector<float> values;
    const std::uint8_t* rows[16];
    bool ok = true;
    for (int rho = 0; rho < 16; ++rho) {
        std::uint8_t* segment = segments.data() + std::ptrdiff_t{kVq4b7SegmentBytes} * rho;
        segment[0]            = static_cast<std::uint8_t>(1 + 17 * rho);
        for (int i = 1; i < kVq4b7SegmentBytes; ++i) {
            segment[i] = static_cast<std::uint8_t>(37 * rho + 101 * i + i * i / 7);
        }
        rows[rho] = segment;
        vq4b7_dequantize_segment(segment, table.data(), decoded.data());
        for (const double value : decoded) {
            ok = ok && static_cast<double>(static_cast<float>(value)) == value;
            values.push_back(static_cast<float>(value));
        }
    }
    ok = expect(ok, "every weight is exact in FP32");
    std::vector<std::uint8_t> chunk(kVq4b7ChunkBytes);
    vq4b7_pack_chunk(rows, chunk.data());
    ok = expect(fnv1a(chunk) == kChunkDigest, "packed chunk") && ok;
    std::vector<std::uint8_t> value_bytes;
    for (const float value : values) {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        for (int b = 0; b < 4; ++b) {
            value_bytes.push_back(static_cast<std::uint8_t>(bits >> (8 * b)));
        }
    }
    ok = expect(fnv1a(value_bytes) == kValueDigest, "decoded values") && ok;
    ok = expect(chunk_fields_give(chunk, table, values),
                "chunk fields give entry * level * factor") &&
         ok;
    return ok ? 0 : 1;
}
