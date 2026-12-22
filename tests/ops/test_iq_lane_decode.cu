#include "core/arena.h"
#include "core/device.h"
#include "ops/kernel/iq_expert_mma.cuh"
#include "ops/kernel/iq_grids.h"
#include "ops/mxb3_record_reference.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

namespace ggml = ninfer::ops::iq;
namespace mma  = ninfer::ops::detail::iq_mma;

constexpr unsigned kThreads = 128;
constexpr unsigned kGroups  = 16; // Eight K sub-blocks of the lane's two rows.

// Each position independently covers the full code space. The offset makes adjacent raw fields
// different, so accidentally reading a neighboring index/sign field cannot pass.
constexpr unsigned group_code(unsigned test_case, unsigned group, unsigned cases) {
    return (test_case + 131 * group) % cases;
}

template <class Codec>
typename Codec::Raw lane_input(unsigned test_case, unsigned cases) {
    typename Codec::Raw raw{};
    std::array<std::uint32_t, 4> index_words{};
    if constexpr (std::is_same_v<Codec, mma::IqLaneIq2Xs>) {
        std::array<std::uint32_t, 8> codes{};
        for (unsigned e = 0; e < kGroups; ++e) {
            codes[e / 2] |= group_code(test_case, e, cases) << (16 * (e % 2));
        }
        raw.code_low  = make_uint4(codes[0], codes[1], codes[2], codes[3]);
        raw.code_high = make_uint4(codes[4], codes[5], codes[6], codes[7]);
    } else {
        std::array<std::uint64_t, 2> metadata{};
        for (unsigned e = 0; e < kGroups; ++e) {
            const unsigned code = group_code(test_case, e, cases);
            index_words[e / 4] |= (code & 0xFFU) << (8 * (e % 4));
            if constexpr (std::is_same_v<Codec, mma::IqLaneIq2Xxs>) {
                metadata[e / 8] |= static_cast<std::uint64_t>(code >> 8) << (7 * (e % 8));
            } else {
                metadata[0] |= static_cast<std::uint64_t>(code >> 8) << (4 * e);
            }
        }
        if constexpr (std::is_same_v<Codec, mma::IqLaneIq2Xxs>) {
            raw.idx = std::bit_cast<uint4>(index_words);
            raw.sgn = std::bit_cast<uint4>(metadata);
        } else {
            raw.qs = std::bit_cast<uint4>(index_words);
            raw.qh = std::bit_cast<uint2>(metadata[0]);
        }
    }
    return raw;
}

// One thread decodes both rows of every 32-K sub-block of one synthetic lane. The CTA stages its
// codec table once and synchronizes before any lookup. All case counts are multiples of kThreads.
template <class Codec>
__global__ void decode_lanes(const typename Codec::Raw* inputs, uint2* outputs) {
    __shared__ __align__(16) typename Codec::GridWord grid[mma::iq_grid_array_words<Codec>()];
    mma::iq_stage_grid<Codec>(grid);
    __syncthreads();

    const unsigned test_case      = kThreads * blockIdx.x + threadIdx.x;
    const typename Codec::Raw raw = inputs[test_case];
#pragma unroll
    for (int ib = 0; ib < mma::kSubBlocks; ++ib) {
        std::uint32_t words[2][2];
        Codec::decode(raw, ib, grid, words);
        const std::size_t out = static_cast<std::size_t>(test_case) * kGroups + 2 * ib;
        outputs[out]          = make_uint2(words[0][0], words[0][1]);
        outputs[out + 1]      = make_uint2(words[1][0], words[1][1]);
    }
}

// The GGML alphabet, independent of the production selector packing and permutation.
template <bool Iq1, std::size_t N>
int reference_byte(const std::uint64_t (&grid)[N], unsigned code, unsigned j) {
    const auto entry = static_cast<std::uint8_t>(grid[code % N] >> (8 * j));
    if constexpr (Iq1) {
        const int delta = code / N == 0 ? 1 : -1;
        return 8 * static_cast<std::int8_t>(entry) + delta;
    } else {
        const auto s7       = static_cast<unsigned>(code / N);
        const bool negative = j == 7 ? std::popcount(s7) % 2 != 0 : ((s7 >> j) & 1U) != 0;
        return negative ? -entry : entry;
    }
}

template <class Codec, std::size_t N>
void check(const ninfer::DeviceContext& device, std::string_view name,
           const std::uint64_t (&grid)[N]) {
    constexpr bool kIq1   = std::is_same_v<Codec, mma::IqLaneIq1M>;
    constexpr auto kCases = static_cast<unsigned>(N) * (kIq1 ? 2U : 128U);
    static_assert(kCases % kThreads == 0);
    using Raw = typename Codec::Raw;
    std::vector<Raw> inputs(kCases);
    for (unsigned i = 0; i < kCases; ++i) { inputs[i] = lane_input<Codec>(i, kCases); }
    ninfer::DeviceBuffer input(inputs.size() * sizeof(Raw));
    input.copy_from_host(inputs.data(), inputs.size() * sizeof(Raw));
    std::vector<uint2> actual(static_cast<std::size_t>(kCases) * kGroups);
    const ninfer::DeviceBuffer output(actual.size() * sizeof(uint2));
    decode_lanes<Codec><<<kCases / kThreads, kThreads, 0, device.stream>>>(
        static_cast<const Raw*>(input.p), static_cast<uint2*>(output.p));
    CUDA_CHECK(cudaGetLastError());
    device.synchronize();
    output.copy_to_host(actual.data(), actual.size() * sizeof(uint2));
    for (unsigned i = 0; i < kCases; ++i) {
        for (unsigned e = 0; e < kGroups; ++e) {
            const unsigned code = group_code(i, e, kCases);
            const uint2 words   = actual[static_cast<std::size_t>(i) * kGroups + e];
            for (unsigned j = 0; j < 8; ++j) {
                const auto byte =
                    static_cast<std::int8_t>((j < 4 ? words.x : words.y) >> (8 * (j % 4)));
                if (byte != reference_byte<kIq1>(grid, code, j)) {
                    throw std::runtime_error(std::string(name) + " code " + std::to_string(code) +
                                             " group " + std::to_string(e) + " byte " +
                                             std::to_string(j));
                }
            }
        }
    }
    std::cout << "OK " << name << ": all " << kCases << " codes in every lane group\n";
}

// Every weight of `chunks` as the lanes of one warp decode it: lane L writes weight
// 256 rho + 32 ib + 8 t + j of each chunk as code * level * d8, with the chunk loaded through
// either load path.
template <bool Stream>
__global__ void decode_mxb3_chunks(const std::uint8_t* chunks, int count, float* weights) {
    using Codec = mma::IqLaneMxb3;
    __shared__ __align__(16) typename Codec::GridWord grid[Codec::kGridWords];
    mma::iq_stage_grid<Codec>(grid);
    __syncthreads();
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    for (int c = static_cast<int>(blockIdx.x) * (static_cast<int>(kThreads) / 32) + warp; c < count;
         c += static_cast<int>(gridDim.x * kThreads / 32)) {
        const typename Codec::Raw raw =
            Codec::load<Stream>(chunks + static_cast<std::ptrdiff_t>(c) * Codec::kChunkBytes, lane);
#pragma unroll
        for (int ib = 0; ib < mma::kSubBlocks; ++ib) {
            std::uint32_t words[2][2];
            Codec::decode(raw, ib, grid, words);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int level   = Codec::level(raw, {}, r, ib, 0);
                const float scale = Codec::d8(raw, r);
                float* out        = weights + static_cast<std::ptrdiff_t>(c) * 4096 +
                                    256 * ((lane >> 2) + 8 * r) + 32 * ib + 8 * (lane & 3);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    // The arithmetic shift sign-extends byte j & 3.
                    const int code = static_cast<int>(words[r][j >> 2] << (24 - 8 * (j & 3))) >> 24;
                    out[j]         = static_cast<float>(code * level) * scale;
                }
            }
        }
    }
}

// Uniform random descriptors and codes, and every admitted base word: 2048 chunks hold each
// (descriptor, code) pair in every lane position many times over. The reference values are exact,
// so the comparison is too.
void check_mxb3(const ninfer::DeviceContext& device) {
    namespace ref          = ninfer::test::iq_record;
    constexpr int kChunks  = 2048;
    constexpr int kWeights = 4096;
    std::mt19937_64 rng(3);
    std::vector<std::uint8_t> chunks(static_cast<std::size_t>(kChunks) * ref::kMxb3ChunkBytes);
    std::vector<float> expected(static_cast<std::size_t>(kChunks) * kWeights);
    std::array<std::uint8_t, ref::kMxb3ChunkBytes> segments{};
    std::array<double, 256> decoded{};
    for (int c = 0; c < kChunks; ++c) {
        const std::uint8_t* rows[16];
        for (int rho = 0; rho < 16; ++rho) {
            std::uint8_t* segment = segments.data() + rho * ref::kMxb3SegmentBytes;
            ref::mxb3_random_segment(rng, segment);
            segment[0] = static_cast<std::uint8_t>(8 + (16 * c + rho) % 245);
            rows[rho]  = segment;
            ref::mxb3_dequantize_segment(segment, decoded.data());
            for (int k = 0; k < 256; ++k) {
                expected[static_cast<std::size_t>(c) * kWeights + 256 * rho + k] =
                    static_cast<float>(decoded[k]);
            }
        }
        ref::mxb3_pack_chunk(rows,
                             chunks.data() + static_cast<std::size_t>(c) * ref::kMxb3ChunkBytes);
    }
    ninfer::DeviceBuffer input(chunks.size());
    input.copy_from_host(chunks.data(), chunks.size());
    const ninfer::DeviceBuffer output(expected.size() * sizeof(float));
    std::vector<float> actual(expected.size());
    for (const bool stream : {false, true}) {
        CUDA_CHECK(cudaMemset(output.p, 0xFF, output.bytes));
        const auto kernel = stream ? decode_mxb3_chunks<true> : decode_mxb3_chunks<false>;
        kernel<<<16, kThreads, 0, device.stream>>>(static_cast<const std::uint8_t*>(input.p),
                                                   kChunks, static_cast<float*>(output.p));
        CUDA_CHECK(cudaGetLastError());
        device.synchronize();
        output.copy_to_host(actual.data(), actual.size() * sizeof(float));
        for (std::size_t i = 0; i < actual.size(); ++i) {
            if (!(actual[i] == expected[i])) {
                throw std::runtime_error("MXB3_BOOK64 chunk " + std::to_string(i / kWeights) +
                                         " row " + std::to_string(i % kWeights / 256) + " weight " +
                                         std::to_string(i % 256));
            }
        }
    }
    std::cout << "OK MXB3_BOOK64: " << kChunks << " random chunks through both load paths\n";
}

} // namespace

int main() {
    try {
        const ninfer::DeviceContext device;
        check<mma::IqLaneIq1M>(device, "IQ1_M", ggml::kIq1sGrid);
        check<mma::IqLaneIq2Xxs>(device, "IQ2_XXS", ggml::kIq2xxsGrid);
        check<mma::IqLaneIq2Xs>(device, "IQ2_XS", ggml::kIq2xsGrid);
        check_mxb3(device);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "IQ lane decode: " << error.what() << '\n';
        return 1;
    }
}
