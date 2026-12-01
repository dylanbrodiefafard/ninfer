#include "core/arena.h"
#include "core/device.h"
#include "ops/kernel/iq_expert_mma.cuh"
#include "ops/kernel/iq_grids.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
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

} // namespace

int main() {
    try {
        const ninfer::DeviceContext device;
        check<mma::IqLaneIq1M>(device, "IQ1_M", ggml::kIq1sGrid);
        check<mma::IqLaneIq2Xxs>(device, "IQ2_XXS", ggml::kIq2xxsGrid);
        check<mma::IqLaneIq2Xs>(device, "IQ2_XS", ggml::kIq2xsGrid);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "IQ lane decode: " << error.what() << '\n';
        return 1;
    }
}
