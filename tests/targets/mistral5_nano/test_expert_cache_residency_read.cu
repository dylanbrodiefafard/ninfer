// What moe_experts does with an expert table and a deferral, reduced to reading: the address of
// each expert is looked up when the kernel runs, not when it is queued.

#include "core/device.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {
// Grid 1, block `count` (at most 512): thread i writes the first and the last word of experts[i]'s
// record to out[2 i] and out[2 i + 1]. The record is at slots[e] when that is nonzero, else at
// table[e]; both are 8-byte aligned device or mapped host addresses.
__global__ void read_records(const std::int64_t* table, const std::int64_t* slots,
                             const std::int32_t* experts, std::size_t record_words,
                             std::uint64_t* out) {
    const std::int32_t e     = experts[threadIdx.x];
    const std::int64_t slot  = slots != nullptr ? slots[e] : 0;
    const auto* record       = reinterpret_cast<const std::uint64_t*>(slot != 0 ? slot : table[e]);
    out[2 * threadIdx.x]     = record[0];
    out[2 * threadIdx.x + 1] = record[record_words - 1];
}
} // namespace

void expert_cache_test_read(const std::int64_t* table, const std::int64_t* slots,
                            const std::int32_t* experts, std::int32_t count,
                            std::size_t record_words, std::uint64_t* out, cudaStream_t stream) {
    read_records<<<1, count, 0, stream>>>(table, slots, experts, record_words, out);
    CUDA_CHECK(cudaGetLastError());
}
