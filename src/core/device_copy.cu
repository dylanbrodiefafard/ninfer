#include "core/device_copy.h"

#include "core/device.h"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer {
namespace {

constexpr int kCopyThreads = 256;

// Grid y selects one pitched row; grid x partitions that row into 256-vector tiles. Every
// thread copies one disjoint vector, with a tail guard. There is no shared memory, asynchronous
// staging or synchronization. Host validation bounds each pitch and row below 2^31 bytes, so the
// column index fits 32 bits; a row's offset is formed in 64 bits, since rows * pitch may exceed
// 2^31 (a slot of every layer of a large state pool). Host validation also guarantees alignment
// for Vector. uint4 moves aligned payloads 16 bytes per lane; uint32_t handles the four-byte
// token-panel pitches. Values are copied bit-for-bit without floating-point casts. The rows read
// and written are disjoint, so the restrict qualifiers hold even when the spans interleave.
template <class Vector>
__global__ void copy_device_rows_kernel(Vector* __restrict__ destination,
                                        const Vector* __restrict__ source, int destination_pitch,
                                        int source_pitch, int row_units) {
    const int column = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const auto row   = static_cast<std::int64_t>(blockIdx.y);
    if (column < row_units) {
        destination[row * destination_pitch + column] = source[row * source_pitch + column];
    }
}

// The rows of one list copy, passed by value as a kernel parameter.
struct RowList {
    DeviceRowCopy rows[kMaxDeviceRowCopies];
};

// Grid y selects one listed row; grid x partitions it into tiles of 256 threads times kListUnits
// vectors, so a row of 512 KiB takes 64 CTAs. Each thread copies the vectors at a stride of 256
// from its own index, which keeps a warp's accesses contiguous, with a tail guard. There is no
// shared memory or synchronization. Host validation bounds a row below 2^31 bytes, so the vector
// index fits 32 bits. Rows are disjoint, so the restrict qualifiers hold.
constexpr int kListUnits = 2;

__global__ void copy_device_row_list_kernel(RowList list, int row_units) {
    const DeviceRowCopy& row        = list.rows[blockIdx.y];
    auto* __restrict__ destination  = static_cast<uint4*>(row.destination);
    const auto* __restrict__ source = static_cast<const uint4*>(row.source);
    const int first =
        static_cast<int>(blockIdx.x * blockDim.x) * kListUnits + static_cast<int>(threadIdx.x);
#pragma unroll
    for (int unit = 0; unit < kListUnits; ++unit) {
        const int column = first + unit * kCopyThreads;
        if (column < row_units) { destination[column] = source[column]; }
    }
}

} // namespace

void copy_device_rows_async(void* destination, std::size_t destination_pitch_bytes,
                            const void* source, std::size_t source_pitch_bytes,
                            std::size_t row_bytes, std::size_t rows, cudaStream_t stream) {
    if (rows == 0 || row_bytes == 0) { return; }
    const auto alignment = reinterpret_cast<std::uintptr_t>(destination) |
                           reinterpret_cast<std::uintptr_t>(source) | destination_pitch_bytes |
                           source_pitch_bytes | row_bytes;
    constexpr std::size_t max_index = std::numeric_limits<int>::max();
    if (destination == nullptr || source == nullptr || (alignment & 3U) != 0 ||
        row_bytes > destination_pitch_bytes || row_bytes > source_pitch_bytes ||
        destination_pitch_bytes > max_index || source_pitch_bytes > max_index || rows > 65535) {
        throw std::invalid_argument("device row copy has an invalid pointer, alignment or shape");
    }
    const auto launch = [&]<class Vector>() {
        const auto units = static_cast<int>(row_bytes / sizeof(Vector));
        const dim3 grid(static_cast<unsigned int>((units + kCopyThreads - 1) / kCopyThreads),
                        static_cast<unsigned int>(rows));
        copy_device_rows_kernel<<<grid, kCopyThreads, 0, stream>>>(
            static_cast<Vector*>(destination), static_cast<const Vector*>(source),
            static_cast<int>(destination_pitch_bytes / sizeof(Vector)),
            static_cast<int>(source_pitch_bytes / sizeof(Vector)), units);
    };
    if ((alignment & 15U) == 0) {
        launch.template operator()<uint4>();
    } else {
        launch.template operator()<std::uint32_t>();
    }
    CUDA_CHECK(cudaGetLastError());
}

void copy_device_row_list_async(std::span<const DeviceRowCopy> rows, std::size_t row_bytes,
                                cudaStream_t stream) {
    if (rows.empty() || row_bytes == 0) { return; }
    if (rows.size() > kMaxDeviceRowCopies || row_bytes % sizeof(uint4) != 0 ||
        row_bytes > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("device row list copy has too many rows or an invalid length");
    }
    RowList list{};
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const DeviceRowCopy& row = rows[i];
        if (row.destination == nullptr || row.source == nullptr ||
            ((reinterpret_cast<std::uintptr_t>(row.destination) |
              reinterpret_cast<std::uintptr_t>(row.source)) %
             sizeof(uint4)) != 0) {
            throw std::invalid_argument("device row list copy has a null or unaligned address");
        }
        list.rows[i] = row;
    }
    constexpr std::size_t kTileUnits = std::size_t{kCopyThreads} * kListUnits;
    const std::size_t units          = row_bytes / sizeof(uint4);
    const dim3 grid(static_cast<unsigned int>((units + kTileUnits - 1) / kTileUnits),
                    static_cast<unsigned int>(rows.size()));
    copy_device_row_list_kernel<<<grid, kCopyThreads, 0, stream>>>(list, static_cast<int>(units));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer
