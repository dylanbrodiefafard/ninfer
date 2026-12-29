#pragma once

// Host memory that both the NVIDIA primary and a HIP expert helper may reach by DMA.

#include <cstddef>
#include <cstdint>

namespace ninfer {

// How CUDA registers the range.
enum class CudaHostAccess : std::uint8_t {
    // Source or target of CUDA copies only (cudaHostRegisterDefault).
    Copies,
    // Also addressed by kernels through cudaHostGetDevicePointer, from every CUDA context
    // (cudaHostRegisterMapped | cudaHostRegisterPortable).
    MappedPortable,
};

/**
 * Private anonymous memory that CUDA pins: the only backing that may also be registered with HIP
 * (HipHostRegistration) or be the pinned end of a HIP copy while helper rounds run.
 *
 * KFD maps a registered range without a pin of its own and stops every queue of the process
 * whenever the kernel unmaps one of its pages. The kernel leaves pinned pages mapped only when
 * they are private anonymous memory: compaction and reclaim skip those before they unmap them,
 * while pinned shared memory, which is what cudaHostAlloc and cudaMallocHost return, is unmapped
 * first and found pinned afterwards.
 *
 * The range starts on a page boundary and starts zeroed. The constructor needs a current CUDA
 * context; it throws std::system_error when the mapping fails and std::runtime_error when CUDA
 * refuses the pin. A HIP registration of the range
 * dies before this object. If CUDA refuses to release the pin, the destructor reports it and keeps
 * the mapping until process exit.
 */
class AnonymousPinnedMemory {
public:
    AnonymousPinnedMemory(std::size_t bytes, CudaHostAccess access);
    ~AnonymousPinnedMemory();

    AnonymousPinnedMemory(const AnonymousPinnedMemory&)            = delete;
    AnonymousPinnedMemory& operator=(const AnonymousPinnedMemory&) = delete;

    [[nodiscard]] void* data() const noexcept { return data_; }

    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }
private:
    void unmap() const noexcept;

    void* data_ = nullptr;
    std::size_t bytes_;
};

} // namespace ninfer
