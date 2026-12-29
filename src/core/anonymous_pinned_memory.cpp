#include "core/anonymous_pinned_memory.h"

#include <cuda_runtime_api.h>
#include <sys/mman.h>

#include <cerrno>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <system_error>

namespace ninfer {
namespace {

[[noreturn]] void fail_mapping(const char* operation) {
    throw std::system_error(errno, std::generic_category(),
                            std::string("anonymous pinned host memory: ") + operation);
}

unsigned int register_flags(CudaHostAccess access) noexcept {
    return access == CudaHostAccess::MappedPortable
               ? cudaHostRegisterMapped | cudaHostRegisterPortable
               : cudaHostRegisterDefault;
}

} // namespace

AnonymousPinnedMemory::AnonymousPinnedMemory(std::size_t bytes, CudaHostAccess access)
    : bytes_(bytes) {
    void* const range =
        mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (range == MAP_FAILED) { fail_mapping("map"); }
    data_ = range;
    try {
        // A fork would write-protect the pages for copy-on-write, which also stops the queues.
        if (madvise(data_, bytes_, MADV_DONTFORK) != 0) { fail_mapping("exclude from fork"); }
        // Base pages only, set before the first fault. A huge page mapped by one PMD has that
        // mapping split into base-page entries when a mapping beside it changes inside its 2 MiB,
        // and the split invalidates the range for the driver's notifier although no page moves;
        // the range need not start or end on such a boundary. Collapsing and splitting huge pages
        // themselves respect the pins. A kernel without transparent huge pages rejects the advice
        // with EINVAL and needs none.
        if (madvise(data_, bytes_, MADV_NOHUGEPAGE) != 0 && errno != EINVAL) {
            fail_mapping("exclude from huge pages");
        }
        // Pinning for writes faults in every page; anonymous pages start zeroed.
        const cudaError_t status = cudaHostRegister(data_, bytes_, register_flags(access));
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("anonymous pinned host memory: pin: ") +
                                     cudaGetErrorString(status));
        }
    } catch (...) {
        unmap();
        throw;
    }
}

AnonymousPinnedMemory::~AnonymousPinnedMemory() {
    const cudaError_t status = cudaHostUnregister(data_);
    if (status != cudaSuccess) {
        // A poisoned CUDA context may reject the release. Keep the backing until process exit
        // rather than terminate while propagating the original typed runtime failure.
        std::fprintf(stderr, "anonymous pinned host memory release: %s\n",
                     cudaGetErrorString(status));
        return;
    }
    unmap();
}

void AnonymousPinnedMemory::unmap() const noexcept {
    if (munmap(data_, bytes_) != 0) { std::perror("anonymous pinned host memory unmap"); }
}

} // namespace ninfer
