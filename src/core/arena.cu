#include "core/arena.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

namespace ninfer {
namespace {

std::string cuda_error_message(const char* prefix, cudaError_t err) {
    return std::string(prefix) + ": " + cudaGetErrorName(err) + ": " + cudaGetErrorString(err);
}

void log_cuda_error(const char* op, cudaError_t err) noexcept {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA cleanup failed during %s: %s: %s\n", op, cudaGetErrorName(err),
                     cudaGetErrorString(err));
    }
}

bool is_power_of_two(std::size_t value) { return value != 0 && (value & (value - 1)) == 0; }

std::uintptr_t checked_add_uintptr(std::uintptr_t a, std::size_t b) {
    if (b > std::numeric_limits<std::uintptr_t>::max() - a) {
        throw std::overflow_error("arena address arithmetic overflow");
    }
    return a + b;
}

std::uintptr_t align_up_addr(std::uintptr_t addr, std::size_t align) {
    const std::size_t mask         = align - 1;
    const std::uintptr_t with_mask = checked_add_uintptr(addr, mask);
    return with_mask & ~static_cast<std::uintptr_t>(mask);
}

void free_device(void*& ptr) noexcept {
    if (ptr != nullptr) {
        log_cuda_error("cudaFree", cudaFree(ptr));
        ptr = nullptr;
    }
}

void free_pinned(void*& ptr) noexcept {
    if (ptr != nullptr) {
        log_cuda_error("cudaFreeHost", cudaFreeHost(ptr));
        ptr = nullptr;
    }
}

constexpr std::size_t kMaximumHostPrefaultWorkers = 8;
constexpr std::size_t kHostPrefaultBytesPerWorker = 64ULL * 1024ULL * 1024ULL;

std::size_t system_page_size() {
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (page_size <= 0) { throw std::runtime_error("sysconf(_SC_PAGESIZE) failed"); }
    return static_cast<std::size_t>(page_size);
}

std::size_t align_up_size(std::size_t value, std::size_t alignment) {
    if (value > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        throw std::overflow_error("host arena capacity alignment overflow");
    }
    return (value + alignment - 1) / alignment * alignment;
}

void* allocate_registered_host(std::size_t capacity_bytes, std::size_t& mapping_bytes) {
    const std::size_t page_size = system_page_size();
    mapping_bytes               = align_up_size(capacity_bytes, page_size);
    void* mapping =
        ::mmap(nullptr, mapping_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping == MAP_FAILED) {
        mapping_bytes = 0;
        throw std::system_error(errno, std::generic_category(), "mmap HostPinnedArena");
    }
    // A fork would write-protect the pages for copy-on-write. An expert helper that also registers
    // the range (Flash-Next's adaptive residency) has every queue of the process stopped by that,
    // as by any other invalidation of the range.
    if (::madvise(mapping, mapping_bytes, MADV_DONTFORK) != 0) {
        const int error = errno;
        (void)::munmap(mapping, mapping_bytes);
        mapping_bytes = 0;
        throw std::system_error(error, std::generic_category(), "madvise HostPinnedArena");
    }
#ifdef MADV_NOHUGEPAGE
    // CUDA registration must pin every base page. Avoid first building transparent huge pages
    // that the driver immediately has to split while registering the same range.
    (void)::madvise(mapping, mapping_bytes, MADV_NOHUGEPAGE);
#endif

    const std::size_t requested_workers = 1 + (mapping_bytes - 1) / kHostPrefaultBytesPerWorker;
    const std::size_t worker_count      = std::min(kMaximumHostPrefaultWorkers, requested_workers);
    const std::size_t page_count        = mapping_bytes / page_size;
    const std::size_t pages_per_worker  = 1 + (page_count - 1) / worker_count;
    try {
        std::vector<std::jthread> workers;
        workers.reserve(worker_count);
        for (std::size_t worker = 0; worker < worker_count; ++worker) {
            const std::size_t begin_page = worker * pages_per_worker;
            const std::size_t end_page   = std::min(page_count, begin_page + pages_per_worker);
            if (begin_page == end_page) { break; }
            workers.emplace_back([mapping, page_size, begin_page, end_page] {
                auto* begin = static_cast<unsigned char*>(mapping) + begin_page * page_size;
                std::memset(begin, 0, (end_page - begin_page) * page_size);
            });
        }
    } catch (...) {
        (void)::munmap(mapping, mapping_bytes);
        mapping_bytes = 0;
        throw;
    }

    const cudaError_t registration =
        cudaHostRegister(mapping, mapping_bytes, cudaHostRegisterDefault);
    if (registration != cudaSuccess) {
        (void)::munmap(mapping, mapping_bytes);
        mapping_bytes = 0;
        throw std::runtime_error(cuda_error_message("cudaHostRegister failed", registration));
    }
    return mapping;
}

void free_registered_host(void*& ptr, std::size_t& mapping_bytes) noexcept {
    if (ptr == nullptr) { return; }
    log_cuda_error("cudaHostUnregister", cudaHostUnregister(ptr));
    if (::munmap(ptr, mapping_bytes) != 0) {
        std::fprintf(stderr, "host arena cleanup failed during munmap: %s\n", std::strerror(errno));
    }
    ptr           = nullptr;
    mapping_bytes = 0;
}

} // namespace

DeviceBuffer::DeviceBuffer(std::size_t size_bytes) : bytes(size_bytes) {
    if (bytes == 0) { return; }

    void* ptr             = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaMalloc failed", err));
    }
    p = ptr;
}

DeviceBuffer::~DeviceBuffer() { free_device(p); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept : p(other.p), bytes(other.bytes) {
    other.p     = nullptr;
    other.bytes = 0;
}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this == &other) { return *this; }

    free_device(p);
    p     = other.p;
    bytes = other.bytes;

    other.p     = nullptr;
    other.bytes = 0;
    return *this;
}

void DeviceBuffer::fill(int byte_value) {
    if (bytes == 0) { return; }
    // cudaMemset and pageable cudaMemcpy may return before the device write lands; these
    // helpers are synchronous, so wait on the legacy stream they use.
    cudaError_t err = cudaMemset(p, byte_value, bytes);
    if (err == cudaSuccess) { err = cudaStreamSynchronize(cudaStreamLegacy); }
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaMemset failed", err));
    }
}

void DeviceBuffer::copy_from_host(const void* source, std::size_t count, std::size_t byte_offset) {
    require_range(byte_offset, count, "host-to-device copy");
    if (count == 0) { return; }
    void* destination = static_cast<std::uint8_t*>(p) + byte_offset;
    cudaError_t err   = cudaMemcpy(destination, source, count, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) { err = cudaStreamSynchronize(cudaStreamLegacy); }
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaMemcpy host-to-device failed", err));
    }
    // A pageable H2D cudaMemcpy may return before the device write lands. Settle it before
    // callers submit consumers on non-blocking streams.
    const cudaError_t settled = cudaStreamSynchronize(nullptr);
    if (settled != cudaSuccess) {
        throw std::runtime_error(
            cuda_error_message("host-to-device copy synchronization failed", settled));
    }
}

void DeviceBuffer::copy_to_host(void* destination, std::size_t count,
                                std::size_t byte_offset) const {
    require_range(byte_offset, count, "device-to-host copy");
    if (count == 0) { return; }
    const void* source    = static_cast<const std::uint8_t*>(p) + byte_offset;
    const cudaError_t err = cudaMemcpy(destination, source, count, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaMemcpy device-to-host failed", err));
    }
}

void DeviceBuffer::require_range(std::size_t byte_offset, std::size_t count,
                                 const char* operation) const {
    if (byte_offset > bytes || count > bytes - byte_offset) {
        throw std::out_of_range(std::string(operation) + " exceeds device buffer");
    }
}

DeviceArena::Scope::Scope(DeviceArena& arena) noexcept
    : arena_(&arena), saved_offset_(arena.off_) {}

DeviceArena::Scope::~Scope() noexcept {
    if (arena_ != nullptr && saved_offset_ <= arena_->off_) { arena_->off_ = saved_offset_; }
}

DeviceArena::Scope::Scope(Scope&& other) noexcept
    : arena_(other.arena_), saved_offset_(other.saved_offset_) {
    other.arena_ = nullptr;
}

DeviceArena::DeviceArena(std::size_t capacity_bytes) {
    if (capacity_bytes == 0) {
        throw std::invalid_argument("DeviceArena capacity must be nonzero");
    }

    void* ptr             = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, capacity_bytes);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaMalloc failed", err));
    }

    base_ = ptr;
    cap_  = capacity_bytes;
    off_  = 0;
}

DeviceArena::DeviceArena(DeviceSpan storage)
    : base_(storage.data), cap_(storage.bytes), owns_(false) {
    if (base_ == nullptr || cap_ == 0) {
        throw std::invalid_argument("borrowed DeviceArena storage must be non-empty");
    }
}

DeviceArena::~DeviceArena() {
    if (owns_) { free_device(base_); }
}

DeviceArena::DeviceArena(DeviceArena&& other) noexcept
    : base_(other.base_), cap_(other.cap_), off_(other.off_), peak_(other.peak_),
      owns_(other.owns_) {
    other.base_ = nullptr;
    other.cap_  = 0;
    other.off_  = 0;
    other.peak_ = 0;
    other.owns_ = true;
}

DeviceArena& DeviceArena::operator=(DeviceArena&& other) noexcept {
    if (this == &other) { return *this; }

    if (owns_) { free_device(base_); }
    base_ = other.base_;
    cap_  = other.cap_;
    off_  = other.off_;
    peak_ = other.peak_;
    owns_ = other.owns_;

    other.base_ = nullptr;
    other.cap_  = 0;
    other.off_  = 0;
    other.peak_ = 0;
    other.owns_ = true;
    return *this;
}

DeviceSpan DeviceArena::alloc_bytes(std::size_t bytes, std::size_t align) {
    if (base_ == nullptr) { throw std::runtime_error("DeviceArena has no backing allocation"); }
    if (!is_power_of_two(align)) {
        throw std::invalid_argument("arena alignment must be a nonzero power of two");
    }
    if (bytes == 0) { throw std::invalid_argument("arena allocation must be nonzero"); }

    const std::uintptr_t base_addr           = reinterpret_cast<std::uintptr_t>(base_);
    const std::uintptr_t current_addr        = checked_add_uintptr(base_addr, off_);
    const std::uintptr_t aligned_addr        = align_up_addr(current_addr, align);
    const std::uintptr_t aligned_offset_addr = aligned_addr - base_addr;
    if (aligned_offset_addr > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("arena aligned offset overflows size_t");
    }
    const auto aligned_offset = static_cast<std::size_t>(aligned_offset_addr);
    if (bytes > std::numeric_limits<std::size_t>::max() - aligned_offset) {
        throw std::overflow_error("arena allocation end offset overflows size_t");
    }
    const std::size_t end = aligned_offset + bytes;
    if (end > cap_) { throw std::bad_alloc(); }

    auto* ptr = static_cast<unsigned char*>(base_) + aligned_offset;
    off_      = end;
    if (off_ > peak_) { peak_ = off_; }
    return DeviceSpan{ptr, bytes};
}

Tensor DeviceArena::alloc(DType dtype, std::initializer_list<std::int32_t> shape,
                          std::size_t align) {
    Tensor view(nullptr, dtype, shape);
    const DeviceSpan storage = alloc_bytes(view.bytes(), align);
    return Tensor(storage.data, dtype, shape);
}

DeviceArena::Scope DeviceArena::scope() noexcept { return Scope(*this); }

void DeviceArena::reset() noexcept { off_ = 0; }

void* DeviceArena::base() const noexcept { return base_; }

std::size_t DeviceArena::used() const noexcept { return off_; }

std::size_t DeviceArena::capacity() const noexcept { return cap_; }

std::size_t DeviceArena::peak_used() const noexcept { return peak_; }

void DeviceArena::reset_peak() noexcept { peak_ = off_; }

PinnedHostBuffer::PinnedHostBuffer(std::size_t size_bytes, std::size_t alignment) {
    if (size_bytes == 0) { throw std::invalid_argument("PinnedHostBuffer size must be nonzero"); }
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::invalid_argument("PinnedHostBuffer alignment must be a power of two");
    }
    if (size_bytes > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        throw std::overflow_error("PinnedHostBuffer allocation size overflow");
    }

    void* ptr             = nullptr;
    const cudaError_t err = cudaMallocHost(&ptr, size_bytes + alignment - 1);
    if (err != cudaSuccess) {
        if (err == cudaErrorMemoryAllocation) {
            const cudaError_t pending = cudaGetLastError();
            if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation) {
                throw std::runtime_error(
                    cuda_error_message("cudaMallocHost pending error", pending));
            }
            throw std::bad_alloc();
        }
        throw std::runtime_error(cuda_error_message("cudaMallocHost failed", err));
    }

    const auto address = reinterpret_cast<std::uintptr_t>(ptr);
    const auto aligned = (address + alignment - 1) & ~(alignment - 1);
    allocation_        = ptr;
    // Offsetting the allocation keeps its provenance; the padding is at most the alignment - 1
    // extra bytes requested above.
    data_ = static_cast<std::byte*>(ptr) + (aligned - address);
    size_ = size_bytes;
}

PinnedHostBuffer::~PinnedHostBuffer() { free_pinned(allocation_); }

PinnedHostBuffer::PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
    : allocation_(other.allocation_), data_(other.data_), size_(other.size_) {
    other.allocation_ = nullptr;
    other.data_       = nullptr;
    other.size_       = 0;
}

PinnedHostBuffer& PinnedHostBuffer::operator=(PinnedHostBuffer&& other) noexcept {
    if (this == &other) { return *this; }

    free_pinned(allocation_);
    allocation_ = other.allocation_;
    data_       = other.data_;
    size_       = other.size_;

    other.allocation_ = nullptr;
    other.data_       = nullptr;
    other.size_       = 0;
    return *this;
}

void* PinnedHostBuffer::data() const noexcept { return data_; }

std::size_t PinnedHostBuffer::size() const noexcept { return size_; }

HostPinnedArena::HostPinnedArena(std::size_t capacity_bytes) {
    if (capacity_bytes == 0) {
        throw std::invalid_argument("HostPinnedArena capacity must be nonzero");
    }
    free_.push_back(FreeSpan{0, capacity_bytes});
    base_ = allocate_registered_host(capacity_bytes, mapping_bytes_);
    cap_  = capacity_bytes;
}

HostPinnedArena::~HostPinnedArena() { free_registered_host(base_, mapping_bytes_); }

HostPinnedArena::HostPinnedArena(HostPinnedArena&& other) noexcept
    : base_(other.base_), cap_(other.cap_), used_(other.used_),
      mapping_bytes_(other.mapping_bytes_), free_(std::move(other.free_)),
      live_(std::move(other.live_)) {
    other.base_          = nullptr;
    other.cap_           = 0;
    other.used_          = 0;
    other.mapping_bytes_ = 0;
}

HostPinnedArena& HostPinnedArena::operator=(HostPinnedArena&& other) noexcept {
    if (this == &other) { return *this; }
    free_registered_host(base_, mapping_bytes_);
    base_                = other.base_;
    cap_                 = other.cap_;
    used_                = other.used_;
    mapping_bytes_       = other.mapping_bytes_;
    free_                = std::move(other.free_);
    live_                = std::move(other.live_);
    other.base_          = nullptr;
    other.cap_           = 0;
    other.used_          = 0;
    other.mapping_bytes_ = 0;
    return *this;
}

void* HostPinnedArena::try_alloc(std::size_t bytes, std::size_t align) {
    if (base_ == nullptr) { throw std::runtime_error("HostPinnedArena has no backing allocation"); }
    if (!is_power_of_two(align)) {
        throw std::invalid_argument("arena alignment must be a nonzero power of two");
    }
    if (bytes == 0) { throw std::invalid_argument("arena allocation must be nonzero"); }
    if (bytes > cap_) { return nullptr; }

    const std::uintptr_t base_addr = reinterpret_cast<std::uintptr_t>(base_);
    for (std::size_t index = 0; index < free_.size(); ++index) {
        const FreeSpan span               = free_[index];
        const std::uintptr_t span_addr    = checked_add_uintptr(base_addr, span.offset);
        const std::uintptr_t aligned_addr = align_up_addr(span_addr, align);
        const std::uintptr_t lead_addr    = aligned_addr - span_addr;
        if (lead_addr > std::numeric_limits<std::size_t>::max()) { continue; }
        const auto lead = static_cast<std::size_t>(lead_addr);
        if (lead > span.size || bytes > span.size - lead) { continue; }

        const std::size_t alloc_offset = span.offset + lead;
        const std::size_t tail         = span.size - lead - bytes;
        // N live blocks can separate at most N+1 free spans. Reserve for the
        // new block before publishing it so every later free is allocation-free,
        // including a fragmented release order under host-memory pressure.
        const std::size_t spans = live_.size() + 2;
        if (free_.capacity() < spans) { free_.reserve(std::max(spans, free_.capacity() * 2)); }
        void* ptr           = static_cast<unsigned char*>(base_) + alloc_offset;
        const bool inserted = live_.emplace(ptr, LiveBlock{alloc_offset, bytes}).second;
        if (!inserted) {
            throw std::logic_error("HostPinnedArena allocation overlaps a live block");
        }
        // All potentially allocating work precedes mutation of the free list.
        free_.erase(free_.begin() + static_cast<std::ptrdiff_t>(index));
        if (tail != 0) { insert_free(alloc_offset + bytes, tail); }
        if (lead != 0) { insert_free(span.offset, lead); }
        used_ += bytes;
        return ptr;
    }
    return nullptr;
}

bool HostPinnedArena::try_grow(void* block, std::size_t bytes) {
    const auto allocation = live_.find(block);
    if (allocation == live_.end() || bytes < allocation->second.size) {
        throw std::invalid_argument("invalid pinned arena growth");
    }
    const auto extra = bytes - allocation->second.size;
    if (extra == 0) { return true; }
    const auto end = allocation->second.offset + allocation->second.size;
    for (auto it = free_.begin(); it != free_.end(); ++it) {
        if (it->offset != end || it->size < extra) { continue; }
        it->offset += extra;
        it->size -= extra;
        if (it->size == 0) { free_.erase(it); }
        allocation->second.size = bytes;
        used_ += extra;
        return true;
    }
    return false;
}

void HostPinnedArena::shrink(void* block, std::size_t bytes) {
    const auto it = live_.find(block);
    if (it == live_.end() || bytes == 0 || bytes > it->second.size) {
        throw std::invalid_argument("invalid pinned arena shrink");
    }
    const auto old = it->second.size;
    if (bytes == old) { return; }
    it->second.size = bytes;
    used_ -= old - bytes;
    // Allocation reserved free-list capacity for release, so shortening cannot allocate.
    insert_free(it->second.offset + bytes, old - bytes);
}

void HostPinnedArena::free(void* block) {
    if (block == nullptr) { throw std::invalid_argument("HostPinnedArena free of null"); }
    const auto it = live_.find(block);
    if (it == live_.end()) { throw std::logic_error("HostPinnedArena free of unknown block"); }
    const LiveBlock live = it->second;
    live_.erase(it);
    used_ -= live.size;
    insert_free(live.offset, live.size);
}

void* HostPinnedArena::base() const noexcept { return base_; }

std::size_t HostPinnedArena::capacity() const noexcept { return cap_; }

std::size_t HostPinnedArena::used() const noexcept { return used_; }

void HostPinnedArena::insert_free(std::size_t offset, std::size_t size) {
    if (size == 0) { return; }
    auto it = free_.begin();
    while (it != free_.end() && it->offset < offset) { ++it; }
    if (it != free_.begin()) {
        auto prev = it - 1;
        if (prev->offset + prev->size == offset) {
            prev->size += size;
            if (it != free_.end() && prev->offset + prev->size == it->offset) {
                prev->size += it->size;
                free_.erase(it);
            }
            return;
        }
    }
    if (it != free_.end() && offset + size == it->offset) {
        it->offset = offset;
        it->size += size;
        return;
    }
    free_.insert(it, FreeSpan{offset, size});
}

} // namespace ninfer
