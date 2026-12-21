#include "core/paged_row_store.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ninfer {
namespace {

std::runtime_error io_error(const std::string& name, const std::string& what) {
    return std::runtime_error("paged row file " + name + ": " + what + ": " + std::strerror(errno));
}

// Resident scan chunk: 4096 pages (16 MiB). Its rows are a multiple of 64 for every
// rows_per_page, so every chunk but the last covers whole 64-row words and its worker alone
// writes their residency bits and ranks.
constexpr std::int64_t kScanChunkPages = 4096;
static_assert(kScanChunkPages % 64 == 0);
constexpr std::size_t kHugePageBytes = std::size_t{2} << 20;

// Runs body(worker) on kRowStoreScanWorkers threads, joins them all, and rethrows the first
// worker failure in worker order.
template <class Body>
void run_scan_workers(const Body& body) {
    std::array<std::exception_ptr, kRowStoreScanWorkers> failures{};
    {
        std::vector<std::jthread> threads;
        threads.reserve(kRowStoreScanWorkers);
        for (std::size_t worker = 0; worker < kRowStoreScanWorkers; ++worker) {
            threads.emplace_back([&, worker] {
                try {
                    body(worker);
                } catch (...) { failures[worker] = std::current_exception(); }
            });
        }
    }
    for (const auto& failure : failures) {
        if (failure) { std::rethrow_exception(failure); }
    }
}

} // namespace

PagedRowFile::PagedRowFile(const std::filesystem::path& path)
    : fd_(::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC)), name_(path.string()) {
    if (fd_ < 0) { throw io_error(name_, "open"); }
    struct stat status{};
    if (::fstat(fd_, &status) != 0) {
        const int error = errno;
        ::close(fd_);
        errno = error;
        throw io_error(name_, "fstat");
    }
    bytes_ = status.st_size;
}

PagedRowFile::~PagedRowFile() {
    if (fd_ >= 0) { ::close(fd_); }
}

PagedRowFile::PagedRowFile(PagedRowFile&& other) noexcept
    : fd_(std::exchange(other.fd_, -1)), bytes_(std::exchange(other.bytes_, 0)),
      name_(std::move(other.name_)) {}

PagedRowFile& PagedRowFile::operator=(PagedRowFile&& other) noexcept {
    if (this != &other) {
        if (fd_ >= 0) { ::close(fd_); }
        fd_    = std::exchange(other.fd_, -1);
        bytes_ = std::exchange(other.bytes_, 0);
        name_  = std::move(other.name_);
    }
    return *this;
}

std::size_t PagedRowFile::read_bytes(std::uint8_t* buffer, std::size_t bytes, std::int64_t offset,
                                     bool end_of_file_allowed) const {
    std::size_t done = 0;
    while (done < bytes) {
        const std::int64_t at = offset + static_cast<std::int64_t>(done);
        const ssize_t n       = ::pread(fd_, buffer + done, bytes - done, static_cast<off_t>(at));
        if (n < 0 && errno == EINTR) { continue; }
        if (n < 0) { throw io_error(name_, "pread at " + std::to_string(at)); }
        if (n == 0) {
            if (end_of_file_allowed) { break; }
            throw std::runtime_error("paged row file " + name_ +
                                     ": unexpected end of file reading at " + std::to_string(at));
        }
        done += static_cast<std::size_t>(n);
    }
    return done;
}

void PagedRowFile::read(std::uint8_t* buffer, std::size_t bytes, std::int64_t offset) const {
    static_cast<void>(read_bytes(buffer, bytes, offset, false));
}

std::size_t PagedRowFile::read_to_end(std::uint8_t* buffer, std::size_t bytes,
                                      std::int64_t offset) const {
    return read_bytes(buffer, bytes, offset, true);
}

std::array<std::uint8_t, kRowStorePageBytes> PagedRowFile::read_first_page() const {
    struct alignas(kRowStorePageBytes) Page {
        std::array<std::uint8_t, kRowStorePageBytes> bytes;
    };

    const auto page = std::make_unique<Page>();
    read(page->bytes.data(), kRowStorePageBytes, 0);
    return page->bytes;
}

void PagedRowStore::AlignedFree::operator()(std::uint8_t* pointer) const noexcept {
    std::free(pointer);
}

PagedRowStore::AlignedBuffer PagedRowStore::aligned_buffer(std::size_t bytes) {
    void* buffer = std::aligned_alloc(kRowStorePageBytes, bytes);
    if (buffer == nullptr) { throw std::bad_alloc(); }
    return AlignedBuffer(static_cast<std::uint8_t*>(buffer));
}

PagedRowStore::AnonymousRegion::AnonymousRegion(std::size_t bytes) {
    if (bytes == 0 || bytes > std::numeric_limits<std::size_t>::max() - kHugePageBytes) {
        throw std::invalid_argument("paged row store: invalid resident region size");
    }
    mapped_  = bytes + kHugePageBytes;
    mapping_ = ::mmap(nullptr, mapped_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping_ == MAP_FAILED) {
        mapping_ = nullptr;
        throw io_error("resident tier", "map " + std::to_string(bytes) + " bytes");
    }
    const auto address = reinterpret_cast<std::uintptr_t>(mapping_);
    // NOLINTNEXTLINE(performance-no-int-to-ptr): aligning inside the mapping just created.
    data_ = reinterpret_cast<std::uint8_t*>((address + kHugePageBytes - 1) & ~(kHugePageBytes - 1));
    // Huge pages only spare TLB misses, so a kernel without transparent huge pages (EINVAL) keeps
    // the region on base pages.
    if (::madvise(data_, bytes, MADV_HUGEPAGE) != 0 && errno != EINVAL) {
        const int error = errno;
        ::munmap(mapping_, mapped_);
        mapping_ = nullptr;
        errno    = error;
        throw io_error("resident tier", "madvise MADV_HUGEPAGE");
    }
}

PagedRowStore::AnonymousRegion::~AnonymousRegion() {
    if (mapping_ != nullptr) { ::munmap(mapping_, mapped_); }
}

PagedRowStore::AnonymousRegion::AnonymousRegion(AnonymousRegion&& other) noexcept
    : mapping_(std::exchange(other.mapping_, nullptr)), mapped_(std::exchange(other.mapped_, 0)),
      data_(std::exchange(other.data_, nullptr)) {}

PagedRowStore::AnonymousRegion&
PagedRowStore::AnonymousRegion::operator=(AnonymousRegion&& other) noexcept {
    if (this != &other) {
        if (mapping_ != nullptr) { ::munmap(mapping_, mapped_); }
        mapping_ = std::exchange(other.mapping_, nullptr);
        mapped_  = std::exchange(other.mapped_, 0);
        data_    = std::exchange(other.data_, nullptr);
    }
    return *this;
}

PagedRowStore::PagedRowStore(PagedRowFile file, const Options& options)
    : file_(std::move(file)), layout_(options.layout),
      measure_disk_batches_(options.measure_disk_batches) {
    if (options.io_threads < 1 || options.cache_rows < kRowStoreCacheWays) {
        throw std::invalid_argument(
            "paged row store: io_threads >= 1 and cache_rows >= 8 required");
    }
    if (layout_.rows < 1 || layout_.record_bytes < 1 || layout_.rows_per_page < 1 ||
        layout_.rows_per_page > kRowStorePageBytes / layout_.record_bytes ||
        layout_.body_offset_bytes < kRowStorePageBytes ||
        layout_.body_offset_bytes % kRowStorePageBytes != 0) {
        throw std::invalid_argument("paged row store: invalid layout");
    }
    // By subtraction and division, so no bound check can overflow.
    if (file_.bytes() < layout_.body_offset_bytes ||
        (file_.bytes() - layout_.body_offset_bytes) / kRowStorePageBytes < layout_.body_pages()) {
        throw std::runtime_error("paged row file " + file_.name() + ": " +
                                 std::to_string(file_.bytes()) + " bytes hold no body of " +
                                 std::to_string(layout_.rows) + " rows");
    }
    record_bytes_      = static_cast<std::size_t>(layout_.record_bytes);
    const auto threads = static_cast<std::size_t>(options.io_threads);
    // One page per I/O thread and one, last, for the calling thread.
    worker_pages_ = aligned_buffer((threads + 1) * kRowStorePageBytes);

    cache_sets_ = options.cache_rows / kRowStoreCacheWays;
    cache_ways_.resize(cache_sets_ * kRowStoreCacheWays);
    cache_records_.resize(cache_sets_ * kRowStoreCacheWays * record_bytes_);

    io_threads_.reserve(threads);
    try {
        for (std::size_t i = 0; i < threads; ++i) {
            std::uint8_t* page = worker_pages_.get() + i * kRowStorePageBytes;
            io_threads_.emplace_back([this, page] { io_loop(page); });
        }
    } catch (...) {
        stop_workers();
        throw;
    }
}

PagedRowStore::~PagedRowStore() { stop_workers(); }

void PagedRowStore::stop_workers() noexcept {
    stopping_.store(true, std::memory_order_release);
    wake_.fetch_add(1, std::memory_order_release);
    wake_.notify_all();
    for (auto& thread : io_threads_) { thread.join(); }
}

std::uint64_t PagedRowStore::resident_index_bytes() const noexcept {
    const auto words = static_cast<std::uint64_t>((layout_.rows + 63) / 64);
    return words * (sizeof(std::uint64_t) + sizeof(std::uint32_t));
}

std::uint64_t PagedRowStore::resident_capacity_limit() const noexcept {
    return static_cast<std::uint64_t>(layout_.rows) * record_bytes_ + resident_index_bytes();
}

std::int64_t PagedRowStore::resident_slots(std::uint64_t capacity_bytes) const {
    const std::uint64_t index_bytes = resident_index_bytes();
    if (capacity_bytes < index_bytes + record_bytes_ ||
        capacity_bytes > resident_capacity_limit()) {
        throw std::invalid_argument(
            "paged row store: resident capacity of " + std::to_string(capacity_bytes) +
            " bytes is outside [" + std::to_string(index_bytes + record_bytes_) + ", " +
            std::to_string(resident_capacity_limit()) + "] (one record to every row resident)");
    }
    if (layout_.rows > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("paged row store: a resident tier needs at most 2^32 - 1 rows");
    }
    // At most rows < 2^32.
    return static_cast<std::int64_t>((capacity_bytes - index_bytes) / record_bytes_);
}

bool PagedRowStore::resident(std::int64_t row) const noexcept {
    if (resident_bits_.empty()) { return false; }
    const auto word = static_cast<std::size_t>(row) / 64;
    return (resident_bits_[word] >> (static_cast<std::uint64_t>(row) % 64) & 1U) != 0;
}

const std::uint8_t* PagedRowStore::resident_record(std::int64_t row) const noexcept {
    const auto word           = static_cast<std::size_t>(row) / 64;
    const std::uint64_t below = (std::uint64_t{1} << (static_cast<std::uint64_t>(row) % 64)) - 1;
    const auto slot = static_cast<std::size_t>(resident_ranks_[word]) +
                      static_cast<std::size_t>(std::popcount(resident_bits_[word] & below));
    return resident_records_.data() + slot * record_bytes_;
}

void PagedRowStore::sample_pages(
    std::int64_t stride_pages, const std::stop_token& stop,
    const std::function<void(std::size_t worker, const RowPages& page)>& visit) {
    if (stride_pages < 1) {
        throw std::invalid_argument("paged row store: sample stride must be at least one page");
    }
    const std::int64_t body_pages = layout_.body_pages();
    const std::int64_t samples    = (body_pages - 1) / stride_pages + 1;
    std::array<AlignedBuffer, kRowStoreScanWorkers> pages;
    for (auto& page : pages) { page = aligned_buffer(kRowStorePageBytes); }
    run_scan_workers([&](std::size_t worker) {
        std::uint8_t* page = pages[worker].get();
        for (auto k = static_cast<std::int64_t>(worker); k < samples && !stop.stop_requested();
             k += static_cast<std::int64_t>(kRowStoreScanWorkers)) {
            const std::int64_t body_page = k * stride_pages;
            file_.read(page, kRowStorePageBytes, page_offset(body_page));
            const std::int64_t first_row = body_page * layout_.rows_per_page;
            visit(worker,
                  RowPages(page, first_row,
                           std::min<std::int64_t>(layout_.rows_per_page, layout_.rows - first_row),
                           layout_));
        }
    });
}

std::optional<std::vector<std::int64_t>> PagedRowStore::load_resident(const ResidentScan& scan,
                                                                      const std::stop_token& stop) {
    if (!resident_bits_.empty()) {
        throw std::logic_error("paged row store: the resident tier is already loaded");
    }
    const std::size_t classes = scan.quotas.size();
    if (classes == 0 || classes > kRowNotAdmitted || !scan.classify) {
        throw std::invalid_argument("paged row store: a resident scan needs 1 to 255 classes");
    }
    std::int64_t slots = 0;
    for (const std::int64_t quota : scan.quotas) {
        if (quota < 0 || quota > layout_.rows - slots) {
            throw std::invalid_argument(
                "paged row store: resident quotas must be nonnegative and sum to at most the rows");
        }
        slots += quota;
    }
    if (slots == 0) {
        throw std::invalid_argument("paged row store: resident quotas admit no row");
    }
    if (layout_.rows > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("paged row store: a resident tier needs at most 2^32 - 1 rows");
    }
    settle();

    // Each worker reads a chunk, classifies it and counts its candidates; chunks then take their
    // admissions and slot base strictly in chunk order (the turn), and copy in parallel.
    const std::int64_t body_pages = layout_.body_pages();
    const auto words              = static_cast<std::size_t>((layout_.rows + 63) / 64);
    const std::size_t chunk_bytes = static_cast<std::size_t>(kScanChunkPages) * kRowStorePageBytes;
    const std::size_t chunk_rows =
        static_cast<std::size_t>(kScanChunkPages) * static_cast<std::size_t>(layout_.rows_per_page);
    std::vector<std::uint64_t> bits(words, 0);
    std::vector<std::uint32_t> ranks(words, 0);
    AnonymousRegion records(static_cast<std::size_t>(slots) * record_bytes_);
    std::array<AlignedBuffer, kRowStoreScanWorkers> buffers;
    for (auto& buffer : buffers) { buffer = aligned_buffer(chunk_bytes); }
    const std::int64_t chunks = (body_pages - 1) / kScanChunkPages + 1;
    std::atomic<std::int64_t> next_chunk{0};
    std::atomic<std::int64_t> turn{0};
    std::atomic<bool> failed{false};
    // Owned by the worker holding the turn.
    std::vector<std::int64_t> remaining(scan.quotas.begin(), scan.quotas.end());
    std::int64_t next_slot = 0;
    run_scan_workers([&](std::size_t worker) {
        std::uint8_t* buffer = buffers[worker].get();
        std::vector<std::uint8_t> row_classes(chunk_rows);
        std::vector<std::int64_t> candidates(classes);
        std::vector<std::int64_t> admitted(classes);
        std::vector<std::int64_t> taken(classes);
        std::exception_ptr error;
        for (;;) {
            const std::int64_t chunk = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (chunk >= chunks) { break; }
            const std::int64_t first_page = chunk * kScanChunkPages;
            const std::int64_t pages      = std::min(kScanChunkPages, body_pages - first_page);
            const std::int64_t first_row  = first_page * layout_.rows_per_page;
            const std::int64_t chunk_count =
                std::min(layout_.rows - first_row, pages * layout_.rows_per_page);
            const auto count = static_cast<std::size_t>(chunk_count);
            std::ranges::fill(candidates, 0);
            // A stop request reads nothing more; each chunk still takes its turn.
            bool readable = !failed.load(std::memory_order_relaxed) && !stop.stop_requested();
            if (readable) {
                try {
                    file_.read(buffer, static_cast<std::size_t>(pages) * kRowStorePageBytes,
                               page_offset(first_page));
                    scan.classify(RowPages(buffer, first_row, chunk_count, layout_),
                                  std::span<std::uint8_t>(row_classes).first(count));
                    for (std::size_t i = 0; i < count; ++i) {
                        const std::uint8_t row_class = row_classes[i];
                        if (row_class == kRowNotAdmitted) { continue; }
                        if (row_class >= classes) {
                            throw std::logic_error(
                                "paged row store: the classifier returned an unknown class");
                        }
                        ++candidates[row_class];
                    }
                } catch (...) {
                    if (!error) { error = std::current_exception(); }
                    failed.store(true, std::memory_order_relaxed);
                    readable = false;
                }
            }
            // Every chunk takes its turn, admitting nothing after a failure, so no worker waits
            // forever on a chunk whose read failed.
            for (std::int64_t current = turn.load(std::memory_order_acquire); current != chunk;
                 current              = turn.load(std::memory_order_acquire)) {
                turn.wait(current, std::memory_order_acquire);
            }
            std::int64_t chunk_admitted = 0;
            for (std::size_t c = 0; c < classes; ++c) {
                admitted[c] = readable ? std::min(candidates[c], remaining[c]) : 0;
                remaining[c] -= admitted[c];
                chunk_admitted += admitted[c];
            }
            std::int64_t slot = next_slot;
            next_slot += chunk_admitted;
            turn.store(chunk + 1, std::memory_order_release);
            turn.notify_all();
            if (!readable) { continue; }
            std::ranges::fill(taken, 0);
            const RowPages chunk_pages(buffer, first_row, chunk_count, layout_);
            for (std::size_t i = 0; i < count; ++i) {
                const std::int64_t row = first_row + static_cast<std::int64_t>(i);
                const auto word        = static_cast<std::size_t>(row) / 64;
                if (row % 64 == 0) { ranks[word] = static_cast<std::uint32_t>(slot); }
                const std::uint8_t row_class = row_classes[i];
                if (row_class == kRowNotAdmitted || taken[row_class] == admitted[row_class]) {
                    continue;
                }
                bits[word] |= std::uint64_t{1} << (static_cast<std::uint64_t>(row) % 64);
                std::memcpy(records.data() + static_cast<std::size_t>(slot) * record_bytes_,
                            chunk_pages.record(static_cast<std::int64_t>(i)), record_bytes_);
                ++taken[row_class];
                ++slot;
            }
        }
        if (error) { std::rethrow_exception(error); }
    });
    if (stop.stop_requested()) { return std::nullopt; }
    resident_bits_    = std::move(bits);
    resident_ranks_   = std::move(ranks);
    resident_records_ = std::move(records);
    std::vector<std::int64_t> result(classes);
    for (std::size_t c = 0; c < classes; ++c) { result[c] = scan.quotas[c] - remaining[c]; }
    return result;
}

bool PagedRowStore::load_resident_ranked(const RankedRows& ranked, std::int64_t count,
                                         const std::stop_token& stop) {
    if (!resident_bits_.empty()) {
        throw std::logic_error("paged row store: the resident tier is already loaded");
    }
    if (count < 1 || count > ranked.entries || count > layout_.rows) {
        throw std::invalid_argument("paged row store: ranked tier of " + std::to_string(count) +
                                    " rows is outside [1, min(entries, rows)]");
    }
    if (ranked.offset_bytes % kRowStorePageBytes != 0 ||
        ranked.offset_bytes < page_offset(layout_.body_pages())) {
        throw std::invalid_argument(
            "paged row store: ranked rows must start on a page past the body");
    }
    if (layout_.rows > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("paged row store: a resident tier needs at most 2^32 - 1 rows");
    }
    const std::int64_t per_page = ranked.entries_per_page;
    if (per_page < 1 ||
        per_page * static_cast<std::int64_t>(sizeof(std::uint32_t)) > ranked.record_offset_bytes ||
        ranked.record_offset_bytes + per_page * static_cast<std::int64_t>(record_bytes_) >
            kRowStorePageBytes) {
        throw std::invalid_argument("paged row store: ranked page geometry does not fit a page");
    }
    // count <= rows < 2^32, so the page span fits in 64 bits.
    const std::int64_t pages = (count + per_page - 1) / per_page;
    if (ranked.offset_bytes + pages * kRowStorePageBytes > file_.bytes()) {
        throw std::runtime_error("paged row file " + file_.name() + ": " + std::to_string(count) +
                                 " ranked rows extend past the file");
    }
    settle();

    // One sequential pass of whole pages in 16 MiB reads. Records land in rank order; their row
    // ids go to `slots`.
    constexpr std::int64_t kChunkPages = std::int64_t{4096};
    const auto words                   = static_cast<std::size_t>((layout_.rows + 63) / 64);
    std::vector<std::uint64_t> bits(words, 0);
    std::vector<std::uint32_t> ranks(words, 0);
    std::vector<std::uint32_t> slots(static_cast<std::size_t>(count));
    AnonymousRegion records(static_cast<std::size_t>(count) * record_bytes_);
    const AlignedBuffer chunk =
        aligned_buffer(static_cast<std::size_t>(kChunkPages) * kRowStorePageBytes);
    for (std::int64_t page = 0; page < pages; page += kChunkPages) {
        if (stop.stop_requested()) { return false; }
        const std::int64_t run = std::min(kChunkPages, pages - page);
        file_.read(chunk.get(), static_cast<std::size_t>(run) * kRowStorePageBytes,
                   ranked.offset_bytes + page * kRowStorePageBytes);
        for (std::int64_t q = 0; q < run; ++q) {
            const std::uint8_t* bytes =
                chunk.get() + static_cast<std::size_t>(q) * kRowStorePageBytes;
            const std::int64_t first = (page + q) * per_page;
            for (std::int64_t j = 0; j < std::min(per_page, count - first); ++j) {
                std::uint32_t row = 0;
                std::memcpy(&row, bytes + j * sizeof(row), sizeof(row));
                const std::uint64_t bit = std::uint64_t{1} << (row % 64);
                if (row >= layout_.rows || (bits[row / 64] & bit) != 0) {
                    throw std::runtime_error(
                        "paged row file " + file_.name() + ": ranked entry " +
                        std::to_string(first + j) + " names row " + std::to_string(row) +
                        (row >= layout_.rows ? " outside the file" : " twice"));
                }
                bits[row / 64] |= bit;
                slots[static_cast<std::size_t>(first + j)] = row;
                std::memcpy(records.data() + static_cast<std::size_t>(first + j) * record_bytes_,
                            bytes + ranked.record_offset_bytes +
                                static_cast<std::size_t>(j) * record_bytes_,
                            record_bytes_);
            }
        }
    }
    // Ranks, then each entry's row-order slot, then the records permuted in place by cycles: each
    // swap puts one record in its final slot.
    std::uint32_t rank = 0;
    for (std::size_t word = 0; word < words; ++word) {
        ranks[word] = rank;
        rank += static_cast<std::uint32_t>(std::popcount(bits[word]));
    }
    for (std::uint32_t& slot : slots) {
        const std::uint64_t below = (std::uint64_t{1} << (slot % 64)) - 1;
        slot =
            ranks[slot / 64] + static_cast<std::uint32_t>(std::popcount(bits[slot / 64] & below));
    }
    std::vector<std::uint8_t> carried(record_bytes_);
    for (std::size_t i = 0; i < slots.size(); ++i) {
        while (slots[i] != i) {
            const std::size_t j = slots[i];
            std::uint8_t* a     = records.data() + i * record_bytes_;
            std::uint8_t* b     = records.data() + j * record_bytes_;
            std::memcpy(carried.data(), a, record_bytes_);
            std::memcpy(a, b, record_bytes_);
            std::memcpy(b, carried.data(), record_bytes_);
            std::swap(slots[i], slots[j]);
        }
    }
    resident_bits_    = std::move(bits);
    resident_ranks_   = std::move(ranks);
    resident_records_ = std::move(records);
    return true;
}

const std::uint8_t* PagedRowStore::cache_lookup(std::int64_t row) const {
    const std::size_t first = static_cast<std::size_t>(row) % cache_sets_ * kRowStoreCacheWays;
    for (std::size_t way = first; way < first + kRowStoreCacheWays; ++way) {
        if (cache_ways_[way].row == row) { return cache_records_.data() + way * record_bytes_; }
    }
    return nullptr;
}

void PagedRowStore::cache_touch(std::int64_t row, const std::uint8_t* record) {
    const std::size_t first = static_cast<std::size_t>(row) % cache_sets_ * kRowStoreCacheWays;
    std::size_t victim      = first;
    for (std::size_t way = first; way < first + kRowStoreCacheWays; ++way) {
        if (cache_ways_[way].row == row) {
            cache_ways_[way].last_use = ++use_clock_;
            return;
        }
        // Empty ways have last_use 0 and are filled first.
        if (cache_ways_[way].last_use < cache_ways_[victim].last_use) { victim = way; }
    }
    cache_ways_[victim] = {row, ++use_clock_};
    std::memcpy(cache_records_.data() + victim * record_bytes_, record, record_bytes_);
}

void PagedRowStore::io_loop(std::uint8_t* page) {
    std::uint32_t seen = 0;
    for (;;) {
        wake_.wait(seen, std::memory_order_acquire);
        seen = wake_.load(std::memory_order_acquire);
        if (stopping_.load(std::memory_order_acquire)) { return; }
        drain_requests(page);
    }
}

void PagedRowStore::drain_requests(std::uint8_t* page) {
    std::uint64_t word = claim_.load(std::memory_order_acquire);
    for (;;) {
        const std::uint64_t requests = word >> 32;
        const std::uint64_t request  = word & 0xffffffffU;
        if (request >= requests) { return; }
        // Success acquires the batch that published this word (see claim_).
        if (!claim_.compare_exchange_weak(word, word + 1, std::memory_order_acq_rel,
                                          std::memory_order_acquire)) {
            continue;
        }
        try {
            const std::size_t begin = page_starts_[request];
            file_.read(page, kRowStorePageBytes, page_offset(misses_[begin].page));
            for (std::size_t i = begin; i < page_starts_[request + 1]; ++i) {
                std::memcpy(pending_out_ + misses_[i].offset,
                            page + static_cast<std::size_t>(misses_[i].slot) * record_bytes_,
                            record_bytes_);
            }
        } catch (...) {
            const std::lock_guard lock(failure_mutex_);
            if (!failure_) { failure_ = std::current_exception(); }
        }
        // Release publishes the copied records to the calling thread's acquiring wait.
        if (finished_requests_.fetch_add(1, std::memory_order_acq_rel) + 1 == requests) {
            finished_requests_.notify_one();
        }
        word = claim_.load(std::memory_order_acquire);
    }
}

void PagedRowStore::read_pages(std::uint8_t* out) {
    using Clock                = std::chrono::steady_clock;
    const auto started         = measure_disk_batches_ ? Clock::now() : Clock::time_point{};
    const std::size_t requests = page_starts_.size() - 1;
    pending_out_               = out;
    finished_requests_.store(0, std::memory_order_relaxed);
    {
        const std::lock_guard lock(failure_mutex_);
        failure_ = nullptr;
    }
    claim_.store(static_cast<std::uint64_t>(requests) << 32, std::memory_order_release);
    wake_.fetch_add(1, std::memory_order_release);
    // The calling thread reads too, so requests - 1 sleepers suffice.
    if (requests - 1 >= io_threads_.size()) {
        wake_.notify_all();
    } else {
        for (std::size_t i = 0; i + 1 < requests; ++i) { wake_.notify_one(); }
    }
    drain_requests(worker_pages_.get() + io_threads_.size() * kRowStorePageBytes);
    for (std::uint32_t finished         = finished_requests_.load(std::memory_order_acquire);
         finished != requests; finished = finished_requests_.load(std::memory_order_acquire)) {
        finished_requests_.wait(finished, std::memory_order_acquire);
    }
    if (measure_disk_batches_) { disk_read_batches_.observe(Clock::now() - started); }
    pages_read_.fetch_add(requests, std::memory_order_relaxed);
    std::exception_ptr failure;
    {
        const std::lock_guard lock(failure_mutex_);
        failure = std::exchange(failure_, nullptr);
    }
    if (failure) { std::rethrow_exception(failure); }
}

void PagedRowStore::gather(std::span<const std::int64_t> rows, std::span<std::uint8_t> out,
                           RowReplay replay) {
    // A batch claim word holds the request count in 32 bits; every access is at most one request.
    if (rows.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("paged row store: a gather holds at most 2^32 - 1 rows");
    }
    if (out.size() != rows.size() * record_bytes_) {
        throw std::invalid_argument("paged row store: out must hold one record per row");
    }
    for (const std::int64_t row : rows) {
        if (row < 0 || row >= layout_.rows) {
            throw std::invalid_argument("paged row store: row " + std::to_string(row) +
                                        " lies outside the file");
        }
    }
    settle();
    accesses_.clear();
    for (const std::int64_t row : rows) { accesses_.push_back({row, resident(row)}); }

    // Every lookup address follows from the row alone, so the first pass prefetches the
    // residency words, ranks and cache sets of all accesses before any of them is resolved.
    for (const Access& access : accesses_) {
        const auto row = static_cast<std::size_t>(access.row);
        if (access.resident) {
            __builtin_prefetch(&resident_ranks_[row / 64]);
        } else {
            const std::size_t first = row % cache_sets_ * kRowStoreCacheWays;
            __builtin_prefetch(&cache_ways_[first]);
            __builtin_prefetch(&cache_ways_[first + kRowStoreCacheWays - 1]);
        }
    }
    // The second resolves each source and prefetches its record; the third copies. Hits are
    // copied without touching recency, so the replay below sees accesses in order.
    sources_.resize(accesses_.size());
    for (std::size_t i = 0; i < accesses_.size(); ++i) {
        const Access& access = accesses_[i];
        sources_[i] = access.resident ? resident_record(access.row) : cache_lookup(access.row);
        if (sources_[i] != nullptr) {
            __builtin_prefetch(sources_[i]);
            __builtin_prefetch(sources_[i] + record_bytes_ - 1);
        }
    }
    misses_.clear();
    std::uint64_t resident_hits = 0;
    std::uint64_t cache_hits    = 0;
    const auto rows_per_page    = static_cast<std::int64_t>(layout_.rows_per_page);
    for (std::size_t i = 0; i < accesses_.size(); ++i) {
        const Access& access     = accesses_[i];
        const std::size_t offset = i * record_bytes_;
        if (sources_[i] != nullptr) {
            ++(access.resident ? resident_hits : cache_hits);
            std::memcpy(out.data() + offset, sources_[i], record_bytes_);
        } else {
            misses_.push_back({access.row / rows_per_page,
                               static_cast<std::int32_t>(access.row % rows_per_page), offset});
        }
    }
    if (!misses_.empty()) {
        std::sort(misses_.begin(), misses_.end(),
                  [](const Miss& a, const Miss& b) { return a.page < b.page; });
        page_starts_.clear();
        for (std::size_t i = 0; i < misses_.size(); ++i) {
            if (i == 0 || misses_[i].page != misses_[i - 1].page) { page_starts_.push_back(i); }
        }
        page_starts_.push_back(misses_.size());
        read_pages(out.data());
    }
    disk_row_accesses_.fetch_add(misses_.size(), std::memory_order_relaxed);
    resident_row_accesses_.fetch_add(resident_hits, std::memory_order_relaxed);
    cached_row_accesses_.fetch_add(cache_hits, std::memory_order_relaxed);
    if (replay == RowReplay::Immediate) {
        for (std::size_t i = 0; i < accesses_.size(); ++i) {
            if (!accesses_[i].resident) {
                cache_touch(accesses_[i].row, out.data() + i * record_bytes_);
            }
        }
        return;
    }
    // The caller's buffer may be gone by the time the replay runs, so it replays from copies.
    replay_rows_.clear();
    replay_records_.clear();
    for (std::size_t i = 0; i < accesses_.size(); ++i) {
        if (accesses_[i].resident) { continue; }
        const auto offset = static_cast<std::ptrdiff_t>(i * record_bytes_);
        replay_rows_.push_back(accesses_[i].row);
        replay_records_.insert(replay_records_.end(), out.begin() + offset,
                               out.begin() + offset + static_cast<std::ptrdiff_t>(record_bytes_));
    }
    replay_pending_ = true;
}

void PagedRowStore::settle() {
    if (!replay_pending_) { return; }
    replay_pending_ = false;
    for (std::size_t i = 0; i < replay_rows_.size(); ++i) {
        cache_touch(replay_rows_[i], replay_records_.data() + i * record_bytes_);
    }
}

} // namespace ninfer
