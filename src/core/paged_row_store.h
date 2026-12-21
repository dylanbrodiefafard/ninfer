#pragma once

// A read-only paged file of fixed-size records on SSD: whole-page O_DIRECT reads on an I/O thread
// pool, a set-associative row cache, and an optional RAM-resident tier. The store moves record
// bytes only; record codecs, row addressing and tier policy belong to its users.

#include "core/stall_histogram.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

namespace ninfer {

// The direct-I/O unit: every page read is one aligned page of this size.
inline constexpr std::int32_t kRowStorePageBytes = 4096;
// Ways per row-cache set.
inline constexpr std::size_t kRowStoreCacheWays = 8;
// Threads of a resident scan and of a page sample (see PagedRowStore::sample_pages).
inline constexpr std::size_t kRowStoreScanWorkers = 8;

/**
 * Where the records lie in the file: `body_offset_bytes` of header, then whole pages of
 * kRowStorePageBytes, page p holding rows [p * rows_per_page, (p + 1) * rows_per_page) packed
 * from its first byte; the rest of each page is padding, so no record crosses a page. The body
 * holds ceil(rows / rows_per_page) pages; the file may continue past it.
 */
struct PagedRowLayout {
    std::int64_t rows              = 0;
    std::int32_t record_bytes      = 0;
    std::int32_t rows_per_page     = 0;
    std::int64_t body_offset_bytes = 0; // a positive multiple of kRowStorePageBytes

    [[nodiscard]] std::int64_t body_pages() const noexcept {
        return rows == 0 ? 0 : (rows - 1) / rows_per_page + 1;
    }
};

// A read-only O_DIRECT file descriptor and the file's size. Reads go to 4 KiB-aligned buffers at
// 4 KiB-aligned offsets in whole pages.
class PagedRowFile {
public:
    // Throws std::runtime_error naming the path when the file cannot be opened or sized.
    explicit PagedRowFile(const std::filesystem::path& path);
    ~PagedRowFile();
    PagedRowFile(PagedRowFile&& other) noexcept;
    PagedRowFile& operator=(PagedRowFile&& other) noexcept;
    PagedRowFile(const PagedRowFile&)            = delete;
    PagedRowFile& operator=(const PagedRowFile&) = delete;

    [[nodiscard]] std::int64_t bytes() const noexcept { return bytes_; }

    [[nodiscard]] const std::string& name() const noexcept { return name_; }

    // The first page, which holds a user's header. Throws std::runtime_error on a short file or
    // an I/O failure.
    [[nodiscard]] std::array<std::uint8_t, kRowStorePageBytes> read_first_page() const;

    // Reads exactly `bytes` (a multiple of 4 KiB) at `offset` (4 KiB-aligned) into `buffer`
    // (4 KiB-aligned), retrying short reads. Throws std::runtime_error on an I/O failure or end of
    // file. Safe to call from several threads at once.
    void read(std::uint8_t* buffer, std::size_t bytes, std::int64_t offset) const;

    // As read(), but stops at end of file and returns the bytes read (fewer than `bytes` only at
    // end of file).
    [[nodiscard]] std::size_t read_to_end(std::uint8_t* buffer, std::size_t bytes,
                                          std::int64_t offset) const;

private:
    [[nodiscard]] std::size_t read_bytes(std::uint8_t* buffer, std::size_t bytes,
                                         std::int64_t offset, bool end_of_file_allowed) const;

    int fd_             = -1;
    std::int64_t bytes_ = 0;
    std::string name_;
};

// How a gather applies its accesses to the row cache's recency.
enum class RowReplay : std::uint8_t {
    // Before gather() returns.
    Immediate,
    // At the next settle() or store call, from store-owned copies of the records: for a gather on
    // the critical path, whose caller settles once the device work that consumes the rows is
    // enqueued.
    Deferred,
};

// The records of one run of whole body pages, as a resident scan or a page sample reads them.
class RowPages {
public:
    RowPages(const std::uint8_t* pages, std::int64_t first_row, std::int64_t rows,
             const PagedRowLayout& layout) noexcept
        : pages_(pages), first_row_(first_row), rows_(rows), layout_(&layout) {}

    // The first row of the run and the number of rows it holds (the last page may be partial).
    [[nodiscard]] std::int64_t first_row() const noexcept { return first_row_; }

    [[nodiscard]] std::int64_t rows() const noexcept { return rows_; }

    // The record of row first_row() + index, for index in [0, rows()).
    [[nodiscard]] const std::uint8_t* record(std::int64_t index) const noexcept {
        return pages_ +
               static_cast<std::size_t>(index / layout_->rows_per_page) *
                   static_cast<std::size_t>(kRowStorePageBytes) +
               static_cast<std::size_t>(index % layout_->rows_per_page) *
                   static_cast<std::size_t>(layout_->record_bytes);
    }

private:
    const std::uint8_t* pages_;
    std::int64_t first_row_;
    std::int64_t rows_;
    const PagedRowLayout* layout_;
};

// A class a resident scan's classifier assigns to a row it does not admit.
inline constexpr std::uint8_t kRowNotAdmitted = 0xff;

/**
 * A resident tier selected by one sequential scan of the body. Each class c in
 * [0, quotas.size()) admits, in row order, the rows the classifier assigns to it until
 * quotas[c] rows are admitted. classify(pages, classes) writes each row's class (or
 * kRowNotAdmitted) to classes[i] for row pages.first_row() + i; it runs on several scan workers
 * at once and must be safe to call concurrently. The tier is therefore a deterministic function
 * of the file, the classifier and the quotas.
 */
struct ResidentScan {
    std::span<const std::int64_t> quotas; // at most kRowNotAdmitted classes
    std::function<void(const RowPages& pages, std::span<std::uint8_t> classes)> classify;
};

/**
 * Rows ranked outside the body, best first, in whole pages from offset_bytes (4 KiB-aligned) on:
 * page q holds entries [q n, q n + n), n = entries_per_page; entry j of a page has its row id as a
 * little-endian uint32 at page byte 4 j and its verbatim record at page byte
 * record_offset_bytes + j * record_bytes (the layout of the DeepSeek Engram tier file's hot-row
 * section, docs/maintainer/deepseek-v4.1-flash-artifact.md Section 7). The ids of a full page end
 * at or before record_offset_bytes and its records within the page; the last page may be partial.
 */
struct RankedRows {
    std::int64_t offset_bytes        = 0;
    std::int64_t entries             = 0;
    std::int32_t entries_per_page    = 0;
    std::int32_t record_offset_bytes = 0;
};

/**
 * gather() writes the records of a list of rows, taking each from, in order: the optional
 * resident tier (an immutable RAM copy of a subset of rows, load_resident() or
 * load_resident_ranked()); a bounded 8-way
 * set-associative LRU row cache (set = row mod sets) of rows present when the gather starts; and
 * otherwise the file, reading every distinct page that holds an absent row once, as a whole
 * page with O_DIRECT, on the calling thread and a fixed pool of I/O threads. Recency is then
 * replayed over the non-resident accesses in list order, immediately or deferred (RowReplay), so
 * the cache seen by the next lookup always equals a sequential LRU over the non-resident accesses
 * of every successful gather in order. Resident rows never enter the cache.
 *
 * The object is used from one thread at a time; successive users must be ordered by
 * happens-before. Construction validates the layout against the file and throws
 * std::runtime_error on a mismatch or I/O failure and std::invalid_argument on invalid options.
 */
class PagedRowStore {
public:
    struct Options {
        PagedRowLayout layout;
        std::size_t cache_rows    = std::size_t{1} << 20; // rounded down to whole 8-row sets
        std::int32_t io_threads   = 48;                   // besides the calling thread
        bool measure_disk_batches = false;
    };

    PagedRowStore(PagedRowFile file, const Options& options);
    ~PagedRowStore();

    PagedRowStore(const PagedRowStore&)            = delete;
    PagedRowStore& operator=(const PagedRowStore&) = delete;
    PagedRowStore(PagedRowStore&&)                 = delete;
    PagedRowStore& operator=(PagedRowStore&&)      = delete;

    [[nodiscard]] const PagedRowLayout& layout() const noexcept { return layout_; }

    [[nodiscard]] std::int64_t rows() const noexcept { return layout_.rows; }

    // Statistics counters. A gather adds to each once, with relaxed atomics, so any thread may read
    // them while a gather runs on another; a read sees whole gathers' contributions only per
    // counter, not as a consistent set across counters.
    //
    // Pages read from the file by gather() since construction (one per issued page read), counted
    // when a gather's reads finish, whether or not they succeeded.
    [[nodiscard]] std::uint64_t pages_read() const noexcept {
        return pages_read_.load(std::memory_order_relaxed);
    }

    // Row accesses of every successful gather since construction, and those the resident tier
    // and the row cache served (the rest came from page reads).
    [[nodiscard]] std::uint64_t row_accesses() const noexcept {
        return resident_row_accesses() + cached_row_accesses() + disk_row_accesses();
    }

    [[nodiscard]] std::uint64_t resident_row_accesses() const noexcept {
        return resident_row_accesses_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t cached_row_accesses() const noexcept {
        return cached_row_accesses_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t disk_row_accesses() const noexcept {
        return disk_row_accesses_.load(std::memory_order_relaxed);
    }

    // One elapsed sample per nonempty parallel page-read batch, excluding startup scans.
    [[nodiscard]] StallHistogramSnapshot disk_read_batches() const noexcept {
        return disk_read_batches_.snapshot();
    }

    // Bytes a resident tier needs besides its records: a residency bit per row and a 32-bit slot
    // rank per 64-row word.
    [[nodiscard]] std::uint64_t resident_index_bytes() const noexcept;

    // The capacity that makes every row resident: rows * record_bytes + resident_index_bytes().
    [[nodiscard]] std::uint64_t resident_capacity_limit() const noexcept;

    /**
     * The records a resident tier of capacity_bytes (records plus index) holds:
     * (capacity_bytes - resident_index_bytes()) / record_bytes. Throws std::invalid_argument when
     * capacity_bytes holds no record or exceeds resident_capacity_limit() (no silent clamp to the
     * whole file), or when the file has 2^32 or more rows (the index ranks are 32-bit).
     */
    [[nodiscard]] std::int64_t resident_slots(std::uint64_t capacity_bytes) const;

    /**
     * Reads body pages 0, stride_pages, 2 * stride_pages, ... on kRowStoreScanWorkers threads and
     * calls visit(worker, page) for each page read, worker in [0, kRowStoreScanWorkers), so a
     * caller can keep one accumulator per worker without locking. A stop request ends the call
     * early. Rethrows the first failure (an I/O error or one visit threw). Callable before or
     * between gathers.
     */
    void sample_pages(std::int64_t stride_pages, const std::stop_token& stop,
                      const std::function<void(std::size_t worker, const RowPages& page)>& visit);

    /**
     * Loads the tier `scan` selects into an anonymous, unlocked RAM region of sum(quotas) records,
     * once, before or between gathers, and returns the rows admitted per class (at most each
     * quota). Throws std::invalid_argument when a quota is negative, there are no or more than
     * kRowNotAdmitted classes, the quotas do not sum to [1, rows()], scan.classify is empty, or
     * the file has 2^32 rows or more; std::logic_error when a tier is already loaded or the
     * classifier returns a class outside the quotas; and std::runtime_error on an I/O failure or
     * a failed mapping (no tier is then loaded). The host memory budget is the caller's to check.
     *
     * A stop request (another thread may make it while the call runs) ends the call early with
     * std::nullopt: no tier is loaded and its memory is released.
     */
    [[nodiscard]] std::optional<std::vector<std::int64_t>>
    load_resident(const ResidentScan& scan, const std::stop_token& stop = {});

    /**
     * Loads the first `count` entries of `ranked` as the resident tier, once, before or between
     * gathers: one sequential read of the ceil(count / entries_per_page) pages that hold them
     * into an anonymous, unlocked RAM region of count records, which are then placed in row
     * order. Returns false when a stop request ended the call (no tier is loaded and its memory
     * is released), true otherwise. Throws std::invalid_argument when count is outside
     * [1, min(ranked.entries, rows())], the offset is not 4 KiB-aligned or lies inside the body,
     * the page geometry does not fit a page (ids past record_offset_bytes or records past the
     * page end), or the file has 2^32 rows or more; std::logic_error when a tier is already
     * loaded; and std::runtime_error when the pages extend past the file, an entry names a row
     * outside the file or a row twice, on an I/O failure or a failed mapping (no tier is then
     * loaded).
     */
    [[nodiscard]] bool load_resident_ranked(const RankedRows& ranked, std::int64_t count,
                                            const std::stop_token& stop = {});

    [[nodiscard]] bool resident_tier_loaded() const noexcept { return !resident_bits_.empty(); }

    // Whether the resident tier holds `row` (in [0, rows())).
    [[nodiscard]] bool resident(std::int64_t row) const noexcept;

    /**
     * Writes the record of rows[i] to out at i * record_bytes (out.size() == rows.size() *
     * record_bytes) for rows in [0, rows()). out is not referenced after the call returns.
     * Throws std::runtime_error on an I/O failure (out is then unspecified, no recency replay is
     * queued, and the store remains usable) and std::invalid_argument on a size mismatch, a row
     * outside the file or more than 2^32 - 1 rows.
     */
    void gather(std::span<const std::int64_t> rows, std::span<std::uint8_t> out, RowReplay replay);

    // Applies a deferred gather's recency replay, if one is pending. Every gather and
    // load_resident() does so first.
    void settle();

private:
    struct AlignedFree {
        void operator()(std::uint8_t* pointer) const noexcept;
    };

    using AlignedBuffer = std::unique_ptr<std::uint8_t, AlignedFree>;

    // An anonymous private mapping whose usable bytes start on a 2 MiB boundary.
    class AnonymousRegion {
    public:
        AnonymousRegion() = default;
        explicit AnonymousRegion(std::size_t bytes); // throws std::runtime_error
        ~AnonymousRegion();
        AnonymousRegion(AnonymousRegion&& other) noexcept;
        AnonymousRegion& operator=(AnonymousRegion&& other) noexcept;
        AnonymousRegion(const AnonymousRegion&)            = delete;
        AnonymousRegion& operator=(const AnonymousRegion&) = delete;

        [[nodiscard]] std::uint8_t* data() const noexcept { return data_; }

    private:
        void* mapping_      = nullptr;
        std::size_t mapped_ = 0;
        std::uint8_t* data_ = nullptr;
    };

    // One row access of a gather: the row, and whether the resident tier serves it. Its record
    // goes to the access's index times record_bytes in the output.
    struct Access {
        std::int64_t row;
        bool resident;
    };

    // One row to fetch: its page, its slot within that page, and its output byte offset.
    struct Miss {
        std::int64_t page;
        std::int32_t slot;
        std::size_t offset;
    };

    struct CacheWay {
        std::int64_t row       = -1;
        std::uint64_t last_use = 0;
    };

    [[nodiscard]] static AlignedBuffer aligned_buffer(std::size_t bytes);

    [[nodiscard]] std::int64_t page_offset(std::int64_t body_page) const noexcept {
        return layout_.body_offset_bytes + body_page * kRowStorePageBytes;
    }

    [[nodiscard]] const std::uint8_t* resident_record(std::int64_t row) const noexcept;
    // The cached record of `row`, or nullptr.
    [[nodiscard]] const std::uint8_t* cache_lookup(std::int64_t row) const;
    void cache_touch(std::int64_t row, const std::uint8_t* record);
    void io_loop(std::uint8_t* page);
    // Claims and reads requests of the published batch until none is left (any pool thread).
    void drain_requests(std::uint8_t* page);
    void read_pages(std::uint8_t* out);
    void stop_workers() noexcept;

    PagedRowFile file_;
    PagedRowLayout layout_;
    std::size_t record_bytes_ = 0;
    std::atomic<std::uint64_t> pages_read_{0};
    std::atomic<std::uint64_t> disk_row_accesses_{0};
    std::atomic<std::uint64_t> resident_row_accesses_{0};
    std::atomic<std::uint64_t> cached_row_accesses_{0};
    const bool measure_disk_batches_;
    StallHistogram disk_read_batches_;

    std::size_t cache_sets_ = 0;
    std::vector<CacheWay> cache_ways_;
    std::vector<std::uint8_t> cache_records_;
    std::uint64_t use_clock_ = 0;

    // Resident tier: a bit per row, the slot rank of each 64-row word's first row, and the packed
    // verbatim records in row order. Immutable after load_resident().
    std::vector<std::uint64_t> resident_bits_;
    std::vector<std::uint32_t> resident_ranks_;
    AnonymousRegion resident_records_;

    // Per-gather scratch reused across calls. Misses are sorted by page; request i covers
    // misses_[page_starts_[i], page_starts_[i + 1]).
    std::vector<Access> accesses_;
    // Each access's resident or cached record, or nullptr for a miss.
    std::vector<const std::uint8_t*> sources_;
    std::vector<Miss> misses_;
    std::vector<std::size_t> page_starts_;

    // A deferred gather's non-resident rows in access order and copies of their records.
    std::vector<std::int64_t> replay_rows_;
    std::vector<std::uint8_t> replay_records_;
    bool replay_pending_ = false;

    // One direct-I/O page buffer per I/O thread plus one for the calling thread, allocated before
    // the threads start.
    AlignedBuffer worker_pages_;

    // Batch handoff. The calling thread writes pending_out_, misses_ and page_starts_, resets
    // finished_requests_, and then publishes claim_ = requests << 32 | 0 with release order; a
    // thread owns request i once its compare-exchange advances claim_ from (requests, i). The
    // successful exchange reads a value in the release sequence of the publication that wrote the
    // word, so it acquires that batch's state, and the request count it compares completions with
    // comes from the same word. A thread that read the word of an earlier batch therefore either
    // fails the exchange or, when a later batch's word is identical, legitimately owns that
    // request of the later batch, which it reads only after the exchange. wake_ counts
    // publications for the sleeping threads. The failure slot is the only state behind a mutex.
    std::atomic<std::uint64_t> claim_{0};
    std::atomic<std::uint32_t> wake_{0};
    std::atomic<std::uint32_t> finished_requests_{0};
    std::atomic<bool> stopping_{false};
    std::uint8_t* pending_out_ = nullptr;
    std::mutex failure_mutex_;
    std::exception_ptr failure_;
    std::vector<std::thread> io_threads_;
};

} // namespace ninfer
