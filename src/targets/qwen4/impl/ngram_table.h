#pragma once

// Qwen4-family n-gram (PLE) table on SSD: exact row addressing, an optional RAM-resident
// tier, and direct-I/O row reads.

#include "targets/qwen4/impl/config.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stop_token>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

inline constexpr std::int32_t kNgramEosToken    = Geometry::ngram_eos_token;
inline constexpr std::int32_t kNgramHeads       = kPle.rows_per_token; // bigram heads, then trigram
inline constexpr std::int32_t kNgramRowWidth    = kPle.row_width;
inline constexpr std::int32_t kNgramRecordBytes = 2 + kNgramRowWidth; // FP16 scale, int8 codes
inline constexpr std::int32_t kNgramPageBytes   = 4096;
inline constexpr std::int32_t kNgramRowsPerPage = kNgramPageBytes / kNgramRecordBytes;
inline constexpr std::int32_t kNgramTokenBytes  = kNgramHeads * kNgramRecordBytes;
inline constexpr std::size_t kNgramCacheWays    = 8;

// Hash constants copied exactly from the checkpoint's int64 tensors.
struct NgramHashConstants {
    std::array<std::uint64_t, 3> multipliers{};
    std::array<std::int64_t, kNgramHeads> head_offsets{};
    std::array<std::int64_t, kNgramHeads> head_sizes{};
};

// Raw-token history of one request: the two previous tokens, oldest first. A new request starts
// from two missing predecessors, which read as EOS.
struct NgramHistory {
    std::array<std::int32_t, 2> tokens{kNgramEosToken, kNgramEosToken};
};

/**
 * Table rows of `token` after `history`, in head order, and the history advanced past it.
 *
 * With p1 the previous and p2 the one before: t1 = EOS if p1 is EOS, else p1; t2 = EOS if p1 or p2
 * is EOS, else p2 (an EOS predecessor resets everything at or before it). bigram = t0*m0 ^ t1*m1
 * and trigram = bigram ^ t2*m2 in wrapping unsigned 64-bit arithmetic; head h takes the
 * nonnegative remainder of its hash (bigram for h < 8) by head_sizes[h] plus head_offsets[h].
 * Token ids are nonnegative. Exact integer arithmetic; no failure modes.
 */
[[nodiscard]] std::array<std::int64_t, kNgramHeads>
ngram_row_ids(std::int32_t token, NgramHistory& history, const NgramHashConstants& constants);

// How a gather applies its accesses to the row cache's recency.
enum class NgramReplay : std::uint8_t {
    // Before gather() returns.
    Immediate,
    // At the next settle() or table call, from table-owned copies of the records: for a gather on
    // the critical path, whose caller settles once the device work that consumes the rows is
    // enqueued.
    Deferred,
};

// The resident tier NgramTable::load_resident() selected.
struct NgramResidency {
    std::int64_t bigram_rows  = 0;
    std::int64_t trigram_rows = 0;
    // Admission thresholds on the FP16 scale's magnitude bits (sign cleared); 0x8000 admits no row.
    std::uint32_t bigram_threshold  = 0;
    std::uint32_t trigram_threshold = 0;
};

/**
 * The page-aligned int8 n-gram table produced by the study converter: a 4 KiB JSON header (format
 * "int8_row", rows, dim 160, row_bytes 162, rows_per_page 25, page_bytes 4096, body_offset 4096,
 * and the hash constants), then pages of 25 records that never cross a page.
 *
 * gather() takes each token's 16 records from, in order: the optional resident tier (an immutable
 * RAM copy of a scale-ranked subset of rows, load_resident()); a bounded 8-way set-associative LRU
 * row cache (set = row mod sets) of rows present when the gather starts; and otherwise the file,
 * reading every distinct page that holds an absent row once, as a whole 4 KiB page with O_DIRECT,
 * on the calling thread and a fixed pool of I/O threads. Recency is then replayed over the
 * non-resident accesses in logical access order (token, then head), immediately or deferred
 * (NgramReplay), so the cache seen by the next lookup always equals a sequential LRU over the
 * non-resident accesses of every successful gather in order. Resident rows never enter the cache.
 *
 * The object is used from one thread at a time; successive users must be ordered by
 * happens-before (the feeder's joins). Construction validates the header against the file size
 * and throws std::runtime_error on any mismatch, malformed header or I/O failure, and
 * std::invalid_argument on invalid options.
 */
class NgramTable {
public:
    struct Options {
        std::filesystem::path path;
        std::size_t cache_rows  = std::size_t{1} << 20; // rounded down to whole 8-row sets
        std::int32_t io_threads = 48;                   // besides the calling thread
    };

    explicit NgramTable(const Options& options);
    ~NgramTable();

    NgramTable(const NgramTable&)            = delete;
    NgramTable& operator=(const NgramTable&) = delete;
    NgramTable(NgramTable&&)                 = delete;
    NgramTable& operator=(NgramTable&&)      = delete;

    [[nodiscard]] const NgramHashConstants& constants() const noexcept { return constants_; }

    [[nodiscard]] std::int64_t rows() const noexcept { return rows_; }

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
        return row_accesses_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t resident_row_accesses() const noexcept {
        return resident_row_accesses_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t cached_row_accesses() const noexcept {
        return cached_row_accesses_.load(std::memory_order_relaxed);
    }

    /**
     * Bytes a resident tier needs besides its records: a residency bit per row and a 32-bit slot
     * rank per 64-row word. A capacity holds (capacity - this) / 162 records.
     */
    [[nodiscard]] std::uint64_t resident_index_bytes() const noexcept;

    // The capacity that makes every row resident: rows * 162 + resident_index_bytes().
    [[nodiscard]] std::uint64_t resident_capacity_limit() const noexcept;

    /**
     * Copies a scale-ranked subset of rows into an anonymous, unlocked RAM region of at most
     * capacity_bytes (records plus index), once, before or between gathers.
     *
     * Selection is a deterministic function of the file and the capacity. Of S = (capacity -
     * index) / 162 slots, the bigram rows [0, head_offsets[8]) (the header's heads are ascending
     * and contiguous) get min(bigram rows,
     * floor(0.3 S)), the trigram rows the rest up to their count, and any remainder returns to
     * the bigrams. Each class's threshold is the largest FP16 scale magnitude whose share of that
     * class's rows in a sample (one page in 512 of the body) reaches the class quota's share; a
     * sequential scan then admits, in row order, every row at or above its class threshold while
     * the class quota lasts. The tier holds verbatim records.
     *
     * Throws std::invalid_argument when capacity_bytes holds no record or exceeds
     * resident_capacity_limit() (no silent clamp to the whole table), std::logic_error when a tier
     * is already loaded, and std::runtime_error on an I/O failure or a failed mapping (no tier is
     * then loaded). The host memory budget is the caller's to check.
     *
     * A stop request (another thread may make it while the call runs) ends the call early with
     * std::nullopt: no tier is loaded and its memory is released. Otherwise the result is set.
     */
    [[nodiscard]] std::optional<NgramResidency> load_resident(std::uint64_t capacity_bytes,
                                                              const std::stop_token& stop = {});

    // Whether the resident tier holds `row` (in [0, rows())).
    [[nodiscard]] bool resident(std::int64_t row) const noexcept;

    /**
     * Writes the 16 records of each token, in token then head order, to out ([T][16][162] bytes,
     * out.size() == T * 2592) and advances history past the tokens. out is not referenced after
     * the call returns. Throws std::runtime_error on an I/O failure (history and out are then
     * unspecified, no recency replay is queued, and the table remains usable) and
     * std::invalid_argument on a size mismatch.
     */
    void gather(std::span<const std::int32_t> tokens, NgramHistory& history,
                std::span<std::uint8_t> out, NgramReplay replay);

    /**
     * The lane-batched form of one decode round: token t follows the history *histories[t] and
     * advances it, so tokens naming the same history must appear in sequence order. Records,
     * caching, page reads and failures are as for the single-history form over the same tokens.
     * histories.size() must equal tokens.size() with no null entry (std::invalid_argument).
     */
    void gather(std::span<const std::int32_t> tokens, std::span<NgramHistory* const> histories,
                std::span<std::uint8_t> out, NgramReplay replay);

    // Applies a deferred gather's recency replay, if one is pending. Every gather and
    // load_resident() does so first.
    void settle();

private:
    class FileDescriptor {
    public:
        explicit FileDescriptor(const std::filesystem::path& path); // O_RDONLY | O_DIRECT
        ~FileDescriptor();
        FileDescriptor(const FileDescriptor&)            = delete;
        FileDescriptor& operator=(const FileDescriptor&) = delete;
        FileDescriptor(FileDescriptor&&)                 = delete;
        FileDescriptor& operator=(FileDescriptor&&)      = delete;

        [[nodiscard]] int get() const noexcept { return fd_; }

    private:
        int fd_;
    };

    struct AlignedFree {
        void operator()(std::uint8_t* pointer) const noexcept;
    };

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

    // One table row access of a gather: the row, its record's byte offset in the output, and
    // whether the resident tier serves it.
    struct Access {
        std::int64_t row;
        std::size_t offset;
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

    // Fetches the records of the rows in accesses_ (built by a gather) into out, then replays
    // or queues their recency.
    void fetch(std::span<std::uint8_t> out, NgramReplay replay);
    // Throws std::invalid_argument unless out_bytes is 2592 per token and the gather's page
    // requests fit a 32-bit batch count.
    static void check_gather_size(std::size_t tokens, std::size_t out_bytes);
    // Appends token t's 16 row accesses to accesses_.
    void add_accesses(std::size_t t, const std::array<std::int64_t, kNgramHeads>& rows);
    [[nodiscard]] const std::uint8_t* resident_record(std::int64_t row) const noexcept;
    // The cached record of `row`, or nullptr.
    [[nodiscard]] const std::uint8_t* cache_lookup(std::int64_t row) const;
    void cache_touch(std::int64_t row, const std::uint8_t* record);
    void io_loop(std::uint8_t* page);
    // Claims and reads requests of the published batch until none is left (any pool thread).
    void drain_requests(std::uint8_t* page);
    void read_pages(std::uint8_t* out);
    void stop_workers() noexcept;

    FileDescriptor file_;
    std::int64_t rows_ = 0;
    NgramHashConstants constants_;
    std::atomic<std::uint64_t> pages_read_{0};
    std::atomic<std::uint64_t> row_accesses_{0};
    std::atomic<std::uint64_t> resident_row_accesses_{0};
    std::atomic<std::uint64_t> cached_row_accesses_{0};

    std::size_t cache_sets_ = 0;
    std::vector<CacheWay> cache_ways_;
    std::vector<std::uint8_t> cache_records_;
    std::uint64_t use_clock_ = 0;

    // Resident tier: a bit per row, the slot rank of each 64-row word's first row, and the packed
    // verbatim records. Immutable after load_resident().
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

    // One 4 KiB direct-I/O page buffer per I/O thread plus one for the calling thread, allocated
    // before the threads start.
    std::unique_ptr<std::uint8_t, AlignedFree> worker_pages_;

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

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
