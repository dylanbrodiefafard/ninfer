#pragma once

// Qwen4-family n-gram (PLE) table on SSD: exact row addressing, the int8_row record layout and
// its scale-ranked RAM-resident tier over the core paged row store.

#include "core/paged_row_store.h"
#include "targets/qwen4/impl/config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stop_token>
#include <vector>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

inline constexpr std::int32_t kNgramEosToken    = Geometry::ngram_eos_token;
inline constexpr std::int32_t kNgramHeads       = kPle.rows_per_token; // bigram heads, then trigram
inline constexpr std::int32_t kNgramRowWidth    = kPle.row_width;
inline constexpr std::int32_t kNgramRecordBytes = 2 + kNgramRowWidth; // FP16 scale, int8 codes
inline constexpr std::int32_t kNgramRowsPerPage = kRowStorePageBytes / kNgramRecordBytes;
inline constexpr std::int32_t kNgramTokenBytes  = kNgramHeads * kNgramRecordBytes;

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

// The resident tier NgramTable::load_resident() selected.
struct NgramResidency {
    std::int64_t bigram_rows  = 0;
    std::int64_t trigram_rows = 0;
    // Admission thresholds on the FP16 scale's magnitude bits (sign cleared); 0x8000 admits no row.
    std::uint32_t bigram_threshold  = 0;
    std::uint32_t trigram_threshold = 0;
};

/**
 * The page-aligned int8 n-gram table of the leaf's table builder, over the core paged row store:
 * a 4 KiB JSON header (format "int8_row", rows, dim = kNgramRowWidth, row_bytes =
 * kNgramRecordBytes, rows_per_page = kNgramRowsPerPage, page_bytes 4096, body_offset 4096, and the
 * hash constants), then exactly the pages of kNgramRowsPerPage records the rows need (160 int8
 * codes, 162-byte records and 25 per page for Flash-Next; 128, 130 and 31 for Qwen4). The table
 * owns the record codec (an FP16 row scale, then kNgramRowWidth int8 codes), the row hash and the
 * scale-ranked resident tier policy; the store owns the reads, the row cache and the tier's
 * storage.
 *
 * gather() hashes each token's 16 row ids in token then head order and gathers their records from
 * the store, so the store's recency replay runs in that logical access order. The object is used
 * from one thread at a time; successive users must be ordered by happens-before (the feeder's
 * joins). Construction validates the header against the file size and throws std::runtime_error
 * on any mismatch, malformed header or I/O failure, and std::invalid_argument on invalid options.
 */
class NgramTable {
public:
    struct Options {
        std::filesystem::path path;
        std::size_t cache_rows  = std::size_t{1} << 20; // rounded down to whole 8-row sets
        std::int32_t io_threads = 48;                   // besides the calling thread
    };

    explicit NgramTable(const Options& options);

    [[nodiscard]] const NgramHashConstants& constants() const noexcept { return constants_; }

    [[nodiscard]] std::int64_t rows() const noexcept { return store_.rows(); }

    // The row store, for its statistics counters, residency and capacity queries.
    [[nodiscard]] const PagedRowStore& store() const noexcept { return store_; }

    /**
     * Copies a scale-ranked subset of rows into the store's resident tier of at most
     * capacity_bytes (records plus index, PagedRowStore::resident_slots()), once, before or
     * between gathers.
     *
     * Selection is a deterministic function of the file and the capacity. Of the S slots, the
     * bigram rows [0, head_offsets[8]) (the header's heads are ascending and contiguous) get
     * min(bigram rows, floor(0.3 S)), the trigram rows the rest up to their count, and any
     * remainder returns to the bigrams. Each class's threshold is the largest FP16 scale magnitude
     * whose share of that class's rows in a sample (one page in 512 of the body) reaches the class
     * quota's share; a sequential scan then admits, in row order, every row at or above its class
     * threshold while the class quota lasts. The tier holds verbatim records.
     *
     * Throws std::logic_error when a tier is already loaded, std::invalid_argument for a capacity
     * PagedRowStore::resident_slots() rejects, and std::runtime_error on an I/O failure or a
     * failed mapping (no tier is then loaded). The host memory budget is the caller's to check.
     *
     * A stop request (another thread may make it while the call runs) ends the call early with
     * std::nullopt: no tier is loaded and its memory is released. Otherwise the result is set.
     */
    [[nodiscard]] std::optional<NgramResidency> load_resident(std::uint64_t capacity_bytes,
                                                              const std::stop_token& stop = {});

    /**
     * Writes the 16 records of each token, in token then head order, to out
     * ([T][16][kNgramRecordBytes] bytes, out.size() == T * kNgramTokenBytes) and advances history
     * past the tokens. out is not referenced after the call returns. Throws std::runtime_error on
     * an I/O failure (history and out are then unspecified, no recency replay is queued, and the
     * table remains usable) and std::invalid_argument on a size mismatch or more than 2^28 - 1
     * tokens.
     */
    void gather(std::span<const std::int32_t> tokens, NgramHistory& history,
                std::span<std::uint8_t> out, RowReplay replay);

    /**
     * The lane-batched form of one decode round: token t follows the history *histories[t] and
     * advances it, so tokens naming the same history must appear in sequence order. Records,
     * caching, page reads and failures are as for the single-history form over the same tokens.
     * histories.size() must equal tokens.size() with no null entry (std::invalid_argument).
     */
    void gather(std::span<const std::int32_t> tokens, std::span<NgramHistory* const> histories,
                std::span<std::uint8_t> out, RowReplay replay);

    // Applies a deferred gather's recency replay, if one is pending (PagedRowStore::settle()).
    void settle() { store_.settle(); }

private:
    // The opened file and what its validated header page states.
    struct OpenedFile {
        PagedRowFile file;
        PagedRowLayout layout;
        NgramHashConstants constants;
    };

    // Opens the file and parses and validates its header page against the file size.
    [[nodiscard]] static OpenedFile open(const std::filesystem::path& path);
    NgramTable(OpenedFile opened, const Options& options);

    // Throws std::invalid_argument unless out_bytes is kNgramTokenBytes per token and the gather's
    // 16 rows per token fit one store gather.
    static void check_gather_size(std::size_t tokens, std::size_t out_bytes);
    // Appends one token's 16 row ids, in head order, to row_ids_.
    void add_rows(const std::array<std::int64_t, kNgramHeads>& rows);

    NgramHashConstants constants_;
    PagedRowStore store_;
    // Per-gather row ids, reused across calls.
    std::vector<std::int64_t> row_ids_;
};

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
