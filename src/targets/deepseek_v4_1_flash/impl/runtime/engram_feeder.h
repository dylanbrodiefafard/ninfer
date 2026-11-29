#pragma once

// The Engram row feeder (plans/deepseek-v4.1-flash.md Section 4.4): the host hash of each column's
// 48 table rows (24 per Engram layer), gathered from the external IQ4_NL tier file through the
// core row store with an optional RAM tier of its highest-ranked rows, staged in pinned host
// memory for the forward's Engram projections.

#include "targets/deepseek_v4_1_flash/impl/engram/hash.h"

#include "core/arena.h"
#include "core/paged_row_store.h"
#include "ninfer/ops/engram.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

// Bytes of one column's 24 rows of one Engram layer.
inline constexpr std::int32_t kEngramColumnBytes = ops::kEngramRowsPerColumn * ops::kEngramRowBytes;

/**
 * Owns the tier file's row store and the pinned staging of up to `max_tokens` columns.
 *
 * Construction reads the header page (docs/maintainer/deepseek-v4.1-flash-artifact.md Section 7)
 * and requires the documented format, version, codec and geometry, a body that fits the file, and
 * an `artifact_binding` equal to `binding` (LoadedModel::engram_binding), so a table built for
 * other hash constants is rejected before any row is read; violations throw std::runtime_error
 * naming the file. With ram_capacity_bytes > 0 it then loads the first
 * min(PagedRowStore::resident_slots(ram_capacity_bytes), hot rows) entries of the hot-row section
 * as the resident tier (one sequential read). The hash is borrowed and must outlive the object.
 *
 * gather() is called from one thread; it overwrites the staging, so the caller must not start a
 * gather while device work still reads the previous one.
 */
class EngramFeeder {
public:
    EngramFeeder(const std::filesystem::path& tier, const std::string& binding,
                 const EngramHash& hash, std::uint64_t ram_capacity_bytes, std::int32_t max_tokens);

    EngramFeeder(const EngramFeeder&)            = delete;
    EngramFeeder& operator=(const EngramFeeder&) = delete;

    /**
     * Hashes positions |history| .. |history| + T - 1 of the sequence history ++ tokens
     * (EngramHash::rows) and gathers their rows in one store gather into the pinned staging:
     * Engram layer e's rows of column t at byte (e T + t) * kEngramColumnBytes, the 24 rows in
     * column order (per layer, the U8 [3456, T] layout engram_activation reads).
     * 1 <= T <= max_tokens. Propagates the hash's std::invalid_argument and the store's I/O
     * failures.
     */
    void gather(std::span<const std::int32_t> history, std::span<const std::int32_t> tokens);

    // The staged rows of the last gather: [2][T][3456] bytes, pinned host memory.
    [[nodiscard]] std::span<const std::uint8_t> staging() const noexcept {
        return {static_cast<const std::uint8_t*>(staging_.data()), staged_bytes_};
    }

    [[nodiscard]] const PagedRowStore& store() const noexcept { return *store_; }

    // Rows the resident tier holds (0 without one).
    [[nodiscard]] std::int64_t resident_rows() const noexcept { return resident_rows_; }

private:
    const EngramHash& hash_;
    std::int32_t max_tokens_;
    std::unique_ptr<PagedRowStore> store_;
    std::int64_t resident_rows_ = 0;
    PinnedHostBuffer staging_;
    std::size_t staged_bytes_ = 0;
    std::vector<std::int64_t> rows_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
