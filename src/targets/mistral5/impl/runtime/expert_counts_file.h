#pragma once

// The server's own decode counts of the routed trunk experts (--expert-counts FILE), which the next
// start uses to place them (plans/mistral5-nano-helper.md, Section 3.1). The file holds a fixed
// header and one count per expert, nothing about any request. Host only: no CUDA, no HIP.

#include "targets/mistral5/impl/leaf_namespace.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

/**
 * The totals of one counts file. Opening reads it: a missing file gives zero counts; a file that is
 * not this model's counts file also gives zero counts and is never written, so a mistyped path does
 * not destroy another file. A symbolic link stands for its target. A file that exists but cannot be
 * read throws std::runtime_error. Used by one process at a time; not thread-safe.
 */
class ExpertCountsFile {
public:
    explicit ExpertCountsFile(std::filesystem::path path);

    // False for a foreign file.
    [[nodiscard]] bool usable() const noexcept { return usable_; }

    // Decode lookups per trunk record, layer-major [moe_blocks, experts], as read at opening.
    [[nodiscard]] std::span<const std::uint64_t> stored() const noexcept { return stored_; }

    // Replaces the file with stored() + `session`, the lookups of this process so far, so repeated
    // saves count each lookup once. A layer with more than kMaxCountedColumns columns is scaled
    // down to them, so that old use fades as new use arrives. The replacement is atomic and synced.
    // Does nothing for a foreign file. Throws std::invalid_argument for another size and
    // std::runtime_error when writing fails, with the previous file intact.
    void save(std::span<const std::uint64_t> session) const;

    static constexpr std::uint64_t kMaxCountedColumns = 1'000'000;

private:
    std::filesystem::path path_;
    std::vector<std::uint64_t> stored_;
    bool usable_ = true;
};

// The share of columns that route to each trunk record (as expert_use), from the compiled counts
// and the server's own: the compiled shares weigh as much as kCompiledColumns columns of own
// traffic in every layer, so a few requests hardly move a home and long use decides. Throws
// std::invalid_argument for sizes other than the trunk's.
inline constexpr double kCompiledColumns = 100'000.0;
[[nodiscard]] std::vector<double> blended_expert_use(std::span<const std::uint64_t> compiled,
                                                     std::span<const std::uint64_t> own);

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
