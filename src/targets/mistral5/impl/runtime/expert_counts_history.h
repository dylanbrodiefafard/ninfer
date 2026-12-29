#pragma once

// The history of the server's routed-expert use (--expert-counts-history FILE): one JSON line per
// interval with the counts of that interval alone, unscaled, so that a later default placement can
// be chosen from the kinds of work that matter (tools/debug/mistral5_nano/expert_counts_history.py,
// which also reads the format). It holds nothing about any request. Host only: no CUDA, no HIP.

#include "runtime/generation/record_log.h"
#include "targets/mistral5/impl/leaf_namespace.h"
#include "targets/mistral5/impl/runtime/expert_cache_policy.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// The use of the experts outside the rounds' trunk since the start of the process. A route is one
// column that goes to an expert; a use is one call of a layer in which any column does.
struct ExpertUseTotals {
    std::span<const std::uint64_t> draft_routes;   // draft steps, [experts]
    std::span<const std::uint64_t> draft_uses;     // [experts]
    std::span<const std::uint64_t> prefill_routes; // [moe_blocks, experts]
};

/**
 * Appends one record per interval between two cuts:
 *
 *   {"type":"expert_counts","start":S,"end":E,"layers":28,"experts":512,"top_k":K,
 *    "bands":[{"lanes":[1,2],"rounds":R,"columns":C,"mean_lanes":L,"routes":T,"uses":T},...],
 *    "draft_columns":D,"draft_routes":T,"draft_uses":T,"prefill_tokens":P,"prefill_routes":T}
 *
 * S and E are Unix seconds. A band holds the decode and verification rounds of that many decoding
 * requests; one without rounds is left out. Its tables have a count per trunk expert, by layer: the
 * columns routed to it, which sum to K * C in every layer, and the rounds that used it at all. A
 * table T is the base64 text of its counts as LEB128 numbers. A prefill step may run during a cut,
 * so prefill layers may differ by that step's routes; P is that of the first layer.
 *
 * An interval without rounds writes nothing: without prefill routes it is forgotten, else it stays
 * open until a cut after the next round.
 *
 * One thread calls it. Encoding and file I/O run on a thread of their own, except in finish. No
 * call throws for the file: a record that cannot be written is dropped with a warning, one for a
 * run of failures, and the next record opens the file again. The file is opened as record_log::open
 * says, and one that begins otherwise than a history is never written.
 */
class ExpertCountsHistory {
public:
    using Clock = std::chrono::system_clock;

    ExpertCountsHistory(std::filesystem::path path, Clock::time_point start);
    ~ExpertCountsHistory() = default; // joins the writer

    ExpertCountsHistory(const ExpertCountsHistory&)            = delete;
    ExpertCountsHistory& operator=(const ExpertCountsHistory&) = delete;

    // The most decoding requests of each band; the best placement depends on their number.
    static constexpr std::array<std::int32_t, 5> kBandLanes{2, 6, 11, 16, 24};

    // Counts a joined round of `lanes` requests, in [1, kBandLanes.back()]. The ids are in range.
    void add_round(const mistral5::RoundUse& round, std::int32_t lanes);
    // Undoes the same round if settlement fails, before any interval cut.
    void remove_round(const mistral5::RoundUse& round, std::int32_t lanes) noexcept;

    // Ends the interval between two rounds. While the previous record is still being written the
    // interval goes on instead. Throws std::invalid_argument for totals of another size.
    void cut(const ExpertUseTotals& totals, Clock::time_point now);

    // Waits for the writer, then ends the last interval and writes it before returning.
    void finish(const ExpertUseTotals& totals, Clock::time_point now);

private:
    struct Band {
        std::uint64_t rounds      = 0;
        std::uint64_t columns     = 0;
        std::uint64_t lane_rounds = 0; // decoding requests, summed over the rounds
        // [moe_blocks, experts] each, empty before the first round.
        std::vector<std::uint64_t> routes;
        std::vector<std::uint64_t> uses;
    };

    [[nodiscard]] Band& band_for(std::int32_t lanes) noexcept;
    template <bool Add>
    static void adjust_round(Band& band, const mistral5::RoundUse& round,
                             std::int32_t lanes) noexcept;

    struct Interval {
        Clock::time_point start;
        Clock::time_point end;
        std::array<Band, kBandLanes.size()> bands;
        std::vector<std::uint64_t> draft_routes;
        std::vector<std::uint64_t> draft_uses;
        std::vector<std::uint64_t> prefill_routes;

        [[nodiscard]] bool has_rounds() const noexcept;
    };

    // Moves the open interval into `out` and starts the next; false when there is nothing to write.
    [[nodiscard]] bool take(const ExpertUseTotals& totals, Clock::time_point now, Interval& out);
    [[nodiscard]] static std::string encode(const Interval& interval);
    void open();
    void write(const Interval& interval) noexcept;
    void warn(const char* what) noexcept;

    std::filesystem::path path_;
    Interval current_; // its draft and prefill counts are the totals at its start
    // The writer's alone while writing_ is set.
    runtime::record_log::File file_;
    bool warned_ = false;
    std::atomic<bool> writing_{false};
    std::jthread writer_;
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
