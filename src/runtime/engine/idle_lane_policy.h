#pragma once

#include "ninfer/types.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

namespace ninfer::runtime {

// Whether evicting idle lanes still frees KV the expert cache needs, in whole extents of the flex
// region: expiry applies only while the extents the cache can hold now (lendable_extents) are
// fewer than its flex demand plus the headroom. With headroom 0 eviction stops as soon as the
// demand is covered.
[[nodiscard]] constexpr bool idle_eviction_needed(std::int64_t lendable_extents,
                                                  std::int64_t demand_extents,
                                                  std::int64_t headroom_extents) noexcept {
    return lendable_extents < demand_extents + headroom_extents;
}

// Which of the two idle times applies: below the floor, fewer extents than the expert cache's
// minimum are lendable, and idle lanes leave after the shorter time whatever the demand is.
enum class ExpertFloor : std::uint8_t { Met, Below };

[[nodiscard]] constexpr ExpertFloor expert_floor(std::int64_t lendable_extents,
                                                 std::int64_t floor_extents) noexcept {
    return lendable_extents < floor_extents ? ExpertFloor::Below : ExpertFloor::Met;
}

// How the last reply of an idle lane ended. A chat that waits for a tool usually returns sooner
// than one that waits for a person; a reply cut off by a limit or cancelled waits for nobody.
enum class ReplyEnding : std::uint8_t { Text, ToolCall, Limit, Cancelled };

// How long a lane stays idle before it may leave: by its reply's ending while the expert floor is
// met, and `below_floor` for every lane while it is not.
struct IdleTimes {
    std::chrono::seconds text{0}; // every ending but a tool call; zero disables expiry altogether
    std::chrono::seconds tool_call{0};
    std::chrono::seconds below_floor{0};
};

// Boundary-owned retention policy. Activity removes a lane from consideration; only a completed
// transition back to idle starts its timer. The latest currently idle lane is exempt, with a
// sequence number breaking equal clock ticks. Preservation and expiry copies do not constitute
// activity: waiting for completion or retrying a failed capture preserves the idle recency.
//
// A lane keeps the time it became idle, not a deadline: the floor's state changes while lanes are
// idle, and the idle time that applies changes with it.
class IdleLanePolicy {
public:
    using Clock = std::chrono::steady_clock;

    // One idle time for every lane; zero disables expiry.
    explicit IdleLanePolicy(std::chrono::seconds timeout)
        : IdleLanePolicy(IdleTimes{timeout, timeout, timeout}) {}

    // Throws std::invalid_argument when expiry is enabled and the time below the floor exceeds
    // another one.
    explicit IdleLanePolicy(const IdleTimes& times) : times_(times) {
        if (enabled() && times.below_floor > std::min(times.text, times.tool_call)) {
            throw std::invalid_argument(
                "the idle time below the expert floor exceeds the one above it");
        }
    }

    [[nodiscard]] bool enabled() const noexcept { return times_.text.count() != 0; }

    void activity(std::uint32_t lane) {
        entries_.at(lane).reset();
        recheck_ = Clock::time_point{};
    }

    void idle(std::uint32_t lane, bool disposable, Clock::time_point now,
              ReplyEnding ending = ReplyEnding::Text) {
        if (!enabled()) { return; }
        entries_.at(lane) = Entry{
            .since = now, .ending = ending, .sequence = ++sequence_, .disposable = disposable};
        recheck_ = Clock::time_point{};
    }

    // The ending is known only after the lane became idle. Changes neither the idle time nor the
    // order; without effect on a lane that is not idle.
    void set_ending(std::uint32_t lane, ReplyEnding ending) {
        auto& entry = entries_.at(lane);
        if (!entry) { return; }
        entry->ending = ending;
        recheck_      = Clock::time_point{};
    }

    // The ending of an idle lane, which a reader that restarts its idle time passes on; Text for
    // any other lane.
    [[nodiscard]] ReplyEnding ending(std::uint32_t lane) const {
        const auto& entry = entries_.at(lane);
        return entry ? entry->ending : ReplyEnding::Text;
    }

    // A successful capture releases no pages yet. Later boundaries query its completion every
    // `poll`; the short wake-up deadline never changes idle recency or licenses release before
    // completion.
    void await_capture(std::uint32_t lane, Clock::time_point now,
                       std::chrono::milliseconds poll = std::chrono::milliseconds(1)) {
        auto& entry      = require_idle(lane);
        entry.capturing  = true;
        entry.not_before = now + poll;
    }

    [[nodiscard]] bool capturing(std::uint32_t lane) const {
        const auto& entry = entries_.at(lane);
        return entry && entry->capturing;
    }

    // After a failed capture the lane waits the time for text endings, also below the floor.
    void retry(std::uint32_t lane, Clock::time_point now) {
        auto& entry      = require_idle(lane);
        entry.capturing  = false;
        entry.not_before = now + times_.text;
    }

    struct Expiry {
        std::uint32_t lane;
        bool disposable;
    };

    // The next boundary wake-up: the earliest deadline of a non-exempt lane. A lane whose expiry
    // was held back by due() is revisited no earlier than the recheck time, so a held lane never
    // makes the executor spin. While a capture awaits completion only its own short deadline
    // counts: due() starts no other expiry until then.
    [[nodiscard]] std::optional<Clock::time_point>
    deadline(ExpertFloor floor = ExpertFloor::Met) const {
        const auto exempt = newest();
        const bool saving = any_capturing();
        std::optional<Clock::time_point> result;
        for (std::uint32_t lane = 0; lane < entries_.size(); ++lane) {
            const auto& entry = entries_.at(lane);
            if (!entry || (saving ? !entry->capturing : lane == exempt)) { continue; }
            const auto wake =
                entry->capturing ? ready(*entry, floor) : std::max(ready(*entry, floor), recheck_);
            if (!result || wake < *result) { result = wake; }
        }
        return result;
    }

    // The expired non-exempt lane to process next: a lane in its capture phase first (it finishes
    // regardless of demand, and also when it has become the newest idle lane), otherwise the one
    // idle longest.
    [[nodiscard]] std::optional<Expiry> expired(Clock::time_point now,
                                                ExpertFloor floor = ExpertFloor::Met) const {
        const auto exempt = newest();
        std::optional<Expiry> result;
        bool result_capturing = false;
        auto sequence         = std::numeric_limits<std::uint64_t>::max();
        for (std::uint32_t lane = 0; lane < entries_.size(); ++lane) {
            const auto& entry = entries_.at(lane);
            if (!entry || (lane == exempt && !entry->capturing) || ready(*entry, floor) > now) {
                continue;
            }
            if ((entry->capturing && !result_capturing) ||
                (entry->capturing == result_capturing && entry->sequence < sequence)) {
                result           = Expiry{lane, entry->disposable};
                result_capturing = entry->capturing;
                sequence         = entry->sequence;
            }
        }
        return result;
    }

    // The expiry to process at this boundary. A lane in its capture phase always continues to
    // its close. A new expiry starts only while no lane is capturing (expiries never overlap; the
    // capturing lane's short deadline wakes the next boundary) and `eviction_needed` holds;
    // otherwise the lane stays retained with its timer expired, no capture or close is issued,
    // and the next wake is pushed out by kRecheckInterval. The caller re-evaluates
    // `eviction_needed` at every boundary, so the lane is evictable at any later boundary where
    // the condition holds. A lane becoming idle or active clears the pushed-out wake. Below the
    // floor eviction is needed whatever the demand.
    [[nodiscard]] std::optional<Expiry> due(Clock::time_point now, bool eviction_needed,
                                            ExpertFloor floor = ExpertFloor::Met) {
        const auto candidate = expired(now, floor);
        if (!candidate || capturing(candidate->lane)) { return candidate; }
        if (any_capturing()) { return std::nullopt; }
        if (eviction_needed || floor == ExpertFloor::Below) { return candidate; }
        recheck_ = now + kRecheckInterval;
        return std::nullopt;
    }

    static constexpr std::chrono::seconds kRecheckInterval{1};

private:
    struct Entry {
        Clock::time_point since;
        ReplyEnding ending;
        std::uint64_t sequence;
        bool disposable;
        bool capturing = false;
        // The next poll of a running capture, or the retry after a failed one.
        std::optional<Clock::time_point> not_before = std::nullopt;
    };

    [[nodiscard]] Clock::time_point ready(const Entry& entry, ExpertFloor floor) const {
        const auto wait = floor == ExpertFloor::Below             ? times_.below_floor
                          : entry.ending == ReplyEnding::ToolCall ? times_.tool_call
                                                                  : times_.text;
        return entry.not_before.value_or(entry.since + wait);
    }

    [[nodiscard]] Entry& require_idle(std::uint32_t lane) {
        auto& entry = entries_.at(lane);
        if (!entry) { throw std::logic_error("only retained idle lanes can expire"); }
        return *entry;
    }

    [[nodiscard]] bool any_capturing() const {
        return std::ranges::any_of(entries_,
                                   [](const auto& entry) { return entry && entry->capturing; });
    }

    [[nodiscard]] std::optional<std::uint32_t> newest() const {
        std::optional<std::uint32_t> result;
        std::uint64_t sequence = 0;
        for (std::uint32_t lane = 0; lane < entries_.size(); ++lane) {
            const auto& entry = entries_.at(lane);
            if (entry && entry->sequence > sequence) {
                result   = lane;
                sequence = entry->sequence;
            }
        }
        return result;
    }

    IdleTimes times_;
    Clock::time_point recheck_{};
    std::uint64_t sequence_ = 0;
    std::array<std::optional<Entry>, kMaximumConcurrency> entries_{};
};

// Whether a retained lane's continuation, too large for the RAM tier, is on disk.
enum class DiskPersistence : std::uint8_t {
    None,    // not written directly (it may still be in RAM, or a direct spill is pending)
    Durable, // committed to the disk tier as disk_entry_id
    Failed,  // the last direct spill of this retention failed
};

// What decides the order in which retained lanes are released for a request.
struct RetainedLane {
    bool disposable;
    std::size_t tokens;
    DiskPersistence persistence;
    // The Program's count of lanes that became retained when this one last did: at the end or
    // cancellation of its request, at shutdown retention, or when a host restore landed. The
    // smallest has been idle longest. A fork that only reads the lane does not change it.
    std::uint64_t idle_tick;
    std::uint32_t lane;
};

// A shorter continuation recomputes in about a second at the paged targets' prefill rates
// (OpenWebUI title and tag requests).
inline constexpr std::size_t kCheapRecomputeTokens = 16384;

// Whether `left` is released before `right` when a request needs a lane or pages, which is
// independent of the idle times: a disposable lane first, then the one that costs least if its
// host copy is missing, then the one idle longest: the one that became retained first, whenever
// its last request started, so a chat between two turns outlasts one that ended earlier. A
// long continuation costs nothing more when it is already durable on disk, and is kept longest
// when its direct disk spill failed, because releasing it then loses it.
[[nodiscard]] constexpr bool retained_lane_precedes(const RetainedLane& left,
                                                    const RetainedLane& right) noexcept {
    if (left.disposable != right.disposable) { return left.disposable; }
    const auto release_cost = [](const RetainedLane& lane) {
        if (lane.tokens < kCheapRecomputeTokens) { return 0; }
        switch (lane.persistence) {
        case DiskPersistence::Durable:
            return 1;
        case DiskPersistence::None:
            return 2;
        case DiskPersistence::Failed:
            return 3;
        }
        return 2;
    };
    const int left_cost  = release_cost(left);
    const int right_cost = release_cost(right);
    if (left_cost != right_cost) { return left_cost < right_cost; }
    return left.idle_tick < right.idle_tick ||
           (left.idle_tick == right.idle_tick && left.lane < right.lane);
}

} // namespace ninfer::runtime
