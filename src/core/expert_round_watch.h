#pragma once

// What the watchdog of an expert mailbox concludes about one open round whose joins have no
// deadline of their own: host logic only, no device and no clock of its own.

#include "core/kfd_queue_evictions.h"

#include <chrono>
#include <cstdint>
#include <limits>
#include <optional>

namespace ninfer {

// How long the joins of a round that its watchdog aborted may take after the abort before the
// round counts as unjoinable. The joins are all of the round's: the helper's streams, the prefill
// answers and the CUDA streams. The abort ends every request, response and ticket wait at once;
// an import that seals a slot may still wait kExpertSealWaitNs (5 s) for its writer, and the work
// queued behind the waits is short. A join that outlasts this waits for queues that no longer run.
inline constexpr std::chrono::seconds kExpertAbortJoinGrace{30};

/**
 * The watchdog's view of the round it watches. Not synchronized: one thread uses it, or its users
 * share a lock.
 */
class ExpertRoundWatch {
public:
    using Time = std::chrono::steady_clock::time_point;

    // A round began at `now`.
    void begin(Time now) noexcept {
        progress_      = kNoProgress;
        progressed_at_ = now;
        aborted_       = false;
    }

    // `value` describes what the helper has published in the round so far: any value but the
    // largest that differs after every response.
    void see_progress(std::uint64_t value, Time now) noexcept {
        if (value != progress_) {
            progress_      = value;
            progressed_at_ = now;
        }
    }

    // True when `stop`, the state of the helper's queues read at `now`, is a suspend that the
    // driver will not restore (kfd_suspend_lost) and the round has published nothing since: no
    // join of the round can return. Stopped queues of any other kind never make it true.
    [[nodiscard]] bool queues_lost(const std::optional<KfdQueueStop>& stop,
                                   Time now) const noexcept {
        return stop && kfd_suspend_lost(*stop, progressed_at_, now);
    }

    // The watchdog aborted the round at `now`.
    void abort(Time now) noexcept {
        aborted_    = true;
        join_start_ = now;
    }

    [[nodiscard]] bool aborted() const noexcept { return aborted_; }

    // For an aborted round, at each look: `joining` says whether the round's owner is joining it.
    // True when kExpertAbortJoinGrace has passed since the abort, or since the first look that
    // found the owner joining if that was later, and the owner is still joining. Time in which the
    // owner does not join does not count: it may call the join late.
    [[nodiscard]] bool unjoinable(bool joining, Time now) noexcept {
        if (!joining) {
            join_start_ = now;
            return false;
        }
        return now - join_start_ >= kExpertAbortJoinGrace;
    }

private:
    static constexpr std::uint64_t kNoProgress = std::numeric_limits<std::uint64_t>::max();

    std::uint64_t progress_ = kNoProgress;
    Time progressed_at_;
    bool aborted_ = false;
    Time join_start_; // of an aborted round: see unjoinable
};

} // namespace ninfer
