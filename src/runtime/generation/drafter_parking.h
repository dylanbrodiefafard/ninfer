#pragma once

// When a Program with an adaptive chain controller gives the device memory of its drafter's
// weights to another use ("parked") and when it takes the memory back ("resident"). A parked
// drafter cannot draft, so its rounds run K0; the memory speeds up exactly those rounds. The policy
// weighs only time: it parks after the controller has ranked K0 best without a break and resumes
// soon after the ranking for the current batch prefers drafting. The controller measures nothing
// while parked, so that ranking rests on the prices that caused the park; reviews therefore resume
// the drafter whatever the ranking, and the caller has the controller measure drafting again.
// Host only, never reads a clock, and deterministic in the rounds it is given.

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ninfer::runtime {

// Seconds of decode service in which K0 ranks best before the drafter parks. A park and the resume
// after it cost some tens of milliseconds of weight upload and cache refill, so a batch whose
// ranking alternates loses at most a few percent.
inline constexpr double kDrafterParkSeconds = 2.0;
// Seconds of parked service in which drafting ranks best before the drafter resumes: long enough
// to ignore the few rounds in which a batch shrinks between two requests.
inline constexpr double kDrafterResumeSeconds = 0.25;
// Seconds of parked service before a review. The first interval bounds what a wrong park costs;
// it doubles up to the longest one while reviews keep confirming K0, so a batch that is right to
// park spends a few percent of its service in reviews and soon much less.
inline constexpr double kDrafterFirstReviewSeconds   = 8.0;
inline constexpr double kDrafterLongestReviewSeconds = 64.0;

// What the controller's ranking says about one round's batch.
enum class DraftPreference : std::uint8_t {
    None,  // no row has room for a draft, which says nothing about the batch
    Zero,  // K0 ranks best
    Draft, // a drafting arm ranks best, or the batch's shape has no price yet
};

// What the drafter should do from the next round on.
enum class DrafterMove : std::uint8_t {
    Keep,
    Park,
    Resume, // the ranking prefers drafting
    Review, // resume, and measure the drafting arms again: their prices predate the park
};

class DrafterParking {
public:
    /**
     * Accounts a settled round of `seconds` service time (ignored unless finite and positive) whose
     * ranking was `preference`, with the drafter resident or parked as `resident` says, and
     * returns the move to make. The caller makes every move returned; each one starts the
     * intervals again.
     */
    [[nodiscard]] DrafterMove observe(bool resident, DraftPreference preference,
                                      double seconds) noexcept {
        if (!std::isfinite(seconds) || seconds <= 0.0) { return DrafterMove::Keep; }
        const DraftPreference against = resident ? DraftPreference::Zero : DraftPreference::Draft;
        if (preference == against) {
            against_seconds_ += seconds;
        } else if (preference != DraftPreference::None) {
            against_seconds_ = 0.0;
        }
        spell_seconds_ += seconds;
        DrafterMove move = DrafterMove::Keep;
        if (resident) {
            if (against_seconds_ < kDrafterParkSeconds) { return move; }
            // A review confirmed K0 when the drafter parks again about as soon as it can.
            const bool confirmed = reviewing_ && spell_seconds_ < 2.0 * kDrafterParkSeconds;
            review_seconds_ = confirmed
                                  ? std::min(2.0 * review_seconds_, kDrafterLongestReviewSeconds)
                                  : kDrafterFirstReviewSeconds;
            move            = DrafterMove::Park;
        } else if (against_seconds_ >= kDrafterResumeSeconds) {
            move = DrafterMove::Resume;
        } else if (spell_seconds_ >= review_seconds_) {
            move = DrafterMove::Review;
        } else {
            return move;
        }
        reviewing_       = move == DrafterMove::Review;
        against_seconds_ = 0.0;
        spell_seconds_   = 0.0;
        return move;
    }

    // Forgets everything, for a residence change the policy did not ask for.
    void restart() noexcept { *this = DrafterParking{}; }

private:
    double against_seconds_ = 0.0; // service without a break whose ranking opposes the residence
    double spell_seconds_   = 0.0; // service since the last move
    double review_seconds_  = kDrafterFirstReviewSeconds; // parked service before the next review
    bool reviewing_         = false;                      // the last move was a review
};

} // namespace ninfer::runtime
