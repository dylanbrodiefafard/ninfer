#include "runtime/expert_offload/helper_round_coordination.h"

#include <array>
#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace {
namespace round = ninfer::runtime::expert_offload::helper_round;
using ninfer::ExpertHostAbort;
using ninfer::ExpertWireError;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Action>
void expect_failure(Action action, std::string_view message) {
    try {
        action();
    } catch (const std::runtime_error& error) {
        require(error.what() == message, "wrong fault propagated from the round");
        return;
    }
    throw std::runtime_error("a failed round finished successfully");
}

// Protocol stand-in: a mailbox only owns its own sequence and active/fatal state. A CUDA wait
// on a missing response or a prefill ticket is released by abort, not ordinary cancellation.
struct Mailbox {
    unsigned sequence                      = 0;
    bool active                            = false;
    bool cancelled                         = false;
    bool joined                            = false;
    bool fail_drain                        = false;
    const Mailbox* must_abort_before_drain = nullptr;
    bool early_drain                       = false;
    ExpertWireError failure                = ExpertWireError::None;

    void start() {
        if (active || round_poisoned()) { throw std::runtime_error("mailbox unavailable"); }
        ++sequence;
        active    = true;
        cancelled = false;
        joined    = false;
    }

    void cancel_round() noexcept { cancelled |= active; }

    void abort_round(ExpertHostAbort reason) noexcept {
        if (active && !ninfer::expert_wire_fatal(failure)) {
            failure = reason == ExpertHostAbort::Runtime ? ExpertWireError::Runtime
                                                         : ExpertWireError::OtherHelper;
        }
    }

    void cancel_and_drain() noexcept {
        if (must_abort_before_drain != nullptr) {
            early_drain = !ninfer::expert_wire_fatal(must_abort_before_drain->failure);
        }
        if (active && fail_drain) { abort_round(ExpertHostAbort::Runtime); }
        active = false;
        joined = true;
        if (cancelled && failure == ExpertWireError::Cancelled) { failure = ExpertWireError::None; }
    }

    [[nodiscard]] bool round_poisoned() const noexcept {
        return !active && ninfer::expert_wire_fatal(failure);
    }

    [[nodiscard]] ExpertWireError settled_error() const noexcept {
        return active ? ExpertWireError::None : failure;
    }

    void finish_round() {
        require(joined, "CUDA finish before own HIP join");
        active = false;
        if (cancelled && failure == ExpertWireError::None) { failure = ExpertWireError::Cancelled; }
        if (failure == ExpertWireError::Cancelled) {
            cancel_and_drain();
            throw std::runtime_error(cancelled ? "host cancel" : "local cancel");
        }
        if (failure == ExpertWireError::Deadline) { throw std::runtime_error("deadline"); }
        if (failure == ExpertWireError::Runtime) { throw std::runtime_error("runtime fault"); }
        if (failure == ExpertWireError::OtherHelper) { throw std::runtime_error("peer abort"); }
    }
};

struct Pair {
    Mailbox hot, cold;
    std::array<Mailbox*, 2> mailboxes{&hot, &cold};

    [[nodiscard]] std::span<Mailbox*> helpers() { return mailboxes; }

    void start() {
        round::start_all(helpers(), [&](std::size_t i) { mailboxes[i]->start(); });
    }

    void finish() {
        round::finish(helpers(), [&](std::size_t i) noexcept {
            mailboxes[i]->joined = true;
            // If finish of hot ran before the cold join, it would clear hot.active and the
            // cross-abort test would lose the peer's abort.
            return mailboxes[i]->failure != ExpertWireError::Runtime;
        });
    }
};

void check_start_failure() {
    Pair p;
    // Deliberately give the mailboxes different sequences. A peer's prior round does not
    // advance or clear the other mailbox's sequence.
    p.hot.start();
    p.hot.cancel_and_drain();
    expect_failure(
        [&] {
            round::start_all(p.helpers(), [&](std::size_t i) {
                if (i == 1) { throw std::runtime_error("cold start"); }
                p.hot.start();
            });
        },
        "cold start");
    require(p.hot.cancelled && !p.hot.active && !p.cold.active && p.cold.sequence == 0,
            "second start failed without draining the first");
    p.start();
    p.finish();
    require(p.hot.sequence == 3 && p.cold.sequence == 1 && !p.hot.active && !p.cold.active,
            "a benign partial start was not reusable");
}

void check_launch_failure() {
    Pair early;
    early.start();
    expect_failure(
        [&] {
            round::launch(early.helpers(), 0, round::LaunchBoundary::BeforePrimary,
                          [] { throw std::runtime_error("hot launch"); });
        },
        "hot launch");
    require(!early.hot.active && !early.cold.active && early.hot.cancelled && early.cold.cancelled,
            "a failure before primary enqueue did not cancel and drain both mailboxes");

    Pair late;
    late.start();
    expect_failure(
        [&] {
            round::launch(late.helpers(), 1, round::LaunchBoundary::AfterPrimary,
                          [] { throw std::runtime_error("cold launch"); });
        },
        "cold launch");
    require(late.cold.active && late.cold.failure == ExpertWireError::Runtime,
            "an outstanding primary acquire did not receive an immediate cold abort");
    round::cancel_and_drain(late.helpers());
    require(late.cold.round_poisoned() && !late.hot.active && !late.cold.active,
            "cleanup left a live mailbox or cleared the fatal launch fault");
    expect_failure([&] { late.start(); }, "mailbox unavailable");
    require(!late.hot.active, "a poisoned set left the next hot round active");
}

void check_cancel_during_finish() {
    Pair p;
    p.start();
    p.hot.failure = ExpertWireError::Cancelled;
    expect_failure([&] { p.finish(); }, "local cancel");
    require(!p.hot.active && !p.cold.active && p.cold.cancelled &&
                p.cold.settled_error() == ExpertWireError::None,
            "the peer's benign host cancellation was not recovered during drain");
}

void check_sparse_prefill() {
    Pair p;
    const auto run = [&](std::array<std::uint32_t, 2> counts, auto enqueue) {
        round::prefill(
            p.helpers(), counts, [&](std::size_t role) { p.mailboxes[role]->start(); }, enqueue,
            [](Mailbox& box) { require(box.active, "sealed an inactive role"); },
            [&](auto active, auto roles) {
                round::finish(active, [&](std::size_t i) {
                    require(active[i] == p.mailboxes[roles[i]], "role was renumbered");
                    return active[i]->joined = true;
                });
            });
    };
    unsigned enqueues = 0;
    for (const auto counts :
         {std::array{3U, 0U}, std::array{0U, 3U}, std::array{3U, 3U}, std::array{0U, 0U}}) {
        run(counts, [&] {
            ++enqueues;
            require(p.hot.active == (counts[0] > 0) && p.cold.active == (counts[1] > 0),
                    "prefill started the wrong roles");
        });
    }
    require(enqueues == 4 && p.hot.sequence == 2 && p.cold.sequence == 2,
            "an empty role consumed a sequence or skipped the primary");
    p.hot.must_abort_before_drain  = &p.cold;
    p.cold.must_abort_before_drain = &p.hot;
    expect_failure([&] { run({3, 3}, [] { throw std::runtime_error("partial prefill submit"); }); },
                   "partial prefill submit");
    require(!p.hot.early_drain && !p.cold.early_drain && p.hot.round_poisoned() &&
                p.cold.round_poisoned(),
            "a partial enqueue drained before releasing both ticket waits");
}

void check_prefill_settlement() {
    Pair p;
    p.start();
    // Hot has no outstanding work. Cold's own deadline still fails the round and stays fatal.
    p.cold.failure = ExpertWireError::Deadline;
    expect_failure([&] { p.finish(); }, "deadline");
    require(p.hot.joined && p.cold.joined && !p.hot.active && !p.cold.active &&
                !p.hot.round_poisoned() && p.cold.round_poisoned(),
            "one completed prefill path hid the cold watchdog fault");
    expect_failure([&] { p.start(); }, "mailbox unavailable");
    require(!p.hot.active && !p.cold.active, "a poisoned cold ring left a new hot round active");

    Pair reverse;
    reverse.start();
    reverse.cold.failure = ExpertWireError::Deadline;
    expect_failure(
        [&] {
            round::finish(reverse.helpers(), [&](std::size_t i) noexcept {
                reverse.mailboxes[i]->joined = true;
                if (i == 0) { reverse.hot.abort_round(ExpertHostAbort::Runtime); }
                return i != 0;
            });
        },
        "runtime fault");
    require(reverse.cold.settled_error() == ExpertWireError::Deadline &&
                reverse.hot.settled_error() == ExpertWireError::Runtime,
            "cross-abort erased an independent wire deadline");
}

void check_joins_and_drain() {
    for (const std::size_t failed : {0U, 1U}) {
        Pair p;
        p.start();
        p.mailboxes[failed]->abort_round(ExpertHostAbort::Runtime);
        bool aborted_before_cold_join = false;
        expect_failure(
            [&] {
                round::finish(p.helpers(), [&](std::size_t i) noexcept {
                    if (i == 1) {
                        aborted_before_cold_join = p.cold.failure == ExpertWireError::OtherHelper;
                    }
                    p.mailboxes[i]->joined = true;
                    return i != failed;
                });
            },
            "runtime fault");
        require(failed != 0 || aborted_before_cold_join,
                "hot join fault did not interrupt cold join");
        require(!p.hot.active && !p.cold.active &&
                    p.mailboxes[1 - failed]->failure == ExpertWireError::OtherHelper,
                "a helper join failure did not abort the peer before the shared join");
    }
    Pair cascade;
    cascade.start();
    cascade.hot.failure  = ExpertWireError::Deadline;
    cascade.cold.failure = ExpertWireError::Runtime;
    expect_failure([&] { cascade.finish(); }, "runtime fault");
    require(cascade.hot.round_poisoned() && cascade.cold.round_poisoned(),
            "the peer deadline or the failed join did not settle");

    Pair p;
    p.start();
    p.hot.fail_drain = true;
    round::cancel_and_drain(p.helpers());
    require(p.hot.cancelled && p.cold.cancelled && p.hot.round_poisoned() &&
                p.cold.failure == ExpertWireError::OtherHelper && !p.cold.active,
            "a fatal drain did not abort the remaining prefill ticket waits");
}
} // namespace

int main() {
    try {
        check_start_failure();
        check_launch_failure();
        check_cancel_during_finish();
        check_sparse_prefill();
        check_prefill_settlement();
        check_joins_and_drain();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Expert helper round coordination: %s\n", error.what());
        return 1;
    }
    return 0;
}
