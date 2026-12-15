#pragma once

#include "core/expert_helper_pci.h"
#include "core/expert_mailbox.h"

#include <array>
#include <cstddef>
#include <exception>
#include <span>

namespace ninfer::runtime::expert_offload {

// Host ordering for a settled round, shared by the real helper set and the CPU mailbox tests.
// `helpers` borrows at most kMaxExpertHelpers non-null helpers in role order. Calls are
// serialized by the Program.
// Each helper owns its own round, watchdog and streams; this layer only orders lifecycle calls.
namespace helper_round {

template <class Helper>
void stop_later(std::span<Helper> helpers, std::size_t failed) noexcept {
    const bool poisoned = helpers[failed]->round_poisoned();
    for (const auto& later : helpers.subspan(failed + 1)) {
        if (poisoned) {
            later->abort_round(ExpertHostAbort::OtherHelper);
        } else {
            later->cancel_round();
        }
    }
}

template <class Helper>
void cancel_and_drain(std::span<Helper> helpers) noexcept {
    // Signal every mailbox before any blocking join. In prefill a newly discovered fatal
    // failure must also set the abort line: a ticket wait need not observe cancellation.
    for (const auto& helper : helpers) { helper->cancel_round(); }
    for (std::size_t i = 0; i < helpers.size(); ++i) {
        helpers[i]->cancel_and_drain();
        stop_later(helpers, i);
    }
}

template <class Helper, class Start>
void start_all(std::span<Helper> helpers, Start start) {
    try {
        for (std::size_t i = 0; i < helpers.size(); ++i) { start(i); }
    } catch (...) {
        // No new device work has been submitted. Inactive mailboxes ignore cancel/drain.
        cancel_and_drain(helpers);
        throw;
    }
}

// Once prefill enqueue starts, a CUDA acquire can wait for a request that was never submitted.
// Benign cancellation does not release that wait. Abort every participant before joining any.
template <class Helper>
void abort_and_drain(std::span<Helper> helpers) noexcept {
    for (const auto& helper : helpers) { helper->abort_round(ExpertHostAbort::Runtime); }
    for (const auto& helper : helpers) { helper->cancel_and_drain(); }
}

// Select the phase's roles without renumbering them in start, finish or fault reporting.
// A start failure precedes device submissions, unlike a failure in enqueue or seal.
template <class Helper, class Start, class Enqueue, class Seal, class Finish>
void prefill(std::span<Helper> helpers, std::span<const std::uint32_t> requests, Start start,
             const Enqueue& enqueue, Seal seal, Finish finish) {
    std::array<Helper, kMaxExpertHelpers> participants{};
    std::array<std::size_t, kMaxExpertHelpers> roles{};
    std::size_t count = 0;
    for (std::size_t role = 0; role < helpers.size(); ++role) {
        if (requests[role] == 0) { continue; }
        roles[count]          = role;
        participants[count++] = helpers[role];
    }
    const auto active = std::span(participants).first(count);
    start_all(active, [&](std::size_t i) { start(roles[i]); });
    try {
        enqueue();
        for (const auto& helper : active) { seal(*helper); }
    } catch (...) {
        abort_and_drain(active);
        throw;
    }
    if (!active.empty()) { finish(active, std::span<const std::size_t>(roles).first(count)); }
}

// The hot graph launches before shared primary work; the cold graph launches after its enqueue.
// A cold launch failure must abort the missing response before the caller drains the round.
enum class LaunchBoundary { BeforePrimary, AfterPrimary };

template <class Helper, class Launch>
void launch(std::span<Helper> helpers, std::size_t index, LaunchBoundary boundary, Launch submit) {
    try {
        submit();
    } catch (...) {
        if (boundary == LaunchBoundary::BeforePrimary) {
            cancel_and_drain(helpers);
        } else {
            helpers[index]->abort_round(ExpertHostAbort::Runtime);
        }
        throw;
    }
}

// Join all helper streams before finishing any mailbox's shared primary stream. `join(i)` is
// noexcept and returns false on a runtime fault. A hardware wait not yet observed by the host
// remains bounded by that mailbox's own watchdog/deadline.
template <class Helper, class Join>
void finish(std::span<Helper> helpers, Join join) {
    std::array<bool, kMaxExpertHelpers> induced{};
    std::array<bool, kMaxExpertHelpers> join_failed{};
    for (std::size_t i = 0; i < helpers.size(); ++i) {
        join_failed[i] = !join(i);
        if (!join_failed[i]) { continue; }
        for (std::size_t peer = 0; peer < helpers.size(); ++peer) {
            if (peer != i) {
                induced[peer] = true;
                helpers[peer]->abort_round(ExpertHostAbort::OtherHelper);
            }
        }
    }
    std::exception_ptr first;
    std::exception_ptr origin;
    std::exception_ptr join_origin;
    for (std::size_t i = 0; i < helpers.size(); ++i) {
        try {
            helpers[i]->finish_round();
        } catch (...) {
            if (!first) { first = std::current_exception(); }
            // A runtime fault reported by a stream join outranks a wire deadline: even a
            // peer not explicitly aborted yet can time out waiting for that stream.
            if (!join_origin && join_failed[i]) { join_origin = std::current_exception(); }
            if (!origin) {
                // A host-induced benign cancellation can disappear from the settled wire record.
                // An independent fatal record still belongs to this helper, even if asked to stop.
                const auto code = helpers[i]->settled_error();
                if (!induced[i] ||
                    (expert_wire_fatal(code) && code != ExpertWireError::OtherHelper)) {
                    origin = std::current_exception();
                }
            }
            for (std::size_t peer = i + 1; peer < helpers.size(); ++peer) { induced[peer] = true; }
            stop_later(helpers, i);
        }
    }
    if (join_origin) { std::rethrow_exception(join_origin); }
    if (origin) { std::rethrow_exception(origin); }
    if (first) { std::rethrow_exception(first); }
}

} // namespace helper_round
} // namespace ninfer::runtime::expert_offload
