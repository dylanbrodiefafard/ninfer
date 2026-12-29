#include "runtime/engine/idle_lane_policy.h"

#include <chrono>
#include <iostream>
#include <stdexcept>

int main() {
    using Policy = ninfer::runtime::IdleLanePolicy;
    using namespace std::chrono_literals;
    const auto start  = Policy::Clock::time_point{};
    int failures      = 0;
    const auto expect = [&](bool value, const char* message) {
        if (!value) {
            std::cerr << message << '\n';
            ++failures;
        }
    };
    Policy policy(30s);
    expect(!policy.deadline(), "admission/active time must not start an idle timer");
    policy.idle(0, false, start + 100s);
    expect(!policy.deadline(), "the most recently idle lane must be exempt");
    policy.idle(1, false, start + 110s);
    expect(policy.deadline() == start + 130s, "timeout must start at completion, not admission");
    expect(!policy.expired(start + 129s), "idle lane expired before its timeout");
    const auto first = policy.expired(start + 130s);
    expect(first && first->lane == 0 && !first->disposable, "ordinary original must migrate");
    policy.activity(0);
    expect(!policy.deadline(), "reattachment/fork activity must cancel the old timer");
    policy.idle(0, true, start + 140s);
    const auto second = policy.expired(start + 140s);
    expect(second && second->lane == 1, "becoming idle must restart recency and its timer");
    policy.activity(1);
    policy.idle(1, false, start + 150s);
    expect(!policy.expired(start + 169s), "disposable fork source timer was not restarted");
    const auto disposable = policy.expired(start + 170s);
    expect(disposable && disposable->lane == 0 && disposable->disposable,
           "disposable idle state must release, not offload");
    policy.retry(0, start + 170s);
    expect(!policy.expired(start + 199s), "failed capture must wait another full timeout");
    const auto retried = policy.expired(start + 200s);
    expect(retried && retried->lane == 0, "capture retry changed the latest-idle exemption");
    policy.activity(0);
    expect(!policy.expired(start + 1000s), "the sole idle lane must remain exempt");
    Policy migration(30s);
    migration.idle(2, false, start);
    migration.idle(0, false, start + 1s);
    migration.idle(1, false, start + 100s);
    const auto oldest = migration.expired(start + 200s);
    expect(oldest && oldest->lane == 2, "expiry must choose idle age, not lane index");
    migration.await_capture(2, start + 200s);
    expect(migration.capturing(2),
           "a successful capture must retain its source pending completion");
    const auto other = migration.expired(start + 200s);
    expect(other && other->lane == 0, "an outstanding capture must not steal the exemption");
    migration.retry(0, start + 200s);
    migration.await_capture(2, start + 201s);
    expect(!migration.expired(start + 201s), "completion waits must not become tight retries");
    migration.retry(2, start + 202s);
    expect(!migration.capturing(2) && !migration.expired(start + 229s),
           "failed capture must preserve both lanes and the newest-idle exemption");
    const auto retry_old = migration.expired(start + 232s);
    expect(retry_old && retry_old->lane == 2,
           "capture/retry must not promote an old idle lane over a newer one");
    migration.await_capture(2, start + 232s);
    migration.activity(2);
    expect(!migration.capturing(2), "reattachment must cancel an outstanding expiry decision");

    // Demand-based stop: expired lanes stay retained while free KV covers demand + headroom.
    expect(ninfer::runtime::idle_eviction_needed(14, 2, 13) &&
               !ninfer::runtime::idle_eviction_needed(15, 2, 13) &&
               ninfer::runtime::idle_eviction_needed(1, 2, 0) &&
               !ninfer::runtime::idle_eviction_needed(2, 2, 0),
           "eviction threshold must be lendable extents < demand + headroom extents");
    Policy demand(30s);
    demand.idle(0, false, start);
    demand.idle(1, false, start + 1s);
    demand.idle(2, false, start + 2s);
    const auto now = start + 40s;
    expect(!demand.due(now, false), "covered demand must not start an expiry");
    const auto held = demand.expired(now);
    expect(!demand.capturing(0) && held && held->lane == 0,
           "a held lane must stay retained with its timer expired");
    expect(demand.deadline() == now + Policy::kRecheckInterval,
           "a held expiry must wake at the recheck interval, not spin");
    expect(!demand.due(now + 500ms, false) &&
               demand.deadline() == now + 500ms + Policy::kRecheckInterval,
           "every boundary re-evaluates the condition and keeps the wake bounded");
    const auto resumed = demand.due(now + 600ms, true);
    expect(resumed && resumed->lane == 0,
           "a later boundary under pressure must evict oldest first");
    demand.await_capture(0, now + 600ms);
    // The capture phase continues to its close while demand is covered, and before other lanes.
    const auto closing = demand.due(now + 602ms, false);
    expect(closing && closing->lane == 0, "an in-flight capture must close without pressure");
    demand.activity(0);
    expect(!demand.due(now + 603ms, false), "covered demand must again hold the next lane");
    expect(demand.deadline() == now + 603ms + Policy::kRecheckInterval,
           "the next lane must wait for the recheck interval");
    demand.idle(0, false, now + 604ms);
    const auto exempt_skipped = demand.due(now + 700ms, true);
    expect(exempt_skipped && exempt_skipped->lane == 1,
           "exemption is unchanged: the newest idle lane 0 is skipped");
    // Expiries never overlap: while one lane captures, an unstarted expired lane waits even
    // under pressure, and the capturing lane's close is unaffected.
    Policy overlap(30s);
    overlap.idle(0, false, start);
    overlap.idle(1, false, start + 1s);
    overlap.idle(2, false, start + 2s);
    overlap.await_capture(0, start + 40s);
    expect(!overlap.due(start + 40s, true), "a new expiry must not start during a capture");
    const auto close_first = overlap.due(start + 41s, true);
    expect(close_first && close_first->lane == 0, "the capturing lane must still close");
    overlap.activity(0);
    const auto next = overlap.due(start + 41s, true);
    expect(next && next->lane == 1, "the next expiry starts once no lane is capturing");
    // A lane that becomes idle or active clears an earlier hold's pushed-out wake.
    Policy hold(30s);
    hold.idle(0, false, start);
    hold.idle(1, false, start + 1s);
    hold.idle(2, false, start + 2s);
    expect(!hold.due(start + 40s, false) && hold.deadline() == start + 41s, "hold must arm");
    hold.activity(2);
    expect(hold.deadline() == start + 30s, "activity must clear the pushed-out wake");
    // A younger capturing lane is processed ahead of an older lane that has not started.
    Policy order(30s);
    order.idle(0, false, start);
    order.idle(1, false, start + 1s);
    order.idle(2, false, start + 2s);
    order.await_capture(1, start + 40s);
    const auto capture_first = order.due(start + 41s, false);
    expect(capture_first && capture_first->lane == 1,
           "a lane in its capture phase must precede unstarted expiries");

    Policy disabled(0s);
    disabled.idle(0, false, start);
    disabled.idle(1, true, start);
    expect(!disabled.deadline() && !disabled.expired(start + 1000s), "zero must disable eviction");
    // Below the expert floor idle lanes leave after the shorter time, whatever the demand.
    using ninfer::runtime::ExpertFloor;
    expect(ninfer::runtime::expert_floor(19, 20) == ExpertFloor::Below &&
               ninfer::runtime::expert_floor(20, 20) == ExpertFloor::Met &&
               ninfer::runtime::expert_floor(0, 0) == ExpertFloor::Met,
           "the floor is met from its number of extents on, and floor 0 always");
    using ninfer::runtime::ReplyEnding;
    Policy floor({.text = 30s, .tool_call = 60s, .below_floor = 15s});
    floor.idle(0, false, start);
    floor.idle(1, false, start + 5s);
    floor.idle(2, false, start + 6s);
    expect(floor.deadline(ExpertFloor::Met) == start + 30s &&
               floor.deadline(ExpertFloor::Below) == start + 15s,
           "the wake follows the floor's state");
    expect(!floor.due(start + 14s, true, ExpertFloor::Below), "the shorter time must pass too");
    expect(!floor.due(start + 16s, true, ExpertFloor::Met),
           "above the floor the normal time applies");
    // The pool fills up while the lanes are idle: their time so far counts.
    const auto pressed = floor.due(start + 16s, false, ExpertFloor::Below);
    expect(pressed && pressed->lane == 0,
           "below the floor the longest idle lane leaves without demand");
    // Its chat comes back while the copy runs: the lane stays, and the next one is due.
    floor.await_capture(0, start + 16s);
    floor.activity(0);
    expect(!floor.capturing(0) && !floor.due(start + 17s, false, ExpertFloor::Below),
           "a returning chat ends its expiry and starts no other early");
    const auto following = floor.due(start + 20s, false, ExpertFloor::Below);
    expect(following && following->lane == 1, "the next lane leaves after its own idle time");
    floor.retry(1, start + 20s);
    expect(!floor.due(start + 49s, true, ExpertFloor::Below) &&
               floor.deadline(ExpertFloor::Below) == start + 50s,
           "a failed copy waits the normal time also below the floor");
    // The floor is reached again: what is left follows the demand rule.
    floor.idle(0, false, start + 40s);
    expect(!floor.due(start + 51s, false, ExpertFloor::Met),
           "above the floor covered demand keeps a lane");
    floor.activity(1);
    floor.activity(2);
    expect(!floor.due(start + 1000s, true, ExpertFloor::Below),
           "the newest idle lane stays below the floor as well");
    // The ending of the last reply counts only above the floor.
    Policy ending({.text = 30s, .tool_call = 60s, .below_floor = 15s});
    ending.idle(0, false, start, ReplyEnding::ToolCall);
    ending.idle(1, false, start + 1s, ReplyEnding::Text);
    ending.idle(2, false, start + 2s);
    const auto text = ending.due(start + 31s, true);
    expect(text && text->lane == 1, "a chat waiting for a tool stays longer above the floor");
    const auto longest = ending.due(start + 31s, true, ExpertFloor::Below);
    expect(longest && longest->lane == 0, "below the floor the longest idle lane goes first");
    ending.activity(1);
    expect(!ending.due(start + 59s, true) && ending.deadline() == start + 60s,
           "a tool call's own time applies above the floor");
    const auto tool = ending.due(start + 60s, true);
    expect(tool && tool->lane == 0, "a chat waiting for a tool leaves after its own time");
    ending.retry(0, start + 60s);
    expect(!ending.due(start + 89s, true) && ending.due(start + 90s, true),
           "a failed copy waits the time for text endings");
    // The ending arrives after the lane became idle, and a fork hands it on.
    Policy late({.text = 30s, .tool_call = 60s, .below_floor = 15s});
    late.idle(0, false, start);
    late.idle(1, false, start + 1s);
    late.set_ending(0, ReplyEnding::ToolCall);
    expect(late.deadline() == start + 60s, "a late ending counts from the start of the idle time");
    late.idle(2, false, start + 2s);
    late.set_ending(1, ReplyEnding::Limit);
    const auto limit = late.due(start + 31s, true);
    expect(limit && limit->lane == 1, "a reply cut off by a limit waits like a text");
    const auto handed_on = late.ending(0);
    late.activity(0);
    late.set_ending(0, ReplyEnding::ToolCall);
    expect(!late.capturing(0) && late.ending(0) == ReplyEnding::Text,
           "an ending without an idle lane has no effect");
    late.idle(0, false, start + 5s, handed_on);
    late.idle(3, false, start + 6s);
    late.activity(1);
    late.activity(2);
    expect(late.deadline() == start + 65s, "a fork restarts the time and keeps the ending");
    // While one lane is saved another expired one starts nothing and must not wake the engine.
    Policy saving(30s);
    saving.idle(0, false, start);
    saving.idle(1, false, start + 1s);
    saving.idle(2, false, start + 2s);
    saving.await_capture(0, start + 40s, 25ms);
    expect(saving.deadline() == start + 40s + 25ms, "a save's own poll is the only wake-up");
    saving.activity(0);
    expect(saving.deadline() == start + 31s, "after the save the next lane is due at once");
    // The lane being saved becomes the newest idle one when the newest chat returns. Its save must
    // still finish, or no other lane could ever start one.
    Policy newest({.text = 30s, .tool_call = 60s, .below_floor = 15s});
    newest.idle(0, false, start, ReplyEnding::ToolCall);
    newest.idle(1, false, start + 1s);
    newest.idle(2, false, start + 2s);
    newest.await_capture(1, start + 31s, 25ms);
    newest.activity(2);
    expect(newest.deadline() == start + 31s + 25ms, "the save of the newest idle lane is polled");
    const auto finishing = newest.due(start + 32s, false);
    expect(finishing && finishing->lane == 1, "the save of the newest idle lane finishes");
    bool refused = false;
    try {
        static_cast<void>(Policy({.text = 30s, .tool_call = 10s, .below_floor = 11s}));
    } catch (const std::invalid_argument&) { refused = true; }
    expect(refused, "a longer time below the floor must be refused");
    return failures == 0 ? 0 : 1;
}
