// The state that the AMD compute driver's queue eviction and restore events add up to
// (core/kfd_queue_evictions.h), the rule that calls a suspend final, what a mailbox's watchdog
// concludes about its round (core/expert_round_watch.h), and the process's end on an
// unrecoverable failure (core/unrecoverable_failure.h). The lines are written here from the
// driver's formats (KFD_EVENT_FMT_QUEUE_EVICTION and KFD_EVENT_FMT_QUEUE_RESTORE of
// linux/kfd_ioctl.h, behind the event number in hexadecimal), with the numbers of the events and
// triggers as literals, so the oracle does not share the parser's constants. No card is used.
#include "core/expert_round_watch.h"
#include "core/kfd_queue_evictions.h"
#include "core/unrecoverable_failure.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

using namespace ninfer;
using namespace std::chrono_literals;

namespace {
int failures = 0;

void require(bool valid, const char* message) {
    if (!valid && failures++ < 16) { std::fprintf(stderr, "FAIL %s\n", message); }
}

using Time                   = std::chrono::steady_clock::time_point;
constexpr std::uint32_t kPid = 4711;
constexpr Time kStart{1000s};

// Triggers of KFD_QUEUE_EVICTION_TRIGGERS.
constexpr int kSvm = 0, kUserptr = 1, kTtm = 2, kSuspend = 3;

// The driver's time of the events written below, in ns.
constexpr std::int64_t kDriverStart = 123'456'789'012;

std::string eviction(int trigger, std::uint32_t pid = kPid, std::chrono::nanoseconds at = 0ns) {
    return "9 " + std::to_string(kDriverStart + at.count()) + " -" + std::to_string(pid) +
           " a1b2 " + std::to_string(trigger) + "\n";
}

// `done` is the driver's last field: '0' for a restore, 'R' for one put off.
std::string restore(char done = '0', std::uint32_t pid = kPid, std::chrono::nanoseconds at = 1ms) {
    return "a " + std::to_string(kDriverStart + at.count()) + " -" + std::to_string(pid) +
           " a1b2 " + std::string(1, done) + "\n";
}

struct Outcome {
    KfdQueueEvictionCounts counts;
    std::optional<KfdQueueStop> stop;

    friend bool operator==(const Outcome&, const Outcome&) = default;
};

Outcome outcome(const KfdQueueEvents& events) {
    return {.counts = events.counts(), .stop = events.stop()};
}

Outcome after(std::string_view text, Time now = kStart) {
    KfdQueueEvents events(kPid);
    events.read(text, now);
    return outcome(events);
}

KfdQueueStop stopped(Time since) { return {.since = since, .suspended_since = std::nullopt}; }

KfdQueueStop suspended(Time since, Time suspend) {
    return {.since = since, .suspended_since = suspend};
}

const Time kNever = Time::min();

void handle_failure(std::string_view message) noexcept {
    std::_Exit(message == "the cause" ? EXIT_SUCCESS : EXIT_FAILURE);
}

void test_counts_and_stops() {
    KfdQueueEvents events(kPid);
    require(outcome(events) == Outcome{}, "no events: no counts and no stop");
    events.read(eviction(kUserptr), kStart);
    require(outcome(events) ==
                Outcome{.counts = {.userptr = 1, .other = 0}, .stop = stopped(kStart)},
            "a userptr eviction counts as userptr and stops the queues");
    events.read(restore(), kStart + 1ms);
    require(outcome(events) == Outcome{.counts = {.userptr = 1, .other = 0}, .stop = {}},
            "its restore ends the stop");
    events.read(eviction(kTtm) + eviction(kSvm), kStart + 5s);
    require(outcome(events) ==
                Outcome{.counts = {.userptr = 1, .other = 2}, .stop = stopped(kStart + 5s)},
            "other triggers count as other, and a later stop has its own start");

    // Evictions nest: the queues run again after as many restores.
    KfdQueueEvents nested(kPid);
    nested.read(eviction(kTtm), kStart);
    nested.read(eviction(kUserptr), kStart + 1s);
    nested.read(restore(), kStart + 2s);
    require(nested.stop() == stopped(kStart),
            "one restore of two evictions leaves the first stop standing");
    nested.read(restore(), kStart + 3s);
    require(!nested.stop(), "the second restore ends it");
    nested.read(restore(), kStart + 4s);
    nested.read(eviction(kTtm), kStart + 5s);
    require(nested.stop() == stopped(kStart + 5s),
            "a restore without an eviction is not owed to the next eviction");
}

// Which evictions are open when suspends and other evictions nest: a restore closes an open
// suspend first, so no suspend that the driver restored can stay open.
void test_suspend_attribution() {
    KfdQueueEvents events(kPid);
    events.read(eviction(kSuspend), kStart);
    require(events.stop() == suspended(kStart, kStart), "a suspend eviction is a suspended stop");
    require(after(eviction(kSuspend) + restore()) ==
                Outcome{.counts = {.userptr = 0, .other = 1}, .stop = {}},
            "a suspend that the driver restores, as on system resume, is no stop");

    // A userptr eviction, then a suspend of every process, then the suspend's restore: the
    // userptr stop remains and is not a suspend.
    KfdQueueEvents under(kPid);
    under.read(eviction(kUserptr), kStart);
    under.read(eviction(kSuspend), kStart + 1s);
    require(under.stop() == suspended(kStart, kStart + 1s),
            "a suspend during another stop is suspended from its own first read");
    under.read(restore(), kStart + 2s);
    require(under.stop() == stopped(kStart),
            "the restore after a suspend eviction ends the suspend, not the other stop");
    under.read(restore(), kStart + 3s);
    require(!under.stop(), "the next restore ends the other stop");

    // The other order: a suspend, a userptr eviction and one restore. Whichever the driver
    // ended, the suspend is taken as restored.
    KfdQueueEvents over(kPid);
    over.read(eviction(kSuspend) + eviction(kUserptr) + restore(), kStart);
    require(over.stop() == stopped(kStart), "with both kinds open a restore closes the suspend");

    // Two suspends need two restores, and the suspend keeps its first read.
    KfdQueueEvents twice(kPid);
    twice.read(eviction(kSuspend), kStart);
    twice.read(eviction(kSuspend), kStart + 1s);
    twice.read(restore(), kStart + 2s);
    require(twice.stop() == suspended(kStart, kStart), "one of two suspends is still open");
    twice.read(restore(), kStart + 3s);
    require(!twice.stop(), "both suspends are restored");
}

void test_foreign_and_malformed_lines() {
    require(after(eviction(kSuspend, kPid + 1) + restore('0', kPid + 1)) == Outcome{},
            "another process's events are ignored");
    require(after(eviction(kTtm) + restore('0', kPid + 1)).stop.has_value(),
            "another process's restore does not end this one's stop");
    // The driver writes R lines for as long as it puts a restore off; none of them restores.
    std::string put_off = eviction(kSuspend);
    for (int i = 0; i < 50; ++i) { put_off += restore('R'); }
    require(after(put_off) ==
                Outcome{.counts = {.userptr = 0, .other = 1}, .stop = suspended(kStart, kStart)},
            "restores that were put off restore nothing");
    require(after(restore('R') + eviction(kUserptr) + restore('R') + restore()) ==
                Outcome{.counts = {.userptr = 1, .other = 0}, .stop = {}},
            "and they do not disturb the restore that follows them");
    require(after("b 1 -4711 a1b2 0\n9 1 4711 a1b2 3\n9 1 -4711 a1b2\n9 1 -4711 a1b2 x\n"
                  "9 1 -4711 a1b2 3 0\n\nz\n9 1 -x a1b2 3\n9 x -4711 a1b2 3\n") == Outcome{},
            "lines of other events and malformed lines are ignored");
}

// A read may end anywhere: every split of a text gives the unsplit outcome.
void test_split_reads() {
    const std::string text = eviction(kUserptr) + restore('R') + eviction(kSuspend) + restore() +
                             eviction(kTtm, kPid + 1) + eviction(kSvm);
    const Outcome whole    = after(text);
    require(whole == Outcome{.counts = {.userptr = 1, .other = 2}, .stop = stopped(kStart)},
            "the unsplit text");
    for (std::size_t first = 0; first <= text.size(); ++first) {
        for (std::size_t second = first; second <= text.size(); ++second) {
            KfdQueueEvents events(kPid);
            events.read(std::string_view(text).substr(0, first), kStart);
            events.read(std::string_view(text).substr(first, second - first), kStart);
            events.read(std::string_view(text).substr(second), kStart);
            require(outcome(events) == whole, "a text split into three reads");
        }
    }
    // A line longer than any event line is dropped whole, wherever the reads end in it.
    const std::string noise = std::string(300, '9') + " -4711 a1b2 3\n";
    for (std::size_t cut = 0; cut <= noise.size(); ++cut) {
        KfdQueueEvents events(kPid);
        events.read(std::string_view(noise).substr(0, cut), kStart);
        events.read(noise.substr(cut) + eviction(kUserptr), kStart);
        require(outcome(events) ==
                    Outcome{.counts = {.userptr = 1, .other = 0}, .stop = stopped(kStart)},
                "an overlong line is dropped and the next line is read");
    }
}

// The driver drops events that do not fit its 8192-byte store. A read that found the store with
// less room than one event (96 bytes) forgets the stop; the counts stay.
void test_full_store() {
    const std::string filler = eviction(kTtm, kPid + 1); // not this process: changes nothing
    const auto read_of       = [&](std::size_t bytes) {
        std::string text = eviction(kSuspend);
        while (text.size() + filler.size() <= bytes) { text += filler; }
        // The rest is the start of a line whose end the next read would bring.
        text += filler.substr(0, bytes - text.size());
        return text;
    };
    KfdQueueEvents below(kPid);
    below.read(read_of(8096), kStart);
    require(below.stop() == suspended(kStart, kStart),
            "a read that left room for an event in the store keeps the stop");
    KfdQueueEvents above(kPid);
    above.read(read_of(8097), kStart);
    require(outcome(above) == Outcome{.counts = {.userptr = 0, .other = 1}, .stop = {}},
            "a read of a store that may have dropped a restore forgets the stop");
    above.read(restore() + eviction(kTtm), kStart + 1s);
    require(above.stop() == stopped(kStart + 1s),
            "after which the next eviction is a stop of its own");
    require(!above.take_notice(kStart + 1s), "and the forgotten stop is not noted as ended");
}

// The rule that ends the process: a suspend unrestored for ten seconds, with no sign of running
// queues in that time. No other stop is lost, whatever its length.
void test_loss_rule() {
    const KfdQueueStop stop = suspended(kStart - 5s, kStart);
    require(!kfd_suspend_lost(stop, kNever, kStart + 10s - 1ms), "not before the bound");
    require(kfd_suspend_lost(stop, kNever, kStart + 10s), "at the bound, without evidence");
    require(kfd_suspend_lost(stop, kStart - 1s, kStart + 10s),
            "progress before the suspend does not delay it");
    require(!kfd_suspend_lost(stop, kStart + 1s, kStart + 10s), "progress during it does");
    require(kfd_suspend_lost(stop, kStart + 1s, kStart + 11s),
            "until the bound has passed since the progress, too");
    for (const auto age : {0s, 9s, 10s, 11s, 300s, 100000s}) {
        require(!kfd_suspend_lost(stopped(kStart), kNever, kStart + age),
                "a stop that is not a suspend is never lost");
    }
    // The same through the events: a userptr stop that the driver keeps putting off.
    KfdQueueEvents events(kPid);
    events.read(eviction(kUserptr), kStart);
    for (int second = 1; second <= 3600; ++second) {
        events.read(restore('R'), kStart + std::chrono::seconds(second));
        const std::optional<KfdQueueStop> now = events.stop();
        require(now && !kfd_suspend_lost(*now, kNever, kStart + std::chrono::seconds(second)),
                "an hour of a userptr stop is not lost");
    }
    require(kKfdSuspendLossText ==
                "the kernel suspended the helper's queues and never restored them: an AMD GPU on "
                "this host was reset or suspended",
            "the text of a lost suspend names the cause");
}

// The lines that explain a stall: a stop that ended after a second or more, by the driver's
// clock, and once per stop one that has lasted ten seconds for its readers.
void test_notices() {
    using Kind = KfdQueueStopNotice::Kind;
    KfdQueueEvents events(kPid);
    events.read(eviction(kUserptr) + restore('0', kPid, 999ms), kStart);
    require(!events.take_notice(kStart), "a stop under a second is not noted");
    events.read(eviction(kTtm, kPid, 10s) + eviction(kUserptr, kPid, 11s), kStart);
    events.read(restore('0', kPid, 12s), kStart);
    require(!events.take_notice(kStart), "a stop that has not ended is not noted as ended");
    events.read(restore('0', kPid, 13200ms), kStart + 1s);
    const KfdQueueStopNotice ended{.kind = Kind::Ended, .trigger = kTtm, .duration = 3200ms};
    require(events.take_notice(kStart + 1s) == ended,
            "a stop is noted when it ends, with its first trigger and the driver's duration");
    require(!events.take_notice(kStart + 1s), "once");
    require(kfd_queue_stop_notice_text(ended) ==
                "stopped the helper's queues for 3.2 s (trigger ttm)",
            "the text of an ended stop");

    events.read(eviction(kSuspend, kPid, 20s), kStart + 2s);
    require(!events.take_notice(kStart + 12s - 1ms), "a lasting stop is not noted before 10 s");
    const KfdQueueStopNotice lasting{.kind = Kind::Lasting, .trigger = kSuspend, .duration = 10s};
    require(events.take_notice(kStart + 12s) == lasting, "it is noted at 10 s");
    require(!events.take_notice(kStart + 60s), "once per stop");
    require(kfd_queue_stop_notice_text(lasting) ==
                "has kept the helper's queues stopped for 10.0 s (trigger suspend)",
            "the text of a lasting stop");
    require(kfd_queue_stop_notice_text({.kind = Kind::Ended, .trigger = 9, .duration = 1s}) ==
                "stopped the helper's queues for 1.0 s (trigger 9)",
            "an unknown trigger is written as its number");
}

// What a mailbox's watchdog concludes about its round.
void test_round_watch() {
    const std::optional<KfdQueueStop> suspend = suspended(kStart, kStart);
    ExpertRoundWatch watch;
    watch.begin(kStart);
    watch.see_progress(0, kStart + 10ms);
    require(!watch.queues_lost(std::nullopt, kStart + 1h), "running queues are not lost");
    require(!watch.queues_lost(stopped(kStart), kStart + 1h), "nor is a stop that is no suspend");
    require(!watch.queues_lost(suspend, kStart + 10s), "the first response was progress");
    require(watch.queues_lost(suspend, kStart + 10s + 10ms),
            "a suspend with no response for the bound is lost");
    watch.see_progress(0, kStart + 5s);
    require(watch.queues_lost(suspend, kStart + 11s), "an unchanged value is no progress");
    watch.see_progress(3, kStart + 5s);
    require(!watch.queues_lost(suspend, kStart + 11s) && watch.queues_lost(suspend, kStart + 15s),
            "a response during the suspend delays the loss by the bound");
    // A round that began during the suspend counts from its own start.
    watch.begin(kStart + 20s);
    require(!watch.queues_lost(suspend, kStart + 29s) && watch.queues_lost(suspend, kStart + 30s),
            "a new round has shown no progress since it began");

    // The grace of an aborted round runs while its owner joins.
    require(!watch.aborted(), "a round begins unaborted");
    watch.abort(kStart + 100s);
    require(watch.aborted(), "an aborted round");
    require(!watch.unjoinable(true, kStart + 130s - 1ms) && watch.unjoinable(true, kStart + 130s),
            "an owner that was joining at the abort has 30 s from the abort");
    watch.begin(kStart + 200s);
    require(!watch.aborted(), "the next round is not aborted");
    watch.abort(kStart + 300s);
    for (int second = 0; second <= 100; ++second) {
        require(!watch.unjoinable(false, kStart + 300s + std::chrono::seconds(second)),
                "an owner that does not join is not waited for");
    }
    require(!watch.unjoinable(true, kStart + 430s - 1ms) && watch.unjoinable(true, kStart + 430s),
            "an owner that joins late has 30 s from the last look before its join");
}
} // namespace

int main() {
    test_counts_and_stops();
    test_suspend_attribution();
    test_foreign_and_malformed_lines();
    test_split_reads();
    test_full_store();
    test_loss_rule();
    test_notices();
    test_round_watch();
    if (failures != 0) { return EXIT_FAILURE; }
    // Last, because it ends the process: the installed handler gets the message, and its status
    // is the test's.
    set_unrecoverable_failure_handler(&handle_failure);
    unrecoverable_failure("the cause");
}
