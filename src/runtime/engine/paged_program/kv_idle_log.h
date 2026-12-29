#pragma once

// The idle log (--kv-idle-log): every idle phase of every chat and everything that fills the KV
// pool, as JSON lines from which tools/debug/kv_idle/analyze_idle_log.py replays other idle times.
// That script's comment above COMMON is the binding list of records and fields.
//
// The log knows chats by number, never by content: a chat keeps its number while its state moves
// through VRAM, RAM and SSD. A state outside VRAM is recognized by its length and prefix hash, so
// the tiers need not carry the number. No text, token, client or request id is written.

#include "runtime/engine/idle_lane_policy.h"
#include "runtime/generation/record_log.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ninfer::runtime {

// A saved state: the first `tokens` tokens of a conversation, by the tiers' 128-bit prefix hash.
struct SavedPrefix {
    std::uint32_t tokens  = 0;
    std::uint64_t hash_lo = 0;
    std::uint64_t hash_hi = 0;

    friend bool operator==(const SavedPrefix&, const SavedPrefix&) = default;
};

struct SavedPrefixHasher {
    [[nodiscard]] std::size_t operator()(const SavedPrefix& prefix) const noexcept {
        return static_cast<std::size_t>(prefix.hash_lo ^ prefix.tokens);
    }
};

using SavedPrefixes = std::unordered_set<SavedPrefix, SavedPrefixHasher>;

enum class IdleLogEvent : std::uint8_t {
    Settings,
    Begin,
    Resize,
    Idle,
    Ending,
    Saved,
    Move,
    Forget,
    State,
    Stop,
};

// One line. `values` follow the event's field list in kv_idle_log.cpp; a negative one is unknown
// and left out.
struct IdleLogRecord {
    static constexpr std::size_t kValues = 15;

    IdleLogEvent event        = IdleLogEvent::State;
    std::int64_t seq          = 0;
    std::int64_t t_ms         = 0;
    std::int64_t free_extents = 0, cache_extents = 0, demand_extents = 0, free_pages = 0;
    std::array<std::int64_t, kValues> values{};
};

[[nodiscard]] std::string encode_idle_log_record(const IdleLogRecord& record);

using IdleRecordLog = RecordLog<IdleLogRecord, encode_idle_log_record, 2>;

// The KV pool after the event that a record describes. free_pages are those that no request
// reserves and no idle chat holds, whether or not the expert cache uses them.
struct IdleLogPool {
    std::int64_t free_extents   = 0; // extents the expert cache can hold
    std::int64_t cache_extents  = 0; // extents it holds
    std::int64_t demand_extents = 0;
    std::int64_t free_pages     = 0;
};

// Why an idle chat leaves VRAM: its idle time above or below the expert floor, or a request that
// needs its lane or its pages.
enum class MoveReason : std::uint8_t { Normal, Floor, Lane, Pages };
enum class MoveTarget : std::uint8_t { Ram, Ssd, Dropped };

// A state of a chat that leaves VRAM and the tier that holds a copy of it, if any does.
struct SavedState {
    SavedPrefix prefix;
    std::optional<MoveTarget> tier;
};

/**
 * Follows the chats on the executor thread and writes the log. Not thread-safe. A record that the
 * writer's queue cannot take is lost and counted; the numbering shows the gap. Lanes are the
 * executor's; `owner` identifies a running chat while it is suspended to RAM and has no lane.
 */
class KvIdleLog {
public:
    using Clock = std::chrono::steady_clock;

    struct Moment {
        Clock::time_point time;
        IdleLogPool pool;
    };

    struct Settings {
        IdleTimes times;
        std::int64_t floor_extents = 0, headroom_extents = 0;
        std::int64_t extent_tokens = 0, extents = 0, page_tokens = 0, pool_pages = 0;
        std::int64_t page_bytes = 0, state_bytes = 0;
        std::int64_t lanes = 0, ram_bytes = 0, disk_bytes = 0;
    };

    // A file of this size is renamed to `path`.1 at the next start, and a session that reaches it
    // ends with a stop record that says so: several weeks of use.
    static constexpr std::uint64_t kMaximumBytes = 64ULL << 20;

    // Opens the file as RecordLog does and writes the settings. The times of all records count from
    // `at`.
    KvIdleLog(const std::filesystem::path& path, const Settings& settings, const Moment& at,
              std::uint64_t max_bytes = kMaximumBytes);

    KvIdleLog(const KvIdleLog&)            = delete;
    KvIdleLog& operator=(const KvIdleLog&) = delete;

    enum class Source : std::uint8_t {
        Cold,    // computes its whole prompt
        Lane,    // continues the idle chat of its own lane
        Replace, // reuses the start of the state in its own lane, whose chat has moved away
        Fork,    // copied the start of another idle lane, which stays
        Ram,
        Ssd,
        SystemPrompt, // restored from a shared system prompt, which belongs to no chat
    };

    // A request that starts in a lane.
    struct Begin {
        std::uint32_t lane         = 0;
        Source source              = Source::Cold;
        std::uint32_t parent_lane  = 0; // Fork
        std::int64_t prompt_tokens = 0, reused_tokens = 0, reserved_pages = 0;
        bool disposable = false;
        // The length of the prompt's system prompt: other chats have states up to there too.
        std::int64_t system_tokens = 0;
        // The prompt's prefix of a length up to prompt_tokens; needed for Cold, Ram and Ssd.
        std::function<SavedPrefix(std::uint32_t tokens)> prefix;
        std::optional<Clock::time_point> arrived;
        std::optional<Clock::time_point> admitted;
        std::optional<Clock::time_point> restore_started;
    };

    void begin(const Moment& at, const Begin& request);
    // The reserved pages of the running chat of `lane` changed.
    void resize(const Moment& at, std::uint32_t lane, std::int64_t reserved_pages);
    void suspend(const Moment& at, std::uint32_t lane, std::uint64_t owner);
    void resume(const Moment& at, std::uint32_t lane, std::uint64_t owner,
                std::int64_t reserved_pages);

    struct Idle {
        std::int64_t tokens = 0, pages = 0;
        std::int64_t idle_tick = 0;
        bool disposable        = false;
    };

    // The running chat of `lane` stays there, idle.
    void idle(const Moment& at, std::uint32_t lane, const Idle& state);
    // The running chat of `lane`, or the suspended one of `owner`, ends without keeping its state.
    void end(const Moment& at, std::uint32_t lane);
    void end_suspended(const Moment& at, std::uint64_t owner);
    void ending(const Moment& at, std::uint32_t lane, ReplyEnding ending);
    void saved(const Moment& at, std::uint32_t lane, DiskPersistence persistence);

    // An attempt to move the idle chat of `lane` starts now or goes on. One by idle time supersedes
    // one for a request. An attempt for a request ends when a request starts, and when it is not
    // repeated for kStateInterval.
    void decide(Clock::time_point now, std::uint32_t lane, MoveReason reason);
    void move_failed(const Moment& at, std::uint32_t lane, MoveTarget target);
    // The idle chat of `lane` has left VRAM for `reason`, or for that of the timed attempt under
    // way. `states` are all those by which its copies can be found; the ones it shares with other
    // chats are passed over.
    void moved(const Moment& at, std::uint32_t lane, MoveReason reason,
               std::span<const SavedState> states);

    // Whether a state record is due or the rule's step has changed.
    [[nodiscard]] bool state_due(Clock::time_point now, ExpertFloor floor, bool demand) const;
    // Writes the state, and forgets the chats none of whose copies is among `held`.
    void state(const Moment& at, ExpertFloor floor, bool demand, std::int64_t waiting,
               const SavedPrefixes& held);
    // When the next state record is due: while a chat runs or is idle in VRAM.
    [[nodiscard]] std::optional<Clock::time_point> deadline() const;
    // The last record, unless the size limit has ended the session.
    void stop(const Moment& at);

    static constexpr std::chrono::seconds kStateInterval{10};
    static constexpr std::chrono::seconds kStepInterval{1}; // between records for a changed step

private:
    enum class Place : std::uint8_t { Running, Idle, Away };
    enum class StopReason : std::uint8_t { Server, Limit };

    struct Attempt {
        Clock::time_point decided;
        Clock::time_point repeated;
        MoveReason reason = MoveReason::Normal;
    };

    struct Chat {
        std::int64_t phase = 0;
        Place place        = Place::Running;
        Clock::time_point since; // of the present or last idle phase
        Idle state;
        ReplyEnding ending          = ReplyEnding::Text;
        DiskPersistence persistence = DiskPersistence::None;
        std::optional<Attempt> attempt;
        std::int64_t reserved_pages = 0;
        std::int64_t shared_tokens  = 0; // states up to this length can be another chat's
        // Per copy outside VRAM the states in it. The tiers name a copy by its longest state only,
        // so a copy is there while one of its states is held.
        std::vector<std::vector<SavedPrefix>> copies;
    };

    void write(const Moment& at, IdleLogEvent event, std::initializer_list<std::int64_t> values);
    [[nodiscard]] std::optional<std::int64_t> chat_in(std::uint32_t lane) const;
    // The chat that a state of `tokens` tokens, or the longest known one of the prompt, belongs to.
    [[nodiscard]] std::optional<std::int64_t> owner_of(const Begin& request,
                                                       std::optional<std::uint32_t> tokens) const;
    void write_idle(const Moment& at, std::int64_t number, std::int64_t lane);
    void write_move(const Moment& at, std::int64_t number, std::int64_t lane, MoveReason reason,
                    MoveTarget target, std::int64_t result);
    void finish(const Moment& at, std::int64_t number, std::int64_t lane);
    void forget(const Moment& at, std::int64_t number);
    void write_stop(const Moment& at, StopReason reason);

    Settings settings_;
    IdleRecordLog log_;
    Clock::time_point start_;
    bool ended_             = false; // a stop record was written, and none follows
    std::int64_t seq_       = 0;
    std::int64_t last_chat_ = 0;
    std::map<std::int64_t, Chat> chats_;                    // all but the forgotten
    std::array<std::int64_t, kMaximumConcurrency> lanes_{}; // the chat in each lane, or 0
    std::int64_t replaced_ = 0;                             // the last chat that left a lane
    std::unordered_map<std::uint64_t, std::int64_t> suspended_;
    Clock::time_point last_state_;
    std::optional<std::pair<ExpertFloor, bool>> step_;
};

} // namespace ninfer::runtime
