#include "runtime/engine/paged_program/kv_idle_log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <iostream>
#include <ranges>
#include <stdexcept>
#include <utility>

namespace ninfer::runtime {
namespace {

using Names = std::span<const char* const>;

constexpr std::array<const char*, 2> kBool{"false", "true"};
constexpr std::array<const char*, 5> kSources{"new", "vram", "ram", "ssd", "lost"};
constexpr std::array<const char*, 4> kEndings{"text", "tool", "limit", "cancelled"};
constexpr std::array<const char*, 3> kSaved{"none", "durable", "failed"};
constexpr std::array<const char*, 4> kReasons{"normal", "floor", "lane", "pages"};
constexpr std::array<const char*, 3> kTargets{"ram", "ssd", "dropped"};
constexpr std::array<const char*, 3> kResults{"done", "failed", "returned"};
constexpr std::array<const char*, 2> kStopReasons{"server", "limit"};
constexpr std::int64_t kNew = 0, kVram = 1, kRam = 2, kSsd = 3, kLost = 4;
constexpr std::int64_t kDone = 0, kFailed = 1, kReturned = 2;
constexpr std::int64_t kUnknown = -1;

// A record's field; one with names is written as one of them, or with kBool's as a boolean.
struct Field {
    const char* name;
    Names names{};
};

constexpr std::array kSettingsFields{
    Field{"wall_time_ms"},  Field{"idle_text_s"},   Field{"idle_tool_s"},
    Field{"idle_floor_s"},  Field{"floor_extents"}, Field{"headroom_extents"},
    Field{"extent_tokens"}, Field{"extents"},       Field{"page_tokens"},
    Field{"page_bytes"},    Field{"state_bytes"},   Field{"pool_pages"},
    Field{"lanes"},         Field{"ram_bytes"},     Field{"disk_bytes"}};
constexpr std::array kBeginFields{Field{"chat"},
                                  Field{"phase"},
                                  Field{"lane"},
                                  Field{"prompt_tokens"},
                                  Field{"reused_tokens"},
                                  Field{"arrived_ms"},
                                  Field{"reserved_pages"},
                                  Field{"source", kSources},
                                  Field{"copy_running", kBool},
                                  Field{"disposable", kBool},
                                  Field{"restored_bytes"},
                                  Field{"restore_us"},
                                  Field{"wait_us"},
                                  Field{"parent"},
                                  Field{"replaces"}};
constexpr std::array kResizeFields{Field{"chat"}, Field{"lane"}, Field{"reserved_pages"}};
constexpr std::array kIdleFields{Field{"chat"},      Field{"phase"},
                                 Field{"lane"},      Field{"tokens"},
                                 Field{"pages"},     Field{"disposable", kBool},
                                 Field{"idle_tick"}, Field{"saved", kSaved}};
constexpr std::array kEndingFields{Field{"chat"}, Field{"phase"}, Field{"ending", kEndings}};
constexpr std::array kSavedFields{Field{"chat"}, Field{"phase"}, Field{"saved", kSaved}};
constexpr std::array kMoveFields{Field{"chat"},
                                 Field{"phase"},
                                 Field{"lane"},
                                 Field{"idle_ms"},
                                 Field{"reason", kReasons},
                                 Field{"target", kTargets},
                                 Field{"bytes"},
                                 Field{"copy_us"},
                                 Field{"result", kResults}};
constexpr std::array kForgetFields{Field{"chat"}, Field{"phase"}, Field{"since_idle_ms"}};
constexpr std::array kStateFields{Field{"running"}, Field{"waiting"}};
constexpr std::array kStopFields{Field{"idle_chats"}, Field{"reason", kStopReasons}};

struct Schema {
    const char* type;
    std::span<const Field> fields;
};

Schema schema(IdleLogEvent event) {
    switch (event) {
    case IdleLogEvent::Settings:
        return {"settings", kSettingsFields};
    case IdleLogEvent::Begin:
        return {"begin", kBeginFields};
    case IdleLogEvent::Resize:
        return {"resize", kResizeFields};
    case IdleLogEvent::Idle:
        return {"idle", kIdleFields};
    case IdleLogEvent::Ending:
        return {"ending", kEndingFields};
    case IdleLogEvent::Saved:
        return {"saved", kSavedFields};
    case IdleLogEvent::Move:
        return {"move", kMoveFields};
    case IdleLogEvent::Forget:
        return {"forget", kForgetFields};
    case IdleLogEvent::State:
        return {"state", kStateFields};
    case IdleLogEvent::Stop:
        return {"stop", kStopFields};
    }
    throw std::logic_error("idle log: unknown event");
}

template <class Duration>
std::int64_t count(KvIdleLog::Clock::duration time) {
    return std::max<std::int64_t>(0, std::chrono::duration_cast<Duration>(time).count());
}

std::int64_t milliseconds(KvIdleLog::Clock::duration time) {
    return count<std::chrono::milliseconds>(time);
}

std::int64_t microseconds(KvIdleLog::Clock::duration time) {
    return count<std::chrono::microseconds>(time);
}

bool timed(MoveReason reason) {
    return reason == MoveReason::Normal || reason == MoveReason::Floor;
}

} // namespace

std::string encode_idle_log_record(const IdleLogRecord& record) {
    const auto [type, fields] = schema(record.event);
    nlohmann::ordered_json line{{"type", type},
                                {"seq", record.seq},
                                {"t_ms", record.t_ms},
                                {"free_extents", record.free_extents},
                                {"cache_extents", record.cache_extents},
                                {"demand_extents", record.demand_extents},
                                {"free_pages", record.free_pages}};
    for (std::size_t i = 0; i < fields.size(); ++i) {
        const std::int64_t value = record.values.at(i);
        const Field& field       = fields[i];
        if (value == kUnknown) { continue; }
        if (field.names.empty()) {
            line[field.name] = value;
        } else if (field.names.data() == kBool.data()) {
            line[field.name] = value != 0;
        } else {
            line[field.name] = field.names[static_cast<std::size_t>(value)];
        }
    }
    return line.dump();
}

KvIdleLog::KvIdleLog(const std::filesystem::path& path, const Settings& settings, const Moment& at,
                     std::uint64_t max_bytes)
    : settings_(settings), log_(path, "idle log", max_bytes), start_(at.time),
      last_state_(at.time) {
    write(at, IdleLogEvent::Settings,
          {std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
               .count(),
           settings.times.text.count(), settings.times.tool_call.count(),
           settings.times.below_floor.count(), settings.floor_extents, settings.headroom_extents,
           settings.extent_tokens, settings.extents, settings.page_tokens, settings.page_bytes,
           settings.state_bytes, settings.pool_pages, settings.lanes, settings.ram_bytes,
           settings.disk_bytes});
}

void KvIdleLog::write(const Moment& at, IdleLogEvent event,
                      std::initializer_list<std::int64_t> values) {
    if (ended_) { return; }
    IdleLogRecord record{.event          = event,
                         .seq            = ++seq_,
                         .t_ms           = milliseconds(at.time - start_),
                         .free_extents   = at.pool.free_extents,
                         .cache_extents  = at.pool.cache_extents,
                         .demand_extents = at.pool.demand_extents,
                         .free_pages     = at.pool.free_pages};
    record.values.fill(kUnknown);
    std::ranges::copy(values, record.values.begin());
    log_.submit(std::span(&record, 1));
    // The pool of this record holds for the stop after it.
    if (log_.full() && event != IdleLogEvent::Stop) { write_stop(at, StopReason::Limit); }
}

std::optional<std::int64_t> KvIdleLog::chat_in(std::uint32_t lane) const {
    const std::int64_t number = lanes_.at(lane);
    return number == 0 ? std::nullopt : std::optional(number);
}

std::optional<std::int64_t> KvIdleLog::owner_of(const Begin& request,
                                                std::optional<std::uint32_t> tokens) const {
    if (!request.prefix) { return std::nullopt; }
    std::optional<std::int64_t> best;
    std::pair<std::uint32_t, bool> best_rank{0, false};
    for (const auto& [number, chat] : chats_) {
        for (const SavedPrefix& prefix : std::views::join(chat.copies)) {
            if (std::int64_t{prefix.tokens} > request.prompt_tokens ||
                (tokens && prefix.tokens != *tokens) || request.prefix(prefix.tokens) != prefix) {
                continue;
            }
            // Of several chats with this state one that is away continues; then the youngest.
            const std::pair rank{prefix.tokens, chat.place == Place::Away};
            if (!best || rank >= best_rank) {
                best      = number;
                best_rank = rank;
            }
        }
    }
    return best;
}

void KvIdleLog::write_idle(const Moment& at, std::int64_t number, std::int64_t lane) {
    const Chat& chat = chats_.at(number);
    write(at, IdleLogEvent::Idle,
          {number, chat.phase, lane, chat.state.tokens, chat.state.pages,
           chat.state.disposable ? 1 : 0, chat.state.idle_tick,
           static_cast<std::int64_t>(chat.persistence)});
}

void KvIdleLog::write_move(const Moment& at, std::int64_t number, std::int64_t lane,
                           MoveReason reason, MoveTarget target, std::int64_t result) {
    Chat& chat                      = chats_.at(number);
    const Clock::time_point decided = chat.attempt ? chat.attempt->decided : at.time;
    const bool copied               = target != MoveTarget::Dropped;
    write(at, IdleLogEvent::Move,
          {number, chat.phase, lane, milliseconds(decided - chat.since),
           static_cast<std::int64_t>(reason), static_cast<std::int64_t>(target),
           copied ? settings_.state_bytes + chat.state.pages * settings_.page_bytes : 0,
           copied ? microseconds(at.time - decided) : 0, result});
    chat.attempt.reset();
}

void KvIdleLog::forget(const Moment& at, std::int64_t number) {
    const Chat& chat = chats_.at(number);
    write(at, IdleLogEvent::Forget, {number, chat.phase, milliseconds(at.time - chat.since)});
    chats_.erase(number);
}

void KvIdleLog::begin(const Moment& at, const Begin& request) {
    const auto lane = static_cast<std::int64_t>(request.lane);
    std::optional<std::int64_t> continued; // the chat this request goes on with
    std::int64_t parent = kUnknown, replaces = kUnknown;
    std::int64_t source = kNew;
    bool copy_running   = false;
    // A request that starts has given up its attempts elsewhere.
    for (auto& [number, chat] : chats_) {
        if (chat.attempt && !timed(chat.attempt->reason)) { chat.attempt.reset(); }
    }
    // Whether a timed copy of the idle chat was under way, which the request ends.
    const auto interrupt = [&](std::int64_t number, std::int64_t in_lane) {
        Chat& chat = chats_.at(number);
        if (!chat.attempt) { return; }
        copy_running = true;
        // This record comes before the request's own, so the pool is still without its pages.
        Moment before = at;
        before.pool.free_pages += request.reserved_pages;
        if (request.source == Source::Lane) { before.pool.free_pages -= chat.state.pages; }
        write_move(before, number, in_lane, chat.attempt->reason, MoveTarget::Ram, kReturned);
    };
    switch (request.source) {
    case Source::Lane:
        continued = chat_in(request.lane);
        source    = kVram;
        if (continued) { interrupt(*continued, lane); }
        break;
    case Source::Replace:
        // moved() has emptied the lane; its chat is the last one that left it.
        if (replaced_ != 0) { replaces = replaced_; }
        source = kVram;
        break;
    case Source::Fork:
        parent = chat_in(request.parent_lane).value_or(kUnknown);
        source = kVram;
        if (parent != kUnknown) { interrupt(parent, request.parent_lane); }
        break;
    case Source::Ram:
    case Source::Ssd: {
        const auto found = owner_of(request, static_cast<std::uint32_t>(request.reused_tokens));
        // A state from an earlier session, or a shared system prompt, belongs to no known chat.
        if (!found) { break; }
        source = request.source == Source::Ram ? kRam : kSsd;
        if (request.disposable || chats_.at(*found).place != Place::Away) {
            parent = *found;
        } else {
            continued = found;
        }
        break;
    }
    case Source::SystemPrompt:
        break;
    case Source::Cold: {
        const auto found = owner_of(request, std::nullopt);
        if (found && !request.disposable && chats_.at(*found).place == Place::Away) {
            continued = found;
            source    = kLost;
        }
        break;
    }
    }
    if (!continued && parent == kUnknown && replaces == kUnknown) { source = kNew; }
    const std::int64_t number = continued ? *continued : ++last_chat_;
    Chat& chat                = chats_[number];
    chat.place                = Place::Running;
    chat.reserved_pages       = request.reserved_pages;
    chat.shared_tokens        = std::max(chat.shared_tokens, request.system_tokens);
    if (parent != kUnknown || replaces != kUnknown) {
        chat.shared_tokens = std::max(chat.shared_tokens, request.reused_tokens);
    }
    lanes_.at(request.lane) = number;

    const auto since_start = [&](const std::optional<Clock::time_point>& time) {
        return time ? milliseconds(*time - start_) : kUnknown;
    };
    const auto until_now = [&](const std::optional<Clock::time_point>& time) {
        return time ? microseconds(at.time - *time) : kUnknown;
    };
    const bool restored = source == kRam || source == kSsd;
    const std::int64_t restored_pages =
        (request.reused_tokens + settings_.page_tokens - 1) / settings_.page_tokens;
    write(at, IdleLogEvent::Begin,
          {number, chat.phase, lane, request.prompt_tokens, request.reused_tokens,
           since_start(request.arrived), request.reserved_pages, source, copy_running ? 1 : 0,
           request.disposable ? 1 : 0,
           restored ? settings_.state_bytes + restored_pages * settings_.page_bytes : kUnknown,
           restored ? until_now(request.restore_started) : kUnknown,
           restored ? until_now(request.admitted) : kUnknown, parent, replaces});
    if (request.source == Source::Fork && parent != kUnknown) {
        // Reading the parent restarted its idle time.
        Chat& read = chats_.at(parent);
        ++read.phase;
        read.since = at.time;
        write_idle(at, parent, request.parent_lane);
    }
}

void KvIdleLog::resize(const Moment& at, std::uint32_t lane, std::int64_t reserved_pages) {
    const auto number = chat_in(lane);
    if (!number) { return; }
    Chat& chat = chats_.at(*number);
    if (chat.place != Place::Running || chat.reserved_pages == reserved_pages) { return; }
    chat.reserved_pages = reserved_pages;
    write(at, IdleLogEvent::Resize, {*number, static_cast<std::int64_t>(lane), reserved_pages});
}

void KvIdleLog::suspend(const Moment& at, std::uint32_t lane, std::uint64_t owner) {
    const auto number = chat_in(lane);
    if (!number) { return; }
    resize(at, lane, 0);
    suspended_[owner] = *number;
    lanes_.at(lane)   = 0;
}

void KvIdleLog::resume(const Moment& at, std::uint32_t lane, std::uint64_t owner,
                       std::int64_t reserved_pages) {
    const auto found = suspended_.find(owner);
    if (found == suspended_.end()) { return; }
    lanes_.at(lane) = found->second;
    suspended_.erase(found);
    resize(at, lane, reserved_pages);
}

void KvIdleLog::idle(const Moment& at, std::uint32_t lane, const Idle& state) {
    const auto number = chat_in(lane);
    if (!number) { return; }
    Chat& chat       = chats_.at(*number);
    chat.place       = Place::Idle;
    chat.since       = at.time;
    chat.state       = state;
    chat.ending      = ReplyEnding::Text;
    chat.persistence = DiskPersistence::None;
    ++chat.phase;
    write_idle(at, *number, lane);
}

void KvIdleLog::finish(const Moment& at, std::int64_t number, std::int64_t lane) {
    Chat& chat       = chats_.at(number);
    chat.place       = Place::Away;
    chat.since       = at.time;
    chat.state       = {};
    chat.persistence = DiskPersistence::None;
    ++chat.phase;
    write_idle(at, number, lane);
    // An older copy may still continue it.
    if (chat.copies.empty()) { chats_.erase(number); }
}

void KvIdleLog::end(const Moment& at, std::uint32_t lane) {
    const auto number = chat_in(lane);
    if (!number) { return; }
    lanes_.at(lane) = 0;
    finish(at, *number, lane);
}

void KvIdleLog::end_suspended(const Moment& at, std::uint64_t owner) {
    const auto found = suspended_.find(owner);
    if (found == suspended_.end()) { return; }
    const std::int64_t number = found->second;
    suspended_.erase(found);
    finish(at, number, kUnknown);
}

void KvIdleLog::ending(const Moment& at, std::uint32_t lane, ReplyEnding ending) {
    const auto number = chat_in(lane);
    if (!number) { return; }
    Chat& chat = chats_.at(*number);
    if (chat.place != Place::Idle || chat.ending == ending) { return; }
    chat.ending = ending;
    write(at, IdleLogEvent::Ending, {*number, chat.phase, static_cast<std::int64_t>(ending)});
}

void KvIdleLog::saved(const Moment& at, std::uint32_t lane, DiskPersistence persistence) {
    const auto number = chat_in(lane);
    if (!number || chats_.at(*number).place != Place::Idle) { return; }
    Chat& chat = chats_.at(*number);
    if (chat.persistence == persistence) { return; }
    chat.persistence = persistence;
    write(at, IdleLogEvent::Saved, {*number, chat.phase, static_cast<std::int64_t>(persistence)});
}

void KvIdleLog::decide(Clock::time_point now, std::uint32_t lane, MoveReason reason) {
    const auto number = chat_in(lane);
    if (!number || chats_.at(*number).place != Place::Idle) { return; }
    auto& attempt      = chats_.at(*number).attempt;
    const bool goes_on = attempt && (timed(attempt->reason) ||
                                     (!timed(reason) && now - attempt->repeated < kStateInterval));
    if (!goes_on) { attempt = Attempt{.decided = now, .repeated = now, .reason = reason}; }
    attempt->repeated = now;
}

void KvIdleLog::move_failed(const Moment& at, std::uint32_t lane, MoveTarget target) {
    const auto number = chat_in(lane);
    if (!number || !chats_.at(*number).attempt) { return; }
    write_move(at, *number, lane, chats_.at(*number).attempt->reason, target, kFailed);
}

void KvIdleLog::moved(const Moment& at, std::uint32_t lane, MoveReason reason,
                      std::span<const SavedState> states) {
    const auto number = chat_in(lane);
    if (!number) { return; }
    Chat& chat = chats_.at(*number);
    if (chat.attempt && timed(chat.attempt->reason)) { reason = chat.attempt->reason; }
    MoveTarget target = MoveTarget::Dropped;
    std::vector<SavedPrefix> copy;
    for (const SavedState& state : states) {
        if (std::int64_t{state.prefix.tokens} <= chat.shared_tokens) { continue; }
        // The tiers are in the order in which a request looks for a copy.
        if (state.tier) { target = std::min(target, *state.tier); }
        copy.push_back(state.prefix);
    }
    if (target != MoveTarget::Dropped &&
        std::ranges::find(chat.copies, copy) == chat.copies.end()) {
        chat.copies.push_back(std::move(copy));
    }
    write_move(at, *number, lane, reason, target, kDone);
    lanes_.at(lane) = 0;
    replaced_       = *number;
    chat.place      = Place::Away;
    if (chat.copies.empty()) { forget(at, *number); }
}

bool KvIdleLog::state_due(Clock::time_point now, ExpertFloor floor, bool demand) const {
    const auto wake = deadline();
    return wake && (now >= *wake ||
                    (now >= last_state_ + kStepInterval && step_ != std::pair(floor, demand)));
}

void KvIdleLog::state(const Moment& at, ExpertFloor floor, bool demand, std::int64_t waiting,
                      const SavedPrefixes& held) {
    std::vector<std::int64_t> gone;
    std::int64_t running = 0;
    for (auto& [number, chat] : chats_) {
        running += chat.place == Place::Running && chat.reserved_pages > 0 ? 1 : 0;
        std::erase_if(chat.copies, [&](const std::vector<SavedPrefix>& copy) {
            return std::ranges::none_of(
                copy, [&](const SavedPrefix& prefix) { return held.contains(prefix); });
        });
        if (chat.place == Place::Away && chat.copies.empty()) { gone.push_back(number); }
    }
    for (const std::int64_t number : gone) { forget(at, number); }
    write(at, IdleLogEvent::State, {running, waiting});
    last_state_ = at.time;
    step_       = std::pair(floor, demand);
}

std::optional<KvIdleLog::Clock::time_point> KvIdleLog::deadline() const {
    if (ended_) { return std::nullopt; }
    const bool resident = std::ranges::any_of(
        chats_, [](const auto& entry) { return entry.second.place != Place::Away; });
    return resident ? std::optional(last_state_ + kStateInterval) : std::nullopt;
}

void KvIdleLog::write_stop(const Moment& at, StopReason reason) {
    if (ended_) { return; }
    const auto idle = std::ranges::count_if(
        chats_, [](const auto& entry) { return entry.second.place != Place::Running; });
    write(at, IdleLogEvent::Stop, {idle, static_cast<std::int64_t>(reason)});
    ended_ = true;
    if (reason == StopReason::Limit) {
        std::clog << "idle log: the session has reached its size limit and ends\n";
    }
}

void KvIdleLog::stop(const Moment& at) { write_stop(at, StopReason::Server); }

} // namespace ninfer::runtime
