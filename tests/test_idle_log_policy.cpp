// Runs the server's idle rules over tests/fixtures/kv_idle/policy_events.jsonl, an invented idle
// log whose move records are the expected decisions. test_analyze_idle_log.py replays the same file
// with tools/debug/kv_idle/analyze_idle_log.py, so neither side can change its rules alone.

#include "nlohmann/json.hpp"
#include "runtime/engine/idle_lane_policy.h"

#include <chrono>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Json   = nlohmann::json;
using Policy = ninfer::runtime::IdleLanePolicy;
using ninfer::runtime::DiskPersistence;
using ninfer::runtime::ExpertFloor;
using ninfer::runtime::ReplyEnding;
using ninfer::runtime::RetainedLane;
using Milliseconds = std::chrono::milliseconds;

Policy::Clock::time_point at(std::int64_t ms) {
    return Policy::Clock::time_point{} + Milliseconds(ms);
}

std::chrono::seconds seconds(const Json& settings, const char* name) {
    return std::chrono::seconds(settings.at(name).get<std::int64_t>());
}

DiskPersistence persistence(const std::string& saved) {
    if (saved == "durable") { return DiskPersistence::Durable; }
    if (saved == "failed") { return DiskPersistence::Failed; }
    return DiskPersistence::None;
}

// One session. The numbers of idle chats serve as lanes.
class Server {
public:
    explicit Server(const std::vector<Json>& events)
        : events_(events), settings_(events.front()),
          policy_({.text        = seconds(settings_, "idle_text_s"),
                   .tool_call   = seconds(settings_, "idle_tool_s"),
                   .below_floor = seconds(settings_, "idle_floor_s")}) {}

    void run() {
        for (std::size_t i = 1; i < events_.size(); ++i) {
            const Json& event      = events_[i];
            const auto time        = event.at("t_ms").get<std::int64_t>();
            const std::string type = event.at("type");
            const bool timed =
                type == "move" && (event.at("reason") == "normal" || event.at("reason") == "floor");
            // The pool of the previous record is in force up to this one. A move without a copy
            // is recorded at its decision, which therefore belongs to this interval.
            for (std::int64_t t = events_[i - 1].at("t_ms"); t < time; ++t) { poll(t); }
            if (timed && !copy_) { poll(time); }
            if (timed) {
                finish(event);
            } else {
                apply(type, event);
            }
        }
        require(!copy_, "the policy moves a chat that the log does not move");
    }

private:
    struct Decision {
        std::uint32_t chat;
        std::int64_t time;
        std::string reason;
    };

    // One boundary of the executor, which starts at most one copy at a time.
    void poll(std::int64_t time) {
        if (copy_) { return; }
        const std::int64_t free = pool_->at("free_extents");
        const auto floor  = ninfer::runtime::expert_floor(free, settings_.at("floor_extents"));
        const bool needed = ninfer::runtime::idle_eviction_needed(free, pool_->at("demand_extents"),
                                                                  settings_.at("headroom_extents"));
        const auto due    = policy_.due(at(time), needed, floor);
        if (!due) { return; }
        copy_ = Decision{.chat   = due->lane,
                         .time   = time,
                         .reason = floor == ExpertFloor::Below ? "floor" : "normal"};
        policy_.await_capture(due->lane, at(time));
    }

    void finish(const Json& move) {
        const std::uint32_t chat = move.at("chat");
        const std::int64_t time  = since_.at(chat) + move.at("idle_ms").get<std::int64_t>();
        require(copy_ && copy_->chat == chat && copy_->time == time &&
                    copy_->reason == move.at("reason").get<std::string>(),
                "the policy does not decide the move of chat " + std::to_string(chat) + " at " +
                    std::to_string(time) + " ms");
        copy_.reset();
        if (move.at("result") == "failed") {
            policy_.retry(chat, at(move.at("t_ms")));
        } else {
            leave(chat); // a chat that returned begins in the next record
        }
        pool_ = &move;
    }

    void apply(const std::string& type, const Json& event) {
        pool_ = &event;
        if (type == "idle") {
            const std::uint32_t chat = event.at("chat");
            const std::int64_t time  = event.at("t_ms");
            since_[chat]             = time;
            retained_[chat]          = RetainedLane{.disposable  = event.at("disposable"),
                                                    .tokens      = event.at("tokens"),
                                                    .persistence = persistence(event.at("saved")),
                                                    .idle_tick   = event.at("idle_tick"),
                                                    .lane        = chat};
            // A fork that read the chat restarts its idle time and keeps its ending.
            const ReplyEnding kept = policy_.ending(chat);
            policy_.activity(chat);
            policy_.idle(chat, event.at("disposable"), at(time), kept);
        } else if (type == "ending") {
            policy_.set_ending(event.at("chat"), event.at("ending") == "tool"
                                                     ? ReplyEnding::ToolCall
                                                     : ReplyEnding::Text);
        } else if (type == "saved") {
            retained_.at(event.at("chat")).persistence = persistence(event.at("saved"));
        } else if (type == "begin") {
            leave(event.at("chat"));
        } else if (type == "move") {
            const std::uint32_t chat = event.at("chat");
            for (const auto& [other, lane] : retained_) {
                require(other == chat ||
                            ninfer::runtime::retained_lane_precedes(retained_.at(chat), lane),
                        "chat " + std::to_string(other) + " leaves for a request before chat " +
                            std::to_string(chat));
            }
            leave(chat);
        }
    }

    void leave(std::uint32_t chat) {
        if (retained_.erase(chat) != 0) { policy_.activity(chat); }
    }

    static void require(bool value, const std::string& message) {
        if (!value) { throw std::runtime_error(message); }
    }

    const std::vector<Json>& events_;
    const Json& settings_;
    const Json* pool_ = &settings_; // the record whose pool state is in force
    Policy policy_;
    std::optional<Decision> copy_;
    std::map<std::uint32_t, std::int64_t> since_;
    std::map<std::uint32_t, RetainedLane> retained_;
};

std::vector<std::vector<Json>> sessions(const std::string& path) {
    std::ifstream file(path);
    if (!file) { throw std::runtime_error("cannot open " + path); }
    std::vector<std::vector<Json>> result;
    for (std::string line; std::getline(file, line);) {
        Json record = Json::parse(line);
        if (record.at("type") == "session") {
            result.emplace_back();
        } else {
            result.at(result.size() - 1).push_back(std::move(record));
        }
    }
    return result;
}

} // namespace

int main() {
    int failures      = 0;
    std::size_t count = 0;
    try {
        for (const auto& events :
             sessions(NINFER_SOURCE_DIR "/tests/fixtures/kv_idle/policy_events.jsonl")) {
            ++count;
            try {
                Server(events).run();
            } catch (const std::exception& error) {
                std::cerr << "session " << count << ": " << error.what() << '\n';
                ++failures;
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    if (count == 0) {
        std::cerr << "the event file holds no session\n";
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
