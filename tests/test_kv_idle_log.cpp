// The server's idle log (runtime/engine/paged_program/kv_idle_log.h): plays the lives of several
// chats over a small pool, checks how the log names and numbers them, and has the evaluation script
// read the file, which verifies the numbering, every field and the pages of every line.

#include "runtime/engine/paged_program/kv_idle_log.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace {

using namespace std::chrono_literals;
using nlohmann::json;
using ninfer::runtime::DiskPersistence;
using ninfer::runtime::ExpertFloor;
using ninfer::runtime::KvIdleLog;
using ninfer::runtime::MoveReason;
using ninfer::runtime::MoveTarget;
using ninfer::runtime::ReplyEnding;
using ninfer::runtime::SavedPrefix;
using ninfer::runtime::SavedState;
using Source = KvIdleLog::Source;

constexpr std::int64_t kPool = 400, kPageTokens = 64, kExtentPages = 100;

void check(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

// A prompt of `tokens` tokens that shares its first `shared` ones with every other prompt.
struct Prompt {
    std::uint64_t conversation = 0;
    std::uint32_t tokens       = 0;
    std::uint32_t shared       = 1;

    [[nodiscard]] SavedPrefix prefix(std::uint32_t length) const {
        return {length, length, length <= shared ? 0 : conversation};
    }
};

// The pages in use per lane; suspended requests hold none.
struct Pool {
    std::map<std::uint32_t, std::int64_t> pages;
    KvIdleLog::Clock::time_point now{};

    [[nodiscard]] KvIdleLog::Moment at() const {
        std::int64_t free = kPool;
        for (const auto& [lane, count] : pages) { free -= count; }
        return {now, {free / kExtentPages, free / kExtentPages, 2, free}};
    }
};

// A server's calls to the log.
struct Traffic {
    explicit Traffic(const std::filesystem::path& path,
                     std::uint64_t max_bytes = KvIdleLog::kMaximumBytes)
        : log(path,
              {.times            = {.text = 30s, .tool_call = 60s, .below_floor = 15s},
               .floor_extents    = 1,
               .headroom_extents = 0,
               .extent_tokens    = kExtentPages * kPageTokens,
               .extents          = kPool / kExtentPages,
               .page_tokens      = kPageTokens,
               .pool_pages       = kPool,
               .page_bytes       = 1000,
               .state_bytes      = 500,
               .lanes            = 4,
               .ram_bytes        = 1 << 20,
               .disk_bytes       = 0},
              pool.at(), max_bytes) {}

    void begin(std::uint32_t lane, Source source, const Prompt& prompt, std::int64_t reused,
               std::int64_t pages, bool disposable = false, std::uint32_t parent = 0) {
        pool.pages[lane] = pages;
        log.begin(pool.at(), {.lane           = lane,
                              .source         = source,
                              .parent_lane    = parent,
                              .prompt_tokens  = prompt.tokens,
                              .reused_tokens  = reused,
                              .reserved_pages = pages,
                              .disposable     = disposable,
                              .system_tokens  = prompt.shared,
                              .prefix   = [prompt](std::uint32_t n) { return prompt.prefix(n); },
                              .arrived  = pool.now - 20ms,
                              .admitted = pool.now - 10ms,
                              .restore_started = pool.now - 5ms});
    }

    void rest(std::uint32_t lane, std::int64_t tokens) {
        const std::int64_t pages = (tokens + kPageTokens - 1) / kPageTokens;
        pool.pages[lane]         = pages;
        log.idle(pool.at(), lane, {.tokens = tokens, .pages = pages, .idle_tick = ++tick});
    }

    void leave(std::uint32_t lane, MoveReason reason, const std::vector<SavedState>& states) {
        pool.pages.erase(lane);
        log.moved(pool.at(), lane, reason, states);
    }

    void wait(std::chrono::milliseconds time) {
        for (const auto end = pool.now + time; pool.now < end;) {
            pool.now += std::min(
                1000ms, std::chrono::duration_cast<std::chrono::milliseconds>(end - pool.now));
            if (log.state_due(pool.now, ExpertFloor::Met, true)) {
                log.state(pool.at(), ExpertFloor::Met, true, 0, held);
            }
        }
    }

    Pool pool;
    KvIdleLog log;
    ninfer::runtime::SavedPrefixes held;
    std::int64_t tick = 0;
};

void play(const std::filesystem::path& path) {
    Traffic t(path);
    auto& pool = t.pool;
    auto& log  = t.log;
    auto& held = t.held;

    // Chat 1 waits for a tool, returns to its lane, grows, and rests again.
    t.begin(0, Source::Cold, Prompt{1, 1000}, 0, 30);
    t.wait(500ms);
    log.resize(pool.at(), 0, 30); // unchanged: no record
    pool.pages[0] = 40;
    log.resize(pool.at(), 0, 40);
    t.rest(0, 1500);
    log.ending(pool.at(), 0, ReplyEnding::ToolCall);
    t.wait(2s);
    log.decide(pool.now, 0, MoveReason::Floor); // its copy is still running when it returns
    t.begin(0, Source::Lane, {}, 1500, 50);
    t.wait(500ms);
    t.rest(0, 2000);
    log.ending(pool.at(), 0, ReplyEnding::Text); // the default: no record

    // Chat 2 rests as well. Chat 1 leaves for RAM after its time and returns from there.
    t.begin(1, Source::Cold, Prompt{2, 600}, 0, 20);
    t.wait(300ms);
    t.rest(1, 700);
    t.wait(29700ms);
    log.decide(pool.now, 0, MoveReason::Normal);
    pool.now += 25ms;
    held.insert(Prompt{1, 2000}.prefix(2000));
    t.leave(0, MoveReason::Lane, {{Prompt{1, 2000}.prefix(2000), MoveTarget::Ram}});
    t.wait(3s);
    held.clear();
    t.begin(2, Source::Ram, Prompt{1, 2400}, 2000, 45);

    // A disposable request reads chat 2 while its copy runs, which ends the copy.
    log.decide(pool.now, 1, MoveReason::Normal);
    pool.now += 5ms;
    t.begin(3, Source::Fork, {}, 700, 15, true, 1);
    t.wait(200ms);
    pool.pages.erase(3);
    log.end(pool.at(), 3);

    // Chat 1 is suspended to RAM while it runs, resumes in another lane and ends without a state.
    pool.pages.erase(2);
    log.suspend(pool.at(), 2, 77);
    t.wait(1s);
    pool.pages[0] = 45;
    log.resume(pool.at(), 0, 77, 45);
    t.wait(200ms);
    pool.pages.erase(0);
    log.end(pool.at(), 0);

    // Another conversation takes chat 2's lane over with their common start. Chat 2 goes to the SSD
    // after its first save failed.
    log.saved(pool.at(), 1, DiskPersistence::Failed);
    log.decide(pool.now, 1, MoveReason::Pages);
    pool.now += 2ms;
    const SavedPrefix second = Prompt{2, 700, 100}.prefix(700);
    held.insert(second);
    t.leave(1, MoveReason::Lane, {{second, MoveTarget::Ssd}});
    t.begin(1, Source::Replace, {}, 99, 25);
    t.wait(200ms);
    t.rest(1, 1200);

    // Chat 2 is lost: the request that goes on with it computes its whole prompt.
    held.erase(second);
    t.begin(0, Source::Cold, Prompt{2, 900, 100}, 0, 20);
    t.wait(11s);
    t.rest(0, 950);
    // It leaves for a request that needs pages, is saved nowhere, and is forgotten at once.
    t.leave(0, MoveReason::Pages, {{Prompt{2, 950, 100}.prefix(950), std::nullopt}});
    // A copy from an earlier session belongs to nobody.
    t.begin(0, Source::Ssd, Prompt{9, 640}, 512, 12);
    t.wait(100ms);
    t.rest(0, 640);

    // The youngest chat leaves for RAM, whose copy is evicted later.
    const SavedPrefix third = Prompt{9, 640}.prefix(640);
    held.insert(third);
    t.leave(0, MoveReason::Pages, {{third, MoveTarget::Ram}});
    t.wait(1s);
    held.erase(third);
    t.wait(12s);
    log.stop(pool.at());
}

// Copies that several chats can read: a common system prompt of 100 tokens, and old copies of a
// chat that went on. Each request must keep its own chat's number.
void play_copies(const std::filesystem::path& path) {
    Traffic t(path);
    const auto first = [](std::uint32_t tokens) { return Prompt{1, tokens, 100}; };
    const auto state = [](const Prompt& prompt, std::uint32_t tokens,
                          std::optional<MoveTarget> tier = std::nullopt) {
        return SavedState{prompt.prefix(tokens), tier};
    };
    // Chat 1 leaves for the SSD. The tiers name its copy by the longest state only; the copy also
    // holds the states at 250 tokens and at the end of the system prompt.
    t.begin(0, Source::Cold, first(300), 0, 10);
    t.wait(1s);
    t.rest(0, 350);
    t.held = {first(350).prefix(350), first(350).prefix(100)};
    t.leave(0, MoveReason::Pages,
            {state(first(350), 350, MoveTarget::Ssd), state(first(350), 250),
             state(first(350), 100, MoveTarget::Ram)});
    // Chats 2 and 3 start from the system prompt: its own entry, and the state in chat 1's copy.
    t.begin(1, Source::SystemPrompt, Prompt{2, 200, 100}, 100, 5);
    t.begin(2, Source::Ssd, Prompt{3, 200, 100}, 100, 5);
    t.wait(11s);
    t.rest(1, 220);
    t.rest(2, 220);
    // Chat 1 returns and rests in VRAM, while its old copy stays. Another request reads that.
    t.begin(0, Source::Ssd, first(400), 350, 10);
    t.wait(11s);
    t.rest(0, 500);
    t.begin(3, Source::Ssd, first(260), 250, 6);
    t.wait(1s);
    t.pool.pages.erase(3);
    t.log.end(t.pool.at(), 3);
    // Chat 1 leaves again with a newer copy and goes on from the old one, after an edit.
    t.held.insert(first(500).prefix(500));
    t.leave(0, MoveReason::Pages, {state(first(500), 500, MoveTarget::Ram)});
    t.wait(11s);
    t.begin(0, Source::Ssd, first(280), 250, 6);
    t.wait(1s);
    t.rest(0, 300);
    // A request takes chat 2's pages while its timed copy runs: the timer decided.
    t.log.decide(t.pool.now, 1, MoveReason::Normal);
    t.wait(1s);
    t.log.decide(t.pool.now, 1, MoveReason::Pages);
    t.held.insert(Prompt{2, 220, 100}.prefix(220));
    t.leave(1, MoveReason::Pages, {state(Prompt{2, 220, 100}, 220, MoveTarget::Ram)});
    // A request wants chat 3's pages and goes elsewhere. The next one that does starts anew.
    t.log.decide(t.pool.now, 2, MoveReason::Pages);
    t.wait(1s);
    t.begin(1, Source::Cold, Prompt{4, 100}, 0, 4);
    t.wait(1s);
    t.log.decide(t.pool.now, 2, MoveReason::Pages);
    t.wait(1s);
    t.held.insert(Prompt{3, 220, 100}.prefix(220));
    t.leave(2, MoveReason::Pages, {state(Prompt{3, 220, 100}, 220, MoveTarget::Ram)});
    t.log.stop(t.pool.at());
}

std::vector<json> read_lines(const std::filesystem::path& path) {
    std::ifstream file(path);
    std::vector<json> lines;
    for (std::string line; std::getline(file, line);) { lines.push_back(json::parse(line)); }
    return lines;
}

void check_records(const std::vector<json>& lines) {
    std::map<std::string, std::vector<json>> by_type;
    for (const json& line : lines) { by_type[line.at("type")].push_back(line); }
    const auto& begins = by_type.at("begin");
    const auto expect  = [&](std::size_t index, std::int64_t chat, std::int64_t phase,
                             const char* source) {
        const json& line = begins.at(index);
        check(line.at("chat") == chat && line.at("phase") == phase && line.at("source") == source,
              "begin " + std::to_string(index) + ": " + line.dump());
    };
    check(begins.size() == 8, "begin records: " + std::to_string(begins.size()));
    expect(0, 1, 0, "new");
    expect(1, 1, 1, "vram");
    expect(2, 2, 0, "new");
    expect(3, 1, 2, "ram");
    expect(4, 3, 0, "vram");
    expect(5, 4, 0, "vram");
    expect(6, 2, 2, "lost");
    expect(7, 5, 0, "new");
    check(begins[3].at("restored_bytes") == 500 + 32 * 1000 && begins[3].at("restore_us") == 5000 &&
              begins[3].at("wait_us") == 10000,
          "what a restore cost");
    check(begins[4].at("parent") == 2 && begins[4].at("copy_running") == true &&
              begins[4].at("disposable") == true,
          "a fork names its parent and the copy it ended");
    check(begins[5].at("replaces") == 2 && !begins[5].contains("parent"),
          "a new chat names the one whose lane it takes");
    check(begins[7].at("reused_tokens") == 512 && !begins[7].contains("restore_us"),
          "a state of an earlier session is reused by a new chat");

    const auto& moves = by_type.at("move");
    const std::vector<std::vector<std::string>> expected{
        {"floor", "ram", "returned"}, {"normal", "ram", "done"},    {"normal", "ram", "returned"},
        {"lane", "ssd", "done"},      {"pages", "dropped", "done"}, {"pages", "ram", "done"}};
    check(moves.size() == expected.size(), "move records: " + std::to_string(moves.size()));
    for (std::size_t i = 0; i < moves.size(); ++i) {
        check(moves[i].at("reason") == expected[i][0] && moves[i].at("target") == expected[i][1] &&
                  moves[i].at("result") == expected[i][2],
              "move " + std::to_string(i) + ": " + moves[i].dump());
    }
    check(moves[1].at("idle_ms") == 30000 && moves[1].at("copy_us") == 25000 &&
              moves[1].at("bytes") == 500 + 32 * 1000,
          "a move counts to its decision: " + moves[1].dump());
    check(by_type.at("ending").size() == 1 && by_type.at("ending")[0].at("ending") == "tool",
          "only an ending other than text is written");
    check(by_type.at("forget").size() == 3,
          "a dropped state, an evicted one and a chat that ended without one are forgotten");
    check(by_type.at("saved").size() == 1 && by_type.at("saved")[0].at("saved") == "failed",
          "a failed save is written");
    check(by_type.at("stop")[0].at("reason") == "server", "the server's own stop");
    check(lines.back().at("type") == "drops" && lines.back().at("count") == 0, "no record lost");
}

void check_copies(const std::vector<json>& lines) {
    std::vector<json> begins, moves;
    for (const json& line : lines) {
        if (line.at("type") == "begin") { begins.push_back(line); }
        if (line.at("type") == "move") { moves.push_back(line); }
    }
    const auto expect = [&](std::size_t index, std::int64_t chat, const char* source,
                            std::int64_t parent) {
        const json& line = begins.at(index);
        check(line.at("chat") == chat && line.at("source") == source &&
                  line.value("parent", std::int64_t{0}) == parent,
              "begin of a copy " + std::to_string(index) + ": " + line.dump());
    };
    check(begins.size() == 7, "begin records of copies");
    expect(0, 1, "new", 0);
    expect(1, 2, "new", 0);
    expect(2, 3, "new", 0);
    expect(3, 1, "ssd", 0);
    expect(4, 4, "ssd", 1);
    expect(5, 1, "ssd", 0);
    expect(6, 5, "new", 0);
    check(moves.size() == 4 && moves[0].at("target") == "ssd" && moves[1].at("target") == "ram",
          "a shared state does not decide where a chat went");
    check(moves[2].at("reason") == "normal" && moves[2].at("copy_us") == 1000000,
          "a timed move that a request overtakes: " + moves[2].dump());
    check(moves[3].at("reason") == "pages" && moves[3].at("copy_us") == 1000000,
          "a move for a second request: " + moves[3].dump());
}

void check_script(const std::filesystem::path& path) {
    const std::string command = std::string(NINFER_PYTHON_EXECUTABLE) +
                                " " NINFER_SOURCE_DIR
                                "/tools/debug/kv_idle/analyze_idle_log.py report " +
                                path.string() + " > /dev/null";
    // NOLINTNEXTLINE(cert-env33-c): a fixed command over a path this test made.
    check(std::system(command.c_str()) == 0, "the evaluation script refuses the log");
}

// A session that reaches the size limit ends with a stop record that says so, whatever happens
// afterwards, and the next start renames the file. A second writer is refused under the log's name.
void test_size_limit(const std::filesystem::path& path) {
    constexpr std::uint64_t kBytes = 4096;
    auto older                     = path;
    older += ".1";
    {
        Traffic t(path, kBytes);
        bool refused = false;
        try {
            const ninfer::runtime::IdleRecordLog second(path, "idle log", kBytes);
        } catch (const std::exception& error) {
            refused = std::string(error.what()).starts_with("idle log '");
        }
        check(refused, "a second writer of one file");
        t.begin(0, Source::Cold, Prompt{1, 100}, 0, 4);
        check(t.log.deadline().has_value(), "a running chat has state records");
        // The writer runs beside this thread, so the end comes some records after the limit.
        for (std::int32_t turn = 0; turn < 5000 && t.log.deadline(); ++turn) {
            t.wait(1s);
            t.rest(0, 100);
            t.begin(0, Source::Lane, {}, 100, 4);
            std::this_thread::sleep_for(1ms);
        }
        check(!t.log.deadline(), "an ended session needs no more state records");
        t.rest(0, 100);
        t.log.stop(t.pool.at());
    }
    const auto lines = read_lines(path);
    check(std::filesystem::file_size(path) >= kBytes, "the session was filled");
    const json& stop = lines.at(lines.size() - 2);
    check(stop.at("type") == "stop" && stop.at("reason") == "limit" &&
              lines.back().at("type") == "drops" && lines.back().at("count") == 0,
          "a session at its limit ends with: " + stop.dump());
    check_script(path);
    { const ninfer::runtime::IdleRecordLog log(path, "idle log", kBytes); }
    check(read_lines(older).size() == lines.size() && read_lines(path).size() == 2,
          "a file above the limit is renamed at the next start");
    std::filesystem::remove(older);
}

} // namespace

int main() {
    const auto path = std::filesystem::temp_directory_path() /
                      ("ninfer-idle-log-" + std::to_string(::getpid()) + ".jsonl");
    int result      = 0;
    try {
        play(path);
        check_records(read_lines(path));
        check_script(path);
        std::filesystem::remove(path);
        play_copies(path);
        check_copies(read_lines(path));
        check_script(path);
        std::filesystem::remove(path);
        test_size_limit(path);
    } catch (const std::exception& error) {
        std::cerr << "idle log: " << error.what() << '\n';
        result = 1;
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    return result;
}
