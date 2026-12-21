#include "runtime/speculation/speculation_log.h"

#include <nlohmann/json.hpp>

#include <cerrno>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <system_error>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

namespace {
using namespace ninfer::runtime::speculation;
using nlohmann::json;

void check(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

void check_backpressure() {
    SpeculationLogQueue queue;
    auto round = [](std::uint64_t id) -> SpeculationLogRecord {
        return LoggedSpeculationRound{.request = id};
    };
    for (std::size_t n = 0; n + 1 < SpeculationLogQueue::capacity; ++n) {
        const auto item = round(n);
        check(queue.try_push(std::span(&item, 1)), "queue filled early");
    }
    const auto last = static_cast<std::uint64_t>(SpeculationLogQueue::capacity - 1);
    const std::array batch{round(last), round(last + 1)};
    check(!queue.try_push(batch), "queue failed to drop an entire batch on backpressure");
    SpeculationLogRecord record;
    check(queue.try_pop(record) && std::get<LoggedSpeculationRound>(record).request == 0,
          "oldest record was overwritten");
    check(queue.try_push(batch), "queue did not reuse wrapped slots");
    for (std::uint64_t id = 1; id <= last + 1; ++id) {
        check(queue.try_pop(record) && std::get<LoggedSpeculationRound>(record).request == id,
              "records were reordered or a dropped batch was partially written");
    }
    check(!queue.try_pop(record), "extra queue records");
}

void check_log(const std::filesystem::path& path) {
    constexpr std::uint64_t opaque_id  = 9007199254740993ULL;
    const SpeculationLogRecord round   = LoggedSpeculationRound{.request     = opaque_id,
                                                                .batch       = 3,
                                                                .concurrency = 1,
                                                                .helper      = true,
                                                                .k           = 2,
                                                                .extent      = 2,
                                                                .accepted    = 1,
                                                                .published   = 2,
                                                                .full_walk   = true,
                                                                .sampler     = LoggedSampler::PLess,
                                                                .top1        = {0.75F, 0.625F}};
    auto draft_round                   = std::get<LoggedSpeculationRound>(round);
    draft_round.draft_hop0_exposure    = 0.0F;
    const SpeculationLogRecord request = LoggedSpeculationRequest{.request       = opaque_id,
                                                                  .prompt_tokens = 50,
                                                                  .output_tokens = 12,
                                                                  .sampler = LoggedSampler::PLess,
                                                                  .temperature = 1.5F};
    const SpeculationLogRecord timing  = LoggedRoundTiming{.batch         = 3,
                                                           .concurrency   = 1,
                                                           .k             = 2,
                                                           .helper        = true,
                                                           .split         = false,
                                                           .replay_ms     = 9.5,
                                                           .tail_misses   = 3,
                                                           .link_5090_mb  = 12.5,
                                                           .wait_5090_ms  = 1.25,
                                                           .busy_r9700_ms = 5.5,
                                                           .wait_r9700_ms = 2.0,
                                                           .lead_r9700_ms = 0.75,
                                                           .helper_routes = 311,
                                                           .link_r9700_mb = 4.5};
    const SpeculationLogRecord primary = LoggedRoundTiming{.batch        = 4,
                                                           .concurrency  = 1,
                                                           .k            = 0,
                                                           .helper       = false,
                                                           .replay_ms    = 7.5,
                                                           .tail_misses  = 2,
                                                           .link_5090_mb = 4.0};
    const SpeculationLogRecord dspark =
        LoggedRoundTiming{.batch       = 5,
                          .concurrency = 2,
                          .k           = 5,
                          .helper      = true,
                          .replay_ms   = 30.25,
                          .transfers   = false,
                          .draft       = LoggedDraftTiming{.draft_ms           = 10.25,
                                                           .settlement_ms      = 0.5,
                                                           .graph_preparations = 2,
                                                           .graph_evictions    = 1,
                                                           .graph_recaptures   = 1,
                                                           .role               = "pool_probe"}};
    const std::vector<SpeculationLogRecord> too_many(SpeculationLogQueue::capacity + 1, round);
    {
        SpeculationLog log(path);
        bool rejected = false;
        try {
            const SpeculationLog competing_writer(path);
        } catch (const std::system_error&) { rejected = true; }
        check(rejected, "a second writer acquired the same path");
        log.submit(too_many);
        check(log.dropped() == too_many.size(), "writer drop count is not in records");
        const std::array batch{round, SpeculationLogRecord{draft_round}, timing, request, primary,
                               dspark};
        log.submit(batch);
    }
    {
        SpeculationLog restarted(path);
        restarted.submit(std::span(&request, 1));
    }
    std::ifstream input(path);
    std::vector<json> rows;
    for (;;) {
        std::string line;
        if (!std::getline(input, line)) { break; }
        rows.push_back(json::parse(line));
    }
    check(input.eof(), "failed to read the log");
    const json header                       = {{"type", "session"}, {"version", 1}};
    const json want_round                   = {{"type", "round"}, {"id", opaque_id},
                                               {"batch", 3},      {"c", 1},
                                               {"helper", true},  {"k", 2},
                                               {"extent", 2},     {"accepted", 1},
                                               {"published", 2},  {"full_walk", true},
                                               {"sampler", 1},    {"top1", {0.75, 0.625}}};
    json want_draft_round                   = want_round;
    want_draft_round["draft_hop0_exposure"] = 0.0;
    const json want_request = {{"type", "request"},   {"id", opaque_id}, {"prompt_tokens", 50},
                               {"output_tokens", 12}, {"sampler", 1},    {"temperature", 1.5},
                               {"outcome", 0}};
    const json want_timing  = {{"type", "timing"},
                               {"batch", 3},
                               {"c", 1},
                               {"k", 2},
                               {"helper", true},
                               {"split", false},
                               {"valid", true},
                               {"replay_ms", 9.5},
                               {"tail_misses", 3},
                               {"link_5090_mb", 12.5},
                               {"wait_5090_ms", 1.25},
                               {"busy_r9700_ms", 5.5},
                               {"wait_r9700_ms", 2.0},
                               {"lead_r9700_ms", 0.75},
                               {"helper_routes", 311},
                               {"link_r9700_mb", 4.5}};
    // Without a helper the record carries the 5090 fields alone.
    const json want_primary = {
        {"type", "timing"}, {"batch", 4},         {"c", 1},        {"k", 0},
        {"helper", false},  {"split", false},     {"valid", true}, {"replay_ms", 7.5},
        {"tail_misses", 2}, {"link_5090_mb", 4.0}};
    const json want_dspark = {{"type", "timing"},
                              {"batch", 5},
                              {"c", 2},
                              {"k", 5},
                              {"helper", true},
                              {"split", false},
                              {"valid", true},
                              {"replay_ms", 30.25},
                              {"draft_ms", 10.25},
                              {"settlement_ms", 0.5},
                              {"graph_preparations", 2},
                              {"graph_evictions", 1},
                              {"graph_recaptures", 1},
                              {"role", "pool_probe"}};
    check(rows.size() >= 10 && rows[0] == header, "missing shutdown flush or bad session header");
    // A periodic drop marker can precede the batch if the worker wakes between submissions.
    std::vector<json> data;
    bool counted = false;
    for (const auto& row : rows) {
        if (row.at("type") == "drops") {
            counted = counted || row.at("count") == too_many.size();
        } else {
            data.push_back(row);
        }
    }
    check(counted && rows.back() == json{{"type", "drops"}, {"count", 0}},
          "drops were not reported per append session");
    check(data == std::vector{header, want_round, want_draft_round, want_timing, want_request,
                              want_primary, want_dspark, header, want_request},
          "wire data lost precision/shape, shutdown lost records, or restart overwrote data");
}

// Non-regular targets are refused at open, before any byte is written: a FIFO must neither block
// the open nor receive the session header, and a symlink is not followed.
void check_rejects_non_regular(const std::filesystem::path& directory,
                               const std::filesystem::path& regular) {
    const auto fifo = directory / "fifo.jsonl";
    check(::mkfifo(fifo.c_str(), 0600) == 0, "cannot create test FIFO");
    bool rejected = false;
    try {
        const SpeculationLog log(fifo);
    } catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "a FIFO was accepted as the log path");

    const auto link = directory / "link.jsonl";
    std::filesystem::create_symlink(regular, link);
    rejected = false;
    try {
        const SpeculationLog log(link);
    } catch (const std::system_error& error) { rejected = error.code().value() == ELOOP; }
    check(rejected, "a symlinked log path was followed");
    check(std::filesystem::file_size(regular) == 0, "a rejected open wrote to the target");
}
} // namespace

int main() {
    try {
        check_backpressure();
        const auto path = std::filesystem::temp_directory_path() /
                          ("ninfer-speculation-log-" + std::to_string(getpid()) + ".jsonl");
        check_log(path);
        check(std::filesystem::remove(path), "test log cleanup failed");
        const auto directory = std::filesystem::temp_directory_path() /
                               ("ninfer-speculation-log-" + std::to_string(getpid()));
        check(std::filesystem::create_directory(directory), "cannot create test directory");
        const auto regular = directory / "regular.jsonl";
        std::ofstream{regular}.close();
        check_rejects_non_regular(directory, regular);
        check(std::filesystem::remove_all(directory) == 4, "test directory cleanup failed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
