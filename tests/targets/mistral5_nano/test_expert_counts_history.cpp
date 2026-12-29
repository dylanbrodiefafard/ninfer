// The history of the expert use (runtime/expert_counts_history.h): what an interval holds, when
// none is written, and files that fail or must be left alone. CPU only.
#include "targets/mistral5/impl/config.h"
#include "targets/mistral5/impl/runtime/expert_counts_history.h"

#include <nlohmann/json.hpp>
#include <sys/resource.h>
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer::targets::mistral5_nano;
using nlohmann::json;

constexpr auto kExperts       = static_cast<std::size_t>(Geometry::moe.experts);
constexpr auto kTrunk         = static_cast<std::size_t>(Geometry::moe_blocks) * kExperts;
constexpr std::uint64_t kTopK = Geometry::moe.top_k;

int check(bool right, const char* what) {
    if (!right) { std::cerr << "FAIL " << what << '\n'; }
    return right ? 0 : 1;
}

std::string content(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

std::vector<json> intervals(const std::filesystem::path& path) {
    std::vector<json> out;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
        json record = json::parse(line, nullptr, false);
        if (!record.is_discarded() && record.at("type") == "expert_counts") {
            out.push_back(std::move(record));
        }
    }
    return out;
}

ExpertCountsHistory::Clock::time_point at(std::int64_t seconds) {
    return ExpertCountsHistory::Clock::time_point(std::chrono::seconds(seconds));
}

// The counts of a table as the record holds it.
std::vector<std::uint64_t> table(const json& text) {
    const std::string digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::vector<std::uint64_t> counts;
    std::uint64_t count = 0;
    std::uint32_t bits  = 0;
    int shift           = 0;
    int held            = 0;
    for (const char digit : text.get<std::string>()) {
        if (digit == '=') { break; }
        bits = (bits << 6) | static_cast<std::uint32_t>(digits.find(digit));
        held += 6;
        if (held < 8) { continue; }
        held -= 8;
        const std::uint32_t byte = (bits >> held) & 255U;
        count |= std::uint64_t{byte & 127U} << shift;
        shift += 7;
        if (byte < 128) {
            counts.push_back(count);
            count = 0;
            shift = 0;
        }
    }
    return counts;
}

// A round whose columns all go to the top_k experts from `first_expert` on, in every layer.
void add_round(ExpertCountsHistory& history, std::int32_t columns, std::int32_t lanes,
               std::int32_t first_expert = 0) {
    std::vector<std::int32_t> ids(static_cast<std::size_t>(Geometry::moe_blocks) * kTopK *
                                  static_cast<std::size_t>(columns));
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = first_expert + static_cast<std::int32_t>(i % kTopK);
    }
    history.add_round({.columns = columns, .expert_ids = ids}, lanes);
}

// The totals that the expert cache keeps.
struct Use {
    std::vector<std::uint64_t> draft_routes = std::vector<std::uint64_t>(kExperts, 0);
    std::vector<std::uint64_t> draft_uses   = std::vector<std::uint64_t>(kExperts, 0);
    std::vector<std::uint64_t> prefill      = std::vector<std::uint64_t>(kTrunk, 0);

    [[nodiscard]] ExpertUseTotals totals() const {
        return {.draft_routes = draft_routes, .draft_uses = draft_uses, .prefill_routes = prefill};
    }
};

int interval_cases(const std::filesystem::path& path) {
    int failures = 0;
    Use use;
    {
        ExpertCountsHistory history(path, at(100));
        history.cut(use.totals(), at(700)); // idle: the next interval starts here
        for (std::size_t e = 0; e < kTopK; ++e) { use.prefill[e] = 50; }
        history.cut(use.totals(), at(1300)); // prefill alone: the interval stays open
        use.draft_routes[3] = 300;
        use.draft_uses[3]   = 2;
        add_round(history, 200, 1);
        add_round(history, 100, 2, 1);
        // Simulate a failure after counting a joined round but before its settlement.
        const std::vector<std::int32_t> failed_ids(std::size_t{Geometry::moe_blocks} * kTopK * 3,
                                                   1);
        const ninfer::targets::mistral5::RoundUse failed{.columns = 3, .expert_ids = failed_ids};
        history.add_round(failed, 1);
        history.remove_round(failed, 1);
        add_round(history, 12, 12);
        history.cut(use.totals(), at(1900));
        add_round(history, 6, 3, 8);
        add_round(history, 34, 17);
        add_round(history, 48, kMaxLanes);
        history.finish(use.totals(), at(2000));
    }
    const auto records = intervals(path);
    failures += check(records.size() == 2, "one record per interval with rounds");
    if (records.size() != 2) { return failures; }
    const json& first = records[0];
    failures += check(first["start"] == 700 && first["end"] == 1900 && first["top_k"] == kTopK &&
                          first["layers"] == Geometry::moe_blocks && first["experts"] == kExperts &&
                          first["bands"].size() == 2,
                      "the first interval's header");
    const json& few  = first["bands"][0];
    const json& many = first["bands"][1];
    failures += check(few["lanes"] == json({1, 2}) && few["rounds"] == 2 && few["columns"] == 300 &&
                          few["mean_lanes"] == 1.5 && many["lanes"] == json({12, 16}) &&
                          many["rounds"] == 1 && many["columns"] == 12,
                      "rounds are apart by their decoding requests");
    const auto routes       = table(few["routes"]);
    const auto uses         = table(few["uses"]);
    const std::size_t final = kTrunk - kExperts; // the last layer's first expert
    failures += check(routes.size() == kTrunk && uses.size() == kTrunk && routes[final] == 200 &&
                          routes[final + 1] == 300 && routes[final + kTopK] == 100 &&
                          routes[final + kTopK + 1] == 0,
                      "columns per expert");
    failures += check(uses[final] == 1 && uses[final + 1] == 2 && uses[final + kTopK] == 1 &&
                          uses[final + kTopK + 1] == 0,
                      "rounds per expert, whatever their columns");
    failures +=
        check(table(first["draft_routes"])[3] == 300 && table(first["draft_uses"])[3] == 2 &&
                  first["prefill_tokens"] == 50 && table(first["prefill_routes"])[0] == 50,
              "draft steps and prefill are apart");
    const json& second = records[1];
    failures += check(second["start"] == 1900 && second["end"] == 2000 &&
                          second["bands"].size() == 2 && second["bands"][0]["columns"] == 6 &&
                          table(second["bands"][0]["routes"])[0] == 0 &&
                          table(second["bands"][0]["routes"])[8] == 6 &&
                          table(second["draft_routes"])[3] == 0 && second["prefill_tokens"] == 0,
                      "the second interval holds its own counts alone");
    const json& most = second["bands"][1];
    failures += check(most["lanes"] == json({17, 24}) && most["rounds"] == 2 &&
                          most["columns"] == 82 && most["mean_lanes"] == 20.5,
                      "rounds of the most requests have a band");
    return failures;
}

int file_cases(const std::filesystem::path& directory) {
    int failures = 0;
    const Use use;
    const auto run = [&](const std::filesystem::path& path, std::int64_t start) {
        ExpertCountsHistory history(path, at(start));
        add_round(history, 1, 1);
        history.finish(use.totals(), at(start + 1));
    };
    // A record torn by a crash costs itself alone.
    const auto torn = directory / "torn";
    run(torn, 1);
    std::filesystem::resize_file(torn, std::filesystem::file_size(torn) - 100);
    run(torn, 2);
    const auto kept = intervals(torn);
    failures +=
        check(kept.size() == 1 && kept[0]["start"] == 2, "a later start follows a torn one");

    const auto foreign = directory / "foreign";
    std::ofstream(foreign) << "a file with notes of more than one header's length";
    const std::string before = content(foreign);
    run(foreign, 1);
    failures += check(content(foreign) == before, "a foreign file is kept");

    // A path that fails at the start works from the first interval at which it can be opened.
    const auto late = directory / "missing" / "history";
    {
        ExpertCountsHistory history(late, at(1));
        std::filesystem::create_directory(late.parent_path());
        add_round(history, 1, 1);
        history.finish(use.totals(), at(2));
    }
    failures += check(intervals(late).size() == 1, "a failed file is opened again");

    // A disk that fills up within a record: that record is lost, and the next one follows it.
    const auto full = directory / "full";
    rlimit limit{};
    if (std::signal(SIGXFSZ, SIG_IGN) == SIG_ERR || ::getrlimit(RLIMIT_FSIZE, &limit) != 0) {
        throw std::runtime_error("cannot limit the file size");
    }
    const rlimit small{.rlim_cur = 20'000, .rlim_max = limit.rlim_max};
    {
        ExpertCountsHistory history(full, at(1));
        if (::setrlimit(RLIMIT_FSIZE, &small) != 0) { throw std::runtime_error("setrlimit"); }
        for (const std::int64_t end : {2, 3}) {
            add_round(history, 1, 1);
            history.finish(use.totals(), at(end));
            if (::setrlimit(RLIMIT_FSIZE, &limit) != 0) { throw std::runtime_error("setrlimit"); }
        }
    }
    const auto after = intervals(full);
    failures +=
        check(after.size() == 1 && after[0]["start"] == 2 && after[0]["bands"][0]["columns"] == 1,
              "a full disk costs the records it could not take");
    return failures;
}

} // namespace

int main() {
    try {
        std::string name =
            (std::filesystem::temp_directory_path() / "expert_history_XXXXXX").string();
        if (::mkdtemp(name.data()) == nullptr) { throw std::runtime_error("mkdtemp failed"); }
        const std::filesystem::path directory = name;
        const int failures = interval_cases(directory / "history") + file_cases(directory);
        std::filesystem::remove_all(directory);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " mistral5 expert counts history\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "mistral5 expert counts history: " << error.what() << '\n';
        return 1;
    }
}
