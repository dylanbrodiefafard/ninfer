// The adaptive chain controller's numeric speculation log (runtime/generation/chain_log.h): the
// schema-3 session header, each record type's JSON fields, decision fields only on adaptive
// batches, opaque 64-bit ids kept exact, and the drop count written at shutdown.

#include "runtime/generation/chain_log.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

namespace rt = ninfer::runtime;
using nlohmann::json;

void check(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

std::vector<json> read_lines(const std::filesystem::path& path) {
    std::ifstream in(path);
    std::vector<json> rows;
    for (std::string line; std::getline(in, line);) { rows.push_back(json::parse(line)); }
    return rows;
}

void check_records(const std::filesystem::path& path) {
    constexpr std::uint64_t kOpaque = 9007199254740993ULL; // not representable as a double
    rt::ChainLogBatch adaptive{.batch      = 7,
                               .start_us   = 123,
                               .c          = 2,
                               .membership = 5,
                               .cell       = 11,
                               .frontier   = 4096,
                               .legal_max  = 3,
                               .arm        = 2,
                               .selection  = rt::ChainLogSelection::Adaptive,
                               .role       = rt::ChainRole::Anchor,
                               .incumbent  = rt::kChainNoArm,
                               .block      = 1,
                               .position   = 0,
                               .length     = 2,
                               .exchange   = true,
                               .seconds    = 0.025,
                               .device_ms  = 20.0};
    adaptive.prior_events  = rt::kChainEventBlockCut;
    adaptive.ranked        = 1;
    adaptive.age           = 40;
    adaptive.update_arm    = 1;
    adaptive.update_before = 0.02;
    adaptive.update_after  = 0.025;
    adaptive.update_band   = 0.25;
    adaptive.tokens        = {1.0, 1.5, 1.75, 1.875};
    adaptive.arm_seconds   = {0.01, 0.02, 0.03, 0.04};
    adaptive.sources = {rt::ChainPriceSource::Missing, rt::ChainPriceSource::Measured,
                        rt::ChainPriceSource::Interpolated, rt::ChainPriceSource::Transferred};
    const rt::ChainLogBatch forced{.batch     = 8,
                                   .c         = 1,
                                   .arm       = 0,
                                   .selection = rt::ChainLogSelection::Forced,
                                   .timing    = rt::AdaptiveTimingSample::KvCopyOverlap,
                                   .discarded = true};
    const std::vector<rt::ChainLogRecord> batch{
        rt::ChainLogStart{.backend        = rt::ChainLogBackend::Mtp,
                          .selection      = rt::ChainLogSelection::Adaptive,
                          .ceiling        = 3,
                          .lanes          = 12,
                          .context_tokens = 16384},
        adaptive,
        rt::ChainLogRow{.batch     = 7,
                        .request   = kOpaque,
                        .row       = 1,
                        .law       = rt::AdaptiveDraftLaw::PLess,
                        .cap       = 3,
                        .extent    = 2,
                        .depth     = 1,
                        .raw_count = 2,
                        .licensed  = 2,
                        .published = 2,
                        .complete  = true,
                        .predicted = 1.75,
                        .first_hop = 0.5},
        forced,
        rt::ChainLogRequest{.request       = kOpaque,
                            .prompt_tokens = 50,
                            .output_tokens = 9,
                            .law           = rt::AdaptiveDraftLaw::Sampled,
                            .temperature   = 1.0F,
                            .outcome       = rt::ChainLogOutcome::Cancelled}};
    {
        rt::ChainLog log(path, "speculation log");
        log.submit(batch);
        const std::vector<rt::ChainLogRecord> too_many(rt::ChainLog::Queue::capacity + 1,
                                                       batch.front());
        log.submit(too_many);
        check(log.dropped() == too_many.size(), "an oversized batch was not dropped whole");
    }
    const auto rows = read_lines(path);
    check(rows.size() >= 7, "missing records");
    check(rows[0] == json{{"type", "session"}, {"version", 3}}, "bad session header");
    check(rows[1]["type"] == "start" && rows[1]["backend"] == "mtp" && rows[1]["ceiling"] == 3 &&
              rows[1]["lanes"] == 12 && rows[1]["context_tokens"] == 16384,
          "bad start record");
    const json& a = rows[2];
    check(a["type"] == "batch" && a["selection"] == "adaptive" && a["role"] == "anchor" &&
              a["incumbent"].is_null() && a["cell"] == 11 && a["legal_max"] == 3 && a["arm"] == 2 &&
              a["exchange"] == true && a["timing"] == "clean" && a["tokens"].size() == 4 &&
              a["sources"][2] == "interpolated" && a["arm_seconds"][3] == 0.04 &&
              a["prior_events"] == rt::kChainEventBlockCut && a["ranked"] == 1 && a["age"] == 40 &&
              a["update_arm"] == 1 && a["update_after"] == 0.025 && a["update_band"] == 0.25,
          "bad adaptive batch record");
    const json& r = rows[3];
    check(r["type"] == "row" && r["id"].get<std::uint64_t>() == kOpaque && r["law"] == "p-less" &&
              r["depth"] == 1 && r["complete"] == true && r["mask_valid"] == true &&
              r["predicted"] == 1.75,
          "bad row record");
    const json& f = rows[4];
    check(f["selection"] == "forced" && f["discarded"] == true && f["timing"] == "kv_overlap" &&
              !f.contains("role") && !f.contains("tokens") && !f.contains("ranked"),
          "a forced batch carried decision fields");
    check(rows[5]["type"] == "request" && rows[5]["outcome"] == "cancelled" &&
              rows[5]["law"] == "sampled" && rows[5]["id"].get<std::uint64_t>() == kOpaque,
          "bad request record");
    const json& drops = rows.back();
    check(drops["type"] == "drops" && drops["count"] == rt::ChainLog::Queue::capacity + 1,
          "the final drop count is missing");
}

} // namespace

int main() {
    const auto path = std::filesystem::temp_directory_path() /
                      ("ninfer_chain_log_" + std::to_string(::getpid()) + ".jsonl");
    std::filesystem::remove(path);
    try {
        check_records(path);
    } catch (const std::exception& error) {
        std::filesystem::remove(path);
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::filesystem::remove(path);
    std::cout << "chain log ok\n";
    return 0;
}
