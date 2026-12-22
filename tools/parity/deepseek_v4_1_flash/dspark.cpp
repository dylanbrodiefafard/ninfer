// DSpark qualification driver of DeepSeek-V4.1-Flash (plans/deepseek-v4.1-flash.md Sections 3.3
// and 6.2): loads the artifact with its dspark/ companion, the Engram tier and one Program with
// DSpark, then over the given prompts (JSON token id arrays)
//
//   - greedy:  P5 for verify against decode: each of the first four prompts decoded greedily one
//              token per forward and by DSpark K5 rounds; the streams must agree until a step whose
//              decode logits' top-2 margin is within the route floor (kTieMargin);
//   - accept:  P7 at the Program level: B = min(16, prompts) lanes under p-less 1.5 run fixed K5
//              rounds; reports the accepted length and the per-hop acceptance P(hop i accepted |
//              hop i reached), and writes one JSON line per drafted hop (round, row, hop, the
//              confidence logit, accepted) to --confidence-log;
//   - speed:   p-less 1.5 aggregate tok/s and round latency at B = 1..16 for K = 0 (plain decode)
//              and the fixed arms K = 1..5, interleaved round by round on the same lanes;
//              --no-dspark runs K = 0 on a Program without the drafter (the reference);
//   - padding: --padding-probe B prices a round's padding columns (S29): B rows under p-less 1.5
//              run three fixed-K arms interleaved in balanced cycles (U P A A P U), uniform (every
//              row drafts K), padded (row 0 at extent 0: its K verify columns are padding) and
//              absent (row 0 left out, B - 1 rows at K). padded - absent is an upper bound on
//              what skipping the padding columns' work could save (it also holds row 0's live
//              anchor column, drafter row, sampling and commit); uniform - padded is the cost of
//              making the padding columns live.
//              Replaces the other modes.
//   - padding parity: --padding-parity FILE writes live verify logits (FP32 widened from BF16)
//              at B10/K4, T=50 with 46 live columns. Replays the same graph shape with moving
//              padding and records the placement and verify inputs in the JSON summary for an
//              exact cross-build comparison. Requires one helper and ten P5 prompts.
//   - ranked-mirror parity: compares exact decode and DSpark verify logits across builds using
//              the Engine's static two-helper placement. Records placement and joined request
//              IDs and requires a verification route dispatched to a stocked copy.
//
// Writes a JSON summary; exits 2 when the greedy gate fails.

#include "artifact/reader.h"
#include "core/device.h"
#include "core/expert_helper_pci.h"
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
#    include "runtime/expert_offload/expert_helper_set.h"
#endif
#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/program.h"
#include "targets/startup_options.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace ds = ninfer::targets::deepseek_v4_1_flash;
namespace fs = std::filesystem;

constexpr std::string_view kUsage =
    R"(usage: ninfer_deepseek_v4_1_flash_dspark --weights PATH --engram-tier PATH --out FILE.json
         [--confidence-log FILE.jsonl] [--greedy-steps S] [--accept-rounds R]
         [--speed-rounds R] [--draft-temperature T] [--skip-greedy] [--skip-speed]
         [--skip-accept] [--no-dspark] [--padding-probe B [--probe-k K]
         [--probe-cycles N]] [--padding-parity LOGITS.bin] [--expert-helper-pci ADDRESS]
         [--ranked-mirror-parity LOGITS.bin [--expert-profile cal1|code|decomp] --kv-capacity TOKENS
          [--prefill-mode full|replay]] PROMPT.json...)";

constexpr std::int32_t kMaxContext   = 8192;
constexpr std::int32_t kRankedDrafts = 4;

// Top-2 logit margins below this are near-ties at which batched or verify columns may legitimately
// pick the other token (the route floor: verify against decode KL ~5e-4, BF16 logits).
constexpr float kTieMargin = 0.25F;

struct Options {
    fs::path weights, tier, out, confidence_log, padding_logits, ranked_logits;
    std::vector<fs::path> prompts;
    std::string expert_profile;
    std::optional<std::int32_t> kv_capacity;
    std::optional<ninfer::PrefillMode> prefill_mode;
    std::int32_t greedy_steps  = 128;
    std::int32_t accept_rounds = 96;
    std::int32_t speed_rounds  = 24;
    // --padding-probe: rows (0 = off), fixed arm, and measured cycles of six rounds.
    std::int32_t probe_rows   = 0;
    std::int32_t probe_k      = 4;
    std::int32_t probe_cycles = 48;
    float draft_temperature   = 0.5F;
    bool greedy = true, speed = true, accept = true, dspark = true;
    // R9700 addresses, empty for primary-only execution.
    std::vector<std::string> helper_pcis;
};

Options parse(int argc, char** argv) {
    Options o;
    bool probe_k_set = false, probe_cycles_set = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        const auto value         = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::invalid_argument(std::string(kUsage)); }
            return argv[++i];
        };
        if (a == "--weights") {
            o.weights = value();
        } else if (a == "--engram-tier") {
            o.tier = value();
        } else if (a == "--out") {
            o.out = value();
        } else if (a == "--confidence-log") {
            o.confidence_log = value();
        } else if (a == "--greedy-steps") {
            o.greedy_steps = std::stoi(value());
        } else if (a == "--accept-rounds") {
            o.accept_rounds = std::stoi(value());
        } else if (a == "--speed-rounds") {
            o.speed_rounds = std::stoi(value());
        } else if (a == "--draft-temperature") {
            o.draft_temperature = std::stof(value());
        } else if (a == "--skip-greedy") {
            o.greedy = false;
        } else if (a == "--skip-speed") {
            o.speed = false;
        } else if (a == "--skip-accept") {
            o.accept = false;
        } else if (a == "--padding-parity") {
            o.padding_logits = value();
        } else if (a == "--ranked-mirror-parity") {
            o.ranked_logits = value();
        } else if (a == "--expert-profile") {
            o.expert_profile = value();
        } else if (a == "--kv-capacity") {
            const auto tokens = value();
            std::size_t used  = 0;
            o.kv_capacity     = std::stoi(tokens, &used);
            if (used != tokens.size() || *o.kv_capacity < 1 ||
                *o.kv_capacity > ds::kMaxKvCapacity) {
                throw std::invalid_argument("--kv-capacity must be in [1,3000000] tokens");
            }
        } else if (a == "--prefill-mode") {
            o.prefill_mode = ninfer::parse_prefill_mode_flag(value());
        } else if (a == "--padding-probe") {
            o.probe_rows = std::stoi(value());
        } else if (a == "--probe-k") {
            o.probe_k   = std::stoi(value());
            probe_k_set = true;
        } else if (a == "--probe-cycles") {
            o.probe_cycles   = std::stoi(value());
            probe_cycles_set = true;
        } else if (a == "--expert-helper-pci") {
            ninfer::append_helper_pci(o.helper_pcis, value());
        } else if (a == "--no-dspark") {
            // The reference without the drafter: the speed table's K0 arm only.
            o.dspark = false;
            o.greedy = false;
            o.accept = false;
        } else if (a.starts_with("--")) {
            throw std::invalid_argument(std::string(kUsage));
        } else {
            o.prompts.emplace_back(a);
        }
    }
    if (o.weights.empty() || o.tier.empty() || o.out.empty() || o.prompts.empty()) {
        throw std::invalid_argument(std::string(kUsage));
    }
    if (o.probe_rows == 0 && (probe_k_set || probe_cycles_set)) {
        throw std::invalid_argument("--probe-k and --probe-cycles need --padding-probe");
    }
    if (!o.ranked_logits.empty()) {
        if (!o.padding_logits.empty() || o.probe_rows != 0 || !o.dspark ||
            o.helper_pcis.size() != 2 || o.prompts.size() > std::size_t{ds::kMaxLanes} ||
            o.ranked_logits == o.out || !o.kv_capacity ||
            (!o.expert_profile.empty() && o.expert_profile != "cal1" &&
             o.expert_profile != "code" && o.expert_profile != "decomp")) {
            throw std::invalid_argument(std::string(kUsage));
        }
        o.greedy = false;
        o.accept = false;
        o.speed  = false;
    } else if (o.kv_capacity || o.prefill_mode || !o.expert_profile.empty()) {
        throw std::invalid_argument(
            "profile, KV capacity and prefill mode need --ranked-mirror-parity");
    }
    if (!o.padding_logits.empty()) {
        if (o.probe_rows != 0 || !o.dspark || o.helper_pcis.size() != 1 || o.prompts.size() != 10 ||
            o.padding_logits == o.out) {
            throw std::invalid_argument(std::string(kUsage));
        }
        o.greedy = false;
        o.accept = false;
        o.speed  = false;
    }
    if (o.probe_rows != 0) {
        // Row 0 and at least one other row; the arm within speculate()'s 1 <= K <= 5.
        if (o.probe_rows < 2 || o.probe_rows > 12 || o.probe_k < 1 || o.probe_k > 5 ||
            o.probe_cycles < 1 || !o.dspark) {
            throw std::invalid_argument(std::string(kUsage));
        }
        o.greedy = false;
        o.accept = false;
        o.speed  = false;
    }
    return o;
}

std::vector<std::vector<std::int32_t>> read_prompts(const Options& o) {
    std::vector<std::vector<std::int32_t>> prompts;
    for (const fs::path& path : o.prompts) {
        std::ifstream file(path);
        if (!file) { throw std::runtime_error("cannot read " + path.string()); }
        prompts.push_back(nlohmann::json::parse(file).get<std::vector<std::int32_t>>());
    }
    return prompts;
}

ds::LaneSampling p_less() {
    ds::LaneSampling s;
    s.temperature = 1.5F;
    s.p_less      = true;
    return s;
}

struct Rows {
    std::vector<ds::Lane> lanes;
    std::vector<std::int32_t> anchors;
};

Rows open_rows(ds::Program& program, const std::vector<std::vector<std::int32_t>>& prompts,
               std::int32_t count, std::int64_t extra, const ds::LaneSampling& sampling) {
    Rows rows;
    for (std::int32_t i = 0; i < count; ++i) {
        const auto& prompt = prompts[static_cast<std::size_t>(i) % prompts.size()];
        ds::LaneSampling s = sampling;
        s.seed             = 1000U + static_cast<std::uint64_t>(i);
        const std::optional<ds::Lane> lane =
            program.open_lane(static_cast<std::int64_t>(prompt.size()) + extra, s);
        if (!lane) { throw std::runtime_error("no lane free"); }
        std::span<const std::int32_t> rest = prompt;
        ds::PrefillStep step;
        while (!rest.empty()) {
            step = program.prefill_step(*lane, rest, ds::TurnCheckpoint::Skip);
            rest = rest.subspan(static_cast<std::size_t>(step.consumed));
        }
        rows.lanes.push_back(*lane);
        rows.anchors.push_back(step.next.token);
    }
    return rows;
}

void close_rows(ds::Program& program, const Rows& rows) {
    for (const ds::Lane lane : rows.lanes) { program.close_lane(lane); }
}

// One fixed-K speculative round of every row (extents clamped to each lane's room), published in
// full; returns the produced tokens per row and advances the anchors.
std::vector<std::vector<std::int32_t>> spec_round(ds::Program& program, Rows& rows, std::int32_t k,
                                                  float draft_temperature) {
    std::vector<std::int32_t> extents;
    for (const ds::Lane lane : rows.lanes) {
        const auto room = program.reserved(lane) - program.position(lane) - 1;
        extents.push_back(static_cast<std::int32_t>(std::min<std::int64_t>(k, room)));
    }
    const std::vector<float> temperatures(rows.lanes.size(), draft_temperature);
    const ds::SpeculativeRound r =
        program.speculate(rows.lanes, rows.anchors, extents, temperatures);
    std::vector<std::vector<std::int32_t>> produced(rows.lanes.size());
    std::vector<std::int32_t> published(r.counts.begin(), r.counts.end());
    for (std::size_t i = 0; i < rows.lanes.size(); ++i) {
        const auto first = r.tokens.begin() + static_cast<std::ptrdiff_t>(i) * r.width;
        produced[i].assign(first, first + r.counts[i]);
        rows.anchors[i] = produced[i].back();
    }
    program.resolve_speculation(published);
    return produced;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

nlohmann::json greedy_gate(ds::Program& program,
                           const std::vector<std::vector<std::int32_t>>& prompts,
                           std::int32_t steps, bool& ok) {
    nlohmann::json out = nlohmann::json::array();
    const auto count   = static_cast<std::int32_t>(std::min<std::size_t>(4, prompts.size()));
    std::vector<float> logits(static_cast<std::size_t>(ds::kVocab));
    for (std::int32_t p = 0; p < count; ++p) {
        const std::vector<std::vector<std::int32_t>> one{prompts[static_cast<std::size_t>(p)]};
        // Decode reference, with each step's top-2 margin.
        Rows rows = open_rows(program, one, 1, steps + 8, ds::LaneSampling{});
        std::vector<std::int32_t> reference{rows.anchors[0]};
        std::vector<float> margin{1e9F};
        std::vector<ds::SampledToken> next(1);
        for (std::int32_t s = 1; s < steps; ++s) {
            const std::int32_t input[] = {reference.back()};
            program.decode(rows.lanes, input, next);
            program.copy_logits(1, logits);
            std::partial_sort(logits.begin(), logits.begin() + 2, logits.end(), std::greater<>());
            reference.push_back(next[0].token);
            margin.push_back(logits[0] - logits[1]);
        }
        close_rows(program, rows);
        // DSpark K5.
        rows = open_rows(program, one, 1, steps + 8, ds::LaneSampling{});
        std::vector<std::int32_t> stream{rows.anchors[0]};
        std::int64_t rounds = 0;
        while (static_cast<std::int32_t>(stream.size()) < steps) {
            const auto produced = spec_round(program, rows, 5, 0.0F);
            stream.insert(stream.end(), produced[0].begin(), produced[0].end());
            ++rounds;
        }
        close_rows(program, rows);
        std::int32_t agree = 0;
        while (agree < steps && stream[static_cast<std::size_t>(agree)] ==
                                    reference[static_cast<std::size_t>(agree)]) {
            ++agree;
        }
        const bool tie  = agree < steps && margin[static_cast<std::size_t>(agree)] < kTieMargin;
        const bool pass = agree == steps || tie;
        ok              = ok && pass;
        out.push_back(
            {{"prompt", p},
             {"agree", agree},
             {"steps", steps},
             {"rounds", rounds},
             {"tokens_per_round",
              static_cast<double>(stream.size() - 1) / static_cast<double>(rounds)},
             {"divergence_margin", agree < steps ? margin[static_cast<std::size_t>(agree)] : -1.0F},
             {"pass", pass}});
        std::cerr << "greedy prompt " << p << ": agree " << agree << "/" << steps
                  << (pass ? " pass" : " FAIL") << '\n';
    }
    return out;
}

nlohmann::json accept_run(ds::Program& program,
                          const std::vector<std::vector<std::int32_t>>& prompts,
                          std::int32_t rounds, float draft_temperature, const fs::path& log_path) {
    const auto b = static_cast<std::int32_t>(
        std::min<std::size_t>(std::size_t{ds::kMaxLanes}, prompts.size()));
    Rows rows = open_rows(program, prompts, b, std::int64_t{rounds} * 6 + 8, p_less());
    std::ofstream log;
    if (!log_path.empty()) { log.open(log_path); }
    std::vector<std::int64_t> reached(5, 0), accepted(5, 0);
    std::int64_t produced = 0, round_rows = 0;
    for (std::int32_t r = 0; r < rounds; ++r) {
        std::vector<std::int32_t> counts, accepts;
        std::vector<float> confidence;
        std::int32_t k = 0;
        {
            std::vector<std::int32_t> extents;
            for (const ds::Lane lane : rows.lanes) {
                const auto room = program.reserved(lane) - program.position(lane) - 1;
                extents.push_back(static_cast<std::int32_t>(std::min<std::int64_t>(5, room)));
            }
            k = *std::max_element(extents.begin(), extents.end());
            const std::vector<float> temperatures(rows.lanes.size(), draft_temperature);
            // The round's host spans stay valid only until the next Program call.
            const ds::SpeculativeRound round =
                program.speculate(rows.lanes, rows.anchors, extents, temperatures);
            counts.assign(round.counts.begin(), round.counts.end());
            accepts.assign(round.accepted.begin(), round.accepted.end());
            confidence.assign(round.confidence.begin(), round.confidence.end());
            for (std::size_t i = 0; i < rows.lanes.size(); ++i) {
                rows.anchors[i] = round.tokens[i * static_cast<std::size_t>(round.width) +
                                               static_cast<std::size_t>(counts[i] - 1)];
            }
            program.resolve_speculation(counts);
        }
        for (std::size_t i = 0; i < counts.size(); ++i) {
            produced += counts[i];
            ++round_rows;
            for (std::int32_t hop = 0; hop < k && hop <= accepts[i]; ++hop) {
                ++reached[static_cast<std::size_t>(hop)];
                const bool hit = accepts[i] > hop;
                accepted[static_cast<std::size_t>(hop)] += hit ? 1 : 0;
                if (log.is_open()) {
                    log << nlohmann::json{{"round", r},
                                          {"row", i},
                                          {"hop", hop},
                                          {"confidence",
                                           confidence[i * static_cast<std::size_t>(k) +
                                                      static_cast<std::size_t>(hop)]},
                                          {"accepted", hit}}
                               .dump()
                        << '\n';
                }
            }
        }
    }
    close_rows(program, rows);
    nlohmann::json out;
    std::vector<double> alpha;
    double mean = 0.0;
    for (std::size_t h = 0; h < 5; ++h) {
        alpha.push_back(reached[h] == 0
                            ? 0.0
                            : static_cast<double>(accepted[h]) / static_cast<double>(reached[h]));
        mean += alpha.back() / 5.0;
    }
    out["rows"]              = b;
    out["rounds"]            = rounds;
    out["tokens_per_round"]  = static_cast<double>(produced) / static_cast<double>(round_rows);
    out["alpha_per_hop"]     = alpha;
    out["alpha_mean"]        = mean;
    out["draft_temperature"] = draft_temperature;
    return out;
}

// One fixed-arm round of every row: a plain decode at K = 0, else a DSpark round published in
// full. Returns the tokens produced and adds hop reach and acceptance counts.
std::int64_t arm_round(ds::Program& program, Rows& rows, std::int32_t k, float draft_temperature,
                       std::vector<std::int64_t>& reached, std::vector<std::int64_t>& hits) {
    std::int64_t n = 0;
    if (k == 0) {
        std::vector<ds::SampledToken> next(rows.lanes.size());
        program.decode(rows.lanes, rows.anchors, next);
        for (std::size_t i = 0; i < next.size(); ++i) { rows.anchors[i] = next[i].token; }
        return static_cast<std::int64_t>(next.size());
    }
    const std::vector<std::int32_t> extents(rows.lanes.size(), k);
    const std::vector<float> temperatures(rows.lanes.size(), draft_temperature);
    const ds::SpeculativeRound round =
        program.speculate(rows.lanes, rows.anchors, extents, temperatures);
    const std::vector<std::int32_t> counts(round.counts.begin(), round.counts.end());
    for (std::size_t i = 0; i < counts.size(); ++i) {
        rows.anchors[i] = round.tokens[i * static_cast<std::size_t>(round.width) +
                                       static_cast<std::size_t>(counts[i] - 1)];
        n += counts[i];
        for (std::int32_t hop = 0; hop < k && hop <= counts[i] - 1; ++hop) {
            ++reached[static_cast<std::size_t>(hop)];
            hits[static_cast<std::size_t>(hop)] += counts[i] - 1 > hop ? 1 : 0;
        }
    }
    program.resolve_speculation(counts);
    return n;
}

// Per batch size, the arms K = 0 .. max_arm run interleaved round by round on the same lanes, so
// every arm sees the same stretch of content; the first cycle warms the graphs.
nlohmann::json speed_table(ds::Program& program,
                           const std::vector<std::vector<std::int32_t>>& prompts,
                           std::int32_t rounds, float draft_temperature, std::int32_t max_arm) {
    nlohmann::json out;
    for (std::int32_t b = 1; b <= ds::kMaxLanes; ++b) {
        const auto arms = static_cast<std::size_t>(max_arm) + 1;
        Rows rows = open_rows(program, prompts, b, std::int64_t{rounds + 1} * 21 + 8, p_less());
        std::vector<std::int64_t> tokens(arms, 0);
        std::vector<double> seconds(arms, 0.0);
        std::vector<std::vector<std::int64_t>> reached(arms, std::vector<std::int64_t>(5, 0));
        std::vector<std::vector<std::int64_t>> hits(arms, std::vector<std::int64_t>(5, 0));
        for (std::int32_t r = 0; r <= rounds; ++r) {
            for (std::size_t k = 0; k < arms; ++k) {
                std::vector<std::int64_t> reach(5, 0), hit(5, 0);
                const auto start     = std::chrono::steady_clock::now();
                const std::int64_t n = arm_round(program, rows, static_cast<std::int32_t>(k),
                                                 draft_temperature, reach, hit);
                if (r == 0) { continue; }
                seconds[k] += seconds_since(start);
                tokens[k] += n;
                for (std::size_t h = 0; h < 5; ++h) {
                    reached[k][h] += reach[h];
                    hits[k][h] += hit[h];
                }
            }
        }
        close_rows(program, rows);
        // Free device memory after this batch size's graphs exist: the graph cache's growth.
        std::size_t free_bytes = 0, total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        out["B" + std::to_string(b) + "_free_mib"] = free_bytes >> 20;
        std::cerr << "B" << b << " free MiB " << (free_bytes >> 20) << '\n';
        for (std::size_t k = 0; k < arms; ++k) {
            std::vector<double> alpha;
            alpha.reserve(k);
            for (std::size_t h = 0; h < k; ++h) {
                alpha.push_back(reached[k][h] == 0 ? 0.0
                                                   : static_cast<double>(hits[k][h]) /
                                                         static_cast<double>(reached[k][h]));
            }
            const std::string key = "B" + std::to_string(b) + "_K" + std::to_string(k);
            out[key] = {{"tok_s", static_cast<double>(tokens[k]) / seconds[k]},
                        {"round_ms", 1e3 * seconds[k] / rounds},
                        {"tokens_per_round", static_cast<double>(tokens[k]) / rounds / b},
                        {"alpha_per_hop", alpha}};
            std::cerr << key << ": " << out[key].dump() << '\n';
        }
    }
    return out;
}

// One padding-probe round: rows `first`.. of `rows` run a DSpark round of K hops with the given
// extent for row 0 (ignored when first = 1), published in full. Returns the round's seconds,
// including its commit: the device is drained so no arm's work spills into the next arm's round.
double probe_round(ds::Program& program, const ninfer::DeviceContext& device, Rows& rows,
                   std::size_t first, std::int32_t k, std::int32_t row0_extent,
                   float draft_temperature) {
    const std::span<const ds::Lane> lanes       = std::span(rows.lanes).subspan(first);
    const std::span<const std::int32_t> anchors = std::span(rows.anchors).subspan(first);
    std::vector<std::int32_t> extents(lanes.size(), k);
    if (first == 0) { extents.front() = row0_extent; }
    const std::vector<float> temperatures(lanes.size(), draft_temperature);
    const auto start                 = std::chrono::steady_clock::now();
    const ds::SpeculativeRound round = program.speculate(lanes, anchors, extents, temperatures);
    const std::vector<std::int32_t> counts(round.counts.begin(), round.counts.end());
    for (std::size_t i = 0; i < counts.size(); ++i) {
        rows.anchors[first + i] = round.tokens[i * static_cast<std::size_t>(round.width) +
                                               static_cast<std::size_t>(counts[i] - 1)];
    }
    program.resolve_speculation(counts);
    device.synchronize_all();
    return seconds_since(start);
}

// The padding probe (header comment): the first cycle warms each arm's graphs and is not counted.
nlohmann::json padding_probe(ds::Program& program, const ninfer::DeviceContext& device,
                             const std::vector<std::vector<std::int32_t>>& prompts, std::int32_t b,
                             std::int32_t k, std::int32_t cycles, float draft_temperature,
                             std::int64_t max_context) {
    // Every cycle runs each arm twice; a row appends at most K + 1 tokens per round.
    const std::int64_t extra = std::int64_t{cycles + 1} * 6 * (std::int64_t{k} + 1) + 8;
    for (std::int32_t i = 0; i < b; ++i) {
        const auto& prompt = prompts[static_cast<std::size_t>(i) % prompts.size()];
        if (static_cast<std::int64_t>(prompt.size()) + extra > max_context) {
            throw std::invalid_argument("--padding-probe: prompt " + std::to_string(i) + " (" +
                                        std::to_string(prompt.size()) + " tokens) plus " +
                                        std::to_string(extra) + " probe tokens exceeds the " +
                                        std::to_string(max_context) + "-token lane context");
        }
    }
    Rows rows = open_rows(program, prompts, b, extra, p_less());

    enum Arm : std::uint8_t { kUniform, kPadded, kAbsent };

    constexpr std::array<Arm, 6> kOrder{kUniform, kPadded, kAbsent, kAbsent, kPadded, kUniform};
    constexpr std::array<std::string_view, 3> kNames{"uniform", "padded", "absent"};
    std::array<std::vector<double>, 3> ms;
    for (std::int32_t c = 0; c <= cycles; ++c) {
        for (const Arm arm : kOrder) {
            const double s = probe_round(program, device, rows, arm == kAbsent ? 1 : 0, k,
                                         arm == kPadded ? 0 : k, draft_temperature);
            if (c > 0) { ms.at(arm).push_back(1e3 * s); }
        }
    }
    close_rows(program, rows);
    nlohmann::json out{{"rows", b}, {"k", k}, {"cycles", cycles}};
    std::array<double, 3> mean{}, median{};
    for (std::size_t a = 0; a < 3; ++a) {
        std::vector<double> v = ms.at(a);
        for (const double x : v) { mean.at(a) += x / static_cast<double>(v.size()); }
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
        median.at(a)                   = v.at(v.size() / 2);
        out[std::string(kNames.at(a))] = {{"mean_ms", mean.at(a)}, {"median_ms", median.at(a)}};
    }
    out["live_minus_padding_ms"]         = median[kUniform] - median[kPadded];
    out["padding_minus_absent_ms"]       = median[kPadded] - median[kAbsent];
    out["padding_column_upper_bound_ms"] = (median[kPadded] - median[kAbsent]) / k;
    std::cerr << "padding probe: " << out.dump() << '\n';
    return out;
}

// B10/K4: removing four columns crosses both the primary contribution and the helper
// request-DMA thresholds. The three patterns share one Program/graph and move the holes;
// only the anchor is committed so sampling decisions cannot change the next round's inputs.
nlohmann::json padding_parity(ds::Program& program,
                              const std::vector<std::vector<std::int32_t>>& prompts,
                              const fs::path& path, float draft_temperature) {
    constexpr std::int32_t kBatch = 10, kWidth = 5, kColumns = kBatch * kWidth;
    constexpr std::array<std::array<std::int32_t, kBatch>, 3> kExtents{{
        {0, 4, 4, 4, 4, 4, 4, 4, 4, 4},
        {4, 4, 4, 4, 4, 4, 4, 4, 4, 0},
        {4, 4, 2, 4, 4, 4, 4, 2, 4, 4},
    }};
    const Rows rows = open_rows(program, prompts, kBatch, kWidth + kExtents.size(), p_less());
    std::array<float, kBatch> temperatures{};
    temperatures.fill(draft_temperature);
    std::vector<float> logits(std::size_t{kColumns} * ds::kVocab);
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path, std::ios::binary);
    nlohmann::json rounds = nlohmann::json::array();
    for (const auto& extents : kExtents) {
        std::array<std::array<std::int32_t, kWidth>, kBatch> chains{};
        std::array<std::uint8_t, kBatch> capture{};
        capture.fill(1);
        // An all-eligible chain mask exposes the actual verify IDs without altering eligibility.
        const ds::ChainMasks masks{
            .masked = capture,
            .fill =
                [&](std::size_t row, std::span<const std::int32_t> chain,
                    std::span<std::uint32_t> words) {
                    std::ranges::copy(chain, chains.at(row).begin());
                    std::ranges::fill(words, ~std::uint32_t{0});
                    return kWidth;
                },
        };
        const auto round =
            program.speculate(rows.lanes, rows.anchors, extents, temperatures, &masks);
        if (round.width != kWidth || !std::ranges::equal(round.extents, extents)) {
            throw std::logic_error("padding parity: verify extent changed");
        }
        program.copy_logits(kColumns, logits);
        for (std::size_t row = 0; row < extents.size(); ++row) {
            const auto begin = row * kWidth * ds::kVocab;
            const auto elems = static_cast<std::size_t>(extents[row] + 1) * ds::kVocab;
            file.write(reinterpret_cast<const char*>(logits.data() + begin),
                       static_cast<std::streamsize>(elems * sizeof(float)));
        }
        constexpr std::array<std::int32_t, kBatch> kPublished{};
        program.resolve_speculation(kPublished);
        rounds.push_back({{"extents", extents}, {"verify_ids", chains}});
    }
    file.close();
    close_rows(program, rows);
    return {{"tiers", program.experts().plan().tiers}, {"rounds", rounds}, {"vocab", ds::kVocab}};
}

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
namespace eo = ninfer::runtime::expert_offload;

// Inspect settled helper packets before the next forward can overwrite the mailbox. A routed
// ID not owned by the receiving bank is evidence of mirror dispatch only if stocked there.
nlohmann::json ranked_packets(const eo::ExpertHelper& bank, ds::ExpertTier owner,
                              const ds::ExpertPlacementPlan& plan,
                              const ds::ExpertRecordFiles& files, std::size_t mirror_bank,
                              std::size_t& copy_routes, std::size_t& mixed_packets) {
    nlohmann::json layers = nlohmann::json::array();
    for (std::uint32_t layer = 0; layer < ds::kLayers; ++layer) {
        const auto& active = files.active[layer];
        const auto ids     = bank.joined_a8_packet(layer).ids;
        std::optional<std::int32_t> first_tag;
        bool heterogeneous = false;
        for (const auto id : ids) {
            if (id == -1) { continue; }
            if (id < 0 || static_cast<std::size_t>(id) >= active.records.size()) {
                throw std::runtime_error("invalid expert ID in ranked-mirror packet");
            }
            const auto record =
                static_cast<std::size_t>(active.active_offset) + static_cast<std::size_t>(id);
            if (files.mixed_layers) {
                const auto tag =
                    ninfer::ops::iq_expert_codec_tag(files.mixed_layers->at(layer).at(id).codecs);
                if (first_tag) {
                    heterogeneous |= *first_tag != tag;
                } else {
                    first_tag = tag;
                }
            }
            if (plan.tiers.at(record) == owner) { continue; }
            if (!plan.mirrors.at(mirror_bank).at(record)) {
                throw std::runtime_error("ranked-mirror packet used an unstocked record");
            }
            ++copy_routes;
        }
        mixed_packets += static_cast<std::size_t>(heterogeneous);
        layers.push_back(ids);
    }
    return layers;
}

nlohmann::json ranked_mirror_parity(ds::Program& program, const ds::ExpertRecordFiles& files,
                                    const std::vector<std::vector<std::int32_t>>& prompts,
                                    const fs::path& path) {
    constexpr std::int32_t kWidth = kRankedDrafts + 1;
    const auto batch              = static_cast<std::int32_t>(prompts.size());
    const bool mixed              = files.mixed_layers.has_value();
    Rows rows =
        open_rows(program, prompts, batch, kWidth + 1, ds::LaneSampling{.top_logprobs = mixed});
    const auto& plan    = program.experts().plan();
    const auto& helpers = *program.expert_helpers();
    const auto& hot     = helpers.hot();
    const auto& cold    = helpers.helper(eo::ExpertHelperRole::Cold);

    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path, std::ios::binary);
    std::vector<float> logits(prompts.size() * kWidth * ds::kVocab);
    const auto write_logits = [&](std::int32_t columns) {
        const auto values = std::span(logits).first(static_cast<std::size_t>(columns) * ds::kVocab);
        program.copy_logits(columns, values);
        file.write(reinterpret_cast<const char*>(values.data()),
                   static_cast<std::streamsize>(values.size_bytes()));
    };
    const auto packets = [&] {
        std::size_t copies = 0;
        std::array<std::size_t, 2> mixed_packets{};
        auto hot_ids =
            ranked_packets(hot, ds::ExpertTier::Helper, plan, files, 0, copies, mixed_packets[0]);
        auto cold_ids = ranked_packets(cold, ds::ExpertTier::ColdHelper, plan, files, 1, copies,
                                       mixed_packets[1]);
        nlohmann::json report{{"hot_ids", std::move(hot_ids)},
                              {"cold_ids", std::move(cold_ids)},
                              {"copy_routes", copies}};
        if (mixed) { report["mixed_packets_by_bank"] = mixed_packets; }
        return report;
    };

    std::vector<ds::SampledToken> next(prompts.size());
    program.decode(rows.lanes, rows.anchors, next);
    write_logits(batch);
    auto decode         = packets();
    decode["input_ids"] = rows.anchors;
    for (std::size_t i = 0; i < next.size(); ++i) { rows.anchors[i] = next[i].token; }

    std::vector<std::array<std::int32_t, kWidth>> chains(prompts.size());
    const std::vector<std::int32_t> extents(prompts.size(), kRankedDrafts);
    const std::vector<float> temperatures(prompts.size(), 0.0F);
    const std::vector<std::uint8_t> capture(prompts.size(), 1);
    // All columns stay eligible. The callback records the actual draft IDs, including rejects.
    const ds::ChainMasks masks{
        .masked = capture,
        .fill =
            [&](std::size_t row, std::span<const std::int32_t> chain,
                std::span<std::uint32_t> words) {
                std::ranges::copy(chain, chains.at(row).begin());
                std::ranges::fill(words, ~std::uint32_t{0});
                return kWidth;
            },
    };
    const auto round = program.speculate(rows.lanes, rows.anchors, extents, temperatures, &masks);
    if (round.width != kWidth || !std::ranges::equal(round.extents, extents)) {
        throw std::runtime_error("ranked-mirror parity: DSpark verify shape changed");
    }
    const std::vector<std::int32_t> published(round.counts.begin(), round.counts.end());
    auto verify         = packets();
    verify["input_ids"] = chains;
    auto& output = verify["published_ids"] = nlohmann::json::array();
    for (std::size_t row = 0; row < published.size(); ++row) {
        output.push_back(
            round.tokens.subspan(row * kWidth, static_cast<std::size_t>(published[row])));
    }
    write_logits(batch * kWidth);
    if (mixed) {
        if (round.logprobs.size() != static_cast<std::size_t>(batch) * kWidth) {
            throw std::runtime_error(
                "mixed DSpark verify did not return its live log probabilities");
        }
        std::size_t checked = 0;
        double max_error    = 0.0;
        for (std::size_t row = 0; row < published.size(); ++row) {
            for (std::size_t col = 0; col < static_cast<std::size_t>(published[row]); ++col) {
                const auto index       = row * kWidth + col;
                const auto values      = std::span(logits).subspan(index * ds::kVocab, ds::kVocab);
                const double max_logit = std::ranges::max(values);
                double sum             = 0.0;
                for (const double value : values) { sum += std::exp(value - max_logit); }
                const auto token = round.tokens[index];
                if (token < 0 || token >= ds::kVocab) {
                    throw std::runtime_error("invalid mixed DSpark token");
                }
                const double expected = values[token] - max_logit - std::log(sum);
                const auto error      = std::abs(round.logprobs[index] - expected);
                if (!std::isfinite(error) || error > 1e-4) {
                    throw std::runtime_error(
                        "mixed DSpark log probability differs from its live verify column");
                }
                ++checked;
                max_error = std::max(max_error, error);
            }
        }
        const auto counts = verify.at("mixed_packets_by_bank").get<std::array<std::size_t, 2>>();
        if (counts[0] + counts[1] == 0 || checked == 0) {
            throw std::runtime_error("DSpark verification did not exercise mixed helper dispatch");
        }
        verify["checked_logprobs"]      = checked;
        verify["logprob_max_abs_error"] = max_error;
    }
    program.resolve_speculation(published);
    close_rows(program, rows);
    file.close();
    if (verify.at("copy_routes") == 0) {
        throw std::runtime_error("DSpark verification did not dispatch a stocked copy");
    }
    return {{"placement",
             {{"policy", "ranked-mirrors"},
              {"hot_pci", hot.pci()},
              {"cold_pci", cold.pci()},
              {"owners", plan.tiers},
              {"mirrors", plan.mirrors},
              {"mirror_bytes", plan.mirror_bytes},
              {"durable_bytes",
               {plan.device_bytes, plan.helper_bytes, plan.cold_helper_bytes, plan.host_bytes}}}},
            {"decode", std::move(decode)},
            {"verify", std::move(verify)},
            {"vocab", ds::kVocab}};
}
#endif

int run(const Options& o) {
    static_cast<void>(
        ninfer::targets::validate_expert_helper_option(o.helper_pcis, {}, "deepseek-v4.1-flash"));
    const auto prompts = read_prompts(o);
    const bool ranked  = !o.ranked_logits.empty();
    if (ranked && std::ranges::any_of(prompts, [](const auto& prompt) {
            return prompt.empty() || prompt.size() > std::size_t{kMaxContext - kRankedDrafts - 2};
        })) {
        throw std::invalid_argument(
            "ranked-mirror parity prompts must leave room for decode and verify");
    }
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(o.weights);
    const ds::LoadedModel model(reader, device, nullptr, o.expert_profile);
    constexpr std::int32_t kLanes = ds::kMaxLanes;
    const auto capacity           = o.kv_capacity.value_or(kLanes * kMaxContext);
    ds::Program program(
        model,
        ds::ProgramOptions{.engram_tier       = o.tier,
                           .lanes             = kLanes,
                           .kv_capacity_pages = static_cast<std::int32_t>(
                               ds::pages_for(static_cast<std::uint64_t>(capacity))),
                           .max_context        = kMaxContext,
                           .prefill_mode       = o.prefill_mode.value_or(ninfer::PrefillMode::Full),
                           .dspark             = o.dspark,
                           .expert_helper_pcis = o.helper_pcis,
                           .expert_helper_roles = std::nullopt,
                           .pair_placement = ranked ? ds::ExpertPairPlacementMode::RankedMirrors
                                                    : ds::ExpertPairPlacementMode::RankedBand},
        device);
    nlohmann::json summary;
    bool ok = true;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (ranked) {
        summary["ranked_mirror_parity"] =
            ranked_mirror_parity(program, model.expert_records(), prompts, o.ranked_logits);
    }
#endif
    if (o.greedy) { summary["greedy"] = greedy_gate(program, prompts, o.greedy_steps, ok); }
    if (o.accept) {
        summary["accept"] =
            accept_run(program, prompts, o.accept_rounds, o.draft_temperature, o.confidence_log);
    }
    if (o.probe_rows != 0) {
        summary["padding_probe"] = padding_probe(program, device, prompts, o.probe_rows, o.probe_k,
                                                 o.probe_cycles, o.draft_temperature, kMaxContext);
    }
    if (!o.padding_logits.empty()) {
        summary["padding_parity"] =
            padding_parity(program, prompts, o.padding_logits, o.draft_temperature);
    }
    if (o.speed) {
        summary["speed"] =
            speed_table(program, prompts, o.speed_rounds, o.draft_temperature, o.dspark ? 5 : 0);
    }
    summary["ok"] = ok;
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(o.out);
    output << summary.dump(1) << '\n';
    output.close();
    std::cout << summary.dump(1) << '\n';
    return ok ? 0 : 2;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(parse(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "ninfer_deepseek_v4_1_flash_dspark: " << error.what() << '\n';
        return 1;
    }
}
