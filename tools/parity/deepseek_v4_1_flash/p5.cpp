// P5 route invariants and Program decode speed of DeepSeek-V4.1-Flash
// (plans/deepseek-v4.1-flash.md Section 6.2): loads the artifact, the Engram tier and one
// 12-lane Program, then, over teacher-forced token streams cut from the given panels,
//
//   - solo:     each stream decoded alone (B = 1, graph replay), the reference;
//   - batched:  B = 2, 4 and 12 streams in one compact decode batch, against solo;
//   - eager:    B = 1 and 4 with the decode enqueue issued eagerly, against the graph runs
//               (bit-identical required);
//   - verify:   B = 2 streams verified W = 2, 4 and 8 columns at a time with a cycling accepted
//               count (the rejected columns' state writes must not reach later columns), against
//               solo; and graph against eager verify (bit-identical required);
//   - sampling: every greedy decode row's on-device sample against the argmax of its logits;
//   - speed:    p-less decode at temperature 1.5 at B = 1, 4, 8 and 12.
//
// Gates: bit identity for graph against eager, the argmax for greedy samples, and the route-floor
// envelope (kRouteFloorKl, kRouteFloorTop1) for batched and verify columns against solo. Writes a
// JSON summary and exits 2 when a gate fails.

#include "artifact/reader.h"
#include "core/expert_helper_pci.h"
#include "core/device.h"
#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/program.h"
#include "targets/startup_options.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace ds = ninfer::targets::deepseek_v4_1_flash;
namespace fs = std::filesystem;

constexpr std::string_view kUsage =
    R"(usage: ninfer_deepseek_v4_1_flash_p5 --weights PATH --engram-tier PATH --out FILE.json
                                     [--prompt N] [--steps S] [--speed-rounds R]
                                     [--expert-helper-pci ADDRESS] PANEL.json x 12

  PANEL.json   twelve token-id lists; stream l is panel l: its first N + 8 l tokens are the
               prompt and the next S tokens the teacher-forced decode inputs
  --prompt N   shortest prompt (default 1100)
  --steps S    decode steps per stream (default 32)
  --speed-rounds R  p-less decode rounds per speed cell (default 64)
  --expert-helper-pci ADDRESS  run the routed experts split with this R9700 expert helper
)";

constexpr std::int32_t kLanes = 12;
// Route-floor envelope for a different route (batched or verify columns against solo decode):
// the S7a prefill-against-decode floor on P3, mean KL 0.025 and top-1 0.964 (plans/
// deepseek-v4.1-flash.md Section 8.2), with the top-1 floor rounded down for 64-384-row panels.
constexpr double kRouteFloorKl   = 0.025;
constexpr double kRouteFloorTop1 = 0.95;

struct Options {
    fs::path weights;
    fs::path tier;
    fs::path out;
    std::int32_t prompt       = 1100;
    std::int32_t steps        = 32;
    std::int32_t speed_rounds = 64;
    std::vector<std::string> helper_pcis;
    std::vector<fs::path> panels;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        const auto take          = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::invalid_argument(std::string(a) + " needs a value"); }
            return argv[++i];
        };
        if (a == "--weights") {
            o.weights = take();
        } else if (a == "--engram-tier") {
            o.tier = take();
        } else if (a == "--out") {
            o.out = take();
        } else if (a == "--prompt") {
            o.prompt = std::stoi(take());
        } else if (a == "--steps") {
            o.steps = std::stoi(take());
        } else if (a == "--speed-rounds") {
            o.speed_rounds = std::stoi(take());
        } else if (a == "--expert-helper-pci") {
            ninfer::append_helper_pci(o.helper_pcis, take());
        } else if (a.starts_with("--")) {
            throw std::invalid_argument("unknown option " + std::string(a));
        } else {
            o.panels.emplace_back(a);
        }
    }
    if (o.weights.empty() || o.tier.empty() || o.out.empty() || o.panels.size() != kLanes ||
        o.prompt < 1 || o.steps < 8 || o.speed_rounds < 1) {
        throw std::invalid_argument("missing or invalid options\n" + std::string(kUsage));
    }
    return o;
}

struct Stream {
    std::vector<std::int32_t> prompt;
    std::vector<std::int32_t> inputs;
};

std::vector<Stream> read_streams(const Options& o) {
    std::vector<Stream> streams;
    for (std::size_t l = 0; l < o.panels.size(); ++l) {
        std::ifstream file(o.panels[l]);
        if (!file) { throw std::runtime_error("cannot read " + o.panels[l].string()); }
        const auto ids    = nlohmann::json::parse(file).get<std::vector<std::int32_t>>();
        const auto prompt = static_cast<std::size_t>(o.prompt) + 8 * l;
        if (ids.size() < prompt + static_cast<std::size_t>(o.steps)) {
            throw std::runtime_error(o.panels[l].string() + ": panel too short");
        }
        streams.push_back(
            Stream{.prompt = {ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(prompt)},
                   .inputs = {ids.begin() + static_cast<std::ptrdiff_t>(prompt),
                              ids.begin() + static_cast<std::ptrdiff_t>(prompt + o.steps)}});
    }
    return streams;
}

using Logits = std::vector<float>; // [129280]
// Per stream, per decode step: the logits after that step's input.
using Run = std::vector<std::vector<Logits>>;

std::int32_t argmax(std::span<const float> z) {
    return static_cast<std::int32_t>(std::max_element(z.begin(), z.end()) - z.begin());
}

ds::Lane open_and_prefill(ds::Program& program, const Stream& stream, std::int32_t extra) {
    const auto reserve =
        static_cast<std::int64_t>(stream.prompt.size() + stream.inputs.size()) + extra;
    const std::optional<ds::Lane> lane = program.open_lane(reserve, ds::LaneSampling{});
    if (!lane) { throw std::runtime_error("no lane free"); }
    std::span<const std::int32_t> rest = stream.prompt;
    while (!rest.empty()) {
        const ds::PrefillStep step = program.prefill_step(*lane, rest);
        rest                       = rest.subspan(static_cast<std::size_t>(step.consumed));
    }
    return *lane;
}

struct Check {
    std::int64_t sampling_mismatches = 0;
};

// Teacher-forced greedy decode of `ids` streams in one batch.
Run decode_run(ds::Program& program, const std::vector<Stream>& streams,
               std::span<const std::int32_t> ids, Check& check) {
    std::vector<ds::Lane> lanes;
    for (const std::int32_t id : ids) {
        lanes.push_back(open_and_prefill(program, streams[static_cast<std::size_t>(id)], 0));
    }
    const auto b     = lanes.size();
    const auto steps = streams[0].inputs.size();
    Run run(b, std::vector<Logits>(steps));
    std::vector<std::int32_t> tokens(b);
    std::vector<ds::SampledToken> next(b);
    std::vector<float> logits(static_cast<std::size_t>(ds::kVocab) * b);
    for (std::size_t s = 0; s < steps; ++s) {
        for (std::size_t i = 0; i < b; ++i) {
            tokens[i] = streams[static_cast<std::size_t>(ids[i])].inputs[s];
        }
        program.decode(lanes, tokens, next);
        program.copy_logits(static_cast<std::int32_t>(b), logits);
        for (std::size_t i = 0; i < b; ++i) {
            const std::span<const float> row(logits.data() + i * ds::kVocab, ds::kVocab);
            run[i][s].assign(row.begin(), row.end());
            if (next[i].token != argmax(row)) { ++check.sampling_mismatches; }
        }
    }
    for (const ds::Lane lane : lanes) { program.close_lane(lane); }
    return run;
}

struct Distance {
    std::int64_t rows      = 0;
    std::int64_t identical = 0;
    std::int64_t top1      = 0;
    double kl_sum          = 0.0;
    double kl_max          = 0.0;
    double abs_max         = 0.0;

    void add(std::span<const float> ref, std::span<const float> x) {
        ++rows;
        if (std::memcmp(ref.data(), x.data(), ref.size_bytes()) == 0) { ++identical; }
        if (argmax(ref) == argmax(x)) { ++top1; }
        double mr = -std::numeric_limits<double>::infinity();
        double mx = mr;
        for (std::size_t v = 0; v < ref.size(); ++v) {
            mr      = std::max(mr, static_cast<double>(ref[v]));
            mx      = std::max(mx, static_cast<double>(x[v]));
            abs_max = std::max(abs_max, std::abs(static_cast<double>(ref[v]) - x[v]));
        }
        double sr = 0.0;
        double sx = 0.0;
        for (std::size_t v = 0; v < ref.size(); ++v) {
            sr += std::exp(ref[v] - mr);
            sx += std::exp(x[v] - mx);
        }
        const double lr = mr + std::log(sr);
        const double lx = mx + std::log(sx);
        double kl       = 0.0;
        for (std::size_t v = 0; v < ref.size(); ++v) {
            const double a = ref[v] - lr;
            kl += std::exp(a) * (a - (x[v] - lx));
        }
        kl_sum += kl;
        kl_max = std::max(kl_max, kl);
    }

    [[nodiscard]] bool within_route_floor() const {
        return rows > 0 && kl_sum / static_cast<double>(rows) <= kRouteFloorKl &&
               static_cast<double>(top1) / static_cast<double>(rows) >= kRouteFloorTop1;
    }

    [[nodiscard]] nlohmann::json json() const {
        return {{"rows", rows},
                {"identical", identical},
                {"top1", rows > 0 ? static_cast<double>(top1) / static_cast<double>(rows) : 0.0},
                {"kl_mean", rows > 0 ? kl_sum / static_cast<double>(rows) : 0.0},
                {"kl_max", kl_max},
                {"abs_max", abs_max}};
    }
};

Distance compare(const Run& ref, std::span<const std::int32_t> ids, const Run& run) {
    Distance d;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        for (std::size_t s = 0; s < run[i].size(); ++s) {
            d.add(ref[static_cast<std::size_t>(ids[i])][s], run[i][s]);
        }
    }
    return d;
}

Distance compare(const Run& a, const Run& b) {
    Distance d;
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t s = 0; s < a[i].size(); ++s) { d.add(a[i][s], b[i][s]); }
    }
    return d;
}

// Verifies streams `ids` `width` columns at a time. Round r accepts a = 1 + r mod width columns:
// columns j < a carry the stream's tokens, the rejected columns j >= a a distractor token, so
// their state writes differ from what the next round writes at those positions and any leak of a
// rejected column shows in later logits. Returns, per stream, the logits of every accepted column
// at its step (empty at steps past the last full verify).
Run verify_run(ds::Program& program, const std::vector<Stream>& streams,
               std::span<const std::int32_t> ids, std::int32_t width) {
    constexpr std::int32_t kDistractor = 100;
    std::vector<ds::Lane> lanes;
    for (const std::int32_t id : ids) {
        lanes.push_back(open_and_prefill(program, streams[static_cast<std::size_t>(id)], width));
    }
    const auto b     = lanes.size();
    const auto steps = streams[0].inputs.size();
    Run run(b, std::vector<Logits>(steps));
    std::vector<std::int32_t> tokens(b * static_cast<std::size_t>(width));
    std::vector<float> logits(tokens.size() * ds::kVocab);
    std::vector<std::int32_t> accepted(b);
    std::size_t s = 0;
    for (std::int32_t round = 0; s + static_cast<std::size_t>(width) <= steps; ++round) {
        const std::int32_t a = 1 + round % width;
        for (std::size_t i = 0; i < b; ++i) {
            const auto& inputs = streams[static_cast<std::size_t>(ids[i])].inputs;
            for (std::int32_t j = 0; j < width; ++j) {
                tokens[i * width + j] = j < a ? inputs[s + j] : kDistractor;
            }
        }
        program.verify(lanes, tokens, width);
        program.copy_logits(static_cast<std::int32_t>(tokens.size()), logits);
        for (std::size_t i = 0; i < b; ++i) {
            for (std::int32_t j = 0; j < a; ++j) {
                const float* row = logits.data() + (i * width + j) * ds::kVocab;
                run[i][s + j].assign(row, row + ds::kVocab);
            }
            accepted[i] = a;
        }
        program.commit_verify(accepted);
        s += static_cast<std::size_t>(a);
    }
    for (const ds::Lane lane : lanes) { program.close_lane(lane); }
    return run;
}

Distance compare_verified(const Run& ref, std::span<const std::int32_t> ids, const Run& run) {
    Distance d;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        for (std::size_t s = 0; s < run[i].size(); ++s) {
            if (!run[i][s].empty()) { d.add(ref[static_cast<std::size_t>(ids[i])][s], run[i][s]); }
        }
    }
    return d;
}

double speed(ds::Program& program, const std::vector<Stream>& streams, std::int32_t batch,
             std::int32_t rounds) {
    ds::LaneSampling sampling;
    sampling.temperature = 1.5F;
    sampling.p_less      = true;
    std::vector<ds::Lane> lanes;
    std::vector<std::int32_t> tokens;
    for (std::int32_t i = 0; i < batch; ++i) {
        const Stream& stream = streams[static_cast<std::size_t>(i)];
        const auto reserve   = static_cast<std::int64_t>(stream.prompt.size()) + rounds + 1;
        const std::optional<ds::Lane> lane = program.open_lane(reserve, sampling);
        if (!lane) { throw std::runtime_error("no lane free"); }
        std::span<const std::int32_t> rest = stream.prompt;
        ds::PrefillStep step;
        while (!rest.empty()) {
            step = program.prefill_step(*lane, rest);
            rest = rest.subspan(static_cast<std::size_t>(step.consumed));
        }
        lanes.push_back(*lane);
        tokens.push_back(step.next.token);
    }
    std::vector<ds::SampledToken> next(lanes.size());
    // One warm-up round.
    program.decode(lanes, tokens, next);
    for (std::size_t i = 0; i < lanes.size(); ++i) { tokens[i] = next[i].token; }
    const auto start = std::chrono::steady_clock::now();
    for (std::int32_t r = 1; r < rounds; ++r) {
        program.decode(lanes, tokens, next);
        for (std::size_t i = 0; i < lanes.size(); ++i) { tokens[i] = next[i].token; }
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    for (const ds::Lane lane : lanes) { program.close_lane(lane); }
    return static_cast<double>(batch) * (rounds - 1) / seconds;
}

int run(const Options& o) {
    static_cast<void>(
        ninfer::targets::validate_expert_helper_option(o.helper_pcis, {}, "deepseek-v4.1-flash"));
    const std::vector<Stream> streams = read_streams(o);
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(o.weights);
    const ds::LoadedModel model(reader, device);
    constexpr std::int32_t kMaxContext = 4096;
    ds::Program program(model,
                        ds::ProgramOptions{.engram_tier        = o.tier,
                                           .lanes              = kLanes,
                                           .kv_capacity_tokens = std::int64_t{kLanes} * kMaxContext,
                                           .max_context        = kMaxContext,
                                           .max_verify_width   = 8,
                                           .expert_helper_pci  = o.helper_pcis.empty()
                                                                     ? std::string{}
                                                                     : o.helper_pcis.front()},
                        device);
    nlohmann::json summary;
    const ds::Program::Memory memory = program.memory();
    summary["experts"]               = {{"device_bytes", memory.expert_device_bytes},
                                        {"helper_bytes", memory.expert_helper_bytes},
                                        {"host_bytes", memory.expert_host_bytes}};
    Check check;
    bool ok = true;

    Run solo(kLanes);
    for (std::int32_t l = 0; l < kLanes; ++l) {
        const std::int32_t id[]           = {l};
        solo[static_cast<std::size_t>(l)] = std::move(decode_run(program, streams, id, check)[0]);
    }
    std::vector<std::int32_t> all(kLanes);
    std::iota(all.begin(), all.end(), 0);
    for (const std::int32_t b : {2, 4, 12}) {
        const std::span<const std::int32_t> ids(all.data(), static_cast<std::size_t>(b));
        const Run batched                     = decode_run(program, streams, ids, check);
        const Distance floor                  = compare(solo, ids, batched);
        summary["batched"][std::to_string(b)] = floor.json();
        ok                                    = ok && floor.within_route_floor();
        if (b == 4) {
            program.set_decode_execution(ds::DecodeExecution::Eager);
            const Run eager            = decode_run(program, streams, ids, check);
            const Distance d           = compare(batched, eager);
            summary["eager"]["4"]      = d.json();
            ok                         = ok && d.identical == d.rows;
            const std::int32_t first[] = {0};
            const Run eager_solo       = decode_run(program, streams, first, check);
            Run graph_solo(1);
            graph_solo[0]         = solo[0];
            const Distance d1     = compare(graph_solo, eager_solo);
            summary["eager"]["1"] = d1.json();
            ok                    = ok && d1.identical == d1.rows;
            program.set_decode_execution(ds::DecodeExecution::Graph);
        }
    }
    const std::span<const std::int32_t> pair(all.data(), 2);
    for (const std::int32_t w : {2, 4, 8}) {
        const Run verified                   = verify_run(program, streams, pair, w);
        const Distance floor                 = compare_verified(solo, pair, verified);
        summary["verify"][std::to_string(w)] = floor.json();
        ok                                   = ok && floor.within_route_floor();
        if (w == 4) {
            program.set_decode_execution(ds::DecodeExecution::Eager);
            const Run eager = verify_run(program, streams, pair, w);
            program.set_decode_execution(ds::DecodeExecution::Graph);
            Distance d;
            for (std::size_t i = 0; i < eager.size(); ++i) {
                for (std::size_t s = 0; s < eager[i].size(); ++s) {
                    if (!eager[i][s].empty()) { d.add(verified[i][s], eager[i][s]); }
                }
            }
            summary["verify_eager"]["4"] = d.json();
            ok                           = ok && d.identical == d.rows;
        }
    }
    summary["sampling_mismatches"] = check.sampling_mismatches;
    ok                             = ok && check.sampling_mismatches == 0;
    for (const std::int32_t b : {1, 4, 8, 12}) {
        summary["speed_p_less_1_5_tok_s"][std::to_string(b)] =
            speed(program, streams, b, o.speed_rounds);
    }
    summary["ok"] = ok;
    std::ofstream(o.out) << summary.dump(1) << '\n';
    std::cout << summary.dump(1) << '\n';
    return ok ? 0 : 2;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(parse(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "ninfer_deepseek_v4_1_flash_p5: " << error.what() << '\n';
        return 1;
    }
}
