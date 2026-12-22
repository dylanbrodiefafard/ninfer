// P5 route invariants and Program decode speed of DeepSeek-V4.1-Flash
// (plans/deepseek-v4.1-flash.md Section 6.2): loads the artifact, the Engram tier and one
// Program, then, over teacher-forced token streams cut from the given panels,
//
//   - solo:     each stream decoded alone (B = 1, graph replay), the reference;
//   - batched:  compact decode at B = 2, 4, 8, 12 and optionally 16, against solo;
//   - eager:    B = 1, 4 and optionally 16 with decode issued eagerly, against the graph runs
//               (bit-identical required);
//   - verify:   B = 2 streams verified W = 2, 4 and 8 columns at a time with a cycling accepted
//               count (the rejected columns' state writes must not reach later columns), against
//               solo; and graph against eager verify (bit-identical required);
//   - sampling: every greedy decode row's on-device sample against the argmax of its logits;
//   - speed:    p-less decode at temperature 1.5 at B = 1, 4, 8 and 12, either sampled or fed
//               the same panel continuations for comparisons that must not feed back samples.
//
// Gates: bit identity for graph against eager, the argmax for greedy samples, and the route-floor
// envelope (kRouteFloorKl, kRouteFloorTop1) for batched and verify columns against solo. Writes a
// JSON summary and exits 2 when a gate fails.
//
// With --expert-residency adaptive the Program moves records while the cells run (the policy's
// half-life and hysteresis are options, so a test can make it move on these panels); every pair
// that must be bit-identical (graph against eager) runs with movement held, so both see one
// residency, while batched and verify columns meet their envelope across moves.
//
// --exchange-test instead checks scripted exchanges (adaptive residency with a policy that plans
// nothing): teacher-forced decode of stream 0 gives the reference logits and routes; exchanges of
// routed records, one per record class where the placement allows, then run between the 5090 and
// the host pool (P <-> RAM) and, with the helper, between the helper's bank and the host pool and
// back (H <-> RAM, then the reverse exchange). After each phase every record's bytes are checked at
// their location (Program::verify_expert_residency) and the decode is repeated: P <-> RAM moves and
// the H <-> RAM round trip must reproduce the reference logits bit for bit (each record computed on
// its original side, from a new slot), the one-way H <-> RAM phase must stay in the route-floor
// envelope (moved records change side).

#include "artifact/reader.h"
#include "core/device.h"
#include "core/expert_helper_pci.h"
#include "ninfer/ops/iq_clamped_experts.h"
#include "runtime/expert_offload/expert_movement.h"
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
#    include "runtime/expert_offload/expert_helper_set.h"
#    include "resident_records.h"
#    include "stocked_copy_replay.h"
#endif
#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/program.h"
#include "targets/startup_options.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace ds = ninfer::targets::deepseek_v4_1_flash;
namespace eo = ninfer::runtime::expert_offload;
namespace fs = std::filesystem;

constexpr std::string_view kUsage =
    R"(usage: ninfer_deepseek_v4_1_flash_p5 --weights PATH --engram-tier PATH --out FILE.json
                                     [--lanes B] [--prompt N] [--steps S] [--speed-rounds R]
                                     [--teacher-forced-speed] [--expert-helper-pci ADDRESS]
                                     [--expert-residency static|adaptive] [--half-life LOOKUPS]
                                     [--hysteresis RATIO] [--exchange-test] [--logit-output FILE]
                                     PANEL.json ...

  PANEL.json   one token-id list per lane; its first N + 8 l tokens are the prompt for lane l,
               and the next S tokens are the teacher-forced decode inputs
  --lanes B    12 (default) or 16
  --prompt N   shortest prompt (default 1100)
  --steps S    decode steps per stream (default 32)
  --speed-rounds R  p-less decode rounds per speed cell including one warmup (default 64; 0 skips)
  --teacher-forced-speed  feed R panel continuation tokens per lane, ignoring sampled IDs
  --prefill-mode full|replay  run prompt steps in the selected mode (default full)
  --expert-helper-pci ADDRESS  select an R9700 by PCI address
  --expert-profile NAME        select cal1, code or decomp on the 1214 superset
  --expert-primary-pins auto|none|FILE  the decomp records the 5090 must own (default auto)
  --expert-placement-counts FILE  route counts that place the decomp records (default compiled)
  --expert-helper-margin MIB   64 to 512 (default) of two helpers' record budgets stay unallocated
  --pair-placement MODE        band (default), interleaved, symmetric-mirrors, ranked-mirrors,
                               or layer-balanced
  --expert-flex-mirrors        seed primary KV-backed mirrors of helper records
  --mirror-dispatch MODE       use (default), durable, or partition-only; keeps the seeded copies
  --live-flex-speed            service flex at each timed decode boundary (default holds refill)
  --kv-capacity N              pool tokens (49152 by default; 196608 with flex)
  --flex-pressure-test         also check full reservation, route floor and idle refill
  --expert-residency adaptive  move records while serving (default static)
  --half-life LOOKUPS, --hysteresis RATIO  the adaptive policy's (default the identity's)
  --exchange-test  scripted exchanges and their byte and logit checks only (adaptive)
  --check-stocked-copies  audit full decode and verify packets of a static ranked-mirror pair.
  --expert-map-in PATH    pin a decomp diagnostic run to this exact served row assignment.
  --expert-map-out PATH   write the exact startup owner and stock map for matching a control.
  --content-identity      include the selected continuation content identity in the report.
                       Replay every column that used a copy from fresh artifact records and
                       require identical BF16 partials and at least one Primary-to-helper route.
                       Requires --speed-rounds 0.
  --frontier-output FILE  exact FP32 prefill-frontier rows for each lane.
  --check-prefill-append  compare a short fresh prefill with an equivalent split append.
  --resident-only         read every resident expert record back from its cards, compare its bytes
                          and codec tag with the artifact, and run nothing else.
  --prefill-only          run only the direct frontiers and split-append comparison.
  --speed-only            skip numerical checks and measure decode, verify and prefill.
  --logit-output FILE  exact FP32 bytes of decode and verify logits, in run/round/column order
                     for cross-build comparisons; requires --speed-rounds 0 and static residency
)";

constexpr std::int32_t kBaselineLanes = 12;
// Route-floor envelope for a different route (batched or verify columns against solo decode):
// the S7a prefill-against-decode floor on P3, mean KL 0.025 and top-1 0.964 (plans/
// deepseek-v4.1-flash.md Section 8.2), with the top-1 floor rounded down for 64-384-row panels.
constexpr double kRouteFloorKl   = 0.025;
constexpr double kRouteFloorTop1 = 0.95;

enum class SpeedInput : std::uint8_t { Sampled, TeacherForced };

struct Options {
    fs::path weights;
    fs::path tier;
    fs::path out;
    fs::path logit_output, frontier_output;
    bool check_prefill_append = false;
    bool prefill_only         = false;
    bool speed_only           = false;
    fs::path map_in, map_out;
    bool content_identity = false;
    std::string expert_profile;
    std::string expert_primary_pins;
    std::string expert_placement_counts;
    std::optional<std::uint32_t> helper_margin_mib;
    bool check_stocked_copies        = false;
    bool resident_only               = false;
    std::int32_t lanes               = kBaselineLanes;
    std::int32_t prompt              = 1100;
    std::int32_t steps               = 32;
    std::int32_t speed_rounds        = 64;
    SpeedInput speed_input           = SpeedInput::Sampled;
    ninfer::PrefillMode prefill_mode = ninfer::PrefillMode::Full;
    std::vector<std::string> helper_pcis;
    ds::ExpertPairPlacementMode pair_placement = ds::ExpertPairPlacementMode::RankedBand;
    bool adaptive                              = false;
    bool exchange_test                         = false;
    bool flex_mirrors                          = false;
    bool flex_pressure                         = false;
    bool live_flex_speed                       = false;
    ds::MirrorDispatch mirror_dispatch         = ds::MirrorDispatch::UseCopies;
    std::optional<std::int64_t> kv_capacity;
    std::optional<double> half_life;
    std::optional<double> hysteresis;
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
        } else if (a == "--expert-profile") {
            o.expert_profile = take();
        } else if (a == "--expert-primary-pins") {
            o.expert_primary_pins = take();
        } else if (a == "--expert-placement-counts") {
            o.expert_placement_counts = take();
        } else if (a == "--expert-helper-margin") {
            o.helper_margin_mib = ninfer::parse_expert_helper_margin_flag(take());
        } else if (a == "--out") {
            o.out = take();
        } else if (a == "--logit-output") {
            o.logit_output = take();
            if (o.logit_output.empty()) {
                throw std::invalid_argument("--logit-output needs a nonempty path");
            }
        } else if (a == "--frontier-output") {
            o.frontier_output = take();
            if (o.frontier_output.empty()) {
                throw std::invalid_argument("--frontier-output needs a nonempty path");
            }
        } else if (a == "--check-prefill-append") {
            o.check_prefill_append = true;
        } else if (a == "--prefill-only") {
            o.prefill_only = true;
        } else if (a == "--speed-only") {
            o.speed_only = true;
        } else if (a == "--expert-map-in") {
            o.map_in = take();
        } else if (a == "--expert-map-out") {
            o.map_out = take();
        } else if (a == "--content-identity") {
            o.content_identity = true;
        } else if (a == "--check-stocked-copies") {
            o.check_stocked_copies = true;
        } else if (a == "--resident-only") {
            o.resident_only = true;
        } else if (a == "--lanes") {
            o.lanes = std::stoi(take());
        } else if (a == "--prompt") {
            o.prompt = std::stoi(take());
        } else if (a == "--steps") {
            o.steps = std::stoi(take());
        } else if (a == "--speed-rounds") {
            o.speed_rounds = std::stoi(take());
        } else if (a == "--prefill-mode") {
            o.prefill_mode = ninfer::parse_prefill_mode_flag(take());
        } else if (a == "--teacher-forced-speed") {
            o.speed_input = SpeedInput::TeacherForced;
        } else if (a == "--expert-helper-pci") {
            ninfer::append_helper_pci(o.helper_pcis, take());
        } else if (a == "--pair-placement") {
            const auto mode = take();
            if (mode == "band") {
                o.pair_placement = ds::ExpertPairPlacementMode::RankedBand;
            } else if (mode == "interleaved") {
                o.pair_placement = ds::ExpertPairPlacementMode::Interleaved;
            } else if (mode == "symmetric-mirrors") {
                o.pair_placement = ds::ExpertPairPlacementMode::SymmetricMirrors;
            } else if (mode == "ranked-mirrors") {
                o.pair_placement = ds::ExpertPairPlacementMode::RankedMirrors;
            } else if (mode == "layer-balanced") {
                o.pair_placement = ds::ExpertPairPlacementMode::LayerBalanced;
            } else {
                throw std::invalid_argument("--pair-placement must be band, interleaved, "
                                            "symmetric-mirrors, ranked-mirrors, or layer-balanced");
            }
        } else if (a == "--expert-flex-mirrors") {
            o.flex_mirrors = true;
        } else if (a == "--mirror-dispatch") {
            const auto mode = take();
            if (mode == "durable") {
                o.mirror_dispatch = ds::MirrorDispatch::DurableOnly;
            } else if (mode == "partition-only") {
                o.mirror_dispatch = ds::MirrorDispatch::PartitionOnly;
            } else if (mode != "use") {
                throw std::invalid_argument(
                    "--mirror-dispatch must be use, durable or partition-only");
            }
        } else if (a == "--live-flex-speed") {
            o.live_flex_speed = true;
        } else if (a == "--flex-pressure-test") {
            o.flex_pressure = true;
        } else if (a == "--kv-capacity") {
            o.kv_capacity = std::stoll(take());
        } else if (a == "--expert-residency") {
            const std::string mode = take();
            if (mode != "static" && mode != "adaptive") {
                throw std::invalid_argument("--expert-residency must be static or adaptive");
            }
            o.adaptive = mode == "adaptive";
        } else if (a == "--half-life") {
            o.half_life = std::stod(take());
        } else if (a == "--hysteresis") {
            o.hysteresis = std::stod(take());
        } else if (a == "--exchange-test") {
            o.exchange_test = true;
        } else if (a.starts_with("--")) {
            throw std::invalid_argument("unknown option " + std::string(a));
        } else {
            o.panels.emplace_back(a);
        }
    }
    if (o.exchange_test) { o.adaptive = true; }
    const bool use_pair = o.helper_pcis.size() == 2;
    if (!use_pair && o.pair_placement != ds::ExpertPairPlacementMode::RankedBand) {
        throw std::invalid_argument("pair placement requires two helpers");
    }
    if (o.helper_margin_mib && (!use_pair || o.adaptive)) {
        throw std::invalid_argument("P5 --expert-helper-margin requires a static helper pair");
    }
    if (o.adaptive && ds::stocks_ranked_mirrors(o.pair_placement)) {
        throw std::invalid_argument("ranked mirrors require static residency");
    }
    if (use_pair && (o.exchange_test || o.hysteresis)) {
        throw std::invalid_argument(
            "scripted RAM moves and RAM hysteresis are interim-layout controls");
    }
    if ((o.flex_mirrors && (o.helper_pcis.empty() || (o.adaptive && !use_pair))) ||
        ((o.flex_pressure || o.live_flex_speed) && !o.flex_mirrors)) {
        throw std::invalid_argument(
            "P5 needs static helpers or an adaptive pair for flex; the flex tests require flex");
    }
    const bool startup_mirrors =
        o.pair_placement == ds::ExpertPairPlacementMode::SymmetricMirrors ||
        ds::stocks_ranked_mirrors(o.pair_placement);
    if (o.mirror_dispatch != ds::MirrorDispatch::UseCopies &&
        ((!startup_mirrors && !o.flex_mirrors) || o.adaptive || o.live_flex_speed)) {
        throw std::invalid_argument("the P5 mirror dispatch controls need held, static copies");
    }
    if ((!o.map_in.empty() || !o.map_out.empty()) && (!use_pair || o.adaptive || o.flex_mirrors)) {
        throw std::invalid_argument("P5 expert maps require a static helper pair");
    }
    if (!o.map_in.empty() && o.expert_profile != "decomp") {
        throw std::invalid_argument("P5 pinned assignment requires explicit decomp");
    }
    const std::array outputs{o.out, o.logit_output, o.frontier_output, o.map_out};
    for (auto out = outputs.begin(); out != outputs.end(); ++out) {
        if (!out->empty() && std::find(out + 1, outputs.end(), *out) != outputs.end()) {
            throw std::invalid_argument("P5 outputs require distinct paths");
        }
    }
    if (o.check_stocked_copies &&
        (!ds::stocks_ranked_mirrors(o.pair_placement) || o.adaptive || o.flex_mirrors ||
         o.mirror_dispatch != ds::MirrorDispatch::UseCopies || o.speed_rounds != 0)) {
        throw std::invalid_argument("the stocked-copy check needs static ranked mirrors, copy "
                                    "dispatch, and no speed cells");
    }
    if (o.resident_only &&
        (!use_pair || o.adaptive || o.flex_mirrors || o.exchange_test || o.check_stocked_copies ||
         o.prefill_only || o.speed_only || o.speed_rounds != 0 || !o.logit_output.empty())) {
        throw std::invalid_argument(
            "resident-only needs a static helper pair, no other check and --speed-rounds 0");
    }
    if (o.prefill_only &&
        (!o.check_prefill_append || o.frontier_output.empty() || o.speed_rounds != 0 ||
         o.check_stocked_copies || o.exchange_test || !o.logit_output.empty() || o.adaptive)) {
        throw std::invalid_argument("prefill-only needs a static split-append and frontier panel");
    }
    if (o.speed_only &&
        (o.speed_rounds < 2 || o.speed_input != SpeedInput::TeacherForced || o.adaptive ||
         o.exchange_test || o.flex_pressure || o.check_prefill_append ||
         !o.frontier_output.empty() || !o.logit_output.empty() || o.lanes != 16 || !use_pair)) {
        throw std::invalid_argument(
            "speed-only needs static 16-lane teacher-forced timing with a helper pair");
    }
    if (o.kv_capacity &&
        (*o.kv_capacity < 4096 || *o.kv_capacity > std::int64_t{o.lanes} * ds::kMaxContext ||
         (o.flex_mirrors && *o.kv_capacity < 131072))) {
        throw std::invalid_argument(
            "P5 KV capacity is out of range (flex needs at least 131072 tokens)");
    }
    if (!o.logit_output.empty() && (o.adaptive || o.speed_rounds != 0 || o.logit_output == o.out)) {
        throw std::invalid_argument(
            "--logit-output requires static residency, --speed-rounds 0 and its own output path");
    }
    if ((!o.adaptive || o.exchange_test) && (o.half_life || o.hysteresis)) {
        throw std::invalid_argument(
            "--half-life and --hysteresis need policy-driven adaptive residency");
    }
    if ((o.lanes != kBaselineLanes && o.lanes != ds::kMaxLanes) || o.weights.empty() ||
        o.tier.empty() || o.out.empty() || o.panels.size() != static_cast<std::size_t>(o.lanes) ||
        o.prompt < 1 || o.steps < 8 || o.speed_rounds < 0 ||
        (o.speed_input == SpeedInput::TeacherForced && o.speed_rounds < 2)) {
        throw std::invalid_argument("missing or invalid options\n" + std::string(kUsage));
    }
    return o;
}

struct Stream {
    std::vector<std::int32_t> prompt;
    std::vector<std::int32_t> inputs;
    std::vector<std::int32_t> speed_inputs;
};

std::vector<Stream> read_streams(const Options& o) {
    const auto forced   = o.speed_input == SpeedInput::TeacherForced ? o.speed_rounds : 0;
    const auto required = static_cast<std::size_t>(std::max(o.steps, forced));
    std::vector<Stream> streams;
    for (std::size_t l = 0; l < o.panels.size(); ++l) {
        std::ifstream file(o.panels[l]);
        if (!file) { throw std::runtime_error("cannot read " + o.panels[l].string()); }
        const auto ids    = nlohmann::json::parse(file, /*cb=*/nullptr, /*allow_exceptions=*/true,
                                                  /*ignore_comments=*/false)
                                .get<std::vector<std::int32_t>>();
        const auto prompt = static_cast<std::size_t>(o.prompt) + 8 * l;
        if (ids.size() < prompt + required) {
            throw std::runtime_error(o.panels[l].string() + ": panel too short");
        }
        const auto first = ids.begin() + static_cast<std::ptrdiff_t>(prompt);
        streams.push_back(Stream{.prompt       = {ids.begin(), first},
                                 .inputs       = {first, first + o.steps},
                                 .speed_inputs = {first, first + forced}});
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
        const ds::PrefillStep step = program.prefill_step(*lane, rest, ds::TurnCheckpoint::Skip);
        rest                       = rest.subspan(static_cast<std::size_t>(step.consumed));
    }
    return *lane;
}

// copy_logits expands BF16 to FP32; writing complete rows preserves every represented bit.
class LogitOutput {
public:
    explicit LogitOutput(const fs::path& path) {
        if (!path.empty()) {
            file_.exceptions(std::ios::badbit | std::ios::failbit);
            file_.open(path, std::ios::binary);
        }
    }

    void write(std::span<const float> rows) {
        if (file_.is_open()) {
            file_.write(reinterpret_cast<const char*>(rows.data()),
                        static_cast<std::streamsize>(rows.size_bytes()));
        }
    }

    void finish() {
        if (file_.is_open()) { file_.close(); }
    }

private:
    std::ofstream file_;
};

struct Check {
    LogitOutput logits;
    std::int64_t sampling_mismatches = 0;
};

Run decode_reserved(ds::Program& program, const std::vector<Stream>& streams,
                    std::span<const std::int32_t> ids, std::span<const ds::Lane> lanes,
                    Check& check) {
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
        check.logits.write(logits);
        for (std::size_t i = 0; i < b; ++i) {
            const std::span<const float> row(logits.data() + i * ds::kVocab, ds::kVocab);
            run[i][s].assign(row.begin(), row.end());
            if (next[i].token != argmax(row)) { ++check.sampling_mismatches; }
        }
    }
    return run;
}

// Teacher-forced greedy decode of `ids` streams in one batch.
Run decode_run(ds::Program& program, const std::vector<Stream>& streams,
               std::span<const std::int32_t> ids, Check& check) {
    std::vector<ds::Lane> lanes;
    for (const std::int32_t id : ids) {
        lanes.push_back(open_and_prefill(program, streams[static_cast<std::size_t>(id)], 0));
    }
    Run result = decode_reserved(program, streams, ids, lanes, check);
    for (const ds::Lane lane : lanes) { program.close_lane(lane); }
    return result;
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

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
namespace ops = ninfer::ops;

int check_stocked_copies(ds::Program& program, const Options& o, const std::vector<Stream>& streams,
                         const ninfer::artifact::Reader& reader, const ds::ExpertRecordFiles& files,
                         nlohmann::json& summary) {
    constexpr std::int32_t kVerifyWidth = 4;
    const auto& plan                    = program.experts().plan();
    const auto& helpers                 = *program.expert_helpers();
    const std::array banks{&helpers.hot(), &helpers.helper(eo::ExpertHelperRole::Cold)};
    constexpr std::array kBankOwners{ds::ExpertTier::Helper, ds::ExpertTier::ColdHelper};
    const bool mixed = files.mixed_layers.has_value();
    using Replay     = ninfer::parity::StockedCopyReplay;
    std::array<std::vector<ds::ExpertRecordFile>, ds::kLayers> file_records;
    for (std::size_t layer = 0; layer < file_records.size(); ++layer) {
        file_records[layer] = files.layer_records(layer);
    }
    std::array<std::unique_ptr<Replay>, banks.size()> replay;

    struct Evidence {
        std::array<std::size_t, ninfer::kMaxExpertHelpers> packets{}, mixed_packets{},
            copy_routes{};
        std::array<std::uint64_t, 3> read_bytes_by_side{};
    };

    const auto audit = [&](std::int32_t columns, Evidence& evidence) {
        const auto layer_stride = static_cast<std::size_t>(columns) * ds::kRoutes;
        std::vector<std::int32_t> ids(layer_stride * ds::kLayers);
        program.copy_route_ids(columns, ids);
        for (std::uint32_t layer = 0; layer < ds::kLayers; ++layer) {
            const auto& layer_view = files.active[layer];
            const auto first       = static_cast<std::size_t>(layer_view.active_offset);
            const auto width       = static_cast<std::int32_t>(layer_view.records.size());
            const auto durable = std::span(plan.tiers).subspan(first, layer_view.records.size());
            std::array<ds::ExpertTier, ops::kIqExpertsPerLayer> selected;
            std::ranges::copy(durable, selected.begin());
            const std::array packets{banks[0]->joined_a8_packet(layer),
                                     banks[1]->joined_a8_packet(layer)};
            for (std::size_t bank = 0; bank < banks.size(); ++bank) {
                for (const auto id : packets[bank].ids) {
                    if (id == -1) { continue; }
                    if (id < 0 || id >= width) {
                        throw std::runtime_error("invalid expert ID in joined packet");
                    }
                    const auto expert = static_cast<std::size_t>(id);
                    if (durable[expert] != kBankOwners[bank] &&
                        !plan.mirrors[bank][first + expert]) {
                        throw std::runtime_error("joined packet used a nonstocked assignment");
                    }
                    selected[expert] = kBankOwners[bank];
                }
            }
            // Charge distinct encoded reads, not job counts or one layer-default stride.
            std::bitset<ops::kIqExpertsPerLayer> read;
            for (const auto id : std::span(ids).subspan(layer * layer_stride, layer_stride)) {
                if (id == ops::kInactiveExpertRoute) { continue; }
                if (id < 0 || id >= width) {
                    throw std::runtime_error("invalid router ID in audit");
                }
                const auto row = static_cast<std::size_t>(id);
                if (read.test(row)) { continue; }
                read.set(row);
                const auto side = selected[row] == kBankOwners[0]   ? 1U
                                  : selected[row] == kBankOwners[1] ? 2U
                                                                    : 0U;
                evidence.read_bytes_by_side[side] +=
                    file_records[layer][row].gate_up.bytes + file_records[layer][row].down.bytes;
            }
            // Reconstruct each compact ID plane from the full router output and the witnessed
            // assignment. The scan also rejects an expert present in both banks' packets.
            for (std::size_t bank = 0; bank < banks.size(); ++bank) {
                const auto& packet  = packets[bank];
                std::size_t compact = 0;
                bool copied         = false;
                for (std::size_t col = 0; col < static_cast<std::size_t>(columns); ++col) {
                    const auto router = std::span(ids).subspan(
                        layer * layer_stride + col * ds::kRoutes, ds::kRoutes);
                    std::array<std::int32_t, ds::kRoutes> want;
                    want.fill(-1);
                    bool active = false;
                    for (std::size_t route = 0; route < router.size(); ++route) {
                        const auto id = router[route];
                        if (id == ops::kInactiveExpertRoute) { continue; }
                        if (id < 0 || id >= width) {
                            throw std::runtime_error("invalid expert ID in router output");
                        }
                        const auto expert = static_cast<std::size_t>(id);
                        if (selected[expert] != kBankOwners[bank]) { continue; }
                        want[route] = id;
                        active      = true;
                        copied |= selected[expert] != durable[expert];
                        evidence.copy_routes[bank] +=
                            static_cast<std::size_t>(selected[expert] != durable[expert]);
                    }
                    if (!active) { continue; }
                    const auto offset = compact * ds::kRoutes;
                    if (offset >= packet.ids.size() ||
                        !std::ranges::equal(want, packet.ids.subspan(offset, ds::kRoutes))) {
                        throw std::runtime_error("stocked-copy packet differs from router columns");
                    }
                    ++compact;
                }
                if (compact * ds::kRoutes != packet.ids.size() ||
                    packet.extent != static_cast<std::uint32_t>(columns)) {
                    throw std::runtime_error("stocked-copy packet geometry differs from the round");
                }
                if (copied) {
                    if (!replay[bank]) {
                        replay[bank] = std::make_unique<Replay>(
                            *banks[bank], o.lanes * kVerifyWidth, plan.tiers.size(),
                            mixed ? ops::IqExpertSchedule::Mixed
                                  : ops::IqExpertSchedule::Homogeneous);
                    }
                    ++evidence.packets[bank];
                    evidence.mixed_packets[bank] += static_cast<std::size_t>(
                        replay[bank]->audit(reader, layer, first, file_records[layer], packet));
                }
            }
        }
    };
    const auto run = [&](std::int32_t width) {
        Evidence evidence;
        std::vector<ds::Lane> lanes;
        lanes.reserve(streams.size());
        for (const auto& stream : streams) {
            lanes.push_back(open_and_prefill(program, stream, 0));
        }
        std::vector<std::int32_t> tokens(lanes.size() * static_cast<std::size_t>(width));
        std::vector<ds::SampledToken> next(lanes.size());
        const std::vector<std::int32_t> accepted(lanes.size(), width);
        for (std::int32_t step = 0; step + width <= o.steps; step += width) {
            for (std::size_t lane = 0; lane < lanes.size(); ++lane) {
                for (std::int32_t col = 0; col < width; ++col) {
                    tokens[lane * width + col] =
                        streams[lane]
                            .inputs[static_cast<std::size_t>(step) + static_cast<std::size_t>(col)];
                }
            }
            if (width == 1) {
                program.decode(lanes, tokens, next);
            } else {
                program.verify(lanes, tokens, width);
                program.commit_verify(accepted);
            }
            audit(o.lanes * width, evidence);
        }
        for (const auto lane : lanes) { program.close_lane(lane); }
        return evidence;
    };
    const auto decode  = run(1);
    const auto verify  = run(kVerifyWidth);
    const auto qualify = [&](const char* phase, const Evidence& evidence) {
        summary[phase] = {{"copy_routes_by_bank", evidence.copy_routes},
                          {"exact_packets_by_bank", evidence.packets},
                          {"mixed_copy_packets_by_bank", evidence.mixed_packets},
                          {"distinct_read_bytes_by_side", evidence.read_bytes_by_side}};
        if (mixed) {
            return std::ranges::all_of(evidence.mixed_packets, [](auto n) { return n != 0; });
        }
        return std::ranges::any_of(evidence.packets, [](auto n) { return n != 0; });
    };
    const bool decode_ok = qualify("copy_decode", decode);
    const bool verify_ok = qualify("copy_verify", verify);
    return decode_ok && verify_ok ? 0 : 1;
}
#endif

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
               std::span<const std::int32_t> ids, std::int32_t width, LogitOutput& output) {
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
        output.write(logits);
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
             std::int32_t rounds, bool live_flex_speed, const std::function<void()>& observe = {}) {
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
            step = program.prefill_step(*lane, rest, ds::TurnCheckpoint::Skip);
            rest = rest.subspan(static_cast<std::size_t>(step.consumed));
        }
        lanes.push_back(*lane);
        tokens.push_back(step.next.token);
    }
    const bool forced = !streams.front().speed_inputs.empty();
    std::vector<std::int32_t> blocks;
    if (forced) {
        blocks.reserve(static_cast<std::size_t>(rounds) * lanes.size());
        for (std::int32_t r = 0; r < rounds; ++r) {
            for (std::size_t i = 0; i < lanes.size(); ++i) {
                blocks.push_back(streams[i].speed_inputs[static_cast<std::size_t>(r)]);
            }
        }
    }
    std::vector<ds::SampledToken> next(lanes.size());
    const auto decode = [&](std::int32_t r) {
        if (forced) {
            const auto first = static_cast<std::size_t>(r) * lanes.size();
            program.decode(lanes, std::span(blocks).subspan(first, lanes.size()), next);
        } else {
            program.decode(lanes, tokens, next);
            for (std::size_t i = 0; i < lanes.size(); ++i) { tokens[i] = next[i].token; }
        }
        if (live_flex_speed) { program.poll_decode_expert_refill(); }
    };
    decode(0); // Warm up using the first input block, outside the timed interval.
    const auto start = std::chrono::steady_clock::now();
    for (std::int32_t r = 1; r < rounds; ++r) { decode(r); }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (observe) { observe(); }
    for (const ds::Lane lane : lanes) { program.close_lane(lane); }
    return static_cast<double>(batch) * (rounds - 1) / seconds;
}

// Sampled prefill leaves its actual head row in the Program, before any decode consumes it.
bool check_frontier(ds::Program& program, const std::vector<Stream>& streams, const Options& o,
                    const ds::ExpertRecordFiles& files, nlohmann::json& summary) {
    if (o.frontier_output.empty() && !o.check_prefill_append) { return true; }
    LogitOutput output(o.frontier_output);
    Logits row(ds::kVocab);
    if (!o.frontier_output.empty()) {
        for (const auto& stream : streams) {
            const auto lane = open_and_prefill(program, stream, 0);
            program.copy_logits(1, row);
            output.write(row);
            program.close_lane(lane);
        }
    }
    output.finish();
    if (!o.check_prefill_append) { return true; }
    // Stay inside the replay window so fresh prefill and split append execute the same model
    // recurrence. Bounded replay of a longer single append is not the split-append oracle.
    constexpr std::size_t kPrompt   = 128;
    constexpr std::size_t kBoundary = 64;
    Logits reference(ds::kVocab);
    Distance distance;
    std::array<std::size_t, 2> mixed_helper_layers{};
    for (const auto& stream : streams) {
        if (stream.prompt.size() < kPrompt) { throw std::invalid_argument("short append panel"); }
        const auto tokens = std::span(stream.prompt).first(kPrompt);
        const auto replay = [&](bool split, Logits& logits) {
            const auto lane = program.open_lane(kPrompt, ds::LaneSampling{});
            if (!lane) { throw std::runtime_error("no lane free for frontier comparison"); }
            if (split) {
                const auto prefix =
                    program.prefill_step(*lane, tokens.first(kBoundary), ds::TurnCheckpoint::Skip);
                if (!prefix.complete) { throw std::logic_error("incomplete append prefix"); }
            }
            const auto step = program.prefill_step(*lane, tokens.subspan(split ? kBoundary : 0),
                                                   ds::TurnCheckpoint::Skip);
            if (!step.complete) { throw std::logic_error("incomplete short frontier"); }
            program.copy_logits(1, logits);
            if (o.prefill_only && !split && files.mixed_layers) {
                const auto& rows = *files.mixed_layers;
                const auto& plan = program.experts().plan();
                constexpr std::array sides{ds::ExpertTier::Helper, ds::ExpertTier::ColdHelper};
                constexpr std::size_t stride = kPrompt * ds::kRoutes;
                std::vector<std::int32_t> ids(ds::kLayers * stride);
                program.copy_route_ids(kPrompt, ids);
                for (std::size_t l = 0; l < rows.size(); ++l) {
                    const auto& layer = files.active[l];
                    std::array<std::set<ninfer::ops::IqExpertCodecPair>, sides.size()> codecs;
                    for (const auto id : std::span(ids).subspan(l * stride, stride)) {
                        if (id < 0) { continue; }
                        const auto expert = static_cast<std::size_t>(id);
                        const auto side   = plan.tiers.at(layer.active_offset + expert);
                        for (std::size_t bank = 0; bank < sides.size(); ++bank) {
                            if (side == sides[bank]) {
                                codecs[bank].insert(rows[l].at(expert).codecs);
                            }
                        }
                    }
                    for (std::size_t bank = 0; bank < sides.size(); ++bank) {
                        mixed_helper_layers[bank] +=
                            static_cast<std::size_t>(codecs[bank].size() > 1);
                    }
                }
            }
            program.close_lane(*lane);
        };
        replay(false, reference);
        replay(true, row);
        distance.add(reference, row);
    }
    summary["split_append_frontier"] = distance.json();
    if (o.prefill_only) {
        summary["mixed_full_prefill_layers_by_bank"] = mixed_helper_layers;
        if (std::ranges::none_of(mixed_helper_layers, [](auto count) { return count > 0; })) {
            return false;
        }
    }
    return distance.within_route_floor();
}

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
// Observe one settled round outside the clock. Payload bytes are a distinct-record service
// estimate, not measured bus traffic. Class counts sum the projection buckets across layers.
nlohmann::json observe_speed_round(ds::Program& program, const ds::ExpertRecordFiles& files,
                                   std::int32_t columns) {
    constexpr std::array sides{ds::ExpertTier::Device, ds::ExpertTier::Helper,
                               ds::ExpertTier::ColdHelper};
    const auto& plan    = program.experts().plan();
    const auto* helpers = program.expert_helpers();
    const auto stride   = static_cast<std::size_t>(columns) * ds::kRoutes;
    std::vector<std::int32_t> ids(ds::kLayers * stride);
    program.copy_route_ids(columns, ids);
    std::array<std::uint64_t, sides.size()> bytes{}, planned{}, active{};
    std::array<std::size_t, 2> compact_columns{};
    for (std::uint32_t l = 0; l < files.active.size(); ++l) {
        const auto offset  = static_cast<std::size_t>(files.active[l].active_offset);
        const auto records = files.layer_records(l);
        std::array<ds::ExpertTier, ninfer::ops::kIqExpertsPerLayer> selected;
        std::ranges::copy_n(plan.tiers.begin() + offset, records.size(), selected.begin());
        if (helpers != nullptr) {
            const std::array packets{
                helpers->hot().joined_a8_packet(l),
                helpers->helper(eo::ExpertHelperRole::Cold).joined_a8_packet(l)};
            for (std::size_t bank = 0; bank < packets.size(); ++bank) {
                compact_columns[bank] += packets[bank].ids.size() / ds::kRoutes;
                for (const auto id : packets[bank].ids) {
                    if (id >= 0) { selected.at(static_cast<std::size_t>(id)) = sides[bank + 1]; }
                }
            }
        }
        std::bitset<ninfer::ops::kIqExpertsPerLayer> routed;
        for (const auto id : std::span(ids).subspan(l * stride, stride)) {
            if (id >= 0) { routed.set(static_cast<std::size_t>(id)); }
        }
        for (std::size_t side = 0; side < sides.size(); ++side) {
            std::set<ninfer::ops::IqExpertCodec> planned_gate, planned_down, active_gate,
                active_down;
            for (std::size_t row = 0; row < records.size(); ++row) {
                const auto& record = records[row];
                if (plan.tiers[offset + row] == sides[side] ||
                    (side != 0 && plan.mirrors[side - 1][offset + row])) {
                    planned_gate.insert(record.codecs.gate_up);
                    planned_down.insert(record.codecs.down);
                }
                if (routed.test(row) && selected[row] == sides[side]) {
                    active_gate.insert(record.codecs.gate_up);
                    active_down.insert(record.codecs.down);
                    bytes[side] += record.gate_up.bytes + record.down.bytes;
                }
            }
            planned[side] += planned_gate.size() + planned_down.size();
            active[side] += active_gate.size() + active_down.size();
        }
    }
    return {{"columns", columns},
            {"estimated_distinct_encoded_bytes_by_side", bytes},
            {"planned_projection_classes_by_side", planned},
            {"active_projection_classes_by_side", active},
            {"summed_compact_columns_by_bank", compact_columns}};
}
#endif

void run_speed_only(ds::Program& program, const std::vector<Stream>& streams, const Options& o,
                    const ds::ExpertRecordFiles& files, nlohmann::json& report) {
    using Clock = std::chrono::steady_clock;
    for (const auto batch : {1, 4, 8, 12, 16}) {
        const double rate = speed(program, streams, batch, o.speed_rounds, o.live_flex_speed, [&] {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
            report["untimed_decode_routes"][std::to_string(batch)] =
                observe_speed_round(program, files, batch);
#else
            static_cast<void>(files);
#endif
        });
        report["teacher_forced"][std::to_string(batch)] = {{"tokens_per_second", rate},
                                                           {"ms_per_round", 1000.0 * batch / rate},
                                                           {"warmup_rounds", 1},
                                                           {"timed_rounds", o.speed_rounds - 1}};
    }
    const auto prefill = [&] {
        const auto lane = open_and_prefill(program, streams.front(), 0);
        program.close_lane(lane);
    };
    prefill();
    const auto start = Clock::now();
    prefill();
    report["prefill"] = {
        {"tokens", streams.front().prompt.size()},
        {"milliseconds", std::chrono::duration<double, std::milli>(Clock::now() - start).count()}};
    constexpr std::int32_t kWidth = 4;
    for (const std::int32_t batch : {11, 12, 13}) {
        std::vector<ds::Lane> lanes;
        std::vector<std::int32_t> tokens;
        const auto rounds = o.speed_rounds / kWidth;
        if (rounds < 2) { throw std::invalid_argument("too few verify rounds"); }
        for (std::int32_t i = 0; i < batch; ++i) {
            const auto& stream = streams[static_cast<std::size_t>(i)];
            lanes.push_back(open_and_prefill(program, stream, o.speed_rounds));
        }
        const std::vector accepted(lanes.size(), kWidth);
        const auto round = [&](std::int32_t r) {
            tokens.clear();
            for (std::size_t i = 0; i < lanes.size(); ++i) {
                const auto first = streams[i].speed_inputs.begin() + std::ptrdiff_t{r} * kWidth;
                tokens.insert(tokens.end(), first, first + kWidth);
            }
            program.verify(lanes, tokens, kWidth);
            program.commit_verify(accepted);
        };
        round(0);
        const auto begin = Clock::now();
        for (std::int32_t r = 1; r < rounds; ++r) { round(r); }
        const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        report["untimed_verify_routes"][std::to_string(batch * kWidth)] =
            observe_speed_round(program, files, batch * kWidth);
#endif
        for (const auto lane : lanes) { program.close_lane(lane); }
        report["verify"][std::to_string(batch * kWidth)] = {{"timed_rounds", rounds - 1},
                                                            {"ms_per_round", ms / (rounds - 1)}};
    }
}

// Runs `cells` with movement held (no move commits), after the in-flight work has settled, so
// every forward of the cells reads one residency; static residency runs them as they are.
template <typename F>
void held(ds::Program& program, F&& cells) {
    if (program.expert_movement() != nullptr || !program.experts().pair_records().empty()) {
        program.settle_expert_movement();
    }
    program.hold_expert_movement(true);
    try {
        cells();
    } catch (...) {
        program.hold_expert_movement(false);
        throw;
    }
    program.hold_expert_movement(false);
}

// Teacher-forced decode of `stream` (one decode forward per input, AppendRoute::Decode) with
// movement held: the logits after every input and how often each record was routed.
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
struct Forced {
    std::vector<Logits> logits;
    std::vector<std::int64_t> routed;
};

Forced forced_decode(ds::Program& program, const Stream& stream) {
    Forced out;
    out.routed.assign(static_cast<std::size_t>(ds::kLayers) * ds::kExperts, 0);
    const ds::Program::LogitsSink logits = [&](std::int64_t, std::span<const float> row) {
        out.logits.emplace_back(row.begin(), row.end());
    };
    const ds::Program::RouteSink routes = [&](std::int64_t, std::int32_t tokens,
                                              std::span<const std::int32_t> ids) {
        // ids [40][tokens][6]
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto layer = i / (static_cast<std::size_t>(tokens) * ds::kRoutes);
            ++out.routed[layer * ds::kExperts + static_cast<std::size_t>(ids[i])];
        }
    };
    held(program, [&] {
        const ds::Lane lane = open_and_prefill(program, stream, 0);
        program.append(lane, stream.inputs,
                       ds::Program::Append{.route      = ds::Program::AppendRoute::Decode,
                                           .all_logits = true,
                                           .logits     = &logits,
                                           .routes     = &routes});
        program.close_lane(lane);
    });
    return out;
}

// Per record class, the most routed record at `from` and the most routed at `to` (both routed,
// neither already taken), as the exchange (up from `from`, down from `to`).
std::vector<eo::ExpertExchange> pick_exchanges(const eo::ExpertDirectory& directory,
                                               const std::vector<std::int64_t>& routed,
                                               eo::ExpertLocation from, eo::ExpertLocation to,
                                               eo::ExpertExchangeKind kind) {
    std::vector<eo::ExpertExchange> out;
    for (std::size_t c = 0; c < directory.classes(); ++c) {
        std::int32_t up = -1, down = -1;
        for (std::int32_t code = 0; code < directory.records(); ++code) {
            if (eo::index_of(directory.record_class(code)) != c ||
                routed[static_cast<std::size_t>(code)] == 0) {
                continue;
            }
            const auto better = [&](std::int32_t incumbent) {
                return incumbent < 0 || routed[static_cast<std::size_t>(code)] >
                                            routed[static_cast<std::size_t>(incumbent)];
            };
            if (directory.location(code) == from && better(up)) { up = code; }
            if (directory.location(code) == to && better(down)) { down = code; }
        }
        if (up >= 0 && down >= 0) { out.push_back({.kind = kind, .up = up, .down = down}); }
    }
    return out;
}

// Requests the exchanges, settles them and checks that each swapped its records' locations and
// that every record's bytes are intact.
nlohmann::json run_exchanges(ds::Program& program, const std::vector<eo::ExpertExchange>& plan) {
    eo::ExpertMovement& movement      = *program.expert_movement();
    const eo::ExpertDirectory& before = *program.experts().directory();
    std::vector<std::pair<eo::ExpertLocation, eo::ExpertLocation>> locations;
    for (const eo::ExpertExchange& x : plan) {
        locations.emplace_back(before.location(x.up), before.location(x.down));
        movement.request(x);
    }
    const std::int64_t completed = movement.stats().completed[0] + movement.stats().completed[1];
    program.settle_expert_movement();
    const eo::ExpertDirectory& after = *program.experts().directory();
    for (std::size_t i = 0; i < plan.size(); ++i) {
        if (after.location(plan[i].up) != locations[i].second ||
            after.location(plan[i].down) != locations[i].first) {
            throw std::runtime_error("exchange of records " + std::to_string(plan[i].up) + " and " +
                                     std::to_string(plan[i].down) + " did not complete");
        }
    }
    const std::int32_t verified = program.verify_expert_residency();
    return {
        {"exchanges", static_cast<std::int64_t>(plan.size())},
        {"completed", movement.stats().completed[0] + movement.stats().completed[1] - completed},
        {"verified_records", verified}};
}

Distance compare_forced(const Forced& ref, const Forced& run) {
    Distance d;
    for (std::size_t s = 0; s < ref.logits.size(); ++s) { d.add(ref.logits[s], run.logits[s]); }
    return d;
}

int exchange_test(ds::Program& program, const std::vector<Stream>& streams,
                  nlohmann::json& summary) {
    bool ok                        = true;
    const Forced reference         = forced_decode(program, streams[0]);
    const eo::ExpertDirectory& dir = *program.experts().directory();
    // Phase 1: 5090 <-> host pool, both computed on the 5090 before and after.
    const auto primary =
        pick_exchanges(dir, reference.routed, eo::ExpertLocation::Ram, eo::ExpertLocation::Primary,
                       eo::ExpertExchangeKind::PrimaryRam);
    summary["primary_ram"] = run_exchanges(program, primary);
    const Distance d1      = compare_forced(reference, forced_decode(program, streams[0]));
    summary["primary_ram"]["logits"] = d1.json();
    ok                               = ok && !primary.empty() && d1.identical == d1.rows;
    // Phase 2 (with a helper; otherwise no record is in H and no exchange is picked): helper bank
    // <-> host pool, then back.
    const auto helper =
        pick_exchanges(dir, reference.routed, eo::ExpertLocation::Ram, eo::ExpertLocation::Helper,
                       eo::ExpertExchangeKind::HelperRam);
    if (!helper.empty()) {
        summary["helper_ram"] = run_exchanges(program, helper);
        const Distance d2     = compare_forced(reference, forced_decode(program, streams[0]));
        summary["helper_ram"]["logits"] = d2.json();
        ok                              = ok && d2.within_route_floor();
        std::vector<eo::ExpertExchange> back;
        back.reserve(helper.size());
        for (const eo::ExpertExchange& x : helper) {
            back.push_back({.kind = x.kind, .up = x.down, .down = x.up});
        }
        summary["helper_ram_back"] = run_exchanges(program, back);
        const Distance d3          = compare_forced(reference, forced_decode(program, streams[0]));
        summary["helper_ram_back"]["logits"] = d3.json();
        ok                                   = ok && d3.identical == d3.rows;
    }
    return ok ? 0 : 2;
}
#endif

// Inspect the production graph, including the coefficient and index forks. Only edges into
// dense kernels are counted; other programmatic consumers (IQ, attention, index) do not
// establish that a weight prologue survived capture.
void check_weight_prologue_edges(const ds::Program& program, std::int32_t columns) {
    constexpr std::string_view kLinear  = "s8_a8_linear_kernel";
    constexpr std::string_view kGrouped = "s8_a8_grouped_quantized_kernel";

    struct Producer {
        std::string_view name;
        std::int32_t observed = 0;
    };

    std::array producers{
        Producer{"mhc_mix_kernel"},
        Producer{"swa_kv_append_normalized_query_kernel"},
        Producer{"i8g32_produce_kernel"},
    };
    const auto kernel_name = [](cudaGraphNode_t node) -> std::string_view {
        cudaKernelNodeParams params{};
        CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));
        const char* name = nullptr;
        CUDA_CHECK(cudaFuncGetName(&name, params.func));
        return name;
    };
    auto* const graph = program.plain_decode_graph(columns);
    std::size_t count = 0;
    CUDA_CHECK(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &count));
    std::vector<cudaGraphNode_t> from(count), to(count);
    std::vector<cudaGraphEdgeData> data(count);
    CUDA_CHECK(cudaGraphGetEdges(graph, from.data(), to.data(), data.data(), &count));
    for (std::size_t i = 0; i < count; ++i) {
        if (data[i].type != cudaGraphDependencyTypeProgrammatic) { continue; }
        const auto consumer = kernel_name(to[i]);
        if (consumer.find(kLinear) == std::string_view::npos &&
            consumer.find(kGrouped) == std::string_view::npos) {
            continue;
        }
        const auto producer = kernel_name(from[i]);
        const auto expected = std::ranges::find_if(producers, [&](const Producer& item) {
            return producer.find(item.name) != std::string_view::npos;
        });
        if (data[i].from_port != cudaGraphKernelNodePortProgrammatic || data[i].to_port != 0 ||
            consumer.find(kLinear) == std::string_view::npos || expected == producers.end()) {
            throw std::runtime_error(
                "P5: unexpected dense producer edge at T=" + std::to_string(columns) + ": " +
                std::string(producer) + " -> " + std::string(consumer));
        }
        ++expected->observed;
    }
    std::int32_t matched = 0;
    for (const Producer& producer : producers) {
        if (producer.observed != ds::kLayers) {
            throw std::runtime_error(
                "P5: dense programmatic edges at T=" + std::to_string(columns) + " for " +
                std::string(producer.name) + ": expected " + std::to_string(ds::kLayers) +
                ", captured " + std::to_string(producer.observed));
        }
        matched += producer.observed;
    }
    std::cout << "decode graph T=" << columns << ": " << matched
              << " dense programmatic edges verified\n";
}

std::vector<std::int32_t> source_ids(const ds::ExpertRecordFiles& files) {
    std::vector<std::int32_t> ids;
    for (const auto& layer : files.active) {
        for (const auto& record : layer.records) { ids.push_back(record.source_id); }
    }
    return ids;
}

int run(const Options& o) {
#ifndef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (o.adaptive || o.check_stocked_copies || o.resident_only) {
        throw std::invalid_argument(
            "P5 adaptive residency, stocked-copy and resident checks require HIP");
    }
#endif
    static_cast<void>(
        ninfer::targets::validate_expert_helper_option(o.helper_pcis, {}, "deepseek-v4.1-flash"));
    const std::vector<Stream> streams = read_streams(o);
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(o.weights);
    const ds::LoadedModel model(reader, device, nullptr, o.expert_profile, o.expert_primary_pins,
                                o.expert_placement_counts);
    // Without --kv-capacity, 4,096 tokens per lane (flex: 196,608 tokens, three extents).
    const auto capacity =
        o.kv_capacity.value_or(o.flex_mirrors ? 196608 : std::int64_t{o.lanes} * 4096);
    const auto batch_page  = std::int64_t{o.lanes} * ninfer::ops::kCompressedPageTokens;
    const auto max_context = static_cast<std::int32_t>(
        std::max(std::int64_t{4096},
                 (capacity + batch_page - 1) / batch_page * ninfer::ops::kCompressedPageTokens));
    ds::ProgramOptions options{.engram_tier       = o.tier,
                               .lanes             = o.lanes,
                               .kv_capacity_pages = static_cast<std::int32_t>(
                                   ds::pages_for(static_cast<std::uint64_t>(capacity))),
                               .max_context         = max_context,
                               .max_verify_width    = 8,
                               .prefill_mode        = o.prefill_mode,
                               .expert_helper_pcis  = o.helper_pcis,
                               .expert_helper_roles = std::nullopt,
                               .pair_placement      = o.pair_placement,
                               .expert_flex_mirrors = o.flex_mirrors,
                               .mirror_dispatch     = o.mirror_dispatch};
    if (o.helper_margin_mib) {
        options.helper_margin_bytes = std::uint64_t{*o.helper_margin_mib} << 20;
    }
    if (o.adaptive) {
        options.expert_residency = eo::ExpertResidencyMode::Adaptive;
        if (o.half_life) {
            options.expert_movement.half_life_lookups = *o.half_life;
            options.expert_movement.guard_lookups     = *o.half_life / 4;
        }
        if (o.hysteresis) { options.expert_movement.hysteresis = *o.hysteresis; }
        if (o.exchange_test) {
            // An epoch replaces both queues, even if its policy plans no exchanges.
            options.expert_movement.epoch_rounds    = std::numeric_limits<std::int32_t>::max();
            options.expert_movement.epoch_exchanges = 0;
        }
    }
    if (!o.map_in.empty()) {
        std::ifstream input(o.map_in);
        const auto map = nlohmann::json::parse(input);
        if (map.at("source_ids").get<std::vector<std::int32_t>>() !=
            source_ids(model.expert_records())) {
            throw std::invalid_argument("P5 pinned map names another selected inventory");
        }
        auto& assignment = options.qualification_assignment.emplace();
        for (const auto owner : map.at("owners").get<std::vector<int>>()) {
            if (owner < 0 || owner > 2) {
                throw std::invalid_argument("invalid P5 pinned expert side");
            }
            assignment.owners.push_back(static_cast<ds::PairExpertTier>(owner));
        }
        assignment.mirrors = map.at("mirrors").get<decltype(assignment.mirrors)>();
    }
    ds::Program program(model, options, device);
    if (!o.map_out.empty()) {
        const auto& plan = program.experts().plan();
        std::vector<int> owners;
        owners.reserve(plan.tiers.size());
        for (const auto tier : plan.tiers) {
            if (tier == ds::ExpertTier::Host) {
                throw std::logic_error("P5 decomp cannot have a host owner");
            }
            owners.push_back(tier == ds::ExpertTier::Device   ? 0
                             : tier == ds::ExpertTier::Helper ? 1
                                                              : 2);
        }
        const nlohmann::json map{{"source_ids", source_ids(model.expert_records())},
                                 {"owners", owners},
                                 {"mirrors", plan.mirrors}};
        std::ofstream output;
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output.open(o.map_out);
        output << map.dump() << '\n';
        output.close();
    }
    nlohmann::json summary;
    summary["kv_capacity_pages"] = options.kv_capacity_pages;
    summary["expert_profile"]    = model.expert_records().profile;
    summary["mixed_inventory"]   = model.expert_records().mixed_layers.has_value();
    if (o.content_identity) {
        summary["content_identity"] = model.continuation_content_identity(reader, options.dspark);
    }
    const ds::Program::Memory memory = program.memory();
    summary["experts"]               = {{"device_bytes", memory.expert_device_bytes},
                                        {"helper_bytes", memory.expert_helper_bytes},
                                        {"host_bytes", memory.expert_host_bytes}};
    if (o.helper_pcis.size() == 2) {
        summary["experts"]["mirror_bytes_by_bank"] = program.experts().plan().mirror_bytes;
    }
    bool packet_ok = true;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (o.resident_only) {
        const auto checked =
            ninfer::parity::check_resident_records(program, reader, model.expert_records());
        constexpr std::array sides{"primary", "hot", "cold"};
        for (std::size_t side = 0; side < sides.size(); ++side) {
            summary["resident_records"][sides[side]] = {{"records", checked.at(side).records},
                                                        {"bytes", checked.at(side).bytes}};
        }
        summary["ok"] = true;
        std::ofstream output;
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output.open(o.out);
        output << summary.dump(1) << '\n';
        output.close();
        return 0;
    }
    if (o.check_stocked_copies) {
        packet_ok =
            check_stocked_copies(program, o, streams, reader, model.expert_records(), summary) == 0;
    }
#endif
    if (o.speed_only || o.prefill_only) {
        bool ok = true;
        if (o.speed_only) {
            run_speed_only(program, streams, o, model.expert_records(), summary);
        } else {
            ok = check_frontier(program, streams, o, model.expert_records(), summary);
        }
        summary["ok"] = ok;
        std::ofstream output;
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output.open(o.out);
        output << summary.dump(1) << '\n';
        output.close();
        return ok ? 0 : 2;
    }
    for (const auto columns : {1, 12}) { check_weight_prologue_edges(program, columns); }
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (o.exchange_test) {
        const int status = exchange_test(program, streams, summary);
        summary["ok"]    = status == 0;
        std::ofstream(o.out) << summary.dump(1) << '\n';
        std::cout << summary.dump(1) << '\n';
        return status;
    }
#endif
    Check check{.logits = LogitOutput(o.logit_output)};
    bool ok = packet_ok && check_frontier(program, streams, o, model.expert_records(), summary);
    std::size_t seeded_mirrors = 0;
    if (o.flex_mirrors) {
        seeded_mirrors                               = program.verify_primary_flex();
        summary["experts"]["primary_mirrors_seeded"] = seeded_mirrors;
        ok                                           = seeded_mirrors != 0;
    }

    Run solo(static_cast<std::size_t>(o.lanes));
    for (std::int32_t l = 0; l < o.lanes; ++l) {
        const std::int32_t id[]           = {l};
        solo[static_cast<std::size_t>(l)] = std::move(decode_run(program, streams, id, check)[0]);
    }
    std::vector<std::int32_t> all(static_cast<std::size_t>(o.lanes));
    std::iota(all.begin(), all.end(), 0);
    for (const std::int32_t b : {2, 4, 8, kBaselineLanes, ds::kMaxLanes}) {
        if (b > o.lanes) { break; }
        const std::span<const std::int32_t> ids(all.data(), static_cast<std::size_t>(b));
        const Run batched                     = decode_run(program, streams, ids, check);
        const Distance floor                  = compare(solo, ids, batched);
        summary["batched"][std::to_string(b)] = floor.json();
        ok                                    = ok && floor.within_route_floor();
        if (b == 4 || b == ds::kMaxLanes) {
            // Graph and eager runs of one residency: the graph references are rerun held.
            held(program, [&] {
                const Run graph = decode_run(program, streams, ids, check);
                program.set_decode_execution(ds::DecodeExecution::Eager);
                const Run eager                     = decode_run(program, streams, ids, check);
                const Distance d                    = compare(graph, eager);
                summary["eager"][std::to_string(b)] = d.json();
                ok                                  = ok && d.identical == d.rows;
                if (b == 4) {
                    const std::int32_t first[] = {0};
                    const Run eager_solo       = decode_run(program, streams, first, check);
                    program.set_decode_execution(ds::DecodeExecution::Graph);
                    const Run graph_solo  = decode_run(program, streams, first, check);
                    const Distance d1     = compare(graph_solo, eager_solo);
                    summary["eager"]["1"] = d1.json();
                    ok                    = ok && d1.identical == d1.rows;
                } else {
                    program.set_decode_execution(ds::DecodeExecution::Graph);
                }
            });
        }
    }
    const std::span<const std::int32_t> pair(all.data(), 2);
    for (const std::int32_t w : {2, 4, 8}) {
        const Run verified                   = verify_run(program, streams, pair, w, check.logits);
        const Distance floor                 = compare_verified(solo, pair, verified);
        summary["verify"][std::to_string(w)] = floor.json();
        ok                                   = ok && floor.within_route_floor();
        if (w == 4) {
            held(program, [&] {
                const Run graph = verify_run(program, streams, pair, w, check.logits);
                program.set_decode_execution(ds::DecodeExecution::Eager);
                const Run eager = verify_run(program, streams, pair, w, check.logits);
                program.set_decode_execution(ds::DecodeExecution::Graph);
                Distance d;
                for (std::size_t i = 0; i < eager.size(); ++i) {
                    for (std::size_t s = 0; s < eager[i].size(); ++s) {
                        if (!eager[i][s].empty()) { d.add(graph[i][s], eager[i][s]); }
                    }
                }
                summary["verify_eager"]["4"] = d.json();
                ok                           = ok && d.identical == d.rows;
            });
        }
    }
    if (o.speed_rounds > 0) {
        const char* key = o.speed_input == SpeedInput::TeacherForced
                              ? "speed_teacher_forced_p_less_1_5_tok_s"
                              : "speed_p_less_1_5_tok_s";
        for (const std::int32_t b : {1, 4, 8, kBaselineLanes, ds::kMaxLanes}) {
            if (b > o.lanes) { break; }
            const auto slices  = program.flex_slices_submitted();
            const auto cell    = std::to_string(b);
            summary[key][cell] = speed(program, streams, b, o.speed_rounds, o.live_flex_speed);
            if (o.flex_mirrors) {
                summary["speed_flex_slices"][cell] = program.flex_slices_submitted() - slices;
            }
        }
    }
    if (o.flex_pressure) {
        // Force a normal prefill and decode to use pages reclaimed from the high extents.
        const auto& stream = streams.front();
        const auto need    = static_cast<std::int64_t>(stream.prompt.size() + stream.inputs.size());
        const auto free_tokens = [&program] {
            return std::int64_t{program.kv_free_pages()} * ninfer::ops::kCompressedPageTokens;
        };
        std::vector<ds::Lane> blockers;
        while (free_tokens() > max_context) {
            const auto room = std::min(std::int64_t{max_context}, free_tokens() - need);
            if (room <= 0) { throw std::runtime_error("P5 flex: no room for a KV blocker"); }
            const auto lane = program.open_lane(room, ds::LaneSampling{});
            if (!lane) { throw std::runtime_error("P5 flex: full-pool reservation failed"); }
            blockers.push_back(*lane);
        }
        const auto extra = free_tokens() - need;
        if (extra < 0) { throw std::runtime_error("P5 flex: insufficient KV for the test lane"); }
        const std::array lane{open_and_prefill(program, stream, static_cast<std::int32_t>(extra))};
        const auto under_pressure = program.verify_primary_flex();
        const std::array<std::int32_t, 1> first{0};
        const auto forced = decode_reserved(program, streams, first, lane, check);
        const auto floor  = compare(solo, first, forced);
        program.close_lane(lane.front());
        for (const auto blocker : blockers) { program.close_lane(blocker); }
        while (program.poll_idle_expert_movement()) {
            std::this_thread::sleep_for(std::chrono::microseconds{50});
        }
        const auto refilled      = program.verify_primary_flex();
        summary["flex_pressure"] = {{"reserved_mirrors", under_pressure},
                                    {"refilled_mirrors", refilled},
                                    {"floor", floor.json()}};
        ok = ok && under_pressure == 0 && refilled == seeded_mirrors && floor.within_route_floor();
    }
    check.logits.finish();
    summary["sampling_mismatches"] = check.sampling_mismatches;
    ok                             = ok && check.sampling_mismatches == 0;
    if (eo::ExpertMovement* movement = program.expert_movement()) {
        const eo::ExpertMovementStats& stats = movement->stats();
        summary["movement"]                  = {{"epochs", stats.epochs},
                                                {"completed_primary_ram", stats.completed[0]},
                                                {"completed_helper_ram", stats.completed[1]},
                                                {"commits", stats.commits},
                                                {"dropped", stats.dropped}};
        program.settle_expert_movement();
        summary["movement"]["verified_records"] = program.verify_expert_residency();
    } else if (!program.experts().pair_records().empty()) {
        if (!o.live_flex_speed) { program.poll_decode_expert_refill(); }
        program.settle_expert_movement();
        summary["movement"]["verified_records"] = program.verify_expert_residency();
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
