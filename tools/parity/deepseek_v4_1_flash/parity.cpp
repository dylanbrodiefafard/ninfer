// Teacher-forced parity, route-profile and chunking driver for DeepSeek-V4.1-Flash: loads the
// artifact, the Engram tier and the bring-up Program once, then runs each panel (a JSON list of
// token ids) through the requested append route and writes its logits and routes as .npy files
// that tools/parity/deepseek_v4_1_flash/compare.py reads. With --prefill-mode the panel's prompt
// instead goes through Program::prefill_step, the Engine's prefill schedule, in that mode (the
// bounded-replay quality and speed gates).

#include "npy.h"

#include "artifact/reader.h"
#include "core/expert_helper_pci.h"
#include "core/device.h"
#include "ninfer/ops/sampling.h"
#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/program.h"
#include "targets/startup_options.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace ds = ninfer::targets::deepseek_v4_1_flash;
namespace fs = std::filesystem;

constexpr std::string_view kUsage =
    R"(usage: ninfer_deepseek_v4_1_flash_parity [options] PANEL.json...

  --weights PATH          deepseek-v4.1-flash-gsq-rco-coder.ninfer (required)
  --engram-tier PATH      deepseek-v4.1-engram-iq4nl.bin (required)
  --engram-ram-bytes N    Engram RAM tier bytes (default 4294967296; 0 disables)
  --out DIR               output directory (required)
  --route prefill|decode  prefill: forwards of --chunk columns through the window staging
                          transaction; decode: one forward per token (default prefill)
  --chunk N               prefill columns per forward, 1..4096 (default 4096)
  --logit-stride S        keep the logits of positions 0, S, 2S, ... (default 1)
  --no-logits             write no logits
  --routes                write the routed expert ids of every position
  --generate N            after the panel, sample N tokens (p-less) by decode and write their ids
                          and routes; the panel's logits are not written
  --temperature T         p-less temperature for --generate (default 1.5)
  --seed S                sampling seed (default 1)
  --max-context N         lane context bound (default 65536)
  --expert-profile NAME  select cal1, code or decomp on the 1214 superset
  --expert-helper-pci A   select an R9700 by PCI address
  --expert-residency static|adaptive  move experts on decode boundaries (default static)
  --prefill-mode full|replay
                          prefill each panel (a whole prompt) with prefill_step in this mode, then
                          decode: the logits written are those of the prompt's last position and of
                          the --tail - 1 decode positions after it
  --tail K                with --prefill-mode: logits positions (default 1); the decode inputs are
                          the greedy tokens, or the continuation's
  --continuation DIR      with --prefill-mode: teacher-force DIR/STEM.step-full.tokens.json (a
                          full-mode run's greedy tokens), so both modes' logits condition on the
                          same text
  --state-taps           with --prefill-mode: dump logical layer-20 rows/keys, live SWA and
                          DSpark rows, Engram history and live pending pairs (odd frontier)
                          before decode (DSpark required)

Writes, per panel STEM and run tag TAG (prefill<chunk>, decode, gen, or step-full / step-replay
with --prefill-mode):
  STEM.TAG.logits.npy  float32 [P, 129280]: the logits of the kept positions
  STEM.TAG.positions.npy int64 [P]: their positions (with --prefill-mode)
  STEM.TAG.tokens.json the greedy tokens at those positions (with --prefill-mode)
  STEM.TAG.routes.npy  int16 [T, 40, 6]: the routed expert ids (with --routes or --generate)
  STEM.gen.tokens.json the sampled token ids (with --generate)
  summary.TAG.json     memory, load time and per-panel throughput
)";

struct Options {
    fs::path weights;
    fs::path tier;
    std::uint64_t engram_ram_bytes = std::uint64_t{4} << 30;
    fs::path out;
    ds::Program::AppendRoute route = ds::Program::AppendRoute::Prefill;
    std::int32_t chunk             = 4096;
    std::int32_t logit_stride      = 1;
    bool logits                    = true;
    bool routes                    = false;
    std::int32_t generate          = 0;
    double temperature             = 1.5;
    std::uint64_t seed             = 1;
    std::int32_t max_context       = 65536;
    std::optional<ninfer::PrefillMode> prefill_mode;
    std::int32_t tail = 1;
    bool state_taps   = false;
    fs::path continuation;
    std::string expert_profile;
    std::vector<std::string> helper_pcis;
    ninfer::runtime::expert_offload::ExpertResidencyMode residency =
        ninfer::runtime::expert_offload::ExpertResidencyMode::Static;
    std::vector<fs::path> panels;
};

std::int64_t integer_argument(std::string_view flag, const char* value) {
    if (value == nullptr) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
    std::size_t used       = 0;
    const std::int64_t out = std::stoll(value, &used);
    if (used != std::string_view(value).size()) {
        throw std::invalid_argument(std::string(flag) + ": not an integer");
    }
    return out;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        const char* next         = i + 1 < argc ? argv[i + 1] : nullptr;
        const auto take          = [&] {
            if (next == nullptr) { throw std::invalid_argument(std::string(a) + " needs a value"); }
            ++i;
            return std::string(next);
        };
        if (a == "--weights") {
            o.weights = take();
        } else if (a == "--engram-tier") {
            o.tier = take();
        } else if (a == "--engram-ram-bytes") {
            o.engram_ram_bytes = static_cast<std::uint64_t>(integer_argument(a, next));
            ++i;
        } else if (a == "--out") {
            o.out = take();
        } else if (a == "--route") {
            const std::string r = take();
            if (r != "prefill" && r != "decode") {
                throw std::invalid_argument("--route must be prefill or decode");
            }
            o.route = r == "prefill" ? ds::Program::AppendRoute::Prefill
                                     : ds::Program::AppendRoute::Decode;
        } else if (a == "--chunk") {
            o.chunk = static_cast<std::int32_t>(integer_argument(a, next));
            ++i;
        } else if (a == "--logit-stride") {
            o.logit_stride = static_cast<std::int32_t>(integer_argument(a, next));
            ++i;
        } else if (a == "--no-logits") {
            o.logits = false;
        } else if (a == "--routes") {
            o.routes = true;
        } else if (a == "--generate") {
            o.generate = static_cast<std::int32_t>(integer_argument(a, next));
            ++i;
        } else if (a == "--temperature") {
            o.temperature = std::stod(take());
        } else if (a == "--seed") {
            o.seed = static_cast<std::uint64_t>(integer_argument(a, next));
            ++i;
        } else if (a == "--max-context") {
            o.max_context = static_cast<std::int32_t>(integer_argument(a, next));
            ++i;
        } else if (a == "--prefill-mode") {
            o.prefill_mode = ninfer::parse_prefill_mode_flag(take());
        } else if (a == "--continuation") {
            o.continuation = take();
        } else if (a == "--state-taps") {
            o.state_taps = true;
        } else if (a == "--tail") {
            o.tail = static_cast<std::int32_t>(integer_argument(a, next));
            ++i;
        } else if (a == "--expert-profile") {
            o.expert_profile = take();
        } else if (a == "--expert-helper-pci") {
            ninfer::append_helper_pci(o.helper_pcis, take());
        } else if (a == "--expert-residency") {
            const std::string mode = take();
            if (mode == "adaptive") {
                o.residency = ninfer::runtime::expert_offload::ExpertResidencyMode::Adaptive;
            } else if (mode == "static") {
                o.residency = ninfer::runtime::expert_offload::ExpertResidencyMode::Static;
            } else {
                throw std::invalid_argument("--expert-residency must be static or adaptive");
            }
        } else if (a == "--help" || a == "-h") {
            std::cout << kUsage;
            std::exit(0);
        } else if (a.starts_with("--")) {
            throw std::invalid_argument("unknown option " + std::string(a));
        } else {
            o.panels.emplace_back(a);
        }
    }
    if (o.weights.empty() || o.tier.empty() || o.out.empty() || o.panels.empty() || o.chunk < 1 ||
        o.chunk > ds::kMaxForwardTokens || o.logit_stride < 1 || o.generate < 0 ||
        !(o.temperature > 0.0) || o.tail < 1 ||
        (o.prefill_mode.has_value() && (o.generate > 0 || o.routes || o.logit_stride != 1)) ||
        ((!o.continuation.empty() || o.state_taps) && !o.prefill_mode.has_value())) {
        throw std::invalid_argument("missing or invalid options\n" + std::string(kUsage));
    }
    return o;
}

std::vector<std::int32_t> read_panel(const fs::path& path) {
    std::ifstream file(path);
    if (!file) { throw std::runtime_error("cannot read " + path.string()); }
    const nlohmann::json json     = nlohmann::json::parse(file);
    std::vector<std::int32_t> ids = json.get<std::vector<std::int32_t>>();
    if (ids.empty()) { throw std::runtime_error(path.string() + ": empty panel"); }
    return ids;
}

// One draw of p-less sampling at temperature T (ninfer/ops/sampling.h): p = softmax(z / T),
// keep {v : p_v >= max(sum p^2 exp(-2 eps / T), 1 / M)} and draw from it renormalized.
std::int32_t p_less_sample(std::span<const float> logits, double temperature,
                           std::mt19937_64& rng) {
    double peak = -INFINITY;
    for (const float z : logits) { peak = std::max(peak, static_cast<double>(z)); }
    std::vector<double> p(logits.size());
    double sum = 0.0;
    for (std::size_t v = 0; v < logits.size(); ++v) {
        p[v] = std::exp((static_cast<double>(logits[v]) - peak) / temperature);
        sum += p[v];
    }
    double collision = 0.0;
    for (double& value : p) {
        value /= sum;
        collision += value * value;
    }
    const double cut = ninfer::ops::p_less_membership_cut(collision, temperature);
    double kept      = 0.0;
    for (const double value : p) { kept += value >= cut ? value : 0.0; }
    double draw       = std::uniform_real_distribution<double>(0.0, kept)(rng);
    std::int32_t last = 0;
    for (std::size_t v = 0; v < p.size(); ++v) {
        if (p[v] < cut) { continue; }
        last = static_cast<std::int32_t>(v);
        draw -= p[v];
        if (draw <= 0.0) { return last; }
    }
    return last;
}

// Route ids [T][40][6] in token order, from the Program's per-forward [40][t][6] blocks.
class RouteCollector {
public:
    explicit RouteCollector(std::int64_t base) : base_(base) {}

    ds::Program::RouteSink sink() {
        return [this](std::int64_t first, std::int32_t tokens, std::span<const std::int32_t> ids) {
            const std::size_t offset = static_cast<std::size_t>(first - base_) * kPerToken;
            if (routes_.size() < offset + static_cast<std::size_t>(tokens) * kPerToken) {
                routes_.resize(offset + static_cast<std::size_t>(tokens) * kPerToken);
            }
            for (std::int32_t layer = 0; layer < ds::kLayers; ++layer) {
                for (std::int32_t slot = 0; slot < ds::kRoutes; ++slot) {
                    for (std::int32_t t = 0; t < tokens; ++t) {
                        routes_[offset + static_cast<std::size_t>(t) * kPerToken +
                                static_cast<std::size_t>(layer) * ds::kRoutes +
                                static_cast<std::size_t>(slot)] =
                            static_cast<std::int16_t>(ids[(static_cast<std::size_t>(layer) *
                                                               static_cast<std::size_t>(tokens) +
                                                           static_cast<std::size_t>(t)) *
                                                              ds::kRoutes +
                                                          static_cast<std::size_t>(slot)]);
                    }
                }
            }
        };
    }

    void write(const fs::path& path) const {
        const std::vector<std::int64_t> shape{static_cast<std::int64_t>(routes_.size() / kPerToken),
                                              ds::kLayers, ds::kRoutes};
        ninfer::tools::NpyWriter writer(path, "<i2", shape);
        writer.write(std::as_bytes(std::span(routes_)));
    }

private:
    static constexpr std::size_t kPerToken = static_cast<std::size_t>(ds::kLayers) * ds::kRoutes;
    std::int64_t base_;
    std::vector<std::int16_t> routes_;
};

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// The image stores layer-major rings in physical slot order, and the pool planes are page
// major. Export only live rows, in logical position order, with their original codec bytes.
void write_state(ds::Program& program, ds::Lane lane, cudaStream_t stream, const fs::path& prefix) {
    constexpr std::size_t kPageTokens = ninfer::kPagedKVPageSize;
    const auto positions              = static_cast<std::size_t>(program.position(lane));
    const auto pages                  = program.kv_pages(lane).page_ids();
    const std::array plane_names{"main", "keys", "key_scales"};
    for (std::size_t i = 0; i < plane_names.size(); ++i) {
        const auto& plane = program.kv_pool().plane(3 * ds::kPendingSources + i);
        const auto width  = static_cast<std::size_t>(plane.ne[0]);
        ninfer::PinnedHostBuffer bytes(positions * width);
        for (std::size_t row = 0; row < positions; row += kPageTokens) {
            const auto take = std::min(positions - row, kPageTokens);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(bytes.data()) + row * width,
                                       static_cast<const std::byte*>(plane.data) +
                                           static_cast<std::size_t>(pages[row / kPageTokens]) *
                                               plane.nb[3],
                                       take * width, cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const std::vector<std::int64_t> shape{static_cast<std::int64_t>(positions), plane.ne[0]};
        ninfer::tools::NpyWriter(prefix.string() + "." + plane_names[i] + ".npy", "|u1", shape)
            .write(std::span(static_cast<const std::byte*>(bytes.data()), bytes.size()));
    }
    constexpr std::size_t kSlots     = ninfer::ops::kSwaRingSlots;
    constexpr std::size_t kRowBytes  = ds::kKvDim + ds::kKvDim / 32;
    constexpr std::size_t kRingBytes = kSlots * kRowBytes;
    const auto rows = std::min(positions, static_cast<std::size_t>(ds::kReplayTokens));
    ninfer::PinnedHostBuffer image(program.lane_image_bytes());
    const auto live = program.save_lane_image(lane, ds::SlotImage::Live, image.data(), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::array<std::int64_t, 1> history_shape{static_cast<std::int64_t>(live.history.size())};
    ninfer::tools::NpyWriter(prefix.string() + ".history.npy", "<i4", history_shape)
        .write(std::as_bytes(std::span(live.history)));
    const auto write_rings = [&](std::string_view name, std::size_t offset, std::size_t layers) {
        const std::vector<std::int64_t> shape{static_cast<std::int64_t>(layers),
                                              static_cast<std::int64_t>(rows), kRowBytes};
        ninfer::tools::NpyWriter writer(prefix.string() + "." + std::string(name) + ".npy", "|u1",
                                        shape);
        const auto* bytes = static_cast<const std::byte*>(image.data()) + offset;
        const auto first  = positions - rows;
        for (std::size_t layer = 0; layer < layers; ++layer) {
            for (std::size_t position = first; position < positions; ++position) {
                writer.write(std::span(bytes + layer * kRingBytes + position % kSlots * kRowBytes,
                                       kRowBytes));
            }
        }
    };
    write_rings("encoder", 0, ds::kDecoderFirstLayer);
    write_rings("decoder", ds::kDecoderFirstLayer * kRingBytes,
                ds::kLayers - ds::kDecoderFirstLayer);
    write_rings("dspark", ds::State::lane_slot_bytes(), ds::kDsparkStages);

    // At an odd frontier the last position opened each ratio-2 group; at an even frontier
    // these slots no longer carry live values.
    if (positions % 2 != 0) {
        constexpr std::size_t kPendingOffset = ds::kLayers * kRingBytes;
        const auto* bytes = static_cast<const std::byte*>(image.data()) + kPendingOffset;
        const std::array<std::int64_t, 3> pending_shape{ds::kPendingSources, 2, ds::kKvDim};
        ninfer::tools::NpyWriter(prefix.string() + ".pending.npy", "<f4", pending_shape)
            .write(std::span(bytes, ds::State::lane_slot_bytes() - kPendingOffset));
    }
}

// --prefill-mode: prefills the whole panel (P tokens) with prefill_step until it completes, then
// runs `positions` - 1 decode rounds: greedy (each round's input the previous round's greedy
// token), or teacher-forced from `continuation` (another run's greedy tokens, so both runs' logits
// condition on the same text). Writes the logits rows of positions P - 1 .. P + positions - 2,
// their positions, and each row's greedy token (STEM.TAG.tokens.json, `positions` ids; with a
// continuation these are this run's argmax tokens, not the tokens fed).
// Returns the panel's record: prefill time and steps, and the greedy tokens' agreement with the
// continuation when one is given.
nlohmann::json step_panel(ds::Program& program, ds::Lane lane, std::span<const std::int32_t> ids,
                          std::int32_t positions, const std::vector<std::int32_t>* continuation,
                          const fs::path& prefix, cudaStream_t stream, bool state_taps) {
    if (continuation != nullptr && continuation->size() < static_cast<std::size_t>(positions)) {
        throw std::runtime_error("the continuation is shorter than --tail");
    }
    const auto prompt = static_cast<std::int64_t>(ids.size());
    const std::vector<std::int64_t> shape{positions, ds::kVocab};
    ninfer::tools::NpyWriter logits(prefix.string() + ".logits.npy", "<f4", shape);
    {
        std::vector<std::int64_t> rows(static_cast<std::size_t>(positions));
        std::iota(rows.begin(), rows.end(), prompt - 1);
        const std::vector<std::int64_t> count{positions};
        ninfer::tools::NpyWriter(prefix.string() + ".positions.npy", "<i8", count)
            .write(std::as_bytes(std::span(rows)));
    }
    const auto start   = std::chrono::steady_clock::now();
    std::size_t done   = 0;
    std::int32_t steps = 0;
    ds::PrefillStep step;
    ninfer::PrefillPhaseTimings timing;
    do {
        step = program.prefill_step(lane, ids.subspan(done), ds::TurnCheckpoint::Skip);
        done += static_cast<std::size_t>(step.consumed);
        ++steps;
        timing += step.timings;
    } while (!step.complete);
    const double prefill_seconds = seconds_since(start);
    if (state_taps) { write_state(program, lane, stream, prefix); }
    std::vector<float> row(static_cast<std::size_t>(ds::kVocab));
    std::vector<std::int32_t> greedy;
    std::vector<std::int32_t> inputs(ids.begin(), ids.end());
    std::int32_t agree    = 0;
    ds::SampledToken next = step.next;
    for (std::int32_t i = 0; i < positions; ++i) {
        program.copy_logits(1, row);
        logits.write(std::as_bytes(std::span(row)));
        greedy.push_back(next.token);
        const std::int32_t input =
            continuation != nullptr ? (*continuation)[static_cast<std::size_t>(i)] : next.token;
        agree += input == next.token ? 1 : 0;
        if (i + 1 == positions) { break; }
        inputs.push_back(input);
        const ds::Lane rows[] = {lane};
        program.decode(rows, std::span(&input, 1), std::span(&next, 1));
    }
    for (const auto& [suffix, tokens] :
         {std::pair{".tokens.json", &greedy}, std::pair{".inputs.json", &inputs}}) {
        const auto path = prefix.string() + suffix;
        std::ofstream file(path);
        file << nlohmann::json(*tokens).dump();
        file.close();
        if (!file) { throw std::runtime_error("cannot write " + path); }
    }
    nlohmann::json record{
        {"prompt_tokens", prompt},
        {"prefill_steps", steps},
        {"prefill_seconds", prefill_seconds},
        {"prefill_tokens_per_second", static_cast<double>(prompt) / prefill_seconds},
        {"positions", positions},
        {"prefill_phases_seconds",
         {{"host_engram", timing.host_engram_seconds},
          {"full_forward", timing.full_forward_seconds},
          {"encoder", timing.encoder_seconds},
          {"tail", timing.tail_seconds},
          {"helper_wait", timing.helper_wait_seconds},
          {"helper_settle", timing.helper_settle_seconds}}},
    };
    if (continuation != nullptr) { record["greedy_agreement"] = agree; }
    return record;
}

int run(const Options& o) {
    static_cast<void>(
        ninfer::targets::validate_expert_helper_option(o.helper_pcis, {}, "deepseek-v4.1-flash"));
    fs::create_directories(o.out);
    ninfer::DeviceContext device(0);
    const auto load_start = std::chrono::steady_clock::now();
    const ninfer::artifact::Reader reader(o.weights);
    const ds::LoadedModel model(reader, device, nullptr, o.expert_profile);
    const bool all_logits = o.logits && o.generate == 0;
    const ds::ProgramOptions program_options{
        .engram_tier      = o.tier,
        .engram_ram_bytes = o.engram_ram_bytes,
        .lanes            = 1,
        .kv_capacity_pages =
            static_cast<std::int32_t>(ds::pages_for(static_cast<std::uint32_t>(o.max_context))),
        .max_context            = o.max_context,
        .prefill_chunk          = o.chunk,
        .head_columns           = all_logits && !o.prefill_mode ? std::min(o.chunk, 256) : 1,
        .prefill_mode           = o.prefill_mode.value_or(ninfer::PrefillMode::Full),
        .measure_prefill_phases = o.state_taps,
        .dspark                 = o.state_taps,
        .expert_helper_pcis     = o.helper_pcis,
        .expert_helper_roles    = std::nullopt,
        .expert_residency       = o.residency,
    };
    ds::Program program(model, program_options, device);
    const double load_seconds        = seconds_since(load_start);
    const ds::Program::Memory memory = program.memory();
    std::cerr << "loaded in " << load_seconds << " s; workspace " << memory.workspace_bytes
              << " B, experts device " << memory.expert_device_bytes << " B helper "
              << memory.expert_helper_bytes << " B host " << memory.expert_host_bytes
              << " B, Engram resident rows " << memory.engram_resident_rows << '\n';

    const auto& placement      = program.experts().plan();
    std::uint64_t owner_digest = 0xcbf29ce484222325ULL;
    for (const auto tier : placement.tiers) {
        owner_digest = (owner_digest ^ static_cast<std::uint8_t>(tier)) * 0x100000001b3ULL;
    }
    nlohmann::json summary{
        {"helper_pcis", o.helper_pcis},
        {"owner_digest", std::to_string(owner_digest)},
        {"static_residency",
         o.residency == ninfer::runtime::expert_offload::ExpertResidencyMode::Static},
        {"hot_bytes", placement.helper_bytes},
        {"cold_bytes", placement.cold_helper_bytes},
        {"load_seconds", load_seconds},
        {"memory",
         {{"workspace_bytes", memory.workspace_bytes},
          {"state_slot_bytes", memory.state_slot_bytes},
          {"state_pool_bytes", memory.state_pool_bytes},
          {"expert_device_bytes", memory.expert_device_bytes},
          {"expert_host_bytes", memory.expert_host_bytes},
          {"expert_helper_bytes", memory.expert_helper_bytes},
          {"engram_resident_rows", memory.engram_resident_rows}}},
        {"route", o.route == ds::Program::AppendRoute::Prefill ? "prefill" : "decode"},
        {"chunk", o.chunk},
        {"panels", nlohmann::json::array()},
    };
    const std::string tag =
        o.prefill_mode
            ? (*o.prefill_mode == ninfer::PrefillMode::DecoderReplay ? "step-replay" : "step-full")
        : o.generate > 0                               ? "gen"
        : o.route == ds::Program::AppendRoute::Prefill ? "prefill" + std::to_string(o.chunk)
                                                       : std::string("decode");
    std::mt19937_64 rng(o.seed);
    for (const fs::path& panel : o.panels) {
        const std::vector<std::int32_t> ids  = read_panel(panel);
        const std::string stem               = panel.stem().string();
        const std::optional<ds::Lane> opened = program.open_lane(o.max_context, ds::LaneSampling{});
        if (!opened) { throw std::runtime_error("no lane or pages free for the panel"); }
        const ds::Lane lane = *opened;
        const auto kept     = static_cast<std::int64_t>((ids.size() + o.logit_stride - 1) /
                                                        static_cast<std::size_t>(o.logit_stride));
        std::string prefix  = stem;
        prefix += '.';
        prefix += tag;
        if (o.prefill_mode) {
            std::optional<std::vector<std::int32_t>> continuation;
            if (!o.continuation.empty()) {
                continuation = read_panel(o.continuation / (stem + ".step-full.tokens.json"));
            }
            const nlohmann::json record =
                step_panel(program, lane, ids, o.tail, continuation ? &*continuation : nullptr,
                           o.out / prefix, device.stream, o.state_taps);
            program.close_lane(lane);
            std::cerr << stem << ": " << record.dump() << '\n';
            summary["panels"].push_back(record);
            summary["panels"].back()["panel"] = stem;
            continue;
        }
        std::unique_ptr<ninfer::tools::NpyWriter> logits;
        if (all_logits) {
            const std::vector<std::int64_t> shape{kept, ds::kVocab};
            logits = std::make_unique<ninfer::tools::NpyWriter>(o.out / (prefix + ".logits.npy"),
                                                                "<f4", shape);
        }
        std::vector<float> last(static_cast<std::size_t>(ds::kVocab));
        const ds::Program::LogitsSink logits_sink = [&](std::int64_t position,
                                                        std::span<const float> values) {
            if (logits && position % o.logit_stride == 0) { logits->write(std::as_bytes(values)); }
            std::copy(values.begin(), values.end(), last.begin());
        };
        RouteCollector routes(o.generate > 0 ? static_cast<std::int64_t>(ids.size()) : 0);
        const ds::Program::RouteSink route_sink = routes.sink();
        const auto start                        = std::chrono::steady_clock::now();
        program.append(lane, ids,
                       {.route      = o.route,
                        .all_logits = all_logits,
                        .logits     = &logits_sink,
                        .routes     = o.routes && o.generate == 0 ? &route_sink : nullptr});
        const double panel_seconds = seconds_since(start);
        nlohmann::json record{
            {"panel", stem},
            {"tokens", ids.size()},
            {"seconds", panel_seconds},
            {"tokens_per_second", static_cast<double>(ids.size()) / panel_seconds}};
        if (o.generate > 0) {
            std::vector<std::int32_t> generated;
            const auto gen_start = std::chrono::steady_clock::now();
            for (std::int32_t g = 0; g < o.generate; ++g) {
                const std::int32_t token = p_less_sample(last, o.temperature, rng);
                generated.push_back(token);
                program.append(lane, std::span(&token, 1),
                               {.route      = ds::Program::AppendRoute::Decode,
                                .all_logits = false,
                                .logits     = &logits_sink,
                                .routes     = &route_sink});
            }
            const double gen_seconds = seconds_since(gen_start);
            record["generated"]      = generated.size();
            record["decode_tokens_per_second"] =
                static_cast<double>(generated.size()) / gen_seconds;
            std::ofstream(o.out / (stem + ".gen.tokens.json")) << nlohmann::json(generated).dump();
        }
        if (o.routes || o.generate > 0) { routes.write(o.out / (prefix + ".routes.npy")); }
        program.close_lane(lane);
        std::cerr << stem << ": " << record.dump() << '\n';
        summary["panels"].push_back(record);
    }
    std::ofstream(o.out / ("summary." + tag + ".json")) << summary.dump(1) << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(parse(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "ninfer_deepseek_v4_1_flash_parity: " << error.what() << '\n';
        return 1;
    }
}
