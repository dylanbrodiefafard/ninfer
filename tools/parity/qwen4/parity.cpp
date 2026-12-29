// Qwen4-family teacher-forced parity driver (Flash-Next milestone M1 of
// docs/maintainer/qwen3.8-flash-next-plan.md; and the Qwen4-35B-A3B text path),
// compiled once per leaf (targets/qwen4/impl/leaf.h). It runs the leaf's Forward on token
// sequences and
// writes raw dumps for comparison against the study harness (fnstudy/forward.py, Runner with
// last_logits / keep_residual), checks chunked prefill against single-token steps, or
// teacher-forces a token panel through the decode path (decode-forced mode).

#include "npy.h"
#include "ninfer/engine.h"
#include "product/speculative_options.h"

#include NINFER_QWEN4_LEAF_MODEL
#include NINFER_QWEN4_LEAF_PACKAGE
#include "artifact/reader.h"
#include "targets/qwen4/impl/runtime/forward.h"
#include "targets/qwen4/impl/runtime/program.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/expert_helper_pci.h"
#include "targets/startup_options.h"
#include "ninfer/ops/moe_experts.h"

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <thread>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fn  = ninfer::targets::NINFER_QWEN4_LEAF_NS;
namespace fnt = ninfer::tools::qwen4;

// Printed after "usage: <program>".
constexpr std::string_view kUsage = R"( [options]

Required:
  --artifact PATH      .ninfer artifact of this build's leaf (qwen3.8-flash-next or
                       qwen4-35b-a3b)
  --ngram-table PATH   int8_row n-gram table (ngram_table.int8.bin)
  --expert-helper-pci DOMAIN:BUS:DEVICE.FUNCTION
                      optional gfx1201 decode helper; requires the Flash-Next leaf in a
                      HIP-enabled build
                      experimental: helper inference qualification remains pending
  --tokens PATH        token ids: a C-order int32 .npy [S,T], or raw little-endian I32 with
                       --sequences S sequences of equal length T
  --out DIR            output directory (created)

Options:
  --sequences S        sequences in a raw token file (default 1)
  --mode MODE          prefill (default), split, retrieval, decode-forced, bench, trace,
                       lanes-check, lanes-bench, lanes-trace, lanes-time, dflash-acceptance or
                       pipeline-check
  --logits WHICH       last (default) or all (prefill mode)
  --residuals          also dump the residual after every layer (prefill mode)
  --split K            split and retrieval modes: prefill T-K tokens, then K single-token steps
                       (default 8)
  --chunk N            widest prefill sub-chunk (default 512)
  --super-chunk N      widest layer-major prefill super-chunk, at least --chunk (default --chunk)
  --context N          QSA state capacity in tokens (default T; bench and trace modes: at least
                       the prompt and every step)
  --budget BLOCKS      QSA selection budget: 512 (default), 1024 or 2048 blocks
  --prompt-lengths L,..  bench mode: prompt lengths (default 1024,4096,16384), taken from the
                       token file's sequences concatenated in order
  --decode N           bench and trace modes: greedy decode steps after each prompt; lanes-bench:
                       outputs per request; lanes-trace and lanes-time: rounds (default 2048)
  --warmup N           lanes-time: leading rounds its steady summary excludes (default 20)
  --bucket N           trace mode: decode steps per expert-cache counter bucket (default 128)
  --teacher            trace mode: step through the token file's continuation of the prompt
                       instead of greedy tokens (teacher-forced routes)
  --profile-decode     bench mode: bracket the timed decode steps with cudaProfilerStart/Stop
                       (nsys --capture-range=cudaProfilerApi)
  --expert-cache-mib N expert-cache slot MiB (default: all free device memory after the rest)
  --window F           each of the two prefill streaming windows holds fraction F in [0,1] of the
                       largest layer's expert records (default 1; 0 disables streaming)
  --window-min-tokens N  narrowest super-chunk that streams through the windows (default 512)
  --expert-staging on|off  predictive expert staging of decode and verification rounds (default
                       on); it changes when records cross PCIe, never a result
  --prefill-activation A16|A8  routed-expert activation profile of prefill (default A8, the
                       product default); with --expert-helper-pci it also sets the link form (A8
                       sends E4M3 codes and row scales). Decode and verification stay A16.
                       lanes-bench passes it as the Engine's --expert-prefill-activation
  --calib-counts PATH  CUDA-only cache warm-start '<i8' .npy [layers,experts] counts
                      helper mode uses its compiled profile; trace modes are CUDA-only
  --helper-pipeline on|off
                      with a helper, pipeline the rounds its policy admits as two lane halves
                      (default on); pipeline-check compares on against unsplit rounds itself
  --expert-side-table PATH
                      with a helper, the startup side table of mirrored routes per round class
                      (runtime/expert_side_table.h; default: every class on the primary); not
                      lanes-bench, which runs the Engine; lanes-check and pipeline-check take only
                      a table with one side for every class
  --expert-residency adaptive
                      lanes-time with a helper: move expert records between the 5090, the R9700
                      and host RAM while the rounds run (the policy of the product's adaptive
                      mode, default parameters; the settled-boundary service runs after every
                      round); static (default) keeps the startup placement
  --expert-route-profile PATH
                      lanes-time: write the Program's route-profile snapshots (with the movement
                      telemetry of an adaptive run) under PATH, as the product does
  --kv-format F        QSA state format: nvfp4 (default) or bf16
  --ngram-ram-capacity MIB
                       host RAM for the scale-ranked resident n-gram tier (default 0: none)
  --lanes L,..         lanes-check and pipeline-check: batch sizes (default 2,4,12);
                       lanes-bench: concurrencies
  --kv-capacity N      bench/lanes-bench/dflash-acceptance: shared QSA pool tokens (default:
                       every lane's context); a larger pool leaves idle extents for the flex
                       expert slots (with the helper, the mirrors)
  --spec none|dflash   lanes-bench/lanes-trace/pipeline-check: disabled (default) or native
                       DFlash2 (pipeline-check and lanes-time require it)
  --draft-tokens K     fixed K in [0,7]; lanes-bench also uses it as the adaptive ceiling
  --adaptive-draft     lanes-bench: the online arm picker over K0..--draft-tokens
  --speculation-log    lanes-bench: write each concurrency's Engine speculation log (rounds,
                       arms, acceptance, device round times) to c<C>/speculation.jsonl
  --interleave N       lanes-check: interleave an N-token prefill with the B=2 decode rounds
  --interleave-tokens PATH  raw I32 tokens of the interleaved prompt (N + 1024 tokens)
  --prompt-offset K    lanes-bench, lanes-trace and lanes-time: row i takes prompt i + K (default 0)
  --sampler greedy|p-less
                       lanes-bench and lanes-time: greedy (default) is exact argmax for regression
                       comparisons; p-less is the product sampler and the representative speed
                       workload, so speed and K-calibration runs pass --sampler p-less explicitly
  --temperature T      lanes-bench and lanes-time: (0,2] for p-less (default 1.5, the product
                       default); 0 for greedy (default 0)
  --seed S             lanes-bench and lanes-time: unsigned 64-bit base seed (default 0); row i
                       uses S + i. Greedy rows ignore it.
  --publish one|licensed
                       lanes-time: one (default) teacher-forces one committed token per row and
                       round; licensed publishes every licensed token and continues from the last
                       one, as the Engine does without stops
  --count-digest       lanes-time: also write each lane's token-count column digest at the end

Prefill mode prefills every sequence independently from an empty state and writes:
  logits_s<s>.bf16           --logits last: BF16 [1,248320], the last position's logits
  logprobs.npy               --logits all: float16 [S,T-1,248320], the log-softmax over all
                             248320 head rows at positions 0..T-2 (each predicting the next
                             token), the study harness's parity-reference layout
  residual_s<s>_l<L>.bf16    BF16 [T,4,hidden] after layer L (--residuals), token, stream,
                             feature
Split mode compares the logits of positions T-K..T-1 from one teacher-forced prefill (chunked
by --chunk) with those of a prefill of T-K tokens followed by K single-token steps, and writes
split_s<s>.json: per position the max and mean absolute logit difference, KL(prefill || steps)
and top-1 agreement.
Retrieval mode scores the last K tokens through the decode-order path on a Program that keeps
last-position logits (no all-column head buffer, so it reaches the leaf's native QSA capacity): a
prefill of T-K tokens, whose last logits predict token T-K, then K-1 teacher-forced single-token
steps. It writes retrieval_s<s>.json: per position p in T-K-1..T-2 the next token tokens[p+1], the
greedy token (argmax over the token domain) and its log-probability, and the next token's
log-probability, which a needle-in-a-haystack panel with a K-token answer scores as exact greedy
retrieval. --logits and --residuals do not apply.
Decode-forced mode writes the prefill mode's logprobs.npy (float16 [S,T-1,248320], identical
layout and log-softmax) but produces it through the decode path the Engine uses, so an expert
helper participates: per sequence, position 0 comes from a one-token prefill (always local on
the primary), and positions 1..T-2 from T-2 B=1 graph-replayed decode steps whose input token is
forced to the file's token instead of the sampled one. It needs T >= 2, --logits is ignored, and
it writes decode_forced.json (helper, sequences, length).
Bench mode times, per prompt length, the prefill (tok/s) and greedy decode through the B=1 decode
graph, and reports for two windows, the first 256 timed steps and all of them (steady state):
decode tok/s, per token the graph replay, host n-gram gather and remaining host time, and the
expert-cache hit rate, misses per codec and PCIe record bytes that the device counters recorded
over the window. It checks for the first prompt length that eager decode
rounds reproduce the graph's tokens (the count of agreeing steps; -2 when the warm-up token
differs, -1 for other lengths), and writes bench.json. One untimed decode step precedes the timed
ones.
Lanes-check mode compares lane-batched decode with solo lanes (see run_lanes_check) and writes
lanes_check.json; lanes-bench uses the public Engine and measures the monotonic committed-token
counter over the wall interval after all initial prefills, including natural request drain.
It writes lanes_bench.json and row-major generated tokens; its startup concurrency equals C.
The report and summary record the sampler, target temperature and base seed. The DFlash2 p-less
draft temperature follows the Engine's per-request calibration. Private cache/window and profiler
controls are not supported there. Lanes-trace records expert routes
and exact post-prefill cache/frequency state for policy replay (see run_lanes_trace), including every
verification column with --spec dflash --draft-tokens K; it requires fixed K. Both modes take the
prompt length from the first --prompt-lengths value. --decode counts outputs per request for
lanes-bench and rounds for lanes-trace.
Lanes-time mode is the round timing A/B tool: per concurrency C of --lanes (each with
its own Program), C lanes are prefilled with prompts i + --prompt-offset of length
--prompt-lengths[0], then --decode captured speculative rounds of the fixed --draft-tokens K run
teacher-forced. Each round commits exactly one token per row: round 0 takes the prefill's
greedy token as its anchor, and row r's round i >= 1 takes token (C + offset) * L + r * rounds +
i - 1 of the stream, L the prompt length. Every build therefore executes the same round shapes
from the same anchors, whatever its acceptance or sampling (draft columns still come from each
build's drafter, and with the helper the prefill argmax can differ, so routes are only
approximately equal), and the host round time compares builds at equal work (with --sampler
p-less, round 0's anchor is the prefill's sampled token). At positive temperature every row that
produced more than one token then publishes fewer than it produced, so the count undo of a
truncated publication runs on it. --publish licensed instead publishes each round's
licensed tokens and takes the next anchor from them: the production path for speed A/Bs, whose
work follows each build's acceptance. It is valid with --expert-helper-pci. It writes
c<C>/timing.json: prompt_tokens, lanes, width (K + 1), sampler, temperature, seed, publish,
count_digests and packet_digest (with --count-digest, hexadecimal word-wise FNV-1a: each lane's
I32 token-count column after the rounds, and every round's licensed token packet and produced
counts in order), kv_capacity_tokens, warmup, round_ms (each round's host wall time from
decode_round to resolve_round, milliseconds), round_sides (each round's per-card timing,
RoundSides in microseconds: replay span, 5090 acquire waits and layer span, R9700 span, lead,
waits and busy time, validity, tail lookups and misses per codec, link bytes per card) and
steady_layers (per shape class over the rounds after --warmup: round and invalid-round counts and
mean [ring][layer] 5090 waits, R9700 waits and busy time in microseconds, helper tokens and
routes).
Pipeline-check mode (a HIP-enabled build with --expert-helper-pci, --spec dflash and
--draft-tokens K) gates lane-split pipelining of helper verification rounds (see
run_pipeline_check): at every --lanes batch size and chain width 2..K+1 whose round the policy
pipelines, the pipelined round's features, routes and committed continuation images must equal
each half's alone exactly, and at every shape a captured speculative round must equal the eager
verification of its chain. A shape counts only when its resident mirror set stayed fixed across
its runs (the route split follows it). It writes pipeline_check.json and exits 1 on any difference
or when no pipelined shape kept its mirror set.
Dflash-acceptance mode uses every [S,2048] input sequence at frontiers 64,128,...,1984, with
K=3, temperature 1, top-k 20, top-p .95 and verifier-selected anchors. It writes realized native
conditional accept-walk counts to dflash_acceptance.json, not integrated acceptance probabilities.
Trace mode prefills the first --prompt-lengths prompt, saves the expert cache's post-prefill
state, then runs --decode eager single-token steps (the decode graph's kernels and cache
transitions) on greedy tokens, or with --teacher on the tokens that follow the prompt, and writes:
  routes.npy                 int32 [N,layers,top-k]: the routed expert ids of every step and
                             layer
  codecs.npy                 uint8 [layers,experts]: each expert's record codec (0 NVFP4, 1 F3)
  owner_p<c>.npy             int32 [slots]: post-prefill owner (l * experts + e, or -1) of each
                             slot
                             of pool c (0 NVFP4, 1 F3)
  referenced_p<c>.npy        uint8 [slots]: post-prefill CLOCK reference bits of pool c
  clock_hands.npy            int32 [2]: post-prefill CLOCK hands
  trace.json                 the slot counts and, per bucket of --bucket steps, the device
                             counters' lookups and misses per codec
)";

enum class BenchSampler { Greedy, PLess };

struct Options {
    std::filesystem::path artifact;
    std::filesystem::path ngram_table;
    std::uint64_t ngram_ram_capacity_bytes = 0;
    std::vector<std::string> expert_helper_pci;
    std::filesystem::path tokens;
    std::filesystem::path out;
    std::int64_t sequences      = 1;
    bool split_mode             = false;
    bool retrieval_mode         = false;
    bool bench_mode             = false;
    bool trace_mode             = false;
    bool decode_forced_mode     = false;
    bool lanes_check_mode       = false;
    bool lanes_bench_mode       = false;
    bool dflash_acceptance_mode = false;
    ninfer::SpeculativeOptions speculative{};
    bool lanes_trace_mode    = false;
    bool lanes_time_mode     = false;
    bool pipeline_check_mode = false;
    std::int32_t bucket      = 128;
    // lanes-time: leading rounds the steady summary excludes.
    std::int32_t warmup = 20;
    bool teacher        = false;
    std::vector<std::int32_t> prompt_lengths{1024, 4096, 16384};
    std::int32_t decode_tokens = 2048;
    bool profile_decode        = false;
    bool all_logits            = false;
    bool residuals             = false;
    std::int32_t split         = 8;
    std::int32_t chunk         = 512;
    std::int32_t super_chunk   = 0; // 0: --chunk
    std::int32_t context       = 0;
    std::int32_t budget        = 512;
    // Expert-cache MiB; negative sizes the cache from free device memory.
    std::int64_t expert_cache_mib                        = -1;
    double window                                        = 1.0;
    std::int32_t window_min_tokens                       = 512;
    fn::ExpertStaging expert_staging                     = fn::ExpertStaging::Enabled;
    ninfer::ops::MoeActivationProfile prefill_activation = fn::ForwardOptions{}.prefill_activation;
    std::filesystem::path calib_counts;
    ninfer::ops::QsaKvFormat kv_format = ninfer::ops::QsaKvFormat::NVFP4G16;
    // Lane modes: the batch sizes (lanes-check) or concurrencies (lanes-bench).
    std::vector<std::int32_t> lane_counts{2, 4, 12};
    std::optional<std::int64_t> kv_capacity;
    // lanes-check: the prompt whose super-chunks interleave with the decode rounds (0: none),
    // taken from --interleave-tokens.
    std::int32_t interleave_tokens = 0;
    std::filesystem::path interleave_file;
    // lanes-bench: lane i's prompt is prompt index i + prompt_offset of the token stream.
    std::int32_t prompt_offset = 0;
#ifdef NINFER_QWEN4_EXPERT_HELPER
    fn::HelperPipeline helper_pipeline = fn::HelperPipeline::Enabled;
    fn::ExpertSideTable expert_sides;
    bool expert_adaptive = false;
#endif
    std::filesystem::path expert_route_profile;
    // lanes-bench: write c<C>/speculation.jsonl for every concurrency.
    bool speculation_log = false;
    std::optional<BenchSampler> bench_sampler;
    std::optional<float> bench_temperature;
    std::optional<std::uint64_t> bench_seed;
    // lanes-time: publish each round's licensed tokens instead of one teacher-forced token.
    bool publish_licensed = false;
    // lanes-time: digest each lane's token-count column after the rounds.
    bool count_digest = false;
};

std::int32_t parse_int(std::string_view text, std::string_view flag) {
    const std::string value(text);
    const auto invalid = [&] {
        return std::invalid_argument(std::string(flag) + ": invalid value '" + value + "'");
    };
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
        throw invalid();
    }
    try {
        const long long parsed = std::stoll(value);
        if (parsed > INT32_MAX) { throw invalid(); }
        return static_cast<std::int32_t>(parsed);
    } catch (const std::out_of_range&) { throw invalid(); }
}

std::vector<std::int32_t> parse_list(std::string_view text, std::string_view flag) {
    std::vector<std::int32_t> values;
    const std::string list(text);
    for (std::size_t at = 0; at <= list.size();) {
        const std::size_t comma = std::min(list.find(',', at), list.size());
        values.push_back(parse_int(list.substr(at, comma - at), flag));
        at = comma + 1;
    }
    return values;
}

Options parse(std::span<char*> args) {
    Options options;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view flag = args[i];
        const auto value            = [&]() -> std::string_view {
            if (i + 1 >= args.size()) {
                throw std::invalid_argument(std::string(flag) + " needs a value");
            }
            return args[++i];
        };
        if (flag == "--artifact") {
            options.artifact = value();
        } else if (flag == "--ngram-table") {
            options.ngram_table = value();
        } else if (flag == "--ngram-ram-capacity") {
            options.ngram_ram_capacity_bytes = static_cast<std::uint64_t>(parse_int(value(), flag))
                                               << 20U;
        } else if (flag == "--tokens") {
            options.tokens = value();
        } else if (flag == "--out") {
            options.out = value();
        } else if (flag == "--sequences") {
            options.sequences = parse_int(value(), flag);
        } else if (flag == "--mode") {
            const std::string_view mode = value();
            if (mode != "prefill" && mode != "split" && mode != "retrieval" &&
                mode != "decode-forced" && mode != "bench" && mode != "trace" &&
                mode != "lanes-check" && mode != "lanes-bench" && mode != "lanes-trace" &&
                mode != "lanes-time" && mode != "dflash-acceptance" && mode != "pipeline-check") {
                throw std::invalid_argument("--mode: prefill, split, retrieval, decode-forced, "
                                            "bench, trace, lanes-check, "
                                            "lanes-bench, lanes-trace, lanes-time, "
                                            "dflash-acceptance or pipeline-check");
            }
            options.split_mode             = mode == "split";
            options.retrieval_mode         = mode == "retrieval";
            options.decode_forced_mode     = mode == "decode-forced";
            options.bench_mode             = mode == "bench";
            options.trace_mode             = mode == "trace";
            options.lanes_check_mode       = mode == "lanes-check";
            options.lanes_bench_mode       = mode == "lanes-bench";
            options.dflash_acceptance_mode = mode == "dflash-acceptance";
            options.lanes_trace_mode       = mode == "lanes-trace";
            options.lanes_time_mode        = mode == "lanes-time";
            options.pipeline_check_mode    = mode == "pipeline-check";
        } else if (flag == "--logits") {
            const std::string_view which = value();
            if (which != "last" && which != "all") {
                throw std::invalid_argument("--logits: last or all");
            }
            options.all_logits = which == "all";
        } else if (flag == "--residuals") {
            options.residuals = true;
        } else if (flag == "--split") {
            options.split = parse_int(value(), flag);
        } else if (flag == "--super-chunk") {
            options.super_chunk = parse_int(value(), flag);
        } else if (flag == "--chunk") {
            options.chunk = parse_int(value(), flag);
        } else if (flag == "--context") {
            options.context = parse_int(value(), flag);
        } else if (flag == "--budget") {
            options.budget = parse_int(value(), flag);
        } else if (flag == "--prompt-lengths") {
            options.prompt_lengths = parse_list(value(), flag);
        } else if (flag == "--spec") {
            options.speculative.backend = ninfer::product::parse_speculative_backend(value());
        } else if (flag == "--draft-tokens") {
            options.speculative.draft_tokens = static_cast<std::uint32_t>(parse_int(value(), flag));
        } else if (flag == "--adaptive-draft") {
            options.speculative.adaptive_draft = true;
        } else if (flag == "--speculation-log") {
            options.speculation_log = true;
        } else if (flag == "--helper-pipeline") {
            const std::string_view which = value();
            if (which != "on" && which != "off") {
                throw std::invalid_argument("--helper-pipeline: on or off");
            }
#ifdef NINFER_QWEN4_EXPERT_HELPER
            options.helper_pipeline =
                which == "on" ? fn::HelperPipeline::Enabled : fn::HelperPipeline::Disabled;
#else
            throw std::invalid_argument("--helper-pipeline requires a helper leaf built with "
                                        "NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
#endif
        } else if (flag == "--expert-side-table") {
#ifdef NINFER_QWEN4_EXPERT_HELPER
            options.expert_sides = fn::read_expert_side_table(std::filesystem::path(value()));
#else
            throw std::invalid_argument("--expert-side-table requires a helper leaf built with "
                                        "NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
#endif
        } else if (flag == "--expert-residency") {
            const std::string_view which = value();
            if (which != "static" && which != "adaptive") {
                throw std::invalid_argument("--expert-residency: static or adaptive");
            }
#ifdef NINFER_QWEN4_EXPERT_HELPER
            options.expert_adaptive = which == "adaptive";
#else
            throw std::invalid_argument("--expert-residency requires a helper leaf built with "
                                        "NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
#endif
        } else if (flag == "--expert-route-profile") {
            options.expert_route_profile = std::filesystem::path(value());
        } else if (flag == "--expert-helper-pci") {
            ninfer::append_expert_helper_pci(options.expert_helper_pci, value());
        } else if (flag == "--profile-decode") {
            options.profile_decode = true;
        } else if (flag == "--decode") {
            options.decode_tokens = parse_int(value(), flag);
        } else if (flag == "--teacher") {
            options.teacher = true;
        } else if (flag == "--bucket") {
            options.bucket = parse_int(value(), flag);
        } else if (flag == "--warmup") {
            options.warmup = parse_int(value(), flag);
        } else if (flag == "--window") {
            const std::string text(value());
            std::size_t used = 0;
            try {
                options.window = std::stod(text, &used);
            } catch (const std::exception&) { used = 0; }
            if (used != text.size() || !(options.window >= 0.0 && options.window <= 1.0)) {
                throw std::invalid_argument("--window: a fraction in [0,1]");
            }
        } else if (flag == "--window-min-tokens") {
            options.window_min_tokens = parse_int(value(), flag);
        } else if (flag == "--prefill-activation") {
            const std::string_view profile = value();
            if (profile != "A16" && profile != "A8") {
                throw std::invalid_argument("--prefill-activation: A16 or A8");
            }
            options.prefill_activation = profile == "A8" ? ninfer::ops::MoeActivationProfile::A8
                                                         : ninfer::ops::MoeActivationProfile::A16;
        } else if (flag == "--expert-staging") {
            const std::string_view staging = value();
            if (staging != "on" && staging != "off") {
                throw std::invalid_argument("--expert-staging: on or off");
            }
            options.expert_staging =
                staging == "on" ? fn::ExpertStaging::Enabled : fn::ExpertStaging::Disabled;
        } else if (flag == "--expert-cache-mib") {
            options.expert_cache_mib = parse_int(value(), flag);
        } else if (flag == "--calib-counts") {
            options.calib_counts = value();
        } else if (flag == "--kv-format") {
            const std::string_view format = value();
            if (format != "nvfp4" && format != "bf16") {
                throw std::invalid_argument("--kv-format: nvfp4 or bf16");
            }
            options.kv_format = format == "bf16" ? ninfer::ops::QsaKvFormat::BF16
                                                 : ninfer::ops::QsaKvFormat::NVFP4G16;
        } else if (flag == "--lanes") {
            options.lane_counts = parse_list(value(), flag);
        } else if (flag == "--kv-capacity") {
            options.kv_capacity = parse_int(value(), flag);
        } else if (flag == "--interleave") {
            options.interleave_tokens = parse_int(value(), flag);
        } else if (flag == "--interleave-tokens") {
            options.interleave_file = value();
        } else if (flag == "--prompt-offset") {
            options.prompt_offset = parse_int(value(), flag);
        } else if (flag == "--sampler") {
            const auto sampler = value();
            if (sampler != "greedy" && sampler != "p-less") {
                throw std::invalid_argument("--sampler: greedy or p-less");
            }
            options.bench_sampler =
                sampler == "greedy" ? BenchSampler::Greedy : BenchSampler::PLess;
        } else if (flag == "--temperature") {
            const auto text      = value();
            const auto* begin    = text.data();
            const auto* end      = begin + text.size();
            float temperature    = 0.0F;
            const auto [ptr, ec] = std::from_chars(begin, end, temperature);
            if (ec != std::errc{} || ptr != end || !(temperature >= 0.0F && temperature <= 2.0F)) {
                throw std::invalid_argument("--temperature: a finite number in [0,2]");
            }
            options.bench_temperature = temperature;
        } else if (flag == "--seed") {
            const auto text      = value();
            const auto* begin    = text.data();
            const auto* end      = begin + text.size();
            std::uint64_t seed   = 0;
            const auto [ptr, ec] = std::from_chars(begin, end, seed);
            if (ec != std::errc{} || ptr != end) {
                throw std::invalid_argument("--seed: an unsigned 64-bit integer");
            }
            options.bench_seed = seed;
        } else if (flag == "--publish") {
            const auto publish = value();
            if (publish != "one" && publish != "licensed") {
                throw std::invalid_argument("--publish: one or licensed");
            }
            options.publish_licensed = publish == "licensed";
        } else if (flag == "--count-digest") {
            options.count_digest = true;
        } else {
            throw std::invalid_argument("unknown argument " + std::string(flag));
        }
    }
    if (options.artifact.empty() || options.ngram_table.empty() || options.tokens.empty() ||
        options.out.empty()) {
        throw std::invalid_argument("--artifact, --ngram-table, --tokens and --out are required");
    }
    ninfer::targets::validate_expert_helper_option(options.expert_helper_pci,
                                                   fn::Package::model_id);
    if (!options.expert_helper_pci.empty() &&
        (!options.calib_counts.empty() || options.trace_mode || options.lanes_trace_mode)) {
        throw std::invalid_argument(
            "--expert-helper-pci uses the compiled placement profile; --calib-counts and "
            "cache trace modes are CUDA-only");
    }
#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
    if (options.trace_mode || options.lanes_trace_mode) {
        throw std::invalid_argument("the cache trace modes need a leaf whose expert cache admits "
                                    "records on demand; this leaf keeps them resident");
    }
#endif
    if (options.sequences < 1) { throw std::invalid_argument("--sequences must be positive"); }
    if (options.decode_tokens < 1) { throw std::invalid_argument("--decode must be positive"); }
    if (options.bucket < 1) { throw std::invalid_argument("--bucket must be positive"); }
    fn::validate_speculative_options(options.speculative);
    if (!options.lanes_bench_mode && !options.lanes_trace_mode && !options.lanes_time_mode &&
        !options.pipeline_check_mode &&
        options.speculative.backend != ninfer::SpeculativeBackend::None) {
        throw std::invalid_argument("--spec applies only to lanes-bench, lanes-trace, lanes-time "
                                    "and pipeline-check; dflash-acceptance fixes K=3");
    }
#ifdef NINFER_QWEN4_EXPERT_HELPER
    if (options.expert_adaptive &&
        (!options.lanes_time_mode || options.expert_helper_pci.empty())) {
        throw std::invalid_argument("--expert-residency adaptive needs lanes-time mode and "
                                    "--expert-helper-pci");
    }
#endif
    if (options.speculation_log && !options.lanes_bench_mode) {
        throw std::invalid_argument("--speculation-log applies only to lanes-bench");
    }
    if (!options.expert_route_profile.empty() && !options.lanes_time_mode) {
        throw std::invalid_argument("--expert-route-profile applies only to lanes-time");
    }
    if (options.lanes_time_mode &&
        (options.speculative.backend == ninfer::SpeculativeBackend::None ||
         options.speculative.adaptive_draft || options.warmup < 0 ||
         options.warmup >= options.decode_tokens)) {
        throw std::invalid_argument("lanes-time needs --spec dflash with a fixed --draft-tokens K "
                                    "and --warmup below --decode");
    }
    if (!options.lanes_bench_mode && !options.lanes_time_mode &&
        (options.bench_sampler || options.bench_temperature || options.bench_seed)) {
        throw std::invalid_argument(
            "--sampler, --temperature and --seed apply only to lanes-bench and lanes-time");
    }
    if (!options.lanes_time_mode && (options.publish_licensed || options.count_digest)) {
        throw std::invalid_argument("--publish and --count-digest apply only to lanes-time");
    }
    return options;
}

ninfer::ops::QsaSelectBudget select_budget(std::int32_t blocks) {
    switch (blocks) {
    case 512:
        return ninfer::ops::QsaSelectBudget::Blocks512;
    case 1024:
        return ninfer::ops::QsaSelectBudget::Blocks1024;
    case 2048:
        return ninfer::ops::QsaSelectBudget::Blocks2048;
    default:
        throw std::invalid_argument("--budget must be 512, 1024 or 2048");
    }
}

struct TokenFile {
    std::vector<std::int32_t> tokens;
    std::int64_t sequences = 1;
};

// Reads a C-order '<i4' .npy [S,T], or raw little-endian I32 ids holding `raw_sequences`
// sequences.
TokenFile read_tokens(const std::filesystem::path& path, std::int64_t raw_sequences) {
    TokenFile out{.tokens = {}, .sequences = raw_sequences};
    std::vector<std::byte> bytes;
    if (path.extension() == ".npy") {
        fnt::NpyArray array = fnt::read_npy(path, "<i4", sizeof(std::int32_t));
        if (array.shape.size() != 2 || array.shape[0] < 1 || array.shape[1] < 1) {
            throw std::runtime_error(path.string() + " must hold a nonempty [S,T] array");
        }
        out.sequences = array.shape[0];
        bytes         = std::move(array.data);
    } else {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) { throw std::runtime_error("cannot open " + path.string()); }
        bytes.resize(static_cast<std::size_t>(file.tellg()));
        file.seekg(0);
        file.read(reinterpret_cast<char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        if (!file) { throw std::runtime_error("cannot read " + path.string()); }
    }
    if (bytes.empty() || bytes.size() % sizeof(std::int32_t) != 0) {
        throw std::runtime_error(path.string() + " is not a nonempty I32 array");
    }
    out.tokens.resize(bytes.size() / sizeof(std::int32_t));
    std::memcpy(out.tokens.data(), bytes.data(), bytes.size());
    return out;
}

// Calibration routing counts: a C-order '<i8' .npy [layers,experts] of nonnegative counts.
std::vector<std::uint64_t> read_counts(const std::filesystem::path& path) {
    const fnt::NpyArray array = fnt::read_npy(path, "<i8", sizeof(std::int64_t));
    if (array.shape != std::vector<std::int64_t>{fn::kLayers, fn::kMoeExperts}) {
        throw std::runtime_error(path.string() + " must hold [" + std::to_string(fn::kLayers) +
                                 "," + std::to_string(fn::kMoeExperts) + "] counts");
    }
    std::vector<std::int64_t> counts(array.data.size() / sizeof(std::int64_t));
    std::memcpy(counts.data(), array.data.data(), array.data.size());
    std::vector<std::uint64_t> out;
    out.reserve(counts.size());
    for (const std::int64_t count : counts) {
        if (count < 0) { throw std::runtime_error(path.string() + " holds a negative count"); }
        out.push_back(static_cast<std::uint64_t>(count));
    }
    return out;
}

// IEEE binary16 bits of x, rounded to nearest even; overflow saturates to infinity.
std::uint16_t half_bits(float x) {
    const auto bits               = std::bit_cast<std::uint32_t>(x);
    const std::uint32_t sign      = (bits >> 16U) & 0x8000U;
    const std::uint32_t magnitude = bits & 0x7fffffffU;
    if (magnitude >= 0x7f800000U) { // infinity or NaN
        return static_cast<std::uint16_t>(sign | 0x7c00U | (magnitude > 0x7f800000U ? 0x200U : 0U));
    }
    if (magnitude >= 0x477ff000U) { return static_cast<std::uint16_t>(sign | 0x7c00U); }
    if (magnitude < 0x38800000U) { // binary16 subnormal or zero: scale into the 2^-24 grid
        const float scaled = std::bit_cast<float>(magnitude) * 16777216.0F; // exact, < 1024
        return static_cast<std::uint16_t>(sign |
                                          static_cast<std::uint32_t>(std::nearbyint(scaled)));
    }
    const std::uint32_t rebiased = magnitude - 0x38000000U; // exponent bias 127 -> 15
    const std::uint32_t rounding = 0xfffU + ((rebiased >> 13U) & 1U);
    return static_cast<std::uint16_t>(sign | ((rebiased + rounding) >> 13U));
}

// Device tensor contents in storage order, after synchronizing the forward stream.
std::vector<std::uint16_t> download_bf16(const ninfer::Tensor& tensor, cudaStream_t stream) {
    std::vector<std::uint16_t> host(static_cast<std::size_t>(tensor.numel()));
    CUDA_CHECK(
        cudaMemcpyAsync(host.data(), tensor.data, tensor.bytes(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return host;
}

void append(const std::filesystem::path& path, std::span<const std::uint16_t> values) {
    std::ofstream file(path, std::ios::binary | std::ios::app);
    file.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size_bytes()));
    if (!file) { throw std::runtime_error("cannot write " + path.string()); }
}

double bf16_value(std::uint16_t bits) {
    return static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U));
}

// float16 log-softmax of one position's BF16 logits, evaluated in FP64.
std::vector<std::uint16_t> log_softmax_half(std::span<const std::uint16_t> logits) {
    double maximum = -INFINITY;
    for (const std::uint16_t bits : logits) { maximum = std::max(maximum, bf16_value(bits)); }
    double sum = 0.0;
    for (const std::uint16_t bits : logits) { sum += std::exp(bf16_value(bits) - maximum); }
    const double log_sum = std::log(sum);
    std::vector<std::uint16_t> out(logits.size());
    for (std::size_t v = 0; v < logits.size(); ++v) {
        out[v] = half_bits(static_cast<float>(bf16_value(logits[v]) - maximum - log_sum));
    }
    return out;
}

struct Comparison {
    double max_abs  = 0.0;
    double mean_abs = 0.0;
    double kl       = 0.0;
    bool top1_agree = false;
};

// Compares two BF16 logit vectors of one position: reference p (prefill) against q (steps).
Comparison compare(std::span<const std::uint16_t> p, std::span<const std::uint16_t> q) {
    Comparison out;
    double p_max      = -INFINITY;
    double q_max      = -INFINITY;
    std::size_t p_arg = 0;
    std::size_t q_arg = 0;
    for (std::size_t v = 0; v < p.size(); ++v) {
        const double a = bf16_value(p[v]);
        const double b = bf16_value(q[v]);
        const double d = std::abs(a - b);
        out.max_abs    = std::max(out.max_abs, d);
        out.mean_abs += d;
        if (a > p_max) {
            p_max = a;
            p_arg = v;
        }
        if (b > q_max) {
            q_max = b;
            q_arg = v;
        }
    }
    out.mean_abs /= static_cast<double>(p.size());
    out.top1_agree = p_arg == q_arg;
    double p_sum   = 0.0;
    double q_sum   = 0.0;
    for (std::size_t v = 0; v < p.size(); ++v) {
        p_sum += std::exp(bf16_value(p[v]) - p_max);
        q_sum += std::exp(bf16_value(q[v]) - q_max);
    }
    const double p_log_sum = std::log(p_sum);
    const double q_log_sum = std::log(q_sum);
    for (std::size_t v = 0; v < p.size(); ++v) {
        const double log_p = bf16_value(p[v]) - p_max - p_log_sum;
        const double log_q = bf16_value(q[v]) - q_max - q_log_sum;
        out.kl += std::exp(log_p) * (log_p - log_q);
    }
    return out;
}

fn::ProgramOptions program_options_for(const Options& options, std::int32_t context,
                                       fn::LogitColumns logits,
                                       std::span<const std::uint64_t> calib_counts,
                                       std::int32_t lanes                      = 1,
                                       std::optional<std::int64_t> kv_capacity = std::nullopt) {
    fn::ProgramOptions program_options{
        .ngram_table              = options.ngram_table,
        .ngram_ram_capacity_bytes = options.ngram_ram_capacity_bytes,
        .context_tokens           = context,
        .lanes                    = lanes,
        .kv_capacity_tokens       = kv_capacity,
        .kv_format                = options.kv_format,
        .forward =
            fn::ForwardOptions{
                .max_chunk_tokens = options.chunk,
                .super_chunk_tokens =
                    options.super_chunk == 0 ? options.chunk : options.super_chunk,
                .select_budget = select_budget(options.budget),
                .logits        = logits,
                .trace_verify_routes =
                    (options.lanes_trace_mode || options.pipeline_check_mode) &&
                    options.speculative.backend != ninfer::SpeculativeBackend::None,
                .window_min_tokens  = options.window_min_tokens,
                .expert_staging     = options.expert_staging,
                .prefill_activation = options.prefill_activation,
            },
        .speculative          = options.speculative,
        .expert_window_layers = options.window,
        .expert_cache_bytes   = std::nullopt,
        .calib_counts         = calib_counts,
        .expert_helper_pci    = options.expert_helper_pci.empty()
                                    ? std::nullopt
                                    : std::optional{options.expert_helper_pci.front()},
#ifdef NINFER_QWEN4_EXPERT_HELPER
        .helper_pipeline  = options.helper_pipeline,
        .expert_sides     = options.expert_sides,
        .expert_residency = options.expert_adaptive ? fn::ExpertResidencyMode::Adaptive
                                                    : fn::ExpertResidencyMode::Static,
#endif
    };
    program_options.expert_route_profile_path = options.expert_route_profile;
    if (options.expert_cache_mib >= 0) {
        program_options.expert_cache_bytes = static_cast<std::size_t>(options.expert_cache_mib)
                                             << 20U;
    }
    return program_options;
}

void print_plan(fn::Program& program) {
    std::cerr << program.lanes() << " lanes, QSA pool " << program.kv_capacity_tokens()
              << " tokens, state " << program.state().device_bytes() << " B, activations "
              << program.forward().activation_bytes() << " B, workspace "
              << program.forward().workspace_bytes() << " B, ";
#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
    std::cerr << "resident experts " << program.experts().resident_bytes() << " B, host tail "
              << program.experts().tail_records() << " records (" << program.experts().tail_bytes()
              << " B)\n";
#else
    const fn::ExpertSlotPlan& slots = program.experts().plan();
    std::cerr << "streaming windows " << program.forward().window_bytes() << " B, expert slots "
              << slots.slots[0] << " NVFP4 + " << slots.slots[1] << " F3 (" << slots.bytes()
              << " B) + " << program.experts().flex_slots() << " F3 over idle QSA extents\n";
#endif
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// Decode rounds of the bench's first reporting window; the second covers every timed round.
constexpr std::int32_t kFirstWindowSteps = 256;

// Timing and device expert-cache counters of a window of timed decode rounds of `rows` lanes.
struct DecodeWindow {
    std::int32_t rows     = 1;
    std::int32_t steps    = 0;
    double seconds        = 0.0; // wall time of the window's rounds
    double replay_seconds = 0.0;
    double gather_seconds = 0.0;
    fn::ExpertCacheCounts counts;

    void add(const fn::RoundTiming& round) {
        ++steps;
        replay_seconds += static_cast<double>(round.replay_ms) * 1e-3;
        gather_seconds += round.gather_seconds;
    }

    // One summary line to `log` and one JSON object to `json`; per-round values are per token at
    // one lane. Replay time spans the round's graphs including any exposed n-gram wait, and the
    // host gather overlaps it, so the host gap is the round time outside the replay interval.
    void report(std::ostream& log, std::ostream& json) const {
        // PCIe time of the misses at the measured mapped-read rate of the plan (26.8 GB/s).
        constexpr double kMappedReadBytesPerSecond = 26.8e9;
        std::int64_t lookups                       = 0;
        std::int64_t misses                        = 0;
        std::int64_t miss_bytes                    = 0;
        for (std::size_t codec = 0; codec < counts.lookups.size(); ++codec) {
            lookups += counts.lookups[codec];
            misses += counts.misses[codec];
            miss_bytes += counts.misses[codec] *
                          fn::expert_record_bytes(static_cast<ninfer::ops::MoeExpertCodec>(codec));
        }
        const double hit_rate =
            lookups == 0 ? 0.0 : 1.0 - static_cast<double>(misses) / static_cast<double>(lookups);
        const double per_round_ms         = seconds * 1e3 / steps;
        const double replay_ms            = replay_seconds * 1e3 / steps;
        const double gather_ms            = gather_seconds * 1e3 / steps;
        const double miss_bytes_per_round = static_cast<double>(miss_bytes) / steps;
        const double aggregate            = static_cast<double>(rows) * steps / seconds;
        const auto misses_per_round       = [&](ninfer::ops::MoeExpertCodec codec) {
            return static_cast<double>(counts.misses[static_cast<std::size_t>(codec)]) / steps;
        };
        log << steps << " rounds of " << rows << ": aggregate " << aggregate << " tok/s, per lane "
            << steps / seconds << " tok/s (per round " << per_round_ms << " ms: replay "
            << replay_ms << ", n-gram gather " << gather_ms << " overlapping replay, host "
            << per_round_ms - replay_ms << "); expert-cache hit rate " << hit_rate << ", PCIe "
            << miss_bytes_per_round / 1e6 << " MB/round\n";
        json << "{\"rounds\": " << steps << ", \"lanes\": " << rows
             << ", \"aggregate_tokens_per_second\": " << aggregate
             << ", \"lane_tokens_per_second\": " << steps / seconds
             << ", \"round_ms\": " << per_round_ms << ", \"replay_ms_per_round\": " << replay_ms
             << ", \"ngram_gather_ms_per_round\": " << gather_ms
             << ", \"host_gap_ms_per_round\": " << per_round_ms - replay_ms
             << ", \"expert_cache_hit_rate\": " << hit_rate << ", \"nvfp4_misses_per_round\": "
             << misses_per_round(ninfer::ops::MoeExpertCodec::Nvfp4G16)
             << ", \"f3_misses_per_round\": "
             << misses_per_round(ninfer::ops::MoeExpertCodec::F3G32)
             << ", \"pcie_record_bytes_per_round\": " << miss_bytes_per_round
             << ", \"pcie_ms_per_round_at_26_8_gb_per_s\": "
             << miss_bytes_per_round / kMappedReadBytesPerSecond * 1e3 << "}";
    }
};

// Prefills `prompt` on an open lane through prefill_step and returns the first sampled token.
std::int32_t prefill_prompt(fn::Program& program, fn::Lane lane,
                            std::span<const std::int32_t> prompt) {
    for (;;) {
        const fn::PrefillStep step = program.prefill_step(lane, prompt);
        prompt                     = prompt.subspan(static_cast<std::size_t>(step.consumed));
        if (step.complete) { return step.next_token; }
    }
}

// Opens a greedy lane reserving `tokens`; throws when none is free.
fn::Lane open_greedy(fn::Program& program, std::int64_t tokens) {
    const std::optional<fn::Lane> lane = program.open_lane(tokens, fn::LaneSampling{});
    if (!lane.has_value()) {
        throw std::runtime_error("no lane or pages for " + std::to_string(tokens) + " tokens");
    }
    return *lane;
}

// Greedy device sampling configurations of `rows` rows (no counts, no mask).
std::vector<ninfer::ops::SamplingConfig> greedy_configs(std::size_t rows) {
    return std::vector<ninfer::ops::SamplingConfig>(rows);
}

// Runs `rounds` timed greedy decode rounds over `lanes` from `tokens` (updated to the last
// sampled ones), filling the first-window and whole-run statistics; returns every round's tokens.
std::vector<std::int32_t> timed_rounds(fn::Program& program, std::span<const fn::Lane> lanes,
                                       std::vector<std::int32_t>& tokens, std::int32_t rounds,
                                       bool profile, std::array<DecodeWindow, 2>& windows) {
    fn::Forward& forward = program.forward();
    const auto rows      = static_cast<std::int32_t>(lanes.size());
    windows              = {DecodeWindow{.rows = rows}, DecodeWindow{.rows = rows}};
    std::vector<std::int32_t> next(lanes.size());
    std::vector<std::int32_t> history;
    history.reserve(static_cast<std::size_t>(rounds) * lanes.size());
    const std::int32_t first_steps = std::min(kFirstWindowSteps, rounds);
    forward.clear_expert_cache_counts();
    if (profile) { CUDA_CHECK(cudaProfilerStart()); }
    const auto start = std::chrono::steady_clock::now();
    for (std::int32_t round = 0; round < rounds; ++round) {
        program.decode(lanes, tokens, next);
        if (round < first_steps) { windows[0].add(program.last_round()); }
        windows[1].add(program.last_round());
        tokens = next;
        history.insert(history.end(), next.begin(), next.end());
        if (round + 1 == first_steps) {
            windows[0].seconds = seconds_since(start);
            windows[0].counts  = forward.expert_cache_counts();
        }
    }
    windows[1].seconds = seconds_since(start);
    if (profile) { CUDA_CHECK(cudaProfilerStop()); }
    windows[1].counts = forward.expert_cache_counts();
    return history;
}

int run_bench(const Options& options, std::span<const std::int32_t> stream_tokens) {
    std::int32_t longest = 0;
    for (const std::int32_t length : options.prompt_lengths) {
        if (length < 1) { throw std::invalid_argument("prompt lengths must be positive"); }
        if (static_cast<std::size_t>(length) > stream_tokens.size()) {
            throw std::invalid_argument("prompt length " + std::to_string(length) +
                                        " exceeds the token file's " +
                                        std::to_string(stream_tokens.size()) + " tokens");
        }
        longest = std::max(longest, length);
    }
    std::filesystem::create_directories(options.out);
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(options.artifact);
    const fn::LoadedModel model(reader, device);
    const std::vector<std::uint64_t> calib_counts = options.calib_counts.empty()
                                                        ? std::vector<std::uint64_t>{}
                                                        : read_counts(options.calib_counts);
    // The prompt, one warm-up round and the timed rounds, or --context when larger.
    const std::int64_t context =
        std::max<std::int64_t>(std::int64_t{longest} + 1 + options.decode_tokens, options.context);
    if (context > fn::kQsa.native_capacity) {
        throw std::invalid_argument("prompt plus decode steps exceed the context capacity");
    }
    fn::Program program(model,
                        program_options_for(options, static_cast<std::int32_t>(context),
                                            fn::LogitColumns::Last, calib_counts, 1,
                                            options.kv_capacity),
                        device);
    print_plan(program);

    std::ofstream report(options.out / "bench.json");
    report << std::setprecision(6) << "[\n";
    for (std::size_t run_index = 0; run_index < options.prompt_lengths.size(); ++run_index) {
        const std::int32_t length = options.prompt_lengths[run_index];
        const auto prompt         = stream_tokens.first(static_cast<std::size_t>(length));
        const fn::Lane lane       = open_greedy(program, context);
        const auto prefill_start  = std::chrono::steady_clock::now();
        std::vector<std::int32_t> token{prefill_prompt(program, lane, prompt)};
        const double prefill_seconds = seconds_since(prefill_start);

        // One untimed round first: the first replay follows the prefill's cache churn.
        std::vector<std::int32_t> next(1);
        program.decode(std::span<const fn::Lane>(&lane, 1), token, next);
        token                          = next;
        const std::int32_t first_token = token[0];
        std::array<DecodeWindow, 2> windows{};
        const std::vector<std::int32_t> graph_tokens =
            timed_rounds(program, std::span<const fn::Lane>(&lane, 1), token, options.decode_tokens,
                         options.profile_decode, windows);
        program.close_lane(lane);

        // The graph replays the eager round's kernels on the same inputs, so greedy continuations
        // from the same prompt must agree token for token (expert-cache contents change only where
        // a record is read from, never its values). Checked on the first prompt length: the count
        // of agreeing timed rounds, -2 when the warm-up token already differs, -1 when unchecked.
        std::int32_t agreeing = -1;
        if (run_index == 0) {
            const fn::Lane eager_lane = open_greedy(program, context);
            const std::array<fn::Lane, 1> lanes{eager_lane};
            const std::vector<ninfer::ops::SamplingConfig> configs = greedy_configs(1);
            std::int32_t eager = prefill_prompt(program, eager_lane, prompt);
            const auto step    = [&](std::int32_t input) {
                return program.forward()
                    .decode(lanes, std::span<const std::int32_t>(&input, 1), configs,
                            fn::RoundLogprobs::Skip, fn::DecodeExecution::Eager)
                    .tokens[0];
            };
            eager    = step(eager);
            agreeing = eager == first_token ? 0 : -2;
            for (std::size_t s = 0; agreeing >= 0 && s < graph_tokens.size(); ++s) {
                eager = step(eager);
                if (eager != graph_tokens[s]) { break; }
                ++agreeing;
            }
            program.close_lane(eager_lane);
            std::cerr << "graph vs eager greedy decode: " << agreeing << " of "
                      << graph_tokens.size() << " tokens agree\n";
        }

        std::cerr << "prompt " << length << ": prefill " << length / prefill_seconds << " tok/s\n";
        report << "  {\"prompt_tokens\": " << length
               << ", \"prefill_tokens_per_second\": " << length / prefill_seconds;
        for (std::size_t w = 0; w < windows.size(); ++w) {
            const char* name = w == 0 ? "first" : "whole";
            std::cerr << "  " << name << ' ';
            report << ", \"" << name << "\": ";
            windows[w].report(std::cerr, report);
        }
        report << ", \"graph_eager_agreeing_tokens\": " << agreeing << "}"
               << (run_index + 1 < options.prompt_lengths.size() ? ",\n" : "\n");
    }
    report << "]\n";
    if (!report) { throw std::runtime_error("cannot write bench.json"); }
    return 0;
}

template <class T>
std::vector<T> download(const ninfer::Tensor& tensor, cudaStream_t stream) {
    std::vector<T> host(static_cast<std::size_t>(tensor.bytes()) / sizeof(T));
    CUDA_CHECK(
        cudaMemcpyAsync(host.data(), tensor.data, tensor.bytes(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return host;
}

#ifndef NINFER_QWEN4_RESIDENT_EXPERTS
template <class T>
void write_npy(const std::filesystem::path& path, std::string_view descr,
               std::span<const std::int64_t> shape, std::span<const T> values) {
    fnt::NpyWriter writer(path, descr, shape);
    writer.write(std::as_bytes(values));
}

// Writes the expert cache's state (the starting point of a policy replay) into `dir`: per pool c
// owner_p<c>.npy and referenced_p<c>.npy, clock_hands.npy, and every expert's codec codecs.npy.
void dump_cache_state(fn::Program& program, const std::filesystem::path& dir,
                      ninfer::DeviceContext& device) {
    const ninfer::ops::MoeExpertCache cache = program.experts().cache();
    for (std::int32_t pool = 0; pool < ninfer::ops::kMoeCacheCodecTags; ++pool) {
        const ninfer::ops::MoeExpertSlotPool& slots = cache.pools[pool];
        const std::string tag                       = std::to_string(pool);
        const std::vector<std::int32_t> owner =
            slots.owner.data == nullptr ? std::vector<std::int32_t>{}
                                        : download<std::int32_t>(slots.owner, device.stream);
        const std::vector<std::uint8_t> referenced =
            slots.referenced.data == nullptr
                ? std::vector<std::uint8_t>{}
                : download<std::uint8_t>(slots.referenced, device.stream);
        const std::array<std::int64_t, 1> shape{static_cast<std::int64_t>(owner.size())};
        write_npy(dir / ("owner_p" + tag + ".npy"), "<i4", shape,
                  std::span<const std::int32_t>(owner));
        write_npy(dir / ("referenced_p" + tag + ".npy"), "|u1", shape,
                  std::span<const std::uint8_t>(referenced));
    }
    const auto frequency = download<std::int32_t>(cache.frequency.counts, device.stream);
    const auto lookups   = download<std::int32_t>(cache.frequency.lookups, device.stream);
    write_npy(dir / "frequency.npy", "<i4",
              std::array<std::int64_t, 2>{fn::kLayers, fn::kMoeExperts},
              std::span<const std::int32_t>(frequency));
    write_npy(dir / "frequency_lookups.npy", "<i4", std::array<std::int64_t, 1>{1},
              std::span<const std::int32_t>(lookups));
    const std::vector<std::int32_t> hands =
        download<std::int32_t>(cache.clock_hands, device.stream);
    write_npy(dir / "clock_hands.npy", "<i4",
              std::array<std::int64_t, 1>{ninfer::ops::kMoeCacheCodecTags},
              std::span<const std::int32_t>(hands));
    const std::vector<std::uint64_t> host_table =
        download<std::uint64_t>(program.experts().host_table(), device.stream);
    std::vector<std::uint8_t> codecs(host_table.size());
    std::ranges::transform(host_table, codecs.begin(), [](std::uint64_t address) {
        return static_cast<std::uint8_t>(address & 1U);
    });
    write_npy(dir / "codecs.npy", "|u1",
              std::array<std::int64_t, 2>{
                  static_cast<std::int64_t>(codecs.size()) / fn::kMoeExperts, fn::kMoeExperts},
              std::span<const std::uint8_t>(codecs));
}

int run_trace(const Options& options, std::span<const std::int32_t> stream_tokens) {
    const std::int32_t length = options.prompt_lengths.front();
    const std::size_t needed =
        static_cast<std::size_t>(length) +
        (options.teacher ? static_cast<std::size_t>(options.decode_tokens) : 0);
    if (length < 1 || needed > stream_tokens.size()) {
        throw std::invalid_argument(
            "trace mode: the prompt (and with --teacher its continuation) exceeds the tokens");
    }
    std::filesystem::create_directories(options.out);
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(options.artifact);
    const fn::LoadedModel model(reader, device);
    const std::vector<std::uint64_t> calib_counts = options.calib_counts.empty()
                                                        ? std::vector<std::uint64_t>{}
                                                        : read_counts(options.calib_counts);
    const std::int64_t context =
        std::max<std::int64_t>(std::int64_t{length} + options.decode_tokens, options.context);
    if (context > fn::kQsa.native_capacity) {
        throw std::invalid_argument("prompt plus decode steps exceed the context capacity");
    }
    fn::Program program(model,
                        program_options_for(options, static_cast<std::int32_t>(context),
                                            fn::LogitColumns::Last, calib_counts),
                        device);
    print_plan(program);
    fn::Forward& forward = program.forward();
    const fn::Lane lane  = open_greedy(program, context);
    std::int32_t token =
        prefill_prompt(program, lane, stream_tokens.first(static_cast<std::size_t>(length)));

    dump_cache_state(program, options.out, device);

    // Eager single-token prefill steps: the decode round's routed-expert and cache transitions at
    // T = 1, with the routes observable after each layer's moe_route.
    fnt::NpyWriter routes(
        options.out / "routes.npy", "<i4",
        std::array<std::int64_t, 3>{options.decode_tokens, fn::kLayers, fn::kMoeTopK});
    std::vector<std::int32_t> step_routes(static_cast<std::size_t>(fn::kLayers) * fn::kMoeTopK);
    fn::ForwardObserver observer;
    observer.after_route = [&](std::int32_t layer, const ninfer::Tensor& ids) {
        const std::vector<std::int32_t> routed = download<std::int32_t>(ids, device.stream);
        std::ranges::copy(routed,
                          step_routes.begin() + static_cast<std::ptrdiff_t>(layer) * fn::kMoeTopK);
    };
    std::ofstream report(options.out / "trace.json");
    const fn::ExpertSlotPlan& plan = program.experts().plan();
    report << "{\"prompt_tokens\": " << length << ", \"nvfp4_slots\": " << plan.slots[0]
           << ", \"f3_slots\": " << plan.slots[1] << ", \"bucket_steps\": " << options.bucket
           << ", \"buckets\": [\n";
    forward.clear_expert_cache_counts();
    for (std::int32_t step = 0; step < options.decode_tokens; ++step) {
        if (options.teacher) {
            token =
                stream_tokens[static_cast<std::size_t>(length) + static_cast<std::size_t>(step)];
        }
        forward.prefill(lane, std::span<const std::int32_t>(&token, 1), fn::LogitsSink{},
                        &observer);
        token = forward.sample_last(ninfer::ops::SamplingConfig{}, program.committed(lane) - 1)
                    .tokens[0];
        routes.write(std::as_bytes(std::span<const std::int32_t>(step_routes)));
        const bool last = step + 1 == options.decode_tokens;
        if ((step + 1) % options.bucket != 0 && !last) { continue; }
        const fn::ExpertCacheCounts counts = forward.expert_cache_counts();
        forward.clear_expert_cache_counts();
        const std::int64_t lookups = counts.lookups[0] + counts.lookups[1];
        const std::int64_t misses  = counts.misses[0] + counts.misses[1];
        report << "  {\"end_step\": " << step + 1 << ", \"lookups\": [" << counts.lookups[0] << ", "
               << counts.lookups[1] << "], \"misses\": [" << counts.misses[0] << ", "
               << counts.misses[1] << "]}" << (last ? "\n" : ",\n");
        std::cerr << "steps " << step + 1 << ": hit rate "
                  << 1.0 - static_cast<double>(misses) / static_cast<double>(lookups) << '\n';
    }
    report << "]}\n";
    if (!report) { throw std::runtime_error("cannot write trace.json"); }
    return 0;
}
#endif

// FNV-1a over a BF16 column: equality of logits across runs without keeping them.
std::uint64_t fingerprint(std::span<const std::uint16_t> values) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const std::uint16_t value : values) { hash = (hash ^ value) * 1099511628211ULL; }
    return hash;
}

// Per-step comparisons of batched against solo logits, summarized.
struct LaneComparison {
    // Rows per round: kls holds round r's rows at [r rows, (r + 1) rows).
    std::int32_t rows = 1;
    std::vector<double> kls;
    std::int64_t top1_agree = 0;

    void add(const Comparison& c) {
        kls.push_back(c.kl);
        top1_agree += c.top1_agree ? 1 : 0;
    }

    void report(std::ostream& log, std::ostream& json) const {
        std::vector<double> sorted = kls;
        std::ranges::sort(sorted);
        double mean = 0.0;
        for (const double kl : sorted) { mean += kl; }
        mean /= static_cast<double>(sorted.size());
        const auto quantile = [&](double q) {
            return sorted[static_cast<std::size_t>(q * static_cast<double>(sorted.size() - 1))];
        };
        // Mean KL per bucket of kBucketRounds rounds: drift over the decode.
        constexpr std::size_t kBucketRounds = 64;
        const std::size_t bucket            = kBucketRounds * static_cast<std::size_t>(rows);
        std::vector<double> buckets;
        for (std::size_t first = 0; first < kls.size(); first += bucket) {
            const std::size_t last = std::min(kls.size(), first + bucket);
            double sum             = 0.0;
            for (std::size_t k = first; k < last; ++k) { sum += kls[k]; }
            buckets.push_back(sum / static_cast<double>(last - first));
        }
        log << sorted.size() << " steps: KL mean " << mean << ", p50 " << quantile(0.5) << ", p99 "
            << quantile(0.99) << ", max " << sorted.back() << "; top-1 " << top1_agree << " / "
            << sorted.size() << "; mean per 64 rounds";
        json << "{\"steps\": " << sorted.size() << ", \"kl_mean\": " << mean
             << ", \"kl_p50\": " << quantile(0.5) << ", \"kl_p99\": " << quantile(0.99)
             << ", \"kl_max\": " << sorted.back() << ", \"top1_agree\": " << top1_agree
             << ", \"kl_mean_per_64_rounds\": [";
        for (std::size_t b = 0; b < buckets.size(); ++b) {
            log << ' ' << buckets[b];
            json << (b == 0 ? "" : ", ") << buckets[b];
        }
        log << '\n';
        json << "]}";
    }
};

// Word-wise FNV-1a over a byte range (a trailing partial word zero-padded), seeded with its length.
// Every step is a bijection of the running hash, so ranges that differ in a single word always
// digest differently; any other collision has probability about 2^-64.
std::uint64_t image_digest(std::span<const std::byte> bytes) {
    constexpr std::uint64_t kPrime = 0x100000001b3ULL;
    std::uint64_t hash             = 0xcbf29ce484222325ULL ^ bytes.size();
    std::size_t at                 = 0;
    for (; at + sizeof(std::uint64_t) <= bytes.size(); at += sizeof(std::uint64_t)) {
        std::uint64_t word = 0;
        std::memcpy(&word, bytes.data() + at, sizeof(word));
        hash = (hash ^ word) * kPrime;
    }
    std::uint64_t tail = 0;
    std::memcpy(&tail, bytes.data() + at, bytes.size() - at);
    return (hash ^ tail) * kPrime;
}

#ifdef NINFER_QWEN4_EXPERT_HELPER
// Digests of one lane's continuation image (State::continuation_tail_logits): the state before
// the tail logits (GDN convolution and recurrent slots, PLE history), the tail logits (the head's
// output), and the state after them (DFlash2 context, pending features and metadata).
struct ImageDigest {
    std::uint64_t state   = 0;
    std::uint64_t logits  = 0;
    std::uint64_t drafter = 0;
};

// One verification's results: logits, features and routes read before its commit, and one image
// digest per row after it.
struct PipelineObservation {
    std::vector<std::uint16_t> logits;   // BF16 [vocabulary rows, T]; empty for a speculative round
    std::vector<std::uint16_t> features; // BF16 [features, T], DFlash2 target features
    std::vector<std::int32_t> routes;    // I32 [layers][top-k, T], each layer's routed experts
    std::vector<ImageDigest> images;
};

// The columns c in [0, count) whose per_column elements differ between column first + c of `a`
// and column c of `b`.
template <class T>
std::int64_t differing_columns(std::span<const T> a, std::size_t first, std::span<const T> b,
                               std::size_t count, std::size_t per_column) {
    std::int64_t differing = 0;
    for (std::size_t c = 0; c < count; ++c) {
        differing += std::ranges::equal(a.subspan((first + c) * per_column, per_column),
                                        b.subspan(c * per_column, per_column))
                         ? 0
                         : 1;
    }
    return differing;
}

// The exact per-row comparison of `part` (rows [first_row, first_row + rows) of `whole`, verified
// alone or through another path) with `whole`, for chains of `width` columns.
struct ExactComparison {
    std::int64_t feature_columns = 0;  // columns whose DFlash2 features differ
    std::int64_t route_columns   = 0;  // (layer, column) pairs whose routed experts differ
    std::int64_t lane_states     = 0;  // lanes whose GDN and PLE state differs
    std::int64_t drafter_states  = 0;  // lanes whose DFlash2 context, pending features or metadata
                                       // differs (compared only when `drafter` is set)
    std::int64_t tail_logits_same = 0; // lanes with identical tail logits (informational)

    ExactComparison(const PipelineObservation& whole, const PipelineObservation& part,
                    std::size_t first_row, std::size_t rows, std::size_t width, bool drafter) {
        const std::size_t columns       = rows * width;
        const std::size_t first         = first_row * width;
        const std::size_t whole_columns = whole.routes.size() / fn::kLayers / fn::kMoeTopK;
        const std::size_t per_feature   = whole.features.size() / whole_columns;
        feature_columns =
            differing_columns(std::span<const std::uint16_t>(whole.features), first,
                              std::span<const std::uint16_t>(part.features), columns, per_feature);
        for (std::int32_t layer = 0; layer < fn::kLayers; ++layer) {
            const auto l = static_cast<std::size_t>(layer);
            route_columns += differing_columns(
                std::span<const std::int32_t>(whole.routes)
                    .subspan(l * whole_columns * fn::kMoeTopK, whole_columns * fn::kMoeTopK),
                first,
                std::span<const std::int32_t>(part.routes)
                    .subspan(l * columns * fn::kMoeTopK, columns * fn::kMoeTopK),
                columns, fn::kMoeTopK);
        }
        for (std::size_t row = 0; row < rows; ++row) {
            const ImageDigest& w = whole.images[first_row + row];
            const ImageDigest& p = part.images[row];
            lane_states += w.state == p.state ? 0 : 1;
            drafter_states += !drafter || w.drafter == p.drafter ? 0 : 1;
            tail_logits_same += w.logits == p.logits ? 1 : 0;
        }
    }

    [[nodiscard]] std::int64_t mismatches() const {
        return feature_columns + route_columns + lane_states + drafter_states;
    }

    void report(std::ostream& log, std::ostream& json) const {
        log << feature_columns << " feature columns, " << route_columns
            << " layer-columns of routes, " << lane_states << " lane states and " << drafter_states
            << " drafter states differ; tail logits identical in " << tail_logits_same << " lanes";
        json << "{\"feature_columns_differing\": " << feature_columns
             << ", \"route_layer_columns_differing\": " << route_columns
             << ", \"lane_states_differing\": " << lane_states
             << ", \"drafter_states_differing\": " << drafter_states
             << ", \"tail_logits_identical_lanes\": " << tail_logits_same << "}";
    }
};
#endif

// pipeline-check: the exactness gate of lane-split pipelining of helper verification rounds
// (helper_round_split.h). Every Op of a pipelined half before the head runs on that half's
// columns exactly as in a round of the half alone; only the final hyper-connection read and the
// head run once over all T columns, and their arithmetic may depend on T. For every batch size B
// of --lanes and chain width W in [2, --draft-tokens + 1], lanes 0 .. B-1 prefill their prompts
// (lane i: tokens [i P, (i + 1) P - W) of the stream, P the first --prompt-lengths value), and
// every run below starts from that state, restored from exact continuation images:
// - Where the policy pipelines (B, W), the eager pipelined verification of the next W stream
//   tokens, committed in full, is compared exactly with each half verified and committed alone,
//   unsplit: per column the DFlash2 target features and every layer's routed experts, and per
//   lane the committed continuation image except its tail logits (GDN records written at the
//   half's row offset and folded, PLE history, pending features, DFlash2 context and metadata).
//   Informational only: the logits columns and tail logits bit-identical to the half alone (head
//   outputs) and the pipelined logits against the unsplit round's (KL(unsplit || pipelined),
//   top-1).
// - At every (B, W), pipelined or not, a speculative round with K = W - 1 through the captured
//   graph pair (the production path) is compared exactly with the eager verification of the chain
//   it verified, both committed with its licensed counts: features, routes and every lane's GDN
//   and PLE state. Its DFlash2 context and pending features follow the drafter, which only the
//   speculative round runs. The unpipelined shapes are the graph-versus-eager control.
// Mirrors make a route local while its record is resident, so two runs are comparable only under
// the same mirror set. Nothing here refills (after startup only Program::service_expert_refill
// places a mirror), so the set can only shrink, through demand admission or a KV reclaim; an
// unchanged resident count across a shape's runs therefore means an unchanged set. A shape whose
// count changed is reported but its comparisons are inconclusive and excluded from the verdict.
// Writes pipeline_check.json; returns 1 when any exact comparison of a shape with a fixed mirror
// set differs or no pipelined shape kept its mirror set, and 0 otherwise.
int run_pipeline_check(const Options& options, std::span<const std::int32_t> stream_tokens) {
#ifdef NINFER_QWEN4_EXPERT_HELPER
    if (options.expert_helper_pci.empty()) {
        throw std::invalid_argument("pipeline-check needs --expert-helper-pci");
    }
    if (options.speculative.backend == ninfer::SpeculativeBackend::None ||
        options.speculative.draft_tokens < 1) {
        throw std::invalid_argument(
            "pipeline-check needs --spec dflash and --draft-tokens K >= 1: only verification "
            "rounds are pipelined");
    }
    const std::int32_t prompt_tokens = options.prompt_lengths.front();
    const std::int32_t lanes_max     = std::ranges::max(options.lane_counts);
    const auto widest = static_cast<std::int32_t>(options.speculative.draft_tokens) + 1;
    if (std::ranges::min(options.lane_counts) < 1 || lanes_max > fn::kMaxLanes) {
        throw std::invalid_argument("--lanes: batch sizes in [1, 12]");
    }
    if (prompt_tokens <= widest) {
        throw std::invalid_argument("pipeline-check: the prompt must be longer than a chain");
    }
    if (static_cast<std::size_t>(prompt_tokens) * static_cast<std::size_t>(lanes_max) >
        stream_tokens.size()) {
        throw std::invalid_argument("pipeline-check: the token file holds too few prompts");
    }
    std::filesystem::create_directories(options.out);
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(options.artifact);
    const fn::LoadedModel model(reader, device);
    const std::int64_t reserve = std::int64_t{prompt_tokens} + 1;
    fn::Program program(model,
                        program_options_for(options, std::max(prompt_tokens + 1, options.context),
                                            fn::LogitColumns::Last, {}, lanes_max,
                                            options.kv_capacity),
                        device);
    print_plan(program);
    fn::Forward& forward = program.forward();
    fn::State& state     = program.state();
    // Images are digested from one pinned scratch buffer; the baselines restored before every run
    // are kept whole, one per lane.
    const std::size_t image_bytes    = state.continuation_bytes();
    const fn::State::ImageRange tail = state.continuation_tail_logits();
    const ninfer::PinnedHostBuffer image(image_bytes);
    std::vector<ninfer::PinnedHostBuffer> baselines;
    baselines.reserve(static_cast<std::size_t>(lanes_max));
    for (std::int32_t i = 0; i < lanes_max; ++i) { baselines.emplace_back(image_bytes); }
    const auto digest = [&](fn::Lane lane) {
        state.pack_continuation(lane, image.data(), device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        const std::span<const std::byte> bytes(static_cast<const std::byte*>(image.data()),
                                               image_bytes);
        return ImageDigest{.state   = image_digest(bytes.first(tail.offset)),
                           .logits  = image_digest(bytes.subspan(tail.offset, tail.bytes)),
                           .drafter = image_digest(bytes.subspan(tail.offset + tail.bytes))};
    };
    // Features and routes of the latest unresolved verify frame.
    const auto read_frame = [&] {
        PipelineObservation observation;
        observation.features = download_bf16(forward.dflash_features(), device.stream);
        for (std::int32_t layer = 0; layer < fn::kLayers; ++layer) {
            const std::vector<std::int32_t> routes =
                download<std::int32_t>(forward.verify_routes(layer), device.stream);
            observation.routes.insert(observation.routes.end(), routes.begin(), routes.end());
        }
        return observation;
    };
    constexpr auto kVocab = static_cast<std::size_t>(fn::kVocabRows);
    std::ofstream report(options.out / "pipeline_check.json");
    report << std::setprecision(6) << "{\"prompt_tokens\": " << prompt_tokens
           << ", \"shapes\": [\n";
    bool first_shape                  = true;
    std::int64_t conclusive_pipelined = 0;
    std::int64_t inconclusive_shapes  = 0;
    std::int64_t mismatches           = 0;
    for (const std::int32_t rows : options.lane_counts) {
        for (std::int32_t width = 2; width <= widest; ++width) {
            const bool pipelined = forward.round_split(rows, width) == fn::HelperRoundSplit::Halves;
            const std::int32_t prefix = prompt_tokens - width;
            const auto columns        = static_cast<std::size_t>(width);
            const auto row_count      = static_cast<std::size_t>(rows);
            std::vector<fn::Lane> lanes;
            std::vector<std::vector<std::int32_t>> prefixes;
            std::vector<std::int32_t> chain;
            for (std::int32_t i = 0; i < rows; ++i) {
                const auto prompt = stream_tokens.subspan(
                    static_cast<std::size_t>(i) * static_cast<std::size_t>(prompt_tokens),
                    static_cast<std::size_t>(prompt_tokens));
                lanes.push_back(open_greedy(program, reserve));
                prefixes.emplace_back(prompt.begin(), prompt.begin() + prefix);
                static_cast<void>(prefill_prompt(program, lanes.back(), prefixes.back()));
                chain.insert(chain.end(), prompt.begin() + prefix, prompt.end());
                state.pack_continuation(lanes.back(), baselines[static_cast<std::size_t>(i)].data(),
                                        device.stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            // After the prefills, whose KV reclaims may evict mirrors.
            const std::int32_t mirrors_before = program.experts().resident_mirrors(device.stream);
            std::int64_t shape_mismatches     = 0;

            const auto restore = [&] {
                for (std::size_t i = 0; i < row_count; ++i) {
                    program.reuse_lane(lanes[i], reserve, prefixes[i], fn::LaneSampling{},
                                       baselines[i].data());
                }
            };
            const std::vector<std::int32_t> full(row_count, width);
            // Restores the prefixes, verifies `tokens` on `subset` eagerly under `schedule` and
            // commits `counts`.
            const auto verify_eager =
                [&](std::span<const fn::Lane> subset, std::span<const std::int32_t> tokens,
                    fn::RoundSchedule schedule, std::span<const std::int32_t> counts) {
                    restore();
                    const ninfer::Tensor logits = forward.verify(
                        subset, tokens, width,
                        std::span<const std::int32_t>(full).first(subset.size()), schedule);
                    PipelineObservation observation = read_frame();
                    observation.logits              = download_bf16(logits, device.stream);
                    forward.commit_verify(counts);
                    for (const fn::Lane lane : subset) {
                        observation.images.push_back(digest(lane));
                    }
                    return observation;
                };
            std::cerr << "B=" << rows << " W=" << width << " (T=" << row_count * columns << ", "
                      << (pipelined ? "pipelined" : "unsplit") << "): ";
            report << (first_shape ? "" : ",\n") << "  {\"lanes\": " << rows
                   << ", \"width\": " << width << ", \"columns\": " << row_count * columns
                   << ", \"pipelined\": " << (pipelined ? "true" : "false");
            first_shape = false;
            if (pipelined) {
                const PipelineObservation split =
                    verify_eager(lanes, chain, fn::RoundSchedule::Policy, full);
                restore();
                const std::vector<std::uint16_t> unsplit = download_bf16(
                    forward.verify(lanes, chain, width, full, fn::RoundSchedule::Whole),
                    device.stream);
                LaneComparison versus_unsplit{.rows = rows * width};
                for (std::size_t c = 0; c < row_count * columns; ++c) {
                    versus_unsplit.add(compare(
                        std::span<const std::uint16_t>(unsplit).subspan(c * kVocab, kVocab),
                        std::span<const std::uint16_t>(split.logits).subspan(c * kVocab, kVocab)));
                }
                const auto first_rows = static_cast<std::size_t>(fn::helper_first_half_rows(rows));
                report << ", \"halves\": [";
                for (const auto& [begin, count] : {std::pair{std::size_t{0}, first_rows},
                                                   std::pair{first_rows, row_count - first_rows}}) {
                    const PipelineObservation alone = verify_eager(
                        std::span<const fn::Lane>(lanes).subspan(begin, count),
                        std::span<const std::int32_t>(chain).subspan(begin * columns,
                                                                     count * columns),
                        fn::RoundSchedule::Whole, std::span<const std::int32_t>(full).first(count));
                    const ExactComparison exact(split, alone, begin, count, columns, true);
                    shape_mismatches += exact.mismatches();
                    const std::int64_t logits_differing = differing_columns(
                        std::span<const std::uint16_t>(split.logits), begin * columns,
                        std::span<const std::uint16_t>(alone.logits), count * columns, kVocab);
                    std::cerr << "rows [" << begin << ", " << begin + count << ") vs alone: ";
                    exact.report(std::cerr, report << (begin == 0 ? "" : ", "));
                    std::cerr << "; logits columns identical "
                              << static_cast<std::int64_t>(count * columns) - logits_differing
                              << " / " << count * columns << "\n  ";
                }
                report << "], \"pipelined_vs_unsplit\": ";
                std::cerr << "pipelined vs unsplit logits: ";
                versus_unsplit.report(std::cerr, report);
                std::cerr << "  ";
            }
            // The speculative round through the captured graph pair, then the eager verification
            // of the chain it verified, both committed with its licensed counts.
            restore();
            std::vector<std::int32_t> anchors;
            anchors.reserve(row_count);
            for (std::size_t row = 0; row < row_count; ++row) {
                anchors.push_back(chain[row * columns]);
            }
            const std::vector<ninfer::ops::SamplingConfig> configs = greedy_configs(row_count);
            const std::vector<std::int32_t> extents(row_count, width - 1);
            const std::vector<const ninfer::targets::qwen3_6::OutputSession*> outputs(row_count,
                                                                                      nullptr);
            const fn::SpeculativeRows round = forward.speculate(
                lanes, anchors, configs, width - 1, extents, fn::RoundLogprobs::Skip, outputs);
            const std::vector<std::int32_t> counts(round.counts.begin(), round.counts.end());
            const std::span<const std::int32_t> verified = forward.verify_tokens();
            const std::vector<std::int32_t> spec_chain(verified.begin(), verified.end());
            PipelineObservation speculative = read_frame();
            forward.resolve_speculative(counts);
            for (const fn::Lane lane : lanes) { speculative.images.push_back(digest(lane)); }
            const PipelineObservation eager =
                verify_eager(lanes, spec_chain, fn::RoundSchedule::Policy, counts);
            const ExactComparison exact(eager, speculative, 0, row_count, columns, false);
            shape_mismatches += exact.mismatches();
            std::int64_t committed = 0;
            for (const std::int32_t count : counts) { committed += count; }
            std::cerr << "speculative graphs vs eager (" << committed << " committed tokens): ";
            exact.report(std::cerr, report << ", \"speculative_vs_eager\": ");
            const std::int32_t mirrors_after = program.experts().resident_mirrors(device.stream);
            const bool mirrors_fixed         = mirrors_after == mirrors_before;
            if (mirrors_fixed) {
                mismatches += shape_mismatches;
                conclusive_pipelined += pipelined ? 1 : 0;
            } else {
                ++inconclusive_shapes;
            }
            std::cerr << "\n  resident mirrors " << mirrors_before << " -> " << mirrors_after
                      << (mirrors_fixed ? "" : " (mirror set changed: inconclusive)") << '\n';
            report << ", \"resident_mirrors\": [" << mirrors_before << ", " << mirrors_after
                   << "], \"conclusive\": " << (mirrors_fixed ? "true" : "false") << "}";
            for (const fn::Lane lane : lanes) { program.close_lane(lane); }
        }
    }
    const bool pass = mismatches == 0 && conclusive_pipelined > 0;
    report << "\n], \"conclusive_pipelined_shapes\": " << conclusive_pipelined
           << ", \"inconclusive_shapes\": " << inconclusive_shapes
           << ", \"exact_mismatches\": " << mismatches
           << ", \"pass\": " << (pass ? "true" : "false") << "}\n";
    if (!report) { throw std::runtime_error("cannot write pipeline_check.json"); }
    std::cerr << "pipeline-check: " << (pass ? "PASS" : "FAIL") << " (" << conclusive_pipelined
              << " conclusive pipelined shapes, " << inconclusive_shapes << " inconclusive shapes, "
              << mismatches << " exact mismatches)\n";
    return pass ? 0 : 1;
#else
    static_cast<void>(options);
    static_cast<void>(stream_tokens);
    throw std::invalid_argument(
        "pipeline-check requires a helper leaf built with NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
#endif
}

// lanes-check: per-lane correctness of lane-batched decode. Lane i's prompt is tokens [i P,
// (i + 1) P) of the token stream (P = the first --prompt-lengths value). Each lane is first run
// solo (B = 1, graph): its prefill, then --decode greedy rounds, keeping every round's input token
// and logits. Every batch size B of --lanes then reruns lanes 0 .. B-1 together, teacher-forced
// on the solo inputs, through the graphs and eagerly; each round's column of lane i is compared
// with lane i's solo logits (KL(solo || batched), top-1), and the eager logits with the graph's
// bit for bit. With --interleave N, the B = 2 graph run is repeated while a third lane prefills N
// tokens of --interleave-tokens one super-chunk every eight rounds (a fourth lane's short prompt
// interrupting it once), and must reproduce the B = 2 logits bit for bit; the interleaved lane's
// first token and logits must equal those of an uninterrupted prefill of the same prompt.
//
// The solo logits are kept on the host: --decode rounds x 248320 x 2 bytes per lane (1.5 GB at 256
// rounds and 12 lanes).
int run_lanes_check(const Options& options, std::span<const std::int32_t> stream_tokens) {
    // The interrupting prompt of the interleave check.
    constexpr std::int32_t kShortPromptTokens = 1024;
    const std::int32_t prompt_tokens          = options.prompt_lengths.front();
    const std::int32_t rounds                 = options.decode_tokens;
    const std::int32_t lanes_max              = std::ranges::max(options.lane_counts);
    if (std::ranges::min(options.lane_counts) < 1 || lanes_max > fn::kMaxLanes) {
        throw std::invalid_argument("--lanes: batch sizes in [1, 12]");
    }
    if (options.interleave_tokens > 0 &&
        std::ranges::find(options.lane_counts, 2) == options.lane_counts.end()) {
        throw std::invalid_argument("--interleave compares with the B=2 run: --lanes must hold 2");
    }
    const std::int32_t solo_lanes = lanes_max;
    if (static_cast<std::size_t>(prompt_tokens) * static_cast<std::size_t>(solo_lanes) >
        stream_tokens.size()) {
        throw std::invalid_argument("lanes-check: the token file holds too few prompts");
    }
    std::vector<std::int32_t> interleave;
    if (options.interleave_tokens > 0) {
        interleave = read_tokens(options.interleave_file, 1).tokens;
        if (interleave.size() <
            static_cast<std::size_t>(options.interleave_tokens) + kShortPromptTokens) {
            throw std::invalid_argument("--interleave-tokens holds too few tokens");
        }
        interleave.resize(static_cast<std::size_t>(options.interleave_tokens) + kShortPromptTokens);
    }
    const std::int64_t reserve = std::int64_t{prompt_tokens} + rounds + 1;
    const std::int64_t context = std::max<std::int64_t>(
        {reserve, options.interleave_tokens + 1, kShortPromptTokens + 1, options.context});
    std::filesystem::create_directories(options.out);
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(options.artifact);
    const fn::LoadedModel model(reader, device);
    const std::vector<std::uint64_t> calib_counts = options.calib_counts.empty()
                                                        ? std::vector<std::uint64_t>{}
                                                        : read_counts(options.calib_counts);
    const std::int32_t program_lanes = std::max(lanes_max, options.interleave_tokens > 0 ? 4 : 1);
    fn::Program program(model,
                        program_options_for(options, static_cast<std::int32_t>(context),
                                            fn::LogitColumns::Last, calib_counts, program_lanes),
                        device);
    print_plan(program);
    fn::Forward& forward  = program.forward();
    constexpr auto kVocab = static_cast<std::size_t>(fn::kVocabRows);
    const auto prompt     = [&](std::int32_t lane) {
        return stream_tokens.subspan(static_cast<std::size_t>(lane) * prompt_tokens,
                                     static_cast<std::size_t>(prompt_tokens));
    };

    // Solo references.
    std::vector<std::int32_t> first_tokens(static_cast<std::size_t>(solo_lanes));
    std::vector<std::vector<std::int32_t>> inputs(static_cast<std::size_t>(solo_lanes));
    std::vector<std::vector<std::uint16_t>> solo(static_cast<std::size_t>(solo_lanes));
    for (std::int32_t i = 0; i < solo_lanes; ++i) {
        const fn::Lane lane                       = open_greedy(program, reserve);
        std::int32_t token                        = prefill_prompt(program, lane, prompt(i));
        first_tokens[static_cast<std::size_t>(i)] = token;
        std::vector<std::uint16_t>& logits        = solo[static_cast<std::size_t>(i)];
        logits.reserve(static_cast<std::size_t>(rounds) * kVocab);
        for (std::int32_t r = 0; r < rounds; ++r) {
            inputs[static_cast<std::size_t>(i)].push_back(token);
            std::int32_t next = 0;
            program.decode(std::span<const fn::Lane>(&lane, 1),
                           std::span<const std::int32_t>(&token, 1),
                           std::span<std::int32_t>(&next, 1));
            const std::vector<std::uint16_t> host = download_bf16(forward.logits(1), device.stream);
            logits.insert(logits.end(), host.begin(), host.end());
            token = next;
        }
        program.close_lane(lane);
        std::cerr << "solo lane " << i << " done\n";
    }

    // Runs lanes 0 .. rows-1 teacher-forced on the solo inputs; per round and row, the logits'
    // fingerprint and, when `comparison` is given, the comparison with solo. `between` runs after
    // every round.
    const auto batched = [&](std::int32_t rows, fn::DecodeExecution execution,
                             LaneComparison* comparison, std::int32_t& first_agree,
                             const std::function<void(std::int32_t)>& between) {
        std::vector<fn::Lane> lanes;
        first_agree = 0;
        for (std::int32_t i = 0; i < rows; ++i) {
            lanes.push_back(open_greedy(program, reserve));
            first_agree += prefill_prompt(program, lanes.back(), prompt(i)) ==
                                   first_tokens[static_cast<std::size_t>(i)]
                               ? 1
                               : 0;
        }
        const std::vector<ninfer::ops::SamplingConfig> configs =
            greedy_configs(static_cast<std::size_t>(rows));
        std::vector<std::uint64_t> fingerprints;
        std::vector<std::int32_t> tokens(static_cast<std::size_t>(rows));
        std::vector<std::int32_t> next(static_cast<std::size_t>(rows));
        for (std::int32_t r = 0; r < rounds; ++r) {
            for (std::int32_t i = 0; i < rows; ++i) {
                tokens[static_cast<std::size_t>(i)] =
                    inputs[static_cast<std::size_t>(i)][static_cast<std::size_t>(r)];
            }
            if (execution == fn::DecodeExecution::Graph) {
                program.decode(lanes, tokens, next);
            } else {
                static_cast<void>(
                    forward.decode(lanes, tokens, configs, fn::RoundLogprobs::Skip, execution));
            }
            const std::vector<std::uint16_t> host =
                download_bf16(forward.logits(rows), device.stream);
            for (std::int32_t i = 0; i < rows; ++i) {
                const std::span<const std::uint16_t> column(
                    host.data() + static_cast<std::size_t>(i) * kVocab, kVocab);
                fingerprints.push_back(fingerprint(column));
                if (comparison == nullptr) { continue; }
                const std::span<const std::uint16_t> reference(
                    solo[static_cast<std::size_t>(i)].data() + static_cast<std::size_t>(r) * kVocab,
                    kVocab);
                comparison->add(compare(reference, column));
            }
            if (between) { between(r); }
        }
        for (const fn::Lane lane : lanes) { program.close_lane(lane); }
        return fingerprints;
    };

    std::ofstream report(options.out / "lanes_check.json");
    report << std::setprecision(6) << "{\"prompt_tokens\": " << prompt_tokens
           << ", \"rounds\": " << rounds << ", \"batches\": [\n";
    std::vector<std::uint64_t> two_lane_graph;
    for (std::size_t index = 0; index < options.lane_counts.size(); ++index) {
        const std::int32_t rows = options.lane_counts[index];
        LaneComparison graph_cmp{.rows = rows};
        std::int32_t graph_first = 0;
        std::int32_t eager_first = 0;
        const std::vector<std::uint64_t> graph =
            batched(rows, fn::DecodeExecution::Graph, &graph_cmp, graph_first, {});
        const std::vector<std::uint64_t> eager =
            batched(rows, fn::DecodeExecution::Eager, nullptr, eager_first, {});
        if (rows == 2) { two_lane_graph = graph; }
        std::int64_t identical = 0;
        for (std::size_t k = 0; k < graph.size(); ++k) {
            identical += graph[k] == eager[k] ? 1 : 0;
        }
        std::cerr << "B=" << rows << " graph vs solo: first tokens " << graph_first << " / " << rows
                  << ", ";
        report << "  {\"lanes\": " << rows << ", \"first_tokens_agree\": " << graph_first
               << ", \"graph_vs_solo\": ";
        graph_cmp.report(std::cerr, report);
        std::cerr << "B=" << rows << " graph vs eager: " << identical << " / " << graph.size()
                  << " columns bit-identical\n";
        report << ", \"graph_eager_identical_columns\": " << identical
               << ", \"columns\": " << graph.size() << "}"
               << (index + 1 < options.lane_counts.size() ? ",\n" : "\n");
    }
    report << "]";

    // The noise floor of an equally valid route: lanes 0 and 1 teacher-forced through single-token
    // prefill steps (the prefill GDN path: one projection, then the in-place convolution and
    // recurrence) against their solo decode rounds (the snapshot path).
    {
        LaneComparison route{.rows = 1};
        for (std::int32_t i = 0; i < std::min(2, solo_lanes); ++i) {
            const fn::Lane lane = open_greedy(program, reserve);
            static_cast<void>(prefill_prompt(program, lane, prompt(i)));
            for (std::int32_t r = 0; r < rounds; ++r) {
                const std::int32_t input =
                    inputs[static_cast<std::size_t>(i)][static_cast<std::size_t>(r)];
                forward.prefill(lane, std::span<const std::int32_t>(&input, 1), fn::LogitsSink{});
                const std::vector<std::uint16_t> host =
                    download_bf16(forward.logits(1), device.stream);
                route.add(compare(
                    std::span<const std::uint16_t>(solo[static_cast<std::size_t>(i)].data() +
                                                       static_cast<std::size_t>(r) * kVocab,
                                                   kVocab),
                    host));
            }
            program.close_lane(lane);
        }
        std::cerr << "single-token prefill route vs solo decode: ";
        report << ", \"prefill_route_vs_solo\": ";
        route.report(std::cerr, report);
    }

    if (options.interleave_tokens > 0) {
        const std::span<const std::int32_t> long_prompt =
            std::span<const std::int32_t>(interleave)
                .first(static_cast<std::size_t>(options.interleave_tokens));
        const std::span<const std::int32_t> short_prompt =
            std::span<const std::int32_t>(interleave)
                .subspan(static_cast<std::size_t>(options.interleave_tokens), kShortPromptTokens);
        // Reference: the long prompt prefilled without interruption.
        const fn::Lane reference_lane      = open_greedy(program, options.interleave_tokens + 1);
        const std::int32_t reference_token = prefill_prompt(program, reference_lane, long_prompt);
        const std::uint64_t reference_logits =
            fingerprint(download_bf16(forward.logits(1), device.stream));
        program.close_lane(reference_lane);

        std::optional<fn::Lane> long_lane;
        std::span<const std::int32_t> remaining = long_prompt;
        std::int32_t steps                      = 0;
        std::int32_t interleaved_token          = -1;
        std::uint64_t interleaved_logits        = 0;
        const auto between                      = [&](std::int32_t round) {
            if (round % 8 != 7 || remaining.empty()) { return; }
            if (!long_lane) { long_lane = open_greedy(program, options.interleave_tokens + 1); }
            const fn::PrefillStep step = program.prefill_step(*long_lane, remaining);
            remaining                  = remaining.subspan(static_cast<std::size_t>(step.consumed));
            if (step.complete) {
                interleaved_token  = step.next_token;
                interleaved_logits = fingerprint(download_bf16(forward.logits(1), device.stream));
            }
            if (++steps == 1) {
                // A short prompt interrupts the long one between its super-chunks.
                const fn::Lane short_lane = open_greedy(program, kShortPromptTokens + 1);
                static_cast<void>(prefill_prompt(program, short_lane, short_prompt));
                program.close_lane(short_lane);
            }
        };
        std::int32_t first_agree = 0;
        const std::vector<std::uint64_t> fingerprints =
            batched(2, fn::DecodeExecution::Graph, nullptr, first_agree, between);
        if (long_lane) { program.close_lane(*long_lane); }
        std::int64_t identical = 0;
        for (std::size_t k = 0; k < fingerprints.size() && k < two_lane_graph.size(); ++k) {
            identical += fingerprints[k] == two_lane_graph[k] ? 1 : 0;
        }
        const bool prompt_done = remaining.empty();
        std::cerr << "interleaved prefill (" << steps << " super-chunks, complete " << prompt_done
                  << "): B=2 columns bit-identical " << identical << " / " << fingerprints.size()
                  << "; interleaved lane first token "
                  << (interleaved_token == reference_token ? "agrees" : "differs") << ", logits "
                  << (interleaved_logits == reference_logits ? "identical" : "differ") << '\n';
        report << ", \"interleave\": {\"prompt_tokens\": " << options.interleave_tokens
               << ", \"super_chunks\": " << steps << ", \"complete\": " << prompt_done
               << ", \"identical_columns\": " << identical
               << ", \"columns\": " << fingerprints.size()
               << ", \"first_token_agrees\": " << (interleaved_token == reference_token)
               << ", \"logits_identical\": " << (interleaved_logits == reference_logits) << "}";
    }
    report << "}\n";
    if (!report) { throw std::runtime_error("cannot write lanes_check.json"); }
    return 0;
}

#include "lanes_bench.h"
#include "dflash_acceptance.h"

#ifndef NINFER_QWEN4_RESIDENT_EXPERTS
// lanes-trace: the expert-cache trace of lane-batched decode, for policy replay. Per concurrency C
// of --lanes (each with its own Program and shared QSA pool), C lanes prefilled with prompts
// i + --prompt-offset, then --decode greedy rounds run through eager plain decode or captured
// fixed-K native verification, writing into <out>/c<C>/:
//   owner_p<c>.npy, referenced_p<c>.npy, clock_hands.npy, codecs.npy  post-prefill cache state
//   routes.npy   int32 [rounds,layers,C,W,top-k]: routed expert ids per layer, lane and column
//   frequency.npy, frequency_lookups.npy  exact post-prefill admission-filter state
//   trace.json   slot counts and, per bucket of --bucket rounds, the device counters' lookups and
//                misses per codec
//   final/       the same cache and frequency state after the last round
int run_lanes_trace(const Options& options, std::span<const std::int32_t> stream_tokens) {
    const std::int32_t prompt_tokens = options.prompt_lengths.front();
    const std::int32_t rounds        = options.decode_tokens;
    const bool speculative = options.speculative.backend != ninfer::SpeculativeBackend::None;
    if (options.speculative.adaptive_draft) {
        throw std::invalid_argument("lanes-trace requires a fixed verification width");
    }
    const auto width =
        speculative ? static_cast<std::int32_t>(options.speculative.draft_tokens) + 1 : 1;
    const std::int64_t reserve = std::int64_t{prompt_tokens} + std::int64_t{rounds} * width + 1;
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(options.artifact);
    const fn::LoadedModel model(reader, device);
    const std::vector<std::uint64_t> calib_counts = options.calib_counts.empty()
                                                        ? std::vector<std::uint64_t>{}
                                                        : read_counts(options.calib_counts);
    for (const std::int32_t lanes : options.lane_counts) {
        if (lanes < 1 || lanes > fn::kMaxLanes ||
            static_cast<std::size_t>(lanes + options.prompt_offset) *
                    static_cast<std::size_t>(prompt_tokens) >
                stream_tokens.size()) {
            throw std::invalid_argument("lanes-trace: concurrency outside [1, 12] or too few "
                                        "prompt tokens");
        }
        const std::int64_t context =
            options.kv_capacity
                ? std::min<std::int64_t>(*options.kv_capacity / lanes, fn::kQsa.native_capacity)
                : std::max<std::int64_t>(reserve, options.context);
        if (context < reserve) {
            throw std::invalid_argument("lanes-trace: the lane context is below the prompt and "
                                        "the decode rounds");
        }
        const std::filesystem::path dir = options.out / ("c" + std::to_string(lanes));
        std::filesystem::create_directories(dir);
        fn::Program program(model,
                            program_options_for(options, static_cast<std::int32_t>(context),
                                                fn::LogitColumns::Last, calib_counts, lanes,
                                                options.kv_capacity),
                            device);
        print_plan(program);
        fn::Forward& forward = program.forward();
        std::vector<fn::Lane> open;
        std::vector<std::int32_t> tokens;
        for (std::int32_t i = 0; i < lanes; ++i) {
            open.push_back(open_greedy(program, reserve));
            tokens.push_back(prefill_prompt(
                program, open.back(),
                stream_tokens.subspan(static_cast<std::size_t>(i + options.prompt_offset) *
                                          static_cast<std::size_t>(prompt_tokens),
                                      static_cast<std::size_t>(prompt_tokens))));
        }
        dump_cache_state(program, dir, device);

        const auto per_layer =
            static_cast<std::size_t>(lanes) * static_cast<std::size_t>(width) * fn::kMoeTopK;
        fnt::NpyWriter routes(
            dir / "routes.npy", "<i4",
            std::array<std::int64_t, 5>{rounds, fn::kLayers, lanes, width, fn::kMoeTopK});
        std::vector<std::int32_t> round_routes(static_cast<std::size_t>(fn::kLayers) * per_layer);
        fn::ForwardObserver observer;
        observer.after_route = [&](std::int32_t layer, const ninfer::Tensor& ids) {
            // ids is I32 [10,C]: the k-th expert of lane i at element 10 i + k.
            const std::vector<std::int32_t> routed = download<std::int32_t>(ids, device.stream);
            std::ranges::copy(routed,
                              round_routes.begin() + static_cast<std::ptrdiff_t>(layer) *
                                                         static_cast<std::ptrdiff_t>(per_layer));
        };
        const std::vector<ninfer::ops::SamplingConfig> configs =
            greedy_configs(static_cast<std::size_t>(lanes));
        const fn::ExpertSlotPlan& plan = program.experts().plan();
        std::ofstream report(dir / "trace.json");
        report << "{\"prompt_tokens\": " << prompt_tokens << ", \"lanes\": " << lanes
               << ", \"width\": " << width
               << ", \"kv_capacity_tokens\": " << program.kv_capacity_tokens()
               << ", \"nvfp4_slots\": " << plan.slots[0] << ", \"f3_slots\": " << plan.slots[1]
               << ", \"f3_flex_slots\": " << program.experts().flex_slots()
               << ", \"f3_flex_lent_slots\": "
               << program.extents().lent_extents() * program.extents().slots_per_extent()
               << ", \"bucket_steps\": " << options.bucket << ", \"buckets\": [\n";
        forward.clear_expert_cache_counts();
        std::uint64_t published_tokens = 0;
        const std::vector<std::uint32_t> limits(static_cast<std::size_t>(lanes),
                                                static_cast<std::uint32_t>(width));
        for (std::int32_t round = 0; round < rounds; ++round) {
            if (speculative) {
                const auto packet =
                    program.decode_round(open, tokens, limits, fn::RoundLogprobs::Skip);
                for (std::int32_t layer = 0; layer < fn::kLayers; ++layer) {
                    const auto routed =
                        download<std::int32_t>(forward.verify_routes(layer), device.stream);
                    std::ranges::copy(routed, round_routes.begin() +
                                                  static_cast<std::ptrdiff_t>(layer) *
                                                      static_cast<std::ptrdiff_t>(per_layer));
                }
                for (std::size_t row = 0; row < tokens.size(); ++row) {
                    tokens[row] = packet.tokens[row * static_cast<std::size_t>(width) +
                                                static_cast<std::size_t>(packet.counts[row] - 1)];
                }
                for (const auto count : packet.counts) {
                    published_tokens += static_cast<std::uint32_t>(count);
                }
                program.resolve_round(packet.counts);
            } else {
                const fn::SampledRows rows =
                    forward.decode(open, tokens, configs, fn::RoundLogprobs::Skip,
                                   fn::DecodeExecution::Eager, &observer);
                std::ranges::copy(rows.tokens, tokens.begin());
                published_tokens += static_cast<std::uint32_t>(lanes);
            }
            routes.write(std::as_bytes(std::span<const std::int32_t>(round_routes)));
            const bool last = round + 1 == rounds;
            if ((round + 1) % options.bucket != 0 && !last) { continue; }
            const fn::ExpertCacheCounts counts = forward.expert_cache_counts();
            forward.clear_expert_cache_counts();
            report << "  {\"end_step\": " << round + 1 << ", \"lookups\": [" << counts.lookups[0]
                   << ", " << counts.lookups[1] << "], \"misses\": [" << counts.misses[0] << ", "
                   << counts.misses[1] << "]}" << (last ? "\n" : ",\n");
        }
        report << "],\"published_tokens\":" << published_tokens << "}\n";
        std::filesystem::create_directories(dir / "final");
        dump_cache_state(program, dir / "final", device);
        if (!report) { throw std::runtime_error("cannot write trace.json"); }
        std::cerr << "C=" << lanes << ": traced " << rounds << " rounds\n";
    }
    return 0;
}
#endif

// lanes-time (the usage text): fixed-work, teacher-forced speculative rounds at a fixed K for
// same-work A/B timing of builds, helper or not. Per concurrency C of --lanes, <out>/c<C>/
// timing.json holds every round's host wall time.
int run_lanes_time(const Options& options, std::span<const std::int32_t> stream_tokens) {
    const std::int32_t prompt_tokens = options.prompt_lengths.front();
    const std::int32_t rounds        = options.decode_tokens;
    const auto width = static_cast<std::int32_t>(options.speculative.draft_tokens) + 1;
    // Each round appends at most the K + 1 verified columns of a row.
    const std::int64_t reserve = std::int64_t{prompt_tokens} + std::int64_t{rounds} * width + 1;
    const bool greedy =
        options.bench_sampler.value_or(BenchSampler::Greedy) == BenchSampler::Greedy;
    const float temperature = options.bench_temperature.value_or(greedy ? 0.0F : 1.5F);
    if (greedy ? temperature != 0.0F : temperature <= 0.0F) {
        throw std::invalid_argument(
            "--temperature must be zero for greedy (the default sampler) and positive for p-less");
    }
    const auto base_seed = options.bench_seed.value_or(0);
    if (base_seed > std::numeric_limits<std::uint64_t>::max() - fn::kMaxLanes) {
        throw std::invalid_argument("--seed plus the last row exceeds the uint64 range");
    }
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(options.artifact);
    const fn::LoadedModel model(reader, device, nullptr, fn::LoadedModel::DenseLoad::Overlapped);
    for (const std::int32_t lanes : options.lane_counts) {
        // Prompts of rows 0 .. C - 1, then each row's run of `rounds` anchors.
        const std::size_t continuation = static_cast<std::size_t>(lanes + options.prompt_offset) *
                                         static_cast<std::size_t>(prompt_tokens);
        if (lanes < 1 || lanes > fn::kMaxLanes ||
            continuation + static_cast<std::size_t>(lanes) * static_cast<std::size_t>(rounds) >
                stream_tokens.size()) {
            throw std::invalid_argument("lanes-time: concurrency outside [1, 12] or too few "
                                        "prompt and anchor tokens");
        }
        const std::int64_t context =
            options.kv_capacity
                ? std::min<std::int64_t>(*options.kv_capacity / lanes, fn::kQsa.native_capacity)
                : std::max<std::int64_t>(reserve, options.context);
        if (context < reserve) {
            throw std::invalid_argument("lanes-time: the lane context is below the prompt and "
                                        "the decode rounds");
        }
        const std::filesystem::path dir = options.out / ("c" + std::to_string(lanes));
        std::filesystem::create_directories(dir);
        fn::Program program(model,
                            program_options_for(options, static_cast<std::int32_t>(context),
                                                fn::LogitColumns::Last, {}, lanes,
                                                options.kv_capacity),
                            device);
        print_plan(program);
        std::vector<fn::Lane> open;
        std::vector<std::int32_t> tokens;
        for (std::int32_t i = 0; i < lanes; ++i) {
            const std::optional<fn::Lane> lane = program.open_lane(
                reserve, fn::LaneSampling{.temperature = temperature,
                                          .p_less      = !greedy,
                                          .seed = base_seed + static_cast<std::uint64_t>(i)});
            if (!lane.has_value()) {
                throw std::runtime_error("lanes-time: no lane or pages for the prompt and rounds");
            }
            open.push_back(*lane);
            tokens.push_back(prefill_prompt(
                program, open.back(),
                stream_tokens.subspan(static_cast<std::size_t>(i + options.prompt_offset) *
                                          static_cast<std::size_t>(prompt_tokens),
                                      static_cast<std::size_t>(prompt_tokens))));
        }
        const std::vector<std::uint32_t> limits(static_cast<std::size_t>(lanes),
                                                static_cast<std::uint32_t>(width));
        const std::vector<std::int32_t> one_per_row(static_cast<std::size_t>(lanes), 1);
        std::vector<double> round_ms;
        round_ms.reserve(static_cast<std::size_t>(rounds));
        // Every round's per-card timing, and the per-class sums of the rounds after the warm-up.
        std::vector<fn::RoundSides> round_sides;
        round_sides.reserve(static_cast<std::size_t>(rounds));
        fn::RoundTimingLedger steady;
        // N-gram row sources of the decode rounds (prefill excluded).
        const fn::NgramTable& table           = program.ngram_table();
        const std::uint64_t accesses_before   = table.store().row_accesses();
        const std::uint64_t resident_before   = table.store().resident_row_accesses();
        const std::uint64_t cached_before     = table.store().cached_row_accesses();
        const std::uint64_t pages_read_before = table.store().pages_read();
        std::vector<std::int32_t> published(static_cast<std::size_t>(lanes));
        // --count-digest: every round's licensed packet [width,lanes] and produced counts [lanes].
        std::vector<std::int32_t> packets;
        for (std::int32_t round = 0; round < rounds; ++round) {
            const auto start = std::chrono::steady_clock::now();
            const fn::SpeculativeRows packet =
                program.decode_round(open, tokens, limits, fn::RoundLogprobs::Skip);
            if (options.count_digest) {
                packets.insert(packets.end(), packet.tokens.begin(), packet.tokens.end());
                packets.insert(packets.end(), packet.raw_counts.begin(), packet.raw_counts.end());
            }
            if (options.publish_licensed) {
                // The packet's spans stay valid until the resolution; copy what follows it.
                std::copy(packet.counts.begin(), packet.counts.end(), published.begin());
                for (std::size_t row = 0; row < tokens.size(); ++row) {
                    if (published[row] < 1) {
                        throw std::logic_error("lanes-time: a round licensed no token");
                    }
                    tokens[row] = packet.tokens[row * static_cast<std::size_t>(packet.width) +
                                                static_cast<std::size_t>(published[row] - 1)];
                }
                program.resolve_round(published);
            } else {
                program.resolve_round(one_per_row);
            }
            round_ms.push_back(seconds_since(start) * 1e3);
            round_sides.push_back(program.last_round().sides);
            if (round >= options.warmup) { steady.add(round_sides.back()); }
            // The Engine's settled boundary: movement and refill service between rounds.
#ifdef NINFER_QWEN4_EXPERT_HELPER
            const bool service = options.expert_adaptive || !options.expert_route_profile.empty();
#else
            const bool service = !options.expert_route_profile.empty();
#endif
            if (service) { static_cast<void>(program.service_expert_refill(true)); }
            if (!options.publish_licensed) {
                for (std::size_t row = 0; row < tokens.size(); ++row) {
                    tokens[row] =
                        stream_tokens[continuation + row * static_cast<std::size_t>(rounds) +
                                      static_cast<std::size_t>(round)];
                }
            }
        }
        // Each lane's token-count column: what positive-temperature rounds counted and, for
        // truncated publications, undid. Equal digests across builds mean equal counts.
        std::vector<std::uint64_t> count_digests;
        if (options.count_digest) {
            std::vector<std::int32_t> column(static_cast<std::size_t>(fn::kVocabRows));
            for (const fn::Lane lane : open) {
                CUDA_CHECK(cudaMemcpyAsync(column.data(), program.state().token_counts(lane),
                                           column.size() * sizeof(std::int32_t),
                                           cudaMemcpyDeviceToHost, device.stream));
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                count_digests.push_back(
                    image_digest(std::as_bytes(std::span<const std::int32_t>(column))));
            }
        }
        std::ofstream report(dir / "timing.json");
        report << "{\"prompt_tokens\":" << prompt_tokens << ",\"lanes\":" << lanes
               << ",\"width\":" << width << ",\"sampler\":\"" << (greedy ? "greedy" : "p-less")
               << "\",\"temperature\":" << temperature << ",\"seed\":" << base_seed
               << ",\"publish\":\"" << (options.publish_licensed ? "licensed" : "one") << "\"";
        if (options.count_digest) {
            report << ",\"count_digests\":[";
            for (std::size_t i = 0; i < count_digests.size(); ++i) {
                report << (i ? "," : "") << '"' << std::hex << count_digests[i] << std::dec << '"';
            }
            report << "],\"packet_digest\":\"" << std::hex
                   << image_digest(std::as_bytes(std::span<const std::int32_t>(packets)))
                   << std::dec << '"';
        }
        report << ",\"kv_capacity_tokens\":" << program.kv_capacity_tokens()
               << ",\"warmup\":" << options.warmup
               << ",\"ngram_row_accesses\":" << table.store().row_accesses() - accesses_before
               << ",\"ngram_resident_rows\":"
               << table.store().resident_row_accesses() - resident_before
               << ",\"ngram_cached_rows\":" << table.store().cached_row_accesses() - cached_before
               << ",\"ngram_pages_read\":" << table.store().pages_read() - pages_read_before
               << ",\"round_ms\":[";
        for (std::size_t i = 0; i < round_ms.size(); ++i) {
            report << (i ? "," : "") << round_ms[i];
        }
        const auto boolean = [](bool value) { return value ? "true" : "false"; };
        report << "],\"round_sides\":[";
        for (std::size_t i = 0; i < round_sides.size(); ++i) {
            const fn::RoundSides& r = round_sides[i];
            report << (i ? "," : "") << "{\"rows\":" << r.shape.rows
                   << ",\"width\":" << r.shape.width << ",\"split\":" << boolean(r.shape.split)
                   << ",\"helper\":" << boolean(r.helper) << ",\"valid\":" << boolean(r.valid)
                   << ",\"replay_us\":" << r.replay_us << ",\"cuda_wait_us\":" << r.cuda_wait_us
                   << ",\"cuda_layer_us\":" << r.cuda_layer_us
                   << ",\"hip_span_us\":" << r.hip_span_us << ",\"hip_lead_us\":" << r.hip_lead_us
                   << ",\"hip_wait_us\":" << r.hip_wait_us << ",\"hip_busy_us\":" << r.hip_busy_us
                   << ",\"tail_lookups\":[" << r.tail.lookups[0] << "," << r.tail.lookups[1]
                   << "],\"tail_misses\":[" << r.tail.misses[0] << "," << r.tail.misses[1]
                   << "],\"link_5090_bytes\":" << r.link_5090_bytes
                   << ",\"link_r9700_bytes\":" << r.link_r9700_bytes << "}";
        }
        report << "],\"steady_layers\":[";
        bool first_class = true;
        for (const auto& [shape, totals] : steady.classes()) {
            const double n    = static_cast<double>(std::max<std::uint64_t>(totals.rounds, 1));
            const auto layers = [&](const char* name, const fn::LayerTimes& sums) {
                report << ",\"" << name << "\":[";
                for (std::size_t ring = 0; ring < sums.size(); ++ring) {
                    report << (ring ? ",[" : "[");
                    for (std::size_t layer = 0; layer < sums[ring].size(); ++layer) {
                        report << (layer ? "," : "") << sums[ring][layer] / n;
                    }
                    report << "]";
                }
                report << "]";
            };
            report << (first_class ? "" : ",") << "{\"rows\":" << shape.rows
                   << ",\"width\":" << shape.width << ",\"split\":" << boolean(shape.split)
                   << ",\"rounds\":" << totals.rounds
                   << ",\"invalid_rounds\":" << totals.invalid_rounds;
            layers("cuda_wait_us", totals.cuda_wait);
            layers("hip_wait_us", totals.hip_wait);
            layers("hip_busy_us", totals.hip_busy);
            layers("helper_tokens", totals.tokens);
            layers("helper_routes", totals.routes);
            report << "}";
            first_class = false;
        }
        report << "]}\n";
        if (!report) { throw std::runtime_error("cannot write timing.json"); }
        std::cerr << "C=" << lanes << ": timed " << rounds << " rounds\n";
    }
    return 0;
}

// Teacher-forced decode panel: writes logprobs.npy like prefill mode's --logits all, with
// position 0 from a one-token prefill and positions 1 .. T-2 from graph-replayed B=1 decode steps
// whose input is the file's token. Position p's logits predict token p+1.
int run_decode_forced(const Options& options, std::span<const std::int32_t> all_tokens,
                      std::int64_t sequences) {
    const auto length =
        static_cast<std::int32_t>(all_tokens.size() / static_cast<std::size_t>(sequences));
    if (length < 2) { throw std::invalid_argument("decode-forced mode needs T >= 2"); }
    std::filesystem::create_directories(options.out);
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(options.artifact);
    const fn::LoadedModel model(reader, device, nullptr, fn::LoadedModel::DenseLoad::Overlapped);
    const std::vector<std::uint64_t> calib_counts = options.calib_counts.empty()
                                                        ? std::vector<std::uint64_t>{}
                                                        : read_counts(options.calib_counts);
    fn::Program program(model,
                        program_options_for(options, options.context > 0 ? options.context : length,
                                            fn::LogitColumns::Last, calib_counts),
                        device);
    print_plan(program);
    fn::Forward& forward = program.forward();

    const std::array<std::int64_t, 3> shape{sequences, length - 1, fn::kVocabRows};
    fnt::NpyWriter logprobs(options.out / "logprobs.npy", "<f2", shape);
    const auto write_position = [&](std::span<const std::uint16_t> logits) {
        const std::vector<std::uint16_t> row = log_softmax_half(logits);
        logprobs.write(std::as_bytes(std::span<const std::uint16_t>(row)));
    };
    for (std::int64_t s = 0; s < sequences; ++s) {
        const std::span<const std::int32_t> tokens(
            all_tokens.data() + static_cast<std::size_t>(s) * static_cast<std::size_t>(length),
            static_cast<std::size_t>(length));
        const fn::Lane lane = open_greedy(program, length);
        // Program-level prefill, as lanes-check opens lanes, so decode sees the lane's committed
        // history; its sampled token is discarded in favor of the panel's.
        static_cast<void>(prefill_prompt(program, lane, tokens.first(1)));
        write_position(download_bf16(forward.logits(1), device.stream));
        for (std::int32_t p = 1; p + 1 < length; ++p) {
            const std::int32_t input = tokens[static_cast<std::size_t>(p)];
            std::int32_t sampled     = 0;
            program.decode(std::span<const fn::Lane>(&lane, 1),
                           std::span<const std::int32_t>(&input, 1),
                           std::span<std::int32_t>(&sampled, 1));
            write_position(download_bf16(forward.logits(1), device.stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        program.close_lane(lane);
        std::cerr << "sequence " << s << ": " << length << " tokens\n";
    }
    std::ofstream report(options.out / "decode_forced.json");
    report << "{\"expert_helper_pci\": "
           << (options.expert_helper_pci.empty() ? "null"
                                                 : "\"" + options.expert_helper_pci.front() + "\"")
           << ", \"sequences\": " << sequences << ", \"length\": " << length << "}\n";
    if (!report) { throw std::runtime_error("cannot write decode_forced.json"); }
    return 0;
}

// Retrieval report: per position p in [first-1, T-1) (row p - first + 1 of `predicted`, BF16
// [K, vocabulary rows]), the next token tokens[p+1], the greedy token (the argmax over the token
// domain [0, kTokenDomain), the rows the Engine samples) with its log-probability, and the next
// token's log-probability, under a log-softmax over the token domain in double precision.
void write_retrieval_report(const std::filesystem::path& path, std::span<const std::int32_t> tokens,
                            std::int32_t first, std::span<const std::uint16_t> predicted,
                            double prefill_seconds) {
    constexpr auto kVocab  = static_cast<std::size_t>(fn::kVocabRows);
    constexpr auto kDomain = static_cast<std::size_t>(fn::kTokenDomain);
    const auto length      = static_cast<std::int32_t>(tokens.size());
    std::ofstream report(path);
    report << std::setprecision(9) << "{\"prefill_tokens\": " << first
           << ", \"prefill_seconds\": " << prefill_seconds << ", \"positions\": [\n";
    for (std::int32_t p = first - 1; p + 1 < length; ++p) {
        const std::span<const std::uint16_t> row =
            predicted.subspan(static_cast<std::size_t>(p - first + 1) * kVocab, kDomain);
        std::size_t argmax = 0;
        double max_value   = bf16_value(row[0]);
        for (std::size_t v = 1; v < kDomain; ++v) {
            const double value = bf16_value(row[v]);
            if (value > max_value) {
                max_value = value;
                argmax    = v;
            }
        }
        double sum = 0.0;
        for (const std::uint16_t bits : row) { sum += std::exp(bf16_value(bits) - max_value); }
        const double log_normalizer = max_value + std::log(sum);
        const std::int32_t target   = tokens[static_cast<std::size_t>(p) + 1];
        if (target < 0 || target >= fn::kTokenDomain) {
            throw std::invalid_argument("retrieval target token is outside the token domain");
        }
        report << "  {\"position\": " << p << ", \"target\": " << target
               << ", \"argmax\": " << argmax
               << ", \"argmax_logprob\": " << max_value - log_normalizer << ", \"target_logprob\": "
               << bf16_value(row[static_cast<std::size_t>(target)]) - log_normalizer << "}"
               << (p + 2 < length ? ",\n" : "\n");
    }
    report << "]}\n";
    if (!report) { throw std::runtime_error("cannot write the retrieval report"); }
}

int run(const Options& options) {
    const TokenFile token_file                  = read_tokens(options.tokens, options.sequences);
    const std::vector<std::int32_t>& all_tokens = token_file.tokens;
    const std::int64_t sequences                = token_file.sequences;
    if (sequences < 1 || all_tokens.size() % static_cast<std::size_t>(sequences) != 0) {
        throw std::invalid_argument("token count is not a multiple of the sequence count");
    }
    if (options.decode_forced_mode) { return run_decode_forced(options, all_tokens, sequences); }
    if (options.bench_mode) { return run_bench(options, all_tokens); }
    if (options.lanes_check_mode) {
#ifdef NINFER_QWEN4_EXPERT_HELPER
        // Each batched lane is compared with its solo (one-row) run, so a table whose side
        // depends on the row count would add a side change to the compared numerics.
        const std::int32_t helper_classes = options.expert_sides.helper_classes();
        if (helper_classes != 0 && helper_classes != fn::kExpertSideClasses) {
            throw std::invalid_argument(
                "lanes-check needs an expert side table with one side for every class");
        }
#endif
        return run_lanes_check(options, all_tokens);
    }
    if (options.lanes_bench_mode) { return run_lanes_bench(options, all_tokens); }
    if (options.dflash_acceptance_mode) { return run_dflash_acceptance(options, token_file); }
#ifndef NINFER_QWEN4_RESIDENT_EXPERTS
    if (options.lanes_trace_mode) { return run_lanes_trace(options, all_tokens); }
#endif
    if (options.lanes_time_mode) { return run_lanes_time(options, all_tokens); }
    if (options.pipeline_check_mode) {
#ifdef NINFER_QWEN4_EXPERT_HELPER
        // A pipelined half (class rows, W, Halves) is compared exactly with that half run alone
        // (its own rows, W, Whole), so both must route mirrors to the same card.
        const std::int32_t helper_classes = options.expert_sides.helper_classes();
        if (helper_classes != 0 && helper_classes != fn::kExpertSideClasses) {
            throw std::invalid_argument(
                "pipeline-check needs an expert side table with one side for every class");
        }
#endif
        return run_pipeline_check(options, all_tokens);
    }
#ifndef NINFER_QWEN4_RESIDENT_EXPERTS
    if (options.trace_mode) { return run_trace(options, all_tokens); }
#endif
    const auto length =
        static_cast<std::int32_t>(all_tokens.size() / static_cast<std::size_t>(sequences));
    const bool prefill_mode = !options.split_mode && !options.retrieval_mode;
    if (prefill_mode && options.all_logits && length < 2) {
        throw std::invalid_argument("--logits all needs sequences of at least two tokens");
    }
    if (!prefill_mode && (options.split < 1 || options.split >= length)) {
        throw std::invalid_argument("--split must be in [1, T)");
    }
    if (options.retrieval_mode && (options.all_logits || options.residuals)) {
        throw std::invalid_argument("--logits all and --residuals do not apply to retrieval mode");
    }
    std::filesystem::create_directories(options.out);

    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(options.artifact);
    const fn::LoadedModel model(reader, device);
    const std::vector<std::uint64_t> calib_counts = options.calib_counts.empty()
                                                        ? std::vector<std::uint64_t>{}
                                                        : read_counts(options.calib_counts);
    fn::Program program(
        model,
        program_options_for(options, options.context > 0 ? options.context : length,
                            options.split_mode || (prefill_mode && options.all_logits)
                                ? fn::LogitColumns::All
                                : fn::LogitColumns::Last,
                            calib_counts),
        device);
    print_plan(program);
    fn::Forward& forward = program.forward();

    constexpr auto kVocab = static_cast<std::size_t>(fn::kVocabRows);
    std::unique_ptr<fnt::NpyWriter> logprobs;
    if (prefill_mode && options.all_logits) {
        const std::array<std::int64_t, 3> shape{sequences, length - 1, fn::kVocabRows};
        logprobs = std::make_unique<fnt::NpyWriter>(options.out / "logprobs.npy", "<f2", shape);
    }
    for (std::int64_t s = 0; s < sequences; ++s) {
        const std::span<const std::int32_t> tokens(
            all_tokens.data() + static_cast<std::size_t>(s) * static_cast<std::size_t>(length),
            static_cast<std::size_t>(length));
        const std::string tag = "s" + std::to_string(s);
        if (prefill_mode) {
            const auto logits_path = options.out / ("logits_" + tag + ".bf16");
            std::filesystem::remove(logits_path);
            const fn::LogitsSink sink = [&](const ninfer::Tensor& logits, std::int32_t position) {
                const std::vector<std::uint16_t> host = download_bf16(logits, device.stream);
                if (!logprobs) {
                    append(logits_path, host);
                    return;
                }
                // The last position predicts nothing in the sequence and is not written.
                const std::int64_t columns =
                    std::min<std::int64_t>(logits.ne[1], length - 1 - position);
                for (std::int64_t c = 0; c < columns; ++c) {
                    const std::vector<std::uint16_t> row =
                        log_softmax_half(std::span<const std::uint16_t>(
                            host.data() + static_cast<std::size_t>(c) * kVocab, kVocab));
                    logprobs->write(std::as_bytes(std::span<const std::uint16_t>(row)));
                }
            };
            fn::ForwardObserver observer;
            observer.after_layer = [&](std::int32_t layer, const ninfer::Tensor& residual,
                                       std::int32_t) {
                append(options.out / ("residual_" + tag + "_l" + std::to_string(layer) + ".bf16"),
                       download_bf16(residual, device.stream));
            };
            if (options.residuals) {
                for (std::int32_t layer = 0; layer < fn::kLayers; ++layer) {
                    std::filesystem::remove(
                        options.out / ("residual_" + tag + "_l" + std::to_string(layer) + ".bf16"));
                }
            }
            const fn::Lane lane = open_greedy(program, length);
            forward.prefill(lane, tokens, sink, options.residuals ? &observer : nullptr);
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            program.close_lane(lane);
            std::cerr << "sequence " << s << ": " << length << " tokens\n";
            continue;
        }

        const std::int32_t first = length - options.split;
        if (options.retrieval_mode) {
            // Rows hold the last-position logits of the T-K prefill (position T-K-1, row 0) and of
            // the K-1 single-token steps at positions T-K..T-2: the K predictions of tokens
            // T-K..T-1.
            std::vector<std::uint16_t> predicted(static_cast<std::size_t>(options.split) * kVocab);
            const fn::LogitsSink sink = [&](const ninfer::Tensor& logits, std::int32_t position) {
                const std::int32_t last = position + static_cast<std::int32_t>(logits.ne[1]) - 1;
                if (last < first - 1) { return; }
                const std::vector<std::uint16_t> host = download_bf16(logits, device.stream);
                std::copy_n(host.end() - static_cast<std::ptrdiff_t>(kVocab), kVocab,
                            predicted.begin() +
                                static_cast<std::ptrdiff_t>(last - (first - 1)) * kVocab);
            };
            const fn::Lane lane      = open_greedy(program, length);
            const auto prefill_start = std::chrono::steady_clock::now();
            forward.prefill(lane, tokens.first(static_cast<std::size_t>(first)), sink);
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            const double prefill_seconds = seconds_since(prefill_start);
            for (std::int32_t p = first; p + 1 < length; ++p) {
                forward.prefill(lane, tokens.subspan(static_cast<std::size_t>(p), 1), sink);
            }
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            program.close_lane(lane);
            write_retrieval_report(options.out / ("retrieval_" + tag + ".json"), tokens, first,
                                   predicted, prefill_seconds);
            std::cerr << "sequence " << s << ": " << length << " tokens, prefill of " << first
                      << " in " << prefill_seconds << " s\n";
            continue;
        }

        // Candidate: prefill of T-K tokens, then K single-token steps. Each call's sink receives
        // at least its last position's logits; only that column is kept.
        std::vector<std::uint16_t> stepped(static_cast<std::size_t>(options.split) * kVocab);
        const fn::LogitsSink step_sink = [&](const ninfer::Tensor& logits, std::int32_t position) {
            const std::int32_t last = position + static_cast<std::int32_t>(logits.ne[1]) - 1;
            if (last < first) { return; }
            const std::vector<std::uint16_t> host = download_bf16(logits, device.stream);
            std::copy_n(host.end() - static_cast<std::ptrdiff_t>(kVocab), kVocab,
                        stepped.begin() + static_cast<std::ptrdiff_t>(last - first) * kVocab);
        };

        // Reference: teacher-forced prefill of all T tokens, keeping positions T-K..T-1. Chunks
        // that end before T-K are not downloaded.
        std::vector<std::uint16_t> reference(static_cast<std::size_t>(options.split) * kVocab);
        const fn::Lane reference_lane = open_greedy(program, length);
        forward.prefill(
            reference_lane, tokens, [&](const ninfer::Tensor& logits, std::int32_t position) {
                const auto columns = static_cast<std::int32_t>(logits.ne[1]);
                if (position + columns <= first) { return; }
                const std::vector<std::uint16_t> host = download_bf16(logits, device.stream);
                for (std::int32_t c = 0; c < columns; ++c) {
                    const std::int32_t p = position + c;
                    if (p < first) { continue; }
                    std::copy_n(host.begin() + static_cast<std::ptrdiff_t>(c) * kVocab, kVocab,
                                reference.begin() +
                                    static_cast<std::ptrdiff_t>(p - first) * kVocab);
                }
            });
        program.close_lane(reference_lane);
        const fn::Lane lane = open_greedy(program, length);
        forward.prefill(lane, tokens.first(static_cast<std::size_t>(first)), step_sink);
        for (std::int32_t p = first; p < length; ++p) {
            forward.prefill(lane, tokens.subspan(static_cast<std::size_t>(p), 1), step_sink);
        }
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        program.close_lane(lane);

        std::ofstream report(options.out / ("split_" + tag + ".json"));
        report << std::setprecision(9) << "[\n";
        for (std::int32_t k = 0; k < options.split; ++k) {
            const std::span<const std::uint16_t> a(
                reference.data() + static_cast<std::size_t>(k) * kVocab, kVocab);
            const std::span<const std::uint16_t> b(
                stepped.data() + static_cast<std::size_t>(k) * kVocab, kVocab);
            const Comparison c = compare(a, b);
            report << "  {\"position\": " << first + k << ", \"max_abs\": " << c.max_abs
                   << ", \"mean_abs\": " << c.mean_abs << ", \"kl\": " << c.kl
                   << ", \"top1_agree\": " << (c.top1_agree ? "true" : "false") << "}"
                   << (k + 1 < options.split ? ",\n" : "\n");
            std::cerr << "sequence " << s << " position " << first + k << ": max |d| " << c.max_abs
                      << ", KL " << c.kl << ", top-1 " << (c.top1_agree ? "agrees" : "differs")
                      << '\n';
        }
        report << "]\n";
        if (!report) { throw std::runtime_error("cannot write the split report"); }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::span<char*> args(argv + 1, static_cast<std::size_t>(argc - 1));
        if (args.empty() || std::string_view(args[0]) == "--help") {
            std::cout << "usage: " << argv[0] << kUsage;
            return args.empty() ? 2 : 0;
        }
        return run(parse(args));
    } catch (const std::exception& error) {
        std::cerr << "parity failed: " << error.what() << '\n';
        return 1;
    }
}
