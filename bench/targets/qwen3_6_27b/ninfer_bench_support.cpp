#include "ninfer_bench_support.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace ninfer::bench {
namespace {

int parse_int(std::string_view text, const char* label) {
    if (text.empty()) { throw std::invalid_argument(std::string(label) + " is empty"); }
    int value         = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + std::string(text));
    }
    return value;
}

int parse_nonnegative(std::string_view text, const char* label) {
    const int value = parse_int(text, label);
    if (value < 0) { throw std::invalid_argument(std::string(label) + " must be nonnegative"); }
    return value;
}

int parse_positive(std::string_view text, const char* label) {
    const int value = parse_int(text, label);
    if (value <= 0) { throw std::invalid_argument(std::string(label) + " must be positive"); }
    return value;
}

std::uint32_t parse_u32(std::string_view text, const char* label, bool allow_zero = false) {
    if (text.empty()) { throw std::invalid_argument(std::string(label) + " is empty"); }
    std::uint64_t value = 0;
    const auto result   = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
        value > std::numeric_limits<std::uint32_t>::max() || (!allow_zero && value == 0)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + std::string(text));
    }
    return static_cast<std::uint32_t>(value);
}

double parse_positive_double(const std::string& text, const char* label) {
    char* end           = nullptr;
    const double parsed = std::strtod(text.c_str(), &end);
    if (text.empty() || end != text.c_str() + text.size() || !(parsed > 0.0) ||
        !std::isfinite(parsed)) {
        throw std::invalid_argument(std::string(label) + " must be a positive number");
    }
    return parsed;
}

KvCacheStorage parse_kv_cache(std::string_view text) {
    if (text == "bf16") { return KvCacheStorage::BFloat16; }
    if (text == "int8") { return KvCacheStorage::Int8Group64; }
    if (text == "nvfp4") { return KvCacheStorage::Nvfp4; }
    throw std::invalid_argument("--kv-dtype must be bf16, int8, or nvfp4");
}

std::vector<int> parse_int_list(std::string_view value, const char* label) {
    std::vector<int> out;
    std::size_t start = 0;
    while (true) {
        const std::size_t comma      = value.find(',', start);
        const std::string_view piece = value.substr(
            start, comma == std::string_view::npos ? std::string_view::npos : comma - start);
        out.push_back(parse_positive(piece, label));
        if (comma == std::string_view::npos) { break; }
        start = comma + 1;
    }
    return out;
}

std::vector<std::pair<int, int>> parse_pair_list(std::string_view value, const char* label) {
    std::vector<std::pair<int, int>> out;
    std::size_t start = 0;
    while (true) {
        const std::size_t semi       = value.find(';', start);
        const std::string_view piece = value.substr(
            start, semi == std::string_view::npos ? std::string_view::npos : semi - start);
        const std::size_t comma = piece.find(',');
        if (comma == std::string_view::npos ||
            piece.find(',', comma + 1) != std::string_view::npos) {
            throw std::invalid_argument(std::string(label) + " expects P,G pairs");
        }
        out.emplace_back(parse_positive(piece.substr(0, comma), "prompt-gen P"),
                         parse_positive(piece.substr(comma + 1), "prompt-gen G"));
        if (semi == std::string_view::npos) { break; }
        start = semi + 1;
    }
    return out;
}

std::string existing_read_path(const std::string& path) {
    if (std::filesystem::exists(path)) { return path; }
#ifdef NINFER_SOURCE_DIR
    const auto source_relative =
        (std::filesystem::path(NINFER_SOURCE_DIR) / path).lexically_normal();
    if (std::filesystem::exists(source_relative)) { return source_relative.string(); }
#endif
    return path;
}

const char* kind_string(TestKind kind) {
    switch (kind) {
    case TestKind::Prefill:
        return "pp";
    case TestKind::Decode:
        return "tg";
    case TestKind::PrefillDecode:
        return "pp+tg";
    }
    return "unknown";
}

std::uint32_t checked_context(std::uint64_t value, const char* label) {
    if (value == 0 || value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error(std::string(label) + " exceeds the supported context range");
    }
    return static_cast<std::uint32_t>(value);
}

std::string number(double value) {
    std::ostringstream out;
    out << std::setprecision(10) << value;
    return out.str();
}

std::string format_bytes(std::uint64_t bytes) {
    if (bytes == 0) { return "-"; }
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    constexpr double mib = 1024.0 * 1024.0;
    std::ostringstream out;
    if (static_cast<double>(bytes) >= gib) {
        out << std::fixed << std::setprecision(2) << static_cast<double>(bytes) / gib << " GiB";
    } else {
        out << std::fixed << std::setprecision(1) << static_cast<double>(bytes) / mib << " MiB";
    }
    return out.str();
}

std::string rate_cell(const std::vector<double>& values) {
    if (values.empty()) { return "-"; }
    const Stats stats = compute_stats(values);
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << stats.mean;
    if (stats.count > 1) {
        out << " \u00b1 " << std::fixed << std::setprecision(2) << stats.stddev;
    }
    return out.str();
}

void append_stat(std::ostringstream& out, std::string_view name, const std::vector<double>& values,
                 std::string_view indent) {
    out << indent << '"' << name << "_mean\": ";
    if (values.empty()) {
        out << "null,\n" << indent << '"' << name << "_stddev\": null";
    } else {
        const Stats stats = compute_stats(values);
        out << number(stats.mean) << ",\n"
            << indent << '"' << name << "_stddev\": " << number(stats.stddev);
    }
}

SpeculativeStats aggregate_speculative(const TestResult& result) {
    SpeculativeStats out;
    for (const RepTiming& rep : result.reps) {
        const SpeculativeStats& in = rep.speculative;
        out.enabled                = out.enabled || in.enabled;
        out.draft_window           = std::max(out.draft_window, in.draft_window);
        out.rounds += in.rounds;
        out.drafted_tokens += in.drafted_tokens;
        out.accepted_tokens += in.accepted_tokens;
        out.fallback_steps += in.fallback_steps;
        if (out.accepted_per_position.size() < in.accepted_per_position.size()) {
            out.accepted_per_position.resize(in.accepted_per_position.size());
        }
        for (std::size_t i = 0; i < in.accepted_per_position.size(); ++i) {
            out.accepted_per_position[i] += in.accepted_per_position[i];
        }
        out.live_draft_tokens = in.live_draft_tokens;
        if (out.rounds_per_draft.size() < in.rounds_per_draft.size()) {
            out.rounds_per_draft.resize(in.rounds_per_draft.size());
        }
        for (std::size_t i = 0; i < in.rounds_per_draft.size(); ++i) {
            out.rounds_per_draft[i] += in.rounds_per_draft[i];
        }
    }
    return out;
}

std::uint64_t decode_engine_tokens(const TestResult& result, const RepTiming& rep) {
    if (!result.test.has_decode()) { return 0; }
    if (!rep.speculative.enabled) { return static_cast<std::uint64_t>(result.test.n_gen); }
    return rep.speculative.rounds + rep.speculative.accepted_tokens +
           rep.speculative.fallback_steps;
}

void append_arena_json(std::ostringstream& out, std::string_view name,
                       const ArenaMemorySummary& arena, std::string_view indent,
                       bool trailing_comma) {
    out << indent << '"' << name << "\": {\"capacity_bytes\": " << arena.capacity_bytes
        << ", \"used_bytes\": " << arena.used_bytes
        << ", \"peak_used_bytes\": " << arena.peak_used_bytes << '}';
    if (trailing_comma) { out << ','; }
    out << '\n';
}

void append_speculative_json(std::ostringstream& out, const SpeculativeStats& stats,
                             std::string_view indent) {
    out << indent << "\"speculative\": {\n"
        << indent << "  \"enabled\": " << (stats.enabled ? "true" : "false") << ",\n"
        << indent << "  \"draft_window\": " << stats.draft_window << ",\n"
        << indent << "  \"rounds\": " << stats.rounds << ",\n"
        << indent << "  \"drafted_tokens\": " << stats.drafted_tokens << ",\n"
        << indent << "  \"accepted_tokens\": " << stats.accepted_tokens << ",\n"
        << indent << "  \"fallback_steps\": " << stats.fallback_steps << ",\n"
        << indent << "  \"acceptance_rate\": ";
    if (stats.drafted_tokens == 0) {
        out << "null";
    } else {
        out << number(static_cast<double>(stats.accepted_tokens) /
                      static_cast<double>(stats.drafted_tokens));
    }
    out << ",\n" << indent << "  \"acceptance_length\": ";
    if (stats.rounds == 0) {
        out << "null";
    } else {
        out << number(1.0 + static_cast<double>(stats.accepted_tokens) /
                                static_cast<double>(stats.rounds));
    }
    out << ",\n" << indent << "  \"accepted_per_position\": [";
    for (std::size_t i = 0; i < stats.accepted_per_position.size(); ++i) {
        if (i != 0) { out << ", "; }
        out << stats.accepted_per_position[i];
    }
    out << "]\n";
    out << ",\n" << indent << "  \"live_draft_tokens\": " << stats.live_draft_tokens;
    out << ",\n" << indent << "  \"rounds_per_draft\": [";
    for (std::size_t i = 0; i < stats.rounds_per_draft.size(); ++i) {
        if (i != 0) { out << ", "; }
        out << stats.rounds_per_draft[i];
    }
    out << "]\n" << indent << '}';
}

void append_timings_json(std::ostringstream& out, const GenerationTimings& timings,
                         std::string_view indent) {
    out << indent << "\"timings\": {" << "\"prepare_seconds\": " << number(timings.prepare_seconds)
        << ", " << "\"vision_seconds\": " << number(timings.vision_seconds) << ", "
        << "\"prefill_seconds\": " << number(timings.prefill_seconds) << ", "
        << "\"decode_seconds\": " << number(timings.decode_seconds) << ", "
        << "\"total_seconds\": " << number(timings.total_seconds) << '}';
}

} // namespace

std::uint32_t BenchTest::requested_output_tokens() const {
    return checked_context(static_cast<std::uint64_t>(has_decode() ? n_gen : 0) + 1ULL,
                           "requested benchmark output");
}

std::uint32_t BenchTest::required_context(const SpeculativeOptions& spec) const {
    const std::uint64_t prompt =
        static_cast<std::uint64_t>(kind == TestKind::Decode ? kDecodeSeedTokens : n_prompt);
    const std::uint64_t decode = static_cast<std::uint64_t>(has_decode() ? n_gen : 0);
    std::uint64_t margin       = 0;
    if (spec.draft_tokens != 0 && spec.backend == SpeculativeBackend::DFlash) {
        // 27B DFlash2 is chain W=k+1. An explicit dflash_verify_width wins. Two
        // verify-widths of headroom cover the transient uncommitted round state.
        const std::uint32_t width =
            spec.dflash_verify_width != 0 ? spec.dflash_verify_width : spec.draft_tokens + 1U;
        margin = 2ULL * width;
    }
    // Concurrent pp+tg restores one emitted seed token into the decode prompt.
    const std::uint64_t cached_seed = kind == TestKind::PrefillDecode ? 1ULL : 0ULL;
    return checked_context(prompt + cached_seed + decode + margin, "benchmark context requirement");
}

std::string usage_text(std::string_view program) {
    if (program.empty()) { program = "ninfer_bench"; }
    std::ostringstream out;
    out << "Usage: " << program << " --weights <artifact.ninfer> [options]\n\n"
        << "Product-route throughput benchmark over ninfer::Engine. pp throughput is aggregate\n"
        << "prompt tokens over request-wave wall time; active pp throughput excludes queueing.\n"
        << "tg measures G generated tokens after an untimed one-token seed prefill.\n\n"
        << "Options:\n"
        << "  --weights <path>            required .ninfer artifact\n"
        << "  --corpus <path>             token-id corpus (default: " << kDefaultCorpusPath << ")\n"
        << "  -p, --n-prompt <list>       pp lengths, for example 512,2048\n"
        << "  -n, --n-gen <list>          tg lengths, for example 128\n"
        << "  -pg, --prompt-gen <P,G;..>  combined pp+tg tests\n"
        << "  -r, --repetitions <n>       measured repetitions (default: " << kDefaultRepetitions
        << ")\n"
        << "  --warmup <n>                discarded repetitions (default: " << kDefaultWarmup
        << ")\n"
        << "  --max-ctx <tokens>          override auto-sized context capacity\n"
        << "  --prefill-chunk <tokens>    multiple of " << kPrefillChunkAlignment
        << " (default: " << kDefaultPrefillChunk << ")\n"
        << "  --mixed-forward <tokens>    prefill step width while other requests decode; a\n"
        << "                              multiple of " << kMixedForwardAlignment
        << ", at most min(--prefill-chunk, 4096) (default: 0 = prefill first)\n"
        << "  --mixed-forward-rounds <n>  decode rounds between shared prefill steps (default: "
           "12)\n"
        << "  --mixed-forward-min-tokens <n>  shared-pace suffix threshold (default: 4096); 0 "
           "fixes cadence\n"
        << "  --contention <P,R>          R prompts of P tokens prefill back to back while\n"
        << "                              --contention-lanes requests decode; reports decode-only\n"
        << "                              windows before and after, the contended prefill tok/s,\n"
        << "                              and the decode share it leaves (requires C >= 2)\n"
        << "  --contention-context <n>    decode lanes' prompt tokens (default: "
        << kDefaultContentionContext << ")\n"
        << "  --contention-lanes <n>      decode lanes, 1..C-1 (default: C-1)\n"
        << "  --contention-baseline <tok/s>  contended prefill tok/s of the same build at\n"
        << "                              --mixed-forward 0; prints the score\n"
        << "  --kv-dtype <bf16|int8|nvfp4> KV cache storage (default: nvfp4)\n"
        << "  --sage                    Sage3-style FP4-PV attention; requires --kv-dtype nvfp4\n"
        << "  --keep-frac <f>           Sparge keep fraction (0,1] on exact NVFP4; forbids --sage\n"
        << "  --xattn-tau <f>           XAttention mass threshold (0,1] on exact NVFP4\n"
        << "  --concurrency <1..12>      concurrent Engine lanes (default: 1);\n"
        << "                              pp+tg at C>1 reports batched decode after a sequential\n"
        << "                              prefix-reuse seed so prefill/decode do not interleave\n"
        << "  --spec <dflash>           speculative backend (default: off); dflash requires\n"
        << "                              the artifact to contain dflash/ objects\n"
        << "  --draft-tokens <0..7>     speculative draft window:\n"
        << "                              dflash [1,7] (default: 0)\n"
        << "  --adaptive-draft            pick live K by E[Y]/T(k,C,L): DFlash {3..N} for N>=5,\n"
        << "                              plus k=2 from batch 9, within the captured set\n"
        << "  --dflash-verify-width <2..16> DFlash packed verify width; 0 = k-dependent\n"
        << "                              default (dflash only)\n"
        << "  --lm-head-draft             use the optimized proposal head; requires "
           "--draft-tokens\n"
        << "                              greater than zero\n"
        << "  --device <id>               CUDA device ordinal (default: 0)\n"
        << "  --no-cuda-graph             use eager decode\n"
        << "  --ngram-table <path>        n-gram table file (required by qwen3.8-flash-next)\n"
        << "  --qsa-select-budget <512|1024|2048>  QSA blocks per query (qwen3.8-flash-next,\n"
        << "                              default: 512)\n"
        << "  --expert-prefill-activation <a8|a16>  routed-expert prefill activations\n"
        << "                              (qwen3.8-flash-next, default: a16)\n"
        << "  --profile-measured          bracket measured repetition or contention with CUDA "
           "profiler API\n"
        << "  -o, --output <table|json|csv>  output format (default: table)\n"
        << "  --output-file <path>        write report to a file\n"
        << "  -h, --help                  show this help\n\n"
        << "With no -p/-n/-pg, the matrix is pp" << kDefaultNPrompt << " and tg" << kDefaultNGen
        << ".\n";
    return out.str();
}

BenchOptions parse_args(int argc, char** argv) {
    BenchOptions options;
    bool saw_artifact = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto value = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string(flag) + " requires value");
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            options.help_requested = true;
            return options;
        }
        if (arg == "--weights") {
            options.artifact_path = value("--weights");
            saw_artifact          = true;
        } else if (arg == "--corpus") {
            options.corpus_path = value("--corpus");
        } else if (arg == "-p" || arg == "--n-prompt") {
            auto parsed = parse_int_list(value("--n-prompt"), "n-prompt");
            options.n_prompt.insert(options.n_prompt.end(), parsed.begin(), parsed.end());
        } else if (arg == "-n" || arg == "--n-gen") {
            auto parsed = parse_int_list(value("--n-gen"), "n-gen");
            options.n_gen.insert(options.n_gen.end(), parsed.begin(), parsed.end());
        } else if (arg == "-pg" || arg == "--prompt-gen") {
            auto parsed = parse_pair_list(value("--prompt-gen"), "prompt-gen");
            options.prompt_gen.insert(options.prompt_gen.end(), parsed.begin(), parsed.end());
        } else if (arg == "-r" || arg == "--repetitions") {
            options.repetitions = parse_positive(value("--repetitions"), "repetitions");
        } else if (arg == "--warmup") {
            options.warmup = parse_nonnegative(value("--warmup"), "warmup");
        } else if (arg == "--max-ctx") {
            options.max_context = parse_u32(value("--max-ctx"), "max-ctx");
        } else if (arg == "--prefill-chunk") {
            options.prefill_chunk = parse_u32(value("--prefill-chunk"), "prefill-chunk");
        } else if (arg == "--mixed-forward") {
            options.mixed_forward = parse_u32(value("--mixed-forward"), "mixed-forward", true);
        } else if (arg == "--mixed-forward-min-tokens") {
            options.mixed_forward_min_tokens =
                parse_u32(value("--mixed-forward-min-tokens"), "mixed-forward-min-tokens", true);
        } else if (arg == "--mixed-forward-rounds") {
            options.mixed_forward_rounds =
                parse_u32(value("--mixed-forward-rounds"), "mixed-forward-rounds");
        } else if (arg == "--contention") {
            const auto parsed = parse_pair_list(value("--contention"), "contention");
            if (parsed.size() != 1) {
                throw std::invalid_argument("--contention expects one P,R pair");
            }
            options.contention = parsed.front();
        } else if (arg == "--contention-context") {
            options.contention_context =
                parse_positive(value("--contention-context"), "contention-context");
        } else if (arg == "--contention-lanes") {
            options.contention_lanes = parse_u32(value("--contention-lanes"), "contention-lanes");
        } else if (arg == "--contention-baseline") {
            options.contention_baseline_prefill_tok_s =
                parse_positive_double(value("--contention-baseline"), "contention-baseline");
        } else if (arg == "--kv-dtype") {
            options.kv_cache = parse_kv_cache(value("--kv-dtype"));
        } else if (arg == "--sage") {
            options.sage_attn = true;
        } else if (arg == "--keep-frac") {
            options.keep_frac =
                parse_unit_interval_flag(value("--keep-frac").c_str(), "--keep-frac");
        } else if (arg == "--xattn-tau") {
            options.xattn_tau =
                parse_unit_interval_flag(value("--xattn-tau").c_str(), "--xattn-tau");
        } else if (arg == "--concurrency") {
            options.concurrency = parse_u32(value("--concurrency"), "concurrency");
            if (options.concurrency > kMaximumConcurrency) {
                throw std::invalid_argument("--concurrency must be in [1,12]");
            }
        } else if (arg == "--spec") {
            const std::string selected = value("--spec");
            if (selected == "dflash") {
                options.spec_backend = SpeculativeBackend::DFlash;
            } else {
                throw std::invalid_argument("--spec must be dflash");
            }
        } else if (arg == "--draft-tokens") {
            options.draft_tokens = parse_u32(value("--draft-tokens"), "draft-tokens", true);
            if (options.draft_tokens > kMaxDFlashDraftTokens) {
                throw std::invalid_argument("--draft-tokens must be in [0,7]");
            }
        } else if (arg == "--adaptive-draft") {
            options.adaptive_draft = true;
        } else if (arg == "--dflash-verify-width") {
            options.dflash_verify_width =
                parse_u32(value("--dflash-verify-width"), "dflash-verify-width", true);
            if (options.dflash_verify_width > kMaxDFlashVerifyWidth) {
                throw std::invalid_argument("--dflash-verify-width must be in [2,16]");
            }
        } else if (arg == "--lm-head-draft") {
            options.proposal_head = ProposalHead::Optimized;
        } else if (arg == "--device") {
            options.device = parse_nonnegative(value("--device"), "device");
        } else if (arg == "--no-cuda-graph") {
            options.use_cuda_graph = false;
        } else if (arg == "--ngram-table") {
            options.ngram_table_path = value("--ngram-table");
        } else if (arg == "--qsa-select-budget") {
            options.qsa_select_budget = parse_qsa_select_budget_flag(value("--qsa-select-budget"));
        } else if (arg == "--expert-prefill-activation") {
            options.expert_prefill_activation =
                parse_expert_prefill_activation_flag(value("--expert-prefill-activation"));
        } else if (arg == "--profile-measured") {
            options.profile_measured = true;
        } else if (arg == "-o" || arg == "--output") {
            const std::string selected = value("--output");
            if (selected == "table") {
                options.output = OutputFormat::Table;
            } else if (selected == "json") {
                options.output = OutputFormat::Json;
            } else if (selected == "csv") {
                options.output = OutputFormat::Csv;
            } else {
                throw std::invalid_argument("--output must be table, json, or csv");
            }
        } else if (arg == "--output-file") {
            options.output_file = value("--output-file");
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }
    if (!saw_artifact) { throw std::invalid_argument("--weights is required"); }
    if (options.prefill_chunk % kPrefillChunkAlignment != 0) {
        throw std::invalid_argument("--prefill-chunk must be a multiple of 128");
    }
    if (options.mixed_forward % kMixedForwardAlignment != 0 ||
        options.mixed_forward > options.prefill_chunk || options.mixed_forward > 4096) {
        throw std::invalid_argument(
            "--mixed-forward must be a multiple of 256 and at most min(--prefill-chunk, 4096)");
    }
    if (options.contention) {
        if (!options.n_prompt.empty() || !options.n_gen.empty() || !options.prompt_gen.empty()) {
            throw std::invalid_argument("--contention excludes -p, -n, and -pg");
        }
        if (options.concurrency < 2) {
            throw std::invalid_argument("--contention requires --concurrency 2 or more");
        }
        const std::uint32_t lanes = options.contention_lanes.value_or(options.concurrency - 1);
        if (lanes == 0 || lanes >= options.concurrency) {
            throw std::invalid_argument("--contention-lanes must be in [1, concurrency-1]");
        }
        if (options.output == OutputFormat::Csv) {
            throw std::invalid_argument("--contention reports table or json");
        }
    } else if (options.contention_lanes || options.contention_baseline_prefill_tok_s) {
        throw std::invalid_argument(
            "--contention-lanes and --contention-baseline require --contention");
    }
    if (options.sage_attn && options.kv_cache != KvCacheStorage::Nvfp4) {
        throw std::invalid_argument("--sage requires --kv-dtype nvfp4");
    }
    validate_sparse_attn_flags(options.kv_cache, options.sage_attn, options.keep_frac,
                               options.xattn_tau);
    validate_speculative_backend(options.spec_backend);
    if (options.spec_backend == SpeculativeBackend::None && options.draft_tokens != 0) {
        throw std::invalid_argument("--draft-tokens requires --spec dflash");
    }
    if (options.spec_backend == SpeculativeBackend::DFlash &&
        (options.draft_tokens == 0 || options.draft_tokens > kMaxDFlashDraftTokens)) {
        throw std::invalid_argument("--spec dflash requires --draft-tokens in [1,7]");
    }
    if (options.dflash_verify_width != 0 && options.spec_backend != SpeculativeBackend::DFlash) {
        throw std::invalid_argument("--dflash-verify-width requires --spec dflash");
    }
    if (options.dflash_verify_width != 0 && options.dflash_verify_width < 2) {
        throw std::invalid_argument("--dflash-verify-width must be in [2,16]");
    }
    if (options.proposal_head == ProposalHead::Optimized && options.draft_tokens == 0) {
        throw std::invalid_argument("--lm-head-draft requires --draft-tokens greater than zero");
    }
    if (options.adaptive_draft && options.draft_tokens == 0) {
        throw std::invalid_argument("--adaptive-draft requires --spec dflash and --draft-tokens");
    }
    return options;
}

std::vector<BenchTest> expand_tests(const BenchOptions& options) {
    std::vector<int> prompts = options.n_prompt;
    std::vector<int> gens    = options.n_gen;
    auto combined            = options.prompt_gen;
    if (prompts.empty() && gens.empty() && combined.empty()) {
        prompts.push_back(kDefaultNPrompt);
        gens.push_back(kDefaultNGen);
    }

    std::vector<BenchTest> tests;
    tests.reserve(prompts.size() + gens.size() + combined.size());
    for (const int p : prompts) {
        tests.push_back({TestKind::Prefill, p, 0, "pp" + std::to_string(p)});
    }
    for (const int g : gens) {
        tests.push_back({TestKind::Decode, 0, g, "tg" + std::to_string(g)});
    }
    for (const auto& [p, g] : combined) {
        tests.push_back(
            {TestKind::PrefillDecode, p, g, "pp" + std::to_string(p) + "+tg" + std::to_string(g)});
    }
    return tests;
}

std::uint32_t resolve_max_context(const std::vector<BenchTest>& tests,
                                  std::optional<std::uint32_t> override_max_context,
                                  const SpeculativeOptions& spec, bool use_cuda_graph) {
    std::uint32_t required = 0;
    std::string driver;
    bool has_decode = false;
    for (const BenchTest& test : tests) {
        const std::uint32_t candidate = test.required_context(spec);
        if (candidate > required) {
            required = candidate;
            driver   = test.label;
        }
        has_decode = has_decode || test.has_decode();
    }
    if (use_cuda_graph && has_decode) {
        const std::uint32_t candidate = decode_graph_prime_required_context(spec);
        if (candidate > required) {
            required = candidate;
            driver   = "decode graph prime";
        }
    }
    if (required == 0) { throw std::invalid_argument("no benchmark tests were selected"); }
    if (override_max_context && *override_max_context < required) {
        throw std::invalid_argument("--max-ctx " + std::to_string(*override_max_context) +
                                    " is too small; " + driver + " needs " +
                                    std::to_string(required));
    }
    return override_max_context.value_or(required);
}

std::uint32_t concurrent_kv_capacity_tokens(std::uint32_t max_context, std::uint32_t concurrency) {
    if (max_context == 0 || concurrency == 0) {
        throw std::invalid_argument("concurrent KV capacity requires max_context and concurrency");
    }
    const std::uint64_t pages =
        (static_cast<std::uint64_t>(max_context) + (kKvPageTokens - 1U)) / kKvPageTokens;
    const std::uint64_t tokens = pages * kKvPageTokens * concurrency;
    if (tokens > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("concurrent KV capacity exceeds uint32");
    }
    return static_cast<std::uint32_t>(tokens);
}

void validate_prompt_lengths(const std::vector<BenchTest>& tests, std::size_t corpus_tokens) {
    (void)tests;
    if (corpus_tokens < static_cast<std::size_t>(kDecodeSeedTokens)) {
        throw std::invalid_argument("corpus is too small to seed decode tests");
    }
}

std::vector<TokenId> load_corpus_ids(const std::string& path) {
    std::ifstream input(existing_read_path(path));
    if (!input) { throw std::runtime_error("failed to open corpus ids file: " + path); }
    std::vector<TokenId> ids;
    std::string word;
    while (input >> word) {
        const int parsed = parse_nonnegative(word, "corpus token id");
        ids.push_back(static_cast<TokenId>(parsed));
    }
    if (ids.empty()) { throw std::invalid_argument("corpus ids file is empty: " + path); }
    return ids;
}

std::vector<TokenId> prompt_slice(const std::vector<TokenId>& corpus, int n_prompt,
                                  std::size_t offset) {
    if (n_prompt <= 0 || corpus.empty()) {
        throw std::invalid_argument("invalid prompt slice length: " + std::to_string(n_prompt));
    }
    std::vector<TokenId> out(static_cast<std::size_t>(n_prompt));
    for (int i = 0; i < n_prompt; ++i) {
        out[static_cast<std::size_t>(i)] =
            corpus[(offset + static_cast<std::size_t>(i)) % corpus.size()];
    }
    return out;
}

std::string decode_path_name(bool use_cuda_graph, const SpeculativeOptions& spec) {
    std::string suffix = use_cuda_graph ? "cuda_graph" : "eager";
    if (spec.draft_tokens == 0) { return suffix; }
    return "dflash_" + suffix;
}

std::uint32_t decode_graph_prime_output_tokens(const SpeculativeOptions& spec) {
    return spec.draft_tokens == 0 ? 3 : 2 * (spec.draft_tokens + 1) + 1;
}

std::uint32_t decode_graph_prime_required_context(const SpeculativeOptions& spec) {
    const std::uint64_t outputs = decode_graph_prime_output_tokens(spec);
    return checked_context(outputs + (spec.draft_tokens == 0 ? 0 : 2ULL * spec.draft_tokens),
                           "decode graph prime context requirement");
}

std::string speculative_backend_name(SpeculativeBackend backend) {
    switch (backend) {
    case SpeculativeBackend::None:
        return "none";
    case SpeculativeBackend::Mtp:
        return "mtp";
    case SpeculativeBackend::DFlash:
        return "dflash";
    }
    return "none";
}

Stats compute_stats(const std::vector<double>& values) {
    Stats out;
    out.count = static_cast<int>(values.size());
    if (values.empty()) { return out; }
    for (const double value : values) { out.mean += value; }
    out.mean /= static_cast<double>(values.size());
    if (values.size() > 1) {
        for (const double value : values) { out.stddev += (value - out.mean) * (value - out.mean); }
        out.stddev = std::sqrt(out.stddev / static_cast<double>(values.size() - 1));
    }
    return out;
}

std::vector<double> prefill_tok_s_series(const TestResult& result) {
    std::vector<double> out;
    if (!result.test.has_prefill()) { return out; }
    for (const RepTiming& rep : result.reps) {
        const double seconds =
            result.test.kind == TestKind::Prefill ? rep.wave_seconds : rep.timings.prefill_seconds;
        if (seconds > 0.0) {
            out.push_back(static_cast<double>(result.test.n_prompt) * result.concurrency / seconds);
        }
    }
    return out;
}

std::vector<double> prefill_active_tok_s_series(const TestResult& result) {
    std::vector<double> out;
    if (!result.test.has_prefill()) { return out; }
    for (const RepTiming& rep : result.reps) {
        if (rep.timings.prefill_seconds > 0.0) {
            out.push_back(static_cast<double>(result.test.n_prompt) / rep.timings.prefill_seconds);
        }
    }
    return out;
}

std::vector<double> decode_output_tok_s_series(const TestResult& result) {
    std::vector<double> out;
    if (!result.test.has_decode()) { return out; }
    for (const RepTiming& rep : result.reps) {
        if (rep.timings.decode_seconds > 0.0) {
            out.push_back(static_cast<double>(result.test.n_gen) * result.concurrency /
                          rep.timings.decode_seconds);
        }
    }
    return out;
}

std::vector<double> decode_engine_tok_s_series(const TestResult& result) {
    std::vector<double> out;
    if (!result.test.has_decode()) { return out; }
    for (const RepTiming& rep : result.reps) {
        if (rep.timings.decode_seconds > 0.0) {
            out.push_back(static_cast<double>(decode_engine_tokens(result, rep)) /
                          rep.timings.decode_seconds);
        }
    }
    return out;
}

template <double GenerationTimings::* Field>
std::vector<double> timing_series(const TestResult& result) {
    std::vector<double> out;
    out.reserve(result.reps.size());
    for (const RepTiming& rep : result.reps) { out.push_back(rep.timings.*Field); }
    return out;
}

std::vector<double> prepare_time_series(const TestResult& result) {
    return timing_series<&GenerationTimings::prepare_seconds>(result);
}

std::vector<double> prefill_time_series(const TestResult& result) {
    return result.test.has_prefill() ? timing_series<&GenerationTimings::prefill_seconds>(result)
                                     : std::vector<double>{};
}

std::vector<double> decode_time_series(const TestResult& result) {
    return result.test.has_decode() ? timing_series<&GenerationTimings::decode_seconds>(result)
                                    : std::vector<double>{};
}

std::vector<double> total_time_series(const TestResult& result) {
    return timing_series<&GenerationTimings::total_seconds>(result);
}

std::vector<double> wave_time_series(const TestResult& result) {
    std::vector<double> out;
    out.reserve(result.reps.size());
    for (const RepTiming& rep : result.reps) { out.push_back(rep.wave_seconds); }
    return out;
}

std::string format_table(const BenchEnvironment& env, const std::vector<TestResult>& results) {
    std::ostringstream out;
    out << "ninfer_bench product throughput report\n"
        << "  target:     " << env.load.target << '\n'
        << "  weights:    " << env.load.weights_id << '\n'
        << "  gpu:        " << env.gpu_name << " (device " << env.device_id << ")\n"
        << "  cuda:       runtime " << env.cuda_runtime_version << ", driver "
        << env.cuda_driver_version << '\n'
        << "  artifact:   " << env.artifact_path << " (" << env.artifact_file_size_bytes
        << " bytes)\n"
        << "  load:       " << env.load.load_seconds << " s, upload " << env.load.upload_seconds
        << " s, read " << format_bytes(env.load.artifact_bytes_read) << ", H2D "
        << format_bytes(env.load.host_to_device_bytes) << ", staging peak "
        << format_bytes(env.load.peak_staging_bytes) << '\n'
        << "  memory:     weights " << format_bytes(env.memory.weights.capacity_bytes)
        << ", sequence " << format_bytes(env.memory.sequence.capacity_bytes) << ", workspace "
        << format_bytes(env.memory.workspace.capacity_bytes) << ", request transient "
        << format_bytes(env.memory.request_transient.capacity_bytes) << ", graph allowance "
        << format_bytes(env.memory.cuda_graph_allowance_bytes) << ", KV payload "
        << format_bytes(env.memory.kv_payload_bytes) << '\n'
        << "  corpus:     " << env.corpus_path << " (" << env.corpus_tokens << " tokens)\n"
        << "  config:     max_context=" << env.max_context << " prefill_chunk=" << env.prefill_chunk
        << " mixed_forward=" << env.mixed_forward << "x" << env.mixed_forward_rounds
        << " mixed_forward_min_tokens=" << env.mixed_forward_min_tokens
        << " kv_cache=" << kv_cache_name(env.kv_cache) << " concurrency=" << env.concurrency
        << " spec=" << speculative_backend_name(env.speculative_backend)
        << " k=" << env.draft_tokens << " proposal_head=" << proposal_head_name(env.proposal_head)
        << " decode_path="
        << decode_path_name(env.use_cuda_graph,
                            SpeculativeOptions{env.speculative_backend, env.draft_tokens,
                                               env.proposal_head, env.dflash_verify_width})
        << " graph_prime="
        << (env.decode_graph_primed
                ? std::to_string(env.decode_graph_prime_output_tokens) + " outputs"
                : "n/a")
        << " repetitions=" << env.repetitions << " warmup=" << env.warmup << "\n\n";

    constexpr std::size_t cols                   = 10;
    const std::array<std::string, cols> headings = {
        "test",           "n_prompt",       "n_gen",    "prefill t/s",   "active pp t/s",
        "decode out t/s", "decode eng t/s", "spec acc", "spec round/fb", "work peak"};
    std::vector<std::array<std::string, cols>> rows;
    for (const TestResult& result : results) {
        const SpeculativeStats spec  = aggregate_speculative(result);
        const std::string acceptance = spec.drafted_tokens == 0
                                           ? "n/a"
                                           : number(static_cast<double>(spec.accepted_tokens) /
                                                    static_cast<double>(spec.drafted_tokens));
        const std::string rounds =
            spec.enabled ? std::to_string(spec.rounds) + "/" + std::to_string(spec.fallback_steps)
                         : "n/a";
        rows.push_back({result.test.label, std::to_string(result.test.n_prompt),
                        std::to_string(result.test.n_gen), rate_cell(prefill_tok_s_series(result)),
                        rate_cell(prefill_active_tok_s_series(result)),
                        rate_cell(decode_output_tok_s_series(result)),
                        rate_cell(decode_engine_tok_s_series(result)), acceptance, rounds,
                        format_bytes(result.workspace_peak_bytes)});
    }

    std::array<std::size_t, cols> widths{};
    for (std::size_t i = 0; i < cols; ++i) { widths[i] = headings[i].size(); }
    for (const auto& row : rows) {
        for (std::size_t i = 0; i < cols; ++i) { widths[i] = std::max(widths[i], row[i].size()); }
    }
    const auto print_row = [&](const auto& row) {
        for (std::size_t i = 0; i < cols; ++i) {
            if (i != 0) { out << "  "; }
            out << (i == 0 ? std::left : std::right) << std::setw(static_cast<int>(widths[i]))
                << row[i];
        }
        out << '\n';
    };
    print_row(headings);
    for (const auto& row : rows) { print_row(row); }
    return out.str();
}

std::string format_json(const BenchEnvironment& env, const std::string& command,
                        const std::vector<TestResult>& results) {
    std::ostringstream out;
    out << "{\n"
        << "  \"schema_version\": " << kSchemaVersion << ",\n"
        << "  \"artifact_type\": \"" << kArtifactType << "\",\n"
        << "  \"tool\": \"ninfer_bench\",\n"
        << "  \"command\": \"" << json_escape(command) << "\",\n"
        << "  \"environment\": {\"gpu_name\": \"" << json_escape(env.gpu_name)
        << "\", \"cuda_runtime_version\": \"" << json_escape(env.cuda_runtime_version)
        << "\", \"cuda_driver_version\": \"" << json_escape(env.cuda_driver_version)
        << "\", \"device_id\": " << env.device_id << "},\n"
        << "  \"artifact\": {\"path\": \"" << json_escape(env.artifact_path)
        << "\", \"file_size_bytes\": " << env.artifact_file_size_bytes << "},\n"
        << "  \"load\": {\n"
        << "    \"target\": \"" << json_escape(env.load.target) << "\",\n"
        << "    \"weights_id\": \"" << json_escape(env.load.weights_id) << "\",\n"
        << "    \"load_seconds\": " << number(env.load.load_seconds) << ",\n"
        << "    \"upload_seconds\": " << number(env.load.upload_seconds) << ",\n"
        << "    \"artifact_bytes_read\": " << env.load.artifact_bytes_read << ",\n"
        << "    \"host_to_device_bytes\": " << env.load.host_to_device_bytes << ",\n"
        << "    \"peak_staging_bytes\": " << env.load.peak_staging_bytes << ",\n"
        << "    \"tensor_count\": " << env.load.tensor_count << ",\n"
        << "    \"resource_count\": " << env.load.resource_count << "\n"
        << "  },\n"
        << "  \"memory\": {\n"
        << "    \"device\": " << env.memory.device << ",\n"
        << "    \"max_context\": " << env.memory.max_context << ",\n"
        << "    \"kv_capacity_mode\": \""
        << (env.memory.kv_capacity_mode == KvCapacityMode::Automatic ? "auto" : "explicit")
        << "\",\n"
        << "    \"kv_capacity\": " << env.memory.kv_capacity << ",\n"
        << "    \"kv_capacity_page_groups\": " << env.memory.kv_capacity_page_groups << ",\n"
        << "    \"kv_capacity_max_page_groups\": " << env.memory.kv_capacity_max_page_groups
        << ",\n"
        << "    \"kv_cache\": \"" << kv_cache_name(env.memory.kv_cache) << "\",\n";
    append_arena_json(out, "weights", env.memory.weights, "    ", true);
    append_arena_json(out, "sequence", env.memory.sequence, "    ", true);
    append_arena_json(out, "workspace", env.memory.workspace, "    ", true);
    append_arena_json(out, "request_transient", env.memory.request_transient, "    ", true);
    out << "    \"minimum_runtime_reservation_bytes\": "
        << env.memory.minimum_runtime_reservation_bytes << ",\n"
        << "    \"kv_capacity_increment_bytes\": " << env.memory.kv_capacity_increment_bytes
        << ",\n"
        << "    \"runtime_reservation_bytes\": " << env.memory.runtime_reservation_bytes << ",\n"
        << "    \"available_after_weights_bytes\": " << env.memory.available_after_weights_bytes
        << ",\n"
        << "    \"available_after_startup_bytes\": " << env.memory.available_after_startup_bytes
        << ",\n"
        << "    \"kv_capacity_headroom_bytes\": " << env.memory.kv_capacity_headroom_bytes << ",\n"
        << "    \"planned_slack_bytes\": " << env.memory.planned_slack_bytes << ",\n"
        << "    \"cuda_graph_allowance_bytes\": " << env.memory.cuda_graph_allowance_bytes << ",\n"
        << "    \"cuda_graph_observed_bytes\": " << env.memory.cuda_graph_observed_bytes << ",\n"
        << "    \"kv_payload_bytes\": " << env.memory.kv_payload_bytes << "\n"
        << "  },\n"
        << "  \"config\": {\n"
        << "    \"max_context\": " << env.max_context << ",\n"
        << "    \"prefill_chunk\": " << env.prefill_chunk << ",\n"
        << "    \"mixed_forward\": " << env.mixed_forward << ",\n"
        << "    \"mixed_forward_rounds\": " << env.mixed_forward_rounds << ",\n"
        << "    \"mixed_forward_min_tokens\": " << env.mixed_forward_min_tokens << ",\n"
        << "    \"kv_cache\": \"" << kv_cache_name(env.kv_cache) << "\",\n"
        << "    \"sage_attn\": " << (env.sage_attn ? "true" : "false") << ",\n"
        << "    \"keep_frac\": " << env.keep_frac << ",\n"
        << "    \"xattn_tau\": " << env.xattn_tau << ",\n"
        << "    \"concurrency\": " << env.concurrency << ",\n"
        << "    \"spec\": \"" << speculative_backend_name(env.speculative_backend) << "\",\n"
        << "    \"draft_tokens\": " << env.draft_tokens << ",\n"
        << "    \"dflash_verify_width\": " << env.dflash_verify_width << ",\n"
        << "    \"proposal_head\": \"" << proposal_head_name(env.proposal_head) << "\",\n"
        << "    \"use_cuda_graph\": " << (env.use_cuda_graph ? "true" : "false") << ",\n"
        << "    \"decode_path\": \""
        << decode_path_name(env.use_cuda_graph,
                            SpeculativeOptions{env.speculative_backend, env.draft_tokens,
                                               env.proposal_head, env.dflash_verify_width})
        << "\",\n"
        << "    \"decode_graph_prime\": {\"primed\": "
        << (env.decode_graph_primed ? "true" : "false")
        << ", \"output_tokens\": " << env.decode_graph_prime_output_tokens << "},\n"
        << "    \"repetitions\": " << env.repetitions << ",\n"
        << "    \"warmup\": " << env.warmup << ",\n"
        << "    \"corpus_path\": \"" << json_escape(env.corpus_path) << "\",\n"
        << "    \"corpus_tokens\": " << env.corpus_tokens << "\n"
        << "  },\n"
        << "  \"tests\": [\n";

    for (std::size_t i = 0; i < results.size(); ++i) {
        const TestResult& result = results[i];
        out << "    {\n"
            << "      \"label\": \"" << json_escape(result.test.label) << "\",\n"
            << "      \"kind\": \"" << kind_string(result.test.kind) << "\",\n"
            << "      \"n_prompt\": " << result.test.n_prompt << ",\n"
            << "      \"n_gen\": " << result.test.n_gen << ",\n"
            << "      \"requested_output_tokens\": " << result.test.requested_output_tokens()
            << ",\n";
        append_stat(out, "prefill_tok_s", prefill_tok_s_series(result), "      ");
        out << ",\n";
        append_stat(out, "prefill_active_tok_s", prefill_active_tok_s_series(result), "      ");
        out << ",\n";
        append_stat(out, "decode_output_tok_s", decode_output_tok_s_series(result), "      ");
        out << ",\n";
        append_stat(out, "decode_engine_tok_s", decode_engine_tok_s_series(result), "      ");
        out << ",\n";
        append_stat(out, "prepare_seconds", prepare_time_series(result), "      ");
        out << ",\n";
        append_stat(out, "prefill_seconds", prefill_time_series(result), "      ");
        out << ",\n";
        append_stat(out, "decode_seconds", decode_time_series(result), "      ");
        out << ",\n";
        append_stat(out, "total_seconds", total_time_series(result), "      ");
        out << ",\n";
        append_stat(out, "wave_seconds", wave_time_series(result), "      ");
        out << ",\n      \"workspace_peak_bytes\": " << result.workspace_peak_bytes
            << ",\n      \"workspace_allocator_peak_bytes\": "
            << result.workspace_allocator_peak_bytes << ",\n";
        append_speculative_json(out, aggregate_speculative(result), "      ");
        out << ",\n      \"reps\": [\n";
        for (std::size_t r = 0; r < result.reps.size(); ++r) {
            const RepTiming& rep = result.reps[r];
            out << "        {\n"
                << "          \"generated_output_tokens\": " << rep.generated_output_tokens << ",\n"
                << "          \"decode_output_tokens\": "
                << (result.test.has_decode() ? std::to_string(result.test.n_gen) : "null") << ",\n"
                << "          \"decode_engine_tokens\": "
                << (result.test.has_decode() ? std::to_string(decode_engine_tokens(result, rep))
                                             : "null")
                << ",\n"
                << "          \"wave_seconds\": " << number(rep.wave_seconds) << ",\n";
            append_timings_json(out, rep.timings, "          ");
            out << ",\n";
            append_speculative_json(out, rep.speculative, "          ");
            out << "\n        }" << (r + 1 == result.reps.size() ? "" : ",") << '\n';
        }
        out << "      ]\n    }" << (i + 1 == results.size() ? "" : ",") << '\n';
    }
    out << "  ]\n}\n";
    return out.str();
}

std::string format_csv(const BenchEnvironment& env, const std::vector<TestResult>& results) {
    std::ostringstream out;
    out << "label,kind,n_prompt,n_gen,target,weights_id,max_context,prefill_chunk,"
           "speculative_backend,draft_tokens,dflash_verify_width,proposal_head,decode_path,"
           "kv_cache,kv_payload_bytes,load_host_to_device_bytes,"
           "weights_capacity_bytes,sequence_capacity_bytes,workspace_capacity_bytes,"
           "request_transient_capacity_bytes,cuda_graph_allowance_bytes,"
           "workspace_peak_bytes,workspace_allocator_peak_bytes,"
           "spec_rounds,spec_fallback_steps,spec_acceptance_rate,"
           "repetitions,prefill_tok_s_mean,prefill_tok_s_stddev,prefill_active_tok_s_mean,"
           "prefill_active_tok_s_stddev,decode_output_tok_s_mean,"
           "decode_output_tok_s_stddev,decode_engine_tok_s_mean,decode_engine_tok_s_stddev,"
           "prepare_seconds_mean,prefill_seconds_mean,decode_seconds_mean,total_seconds_mean,"
           "wave_seconds_mean\n";
    const auto mean = [](const std::vector<double>& values) {
        return values.empty() ? std::string() : number(compute_stats(values).mean);
    };
    const auto stddev = [](const std::vector<double>& values) {
        return values.empty() ? std::string() : number(compute_stats(values).stddev);
    };
    for (const TestResult& result : results) {
        const SpeculativeStats spec  = aggregate_speculative(result);
        const std::string acceptance = spec.drafted_tokens == 0
                                           ? std::string()
                                           : number(static_cast<double>(spec.accepted_tokens) /
                                                    static_cast<double>(spec.drafted_tokens));
        out << result.test.label << ',' << kind_string(result.test.kind) << ','
            << result.test.n_prompt << ',' << result.test.n_gen << ',' << env.load.target << ','
            << env.load.weights_id << ',' << env.max_context << ',' << env.prefill_chunk << ','
            << speculative_backend_name(env.speculative_backend) << ',' << env.draft_tokens << ','
            << env.dflash_verify_width << ',' << proposal_head_name(env.proposal_head) << ','
            << decode_path_name(env.use_cuda_graph,
                                SpeculativeOptions{env.speculative_backend, env.draft_tokens,
                                                   env.proposal_head, env.dflash_verify_width})
            << ',' << kv_cache_name(env.kv_cache) << ',' << env.memory.kv_payload_bytes << ','
            << env.load.host_to_device_bytes << ',' << env.memory.weights.capacity_bytes << ','
            << env.memory.sequence.capacity_bytes << ',' << env.memory.workspace.capacity_bytes
            << ',' << env.memory.request_transient.capacity_bytes << ','
            << env.memory.cuda_graph_allowance_bytes << ',' << result.workspace_peak_bytes << ','
            << result.workspace_allocator_peak_bytes << ',' << spec.rounds << ','
            << spec.fallback_steps << ',' << acceptance << ',' << result.reps.size() << ','
            << mean(prefill_tok_s_series(result)) << ',' << stddev(prefill_tok_s_series(result))
            << ',' << mean(prefill_active_tok_s_series(result)) << ','
            << stddev(prefill_active_tok_s_series(result)) << ','
            << mean(decode_output_tok_s_series(result)) << ','
            << stddev(decode_output_tok_s_series(result)) << ','
            << mean(decode_engine_tok_s_series(result)) << ','
            << stddev(decode_engine_tok_s_series(result)) << ','
            << mean(prepare_time_series(result)) << ',' << mean(prefill_time_series(result)) << ','
            << mean(decode_time_series(result)) << ',' << mean(total_time_series(result)) << ','
            << mean(wave_time_series(result)) << '\n';
    }
    return out.str();
}

std::string json_escape(std::string_view value) {
    std::string out;
    for (const char c : value) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                std::ostringstream escaped;
                escaped << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(static_cast<unsigned char>(c));
                out += escaped.str();
            } else {
                out += c;
            }
        }
    }
    return out;
}

std::string kv_cache_name(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::BFloat16:
        return "bf16";
    case KvCacheStorage::Int8Group64:
        return "int8-group64";
    case KvCacheStorage::Nvfp4:
        return "nvfp4";
    }
    return "unknown";
}

std::string proposal_head_name(ProposalHead head) {
    switch (head) {
    case ProposalHead::Full:
        return "full";
    case ProposalHead::Optimized:
        return "optimized";
    }
    return "unknown";
}

std::uint64_t file_size_or_zero(const std::string& path) {
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    return error ? 0 : static_cast<std::uint64_t>(size);
}

double ContentionWindow::decode_tok_s() const noexcept {
    return seconds > 0.0 ? static_cast<double>(committed_decode_tokens) / seconds : 0.0;
}

double ContentionWindow::decode_rounds_s() const noexcept {
    return seconds > 0.0 ? static_cast<double>(decode_rounds) / seconds : 0.0;
}

double ContentionWindow::prefill_tok_s() const noexcept {
    return seconds > 0.0 ? static_cast<double>(computed_prefill_tokens) / seconds : 0.0;
}

double ContentionResult::decode_share() const noexcept {
    const double decode_only =
        0.5 * (decode_only_before.decode_rounds_s() + decode_only_after.decode_rounds_s());
    return decode_only > 0.0 ? contention.decode_rounds_s() / decode_only : 0.0;
}

namespace {

std::optional<double> contention_score(const ContentionResult& result,
                                       std::optional<double> baseline_prefill_tok_s) {
    if (!baseline_prefill_tok_s) { return std::nullopt; }
    return result.contention.prefill_tok_s() / *baseline_prefill_tok_s + result.decode_share();
}

void append_window_json(std::ostringstream& out, const char* name, const ContentionWindow& window,
                        bool trailing_comma) {
    out << "    \"" << name << "\": {\"seconds\": " << window.seconds
        << ", \"committed_decode_tokens\": " << window.committed_decode_tokens
        << ", \"decode_rounds\": " << window.decode_rounds
        << ", \"decode_row_rounds\": " << window.decode_row_rounds
        << ", \"computed_prefill_tokens\": " << window.computed_prefill_tokens
        << ", \"decode_tok_s\": " << window.decode_tok_s()
        << ", \"decode_rounds_s\": " << window.decode_rounds_s()
        << ", \"prefill_tok_s\": " << window.prefill_tok_s() << "}"
        << (trailing_comma ? ",\n" : "\n");
}

} // namespace

std::string format_contention_table(const BenchEnvironment& env, const ContentionResult& result,
                                    std::optional<double> baseline_prefill_tok_s) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(3);
    out << "ninfer_bench contention: " << env.gpu_name << ", C" << env.concurrency << ", "
        << speculative_backend_name(env.speculative_backend) << " k=" << env.draft_tokens
        << (env.adaptive_draft ? " adaptive" : "") << ", prefill_chunk=" << env.prefill_chunk
        << ", mixed_forward=" << env.mixed_forward << "x" << env.mixed_forward_rounds
        << " mixed_forward_min_tokens=" << env.mixed_forward_min_tokens << '\n'
        << "  " << result.prompts << " prompts of " << result.prompt_tokens << " tokens against "
        << result.lanes << " decode lanes of " << result.context_tokens << " context tokens\n";
    const auto line = [&](const char* name, const ContentionWindow& window) {
        out << "  " << std::left << std::setw(20) << name << std::right << std::setw(8)
            << window.seconds << " s  decode " << std::setw(9) << window.decode_tok_s()
            << " tok/s  " << std::setw(8) << window.decode_rounds_s() << " rounds/s  prefill "
            << std::setw(10) << window.prefill_tok_s() << " tok/s\n";
    };
    line("decode-only before", result.decode_only_before);
    line("contention", result.contention);
    line("decode-only after", result.decode_only_after);
    double ttft_sum = 0.0;
    double ttft_max = 0.0;
    for (const double ttft : result.ttft_seconds) {
        ttft_sum += ttft;
        ttft_max = std::max(ttft_max, ttft);
    }
    out << "  ttft mean " << ttft_sum / static_cast<double>(result.ttft_seconds.size())
        << " s, max " << ttft_max << " s\n"
        << "  decode share " << result.decode_share() << '\n';
    if (const auto score = contention_score(result, baseline_prefill_tok_s)) {
        out << "  score " << *score << " (baseline prefill " << baseline_prefill_tok_s.value()
            << " tok/s)\n";
    }
    return out.str();
}

std::string format_contention_json(const BenchEnvironment& env, const std::string& command,
                                   const ContentionResult& result,
                                   std::optional<double> baseline_prefill_tok_s) {
    std::ostringstream out;
    out << std::setprecision(9);
    out << "{\n"
        << "  \"artifact_type\": \"" << kArtifactType << "_contention\",\n"
        << "  \"schema_version\": " << kSchemaVersion << ",\n"
        << "  \"command\": \"" << json_escape(command) << "\",\n"
        << "  \"gpu\": \"" << json_escape(env.gpu_name) << "\",\n"
        << "  \"config\": {\"max_context\": " << env.max_context
        << ", \"prefill_chunk\": " << env.prefill_chunk
        << ", \"mixed_forward\": " << env.mixed_forward
        << ", \"mixed_forward_rounds\": " << env.mixed_forward_rounds
        << ", \"mixed_forward_min_tokens\": " << env.mixed_forward_min_tokens
        << ", \"concurrency\": " << env.concurrency << ", \"spec\": \""
        << speculative_backend_name(env.speculative_backend)
        << "\", \"draft_tokens\": " << env.draft_tokens
        << ", \"adaptive_draft\": " << (env.adaptive_draft ? "true" : "false")
        << ", \"kv_cache\": \"" << kv_cache_name(env.kv_cache) << "\"},\n"
        << "  \"contention\": {\n"
        << "    \"prompt_tokens\": " << result.prompt_tokens << ",\n"
        << "    \"prompts\": " << result.prompts << ",\n"
        << "    \"context_tokens\": " << result.context_tokens << ",\n"
        << "    \"lanes\": " << result.lanes << ",\n";
    append_window_json(out, "decode_only_before", result.decode_only_before, true);
    append_window_json(out, "contention_window", result.contention, true);
    append_window_json(out, "decode_only_after", result.decode_only_after, true);
    out << "    \"ttft_seconds\": [";
    for (std::size_t i = 0; i < result.ttft_seconds.size(); ++i) {
        out << (i == 0 ? "" : ", ") << result.ttft_seconds[i];
    }
    out << "],\n"
        << "    \"decode_share\": " << result.decode_share();
    if (const auto score = contention_score(result, baseline_prefill_tok_s)) {
        out << ",\n    \"baseline_prefill_tok_s\": " << baseline_prefill_tok_s.value()
            << ",\n    \"score\": " << *score;
    }
    out << "\n  }\n}\n";
    return out.str();
}

} // namespace ninfer::bench
