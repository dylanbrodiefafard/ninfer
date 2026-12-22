#include "options.h"
#include "core/expert_helper_pci.h"
#include "product/speculative_options.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace ninfer::cli {
namespace {

std::uint64_t parse_u64(const char* text, std::string_view label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument("invalid " + std::string(label) + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

std::uint32_t parse_u32(const char* text, std::string_view label, bool allow_zero = false) {
    const std::uint64_t value = parse_u64(text, label);
    if ((!allow_zero && value == 0) || value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<std::uint32_t>(value);
}

int parse_device(const char* text) {
    const std::uint64_t value = parse_u64(text, "device");
    if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid device: ") + text);
    }
    return static_cast<int>(value);
}

float parse_float(const char* text, std::string_view label, float minimum, float maximum) {
    errno              = 0;
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !std::isfinite(value) ||
        value < static_cast<double>(minimum) || value > static_cast<double>(maximum)) {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<float>(value);
}

KvCacheStorage parse_kv_cache(std::string_view text) {
    if (text == "bf16") { return KvCacheStorage::BFloat16; }
    if (text == "int8") { return KvCacheStorage::Int8Group64; }
    if (text == "nvfp4") { return KvCacheStorage::Nvfp4; }
    throw std::invalid_argument("invalid kv-dtype: " + std::string(text));
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    return KvCapacityPolicy::explicit_capacity(parse_u32(text, "kv-capacity"));
}

std::size_t parse_kv_ram_capacity_bytes(const char* text) {
    if (text == nullptr || std::string_view(text) == "off") { return 0; }
    const std::uint64_t mib = parse_u64(text, "kv-ram-capacity");
    if (mib == 0) {
        throw std::invalid_argument("--kv-ram-capacity must be off or a positive MiB integer");
    }
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    if (mib > std::numeric_limits<std::uint64_t>::max() / kMiB) {
        throw std::invalid_argument("--kv-ram-capacity overflows 64-bit bytes");
    }
    const std::uint64_t bytes = mib * kMiB;
    if (bytes > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("--kv-ram-capacity overflows size_t");
    }
    return static_cast<std::size_t>(bytes);
}

// --ngram-ram-capacity off|N: N MiB as 64-bit bytes, overflow-checked.
std::uint64_t parse_ngram_ram_capacity_bytes(const char* text) {
    if (text == nullptr || std::string_view(text) == "off") { return 0; }
    const std::uint64_t mib = parse_u64(text, "ngram-ram-capacity");
    if (mib == 0) {
        throw std::invalid_argument("--ngram-ram-capacity must be off or a positive MiB integer");
    }
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    if (mib > std::numeric_limits<std::uint64_t>::max() / kMiB) {
        throw std::invalid_argument("--ngram-ram-capacity overflows 64-bit bytes");
    }
    return mib * kMiB;
}

std::size_t parse_kv_disk_capacity_bytes(const char* text) {
    if (text == nullptr || std::string_view(text) == "off") { return 0; }
    const std::uint64_t mib = parse_u64(text, "kv-disk-capacity");
    if (mib == 0) {
        throw std::invalid_argument("--kv-disk-capacity must be off or a positive MiB integer");
    }
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    if (mib > std::numeric_limits<std::uint64_t>::max() / kMiB) {
        throw std::invalid_argument("--kv-disk-capacity overflows 64-bit bytes");
    }
    const std::uint64_t bytes = mib * kMiB;
    if (bytes > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("--kv-disk-capacity overflows size_t");
    }
    return static_cast<std::size_t>(bytes);
}

KvDiskCompress parse_kv_disk_compress(const char* text) {
    if (text == nullptr || std::string_view(text) == "off") { return KvDiskCompress::Off; }
    if (std::string_view(text) == "zstd") { return KvDiskCompress::Zstd; }
    throw std::invalid_argument("--kv-disk-compress must be off or zstd");
}

ReasoningEffort parse_reasoning_effort(std::string_view text) {
    if (text == "low") { return ReasoningEffort::Low; }
    if (text == "medium") { return ReasoningEffort::Medium; }
    if (text == "high") { return ReasoningEffort::High; }
    if (text == "xhigh") { return ReasoningEffort::XHigh; }
    if (text == "max") { return ReasoningEffort::Max; }
    throw std::invalid_argument("invalid reasoning-effort: " + std::string(text));
}

} // namespace

std::string usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.ninfer> (--prompt <text>|--messages <messages.json>)\n"
           "       [--max-context N] [--kv-capacity N|auto] [--kv-capacity-headroom MiB]\n"
           "       [--kv-idle-timeout SECONDS] (Flash-Next RAM tier: default 30; 0 disables)\n"
           "       [--kv-idle-headroom TOKENS] (Flash-Next idle expiry: default 200000)\n"
           "       [--kv-ram-capacity off|N] [--kv-ram-system-prompts N] [--kv-disk-capacity "
           "off|N] [--kv-disk-location PATH]\n"
           "       [--kv-disk-compress off|zstd] [--prefill-chunk N] [--max-new N]\n"
           "       [--device N]\n"
           "       [--kv-dtype bf16|int8|nvfp4] [--sage] [--keep-frac F] [--xattn-tau F]\n"
           "       [--spec none|dflash|dspark --draft-tokens N]\n"
           "       [--adaptive-draft] [--dflash-verify-width N] [--lm-head-draft]\n"
           "       [--dflash-p-less-draft-temperature T]\n"
           "       [--temperature F] [--top-p F] [--top-k N] [--min-p F]\n"
           "       [--presence-penalty F] [--frequency-penalty F] [--seed N] [--greedy]\n"
           "       [--no-p-less-sampling]\n"
           "       [--stop-token-id N]... [--stop <text>]... [--reasoning-stop <text>]...\n"
           "       [--json-object|--json-schema FILE|--grammar FILE]\n"
           "       [--raw-output] [--print-token-ids] [--no-thinking] [--thinking-token-budget N]\n"
           "       [--reasoning-effort low|medium|high|xhigh|max]\n"
           "       [--vision] [--no-cuda-graph] [--capture-context-checkpoint]\n"
           "       [--context-checkpoints off|on|a,b,c]\n"
           "       [--ngram-table PATH] [--ngram-ram-capacity off|N]\n"
           "       [--qsa-select-budget 512|1024|2048]\n"
           "       [--expert-prefill-activation a8|a16] [--prefill-mode full|replay]\n"
           "       [--expert-route-profile PATH] [--speculation-log PATH]\n"
           "       [--expert-helper-pci DOMAIN:BUS:DEVICE.FUNCTION]...\n"
           "       [--expert-helper-roles auto|ordered] [--expert-primary-pins "
           "auto|none|FILE]\n"
           "       [--expert-placement-counts SHA256:FILE]\n"
           "       [--expert-pair-split "
           "ranked|layer-balanced] [--expert-helper-margin MIB]\n"
           "       [--expert-flex-mirrors] [--expert-profile cal1|code|decomp]\n"
           "       [--expert-residency static|adaptive] [--expert-residency-half-life LOOKUPS]\n"
           "       [--expert-residency-hysteresis RATIO] [--expert-residency-gen5-rate N]\n"
           "       [--expert-residency-x4-rate N] [--expert-residency-gate on|off]\n"
           "\n"
           "Streams answer content to stdout and reasoning plus diagnostics to stderr.\n"
           "Structured message content accepts text, image/image_url, and video/video_url parts;\n"
           "media sources may be local paths, HTTP(S) URLs, or base64 data URIs.\n"
           "--vision enables image/video input and loads the fixed Vision GPU allocations.\n"
           "Omitting --spec enables adaptive DFlash K7 with the optimized head when the artifact\n"
           "contains the Qwen3.8 NVFP4 DFlash2 companion, or adaptive DSpark with a K5 ceiling\n"
           "when DeepSeek contains its dspark/ companion; otherwise speculation stays off.\n"
           "--adaptive-draft with DSpark selects K0 through the draft-token ceiling online,\n"
           "using batch round times and predicted acceptance.\n"
           "--spec none disables speculation. MTP execution is disabled.\n"
           "--kv-capacity defaults to auto. On qwen3.8-27b it uses free GPU memory except\n"
           "--kv-capacity-headroom MiB (default " +
           std::to_string(kDefaultKvCapacityHeadroomBytes / (1024ULL * 1024ULL)) +
           "); raise it when other processes, such as a desktop, share the GPU.\n"
           "--kv-ram-capacity sets pinned host prefix/live-state capacity in MiB (default off).\n"
           "Enabling RAM reserves output in windows of at most 8192 tokens.\n"
           "--kv-ram-system-prompts N retains up to N system prefixes in that budget (default 0).\n"
           "--kv-disk-capacity sets SSD KV prefix-cache pack-file capacity in MiB (default "
           "off).\n"
           "--kv-disk-location is required iff --kv-disk-capacity is enabled.\n"
           "--kv-disk-compress applies zstd-1 to new GDN/hidden/cyclic writes (default off).\n"
           "--context-checkpoints defaults to off (no automatic prefill ladder); on selects marks\n"
           "24576,36864,53248,77824,102400,151552 and a comma list sets custom marks (both\n"
           "require DFlash). Turn-rollback checkpoints do not depend on the ladder.\n"
           "--capture-context-checkpoint pins the current resume frontier on an exact-hit "
           "(no-op on a fresh one-shot run).\n"
           "P-less sampling is enabled by default and uses temperature (default 1.5) and seed "
           "only; top-p, top-k, min-p, and penalties are ignored.\n"
           "--no-p-less-sampling opts into the registered production sampler.\n"
           "--expert-flex-mirrors lets DeepSeek prototype primary expert mirrors in wholly\n"
           "unreserved KV extents. Requires static expert helpers or an adaptive pair; off by\n"
           "default.\n"
           "--expert-helper-pci selects one gfx1201 expert helper for Flash-Next or\n"
           "DeepSeek-V4.1-Flash decode and prefill. Requires NINFER_ENABLE_HIP_EXPERT_HELPER=ON;\n"
           "experimental. A second distinct address resolves the hot and cold roles\n"
           "(--expert-helper-roles auto ranks the PCIe paths; ordered makes the first address\n"
           "hot). Flash-Next refuses two-helper execution; DeepSeek checks its link classes\n"
           "before allocating device state and runs the unqualified pair.\n"
           "--expert-pair-split layer-balanced divides every layer's helper records between\n"
           "DeepSeek's two static helpers by expected busy time; ranked (default) keeps\n"
           "contiguous hit-ranked bands.\n"
           "--expert-helper-margin MIB leaves that much of each of these helpers' record\n"
           "budget unallocated (64 to 512, default 512).\n"
           "--expert-primary-pins auto|none|FILE keeps DeepSeek decomp records on the\n"
           "5090; FILE lists layer:source lines, and auto (default) pins the source MXFP4\n"
           "records of packs without per-record codecs.\n"
           "--expert-placement-counts SHA256:FILE places DeepSeek decomp records by\n"
           "the file's layer:source count lines, one for each expert of the pack,\n"
           "instead of the compiled route counts.\n"
           "--expert-residency adaptive moves expert records while serving; static (default)\n"
           "keeps the startup placement. Adaptive requires the HIP-enabled build. Flash-Next\n"
           "requires --expert-helper-pci; DeepSeek exchanges host records with either card and\n"
           "also supports the 5090 alone. --expert-residency-* tune adaptive movement.\n"
           "--expert-route-profile PATH (Flash-Next and DeepSeek) writes timestamped per-start\n"
           "cumulative decode route snapshots (one file each) beside PATH every five minutes and\n"
           "at clean shutdown.\n"
           "--speculation-log PATH appends numeric Flash-Next DFlash2 or DeepSeek DSpark\n"
           "statistics as JSONL.\n"
           "deepseek-v4.1-flash/gsq-rco-coder requires --ngram-table (its Engram tier file) and\n"
           "accepts --ngram-ram-capacity off|N (the tier's hot rows; default 4096 MiB).\n"
           "--prefill-mode replay (DeepSeek only; default full) runs prompts longer than 128\n"
           "tokens as decoder bounded replay: layers 20..39 run only over the last 128 prompt\n"
           "tokens, with sliding windows truncated at the first of them; experimental,\n"
           "approximate and about half the prefill work of a long prompt. Supports zero or two\n"
           "expert helpers; one helper is unsupported.\n"
           "DeepSeek --max-context is at most 1048576 and --kv-capacity is at most 3000000\n"
           "tokens. Auto reserves one max context rounded up to 64-token pages.\n"
           "qwen3.8-flash-next requires --ngram-table (its 8-bit n-gram table file) and accepts\n"
           "--ngram-ram-capacity off|N (N MiB of unlocked host RAM for a scale-ranked subset of\n"
           "the table's rows, loaded at startup; default off),\n"
           "--qsa-select-budget (QSA blocks per query, default 512) and\n"
           "--expert-prefill-activation (routed-expert prefill activations: a8, the default, uses\n"
           "E4M3 rows with FP32 scales; a16 keeps BF16; decode is always BF16). A DFlash2 "
           "companion\n"
           "enables adaptive drafting up to K3 (K5 with --expert-helper-pci) with the full shared\n"
           "head;\n"
           "--spec dflash --draft-tokens K\n"
           "fixes K in 0..7; --spec none disables it. RAM/disk KV tiers are supported. It rejects "
           "--lm-head-draft, --dflash-verify-width, context "
           "checkpoints,\n"
           "--vision, --kv-dtype int8, --sage,\n"
           "--keep-frac, --xattn-tau and --no-cuda-graph. --kv-capacity auto reserves\n"
           "--max-context tokens of QSA state; the expert cache takes the remaining GPU memory.\n";
}

Options parse_options(int argc, char** argv) {
    Options options;
    if (argc >= 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        options.help_requested = true;
        return options;
    }
    if (argc < 2) { throw std::invalid_argument(".ninfer model path is required"); }
    options.artifact_path = argv[1];
    std::optional<std::uint64_t> kv_capacity_headroom_mib;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto value = [&](std::string_view flag) -> const char* {
            if (++i >= argc) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
            return argv[i];
        };

        if (arg == "--prompt") {
            options.prompt = value(arg);
        } else if (arg == "--messages") {
            options.messages_path = value(arg);
        } else if (arg == "--json-object") {
            options.json_object = true;
        } else if (arg == "--json-schema") {
            options.json_schema_path = value(arg);
        } else if (arg == "--grammar") {
            options.grammar_path = value(arg);
        } else if (arg == "--max-new") {
            options.max_new = parse_u32(value(arg), "max-new");
        } else if (arg == "--max-context") {
            options.max_context = parse_u32(value(arg), "max-context");
        } else if (arg == "--kv-capacity") {
            options.kv_capacity = parse_kv_capacity(value(arg));
        } else if (arg == "--kv-capacity-headroom") {
            kv_capacity_headroom_mib = parse_u64(value(arg), "kv-capacity-headroom");
        } else if (arg == "--kv-idle-timeout") {
            options.kv_idle_timeout = parse_u32(value(arg), "kv-idle-timeout", true);
        } else if (arg == "--kv-idle-headroom") {
            options.kv_idle_headroom = parse_u32(value(arg), "kv-idle-headroom", true);
        } else if (arg == "--kv-ram-capacity") {
            options.kv_ram_capacity_bytes = parse_kv_ram_capacity_bytes(value(arg));
        } else if (arg == "--kv-ram-system-prompts") {
            options.kv_ram_system_prompts = parse_u32(value(arg), "kv-ram-system-prompts", true);
        } else if (arg == "--kv-disk-capacity") {
            options.kv_disk_capacity_bytes = parse_kv_disk_capacity_bytes(value(arg));
        } else if (arg == "--kv-disk-location") {
            options.kv_disk_location = value(arg);
        } else if (arg == "--kv-disk-compress") {
            options.kv_disk_compress = parse_kv_disk_compress(value(arg));
        } else if (arg == "--prefill-chunk") {
            options.prefill_chunk = parse_u32(value(arg), "prefill-chunk");
        } else if (arg == "--device") {
            options.device = parse_device(value(arg));
        } else if (arg == "--kv-dtype") {
            options.kv_cache = parse_kv_cache(value(arg));
        } else if (arg == "--sage") {
            options.sage_attn = true;
        } else if (arg == "--keep-frac") {
            options.keep_frac = parse_unit_interval_flag(value(arg), "--keep-frac");
        } else if (arg == "--xattn-tau") {
            options.xattn_tau = parse_unit_interval_flag(value(arg), "--xattn-tau");
        } else if (arg == "--spec") {
            options.speculative_selection = product::SpeculativeSelection::Explicit;
            options.speculative.backend   = product::parse_speculative_backend(value(arg));
        } else if (arg == "--draft-tokens") {
            options.speculative.draft_tokens = parse_u32(value(arg), "draft-tokens");
        } else if (arg == "--adaptive-draft") {
            options.speculative.adaptive_draft = true;
        } else if (arg == "--dflash-verify-width") {
            options.speculative.dflash_verify_width = parse_u32(value(arg), "dflash-verify-width");
        } else if (arg == "--dflash-p-less-draft-temperature") {
            options.speculative.dflash_p_less_draft_temperature =
                parse_float(value(arg), "dflash-p-less-draft-temperature", 0.0F, 2.0F);
        } else if (arg == "--lm-head-draft") {
            options.speculative.proposal_head = ProposalHead::Optimized;
        } else if (arg == "--thinking-token-budget") {
            options.thinking_token_budget = parse_u32(value(arg), "thinking-token-budget");
        } else if (arg == "--raw-output") {
            options.raw_output = true;
        } else if (arg == "--print-token-ids") {
            options.print_token_ids = true;
        } else if (arg == "--no-thinking") {
            options.enable_thinking = false;
        } else if (arg == "--reasoning-effort") {
            options.reasoning_effort = parse_reasoning_effort(value(arg));
        } else if (arg == "--vision") {
            options.enable_vision = true;
        } else if (arg == "--no-cuda-graph") {
            options.use_cuda_graph = false;
        } else if (arg == "--capture-context-checkpoint") {
            options.capture_context_checkpoint = true;
        } else if (arg == "--context-checkpoints") {
            options.context_checkpoint_marks = parse_context_checkpoint_marks_flag(value(arg));
        } else if (arg == "--expert-helper-pci") {
            append_helper_pci(options.expert_helper_pcis, value(arg));
        } else if (arg == "--expert-helper-roles") {
            options.expert_helper_roles = parse_expert_helper_roles_flag(value(arg));
        } else if (arg == "--expert-profile") {
            options.expert_profile = value(arg);
            if (options.expert_profile != "cal1" && options.expert_profile != "code" &&
                options.expert_profile != "decomp") {
                throw std::invalid_argument("--expert-profile must be cal1, code or decomp");
            }
        } else if (arg == "--expert-pair-split") {
            options.expert_pair_split = parse_expert_pair_split_flag(value(arg));
        } else if (arg == "--expert-helper-margin") {
            options.expert_helper_margin_mib = parse_expert_helper_margin_flag(value(arg));
        } else if (arg == "--expert-primary-pins") {
            options.expert_primary_pins = value(arg);
        } else if (arg == "--expert-placement-counts") {
            options.expert_placement_counts = value(arg);
        } else if (arg == "--expert-flex-mirrors") {
            options.expert_flex_mirrors = true;
        } else if (is_expert_residency_flag(arg)) {
            parse_expert_residency_flag(options.expert_residency, arg, value(arg));
        } else if (arg == "--speculation-log") {
            options.speculation_log_path = value(arg);
            if (options.speculation_log_path.empty()) {
                throw std::invalid_argument("--speculation-log must not be empty");
            }
        } else if (arg == "--expert-route-profile") {
            options.expert_route_profile_path = value(arg);
            if (options.expert_route_profile_path.empty()) {
                throw std::invalid_argument("--expert-route-profile must not be empty");
            }
        } else if (arg == "--ngram-table") {
            options.ngram_table_path = value(arg);
            if (options.ngram_table_path.empty()) {
                throw std::invalid_argument("--ngram-table must not be empty");
            }
        } else if (arg == "--ngram-ram-capacity") {
            options.ngram_ram_capacity_bytes = parse_ngram_ram_capacity_bytes(value(arg));
        } else if (arg == "--qsa-select-budget") {
            options.qsa_select_budget = parse_qsa_select_budget_flag(value(arg));
        } else if (arg == "--expert-prefill-activation") {
            options.expert_prefill_activation = parse_expert_prefill_activation_flag(value(arg));
        } else if (arg == "--prefill-mode") {
            options.prefill_mode = parse_prefill_mode_flag(value(arg));
        } else if (arg == "--stop-token-id") {
            const std::uint32_t token = parse_u32(value(arg), "stop-token-id", true);
            if (token > static_cast<std::uint32_t>(std::numeric_limits<TokenId>::max())) {
                throw std::invalid_argument("--stop-token-id exceeds the token domain");
            }
            options.stop_token_ids.push_back(static_cast<TokenId>(token));
        } else if (arg == "--stop" || arg == "--reasoning-stop") {
            std::string text = value(arg);
            if (text.empty()) {
                throw std::invalid_argument(std::string(arg) + " must not be empty");
            }
            options.stop_strings.push_back(StopString{
                .text    = std::move(text),
                .channel = arg == "--stop" ? OutputChannel::Content : OutputChannel::Reasoning,
            });
        } else if (arg == "--temperature") {
            options.sampling.temperature = parse_float(value(arg), "temperature", 0.0F, 2.0F);
        } else if (arg == "--top-p") {
            options.sampling.top_p = parse_float(value(arg), "top-p", 0.0F, 1.0F);
        } else if (arg == "--top-k") {
            const std::uint32_t top_k = parse_u32(value(arg), "top-k", true);
            if (top_k > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
                throw std::invalid_argument("--top-k exceeds INT32_MAX");
            }
            options.sampling.top_k = static_cast<std::int32_t>(top_k);
        } else if (arg == "--min-p") {
            options.sampling.min_p = parse_float(value(arg), "min-p", 0.0F, 1.0F);
        } else if (arg == "--presence-penalty") {
            options.sampling.presence_penalty =
                parse_float(value(arg), "presence-penalty", -2.0F, 2.0F);
        } else if (arg == "--frequency-penalty") {
            options.sampling.frequency_penalty =
                parse_float(value(arg), "frequency-penalty", -2.0F, 2.0F);
        } else if (arg == "--seed") {
            options.sampling.seed = parse_u64(value(arg), "seed");
        } else if (arg == "--greedy") {
            options.greedy = true;
        } else if (arg == "--no-p-less-sampling") {
            options.sampling.p_less = false;
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }

    if (kv_capacity_headroom_mib) {
        if (options.kv_capacity.mode != KvCapacityMode::Automatic) {
            throw std::invalid_argument("--kv-capacity-headroom requires --kv-capacity auto");
        }
        constexpr std::uint64_t mib = 1024ULL * 1024ULL;
        if (*kv_capacity_headroom_mib > std::numeric_limits<std::size_t>::max() / mib) {
            throw std::invalid_argument("--kv-capacity-headroom is too large");
        }
        options.kv_capacity.automatic_headroom_bytes =
            static_cast<std::size_t>(*kv_capacity_headroom_mib * mib);
    }

    if (static_cast<int>(options.json_object) +
            static_cast<int>(!options.json_schema_path.empty()) +
            static_cast<int>(!options.grammar_path.empty()) >
        1) {
        throw std::invalid_argument("select only one of --json-object, --json-schema or --grammar");
    }
    const bool has_prompt   = !options.prompt.empty();
    const bool has_messages = !options.messages_path.empty();
    if (has_prompt == has_messages) {
        throw std::invalid_argument("pass exactly one of --prompt or --messages");
    }
    if (options.prefill_chunk % 128 != 0) {
        throw std::invalid_argument("--prefill-chunk must be a multiple of 128");
    }
    if (options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-context");
    }
    validate_kv_system_prompt_options(options.kv_ram_capacity_bytes, options.kv_ram_system_prompts);
    validate_kv_disk_options(options.kv_ram_capacity_bytes, options.kv_disk_capacity_bytes,
                             options.kv_disk_location);
    if (options.sage_attn && options.kv_cache != KvCacheStorage::Nvfp4) {
        throw std::invalid_argument("--sage requires --kv-dtype nvfp4");
    }
    validate_sparse_attn_flags(options.kv_cache, options.sage_attn, options.keep_frac,
                               options.xattn_tau);
    product::validate_speculative_cli_options(options.speculative);
    if (options.thinking_token_budget && (!options.enable_thinking || options.raw_output)) {
        throw std::invalid_argument("--thinking-token-budget requires thinking and parsed output");
    }
    if (!options.enable_thinking && options.reasoning_effort) {
        throw std::invalid_argument("--reasoning-effort cannot be combined with --no-thinking");
    }
    if (options.greedy) { options.sampling.temperature = 0.0F; }
    return options;
}

} // namespace ninfer::cli
