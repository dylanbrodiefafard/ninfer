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
    if (text == "fp8") { return KvCacheStorage::Fp8; }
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

// --expert-ram-capacity all|N: N MiB as 64-bit bytes, overflow-checked; all pins every routed
// record the VRAM slots do not hold.
std::optional<std::uint64_t> parse_expert_ram_capacity_bytes(const char* text) {
    if (text == nullptr || std::string_view(text) == "all") { return std::nullopt; }
    const std::uint64_t mib = parse_u64(text, "expert-ram-capacity");
    if (mib == 0) {
        throw std::invalid_argument("--expert-ram-capacity must be all or a positive MiB integer");
    }
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    if (mib > std::numeric_limits<std::uint64_t>::max() / kMiB) {
        throw std::invalid_argument("--expert-ram-capacity overflows 64-bit bytes");
    }
    return mib * kMiB;
}

// --expert-mirrors ram|any: whether any expert of the helper can have a mirror on the primary.
bool parse_expert_mirrors(std::string_view text) {
    if (text != "ram" && text != "any") {
        throw std::invalid_argument("--expert-mirrors must be ram or any");
    }
    return text == "any";
}

// --output-head bf16|mxfp8-rescore: how a speculative round computes its logits.
OutputHead parse_output_head(std::string_view text) {
    if (text == "bf16") { return OutputHead::Bf16; }
    if (text == "mxfp8-rescore") { return OutputHead::Mxfp8Rescore; }
    throw std::invalid_argument("--output-head must be bf16 or mxfp8-rescore");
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
           "       [--kv-idle-timeout SECONDS] (paged-Program RAM tier: default 30; 0 disables)\n"
           "       [--kv-idle-headroom TOKENS] (paged-Program idle expiry: default 200000)\n"
           "       [--kv-idle-timeout-tool SECONDS] [--kv-expert-floor TOKENS] "
           "[--kv-idle-floor-timeout SECONDS]\n"
           "       (mistral5-nano with an expert helper: defaults 60, 522240 and 15)\n"
           "       [--kv-ram-capacity off|N] [--kv-ram-system-prompts N] [--kv-disk-capacity "
           "off|N] [--kv-disk-location PATH]\n"
           "       [--kv-disk-compress off|zstd] [--prefill-chunk N] [--max-new N]\n"
           "       [--device N]\n"
           "       [--kv-dtype bf16|int8|nvfp4|fp8] [--sage] [--keep-frac F] [--xattn-tau F]\n"
           "       [--spec none|dflash|mtp --draft-tokens N]\n"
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
           "       [--ngram-table PATH] [--ngram-ram-capacity off|N] [--expert-ram-capacity "
           "all|N]\n"
           "       [--qsa-select-budget 512|1024|2048]\n"
           "       [--expert-prefill-activation a8|a16]\n"
           "       [--expert-route-profile PATH] [--speculation-log PATH]\n"
           "       [--expert-helper-pci DOMAIN:BUS:DEVICE.FUNCTION] [--expert-counts PATH]\n"
           "       [--expert-helper-dispatch serial|paired]\n"
           "       [--expert-helper-return serial|concurrent[:W]] [--routed-prepare "
           "host|published]\n"
           "       [--expert-mirrors ram|any] [--output-head bf16|mxfp8-rescore]\n"
           "       [--expert-counts-history PATH]\n"
           "       [--expert-residency static|adaptive] [--expert-residency-half-life LOOKUPS]\n"
           "       [--expert-residency-hysteresis RATIO] [--expert-residency-gen5-rate N]\n"
           "       [--expert-residency-x4-rate N] [--expert-residency-gate on|off]\n"
           "\n"
           "Streams answer content to stdout and reasoning plus diagnostics to stderr.\n"
           "Structured message content accepts text, image/image_url, and video/video_url parts;\n"
           "media sources may be local paths, HTTP(S) URLs, or base64 data URIs.\n"
           "--vision enables image/video input and loads the fixed Vision GPU allocations.\n"
           "Omitting --spec enables adaptive DFlash K7 with the optimized head when the artifact\n"
           "contains the Qwen3.8 NVFP4 DFlash2 companion, and adaptive DFlash with a K3 ceiling\n"
           "for the Flash-Next and Qwen4-35B-A3B companions, and mistral5-nano's MTP head,\n"
           "adaptive with a K3 ceiling; otherwise speculation stays off. --spec none disables\n"
           "speculation. --spec mtp is mistral5-nano's only drafter; other targets reject it.\n"
           "--kv-capacity defaults to auto and sizes the KV pool from all free GPU memory except\n"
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
           "P-less sampling is enabled by default and uses temperature (default: the model's "
           "registered p-less temperature, reported as sampling) and seed only; top-p, top-k, "
           "min-p, and penalties are ignored.\n"
           "--no-p-less-sampling opts into the registered production sampler.\n"
           "--expert-helper-pci selects a gfx1201 expert helper for Flash-Next or\n"
           "mistral5-nano decode and prefill. Repeat once for a second helper on mistral5-nano.\n"
           "Requires NINFER_ENABLE_HIP_EXPERT_HELPER=ON; "
           "experimental.\n"
           "--expert-helper-dispatch selects Nano decode/verify sends with exactly two helpers\n"
           "(default: serial; prefill is unchanged).\n"
           "--routed-prepare selects Nano host preparation (default) or the published table "
           "without a host tail\n"
           "--expert-helper-return selects Nano decode/verify returns with exactly two helpers\n"
           "(default: serial). Concurrent starts at packed width W (1-48, default 33).\n"
           "--expert-residency adaptive (with --expert-helper-pci) moves expert records between\n"
           "the 5090, the helper and host RAM while serving; static (default) keeps the startup\n"
           "placement. The --expert-residency-* parameters tune adaptive movement.\n"
           "--expert-route-profile PATH is Qwen4 family only: writes a timestamped per-start\n"
           "cumulative decode route snapshots (one file each) beside PATH every five minutes and "
           "at\n"
           "clean shutdown.\n"
           "--speculation-log PATH appends numeric speculative-round statistics as JSONL\n"
           "(Qwen4-family DFlash2, mistral5-nano MTP).\n"
           "qwen3.8-flash-next and qwen4-35b-a3b require --ngram-table (the 8-bit n-gram table\n"
           "file) and accept\n"
           "--ngram-ram-capacity off|N (N MiB of unlocked host RAM for a scale-ranked subset of\n"
           "the table's rows, loaded at startup; default off),\n"
           "--qsa-select-budget (QSA blocks per query, default 512) and\n"
           "--expert-prefill-activation (routed-expert prefill activations: a8, the default, uses\n"
           "E4M3 rows with FP32 scales; a16 keeps BF16; decode is always BF16). A DFlash2 "
           "companion\n"
           "enables adaptive drafting with the full shared head: Flash-Next alone uses a\n"
           "compact-batch table (K3 at C1-C2, K2 at C3-C5, K1 at C6+). The online picker\n"
           "runs up to K7 at C1-C2 and K5 at C3+ with --expert-helper-pci, or up to K7\n"
           "on Qwen4-35B-A3B.\n"
           "--spec dflash --draft-tokens K\n"
           "fixes K in 0..7; --spec none disables it. RAM/disk KV tiers are supported. It rejects "
           "--lm-head-draft, --dflash-verify-width, context "
           "checkpoints,\n"
           "--vision, --kv-dtype int8, --sage,\n"
           "--keep-frac, --xattn-tau and --no-cuda-graph. --kv-capacity auto reserves\n"
           "--max-context tokens of QSA state; the routed experts take the remaining GPU memory\n"
           "(Flash-Next: its expert cache; Qwen4-35B-A3B: every record resident, the coldest\n"
           "read from host memory only when they do not fit).\n"
           "mistral5-nano stores its attention KV as --kv-dtype fp8 only (its default) and\n"
           "accepts --expert-ram-capacity all|N (N MiB of pinned host RAM for the routed-expert\n"
           "records its VRAM slots do not hold; default all; the rest are read from the\n"
           "artifact). With --expert-helper-pci it sizes the copies of helper-owned records\n"
           "instead (default 8192, which all selects too), and --expert-counts PATH keeps the "
           "server's own decode\n"
           "counts per expert in a local file that places the experts at the next start.\n"
           "--expert-mirrors any lets every expert of the helper have a copy in the primary's\n"
           "cache, not only those copied to host RAM (default ram).\n"
           "--output-head mxfp8-rescore (mistral5-nano with --spec mtp) computes the logits of a\n"
           "round with an 8-bit copy of the output head and the best ones again with the BF16 "
           "head;\n"
           "the copy takes 792 MiB of device memory.\n"
           "--expert-counts-history PATH appends the counts of every ten minutes, from which\n"
           "tools/debug/mistral5_nano/expert_counts_history.py makes such a file.\n"
           "Reasoning effort is low, high (default) or max and cannot be disabled.\n"
           "It drafts with --spec mtp --draft-tokens K (K in 0..3, 0 selects 3), fixed or with\n"
           "--adaptive-draft, and rejects DFlash, context checkpoints, --vision, --sage,\n"
           "--keep-frac, --xattn-tau and --grammar.\n";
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
        } else if (arg == "--kv-expert-floor") {
            options.kv_expert_floor = parse_u32(value(arg), "kv-expert-floor", true);
        } else if (arg == "--kv-idle-floor-timeout") {
            options.kv_idle_floor_timeout = parse_u32(value(arg), "kv-idle-floor-timeout", false);
        } else if (arg == "--kv-idle-timeout-tool") {
            options.kv_idle_tool_timeout = parse_u32(value(arg), "kv-idle-timeout-tool", false);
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
            options.prefill_chunk           = parse_u32(value(arg), "prefill-chunk");
            options.prefill_chunk_selection = product::StartupSelection::Explicit;
        } else if (arg == "--device") {
            options.device = parse_device(value(arg));
        } else if (arg == "--kv-dtype") {
            options.kv_cache           = parse_kv_cache(value(arg));
            options.kv_cache_selection = product::StartupSelection::Explicit;
        } else if (arg == "--sage") {
            options.sage_attn = true;
        } else if (arg == "--keep-frac") {
            options.keep_frac = parse_unit_interval_flag(value(arg), "--keep-frac");
        } else if (arg == "--xattn-tau") {
            options.xattn_tau = parse_unit_interval_flag(value(arg), "--xattn-tau");
        } else if (arg == "--spec") {
            options.speculative_selection = product::StartupSelection::Explicit;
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
            append_expert_helper_pci(options.expert_helper_pci, value(arg));
        } else if (arg == "--routed-prepare") {
            options.routed_prepare = parse_routed_prepare(value(arg));
        } else if (arg == "--expert-helper-return") {
            options.expert_helper_return = parse_expert_helper_return(value(arg));
        } else if (arg == "--expert-helper-dispatch") {
            options.expert_helper_dispatch = parse_expert_helper_dispatch(value(arg));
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
        } else if (arg == "--expert-counts") {
            options.expert_counts_path = value(arg);
            if (options.expert_counts_path.empty()) {
                throw std::invalid_argument("--expert-counts must not be empty");
            }
        } else if (arg == "--expert-mirrors") {
            options.expert_mirror_any = parse_expert_mirrors(value(arg));
        } else if (arg == "--output-head") {
            options.output_head = parse_output_head(value(arg));
        } else if (arg == "--expert-counts-history") {
            options.expert_counts_history_path = value(arg);
            if (options.expert_counts_history_path.empty()) {
                throw std::invalid_argument("--expert-counts-history must not be empty");
            }
        } else if (arg == "--expert-ram-capacity") {
            options.expert_ram_capacity_bytes = parse_expert_ram_capacity_bytes(value(arg));
        } else if (arg == "--qsa-select-budget") {
            options.qsa_select_budget = parse_qsa_select_budget_flag(value(arg));
        } else if (arg == "--expert-prefill-activation") {
            options.expert_prefill_activation = parse_expert_prefill_activation_flag(value(arg));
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
