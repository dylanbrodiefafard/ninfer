#include "serve/serve_options.h"
#include "core/expert_helper_pci.h"
#include "product/speculative_options.h"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::serve {
namespace {

int parse_nonnegative_int(const char* text, const char* label) {
    char* end        = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

float parse_float_in(const char* text, const char* label, float lo, float hi) {
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value >= lo) || !(value <= hi)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<float>(value);
}

std::uint64_t parse_u64(const char* text, const char* label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

KvCacheStorage parse_kv_dtype(const char* text) {
    const std::string value(text);
    if (value == "bf16") { return KvCacheStorage::BFloat16; }
    if (value == "int8") { return KvCacheStorage::Int8Group64; }
    if (value == "nvfp4") { return KvCacheStorage::Nvfp4; }
    throw std::invalid_argument("invalid kv-dtype: " + value);
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    const int value = parse_nonnegative_int(text, "kv-capacity");
    if (value == 0) { throw std::invalid_argument("--kv-capacity must be positive"); }
    return KvCapacityPolicy::explicit_capacity(static_cast<std::uint32_t>(value));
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

} // namespace

std::string serve_usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.ninfer> [--host H] [--port N] [--api-key KEY] "
           "[--model-id ID] [--max-context N] [--kv-capacity N|auto] [--kv-capacity-headroom MiB] "
           "[--kv-idle-timeout SECONDS] "
           "(Flash-Next RAM tier: default 30; 0 disables) "
           "[--kv-idle-headroom TOKENS] (Flash-Next idle expiry: default 200000) "
           "[--kv-ram-capacity off|N] [--kv-ram-system-prompts N] "
           "[--kv-disk-capacity off|N] [--kv-disk-location PATH] [--kv-disk-compress off|zstd] "
           "[--max-concurrency N] [--no-generation-recovery] "
           "[--max-pending-requests N] [--pending-timeout-ms N] "
           "[--prefill-chunk N] [--mixed-forward N] [--mixed-forward-rounds N] "
           "[--mixed-forward-min-tokens N] "
           "[--log-stats-interval-ms N] [--device N] "
           "[--max-request-mib N] [--request-log-jsonl FILE] "
           "[--response-store-max-records N] [--response-store-max-mib N] "
           "[--kv-dtype bf16|int8|nvfp4] [--sage] [--keep-frac F] [--xattn-tau F] "
           "[--spec none|dflash|dspark --draft-tokens N] "
           "[--adaptive-draft] "
           "[--dflash-verify-width N] [--dflash-p-less-draft-temperature T] "
           "[--default-max-tokens N] "
           "[--vision] [--no-cuda-graph] [--no-prefix-reuse] "
           "[--context-checkpoints off|on|a,b,c] "
           "[--ngram-table PATH] [--ngram-ram-capacity off|N] "
           "[--qsa-select-budget 512|1024|2048] "
           "[--expert-prefill-activation a8|a16] [--prefill-mode full|replay] [--prefill-step N] "
           "[--expert-route-profile PATH] [--speculation-log PATH] "
           "[--expert-helper-pci DOMAIN:BUS:DEVICE.FUNCTION]... "
           "[--expert-helper-roles auto|ordered] [--expert-pair-split ranked|layer-balanced] "
           "[--expert-helper-margin MIB] "
           "[--expert-primary-pins auto|none|FILE] [--expert-placement-counts SHA256:FILE] "
           "[--expert-flex-mirrors] "
           "[--expert-profile cal1|code|decomp] [--expert-residency static|adaptive] "
           "[--expert-residency-half-life LOOKUPS] "
           "[--expert-residency-hysteresis RATIO] [--expert-residency-gen5-rate N] "
           "[--expert-residency-x4-rate N] [--expert-residency-gate on|off] "
           "[--lm-head-draft] [--no-thinking] [--preserve-thinking] [--system-prepend TEXT] "
           "[--default-thinking-token-budget N|off] "
           "[--cors] "
           "[--temperature F] [--top-p F] [--top-k N] [--min-p F] [--presence-penalty F] "
           "[--frequency-penalty F] [--seed N] [--greedy] [--no-p-less-sampling]\n"
           "       serves OpenAI Responses/Chat Completions and Anthropic Messages endpoints\n"
           "       GET /health, GET /metrics, and GET /metrics.json stay unauthenticated\n"
           "       --default-max-tokens defaults to " +
           std::to_string(kDefaultMaxTokens) +
           " when omitted\n"
           "       --max-request-mib defaults to 384 and is enforced before JSON parsing\n"
           "       --request-log-jsonl appends full-precision server/request records\n"
           "       --model-id overrides the artifact identity.model_id reported by the server\n"
           "       Responses state is process-local and bounded to 1024 records / 256 MiB by "
           "default\n"
           "       --pending-timeout-ms defaults to 300000 for preparation and admission\n"
           "       --log-stats-interval-ms defaults to 5000; 0 disables periodic throughput logs\n"
           "       --vision enables media and loads the fixed Vision GPU allocations\n"
           "       omitted --spec enables adaptive DFlash K7 with its optimized head when the\n"
           "       Qwen3.8 NVFP4 artifact contains DFlash2, or adaptive DSpark when DeepSeek\n"
           "       contains its dspark/ companion; otherwise speculation stays off\n"
           "       --adaptive-draft with DSpark selects K0 through the draft-token ceiling\n"
           "       online, using batch round times and predicted acceptance\n"
           "       --spec none disables speculation; MTP execution is disabled\n"
           "       --kv-capacity defaults to auto. On qwen3.8-27b it uses free GPU memory "
           "except --kv-capacity-headroom "
           "MiB (default " +
           std::to_string(kDefaultKvCapacityHeadroomBytes / (1024ULL * 1024ULL)) +
           "); raise it when a desktop or other process shares the GPU\n"
           "       --kv-ram-system-prompts N retains system prefixes in the RAM budget (default "
           "0)\n"
           "       --kv-ram-capacity sets pinned host prefix/live-state capacity in MiB (default "
           "off)\n"
           "       Enabling RAM reserves output in windows of at most 8192 tokens.\n"
           "       --kv-disk-capacity sets SSD KV prefix-cache pack-file capacity in MiB "
           "(default off)\n"
           "       --kv-disk-location is required iff --kv-disk-capacity is enabled\n"
           "       --kv-disk-compress applies zstd-1 to new GDN/hidden/cyclic writes (default "
           "off)\n"
           "       --no-prefix-reuse disables compatible-prefix caching (enabled by default)\n"
           "       --context-checkpoints defaults to off (no automatic prefill ladder); on "
           "selects marks 24576,36864,53248,77824,102400,151552 and a,b,c sets custom marks "
           "(both require DFlash). Marks at or above --max-context stay unused. "
           "Advertised freeze F is the committed chunk end at or past the mark. Turn-rollback "
           "checkpoints do not depend on the ladder.\n"
           "       --expert-flex-mirrors prototypes DeepSeek primary expert mirrors in\n"
           "       wholly unreserved KV extents. Requires static helpers or an adaptive pair;\n"
           "       off by default.\n"
           "       --expert-helper-pci selects one gfx1201 helper for Flash-Next or\n"
           "       DeepSeek-V4.1-Flash decode and prefill; requires\n"
           "       NINFER_ENABLE_HIP_EXPERT_HELPER=ON. Experimental. A second distinct\n"
           "       address resolves the hot and cold roles (--expert-helper-roles auto ranks\n"
           "       the PCIe paths; ordered makes the first address hot). Flash-Next refuses\n"
           "       two-helper execution; DeepSeek checks its link classes before allocating\n"
           "       device state and runs the unqualified pair.\n"
           "       --expert-pair-split layer-balanced divides every layer's helper records\n"
           "       between DeepSeek's two static helpers by expected busy time; ranked (default)\n"
           "       keeps contiguous hit-ranked bands.\n"
           "       --expert-helper-margin MIB leaves that much of each of these helpers'\n"
           "       record budget unallocated (64 to 512, default 512).\n"
           "       --expert-primary-pins auto|none|FILE keeps DeepSeek decomp records on\n"
           "       the 5090; FILE lists layer:source lines, and auto (default) pins the source\n"
           "       MXFP4 records of packs without per-record codecs.\n"
           "       --expert-placement-counts SHA256:FILE places DeepSeek decomp records by\n"
           "       the file's layer:source count lines, one for each expert of the pack,\n"
           "       instead of the compiled route counts.\n"
           "       --expert-residency adaptive moves expert records while serving; static\n"
           "       (default) keeps the startup placement. Adaptive requires the HIP-enabled\n"
           "       build. Flash-Next requires --expert-helper-pci; DeepSeek exchanges host\n"
           "       records with either card and also supports the 5090 alone.\n"
           "       --expert-residency-* tune adaptive movement.\n"
           "       --expert-route-profile PATH (Flash-Next and DeepSeek) writes timestamped\n"
           "       per-start cumulative decode route snapshots (one file each) beside PATH every\n"
           "       five minutes and at clean shutdown.\n"
           "       --speculation-log PATH appends numeric Flash-Next DFlash2 or DeepSeek DSpark\n"
           "       statistics as JSONL.\n"
           "       deepseek-v4.1-flash/gsq-rco-coder requires --ngram-table (its Engram tier file) "
           "and accepts --ngram-ram-capacity off|N (the tier's hot rows; default 4096 MiB).\n"
           "       --prefill-mode replay (DeepSeek only; default full) runs prompts longer than "
           "128 tokens as decoder bounded replay: layers 20..39 run only over the last 128 "
           "prompt tokens, with sliding windows truncated at the first of them; experimental, "
           "approximate and about half the prefill work of a long prompt. Supports zero or two "
           "expert helpers; one helper is unsupported.\n"
           "       --prefill-step N (DeepSeek only; default 16384) sets the prompt tokens per "
           "prefill "
           "step: 16384 or a smaller multiple of --prefill-chunk. Below the default, the first "
           "step of a prompt "
           "also "
           "waits for --mixed-forward-rounds decode rounds.\n"
           "       --max-concurrency supports 1..16 for DeepSeek and 1..12 for Qwen.\n"
           "       DeepSeek supports up to 1048576 tokens per request and 3000000 shared KV\n"
           "       tokens. Auto reserves --max-context rounded up to 64-token pages per lane.\n"
           "       Use explicit --kv-capacity N if those reservations exceed 3000000 tokens.\n"
           "       Adaptive DSpark with two --expert-helper-pci drafts up to K5 at batch size 1\n"
           "       and K3 at 2..3, and runs without drafting from 4; with fewer helpers it runs\n"
           "       without drafting at 13..16.\n"
           "       qwen3.8-flash-next requires --ngram-table (its 8-bit n-gram table file) and "
           "accepts --ngram-ram-capacity off|N (N MiB of unlocked host RAM for a scale-ranked "
           "subset of the table's rows, loaded at startup; default off), --qsa-select-budget (QSA "
           "blocks per query, default 512) and "
           "--expert-prefill-activation (routed-expert prefill activations: a8, the default, uses "
           "E4M3 rows with FP32 scales; a16 keeps BF16; decode is always BF16). Its DFlash2 "
           "companion "
           "enables adaptive drafting up to K3 (K5 with --expert-helper-pci) with the full shared "
           "head; --spec dflash "
           "--draft-tokens K fixes K in 0..7; --spec none disables it. RAM/disk KV tiers are "
           "supported. It rejects --lm-head-draft, --dflash-verify-width, context "
           "checkpoints, "
           "--vision, --kv-dtype int8, "
           "--sage, --keep-frac, --xattn-tau and --no-cuda-graph. --kv-capacity N shares N "
           "tokens of QSA state among the --max-concurrency lanes (auto reserves "
           "--max-concurrency x --max-context); the expert cache takes the remaining GPU memory.\n"
           "       --default-thinking-token-budget defaults omitted request caps to N (default "
           "off); "
           "explicit null remains unlimited\n"
           "       --preserve-thinking retains closed-turn assistant reasoning in later prompts\n"
           "       --system-prepend prepends TEXT to the leading system/developer instruction on "
           "every request (inserts a system turn if missing)\n"
           "       sampler defaults come from the loaded model and resolved thinking mode; "
           "server flags and request fields override individual values.\n"
           "       --greedy forces temperature 0 (exact argmax).\n"
           "       p-less sampling is enabled by default and uses temperature (default 1.5) and "
           "seed only; top-p, top-k, min-p, and penalties from flags and requests are ignored.\n"
           "       --no-p-less-sampling opts into the registered production sampler.\n";
}

ServeOptions parse_serve_options(int argc, char** argv) {
    ServeOptions options;
    options.startup_argv.reserve(static_cast<std::size_t>(argc));
    bool redact_next = false;
    for (int i = 0; i < argc; ++i) {
        if (redact_next) {
            options.startup_argv.emplace_back("<redacted>");
            redact_next = false;
            continue;
        }
        options.startup_argv.emplace_back(argv[i] == nullptr ? "" : argv[i]);
        redact_next = options.startup_argv.back() == "--api-key";
    }
    bool default_max_tokens_explicit = false;
    std::optional<std::uint64_t> kv_capacity_headroom_mib;
    if (argc >= 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        options.help_requested = true;
        return options;
    }
    if (argc < 2) { throw std::invalid_argument("artifact path is required"); }
    options.artifact_path = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string arg    = argv[i];
        const auto require_value = [&](const char* flag) -> const char* {
            if (++i >= argc) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
            return argv[i];
        };
        if (arg == "--host") {
            options.host = require_value("--host");
        } else if (arg == "--port") {
            options.port = parse_nonnegative_int(require_value("--port"), "port");
        } else if (arg == "--api-key") {
            options.api_key = require_value("--api-key");
        } else if (arg == "--model-id") {
            options.model_id_override = require_value("--model-id");
            if (options.model_id_override->empty()) {
                throw std::invalid_argument("--model-id must not be empty");
            }
        } else if (arg == "--max-context") {
            options.max_context = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-context"), "max-context"));
        } else if (arg == "--kv-capacity") {
            options.kv_capacity = parse_kv_capacity(require_value("--kv-capacity"));
        } else if (arg == "--kv-capacity-headroom") {
            kv_capacity_headroom_mib =
                parse_u64(require_value("--kv-capacity-headroom"), "kv-capacity-headroom");
        } else if (arg == "--kv-idle-timeout") {
            const auto seconds = parse_u64(require_value("--kv-idle-timeout"), "kv-idle-timeout");
            if (seconds > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--kv-idle-timeout exceeds uint32 seconds");
            }
            options.kv_idle_timeout = static_cast<std::uint32_t>(seconds);
        } else if (arg == "--kv-idle-headroom") {
            const auto tokens = parse_u64(require_value("--kv-idle-headroom"), "kv-idle-headroom");
            if (tokens > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--kv-idle-headroom exceeds uint32 tokens");
            }
            options.kv_idle_headroom = static_cast<std::uint32_t>(tokens);
        } else if (arg == "--kv-ram-capacity") {
            options.kv_ram_capacity_bytes =
                parse_kv_ram_capacity_bytes(require_value("--kv-ram-capacity"));
        } else if (arg == "--kv-ram-system-prompts") {
            const auto count =
                parse_u64(require_value("--kv-ram-system-prompts"), "kv-ram-system-prompts");
            if (count > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--kv-ram-system-prompts overflows uint32");
            }
            options.kv_ram_system_prompts = static_cast<std::uint32_t>(count);
        } else if (arg == "--kv-disk-capacity") {
            options.kv_disk_capacity_bytes =
                parse_kv_disk_capacity_bytes(require_value("--kv-disk-capacity"));
        } else if (arg == "--kv-disk-location") {
            options.kv_disk_location = require_value("--kv-disk-location");
        } else if (arg == "--kv-disk-compress") {
            options.kv_disk_compress = parse_kv_disk_compress(require_value("--kv-disk-compress"));
        } else if (arg == "--no-generation-recovery") {
            options.generation_recovery = false;
        } else if (arg == "--max-concurrency") {
            options.max_concurrency = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-concurrency"), "max-concurrency"));
        } else if (arg == "--max-pending-requests") {
            options.max_pending_requests = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--max-pending-requests"), "max-pending-requests"));
        } else if (arg == "--pending-timeout-ms") {
            options.pending_timeout_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--pending-timeout-ms"), "pending-timeout-ms"));
        } else if (arg == "--prefill-chunk") {
            options.prefill_chunk = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefill-chunk"), "prefill-chunk"));
        } else if (arg == "--mixed-forward") {
            options.mixed_forward = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--mixed-forward"), "mixed-forward"));
        } else if (arg == "--mixed-forward-min-tokens") {
            options.mixed_forward_min_tokens = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--mixed-forward-min-tokens"), "mixed-forward-min-tokens"));
        } else if (arg == "--mixed-forward-rounds") {
            options.mixed_forward_rounds = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--mixed-forward-rounds"), "mixed-forward-rounds"));
        } else if (arg == "--log-stats-interval-ms") {
            options.log_stats_interval_ms = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--log-stats-interval-ms"), "log-stats-interval-ms"));
        } else if (arg == "--max-request-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--max-request-mib"), "max-request-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--max-request-mib is out of range");
            }
            options.max_request_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--request-log-jsonl") {
            options.request_log_jsonl = require_value("--request-log-jsonl");
            if (options.request_log_jsonl.empty()) {
                throw std::invalid_argument("--request-log-jsonl must not be empty");
            }
        } else if (arg == "--response-store-max-records") {
            const int records = parse_nonnegative_int(require_value("--response-store-max-records"),
                                                      "response-store-max-records");
            if (records == 0) {
                throw std::invalid_argument("--response-store-max-records must be positive");
            }
            options.response_store_max_records = static_cast<std::size_t>(records);
        } else if (arg == "--response-store-max-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--response-store-max-mib"), "response-store-max-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--response-store-max-mib is out of range");
            }
            options.response_store_max_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--device") {
            options.device = parse_nonnegative_int(require_value("--device"), "device");
        } else if (arg == "--kv-dtype") {
            options.kv_cache = parse_kv_dtype(require_value("--kv-dtype"));
        } else if (arg == "--sage") {
            options.sage_attn = true;
        } else if (arg == "--keep-frac") {
            options.keep_frac =
                parse_unit_interval_flag(require_value("--keep-frac"), "--keep-frac");
        } else if (arg == "--xattn-tau") {
            options.xattn_tau =
                parse_unit_interval_flag(require_value("--xattn-tau"), "--xattn-tau");
        } else if (arg == "--spec") {
            options.speculative_selection = product::SpeculativeSelection::Explicit;
            options.speculative.backend =
                product::parse_speculative_backend(require_value("--spec"));
        } else if (arg == "--draft-tokens") {
            options.speculative.draft_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--draft-tokens"), "draft-tokens"));
        } else if (arg == "--adaptive-draft") {
            options.speculative.adaptive_draft = true;
        } else if (arg == "--dflash-verify-width") {
            options.speculative.dflash_verify_width =
                static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--dflash-verify-width"), "dflash-verify-width"));
        } else if (arg == "--dflash-p-less-draft-temperature") {
            options.speculative.dflash_p_less_draft_temperature =
                parse_float_in(require_value("--dflash-p-less-draft-temperature"),
                               "dflash-p-less-draft-temperature", 0.0f, 2.0f);
        } else if (arg == "--default-max-tokens") {
            options.default_max_tokens =
                parse_nonnegative_int(require_value("--default-max-tokens"), "default-max-tokens");
            default_max_tokens_explicit = true;
        } else if (arg == "--vision") {
            options.enable_vision = true;
        } else if (arg == "--no-cuda-graph") {
            options.use_cuda_graph = false;
        } else if (arg == "--no-prefix-reuse") {
            options.allow_prefix_reuse = false;
        } else if (arg == "--expert-helper-pci") {
            append_helper_pci(options.expert_helper_pcis, require_value("--expert-helper-pci"));
        } else if (arg == "--expert-helper-roles") {
            options.expert_helper_roles =
                parse_expert_helper_roles_flag(require_value("--expert-helper-roles"));
        } else if (arg == "--expert-profile") {
            options.expert_profile = require_value("--expert-profile");
            if (options.expert_profile != "cal1" && options.expert_profile != "code" &&
                options.expert_profile != "decomp") {
                throw std::invalid_argument("--expert-profile must be cal1, code or decomp");
            }
        } else if (arg == "--expert-pair-split") {
            options.expert_pair_split =
                parse_expert_pair_split_flag(require_value("--expert-pair-split"));
        } else if (arg == "--expert-helper-margin") {
            options.expert_helper_margin_mib =
                parse_expert_helper_margin_flag(require_value("--expert-helper-margin"));
        } else if (arg == "--expert-primary-pins") {
            options.expert_primary_pins = require_value("--expert-primary-pins");
        } else if (arg == "--expert-placement-counts") {
            options.expert_placement_counts = require_value("--expert-placement-counts");
        } else if (arg == "--expert-flex-mirrors") {
            options.expert_flex_mirrors = true;
        } else if (is_expert_residency_flag(arg)) {
            parse_expert_residency_flag(options.expert_residency, arg, require_value(arg.c_str()));
        } else if (arg == "--speculation-log") {
            options.speculation_log_path = require_value("--speculation-log");
            if (options.speculation_log_path.empty()) {
                throw std::invalid_argument("--speculation-log must not be empty");
            }
        } else if (arg == "--expert-route-profile") {
            options.expert_route_profile_path = require_value("--expert-route-profile");
            if (options.expert_route_profile_path.empty()) {
                throw std::invalid_argument("--expert-route-profile must not be empty");
            }
        } else if (arg == "--ngram-ram-capacity") {
            options.ngram_ram_capacity_bytes =
                parse_ngram_ram_capacity_bytes(require_value("--ngram-ram-capacity"));
        } else if (arg == "--ngram-table") {
            options.ngram_table_path = require_value("--ngram-table");
            if (options.ngram_table_path.empty()) {
                throw std::invalid_argument("--ngram-table must not be empty");
            }
        } else if (arg == "--qsa-select-budget") {
            options.qsa_select_budget =
                parse_qsa_select_budget_flag(require_value("--qsa-select-budget"));
        } else if (arg == "--expert-prefill-activation") {
            options.expert_prefill_activation =
                parse_expert_prefill_activation_flag(require_value("--expert-prefill-activation"));
        } else if (arg == "--prefill-step") {
            options.prefill_step = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefill-step"), "prefill-step"));
        } else if (arg == "--prefill-mode") {
            options.prefill_mode = parse_prefill_mode_flag(require_value("--prefill-mode"));
        } else if (arg == "--context-checkpoints") {
            options.context_checkpoint_marks =
                parse_context_checkpoint_marks_flag(require_value("--context-checkpoints"));
        } else if (arg == "--lm-head-draft") {
            options.speculative.proposal_head = ProposalHead::Optimized;
        } else if (arg == "--no-thinking") {
            options.enable_thinking = false;
        } else if (arg == "--default-thinking-token-budget") {
            const char* value = require_value("--default-thinking-token-budget");
            if (std::string_view(value) == "off") {
                options.default_thinking_token_budget.reset();
            } else {
                const auto budget = parse_u64(value, "default-thinking-token-budget");
                if (budget == 0 || budget > std::numeric_limits<std::uint32_t>::max())
                    throw std::invalid_argument(
                        "--default-thinking-token-budget must be off or a positive uint32 integer");
                options.default_thinking_token_budget = static_cast<std::uint32_t>(budget);
            }
        } else if (arg == "--preserve-thinking") {
            options.preserve_thinking = true;
        } else if (arg == "--system-prepend") {
            options.system_prepend = require_value("--system-prepend");
            if (options.system_prepend.empty()) {
                throw std::invalid_argument("--system-prepend must not be empty");
            }
        } else if (arg == "--cors") {
            options.enable_cors = true;
        } else if (arg == "--temperature") {
            options.sampling_overrides.temperature =
                parse_float_in(require_value("--temperature"), "temperature", 0.0f, 2.0f);
        } else if (arg == "--top-p") {
            options.sampling_overrides.top_p =
                parse_float_in(require_value("--top-p"), "top-p", 0.0f, 1.0f);
        } else if (arg == "--top-k") {
            options.sampling_overrides.top_k =
                parse_nonnegative_int(require_value("--top-k"), "top-k");
        } else if (arg == "--min-p") {
            options.sampling_overrides.min_p =
                parse_float_in(require_value("--min-p"), "min-p", 0.0f, 1.0f);
        } else if (arg == "--presence-penalty") {
            options.sampling_overrides.presence_penalty = parse_float_in(
                require_value("--presence-penalty"), "presence-penalty", -2.0f, 2.0f);
        } else if (arg == "--frequency-penalty") {
            options.sampling_overrides.frequency_penalty = parse_float_in(
                require_value("--frequency-penalty"), "frequency-penalty", -2.0f, 2.0f);
        } else if (arg == "--seed") {
            options.sampling_overrides.seed = parse_u64(require_value("--seed"), "seed");
        } else if (arg == "--greedy") {
            options.greedy = true;
        } else if (arg == "--no-p-less-sampling") {
            options.sampling_overrides.p_less = false;
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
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
    if (options.port <= 0 || options.port > 65535) {
        throw std::invalid_argument("--port must be in [1,65535]");
    }
    if (options.max_context == 0) { throw std::invalid_argument("--max-context must be positive"); }
    if (options.sage_attn && options.kv_cache != KvCacheStorage::Nvfp4) {
        throw std::invalid_argument("--sage requires --kv-dtype nvfp4");
    }
    validate_sparse_attn_flags(options.kv_cache, options.sage_attn, options.keep_frac,
                               options.xattn_tau);
    if (options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-context");
    }
    validate_kv_system_prompt_options(options.kv_ram_capacity_bytes, options.kv_ram_system_prompts);
    validate_kv_disk_options(options.kv_ram_capacity_bytes, options.kv_disk_capacity_bytes,
                             options.kv_disk_location);
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("--max-concurrency must be in [1," +
                                    std::to_string(kMaximumConcurrency) + "]");
    }
    if (options.max_pending_requests == 0) {
        throw std::invalid_argument("--max-pending-requests must be positive");
    }
    if (options.pending_timeout_ms == 0) {
        throw std::invalid_argument("--pending-timeout-ms must be positive");
    }
    if (options.max_request_bytes == 0) {
        throw std::invalid_argument("--max-request-mib must be positive");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % 128 != 0) {
        throw std::invalid_argument("--prefill-chunk must be a positive multiple of 128");
    }
    if (options.mixed_forward % 256 != 0 || options.mixed_forward > options.prefill_chunk ||
        options.mixed_forward > 4096) {
        throw std::invalid_argument(
            "--mixed-forward must be a multiple of 256 and at most min(--prefill-chunk, 4096)");
    }
    if (options.mixed_forward_rounds == 0) {
        throw std::invalid_argument("--mixed-forward-rounds must be positive");
    }
    product::validate_speculative_cli_options(options.speculative);
    if (default_max_tokens_explicit) {
        if (options.default_max_tokens <= 0) {
            throw std::invalid_argument("--default-max-tokens must be positive");
        }
    }
    return options;
}

std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_id) {
    if (options.model_id_override.has_value()) { return *options.model_id_override; }
    if (artifact_model_id.empty()) {
        throw std::logic_error("loaded artifact model_id must not be empty");
    }
    return std::string(artifact_model_id);
}

} // namespace ninfer::serve
