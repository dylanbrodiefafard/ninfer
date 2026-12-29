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
    if (value == "fp8") { return KvCacheStorage::Fp8; }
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

// --expert-mirrors ram|any: whether records without a host copy can be mirrored from their bank.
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

} // namespace

std::string serve_usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.ninfer> [--host H] [--port N] [--api-key KEY] "
           "[--model-id ID] [--max-context N] [--kv-capacity N|auto] [--kv-capacity-headroom MiB] "
           "[--kv-idle-timeout SECONDS] "
           "(paged-Program RAM tier: default 30; 0 disables) "
           "[--kv-idle-headroom TOKENS] (paged-Program idle expiry: default 200000) "
           "[--kv-idle-log PATH|off] (mistral5-nano: default beside the request log) "
           "[--kv-idle-timeout-tool SECONDS] [--kv-expert-floor TOKENS] "
           "[--kv-idle-floor-timeout SECONDS] (mistral5-nano with an expert helper: defaults 60, "
           "522240 and 15) "
           "[--kv-ram-capacity off|N] [--kv-ram-system-prompts N] "
           "[--kv-disk-capacity off|N] [--kv-disk-location PATH] [--kv-disk-compress off|zstd] "
           "[--max-concurrency N] [--no-generation-recovery] "
           "[--max-pending-requests N] [--pending-timeout-ms N] "
           "[--prefill-chunk N] [--mixed-forward N] [--mixed-forward-rounds N] "
           "[--mixed-forward-min-tokens N] [--prefill-overlap on|off|SMS] "
           "[--prefill-overlap-min-tokens N] [--prefill-helper-yield "
           "on|off] "
           "[--log-stats-interval-ms N] [--device N] "
           "[--max-request-mib N] [--request-log-jsonl FILE] "
           "[--response-store-max-records N] [--response-store-max-mib N] "
           "[--kv-dtype bf16|int8|nvfp4|fp8] [--sage] [--keep-frac F] [--xattn-tau F] "
           "[--spec none|dflash|mtp --draft-tokens N] "
           "[--adaptive-draft] [--qualify-draft-tokens K] "
           "[--dflash-verify-width N] [--dflash-p-less-draft-temperature T] "
           "[--default-max-tokens N] "
           "[--vision] [--no-cuda-graph] [--no-prefix-reuse] "
           "[--context-checkpoints off|on|a,b,c] "
           "[--ngram-table PATH] [--ngram-ram-capacity off|N] [--expert-ram-capacity all|N] "
           "[--qsa-select-budget 512|1024|2048] "
           "[--expert-prefill-activation a8|a16] "
           "[--expert-route-profile PATH] [--speculation-log PATH] "
           "[--expert-helper-pci DOMAIN:BUS:DEVICE.FUNCTION] [--expert-counts PATH] "
           "[--expert-helper-dispatch serial|paired] [--expert-helper-return "
           "serial|concurrent[:W]] [--routed-prepare host|published]\n"
           "       [--expert-mirrors ram|any] [--output-head "
           "bf16|mxfp8-rescore] "
           "[--expert-counts-history PATH] "
           "[--expert-residency static|adaptive] [--expert-residency-half-life LOOKUPS] "
           "[--expert-residency-hysteresis RATIO] [--expert-residency-gen5-rate N] "
           "[--expert-residency-x4-rate N] [--expert-residency-gate on|off] "
           "[--lm-head-draft] [--no-thinking] [--preserve-thinking] [--system-prepend TEXT] "
           "[--default-thinking-token-budget N|off] [--thinking-off-budget N] "
           "[--default-json-schema-strict] "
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
           "       Qwen3.8 NVFP4 artifact contains DFlash2, and mistral5-nano's MTP head adaptive "
           "with a K3 ceiling; otherwise speculation stays off\n"
           "       --spec none disables speculation; --spec mtp is mistral5-nano's only drafter "
           "and other targets reject it\n"
           "       --kv-capacity defaults to auto and sizes KV from all free GPU memory except "
           "--kv-capacity-headroom "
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
           "       --expert-helper-pci selects a gfx1201 helper for Flash-Next or "
           "mistral5-nano decode and prefill;\n"
           "       repeat once for a second helper on mistral5-nano.\n"
           "       requires NINFER_ENABLE_HIP_EXPERT_HELPER=ON. Experimental.\n"
           "       --expert-helper-dispatch selects Nano decode/verify sends with exactly two\n"
           "       helpers (default: serial; prefill is unchanged).\n"
           "       --routed-prepare host|published selects Nano routed preparation (default host)\n"
           "       --expert-helper-return selects Nano decode/verify returns with exactly two\n"
           "       helpers (default: serial). Concurrent starts at packed width W (1-48, default "
           "33).\n"
           "       --expert-residency adaptive (with --expert-helper-pci) moves expert records\n"
           "       between the 5090, the helper and host RAM while serving; static (default)\n"
           "       keeps the startup placement. --expert-residency-* tune adaptive movement.\n"
           "       --expert-route-profile PATH is Qwen4 family only: writes a timestamped "
           "per-start\n"
           "       cumulative decode route snapshots (one file each) beside PATH every five "
           "minutes and at\n"
           "       clean shutdown.\n"
           "       --speculation-log PATH appends numeric speculative-round statistics as JSONL\n"
           "       (Qwen4-family DFlash2, mistral5-nano MTP).\n"
           "       --qualify-draft-tokens K is for benchmark qualification only: with\n"
           "       --adaptive-draft every round verifies width K instead of the picker's\n"
           "       (qwen4-35b-a3b DFlash2, mistral5-nano MTP).\n"
           "       qwen3.8-flash-next and qwen4-35b-a3b require --ngram-table (the 8-bit n-gram "
           "table file) and "
           "accept --ngram-ram-capacity off|N (N MiB of unlocked host RAM for a scale-ranked "
           "subset of the table's rows, loaded at startup; default off), --qsa-select-budget (QSA "
           "blocks per query, default 512) and "
           "--expert-prefill-activation (routed-expert prefill activations: a8, the default, uses "
           "E4M3 rows with FP32 scales; a16 keeps BF16; decode is always BF16). Its DFlash2 "
           "companion "
           "enables adaptive drafting with the full shared head: Flash-Next alone uses a "
           "compact-batch table (K3 at C1-C2, K2 at C3-C5, K1 at C6+). The online picker "
           "runs up to K7 at C1-C2 and K5 at C3+ with --expert-helper-pci, or up to K7 "
           "on Qwen4-35B-A3B. --spec dflash "
           "--draft-tokens K fixes K in 0..7; --spec none disables it. RAM/disk KV tiers are "
           "supported. It rejects --lm-head-draft, --dflash-verify-width, context "
           "checkpoints, "
           "--vision, --kv-dtype int8, "
           "--sage, --keep-frac, --xattn-tau and --no-cuda-graph. --kv-capacity N shares N "
           "tokens of QSA state among the --max-concurrency lanes (auto reserves "
           "--max-concurrency x --max-context); the routed experts take the remaining GPU memory "
           "(Flash-Next: its expert cache; Qwen4-35B-A3B: every record resident, the coldest read "
           "from host memory only when they do not fit).\n"
           "       --max-concurrency is at most 24 for mistral5-nano and 12 for the Qwen models.\n"
           "       mistral5-nano stores its attention KV as --kv-dtype fp8 only (its default) and "
           "accepts --expert-ram-capacity all|N (N MiB of pinned host RAM for the routed-expert "
           "records its VRAM slots do not hold; default all; the rest are read from the "
           "artifact). With --expert-helper-pci it sizes the copies of helper-owned records "
           "instead (default 8192, which all selects too), and --expert-counts PATH keeps the "
           "server's own decode counts "
           "per expert in a local file that places the experts at the next start; "
           "--expert-counts-history PATH appends the counts of every ten minutes, from which "
           "tools/debug/mistral5_nano/expert_counts_history.py makes such a file. "
           "--expert-mirrors any lets the primary cache mirror records from any helper bank, "
           "not only records copied to host RAM (default ram). "
           "--output-head mxfp8-rescore (mistral5-nano with --spec mtp) computes the logits of a "
           "round with an 8-bit copy of the output head and the best ones again with the BF16 "
           "head; "
           "the copy takes 792 MiB of device memory. "
           "In helper mode a prompt of at least --prefill-overlap-min-tokens (default: "
           "--mixed-forward-min-tokens) is prefilled while "
           "other requests decode, and its next step starts after --mixed-forward-rounds rounds "
           "since the last one started; "
           "--prefill-overlap off makes them take turns, and a number limits the prefill to that "
           "many SMs of the RTX 5090. --prefill-helper-yield off keeps it from making room for the "
           "other requests on the helper devices. "
           "Reasoning effort is low, high (default) or max and cannot be disabled. It "
           "drafts with --spec mtp --draft-tokens K (K in 0..3, 0 selects 3), fixed or with "
           "--adaptive-draft, and rejects DFlash, context checkpoints, --vision, --sage, "
           "--keep-frac, --xattn-tau and EBNF grammars.\n"
           "       --default-thinking-token-budget defaults omitted request caps to N (default "
           "off); "
           "explicit null remains unlimited\n"
           "       --thinking-off-budget N, only for a model that cannot disable thinking "
           "(mistral5-nano):\n"
           "       runs a request with thinking disabled at effort low with a reasoning cap of N "
           "tokens,\n"
           "       adds them to its output limit and leaves the reasoning out of the reply "
           "(default:\n"
           "       reject such a request)\n"
           "       --default-json-schema-strict, only for a model that enforces a JSON schema only "
           "when it is\n"
           "       strict (mistral5-nano): treats a json_schema response format without \"strict\" "
           "as strict:\n"
           "       true; an explicit false stays false (default: enforce only some JSON object or "
           "array)\n"
           "       --preserve-thinking retains closed-turn assistant reasoning in later prompts\n"
           "       --system-prepend prepends TEXT to the leading system/developer instruction on "
           "every request (inserts a system turn if missing)\n"
           "       sampler defaults come from the loaded model and resolved thinking mode; "
           "server flags and request fields override individual values.\n"
           "       --greedy forces temperature 0 (exact argmax).\n"
           "       p-less sampling is enabled by default and uses temperature (default: the "
           "model's registered p-less temperature, in the server_start log) and seed only; top-p, "
           "top-k, min-p, and penalties from flags and requests are ignored.\n"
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
        } else if (arg == "--kv-idle-log") {
            const std::string path = require_value("--kv-idle-log");
            if (path.empty()) { throw std::invalid_argument("--kv-idle-log must not be empty"); }
            options.kv_idle_log_path = path == "off" ? std::string{} : path;
        } else if (arg == "--kv-expert-floor") {
            const auto tokens = parse_u64(require_value("--kv-expert-floor"), "kv-expert-floor");
            if (tokens > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--kv-expert-floor exceeds uint32 tokens");
            }
            options.kv_expert_floor = static_cast<std::uint32_t>(tokens);
        } else if (arg == "--kv-idle-floor-timeout") {
            const auto seconds =
                parse_u64(require_value("--kv-idle-floor-timeout"), "kv-idle-floor-timeout");
            if (seconds > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--kv-idle-floor-timeout exceeds uint32 seconds");
            }
            options.kv_idle_floor_timeout = static_cast<std::uint32_t>(seconds);
        } else if (arg == "--kv-idle-timeout-tool") {
            const auto seconds =
                parse_u64(require_value("--kv-idle-timeout-tool"), "kv-idle-timeout-tool");
            if (seconds > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--kv-idle-timeout-tool exceeds uint32 seconds");
            }
            options.kv_idle_tool_timeout = static_cast<std::uint32_t>(seconds);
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
            options.prefill_chunk_selection = product::StartupSelection::Explicit;
        } else if (arg == "--mixed-forward") {
            options.mixed_forward = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--mixed-forward"), "mixed-forward"));
        } else if (arg == "--mixed-forward-min-tokens") {
            options.mixed_forward_min_tokens = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--mixed-forward-min-tokens"), "mixed-forward-min-tokens"));
        } else if (arg == "--mixed-forward-rounds") {
            options.mixed_forward_rounds = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--mixed-forward-rounds"), "mixed-forward-rounds"));
        } else if (arg == "--prefill-overlap") {
            const char* const value = require_value("--prefill-overlap");
            const std::string_view overlap(value);
            options.prefill_overlap     = overlap != "off";
            options.prefill_overlap_sms = 0;
            if (overlap != "off" && overlap != "on") {
                const int sms = parse_nonnegative_int(value, "prefill-overlap");
                if (sms == 0) {
                    throw std::invalid_argument("--prefill-overlap must be on, off or a positive "
                                                "number of SMs");
                }
                options.prefill_overlap_sms = static_cast<std::uint32_t>(sms);
            }
        } else if (arg == "--prefill-overlap-min-tokens") {
            options.prefill_overlap_min_tokens = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--prefill-overlap-min-tokens"), "prefill-overlap-min-tokens"));
        } else if (arg == "--prefill-helper-yield") {
            const std::string_view yields = require_value("--prefill-helper-yield");
            if (yields != "on" && yields != "off") {
                throw std::invalid_argument("--prefill-helper-yield must be on or off");
            }
            options.prefill_helper_yields = yields == "on";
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
            options.kv_cache           = parse_kv_dtype(require_value("--kv-dtype"));
            options.kv_cache_selection = product::StartupSelection::Explicit;
        } else if (arg == "--sage") {
            options.sage_attn = true;
        } else if (arg == "--keep-frac") {
            options.keep_frac =
                parse_unit_interval_flag(require_value("--keep-frac"), "--keep-frac");
        } else if (arg == "--xattn-tau") {
            options.xattn_tau =
                parse_unit_interval_flag(require_value("--xattn-tau"), "--xattn-tau");
        } else if (arg == "--spec") {
            options.speculative_selection = product::StartupSelection::Explicit;
            options.speculative.backend =
                product::parse_speculative_backend(require_value("--spec"));
        } else if (arg == "--draft-tokens") {
            options.speculative.draft_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--draft-tokens"), "draft-tokens"));
        } else if (arg == "--adaptive-draft") {
            options.speculative.adaptive_draft = true;
        } else if (arg == "--qualify-draft-tokens") {
            options.speculative.forced_draft_tokens =
                static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--qualify-draft-tokens"), "qualify-draft-tokens"));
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
            append_expert_helper_pci(options.expert_helper_pci,
                                     require_value("--expert-helper-pci"));
        } else if (arg == "--routed-prepare") {
            options.routed_prepare = parse_routed_prepare(require_value("--routed-prepare"));
        } else if (arg == "--expert-helper-return") {
            options.expert_helper_return =
                parse_expert_helper_return(require_value("--expert-helper-return"));
        } else if (arg == "--expert-helper-dispatch") {
            options.expert_helper_dispatch =
                parse_expert_helper_dispatch(require_value("--expert-helper-dispatch"));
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
        } else if (arg == "--expert-counts") {
            options.expert_counts_path = require_value("--expert-counts");
            if (options.expert_counts_path.empty()) {
                throw std::invalid_argument("--expert-counts must not be empty");
            }
        } else if (arg == "--expert-mirrors") {
            options.expert_mirror_any = parse_expert_mirrors(require_value("--expert-mirrors"));
        } else if (arg == "--output-head") {
            options.output_head = parse_output_head(require_value("--output-head"));
        } else if (arg == "--expert-counts-history") {
            options.expert_counts_history_path = require_value("--expert-counts-history");
            if (options.expert_counts_history_path.empty()) {
                throw std::invalid_argument("--expert-counts-history must not be empty");
            }
        } else if (arg == "--expert-ram-capacity") {
            options.expert_ram_capacity_bytes =
                parse_expert_ram_capacity_bytes(require_value("--expert-ram-capacity"));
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
        } else if (arg == "--thinking-off-budget") {
            const auto budget =
                parse_u64(require_value("--thinking-off-budget"), "thinking-off-budget");
            if (budget == 0 || budget > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument(
                    "--thinking-off-budget must be a positive uint32 integer");
            }
            options.thinking_off_budget = static_cast<std::uint32_t>(budget);
        } else if (arg == "--default-json-schema-strict") {
            options.default_json_schema_strict = true;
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
