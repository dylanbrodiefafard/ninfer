#pragma once

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace ninfer {

using TokenId = std::int32_t;

// Active requests the Engine's scheduler carries at most. Each target admits its own share: Mistral
// 5 Nano all twenty-four, the Qwen targets twelve.
inline constexpr std::uint32_t kMaximumConcurrency      = 24;
inline constexpr std::size_t kMaxContextCheckpointMarks = 16;

// Prefill ladder selected by `--context-checkpoints on`. Each mark is a 4096-token chunk end,
// so the advertised restore frontier (the committed chunk end at or past the mark) equals the
// mark at the default prefill chunk rather than a raw named size such as 24000 or 150000.
inline constexpr std::array<std::uint32_t, 6> kStandardContextCheckpointMarks = {
    24576u, 36864u, 53248u, 77824u, 102400u, 151552u};

// Parses `off` (no ladder), `on` (the standard ladder), or a strictly increasing comma list.
[[nodiscard]] inline std::vector<std::uint32_t>
parse_context_checkpoint_marks_flag(std::string_view raw,
                                    const char* flag = "--context-checkpoints") {
    if (raw == "off") { return {}; }
    if (raw == "on") {
        return {kStandardContextCheckpointMarks.begin(), kStandardContextCheckpointMarks.end()};
    }
    if (raw.empty()) {
        throw std::invalid_argument(std::string(flag) +
                                    " must be off, on, or a comma-separated list");
    }
    std::vector<std::uint32_t> marks;
    std::size_t begin = 0;
    while (true) {
        const std::size_t comma = raw.find(',', begin);
        const std::string_view token =
            comma == std::string_view::npos ? raw.substr(begin) : raw.substr(begin, comma - begin);
        if (token.empty()) {
            throw std::invalid_argument(std::string(flag) + " contains an empty mark");
        }
        std::uint32_t value = 0;
        const auto parsed   = std::from_chars(token.data(), token.data() + token.size(), value);
        if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size() || value == 0) {
            throw std::invalid_argument(std::string(flag) + " marks must be positive integers");
        }
        if (!marks.empty() && value <= marks.back()) {
            throw std::invalid_argument(std::string(flag) + " marks must be strictly increasing");
        }
        if (marks.size() >= kMaxContextCheckpointMarks) {
            throw std::invalid_argument(std::string(flag) + " accepts at most 16 marks");
        }
        marks.push_back(value);
        if (comma == std::string_view::npos) { break; }
        begin = comma + 1;
    }
    return marks;
}

// Stored KV format. A target accepts only the formats its attention implements: Fp8 is the native
// FP8 attention state of mistral5-nano (its DSA cache), which stores no other format, and no
// other target accepts it.
enum class KvCacheStorage : std::uint8_t {
    BFloat16,
    Int8Group64,
    Nvfp4,
    Fp8,
};

enum class KvCapacityMode : std::uint8_t {
    Explicit,
    Automatic,
};

enum class KvDiskCompress : std::uint8_t {
    Off,
    Zstd,
};

// Automatic KV sizing leaves this much device memory free. The Engine allocates everything at
// startup, so it only covers driver-side growth (lazy per-kernel local memory); a desktop or other
// GPU users need a larger explicit headroom.
inline constexpr std::size_t kDefaultKvCapacityHeadroomBytes = 32ULL * 1024ULL * 1024ULL;

struct KvCapacityPolicy {
    KvCapacityMode mode                  = KvCapacityMode::Explicit;
    std::uint32_t explicit_tokens        = 2048;
    std::size_t automatic_headroom_bytes = 0;

    [[nodiscard]] static constexpr KvCapacityPolicy
    explicit_capacity(std::uint32_t tokens) noexcept {
        return KvCapacityPolicy{KvCapacityMode::Explicit, tokens, 0};
    }

    [[nodiscard]] static constexpr KvCapacityPolicy
    automatic(std::size_t headroom_bytes = kDefaultKvCapacityHeadroomBytes) noexcept {
        return KvCapacityPolicy{KvCapacityMode::Automatic, 0, headroom_bytes};
    }
};

enum class ProposalHead : std::uint8_t {
    Full,
    Optimized,
};

enum class SpeculativeBackend : std::uint8_t {
    None,
    // The model's own multi-token-prediction head: the mistral5-nano drafter. Every other target
    // rejects it (its stored MTP tensors are artifact-validation inputs only).
    Mtp,
    DFlash,
};

// Rejects a value outside the enumeration; which backends execute is each target's decision.
inline void validate_speculative_backend(SpeculativeBackend backend) {
    switch (backend) {
    case SpeculativeBackend::None:
    case SpeculativeBackend::Mtp:
    case SpeculativeBackend::DFlash:
        return;
    }
    throw std::invalid_argument("invalid speculative backend");
}

// Backend/reuse mode only; Engine also checks the registered target's capability.
[[nodiscard]] constexpr bool context_checkpoint_mode_available(bool allow_prefix_reuse,
                                                               SpeculativeBackend spec) noexcept {
    return allow_prefix_reuse && spec == SpeculativeBackend::DFlash;
}

struct SpeculativeOptions {
    SpeculativeBackend backend = SpeculativeBackend::None;
    std::uint32_t draft_tokens = 0;
    ProposalHead proposal_head = ProposalHead::Full;
    // 27B packed/chain verify width; 0 selects the k-dependent default. Flash-Next requires 0.
    std::uint32_t dflash_verify_width = 0;
    // Enable the target's adaptive width policy at startup. The configured ceiling bounds its
    // choices. Each row retains its own publication limits.
    bool adaptive_draft = false;
    // Qualification only (qwen4-35b-a3b DFlash2, mistral5-nano MTP): with
    // adaptive_draft, every round verifies this width in [0, ceiling] instead of the picker's,
    // still clipped to each row's room, so a benchmark measures each captured width of the
    // adaptive build. Not a serving control.
    std::optional<std::uint32_t> forced_draft_tokens;
    // DFlash2 draft temperature for p-less requests: drafts are drawn from the 16-candidate
    // path-select softmax at this temperature and verified against their true proposal q, which
    // keeps the target distribution exact. Unset, each chain round uses the temperature the online
    // proposal calibration predicts is best for the request's p-less temperature and the round's
    // draft length. A value pins it for every round; zero drafts greedily (argmax).
    std::optional<float> dflash_p_less_draft_temperature;
};

// A target may invoke the callback from a startup worker thread rather than the thread that
// constructs the Engine, so a renderer must not assume it is the only stderr writer.
struct LoadProgress {
    std::function<void(std::string_view phase, std::uint64_t done, std::uint64_t total)> callback;
};

// qwen3.8-flash-next: complete four-token blocks one QSA query selects beyond its tail.
enum class QsaSelectBudget : std::uint8_t {
    Blocks512,
    Blocks1024,
    Blocks2048,
};

// Parses the block count of `--qsa-select-budget`: 512, 1024 or 2048.
[[nodiscard]] inline QsaSelectBudget parse_qsa_select_budget_flag(std::string_view raw) {
    if (raw == "512") { return QsaSelectBudget::Blocks512; }
    if (raw == "1024") { return QsaSelectBudget::Blocks1024; }
    if (raw == "2048") { return QsaSelectBudget::Blocks2048; }
    throw std::invalid_argument("--qsa-select-budget must be 512, 1024 or 2048");
}

// qwen3.8-flash-next: activation precision of the routed experts in prefill sub-chunks; decode and
// verification rounds always use BF16 activations. A8 quantizes each expert input row to E4M3 with
// an FP32 row scale on both cards (and halves the activation bytes sent to an expert helper); A16
// keeps BF16 activations.
enum class ExpertPrefillActivation : std::uint8_t {
    A8,
    A16,
};

// Parses `--expert-prefill-activation`: a8 or a16.
[[nodiscard]] inline ExpertPrefillActivation
parse_expert_prefill_activation_flag(std::string_view raw) {
    if (raw == "a8") { return ExpertPrefillActivation::A8; }
    if (raw == "a16") { return ExpertPrefillActivation::A16; }
    throw std::invalid_argument("--expert-prefill-activation must be a8 or a16");
}

// qwen3.8-flash-next with an expert helper only: whether routed-expert records keep their startup
// placement for the process lifetime (Static) or move between the RTX 5090, the helper and host
// RAM while serving (Adaptive), and adaptive residency's startup parameters; an unset parameter
// keeps the target's default (docs/cli.md).
enum class ExpertResidency : std::uint8_t { Static, Adaptive };

// Decode/verification request dispatch for mistral5-nano with two helpers.
enum class ExpertHelperDispatch : std::uint8_t { Serial, Paired };

[[nodiscard]] inline ExpertHelperDispatch parse_expert_helper_dispatch(std::string_view value) {
    if (value == "serial") { return ExpertHelperDispatch::Serial; }
    if (value == "paired") { return ExpertHelperDispatch::Paired; }
    throw std::invalid_argument("--expert-helper-dispatch must be serial or paired");
}

// Startup-only selection for Mistral 5 Nano routed expert preparation.
enum class RoutedPrepare : std::uint8_t { Host, Published };

[[nodiscard]] inline RoutedPrepare parse_routed_prepare(std::string_view value) {
    if (value == "host") { return RoutedPrepare::Host; }
    if (value == "published") { return RoutedPrepare::Published; }
    throw std::invalid_argument("--routed-prepare must be host or published");
}

// Packed decode/verification columns, including padding. Null selects serial at every width.
struct ExpertHelperReturn {
    static constexpr std::uint32_t kDefaultWidth = 33;
    static constexpr std::uint32_t kMaxWidth     = 48;
    std::optional<std::uint32_t> concurrent_min_width;

    [[nodiscard]] bool concurrent_at(std::uint32_t columns) const noexcept {
        return concurrent_min_width && columns >= *concurrent_min_width;
    }
};

[[nodiscard]] inline ExpertHelperReturn parse_expert_helper_return(std::string_view value) {
    if (value == "serial") { return {}; }
    if (value == "concurrent") { return {ExpertHelperReturn::kDefaultWidth}; }
    constexpr std::string_view prefix = "concurrent:";
    if (value.starts_with(prefix)) {
        value.remove_prefix(prefix.size());
        std::uint32_t width  = 0;
        const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), width);
        if (ec == std::errc{} && end == value.data() + value.size() && width >= 1 &&
            width <= ExpertHelperReturn::kMaxWidth) {
            return {width};
        }
    }
    throw std::invalid_argument(
        "--expert-helper-return must be serial, concurrent or concurrent:W (1-48)");
}

// The output head of speculative rounds: the artifact's BF16 matrix, or an MXFP8 copy made at
// startup whose best logits of every column are computed again with the BF16 matrix.
enum class OutputHead : std::uint8_t { Bf16, Mxfp8Rescore };

struct ExpertResidencyOptions {
    ExpertResidency mode = ExpertResidency::Static;
    std::optional<double> half_life_lookups;
    std::optional<double> hysteresis;
    std::optional<std::int32_t> gen5_starts;
    std::optional<std::int32_t> x4_starts;
    std::optional<bool> criticality_gate;

    [[nodiscard]] bool tuned() const noexcept {
        return half_life_lookups || hysteresis || gen5_starts || x4_starts || criticality_gate;
    }
};

// Whether `flag` is one of the --expert-residency flags parse_expert_residency_flag applies.
[[nodiscard]] inline bool is_expert_residency_flag(std::string_view flag) noexcept {
    return flag == "--expert-residency" || flag == "--expert-residency-half-life" ||
           flag == "--expert-residency-hysteresis" || flag == "--expert-residency-gen5-rate" ||
           flag == "--expert-residency-x4-rate" || flag == "--expert-residency-gate";
}

// Applies one of the --expert-residency flags (--expert-residency static|adaptive,
// --expert-residency-half-life LOOKUPS, --expert-residency-hysteresis RATIO,
// --expert-residency-gen5-rate N, --expert-residency-x4-rate N, --expert-residency-gate on|off).
// Callers select the flag with is_expert_residency_flag before taking its value, so any other
// flag is a caller bug and throws std::logic_error; a malformed value throws
// std::invalid_argument. The target checks the ranges.
inline void parse_expert_residency_flag(ExpertResidencyOptions& options, std::string_view flag,
                                        std::string_view raw) {
    const auto number = [&](auto& out) {
        using Value = std::remove_reference_t<decltype(out)>;
        const std::string text(raw);
        std::size_t used = 0;
        try {
            if constexpr (std::is_same_v<Value, double>) {
                out = std::stod(text, &used);
            } else {
                out = static_cast<Value>(std::stoi(text, &used));
            }
        } catch (const std::exception&) { used = 0; }
        if (used == 0 || used != text.size()) {
            throw std::invalid_argument(std::string(flag) + " needs a number, got '" + text + "'");
        }
    };
    if (flag == "--expert-residency") {
        if (raw == "static") {
            options.mode = ExpertResidency::Static;
        } else if (raw == "adaptive") {
            options.mode = ExpertResidency::Adaptive;
        } else {
            throw std::invalid_argument("--expert-residency must be static or adaptive");
        }
    } else if (flag == "--expert-residency-half-life") {
        number(options.half_life_lookups.emplace());
    } else if (flag == "--expert-residency-hysteresis") {
        number(options.hysteresis.emplace());
    } else if (flag == "--expert-residency-gen5-rate") {
        number(options.gen5_starts.emplace());
    } else if (flag == "--expert-residency-x4-rate") {
        number(options.x4_starts.emplace());
    } else if (flag == "--expert-residency-gate") {
        if (raw != "on" && raw != "off") {
            throw std::invalid_argument("--expert-residency-gate must be on or off");
        }
        options.criticality_gate = raw == "on";
    } else {
        throw std::logic_error(std::string(flag) + " is not an --expert-residency flag");
    }
}

struct EngineOptions {
    std::filesystem::path artifact_path;
    int device                         = 0;
    std::uint32_t max_context          = 2048; // Exact logical ceiling of each request.
    KvCapacityPolicy kv_capacity       = KvCapacityPolicy::explicit_capacity(2048);
    std::uint32_t max_concurrency      = 1;
    std::uint32_t max_pending_requests = 16;
    std::uint32_t pending_timeout_ms   = 300000;
    std::uint32_t prefill_chunk        = 4096;
    // Host-side serving diagnostics; supported by Mistral 5 Nano.
    bool observe_serving       = false;
    bool observe_prefill_steps = false;
    // Shared prefill step width: a multiple of 256, at most min(prefill_chunk, 4096).
    // Zero runs prefill-first. Otherwise remaining suffixes below mixed_forward_min_tokens
    // run exclusively; larger suffixes advance after mixed_forward_rounds decode rounds.
    // The threshold is evaluated after each chunk from the selected lane's actual frontier.
    // Zero threshold applies the configured cadence to every suffix and disables short-job
    // interruption. Eligible short text requests may interrupt a large owner on a spare lane.
    // Where prefill overlaps decode, prefill_overlap_min_tokens, if set, decides the pace instead.
    std::uint32_t mixed_forward            = 4096;
    std::uint32_t mixed_forward_rounds     = 12;
    std::uint32_t mixed_forward_min_tokens = 4096;
    // mistral5-nano with expert_helper_pci: shared prefill steps run at the same time as decode
    // rounds, and the rounds beside a step count towards mixed_forward_rounds. False takes turns.
    // Other targets always do.
    bool prefill_overlap = true;
    // With prefill_overlap: the SMs of the RTX 5090 that prefill steps may occupy, also while
    // nothing decodes; the device rounds it to what it supports. 0 for all.
    std::uint32_t prefill_overlap_sms = 0;
    // With prefill_overlap: remaining suffixes of at least this many tokens run beside decode
    // rounds; shorter ones run alone. Unset uses mixed_forward_min_tokens, which still decides
    // which requests may interrupt a long prompt.
    std::optional<std::uint32_t> prefill_overlap_min_tokens;
    // With prefill_overlap: prefill makes room for decode rounds on the expert helper, too. The
    // results do not depend on it.
    bool prefill_helper_yields = true;
    // Retained-idle eviction to RAM, in seconds, for the paged-Program identities
    // (qwen3.8-flash-next, qwen4-35b-a3b and mistral5-nano). Unset selects 30 for them with RAM
    // enabled, otherwise 0. Explicit nonzero values require such an identity and the RAM tier; 0
    // disables it.
    std::optional<std::uint32_t> kv_idle_timeout;
    // Paged-Program idle expiry stops once the KV extents the expert cache can hold cover its flex
    // demand (zero on qwen4-35b-a3b) plus this headroom in tokens, rounded up to whole extents.
    // Unset selects 200000; 0 evicts only to cover the demand. An explicit value requires a
    // paged-Program identity and an enabled idle timeout.
    std::optional<std::uint32_t> kv_idle_headroom;
    // Paged-Program idle expiry with an expert floor. While the KV extents the expert cache can
    // hold are fewer than kv_expert_floor tokens, rounded up to whole extents, every idle chat but
    // the newest leaves after kv_idle_floor_timeout seconds, whatever the demand. Otherwise a chat
    // whose last reply ended with a tool call stays kv_idle_tool_timeout seconds instead of
    // kv_idle_timeout. Unset selects 522240 tokens, 15 and 60 seconds for mistral5-nano with an
    // expert helper, and no floor and kv_idle_timeout for every ending elsewhere. Explicit values
    // require a paged-Program identity and an enabled idle timeout; the times are positive, and the
    // one below the floor is at most the other two.
    std::optional<std::uint32_t> kv_expert_floor;
    std::optional<std::uint32_t> kv_idle_floor_timeout;
    std::optional<std::uint32_t> kv_idle_tool_timeout;
    // Paged-Program identities: a local JSON-lines file that records every idle phase and what
    // fills the KV pool, without text or request ids, for tools/debug/kv_idle/analyze_idle_log.py.
    // Empty writes none.
    std::filesystem::path kv_idle_log_path;
    // Whether an idle log that cannot be opened stops the start; else a warning is printed.
    bool kv_idle_log_required         = true;
    std::size_t kv_ram_capacity_bytes = 0;
    // Retained system prefixes share the RAM budget; zero disables capture.
    std::uint32_t kv_ram_system_prompts = 0;
    std::size_t kv_disk_capacity_bytes  = 0;
    std::filesystem::path kv_disk_location;
    KvDiskCompress kv_disk_compress = KvDiskCompress::Off;
    // Filled from the loaded artifact at Engine construction for the KV-disk fingerprint.
    std::string model_id;
    std::string weights_id;
    std::string artifact_tensor_identity;
    // Automatic prefill-ladder marks; empty (the default) disables the ladder. Turn-rollback
    // and per-request pinned checkpoints do not depend on it.
    std::vector<std::uint32_t> context_checkpoint_marks;
    KvCacheStorage kv_cache = KvCacheStorage::Nvfp4;
    // Sage3-style FP4-PV compute recipe (SageAttention3): only issuable with KvCacheStorage::Nvfp4.
    bool sage_attn = false;
    // Prefill tile-skip on exact NVFP4 (not Sage3). 1.0 = dense. Mutually exclusive
    // with xattn_tau < 1. Requires kv_cache == Nvfp4 and sage_attn == false.
    float keep_frac = 1.0f;
    // XAttention mass threshold τ on exact NVFP4 prefill. 1.0 = dense. Mutually
    // exclusive with keep_frac < 1. Requires kv_cache == Nvfp4 and sage_attn == false.
    float xattn_tau = 1.0f;
    // Skip XAttention ranking at or below this cached length; short prefixes stay dense.
    std::int32_t xattn_min_len = 8192;
    SpeculativeOptions speculative;
    bool enable_vision  = false;
    bool use_cuda_graph = true;
    // Qwen4-family identities (qwen3.8-flash-next and qwen4-35b-a3b) only, and required by them:
    // the target's 8-bit n-gram (PLE) table file. Other targets reject a non-empty path.
    std::filesystem::path ngram_table_path;
    // Qwen4-family identities only: bytes of host RAM (records plus index) for a scale-ranked
    // subset of the n-gram table's rows, loaded at startup; 0 keeps every row on the SSD. Other
    // targets reject a nonzero value.
    std::uint64_t ngram_ram_capacity_bytes = 0;
    // mistral5-nano only: pinned host RAM for the routed-expert records its VRAM slots do not hold;
    // nullopt pins every one of them, a smaller pool leaves the rest to be read from the artifact
    // on demand. With expert_helper_pci it sizes the shared pool of copies of helper-owned records
    // instead, 8 GiB when unset, and the experts whose only home is host RAM are pinned besides.
    // Other targets reject a value.
    std::optional<std::uint64_t> expert_ram_capacity_bytes;
    // Qwen4-family identities only: stem for a private timestamped per-start directory of
    // cumulative routes-<sequence>-<unix seconds>.json snapshots. The stem itself is untouched. A
    // snapshot is added at startup, at settled five-minute boundaries and at clean shutdown.
    std::filesystem::path expert_route_profile_path;
    // Qwen4-family identities with DFlash2 and mistral5-nano with MTP only: numeric
    // speculative-round and request statistics, appended as JSONL (Flash-Next writes the online
    // picker's schema 1, qwen4-35b-a3b and mistral5-nano the chain controller's schema 3).
    std::filesystem::path speculation_log_path;
    // mistral5-nano with expert_helper_pci only: a local file of the server's own decode counts per
    // expert, read to place the experts and updated while serving; empty uses the compiled counts.
    std::filesystem::path expert_counts_path;
    // mistral5-nano with expert_helper_pci only: whether the primary's cache can take a copy of any
    // helper-owned expert, read back from its owning bank while serving, or only of those that
    // expert_ram_capacity_bytes holds in host RAM.
    bool expert_mirror_any = false;
    // mistral5-nano with MTP only: the logits of speculative rounds.
    OutputHead output_head = OutputHead::Bf16;
    // mistral5-nano with expert_helper_pci only: a local history of the server's expert use, one
    // JSON line of counts per ten minutes with decode rounds; empty for none.
    std::filesystem::path expert_counts_history_path;
    // Startup-selected gfx1201 expert helpers, in order: at most one for Flash-Next and two for
    // mistral5-nano. Full PCI domain:bus:device.function addresses, distinct after lowercase
    // normalization. An empty list keeps CUDA-only execution.
    std::vector<std::string> expert_helper_pci;
    // Omission uses serial. An explicit selection requires mistral5-nano and two helpers.
    std::optional<ExpertHelperDispatch> expert_helper_dispatch;
    // An explicit return mode (including serial) requires Nano with exactly two helpers.
    std::optional<ExpertHelperReturn> expert_helper_return;
    std::optional<RoutedPrepare> routed_prepare;
    // Flash-Next with expert_helper_pci only: static or adaptive expert residency.
    ExpertResidencyOptions expert_residency;
    // Qwen4-family identities only; unset selects 512 blocks. Other targets reject a value.
    std::optional<QsaSelectBudget> qsa_select_budget;
    // Qwen4-family identities only; unset uses the Program default. Other targets reject a value.
    std::optional<ExpertPrefillActivation> expert_prefill_activation;
    // Diagnostic baseline: disable repetition exclusions and internal regeneration,
    // without disabling tool grammar or changing the requested sampling law.
    bool generation_recovery = true;
    LoadProgress load_progress;
};

inline constexpr std::int32_t kDefaultXattnMinLen = 8192;

inline float parse_unit_interval_flag(const char* raw, const char* flag) {
    char* end          = nullptr;
    const float parsed = std::strtof(raw, &end);
    if (end == raw || *end != '\0' || !(parsed > 0.0f && parsed <= 1.0f)) {
        throw std::invalid_argument(std::string(flag) + " must be a float in (0, 1]");
    }
    return parsed;
}

inline void validate_sparse_attn_flags(KvCacheStorage kv_cache, bool sage_attn, float keep_frac,
                                       float xattn_tau) {
    if (!(keep_frac > 0.0f && keep_frac <= 1.0f)) {
        throw std::invalid_argument("--keep-frac must be a float in (0, 1]");
    }
    if (!(xattn_tau > 0.0f && xattn_tau <= 1.0f)) {
        throw std::invalid_argument("--xattn-tau must be a float in (0, 1]");
    }
    if (keep_frac < 1.0f && xattn_tau < 1.0f) {
        throw std::invalid_argument("--keep-frac and --xattn-tau are mutually exclusive");
    }
    if (sage_attn && (keep_frac < 1.0f || xattn_tau < 1.0f)) {
        throw std::invalid_argument(
            "--sage is exact-S3 only; --keep-frac / --xattn-tau require --kv-dtype nvfp4 without "
            "--sage");
    }
    if ((keep_frac < 1.0f || xattn_tau < 1.0f) && kv_cache != KvCacheStorage::Nvfp4) {
        throw std::invalid_argument("--keep-frac / --xattn-tau require --kv-dtype nvfp4");
    }
}

inline void validate_kv_system_prompt_options(std::size_t ram_capacity_bytes,
                                              std::uint32_t system_prompts) {
    if (system_prompts != 0 && ram_capacity_bytes == 0) {
        throw std::invalid_argument("--kv-ram-system-prompts requires --kv-ram-capacity");
    }
}

inline void validate_kv_disk_options(std::size_t ram_capacity_bytes,
                                     std::size_t disk_capacity_bytes,
                                     const std::filesystem::path& disk_location) {
    if (disk_capacity_bytes == 0) {
        if (!disk_location.empty()) {
            throw std::invalid_argument("--kv-disk-location requires --kv-disk-capacity");
        }
        return;
    }
    if (disk_location.empty()) {
        throw std::invalid_argument("--kv-disk-capacity requires --kv-disk-location");
    }
    if (ram_capacity_bytes == 0) {
        throw std::invalid_argument("--kv-disk-capacity requires --kv-ram-capacity > 0");
    }
}

enum class SamplingMode : std::uint8_t {
    Thinking,
    NonThinking,
};

// Immutable model-owned values used when a request does not override a sampling field. Seed is
// deliberately excluded: it is an execution choice rather than a model recommendation.
// p_less_temperature is the temperature p-less sampling uses when a request omits one, chosen
// per model by the ladder benchmark (docs/maintainer/ladder-benchmark.md); temperature and the
// truncation fields form the model's published conventional preset.
struct SamplingPreset {
    float p_less_temperature = 0.0F;
    float temperature        = 0.0F;
    std::int32_t top_k       = 0;
    float top_p              = 1.0F;
    float min_p              = 0.0F;
    float presence_penalty   = 0.0F;
    float frequency_penalty  = 0.0F;
};

struct ModelSamplingDefaults {
    SamplingPreset thinking;
    SamplingPreset non_thinking;

    [[nodiscard]] constexpr const SamplingPreset& for_mode(SamplingMode mode) const noexcept {
        return mode == SamplingMode::Thinking ? thinking : non_thinking;
    }
};

// Public request-side overrides. Omitted temperature uses the registered model/mode preset's
// p_less_temperature with p-less and its temperature otherwise. Explicit zero remains an override,
// including exact argmax.
struct SamplingOverrides {
    std::optional<float> temperature;
    std::optional<std::int32_t> top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<float> presence_penalty;
    std::optional<float> frequency_penalty;
    std::optional<std::uint64_t> seed;
    // Product-default process/request mode. False explicitly opts out. When true, Engine keeps
    // temperature and seed and ignores top-k, top-p, min-p, and presence/frequency penalties.
    bool p_less = true;
};

// Complete parameters after Engine resolution. Target runtimes consume only this type.
struct ResolvedSamplingParameters {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
    std::uint64_t seed      = 0;
    bool p_less             = false;
};

inline constexpr const char* kPLessSamplingIgnoredParamsWarning =
    "p-less sampling: top-p, top-k, min-p, presence penalty, and frequency penalty are ignored";

enum class OutputChannel : std::uint8_t {
    Content,
    Reasoning,
};

struct StopString {
    std::string text;
    OutputChannel channel  = OutputChannel::Content;
    bool include_in_output = false;
};

struct StopPolicy {
    std::vector<TokenId> token_ids;
    std::vector<StopString> strings;
    bool include_model_defaults = true;
    bool publish_stop_token     = false;
};

struct ExecutionOptions {
    SamplingOverrides sampling;
    std::uint32_t requested_output_tokens = 0;
    bool allow_prefix_reuse               = true;
    bool cache_write                      = true;
    bool capture_context_checkpoint       = false;
};

// Largest number of ranked alternatives a TokenLogprob carries.
inline constexpr std::uint32_t kMaximumTopLogprobs = 20;

struct OutputOptions {
    bool raw                     = false;
    bool preserve_special_tokens = false;
    // Set to report a TokenLogprob for every token published to a channel, each carrying this many
    // ranked alternatives, in [0, kMaximumTopLogprobs]. Unset reports none.
    std::optional<std::uint32_t> top_logprobs;
    // Newly generated reasoning-body IDs across all attempts; absent means unlimited.
    std::optional<std::uint32_t> thinking_token_budget;
};

struct RequestOptions {
    ExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
    std::uint64_t observation_id = 0; // Product request ID; zero omits step records.
};

// Owns a bounded host-input reservation whose lifetime may cross from request preparation into
// Engine execution. The concrete reservation is product-owned; Engine only releases it once the
// target reports that the retained host payload is no longer needed.
class HostInputLease {
public:
    HostInputLease() noexcept = default;

    explicit HostInputLease(std::shared_ptr<void> owner) noexcept : owner_(std::move(owner)) {}

    HostInputLease(HostInputLease&&) noexcept            = default;
    HostInputLease& operator=(HostInputLease&&) noexcept = default;

    HostInputLease(const HostInputLease&)            = delete;
    HostInputLease& operator=(const HostInputLease&) = delete;

    void reset() noexcept { owner_.reset(); }

    [[nodiscard]] explicit operator bool() const noexcept { return owner_ != nullptr; }

private:
    std::shared_ptr<void> owner_;
};

enum class MediaKind : std::uint8_t {
    Image,
    Video,
};

struct OwnedMedia {
    MediaKind kind = MediaKind::Image;
    std::vector<std::uint8_t> bytes;
    std::string media_type;
    std::string source_name;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

// Wire-independent conversation authority. Protocol adapters preserve these roles and their
// ordering; a target frontend owns any model-specific role lowering.
enum class ChatRole : std::uint8_t {
    System,
    Developer,
    User,
    Assistant,
    Tool,
};

enum class MessagePartKind : std::uint8_t {
    Text,
    Media,
};

struct MessagePart {
    MessagePartKind kind = MessagePartKind::Text;
    std::string text;
    OwnedMedia media;
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::vector<MessagePart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
};

// The reasoning efforts a chat template can name, in increasing order; each template offers the
// subset its PromptCapabilities report.
enum class ReasoningEffort : std::uint8_t {
    Low,
    Medium,
    High,
    XHigh,
    Max,
};

struct ReasoningEffortCapabilities {
    bool low    = false;
    bool medium = false;
    bool high   = false;
    bool xhigh  = false;
    bool max    = false;
    // The effort a request without one renders.
    std::optional<ReasoningEffort> default_effort;

    [[nodiscard]] constexpr bool supports(ReasoningEffort effort) const noexcept {
        switch (effort) {
        case ReasoningEffort::Low:
            return low;
        case ReasoningEffort::Medium:
            return medium;
        case ReasoningEffort::High:
            return high;
        case ReasoningEffort::XHigh:
            return xhigh;
        case ReasoningEffort::Max:
            return max;
        }
        return false;
    }
};

struct PromptCapabilities {
    bool enable_thinking = false;
    ReasoningEffortCapabilities reasoning_effort;
    // Decoding enforces a JSON schema only with OutputConstraint::strict; false means always.
    bool schema_enforcement_optional = false;
};

enum class OutputConstraintKind : std::uint8_t {
    JsonObject,
    JsonSchema,
    Grammar,
};

// Owns the schema JSON or XGrammar EBNF source (root rule: root). Constraints apply to answer
// content after reasoning; the Mistral v15 format admits one optional reasoning block before a
// JSON answer and takes no EBNF grammar. A generation prompt is required, and tool declarations
// are forbidden.
// Unsupported schemas/grammars fail preparation with InvalidOutputConstraint. Caller stops and
// output/context limits can truncate a valid prefix before the grammar completes.
struct OutputConstraint {
    OutputConstraintKind kind = OutputConstraintKind::JsonObject;
    std::string source;
    // For JsonSchema: whether decoding enforces the schema. Qwen formats always enforce it. The
    // Mistral v15 format follows mistral-common: a non-strict schema reaches the model only
    // through its settings, and decoding enforces a JSON object or array.
    bool strict = true;
};

enum class ToolChoiceKind : std::uint8_t {
    // Text, or optional text followed by one or more calls.
    Auto,
    // One or more calls, after optional reasoning (and, in the Mistral v15 format, optional
    // text, as mistral-common's grammar admits).
    Required,
    // As Required, but every call names `ToolChoice::function_name`.
    Named,
};

// Which calls a request with tools must make. The prompt declares every tool of
// `PromptOptions::tool_jsons` whatever the choice, as the reference formats do: only the output
// grammar narrows, so the rendered prompt and the KV prefix it reuses do not depend on the
// choice. A choice other than Auto requires tools, no output constraint and a generation prompt;
// preparation rejects a violation, or a Named choice of an undeclared tool, with
// InvalidToolSchema.
struct ToolChoice {
    ToolChoiceKind kind = ToolChoiceKind::Auto;
    // The forced tool's name for Named; empty otherwise.
    std::string function_name;
};

struct PromptOptions {
    bool add_generation_prompt = true;
    bool enable_thinking       = true;
    std::optional<ReasoningEffort> reasoning_effort;
    bool preserve_thinking = false;
    bool add_vision_id     = false;
    std::vector<std::string> tool_jsons;
    ToolChoice tool_choice;
    std::optional<OutputConstraint> output_constraint;
};

struct PromptInput {
    std::vector<ChatMessage> messages;
    PromptOptions options;
};

enum class RequestErrorKind : std::uint8_t {
    CacheWriteConflict,
    InvalidToolSchema,
    InvalidOutputConstraint,
    ContextLengthExceeded,
    MediaBudgetExceeded,
    Overloaded,
    QueueTimeout,
    Unavailable,
    RecoveryExhausted,
};

struct PromptSummary {
    std::uint32_t prompt_tokens = 0;
    bool has_media              = false;
};

enum class FinishReason : std::uint8_t {
    None,
    OutputLimit,
    ContextCapacity,
    StopToken,
    StopString,
    Cancelled,
};

struct TokenAlternative {
    TokenId token = 0;
    float logprob = 0.0F;
};

// One generated token under the model's next-token distribution: the log-softmax of the
// target model's logits at temperature 1 over the whole vocabulary, at the position that produced
// the token. Sampling temperature, truncation, penalties, and tool-grammar masks do not
// participate, so a token the sampler was steered to can carry a low logprob. With speculative
// decoding the distribution is the target model's, never the draft's.
struct TokenLogprob {
    TokenId token = 0;
    float logprob = 0.0F;
    // The first top_count entries are the most likely tokens, most likely first, with the lower
    // token id first among equal logits.
    std::array<TokenAlternative, kMaximumTopLogprobs> top{};
    std::uint32_t top_count = 0;

    [[nodiscard]] std::span<const TokenAlternative> alternatives() const noexcept {
        return std::span<const TokenAlternative>(top.data(), top_count);
    }
};

struct OutputDelta {
    OutputChannel channel = OutputChannel::Content;
    std::string text;
    // With OutputOptions::top_logprobs: the tokens committed to this channel by the round that
    // produced the delta. A publication gate may withhold records with their text and release
    // them unchanged in a later delta. Records are token-aligned rather than text-aligned: text
    // held back for a stop-string or UTF-8 boundary arrives in a later delta, so text may be empty
    // here, and a token trimmed by a stop string still has its record. Tokens that publish to no
    // channel (reasoning markers, tool-call markup, stop tokens whose text is not published) have
    // no record; raw output publishes stop-token text, so those tokens have content records.
    std::vector<TokenLogprob> logprobs;
};

enum class OutputDelivery : std::uint8_t {
    TerminalOnly,
    Streaming,
};

enum class RecoveryEventKind : std::uint8_t {
    CycleExclusion,
    RetryTriggered,
    RetryStarted,
    RetryPrefillComplete,
    ReplayDiscarded,
    Finished,
    Exhausted,
    // A loop was cut and the attempt continues before it.
    LoopCut,
    // A short exact loop was found but runs on.
    LoopKept,
};

// Positions count the attempt's generated tokens.
struct ShortLoopEvidence {
    // One-based position of the first repeated token, and the unit's length.
    std::size_t position = 0;
    std::uint32_t period = 0;
    // Repeated tokens when the loop was proved.
    std::uint32_t repeated = 0;
    // The attempt's tokens that remain, an appended reasoning close excluded.
    std::size_t kept_tokens = 0;
};

// Host-only diagnostics, never model output. Delivered by wait() on its caller thread,
// including for TerminalOnly requests. Counts are cumulative across internal retries.
struct RecoveryEvent {
    RecoveryEventKind kind = RecoveryEventKind::CycleExclusion;
    std::string cause;
    std::uint32_t attempts                   = 0;
    std::uint32_t cycle_exclusions           = 0;
    std::uint32_t discarded_tool_calls       = 0;
    std::uint32_t discarded_reasoning_tokens = 0;
    std::uint32_t framing_repairs            = 0;
    std::uint32_t discarded_content_tokens   = 0;
    std::size_t generated_tokens             = 0;
    std::uint32_t remaining_tokens           = 0;
    // Present on RetryStarted: the actual complete profile for that attempt.
    std::optional<ResolvedSamplingParameters> sampling;
    std::optional<bool> enable_thinking;
    // Present on LoopKept, and on LoopCut for a short loop.
    std::optional<ShortLoopEvidence> loop;
};

class OutputSink {
public:
    virtual ~OutputSink()                   = default;
    virtual void publish(OutputDelta delta) = 0;

    virtual void recovery_event(const RecoveryEvent&) {}
};

class CancellationView {
public:
    CancellationView() = default;
    explicit CancellationView(std::function<bool()> requested);

    [[nodiscard]] bool requested() const;
    [[nodiscard]] bool armed() const noexcept;

private:
    std::function<bool()> requested_;
};

struct QueueWaitSeconds {
    double prefill_owner = 0.0;
    double no_free_lane  = 0.0;
    double kv_admission  = 0.0;
    double other         = 0.0;
};

struct PrefillStepObservation {
    std::uint64_t request_id        = 0;
    std::uint64_t timestamp_unix_ms = 0;
    std::uint32_t lane              = 0;
    std::uint32_t tokens            = 0;
    std::uint32_t context_tokens    = 0;
    std::uint32_t chunk_tokens      = 0;
    std::uint32_t pending_requests  = 0;
    // Prepared prompt lengths are upper bounds: no prefix lookup runs for these diagnostics.
    std::array<std::uint32_t, 6> pending_prompt_buckets{};
    std::array<std::uint32_t, 6> pending_known_suffix_buckets{};
    bool decode_overlap          = false;
    double wall_seconds          = 0.0;
    double route_id_wait_seconds = 0.0;
    double helper_join_seconds   = 0.0;
};

struct ServingLatency {
    double decode_round_median_seconds     = 0.0;
    double decode_round_p99_seconds        = 0.0;
    double committed_token_gap_p99_seconds = 0.0;
};

enum class PrefillChunkUpdate : std::uint8_t { Applied, InvalidSize, Unsupported };

struct GenerationTimings {
    double prepare_seconds     = 0.0;
    double first_token_seconds = 0.0;
    double vision_seconds      = 0.0;
    double prefill_seconds     = 0.0;
    double decode_seconds      = 0.0;
    double total_seconds       = 0.0;
    // Prefill throughput over the trailing window (<= 1s) of prefill execution, i.e. the
    // steady-state rate once warm. Degenerates to the overall prefill average when the
    // prefill is shorter than the window. 0 when prefill did not process prompt tokens
    // (fully reused prefix).
    double prefill_tail_tok_s    = 0.0;
    double prefill_tail_window_s = 0.0;
    // Wall from Engine submit until the request leaves the pending FIFO with a lane.
    // A cache-restore fallback that requeues adds the later pending interval and
    // does not include copy-hold.
    double queued_seconds = 0.0;
    QueueWaitSeconds queue_wait;
    std::uint32_t prefill_steps          = 0;
    double admission_setup_seconds       = 0.0;
    double resident_prefix_setup_seconds = 0.0;
    double first_token_setup_seconds     = 0.0;
    // Wall spent inside copy-hold (victim spill and RAM/disk restore), including
    // resumes, until prefill or the first decode unit starts. 0 if the request
    // never entered copy-hold. This is blocked wall, not CUDA copy elapsed.
    double copy_hold_seconds = 0.0;
};

struct SpeculativeStats {
    SpeculativeBackend backend    = SpeculativeBackend::None;
    bool enabled                  = false;
    std::uint32_t draft_window    = 0;
    std::uint64_t rounds          = 0;
    std::uint64_t drafted_tokens  = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t fallback_steps  = 0;
    std::vector<std::uint64_t> accepted_per_position;
    std::uint32_t live_draft_tokens = 0; // last live K used this request
    // DFlash2 draft temperature of the request's last p-less chain round, calibrated or pinned;
    // 0 when the request ran none (greedy drafts, packed-tree rounds, or another backend).
    float p_less_draft_temperature = 0.0F;
    std::vector<std::uint64_t> rounds_per_draft; // index = K, size N+1
};

enum class PrefixReusePath : std::uint8_t {
    FullReset,
    AppendAtFrontier,
    RestoreTurnCheckpoint,
    RestoreResponseCheckpoint,
    RestoreContextCheckpoint,
    RestoreTurnRollback,
};

enum class PrefixReuseSource : std::uint8_t {
    None,
    VramResident,
    HostRam,
    HostDisk,
};

struct GenerationRecoveryStats {
    std::uint32_t attempts             = 0;
    std::uint32_t discarded_tool_calls = 0;
    // Generated reasoning omitted from internal retry context, not retracted
    // from the published response or removed from completion-token usage.
    std::uint32_t discarded_reasoning_tokens = 0;
    std::uint32_t prefill_samples            = 0;
    std::uint64_t prefill_tokens             = 0;
    double prepare_seconds                   = 0.0;
    double prefill_seconds                   = 0.0;
    // True exclusion count for the request. RecoveryEvent CycleExclusion lines are
    // powers-of-two samples and are not this total.
    std::uint32_t cycle_exclusions = 0;
    // Loops cut from reasoning, those that closed it instead, and looping tool calls that were
    // drawn again. None of them consumes an attempt.
    std::uint32_t reasoning_loop_cuts   = 0;
    std::uint32_t reasoning_loop_closes = 0;
    std::uint32_t tool_loop_redraws     = 0;

    [[nodiscard]] std::uint32_t loop_cuts() const noexcept {
        return reasoning_loop_cuts + reasoning_loop_closes + tool_loop_redraws;
    }

    // Corroborated reasoning replay omitted from answer publication; tokens remain in usage/KV.
    std::uint32_t framing_repairs          = 0;
    std::uint32_t discarded_content_tokens = 0;
};

struct ReasoningLimitForcedToken {
    std::uint32_t generated_token_index = 0;
    TokenId token                       = 0;
    std::optional<float> target_logprob{};
};

struct ReasoningLimitStats {
    std::uint32_t budget_tokens = 0;
    std::uint32_t used_tokens   = 0;
    std::uint32_t forced_closes = 0;
    std::uint32_t retries       = 0;
    bool limit_reached          = false;
    std::vector<ReasoningLimitForcedToken> forced_tokens{};
};

class RequestError final : public std::invalid_argument {
public:
    RequestError(RequestErrorKind kind, const std::string& message,
                 const GenerationRecoveryStats& recovery = {})
        : std::invalid_argument(message), kind_(kind), recovery_(recovery) {}

    [[nodiscard]] RequestErrorKind kind() const noexcept { return kind_; }

    [[nodiscard]] const GenerationRecoveryStats& recovery() const noexcept { return recovery_; }

    [[nodiscard]] const ReasoningLimitStats& reasoning_limit() const noexcept {
        return reasoning_limit_;
    }

    void set_reasoning_limit(ReasoningLimitStats stats) { reasoning_limit_ = std::move(stats); }

private:
    ReasoningLimitStats reasoning_limit_;
    RequestErrorKind kind_;
    GenerationRecoveryStats recovery_;
};

struct GenerationResult {
    PromptSummary prompt;
    std::vector<TokenId> generated_token_ids;
    std::string content;
    std::string reasoning;
    // Every OutputDelta::logprobs record of the request per channel, in generation order; empty
    // without OutputOptions::top_logprobs.
    std::vector<TokenLogprob> content_logprobs;
    std::vector<TokenLogprob> reasoning_logprobs;
    // Complete, schema-validated calls. Tool markup is not streamed as content.
    std::vector<ToolCall> tool_calls;
    // Diagnostic names only when tools were not declared; never executable.
    std::vector<std::string> undeclared_tool_call_names;
    GenerationRecoveryStats recovery;
    ReasoningLimitStats reasoning_limit;
    std::uint32_t reasoning_tokens     = 0;
    FinishReason finish_reason         = FinishReason::None;
    std::uint32_t reused_prompt_tokens = 0;
    // Tokens restored from a retained system-prefix RAM entry.
    std::uint32_t system_prompt_cache_hit_tokens = 0;
    PrefixReusePath prefix_reuse_path            = PrefixReusePath::FullReset;
    PrefixReuseSource prefix_reuse_source        = PrefixReuseSource::None;
    // Absolute staged-checkpoint head frontiers this request restored or wrote;
    // 0 if none. restored is the matching ladder or turn-rollback F (the same
    // length as reused_prompt_tokens on those paths). captured is the advertised
    // ladder freeze, occupy-append rollback pin, or exact-hit request pin written
    // this request.
    std::uint32_t captured_context_checkpoint_tokens = 0;
    std::uint32_t restored_context_checkpoint_tokens = 0;
    // CUDA D2H/H2D elapsed for this request's admission spills and RAM restore.
    double kv_ram_save_seconds = 0;
    double kv_ram_load_seconds = 0;
    // Disk spill I/O harvested onto this request (emergency/idle overlap). Restore
    // load is the host wall from the first live SSD read of this request's restore
    // until the last page or state object has arrived in the pinned host window.
    // h2d is the host wall from that last host arrival until copy_stream copies_done
    // (page and state H2D that remain after SSD is idle, not overlapped copy time).
    double kv_disk_save_seconds = 0;
    double kv_disk_load_seconds = 0;
    double kv_disk_h2d_seconds  = 0;
    GenerationTimings timings;
    SpeculativeStats speculative;
};

struct ArenaMemorySummary {
    std::size_t capacity_bytes  = 0;
    std::size_t used_bytes      = 0;
    std::size_t peak_used_bytes = 0;
};

// Separate helper-device accounting; never added to primary CUDA free memory or KV capacity.
// cuda_device_bytes is already included in workspace; mailbox_host_bytes is additional pinned RAM.
struct ExpertHelperMemorySummary {
    std::size_t free_at_start_bytes    = 0;
    std::size_t reserve_bytes          = 0;
    std::size_t record_bytes           = 0;
    std::size_t nonrecord_device_bytes = 0;
    std::size_t cuda_device_bytes      = 0;
    std::size_t mailbox_host_bytes     = 0;
    // NVFP4, F3G32, respectively.
    std::array<std::int32_t, 2> record_counts{};
};

struct MemorySummary {
    int device                                = 0;
    std::uint32_t max_context                 = 0;
    KvCapacityMode kv_capacity_mode           = KvCapacityMode::Explicit;
    std::uint32_t kv_capacity                 = 0; // Resolved page-aligned Main KV capacity.
    std::uint32_t kv_capacity_page_groups     = 0;
    std::uint32_t kv_capacity_max_page_groups = 0;
    KvCacheStorage kv_cache                   = KvCacheStorage::Nvfp4;
    ArenaMemorySummary weights;
    ArenaMemorySummary sequence;
    ArenaMemorySummary workspace;
    ArenaMemorySummary request_transient;
    std::size_t minimum_runtime_reservation_bytes = 0;
    std::size_t kv_capacity_increment_bytes       = 0;
    std::size_t runtime_reservation_bytes         = 0;
    std::size_t available_after_weights_bytes     = 0;
    std::size_t available_after_startup_bytes     = 0;
    std::size_t kv_capacity_headroom_bytes        = 0;
    std::size_t planned_slack_bytes               = 0;
    std::size_t workspace_logical_peak_bytes      = 0;
    std::size_t cuda_graph_allowance_bytes        = 0;
    std::size_t cuda_graph_observed_bytes         = 0;
    std::size_t kv_payload_bytes                  = 0;
    // Device expert cache of a target with host-resident routed experts (0 otherwise): the
    // bytes of its own slot allocations, and the capacity of its slots over KV-pool pages, which
    // it holds only while no request reserves them (the KV pool takes them back on demand). The
    // second lies inside kv_payload_bytes and is an upper bound, not the current holding.
    std::size_t expert_cache_bytes      = 0;
    std::size_t expert_cache_flex_bytes = 0;
    // Routed experts in fixed slot pools (0 otherwise): the record bytes in device slots, those in
    // pinned host memory the experts read through mapped memory, and those neither holds, read
    // from the artifact file on demand. Qwen4-35B-A3B places its records once at startup, the
    // coldest by its compiled prior in host memory, and reads none from the file; mistral5-nano's
    // device slots are a recency cache over its host pool, and these are its startup split.
    std::size_t expert_resident_bytes = 0;
    std::size_t expert_tail_bytes     = 0;
    std::size_t expert_file_bytes     = 0;
    // Flash-Next flex region of the KV pool and the cache's static demand for it, in extents
    // (0 otherwise): the extents the pool can lend, and those that hold the admittable F3
    // records beyond the fixed slots, bounded by the region.
    std::uint32_t expert_flex_region_extents = 0;
    std::uint32_t expert_flex_demand_extents = 0;
    // Absent when the helper is disabled, in either build configuration.
    std::optional<ExpertHelperMemorySummary> expert_helper;
    // Pinned host memory for checkpoint images (per-lane rewrite images plus the
    // context-checkpoint head pool), allocated and prefaulted at startup, separate from
    // kv_ram_capacity_bytes.
    std::size_t checkpoint_image_host_bytes = 0;
    std::size_t checkpoint_image_pool_heads = 0;
    std::size_t kv_ram_capacity_bytes       = 0;
    // Live host-RAM residents only (claimed included). Not pinned-arena occupancy;
    // a retired copy may still occupy the pin until its D2H/H2D event is reaped.
    std::size_t kv_ram_used_bytes      = 0;
    std::size_t kv_ram_entry_count     = 0;
    std::size_t kv_disk_capacity_bytes = 0;
    std::size_t kv_disk_used_bytes     = 0;
    std::size_t kv_disk_entry_count    = 0;
};

// Monotonic execution counters plus fieldwise-concurrent live scheduler gauges. A returned value is
// race-free but is not a multi-field transaction with one boundary identity. Consumers derive
// interval throughput from the monotonic counters and their own monotonic wall time.
// Cause of a KV disk-tier drop; indexes RuntimeStats::kv_disk_drop_reasons.
enum class KvDiskDropReason : std::uint8_t {
    IndexLoad,       // a stored entry was rejected while loading the index
    Persist,         // a manifest write or directory fsync failed
    NoteAlloc,       // bookkeeping for a new RAM entry could not allocate
    SpillNoRoom,     // the filesystem lacks room for a cache write and its metadata
    SpillNoCapacity, // capacity eviction could not free enough pack-file bytes
    SpillFailed,     // a spill failed while preparing, starting, or writing
    ReclaimUnsaved,  // a non-durable RAM entry was evicted without a disk copy
    OptionalAlloc,   // an optional prefetch or idle spill could not allocate
    PageJob,         // a page read or write job failed
    RestoreFailed,   // a disk restore failed
    Count,
};

inline constexpr std::size_t kKvDiskDropReasonCount =
    static_cast<std::size_t>(KvDiskDropReason::Count);

[[nodiscard]] constexpr std::string_view
kv_disk_drop_reason_name(KvDiskDropReason reason) noexcept {
    switch (reason) {
    case KvDiskDropReason::IndexLoad:
        return "index_load";
    case KvDiskDropReason::Persist:
        return "persist";
    case KvDiskDropReason::NoteAlloc:
        return "note_alloc";
    case KvDiskDropReason::SpillNoRoom:
        return "spill_no_room";
    case KvDiskDropReason::SpillNoCapacity:
        return "spill_no_capacity";
    case KvDiskDropReason::SpillFailed:
        return "spill_failed";
    case KvDiskDropReason::ReclaimUnsaved:
        return "reclaim_unsaved";
    case KvDiskDropReason::OptionalAlloc:
        return "optional_alloc";
    case KvDiskDropReason::PageJob:
        return "page_job";
    case KvDiskDropReason::RestoreFailed:
        return "restore_failed";
    case KvDiskDropReason::Count:
        break;
    }
    return "unknown";
}

// Routed-expert record lookups of one traffic class since startup, by where each record was read.
// A lookup is one routed record resolved for one MoE layer of a forward call, however many of its
// tokens route to it: a decode, verification or draft call resolves each layer once, and so does a
// prefill step, whose sub-chunks all read the records it resolved.
struct RoutedExpertLookups {
    std::uint64_t vram_hits    = 0; // the record's own VRAM slot
    std::uint64_t copy_hits    = 0; // a copy of a host record in a slot of a lent KV extent
    std::uint64_t promotions   = 0; // a host record copied into a VRAM or copy slot for the call
    std::uint64_t mapped_reads = 0; // a host record read in place through its mapped address
};

// Queue stops on one helper since startup, by trigger. These are lower bounds because the
// driver can drop events. One stop can be reported on more than one helper.
struct HelperQueueEvictions {
    // The kernel invalidated host pages of a range that a helper maps through a registration, as
    // when it unmaps or moves one. This count stays constant while the host leaves that memory in
    // place.
    std::uint64_t userptr = 0;
    // Every other trigger: a move of device memory, GPU suspend, checkpointing, shared virtual
    // memory migration.
    std::uint64_t other = 0;
};

// Indexed by startup flag order; absent entries have no reported counts.
using HelperQueueEvictionStats = std::array<std::optional<HelperQueueEvictions>, 2>;

// The routed-expert residency of a target whose expert records live in a VRAM cache over pinned
// host memory and the artifact (mistral5-nano). Counters are cumulative since startup; slot counts
// are current.
struct RoutedExpertStats {
    RoutedExpertLookups decode;  // decode, verification and draft calls
    RoutedExpertLookups prefill; // prompt chunks and scoring
    // Decode promotions that moved a VRAM slot's record back to the host pool.
    std::uint64_t decode_evictions = 0;
    // Records read from the artifact into the host pool on demand, because neither tier held them,
    // and the wall time of those reads; the startup placement's reads are not counted.
    std::uint64_t file_reads   = 0;
    double file_read_seconds   = 0;
    std::uint64_t record_bytes = 0;
    std::uint32_t records      = 0;
    // VRAM slots including the spare slots promotions and prefill staging write, the pinned host
    // slots, and the copy slots of KV extents the pool currently lends.
    std::uint32_t vram_slots  = 0;
    std::uint32_t spare_slots = 0;
    std::uint32_t host_slots  = 0;
    std::uint32_t copy_slots  = 0;
    HelperQueueEvictionStats helper_queue_evictions{};
    // Settled decode/verification rounds that issued a concurrent helper receive (Nano only).
    std::uint64_t concurrent_receive_rounds = 0;
};

struct RuntimeStats {
    // Actual prompt tokens evaluated by prefill; resident prefix hits are excluded.
    std::uint64_t computed_prefill_tokens = 0;
    // Completed prefill observations discarded because the serving handoff was full.
    std::uint64_t prefill_step_records_dropped = 0;
    // Tokens committed by decode rounds; the first token emitted by prefill is excluded.
    std::uint64_t committed_decode_tokens = 0;
    // Decode batch executions and the sum of their batch sizes.
    std::uint64_t decode_rounds     = 0;
    std::uint64_t decode_row_rounds = 0;
    // Widest decode batch execution: its resolved rows times its per-row token stride
    // (BatchedGeneratedRound::row_stride). Flash-Next reports the round's verification width (1
    // for plain decode), so this is the most packed columns one round evaluated; the 27B target
    // reports its storage verify width instead. A mixed round's prefill owner is not counted.
    std::uint32_t widest_decode_round_tokens = 0;
    // Decode rounds that also evaluate a prefill owner in the target forward.
    std::uint64_t mixed_decode_rounds            = 0;
    std::uint32_t running_requests               = 0;
    std::uint32_t prefilling_requests            = 0;
    std::uint32_t decode_ready_requests          = 0;
    std::uint32_t waiting_requests               = 0;
    std::uint32_t kv_execution_window_tokens     = 0;
    std::uint32_t kv_growth_blocked_requests     = 0;
    std::uint32_t kv_suspended_requests          = 0;
    std::uint64_t kv_window_extensions           = 0;
    std::uint64_t kv_live_suspensions            = 0;
    std::uint64_t kv_live_resumes                = 0;
    std::uint32_t kv_ram_system_prompt_limit     = 0;
    std::size_t kv_ram_system_prompt_entries     = 0;
    std::size_t kv_ram_system_prompt_used_bytes  = 0;
    std::uint64_t kv_ram_system_prompt_restores  = 0;
    std::uint64_t kv_ram_system_prompt_evictions = 0;
    std::uint64_t kv_ram_captures                = 0;
    std::uint64_t kv_ram_restores                = 0;
    std::uint64_t kv_ram_evictions               = 0;
    std::uint64_t kv_ram_drops                   = 0;
    double kv_ram_save_seconds                   = 0;
    double kv_ram_load_seconds                   = 0;
    std::size_t kv_ram_capacity_bytes            = 0;
    std::size_t kv_ram_used_bytes                = 0;
    std::size_t kv_ram_entry_count               = 0;
    std::uint64_t kv_disk_captures               = 0;
    std::uint64_t kv_disk_restores               = 0;
    std::uint64_t kv_disk_evictions              = 0;
    std::uint64_t kv_disk_drops                  = 0;
    std::array<std::uint64_t, kKvDiskDropReasonCount> kv_disk_drop_reasons{};
    double kv_disk_save_seconds        = 0;
    double kv_disk_load_seconds        = 0;
    std::size_t kv_disk_capacity_bytes = 0;
    std::size_t kv_disk_used_bytes     = 0;
    std::size_t kv_disk_entry_count    = 0;
    // Live disk work is independent of scheduler occupancy. Save time is the full elapsed
    // lifetime of completed spills, not time spent blocking requests in an observer interval.
    bool kv_disk_spill_active            = false;
    bool kv_disk_defrag_active           = false;
    std::size_t kv_disk_storage_bytes    = 0;
    bool kv_disk_restore_active          = false;
    std::size_t kv_disk_pending_jobs     = 0;
    double kv_disk_spill_elapsed_seconds = 0;
    // Physical page groups in each pool. capacity is the pool size, entitled is
    // the admission reservation, mapped is materialized pages, and free is the
    // unmapped remainder. spec is the MTP/DFlash pool and stays 0 without one.
    std::uint32_t gpu_kv_main_capacity_pages = 0;
    std::uint32_t gpu_kv_main_entitled_pages = 0;
    std::uint32_t gpu_kv_main_mapped_pages   = 0;
    std::uint32_t gpu_kv_main_free_pages     = 0;
    std::uint32_t gpu_kv_spec_capacity_pages = 0;
    std::uint32_t gpu_kv_spec_entitled_pages = 0;
    std::uint32_t gpu_kv_spec_mapped_pages   = 0;
    std::uint32_t gpu_kv_spec_free_pages     = 0;
    // Process-monotonic host wall from the last SSD byte of a disk restore until
    // that restore's H2D completes. Folded from harvested copy seconds.
    double kv_disk_h2d_seconds = 0;
    // RAM or disk restore failed and the request was requeued for cold prefill.
    std::uint64_t kv_cache_fallbacks = 0;
    // Present only for a target with a routed-expert record residency (RoutedExpertStats).
    std::optional<RoutedExpertStats> routed_experts;
};

enum class ScoreSchedule : std::uint8_t {
    Prefill,
    Decode,
};

[[nodiscard]] inline const char* score_schedule_name(ScoreSchedule schedule) noexcept {
    switch (schedule) {
    case ScoreSchedule::Prefill:
        return "prefill";
    case ScoreSchedule::Decode:
        return "decode";
    }
    return "unknown";
}

struct ScoreOptions {
    ScoreSchedule schedule = ScoreSchedule::Prefill;
    // nullopt: skip the first prompt_tokens/2 positions so scored tokens have KV context.
    // 0: score every teacher-forced position except the last prompt token.
    std::optional<std::uint32_t> skip_tokens;
};

// Teacher-forced NLL at or above this is reported as a terrible token (p <= exp(-10) ≈ 4.5e-5).
inline constexpr double kScoreTerribleNll = 10.0;

struct ScoreResult {
    ScoreSchedule schedule        = ScoreSchedule::Prefill;
    std::uint32_t prompt_tokens   = 0;
    std::uint32_t skip_tokens     = 0;
    std::uint32_t tokens_scored   = 0;
    std::uint32_t non_finite      = 0;
    std::uint32_t terrible_tokens = 0;
    double sum_nll                = 0.0;
    double mean_nll               = 0.0;
    double max_nll                = 0.0;
    double perplexity             = 0.0;
    double score_seconds          = 0.0;
    std::vector<float> token_nlls;
};

struct LoadSummary {
    std::string target;
    std::string model_id;
    std::string weights_id;
    // Whether the loaded target captures CUDA Graphs (qwen3.8-27b follows
    // EngineOptions::use_cuda_graph, the Qwen4-family targets always do and mistral5-nano never
    // does), and whether EngineOptions::keep_frac and xattn_tau apply to it (qwen3.8-27b with
    // NVFP4 KV and without Sage attention; every other target rejects them).
    bool cuda_graphs                   = false;
    bool sparse_attention              = false;
    double load_seconds                = 0.0;
    double upload_seconds              = 0.0;
    std::uint64_t artifact_bytes_read  = 0;
    std::uint64_t host_to_device_bytes = 0;
    std::uint64_t mapped_host_bytes    = 0;
    std::uint64_t peak_staging_bytes   = 0;
    std::size_t tensor_count           = 0;
    std::size_t resource_count         = 0;
};

} // namespace ninfer
