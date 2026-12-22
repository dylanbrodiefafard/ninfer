#pragma once

#include "ninfer/stall_histogram_snapshot.h"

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

// The Engine transports up to 16 requests; Qwen's request and graph geometry remains at 12.
inline constexpr std::uint32_t kMaximumConcurrency      = 16;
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

enum class KvCacheStorage : std::uint8_t {
    BFloat16,
    Int8Group64,
    Nvfp4,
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
    // Private artifact/state tag. Product entry points reject MTP execution.
    Mtp,
    DFlash,
    // The DeepSeek-V4.1-Flash DSpark drafter (its dspark/ companion).
    DSpark,
};

inline void validate_speculative_backend(SpeculativeBackend backend) {
    switch (backend) {
    case SpeculativeBackend::None:
    case SpeculativeBackend::DFlash:
    case SpeculativeBackend::DSpark:
        return;
    case SpeculativeBackend::Mtp:
        throw std::invalid_argument(
            "MTP execution is disabled; use DFlash, DSpark or ordinary decoding");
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
    // Startup-only: capture extra K arms and select live K from measured target-specific
    // throughput.
    bool adaptive_draft = false;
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

// deepseek-v4.1-flash: how prefill runs a prompt. Full runs all 40 layers over every prompt token
// (the reference model's forward). DecoderReplay is decoder SWA bounded replay: layers 0..19 and
// layer 20's compressed KV and index keys run over every prompt token, layers 20..39 only over the
// last 128, whose sliding windows are truncated at the first of them (an approximation the model
// was post-trained on; about half the prefill work of a long prompt). DecoderReplay requires
// helper-free execution.
enum class PrefillMode : std::uint8_t {
    Full,
    DecoderReplay,
};

// Parses `--prefill-mode`: full or replay.
[[nodiscard]] inline PrefillMode parse_prefill_mode_flag(std::string_view raw) {
    if (raw == "full") { return PrefillMode::Full; }
    if (raw == "replay") { return PrefillMode::DecoderReplay; }
    throw std::invalid_argument("--prefill-mode must be full or replay");
}

// qwen3.8-flash-next with two expert helpers only: how startup picks the hot helper, the one that
// holds the hottest records outside the RTX 5090. Auto ranks each helper's PCIe path to its root
// port by its slowest link (maximum speed times trained width) and takes the first address on a
// tie; Ordered makes the first address hot and fails startup when its path is slower than the
// second's. The rule never runs with one helper, and naming it with fewer than two is rejected.
enum class ExpertHelperRoles : std::uint8_t { Auto, Ordered };

// Parses `--expert-helper-roles`: auto or ordered.
[[nodiscard]] inline ExpertHelperRoles parse_expert_helper_roles_flag(std::string_view raw) {
    if (raw == "auto") { return ExpertHelperRoles::Auto; }
    if (raw == "ordered") { return ExpertHelperRoles::Ordered; }
    throw std::invalid_argument("--expert-helper-roles must be auto or ordered");
}

// qwen3.8-flash-next with an expert helper only: whether routed-expert records keep their startup
// placement for the process lifetime (Static) or move between the RTX 5090, the helper and host
// RAM while serving (Adaptive), and adaptive residency's startup parameters; an unset parameter
// keeps the target's default (docs/cli.md).
enum class ExpertResidency : std::uint8_t { Static, Adaptive };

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

// Fixed planning inputs for in-tree DeepSeek pair qualification. These budgets cover routed IQ
// records (durable and mirrored) after all other reservations, in primary/Hot/Cold role order.
struct DeepSeekExpertPairBudget {
    std::uint64_t primary_bytes;
    std::uint64_t hot_bytes;
    std::uint64_t cold_bytes;
};

// deepseek-v4.1-flash with two static expert helpers only: how startup divides the records outside
// the RTX 5090. Ranked keeps contiguous bands of the global hit ranking, so a layer can leave one
// helper without records; LayerBalanced divides every layer by the helpers' expected busy times.
enum class ExpertPairSplit : std::uint8_t { Ranked, LayerBalanced };

// Parses `--expert-pair-split`: ranked or layer-balanced.
[[nodiscard]] inline ExpertPairSplit parse_expert_pair_split_flag(std::string_view raw) {
    if (raw == "ranked") { return ExpertPairSplit::Ranked; }
    if (raw == "layer-balanced") { return ExpertPairSplit::LayerBalanced; }
    throw std::invalid_argument("--expert-pair-split must be ranked or layer-balanced");
}

// deepseek-v4.1-flash with two static expert helpers only: MiB of each helper's record budget that
// startup leaves unallocated, beside the helper's measured reserve. The largest value is the
// default.
inline constexpr std::uint32_t kMinExpertHelperMarginMib     = 64;
inline constexpr std::uint32_t kDefaultExpertHelperMarginMib = 512;

// Parses `--expert-helper-margin`: a decimal MiB count in [kMinExpertHelperMarginMib,
// kDefaultExpertHelperMarginMib].
[[nodiscard]] inline std::uint32_t parse_expert_helper_margin_flag(std::string_view raw) {
    std::uint32_t mib       = 0;
    const char* const begin = raw.data();
    const char* const end   = begin + raw.size();
    const auto [rest, code] = std::from_chars(begin, end, mib);
    if (code != std::errc() || rest != end || mib < kMinExpertHelperMarginMib ||
        mib > kDefaultExpertHelperMarginMib) {
        throw std::invalid_argument("--expert-helper-margin must be " +
                                    std::to_string(kMinExpertHelperMarginMib) + " to " +
                                    std::to_string(kDefaultExpertHelperMarginMib) + " MiB");
    }
    return mib;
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
    // Shared prefill step width: a multiple of 256, at most min(prefill_chunk, 4096).
    // Zero runs prefill-first. Otherwise remaining suffixes below mixed_forward_min_tokens
    // run exclusively; larger suffixes advance after mixed_forward_rounds decode rounds.
    // The threshold is evaluated after each chunk from the selected lane's actual frontier.
    // Zero threshold applies the configured cadence to every suffix and disables short-job
    // interruption. Eligible short text requests may interrupt a large owner on a spare lane.
    std::uint32_t mixed_forward            = 4096;
    std::uint32_t mixed_forward_rounds     = 12;
    std::uint32_t mixed_forward_min_tokens = 4096;
    // Flash-Next retained-idle eviction to RAM, in seconds. Unset selects 30 with RAM enabled,
    // otherwise 0. Explicit nonzero values require Flash-Next and the RAM tier; 0 disables it.
    std::optional<std::uint32_t> kv_idle_timeout;
    // Flash-Next idle expiry stops once the KV extents the expert cache can hold cover its flex
    // demand plus this headroom in tokens, rounded up to whole extents. Unset selects 200000; 0
    // evicts only to cover the demand.
    // An explicit value requires Flash-Next and an enabled idle timeout.
    std::optional<std::uint32_t> kv_idle_headroom;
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
    // qwen3.8-flash-next only, and required by it: the 8-bit n-gram (PLE) table file. Other
    // targets reject a non-empty path.
    std::filesystem::path ngram_table_path;
    // qwen3.8-flash-next and deepseek-v4.1-flash: bytes of host RAM for a ranked subset of the
    // n-gram table's rows (Flash-Next: records plus index, scale-ranked; DeepSeek: the Engram tier
    // file's hot rows), loaded at startup; 0 keeps every row on the SSD. Unset selects the
    // target's default (Flash-Next 0, DeepSeek 4 GiB). Other targets reject a value.
    std::optional<std::uint64_t> ngram_ram_capacity_bytes;
    // Flash-Next and DeepSeek: stem for a private timestamped per-start directory of cumulative
    // routes-<sequence>-<unix seconds>.json snapshots. The stem itself is untouched. A snapshot
    // is added at startup, at settled five-minute boundaries and at clean shutdown.
    std::filesystem::path expert_route_profile_path;
    // Flash-Next DFlash2 only. Numeric lane-round and request statistics, appended as JSONL.
    std::filesystem::path speculation_log_path;
    // Flash-Next and DeepSeek: up to two distinct full normalized PCI addresses for gfx1201
    // expert-compute helpers. Two addresses enter startup validation; Flash-Next then refuses
    // two-helper execution and DeepSeek runs its unqualified pair on qualifying links. Empty
    // leaves ordinary CUDA-only execution unchanged.
    std::vector<std::string> expert_helper_pcis;
    // With two expert helper addresses only: the role rule (ExpertHelperRoles); unset selects
    // Auto. A value with fewer than two addresses is rejected.
    std::optional<ExpertHelperRoles> expert_helper_roles;
    // Qualification only. When set, startup requires these exact planning budgets to fit;
    // otherwise it plans from the live available VRAM. Not exposed by CLI or serving.
    std::optional<DeepSeekExpertPairBudget> deepseek_expert_pair_budget;
    // Experimental DeepSeek-V4.1-Flash only: loans whole free KV extents to primary mirrors
    // of helper-owned records. KV reclaims the copies on reservation.
    bool expert_flex_mirrors = false;
    std::string expert_profile; // DeepSeek 1214 superset: empty selects the artifact default.
    // DeepSeek decomp with two static helpers only: the records the 5090 must own, as auto, none
    // or the path of a layer:source list. Empty is auto, which pins the source MXFP4 records
    // of a pack without per-record codecs. Other targets reject a value.
    std::string expert_primary_pins;
    // DeepSeek decomp only: SHA256:FILE of the `layer:source count` lines, one for each expert of
    // the pack, that replace the compiled route counts of the startup placement. Empty keeps the
    // compiled ones. Other targets reject a value.
    std::string expert_placement_counts;
    // DeepSeek with two static helpers only; unset selects ExpertPairSplit::Ranked. Other targets
    // and layouts reject a value.
    std::optional<ExpertPairSplit> expert_pair_split;
    // DeepSeek with two static helpers only; unset selects kDefaultExpertHelperMarginMib. Other
    // targets and layouts reject a value.
    std::optional<std::uint32_t> expert_helper_margin_mib;
    // Flash-Next with an expert helper, and DeepSeek: static or adaptive expert residency.
    ExpertResidencyOptions expert_residency;
    // qwen3.8-flash-next only; unset selects 512 blocks. Other targets reject a value.
    std::optional<QsaSelectBudget> qsa_select_budget;
    // qwen3.8-flash-next only; unset uses the Program default. Other targets reject a value.
    std::optional<ExpertPrefillActivation> expert_prefill_activation;
    // deepseek-v4.1-flash only; unset selects PrefillMode::Full. Other targets reject a value.
    std::optional<PrefillMode> prefill_mode;
    // deepseek-v4.1-flash only: prompt tokens per prefill step, 16384 or a smaller multiple of
    // prefill_chunk. Unset selects 16384, whose first step runs as soon as the request has its
    // lane. With a smaller step the first step also waits for mixed_forward_rounds decode rounds
    // while other requests decode. Other targets reject a value.
    std::optional<std::uint32_t> prefill_step;
    // Collect detailed DeepSeek prefill phase and helper-acquire timing.
    bool measure_prefill_phases = false;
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
struct SamplingPreset {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
};

struct ModelSamplingDefaults {
    SamplingPreset thinking;
    SamplingPreset non_thinking;

    [[nodiscard]] constexpr const SamplingPreset& for_mode(SamplingMode mode) const noexcept {
        return mode == SamplingMode::Thinking ? thinking : non_thinking;
    }
};

// Public request-side overrides. Omitted temperature uses 1.5 with p-less or the registered
// model/mode preset otherwise. Explicit zero remains an override, including exact argmax.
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

enum class LogprobChannels : std::uint8_t { Content, ContentAndReasoning };

struct OutputOptions {
    bool raw                     = false;
    bool preserve_special_tokens = false;
    // Set to report TokenLogprobs in the selected channels, each carrying this many ranked
    // alternatives, in [0, kMaximumTopLogprobs]. Unset reports none.
    std::optional<std::uint32_t> top_logprobs;
    LogprobChannels logprob_channels = LogprobChannels::ContentAndReasoning;
    // Newly generated reasoning-body IDs per attempt; absent means unlimited.
    std::optional<std::uint32_t> thinking_token_budget;
};

struct RequestOptions {
    ExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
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
    // DeepSeek 1214 local user messages with explicit empty blocks have no parts. This
    // string (possibly empty) is only rendered if the merged user turn still has no blocks.
    std::optional<std::string> empty_user_blocks_fallback;
};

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
};

enum class OutputConstraintKind : std::uint8_t {
    JsonObject,
    JsonSchema,
    Grammar,
};

// Owns the schema JSON or XGrammar EBNF source (root rule: root). Constraints apply to answer
// content after reasoning. A generation prompt is required, and tool declarations are forbidden.
// Unsupported schemas/grammars fail preparation with InvalidOutputConstraint. Caller stops and
// output/context limits can truncate a valid prefix before the grammar completes.
struct OutputConstraint {
    OutputConstraintKind kind = OutputConstraintKind::JsonObject;
    std::string source;
};

struct PromptOptions {
    bool add_generation_prompt = true;
    bool enable_thinking       = true;
    std::optional<ReasoningEffort> reasoning_effort;
    bool preserve_thinking = false;
    bool add_vision_id     = false;
    std::vector<std::string> tool_jsons;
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
    ToolGrammarMismatch,
    // An expert helper returned damaged data while the request was active. The Engine is
    // unavailable from then on.
    ExpertHelperFault,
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

// The origin of a StopToken finish; Other also covers caller-selected token IDs.
enum class StopTokenKind : std::uint8_t { Other, Eos, ContentClose };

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
    // With top_logprobs on this channel: the scored tokens committed by the round that produced
    // the delta. A publication gate may withhold records with their text and release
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
    ForcedToolCall,
    ToolGrammar,
    // A short exact loop was cut and the attempt continues before it.
    LoopCut,
    // A short exact loop was found but runs on.
    LoopKept,
    // A reasoning close in answer text was hidden, and the text after it is withheld.
    CloseHidden,
    // A valid tool call followed the hidden close; the withheld text was published with it.
    CloseReleased,
    // No valid tool call followed; the withheld text was discarded and the turn ended at the close.
    CloseDropped,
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

struct HiddenCloseEvidence {
    // One-based position of the hidden close in the attempt.
    std::size_t position = 0;
    // The attempt's tokens after it when the event was recorded, tool markup included.
    std::size_t following_tokens = 0;
};

enum class ToolGrammarIssue : std::uint8_t { None, FramingMismatch, SchemaInvalid, Truncated };
enum class ToolTokenSource : std::uint8_t { Decode, Draft, Correction, Bonus };
enum class ToolRetryDisposition : std::uint8_t { Cancelled, Truncated, Replaced, Exhausted };

// The excerpt refers to the original DSML bytes before UTF-8 sanitization. Offsets are from
// the start of the reserved trigger. The recent tokens end with the token at the failure.
struct ToolGrammarDiagnostic {
    ToolGrammarIssue cause = ToolGrammarIssue::None;
    std::string tool;
    std::string parameter;
    std::string detail;
    std::size_t byte_offset    = 0;
    std::size_t excerpt_offset = 0;
    std::string excerpt;
    std::vector<TokenId> token_ids;
    std::vector<std::string> token_text;
    std::optional<ToolTokenSource> source;
    std::optional<bool> mask_admitted;
    std::uint32_t attempt = 0;
    std::string outcome;
    // Present on a rejection that queued a retry, independent of later attempt diagnostics.
    std::optional<ToolRetryDisposition> retry_disposition;
};

// Host-only diagnostics, never model output. Delivered by wait() on its caller thread,
// including for TerminalOnly requests. Counts are cumulative across internal retries.
struct RecoveryEvent {
    RecoveryEventKind kind                 = RecoveryEventKind::CycleExclusion;
    std::uint32_t attempt_cycle_exclusions = 0;
    // One-based generated root positions across the request. Zero means not reached.
    std::array<std::size_t, 3> exclusion_positions{};
    std::string cause;
    std::uint32_t attempts                   = 0;
    std::uint32_t cycle_exclusions           = 0;
    std::uint32_t discarded_tool_calls       = 0;
    std::uint32_t discarded_reasoning_tokens = 0;
    std::uint64_t discarded_output_tokens    = 0;
    std::uint32_t framing_repairs            = 0;
    std::uint32_t discarded_content_tokens   = 0;
    std::size_t generated_tokens             = 0;
    std::uint32_t remaining_tokens           = 0;
    // Present on RetryStarted: the actual complete profile for that attempt.
    std::optional<ResolvedSamplingParameters> sampling;
    std::optional<bool> enable_thinking;
    std::optional<ToolGrammarDiagnostic> tool_grammar;
    // Present on LoopCut and LoopKept.
    std::optional<ShortLoopEvidence> loop;
    // Present on CloseHidden, CloseReleased and CloseDropped.
    std::optional<HiddenCloseEvidence> hidden_close;
};

class OutputSink {
public:
    virtual ~OutputSink()                   = default;
    virtual void publish(OutputDelta delta) = 0;

    virtual void recovery_event(const RecoveryEvent&) {}

    // Streaming only: the model generated text that is withheld for now, so a long silence is not
    // a stall. Repeated while the text stays withheld.
    virtual void output_withheld() {}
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

// DeepSeek prefill phase attribution. Helper wait and settle are subsets of the forward
// phases, not additional wall time. The settle interval may include running device work.
struct PrefillPhaseTimings {
    double host_engram_seconds   = 0.0;
    double full_forward_seconds  = 0.0;
    double encoder_seconds       = 0.0;
    double tail_seconds          = 0.0;
    double helper_wait_seconds   = 0.0;
    double helper_settle_seconds = 0.0;

    PrefillPhaseTimings& operator+=(const PrefillPhaseTimings& step) noexcept {
        host_engram_seconds += step.host_engram_seconds;
        full_forward_seconds += step.full_forward_seconds;
        encoder_seconds += step.encoder_seconds;
        tail_seconds += step.tail_seconds;
        helper_wait_seconds += step.helper_wait_seconds;
        helper_settle_seconds += step.helper_settle_seconds;
        return *this;
    }
};

struct GenerationTimings {
    PrefillPhaseTimings prefill_phases{};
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

enum class RecoveryOutcome : std::uint8_t {
    None,
    Nudged,
    AffirmedRepeat,
    ToolFreeAnswer,
    ForcedToolCall,
    Retried,
    Exhausted
};

struct GenerationRecoveryStats {
    RecoveryOutcome outcome = RecoveryOutcome::None;
    std::string cause{};
    std::uint32_t period               = 0;
    std::uint32_t count                = 0;
    std::uint32_t attempts             = 0;
    std::uint32_t discarded_tool_calls = 0;
    // Generated reasoning omitted from internal retry context, not retracted
    // from the published response or removed from completion-token usage.
    std::uint32_t discarded_reasoning_tokens = 0;
    // Sampled IDs refunded by replacements, including streamed reasoning but not streamed answer
    // IDs.
    std::uint64_t discarded_output_tokens = 0;
    std::uint32_t prefill_samples         = 0;
    std::uint64_t prefill_tokens          = 0;
    double prepare_seconds                = 0.0;
    double prefill_seconds                = 0.0;
    // Committed root exclusions for the request. RecoveryEvent CycleExclusion lines
    // only sample this count.
    std::uint32_t cycle_exclusions = 0;
    // Corroborated reasoning replay omitted from answer publication; tokens remain in usage/KV.
    std::uint32_t framing_repairs          = 0;
    std::uint32_t discarded_content_tokens = 0;
    bool tool_free_retry                   = false;
    // Request-wide, including when the opener did not produce a valid tool call.
    bool forced_tool_call = false;
    // Short loops cut from reasoning, those that closed it instead, and looping tool calls that
    // were drawn again. None of them consumes an attempt.
    std::uint32_t reasoning_loop_cuts   = 0;
    std::uint32_t reasoning_loop_closes = 0;
    std::uint32_t tool_loop_redraws     = 0;
    // Reasoning closes hidden in answer text (at most one per request), and those a valid tool
    // call followed.
    std::uint32_t content_closes_hidden   = 0;
    std::uint32_t content_closes_released = 0;

    [[nodiscard]] std::uint32_t loop_cuts() const noexcept {
        return reasoning_loop_cuts + reasoning_loop_closes + tool_loop_redraws;
    }
};

struct ReasoningLimitForcedToken {
    std::uint32_t generated_token_index = 0;
    TokenId token                       = 0;
    std::optional<float> target_logprob{};
};

// Used tokens are the current attempt's allowance charge. Prior attempt work, interventions
// and provenance are request-wide.
struct ReasoningLimitStats {
    std::uint32_t budget_tokens        = 0;
    std::uint32_t used_tokens          = 0;
    std::uint64_t prior_attempt_tokens = 0;

    [[nodiscard]] std::uint64_t total_used_tokens() const noexcept {
        return prior_attempt_tokens + used_tokens;
    }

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
    // OutputDelta::logprobs records per channel in generation order. Terminal-only results omit
    // records from discarded attempts.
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
    StopTokenKind stop_token_kind      = StopTokenKind::Other;
    std::uint32_t reused_prompt_tokens = 0;
    // Tokens restored from a retained system-prefix RAM entry.
    std::uint32_t system_prompt_cache_hit_tokens = 0;
    // The longest prefix, in tokens, that the prompt shared at its admission with any chat kept in
    // VRAM or RAM. It exceeds reused_prompt_tokens where the shared part ends between the
    // positions a chat can resume from. Empty for a target that does not measure it and for a
    // request that was never admitted.
    std::optional<std::uint32_t> longest_kept_prefix_tokens;
    PrefixReusePath prefix_reuse_path     = PrefixReusePath::FullReset;
    PrefixReuseSource prefix_reuse_source = PrefixReuseSource::None;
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
    // NVFP4, F3G32, respectively (Flash-Next; zero for DeepSeek's IQ records).
    std::array<std::int32_t, 2> record_counts{};
    // Whether the helper's CUDA panels are part of the reported workspace (Flash-Next) or
    // allocated beside it (DeepSeek).
    bool cuda_panels_in_workspace = false;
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

struct EngramStats {
    std::uint64_t resident_rows   = 0;
    std::uint64_t cached_rows     = 0;
    std::uint64_t disk_rows       = 0;
    std::uint64_t disk_read_bytes = 0;
    StallHistogramSnapshot disk_read_batch;
    StallHistogramSnapshot round_gather;
    std::optional<StallHistogramSnapshot> round_helper_join;
};

// What validation found on one expert helper card: rounds with damaged partial results, and
// resident records that failed their upload checksum: damaged when a second read fails too, a
// transient read when it matches.
struct ExpertHelperFaultStats {
    std::string card; // PCI address
    std::uint64_t nonfinite_rounds    = 0;
    std::uint64_t out_of_range_rounds = 0;
    std::uint64_t damaged_records     = 0;
    std::uint64_t transient_reads     = 0;
    // Record parts rechecked while idle; a record has two.
    std::uint64_t rechecked_parts = 0;
};

struct RuntimeStats {
    // Actual prompt tokens evaluated by prefill; resident prefix hits are excluded.
    std::uint64_t computed_prefill_tokens = 0;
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
    // DeepSeek's observations are sampled directly on the observer thread.
    std::optional<EngramStats> engram;
    // One entry per expert helper card whose partial results are validated, hot first.
    std::vector<ExpertHelperFaultStats> expert_helper_faults;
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
