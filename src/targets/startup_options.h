#pragma once

#include <ninfer/types.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets {
// Resolves the paged-Program identities' (qwen3.8-flash-next, qwen4-35b-a3b, mistral5-nano)
// RAM-on default of 30 seconds, otherwise 0. Explicit nonzero values require such an identity and
// a RAM tier; throws std::invalid_argument without device work.
[[nodiscard]] std::uint32_t resolve_kv_idle_timeout(std::optional<std::uint32_t> requested,
                                                    std::size_t ram_bytes,
                                                    std::string_view model_id);

inline constexpr std::int64_t kDefaultKvIdleHeadroomTokens = 200000;

// Adaptive DFlash2 startup ceilings: the widest arm the online picker
// (runtime/generation/adaptive_draft.h) may select. Flash-Next keeps the arms its fixed-arm
// measurements qualified, K3 on the primary alone and K5 with the expert helper; a primary-only
// arm above three needs the qualification listed in docs/maintainer/qwen3.8-flash-next-plan.md
// ("Defaults for K4..K7"). Qwen4-35B-A3B's causal drafter gains with depth on its own
// distribution, so every arm up to K7 is a candidate.
inline constexpr std::int32_t kFlashNextPrimaryDraftCeiling = 3;
// Capture through K7; the Flash-Next leaf admits K6/K7 only at compact C1/C2 by default.
inline constexpr std::int32_t kFlashNextHelperDraftCeiling = 7;
inline constexpr std::int32_t kQwen4DraftCeiling           = 7;
// Mistral 5 Nano's MTP head drafts at most its depth of three; the picker chooses among K0-K3.
inline constexpr std::int32_t kMistral5NanoDraftCeiling = 3;
// Mistral 5 Nano's default prefill step: its widest chunk, run as four 4,096-token sub-chunks that
// share one expert staging per MoE layer. Against 4,096-token steps it prefills a 32K-token prompt
// in 3.8 s instead of 4.7 s, while other requests' decode waits about 2.3 s per step instead of
// 0.6 s.
inline constexpr std::uint32_t kMistral5NanoPrefillChunk = 16384;

// Resolves the KV tokens of lendable extents beyond the expert cache's flex demand below which
// idle expiry continues (default 200000, or 0 for mistral5-nano with an expert helper, whose cache
// measures its demand; 0 evicts only to cover it). An explicit value requires a paged-Program
// identity and an effective idle timeout (resolve_kv_idle_timeout of the same arguments is
// nonzero); throws std::invalid_argument without device work.
[[nodiscard]] std::int64_t resolve_kv_idle_headroom(std::optional<std::uint32_t> headroom,
                                                    std::optional<std::uint32_t> timeout,
                                                    std::size_t ram_bytes,
                                                    std::string_view model_id,
                                                    bool has_expert_helpers = false);

// The idle times in seconds and the expert floor in tokens (EngineOptions::kv_expert_floor).
struct KvIdleRule {
    std::uint32_t text_seconds        = 0; // zero disables expiry
    std::uint32_t tool_seconds        = 0;
    std::uint32_t below_floor_seconds = 0;
    std::int64_t floor_tokens         = 0;
};

inline constexpr std::uint32_t kMistral5NanoExpertFloorTokens = 522240;
inline constexpr std::uint32_t kKvIdleToolSeconds             = 60;
inline constexpr std::uint32_t kKvIdleBelowFloorSeconds       = 15;

// Resolves kv_idle_timeout, kv_idle_tool_timeout, kv_idle_floor_timeout and kv_expert_floor. The
// defaults adapt to an explicit neighbour, so that only two explicit values can contradict each
// other. Throws std::invalid_argument naming the option; does no device work.
[[nodiscard]] KvIdleRule resolve_kv_idle_rule(const EngineOptions& options,
                                              std::string_view model_id);

// Normalizes distinct full PCI addresses and checks build capability without device work.
// Throws std::invalid_argument for an invalid list or an unavailable helper build.
[[nodiscard]] std::vector<std::string> resolve_expert_helper_pci(std::span<const std::string> pci);

// Host-only registry admission, shared with product preflight and the Flash-Next parity tool.
// An empty list is a no-op. Rejects malformed PCI, an unsupported identity or count, and missing
// build capability without initializing either GPU runtime. Throws std::invalid_argument.
void validate_expert_helper_option(std::span<const std::string> pci, std::string_view model_id);

// Host-only registry admission: --expert-ram-capacity sizes mistral5-nano's pinned routed-expert
// pool and is rejected for every other identity. An absent option is a no-op. Throws
// std::invalid_argument.
void validate_expert_ram_capacity_option(const std::optional<std::uint64_t>& bytes,
                                         std::string_view model_id);

// Host-only registry admission of the Engine options that belong to particular identities, for
// the artifact identity `model_id`: --expert-helper-pci (qwen3.8-flash-next, mistral5-nano),
// --expert-residency (qwen3.8-flash-next), --expert-ram-capacity, --expert-counts and
// --expert-counts-history (mistral5-nano), the Qwen4-family options
// (--ngram-table, --ngram-ram-capacity, --qsa-select-budget, --expert-prefill-activation,
// --expert-route-profile, --speculation-log) and the paged-Program idle retention options
// (resolve_kv_idle_rule, resolve_kv_idle_headroom). Each identity's own limits stay with its
// package. Throws std::invalid_argument naming the option; does no device work.
void validate_identity_options(const EngineOptions& options, std::string_view model_id);
} // namespace ninfer::targets
