#pragma once

#include "runtime/kv_tiers/reuse_readiness.h"

#include <ninfer/targets/qwen3_6/frontend.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::runtime::grammar {
struct TokenGrammarData;
} // namespace ninfer::runtime::grammar

namespace ninfer::targets::qwen3_6 {

using TokenGrammarData = runtime::grammar::TokenGrammarData;

enum class PromptModality : std::uint8_t {
    Image = 1,
    Video = 2,
};

struct VisionGrid {
    std::int32_t temporal = 0;
    std::int32_t height   = 0;
    std::int32_t width    = 0;
};

struct TokenSpan {
    std::size_t begin = 0;
    std::size_t count = 0;
};

struct VisionItem {
    PromptModality modality = PromptModality::Image;
    VisionGrid grid;
    std::size_t patch_begin = 0;
    std::size_t patch_count = 0;
    // SHA-256 of the owned encoded media bytes. Grid/modality/span identity is carried
    // separately so this digest binds the content without retaining the request payload.
    std::array<std::uint8_t, 32> content_digest{};
    std::vector<double> timestamps;
    std::vector<TokenSpan> token_spans;
};

using RewriteCheckpointKind = runtime::kv_tiers::RewriteCheckpointKind;

struct RewriteCheckpointSpec {
    RewriteCheckpointKind kind = RewriteCheckpointKind::TurnClosure;
    std::uint32_t frontier     = 0;
    // The checkpoint is this request's own generation opener, not an earlier assistant turn's
    // (a TurnClosure checkpoint inside a tool loop sits at the loop's first opener).
    bool generation_opener = false;

    [[nodiscard]] bool operator==(const RewriteCheckpointSpec&) const = default;
};

struct PromptIdentity {
    bool reusable = true;
    std::optional<RewriteCheckpointSpec> rewrite_checkpoint;
};

struct PrepareStats {
    double seconds                = 0.0;
    std::size_t media_items       = 0;
    std::uint64_t raw_patches     = 0;
    std::uint64_t vision_tokens   = 0;
    std::uint64_t attention_pairs = 0; // Informational; not enforced against any budget.
    std::size_t patch_bytes       = 0;
};

struct PreparedPromptData {
    std::vector<TokenId> token_ids;
    std::vector<std::uint8_t> token_types;
    std::vector<std::int32_t> positions;
    std::int32_t rope_delta = 0;
    // Sorted absolute token indexes of turn-closure frontiers inside this prompt. A cold prefill
    // stops at each one so its state matches a checkpoint captured on an earlier turn.
    std::vector<std::uint32_t> turn_closure_frontiers;
    std::optional<std::uint32_t> system_prompt_frontier;
    std::vector<float> patches;
    std::vector<VisionItem> vision_items;
    PromptIdentity identity;
    bool starts_in_reasoning = false;
    bool tool_output_enabled = false;
    std::shared_ptr<const TokenGrammarData> token_grammar;
    std::shared_ptr<const runtime::GenerationRecoveryContext> generation_recovery;
    // Token count of the native base after removing the proved cycle's reasoning.
    std::optional<std::uint32_t> recovery_rewritten_base_tokens;
    PrepareStats prepare;

    [[nodiscard]] std::span<const std::int32_t> position_axis(int axis) const;

    [[nodiscard]] bool has_media() const noexcept { return !vision_items.empty(); }

    void release_media_payload() noexcept { std::vector<float>().swap(patches); }
};

class PreparedPromptAccess {
public:
    [[nodiscard]] static const PreparedPromptData& view(const PreparedPrompt& prompt);
    [[nodiscard]] static PreparedPromptData take(PreparedPrompt&& prompt);
};

} // namespace ninfer::targets::qwen3_6
