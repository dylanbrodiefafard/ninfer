#include <ninfer/targets/qwen3_6/frontend.h>

#include <algorithm>
#include <span>
#include <string_view>

namespace ninfer::targets::qwen3_6 {

ResolvedSamplingParameters Frontend::replay_recovery_sampling(ResolvedSamplingParameters original) {
    if (!original.p_less || original.temperature <= 0.0F) { return original; }
    return ResolvedSamplingParameters{.temperature       = 1.0F,
                                      .top_k             = 20,
                                      .top_p             = 0.95F,
                                      .min_p             = 0.0F,
                                      .presence_penalty  = 0.0F,
                                      .frequency_penalty = 0.0F,
                                      .seed              = original.seed,
                                      .p_less            = false};
}

bool recovery_suffix_tokens_ok(std::span<const TokenId> prefix, std::span<const TokenId> prologue,
                               std::span<const TokenId> turn_close, std::span<const TokenId> insert,
                               std::string_view prologue_text, std::string_view prologue_decoded,
                               std::string_view turn_close_text,
                               std::string_view turn_close_decoded, std::string_view insert_text,
                               std::string_view insert_decoded) noexcept {
    if (prefix.empty() || prologue.empty() || turn_close.empty() || insert.empty() ||
        prologue_text.empty() || turn_close_text.empty() || insert_text.empty()) {
        return false;
    }
    if (prefix.size() < prologue.size() ||
        !std::equal(prologue.begin(), prologue.end(),
                    prefix.end() - static_cast<std::ptrdiff_t>(prologue.size()))) {
        return false;
    }
    return prologue_decoded == prologue_text && turn_close_decoded == turn_close_text &&
           insert_decoded == insert_text;
}

} // namespace ninfer::targets::qwen3_6
