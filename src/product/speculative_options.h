#pragma once

#include "ninfer/types.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::product {

[[nodiscard]] inline SpeculativeBackend parse_speculative_backend(std::string_view value) {
    if (value == "none") { return SpeculativeBackend::None; }
    if (value == "mtp") { return SpeculativeBackend::Mtp; }
    if (value == "dflash") { return SpeculativeBackend::DFlash; }
    throw std::invalid_argument("invalid speculative backend: " + std::string(value));
}

[[nodiscard]] inline const char* speculative_backend_name(SpeculativeBackend backend) noexcept {
    switch (backend) {
    case SpeculativeBackend::None:
        return "none";
    case SpeculativeBackend::Mtp:
        return "mtp";
    case SpeculativeBackend::DFlash:
        return "dflash";
    }
    return "unknown";
}

// Checks the options' shape; the registered target checks which backend and bounds it supports.
inline void validate_speculative_cli_options(const SpeculativeOptions& options) {
    validate_speculative_backend(options.backend);
    if (options.backend == SpeculativeBackend::None) {
        if (options.draft_tokens != 0 || options.proposal_head != ProposalHead::Full ||
            options.dflash_verify_width != 0 || options.adaptive_draft ||
            options.forced_draft_tokens.has_value() ||
            options.dflash_p_less_draft_temperature.has_value()) {
            throw std::invalid_argument("--draft-tokens, --adaptive-draft and "
                                        "--qualify-draft-tokens require --spec dflash or mtp; "
                                        "--lm-head-draft and --dflash-* require --spec dflash");
        }
        return;
    }
    // The qualification override only replaces the adaptive policy's choice, so it needs an
    // explicit speculative backend with --adaptive-draft (automatic startup would rebuild the
    // options without it).
    if (options.forced_draft_tokens.has_value() && !options.adaptive_draft) {
        throw std::invalid_argument("--qualify-draft-tokens requires --adaptive-draft");
    }
    if (options.backend == SpeculativeBackend::Mtp &&
        (options.proposal_head != ProposalHead::Full || options.dflash_verify_width != 0 ||
         options.dflash_p_less_draft_temperature.has_value())) {
        throw std::invalid_argument("--lm-head-draft and --dflash-* require --spec dflash");
    }
    if (options.draft_tokens > 15) {
        throw std::invalid_argument(
            "--spec requires --draft-tokens in [0,15]; target bounds apply");
    }
    if (options.dflash_verify_width != 0 &&
        (options.dflash_verify_width < 2 || options.dflash_verify_width > 16)) {
        throw std::invalid_argument("--dflash-verify-width must be in [2,16]");
    }
}

} // namespace ninfer::product
