#pragma once

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace ninfer::targets {
// Resolves Flash-Next's RAM-on default of 30 seconds, otherwise 0. Explicit nonzero values
// require that identity and a RAM tier; throws std::invalid_argument without device work.
[[nodiscard]] std::uint32_t resolve_kv_idle_timeout(std::optional<std::uint32_t> requested,
                                                    std::size_t ram_bytes,
                                                    std::string_view model_id);

inline constexpr std::int64_t kDefaultKvIdleHeadroomTokens = 200000;

// Flash-Next's adaptive DFlash2 startup ceilings: the widest default arm of its per-batch table on
// the primary alone and with the expert helper (qwen3_8_flash_next/impl/runtime/
// speculative_policy.h checks both against its tables at compile time). A wider ceiling costs
// verification records, graphs and helper mailbox width the table would never use.
inline constexpr std::int32_t kFlashNextPrimaryDraftCeiling = 3;
inline constexpr std::int32_t kFlashNextHelperDraftCeiling  = 5;

// Resolves the KV tokens of lendable extents beyond the expert cache's flex demand below which
// idle expiry continues (default 200000; 0 evicts only to cover the demand). An explicit value
// requires the identity and an effective idle timeout (resolve_kv_idle_timeout of the same
// arguments is nonzero); throws std::invalid_argument without device work.
[[nodiscard]] std::int64_t resolve_kv_idle_headroom(std::optional<std::uint32_t> headroom,
                                                    std::optional<std::uint32_t> timeout,
                                                    std::size_t ram_bytes,
                                                    std::string_view model_id);

// Checks the helper list (at most two normalized, distinct PCI addresses; the Ordered role rule
// only with two) and build capability before Engine creates any device context. An empty list
// with the default rule is a no-op. Throws std::invalid_argument.
void validate_expert_helper_build(std::span<const std::string> pcis, ExpertHelperRoles roles);

// Host-only registry admission, shared with product preflight and the Flash-Next parity tool:
// validate_expert_helper_build plus the identity. An empty list with the default rule is a no-op.
// Rejects without initializing either GPU runtime. Throws std::invalid_argument.
void validate_expert_helper_option(std::span<const std::string> pcis, ExpertHelperRoles roles,
                                   std::string_view model_id);
} // namespace ninfer::targets
