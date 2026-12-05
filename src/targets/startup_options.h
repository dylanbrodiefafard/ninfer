#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace ninfer::targets {
// Resolves the Qwen4-family identities' (qwen3.8-flash-next, qwen4-35b-a3b) RAM-on default of 30
// seconds, otherwise 0. Explicit nonzero values require such an identity and a RAM tier; throws
// std::invalid_argument without device work.
[[nodiscard]] std::uint32_t resolve_kv_idle_timeout(std::optional<std::uint32_t> requested,
                                                    std::size_t ram_bytes,
                                                    std::string_view model_id);

inline constexpr std::int64_t kDefaultKvIdleHeadroomTokens = 200000;

// Flash-Next's adaptive DFlash2 startup ceilings: the widest default arm of its per-batch table on
// the primary alone and with the expert helper (qwen3_8_flash_next/impl/speculation_tables.h
// checks both against its tables at compile time).
// A wider ceiling costs verification records, graphs and helper mailbox width the table would never
// use.
inline constexpr std::int32_t kFlashNextPrimaryDraftCeiling = 3;
inline constexpr std::int32_t kFlashNextHelperDraftCeiling  = 5;
// Qwen4-35B-A3B's adaptive DFlash2 startup ceiling, the widest default arm of its primary-only
// table (qwen4_35b_a3b/impl/speculation_tables.h checks it at compile time).
inline constexpr std::int32_t kQwen4PrimaryDraftCeiling = 3;

// Resolves the KV tokens of lendable extents beyond the expert cache's flex demand below which
// idle expiry continues (default 200000; 0 evicts only to cover the demand). An explicit value
// requires a Qwen4-family identity and an effective idle timeout (resolve_kv_idle_timeout of the
// same arguments is nonzero); throws std::invalid_argument without device work.
[[nodiscard]] std::int64_t resolve_kv_idle_headroom(std::optional<std::uint32_t> headroom,
                                                    std::optional<std::uint32_t> timeout,
                                                    std::size_t ram_bytes,
                                                    std::string_view model_id);

// Checks lexical PCI and build capability before Engine creates any device context.
void validate_expert_helper_build(const std::optional<std::string>& pci);

// Host-only registry admission, shared with product preflight and the Flash-Next parity tool.
// An absent option is a no-op. Rejects malformed PCI, wrong identity and unavailable build
// capability without initializing either GPU runtime. Throws std::invalid_argument.
void validate_expert_helper_option(const std::optional<std::string>& pci,
                                   std::string_view model_id);
} // namespace ninfer::targets
