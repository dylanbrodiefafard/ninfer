#pragma once

// The Mistral 5 family's side of the paged-Program EngineProgram
// (runtime/engine/paged_program/engine_program_impl.h, which documents the contract): the leaf
// namespace, the family Program and its constants, and the hooks that map Engine options onto
// ProgramOptions and report the family's startup and memory facts. A leaf's engine_program.cpp
// includes this header and then the shared definitions, compiled as that leaf
// (targets/mistral5/impl/leaf.h).

#include NINFER_MISTRAL5_LEAF_PACKAGE

#include "targets/mistral5/impl/config.h"
#include NINFER_MISTRAL5_LEAF_MODEL
#include "targets/mistral5/impl/runtime/program.h"

#include "ninfer/ops/dsa.h"
#include "targets/qwen3_6/impl/runtime/kv_disk_format.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>

#define NINFER_PAGED_PROGRAM_LEAF_NS NINFER_MISTRAL5_LEAF_NS

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// The widest per-lane decode round: one token until the MTP drafter (plans/mistral5-nano.md, S7).
inline constexpr std::int32_t kRoundWidth = 1;
// Tokens of one page of the shared DSA pool.
inline constexpr std::int32_t kPageTokens = ops::kDsaPageTokens;

[[nodiscard]] inline ProgramOptions make_program_options(const EngineOptions& options) {
    ProgramOptions out;
    out.context_tokens = static_cast<std::int32_t>(options.max_context);
    out.lanes          = static_cast<std::int32_t>(options.max_concurrency);
    if (options.kv_capacity.mode == KvCapacityMode::Explicit) {
        out.kv_capacity_tokens = options.kv_capacity.explicit_tokens;
    } else {
        out.kv_capacity_headroom_bytes = options.kv_capacity.automatic_headroom_bytes;
    }
    out.prefill_chunk_tokens = static_cast<std::int32_t>(options.prefill_chunk);
    if (options.expert_ram_capacity_bytes) {
        out.expert_host_bytes = static_cast<std::size_t>(*options.expert_ram_capacity_bytes);
    }
    return out;
}

// Tokens of one prefill step, the unit at which a short request may interrupt a long prefill.
[[nodiscard]] inline std::int32_t prefill_step_tokens(const ProgramOptions& options) noexcept {
    return options.prefill_chunk_tokens;
}

// The continuation image size the checkpoint slab is sized by before the State exists.
[[nodiscard]] inline std::size_t continuation_bytes(const EngineOptions& /*options*/) {
    return State::continuation_bytes();
}

// Reports the routed-expert placement and, with idle KV eviction on, the headroom that gates it.
inline void log_program_startup(const Program& program, const ProgramOptions& /*options*/,
                                bool idle_eviction, std::int64_t headroom_tokens,
                                std::int64_t headroom_extents) {
    const ExpertResidency& experts = program.experts();
    std::clog << "mistral5 routed experts: " << experts.vram_slots() << " VRAM slots ("
              << ExpertResidency::kSpareSlots << " promotion spares), " << experts.host_slots()
              << " pinned host slots of " << ExpertResidency::kRecords << " records\n";
    if (!idle_eviction) { return; }
    const std::int64_t extent_tokens = std::int64_t{program.extents().extent_pages()} * kPageTokens;
    std::clog << "idle KV eviction: headroom " << headroom_tokens
              << " tokens = " << headroom_extents << " extents of " << extent_tokens
              << " tokens, pool " << program.extents().extents() << " extents\n";
}

// The continuation depends only on the artifact, the DSA pool layout and the image size, which the
// shared fingerprint already binds.
inline void complete_disk_fingerprint(qwen3_6::detail::DiskFingerprint& /*fingerprint*/,
                                      const EngineOptions& /*options*/,
                                      const ProgramOptions& /*program_options*/) {}

// No speculation log: the family has no drafter until S7.
[[nodiscard]] inline bool program_speculation_logging(const Program& /*program*/) noexcept {
    return false;
}

inline void log_program_request(Program& /*program*/, std::uint64_t /*request*/,
                                std::uint32_t /*prompt_tokens*/, std::size_t /*output_tokens*/,
                                const ResolvedSamplingParameters& /*sampling*/,
                                std::optional<FinishReason> /*reason*/) noexcept {}

// The routed-expert records read from the artifact on demand.
inline void complete_memory_summary(const ProgramMemory& memory, MemorySummary& out) {
    out.expert_file_bytes = memory.file_expert_bytes;
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
