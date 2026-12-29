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
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <optional>
#include <string>

#define NINFER_PAGED_PROGRAM_LEAF_NS NINFER_MISTRAL5_LEAF_NS

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// The widest per-lane decode round: the anchor and the MTP drafter's chain.
inline constexpr std::int32_t kRoundWidth = kVerifyWidth;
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
    if (options.expert_helper_pci) { out.expert_helper_pci = {*options.expert_helper_pci}; }
    // Only a shared step beside another request can overlap (ConcurrentExecutor's pace).
    out.overlap_prefill =
        options.prefill_overlap && options.mixed_forward != 0 && options.max_concurrency > 1;
    out.overlap_prefill_sms        = options.prefill_overlap_sms;
    out.helper_prefill_yields      = options.prefill_helper_yields;
    out.expert_counts_path         = options.expert_counts_path;
    out.expert_counts_history_path = options.expert_counts_history_path;
    out.mirror_any_expert          = options.expert_mirror_any;
    out.output_head                = options.output_head;
    out.pinned_chat_bytes          = options.kv_ram_capacity_bytes;
    // The package bounds draft_tokens by kMaxDrafts; 0 with --spec mtp drafts the full depth.
    if (options.speculative.backend == SpeculativeBackend::Mtp) {
        out.draft_tokens = options.speculative.draft_tokens == 0
                               ? kMaxDrafts
                               : static_cast<std::int32_t>(options.speculative.draft_tokens);
        out.draft_selection =
            options.speculative.adaptive_draft ? DraftSelection::Adaptive : DraftSelection::Fixed;
        if (options.speculative.forced_draft_tokens) {
            out.forced_draft_tokens =
                static_cast<std::int32_t>(*options.speculative.forced_draft_tokens);
        }
        out.speculation_log_path = options.speculation_log_path;
    }
    return out;
}

// Tokens of one prefill step, the unit at which a short request may interrupt a long prefill.
[[nodiscard]] inline std::int32_t prefill_step_tokens(const ProgramOptions& options) noexcept {
    return options.prefill_chunk_tokens;
}

// The continuation image size the checkpoint slab is sized by before the State exists.
[[nodiscard]] inline std::size_t continuation_bytes(const EngineOptions& options) {
    return State::continuation_bytes(options.speculative.backend == SpeculativeBackend::Mtp
                                         ? MtpExecution::Enabled
                                         : MtpExecution::Disabled);
}

// Reports the routed-expert placement and, with idle KV eviction on, the headroom that gates it.
inline void log_program_startup(const Program& program, const ProgramOptions& options,
                                bool idle_eviction, std::int64_t headroom_tokens,
                                std::int64_t headroom_extents) {
    std::clog << "mistral5 routed experts: ";
    if (const mistral5::ExpertPlacement* placement = program.expert_placement()) {
        const auto homes = [placement](mistral5::ExpertHome home) {
            return std::ranges::count(placement->home, home);
        };
        std::clog << homes(mistral5::ExpertHome::Primary) << " at home on the RTX 5090, "
                  << homes(mistral5::ExpertHome::Helper0) + homes(mistral5::ExpertHome::Helper1)
                  << " on the expert helper, " << homes(mistral5::ExpertHome::Host)
                  << " in host memory with " << std::ranges::count(placement->host_copy, true)
                  << " helper copies; " << program.extents().extents() << " cache extents of "
                  << program.extents().slots_per_extent() << " slots and ";
    } else {
        const ExpertResidency& experts = program.experts();
        std::clog << experts.vram_slots() << " VRAM slots (" << ExpertResidency::kSpareSlots
                  << " spares), " << experts.host_slots() << " pinned host slots of "
                  << ExpertResidency::kRecords << " records, " << experts.copy_slots()
                  << " copy slots in " << program.extents().extents() << " KV extents of ";
    }
    std::clog << program.extents().extent_pages() * kPageTokens << " tokens\n";
    if (const ExpertCountsFile* counts = program.expert_counts()) {
        std::clog << "mistral5 expert counts: " << options.expert_counts_path;
        if (!counts->usable()) {
            std::clog << " IGNORED: it is not a counts file of this model. The experts are placed "
                         "by the compiled counts, and the file is not written\n";
        } else {
            const auto stored = counts->stored();
            std::clog << " with "
                      << std::reduce(stored.begin(), stored.end()) /
                             static_cast<std::uint64_t>(Geometry::moe_blocks * Geometry::moe.top_k)
                      << " columns of own traffic\n";
        }
    }
    if (options.mirror_any_expert) {
        std::clog << "mistral5 expert mirrors: of any expert on the helper\n";
    }
    if (options.output_head == OutputHead::Mxfp8Rescore) {
        std::clog << "mistral5 output head: MXFP8 for the rounds, their best logits from the BF16 "
                     "matrix\n";
    } else if (options.output_head == OutputHead::Mxfp8) {
        std::clog << "mistral5 output head: MXFP8 for every logit, the BF16 matrix is not in "
                     "device memory\n";
    }
    if (!options.expert_counts_history_path.empty()) {
        std::clog << "mistral5 expert counts history: " << options.expert_counts_history_path
                  << ", a record every " << Program::kHistoryInterval.count()
                  << " minutes with decode rounds\n";
    }
    if (options.draft_tokens > 0) {
        std::clog << "mistral5 MTP drafter: "
                  << (options.draft_selection == DraftSelection::Adaptive ? "adaptive K0-"
                                                                          : "fixed K")
                  << options.draft_tokens << '\n';
    }
    if (!idle_eviction) { return; }
    std::clog << "idle KV eviction: headroom " << headroom_tokens
              << " tokens = " << headroom_extents << " extents, expert demand "
              << program.flex_demand().extents << " of " << program.extents().extents()
              << " extents\n";
}

// The continuation depends on the artifact, the DSA pool layout and the image size, which the
// shared fingerprint already binds, with the MTP drafter on the byte layout of its drafting
// evidence, which a padded image size could hide, and on the head that its tail logits come from:
// each of the three heads marks the version, with or without the drafter, so a server refuses
// another head's images.
inline void complete_disk_fingerprint(qwen3_6::detail::DiskFingerprint& fingerprint,
                                      const EngineOptions& options,
                                      const ProgramOptions& /*program_options*/) {
    constexpr std::uint32_t kHeadBits = kRescoredTailVersionBit | kMxfp8TailVersionBit;
    static_assert((kMtpEvidenceVersion & kHeadBits) == 0 &&
                      (qwen3_6::detail::kDiskFormatVersion & kHeadBits) == 0,
                  "a head's bit is clear in both versions it marks");
    if (options.speculative.backend == SpeculativeBackend::Mtp) {
        fingerprint.snapshot_version = kMtpEvidenceVersion;
    }
    switch (options.output_head) {
    case OutputHead::Bf16:
        break;
    case OutputHead::Mxfp8Rescore:
        fingerprint.snapshot_version |= kRescoredTailVersionBit;
        break;
    case OutputHead::Mxfp8:
        fingerprint.snapshot_version |= kMxfp8TailVersionBit;
        break;
    }
}

// Whether the Program writes the --speculation-log, which takes the Engine's request ids.
[[nodiscard]] inline bool program_speculation_logging(const Program& program) noexcept {
    return program.speculation_log() != nullptr;
}

// Writes a finished request's record to the speculation log, if the Program writes one.
inline void log_program_request(Program& program, std::uint64_t request,
                                std::uint32_t prompt_tokens, std::size_t output_tokens,
                                const ResolvedSamplingParameters& sampling,
                                std::optional<FinishReason> reason) noexcept {
    if (auto* log = program.speculation_log()) {
        const runtime::ChainLogRecord record = runtime::ChainLogRequest{
            .request       = request,
            .prompt_tokens = prompt_tokens,
            .output_tokens = output_tokens,
            .law           = runtime::adaptive_draft_law(sampling.temperature, sampling.p_less),
            .temperature   = sampling.temperature,
            .outcome = !reason                              ? runtime::ChainLogOutcome::Failed
                       : *reason == FinishReason::Cancelled ? runtime::ChainLogOutcome::Cancelled
                                                            : runtime::ChainLogOutcome::Completed};
        log->submit(std::span(&record, 1));
    }
}

// The residency's lookups by traffic class, its file reads and its current slots.
[[nodiscard]] inline std::optional<RoutedExpertStats>
routed_expert_stats(const Program& program) noexcept {
    const ExpertResidencyStats stats = program.expert_stats();
    const auto lookups               = [](const ExpertLookupStats& in) {
        return RoutedExpertLookups{.vram_hits    = in.vram_hits,
                                   .copy_hits    = in.copy_hits,
                                   .promotions   = in.promotions,
                                   .mapped_reads = in.mapped_reads};
    };
    RoutedExpertStats out{
        .decode            = lookups(stats.decode),
        .prefill           = lookups(stats.prefill),
        .decode_evictions  = stats.decode_evictions,
        .file_reads        = stats.file_reads,
        .file_read_seconds = stats.file_seconds,
        .record_bytes      = ExpertResidency::kRecordBytes,
        .records           = static_cast<std::uint32_t>(ExpertResidency::kRecords),
    };
    const ProgramMemory memory = program.memory();
    out.vram_slots =
        static_cast<std::uint32_t>(memory.resident_expert_bytes / ExpertResidency::kRecordBytes);
    out.host_slots =
        static_cast<std::uint32_t>(memory.tail_expert_bytes / ExpertResidency::kRecordBytes);
    if (program.expert_cache() == nullptr) {
        const ExpertResidency& experts = program.experts();
        out.spare_slots                = static_cast<std::uint32_t>(ExpertResidency::kSpareSlots);
        out.copy_slots                 = static_cast<std::uint32_t>(experts.held_copy_slots());
    } else {
        out.copy_slots = static_cast<std::uint32_t>(program.extents().lendable_extents() *
                                                    program.extents().slots_per_extent());
    }
    return out;
}

// The routed-expert records read from the artifact on demand.
inline void complete_memory_summary(const ProgramMemory& memory, MemorySummary& out) {
    out.expert_file_bytes = memory.file_expert_bytes;
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
