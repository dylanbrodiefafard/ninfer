#pragma once

// The Qwen4 family's side of the paged-Program EngineProgram
// (runtime/engine/paged_program/engine_program_impl.h, which documents the contract): the leaf
// namespace, the family Program and its constants, and the hooks that map Engine options onto
// ProgramOptions and report the family's own startup, disk-identity and memory facts. A leaf's
// engine_program.cpp includes this header and then the shared definitions, compiled as that leaf
// (targets/qwen4/impl/leaf.h).

#include NINFER_QWEN4_LEAF_PACKAGE

#include "targets/qwen4/impl/config.h"
#include NINFER_QWEN4_LEAF_MODEL
#include "targets/qwen4/impl/runtime/continuation_metadata.h"
#include "targets/qwen4/impl/runtime/program.h"

#include "ninfer/ops/qsa.h"
#include "targets/qwen3_6/impl/runtime/kv_disk_format.h"

#include <openssl/evp.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#define NINFER_PAGED_PROGRAM_LEAF_NS NINFER_QWEN4_LEAF_NS

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// The widest per-lane decode round: a DFlash2 chain of up to seven drafts plus the bonus token.
inline constexpr std::int32_t kRoundWidth = kDflashWidth;
// Tokens of one page of the shared QSA pool.
inline constexpr std::int32_t kPageTokens = ops::kQsaPageTokens;
// The family serves the Qwen3.6 frontend, whose tokenizer is registered at exactly this domain.
static_assert(static_cast<std::size_t>(kTokenDomain) == qwen3_6::kTokenDomain);

// The external table is immutable while the Engine runs. Disk reuse binds its complete contents,
// not a pathname or timestamps, because any changed row changes the represented model inputs.
[[nodiscard]] inline std::string table_content_identity(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot fingerprint n-gram table: " + path.string()); }
    const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash(EVP_MD_CTX_new(),
                                                                       EVP_MD_CTX_free);
    if (!hash || EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr) != 1) {
        throw std::runtime_error("cannot initialize n-gram SHA-256");
    }
    std::vector<char> buffer(std::size_t{4} << 20);
    while (file) {
        file.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const auto count = file.gcount();
        if (count > 0 &&
            EVP_DigestUpdate(hash.get(), buffer.data(), static_cast<std::size_t>(count)) != 1) {
            throw std::runtime_error("cannot update n-gram SHA-256");
        }
    }
    if (!file.eof()) { throw std::runtime_error("cannot read n-gram table fingerprint"); }
    std::array<unsigned char, 32> digest{};
    unsigned bytes = 0;
    if (EVP_DigestFinal_ex(hash.get(), digest.data(), &bytes) != 1 || bytes != digest.size()) {
        throw std::runtime_error("cannot finish n-gram SHA-256");
    }
    constexpr std::string_view hex = "0123456789abcdef";
    std::string result             = "sha256:";
    for (const auto value : digest) {
        result += hex[value >> 4];
        result += hex[value & 15U];
    }
    return result;
}

[[nodiscard]] inline ops::QsaKvFormat qsa_kv_format(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::Nvfp4:
        return ops::QsaKvFormat::NVFP4G16;
    case KvCacheStorage::BFloat16:
        return ops::QsaKvFormat::BF16;
    case KvCacheStorage::Int8Group64:
    case KvCacheStorage::Fp8:
        break;
    }
    throw std::invalid_argument(std::string(Package::model_id) +
                                " stores QSA state only as nvfp4 or bf16");
}

[[nodiscard]] inline ops::QsaSelectBudget qsa_select_budget(std::optional<QsaSelectBudget> budget) {
    switch (budget.value_or(QsaSelectBudget::Blocks512)) {
    case QsaSelectBudget::Blocks512:
        return ops::QsaSelectBudget::Blocks512;
    case QsaSelectBudget::Blocks1024:
        return ops::QsaSelectBudget::Blocks1024;
    case QsaSelectBudget::Blocks2048:
        return ops::QsaSelectBudget::Blocks2048;
    }
    throw std::invalid_argument("invalid QSA select budget");
}

[[nodiscard]] inline ops::MoeActivationProfile
moe_activation_profile(ExpertPrefillActivation activation) {
    switch (activation) {
    case ExpertPrefillActivation::A8:
        return ops::MoeActivationProfile::A8;
    case ExpertPrefillActivation::A16:
        return ops::MoeActivationProfile::A16;
    }
    throw std::invalid_argument("invalid expert prefill activation");
}

[[nodiscard]] inline ProgramOptions make_program_options(const EngineOptions& options) {
    ProgramOptions out;
    out.ngram_table                                 = options.ngram_table_path;
    out.ngram_ram_capacity_bytes                    = options.ngram_ram_capacity_bytes;
    out.expert_route_profile_path                   = options.expert_route_profile_path;
    out.speculation_log_path                        = options.speculation_log_path;
    out.expert_helper_pci                           = options.expert_helper_pci;
    const ninfer::ExpertResidencyOptions& residency = options.expert_residency;
    if ((residency.mode == ninfer::ExpertResidency::Adaptive || residency.tuned()) &&
        !options.expert_helper_pci) {
        throw std::invalid_argument("--expert-residency needs --expert-helper-pci");
    }
    if (residency.tuned() && residency.mode != ninfer::ExpertResidency::Adaptive) {
        throw std::invalid_argument("--expert-residency-* parameters need --expert-residency "
                                    "adaptive");
    }
#ifdef NINFER_QWEN4_EXPERT_HELPER
    out.expert_residency           = residency.mode == ninfer::ExpertResidency::Adaptive
                                         ? ExpertResidencyMode::Adaptive
                                         : ExpertResidencyMode::Static;
    ExpertMovementParams& movement = out.expert_movement;
    if (residency.half_life_lookups) {
        movement.half_life_lookups = *residency.half_life_lookups;
        movement.guard_lookups     = *residency.half_life_lookups / 4;
    }
    if (residency.hysteresis) { movement.hysteresis = *residency.hysteresis; }
    if (residency.gen5_starts) { movement.gen5_starts = *residency.gen5_starts; }
    if (residency.x4_starts) { movement.x4_starts = *residency.x4_starts; }
    if (residency.criticality_gate) { movement.criticality_gate = *residency.criticality_gate; }
    movement.validate();
#endif
    out.load_progress  = options.load_progress.callback;
    out.context_tokens = static_cast<std::int32_t>(options.max_context);
    out.lanes          = static_cast<std::int32_t>(options.max_concurrency);
    if (options.kv_capacity.mode == KvCapacityMode::Explicit) {
        out.kv_capacity_tokens = options.kv_capacity.explicit_tokens;
    }
    out.speculative              = options.speculative;
    out.kv_format                = qsa_kv_format(options.kv_cache);
    out.forward.max_chunk_tokens = static_cast<std::int32_t>(options.prefill_chunk);
#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
    // Resident records stream no expert windows, so a layer-major super-chunk would amortize
    // nothing while holding its four-stream residual and n-gram rows (about 22 KiB per token); one
    // sub-chunk per prefill step also lets a short request interrupt at every chunk.
    out.forward.super_chunk_tokens = out.forward.max_chunk_tokens;
    if (options.kv_capacity.mode == KvCapacityMode::Automatic) {
        out.kv_capacity_headroom_bytes = options.kv_capacity.automatic_headroom_bytes;
    }
#endif
    out.forward.select_budget = qsa_select_budget(options.qsa_select_budget);
    if (options.expert_prefill_activation) {
        out.forward.prefill_activation = moe_activation_profile(*options.expert_prefill_activation);
    }
    return out;
}

// Tokens of one prefill step: one super-chunk, the prefill interruption unit.
[[nodiscard]] inline std::int32_t prefill_step_tokens(const ProgramOptions& options) noexcept {
    return options.forward.super_chunk_tokens;
}

// The continuation image size the checkpoint slab is sized by before the State exists: the
// DFlash2 context and pending features travel with it when the companion drafts.
[[nodiscard]] inline std::size_t continuation_bytes(const EngineOptions& options) {
    return State::continuation_bytes(options.speculative.backend == SpeculativeBackend::DFlash
                                         ? DflashExecution::Enabled
                                         : DflashExecution::Disabled);
}

// Reports the routed-expert prefill activation and, with idle KV eviction on, the expert cache's
// flex demand against the headroom that gates eviction.
inline void log_program_startup(const Program& program, const ProgramOptions& options,
                                bool idle_eviction, std::int64_t headroom_tokens,
                                std::int64_t headroom_extents) {
    std::clog << "qwen4 routed-expert prefill activation: "
              << (options.forward.prefill_activation == ops::MoeActivationProfile::A8 ? "A8"
                                                                                      : "A16")
              << '\n';
    if (!idle_eviction) { return; }
    const std::int64_t extent_tokens = std::int64_t{program.extents().extent_pages()} * kPageTokens;
    std::clog << "idle KV eviction: ";
#ifndef NINFER_QWEN4_RESIDENT_EXPERTS
    const FlexDemand& demand = program.flex_demand();
    std::clog << "expert cache flex demand " << demand.slots << " F3 records = " << demand.extents
              << " extents = " << demand.tokens << " KV tokens, ";
    constexpr std::string_view region = "flex region";
#else
    constexpr std::string_view region = "pool";
#endif
    std::clog << "headroom " << headroom_tokens << " tokens = " << headroom_extents
              << " extents of " << extent_tokens << " tokens, " << region << ' '
              << program.extents().extents() << " extents\n";
}

// Binds disk entries to the DFlash2 continuation layout, the n-gram table's contents and the QSA
// select budget, every one of which changes the represented continuation.
inline void complete_disk_fingerprint(qwen3_6::detail::DiskFingerprint& fingerprint,
                                      const EngineOptions& options,
                                      const ProgramOptions& program_options) {
    if (options.speculative.backend == SpeculativeBackend::DFlash) {
        fingerprint.snapshot_version = dflash_metadata::kVersion;
    }
    fingerprint.flash_next_ngram_identity = table_content_identity(options.ngram_table_path);
    fingerprint.flash_next_select_budget =
        static_cast<std::uint32_t>(program_options.forward.select_budget);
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
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
        const runtime::ChainLogRecord record = runtime::ChainLogRequest{
            .request       = request,
            .prompt_tokens = prompt_tokens,
            .output_tokens = output_tokens,
            .law           = runtime::adaptive_draft_law(sampling.temperature, sampling.p_less),
            .temperature   = sampling.temperature,
            .outcome = !reason                              ? runtime::ChainLogOutcome::Failed
                       : *reason == FinishReason::Cancelled ? runtime::ChainLogOutcome::Cancelled
                                                            : runtime::ChainLogOutcome::Completed};
#else
        const SpeculationLogRecord record = LoggedSpeculationRequest{
            .request       = request,
            .prompt_tokens = prompt_tokens,
            .output_tokens = output_tokens,
            .sampler       = logged_sampler(sampling.temperature, sampling.p_less),
            .temperature   = sampling.temperature,
            .outcome       = !reason                              ? LoggedOutcome::Failed
                             : *reason == FinishReason::Cancelled ? LoggedOutcome::Cancelled
                                                                  : LoggedOutcome::Completed};
#endif
        log->submit(std::span(&record, 1));
    }
}

// The Qwen4-family expert cache reports no per-lookup statistics.
[[nodiscard]] inline std::optional<RoutedExpertStats>
routed_expert_stats(const Program& /*program*/) noexcept {
    return std::nullopt;
}

// The expert helper's memory report, when the leaf compiles the helper and one is attached.
inline void complete_memory_summary([[maybe_unused]] const ProgramMemory& memory,
                                    [[maybe_unused]] MemorySummary& out) {
#ifdef NINFER_QWEN4_EXPERT_HELPER
    if (memory.helper) {
        const auto& helper = *memory.helper;
        out.expert_helper  = ExpertHelperMemorySummary{
            .free_at_start_bytes    = helper.free_at_start_bytes,
            .reserve_bytes          = helper.reserve_bytes,
            .record_bytes           = helper.record_bytes,
            .nonrecord_device_bytes = helper.nonrecord_device_bytes,
            .cuda_device_bytes      = helper.cuda_device_bytes,
            .mailbox_host_bytes     = helper.mailbox_host_bytes,
            .record_counts          = helper.record_counts,
        };
    }
#endif
}

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
