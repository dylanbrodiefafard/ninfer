#pragma once

#include "ninfer/types.h"
#include "product/startup_options.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::cli {

struct Options {
    bool help_requested = false;

    std::filesystem::path artifact_path;
    std::string prompt;
    std::filesystem::path messages_path;
    std::filesystem::path json_schema_path;
    std::filesystem::path grammar_path;
    bool json_object = false;

    std::uint32_t max_new        = 128;
    std::uint32_t max_context    = 2048;
    KvCapacityPolicy kv_capacity = KvCapacityPolicy::automatic();
    std::optional<std::uint32_t> kv_idle_timeout;
    std::optional<std::uint32_t> kv_idle_headroom;
    std::optional<std::uint32_t> kv_expert_floor;
    std::optional<std::uint32_t> kv_idle_floor_timeout;
    std::optional<std::uint32_t> kv_idle_tool_timeout;
    std::size_t kv_ram_capacity_bytes   = 0;
    std::uint32_t kv_ram_system_prompts = 0;
    std::size_t kv_disk_capacity_bytes  = 0;
    std::filesystem::path kv_disk_location;
    KvDiskCompress kv_disk_compress = KvDiskCompress::Off;
    int device                      = 0;
    // Resolved from the artifact (product::resolve_prefill_chunk_startup) unless --prefill-chunk
    // names it.
    std::uint32_t prefill_chunk                       = 4096;
    product::StartupSelection prefill_chunk_selection = product::StartupSelection::ArtifactDefault;

    // Resolved from the artifact (product::resolve_kv_cache_startup) unless --kv-dtype names it.
    KvCacheStorage kv_cache                      = KvCacheStorage::Nvfp4;
    product::StartupSelection kv_cache_selection = product::StartupSelection::ArtifactDefault;
    bool sage_attn                               = false;
    float keep_frac                              = 1.0f;
    float xattn_tau                              = 1.0f;
    SpeculativeOptions speculative;
    product::StartupSelection speculative_selection = product::StartupSelection::ArtifactDefault;
    bool enable_vision                              = false;
    bool use_cuda_graph                             = true;
    // qwen3.8-flash-next only.
    std::filesystem::path ngram_table_path;
    std::uint64_t ngram_ram_capacity_bytes = 0;
    std::optional<std::uint64_t> expert_ram_capacity_bytes;
    std::filesystem::path expert_route_profile_path;
    std::filesystem::path speculation_log_path;
    std::vector<std::string> expert_helper_pci;
    std::optional<ExpertHelperDispatch> expert_helper_dispatch;
    std::optional<ExpertHelperReturn> expert_helper_return;
    std::optional<RoutedPrepare> routed_prepare;
    std::filesystem::path expert_counts_path;
    bool expert_mirror_any = false;
    OutputHead output_head = OutputHead::Bf16;
    std::filesystem::path expert_counts_history_path;
    ExpertResidencyOptions expert_residency;
    std::optional<QsaSelectBudget> qsa_select_budget;
    std::optional<ExpertPrefillActivation> expert_prefill_activation;

    bool capture_context_checkpoint = false;
    std::vector<std::uint32_t> context_checkpoint_marks;

    std::optional<std::uint32_t> thinking_token_budget;
    bool raw_output      = false;
    bool print_token_ids = false;
    bool enable_thinking = true;
    std::optional<ReasoningEffort> reasoning_effort;

    std::vector<TokenId> stop_token_ids;
    std::vector<StopString> stop_strings;

    // Omitted fields are resolved from the loaded model and rendered prompt mode by Engine.
    SamplingOverrides sampling;
    bool greedy = false;
};

[[nodiscard]] Options parse_options(int argc, char** argv);
[[nodiscard]] std::string usage_text(const char* argv0);

} // namespace ninfer::cli
