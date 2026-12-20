#pragma once

#include "ninfer/types.h"
#include "product/startup_options.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

// Protocol default when the client omits max_tokens. Engine independently
// clamps the request to its effective context capacity.
inline constexpr int kDefaultMaxTokens                    = 8192;
inline constexpr std::size_t kDefaultMaxRequestBytes      = 384ULL << 20;
inline constexpr std::size_t kDefaultResponseStoreRecords = 1024;
inline constexpr std::size_t kDefaultResponseStoreBytes   = 256ULL << 20;

struct ServeOptions {
    bool help_requested      = false;
    bool generation_recovery = true;
    std::string artifact_path;
    std::string host = "127.0.0.1";
    int port         = 8080;
    std::string api_key;                          // empty => no auth
    std::optional<std::string> model_id_override; // unset => artifact identity.model_id
    std::string request_log_jsonl;                // empty => structured request logging disabled
    std::uint32_t max_context          = 8192;
    KvCapacityPolicy kv_capacity       = KvCapacityPolicy::automatic();
    std::uint32_t max_concurrency      = 1;
    std::uint32_t max_pending_requests = 16;
    std::uint32_t pending_timeout_ms   = 300000;
    // Resolved from the artifact (product::resolve_prefill_chunk_startup) unless --prefill-chunk
    // names it.
    std::uint32_t prefill_chunk                       = 4096;
    product::StartupSelection prefill_chunk_selection = product::StartupSelection::ArtifactDefault;
    std::uint32_t mixed_forward                       = 4096;
    std::uint32_t mixed_forward_rounds                = 12;
    std::uint32_t mixed_forward_min_tokens            = 4096;
    std::optional<std::uint32_t> kv_idle_timeout;
    std::optional<std::uint32_t> kv_idle_headroom;
    std::size_t kv_ram_capacity_bytes   = 0;
    std::uint32_t kv_ram_system_prompts = 0;
    std::size_t kv_disk_capacity_bytes  = 0;
    std::filesystem::path kv_disk_location;
    KvDiskCompress kv_disk_compress        = KvDiskCompress::Off;
    std::uint32_t log_stats_interval_ms    = 5000; // 0 disables periodic Engine throughput logs
    std::size_t max_request_bytes          = kDefaultMaxRequestBytes;
    std::size_t response_store_max_records = kDefaultResponseStoreRecords;
    std::size_t response_store_max_bytes   = kDefaultResponseStoreBytes;
    int device                             = 0;
    // Resolved from the artifact (product::resolve_kv_cache_startup) unless --kv-dtype names it.
    KvCacheStorage kv_cache                      = KvCacheStorage::Nvfp4;
    product::StartupSelection kv_cache_selection = product::StartupSelection::ArtifactDefault;
    bool sage_attn                               = false; // Sage3-style FP4-PV (requires Nvfp4 KV)
    float keep_frac                              = 1.0f;
    float xattn_tau                              = 1.0f;
    SpeculativeOptions speculative;
    product::StartupSelection speculative_selection = product::StartupSelection::ArtifactDefault;
    bool enable_vision                              = false;
    bool use_cuda_graph                             = true;
    bool allow_prefix_reuse                         = true;
    std::vector<std::uint32_t> context_checkpoint_marks;
    // qwen3.8-flash-next only.
    std::filesystem::path ngram_table_path;
    std::uint64_t ngram_ram_capacity_bytes = 0;
    std::optional<std::uint64_t> expert_ram_capacity_bytes;
    std::filesystem::path expert_route_profile_path;
    std::filesystem::path speculation_log_path;
    std::optional<std::string> expert_helper_pci;
    ExpertResidencyOptions expert_residency;
    std::optional<QsaSelectBudget> qsa_select_budget;
    std::optional<ExpertPrefillActivation> expert_prefill_activation;
    bool enable_thinking =
        true; // default thinking mode for the generation prompt (--no-thinking opts out)
    bool preserve_thinking = false;
    std::optional<std::uint32_t> default_thinking_token_budget; // unset => unlimited
    std::string system_prepend;
    int default_max_tokens = kDefaultMaxTokens;
    bool enable_cors       = false; // send permissive CORS headers for browser UIs
    // Process-level explicit overrides layered between registered model/mode defaults and request
    // fields. An omitted seed is replaced per request with a fresh random seed.
    SamplingOverrides sampling_overrides;
    bool greedy = false; // --greedy: force temperature 0 (exact argmax)

    // Exact process argv for the server-start record. Secret-bearing option values are redacted
    // while parsing; this is provenance only and never affects execution.
    std::vector<std::string> startup_argv;
};

ServeOptions parse_serve_options(int argc, char** argv);
std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_id);
std::string serve_usage_text(const char* argv0);

} // namespace ninfer::serve
