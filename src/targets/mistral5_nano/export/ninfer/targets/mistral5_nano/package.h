#pragma once

// The registered mistral5-nano/mxfp4-mxfp8 package: identity, Engine option checks, loading, the
// shared frontend in its Mistral v15 dialect, and the Mistral 5 Nano instantiation of the
// paged-Program EngineProgram (runtime/engine/paged_program/engine_program_surface.inc), the
// adapter through which the Engine's ConcurrentExecutor drives the family Program.

#define NINFER_PAGED_PROGRAM_SURFACE_NS mistral5_nano
#include "runtime/engine/paged_program/engine_program_surface.inc"
#undef NINFER_PAGED_PROGRAM_SURFACE_NS

#include <ninfer/targets/qwen3_6/frontend.h>
#include <ninfer/targets/qwen3_6/prepared_prompt.h>

#include <future>
#include <memory>
#include <string_view>

namespace ninfer {

struct DeviceContext;

namespace artifact {
class Reader;
struct LoadProgress;
} // namespace artifact

namespace targets::mistral5_nano {

struct Package {
    static constexpr bool supports_context_checkpoints = false;
    // The Program runs eagerly; it captures no CUDA Graphs whatever EngineOptions::use_cuda_graph.
    static constexpr bool captures_cuda_graphs   = false;
    static constexpr std::string_view model_id   = "mistral5-nano";
    static constexpr std::string_view weights_id = "mxfp4-mxfp8";
    static constexpr std::string_view target_key = "mistral5_nano";

    using LoadedModel     = mistral5_nano::LoadedModel;
    using Frontend        = qwen3_6::Frontend;
    using PreparedPrompt  = qwen3_6::PreparedPrompt;
    using OutputSession   = qwen3_6::OutputSession;
    using Program         = EngineProgram;
    using RequestBasePlan = mistral5_nano::RequestBasePlan;
    using RequestPlan     = mistral5_nano::RequestPlan;

    // The checkpoint's published sampling (README: temperature 1.0, top-p 1.0, min-p 0.005), for
    // both modes: reasoning cannot be disabled.
    [[nodiscard]] static ModelSamplingDefaults sampling_defaults(std::string_view model);
    // Rejects more than twenty-four concurrent requests, speculation other than the MTP drafter
    // (DFlash and its options, more than kMaxDrafts drafts, draft options without --spec mtp),
    // context checkpoints, Vision, INT8 or BF16 KV (the DSA state is the model's FP8), sparse or
    // Sage attention, a prefill chunk outside the Forward's bound and a context beyond the DSA
    // capacity; std::invalid_argument names the option. The identity-owned options
    // (validate_identity_options, startup_options.h), which reject the Qwen4-family
    // options and admit one expert helper in a HIP-enabled build, are checked before this runs.
    static void validate_options(const EngineOptions& options);
    // Reads the frontend resource and every dense tensor; the routed-expert records stay in the
    // artifact until the Program places them, and so does the BF16 output head with
    // OutputHead::Mxfp8, whose Program reads it once to make its MXFP8 copy. The Reader and device
    // must outlive the LoadedModel.
    [[nodiscard]] static std::unique_ptr<LoadedModel> start_load(const artifact::Reader& reader,
                                                                 const EngineOptions& options,
                                                                 DeviceContext& device,
                                                                 artifact::LoadProgress* progress);
    [[nodiscard]] static Frontend make_frontend(const LoadedModel& model);
    // Builds the Program over the device memory left after the model: DSA state for the Engine's
    // KV capacity (Automatic: max_concurrency * max_context), then the VRAM expert slots in the
    // memory beyond the Program's reserve and the automatic headroom, and the pinned host pool
    // (--expert-ram-capacity). `arenas` comes from Program::start_host_arenas for the same options
    // and device.
    [[nodiscard]] static std::unique_ptr<Program>
    create_program(const LoadedModel& model, const EngineOptions& options, DeviceContext& device,
                   std::future<Program::HostArenas> arenas);
};

} // namespace targets::mistral5_nano
} // namespace ninfer
