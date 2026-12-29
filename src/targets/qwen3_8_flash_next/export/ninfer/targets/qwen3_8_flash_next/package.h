#pragma once

// The registered qwen3.8-flash-next/f3-fp8-nvfp4 package: identity, Engine option checks, loading,
// the shared Qwen3.6 frontend, and the Flash-Next instantiation of the paged-Program EngineProgram
// (runtime/engine/paged_program/engine_program_surface.inc), the adapter through which the Engine's
// ConcurrentExecutor drives the family Program.

#define NINFER_PAGED_PROGRAM_SURFACE_NS qwen3_8_flash_next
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

namespace targets::qwen3_8_flash_next {

struct Package {
    static constexpr bool supports_context_checkpoints = false;
    // Decode runs through CUDA Graphs; validate_options rejects eager decode.
    static constexpr bool captures_cuda_graphs   = true;
    static constexpr std::string_view model_id   = "qwen3.8-flash-next";
    static constexpr std::string_view weights_id = "f3-fp8-nvfp4";
    static constexpr std::string_view target_key = "qwen3_8_flash_next";

    using LoadedModel     = qwen3_8_flash_next::LoadedModel;
    using Frontend        = qwen3_6::Frontend;
    using PreparedPrompt  = qwen3_6::PreparedPrompt;
    using OutputSession   = qwen3_6::OutputSession;
    using Program         = EngineProgram;
    using RequestBasePlan = qwen3_8_flash_next::RequestBasePlan;
    using RequestPlan     = qwen3_8_flash_next::RequestPlan;

    // The checkpoint's published Thinking and Instruct presets.
    [[nodiscard]] static ModelSamplingDefaults sampling_defaults(std::string_view model);
    // Rejects more than twelve concurrent requests, unsupported draft windows/heads/verify widths,
    // context checkpoints, Vision, INT8 or FP8 KV, sparse or Sage attention, eager execution, a
    // missing n-gram table, a prefill chunk above the super-chunk and a context beyond the QSA
    // state capacity; std::invalid_argument names the option. The identity-owned options
    // (validate_identity_options, startup_options.h) are admitted before this runs.
    static void validate_options(const EngineOptions& options);
    // Reads the host resources and starts streaming dense tensors at stable addresses. The
    // Reader and device must outlive the LoadedModel, whose destruction joins the stream whether
    // or not a Program was built; Program construction joins it before the first dense read. No
    // option changes what this target loads.
    [[nodiscard]] static std::unique_ptr<LoadedModel> start_load(const artifact::Reader& reader,
                                                                 const EngineOptions& options,
                                                                 DeviceContext& device,
                                                                 artifact::LoadProgress* progress);
    [[nodiscard]] static Frontend make_frontend(const LoadedModel& model);
    // Builds the Program over all free device memory after the model: QSA state for the Engine's
    // KV capacity (Automatic: max_concurrency * max_context), then the expert cache. `arenas` comes
    // from Program::start_host_arenas for the same options and device.
    [[nodiscard]] static std::unique_ptr<Program>
    create_program(const LoadedModel& model, const EngineOptions& options, DeviceContext& device,
                   std::future<Program::HostArenas> arenas);
};

} // namespace targets::qwen3_8_flash_next
} // namespace ninfer
