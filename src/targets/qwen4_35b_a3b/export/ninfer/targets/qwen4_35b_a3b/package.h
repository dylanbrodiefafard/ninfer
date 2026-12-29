#pragma once

// The registered qwen4-35b-a3b/nvfp4-fp8 package: identity, Engine option checks, loading, the
// shared Qwen3.6 frontend, and the Qwen4-35B-A3B instantiation of the paged-Program EngineProgram
// (runtime/engine/paged_program/engine_program_surface.inc), the adapter through which the Engine's
// ConcurrentExecutor drives the family Program.

#define NINFER_PAGED_PROGRAM_SURFACE_NS qwen4_35b_a3b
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

namespace targets::qwen4_35b_a3b {

struct Package {
    static constexpr bool supports_context_checkpoints = false;
    // Decode runs through CUDA Graphs; validate_options rejects eager decode.
    static constexpr bool captures_cuda_graphs   = true;
    static constexpr std::string_view model_id   = "qwen4-35b-a3b";
    static constexpr std::string_view weights_id = "nvfp4-fp8";
    static constexpr std::string_view target_key = "qwen4_35b_a3b";

    using LoadedModel     = qwen4_35b_a3b::LoadedModel;
    using Frontend        = qwen3_6::Frontend;
    using PreparedPrompt  = qwen3_6::PreparedPrompt;
    using OutputSession   = qwen3_6::OutputSession;
    using Program         = EngineProgram;
    using RequestBasePlan = qwen4_35b_a3b::RequestBasePlan;
    using RequestPlan     = qwen4_35b_a3b::RequestPlan;

    // The checkpoint's published Thinking and Instruct presets.
    [[nodiscard]] static ModelSamplingDefaults sampling_defaults(std::string_view model);
    // Rejects more than twelve concurrent requests, unsupported draft windows/heads/verify widths,
    // context checkpoints, Vision, INT8 or FP8 KV, sparse or Sage attention, eager execution, a
    // missing n-gram table, a prefill chunk above one MoE call and a context beyond the QSA state
    // capacity; std::invalid_argument names the option. The identity-owned options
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
    // Builds the Program over the device memory left after the model: QSA state for the Engine's
    // KV capacity (Automatic: max_concurrency * max_context, capped at the whole pages that fit
    // beside every routed record and the Program's other allocations, and at least one request's
    // context), then every routed record in its fixed slot. `arenas` comes from
    // Program::start_host_arenas for the same options and device.
    [[nodiscard]] static std::unique_ptr<Program>
    create_program(const LoadedModel& model, const EngineOptions& options, DeviceContext& device,
                   std::future<Program::HostArenas> arenas);
};

} // namespace targets::qwen4_35b_a3b
} // namespace ninfer
