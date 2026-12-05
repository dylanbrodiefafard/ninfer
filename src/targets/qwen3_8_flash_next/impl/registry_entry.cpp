// The qwen3.8-flash-next registry entry. It destroys and builds the leaf's LoadedModel and family
// Program, so it compiles as that leaf (targets/qwen4/impl/leaf.h); the registry names it through
// the macro-free declaration in targets/registry.h.

#include "targets/registry.h"
#include "targets/registry_support.h"

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/startup_phase.h"
#include "ninfer/ops/qsa.h"
#include "targets/qwen3_8_flash_next/impl/load/binder.h"

#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets {
namespace {

using Clock = std::chrono::steady_clock;

} // namespace

// qwen3.8-flash-next allocates the dense backing first, builds its Program over the remaining
// memory (QSA state, then the expert cache) and loads routed experts after the dense pass. The KV
// capacity is not traded against device memory by a sizing curve; Automatic reserves
// max_concurrency * max_context tokens.
ConstructedTarget construct_qwen3_8_flash_next(const EngineOptions& options, DeviceContext& device,
                                               const artifact::Reader& reader,
                                               Clock::time_point load_start) {
    Qwen3_8FlashNext::validate_options(options);
    const auto& identity = reader.identity();
    if (identity.weights_id != Qwen3_8FlashNext::weights_id) {
        throw std::runtime_error("artifact identity '" + identity.model_id + "/" +
                                 identity.weights_id + "' is not supported by target '" +
                                 std::string(Qwen3_8FlashNext::target_key) + "'");
    }
    const ModelSamplingDefaults sampling_defaults =
        Qwen3_8FlashNext::sampling_defaults(identity.model_id);
    // The Engine's pinned host regions are allocated while the model loads; the Program joins them
    // before it measures device memory.
    auto host_arenas = Qwen3_8FlashNext::Program::start_host_arenas(options, device);
    auto progress    = artifact_progress(options.load_progress);
    auto model       = timed_startup_phase("dense-weights-setup", [&] {
        return Qwen3_8FlashNext::start_load(reader, device,
                                            progress.callback ? &progress : nullptr);
    });
    // Reported only: dense backing and slots are allocated; host arenas may still be registering.
    const std::size_t available_after_weights = current_free_device_bytes();
    auto instance = std::make_unique<Qwen3_8FlashNextInstance>(std::move(model), options, device,
                                                               std::move(host_arenas));
    device.synchronize();

    const artifact::MaterializationStats stats = instance->loaded->model->materialization_stats();
    const MemorySummary memory                 = instance->program->memory_summary();
    const std::uint32_t pages =
        memory.kv_capacity / static_cast<std::uint32_t>(ops::kQsaPageTokens);
    runtime::KvCapacityResolution& resolved    = instance->kv_capacity_resolution;
    resolved.mode                              = options.kv_capacity.mode;
    resolved.main_page_groups                  = pages;
    resolved.maximum_main_page_groups          = pages;
    resolved.resolved_tokens                   = memory.kv_capacity;
    resolved.minimum_runtime_reservation_bytes = memory.sequence.capacity_bytes;
    resolved.runtime_reservation_bytes         = memory.sequence.capacity_bytes;
    resolved.available_after_weights_bytes     = available_after_weights;
    resolved.available_after_startup_bytes     = current_free_device_bytes();

    LoadSummary summary;
    summary.target               = std::string(Qwen3_8FlashNext::target_key);
    summary.model_id             = identity.model_id;
    summary.weights_id           = identity.weights_id;
    summary.load_seconds         = std::chrono::duration<double>(Clock::now() - load_start).count();
    summary.upload_seconds       = stats.upload_seconds;
    summary.artifact_bytes_read  = stats.file_bytes;
    summary.host_to_device_bytes = stats.h2d_bytes;
    summary.mapped_host_bytes    = stats.mapped_host_bytes;
    summary.peak_staging_bytes   = stats.peak_staging_bytes;
    summary.tensor_count         = stats.tensor_count;
    summary.resource_count       = stats.resource_count;
    return ConstructedTarget{.active            = std::move(instance),
                             .load              = std::move(summary),
                             .sampling_defaults = sampling_defaults};
}

LoadedQwen3_8FlashNext::LoadedQwen3_8FlashNext(
    std::unique_ptr<Qwen3_8FlashNext::LoadedModel> stable_model,
    Qwen3_8FlashNext::Frontend parsed_frontend) noexcept
    : model(std::move(stable_model)), frontend(std::move(parsed_frontend)) {}

LoadedQwen3_8FlashNext::~LoadedQwen3_8FlashNext() = default;

Qwen3_8FlashNextInstance::Qwen3_8FlashNextInstance(
    std::unique_ptr<Qwen3_8FlashNext::LoadedModel> stable_model, const EngineOptions& options,
    DeviceContext& device, std::future<Qwen3_8FlashNext::Program::HostArenas> host_arenas)
    : request_memory(device, 0), capacity(options.max_context) {
    // The future joins on unwind before the model's host resources are destroyed.
    auto frontend = std::async(std::launch::async, [&stable_model] {
        return timed_startup_phase("frontend",
                                   [&] { return Qwen3_8FlashNext::make_frontend(*stable_model); });
    });
    auto built    = timed_startup_phase("flash-next-program", [&] {
        return Qwen3_8FlashNext::create_program(*stable_model, options, device,
                                                std::move(host_arenas));
    });
    auto parsed   = timed_startup_phase("frontend-wait", [&] { return frontend.get(); });
    loaded  = std::make_unique<LoadedQwen3_8FlashNext>(std::move(stable_model), std::move(parsed));
    program = std::move(built);
}

Qwen3_8FlashNextInstance::~Qwen3_8FlashNextInstance() = default;

} // namespace ninfer::targets
