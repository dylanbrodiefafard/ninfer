#pragma once

// Construction of a target served by the shared paged-Program EngineProgram (registry.h,
// LoadedPagedProgramTarget and PagedProgramInstance): the Qwen4-family leaves and Mistral 5 Nano.
// It builds the leaf's LoadedModel and family Program, so only a leaf's registry entry includes it
// (impl/registry_entry.cpp of qwen3_8_flash_next, qwen4_35b_a3b and mistral5_nano), compiled as
// that leaf; each entry explicitly instantiates the templates for its package.

#include "targets/registry.h"
#include "targets/registry_support.h"
#include "targets/startup_options.h"

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/startup_phase.h"
#include "core/paged_kv_cache.h"

#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::targets {

template <class Package>
LoadedPagedProgramTarget<Package>::LoadedPagedProgramTarget(
    std::unique_ptr<typename Package::LoadedModel> stable_model,
    typename Package::Frontend parsed_frontend) noexcept
    : model(std::move(stable_model)), frontend(std::move(parsed_frontend)) {}

template <class Package>
LoadedPagedProgramTarget<Package>::~LoadedPagedProgramTarget() = default;

template <class TargetPackage>
PagedProgramInstance<TargetPackage>::PagedProgramInstance(
    std::unique_ptr<typename Package::LoadedModel> stable_model, const EngineOptions& options,
    DeviceContext& device, std::future<typename Package::Program::HostArenas> host_arenas,
    const char* program_phase)
    : request_memory(device, 0), capacity(options.max_context) {
    // The future joins on unwind before the model's host resources are destroyed.
    auto frontend = std::async(std::launch::async, [&stable_model] {
        return timed_startup_phase("frontend",
                                   [&] { return Package::make_frontend(*stable_model); });
    });
    auto built    = timed_startup_phase(program_phase, [&] {
        return Package::create_program(*stable_model, options, device, std::move(host_arenas));
    });
    auto parsed   = timed_startup_phase("frontend-wait", [&] { return frontend.get(); });
    loaded        = std::make_unique<LoadedPagedProgramTarget<Package>>(std::move(stable_model),
                                                                        std::move(parsed));
    program       = std::move(built);
}

template <class TargetPackage>
PagedProgramInstance<TargetPackage>::~PagedProgramInstance() = default;

// A paged-Program target allocates the dense backing first, builds its Program over the remaining
// memory (paged KV state, then the routed experts) and loads routed experts after the dense pass.
// The Program, not a sizing curve, resolves Automatic KV capacity: max_concurrency * max_context
// tokens, which the routed-expert memory follows; with Qwen4 resident experts, capped at the pages
// that fit beside every routed record (ProgramOptions::kv_capacity_tokens).
template <class Package>
ConstructedTarget construct_paged_program_target(const EngineOptions& options,
                                                 DeviceContext& device,
                                                 const artifact::Reader& reader,
                                                 std::chrono::steady_clock::time_point load_start,
                                                 const char* program_phase) {
    using Clock = std::chrono::steady_clock;
    validate_identity_options(options, Package::model_id);
    Package::validate_options(options);
    const auto& identity = reader.identity();
    if (identity.weights_id != Package::weights_id) {
        throw std::runtime_error("artifact identity '" + identity.model_id + "/" +
                                 identity.weights_id + "' is not supported by target '" +
                                 std::string(Package::target_key) + "'");
    }
    const ModelSamplingDefaults sampling_defaults = Package::sampling_defaults(identity.model_id);
    // The Engine's pinned host regions are allocated while the model loads; the Program joins them
    // before it measures device memory.
    auto host_arenas = Package::Program::start_host_arenas(options, device);
    auto progress    = artifact_progress(options.load_progress);
    auto model       = timed_startup_phase("dense-weights-setup", [&] {
        return Package::start_load(reader, options, device,
                                   progress.callback ? &progress : nullptr);
    });
    // Reported only: dense backing and slots are allocated; host arenas may still be registering.
    const std::size_t available_after_weights = current_free_device_bytes();
    auto instance                             = std::make_unique<PagedProgramInstance<Package>>(
        std::move(model), options, device, std::move(host_arenas), program_phase);
    device.synchronize();

    const artifact::MaterializationStats stats = instance->loaded->model->materialization_stats();
    const MemorySummary memory                 = instance->program->memory_summary();
    const std::uint32_t pages = memory.kv_capacity / static_cast<std::uint32_t>(kPagedKVPageSize);
    runtime::KvCapacityResolution& resolved    = instance->kv_capacity_resolution;
    resolved.mode                              = options.kv_capacity.mode;
    resolved.main_page_groups                  = pages;
    resolved.maximum_main_page_groups          = memory.kv_capacity_max_page_groups;
    resolved.automatic_headroom_bytes          = memory.kv_capacity_headroom_bytes;
    resolved.resolved_tokens                   = memory.kv_capacity;
    resolved.minimum_runtime_reservation_bytes = memory.sequence.capacity_bytes;
    resolved.runtime_reservation_bytes         = memory.sequence.capacity_bytes;
    resolved.available_after_weights_bytes     = available_after_weights;
    resolved.available_after_startup_bytes     = current_free_device_bytes();

    LoadSummary summary;
    summary.target      = std::string(Package::target_key);
    summary.model_id    = identity.model_id;
    summary.weights_id  = identity.weights_id;
    summary.cuda_graphs = Package::captures_cuda_graphs;
    // Every paged-Program target rejects sparse and Sage attention.
    summary.sparse_attention     = false;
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

} // namespace ninfer::targets
