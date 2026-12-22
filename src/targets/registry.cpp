#include "targets/registry.h"
#include "targets/startup_options.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/startup_phase.h"
#include "runtime/engine/kv_capacity.h"

#include "load/binder.h"
#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/sparse_mqa.h"

#include <chrono>
#include <cstdint>
#include <exception>
#include <future>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::targets {
namespace {

using Clock = std::chrono::steady_clock;

void validate_options(const EngineOptions& options) {
    validate_speculative_backend(options.speculative.backend);
    if (options.artifact_path.empty()) {
        throw std::invalid_argument("Engine artifact_path must not be empty");
    }
    if (options.artifact_path.extension() != ".ninfer") {
        throw std::invalid_argument("NInfer accepts only .ninfer artifacts");
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit:
        if (options.kv_capacity.explicit_tokens == 0) {
            throw std::invalid_argument("Engine explicit kv_capacity must be nonzero");
        }
        if (options.kv_capacity.automatic_headroom_bytes != 0) {
            throw std::invalid_argument(
                "Engine explicit kv_capacity must not carry automatic headroom");
        }
        break;
    case KvCapacityMode::Automatic:
        if (options.kv_capacity.explicit_tokens != 0) {
            throw std::invalid_argument(
                "Engine automatic kv_capacity must not carry explicit tokens");
        }
        break;
    default:
        throw std::invalid_argument("Engine kv_capacity mode is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1," +
                                    std::to_string(kMaximumConcurrency) + "]");
    }
    if (options.max_pending_requests == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine pending request capacity and timeout must be nonzero");
    }
    validate_kv_system_prompt_options(options.kv_ram_capacity_bytes, options.kv_ram_system_prompts);
    validate_kv_disk_options(options.kv_ram_capacity_bytes, options.kv_disk_capacity_bytes,
                             options.kv_disk_location);
}

artifact::LoadProgress artifact_progress(const LoadProgress& progress) {
    return artifact::LoadProgress{.callback = progress.callback};
}

std::size_t runtime_bytes_after_planned_weights(std::uint64_t weight_bytes) {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (weight_bytes > free_bytes) {
        throw std::invalid_argument("model weights require " + std::to_string(weight_bytes) +
                                    " bytes of device memory, but only " +
                                    std::to_string(free_bytes) +
                                    " bytes are free before loading weights");
    }
    return free_bytes - static_cast<std::size_t>(weight_bytes);
}

std::size_t current_free_device_bytes() {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes;
}

// Automatic sizing claims nearly all free device memory, so memory taken by another process
// between sizing and allocation (or before startup) surfaces here. Name the knob that fixes it.
template <class Fn>
decltype(auto) with_automatic_headroom_hint(const KvCapacityPolicy& policy, Fn&& fn) {
    if (policy.mode != KvCapacityMode::Automatic) { return fn(); }
    try {
        return fn();
    } catch (const std::exception& error) {
        throw std::runtime_error(
            std::string(error.what()) + " (automatic KV capacity left " +
            std::to_string(policy.automatic_headroom_bytes / (1024ULL * 1024ULL)) +
            " MiB of device memory free; if a desktop or another process also uses this GPU, "
            "raise --kv-capacity-headroom or set --kv-capacity N)");
    }
}

// Engine options that only qwen3.8-flash-next implements, and --prefill-mode and --prefill-step,
// which only deepseek-v4.1-flash implements.
void reject_flash_next_and_deepseek_options(const EngineOptions& options,
                                            std::string_view target_key) {
    static_cast<void>(validate_expert_helper_option(options.expert_helper_pcis,
                                                    options.expert_helper_roles, target_key));
    (void)resolve_kv_idle_timeout(options.kv_idle_timeout, options.kv_ram_capacity_bytes,
                                  target_key);
    (void)resolve_kv_idle_headroom(options.kv_idle_headroom, options.kv_idle_timeout,
                                   options.kv_ram_capacity_bytes, target_key);
    if (!options.expert_route_profile_path.empty()) {
        throw std::invalid_argument("--expert-route-profile applies only to qwen3.8-flash-next "
                                    "and deepseek-v4.1-flash, not to target '" +
                                    std::string(target_key) + "'");
    }
    if (!options.speculation_log_path.empty()) {
        throw std::invalid_argument("--speculation-log applies only to qwen3.8-flash-next "
                                    "DFlash2 and deepseek-v4.1-flash DSpark, not to target '" +
                                    std::string(target_key) + "'");
    }
    if (options.expert_residency.mode != ExpertResidency::Static ||
        options.expert_residency.tuned()) {
        throw std::invalid_argument("--expert-residency applies only to qwen3.8-flash-next, not "
                                    "to target '" +
                                    std::string(target_key) + "'");
    }
    if (!options.ngram_table_path.empty() || options.ngram_ram_capacity_bytes.has_value() ||
        options.qsa_select_budget.has_value() || options.expert_prefill_activation.has_value()) {
        throw std::invalid_argument("--ngram-table, --ngram-ram-capacity, --qsa-select-budget and "
                                    "--expert-prefill-activation apply only to "
                                    "qwen3.8-flash-next, not to target '" +
                                    std::string(target_key) + "'");
    }
    if (options.prefill_mode.has_value() || options.prefill_step.has_value()) {
        throw std::invalid_argument("--prefill-mode and --prefill-step apply only to "
                                    "deepseek-v4.1-flash, not to target '" +
                                    std::string(target_key) + "'");
    }
}

template <class Target, class Loaded, class Instance>
ConstructedTarget construct_registered(const EngineOptions& options, DeviceContext& device,
                                       artifact::Reader& reader, Clock::time_point load_start,
                                       std::string_view target_key) {
    reject_flash_next_and_deepseek_options(options, target_key);
    if (!options.expert_profile.empty()) {
        throw std::invalid_argument("--expert-profile is a DeepSeek 1214 superset option");
    }
    if (!options.expert_primary_pins.empty()) {
        throw std::invalid_argument("--expert-primary-pins is a DeepSeek-V4.1-Flash option");
    }
    if (!options.expert_placement_counts.empty()) {
        throw std::invalid_argument("--expert-placement-counts is a DeepSeek-V4.1-Flash option");
    }
    if (options.expert_pair_split) {
        throw std::invalid_argument("--expert-pair-split is a DeepSeek-V4.1-Flash option");
    }
    if (options.expert_helper_margin_mib) {
        throw std::invalid_argument("--expert-helper-margin is a DeepSeek-V4.1-Flash option");
    }
    if (options.expert_flex_mirrors) {
        throw std::invalid_argument("--expert-flex-mirrors is a DeepSeek-V4.1-Flash option");
    }
    const auto& identity = reader.identity();
    artifact::Binder binder(reader);
    const auto weights_profile                    = Target::resolve_weights(identity, binder);
    const ModelSamplingDefaults sampling_defaults = Target::sampling_defaults(identity.model_id);

    EngineOptions planned = options;
    planned.model_id      = identity.model_id;
    planned.weights_id    = identity.weights_id;
    auto load_plan        = Target::plan_load(binder, planned, weights_profile);
    if (options.kv_disk_capacity_bytes != 0) {
        planned.artifact_tensor_identity = load_plan.cache_tensor_identity(reader);
    }

    auto sequence_planner = Target::make_sequence_planner(device, planned, weights_profile);
    const runtime::SequenceCapacityCurve curve = sequence_planner.capacity_curve();
    const std::size_t preflight_runtime_bytes =
        runtime_bytes_after_planned_weights(load_plan.materialization().device_capacity_bytes);
    with_automatic_headroom_hint(options.kv_capacity, [&] {
        (void)runtime::resolve_kv_capacity(options.kv_capacity, curve, preflight_runtime_bytes);
    });

    std::future<std::unique_ptr<HostPinnedArena>> kv_ram_future;
    if (options.kv_ram_capacity_bytes != 0) {
        const int device_index      = options.device;
        const std::size_t ram_bytes = options.kv_ram_capacity_bytes;
        kv_ram_future               = std::async(std::launch::async, [device_index, ram_bytes] {
            CUDA_CHECK(cudaSetDevice(device_index));
            return std::make_unique<HostPinnedArena>(ram_bytes);
        });
    }

    auto progress     = artifact_progress(options.load_progress);
    auto materialized = artifact::materialize(reader, load_plan.materialization(), device,
                                              progress.callback ? &progress : nullptr);
    const artifact::MaterializationStats stats = materialized.stats();

    auto model = Target::construct_loaded_model(std::move(load_plan), std::move(materialized));
    device.synchronize();
    runtime::KvCapacityResolution capacity_resolution =
        with_automatic_headroom_hint(options.kv_capacity, [&] {
            return runtime::resolve_kv_capacity(options.kv_capacity, curve,
                                                current_free_device_bytes());
        });
    auto sequence_plan = std::move(sequence_planner).finalize(capacity_resolution.main_page_groups);
    if (sequence_plan.device_reservation_bytes() != capacity_resolution.runtime_reservation_bytes ||
        sequence_plan.kv_capacity() != capacity_resolution.resolved_tokens) {
        throw std::logic_error("resolved KV capacity does not match the finalized target plan");
    }
    std::unique_ptr<HostPinnedArena> kv_ram_arena;
    if (kv_ram_future.valid()) { kv_ram_arena = kv_ram_future.get(); }
    auto loaded   = std::make_unique<Loaded>(std::move(model));
    auto instance = with_automatic_headroom_hint(options.kv_capacity, [&] {
        auto constructed =
            std::make_unique<Instance>(std::move(loaded), capacity_resolution,
                                       std::move(sequence_plan), device, std::move(kv_ram_arena));
        device.synchronize();
        return constructed;
    });
    instance->kv_capacity_resolution.available_after_startup_bytes = current_free_device_bytes();

    LoadSummary summary;
    summary.target               = std::string(target_key);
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

// qwen3.8-flash-next allocates the dense backing first, builds its Program over the remaining
// memory (QSA state, then the expert cache) and loads routed experts after the dense pass. The KV
// capacity is not traded against device memory by a sizing curve; Automatic reserves
// max_concurrency * max_context tokens.
ConstructedTarget construct_flash_next(const EngineOptions& options, DeviceContext& device,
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

// deepseek-v4.1-flash/gsq-rco-coder materializes its dense model, then builds its Program over
// the remaining device memory: lane state for the Engine's KV capacity (Automatic:
// max_concurrency * max_context), the workspace, and the expert slots in what is left (the other
// records stay in pinned host memory).
ConstructedTarget construct_deepseek(const EngineOptions& options, DeviceContext& device,
                                     const artifact::Reader& reader, Clock::time_point load_start) {
    DeepSeekV4_1Flash::validate_options(options);
    const auto& identity = reader.identity();
    if (identity.weights_id != DeepSeekV4_1Flash::weights_id) {
        throw std::runtime_error("artifact identity '" + identity.model_id + "/" +
                                 identity.weights_id + "' is not supported by target '" +
                                 std::string(DeepSeekV4_1Flash::target_key) + "'");
    }
    auto progress                             = artifact_progress(options.load_progress);
    auto model                                = timed_startup_phase("dense-weights", [&] {
        return DeepSeekV4_1Flash::load(reader, device, progress.callback ? &progress : nullptr,
                                       options.expert_profile, options.expert_primary_pins,
                                       options.expert_placement_counts);
    });
    const std::size_t available_after_weights = current_free_device_bytes();
    auto instance = std::make_unique<DeepSeekV4_1FlashInstance>(std::move(model), options, device);
    device.synchronize();

    const artifact::MaterializationStats stats = instance->loaded->model->materialization_stats();
    const MemorySummary memory                 = instance->program->memory_summary();
    const std::uint32_t pages =
        memory.kv_capacity / static_cast<std::uint32_t>(ops::kCompressedPageTokens);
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
    summary.target               = std::string(DeepSeekV4_1Flash::target_key);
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
                             .sampling_defaults = DeepSeekV4_1Flash::sampling_defaults()};
}

} // namespace

LoadedDeepSeekV4_1Flash::LoadedDeepSeekV4_1Flash(
    std::unique_ptr<DeepSeekV4_1Flash::LoadedModel> stable_model)
    : model(std::move(stable_model)), frontend(DeepSeekV4_1Flash::make_frontend(*model)) {}

LoadedDeepSeekV4_1Flash::~LoadedDeepSeekV4_1Flash() = default;

DeepSeekV4_1FlashInstance::DeepSeekV4_1FlashInstance(
    std::unique_ptr<DeepSeekV4_1Flash::LoadedModel> stable_model, const EngineOptions& options,
    DeviceContext& device)
    : loaded(std::make_unique<LoadedDeepSeekV4_1Flash>(std::move(stable_model))),
      request_memory(device, 0), capacity(options.max_context),
      program(timed_startup_phase("deepseek-program", [&] {
          return DeepSeekV4_1Flash::create_program(*loaded->model, options, device);
      })) {}

DeepSeekV4_1FlashInstance::~DeepSeekV4_1FlashInstance() = default;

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

LoadedQwen3_6_27B::LoadedQwen3_6_27B(std::unique_ptr<Qwen3_6_27B::LoadedModel> stable_model)
    : model(std::move(stable_model)), frontend(Qwen3_6_27B::make_frontend(*model)) {}

LoadedQwen3_6_27B::~LoadedQwen3_6_27B() = default;

Qwen3_6_27BInstance::Qwen3_6_27BInstance(std::unique_ptr<LoadedQwen3_6_27B> stable_loaded,
                                         runtime::KvCapacityResolution resolution,
                                         Qwen3_6_27B::SequencePlan sequence_plan,
                                         DeviceContext& device,
                                         std::unique_ptr<HostPinnedArena> kv_ram_arena)
    : loaded(std::move(stable_loaded)), kv_capacity_resolution(resolution),
      request_memory(device, sequence_plan.request_transient_capacity_bytes()),
      capacity(sequence_plan.capacity()),
      program(Qwen3_6_27B::create_program(*loaded->model, std::move(sequence_plan), device,
                                          std::move(kv_ram_arena))) {}

Qwen3_6_27BInstance::~Qwen3_6_27BInstance() = default;

ConstructedTarget construct_target(const EngineOptions& options, DeviceContext& device) {
    validate_options(options);
    const auto load_start = Clock::now();

    artifact::Reader reader = timed_startup_phase(
        "artifact-open", [&] { return artifact::Reader(options.artifact_path); });
    const auto& identity = reader.identity();
    if (identity.model_id == Qwen3_6_27B::model_id) {
        return construct_registered<Qwen3_6_27B, LoadedQwen3_6_27B, Qwen3_6_27BInstance>(
            options, device, reader, load_start, Qwen3_6_27B::target_key);
    }
    if (identity.model_id == Qwen3_8FlashNext::model_id) {
        return construct_flash_next(options, device, reader, load_start);
    }
    if (identity.model_id == DeepSeekV4_1Flash::model_id) {
        return construct_deepseek(options, device, reader, load_start);
    }
    throw std::runtime_error("artifact identity '" + identity.model_id + "/" + identity.weights_id +
                             "' has no registered target for this device");
}

} // namespace ninfer::targets
