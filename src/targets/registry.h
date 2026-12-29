#pragma once

#include "ninfer/types.h"
#include "runtime/engine/request_memory.h"
#include <ninfer/targets/qwen3_6_27b/package.h>
#include <ninfer/targets/qwen3_8_flash_next/package.h>
#include <ninfer/targets/mistral5_nano/package.h>
#include <ninfer/targets/qwen4_35b_a3b/package.h>

#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <variant>

namespace ninfer {

struct DeviceContext;

namespace artifact {
class Reader;
} // namespace artifact
class HostPinnedArena;

namespace targets {

using Qwen3_6_27B = qwen3_6_27b::Package;

struct LoadedQwen3_6_27B {
    std::unique_ptr<Qwen3_6_27B::LoadedModel> model;
    Qwen3_6_27B::Frontend frontend;

    explicit LoadedQwen3_6_27B(std::unique_ptr<Qwen3_6_27B::LoadedModel> stable_model);
    ~LoadedQwen3_6_27B();

    LoadedQwen3_6_27B(const LoadedQwen3_6_27B&)            = delete;
    LoadedQwen3_6_27B& operator=(const LoadedQwen3_6_27B&) = delete;
};

struct Qwen3_6_27BInstance {
    using Package = Qwen3_6_27B;

    std::unique_ptr<LoadedQwen3_6_27B> loaded;
    runtime::KvCapacityResolution kv_capacity_resolution;
    runtime::RequestMemory request_memory;
    const std::uint32_t capacity;
    std::unique_ptr<Qwen3_6_27B::Program> program;

    Qwen3_6_27BInstance(std::unique_ptr<LoadedQwen3_6_27B> stable_loaded,
                        runtime::KvCapacityResolution resolution,
                        Qwen3_6_27B::SequencePlan sequence_plan, DeviceContext& device,
                        std::unique_ptr<HostPinnedArena> kv_ram_arena);
    ~Qwen3_6_27BInstance();

    Qwen3_6_27BInstance(const Qwen3_6_27BInstance&)            = delete;
    Qwen3_6_27BInstance& operator=(const Qwen3_6_27BInstance&) = delete;
};

using Qwen3_8FlashNext = qwen3_8_flash_next::Package;
using Qwen4_35BA3B     = qwen4_35b_a3b::Package;
using Mistral5Nano     = mistral5_nano::Package;

// The loaded model and parsed frontend of a target served by the shared paged-Program
// EngineProgram (qwen3.8-flash-next, qwen4-35b-a3b, mistral5-nano). Its members are defined with
// the leaf (registry_paged_program.h, instantiated by
// each leaf's impl/registry_entry.cpp, the only translation units that compile its LoadedModel).
template <class Package>
struct LoadedPagedProgramTarget {
    std::unique_ptr<typename Package::LoadedModel> model;
    typename Package::Frontend frontend;

    LoadedPagedProgramTarget(std::unique_ptr<typename Package::LoadedModel> stable_model,
                             typename Package::Frontend parsed_frontend) noexcept;
    ~LoadedPagedProgramTarget();

    LoadedPagedProgramTarget(const LoadedPagedProgramTarget&)            = delete;
    LoadedPagedProgramTarget& operator=(const LoadedPagedProgramTarget&) = delete;
};

// The executor Instance of a paged-Program target. Its Program owns no request transient, so
// request_memory is an empty frozen region; capacity is the Engine's max_context.
template <class TargetPackage>
struct PagedProgramInstance {
    using Package = TargetPackage;

    std::unique_ptr<LoadedPagedProgramTarget<Package>> loaded;
    runtime::KvCapacityResolution kv_capacity_resolution;
    runtime::RequestMemory request_memory;
    const std::uint32_t capacity;
    std::unique_ptr<typename Package::Program> program;

    // host_arenas comes from Program::start_host_arenas for the same options and device;
    // program_phase names the Program construction's startup phase.
    PagedProgramInstance(std::unique_ptr<typename Package::LoadedModel> stable_model,
                         const EngineOptions& options, DeviceContext& device,
                         std::future<typename Package::Program::HostArenas> host_arenas,
                         const char* program_phase);
    ~PagedProgramInstance();

    PagedProgramInstance(const PagedProgramInstance&)            = delete;
    PagedProgramInstance& operator=(const PagedProgramInstance&) = delete;
};

extern template struct LoadedPagedProgramTarget<Qwen3_8FlashNext>;
extern template struct PagedProgramInstance<Qwen3_8FlashNext>;
extern template struct LoadedPagedProgramTarget<Qwen4_35BA3B>;
extern template struct PagedProgramInstance<Qwen4_35BA3B>;
extern template struct LoadedPagedProgramTarget<Mistral5Nano>;
extern template struct PagedProgramInstance<Mistral5Nano>;

using Qwen3_8FlashNextInstance = PagedProgramInstance<Qwen3_8FlashNext>;
using Qwen4_35BA3BInstance     = PagedProgramInstance<Qwen4_35BA3B>;
using Mistral5NanoInstance     = PagedProgramInstance<Mistral5Nano>;

// The registered target the Engine runs; the Engine dispatches on it with std::visit.
using ActiveTarget =
    std::variant<std::unique_ptr<Qwen3_6_27BInstance>, std::unique_ptr<Qwen3_8FlashNextInstance>,
                 std::unique_ptr<Qwen4_35BA3BInstance>, std::unique_ptr<Mistral5NanoInstance>>;

struct ConstructedTarget {
    ActiveTarget active;
    LoadSummary load;
    ModelSamplingDefaults sampling_defaults;
};

// The construct_<identity> entry points below are called only by construct_target, after it has
// matched the identity's model_id and validated the options every target shares.
//
// Builds qwen3.8-flash-next from its opened artifact (the identity's model_id already matched).
// Defined with that leaf (qwen3_8_flash_next/impl/registry_entry.cpp), the only translation unit
// that compiles its LoadedModel.
[[nodiscard]] ConstructedTarget
construct_qwen3_8_flash_next(const EngineOptions& options, DeviceContext& device,
                             const artifact::Reader& reader,
                             std::chrono::steady_clock::time_point load_start);

// Builds qwen4-35b-a3b from its opened artifact (the identity's model_id already matched).
// Defined with that leaf (qwen4_35b_a3b/impl/registry_entry.cpp).
[[nodiscard]] ConstructedTarget
construct_qwen4_35b_a3b(const EngineOptions& options, DeviceContext& device,
                        const artifact::Reader& reader,
                        std::chrono::steady_clock::time_point load_start);

// Builds mistral5-nano from its opened artifact (the identity's model_id already matched).
// Defined with that leaf (mistral5_nano/impl/registry_entry.cpp).
[[nodiscard]] ConstructedTarget
construct_mistral5_nano(const EngineOptions& options, DeviceContext& device,
                        const artifact::Reader& reader,
                        std::chrono::steady_clock::time_point load_start);

// Mistral 5 Nano with an expert helper keeps more CUDA streams busy than the default 8 hardware
// queues hold, and streams that share one wait for each other. Sets CUDA_DEVICE_MAX_CONNECTIONS to
// 32 for it unless the environment has a value. CUDA reads the variable once, so this comes before
// the process's first CUDA call, while no other thread reads the environment. Opens the artifact
// for its identity.
void prepare_cuda_environment(const EngineOptions& options);

[[nodiscard]] ConstructedTarget construct_target(const EngineOptions& options,
                                                 DeviceContext& device);

} // namespace targets
} // namespace ninfer
