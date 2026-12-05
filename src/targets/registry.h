#pragma once

#include "ninfer/types.h"
#include "runtime/engine/request_memory.h"
#include <ninfer/targets/qwen3_6_27b/package.h>
#include <ninfer/targets/qwen3_8_flash_next/package.h>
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

// The loaded model and parsed frontend of a Qwen4-family target (qwen3.8-flash-next,
// qwen4-35b-a3b). Its members are defined with the leaf (registry_qwen4_family.h, instantiated by
// each leaf's impl/registry_entry.cpp, the only translation units that compile its LoadedModel).
template <class Package>
struct LoadedQwen4Family {
    std::unique_ptr<typename Package::LoadedModel> model;
    typename Package::Frontend frontend;

    LoadedQwen4Family(std::unique_ptr<typename Package::LoadedModel> stable_model,
                      typename Package::Frontend parsed_frontend) noexcept;
    ~LoadedQwen4Family();

    LoadedQwen4Family(const LoadedQwen4Family&)            = delete;
    LoadedQwen4Family& operator=(const LoadedQwen4Family&) = delete;
};

// The executor Instance of a Qwen4-family target. Its Program owns no request transient, so
// request_memory is an empty frozen region; capacity is the Engine's max_context.
template <class TargetPackage>
struct Qwen4FamilyInstance {
    using Package = TargetPackage;

    std::unique_ptr<LoadedQwen4Family<Package>> loaded;
    runtime::KvCapacityResolution kv_capacity_resolution;
    runtime::RequestMemory request_memory;
    const std::uint32_t capacity;
    std::unique_ptr<typename Package::Program> program;

    // host_arenas comes from Program::start_host_arenas for the same options and device;
    // program_phase names the Program construction's startup phase.
    Qwen4FamilyInstance(std::unique_ptr<typename Package::LoadedModel> stable_model,
                        const EngineOptions& options, DeviceContext& device,
                        std::future<typename Package::Program::HostArenas> host_arenas,
                        const char* program_phase);
    ~Qwen4FamilyInstance();

    Qwen4FamilyInstance(const Qwen4FamilyInstance&)            = delete;
    Qwen4FamilyInstance& operator=(const Qwen4FamilyInstance&) = delete;
};

extern template struct LoadedQwen4Family<Qwen3_8FlashNext>;
extern template struct Qwen4FamilyInstance<Qwen3_8FlashNext>;
extern template struct LoadedQwen4Family<Qwen4_35BA3B>;
extern template struct Qwen4FamilyInstance<Qwen4_35BA3B>;

using Qwen3_8FlashNextInstance = Qwen4FamilyInstance<Qwen3_8FlashNext>;
using Qwen4_35BA3BInstance     = Qwen4FamilyInstance<Qwen4_35BA3B>;

// The registered target the Engine runs; the Engine dispatches on it with std::visit.
using ActiveTarget =
    std::variant<std::unique_ptr<Qwen3_6_27BInstance>, std::unique_ptr<Qwen3_8FlashNextInstance>,
                 std::unique_ptr<Qwen4_35BA3BInstance>>;

struct ConstructedTarget {
    ActiveTarget active;
    LoadSummary load;
    ModelSamplingDefaults sampling_defaults;
};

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

[[nodiscard]] ConstructedTarget construct_target(const EngineOptions& options,
                                                 DeviceContext& device);

} // namespace targets
} // namespace ninfer
