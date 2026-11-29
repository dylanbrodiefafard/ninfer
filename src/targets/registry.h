#pragma once

#include "ninfer/types.h"
#include "runtime/engine/request_memory.h"
#include <ninfer/targets/deepseek_v4_1_flash/package.h>
#include <ninfer/targets/qwen3_6_27b/package.h>
#include <ninfer/targets/qwen3_8_flash_next/package.h>

#include <cstdint>
#include <future>
#include <memory>
#include <variant>

namespace ninfer {

struct DeviceContext;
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

struct LoadedQwen3_8FlashNext {
    std::unique_ptr<Qwen3_8FlashNext::LoadedModel> model;
    Qwen3_8FlashNext::Frontend frontend;

    LoadedQwen3_8FlashNext(std::unique_ptr<Qwen3_8FlashNext::LoadedModel> stable_model,
                           Qwen3_8FlashNext::Frontend parsed_frontend) noexcept;
    ~LoadedQwen3_8FlashNext();

    LoadedQwen3_8FlashNext(const LoadedQwen3_8FlashNext&)            = delete;
    LoadedQwen3_8FlashNext& operator=(const LoadedQwen3_8FlashNext&) = delete;
};

// The executor Instance of qwen3.8-flash-next. Its Program owns no request transient, so
// request_memory is an empty frozen region; capacity is the Engine's max_context.
struct Qwen3_8FlashNextInstance {
    using Package = Qwen3_8FlashNext;

    std::unique_ptr<LoadedQwen3_8FlashNext> loaded;
    runtime::KvCapacityResolution kv_capacity_resolution;
    runtime::RequestMemory request_memory;
    const std::uint32_t capacity;
    std::unique_ptr<Qwen3_8FlashNext::Program> program;

    // host_arenas comes from Program::start_host_arenas for the same options and device.
    Qwen3_8FlashNextInstance(std::unique_ptr<Qwen3_8FlashNext::LoadedModel> stable_model,
                             const EngineOptions& options, DeviceContext& device,
                             std::future<Qwen3_8FlashNext::Program::HostArenas> host_arenas);
    ~Qwen3_8FlashNextInstance();

    Qwen3_8FlashNextInstance(const Qwen3_8FlashNextInstance&)            = delete;
    Qwen3_8FlashNextInstance& operator=(const Qwen3_8FlashNextInstance&) = delete;
};

using DeepSeekV4_1Flash = deepseek_v4_1_flash::Package;

struct LoadedDeepSeekV4_1Flash {
    std::unique_ptr<DeepSeekV4_1Flash::LoadedModel> model;
    DeepSeekV4_1Flash::Frontend frontend;

    explicit LoadedDeepSeekV4_1Flash(std::unique_ptr<DeepSeekV4_1Flash::LoadedModel> stable_model);
    ~LoadedDeepSeekV4_1Flash();

    LoadedDeepSeekV4_1Flash(const LoadedDeepSeekV4_1Flash&)            = delete;
    LoadedDeepSeekV4_1Flash& operator=(const LoadedDeepSeekV4_1Flash&) = delete;
};

// The executor Instance of deepseek-v4.1-flash/gsq-rco-coder. Its Program owns no request
// transient, so request_memory is an empty frozen region; capacity is the Engine's max_context.
struct DeepSeekV4_1FlashInstance {
    using Package = DeepSeekV4_1Flash;

    std::unique_ptr<LoadedDeepSeekV4_1Flash> loaded;
    runtime::KvCapacityResolution kv_capacity_resolution;
    runtime::RequestMemory request_memory;
    const std::uint32_t capacity;
    std::unique_ptr<DeepSeekV4_1Flash::Program> program;

    DeepSeekV4_1FlashInstance(std::unique_ptr<DeepSeekV4_1Flash::LoadedModel> stable_model,
                              const EngineOptions& options, DeviceContext& device);
    ~DeepSeekV4_1FlashInstance();

    DeepSeekV4_1FlashInstance(const DeepSeekV4_1FlashInstance&)            = delete;
    DeepSeekV4_1FlashInstance& operator=(const DeepSeekV4_1FlashInstance&) = delete;
};

// The registered target the Engine runs; the Engine dispatches on it with std::visit.
using ActiveTarget =
    std::variant<std::unique_ptr<Qwen3_6_27BInstance>, std::unique_ptr<Qwen3_8FlashNextInstance>,
                 std::unique_ptr<DeepSeekV4_1FlashInstance>>;

struct ConstructedTarget {
    ActiveTarget active;
    LoadSummary load;
    ModelSamplingDefaults sampling_defaults;
};

[[nodiscard]] ConstructedTarget construct_target(const EngineOptions& options,
                                                 DeviceContext& device);

} // namespace targets
} // namespace ninfer
