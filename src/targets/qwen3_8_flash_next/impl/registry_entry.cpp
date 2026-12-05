// The qwen3.8-flash-next registry entry. It destroys and builds the leaf's LoadedModel and family
// Program, so it compiles as that leaf (targets/qwen4/impl/leaf.h); the registry names it through
// the macro-free declaration in targets/registry.h.

#include "targets/qwen3_8_flash_next/impl/load/binder.h"
#include "targets/registry_qwen4_family.h"

namespace ninfer::targets {

template struct LoadedQwen4Family<Qwen3_8FlashNext>;
template struct Qwen4FamilyInstance<Qwen3_8FlashNext>;

ConstructedTarget construct_qwen3_8_flash_next(const EngineOptions& options, DeviceContext& device,
                                               const artifact::Reader& reader,
                                               std::chrono::steady_clock::time_point load_start) {
    return construct_qwen4_family<Qwen3_8FlashNext>(options, device, reader, load_start,
                                                    "flash-next-program");
}

} // namespace ninfer::targets
