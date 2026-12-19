// The qwen3.8-flash-next registry entry. It destroys and builds the leaf's LoadedModel and family
// Program, so it compiles as that leaf (targets/qwen4/impl/leaf.h); the registry names it through
// the macro-free declaration in targets/registry.h.

#include "targets/qwen3_8_flash_next/impl/load/binder.h"
#include "targets/registry_paged_program.h"

namespace ninfer::targets {

template struct LoadedPagedProgramTarget<Qwen3_8FlashNext>;
template struct PagedProgramInstance<Qwen3_8FlashNext>;

ConstructedTarget construct_qwen3_8_flash_next(const EngineOptions& options, DeviceContext& device,
                                               const artifact::Reader& reader,
                                               std::chrono::steady_clock::time_point load_start) {
    return construct_paged_program_target<Qwen3_8FlashNext>(options, device, reader, load_start,
                                                            "flash-next-program");
}

} // namespace ninfer::targets
