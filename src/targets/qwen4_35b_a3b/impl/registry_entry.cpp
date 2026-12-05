// The qwen4-35b-a3b registry entry. It destroys and builds the leaf's LoadedModel and family
// Program, so it compiles as that leaf (targets/qwen4/impl/leaf.h); the registry names it through
// the macro-free declaration in targets/registry.h.

#include "targets/qwen4_35b_a3b/impl/load/binder.h"
#include "targets/registry_qwen4_family.h"

namespace ninfer::targets {

template struct LoadedQwen4Family<Qwen4_35BA3B>;
template struct Qwen4FamilyInstance<Qwen4_35BA3B>;

ConstructedTarget construct_qwen4_35b_a3b(const EngineOptions& options, DeviceContext& device,
                                          const artifact::Reader& reader,
                                          std::chrono::steady_clock::time_point load_start) {
    return construct_qwen4_family<Qwen4_35BA3B>(options, device, reader, load_start,
                                                "qwen4-program");
}

} // namespace ninfer::targets
