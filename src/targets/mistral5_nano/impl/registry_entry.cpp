// The mistral5-nano registry entry. It destroys and builds the leaf's LoadedModel and family
// Program, so it compiles as that leaf (targets/mistral5/impl/leaf.h); the registry names it
// through the macro-free declaration in targets/registry.h.

#include "targets/mistral5_nano/impl/load/binder.h"
#include "targets/registry_paged_program.h"

namespace ninfer::targets {

template struct LoadedPagedProgramTarget<Mistral5Nano>;
template struct PagedProgramInstance<Mistral5Nano>;

ConstructedTarget construct_mistral5_nano(const EngineOptions& options, DeviceContext& device,
                                          const artifact::Reader& reader,
                                          std::chrono::steady_clock::time_point load_start) {
    return construct_paged_program_target<Mistral5Nano>(options, device, reader, load_start,
                                                        "mistral5-program");
}

} // namespace ninfer::targets
