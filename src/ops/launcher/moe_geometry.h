#pragma once

#include "ninfer/ops/moe_expert_record.h"

#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {

// Type names of the registered MoeGeometry values. CUDA kernel templates take one of these
// instead of the MoeGeometry value itself, because nvcc's generated host launch stubs cannot spell
// a class-type template argument; device functions read the value as Geometry::kValue.
struct FlashNextMoeGeometry {
    static constexpr MoeGeometry kValue = kFlashNextMoe;
};

struct Qwen4MoeGeometry {
    static constexpr MoeGeometry kValue = kQwen4Moe;
};

// Calls body.template operator()<Geometry>() with the type of the registered geometry equal to
// `geometry`; any other geometry throws std::logic_error naming `op` (the wrappers reject it
// first, so reaching the throw is a wrapper defect).
template <class Body>
void dispatch_moe_geometry(const MoeGeometry& geometry, const char* op, Body&& body) {
    if (geometry == kFlashNextMoe) {
        body.template operator()<FlashNextMoeGeometry>();
    } else if (geometry == kQwen4Moe) {
        body.template operator()<Qwen4MoeGeometry>();
    } else {
        throw std::logic_error(std::string(op) + ": unregistered geometry");
    }
}

} // namespace ninfer::ops::detail
