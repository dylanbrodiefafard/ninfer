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

struct NanoMoeGeometry {
    static constexpr MoeGeometry kValue = kNanoMoe;
};

// The geometries one family of Ops is instantiated for.
template <class... Geometries>
struct MoeGeometryList {};

// Every registered geometry: moe_route, moe_experts, moe_experts_local_partial and
// moe_activation_quantize.
inline constexpr MoeGeometryList<FlashNextMoeGeometry, Qwen4MoeGeometry, NanoMoeGeometry>
    kMoeGeometries{};

// The expert-cache Ops and moe_route_count (which depends on E and k alone; Nano's 512 and 10 are
// Flash-Next's, so its calls take the Flash-Next instantiation).
inline constexpr MoeGeometryList<FlashNextMoeGeometry, Qwen4MoeGeometry>
    kMoeExpertCacheGeometries{};

// Calls body.template operator()<Geometry>() with the type of the geometry of `list` equal to
// `geometry`; any other geometry throws std::logic_error naming `op` (the wrappers reject it
// first, so reaching the throw is a wrapper defect).
template <class... Geometries, class Body>
void dispatch_moe_geometry(MoeGeometryList<Geometries...> /*list*/, const MoeGeometry& geometry,
                           const char* op, Body&& body) {
    const bool dispatched =
        ((geometry == Geometries::kValue && (body.template operator()<Geometries>(), true)) || ...);
    if (!dispatched) { throw std::logic_error(std::string(op) + ": unregistered geometry"); }
}

} // namespace ninfer::ops::detail
