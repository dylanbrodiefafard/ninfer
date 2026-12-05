#pragma once

#include "artifact/binder.h"
#include "core/tensor.h"

#include <cstdint>
#include <initializer_list>
#include <span>
#include <string_view>

namespace ninfer::artifact {

class MaterializedArtifact;

[[nodiscard]] ObjectHandle bind_tensor(Binder& binder, std::string_view name, NumericFormat format,
                                       std::initializer_list<std::uint64_t> shape,
                                       TensorPlacement placement);

[[nodiscard]] ObjectHandle bind_device_tensor(Binder& binder, std::string_view name,
                                              NumericFormat format,
                                              std::initializer_list<std::uint64_t> shape);

[[nodiscard]] ObjectHandle bind_raw_resource(Binder& binder, std::string_view name);

[[nodiscard]] Tensor materialized_tensor(const MaterializedArtifact& materialized,
                                         ObjectHandle handle, NumericFormat format,
                                         std::initializer_list<std::int32_t> internal_shape);

[[nodiscard]] Weight materialized_weight(const MaterializedArtifact& materialized,
                                         ObjectHandle handle, NumericFormat format,
                                         std::int32_t rows, std::int32_t columns);

// The FP32 word at `offset` of `bytes` as a divisor: throws ArtifactError naming `label` when the
// word lies outside the payload or its value is not finite and positive.
[[nodiscard]] float positive_divisor(std::span<const std::byte> bytes, std::uint64_t offset,
                                     std::string_view label);

// The weight divisor stored in a bound NVFP4 [rows,columns] parent's payload, checked as
// positive_divisor does.
[[nodiscard]] float nvfp4_weight_divisor(const Binder& binder, ObjectHandle handle,
                                         std::int32_t rows, std::int32_t columns,
                                         std::string_view label);

// The Weight view of a materialized NVFP4 [rows,columns] parent (BlockScaleK16M128x4, FP8 E4M3
// group-16 scales) with its validated divisors; input_divisor is 0 for a projection that runs
// A16 routes only, which never quantize the activation. The view lives as long as `materialized`.
[[nodiscard]] Weight materialized_nvfp4_weight(const MaterializedArtifact& materialized,
                                               ObjectHandle handle, std::int32_t rows,
                                               std::int32_t columns, float weight_divisor,
                                               float input_divisor);

} // namespace ninfer::artifact
