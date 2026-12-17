#pragma once

#include "targets/deepseek_v4_1_flash/impl/engine/continuation_header.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/program.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

// Bytes of an opaque host-tier image: the continuation header, then the Program's slot and
// optional DSpark rings. The disk fingerprint versions this layout.
[[nodiscard]] std::size_t continuation_image_bytes(const Program& program) noexcept;

// Writes header metadata including `draft` and enqueues the lane image into `out` on `stream`.
// The caller
// supplies continuation_image_bytes(program) bytes and follows Program::save_lane_image's
// ordering and lifetime contract. A wrong size throws std::invalid_argument.
void save_continuation_image(const Program& program, Lane lane, SlotImage image,
                             const runtime::AdaptiveDraftState& draft, std::span<std::byte> out,
                             cudaStream_t stream);

// Loads a completed `in` image as open `lane`'s live state and returns its DSpark hazard
// evidence. Throws std::invalid_argument for another layout or position, or as load_lane_image.
[[nodiscard]] runtime::AdaptiveDraftState load_continuation_image(Program& program, Lane lane,
                                                                  std::span<const std::byte> in,
                                                                  std::int64_t expected_position);

// The disk fingerprint's target-state descriptor: layout version, lane image size, DSpark
// presence, prefill mode and the Engram tier content identity used to compute this state.
[[nodiscard]] std::vector<std::uint8_t> continuation_state_descriptor(const Program& program);

} // namespace ninfer::targets::deepseek_v4_1_flash
