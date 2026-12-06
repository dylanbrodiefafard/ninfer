#pragma once

// The continuation image of one DeepSeek-V4.1-Flash lane: the opaque bytes the host KV tiers store
// for one frontier of a retained lane (its live state, or its turn checkpoint) beside the lane's
// tokens and pages. This file owns the image's whole layout:
//
//   [0, 256)   header: u32 magic, u32 layout version, i64 position, u32 Engram history length,
//              i32 history[3] (oldest first), then the request-local DSpark p-less calibration
//              that continues with the lane (f32 draft temperature, f64 sums[G], u64 counts[G]),
//              zero-padded
//   [256, ..)  the Program's lane image (Program::save_lane_image: slot, then DSpark rings)
//
// Integers and floats are stored in host byte order; the disk fingerprint's target-state
// descriptor (continuation_state_descriptor) names the layout version and the lane image size, so
// an image is only ever read by a build with the same layout.

#include "targets/deepseek_v4_1_flash/impl/runtime/program.h"

#include "runtime/speculation/p_less_calibration.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

inline constexpr std::uint32_t kContinuationLayoutVersion = 1;
inline constexpr std::size_t kContinuationHeaderBytes     = 256;

// Bytes of one continuation image of `program`'s lanes.
[[nodiscard]] std::size_t continuation_image_bytes(const Program& program) noexcept;

// Writes image `image` of open Program lane `lane`, with `calibration`, into `out`
// (continuation_image_bytes): the header now, the lane image by a copy enqueued on `stream` (see
// Program::save_lane_image for the caller's ordering and lifetime duties). Returns the image's
// position. std::invalid_argument for a wrong-sized `out` and as save_lane_image.
std::int64_t
save_continuation_image(const Program& program, Lane lane, SlotImage image,
                        const runtime::speculation::PLessRequestCalibration& calibration,
                        std::span<std::byte> out, cudaStream_t stream);

// Loads `in` (a save_continuation_image image whose copies have landed) into image `image` of open
// Program lane `lane` (Program::load_lane_image) and returns its calibration. std::invalid_argument
// for a wrong size, magic, layout version or history length; load_lane_image's checks apply.
runtime::speculation::PLessRequestCalibration
load_continuation_image(Program& program, Lane lane, SlotImage image,
                        std::span<const std::byte> in);

// The disk fingerprint's target-state descriptor of `program`'s continuations: the layout version,
// the lane image size, whether DSpark rings are part of it, and `engram_identity`, the identity of
// the Engram tier file whose rows the stored state was computed from.
[[nodiscard]] std::vector<std::uint8_t>
continuation_state_descriptor(const Program& program, const std::string& engram_identity);

} // namespace ninfer::targets::deepseek_v4_1_flash
