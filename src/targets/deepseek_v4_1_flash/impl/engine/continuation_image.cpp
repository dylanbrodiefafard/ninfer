#include "targets/deepseek_v4_1_flash/impl/engine/continuation_image.h"

#include "runtime/kv_tiers/kv_disk_format.h"

#include <stdexcept>
#include <utility>

namespace ninfer::targets::deepseek_v4_1_flash {

std::size_t continuation_image_bytes(const Program& program) noexcept {
    return kContinuationHeaderBytes + program.lane_image_bytes();
}

void save_continuation_image(const Program& program, Lane lane, SlotImage image,
                             const runtime::AdaptiveDraftState& draft, std::span<std::byte> out,
                             cudaStream_t stream) {
    if (out.size() != continuation_image_bytes(program)) {
        throw std::invalid_argument("DeepSeek continuation image has the wrong size");
    }
    const Program::ImageControl control =
        program.save_lane_image(lane, image, out.data() + kContinuationHeaderBytes, stream);
    encode_continuation_header(out.first<kContinuationHeaderBytes>(), control.position,
                               control.history, draft);
}

runtime::AdaptiveDraftState load_continuation_image(Program& program, Lane lane,
                                                    std::span<const std::byte> in,
                                                    std::int64_t expected_position) {
    if (in.size() != continuation_image_bytes(program)) {
        throw std::invalid_argument("DeepSeek continuation image has the wrong size");
    }
    ContinuationHeader header =
        decode_continuation_header(in.first<kContinuationHeaderBytes>(), expected_position);
    program.load_lane_image(lane, in.data() + kContinuationHeaderBytes,
                            {.position = header.position, .history = std::move(header.history)});
    return header.draft;
}

std::vector<std::uint8_t> continuation_state_descriptor(const Program& program) {
    return runtime::kv_tiers::TargetStateDescriptor{}
        .str("deepseek-v4.1-flash continuation")
        .u32(kContinuationLayoutVersion)
        .u64(program.lane_image_bytes())
        .u8(program.dspark() ? 1 : 0)
        // Replay truncates decoder context; its held state is not a full-forward prefix.
        .u8(static_cast<std::uint8_t>(program.options().prefill_mode))
        .str(program.engram_identity())
        .take();
}

} // namespace ninfer::targets::deepseek_v4_1_flash
