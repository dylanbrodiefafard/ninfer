#include "targets/mistral5/impl/runtime/draft_head.h"

#include "targets/mistral5/impl/runtime/expert_residency.h"
#include "core/device.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

constexpr std::size_t kSlotAlignment = 256;
static_assert(ExpertResidency::kRecordBytes % kSlotAlignment == 0);

std::size_t region_bytes(const Weight& host) {
    if (host.payload == nullptr || host.payload_bytes == 0) {
        throw std::invalid_argument("mistral5 draft head: the weight has no payload");
    }
    constexpr std::size_t record = ExpertResidency::kRecordBytes;
    return (static_cast<std::size_t>(host.payload_bytes) + record - 1) / record * record;
}

} // namespace

DraftHead::DraftHead(const Weight& host)
    : host_(host.payload), region_(region_bytes(host)), weight_(host) {
    auto* const device = static_cast<std::byte*>(region_.p);
    if (reinterpret_cast<std::uintptr_t>(device) % kSlotAlignment != 0) {
        throw std::logic_error("mistral5 draft head: the region is not 256-byte aligned");
    }
    // Every plane pointer keeps its offset into the payload.
    const auto moved = [&](const void* plane) -> const void* {
        if (plane == nullptr) { return nullptr; }
        return device +
               (static_cast<const std::byte*>(plane) - static_cast<const std::byte*>(host_));
    };
    weight_.payload = moved(host.payload);
    weight_.qdata   = moved(host.qdata);
    weight_.qhigh   = moved(host.qhigh);
    weight_.scales  = moved(host.scales);
    slots_.reserve(region_.bytes / ExpertResidency::kRecordBytes);
    for (std::size_t at = 0; at < region_.bytes; at += ExpertResidency::kRecordBytes) {
        slots_.push_back(device + at);
    }
}

void DraftHead::upload(cudaStream_t stream) const {
    CUDA_CHECK(cudaMemcpyAsync(region_.p, host_, static_cast<std::size_t>(weight_.payload_bytes),
                               cudaMemcpyHostToDevice, stream));
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
