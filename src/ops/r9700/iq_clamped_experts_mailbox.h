#pragma once

#include "core/expert_mailbox_protocol.h"
#include "core/hip_device.h"
#include "ninfer/ops/iq_clamped_experts_helper.h"

#include <cstdint>

namespace ninfer::ops {

// Caller-owned HIP device scratch, serialized with the Op workspace on the helper stream.
// Each plane is 16-byte aligned and has room for the packet's maximum column count. The count
// and publication word are single scalars with their natural alignment.
struct IqHelperDecodeStaging {
    std::int8_t* codes;
    std::int32_t* ids;
    float* weights;
    std::uint32_t* count;
    std::uint64_t* publication;
};

// Check the compiled mixed importer's static LDS plus the largest served dynamic scale tile
// against the current gfx1201 device limit. Used during startup, before reserving the banks.
void validate_iq_mixed_import(ExpertImportRoute route, std::uint32_t max_tokens);

// Acquire one mapped IQ decode/verification packet (tokens < kExpertMailboxDmaTokens), group its
// routes, then run the ordinary gate/up and down kernels. The partial and response word are
// written through this slot's HIP aliases. The view, bank, staging and workspace must remain
// live until the stream or captured graph settles. Shape/operand errors and launch failures
// throw; a transport fault publishes Failed with no licensed partial, as in the ordinary import.
void iq_clamped_experts_mailbox(const ExpertMailboxView& view, std::uint32_t layer,
                                std::uint32_t tokens, const IqHelperDecodeStaging& staging,
                                IqHelperExpertBank bank, IqClampedExpertsHelperWorkspace& workspace,
                                const HipStream& stream);

} // namespace ninfer::ops
