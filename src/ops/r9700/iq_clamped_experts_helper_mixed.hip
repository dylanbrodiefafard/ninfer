// Mixed-schedule projection kernels of iq_clamped_experts_helper on the R9700, in their own
// translation unit (see iq_clamped_experts_helper_kernels.cuh).

#include "ninfer/ops/iq_expert_record.h"
#include "ops/r9700/iq_clamped_experts_helper_kernels.cuh"

namespace ninfer::ops {

const void* iq_mixed_gate_up_kernel(IqExpertCodec codec, int item_cap) {
    return projection_kernel_for<false, true>(codec, item_cap);
}

const void* iq_mixed_down_kernel(IqExpertCodec codec, int item_cap) {
    return projection_kernel_for<true, true>(codec, item_cap);
}

} // namespace ninfer::ops
