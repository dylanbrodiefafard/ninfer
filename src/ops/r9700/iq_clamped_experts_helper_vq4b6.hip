// VQ4B6 projection kernels of iq_clamped_experts_helper on the R9700, homogeneous and mixed, in
// their own translation unit (see iq_clamped_experts_helper_kernels.cuh).

#include "ops/r9700/iq_clamped_experts_helper_kernels.cuh"

namespace ninfer::ops {

const void* iq_vq4b6_kernel(bool down, bool mixed, int item_cap) {
    constexpr auto kCodec = IqExpertCodec::Vq4b6;
    if (mixed) {
        return down ? projection_for_cap<kCodec, true, true>(item_cap)
                    : projection_for_cap<kCodec, false, true>(item_cap);
    }
    return down ? projection_for_cap<kCodec, true, false>(item_cap)
                : projection_for_cap<kCodec, false, false>(item_cap);
}

} // namespace ninfer::ops
