#include "ops/attn_input_proj/fp8/fp8_attn_input_plan.h"
#include "ops/attn_input_proj/fp8/fp8_attn_input_output.cuh"

#include "ops/linear/fp8/fp8_a16_small_t_mma.cuh"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_output.cuh"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace ninfer::ops::detail {
namespace {

using Launch = void (*)(const Tensor&, const Weight&, Tensor&, Tensor&, Tensor&, Tensor&,
                        cudaStream_t);

// One CTA per 16 parent rows (896 at N=14336, 576 at N=9216). Sixteen K64 warps serve the
// 8-column tile, eight the 16- and 24-column tiles and four the wider ones; each warp group (1024,
// 512 or 256 columns) divides K=5120 and K=2048. The [9216,2048] parent takes the [14336,5120]
// tiers without its own measurement.
template <class Parent, int Capacity>
void launch_tile(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate, Tensor& k,
                 Tensor& v, cudaStream_t stream) {
    using Geometry      = typename Parent::Geometry;
    using Output        = typename Parent::Output;
    constexpr int tile  = Capacity;
    constexpr int warps = Capacity <= 8 ? 16 : Capacity <= 24 ? 8 : 4;
    using Schedule      = Fp8A16SmallTMmaSchedule<warps, tile, warps == 16 ? 1 : 2>;
    static_assert((Geometry::kInputRows % Schedule::kGroupK) == 0);
    launch_fp8_a16_small_t_mma<Geometry, Capacity, Schedule, Output, true>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        Fp8RowScales{static_cast<const __nv_bfloat16*>(weight.scales)}, Output::from(q, gate, k, v),
        x.ne[1], stream);
}

template <class Parent, std::size_t... Offsets>
constexpr auto make_launchers(std::index_sequence<Offsets...>) {
    return std::array<Launch, sizeof...(Offsets)>{
        &launch_tile<Parent, 8 * (1 + static_cast<int>(Offsets))>...};
}

template <class Parent>
constexpr auto kLaunchers =
    make_launchers<Parent>(std::make_index_sequence<(kFp8AttnInputLastSmallMmaT + 7) / 8>{});

} // namespace

void fp8_attn_input_a16_small_mma_launch(const Tensor& x, const Weight& weight, Tensor& q,
                                         Tensor& gate, Tensor& k, Tensor& v, cudaStream_t stream) {
    visit_fp8_attn_input_parent(weight.k, [&]<class Parent>() {
        kLaunchers<Parent>.at((x.ne[1] - 1) / 8)(x, weight, q, gate, k, v, stream);
    });
}
} // namespace ninfer::ops::detail
