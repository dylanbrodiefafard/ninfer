#pragma once

// ninfer::ops::detail - launch of a kernel whose CTAs form thread block clusters along grid x.

#include "core/device.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <utility>

namespace ninfer::ops::detail {

// Launches `kernel` with clusters of `cluster` consecutive CTAs along x (no cluster attribute
// when cluster is 1). grid.x must be a multiple of cluster. Launch errors throw.
template <class Kernel, class... Args>
void launch_cluster(Kernel kernel, dim3 grid, dim3 block, std::size_t smem, int cluster,
                    cudaStream_t stream, Args&&... args) {
    cudaLaunchAttribute attribute{};
    attribute.id               = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim.x = static_cast<unsigned>(cluster);
    attribute.val.clusterDim.y = 1;
    attribute.val.clusterDim.z = 1;
    cudaLaunchConfig_t config{};
    config.gridDim          = grid;
    config.blockDim         = block;
    config.dynamicSmemBytes = smem;
    config.stream           = stream;
    config.attrs            = &attribute;
    config.numAttrs         = cluster > 1 ? 1 : 0;
    CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, std::forward<Args>(args)...));
}

} // namespace ninfer::ops::detail
