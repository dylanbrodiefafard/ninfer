#pragma once

// ninfer::ops::detail - thread block cluster primitives (PTX ISA 7.8, sm_90+): rank, barrier,
// distributed shared-memory reduction and read.

#include <cstdint>

namespace ninfer::ops::detail {

__device__ __forceinline__ int cluster_cta_rank() {
    std::uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    return static_cast<int>(rank);
}

// Cluster-wide barrier: release orders this thread's shared-memory writes before every other
// CTA's acquire, so distributed shared-memory reads after it observe them.
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n"
                 "barrier.cluster.wait.acquire.aligned;\n" ::
                     : "memory");
}

// Adds `value` to the int at `local` (an address in this CTA's shared memory) in the shared memory
// of cluster CTA `rank`. The add is a fire-and-forget reduction; cluster_sync's release/acquire
// makes it visible to the target CTA.
__device__ __forceinline__ void cluster_shared_add(int* local, int rank, int value) {
    const auto address = static_cast<std::uint32_t>(__cvta_generic_to_shared(local));
    std::uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(remote) : "r"(address), "r"(rank));
    asm volatile("red.relaxed.cluster.shared::cluster.add.s32 [%0], %1;\n" ::"r"(remote), "r"(value)
                 : "memory");
}

// The address of `local` (in this CTA's shared memory) in the shared memory of cluster CTA
// `rank`, as a generic pointer. The target CTA's writes are visible after a cluster_sync that
// follows them, and the target must not exit before the reads complete.
template <class T>
__device__ __forceinline__ const T* cluster_map(const T* local, int rank) {
    std::uint64_t remote;
    asm volatile("mapa.u64 %0, %1, %2;\n"
                 : "=l"(remote)
                 : "l"(reinterpret_cast<std::uint64_t>(local)), "r"(rank));
    // mapa yields the remote generic address as an integer register.
    return reinterpret_cast<const T*>(remote); // NOLINT(performance-no-int-to-ptr)
}

} // namespace ninfer::ops::detail
