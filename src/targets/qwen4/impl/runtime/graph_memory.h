#pragma once

#include "targets/qwen4/impl/leaf_namespace.h"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// Free primary bytes a helper Program or a resident placement (expert_placement.h) keeps when it
// sizes its fixed expert slots from the free memory after its graph set is uploaded (the graphs
// themselves are measured, not budgeted), on top of the planned device mappings of the host memory
// registered after the slots are sized (host_registration_device_bytes). Every other later primary
// allocation comes out of it: the KV disk tier's page staging, the tier streams and events, kernels
// outside the graphs that load on first launch, and allocation granularity. The expert-helper
// qualification in
// docs/maintainer/qwen3.8-flash-next-plan.md measured 1.8 to 7.8 MiB of growth after startup from
// C1 to C12 without a KV disk tier, with the registrations planned and measured separately. The
// disk tier adds about 10 MiB at most (BF16 pages: two device staging pages and the mappings of
// its pinned restore window and spill bounce), so 32 MiB holds both with a margin of about 14 MiB.
inline constexpr std::size_t kPostCaptureHeadroomBytes = std::size_t{32} << 20;

// Device bytes planned per CUDA Graph (Forward::graph_count) when a resident placement sizes its
// QSA pool automatically, before any graph exists; the graphs themselves are still measured after
// upload. Upload allocates in 2 MiB device units. Measured on the RTX 5090 (CUDA 13.1) with
// Qwen4-35B-A3B and DFlash2 at a K7 ceiling: 26 graphs at C1 took 46 MiB (1.77 MiB each), 208 at
// C8 376 MiB (1.81) and 312 at C12 572 MiB (1.83), so 2 MiB per graph leaves a 9% margin at C12.
inline constexpr std::size_t kGraphAllowanceBytes = std::size_t{2} << 20;

// The device memory a GPU mapping of host memory registered with cudaHostRegister takes, as
// HostPinnedArena registers it: base pages (MADV_NOHUGEPAGE), each mapped by one 8-byte GPU
// page-table entry, allocated in 2 MiB device units. The expert-helper qualification measured
// 2.0 MiB per registered GiB (8 bytes per 4 KiB page) plus about 2 MiB per registered region: an
// 8 GiB KV RAM tier took 18 MiB of the RTX 5090's memory, a 32 GiB tier 66 MiB, and the bound
// keeps a margin of kHostRegistrationMarginBytes per region above the entries.
inline constexpr std::size_t kHostRegistrationPageBytes   = 4096;
inline constexpr std::size_t kHostRegistrationEntryBytes  = 8;
inline constexpr std::size_t kHostRegistrationUnitBytes   = std::size_t{2} << 20;
inline constexpr std::size_t kHostRegistrationMarginBytes = std::size_t{4} << 20;

// Upper bound of the device bytes the mapping of one registered host region of host_bytes takes:
// its page-table entries rounded up to whole device units, plus the margin; zero for an empty
// region, which registers nothing. Cannot overflow: the entries are at most host_bytes / 512 + 8.
[[nodiscard]] constexpr std::size_t
host_registration_device_bytes(std::size_t host_bytes) noexcept {
    if (host_bytes == 0) { return 0; }
    const std::size_t pages       = host_bytes / kHostRegistrationPageBytes +
                                    (host_bytes % kHostRegistrationPageBytes != 0 ? 1 : 0);
    const std::size_t entry_bytes = pages * kHostRegistrationEntryBytes;
    return (entry_bytes + kHostRegistrationUnitBytes - 1) / kHostRegistrationUnitBytes *
               kHostRegistrationUnitBytes +
           kHostRegistrationMarginBytes;
}

// Startup could not fit the CUDA Graphs or fixed expert slots in the primary's memory, or a
// host-memory registration took more device memory than the plan left for its mapping.
class StartupMemoryError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The CUDA Graphs a helper or resident-placement Forward uploads at construction (each upload
// synchronized and measured): their count and the device-wide free
// bytes before the first capture and after the last upload. bytes() is the difference, which also
// includes any other process's allocations in between (zero if free memory grew).
struct GraphMemory {
    std::size_t count             = 0;
    std::size_t free_before_bytes = 0;
    std::size_t free_after_bytes  = 0;

    [[nodiscard]] std::size_t bytes() const noexcept {
        return free_before_bytes > free_after_bytes ? free_before_bytes - free_after_bytes : 0;
    }
};

// The fixed expert-slot budget from `free_bytes`, the device free bytes after the graph set is
// uploaded, which must also leave `mapping_bytes`, the planned device mappings of the host regions
// registered after this measurement (the sum of their host_registration_device_bytes):
// requested_bytes, or every byte above kPostCaptureHeadroomBytes plus mapping_bytes when it is
// empty. Throws StartupMemoryError when free_bytes is below that reserve, when the request
// exceeds free_bytes minus the reserve, or when the automatic budget would be zero.
[[nodiscard]] inline std::size_t fixed_expert_budget(std::size_t free_bytes,
                                                     std::optional<std::size_t> requested_bytes,
                                                     std::size_t mapping_bytes) {
    // Compared without forming headroom + mapping_bytes, which cannot then overflow.
    const bool reserve_fits =
        mapping_bytes <= free_bytes && free_bytes - mapping_bytes >= kPostCaptureHeadroomBytes;
    const std::size_t available =
        reserve_fits ? free_bytes - mapping_bytes - kPostCaptureHeadroomBytes : 0;
    if (!reserve_fits || (!requested_bytes && available == 0) ||
        requested_bytes.value_or(0) > available) {
        throw StartupMemoryError(
            "qwen4 Program: " + std::to_string(free_bytes) +
            " free primary bytes after CUDA Graph capture cannot fit the fixed expert slots, " +
            std::to_string(kPostCaptureHeadroomBytes) + " bytes of runtime headroom and " +
            std::to_string(mapping_bytes) + " bytes of planned host-memory mappings");
    }
    return requested_bytes.value_or(available);
}

// Checks a host region's registration against its plan: free_before_bytes and free_after_bytes
// are the device free bytes around registering host_bytes for `region`, and planned_bytes the
// device memory the plan left for its mapping. Throws StartupMemoryError when the registration took
// more, so a plan that no longer holds fails startup instead of a later CUDA allocation.
inline void check_host_registration(std::string_view region, std::size_t host_bytes,
                                    std::size_t free_before_bytes, std::size_t free_after_bytes,
                                    std::size_t planned_bytes) {
    const std::size_t taken =
        free_before_bytes > free_after_bytes ? free_before_bytes - free_after_bytes : 0;
    if (taken > planned_bytes) {
        throw StartupMemoryError("qwen4 Program: registering " + std::to_string(host_bytes) +
                                 " host bytes of " + std::string(region) + " took " +
                                 std::to_string(taken) + " device bytes, more than the " +
                                 std::to_string(planned_bytes) +
                                 " bytes the memory plan left for its mapping");
    }
}

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
