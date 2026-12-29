#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <new>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

struct PlannedPagedCache {
    ninfer::PagedKVPoolLayout layout;
    std::size_t bytes = 0;
};

PlannedPagedCache
plan_paged_cache(std::uint32_t pages, std::uint32_t logical_pages, std::int32_t rows,
                 std::vector<ninfer::PagedKVPlaneSpec> planes,
                 ninfer::PagedKVPlaneOrder order = ninfer::PagedKVPlaneOrder::PageMajor) {
    ninfer::LayoutBuilder builder;
    auto layout = ninfer::plan_paged_kv_pool(builder, {.page_group_count      = pages,
                                                       .logical_page_capacity = logical_pages,
                                                       .table_rows            = rows,
                                                       .plane_order           = order,
                                                       .planes                = std::move(planes)});
    return PlannedPagedCache{std::move(layout), builder.finish(256)};
}

int fail(const char* message) {
    std::cerr << message << '\n';
    return 1;
}

bool cuda_unavailable(cudaError_t err) {
    return err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver;
}

int expect_size(std::size_t actual, std::size_t expected, const char* label) {
    if (actual == expected) { return 0; }
    std::cerr << label << " expected " << expected << ", got " << actual << '\n';
    return 1;
}

int check_shape(const ninfer::Tensor& tensor, const std::int32_t (&expected)[4],
                const char* label) {
    int failures = 0;
    for (int i = 0; i < 4; ++i) {
        if (tensor.ne[i] != expected[i]) {
            ++failures;
            std::cerr << label << ".ne[" << i << "] expected " << expected[i] << ", got "
                      << tensor.ne[i] << '\n';
        }
    }
    return failures;
}

int expect_page_ids(std::span<const std::int32_t> actual,
                    std::initializer_list<std::int32_t> expected, const char* label) {
    if (actual.size() == expected.size() &&
        std::equal(actual.begin(), actual.end(), expected.begin(), expected.end())) {
        return 0;
    }
    std::cerr << label << " page IDs differ\n";
    return 1;
}

int expect_device_page_ids(const ninfer::Tensor& row, std::initializer_list<std::int32_t> expected,
                           const char* label) {
    std::vector<std::int32_t> actual(expected.size());
    const cudaError_t err = cudaMemcpy(
        actual.data(), row.data, actual.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        std::cerr << label << " copy failed: " << cudaGetErrorString(err) << '\n';
        return 1;
    }
    return expect_page_ids(actual, expected, label);
}

int expect_zeroed_pages(ninfer::PagedKVPool& pool, ninfer::PagedKVPlaneOrder order,
                        std::span<const std::int32_t> pages, cudaStream_t stream,
                        const char* label) {
    const ninfer::Tensor& plane = pool.plane(0);
    cudaError_t err             = cudaMemsetAsync(plane.data, 0x5a, plane.bytes(), stream);
    if (err != cudaSuccess) {
        std::cerr << label << " setup failed: " << cudaGetErrorString(err) << '\n';
        return 1;
    }
    pool.zero_pages(pages, stream);
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        std::cerr << label << " synchronization failed: " << cudaGetErrorString(err) << '\n';
        return 1;
    }

    std::vector<unsigned char> actual(plane.bytes());
    err = cudaMemcpy(actual.data(), plane.data, actual.size(), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        std::cerr << label << " copy failed: " << cudaGetErrorString(err) << '\n';
        return 1;
    }
    std::vector<unsigned char> expected(actual.size(), 0x5a);
    for (const std::int32_t page : pages) {
        if (order == ninfer::PagedKVPlaneOrder::PageMajor) {
            const std::size_t begin = static_cast<std::size_t>(page * plane.nb[3]);
            std::fill(expected.begin() + static_cast<std::ptrdiff_t>(begin),
                      expected.begin() + static_cast<std::ptrdiff_t>(begin + plane.nb[3]), 0);
        } else {
            for (std::int32_t head = 0; head < plane.ne[3]; ++head) {
                const std::size_t begin =
                    static_cast<std::size_t>(head * plane.nb[3] + page * plane.nb[2]);
                std::fill(expected.begin() + static_cast<std::ptrdiff_t>(begin),
                          expected.begin() + static_cast<std::ptrdiff_t>(begin + plane.nb[2]), 0);
            }
        }
    }
    if (actual == expected) { return 0; }
    std::cerr << label << " cleared bytes outside the selected physical pages\n";
    return 1;
}

// The bytes a device-accessible range holds once `stream` has drained.
std::vector<unsigned char> bytes_at(const void* source, std::size_t bytes, cudaStream_t stream) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<unsigned char> out(bytes);
    CUDA_CHECK(cudaMemcpy(out.data(), source, bytes, cudaMemcpyDefault));
    return out;
}

// A pool with one pinned host plane between two device planes. Every transfer must treat the planes
// alike: a scattered allocation is captured into a host image, restored into another allocation,
// copied to a third, captured page by page, and gathered row by row into device memory.
int host_plane_case(cudaStream_t stream) {
    constexpr std::uint32_t kPages = 9;
    int failures                   = 0;
    const auto expect              = [&](bool condition, const char* what) {
        if (condition) { return; }
        ++failures;
        std::cerr << "host plane: " << what << '\n';
    };
    const auto plan =
        plan_paged_cache(kPages, kPages, 3,
                         {{ninfer::DType::U8, 4, 1},
                          {ninfer::DType::U8, 512, 1, 256, ninfer::PagedKVPlacement::PinnedHost},
                          {ninfer::DType::U8, 128, 1}});
    failures += expect_size(plan.layout.host_bytes, std::size_t{512} * 64 * kPages, "host bytes");
    failures += expect_size(plan.layout.payload_bytes(), std::size_t{644} * 64 * kPages,
                            "mixed payload bytes");
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    expect(pool.plane_placement(1) == ninfer::PagedKVPlacement::PinnedHost &&
               pool.plane_placement(2) == ninfer::PagedKVPlacement::Device,
           "placements differ from the specs");

    // Each plane's bytes name their plane and position, so any misplaced copy shows.
    for (std::size_t p = 0; p < pool.plane_count(); ++p) {
        std::vector<unsigned char> pattern(pool.plane(p).bytes());
        for (std::size_t i = 0; i < pattern.size(); ++i) {
            pattern[i] = static_cast<unsigned char>((i * 31 + (i >> 8) * 7 + p * 101) & 0xFFU);
        }
        CUDA_CHECK(
            cudaMemcpy(pool.plane(p).data, pattern.data(), pattern.size(), cudaMemcpyDefault));
    }
    // `source` maps pages 0, 2 and 3: a run and a hole.
    auto first  = pool.reserve(1);
    auto hole   = pool.reserve(1);
    auto source = pool.reserve(3);
    first.materialize_pages(1);
    hole.materialize_pages(1);
    first.release();
    source.materialize_pages(3);
    failures += expect_page_ids(source.page_ids(), {0, 2, 3}, "scattered source");

    // The image's expected bytes: plane after plane, the pages in logical order.
    const auto image_of = [&](const ninfer::PagedKVAllocation& allocation) {
        std::vector<unsigned char> image;
        for (std::size_t p = 0; p < pool.plane_count(); ++p) {
            const auto page_bytes = static_cast<std::size_t>(pool.plane(p).nb[3]);
            for (const std::int32_t page : allocation.page_ids()) {
                const auto* base = static_cast<const unsigned char*>(pool.plane(p).data);
                const auto part  = bytes_at(base + static_cast<std::size_t>(page) * page_bytes,
                                            page_bytes, stream);
                image.insert(image.end(), part.begin(), part.end());
            }
        }
        return image;
    };
    const auto expected = image_of(source);
    ninfer::PinnedHostBuffer image(ninfer::paged_kv_host_image_bytes(pool, 3));
    failures += expect_size(image.size(), expected.size(), "mixed image bytes");
    ninfer::pack_paged_kv_allocation_to_host(source, pool, image.data(), stream);
    expect(bytes_at(image.data(), image.size(), stream) == expected, "the captured image differs");

    auto restored = pool.reserve(3);
    auto copied   = pool.reserve(2);
    restored.materialize_pages(3);
    copied.materialize_pages(2);
    ninfer::unpack_paged_kv_allocation_from_host(restored, pool, image.data(), 3, 3, stream);
    // Enqueued behind the restore, whose host copies it must observe.
    ninfer::copy_paged_kv_allocation(restored, copied, pool, 2, stream);
    expect(image_of(restored) == expected, "the restored pages differ");
    const auto prefix  = image_of(copied);
    std::size_t offset = 0;
    for (std::size_t p = 0; p < pool.plane_count(); ++p) {
        const auto page_bytes = static_cast<std::size_t>(pool.plane(p).nb[3]);
        expect(std::equal(prefix.begin() + static_cast<std::ptrdiff_t>(2 * offset),
                          prefix.begin() + static_cast<std::ptrdiff_t>(2 * (offset + page_bytes)),
                          expected.begin() + static_cast<std::ptrdiff_t>(3 * offset)),
               "the copied prefix differs");
        offset += page_bytes;
    }

    ninfer::PinnedHostBuffer page(ninfer::paged_kv_logical_page_bytes(pool));
    std::vector<unsigned char> page_expected(page.size());
    ninfer::gather_logical_page_from_host_image(image.data(), pool, 3, 1, page_expected.data());
    ninfer::pack_paged_kv_logical_page_to_host(source, pool, 1, page.data(), stream);
    expect(bytes_at(page.data(), page.size(), stream) == page_expected,
           "a captured logical page differs");

    // Rows [40, 170) start and end inside pages and cross both the hole and the run.
    constexpr std::uint32_t kFirst = 40;
    constexpr std::uint32_t kRows  = 130;
    std::size_t plane_offset       = 0;
    for (std::size_t p = 0; p < pool.plane_count(); ++p) {
        const auto row_bytes = static_cast<std::size_t>(pool.plane(p).nb[1]);
        ninfer::DeviceBuffer rows(row_bytes * kRows);
        ninfer::copy_paged_kv_rows_to_device(source, pool, p, kFirst, kRows, rows.p, stream);
        const auto actual = bytes_at(rows.p, rows.bytes, stream);
        expect(std::equal(actual.begin(), actual.end(),
                          expected.begin() +
                              static_cast<std::ptrdiff_t>(plane_offset + kFirst * row_bytes)),
               "gathered rows differ");
        plane_offset += static_cast<std::size_t>(pool.plane(p).nb[3]) * 3;
    }
    const auto rejects_unmapped_rows = [&] {
        ninfer::DeviceBuffer rows(8);
        try {
            ninfer::copy_paged_kv_rows_to_device(source, pool, 0, 191, 2, rows.p, stream);
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    expect(rejects_unmapped_rows(), "a row copy past the mapped pages was accepted");
    return failures;
}

} // namespace

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || (count_err == cudaSuccess && count == 0)) {
        std::cerr << "FAIL: no usable CUDA device\n";
        return 1;
    }
    if (count_err != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(count_err) << '\n';
        return 1;
    }

    int failures = 0;
    ninfer::DeviceContext ctx(0);

    auto paged_plan = plan_paged_cache(10, 10, 2,
                                       {{ninfer::DType::I8, 64, 2},
                                        {ninfer::DType::I8, 64, 2},
                                        {ninfer::DType::FP16, 1, 2},
                                        {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena paged_arena(paged_plan.bytes);
    ninfer::PagedKVPool paged_pool({paged_arena.base(), paged_arena.capacity()}, paged_plan.layout);
    failures += expect_size(paged_pool.plane_count(), 4, "paged plane count");
    failures += check_shape(paged_pool.plane(0), {64, 64, 2, 10}, "paged code plane");
    failures += check_shape(paged_pool.plane(2), {1, 64, 2, 10}, "paged scale plane");
    failures += check_shape(paged_pool.block_table_row(0), {10, 1, 1, 1}, "paged block-table row");
    if (!paged_pool.plane(0).is_contiguous() || !paged_pool.plane(2).is_contiguous() ||
        !paged_pool.block_table_row(0).is_contiguous()) {
        ++failures;
        std::cerr << "Paged planes or block-table row are not contiguous\n";
    }
    const std::size_t expected_payload =
        2 * ninfer::Tensor(nullptr, ninfer::DType::I8, {64, 64, 2, 10}).bytes() +
        2 * ninfer::Tensor(nullptr, ninfer::DType::FP16, {1, 64, 2, 10}).bytes();
    failures +=
        expect_size(paged_plan.layout.payload_bytes(), expected_payload, "paged payload bytes");
    failures += expect_size(paged_plan.layout.metadata_bytes(),
                            std::size_t{10} * 2 * sizeof(std::int32_t), "paged metadata bytes");
    const std::int32_t selected_pages[] = {1, 2, 6};
    failures += expect_zeroed_pages(paged_pool, ninfer::PagedKVPlaneOrder::PageMajor,
                                    selected_pages, ctx.stream, "page-major selective zero");

    auto head_major_plan = plan_paged_cache(10, 10, 1, {{ninfer::DType::BF16, 128, 8}},
                                            ninfer::PagedKVPlaneOrder::HeadMajor);
    ninfer::DeviceArena head_major_arena(head_major_plan.bytes);
    ninfer::PagedKVPool head_major_pool({head_major_arena.base(), head_major_arena.capacity()},
                                        head_major_plan.layout);
    failures += check_shape(head_major_pool.plane(0), {128, 64, 10, 8}, "head-major paged plane");
    failures += expect_zeroed_pages(head_major_pool, ninfer::PagedKVPlaneOrder::HeadMajor,
                                    selected_pages, ctx.stream, "head-major selective zero");

    failures += host_plane_case(ctx.stream);

    auto allocation_a = paged_pool.reserve(3);
    auto allocation_b = paged_pool.reserve(3);
    allocation_a.materialize_pages(3);
    allocation_b.materialize_pages(3);
    allocation_a.bind_row(0);
    allocation_b.bind_row(1);
    failures += expect_device_page_ids(allocation_a.block_table(), {0, 1, 2}, "allocation A");
    failures += expect_device_page_ids(allocation_b.block_table(), {3, 4, 5}, "allocation B");
    allocation_a.release();

    auto allocation_c = paged_pool.reserve(6);
    allocation_c.materialize_pages(6);
    allocation_c.bind_row(0);
    failures +=
        expect_page_ids(allocation_c.page_ids(), {0, 1, 2, 6, 7, 8}, "fragmented allocation C");
    failures +=
        expect_device_page_ids(allocation_c.block_table(), {0, 1, 2, 6, 7, 8}, "fragmented row C");
    failures += expect_device_page_ids(allocation_b.block_table(), {3, 4, 5}, "isolated row B");

    allocation_c.trim_pages(2);
    if (paged_pool.can_reserve(2)) {
        ++failures;
        std::cerr << "Unmapped entitlement was exposed as reservable capacity\n";
    }
    allocation_c.cancel_unmapped_entitlement();
    if (!paged_pool.can_reserve(5)) {
        ++failures;
        std::cerr << "Cancelled entitlement did not return reservable capacity\n";
    }

    allocation_c.unbind_row();
    const std::int32_t retained_prefix[] = {allocation_c.page_ids()[0], allocation_c.page_ids()[1]};
    const ninfer::PagedKVResize claim[]  = {
        {.allocation = &allocation_c, .mapped_pages = 2, .page_entitlement = 5}};
    ninfer::resize_paged_kv_bundle(claim);
    allocation_c.bind_row(0);
    allocation_c.materialize_pages(5);
    if (allocation_c.page_ids()[0] != retained_prefix[0] ||
        allocation_c.page_ids()[1] != retained_prefix[1]) {
        ++failures;
        std::cerr << "Retained allocation moved its prefix pages\n";
    }
    allocation_c.trim_tokens(65);
    failures += expect_size(allocation_c.mapped_page_count(), 2, "partial-tail mapped pages");
    allocation_c.trim_tokens(64);
    failures += expect_size(allocation_c.mapped_page_count(), 1, "page-aligned mapped pages");

    auto main_plan    = plan_paged_cache(4, 4, 1, {{ninfer::DType::BF16, 16, 1}});
    auto backend_plan = plan_paged_cache(2, 2, 1, {{ninfer::DType::BF16, 16, 1}});
    ninfer::DeviceArena main_arena(main_plan.bytes);
    ninfer::DeviceArena backend_arena(backend_plan.bytes);
    ninfer::PagedKVPool main_pool({main_arena.base(), main_arena.capacity()}, main_plan.layout);
    ninfer::PagedKVPool backend_pool({backend_arena.base(), backend_arena.capacity()},
                                     backend_plan.layout);
    const ninfer::PagedKVReservation impossible_bundle[] = {
        {.pool = &main_pool, .page_entitlement = 3},
        {.pool = &backend_pool, .page_entitlement = 3},
    };
    bool reservation_rejected = false;
    try {
        auto unused = ninfer::reserve_paged_kv_bundle(impossible_bundle);
        (void)unused;
    } catch (const std::bad_alloc&) { reservation_rejected = true; }
    if (!reservation_rejected) {
        ++failures;
        std::cerr << "Impossible multi-pool reservation succeeded\n";
    }
    failures += expect_size(main_pool.entitled_pages(), 0, "failed bundle main entitlement");
    failures += expect_size(backend_pool.entitled_pages(), 0, "failed bundle backend entitlement");

    const ninfer::PagedKVReservation possible_bundle[] = {
        {.pool = &main_pool, .page_entitlement = 2},
        {.pool = &backend_pool, .page_entitlement = 2},
    };
    auto bundle = ninfer::reserve_paged_kv_bundle(possible_bundle);
    bundle[0].materialize_pages(2);
    bundle[1].materialize_pages(2);
    const ninfer::PagedKVResize impossible_resize[] = {
        {.allocation = &bundle[0], .mapped_pages = 1, .page_entitlement = 1},
        {.allocation = &bundle[1], .mapped_pages = 1, .page_entitlement = 3},
    };
    bool resize_rejected = false;
    try {
        ninfer::resize_paged_kv_bundle(impossible_resize);
    } catch (const std::bad_alloc&) { resize_rejected = true; }
    if (!resize_rejected) {
        ++failures;
        std::cerr << "Impossible multi-pool resize succeeded\n";
    }
    failures += expect_size(bundle[0].mapped_page_count(), 2, "failed resize main mapping");
    failures += expect_size(bundle[0].page_entitlement(), 2, "failed resize main entitlement");
    failures += expect_size(bundle[1].mapped_page_count(), 2, "failed resize backend mapping");
    failures += expect_size(bundle[1].page_entitlement(), 2, "failed resize backend entitlement");

    // Withheld pages: neither free nor mapped, never taken, and back in the free set in order.
    auto lend_plan = plan_paged_cache(12, 12, 1, {{ninfer::DType::BF16, 16, 1}});
    ninfer::DeviceArena lend_arena(lend_plan.bytes);
    ninfer::PagedKVPool lend_pool({lend_arena.base(), lend_arena.capacity()}, lend_plan.layout);
    const auto rejects = [](auto&& call) {
        try {
            call();
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    lend_pool.withhold_pages(8, 4);
    lend_pool.withhold_pages(2, 2);
    failures += expect_size(lend_pool.withheld_pages(), 6, "withheld pages");
    failures += expect_size(lend_pool.free_pages(), 6, "free pages beside withheld runs");
    if (!lend_pool.pages_free(4, 4) || lend_pool.pages_free(3, 2) || lend_pool.pages_free(11, 2) ||
        lend_pool.pages_free(0, 0)) {
        ++failures;
        std::cerr << "pages_free misreports a run\n";
    }
    if (!rejects([&] { lend_pool.withhold_pages(7, 2); }) ||
        !rejects([&] { lend_pool.restore_pages(1, 2); }) ||
        !rejects([&] { lend_pool.restore_pages(10, 4); })) {
        ++failures;
        std::cerr << "a withheld run accepted a page in the wrong state\n";
    }
    failures += expect_size(lend_pool.withheld_pages(), 6, "rejected runs change nothing");
    // Entitlement still counts withheld pages; materialization takes only free ones, lowest first.
    if (!lend_pool.can_reserve(12)) {
        ++failures;
        std::cerr << "withheld pages left the entitlement capacity\n";
    }
    auto lent_around = lend_pool.reserve(6);
    lent_around.materialize_pages(6);
    failures +=
        expect_page_ids(lent_around.page_ids(), {0, 1, 4, 5, 6, 7}, "mapping skips withheld");
    bool exhausted = false;
    try {
        auto beyond = lend_pool.reserve(1);
        beyond.materialize_pages(1);
    } catch (const std::logic_error&) { exhausted = true; }
    if (!exhausted) {
        ++failures;
        std::cerr << "a withheld page was materialized\n";
    }
    lend_pool.restore_pages(8, 4);
    auto after_restore = lend_pool.reserve(4);
    after_restore.materialize_pages(4);
    failures += expect_page_ids(after_restore.page_ids(), {8, 9, 10, 11}, "restored run maps");
    lent_around.release();
    after_restore.release();
    lend_pool.restore_pages(2, 2);
    failures += expect_size(lend_pool.withheld_pages(), 0, "every run restored");
    failures += expect_size(lend_pool.free_pages(), 12, "every page free again");
    auto whole = lend_pool.reserve(12);
    whole.materialize_pages(12);
    failures += expect_page_ids(whole.page_ids(), {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
                                "free set stays sorted");
    whole.release();
    auto hole   = lend_pool.reserve(1);
    auto middle = lend_pool.reserve(3);
    auto upper  = lend_pool.reserve(2);
    hole.materialize_pages(1);
    middle.materialize_pages(3);
    upper.materialize_pages(2);
    hole.release();
    auto relocated = lend_pool.reserve(3);
    relocated.materialize_pages(3);
    failures += expect_page_ids(relocated.page_ids(), {0, 6, 7},
                                "admission/restore takes low holes before a higher contiguous run");
    relocated.release();
    middle.set_page_entitlement(6);
    middle.materialize_pages(6);
    failures += expect_page_ids(middle.page_ids(), {1, 2, 3, 0, 6, 7},
                                "growth takes low holes without moving live prefix pages");

    return failures == 0 ? 0 : fail("kv cache test failed");
}
