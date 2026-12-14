#include "targets/deepseek_v4_1_flash/impl/runtime/flex_mirrors.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/kv_flex_extents.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>

namespace ds = ninfer::targets::deepseek_v4_1_flash;
namespace eo = ninfer::runtime::expert_offload;

namespace {

constexpr auto kSlice              = ds::FlexMirrors::kSliceBytes;
constexpr auto kPages              = ds::kFlexExtentPages;
constexpr std::uint32_t kRemainder = 5;
constexpr std::uint32_t kPoolPages = 2 * kPages + kRemainder;
constexpr auto kSmall              = eo::ExpertRecordClass{0};
constexpr auto kLarge              = eo::ExpertRecordClass{1};
constexpr std::array records{
    ds::FlexMirrorRecord{kSmall, 2 * kSlice, false},
    ds::FlexMirrorRecord{kLarge, 3 * kSlice, true},
    ds::FlexMirrorRecord{kSmall, 2 * kSlice, false},
    ds::FlexMirrorRecord{kSmall, 2 * kSlice, false},
    ds::FlexMirrorRecord{kLarge, 3 * kSlice, false},
    ds::FlexMirrorRecord{}, // Durable primary record: not eligible at any temperature.
};
constexpr std::array<std::uint64_t, records.size()> prior{100, 80, 60, 40, 20, 10000};
alignas(256) std::array<std::byte, 7 * kSlice> low{};
alignas(256) std::array<std::byte, 7 * kSlice> high{};

void require(bool condition, const char* what) {
    if (!condition) { throw std::runtime_error(what); }
}

std::array<ds::FlexExtentRanges, 2> ranges() {
    std::array<ds::FlexExtentRanges, 2> extents{};
    // This is a plane-major pool: the tail of one plane is not part of the next range.
    extents[0][0] = {low.data(), 2 * kSlice};
    extents[0][1] = {low.data() + 4 * kSlice, kSlice};
    extents[1][0] = {high.data(), 2 * kSlice};
    extents[1][1] = {high.data() + 4 * kSlice, 3 * kSlice};
    return extents;
}

// Use the real page allocator over host backing. Allocations are unbound, so they never issue
// CUDA table uploads; the IO double below exercises which mirrors admission must settle.
class HostKvPool {
    [[nodiscard]] static ninfer::PagedKVPoolLayout plan() {
        ninfer::LayoutBuilder builder;
        return ninfer::plan_paged_kv_pool(builder,
                                          {.page_group_count      = kPoolPages,
                                           .logical_page_capacity = kPoolPages,
                                           .table_rows            = 1,
                                           .plane_order = ninfer::PagedKVPlaneOrder::PageMajor,
                                           .planes      = {{.dtype          = ninfer::DType::U8,
                                                            .leading_extent = 1,
                                                            .head_extent    = 1,
                                                            .alignment      = 256}}});
    }

    alignas(256) std::array<std::byte, 64 * kPoolPages + 16 * 1024> backing_{};
    ninfer::PagedKVPool pool_{{backing_.data(), backing_.size()}, plan()};

public:
    [[nodiscard]] ninfer::PagedKVPool& pool() noexcept { return pool_; }
};

// Model actual backing and stream settlement independently from the host slot directory.
class MockIo final : public ds::FlexMirrorIo {
public:
    explicit MockIo(const ds::FlexMirrors& mirrors) {
        for (std::size_t r = 0; r < records.size(); ++r) { table[r] = mirrors.address(r); }
    }

    void read(std::size_t record, std::size_t offset, std::size_t bytes) override {
        if (offset == 0) {
            staged        = record;
            read_bytes    = 0;
            written_bytes = 0;
        }
        require(!outstanding && record == staged && offset == read_bytes && bytes <= kSlice &&
                    offset + bytes <= records[record].bytes,
                "read reused staging, skipped an offset or exceeded the slice bound");
        read_bytes += bytes;
        writing     = false;
        outstanding = true;
        ++submissions;
    }

    void write(std::byte* address, std::size_t offset, std::size_t bytes) override {
        require(!outstanding && read_bytes == records[staged].bytes && offset == written_bytes &&
                    bytes <= kSlice && offset + bytes <= records[staged].bytes &&
                    std::ranges::find(table, address) == table.end(),
                "write preceded source completion, exceeded the slice or touched a published slot");
        if (offset == 0) { destination = address; }
        require(address == destination, "the write changed destinations");
        written_bytes += bytes;
        writing     = true;
        outstanding = true;
        ++submissions;
    }

    bool poll() override {
        require(outstanding, "poll without a ticket");
        if (!ready) { return false; }
        outstanding = false;
        return true;
    }

    void wait() override {
        require(outstanding, "wait without a ticket");
        if (wait_fault) { throw std::runtime_error("mock drain failure"); }
        ++waits;
        outstanding = false;
    }

    void verify_staging(std::size_t record) override {
        require(!outstanding && record == staged && read_bytes == records[record].bytes,
                "checksum read an unfinished payload");
        if (checksum_fault) { throw std::runtime_error("mock checksum mismatch"); }
    }

    void publish(std::span<const ds::PrimaryMirrorEdit> edits) override {
        for (const auto& edit : edits) {
            require(table.at(edit.record) == edit.before, "publication pre-state mismatch");
            if (edit.after != nullptr) {
                require(!outstanding && edit.record == staged && edit.after == destination &&
                            written_bytes == records[staged].bytes,
                        "an incomplete mirror was published");
            }
            if (edit.before != nullptr && outstanding && writing) {
                require(edit.before != destination, "retire raced a write into this extent");
            }
            table[edit.record] = edit.after;
        }
    }

    std::array<std::byte*, records.size()> table{};
    std::size_t staged = 0, read_bytes = 0, written_bytes = 0, submissions = 0, waits = 0;
    std::byte* destination = nullptr;
    bool outstanding = false, ready = true, writing = false;
    bool wait_fault = false, checksum_fault = false;
};

void drain(ds::FlexMirrors& mirrors, MockIo& io, ds::FlexRefillPhase phase) {
    for (int i = 0; i < 36; ++i) {
        const auto submitted = io.submissions;
        if (!mirrors.service(io, phase, true)) { return; }
        require(io.submissions <= submitted + 1, "refill submitted multiple slices per boundary");
    }
    throw std::runtime_error("refill did not quiesce");
}

void check_admission_and_reclaim() {
    ds::FlexMirrors mirrors(ranges(), records, prior);
    MockIo io(mirrors);
    require(mirrors.published() == 3 && io.table[0] == high.data() &&
                io.table[1] == high.data() + 4 * kSlice && io.table[2] == low.data() &&
                io.table[5] == nullptr,
            "startup did not pack hot, same-class records into the highest fitting spans");
    HostKvPool host;
    auto& pool = host.pool();
    ds::KvFlexExtents pages(pool);
    const auto reclaim = [&](std::size_t extent) { mirrors.reclaim_through(extent, io); };
    const auto lend    = [&](std::size_t extent) { mirrors.lend(extent); };
    auto first         = pool.reserve(kRemainder);
    pages.reclaim_for(kRemainder, reclaim);
    first.materialize_pages(kRemainder);
    require(std::ranges::equal(first.page_ids(), std::array{0, 1, 2, 3, 4}) &&
                mirrors.published() == 3,
            "base pages should be used before reclaiming any flex extent");
    auto second = pool.reserve(1);
    pages.reclaim_for(1, reclaim);
    second.materialize_pages(1);
    require(second.page_ids().front() == kRemainder && mirrors.published() == 2 &&
                io.table[2] == nullptr,
            "reserving an unwritten page must reclaim just the lowest crossed extent");
    pages.lend_free(lend);
    require(pool.withheld_pages() == kPages, "a partially mapped extent cannot be lent");
    first.release();
    second.trim_pages(0);
    second.cancel_unmapped_entitlement();
    pages.lend_free(lend);

    // Start a refill into the returned extent, then hold the first CUDA slice while a prefill
    // reservation needs it back. Admission must observe the copy fence, not just unpublish.
    for (int s = 0; s < 3; ++s) {
        require(mirrors.service(io, ds::FlexRefillPhase::Decode, true), "missing refill slice");
    }
    require(io.outstanding && io.writing && io.destination == low.data() && io.table[2] == nullptr,
            "refill should target one unpublished same-class slot");
    io.ready = false;
    require(mirrors.service(io, ds::FlexRefillPhase::Decode, true) && io.submissions == 3,
            "unsettled copy did not block the next slice");
    auto pressure = pool.reserve(kPoolPages);
    pages.reclaim_for(kPoolPages, [&](std::size_t extent) {
        reclaim(extent);
        require(io.waits == 1 && !io.outstanding && mirrors.published() == 0 &&
                    pool.withheld_pages() == 2 * kPages,
                "KV admission crossed an outstanding writer or visible flex copy");
    });
    pressure.materialize_pages(kPoolPages);
    require(pool.free_pages() == 0 && pressure.page_ids().front() == 0 &&
                pressure.page_ids().back() == kPoolPages - 1,
            "reclaim reduced capacity or lowest-free reuse failed after release");
    pressure.release();
    pages.lend_free(lend);
    io.ready = true;

    drain(mirrors, io, ds::FlexRefillPhase::Decode);
    require(io.table[1] == nullptr && io.table[4] != nullptr && mirrors.published() == 3,
            "decode refill must not read the cold bank; same-class hot fallback should fit");
    require(mirrors.service(io, ds::FlexRefillPhase::Idle, true) && io.staged == 1,
            "idle refill did not select the hottest cold-bank record");
    const auto waits = io.waits;
    require(!mirrors.service(io, ds::FlexRefillPhase::Decode, false) && !io.outstanding &&
                io.waits == waits + 1 && io.table[4] != nullptr,
            "decode did not drop the outstanding cold refill at the first boundary");
    require(mirrors.service(io, ds::FlexRefillPhase::Idle, true) && io.staged == 1,
            "idle service did not restart the abandoned refill");
    mirrors.pause_for_prefill(io);
    require(!io.outstanding && io.table[1] == nullptr && io.table[4] != nullptr,
            "prefill must wait out a slice without publishing or evicting the incumbent");
    drain(mirrors, io, ds::FlexRefillPhase::Idle);
    require(io.table[1] != nullptr && io.table[4] == nullptr && mirrors.published() == 3,
            "idle refill did not restore the higher-ranked record");

    auto counts = std::array<std::int64_t, records.size()>{};
    counts[3]   = 2'000'000;
    mirrors.observe(counts);
    drain(mirrors, io, ds::FlexRefillPhase::Decode);
    require(io.table[2] == nullptr && io.table[3] != nullptr && io.table[0] != nullptr,
            "live route counts should replace only the colder same-class incumbent");
}

void check_lowest_free_after_retention_trim() {
    HostKvPool host;
    auto& pool = host.pool();
    ds::KvFlexExtents extents(pool);
    constexpr auto kLowEnd = kRemainder + kPages;
    std::size_t retired    = extents.count();
    const auto retire      = [&](std::size_t extent) { retired = extent; };
    auto retained          = pool.reserve(kLowEnd);
    extents.reclaim_for(kLowEnd, retire);
    retained.materialize_pages(kLowEnd);
    auto other = pool.reserve(1);
    extents.reclaim_for(1, retire);
    other.materialize_pages(1);
    require(retired == 1 && other.page_ids().front() == kLowEnd,
            "second lane did not reach the higher extent");

    retained.trim_pages(kRemainder);
    retained.cancel_unmapped_entitlement();
    extents.lend_free([](std::size_t extent) { require(extent == 0, "lent the mapped extent"); });
    require(pool.free_pages() == kPages - 1 && pool.withheld_pages() == kPages,
            "trim did not return only the whole low extent");

    // Free pages above the loan can fund the append, but would fragment the high extent.
    retained.set_page_entitlement(kRemainder + 1);
    extents.reclaim_for(1, retire);
    retained.materialize_pages(kRemainder + 1);
    require(retired == 0 && retained.page_ids().back() == kRemainder &&
                other.page_ids().front() == kLowEnd,
            "growing a retained prefix bypassed the lowest free ID or disturbed its peer");
}

void check_rebound_owner() {
    ds::FlexMirrors mirrors(ranges(), records, prior);
    MockIo io(mirrors);
    mirrors.reclaim_through(0, io);
    mirrors.rebind_unmirrored(2, {kSmall, 2 * kSlice, true});
    mirrors.lend(0);
    std::array<std::int64_t, records.size()> counts{};
    counts[2] = 2'000'000;
    mirrors.observe(counts);
    drain(mirrors, io, ds::FlexRefillPhase::Decode);
    require(io.table[2] == nullptr, "decode refill ignored the new cold durable owner");
    drain(mirrors, io, ds::FlexRefillPhase::Idle);
    require(io.table[2] == low.data(), "the rebound cold owner did not restore a flex copy");
    mirrors.reclaim_through(0, io);
    mirrors.rebind_unmirrored(2, {kSmall, 0, false});
    mirrors.lend(0);
    drain(mirrors, io, ds::FlexRefillPhase::Idle);
    require(io.table[2] == nullptr, "a durable primary record re-entered its own flex tier");
}

void check_failure_preserves_kv() {
    ds::FlexMirrors mirrors(ranges(), records, prior);
    MockIo io(mirrors);
    HostKvPool host;
    auto& pool = host.pool();
    ds::KvFlexExtents pages(pool);
    mirrors.reclaim_through(0, io);
    mirrors.lend(0);
    require(mirrors.service(io, ds::FlexRefillPhase::Idle, true), "no mock read in flight");
    io.wait_fault = true;
    bool failed   = false;
    try {
        pages.reclaim_for(kRemainder + 1,
                          [&](std::size_t extent) { mirrors.reclaim_through(extent, io); });
    } catch (const std::runtime_error&) { failed = true; }
    require(failed && pool.mapped_pages() == 0 && pool.withheld_pages() == 2 * kPages &&
                io.table[2] == nullptr,
            "failed drain must not let admission consume pages or publish a partial mirror");
    failed = false;
    try {
        static_cast<void>(mirrors.service(io, ds::FlexRefillPhase::Idle, true));
    } catch (const std::runtime_error&) { failed = true; }
    require(failed && io.submissions == 1, "failed DMA must poison later service");

    ds::FlexMirrors checksum_case(ranges(), records, prior);
    MockIo corrupt(checksum_case);
    checksum_case.reclaim_through(0, corrupt);
    checksum_case.lend(0);
    corrupt.checksum_fault = true;
    failed                 = false;
    try {
        drain(checksum_case, corrupt, ds::FlexRefillPhase::Idle);
    } catch (const std::runtime_error&) { failed = true; }
    require(failed && corrupt.written_bytes == 0 && corrupt.table[2] == nullptr &&
                checksum_case.published() == 2,
            "a checksum failure must leave a slot unpublished and its durable copy untouched");
}

} // namespace

int main() {
    try {
        check_admission_and_reclaim();
        check_lowest_free_after_retention_trim();
        check_rebound_owner();
        check_failure_preserves_kv();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "DeepSeek primary flex: %s\n", error.what());
        return 1;
    }
    return 0;
}
