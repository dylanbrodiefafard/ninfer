#include "cuda_stream_gate.h"
#include "rewrite_state_host_image.h"

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/device.h"
#include "core/linear_attention_state.h"
#include "core/paged_kv_cache.h"
#include "runtime/kv_tiers/kv_ram_cache.h"
#include "runtime/kv_tiers/cache_cuda_event.h"
#include "targets/qwen3_6/impl/runtime/prefix_identity.h"

#include <cuda_runtime.h>

#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <exception>
#include <future>
#include <iostream>
#include <memory>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

// Fault only allocations on the executor thread during the explicit teardown
// regression. CUDA callbacks and controller threads retain their normal allocator.
thread_local bool fail_ram_teardown_allocations    = false;
thread_local int credit_allocations_before_failure = -1;
thread_local bool credit_allocation_failed         = false;

void* operator new(std::size_t bytes) {
    if (credit_allocations_before_failure >= 0) {
        const bool fail_allocation = credit_allocations_before_failure == 0;
        --credit_allocations_before_failure;
        if (fail_allocation) {
            credit_allocation_failed = true;
            throw std::bad_alloc();
        }
    }
    if (fail_ram_teardown_allocations) { throw std::bad_alloc(); }
    if (void* memory = std::malloc(bytes == 0 ? 1 : bytes)) { return memory; }
    throw std::bad_alloc();
}

void* operator new[](std::size_t bytes) { return ::operator new(bytes); }

// The replacement operator new above allocates with malloc, so free is the matching release.
// GCC 13 still pairs a std::allocator call to the replaceable operator new with this body once
// it is inlined, and reports a malloc/new mismatch that cannot occur.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"

void operator delete(void* memory) noexcept { std::free(memory); }

void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }

void operator delete[](void* memory) noexcept { std::free(memory); }

void operator delete[](void* memory, std::size_t) noexcept { std::free(memory); }

#pragma GCC diagnostic pop

namespace {

using ninfer::test::StreamCopyGate;

std::size_t unpacked_identity_tokens(const std::vector<std::byte>& packed) {
    ninfer::targets::qwen3_6::detail::ResidentPrefixIdentity identity;
    identity.unpack(packed.data(), packed.size());
    return identity.size();
}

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

// The FIFO-oldest entry that is neither claimed nor I/O-pinned: the victim production reads
// from unpinned_ids().
std::optional<std::uint64_t> oldest_unpinned(const ninfer::runtime::kv_tiers::KVRamCache& cache) {
    const auto ids = cache.unpinned_ids();
    if (ids.empty()) { return std::nullopt; }
    return ids.front();
}

std::optional<std::uint64_t>
capture_or_evict(ninfer::runtime::kv_tiers::KVRamCache& cache,
                 const ninfer::runtime::kv_tiers::RamCaptureSource& source) {
    for (;;) {
        const auto result = cache.capture(source);
        if (result.status == ninfer::runtime::kv_tiers::RamCaptureStatus::Captured) {
            return result.entry_id;
        }
        if (result.status == ninfer::runtime::kv_tiers::RamCaptureStatus::Oversize) {
            // The production fallback without a direct disk route records the drop.
            cache.record_drop();
            return std::nullopt;
        }
        if (result.status == ninfer::runtime::kv_tiers::RamCaptureStatus::Dropped) {
            return std::nullopt;
        }
        // The blocking caller's policy: a victim's block is reusable once its copies land,
        // and a retired block once its fence completes.
        const auto victim = oldest_unpinned(cache);
        if (!victim) {
            if (cache.wait_retired_copies()) { continue; }
            cache.record_drop();
            return std::nullopt;
        }
        cache.wait_entry_copies(*victim);
        cache.evict_one_unpinned(*victim);
    }
}

bool cuda_unavailable(cudaError_t err) {
    return err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver;
}

int expect_size(std::size_t actual, std::size_t expected, const char* label) {
    if (actual == expected) { return 0; }
    std::cerr << label << " expected " << expected << ", got " << actual << '\n';
    return 1;
}

void fill_logical_pages(ninfer::PagedKVPool& pool, const ninfer::PagedKVAllocation& allocation,
                        unsigned char seed) {
    const auto pages                      = allocation.page_ids();
    const ninfer::PagedKVPlaneOrder order = pool.plane_order();
    for (std::size_t plane = 0; plane < pool.plane_count(); ++plane) {
        const ninfer::Tensor& tensor = pool.plane(plane);
        std::vector<unsigned char> host(tensor.bytes(), 0);
        for (std::size_t i = 0; i < pages.size(); ++i) {
            const unsigned char value =
                static_cast<unsigned char>(seed + plane * 17U + static_cast<unsigned>(i) + 1U);
            if (order == ninfer::PagedKVPlaneOrder::PageMajor) {
                const std::size_t begin = static_cast<std::size_t>(pages[i] * tensor.nb[3]);
                std::fill(host.begin() + static_cast<std::ptrdiff_t>(begin),
                          host.begin() + static_cast<std::ptrdiff_t>(begin + tensor.nb[3]), value);
                CUDA_CHECK(cudaMemcpy(static_cast<unsigned char*>(tensor.data) + begin,
                                      host.data() + begin, tensor.nb[3], cudaMemcpyHostToDevice));
            } else {
                for (std::int32_t head = 0; head < tensor.ne[3]; ++head) {
                    const std::size_t begin =
                        static_cast<std::size_t>(head * tensor.nb[3] + pages[i] * tensor.nb[2]);
                    std::fill(host.begin() + static_cast<std::ptrdiff_t>(begin),
                              host.begin() + static_cast<std::ptrdiff_t>(begin + tensor.nb[2]),
                              static_cast<unsigned char>(value + static_cast<unsigned>(head)));
                    CUDA_CHECK(cudaMemcpy(static_cast<unsigned char*>(tensor.data) + begin,
                                          host.data() + begin, tensor.nb[2],
                                          cudaMemcpyHostToDevice));
                }
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
    }
}

int expect_logical_pages(ninfer::PagedKVPool& pool, const ninfer::PagedKVAllocation& allocation,
                         unsigned char seed, const char* label) {
    // consume() does not fence the restore's H2D; the reader waits for it.
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto pages                      = allocation.page_ids();
    const ninfer::PagedKVPlaneOrder order = pool.plane_order();
    for (std::size_t plane = 0; plane < pool.plane_count(); ++plane) {
        const ninfer::Tensor& tensor = pool.plane(plane);
        std::vector<unsigned char> host(tensor.bytes());
        for (std::size_t i = 0; i < pages.size(); ++i) {
            const unsigned char value =
                static_cast<unsigned char>(seed + plane * 17U + static_cast<unsigned>(i) + 1U);
            if (order == ninfer::PagedKVPlaneOrder::PageMajor) {
                const std::size_t begin = static_cast<std::size_t>(pages[i] * tensor.nb[3]);
                CUDA_CHECK(cudaMemcpy(host.data() + begin,
                                      static_cast<const unsigned char*>(tensor.data) + begin,
                                      tensor.nb[3], cudaMemcpyDeviceToHost));
                for (std::int64_t byte = 0; byte < tensor.nb[3]; ++byte) {
                    if (host[begin + static_cast<std::size_t>(byte)] != value) {
                        std::cerr << label << " PageMajor logical page " << i << " plane " << plane
                                  << " mismatch\n";
                        return 1;
                    }
                }
            } else {
                for (std::int32_t head = 0; head < tensor.ne[3]; ++head) {
                    const unsigned char expected =
                        static_cast<unsigned char>(value + static_cast<unsigned>(head));
                    const std::size_t begin =
                        static_cast<std::size_t>(head * tensor.nb[3] + pages[i] * tensor.nb[2]);
                    CUDA_CHECK(cudaMemcpy(host.data() + begin,
                                          static_cast<const unsigned char*>(tensor.data) + begin,
                                          tensor.nb[2], cudaMemcpyDeviceToHost));
                    for (std::int64_t byte = 0; byte < tensor.nb[2]; ++byte) {
                        if (host[begin + static_cast<std::size_t>(byte)] != expected) {
                            std::cerr << label << " HeadMajor logical page " << i << " head "
                                      << head << " mismatch\n";
                            return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

int expect_host_page_major_layout(const unsigned char* image, const ninfer::PagedKVPool& pool,
                                  std::uint32_t page_count, unsigned char seed, const char* label) {
    std::size_t offset = 0;
    for (std::size_t plane = 0; plane < pool.plane_count(); ++plane) {
        const ninfer::Tensor& tensor = pool.plane(plane);
        const std::size_t bpp        = static_cast<std::size_t>(tensor.nb[3]);
        for (std::uint32_t i = 0; i < page_count; ++i) {
            const unsigned char value = static_cast<unsigned char>(seed + plane * 17U + i + 1U);
            for (std::size_t byte = 0; byte < bpp; ++byte) {
                if (image[offset + i * bpp + byte] != value) {
                    std::cerr << label << " host PageMajor layout mismatch\n";
                    return 1;
                }
            }
        }
        offset += static_cast<std::size_t>(page_count) * bpp;
    }
    return 0;
}

int expect_host_head_major_layout(const unsigned char* image, const ninfer::PagedKVPool& pool,
                                  std::uint32_t page_count, unsigned char seed, const char* label) {
    const ninfer::Tensor& tensor = pool.plane(0);
    const std::size_t bpp =
        static_cast<std::size_t>(tensor.ne[3]) * static_cast<std::size_t>(tensor.nb[2]);
    for (std::uint32_t i = 0; i < page_count; ++i) {
        const unsigned char value = static_cast<unsigned char>(seed + i + 1U);
        for (std::int32_t head = 0; head < tensor.ne[3]; ++head) {
            const unsigned char expected =
                static_cast<unsigned char>(value + static_cast<unsigned>(head));
            const std::size_t begin =
                static_cast<std::size_t>(i) * bpp + static_cast<std::size_t>(head) * tensor.nb[2];
            for (std::int64_t byte = 0; byte < tensor.nb[2]; ++byte) {
                if (image[begin + static_cast<std::size_t>(byte)] != expected) {
                    std::cerr << label << " host HeadMajor page " << i << " is not i*bpp packed\n";
                    return 1;
                }
            }
        }
    }
    return 0;
}

int round_trip_pool(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool,
                    std::uint32_t entitlement, std::uint32_t mapped, unsigned char seed,
                    const char* label) {
    auto source = pool.reserve(entitlement);
    source.materialize_pages(mapped);
    fill_logical_pages(pool, source, seed);
    const std::uint32_t captured  = source.mapped_page_count();
    const std::size_t image_bytes = ninfer::paged_kv_host_image_bytes(pool, captured);
    ninfer::HostPinnedArena host(std::max<std::size_t>(image_bytes, 256));
    void* image = host.try_alloc(image_bytes, 256);
    if (image == nullptr) {
        std::cerr << label << " host image allocation failed\n";
        return 1;
    }
    ninfer::pack_paged_kv_allocation_to_host(source, pool, image, ctx.stream);
    ctx.synchronize_all();
    int failures = 0;
    if (pool.plane_order() == ninfer::PagedKVPlaneOrder::PageMajor) {
        failures += expect_host_page_major_layout(static_cast<const unsigned char*>(image), pool,
                                                  captured, seed, label);
    } else {
        failures += expect_host_head_major_layout(static_cast<const unsigned char*>(image), pool,
                                                  captured, seed, label);
    }
    {
        const auto fork_pages = std::min(mapped, pool.page_group_count() - pool.entitled_pages());
        if (fork_pages == 0) { return fail("GPU fork fixture has no free pages"); }
        auto fork = pool.reserve(fork_pages);
        fork.materialize_pages(fork_pages, ctx.stream);
        ninfer::copy_paged_kv_allocation(source, fork, pool, fork_pages, ctx.stream);
        ctx.synchronize_all();
        failures += expect_logical_pages(pool, fork, seed, label);
        fill_logical_pages(pool, fork, static_cast<unsigned char>(seed + 29U));
        ctx.synchronize_all();
        failures += expect_logical_pages(pool, source, seed, "fork source remains unchanged");
    }
    source.release();

    auto destination = pool.reserve(entitlement);
    destination.materialize_pages(mapped);
    ninfer::unpack_paged_kv_allocation_from_host(destination, pool, image, captured, mapped,
                                                 ctx.stream);
    ctx.synchronize_all();
    failures += expect_logical_pages(pool, destination, seed, label);
    destination.release();
    return failures;
}

ninfer::targets::qwen3_6::PreparedPromptData text_prompt(std::vector<ninfer::TokenId> tokens) {
    ninfer::targets::qwen3_6::PreparedPromptData prompt;
    prompt.token_ids = std::move(tokens);
    prompt.token_types.assign(prompt.token_ids.size(), 0);
    prompt.positions.resize(3 * prompt.token_ids.size());
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < prompt.token_ids.size(); ++i) {
            prompt.positions[static_cast<std::size_t>(axis) * prompt.token_ids.size() + i] =
                static_cast<std::int32_t>(i);
        }
    }
    return prompt;
}

int capture_text_entry(ninfer::runtime::kv_tiers::KVRamCache& cache, ninfer::PagedKVPool& pool,
                       ninfer::PagedKVAllocation& alloc,
                       const ninfer::targets::qwen3_6::PreparedPromptData& prompt,
                       cudaStream_t stream, std::uint32_t checkpoint_frontier = 0,
                       bool tail_hidden_valid = true, std::uint32_t backend_frontier = 0) {
    ninfer::targets::qwen3_6::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    ninfer::targets::qwen3_6::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);
    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier      = static_cast<std::uint32_t>(prompt.token_ids.size());
    source.ledger_frontier         = static_cast<std::uint32_t>(tokens);
    source.text_kv_valid           = source.execution_frontier;
    source.tail_hidden_valid       = tail_hidden_valid;
    source.mtp_kv_valid            = backend_frontier;
    source.dflash_context_frontier = backend_frontier;
    source.ledger                  = retained.token_ids;
    source.identity                = &identity;
    source.hash_f = ninfer::targets::qwen3_6::detail::prefix_hash_at(retained.token_ids, identity,
                                                                     source.execution_frontier);
    if (checkpoint_frontier != 0) {
        source.rewrite_valid    = true;
        source.rewrite_kind     = ninfer::targets::qwen3_6::RewriteCheckpointKind::TurnClosure;
        source.rewrite_frontier = checkpoint_frontier;
        source.hash_c_valid     = true;
        source.hash_c           = ninfer::targets::qwen3_6::detail::prefix_hash_at(
            retained.token_ids, identity, checkpoint_frontier);
    }
    source.text      = &alloc;
    source.text_pool = &pool;
    source.stream    = stream;
    return capture_or_evict(cache, source) ? 0 : 1;
}

int capture_with_hidden(ninfer::runtime::kv_tiers::KVRamCache& cache, ninfer::PagedKVPool& pool,
                        ninfer::PagedKVAllocation& alloc,
                        const ninfer::targets::qwen3_6::PreparedPromptData& prompt,
                        const ninfer::Tensor& hidden, cudaStream_t stream) {
    ninfer::targets::qwen3_6::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    ninfer::targets::qwen3_6::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);
    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
    source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    source.text_kv_valid      = source.execution_frontier;
    source.tail_hidden_valid  = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f = ninfer::targets::qwen3_6::detail::prefix_hash_at(retained.token_ids, identity,
                                                                     source.execution_frontier);
    source.text   = &alloc;
    source.text_pool   = &pool;
    source.tail_hidden = &hidden;
    source.stream      = stream;
    return capture_or_evict(cache, source) ? 0 : 1;
}

// System images keep the prefix bytes independent of later writes and remain reusable.
int test_system_prompt_retention(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36   = ninfer::targets::qwen3_6;
    using Cache     = ninfer::runtime::kv_tiers::KVRamCache;
    using Status    = ninfer::runtime::kv_tiers::RamCaptureStatus;
    auto allocation = pool.reserve(1);
    allocation.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, allocation, 0x31);
    const auto first  = text_prompt({1001, 2, 3, 4, 5, 6, 70});
    const auto second = text_prompt({2001, 2, 3, 4, 5, 6, 70});
    const auto third  = text_prompt({3001, 2, 3, 4, 5, 6, 70});
    q36::detail::ResidentPrefixIdentity identity;
    const auto capture = [&](Cache& cache, const q36::PreparedPromptData& prompt, bool system) {
        identity.assign(prompt);
        ninfer::runtime::kv_tiers::RamCaptureSource source;
        source.system_prompt      = system;
        source.execution_frontier = 6;
        source.ledger_frontier    = 7;
        source.text_kv_valid      = 6;
        source.ledger             = prompt.token_ids;
        source.identity           = &identity;
        source.hash_f             = q36::detail::prefix_hash_at(prompt.token_ids, identity, 6);
        source.text               = &allocation;
        source.text_pool          = &pool;
        source.stream             = ctx.copy_stream;
        return cache.capture(source);
    };
    Cache disabled(8ULL << 20);
    if (capture(disabled, first, true).status != Status::Dropped) {
        return fail("system capture was enabled without a limit");
    }
    Cache cache(8ULL << 20, 2);
    const auto a = capture(cache, first, true);
    const auto b = capture(cache, second, true);
    if (a.status != Status::Captured || b.status != Status::Captured) {
        return fail("system captures failed");
    }
    cache.wait_entry_copies_on_stream(a.entry_id, ctx.stream);
    cache.wait_entry_copies_on_stream(b.entry_id, ctx.stream);
    // Mutate the original allocation on the compute stream behind the capture fence.
    for (std::size_t plane = 0; plane < pool.plane_count(); ++plane) {
        const auto& tensor = pool.plane(plane);
        CUDA_CHECK(cudaMemsetAsync(tensor.data, 0x71, tensor.bytes(), ctx.stream));
    }
    ctx.synchronize_all();
    auto different_user                   = text_prompt({1001, 2, 3, 4, 5, 6, 900001, 900002});
    different_user.system_prompt_frontier = 6;
    auto match                            = cache.plan_match(
        q36::detail::prefix_query(different_user, q36::detail::prefix_hash_chain(different_user)));
    if (!match || match->entry_id != a.entry_id || match->reuse_base != 6) {
        return fail("system match depended on the first user token");
    }
    identity.assign(first);
    if (!cache.has_system_prompt(q36::detail::prefix_query(different_user, {}), 6,
                                 q36::detail::prefix_hash_at(first.token_ids, identity, 6))) {
        return fail("system duplicate detection depended on user content");
    }
    auto destination = pool.reserve(1);
    destination.materialize_pages(1, ctx.stream);
    ninfer::DeviceBuffer hidden(32);
    hidden.fill(0x72);
    ninfer::Tensor hidden_tensor(hidden.p, ninfer::DType::U8, {32});
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text           = &destination;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.tail_hidden    = &hidden_tensor;
    target.reuse          = match->reuse;
    target.reuse_base     = match->reuse_base;
    target.stream         = ctx.copy_stream;
    for (unsigned attempt = 0; attempt < 2; ++attempt) {
        cache.claim(a.entry_id);
        const auto restored = cache.unpack_device(a.entry_id, target);
        ctx.synchronize_all();
        if (restored.tail_hidden_valid) { return fail("system image invented tail hidden"); }
        cache.consume(a.entry_id);
    }
    int failures = expect_logical_pages(pool, destination, 0x31, "system restore");
    std::vector<unsigned char> hidden_bytes(32);
    CUDA_CHECK(
        cudaMemcpy(hidden_bytes.data(), hidden.p, hidden_bytes.size(), cudaMemcpyDeviceToHost));
    if (!std::all_of(hidden_bytes.begin(), hidden_bytes.end(),
                     [](auto byte) { return byte == 0x72; })) {
        return fail("system restore wrote an absent tail hidden");
    }
    if (cache.snapshot().system_prompt_restores != 2 ||
        cache.snapshot().system_prompt_entries != 2) {
        return fail("system restore consumed its retained source");
    }
    const auto c = capture(cache, third, true);
    ctx.synchronize_all();
    if (c.status != Status::Captured ||
        !cache.plan_match(q36::detail::prefix_query(
            different_user, q36::detail::prefix_hash_chain(different_user))) ||
        cache.plan_match(q36::detail::prefix_query(
            text_prompt({2001, 2, 3, 4, 5, 6, 99}),
            q36::detail::prefix_hash_chain(text_prompt({2001, 2, 3, 4, 5, 6, 99})))) ||
        cache.snapshot().system_prompt_evictions != 1 || !cache.fifo_ids().empty() ||
        !cache.unpinned_ids().empty()) {
        return fail("system LRU replacement or ordinary eviction exclusion failed");
    }
    Cache pinned(8ULL << 20, 1);
    const auto held = capture(pinned, first, true);
    if (held.status != Status::Captured) { return fail("claimed system fixture capture failed"); }
    pinned.claim(held.entry_id);
    if (capture(pinned, second, true).status != Status::Dropped ||
        !pinned.is_claimed(held.entry_id)) {
        return fail("system replacement evicted a claimed source");
    }
    pinned.release(held.entry_id);

    // Ordinary capture cannot reclaim a system image; an impossible fit preserves the FIFO.
    const auto bytes = cache.snapshot().system_prompt_used_bytes / 2;
    Cache bounded(2 * bytes, 1);
    if (capture(bounded, first, true).status != Status::Captured ||
        capture(bounded, second, false).status != Status::Captured) {
        return fail("shared system budget fixture capture failed");
    }
    bounded.wait_pending_copies();
    const auto before = bounded.snapshot();
    if (bytes / 2 > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        return fail("system budget fixture hidden exceeds tensor geometry");
    }
    ninfer::DeviceBuffer extra_hidden(bytes / 2);
    ninfer::Tensor extra_tensor(extra_hidden.p, ninfer::DType::U8,
                                {static_cast<std::int32_t>(bytes / 2)});
    // An ordinary image with hidden state is larger than either available arena interval.
    identity.assign(third);
    ninfer::runtime::kv_tiers::RamCaptureSource oversized;
    oversized.execution_frontier = 6;
    oversized.ledger_frontier    = 7;
    oversized.text_kv_valid      = 6;
    oversized.ledger             = third.token_ids;
    oversized.identity           = &identity;
    oversized.hash_f             = q36::detail::prefix_hash_at(third.token_ids, identity, 6);
    oversized.text               = &allocation;
    oversized.text_pool          = &pool;
    oversized.tail_hidden        = &extra_tensor;
    oversized.tail_hidden_valid  = true;
    oversized.stream             = ctx.copy_stream;
    if (bounded.capture(oversized).status != Status::Oversize ||
        bounded.snapshot().entry_count != before.entry_count ||
        bounded.snapshot().evictions != before.evictions) {
        return fail("ordinary impossible capture reclaimed entries around a retained system");
    }
    Cache retiring(2 * bytes, 1);
    StreamCopyGate gate;
    gate.arm(retiring);
    const auto pending = capture(retiring, first, true);
    if (pending.status != Status::Captured || !retiring.evict_system_prompt() ||
        !retiring.retired_fence_pending()) {
        return fail("retired system fence fixture failed");
    }
    if (retiring.capture(oversized).status != Status::NeedsEviction) {
        return fail("retired system image counted as permanently protected capacity");
    }
    gate.release();
    return failures;
}

// Live-credit probes shrink their grant until one fits. A probe that cannot fit even after
// every evictable entry is gone must evict nothing, and a probe that fits evicts ordinary
// images before any retained system prefix.
int test_live_credit_probe_keeps_prefixes(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36   = ninfer::targets::qwen3_6;
    using Cache     = ninfer::runtime::kv_tiers::KVRamCache;
    using Status    = ninfer::runtime::kv_tiers::RamCaptureStatus;
    auto allocation = pool.reserve(1);
    allocation.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, allocation, 0x41);
    const auto system   = text_prompt({4001, 2, 3, 4, 5, 6, 70});
    const auto ordinary = text_prompt({5001, 2, 3, 4, 5, 6, 70});
    q36::detail::ResidentPrefixIdentity identity;
    const auto capture = [&](Cache& cache, const q36::PreparedPromptData& prompt, bool is_system) {
        identity.assign(prompt);
        ninfer::runtime::kv_tiers::RamCaptureSource source;
        source.system_prompt      = is_system;
        source.execution_frontier = 6;
        source.ledger_frontier    = 7;
        source.text_kv_valid      = 6;
        source.ledger             = prompt.token_ids;
        source.identity           = &identity;
        source.hash_f             = q36::detail::prefix_hash_at(prompt.token_ids, identity, 6);
        source.text               = &allocation;
        source.text_pool          = &pool;
        source.stream             = ctx.copy_stream;
        return cache.capture(source).status == Status::Captured;
    };
    // Measure one entry's arena footprint, then fit exactly a system prefix, an ordinary image
    // and one more ordinary image's worth of free space.
    std::size_t entry_bytes = 0;
    {
        Cache sizing(8ULL << 20, 1);
        if (!capture(sizing, system, true)) { return fail("credit probe sizing capture failed"); }
        sizing.wait_pending_copies();
        entry_bytes = sizing.snapshot().used_bytes;
    }
    Cache cache(3 * entry_bytes, 1);
    if (!capture(cache, system, true) || !capture(cache, ordinary, false)) {
        return fail("credit probe fixture captures failed");
    }
    cache.wait_pending_copies();
    const auto before = cache.snapshot();
    if (before.entry_count != 2 || before.system_prompt_entries != 1) {
        return fail("credit probe fixture did not retain both prefixes");
    }
    if (cache.reserve_live_credit(1, 3 * entry_bytes + 1)) {
        return fail("credit larger than the RAM tier was secured");
    }
    const auto refused = cache.snapshot();
    if (refused.entry_count != 2 || refused.system_prompt_entries != 1 ||
        refused.evictions != before.evictions) {
        return fail("a credit that could never fit evicted retained prefixes");
    }
    if (!cache.reserve_live_credit(1, 2 * entry_bytes)) {
        return fail("credit that fits after evicting the ordinary image was refused");
    }
    const auto ordinary_first = cache.snapshot();
    if (ordinary_first.entry_count != 1 || ordinary_first.system_prompt_entries != 1) {
        return fail("credit evicted a system prefix before an ordinary image");
    }
    if (!cache.reserve_live_credit(2, entry_bytes)) {
        return fail("credit that fits only after evicting the system prefix was refused");
    }
    const auto system_last = cache.snapshot();
    cache.release_live_credit(1);
    cache.release_live_credit(2);
    if (system_last.entry_count != 0 || system_last.system_prompt_evictions != 1) {
        return fail("credit could not reclaim the last system prefix");
    }
    return 0;
}

int test_kv_ram_index(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    int failures  = 0;
    auto alloc    = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    ctx.synchronize_all();

    const auto prompt_a = text_prompt({10, 11, 12, 13});
    const auto prompt_b = text_prompt({20, 21, 22, 23});
    const auto prompt_c = text_prompt({30, 31, 32, 33});
    const auto chain_a  = q36::detail::prefix_hash_chain(prompt_a);
    const auto chain_b  = q36::detail::prefix_hash_chain(prompt_b);
    const auto chain_c  = q36::detail::prefix_hash_chain(prompt_c);

    ninfer::runtime::kv_tiers::KVRamCache probe(8ULL << 20);
    if (capture_text_entry(probe, pool, alloc, prompt_a, ctx.copy_stream) != 0) {
        std::cerr << "RAM probe capture failed\n";
        alloc.release();
        return 1;
    }
    ctx.synchronize_all();
    const std::size_t entry_bytes = probe.snapshot().used_bytes;
    if (entry_bytes == 0) {
        std::cerr << "RAM probe capture used zero bytes\n";
        alloc.release();
        return 1;
    }

    ninfer::runtime::kv_tiers::KVRamCache oversize(4096);
    if (capture_text_entry(oversize, pool, alloc, prompt_a, ctx.copy_stream) == 0 ||
        oversize.snapshot().drops == 0) {
        std::cerr << "oversize capture did not drop\n";
        ++failures;
    }

    ninfer::runtime::kv_tiers::KVRamCache pinned(entry_bytes);
    if (capture_text_entry(pinned, pool, alloc, prompt_a, ctx.copy_stream) != 0) {
        std::cerr << "single-entry RAM capture failed\n";
        alloc.release();
        return failures + 1;
    }
    ctx.synchronize_all();
    const auto pinned_match = pinned.plan_match(q36::detail::prefix_query(prompt_a, chain_a));
    if (!pinned_match) {
        std::cerr << "single-entry RAM capture did not match\n";
        ++failures;
    } else {
        pinned.claim(pinned_match->entry_id);
        if (capture_text_entry(pinned, pool, alloc, prompt_b, ctx.copy_stream) == 0 ||
            pinned.snapshot().drops == 0 || pinned.snapshot().entry_count != 1) {
            std::cerr << "claimed RAM entry did not survive a capture storm\n";
            ++failures;
        }
        if (pinned.plan_match(q36::detail::prefix_query(prompt_a, chain_a))) {
            std::cerr << "plan_match returned a claimed RAM entry during a capture storm\n";
            ++failures;
        }
        pinned.release(pinned_match->entry_id);
        if (!pinned.plan_match(q36::detail::prefix_query(prompt_a, chain_a))) {
            std::cerr << "release after a capture storm did not restore the match\n";
            ++failures;
        }
        pinned.claim(pinned_match->entry_id);
        pinned.consume(pinned_match->entry_id);
        if (pinned.plan_match(q36::detail::prefix_query(prompt_a, chain_a)) ||
            pinned.snapshot().restores != 1) {
            std::cerr << "consume did not remove the RAM entry\n";
            ++failures;
        }
    }

    ninfer::runtime::kv_tiers::KVRamCache cache(4ULL << 20);
    if (capture_text_entry(cache, pool, alloc, prompt_a, ctx.copy_stream) != 0 ||
        capture_text_entry(cache, pool, alloc, prompt_b, ctx.copy_stream) != 0) {
        std::cerr << "RAM index capture failed\n";
        alloc.release();
        return failures + 1;
    }
    ctx.synchronize_all();

    const auto match_a = cache.plan_match(q36::detail::prefix_query(prompt_a, chain_a));
    const auto match_b = cache.plan_match(q36::detail::prefix_query(prompt_b, chain_b));
    if (!match_a || !match_b || match_a->entry_id == match_b->entry_id ||
        match_a->reuse_base != prompt_a.token_ids.size() ||
        match_b->reuse_base != prompt_b.token_ids.size()) {
        std::cerr << "RAM index failed to match captured prompts\n";
        ++failures;
    }

    auto changed = prompt_a;
    changed.token_ids.back() += 1;
    const auto before_exact = cache.exact_comparisons();
    const auto miss_hash    = cache.plan_match(
        q36::detail::prefix_query(changed, q36::detail::prefix_hash_chain(changed)));
    if (miss_hash || cache.exact_comparisons() != before_exact) {
        std::cerr << "hash-prefilter miss performed an exact comparison\n";
        ++failures;
    }

    q36::PreparedPromptData vision = prompt_a;
    q36::VisionItem item;
    item.modality    = q36::PromptModality::Image;
    item.grid        = {.temporal = 1, .height = 2, .width = 4};
    item.patch_count = 8;
    item.token_spans = {{.begin = 0, .count = 4}};
    item.content_digest.fill(1);
    vision.token_types.assign(4, static_cast<std::uint8_t>(q36::PromptModality::Image));
    vision.vision_items.push_back(item);
    ninfer::runtime::kv_tiers::KVRamCache vision_cache(4ULL << 20);
    if (capture_text_entry(vision_cache, pool, alloc, vision, ctx.copy_stream) != 0) {
        std::cerr << "vision RAM capture failed\n";
        alloc.release();
        return failures + 1;
    }
    ctx.synchronize_all();
    const auto vision_match = vision_cache.plan_match(
        q36::detail::prefix_query(vision, q36::detail::prefix_hash_chain(vision)));
    if (!vision_match) {
        std::cerr << "vision RAM entry did not match itself\n";
        ++failures;
    } else {
        {
            const auto stored = vision_cache.test_identity_bytes(vision_match->entry_id);
            q36::detail::ResidentPrefixIdentity tampered_identity;
            tampered_identity.unpack(stored.data(), stored.size());
            tampered_identity.test_tamper_content_digest(0, 9);
            tampered_identity.pack(stored.data());
        }
        const auto before_tamper = vision_cache.exact_comparisons();
        const auto tampered      = vision_cache.plan_match(
            q36::detail::prefix_query(vision, q36::detail::prefix_hash_chain(vision)));
        if (tampered || vision_cache.exact_comparisons() <= before_tamper) {
            std::cerr << "exact-gate digest tamper did not miss via prefix_matches\n";
            ++failures;
        }
    }

    ninfer::runtime::kv_tiers::KVRamCache two(entry_bytes * 2 + 256);
    if (capture_text_entry(two, pool, alloc, prompt_a, ctx.copy_stream) != 0 ||
        capture_text_entry(two, pool, alloc, prompt_b, ctx.copy_stream) != 0) {
        std::cerr << "two-entry RAM capture failed\n";
        ++failures;
    } else {
        ctx.synchronize_all();
        const auto keep = two.plan_match(q36::detail::prefix_query(prompt_a, chain_a));
        if (!keep) {
            std::cerr << "two-entry cache lost prompt A\n";
            ++failures;
        } else {
            const auto version_before_claim = two.index_version();
            two.claim(keep->entry_id);
            if (two.index_version() == version_before_claim) {
                std::cerr << "claim did not bump the RAM index version\n";
                ++failures;
            }
            if (two.plan_match(q36::detail::prefix_query(prompt_a, chain_a))) {
                std::cerr << "plan_match returned a claimed RAM entry\n";
                ++failures;
            }
            (void)capture_text_entry(two, pool, alloc, prompt_c, ctx.copy_stream);
            ctx.synchronize_all();
            if (two.plan_match(q36::detail::prefix_query(prompt_a, chain_a)) ||
                two.plan_match(q36::detail::prefix_query(prompt_b, chain_b)) ||
                two.snapshot().entry_count != 2) {
                std::cerr << "pinned FIFO eviction removed the claimed entry\n";
                ++failures;
            }
            (void)chain_c;
            two.release(keep->entry_id);
            if (!two.plan_match(q36::detail::prefix_query(prompt_a, chain_a))) {
                std::cerr << "release did not make the claimed entry matchable\n";
                ++failures;
            }
        }
    }

    ninfer::runtime::kv_tiers::KVRamCache fifo(4ULL << 20);
    if (capture_text_entry(fifo, pool, alloc, prompt_a, ctx.copy_stream) != 0 ||
        capture_text_entry(fifo, pool, alloc, prompt_a, ctx.copy_stream) != 0) {
        std::cerr << "duplicate RAM capture failed\n";
        ++failures;
    } else {
        ctx.synchronize_all();
        const auto oldest = fifo.plan_match(q36::detail::prefix_query(prompt_a, chain_a));
        if (!oldest || oldest->reuse_base != prompt_a.token_ids.size()) {
            std::cerr << "duplicate RAM captures did not match the captured frontier\n";
            ++failures;
        }
    }

    auto longer = prompt_a;
    longer.token_ids.push_back(99);
    longer.token_types.push_back(0);
    longer.positions.resize(3 * longer.token_ids.size());
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < longer.token_ids.size(); ++i) {
            longer.positions[static_cast<std::size_t>(axis) * longer.token_ids.size() + i] =
                static_cast<std::int32_t>(i);
        }
    }
    const auto longer_match =
        fifo.plan_match(q36::detail::prefix_query(longer, q36::detail::prefix_hash_chain(longer)));
    if (!longer_match || longer_match->reuse_base != prompt_a.token_ids.size()) {
        std::cerr << "RAM index did not match a longer prompt at the captured frontier\n";
        ++failures;
    }

    ninfer::runtime::kv_tiers::KVRamCache lengths(8ULL << 20);
    if (capture_text_entry(lengths, pool, alloc, prompt_a, ctx.copy_stream) != 0 ||
        capture_text_entry(lengths, pool, alloc, longer, ctx.copy_stream) != 0) {
        std::cerr << "different-length RAM capture failed\n";
        ++failures;
    } else {
        const auto longest = lengths.plan_match(
            q36::detail::prefix_query(longer, q36::detail::prefix_hash_chain(longer)));
        if (!longest || longest->reuse_base != longer.token_ids.size()) {
            std::cerr << "RAM index did not prefer the longer captured frontier\n";
            ++failures;
        }
    }

    auto checkpoint_prompt = text_prompt({10, 11, 12, 13});
    ninfer::runtime::kv_tiers::KVRamCache checkpoint(8ULL << 20);
    if (capture_text_entry(checkpoint, pool, alloc, checkpoint_prompt, ctx.copy_stream, 2) != 0) {
        std::cerr << "checkpoint RAM capture failed\n";
        ++failures;
    } else {
        const auto short_prompt = text_prompt({10, 11});
        const auto restored     = checkpoint.plan_match(
            q36::detail::prefix_query(short_prompt, q36::detail::prefix_hash_chain(short_prompt)));
        if (!restored || restored->reuse_base != 2 ||
            restored->reuse != ninfer::PrefixReusePath::RestoreTurnCheckpoint) {
            std::cerr << "RAM index did not match the rewrite checkpoint prefix\n";
            ++failures;
        }
    }

    ninfer::runtime::kv_tiers::KVRamCache tight(entry_bytes + 256);
    if (capture_text_entry(tight, pool, alloc, prompt_a, ctx.copy_stream) != 0) {
        std::cerr << "tight FIFO first capture failed\n";
        ++failures;
    } else {
        ctx.synchronize_all();
        const auto evictions_before = tight.snapshot().evictions;
        if (capture_text_entry(tight, pool, alloc, prompt_b, ctx.copy_stream) != 0) {
            std::cerr << "tight FIFO second capture failed\n";
            ++failures;
        } else {
            ctx.synchronize_all();
            if (tight.plan_match(q36::detail::prefix_query(prompt_a, chain_a)) ||
                !tight.plan_match(q36::detail::prefix_query(prompt_b, chain_b)) ||
                tight.snapshot().evictions <= evictions_before) {
                std::cerr << "unpinned FIFO eviction did not drop the oldest entry\n";
                ++failures;
            }
        }
    }

    alloc.release();
    return failures;
}

int test_unpack_consume_and_drop(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    int failures  = 0;
    auto source   = pool.reserve(2);
    source.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, source, 13);
    ctx.synchronize_all();

    const auto prompt = text_prompt({40, 41, 42, 43});
    ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
    if (capture_text_entry(cache, pool, source, prompt, ctx.copy_stream) != 0) {
        std::cerr << "unpack-consume capture failed\n";
        source.release();
        return 1;
    }
    // Harvest bills only completed copies.
    ctx.synchronize_all();
    const auto saved = cache.harvest_copy_seconds();
    if (saved.save < 0.0 || saved.load != 0.0 || cache.snapshot().save_seconds != saved.save) {
        std::cerr << "capture copy elapsed was not harvested as save\n";
        source.release();
        return 1;
    }
    source.release();

    const auto match =
        cache.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        std::cerr << "unpack-consume capture did not index\n";
        return 1;
    }

    auto full = pool.reserve(2);
    full.materialize_pages(2, ctx.stream);
    ninfer::runtime::kv_tiers::RamRestoreTarget full_target;
    full_target.text           = &full;
    full_target.text_pool      = &pool;
    full_target.text_dst_pages = 2;
    full_target.stream         = ctx.copy_stream;
    cache.claim(match->entry_id);
    (void)cache.unpack_device(match->entry_id, full_target);
    ctx.synchronize_all();
    const auto loaded = cache.harvest_copy_seconds();
    if (loaded.save != 0.0 || loaded.load < 0.0 || cache.snapshot().load_seconds != loaded.load) {
        std::cerr << "restore copy elapsed was not harvested as load\n";
        ++failures;
    }
    // A read-only restore can release its claim and leave the original available for a later
    // consuming continuation. Mutating the destination must not change the stored image.
    cache.release(match->entry_id);
    const auto released =
        cache.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!released || released->entry_id != match->entry_id ||
        released->reuse_base != match->reuse_base || cache.snapshot().entry_count != 1) {
        std::cerr << "release after restore did not preserve the original RAM entry\n";
        ++failures;
    }
    failures += expect_logical_pages(pool, full, 13, "released restore");
    fill_logical_pages(pool, full, 91);
    ctx.synchronize_all();
    cache.claim(match->entry_id);
    (void)cache.unpack_device(match->entry_id, full_target);
    ctx.synchronize_all();
    cache.release_restored(match->entry_id);
    if (cache.snapshot().restores != 1 || !cache.plan_match(q36::detail::prefix_query(
                                              prompt, q36::detail::prefix_hash_chain(prompt)))) {
        std::cerr << "successful fork read was not counted or consumed its source\n";
        ++failures;
    }
    cache.claim(match->entry_id);
    (void)cache.unpack_device(match->entry_id, full_target);
    ctx.synchronize_all();
    cache.consume(match->entry_id);
    if (cache.snapshot().entry_count != 0 || cache.snapshot().restores != 2 ||
        cache.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
        std::cerr << "consume did not drop the RAM entry from the index\n";
        ++failures;
    }
    failures += expect_logical_pages(pool, full, 13, "unpack then consume");
    full.release();

    auto again = pool.reserve(2);
    again.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, again, 14);
    ctx.synchronize_all();
    ninfer::runtime::kv_tiers::KVRamCache prefix_cache(8ULL << 20);
    if (capture_text_entry(prefix_cache, pool, again, prompt, ctx.copy_stream) != 0) {
        std::cerr << "prefix-unpack capture failed\n";
        again.release();
        return failures + 1;
    }
    again.release();
    const auto prefix_match = prefix_cache.plan_match(
        q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!prefix_match) {
        std::cerr << "prefix-unpack capture did not index\n";
        return failures + 1;
    }
    auto prefix_dest = pool.reserve(2);
    prefix_dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::RamRestoreTarget prefix_target;
    prefix_target.text           = &prefix_dest;
    prefix_target.text_pool      = &pool;
    prefix_target.text_dst_pages = 1;
    prefix_target.stream         = ctx.copy_stream;
    prefix_cache.claim(prefix_match->entry_id);
    (void)prefix_cache.unpack_device(prefix_match->entry_id, prefix_target);
    prefix_cache.consume(prefix_match->entry_id);
    failures += expect_logical_pages(pool, prefix_dest, 14, "checkpoint-sized unpack prefix");
    prefix_dest.release();

    ninfer::runtime::kv_tiers::KVRamCache tiny(256);
    auto tiny_source = pool.reserve(2);
    tiny_source.materialize_pages(2, ctx.stream);
    const auto drops_before = tiny.snapshot().drops;
    if (capture_text_entry(tiny, pool, tiny_source, prompt, ctx.copy_stream) == 0 ||
        tiny.snapshot().drops <= drops_before || tiny.snapshot().entry_count != 0) {
        std::cerr << "over-capacity capture did not drop\n";
        ++failures;
    }
    tiny_source.release();
    return failures;
}

int expect_logical_page(ninfer::PagedKVPool& pool, const ninfer::PagedKVAllocation& allocation,
                        std::size_t logical_index, unsigned char seed, const char* label) {
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto pages = allocation.page_ids();
    if (logical_index >= pages.size()) {
        std::cerr << label << " logical page index out of range\n";
        return 1;
    }
    for (std::size_t plane = 0; plane < pool.plane_count(); ++plane) {
        const ninfer::Tensor& tensor = pool.plane(plane);
        std::vector<unsigned char> host(static_cast<std::size_t>(tensor.nb[3]));
        const std::size_t begin = static_cast<std::size_t>(pages[logical_index] * tensor.nb[3]);
        CUDA_CHECK(cudaMemcpy(host.data(), static_cast<const unsigned char*>(tensor.data) + begin,
                              host.size(), cudaMemcpyDeviceToHost));
        const unsigned char value = static_cast<unsigned char>(
            seed + plane * 17U + static_cast<unsigned>(logical_index) + 1U);
        for (std::int64_t byte = 0; byte < tensor.nb[3]; ++byte) {
            if (host[static_cast<std::size_t>(byte)] != value) {
                std::cerr << label << " logical page " << logical_index << " plane " << plane
                          << " mismatch\n";
                return 1;
            }
        }
    }
    return 0;
}

int test_frontier_beats_checkpoint(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto alloc    = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    const auto prompt = text_prompt({10, 11, 12, 13});
    ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
    if (capture_text_entry(cache, pool, alloc, prompt, ctx.copy_stream, 2) != 0) {
        alloc.release();
        return fail("frontier-beats-checkpoint capture failed");
    }
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    alloc.release();
    if (!match || match->reuse != ninfer::PrefixReusePath::AppendAtFrontier ||
        match->reuse_base != prompt.token_ids.size()) {
        std::cerr << "frontier match lost to the shorter checkpoint\n";
        return 1;
    }
    return 0;
}

int test_asymmetric_fifo(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36       = ninfer::targets::qwen3_6;
    const auto prompt_a = text_prompt({10, 11, 12, 13});
    const auto prompt_b = text_prompt({20, 21, 22, 23});
    const auto prompt_c = text_prompt({30, 31, 32, 33});
    auto small          = pool.reserve(1);
    small.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::KVRamCache probe(8ULL << 20);
    if (capture_text_entry(probe, pool, small, prompt_a, ctx.copy_stream) != 0) {
        small.release();
        return fail("asymmetric FIFO probe capture failed");
    }
    ctx.synchronize_all();
    const std::size_t small_bytes = probe.snapshot().used_bytes;
    auto large                    = pool.reserve(2);
    large.materialize_pages(2, ctx.stream);
    ninfer::runtime::kv_tiers::KVRamCache large_probe(8ULL << 20);
    if (capture_text_entry(large_probe, pool, large, prompt_c, ctx.copy_stream) != 0) {
        small.release();
        large.release();
        return fail("asymmetric FIFO large probe capture failed");
    }
    ctx.synchronize_all();
    const std::size_t large_bytes = large_probe.snapshot().used_bytes;
    if (large_bytes <= small_bytes) {
        small.release();
        large.release();
        return fail("two-page capture was not larger than one-page capture");
    }
    ninfer::runtime::kv_tiers::KVRamCache cache(small_bytes * 2 + 256);
    if (capture_text_entry(cache, pool, small, prompt_a, ctx.copy_stream) != 0 ||
        capture_text_entry(cache, pool, small, prompt_b, ctx.copy_stream) != 0) {
        small.release();
        large.release();
        return fail("asymmetric FIFO small captures failed");
    }
    ctx.synchronize_all();
    const auto evictions_before = cache.snapshot().evictions;
    const auto drops_before     = cache.snapshot().drops;
    if (capture_text_entry(cache, pool, large, prompt_c, ctx.copy_stream) != 0) {
        small.release();
        large.release();
        return fail("asymmetric FIFO large capture failed");
    }
    ctx.synchronize_all();
    int failures = 0;
    if (cache.snapshot().evictions < evictions_before + 2 ||
        cache.snapshot().drops != drops_before || cache.snapshot().entry_count != 1 ||
        cache.plan_match(
            q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a))) ||
        cache.plan_match(
            q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b))) ||
        !cache.plan_match(
            q36::detail::prefix_query(prompt_c, q36::detail::prefix_hash_chain(prompt_c)))) {
        std::cerr << "asymmetric FIFO did not evict both small entries: evictions="
                  << cache.snapshot().evictions - evictions_before
                  << " drops=" << cache.snapshot().drops - drops_before
                  << " entries=" << cache.snapshot().entry_count << '\n';
        ++failures;
    }
    small.release();
    large.release();
    return failures;
}

int test_fifo_consume_middle(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36       = ninfer::targets::qwen3_6;
    const auto prompt_a = text_prompt({10, 11, 12, 13});
    const auto prompt_b = text_prompt({20, 21, 22, 23});
    const auto prompt_c = text_prompt({30, 31, 32, 33});
    auto alloc          = pool.reserve(1);
    alloc.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
    if (capture_text_entry(cache, pool, alloc, prompt_a, ctx.copy_stream) != 0) {
        alloc.release();
        return fail("FIFO middle first capture failed");
    }
    ctx.synchronize_all();
    const std::size_t bytes_a = cache.snapshot().used_bytes;
    if (capture_text_entry(cache, pool, alloc, prompt_b, ctx.copy_stream) != 0) {
        alloc.release();
        return fail("FIFO middle second capture failed");
    }
    ctx.synchronize_all();
    const std::size_t bytes_ab = cache.snapshot().used_bytes;
    if (capture_text_entry(cache, pool, alloc, prompt_c, ctx.copy_stream) != 0) {
        alloc.release();
        return fail("FIFO middle third capture failed");
    }
    ctx.synchronize_all();
    const std::size_t bytes_abc = cache.snapshot().used_bytes;
    const std::size_t bytes_c   = bytes_abc - bytes_ab;
    const auto match_b          = cache.plan_match(
        q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
    if (!match_b) {
        alloc.release();
        return fail("FIFO middle did not match B");
    }
    cache.claim(match_b->entry_id);
    cache.consume(match_b->entry_id);
    int failures = 0;
    if (cache.plan_match(
            q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b))) ||
        !cache.plan_match(
            q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a))) ||
        !cache.plan_match(
            q36::detail::prefix_query(prompt_c, q36::detail::prefix_hash_chain(prompt_c))) ||
        cache.snapshot().entry_count != 2 || cache.snapshot().restores != 1 ||
        cache.snapshot().used_bytes != bytes_a + bytes_c) {
        std::cerr << "FIFO consume did not drop the middle host resident: entries="
                  << cache.snapshot().entry_count << " used=" << cache.snapshot().used_bytes
                  << " expected=" << bytes_a + bytes_c << '\n';
        ++failures;
    }
    alloc.release();
    return failures;
}

int test_fifo_evict_after_middle_consume(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36       = ninfer::targets::qwen3_6;
    const auto prompt_a = text_prompt({10, 11, 12, 13});
    const auto prompt_b = text_prompt({20, 21, 22, 23});
    const auto prompt_c = text_prompt({30, 31, 32, 33});
    const auto prompt_d = text_prompt({40, 41, 42, 43});
    auto small          = pool.reserve(1);
    small.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::KVRamCache probe(8ULL << 20);
    if (capture_text_entry(probe, pool, small, prompt_a, ctx.copy_stream) != 0) {
        small.release();
        return fail("FIFO hole probe capture failed");
    }
    ctx.synchronize_all();
    const std::size_t small_bytes = probe.snapshot().used_bytes;
    auto large                    = pool.reserve(2);
    large.materialize_pages(2, ctx.stream);
    ninfer::runtime::kv_tiers::KVRamCache large_probe(8ULL << 20);
    if (capture_text_entry(large_probe, pool, large, prompt_d, ctx.copy_stream) != 0) {
        small.release();
        large.release();
        return fail("FIFO hole large probe capture failed");
    }
    ctx.synchronize_all();
    const std::size_t large_bytes = large_probe.snapshot().used_bytes;
    if (large_bytes <= small_bytes || large_bytes > small_bytes * 2) {
        small.release();
        large.release();
        return fail("FIFO hole large capture does not force exactly one eviction after a hole");
    }
    ninfer::runtime::kv_tiers::KVRamCache cache(small_bytes * 3 + 256);
    if (capture_text_entry(cache, pool, small, prompt_a, ctx.copy_stream) != 0 ||
        capture_text_entry(cache, pool, small, prompt_b, ctx.copy_stream) != 0 ||
        capture_text_entry(cache, pool, small, prompt_c, ctx.copy_stream) != 0) {
        small.release();
        large.release();
        return fail("FIFO hole small captures failed");
    }
    ctx.synchronize_all();
    const auto match_b = cache.plan_match(
        q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
    if (!match_b) {
        small.release();
        large.release();
        return fail("FIFO hole did not match B");
    }
    cache.claim(match_b->entry_id);
    cache.consume(match_b->entry_id);
    const auto evictions_before = cache.snapshot().evictions;
    const auto drops_before     = cache.snapshot().drops;
    if (capture_text_entry(cache, pool, large, prompt_d, ctx.copy_stream) != 0) {
        small.release();
        large.release();
        return fail("FIFO hole large capture failed");
    }
    ctx.synchronize_all();
    int failures = 0;
    if (cache.snapshot().evictions != evictions_before + 1 ||
        cache.snapshot().drops != drops_before || cache.snapshot().entry_count != 2 ||
        cache.plan_match(
            q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a))) ||
        cache.plan_match(
            q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b))) ||
        !cache.plan_match(
            q36::detail::prefix_query(prompt_c, q36::detail::prefix_hash_chain(prompt_c))) ||
        !cache.plan_match(
            q36::detail::prefix_query(prompt_d, q36::detail::prefix_hash_chain(prompt_d)))) {
        std::cerr << "FIFO hole did not evict the oldest remaining resident: evictions="
                  << cache.snapshot().evictions - evictions_before
                  << " drops=" << cache.snapshot().drops - drops_before
                  << " entries=" << cache.snapshot().entry_count << '\n';
        ++failures;
    }
    small.release();
    large.release();
    return failures;
}

int test_prefix_unpack_preserves_tail(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto source   = pool.reserve(2);
    source.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, source, 31);
    ctx.synchronize_all();
    const auto prompt = text_prompt({40, 41, 42, 43});
    ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
    if (capture_text_entry(cache, pool, source, prompt, ctx.copy_stream) != 0) {
        source.release();
        return fail("prefix-tail capture failed");
    }
    ctx.synchronize_all();
    source.release();
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) { return fail("prefix-tail capture did not index"); }
    auto dest = pool.reserve(2);
    dest.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, dest, 99);
    ctx.synchronize_all();
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    cache.claim(match->entry_id);
    (void)cache.unpack_device(match->entry_id, target);
    cache.consume(match->entry_id);
    ctx.synchronize_all();
    int failures = 0;
    failures += expect_logical_page(pool, dest, 0, 31, "prefix unpack page 0");
    failures += expect_logical_page(pool, dest, 1, 99, "prefix unpack must not write dest page 1");
    dest.release();
    return failures;
}

int test_consume_reaps_for_next_capture(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto source   = pool.reserve(2);
    source.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, source, 61);
    const auto prompt_a = text_prompt({60, 61, 62, 63});
    const auto prompt_b = text_prompt({70, 71, 72, 73});
    ninfer::runtime::kv_tiers::KVRamCache probe(8ULL << 20);
    if (capture_text_entry(probe, pool, source, prompt_a, ctx.copy_stream) != 0) {
        source.release();
        return fail("consume-reap probe capture failed");
    }
    ctx.synchronize_all();
    const std::size_t entry_bytes = probe.snapshot().used_bytes;
    ninfer::runtime::kv_tiers::KVRamCache cache(entry_bytes + 256);
    if (capture_text_entry(cache, pool, source, prompt_a, ctx.copy_stream) != 0) {
        source.release();
        return fail("consume-reap first capture failed");
    }
    const auto match = cache.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    if (!match) {
        source.release();
        return fail("consume-reap first capture did not index");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(2, ctx.stream);
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 2;
    target.stream         = ctx.copy_stream;
    cache.claim(match->entry_id);
    (void)cache.unpack_device(match->entry_id, target);
    cache.consume(match->entry_id);
    const auto drops_before     = cache.snapshot().drops;
    const auto evictions_before = cache.snapshot().evictions;
    if (capture_text_entry(cache, pool, source, prompt_b, ctx.copy_stream) != 0) {
        source.release();
        dest.release();
        return fail("consume-reap second capture failed");
    }
    int failures = 0;
    if (cache.snapshot().drops != drops_before || cache.snapshot().evictions != evictions_before ||
        cache.snapshot().entry_count != 1 ||
        cache.plan_match(
            q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a))) ||
        !cache.plan_match(
            q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)))) {
        std::cerr << "consume did not return host budget to the next capture\n";
        ++failures;
    }
    ctx.synchronize_all();
    failures += expect_logical_pages(pool, dest, 61, "consume-reap dest after next capture");
    source.release();
    dest.release();
    return failures;
}

int test_copies_ready_query(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    ninfer::runtime::kv_tiers::KVRamCache empty(8ULL << 20);
    if (!empty.copies_ready(0) || !empty.copies_ready(1)) {
        return fail("missing RAM entry copies_ready should be true");
    }
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    ctx.synchronize_all();
    const auto prompt = text_prompt({70, 71, 72, 73});
    ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
    if (capture_text_entry(cache, pool, alloc, prompt, ctx.copy_stream) != 0) {
        alloc.release();
        return fail("copies_ready capture failed");
    }
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("copies_ready capture did not match");
    }
    ctx.synchronize_all();
    int failures = 0;
    if (!cache.copies_ready(match->entry_id)) {
        std::cerr << "captured RAM entry copies_ready was false after synchronize_all\n";
        ++failures;
    }
    cache.claim(match->entry_id);
    cache.consume(match->entry_id);
    if (!cache.copies_ready(match->entry_id)) {
        std::cerr << "retired RAM entry copies_ready should be true\n";
        ++failures;
    }
    alloc.release();
    return failures;
}

int test_copy_compute_stream_overlap(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto source   = pool.reserve(2);
    source.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, source, 77);
    CUDA_CHECK(cudaDeviceSynchronize());

    constexpr std::size_t kBulkBytes = 256;
    ninfer::DeviceBuffer bulk(kBulkBytes);
    bulk.fill(0x5a);
    ninfer::Tensor hidden(bulk.p, ninfer::DType::U8, {static_cast<std::int32_t>(kBulkBytes)});

    const auto prompt                = text_prompt({70, 71, 72, 73});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);
    ninfer::runtime::kv_tiers::RamCaptureSource cap;
    cap.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
    cap.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    cap.text_kv_valid      = cap.execution_frontier;
    cap.tail_hidden_valid  = true;
    cap.ledger             = retained.token_ids;
    cap.identity           = &identity;
    cap.hash_f = q36::detail::prefix_hash_at(retained.token_ids, identity, cap.execution_frontier);
    cap.text   = &source;
    cap.text_pool   = &pool;
    cap.tail_hidden = &hidden;
    cap.stream      = ctx.copy_stream;

    ninfer::DeviceBuffer scratch(256);
    cudaEvent_t compute_done{};
    CUDA_CHECK(cudaEventCreate(&compute_done));
    ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
    StreamCopyGate capture_gate;
    capture_gate.arm(cache);
    if (!capture_or_evict(cache, cap)) {
        source.release();
        return fail("copy/compute overlap capture failed");
    }
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        source.release();
        return fail("copy/compute overlap capture did not index");
    }

    CUDA_CHECK(cudaMemsetAsync(scratch.p, 0, 1, ctx.stream));
    CUDA_CHECK(cudaEventRecord(compute_done, ctx.stream));
    CUDA_CHECK(cudaEventSynchronize(compute_done));
    if (cache.copies_ready(match->entry_id)) {
        CUDA_CHECK(cudaEventDestroy(compute_done));
        source.release();
        return fail("capture D2H was drained by a compute-only wait; copies are on device.stream");
    }
    CUDA_CHECK(cudaEventDestroy(compute_done));

    bool full_reserve_rejected = false;
    try {
        auto extra = pool.reserve(static_cast<std::uint32_t>(pool.page_group_count()));
        extra.release();
    } catch (const std::bad_alloc&) { full_reserve_rejected = true; }
    if (!full_reserve_rejected) {
        source.release();
        return fail("in-flight capture still allowed a full-pool reserve");
    }

    capture_gate.release();
    ctx.synchronize_all();
    if (!cache.copies_ready(match->entry_id)) {
        source.release();
        return fail("capture copies_ready stayed false after synchronize_all");
    }
    source.release();

    auto dest = pool.reserve(2);
    dest.materialize_pages(2, ctx.stream);
    ninfer::DeviceBuffer hidden_out(kBulkBytes);
    ninfer::Tensor hidden_out_t(hidden_out.p, ninfer::DType::U8,
                                {static_cast<std::int32_t>(kBulkBytes)});
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 2;
    target.tail_hidden    = &hidden_out_t;
    target.stream         = ctx.copy_stream;
    cache.claim(match->entry_id);
    CUDA_CHECK(cudaEventCreate(&compute_done));
    StreamCopyGate restore_gate;
    restore_gate.arm(cache);
    (void)cache.unpack_device(match->entry_id, target);

    CUDA_CHECK(cudaMemsetAsync(scratch.p, 1, 1, ctx.stream));
    CUDA_CHECK(cudaEventRecord(compute_done, ctx.stream));
    CUDA_CHECK(cudaEventSynchronize(compute_done));
    CUDA_CHECK(cudaEventDestroy(compute_done));
    if (cache.copies_ready(match->entry_id)) {
        dest.release();
        return fail("restore H2D was drained by a compute-only wait; copies are on device.stream");
    }
    restore_gate.release();
    ctx.synchronize_all();
    cache.consume(match->entry_id);
    const int failures = expect_logical_pages(pool, dest, 77, "copy/compute overlap restore KV");
    dest.release();
    return failures;
}

int test_unpack_without_harvest_keeps_save_and_load(ninfer::DeviceContext& ctx,
                                                    ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto source   = pool.reserve(2);
    source.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, source, 33);
    constexpr std::size_t kBulkBytes = 32ULL << 20;
    ninfer::DeviceBuffer bulk(kBulkBytes);
    bulk.fill(0x3c);
    ninfer::Tensor hidden(bulk.p, ninfer::DType::U8, {static_cast<std::int32_t>(kBulkBytes)});
    const auto prompt = text_prompt({33, 34, 35, 36});
    ninfer::runtime::kv_tiers::KVRamCache cache(64ULL << 20);
    ninfer::DeviceBuffer scratch(256);
    cudaEvent_t compute_done{};
    CUDA_CHECK(cudaEventCreate(&compute_done));
    StreamCopyGate capture_gate;
    capture_gate.arm(cache);
    if (capture_with_hidden(cache, pool, source, prompt, hidden, ctx.copy_stream) != 0) {
        source.release();
        return fail("save/load harvest capture failed");
    }
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        source.release();
        return fail("save/load harvest capture did not index");
    }
    CUDA_CHECK(cudaMemsetAsync(scratch.p, 0, 1, ctx.stream));
    CUDA_CHECK(cudaEventRecord(compute_done, ctx.stream));
    CUDA_CHECK(cudaEventSynchronize(compute_done));
    if (cache.pending_copies_ready()) {
        capture_gate.release();
        CUDA_CHECK(cudaEventDestroy(compute_done));
        source.release();
        return fail("pending_copies_ready was true during in-flight capture D2H");
    }
    capture_gate.release();
    CUDA_CHECK(cudaEventDestroy(compute_done));
    source.release();
    auto dest = pool.reserve(2);
    dest.materialize_pages(2, ctx.stream);
    ninfer::DeviceBuffer hidden_out(kBulkBytes);
    ninfer::Tensor hidden_out_t(hidden_out.p, ninfer::DType::U8,
                                {static_cast<std::int32_t>(kBulkBytes)});
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 2;
    target.tail_hidden    = &hidden_out_t;
    target.stream         = ctx.copy_stream;
    cache.claim(match->entry_id);
    (void)cache.unpack_device(match->entry_id, target);
    ctx.synchronize_all();
    const auto copies = cache.harvest_copy_seconds();
    int failures      = 0;
    // No request harvested the capture before the restore re-timed the record: its D2H counts
    // in the lifetime save total, not as this harvest's save and never as load.
    const auto totals = cache.snapshot();
    if (copies.save != 0.0 || totals.save_seconds <= 0.0 || totals.load_seconds != copies.load) {
        std::cerr << "unpack without prior harvest misbilled the capture D2H, save=" << copies.save
                  << " load=" << copies.load << " lifetime save=" << totals.save_seconds << '\n';
        ++failures;
    }
    if (copies.load <= 0.0) {
        std::cerr << "unpack without prior harvest dropped H2D load timing, save=" << copies.save
                  << " load=" << copies.load << '\n';
        ++failures;
    }
    cache.consume(match->entry_id);
    ctx.synchronize_all();
    failures += expect_logical_pages(pool, dest, 33, "unpack without prior harvest");
    dest.release();
    return failures;
}

int test_consume_without_harvest_clears_pending(ninfer::DeviceContext& ctx,
                                                ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto source   = pool.reserve(2);
    source.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, source, 34);
    constexpr std::size_t kBulkBytes = 32ULL << 20;
    ninfer::DeviceBuffer bulk(kBulkBytes);
    bulk.fill(0x4d);
    ninfer::Tensor hidden(bulk.p, ninfer::DType::U8, {static_cast<std::int32_t>(kBulkBytes)});
    const auto prompt = text_prompt({44, 45, 46, 47});
    ninfer::runtime::kv_tiers::KVRamCache cache(64ULL << 20);
    if (capture_with_hidden(cache, pool, source, prompt, hidden, ctx.copy_stream) != 0) {
        source.release();
        return fail("consume-pending capture failed");
    }
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        source.release();
        return fail("consume-pending capture did not index");
    }
    cache.claim(match->entry_id);
    cache.consume(match->entry_id);
    source.release();
    if (cache.test_pending_copy_count() != 0) {
        return fail("consume left a ghost id in pending_save_ids_ or pending_load_id_");
    }
    if (!cache.pending_copies_ready()) {
        return fail("consume left pending copies unready after retiring the entry");
    }
    // The retired block's unharvested D2H joins the lifetime save total once the copy has
    // landed; no later harvest bills it to an unrelated request.
    ctx.synchronize_all();
    const auto copies = cache.harvest_copy_seconds();
    if (copies.save != 0.0 || copies.load != 0.0) {
        std::cerr << "consume without harvest billed an unharvested D2H, save=" << copies.save
                  << " load=" << copies.load << '\n';
        return 1;
    }
    if (cache.snapshot().save_seconds <= 0.0 || cache.snapshot().entry_count != 0) {
        return fail("consume without harvest left stale snapshot save/entry accounting");
    }
    return 0;
}

int test_consume_after_unpack_folds_load(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto source   = pool.reserve(2);
    source.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, source, 35);
    constexpr std::size_t kBulkBytes = 32ULL << 20;
    ninfer::DeviceBuffer bulk(kBulkBytes);
    bulk.fill(0x5e);
    ninfer::Tensor hidden(bulk.p, ninfer::DType::U8, {static_cast<std::int32_t>(kBulkBytes)});
    const auto prompt = text_prompt({55, 56, 57, 58});
    ninfer::runtime::kv_tiers::KVRamCache cache(64ULL << 20);
    if (capture_with_hidden(cache, pool, source, prompt, hidden, ctx.copy_stream) != 0) {
        source.release();
        return fail("consume-after-unpack capture failed");
    }
    ctx.synchronize_all();
    const auto saved = cache.harvest_copy_seconds();
    if (saved.save <= 0.0) {
        source.release();
        return fail("consume-after-unpack capture save was not harvested");
    }
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        source.release();
        return fail("consume-after-unpack capture did not index");
    }
    source.release();
    auto dest = pool.reserve(2);
    dest.materialize_pages(2, ctx.stream);
    ninfer::DeviceBuffer hidden_out(kBulkBytes);
    ninfer::Tensor hidden_out_t(hidden_out.p, ninfer::DType::U8,
                                {static_cast<std::int32_t>(kBulkBytes)});
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 2;
    target.tail_hidden    = &hidden_out_t;
    target.stream         = ctx.copy_stream;
    cache.claim(match->entry_id);
    (void)cache.unpack_device(match->entry_id, target);
    cache.consume(match->entry_id);
    if (cache.test_pending_copy_count() != 0) {
        dest.release();
        return fail("consume after unpack left a ghost pending copy id");
    }
    ctx.synchronize_all();
    const auto loaded = cache.harvest_copy_seconds();
    int failures      = 0;
    if (loaded.save != 0.0 || loaded.load != 0.0 || cache.snapshot().load_seconds <= 0.0 ||
        cache.snapshot().save_seconds != saved.save) {
        std::cerr << "consume after unpack did not fold H2D into the lifetime load, save="
                  << loaded.save << " load=" << loaded.load
                  << " lifetime load=" << cache.snapshot().load_seconds << '\n';
        ++failures;
    }
    failures += expect_logical_pages(pool, dest, 35, "consume after unpack");
    dest.release();
    return failures;
}

template <typename Pred>
bool wait_pred(Pred pred, std::chrono::milliseconds limit) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!pred() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return pred();
}

// Two restores in one round each own an in-flight H2D. Consuming the first
// must account its copy as a load, not orphan it as save time.
int test_two_pending_loads_fold_as_loads(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36                    = ninfer::targets::qwen3_6;
    constexpr std::size_t kBulkBytes = 8ULL << 20;
    ninfer::DeviceBuffer bulk(kBulkBytes);
    bulk.fill(0x3c);
    ninfer::Tensor hidden(bulk.p, ninfer::DType::U8, {static_cast<std::int32_t>(kBulkBytes)});
    ninfer::runtime::kv_tiers::KVRamCache cache(64ULL << 20);
    const auto prompt_a = text_prompt({71, 72, 73, 74});
    const auto prompt_b = text_prompt({81, 82, 83, 84});
    for (const auto* prompt : {&prompt_a, &prompt_b}) {
        auto source = pool.reserve(2);
        source.materialize_pages(2, ctx.stream);
        fill_logical_pages(pool, source, 36);
        const int rc = capture_with_hidden(cache, pool, source, *prompt, hidden, ctx.copy_stream);
        ctx.synchronize_all();
        source.release();
        if (rc != 0) { return fail("two-load capture failed"); }
    }
    const double saved = cache.harvest_copy_seconds().save;
    const auto match_a = cache.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    const auto match_b = cache.plan_match(
        q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
    if (!match_a || !match_b) { return fail("two-load captures did not index"); }
    auto dest_a = pool.reserve(2);
    auto dest_b = pool.reserve(2);
    dest_a.materialize_pages(2, ctx.stream);
    dest_b.materialize_pages(2, ctx.stream);
    ninfer::DeviceBuffer out_a(kBulkBytes);
    ninfer::DeviceBuffer out_b(kBulkBytes);
    ninfer::Tensor out_a_t(out_a.p, ninfer::DType::U8, {static_cast<std::int32_t>(kBulkBytes)});
    ninfer::Tensor out_b_t(out_b.p, ninfer::DType::U8, {static_cast<std::int32_t>(kBulkBytes)});
    const auto restore = [&](std::uint64_t id, ninfer::PagedKVAllocation& dest,
                             ninfer::Tensor& out) {
        ninfer::runtime::kv_tiers::RamRestoreTarget target;
        target.text           = &dest;
        target.text_pool      = &pool;
        target.text_dst_pages = 2;
        target.tail_hidden    = &out;
        target.stream         = ctx.copy_stream;
        cache.claim(id);
        (void)cache.unpack_device(id, target);
    };
    restore(match_a->entry_id, dest_a, out_a_t);
    restore(match_b->entry_id, dest_b, out_b_t);
    cache.consume(match_a->entry_id);
    cache.consume(match_b->entry_id);
    ctx.synchronize_all();
    (void)cache.harvest_copy_seconds();
    const auto totals = cache.snapshot();
    dest_a.release();
    dest_b.release();
    if (totals.save_seconds != saved || totals.load_seconds <= 0.0) {
        std::cerr << "two pending loads lifetime save=" << totals.save_seconds << " (captures "
                  << saved << ") load=" << totals.load_seconds << '\n';
        return fail("a second restore orphaned the first restore's load as save time");
    }
    return 0;
}

// A stream-ordered wait must order the consumer stream without blocking the host.
int test_stream_wait_does_not_block_host(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    ninfer::runtime::kv_tiers::KVRamCache cache(64ULL << 20);
    auto source = pool.reserve(2);
    source.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, source, 91);
    ninfer::DeviceBuffer bulk(1ULL << 20);
    bulk.fill(0x5c);
    ninfer::Tensor hidden(bulk.p, ninfer::DType::U8, {1 << 20});
    int failures = 0;
    {
        ninfer::test::StreamCopyGate gate;
        gate.arm(cache);
        if (capture_with_hidden(cache, pool, source, text_prompt({91, 92, 93}), hidden,
                                ctx.copy_stream) != 0) {
            gate.release();
            ctx.synchronize_all();
            source.release();
            return fail("stream-wait capture failed");
        }
        std::atomic<bool> returned{false};
        std::thread waiter([&] {
            cache.wait_pending_copies_on_stream(ctx.stream);
            returned.store(true);
        });
        // The copy stays gated until after the check: a host wait never returns in time.
        const bool prompt = wait_pred([&] { return returned.load(); }, std::chrono::seconds(10));
        gate.release();
        waiter.join();
        if (!prompt) {
            failures += fail("stream-ordered RAM wait blocked the host on a gated copy");
        }
    }
    ctx.synchronize_all();
    source.release();
    return failures;
}

// A restore that fails validation after enqueueing H2D reads must still fence
// the record; otherwise its host block looks idle while a copy reads it.
int test_failed_unpack_fences_enqueued_reads(ninfer::DeviceContext& ctx,
                                             ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    ninfer::runtime::kv_tiers::KVRamCache cache(64ULL << 20);
    const auto prompt = text_prompt({101, 102, 103, 104});
    {
        auto source = pool.reserve(2);
        source.materialize_pages(2, ctx.stream);
        fill_logical_pages(pool, source, 101);
        ninfer::DeviceBuffer bulk(1ULL << 20);
        bulk.fill(0x6d);
        ninfer::Tensor hidden(bulk.p, ninfer::DType::U8, {1 << 20});
        const int rc = capture_with_hidden(cache, pool, source, prompt, hidden, ctx.copy_stream);
        ctx.synchronize_all();
        source.release();
        if (rc != 0) { return fail("failed-unpack capture failed"); }
    }
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) { return fail("failed-unpack capture did not index"); }
    auto dest = pool.reserve(2);
    dest.materialize_pages(2, ctx.stream);
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 2;
    target.stream         = ctx.copy_stream;
    // A context-checkpoint restore naming a frontier with no stored head fails
    // after the text pages are already enqueued.
    target.reuse      = ninfer::PrefixReusePath::RestoreContextCheckpoint;
    target.reuse_base = 3;
    cache.claim(match->entry_id);
    int failures = 0;
    {
        ninfer::test::StreamCopyGate gate;
        gate.arm(cache);
        bool threw = false;
        try {
            (void)cache.unpack_device(match->entry_id, target);
        } catch (const std::logic_error&) { threw = true; }
        if (!threw) {
            failures += fail("failed-unpack fixture did not reject the missing head");
        } else if (cache.copies_ready(match->entry_id)) {
            failures += fail("a failed restore left its enqueued H2D reads unfenced");
        }
        gate.release();
    }
    ctx.synchronize_all();
    cache.release(match->entry_id);
    dest.release();
    return failures;
}

int test_event_overlap_unpack(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto source   = pool.reserve(2);
    source.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, source, 44);
    const auto prompt = text_prompt({50, 51, 52, 53});
    ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
    if (capture_text_entry(cache, pool, source, prompt, ctx.copy_stream) != 0) {
        source.release();
        return fail("overlap capture failed");
    }
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        source.release();
        return fail("overlap capture did not index before D2H completion");
    }
    ctx.synchronize_all();
    if (!cache.copies_ready(match->entry_id)) {
        source.release();
        return fail("overlap capture copies_done did not complete after synchronize_all");
    }
    source.release();
    auto dest = pool.reserve(2);
    dest.materialize_pages(2, ctx.stream);
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 2;
    target.stream         = ctx.copy_stream;
    cache.claim(match->entry_id);
    (void)cache.unpack_device(match->entry_id, target);
    cache.consume(match->entry_id);
    ctx.synchronize_all();
    const int failures = expect_logical_pages(pool, dest, 44, "event-overlapped unpack");
    dest.release();
    return failures;
}

int test_irregular_page_major_runs(ninfer::DeviceContext& ctx) {
    auto plan = plan_paged_cache(8, 8, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    std::vector<ninfer::PagedKVAllocation> held;
    for (int i = 0; i < 8; ++i) {
        auto page = pool.reserve(1);
        page.materialize_pages(1, ctx.stream);
        held.push_back(std::move(page));
    }
    held[0].release();
    held[2].release();
    held[3].release();
    held[5].release();
    held[7].release();
    auto source = pool.reserve(5);
    source.materialize_pages(5, ctx.stream);
    const auto ids = source.page_ids();
    bool mixed     = false;
    if (ids.size() >= 3) {
        const std::int32_t delta = ids[1] - ids[0];
        for (std::size_t i = 2; i < ids.size(); ++i) {
            if (ids[i] - ids[i - 1] != delta) {
                mixed = true;
                break;
            }
        }
    }
    if (!mixed) {
        std::cerr << "irregular PageMajor test did not produce mixed strides:";
        for (std::int32_t id : ids) { std::cerr << ' ' << id; }
        std::cerr << '\n';
        source.release();
        return 1;
    }
    fill_logical_pages(pool, source, 73);
    const std::size_t image_bytes = ninfer::paged_kv_host_image_bytes(pool, 5);
    ninfer::HostPinnedArena host(std::max<std::size_t>(image_bytes, 256));
    void* image = host.try_alloc(image_bytes, 256);
    ninfer::pack_paged_kv_allocation_to_host(source, pool, image, ctx.stream);
    ctx.synchronize_all();
    source.release();
    auto dest = pool.reserve(5);
    dest.materialize_pages(5, ctx.stream);
    ninfer::unpack_paged_kv_allocation_from_host(dest, pool, image, 5, 5, ctx.stream);
    ctx.synchronize_all();
    const int failures = expect_logical_pages(pool, dest, 73, "irregular PageMajor runs");
    dest.release();
    return failures;
}

int test_restore_throw_then_replay(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto source   = pool.reserve(2);
    source.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, source, 81);
    const auto prompt                = text_prompt({80, 81, 82, 83});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);
    ninfer::DeviceBuffer hidden_buf(128);
    hidden_buf.fill(0xb1);
    ninfer::Tensor hidden(hidden_buf.p, ninfer::DType::U8, {128});
    ninfer::DeviceBuffer rewrite_buf(128);
    rewrite_buf.fill(0xb2);
    ninfer::Tensor rewrite(rewrite_buf.p, ninfer::DType::U8, {128});
    ninfer::runtime::kv_tiers::RamCaptureSource cap;
    cap.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
    cap.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    cap.text_kv_valid      = cap.execution_frontier;
    cap.tail_hidden_valid  = true;
    cap.rewrite_valid      = true;
    cap.rewrite_kind       = q36::RewriteCheckpointKind::ResponseReplay;
    cap.rewrite_frontier   = 2;
    cap.hash_c_valid       = true;
    cap.ledger             = retained.token_ids;
    cap.identity           = &identity;
    cap.hash_f = q36::detail::prefix_hash_at(retained.token_ids, identity, cap.execution_frontier);
    cap.hash_c = q36::detail::prefix_hash_at(retained.token_ids, identity, 2);
    cap.text   = &source;
    cap.text_pool                 = &pool;
    cap.tail_hidden               = &hidden;
    cap.rewrite_checkpoint_hidden = &rewrite;
    cap.stream                    = ctx.copy_stream;
    ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
    if (!capture_or_evict(cache, cap)) {
        source.release();
        return fail("throw-after-H2D capture failed");
    }
    ctx.synchronize_all();
    source.release();
    auto dest = pool.reserve(2);
    dest.materialize_pages(2, ctx.stream);
    ninfer::DeviceBuffer hidden_out_buf(128);
    hidden_out_buf.fill(0);
    ninfer::Tensor hidden_out(hidden_out_buf.p, ninfer::DType::U8, {128});
    ninfer::DeviceBuffer rewrite_bad_buf(64);
    rewrite_bad_buf.fill(0);
    ninfer::Tensor rewrite_bad(rewrite_bad_buf.p, ninfer::DType::U8, {64});
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        dest.release();
        return fail("throw-after-H2D capture did not match");
    }
    ninfer::runtime::kv_tiers::RamRestoreTarget bad;
    bad.text                      = &dest;
    bad.text_pool                 = &pool;
    bad.text_dst_pages            = 2;
    bad.tail_hidden               = &hidden_out;
    bad.rewrite_checkpoint_hidden = &rewrite_bad;
    bad.stream                    = ctx.copy_stream;
    cache.claim(match->entry_id);
    bool threw = false;
    try {
        (void)cache.unpack_device(match->entry_id, bad);
    } catch (const std::logic_error&) { threw = true; }
    ctx.synchronize_all();
    cache.release(match->entry_id);
    dest.release();
    if (!threw) { return fail("mismatched rewrite hidden did not throw after KV H2D"); }

    auto dest2 = pool.reserve(2);
    dest2.materialize_pages(2, ctx.stream);
    ninfer::DeviceBuffer rewrite_ok_buf(128);
    rewrite_ok_buf.fill(0);
    ninfer::Tensor rewrite_ok(rewrite_ok_buf.p, ninfer::DType::U8, {128});
    hidden_out_buf.fill(0);
    ninfer::runtime::kv_tiers::RamRestoreTarget ok;
    ok.text                      = &dest2;
    ok.text_pool                 = &pool;
    ok.text_dst_pages            = 2;
    ok.tail_hidden               = &hidden_out;
    ok.rewrite_checkpoint_hidden = &rewrite_ok;
    ok.stream                    = ctx.copy_stream;
    cache.claim(match->entry_id);
    const auto host = cache.unpack_device(match->entry_id, ok);
    cache.consume(match->entry_id);
    ctx.synchronize_all();
    int failures = 0;
    if (!host.rewrite_valid || host.rewrite_kind != q36::RewriteCheckpointKind::ResponseReplay ||
        host.rewrite_frontier != 2) {
        std::cerr << "response-checkpoint host metadata mismatch after failed unpack\n";
        ++failures;
    }
    failures += expect_logical_pages(pool, dest2, 81, "replay after thrown unpack");
    dest2.release();
    return failures;
}

int test_destructor_with_inflight_copies(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto source   = pool.reserve(2);
    source.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, source, 91);
    const auto prompt = text_prompt({90, 91, 92, 93});
    auto dest         = pool.reserve(2);
    dest.materialize_pages(2, ctx.stream);
    {
        ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
        if (capture_text_entry(cache, pool, source, prompt, ctx.copy_stream) != 0) {
            source.release();
            dest.release();
            return fail("destructor-inflight capture failed");
        }
        const auto match = cache.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match) {
            source.release();
            dest.release();
            return fail("destructor-inflight capture did not match");
        }
        ninfer::runtime::kv_tiers::RamRestoreTarget target;
        target.text           = &dest;
        target.text_pool      = &pool;
        target.text_dst_pages = 2;
        target.stream         = ctx.copy_stream;
        cache.claim(match->entry_id);
        (void)cache.unpack_device(match->entry_id, target);
    }
    ctx.synchronize_all();
    const int failures = expect_logical_pages(pool, dest, 91, "destructor drained in-flight H2D");
    source.release();
    dest.release();
    return failures;
}

int test_destructor_under_allocation_pressure(ninfer::DeviceContext& ctx,
                                              ninfer::PagedKVPool& pool) {
    namespace q36    = ninfer::targets::qwen3_6;
    auto source      = pool.reserve(1);
    auto destination = pool.reserve(1);
    source.materialize_pages(1, ctx.stream);
    destination.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, source, 117);
    ctx.synchronize_all();
    const auto prompt = text_prompt(std::vector<ninfer::TokenId>(64, 43));
    for (bool restore : {false, true}) {
        auto cache = std::make_unique<ninfer::runtime::kv_tiers::KVRamCache>(8ULL << 20);
        StreamCopyGate gate;
        if (!restore) { gate.arm(*cache); }
        if (capture_text_entry(*cache, pool, source, prompt, ctx.copy_stream)) {
            return fail("allocation-pressure teardown capture failed");
        }
        const auto id = cache->fifo_ids().front();
        if (restore) {
            cache->wait_pending_copies();
            cache->claim(id);
            gate.arm(*cache);
            ninfer::runtime::kv_tiers::RamRestoreTarget target;
            target.text           = &destination;
            target.text_pool      = &pool;
            target.text_dst_pages = 1;
            target.stream         = ctx.copy_stream;
            (void)cache->unpack_device(id, target);
        }
        if (cache->copies_ready(id)) {
            return fail("teardown fixture did not hold DMA incomplete");
        }
        cache->test_hold_copy_sync(false);
        auto* observed_cache = cache.get();
        bool observed_wait   = false;
        std::jthread controller([&] {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (!observed_cache->test_copy_sync_entered() &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::yield();
            }
            observed_wait = observed_cache->test_copy_sync_entered();
            gate.release();
        });
        fail_ram_teardown_allocations = true;
        cache.reset();
        fail_ram_teardown_allocations = false;
        controller.join();
        if (!observed_wait) { return fail("teardown did not drain gated DMA"); }
        if (restore &&
            expect_logical_pages(pool, destination, 117, "allocation-pressure teardown H2D")) {
            return 1;
        }
    }
    source.release();
    destination.release();
    return 0;
}

int test_copy_event_allocation_recovery(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36    = ninfer::targets::qwen3_6;
    auto source      = pool.reserve(1);
    auto destination = pool.reserve(1);
    source.materialize_pages(1, ctx.stream);
    destination.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, source, 121);
    ctx.synchronize_all();
    // Earlier readiness tests may leave their expected NotReady query result.
    const auto previous_error = cudaGetLastError();
    if (previous_error != cudaSuccess && previous_error != cudaErrorNotReady) {
        CUDA_CHECK(previous_error);
    }
    const auto prompt = text_prompt(std::vector<ninfer::TokenId>(64, 47));
    for (int phase : {0, 1, 2}) {
        ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
        StreamCopyGate gate;
        bool observed_wait = false;
        std::jthread controller;
        if (phase == 1) {
            gate.arm(cache);
            cache.test_hold_copy_sync(false);
            controller = std::jthread([&] {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                while (!cache.test_copy_sync_entered() &&
                       std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::yield();
                }
                observed_wait = cache.test_copy_sync_entered();
                gate.release();
            });
        }
        if (phase < 2) {
            cache.test_fail_copy_event_allocation_after(phase);
            // Synthetic OOM does not set the runtime latch as real creation does.
            CUDA_CHECK(cudaGetLastError());
            if (capture_text_entry(cache, pool, source, prompt, ctx.copy_stream) == 0) {
                return fail("RAM event allocation failure did not drop capture");
            }
            if (controller.joinable()) { controller.join(); }
            if ((phase == 1 && !observed_wait) || cache.snapshot().entry_count != 0 ||
                cache.snapshot().used_bytes != 0 || cache.test_pending_copy_count() != 0 ||
                cache.snapshot().drops != 1) {
                return fail("RAM event allocation failure did not drain and reclaim capture");
            }
        }
        if (capture_text_entry(cache, pool, source, prompt, ctx.copy_stream)) {
            return fail("RAM event failure blocked later capture");
        }
        const auto id = cache.fifo_ids().front();
        cache.claim(id);
        ninfer::runtime::kv_tiers::RamRestoreTarget target;
        target.text           = &destination;
        target.text_pool      = &pool;
        target.text_dst_pages = 1;
        target.stream         = ctx.copy_stream;
        if (phase == 2) {
            cache.test_fail_copy_event_allocation_after(0);
            CUDA_CHECK(cudaGetLastError());
            bool failed = false;
            try {
                (void)cache.unpack_device(id, target);
            } catch (const std::bad_alloc&) { failed = true; }
            if (!failed || cache.test_io_pins(id) != 0) {
                return fail("RAM restore event exhaustion was not recoverable");
            }
        }
        (void)cache.unpack_device(id, target);
        cache.consume(id);
        if (expect_logical_pages(pool, destination, 121, "RAM event allocation retry")) {
            return 1;
        }
        CUDA_CHECK(cudaGetLastError());
    }
    // Fatal CUDA errors preserve the existing abort contract. Execute in a fresh
    // process so this deliberate error cannot poison the active CUDA context.
    const pid_t child = ::fork();
    if (child == 0) {
        ::execl("/proc/self/exe", "ninfer_kv_ram_cache_test", "--fatal-cache-event", nullptr);
        ::_exit(127);
    }
    int status = 0;
    if (child < 0 || ::waitpid(child, &status, 0) != child || !WIFSIGNALED(status) ||
        WTERMSIG(status) != SIGABRT) {
        return fail("CUDA launch failure did not preserve fatal error handling");
    }
    source.release();
    destination.release();
    return 0;
}

int test_unready_ram_image_does_not_shadow_usable_image(ninfer::DeviceContext& ctx,
                                                        ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto source   = pool.reserve(2);
    source.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, source, 123);
    ctx.synchronize_all();
    const auto prompt = text_prompt(std::vector<ninfer::TokenId>(128, 53));
    const auto chain  = q36::detail::prefix_hash_chain(prompt);
    for (auto backend : {ninfer::SpeculativeBackend::None, ninfer::SpeculativeBackend::Mtp,
                         ninfer::SpeculativeBackend::DFlash}) {
        const ninfer::runtime::kv_tiers::ReuseBackendPolicy policy{backend, true, true};
        for (bool shorter : {false, true}) {
            ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
            if (capture_text_entry(cache, pool, source, prompt, ctx.copy_stream, 0, false, 128)) {
                return fail("unready RAM shadow fixture capture");
            }
            const auto invalid_id = cache.fifo_ids().front();
            const auto valid_prompt =
                shorter ? text_prompt(std::vector<ninfer::TokenId>(64, 53)) : prompt;
            if (capture_text_entry(cache, pool, source, valid_prompt, ctx.copy_stream, 0, true,
                                   valid_prompt.token_ids.size())) {
                return fail("ready RAM shadow fixture capture");
            }
            const auto valid_id = cache.fifo_ids().back();
            const auto match = cache.plan_match(q36::detail::prefix_query(prompt, chain, policy));
            if (!match || match->entry_id != valid_id ||
                match->reuse_base != valid_prompt.token_ids.size() ||
                match->reuse != ninfer::PrefixReusePath::AppendAtFrontier ||
                cache.fifo_ids().front() != invalid_id) {
                return fail("unready RAM image shadowed a valid later image");
            }
        }
    }
    // An unready append can still offer a valid earlier checkpoint; its effective
    // reuse frontier, rather than its captured length, participates in ranking.
    {
        ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
        if (capture_text_entry(cache, pool, source, prompt, ctx.copy_stream, 64, false, 63)) {
            return fail("RAM checkpoint fallback fixture capture");
        }
        const auto checkpoint_id = cache.fifo_ids().front();
        const auto short_prompt  = text_prompt(std::vector<ninfer::TokenId>(32, 53));
        if (capture_text_entry(cache, pool, source, short_prompt, ctx.copy_stream, 0, true, 31)) {
            return fail("RAM shorter append fixture capture");
        }
        const auto match = cache.plan_match(
            q36::detail::prefix_query(prompt, chain,
                                      ninfer::runtime::kv_tiers::ReuseBackendPolicy{
                                          ninfer::SpeculativeBackend::Mtp, true, false}));
        if (!match || match->entry_id != checkpoint_id || match->reuse_base != 64 ||
            match->reuse != ninfer::PrefixReusePath::RestoreTurnCheckpoint) {
            return fail("RAM invalid append lost its valid checkpoint fallback");
        }
    }
    source.release();
    return 0;
}

int test_spill_drop_keeps_indexed_source(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto alloc    = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    const auto prompt_a = text_prompt({11, 12, 13, 14});
    const auto prompt_b = text_prompt({21, 22, 23, 24});
    ninfer::runtime::kv_tiers::KVRamCache probe(8ULL << 20);
    if (capture_text_entry(probe, pool, alloc, prompt_a, ctx.copy_stream) != 0) {
        alloc.release();
        return fail("spill-drop probe capture failed");
    }
    ctx.synchronize_all();
    const std::size_t entry_bytes = probe.snapshot().used_bytes;
    ninfer::runtime::kv_tiers::KVRamCache cache(entry_bytes + 256);
    if (capture_text_entry(cache, pool, alloc, prompt_a, ctx.copy_stream) != 0) {
        alloc.release();
        return fail("spill-drop first capture failed");
    }
    const auto first = cache.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    if (!first) {
        alloc.release();
        return fail("spill-drop first capture did not index");
    }
    cache.claim(first->entry_id);
    const auto drops_before = cache.snapshot().drops;
    if (capture_text_entry(cache, pool, alloc, prompt_b, ctx.copy_stream) == 0) {
        alloc.release();
        return fail("pinned one-entry budget captured a second bundle");
    }
    int failures = 0;
    if (cache.snapshot().drops != drops_before + 1 || cache.snapshot().entry_count != 1 ||
        cache.plan_match(
            q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)))) {
        std::cerr << "spill drop indexed the dropped victim\n";
        ++failures;
    }
    cache.release(first->entry_id);
    if (!cache.plan_match(
            q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)))) {
        std::cerr << "spill drop lost the pinned source\n";
        ++failures;
    }
    alloc.release();
    return failures;
}

// `cut` captures the lane as of its rewrite checkpoint (frontier 2): one leading KV page, the
// checkpoint host image and hidden as the current set, and no rewrite set.
// Frontier: an append restores both state sets. Cut: a closed-turn entry holds one. Rewrite: a
// rewrite-checkpoint restore leaves the frontier set it would overwrite unread. Drop: a request
// that drops the checkpoint leaves the rewrite set unread.
enum class FullStateRestore : std::uint8_t { Frontier, Cut, Rewrite, Drop };

int test_full_state_image(ninfer::DeviceContext& ctx, FullStateRestore mode) {
    namespace q36  = ninfer::targets::qwen3_6;
    const bool cut = mode == FullStateRestore::Cut;
    auto text_plan = plan_paged_cache(4, 4, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    auto backend_plan =
        plan_paged_cache(4, 4, 1, {{ninfer::DType::I8, 8, 1}, {ninfer::DType::I8, 8, 1}});
    ninfer::DeviceArena backend_arena(backend_plan.bytes);
    ninfer::PagedKVPool backend_pool({backend_arena.base(), backend_arena.capacity()},
                                     backend_plan.layout);
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 3,
                                                               .conv_channels  = 8,
                                                               .conv_width     = 4,
                                                               .value_heads    = 2,
                                                               .value_head_dim = 4,
                                                               .key_head_dim   = 3,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);
    ninfer::LayoutBuilder cyclic_builder;
    const auto cyclic_layout = ninfer::plan_cyclic_kv_cache(cyclic_builder, 2, 16, 2, 8, 2);
    ninfer::DeviceArena cyclic_arena(cyclic_builder.finish(256));
    ninfer::CyclicKVCache dflash_local({cyclic_arena.base(), cyclic_arena.capacity()},
                                       cyclic_layout);
    ninfer::LayoutBuilder cyclic_ckpt_builder;
    const auto cyclic_ckpt_layout =
        ninfer::plan_cyclic_kv_cache(cyclic_ckpt_builder, 2, 16, 2, 8, 2);
    ninfer::DeviceArena cyclic_ckpt_arena(cyclic_ckpt_builder.finish(256));
    ninfer::CyclicKVCache dflash_ckpt({cyclic_ckpt_arena.base(), cyclic_ckpt_arena.capacity()},
                                      cyclic_ckpt_layout);
    gdn.zero_slot(0, ctx.stream);
    gdn.zero_slot(1, ctx.stream);
    std::vector<unsigned char> local_state(dflash_local.lane_host_bytes(), 0x5a);
    std::vector<unsigned char> checkpoint_state(dflash_ckpt.lane_host_bytes(), 0x6b);
    dflash_local.copy_lane_from_host(local_state.data(), 0, ctx.stream);
    dflash_ckpt.copy_lane_from_host(checkpoint_state.data(), 0, ctx.stream);
    ctx.synchronize_all();

    auto text = text_pool.reserve(2);
    text.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text, 7);
    auto backend = backend_pool.reserve(2);
    backend.materialize_pages(1, ctx.stream);
    fill_logical_pages(backend_pool, backend, 8);

    std::vector<unsigned char> conv_cur(gdn.conv_slot(0, 0).bytes());
    std::vector<unsigned char> conv_ckpt(gdn.conv_slot(0, 1).bytes());
    for (std::size_t i = 0; i < conv_cur.size(); ++i) {
        conv_cur[i]  = static_cast<unsigned char>(i + 1);
        conv_ckpt[i] = static_cast<unsigned char>(i + 9);
    }
    CUDA_CHECK(cudaMemcpy(gdn.conv_slot(0, 0).data, conv_cur.data(), conv_cur.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gdn.conv_slot(2, 0).data, conv_cur.data(), conv_cur.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gdn.conv_slot(0, 1).data, conv_ckpt.data(), conv_ckpt.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
    std::vector<unsigned char> rec_cur(gdn.recurrent_slot(0, 0).bytes(), 0x21);
    std::vector<unsigned char> rec_ckpt(gdn.recurrent_slot(0, 1).bytes(), 0x22);
    CUDA_CHECK(cudaMemcpy(gdn.recurrent_slot(1, 0).data, rec_cur.data(), rec_cur.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gdn.recurrent_slot(1, 1).data, rec_ckpt.data(), rec_ckpt.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));

    ninfer::CyclicKVCacheLayerView local_view = dflash_local.layer_view(0);
    std::vector<unsigned char> k_local(local_view.k.slice(3, 0, 1).bytes(), 0x3c);
    std::vector<unsigned char> v_local(local_view.v.slice(3, 0, 1).bytes(), 0x3d);
    CUDA_CHECK(cudaMemcpy(local_view.k.slice(3, 0, 1).data, k_local.data(), k_local.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(local_view.v.slice(3, 0, 1).data, v_local.data(), v_local.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
    ninfer::CyclicKVCacheLayerView ckpt_view = dflash_ckpt.layer_view(0);
    std::vector<unsigned char> k_ckpt(ckpt_view.k.slice(3, 0, 1).bytes(), 0x4c);
    std::vector<unsigned char> v_ckpt(ckpt_view.v.slice(3, 0, 1).bytes(), 0x4d);
    CUDA_CHECK(cudaMemcpy(ckpt_view.k.slice(3, 0, 1).data, k_ckpt.data(), k_ckpt.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ckpt_view.v.slice(3, 0, 1).data, v_ckpt.data(), v_ckpt.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));

    ninfer::DeviceBuffer hidden_buf(128);
    hidden_buf.fill(0xa1);
    ninfer::Tensor hidden(hidden_buf.p, ninfer::DType::U8, {128});
    ninfer::DeviceBuffer rewrite_buf(128);
    rewrite_buf.fill(0xa2);
    ninfer::Tensor rewrite(rewrite_buf.p, ninfer::DType::U8, {128});

    const auto prompt                = text_prompt({1, 2, 3, 4});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);
    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
    source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    source.rope_delta         = 7;
    source.text_kv_valid      = source.execution_frontier;
    source.mtp_kv_valid       = 3;
    source.tail_hidden_valid  = true;
    source.rewrite_valid      = true;
    source.rewrite_kind       = q36::RewriteCheckpointKind::TurnClosure;
    source.rewrite_frontier   = 2;
    source.hash_c_valid       = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f =
        q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
    source.hash_c           = q36::detail::prefix_hash_at(retained.token_ids, identity, 2);
    source.text             = &text;
    source.text_pool        = &text_pool;
    source.backend          = &backend;
    source.backend_pool     = &backend_pool;
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    const auto source_rewrite =
        ninfer::test::RewriteStateHostImage::packed(gdn, 1, &dflash_ckpt, 0, ctx.stream);
    source.rewrite_state                             = source_rewrite.source();
    source.tail_hidden                               = &hidden;
    source.rewrite_checkpoint_hidden                 = &rewrite;
    source.dflash_local                              = &dflash_local;
    source.dflash_lane                               = 0;
    source.stream                                    = ctx.copy_stream;
    q36::detail::ResidentPrefixIdentity cut_identity = identity;
    if (cut) {
        cut_identity.truncate(3);
        source.execution_frontier = 2;
        source.ledger_frontier    = 3;
        source.text_kv_valid      = 2;
        source.mtp_kv_valid       = 1;
        source.rewrite_valid      = false;
        source.rewrite_frontier   = 0;
        source.hash_c_valid       = false;
        source.ledger             = std::span<const ninfer::TokenId>(retained.token_ids).first(3);
        source.identity           = &cut_identity;
        source.hash_f             = source.hash_c;
        source.text_pages         = 1;
        source.backend_pages      = 1;
        source.current_state      = source_rewrite.source();
        source.tail_hidden        = &rewrite;
        source.rewrite_checkpoint_hidden = nullptr;
    }
    ninfer::runtime::kv_tiers::KVRamCache cache(16ULL << 20);
    if (!capture_or_evict(cache, source)) { return fail("full-state capture failed"); }

    const std::uint32_t text_pages = cut ? 1 : 2;
    auto text_dest                 = text_pool.reserve(2);
    text_dest.materialize_pages(text_pages, ctx.stream);
    auto backend_dest = backend_pool.reserve(2);
    backend_dest.materialize_pages(1, ctx.stream);
    ninfer::DeviceBuffer hidden_out_buf(128);
    hidden_out_buf.fill(0);
    ninfer::Tensor hidden_out(hidden_out_buf.p, ninfer::DType::U8, {128});
    ninfer::DeviceBuffer rewrite_out_buf(128);
    rewrite_out_buf.fill(0);
    ninfer::Tensor rewrite_out(rewrite_out_buf.p, ninfer::DType::U8, {128});
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match || (cut && (match->reuse != ninfer::PrefixReusePath::AppendAtFrontier ||
                           match->reuse_base != 2))) {
        return fail("full-state capture did not match");
    }
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text              = &text_dest;
    target.text_pool         = &text_pool;
    target.text_dst_pages    = text_pages;
    target.backend           = &backend_dest;
    target.backend_pool      = &backend_pool;
    target.backend_dst_pages = 1;
    target.gdn               = &gdn;
    target.gdn_current_slot  = 2;
    auto target_rewrite      = ninfer::test::RewriteStateHostImage::sized(gdn, &dflash_ckpt);
    target.rewrite_state     = target_rewrite.target();
    target.tail_hidden       = &hidden_out;
    target.rewrite_checkpoint_hidden = &rewrite_out;
    target.dflash_local              = &dflash_local;
    target.dflash_lane               = 1;
    target.stream                    = ctx.copy_stream;
    // Poison each set the restore must not read; it must still hold the poison afterwards.
    constexpr unsigned char kUnread = 0xcc;
    if (mode == FullStateRestore::Rewrite) {
        target.reuse      = ninfer::PrefixReusePath::RestoreTurnCheckpoint;
        target.reuse_base = 2;
        const std::vector<unsigned char> conv_poison(gdn.conv_host_image_bytes(), kUnread);
        const std::vector<unsigned char> rec_poison(gdn.recurrent_host_image_bytes(), kUnread);
        gdn.unpack_slot_from_host(2, conv_poison.data(), rec_poison.data(), ctx.stream);
        const std::vector<unsigned char> lane_poison(dflash_local.lane_host_bytes(), kUnread);
        dflash_local.copy_lane_from_host(lane_poison.data(), 1, ctx.stream);
        hidden_out_buf.fill(kUnread);
        ctx.synchronize_all();
    } else if (mode == FullStateRestore::Drop) {
        target.keep_rewrite_checkpoint = false;
        target_rewrite.fill(kUnread);
        rewrite_out_buf.fill(kUnread);
    }
    cache.claim(match->entry_id);
    const ninfer::runtime::kv_tiers::RamRestoredHost host =
        cache.unpack_device(match->entry_id, target);
    cache.consume(match->entry_id);
    ctx.synchronize_all();
    target_rewrite.unpack(gdn, 3, &dflash_ckpt, 1, ctx.stream);

    int failures = 0;
    if (cut) {
        if (host.execution_frontier != 2 || host.text_kv_valid != 2 || host.mtp_kv_valid != 1 ||
            !host.tail_hidden_valid || host.rewrite_valid || host.ledger.size() != 3 ||
            unpacked_identity_tokens(host.identity) != 3) {
            std::cerr << "cut host metadata mismatch\n";
            ++failures;
        }
    } else if (host.rope_delta != 7 || host.mtp_kv_valid != 3 || !host.backend_image_present ||
               !host.rewrite_valid || host.rewrite_frontier != 2 || host.ledger.size() != tokens) {
        std::cerr << "full-state host metadata mismatch\n";
        ++failures;
    }
    failures += expect_logical_pages(text_pool, text_dest, 7, "full-state text KV");
    failures += expect_logical_pages(backend_pool, backend_dest, 8, "full-state backend KV");
    std::vector<unsigned char> conv_out(conv_cur.size());
    if (cut) {
        CUDA_CHECK(cudaMemcpy(conv_out.data(), gdn.conv_slot(0, 2).data, conv_out.size(),
                              cudaMemcpyDeviceToHost));
        std::vector<unsigned char> rec_out(rec_ckpt.size());
        CUDA_CHECK(cudaMemcpy(rec_out.data(), gdn.recurrent_slot(1, 2).data, rec_out.size(),
                              cudaMemcpyDeviceToHost));
        std::vector<unsigned char> hidden_host(128);
        CUDA_CHECK(cudaMemcpy(hidden_host.data(), hidden_out.data, hidden_host.size(),
                              cudaMemcpyDeviceToHost));
        std::vector<unsigned char> k_out(k_ckpt.size());
        std::vector<unsigned char> v_out(v_ckpt.size());
        CUDA_CHECK(cudaMemcpy(k_out.data(), dflash_local.layer_view(0).k.slice(3, 1, 1).data,
                              k_out.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(v_out.data(), dflash_local.layer_view(0).v.slice(3, 1, 1).data,
                              v_out.size(), cudaMemcpyDeviceToHost));
        if (conv_out != conv_ckpt || rec_out != rec_ckpt) {
            std::cerr << "cut GDN current is not the checkpoint image\n";
            ++failures;
        }
        if (hidden_host != std::vector<unsigned char>(128, 0xa2)) {
            std::cerr << "cut tail hidden is not the checkpoint hidden\n";
            ++failures;
        }
        if (k_out != k_ckpt || v_out != v_ckpt) {
            std::cerr << "cut DFlash lane is not the checkpoint image\n";
            ++failures;
        }
        text.release();
        backend.release();
        text_dest.release();
        backend_dest.release();
        return failures;
    }
    const bool frontier_read = mode != FullStateRestore::Rewrite;
    const bool rewrite_read  = mode != FullStateRestore::Drop;
    const auto expect        = [&](const std::vector<unsigned char>& restored, bool read) {
        return read ? restored : std::vector<unsigned char>(restored.size(), kUnread);
    };
    CUDA_CHECK(cudaMemcpy(conv_out.data(), gdn.conv_slot(0, 2).data, conv_out.size(),
                          cudaMemcpyDeviceToHost));
    if (conv_out != expect(conv_cur, frontier_read)) {
        std::cerr << "full-state GDN conv current did not round-trip\n";
        ++failures;
    }
    CUDA_CHECK(cudaMemcpy(conv_out.data(), gdn.conv_slot(0, 3).data, conv_out.size(),
                          cudaMemcpyDeviceToHost));
    if (conv_out != expect(conv_ckpt, rewrite_read)) {
        std::cerr << "full-state GDN conv checkpoint did not round-trip\n";
        ++failures;
    }
    std::vector<unsigned char> rec_out(rec_cur.size());
    CUDA_CHECK(cudaMemcpy(rec_out.data(), gdn.recurrent_slot(1, 2).data, rec_out.size(),
                          cudaMemcpyDeviceToHost));
    if (rec_out != expect(rec_cur, frontier_read)) {
        std::cerr << "full-state GDN recurrent current did not round-trip\n";
        ++failures;
    }
    CUDA_CHECK(cudaMemcpy(rec_out.data(), gdn.recurrent_slot(1, 3).data, rec_out.size(),
                          cudaMemcpyDeviceToHost));
    if (rec_out != expect(rec_ckpt, rewrite_read)) {
        std::cerr << "full-state GDN recurrent checkpoint did not round-trip\n";
        ++failures;
    }
    std::vector<unsigned char> hidden_host(128);
    CUDA_CHECK(cudaMemcpy(hidden_host.data(), hidden_out.data, hidden_host.size(),
                          cudaMemcpyDeviceToHost));
    if (hidden_host != expect(std::vector<unsigned char>(128, 0xa1), frontier_read)) {
        std::cerr << "full-state tail hidden did not round-trip\n";
        ++failures;
    }
    CUDA_CHECK(cudaMemcpy(hidden_host.data(), rewrite_out.data, hidden_host.size(),
                          cudaMemcpyDeviceToHost));
    if (hidden_host != expect(std::vector<unsigned char>(128, 0xa2), rewrite_read)) {
        std::cerr << "full-state rewrite hidden did not round-trip\n";
        ++failures;
    }
    std::vector<unsigned char> k_out(k_local.size());
    CUDA_CHECK(cudaMemcpy(k_out.data(), dflash_local.layer_view(0).k.slice(3, 1, 1).data,
                          k_out.size(), cudaMemcpyDeviceToHost));
    std::vector<unsigned char> v_out(v_local.size());
    CUDA_CHECK(cudaMemcpy(v_out.data(), dflash_local.layer_view(0).v.slice(3, 1, 1).data,
                          v_out.size(), cudaMemcpyDeviceToHost));
    if (k_out != expect(k_local, frontier_read) || v_out != expect(v_local, frontier_read)) {
        std::cerr << "full-state DFlash local lane did not round-trip\n";
        ++failures;
    }
    CUDA_CHECK(cudaMemcpy(k_out.data(), dflash_ckpt.layer_view(0).k.slice(3, 1, 1).data,
                          k_out.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(v_out.data(), dflash_ckpt.layer_view(0).v.slice(3, 1, 1).data,
                          v_out.size(), cudaMemcpyDeviceToHost));
    if (k_out != expect(k_ckpt, rewrite_read) || v_out != expect(v_ckpt, rewrite_read)) {
        std::cerr << "full-state DFlash checkpoint lane did not round-trip\n";
        ++failures;
    }
    text.release();
    backend.release();
    text_dest.release();
    backend_dest.release();
    return failures;
}

int test_context_checkpoint_middle_head(ninfer::DeviceContext& ctx) {
    namespace q36  = ninfer::targets::qwen3_6;
    auto text_plan = plan_paged_cache(4, 4, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 3,
                                                               .conv_channels  = 8,
                                                               .conv_width     = 4,
                                                               .value_heads    = 2,
                                                               .value_head_dim = 4,
                                                               .key_head_dim   = 3,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);

    auto text = text_pool.reserve(2);
    text.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text, 7);

    std::vector<unsigned char> conv_exec(gdn.conv_host_image_bytes(), 0xe1);
    std::vector<unsigned char> rec_exec(gdn.recurrent_host_image_bytes(), 0xe2);
    std::vector<unsigned char> conv_rewrite(gdn.conv_host_image_bytes(), 0xc1);
    std::vector<unsigned char> rec_rewrite(gdn.recurrent_host_image_bytes(), 0xc2);
    for (std::uint32_t layer = 0; layer < gdn.layer_count(); ++layer) {
        CUDA_CHECK(cudaMemcpy(gdn.conv_slot(layer, 0).data, conv_exec.data(), gdn.conv_slot_bytes(),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn.recurrent_slot(layer, 0).data, rec_exec.data(),
                              gdn.recurrent_slot_bytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn.conv_slot(layer, 1).data, conv_rewrite.data(),
                              gdn.conv_slot_bytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn.recurrent_slot(layer, 1).data, rec_rewrite.data(),
                              gdn.recurrent_slot_bytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
    }

    ninfer::DeviceBuffer hidden_buf(128);
    hidden_buf.fill(0xa1);
    ninfer::Tensor hidden(hidden_buf.p, ninfer::DType::U8, {128});
    ninfer::DeviceBuffer rewrite_buf(128);
    rewrite_buf.fill(0xa2);
    ninfer::Tensor rewrite(rewrite_buf.p, ninfer::DType::U8, {128});

    const auto prompt                = text_prompt({1, 2, 3, 4, 5, 6, 7, 8});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);

    std::vector<unsigned char> conv_f2(gdn.conv_host_image_bytes(), 0x21);
    std::vector<unsigned char> rec_f2(gdn.recurrent_host_image_bytes(), 0x22);
    std::vector<unsigned char> hid_f2(128, 0xb2);
    std::vector<unsigned char> conv_f4(gdn.conv_host_image_bytes(), 0x41);
    std::vector<unsigned char> rec_f4(gdn.recurrent_host_image_bytes(), 0x42);
    std::vector<unsigned char> hid_f4(128, 0xb4);
    std::vector<unsigned char> conv_f6(gdn.conv_host_image_bytes(), 0x61);
    std::vector<unsigned char> rec_f6(gdn.recurrent_host_image_bytes(), 0x62);
    std::vector<unsigned char> hid_f6(128, 0xb6);
    const auto head_at = [&](std::uint32_t frontier, const void* conv, const void* rec,
                             const void* hid) {
        ninfer::runtime::kv_tiers::RamLadderHead head;
        head.frontier        = frontier;
        head.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, frontier);
        head.conv            = conv;
        head.recurrent       = rec;
        head.hidden          = hid;
        head.conv_bytes      = conv_f4.size();
        head.recurrent_bytes = rec_f4.size();
        head.hidden_bytes    = hid_f4.size();
        return head;
    };

    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
    source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    source.rope_delta         = 7;
    source.text_kv_valid      = source.execution_frontier;
    source.mtp_kv_valid       = source.execution_frontier;
    source.tail_hidden_valid  = true;
    source.rewrite_valid      = true;
    source.rewrite_kind       = q36::RewriteCheckpointKind::TurnClosure;
    source.rewrite_frontier   = 6;
    source.hash_c_valid       = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f =
        q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
    source.hash_c           = q36::detail::prefix_hash_at(retained.token_ids, identity, 6);
    source.text             = &text;
    source.text_pool        = &text_pool;
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    const auto source_rewrite =
        ninfer::test::RewriteStateHostImage::packed(gdn, 1, nullptr, 0, ctx.stream);
    source.rewrite_state             = source_rewrite.source();
    source.tail_hidden               = &hidden;
    source.rewrite_checkpoint_hidden = &rewrite;
    source.ladder_heads              = {head_at(2, conv_f2.data(), rec_f2.data(), hid_f2.data()),
                                        head_at(4, conv_f4.data(), rec_f4.data(), hid_f4.data()),
                                        head_at(6, conv_f6.data(), rec_f6.data(), hid_f6.data())};
    source.stream                    = ctx.copy_stream;
    CUDA_CHECK(cudaDeviceSynchronize());
    ninfer::runtime::kv_tiers::KVRamCache cache(16ULL << 20);
    if (!capture_or_evict(cache, source)) { return fail("context-checkpoint capture failed"); }

    const auto prefix_f2 = text_prompt({1, 2});
    const auto prefix_f4 = text_prompt({1, 2, 3, 4});
    const auto prefix_f6 = text_prompt({1, 2, 3, 4, 5, 6});
    const auto match     = cache.plan_match(
        q36::detail::prefix_query(prefix_f4, q36::detail::prefix_hash_chain(prefix_f4)));
    const auto match_f2 = cache.plan_match(
        q36::detail::prefix_query(prefix_f2, q36::detail::prefix_hash_chain(prefix_f2)));
    const auto match_f6 = cache.plan_match(
        q36::detail::prefix_query(prefix_f6, q36::detail::prefix_hash_chain(prefix_f6)));
    if (!match || match->reuse != ninfer::PrefixReusePath::RestoreContextCheckpoint ||
        match->reuse_base != 4) {
        std::cerr
            << "four-token prefix did not select ladder head F=4 (shorter than rewrite F=6)\n";
        text.release();
        return 1;
    }
    if (!match_f2 || match_f2->reuse != ninfer::PrefixReusePath::RestoreContextCheckpoint ||
        match_f2->reuse_base != 2 || match_f2->entry_id != match->entry_id) {
        std::cerr << "shortest ladder prefix did not match head F=2\n";
        text.release();
        return 1;
    }
    if (!match_f6 || match_f6->reuse != ninfer::PrefixReusePath::RestoreTurnCheckpoint ||
        match_f6->reuse_base != 6 || match_f6->entry_id != match->entry_id) {
        std::cerr
            << "six-token prefix did not keep rewrite on a same-frontier tie with ladder F=6\n";
        text.release();
        return 1;
    }

    auto text_dest = text_pool.reserve(2);
    text_dest.materialize_pages(2, ctx.stream);
    ninfer::DeviceBuffer hidden_out_buf(128);
    hidden_out_buf.fill(0);
    ninfer::Tensor hidden_out(hidden_out_buf.p, ninfer::DType::U8, {128});
    ninfer::DeviceBuffer rewrite_out_buf(128);
    rewrite_out_buf.fill(0xee);
    ninfer::Tensor rewrite_out(rewrite_out_buf.p, ninfer::DType::U8, {128});
    for (std::uint32_t layer = 0; layer < gdn.layer_count(); ++layer) {
        CUDA_CHECK(cudaMemset(gdn.conv_slot(layer, 2).data, 0, gdn.conv_slot(layer, 2).bytes()));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
        CUDA_CHECK(
            cudaMemset(gdn.recurrent_slot(layer, 2).data, 0, gdn.recurrent_slot(layer, 2).bytes()));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
        CUDA_CHECK(cudaMemset(gdn.conv_slot(layer, 3).data, 0xee, gdn.conv_slot(layer, 3).bytes()));
        CUDA_CHECK(cudaMemset(gdn.recurrent_slot(layer, 3).data, 0xee,
                              gdn.recurrent_slot(layer, 3).bytes()));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
    }

    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text             = &text_dest;
    target.text_pool        = &text_pool;
    target.text_dst_pages   = ninfer::pages_for_tokens(match->reuse_base);
    target.gdn              = &gdn;
    target.gdn_current_slot = 2;
    auto target_rewrite     = ninfer::test::RewriteStateHostImage::sized(gdn);
    target_rewrite.fill(0xee);
    target.rewrite_state             = target_rewrite.target();
    target.tail_hidden               = &hidden_out;
    target.rewrite_checkpoint_hidden = &rewrite_out;
    target.reuse                     = match->reuse;
    target.reuse_base                = match->reuse_base;
    target.stream                    = ctx.copy_stream;
    cache.claim(match->entry_id);
    const ninfer::runtime::kv_tiers::RamRestoredHost host =
        cache.unpack_device(match->entry_id, target);
    ctx.synchronize_all();
    target_rewrite.unpack(gdn, 3, nullptr, 0, ctx.stream);

    int failures = 0;
    if (host.ladders.size() != 3) {
        std::cerr << "RAM image dropped ladder heads instead of keeping F and neighbors\n";
        ++failures;
    } else {
        const bool keep_eq = host.ladders[0].frontier == 2 && host.ladders[1].frontier == 4 &&
                             host.ladders[2].frontier == 6;
        if (!keep_eq) {
            std::cerr << "RAM image ladder frontiers are not 2/4/6\n";
            ++failures;
        }
    }

    std::vector<unsigned char> conv_packed(gdn.conv_host_image_bytes(), 0);
    std::vector<unsigned char> rec_packed(gdn.recurrent_host_image_bytes(), 0);
    gdn.pack_slot_to_host(2, conv_packed.data(), rec_packed.data(), ctx.copy_stream);
    ctx.synchronize_all();
    if (conv_packed != conv_f4 || rec_packed != rec_f4) {
        std::cerr << "middle-head unpack did not install that head's GDN into current\n";
        ++failures;
    }
    gdn.pack_slot_to_host(3, conv_packed.data(), rec_packed.data(), ctx.copy_stream);
    ctx.synchronize_all();
    if (conv_packed != std::vector<unsigned char>(conv_packed.size(), 0xee) ||
        rec_packed != std::vector<unsigned char>(rec_packed.size(), 0xee)) {
        std::cerr << "middle-head unpack loaded rewrite GDN sitting ahead of F\n";
        ++failures;
    }
    std::vector<unsigned char> hidden_host(128);
    CUDA_CHECK(cudaMemcpy(hidden_host.data(), hidden_out.data, hidden_host.size(),
                          cudaMemcpyDeviceToHost));
    if (hidden_host != hid_f4) {
        std::cerr << "middle-head unpack did not install that head's hidden into tail_hidden\n";
        ++failures;
    }
    CUDA_CHECK(cudaMemcpy(hidden_host.data(), rewrite_out.data, hidden_host.size(),
                          cudaMemcpyDeviceToHost));
    if (hidden_host != std::vector<unsigned char>(128, 0xee)) {
        std::cerr << "middle-head unpack wrote rewrite_checkpoint_hidden\n";
        ++failures;
    }

    auto unpack_head = [&](std::uint32_t frontier, const std::vector<unsigned char>& conv_expect,
                           const std::vector<unsigned char>& rec_expect,
                           const std::vector<unsigned char>& hid_expect, bool expect_rewrite) {
        CUDA_CHECK(cudaMemset(hidden_out.data, 0, hidden_out.bytes()));
        CUDA_CHECK(cudaMemset(rewrite_out.data, 0xee, rewrite_out.bytes()));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
        for (std::uint32_t layer = 0; layer < gdn.layer_count(); ++layer) {
            CUDA_CHECK(
                cudaMemset(gdn.conv_slot(layer, 2).data, 0, gdn.conv_slot(layer, 2).bytes()));
            CUDA_CHECK(cudaMemset(gdn.recurrent_slot(layer, 2).data, 0,
                                  gdn.recurrent_slot(layer, 2).bytes()));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
            CUDA_CHECK(
                cudaMemset(gdn.conv_slot(layer, 3).data, 0xee, gdn.conv_slot(layer, 3).bytes()));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
            CUDA_CHECK(cudaMemset(gdn.recurrent_slot(layer, 3).data, 0xee,
                                  gdn.recurrent_slot(layer, 3).bytes()));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
        }
        target_rewrite.fill(0xee);
        target.reuse_base     = frontier;
        target.text_dst_pages = ninfer::pages_for_tokens(frontier);
        (void)cache.unpack_device(match->entry_id, target);
        ctx.synchronize_all();
        target_rewrite.unpack(gdn, 3, nullptr, 0, ctx.stream);
        gdn.pack_slot_to_host(2, conv_packed.data(), rec_packed.data(), ctx.copy_stream);
        ctx.synchronize_all();
        if (conv_packed != conv_expect || rec_packed != rec_expect) {
            std::cerr << "unpack of ladder F=" << frontier << " installed the wrong GDN\n";
            ++failures;
        }
        CUDA_CHECK(cudaMemcpy(hidden_host.data(), hidden_out.data, hidden_host.size(),
                              cudaMemcpyDeviceToHost));
        if (hidden_host != hid_expect) {
            std::cerr << "unpack of ladder F=" << frontier << " installed the wrong hidden\n";
            ++failures;
        }
        gdn.pack_slot_to_host(3, conv_packed.data(), rec_packed.data(), ctx.copy_stream);
        ctx.synchronize_all();
        const std::vector<unsigned char> rewrite_conv_fill(conv_packed.size(), 0xee);
        const std::vector<unsigned char> rewrite_rec_fill(rec_packed.size(), 0xee);
        if (expect_rewrite) {
            if (conv_packed != conv_rewrite || rec_packed != rec_rewrite) {
                std::cerr << "unpack of ladder F=" << frontier
                          << " did not restore rewrite GDN at or before F\n";
                ++failures;
            }
            CUDA_CHECK(cudaMemcpy(hidden_host.data(), rewrite_out.data, hidden_host.size(),
                                  cudaMemcpyDeviceToHost));
            if (hidden_host != std::vector<unsigned char>(128, 0xa2)) {
                std::cerr << "unpack of ladder F=" << frontier
                          << " did not restore rewrite hidden at or before F\n";
                ++failures;
            }
        } else if (conv_packed != rewrite_conv_fill || rec_packed != rewrite_rec_fill) {
            std::cerr << "unpack of ladder F=" << frontier
                      << " loaded rewrite GDN sitting ahead of F\n";
            ++failures;
        }
    };
    unpack_head(2, conv_f2, rec_f2, hid_f2, false);
    unpack_head(6, conv_f6, rec_f6, hid_f6, true);
    cache.consume(match->entry_id);

    text.release();
    text_dest.release();
    return failures;
}

int test_context_checkpoint_two_ram_entries(ninfer::DeviceContext& ctx) {
    namespace q36  = ninfer::targets::qwen3_6;
    auto text_plan = plan_paged_cache(6, 6, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 2,
                                                               .conv_channels  = 4,
                                                               .conv_width     = 2,
                                                               .value_heads    = 2,
                                                               .value_head_dim = 2,
                                                               .key_head_dim   = 2,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);
    gdn.zero_slot(0, ctx.copy_stream);

    auto text_a = text_pool.reserve(2);
    auto text_b = text_pool.reserve(2);
    text_a.materialize_pages(2, ctx.stream);
    text_b.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text_a, 1);
    fill_logical_pages(text_pool, text_b, 2);

    const auto make_retained = [](std::vector<ninfer::TokenId> tokens) {
        auto prompt                      = text_prompt(std::move(tokens));
        q36::PreparedPromptData retained = prompt;
        retained.token_ids.push_back(0);
        retained.token_types.push_back(0);
        const std::size_t n = retained.token_ids.size();
        retained.positions.resize(3 * n);
        for (int axis = 0; axis < 3; ++axis) {
            for (std::size_t i = 0; i < n; ++i) {
                retained.positions[static_cast<std::size_t>(axis) * n + i] =
                    static_cast<std::int32_t>(i);
            }
        }
        return retained;
    };
    q36::PreparedPromptData retained_a = make_retained({1, 2, 3, 4});
    q36::PreparedPromptData retained_b = make_retained({9, 8, 7, 6});
    q36::detail::ResidentPrefixIdentity identity_a;
    q36::detail::ResidentPrefixIdentity identity_b;
    identity_a.assign(retained_a);
    identity_b.assign(retained_b);

    std::vector<unsigned char> conv_a(gdn.conv_host_image_bytes(), 0xa1);
    std::vector<unsigned char> rec_a(gdn.recurrent_host_image_bytes(), 0xa2);
    std::vector<unsigned char> hid_a(32, 0xa3);
    std::vector<unsigned char> conv_b(gdn.conv_host_image_bytes(), 0xb1);
    std::vector<unsigned char> rec_b(gdn.recurrent_host_image_bytes(), 0xb2);
    std::vector<unsigned char> hid_b(32, 0xb3);
    const auto head = [](std::uint32_t frontier, q36::detail::PrefixHash128 hash, const void* conv,
                         const void* rec, const void* hid, std::size_t conv_n, std::size_t rec_n,
                         std::size_t hid_n) {
        ninfer::runtime::kv_tiers::RamLadderHead out;
        out.frontier        = frontier;
        out.hash            = hash;
        out.conv            = conv;
        out.recurrent       = rec;
        out.hidden          = hid;
        out.conv_bytes      = conv_n;
        out.recurrent_bytes = rec_n;
        out.hidden_bytes    = hid_n;
        return out;
    };

    ninfer::DeviceBuffer hidden_a_buf(32);
    hidden_a_buf.fill(0xa3);
    ninfer::Tensor hidden_a(hidden_a_buf.p, ninfer::DType::U8, {32});
    ninfer::DeviceBuffer hidden_b_buf(32);
    hidden_b_buf.fill(0xb3);
    ninfer::Tensor hidden_b(hidden_b_buf.p, ninfer::DType::U8, {32});

    auto capture = [&](q36::PreparedPromptData& retained, q36::detail::ResidentPrefixIdentity& id,
                       ninfer::PagedKVAllocation& text, ninfer::Tensor& hidden,
                       std::vector<ninfer::runtime::kv_tiers::RamLadderHead> ladders) {
        ninfer::runtime::kv_tiers::RamCaptureSource source;
        source.execution_frontier = static_cast<std::uint32_t>(retained.token_ids.size() - 1);
        source.ledger_frontier    = static_cast<std::uint32_t>(retained.token_ids.size());
        source.text_kv_valid      = source.execution_frontier;
        source.tail_hidden_valid  = true;
        source.ledger             = retained.token_ids;
        source.identity           = &id;
        source.hash_f =
            q36::detail::prefix_hash_at(retained.token_ids, id, source.execution_frontier);
        source.text             = &text;
        source.text_pool        = &text_pool;
        source.gdn              = &gdn;
        source.gdn_current_slot = 0;
        source.tail_hidden      = &hidden;
        source.ladder_heads     = std::move(ladders);
        source.stream           = ctx.copy_stream;
        return source;
    };

    ninfer::runtime::kv_tiers::KVRamCache cache(16ULL << 20);
    auto source_a = capture(
        retained_a, identity_a, text_a, hidden_a,
        {head(2, q36::detail::prefix_hash_at(retained_a.token_ids, identity_a, 2), conv_a.data(),
              rec_a.data(), hid_a.data(), conv_a.size(), rec_a.size(), hid_a.size())});
    if (!capture_or_evict(cache, source_a)) {
        text_a.release();
        text_b.release();
        return fail("two-entry capture A failed");
    }
    auto source_b = capture(
        retained_b, identity_b, text_b, hidden_b,
        {head(2, q36::detail::prefix_hash_at(retained_b.token_ids, identity_b, 2), conv_b.data(),
              rec_b.data(), hid_b.data(), conv_b.size(), rec_b.size(), hid_b.size())});
    if (!capture_or_evict(cache, source_b)) {
        text_a.release();
        text_b.release();
        return fail("two-entry capture B failed");
    }
    ctx.synchronize_all();

    const auto prefix_a = text_prompt({1, 2});
    const auto prefix_b = text_prompt({9, 8});
    const auto match_a  = cache.plan_match(
        q36::detail::prefix_query(prefix_a, q36::detail::prefix_hash_chain(prefix_a)));
    const auto match_b = cache.plan_match(
        q36::detail::prefix_query(prefix_b, q36::detail::prefix_hash_chain(prefix_b)));
    if (!match_a || !match_b || match_a->entry_id == match_b->entry_id ||
        match_a->reuse_base != 2 || match_b->reuse_base != 2 ||
        match_a->reuse != ninfer::PrefixReusePath::RestoreContextCheckpoint ||
        match_b->reuse != ninfer::PrefixReusePath::RestoreContextCheckpoint) {
        text_a.release();
        text_b.release();
        std::cerr << "two RAM entries did not match as distinct ladder heads\n";
        return 1;
    }

    auto text_dest = text_pool.reserve(2);
    text_dest.materialize_pages(2, ctx.stream);
    ninfer::DeviceBuffer hidden_out_buf(32);
    hidden_out_buf.fill(0);
    ninfer::Tensor hidden_out(hidden_out_buf.p, ninfer::DType::U8, {32});
    std::vector<unsigned char> conv_packed(gdn.conv_host_image_bytes(), 0);
    std::vector<unsigned char> rec_packed(gdn.recurrent_host_image_bytes(), 0);
    std::vector<unsigned char> hidden_host(32, 0);

    auto unpack_entry = [&](const ninfer::runtime::kv_tiers::RamMatch& match,
                            const std::vector<unsigned char>& conv_expect,
                            const std::vector<unsigned char>& rec_expect,
                            const std::vector<unsigned char>& hid_expect, const char* label) {
        for (std::uint32_t layer = 0; layer < gdn.layer_count(); ++layer) {
            CUDA_CHECK(
                cudaMemset(gdn.conv_slot(layer, 2).data, 0, gdn.conv_slot(layer, 2).bytes()));
            CUDA_CHECK(cudaMemset(gdn.recurrent_slot(layer, 2).data, 0,
                                  gdn.recurrent_slot(layer, 2).bytes()));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
        }
        CUDA_CHECK(cudaMemset(hidden_out.data, 0, hidden_out.bytes()));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
        ninfer::runtime::kv_tiers::RamRestoreTarget target;
        target.text             = &text_dest;
        target.text_pool        = &text_pool;
        target.text_dst_pages   = ninfer::pages_for_tokens(match.reuse_base);
        target.gdn              = &gdn;
        target.gdn_current_slot = 2;
        target.tail_hidden      = &hidden_out;
        target.reuse            = match.reuse;
        target.reuse_base       = match.reuse_base;
        target.stream           = ctx.copy_stream;
        cache.claim(match.entry_id);
        (void)cache.unpack_device(match.entry_id, target);
        cache.consume(match.entry_id);
        ctx.synchronize_all();
        gdn.pack_slot_to_host(2, conv_packed.data(), rec_packed.data(), ctx.copy_stream);
        ctx.synchronize_all();
        int local = 0;
        if (conv_packed != conv_expect || rec_packed != rec_expect) {
            std::cerr << label << " unpacked the other entry's GDN\n";
            local = 1;
        }
        CUDA_CHECK(cudaMemcpy(hidden_host.data(), hidden_out.data, hidden_host.size(),
                              cudaMemcpyDeviceToHost));
        if (hidden_host != hid_expect) {
            std::cerr << label << " unpacked the other entry's hidden\n";
            local = 1;
        }
        return local;
    };

    int failures = 0;
    failures += unpack_entry(*match_a, conv_a, rec_a, hid_a, "entry A");
    failures += unpack_entry(*match_b, conv_b, rec_b, hid_b, "entry B");
    text_a.release();
    text_b.release();
    text_dest.release();
    return failures;
}

int test_context_checkpoint_ladder_beats_rewrite(ninfer::DeviceContext& ctx) {
    namespace q36  = ninfer::targets::qwen3_6;
    auto text_plan = plan_paged_cache(4, 4, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    auto text = text_pool.reserve(2);
    text.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text, 5);

    const auto prompt                = text_prompt({1, 2, 3, 4, 5, 6, 7, 8, 9});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);

    std::vector<unsigned char> conv(64, 0x11);
    std::vector<unsigned char> rec(64, 0x22);
    std::vector<unsigned char> hid(32, 0x33);
    ninfer::runtime::kv_tiers::RamLadderHead ladder;
    ladder.frontier        = 8;
    ladder.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, 8);
    ladder.conv            = conv.data();
    ladder.recurrent       = rec.data();
    ladder.hidden          = hid.data();
    ladder.conv_bytes      = conv.size();
    ladder.recurrent_bytes = rec.size();
    ladder.hidden_bytes    = hid.size();

    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
    source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    source.text_kv_valid      = source.execution_frontier;
    source.tail_hidden_valid  = true;
    source.rewrite_valid      = true;
    source.rewrite_kind       = q36::RewriteCheckpointKind::TurnClosure;
    source.rewrite_frontier   = 4;
    source.hash_c_valid       = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f =
        q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
    source.hash_c       = q36::detail::prefix_hash_at(retained.token_ids, identity, 4);
    source.text         = &text;
    source.text_pool    = &text_pool;
    source.ladder_heads = {ladder};
    source.stream       = ctx.copy_stream;
    ninfer::runtime::kv_tiers::KVRamCache cache(16ULL << 20);
    if (!capture_or_evict(cache, source)) {
        text.release();
        return fail("ladder-beats-rewrite capture failed");
    }

    const auto prefix = text_prompt({1, 2, 3, 4, 5, 6, 7, 8});
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prefix, q36::detail::prefix_hash_chain(prefix)));
    text.release();
    if (!match || match->reuse != ninfer::PrefixReusePath::RestoreContextCheckpoint ||
        match->reuse_base != 8) {
        std::cerr << "longer ladder head did not beat shorter rewrite in plan_match\n";
        return 1;
    }
    return 0;
}

int test_context_checkpoint_equal_execution_is_append(ninfer::DeviceContext& ctx) {
    namespace q36  = ninfer::targets::qwen3_6;
    auto text_plan = plan_paged_cache(4, 4, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    auto text = text_pool.reserve(2);
    text.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text, 5);

    const auto prompt                = text_prompt({1, 2, 3, 4, 5, 6, 7, 8});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);

    std::vector<unsigned char> conv(64, 0x11);
    std::vector<unsigned char> rec(64, 0x22);
    std::vector<unsigned char> hid(32, 0x33);
    ninfer::runtime::kv_tiers::RamLadderHead ladder;
    ladder.frontier        = 8;
    ladder.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, 8);
    ladder.conv            = conv.data();
    ladder.recurrent       = rec.data();
    ladder.hidden          = hid.data();
    ladder.conv_bytes      = conv.size();
    ladder.recurrent_bytes = rec.size();
    ladder.hidden_bytes    = hid.size();

    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
    source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    source.text_kv_valid      = source.execution_frontier;
    source.tail_hidden_valid  = true;
    source.rewrite_valid      = true;
    source.rewrite_kind       = q36::RewriteCheckpointKind::TurnClosure;
    source.rewrite_frontier   = 4;
    source.hash_c_valid       = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f =
        q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
    source.hash_c       = q36::detail::prefix_hash_at(retained.token_ids, identity, 4);
    source.text         = &text;
    source.text_pool    = &text_pool;
    source.ladder_heads = {ladder};
    source.stream       = ctx.copy_stream;
    ninfer::runtime::kv_tiers::KVRamCache cache(16ULL << 20);
    if (!capture_or_evict(cache, source)) {
        text.release();
        return fail("equal-execution capture failed");
    }

    const auto prefix = text_prompt({1, 2, 3, 4, 5, 6, 7, 8});
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prefix, q36::detail::prefix_hash_chain(prefix)));
    text.release();
    if (!match || match->reuse != ninfer::PrefixReusePath::AppendAtFrontier ||
        match->reuse_base != 8) {
        std::cerr << "E==F RAM match did not keep AppendAtFrontier over the ladder head\n";
        return 1;
    }
    return 0;
}

int test_context_checkpoint_hash_mismatch(ninfer::DeviceContext& ctx) {
    namespace q36  = ninfer::targets::qwen3_6;
    auto text_plan = plan_paged_cache(4, 4, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    auto text = text_pool.reserve(2);
    text.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text, 8);

    const auto prompt                = text_prompt({1, 2, 3, 4, 5, 6, 7, 8});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);

    std::vector<unsigned char> conv(64, 0x11);
    std::vector<unsigned char> rec(64, 0x22);
    std::vector<unsigned char> hid(32, 0x33);
    ninfer::runtime::kv_tiers::RamLadderHead ladder;
    ladder.frontier        = 4;
    ladder.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, 4);
    ladder.conv            = conv.data();
    ladder.recurrent       = rec.data();
    ladder.hidden          = hid.data();
    ladder.conv_bytes      = conv.size();
    ladder.recurrent_bytes = rec.size();
    ladder.hidden_bytes    = hid.size();

    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
    source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    source.text_kv_valid      = source.execution_frontier;
    source.tail_hidden_valid  = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f =
        q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
    source.text         = &text;
    source.text_pool    = &text_pool;
    source.ladder_heads = {ladder};
    source.stream       = ctx.copy_stream;
    ninfer::runtime::kv_tiers::KVRamCache cache(16ULL << 20);
    if (!capture_or_evict(cache, source)) {
        text.release();
        return fail("hash-mismatch capture failed");
    }

    auto mutated    = text_prompt({1, 2, 3, 99});
    const auto miss = cache.plan_match(
        q36::detail::prefix_query(mutated, q36::detail::prefix_hash_chain(mutated)));
    text.release();
    if (miss) {
        std::cerr << "hash mismatch at ladder F still produced a RAM hit\n";
        return 1;
    }
    return 0;
}

int test_context_checkpoint_rollback_recapture(ninfer::DeviceContext& ctx) {
    namespace q36  = ninfer::targets::qwen3_6;
    auto text_plan = plan_paged_cache(4, 4, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    auto text = text_pool.reserve(2);
    text.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text, 9);

    const auto prompt                = text_prompt({1, 2, 3, 4, 5, 6, 7, 8});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);

    std::vector<unsigned char> conv2(64, 0x21), rec2(64, 0x22), hid2(32, 0xb2);
    std::vector<unsigned char> conv4(64, 0x41), rec4(64, 0x42), hid4(32, 0xb4);
    std::vector<unsigned char> conv6(64, 0x61), rec6(64, 0x62), hid6(32, 0xb6);
    const auto head_at = [&](std::uint32_t frontier, const void* conv, const void* rec,
                             const void* hid) {
        ninfer::runtime::kv_tiers::RamLadderHead head;
        head.frontier        = frontier;
        head.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, frontier);
        head.conv            = conv;
        head.recurrent       = rec;
        head.hidden          = hid;
        head.conv_bytes      = conv4.size();
        head.recurrent_bytes = rec4.size();
        head.hidden_bytes    = hid4.size();
        return head;
    };

    auto fill_source = [&](std::vector<ninfer::runtime::kv_tiers::RamLadderHead> heads) {
        ninfer::runtime::kv_tiers::RamCaptureSource source;
        source.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
        source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
        source.text_kv_valid      = source.execution_frontier;
        source.tail_hidden_valid  = false;
        source.ledger             = retained.token_ids;
        source.identity           = &identity;
        source.hash_f =
            q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
        source.text         = &text;
        source.text_pool    = &text_pool;
        source.ladder_heads = std::move(heads);
        source.stream       = ctx.copy_stream;
        return source;
    };

    ninfer::runtime::kv_tiers::KVRamCache cache(16ULL << 20);
    auto fat = fill_source({head_at(2, conv2.data(), rec2.data(), hid2.data()),
                            head_at(4, conv4.data(), rec4.data(), hid4.data()),
                            head_at(6, conv6.data(), rec6.data(), hid6.data())});
    if (!capture_or_evict(cache, fat)) {
        text.release();
        return fail("rollback fat capture failed");
    }
    const auto prefix6 = text_prompt({1, 2, 3, 4, 5, 6});
    const auto hit6    = cache.plan_match(
        q36::detail::prefix_query(prefix6, q36::detail::prefix_hash_chain(prefix6)));
    if (!hit6 || hit6->reuse_base != 6) {
        text.release();
        return fail("fat RAM image did not index all three GDN heads");
    }
    const auto prefix4 = text_prompt({1, 2, 3, 4});
    const auto hit4    = cache.plan_match(
        q36::detail::prefix_query(prefix4, q36::detail::prefix_hash_chain(prefix4)));
    if (!hit4 || hit4->reuse != ninfer::PrefixReusePath::RestoreContextCheckpoint ||
        hit4->reuse_base != 4) {
        text.release();
        return fail("fat RAM image did not independently index the middle GDN head");
    }
    cache.claim(hit4->entry_id);
    cache.consume(hit4->entry_id);

    auto trimmed = fill_source({head_at(2, conv2.data(), rec2.data(), hid2.data()),
                                head_at(4, conv4.data(), rec4.data(), hid4.data())});
    if (!capture_or_evict(cache, trimmed)) {
        text.release();
        return fail("rollback recapture of remaining heads failed");
    }
    const auto after = cache.plan_match(
        q36::detail::prefix_query(prefix6, q36::detail::prefix_hash_chain(prefix6)));
    text.release();
    if (!after || after->reuse != ninfer::PrefixReusePath::RestoreContextCheckpoint ||
        after->reuse_base != 4) {
        std::cerr << "recapture after rollback still served an infeasible F=6 GDN head\n";
        return 1;
    }
    const auto still4 = cache.plan_match(
        q36::detail::prefix_query(prefix4, q36::detail::prefix_hash_chain(prefix4)));
    if (!still4 || still4->reuse_base != 4) {
        std::cerr << "recapture after rollback dropped the still-hittable F=4 GDN head\n";
        return 1;
    }
    return 0;
}

int test_context_checkpoint_consume_waits_copies(ninfer::DeviceContext& ctx) {
    namespace q36  = ninfer::targets::qwen3_6;
    auto text_plan = plan_paged_cache(4, 4, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    auto text = text_pool.reserve(2);
    text.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text, 9);

    constexpr std::size_t kBulkBytes = 32ULL << 20;
    ninfer::DeviceBuffer bulk(kBulkBytes);
    bulk.fill(0x5a);
    ninfer::Tensor hidden(bulk.p, ninfer::DType::U8, {static_cast<std::int32_t>(kBulkBytes)});

    const auto prompt                = text_prompt({1, 2, 3, 4});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);

    std::vector<unsigned char> conv(64, 0x21);
    std::vector<unsigned char> rec(64, 0x22);
    std::vector<unsigned char> hid(32, 0x23);
    const auto head_at = [&](std::uint32_t frontier) {
        ninfer::runtime::kv_tiers::RamLadderHead head;
        head.frontier        = frontier;
        head.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, frontier);
        head.conv            = conv.data();
        head.recurrent       = rec.data();
        head.hidden          = hid.data();
        head.conv_bytes      = conv.size();
        head.recurrent_bytes = rec.size();
        head.hidden_bytes    = hid.size();
        return head;
    };

    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
    source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    source.text_kv_valid      = source.execution_frontier;
    source.tail_hidden_valid  = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f =
        q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
    source.text         = &text;
    source.text_pool    = &text_pool;
    source.tail_hidden  = &hidden;
    source.ladder_heads = {head_at(2), head_at(4)};
    source.stream       = ctx.copy_stream;
    ninfer::runtime::kv_tiers::KVRamCache cache(64ULL << 20);
    if (!capture_or_evict(cache, source)) {
        text.release();
        return fail("consume-wait capture failed");
    }
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        text.release();
        return fail("consume-wait capture did not index");
    }

    cache.claim(match->entry_id);
    cache.consume(match->entry_id);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    if (!cache.copies_ready(match->entry_id)) {
        text.release();
        return fail("consume did not wait copies_done before freeing the ladder image");
    }
    text.release();
    return 0;
}

int test_context_checkpoint_catch_up_frontier(ninfer::DeviceContext& ctx) {
    namespace q36  = ninfer::targets::qwen3_6;
    auto text_plan = plan_paged_cache(4, 4, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 2,
                                                               .conv_channels  = 4,
                                                               .conv_width     = 2,
                                                               .value_heads    = 2,
                                                               .value_head_dim = 2,
                                                               .key_head_dim   = 2,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);

    auto text = text_pool.reserve(2);
    text.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text, 3);

    std::vector<unsigned char> conv_live(gdn.conv_host_image_bytes(), 0xe1);
    std::vector<unsigned char> rec_live(gdn.recurrent_host_image_bytes(), 0xe2);
    std::vector<unsigned char> conv_head(gdn.conv_host_image_bytes(), 0x51);
    std::vector<unsigned char> rec_head(gdn.recurrent_host_image_bytes(), 0x52);
    std::vector<unsigned char> hid_head(32, 0x53);
    for (std::uint32_t layer = 0; layer < gdn.layer_count(); ++layer) {
        CUDA_CHECK(cudaMemcpy(gdn.conv_slot(layer, 0).data, conv_live.data(), gdn.conv_slot_bytes(),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn.recurrent_slot(layer, 0).data, rec_live.data(),
                              gdn.recurrent_slot_bytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
    }

    ninfer::DeviceBuffer hidden_buf(32);
    hidden_buf.fill(0xa1);
    ninfer::Tensor hidden(hidden_buf.p, ninfer::DType::U8, {32});

    const auto prompt                = text_prompt({1, 2, 3, 4, 5, 6, 7, 8});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);

    ninfer::runtime::kv_tiers::RamLadderHead ladder;
    ladder.frontier        = 5;
    ladder.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, 5);
    ladder.conv            = conv_head.data();
    ladder.recurrent       = rec_head.data();
    ladder.hidden          = hid_head.data();
    ladder.conv_bytes      = conv_head.size();
    ladder.recurrent_bytes = rec_head.size();
    ladder.hidden_bytes    = hid_head.size();

    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
    source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    source.text_kv_valid      = source.execution_frontier;
    source.mtp_kv_valid       = source.execution_frontier;
    source.tail_hidden_valid  = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f =
        q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
    source.text             = &text;
    source.text_pool        = &text_pool;
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    source.tail_hidden      = &hidden;
    source.ladder_heads     = {ladder};
    source.stream           = ctx.copy_stream;
    CUDA_CHECK(cudaDeviceSynchronize());
    ninfer::runtime::kv_tiers::KVRamCache cache(16ULL << 20);
    if (!capture_or_evict(cache, source)) {
        text.release();
        return fail("catch-up frontier capture failed");
    }

    const auto prefix = text_prompt({1, 2, 3, 4, 5});
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prefix, q36::detail::prefix_hash_chain(prefix)));
    if (!match || match->reuse != ninfer::PrefixReusePath::RestoreContextCheckpoint ||
        match->reuse_base != 5) {
        text.release();
        std::cerr << "off-grid ladder F=5 did not match\n";
        return 1;
    }

    auto text_dest = text_pool.reserve(2);
    text_dest.materialize_pages(2, ctx.stream);
    ninfer::DeviceBuffer hidden_out_buf(32);
    hidden_out_buf.fill(0);
    ninfer::Tensor hidden_out(hidden_out_buf.p, ninfer::DType::U8, {32});
    for (std::uint32_t layer = 0; layer < gdn.layer_count(); ++layer) {
        CUDA_CHECK(cudaMemset(gdn.conv_slot(layer, 2).data, 0, gdn.conv_slot(layer, 2).bytes()));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
        CUDA_CHECK(
            cudaMemset(gdn.recurrent_slot(layer, 2).data, 0, gdn.recurrent_slot(layer, 2).bytes()));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
    }
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text             = &text_dest;
    target.text_pool        = &text_pool;
    target.text_dst_pages   = ninfer::pages_for_tokens(match->reuse_base);
    target.gdn              = &gdn;
    target.gdn_current_slot = 2;
    target.tail_hidden      = &hidden_out;
    target.reuse            = match->reuse;
    target.reuse_base       = match->reuse_base;
    target.stream           = ctx.copy_stream;
    cache.claim(match->entry_id);
    (void)cache.unpack_device(match->entry_id, target);
    ctx.synchronize_all();

    std::vector<unsigned char> conv_packed(gdn.conv_host_image_bytes(), 0);
    std::vector<unsigned char> rec_packed(gdn.recurrent_host_image_bytes(), 0);
    gdn.pack_slot_to_host(2, conv_packed.data(), rec_packed.data(), ctx.copy_stream);
    ctx.synchronize_all();
    int failures = 0;
    if (conv_packed != conv_head || rec_packed != rec_head) {
        std::cerr << "catch-up unpack installed dump current GDN instead of the F=5 head\n";
        ++failures;
    }
    std::vector<unsigned char> hidden_host(32);
    CUDA_CHECK(cudaMemcpy(hidden_host.data(), hidden_out.data, hidden_host.size(),
                          cudaMemcpyDeviceToHost));
    if (hidden_host != hid_head) {
        std::cerr << "catch-up unpack installed the wrong hidden\n";
        ++failures;
    }
    cache.consume(match->entry_id);
    text.release();
    text_dest.release();
    return failures;
}

int test_turn_rollback_kind_roundtrip(ninfer::DeviceContext& ctx) {
    namespace q36  = ninfer::targets::qwen3_6;
    auto text_plan = plan_paged_cache(4, 4, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 3,
                                                               .conv_channels  = 8,
                                                               .conv_width     = 4,
                                                               .value_heads    = 2,
                                                               .value_head_dim = 4,
                                                               .key_head_dim   = 3,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);

    auto text = text_pool.reserve(2);
    text.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text, 7);

    std::vector<unsigned char> conv_exec(gdn.conv_host_image_bytes(), 0xaa);
    std::vector<unsigned char> rec_exec(gdn.recurrent_host_image_bytes(), 0xab);
    std::vector<unsigned char> conv_head(gdn.conv_host_image_bytes(), 0x41);
    std::vector<unsigned char> rec_head(gdn.recurrent_host_image_bytes(), 0x42);
    std::vector<unsigned char> hid_head(128, 0x43);
    for (std::uint32_t layer = 0; layer < gdn.layer_count(); ++layer) {
        CUDA_CHECK(cudaMemcpy(gdn.conv_slot(layer, 0).data, conv_exec.data(), gdn.conv_slot_bytes(),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn.recurrent_slot(layer, 0).data, rec_exec.data(),
                              gdn.recurrent_slot_bytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
    }
    ninfer::DeviceBuffer hidden_buf(128);
    hidden_buf.fill(0xaa);
    ninfer::Tensor hidden(hidden_buf.p, ninfer::DType::U8, {128});

    const auto prompt                = text_prompt({1, 2, 3, 4, 5, 6, 7, 8});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);

    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier        = 4;
    rollback.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, 4);
    rollback.kind            = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.conv            = conv_head.data();
    rollback.recurrent       = rec_head.data();
    rollback.hidden          = hid_head.data();
    rollback.conv_bytes      = conv_head.size();
    rollback.recurrent_bytes = rec_head.size();
    rollback.hidden_bytes    = hid_head.size();

    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
    source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    source.text_kv_valid      = source.execution_frontier;
    source.mtp_kv_valid       = source.execution_frontier;
    source.tail_hidden_valid  = true;
    source.rewrite_valid      = true;
    source.rewrite_kind       = q36::RewriteCheckpointKind::TurnClosure;
    source.rewrite_frontier   = 2;
    source.hash_c_valid       = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f =
        q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
    source.hash_c           = q36::detail::prefix_hash_at(retained.token_ids, identity, 2);
    source.text             = &text;
    source.text_pool        = &text_pool;
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    gdn.zero_slot(1, ctx.stream);
    const auto source_rewrite =
        ninfer::test::RewriteStateHostImage::packed(gdn, 1, nullptr, 0, ctx.stream);
    source.rewrite_state = source_rewrite.source();
    source.tail_hidden   = &hidden;
    source.ladder_heads  = {rollback};
    source.stream        = ctx.copy_stream;
    CUDA_CHECK(cudaDeviceSynchronize());
    ninfer::runtime::kv_tiers::KVRamCache cache(16ULL << 20);
    if (!capture_or_evict(cache, source)) {
        text.release();
        return fail("turn-rollback kind capture failed");
    }

    const auto prefix = text_prompt({1, 2, 3, 4});
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prefix, q36::detail::prefix_hash_chain(prefix)));
    if (!match || match->reuse != ninfer::PrefixReusePath::RestoreTurnRollback ||
        match->reuse_base != 4) {
        text.release();
        std::cerr << "turn-rollback RAM head did not report RestoreTurnRollback\n";
        return 1;
    }
    const ninfer::runtime::kv_tiers::RamRestoredHost loaded = cache.load_host(match->entry_id);
    if (loaded.ladders.size() != 1 ||
        loaded.ladders[0].kind != ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback) {
        text.release();
        std::cerr << "RAM image dropped turn_rollback kind\n";
        return 1;
    }

    auto text_dest = text_pool.reserve(2);
    text_dest.materialize_pages(2, ctx.stream);
    ninfer::DeviceBuffer hidden_out_buf(128);
    hidden_out_buf.fill(0);
    ninfer::Tensor hidden_out(hidden_out_buf.p, ninfer::DType::U8, {128});
    for (std::uint32_t layer = 0; layer < gdn.layer_count(); ++layer) {
        CUDA_CHECK(cudaMemset(gdn.conv_slot(layer, 2).data, 0xee, gdn.conv_slot(layer, 2).bytes()));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
        CUDA_CHECK(cudaMemset(gdn.recurrent_slot(layer, 2).data, 0xee,
                              gdn.recurrent_slot(layer, 2).bytes()));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
    }
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text             = &text_dest;
    target.text_pool        = &text_pool;
    target.text_dst_pages   = ninfer::pages_for_tokens(match->reuse_base);
    target.gdn              = &gdn;
    target.gdn_current_slot = 2;
    auto target_rewrite     = ninfer::test::RewriteStateHostImage::sized(gdn);
    target.rewrite_state    = target_rewrite.target();
    target.tail_hidden      = &hidden_out;
    target.reuse            = match->reuse;
    target.reuse_base       = match->reuse_base;
    target.stream           = ctx.copy_stream;
    cache.claim(match->entry_id);
    (void)cache.unpack_device(match->entry_id, target);
    ctx.synchronize_all();

    std::vector<unsigned char> conv_packed(gdn.conv_host_image_bytes(), 0);
    std::vector<unsigned char> rec_packed(gdn.recurrent_host_image_bytes(), 0);
    gdn.pack_slot_to_host(2, conv_packed.data(), rec_packed.data(), ctx.copy_stream);
    ctx.synchronize_all();
    int failures = 0;
    if (conv_packed != conv_head || rec_packed != rec_head) {
        std::cerr << "RestoreTurnRollback unpacked eviction current GDN instead of the head\n";
        ++failures;
    }
    std::vector<unsigned char> hidden_host(128);
    CUDA_CHECK(cudaMemcpy(hidden_host.data(), hidden_out.data, hidden_host.size(),
                          cudaMemcpyDeviceToHost));
    if (hidden_host != hid_head) {
        std::cerr << "RestoreTurnRollback unpacked eviction hidden instead of the head\n";
        ++failures;
    }
    text.release();
    text_dest.release();
    return failures;
}

int test_mixed_checkpoint_gdn_isolation(ninfer::DeviceContext& ctx) {
    namespace q36  = ninfer::targets::qwen3_6;
    auto text_plan = plan_paged_cache(4, 4, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 3,
                                                               .conv_channels  = 8,
                                                               .conv_width     = 4,
                                                               .value_heads    = 2,
                                                               .value_head_dim = 4,
                                                               .key_head_dim   = 3,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);

    auto text = text_pool.reserve(2);
    text.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text, 7);

    std::vector<unsigned char> conv_cur(gdn.conv_host_image_bytes(), 0xaa);
    std::vector<unsigned char> rec_cur(gdn.recurrent_host_image_bytes(), 0xab);
    std::vector<unsigned char> conv_rw(gdn.conv_host_image_bytes(), 0xbb);
    std::vector<unsigned char> rec_rw(gdn.recurrent_host_image_bytes(), 0xbc);
    std::vector<unsigned char> conv_rb(gdn.conv_host_image_bytes(), 0x41);
    std::vector<unsigned char> rec_rb(gdn.recurrent_host_image_bytes(), 0x42);
    std::vector<unsigned char> hid_rb(128, 0x43);
    std::vector<unsigned char> conv_ld(gdn.conv_host_image_bytes(), 0x51);
    std::vector<unsigned char> rec_ld(gdn.recurrent_host_image_bytes(), 0x52);
    std::vector<unsigned char> hid_ld(128, 0x53);
    gdn.unpack_slot_from_host(0, conv_cur.data(), rec_cur.data(), ctx.stream);
    gdn.unpack_slot_from_host(1, conv_rw.data(), rec_rw.data(), ctx.stream);
    ninfer::DeviceBuffer hidden_buf(128);
    hidden_buf.fill(0xa1);
    ninfer::Tensor hidden(hidden_buf.p, ninfer::DType::U8, {128});
    ninfer::DeviceBuffer rewrite_buf(128);
    rewrite_buf.fill(0xa2);
    ninfer::Tensor rewrite(rewrite_buf.p, ninfer::DType::U8, {128});

    const auto prompt                = text_prompt({1, 2, 3, 4, 5, 6, 7, 8});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);

    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier        = 4;
    rollback.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, 4);
    rollback.kind            = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.conv            = conv_rb.data();
    rollback.recurrent       = rec_rb.data();
    rollback.hidden          = hid_rb.data();
    rollback.conv_bytes      = conv_rb.size();
    rollback.recurrent_bytes = rec_rb.size();
    rollback.hidden_bytes    = hid_rb.size();
    ninfer::runtime::kv_tiers::RamLadderHead ladder;
    ladder.frontier        = 6;
    ladder.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, 6);
    ladder.kind            = ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder;
    ladder.conv            = conv_ld.data();
    ladder.recurrent       = rec_ld.data();
    ladder.hidden          = hid_ld.data();
    ladder.conv_bytes      = conv_ld.size();
    ladder.recurrent_bytes = rec_ld.size();
    ladder.hidden_bytes    = hid_ld.size();

    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
    source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    source.text_kv_valid      = source.execution_frontier;
    source.mtp_kv_valid       = source.execution_frontier;
    source.tail_hidden_valid  = true;
    source.rewrite_valid      = true;
    source.rewrite_kind       = q36::RewriteCheckpointKind::TurnClosure;
    source.rewrite_frontier   = 2;
    source.hash_c_valid       = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f =
        q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
    source.hash_c           = q36::detail::prefix_hash_at(retained.token_ids, identity, 2);
    source.text             = &text;
    source.text_pool        = &text_pool;
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    const auto source_rewrite =
        ninfer::test::RewriteStateHostImage::packed(gdn, 1, nullptr, 0, ctx.stream);
    source.rewrite_state             = source_rewrite.source();
    source.tail_hidden               = &hidden;
    source.rewrite_checkpoint_hidden = &rewrite;
    source.ladder_heads              = {rollback, ladder};
    source.stream                    = ctx.copy_stream;
    CUDA_CHECK(cudaDeviceSynchronize());
    ninfer::runtime::kv_tiers::KVRamCache cache(16ULL << 20);
    if (!capture_or_evict(cache, source)) {
        text.release();
        return fail("mixed checkpoint capture failed");
    }

    const auto prefix4 = text_prompt({1, 2, 3, 4});
    const auto prefix6 = text_prompt({1, 2, 3, 4, 5, 6});
    const auto prefix8 = text_prompt({1, 2, 3, 4, 5, 6, 7, 8});
    const auto match4  = cache.plan_match(
        q36::detail::prefix_query(prefix4, q36::detail::prefix_hash_chain(prefix4)));
    const auto match6 = cache.plan_match(
        q36::detail::prefix_query(prefix6, q36::detail::prefix_hash_chain(prefix6)));
    const auto match8 = cache.plan_match(
        q36::detail::prefix_query(prefix8, q36::detail::prefix_hash_chain(prefix8)));
    if (!match4 || match4->reuse != ninfer::PrefixReusePath::RestoreTurnRollback ||
        match4->reuse_base != 4) {
        text.release();
        std::cerr << "mixed image prefix4 did not select RestoreTurnRollback\n";
        return 1;
    }
    if (!match6 || match6->reuse != ninfer::PrefixReusePath::RestoreContextCheckpoint ||
        match6->reuse_base != 6 || match6->entry_id != match4->entry_id) {
        text.release();
        std::cerr
            << "mixed image prefix6 did not select the longer ladder head on the same entry\n";
        return 1;
    }
    if (!match8 || match8->reuse != ninfer::PrefixReusePath::AppendAtFrontier ||
        match8->reuse_base != 8 || match8->entry_id != match4->entry_id) {
        text.release();
        std::cerr << "fully paged chat did not select AppendAtFrontier at eviction E\n";
        return 1;
    }
    int failures                                            = 0;
    const ninfer::runtime::kv_tiers::RamRestoredHost loaded = cache.load_host(match4->entry_id);
    if (loaded.ladders.size() != 2 || loaded.ladders[0].hash != rollback.hash ||
        loaded.ladders[1].hash != ladder.hash) {
        std::cerr << "RAM ledger hashes for mixed heads do not match prefix_hash_at\n";
        ++failures;
    }

    auto text_dest = text_pool.reserve(2);
    text_dest.materialize_pages(2, ctx.stream);
    ninfer::DeviceBuffer hidden_out_buf(128);
    hidden_out_buf.fill(0);
    ninfer::Tensor hidden_out(hidden_out_buf.p, ninfer::DType::U8, {128});
    std::vector<unsigned char> conv_wipe(gdn.conv_host_image_bytes(), 0xee);
    std::vector<unsigned char> rec_wipe(gdn.recurrent_host_image_bytes(), 0xee);
    auto wipe_dest = [&] {
        hidden_out_buf.fill(0);
        gdn.unpack_slot_from_host(2, conv_wipe.data(), rec_wipe.data(), ctx.stream);
        gdn.unpack_slot_from_host(3, conv_wipe.data(), rec_wipe.data(), ctx.stream);
        ctx.synchronize_all();
    };
    auto packed_slot = [&](std::int32_t slot) {
        std::vector<unsigned char> conv(gdn.conv_host_image_bytes(), 0);
        std::vector<unsigned char> rec(gdn.recurrent_host_image_bytes(), 0);
        gdn.pack_slot_to_host(slot, conv.data(), rec.data(), ctx.copy_stream);
        ctx.synchronize_all();
        return std::pair(std::move(conv), std::move(rec));
    };

    wipe_dest();
    std::vector<unsigned char> conv_poison(gdn.conv_host_image_bytes(), 0x99);
    std::vector<unsigned char> rec_poison(gdn.recurrent_host_image_bytes(), 0x99);
    gdn.unpack_slot_from_host(0, conv_poison.data(), rec_poison.data(), ctx.stream);
    ctx.synchronize_all();
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text             = &text_dest;
    target.text_pool        = &text_pool;
    target.text_dst_pages   = ninfer::pages_for_tokens(4);
    target.gdn              = &gdn;
    target.gdn_current_slot = 2;
    auto target_rewrite     = ninfer::test::RewriteStateHostImage::sized(gdn);
    target.rewrite_state    = target_rewrite.target();
    target.tail_hidden      = &hidden_out;
    target.reuse            = ninfer::PrefixReusePath::RestoreTurnRollback;
    target.reuse_base       = 4;
    target.stream           = ctx.copy_stream;
    cache.claim(match4->entry_id);
    (void)cache.unpack_device(match4->entry_id, target);
    ctx.synchronize_all();
    auto [conv_now, rec_now]   = packed_slot(2);
    const auto& conv_ckpt      = target_rewrite.conv;
    const auto& rec_ckpt       = target_rewrite.recurrent;
    auto [conv_left, rec_left] = packed_slot(0);
    if (conv_now != conv_rb || rec_now != rec_rb) {
        std::cerr << "rollback unpack installed current/rewrite/ladder GDN into current\n";
        ++failures;
    }
    if (conv_left != conv_poison || rec_left != rec_poison) {
        std::cerr << "rollback unpack clobbered leftover current/staging GDN\n";
        ++failures;
    }
    if (conv_ckpt != conv_rw || rec_ckpt != rec_rw) {
        std::cerr << "rollback unpack dropped rewrite GDN that sits at F<=E\n";
        ++failures;
    }
    std::vector<unsigned char> hidden_host(128);
    CUDA_CHECK(cudaMemcpy(hidden_host.data(), hidden_out.data, hidden_host.size(),
                          cudaMemcpyDeviceToHost));
    if (hidden_host != hid_rb) {
        std::cerr << "rollback unpack installed eviction/ladder hidden\n";
        ++failures;
    }

    wipe_dest();
    target.reuse          = ninfer::PrefixReusePath::RestoreContextCheckpoint;
    target.reuse_base     = 6;
    target.text_dst_pages = ninfer::pages_for_tokens(6);
    (void)cache.unpack_device(match4->entry_id, target);
    ctx.synchronize_all();
    auto [conv_ld_got, rec_ld_got] = packed_slot(2);
    if (conv_ld_got != conv_ld || rec_ld_got != rec_ld) {
        std::cerr << "ladder unpack installed current/rollback GDN instead of the F=6 head\n";
        ++failures;
    }
    CUDA_CHECK(cudaMemcpy(hidden_host.data(), hidden_out.data, hidden_host.size(),
                          cudaMemcpyDeviceToHost));
    if (hidden_host != hid_ld) {
        std::cerr << "ladder unpack installed the wrong hidden\n";
        ++failures;
    }

    bool kind_mismatch = false;
    try {
        target.reuse      = ninfer::PrefixReusePath::RestoreTurnRollback;
        target.reuse_base = 6;
        (void)cache.unpack_device(match4->entry_id, target);
    } catch (const std::logic_error&) { kind_mismatch = true; }
    if (!kind_mismatch) {
        std::cerr << "unpack accepted RestoreTurnRollback at a ladder frontier\n";
        ++failures;
    }

    wipe_dest();
    gdn.unpack_slot_from_host(0, conv_poison.data(), rec_poison.data(), ctx.stream);
    ctx.synchronize_all();
    target.reuse          = ninfer::PrefixReusePath::AppendAtFrontier;
    target.reuse_base     = 8;
    target.text_dst_pages = ninfer::pages_for_tokens(8);
    (void)cache.unpack_device(match4->entry_id, target);
    ctx.synchronize_all();
    auto [conv_e, rec_e]           = packed_slot(2);
    auto [conv_left_e, rec_left_e] = packed_slot(0);
    if (conv_e != conv_cur || rec_e != rec_cur) {
        std::cerr << "AppendAtFrontier unpacked a checkpoint GDN instead of eviction current\n";
        ++failures;
    }
    if (conv_left_e != conv_poison || rec_left_e != rec_poison) {
        std::cerr << "AppendAtFrontier clobbered leftover current/staging GDN\n";
        ++failures;
    }
    CUDA_CHECK(cudaMemcpy(hidden_host.data(), hidden_out.data, hidden_host.size(),
                          cudaMemcpyDeviceToHost));
    std::vector<unsigned char> hid_cur(128, 0xa1);
    if (hidden_host != hid_cur) {
        std::cerr << "AppendAtFrontier unpacked a checkpoint hidden instead of eviction hidden\n";
        ++failures;
    }

    cache.consume(match4->entry_id);
    text.release();
    text_dest.release();
    return failures;
}

int test_context_checkpoint_dflash_cyclic_isolation(ninfer::DeviceContext& ctx) {
    namespace q36  = ninfer::targets::qwen3_6;
    auto text_plan = plan_paged_cache(4, 4, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 2,
                                                               .conv_channels  = 8,
                                                               .conv_width     = 4,
                                                               .value_heads    = 2,
                                                               .value_head_dim = 4,
                                                               .key_head_dim   = 3,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);
    ninfer::LayoutBuilder cyclic_builder;
    const auto cyclic_layout = ninfer::plan_cyclic_kv_cache(cyclic_builder, 2, 16, 2, 8, 2);
    ninfer::DeviceArena cyclic_arena(cyclic_builder.finish(256));
    ninfer::CyclicKVCache dflash_local({cyclic_arena.base(), cyclic_arena.capacity()},
                                       cyclic_layout);

    std::vector<unsigned char> local_state(dflash_local.lane_host_bytes(), 0x5a);
    dflash_local.copy_lane_from_host(local_state.data(), 0, ctx.stream);
    ctx.synchronize_all();

    auto text = text_pool.reserve(2);
    text.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text, 7);

    std::vector<unsigned char> conv_cur(gdn.conv_host_image_bytes(), 0xaa);
    std::vector<unsigned char> rec_cur(gdn.recurrent_host_image_bytes(), 0xab);
    std::vector<unsigned char> conv_ld(gdn.conv_host_image_bytes(), 0x51);
    std::vector<unsigned char> rec_ld(gdn.recurrent_host_image_bytes(), 0x52);
    std::vector<unsigned char> hid_ld(128, 0x53);
    gdn.unpack_slot_from_host(0, conv_cur.data(), rec_cur.data(), ctx.stream);

    ninfer::CyclicKVCacheLayerView local_view = dflash_local.layer_view(0);
    std::vector<unsigned char> k_evict(local_view.k.slice(3, 0, 1).bytes(), 0x3c);
    std::vector<unsigned char> v_evict(local_view.v.slice(3, 0, 1).bytes(), 0x3d);
    CUDA_CHECK(cudaMemcpy(local_view.k.slice(3, 0, 1).data, k_evict.data(), k_evict.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(local_view.v.slice(3, 0, 1).data, v_evict.data(), v_evict.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
    std::vector<unsigned char> cyclic_head(dflash_local.lane_host_bytes(), 0xa5);

    ninfer::DeviceBuffer hidden_buf(128);
    hidden_buf.fill(0xa1);
    ninfer::Tensor hidden(hidden_buf.p, ninfer::DType::U8, {128});

    const auto prompt                = text_prompt({1, 2, 3, 4, 5, 6});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);

    ninfer::runtime::kv_tiers::RamLadderHead ladder;
    ladder.frontier        = 4;
    ladder.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, 4);
    ladder.kind            = ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder;
    ladder.conv            = conv_ld.data();
    ladder.recurrent       = rec_ld.data();
    ladder.hidden          = hid_ld.data();
    ladder.dflash          = cyclic_head.data();
    ladder.conv_bytes      = conv_ld.size();
    ladder.recurrent_bytes = rec_ld.size();
    ladder.hidden_bytes    = hid_ld.size();
    ladder.dflash_bytes    = cyclic_head.size();

    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier      = static_cast<std::uint32_t>(prompt.token_ids.size());
    source.ledger_frontier         = static_cast<std::uint32_t>(tokens);
    source.text_kv_valid           = source.execution_frontier;
    source.dflash_context_frontier = source.execution_frontier;
    source.tail_hidden_valid       = true;
    source.ledger                  = retained.token_ids;
    source.identity                = &identity;
    source.hash_f =
        q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
    source.text             = &text;
    source.text_pool        = &text_pool;
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    source.tail_hidden      = &hidden;
    source.ladder_heads     = {ladder};
    source.dflash_local     = &dflash_local;
    source.dflash_lane      = 0;
    source.stream           = ctx.copy_stream;
    CUDA_CHECK(cudaDeviceSynchronize());
    ninfer::runtime::kv_tiers::KVRamCache cache(16ULL << 20);
    if (!capture_or_evict(cache, source)) {
        text.release();
        return fail("DFlash cyclic checkpoint capture failed");
    }

    const auto prefix4 = text_prompt({1, 2, 3, 4});
    const auto match   = cache.plan_match(
        q36::detail::prefix_query(prefix4, q36::detail::prefix_hash_chain(prefix4)));
    if (!match || match->reuse != ninfer::PrefixReusePath::RestoreContextCheckpoint ||
        match->reuse_base != 4) {
        text.release();
        return fail("DFlash cyclic checkpoint did not select ladder F=4");
    }

    auto text_dest = text_pool.reserve(2);
    text_dest.materialize_pages(2, ctx.stream);
    ninfer::DeviceBuffer hidden_out_buf(128);
    hidden_out_buf.fill(0);
    ninfer::Tensor hidden_out(hidden_out_buf.p, ninfer::DType::U8, {128});
    std::vector<unsigned char> k_poison(local_view.k.slice(3, 1, 1).bytes(), 0x11);
    std::vector<unsigned char> v_poison(local_view.v.slice(3, 1, 1).bytes(), 0x12);
    CUDA_CHECK(cudaMemcpy(dflash_local.layer_view(0).k.slice(3, 1, 1).data, k_poison.data(),
                          k_poison.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dflash_local.layer_view(0).v.slice(3, 1, 1).data, v_poison.data(),
                          v_poison.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
    ctx.synchronize_all();

    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text             = &text_dest;
    target.text_pool        = &text_pool;
    target.text_dst_pages   = ninfer::pages_for_tokens(4);
    target.gdn              = &gdn;
    target.gdn_current_slot = 2;
    target.tail_hidden      = &hidden_out;
    target.reuse            = ninfer::PrefixReusePath::RestoreContextCheckpoint;
    target.reuse_base       = 4;
    target.dflash_local     = &dflash_local;
    target.dflash_lane      = 1;
    target.stream           = ctx.copy_stream;
    cache.claim(match->entry_id);
    (void)cache.unpack_device(match->entry_id, target);
    ctx.synchronize_all();

    int failures = 0;
    std::vector<unsigned char> restored(dflash_local.lane_host_bytes(), 0);
    dflash_local.copy_lane_to_host(1, restored.data(), ctx.stream);
    ctx.synchronize_all();
    if (restored != cyclic_head) {
        std::cerr << "staged DFlash restore unpacked eviction cyclic instead of the head\n";
        ++failures;
    }
    std::vector<unsigned char> evict_k(k_evict.size(), 0);
    CUDA_CHECK(cudaMemcpy(evict_k.data(), dflash_local.layer_view(0).k.slice(3, 0, 1).data,
                          evict_k.size(), cudaMemcpyDeviceToHost));
    if (evict_k != k_evict) {
        std::cerr << "staged DFlash restore clobbered the eviction source lane\n";
        ++failures;
    }

    cache.consume(match->entry_id);
    text.release();
    text_dest.release();
    return failures;
}

int test_same_f_rewrite_beats_ram_rollback(ninfer::DeviceContext& ctx) {
    namespace q36  = ninfer::targets::qwen3_6;
    auto text_plan = plan_paged_cache(4, 4, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    auto text = text_pool.reserve(2);
    text.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text, 5);

    const auto prompt                = text_prompt({1, 2, 3, 4, 5, 6, 7, 8});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);

    std::vector<unsigned char> conv(64, 0x41);
    std::vector<unsigned char> rec(64, 0x42);
    std::vector<unsigned char> hid(32, 0x43);
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier        = 4;
    rollback.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, 4);
    rollback.kind            = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.conv            = conv.data();
    rollback.recurrent       = rec.data();
    rollback.hidden          = hid.data();
    rollback.conv_bytes      = conv.size();
    rollback.recurrent_bytes = rec.size();
    rollback.hidden_bytes    = hid.size();

    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
    source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    source.text_kv_valid      = source.execution_frontier;
    source.tail_hidden_valid  = true;
    source.rewrite_valid      = true;
    source.rewrite_kind       = q36::RewriteCheckpointKind::TurnClosure;
    source.rewrite_frontier   = 4;
    source.hash_c_valid       = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f =
        q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
    source.hash_c       = q36::detail::prefix_hash_at(retained.token_ids, identity, 4);
    source.text         = &text;
    source.text_pool    = &text_pool;
    source.ladder_heads = {rollback};
    source.stream       = ctx.copy_stream;
    ninfer::runtime::kv_tiers::KVRamCache cache(16ULL << 20);
    if (!capture_or_evict(cache, source)) {
        text.release();
        return fail("same-F rewrite vs rollback capture failed");
    }

    const auto prefix = text_prompt({1, 2, 3, 4});
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prefix, q36::detail::prefix_hash_chain(prefix)));
    text.release();
    if (!match || match->reuse != ninfer::PrefixReusePath::RestoreTurnCheckpoint ||
        match->reuse_base != 4) {
        std::cerr << "same-F rewrite vs rollback selected "
                  << (match ? static_cast<int>(match->reuse) : -1)
                  << " base=" << (match ? match->reuse_base : 0)
                  << ", expected RestoreTurnCheckpoint at 4\n";
        return 1;
    }
    return 0;
}

int test_rollback_skips_ahead_rewrite_gdn(ninfer::DeviceContext& ctx) {
    namespace q36  = ninfer::targets::qwen3_6;
    auto text_plan = plan_paged_cache(4, 4, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 3,
                                                               .conv_channels  = 8,
                                                               .conv_width     = 4,
                                                               .value_heads    = 2,
                                                               .value_head_dim = 4,
                                                               .key_head_dim   = 3,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);

    auto text = text_pool.reserve(2);
    text.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text, 7);

    std::vector<unsigned char> conv_cur(gdn.conv_host_image_bytes(), 0xaa);
    std::vector<unsigned char> rec_cur(gdn.recurrent_host_image_bytes(), 0xab);
    std::vector<unsigned char> conv_rw(gdn.conv_host_image_bytes(), 0xbb);
    std::vector<unsigned char> rec_rw(gdn.recurrent_host_image_bytes(), 0xbc);
    std::vector<unsigned char> conv_rb(gdn.conv_host_image_bytes(), 0x41);
    std::vector<unsigned char> rec_rb(gdn.recurrent_host_image_bytes(), 0x42);
    std::vector<unsigned char> hid_rb(128, 0x43);
    std::vector<unsigned char> conv_poison(gdn.conv_host_image_bytes(), 0x77);
    std::vector<unsigned char> rec_poison(gdn.recurrent_host_image_bytes(), 0x77);
    gdn.unpack_slot_from_host(0, conv_cur.data(), rec_cur.data(), ctx.stream);
    gdn.unpack_slot_from_host(1, conv_rw.data(), rec_rw.data(), ctx.stream);
    ninfer::DeviceBuffer hidden_buf(128);
    hidden_buf.fill(0xa1);
    ninfer::Tensor hidden(hidden_buf.p, ninfer::DType::U8, {128});
    ninfer::DeviceBuffer rewrite_buf(128);
    rewrite_buf.fill(0xa2);
    ninfer::Tensor rewrite(rewrite_buf.p, ninfer::DType::U8, {128});

    const auto prompt                = text_prompt({1, 2, 3, 4, 5, 6, 7, 8});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);

    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier        = 4;
    rollback.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, 4);
    rollback.kind            = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.conv            = conv_rb.data();
    rollback.recurrent       = rec_rb.data();
    rollback.hidden          = hid_rb.data();
    rollback.conv_bytes      = conv_rb.size();
    rollback.recurrent_bytes = rec_rb.size();
    rollback.hidden_bytes    = hid_rb.size();

    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
    source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    source.text_kv_valid      = source.execution_frontier;
    source.mtp_kv_valid       = source.execution_frontier;
    source.tail_hidden_valid  = true;
    source.rewrite_valid      = true;
    source.rewrite_kind       = q36::RewriteCheckpointKind::TurnClosure;
    source.rewrite_frontier   = 8;
    source.hash_c_valid       = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f =
        q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
    source.hash_c           = q36::detail::prefix_hash_at(retained.token_ids, identity, 8);
    source.text             = &text;
    source.text_pool        = &text_pool;
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    const auto source_rewrite =
        ninfer::test::RewriteStateHostImage::packed(gdn, 1, nullptr, 0, ctx.stream);
    source.rewrite_state             = source_rewrite.source();
    source.tail_hidden               = &hidden;
    source.rewrite_checkpoint_hidden = &rewrite;
    source.ladder_heads              = {rollback};
    source.stream                    = ctx.copy_stream;
    CUDA_CHECK(cudaDeviceSynchronize());
    ninfer::runtime::kv_tiers::KVRamCache cache(16ULL << 20);
    if (!capture_or_evict(cache, source)) {
        text.release();
        return fail("rewrite-ahead capture failed");
    }

    const auto prefix4 = text_prompt({1, 2, 3, 4});
    const auto match4  = cache.plan_match(
        q36::detail::prefix_query(prefix4, q36::detail::prefix_hash_chain(prefix4)));
    if (!match4 || match4->reuse != ninfer::PrefixReusePath::RestoreTurnRollback ||
        match4->reuse_base != 4) {
        text.release();
        std::cerr << "rewrite-ahead prefix4 did not select RestoreTurnRollback\n";
        return 1;
    }

    auto text_dest = text_pool.reserve(2);
    text_dest.materialize_pages(2, ctx.stream);
    ninfer::DeviceBuffer hidden_out_buf(128);
    hidden_out_buf.fill(0);
    ninfer::Tensor hidden_out(hidden_out_buf.p, ninfer::DType::U8, {128});
    gdn.unpack_slot_from_host(2, conv_poison.data(), rec_poison.data(), ctx.stream);
    gdn.unpack_slot_from_host(3, conv_poison.data(), rec_poison.data(), ctx.stream);
    ctx.synchronize_all();
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text             = &text_dest;
    target.text_pool        = &text_pool;
    target.text_dst_pages   = ninfer::pages_for_tokens(4);
    target.gdn              = &gdn;
    target.gdn_current_slot = 2;
    auto target_rewrite     = ninfer::test::RewriteStateHostImage::sized(gdn);
    target.rewrite_state    = target_rewrite.target();
    target.tail_hidden      = &hidden_out;
    target.reuse            = ninfer::PrefixReusePath::RestoreTurnRollback;
    target.reuse_base       = 4;
    target.stream           = ctx.copy_stream;
    cache.claim(match4->entry_id);
    (void)cache.unpack_device(match4->entry_id, target);
    ctx.synchronize_all();

    auto packed_slot = [&](std::int32_t slot) {
        std::vector<unsigned char> conv(gdn.conv_host_image_bytes(), 0);
        std::vector<unsigned char> rec(gdn.recurrent_host_image_bytes(), 0);
        gdn.pack_slot_to_host(slot, conv.data(), rec.data(), ctx.copy_stream);
        ctx.synchronize_all();
        return std::pair(std::move(conv), std::move(rec));
    };
    int failures               = 0;
    auto [conv_now, rec_now]   = packed_slot(2);
    auto [conv_ckpt, rec_ckpt] = packed_slot(3);
    if (conv_now != conv_rb || rec_now != rec_rb) {
        std::cerr << "rewrite-ahead rollback unpack missed the head GDN\n";
        ++failures;
    }
    if (conv_ckpt != conv_poison || rec_ckpt != rec_poison) {
        std::cerr << "rollback unpack installed rewrite GDN that sits ahead of E\n";
        ++failures;
    }
    cache.consume(match4->entry_id);
    text.release();
    text_dest.release();
    return failures;
}

int test_c2_lane1_rollback_slot_isolation(ninfer::DeviceContext& ctx) {
    namespace q36  = ninfer::targets::qwen3_6;
    auto text_plan = plan_paged_cache(4, 4, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 3,
                                                               .conv_channels  = 8,
                                                               .conv_width     = 4,
                                                               .value_heads    = 2,
                                                               .value_head_dim = 4,
                                                               .key_head_dim   = 3,
                                                               .slot_count     = 5,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);

    auto text = text_pool.reserve(2);
    text.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text, 7);

    std::vector<unsigned char> conv_cur(gdn.conv_host_image_bytes(), 0xaa);
    std::vector<unsigned char> rec_cur(gdn.recurrent_host_image_bytes(), 0xab);
    std::vector<unsigned char> conv_rw(gdn.conv_host_image_bytes(), 0xbb);
    std::vector<unsigned char> rec_rw(gdn.recurrent_host_image_bytes(), 0xbc);
    std::vector<unsigned char> conv_rb(gdn.conv_host_image_bytes(), 0x41);
    std::vector<unsigned char> rec_rb(gdn.recurrent_host_image_bytes(), 0x42);
    std::vector<unsigned char> hid_rb(128, 0x43);
    std::vector<unsigned char> conv_p0(gdn.conv_host_image_bytes(), 0x70);
    std::vector<unsigned char> rec_p0(gdn.recurrent_host_image_bytes(), 0x70);
    std::vector<unsigned char> conv_p2(gdn.conv_host_image_bytes(), 0x72);
    std::vector<unsigned char> rec_p2(gdn.recurrent_host_image_bytes(), 0x72);
    std::vector<unsigned char> conv_p4(gdn.conv_host_image_bytes(), 0x74);
    std::vector<unsigned char> rec_p4(gdn.recurrent_host_image_bytes(), 0x74);
    gdn.unpack_slot_from_host(0, conv_cur.data(), rec_cur.data(), ctx.stream);
    gdn.unpack_slot_from_host(1, conv_rw.data(), rec_rw.data(), ctx.stream);
    ninfer::DeviceBuffer hidden_buf(128);
    hidden_buf.fill(0xa1);
    ninfer::Tensor hidden(hidden_buf.p, ninfer::DType::U8, {128});
    ninfer::DeviceBuffer rewrite_buf(128);
    rewrite_buf.fill(0xa2);
    ninfer::Tensor rewrite(rewrite_buf.p, ninfer::DType::U8, {128});

    const auto prompt                = text_prompt({1, 2, 3, 4, 5, 6, 7, 8});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);

    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier        = 4;
    rollback.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, 4);
    rollback.kind            = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.conv            = conv_rb.data();
    rollback.recurrent       = rec_rb.data();
    rollback.hidden          = hid_rb.data();
    rollback.conv_bytes      = conv_rb.size();
    rollback.recurrent_bytes = rec_rb.size();
    rollback.hidden_bytes    = hid_rb.size();

    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
    source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    source.text_kv_valid      = source.execution_frontier;
    source.mtp_kv_valid       = source.execution_frontier;
    source.tail_hidden_valid  = true;
    source.rewrite_valid      = true;
    source.rewrite_kind       = q36::RewriteCheckpointKind::TurnClosure;
    source.rewrite_frontier   = 2;
    source.hash_c_valid       = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f =
        q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
    source.hash_c           = q36::detail::prefix_hash_at(retained.token_ids, identity, 2);
    source.text             = &text;
    source.text_pool        = &text_pool;
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    const auto source_rewrite =
        ninfer::test::RewriteStateHostImage::packed(gdn, 1, nullptr, 0, ctx.stream);
    source.rewrite_state             = source_rewrite.source();
    source.tail_hidden               = &hidden;
    source.rewrite_checkpoint_hidden = &rewrite;
    source.ladder_heads              = {rollback};
    source.stream                    = ctx.copy_stream;
    CUDA_CHECK(cudaDeviceSynchronize());
    ninfer::runtime::kv_tiers::KVRamCache cache(16ULL << 20);
    if (!capture_or_evict(cache, source)) {
        text.release();
        return fail("C=2 lane-1 capture failed");
    }

    const auto prefix4 = text_prompt({1, 2, 3, 4});
    const auto match4  = cache.plan_match(
        q36::detail::prefix_query(prefix4, q36::detail::prefix_hash_chain(prefix4)));
    if (!match4 || match4->reuse != ninfer::PrefixReusePath::RestoreTurnRollback) {
        text.release();
        return fail("C=2 lane-1 capture did not match RestoreTurnRollback");
    }

    auto text_dest = text_pool.reserve(2);
    text_dest.materialize_pages(2, ctx.stream);
    ninfer::DeviceBuffer hidden_out_buf(128);
    hidden_out_buf.fill(0);
    ninfer::Tensor hidden_out(hidden_out_buf.p, ninfer::DType::U8, {128});
    gdn.unpack_slot_from_host(0, conv_p0.data(), rec_p0.data(), ctx.stream);
    gdn.unpack_slot_from_host(1, conv_p0.data(), rec_p0.data(), ctx.stream);
    gdn.unpack_slot_from_host(2, conv_p2.data(), rec_p2.data(), ctx.stream);
    gdn.unpack_slot_from_host(3, conv_p2.data(), rec_p2.data(), ctx.stream);
    gdn.unpack_slot_from_host(4, conv_p4.data(), rec_p4.data(), ctx.stream);
    ctx.synchronize_all();
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text             = &text_dest;
    target.text_pool        = &text_pool;
    target.text_dst_pages   = ninfer::pages_for_tokens(4);
    target.gdn              = &gdn;
    target.gdn_current_slot = 1;
    auto target_rewrite     = ninfer::test::RewriteStateHostImage::sized(gdn);
    target.rewrite_state    = target_rewrite.target();
    target.tail_hidden      = &hidden_out;
    target.reuse            = ninfer::PrefixReusePath::RestoreTurnRollback;
    target.reuse_base       = 4;
    target.stream           = ctx.copy_stream;
    cache.claim(match4->entry_id);
    (void)cache.unpack_device(match4->entry_id, target);
    ctx.synchronize_all();

    auto packed_slot = [&](std::int32_t slot) {
        std::vector<unsigned char> conv(gdn.conv_host_image_bytes(), 0);
        std::vector<unsigned char> rec(gdn.recurrent_host_image_bytes(), 0);
        gdn.pack_slot_to_host(slot, conv.data(), rec.data(), ctx.copy_stream);
        ctx.synchronize_all();
        return std::pair(std::move(conv), std::move(rec));
    };
    int failures           = 0;
    auto [conv_l0, rec_l0] = packed_slot(0);
    auto [conv_l1, rec_l1] = packed_slot(1);
    auto [conv_r0, rec_r0] = packed_slot(2);
    auto [conv_s3, rec_s3] = packed_slot(3);
    auto [conv_st, rec_st] = packed_slot(4);
    const auto& conv_r1    = target_rewrite.conv;
    const auto& rec_r1     = target_rewrite.recurrent;
    if (conv_l1 != conv_rb || rec_l1 != rec_rb) {
        std::cerr << "C=2 lane-1 rollback did not land in slot 1\n";
        ++failures;
    }
    if (conv_r1 != conv_rw || rec_r1 != rec_rw) {
        std::cerr << "C=2 lane-1 rollback dropped rewrite GDN at F<=E from its host image\n";
        ++failures;
    }
    if (conv_s3 != conv_p2 || rec_s3 != rec_p2) {
        std::cerr << "C=2 lane-1 rollback wrote a device slot outside lane 1\n";
        ++failures;
    }
    if (conv_l0 != conv_p0 || rec_l0 != rec_p0) {
        std::cerr << "C=2 lane-1 rollback clobbered lane 0 current GDN\n";
        ++failures;
    }
    if (conv_r0 != conv_p2 || rec_r0 != rec_p2) {
        std::cerr << "C=2 lane-1 rollback clobbered slot 2\n";
        ++failures;
    }
    if (conv_st != conv_p4 || rec_st != rec_p4) {
        std::cerr << "C=2 lane-1 rollback clobbered the staging slot\n";
        ++failures;
    }
    cache.consume(match4->entry_id);
    text.release();
    text_dest.release();
    return failures;
}

int test_rollback_head_gdn_geometry_mismatch(ninfer::DeviceContext& ctx) {
    namespace q36  = ninfer::targets::qwen3_6;
    auto text_plan = plan_paged_cache(4, 4, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 2,
                                                               .conv_channels  = 4,
                                                               .conv_width     = 2,
                                                               .value_heads    = 2,
                                                               .value_head_dim = 2,
                                                               .key_head_dim   = 2,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);

    auto text = text_pool.reserve(2);
    text.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text, 5);
    std::vector<unsigned char> conv_cur(gdn.conv_host_image_bytes(), 0xaa);
    std::vector<unsigned char> rec_cur(gdn.recurrent_host_image_bytes(), 0xab);
    gdn.unpack_slot_from_host(0, conv_cur.data(), rec_cur.data(), ctx.stream);
    ninfer::DeviceBuffer hidden_buf(128);
    hidden_buf.fill(0xa1);
    ninfer::Tensor hidden(hidden_buf.p, ninfer::DType::U8, {128});

    const auto prompt                = text_prompt({1, 2, 3, 4, 5, 6, 7, 8});
    q36::PreparedPromptData retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);

    std::vector<unsigned char> conv_short(1, 0x41);
    std::vector<unsigned char> rec_ok(gdn.recurrent_host_image_bytes(), 0x42);
    std::vector<unsigned char> hid(128, 0x43);
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier        = 4;
    rollback.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, 4);
    rollback.kind            = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.conv            = conv_short.data();
    rollback.recurrent       = rec_ok.data();
    rollback.hidden          = hid.data();
    rollback.conv_bytes      = conv_short.size();
    rollback.recurrent_bytes = rec_ok.size();
    rollback.hidden_bytes    = hid.size();

    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = static_cast<std::uint32_t>(prompt.token_ids.size());
    source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    source.text_kv_valid      = source.execution_frontier;
    source.tail_hidden_valid  = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f =
        q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
    source.text             = &text;
    source.text_pool        = &text_pool;
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    source.tail_hidden      = &hidden;
    source.ladder_heads     = {rollback};
    source.stream           = ctx.copy_stream;
    CUDA_CHECK(cudaDeviceSynchronize());
    ninfer::runtime::kv_tiers::KVRamCache cache(16ULL << 20);
    if (!capture_or_evict(cache, source)) {
        text.release();
        return fail("short-head GDN capture failed");
    }

    const auto prefix4 = text_prompt({1, 2, 3, 4});
    const auto match4  = cache.plan_match(
        q36::detail::prefix_query(prefix4, q36::detail::prefix_hash_chain(prefix4)));
    if (!match4) {
        text.release();
        return fail("short-head GDN capture did not match");
    }
    auto text_dest = text_pool.reserve(2);
    text_dest.materialize_pages(2, ctx.stream);
    ninfer::DeviceBuffer hidden_out_buf(128);
    hidden_out_buf.fill(0);
    ninfer::Tensor hidden_out(hidden_out_buf.p, ninfer::DType::U8, {128});
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text             = &text_dest;
    target.text_pool        = &text_pool;
    target.text_dst_pages   = ninfer::pages_for_tokens(4);
    target.gdn              = &gdn;
    target.gdn_current_slot = 2;
    target.tail_hidden      = &hidden_out;
    target.reuse            = ninfer::PrefixReusePath::RestoreTurnRollback;
    target.reuse_base       = 4;
    target.stream           = ctx.copy_stream;
    cache.claim(match4->entry_id);
    bool threw = false;
    try {
        (void)cache.unpack_device(match4->entry_id, target);
    } catch (const std::logic_error&) { threw = true; }
    cache.consume(match4->entry_id);
    text.release();
    text_dest.release();
    if (!threw) {
        std::cerr << "undersize rollback GDN image did not throw on unpack\n";
        return 1;
    }
    return 0;
}

int test_context_checkpoint_same_f_fifo_first_wins(ninfer::DeviceContext& ctx) {
    namespace q36  = ninfer::targets::qwen3_6;
    auto text_plan = plan_paged_cache(6, 6, 2,
                                      {{ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::I8, 16, 2},
                                       {ninfer::DType::FP16, 1, 2},
                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text_pool({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 2,
                                                               .conv_channels  = 4,
                                                               .conv_width     = 2,
                                                               .value_heads    = 2,
                                                               .value_head_dim = 2,
                                                               .key_head_dim   = 2,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);
    gdn.zero_slot(0, ctx.copy_stream);

    auto text_a = text_pool.reserve(2);
    auto text_b = text_pool.reserve(2);
    text_a.materialize_pages(2, ctx.stream);
    text_b.materialize_pages(2, ctx.stream);
    fill_logical_pages(text_pool, text_a, 1);
    fill_logical_pages(text_pool, text_b, 2);

    auto make_retained = []() {
        auto prompt                      = text_prompt({1, 2, 3, 4, 5, 6, 7, 8});
        q36::PreparedPromptData retained = prompt;
        retained.token_ids.push_back(0);
        retained.token_types.push_back(0);
        const std::size_t n = retained.token_ids.size();
        retained.positions.resize(3 * n);
        for (int axis = 0; axis < 3; ++axis) {
            for (std::size_t i = 0; i < n; ++i) {
                retained.positions[static_cast<std::size_t>(axis) * n + i] =
                    static_cast<std::int32_t>(i);
            }
        }
        return retained;
    };
    q36::PreparedPromptData retained_a = make_retained();
    q36::PreparedPromptData retained_b = make_retained();
    q36::detail::ResidentPrefixIdentity identity_a;
    q36::detail::ResidentPrefixIdentity identity_b;
    identity_a.assign(retained_a);
    identity_b.assign(retained_b);

    std::vector<unsigned char> conv_a(gdn.conv_host_image_bytes(), 0xa1);
    std::vector<unsigned char> rec_a(gdn.recurrent_host_image_bytes(), 0xa2);
    std::vector<unsigned char> hid_a(32, 0xa3);
    std::vector<unsigned char> conv_b(gdn.conv_host_image_bytes(), 0xb1);
    std::vector<unsigned char> rec_b(gdn.recurrent_host_image_bytes(), 0xb2);
    std::vector<unsigned char> hid_b(32, 0xb3);

    ninfer::DeviceBuffer hidden_a_buf(32);
    hidden_a_buf.fill(0xa3);
    ninfer::Tensor hidden_a(hidden_a_buf.p, ninfer::DType::U8, {32});
    ninfer::DeviceBuffer hidden_b_buf(32);
    hidden_b_buf.fill(0xb3);
    ninfer::Tensor hidden_b(hidden_b_buf.p, ninfer::DType::U8, {32});

    const auto capture =
        [&](q36::PreparedPromptData& retained, q36::detail::ResidentPrefixIdentity& identity,
            ninfer::PagedKVAllocation& text, ninfer::Tensor& hidden,
            const std::vector<unsigned char>& conv, const std::vector<unsigned char>& rec,
            const std::vector<unsigned char>& hid) {
            ninfer::runtime::kv_tiers::RamLadderHead head;
            head.frontier        = 4;
            head.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, 4);
            head.conv            = conv.data();
            head.recurrent       = rec.data();
            head.hidden          = hid.data();
            head.conv_bytes      = conv.size();
            head.recurrent_bytes = rec.size();
            head.hidden_bytes    = hid.size();
            ninfer::runtime::kv_tiers::RamCaptureSource source;
            source.execution_frontier = 8;
            source.ledger_frontier    = static_cast<std::uint32_t>(retained.token_ids.size());
            source.text_kv_valid      = 8;
            source.tail_hidden_valid  = true;
            source.ledger             = retained.token_ids;
            source.identity           = &identity;
            source.hash_f           = q36::detail::prefix_hash_at(retained.token_ids, identity, 8);
            source.text             = &text;
            source.text_pool        = &text_pool;
            source.gdn              = &gdn;
            source.gdn_current_slot = 0;
            source.tail_hidden      = &hidden;
            source.ladder_heads     = {head};
            source.stream           = ctx.copy_stream;
            return source;
        };

    ninfer::runtime::kv_tiers::KVRamCache cache(16ULL << 20);
    auto source_a = capture(retained_a, identity_a, text_a, hidden_a, conv_a, rec_a, hid_a);
    if (!capture_or_evict(cache, source_a)) {
        text_a.release();
        text_b.release();
        return fail("same-F FIFO first capture failed");
    }
    auto source_b = capture(retained_b, identity_b, text_b, hidden_b, conv_b, rec_b, hid_b);
    if (!capture_or_evict(cache, source_b)) {
        text_a.release();
        text_b.release();
        return fail("same-F FIFO second capture failed");
    }
    ctx.synchronize_all();

    const auto prefix = text_prompt({1, 2, 3, 4});
    const auto match =
        cache.plan_match(q36::detail::prefix_query(prefix, q36::detail::prefix_hash_chain(prefix)));
    if (!match || match->reuse != ninfer::PrefixReusePath::RestoreContextCheckpoint ||
        match->reuse_base != 4) {
        text_a.release();
        text_b.release();
        std::cerr << "same-F FIFO did not match a ladder head at F=4\n";
        return 1;
    }

    auto text_dest = text_pool.reserve(2);
    text_dest.materialize_pages(2, ctx.stream);
    ninfer::DeviceBuffer hidden_out_buf(32);
    hidden_out_buf.fill(0);
    ninfer::Tensor hidden_out(hidden_out_buf.p, ninfer::DType::U8, {32});
    for (std::uint32_t layer = 0; layer < gdn.layer_count(); ++layer) {
        CUDA_CHECK(cudaMemset(gdn.conv_slot(layer, 2).data, 0, gdn.conv_slot(layer, 2).bytes()));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
        CUDA_CHECK(
            cudaMemset(gdn.recurrent_slot(layer, 2).data, 0, gdn.recurrent_slot(layer, 2).bytes()));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
    }
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text             = &text_dest;
    target.text_pool        = &text_pool;
    target.text_dst_pages   = ninfer::pages_for_tokens(match->reuse_base);
    target.gdn              = &gdn;
    target.gdn_current_slot = 2;
    target.tail_hidden      = &hidden_out;
    target.reuse            = match->reuse;
    target.reuse_base       = match->reuse_base;
    target.stream           = ctx.copy_stream;
    cache.claim(match->entry_id);
    (void)cache.unpack_device(match->entry_id, target);
    ctx.synchronize_all();

    std::vector<unsigned char> conv_packed(gdn.conv_host_image_bytes(), 0);
    std::vector<unsigned char> rec_packed(gdn.recurrent_host_image_bytes(), 0);
    gdn.pack_slot_to_host(2, conv_packed.data(), rec_packed.data(), ctx.copy_stream);
    ctx.synchronize_all();
    int failures = 0;
    if (conv_packed != conv_a || rec_packed != rec_a) {
        std::cerr << "same-F FIFO unpacked the later entry instead of the first\n";
        ++failures;
    }
    std::vector<unsigned char> hidden_host(32);
    CUDA_CHECK(cudaMemcpy(hidden_host.data(), hidden_out.data, hidden_host.size(),
                          cudaMemcpyDeviceToHost));
    if (hidden_host != hid_a) {
        std::cerr << "same-F FIFO unpacked the later hidden instead of the first\n";
        ++failures;
    }
    cache.consume(match->entry_id);
    text_a.release();
    text_b.release();
    text_dest.release();
    return failures;
}

int test_failed_second_capture_discards_first(ninfer::DeviceContext& ctx,
                                              ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto alloc    = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    const auto prompt_a = text_prompt({11, 12, 13, 14});
    const auto prompt_b = text_prompt({21, 22, 23, 24});
    ninfer::runtime::kv_tiers::KVRamCache cache(4ULL << 20);
    if (capture_text_entry(cache, pool, alloc, prompt_a, ctx.copy_stream) != 0) {
        alloc.release();
        std::cerr << "abandoned-capture first capture failed\n";
        return 1;
    }
    ctx.synchronize_all();
    cache.wait_pending_copies();
    const auto before = cache.snapshot();
    if (before.entry_count != 1 || before.used_bytes == 0) {
        alloc.release();
        std::cerr << "abandoned-capture first occupancy is wrong\n";
        return 1;
    }
    const auto first = oldest_unpinned(cache);
    if (!first) {
        alloc.release();
        std::cerr << "abandoned-capture missing first id\n";
        return 1;
    }
    q36::PreparedPromptData retained = prompt_b;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);
    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = static_cast<std::uint32_t>(prompt_b.token_ids.size());
    source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    source.text_kv_valid      = source.execution_frontier;
    source.tail_hidden_valid  = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f =
        q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
    source.text      = &alloc;
    source.text_pool = &pool;
    source.stream    = ctx.copy_stream;
    cache.test_fail_next_capture();
    if (cache.capture(source).status != ninfer::runtime::kv_tiers::RamCaptureStatus::Dropped) {
        alloc.release();
        std::cerr << "abandoned-capture second capture should have failed\n";
        return 1;
    }
    const auto leaked = cache.snapshot();
    if (leaked.entry_count != 1 || leaked.used_bytes != before.used_bytes) {
        alloc.release();
        std::cerr << "failed second capture changed RAM occupancy before discard\n";
        return 1;
    }
    if (!cache.evict_one_unpinned(*first)) {
        alloc.release();
        std::cerr << "abandoned-capture discard of first id failed\n";
        return 1;
    }
    const auto after = cache.snapshot();
    if (after.entry_count != 0 || after.used_bytes != 0) {
        alloc.release();
        std::cerr << "discard after failed second capture left RAM occupied\n";
        return 1;
    }
    alloc.release();
    return 0;
}

int test_discard_first_of_two_captures_keeps_second(ninfer::DeviceContext& ctx,
                                                    ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto alloc    = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    const auto prompt_a = text_prompt({31, 32, 33, 34});
    const auto prompt_b = text_prompt({41, 42, 43, 44});
    ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
    if (capture_text_entry(cache, pool, alloc, prompt_a, ctx.copy_stream) != 0) {
        alloc.release();
        std::cerr << "two-capture first capture failed\n";
        return 1;
    }
    ctx.synchronize_all();
    cache.wait_pending_copies();
    const auto first = oldest_unpinned(cache);
    if (!first) {
        alloc.release();
        std::cerr << "two-capture missing first id\n";
        return 1;
    }
    if (capture_text_entry(cache, pool, alloc, prompt_b, ctx.copy_stream) != 0) {
        alloc.release();
        std::cerr << "two-capture second capture failed\n";
        return 1;
    }
    ctx.synchronize_all();
    cache.wait_pending_copies();
    if (cache.snapshot().entry_count != 2) {
        alloc.release();
        std::cerr << "two-capture occupancy is not 2\n";
        return 1;
    }
    if (!cache.evict_one_unpinned(*first)) {
        alloc.release();
        std::cerr << "two-capture discard of first id failed\n";
        return 1;
    }
    const auto after = cache.snapshot();
    if (after.entry_count != 1) {
        alloc.release();
        std::cerr << "discard of first capture did not leave exactly one entry\n";
        return 1;
    }
    if (cache.plan_match(
            q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)))) {
        alloc.release();
        std::cerr << "discarded first capture is still hittable\n";
        return 1;
    }
    const auto keep = cache.plan_match(
        q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
    if (!keep || keep->entry_id == *first) {
        alloc.release();
        std::cerr << "discard of first capture lost the second entry\n";
        return 1;
    }
    alloc.release();
    return 0;
}

int test_copy_snapshot_allocation_failure(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36    = ninfer::targets::qwen3_6;
    auto source      = pool.reserve(1);
    auto destination = pool.reserve(1);
    source.materialize_pages(1, ctx.stream);
    destination.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, source, 137);
    ctx.synchronize_all();
    const auto prompt = text_prompt(std::vector<ninfer::TokenId>(64, 71));
    for (const bool restore : {false, true}) {
        // Both blocking waits; harvest never waits and takes no snapshot.
        for (int scenario = 0; scenario < 4; ++scenario) {
            const int operation        = scenario % 2;
            const int allocation_stage = scenario / 2;
            ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
            ninfer::runtime::kv_tiers::RamRestoreTarget target;
            target.text           = &destination;
            target.text_pool      = &pool;
            target.text_dst_pages = 1;
            target.stream         = ctx.copy_stream;
            if (restore) {
                if (capture_text_entry(cache, pool, source, prompt, ctx.copy_stream)) {
                    return fail("copy snapshot allocation fixture capture failed");
                }
                (void)cache.harvest_copy_seconds();
                cache.claim(cache.fifo_ids().front());
            }
            StreamCopyGate gate;
            gate.arm(cache);
            if (restore) {
                (void)cache.unpack_device(cache.fifo_ids().front(), target);
            } else if (capture_text_entry(cache, pool, source, prompt, ctx.copy_stream)) {
                return fail("copy snapshot allocation pending capture failed");
            }
            const auto id = cache.fifo_ids().front();
            cache.test_hold_copy_sync(false);
            cache.test_fail_next_copy_snapshot_allocation(allocation_stage);
            bool observed = false;
            std::jthread controller([&] {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                while (!cache.test_copy_sync_entered() &&
                       std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::yield();
                }
                observed = cache.test_copy_sync_entered();
                gate.release();
            });
            if (operation == 0) {
                cache.wait_pending_copies();
            } else {
                cache.wait_pending_copies_on_stream(ctx.stream);
            }
            controller.join();
            if (!observed || cache.test_io_pins(id) != 0 || !cache.copies_ready(id)) {
                return fail("copy snapshot allocation failure leaked pins or skipped pending DMA");
            }
            if (!restore) {
                cache.claim(id);
                (void)cache.unpack_device(id, target);
            }
            // Retirement frees the block at once only after the restore's H2D has landed.
            ctx.synchronize_all();
            cache.consume(id);
            if (cache.snapshot().used_bytes != 0 || cache.test_pending_copy_count() != 0 ||
                expect_logical_pages(pool, destination, 137, "snapshot allocation fallback")) {
                return fail("copy snapshot fallback prevented exact restore and reclamation");
            }
        }
    }
    return 0;
}

int test_restore_metadata_failure_after_dma(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36    = ninfer::targets::qwen3_6;
    auto source      = pool.reserve(1);
    auto destination = pool.reserve(1);
    source.materialize_pages(1, ctx.stream);
    destination.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, source, 83);
    ctx.synchronize_all();
    const auto prompt = text_prompt(std::vector<ninfer::TokenId>(64, 29));
    ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
    if (capture_text_entry(cache, pool, source, prompt, ctx.copy_stream)) {
        return fail("restore metadata fixture capture failed");
    }
    (void)cache.harvest_copy_seconds();
    const auto id = cache.fifo_ids().front();
    cache.claim(id);
    StreamCopyGate gate;
    gate.arm(cache);
    cache.test_fail_next_restore_metadata_allocation();
    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text           = &destination;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    bool failed           = false;
    try {
        (void)cache.unpack_device(id, target);
    } catch (const std::bad_alloc&) { failed = true; }
    if (!failed || cache.test_restore_metadata_failure_pending() || cache.copies_ready(id)) {
        return fail("restore metadata failure did not retain its incomplete H2D event");
    }
    bool observed_fence = false;
    std::jthread controller([&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (cache.test_io_pins(id) == 0 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        observed_fence = cache.test_io_pins(id) == 1;
        gate.release();
    });
    cache.wait_pending_copies();
    controller.join();
    cache.release(id);
    if (!observed_fence ||
        expect_logical_pages(pool, destination, 83, "failed restore completed H2D")) {
        return fail("failed restore did not drain its actual pending H2D");
    }
    if (!cache.evict_one_unpinned(id) || cache.snapshot().used_bytes != 0 ||
        cache.test_pending_copy_count() != 0) {
        return fail("failed restore source could not be discarded after drain");
    }
    if (capture_text_entry(cache, pool, source, prompt, ctx.copy_stream)) {
        return fail("failed restore prevented subsequent RAM capture");
    }
    const auto fresh_id = cache.fifo_ids().front();
    cache.claim(fresh_id);
    (void)cache.unpack_device(fresh_id, target);
    cache.consume(fresh_id);
    return expect_logical_pages(pool, destination, 83, "restore after metadata failure");
}

int test_capture_metadata_failure_drops_after_dma(ninfer::DeviceContext& ctx,
                                                  ninfer::PagedKVPool& pool) {
    namespace q36    = ninfer::targets::qwen3_6;
    auto source_a    = pool.reserve(1);
    auto source_b    = pool.reserve(1);
    auto destination = pool.reserve(1);
    source_a.materialize_pages(1, ctx.stream);
    source_b.materialize_pages(1, ctx.stream);
    destination.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, source_a, 31);
    fill_logical_pages(pool, source_b, 107);
    ctx.synchronize_all();
    const auto prompt_a     = text_prompt(std::vector<ninfer::TokenId>(64, 17));
    const auto prompt_b     = text_prompt(std::vector<ninfer::TokenId>(64, 39));
    std::size_t entry_bytes = 0;
    {
        ninfer::runtime::kv_tiers::KVRamCache probe(8ULL << 20);
        if (capture_text_entry(probe, pool, source_a, prompt_a, ctx.copy_stream)) {
            return fail("metadata failure probe capture failed");
        }
        probe.wait_pending_copies();
        entry_bytes = probe.snapshot().used_bytes;
    }
    ninfer::runtime::kv_tiers::KVRamCache cache(2 * entry_bytes);
    if (capture_text_entry(cache, pool, source_a, prompt_a, ctx.copy_stream)) {
        return fail("metadata failure resident capture failed");
    }
    // Harvest bills only landed copies; the resident must leave nothing pending.
    ctx.synchronize_all();
    (void)cache.harvest_copy_seconds();
    const auto id_a = cache.fifo_ids().front();
    StreamCopyGate gate;
    gate.arm(cache);
    cache.test_fail_next_capture_metadata_allocation();
    cache.test_hold_copy_sync(false);
    bool observed_cleanup_fence = false;
    std::jthread controller([&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!cache.test_copy_sync_entered() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        observed_cleanup_fence = cache.test_copy_sync_entered();
        gate.release();
    });
    bool escaped       = false;
    int capture_failed = 0;
    try {
        capture_failed = capture_text_entry(cache, pool, source_b, prompt_b, ctx.copy_stream);
    } catch (const std::bad_alloc&) { escaped = true; }
    controller.join();
    if (escaped || capture_failed == 0 || !observed_cleanup_fence) {
        return fail("optional RAM metadata failure escaped or did not fence its partial DMA");
    }
    const auto after = cache.snapshot();
    if (after.entry_count != 1 || after.used_bytes != entry_bytes || after.captures != 1 ||
        after.drops != 1 || after.evictions != 0 || cache.test_pending_copy_count() != 0 ||
        cache.fifo_ids() != std::vector<std::uint64_t>{id_a} ||
        cache.plan_match(
            q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)))) {
        return fail("failed optional capture leaked an image, evicted a resident, or miscounted");
    }
    // The failed image's exact pinned capacity must be immediately usable again.
    if (capture_text_entry(cache, pool, source_b, prompt_b, ctx.copy_stream)) {
        return fail("optional RAM metadata failure leaked pinned capacity");
    }
    const auto id_b = cache.fifo_ids().back();
    for (const auto id : {id_a, id_b}) {
        cache.claim(id);
        ninfer::runtime::kv_tiers::RamRestoreTarget target;
        target.text           = &destination;
        target.text_pool      = &pool;
        target.text_dst_pages = 1;
        target.stream         = ctx.copy_stream;
        (void)cache.unpack_device(id, target);
        cache.consume(id);
        if (expect_logical_pages(pool, destination, id == id_a ? 31 : 107,
                                 "restore after RAM metadata failure")) {
            return 1;
        }
    }
    return 0;
}

// consume, discard and eviction never wait. A retired block stays allocated while its copy
// fence is pending or a reader (the disk spill, a worker's pending-copy snapshot) holds an
// I/O pin, and is freed once both are gone. Host-callback gates hold the DMA incomplete; a
// watchdog releases them only if a call blocks, which the "returned while held" checks catch.
int test_retired_block_waits_for_fence_and_pins(ninfer::DeviceContext& ctx,
                                                ninfer::PagedKVPool& pool) {
    namespace q36    = ninfer::targets::qwen3_6;
    auto source      = pool.reserve(1);
    auto destination = pool.reserve(1);
    source.materialize_pages(1, ctx.stream);
    destination.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, source, 113);
    ctx.synchronize_all();
    const auto prompt = text_prompt(std::vector<ninfer::TokenId>(64, 41));
    const auto chain  = q36::detail::prefix_hash_chain(prompt);
    const auto held   = [](StreamCopyGate& gate) {
        std::lock_guard lock(gate.mutex);
        return !gate.released;
    };

    struct Watchdog {
        StreamCopyGate& gate;
        std::atomic<bool> done{false};
        std::jthread thread;

        explicit Watchdog(StreamCopyGate& g) : gate(g) {
            thread = std::jthread([this] {
                // Only a blocked call keeps `done` unset; the gate opens to unblock it.
                if (!wait_pred([&] { return done.load(); }, std::chrono::seconds(10))) {
                    gate.release();
                }
            });
        }

        ~Watchdog() { done.store(true); }
    };

    ninfer::runtime::kv_tiers::RamRestoreTarget target;
    target.text             = &destination;
    target.text_pool        = &pool;
    target.text_dst_pages   = 1;
    target.stream           = ctx.copy_stream;
    std::size_t entry_bytes = 0;

    // Consume with the restore H2D gated while a spill holds the source's I/O pin.
    {
        ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
        if (capture_text_entry(cache, pool, source, prompt, ctx.copy_stream)) {
            return fail("retired-consume capture failed");
        }
        ctx.synchronize_all();
        entry_bytes   = cache.snapshot().used_bytes;
        const auto id = cache.fifo_ids().front();
        cache.pin_for_io(id);
        cache.claim(id);
        StreamCopyGate gate;
        gate.arm(cache);
        (void)cache.unpack_device(id, target);
        {
            Watchdog watchdog(gate);
            cache.consume(id);
            (void)cache.harvest_copy_seconds();
            if (!held(gate)) {
                return fail("consume or harvest waited for an in-flight restore H2D");
            }
        }
        const auto consumed = cache.snapshot();
        if (consumed.entry_count != 0 || consumed.restores != 1 ||
            cache.plan_match(q36::detail::prefix_query(prompt, chain)) ||
            consumed.used_bytes != entry_bytes || cache.test_io_pins(id) != 1 ||
            !cache.retired_pending()) {
            return fail("consumed entry stayed indexed or lost its pinned block");
        }
        gate.release();
        ctx.synchronize_all();
        (void)cache.harvest_copy_seconds();
        if (cache.snapshot().used_bytes != entry_bytes) {
            return fail("retired block was freed while a spill still held its I/O pin");
        }
        cache.unpin_for_io(id);
        if (cache.snapshot().used_bytes != 0 || cache.retired_pending()) {
            return fail("the last I/O unpin did not free the retired block");
        }
        if (expect_logical_pages(pool, destination, 113, "restore before deferred retirement")) {
            return 1;
        }
    }
    // Discard (while a worker snapshot of the pending copies borrows the entry's fence) and
    // eviction, both with the capture D2H gated.
    for (const bool discard : {true, false}) {
        ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
        std::jthread worker; // Joins after the gate below opens on every exit.
        StreamCopyGate gate;
        gate.arm(cache);
        if (capture_text_entry(cache, pool, source, prompt, ctx.copy_stream)) {
            return fail("retired-discard capture failed");
        }
        const auto id = cache.fifo_ids().front();
        if (discard) {
            worker = std::jthread([&] { cache.wait_pending_copies(); });
            if (!wait_pred([&] { return cache.test_io_pins(id) == 1; }, std::chrono::seconds(10))) {
                gate.release();
                return fail("worker did not pin its pending-copy snapshot");
            }
        }
        {
            Watchdog watchdog(gate);
            if (discard) {
                cache.discard(id);
            } else if (!cache.evict_one_unpinned(id)) {
                return fail("eviction refused an unclaimed, unpinned entry");
            }
            if (!held(gate)) { return fail("discard or eviction waited for an in-flight D2H"); }
        }
        if (cache.snapshot().entry_count != 0 ||
            cache.plan_match(q36::detail::prefix_query(prompt, chain)) ||
            cache.snapshot().used_bytes != entry_bytes || cache.test_pending_copy_count() != 0 ||
            !cache.retired_pending()) {
            return fail("retired capture stayed indexed or released its block before its fence");
        }
        gate.release();
        if (worker.joinable()) {
            // The snapshot's unpin frees the block: its fence has completed.
            worker.join();
        } else {
            ctx.synchronize_all();
            (void)cache.harvest_copy_seconds();
        }
        if (cache.snapshot().used_bytes != 0 || cache.test_io_pins(id) != 0 ||
            cache.retired_pending()) {
            return fail("retired capture was not freed when its fence and last pin cleared");
        }
        // The freed block is immediately reusable for an exact restore.
        if (capture_text_entry(cache, pool, source, prompt, ctx.copy_stream)) {
            return fail("RAM capture failed after deferred retirement");
        }
        const auto replacement = cache.fifo_ids().front();
        cache.claim(replacement);
        (void)cache.unpack_device(replacement, target);
        cache.consume(replacement);
        if (expect_logical_pages(pool, destination, 113, "recapture after deferred retirement")) {
            return 1;
        }
    }
    source.release();
    destination.release();
    return 0;
}

// Ladder-head copies out of a restored entry (copy_from_entry) wait only for their head fences
// and are not part of the entry's admission readiness, yet a consumed or evicted entry keeps its
// block until they land. The head fence is held behind a gate on another stream.
int test_detached_head_copies_keep_block(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36    = ninfer::targets::qwen3_6;
    auto source      = pool.reserve(1);
    auto destination = pool.reserve(1);
    source.materialize_pages(1, ctx.stream);
    destination.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, source, 119);
    ctx.synchronize_all();
    const auto prompt = text_prompt(std::vector<ninfer::TokenId>(64, 43));
    for (const bool consume : {true, false}) {
        ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
        if (capture_text_entry(cache, pool, source, prompt, ctx.copy_stream)) {
            return fail("detached-copy capture failed");
        }
        ctx.synchronize_all();
        (void)cache.harvest_copy_seconds();
        const auto id                 = cache.fifo_ids().front();
        const std::size_t entry_bytes = cache.snapshot().used_bytes;
        if (consume) {
            ninfer::runtime::kv_tiers::RamRestoreTarget target;
            target.text           = &destination;
            target.text_pool      = &pool;
            target.text_dst_pages = 1;
            target.stream         = ctx.copy_stream;
            cache.claim(id);
            (void)cache.unpack_device(id, target);
            ctx.synchronize_all();
            (void)cache.harvest_copy_seconds();
        }
        const auto* block = static_cast<const unsigned char*>(cache.host_block(id));
        std::vector<unsigned char> head(4096, 0);
        cudaEvent_t head_fence = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&head_fence, cudaEventDisableTiming));
        const char* failure = nullptr;
        {
            // Declared after the cache: its destructor opens the gate before the cache drains.
            ninfer::test::StreamCopyGate gate;
            gate.launch(ctx.stream);
            CUDA_CHECK(cudaEventRecord(head_fence, ctx.stream));
            const ninfer::HostCopy copy{head.data(), block, head.size()};
            cache.copy_from_entry(id, std::span(&copy, 1), std::span(&head_fence, 1));
            if (!cache.pending_copies_ready() || !cache.copies_ready(id)) {
                failure = "detached head copies gated the entry's admission readiness";
            }
            if (consume) {
                cache.consume(id);
            } else if (!cache.evict_one_unpinned(id) && failure == nullptr) {
                failure = "eviction refused the restored entry";
            }
            (void)cache.harvest_copy_seconds();
            if (failure == nullptr &&
                (cache.snapshot().used_bytes != entry_bytes || !cache.retired_pending() ||
                 cudaEventQuery(head_fence) != cudaErrorNotReady)) {
                failure = "retired block was freed before its detached head copies landed";
            }
            gate.release();
        }
        // The head's fence follows the copy; the block is still allocated until the next reap.
        CUDA_CHECK(cudaEventSynchronize(head_fence));
        CUDA_CHECK(cudaEventDestroy(head_fence));
        if (failure == nullptr && std::memcmp(head.data(), block, head.size()) != 0) {
            failure = "detached head copy did not deliver the entry's bytes";
        }
        const bool freed = wait_pred(
            [&] {
                (void)cache.harvest_copy_seconds();
                return cache.snapshot().used_bytes == 0 && !cache.retired_pending();
            },
            std::chrono::seconds(10));
        if (failure == nullptr && !freed) {
            failure = "retired block was not freed after its detached head copies";
        }
        if (failure != nullptr) {
            source.release();
            destination.release();
            return fail(failure);
        }
    }
    source.release();
    destination.release();
    return 0;
}

// A retired entry is out of every live API: it cannot be pinned again and a late disk
// ticket write is ignored. Its block, once the fence lands, is reaped by the next capture
// rather than costing that capture an eviction.
int test_retired_entry_contract(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto source   = pool.reserve(1);
    source.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, source, 71);
    ctx.synchronize_all();
    const auto prompt_a     = text_prompt(std::vector<ninfer::TokenId>(64, 23));
    const auto prompt_b     = text_prompt(std::vector<ninfer::TokenId>(64, 29));
    std::size_t entry_bytes = 0;
    {
        ninfer::runtime::kv_tiers::KVRamCache probe(8ULL << 20);
        if (capture_text_entry(probe, pool, source, prompt_a, ctx.copy_stream)) {
            return fail("retired-contract probe capture failed");
        }
        ctx.synchronize_all();
        entry_bytes = probe.snapshot().used_bytes;
    }
    ninfer::runtime::kv_tiers::KVRamCache cache(entry_bytes);
    StreamCopyGate gate;
    gate.arm(cache);
    if (capture_text_entry(cache, pool, source, prompt_a, ctx.copy_stream)) {
        return fail("retired-contract capture failed");
    }
    const auto id = cache.fifo_ids().front();
    cache.pin_for_io(id);
    cache.discard(id);
    bool pin_rejected = false;
    try {
        cache.pin_for_io(id);
    } catch (const std::logic_error&) { pin_rejected = true; }
    bool ticket_ignored = true;
    try {
        cache.set_disk_entry_id(id, 7);
    } catch (...) { ticket_ignored = false; }
    cache.unpin_for_io(id);
    gate.release();
    ctx.synchronize_all();
    if (!pin_rejected || !ticket_ignored) {
        return fail("retired entry accepted a new I/O pin or rejected a late ticket write");
    }
    // Nothing has reaped the free block yet; the next capture must do it before allocating.
    const auto before = cache.snapshot();
    if (capture_text_entry(cache, pool, source, prompt_b, ctx.copy_stream)) {
        return fail("capture did not reap the retired block it needed");
    }
    const auto after = cache.snapshot();
    if (after.evictions != before.evictions || after.drops != before.drops ||
        after.entry_count != 1 || after.used_bytes != entry_bytes) {
        return fail("capture over a retired block evicted, dropped or miscounted");
    }
    source.release();
    return 0;
}

// Disk spill pins one source and waits a snapshot of all pending RAM copy events.
// Exercise both orders of that snapshot versus an unrelated executor capture while
// the worker's host wait is held. Only the executor mutates residency; the worker holds
// its source pin and reads the completed host image, as the disk worker does.
int test_ram_worker_wait_with_unrelated_capture(ninfer::DeviceContext& ctx,
                                                ninfer::PagedKVPool& pool) {
    namespace q36    = ninfer::targets::qwen3_6;
    auto source_a    = pool.reserve(1);
    auto source_b    = pool.reserve(1);
    auto destination = pool.reserve(1);
    source_a.materialize_pages(1, ctx.stream);
    source_b.materialize_pages(1, ctx.stream);
    destination.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, source_a, 51);
    fill_logical_pages(pool, source_b, 117);
    ctx.synchronize_all();
    const auto prompt_a = text_prompt(std::vector<ninfer::TokenId>(64, 21));
    const auto prompt_b = text_prompt(std::vector<ninfer::TokenId>(64, 39));
    for (const bool capture_before_snapshot : {false, true}) {
        ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
        StreamCopyGate unrelated_gate;
        if (capture_text_entry(cache, pool, source_a, prompt_a, ctx.copy_stream)) {
            return fail("worker wait initial RAM capture failed");
        }
        const auto id_a      = cache.fifo_ids().front();
        const auto capture_b = [&] {
            // A's worker wait is held on the host, so an API checker can inspect this DMA
            // before B's completion callback holds its record fence.
            unrelated_gate.arm(cache);
            return capture_text_entry(cache, pool, source_b, prompt_b, ctx.stream);
        };
        if (capture_before_snapshot && capture_b()) {
            return fail("worker wait second RAM capture failed");
        }
        cache.test_hold_copy_sync(true);
        std::exception_ptr worker_error;
        int worker_mismatches = 0;
        std::jthread worker([&] {
            bool pinned = false;
            try {
                cache.pin_for_io(id_a);
                pinned = true;
                cache.wait_pending_copies();
                const auto image  = cache.host_kv(id_a);
                worker_mismatches = expect_host_page_major_layout(
                    image.text, pool, image.text_pages, 51, "worker completed D2H image");
                cache.unpin_for_io(id_a);
                pinned = false;
            } catch (...) {
                worker_error = std::current_exception();
                if (pinned) { cache.unpin_for_io(id_a); }
            }
        });

        struct ReleaseBeforeJoin {
            ninfer::runtime::kv_tiers::KVRamCache& cache;
            StreamCopyGate& unrelated_gate;

            ~ReleaseBeforeJoin() {
                cache.test_hold_copy_sync(false);
                unrelated_gate.release();
            }
        } release_before_join{cache, unrelated_gate};

        const auto snapshot_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (cache.test_io_pins(id_a) != 2 &&
               std::chrono::steady_clock::now() < snapshot_deadline) {
            std::this_thread::yield();
        }
        if (cache.test_io_pins(id_a) != 2) {
            return fail("disk-style worker did not pin its pending-event snapshot");
        }
        if (!capture_before_snapshot && capture_b()) {
            return fail("executor could not capture while worker waited for D2H");
        }
        const auto id_b = cache.fifo_ids().back();
        if (cache.test_io_pins(id_b) != (capture_before_snapshot ? 1U : 0U)) {
            return fail("worker event snapshot included the wrong capture generation");
        }
        if (cache.copies_ready(id_b)) {
            return fail("gated unrelated capture unexpectedly completed its record fence");
        }
        // The executor's own blocking wait overlaps the worker's: its snapshot is the third
        // pin on A (worker lease, worker snapshot, executor snapshot).
        bool observed_wait = false;
        std::jthread controller([&] {
            observed_wait =
                wait_pred([&] { return cache.test_io_pins(id_a) == 3; }, std::chrono::seconds(10));
            cache.test_hold_copy_sync(false);
            unrelated_gate.release();
        });
        cache.wait_pending_copies();
        controller.join();
        worker.join();
        if (worker_error) { std::rethrow_exception(worker_error); }
        (void)cache.harvest_copy_seconds();
        if (!observed_wait || worker_mismatches != 0 || cache.test_io_pins(id_a) != 0 ||
            cache.test_io_pins(id_b) != 0 || cache.test_pending_copy_count() != 0 ||
            cache.snapshot().captures != 2 || cache.snapshot().entry_count != 2) {
            return fail("overlapping worker/executor copy waits lost residency, bytes, or pins");
        }
        for (const auto id : {id_a, id_b}) {
            cache.claim(id);
            ninfer::runtime::kv_tiers::RamRestoreTarget target;
            target.text           = &destination;
            target.text_pool      = &pool;
            target.text_dst_pages = 1;
            target.stream         = ctx.copy_stream;
            (void)cache.unpack_device(id, target);
            cache.consume(id);
            if (expect_logical_pages(pool, destination, id == id_a ? 51 : 117,
                                     "restore after overlapping worker waits")) {
                return 1;
            }
        }
    }
    return 0;
}

// Explore every edge of a finite RAM lifecycle model. IDs and cumulative counters are
// intentionally not state keys: they do not affect admission or matching, but every
// replay checks their observable ordering and exact counter deltas. This is bounded
// state coverage, not a claim about arbitrary thread schedules or CUDA instructions.
int test_bounded_ram_lifecycle(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;

    struct Entry {
        int key;
        bool pending;
    };

    struct State {
        std::vector<Entry> entries;
        int claimed = -1;
    };

    std::size_t resident_limit = 1;

    enum Op {
        CaptureA,
        CaptureB,
        ClaimA,
        ClaimB,
        Cancel,
        Restore,
        RestoreHarvest,
        Evict,
        Harvest,
        OpCount
    };

    const char* names[] = {"capture A",
                           "capture B",
                           "claim A",
                           "claim B",
                           "cancel",
                           "restore/consume",
                           "restore/harvest/consume",
                           "evict",
                           "harvest"};
    const auto key_for  = [](const State& state) {
        std::string key(1, static_cast<char>('0' + state.claimed + 1));
        for (const auto& entry : state.entries) {
            key.push_back(static_cast<char>('A' + entry.key));
            key.push_back(entry.pending ? '1' : '0');
        }
        return key;
    };
    const auto first_match = [](const State& state, int key) {
        for (int i = 0; i < static_cast<int>(state.entries.size()); ++i) {
            if (i != state.claimed && state.entries[i].key == key) { return i; }
        }
        return -1;
    };
    const auto oldest = [](const State& state) {
        for (int i = 0; i < static_cast<int>(state.entries.size()); ++i) {
            if (i != state.claimed) { return i; }
        }
        return -1;
    };
    const auto erase = [](State& state, int i) {
        state.entries.erase(state.entries.begin() + i);
        if (state.claimed == i) {
            state.claimed = -1;
        } else if (state.claimed > i) {
            --state.claimed;
        }
    };
    const auto transition = [&](State state, Op op) -> std::optional<State> {
        if (op == CaptureA || op == CaptureB) {
            if (state.entries.size() == resident_limit) {
                const int victim = oldest(state);
                if (victim == -1) { return state; }
                erase(state, victim);
            }
            state.entries.push_back({op == CaptureA ? 0 : 1, true});
        } else if (op == ClaimA || op == ClaimB) {
            if (state.claimed != -1) { return std::nullopt; }
            state.claimed = first_match(state, op == ClaimA ? 0 : 1);
            if (state.claimed == -1) { return std::nullopt; }
        } else if (op == Cancel) {
            if (state.claimed == -1) { return std::nullopt; }
            state.claimed = -1;
        } else if (op == Restore || op == RestoreHarvest) {
            if (state.claimed == -1) { return std::nullopt; }
            erase(state, state.claimed);
            if (op == RestoreHarvest) {
                for (auto& entry : state.entries) { entry.pending = false; }
            }
        } else if (op == Evict) {
            const int victim = oldest(state);
            if (victim == -1) { return std::nullopt; }
            erase(state, victim);
        } else {
            for (auto& entry : state.entries) { entry.pending = false; }
        }
        return state;
    };

    auto source_a    = pool.reserve(1);
    auto source_b    = pool.reserve(1);
    auto destination = pool.reserve(1);
    source_a.materialize_pages(1, ctx.stream);
    source_b.materialize_pages(1, ctx.stream);
    destination.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, source_a, 31);
    fill_logical_pages(pool, source_b, 97);
    ctx.synchronize_all();
    const std::array prompts = {text_prompt(std::vector<ninfer::TokenId>(64, 17)),
                                text_prompt(std::vector<ninfer::TokenId>(64, 29))};
    const std::array chains  = {q36::detail::prefix_hash_chain(prompts[0]),
                                q36::detail::prefix_hash_chain(prompts[1])};
    std::size_t entry_bytes  = 0;
    {
        ninfer::runtime::kv_tiers::KVRamCache probe(8ULL << 20);
        if (capture_text_entry(probe, pool, source_a, prompts[0], ctx.copy_stream)) {
            return fail("RAM lifecycle probe capture failed");
        }
        probe.wait_pending_copies();
        entry_bytes = probe.snapshot().used_bytes;
    }
    std::size_t edges = 0;
    const auto replay = [&](const std::vector<Op>& path) {
        ninfer::runtime::kv_tiers::KVRamCache cache(resident_limit * entry_bytes);
        State model;
        std::vector<std::uint64_t> ids;
        std::uint64_t captures = 0, restores = 0, evictions = 0, drops = 0;
        const auto mismatch = [&](const char* what) {
            std::cerr << "RAM lifecycle (" << resident_limit << " slots) " << what << ":";
            for (const auto op : path) { std::cerr << ' ' << names[op] << ';'; }
            std::cerr << '\n';
            return 1;
        };
        for (const Op op : path) {
            // The model's copies are pending until harvested, not in flight: retirement frees
            // a block at once only after its DMA has landed.
            ctx.synchronize_all();
            if (op == CaptureA || op == CaptureB) {
                const int victim   = oldest(model);
                const bool dropped = model.entries.size() == resident_limit && victim == -1;
                if (model.entries.size() == resident_limit && !dropped) {
                    ids.erase(ids.begin() + victim);
                    ++evictions;
                }
                const int key = op == CaptureA ? 0 : 1;
                const bool capture_failed =
                    capture_text_entry(cache, pool, key == 0 ? source_a : source_b, prompts[key],
                                       ctx.copy_stream) != 0;
                if (capture_failed != dropped) {
                    return mismatch("capture result differs from oracle");
                }
                if (dropped) {
                    ++drops;
                } else {
                    ids.push_back(cache.fifo_ids().back());
                    ++captures;
                }
            } else if (op == ClaimA || op == ClaimB) {
                cache.claim(ids[first_match(model, op == ClaimA ? 0 : 1)]);
            } else if (op == Cancel) {
                cache.release(ids[model.claimed]);
            } else if (op == Restore || op == RestoreHarvest) {
                const int selected = model.claimed;
                ninfer::runtime::kv_tiers::RamRestoreTarget target;
                target.text           = &destination;
                target.text_pool      = &pool;
                target.text_dst_pages = 1;
                target.reuse          = ninfer::PrefixReusePath::AppendAtFrontier;
                target.reuse_base     = 64;
                target.stream         = ctx.copy_stream;
                const auto host       = cache.unpack_device(ids[selected], target);
                ctx.synchronize_all();
                if (op == RestoreHarvest) { (void)cache.harvest_copy_seconds(); }
                cache.consume(ids[selected]);
                if (host.execution_frontier != 64 || host.ledger.size() != 65 ||
                    !std::equal(prompts[model.entries[selected].key].token_ids.begin(),
                                prompts[model.entries[selected].key].token_ids.end(),
                                host.ledger.begin()) ||
                    expect_logical_pages(pool, destination,
                                         model.entries[selected].key == 0 ? 31 : 97,
                                         "RAM lifecycle restore")) {
                    return mismatch("restored source corrupted");
                }
                ids.erase(ids.begin() + selected);
                ++restores;
            } else if (op == Evict) {
                const int victim = oldest(model);
                if (!cache.evict_one_unpinned(ids[victim])) { return mismatch("eviction failed"); }
                ids.erase(ids.begin() + victim);
                ++evictions;
            } else {
                (void)cache.harvest_copy_seconds();
            }
            model               = *transition(model, op);
            const auto snapshot = cache.snapshot();
            if (cache.fifo_ids() != ids || snapshot.entry_count != model.entries.size() ||
                snapshot.used_bytes != entry_bytes * model.entries.size() ||
                snapshot.captures != captures || snapshot.restores != restores ||
                snapshot.evictions != evictions || snapshot.drops != drops) {
                return mismatch("FIFO/accounting differs from oracle");
            }
            const auto expected_pending = static_cast<std::size_t>(std::count_if(
                model.entries.begin(), model.entries.end(), [](Entry e) { return e.pending; }));
            if (cache.test_pending_copy_count() != expected_pending) {
                return mismatch("copy retirement differs from oracle");
            }
            const int victim           = oldest(model);
            const auto expected_victim = victim < 0 ? std::optional<std::uint64_t>{}
                                                    : std::optional<std::uint64_t>{ids[victim]};
            if (oldest_unpinned(cache) != expected_victim) {
                return mismatch("eviction selected a claimed source or changed FIFO order");
            }
            for (int key = 0; key < 2; ++key) {
                const auto match =
                    cache.plan_match(q36::detail::prefix_query(prompts[key], chains[key]));
                const int expected = first_match(model, key);
                if ((expected < 0) != !match ||
                    (match && (match->entry_id != ids[expected] || match->reuse_base != 64 ||
                               match->reuse != ninfer::PrefixReusePath::AppendAtFrontier))) {
                    return mismatch("match differs from oracle");
                }
            }
            for (int i = 0; i < static_cast<int>(ids.size()); ++i) {
                if (cache.is_claimed(ids[i]) != (model.claimed == i)) {
                    return mismatch("claim ownership differs from oracle");
                }
            }
        }
        return 0;
    };

    struct Node {
        State state;
        std::vector<Op> path;
    };

    for (resident_limit = 1; resident_limit <= 3; ++resident_limit) {
        edges = 0;
        std::vector<Node> nodes{{State{}, {}}};
        std::unordered_set<std::string> visited{key_for(State{})};
        for (std::size_t cursor = 0; cursor < nodes.size(); ++cursor) {
            // Appending nodes may invalidate references into the queue.
            const Node node = nodes[cursor];
            for (int value = 0; value < OpCount; ++value) {
                const Op op     = static_cast<Op>(value);
                const auto next = transition(node.state, op);
                if (!next) { continue; }
                auto path = node.path;
                path.push_back(op);
                if (replay(path)) { return 1; }
                ++edges;
                if (visited.insert(key_for(*next)).second) {
                    nodes.push_back({*next, std::move(path)});
                }
            }
        }
        std::cout << "RAM lifecycle explored " << nodes.size() << " states and " << edges
                  << " transitions (" << resident_limit
                  << " slots, two keys, one claim, pending/harvested copies)\n";
    }
    return 0;
}

int test_oversized_capture_preserves_fifo(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto alloc    = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, alloc, 37);
    ctx.synchronize_all();
    const auto small     = text_prompt(std::vector<ninfer::TokenId>(64, 17));
    std::size_t capacity = 0;
    {
        ninfer::runtime::kv_tiers::KVRamCache probe(8ULL << 20);
        if (capture_text_entry(probe, pool, alloc, small, ctx.copy_stream)) {
            return fail("oversized capture fixture failed");
        }
        probe.wait_pending_copies();
        capacity = probe.snapshot().used_bytes;
    }
    ninfer::runtime::kv_tiers::KVRamCache cache(capacity);
    if (capture_text_entry(cache, pool, alloc, small, ctx.copy_stream)) {
        return fail("small capture did not fit its measured capacity");
    }
    cache.wait_pending_copies();
    const auto before = cache.snapshot();
    alloc.materialize_pages(2, ctx.stream);
    ctx.synchronize_all();
    const auto large = text_prompt(std::vector<ninfer::TokenId>(128, 29));
    if (capture_text_entry(cache, pool, alloc, large, ctx.copy_stream) == 0) {
        return fail("oversized RAM capture unexpectedly succeeded");
    }
    const auto after = cache.snapshot();
    if (after.entry_count != before.entry_count || after.used_bytes != before.used_bytes ||
        after.evictions != before.evictions || after.drops != before.drops + 1 ||
        !cache.plan_match(
            q36::detail::prefix_query(small, q36::detail::prefix_hash_chain(small)))) {
        return fail("oversized RAM capture evicted a resident or counted multiple drops");
    }
    return 0;
}

int test_live_credit_allocation_failure() {
    namespace q36                  = ninfer::targets::qwen3_6;
    constexpr std::size_t capacity = 1ULL << 20;
    int failures                   = 0;
    for (const bool relocate : {false, true}) {
        bool completed         = false;
        bool exercised_failure = false;
        for (int stage = 0; stage < 16 && !completed; ++stage) {
            ninfer::runtime::kv_tiers::KVRamCache cache(capacity);
            std::pair<void*, std::size_t> original;
            std::pair<void*, std::size_t> blocker;
            if (relocate) {
                if (!cache.reserve_live_credit(1, 256) || !cache.reserve_live_credit(2, 256)) {
                    return fail("credit allocation fixture could not reserve its credits");
                }
                original = cache.live_credit_view(1);
                blocker  = cache.live_credit_view(2);
                std::memset(original.first, 0x5a, original.second);
                std::memset(blocker.first, 0xa5, blocker.second);
            }
            const auto before                 = cache.snapshot().used_bytes;
            credit_allocation_failed          = false;
            credit_allocations_before_failure = stage;
            bool escaped                      = false;
            bool reserved                     = false;
            try {
                reserved = cache.reserve_live_credit(1, 512);
            } catch (const std::bad_alloc&) { escaped = true; }
            credit_allocations_before_failure = -1;
            if (credit_allocation_failed) {
                exercised_failure = true;
                if (escaped || reserved || cache.snapshot().used_bytes != before) {
                    failures +=
                        fail("credit metadata pressure escaped or changed secured capacity");
                }
                if (relocate) {
                    const auto current   = cache.live_credit_view(1);
                    const auto peer      = cache.live_credit_view(2);
                    const auto unchanged = [](const auto& view, unsigned char value) {
                        const auto bytes =
                            std::span(static_cast<const unsigned char*>(view.first), view.second);
                        return std::all_of(bytes.begin(), bytes.end(),
                                           [value](auto byte) { return byte == value; });
                    };
                    if (current != original || peer != blocker || !unchanged(current, 0x5a) ||
                        !unchanged(peer, 0xa5)) {
                        failures += fail("failed credit relocation changed existing ownership");
                    }
                }
                if (!cache.reserve_live_credit(1, 512)) {
                    failures += fail("credit funding did not recover after metadata pressure");
                }
            } else {
                completed = reserved && !escaped;
            }
            cache.release_live_credit(1);
            if (relocate) { cache.release_live_credit(2); }
            // Snapshot counters cannot expose a provisional arena block leaked before credit
            // publication. Reusing the complete arena checks the allocation ownership itself.
            if (!cache.reserve_live_credit(3, capacity)) {
                failures += fail("failed credit publication leaked pinned arena capacity");
            }
            cache.release_live_credit(3);
        }
        if (!completed || !exercised_failure) {
            failures += fail("credit allocation regression did not exercise failure and success");
        }
    }
    return failures;
}

int test_live_credit_invalidates_unclaimed_match(ninfer::DeviceContext& ctx,
                                                 ninfer::PagedKVPool& pool) {
    namespace q36                  = ninfer::targets::qwen3_6;
    constexpr std::size_t capacity = 1ULL << 20;
    auto alloc                     = pool.reserve(1);
    alloc.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, alloc, 37);
    ctx.synchronize_all();
    const auto prompt = text_prompt(std::vector<ninfer::TokenId>(64, 17));
    const auto hashes = q36::detail::prefix_hash_chain(prompt);
    for (const bool claimed : {false, true}) {
        for (const bool fits : {false, true}) {
            ninfer::runtime::kv_tiers::KVRamCache cache(capacity);
            if (capture_text_entry(cache, pool, alloc, prompt, ctx.copy_stream)) {
                return fail("live credit capture fixture failed");
            }
            cache.wait_pending_copies();
            const auto match = cache.plan_match(q36::detail::prefix_query(prompt, hashes));
            if (!match) { return fail("live credit fixture has no reuse match"); }
            if (claimed) { cache.claim(match->entry_id); }
            const auto version  = cache.index_version();
            const bool reserved = cache.reserve_live_credit(1, capacity + (fits ? 0 : 256));
            if (reserved != (fits && !claimed)) {
                return fail("live credit reservation violated contiguous capacity or claim");
            }
            if (claimed) {
                if (cache.index_version() != version || !cache.is_claimed(match->entry_id)) {
                    return fail("live credit reservation retired a claimed source");
                }
                cache.release(match->entry_id);
            } else if (!fits) {
                // A credit larger than the whole arena can never fit, so it evicts nothing.
                if (cache.index_version() != version ||
                    !cache.plan_match(q36::detail::prefix_query(prompt, hashes))) {
                    return fail("a live credit that could never fit invalidated a retained match");
                }
            } else if (cache.index_version() == version ||
                       cache.plan_match(q36::detail::prefix_query(prompt, hashes))) {
                return fail("live credit reservation did not invalidate the evicted match");
            }
            cache.release_live_credit(1);
        }
    }
    return 0;
}

int test_claimed_capacity_capture_preserves_fifo(ninfer::DeviceContext& ctx,
                                                 ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto alloc    = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    const auto small        = text_prompt(std::vector<ninfer::TokenId>(64, 17));
    const auto large        = text_prompt(std::vector<ninfer::TokenId>(128, 29));
    std::size_t small_bytes = 0;
    std::size_t large_bytes = 0;
    {
        ninfer::runtime::kv_tiers::KVRamCache probe(8ULL << 20);
        if (capture_text_entry(probe, pool, alloc, small, ctx.copy_stream)) {
            return fail("protected capacity fixture failed");
        }
        probe.wait_pending_copies();
        small_bytes = probe.snapshot().used_bytes;
        alloc.materialize_pages(2, ctx.stream);
        if (capture_text_entry(probe, pool, alloc, large, ctx.copy_stream)) {
            return fail("protected capacity large fixture failed");
        }
        probe.wait_pending_copies();
        large_bytes = probe.snapshot().used_bytes - small_bytes;
    }
    if (large_bytes <= small_bytes || large_bytes > 2 * small_bytes) {
        return fail("protected capacity fixture has unsuitable image sizes");
    }
    alloc.release();
    alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    // Two residents exercise insufficient unclaimed bytes. Three residents with
    // the middle claimed exercise enough bytes split across noncontiguous gaps.
    for (const std::size_t residents : {2U, 3U}) {
        ninfer::runtime::kv_tiers::KVRamCache cache(residents * small_bytes);
        std::vector<q36::PreparedPromptData> prompts;
        std::vector<std::uint64_t> ids;
        for (std::size_t i = 0; i < residents; ++i) {
            prompts.push_back(text_prompt(std::vector<ninfer::TokenId>(64, 17 + i)));
            if (capture_text_entry(cache, pool, alloc, prompts.back(), ctx.copy_stream)) {
                return fail("protected capacity resident capture failed");
            }
            const auto match = cache.plan_match(q36::detail::prefix_query(
                prompts.back(), q36::detail::prefix_hash_chain(prompts.back())));
            if (!match) { return fail("protected capacity resident did not match"); }
            ids.push_back(match->entry_id);
        }
        cache.wait_pending_copies();
        cache.claim(ids[residents - 2]);
        const auto before = cache.snapshot();
        alloc.materialize_pages(2, ctx.stream);
        if (capture_text_entry(cache, pool, alloc, large, ctx.copy_stream) == 0) {
            return fail("protected capacity admitted an impossible capture");
        }
        cache.release(ids[residents - 2]);
        const auto after = cache.snapshot();
        if (after.entry_count != before.entry_count || after.used_bytes != before.used_bytes ||
            after.evictions != before.evictions || after.drops != before.drops + 1) {
            return fail("impossible capture evicted residents around a claimed entry");
        }
        for (const auto& prompt : prompts) {
            if (!cache.plan_match(
                    q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
                return fail("protected capacity capture lost a reusable resident");
            }
        }
        if (capture_text_entry(cache, pool, alloc, large, ctx.copy_stream)) {
            return fail("released claim still prevented a feasible capture");
        }
        cache.wait_pending_copies();
        alloc.release();
        alloc = pool.reserve(2);
        alloc.materialize_pages(1, ctx.stream);
    }
    alloc.release();
    return 0;
}

// The blocking copy wait (disk worker, may-block reclaim) syncs with the mutex released;
// consume, discard, eviction and harvest never sync at all.
int test_ram_copy_sync_does_not_hold_io_mutex(ninfer::DeviceContext& ctx,
                                              ninfer::PagedKVPool& pool) {
    namespace q36 = ninfer::targets::qwen3_6;
    auto alloc    = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    const auto prompt = text_prompt({10, 11, 12, 13});
    ninfer::runtime::kv_tiers::KVRamCache cache(8ULL << 20);
    if (capture_text_entry(cache, pool, alloc, prompt, ctx.copy_stream) != 0) {
        alloc.release();
        return fail("copy-sync capture failed");
    }
    ctx.synchronize_all();
    cache.test_hold_copy_sync(true);
    std::thread worker([&] { cache.wait_pending_copies(); });
    if (!wait_pred([&] { return cache.test_copy_sync_entered(); }, std::chrono::seconds(10))) {
        cache.test_hold_copy_sync(false);
        worker.join();
        alloc.release();
        return fail("copy-sync wait hold was not reached");
    }
    // A snapshot that waits on the held sync is released by the watchdog and fails.
    std::atomic<bool> done{false};
    std::atomic<bool> fired{false};
    std::jthread watchdog([&] {
        if (!wait_pred([&] { return done.load(); }, std::chrono::seconds(10))) {
            fired.store(true);
            cache.test_hold_copy_sync(false);
        }
    });
    (void)cache.snapshot();
    done.store(true);
    watchdog.join();
    cache.test_hold_copy_sync(false);
    worker.join();
    alloc.release();
    if (fired.load()) { return fail("snapshot waited on wait_pending_copies CUDA sync"); }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--fatal-cache-event") == 0) {
        const rlimit no_core{0, 0};
        (void)::setrlimit(RLIMIT_CORE, &no_core);
        ninfer::runtime::kv_tiers::check_cache_cuda_event_allocation(cudaErrorLaunchFailure);
        return 1;
    }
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
    if (argc == 3 && std::strcmp(argv[1], "--case") == 0 &&
        std::strcmp(argv[2], "credit-allocation") == 0) {
        return test_live_credit_allocation_failure();
    }


    auto paged_plan = plan_paged_cache(10, 10, 2,
                                       {{ninfer::DType::I8, 64, 2},
                                        {ninfer::DType::I8, 64, 2},
                                        {ninfer::DType::FP16, 1, 2},
                                        {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena paged_arena(paged_plan.bytes);
    ninfer::PagedKVPool paged_pool({paged_arena.base(), paged_arena.capacity()}, paged_plan.layout);
    if (argc == 3 && std::strcmp(argv[1], "--case") == 0 && std::strcmp(argv[2], "copies") == 0) {
        return test_two_pending_loads_fold_as_loads(ctx, paged_pool) +
               test_stream_wait_does_not_block_host(ctx, paged_pool) +
               test_failed_unpack_fences_enqueued_reads(ctx, paged_pool);
    }

    auto keep = paged_pool.reserve(3);
    keep.materialize_pages(3);
    failures += round_trip_pool(ctx, paged_pool, 6, 6, 3, "INT8 fragmented PageMajor");
    auto scrambled = paged_pool.reserve(3);
    scrambled.materialize_pages(3);
    // Physical IDs are assigned from the free list; force a logical order that is not physical
    // order by packing the live mapping after a fragmented take. The round-trip above already
    // used non-contiguous IDs {0,1,2,6,7,8}-style after the reserved 3-page keep.
    keep.release();
    scrambled.release();

    auto consecutive_physical = paged_pool.reserve(4);
    consecutive_physical.materialize_pages(4);
    fill_logical_pages(paged_pool, consecutive_physical, 9);
    {
        auto ids = consecutive_physical.page_ids();
        if (ids.size() >= 3 && ids[1] + 1 == ids[2] && ids[0] + 1 != ids[1]) {
            // logical 1..2 is a physical run that is not a prefix of the logical sequence
        }
        const std::size_t image_bytes =
            ninfer::paged_kv_host_image_bytes(paged_pool, consecutive_physical.mapped_page_count());
        ninfer::HostPinnedArena host(std::max<std::size_t>(image_bytes, 256));
        void* image = host.try_alloc(image_bytes, 256);
        ninfer::pack_paged_kv_allocation_to_host(consecutive_physical, paged_pool, image,
                                                 ctx.stream);
        ctx.synchronize_all();
        consecutive_physical.release();
        auto restored = paged_pool.reserve(4);
        restored.materialize_pages(4);
        ninfer::unpack_paged_kv_allocation_from_host(restored, paged_pool, image, 4, 4, ctx.stream);
        ctx.synchronize_all();
        failures += expect_logical_pages(paged_pool, restored, 9, "no zero_pages sort");
        restored.release();
    }

    auto partial = paged_pool.reserve(3);
    partial.materialize_tokens(70);
    failures += expect_size(partial.mapped_page_count(), 2, "partial tail page count");
    fill_logical_pages(paged_pool, partial, 11);
    {
        const std::uint32_t captured  = partial.mapped_page_count();
        const std::size_t image_bytes = ninfer::paged_kv_host_image_bytes(paged_pool, captured);
        ninfer::HostPinnedArena host(std::max<std::size_t>(image_bytes, 256));
        void* image = host.try_alloc(image_bytes, 256);
        ninfer::pack_paged_kv_allocation_to_host(partial, paged_pool, image, ctx.stream);
        ctx.synchronize_all();
        partial.release();
        auto restored = paged_pool.reserve(3);
        restored.materialize_pages(2);
        ninfer::unpack_paged_kv_allocation_from_host(restored, paged_pool, image, captured, 2,
                                                     ctx.stream);
        ctx.synchronize_all();
        failures += expect_logical_pages(paged_pool, restored, 11, "partial tail page");
        restored.release();
    }

    auto head_major_plan = plan_paged_cache(8, 8, 1, {{ninfer::DType::BF16, 16, 4}},
                                            ninfer::PagedKVPlaneOrder::HeadMajor);
    ninfer::DeviceArena head_major_arena(head_major_plan.bytes);
    ninfer::PagedKVPool head_major_pool({head_major_arena.base(), head_major_arena.capacity()},
                                        head_major_plan.layout);
    failures += round_trip_pool(ctx, head_major_pool, 3, 3, 21, "HeadMajor Hkv>1 count>1");

    auto bf16_plan =
        plan_paged_cache(8, 8, 2, {{ninfer::DType::BF16, 32, 2}, {ninfer::DType::BF16, 32, 2}});
    ninfer::DeviceArena bf16_arena(bf16_plan.bytes);
    ninfer::PagedKVPool bf16_pool({bf16_arena.base(), bf16_arena.capacity()}, bf16_plan.layout);
    failures += round_trip_pool(ctx, bf16_pool, 3, 3, 17, "BF16 PageMajor");

    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 2,
                                                               .conv_channels  = 8,
                                                               .conv_width     = 4,
                                                               .value_heads    = 2,
                                                               .value_head_dim = 4,
                                                               .key_head_dim   = 3,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);
    {
        gdn.zero_slot(0, ctx.stream);
        ctx.synchronize_all();
        const ninfer::Tensor conv = gdn.conv_slot(0, 0);
        std::vector<unsigned char> pattern(conv.bytes());
        for (std::size_t i = 0; i < pattern.size(); ++i) {
            pattern[i] = static_cast<unsigned char>(i * 3 + 1);
        }
        CUDA_CHECK(cudaMemcpy(conv.data, pattern.data(), pattern.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
        const ninfer::Tensor rec = gdn.recurrent_slot(1, 0);
        std::vector<unsigned char> rec_pattern(rec.bytes(), 0xab);
        CUDA_CHECK(
            cudaMemcpy(rec.data, rec_pattern.data(), rec_pattern.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
        std::vector<unsigned char> conv_host(gdn.conv_host_image_bytes());
        std::vector<unsigned char> rec_host(gdn.recurrent_host_image_bytes());
        gdn.pack_slot_to_host(0, conv_host.data(), rec_host.data(), ctx.stream);
        ctx.synchronize_all();
        gdn.unpack_slot_from_host(2, conv_host.data(), rec_host.data(), ctx.stream);
        ctx.synchronize_all();
        std::vector<unsigned char> conv_out(conv.bytes());
        CUDA_CHECK(cudaMemcpy(conv_out.data(), gdn.conv_slot(0, 2).data, conv_out.size(),
                              cudaMemcpyDeviceToHost));
        if (conv_out != pattern) {
            ++failures;
            std::cerr << "GDN conv host round-trip across slots failed\n";
        }
        std::vector<unsigned char> rec_out(rec.bytes());
        CUDA_CHECK(cudaMemcpy(rec_out.data(), gdn.recurrent_slot(1, 2).data, rec_out.size(),
                              cudaMemcpyDeviceToHost));
        if (rec_out != rec_pattern) {
            ++failures;
            std::cerr << "GDN recurrent host round-trip across slots failed\n";
        }
    }

    ninfer::LayoutBuilder cyclic_builder;
    const auto cyclic_layout = ninfer::plan_cyclic_kv_cache(cyclic_builder, 2, 32, 2, 8, 3);
    ninfer::DeviceArena cyclic_arena(cyclic_builder.finish(256));
    ninfer::CyclicKVCache cyclic({cyclic_arena.base(), cyclic_arena.capacity()}, cyclic_layout);
    {
        std::vector<unsigned char> source_state(cyclic.lane_host_bytes(), 0x5a);
        cyclic.copy_lane_from_host(source_state.data(), 0, ctx.stream);
        ctx.synchronize_all();
        ninfer::CyclicKVCacheLayerView layer = cyclic.layer_view(0);
        std::vector<unsigned char> k_pattern(layer.k.slice(3, 0, 1).bytes(), 0x3c);
        CUDA_CHECK(cudaMemcpy(layer.k.slice(3, 0, 1).data, k_pattern.data(), k_pattern.size(),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
        std::vector<unsigned char> v_pattern(layer.v.slice(3, 0, 1).bytes(), 0x4d);
        CUDA_CHECK(cudaMemcpy(layer.v.slice(3, 0, 1).data, v_pattern.data(), v_pattern.size(),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
        std::vector<unsigned char> host(cyclic.lane_host_bytes());
        cyclic.copy_lane_to_host(0, host.data(), ctx.stream);
        ctx.synchronize_all();
        cyclic.copy_lane_from_host(host.data(), 2, ctx.stream);
        ctx.synchronize_all();
        std::vector<unsigned char> k_out(k_pattern.size());
        CUDA_CHECK(cudaMemcpy(k_out.data(), cyclic.layer_view(0).k.slice(3, 2, 1).data,
                              k_out.size(), cudaMemcpyDeviceToHost));
        std::vector<unsigned char> v_out(v_pattern.size());
        CUDA_CHECK(cudaMemcpy(v_out.data(), cyclic.layer_view(0).v.slice(3, 2, 1).data,
                              v_out.size(), cudaMemcpyDeviceToHost));
        if (k_out != k_pattern || v_out != v_pattern) {
            ++failures;
            std::cerr << "DFlash cyclic host round-trip across lanes failed\n";
        }
    }

    failures += test_system_prompt_retention(ctx, paged_pool);
    failures += test_live_credit_probe_keeps_prefixes(ctx, paged_pool);
    failures += test_kv_ram_index(ctx, paged_pool);
    failures += test_unpack_consume_and_drop(ctx, paged_pool);
    failures += test_frontier_beats_checkpoint(ctx, paged_pool);
    failures += test_asymmetric_fifo(ctx, paged_pool);
    failures += test_fifo_consume_middle(ctx, paged_pool);
    failures += test_fifo_evict_after_middle_consume(ctx, paged_pool);
    failures += test_prefix_unpack_preserves_tail(ctx, paged_pool);
    failures += test_consume_reaps_for_next_capture(ctx, paged_pool);
    failures += test_copies_ready_query(ctx, paged_pool);
    failures += test_copy_compute_stream_overlap(ctx, paged_pool);
    failures += test_unpack_without_harvest_keeps_save_and_load(ctx, paged_pool);
    failures += test_consume_without_harvest_clears_pending(ctx, paged_pool);
    failures += test_consume_after_unpack_folds_load(ctx, paged_pool);
    failures += test_two_pending_loads_fold_as_loads(ctx, paged_pool);
    failures += test_stream_wait_does_not_block_host(ctx, paged_pool);
    failures += test_failed_unpack_fences_enqueued_reads(ctx, paged_pool);
    failures += test_event_overlap_unpack(ctx, paged_pool);
    failures += test_irregular_page_major_runs(ctx);
    failures += test_restore_throw_then_replay(ctx, paged_pool);
    failures += test_destructor_with_inflight_copies(ctx, paged_pool);
    failures += test_destructor_under_allocation_pressure(ctx, paged_pool);
    failures += test_copy_event_allocation_recovery(ctx, paged_pool);
    failures += test_unready_ram_image_does_not_shadow_usable_image(ctx, paged_pool);
    failures += test_spill_drop_keeps_indexed_source(ctx, paged_pool);
    for (const auto mode : {FullStateRestore::Frontier, FullStateRestore::Cut,
                            FullStateRestore::Rewrite, FullStateRestore::Drop}) {
        failures += test_full_state_image(ctx, mode);
    }
    failures += test_context_checkpoint_middle_head(ctx);
    failures += test_context_checkpoint_two_ram_entries(ctx);
    failures += test_context_checkpoint_ladder_beats_rewrite(ctx);
    failures += test_context_checkpoint_equal_execution_is_append(ctx);
    failures += test_context_checkpoint_hash_mismatch(ctx);
    failures += test_context_checkpoint_rollback_recapture(ctx);
    failures += test_context_checkpoint_consume_waits_copies(ctx);
    failures += test_context_checkpoint_catch_up_frontier(ctx);
    failures += test_turn_rollback_kind_roundtrip(ctx);
    failures += test_mixed_checkpoint_gdn_isolation(ctx);
    failures += test_context_checkpoint_dflash_cyclic_isolation(ctx);
    failures += test_same_f_rewrite_beats_ram_rollback(ctx);
    failures += test_rollback_skips_ahead_rewrite_gdn(ctx);
    failures += test_c2_lane1_rollback_slot_isolation(ctx);
    failures += test_rollback_head_gdn_geometry_mismatch(ctx);
    failures += test_context_checkpoint_same_f_fifo_first_wins(ctx);
    failures += test_failed_second_capture_discards_first(ctx, paged_pool);
    failures += test_discard_first_of_two_captures_keeps_second(ctx, paged_pool);
    failures += test_copy_snapshot_allocation_failure(ctx, paged_pool);
    failures += test_restore_metadata_failure_after_dma(ctx, paged_pool);
    failures += test_capture_metadata_failure_drops_after_dma(ctx, paged_pool);
    failures += test_retired_block_waits_for_fence_and_pins(ctx, paged_pool);
    failures += test_detached_head_copies_keep_block(ctx, paged_pool);
    failures += test_retired_entry_contract(ctx, paged_pool);
    failures += test_ram_worker_wait_with_unrelated_capture(ctx, paged_pool);
    failures += test_bounded_ram_lifecycle(ctx, paged_pool);
    failures += test_oversized_capture_preserves_fifo(ctx, paged_pool);
    failures += test_claimed_capacity_capture_preserves_fifo(ctx, paged_pool);
    failures += test_live_credit_allocation_failure();
    failures += test_live_credit_invalidates_unclaimed_match(ctx, paged_pool);
    failures += test_ram_copy_sync_does_not_hold_io_mutex(ctx, paged_pool);

    return failures == 0 ? 0 : fail("kv ram cache core test failed");
}
