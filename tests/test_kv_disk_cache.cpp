#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/device.h"
#include "runtime/contract/types.h"
#include "core/linear_attention_state.h"
#include "core/paged_kv_cache.h"
#include "cuda_stream_gate.h"
#include "rewrite_state_host_image.h"
#include "runtime/kv_tiers/kv_disk_cache.h"
#include "runtime/kv_tiers/kv_ram_cache.h"
#include "targets/qwen3_6/impl/runtime/prefix_identity.h"

#include <ninfer/targets/qwen3_6/vision_control.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <cstring>
#include <cstdio>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/file.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <utility>
#include <vector>

// Deny only the promoting caller's allocations; disk workers keep their allocator.
thread_local bool fail_disk_caller_allocations = false;
std::atomic<std::size_t> denied_disk_caller_allocations{0};
std::atomic<std::size_t> publication_guard_entries{0};
thread_local bool fail_next_disk_allocation         = false;
thread_local int startup_allocations_before_failure = -1;
std::atomic<unsigned> startup_allocation_failures{0};

void* operator new(std::size_t bytes) {
    if (startup_allocations_before_failure >= 0) {
        const bool fail_this_allocation = startup_allocations_before_failure == 0;
        --startup_allocations_before_failure;
        if (fail_this_allocation) {
            startup_allocation_failures.fetch_add(1, std::memory_order_release);
            throw std::bad_alloc();
        }
    }
    if (std::exchange(fail_next_disk_allocation, false)) { throw std::bad_alloc(); }
    if (fail_disk_caller_allocations) {
        denied_disk_caller_allocations.fetch_add(1, std::memory_order_relaxed);
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(bytes == 0 ? 1 : bytes)) { return p; }
    throw std::bad_alloc();
}

void* operator new[](std::size_t bytes) { return ::operator new(bytes); }

// The replacement operator new above allocates with malloc, so free is the matching release.
// GCC 13 still pairs a std::allocator call to the replaceable operator new with this body once
// it is inlined, and reports a malloc/new mismatch that cannot occur.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"

void operator delete(void* p) noexcept { std::free(p); }

void operator delete(void* p, std::size_t) noexcept { std::free(p); }

void operator delete[](void* p) noexcept { std::free(p); }

void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

#pragma GCC diagnostic pop

namespace {

namespace q36 = ninfer::targets::qwen3_6;
namespace fs  = std::filesystem;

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

// Owning, direct-I/O aligned images for every checkpoint slot load_host advertises, in the
// caller-sized layout the Program's pool heads use.
struct DecodedCheckpointImage {
    std::uint32_t frontier = 0;
    q36::detail::PrefixHash128 hash{};
    ninfer::runtime::kv_tiers::ContextCheckpointKind kind =
        ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder;
    std::shared_ptr<ninfer::PinnedHostBuffer> conv;
    std::shared_ptr<ninfer::PinnedHostBuffer> recurrent;
    std::shared_ptr<ninfer::PinnedHostBuffer> hidden;
    std::shared_ptr<ninfer::PinnedHostBuffer> dflash;
};

struct CheckpointImageBytes {
    std::size_t conv      = 0;
    std::size_t recurrent = 0;
    std::size_t hidden    = 0;
    std::size_t dflash    = 0;
};

std::optional<std::vector<DecodedCheckpointImage>>
decode_checkpoint_images(ninfer::runtime::kv_tiers::KVDiskCache& disk,
                         const ninfer::runtime::kv_tiers::DiskRestoredHost& host,
                         CheckpointImageBytes bytes) {
    const auto buffer = [](std::size_t n) -> std::shared_ptr<ninfer::PinnedHostBuffer> {
        if (n == 0) { return nullptr; }
        return std::make_shared<ninfer::PinnedHostBuffer>(
            n, ninfer::runtime::kv_tiers::kDiskPageIoAlignment);
    };
    const auto data = [](const std::shared_ptr<ninfer::PinnedHostBuffer>& image) {
        return image ? image->data() : nullptr;
    };
    std::vector<DecodedCheckpointImage> images;
    std::vector<ninfer::runtime::kv_tiers::DiskCheckpointImageTarget> targets;
    for (const auto& ladder : host.ladders) {
        DecodedCheckpointImage image{
            ladder.frontier,         ladder.hash,          ladder.kind,         buffer(bytes.conv),
            buffer(bytes.recurrent), buffer(bytes.hidden), buffer(bytes.dflash)};
        targets.push_back(ninfer::runtime::kv_tiers::DiskCheckpointImageTarget{
            .frontier        = image.frontier,
            .hash            = image.hash,
            .kind            = image.kind,
            .conv            = data(image.conv),
            .conv_bytes      = bytes.conv,
            .recurrent       = data(image.recurrent),
            .recurrent_bytes = bytes.recurrent,
            .hidden          = data(image.hidden),
            .hidden_bytes    = bytes.hidden,
            .dflash          = data(image.dflash),
            .dflash_bytes    = bytes.dflash,
        });
        images.push_back(std::move(image));
    }
    if (!disk.populate_checkpoint_images(host.disk_entry_id, targets)) { return std::nullopt; }
    return images;
}

struct PackedObjectLocation {
    fs::path path;
    std::uint64_t offset = 0;
    std::uint64_t extent = 0;
    std::uint64_t stored = 0;
};

std::optional<PackedObjectLocation>
packed_object_location(const fs::path& root, ninfer::runtime::kv_tiers::DiskObjectKind kind,
                       std::uint64_t id) {
    const auto bytes = [&]() -> std::vector<std::uint8_t> {
        std::ifstream in(root / "PACKSET", std::ios::binary);
        std::vector<std::uint8_t> out((std::istreambuf_iterator<char>(in)), {});
        return out;
    }();
    if (bytes.size() != 32) { return std::nullopt; }
    std::uint64_t generation = 0;
    std::memcpy(&generation, bytes.data() + 12, sizeof(generation));
    auto location_from_payload = [&](const std::array<std::uint8_t, 52>& payload) {
        std::uint32_t segment = 0;
        std::uint64_t offset = 0, extent = 0, stored = 0;
        std::memcpy(&segment, payload.data() + 12, sizeof(segment));
        std::memcpy(&offset, payload.data() + 16, sizeof(offset));
        std::memcpy(&extent, payload.data() + 24, sizeof(extent));
        std::memcpy(&stored, payload.data() + 32, sizeof(stored));
        char name[32]{};
        std::snprintf(name, sizeof(name), "%08u.pack", segment);
        const char* dir = kind == ninfer::runtime::kv_tiers::DiskObjectKind::Main      ? "main"
                          : kind == ninfer::runtime::kv_tiers::DiskObjectKind::Backend ? "backend"
                          : kind == ninfer::runtime::kv_tiers::DiskObjectKind::State   ? "state"
                          : kind == ninfer::runtime::kv_tiers::DiskObjectKind::Ledger  ? "ledger"
                                                                                       : "identity";
        return PackedObjectLocation{root / "packs" / "1" / dir / name, offset, extent, stored};
    };
    std::optional<PackedObjectLocation> found;
    std::ifstream base(root / "maps" / ("objects-" + std::to_string(generation) + ".base"),
                       std::ios::binary);
    std::array<std::uint8_t, 48> base_header{};
    if (base.read(reinterpret_cast<char*>(base_header.data()), base_header.size())) {
        std::uint64_t count = 0;
        std::memcpy(&count, base_header.data() + 32, sizeof(count));
        for (std::uint64_t n = 0; n < count; ++n) {
            std::array<std::uint8_t, 52> payload{};
            base.read(reinterpret_cast<char*>(payload.data()), payload.size());
            if (!base) { return std::nullopt; }
            std::uint64_t seen = 0;
            std::memcpy(&seen, payload.data(), sizeof(seen));
            if (seen == id && payload[8] == static_cast<std::uint8_t>(kind)) {
                found = location_from_payload(payload);
            }
        }
    }
    std::ifstream in(root / "maps" / ("objects-" + std::to_string(generation) + ".log"),
                     std::ios::binary);
    for (;;) {
        std::uint32_t frame = 0;
        in.read(reinterpret_cast<char*>(&frame), sizeof(frame));
        if (!in) { return found; }
        if (frame != 60) { return std::nullopt; }
        std::array<std::uint8_t, 56> frame_payload{};
        std::uint32_t crc = 0;
        in.read(reinterpret_cast<char*>(frame_payload.data()), frame_payload.size());
        in.read(reinterpret_cast<char*>(&crc), sizeof(crc));
        if (!in) { return found; }
        if ((frame_payload[0] != 1 && frame_payload[0] != 2 && frame_payload[0] != 3) ||
            frame_payload[1] != 0 || frame_payload[2] != 0 || frame_payload[3] != 0) {
            return std::nullopt;
        }
        std::array<std::uint8_t, 52> payload{};
        std::copy(frame_payload.begin() + 4, frame_payload.end(), payload.begin());
        std::uint64_t seen = 0;
        std::memcpy(&seen, payload.data(), sizeof(seen));
        if (seen != id || payload[8] != static_cast<std::uint8_t>(kind)) { continue; }
        if (frame_payload[0] == 2) {
            found.reset();
        } else {
            found = location_from_payload(payload);
        }
    }
}

bool packed_read_prefix(const fs::path& root, ninfer::runtime::kv_tiers::DiskObjectKind kind,
                        std::uint64_t id, void* dst, std::size_t bytes) {
    const auto loc = packed_object_location(root, kind, id);
    if (!loc || bytes > loc->stored) { return false; }
    std::ifstream in(loc->path, std::ios::binary);
    in.seekg(static_cast<std::streamoff>(loc->offset));
    in.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes));
    return static_cast<bool>(in);
}

bool packed_write_prefix(const fs::path& root, ninfer::runtime::kv_tiers::DiskObjectKind kind,
                         std::uint64_t id, const void* src, std::size_t bytes) {
    const auto loc = packed_object_location(root, kind, id);
    if (!loc || bytes > loc->extent) { return false; }
    const int fd = ::open(loc->path.c_str(), O_WRONLY);
    if (fd < 0) { return false; }
    const ssize_t written = ::pwrite(fd, src, bytes, static_cast<off_t>(loc->offset));
    const bool ok         = written == static_cast<ssize_t>(bytes) && ::fsync(fd) == 0;
    ::close(fd);
    return ok;
}

bool packed_write_at(const fs::path& root, ninfer::runtime::kv_tiers::DiskObjectKind kind,
                     std::uint64_t id, std::uint64_t relative, const void* src, std::size_t bytes) {
    const auto loc = packed_object_location(root, kind, id);
    if (!loc || relative > loc->extent || bytes > loc->extent - relative) { return false; }
    const int fd = ::open(loc->path.c_str(), O_WRONLY);
    if (fd < 0) { return false; }
    const ssize_t written = ::pwrite(fd, src, bytes, static_cast<off_t>(loc->offset + relative));
    const bool ok         = written == static_cast<ssize_t>(bytes) && ::fsync(fd) == 0;
    ::close(fd);
    return ok;
}

std::vector<std::uint8_t> read_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_bytes(const fs::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) { throw std::runtime_error("test could not write binary fixture"); }
    if (!bytes.empty()) {
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    if (!out) { throw std::runtime_error("test could not write binary fixture"); }
}

void append_bytes(const fs::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::app);
    if (!out) { throw std::runtime_error("test could not append binary fixture"); }
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    if (!out) { throw std::runtime_error("test could not append binary fixture"); }
}

using FileSizeSnapshot = std::vector<std::pair<std::string, std::uintmax_t>>;

FileSizeSnapshot file_size_snapshot(const fs::path& root) {
    FileSizeSnapshot out;
    std::error_code ec;
    if (!fs::exists(root, ec)) {
        if (ec) { throw std::runtime_error("test could not inspect fixture tree"); }
        return out;
    }
    for (fs::recursive_directory_iterator it(root, ec), end; it != end && !ec; it.increment(ec)) {
        if (!it->is_regular_file(ec) || ec) { continue; }
        const auto bytes = it->file_size(ec);
        if (ec) { break; }
        out.emplace_back(fs::relative(it->path(), root, ec).string(), bytes);
        if (ec) { break; }
    }
    if (ec) { throw std::runtime_error("test could not snapshot fixture tree"); }
    std::sort(out.begin(), out.end());
    return out;
}

std::uint32_t test_crc32c(const std::uint8_t* data, std::size_t size) {
    std::uint32_t crc = ~0U;
    for (std::size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ (0x82F63B78U & static_cast<std::uint32_t>(-(crc & 1U)));
        }
    }
    return ~crc;
}

fs::path active_map_path(const fs::path& root, const char* suffix) {
    const auto packset = read_bytes(root / "PACKSET");
    if (packset.size() != 32) { return {}; }
    std::uint64_t generation = 0;
    std::memcpy(&generation, packset.data() + 12, sizeof(generation));
    return root / "maps" / ("objects-" + std::to_string(generation) + suffix);
}

bool cuda_unavailable(cudaError_t err) {
    return err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver;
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

q36::PreparedPromptData text_prompt(std::vector<ninfer::TokenId> tokens) {
    q36::PreparedPromptData prompt;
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

std::optional<std::uint64_t>
capture_or_evict(ninfer::runtime::kv_tiers::KVRamCache& cache,
                 const ninfer::runtime::kv_tiers::RamCaptureSource& source) {
    // Test fixtures often seed source tensors through streams other than the capture stream.
    // Establish the production caller's compute->copy ordering contract before capture.
    CUDA_CHECK(cudaDeviceSynchronize());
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

struct TmpDir {
    fs::path path;

    explicit TmpDir(const char* tag) {
        static std::uint32_t seq = 0;
        path = fs::temp_directory_path() / ("ninfer-kv-disk-" + std::to_string(::getpid()) + "-" +
                                            tag + "-" + std::to_string(++seq));
        fs::remove_all(path);
        fs::create_directories(path);
    }

    ~TmpDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }

    TmpDir(const TmpDir&)            = delete;
    TmpDir& operator=(const TmpDir&) = delete;
};

ninfer::runtime::kv_tiers::RamCaptureSource
make_source(q36::PreparedPromptData& retained, q36::detail::ResidentPrefixIdentity& identity,
            ninfer::PagedKVAllocation& alloc, ninfer::PagedKVPool& pool, cudaStream_t stream,
            std::uint32_t execution_frontier) {
    retained.token_types.assign(retained.token_ids.size(), 0);
    const std::size_t tokens = retained.token_ids.size();
    retained.positions.resize(3 * tokens);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = 0; i < tokens; ++i) {
            retained.positions[static_cast<std::size_t>(axis) * tokens + i] =
                static_cast<std::int32_t>(i);
        }
    }
    identity.assign(retained);
    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = execution_frontier;
    source.ledger_frontier    = static_cast<std::uint32_t>(tokens);
    source.text_kv_valid      = execution_frontier;
    source.tail_hidden_valid  = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f = q36::detail::prefix_hash_at(retained.token_ids, identity, execution_frontier);
    source.text   = &alloc;
    source.text_pool = &pool;
    source.stream    = stream;
    return source;
}

std::uint64_t capture_tokens(ninfer::runtime::kv_tiers::KVRamCache& ram, ninfer::PagedKVPool& pool,
                             ninfer::PagedKVAllocation& alloc, ninfer::DeviceContext& ctx,
                             const std::vector<ninfer::TokenId>& prompt_tokens) {
    auto prompt   = text_prompt(prompt_tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source = make_source(retained, identity, alloc, pool, ctx.copy_stream,
                              static_cast<std::uint32_t>(prompt_tokens.size()));
    auto id     = capture_or_evict(ram, source);
    if (!id) { throw std::runtime_error("RAM capture failed"); }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    return *id;
}

std::uint64_t capture_prepared_prompt(ninfer::runtime::kv_tiers::KVRamCache& ram,
                                      ninfer::PagedKVPool& pool, ninfer::PagedKVAllocation& alloc,
                                      ninfer::DeviceContext& ctx,
                                      const q36::PreparedPromptData& prompt) {
    const std::size_t tokens = prompt.token_ids.size();
    if (prompt.token_types.size() != tokens || prompt.positions.size() != 3 * tokens) {
        throw std::logic_error("prepared-prompt cache fixture has invalid identity geometry");
    }
    auto retained = prompt;
    retained.token_ids.push_back(0);
    retained.token_types.push_back(0);
    std::vector<std::int32_t> retained_positions(3 * (tokens + 1));
    for (std::size_t axis = 0; axis < 3; ++axis) {
        std::copy_n(prompt.positions.data() + axis * tokens, tokens,
                    retained_positions.data() + axis * (tokens + 1));
        retained_positions[axis * (tokens + 1) + tokens] =
            tokens == 0 ? 0 : prompt.positions[axis * tokens + tokens - 1] + 1;
    }
    retained.positions = std::move(retained_positions);

    q36::detail::ResidentPrefixIdentity identity;
    identity.assign(retained);
    ninfer::runtime::kv_tiers::RamCaptureSource source;
    source.execution_frontier = static_cast<std::uint32_t>(tokens);
    source.ledger_frontier    = static_cast<std::uint32_t>(retained.token_ids.size());
    source.text_kv_valid      = source.execution_frontier;
    source.tail_hidden_valid  = true;
    source.ledger             = retained.token_ids;
    source.identity           = &identity;
    source.hash_f =
        q36::detail::prefix_hash_at(retained.token_ids, identity, source.execution_frontier);
    source.text      = &alloc;
    source.text_pool = &pool;
    source.stream    = ctx.copy_stream;
    const auto id    = capture_or_evict(ram, source);
    if (!id) { throw std::runtime_error("prepared-prompt RAM capture failed"); }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    return *id;
}

std::uint64_t capture_tokens_hidden(ninfer::runtime::kv_tiers::KVRamCache& ram,
                                    ninfer::PagedKVPool& pool, ninfer::PagedKVAllocation& alloc,
                                    ninfer::DeviceContext& ctx,
                                    const std::vector<ninfer::TokenId>& prompt_tokens,
                                    ninfer::Tensor& hidden) {
    auto prompt   = text_prompt(prompt_tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source        = make_source(retained, identity, alloc, pool, ctx.copy_stream,
                                     static_cast<std::uint32_t>(prompt_tokens.size()));
    source.tail_hidden = &hidden;
    auto id            = capture_or_evict(ram, source);
    if (!id) { throw std::runtime_error("RAM capture failed"); }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    return *id;
}

template <typename Pred>
bool wait_pred(Pred pred, std::chrono::milliseconds limit) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!pred() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return pred();
}

// Holds one unlocked disk-I/O window open, and releases it from a watchdog if a call under
// test blocks on the held window instead of returning, so a regression fails instead of
// hanging.
struct UnlockedIoHold {
    ninfer::runtime::kv_tiers::KVDiskCache& disk;
    ninfer::runtime::kv_tiers::DiskUnlockedIo window;
    std::atomic<bool> done{false};
    std::atomic<bool> fired{false};
    std::jthread watchdog;

    UnlockedIoHold(ninfer::runtime::kv_tiers::KVDiskCache& cache,
                   ninfer::runtime::kv_tiers::DiskUnlockedIo held)
        : disk(cache), window(held) {
        disk.test_hold_unlocked_io(window, true);
    }

    bool entered() const {
        return wait_pred([&] { return disk.test_unlocked_io_entered(window); },
                         std::chrono::seconds(10));
    }

    void arm() {
        if (watchdog.joinable()) { watchdog.join(); }
        done.store(false);
        watchdog = std::jthread([this] {
            if (!wait_pred([&] { return done.load(); }, std::chrono::seconds(10))) {
                fired.store(true);
                disk.test_hold_unlocked_io(window, false);
            }
        });
    }

    // True when every armed call returned while the window was still held.
    bool disarm() {
        done.store(true);
        if (watchdog.joinable()) { watchdog.join(); }
        return !fired.load();
    }

    void release() { disk.test_hold_unlocked_io(window, false); }

    ~UnlockedIoHold() {
        done.store(true);
        release();
    }
};

// Keep executor mutations serial while opening a dequeued worker gate only
// after cancellation has invalidated that job's generation.
void cancel_restore_releasing_dequeued_job(ninfer::runtime::kv_tiers::KVDiskCache& disk) {
    const auto epoch = disk.test_restore_epoch();
    std::jthread controller([&] {
        (void)wait_pred([&] { return disk.test_restore_epoch() != epoch; },
                        std::chrono::seconds(3));
        disk.test_release_restore_job_barrier();
    });
    disk.cancel_restore();
}

ninfer::runtime::kv_tiers::DiskOpenConfig
disk_config(const fs::path& location, ninfer::runtime::kv_tiers::KVRamCache& ram,
            ninfer::PagedKVPool& text, const ninfer::PagedKVPool* backend,
            ninfer::SpeculativeBackend speculative, std::size_t capacity, std::uint32_t max_context,
            ninfer::KvDiskCompress compress             = ninfer::KvDiskCompress::Off,
            const ninfer::LinearAttentionStatePool* gdn = nullptr,
            const ninfer::CyclicKVCache* cyclic         = nullptr) {
    ninfer::runtime::kv_tiers::DiskOpenConfig cfg;
    cfg.location       = location;
    cfg.capacity_bytes = capacity;
    cfg.compress       = compress;
    cfg.max_context    = max_context;
    cfg.ram            = &ram;
    cfg.identity_codec = &q36::detail::prefix_identity_codec();
    cfg.fingerprint    = ninfer::runtime::kv_tiers::make_disk_fingerprint(
        "qwen3.8-27b", "nvfp4", "disk-test-artifact", ninfer::KvCacheStorage::Int8Group64,
        speculative, text, backend, gdn, cyclic);
    cfg.text_pool          = &text;
    cfg.backend_pool       = backend;
    cfg.logical_page_bytes = ninfer::paged_kv_logical_page_bytes(text);
    if (backend != nullptr) {
        cfg.logical_page_bytes =
            std::max(cfg.logical_page_bytes, ninfer::paged_kv_logical_page_bytes(*backend));
    }
    return cfg;
}

int wait_restore_bounded(ninfer::runtime::kv_tiers::KVDiskCache& disk, ninfer::DeviceContext& ctx,
                         const char* label) {
    std::atomic<bool> done{false};
    std::exception_ptr error;
    std::thread waiter([&] {
        try {
            disk.wait_copies();
        } catch (...) { error = std::current_exception(); }
        done.store(true);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (!done.load() && std::chrono::steady_clock::now() < deadline) {
        disk.pump_restore(ctx.copy_stream);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!done.load()) {
        disk.cancel_restore();
        waiter.join();
        return fail(label);
    }
    waiter.join();
    if (error) { std::rethrow_exception(error); }
    return 0;
}

int claim_and_restore_match(ninfer::runtime::kv_tiers::KVDiskCache& disk,
                            ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool,
                            const ninfer::runtime::kv_tiers::DiskMatch& match,
                            std::uint32_t text_dst_pages, const char* claim_fail,
                            const char* hung) {
    if (!disk.claim(match.entry_id, match.hash_f, match.execution_frontier)) {
        return fail(claim_fail);
    }
    auto dest = pool.reserve(4);
    dest.materialize_pages(text_dst_pages, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = text_dst_pages;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match.entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, hung); rc != 0) {
            disk.release(match.entry_id);
            dest.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.release(match.entry_id);
        dest.release();
        std::cerr << hung << " threw: " << e.what() << '\n';
        return 1;
    }
    disk.release(match.entry_id);
    dest.release();
    return 0;
}

int test_gather_both_orders(ninfer::DeviceContext& ctx) {
    int failures = 0;
    for (auto order :
         {ninfer::PagedKVPlaneOrder::PageMajor, ninfer::PagedKVPlaneOrder::HeadMajor}) {
        auto plan = plan_paged_cache(
            6, 6, 2, {{ninfer::DType::I8, 64, 2}, {ninfer::DType::FP16, 1, 2}}, order);
        ninfer::DeviceArena arena(plan.bytes);
        ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
        auto alloc = pool.reserve(4);
        alloc.materialize_pages(3, ctx.stream);
        fill_logical_pages(pool, alloc, 9);
        ctx.synchronize_all();
        const std::uint32_t pages     = alloc.mapped_page_count();
        const std::size_t image_bytes = ninfer::paged_kv_host_image_bytes(pool, pages);
        const std::size_t page_bytes  = ninfer::paged_kv_logical_page_bytes(pool);
        ninfer::PinnedHostBuffer image(image_bytes);
        ninfer::pack_paged_kv_allocation_to_host(alloc, pool, image.data(), ctx.stream);
        ctx.synchronize_all();
        for (std::uint32_t i = 0; i < pages; ++i) {
            ninfer::PinnedHostBuffer packed(page_bytes);
            std::vector<unsigned char> gathered(page_bytes);
            ninfer::pack_paged_kv_logical_page_to_host(alloc, pool, i, packed.data(), ctx.stream);
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
            ninfer::gather_logical_page_from_host_image(image.data(), pool, pages, i,
                                                        gathered.data());
            if (std::memcmp(packed.data(), gathered.data(), page_bytes) != 0) {
                std::size_t first = 0;
                while (first < page_bytes &&
                       static_cast<const unsigned char*>(packed.data())[first] == gathered[first]) {
                    ++first;
                }
                std::cerr << "gather != pack for order "
                          << (order == ninfer::PagedKVPlaneOrder::PageMajor ? "PageMajor"
                                                                            : "HeadMajor")
                          << " page " << i << " at " << first << " packed="
                          << static_cast<unsigned>(
                                 static_cast<const unsigned char*>(packed.data())[first])
                          << " gathered=" << static_cast<unsigned>(gathered[first]) << '\n';
                ++failures;
            }
        }
        alloc.release();
    }
    return failures;
}

int test_batch_page_unpack(ninfer::DeviceContext& ctx) {
    auto plan = plan_paged_cache(8, 6, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    auto src = pool.reserve(3);
    src.materialize_pages(3, ctx.stream);
    fill_logical_pages(pool, src, 19);
    ctx.synchronize_all();
    const std::size_t page_bytes = ninfer::paged_kv_logical_page_bytes(pool);
    auto dest                    = pool.reserve(3);
    dest.materialize_pages(3, ctx.stream);
    for (std::uint32_t i = 0; i < 3; ++i) {
        std::vector<unsigned char> packed(page_bytes);
        ninfer::pack_paged_kv_logical_page_to_host(src, pool, i, packed.data(), ctx.stream);
        ctx.synchronize_all();
        ninfer::unpack_paged_kv_logical_page_from_host(dest, pool, packed.data(), i, ctx.stream);
        ctx.synchronize_all();
        std::vector<unsigned char> got(page_bytes);
        ninfer::pack_paged_kv_logical_page_to_host(dest, pool, i, got.data(), ctx.stream);
        ctx.synchronize_all();
        if (got != packed) {
            src.release();
            dest.release();
            return fail("batch page unpack did not match packed source");
        }
    }
    src.release();
    dest.release();
    return 0;
}

int test_device_scatter_page_unpack(ninfer::DeviceContext& ctx) {
    for (auto order :
         {ninfer::PagedKVPlaneOrder::PageMajor, ninfer::PagedKVPlaneOrder::HeadMajor}) {
        auto layout = plan_paged_cache(12, 6, 2,
                                       {{ninfer::DType::I8, 64, 2},
                                        {ninfer::DType::I8, 64, 2},
                                        {ninfer::DType::FP16, 1, 2},
                                        {ninfer::DType::FP16, 1, 2},
                                        {ninfer::DType::FP16, 1, 2}},
                                       order);
        ninfer::DeviceArena arena(layout.bytes);
        ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, layout.layout);
        auto src = pool.reserve(3);
        auto dst = pool.reserve(3);
        src.materialize_pages(3, ctx.stream);
        dst.materialize_pages(3, ctx.stream);
        fill_logical_pages(pool, src, 37);
        const auto scatter = ninfer::make_paged_kv_scatter_plan(pool);
        const std::size_t descriptor_bytes =
            scatter.planes.size() * sizeof(ninfer::PagedKVScatterPlane);
        ninfer::DeviceBuffer device_planes(descriptor_bytes);
        ninfer::DeviceBuffer device_page(scatter.page_bytes);
        CUDA_CHECK(cudaMemcpyAsync(device_planes.p, scatter.planes.data(), descriptor_bytes,
                                   cudaMemcpyHostToDevice, ctx.copy_stream));
        for (std::uint32_t logical = 0; logical < 3; ++logical) {
            std::vector<unsigned char> packed(scatter.page_bytes);
            std::vector<unsigned char> got(scatter.page_bytes);
            ninfer::pack_paged_kv_logical_page_to_host(src, pool, logical, packed.data(),
                                                       ctx.stream);
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(device_page.p, packed.data(), packed.size(),
                                       cudaMemcpyHostToDevice, ctx.copy_stream));
            ninfer::scatter_paged_kv_logical_page_from_device(
                dst, pool, device_page.p,
                static_cast<const ninfer::PagedKVScatterPlane*>(device_planes.p),
                scatter.planes.size(), scatter.max_plane_bytes, logical, ctx.copy_stream);
            CUDA_CHECK(cudaStreamSynchronize(ctx.copy_stream));
            ninfer::pack_paged_kv_logical_page_to_host(dst, pool, logical, got.data(), ctx.stream);
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
            if (got != packed) {
                src.release();
                dst.release();
                return fail(order == ninfer::PagedKVPlaneOrder::PageMajor
                                ? "PageMajor device scatter did not match packed bytes"
                                : "HeadMajor device scatter did not match packed bytes");
            }
        }
        src.release();
        dst.release();
    }
    return 0;
}

int test_lock_and_fingerprint(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("lock");
    ninfer::runtime::kv_tiers::KVRamCache ram(8ULL << 20);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    {
        ninfer::runtime::kv_tiers::KVDiskCache first(cfg);
        // A rejected duplicate must leave the live instance registered, so every further
        // duplicate is still refused in-process rather than only by the directory lock.
        for (int attempt = 0; attempt < 2; ++attempt) {
            bool in_process = false;
            try {
                ninfer::runtime::kv_tiers::KVDiskCache second(cfg);
            } catch (const std::runtime_error& e) {
                in_process =
                    std::string(e.what()).find("already open in this process") != std::string::npos;
            }
            if (!in_process) {
                return fail("same-process duplicate KVDiskCache was not refused in-process");
            }
        }
    }
    cfg.fingerprint.model_id = "other";
    bool threw               = false;
    try {
        ninfer::runtime::kv_tiers::KVDiskCache mismatch(cfg);
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("model_id") != std::string::npos;
    }
    if (!threw) { return fail("fingerprint mismatch did not name model_id"); }
    cfg.fingerprint.model_id                 = "qwen3.8-27b";
    cfg.fingerprint.artifact_tensor_identity = "different-file-same-model-and-weights";
    threw                                    = false;
    try {
        ninfer::runtime::kv_tiers::KVDiskCache mismatch(cfg);
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("artifact_tensor_identity") != std::string::npos;
    }
    if (!threw) { return fail("same-profile different artifact reused the disk cache"); }
    cfg.fingerprint.artifact_tensor_identity = "disk-test-artifact";
    { ninfer::runtime::kv_tiers::KVDiskCache unchanged(cfg); }
    (void)ctx;
    return 0;
}

int exercise_vision_disk_reopen_across_pool_capacity(ninfer::DeviceContext& ctx,
                                                     ninfer::PagedKVPlaneOrder order,
                                                     const char* tag) {
    TmpDir dir(tag);
    const std::vector<ninfer::PagedKVPlaneSpec> nvfp4_planes = {
        {ninfer::DType::U8, 128, 4},        {ninfer::DType::U8, 128, 4},
        {ninfer::DType::FP8_E4M3FN, 16, 4}, {ninfer::DType::FP8_E4M3FN, 16, 4},
        {ninfer::DType::FP32, 4, 4},
    };
    auto source_plan = plan_paged_cache(18, 12, 2, nvfp4_planes, order);
    ninfer::DeviceArena source_arena(source_plan.bytes);
    ninfer::PagedKVPool source_pool({source_arena.base(), source_arena.capacity()},
                                    source_plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache source_ram(16ULL << 20);
    auto source_blocker = source_pool.reserve(4);
    source_blocker.materialize_pages(4, ctx.stream);
    auto source = source_pool.reserve(2);
    source.materialize_pages(1, ctx.stream);

    std::vector<std::uint8_t> expected(ninfer::paged_kv_logical_page_bytes(source_pool));
    std::uint64_t pattern = order == ninfer::PagedKVPlaneOrder::PageMajor ? 0x42e7a1c95b3d680fULL
                                                                          : 0xd19f307a84c26e5bULL;
    for (std::uint8_t& byte : expected) {
        pattern ^= pattern >> 12;
        pattern ^= pattern << 25;
        pattern ^= pattern >> 27;
        byte = static_cast<std::uint8_t>((pattern * 0x2545f4914f6cdd1dULL) >> 56);
    }
    ninfer::unpack_paged_kv_logical_page_from_host(source, source_pool, expected.data(), 0,
                                                   ctx.stream);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    std::vector<std::uint8_t> source_readback(expected.size());
    ninfer::pack_paged_kv_logical_page_to_host(source, source_pool, 0, source_readback.data(),
                                               ctx.stream);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    if (source.page_ids()[0] == 0 || source_readback != expected) {
        source.release();
        return fail("Vision disk source canonical-page pattern did not round-trip");
    }

    auto prompt = text_prompt(std::vector<ninfer::TokenId>(64, 17));
    for (std::size_t token = 16; token < 20; ++token) {
        prompt.token_types[token]     = 1;
        prompt.positions[64 + token]  = static_cast<std::int32_t>(token - 16);
        prompt.positions[128 + token] = static_cast<std::int32_t>(token % 4);
    }
    q36::VisionItem item;
    item.modality    = q36::PromptModality::Image;
    item.grid        = {.temporal = 1, .height = 4, .width = 4};
    item.patch_begin = 0;
    item.patch_count = 16;
    item.token_spans = {{.begin = 16, .count = 4}};
    item.content_digest.fill(0xa5);
    prompt.vision_items.push_back(item);
    prompt.prepare.media_items   = 1;
    prompt.prepare.raw_patches   = 16;
    prompt.prepare.vision_tokens = 4;
    (void)q36::build_vision_control(prompt);

    const auto ram_id = capture_prepared_prompt(source_ram, source_pool, source, ctx, prompt);
    auto source_cfg   = disk_config(dir.path, source_ram, source_pool, nullptr,
                                    ninfer::SpeculativeBackend::None, 32ULL << 20, 4096);
    source_cfg.fingerprint.model_id   = "qwen3.8-27b";
    source_cfg.fingerprint.weights_id = "nvfp4";
    source_cfg.fingerprint.kv_cache   = ninfer::KvCacheStorage::Nvfp4;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(source_cfg);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            source.release();
            return fail("Vision disk capacity fixture did not spill");
        }
        const auto match = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match || match->reuse_base != prompt.token_ids.size()) {
            source.release();
            return fail("Vision disk capacity fixture did not match before reopen");
        }
    }

    auto target_plan = plan_paged_cache(12, 9, 3, nvfp4_planes, order);
    ninfer::DeviceArena target_arena(target_plan.bytes);
    ninfer::PagedKVPool target_pool({target_arena.base(), target_arena.capacity()},
                                    target_plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache target_ram(16ULL << 20);
    auto target_blocker = target_pool.reserve(2);
    target_blocker.materialize_pages(2, ctx.stream);
    auto target_cfg = disk_config(dir.path, target_ram, target_pool, nullptr,
                                  ninfer::SpeculativeBackend::None, 32ULL << 20, 4096);
    target_cfg.fingerprint.model_id   = "qwen3.8-27b";
    target_cfg.fingerprint.weights_id = "nvfp4";
    target_cfg.fingerprint.kv_cache   = ninfer::KvCacheStorage::Nvfp4;
    if (source_cfg.fingerprint.text_planes != target_cfg.fingerprint.text_planes) {
        source.release();
        return fail("canonical disk plane schema changed with resident pool capacity");
    }
    {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(target_cfg);
        const auto match = reopened.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match || match->reuse_base != prompt.token_ids.size()) {
            source.release();
            return fail("Vision disk entry did not reopen across resident pool capacity");
        }

        auto changed_media = prompt;
        changed_media.vision_items[0].content_digest[0] ^= 0xff;
        const auto changed = reopened.plan_match(q36::detail::prefix_query(
            changed_media, q36::detail::prefix_hash_chain(changed_media)));
        if (changed && changed->reuse_base > item.token_spans.front().begin) {
            source.release();
            return fail("Vision disk identity reused beyond changed media content");
        }

        if (!reopened.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
            source.release();
            return fail("Vision disk entry claim failed after capacity change");
        }
        auto destination = target_pool.reserve(2);
        destination.materialize_pages(1, ctx.stream);
        if (destination.page_ids()[0] == 0 || destination.page_ids()[0] == source.page_ids()[0]) {
            reopened.release(match->entry_id);
            destination.release();
            source.release();
            return fail("Vision disk capacity fixture did not use distinct nonzero page IDs");
        }
        ninfer::runtime::kv_tiers::DiskRestoreTarget target;
        target.text           = &destination;
        target.text_pool      = &target_pool;
        target.text_dst_pages = 1;
        target.stream         = ctx.copy_stream;
        reopened.restore_device(match->entry_id, target);
        try {
            if (const int rc =
                    wait_restore_bounded(reopened, ctx, "Vision capacity-change restore hung");
                rc != 0) {
                reopened.release(match->entry_id);
                destination.release();
                source.release();
                return rc;
            }
        } catch (const std::exception& e) {
            reopened.release(match->entry_id);
            destination.release();
            source.release();
            std::cerr << "Vision capacity-change restore threw: " << e.what() << '\n';
            return 1;
        }
        ctx.synchronize_all();
        std::vector<std::uint8_t> restored(expected.size());
        ninfer::pack_paged_kv_logical_page_to_host(destination, target_pool, 0, restored.data(),
                                                   ctx.stream);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        reopened.cancel_restore();
        reopened.release(match->entry_id);
        destination.release();
        if (restored != expected) {
            source.release();
            return fail("Vision disk restore changed canonical KV bytes across pool capacity");
        }
    }

    auto incompatible_planes              = nvfp4_planes;
    incompatible_planes[0].leading_extent = 64;
    auto incompatible_plan = plan_paged_cache(12, 9, 3, std::move(incompatible_planes), order);
    ninfer::DeviceArena incompatible_arena(incompatible_plan.bytes);
    ninfer::PagedKVPool incompatible_pool(
        {incompatible_arena.base(), incompatible_arena.capacity()}, incompatible_plan.layout);
    auto incompatible_cfg = disk_config(dir.path, target_ram, incompatible_pool, nullptr,
                                        ninfer::SpeculativeBackend::None, 32ULL << 20, 4096);
    incompatible_cfg.fingerprint.model_id   = "qwen3.8-27b";
    incompatible_cfg.fingerprint.weights_id = "nvfp4";
    incompatible_cfg.fingerprint.kv_cache   = ninfer::KvCacheStorage::Nvfp4;
    bool rejected                           = false;
    try {
        ninfer::runtime::kv_tiers::KVDiskCache incompatible(incompatible_cfg);
    } catch (const std::runtime_error& e) {
        rejected = std::string(e.what()).find("text_plane_schema") != std::string::npos;
    }
    source.release();
    if (!rejected) { return fail("disk cache accepted an incompatible logical plane schema"); }
    for (const std::string_view setting : {"sage_attn", "keep_frac", "xattn_tau"}) {
        auto changed = target_cfg;
        if (setting == "sage_attn") {
            changed.fingerprint.attention.sage_attn = true;
        } else if (setting == "keep_frac") {
            changed.fingerprint.attention.keep_frac = 0.5f;
        } else {
            changed.fingerprint.attention.xattn_tau = 0.9f;
        }
        rejected = false;
        try {
            ninfer::runtime::kv_tiers::KVDiskCache incompatible(changed);
        } catch (const std::runtime_error& error) {
            rejected = std::string_view(error.what()).find(setting) != std::string_view::npos;
        }
        if (!rejected) { return fail("disk cache accepted a changed attention profile"); }
        // Equal nondefault profiles must also survive serialization and reopen.
        TmpDir profile_dir("attention-profile");
        changed.location = profile_dir.path;
        { ninfer::runtime::kv_tiers::KVDiskCache first(changed); }
        { ninfer::runtime::kv_tiers::KVDiskCache reopened(changed); }
    }
    auto inactive                                = target_cfg;
    inactive.fingerprint.attention.xattn_min_len = 0;
    { ninfer::runtime::kv_tiers::KVDiskCache reopened(inactive); }
    TmpDir xattn_dir("xattn-threshold");
    auto active                            = target_cfg;
    active.location                        = xattn_dir.path;
    active.fingerprint.attention.xattn_tau = 0.9f;
    { ninfer::runtime::kv_tiers::KVDiskCache first(active); }
    { ninfer::runtime::kv_tiers::KVDiskCache reopened(active); }
    active.fingerprint.attention.xattn_min_len = 0;
    rejected                                   = false;
    try {
        ninfer::runtime::kv_tiers::KVDiskCache incompatible(active);
    } catch (const std::runtime_error& error) {
        rejected = std::string_view(error.what()).find("xattn_min_len") != std::string_view::npos;
    }
    if (!rejected) { return fail("disk cache accepted a changed active XAttention threshold"); }
    return 0;
}

int test_vision_disk_reopen_across_pool_capacity(ninfer::DeviceContext& ctx) {
    if (const int rc = exercise_vision_disk_reopen_across_pool_capacity(
            ctx, ninfer::PagedKVPlaneOrder::PageMajor, "vision-capacity-page");
        rc != 0) {
        return rc;
    }
    return exercise_vision_disk_reopen_across_pool_capacity(
        ctx, ninfer::PagedKVPlaneOrder::HeadMajor, "vision-capacity-head");
}

int test_ram_io_pin_and_capture_id(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::KVRamCache ram(8ULL << 20);
    const auto id = capture_tokens(ram, pool, alloc, ctx, {10, 11, 12, 13});
    if (oldest_unpinned(ram) != std::optional<std::uint64_t>(id)) {
        alloc.release();
        return fail("oldest unpinned RAM entry is not the captured id");
    }
    ram.pin_for_io(id);
    const auto prompt = text_prompt({10, 11, 12, 13});
    if (!ram.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
        ram.unpin_for_io(id);
        alloc.release();
        return fail("plan_match hid an I/O-pinned RAM entry");
    }
    // consume never waits for a spill's I/O pin: the entry leaves the index at once and its
    // block is freed by the last unpin.
    const auto entry_bytes = ram.snapshot().used_bytes;
    ram.claim(id);
    ram.consume(id);
    int failures = 0;
    if (ram.snapshot().entry_count != 0 || ram.snapshot().used_bytes != entry_bytes ||
        ram.test_io_pins(id) != 1) {
        failures += fail("consume of an I/O-pinned entry kept it indexed or freed its block");
    }
    ram.unpin_for_io(id);
    if (ram.snapshot().used_bytes != 0 || ram.retired_pending()) {
        failures += fail("the last I/O unpin did not free the consumed block");
    }
    alloc.release();
    return failures;
}

int test_flush_reports_progress(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("flush-prog");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    fill_logical_pages(pool, alloc, 3);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens_a(64, 1);
    std::vector<ninfer::TokenId> tokens_b(64, 2);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, tokens_b);
    disk.note_ram_resident(ram_b, 0);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> events;
    disk.flush_not_durable_ram(
        [&](std::uint64_t done, std::uint64_t total) { events.push_back({done, total}); });
    if (events.empty() || events.front() != std::pair<std::uint64_t, std::uint64_t>{0, 2} ||
        events.back() != std::pair<std::uint64_t, std::uint64_t>{2, 2}) {
        alloc.release();
        return fail("flush_not_durable_ram did not report 0/2 then 2/2");
    }
    bool saw_one = false;
    for (const auto& event : events) {
        if (event == std::pair<std::uint64_t, std::uint64_t>{1, 2}) { saw_one = true; }
    }
    if (!saw_one) {
        alloc.release();
        return fail("flush_not_durable_ram skipped the mid-spill progress event");
    }
    if (!disk.ram_is_durable(ram_a) || !disk.ram_is_durable(ram_b)) {
        alloc.release();
        return fail("flush_not_durable_ram left a not-durable RAM note");
    }
    alloc.release();
    return 0;
}

int test_spill_match_extend_branch(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("spill");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    fill_logical_pages(pool, alloc, 3);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    std::vector<ninfer::TokenId> aligned(64, 7);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, aligned);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("emergency spill of aligned chat failed");
    }
    const auto prompt_a = text_prompt(aligned);
    const auto match_a  = disk.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    if (!match_a || match_a->reuse_base != 64) {
        alloc.release();
        return fail("disk did not match spilled aligned chat");
    }
    const auto pages_a = disk.test_main_page_ids(match_a->entry_id);
    if (pages_a.size() != 1) {
        alloc.release();
        return fail("aligned F=64 did not store one main page");
    }

    std::vector<ninfer::TokenId> extended = aligned;
    extended.push_back(0);
    extended.resize(128, 8);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, extended);
    ram.set_disk_entry_id(ram_b, match_a->entry_id);
    disk.note_ram_resident(ram_b, match_a->entry_id);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("aligned extend spill failed");
    }
    const auto prompt_b = text_prompt(extended);
    const auto match_b  = disk.plan_match(
        q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
    if (!match_b || match_b->entry_id != match_a->entry_id) {
        alloc.release();
        return fail("aligned extend did not refresh the same entry");
    }
    const auto pages_b = disk.test_main_page_ids(match_b->entry_id);
    if (pages_b.size() != 2 || pages_b[0] != pages_a[0]) {
        alloc.release();
        return fail("aligned extend cloned the last full page");
    }

    std::vector<ninfer::TokenId> unaligned(65, 9);
    const auto ram_u = capture_tokens(ram, pool, alloc, ctx, unaligned);
    disk.note_ram_resident(ram_u, 0);
    if (!disk.emergency_spill_ram(ram_u)) {
        alloc.release();
        return fail("unaligned create spill failed");
    }
    const auto prompt_u = text_prompt(unaligned);
    const auto match_u  = disk.plan_match(
        q36::detail::prefix_query(prompt_u, q36::detail::prefix_hash_chain(prompt_u)));
    if (!match_u) {
        alloc.release();
        return fail("unaligned chat did not match");
    }
    const auto pages_u                         = disk.test_main_page_ids(match_u->entry_id);
    std::vector<ninfer::TokenId> unaligned_ext = unaligned;
    unaligned_ext.push_back(0);
    unaligned_ext.resize(80, 10);
    const auto ram_ue = capture_tokens(ram, pool, alloc, ctx, unaligned_ext);
    ram.set_disk_entry_id(ram_ue, match_u->entry_id);
    disk.note_ram_resident(ram_ue, match_u->entry_id);
    if (!disk.emergency_spill_ram(ram_ue)) {
        alloc.release();
        return fail("unaligned extend spill failed");
    }
    const auto pages_ue = disk.test_main_page_ids(match_u->entry_id);
    if (pages_ue.size() < 2 || pages_ue[0] != pages_u[0] || pages_ue[1] == pages_u[1]) {
        alloc.release();
        return fail("unaligned extend did not clone the partial last page");
    }

    std::vector<ninfer::TokenId> child = aligned;
    child.push_back(99);
    child.resize(70, 11);
    const auto ram_c = capture_tokens(ram, pool, alloc, ctx, child);
    ram.set_disk_entry_id(ram_c, match_a->entry_id);
    disk.note_ram_resident(ram_c, match_a->entry_id);
    const auto parent_ref = disk.test_object_refcount(pages_b[0]);
    if (!disk.emergency_spill_ram(ram_c)) {
        alloc.release();
        return fail("branch spill failed");
    }
    const auto prompt_c = text_prompt(child);
    const auto match_c  = disk.plan_match(
        q36::detail::prefix_query(prompt_c, q36::detail::prefix_hash_chain(prompt_c)));
    if (!match_c || match_c->entry_id == match_a->entry_id) {
        alloc.release();
        return fail("branch did not create a child entry");
    }
    if (!disk.test_entry_in_index(match_a->entry_id)) {
        alloc.release();
        return fail("branch evicted the parent");
    }
    if (disk.test_object_refcount(pages_b[0]) <= parent_ref) {
        alloc.release();
        return fail("branch did not increment shared page refcount");
    }
    alloc.release();
    return 0;
}

int test_spill_sharing_respects_identity(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    int failures = 0;
    for (const bool extend : {false, true}) {
        for (const bool changed_media : {false, true}) {
            TmpDir dir("sharing-identity");
            ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
            auto alloc = pool.reserve(4);
            alloc.materialize_pages(3, ctx.stream);
            fill_logical_pages(pool, alloc, 11);
            auto parent = text_prompt(std::vector<ninfer::TokenId>(128, 7));
            q36::VisionItem item;
            item.modality    = q36::PromptModality::Image;
            item.grid        = {.temporal = 1, .height = 4, .width = 4};
            item.patch_count = 16;
            item.token_spans = {{.begin = 80, .count = 4}};
            item.content_digest.fill(0xa5);
            parent.vision_items.push_back(item);
            for (std::size_t i = 80; i < 84; ++i) { parent.token_types[i] = 1; }
            auto child         = text_prompt(std::vector<ninfer::TokenId>(extend ? 192 : 128, 7));
            child.vision_items = parent.vision_items;
            std::copy(parent.token_types.begin(), parent.token_types.end(),
                      child.token_types.begin());
            if (extend) { child.token_ids[128] = 0; }
            if (changed_media) {
                child.vision_items[0].content_digest[0] ^= 0xff;
            } else {
                child.positions[child.token_ids.size() + 80] += 1;
            }
            auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   64ULL << 20, 4096);
            std::vector<std::vector<std::uint8_t>> expected(
                extend ? 3 : 2,
                std::vector<std::uint8_t>(ninfer::paged_kv_logical_page_bytes(pool)));
            {
                ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
                const auto ram_parent = capture_prepared_prompt(ram, pool, alloc, ctx, parent);
                disk.note_ram_resident(ram_parent, 0);
                if (!disk.emergency_spill_ram(ram_parent)) {
                    return fail("identity parent spill failed");
                }
                const auto parent_match = disk.plan_match(
                    q36::detail::prefix_query(parent, q36::detail::prefix_hash_chain(parent)));
                if (!parent_match) { return fail("identity parent match failed"); }
                const auto parent_pages = disk.test_main_page_ids(parent_match->entry_id);
                ninfer::pack_paged_kv_logical_page_to_host(alloc, pool, 0, expected[0].data(),
                                                           ctx.stream);
                ctx.synchronize_all();
                fill_logical_pages(pool, alloc, 99);
                // The first page precedes the changed image/position and is still reusable.
                ninfer::unpack_paged_kv_logical_page_from_host(alloc, pool, expected[0].data(), 0,
                                                               ctx.stream);
                for (std::size_t page = 1; page < expected.size(); ++page) {
                    ninfer::pack_paged_kv_logical_page_to_host(alloc, pool, page,
                                                               expected[page].data(), ctx.stream);
                }
                ctx.synchronize_all();
                const auto ram_child = capture_prepared_prompt(ram, pool, alloc, ctx, child);
                ram.set_disk_entry_id(ram_child, parent_match->entry_id);
                disk.note_ram_resident(ram_child, parent_match->entry_id);
                if (!disk.emergency_spill_ram(ram_child)) {
                    return fail("identity child spill failed");
                }
                const auto child_match = disk.plan_match(
                    q36::detail::prefix_query(child, q36::detail::prefix_hash_chain(child)));
                if (!child_match) { return fail("identity child match failed"); }
                const auto child_pages = disk.test_main_page_ids(child_match->entry_id);
                if (child_pages[0] != parent_pages[0] || child_pages[1] == parent_pages[1]) {
                    failures += fail("disk shared KV beyond changed media/position identity");
                }
            }
            {
                ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
                const auto match = disk.plan_match(
                    q36::detail::prefix_query(child, q36::detail::prefix_hash_chain(child)));
                if (!match || !disk.claim(match->entry_id)) {
                    return fail("identity child reopen failed");
                }
                auto dest = pool.reserve(4);
                dest.materialize_pages(expected.size(), ctx.stream);
                ninfer::runtime::kv_tiers::DiskRestoreTarget target;
                target.text           = &dest;
                target.text_pool      = &pool;
                target.text_dst_pages = expected.size();
                target.stream         = ctx.copy_stream;
                const auto epoch      = disk.restore_device(match->entry_id, target);
                if (const int rc = wait_restore_bounded(disk, ctx, "identity restore hung");
                    rc != 0) {
                    return rc;
                }
                std::vector<std::uint8_t> actual(expected[0].size());
                for (std::size_t page = 0; page < expected.size(); ++page) {
                    ninfer::pack_paged_kv_logical_page_to_host(dest, pool, page, actual.data(),
                                                               ctx.stream);
                    ctx.synchronize_all();
                    if (actual != expected[page]) {
                        failures += fail("identity restore returned stale parent KV");
                    }
                }
                disk.release_restore_ticket(epoch);
                disk.consume(match->entry_id);
                dest.release();
            }
            alloc.release();
        }
    }
    return failures;
}

int test_mtp_f1_backend_pages(ninfer::DeviceContext& ctx) {
    auto text_plan = plan_paged_cache(4, 4, 2, {{ninfer::DType::I8, 64, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    auto backend_plan = plan_paged_cache(4, 4, 2, {{ninfer::DType::I8, 64, 2}});
    ninfer::DeviceArena backend_arena(backend_plan.bytes);
    ninfer::PagedKVPool backend({backend_arena.base(), backend_arena.capacity()},
                                backend_plan.layout);
    auto text_alloc    = text.reserve(2);
    auto backend_alloc = backend.reserve(2);
    text_alloc.materialize_pages(1, ctx.stream);
    fill_logical_pages(text, text_alloc, 41);
    TmpDir dir("mtp");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto prompt   = text_prompt({42});
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source         = make_source(retained, identity, text_alloc, text, ctx.copy_stream, 1);
    source.mtp_kv_valid = 0;
    source.backend      = &backend_alloc;
    source.backend_pool = &backend;
    auto id             = capture_or_evict(ram, source);
    if (!id) {
        text_alloc.release();
        backend_alloc.release();
        return fail("MTP F=1 capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, text, &backend, ninfer::SpeculativeBackend::Mtp,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        text_alloc.release();
        backend_alloc.release();
        return fail("MTP F=1 spill failed");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        text_alloc.release();
        backend_alloc.release();
        return fail("MTP F=1 disk match failed");
    }
    if (!disk.test_backend_page_ids(match->entry_id).empty()) {
        text_alloc.release();
        backend_alloc.release();
        return fail("MTP F=1 stored backend pages");
    }
    text_alloc.release();
    backend_alloc.release();
    return 0;
}

int test_ladders_and_rollback(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("ladders");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    ninfer::DeviceBuffer hid(64);
    hid.fill(0x11);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {64});
    source.tail_hidden = &hidden;
    std::vector<unsigned char> hidden_host(64, 0x11);
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier     = 3;
    rollback.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 3);
    rollback.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.hidden       = hidden_host.data();
    rollback.hidden_bytes = 64;
    ninfer::runtime::kv_tiers::RamLadderHead l1 = rollback;
    l1.frontier                                 = 4;
    l1.hash = q36::detail::prefix_hash_at(retained.token_ids, identity, 4);
    l1.kind = ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder;
    ninfer::runtime::kv_tiers::RamLadderHead l2 = l1;
    l2.frontier                                 = 6;
    l2.hash = q36::detail::prefix_hash_at(retained.token_ids, identity, 6);
    ninfer::runtime::kv_tiers::RamLadderHead l3 = l1;
    l3.frontier                                 = 5;
    l3.hash             = q36::detail::prefix_hash_at(retained.token_ids, identity, 5);
    source.ladder_heads = {rollback, l1, l2, l3};
    auto id             = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("ladder capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("ladder spill failed");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("ladder spill did not match");
    }
    const auto meta = disk.test_load_meta(match->entry_id);
    if (meta.rollback.kind != ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback ||
        meta.rollback.frontier != 3) {
        alloc.release();
        return fail("turn-rollback was not stored in the rollback slot");
    }
    if (meta.ladders[0].frontier != 6 || meta.ladders[1].frontier != 5 ||
        meta.ladders[0].kind != ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder ||
        meta.ladders[1].kind != ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder) {
        alloc.release();
        return fail("disk did not keep the two highest-F Ladder heads");
    }
    if (meta.ladders[0].frontier == meta.rollback.frontier ||
        meta.ladders[1].kind == ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback) {
        alloc.release();
        return fail("turn-rollback was selected as a ladder");
    }
    alloc.release();
    return 0;
}

int test_dflash_cyclic(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("dflash");
    ninfer::LayoutBuilder cyclic_builder;
    const auto cyclic_layout = ninfer::plan_cyclic_kv_cache(cyclic_builder, 2, 32, 2, 8, 3);
    ninfer::DeviceArena cyclic_arena(cyclic_builder.finish(256));
    ninfer::CyclicKVCache cyclic({cyclic_arena.base(), cyclic_arena.capacity()}, cyclic_layout);
    std::vector<unsigned char> cyclic_state(cyclic.lane_host_bytes(), 0x5a);
    cyclic.copy_lane_from_host(cyclic_state.data(), 0, ctx.stream);
    ctx.synchronize_all();
    ninfer::CyclicKVCacheLayerView layer = cyclic.layer_view(0);
    std::vector<unsigned char> k_pattern(layer.k.slice(3, 0, 1).bytes(), 0x3c);
    CUDA_CHECK(cudaMemcpy(layer.k.slice(3, 0, 1).data, k_pattern.data(), k_pattern.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto prompt   = text_prompt({1, 2, 3, 4});
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source         = make_source(retained, identity, alloc, pool, ctx.copy_stream, 4);
    source.dflash_local = &cyclic;
    source.dflash_lane  = 0;
    ninfer::runtime::kv_tiers::RamLadderHead ladder;
    ladder.frontier     = 2;
    ladder.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 2);
    ladder.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder;
    ladder.dflash       = nullptr;
    ladder.dflash_bytes = cyclic.lane_host_bytes();
    std::vector<unsigned char> cyclic_host(cyclic.lane_host_bytes());
    cyclic.copy_lane_to_host(0, cyclic_host.data(), ctx.stream);
    ctx.synchronize_all();
    ladder.dflash       = cyclic_host.data();
    source.ladder_heads = {ladder};
    auto id             = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("DFlash cyclic capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg        = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::DFlash,
                                  32ULL << 20, 4096);
    cfg.fingerprint = ninfer::runtime::kv_tiers::make_disk_fingerprint(
        "qwen3.8-27b", "nvfp4", "disk-test-artifact", ninfer::KvCacheStorage::Int8Group64,
        ninfer::SpeculativeBackend::DFlash, pool, nullptr, nullptr, &cyclic);
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        disk.note_ram_resident(*id, 0);
        if (!disk.emergency_spill_ram(*id)) {
            alloc.release();
            return fail("DFlash cyclic spill failed");
        }
        const auto match = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match) {
            alloc.release();
            return fail("DFlash cyclic match failed");
        }
        const auto meta = disk.test_load_meta(match->entry_id);
        if (meta.ladders[0].dflash_id == 0 || meta.current_cyclic_id == 0) {
            alloc.release();
            return fail("DFlash cyclic missing on kept heads");
        }
    }
    ninfer::LayoutBuilder destination_builder;
    const auto destination_layout =
        ninfer::plan_cyclic_kv_cache(destination_builder, 2, 32, 2, 8, 1);
    ninfer::DeviceArena destination_arena(destination_builder.finish(256));
    ninfer::CyclicKVCache destination({destination_arena.base(), destination_arena.capacity()},
                                      destination_layout);
    cfg.fingerprint = ninfer::runtime::kv_tiers::make_disk_fingerprint(
        "qwen3.8-27b", "nvfp4", "disk-test-artifact", ninfer::KvCacheStorage::Int8Group64,
        ninfer::SpeculativeBackend::DFlash, pool, nullptr, nullptr, &destination);
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    const auto match = reopened.plan_match(
        q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match || !reopened.claim(match->entry_id)) {
        alloc.release();
        return fail("DFlash cyclic did not reopen across a lane count change");
    }
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &alloc;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.dflash_local   = &destination;
    target.dflash_lane    = 0;
    target.stream         = ctx.copy_stream;
    reopened.restore_device(match->entry_id, target);
    const int restore_rc = wait_restore_bounded(reopened, ctx, "DFlash lane count restore hung");
    ctx.synchronize_all();
    reopened.cancel_restore();
    reopened.release(match->entry_id);
    if (restore_rc != 0) {
        alloc.release();
        return restore_rc;
    }
    std::vector<unsigned char> restored(destination.lane_host_bytes());
    destination.copy_lane_to_host(0, restored.data(), ctx.stream);
    ctx.synchronize_all();
    if (restored != cyclic_host) {
        alloc.release();
        return fail("DFlash cyclic bytes changed across a lane count restore");
    }
    alloc.release();
    return 0;
}

int test_crash_before_meta(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("crash");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::uint64_t parent = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_a = capture_tokens(ram, pool, alloc, ctx, {1, 2, 3, 4});
        disk.note_ram_resident(ram_a, 0);
        if (!disk.emergency_spill_ram(ram_a)) {
            alloc.release();
            return fail("crash-sim parent spill failed");
        }
        const auto prompt = text_prompt({1, 2, 3, 4});
        const auto match  = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match) {
            alloc.release();
            return fail("crash-sim parent did not match");
        }
        parent = match->entry_id;
        std::vector<ninfer::TokenId> ext{1, 2, 3, 4, 5, 6, 7, 8};
        const auto ram_b = capture_tokens(ram, pool, alloc, ctx, ext);
        ram.set_disk_entry_id(ram_b, parent);
        disk.note_ram_resident(ram_b, parent);
        disk.test_arm_crash_before_meta();
        (void)disk.emergency_spill_ram(ram_b);
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    const auto prompt = text_prompt({1, 2, 3, 4});
    const auto match  = reopened.plan_match(
        q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match || match->entry_id != parent || match->reuse_base != 4) {
        alloc.release();
        return fail("crash after objects before meta lost the old generation");
    }
    const auto ext_prompt = text_prompt({1, 2, 3, 4, 5, 6, 7, 8});
    const auto ext_match  = reopened.plan_match(
        q36::detail::prefix_query(ext_prompt, q36::detail::prefix_hash_chain(ext_prompt)));
    if (ext_match && ext_match->reuse_base == 8) {
        alloc.release();
        return fail("crash-sim published the new generation");
    }
    alloc.release();
    return 0;
}

int test_skip_too_long_gc(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("skip");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           8ULL << 20, 4096);
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        std::vector<ninfer::TokenId> long_chat(80, 1);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, long_chat);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("skip-too-long parent spill failed");
        }
    }
    cfg.max_context = 16;
    ninfer::runtime::kv_tiers::KVDiskCache small(cfg);
    if (small.test_skipped_count() == 0) {
        alloc.release();
        return fail("too-long entry was not skipped");
    }
    if (small.snapshot().used_bytes != 0) {
        alloc.release();
        return fail("skipped too-long tree was billed against unique_bytes");
    }
    if (small.plan_match(q36::detail::prefix_query(
            text_prompt(std::vector<ninfer::TokenId>(80, 1)),
            q36::detail::prefix_hash_chain(text_prompt(std::vector<ninfer::TokenId>(80, 1)))))) {
        alloc.release();
        return fail("skipped too-long entry remained hittable");
    }
    const auto ram_short = capture_tokens(ram, pool, alloc, ctx, {9, 8, 7, 6});
    small.note_ram_resident(ram_short, 0);
    if (!small.emergency_spill_ram(ram_short)) {
        alloc.release();
        return fail("spill after skip-too-long failed");
    }
    alloc.release();
    return 0;
}

int test_zstd_fail_writes_raw(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("zstd");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    ninfer::DeviceBuffer hid(256);
    hid.fill(0xab);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {256});
    auto prompt   = text_prompt({4, 5, 6, 7});
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source        = make_source(retained, identity, alloc, pool, ctx.copy_stream, 4);
    source.tail_hidden = &hidden;
    auto id            = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("zstd-fail capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096, ninfer::KvDiskCompress::Zstd);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.test_force_zstd_fail();
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("zstd-fail spill dropped instead of writing raw");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("zstd-fail raw spill did not match");
    }
    const auto meta = disk.test_load_meta(match->entry_id);
    if (meta.current_hidden_id == 0) {
        alloc.release();
        return fail("zstd-fail did not persist hidden");
    }
    unsigned char codec = 0xff;
    if (!packed_read_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State,
                            meta.current_hidden_id, &codec, 1) ||
        codec != 0) {
        alloc.release();
        return fail("zstd-fail did not write a raw codec header");
    }
    alloc.release();
    return 0;
}

int test_zstd_reopen_with_compress_off(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("zstd-reopen");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, alloc, 44);
    ninfer::DeviceBuffer hid(256);
    hid.fill(0xcd);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {256});
    auto prompt   = text_prompt({4, 5, 6, 7});
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source        = make_source(retained, identity, alloc, pool, ctx.copy_stream, 4);
    source.tail_hidden = &hidden;
    auto id            = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("zstd-reopen capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   32ULL << 20, 4096, ninfer::KvDiskCompress::Zstd);
    cfg.hidden_bytes = 256;
    std::uint64_t entry = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        disk.note_ram_resident(*id, 0);
        if (!disk.emergency_spill_ram(*id)) {
            alloc.release();
            return fail("zstd spill failed");
        }
        const auto match = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match) {
            alloc.release();
            return fail("zstd spill did not match");
        }
        entry               = match->entry_id;
        const auto meta     = disk.test_load_meta(entry);
        unsigned char codec = 0xff;
        if (!packed_read_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State,
                                meta.current_hidden_id, &codec, 1) ||
            codec != 1) {
            alloc.release();
            return fail("zstd spill did not write a zstd codec header");
        }
    }
    cfg.compress = ninfer::KvDiskCompress::Off;
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (!reopened.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
        alloc.release();
        return fail("compress-off reopen lost the zstd generation");
    }
    ninfer::DeviceBuffer hid_out(256);
    hid_out.fill(0);
    ninfer::Tensor hidden_out(hid_out.p, ninfer::DType::U8, {256});
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.tail_hidden    = &hidden_out;
    target.stream         = ctx.copy_stream;
    reopened.claim(entry);
    reopened.restore_device(entry, target);
    try {
        if (const int rc = wait_restore_bounded(reopened, ctx, "zstd-reopen restore hung");
            rc != 0) {
            reopened.release(entry);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        reopened.release(entry);
        dest.release();
        alloc.release();
        std::cerr << "zstd-reopen restore threw: " << e.what() << '\n';
        return 1;
    }
    ctx.synchronize_all();
    std::vector<unsigned char> got(256);
    CUDA_CHECK(cudaMemcpy(got.data(), hid_out.p, got.size(), cudaMemcpyDeviceToHost));
    const auto bad =
        std::find_if(got.begin(), got.end(), [](unsigned char c) { return c != 0xcd; });
    if (bad != got.end()) {
        std::cerr << "compress-off hidden mismatch at " << std::distance(got.begin(), bad)
                  << ": got=" << static_cast<unsigned>(*bad) << " expected=205\n";
        reopened.cancel_restore();
        reopened.release(entry);
        dest.release();
        alloc.release();
        return fail("compress-off reopen did not decode zstd hidden");
    }
    reopened.cancel_restore();
    reopened.release(entry);
    dest.release();
    alloc.release();
    return 0;
}

int test_zstd_capacity_uses_physical_bytes(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("zstd-capacity");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    constexpr std::size_t hidden_bytes = 1U << 20;
    ninfer::DeviceBuffer hid(hidden_bytes);
    hid.fill(0x5a);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {static_cast<std::int64_t>(hidden_bytes)});
    auto prompt   = text_prompt({4, 6, 8, 10});
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source        = make_source(retained, identity, alloc, pool, ctx.copy_stream, 4);
    source.tail_hidden = &hidden;
    const auto ram_id  = capture_or_evict(ram, source);
    if (!ram_id) {
        alloc.release();
        return fail("zstd-capacity capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    const std::size_t logical_page = ninfer::paged_kv_logical_page_bytes(pool);
    const std::size_t page_file =
        (logical_page + ninfer::runtime::kv_tiers::kDiskPageHeaderBytes +
         ninfer::runtime::kv_tiers::kDiskPageIoAlignment - 1) &
        ~(static_cast<std::size_t>(ninfer::runtime::kv_tiers::kDiskPageIoAlignment) - 1);
    const std::size_t capacity = page_file + (128U << 10);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None, capacity,
                           4096, ninfer::KvDiskCompress::Zstd);
    cfg.hidden_bytes = hidden_bytes;
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.note_ram_resident(*ram_id, 0);
    if (!disk.emergency_spill_ram(*ram_id)) {
        alloc.release();
        return fail("compressible state fitting physical capacity was rejected");
    }
    const auto snapshot = disk.snapshot();
    if (snapshot.used_bytes > capacity || snapshot.used_bytes >= page_file + hidden_bytes) {
        alloc.release();
        return fail("zstd capacity was not charged at physical encoded bytes");
    }
    if (!disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
        alloc.release();
        return fail("physically admitted zstd generation was not restorable");
    }
    alloc.release();
    return 0;
}

int test_packset_bootstrap_recovery(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir fresh("pack-bootstrap");
    ninfer::runtime::kv_tiers::KVRamCache fresh_ram(8ULL << 20);
    auto fresh_cfg = disk_config(fresh.path, fresh_ram, pool, nullptr,
                                 ninfer::SpeculativeBackend::None, 32ULL << 20, 4096);
    { ninfer::runtime::kv_tiers::KVDiskCache disk(fresh_cfg); }
    std::error_code ec;
    fs::remove(fresh.path / "PACKSET", ec);
    if (ec) { return fail("bootstrap could not create a partial PACKSET tree"); }
    try {
        ninfer::runtime::kv_tiers::KVDiskCache recovered(fresh_cfg);
        if (!fs::exists(fresh.path / "PACKSET")) {
            return fail("bootstrap recovery did not republish PACKSET");
        }
    } catch (const std::exception& e) {
        std::cerr << "bootstrap recovery threw: " << e.what() << '\n';
        return 1;
    }

    TmpDir partial_map("pack-bootstrap-partial-map");
    ninfer::runtime::kv_tiers::KVRamCache partial_map_ram(8ULL << 20);
    auto partial_map_cfg = disk_config(partial_map.path, partial_map_ram, pool, nullptr,
                                       ninfer::SpeculativeBackend::None, 32ULL << 20, 4096);
    { ninfer::runtime::kv_tiers::KVDiskCache disk(partial_map_cfg); }
    fs::remove(partial_map.path / "PACKSET", ec);
    if (ec) { return fail("partial map fixture could not remove PACKSET"); }
    const auto partial_base = partial_map.path / "maps" / "objects-1.base";
    append_bytes(partial_base, {0x01});
    const auto partial_before = read_bytes(partial_base);
    bool partial_rejected     = false;
    try {
        ninfer::runtime::kv_tiers::KVDiskCache should_reject(partial_map_cfg);
    } catch (const std::exception&) { partial_rejected = true; }
    if (!partial_rejected) { return fail("bootstrap accepted a partial map-only tree"); }
    if (read_bytes(partial_base) != partial_before || fs::exists(partial_map.path / "PACKSET")) {
        return fail("bootstrap mutated a partial map-only tree");
    }

    TmpDir nonempty("pack-bootstrap-nonempty");
    ninfer::runtime::kv_tiers::KVRamCache nonempty_ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto nonempty_cfg     = disk_config(nonempty.path, nonempty_ram, pool, nullptr,
                                        ninfer::SpeculativeBackend::None, 32ULL << 20, 4096);
    std::uint64_t main_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(nonempty_cfg);
        const auto ram_id = capture_tokens(nonempty_ram, pool, alloc, ctx, {7, 8, 9, 10});
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("bootstrap nonempty fixture spill failed");
        }
        const auto prompt = text_prompt({7, 8, 9, 10});
        const auto match  = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match || disk.test_main_page_ids(match->entry_id).empty()) {
            alloc.release();
            return fail("bootstrap nonempty fixture has no indexed main page");
        }
        main_id = disk.test_main_page_ids(match->entry_id).front();
    }
    const auto pack = packed_object_location(
        nonempty.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, main_id);
    if (!pack) {
        alloc.release();
        return fail("bootstrap nonempty fixture has no main pack");
    }
    const auto before = read_bytes(pack->path);
    fs::remove(nonempty.path / "PACKSET", ec);
    if (ec) {
        alloc.release();
        return fail("bootstrap nonempty fixture could not remove PACKSET");
    }
    bool rejected = false;
    try {
        ninfer::runtime::kv_tiers::KVDiskCache should_reject(nonempty_cfg);
    } catch (const std::exception&) { rejected = true; }
    const auto after = read_bytes(pack->path);
    alloc.release();
    if (!rejected) { return fail("bootstrap overwrote a nonempty tree without PACKSET"); }
    if (before != after) { return fail("bootstrap mutated a nonempty pack before rejecting it"); }
    return 0;
}

int test_pack_map_recovery_boundaries(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    const std::vector<ninfer::TokenId> tokens(128, 13);
    auto create_store = [&](const fs::path& path, std::uint32_t batch) {
        ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
        auto alloc = pool.reserve(4);
        alloc.materialize_pages(3, ctx.stream);
        auto cfg = disk_config(path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               64ULL << 20, 4096);
        cfg.pack_page_batch = batch;
        {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
            disk.note_ram_resident(ram_id, 0);
            if (!disk.emergency_spill_ram(ram_id)) {
                alloc.release();
                return false;
            }
            disk.wait_idle_and_fsync();
        }
        alloc.release();
        return true;
    };
    auto matches = [&](const fs::path& path) {
        ninfer::runtime::kv_tiers::KVRamCache ram(8ULL << 20);
        auto cfg = disk_config(path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               64ULL << 20, 4096);
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto prompt = text_prompt(tokens);
        return disk
            .plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))
            .has_value();
    };
    auto construction_rejected = [&](const fs::path& path) {
        ninfer::runtime::kv_tiers::KVRamCache ram(8ULL << 20);
        auto cfg = disk_config(path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               64ULL << 20, 4096);
        try {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        } catch (const std::exception&) { return true; }
        return false;
    };
    auto first_main_frame = [](const std::vector<std::uint8_t>& bytes) {
        for (std::size_t off = 0; off + 64 <= bytes.size();) {
            std::uint32_t frame = 0;
            std::memcpy(&frame, bytes.data() + off, sizeof(frame));
            if (frame != 60) { break; }
            if (bytes[off + 16] ==
                static_cast<std::uint8_t>(ninfer::runtime::kv_tiers::DiskObjectKind::Main)) {
                return std::vector<std::uint8_t>(bytes.begin() + static_cast<std::ptrdiff_t>(off),
                                                 bytes.begin() +
                                                     static_cast<std::ptrdiff_t>(off + 64));
            }
            off += 64;
        }
        return std::vector<std::uint8_t>{};
    };

    {
        TmpDir dir("map-tail");
        if (!create_store(dir.path, 8)) { return fail("map-tail fixture spill failed"); }
        const auto log    = active_map_path(dir.path, ".log");
        const auto before = read_bytes(log);
        append_bytes(log, {0xa5, 0, 0, 0});
        if (!matches(dir.path)) { return fail("torn map-log tail hid a valid entry"); }
        if (read_bytes(log).size() != before.size()) {
            return fail("torn map-log tail was not truncated");
        }
    }
    {
        TmpDir dir("map-over-64m");
        if (!create_store(dir.path, 8)) { return fail("large-map fixture spill failed"); }
        const auto log   = active_map_path(dir.path, ".log");
        auto bytes       = read_bytes(log);
        const auto frame = first_main_frame(bytes);
        if (frame.empty()) { return fail("large-map fixture has no main Put"); }
        constexpr std::size_t kFormerHostReadLimit = 64ULL << 20;
        bytes.reserve(kFormerHostReadLimit + frame.size());
        while (bytes.size() <= kFormerHostReadLimit) {
            bytes.insert(bytes.end(), frame.begin(), frame.end());
        }
        write_bytes(log, bytes);
        if (!matches(dir.path)) {
            return fail("valid object map above 64 MiB failed restart audit");
        }
    }
    {
        TmpDir dir("orphan-map-missing-roll");
        if (!create_store(dir.path, 8)) { return fail("orphan-roll fixture spill failed"); }
        const auto log = active_map_path(dir.path, ".log");
        auto orphan    = first_main_frame(read_bytes(log));
        if (orphan.empty()) { return fail("orphan-roll fixture has no main Put"); }
        std::uint64_t id = 0;
        std::memcpy(&id, orphan.data() + 8, sizeof(id));
        id += 1ULL << 40;
        std::memcpy(orphan.data() + 8, &id, sizeof(id));
        const std::uint32_t missing_segment = 99;
        std::memcpy(orphan.data() + 20, &missing_segment, sizeof(missing_segment));
        const std::uint64_t offset = 0;
        std::memcpy(orphan.data() + 24, &offset, sizeof(offset));
        const std::uint32_t crc = test_crc32c(orphan.data(), 60);
        std::memcpy(orphan.data() + 60, &crc, sizeof(crc));
        append_bytes(log, orphan);
        if (!matches(dir.path)) {
            return fail("unpublished Put to missing rolled segment poisoned startup");
        }
        if (!create_store(dir.path, 8) || !matches(dir.path)) {
            return fail("cache was unusable after missing rolled-segment orphan recovery");
        }
    }
    {
        TmpDir dir("stale-pack-generation");
        if (!create_store(dir.path, 8)) { return fail("stale-generation fixture spill failed"); }
        fs::create_directories(dir.path / "packs" / "999" / "main");
        write_bytes(dir.path / "packs" / "999" / "main" / "00000000.pack", {1, 2, 3});
        write_bytes(dir.path / "maps" / "objects-999.base", {4, 5, 6});
        write_bytes(dir.path / "maps" / "objects-999.log", {7, 8, 9});
        if (!matches(dir.path)) { return fail("stale-generation fixture was not restorable"); }
        if (fs::exists(dir.path / "packs" / "999") ||
            fs::exists(dir.path / "maps" / "objects-999.base") ||
            fs::exists(dir.path / "maps" / "objects-999.log")) {
            return fail("startup left an unpublished KV pack generation");
        }
    }
    {
        TmpDir dir("map-base-crc");
        if (!create_store(dir.path, 8)) { return fail("base-crc fixture spill failed"); }
        const auto path = active_map_path(dir.path, ".base");
        auto bytes      = read_bytes(path);
        if (bytes.size() < 4) { return fail("base-crc fixture is too short"); }
        bytes.back() ^= 1U;
        write_bytes(path, bytes);
        if (!construction_rejected(dir.path)) { return fail("bad base CRC was accepted"); }
    }
    {
        TmpDir dir("map-packset-crc");
        if (!create_store(dir.path, 8)) { return fail("PACKSET-crc fixture spill failed"); }
        auto bytes = read_bytes(dir.path / "PACKSET");
        if (bytes.size() < 4) { return fail("PACKSET-crc fixture is too short"); }
        bytes.back() ^= 1U;
        write_bytes(dir.path / "PACKSET", bytes);
        if (!construction_rejected(dir.path)) { return fail("bad PACKSET CRC was accepted"); }
    }
    {
        TmpDir dir("map-log-crc");
        if (!create_store(dir.path, 8)) { return fail("log-crc fixture spill failed"); }
        const auto log = active_map_path(dir.path, ".log");
        auto bytes     = read_bytes(log);
        if (bytes.size() < 64) { return fail("log-crc fixture has no complete frame"); }
        bytes[60] ^= 1U;
        write_bytes(log, bytes);
        if (!construction_rejected(dir.path)) { return fail("bad map-log CRC was accepted"); }
    }
    {
        TmpDir dir("map-log-type");
        if (!create_store(dir.path, 8)) { return fail("log-type fixture spill failed"); }
        const auto log = active_map_path(dir.path, ".log");
        auto bytes     = read_bytes(log);
        if (bytes.size() < 64) { return fail("log-type fixture has no complete frame"); }
        bytes[4]                = 255;
        const std::uint32_t crc = test_crc32c(bytes.data(), 60);
        std::memcpy(bytes.data() + 60, &crc, sizeof(crc));
        write_bytes(log, bytes);
        if (!construction_rejected(dir.path)) { return fail("unknown map-log type was accepted"); }
    }
    {
        TmpDir dir("map-duplicate");
        if (!create_store(dir.path, 8)) { return fail("duplicate-map fixture spill failed"); }
        const auto log   = active_map_path(dir.path, ".log");
        const auto frame = first_main_frame(read_bytes(log));
        if (frame.empty()) { return fail("duplicate-map fixture has no main Put"); }
        append_bytes(log, frame);
        if (!matches(dir.path)) { return fail("identical duplicate Put was rejected"); }
        auto conflict        = frame;
        std::uint64_t offset = 0;
        std::memcpy(&offset, conflict.data() + 24, sizeof(offset));
        offset += ninfer::runtime::kv_tiers::kDiskPageIoAlignment;
        std::memcpy(conflict.data() + 24, &offset, sizeof(offset));
        const std::uint32_t crc = test_crc32c(conflict.data(), 60);
        std::memcpy(conflict.data() + 60, &crc, sizeof(crc));
        append_bytes(log, conflict);
        if (!construction_rejected(dir.path)) {
            return fail("conflicting duplicate Put was accepted");
        }
    }
    {
        TmpDir dir("map-overlap");
        if (!create_store(dir.path, 8)) { return fail("overlap-map fixture spill failed"); }
        const auto log   = active_map_path(dir.path, ".log");
        const auto frame = first_main_frame(read_bytes(log));
        if (frame.empty()) { return fail("overlap-map fixture has no main Put"); }
        auto overlap     = frame;
        std::uint64_t id = 0;
        std::memcpy(&id, overlap.data() + 8, sizeof(id));
        id += 1ULL << 40;
        std::memcpy(overlap.data() + 8, &id, sizeof(id));
        const std::uint32_t crc = test_crc32c(overlap.data(), 60);
        std::memcpy(overlap.data() + 60, &crc, sizeof(crc));
        append_bytes(log, overlap);
        if (!construction_rejected(dir.path)) {
            return fail("overlapping distinct map extents were accepted");
        }
    }
    return 0;
}

int test_pack_page_batch_variants(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    for (const std::uint32_t batch : {1U, 4U, 8U}) {
        TmpDir dir((std::string("pack-batch-") + std::to_string(batch)).c_str());
        ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
        auto alloc = pool.reserve(4);
        alloc.materialize_pages(3, ctx.stream);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               64ULL << 20, 4096);
        cfg.pack_page_batch = batch;
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const std::vector<ninfer::TokenId> tokens(128, static_cast<ninfer::TokenId>(batch + 20));
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("pack page batch variant spill failed");
        }
        const auto prompt = text_prompt(tokens);
        const auto match  = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match) {
            alloc.release();
            return fail("pack page batch variant was not hittable");
        }
        const auto pages = disk.test_main_page_ids(match->entry_id);
        if (pages.size() < 2) {
            alloc.release();
            return fail("pack page batch variant stored too few pages");
        }
        const auto first = packed_object_location(
            dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, pages[0]);
        const auto second = packed_object_location(
            dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, pages[1]);
        if (!first || !second || first->path != second->path ||
            second->offset != first->offset + first->extent) {
            alloc.release();
            return fail("pack page batch variant did not preserve adjacent page extents");
        }
        alloc.release();
    }
    return 0;
}

int expect_mapped_pages_equal(ninfer::PagedKVPool& pool, const ninfer::PagedKVAllocation& src,
                              const ninfer::PagedKVAllocation& dst, std::uint32_t pages,
                              ninfer::DeviceContext& ctx, const char* label);

std::uint64_t pack_file_bytes(const fs::path& root) {
    std::uint64_t bytes = 0;
    for (const auto& file : fs::recursive_directory_iterator(root / "packs")) {
        if (file.is_regular_file()) { bytes += file.file_size(); }
    }
    return bytes;
}

int test_idle_defrag_large_state(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("idle-defrag-state");
    constexpr std::size_t hidden_bytes = 5ULL << 20;
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto source = pool.reserve(2);
    source.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, source, 39);
    ninfer::DeviceBuffer hidden_data(hidden_bytes);
    ninfer::Tensor hidden(hidden_data.p, ninfer::DType::U8,
                          {static_cast<std::int64_t>(hidden_bytes)});
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   32ULL << 20, 4096);
    cfg.hidden_bytes = hidden_bytes;
    const auto kept  = text_prompt(std::vector<ninfer::TokenId>(64, 143));
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        for (int round = 0; round < 3; ++round) {
            hidden_data.fill(static_cast<std::uint8_t>(71 + round));
            auto prompt = text_prompt(std::vector<ninfer::TokenId>(64, 141 + round));
            prompt.token_ids.push_back(0);
            q36::detail::ResidentPrefixIdentity identity;
            auto capture        = make_source(prompt, identity, source, pool, ctx.copy_stream, 64);
            capture.tail_hidden = &hidden;
            const auto id       = capture_or_evict(ram, capture);
            if (!id) {
                source.release();
                return fail("large defrag RAM capture failed");
            }
            ctx.synchronize_all();
            ram.wait_pending_copies();
            disk.note_ram_resident(*id, 0);
            if (!disk.emergency_spill_ram(*id)) {
                source.release();
                return fail("large defrag spill failed");
            }
            if (!ram.evict_one_unpinned(*id)) {
                source.release();
                return fail("large defrag RAM retirement failed");
            }
            disk.forget_ram_resident(*id);
        }
        disk.wait_idle_and_fsync();
        const auto match =
            disk.plan_match(q36::detail::prefix_query(kept, q36::detail::prefix_hash_chain(kept)));
        if (!match) {
            source.release();
            return fail("large defrag entry missing");
        }
        const auto id = disk.test_load_meta(match->entry_id).current_hidden_id;
        const auto before =
            packed_object_location(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, id);
        if (!before || before->offset == 0) {
            source.release();
            return fail("large defrag location missing");
        }
        if (!disk.test_fifo_evict_one() || !disk.test_fifo_evict_one()) {
            source.release();
            return fail("large defrag eviction failed");
        }
        const auto storage = pack_file_bytes(dir.path);
        {
            UnlockedIoHold first_move(disk,
                                      ninfer::runtime::kv_tiers::DiskUnlockedIo::DefragMapped);
            disk.set_cache_idle(true);
            if (!first_move.entered()) {
                first_move.release();
                source.release();
                return fail("large defrag first page did not move");
            }
            UnlockedIoHold hold(disk, ninfer::runtime::kv_tiers::DiskUnlockedIo::DefragCopy);
            first_move.release();
            if (!hold.entered()) {
                hold.release();
                source.release();
                return fail("large defrag copy did not start");
            }
            disk.set_cache_idle(false);
            hold.release();
            disk.wait_idle_and_fsync();
        }
        const auto cancelled =
            packed_object_location(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, id);
        if (!cancelled || cancelled->offset != before->offset) {
            source.release();
            return fail("partial large relocation published");
        }
        disk.set_cache_idle(true);
        if (!wait_pred(
                [&] {
                    const auto now = packed_object_location(
                        dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, id);
                    return now && now->offset < before->offset &&
                           fs::file_size(now->path) < before->offset + before->extent;
                },
                std::chrono::seconds(5))) {
            disk.wait_idle_and_fsync();
            source.release();
            return fail("large state defrag did not finish");
        }
        disk.wait_idle_and_fsync();
        if (pack_file_bytes(dir.path) > storage ||
            disk.snapshot().storage_bytes != pack_file_bytes(dir.path)) {
            source.release();
            return fail("large state defrag grew storage");
        }
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    const auto match =
        reopened.plan_match(q36::detail::prefix_query(kept, q36::detail::prefix_hash_chain(kept)));
    if (!match || !reopened.claim(match->entry_id)) {
        source.release();
        return fail("large defrag reopen failed");
    }
    auto destination = pool.reserve(2);
    destination.materialize_pages(1, ctx.stream);
    ninfer::DeviceBuffer result(hidden_bytes);
    ninfer::Tensor result_tensor(result.p, ninfer::DType::U8,
                                 {static_cast<std::int64_t>(hidden_bytes)});
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &destination;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.tail_hidden    = &result_tensor;
    target.stream         = ctx.copy_stream;
    reopened.restore_device(match->entry_id, target);
    int failures = wait_restore_bounded(reopened, ctx, "large defrag restore stalled");
    if (failures == 0) {
        std::vector<std::uint8_t> actual(hidden_bytes);
        CUDA_CHECK(cudaMemcpy(actual.data(), result.p, actual.size(), cudaMemcpyDeviceToHost));
        if (!std::all_of(actual.begin(), actual.end(), [](auto value) { return value == 73; })) {
            failures += fail("defrag changed a multi-chunk state payload");
        }
        failures +=
            expect_mapped_pages_equal(pool, source, destination, 1, ctx, "large state defrag KV");
    }
    reopened.release(match->entry_id);
    destination.release();
    source.release();
    return failures;
}

int test_idle_defrag(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    using Fault  = ninfer::runtime::kv_tiers::DiskFaultPoint;
    using Window = ninfer::runtime::kv_tiers::DiskUnlockedIo;
    // Success, four durability failures, interrupted copy/publication, a held reader,
    // and crash snapshots on either side of durable location publication.
    for (int scenario = 0; scenario < 11; ++scenario) {
        TmpDir dir("idle-defrag");
        ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
        auto source = pool.reserve(2);
        source.materialize_pages(2, ctx.stream);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               256ULL << 10, 4096);
        std::uint64_t page = 0;
        std::vector<std::uint8_t> expected;
        const std::vector<ninfer::TokenId> kept(128, 103);
        {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            for (int round = 0; round < 3; ++round) {
                fill_logical_pages(pool, source, static_cast<std::uint8_t>(51 + round));
                const auto ram_id = capture_tokens(ram, pool, source, ctx,
                                                   std::vector<ninfer::TokenId>(128, 101 + round));
                disk.note_ram_resident(ram_id, 0);
                if (!disk.emergency_spill_ram(ram_id)) {
                    source.release();
                    return fail("defrag fixture spill failed");
                }
                if (!ram.evict_one_unpinned(ram_id)) {
                    source.release();
                    return fail("defrag fixture RAM retirement failed");
                }
                disk.forget_ram_resident(ram_id);
            }
            disk.wait_idle_and_fsync();
            const auto prompt = text_prompt(kept);
            const auto match  = disk.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
            if (!match) {
                source.release();
                return fail("defrag fixture missing");
            }
            page              = disk.test_main_page_ids(match->entry_id).at(0);
            const auto before = packed_object_location(
                dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, page);
            if (!before || before->offset == 0) {
                source.release();
                return fail("defrag fixture has no movable page");
            }
            expected.resize(before->stored);
            if (!packed_read_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, page,
                                    expected.data(), expected.size())) {
                source.release();
                return fail("defrag oracle read failed");
            }
            if (!disk.test_fifo_evict_one() || !disk.test_fifo_evict_one()) {
                source.release();
                return fail("defrag fixture eviction failed");
            }
            const auto storage_before = pack_file_bytes(dir.path);
            // Write-behind permission alone must not trigger relocation during active decoding.
            disk.request_idle_spill();
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            const auto active_location = packed_object_location(
                dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, page);
            if (!active_location || active_location->offset != before->offset) {
                source.release();
                return fail("write-behind triggered defrag without Engine idle permission");
            }
            if (scenario >= 1 && scenario <= 4) {
                constexpr std::array faults{Fault::AfterMoveCopy, Fault::AfterMovePackSync,
                                            Fault::AfterMoveAppend, Fault::AfterMoveSync};
                const auto drops = disk.snapshot().drops;
                disk.test_arm_fault(faults[static_cast<std::size_t>(scenario - 1)]);
                disk.set_cache_idle(true);
                if (!wait_pred([&] { return disk.snapshot().drops > drops; },
                               std::chrono::seconds(5))) {
                    source.release();
                    return fail("defrag durability fault did not execute");
                }
                disk.wait_idle_and_fsync();
                const auto failed = packed_object_location(
                    dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, page);
                if (!failed || failed->offset != before->offset) {
                    source.release();
                    return fail("failed relocation changed the durable location");
                }
            } else if (scenario == 5 || scenario == 6) {
                UnlockedIoHold hold(disk,
                                    scenario == 5 ? Window::DefragCopy : Window::DefragPublish);
                disk.set_cache_idle(true);
                if (!hold.entered()) {
                    hold.release();
                    source.release();
                    return fail("defrag interruption window was not reached");
                }
                disk.set_cache_idle(false);
                hold.release();
                disk.wait_idle_and_fsync();
                const auto cancelled = packed_object_location(
                    dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, page);
                if (!cancelled || cancelled->offset != before->offset) {
                    source.release();
                    return fail("interrupted relocation published its destination");
                }
            } else if (scenario == 7) {
                UnlockedIoHold hold(disk, Window::PayloadRead);
                std::vector<std::uint8_t> actual(expected.size());
                std::atomic<bool> read_ok{false};
                std::jthread reader([&] {
                    read_ok.store(
                        disk.test_read_object(ninfer::runtime::kv_tiers::DiskObjectKind::Main, page,
                                              actual.data(), actual.size()));
                });
                if (!hold.entered()) {
                    hold.release();
                    reader.join();
                    source.release();
                    return fail("defrag held reader did not enter");
                }
                disk.set_cache_idle(true);
                const bool moved = wait_pred(
                    [&] {
                        const auto now = packed_object_location(
                            dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, page);
                        return now && now->offset < before->offset;
                    },
                    std::chrono::seconds(5));
                const bool preserved =
                    fs::file_size(before->path) >= before->offset + before->extent;
                hold.release();
                reader.join();
                if (!moved || !preserved || !read_ok.load() || actual != expected) {
                    source.release();
                    return fail("defrag overwrote or truncated a reader's old location");
                }
            } else if (scenario == 8 || scenario == 9) {
                UnlockedIoHold hold(disk,
                                    scenario == 8 ? Window::DefragPublish : Window::DefragMapped);
                disk.set_cache_idle(true);
                if (!hold.entered()) {
                    hold.release();
                    source.release();
                    return fail("defrag crash window was not reached");
                }
                TmpDir crash("defrag-crash");
                fs::copy(dir.path, crash.path,
                         fs::copy_options::recursive | fs::copy_options::overwrite_existing);
                // Repeated idle permission must preserve the in-flight relocation.
                disk.set_cache_idle(true);
                hold.release();
                auto recovered_cfg     = cfg;
                recovered_cfg.location = crash.path;
                ninfer::runtime::kv_tiers::KVDiskCache recovered(recovered_cfg);
                std::vector<std::uint8_t> actual(expected.size());
                const auto location = packed_object_location(
                    crash.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, page);
                const bool was_moved = location && location->offset < before->offset;
                if (!location || was_moved != (scenario == 9) ||
                    !recovered.test_read_object(ninfer::runtime::kv_tiers::DiskObjectKind::Main,
                                                page, actual.data(), actual.size()) ||
                    actual != expected) {
                    source.release();
                    return fail("defrag crash recovery selected invalid payload or location");
                }
            }
            if (scenario == 10) {
                const auto drops = disk.snapshot().drops;
                disk.test_arm_fault_sequence(Fault::AfterMoveAppend, Fault::BeforeMapRollback);
                disk.set_cache_idle(true);
                if (!wait_pred([&] { return disk.snapshot().drops > drops; },
                               std::chrono::seconds(5))) {
                    source.release();
                    return fail("defrag rollback failure did not execute");
                }
                disk.wait_idle_and_fsync();
                const auto frozen_storage = pack_file_bytes(dir.path);
                const auto unsaved =
                    capture_tokens(ram, pool, source, ctx, std::vector<ninfer::TokenId>(64, 199));
                disk.note_ram_resident(unsaved, 0);
                std::vector<std::uint8_t> actual(expected.size());
                if (disk.emergency_spill_ram(unsaved) ||
                    pack_file_bytes(dir.path) != frozen_storage ||
                    fs::file_size(before->path) < before->offset + before->extent ||
                    !disk.test_read_object(ninfer::runtime::kv_tiers::DiskObjectKind::Main, page,
                                           actual.data(), actual.size()) ||
                    actual != expected) {
                    source.release();
                    return fail("ambiguous relocation reused space or corrupted its source");
                }
            } else {
                disk.set_cache_idle(true);
                if (!wait_pred(
                        [&] {
                            const auto now = packed_object_location(
                                dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, page);
                            return now && now->offset < before->offset &&
                                   fs::file_size(now->path) < before->offset + before->extent;
                        },
                        std::chrono::seconds(5))) {
                    disk.wait_idle_and_fsync();
                    const auto now = packed_object_location(
                        dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, page);
                    std::cerr << "defrag scenario=" << scenario << " before=" << before->offset
                              << " after=" << (now ? now->offset : UINT64_MAX)
                              << " file_bytes=" << fs::file_size(before->path)
                              << " drops=" << disk.snapshot().drops << '\n';
                    source.release();
                    return fail("idle defrag did not reuse a hole and trim the sparse tail");
                }
                disk.wait_idle_and_fsync();
                const auto pages = disk.test_main_page_ids(match->entry_id);
                const auto first = packed_object_location(
                    dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, pages.at(0));
                const auto second = packed_object_location(
                    dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, pages.at(1));
                if (!first || !second || first->path != second->path ||
                    second->offset != first->offset + first->extent) {
                    source.release();
                    return fail("defrag split a contiguous page run despite an adequate hole");
                }
            }
            if (pack_file_bytes(dir.path) > storage_before ||
                disk.snapshot().storage_bytes != pack_file_bytes(dir.path)) {
                source.release();
                return fail("idle defrag grew pack storage or lost its accounting");
            }
        }
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        const auto prompt = text_prompt(kept);
        const auto match  = reopened.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match || !reopened.claim(match->entry_id)) {
            source.release();
            return fail("defrag lost its retained entry on reopen");
        }
        auto destination = pool.reserve(2);
        destination.materialize_pages(2, ctx.stream);
        ninfer::runtime::kv_tiers::DiskRestoreTarget target;
        target.text           = &destination;
        target.text_pool      = &pool;
        target.text_dst_pages = 2;
        target.stream         = ctx.copy_stream;
        reopened.restore_device(match->entry_id, target);
        int result = wait_restore_bounded(reopened, ctx, "defrag restored payload stalled");
        if (result == 0) {
            result = expect_mapped_pages_equal(pool, source, destination, 2, ctx,
                                               "defrag exact restored payload");
        }
        reopened.release(match->entry_id);
        destination.release();
        source.release();
        if (result != 0) { return result; }
    }
    return test_idle_defrag_large_state(ctx, pool);
}

int test_bounded_storage_churn(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool,
                               ninfer::runtime::kv_tiers::DiskFaultPoint fault) {
    TmpDir dir("bounded-storage");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto source = pool.reserve(2);
    source.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           128ULL << 10, 4096);
    std::vector<ninfer::TokenId> latest;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        disk.test_arm_fault(fault);
        for (int round = 0; round < 320; ++round) {
            fill_logical_pages(pool, source, static_cast<std::uint8_t>(round));
            latest.assign(64, 2000 + round);
            const auto ram_id = capture_tokens(ram, pool, source, ctx, latest);
            disk.note_ram_resident(ram_id, 0);
            if (!disk.emergency_spill_ram(ram_id)) {
                source.release();
                return fail("bounded storage churn could not reuse evicted space");
            }
            disk.wait_idle_and_fsync();
            const auto physical = pack_file_bytes(dir.path);
            if (physical > cfg.capacity_bytes || disk.snapshot().storage_bytes != physical) {
                source.release();
                return fail("pack growth exceeded physical capacity or escaped accounting");
            }
            std::uint64_t metadata = 0;
            for (const auto& file : fs::recursive_directory_iterator(dir.path)) {
                if (file.is_regular_file() && file.path().extension() != ".pack") {
                    metadata += file.file_size();
                }
            }
            if (metadata > (256ULL << 10)) {
                source.release();
                return fail("metadata grew without a bounded index checkpoint");
            }
        }
        if (fault != ninfer::runtime::kv_tiers::DiskFaultPoint::None &&
            disk.snapshot().drops == 0) {
            source.release();
            return fail("index checkpoint fault did not execute during storage churn");
        }
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    const auto prompt = text_prompt(latest);
    const auto match  = reopened.plan_match(
        q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match || !reopened.claim(match->entry_id)) {
        source.release();
        return fail("bounded storage lost its newest entry after restart");
    }
    auto destination = pool.reserve(2);
    destination.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &destination;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    reopened.restore_device(match->entry_id, target);
    int result = wait_restore_bounded(reopened, ctx, "bounded storage restore stalled");
    if (result == 0) {
        result = expect_mapped_pages_equal(pool, source, destination, 1, ctx,
                                           "bounded storage reused payload");
    }
    reopened.release(match->entry_id);
    destination.release();
    source.release();
    return result;
}

int test_retirement_waits_for_payload_reader(ninfer::DeviceContext& ctx,
                                             ninfer::PagedKVPool& pool) {
    TmpDir dir("retired-reader");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto source = pool.reserve(2);
    source.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, source, 31);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    const std::vector<ninfer::TokenId> first(64, 71);
    const auto ram_id = capture_tokens(ram, pool, source, ctx, first);
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        source.release();
        return fail("reader lease spill failed");
    }
    const auto prompt = text_prompt(first);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        source.release();
        return fail("reader lease fixture is missing");
    }
    const auto page = disk.test_main_page_ids(match->entry_id).front();
    const auto location =
        packed_object_location(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, page);
    if (!location) {
        source.release();
        return fail("reader lease page is missing");
    }
    std::vector<std::uint8_t> expected(location->stored), actual(location->stored);
    if (!packed_read_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, page,
                            expected.data(), expected.size())) {
        source.release();
        return fail("reader lease oracle read failed");
    }
    UnlockedIoHold hold(disk, ninfer::runtime::kv_tiers::DiskUnlockedIo::PayloadRead);
    std::atomic<bool> read_ok{false};
    std::jthread reader([&] {
        read_ok.store(disk.test_read_object(ninfer::runtime::kv_tiers::DiskObjectKind::Main, page,
                                            actual.data(), actual.size()));
    });
    if (!hold.entered()) {
        hold.release();
        reader.join();
        source.release();
        return fail("reader lease did not reach the unlocked read");
    }
    hold.arm();
    const bool evicted = disk.test_fifo_evict_one();
    fill_logical_pages(pool, source, 97);
    const auto next_ram =
        capture_tokens(ram, pool, source, ctx, std::vector<ninfer::TokenId>(64, 83));
    disk.note_ram_resident(next_ram, 0);
    const bool spilled  = disk.emergency_spill_ram(next_ram);
    const bool returned = hold.disarm();
    hold.release();
    reader.join();
    disk.wait_idle_and_fsync();
    source.release();
    if (!evicted || !spilled || !returned || !read_ok.load() || expected != actual) {
        return fail("retirement blocked on or overwrote an in-flight payload reader");
    }
    if (packed_object_location(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, page)) {
        return fail("retired extent was not released after its reader drained");
    }
    return 0;
}

int test_backing_file_recovery(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    for (int damage = 0; damage < 3; ++damage) {
        TmpDir dir("backing-recovery");
        ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
        auto source = pool.reserve(2);
        source.materialize_pages(1, ctx.stream);
        fill_logical_pages(pool, source, 47);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               128ULL << 10, 4096);
        const std::vector<ninfer::TokenId> original(64, 51);
        fs::path path;
        {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            const auto id = capture_tokens(ram, pool, source, ctx, original);
            disk.note_ram_resident(id, 0);
            if (!disk.emergency_spill_ram(id)) {
                source.release();
                return fail("backing recovery fixture spill failed");
            }
            disk.wait_idle_and_fsync();
            const auto prompt = text_prompt(original);
            const auto match  = disk.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
            if (!match) {
                source.release();
                return fail("backing recovery fixture missing");
            }
            const auto pages    = disk.test_main_page_ids(match->entry_id);
            const auto location = packed_object_location(
                dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, pages.at(0));
            if (!location) {
                source.release();
                return fail("backing recovery location missing");
            }
            path = location->path;
        }
        if (damage == 0) {
            fs::remove(path);
        } else if (damage == 1) {
            fs::resize_file(path, 1);
        } else {
            fs::resize_file(path, 2ULL << 30);
        }
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto prompt   = text_prompt(original);
        const bool retained = disk.plan_match(q36::detail::prefix_query(
                                                  prompt, q36::detail::prefix_hash_chain(prompt)))
                                  .has_value();
        if (retained != (damage == 2) ||
            disk.snapshot().storage_bytes != pack_file_bytes(dir.path) ||
            pack_file_bytes(dir.path) > cfg.capacity_bytes) {
            source.release();
            return fail("backing recovery retained invalid data or miscounted storage");
        }
        for (int round = 0; round < 12; ++round) {
            const auto id = capture_tokens(ram, pool, source, ctx,
                                           std::vector<ninfer::TokenId>(64, 60 + round));
            disk.note_ram_resident(id, 0);
            if (!disk.emergency_spill_ram(id)) {
                source.release();
                return fail("backing recovery prevented reuse");
            }
            disk.wait_idle_and_fsync();
            if (pack_file_bytes(dir.path) > cfg.capacity_bytes ||
                disk.snapshot().storage_bytes != pack_file_bytes(dir.path)) {
                source.release();
                return fail("backing recovery permitted uncharged growth");
            }
        }
        source.release();
    }
    return 0;
}

int test_retirement_durability_failure(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    using Fault = ninfer::runtime::kv_tiers::DiskFaultPoint;
    for (const auto fault : {Fault::AfterDeleteAppend, Fault::AfterDeleteSync}) {
        TmpDir dir("retire-failure");
        ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
        auto source = pool.reserve(2);
        source.materialize_pages(1, ctx.stream);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               128ULL << 10, 4096);
        {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            for (int round = 0; round < 2; ++round) {
                fill_logical_pages(pool, source, static_cast<std::uint8_t>(30 + round));
                const auto id = capture_tokens(ram, pool, source, ctx,
                                               std::vector<ninfer::TokenId>(64, 90 + round));
                disk.note_ram_resident(id, 0);
                if (!disk.emergency_spill_ram(id)) {
                    source.release();
                    return fail("retirement fault fixture failed");
                }
            }
            disk.wait_idle_and_fsync();
            disk.test_arm_fault(fault);
            bool failed = false;
            try {
                (void)disk.test_fifo_evict_one();
            } catch (const std::runtime_error&) { failed = true; }
            if (!failed) {
                source.release();
                return fail("retirement durability fault was not exercised");
            }
            fill_logical_pages(pool, source, 32);
            const auto id =
                capture_tokens(ram, pool, source, ctx, std::vector<ninfer::TokenId>(64, 92));
            disk.note_ram_resident(id, 0);
            if (!disk.emergency_spill_ram(id)) {
                source.release();
                return fail("retirement fault prevented retry");
            }
            disk.wait_idle_and_fsync();
            if (pack_file_bytes(dir.path) > cfg.capacity_bytes ||
                pack_file_bytes(dir.path) != disk.snapshot().storage_bytes) {
                source.release();
                return fail("retirement failure lost physical accounting");
            }
        }
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        for (int round = 1; round < 3; ++round) {
            const auto prompt = text_prompt(std::vector<ninfer::TokenId>(64, 90 + round));
            const auto match  = reopened.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
            if (!match || !reopened.claim(match->entry_id)) {
                source.release();
                return fail("retirement fault lost a retained entry");
            }
            fill_logical_pages(pool, source, static_cast<std::uint8_t>(30 + round));
            auto destination = pool.reserve(2);
            destination.materialize_pages(1, ctx.stream);
            ninfer::runtime::kv_tiers::DiskRestoreTarget target;
            target.text           = &destination;
            target.text_pool      = &pool;
            target.text_dst_pages = 1;
            target.stream         = ctx.copy_stream;
            reopened.restore_device(match->entry_id, target);
            int result = wait_restore_bounded(reopened, ctx, "retirement fault restore stalled");
            if (result == 0) {
                result = expect_mapped_pages_equal(pool, source, destination, 1, ctx,
                                                   "retirement failure retained payload");
            }
            reopened.release(match->entry_id);
            destination.release();
            if (result != 0) {
                source.release();
                return result;
            }
        }
        source.release();
    }
    return 0;
}

int test_bounded_storage(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    using Fault  = ninfer::runtime::kv_tiers::DiskFaultPoint;
    int failures = test_retirement_waits_for_payload_reader(ctx, pool);
    failures += test_backing_file_recovery(ctx, pool);
    failures += test_retirement_durability_failure(ctx, pool);
    for (const auto fault : {Fault::None, Fault::AfterIndexBaseSync, Fault::AfterIndexLogSync,
                             Fault::AfterPacksetRename, Fault::AfterPacksetRootSync}) {
        failures += test_bounded_storage_churn(ctx, pool, fault);
    }
    return failures;
}

int test_disk_match_filters_unready_heads(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    using ninfer::SpeculativeBackend;
    for (int scenario = 0; scenario < 9; ++scenario) {
        TmpDir dir("match-unready");
        ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
        auto source_pages = pool.reserve(2);
        source_pages.materialize_pages(2, ctx.stream);
        fill_logical_pages(pool, source_pages, 63);
        const auto backend = scenario == 0 || scenario == 6 ? SpeculativeBackend::None
                             : scenario == 2 || scenario == 4 || scenario == 7
                                 ? SpeculativeBackend::DFlash
                                 : SpeculativeBackend::Mtp;
        const ninfer::runtime::kv_tiers::ReuseBackendPolicy policy{
            backend, backend == SpeculativeBackend::Mtp, backend == SpeculativeBackend::DFlash};
        auto cfg =
            disk_config(dir.path, ram, pool, backend == SpeculativeBackend::None ? nullptr : &pool,
                        backend, 64ULL << 20, 4096);
        const auto prompt        = text_prompt(std::vector<ninfer::TokenId>(128, 63));
        const auto chain         = q36::detail::prefix_hash_chain(prompt);
        std::uint64_t expected   = 0;
        const auto expected_base = scenario >= 5 ? 64U : 128U;
        const auto expected_path = scenario == 8 ? ninfer::PrefixReusePath::RestoreContextCheckpoint
                                                 : ninfer::PrefixReusePath::AppendAtFrontier;
        {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            auto capture = [&](std::uint32_t frontier, bool valid) {
                auto retained = prompt;
                retained.token_ids.resize(frontier);
                retained.token_ids.push_back(0);
                q36::detail::ResidentPrefixIdentity identity;
                auto source =
                    make_source(retained, identity, source_pages, pool, ctx.copy_stream, frontier);
                source.tail_hidden_valid = valid || scenario == 3 || scenario == 4 || scenario == 7;
                source.mtp_kv_valid      = valid           ? frontier - 1
                                           : scenario == 3 ? 32
                                           : scenario == 8 ? 63
                                                           : 127;
                source.dflash_context_frontier = valid                            ? frontier
                                                 : scenario == 4 || scenario == 7 ? 64
                                                                                  : 128;
                if (backend != SpeculativeBackend::None) {
                    source.backend      = &source_pages;
                    source.backend_pool = &pool;
                }
                if (scenario == 8) {
                    source.rewrite_valid    = true;
                    source.rewrite_frontier = 96;
                    source.hash_c_valid     = true;
                    source.hash_c = q36::detail::prefix_hash_at(retained.token_ids, identity, 96);
                    ninfer::runtime::kv_tiers::RamLadderHead head;
                    head.frontier = 64;
                    head.hash     = q36::detail::prefix_hash_at(retained.token_ids, identity, 64);
                    source.ladder_heads.push_back(head);
                }
                const auto id = capture_or_evict(ram, source);
                if (!id) { throw std::runtime_error("unready disk fixture capture failed"); }
                ram.wait_pending_copies();
                disk.note_ram_resident(*id, 0);
                if (!disk.emergency_spill_ram(*id)) {
                    throw std::runtime_error("unready disk fixture spill failed");
                }
                return ram.load_host(*id).disk_entry_id;
            };
            const auto invalid = capture(128, false);
            expected           = scenario == 8 ? invalid : capture(expected_base, true);
            const auto match   = disk.plan_match(q36::detail::prefix_query(prompt, chain, policy));
            if (!match || match->entry_id != expected || match->reuse_base != expected_base ||
                match->reuse != expected_path || match->committed_generation == 0) {
                std::cerr << "unready disk scenario=" << scenario << " expected=" << expected
                          << " actual=" << (match ? match->entry_id : 0) << '\n';
                return fail("unusable disk head shadowed usable candidate");
            }
        }
        {
            ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
            const auto match =
                reopened.plan_match(q36::detail::prefix_query(prompt, chain, policy));
            if (!match || match->entry_id != expected || match->reuse_base != expected_base ||
                match->reuse != expected_path) {
                std::cerr << "disk reopen readiness scenario=" << scenario
                          << " expected=" << expected << " actual=" << (match ? match->entry_id : 0)
                          << " base=" << (match ? match->reuse_base : 0) << '\n';
                return fail("disk readiness changed after reopen");
            }
            if (scenario == 8) {
                const auto backend_ids = reopened.test_backend_page_ids(expected);
                if (backend_ids.empty()) { return fail("MTP valid extent was not stored"); }
                reopened.test_break_object(backend_ids.front(),
                                           ninfer::runtime::kv_tiers::DiskObjectKind::Backend);
            }
        }
        if (scenario == 8) {
            ninfer::runtime::kv_tiers::KVDiskCache corrupted(cfg);
            if (corrupted.plan_match(q36::detail::prefix_query(prompt, chain, policy))) {
                return fail("MTP valid backend corruption survived reopen");
            }
        }
        source_pages.release();
    }
    std::cout << "disk readiness: 9 invalid-head ranking/reopen cases passed\n";
    return 0;
}

int test_disk_claim_rejects_refreshed_generation(ninfer::DeviceContext& ctx,
                                                 ninfer::PagedKVPool& pool) {
    TmpDir dir("claim-generation");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto pages = pool.reserve(1);
    pages.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, pages, 71);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    const auto prompt = text_prompt(std::vector<ninfer::TokenId>(64, 71));
    auto capture      = [&](bool valid, std::uint64_t ticket) {
        auto retained = prompt;
        retained.token_ids.push_back(0);
        q36::detail::ResidentPrefixIdentity identity;
        auto source = make_source(retained, identity, pages, pool, ctx.copy_stream, 64);
        source.tail_hidden_valid = valid;
        const auto id            = capture_or_evict(ram, source);
        if (!id) { throw std::runtime_error("generation fixture capture failed"); }
        ram.wait_pending_copies();
        disk.note_ram_resident(*id, ticket);
        if (!disk.emergency_spill_ram(*id)) {
            throw std::runtime_error("generation fixture spill failed");
        }
        return ram.load_host(*id).disk_entry_id;
    };
    const auto id    = capture(true, 0);
    const auto chain = q36::detail::prefix_hash_chain(prompt);
    const auto match = disk.plan_match(q36::detail::prefix_query(prompt, chain));
    if (!match || match->committed_generation == 0) {
        return fail("generation fixture match missing");
    }
    if (capture(false, id) != id) {
        return fail("generation fixture failed to refresh same entry");
    }
    if (disk.claim(id, match->hash_f, match->execution_frontier, match->reuse_base, match->reuse,
                   match->committed_generation)) {
        disk.release(id);
        return fail("claim accepted changed same-hash frontier generation");
    }
    if (disk.plan_match(q36::detail::prefix_query(prompt, chain))) {
        return fail("refreshed invalid tail remained reusable");
    }
    if (capture(true, id) != id) { return fail("generation retry refresh failed"); }
    const auto fresh = disk.plan_match(q36::detail::prefix_query(prompt, chain));
    if (!fresh || fresh->committed_generation <= match->committed_generation ||
        !disk.claim(id, fresh->hash_f, fresh->execution_frontier, fresh->reuse_base, fresh->reuse,
                    fresh->committed_generation)) {
        return fail("fresh generation could not be claimed after stale-plan rejection");
    }
    disk.release(id);
    // The claim lands while an idle refresh is outside the mutex after its meta rename. It
    // claims the old generation without waiting; the refresh abandons, its meta rollback
    // fails, and the new generation is published. The stale claim's restore must then be a
    // CacheRestoreFailure cache miss at setup, never a restore of the newer generation.
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source            = make_source(retained, identity, pages, pool, ctx.copy_stream, 64);
    const auto refresh_ram = capture_or_evict(ram, source);
    if (!refresh_ram) { return fail("claim-during-refresh capture failed"); }
    ram.wait_pending_copies();
    disk.note_ram_resident(*refresh_ram, id);
    bool claimed = false;
    {
        UnlockedIoHold fsync(disk, ninfer::runtime::kv_tiers::DiskUnlockedIo::CommitMetaRenamed);
        disk.test_arm_fail_rollback_meta();
        disk.request_idle_spill();
        if (!fsync.entered()) {
            fsync.release();
            disk.cancel_idle_spill();
            return fail("claim-during-refresh never reached the meta rename");
        }
        fsync.arm();
        claimed = disk.claim(id, fresh->hash_f, fresh->execution_frontier, fresh->reuse_base,
                             fresh->reuse, fresh->committed_generation);
        if (!fsync.disarm()) {
            if (claimed) { disk.release(id); }
            return fail("claim waited for the in-flight refresh commit");
        }
        fsync.release();
    }
    if (!claimed) { return fail("claim of the current generation failed during a refresh"); }
    disk.wait_idle_and_fsync();
    const auto stale_restore_misses = [&](auto&& restore) {
        try {
            restore();
        } catch (const ninfer::runtime::CacheRestoreFailure& error) {
            return error.kind() == ninfer::runtime::CacheRestoreFailureKind::StalePlan;
        } catch (const std::exception& e) {
            std::cerr << "stale-generation restore threw " << e.what() << '\n';
        }
        return false;
    };
    if (!stale_restore_misses([&] { (void)disk.load_host(id, fresh->committed_generation); })) {
        disk.release(id);
        return fail("stale claim's host load did not miss on the published generation");
    }
    {
        auto dest = pool.reserve(1);
        dest.materialize_pages(1, ctx.stream);
        ninfer::runtime::kv_tiers::DiskRestoreTarget target;
        target.text                 = &dest;
        target.text_pool            = &pool;
        target.text_dst_pages       = 1;
        target.stream               = ctx.copy_stream;
        target.committed_generation = fresh->committed_generation;
        const bool missed = stale_restore_misses([&] { (void)disk.restore_device(id, target); });
        dest.release();
        if (!missed) {
            disk.cancel_restore();
            disk.release(id);
            return fail("stale claim's restore did not miss on the published generation");
        }
    }
    // Planning skips a claimed entry, so the published generation is visible once released.
    disk.release(id);
    const auto after_refresh = disk.plan_match(q36::detail::prefix_query(prompt, chain));
    if (!after_refresh || after_refresh->committed_generation <= fresh->committed_generation) {
        return fail("failed refresh rollback did not publish the new generation");
    }
    if (!disk.claim(id, after_refresh->hash_f, after_refresh->execution_frontier,
                    after_refresh->reuse_base, after_refresh->reuse,
                    after_refresh->committed_generation)) {
        return fail("published refresh generation could not be claimed");
    }
    disk.release(id);
    pages.release();
    std::cout << "disk generation: before-claim and during-refresh claim cases passed\n";
    return 0;
}

int test_unlink_retry_under_allocation_pressure(ninfer::DeviceContext& ctx,
                                                ninfer::PagedKVPool& pool) {
    for (bool unlock : {false, true}) {
        TmpDir dir("unlink-allocation");
        ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
        auto source = pool.reserve(1);
        source.materialize_pages(1, ctx.stream);
        fill_logical_pages(pool, source, 31);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               64ULL << 20, 4096);
        const auto prompt = text_prompt(std::vector<ninfer::TokenId>(64, 31));
        {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            const auto ram_id =
                capture_tokens(ram, pool, source, ctx, std::vector<ninfer::TokenId>(64, 31));
            disk.note_ram_resident(ram_id, 0);
            if (!disk.emergency_spill_ram(ram_id)) { return fail("unlink pressure spill failed"); }
            disk.test_arm_fail_entry_unlink();
            if (!disk.test_fifo_evict_one_unpersisted()) {
                return fail("unlink pressure did not tombstone entry");
            }
            bool escaped                 = false;
            bool removed                 = false;
            fail_disk_caller_allocations = true;
            try {
                removed = disk.test_flush_pending_unlinks(unlock);
            } catch (const std::bad_alloc&) { escaped = true; }
            fail_disk_caller_allocations = false;
            if (escaped || removed) {
                return fail("unlink retry bookkeeping escaped allocation failure");
            }
            // Reacquiring the mutex proves the unlocked cleanup path restored
            // its caller's ownership even though filesystem work threw.
            if (disk.plan_match(
                    q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
                return fail("unlink failure resurrected tombstoned entry");
            }
        }
        {
            ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
            if (reopened.plan_match(
                    q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
                return fail("unlink retry failure resurrected entry after reopen");
            }
        }
        source.release();
    }
    std::cout << "unlink allocation: locked/unlocked tombstone retries passed\n";
    return 0;
}

int test_spill_batch_allocation_and_promotion(ninfer::DeviceContext& ctx) {
    auto plan = plan_paged_cache(20, 8, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    auto source = pool.reserve(8);
    auto dest   = pool.reserve(8);
    source.materialize_pages(8, ctx.stream);
    dest.materialize_pages(8, ctx.stream);
    fill_logical_pages(pool, source, 119);
    for (bool emergency : {false, true}) {
        for (std::uint32_t batch : {2U, 4U, 8U}) {
            TmpDir dir("batch-allocation");
            ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
            auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   64ULL << 20, 4096);
            cfg.pack_page_batch = batch;
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            const std::vector<ninfer::TokenId> tokens(512, 53);
            const auto ram_id = capture_tokens(ram, pool, source, ctx, tokens);
            disk.note_ram_resident(ram_id, 0);
            disk.test_arm_fail_page_batch_allocation();
            const auto drops = disk.snapshot().drops;
            std::atomic<bool> done{false};
            bool spilled = false;
            std::thread operation([&] {
                if (emergency) {
                    spilled = disk.emergency_spill_ram(ram_id);
                } else {
                    disk.request_idle_spill();
                    (void)wait_pred([&] { return disk.test_failed_page_batch_size() != 0; },
                                    std::chrono::seconds(5));
                    disk.wait_idle_and_fsync();
                }
                done.store(true);
            });
            if (!wait_pred([&] { return done.load(); }, std::chrono::seconds(8))) {
                std::cerr << "batch allocation hung: emergency=" << emergency << " batch=" << batch
                          << " inflight=" << disk.test_payload_io_inflight() << '\n';
                std::_Exit(1);
            }
            operation.join();
            if (spilled || disk.ram_is_durable(ram_id) || disk.snapshot().drops <= drops ||
                disk.test_payload_io_inflight() != 0 ||
                disk.test_failed_page_batch_size() != batch) {
                std::cerr << "batch allocation emergency=" << emergency << " batch=" << batch
                          << " observed=" << disk.test_failed_page_batch_size()
                          << " spilled=" << spilled << " durable=" << disk.ram_is_durable(ram_id)
                          << " drops=" << disk.snapshot().drops - drops
                          << " inflight=" << disk.test_payload_io_inflight() << '\n';
                return fail("batch allocation did not retire all acquired jobs");
            }
            disk.cancel_idle_spill();
            if (!oldest_unpinned(ram) || !disk.emergency_spill_ram(ram_id)) {
                return fail("batch allocation prevented subsequent spill");
            }
            const auto prompt = text_prompt(tokens);
            auto match        = disk.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
            if (!match || !disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
                return fail("batch allocation retry did not produce a claimable entry");
            }
            ninfer::runtime::kv_tiers::DiskRestoreTarget target;
            target.text           = &dest;
            target.text_pool      = &pool;
            target.text_dst_pages = 8;
            target.stream         = ctx.copy_stream;
            const auto ticket     = disk.restore_device(match->entry_id, target);
            if (wait_restore_bounded(disk, ctx, "batch allocation retry restore hung")) {
                return 1;
            }
            disk.release_restore_ticket(ticket);
            disk.release(match->entry_id);
            std::vector<std::uint8_t> expected(ninfer::paged_kv_logical_page_bytes(pool));
            std::vector<std::uint8_t> actual(expected.size());
            for (std::uint32_t page = 0; page < 8; ++page) {
                ninfer::pack_paged_kv_logical_page_to_host(source, pool, page, expected.data(),
                                                           ctx.stream);
                ninfer::pack_paged_kv_logical_page_to_host(dest, pool, page, actual.data(),
                                                           ctx.stream);
                ctx.synchronize_all();
                if (expected != actual) { return fail("batch allocation retry page mismatch"); }
            }
        }
    }
    {
        TmpDir dir("promotion-allocation");
        ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               64ULL << 20, 4096);
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id =
            capture_tokens(ram, pool, source, ctx, std::vector<ninfer::TokenId>(512, 59));
        disk.note_ram_resident(ram_id, 0);
        disk.test_arm_payload_take_barrier();
        disk.request_idle_spill();
        if (!wait_pred([&] { return disk.test_payload_take_entered(); }, std::chrono::seconds(5))) {
            disk.test_release_payload_take_barrier();
            return fail("promotion pressure fixture did not dequeue idle payload");
        }
        // The worker holds one page; seven pages plus commit must move to the
        // emergency queue while this caller cannot allocate deque blocks.
        std::atomic<bool> entered{false};
        std::thread release([&] {
            while (!entered.load()) { std::this_thread::yield(); }
            // Wait until the caller changes the session priority under mutex.
            (void)wait_pred([&] { return disk.test_emergency_queued(); }, std::chrono::seconds(5));
            disk.test_release_payload_take_barrier();
        });
        bool spilled                 = false;
        bool escaped                 = false;
        fail_disk_caller_allocations = true;
        entered.store(true);
        try {
            spilled = disk.emergency_spill_ram(ram_id);
        } catch (const std::bad_alloc&) { escaped = true; }
        fail_disk_caller_allocations = false;
        disk.test_release_payload_take_barrier();
        release.join();
        if (escaped || !spilled || disk.test_payload_io_inflight() != 0) {
            return fail("promotion allocated or failed to complete under caller memory pressure");
        }
        disk.wait_idle_and_fsync();
        if (!oldest_unpinned(ram)) { return fail("promotion leaked RAM pin"); }
    }
    source.release();
    dest.release();
    std::cout << "spill allocation: 6 batch retirement/retry cases and idle promotion passed\n";
    return 0;
}

int test_pack_rollover_and_partial_pwritev(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    constexpr std::uint64_t kSegmentBytes = 1ULL << 30;
    const std::uint64_t payload           = ninfer::paged_kv_logical_page_bytes(pool);
    const std::uint64_t extent =
        (ninfer::runtime::kv_tiers::kDiskPageHeaderBytes + payload +
         ninfer::runtime::kv_tiers::kDiskPageIoAlignment - 1) &
        ~(static_cast<std::uint64_t>(ninfer::runtime::kv_tiers::kDiskPageIoAlignment) - 1);
    auto exercise = [&](const char* name, std::uint64_t tail, std::uint32_t expected_segment,
                        std::uint64_t expected_offset, bool partial) -> int {
        TmpDir dir(name);
        ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
        auto alloc = pool.reserve(2);
        alloc.materialize_pages(1, ctx.stream);
        fill_logical_pages(pool, alloc, partial ? 41 : 57);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               2ULL << 30, 4096);
        const std::vector<ninfer::TokenId> tokens(64, partial ? 41 : 57);
        {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            disk.test_set_pack_position(ninfer::runtime::kv_tiers::DiskObjectKind::Main, 0, tail);
            if (partial) { disk.test_arm_partial_pwritev(7); }
            const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
            disk.note_ram_resident(ram_id, 0);
            if (!disk.emergency_spill_ram(ram_id)) {
                alloc.release();
                return fail("pack rollover/partial spill failed");
            }
            const auto prompt = text_prompt(tokens);
            const auto match  = disk.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
            if (!match) {
                alloc.release();
                return fail("pack rollover/partial entry was not hittable");
            }
            const auto pages = disk.test_main_page_ids(match->entry_id);
            const auto loc =
                pages.empty()
                    ? std::optional<PackedObjectLocation>{}
                    : packed_object_location(
                          dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, pages.front());
            if (!loc || loc->offset != expected_offset ||
                loc->path.filename() !=
                    (expected_segment == 0 ? "00000000.pack" : "00000001.pack") ||
                loc->extent != extent) {
                alloc.release();
                return fail("pack rollover chose the wrong segment boundary");
            }
        }
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        const auto prompt = text_prompt(tokens);
        if (!reopened.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
            alloc.release();
            return fail("partial pwritev/rollover record failed restart audit");
        }
        alloc.release();
        return 0;
    };

    if (const int rc =
            exercise("pack-roll-exact", kSegmentBytes - extent, 0, kSegmentBytes - extent, true);
        rc != 0) {
        return rc;
    }
    return exercise("pack-roll-next",
                    kSegmentBytes - extent + ninfer::runtime::kv_tiers::kDiskPageIoAlignment, 1, 0,
                    false);
}

int test_spill_durability_phase_matrix(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    using Fault               = ninfer::runtime::kv_tiers::DiskFaultPoint;
    const std::array pre_meta = {
        Fault::AfterRecordWrite, Fault::AfterPackSync,     Fault::AfterMapAppend,
        Fault::AfterMapSync,     Fault::AfterMetaTmpWrite, Fault::AfterMetaTmpSync,
    };
    const std::array post_rename = {Fault::AfterMetaRename, Fault::AfterEntryDirSync,
                                    Fault::AfterEntryParentSync};
    auto exercise                = [&](Fault point, bool published, int ordinal) -> int {
        TmpDir dir((std::string("spill-phase-") + std::to_string(ordinal)).c_str());
        ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
        auto alloc = pool.reserve(2);
        alloc.materialize_pages(1, ctx.stream);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               64ULL << 20, 4096);
        const std::vector<ninfer::TokenId> tokens(64, 101 + ordinal);
        {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
            disk.note_ram_resident(ram_id, 0);
            disk.test_arm_fault(point);
            (void)disk.emergency_spill_ram(ram_id);
        }
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        const auto prompt  = text_prompt(tokens);
        const bool matched = static_cast<bool>(reopened.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt))));
        if (matched != published) {
            alloc.release();
            return fail("spill durability phase exposed the wrong restart generation");
        }
        alloc.release();
        return 0;
    };
    int ordinal = 0;
    for (Fault point : pre_meta) {
        if (const int rc = exercise(point, false, ordinal++); rc != 0) { return rc; }
    }
    for (Fault point : post_rename) {
        if (const int rc = exercise(point, true, ordinal++); rc != 0) { return rc; }
    }
    return 0;
}

int test_packset_bootstrap_phase_matrix(ninfer::PagedKVPool& pool) {
    using Fault             = ninfer::runtime::kv_tiers::DiskFaultPoint;
    const std::array points = {Fault::AfterPacksetTmpWrite, Fault::AfterPacksetTmpSync,
                               Fault::AfterPacksetRename, Fault::AfterPacksetRootSync};
    int ordinal             = 0;
    for (Fault point : points) {
        TmpDir dir((std::string("packset-phase-") + std::to_string(ordinal++)).c_str());
        ninfer::runtime::kv_tiers::KVRamCache ram(8ULL << 20);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               16ULL << 20, 4096);
        cfg.test_fault_point = point;
        bool threw           = false;
        try {
            ninfer::runtime::kv_tiers::KVDiskCache failed(cfg);
        } catch (...) { threw = true; }
        if (!threw) { return fail("PACKSET bootstrap phase fault did not interrupt publication"); }
        cfg.test_fault_point = Fault::None;
        try {
            ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        } catch (const std::exception& e) {
            std::cerr << "PACKSET bootstrap recovery threw: " << e.what() << '\n';
            return fail("PACKSET bootstrap phase was not restart recoverable");
        }
    }
    return 0;
}

int test_tombstone_durability_phase_matrix(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    using Fault             = ninfer::runtime::kv_tiers::DiskFaultPoint;
    const std::array points = {Fault::AfterTombstoneTmpWrite, Fault::AfterTombstoneTmpSync,
                               Fault::AfterTombstoneRename, Fault::AfterTombstoneDirSync};
    int ordinal             = 0;
    for (Fault point : points) {
        TmpDir dir((std::string("tombstone-phase-") + std::to_string(ordinal)).c_str());
        ninfer::runtime::kv_tiers::KVRamCache ram(24ULL << 20);
        auto alloc = pool.reserve(2);
        alloc.materialize_pages(1, ctx.stream);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               32ULL << 20, 4096);
        const std::vector<ninfer::TokenId> tokens(64, 171 + ordinal);
        {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
            disk.note_ram_resident(ram_id, 0);
            if (!disk.emergency_spill_ram(ram_id)) {
                alloc.release();
                return fail("tombstone phase fixture spill failed");
            }
            disk.test_arm_fault(point);
            (void)disk.test_fifo_evict_one();
        }
        // A failed eviction returns the entry to service and removes any tombstone its
        // attempt renamed, so every phase reopens with the entry.
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        const auto prompt  = text_prompt(tokens);
        const bool matched = static_cast<bool>(reopened.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt))));
        std::error_code ec;
        const bool tombstoned =
            fs::exists(dir.path / "tombstones", ec) && !fs::is_empty(dir.path / "tombstones", ec);
        if (!matched || tombstoned) {
            alloc.release();
            return fail("failed tombstone phase dropped an entry that returned to service");
        }
        ++ordinal;
        alloc.release();
    }
    return 0;
}

int test_physical_preflight_rejects_before_pack_write(ninfer::DeviceContext& ctx,
                                                      ninfer::PagedKVPool& pool) {
    TmpDir dir("pack-preflight");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    const std::vector<ninfer::TokenId> tokens{71, 72, 73, 74};
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    const auto before = read_bytes(active_map_path(dir.path, ".log"));
    disk.test_set_free_bytes_override(0);
    if (disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("pack-preflight admitted a spill with no physical room");
    }
    if (disk.snapshot()
            .drop_reasons[static_cast<std::size_t>(ninfer::KvDiskDropReason::SpillNoRoom)] != 1) {
        alloc.release();
        return fail("pack-preflight refusal was not attributed to spill_no_room");
    }
    const auto after = read_bytes(active_map_path(dir.path, ".log"));
    if (before != after || disk.snapshot().used_bytes != 0 ||
        disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
        alloc.release();
        return fail("pack-preflight wrote or published data before physical admission");
    }
    alloc.release();
    return 0;
}

int test_low_free_recycled_extent_rejects_without_write(ninfer::DeviceContext& ctx,
                                                        ninfer::PagedKVPool& pool) {
    TmpDir dir("pack-low-free-garbage");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    std::vector<std::vector<ninfer::TokenId>> retained;
    const auto total_bytes = [](const auto& snapshot) {
        std::uint64_t total = 0;
        for (const auto& [path, bytes] : snapshot) {
            (void)path;
            total += bytes;
        }
        return total;
    };
    std::uint64_t before_last_spill = 0;
    for (ninfer::TokenId value = 81; value < 86; ++value) {
        if (value == 85) {
            before_last_spill = total_bytes(file_size_snapshot(dir.path / "packs"));
        }
        retained.emplace_back(64, value);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, retained.back());
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("low-free fixture spill failed");
        }
    }
    const std::uint64_t append_bytes =
        total_bytes(file_size_snapshot(dir.path / "packs")) - before_last_spill;
    if (append_bytes == 0) {
        alloc.release();
        return fail("low-free fixture could not measure append bytes");
    }
    if (!disk.test_fifo_evict_one()) {
        alloc.release();
        return fail("low-free fixture could not create reusable extents");
    }
    const auto before_packs   = file_size_snapshot(dir.path / "packs");
    const auto before_maps    = file_size_snapshot(dir.path / "maps");
    const auto before_packset = read_bytes(dir.path / "PACKSET");
    const std::vector<ninfer::TokenId> rejected(64, 99);
    const auto rejected_ram = capture_tokens(ram, pool, alloc, ctx, rejected);
    disk.note_ram_resident(rejected_ram, 0);
    constexpr std::uint64_t kMetadataSlack = 1ULL << 20;
    disk.test_set_free_bytes_override(append_bytes + kMetadataSlack - 1);
    if (disk.emergency_spill_ram(rejected_ram)) {
        alloc.release();
        return fail("low-free recycled-extent spill was admitted");
    }
    if (file_size_snapshot(dir.path / "packs") != before_packs ||
        file_size_snapshot(dir.path / "maps") != before_maps ||
        read_bytes(dir.path / "PACKSET") != before_packset) {
        alloc.release();
        return fail("low-free refusal wrote or published packed state");
    }
    for (std::size_t i = 1; i < retained.size(); ++i) {
        const auto prompt = text_prompt(retained[i]);
        if (!disk.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
            alloc.release();
            return fail("low-free refusal lost an existing retained entry");
        }
    }
    const auto rejected_prompt = text_prompt(rejected);
    if (disk.plan_match(q36::detail::prefix_query(
            rejected_prompt, q36::detail::prefix_hash_chain(rejected_prompt)))) {
        alloc.release();
        return fail("low-free refusal published the rejected entry");
    }
    const std::vector<ninfer::TokenId> accepted(64, 100);
    const auto accepted_ram = capture_tokens(ram, pool, alloc, ctx, accepted);
    disk.note_ram_resident(accepted_ram, 0);
    disk.test_set_free_bytes_override(append_bytes + kMetadataSlack);
    if (!disk.emergency_spill_ram(accepted_ram)) {
        alloc.release();
        return fail("low-free exact append-plus-slack boundary was rejected");
    }
    const auto accepted_prompt = text_prompt(accepted);
    if (!disk.plan_match(q36::detail::prefix_query(
            accepted_prompt, q36::detail::prefix_hash_chain(accepted_prompt)))) {
        alloc.release();
        return fail("low-free exact boundary spill was not published");
    }
    alloc.release();
    return 0;
}

int test_restore_pread_fail(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("pread");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, {2, 3, 4, 5});
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("pread-fail spill failed");
    }
    const auto prompt = text_prompt({2, 3, 4, 5});
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("pread-fail match failed");
    }
    const auto pages = disk.test_main_page_ids(match->entry_id);
    disk.claim(match->entry_id);
    disk.test_break_object(pages.front(), ninfer::runtime::kv_tiers::DiskObjectKind::Main);
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match->entry_id, target);
    bool threw = false;
    try {
        disk.wait_copies();
    } catch (const std::runtime_error&) { threw = true; }
    if (!threw) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("broken object restore did not fail");
    }
    if (disk.copies_ready()) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("failed restore reported copies_ready");
    }
    disk.cancel_restore();
    if (!disk.copies_ready()) {
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("cancel_restore left copies_ready false");
    }
    disk.release(match->entry_id);
    if (!disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
        dest.release();
        alloc.release();
        return fail("restore pread fail consumed the pin");
    }
    dest.release();
    alloc.release();
    return 0;
}

int test_cancelled_restore_job_does_not_poison_next(ninfer::DeviceContext& ctx,
                                                    ninfer::PagedKVPool& pool) {
    TmpDir dir("stale-job");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_restore_job_barrier(); }
    } barrier{disk};

    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, {2, 3, 4, 5});
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("stale-job spill A failed");
    }
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, {6, 7, 8, 9});
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("stale-job spill B failed");
    }
    const auto prompt_a = text_prompt({2, 3, 4, 5});
    const auto prompt_b = text_prompt({6, 7, 8, 9});
    const auto match_a  = disk.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    const auto match_b = disk.plan_match(
        q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
    if (!match_a || !match_b || match_a->entry_id == match_b->entry_id) {
        alloc.release();
        return fail("stale-job did not persist two distinct entries");
    }

    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;

    auto wait_dequeued = [&](const char* label) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!disk.test_restore_job_dequeued() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!disk.test_restore_job_dequeued()) { return fail(label); }
        return 0;
    };

    if (!disk.claim(match_a->entry_id)) {
        dest.release();
        alloc.release();
        return fail("stale-job claim A failed");
    }
    disk.test_arm_restore_job_barrier();
    disk.restore_device(match_a->entry_id, target);
    if (const int rc = wait_dequeued("stale-job A RestoreRead was not dequeued"); rc != 0) {
        cancel_restore_releasing_dequeued_job(disk);
        disk.release(match_a->entry_id);
        dest.release();
        alloc.release();
        return rc;
    }
    const auto pages_a = disk.test_main_page_ids(match_a->entry_id);
    if (pages_a.empty()) {
        cancel_restore_releasing_dequeued_job(disk);
        disk.release(match_a->entry_id);
        dest.release();
        alloc.release();
        return fail("stale-job A stored no main pages");
    }
    disk.test_break_object(pages_a.front(), ninfer::runtime::kv_tiers::DiskObjectKind::Main);
    cancel_restore_releasing_dequeued_job(disk);
    disk.release(match_a->entry_id);

    if (!disk.claim(match_b->entry_id)) {
        dest.release();
        alloc.release();
        return fail("stale-job claim B failed");
    }
    const auto drops_before = disk.snapshot().drops;
    disk.restore_device(match_b->entry_id, target);
    disk.test_release_restore_job_barrier();
    try {
        if (const int rc =
                wait_restore_bounded(disk, ctx, "stale-job different-entry restore hung");
            rc != 0) {
            disk.release(match_b->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        cancel_restore_releasing_dequeued_job(disk);
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "stale-job different-entry restore threw: " << e.what() << '\n';
        return 1;
    }
    if (disk.snapshot().drops != drops_before) {
        cancel_restore_releasing_dequeued_job(disk);
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        return fail("stale RestoreRead failure poisoned a different-entry restore");
    }
    cancel_restore_releasing_dequeued_job(disk);

    disk.test_arm_restore_job_barrier();
    disk.restore_device(match_b->entry_id, target);
    if (const int rc = wait_dequeued("stale-job same-entry RestoreRead was not dequeued");
        rc != 0) {
        cancel_restore_releasing_dequeued_job(disk);
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        return rc;
    }
    cancel_restore_releasing_dequeued_job(disk);
    const auto drops_same = disk.snapshot().drops;
    disk.restore_device(match_b->entry_id, target);
    disk.test_release_restore_job_barrier();
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "stale-job same-entry restore hung");
            rc != 0) {
            disk.release(match_b->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        cancel_restore_releasing_dequeued_job(disk);
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "stale-job same-entry restore threw: " << e.what() << '\n';
        return 1;
    }
    if (disk.snapshot().drops != drops_same) {
        cancel_restore_releasing_dequeued_job(disk);
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        return fail("cancelled RestoreRead poisoned a same-entry restore");
    }
    cancel_restore_releasing_dequeued_job(disk);
    disk.release(match_b->entry_id);
    if (!disk.plan_match(
            q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)))) {
        dest.release();
        alloc.release();
        return fail("stale-job restore consumed the inclusive B entry");
    }
    dest.release();
    alloc.release();
    return 0;
}

int test_stale_state_load_does_not_publish_wrong_head(ninfer::DeviceContext& ctx,
                                                      ninfer::PagedKVPool& pool) {
    TmpDir dir("stale-state");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    ninfer::DeviceBuffer hid_cur(64);
    hid_cur.fill(0xaa);
    ninfer::Tensor hidden_cur(hid_cur.p, ninfer::DType::U8, {64});
    source.tail_hidden = &hidden_cur;
    std::vector<unsigned char> rollback_host(64, 0xbb);
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier     = 3;
    rollback.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 3);
    rollback.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.hidden       = rollback_host.data();
    rollback.hidden_bytes = 64;
    source.ladder_heads   = {rollback};
    auto id               = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("stale-state capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   32ULL << 20, 4096);
    cfg.hidden_bytes = 64;
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_restore_state_barrier(); }
    } barrier{disk};

    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("stale-state spill failed");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("stale-state exact match failed");
    }
    auto prompt3  = text_prompt({3, 3, 3});
    const auto rb = disk.plan_match(
        q36::detail::prefix_query(prompt3, q36::detail::prefix_hash_chain(prompt3)));
    if (!rb || rb->reuse_base != 3 || rb->reuse != ninfer::PrefixReusePath::RestoreTurnRollback) {
        alloc.release();
        return fail("stale-state did not advertise the rollback head");
    }
    if (!disk.claim(match->entry_id)) {
        alloc.release();
        return fail("stale-state claim failed");
    }
    ninfer::DeviceBuffer hid_out(64);
    hid_out.fill(0);
    ninfer::Tensor hidden_out(hid_out.p, ninfer::DType::U8, {64});
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget current;
    current.text           = &dest;
    current.text_pool      = &pool;
    current.text_dst_pages = 1;
    current.tail_hidden    = &hidden_out;
    current.stream         = ctx.copy_stream;
    disk.test_arm_restore_state_barrier();
    disk.restore_device(match->entry_id, current);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!disk.test_restore_state_entered() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!disk.test_restore_state_entered()) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("stale-state load did not enter the I/O window");
    }
    disk.cancel_restore();
    hid_out.fill(0);
    ninfer::runtime::kv_tiers::DiskRestoreTarget rollback_tgt;
    rollback_tgt.text           = &dest;
    rollback_tgt.text_pool      = &pool;
    rollback_tgt.text_dst_pages = 1;
    rollback_tgt.tail_hidden    = &hidden_out;
    rollback_tgt.reuse          = rb->reuse;
    rollback_tgt.reuse_base     = rb->reuse_base;
    rollback_tgt.stream         = ctx.copy_stream;
    disk.restore_device(match->entry_id, rollback_tgt);
    disk.test_release_restore_state_barrier();
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "stale-state rollback restore hung");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "stale-state rollback restore threw: " << e.what() << '\n';
        return 1;
    }
    ctx.synchronize_all();
    std::vector<unsigned char> got(64);
    CUDA_CHECK(cudaMemcpy(got.data(), hid_out.p, got.size(), cudaMemcpyDeviceToHost));
    if (std::any_of(got.begin(), got.end(), [](unsigned char c) { return c != 0xbb; })) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("stale current-state load published into a rollback restore");
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_stale_state_failure_does_not_poison_next(ninfer::DeviceContext& ctx,
                                                  ninfer::PagedKVPool& pool) {
    TmpDir dir("stale-fail");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   32ULL << 20, 4096);
    cfg.hidden_bytes = 64;
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_restore_state_barrier(); }
    } barrier{disk};

    ninfer::DeviceBuffer hid_a(64);
    hid_a.fill(0x11);
    ninfer::Tensor hidden_a(hid_a.p, ninfer::DType::U8, {64});
    auto prompt_a   = text_prompt({2, 3, 4, 5});
    auto retained_a = prompt_a;
    retained_a.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity_a;
    auto source_a        = make_source(retained_a, identity_a, alloc, pool, ctx.copy_stream, 4);
    source_a.tail_hidden = &hidden_a;
    auto ram_a           = capture_or_evict(ram, source_a);
    if (!ram_a) {
        alloc.release();
        return fail("stale-fail capture A failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    disk.note_ram_resident(*ram_a, 0);
    if (!disk.emergency_spill_ram(*ram_a)) {
        alloc.release();
        return fail("stale-fail spill A failed");
    }

    ninfer::DeviceBuffer hid_b(64);
    hid_b.fill(0x22);
    ninfer::Tensor hidden_b(hid_b.p, ninfer::DType::U8, {64});
    auto prompt_b   = text_prompt({6, 7, 8, 9});
    auto retained_b = prompt_b;
    retained_b.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity_b;
    auto source_b        = make_source(retained_b, identity_b, alloc, pool, ctx.copy_stream, 4);
    source_b.tail_hidden = &hidden_b;
    auto ram_b           = capture_or_evict(ram, source_b);
    if (!ram_b) {
        alloc.release();
        return fail("stale-fail capture B failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    disk.note_ram_resident(*ram_b, 0);
    if (!disk.emergency_spill_ram(*ram_b)) {
        alloc.release();
        return fail("stale-fail spill B failed");
    }

    const auto match_a = disk.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    const auto match_b = disk.plan_match(
        q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
    if (!match_a || !match_b || match_a->entry_id == match_b->entry_id) {
        alloc.release();
        return fail("stale-fail did not persist two entries");
    }
    const auto hidden_id = disk.test_load_meta(match_a->entry_id).current_hidden_id;
    if (hidden_id == 0) {
        alloc.release();
        return fail("stale-fail stored no current hidden");
    }
    if (!disk.claim(match_a->entry_id)) {
        alloc.release();
        return fail("stale-fail claim A failed");
    }
    ninfer::DeviceBuffer hid_out(64);
    ninfer::Tensor hidden_out(hid_out.p, ninfer::DType::U8, {64});
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.tail_hidden    = &hidden_out;
    target.stream         = ctx.copy_stream;
    disk.test_reset_restore_loop_idle_spins();
    disk.test_arm_restore_state_barrier();
    disk.restore_device(match_a->entry_id, target);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!disk.test_restore_state_entered() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!disk.test_restore_state_entered()) {
        disk.cancel_restore();
        disk.release(match_a->entry_id);
        dest.release();
        alloc.release();
        return fail("stale-fail state load did not enter the I/O window");
    }
    disk.test_break_object(hidden_id, ninfer::runtime::kv_tiers::DiskObjectKind::State);
    disk.cancel_restore();
    disk.release(match_a->entry_id);
    if (!disk.claim(match_b->entry_id)) {
        dest.release();
        alloc.release();
        return fail("stale-fail claim B failed");
    }
    const auto drops_before = disk.snapshot().drops;
    disk.restore_device(match_b->entry_id, target);
    disk.test_release_restore_state_barrier();
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "stale-fail B restore hung"); rc != 0) {
            disk.release(match_b->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "stale-fail B restore threw: " << e.what() << '\n';
        return 1;
    }
    if (disk.snapshot().drops != drops_before) {
        disk.cancel_restore();
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        return fail("stale state-load failure poisoned a different-entry restore");
    }
    disk.cancel_restore();
    disk.release(match_b->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_copy_event_lease_survives_next_restore(ninfer::DeviceContext& ctx,
                                                ninfer::PagedKVPool& pool) {
    TmpDir dir("copy-lease");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_copy_lease_barrier(); }
    } barrier{disk};

    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, {2, 3, 4, 5});
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("copy-lease spill A failed");
    }
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, {6, 7, 8, 9});
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("copy-lease spill B failed");
    }
    const auto prompt_a = text_prompt({2, 3, 4, 5});
    const auto prompt_b = text_prompt({6, 7, 8, 9});
    const auto match_a  = disk.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    const auto match_b = disk.plan_match(
        q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
    if (!match_a || !match_b || match_a->entry_id == match_b->entry_id) {
        alloc.release();
        return fail("copy-lease did not persist two entries");
    }
    if (!disk.claim(match_a->entry_id)) {
        alloc.release();
        return fail("copy-lease claim A failed");
    }
    auto dest_a = pool.reserve(2);
    dest_a.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target_a;
    target_a.text           = &dest_a;
    target_a.text_pool      = &pool;
    target_a.text_dst_pages = 1;
    target_a.stream         = ctx.copy_stream;
    disk.test_arm_copy_lease_barrier();
    disk.restore_device(match_a->entry_id, target_a);
    std::exception_ptr wait_error;
    std::thread waiter([&] {
        try {
            disk.wait_copies();
        } catch (...) { wait_error = std::current_exception(); }
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (!disk.test_copy_event_leased() && std::chrono::steady_clock::now() < deadline) {
        disk.pump_restore(ctx.copy_stream);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!disk.test_copy_event_leased()) {
        disk.test_release_copy_lease_barrier();
        disk.cancel_restore();
        waiter.join();
        disk.release(match_a->entry_id);
        dest_a.release();
        alloc.release();
        return fail("copy-lease waiter did not lease a completion event");
    }
    if (disk.test_retired_copy_events() < 1) {
        disk.test_release_copy_lease_barrier();
        disk.cancel_restore();
        waiter.join();
        disk.release(match_a->entry_id);
        dest_a.release();
        alloc.release();
        return fail("copy-lease close did not retire the generation event");
    }
    if (!disk.claim(match_b->entry_id)) {
        disk.test_release_copy_lease_barrier();
        disk.cancel_restore();
        waiter.join();
        disk.release(match_a->entry_id);
        dest_a.release();
        alloc.release();
        return fail("copy-lease claim B failed");
    }
    auto dest_b = pool.reserve(2);
    dest_b.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target_b;
    target_b.text           = &dest_b;
    target_b.text_pool      = &pool;
    target_b.text_dst_pages = 1;
    target_b.stream         = ctx.copy_stream;
    disk.restore_device(match_b->entry_id, target_b);
    const auto live_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    cudaEvent_t live         = nullptr;
    std::size_t retired      = disk.test_retired_copy_events();
    while (std::chrono::steady_clock::now() < live_deadline) {
        disk.pump_restore(ctx.copy_stream);
        live    = disk.test_copies_done();
        retired = disk.test_retired_copy_events();
        if (live != nullptr || retired >= 2) { break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const bool rotated = (live != nullptr && retired >= 1) || retired >= 2;
    disk.test_release_copy_lease_barrier();
    waiter.join();
    if (wait_error) {
        disk.cancel_restore();
        disk.release(match_a->entry_id);
        disk.release(match_b->entry_id);
        dest_a.release();
        dest_b.release();
        alloc.release();
        std::rethrow_exception(wait_error);
    }
    if (!rotated) {
        disk.cancel_restore();
        disk.release(match_a->entry_id);
        disk.release(match_b->entry_id);
        dest_a.release();
        dest_b.release();
        alloc.release();
        return fail("next restore reused the leased completion event");
    }
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "copy-lease B restore hung"); rc != 0) {
            disk.release(match_a->entry_id);
            disk.release(match_b->entry_id);
            dest_a.release();
            dest_b.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match_a->entry_id);
        disk.release(match_b->entry_id);
        dest_a.release();
        dest_b.release();
        alloc.release();
        std::cerr << "copy-lease B restore threw: " << e.what() << '\n';
        return 1;
    }
    disk.cancel_restore();
    disk.release(match_a->entry_id);
    disk.release(match_b->entry_id);
    dest_a.release();
    dest_b.release();
    alloc.release();
    return 0;
}

int test_wait_copies_does_not_follow_replacement_generation(ninfer::DeviceContext& ctx,
                                                            ninfer::PagedKVPool& pool) {
    TmpDir dir("wait-epoch");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() {
            disk.test_release_restore_job_barrier();
            disk.test_release_wait_epoch_barrier();
        }
    } barrier{disk};

    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, {2, 3, 4, 5});
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("wait-epoch spill A failed");
    }
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, {6, 7, 8, 9});
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("wait-epoch spill B failed");
    }
    const auto prompt_a = text_prompt({2, 3, 4, 5});
    const auto prompt_b = text_prompt({6, 7, 8, 9});
    const auto match_a  = disk.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    const auto match_b = disk.plan_match(
        q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
    if (!match_a || !match_b || match_a->entry_id == match_b->entry_id) {
        alloc.release();
        return fail("wait-epoch did not persist two entries");
    }
    if (!disk.claim(match_a->entry_id)) {
        alloc.release();
        return fail("wait-epoch claim A failed");
    }
    auto dest_a = pool.reserve(2);
    dest_a.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target_a;
    target_a.text           = &dest_a;
    target_a.text_pool      = &pool;
    target_a.text_dst_pages = 1;
    target_a.stream         = ctx.copy_stream;
    disk.test_arm_restore_job_barrier();
    disk.test_arm_wait_epoch_barrier();
    disk.restore_device(match_a->entry_id, target_a);
    std::exception_ptr wait_error;
    std::thread waiter([&] {
        try {
            disk.wait_copies();
        } catch (...) { wait_error = std::current_exception(); }
    });
    const auto latch_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (!disk.test_wait_epoch_latched() && std::chrono::steady_clock::now() < latch_deadline) {
        disk.pump_restore(ctx.copy_stream);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!disk.test_wait_epoch_latched()) {
        disk.test_release_restore_job_barrier();
        disk.test_release_wait_epoch_barrier();
        disk.cancel_restore();
        waiter.join();
        disk.release(match_a->entry_id);
        dest_a.release();
        alloc.release();
        return fail("wait-epoch waiter did not latch restore A");
    }
    disk.test_release_restore_job_barrier();
    const auto ready_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (!disk.copies_ready() && !disk.restore_failed() &&
           std::chrono::steady_clock::now() < ready_deadline) {
        disk.pump_restore(ctx.copy_stream);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!disk.copies_ready()) {
        disk.test_release_wait_epoch_barrier();
        disk.cancel_restore();
        waiter.join();
        disk.release(match_a->entry_id);
        dest_a.release();
        alloc.release();
        return fail("wait-epoch restore A did not complete while waiter was latched");
    }
    if (!disk.claim(match_b->entry_id)) {
        disk.test_release_wait_epoch_barrier();
        disk.cancel_restore();
        waiter.join();
        disk.release(match_a->entry_id);
        dest_a.release();
        alloc.release();
        return fail("wait-epoch claim B failed");
    }
    auto dest_b = pool.reserve(2);
    dest_b.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target_b;
    target_b.text           = &dest_b;
    target_b.text_pool      = &pool;
    target_b.text_dst_pages = 1;
    target_b.stream         = ctx.copy_stream;
    disk.restore_device(match_b->entry_id, target_b);
    disk.cancel_restore();
    disk.test_release_wait_epoch_barrier();
    waiter.join();
    if (wait_error) {
        disk.release(match_a->entry_id);
        disk.release(match_b->entry_id);
        dest_a.release();
        dest_b.release();
        alloc.release();
        std::rethrow_exception(wait_error);
    }
    if (disk.test_last_wait_copy_event() == nullptr) {
        disk.release(match_a->entry_id);
        disk.release(match_b->entry_id);
        dest_a.release();
        dest_b.release();
        alloc.release();
        return fail("wait-epoch waiter leased no event after B was canceled");
    }
    disk.release(match_a->entry_id);
    disk.release(match_b->entry_id);
    dest_a.release();
    dest_b.release();
    alloc.release();
    return 0;
}

int test_disk_load_timing_survives_session_close(ninfer::DeviceContext& ctx,
                                                 ninfer::PagedKVPool& pool) {
    TmpDir dir("load-timing");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, {2, 3, 4, 5});
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("load-timing spill failed");
    }
    const auto prompt = text_prompt({2, 3, 4, 5});
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("load-timing match failed");
    }
    if (!disk.claim(match->entry_id)) {
        alloc.release();
        return fail("load-timing claim failed");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "load-timing restore hung"); rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "load-timing restore threw: " << e.what() << '\n';
        return 1;
    }
    const auto copies = disk.harvest_copy_seconds();
    if (copies.load <= 0.0 && disk.test_timing_harvests() == 0) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("disk load timing was lost at session close");
    }
    if (copies.h2d <= 0.0) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("disk H2D timing was not harvested after wait_copies");
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_restore_load_includes_pread(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("load-pread");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, {2, 3, 4, 5});
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("pread-load spill failed");
    }
    const auto prompt = text_prompt({2, 3, 4, 5});
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("pread-load match failed");
    }
    if (!disk.claim(match->entry_id)) {
        alloc.release();
        return fail("pread-load claim failed");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    disk.test_set_payload_io_stall_ms(80);
    const auto restore_started = std::chrono::steady_clock::now();
    disk.restore_device(match->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "pread-load restore hung"); rc != 0) {
            disk.test_set_payload_io_stall_ms(0);
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.test_set_payload_io_stall_ms(0);
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "pread-load restore threw: " << e.what() << '\n';
        return 1;
    }
    disk.test_set_payload_io_stall_ms(0);
    const double restore_wall =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - restore_started).count();
    const auto copies = disk.harvest_copy_seconds();
    if (copies.load < 0.06) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "disk load omitted pread wait, load=" << copies.load << "s\n";
        return 1;
    }
    if (copies.load > restore_wall + 0.05) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "disk load exceeded restore wall, load=" << copies.load
                  << "s wall=" << restore_wall << "s\n";
        return 1;
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_restore_load_is_ssd_to_host_wall(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("load-host-wall");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(6);
    alloc.materialize_pages(3, ctx.stream);
    fill_logical_pages(pool, alloc, 21);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens(192, 13);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("host-wall spill failed");
    }
    (void)disk.harvest_copy_seconds();
    const auto prompt = text_prompt(tokens);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match || disk.test_main_page_ids(match->entry_id).size() < 3) {
        alloc.release();
        return fail("host-wall spill did not store three main pages");
    }
    if (!disk.claim(match->entry_id)) {
        alloc.release();
        return fail("host-wall claim failed");
    }
    auto dest = pool.reserve(6);
    dest.materialize_pages(3, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 3;
    target.stream         = ctx.copy_stream;
    disk.test_set_payload_io_stall_ms(40);
    const auto restore_started = std::chrono::steady_clock::now();
    disk.restore_device(match->entry_id, target);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (!disk.copies_ready()) {
        if (disk.restore_failed() || std::chrono::steady_clock::now() > deadline) {
            disk.test_set_payload_io_stall_ms(0);
            disk.cancel_restore();
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return fail("host-wall restore did not become copy-ready");
        }
        disk.pump_restore(ctx.copy_stream);
    }
    const double restore_wall =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - restore_started).count();
    try {
        disk.wait_copies();
    } catch (const std::exception& e) {
        disk.test_set_payload_io_stall_ms(0);
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "host-wall wait_copies threw: " << e.what() << '\n';
        return 1;
    }
    disk.test_set_payload_io_stall_ms(0);
    const auto copies = disk.harvest_copy_seconds();
    if (copies.load < 0.10) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "host-wall load omitted overlapped page reads, load=" << copies.load << "s\n";
        return 1;
    }
    if (copies.load > restore_wall + 0.02) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "disk load is not an SSD-to-host wall, load=" << copies.load
                  << "s ready_wall=" << restore_wall << "s\n";
        return 1;
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_h2d_not_billed_until_wait_copies(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("h2d-wait");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, {2, 3, 4, 5});
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("h2d-wait spill failed");
    }
    (void)disk.harvest_copy_seconds();
    const auto prompt = text_prompt({2, 3, 4, 5});
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("h2d-wait match failed");
    }
    if (!disk.claim(match->entry_id)) {
        alloc.release();
        return fail("h2d-wait claim failed");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match->entry_id, target);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (!disk.copies_ready()) {
        if (disk.restore_failed() || std::chrono::steady_clock::now() > deadline) {
            disk.cancel_restore();
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return fail("h2d-wait restore did not become copy-ready");
        }
        disk.pump_restore(ctx.copy_stream);
    }
    const auto before = disk.harvest_copy_seconds();
    if (before.h2d != 0.0) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("disk H2D timing was harvested before wait_copies");
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_abandoned_prefetch_does_not_bill_load(ninfer::DeviceContext& ctx,
                                               ninfer::PagedKVPool& pool) {
    TmpDir dir("prefetch-bill");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, {2, 3, 4, 5});
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("prefetch-bill spill failed");
    }
    (void)disk.harvest_copy_seconds();
    const auto prompt = text_prompt({2, 3, 4, 5});
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("prefetch-bill match failed");
    }
    if (!disk.claim(match->entry_id)) {
        alloc.release();
        return fail("prefetch-bill claim failed");
    }
    disk.prefetch_window(match->entry_id, 1, 0);
    const auto live_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    double billed            = 0.0;
    while (std::chrono::steady_clock::now() < live_deadline) {
        billed += disk.harvest_copy_seconds().load;
        if (billed > 0.0) { break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (billed <= 0.0) {
        disk.release(match->entry_id);
        alloc.release();
        return fail("claimed prefetch did not bill SSD read");
    }
    disk.release(match->entry_id);
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    const auto extra = disk.harvest_copy_seconds();
    if (extra.load > 0.0) {
        alloc.release();
        return fail("released prefetch billed SSD read onto pending load");
    }
    alloc.release();
    return 0;
}

int test_cancelled_state_read_does_not_bill_load(ninfer::DeviceContext& ctx,
                                                 ninfer::PagedKVPool& pool) {
    TmpDir dir("state-bill");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    ninfer::DeviceBuffer hid_cur(64);
    hid_cur.fill(0xaa);
    ninfer::Tensor hidden_cur(hid_cur.p, ninfer::DType::U8, {64});
    source.tail_hidden = &hidden_cur;
    auto id            = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("state-bill capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   32ULL << 20, 4096);
    cfg.hidden_bytes = 64;
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() {
            disk.test_set_state_decode_stall_ms(0);
            disk.test_release_restore_state_barrier();
        }
    } barrier{disk};

    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("state-bill spill failed");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("state-bill match failed");
    }
    if (!disk.claim(match->entry_id)) {
        alloc.release();
        return fail("state-bill claim failed");
    }
    ninfer::DeviceBuffer hid_out(64);
    ninfer::Tensor hidden_out(hid_out.p, ninfer::DType::U8, {64});
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.tail_hidden    = &hidden_out;
    target.stream         = ctx.copy_stream;
    (void)disk.harvest_copy_seconds();
    disk.test_arm_restore_state_barrier();
    disk.restore_device(match->entry_id, target);
    const auto entered_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!disk.test_restore_state_entered() &&
           std::chrono::steady_clock::now() < entered_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!disk.test_restore_state_entered()) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("state-bill state load did not enter the I/O window");
    }
    (void)disk.harvest_copy_seconds();
    disk.cancel_restore();
    (void)disk.harvest_copy_seconds();
    disk.test_set_state_decode_stall_ms(80);
    disk.test_release_restore_state_barrier();
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    const auto extra = disk.harvest_copy_seconds();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    if (extra.load > 0.0) { return fail("cancelled state read billed SSD time onto pending load"); }
    return 0;
}

int test_wait_copies_injected_failure_is_not_pread(ninfer::PagedKVPool& pool) {
    TmpDir dir("wait-fail");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.test_arm_fail_wait_copies();
    bool injected_failure_thrown = false;
    try {
        disk.wait_copies();
    } catch (const std::logic_error&) {
        injected_failure_thrown = true;
    } catch (const std::exception& e) {
        std::cerr << "injected wait_copies threw " << e.what() << '\n';
        return 1;
    }
    if (!injected_failure_thrown) { return fail("injected wait_copies did not throw"); }
    if (disk.restore_failed()) { return fail("injected wait_copies set restore_failed_"); }
    return 0;
}

int test_wait_copies_after_close_leases_ticket(ninfer::DeviceContext& ctx,
                                               ninfer::PagedKVPool& pool) {
    TmpDir dir("wait-ticket");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, {2, 3, 4, 5});
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("wait-ticket spill failed");
    }
    const auto prompt = text_prompt({2, 3, 4, 5});
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("wait-ticket match failed");
    }
    if (!disk.claim(match->entry_id)) {
        alloc.release();
        return fail("wait-ticket claim failed");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match->entry_id, target);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (!disk.copies_ready() && !disk.restore_failed() &&
           std::chrono::steady_clock::now() < deadline) {
        disk.pump_restore(ctx.copy_stream);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!disk.copies_ready()) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("wait-ticket restore did not close before wait_copies");
    }
    try {
        disk.wait_copies();
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "wait-ticket wait_copies threw: " << e.what() << '\n';
        return 1;
    }
    if (disk.test_last_wait_copy_event() == nullptr) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("wait_copies after session close leased no completion event");
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_released_prefetch_does_not_poison_restore(ninfer::DeviceContext& ctx,
                                                   ninfer::PagedKVPool& pool) {
    TmpDir dir("prefetch-release");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_restore_job_barrier(); }
    } barrier{disk};

    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, {2, 3, 4, 5});
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("prefetch-release spill A failed");
    }
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, {6, 7, 8, 9});
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("prefetch-release spill B failed");
    }
    const auto prompt_a = text_prompt({2, 3, 4, 5});
    const auto prompt_b = text_prompt({6, 7, 8, 9});
    const auto match_a  = disk.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    const auto match_b = disk.plan_match(
        q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
    if (!match_a || !match_b || match_a->entry_id == match_b->entry_id) {
        alloc.release();
        return fail("prefetch-release did not persist two entries");
    }
    if (!disk.claim(match_b->entry_id)) {
        alloc.release();
        return fail("prefetch-release claim B failed");
    }
    disk.test_arm_restore_job_barrier();
    disk.prefetch_window(match_b->entry_id, 1, 0);
    const auto deq_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!disk.test_restore_job_dequeued() && std::chrono::steady_clock::now() < deq_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!disk.test_restore_job_dequeued()) {
        disk.test_release_restore_job_barrier();
        disk.release(match_b->entry_id);
        alloc.release();
        return fail("prefetch-release job did not dequeue");
    }
    if (disk.test_disk_io_pins(match_b->entry_id) == 0) {
        disk.test_release_restore_job_barrier();
        disk.release(match_b->entry_id);
        alloc.release();
        return fail("prefetch-release did not hold an I/O pin");
    }
    disk.release(match_b->entry_id);
    disk.test_release_restore_job_barrier();
    const auto pin_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (disk.test_disk_io_pins(match_b->entry_id) != 0 &&
           std::chrono::steady_clock::now() < pin_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (disk.test_disk_io_pins(match_b->entry_id) != 0) {
        alloc.release();
        return fail("prefetch-release left a stuck I/O pin");
    }
    if (disk.restore_failed()) {
        alloc.release();
        return fail("abandoned prefetch published restore_failed_");
    }
    if (!disk.claim(match_a->entry_id)) {
        alloc.release();
        return fail("prefetch-release claim A failed");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match_a->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "prefetch-release A restore hung");
            rc != 0) {
            disk.release(match_a->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match_a->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "prefetch-release A restore threw: " << e.what() << '\n';
        return 1;
    }
    disk.cancel_restore();
    disk.release(match_a->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_stale_prefetch_does_not_survive_inplace_extend(ninfer::DeviceContext& ctx,
                                                        ninfer::PagedKVPool& pool) {
    TmpDir dir("prefetch-extend");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 11);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> parent_tokens(63, 4);
    const auto ram_p = capture_tokens(ram, pool, alloc, ctx, parent_tokens);
    disk.note_ram_resident(ram_p, 0);
    if (!disk.emergency_spill_ram(ram_p)) {
        alloc.release();
        return fail("prefetch-extend parent spill failed");
    }
    const auto match_p = disk.plan_match(q36::detail::prefix_query(
        text_prompt(parent_tokens), q36::detail::prefix_hash_chain(text_prompt(parent_tokens))));
    if (!match_p || match_p->reuse_base != 63) {
        alloc.release();
        return fail("prefetch-extend parent did not match at frontier 63");
    }
    const std::uint64_t entry_id = match_p->entry_id;
    if (disk.test_committed_generation(entry_id) != 1) {
        alloc.release();
        return fail("prefetch-extend parent committed generation was not 1");
    }
    if (!disk.claim(entry_id)) {
        alloc.release();
        return fail("prefetch-extend parent claim failed");
    }
    disk.prefetch_window(entry_id, 1, 0);
    const auto fill_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (!disk.test_window_filled_for(entry_id) &&
           std::chrono::steady_clock::now() < fill_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!disk.test_window_filled_for(entry_id)) {
        disk.release(entry_id);
        alloc.release();
        return fail("prefetch-extend did not fill a window slot");
    }
    disk.release(entry_id);
    fill_logical_pages(pool, alloc, 99);
    ctx.synchronize_all();
    std::vector<ninfer::TokenId> child_tokens = parent_tokens;
    child_tokens.push_back(0);
    const auto ram_c = capture_tokens(ram, pool, alloc, ctx, child_tokens);
    ram.set_disk_entry_id(ram_c, entry_id);
    disk.note_ram_resident(ram_c, entry_id);
    if (!disk.emergency_spill_ram(ram_c)) {
        alloc.release();
        return fail("prefetch-extend in-place spill failed");
    }
    const auto match_c = disk.plan_match(q36::detail::prefix_query(
        text_prompt(child_tokens), q36::detail::prefix_hash_chain(text_prompt(child_tokens))));
    if (!match_c || match_c->entry_id != entry_id) {
        alloc.release();
        return fail("prefetch-extend did not refresh the same disk entry");
    }
    if (disk.test_committed_generation(entry_id) != 2) {
        alloc.release();
        return fail("prefetch-extend did not advance committed generation");
    }
    if (disk.test_window_filled_for(entry_id)) {
        alloc.release();
        return fail("prefetch-extend left a filled slot from the prior generation");
    }
    if (!disk.claim(entry_id)) {
        alloc.release();
        return fail("prefetch-extend reclaim failed");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    disk.restore_device(entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "prefetch-extend restore hung");
            rc != 0) {
            disk.release(entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(entry_id);
        dest.release();
        alloc.release();
        std::cerr << "prefetch-extend restore threw: " << e.what() << '\n';
        return 1;
    }
    ctx.synchronize_all();
    const std::size_t page_bytes = ninfer::paged_kv_logical_page_bytes(pool);
    std::vector<unsigned char> src(page_bytes);
    std::vector<unsigned char> dst(page_bytes);
    ninfer::pack_paged_kv_logical_page_to_host(alloc, pool, 0, src.data(), ctx.stream);
    ninfer::pack_paged_kv_logical_page_to_host(dest, pool, 0, dst.data(), ctx.stream);
    ctx.synchronize_all();
    if (src != dst) {
        disk.cancel_restore();
        disk.release(entry_id);
        dest.release();
        alloc.release();
        return fail("prefetch-extend restore published stale pre-extend KV");
    }
    disk.cancel_restore();
    disk.release(entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_abandoned_prefetch_failure_does_not_poison_other_restore(ninfer::DeviceContext& ctx,
                                                                  ninfer::PagedKVPool& pool) {
    TmpDir dir("prefetch-fail-other");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_page_read_barrier(); }
    } barrier{disk};

    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, {2, 3, 4, 5});
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("prefetch-fail-other spill A failed");
    }
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, {6, 7, 8, 9});
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("prefetch-fail-other spill B failed");
    }
    const auto prompt_a = text_prompt({2, 3, 4, 5});
    const auto prompt_b = text_prompt({6, 7, 8, 9});
    const auto match_a  = disk.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    const auto match_b = disk.plan_match(
        q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
    if (!match_a || !match_b || match_a->entry_id == match_b->entry_id) {
        alloc.release();
        return fail("prefetch-fail-other did not persist two entries");
    }
    if (!disk.claim(match_b->entry_id)) {
        alloc.release();
        return fail("prefetch-fail-other claim B failed");
    }
    disk.test_arm_page_read_barrier();
    disk.prefetch_window(match_b->entry_id, 1, 0);
    const auto entered_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!disk.test_page_read_entered() && std::chrono::steady_clock::now() < entered_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!disk.test_page_read_entered()) {
        disk.test_release_page_read_barrier();
        disk.release(match_b->entry_id);
        alloc.release();
        return fail("prefetch-fail-other did not enter page read");
    }
    disk.release(match_b->entry_id);
    disk.test_arm_fail_page_read();
    disk.test_release_page_read_barrier();
    const auto pin_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (disk.test_disk_io_pins(match_b->entry_id) != 0 &&
           std::chrono::steady_clock::now() < pin_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (disk.test_disk_io_pins(match_b->entry_id) != 0) {
        alloc.release();
        return fail("prefetch-fail-other left a stuck I/O pin");
    }
    if (disk.restore_failed()) {
        alloc.release();
        return fail("abandoned prefetch failure published restore_failed_");
    }
    if (!disk.claim(match_a->entry_id)) {
        alloc.release();
        return fail("prefetch-fail-other claim A failed");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match_a->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "prefetch-fail-other A restore hung");
            rc != 0) {
            disk.release(match_a->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match_a->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "prefetch-fail-other A restore threw: " << e.what() << '\n';
        return 1;
    }
    disk.cancel_restore();
    disk.release(match_a->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_restore_ticket_survives_host_wait_until_stream_wait(ninfer::DeviceContext& ctx,
                                                             ninfer::PagedKVPool& pool) {
    TmpDir dir("ticket-stream");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, {2, 3, 4, 5});
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("ticket-stream spill failed");
    }
    const auto prompt = text_prompt({2, 3, 4, 5});
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("ticket-stream match failed");
    }
    if (!disk.claim(match->entry_id)) {
        alloc.release();
        return fail("ticket-stream claim failed");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text                = &dest;
    target.text_pool           = &pool;
    target.text_dst_pages      = 1;
    target.stream              = ctx.copy_stream;
    const std::uint64_t ticket = disk.restore_device(match->entry_id, target);
    if (ticket == 0) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("ticket-stream restore returned no epoch");
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (!disk.copies_ready() && !disk.restore_failed() &&
           std::chrono::steady_clock::now() < deadline) {
        disk.pump_restore(ctx.copy_stream);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!disk.copies_ready()) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("ticket-stream restore did not close before wait_copies");
    }
    try {
        disk.wait_copies(ticket);
        disk.wait_copies_on_stream(ctx.stream, ticket);
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "ticket-stream wait threw: " << e.what() << '\n';
        return 1;
    }
    if (disk.test_last_wait_copy_event() == nullptr) {
        disk.release_restore_ticket(ticket);
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("wait_copies_on_stream after wait_copies leased no generation event");
    }
    if (disk.test_retired_copy_events() == 0 && disk.test_copies_done() == nullptr) {
        disk.release_restore_ticket(ticket);
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("generation event was destroyed before the restore ticket was released");
    }
    disk.release_restore_ticket(ticket);
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_restore_state_setup_failure_does_not_spin(ninfer::DeviceContext& ctx,
                                                   ninfer::PagedKVPool& pool) {
    TmpDir dir("state-setup-fail");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, {2, 3, 4, 5});
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("state-setup-fail spill failed");
    }
    const auto prompt = text_prompt({2, 3, 4, 5});
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("state-setup-fail match failed");
    }
    if (!disk.claim(match->entry_id)) {
        alloc.release();
        return fail("state-setup-fail claim failed");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text             = &dest;
    target.text_pool        = &pool;
    target.text_dst_pages   = 1;
    target.stream           = ctx.copy_stream;
    const auto drops_before = disk.snapshot().drops;
    disk.test_arm_fail_restore_state_setup();
    disk.restore_device(match->entry_id, target);
    bool threw = false;
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "state-setup-fail restore hung");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception&) { threw = true; }
    if (!threw || !disk.restore_failed()) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("state-setup-fail did not publish a restore failure");
    }
    if (disk.snapshot().drops <= drops_before) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("state-setup-fail did not account a drop");
    }
    disk.cancel_restore();

    const auto post_spawn_drops = disk.snapshot().drops;
    disk.test_arm_fail_after_checkpoint_prepare_start();
    disk.restore_device(match->entry_id, target);
    threw = false;
    try {
        if (const int rc = wait_restore_bounded(
                disk, ctx, "post-checkpoint-prepare failure deadlocked restore ownership");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception&) { threw = true; }
    if (!threw || !disk.restore_failed() || disk.snapshot().drops <= post_spawn_drops) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("post-checkpoint-prepare failure was not published without deadlock");
    }
    disk.cancel_restore();

    disk.restore_device(match->entry_id, target);
    try {
        if (const int rc =
                wait_restore_bounded(disk, ctx, "restore after checkpoint-prepare failure hung");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "restore after checkpoint-prepare failure threw: " << e.what() << '\n';
        return 1;
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_cancel_before_h2d_releases_ticket_event(ninfer::DeviceContext& ctx,
                                                 ninfer::PagedKVPool& pool) {
    TmpDir dir("cancel-no-h2d");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_restore_job_barrier(); }
    } barrier{disk};

    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, {2, 3, 4, 5});
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("cancel-no-h2d spill failed");
    }
    const auto prompt = text_prompt({2, 3, 4, 5});
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("cancel-no-h2d match failed");
    }
    if (!disk.claim(match->entry_id)) {
        alloc.release();
        return fail("cancel-no-h2d claim failed");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    disk.test_arm_restore_job_barrier();
    const std::uint64_t ticket = disk.restore_device(match->entry_id, target);
    if (ticket == 0) {
        disk.test_release_restore_job_barrier();
        cancel_restore_releasing_dequeued_job(disk);
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("cancel-no-h2d restore returned no epoch");
    }
    const auto deq_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!disk.test_restore_job_dequeued() && std::chrono::steady_clock::now() < deq_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    cancel_restore_releasing_dequeued_job(disk);
    disk.test_release_restore_job_barrier();
    disk.release_restore_ticket(ticket);
    if (disk.test_copies_done() != nullptr || disk.test_retired_copy_events() != 0) {
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("cancel before H2D leaked a completion event after ticket release");
    }
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_stale_state_io_aborts_between_objects(ninfer::DeviceContext& ctx,
                                               ninfer::PagedKVPool& pool) {
    TmpDir dir("stale-decode");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   32ULL << 20, 4096);
    cfg.hidden_bytes = 64;
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() {
            disk.test_set_state_decode_stall_ms(0);
            disk.test_release_restore_state_barrier();
        }
    } barrier{disk};

    ninfer::DeviceBuffer hid_a(64);
    hid_a.fill(0x11);
    ninfer::Tensor hidden_a(hid_a.p, ninfer::DType::U8, {64});
    auto prompt_a   = text_prompt({2, 3, 4, 5, 6, 7, 8, 1});
    auto retained_a = prompt_a;
    retained_a.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity_a;
    auto source_a        = make_source(retained_a, identity_a, alloc, pool, ctx.copy_stream, 8);
    source_a.tail_hidden = &hidden_a;
    std::vector<unsigned char> hid_host(64, 0x11);
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier     = 3;
    rollback.hash         = q36::detail::prefix_hash_at(retained_a.token_ids, identity_a, 3);
    rollback.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.hidden       = hid_host.data();
    rollback.hidden_bytes = 64;
    ninfer::runtime::kv_tiers::RamLadderHead l1 = rollback;
    l1.frontier                                 = 6;
    l1.hash = q36::detail::prefix_hash_at(retained_a.token_ids, identity_a, 6);
    l1.kind = ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder;
    ninfer::runtime::kv_tiers::RamLadderHead l2 = rollback;
    l2.frontier                                 = 5;
    l2.hash               = q36::detail::prefix_hash_at(retained_a.token_ids, identity_a, 5);
    l2.kind               = ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder;
    source_a.ladder_heads = {rollback, l1, l2};
    auto ram_a            = capture_or_evict(ram, source_a);
    if (!ram_a) {
        alloc.release();
        return fail("stale-decode capture A failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    disk.note_ram_resident(*ram_a, 0);
    if (!disk.emergency_spill_ram(*ram_a)) {
        alloc.release();
        return fail("stale-decode spill A failed");
    }

    ninfer::DeviceBuffer hid_b(64);
    hid_b.fill(0x22);
    ninfer::Tensor hidden_b(hid_b.p, ninfer::DType::U8, {64});
    auto prompt_b   = text_prompt({9, 8, 7, 6});
    auto retained_b = prompt_b;
    retained_b.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity_b;
    auto source_b        = make_source(retained_b, identity_b, alloc, pool, ctx.copy_stream, 4);
    source_b.tail_hidden = &hidden_b;
    auto ram_b           = capture_or_evict(ram, source_b);
    if (!ram_b) {
        alloc.release();
        return fail("stale-decode capture B failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    disk.note_ram_resident(*ram_b, 0);
    if (!disk.emergency_spill_ram(*ram_b)) {
        alloc.release();
        return fail("stale-decode spill B failed");
    }

    const auto match_a = disk.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    const auto match_b = disk.plan_match(
        q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
    if (!match_a || !match_b || match_a->entry_id == match_b->entry_id) {
        alloc.release();
        return fail("stale-decode did not persist two entries");
    }
    if (!disk.claim(match_a->entry_id)) {
        alloc.release();
        return fail("stale-decode claim A failed");
    }
    ninfer::DeviceBuffer hid_out(64);
    ninfer::Tensor hidden_out(hid_out.p, ninfer::DType::U8, {64});
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.tail_hidden    = &hidden_out;
    target.stream         = ctx.copy_stream;
    disk.test_set_state_decode_stall_ms(120);
    disk.test_arm_restore_state_barrier();
    disk.restore_device(match_a->entry_id, target);
    const auto entered_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!disk.test_restore_state_entered() &&
           std::chrono::steady_clock::now() < entered_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!disk.test_restore_state_entered()) {
        disk.cancel_restore();
        disk.release(match_a->entry_id);
        dest.release();
        alloc.release();
        return fail("stale-decode state load did not enter the I/O window");
    }
    disk.cancel_restore();
    disk.release(match_a->entry_id);
    if (!disk.claim(match_b->entry_id)) {
        dest.release();
        alloc.release();
        return fail("stale-decode claim B failed");
    }
    disk.restore_device(match_b->entry_id, target);
    disk.test_release_restore_state_barrier();
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "stale-decode B restore hung");
            rc != 0) {
            disk.release(match_b->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "stale-decode B restore threw: " << e.what() << '\n';
        return 1;
    }
    const int decodes = disk.test_state_decode_count();
    disk.test_set_state_decode_stall_ms(0);
    if (decodes > 3) {
        disk.cancel_restore();
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "stale-decode kept the I/O thread on canceled objects: " << decodes << '\n';
        return 1;
    }
    disk.cancel_restore();
    disk.release(match_b->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_page_read_throw_does_not_stick_inflight(ninfer::DeviceContext& ctx,
                                                 ninfer::PagedKVPool& pool) {
    TmpDir dir("page-throw");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, {2, 3, 4, 5});
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("page-throw spill A failed");
    }
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, {6, 7, 8, 9});
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("page-throw spill B failed");
    }
    const auto prompt_a = text_prompt({2, 3, 4, 5});
    const auto prompt_b = text_prompt({6, 7, 8, 9});
    const auto match_a  = disk.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    const auto match_b = disk.plan_match(
        q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
    if (!match_a || !match_b || match_a->entry_id == match_b->entry_id) {
        alloc.release();
        return fail("page-throw did not persist two entries");
    }
    if (!disk.claim(match_a->entry_id)) {
        alloc.release();
        return fail("page-throw claim A failed");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    disk.test_arm_fail_page_read();
    disk.restore_device(match_a->entry_id, target);
    bool threw       = false;
    bool recoverable = false;
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "page-throw A restore hung"); rc != 0) {
            disk.release(match_a->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const ninfer::runtime::CacheRestoreFailure&) {
        threw = recoverable = true;
    } catch (const std::exception&) { threw = true; }
    if (!threw || !recoverable) {
        disk.cancel_restore();
        disk.release(match_a->entry_id);
        dest.release();
        alloc.release();
        return fail(threw ? "worker I/O failure escaped as a non-recoverable error"
                          : "injected page-read throw did not fail restore");
    }
    disk.cancel_restore();
    disk.release(match_a->entry_id);
    if (!disk.claim(match_b->entry_id)) {
        dest.release();
        alloc.release();
        return fail("page-throw claim B failed");
    }
    disk.restore_device(match_b->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "page-throw B restore hung"); rc != 0) {
            disk.release(match_b->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "page-throw B restore threw: " << e.what() << '\n';
        return 1;
    }
    disk.cancel_restore();
    disk.release(match_b->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_capture_returns_id(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::KVRamCache ram(8ULL << 20);
    const auto first = capture_tokens(ram, pool, alloc, ctx, {1, 1, 1, 1});
    if (oldest_unpinned(ram) != std::optional<std::uint64_t>(first)) {
        alloc.release();
        return fail("capture did not return a peekable id");
    }
    alloc.release();
    return 0;
}

int test_wait_copies_idle_does_not_hang(ninfer::PagedKVPool& pool) {
    TmpDir dir("idle-wait");
    ninfer::runtime::kv_tiers::KVRamCache ram(8ULL << 20);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           16ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    if (!disk.copies_ready()) { return fail("idle disk copies_ready was false"); }
    std::atomic<bool> done{false};
    std::thread waiter([&] {
        disk.wait_copies();
        done.store(true);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!done.load() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!done.load()) {
        waiter.detach();
        return fail("idle wait_copies hung");
    }
    waiter.join();
    return 0;
}

int test_restore_three_pages_and_prefetch(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("restore3");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(6);
    alloc.materialize_pages(3, ctx.stream);
    fill_logical_pages(pool, alloc, 21);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens(192, 13);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("three-page spill failed");
    }
    const auto prompt = text_prompt(tokens);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match || disk.test_main_page_ids(match->entry_id).size() < 3) {
        alloc.release();
        return fail("three-page spill did not store three main pages");
    }
    disk.claim(match->entry_id);
    auto dest = pool.reserve(6);
    dest.materialize_pages(3, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 3;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "restore of three pages hung");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "three-page restore threw: " << e.what() << '\n';
        return 1;
    }
    {
        const std::size_t page_bytes = ninfer::paged_kv_logical_page_bytes(pool);
        for (std::uint32_t i = 0; i < 3; ++i) {
            std::vector<unsigned char> src(page_bytes);
            std::vector<unsigned char> dst(page_bytes);
            ninfer::pack_paged_kv_logical_page_to_host(alloc, pool, i, src.data(), ctx.stream);
            ninfer::pack_paged_kv_logical_page_to_host(dest, pool, i, dst.data(), ctx.stream);
            ctx.synchronize_all();
            if (src != dst) {
                disk.cancel_restore();
                disk.release(match->entry_id);
                dest.release();
                alloc.release();
                return fail("three-page restore did not round-trip KV payload");
            }
        }
    }
    disk.cancel_restore();
    disk.prefetch_window(match->entry_id, 1, 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    target.text_dst_pages = 1;
    dest.release();
    dest = pool.reserve(6);
    dest.materialize_pages(1, ctx.stream);
    target.text = &dest;
    disk.restore_device(match->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(
                disk, ctx, "prefetch-covered restore hung without RestoreRead");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "prefetch restore threw: " << e.what() << '\n';
        return 1;
    }
    disk.cancel_restore();
    dest.release();
    dest = pool.reserve(6);
    dest.materialize_pages(1, ctx.stream);
    target.text           = &dest;
    target.text_dst_pages = 1;
    disk.restore_device(match->entry_id, target);
    disk.cancel_restore();
    disk.restore_device(match->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "restore after cancel_restore hung");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "cancel-then-restore threw: " << e.what() << '\n';
        return 1;
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_restore_completion_waits_for_final_scatter(ninfer::DeviceContext& ctx,
                                                    ninfer::PagedKVPool& pool) {
    TmpDir dir("scatter-join");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto source = pool.reserve(2);
    source.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, source, 73);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto ram_id = capture_tokens(ram, pool, source, ctx, {7, 3, 7, 3});
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        source.release();
        return fail("scatter-join spill failed");
    }
    const auto prompt = text_prompt({7, 3, 7, 3});
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match || !disk.claim(match->entry_id)) {
        source.release();
        return fail("scatter-join claim failed");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    disk.test_arm_scatter_record_barrier(0);
    disk.restore_device(match->entry_id, target);
    std::atomic<bool> waiter_done{false};
    std::exception_ptr wait_error;
    std::thread waiter([&] {
        try {
            disk.wait_copies();
        } catch (...) { wait_error = std::current_exception(); }
        waiter_done.store(true, std::memory_order_release);
    });
    if (!wait_pred([&] { return disk.test_scatter_record_entered(); }, std::chrono::seconds(2))) {
        disk.test_release_scatter_record_barrier();
        waiter.join();
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        source.release();
        return fail("final scatter never reached its completion-record barrier");
    }
    cudaEvent_t copies_done = nullptr;
    if (!wait_pred(
            [&] {
                copies_done = disk.test_copies_done();
                return copies_done != nullptr;
            },
            std::chrono::seconds(2))) {
        disk.test_release_scatter_record_barrier();
        waiter.join();
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        source.release();
        return fail("final scatter did not form the aggregate completion event");
    }
    if (cudaEventQuery(copies_done) != cudaErrorNotReady) {
        disk.test_release_scatter_record_barrier();
        waiter.join();
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        source.release();
        return fail("aggregate completion event ignored the gated scatter stream");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if (waiter_done.load(std::memory_order_acquire) || disk.copies_ready()) {
        disk.test_release_scatter_record_barrier();
        waiter.join();
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        source.release();
        return fail("restore completed before the final scatter event was recorded");
    }
    disk.test_release_scatter_record_barrier();
    waiter.join();
    if (wait_error) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        source.release();
        std::rethrow_exception(wait_error);
    }
    const std::size_t page_bytes = ninfer::paged_kv_logical_page_bytes(pool);
    ninfer::PinnedHostBuffer expected(page_bytes);
    ninfer::PinnedHostBuffer actual(page_bytes);
    ninfer::pack_paged_kv_logical_page_to_host(source, pool, 0, expected.data(), ctx.stream);
    ninfer::pack_paged_kv_logical_page_to_host(dest, pool, 0, actual.data(), ctx.stream);
    ctx.synchronize_all();
    const bool equal = std::memcmp(expected.data(), actual.data(), page_bytes) == 0;
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    source.release();
    return equal ? 0 : fail("final-scatter completion published a corrupt KV page");
}

int test_extend_preserves_disk_claim(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("claim-extend");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> aligned(64, 4);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, aligned);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("claim-extend parent spill failed");
    }
    const auto match_a = disk.plan_match(q36::detail::prefix_query(
        text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
    if (!match_a) {
        alloc.release();
        return fail("claim-extend parent match failed");
    }
    disk.claim(match_a->entry_id);
    std::vector<ninfer::TokenId> extended = aligned;
    extended.resize(128, 5);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, extended);
    ram.set_disk_entry_id(ram_b, match_a->entry_id);
    disk.note_ram_resident(ram_b, match_a->entry_id);
    if (!disk.emergency_spill_ram(ram_b)) {
        disk.release(match_a->entry_id);
        alloc.release();
        return fail("claim-extend child spill failed");
    }
    try {
        disk.release(match_a->entry_id);
    } catch (const std::logic_error&) {
        alloc.release();
        return fail("extend wiped a live disk claim");
    }
    alloc.release();
    return 0;
}

int test_claimed_generation_not_extended(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("claim-gen");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    fill_logical_pages(pool, alloc, 11);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> aligned(64, 4);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, aligned);
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("claimed-gen spill of B failed");
    }
    const auto match_b = disk.plan_match(q36::detail::prefix_query(
        text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
    if (!match_b || match_b->reuse_base != 64) {
        alloc.release();
        return fail("claimed-gen did not match B");
    }
    const auto pages_b    = disk.test_main_page_ids(match_b->entry_id);
    const auto frontier_b = disk.test_load_meta(match_b->entry_id).execution_frontier;
    disk.claim(match_b->entry_id);
    disk.prefetch_window(match_b->entry_id, 1, 0);
    fill_logical_pages(pool, alloc, 99);
    ctx.synchronize_all();
    std::vector<ninfer::TokenId> extended = aligned;
    extended.push_back(0);
    extended.resize(128, 5);
    const auto ram_c = capture_tokens(ram, pool, alloc, ctx, extended);
    ram.set_disk_entry_id(ram_c, match_b->entry_id);
    disk.note_ram_resident(ram_c, match_b->entry_id);
    if (!disk.emergency_spill_ram(ram_c)) {
        disk.release(match_b->entry_id);
        alloc.release();
        return fail("claimed-gen emergency spill of C failed");
    }
    if (disk.test_load_meta(match_b->entry_id).execution_frontier != frontier_b) {
        disk.release(match_b->entry_id);
        alloc.release();
        return fail("claimed disk generation was extended under restore");
    }
    const auto pages_after = disk.test_main_page_ids(match_b->entry_id);
    if (pages_after != pages_b) {
        disk.release(match_b->entry_id);
        alloc.release();
        return fail("claimed disk page list changed under restore");
    }
    const auto match_c = disk.plan_match(q36::detail::prefix_query(
        text_prompt(extended), q36::detail::prefix_hash_chain(text_prompt(extended))));
    if (!match_c || match_c->entry_id == match_b->entry_id) {
        disk.release(match_b->entry_id);
        alloc.release();
        return fail("spill of claimed parent did not branch a child");
    }
    auto dest = pool.reserve(4);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match_b->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "claimed-gen restore of B hung");
            rc != 0) {
            disk.release(match_b->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (...) {
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        return fail("claimed-gen restore of B threw");
    }
    if (disk.test_load_meta(match_b->entry_id).execution_frontier != frontier_b) {
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        return fail("restore saw a mutated claimed generation");
    }
    disk.release(match_b->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_claimed_parent_branch_clones_partial_page(ninfer::DeviceContext& ctx,
                                                   ninfer::PagedKVPool& pool) {
    TmpDir dir("claim-e63");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 11);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> parent_tokens(63, 4);
    const auto ram_p = capture_tokens(ram, pool, alloc, ctx, parent_tokens);
    disk.note_ram_resident(ram_p, 0);
    if (!disk.emergency_spill_ram(ram_p)) {
        alloc.release();
        return fail("claimed-E63 parent spill failed");
    }
    const auto match_p = disk.plan_match(q36::detail::prefix_query(
        text_prompt(parent_tokens), q36::detail::prefix_hash_chain(text_prompt(parent_tokens))));
    if (!match_p || match_p->reuse_base != 63) {
        alloc.release();
        return fail("claimed-E63 parent did not match at frontier 63");
    }
    if (disk.test_load_meta(match_p->entry_id).execution_frontier != 63) {
        alloc.release();
        return fail("claimed-E63 parent execution frontier was not 63");
    }
    const auto pages_p = disk.test_main_page_ids(match_p->entry_id);
    if (pages_p.size() != 1) {
        alloc.release();
        return fail("claimed-E63 parent did not store one main page");
    }
    if (!disk.claim(match_p->entry_id)) {
        alloc.release();
        return fail("claimed-E63 parent claim failed");
    }
    fill_logical_pages(pool, alloc, 99);
    ctx.synchronize_all();
    std::vector<ninfer::TokenId> child_tokens = parent_tokens;
    child_tokens.push_back(0);
    const auto ram_c = capture_tokens(ram, pool, alloc, ctx, child_tokens);
    ram.set_disk_entry_id(ram_c, match_p->entry_id);
    disk.note_ram_resident(ram_c, match_p->entry_id);
    if (!disk.emergency_spill_ram(ram_c)) {
        disk.release(match_p->entry_id);
        alloc.release();
        return fail("claimed-E63 child spill failed");
    }
    const auto match_c = disk.plan_match(q36::detail::prefix_query(
        text_prompt(child_tokens), q36::detail::prefix_hash_chain(text_prompt(child_tokens))));
    if (!match_c || match_c->entry_id == match_p->entry_id) {
        disk.release(match_p->entry_id);
        alloc.release();
        return fail("claimed-E63 spill did not branch a child");
    }
    const auto pages_c = disk.test_main_page_ids(match_c->entry_id);
    if (pages_c.size() != 1 || pages_c[0] == pages_p[0]) {
        disk.release(match_p->entry_id);
        alloc.release();
        return fail("claimed-E63 branch reused the parent's stale last-page KV");
    }
    if (disk.test_main_page_ids(match_p->entry_id) != pages_p) {
        disk.release(match_p->entry_id);
        alloc.release();
        return fail("claimed-E63 branch mutated the parent page list");
    }
    if (!disk.claim(match_c->entry_id)) {
        disk.release(match_p->entry_id);
        alloc.release();
        return fail("claimed-E63 child claim failed");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match_c->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "claimed-E63 child restore hung");
            rc != 0) {
            disk.release(match_c->entry_id);
            disk.release(match_p->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match_c->entry_id);
        disk.release(match_p->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "claimed-E63 child restore threw: " << e.what() << '\n';
        return 1;
    }
    ctx.synchronize_all();
    const std::size_t page_bytes = ninfer::paged_kv_logical_page_bytes(pool);
    std::vector<unsigned char> src(page_bytes);
    std::vector<unsigned char> dst(page_bytes);
    ninfer::pack_paged_kv_logical_page_to_host(alloc, pool, 0, src.data(), ctx.stream);
    ninfer::pack_paged_kv_logical_page_to_host(dest, pool, 0, dst.data(), ctx.stream);
    ctx.synchronize_all();
    if (src != dst) {
        disk.cancel_restore();
        disk.release(match_c->entry_id);
        disk.release(match_p->entry_id);
        dest.release();
        alloc.release();
        return fail("claimed-E63 restore published parent KV at the executed child token");
    }
    disk.cancel_restore();
    disk.release(match_c->entry_id);
    disk.release(match_p->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

// A disk-hit claim of an entry whose idle Extend is in flight returns at once, while the
// Extend's page write, its commit's object sync, or its commit after the meta.bin rename is
// still held: the scheduler never waits for spill I/O. The claim makes the Extend abandon
// (before the rename, or by rolling it back); the claimed generation stays in memory and on disk.
int test_claim_returns_during_in_flight_idle_extend(ninfer::DeviceContext& ctx,
                                                    ninfer::PagedKVPool& pool) {
    using Window = ninfer::runtime::kv_tiers::DiskUnlockedIo;
    for (const Window window :
         {Window::PayloadWrite, Window::CommitSync, Window::CommitMetaRenamed}) {
        const bool commit = window != Window::PayloadWrite;
        TmpDir dir(window == Window::PayloadWrite ? "claim-idle-write"
                   : window == Window::CommitSync ? "claim-idle-sync"
                                                  : "claim-idle-renamed");
        ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
        auto alloc = pool.reserve(4);
        alloc.materialize_pages(3, ctx.stream);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               64ULL << 20, 4096);
        std::vector<ninfer::TokenId> aligned(64, 4);
        std::uint64_t entry_b    = 0;
        std::uint32_t frontier_b = 0;
        {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            const auto ram_b = capture_tokens(ram, pool, alloc, ctx, aligned);
            disk.note_ram_resident(ram_b, 0);
            if (!disk.emergency_spill_ram(ram_b)) {
                alloc.release();
                return fail("claim-idle spill of B failed");
            }
            const auto match_b = disk.plan_match(q36::detail::prefix_query(
                text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
            if (!match_b) {
                alloc.release();
                return fail("claim-idle match of B failed");
            }
            entry_b                               = match_b->entry_id;
            frontier_b                            = disk.test_load_meta(entry_b).execution_frontier;
            std::vector<ninfer::TokenId> extended = aligned;
            extended.push_back(0);
            extended.resize(128, 5);
            const auto ram_d = capture_tokens(ram, pool, alloc, ctx, extended);
            ram.set_disk_entry_id(ram_d, entry_b);
            disk.note_ram_resident(ram_d, entry_b);
            bool claimed = false;
            {
                UnlockedIoHold hold(disk, window);
                disk.request_idle_spill();
                if (!hold.entered()) {
                    hold.release();
                    alloc.release();
                    return fail("claim-idle never entered the held Extend I/O");
                }
                std::atomic<bool> returned{false};
                std::thread claimer([&] {
                    claimed = disk.claim(entry_b);
                    returned.store(true);
                });
                const bool returned_while_held =
                    wait_pred([&] { return returned.load(); }, std::chrono::seconds(10));
                hold.release();
                claimer.join();
                if (!returned_while_held) {
                    if (claimed) { disk.release(entry_b); }
                    alloc.release();
                    return fail(commit ? "claim waited for the idle Extend's commit fsync"
                                       : "claim waited for the idle Extend's payload write");
                }
            }
            if (!claimed) {
                alloc.release();
                return fail("claim-idle claim of B failed");
            }
            // The abandoned Extend drains (and rolls a renamed meta.bin back) while B is claimed.
            disk.wait_idle_and_fsync();
            disk.prefetch_window(entry_b, 1, 0);
            if (disk.test_load_meta(entry_b).execution_frontier != frontier_b) {
                disk.release(entry_b);
                alloc.release();
                return fail("in-flight idle extend mutated a claimed generation");
            }
            disk.release(entry_b);
        }
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        const auto match = reopened.plan_match(q36::detail::prefix_query(
            text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
        if (!match || match->entry_id != entry_b || match->reuse_base != frontier_b) {
            alloc.release();
            return fail("reopen after a claim-abandoned extend lost the claimed generation");
        }
        alloc.release();
    }
    return 0;
}

// abandon_spills drops a write-behind spill wherever it stands: requested, writing pages, syncing
// its objects, or after its commit renamed meta.bin. Nothing of it is published, in memory or
// after a reopen, while an entry saved before stays, and no later request starts a spill.
int test_abandoned_spills_publish_nothing(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    using Window = ninfer::runtime::kv_tiers::DiskUnlockedIo;
    const std::vector<ninfer::TokenId> saved(64, 4);
    const std::vector<ninfer::TokenId> unsaved(128, 5);
    // A query borrows its prompt and hash chain, so both live until the lookup returns.
    const auto serves = [](ninfer::runtime::kv_tiers::KVDiskCache& disk,
                           const std::vector<ninfer::TokenId>& tokens) {
        const auto prompt = text_prompt(tokens);
        const auto chain  = q36::detail::prefix_hash_chain(prompt);
        return disk.plan_match(q36::detail::prefix_query(prompt, chain)).has_value();
    };
    for (const std::optional<Window> window :
         {std::optional<Window>{}, std::optional{Window::PayloadWrite},
          std::optional{Window::CommitSync}, std::optional{Window::CommitMetaRenamed}}) {
        TmpDir dir(!window                          ? "abandon-queued"
                   : window == Window::PayloadWrite ? "abandon-write"
                   : window == Window::CommitSync   ? "abandon-sync"
                                                    : "abandon-renamed");
        ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
        auto alloc = pool.reserve(4);
        alloc.materialize_pages(3, ctx.stream);
        const auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                     64ULL << 20, 4096);
        const char* error = nullptr;
        {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            const auto first = capture_tokens(ram, pool, alloc, ctx, saved);
            disk.note_ram_resident(first, 0);
            const bool persisted = disk.emergency_spill_ram(first);
            const auto second    = capture_tokens(ram, pool, alloc, ctx, unsaved);
            disk.note_ram_resident(second, 0);
            if (!persisted) {
                error = "abandoned-spill fixture could not save its first entry";
            } else if (window) {
                UnlockedIoHold hold(disk, *window);
                disk.request_idle_spill();
                if (!hold.entered()) { error = "the write-behind spill never reached its window"; }
                std::atomic<bool> returned{false};
                std::jthread abandon([&] {
                    disk.abandon_spills();
                    returned.store(true);
                });
                // The held I/O still reads the RAM entry, so the call has to wait for it.
                if (error == nullptr &&
                    wait_pred([&] { return returned.load(); }, std::chrono::milliseconds(100))) {
                    error = "abandon_spills returned during the spill's I/O";
                }
                hold.release();
            } else {
                disk.abandon_spills();
            }
            disk.request_idle_spill();
            disk.wait_idle_and_fsync();
            if (error == nullptr && disk.ram_is_durable(second)) {
                error = "an abandoned spill was published";
            }
            if (error == nullptr && (!disk.ram_is_durable(first) || !serves(disk, saved))) {
                error = "abandon_spills dropped an entry saved before";
            }
        }
        if (error == nullptr) {
            ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
            if (serves(reopened, unsaved)) {
                error = "a reopened cache serves an abandoned spill";
            } else if (!serves(reopened, saved)) {
                error = "a reopened cache lost the entry saved before";
            }
        }
        alloc.release();
        if (error != nullptr) { return fail(error); }
    }
    return 0;
}

int test_cancel_after_meta_rename_keeps_parent(ninfer::DeviceContext& ctx,
                                               ninfer::PagedKVPool& pool) {
    TmpDir dir("rename-cancel");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> aligned(64, 4);
    const auto frontier_b = static_cast<std::uint32_t>(aligned.size());
    std::uint64_t entry_b = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_b = capture_tokens(ram, pool, alloc, ctx, aligned);
        disk.note_ram_resident(ram_b, 0);
        if (!disk.emergency_spill_ram(ram_b)) {
            alloc.release();
            return fail("rename-cancel spill of B failed");
        }
        const auto match_b = disk.plan_match(q36::detail::prefix_query(
            text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
        if (!match_b) {
            alloc.release();
            return fail("rename-cancel match of B failed");
        }
        entry_b                               = match_b->entry_id;
        std::vector<ninfer::TokenId> extended = aligned;
        extended.push_back(0);
        extended.resize(128, 5);
        const auto ram_d = capture_tokens(ram, pool, alloc, ctx, extended);
        ram.set_disk_entry_id(ram_d, entry_b);
        disk.note_ram_resident(ram_d, entry_b);
        disk.test_arm_stall_after_meta_rename();
        disk.request_idle_spill();
        const auto renamed_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
        while (!disk.test_meta_renamed() && std::chrono::steady_clock::now() < renamed_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!disk.test_meta_renamed()) {
            disk.cancel_idle_spill();
            alloc.release();
            return fail("rename-cancel never reached meta rename");
        }
        disk.cancel_idle_spill();
        if (!disk.test_entry_in_index(entry_b) ||
            disk.test_load_meta(entry_b).execution_frontier != frontier_b) {
            alloc.release();
            return fail("cancel after meta rename dropped the parent generation");
        }
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    const auto match = reopened.plan_match(q36::detail::prefix_query(
        text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
    if (!match || match->entry_id != entry_b || match->reuse_base != frontier_b) {
        alloc.release();
        return fail("reopen after rename-cancel did not hit the original generation");
    }
    alloc.release();
    return 0;
}

int test_claim_missing_after_fifo_evict(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("claim-miss");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           std::size_t{192} * 1024, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens_a(192, 1);
    std::vector<ninfer::TokenId> tokens_b(192, 2);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("claim-miss spill A failed");
    }
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, tokens_b);
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("claim-miss spill B failed");
    }
    const auto match_b = disk.plan_match(q36::detail::prefix_query(
        text_prompt(tokens_b), q36::detail::prefix_hash_chain(text_prompt(tokens_b))));
    if (!match_b) {
        alloc.release();
        return fail("claim-miss match B failed");
    }
    const auto id_b = match_b->entry_id;
    for (int i = 0; i < 24 && disk.test_entry_in_index(id_b); ++i) {
        std::vector<ninfer::TokenId> extra(192, static_cast<ninfer::TokenId>(10 + i));
        const auto ram_x = capture_tokens(ram, pool, alloc, ctx, extra);
        disk.note_ram_resident(ram_x, 0);
        (void)disk.emergency_spill_ram(ram_x);
    }
    if (disk.test_entry_in_index(id_b)) {
        (void)disk.claim(id_b);
        disk.release(id_b);
        alloc.release();
        return fail("claim-miss did not FIFO-evict B");
    }
    if (disk.claim(id_b)) {
        disk.release(id_b);
        alloc.release();
        return fail("claim of FIFO-evicted entry succeeded");
    }
    alloc.release();
    return 0;
}

int test_stale_plan_claim_rejects_extended_generation(ninfer::DeviceContext& ctx,
                                                      ninfer::PagedKVPool& pool) {
    TmpDir dir("stale-plan");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    ninfer::DeviceBuffer hid_a(256);
    std::vector<unsigned char> seed_a(256, 0xaa);
    hid_a.copy_from_host(seed_a.data(), seed_a.size());
    ninfer::Tensor hidden_a(hid_a.p, ninfer::DType::U8, {256});
    ninfer::DeviceBuffer hid_b(256);
    std::vector<unsigned char> seed_b(256, 0xbb);
    hid_b.copy_from_host(seed_b.data(), seed_b.size());
    ninfer::Tensor hidden_b(hid_b.p, ninfer::DType::U8, {256});
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   64ULL << 20, 4096);
    cfg.hidden_bytes = 256;
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> aligned(64, 4);
    auto prompt_a   = text_prompt(aligned);
    auto retained_a = prompt_a;
    retained_a.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity_a;
    auto source_a        = make_source(retained_a, identity_a, alloc, pool, ctx.copy_stream, 64);
    source_a.tail_hidden = &hidden_a;
    auto ram_a           = capture_or_evict(ram, source_a);
    if (!ram_a) {
        alloc.release();
        return fail("stale-plan capture of F=64 failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    disk.note_ram_resident(*ram_a, 0);
    if (!disk.emergency_spill_ram(*ram_a)) {
        alloc.release();
        return fail("stale-plan spill of F=64 failed");
    }
    const auto planned = disk.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    if (!planned || planned->execution_frontier != 64) {
        alloc.release();
        return fail("stale-plan match of F=64 failed");
    }
    const auto planned_id                 = planned->entry_id;
    const auto planned_hash               = planned->hash_f;
    const auto planned_f                  = planned->execution_frontier;
    std::vector<ninfer::TokenId> extended = aligned;
    extended.push_back(0);
    extended.resize(128, 5);
    auto prompt_b   = text_prompt(extended);
    auto retained_b = prompt_b;
    retained_b.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity_b;
    auto source_b        = make_source(retained_b, identity_b, alloc, pool, ctx.copy_stream, 128);
    source_b.tail_hidden = &hidden_b;
    auto ram_b           = capture_or_evict(ram, source_b);
    if (!ram_b) {
        alloc.release();
        return fail("stale-plan capture of F=128 failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    ram.set_disk_entry_id(*ram_b, planned_id);
    disk.note_ram_resident(*ram_b, planned_id);
    if (!disk.emergency_spill_ram(*ram_b)) {
        alloc.release();
        return fail("stale-plan extend spill failed");
    }
    if (disk.test_load_meta(planned_id).execution_frontier != 128) {
        alloc.release();
        return fail("stale-plan idle extend did not publish F=128");
    }
    if (disk.claim(planned_id, planned_hash, planned_f)) {
        disk.release(planned_id);
        alloc.release();
        return fail("stale-plan claim accepted the extended generation");
    }
    const auto live = disk.test_load_meta(planned_id);
    if (live.execution_frontier != 128) {
        alloc.release();
        return fail("stale-plan live meta is not F=128");
    }
    auto wrong_hash = live.hash_f;
    wrong_hash.lo ^= 1ULL;
    if (disk.claim(planned_id, wrong_hash, live.execution_frontier)) {
        disk.release(planned_id);
        alloc.release();
        return fail("stale-plan claim accepted a mismatched live hash");
    }
    if (disk.claim(planned_id, live.hash_f, planned_f)) {
        disk.release(planned_id);
        alloc.release();
        return fail("stale-plan claim accepted the live hash at the stale frontier");
    }
    if (!disk.claim(planned_id, live.hash_f, live.execution_frontier)) {
        alloc.release();
        return fail("stale-plan claim of the live generation failed");
    }
    ninfer::DeviceBuffer hid_out(256);
    hid_out.fill(0);
    ninfer::Tensor hidden_out(hid_out.p, ninfer::DType::U8, {256});
    auto dest = pool.reserve(4);
    dest.materialize_pages(3, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 2;
    target.tail_hidden    = &hidden_out;
    target.stream         = ctx.copy_stream;
    disk.restore_device(planned_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "stale-plan restore hung"); rc != 0) {
            disk.release(planned_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.release(planned_id);
        dest.release();
        alloc.release();
        std::cerr << "stale-plan restore threw: " << e.what() << '\n';
        return 1;
    }
    ctx.synchronize_all();
    std::vector<unsigned char> got(256);
    CUDA_CHECK(cudaMemcpy(got.data(), hid_out.p, got.size(), cudaMemcpyDeviceToHost));
    disk.release(planned_id);
    dest.release();
    if (std::any_of(got.begin(), got.end(), [](unsigned char c) { return c != 0xbb; })) {
        alloc.release();
        return fail("live-generation restore did not return F=128 hidden");
    }
    alloc.release();
    return 0;
}

int test_post_rename_failure_keeps_a_valid_generation(ninfer::DeviceContext& ctx,
                                                      ninfer::PagedKVPool& pool) {
    TmpDir dir("post-rename");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> aligned(64, 4);
    std::vector<ninfer::TokenId> extended = aligned;
    extended.push_back(0);
    extended.resize(128, 5);
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_b = capture_tokens(ram, pool, alloc, ctx, aligned);
        disk.note_ram_resident(ram_b, 0);
        if (!disk.emergency_spill_ram(ram_b)) {
            alloc.release();
            return fail("post-rename spill of B failed");
        }
        const auto match_b = disk.plan_match(q36::detail::prefix_query(
            text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
        if (!match_b) {
            alloc.release();
            return fail("post-rename match of B failed");
        }
        const auto ram_d = capture_tokens(ram, pool, alloc, ctx, extended);
        ram.set_disk_entry_id(ram_d, match_b->entry_id);
        disk.note_ram_resident(ram_d, match_b->entry_id);
        const auto pages_b = disk.test_main_page_ids(match_b->entry_id);
        disk.test_arm_fail_after_meta_rename();
        disk.request_idle_spill();
        const auto renamed_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
        while (!disk.test_meta_renamed() && std::chrono::steady_clock::now() < renamed_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!disk.test_meta_renamed()) {
            disk.cancel_idle_spill();
            alloc.release();
            return fail("post-rename never reached meta rename");
        }
        disk.wait_idle_and_fsync();
        if (!disk.test_objects_fsynced_before_meta()) {
            alloc.release();
            return fail("post-rename commit fsynced meta without durable object names");
        }
        if (disk.ram_is_durable(ram_d)) {
            alloc.release();
            return fail("post-rename fsync failure marked RAM durable");
        }
        const auto live128 = disk.plan_match(q36::detail::prefix_query(
            text_prompt(extended), q36::detail::prefix_hash_chain(text_prompt(extended))));
        if (!live128 || live128->reuse_base != 128) {
            alloc.release();
            return fail("post-rename fsync failure did not publish the new generation");
        }
        for (std::uint64_t id : pages_b) {
            if (id != 0 && !packed_object_location(
                               dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, id)) {
                alloc.release();
                return fail("post-rename failure deleted the previous generation's objects");
            }
        }
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    const auto hit128 = reopened.plan_match(q36::detail::prefix_query(
        text_prompt(extended), q36::detail::prefix_hash_chain(text_prompt(extended))));
    if (!hit128 || hit128->reuse_base != 128) {
        alloc.release();
        return fail("post-rename failure did not keep the new generation hittable");
    }
    const auto meta = reopened.test_load_meta(hit128->entry_id);
    for (std::uint64_t id : meta.main_page_ids) {
        if (id != 0 && !packed_object_location(
                           dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, id)) {
            alloc.release();
            return fail("post-rename new meta references a missing page object");
        }
    }
    if (const int rc = claim_and_restore_match(reopened, ctx, pool, *hit128, 2,
                                               "post-rename claim of the kept generation failed",
                                               "post-rename restore hung");
        rc != 0) {
        alloc.release();
        return rc;
    }
    alloc.release();
    return 0;
}

int test_rollback_meta_failure_keeps_a_valid_generation(ninfer::DeviceContext& ctx,
                                                        ninfer::PagedKVPool& pool) {
    TmpDir dir("rollback-fail");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> aligned(64, 4);
    std::vector<ninfer::TokenId> extended = aligned;
    extended.push_back(0);
    extended.resize(128, 5);
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_b = capture_tokens(ram, pool, alloc, ctx, aligned);
        disk.note_ram_resident(ram_b, 0);
        if (!disk.emergency_spill_ram(ram_b)) {
            alloc.release();
            return fail("rollback-fail spill of B failed");
        }
        const auto match_b = disk.plan_match(q36::detail::prefix_query(
            text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
        if (!match_b) {
            alloc.release();
            return fail("rollback-fail match of B failed");
        }
        const auto ram_d = capture_tokens(ram, pool, alloc, ctx, extended);
        ram.set_disk_entry_id(ram_d, match_b->entry_id);
        disk.note_ram_resident(ram_d, match_b->entry_id);
        disk.test_arm_stall_after_meta_rename();
        disk.test_arm_fail_rollback_meta();
        disk.request_idle_spill();
        const auto renamed_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
        while (!disk.test_meta_renamed() && std::chrono::steady_clock::now() < renamed_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!disk.test_meta_renamed()) {
            disk.cancel_idle_spill();
            alloc.release();
            return fail("rollback-fail never reached meta rename");
        }
        disk.cancel_idle_spill();
        disk.wait_idle_and_fsync();
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    const auto hit128 = reopened.plan_match(q36::detail::prefix_query(
        text_prompt(extended), q36::detail::prefix_hash_chain(text_prompt(extended))));
    if (!hit128 || hit128->reuse_base != 128) {
        alloc.release();
        return fail("rollback meta failure did not keep a consistent generation hittable");
    }
    const auto meta = reopened.test_load_meta(hit128->entry_id);
    for (std::uint64_t id : meta.main_page_ids) {
        if (id != 0 && !packed_object_location(
                           dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, id)) {
            alloc.release();
            return fail("rollback-fail new meta references a missing page object");
        }
    }
    if (const int rc = claim_and_restore_match(reopened, ctx, pool, *hit128, 2,
                                               "rollback-fail claim of the kept generation failed",
                                               "rollback-fail restore hung");
        rc != 0) {
        alloc.release();
        return rc;
    }
    alloc.release();
    return 0;
}

int test_stale_manifest_discovers_branch(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("stale-man");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> aligned(64, 7);
    std::vector<ninfer::TokenId> child = aligned;
    child.push_back(99);
    child.resize(70, 11);
    const auto man = dir.path / "MANIFEST";
    const auto bak = dir.path / "MANIFEST.bak";
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_a = capture_tokens(ram, pool, alloc, ctx, aligned);
        disk.note_ram_resident(ram_a, 0);
        if (!disk.emergency_spill_ram(ram_a)) {
            alloc.release();
            return fail("stale-manifest parent spill failed");
        }
        disk.wait_idle_and_fsync();
        fs::copy_file(man, bak);
        const auto match_a = disk.plan_match(q36::detail::prefix_query(
            text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
        if (!match_a) {
            alloc.release();
            return fail("stale-manifest parent match failed");
        }
        const auto ram_c = capture_tokens(ram, pool, alloc, ctx, child);
        ram.set_disk_entry_id(ram_c, match_a->entry_id);
        disk.note_ram_resident(ram_c, match_a->entry_id);
        if (!disk.emergency_spill_ram(ram_c)) {
            alloc.release();
            return fail("stale-manifest branch spill failed");
        }
        disk.wait_idle_and_fsync();
    }
    fs::copy_file(bak, man, fs::copy_options::overwrite_existing);
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    const auto hit = reopened.plan_match(q36::detail::prefix_query(
        text_prompt(child), q36::detail::prefix_hash_chain(text_prompt(child))));
    if (!hit || hit->reuse_base < 64) {
        alloc.release();
        return fail("stale MANIFEST hid the durable branch generation");
    }
    const auto parent = reopened.plan_match(q36::detail::prefix_query(
        text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
    if (!parent) {
        alloc.release();
        return fail("stale MANIFEST hid the durable parent generation");
    }
    if (const int rc = claim_and_restore_match(reopened, ctx, pool, *hit, 2,
                                               "stale-manifest claim of the branch failed",
                                               "stale-manifest branch restore hung");
        rc != 0) {
        alloc.release();
        return rc;
    }
    alloc.release();
    return 0;
}

int test_gc_skipped_shared_pages(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("skip-share");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> aligned(64, 7);
    std::vector<ninfer::TokenId> child = aligned;
    child.push_back(99);
    child.resize(70, 11);
    std::uint64_t shared_page = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_a = capture_tokens(ram, pool, alloc, ctx, aligned);
        disk.note_ram_resident(ram_a, 0);
        if (!disk.emergency_spill_ram(ram_a)) {
            alloc.release();
            return fail("skip-share parent spill failed");
        }
        const auto match_a = disk.plan_match(q36::detail::prefix_query(
            text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
        if (!match_a) {
            alloc.release();
            return fail("skip-share parent match failed");
        }
        const auto ram_c = capture_tokens(ram, pool, alloc, ctx, child);
        ram.set_disk_entry_id(ram_c, match_a->entry_id);
        disk.note_ram_resident(ram_c, match_a->entry_id);
        if (!disk.emergency_spill_ram(ram_c)) {
            alloc.release();
            return fail("skip-share branch spill failed");
        }
        const auto match_c = disk.plan_match(q36::detail::prefix_query(
            text_prompt(child), q36::detail::prefix_hash_chain(text_prompt(child))));
        if (!match_c) {
            alloc.release();
            return fail("skip-share branch match failed");
        }
        const auto pages_a = disk.test_main_page_ids(match_a->entry_id);
        const auto pages_c = disk.test_main_page_ids(match_c->entry_id);
        if (pages_a.empty() || pages_c.empty() || pages_a[0] != pages_c[0]) {
            alloc.release();
            return fail("skip-share parent and branch do not share a page");
        }
        shared_page = pages_a[0];
    }
    cfg.max_context = 16;
    {
        ninfer::runtime::kv_tiers::KVDiskCache skipped(cfg);
        if (skipped.test_skipped_count() < 2) {
            alloc.release();
            return fail("skip-share did not skip parent and branch");
        }
        if (!skipped.test_gc_skipped_one()) {
            alloc.release();
            return fail("skip-share failed to GC one skipped tree");
        }
        if (skipped.test_skipped_count() != 1) {
            alloc.release();
            return fail("skip-share GC did not leave one skipped tree");
        }
        if (shared_page == 0 ||
            !packed_object_location(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main,
                                    shared_page)) {
            alloc.release();
            return fail("skip-share GC deleted a page still owned by the surviving tree");
        }
        skipped.wait_idle_and_fsync();
        if (!packed_object_location(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main,
                                    shared_page)) {
            alloc.release();
            return fail("retirement dropped a shared object retained only by a skipped tree");
        }
    }
    cfg.max_context = 4096;
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    const auto hit = reopened.plan_match(q36::detail::prefix_query(
        text_prompt(child), q36::detail::prefix_hash_chain(text_prompt(child))));
    if (!hit) {
        alloc.release();
        return fail("GC of one skipped tree corrupted the shared-page survivor");
    }
    if (const int rc = claim_and_restore_match(reopened, ctx, pool, *hit, 2,
                                               "skip-share claim of the survivor failed",
                                               "skip-share survivor restore hung");
        rc != 0) {
        alloc.release();
        return rc;
    }
    alloc.release();
    return 0;
}

int test_truncated_page_payload_is_skipped(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("trunc-page");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens{2, 3, 4, 5};
    std::uint64_t page_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("trunc-page spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match) {
            alloc.release();
            return fail("trunc-page match failed");
        }
        const auto pages = disk.test_main_page_ids(match->entry_id);
        if (pages.empty()) {
            alloc.release();
            return fail("trunc-page stored no main page");
        }
        page_id = pages.front();
    }
    const auto page =
        packed_object_location(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, page_id);
    if (!page) {
        alloc.release();
        return fail("trunc-page could not locate packed page");
    }
    fs::resize_file(page->path, page->offset + ninfer::runtime::kv_tiers::kDiskPageHeaderBytes);
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (reopened.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
        alloc.release();
        return fail("header-only truncated page remained hittable");
    }
    if (reopened.snapshot().drops == 0) {
        alloc.release();
        return fail("header-only truncated page did not increment drops");
    }
    alloc.release();
    return 0;
}

int test_truncated_state_payload_is_skipped(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("trunc-state");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    ninfer::DeviceBuffer hid(4096);
    std::vector<unsigned char> seed(4096, 0xcd);
    hid.copy_from_host(seed.data(), seed.size());
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {4096});
    auto prompt   = text_prompt({2, 3, 4, 5});
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source        = make_source(retained, identity, alloc, pool, ctx.copy_stream, 4);
    source.tail_hidden = &hidden;
    auto id            = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("trunc-state capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   32ULL << 20, 4096);
    cfg.hidden_bytes = 4096;
    std::uint64_t hidden_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        disk.note_ram_resident(*id, 0);
        if (!disk.emergency_spill_ram(*id)) {
            alloc.release();
            return fail("trunc-state spill failed");
        }
        const auto match = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match) {
            alloc.release();
            return fail("trunc-state match failed");
        }
        hidden_id = disk.test_load_meta(match->entry_id).current_hidden_id;
        if (hidden_id == 0) {
            alloc.release();
            return fail("trunc-state stored no hidden object");
        }
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    const auto match = reopened.plan_match(
        q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match || !reopened.claim(match->entry_id)) {
        alloc.release();
        return fail("direct-state truncation setup was not hittable");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::DeviceBuffer hid_out(4096);
    ninfer::Tensor hidden_out(hid_out.p, ninfer::DType::U8, {4096});
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.tail_hidden    = &hidden_out;
    target.stream         = ctx.copy_stream;
    reopened.test_arm_direct_state_read_barrier();
    reopened.restore_device(match->entry_id, target);
    if (!wait_pred([&] { return reopened.test_direct_state_read_entered(); },
                   std::chrono::seconds(2))) {
        reopened.test_release_direct_state_read_barrier();
        reopened.cancel_restore();
        reopened.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("aligned state restore did not enter O_DIRECT route");
    }

    struct DirectStateBarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;
        bool active = true;

        ~DirectStateBarrierGuard() {
            if (active) { disk.test_release_direct_state_read_barrier(); }
        }
    } barrier_guard{reopened};

    const auto hidden_loc = packed_object_location(
        dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, hidden_id);
    if (!hidden_loc) {
        reopened.test_release_direct_state_read_barrier();
        reopened.cancel_restore();
        reopened.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("trunc-state could not locate packed state");
    }
    fs::resize_file(hidden_loc->path,
                    hidden_loc->offset + ninfer::runtime::kv_tiers::kDiskStatePayloadOffset);
    reopened.test_release_direct_state_read_barrier();
    barrier_guard.active = false;
    bool threw           = false;
    try {
        reopened.wait_copies();
    } catch (const std::runtime_error&) { threw = true; }
    reopened.cancel_restore();
    reopened.release(match->entry_id);
    dest.release();
    if (!threw || reopened.snapshot().drops == 0) {
        alloc.release();
        return fail("truncated aligned direct-state payload did not fail restore");
    }
    alloc.release();
    return 0;
}

int test_live_state_gap_crc_is_checked(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("state-gap-crc");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    ninfer::DeviceBuffer hid(4096);
    std::vector<unsigned char> seed(4096, 0x5a);
    hid.copy_from_host(seed.data(), seed.size());
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {4096});
    const auto prompt = text_prompt({12, 13, 14, 15});
    auto retained     = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source        = make_source(retained, identity, alloc, pool, ctx.copy_stream, 4);
    source.tail_hidden = &hidden;
    auto ram_id        = capture_or_evict(ram, source);
    if (!ram_id) {
        alloc.release();
        return fail("state-gap-crc capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   32ULL << 20, 4096);
    cfg.hidden_bytes = 4096;
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    disk.note_ram_resident(*ram_id, 0);
    if (!disk.emergency_spill_ram(*ram_id)) {
        alloc.release();
        return fail("state-gap-crc spill failed");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("state-gap-crc match failed");
    }
    const auto hidden_id  = disk.test_load_meta(match->entry_id).current_hidden_id;
    const auto hidden_loc = packed_object_location(
        dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, hidden_id);
    if (!hidden_loc) {
        alloc.release();
        return fail("state-gap-crc could not locate hidden state");
    }
    const unsigned char corrupt = 0xa7;
    if (!packed_write_at(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, hidden_id,
                         ninfer::runtime::kv_tiers::kDiskCodecHeaderBytes, &corrupt, 1)) {
        alloc.release();
        return fail("state-gap-crc could not corrupt reserved gap");
    }
    if (!disk.claim(match->entry_id)) {
        alloc.release();
        return fail("state-gap-crc claim failed");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::DeviceBuffer hid_out(4096);
    ninfer::Tensor hidden_out(hid_out.p, ninfer::DType::U8, {4096});
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.tail_hidden    = &hidden_out;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match->entry_id, target);
    bool threw = false;
    try {
        (void)wait_restore_bounded(disk, ctx, "state-gap-crc restore hung");
    } catch (const std::runtime_error&) { threw = true; }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    if (!threw || disk.snapshot().drops == 0) {
        return fail("live state restore accepted corruption in reserved gap");
    }
    return 0;
}

int test_empty_codec_state_is_skipped(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("empty-codec");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    ninfer::DeviceBuffer hid(256);
    std::vector<unsigned char> seed(256, 0xef);
    hid.copy_from_host(seed.data(), seed.size());
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {256});
    auto prompt   = text_prompt({2, 3, 4, 5});
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source        = make_source(retained, identity, alloc, pool, ctx.copy_stream, 4);
    source.tail_hidden = &hidden;
    auto id            = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("empty-codec capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::uint64_t hidden_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        disk.note_ram_resident(*id, 0);
        if (!disk.emergency_spill_ram(*id)) {
            alloc.release();
            return fail("empty-codec spill failed");
        }
        const auto match = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match) {
            alloc.release();
            return fail("empty-codec match failed");
        }
        hidden_id = disk.test_load_meta(match->entry_id).current_hidden_id;
        if (hidden_id == 0) {
            alloc.release();
            return fail("empty-codec stored no hidden object");
        }
    }
    std::vector<std::uint8_t> hdr(ninfer::runtime::kv_tiers::kDiskCodecHeaderBytes, 0);
    hdr[0] = 0;
    hdr[1] = static_cast<std::uint8_t>(ninfer::runtime::kv_tiers::DiskStateKind::TailHidden);
    const std::uint64_t unc = 256;
    const std::uint64_t cmp = 0;
    std::memcpy(hdr.data() + 4, &unc, 8);
    std::memcpy(hdr.data() + 12, &cmp, 8);
    if (!packed_write_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, hidden_id,
                             hdr.data(), hdr.size())) {
        alloc.release();
        return fail("empty-codec could not patch packed state");
    }
    try {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        if (reopened.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
            alloc.release();
            return fail("empty-codec state remained hittable");
        }
        if (reopened.snapshot().drops == 0) {
            alloc.release();
            return fail("empty-codec state did not increment drops");
        }
    } catch (const std::exception& e) {
        alloc.release();
        std::cerr << "empty-codec reopen threw: " << e.what() << '\n';
        return 1;
    }
    alloc.release();
    return 0;
}

int test_wrapped_compressed_bytes_is_skipped(ninfer::DeviceContext& ctx,
                                             ninfer::PagedKVPool& pool) {
    TmpDir dir("wrap-cmp");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    ninfer::DeviceBuffer hid(256);
    std::vector<unsigned char> seed(256, 0xab);
    hid.copy_from_host(seed.data(), seed.size());
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {256});
    auto prompt   = text_prompt({2, 3, 4, 5});
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source        = make_source(retained, identity, alloc, pool, ctx.copy_stream, 4);
    source.tail_hidden = &hidden;
    auto id            = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("wrap-cmp capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::uint64_t hidden_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        disk.note_ram_resident(*id, 0);
        if (!disk.emergency_spill_ram(*id)) {
            alloc.release();
            return fail("wrap-cmp spill failed");
        }
        const auto match = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match) {
            alloc.release();
            return fail("wrap-cmp match failed");
        }
        hidden_id = disk.test_load_meta(match->entry_id).current_hidden_id;
        if (hidden_id == 0) {
            alloc.release();
            return fail("wrap-cmp stored no hidden object");
        }
    }
    std::vector<std::uint8_t> hdr(ninfer::runtime::kv_tiers::kDiskCodecHeaderBytes, 0);
    hdr[0] = 1;
    hdr[1] = static_cast<std::uint8_t>(ninfer::runtime::kv_tiers::DiskStateKind::TailHidden);
    const std::uint64_t unc = 256;
    const std::uint64_t cmp = std::numeric_limits<std::uint64_t>::max();
    std::memcpy(hdr.data() + 4, &unc, 8);
    std::memcpy(hdr.data() + 12, &cmp, 8);
    if (!packed_write_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, hidden_id,
                             hdr.data(), hdr.size())) {
        alloc.release();
        return fail("wrap-cmp could not patch packed state");
    }
    try {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        if (reopened.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
            alloc.release();
            return fail("wrapped compressed_bytes remained hittable");
        }
        if (reopened.snapshot().drops == 0) {
            alloc.release();
            return fail("wrapped compressed_bytes did not increment drops");
        }
    } catch (const std::exception& e) {
        alloc.release();
        std::cerr << "wrap-cmp reopen threw: " << e.what() << '\n';
        return 1;
    }
    alloc.release();
    return 0;
}

int test_short_page_id_vector_is_skipped(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("short-pages");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens{2, 3, 4, 5};
    std::uint64_t entry_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("short-pages spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match) {
            alloc.release();
            return fail("short-pages match failed");
        }
        entry_id = match->entry_id;
        if (disk.test_main_page_ids(entry_id).empty()) {
            alloc.release();
            return fail("short-pages stored no main pages");
        }
    }
    const auto meta_path = dir.path / "entries" / std::to_string(entry_id) / "meta.bin";
    std::ifstream in(meta_path, std::ios::binary);
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
    in.close();
    if (bytes.size() < 16) {
        alloc.release();
        return fail("short-pages meta.bin is truncated");
    }
    const std::size_t counts = bytes.size() - 16;
    std::uint32_t zero       = 0;
    std::memcpy(bytes.data() + counts, &zero, 4);
    std::memcpy(bytes.data() + counts + 4, &zero, 4);
    {
        std::ofstream out(meta_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    try {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        if (reopened.plan_match(q36::detail::prefix_query(
                text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
            alloc.release();
            return fail("short page-id vector remained hittable");
        }
        if (reopened.snapshot().drops == 0) {
            alloc.release();
            return fail("short page-id vector did not increment drops");
        }
    } catch (const std::exception& e) {
        alloc.release();
        std::cerr << "short-pages reopen threw: " << e.what() << '\n';
        return 1;
    }
    alloc.release();
    return 0;
}

int test_corrupt_unselected_checkpoint_is_omitted(ninfer::DeviceContext& ctx,
                                                  ninfer::PagedKVPool& pool) {
    TmpDir dir("omit-head");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    ninfer::DeviceBuffer hid(64);
    hid.fill(0x11);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {64});
    source.tail_hidden = &hidden;
    std::vector<unsigned char> hidden_host(64, 0x11);
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier     = 3;
    rollback.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 3);
    rollback.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.hidden       = hidden_host.data();
    rollback.hidden_bytes = 64;
    ninfer::runtime::kv_tiers::RamLadderHead l1 = rollback;
    l1.frontier                                 = 6;
    l1.hash = q36::detail::prefix_hash_at(retained.token_ids, identity, 6);
    l1.kind = ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder;
    ninfer::runtime::kv_tiers::RamLadderHead l2 = l1;
    l2.frontier                                 = 5;
    l2.hash             = q36::detail::prefix_hash_at(retained.token_ids, identity, 5);
    source.ladder_heads = {rollback, l1, l2};
    auto id             = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("omit-head capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("omit-head spill failed");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("omit-head match failed");
    }
    const auto meta      = disk.test_load_meta(match->entry_id);
    const auto hidden_id = meta.ladders[0].hidden_id;
    if (hidden_id == 0) {
        alloc.release();
        return fail("omit-head stored no ladder hidden");
    }
    {
        std::vector<std::uint8_t> hdr(ninfer::runtime::kv_tiers::kDiskCodecHeaderBytes, 0);
        hdr[0] = 0;
        hdr[1] = static_cast<std::uint8_t>(ninfer::runtime::kv_tiers::DiskStateKind::LadderHidden);
        const std::uint64_t unc = 64;
        const std::uint64_t cmp = 0;
        std::memcpy(hdr.data() + 4, &unc, 8);
        std::memcpy(hdr.data() + 12, &cmp, 8);
        if (!packed_write_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State,
                                 hidden_id, hdr.data(), hdr.size())) {
            alloc.release();
            return fail("omit-head could not patch packed checkpoint state");
        }
    }
    auto host = disk.load_host(match->entry_id);
    if (!host) {
        alloc.release();
        return fail("omit-head load_host missed the live entry");
    }
    if (decode_checkpoint_images(disk, *host, {.hidden = 64})) {
        alloc.release();
        return fail("corrupt checkpoint populate succeeded");
    }
    alloc.release();
    return 0;
}

int test_corrupt_checkpoint_fails_restore(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("ckpt-pread");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    ninfer::DeviceBuffer hid(64);
    hid.fill(0x11);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {64});
    source.tail_hidden = &hidden;
    std::vector<unsigned char> hidden_host(64, 0x11);
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier     = 3;
    rollback.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 3);
    rollback.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.hidden       = hidden_host.data();
    rollback.hidden_bytes = 64;
    ninfer::runtime::kv_tiers::RamLadderHead ladder = rollback;
    ladder.frontier                                 = 5;
    ladder.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 5);
    ladder.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder;
    source.ladder_heads = {rollback, ladder};
    auto id             = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("ckpt-pread capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   32ULL << 20, 4096);
    cfg.hidden_bytes = 64;
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("ckpt-pread spill failed");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("ckpt-pread match failed");
    }
    const auto meta = disk.test_load_meta(match->entry_id);
    const auto hidden_id =
        meta.ladders[0].hidden_id != 0 ? meta.ladders[0].hidden_id : meta.rollback.hidden_id;
    if (hidden_id == 0) {
        alloc.release();
        return fail("ckpt-pread stored no checkpoint hidden");
    }
    if (!disk.claim(match->entry_id)) {
        alloc.release();
        return fail("ckpt-pread claim failed");
    }
    disk.test_break_object(hidden_id, ninfer::runtime::kv_tiers::DiskObjectKind::State);
    ninfer::DeviceBuffer hid_out(64);
    ninfer::Tensor hidden_out(hid_out.p, ninfer::DType::U8, {64});
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.tail_hidden    = &hidden_out;
    target.stream         = ctx.copy_stream;
    // The restore decodes only the checkpoint heads its caller hands in; hand in every saved
    // head, as a restore whose base retains them all does, so the corrupt one is read.
    const auto host = disk.load_host(match->entry_id);
    if (!host || host->ladders.empty()) {
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("ckpt-pread load_host advertised no checkpoint heads");
    }
    std::vector<ninfer::PinnedHostBuffer> head_hidden;
    head_hidden.reserve(host->ladders.size());
    for (const auto& saved : host->ladders) {
        head_hidden.emplace_back(64, ninfer::runtime::kv_tiers::kDiskPageIoAlignment);
        target.checkpoint_images.push_back(ninfer::runtime::kv_tiers::DiskCheckpointImageTarget{
            .frontier     = saved.frontier,
            .hash         = saved.hash,
            .kind         = saved.kind,
            .hidden       = head_hidden.back().data(),
            .hidden_bytes = 64,
        });
    }
    const auto drops_before = disk.snapshot().drops;
    disk.restore_device(match->entry_id, target);
    bool threw = false;
    try {
        disk.wait_copies();
    } catch (const ninfer::runtime::CacheRestoreFailure&) { threw = true; }
    if (!threw || disk.take_restore_checkpoints()) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("corrupt checkpoint restore did not report a recoverable cache read failure");
    }
    if (disk.snapshot().drops <= drops_before) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("corrupt checkpoint restore did not increment drops");
    }
    if (disk.copies_ready()) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("failed checkpoint restore reported copies_ready");
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    if (!disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
        dest.release();
        alloc.release();
        return fail("corrupt checkpoint restore consumed the inclusive entry");
    }
    dest.release();
    alloc.release();
    return 0;
}

int test_missing_ledger_skips_entry(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("miss-ledger");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens{2, 3, 4, 5};
    std::uint64_t ledger_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("miss-ledger spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match) {
            alloc.release();
            return fail("miss-ledger match failed");
        }
        ledger_id = disk.test_load_meta(match->entry_id).ledger_id;
        if (ledger_id == 0) {
            alloc.release();
            return fail("miss-ledger stored no ledger object");
        }
    }
    const auto ledger = packed_object_location(
        dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Ledger, ledger_id);
    if (!ledger) {
        alloc.release();
        return fail("miss-ledger could not locate packed ledger");
    }
    fs::resize_file(ledger->path, ledger->offset);
    try {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        if (reopened.plan_match(q36::detail::prefix_query(
                text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
            alloc.release();
            return fail("missing ledger remained hittable");
        }
        if (reopened.snapshot().drops == 0) {
            alloc.release();
            return fail("missing ledger did not increment drops");
        }
    } catch (const std::exception& e) {
        alloc.release();
        std::cerr << "missing ledger reopen threw: " << e.what() << '\n';
        return 1;
    }
    alloc.release();
    return 0;
}

int test_manifest_duplicate_ids_rebuild(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("dup-man");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens{2, 3, 4, 5};
    std::uint64_t entry_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("dup-manifest spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match) {
            alloc.release();
            return fail("dup-manifest match failed");
        }
        entry_id = match->entry_id;
    }
    {
        std::vector<std::uint8_t> man;
        auto u32 = [&](std::uint32_t v) {
            man.push_back(static_cast<std::uint8_t>(v));
            man.push_back(static_cast<std::uint8_t>(v >> 8));
            man.push_back(static_cast<std::uint8_t>(v >> 16));
            man.push_back(static_cast<std::uint8_t>(v >> 24));
        };
        auto u64 = [&](std::uint64_t v) {
            for (int s = 0; s < 64; s += 8) { man.push_back(static_cast<std::uint8_t>(v >> s)); }
        };
        man.insert(man.end(), ninfer::runtime::kv_tiers::kDiskManifestMagic,
                   ninfer::runtime::kv_tiers::kDiskManifestMagic + 8);
        u32(ninfer::runtime::kv_tiers::kDiskFormatVersion);
        u32(2);
        u64(entry_id);
        u64(entry_id);
        std::ofstream out(dir.path / "MANIFEST", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(man.data()),
                  static_cast<std::streamsize>(man.size()));
    }
    try {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        const auto match = reopened.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match || match->entry_id != entry_id) {
            alloc.release();
            return fail("duplicate MANIFEST hid the durable generation");
        }
        if (reopened.snapshot().entry_count != 1) {
            alloc.release();
            return fail("duplicate MANIFEST produced a duplicate index entry");
        }
    } catch (const std::exception& e) {
        alloc.release();
        std::cerr << "duplicate MANIFEST reopen threw: " << e.what() << '\n';
        return 1;
    }
    alloc.release();
    return 0;
}

int test_meta_entry_id_mismatch_is_skipped(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("id-mismatch");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens{2, 3, 4, 5};
    std::uint64_t entry_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("id-mismatch spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match) {
            alloc.release();
            return fail("id-mismatch match failed");
        }
        entry_id = match->entry_id;
    }
    const auto src = dir.path / "entries" / std::to_string(entry_id);
    const auto dst = dir.path / "entries" / std::to_string(entry_id + 1000);
    fs::copy(src, dst, fs::copy_options::recursive);
    try {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        const auto match = reopened.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match || match->entry_id != entry_id) {
            alloc.release();
            return fail("directory/meta id mismatch hid the matching generation");
        }
        if (reopened.test_entry_in_index(entry_id + 1000)) {
            alloc.release();
            return fail("directory/meta id mismatch was indexed");
        }
        if (reopened.snapshot().drops == 0) {
            alloc.release();
            return fail("directory/meta id mismatch did not increment drops");
        }
    } catch (const std::exception& e) {
        alloc.release();
        std::cerr << "id-mismatch reopen threw: " << e.what() << '\n';
        return 1;
    }
    alloc.release();
    return 0;
}

int test_refresh_clears_absent_rollback(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("refresh-rb");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    ninfer::DeviceBuffer hid(64);
    hid.fill(0x11);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {64});
    source.tail_hidden = &hidden;
    std::vector<unsigned char> hidden_host(64, 0x11);
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier     = 3;
    rollback.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 3);
    rollback.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.hidden       = hidden_host.data();
    rollback.hidden_bytes = 64;
    source.ladder_heads   = {rollback};
    auto id               = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("refresh-rollback capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("refresh-rollback first spill failed");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match || disk.test_load_meta(match->entry_id).rollback.frontier != 3) {
        alloc.release();
        return fail("refresh-rollback did not persist the rollback slot");
    }
    const auto old_hidden = disk.test_load_meta(match->entry_id).rollback.hidden_id;
    ram.claim(*id);
    ram.consume(*id);
    const auto ram2 = capture_tokens(ram, pool, alloc, ctx, tokens);
    ram.set_disk_entry_id(ram2, match->entry_id);
    disk.note_ram_resident(ram2, match->entry_id);
    if (!disk.emergency_spill_ram(ram2)) {
        alloc.release();
        return fail("refresh-rollback second spill failed");
    }
    const auto live = disk.test_load_meta(match->entry_id);
    if (live.rollback.frontier != 0 || live.rollback.hidden_id != 0) {
        alloc.release();
        return fail("refresh kept a rollback slot the captured image no longer had");
    }
    if (old_hidden != 0 &&
        fs::exists(dir.path / "objects" / "state" / std::to_string(old_hidden))) {
        alloc.release();
        return fail("refresh left an unreferenced rollback object");
    }
    alloc.release();
    return 0;
}

int test_plan_match_does_not_wait_on_payload_io(ninfer::DeviceContext& ctx,
                                                ninfer::PagedKVPool& pool) {
    TmpDir dir("plan-ssd");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens(64, 6);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    UnlockedIoHold write(disk, ninfer::runtime::kv_tiers::DiskUnlockedIo::PayloadWrite);
    std::atomic<bool> spilled{false};
    std::thread spiller([&] { spilled.store(disk.emergency_spill_ram(ram_id)); });
    if (!write.entered()) {
        write.release();
        spiller.join();
        alloc.release();
        return fail("payload I/O hold was not reached");
    }
    write.arm();
    const auto unrelated = text_prompt({1, 2, 3, 4});
    (void)disk.plan_match(
        q36::detail::prefix_query(unrelated, q36::detail::prefix_hash_chain(unrelated)));
    const bool prompt = write.disarm();
    write.release();
    spiller.join();
    if (!prompt) {
        alloc.release();
        return fail("plan_match waited on SSD payload I/O");
    }
    if (!spilled.load()) {
        alloc.release();
        return fail("stalled emergency spill failed");
    }
    alloc.release();
    return 0;
}

int test_populate_does_not_hold_mutex_across_pread(ninfer::DeviceContext& ctx,
                                                   ninfer::PagedKVPool& pool) {
    TmpDir dir("pop-ssd");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    ninfer::DeviceBuffer hid(4096);
    hid.fill(0x22);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {4096});
    source.tail_hidden = &hidden;
    std::vector<unsigned char> hidden_host(4096, 0x22);
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier     = 3;
    rollback.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 3);
    rollback.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.hidden       = hidden_host.data();
    rollback.hidden_bytes = 64;
    source.ladder_heads   = {rollback};
    auto id               = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("populate-mutex capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   32ULL << 20, 4096);
    cfg.hidden_bytes = 4096;
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("populate-mutex spill failed");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("populate-mutex match failed");
    }
    auto host = disk.load_host(match->entry_id);
    if (!host) {
        alloc.release();
        return fail("populate-mutex load_host missed the live entry");
    }
    UnlockedIoHold read(disk, ninfer::runtime::kv_tiers::DiskUnlockedIo::PayloadRead);
    std::thread populator([&] { (void)decode_checkpoint_images(disk, *host, {.hidden = 4096}); });
    if (!read.entered()) {
        read.release();
        populator.join();
        alloc.release();
        return fail("populate I/O hold was not reached");
    }
    read.arm();
    const auto unrelated = text_prompt({9, 9, 9, 9});
    (void)disk.plan_match(
        q36::detail::prefix_query(unrelated, q36::detail::prefix_hash_chain(unrelated)));
    const bool returned = read.disarm();
    read.release();
    populator.join();
    if (!returned) {
        alloc.release();
        return fail("plan_match waited on populate_checkpoint_images pread");
    }
    alloc.release();
    return 0;
}

// Releases a held spill encode on scope exit, and from a watchdog if a call under test
// blocks on the held spill instead of returning, so a regression fails instead of hanging.
struct EncodeHold {
    ninfer::runtime::kv_tiers::KVDiskCache& disk;
    std::atomic<bool> done{false};
    std::atomic<bool> fired{false};
    std::jthread watchdog;

    explicit EncodeHold(ninfer::runtime::kv_tiers::KVDiskCache& cache) : disk(cache) {
        disk.test_hold_spill_encode(true);
    }

    void arm() {
        watchdog = std::jthread([this] {
            if (!wait_pred([&] { return done.load(); }, std::chrono::seconds(10))) {
                fired.store(true);
                disk.test_hold_spill_encode(false);
            }
        });
    }

    // True when every armed call returned while the encode was still held.
    bool disarm() {
        done.store(true);
        if (watchdog.joinable()) { watchdog.join(); }
        return !fired.load();
    }

    ~EncodeHold() {
        done.store(true);
        disk.test_hold_spill_encode(false);
    }
};

// The measured stall: a RAM hit on an entry whose idle spill is in flight froze decoding for
// the whole spill. A restore only reads the entry: claim and consume return while the spill
// is held mid-encode, the spill keeps reading the I/O-pinned bytes and commits them, and the
// consumed block is freed by the spill's last unpin.
int test_ram_restore_does_not_wait_for_spill(ninfer::DeviceContext& ctx,
                                             ninfer::PagedKVPool& pool) {
    TmpDir dir("restore-during-spill");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096, ninfer::KvDiskCompress::Zstd);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const std::vector<ninfer::TokenId> tokens(64, 57);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    const auto entry_bytes = ram.snapshot().used_bytes;
    int failures           = 0;
    {
        EncodeHold hold(disk);
        disk.request_idle_spill();
        if (!wait_pred([&] { return disk.test_spill_encode_entered(); },
                       std::chrono::seconds(10)) ||
            ram.test_io_pins(ram_id) != 1) {
            alloc.release();
            return fail("restore-during-spill: idle spill never pinned and reached its encode");
        }
        hold.arm();
        ram.claim(ram_id);
        ram.consume(ram_id);
        disk.forget_ram_resident(ram_id);
        if (!hold.disarm()) {
            failures += fail("RAM claim/consume waited for the entry's in-flight spill");
        }
        const auto consumed = ram.snapshot();
        if (consumed.entry_count != 0 || consumed.used_bytes != entry_bytes ||
            ram.test_io_pins(ram_id) != 1) {
            failures +=
                fail("consumed entry left the index too late or lost its spill-pinned block");
        }
    }
    const auto prompt = text_prompt(tokens);
    if (!wait_pred(
            [&] {
                return ram.snapshot().used_bytes == 0 &&
                       disk.plan_match(q36::detail::prefix_query(
                                           prompt, q36::detail::prefix_hash_chain(prompt)))
                           .has_value();
            },
            std::chrono::seconds(10))) {
        failures += fail("spill of the consumed entry did not commit and free its block");
    }
    if (ram.retired_pending()) { failures += fail("consumed block remained retired"); }
    alloc.release();
    return failures;
}

// Rolling a capture back never waits for its spill: abandon + discard return while the
// worker is held mid-encode, the encode stops at its cancellation point, nothing commits,
// and the block is freed when the abandoned prepare unpins it.
int test_abandoned_capture_cancels_spill_without_waiting(ninfer::DeviceContext& ctx,
                                                         ninfer::PagedKVPool& pool) {
    TmpDir dir("abandon-spill");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096, ninfer::KvDiskCompress::Zstd);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const std::vector<ninfer::TokenId> tokens(64, 61);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    int failures = 0;
    {
        EncodeHold hold(disk);
        disk.request_idle_spill();
        if (!wait_pred([&] { return disk.test_spill_encode_entered(); },
                       std::chrono::seconds(10))) {
            alloc.release();
            return fail("abandon-spill: idle spill never reached its encode");
        }
        hold.arm();
        disk.abandon_ram_spill(ram_id);
        ram.discard(ram_id);
        if (!hold.disarm()) { failures += fail("capture rollback waited for its in-flight spill"); }
        if (ram.snapshot().entry_count != 0 || disk.test_has_ram_note(ram_id)) {
            failures += fail("rolled-back capture stayed indexed or kept its disk note");
        }
        // Still held: only the cancellation lets the prepare finish and unpin.
        if (!wait_pred([&] { return ram.snapshot().used_bytes == 0; }, std::chrono::seconds(10))) {
            failures += fail("abandoned prepare did not stop at its encode cancellation point");
        }
    }
    disk.wait_idle_and_fsync();
    const auto prompt = text_prompt(tokens);
    if (disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
        failures += fail("abandoned capture was committed to disk");
    }
    alloc.release();
    return failures;
}

// A disk claim during the unlocked encode of an idle Extend sees no installed spill to
// cancel. The prepare re-validates after relocking and abandons the Extend without marking
// the RAM entry failed, so the retry branches from the claimed parent instead of rewriting it.
int test_claim_during_encode_aborts_idle_extend(ninfer::DeviceContext& ctx,
                                                ninfer::PagedKVPool& pool) {
    TmpDir dir("claim-encode");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096, ninfer::KvDiskCompress::Zstd);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> aligned(64, 4);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, aligned);
    disk.note_ram_resident(ram_b, 0);
    const auto prompt_b = text_prompt(aligned);
    const auto match_b  = disk.emergency_spill_ram(ram_b)
                              ? disk.plan_match(q36::detail::prefix_query(
                                    prompt_b, q36::detail::prefix_hash_chain(prompt_b)))
                              : std::nullopt;
    if (!match_b) {
        alloc.release();
        return fail("claim-encode fixture spill of B failed");
    }
    const auto entry_b                    = match_b->entry_id;
    const auto generation_b               = disk.test_committed_generation(entry_b);
    const auto frontier_b                 = disk.test_load_meta(entry_b).execution_frontier;
    std::vector<ninfer::TokenId> extended = aligned;
    extended.push_back(0);
    extended.resize(128, 5);
    const auto ram_d = capture_tokens(ram, pool, alloc, ctx, extended);
    ram.set_disk_entry_id(ram_d, entry_b);
    disk.note_ram_resident(ram_d, entry_b);
    const auto drops = disk.snapshot().drops;
    int failures     = 0;
    {
        EncodeHold hold(disk);
        disk.request_idle_spill();
        if (!wait_pred([&] { return disk.test_spill_encode_entered(); },
                       std::chrono::seconds(10)) ||
            disk.test_disk_io_pins(entry_b) == 0) {
            alloc.release();
            return fail("claim-encode: idle Extend never pinned B and reached its encode");
        }
        hold.arm();
        const bool claimed = disk.claim(entry_b);
        if (!hold.disarm()) { failures += fail("disk claim waited for a preparing spill"); }
        if (!claimed) {
            alloc.release();
            return failures + fail("claim-encode claim of B failed");
        }
    }
    if (!wait_pred([&] { return disk.ram_is_durable(ram_d); }, std::chrono::seconds(10))) {
        failures += fail("abandoned Extend was not retried as a branch of the claimed parent");
    }
    if (disk.test_committed_generation(entry_b) != generation_b ||
        disk.test_load_meta(entry_b).execution_frontier != frontier_b) {
        failures += fail("idle spill rewrote a parent claimed during its encode");
    }
    if (disk.snapshot().drops != drops) {
        failures += fail("re-validated Extend was counted as a failed spill");
    }
    disk.release(entry_b);
    alloc.release();
    return failures;
}

// One scheduler admission round against a committed disk entry: plan, claim and release.
bool disk_admission_round(ninfer::runtime::kv_tiers::KVDiskCache& disk,
                          const std::vector<ninfer::TokenId>& tokens,
                          std::uint64_t expected_entry) {
    const auto prompt = text_prompt(tokens);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match || match->entry_id != expected_entry || !disk.claim(match->entry_id)) {
        return false;
    }
    disk.release(match->entry_id);
    return true;
}

std::uint64_t planned_entry(ninfer::runtime::kv_tiers::KVDiskCache& disk,
                            const std::vector<ninfer::TokenId>& tokens) {
    const auto prompt = text_prompt(tokens);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    return match ? match->entry_id : 0;
}

// The spill's record CRC32C work runs with the index mutex released: the raw state encode
// that seals each state record, and the page-batch header/CRC build. A scheduler admission
// round completes while either window is held, and the held spill still commits.
int test_spill_crc_runs_without_index_mutex(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("spill-crc-unlocked");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const std::vector<ninfer::TokenId> resident(64, 81);
    const auto resident_ram = capture_tokens(ram, pool, alloc, ctx, resident);
    disk.note_ram_resident(resident_ram, 0);
    if (!disk.emergency_spill_ram(resident_ram)) {
        alloc.release();
        return fail("spill-crc-unlocked resident spill failed");
    }
    const std::uint64_t resident_entry = planned_entry(disk, resident);
    int failures                       = 0;
    {
        const std::vector<ninfer::TokenId> tokens(64, 82);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        EncodeHold hold(disk);
        disk.request_idle_spill();
        if (!wait_pred([&] { return disk.test_spill_encode_entered(); },
                       std::chrono::seconds(10))) {
            alloc.release();
            return fail("spill-crc-unlocked raw spill never reached its encode");
        }
        hold.arm();
        std::optional<ninfer::runtime::kv_tiers::KvDiskSnapshot> preparing;
        const bool sampled = wait_pred(
            [&] {
                if (!preparing) { preparing = disk.try_snapshot(); }
                return preparing.has_value();
            },
            std::chrono::seconds(2));
        // Encoding precedes publication of the session; preparation is active without a session
        // age.
        const bool visible  = sampled && preparing && preparing->spill_active &&
                              preparing->spill_elapsed_seconds == 0.0 && preparing->captures == 1;
        const bool admitted = disk_admission_round(disk, resident, resident_entry);
        if (!hold.disarm() || !admitted || !visible) {
            failures += fail("held spill blocked admission or hid its active snapshot");
        }
        disk.test_hold_spill_encode(false);
        if (!wait_pred([&] { return disk.ram_is_durable(ram_id); }, std::chrono::seconds(10))) {
            failures += fail("raw spill held at its encode did not commit");
        }
    }
    {
        const std::vector<ninfer::TokenId> tokens(64, 83);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        UnlockedIoHold hold(disk, ninfer::runtime::kv_tiers::DiskUnlockedIo::PageBatchCrc);
        disk.request_idle_spill();
        if (!hold.entered()) {
            alloc.release();
            return fail("spill-crc-unlocked spill never reached its page-batch CRC build");
        }
        hold.arm();
        std::optional<ninfer::runtime::kv_tiers::KvDiskSnapshot> active;
        const bool sampled = wait_pred(
            [&] {
                if (!active) { active = disk.try_snapshot(); }
                return active.has_value();
            },
            std::chrono::seconds(2));
        const bool visible  = sampled && active && active->spill_active &&
                              active->spill_elapsed_seconds > 0.0 && active->captures == 2;
        const bool admitted = disk_admission_round(disk, resident, resident_entry);
        if (!hold.disarm() || !admitted || !visible) {
            failures += fail("installed spill blocked admission or hid its active snapshot");
        }
        hold.release();
        if (!wait_pred(
                [&] { return disk.ram_is_durable(ram_id) && planned_entry(disk, tokens) != 0; },
                std::chrono::seconds(10))) {
            failures += fail("spill held at its page-batch CRC build did not commit");
        }
    }
    disk.wait_idle_and_fsync();
    const auto idle = disk.snapshot();
    if (idle.spill_active || idle.pending_jobs != 0 || idle.spill_elapsed_seconds != 0.0 ||
        idle.captures != 3 || idle.save_seconds <= 0.0) {
        failures +=
            fail("completed spills retained active work or lost completed lifetime counters");
    }
    alloc.release();
    return failures;
}

// Capacity eviction is two-phase: the FIFO victim leaves planning under the mutex, its
// tombstone is written and fsynced with the mutex released, and only then does it drop its
// references. Admission of an unrelated entry completes while the tombstone write is held,
// and the eviction is durable across a reopen.
int test_capacity_eviction_tombstone_runs_without_index_mutex(ninfer::DeviceContext& ctx,
                                                              ninfer::PagedKVPool& pool) {
    TmpDir dir("evict-tombstone-unlocked");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    const std::vector<ninfer::TokenId> victim(64, 91);
    const std::vector<ninfer::TokenId> survivor(64, 92);
    const std::vector<ninfer::TokenId> incoming(64, 93);
    std::size_t used = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        for (const auto* tokens : {&victim, &survivor}) {
            const auto ram_id = capture_tokens(ram, pool, alloc, ctx, *tokens);
            disk.note_ram_resident(ram_id, 0);
            if (!disk.emergency_spill_ram(ram_id)) {
                alloc.release();
                return fail("evict-tombstone-unlocked fixture spill failed");
            }
        }
        disk.wait_idle_and_fsync();
        used = disk.snapshot().used_bytes;
    }
    cfg.capacity_bytes         = used;
    int failures               = 0;
    std::uint64_t victim_entry = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        victim_entry                       = planned_entry(disk, victim);
        const std::uint64_t survivor_entry = planned_entry(disk, survivor);
        const auto ram_id                  = capture_tokens(ram, pool, alloc, ctx, incoming);
        disk.note_ram_resident(ram_id, 0);
        {
            UnlockedIoHold hold(disk,
                                ninfer::runtime::kv_tiers::DiskUnlockedIo::EvictionTombstones);
            disk.request_idle_spill();
            if (!hold.entered()) {
                alloc.release();
                return fail("evict-tombstone-unlocked spill never reached capacity eviction");
            }
            hold.arm();
            const bool admitted = disk_admission_round(disk, survivor, survivor_entry);
            const bool victim_hidden =
                planned_entry(disk, victim) == 0 && !disk.claim(victim_entry);
            if (!hold.disarm() || !admitted) {
                failures += fail("admission waited for a capacity-eviction tombstone write");
            }
            if (!victim_hidden) {
                failures +=
                    fail("eviction victim stayed plannable while its tombstone was written");
            }
            if (!disk.test_entry_in_index(victim_entry)) {
                failures +=
                    fail("eviction victim dropped its references before a durable tombstone");
            }
        }
        if (!wait_pred([&] { return disk.ram_is_durable(ram_id); }, std::chrono::seconds(10))) {
            failures += fail("spill did not commit after its capacity eviction");
        }
        disk.wait_idle_and_fsync();
        if (disk.test_entry_in_index(victim_entry)) {
            failures += fail("tombstoned eviction victim stayed indexed");
        }
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (planned_entry(reopened, victim) != 0 || planned_entry(reopened, survivor) == 0 ||
        planned_entry(reopened, incoming) == 0) {
        failures += fail("unlocked capacity eviction exposed the wrong restart generation");
    }
    alloc.release();
    return failures;
}

// A capacity round whose victims did not all become durably tombstoned: the failed victim
// keeps its references, returns to service without a tombstone, and the next FIFO candidate
// is evicted instead. Optionally the failed victim is quarantined while its tombstone write
// is in flight; it then stays out of planning and the worker evicts it afterwards.
int test_capacity_eviction_tombstone_failure(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool,
                                             bool quarantine) {
    TmpDir dir(quarantine ? "evict-fail-quarantine" : "evict-fail-partial");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    const std::vector<ninfer::TokenId> failing(64, 111);
    const std::vector<ninfer::TokenId> evicted(64, 112);
    const std::vector<ninfer::TokenId> fallback(64, 113);
    // Larger than one resident and at most two: the first round takes two victims.
    const std::vector<ninfer::TokenId> incoming(128, 114);
    std::size_t used = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        for (const auto* tokens : {&failing, &evicted, &fallback}) {
            const auto ram_id = capture_tokens(ram, pool, alloc, ctx, *tokens);
            disk.note_ram_resident(ram_id, 0);
            if (!disk.emergency_spill_ram(ram_id)) {
                alloc.release();
                return fail("evict-fail fixture spill failed");
            }
        }
        disk.wait_idle_and_fsync();
        used = disk.snapshot().used_bytes;
    }
    cfg.capacity_bytes          = used;
    int failures                = 0;
    std::uint64_t failing_entry = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        failing_entry     = planned_entry(disk, failing);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, incoming);
        disk.note_ram_resident(ram_id, 0);
        disk.test_arm_fail_tombstone();
        {
            UnlockedIoHold hold(disk,
                                ninfer::runtime::kv_tiers::DiskUnlockedIo::EvictionTombstones);
            disk.request_idle_spill();
            if (!hold.entered()) {
                alloc.release();
                return fail("evict-fail spill never reached capacity eviction");
            }
            if (quarantine) { disk.invalidate_entry(failing_entry); }
        }
        if (!wait_pred([&] { return disk.ram_is_durable(ram_id); }, std::chrono::seconds(10))) {
            failures += fail("evict-fail spill did not commit after skipping the failed victim");
        }
        disk.wait_idle_and_fsync();
        if (quarantine) {
            if (planned_entry(disk, failing) != 0 || disk.claim(failing_entry) ||
                !wait_pred([&] { return !disk.test_entry_in_index(failing_entry); },
                           std::chrono::seconds(10))) {
                failures += fail("quarantine during a failed eviction did not keep the entry out");
            }
        } else if (planned_entry(disk, failing) != failing_entry) {
            failures += fail("victim without a durable tombstone did not return to service");
        }
        if (planned_entry(disk, evicted) != 0 || planned_entry(disk, fallback) != 0) {
            failures += fail("capacity eviction did not move past the failed victim");
        }
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if ((planned_entry(reopened, failing) != 0) != !quarantine ||
        planned_entry(reopened, evicted) != 0 || planned_entry(reopened, fallback) != 0 ||
        planned_entry(reopened, incoming) == 0) {
        failures += fail("failed eviction round exposed the wrong restart generation");
    }
    alloc.release();
    return failures;
}

// invalidate_entry never throws or waits for a spill that pins the entry: the quarantine is
// immediate, the spill built on it abandons, and the disk worker evicts the entry once its
// pins drop. The quarantine survives a reopen.
int test_invalidate_during_spill_defers_eviction(ninfer::DeviceContext& ctx,
                                                 ninfer::PagedKVPool& pool) {
    TmpDir dir("invalidate-spill");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096, ninfer::KvDiskCompress::Zstd);
    std::vector<ninfer::TokenId> aligned(64, 6);
    const auto prompt_b                   = text_prompt(aligned);
    std::vector<ninfer::TokenId> extended = aligned;
    extended.push_back(0);
    extended.resize(128, 7);
    const auto prompt_d   = text_prompt(extended);
    std::uint64_t entry_b = 0;
    int failures          = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_b = capture_tokens(ram, pool, alloc, ctx, aligned);
        disk.note_ram_resident(ram_b, 0);
        const auto match_b = disk.emergency_spill_ram(ram_b)
                                 ? disk.plan_match(q36::detail::prefix_query(
                                       prompt_b, q36::detail::prefix_hash_chain(prompt_b)))
                                 : std::nullopt;
        if (!match_b) {
            alloc.release();
            return fail("invalidate-spill fixture spill of B failed");
        }
        entry_b          = match_b->entry_id;
        const auto ram_d = capture_tokens(ram, pool, alloc, ctx, extended);
        ram.set_disk_entry_id(ram_d, entry_b);
        disk.note_ram_resident(ram_d, entry_b);
        {
            EncodeHold hold(disk);
            disk.request_idle_spill();
            if (!wait_pred([&] { return disk.test_spill_encode_entered(); },
                           std::chrono::seconds(10)) ||
                disk.test_disk_io_pins(entry_b) == 0) {
                alloc.release();
                return fail("invalidate-spill: idle Extend never pinned B and reached its encode");
            }
            hold.arm();
            bool threw = false;
            try {
                disk.invalidate_entry(entry_b);
            } catch (const std::exception&) { threw = true; }
            if (!hold.disarm() || threw) {
                failures += fail("invalidation of a spill-pinned entry threw or waited");
            }
            const auto replanned = disk.plan_match(
                q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
            if (disk.claim(entry_b) || (replanned && replanned->entry_id == entry_b) ||
                !disk.test_entry_in_index(entry_b)) {
                failures +=
                    fail("pinned invalid entry stayed selectable or was evicted under its pin");
            }
        }
        if (!wait_pred(
                [&] {
                    return !disk.test_entry_in_index(entry_b) &&
                           disk.test_pending_invalidations() == 0;
                },
                std::chrono::seconds(10))) {
            failures += fail("disk worker did not evict the invalid entry after its pin dropped");
        }
        if (!wait_pred([&] { return disk.ram_is_durable(ram_d); }, std::chrono::seconds(10))) {
            failures += fail("spill of the extension was not retried without its invalid parent");
        }
        const auto match_d = disk.plan_match(
            q36::detail::prefix_query(prompt_d, q36::detail::prefix_hash_chain(prompt_d)));
        if (!match_d || match_d->entry_id == entry_b) {
            failures += fail("abandoned Extend republished the invalid entry");
        }
        disk.wait_idle_and_fsync();
    }
    {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        if (reopened.test_entry_in_index(entry_b) || reopened.claim(entry_b)) {
            failures += fail("invalidated entry resurrected on reopen");
        }
    }
    alloc.release();
    return failures;
}

// Rolling back a capture that a spill already pinned retires it at once; its block stays
// allocated until the spill's unpin.
int test_discard_while_spill_pinned_defers_free(ninfer::DeviceContext& ctx,
                                                ninfer::PagedKVPool& pool) {
    TmpDir dir("discard-note");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, {4, 4, 4, 4});
    disk.note_ram_resident(ram_id, 0);
    const auto entry_bytes = ram.snapshot().used_bytes;
    ram.pin_for_io(ram_id);
    if (ram.evict_one_unpinned(ram_id)) {
        ram.unpin_for_io(ram_id);
        alloc.release();
        return fail("reclaim eviction succeeded while an I/O pin was held");
    }
    disk.abandon_ram_spill(ram_id);
    ram.discard(ram_id);
    int failures = 0;
    if (disk.test_has_ram_note(ram_id) || ram.snapshot().entry_count != 0 ||
        ram.snapshot().used_bytes != entry_bytes || ram.test_io_pins(ram_id) != 1) {
        failures += fail("discard of a pinned capture did not retire it with its block intact");
    }
    ram.unpin_for_io(ram_id);
    if (ram.snapshot().used_bytes != 0 || ram.retired_pending()) {
        failures += fail("the spill's unpin did not free the discarded block");
    }
    alloc.release();
    return failures;
}

int test_checkpoint_images_survive_host_load(ninfer::DeviceContext& ctx,
                                             ninfer::PagedKVPool& pool) {
    TmpDir dir("images");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    ninfer::DeviceBuffer hid(4096);
    hid.fill(0x22);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {4096});
    source.tail_hidden = &hidden;
    std::vector<unsigned char> hidden_host(4096, 0x22);
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier     = 3;
    rollback.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 3);
    rollback.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.hidden       = hidden_host.data();
    rollback.hidden_bytes = 4096;
    ninfer::runtime::kv_tiers::RamLadderHead ladder = rollback;
    ladder.frontier                                 = 6;
    ladder.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 6);
    ladder.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder;
    source.ladder_heads = {rollback, ladder};
    auto id             = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("checkpoint-image capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("checkpoint-image spill failed");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("checkpoint-image match failed");
    }
    auto host = disk.load_host(match->entry_id);
    if (!host) {
        alloc.release();
        return fail("checkpoint-image load_host missed the live entry");
    }
    disk.test_arm_direct_state_read_barrier();
    std::optional<std::vector<DecodedCheckpointImage>> images;
    std::thread populate([&] { images = decode_checkpoint_images(disk, *host, {.hidden = 4096}); });
    if (!wait_pred([&] { return disk.test_direct_state_read_entered(); },
                   std::chrono::seconds(2))) {
        disk.test_release_direct_state_read_barrier();
        populate.join();
        alloc.release();
        return fail("retained checkpoint did not enter aligned direct-state route");
    }
    disk.test_release_direct_state_read_barrier();
    populate.join();
    if (!images || host->ladders.size() != 2 || images->size() != 2) {
        alloc.release();
        return fail("populate_checkpoint_images did not restore rollback and ladder payloads");
    }
    for (const DecodedCheckpointImage& image : *images) {
        if (std::memcmp(image.hidden->data(), hidden_host.data(), hidden_host.size()) != 0) {
            alloc.release();
            return fail("checkpoint image contains the wrong hidden payload");
        }
    }
    alloc.release();
    return 0;
}

int test_ram_header_ticket_roundtrip(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::KVRamCache ram(8ULL << 20);
    auto prompt   = text_prompt({3, 3, 3, 3});
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source          = make_source(retained, identity, alloc, pool, ctx.copy_stream, 4);
    source.disk_entry_id = 77;
    auto id              = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("ticket capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    if (ram.disk_entry_id(*id) != 77) {
        alloc.release();
        return fail("RAM record lost the capture ticket");
    }
    ram.set_disk_entry_id(*id, 88);
    const auto host = ram.load_host(*id);
    if (host.disk_entry_id != 88 || ram.disk_entry_id(*id) != 88) {
        alloc.release();
        return fail("set_disk_entry_id did not persist into the header");
    }
    ram.claim(*id);
    ram.consume(*id);
    source.disk_entry_id = 88;
    auto recaptured      = capture_or_evict(ram, source);
    if (!recaptured || ram.disk_entry_id(*recaptured) != 88) {
        alloc.release();
        return fail("recapture after consume lost the disk ticket");
    }
    alloc.release();
    return 0;
}

int test_inclusive_disk_after_ram_consume(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("inclusive");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, {9, 9, 9, 9});
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("inclusive spill failed");
    }
    const auto prompt = text_prompt({9, 9, 9, 9});
    ram.claim(ram_id);
    ram.consume(ram_id);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("disk hit disappeared after RAM consume");
    }
    alloc.release();
    return 0;
}

int test_wait_idle_after_prefetch_and_claimed_evict(ninfer::DeviceContext& ctx,
                                                    ninfer::PagedKVPool& pool) {
    TmpDir dir("idle-fsync");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           4ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, {1, 2, 3, 4});
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("idle-fsync first spill failed");
    }
    const auto prompt_a = text_prompt({1, 2, 3, 4});
    const auto match_a  = disk.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    if (!match_a) {
        alloc.release();
        return fail("idle-fsync match failed");
    }
    disk.prefetch_window(match_a->entry_id, 1, 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    disk.cancel_restore();
    std::atomic<bool> idle_done{false};
    std::thread idle_waiter([&] {
        disk.wait_idle_and_fsync();
        idle_done.store(true);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!idle_done.load() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!idle_done.load()) {
        idle_waiter.detach();
        alloc.release();
        return fail("wait_idle_and_fsync hung after prefetch cancel");
    }
    idle_waiter.join();

    disk.claim(match_a->entry_id);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, {9, 8, 7, 6});
    disk.note_ram_resident(ram_b, 0);
    (void)disk.emergency_spill_ram(ram_b);
    if (!disk.test_entry_in_index(match_a->entry_id)) {
        alloc.release();
        return fail("capacity pressure evicted a claimed disk entry");
    }
    disk.release(match_a->entry_id);
    alloc.release();
    return 0;
}

int test_wait_idle_with_live_prefetch(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("prefetch-idle");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, {2, 2, 2, 2});
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("prefetch-idle spill failed");
    }
    const auto match = disk.plan_match(q36::detail::prefix_query(
        text_prompt({2, 2, 2, 2}), q36::detail::prefix_hash_chain(text_prompt({2, 2, 2, 2}))));
    if (!match) {
        alloc.release();
        return fail("prefetch-idle match failed");
    }
    disk.claim(match->entry_id);
    disk.prefetch_window(match->entry_id, 1, 0);
    std::atomic<bool> idle_done{false};
    std::thread idle_waiter([&] {
        disk.wait_idle_and_fsync();
        idle_done.store(true);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!idle_done.load() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!idle_done.load()) {
        disk.cancel_restore();
        idle_waiter.detach();
        disk.release(match->entry_id);
        alloc.release();
        return fail("wait_idle_and_fsync hung with leftover prefetch_q");
    }
    idle_waiter.join();
    disk.release(match->entry_id);
    alloc.release();
    return 0;
}

int test_cancel_idle_spill_unpins_peek_victim(ninfer::DeviceContext& ctx,
                                              ninfer::PagedKVPool& pool) {
    TmpDir dir("idle-d");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto d_id = capture_tokens(ram, pool, alloc, ctx, {3, 3, 3, 3});
    disk.note_ram_resident(d_id, 0);
    disk.request_idle_spill();
    std::optional<std::uint64_t> peek;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (std::chrono::steady_clock::now() < deadline) {
        disk.cancel_idle_spill();
        peek = oldest_unpinned(ram);
        if (peek && *peek == d_id) { break; }
        disk.request_idle_spill();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!peek || *peek != d_id) {
        alloc.release();
        return fail("cancel_idle_spill left D un-peekable");
    }
    if (!disk.ram_is_durable(d_id)) { (void)disk.emergency_spill_ram(d_id); }
    disk.forget_ram_resident(d_id);
    if (!ram.evict_one_unpinned(d_id)) {
        alloc.release();
        return fail("evict of D after cancel_idle_spill failed");
    }
    alloc.release();
    return 0;
}

int test_ticket_write_fail_unpins(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("ticket-fail");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens{4, 4, 4, 4};
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    ram.test_fail_next_ticket_write();
    const bool spilled = disk.emergency_spill_ram(ram_id);
    if (!spilled) {
        alloc.release();
        return fail("ticket-write failure dropped a published SSD generation");
    }
    if (oldest_unpinned(ram) != std::optional<std::uint64_t>(ram_id)) {
        alloc.release();
        return fail("ticket-write failure left a leftover I/O pin");
    }
    const auto match = disk.plan_match(q36::detail::prefix_query(
        text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
    if (!match) {
        alloc.release();
        return fail("published SSD generation was not hittable after ticket-write failure");
    }
    if (ram.disk_entry_id(ram_id) != match->entry_id) {
        alloc.release();
        return fail("RAM ticket and header did not converge on the published child");
    }
    alloc.release();
    return 0;
}

int test_zero_kv_gdn_restore_and_cancel(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("gdn0");
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 16,
                                                               .conv_channels  = 64,
                                                               .conv_width     = 2,
                                                               .value_heads    = 1,
                                                               .value_head_dim = 8,
                                                               .key_head_dim   = 8,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);
    std::vector<unsigned char> conv(gdn.conv_host_image_bytes(), 0x5a);
    std::vector<unsigned char> rec(gdn.recurrent_host_image_bytes(), 0x5b);
    if (conv.size() % ninfer::runtime::kv_tiers::kDiskPageIoAlignment != 0 ||
        rec.size() % ninfer::runtime::kv_tiers::kDiskPageIoAlignment != 0) {
        return fail("direct-state GDN test geometry is not aligned");
    }
    gdn.unpack_slot_from_host(0, conv.data(), rec.data(), ctx.stream);
    ninfer::DeviceBuffer hid(64);
    hid.fill(0x5c);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {64});
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, alloc, 0xaa);
    auto prompt   = text_prompt({5, 5, 5, 5});
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source             = make_source(retained, identity, alloc, pool, ctx.copy_stream, 4);
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    source.tail_hidden      = &hidden;
    auto id                 = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("gdn capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   32ULL << 20, 4096, ninfer::KvDiskCompress::Off, &gdn, nullptr);
    cfg.hidden_bytes = 64;
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("gdn spill failed");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("gdn match failed");
    }
    disk.claim(match->entry_id);
    gdn.zero_slot(1, ctx.stream);
    ninfer::DeviceBuffer hid_out(64);
    hid_out.fill(0);
    ninfer::Tensor hidden_out(hid_out.p, ninfer::DType::U8, {64});
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    std::vector<unsigned char> poison(ninfer::paged_kv_logical_page_bytes(pool), 0xff);
    ninfer::unpack_paged_kv_logical_page_from_host(dest, pool, poison.data(), 0, ctx.stream);
    ctx.synchronize_all();
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text             = &dest;
    target.text_pool        = &pool;
    target.text_dst_pages   = 0;
    target.gdn              = &gdn;
    target.gdn_current_slot = 1;
    target.tail_hidden      = &hidden_out;
    target.stream           = ctx.copy_stream;
    disk.restore_device(match->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "zero-KV GDN restore hung"); rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "zero-KV GDN restore threw: " << e.what() << '\n';
        return 1;
    }
    ctx.synchronize_all();
    std::vector<unsigned char> conv_got(conv.size());
    std::vector<unsigned char> rec_got(rec.size());
    gdn.pack_slot_to_host(1, conv_got.data(), rec_got.data(), ctx.stream);
    ctx.synchronize_all();
    if (conv_got != conv || rec_got != rec) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("zero-KV restore did not unpack GDN");
    }
    std::vector<unsigned char> hid_got(64);
    CUDA_CHECK(cudaMemcpy(hid_got.data(), hid_out.p, hid_got.size(), cudaMemcpyDeviceToHost));
    if (std::any_of(hid_got.begin(), hid_got.end(), [](unsigned char c) { return c != 0x5c; })) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("zero-KV restore did not unpack hidden");
    }
    std::vector<unsigned char> kv_got(poison.size());
    ninfer::pack_paged_kv_logical_page_to_host(dest, pool, 0, kv_got.data(), ctx.stream);
    ctx.synchronize_all();
    if (kv_got != poison) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("zero-KV restore wrote dest KV pages");
    }
    disk.cancel_restore();
    gdn.zero_slot(1, ctx.stream);
    hid_out.fill(0);
    CUDA_CHECK(cudaDeviceSynchronize());
    disk.test_arm_fail_after_state_h2d_enqueue();
    disk.restore_device(match->entry_id, target);
    bool injected_threw = false;
    try {
        disk.wait_copies();
    } catch (const std::runtime_error&) { injected_threw = true; }
    disk.cancel_restore();
    if (!injected_threw) {
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("post-enqueue state H2D failure did not fail restore");
    }
    gdn.zero_slot(1, ctx.stream);
    hid_out.fill(0);
    CUDA_CHECK(cudaDeviceSynchronize());
    disk.restore_device(match->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "second GDN restore after cancel hung");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "second GDN restore threw: " << e.what() << '\n';
        return 1;
    }
    ctx.synchronize_all();
    gdn.pack_slot_to_host(1, conv_got.data(), rec_got.data(), ctx.stream);
    ctx.synchronize_all();
    if (conv_got != conv) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("cancel_restore broke GDN host staging for the second restore");
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_rewrite_restore_skips_frontier_gdn(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("skip-cur");
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 2,
                                                               .conv_channels  = 4,
                                                               .conv_width     = 2,
                                                               .value_heads    = 1,
                                                               .value_head_dim = 4,
                                                               .key_head_dim   = 2,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);
    std::vector<unsigned char> frontier_conv(gdn.conv_host_image_bytes(), 0xa1);
    std::vector<unsigned char> frontier_rec(gdn.recurrent_host_image_bytes(), 0xa2);
    std::vector<unsigned char> rewrite_conv(gdn.conv_host_image_bytes(), 0xb1);
    std::vector<unsigned char> rewrite_rec(gdn.recurrent_host_image_bytes(), 0xb2);
    gdn.unpack_slot_from_host(0, frontier_conv.data(), frontier_rec.data(), ctx.stream);
    gdn.unpack_slot_from_host(1, rewrite_conv.data(), rewrite_rec.data(), ctx.stream);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto prompt   = text_prompt({5, 5, 5, 5});
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source             = make_source(retained, identity, alloc, pool, ctx.copy_stream, 4);
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    const auto source_rewrite =
        ninfer::test::RewriteStateHostImage::packed(gdn, 1, nullptr, 0, ctx.stream);
    source.rewrite_state    = source_rewrite.source();
    source.rewrite_valid    = true;
    source.rewrite_kind     = q36::RewriteCheckpointKind::TurnClosure;
    source.rewrite_frontier = 2;
    source.hash_c_valid     = true;
    source.hash_c           = q36::detail::prefix_hash_at(retained.token_ids, identity, 2);
    auto id                 = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("skip-current capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096, ninfer::KvDiskCompress::Off, &gdn);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("skip-current spill failed");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("skip-current match failed");
    }
    auto restore_one = [&](const ninfer::runtime::kv_tiers::DiskMatch& restore_match,
                           ninfer::PrefixReusePath reuse, std::uint32_t reuse_base,
                           std::int32_t current_slot, std::int32_t checkpoint_slot,
                           const char* hung, bool keep_rewrite = true) -> int {
        if (!disk.claim(restore_match.entry_id, restore_match.hash_f,
                        restore_match.execution_frontier, reuse_base, reuse)) {
            return fail("skip-current claim failed");
        }
        auto dest = pool.reserve(2);
        dest.materialize_pages(1, ctx.stream);
        ninfer::runtime::kv_tiers::DiskRestoreTarget target;
        target.text             = &dest;
        target.text_pool        = &pool;
        target.text_dst_pages   = 1;
        target.gdn              = &gdn;
        target.gdn_current_slot = current_slot;
        // Seed the host rewrite image from the checkpoint slot so an untouched image leaves the
        // device-side comparison unchanged.
        auto target_rewrite  = ninfer::test::RewriteStateHostImage::packed(gdn, checkpoint_slot,
                                                                           nullptr, 0, ctx.stream);
        target.rewrite_state = target_rewrite.target();
        target.reuse         = reuse;
        target.reuse_base    = reuse_base;
        target.keep_rewrite_checkpoint = keep_rewrite;
        target.stream                  = ctx.copy_stream;
        disk.restore_device(restore_match.entry_id, target);
        try {
            if (const int rc = wait_restore_bounded(disk, ctx, hung); rc != 0) {
                disk.release(restore_match.entry_id);
                dest.release();
                return rc;
            }
        } catch (const std::exception& e) {
            disk.release(restore_match.entry_id);
            dest.release();
            std::cerr << hung << " threw: " << e.what() << '\n';
            return 1;
        }
        target_rewrite.unpack(gdn, checkpoint_slot, nullptr, 0, ctx.stream);
        disk.cancel_restore();
        disk.release(restore_match.entry_id);
        dest.release();
        return 0;
    };

    gdn.zero_slot(2, ctx.stream);
    gdn.zero_slot(3, ctx.stream);
    ctx.synchronize_all();
    if (const int rc = restore_one(*match, ninfer::PrefixReusePath::AppendAtFrontier, 4, 2, 3,
                                   "append restore hung");
        rc != 0) {
        alloc.release();
        return rc;
    }
    ctx.synchronize_all();
    std::vector<unsigned char> conv_got(frontier_conv.size());
    std::vector<unsigned char> rec_got(frontier_rec.size());
    gdn.pack_slot_to_host(2, conv_got.data(), rec_got.data(), ctx.stream);
    ctx.synchronize_all();
    if (conv_got != frontier_conv || rec_got != frontier_rec) {
        alloc.release();
        return fail("append restore skipped required frontier GDN");
    }
    gdn.pack_slot_to_host(3, conv_got.data(), rec_got.data(), ctx.stream);
    ctx.synchronize_all();
    if (conv_got != rewrite_conv || rec_got != rewrite_rec) {
        alloc.release();
        return fail("append restore did not unpack rewrite GDN");
    }

    // A request that drops the rewrite checkpoint never reads the entry's rewrite set.
    std::vector<unsigned char> unread_conv(frontier_conv.size(), 0xce);
    std::vector<unsigned char> unread_rec(frontier_rec.size(), 0xcf);
    gdn.zero_slot(2, ctx.stream);
    gdn.unpack_slot_from_host(3, unread_conv.data(), unread_rec.data(), ctx.stream);
    ctx.synchronize_all();
    if (const int rc = restore_one(*match, ninfer::PrefixReusePath::AppendAtFrontier, 4, 2, 3,
                                   "drop restore hung", false);
        rc != 0) {
        alloc.release();
        return rc;
    }
    ctx.synchronize_all();
    gdn.pack_slot_to_host(2, conv_got.data(), rec_got.data(), ctx.stream);
    ctx.synchronize_all();
    if (conv_got != frontier_conv || rec_got != frontier_rec) {
        alloc.release();
        return fail("drop restore skipped required frontier GDN");
    }
    gdn.pack_slot_to_host(3, conv_got.data(), rec_got.data(), ctx.stream);
    ctx.synchronize_all();
    if (conv_got != unread_conv || rec_got != unread_rec) {
        alloc.release();
        return fail("drop restore unpacked the dropped rewrite GDN");
    }

    std::vector<unsigned char> poison_conv(frontier_conv.size(), 0xcc);
    std::vector<unsigned char> poison_rec(frontier_rec.size(), 0xcd);
    gdn.unpack_slot_from_host(2, poison_conv.data(), poison_rec.data(), ctx.stream);
    gdn.zero_slot(3, ctx.stream);
    ctx.synchronize_all();
    if (const int rc = restore_one(*match, ninfer::PrefixReusePath::RestoreTurnCheckpoint, 2, 2, 3,
                                   "rewrite restore hung");
        rc != 0) {
        alloc.release();
        return rc;
    }
    ctx.synchronize_all();
    gdn.pack_slot_to_host(2, conv_got.data(), rec_got.data(), ctx.stream);
    ctx.synchronize_all();
    if (conv_got != poison_conv || rec_got != poison_rec) {
        alloc.release();
        return fail("rewrite restore unpacked wasted frontier GDN into current");
    }
    gdn.pack_slot_to_host(3, conv_got.data(), rec_got.data(), ctx.stream);
    ctx.synchronize_all();
    if (conv_got != rewrite_conv || rec_got != rewrite_rec) {
        alloc.release();
        return fail("rewrite restore did not unpack rewrite GDN into checkpoint slot");
    }

    auto response_capture_prompt = text_prompt({6, 6, 6, 6});
    auto response_retained       = response_capture_prompt;
    response_retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity response_identity;
    auto response_source =
        make_source(response_retained, response_identity, alloc, pool, ctx.copy_stream, 4);
    response_source.gdn              = &gdn;
    response_source.gdn_current_slot = 0;
    response_source.rewrite_state    = source_rewrite.source();
    response_source.rewrite_valid    = true;
    response_source.rewrite_kind     = q36::RewriteCheckpointKind::ResponseReplay;
    response_source.rewrite_frontier = 2;
    response_source.hash_c_valid     = true;
    response_source.hash_c =
        q36::detail::prefix_hash_at(response_retained.token_ids, response_identity, 2);
    ninfer::runtime::kv_tiers::RamLadderHead response_ladder;
    response_ladder.frontier = 1;
    response_ladder.hash =
        q36::detail::prefix_hash_at(response_retained.token_ids, response_identity, 1);
    response_ladder.kind            = ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder;
    response_ladder.conv            = frontier_conv.data();
    response_ladder.conv_bytes      = frontier_conv.size();
    response_ladder.recurrent       = frontier_rec.data();
    response_ladder.recurrent_bytes = frontier_rec.size();
    response_source.ladder_heads    = {response_ladder};
    const auto response_ram         = capture_or_evict(ram, response_source);
    if (!response_ram) {
        alloc.release();
        return fail("response-checkpoint capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    disk.note_ram_resident(*response_ram, 0);
    if (!disk.emergency_spill_ram(*response_ram)) {
        alloc.release();
        return fail("response-checkpoint spill failed");
    }
    const auto response_prompt = text_prompt({6, 6, 7, 7});
    const auto response_match  = disk.plan_match(q36::detail::prefix_query(
        response_prompt, q36::detail::prefix_hash_chain(response_prompt)));
    if (!response_match ||
        response_match->reuse != ninfer::PrefixReusePath::RestoreResponseCheckpoint) {
        alloc.release();
        return fail("response checkpoint did not plan the exact reuse path");
    }
    gdn.unpack_slot_from_host(2, poison_conv.data(), poison_rec.data(), ctx.stream);
    gdn.zero_slot(3, ctx.stream);
    ctx.synchronize_all();
    if (const int rc =
            restore_one(*response_match, ninfer::PrefixReusePath::RestoreResponseCheckpoint, 2, 2,
                        3, "response-checkpoint restore hung");
        rc != 0) {
        alloc.release();
        return rc;
    }
    ctx.synchronize_all();
    gdn.pack_slot_to_host(2, conv_got.data(), rec_got.data(), ctx.stream);
    ctx.synchronize_all();
    if (conv_got != poison_conv || rec_got != poison_rec) {
        alloc.release();
        return fail("response restore unpacked wasted frontier GDN into current");
    }
    gdn.pack_slot_to_host(3, conv_got.data(), rec_got.data(), ctx.stream);
    ctx.synchronize_all();
    if (conv_got != rewrite_conv || rec_got != rewrite_rec) {
        alloc.release();
        return fail("response restore did not unpack rewrite GDN into checkpoint slot");
    }
    alloc.release();
    return 0;
}

int test_pinned_state_h2d_matches_heap(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("pin-state");
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 2,
                                                               .conv_channels  = 4,
                                                               .conv_width     = 2,
                                                               .value_heads    = 1,
                                                               .value_head_dim = 4,
                                                               .key_head_dim   = 2,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);
    ninfer::LayoutBuilder cyclic_builder;
    const auto cyclic_layout = ninfer::plan_cyclic_kv_cache(cyclic_builder, 2, 32, 2, 8, 3);
    ninfer::DeviceArena cyclic_arena(cyclic_builder.finish(256));
    ninfer::CyclicKVCache cyclic({cyclic_arena.base(), cyclic_arena.capacity()}, cyclic_layout);
    ninfer::LayoutBuilder rewrite_cyclic_builder;
    const auto rewrite_cyclic_layout =
        ninfer::plan_cyclic_kv_cache(rewrite_cyclic_builder, 2, 32, 2, 8, 3);
    ninfer::DeviceArena rewrite_cyclic_arena(rewrite_cyclic_builder.finish(256));
    ninfer::CyclicKVCache rewrite_cyclic(
        {rewrite_cyclic_arena.base(), rewrite_cyclic_arena.capacity()}, rewrite_cyclic_layout);
    std::vector<unsigned char> frontier_conv(gdn.conv_host_image_bytes(), 0xa1);
    std::vector<unsigned char> frontier_rec(gdn.recurrent_host_image_bytes(), 0xa2);
    std::vector<unsigned char> rewrite_conv(gdn.conv_host_image_bytes(), 0xb1);
    std::vector<unsigned char> rewrite_rec(gdn.recurrent_host_image_bytes(), 0xb2);
    gdn.unpack_slot_from_host(0, frontier_conv.data(), frontier_rec.data(), ctx.stream);
    gdn.unpack_slot_from_host(1, rewrite_conv.data(), rewrite_rec.data(), ctx.stream);
    std::vector<unsigned char> cyclic_cur(cyclic.lane_host_bytes(), 0xa4);
    std::vector<unsigned char> cyclic_rw(cyclic.lane_host_bytes(), 0xb4);
    cyclic.copy_lane_from_host(cyclic_cur.data(), 0, ctx.stream);
    rewrite_cyclic.copy_lane_from_host(cyclic_rw.data(), 0, ctx.stream);
    ninfer::DeviceBuffer hid(4096);
    hid.fill(0xa3);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {4096});
    ninfer::DeviceBuffer hid_rw(4096);
    hid_rw.fill(0xb3);
    ninfer::Tensor hidden_rw(hid_rw.p, ninfer::DType::U8, {4096});
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto prompt   = text_prompt({5, 5, 5, 5});
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source             = make_source(retained, identity, alloc, pool, ctx.copy_stream, 4);
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    const auto source_rewrite =
        ninfer::test::RewriteStateHostImage::packed(gdn, 1, &rewrite_cyclic, 0, ctx.stream);
    source.rewrite_state             = source_rewrite.source();
    source.tail_hidden               = &hidden;
    source.rewrite_checkpoint_hidden = &hidden_rw;
    source.rewrite_valid             = true;
    source.rewrite_kind              = q36::RewriteCheckpointKind::TurnClosure;
    source.rewrite_frontier          = 2;
    source.hash_c_valid              = true;
    source.hash_c                    = q36::detail::prefix_hash_at(retained.token_ids, identity, 2);
    source.dflash_local              = &cyclic;
    source.dflash_lane               = 0;
    ctx.synchronize_all();
    auto id = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("pin-state capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::DFlash,
                                   32ULL << 20, 4096, ninfer::KvDiskCompress::Off, &gdn, &cyclic);
    cfg.hidden_bytes = 4096;
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("pin-state spill failed");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("pin-state match failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier, 4,
                    ninfer::PrefixReusePath::AppendAtFrontier)) {
        alloc.release();
        return fail("pin-state claim failed");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    gdn.zero_slot(2, ctx.stream);
    gdn.zero_slot(3, ctx.stream);
    ninfer::DeviceBuffer hid_out(4096);
    hid_out.fill(0x00);
    ninfer::Tensor hidden_out(hid_out.p, ninfer::DType::U8, {4096});
    ninfer::DeviceBuffer hid_out_rw(4096);
    hid_out_rw.fill(0x00);
    ninfer::Tensor hidden_out_rw(hid_out_rw.p, ninfer::DType::U8, {4096});
    std::vector<unsigned char> cyclic_zero(cyclic.lane_host_bytes(), 0);
    cyclic.copy_lane_from_host(cyclic_zero.data(), 0, ctx.stream);
    rewrite_cyclic.copy_lane_from_host(cyclic_zero.data(), 0, ctx.stream);
    ctx.synchronize_all();
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text             = &dest;
    target.text_pool        = &pool;
    target.text_dst_pages   = 1;
    target.gdn              = &gdn;
    target.gdn_current_slot = 2;
    auto target_rewrite     = ninfer::test::RewriteStateHostImage::sized(gdn, &rewrite_cyclic);
    target.rewrite_state    = target_rewrite.target();
    target.tail_hidden      = &hidden_out;
    target.rewrite_checkpoint_hidden = &hidden_out_rw;
    target.dflash_local              = &cyclic;
    target.dflash_lane               = 0;
    target.reuse                     = ninfer::PrefixReusePath::AppendAtFrontier;
    target.reuse_base                = 4;
    target.stream                    = ctx.copy_stream;
    disk.restore_device(match->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "pin-state restore hung"); rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "pin-state restore threw: " << e.what() << '\n';
        return 1;
    }
    ctx.synchronize_all();
    target_rewrite.unpack(gdn, 3, &rewrite_cyclic, 0, ctx.stream);
    std::vector<unsigned char> conv_got(frontier_conv.size());
    std::vector<unsigned char> rec_got(frontier_rec.size());
    gdn.pack_slot_to_host(2, conv_got.data(), rec_got.data(), ctx.stream);
    ctx.synchronize_all();
    if (conv_got != frontier_conv || rec_got != frontier_rec) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("pin-state current GDN did not match heap decode (conv/rec overlay?)");
    }
    gdn.pack_slot_to_host(3, conv_got.data(), rec_got.data(), ctx.stream);
    ctx.synchronize_all();
    if (conv_got != rewrite_conv || rec_got != rewrite_rec) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("pin-state rewrite GDN did not match heap decode");
    }
    std::vector<unsigned char> hid_got(4096);
    CUDA_CHECK(cudaMemcpy(hid_got.data(), hid_out.p, hid_got.size(), cudaMemcpyDeviceToHost));
    if (std::any_of(hid_got.begin(), hid_got.end(), [](unsigned char c) { return c != 0xa3; })) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("pin-state hidden did not match heap decode");
    }
    CUDA_CHECK(cudaMemcpy(hid_got.data(), hid_out_rw.p, hid_got.size(), cudaMemcpyDeviceToHost));
    if (std::any_of(hid_got.begin(), hid_got.end(), [](unsigned char c) { return c != 0xb3; })) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("pin-state rewrite hidden did not match heap decode");
    }
    std::vector<unsigned char> cyc_got(cyclic.lane_host_bytes());
    cyclic.copy_lane_to_host(0, cyc_got.data(), ctx.stream);
    ctx.synchronize_all();
    if (cyc_got != cyclic_cur) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("pin-state cyclic did not match heap decode");
    }
    rewrite_cyclic.copy_lane_to_host(0, cyc_got.data(), ctx.stream);
    ctx.synchronize_all();
    if (cyc_got != cyclic_rw) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("pin-state rewrite cyclic did not match heap decode");
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_c1_order_disk_b_ram_c(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("c1-api");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, alloc, 0xb0);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, {7, 7, 7, 7});
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("C=1 API spill of B failed");
    }
    const auto match_b = disk.plan_match(q36::detail::prefix_query(
        text_prompt({7, 7, 7, 7}), q36::detail::prefix_hash_chain(text_prompt({7, 7, 7, 7}))));
    if (!match_b) {
        alloc.release();
        return fail("C=1 API disk B match failed");
    }
    ram.claim(ram_b);
    ram.consume(ram_b);
    fill_logical_pages(pool, alloc, 0xc0);
    const auto ram_c = capture_tokens(ram, pool, alloc, ctx, {8, 8, 8, 8});
    disk.note_ram_resident(ram_c, 0);
    fill_logical_pages(pool, alloc, 0xd0);
    const auto ram_d = capture_tokens(ram, pool, alloc, ctx, {9, 9, 9, 9});
    disk.note_ram_resident(ram_d, 0);
    disk.request_idle_spill();
    disk.claim(match_b->entry_id);
    disk.prefetch_window(match_b->entry_id, 1, 0);
    if (!disk.emergency_spill_ram(ram_c)) {
        disk.release(match_b->entry_id);
        alloc.release();
        return fail("C=1 API emergency spill of C failed");
    }
    disk.cancel_idle_spill();
    const auto peek = oldest_unpinned(ram);
    if (!peek) {
        disk.release(match_b->entry_id);
        alloc.release();
        return fail("C=1 API peek was empty after cancel_idle_spill");
    }
    auto dest = pool.reserve(4);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match_b->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "C=1 API restore of B hung"); rc != 0) {
            disk.release(match_b->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "C=1 API restore threw: " << e.what() << '\n';
        return 1;
    }
    ctx.synchronize_all();
    const std::size_t page_bytes = ninfer::paged_kv_logical_page_bytes(pool);
    std::vector<unsigned char> got(page_bytes);
    ninfer::pack_paged_kv_logical_page_to_host(dest, pool, 0, got.data(), ctx.stream);
    ctx.synchronize_all();
    const bool looks_c =
        std::all_of(got.begin(), got.end(), [](unsigned char c) { return c == 0xc0; });
    if (looks_c) {
        disk.cancel_restore();
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        return fail("C=1 restore of B used C's KV payload");
    }
    disk.cancel_restore();
    disk.release(match_b->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_recapture_keeps_ladders(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("recap-ladders");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    ninfer::DeviceBuffer hid(64);
    hid.fill(0x11);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {64});
    source.tail_hidden = &hidden;
    std::vector<unsigned char> hidden_host(64, 0x11);
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier     = 3;
    rollback.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 3);
    rollback.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.hidden       = hidden_host.data();
    rollback.hidden_bytes = 64;
    ninfer::runtime::kv_tiers::RamLadderHead l1 = rollback;
    l1.frontier                                 = 6;
    l1.hash = q36::detail::prefix_hash_at(retained.token_ids, identity, 6);
    l1.kind = ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder;
    ninfer::runtime::kv_tiers::RamLadderHead l2 = l1;
    l2.frontier                                 = 5;
    l2.hash             = q36::detail::prefix_hash_at(retained.token_ids, identity, 5);
    source.ladder_heads = {rollback, l1, l2};
    auto id             = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("recapture-ladder capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("recapture-ladder spill failed");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("recapture-ladder match failed");
    }
    auto host = disk.load_host(match->entry_id);
    if (!host) {
        alloc.release();
        return fail("recapture-ladder load_host missed the live entry");
    }
    const auto images = decode_checkpoint_images(disk, *host, {.hidden = 64});
    if (!images) {
        alloc.release();
        return fail("recapture-ladder populate failed");
    }
    ram.claim(*id);
    ram.consume(*id);
    if (images->size() != 3) {
        alloc.release();
        return fail("recapture-ladder populate did not return rollback + two ladders");
    }
    std::vector<ninfer::runtime::kv_tiers::RamLadderHead> recap_heads;
    recap_heads.reserve(images->size());
    for (const auto& image : *images) {
        ninfer::runtime::kv_tiers::RamLadderHead head;
        head.frontier        = image.frontier;
        head.hash            = image.hash;
        head.kind            = image.kind;
        head.conv            = image.conv ? image.conv->data() : nullptr;
        head.recurrent       = image.recurrent ? image.recurrent->data() : nullptr;
        head.hidden          = image.hidden ? image.hidden->data() : nullptr;
        head.dflash          = image.dflash ? image.dflash->data() : nullptr;
        head.conv_bytes      = image.conv ? image.conv->size() : 0;
        head.recurrent_bytes = image.recurrent ? image.recurrent->size() : 0;
        head.hidden_bytes    = image.hidden ? image.hidden->size() : 0;
        head.dflash_bytes    = image.dflash ? image.dflash->size() : 0;
        recap_heads.push_back(head);
    }
    source.ladder_heads  = recap_heads;
    source.disk_entry_id = match->entry_id;
    auto recaptured      = capture_or_evict(ram, source);
    if (!recaptured) {
        alloc.release();
        return fail("recapture with ladder images failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    ram.set_disk_entry_id(*recaptured, match->entry_id);
    disk.note_ram_resident(*recaptured, match->entry_id);
    if (!disk.emergency_spill_ram(*recaptured)) {
        alloc.release();
        return fail("recapture-ladder second spill failed");
    }
    const auto meta = disk.test_load_meta(match->entry_id);
    if (meta.rollback.frontier != 3 || meta.ladders[0].frontier != 6 ||
        meta.ladders[1].frontier != 5 || meta.rollback.hidden_id == 0 ||
        meta.ladders[0].hidden_id == 0) {
        alloc.release();
        return fail("recapture spill lost rollback or ladder slots");
    }
    alloc.release();
    return 0;
}

int test_mixed_zstd_and_raw_hidden(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("mixed-codec");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    ninfer::DeviceBuffer hid_a(256);
    std::vector<unsigned char> seed_a(256, 0xaa);
    hid_a.copy_from_host(seed_a.data(), seed_a.size());
    ninfer::Tensor hidden_a(hid_a.p, ninfer::DType::U8, {256});
    ninfer::DeviceBuffer hid_b(256);
    std::vector<unsigned char> seed_b(256, 0xbb);
    hid_b.copy_from_host(seed_b.data(), seed_b.size());
    ninfer::Tensor hidden_b(hid_b.p, ninfer::DType::U8, {256});
    auto prompt_a   = text_prompt({1, 1, 1, 1});
    auto retained_a = prompt_a;
    retained_a.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity_a;
    auto source_a        = make_source(retained_a, identity_a, alloc, pool, ctx.copy_stream, 4);
    source_a.tail_hidden = &hidden_a;
    auto id_a            = capture_or_evict(ram, source_a);
    if (!id_a) {
        alloc.release();
        return fail("mixed-codec A capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    {
        const auto view = ram.host_kv(*id_a);
        const auto* hid = static_cast<const unsigned char*>(view.tail_hidden);
        if (view.hidden_bytes != 256 || hid == nullptr || hid[0] != 0xaa) {
            alloc.release();
            return fail("mixed-codec RAM capture of A did not store 0xaa hidden");
        }
    }
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   32ULL << 20, 4096, ninfer::KvDiskCompress::Zstd);
    cfg.hidden_bytes = 256;
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.note_ram_resident(*id_a, 0);
    if (!disk.emergency_spill_ram(*id_a)) {
        alloc.release();
        return fail("mixed-codec A spill failed");
    }
    auto prompt_b   = text_prompt({2, 2, 2, 2});
    auto retained_b = prompt_b;
    retained_b.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity_b;
    auto source_b        = make_source(retained_b, identity_b, alloc, pool, ctx.copy_stream, 4);
    source_b.tail_hidden = &hidden_b;
    auto id_b            = capture_or_evict(ram, source_b);
    if (!id_b) {
        alloc.release();
        return fail("mixed-codec B capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    disk.test_force_zstd_fail();
    disk.note_ram_resident(*id_b, 0);
    if (!disk.emergency_spill_ram(*id_b)) {
        alloc.release();
        return fail("mixed-codec B raw spill failed");
    }
    const auto match_a = disk.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    const auto match_b = disk.plan_match(
        q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
    if (!match_a || !match_b) {
        alloc.release();
        return fail("mixed-codec match failed");
    }
    auto restore_hidden = [&](std::uint64_t entry, unsigned char expect) -> int {
        ninfer::DeviceBuffer out(256);
        out.fill(0);
        ctx.synchronize_all();
        ninfer::Tensor tout(out.p, ninfer::DType::U8, {256});
        auto dest = pool.reserve(2);
        dest.materialize_pages(1, ctx.stream);
        ninfer::runtime::kv_tiers::DiskRestoreTarget target;
        target.text           = &dest;
        target.text_pool      = &pool;
        target.text_dst_pages = 1;
        target.tail_hidden    = &tout;
        target.stream         = ctx.copy_stream;
        disk.claim(entry);
        disk.restore_device(entry, target);
        try {
            if (const int rc = wait_restore_bounded(disk, ctx, "mixed-codec restore hung");
                rc != 0) {
                disk.release(entry);
                dest.release();
                return rc;
            }
        } catch (const std::exception& e) {
            disk.release(entry);
            dest.release();
            std::cerr << "mixed-codec restore threw: " << e.what() << '\n';
            return 1;
        }
        ctx.synchronize_all();
        std::vector<unsigned char> got(256);
        CUDA_CHECK(cudaMemcpy(got.data(), out.p, got.size(), cudaMemcpyDeviceToHost));
        disk.cancel_restore();
        disk.release(entry);
        dest.release();
        if (std::any_of(got.begin(), got.end(),
                        [expect](unsigned char c) { return c != expect; })) {
            std::cerr << "mixed-codec hidden mismatch expect=" << static_cast<int>(expect)
                      << " got=" << static_cast<int>(got[0]) << '\n';
            return fail("mixed-codec hidden mismatch");
        }
        return 0;
    };
    if (const int rc = restore_hidden(match_a->entry_id, 0xaa); rc != 0) {
        alloc.release();
        return rc;
    }
    if (const int rc = restore_hidden(match_b->entry_id, 0xbb); rc != 0) {
        alloc.release();
        return rc;
    }
    alloc.release();
    return 0;
}

int test_dflash_open_skips_missing_cyclic(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("dflash-skip");
    ninfer::LayoutBuilder cyclic_builder;
    const auto cyclic_layout = ninfer::plan_cyclic_kv_cache(cyclic_builder, 2, 32, 2, 8, 3);
    ninfer::DeviceArena cyclic_arena(cyclic_builder.finish(256));
    ninfer::CyclicKVCache cyclic({cyclic_arena.base(), cyclic_arena.capacity()}, cyclic_layout);
    std::vector<unsigned char> cyclic_state(cyclic.lane_host_bytes(), 0x5a);
    cyclic.copy_lane_from_host(cyclic_state.data(), 0, ctx.stream);
    ctx.synchronize_all();
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto prompt   = text_prompt({1, 2, 3, 4});
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source         = make_source(retained, identity, alloc, pool, ctx.copy_stream, 4);
    source.dflash_local = &cyclic;
    source.dflash_lane  = 0;
    auto id             = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("dflash-skip capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::DFlash,
                           32ULL << 20, 4096, ninfer::KvDiskCompress::Off, nullptr, &cyclic);
    std::uint64_t entry     = 0;
    std::uint64_t cyclic_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        disk.note_ram_resident(*id, 0);
        if (!disk.emergency_spill_ram(*id)) {
            alloc.release();
            return fail("dflash-skip spill failed");
        }
        const auto match = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match) {
            alloc.release();
            return fail("dflash-skip match failed");
        }
        entry     = match->entry_id;
        cyclic_id = disk.test_load_meta(entry).current_cyclic_id;
        if (cyclic_id == 0) {
            alloc.release();
            return fail("dflash-skip spill stored no cyclic object");
        }
    }
    const auto meta_path = dir.path / "entries" / std::to_string(entry) / "meta.bin";
    auto bytes           = [&] {
        std::ifstream in(meta_path, std::ios::binary);
        return std::vector<unsigned char>((std::istreambuf_iterator<char>(in)),
                                          std::istreambuf_iterator<char>());
    }();
    constexpr std::size_t kGdnOffset    = 100;
    constexpr std::size_t kCyclicOffset = 116;
    if (bytes.size() < kCyclicOffset + 8) {
        alloc.release();
        return fail("dflash-skip meta.bin too small to patch");
    }
    std::uint64_t stored_cyclic = 0;
    std::memcpy(&stored_cyclic, bytes.data() + kCyclicOffset, 8);
    if (stored_cyclic != cyclic_id) {
        alloc.release();
        return fail("dflash-skip current_cyclic_id is not at meta offset 116");
    }
    std::memset(bytes.data() + kCyclicOffset, 0, 8);
    std::uint64_t gdn_id = 0;
    std::memcpy(&gdn_id, bytes.data() + kGdnOffset, 8);
    if (gdn_id == 0) {
        gdn_id = 1;
        std::memcpy(bytes.data() + kGdnOffset, &gdn_id, 8);
    }
    {
        std::ofstream out(meta_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (reopened.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
        alloc.release();
        return fail("missing cyclic_id remained hittable");
    }
    if (reopened.snapshot().drops == 0) {
        alloc.release();
        return fail("missing cyclic_id did not increment drops");
    }
    alloc.release();
    return 0;
}

// Cancellation retains MTP through F-1; exact-hit sampling bridges it through F.
// Refresh must persist that newly valid tail, including a newly required page.
int test_mtp_refresh_grows_valid_tail(ninfer::DeviceContext& ctx) {
    int failures = 0;
    enum class TailChange { GrowValidity, Resample, Unchanged };
    for (const std::uint32_t frontier : {64U, 65U}) {
        for (const TailChange change :
             {TailChange::GrowValidity, TailChange::Resample, TailChange::Unchanged}) {
            failures += [&]() -> int {
                auto plan = plan_paged_cache(8, 8, 2, {{ninfer::DType::I8, 64, 2}});
                ninfer::DeviceArena text_arena(plan.bytes), backend_arena(plan.bytes);
                ninfer::PagedKVPool text({text_arena.base(), text_arena.capacity()}, plan.layout);
                ninfer::PagedKVPool backend({backend_arena.base(), backend_arena.capacity()},
                                            plan.layout);
                auto text_alloc = text.reserve(2), backend_alloc = backend.reserve(2);
                text_alloc.materialize_pages(2, ctx.stream);
                backend_alloc.materialize_pages(2, ctx.stream);
                fill_logical_pages(text, text_alloc, 1);
                fill_logical_pages(backend, backend_alloc, 2);
                TmpDir dir("mtp-refresh-tail");
                ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
                auto prompt   = text_prompt(std::vector<ninfer::TokenId>(frontier, 42));
                auto retained = prompt;
                retained.token_ids.push_back(0);
                q36::detail::ResidentPrefixIdentity identity;
                auto source =
                    make_source(retained, identity, text_alloc, text, ctx.copy_stream, frontier);
                source.mtp_kv_valid = change == TailChange::GrowValidity ? frontier - 1 : frontier;
                source.backend      = &backend_alloc;
                source.backend_pool = &backend;
                auto cfg = disk_config(dir.path, ram, text, &backend,
                                       ninfer::SpeculativeBackend::Mtp, 64ULL << 20, 4096);
                std::uint64_t ticket = 0;
                std::vector<std::uint8_t> expected(ninfer::paged_kv_logical_page_bytes(backend));
                const std::uint32_t tail_page = (frontier - 1) / 64;
                {
                    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
                    auto first = capture_or_evict(ram, source);
                    if (!first) { return fail("MTP tail parent capture failed"); }
                    ram.wait_pending_copies();
                    disk.note_ram_resident(*first, 0);
                    if (!disk.emergency_spill_ram(*first)) {
                        return fail("MTP tail parent spill failed");
                    }
                    ticket                  = ram.load_host(*first).disk_entry_id;
                    const auto parent_pages = disk.test_backend_page_ids(ticket);
                    // Only the tail page changes; earlier complete pages stay identical.
                    std::vector<std::uint8_t> tail(expected.size());
                    ninfer::pack_paged_kv_logical_page_to_host(backend_alloc, backend, tail_page,
                                                               tail.data(), ctx.stream);
                    ctx.synchronize_all();
                    // One represented I8 value in the bridge token, first head.
                    if (change != TailChange::Unchanged) {
                        tail[static_cast<std::size_t>((frontier - 1) % 64) * 64] ^= 0x5a;
                    }
                    if (change == TailChange::Resample) { retained.token_ids.back() = 1; }
                    ninfer::unpack_paged_kv_logical_page_from_host(
                        backend_alloc, backend, tail.data(), tail_page, ctx.stream);
                    ctx.synchronize_all();
                    ninfer::pack_paged_kv_logical_page_to_host(backend_alloc, backend, tail_page,
                                                               expected.data(), ctx.stream);
                    ctx.synchronize_all();
                    source.mtp_kv_valid  = frontier;
                    source.disk_entry_id = ticket;
                    auto second          = capture_or_evict(ram, source);
                    if (!second) { return fail("MTP tail refreshed capture failed"); }
                    ram.wait_pending_copies();
                    disk.note_ram_resident(*second, ticket);
                    if (!disk.emergency_spill_ram(*second)) {
                        return fail("MTP tail Refresh failed");
                    }
                    if (change == TailChange::Unchanged &&
                        disk.test_backend_page_ids(ticket) != parent_pages) {
                        return fail("MTP unchanged Refresh rewrote proven backend pages");
                    }
                }
                ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
                auto match = reopened.plan_match(
                    q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
                if (!match) { return fail("MTP tail Refresh disappeared after reopen"); }
                if (!reopened.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
                    return fail("MTP tail Refresh claim failed");
                }
                auto text_out = text.reserve(2), backend_out = backend.reserve(2);
                text_out.materialize_pages(2, ctx.stream);
                backend_out.materialize_pages(2, ctx.stream);
                ninfer::runtime::kv_tiers::DiskRestoreTarget target;
                target.text              = &text_out;
                target.text_pool         = &text;
                target.text_dst_pages    = ninfer::pages_for_tokens(frontier);
                target.backend           = &backend_out;
                target.backend_pool      = &backend;
                target.backend_dst_pages = ninfer::pages_for_tokens(frontier);
                target.stream            = ctx.copy_stream;
                reopened.restore_device(match->entry_id, target);
                if (wait_restore_bounded(reopened, ctx, "MTP tail Refresh restore hung")) {
                    return 1;
                }
                std::vector<std::uint8_t> actual(expected.size());
                ninfer::pack_paged_kv_logical_page_to_host(backend_out, backend, tail_page,
                                                           actual.data(), ctx.stream);
                ctx.synchronize_all();
                reopened.cancel_restore();
                reopened.release(match->entry_id);
                text_out.release();
                backend_out.release();
                text_alloc.release();
                backend_alloc.release();
                if (actual != expected) {
                    return fail("MTP tail Refresh restored stale backend bytes");
                }
                return 0;
            }();
        }
    }
    return failures;
}

int test_mtp_backend_cow_and_dflash2(ninfer::DeviceContext& ctx) {
    auto text_plan = plan_paged_cache(8, 8, 2, {{ninfer::DType::I8, 64, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    auto backend_plan = plan_paged_cache(8, 8, 2, {{ninfer::DType::I8, 64, 2}});
    ninfer::DeviceArena backend_arena(backend_plan.bytes);
    ninfer::PagedKVPool backend({backend_arena.base(), backend_arena.capacity()},
                                backend_plan.layout);
    auto text_alloc    = text.reserve(4);
    auto backend_alloc = backend.reserve(4);
    text_alloc.materialize_pages(3, ctx.stream);
    backend_alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(text, text_alloc, 1);
    fill_logical_pages(backend, backend_alloc, 2);
    TmpDir dir("mtp-cow");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    std::vector<ninfer::TokenId> t65(65, 42);
    auto prompt   = text_prompt(t65);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source         = make_source(retained, identity, text_alloc, text, ctx.copy_stream, 65);
    source.mtp_kv_valid = 64;
    source.backend      = &backend_alloc;
    source.backend_pool = &backend;
    auto id             = capture_or_evict(ram, source);
    if (!id) {
        text_alloc.release();
        backend_alloc.release();
        return fail("MTP F=65 capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, text, &backend, ninfer::SpeculativeBackend::Mtp,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        text_alloc.release();
        backend_alloc.release();
        return fail("MTP F=65 spill failed");
    }
    const auto match65 =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match65) {
        text_alloc.release();
        backend_alloc.release();
        return fail("MTP F=65 match failed");
    }
    const auto back_a = disk.test_backend_page_ids(match65->entry_id);
    if (back_a.size() != 1) {
        text_alloc.release();
        backend_alloc.release();
        return fail("MTP F=65 did not store one backend page");
    }
    std::vector<ninfer::TokenId> t129 = t65;
    t129.push_back(0);
    t129.resize(129, 42);
    auto prompt129   = text_prompt(t129);
    auto retained129 = prompt129;
    retained129.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity129;
    auto source129 = make_source(retained129, identity129, text_alloc, text, ctx.copy_stream, 129);
    source129.mtp_kv_valid = 128;
    source129.backend      = &backend_alloc;
    source129.backend_pool = &backend;
    auto id129             = capture_or_evict(ram, source129);
    if (!id129) {
        text_alloc.release();
        backend_alloc.release();
        return fail("MTP F=129 capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    ram.set_disk_entry_id(*id129, match65->entry_id);
    disk.note_ram_resident(*id129, match65->entry_id);
    if (!disk.emergency_spill_ram(*id129)) {
        text_alloc.release();
        backend_alloc.release();
        return fail("MTP F=129 extend failed");
    }
    const auto back_b = disk.test_backend_page_ids(match65->entry_id);
    if (back_b.size() != 2 || back_b[0] != back_a[0] || back_b[1] == back_a[0]) {
        text_alloc.release();
        backend_alloc.release();
        return fail("MTP aligned extend cloned or dropped backend page 0");
    }
    text_alloc.release();
    backend_alloc.release();

    TmpDir dir2("dflash2");
    ninfer::runtime::kv_tiers::KVRamCache ram2(32ULL << 20);
    auto text_alloc2 = text.reserve(4);
    text_alloc2.materialize_pages(3, ctx.stream);
    auto cfg2 = disk_config(dir2.path, ram2, text, nullptr, ninfer::SpeculativeBackend::DFlash,
                            32ULL << 20, 4096);
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk2(cfg2);
        std::vector<ninfer::TokenId> aligned(64, 3);
        const auto ram_a = capture_tokens(ram2, text, text_alloc2, ctx, aligned);
        disk2.note_ram_resident(ram_a, 0);
        if (!disk2.emergency_spill_ram(ram_a)) {
            text_alloc2.release();
            return fail("DFlash2 create spill failed");
        }
        const auto match = disk2.plan_match(q36::detail::prefix_query(
            text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
        if (!match || !disk2.test_backend_page_ids(match->entry_id).empty()) {
            text_alloc2.release();
            return fail("DFlash2 stored backend pages");
        }
        std::vector<ninfer::TokenId> ext = aligned;
        ext.resize(128, 4);
        const auto ram_e = capture_tokens(ram2, text, text_alloc2, ctx, ext);
        ram2.set_disk_entry_id(ram_e, match->entry_id);
        disk2.note_ram_resident(ram_e, match->entry_id);
        if (!disk2.emergency_spill_ram(ram_e)) {
            text_alloc2.release();
            return fail("DFlash2 extend spill failed");
        }
        if (!disk2.test_backend_page_ids(match->entry_id).empty()) {
            text_alloc2.release();
            return fail("DFlash2 extend grew a backend pool");
        }
        const auto live_match = disk2.plan_match(q36::detail::prefix_query(
            text_prompt(ext), q36::detail::prefix_hash_chain(text_prompt(ext))));
        if (!live_match) {
            text_alloc2.release();
            return fail("DFlash2 extend did not stay hittable");
        }
        disk2.claim(live_match->entry_id, live_match->hash_f, live_match->execution_frontier);
        {
            auto dest = text.reserve(4);
            dest.materialize_pages(2, ctx.stream);
            ninfer::runtime::kv_tiers::DiskRestoreTarget target;
            target.text              = &dest;
            target.text_pool         = &text;
            target.text_dst_pages    = 2;
            target.backend_dst_pages = 0;
            target.stream            = ctx.copy_stream;
            disk2.restore_device(live_match->entry_id, target);
            try {
                if (const int rc = wait_restore_bounded(disk2, ctx, "DFlash2 restore hung");
                    rc != 0) {
                    disk2.release(live_match->entry_id);
                    dest.release();
                    text_alloc2.release();
                    return rc;
                }
            } catch (const std::exception& e) {
                disk2.release(live_match->entry_id);
                dest.release();
                text_alloc2.release();
                std::cerr << "DFlash2 restore threw: " << e.what() << '\n';
                return 1;
            }
            disk2.release(live_match->entry_id);
            dest.release();
        }
        disk2.wait_idle_and_fsync();
    }
    {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg2);
        std::vector<ninfer::TokenId> ext(64, 3);
        ext.resize(128, 4);
        const auto hit = reopened.plan_match(q36::detail::prefix_query(
            text_prompt(ext), q36::detail::prefix_hash_chain(text_prompt(ext))));
        if (!hit) {
            text_alloc2.release();
            return fail("DFlash2 reopen dropped the entry");
        }
        if (!reopened.test_backend_page_ids(hit->entry_id).empty()) {
            text_alloc2.release();
            return fail("DFlash2 reopen invented backend pages");
        }
    }
    text_alloc2.release();
    return 0;
}

int test_branch_share_point_l(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("branch-l");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> parent(128, 7);
    const auto ram_p = capture_tokens(ram, pool, alloc, ctx, parent);
    disk.note_ram_resident(ram_p, 0);
    if (!disk.emergency_spill_ram(ram_p)) {
        alloc.release();
        return fail("branch-L parent spill failed");
    }
    const auto match_p = disk.plan_match(q36::detail::prefix_query(
        text_prompt(parent), q36::detail::prefix_hash_chain(text_prompt(parent))));
    if (!match_p) {
        alloc.release();
        return fail("branch-L parent match failed");
    }
    const auto pages_p = disk.test_main_page_ids(match_p->entry_id);
    std::vector<ninfer::TokenId> child(parent.begin(), parent.begin() + 64);
    child.push_back(99);
    child.resize(70, 11);
    const auto ram_c = capture_tokens(ram, pool, alloc, ctx, child);
    ram.set_disk_entry_id(ram_c, match_p->entry_id);
    disk.note_ram_resident(ram_c, match_p->entry_id);
    if (!disk.emergency_spill_ram(ram_c)) {
        alloc.release();
        return fail("branch-L child spill failed");
    }
    const auto match_c = disk.plan_match(q36::detail::prefix_query(
        text_prompt(child), q36::detail::prefix_hash_chain(text_prompt(child))));
    if (!match_c || match_c->entry_id == match_p->entry_id) {
        alloc.release();
        return fail("branch-L did not create a child");
    }
    const auto pages_c = disk.test_main_page_ids(match_c->entry_id);
    if (pages_c.size() != 2 || pages_c[0] != pages_p[0] || pages_c[1] == pages_p[1]) {
        alloc.release();
        return fail("branch-L did not share page 0 at L=64");
    }
    if (disk.test_main_page_ids(match_p->entry_id) != pages_p) {
        alloc.release();
        return fail("branch-L mutated the parent page list");
    }
    alloc.release();
    return 0;
}

int test_fingerprint_and_location_file(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("fp-file");
    ninfer::runtime::kv_tiers::KVRamCache ram(8ULL << 20);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           16ULL << 20, 4096);
    { ninfer::runtime::kv_tiers::KVDiskCache first(cfg); }
    cfg.fingerprint.weights_id = "other-weights";
    bool threw                 = false;
    try {
        ninfer::runtime::kv_tiers::KVDiskCache mismatch(cfg);
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("weights_id") != std::string::npos;
    }
    if (!threw) { return fail("fingerprint mismatch did not name weights_id"); }
    const auto file_path = dir.path / "not-a-dir";
    {
        std::ofstream out(file_path);
        out << "x";
    }
    ninfer::runtime::kv_tiers::DiskOpenConfig file_cfg = cfg;
    file_cfg.fingerprint.weights_id                    = "nvfp4";
    file_cfg.location                                  = file_path;
    threw                                              = false;
    try {
        ninfer::runtime::kv_tiers::KVDiskCache file_disk(file_cfg);
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("directory") != std::string::npos;
    }
    if (!threw) { return fail("file location did not fail construction"); }
    const auto rejects_disk_options = [](std::size_t ram_bytes, std::size_t disk_bytes) {
        try {
            ninfer::validate_kv_disk_options(ram_bytes, disk_bytes, "p");
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    if (!rejects_disk_options(0, 1)) { return fail("disk without RAM did not throw"); }
    if (!rejects_disk_options(1, 0)) { return fail("location without capacity did not throw"); }
    (void)ctx;
    return 0;
}

int test_restore_second_entry_without_cancel(ninfer::DeviceContext& ctx,
                                             ninfer::PagedKVPool& pool) {
    TmpDir dir("restore-b2");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    fill_logical_pages(pool, alloc, 21);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens_b(192, 13);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, tokens_b);
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("B2 spill of B failed");
    }
    fill_logical_pages(pool, alloc, 99);
    ctx.synchronize_all();
    std::vector<ninfer::TokenId> tokens_d(192, 17);
    const auto ram_d = capture_tokens(ram, pool, alloc, ctx, tokens_d);
    disk.note_ram_resident(ram_d, 0);
    if (!disk.emergency_spill_ram(ram_d)) {
        alloc.release();
        return fail("B2 spill of D failed");
    }
    const auto match_b = disk.plan_match(q36::detail::prefix_query(
        text_prompt(tokens_b), q36::detail::prefix_hash_chain(text_prompt(tokens_b))));
    const auto match_d = disk.plan_match(q36::detail::prefix_query(
        text_prompt(tokens_d), q36::detail::prefix_hash_chain(text_prompt(tokens_d))));
    if (!match_b || !match_d || match_b->entry_id == match_d->entry_id) {
        alloc.release();
        return fail("B2 did not produce two disk entries");
    }
    disk.claim(match_b->entry_id);
    disk.prefetch_window(match_b->entry_id, 3, 0);
    auto dest = pool.reserve(4);
    dest.materialize_pages(3, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 3;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match_b->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "B2 restore of B hung"); rc != 0) {
            disk.release(match_b->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "B2 restore of B threw: " << e.what() << '\n';
        return 1;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    try {
        disk.pump_restore(ctx.copy_stream);
    } catch (const std::exception& e) {
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "pump after successful restore threw: " << e.what() << '\n';
        return 1;
    }
    disk.release(match_b->entry_id);
    disk.claim(match_d->entry_id);
    disk.restore_device(match_d->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "B2 restore of D hung"); rc != 0) {
            disk.release(match_d->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.release(match_d->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "B2 restore of D threw: " << e.what() << '\n';
        return 1;
    }
    ctx.synchronize_all();
    const std::size_t page_bytes = ninfer::paged_kv_logical_page_bytes(pool);
    std::vector<unsigned char> src(page_bytes);
    std::vector<unsigned char> got(page_bytes);
    ninfer::pack_paged_kv_logical_page_to_host(alloc, pool, 0, src.data(), ctx.stream);
    ninfer::pack_paged_kv_logical_page_to_host(dest, pool, 0, got.data(), ctx.stream);
    ctx.synchronize_all();
    if (src != got) {
        disk.release(match_d->entry_id);
        dest.release();
        alloc.release();
        return fail("second restore reused the previous entry's window pages");
    }
    disk.release(match_d->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_cancel_restore_then_restore_other(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("cancel-h2d");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    fill_logical_pages(pool, alloc, 21);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens_b(192, 13);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, tokens_b);
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("cancel-h2d spill of B failed");
    }
    fill_logical_pages(pool, alloc, 99);
    ctx.synchronize_all();
    std::vector<ninfer::TokenId> tokens_d(192, 17);
    const auto ram_d = capture_tokens(ram, pool, alloc, ctx, tokens_d);
    disk.note_ram_resident(ram_d, 0);
    if (!disk.emergency_spill_ram(ram_d)) {
        alloc.release();
        return fail("cancel-h2d spill of D failed");
    }
    const auto match_b = disk.plan_match(q36::detail::prefix_query(
        text_prompt(tokens_b), q36::detail::prefix_hash_chain(text_prompt(tokens_b))));
    const auto match_d = disk.plan_match(q36::detail::prefix_query(
        text_prompt(tokens_d), q36::detail::prefix_hash_chain(text_prompt(tokens_d))));
    if (!match_b || !match_d || match_b->entry_id == match_d->entry_id) {
        alloc.release();
        return fail("cancel-h2d did not produce two disk entries");
    }
    disk.claim(match_b->entry_id);
    auto dest = pool.reserve(4);
    dest.materialize_pages(3, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 3;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match_b->entry_id, target);
    disk.pump_restore(ctx.copy_stream);
    disk.pump_restore(ctx.copy_stream);
    disk.cancel_restore();
    disk.release(match_b->entry_id);
    disk.claim(match_d->entry_id);
    disk.restore_device(match_d->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "cancel-h2d restore of D hung");
            rc != 0) {
            disk.release(match_d->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.release(match_d->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "cancel-h2d restore of D threw: " << e.what() << '\n';
        return 1;
    }
    ctx.synchronize_all();
    const std::size_t page_bytes = ninfer::paged_kv_logical_page_bytes(pool);
    std::vector<unsigned char> src(page_bytes);
    std::vector<unsigned char> got(page_bytes);
    ninfer::pack_paged_kv_logical_page_to_host(alloc, pool, 0, src.data(), ctx.stream);
    ninfer::pack_paged_kv_logical_page_to_host(dest, pool, 0, got.data(), ctx.stream);
    ctx.synchronize_all();
    if (src != got) {
        disk.release(match_d->entry_id);
        dest.release();
        alloc.release();
        return fail("cancel-h2d restore mixed the cancelled window into D");
    }
    disk.release(match_d->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_impossible_spill_preserves_residents(ninfer::DeviceContext& ctx,
                                              ninfer::PagedKVPool& pool) {
    for (int mode = 0; mode < 3; ++mode) {
        TmpDir dir("impossible-spill");
        ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
        auto alloc = pool.reserve(4);
        alloc.materialize_pages(1, ctx.stream);
        fill_logical_pages(pool, alloc, 43);
        const std::vector<ninfer::TokenId> a(64, 17), b(64, 29);
        const auto ram_a = capture_tokens(ram, pool, alloc, ctx, a);
        const auto ram_b = capture_tokens(ram, pool, alloc, ctx, b);
        std::vector<unsigned char> expected(ninfer::paged_kv_logical_page_bytes(pool));
        ninfer::pack_paged_kv_logical_page_to_host(alloc, pool, 0, expected.data(),
                                                   ctx.copy_stream);
        ctx.synchronize_all();
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               32ULL << 20, 4096);
        std::uint64_t disk_a = 0;
        {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            disk.note_ram_resident(ram_a, 0);
            disk.note_ram_resident(ram_b, 0);
            if (!disk.emergency_spill_ram(ram_a) || !disk.emergency_spill_ram(ram_b)) {
                return fail("impossible-spill resident setup failed");
            }
            disk_a             = ram.disk_entry_id(ram_a);
            cfg.capacity_bytes = disk.snapshot().used_bytes;
            disk.wait_idle_and_fsync();
        }
        // Create an oversized entry, extend a protected parent, or attempt a
        // fitting entry while another claim makes the remaining capacity too small.
        const std::uint32_t pages = mode == 2 ? 2 : 3;
        alloc.materialize_pages(pages, ctx.stream);
        fill_logical_pages(pool, alloc, 61);
        std::vector<ninfer::TokenId> incoming(static_cast<std::size_t>(pages) * 64, 41);
        if (mode == 1) { std::copy(a.begin(), a.end(), incoming.begin()); }
        const auto ram_in = capture_tokens(ram, pool, alloc, ctx, incoming);
        {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            if (mode == 2 && !disk.claim(disk_a)) { return fail("capacity claim failed"); }
            disk.note_ram_resident(ram_in, mode == 1 ? disk_a : 0);
            const auto before = disk.snapshot();
            if (disk.emergency_spill_ram(ram_in)) {
                return fail("impossible disk spill unexpectedly succeeded");
            }
            if (mode == 2) { disk.release(disk_a); }
            const auto after = disk.snapshot();
            if (after.entry_count != before.entry_count || after.used_bytes != before.used_bytes ||
                after.evictions != before.evictions || ram.test_io_pins(ram_in) != 0) {
                std::cerr << "impossible-spill mode " << mode << '\n';
                return fail("impossible disk spill evicted useful residents or leaked a RAM pin");
            }
            disk.wait_idle_and_fsync();
        }
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        for (const auto& tokens : {a, b}) {
            const auto prompt = text_prompt(tokens);
            const auto match  = reopened.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
            if (!match || !reopened.claim(match->entry_id)) {
                return fail("rejected disk spill lost a durable resident on reopen");
            }
            auto dest = pool.reserve(1);
            dest.materialize_pages(1, ctx.copy_stream);
            ninfer::runtime::kv_tiers::DiskRestoreTarget target;
            target.text           = &dest;
            target.text_pool      = &pool;
            target.text_dst_pages = 1;
            target.stream         = ctx.copy_stream;
            const auto ticket     = reopened.restore_device(match->entry_id, target);
            if (wait_restore_bounded(reopened, ctx, "preserved disk resident restore hung")) {
                return 1;
            }
            std::vector<unsigned char> actual(expected.size());
            ninfer::pack_paged_kv_logical_page_to_host(dest, pool, 0, actual.data(),
                                                       ctx.copy_stream);
            ctx.synchronize_all();
            reopened.release_restore_ticket(ticket);
            reopened.consume(match->entry_id);
            if (actual != expected) { return fail("rejected spill changed resident KV bytes"); }
        }
    }
    return 0;
}

int test_refresh_does_not_exceed_capacity(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("refresh-cap");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(64, 4);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source = make_source(retained, identity, alloc, pool, ctx.copy_stream, 64);
    ninfer::DeviceBuffer hid(256);
    std::vector<unsigned char> seed(256, 0x11);
    hid.copy_from_host(seed.data(), seed.size());
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {256});
    source.tail_hidden = &hidden;
    auto id            = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("refresh-cap first capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   64ULL << 20, 4096);
    std::size_t used = 0;
    std::uint64_t entry = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        disk.note_ram_resident(*id, 0);
        if (!disk.emergency_spill_ram(*id)) {
            alloc.release();
            return fail("refresh-cap first spill failed");
        }
        const auto match = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match) {
            alloc.release();
            return fail("refresh-cap first match failed");
        }
        entry = match->entry_id;
        used  = disk.snapshot().used_bytes;
        if (used == 0) {
            alloc.release();
            return fail("refresh-cap first spill billed no unique bytes");
        }
        disk.wait_idle_and_fsync();
    }
    cfg.capacity_bytes = used;
    ram.claim(*id);
    ram.consume(*id);
    std::vector<unsigned char> hidden_host(256, 0x22);
    auto source2        = make_source(retained, identity, alloc, pool, ctx.copy_stream, 64);
    source2.tail_hidden = &hidden;
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier     = 3;
    rollback.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 3);
    rollback.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.hidden       = hidden_host.data();
    rollback.hidden_bytes = 256;
    ninfer::runtime::kv_tiers::RamLadderHead l1 = rollback;
    l1.frontier                                 = 4;
    l1.hash = q36::detail::prefix_hash_at(retained.token_ids, identity, 4);
    l1.kind = ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder;
    ninfer::runtime::kv_tiers::RamLadderHead l2 = l1;
    l2.frontier                                 = 5;
    l2.hash              = q36::detail::prefix_hash_at(retained.token_ids, identity, 5);
    source2.ladder_heads = {rollback, l1, l2};
    auto id2             = capture_or_evict(ram, source2);
    if (!id2) {
        alloc.release();
        return fail("refresh-cap ladder capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    ram.set_disk_entry_id(*id2, entry);
    disk.note_ram_resident(*id2, entry);
    (void)disk.emergency_spill_ram(*id2);
    if (disk.snapshot().used_bytes > cfg.capacity_bytes) {
        alloc.release();
        return fail("refresh credited retained KV pages and exceeded capacity");
    }
    alloc.release();
    return 0;
}

int test_claim_rejects_checkpoint_only_refresh(ninfer::DeviceContext& ctx,
                                               ninfer::PagedKVPool& pool) {
    TmpDir dir("claim-ckpt");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    ninfer::DeviceBuffer hid(64);
    hid.fill(0x11);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {64});
    source.tail_hidden = &hidden;
    std::vector<unsigned char> hidden_host(64, 0x11);
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier     = 3;
    rollback.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 3);
    rollback.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.hidden       = hidden_host.data();
    rollback.hidden_bytes = 64;
    source.ladder_heads   = {rollback};
    auto id               = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("claim-ckpt capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("claim-ckpt first spill failed");
    }
    auto prompt3       = text_prompt({3, 3, 3});
    const auto planned = disk.plan_match(
        q36::detail::prefix_query(prompt3, q36::detail::prefix_hash_chain(prompt3)));
    if (!planned || planned->reuse_base != 3) {
        alloc.release();
        return fail("claim-ckpt did not plan the rollback head");
    }
    const auto planned_id   = planned->entry_id;
    const auto planned_hash = planned->hash_f;
    const auto planned_f    = planned->execution_frontier;
    ram.claim(*id);
    ram.consume(*id);
    const auto ram2 = capture_tokens(ram, pool, alloc, ctx, tokens);
    ram.set_disk_entry_id(ram2, planned_id);
    disk.note_ram_resident(ram2, planned_id);
    if (!disk.emergency_spill_ram(ram2)) {
        alloc.release();
        return fail("claim-ckpt refresh spill failed");
    }
    if (disk.test_load_meta(planned_id).rollback.frontier != 0) {
        alloc.release();
        return fail("claim-ckpt refresh kept the rollback slot");
    }
    if (disk.claim(planned_id, planned_hash, planned_f, planned->reuse_base)) {
        disk.release(planned_id);
        alloc.release();
        return fail("claim accepted a checkpoint head Refresh had removed");
    }
    const auto live = disk.test_load_meta(planned_id);
    if (!disk.claim(planned_id, live.hash_f, live.execution_frontier, live.execution_frontier)) {
        alloc.release();
        return fail("claim of the live frontier head failed");
    }
    disk.release(planned_id);
    alloc.release();
    return 0;
}

int test_claim_rejects_replaced_head_at_same_frontier(ninfer::DeviceContext& ctx,
                                                      ninfer::PagedKVPool& pool) {
    TmpDir dir("claim-kind");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    ninfer::DeviceBuffer hid(64);
    hid.fill(0x11);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {64});
    source.tail_hidden = &hidden;
    std::vector<unsigned char> hidden_host(64, 0x11);
    ninfer::runtime::kv_tiers::RamLadderHead ladder;
    ladder.frontier     = 4;
    ladder.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 4);
    ladder.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder;
    ladder.hidden       = hidden_host.data();
    ladder.hidden_bytes = 64;
    source.ladder_heads = {ladder};
    auto id             = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("claim-kind capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("claim-kind first spill failed");
    }
    auto prompt4       = text_prompt({3, 3, 3, 3});
    const auto planned = disk.plan_match(
        q36::detail::prefix_query(prompt4, q36::detail::prefix_hash_chain(prompt4)));
    if (!planned || planned->reuse_base != 4 ||
        planned->reuse != ninfer::PrefixReusePath::RestoreContextCheckpoint) {
        alloc.release();
        return fail("claim-kind did not plan the ladder head");
    }
    const auto planned_id   = planned->entry_id;
    const auto planned_hash = planned->hash_f;
    const auto planned_f    = planned->execution_frontier;
    ram.claim(*id);
    ram.consume(*id);
    ninfer::runtime::kv_tiers::RamLadderHead rollback = ladder;
    rollback.kind        = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    auto source2         = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    source2.tail_hidden  = &hidden;
    source2.ladder_heads = {rollback};
    auto id2             = capture_or_evict(ram, source2);
    if (!id2) {
        alloc.release();
        return fail("claim-kind refresh capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    ram.set_disk_entry_id(*id2, planned_id);
    disk.note_ram_resident(*id2, planned_id);
    if (!disk.emergency_spill_ram(*id2)) {
        alloc.release();
        return fail("claim-kind refresh spill failed");
    }
    if (disk.claim(planned_id, planned_hash, planned_f, planned->reuse_base, planned->reuse)) {
        disk.release(planned_id);
        alloc.release();
        return fail("claim accepted a different head kind at the planned frontier");
    }
    const auto live = disk.test_load_meta(planned_id);
    if (!disk.claim(planned_id, live.hash_f, live.execution_frontier, 4,
                    ninfer::PrefixReusePath::RestoreTurnRollback)) {
        alloc.release();
        return fail("claim of the replacement rollback head failed");
    }
    disk.release(planned_id);
    alloc.release();
    return 0;
}

int test_invalid_checkpoint_kind_is_skipped(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("bad-kind");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    ninfer::DeviceBuffer hid(64);
    hid.fill(0x11);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {64});
    source.tail_hidden = &hidden;
    std::vector<unsigned char> hidden_host(64, 0x11);
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier     = 3;
    rollback.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 3);
    rollback.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.hidden       = hidden_host.data();
    rollback.hidden_bytes = 64;
    source.ladder_heads   = {rollback};
    auto id               = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("bad-kind capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::uint64_t entry = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        disk.note_ram_resident(*id, 0);
        if (!disk.emergency_spill_ram(*id)) {
            alloc.release();
            return fail("bad-kind spill failed");
        }
        const auto match = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match) {
            alloc.release();
            return fail("bad-kind match failed");
        }
        entry = match->entry_id;
        disk.wait_idle_and_fsync();
    }
    const auto meta_path = dir.path / "entries" / std::to_string(entry) / "meta.bin";
    auto bytes           = [&] {
        std::ifstream in(meta_path, std::ios::binary);
        return std::vector<unsigned char>((std::istreambuf_iterator<char>(in)),
                                          std::istreambuf_iterator<char>());
    }();
    bool patched = false;
    for (std::size_t i = 0; i + 8 <= bytes.size(); ++i) {
        std::uint32_t frontier = 0;
        std::uint32_t kind     = 0;
        std::memcpy(&frontier, bytes.data() + i, 4);
        std::memcpy(&kind, bytes.data() + i + 4, 4);
        if (frontier == 3 && kind == 1) {
            kind = 99;
            std::memcpy(bytes.data() + i + 4, &kind, 4);
            patched = true;
            break;
        }
    }
    if (!patched) {
        alloc.release();
        return fail("bad-kind did not find the rollback kind field");
    }
    {
        std::ofstream out(meta_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    try {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        if (reopened.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
            alloc.release();
            return fail("invalid checkpoint kind remained hittable");
        }
        if (reopened.snapshot().drops == 0) {
            alloc.release();
            return fail("invalid checkpoint kind did not increment drops");
        }
    } catch (const std::exception& e) {
        alloc.release();
        std::cerr << "bad-kind reopen threw: " << e.what() << '\n';
        return 1;
    }
    alloc.release();
    return 0;
}

int test_refresh_shares_pages_with_replacement_headroom(ninfer::DeviceContext& ctx,
                                                        ninfer::PagedKVPool& pool) {
    TmpDir dir("refresh-sib");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens_a(64, 4);
    std::vector<ninfer::TokenId> tokens_b(64, 7);
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   64ULL << 20, 4096);
    std::size_t used = 0;
    std::uint64_t entry_a = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
        disk.note_ram_resident(ram_a, 0);
        if (!disk.emergency_spill_ram(ram_a)) {
            alloc.release();
            return fail("refresh-sib spill of A failed");
        }
        const auto match_a = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens_a), q36::detail::prefix_hash_chain(text_prompt(tokens_a))));
        if (!match_a) {
            alloc.release();
            return fail("refresh-sib match of A failed");
        }
        entry_a          = match_a->entry_id;
        const auto ram_b = capture_tokens(ram, pool, alloc, ctx, tokens_b);
        disk.note_ram_resident(ram_b, 0);
        if (!disk.emergency_spill_ram(ram_b)) {
            alloc.release();
            return fail("refresh-sib spill of B failed");
        }
        used = disk.snapshot().used_bytes;
        disk.wait_idle_and_fsync();
    }
    // Keep room for the replacement ledger/identity while both old entries remain owned.
    cfg.capacity_bytes = used + used / 2;
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    const auto ram_a2 = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    ram.set_disk_entry_id(ram_a2, entry_a);
    disk.note_ram_resident(ram_a2, entry_a);
    if (!disk.emergency_spill_ram(ram_a2)) {
        alloc.release();
        return fail("refresh-sib refresh of A failed");
    }
    const auto hit_b = disk.plan_match(q36::detail::prefix_query(
        text_prompt(tokens_b), q36::detail::prefix_hash_chain(text_prompt(tokens_b))));
    if (!hit_b) {
        alloc.release();
        return fail("refresh with replacement headroom evicted sibling B");
    }
    if (disk.snapshot().storage_bytes > cfg.capacity_bytes) {
        alloc.release();
        return fail("refresh pack storage exceeded capacity");
    }
    alloc.release();
    return 0;
}

int test_raw_state_unequal_codec_bytes_is_skipped(ninfer::DeviceContext& ctx,
                                                  ninfer::PagedKVPool& pool) {
    TmpDir dir("raw-uneq");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    ninfer::DeviceBuffer hid(256);
    std::vector<unsigned char> seed(256, 0xcd);
    hid.copy_from_host(seed.data(), seed.size());
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {256});
    auto prompt   = text_prompt({2, 3, 4, 5});
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source        = make_source(retained, identity, alloc, pool, ctx.copy_stream, 4);
    source.tail_hidden = &hidden;
    auto id            = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("raw-uneq capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::uint64_t hidden_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        disk.note_ram_resident(*id, 0);
        if (!disk.emergency_spill_ram(*id)) {
            alloc.release();
            return fail("raw-uneq spill failed");
        }
        const auto match = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match) {
            alloc.release();
            return fail("raw-uneq match failed");
        }
        hidden_id = disk.test_load_meta(match->entry_id).current_hidden_id;
        if (hidden_id == 0) {
            alloc.release();
            return fail("raw-uneq stored no hidden object");
        }
        disk.wait_idle_and_fsync();
    }
    std::vector<std::uint8_t> blob(ninfer::runtime::kv_tiers::kDiskCodecHeaderBytes);
    if (!packed_read_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, hidden_id,
                            blob.data(), blob.size())) {
        alloc.release();
        return fail("raw-uneq state blob too small to patch");
    }
    blob[0]                 = static_cast<std::uint8_t>(ninfer::runtime::kv_tiers::DiskCodec::Raw);
    const std::uint64_t unc = 256;
    const std::uint64_t cmp = 128;
    std::memcpy(blob.data() + 4, &unc, 8);
    std::memcpy(blob.data() + 12, &cmp, 8);
    if (!packed_write_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, hidden_id,
                             blob.data(), blob.size())) {
        alloc.release();
        return fail("raw-uneq could not patch packed state");
    }
    try {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        if (reopened.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
            alloc.release();
            return fail("raw unequal codec state remained hittable");
        }
        if (reopened.snapshot().drops == 0) {
            alloc.release();
            return fail("raw unequal codec state did not increment drops");
        }
    } catch (const std::exception& e) {
        alloc.release();
        std::cerr << "raw-uneq reopen threw: " << e.what() << '\n';
        return 1;
    }
    alloc.release();
    return 0;
}

int test_gdn_checkpoint_without_hidden_is_not_selected(ninfer::DeviceContext& ctx,
                                                       ninfer::PagedKVPool& pool) {
    TmpDir dir("gdn-nohid");
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 2,
                                                               .conv_channels  = 4,
                                                               .conv_width     = 2,
                                                               .value_heads    = 1,
                                                               .value_head_dim = 4,
                                                               .key_head_dim   = 2,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);
    std::vector<unsigned char> conv(gdn.conv_host_image_bytes(), 0x41);
    std::vector<unsigned char> rec(gdn.recurrent_host_image_bytes(), 0x42);
    gdn.unpack_slot_from_host(0, conv.data(), rec.data(), ctx.stream);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source             = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    ninfer::DeviceBuffer hid(64);
    hid.fill(0x11);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {64});
    source.tail_hidden = &hidden;
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier        = 3;
    rollback.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, 3);
    rollback.kind            = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.conv            = conv.data();
    rollback.recurrent       = rec.data();
    rollback.conv_bytes      = conv.size();
    rollback.recurrent_bytes = rec.size();
    source.ladder_heads      = {rollback};
    auto id                  = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("gdn-nohid capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   32ULL << 20, 4096, ninfer::KvDiskCompress::Off, &gdn);
    cfg.hidden_bytes = 64;
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("gdn-nohid spill failed");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("gdn-nohid frontier match failed");
    }
    const auto meta = disk.test_load_meta(match->entry_id);
    if (meta.rollback.gdn_id == 0 || meta.rollback.hidden_id != 0) {
        alloc.release();
        return fail("gdn-nohid did not persist GDN-only rollback");
    }
    auto prompt3    = text_prompt({3, 3, 3});
    const auto ckpt = disk.plan_match(
        q36::detail::prefix_query(prompt3, q36::detail::prefix_hash_chain(prompt3)));
    if (ckpt && ckpt->reuse_base == 3) {
        alloc.release();
        return fail("gdn-nohid advertised a hidden-less rollback head");
    }
    auto host = disk.load_host(match->entry_id);
    if (!host) {
        alloc.release();
        return fail("gdn-nohid load_host missed the live entry");
    }
    for (const auto& slot : host->ladders) {
        if (slot.frontier == 3) {
            alloc.release();
            return fail("gdn-nohid load_host advertised the incomplete rollback");
        }
    }
    if (!decode_checkpoint_images(disk, *host,
                                  {.conv = conv.size(), .recurrent = rec.size(), .hidden = 64})) {
        alloc.release();
        return fail("gdn-nohid populate failed on a skipped incomplete rollback");
    }
    alloc.release();
    return 0;
}

int test_load_host_misses_evicted_entry(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("load-evict");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, {1, 1, 1, 1});
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("load-evict spill of A failed");
    }
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, {2, 2, 2, 2});
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("load-evict spill of B failed");
    }
    const auto prompt_a = text_prompt({1, 1, 1, 1});
    const auto match_a  = disk.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    if (!match_a) {
        alloc.release();
        return fail("load-evict match of A failed");
    }
    const auto id_a = match_a->entry_id;
    if (!disk.test_fifo_evict_one()) {
        alloc.release();
        return fail("load-evict fifo evict failed");
    }
    std::optional<ninfer::runtime::kv_tiers::DiskRestoredHost> host;
    try {
        host = disk.load_host(id_a);
    } catch (...) {
        alloc.release();
        return fail("load_host threw after capacity eviction");
    }
    if (host) {
        alloc.release();
        return fail("load_host returned a host for an evicted entry");
    }
    alloc.release();
    return 0;
}

int test_wrong_gdn_decoded_size_is_skipped(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("gdn-size");
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 2,
                                                               .conv_channels  = 4,
                                                               .conv_width     = 2,
                                                               .value_heads    = 1,
                                                               .value_head_dim = 4,
                                                               .key_head_dim   = 2,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);
    std::vector<unsigned char> conv(gdn.conv_host_image_bytes(), 0x61);
    std::vector<unsigned char> rec(gdn.recurrent_host_image_bytes(), 0x62);
    gdn.unpack_slot_from_host(0, conv.data(), rec.data(), ctx.stream);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto prompt   = text_prompt({5, 5, 5, 5});
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source             = make_source(retained, identity, alloc, pool, ctx.copy_stream, 4);
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    auto id                 = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("gdn-size capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096, ninfer::KvDiskCompress::Off, &gdn);
    std::uint64_t gdn_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        disk.note_ram_resident(*id, 0);
        if (!disk.emergency_spill_ram(*id)) {
            alloc.release();
            return fail("gdn-size spill failed");
        }
        const auto match = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match) {
            alloc.release();
            return fail("gdn-size match failed");
        }
        gdn_id = disk.test_load_meta(match->entry_id).current_gdn_id;
        if (gdn_id == 0) {
            alloc.release();
            return fail("gdn-size stored no current GDN object");
        }
        disk.wait_idle_and_fsync();
    }
    std::vector<std::uint8_t> blob(ninfer::runtime::kv_tiers::kDiskCodecHeaderBytes);
    if (!packed_read_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, gdn_id,
                            blob.data(), blob.size())) {
        alloc.release();
        return fail("gdn-size blob too small to patch");
    }
    const std::uint64_t unc = 1;
    std::memcpy(blob.data() + 4, &unc, 8);
    if (!packed_write_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, gdn_id,
                             blob.data(), blob.size())) {
        alloc.release();
        return fail("gdn-size could not patch packed state");
    }
    try {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        if (reopened.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
            alloc.release();
            return fail("wrong GDN decoded size remained hittable");
        }
        if (reopened.snapshot().drops == 0) {
            alloc.release();
            return fail("wrong GDN decoded size was not dropped");
        }
    } catch (const std::exception& e) {
        alloc.release();
        std::cerr << "gdn-size reopen threw: " << e.what() << '\n';
        return 1;
    }
    alloc.release();
    return 0;
}

int test_plan_match_does_not_wait_on_manifest(ninfer::DeviceContext& ctx,
                                              ninfer::PagedKVPool& pool) {
    TmpDir dir("plan-manifest");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens(64, 6);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    disk.test_hold_manifest_io(true);
    std::atomic<bool> spilled{false};
    std::thread spiller([&] { spilled.store(disk.emergency_spill_ram(ram_id)); });
    const auto entered_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!disk.test_manifest_io_entered() &&
           std::chrono::steady_clock::now() < entered_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!disk.test_manifest_io_entered()) {
        disk.test_hold_manifest_io(false);
        spiller.join();
        alloc.release();
        return fail("manifest I/O stall was not reached");
    }
    // A plan_match that waits on the held write is released by the watchdog and fails.
    std::atomic<bool> planned{false};
    std::atomic<bool> fired{false};
    std::thread watchdog([&] {
        if (!wait_pred([&] { return planned.load(); }, std::chrono::seconds(10))) {
            fired.store(true);
            disk.test_hold_manifest_io(false);
        }
    });
    const auto unrelated = text_prompt({1, 2, 3, 4});
    (void)disk.plan_match(
        q36::detail::prefix_query(unrelated, q36::detail::prefix_hash_chain(unrelated)));
    planned.store(true);
    watchdog.join();
    disk.test_hold_manifest_io(false);
    spiller.join();
    if (fired.load()) {
        alloc.release();
        return fail("plan_match waited on manifest fsync");
    }
    if (!spilled.load()) {
        alloc.release();
        return fail("stalled manifest spill failed");
    }
    alloc.release();
    return 0;
}

// An idle prepare that makes capacity releases the mutex for the eviction's
// MANIFEST write. A cancellation in that window must stop the spill before it
// installs; otherwise cancel_idle_spill waits for the whole idle image write.
int test_idle_cancel_during_capacity_eviction(ninfer::DeviceContext& ctx,
                                              ninfer::PagedKVPool& pool) {
    TmpDir dir("idle-cancel-evict");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   64ULL << 20, 4096);
    const auto first = capture_tokens(ram, pool, alloc, ctx, std::vector<ninfer::TokenId>(64, 21));
    std::size_t used = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        disk.note_ram_resident(first, 0);
        if (!disk.emergency_spill_ram(first)) {
            alloc.release();
            return fail("idle-cancel-evict first spill failed");
        }
        disk.wait_idle_and_fsync();
        used = disk.snapshot().used_bytes;
    }
    cfg.capacity_bytes = used;
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    const auto second = capture_tokens(ram, pool, alloc, ctx, std::vector<ninfer::TokenId>(64, 22));
    disk.note_ram_resident(second, 0);
    // The eviction's MANIFEST write is held until the cancellation has registered, so the
    // cancellation always lands inside the window regardless of host scheduling.
    disk.test_hold_manifest_io(true);
    disk.request_idle_spill();
    if (!wait_pred([&] { return disk.test_manifest_io_entered(); }, std::chrono::seconds(10))) {
        disk.test_hold_manifest_io(false);
        disk.cancel_idle_spill();
        alloc.release();
        return fail("idle-cancel-evict idle prepare did not reach capacity eviction");
    }
    bool registered = false;
    bool prompt     = false;
    bool durable    = false;
    {
        // Any payload write from here on stays held: a cancel that waits for a spill installed
        // after the cancellation never returns while it is held.
        UnlockedIoHold write(disk, ninfer::runtime::kv_tiers::DiskUnlockedIo::PayloadWrite);
        const std::uint64_t epoch = disk.test_idle_cancel_epoch();
        std::thread canceller([&] { disk.cancel_idle_spill(); });
        registered = wait_pred([&] { return disk.test_idle_cancel_epoch() != epoch; },
                               std::chrono::seconds(10));
        write.arm();
        disk.test_hold_manifest_io(false);
        canceller.join();
        prompt  = write.disarm();
        durable = disk.ram_is_durable(second);
    }
    disk.wait_idle_and_fsync();
    alloc.release();
    if (!registered) {
        return fail("idle-cancel-evict cancellation did not register during the MANIFEST write");
    }
    if (!prompt) { return fail("idle cancel waited for a spill installed after cancellation"); }
    if (durable) { return fail("idle spill committed after cancellation"); }
    return 0;
}

// Pinning an entry for a disk spill waits for that entry's own device copies,
// not every pending RAM copy: an unrelated gated capture must not stall it.
int test_spill_pin_waits_only_its_entry(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("spill-own-copy");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    fill_logical_pages(pool, alloc, 87);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    cudaStream_t side = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    int failures = 0;
    {
        ninfer::test::StreamCopyGate gate;
        auto own_prompt = text_prompt(std::vector<ninfer::TokenId>(64, 24));
        auto own        = own_prompt;
        own.token_ids.push_back(0);
        q36::detail::ResidentPrefixIdentity own_identity;
        auto source         = make_source(own, own_identity, alloc, pool, ctx.copy_stream, 64);
        const auto captured = ram.capture(source);
        std::optional<std::uint64_t> own_id;
        if (captured.status == ninfer::runtime::kv_tiers::RamCaptureStatus::Captured) {
            own_id = captured.entry_id;
        } else {
            failures += fail("spill-own-copy capture failed");
        }
        gate.arm(ram);
        auto unrelated_prompt = text_prompt(std::vector<ninfer::TokenId>(64, 23));
        auto unrelated        = unrelated_prompt;
        unrelated.token_ids.push_back(0);
        q36::detail::ResidentPrefixIdentity unrelated_identity;
        auto gated = make_source(unrelated, unrelated_identity, alloc, pool, side, 64);
        if (ram.capture(gated).status != ninfer::runtime::kv_tiers::RamCaptureStatus::Captured) {
            failures += fail("spill-own-copy gated capture failed");
        }
        if (failures == 0) {
            disk.note_ram_resident(own_id.value(), 0);
            std::atomic<bool> spilled{false};
            // Reaching the payload write proves the pin passed its own copy; the unrelated
            // capture stays gated until after the check, so a pin that waits on it never does.
            UnlockedIoHold write(disk, ninfer::runtime::kv_tiers::DiskUnlockedIo::PayloadWrite);
            std::thread spiller([&] { spilled.store(disk.emergency_spill_ram(own_id.value())); });
            const bool prompt = write.entered();
            write.release();
            gate.release();
            spiller.join();
            if (!prompt) {
                failures += fail("disk spill pin waited for an unrelated gated RAM copy");
            } else if (!spilled.load()) {
                failures += fail("spill-own-copy spill failed");
            }
        }
        gate.release();
    }
    ctx.synchronize_all();
    CUDA_CHECK(cudaStreamSynchronize(side));
    CUDA_CHECK(cudaStreamDestroy(side));
    disk.wait_idle_and_fsync();
    alloc.release();
    return failures;
}

// Compaction copies the whole live pack store. Lookups and admission on the
// scheduler thread must not wait for that copy.


// Reclaiming RAM for a capture while other lanes decode must not wait on a
// disk write: a disk-durable entry is evicted first, and without one the
// oldest entry is spilled on the disk worker and evicted once durable, never
// dropped unsaved and never spilled synchronously.
int test_ram_reclaim_never_blocks_on_disk(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("ram-reclaim");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto older = capture_tokens(ram, pool, alloc, ctx, std::vector<ninfer::TokenId>(64, 27));
    disk.note_ram_resident(older, 0);
    const auto newer = capture_tokens(ram, pool, alloc, ctx, std::vector<ninfer::TokenId>(64, 28));
    disk.note_ram_resident(newer, 0);
    if (!disk.emergency_spill_ram(newer)) {
        alloc.release();
        return fail("ram-reclaim fixture spill failed");
    }
    disk.wait_idle_and_fsync();
    const auto resident = [&](std::uint64_t id) {
        const auto ids = ram.fifo_ids();
        return std::find(ids.begin(), ids.end(), id) != ids.end();
    };
    int failures        = 0;
    auto result         = ninfer::runtime::kv_tiers::RamReclaim::NoVictim;
    std::uint64_t drops = 0;
    {
        // Every disk write from here on stays held: a reclaim that waits on one never returns
        // while it is held.
        UnlockedIoHold write(disk, ninfer::runtime::kv_tiers::DiskUnlockedIo::PayloadWrite);
        write.arm();
        result = disk.reclaim_ram_entry(false);
        if (result != ninfer::runtime::kv_tiers::RamReclaim::Evicted || resident(newer) ||
            !resident(older)) {
            failures += fail("non-blocking reclaim did not evict the disk-durable entry first");
        }
        drops  = disk.snapshot().drops;
        result = disk.reclaim_ram_entry(false);
        if (result == ninfer::runtime::kv_tiers::RamReclaim::Evicted || !resident(older)) {
            failures += fail("non-blocking reclaim dropped the unsaved oldest entry");
        }
        if (!write.disarm()) {
            failures += fail("non-blocking reclaim waited on disk I/O or spilled synchronously");
        }
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (result != ninfer::runtime::kv_tiers::RamReclaim::Evicted &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        result = disk.reclaim_ram_entry(false);
    }
    if (result != ninfer::runtime::kv_tiers::RamReclaim::Evicted || resident(older)) {
        failures += fail("non-blocking reclaim never evicted the spilled entry");
    }
    if (disk.snapshot().drops != drops) {
        failures += fail("non-blocking reclaim dropped an unsaved RAM entry");
    }
    const auto prompt = text_prompt(std::vector<ninfer::TokenId>(64, 27));
    if (!disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
        failures += fail("reclaimed RAM entry is not on disk");
    }
    alloc.release();
    return failures;
}

// Under sustained load write-behind is still spilling the oldest entry when
// RAM fills. That entry is I/O-pinned, so it is not an eviction candidate;
// reclaim must finish its spill and evict it rather than drop a newer entry.
int test_ram_reclaim_waits_for_inflight_spill(ninfer::DeviceContext& ctx,
                                              ninfer::PagedKVPool& pool) {
    TmpDir dir("ram-reclaim-inflight");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto older = capture_tokens(ram, pool, alloc, ctx, std::vector<ninfer::TokenId>(64, 37));
    disk.note_ram_resident(older, 0);
    const auto newer = capture_tokens(ram, pool, alloc, ctx, std::vector<ninfer::TokenId>(64, 38));
    disk.note_ram_resident(newer, 0);
    const auto resident = [&](std::uint64_t id) {
        const auto ids = ram.fifo_ids();
        return std::find(ids.begin(), ids.end(), id) != ids.end();
    };
    int failures     = 0;
    const auto drops = disk.snapshot().drops;
    auto result      = ninfer::runtime::kv_tiers::RamReclaim::NoVictim;
    {
        // The write-behind of the oldest entry stays in flight until the reclaim has returned.
        UnlockedIoHold write(disk, ninfer::runtime::kv_tiers::DiskUnlockedIo::PayloadWrite);
        disk.request_idle_spill();
        if (!write.entered() || ram.test_io_pins(older) == 0) {
            alloc.release();
            return fail("ram-reclaim-inflight write-behind never started");
        }
        write.arm();
        result = disk.reclaim_ram_entry(false);
        if (result == ninfer::runtime::kv_tiers::RamReclaim::Evicted || !resident(newer)) {
            failures += fail("reclaim dropped a newer entry while the oldest was spilling");
        }
        if (!write.disarm()) {
            failures += fail("non-blocking reclaim waited for the in-flight spill");
        }
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (result != ninfer::runtime::kv_tiers::RamReclaim::Evicted &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        result = disk.reclaim_ram_entry(false);
    }
    if (result != ninfer::runtime::kv_tiers::RamReclaim::Evicted || resident(older) ||
        !resident(newer)) {
        failures += fail("reclaim did not evict the spilled oldest entry");
    }
    if (disk.snapshot().drops != drops) {
        failures += fail("reclaim dropped an unsaved RAM entry");
    }
    alloc.release();
    return failures;
}

int test_ram_reclaim_allocation_failure(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("ram-reclaim-allocation");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto allocation = pool.reserve(4);
    allocation.materialize_pages(3, ctx.stream);
    auto config = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                              64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(config));
    const auto entry =
        capture_tokens(ram, pool, allocation, ctx, std::vector<ninfer::TokenId>(64, 47));
    disk.note_ram_resident(entry, 0);
    if (!disk.emergency_spill_ram(entry)) {
        return fail("reclaim allocation fixture spill failed");
    }
    disk.wait_idle_and_fsync();
    ram.wait_pending_copies();
    int failures      = 0;
    const auto before = disk.snapshot();
    for (const bool may_block : {false, true}) {
        // The caller's first allocation is the RAM eviction-candidate snapshot. Workers keep
        // their allocator, so this reproduces metadata pressure without perturbing disk I/O.
        fail_next_disk_allocation = true;
        bool escaped              = false;
        auto result               = ninfer::runtime::kv_tiers::RamReclaim::NoVictim;
        try {
            result = disk.reclaim_ram_entry(may_block);
        } catch (const std::bad_alloc&) { escaped = true; }
        const bool injected = !std::exchange(fail_next_disk_allocation, false);
        if (!injected || escaped || result != ninfer::runtime::kv_tiers::RamReclaim::Failed ||
            ram.fifo_ids() != std::vector<std::uint64_t>{entry} || disk.ram_reclaim_pending()) {
            failures +=
                fail("optional RAM reclaim allocation failure escaped or changed its source");
        }
    }
    const auto after  = disk.snapshot();
    const auto reason = static_cast<std::size_t>(ninfer::KvDiskDropReason::OptionalAlloc);
    if (after.drop_reasons[reason] != before.drop_reasons[reason] + 2 ||
        disk.reclaim_ram_entry(false) != ninfer::runtime::kv_tiers::RamReclaim::Evicted ||
        !ram.fifo_ids().empty()) {
        failures += fail("RAM reclaim did not recover after allocation pressure cleared");
    }
    return failures;
}

// An admission that captures several lanes rolls every capture back when it
// defers. Its own earlier capture must not become a later capture's reclaim
// target, or each retry recaptures it, targets it and rolls it back again.
int test_ram_reclaim_skips_attempt_captures(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("ram-reclaim-attempt");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    const auto older = capture_tokens(ram, pool, alloc, ctx, std::vector<ninfer::TokenId>(64, 47));
    disk.note_ram_resident(older, 0);
    disk.test_arm_fail_prepare_spill();
    if (disk.emergency_spill_ram(older)) {
        alloc.release();
        return fail("ram-reclaim-attempt fixture spill did not fail");
    }
    const auto attempt =
        capture_tokens(ram, pool, alloc, ctx, std::vector<ninfer::TokenId>(64, 48));
    disk.note_ram_resident(attempt, 0);
    // Every disk write from here on stays held: a reclaim that waits on one never returns
    // while it is held.
    UnlockedIoHold write(disk, ninfer::runtime::kv_tiers::DiskUnlockedIo::PayloadWrite);
    write.arm();
    const auto resident = [&](std::uint64_t id) {
        const auto ids = ram.fifo_ids();
        return std::find(ids.begin(), ids.end(), id) != ids.end();
    };
    const std::array<std::uint64_t, 1> keep{attempt};
    int failures     = 0;
    const auto drops = disk.snapshot().drops;
    const auto first = disk.reclaim_ram_entry(false, keep);
    if (first != ninfer::runtime::kv_tiers::RamReclaim::Evicted || resident(older) ||
        !resident(attempt) || disk.ram_reclaim_pending()) {
        failures += fail("reclaim targeted this attempt's capture instead of dropping the "
                         "unsavable older entry");
    }
    if (disk.snapshot().drops != drops + 1) {
        failures += fail("dropping the unsavable older entry was not counted");
    }
    const auto second = disk.reclaim_ram_entry(false, keep);
    if (second != ninfer::runtime::kv_tiers::RamReclaim::NoVictim || !resident(attempt) ||
        disk.ram_reclaim_pending()) {
        failures += fail("reclaim with only this attempt's capture left did not refuse");
    }
    if (!write.disarm()) {
        failures += fail("reclaim excluding this attempt's capture waited on disk I/O");
    }
    write.release();
    alloc.release();
    return failures;
}

// restore_device waits for another entry's in-flight window reads. The
// readiness probe lets admission keep decoding instead of taking that wait.
int test_restore_setup_ready_tracks_window_reads(ninfer::DeviceContext& ctx,
                                                 ninfer::PagedKVPool& pool) {
    TmpDir dir("restore-ready");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_page_read_barrier(); }
    } barrier{disk};

    for (const auto& tokens : {std::vector<ninfer::TokenId>{12, 13, 14, 15},
                               std::vector<ninfer::TokenId>{16, 17, 18, 19}}) {
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("restore-ready fixture spill failed");
        }
    }
    const auto prompt_a = text_prompt({12, 13, 14, 15});
    const auto prompt_b = text_prompt({16, 17, 18, 19});
    const auto match_a  = disk.plan_match(
        q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
    const auto match_b = disk.plan_match(
        q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
    if (!match_a || !match_b || !disk.claim(match_b->entry_id)) {
        alloc.release();
        return fail("restore-ready fixture could not claim the prefetched entry");
    }
    int failures = 0;
    if (!disk.restore_setup_ready(match_a->entry_id)) {
        failures += fail("restore setup reported busy with no window reads");
    }
    disk.test_arm_page_read_barrier();
    disk.prefetch_window(match_b->entry_id, 1, 0);
    if (!wait_pred([&] { return disk.test_page_read_entered(); }, std::chrono::seconds(2))) {
        disk.test_release_page_read_barrier();
        disk.release(match_b->entry_id);
        alloc.release();
        return fail("restore-ready prefetch did not enter its page read");
    }
    if (disk.restore_setup_ready(match_a->entry_id)) {
        failures += fail("restore setup reported ready while another entry's read was in flight");
    }
    disk.test_release_page_read_barrier();
    if (!wait_pred([&] { return disk.restore_setup_ready(match_a->entry_id); },
                   std::chrono::seconds(2))) {
        failures += fail("restore setup stayed busy after the window read finished");
    }
    disk.release(match_b->entry_id);
    alloc.release();
    return failures;
}

int test_disk_fifo_evict_clears_ram_durable(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("ram-durable");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens(64, 9);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("durable-clear spill failed");
    }
    if (!disk.ram_is_durable(ram_id)) {
        alloc.release();
        return fail("spill did not mark RAM durable");
    }
    const auto prompt = text_prompt(tokens);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("durable-clear match failed");
    }
    if (ram.disk_entry_id(ram_id) != match->entry_id) {
        alloc.release();
        return fail("RAM ticket did not name the spilled entry");
    }
    if (!disk.test_fifo_evict_one()) {
        alloc.release();
        return fail("FIFO evict of the spilled entry failed");
    }
    if (disk.ram_is_durable(ram_id)) {
        alloc.release();
        return fail("disk FIFO-evict left RAM durable");
    }
    if (ram.disk_entry_id(ram_id) != 0) {
        alloc.release();
        return fail("disk FIFO-evict left a RAM ticket");
    }
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("emergency spill after disk FIFO-evict failed");
    }
    if (!disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
        alloc.release();
        return fail("re-spill after disk FIFO-evict was not hittable");
    }
    alloc.release();
    return 0;
}

int test_lock_does_not_wipe_tmp_before_flock(ninfer::DeviceContext& ctx,
                                             ninfer::PagedKVPool& pool) {
    TmpDir dir("lock-tmp");
    fs::create_directories(dir.path / "tmp");
    const auto keep = dir.path / "tmp" / "keep-me";
    {
        std::ofstream out(keep);
        out << "keep";
    }
    const auto lock_path = dir.path / "LOCK";
    const int fd         = ::open(lock_path.c_str(), O_RDWR | O_CREAT, 0644);
    if (fd < 0) { return fail("could not create LOCK for exclusive holder"); }
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        ::close(fd);
        return fail("could not take exclusive LOCK");
    }
    ninfer::runtime::kv_tiers::KVRamCache ram(8ULL << 20);
    auto cfg   = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                             32ULL << 20, 4096);
    bool threw = false;
    try {
        ninfer::runtime::kv_tiers::KVDiskCache second(cfg);
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("locked") != std::string::npos;
    }
    const bool kept = fs::exists(keep);
    (void)::flock(fd, LOCK_UN);
    ::close(fd);
    (void)ctx;
    if (!threw) { return fail("locked location did not report the exclusive lock"); }
    if (!kept) { return fail("tmp was wiped before exclusive lock"); }
    return 0;
}

std::vector<std::uint64_t> read_manifest_ids(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(in)),
                                     std::istreambuf_iterator<char>());
    if (bytes.size() < 16) { return {}; }
    if (std::memcmp(bytes.data(), ninfer::runtime::kv_tiers::kDiskManifestMagic, 8) != 0) {
        return {};
    }
    std::uint32_t count = 0;
    std::memcpy(&count, bytes.data() + 12, 4);
    if (bytes.size() < 16 + static_cast<std::size_t>(count) * 8) { return {}; }
    std::vector<std::uint64_t> ids(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        std::memcpy(&ids[i], bytes.data() + 16 + static_cast<std::size_t>(i) * 8, 8);
    }
    return ids;
}

int test_claim_does_not_hang_when_idle_spill_has_no_inflight(ninfer::DeviceContext& ctx,
                                                             ninfer::PagedKVPool& pool) {
    TmpDir dir("claim-idle-0");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> aligned(64, 4);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, aligned);
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("claim-idle-0 spill of B failed");
    }
    const auto match_b = disk.plan_match(q36::detail::prefix_query(
        text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
    if (!match_b) {
        alloc.release();
        return fail("claim-idle-0 match of B failed");
    }
    std::vector<ninfer::TokenId> extended = aligned;
    extended.push_back(0);
    extended.resize(128, 5);
    const auto ram_d = capture_tokens(ram, pool, alloc, ctx, extended);
    ram.set_disk_entry_id(ram_d, match_b->entry_id);
    disk.note_ram_resident(ram_d, match_b->entry_id);
    for (int i = 0; i < 20; ++i) {
        disk.request_idle_spill();
        std::atomic<bool> done{false};
        std::thread claimer([&] {
            // claim() reports an entry that is already claimed with std::logic_error. Either
            // outcome is accepted: this test checks only that claim returns instead of waiting on
            // an idle spill with no inflight payload.
            try {
                if (disk.claim(match_b->entry_id)) { disk.release(match_b->entry_id); }
            } catch (const std::logic_error&) { // NOLINT(bugprone-empty-catch): accepted outcome.
            }
            done.store(true);
        });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!done.load() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!done.load()) {
            claimer.detach();
            alloc.release();
            return fail("claim hung waiting for an idle spill with no inflight payload");
        }
        claimer.join();
        std::atomic<bool> cancelled{false};
        std::thread canceler([&] {
            disk.cancel_idle_spill();
            cancelled.store(true);
        });
        const auto cancel_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!cancelled.load() && std::chrono::steady_clock::now() < cancel_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!cancelled.load()) {
            canceler.detach();
            alloc.release();
            return fail("cancel_idle_spill hung with no inflight payload");
        }
        canceler.join();
    }
    alloc.release();
    return 0;
}

int test_fifo_evict_rewrites_manifest(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("evict-man");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    std::vector<ninfer::TokenId> tokens_a(64, 1);
    std::vector<ninfer::TokenId> tokens_b(64, 2);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("evict-man spill A failed");
    }
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, tokens_b);
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("evict-man spill B failed");
    }
    const auto match_a = disk.plan_match(q36::detail::prefix_query(
        text_prompt(tokens_a), q36::detail::prefix_hash_chain(text_prompt(tokens_a))));
    if (!match_a) {
        alloc.release();
        return fail("evict-man match A failed");
    }
    const auto id_a = match_a->entry_id;
    if (!disk.test_fifo_evict_one()) {
        alloc.release();
        return fail("evict-man fifo evict failed");
    }
    const auto ids = read_manifest_ids(dir.path / "MANIFEST");
    if (std::find(ids.begin(), ids.end(), id_a) != ids.end()) {
        alloc.release();
        return fail("fifo evict left the victim in MANIFEST");
    }
    if (fs::exists(dir.path / "entries" / std::to_string(id_a))) {
        alloc.release();
        return fail("fifo evict left the victim entry directory");
    }
    alloc.release();
    return 0;
}

int test_smaller_capacity_open_persists_eviction(ninfer::DeviceContext& ctx,
                                                 ninfer::PagedKVPool& pool) {
    for (bool short_context : {false, true}) {
        TmpDir dir("small-cap");
        ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
        auto alloc = pool.reserve(4);
        alloc.materialize_pages(3, ctx.stream);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               64ULL << 20, 4096);
        std::vector<ninfer::TokenId> tokens_a(192, 1);
        std::vector<ninfer::TokenId> tokens_b(192, 2);
        std::uint64_t id_a = 0;
        std::uint64_t id_b = 0;
        {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
            disk.note_ram_resident(ram_a, 0);
            if (!disk.emergency_spill_ram(ram_a)) {
                alloc.release();
                return fail("small-cap spill A failed");
            }
            const auto ram_b = capture_tokens(ram, pool, alloc, ctx, tokens_b);
            disk.note_ram_resident(ram_b, 0);
            if (!disk.emergency_spill_ram(ram_b)) {
                alloc.release();
                return fail("small-cap spill B failed");
            }
            const auto match_a = disk.plan_match(q36::detail::prefix_query(
                text_prompt(tokens_a), q36::detail::prefix_hash_chain(text_prompt(tokens_a))));
            const auto match_b = disk.plan_match(q36::detail::prefix_query(
                text_prompt(tokens_b), q36::detail::prefix_hash_chain(text_prompt(tokens_b))));
            if (!match_a || !match_b) {
                alloc.release();
                return fail("small-cap match failed");
            }
            id_a = match_a->entry_id;
            id_b = match_b->entry_id;
            disk.wait_idle_and_fsync();
        }
        auto used = 0ULL;
        {
            ninfer::runtime::kv_tiers::KVDiskCache measure(cfg);
            used = measure.snapshot().used_bytes;
        }
        if (used == 0) {
            alloc.release();
            return fail("small-cap could not measure used bytes");
        }
        cfg.capacity_bytes = used > 1 ? used - 1 : 1;
        cfg.max_context    = short_context ? 16 : 4096;
        {
            ninfer::runtime::kv_tiers::KVDiskCache small(cfg);
            const auto ids      = read_manifest_ids(dir.path / "MANIFEST");
            const bool a_listed = std::find(ids.begin(), ids.end(), id_a) != ids.end();
            const bool b_listed = std::find(ids.begin(), ids.end(), id_b) != ids.end();
            if (a_listed && b_listed) {
                alloc.release();
                return fail("smaller-capacity open did not persist FIFO eviction to MANIFEST");
            }
            if (small.snapshot().storage_bytes > cfg.capacity_bytes ||
                pack_file_bytes(dir.path) != small.snapshot().storage_bytes) {
                alloc.release();
                return fail("smaller-capacity open exceeded physical pack capacity");
            }
        }
        cfg.capacity_bytes = 64ULL << 20;
        cfg.max_context    = 4096;
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        const auto hit_a = reopened.plan_match(q36::detail::prefix_query(
            text_prompt(tokens_a), q36::detail::prefix_hash_chain(text_prompt(tokens_a))));
        const auto hit_b = reopened.plan_match(q36::detail::prefix_query(
            text_prompt(tokens_b), q36::detail::prefix_hash_chain(text_prompt(tokens_b))));
        const int hits   = (hit_a ? 1 : 0) + (hit_b ? 1 : 0);
        if (hits > 1) {
            alloc.release();
            return fail("smaller-capacity eviction did not remain after reopen at full capacity");
        }
        alloc.release();
    }
    return 0;
}

int test_misplaced_checkpoint_kind_is_skipped(ninfer::DeviceContext& ctx,
                                              ninfer::PagedKVPool& pool) {
    TmpDir dir("slot-kind");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    ninfer::DeviceBuffer hid(64);
    hid.fill(0x11);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {64});
    source.tail_hidden = &hidden;
    std::vector<unsigned char> hidden_host(64, 0x11);
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier     = 3;
    rollback.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 3);
    rollback.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.hidden       = hidden_host.data();
    rollback.hidden_bytes = 64;
    source.ladder_heads   = {rollback};
    auto id               = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("slot-kind capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::uint64_t entry = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        disk.note_ram_resident(*id, 0);
        if (!disk.emergency_spill_ram(*id)) {
            alloc.release();
            return fail("slot-kind spill failed");
        }
        const auto match = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match) {
            alloc.release();
            return fail("slot-kind match failed");
        }
        entry = match->entry_id;
        disk.wait_idle_and_fsync();
    }
    const auto meta_path = dir.path / "entries" / std::to_string(entry) / "meta.bin";
    auto bytes           = [&] {
        std::ifstream in(meta_path, std::ios::binary);
        return std::vector<unsigned char>((std::istreambuf_iterator<char>(in)),
                                          std::istreambuf_iterator<char>());
    }();
    constexpr std::size_t kRollbackFrontierOffset = 164;
    bool patched                                  = bytes.size() >= kRollbackFrontierOffset + 8;
    std::uint32_t frontier                        = 0;
    std::uint32_t kind                            = 0;
    if (patched) {
        std::memcpy(&frontier, bytes.data() + kRollbackFrontierOffset, 4);
        std::memcpy(&kind, bytes.data() + kRollbackFrontierOffset + 4, 4);
        patched = frontier == 3 && kind == 1;
    }
    if (patched) {
        kind = 0;
        std::memcpy(bytes.data() + kRollbackFrontierOffset + 4, &kind, 4);
    }
    if (!patched) {
        alloc.release();
        return fail("slot-kind did not find the rollback kind field");
    }
    {
        std::ofstream out(meta_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    try {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        if (reopened.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
            alloc.release();
            return fail("misplaced Ladder-in-rollback slot remained hittable");
        }
        if (reopened.snapshot().drops == 0) {
            alloc.release();
            return fail("misplaced checkpoint kind did not increment drops");
        }
    } catch (const std::exception& e) {
        alloc.release();
        std::cerr << "slot-kind reopen threw: " << e.what() << '\n';
        return 1;
    }
    alloc.release();
    return 0;
}

int test_missing_current_hidden_is_not_advertised(ninfer::DeviceContext& ctx,
                                                  ninfer::PagedKVPool& pool) {
    TmpDir dir("hidden-adv");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens(64, 3);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("hidden-advert spill failed");
    }
    const auto prompt = text_prompt(tokens);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("hidden-advert match failed");
    }
    const auto meta = disk.test_load_meta(match->entry_id);
    if (!meta.tail_hidden_valid || meta.current_hidden_id != 0) {
        alloc.release();
        return fail("spill did not store tail_hidden_valid without current_hidden_id");
    }
    const auto host = disk.load_host(match->entry_id);
    if (!host) {
        alloc.release();
        return fail("hidden-advert load_host missed");
    }
    if (!host->tail_hidden_valid) {
        alloc.release();
        return fail("load_host dropped tail_hidden_valid when hidden_bytes is 0");
    }
    ninfer::DeviceBuffer hid(256);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {256});
    auto dest = pool.reserve(4);
    dest.materialize_pages(2, ctx.stream);
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        dest.release();
        alloc.release();
        return fail("hidden-advert claim failed");
    }
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 2;
    target.tail_hidden    = &hidden;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match->entry_id, target);
    bool threw = false;
    try {
        disk.wait_copies();
    } catch (const std::runtime_error&) { threw = true; }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    if (!threw) {
        alloc.release();
        return fail("restore of missing current hidden succeeded");
    }
    alloc.release();
    return 0;
}

bool disk_tree_has_regular_files(const fs::path& root) {
    std::error_code ec;
    if (!fs::exists(root, ec)) { return false; }
    for (auto it = fs::recursive_directory_iterator(root, ec);
         it != fs::recursive_directory_iterator(); ++it) {
        if (it->is_regular_file()) { return true; }
    }
    return false;
}

int test_cancel_create_after_rename_does_not_leak(ninfer::DeviceContext& ctx,
                                                  ninfer::PagedKVPool& pool) {
    TmpDir dir("create-cancel");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens(64, 4);
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        disk.test_arm_stall_after_meta_rename();
        disk.request_idle_spill();
        const auto renamed_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
        while (!disk.test_meta_renamed() && std::chrono::steady_clock::now() < renamed_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!disk.test_meta_renamed()) {
            disk.cancel_idle_spill();
            alloc.release();
            return fail("create-cancel never reached meta rename");
        }
        disk.cancel_idle_spill();
        disk.wait_idle_and_fsync();
        if (disk.snapshot().used_bytes != 0) {
            alloc.release();
            return fail("cancelled Create left billed unique bytes");
        }
        if (disk.plan_match(q36::detail::prefix_query(
                text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
            alloc.release();
            return fail("cancelled Create remained hittable");
        }
        if (disk_tree_has_regular_files(dir.path / "objects")) {
            alloc.release();
            return fail("cancelled Create left object files");
        }
        if (disk_tree_has_regular_files(dir.path / "entries")) {
            alloc.release();
            return fail("cancelled Create left an entry directory");
        }
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (reopened.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
        alloc.release();
        return fail("reopen resurrected a cancelled Create generation");
    }
    if (reopened.snapshot().used_bytes != 0) {
        alloc.release();
        return fail("reopen billed unique bytes for a cancelled Create");
    }
    alloc.release();
    return 0;
}

int test_cancel_branch_after_rename_drops_shared_refs(ninfer::DeviceContext& ctx,
                                                      ninfer::PagedKVPool& pool) {
    TmpDir dir("branch-cancel");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> parent(128, 7);
    std::vector<ninfer::TokenId> child(parent.begin(), parent.begin() + 64);
    child.push_back(99);
    child.resize(70, 11);
    std::uint64_t parent_id       = 0;
    std::uint64_t parent_page     = 0;
    std::uint64_t parent_refs     = 0;
    std::size_t used_after_parent = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_p = capture_tokens(ram, pool, alloc, ctx, parent);
        disk.note_ram_resident(ram_p, 0);
        if (!disk.emergency_spill_ram(ram_p)) {
            alloc.release();
            return fail("branch-cancel parent spill failed");
        }
        const auto match_p = disk.plan_match(q36::detail::prefix_query(
            text_prompt(parent), q36::detail::prefix_hash_chain(text_prompt(parent))));
        if (!match_p) {
            alloc.release();
            return fail("branch-cancel parent match failed");
        }
        parent_id        = match_p->entry_id;
        const auto pages = disk.test_main_page_ids(parent_id);
        if (pages.empty()) {
            alloc.release();
            return fail("branch-cancel parent has no pages");
        }
        parent_page       = pages.front();
        parent_refs       = disk.test_object_refcount(parent_page);
        used_after_parent = disk.snapshot().used_bytes;
        const auto ram_c  = capture_tokens(ram, pool, alloc, ctx, child);
        ram.set_disk_entry_id(ram_c, parent_id);
        disk.note_ram_resident(ram_c, parent_id);
        disk.test_arm_stall_after_meta_rename();
        disk.request_idle_spill();
        const auto renamed_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
        while (!disk.test_meta_renamed() && std::chrono::steady_clock::now() < renamed_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!disk.test_meta_renamed()) {
            disk.cancel_idle_spill();
            alloc.release();
            return fail("branch-cancel never reached meta rename");
        }
        disk.cancel_idle_spill();
        disk.wait_idle_and_fsync();
        if (!disk.test_entry_in_index(parent_id)) {
            alloc.release();
            return fail("cancelled Branch dropped the parent");
        }
        if (disk.test_object_refcount(parent_page) != parent_refs) {
            alloc.release();
            return fail("cancelled Branch leaked shared page refs");
        }
        if (disk.snapshot().used_bytes != used_after_parent) {
            alloc.release();
            return fail("cancelled Branch changed unique-byte billing");
        }
        if (disk.plan_match(q36::detail::prefix_query(
                text_prompt(child), q36::detail::prefix_hash_chain(text_prompt(child)))) &&
            disk
                    .plan_match(q36::detail::prefix_query(
                        text_prompt(child), q36::detail::prefix_hash_chain(text_prompt(child))))
                    .value()
                    .reuse_base >= 70) {
            alloc.release();
            return fail("cancelled Branch remained hittable at the child frontier");
        }
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    const auto hit_p = reopened.plan_match(q36::detail::prefix_query(
        text_prompt(parent), q36::detail::prefix_hash_chain(text_prompt(parent))));
    if (!hit_p || hit_p->entry_id != parent_id) {
        alloc.release();
        return fail("reopen lost the parent after cancelled Branch");
    }
    const auto hit_c = reopened.plan_match(q36::detail::prefix_query(
        text_prompt(child), q36::detail::prefix_hash_chain(text_prompt(child))));
    if (hit_c && hit_c->entry_id != parent_id && hit_c->reuse_base >= 70) {
        alloc.release();
        return fail("reopen resurrected a cancelled Branch generation");
    }
    alloc.release();
    return 0;
}

int test_incomplete_rollback_does_not_poison_ladder_restore(ninfer::DeviceContext& ctx,
                                                            ninfer::PagedKVPool& pool) {
    TmpDir dir("poison-rb");
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 2,
                                                               .conv_channels  = 4,
                                                               .conv_width     = 2,
                                                               .value_heads    = 1,
                                                               .value_head_dim = 4,
                                                               .key_head_dim   = 2,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);
    std::vector<unsigned char> conv(gdn.conv_host_image_bytes(), 0x41);
    std::vector<unsigned char> rec(gdn.recurrent_host_image_bytes(), 0x42);
    gdn.unpack_slot_from_host(0, conv.data(), rec.data(), ctx.stream);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source             = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    ninfer::DeviceBuffer hid(64);
    hid.fill(0x11);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {64});
    source.tail_hidden = &hidden;
    std::vector<unsigned char> hidden_host(64, 0x11);
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier        = 3;
    rollback.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, 3);
    rollback.kind            = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.conv            = conv.data();
    rollback.recurrent       = rec.data();
    rollback.conv_bytes      = conv.size();
    rollback.recurrent_bytes = rec.size();
    ninfer::runtime::kv_tiers::RamLadderHead ladder = rollback;
    ladder.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder;
    ladder.hidden       = hidden_host.data();
    ladder.hidden_bytes = 64;
    source.ladder_heads = {rollback, ladder};
    auto id             = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("poison-rb capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   32ULL << 20, 4096, ninfer::KvDiskCompress::Off, &gdn);
    cfg.hidden_bytes = 64;
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("poison-rb spill failed");
    }
    auto prompt3     = text_prompt({3, 3, 3});
    const auto match = disk.plan_match(
        q36::detail::prefix_query(prompt3, q36::detail::prefix_hash_chain(prompt3)));
    if (!match || match->reuse_base != 3 ||
        match->reuse != ninfer::PrefixReusePath::RestoreContextCheckpoint) {
        alloc.release();
        return fail("poison-rb did not plan the complete Ladder");
    }
    const auto meta = disk.test_load_meta(match->entry_id);
    if (meta.rollback.gdn_id == 0 || meta.rollback.hidden_id != 0 ||
        meta.ladders[0].frontier != 3 || meta.ladders[0].hidden_id == 0) {
        alloc.release();
        return fail("poison-rb did not persist incomplete rollback plus complete Ladder");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier, match->reuse_base,
                    match->reuse)) {
        alloc.release();
        return fail("poison-rb claim of the Ladder failed");
    }
    ninfer::DeviceBuffer hid_out(64);
    ninfer::Tensor hidden_out(hid_out.p, ninfer::DType::U8, {64});
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.tail_hidden    = &hidden_out;
    target.reuse          = match->reuse;
    target.reuse_base     = match->reuse_base;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match->entry_id, target);
    try {
        disk.wait_copies();
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "poison-rb restore threw: " << e.what() << '\n';
        return fail("incomplete rollback poisoned a valid Ladder restore");
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_shutdown_retries_failed_ram_spill(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("shut-retry");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, {4, 5, 6, 7});
    disk.note_ram_resident(ram_id, 0);
    disk.test_arm_crash_before_meta();
    if (disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("injected pre-meta crash still marked the RAM generation durable");
    }
    if (disk.ram_is_durable(ram_id)) {
        alloc.release();
        return fail("failed spill left ram_is_durable true");
    }
    disk.flush_not_durable_ram();
    if (!disk.ram_is_durable(ram_id)) {
        alloc.release();
        return fail("shutdown flush skipped a RAM generation whose prior spill failed");
    }
    const auto prompt = text_prompt({4, 5, 6, 7});
    if (!disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
        alloc.release();
        return fail("shutdown retry did not publish the recovered generation");
    }
    alloc.release();
    return 0;
}

int test_failed_entry_unlink_does_not_resurrect(ninfer::DeviceContext& ctx,
                                                ninfer::PagedKVPool& pool) {
    TmpDir dir("unlink-res");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> parent(128, 7);
    std::vector<ninfer::TokenId> child(parent.begin(), parent.begin() + 64);
    child.push_back(99);
    child.resize(70, 11);
    std::uint64_t parent_id = 0;
    std::uint64_t child_id  = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_p = capture_tokens(ram, pool, alloc, ctx, parent);
        disk.note_ram_resident(ram_p, 0);
        if (!disk.emergency_spill_ram(ram_p)) {
            alloc.release();
            return fail("unlink-res parent spill failed");
        }
        const auto parent_match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(parent), q36::detail::prefix_hash_chain(text_prompt(parent))));
        if (!parent_match) {
            alloc.release();
            return fail("unlink-res parent match failed");
        }
        parent_id = parent_match->entry_id;
        ram.set_disk_entry_id(ram_p, parent_id);
        const auto ram_c = capture_tokens(ram, pool, alloc, ctx, child);
        disk.note_ram_resident(ram_c, parent_id);
        if (!disk.emergency_spill_ram(ram_c)) {
            alloc.release();
            return fail("unlink-res child spill failed");
        }
        const auto child_match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(child), q36::detail::prefix_hash_chain(text_prompt(child))));
        if (!child_match || child_match->entry_id == parent_id) {
            alloc.release();
            return fail("unlink-res child match failed");
        }
        child_id = child_match->entry_id;
        if (!disk.claim(parent_id)) {
            alloc.release();
            return fail("unlink-res claim of parent failed");
        }
        disk.test_arm_fail_entry_unlink();
        if (!disk.test_fifo_evict_one()) {
            disk.release(parent_id);
            alloc.release();
            return fail("unlink-res did not evict the child with injected unlink failure");
        }
        disk.release(parent_id);
        disk.wait_idle_and_fsync();
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    const auto parent_hit = reopened.plan_match(q36::detail::prefix_query(
        text_prompt(parent), q36::detail::prefix_hash_chain(text_prompt(parent))));
    if (!parent_hit || parent_hit->entry_id != parent_id) {
        alloc.release();
        return fail("unlink-res lost the parent generation");
    }
    const auto child_hit = reopened.plan_match(q36::detail::prefix_query(
        text_prompt(child), q36::detail::prefix_hash_chain(text_prompt(child))));
    if (child_hit && child_hit->entry_id == child_id && child_hit->reuse_base >= 70) {
        alloc.release();
        return fail("failed entry-dir unlink resurrected the evicted child");
    }
    alloc.release();
    return 0;
}

int test_oversized_state_object_does_not_abort_restore(ninfer::DeviceContext& ctx,
                                                       ninfer::PagedKVPool& pool) {
    TmpDir dir("huge-state");
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 2,
                                                               .conv_channels  = 4,
                                                               .conv_width     = 2,
                                                               .value_heads    = 1,
                                                               .value_head_dim = 4,
                                                               .key_head_dim   = 2,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);
    std::vector<unsigned char> conv(gdn.conv_host_image_bytes(), 0x41);
    std::vector<unsigned char> rec(gdn.recurrent_host_image_bytes(), 0x42);
    gdn.unpack_slot_from_host(0, conv.data(), rec.data(), ctx.stream);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source             = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    auto id                 = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("huge-state capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096, ninfer::KvDiskCompress::Off, &gdn);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    disk.note_ram_resident(*id, 0);
    if (!disk.emergency_spill_ram(*id)) {
        alloc.release();
        return fail("huge-state spill failed");
    }
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("huge-state match failed");
    }
    const auto meta = disk.test_load_meta(match->entry_id);
    if (meta.current_gdn_id == 0) {
        alloc.release();
        return fail("huge-state did not persist current GDN");
    }
    const auto gdn_loc = packed_object_location(
        dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, meta.current_gdn_id);
    const int fd = gdn_loc ? ::open(gdn_loc->path.c_str(), O_RDWR) : -1;
    if (fd < 0) {
        alloc.release();
        return fail("huge-state could not open the GDN object");
    }
    const int truncated = ::ftruncate(fd, static_cast<off_t>(1ULL << 40));
    ::close(fd);
    if (truncated != 0) {
        alloc.release();
        return fail("huge-state could not extend the GDN object");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("huge-state claim failed");
    }
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text             = &dest;
    target.text_pool        = &pool;
    target.text_dst_pages   = 1;
    target.gdn              = &gdn;
    target.gdn_current_slot = 0;
    target.stream           = ctx.copy_stream;
    disk.restore_device(match->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "huge-state restore hung"); rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "huge-state restore threw: " << e.what() << '\n';
        return fail("oversized state object aborted restore");
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    alloc.release();
    return 0;
}

int test_cancel_create_fsync_does_not_hold_mutex(ninfer::DeviceContext& ctx,
                                                 ninfer::PagedKVPool& pool) {
    TmpDir dir("cancel-fsync");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    std::vector<ninfer::TokenId> tokens(64, 4);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    disk.test_arm_stall_after_meta_rename();
    disk.request_idle_spill();
    if (!wait_pred([&] { return disk.test_meta_renamed(); }, std::chrono::seconds(10))) {
        disk.cancel_idle_spill();
        alloc.release();
        return fail("cancel-fsync never reached meta rename");
    }
    bool entered = false;
    bool prompt  = false;
    {
        UnlockedIoHold fsync(disk, ninfer::runtime::kv_tiers::DiskUnlockedIo::StoreDirFsync);
        std::jthread canceller([&] { disk.cancel_idle_spill(); });
        entered = fsync.entered();
        if (entered) {
            fsync.arm();
            const auto unrelated = text_prompt({1, 2, 3, 4});
            (void)disk.plan_match(
                q36::detail::prefix_query(unrelated, q36::detail::prefix_hash_chain(unrelated)));
            prompt = fsync.disarm();
        }
        fsync.release();
    }
    disk.wait_idle_and_fsync();
    if (!entered) {
        alloc.release();
        return fail("cancel-fsync never reached directory fsync");
    }
    if (!prompt) {
        alloc.release();
        return fail("plan_match waited on cancelled-Create directory fsync");
    }
    alloc.release();
    return 0;
}

int test_refresh_does_not_evict_self_before_commit(ninfer::DeviceContext& ctx,
                                                   ninfer::PagedKVPool& pool) {
    TmpDir dir("refresh-self");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(1, ctx.stream);
    std::vector<ninfer::TokenId> tokens{4, 5, 6, 7};
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   64ULL << 20, 4096);
    std::size_t used = 0;
    std::uint64_t entry_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("refresh-self first spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match) {
            alloc.release();
            return fail("refresh-self first match failed");
        }
        entry_id = match->entry_id;
        used     = disk.snapshot().used_bytes;
        disk.wait_idle_and_fsync();
    }
    cfg.capacity_bytes = used;
    ninfer::DeviceBuffer hid(256);
    hid.fill(0xab);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {256});
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source        = make_source(retained, identity, alloc, pool, ctx.copy_stream, 4);
    source.tail_hidden = &hidden;
    auto ram_id        = capture_or_evict(ram, source);
    if (!ram_id) {
        alloc.release();
        return fail("refresh-self hidden capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    ram.set_disk_entry_id(*ram_id, entry_id);
    disk.note_ram_resident(*ram_id, entry_id);
    disk.test_arm_crash_before_meta();
    (void)disk.emergency_spill_ram(*ram_id);
    if (disk.snapshot().evictions != 0) {
        alloc.release();
        return fail("refresh FIFO-evicted its own committed generation");
    }
    const auto hit = disk.plan_match(q36::detail::prefix_query(
        text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
    if (!hit || hit->entry_id != entry_id) {
        alloc.release();
        return fail("refresh evicted its committed generation before the replacement was durable");
    }
    alloc.release();
    return 0;
}

int test_oversized_host_files_are_skipped_on_open(ninfer::DeviceContext& ctx,
                                                  ninfer::PagedKVPool& pool) {
    auto spill_one = [&](const fs::path& location, std::uint64_t& ledger_id,
                         std::uint64_t& identity_id, std::uint64_t& entry_id) -> int {
        ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
        auto alloc = pool.reserve(2);
        alloc.materialize_pages(1, ctx.stream);
        auto cfg = disk_config(location, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               32ULL << 20, 4096);
        std::vector<ninfer::TokenId> tokens{2, 3, 4, 5};
        {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
            disk.note_ram_resident(ram_id, 0);
            if (!disk.emergency_spill_ram(ram_id)) {
                alloc.release();
                return fail("huge-host spill failed");
            }
            const auto match = disk.plan_match(q36::detail::prefix_query(
                text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
            if (!match) {
                alloc.release();
                return fail("huge-host match failed");
            }
            entry_id        = match->entry_id;
            const auto meta = disk.test_load_meta(entry_id);
            ledger_id       = meta.ledger_id;
            identity_id     = meta.identity_id;
        }
        alloc.release();
        return 0;
    };

    {
        TmpDir dir("huge-ledger");
        std::uint64_t ledger_id = 0, identity_id = 0, entry_id = 0;
        if (const int rc = spill_one(dir.path, ledger_id, identity_id, entry_id); rc != 0) {
            return rc;
        }
        const auto ledger = packed_object_location(
            dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Ledger, ledger_id);
        const int fd = ledger ? ::open(ledger->path.c_str(), O_RDWR) : -1;
        if (fd < 0) { return fail("huge-host could not open the ledger"); }
        const int truncated = ::ftruncate(fd, static_cast<off_t>(1ULL << 40));
        ::close(fd);
        if (truncated != 0) { return fail("huge-host could not extend the ledger"); }
        ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               32ULL << 20, 4096);
        try {
            ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
            if (!reopened.plan_match(q36::detail::prefix_query(
                    text_prompt({2, 3, 4, 5}),
                    q36::detail::prefix_hash_chain(text_prompt({2, 3, 4, 5}))))) {
                return fail("oversized pack tail invalidated its bounded ledger extent");
            }
        } catch (const std::exception& e) {
            std::cerr << "huge-ledger reopen threw: " << e.what() << '\n';
            return fail("oversized ledger aborted Engine construction");
        }
    }
    {
        TmpDir dir("huge-ident");
        std::uint64_t ledger_id = 0, identity_id = 0, entry_id = 0;
        if (const int rc = spill_one(dir.path, ledger_id, identity_id, entry_id); rc != 0) {
            return rc;
        }
        if (identity_id == 0) { return fail("huge-ident stored no identity"); }
        const auto identity = packed_object_location(
            dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Identity, identity_id);
        const int fd = identity ? ::open(identity->path.c_str(), O_RDWR) : -1;
        if (fd < 0) { return fail("huge-host could not open identity"); }
        const int truncated = ::ftruncate(fd, static_cast<off_t>(1ULL << 40));
        ::close(fd);
        if (truncated != 0) { return fail("huge-host could not extend identity"); }
        ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               32ULL << 20, 4096);
        try {
            ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
            if (!reopened.plan_match(q36::detail::prefix_query(
                    text_prompt({2, 3, 4, 5}),
                    q36::detail::prefix_hash_chain(text_prompt({2, 3, 4, 5}))))) {
                return fail("oversized pack tail invalidated its bounded identity extent");
            }
        } catch (const std::exception& e) {
            std::cerr << "huge-ident reopen threw: " << e.what() << '\n';
            return fail("oversized identity aborted Engine construction");
        }
    }
    {
        TmpDir dir("huge-man");
        std::uint64_t ledger_id = 0, identity_id = 0, entry_id = 0;
        if (const int rc = spill_one(dir.path, ledger_id, identity_id, entry_id); rc != 0) {
            return rc;
        }
        std::vector<std::uint8_t> man(16 + 4, 0);
        std::memcpy(man.data(), ninfer::runtime::kv_tiers::kDiskManifestMagic, 8);
        const std::uint32_t version = ninfer::runtime::kv_tiers::kDiskFormatVersion;
        const std::uint32_t n       = 0xffffffffu;
        std::memcpy(man.data() + 8, &version, 4);
        std::memcpy(man.data() + 12, &n, 4);
        {
            std::ofstream out(dir.path / "MANIFEST", std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(man.data()),
                      static_cast<std::streamsize>(man.size()));
        }
        ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               32ULL << 20, 4096);
        try {
            ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
            if (!reopened.plan_match(q36::detail::prefix_query(
                    text_prompt({2, 3, 4, 5}),
                    q36::detail::prefix_hash_chain(text_prompt({2, 3, 4, 5}))))) {
                return fail("torn MANIFEST count did not rebuild from entries/");
            }
        } catch (const std::exception& e) {
            std::cerr << "huge-man reopen threw: " << e.what() << '\n';
            return fail("huge MANIFEST count aborted Engine construction");
        }
    }
    {
        TmpDir dir("huge-meta-n");
        std::uint64_t ledger_id = 0, identity_id = 0, entry_id = 0;
        if (const int rc = spill_one(dir.path, ledger_id, identity_id, entry_id); rc != 0) {
            return rc;
        }
        const auto meta_path = dir.path / "entries" / std::to_string(entry_id) / "meta.bin";
        std::ifstream in(meta_path, std::ios::binary);
        std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                        std::istreambuf_iterator<char>());
        in.close();
        if (bytes.size() < 24) { return fail("huge-meta-n meta.bin is truncated"); }
        const std::uint32_t huge = 0xffffffffu;
        std::memcpy(bytes.data() + bytes.size() - 16, &huge, 4);
        {
            std::ofstream out(meta_path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
        }
        ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               32ULL << 20, 4096);
        try {
            ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
            if (reopened.plan_match(q36::detail::prefix_query(
                    text_prompt({2, 3, 4, 5}),
                    q36::detail::prefix_hash_chain(text_prompt({2, 3, 4, 5}))))) {
                return fail("huge meta page-vector count remained hittable");
            }
        } catch (const std::exception& e) {
            std::cerr << "huge-meta-n reopen threw: " << e.what() << '\n';
            return fail("huge meta page-vector count aborted Engine construction");
        }
    }
    return 0;
}

int test_tombstone_survives_failed_entries_unlink(ninfer::DeviceContext& ctx,
                                                  ninfer::PagedKVPool& pool) {
    TmpDir dir("tombstone");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens(64, 9);
    std::uint64_t entry_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("tombstone spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match) {
            alloc.release();
            return fail("tombstone match failed");
        }
        entry_id = match->entry_id;
        disk.test_arm_fail_entry_unlink();
        if (!disk.test_fifo_evict_one()) {
            alloc.release();
            return fail("tombstone evict failed");
        }
        if (!fs::exists(dir.path / "tombstones" / std::to_string(entry_id))) {
            alloc.release();
            return fail("evict did not write a tombstone outside entries/");
        }
        disk.wait_idle_and_fsync();
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (reopened.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
        alloc.release();
        return fail("failed entries/ unlink resurrected a tombstoned generation");
    }
    alloc.release();
    return 0;
}

int test_text_kv_valid_cannot_hide_short_pages(ninfer::DeviceContext& ctx,
                                               ninfer::PagedKVPool& pool) {
    TmpDir dir("kv-valid");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens(128, 3);
    std::uint64_t entry_id = 0;
    std::size_t page_bytes = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("kv-valid spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match || match->reuse_base != 128) {
            alloc.release();
            return fail("kv-valid match failed");
        }
        entry_id   = match->entry_id;
        page_bytes = disk.test_main_page_ids(entry_id).size() * 8;
        if (page_bytes < 16) {
            alloc.release();
            return fail("kv-valid stored fewer than two main pages");
        }
    }
    const auto meta_path = dir.path / "entries" / std::to_string(entry_id) / "meta.bin";
    std::ifstream in(meta_path, std::ios::binary);
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
    in.close();
    if (bytes.size() < 36 + page_bytes) {
        alloc.release();
        return fail("kv-valid meta.bin is truncated");
    }
    const std::uint32_t one  = 1;
    const std::uint32_t zero = 0;
    std::memcpy(bytes.data() + 32, &one, 4);
    const std::size_t counts = bytes.size() - page_bytes - 8;
    std::memcpy(bytes.data() + counts, &one, 4);
    std::memcpy(bytes.data() + counts + 4, &zero, 4);
    bytes.resize(counts + 8 + 8);
    {
        std::ofstream out(meta_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (reopened.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
        alloc.release();
        return fail("short page vector hidden by text_kv_valid remained hittable");
    }
    alloc.release();
    return 0;
}

int test_tombstone_does_not_poison_reused_ids(ninfer::DeviceContext& ctx,
                                              ninfer::PagedKVPool& pool) {
    TmpDir dir("tomb-reuse");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> first(64, 9);
    std::vector<ninfer::TokenId> second(64, 11);
    std::uint64_t first_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, first);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("tomb-reuse first spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(first), q36::detail::prefix_hash_chain(text_prompt(first))));
        if (!match) {
            alloc.release();
            return fail("tomb-reuse first match failed");
        }
        first_id = match->entry_id;
        disk.test_arm_fail_entry_unlink();
        if (!disk.test_fifo_evict_one()) {
            alloc.release();
            return fail("tomb-reuse evict failed");
        }
    }
    std::uint64_t second_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, second);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("tomb-reuse second spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(second), q36::detail::prefix_hash_chain(text_prompt(second))));
        if (!match) {
            alloc.release();
            return fail("tomb-reuse second match failed");
        }
        second_id = match->entry_id;
        if (second_id == first_id) {
            alloc.release();
            return fail("new spill reused a tombstoned entry id");
        }
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (reopened.plan_match(q36::detail::prefix_query(
            text_prompt(first), q36::detail::prefix_hash_chain(text_prompt(first))))) {
        alloc.release();
        return fail("tombstoned first generation was resurrected");
    }
    if (!reopened.plan_match(q36::detail::prefix_query(
            text_prompt(second), q36::detail::prefix_hash_chain(text_prompt(second))))) {
        alloc.release();
        return fail("new generation after a leftover tombstone was not hittable");
    }
    alloc.release();
    return 0;
}

int test_listed_tombstone_is_not_loaded(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("tomb-listed");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens(64, 9);
    const auto man = dir.path / "MANIFEST";
    const auto bak = dir.path / "MANIFEST.bak";
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("tomb-listed spill failed");
        }
        disk.wait_idle_and_fsync();
        fs::copy_file(man, bak);
        disk.test_arm_fail_entry_unlink();
        if (!disk.test_fifo_evict_one()) {
            alloc.release();
            return fail("tomb-listed evict failed");
        }
    }
    fs::copy_file(bak, man, fs::copy_options::overwrite_existing);
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (reopened.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
        alloc.release();
        return fail("stale MANIFEST resurrected a tombstoned generation");
    }
    alloc.release();
    return 0;
}

int test_tombstone_write_failure_does_not_unlink(ninfer::DeviceContext& ctx,
                                                 ninfer::PagedKVPool& pool) {
    TmpDir dir("tomb-fail");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens(64, 9);
    std::uint64_t entry_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("tomb-fail spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match) {
            alloc.release();
            return fail("tomb-fail match failed");
        }
        entry_id = match->entry_id;
        disk.test_arm_fail_tombstone();
        if (disk.test_fifo_evict_one()) {
            alloc.release();
            return fail("evict succeeded without a durable tombstone");
        }
        if (!fs::exists(dir.path / "entries" / std::to_string(entry_id) / "meta.bin")) {
            alloc.release();
            return fail("tombstone write failure still destroyed the entry directory");
        }
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (!reopened.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
        alloc.release();
        return fail("generation unlinked without a durable tombstone was lost");
    }
    alloc.release();
    return 0;
}

int test_rollback_after_rename_keeps_previous(ninfer::DeviceContext& ctx,
                                              ninfer::PagedKVPool& pool) {
    TmpDir dir("rollback-rename");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> aligned(64, 4);
    std::vector<ninfer::TokenId> extended = aligned;
    extended.push_back(0);
    extended.resize(128, 5);
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_b = capture_tokens(ram, pool, alloc, ctx, aligned);
        disk.note_ram_resident(ram_b, 0);
        if (!disk.emergency_spill_ram(ram_b)) {
            alloc.release();
            return fail("rollback-rename spill of B failed");
        }
        const auto match_b = disk.plan_match(q36::detail::prefix_query(
            text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
        if (!match_b) {
            alloc.release();
            return fail("rollback-rename match of B failed");
        }
        const auto ram_d = capture_tokens(ram, pool, alloc, ctx, extended);
        ram.set_disk_entry_id(ram_d, match_b->entry_id);
        disk.note_ram_resident(ram_d, match_b->entry_id);
        disk.test_arm_stall_after_meta_rename();
        disk.test_arm_fail_after_rollback_rename();
        disk.request_idle_spill();
        const auto renamed_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
        while (!disk.test_meta_renamed() && std::chrono::steady_clock::now() < renamed_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!disk.test_meta_renamed()) {
            disk.cancel_idle_spill();
            alloc.release();
            return fail("rollback-rename never reached meta rename");
        }
        disk.cancel_idle_spill();
        disk.wait_idle_and_fsync();
        const auto live128 = disk.plan_match(q36::detail::prefix_query(
            text_prompt(extended), q36::detail::prefix_hash_chain(text_prompt(extended))));
        if (live128 && live128->reuse_base == 128) {
            alloc.release();
            return fail("post-rollback-rename failure published the new generation in memory");
        }
        if (!packed_object_location(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main,
                                    disk.test_main_page_ids(match_b->entry_id).front())) {
            alloc.release();
            return fail("uncertain rollback durability deleted objects of the new generation");
        }
        if (disk.test_disk_io_pins(match_b->entry_id) != 0) {
            alloc.release();
            return fail("uncertain rollback leaked a disk I/O pin");
        }
        if (!ram.evict_one_unpinned(ram_d)) {
            alloc.release();
            return fail("uncertain rollback leaked a RAM I/O pin");
        }
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    const auto hit64  = reopened.plan_match(q36::detail::prefix_query(
        text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
    const auto hit128 = reopened.plan_match(q36::detail::prefix_query(
        text_prompt(extended), q36::detail::prefix_hash_chain(text_prompt(extended))));
    if (!hit64 || hit64->reuse_base != 64) {
        alloc.release();
        return fail("rollback after rename did not keep the previous generation");
    }
    if (hit128 && hit128->reuse_base == 128) {
        alloc.release();
        return fail("rollback after rename left the new generation hittable");
    }
    alloc.release();
    return 0;
}

int test_wrong_hidden_size_is_skipped(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("hidden-sz");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    ninfer::DeviceBuffer hid(64);
    hid.fill(0x11);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {64});
    source.tail_hidden = &hidden;
    auto id            = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("hidden-sz capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   32ULL << 20, 4096);
    cfg.hidden_bytes = 64;
    std::uint64_t hidden_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        disk.note_ram_resident(*id, 0);
        if (!disk.emergency_spill_ram(*id)) {
            alloc.release();
            return fail("hidden-sz spill failed");
        }
        const auto match = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match) {
            alloc.release();
            return fail("hidden-sz match failed");
        }
        hidden_id = disk.test_load_meta(match->entry_id).current_hidden_id;
        if (hidden_id == 0) {
            alloc.release();
            return fail("hidden-sz did not persist tail hidden");
        }
    }
    std::vector<std::uint8_t> hdr(ninfer::runtime::kv_tiers::kDiskCodecHeaderBytes);
    if (!packed_read_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, hidden_id,
                            hdr.data(), hdr.size())) {
        alloc.release();
        return fail("hidden-sz state object is truncated");
    }
    const std::uint64_t wrong = 8;
    std::memcpy(hdr.data() + 4, &wrong, 8);
    std::memcpy(hdr.data() + 12, &wrong, 8);
    if (!packed_write_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, hidden_id,
                             hdr.data(), hdr.size())) {
        return fail("hidden-sz could not patch pack");
    }
    try {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        if (reopened.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
            alloc.release();
            return fail("wrong hidden decoded size remained hittable");
        }
    } catch (const std::exception& e) {
        alloc.release();
        std::cerr << "hidden-sz reopen threw: " << e.what() << '\n';
        return fail("wrong hidden decoded size aborted Engine construction");
    }
    alloc.release();
    return 0;
}

int test_huge_identity_token_count_is_skipped(ninfer::DeviceContext& ctx,
                                              ninfer::PagedKVPool& pool) {
    TmpDir dir("ident-cnt");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens{2, 3, 4, 5};
    std::uint64_t identity_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("ident-cnt spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match) {
            alloc.release();
            return fail("ident-cnt match failed");
        }
        identity_id = disk.test_load_meta(match->entry_id).identity_id;
        if (identity_id == 0) {
            alloc.release();
            return fail("ident-cnt stored no identity");
        }
    }
    const std::uint32_t huge = 0xffffffffu;
    std::uint32_t item_count = 0;
    std::array<std::uint8_t, 8> identity_hdr{};
    std::memcpy(identity_hdr.data(), &huge, 4);
    std::memcpy(identity_hdr.data() + 4, &item_count, 4);
    if (!packed_write_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Identity,
                             identity_id, identity_hdr.data(), identity_hdr.size())) {
        alloc.release();
        return fail("ident-cnt could not patch pack");
    }
    try {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        if (reopened.plan_match(q36::detail::prefix_query(
                text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
            alloc.release();
            return fail("huge identity token count remained hittable");
        }
    } catch (const std::exception& e) {
        alloc.release();
        std::cerr << "ident-cnt reopen threw: " << e.what() << '\n';
        return fail("huge identity token count aborted Engine construction");
    }
    alloc.release();
    return 0;
}

int test_huge_compressed_size_is_skipped(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("huge-cmp");
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 2,
                                                               .conv_channels  = 4,
                                                               .conv_width     = 2,
                                                               .value_heads    = 1,
                                                               .value_head_dim = 4,
                                                               .key_head_dim   = 2,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);
    std::vector<unsigned char> conv(gdn.conv_host_image_bytes(), 0x41);
    std::vector<unsigned char> rec(gdn.recurrent_host_image_bytes(), 0x42);
    gdn.unpack_slot_from_host(0, conv.data(), rec.data(), ctx.stream);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source             = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    auto id                 = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("huge-cmp capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096, ninfer::KvDiskCompress::Off, &gdn);
    std::uint64_t gdn_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        disk.note_ram_resident(*id, 0);
        if (!disk.emergency_spill_ram(*id)) {
            alloc.release();
            return fail("huge-cmp spill failed");
        }
        const auto match = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match) {
            alloc.release();
            return fail("huge-cmp match failed");
        }
        gdn_id = disk.test_load_meta(match->entry_id).current_gdn_id;
        if (gdn_id == 0) {
            alloc.release();
            return fail("huge-cmp did not persist current GDN");
        }
    }
    std::vector<std::uint8_t> hdr(ninfer::runtime::kv_tiers::kDiskCodecHeaderBytes);
    if (!packed_read_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, gdn_id,
                            hdr.data(), hdr.size())) {
        alloc.release();
        return fail("huge-cmp state object is truncated");
    }
    const std::uint64_t huge_cmp = (64ULL << 20) + 1;
    std::memcpy(hdr.data() + 12, &huge_cmp, 8);
    if (!packed_write_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::State, gdn_id,
                             hdr.data(), hdr.size())) {
        return fail("huge-cmp could not patch pack");
    }
    try {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        if (reopened.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
            alloc.release();
            return fail("huge compressed size remained hittable");
        }
    } catch (const std::exception& e) {
        alloc.release();
        std::cerr << "huge-cmp reopen threw: " << e.what() << '\n';
        return fail("huge compressed size aborted Engine construction");
    }
    alloc.release();
    return 0;
}

int test_index_scan_is_capped(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("scan-cap");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens{2, 3, 4, 5};
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("scan-cap spill failed");
        }
    }
    for (int i = 10; i < 30; ++i) {
        fs::create_directories(dir.path / "entries" / std::to_string(i));
    }
    cfg.max_index_entries = 2;
    try {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        if (!reopened.plan_match(q36::detail::prefix_query(
                text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
            alloc.release();
            return fail("capped index scan dropped the committed generation");
        }
    } catch (const std::exception& e) {
        alloc.release();
        std::cerr << "scan-cap reopen threw: " << e.what() << '\n';
        return fail("capped index scan aborted Engine construction");
    }
    alloc.release();
    return 0;
}

int test_tombstone_survives_until_manifest_persist(ninfer::DeviceContext& ctx,
                                                   ninfer::PagedKVPool& pool) {
    TmpDir dir("tomb-persist");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens(64, 9);
    std::uint64_t entry_id = 0;
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("tomb-persist spill failed");
    }
    const auto match = disk.plan_match(q36::detail::prefix_query(
        text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
    if (!match) {
        alloc.release();
        return fail("tomb-persist match failed");
    }
    entry_id = match->entry_id;
    if (!disk.test_fifo_evict_one_unpersisted()) {
        alloc.release();
        return fail("tomb-persist evict failed");
    }
    if (!fs::exists(dir.path / "tombstones" / std::to_string(entry_id))) {
        alloc.release();
        return fail("tombstone was cleared before MANIFEST exclusion");
    }
    if (fs::exists(dir.path / "entries" / std::to_string(entry_id) / "meta.bin")) {
        alloc.release();
        return fail("tomb-persist left the entry directory");
    }
    alloc.release();
    return 0;
}

int test_capped_extra_object_ids_are_not_reused(ninfer::DeviceContext& ctx,
                                                ninfer::PagedKVPool& pool) {
    TmpDir dir("obj-hw");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::vector<ninfer::TokenId> first{2, 3, 4, 5};
    std::uint64_t high_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, first);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("obj-hw first spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(first), q36::detail::prefix_hash_chain(text_prompt(first))));
        if (!match) {
            alloc.release();
            return fail("obj-hw first match failed");
        }
        const auto pages = disk.test_main_page_ids(match->entry_id);
        if (pages.empty()) {
            alloc.release();
            return fail("obj-hw stored no main pages");
        }
        high_id = 0;
        for (std::uint64_t id : pages) { high_id = std::max(high_id, id); }
    }
    fs::create_directories(dir.path / "entries" / "99");
    cfg.max_index_entries = 1;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id =
            capture_tokens(ram, pool, alloc, ctx, std::vector<ninfer::TokenId>{9, 8, 7, 6});
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("obj-hw second spill failed");
        }
    }
    cfg.max_index_entries = 4096;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt({9, 8, 7, 6}), q36::detail::prefix_hash_chain(text_prompt({9, 8, 7, 6}))));
        if (!match) {
            alloc.release();
            return fail("capped high-water spill did not reopen");
        }
        const auto ids = disk.test_main_page_ids(match->entry_id);
        if (ids.empty() || *std::min_element(ids.begin(), ids.end()) <= high_id) {
            alloc.release();
            return fail("object-map high-water reused an id after capped reopen");
        }
    }
    if (packed_object_location(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main,
                               high_id + 1)) {
        alloc.release();
        return fail("object-map fabricated an uncommitted high-water object");
    }
    alloc.release();
    return 0;
}

int test_failed_object_write_does_not_leak(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("obj-fail");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg        = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                  32ULL << 20, 4096);
    auto count_main = [&] {
        std::size_t n = 0;
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(dir.path / "objects" / "main", ec)) {
            if (entry.is_regular_file()) { ++n; }
        }
        return n;
    };
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    const auto ram_id =
        capture_tokens(ram, pool, alloc, ctx, std::vector<ninfer::TokenId>{2, 3, 4, 5});
    disk.note_ram_resident(ram_id, 0);
    disk.test_arm_fail_object_write();
    const bool spilled = disk.emergency_spill_ram(ram_id);
    if (spilled) {
        alloc.release();
        return fail("injected object write failure still committed");
    }
    if (count_main() != 0) {
        alloc.release();
        return fail("failed object write left an unpublished main object");
    }
    alloc.release();
    return 0;
}

int test_kind_conflict_is_skipped(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("kind-col");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens{2, 3, 4, 5};
    std::uint64_t entry_id = 0;
    std::uint64_t page_id  = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("kind-col spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match) {
            alloc.release();
            return fail("kind-col match failed");
        }
        entry_id         = match->entry_id;
        const auto pages = disk.test_main_page_ids(entry_id);
        if (pages.empty()) {
            alloc.release();
            return fail("kind-col stored no main pages");
        }
        page_id = pages.front();
    }
    std::vector<std::uint8_t> blob(ninfer::runtime::kv_tiers::kDiskCodecHeaderBytes + 8, 0);
    blob[0] = 0;
    blob[1] = static_cast<std::uint8_t>(ninfer::runtime::kv_tiers::DiskStateKind::TailHidden);
    const std::uint64_t eight = 8;
    std::memcpy(blob.data() + 4, &eight, 8);
    std::memcpy(blob.data() + 12, &eight, 8);
    {
        std::ofstream out(dir.path / "objects" / "state" / std::to_string(page_id),
                          std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(blob.data()),
                  static_cast<std::streamsize>(blob.size()));
    }
    const auto meta_path = dir.path / "entries" / std::to_string(entry_id) / "meta.bin";
    std::ifstream in(meta_path, std::ios::binary);
    std::vector<std::uint8_t> meta((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
    in.close();
    // encode_meta: magic 8, version u32, then packed scalars through identity_id at
    // byte 100, current_gdn_id at 108, current_hidden_id at 116.
    constexpr std::size_t kCurrentHiddenIdOff = 116;
    if (meta.size() < kCurrentHiddenIdOff + 8) {
        alloc.release();
        return fail("kind-col meta.bin is truncated");
    }
    std::memcpy(meta.data() + kCurrentHiddenIdOff, &page_id, 8);
    {
        std::ofstream out(meta_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(meta.data()),
                  static_cast<std::streamsize>(meta.size()));
    }
    try {
        ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
        if (reopened.plan_match(q36::detail::prefix_query(
                text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
            alloc.release();
            return fail("conflicting object-kind namespaces remained hittable");
        }
    } catch (const std::exception& e) {
        alloc.release();
        std::cerr << "kind-col reopen threw: " << e.what() << '\n';
        return fail("kind conflict aborted Engine construction");
    }
    alloc.release();
    return 0;
}

int test_short_text_kv_valid_is_skipped(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("kv-short");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens(128, 3);
    std::uint64_t entry_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("kv-short spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match || match->reuse_base != 128) {
            alloc.release();
            return fail("kv-short match failed");
        }
        entry_id = match->entry_id;
    }
    const auto meta_path = dir.path / "entries" / std::to_string(entry_id) / "meta.bin";
    std::ifstream in(meta_path, std::ios::binary);
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
    in.close();
    if (bytes.size() < 36) {
        alloc.release();
        return fail("kv-short meta.bin is truncated");
    }
    const std::uint32_t one = 1;
    std::memcpy(bytes.data() + 32, &one, 4);
    {
        std::ofstream out(meta_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (reopened.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
        alloc.release();
        return fail("text_kv_valid shorter than execution_frontier remained hittable");
    }
    alloc.release();
    return 0;
}

int test_skipped_corrupt_ids_do_not_poison_valid_entry(ninfer::DeviceContext& ctx,
                                                       ninfer::PagedKVPool& pool) {
    TmpDir dir("skip-poison");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> long_chat(80, 1);
    std::vector<ninfer::TokenId> short_chat{9, 8, 7, 6};
    std::uint64_t long_id    = 0;
    std::uint64_t short_page = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_long = capture_tokens(ram, pool, alloc, ctx, long_chat);
        disk.note_ram_resident(ram_long, 0);
        if (!disk.emergency_spill_ram(ram_long)) {
            alloc.release();
            return fail("skip-poison long spill failed");
        }
        const auto long_match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(long_chat), q36::detail::prefix_hash_chain(text_prompt(long_chat))));
        if (!long_match) {
            alloc.release();
            return fail("skip-poison long match failed");
        }
        long_id              = long_match->entry_id;
        const auto ram_short = capture_tokens(ram, pool, alloc, ctx, short_chat);
        disk.note_ram_resident(ram_short, 0);
        if (!disk.emergency_spill_ram(ram_short)) {
            alloc.release();
            return fail("skip-poison short spill failed");
        }
        const auto short_match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(short_chat), q36::detail::prefix_hash_chain(text_prompt(short_chat))));
        if (!short_match) {
            alloc.release();
            return fail("skip-poison short match failed");
        }
        const auto pages = disk.test_main_page_ids(short_match->entry_id);
        if (pages.empty()) {
            alloc.release();
            return fail("skip-poison short stored no main pages");
        }
        short_page = pages.front();
    }
    const auto meta_path = dir.path / "entries" / std::to_string(long_id) / "meta.bin";
    std::ifstream in(meta_path, std::ios::binary);
    std::vector<std::uint8_t> meta((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
    in.close();
    constexpr std::size_t kCurrentHiddenIdOff = 116;
    if (meta.size() < kCurrentHiddenIdOff + 8) {
        alloc.release();
        return fail("skip-poison meta.bin is truncated");
    }
    std::memcpy(meta.data() + kCurrentHiddenIdOff, &short_page, 8);
    {
        std::ofstream out(meta_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(meta.data()),
                  static_cast<std::streamsize>(meta.size()));
    }
    cfg.max_context = 16;
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (!reopened.plan_match(q36::detail::prefix_query(
            text_prompt(short_chat), q36::detail::prefix_hash_chain(text_prompt(short_chat))))) {
        alloc.release();
        return fail("valid entry was poisoned by a skipped too-long tree");
    }
    alloc.release();
    return 0;
}

int test_eviction_reclaims_pack_extent(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("unlink-obj");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens{2, 3, 4, 5};
    std::uint64_t entry_id = 0;
    std::uint64_t page_id  = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("unlink-obj spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match) {
            alloc.release();
            return fail("unlink-obj match failed");
        }
        entry_id         = match->entry_id;
        const auto pages = disk.test_main_page_ids(entry_id);
        if (pages.empty()) {
            alloc.release();
            return fail("unlink-obj stored no main pages");
        }
        page_id = pages.front();
        if (!disk.test_fifo_evict_one()) {
            alloc.release();
            return fail("unlink-obj evict failed");
        }
        const auto location = packed_object_location(
            dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, page_id);
        if (location) {
            alloc.release();
            return fail("packed eviction retained a retired object mapping");
        }
    }
    if (fs::exists(dir.path / "tombstones" / std::to_string(entry_id))) {
        alloc.release();
        return fail("packed eviction left a completed tombstone");
    }
    const auto location =
        packed_object_location(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, page_id);
    if (location) {
        alloc.release();
        return fail("packed eviction retained a dead extent mapping");
    }
    alloc.release();
    return 0;
}

int test_ledger_frontier_must_be_execution_plus_one(ninfer::DeviceContext& ctx,
                                                    ninfer::PagedKVPool& pool) {
    TmpDir dir("ledger-f");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens{2, 3, 4, 5};
    std::uint64_t entry_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("ledger-f spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match) {
            alloc.release();
            return fail("ledger-f match failed");
        }
        entry_id = match->entry_id;
        if (disk.test_load_meta(entry_id).ledger_frontier != 5) {
            alloc.release();
            return fail("ledger-f spill did not store execution_frontier+1");
        }
    }
    const auto meta_path = dir.path / "entries" / std::to_string(entry_id) / "meta.bin";
    std::ifstream in(meta_path, std::ios::binary);
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
    in.close();
    if (bytes.size() < 28) {
        alloc.release();
        return fail("ledger-f meta.bin is truncated");
    }
    const std::uint32_t four = 4;
    std::memcpy(bytes.data() + 24, &four, 4);
    {
        std::ofstream out(meta_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (reopened.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
        alloc.release();
        return fail("ledger_frontier == execution_frontier remained hittable");
    }
    alloc.release();
    return 0;
}

int test_mtp_frontier_beyond_valid_backend_is_not_reused(ninfer::DeviceContext& ctx) {
    auto text_plan = plan_paged_cache(8, 8, 2, {{ninfer::DType::I8, 64, 2}});
    ninfer::DeviceArena text_arena(text_plan.bytes);
    ninfer::PagedKVPool text({text_arena.base(), text_arena.capacity()}, text_plan.layout);
    auto backend_plan = plan_paged_cache(8, 8, 2, {{ninfer::DType::I8, 64, 2}});
    ninfer::DeviceArena backend_arena(backend_plan.bytes);
    ninfer::PagedKVPool backend({backend_arena.base(), backend_arena.capacity()},
                                backend_plan.layout);
    auto text_alloc    = text.reserve(4);
    auto backend_alloc = backend.reserve(4);
    text_alloc.materialize_pages(3, ctx.stream);
    backend_alloc.materialize_pages(1, ctx.stream);
    fill_logical_pages(text, text_alloc, 67);
    fill_logical_pages(backend, backend_alloc, 91);
    TmpDir dir("mtp-short");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    std::vector<ninfer::TokenId> t129(129, 42);
    auto prompt   = text_prompt(t129);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source         = make_source(retained, identity, text_alloc, text, ctx.copy_stream, 129);
    source.mtp_kv_valid = 64;
    source.backend      = &backend_alloc;
    source.backend_pool = &backend;
    auto id             = capture_or_evict(ram, source);
    if (!id) {
        text_alloc.release();
        backend_alloc.release();
        return fail("mtp-short capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    auto cfg = disk_config(dir.path, ram, text, &backend, ninfer::SpeculativeBackend::Mtp,
                           64ULL << 20, 4096);
    const ninfer::runtime::kv_tiers::ReuseBackendPolicy policy{ninfer::SpeculativeBackend::Mtp,
                                                               true, false};
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
        disk.note_ram_resident(*id, 0);
        if (!disk.emergency_spill_ram(*id)) {
            text_alloc.release();
            backend_alloc.release();
            return fail("mtp-short spill failed");
        }
        const auto match = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt), policy));
        if (match) {
            text_alloc.release();
            backend_alloc.release();
            return fail("MTP frontier beyond valid backend was reusable before reopen");
        }
        if (disk.test_backend_page_ids(ram.load_host(*id).disk_entry_id).size() != 1) {
            text_alloc.release();
            backend_alloc.release();
            return fail("mtp-short did not store one backend page");
        }
    }
    auto cfg2 = disk_config(dir.path, ram, text, &backend, ninfer::SpeculativeBackend::Mtp,
                            64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg2);
    if (reopened.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt), policy))) {
        text_alloc.release();
        backend_alloc.release();
        return fail("MTP frontier beyond valid backend was reusable after reopen");
    }
    text_alloc.release();
    backend_alloc.release();
    return 0;
}

int test_fingerprint_state_over_64mib_is_accepted(ninfer::DeviceContext& ctx,
                                                  ninfer::PagedKVPool& pool) {
    TmpDir dir("big-state");
    constexpr std::uint64_t hidden_bytes = 65ULL << 20;
    ninfer::runtime::kv_tiers::KVRamCache ram(192ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    fill_logical_pages(pool, alloc, 0x91);
    ninfer::DeviceBuffer hidden_storage(hidden_bytes);
    hidden_storage.fill(0x6d);
    ninfer::Tensor hidden(hidden_storage.p, ninfer::DType::U8,
                          {static_cast<std::int64_t>(hidden_bytes)});
    auto cfg         = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   512ULL << 20, 4096);
    cfg.hidden_bytes = hidden_bytes;
    const std::vector<ninfer::TokenId> tokens_a(64, 73);
    const std::vector<ninfer::TokenId> tokens_b(64, 89);
    std::uint64_t entry_b = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_a = capture_tokens_hidden(ram, pool, alloc, ctx, tokens_a, hidden);
        disk.note_ram_resident(ram_a, 0);
        if (!disk.emergency_spill_ram(ram_a)) {
            alloc.release();
            return fail("big-state spill A failed");
        }
        const auto ram_b = capture_tokens_hidden(ram, pool, alloc, ctx, tokens_b, hidden);
        disk.note_ram_resident(ram_b, 0);
        if (!disk.emergency_spill_ram(ram_b)) {
            alloc.release();
            return fail("big-state spill B failed");
        }
        const auto match_b = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens_b), q36::detail::prefix_hash_chain(text_prompt(tokens_b))));
        if (!match_b) {
            alloc.release();
            return fail("big-state match B failed");
        }
        entry_b = match_b->entry_id;
        if (!disk.test_fifo_evict_one()) {
            alloc.release();
            return fail("big-state could not evict A");
        }
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    const auto prompt_b = text_prompt(tokens_b);
    const auto match_b  = reopened.plan_match(
        q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
    if (!match_b || match_b->entry_id != entry_b) {
        alloc.release();
        return fail("big-state reopen lost B");
    }
    ninfer::DeviceBuffer hidden_out_storage(hidden_bytes);
    hidden_out_storage.fill(0);
    ninfer::Tensor hidden_out(hidden_out_storage.p, ninfer::DType::U8,
                              {static_cast<std::int64_t>(hidden_bytes)});
    auto dest = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.tail_hidden    = &hidden_out;
    target.stream         = ctx.copy_stream;
    if (!reopened.claim(match_b->entry_id, match_b->hash_f, match_b->execution_frontier)) {
        dest.release();
        alloc.release();
        return fail("big-state compacted entry claim failed");
    }
    reopened.restore_device(match_b->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(reopened, ctx, "big-state restore hung"); rc != 0) {
            reopened.release(match_b->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        reopened.release(match_b->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "big-state restore threw: " << e.what() << '\n';
        return 1;
    }
    ctx.synchronize_all();
    unsigned char first = 0;
    unsigned char last  = 0;
    CUDA_CHECK(cudaMemcpy(&first, hidden_out_storage.p, 1, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&last,
                          static_cast<unsigned char*>(hidden_out_storage.p) + hidden_bytes - 1, 1,
                          cudaMemcpyDeviceToHost));
    reopened.cancel_restore();
    reopened.release(match_b->entry_id);
    dest.release();
    if (first != 0x6d || last != 0x6d) {
        alloc.release();
        return fail("big-state compact/reopen restore corrupted hidden state");
    }
    alloc.release();
    return 0;
}

int test_torn_tombstone_does_not_drop_entry(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("torn-tomb");
    ninfer::runtime::kv_tiers::KVRamCache ram(16ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(1, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens{2, 3, 4, 5};
    std::uint64_t entry_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
        disk.note_ram_resident(ram_id, 0);
        if (!disk.emergency_spill_ram(ram_id)) {
            alloc.release();
            return fail("torn-tomb spill failed");
        }
        const auto match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
        if (!match) {
            alloc.release();
            return fail("torn-tomb match failed");
        }
        entry_id = match->entry_id;
    }
    fs::create_directories(dir.path / "tombstones");
    {
        std::ofstream out(dir.path / "tombstones" / std::to_string(entry_id),
                          std::ios::binary | std::ios::trunc);
        out.write("xx", 2);
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (!reopened.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
        alloc.release();
        return fail("torn tombstone discarded a committed generation");
    }
    alloc.release();
    return 0;
}

int test_too_long_corrupt_identity_is_not_skipped(ninfer::DeviceContext& ctx,
                                                  ninfer::PagedKVPool& pool) {
    TmpDir dir("skip-ident");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> long_chat(80, 1);
    std::vector<ninfer::TokenId> short_chat{9, 8, 7, 6};
    std::uint64_t long_id     = 0;
    std::uint64_t identity_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_long = capture_tokens(ram, pool, alloc, ctx, long_chat);
        disk.note_ram_resident(ram_long, 0);
        if (!disk.emergency_spill_ram(ram_long)) {
            alloc.release();
            return fail("skip-ident long spill failed");
        }
        const auto long_match = disk.plan_match(q36::detail::prefix_query(
            text_prompt(long_chat), q36::detail::prefix_hash_chain(text_prompt(long_chat))));
        if (!long_match) {
            alloc.release();
            return fail("skip-ident long match failed");
        }
        long_id              = long_match->entry_id;
        identity_id          = disk.test_load_meta(long_id).identity_id;
        const auto ram_short = capture_tokens(ram, pool, alloc, ctx, short_chat);
        disk.note_ram_resident(ram_short, 0);
        if (!disk.emergency_spill_ram(ram_short)) {
            alloc.release();
            return fail("skip-ident short spill failed");
        }
    }
    const char junk[16] = {static_cast<char>(0xff)};
    if (!packed_write_prefix(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Identity,
                             identity_id, junk, sizeof(junk))) {
        alloc.release();
        return fail("skip-ident could not corrupt packed identity");
    }
    cfg.max_context = 16;
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (reopened.test_skipped_count() != 0) {
        alloc.release();
        return fail("corrupt too-long identity was installed as a skipped tree");
    }
    if (!reopened.plan_match(q36::detail::prefix_query(
            text_prompt(short_chat), q36::detail::prefix_hash_chain(text_prompt(short_chat))))) {
        alloc.release();
        return fail("valid sibling was lost after a corrupt too-long identity");
    }
    alloc.release();
    return 0;
}

int test_stale_manifest_extras_keep_entry_id_order(ninfer::DeviceContext& ctx,
                                                   ninfer::PagedKVPool& pool) {
    TmpDir dir("extra-fifo");
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> first(64, 9);
    std::vector<ninfer::TokenId> second(64, 11);
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_a = capture_tokens(ram, pool, alloc, ctx, first);
        disk.note_ram_resident(ram_a, 0);
        if (!disk.emergency_spill_ram(ram_a)) {
            alloc.release();
            return fail("extra-fifo first spill failed");
        }
        const auto ram_b = capture_tokens(ram, pool, alloc, ctx, second);
        disk.note_ram_resident(ram_b, 0);
        if (!disk.emergency_spill_ram(ram_b)) {
            alloc.release();
            return fail("extra-fifo second spill failed");
        }
    }
    std::vector<std::uint8_t> empty_manifest(16, 0);
    std::memcpy(empty_manifest.data(), ninfer::runtime::kv_tiers::kDiskManifestMagic, 8);
    const std::uint32_t version = ninfer::runtime::kv_tiers::kDiskFormatVersion;
    std::memcpy(empty_manifest.data() + 8, &version, 4);
    {
        std::ofstream out(dir.path / "MANIFEST", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(empty_manifest.data()),
                  static_cast<std::streamsize>(empty_manifest.size()));
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (!reopened.test_fifo_evict_one()) {
        alloc.release();
        return fail("extra-fifo evict failed");
    }
    if (reopened.plan_match(q36::detail::prefix_query(
            text_prompt(first), q36::detail::prefix_hash_chain(text_prompt(first))))) {
        alloc.release();
        return fail("stale-MANIFEST extras evicted the newer extra first");
    }
    if (!reopened.plan_match(q36::detail::prefix_query(
            text_prompt(second), q36::detail::prefix_hash_chain(text_prompt(second))))) {
        alloc.release();
        return fail("stale-MANIFEST extras did not keep the newer extra");
    }
    alloc.release();
    return 0;
}

std::atomic<int> startup_fault_stage{-1};
std::atomic<int> startup_fault_after{0};
std::atomic<bool> startup_fault_armed{false};
std::atomic<bool> startup_worker_entered{false};
std::atomic<bool> startup_worker_timeout{false};

void inject_startup_allocation(int stage) {
    if (stage == 6 && startup_fault_stage.load() == 5) {
        fail_disk_caller_allocations = false;
        return;
    }
    if (stage == 3 && startup_fault_stage.load() == 2) {
        // The caller cannot take page zero before a spawned validator has
        // claimed it and armed a real allocation failure in its own thread.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!startup_worker_entered.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() >= deadline) {
                startup_worker_timeout.store(true);
                break;
            }
            std::this_thread::yield();
        }
    }
    if (stage != startup_fault_stage.load() || !startup_fault_armed.exchange(false)) { return; }
    if (stage == 5) {
        fail_disk_caller_allocations = true;
        return;
    }
    startup_allocations_before_failure = startup_fault_after.load();
    if (stage == 2) { startup_worker_entered.store(true, std::memory_order_release); }
}

int test_startup_allocation_preserves_ownership(ninfer::DeviceContext& ctx,
                                                ninfer::PagedKVPool& pool,
                                                int selected_stage = -1) {
    // Bucket, FIFO, node and staging buckets; skipped ownership; spawned worker;
    // fallback rebuild after an indexed or skipped manifest prefix was loaded.
    for (const auto& [stage, after, too_long] :
         {std::tuple{0, 0, false}, std::tuple{0, 1, false}, std::tuple{0, 2, false},
          std::tuple{0, 3, false}, std::tuple{1, 0, true}, std::tuple{2, 0, false},
          std::tuple{4, 0, false}, std::tuple{4, 0, true}, std::tuple{5, 0, false}}) {
        if (selected_stage >= 0 && stage != selected_stage) { continue; }
        TmpDir dir("startup-allocation");
        ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
        auto pages = pool.reserve(2);
        pages.materialize_pages(2, ctx.stream);
        fill_logical_pages(pool, pages, 91);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               64ULL << 20, 4096);
        cfg.restore_io_threads     = 2;
        std::uint64_t first_id     = 0;
        std::uint64_t first_object = 0;
        const std::vector<ninfer::TokenId> first(128, 91);
        const std::vector<ninfer::TokenId> second(32, 92);
        {
            ninfer::runtime::kv_tiers::KVDiskCache seed(cfg);
            for (const auto* tokens : {&first, &second}) {
                const auto ram_id = capture_tokens(ram, pool, pages, ctx, *tokens);
                seed.note_ram_resident(ram_id, 0);
                if (!seed.emergency_spill_ram(ram_id)) { return fail("startup seed spill failed"); }
                if (tokens == &first) {
                    first_id     = ram.load_host(ram_id).disk_entry_id;
                    first_object = seed.test_main_page_ids(first_id).front();
                }
            }
        }
        if (too_long) { cfg.max_context = 64; }
        startup_fault_stage.store(stage);
        startup_fault_after.store(after);
        startup_fault_armed.store(true);
        startup_worker_entered.store(false);
        startup_worker_timeout.store(false);
        startup_allocation_failures.store(0);
        denied_disk_caller_allocations.store(0);
        ninfer::runtime::kv_tiers::KVDiskCache::test_startup_allocation_hook(
            inject_startup_allocation);
        {
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            ninfer::runtime::kv_tiers::KVDiskCache::test_startup_allocation_hook(nullptr);
            startup_allocations_before_failure = -1;
            if (startup_allocation_failures.load() != (stage == 5 ? 0U : 1U) ||
                startup_fault_armed.load() || startup_worker_timeout.load() ||
                denied_disk_caller_allocations.load() != 0) {
                return fail("startup fixture did not fail exactly one real allocation");
            }
            const bool rebuilt       = stage == 4 || stage == 5;
            const bool indexed_first = rebuilt && !too_long;
            if (disk.test_entry_in_index(first_id) != indexed_first ||
                disk.test_object_refcount(first_object) != (rebuilt ? 1U : 0U) ||
                disk.test_object_skip_refcount(first_object) != (rebuilt && too_long ? 1U : 0U) ||
                disk.test_skipped_count() != (rebuilt && too_long ? 1U : 0U)) {
                std::cerr << "startup stage=" << stage << " after=" << after
                          << " indexed=" << disk.test_entry_in_index(first_id)
                          << " refs=" << disk.test_object_refcount(first_object)
                          << " skiprefs=" << disk.test_object_skip_refcount(first_object) << '\n';
                return fail("failed startup publication leaked or duplicated ownership");
            }
            const auto healthy = text_prompt(second);
            if (!disk.plan_match(
                    q36::detail::prefix_query(healthy, q36::detail::prefix_hash_chain(healthy)))) {
                return fail("startup allocation failure lost the healthy sibling");
            }
            const unsigned expected_evictions = indexed_first ? 2U : 1U;
            for (unsigned i = 0; i < expected_evictions; ++i) {
                if (!disk.test_fifo_evict_one_unpersisted()) {
                    return fail("startup fallback stranded an indexed entry outside FIFO");
                }
            }
            if (rebuilt && too_long && !disk.test_gc_skipped_one()) {
                return fail("startup skipped tree could not be retired");
            }
            if (disk.snapshot().entry_count != 0 || disk.snapshot().used_bytes != 0 ||
                disk.test_object_refcount(first_object) != 0 ||
                disk.test_object_skip_refcount(first_object) != 0) {
                return fail("startup cleanup retained ownerless object references");
            }
        }
        if (stage != 4 && stage != 5) {
            // The failed optional entry remained on disk and can be loaded on
            // a later startup once transient allocation pressure has passed.
            cfg.max_context = 4096;
            ninfer::runtime::kv_tiers::KVDiskCache retry(cfg);
            const auto prompt = text_prompt(first);
            if (!retry.plan_match(
                    q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)))) {
                return fail("startup allocation failure destroyed the durable image");
            }
        }
        pages.release();
        std::cout << "startup allocation stage=" << stage << " after=" << after
                  << " skipped=" << too_long << " passed\n";
    }
    return 0;
}

int test_prepare_spill_exception_releases_pins(ninfer::DeviceContext& ctx,
                                               ninfer::PagedKVPool& pool) {
    TmpDir dir("prep-throw");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> aligned(64, 4);
    std::vector<ninfer::TokenId> extended = aligned;
    extended.push_back(0);
    extended.resize(128, 5);
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, aligned);
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("prep-throw spill of B failed");
    }
    const auto match_b = disk.plan_match(q36::detail::prefix_query(
        text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
    if (!match_b) {
        alloc.release();
        return fail("prep-throw match of B failed");
    }
    const auto ram_d = capture_tokens(ram, pool, alloc, ctx, extended);
    ram.set_disk_entry_id(ram_d, match_b->entry_id);
    disk.note_ram_resident(ram_d, match_b->entry_id);
    disk.test_arm_fail_prepare_spill();
    if (disk.emergency_spill_ram(ram_d)) {
        alloc.release();
        return fail("prepare_spill exception still marked the spill durable");
    }
    if (disk.test_disk_io_pins(match_b->entry_id) != 0) {
        alloc.release();
        return fail("prepare_spill exception leaked a disk I/O pin");
    }
    if (!ram.evict_one_unpinned(ram_d)) {
        alloc.release();
        return fail("prepare_spill exception leaked a RAM I/O pin");
    }
    if (!disk.plan_match(q36::detail::prefix_query(
            text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))))) {
        alloc.release();
        return fail("prepare_spill exception dropped the committed parent");
    }
    alloc.release();
    return 0;
}

int test_spill_queue_failure_preserves_other_ram_pin(ninfer::DeviceContext& ctx,
                                                     ninfer::PagedKVPool& pool) {
    for (bool emergency : {false, true}) {
        for (int queued : {0, 1, 2}) {
            TmpDir dir("spill-queue-pin");
            ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
            auto pages = pool.reserve(2);
            pages.materialize_pages(2, ctx.stream);
            fill_logical_pages(pool, pages, 81);
            auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   64ULL << 20, 4096);
            ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
            const auto ram_id =
                capture_tokens(ram, pool, pages, ctx, std::vector<ninfer::TokenId>(128, 81));
            disk.note_ram_resident(ram_id, 0);
            // Retain an independent I/O lease, as a RAM event snapshot does.
            // Failure may release the preparing caller's lease exactly once.
            ram.pin_for_io(ram_id);
            disk.test_fail_spill_enqueue_after(queued);
            bool spilled = false;
            if (emergency) {
                spilled = disk.emergency_spill_ram(ram_id);
            } else {
                disk.request_idle_spill();
                if (!wait_pred([&] { return !disk.test_spill_enqueue_fault_pending(); },
                               std::chrono::seconds(5))) {
                    disk.cancel_idle_spill();
                    ram.unpin_for_io(ram_id);
                    return fail("spill queue fault was not reached");
                }
            }
            disk.wait_idle_and_fsync();
            const auto remaining = ram.test_io_pins(ram_id);
            if (spilled || disk.ram_is_durable(ram_id) || remaining != 1 ||
                disk.test_payload_io_inflight() != 0) {
                std::cerr << "spill queue failure emergency=" << emergency << " queued=" << queued
                          << " remaining_external_pins=" << remaining << '\n';
                if (remaining != 0) { ram.unpin_for_io(ram_id); }
                return fail("spill queue failure consumed another RAM owner's pin");
            }
            if (ram.evict_one_unpinned(ram_id)) {
                return fail("external RAM lease did not prevent eviction");
            }
            ram.unpin_for_io(ram_id);
            if (!disk.emergency_spill_ram(ram_id)) {
                return fail("spill queue fault prevented retry");
            }
            disk.forget_ram_resident(ram_id);
            if (!ram.evict_one_unpinned(ram_id)) {
                return fail("spill queue retry leaked RAM ownership");
            }
            pages.release();
        }
    }
    std::cout << "spill queue allocation: 6 independent RAM lease/retry cases passed\n";
    return 0;
}

int test_branch_ref_allocation_preserves_parent(ninfer::DeviceContext& ctx,
                                                ninfer::PagedKVPool& pool) {
    for (bool emergency : {false, true}) {
        TmpDir dir("branch-ref-allocation");
        ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
        auto pages = pool.reserve(2);
        pages.materialize_pages(2, ctx.stream);
        fill_logical_pages(pool, pages, 83);
        auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                               64ULL << 20, 4096);
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        std::vector<ninfer::TokenId> parent_tokens(128, 83);
        auto child_tokens     = parent_tokens;
        child_tokens[64]      = 84;
        const auto parent_ram = capture_tokens(ram, pool, pages, ctx, parent_tokens);
        disk.note_ram_resident(parent_ram, 0);
        if (!disk.emergency_spill_ram(parent_ram)) {
            return fail("branch ref fixture parent spill failed");
        }
        const auto parent_id = ram.load_host(parent_ram).disk_entry_id;
        const auto objects   = disk.test_main_page_ids(parent_id);
        if (objects.size() != 2 || disk.test_object_refcount(objects.front()) != 1) {
            return fail("branch ref fixture parent ownership invalid");
        }
        const auto child_ram = capture_tokens(ram, pool, pages, ctx, child_tokens);
        disk.note_ram_resident(child_ram, parent_id);
        // Fail the actual next allocation on the preparing thread. With the
        // reservation removed, this reaches vector growth after add_ref and
        // exposes the original untracked reference instead of failing early.
        disk.test_before_branch_refs([] { fail_next_disk_allocation = true; });
        const auto drops = disk.snapshot().drops;
        bool spilled     = false;
        if (emergency) {
            spilled = disk.emergency_spill_ram(child_ram);
        } else {
            disk.request_idle_spill();
            if (!wait_pred([&] { return disk.snapshot().drops > drops; },
                           std::chrono::seconds(5))) {
                disk.cancel_idle_spill();
                return fail("branch reference allocation fault was not reached");
            }
        }
        disk.wait_idle_and_fsync();
        if (spilled || disk.ram_is_durable(child_ram) || ram.test_io_pins(child_ram) != 0 ||
            disk.test_disk_io_pins(parent_id) != 0 ||
            disk.test_object_refcount(objects.front()) != 1 ||
            disk.test_object_refcount(objects.back()) != 1) {
            std::cerr << "branch ref failure emergency=" << emergency
                      << " parent_first_refs=" << disk.test_object_refcount(objects.front())
                      << '\n';
            return fail("failed branch retained an untracked shared-object reference");
        }
        const auto parent_prompt = text_prompt(parent_tokens);
        if (!disk.plan_match(q36::detail::prefix_query(
                parent_prompt, q36::detail::prefix_hash_chain(parent_prompt)))) {
            return fail("failed branch lost parent reuse");
        }
        if (!disk.emergency_spill_ram(child_ram) ||
            disk.test_object_refcount(objects.front()) != 2) {
            return fail("branch retry did not acquire exactly one shared reference");
        }
        if (!disk.test_fifo_evict_one_unpersisted() || !disk.test_fifo_evict_one_unpersisted() ||
            disk.test_object_refcount(objects.front()) != 0) {
            return fail("branch failure leaked reference after all owning entries were evicted");
        }
        pages.release();
    }
    std::cout << "branch allocation: 2 rollback/reference retirement cases passed\n";
    return 0;
}

int test_failed_spill_jobs_do_not_commit_retry(ninfer::DeviceContext& ctx,
                                               ninfer::PagedKVPool& pool) {
    TmpDir dir("stale-job");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens(128, 7);
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    disk.test_arm_fail_object_write();
    if (disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("stale-job first spill succeeded after injected page write failure");
    }
    if (disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))))) {
        alloc.release();
        return fail("stale leftover commit published an incomplete generation");
    }
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("retry after purged spill jobs failed");
    }
    const auto match = disk.plan_match(q36::detail::prefix_query(
        text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
    if (!match || match->reuse_base != 128) {
        alloc.release();
        return fail("retry after purged spill jobs was not hittable");
    }
    const auto pages = disk.test_main_page_ids(match->entry_id);
    if (pages.size() < 2 || pages[0] == 0 || pages[1] == 0) {
        alloc.release();
        return fail("retry published a generation with missing page IDs");
    }
    alloc.release();
    return 0;
}

int test_uncertainty_holds_reclaim_on_evict_and_reopen(ninfer::DeviceContext& ctx,
                                                       ninfer::PagedKVPool& pool) {
    TmpDir dir("hold-reclaim");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> aligned(64, 4);
    std::vector<ninfer::TokenId> extended = aligned;
    extended.push_back(0);
    extended.resize(128, 5);
    std::vector<std::uint64_t> pages_b;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_b = capture_tokens(ram, pool, alloc, ctx, aligned);
        disk.note_ram_resident(ram_b, 0);
        if (!disk.emergency_spill_ram(ram_b)) {
            alloc.release();
            return fail("hold-reclaim spill of B failed");
        }
        const auto match_b = disk.plan_match(q36::detail::prefix_query(
            text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
        if (!match_b) {
            alloc.release();
            return fail("hold-reclaim match of B failed");
        }
        pages_b          = disk.test_main_page_ids(match_b->entry_id);
        const auto ram_d = capture_tokens(ram, pool, alloc, ctx, extended);
        ram.set_disk_entry_id(ram_d, match_b->entry_id);
        disk.note_ram_resident(ram_d, match_b->entry_id);
        disk.test_arm_fail_after_meta_rename();
        disk.request_idle_spill();
        const auto renamed_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
        while (!disk.test_meta_renamed() && std::chrono::steady_clock::now() < renamed_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!disk.test_meta_renamed()) {
            disk.cancel_idle_spill();
            alloc.release();
            return fail("hold-reclaim never reached meta rename");
        }
        disk.wait_idle_and_fsync();
        for (std::uint64_t id : pages_b) {
            if (id != 0 && !packed_object_location(
                               dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, id)) {
                alloc.release();
                return fail("uncertain rename deleted predecessor objects before reclamation");
            }
        }
        if (!disk.test_fifo_evict_one()) {
            alloc.release();
            return fail("hold-reclaim evict failed");
        }
        for (std::uint64_t id : pages_b) {
            if (id != 0 && packed_object_location(
                               dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, id)) {
                alloc.release();
                return fail("durable eviction retained predecessor extents after releasing "
                            "uncertainty holds");
            }
        }
    }
    TmpDir dir2("hold-reopen");
    auto cfg2 = disk_config(dir2.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                            64ULL << 20, 4096);
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg2);
        const auto ram_b = capture_tokens(ram, pool, alloc, ctx, aligned);
        disk.note_ram_resident(ram_b, 0);
        if (!disk.emergency_spill_ram(ram_b)) {
            alloc.release();
            return fail("hold-reopen spill of B failed");
        }
        const auto match_b = disk.plan_match(q36::detail::prefix_query(
            text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))));
        if (!match_b) {
            alloc.release();
            return fail("hold-reopen match of B failed");
        }
        const auto ram_d = capture_tokens(ram, pool, alloc, ctx, extended);
        ram.set_disk_entry_id(ram_d, match_b->entry_id);
        disk.note_ram_resident(ram_d, match_b->entry_id);
        disk.test_arm_stall_after_meta_rename();
        disk.test_arm_fail_after_rollback_rename();
        disk.request_idle_spill();
        const auto renamed_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
        while (!disk.test_meta_renamed() && std::chrono::steady_clock::now() < renamed_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!disk.test_meta_renamed()) {
            disk.cancel_idle_spill();
            alloc.release();
            return fail("hold-reopen never reached meta rename");
        }
        disk.cancel_idle_spill();
        disk.wait_idle_and_fsync();
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg2);
    if (!reopened.plan_match(q36::detail::prefix_query(
            text_prompt(aligned), q36::detail::prefix_hash_chain(text_prompt(aligned))))) {
        alloc.release();
        return fail("reopen after uncertain rollback lost the previous generation");
    }
    const auto hit128 = reopened.plan_match(q36::detail::prefix_query(
        text_prompt(extended), q36::detail::prefix_hash_chain(text_prompt(extended))));
    if (hit128 && hit128->reuse_base == 128) {
        alloc.release();
        return fail("reopen after uncertain rollback kept the unpublished new generation");
    }
    alloc.release();
    return 0;
}

int test_emergency_promote_survives_restore(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("em-promote");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> tokens_a(64, 3);
    std::vector<ninfer::TokenId> tokens_b(128, 7);
    ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("em-promote spill of A failed");
    }
    const auto match_a = disk.plan_match(q36::detail::prefix_query(
        text_prompt(tokens_a), q36::detail::prefix_hash_chain(text_prompt(tokens_a))));
    if (!match_a) {
        alloc.release();
        return fail("em-promote match of A failed");
    }
    ram.claim(ram_a);
    ram.consume(ram_a);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, tokens_b);
    disk.note_ram_resident(ram_b, 0);
    disk.test_set_payload_io_stall_ms(300);
    disk.request_idle_spill();
    const auto entered_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
    while (!disk.test_payload_io_entered() && std::chrono::steady_clock::now() < entered_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!disk.test_payload_io_entered()) {
        disk.test_set_payload_io_stall_ms(0);
        disk.cancel_idle_spill();
        alloc.release();
        return fail("em-promote idle spill never entered payload I/O");
    }
    std::atomic<bool> spilled{false};
    std::atomic<bool> done{false};
    std::thread spiller([&] {
        spilled.store(disk.emergency_spill_ram(ram_b));
        done.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    auto dest = pool.reserve(4);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    if (!disk.claim(match_a->entry_id, match_a->hash_f, match_a->execution_frontier)) {
        disk.test_set_payload_io_stall_ms(0);
        spiller.join();
        dest.release();
        alloc.release();
        return fail("em-promote claim of A failed");
    }
    disk.restore_device(match_a->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "em-promote restore of A hung");
            rc != 0) {
            disk.test_set_payload_io_stall_ms(0);
            disk.release(match_a->entry_id);
            dest.release();
            spiller.join();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.test_set_payload_io_stall_ms(0);
        disk.release(match_a->entry_id);
        dest.release();
        spiller.join();
        alloc.release();
        std::cerr << "em-promote restore threw: " << e.what() << '\n';
        return 1;
    }
    disk.test_set_payload_io_stall_ms(0);
    const auto spill_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (!done.load() && std::chrono::steady_clock::now() < spill_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!done.load()) {
        disk.cancel_restore();
        disk.release(match_a->entry_id);
        dest.release();
        spiller.join();
        alloc.release();
        return fail("em-promote emergency spill hung under restore");
    }
    spiller.join();
    disk.cancel_restore();
    disk.release(match_a->entry_id);
    dest.release();
    if (!spilled.load() || !disk.ram_is_durable(ram_b)) {
        alloc.release();
        return fail("promoted emergency spill was cancelled or not durable");
    }
    if (ram.test_io_pins(ram_b) != 0) {
        alloc.release();
        return fail("promoted emergency spill leaked a RAM I/O pin");
    }
    if (!ram.evict_one_unpinned(ram_b)) {
        alloc.release();
        return fail("promoted emergency spill left RAM pinned");
    }
    const auto match_b = disk.plan_match(q36::detail::prefix_query(
        text_prompt(tokens_b), q36::detail::prefix_hash_chain(text_prompt(tokens_b))));
    if (!match_b || match_b->reuse_base != 128) {
        alloc.release();
        return fail("promoted emergency spill was not hittable");
    }
    alloc.release();
    return 0;
}

int test_corrupt_meta_does_not_delete_objects(ninfer::DeviceContext& ctx,
                                              ninfer::PagedKVPool& pool) {
    TmpDir dir("corrupt-meta");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> first(64, 9);
    std::vector<ninfer::TokenId> second(64, 11);
    std::uint64_t entry_a = 0;
    std::vector<std::uint64_t> pages_a;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_a = capture_tokens(ram, pool, alloc, ctx, first);
        disk.note_ram_resident(ram_a, 0);
        if (!disk.emergency_spill_ram(ram_a)) {
            alloc.release();
            return fail("corrupt-meta spill of A failed");
        }
        const auto match_a = disk.plan_match(q36::detail::prefix_query(
            text_prompt(first), q36::detail::prefix_hash_chain(text_prompt(first))));
        if (!match_a) {
            alloc.release();
            return fail("corrupt-meta match of A failed");
        }
        entry_a          = match_a->entry_id;
        pages_a          = disk.test_main_page_ids(match_a->entry_id);
        const auto ram_b = capture_tokens(ram, pool, alloc, ctx, second);
        disk.note_ram_resident(ram_b, 0);
        if (!disk.emergency_spill_ram(ram_b)) {
            alloc.release();
            return fail("corrupt-meta spill of B failed");
        }
    }
    {
        std::ofstream out(dir.path / "entries" / std::to_string(entry_a) / "meta.bin",
                          std::ios::binary | std::ios::trunc);
        const char junk[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        out.write(junk, sizeof(junk));
    }
    std::vector<std::uint64_t> page_sizes;
    for (std::uint64_t id : pages_a) {
        const auto location =
            packed_object_location(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, id);
        if (!location || !fs::exists(location->path)) {
            alloc.release();
            return fail("corrupt-meta page missing before reopen");
        }
        page_sizes.push_back(location->extent);
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (reopened.plan_match(q36::detail::prefix_query(
            text_prompt(first), q36::detail::prefix_hash_chain(text_prompt(first))))) {
        alloc.release();
        return fail("corrupt meta remained hittable");
    }
    if (!reopened.plan_match(q36::detail::prefix_query(
            text_prompt(second), q36::detail::prefix_hash_chain(text_prompt(second))))) {
        alloc.release();
        return fail("sibling was lost after a corrupt neighbor meta");
    }
    for (std::size_t i = 0; i < pages_a.size(); ++i) {
        const auto location = packed_object_location(
            dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main, pages_a[i]);
        if (!location || !fs::exists(location->path) || location->extent != page_sizes[i]) {
            alloc.release();
            return fail("orphan reclaim deleted objects of a corrupt entry meta");
        }
    }
    alloc.release();
    return 0;
}

int test_capped_extras_keep_smallest_and_objects(ninfer::DeviceContext& ctx,
                                                 ninfer::PagedKVPool& pool) {
    TmpDir dir("cap-extra");
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(3, ctx.stream);
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           64ULL << 20, 4096);
    std::vector<ninfer::TokenId> first(64, 9);
    std::vector<ninfer::TokenId> second(64, 11);
    std::vector<ninfer::TokenId> third(64, 13);
    std::uint64_t id_a = 0;
    std::uint64_t id_b = 0;
    std::uint64_t id_c = 0;
    std::vector<std::uint64_t> pages_b;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        const auto ram_a = capture_tokens(ram, pool, alloc, ctx, first);
        disk.note_ram_resident(ram_a, 0);
        if (!disk.emergency_spill_ram(ram_a)) {
            alloc.release();
            return fail("cap-extra spill of A failed");
        }
        const auto match_a = disk.plan_match(q36::detail::prefix_query(
            text_prompt(first), q36::detail::prefix_hash_chain(text_prompt(first))));
        if (!match_a) {
            alloc.release();
            return fail("cap-extra match of A failed");
        }
        id_a             = match_a->entry_id;
        const auto ram_b = capture_tokens(ram, pool, alloc, ctx, second);
        disk.note_ram_resident(ram_b, 0);
        if (!disk.emergency_spill_ram(ram_b)) {
            alloc.release();
            return fail("cap-extra spill of B failed");
        }
        const auto match_b = disk.plan_match(q36::detail::prefix_query(
            text_prompt(second), q36::detail::prefix_hash_chain(text_prompt(second))));
        if (!match_b) {
            alloc.release();
            return fail("cap-extra match of B failed");
        }
        id_b             = match_b->entry_id;
        pages_b          = disk.test_main_page_ids(match_b->entry_id);
        const auto ram_c = capture_tokens(ram, pool, alloc, ctx, third);
        disk.note_ram_resident(ram_c, 0);
        if (!disk.emergency_spill_ram(ram_c)) {
            alloc.release();
            return fail("cap-extra spill of C failed");
        }
        const auto match_c = disk.plan_match(q36::detail::prefix_query(
            text_prompt(third), q36::detail::prefix_hash_chain(text_prompt(third))));
        if (!match_c) {
            alloc.release();
            return fail("cap-extra match of C failed");
        }
        id_c = match_c->entry_id;
    }
    std::vector<std::uint8_t> empty_manifest(16, 0);
    std::memcpy(empty_manifest.data(), ninfer::runtime::kv_tiers::kDiskManifestMagic, 8);
    const std::uint32_t version = ninfer::runtime::kv_tiers::kDiskFormatVersion;
    std::memcpy(empty_manifest.data() + 8, &version, 4);
    {
        std::ofstream out(dir.path / "MANIFEST", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(empty_manifest.data()),
                  static_cast<std::streamsize>(empty_manifest.size()));
    }
    cfg.max_index_entries = 1;
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (!reopened.test_entry_in_index(id_a) || reopened.test_entry_in_index(id_b) ||
        reopened.test_entry_in_index(id_c)) {
        alloc.release();
        return fail("capped extras did not keep the smallest entry id");
    }
    if (!reopened.plan_match(q36::detail::prefix_query(
            text_prompt(first), q36::detail::prefix_hash_chain(text_prompt(first))))) {
        alloc.release();
        return fail("capped extras dropped the resident generation");
    }
    if (reopened.plan_match(q36::detail::prefix_query(
            text_prompt(second), q36::detail::prefix_hash_chain(text_prompt(second)))) ||
        reopened.plan_match(q36::detail::prefix_query(
            text_prompt(third), q36::detail::prefix_hash_chain(text_prompt(third))))) {
        alloc.release();
        return fail("capped extras billed an unindexed extra as live");
    }
    if (!fs::exists(dir.path / "entries" / std::to_string(id_b)) ||
        !fs::exists(dir.path / "entries" / std::to_string(id_c))) {
        alloc.release();
        return fail("capped extras deleted unindexed entry trees");
    }
    for (std::uint64_t id : pages_b) {
        if (!packed_object_location(dir.path, ninfer::runtime::kv_tiers::DiskObjectKind::Main,
                                    id)) {
            alloc.release();
            return fail("capped extras deleted unindexed extra objects");
        }
    }
    alloc.release();
    return 0;
}

int test_zero_hidden_bytes_preserves_heads(ninfer::DeviceContext& ctx, ninfer::PagedKVPool& pool) {
    TmpDir dir("zero-hid");
    ninfer::LayoutBuilder gdn_builder;
    const auto gdn_layout =
        ninfer::plan_linear_attention_state_pool(gdn_builder, {.layers         = 2,
                                                               .conv_channels  = 4,
                                                               .conv_width     = 2,
                                                               .value_heads    = 1,
                                                               .value_head_dim = 4,
                                                               .key_head_dim   = 2,
                                                               .slot_count     = 4,
                                                               .conv_dtype = ninfer::DType::BF16});
    ninfer::DeviceArena gdn_arena(gdn_builder.finish(256));
    ninfer::LinearAttentionStatePool gdn({gdn_arena.base(), gdn_arena.capacity()}, gdn_layout);
    std::vector<unsigned char> conv(gdn.conv_host_image_bytes(), 0x41);
    std::vector<unsigned char> rec(gdn.recurrent_host_image_bytes(), 0x42);
    gdn.unpack_slot_from_host(0, conv.data(), rec.data(), ctx.stream);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(2);
    alloc.materialize_pages(2, ctx.stream);
    std::vector<ninfer::TokenId> tokens(8, 3);
    auto prompt   = text_prompt(tokens);
    auto retained = prompt;
    retained.token_ids.push_back(0);
    q36::detail::ResidentPrefixIdentity identity;
    auto source             = make_source(retained, identity, alloc, pool, ctx.copy_stream, 8);
    source.gdn              = &gdn;
    source.gdn_current_slot = 0;
    const auto source_rewrite =
        ninfer::test::RewriteStateHostImage::packed(gdn, 0, nullptr, 0, ctx.stream);
    source.rewrite_state    = source_rewrite.source();
    source.rewrite_valid    = true;
    source.rewrite_kind     = q36::RewriteCheckpointKind::TurnClosure;
    source.rewrite_frontier = 4;
    source.hash_c_valid     = true;
    source.hash_c           = q36::detail::prefix_hash_at(retained.token_ids, identity, 4);
    ninfer::runtime::kv_tiers::RamLadderHead rollback;
    rollback.frontier        = 3;
    rollback.hash            = q36::detail::prefix_hash_at(retained.token_ids, identity, 3);
    rollback.kind            = ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback;
    rollback.conv            = conv.data();
    rollback.recurrent       = rec.data();
    rollback.conv_bytes      = conv.size();
    rollback.recurrent_bytes = rec.size();
    ninfer::runtime::kv_tiers::RamLadderHead ladder = rollback;
    ladder.frontier                                 = 5;
    ladder.hash         = q36::detail::prefix_hash_at(retained.token_ids, identity, 5);
    ladder.kind         = ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder;
    source.ladder_heads = {rollback, ladder};
    auto id             = capture_or_evict(ram, source);
    if (!id) {
        alloc.release();
        return fail("zero-hid capture failed");
    }
    ctx.synchronize_all();
    ram.wait_pending_copies();
    const auto ram_host = ram.load_host(*id);
    if (!ram_host.tail_hidden_valid || !ram_host.rewrite_valid) {
        alloc.release();
        return fail("zero-hid RAM dropped validity flags");
    }
    auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                           32ULL << 20, 4096, ninfer::KvDiskCompress::Off, &gdn);
    std::uint64_t entry_id = 0;
    {
        ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
        disk.note_ram_resident(*id, 0);
        if (!disk.emergency_spill_ram(*id)) {
            alloc.release();
            return fail("zero-hid spill failed");
        }
        const auto match = disk.plan_match(
            q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
        if (!match || match->reuse_base != 8) {
            alloc.release();
            return fail("zero-hid exact frontier was not selected");
        }
        entry_id        = match->entry_id;
        const auto meta = disk.test_load_meta(match->entry_id);
        if (!meta.tail_hidden_valid || meta.current_hidden_id != 0 || meta.rewrite_hidden_id != 0 ||
            meta.rollback.hidden_id != 0 || meta.ladders[0].hidden_id != 0) {
            alloc.release();
            return fail("zero-hid stored unexpected hidden objects");
        }
        auto host = disk.load_host(match->entry_id);
        if (!host || !host->tail_hidden_valid || !host->rewrite_valid) {
            alloc.release();
            return fail("zero-hid load_host dropped current or rewrite validity");
        }
        bool saw_rollback = false;
        bool saw_ladder   = false;
        for (const auto& slot : host->ladders) {
            if (slot.frontier == 3 &&
                slot.kind == ninfer::runtime::kv_tiers::ContextCheckpointKind::TurnRollback) {
                saw_rollback = true;
            }
            if (slot.frontier == 5 &&
                slot.kind == ninfer::runtime::kv_tiers::ContextCheckpointKind::Ladder) {
                saw_ladder = true;
            }
        }
        if (!saw_rollback || !saw_ladder) {
            alloc.release();
            return fail("zero-hid load_host omitted GDN-only checkpoint heads");
        }
        const auto images =
            decode_checkpoint_images(disk, *host, {.conv = conv.size(), .recurrent = rec.size()});
        if (!images) {
            alloc.release();
            return fail("zero-hid populate failed on GDN-only heads");
        }
        for (const DecodedCheckpointImage& image : *images) {
            if (std::memcmp(image.conv->data(), conv.data(), conv.size()) != 0 ||
                std::memcmp(image.recurrent->data(), rec.data(), rec.size()) != 0) {
                alloc.release();
                return fail("zero-hid populate decoded the wrong GDN-only checkpoint image");
            }
        }
        auto prompt3  = text_prompt({3, 3, 3});
        const auto rb = disk.plan_match(
            q36::detail::prefix_query(prompt3, q36::detail::prefix_hash_chain(prompt3)));
        if (!rb || rb->reuse_base != 3 ||
            rb->reuse != ninfer::PrefixReusePath::RestoreTurnRollback) {
            alloc.release();
            return fail("zero-hid did not select the GDN-only rollback head");
        }
        auto prompt4  = text_prompt({3, 3, 3, 3});
        const auto rw = disk.plan_match(
            q36::detail::prefix_query(prompt4, q36::detail::prefix_hash_chain(prompt4)));
        if (!rw || rw->reuse_base != 4 ||
            rw->reuse != ninfer::PrefixReusePath::RestoreTurnCheckpoint) {
            alloc.release();
            return fail("zero-hid did not select the GDN-only rewrite head");
        }
        auto prompt5  = text_prompt({3, 3, 3, 3, 3});
        const auto ld = disk.plan_match(
            q36::detail::prefix_query(prompt5, q36::detail::prefix_hash_chain(prompt5)));
        if (!ld || ld->reuse_base != 5 ||
            ld->reuse != ninfer::PrefixReusePath::RestoreContextCheckpoint) {
            alloc.release();
            return fail("zero-hid did not select the GDN-only ladder head");
        }
        if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier, 8,
                        ninfer::PrefixReusePath::AppendAtFrontier)) {
            alloc.release();
            return fail("zero-hid claim of exact frontier failed");
        }
        auto dest = pool.reserve(4);
        dest.materialize_pages(1, ctx.stream);
        ninfer::runtime::kv_tiers::DiskRestoreTarget target;
        target.text             = &dest;
        target.text_pool        = &pool;
        target.text_dst_pages   = 1;
        target.gdn              = &gdn;
        target.gdn_current_slot = 1;
        auto target_rewrite     = ninfer::test::RewriteStateHostImage::sized(gdn);
        target.rewrite_state    = target_rewrite.target();
        target.stream           = ctx.copy_stream;
        disk.restore_device(match->entry_id, target);
        try {
            if (const int rc = wait_restore_bounded(disk, ctx, "zero-hid exact restore hung");
                rc != 0) {
                disk.release(match->entry_id);
                dest.release();
                alloc.release();
                return rc;
            }
        } catch (const std::exception& e) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            std::cerr << "zero-hid exact restore threw: " << e.what() << '\n';
            return 1;
        }
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier, 3,
                        ninfer::PrefixReusePath::RestoreTurnRollback)) {
            alloc.release();
            return fail("zero-hid claim of rollback head failed");
        }
        auto dest_rb = pool.reserve(4);
        dest_rb.materialize_pages(1, ctx.stream);
        ninfer::runtime::kv_tiers::DiskRestoreTarget rb_target;
        rb_target.text             = &dest_rb;
        rb_target.text_pool        = &pool;
        rb_target.text_dst_pages   = 1;
        rb_target.gdn              = &gdn;
        rb_target.gdn_current_slot = 1;
        rb_target.rewrite_state    = target_rewrite.target();
        rb_target.reuse            = ninfer::PrefixReusePath::RestoreTurnRollback;
        rb_target.reuse_base       = 3;
        rb_target.stream           = ctx.copy_stream;
        disk.restore_device(match->entry_id, rb_target);
        try {
            if (const int rc = wait_restore_bounded(disk, ctx, "zero-hid rollback restore hung");
                rc != 0) {
                disk.release(match->entry_id);
                dest_rb.release();
                alloc.release();
                return rc;
            }
        } catch (const std::exception& e) {
            disk.release(match->entry_id);
            dest_rb.release();
            alloc.release();
            std::cerr << "zero-hid rollback restore threw: " << e.what() << '\n';
            return 1;
        }
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest_rb.release();
    }
    ninfer::runtime::kv_tiers::KVDiskCache reopened(cfg);
    if (!reopened.test_entry_in_index(entry_id)) {
        alloc.release();
        return fail("zero-hid reopen dropped the entry");
    }
    const auto again = reopened.plan_match(
        q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!again || again->reuse_base != 8) {
        alloc.release();
        return fail("zero-hid reopen lost exact reuse");
    }
    auto prompt3  = text_prompt({3, 3, 3});
    const auto rb = reopened.plan_match(
        q36::detail::prefix_query(prompt3, q36::detail::prefix_hash_chain(prompt3)));
    if (!rb || rb->reuse_base != 3) {
        alloc.release();
        return fail("zero-hid reopen lost the rollback head");
    }
    const auto host = reopened.load_host(entry_id);
    if (!host || !host->tail_hidden_valid || !host->rewrite_valid) {
        alloc.release();
        return fail("zero-hid reopen dropped validity flags");
    }
    alloc.release();
    return 0;
}

constexpr std::uint32_t kRestoreReaders = 8;

ninfer::runtime::kv_tiers::DiskOpenConfig
reader_disk_config(const fs::path& location, ninfer::runtime::kv_tiers::KVRamCache& ram,
                   ninfer::PagedKVPool& pool, std::size_t capacity, std::uint32_t max_context) {
    auto cfg = disk_config(location, ram, pool, nullptr, ninfer::SpeculativeBackend::None, capacity,
                           max_context);
    cfg.restore_io_threads = kRestoreReaders;
    return cfg;
}

int expect_mapped_pages_equal(ninfer::PagedKVPool& pool, const ninfer::PagedKVAllocation& src,
                              const ninfer::PagedKVAllocation& dst, std::uint32_t pages,
                              ninfer::DeviceContext& ctx, const char* label) {
    const std::size_t page_bytes = ninfer::paged_kv_logical_page_bytes(pool);
    for (std::uint32_t i = 0; i < pages; ++i) {
        std::vector<unsigned char> a(page_bytes);
        std::vector<unsigned char> b(page_bytes);
        ninfer::pack_paged_kv_logical_page_to_host(src, pool, i, a.data(), ctx.stream);
        ninfer::pack_paged_kv_logical_page_to_host(dst, pool, i, b.data(), ctx.stream);
        ctx.synchronize_all();
        if (a != b) {
            std::cerr << label << " page " << i << " mismatch\n";
            return 1;
        }
    }
    return 0;
}

int test_cancel_drains_dequeued_prefetch_before_invalidation(ninfer::DeviceContext& ctx) {
    for (const std::uint32_t readers : {1U, 2U, 16U}) {
        for (const bool worker_error : {false, true}) {
            TmpDir dir("cancel-dequeued-invalidate");
            auto plan = plan_paged_cache(4, 2, 2,
                                         {{ninfer::DType::I8, 64, 2},
                                          {ninfer::DType::I8, 64, 2},
                                          {ninfer::DType::FP16, 1, 2},
                                          {ninfer::DType::FP16, 1, 2}});
            ninfer::DeviceArena arena(plan.bytes);
            ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
            auto source = pool.reserve(2);
            auto dest   = pool.reserve(2);
            source.materialize_pages(2, ctx.stream);
            dest.materialize_pages(2, ctx.stream);
            fill_logical_pages(pool, source, 61);
            ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
            auto cfg               = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
            cfg.restore_io_threads = readers;
            ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
            const auto prompt = text_prompt(std::vector<ninfer::TokenId>(128, 23));
            const auto ram_id = capture_tokens(ram, pool, source, ctx, prompt.token_ids);
            disk.note_ram_resident(ram_id, 0);
            if (!disk.emergency_spill_ram(ram_id)) { return fail("cancel dequeued fixture spill"); }
            const auto match = disk.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
            if (!match || !disk.claim(match->entry_id)) {
                return fail("cancel dequeued fixture claim");
            }
            disk.test_arm_restore_job_barrier();
            disk.prefetch_window(match->entry_id, 2, 0);
            if (!wait_pred([&] { return disk.test_restore_job_dequeued(); },
                           std::chrono::seconds(3))) {
                disk.test_release_restore_job_barrier();
                disk.cancel_restore();
                disk.release(match->entry_id);
                return fail("cancel dequeued reader did not enter barrier");
            }
            if (worker_error) { disk.test_arm_fail_restore_job(); }
            std::atomic<bool> observed_drain{false};
            std::jthread controller([&] {
                observed_drain.store(wait_pred([&] { return disk.test_waiting_reader_drain(); },
                                               std::chrono::seconds(3)));
                disk.test_release_restore_job_barrier();
            });
            disk.cancel_restore();
            const auto pins_at_return = disk.test_disk_io_pins(match->entry_id);
            disk.release(match->entry_id);
            bool invalidated = true;
            try {
                disk.invalidate_entry(match->entry_id);
            } catch (const std::logic_error&) { invalidated = false; }
            controller.join();
            if (!observed_drain.load() || pins_at_return != 0 || !invalidated) {
                std::cerr << "cancel dequeued readers=" << readers
                          << " worker_error=" << worker_error
                          << " observed_drain=" << observed_drain.load()
                          << " pins_at_return=" << pins_at_return << " invalidated=" << invalidated
                          << '\n';
                return fail("cancel returned before dequeued prefetch ownership retired");
            }
            if (!disk.emergency_spill_ram(ram_id)) {
                return fail("cancel dequeued worker did not recover");
            }
            const auto retry = disk.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
            if (!retry || !disk.claim(retry->entry_id)) {
                return fail("cancel dequeued retry claim");
            }
            ninfer::runtime::kv_tiers::DiskRestoreTarget target;
            target.text           = &dest;
            target.text_pool      = &pool;
            target.text_dst_pages = 2;
            target.stream         = ctx.copy_stream;
            const auto ticket     = disk.restore_device(retry->entry_id, target);
            disk.wait_copies(ticket);
            disk.release_restore_ticket(ticket);
            disk.release(retry->entry_id);
            if (expect_mapped_pages_equal(pool, source, dest, 2, ctx, "cancel dequeued retry") !=
                0) {
                return fail("cancel dequeued retry changed KV");
            }
        }
    }
    return 0;
}

int test_prefetch_queue_allocation_failure(ninfer::DeviceContext& ctx) {
    for (const std::uint32_t readers : {1U, 16U}) {
        for (const int successful_jobs : {0, 1}) {
            TmpDir dir("prefetch-queue-allocation");
            auto plan = plan_paged_cache(4, 2, 2,
                                         {{ninfer::DType::I8, 64, 2},
                                          {ninfer::DType::I8, 64, 2},
                                          {ninfer::DType::FP16, 1, 2},
                                          {ninfer::DType::FP16, 1, 2}});
            ninfer::DeviceArena arena(plan.bytes);
            ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
            auto source = pool.reserve(2);
            auto dest   = pool.reserve(2);
            source.materialize_pages(2, ctx.stream);
            dest.materialize_pages(2, ctx.stream);
            fill_logical_pages(pool, source, 43);
            ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
            auto cfg               = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
            cfg.restore_io_threads = readers;
            ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
            const auto prompt = text_prompt(std::vector<ninfer::TokenId>(128, 17));
            const auto ram_id = capture_tokens(ram, pool, source, ctx, prompt.token_ids);
            disk.note_ram_resident(ram_id, 0);
            if (!disk.emergency_spill_ram(ram_id)) {
                return fail("prefetch allocation fixture spill");
            }
            const auto match = disk.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
            if (!match || !disk.claim(match->entry_id)) {
                return fail("prefetch allocation fixture claim");
            }
            disk.test_fail_prefetch_enqueue_after(successful_jobs);
            bool allocation_escaped = false;
            try {
                disk.prefetch_window(match->entry_id, 2, 0);
            } catch (const std::bad_alloc&) { allocation_escaped = true; }
            ninfer::runtime::kv_tiers::DiskRestoreTarget target;
            target.text           = &dest;
            target.text_pool      = &pool;
            target.text_dst_pages = 2;
            target.stream         = ctx.copy_stream;
            const auto ticket     = disk.restore_device(match->entry_id, target);
            disk.wait_copies(ticket);
            disk.release_restore_ticket(ticket);
            const auto pins = disk.test_disk_io_pins(match->entry_id);
            disk.release(match->entry_id);
            if (allocation_escaped || pins != 0) {
                std::cerr << "prefetch queue allocation readers=" << readers
                          << " successful_jobs=" << successful_jobs
                          << " escaped=" << allocation_escaped << " pins=" << pins << '\n';
                return fail("optional prefetch allocation must neither escape nor leak a pin");
            }
            if (expect_mapped_pages_equal(pool, source, dest, 2, ctx,
                                          "prefetch allocation recovery") != 0) {
                return fail("demanded restore after skipped prefetch changed KV");
            }
            if (successful_jobs == 0) {
                if (!disk.claim(match->entry_id)) { return fail("setup allocation fixture claim"); }
                ninfer::runtime::kv_tiers::KVDiskCache::test_fail_next_restore_setup_allocation();
                bool setup_failed = false;
                try {
                    (void)disk.restore_device(match->entry_id, target);
                } catch (const std::bad_alloc&) { setup_failed = true; }
                if (!setup_failed || !disk.copies_ready() || disk.test_retired_copy_events() != 0 ||
                    disk.test_disk_io_pins(match->entry_id) != 0 ||
                    ninfer::runtime::kv_tiers::KVDiskCache::
                        test_restore_setup_allocation_failure_pending()) {
                    disk.cancel_restore();
                    disk.release(match->entry_id);
                    return fail("failed restore setup retained an unreturned ticket or reader");
                }
                const auto retry = disk.restore_device(match->entry_id, target);
                disk.wait_copies(retry);
                disk.release_restore_ticket(retry);
                disk.release(match->entry_id);
                if (expect_mapped_pages_equal(pool, source, dest, 2, ctx,
                                              "setup allocation recovery") != 0) {
                    return fail("restore after failed setup changed KV");
                }
            }
        }
    }
    return 0;
}

int test_failed_restore_invalidation_preserves_shared_entries(ninfer::DeviceContext& ctx) {
    for (const bool tombstone_failure : {false, true}) {
        TmpDir dir("failed-restore-invalidation");
        auto plan = plan_paged_cache(4, 2, 2,
                                     {{ninfer::DType::I8, 64, 2},
                                      {ninfer::DType::I8, 64, 2},
                                      {ninfer::DType::FP16, 1, 2},
                                      {ninfer::DType::FP16, 1, 2}});
        ninfer::DeviceArena arena(plan.bytes);
        ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
        auto source = pool.reserve(2);
        auto dest   = pool.reserve(2);
        source.materialize_pages(2, ctx.stream);
        dest.materialize_pages(2, ctx.stream);
        fill_logical_pages(pool, source, 37);
        ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
        const auto prompt_a = text_prompt(std::vector<ninfer::TokenId>(128, 11));
        auto prompt_b       = prompt_a;
        std::fill(prompt_b.token_ids.begin() + 64, prompt_b.token_ids.end(), 29);
        std::uint64_t a = 0, b = 0, shared_page = 0;
        auto require = [](bool ok, const char* why) {
            if (!ok) { throw std::runtime_error(why); }
        };
        ninfer::runtime::kv_tiers::DiskRestoreTarget target;
        target.text           = &dest;
        target.text_pool      = &pool;
        target.text_dst_pages = 2;
        target.stream         = ctx.copy_stream;
        try {
            {
                auto cfg = disk_config(dir.path, ram, pool, nullptr,
                                       ninfer::SpeculativeBackend::None, 32ULL << 20, 4096);
                ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
                const auto ram_a = capture_tokens(ram, pool, source, ctx, prompt_a.token_ids);
                disk.note_ram_resident(ram_a, 0);
                require(disk.emergency_spill_ram(ram_a), "invalidation persist A");
                a = disk.plan_match(q36::detail::prefix_query(
                                        prompt_a, q36::detail::prefix_hash_chain(prompt_a)))
                        .value()
                        .entry_id;
                const auto ram_b = capture_tokens(ram, pool, source, ctx, prompt_b.token_ids);
                if (!tombstone_failure) {
                    const auto drops = disk.snapshot().drops;
                    disk.test_arm_fail_ram_note_allocation();
                    disk.note_ram_resident(ram_b, a);
                    require(!disk.test_has_ram_note(ram_b) && !disk.ram_is_durable(ram_b) &&
                                disk.snapshot().drops == drops + 1,
                            "optional disk note allocation did not degrade cleanly");
                    auto expected_ledger = prompt_b.token_ids;
                    expected_ledger.push_back(0);
                    require(ram.load_host(ram_b).ledger == expected_ledger,
                            "optional disk note allocation damaged RAM image");
                    require(!disk.emergency_spill_ram(ram_b),
                            "missing disk note incorrectly reported durable spill");
                }
                disk.note_ram_resident(ram_b, a);
                if (!tombstone_failure) {
                    const auto drops = disk.snapshot().drops;
                    disk.test_arm_fail_idle_snapshot_allocation();
                    disk.request_idle_spill();
                    require(wait_pred([&] { return disk.snapshot().drops == drops + 1; },
                                      std::chrono::seconds(3)),
                            "idle snapshot allocation failure did not return to worker loop");
                    require(ram.test_io_pins(ram_b) == 0 && !disk.ram_is_durable(ram_b),
                            "failed idle snapshot retained a pin or published durability");
                    disk.request_idle_spill();
                    require(wait_pred([&] { return disk.ram_is_durable(ram_b); },
                                      std::chrono::seconds(3)),
                            "idle worker failed to spill after snapshot allocation failure");
                }
                require(disk.emergency_spill_ram(ram_b), "invalidation persist B branch");
                b = disk.plan_match(q36::detail::prefix_query(
                                        prompt_b, q36::detail::prefix_hash_chain(prompt_b)))
                        .value()
                        .entry_id;
                const auto pages_a = disk.test_main_page_ids(a);
                const auto pages_b = disk.test_main_page_ids(b);
                shared_page        = pages_a.front();
                require(a != b && pages_b.front() == shared_page && pages_a[1] != pages_b[1],
                        "invalidation fixture must share only first page");
                for (const bool state_error : {false, true}) {
                    require(disk.claim(b), "unexpected worker fixture claim");
                    if (state_error) {
                        disk.test_arm_fail_restore_state_invariant();
                    } else {
                        disk.test_arm_fail_restore_job();
                    }
                    const auto unexpected_ticket = disk.restore_device(b, target);
                    bool original_error          = false;
                    try {
                        disk.wait_copies(unexpected_ticket);
                    } catch (const std::logic_error&) { original_error = true; }
                    disk.cancel_restore();
                    disk.release_restore_ticket(unexpected_ticket);
                    disk.release(b);
                    require(original_error,
                            "unexpected worker error became a recoverable cache miss");
                }
                disk.test_break_object(pages_a[1], ninfer::runtime::kv_tiers::DiskObjectKind::Main);
                require(disk.claim(a), "invalidation claim A");
                const auto ticket = disk.restore_device(a, target);
                bool recoverable  = false;
                try {
                    disk.wait_copies(ticket);
                } catch (const ninfer::runtime::CacheRestoreFailure&) { recoverable = true; }
                disk.cancel_restore();
                disk.release_restore_ticket(ticket);
                disk.cancel_idle_spill();
                disk.release(a);
                require(recoverable, "corrupt disk read must report typed cache miss");
                if (tombstone_failure) { disk.test_arm_fail_tombstone(); }
                disk.invalidate_entry(a);
                require(!disk.claim(a) && !disk.load_host(a), "invalid source remained claimable");
                // The disk worker performs the eviction (and its tombstone attempt).
                require(wait_pred([&] { return disk.test_pending_invalidations() == 0; },
                                  std::chrono::seconds(10)),
                        "disk worker did not process the invalidation");
                const auto replanned = disk.plan_match(
                    q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
                require(!replanned || replanned->entry_id != a,
                        "invalid source selected by repeated request");
                require(!disk.ram_is_durable(ram_a), "invalid source left RAM falsely durable");
                if (tombstone_failure) {
                    require(disk.test_object_refcount(shared_page) == 2,
                            "failed tombstone released live shared references");
                    disk.invalidate_entry(a);
                    require(wait_pred([&] { return disk.test_pending_invalidations() == 0; },
                                      std::chrono::seconds(10)),
                            "disk worker did not retry the invalidation");
                }
                require(!disk.test_entry_in_index(a) && disk.test_object_refcount(shared_page) == 1,
                        "invalidation did not preserve surviving shared page");
                require(disk.test_retired_copy_events() == 0,
                        "failed restore leaked a copy ticket");
            }
            {
                auto cfg = disk_config(dir.path, ram, pool, nullptr,
                                       ninfer::SpeculativeBackend::None, 32ULL << 20, 4096);
                ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
                require(!disk.test_entry_in_index(a) && !disk.claim(a),
                        "invalid source resurrected on reopen");
                require(disk.claim(b), "valid shared entry lost on reopen");
                const auto ticket = disk.restore_device(b, target);
                disk.wait_copies(ticket);
                disk.release_restore_ticket(ticket);
                require(expect_mapped_pages_equal(pool, source, dest, 2, ctx,
                                                  "invalidation shared survivor") == 0,
                        "invalidation damaged surviving entry KV");
                disk.release(b);
            }
        } catch (const std::exception& error) {
            std::cerr << "failed restore invalidation: " << error.what() << '\n';
            return fail("failed restore source invalidation");
        }
    }
    return 0;
}

// Enumerate the executor/reader orderings at the publication boundaries. The
// helper thread below only releases a test barrier; all cache mutations run on
// this thread, as they do on the Engine executor.
int test_prefetch_interleaving_matrix(ninfer::DeviceContext& ctx) {
    enum class Boundary { Dequeued, Assigned, Reading, Filled };
    enum class Action { Promote, Cancel, Reclaim, Switch };
    std::uint32_t cases = 0;
    for (std::uint32_t readers = 1; readers <= 16; ++readers) {
        TmpDir dir("prefetch-schedule-matrix");
        constexpr std::uint32_t pages = 4;
        auto plan                     = plan_paged_cache(pages * 3, pages, 2,
                                                         {{ninfer::DType::I8, 64, 2},
                                                          {ninfer::DType::I8, 64, 2},
                                                          {ninfer::DType::FP16, 1, 2},
                                                          {ninfer::DType::FP16, 1, 2}});
        ninfer::DeviceArena arena(plan.bytes);
        ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
        ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
        auto source_a = pool.reserve(pages);
        auto source_b = pool.reserve(pages);
        auto dest     = pool.reserve(pages);
        source_a.materialize_pages(pages, ctx.stream);
        source_b.materialize_pages(pages, ctx.stream);
        dest.materialize_pages(pages, ctx.stream);
        fill_logical_pages(pool, source_a, 29);
        fill_logical_pages(pool, source_b, 93);
        auto cfg               = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
        cfg.restore_io_threads = readers;
        ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

        struct Cleanup {
            ninfer::runtime::kv_tiers::KVDiskCache& disk;

            ~Cleanup() {
                disk.test_release_restore_job_barrier();
                disk.test_release_page_read_barrier();
                disk.test_release_slot_assign_barrier();
                disk.test_release_restore_state_barrier();
                disk.cancel_restore();
            }
        } cleanup{disk};

        auto require = [](bool ok, const char* why) {
            if (!ok) { throw std::runtime_error(why); }
        };
        const std::vector<ninfer::TokenId> tokens_a(static_cast<std::size_t>(pages) * 64, 13);
        const std::vector<ninfer::TokenId> tokens_b(static_cast<std::size_t>(pages) * 64, 41);
        const auto ram_a = capture_tokens(ram, pool, source_a, ctx, tokens_a);
        const auto ram_b = capture_tokens(ram, pool, source_b, ctx, tokens_b);
        disk.note_ram_resident(ram_a, 0);
        disk.note_ram_resident(ram_b, 0);
        require(disk.emergency_spill_ram(ram_a), "matrix spill A");
        require(disk.emergency_spill_ram(ram_b), "matrix spill B");
        const auto prompt_a = text_prompt(tokens_a);
        const auto prompt_b = text_prompt(tokens_b);
        const auto a        = disk.plan_match(
            q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
        const auto b = disk.plan_match(
            q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
        require(a && b && a->entry_id != b->entry_id, "matrix distinct disk entries");
        ninfer::runtime::kv_tiers::DiskRestoreTarget target;
        target.text           = &dest;
        target.text_pool      = &pool;
        target.text_dst_pages = pages;
        target.stream         = ctx.copy_stream;
        auto release_barriers = [&] {
            disk.test_release_restore_job_barrier();
            disk.test_release_page_read_barrier();
            disk.test_release_slot_assign_barrier();
        };
        auto restore_exact = [&](std::uint64_t entry, const ninfer::PagedKVAllocation& source) {
            fill_logical_pages(pool, dest, 177);
            ctx.synchronize_all();
            disk.restore_device(entry, target);
            require(wait_pred(
                        [&] {
                            disk.pump_restore(ctx.copy_stream);
                            return disk.restore_failed() || disk.copies_ready();
                        },
                        std::chrono::seconds(8)),
                    "matrix restore timed out");
            require(!disk.restore_failed(), "matrix fresh restore failed");
            disk.wait_copies();
            require(expect_mapped_pages_equal(pool, source, dest, pages, ctx, "prefetch matrix") ==
                        0,
                    "matrix stale or incomplete KV");
        };
        for (const auto boundary :
             {Boundary::Dequeued, Boundary::Assigned, Boundary::Reading, Boundary::Filled}) {
            for (const auto action :
                 {Action::Promote, Action::Cancel, Action::Reclaim, Action::Switch}) {
                for (const bool fault : {false, true}) {
                    if (fault && boundary != Boundary::Reading) { continue; }
                    try {
                        disk.cancel_restore();
                        require(disk.claim(a->entry_id), "matrix initial claim");
                        const auto drops = disk.snapshot().drops;
                        if (boundary == Boundary::Dequeued) { disk.test_arm_restore_job_barrier(); }
                        if (boundary == Boundary::Assigned) { disk.test_arm_slot_assign_barrier(); }
                        if (boundary == Boundary::Reading) { disk.test_arm_page_read_barrier(); }
                        disk.prefetch_window(a->entry_id, 2, 0);
                        require(wait_pred(
                                    [&] {
                                        if (boundary == Boundary::Dequeued) {
                                            return disk.test_restore_job_dequeued();
                                        }
                                        if (boundary == Boundary::Assigned) {
                                            return disk.test_slot_assign_entered();
                                        }
                                        if (boundary == Boundary::Reading) {
                                            return disk.test_page_read_entered();
                                        }
                                        return disk.test_window_filled_for(a->entry_id) &&
                                               disk.test_disk_io_pins(a->entry_id) == 0;
                                    },
                                    std::chrono::seconds(3)),
                                "matrix boundary not reached");
                        if (fault) { disk.test_arm_fail_page_read(); }
                        auto selected = a->entry_id;
                        if (action == Action::Promote) {
                            // Let state preparation finish after the page reader has
                            // failed. This must not bill the same failed restore twice.
                            if (fault && readers > 1) { disk.test_arm_restore_state_barrier(); }
                            disk.restore_device(selected, target);
                            if (fault && readers > 1) {
                                require(wait_pred([&] { return disk.test_restore_state_entered(); },
                                                  std::chrono::seconds(3)),
                                        "matrix state owner not reached");
                            }
                            release_barriers();
                            if (fault && readers > 1) {
                                require(wait_pred([&] { return disk.restore_failed(); },
                                                  std::chrono::seconds(3)),
                                        "matrix page failure not published");
                                disk.test_release_restore_state_barrier();
                                require(wait_pred(
                                            [&] { return disk.test_restore_state_inflight() == 0; },
                                            std::chrono::seconds(3)),
                                        "matrix state owner did not drain");
                            }
                            require(wait_pred(
                                        [&] {
                                            disk.pump_restore(ctx.copy_stream);
                                            return disk.restore_failed() || disk.copies_ready();
                                        },
                                        std::chrono::seconds(8)),
                                    "matrix promoted restore timed out");
                            require(disk.restore_failed() == fault,
                                    "matrix promoted read result not propagated");
                            if (!fault) {
                                disk.wait_copies();
                                require(expect_mapped_pages_equal(pool, source_a, dest, pages, ctx,
                                                                  "matrix promotion") == 0,
                                        "matrix promotion lost prefetched bytes");
                            }
                            disk.cancel_restore();
                        } else if (action == Action::Cancel) {
                            const auto epoch     = disk.test_restore_epoch();
                            bool observed_cancel = false;
                            std::jthread release_after_cancel([&] {
                                observed_cancel =
                                    wait_pred([&] { return disk.test_restore_epoch() != epoch; },
                                              std::chrono::seconds(3));
                                release_barriers();
                            });
                            disk.cancel_restore();
                            release_after_cancel.join();
                            require(observed_cancel,
                                    "matrix cancellation did not invalidate epoch");
                        } else {
                            disk.release(a->entry_id);
                            if (action == Action::Switch) { selected = b->entry_id; }
                            require(disk.claim(selected), "matrix replacement claim");
                            release_barriers();
                        }
                        require(wait_pred([&] { return disk.test_disk_io_pins(a->entry_id) == 0; },
                                          std::chrono::seconds(3)),
                                "matrix abandoned reader pin leaked");
                        require(disk.test_window_inflight() == 0,
                                "matrix page read outlived its I/O pin");
                        if (disk.snapshot().drops !=
                            drops + (fault && action == Action::Promote ? 1u : 0u)) {
                            std::cerr << "matrix drop delta=" << disk.snapshot().drops - drops
                                      << '\n';
                        }
                        require(disk.snapshot().drops ==
                                    drops + (fault && action == Action::Promote ? 1u : 0u),
                                "matrix stale failure billed or live failure lost");
                        restore_exact(selected, action == Action::Switch ? source_b : source_a);
                        disk.cancel_restore();
                        disk.consume(selected);
                        require(disk.test_disk_io_pins(a->entry_id) == 0 &&
                                    disk.test_disk_io_pins(b->entry_id) == 0 &&
                                    ram.test_io_pins(ram_a) == 0 && ram.test_io_pins(ram_b) == 0,
                                "matrix completion leaked cache pins");
                        ++cases;
                    } catch (const std::exception& e) {
                        std::cerr << "prefetch matrix readers=" << readers
                                  << " boundary=" << static_cast<int>(boundary)
                                  << " action=" << static_cast<int>(action) << " fault=" << fault
                                  << ": " << e.what() << '\n';
                        return 1;
                    }
                }
            }
        }
    }
    std::cout << "prefetch interleaving matrix: " << cases << " schedules passed\n";
    return 0;
}

// OS workers can finish while either CUDA destination owner remains busy. Keep
// each DMA stream genuinely pending, then retire the cache session and reuse its
// destination. The controller performs no cache mutation; it only opens the gate
// once the executor has entered the corresponding CUDA drain.
int test_disk_retirement_with_blocked_dma(ninfer::DeviceContext& ctx) {
    std::uint32_t cases = 0;
    for (const std::uint32_t readers : {1u, 2u, 8u, 16u}) {
        for (const bool state_dma : {false, true}) {
            for (const bool shutdown : {false, true}) {
                TmpDir dir("disk-dma-retirement");
                auto plan = plan_paged_cache(6, 2, 2,
                                             {{ninfer::DType::I8, 64, 2},
                                              {ninfer::DType::I8, 64, 2},
                                              {ninfer::DType::FP16, 1, 2},
                                              {ninfer::DType::FP16, 1, 2}});
                ninfer::DeviceArena arena(plan.bytes);
                ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
                ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
                auto source_a    = pool.reserve(2);
                auto source_b    = pool.reserve(2);
                auto destination = pool.reserve(2);
                source_a.materialize_pages(2, ctx.stream);
                source_b.materialize_pages(2, ctx.stream);
                destination.materialize_pages(2, ctx.stream);
                fill_logical_pages(pool, source_a, 35);
                fill_logical_pages(pool, source_b, 129);
                ninfer::DeviceBuffer hidden_a_buffer(64), hidden_b_buffer(64),
                    hidden_out_buffer(64);
                hidden_a_buffer.fill(0x35);
                hidden_b_buffer.fill(0xc9);
                hidden_out_buffer.fill(0);
                ninfer::Tensor hidden_a(hidden_a_buffer.p, ninfer::DType::U8, {64});
                ninfer::Tensor hidden_b(hidden_b_buffer.p, ninfer::DType::U8, {64});
                ninfer::Tensor hidden_out(hidden_out_buffer.p, ninfer::DType::U8, {64});
                auto cfg               = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
                cfg.restore_io_threads = readers;
                cfg.hidden_bytes       = 64;
                auto disk = std::make_unique<ninfer::runtime::kv_tiers::KVDiskCache>(cfg);
                const std::vector<ninfer::TokenId> tokens_a(128, 23), tokens_b(128, 47);
                const auto ram_a =
                    capture_tokens_hidden(ram, pool, source_a, ctx, tokens_a, hidden_a);
                const auto ram_b =
                    capture_tokens_hidden(ram, pool, source_b, ctx, tokens_b, hidden_b);
                disk->note_ram_resident(ram_a, 0);
                disk->note_ram_resident(ram_b, 0);
                if (!disk->emergency_spill_ram(ram_a) || !disk->emergency_spill_ram(ram_b)) {
                    return fail("DMA retirement fixture spill failed");
                }
                const auto prompt_a = text_prompt(tokens_a), prompt_b = text_prompt(tokens_b);
                const auto a = disk->plan_match(
                    q36::detail::prefix_query(prompt_a, q36::detail::prefix_hash_chain(prompt_a)));
                const auto b = disk->plan_match(
                    q36::detail::prefix_query(prompt_b, q36::detail::prefix_hash_chain(prompt_b)));
                if (!a || !b || !disk->claim(a->entry_id)) {
                    return fail("DMA retirement fixture claim failed");
                }
                // Both pages must already occupy their window slots so the
                // first pump enqueues their H2D before joining state H2D.
                disk->prefetch_window(a->entry_id, 2, 0);
                if (!wait_pred(
                        [&] {
                            return disk->test_window_filled_for(a->entry_id) &&
                                   disk->test_disk_io_pins(a->entry_id) == 0;
                        },
                        std::chrono::seconds(3))) {
                    return fail("DMA retirement fixture prefetch did not complete");
                }
                ctx.synchronize_all();

                ninfer::test::StreamCopyGate gate;
                disk->test_before_restore_completion(
                    state_dma,
                    [](void* context, cudaStream_t stream) {
                        static_cast<ninfer::test::StreamCopyGate*>(context)->launch(stream);
                    },
                    &gate);

                struct ClearCompletionArm {
                    ninfer::runtime::kv_tiers::KVDiskCache* disk;

                    ~ClearCompletionArm() {
                        if (disk != nullptr) {
                            disk->test_before_restore_completion(false, nullptr, nullptr);
                        }
                    }
                } completion_arm{disk.get()};

                ninfer::runtime::kv_tiers::DiskRestoreTarget target;
                target.text           = &destination;
                target.text_pool      = &pool;
                target.text_dst_pages = 2;
                target.tail_hidden    = state_dma ? &hidden_out : nullptr;
                target.stream         = ctx.copy_stream;
                const auto old_ticket = disk->restore_device(a->entry_id, target);
                cudaEvent_t aggregate = nullptr;
                if (!wait_pred(
                        [&] {
                            disk->pump_restore(ctx.copy_stream);
                            aggregate = disk->test_copies_done();
                            if (state_dma) {
                                return disk->test_page_read_count() >= 2 &&
                                       !disk->test_window_assigned(0, 0) &&
                                       !disk->test_window_assigned(0, 1);
                            }
                            return aggregate != nullptr;
                        },
                        std::chrono::seconds(3)) ||
                    disk->restore_failed() || aggregate == nullptr ||
                    cudaEventQuery(aggregate) != cudaErrorNotReady || disk->copies_ready()) {
                    std::cerr << "DMA readiness readers=" << readers << " state=" << state_dma
                              << " shutdown=" << shutdown
                              << " copies_ready=" << disk->copies_ready()
                              << " live_join=" << (aggregate != nullptr) << '\n';
                    return fail("DMA retirement reported ready before CUDA transfer completion");
                }
                bool saw_drain = false;
                std::jthread controller([&] {
                    saw_drain = wait_pred([&] { return disk->test_waiting_h2d_drain(); },
                                          std::chrono::seconds(5));
                    gate.release();
                });
                if (shutdown) {
                    // Keep the owning pointer intact until the controller stops reading
                    // its observer; stop_io_threads follows the destructor's same drain.
                    disk->test_stop_io_threads();
                } else {
                    disk->cancel_restore();
                }
                controller.join();
                completion_arm.disk->test_before_restore_completion(false, nullptr, nullptr);
                completion_arm.disk = nullptr;
                if (!saw_drain) {
                    return fail("disk retired pending DMA without entering its CUDA drain");
                }
                disk->release_restore_ticket(old_ticket);
                disk->release(a->entry_id);
                if (shutdown) {
                    disk.reset();
                    disk = std::make_unique<ninfer::runtime::kv_tiers::KVDiskCache>(cfg);
                }
                // Poison and immediately reuse both destinations after the first
                // session retires. Late old DMA must not overwrite the next entry.
                fill_logical_pages(pool, destination, 201);
                hidden_out_buffer.fill(0);
                ctx.synchronize_all();
                if (!disk->claim(b->entry_id)) {
                    return fail("DMA retirement replacement claim failed");
                }
                target.text_dst_pages = 2;
                target.tail_hidden    = &hidden_out;
                const auto new_ticket = disk->restore_device(b->entry_id, target);
                if (!wait_pred(
                        [&] {
                            disk->pump_restore(ctx.copy_stream);
                            return disk->copies_ready() || disk->restore_failed();
                        },
                        std::chrono::seconds(5)) ||
                    disk->restore_failed()) {
                    return fail("DMA retirement replacement restore failed");
                }
                disk->wait_copies(new_ticket);
                if (expect_mapped_pages_equal(pool, source_b, destination, 2, ctx,
                                              "disk DMA retirement") != 0) {
                    return fail("late disk DMA corrupted replacement KV");
                }
                std::array<std::uint8_t, 64> actual_hidden{};
                CUDA_CHECK(cudaMemcpy(actual_hidden.data(), hidden_out.data, actual_hidden.size(),
                                      cudaMemcpyDeviceToHost));
                if (!std::all_of(actual_hidden.begin(), actual_hidden.end(),
                                 [](auto byte) { return byte == 0xc9; })) {
                    return fail("late disk state DMA corrupted replacement hidden");
                }
                disk->release_restore_ticket(new_ticket);
                disk->consume(b->entry_id);
                disk->cancel_restore();
                if (disk->test_disk_io_pins(a->entry_id) != 0 ||
                    disk->test_disk_io_pins(b->entry_id) != 0 ||
                    disk->test_retired_copy_events() != 0) {
                    return fail("DMA retirement leaked pins or event tickets");
                }
                ++cases;
            }
        }
    }
    std::cout << "disk DMA retirement: " << cases << " schedules passed\n";
    return 0;
}

int test_queued_prefetch_promotion_progresses_past_idle(ninfer::DeviceContext& ctx) {
    for (const std::uint32_t readers : {1u, 16u}) {
        for (const bool cancel_promoted : {false, true}) {
            TmpDir dir("promote-prefetch-idle");
            auto plan = plan_paged_cache(3, 1, 2,
                                         {{ninfer::DType::I8, 64, 2},
                                          {ninfer::DType::I8, 64, 2},
                                          {ninfer::DType::FP16, 1, 2},
                                          {ninfer::DType::FP16, 1, 2}});
            ninfer::DeviceArena arena(plan.bytes);
            ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
            ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
            auto source      = pool.reserve(1);
            auto idle_source = pool.reserve(1);
            auto destination = pool.reserve(1);
            source.materialize_pages(1, ctx.stream);
            idle_source.materialize_pages(1, ctx.stream);
            destination.materialize_pages(1, ctx.stream);
            fill_logical_pages(pool, source, 23);
            fill_logical_pages(pool, idle_source, 79);
            auto cfg               = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
            cfg.restore_io_threads = readers;
            ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

            struct Cleanup {
                ninfer::runtime::kv_tiers::KVDiskCache& disk;

                ~Cleanup() {
                    disk.test_release_payload_take_barrier();
                    disk.test_release_restore_job_barrier();
                    cancel_restore_releasing_dequeued_job(disk);
                    disk.cancel_idle_spill();
                }
            } cleanup{disk};

            const std::vector<ninfer::TokenId> tokens(64, 13);
            const auto ram_a = capture_tokens(ram, pool, source, ctx, tokens);
            disk.note_ram_resident(ram_a, 0);
            if (!disk.emergency_spill_ram(ram_a)) { return fail("promotion fixture spill failed"); }
            const auto prompt = text_prompt(tokens);
            const auto match  = disk.plan_match(
                q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
            if (!match || !disk.claim(match->entry_id)) {
                return fail("promotion fixture claim failed");
            }
            const auto ram_b =
                capture_tokens(ram, pool, idle_source, ctx, std::vector<ninfer::TokenId>(64, 47));
            disk.note_ram_resident(ram_b, 0);
            // Freeze the idle payload after dequeue. Its commit stays queued; the
            // executor can enqueue prefetch while that payload is still in hand.
            disk.test_arm_payload_take_barrier();
            disk.request_idle_spill();
            if (!wait_pred([&] { return disk.test_payload_take_entered(); },
                           std::chrono::seconds(3))) {
                return fail("promotion fixture idle spill never started");
            }
            disk.prefetch_window(match->entry_id, 1, 0);
            ninfer::runtime::kv_tiers::DiskRestoreTarget target;
            target.text           = &destination;
            target.text_pool      = &pool;
            target.text_dst_pages = 1;
            target.stream         = ctx.copy_stream;
            if (cancel_promoted) { disk.test_arm_restore_job_barrier(); }
            auto ticket = disk.restore_device(match->entry_id, target);
            if (cancel_promoted) {
                // With one reader the job is still queued behind the frozen idle
                // payload; with multiple readers it may be dequeued but cannot yet
                // assign a slot. Both cancellation routes must drop queue ownership.
                cancel_restore_releasing_dequeued_job(disk);
                disk.release_restore_ticket(ticket);
                if (disk.test_disk_io_pins(match->entry_id) != 0) {
                    return fail("cancelled promoted prefetch leaked its queued I/O pin");
                }
                disk.test_release_restore_job_barrier();
                disk.test_release_payload_take_barrier();
                disk.wait_idle_and_fsync();
                ticket = disk.restore_device(match->entry_id, target);
            }
            disk.test_release_payload_take_barrier();
            // Once idle payload finishes, demanded restore work must run before the
            // queued idle commit. Neither path may wait for the other to empty first.
            const bool progressed = wait_pred(
                [&] {
                    disk.pump_restore(ctx.copy_stream);
                    return disk.restore_failed() || disk.copies_ready();
                },
                std::chrono::seconds(5));
            if (!progressed || disk.restore_failed()) {
                std::cerr << "prefetch promotion readers=" << readers << " progress=" << progressed
                          << '\n';
                cancel_restore_releasing_dequeued_job(disk);
                disk.release_restore_ticket(ticket);
                disk.release(match->entry_id);
                return fail("queued prefetch and idle commit starved an active restore");
            }
            disk.wait_copies(ticket);
            disk.release_restore_ticket(ticket);
            if (expect_mapped_pages_equal(pool, source, destination, 1, ctx,
                                          "prefetch promotion") != 0) {
                return fail("prefetch promotion restored incorrect KV");
            }
            disk.consume(match->entry_id);
            disk.wait_idle_and_fsync();
            if (!disk.ram_is_durable(ram_b) || disk.test_disk_io_pins(match->entry_id) != 0 ||
                ram.test_io_pins(ram_b) != 0) {
                return fail("prefetch promotion lost idle spill progress or leaked pins");
            }
        }
    }
    std::cout << "queued prefetch promotion: 4 schedules passed\n";
    return 0;
}

int test_restore_io_threads_roundtrip(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-roundtrip");
    constexpr std::uint32_t kPages = 8;
    auto plan                      = plan_paged_cache(kPages * 2, kPages, 2,
                                                      {{ninfer::DType::I8, 64, 2},
                                                       {ninfer::DType::I8, 64, 2},
                                                       {ninfer::DType::FP16, 1, 2},
                                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(kPages);
    alloc.materialize_pages(kPages, ctx.stream);
    fill_logical_pages(pool, alloc, 21);
    auto cfg = reader_disk_config(dir.path, ram, pool, 64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens(static_cast<std::size_t>(kPages) * 64, 13);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("readers-roundtrip spill failed");
    }
    const auto prompt = text_prompt(tokens);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match || disk.test_main_page_ids(match->entry_id).size() < kPages) {
        alloc.release();
        return fail("readers-roundtrip did not store all main pages");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-roundtrip claim failed");
    }
    auto dest = pool.reserve(kPages);
    dest.materialize_pages(kPages, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = kPages;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "readers-roundtrip restore hung");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "readers-roundtrip threw: " << e.what() << '\n';
        return 1;
    }
    if (expect_mapped_pages_equal(pool, alloc, dest, kPages, ctx, "readers-roundtrip") != 0) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-roundtrip restored wrong KV");
    }
    disk.cancel_restore();
    disk.prefetch_window(match->entry_id, kPages, 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    dest.release();
    dest = pool.reserve(kPages);
    dest.materialize_pages(kPages, ctx.stream);
    target.text = &dest;
    disk.restore_device(match->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "readers-roundtrip second restore hung");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "readers-roundtrip second restore threw: " << e.what() << '\n';
        return 1;
    }
    if (expect_mapped_pages_equal(pool, alloc, dest, kPages, ctx, "readers-roundtrip-2") != 0) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-roundtrip second restore restored wrong KV");
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    fill_logical_pages(pool, alloc, 77);
    ctx.synchronize_all();
    std::vector<ninfer::TokenId> other(static_cast<std::size_t>(kPages) * 64, 9);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, other);
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        dest.release();
        return fail("readers-roundtrip writer spill after restore failed");
    }
    if (!disk.plan_match(q36::detail::prefix_query(
            text_prompt(other), q36::detail::prefix_hash_chain(text_prompt(other))))) {
        alloc.release();
        dest.release();
        return fail("readers-roundtrip writer spill was not hittable");
    }
    dest.release();
    alloc.release();
    return 0;
}

int test_restore_io_threads_idle_extra_readers(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-idle");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    auto cfg = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens(128, 4);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("readers-idle spill failed");
    }
    const auto prompt = text_prompt(tokens);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-idle match failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-idle claim failed");
    }
    auto dest = pool.reserve(4);
    dest.materialize_pages(2, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 2;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "readers-idle restore hung"); rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "readers-idle threw: " << e.what() << '\n';
        return 1;
    }
    if (expect_mapped_pages_equal(pool, alloc, dest, 2, ctx, "readers-idle") != 0) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-idle restored wrong KV");
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    fill_logical_pages(pool, alloc, 41);
    ctx.synchronize_all();
    std::vector<ninfer::TokenId> tokens_b(128, 8);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, tokens_b);
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("readers-idle spill B failed");
    }
    const auto match_b = disk.plan_match(q36::detail::prefix_query(
        text_prompt(tokens_b), q36::detail::prefix_hash_chain(text_prompt(tokens_b))));
    if (!match_b) {
        alloc.release();
        return fail("readers-idle match B failed");
    }
    if (!disk.claim(match_b->entry_id, match_b->hash_f, match_b->execution_frontier)) {
        alloc.release();
        return fail("readers-idle claim B failed");
    }
    dest = pool.reserve(4);
    dest.materialize_pages(2, ctx.stream);
    target.text = &dest;
    disk.restore_device(match_b->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "readers-idle restore B hung");
            rc != 0) {
            disk.release(match_b->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "readers-idle B threw: " << e.what() << '\n';
        return 1;
    }
    if (expect_mapped_pages_equal(pool, alloc, dest, 2, ctx, "readers-idle-B") != 0) {
        disk.cancel_restore();
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-idle B restored wrong KV");
    }
    disk.cancel_restore();
    disk.release(match_b->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_restore_io_threads_pread_fail(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-pread");
    constexpr std::uint32_t kPages = 8;
    auto plan                      = plan_paged_cache(kPages * 2, kPages, 2,
                                                      {{ninfer::DType::I8, 64, 2},
                                                       {ninfer::DType::I8, 64, 2},
                                                       {ninfer::DType::FP16, 1, 2},
                                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(kPages);
    alloc.materialize_pages(kPages, ctx.stream);
    fill_logical_pages(pool, alloc, 21);
    auto cfg = reader_disk_config(dir.path, ram, pool, 64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens_a(static_cast<std::size_t>(kPages) * 64, 13);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("readers-pread spill A failed");
    }
    fill_logical_pages(pool, alloc, 33);
    std::vector<ninfer::TokenId> tokens_b(static_cast<std::size_t>(kPages) * 64, 7);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, tokens_b);
    disk.note_ram_resident(ram_b, 0);
    if (!disk.emergency_spill_ram(ram_b)) {
        alloc.release();
        return fail("readers-pread spill B failed");
    }
    const auto match_a = disk.plan_match(q36::detail::prefix_query(
        text_prompt(tokens_a), q36::detail::prefix_hash_chain(text_prompt(tokens_a))));
    const auto match_b = disk.plan_match(q36::detail::prefix_query(
        text_prompt(tokens_b), q36::detail::prefix_hash_chain(text_prompt(tokens_b))));
    if (!match_a || !match_b || match_a->entry_id == match_b->entry_id) {
        alloc.release();
        return fail("readers-pread did not persist two entries");
    }
    const auto pages_a = disk.test_main_page_ids(match_a->entry_id);
    if (pages_a.size() < 4) {
        alloc.release();
        return fail("readers-pread A stored too few pages");
    }
    if (!disk.claim(match_a->entry_id, match_a->hash_f, match_a->execution_frontier)) {
        alloc.release();
        return fail("readers-pread claim A failed");
    }
    disk.test_break_object(pages_a[3], ninfer::runtime::kv_tiers::DiskObjectKind::Main);
    auto dest = pool.reserve(kPages);
    dest.materialize_pages(kPages, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = kPages;
    target.stream         = ctx.copy_stream;
    disk.restore_device(match_a->entry_id, target);
    bool threw = false;
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "readers-pread A restore hung");
            rc != 0) {
            disk.release(match_a->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::runtime_error&) { threw = true; }
    if (!threw) {
        disk.cancel_restore();
        disk.release(match_a->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-pread broken page did not fail restore");
    }
    disk.cancel_restore();
    disk.release(match_a->entry_id);
    if (!disk.plan_match(q36::detail::prefix_query(
            text_prompt(tokens_a), q36::detail::prefix_hash_chain(text_prompt(tokens_a))))) {
        dest.release();
        alloc.release();
        return fail("readers-pread consumed A after pread fail");
    }
    if (!disk.claim(match_b->entry_id, match_b->hash_f, match_b->execution_frontier)) {
        dest.release();
        alloc.release();
        return fail("readers-pread claim B failed");
    }
    dest.release();
    dest = pool.reserve(kPages);
    dest.materialize_pages(kPages, ctx.stream);
    target.text = &dest;
    disk.restore_device(match_b->entry_id, target);
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "readers-pread B restore hung");
            rc != 0) {
            disk.release(match_b->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "readers-pread B threw: " << e.what() << '\n';
        return 1;
    }
    if (expect_mapped_pages_equal(pool, alloc, dest, kPages, ctx, "readers-pread-B") != 0) {
        disk.cancel_restore();
        disk.release(match_b->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-pread B restored wrong KV after A failed");
    }
    disk.cancel_restore();
    disk.release(match_b->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_restore_io_threads_cancel_does_not_poison_next(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-cancel");
    constexpr std::uint32_t kPages = 8;
    auto plan                      = plan_paged_cache(kPages * 2, kPages, 2,
                                                      {{ninfer::DType::I8, 64, 2},
                                                       {ninfer::DType::I8, 64, 2},
                                                       {ninfer::DType::FP16, 1, 2},
                                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(kPages);
    alloc.materialize_pages(kPages, ctx.stream);
    fill_logical_pages(pool, alloc, 21);
    auto cfg = reader_disk_config(dir.path, ram, pool, 64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_restore_job_barrier(); }
    } barrier{disk};

    std::vector<ninfer::TokenId> tokens(static_cast<std::size_t>(kPages) * 64, 13);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("readers-cancel spill failed");
    }
    const auto prompt = text_prompt(tokens);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-cancel match failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-cancel claim failed");
    }
    auto dest = pool.reserve(kPages);
    dest.materialize_pages(kPages, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = kPages;
    target.stream         = ctx.copy_stream;
    disk.test_arm_restore_job_barrier();
    disk.restore_device(match->entry_id, target);
    const auto deq_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!disk.test_restore_job_dequeued() && std::chrono::steady_clock::now() < deq_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!disk.test_restore_job_dequeued()) {
        cancel_restore_releasing_dequeued_job(disk);
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-cancel RestoreRead was not dequeued");
    }
    cancel_restore_releasing_dequeued_job(disk);
    const auto drops_before = disk.snapshot().drops;
    disk.restore_device(match->entry_id, target);
    disk.test_release_restore_job_barrier();
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "readers-cancel restore hung");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        cancel_restore_releasing_dequeued_job(disk);
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "readers-cancel restore threw: " << e.what() << '\n';
        return 1;
    }
    if (disk.snapshot().drops != drops_before) {
        cancel_restore_releasing_dequeued_job(disk);
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-cancel poisoned the following restore");
    }
    if (expect_mapped_pages_equal(pool, alloc, dest, kPages, ctx, "readers-cancel") != 0) {
        cancel_restore_releasing_dequeued_job(disk);
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-cancel restored wrong KV");
    }
    cancel_restore_releasing_dequeued_job(disk);
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_restore_io_threads_single_state_owner(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-state-owner");
    constexpr std::uint32_t kPages = 8;
    auto plan                      = plan_paged_cache(kPages * 2, kPages, 2,
                                                      {{ninfer::DType::I8, 64, 2},
                                                       {ninfer::DType::I8, 64, 2},
                                                       {ninfer::DType::FP16, 1, 2},
                                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(kPages);
    alloc.materialize_pages(kPages, ctx.stream);
    fill_logical_pages(pool, alloc, 21);
    ninfer::DeviceBuffer hid(64);
    hid.fill(0xaa);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {64});
    auto cfg         = reader_disk_config(dir.path, ram, pool, 64ULL << 20, 4096);
    cfg.hidden_bytes = 64;
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_restore_state_barrier(); }
    } barrier{disk};

    std::vector<ninfer::TokenId> tokens(static_cast<std::size_t>(kPages) * 64, 13);
    const auto ram_id = capture_tokens_hidden(ram, pool, alloc, ctx, tokens, hidden);
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("readers-state-owner spill failed");
    }
    const auto prompt = text_prompt(tokens);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-state-owner match failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-state-owner claim failed");
    }
    ninfer::DeviceBuffer hid_out(64);
    ninfer::Tensor hidden_out(hid_out.p, ninfer::DType::U8, {64});
    auto dest = pool.reserve(kPages);
    dest.materialize_pages(kPages, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = kPages;
    target.tail_hidden    = &hidden_out;
    target.stream         = ctx.copy_stream;
    disk.test_arm_restore_state_barrier();
    disk.restore_device(match->entry_id, target);
    if (!wait_pred([&] { return disk.test_restore_state_entered(); }, std::chrono::seconds(2))) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-state-owner state load did not enter");
    }
    if (!wait_pred([&] { return disk.test_window_inflight() == 0; }, std::chrono::seconds(2))) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-state-owner page fills did not drain");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto inflight = disk.test_restore_state_inflight();
    if (inflight != 1) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "readers-state-owner concurrent state loads: inflight=" << inflight << '\n';
        return 1;
    }
    const auto spins = disk.test_restore_loop_idle_spins();
    if (spins != 0) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "readers-state-owner non-owner idle spins=" << spins << '\n';
        return fail("readers-state-owner non-owner workers spun during state load");
    }
    disk.test_release_restore_state_barrier();
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "readers-state-owner restore hung");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "readers-state-owner threw: " << e.what() << '\n';
        return 1;
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_restore_io_threads_idle_waits_for_restore(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-idle-wait");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    auto cfg = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_page_read_barrier(); }
    } barrier{disk};

    std::vector<ninfer::TokenId> tokens_a(128, 4);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("readers-idle-wait spill A failed");
    }
    fill_logical_pages(pool, alloc, 9);
    std::vector<ninfer::TokenId> tokens_b(128, 8);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, tokens_b);
    disk.note_ram_resident(ram_b, 0);
    const auto prompt = text_prompt(tokens_a);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-idle-wait match A failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-idle-wait claim A failed");
    }
    auto dest = pool.reserve(4);
    dest.materialize_pages(2, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 2;
    target.stream         = ctx.copy_stream;
    disk.test_set_payload_io_stall_ms(0);
    disk.test_arm_page_read_barrier();
    disk.restore_device(match->entry_id, target);
    if (!wait_pred([&] { return disk.test_page_read_entered(); }, std::chrono::seconds(2))) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-idle-wait restore pread did not enter");
    }
    disk.request_idle_spill();
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    if (disk.test_payload_io_entered()) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-idle-wait idle pwrite overlapped restore pread");
    }
    disk.test_release_page_read_barrier();
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "readers-idle-wait restore hung");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "readers-idle-wait threw: " << e.what() << '\n';
        return 1;
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

int test_claim_does_not_wait_other_ram_idle(ninfer::DeviceContext& ctx) {
    TmpDir dir("claim-duplex-idle");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    auto cfg = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens_a(128, 4);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("claim-duplex-idle spill A failed");
    }
    fill_logical_pages(pool, alloc, 9);
    std::vector<ninfer::TokenId> tokens_b(128, 8);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, tokens_b);
    disk.note_ram_resident(ram_b, 0);
    const auto prompt = text_prompt(tokens_a);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("claim-duplex-idle match A failed");
    }
    const auto drops_before = disk.snapshot().drops;
    // The other entry's idle pwrite stays held until the restore read has overlapped it.
    UnlockedIoHold write(disk, ninfer::runtime::kv_tiers::DiskUnlockedIo::PayloadWrite);
    disk.request_idle_spill();
    if (!write.entered()) {
        alloc.release();
        return fail("claim-duplex-idle idle never entered payload I/O");
    }
    write.arm();
    const bool claimed = disk.claim(match->entry_id, match->hash_f, match->execution_frontier);
    if (!write.disarm()) {
        if (claimed) { disk.release(match->entry_id); }
        alloc.release();
        return fail("claim-duplex-idle waited for other-ram idle persist");
    }
    if (!claimed) {
        alloc.release();
        return fail("claim-duplex-idle claim A failed");
    }
    auto dest = pool.reserve(4);
    dest.materialize_pages(2, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 2;
    target.stream         = ctx.copy_stream;
    write.arm();
    disk.restore_device(match->entry_id, target);
    if (!write.disarm()) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("claim-duplex-idle restore setup waited for other-ram idle persist");
    }
    if (!wait_pred([&] { return disk.test_page_read_count() != 0; }, std::chrono::seconds(10))) {
        write.release();
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("claim-duplex-idle RestoreRead did not overlap in-hand idle pwrite");
    }
    write.release();
    if (disk.snapshot().drops != drops_before) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("claim-duplex-idle counted in-hand idle as a drop");
    }
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "claim-duplex-idle restore hung");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "claim-duplex-idle threw: " << e.what() << '\n';
        return 1;
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    return 0;
}

// Reproduce the Engine's pre-slot ordering: claim and prefetch the disk
// source, fail a retained capture for RAM pressure, spill/evict the RAM victim,
// capture the retained lane, and only then install the disk restore target.
// The controller only releases reader barriers; every cache mutation remains
// on the executor thread.
int test_prefetch_before_retained_capture_pressure(ninfer::DeviceContext& ctx) {
    enum class Boundary { Dequeued, Assigned, Reading, Filled };
    std::uint32_t cases = 0;
    for (const std::uint32_t readers : {1U, 2U, 8U, 16U}) {
        for (const auto boundary :
             {Boundary::Dequeued, Boundary::Assigned, Boundary::Reading, Boundary::Filled}) {
            TmpDir dir("prefetch-retained-pressure");
            constexpr std::uint32_t pages = 2;
            auto plan                     = plan_paged_cache(8, pages, 2,
                                                             {{ninfer::DType::I8, 64, 2},
                                                              {ninfer::DType::I8, 64, 2},
                                                              {ninfer::DType::FP16, 1, 2},
                                                              {ninfer::DType::FP16, 1, 2}});
            ninfer::DeviceArena arena(plan.bytes);
            ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
            auto source          = pool.reserve(pages);
            auto victim_source   = pool.reserve(pages);
            auto retained_source = pool.reserve(pages);
            auto dest            = pool.reserve(pages);
            source.materialize_pages(pages, ctx.stream);
            victim_source.materialize_pages(pages, ctx.stream);
            retained_source.materialize_pages(pages, ctx.stream);
            dest.materialize_pages(pages, ctx.stream);
            fill_logical_pages(pool, source, 19);
            fill_logical_pages(pool, victim_source, 53);
            fill_logical_pages(pool, retained_source, 97);
            const std::vector<ninfer::TokenId> tokens_a(static_cast<std::size_t>(pages) * 64, 7);
            const std::vector<ninfer::TokenId> tokens_b(static_cast<std::size_t>(pages) * 64, 31);
            auto retained =
                text_prompt(std::vector<ninfer::TokenId>(static_cast<std::size_t>(pages) * 64, 59));
            retained.token_ids.push_back(0);
            q36::detail::ResidentPrefixIdentity identity;
            auto capture_source =
                make_source(retained, identity, retained_source, pool, ctx.copy_stream, pages * 64);
            std::size_t one_entry_bytes = 0;
            {
                ninfer::runtime::kv_tiers::KVRamCache probe(32ULL << 20);
                capture_tokens(probe, pool, source, ctx, tokens_a);
                one_entry_bytes = probe.snapshot().used_bytes;
            }
            ninfer::runtime::kv_tiers::KVRamCache ram(one_entry_bytes);
            auto cfg               = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
            cfg.restore_io_threads = readers;
            ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
            const auto release_barriers = [&] {
                disk.test_release_restore_job_barrier();
                disk.test_release_slot_assign_barrier();
                disk.test_release_page_read_barrier();
            };

            struct Cleanup {
                ninfer::runtime::kv_tiers::KVDiskCache& disk;

                ~Cleanup() {
                    disk.test_release_restore_job_barrier();
                    disk.test_release_slot_assign_barrier();
                    disk.test_release_page_read_barrier();
                    disk.cancel_restore();
                }
            } cleanup{disk};

            const auto require = [](bool ok, const char* why) {
                if (!ok) { throw std::runtime_error(why); }
            };
            try {
                const auto ram_a = capture_tokens(ram, pool, source, ctx, tokens_a);
                disk.note_ram_resident(ram_a, 0);
                require(disk.emergency_spill_ram(ram_a), "pressure persist source");
                require(ram.evict_one_unpinned(ram_a), "pressure evict durable source");
                disk.forget_ram_resident(ram_a);
                const auto ram_b = capture_tokens(ram, pool, victim_source, ctx, tokens_b);
                disk.note_ram_resident(ram_b, 0);
                const auto prompt = text_prompt(tokens_a);
                const auto match  = disk.plan_match(
                    q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
                require(match.has_value(), "pressure plan disk source");
                const std::uint64_t entry_id = match.value().entry_id;
                require(disk.claim(entry_id), "pressure claim disk source");
                if (boundary == Boundary::Dequeued) { disk.test_arm_restore_job_barrier(); }
                if (boundary == Boundary::Assigned) { disk.test_arm_slot_assign_barrier(); }
                if (boundary == Boundary::Reading) { disk.test_arm_page_read_barrier(); }
                disk.prefetch_window(entry_id, pages, 0);
                require(wait_pred(
                            [&] {
                                if (boundary == Boundary::Dequeued) {
                                    return disk.test_restore_job_dequeued();
                                }
                                if (boundary == Boundary::Assigned) {
                                    return disk.test_slot_assign_entered();
                                }
                                if (boundary == Boundary::Reading) {
                                    return disk.test_page_read_entered();
                                }
                                return disk.test_window_filled_for(entry_id) &&
                                       disk.test_disk_io_pins(entry_id) == 0;
                            },
                            std::chrono::seconds(3)),
                        "pressure prefetch boundary");
                require(ram.capture(capture_source).status ==
                            ninfer::runtime::kv_tiers::RamCaptureStatus::NeedsEviction,
                        "retained capture must encounter RAM pressure");
                disk.cancel_idle_spill();
                require(oldest_unpinned(ram) == ram_b, "pressure selects RAM victim");
                std::atomic<bool> saw_emergency{boundary == Boundary::Filled};
                std::jthread controller;
                if (boundary != Boundary::Filled) {
                    controller = std::jthread([&] {
                        saw_emergency.store(wait_pred([&] { return disk.test_emergency_queued(); },
                                                      std::chrono::seconds(3)));
                        release_barriers();
                    });
                }
                const bool spilled = disk.emergency_spill_ram(ram_b);
                if (controller.joinable()) { controller.join(); }
                require(saw_emergency.load(), "pressure emergency did not queue behind reader");
                require(spilled && disk.ram_is_durable(ram_b), "pressure emergency spill failed");
                const bool evicted = ram.evict_one_unpinned(ram_b);
                if (evicted) { disk.forget_ram_resident(ram_b); }
                require(evicted, "pressure victim remained pinned");
                const auto captured = ram.capture(capture_source);
                require(captured.status == ninfer::runtime::kv_tiers::RamCaptureStatus::Captured,
                        "retained capture did not recover after pressure");
                disk.note_ram_resident(captured.entry_id, 0);
                ninfer::runtime::kv_tiers::DiskRestoreTarget target;
                target.text           = &dest;
                target.text_pool      = &pool;
                target.text_dst_pages = pages;
                target.stream         = ctx.copy_stream;
                const auto ticket     = disk.restore_device(entry_id, target);
                require(wait_pred(
                            [&] {
                                disk.pump_restore(ctx.copy_stream);
                                return disk.restore_failed() || disk.copies_ready();
                            },
                            std::chrono::seconds(8)),
                        "pressure disk restore stalled");
                require(!disk.restore_failed(), "pressure disk source invalidated");
                disk.wait_copies(ticket);
                disk.release_restore_ticket(ticket);
                require(disk.test_retired_copy_events() == 0,
                        "pressure restore leaked event ticket");
                require(expect_mapped_pages_equal(pool, source, dest, pages, ctx,
                                                  "prefetch retained pressure") == 0,
                        "pressure restore changed source KV");
                require(disk.test_disk_io_pins(entry_id) == 0, "pressure restore leaked disk pin");
                disk.release(entry_id);
                ram.wait_pending_copies();
                ++cases;
            } catch (const std::exception& error) {
                std::cerr << "prefetch retained pressure readers=" << readers
                          << " boundary=" << static_cast<int>(boundary) << ": " << error.what()
                          << '\n';
                return fail("prefetch before retained capture pressure");
            }
        }
    }
    std::cout << "prefetch before retained capture pressure: " << cases << " schedules passed\n";
    return 0;
}

int test_restore_io_threads_emergency_waits_for_prefetch(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-emerg-wait");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    auto cfg = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_page_read_barrier(); }
    } barrier{disk};

    std::vector<ninfer::TokenId> tokens_a(128, 4);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("readers-emerg-wait spill A failed");
    }
    fill_logical_pages(pool, alloc, 9);
    std::vector<ninfer::TokenId> tokens_c(128, 8);
    const auto ram_c = capture_tokens(ram, pool, alloc, ctx, tokens_c);
    disk.note_ram_resident(ram_c, 0);
    const auto prompt = text_prompt(tokens_a);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-emerg-wait match A failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-emerg-wait claim A failed");
    }
    disk.test_set_payload_io_stall_ms(0);
    disk.test_arm_page_read_barrier();
    disk.prefetch_window(match->entry_id, 2, 0);
    if (!wait_pred([&] { return disk.test_page_read_entered(); }, std::chrono::seconds(2))) {
        disk.release(match->entry_id);
        alloc.release();
        return fail("readers-emerg-wait prefetch pread did not enter");
    }
    std::atomic<bool> spilled{false};
    std::thread emergency([&] { spilled.store(disk.emergency_spill_ram(ram_c)); });
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    const bool overlapped = disk.test_payload_io_entered();
    disk.test_release_page_read_barrier();
    if (emergency.joinable()) { emergency.join(); }
    disk.release(match->entry_id);
    alloc.release();
    if (overlapped) {
        return fail("readers-emerg-wait emergency pwrite overlapped prefetch pread");
    }
    if (!spilled.load()) {
        return fail("readers-emerg-wait emergency spill failed after prefetch");
    }
    return 0;
}

int test_restore_io_threads_prefetch_at_most_two_pages(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-prefetch-2");
    constexpr std::uint32_t kPages = 8;
    auto plan                      = plan_paged_cache(kPages * 2, kPages, 2,
                                                      {{ninfer::DType::I8, 64, 2},
                                                       {ninfer::DType::I8, 64, 2},
                                                       {ninfer::DType::FP16, 1, 2},
                                                       {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(kPages);
    alloc.materialize_pages(kPages, ctx.stream);
    fill_logical_pages(pool, alloc, 21);
    auto cfg = reader_disk_config(dir.path, ram, pool, 64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens(static_cast<std::size_t>(kPages) * 64, 13);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("readers-prefetch-2 spill failed");
    }
    const auto prompt = text_prompt(tokens);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-prefetch-2 match failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-prefetch-2 claim failed");
    }
    disk.prefetch_window(match->entry_id, kPages, 0);
    if (!wait_pred([&] { return disk.test_page_read_count() > 0; }, std::chrono::seconds(2))) {
        disk.release(match->entry_id);
        alloc.release();
        return fail("readers-prefetch-2 did not read any page");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    const int reads = disk.test_page_read_count();
    disk.release(match->entry_id);
    alloc.release();
    if (reads > 2) {
        std::cerr << "readers-prefetch-2 queued " << reads << " page reads\n";
        return fail("readers-prefetch-2 prefetched more than 2 pages");
    }
    return 0;
}

int test_restore_io_threads_restore_does_not_double_fill_prefetch(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-no-dup");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    auto cfg = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_restore_job_barrier(); }
    } barrier{disk};

    std::vector<ninfer::TokenId> tokens(128, 4);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("readers-no-dup spill failed");
    }
    const auto prompt = text_prompt(tokens);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-no-dup match failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-no-dup claim failed");
    }
    auto dest = pool.reserve(4);
    dest.materialize_pages(2, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 2;
    target.stream         = ctx.copy_stream;
    disk.test_arm_restore_job_barrier();
    disk.prefetch_window(match->entry_id, 2, 0);
    if (!wait_pred([&] { return disk.test_restore_job_dequeued(); }, std::chrono::seconds(2))) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-no-dup prefetch was not dequeued");
    }
    disk.restore_device(match->entry_id, target);
    disk.test_release_restore_job_barrier();
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "readers-no-dup restore hung");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "readers-no-dup threw: " << e.what() << '\n';
        return 1;
    }
    const int reads = disk.test_page_read_count();
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    if (reads != 2) {
        std::cerr << "readers-no-dup page reads=" << reads << '\n';
        return fail("readers-no-dup RestoreRead duplicated PrefetchWindow pages");
    }
    return 0;
}

int test_restore_io_threads_cancel_drains_state(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-cancel-state");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    ninfer::DeviceBuffer hid(64);
    hid.fill(0xaa);
    ninfer::Tensor hidden(hid.p, ninfer::DType::U8, {64});
    auto cfg         = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    cfg.hidden_bytes = 64;
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens(128, 4);
    const auto ram_id = capture_tokens_hidden(ram, pool, alloc, ctx, tokens, hidden);
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("readers-cancel-state spill failed");
    }
    const auto prompt = text_prompt(tokens);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-cancel-state match failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-cancel-state claim failed");
    }
    ninfer::DeviceBuffer hid_out(64);
    ninfer::Tensor hidden_out(hid_out.p, ninfer::DType::U8, {64});
    auto dest = pool.reserve(4);
    dest.materialize_pages(2, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 2;
    target.tail_hidden    = &hidden_out;
    target.stream         = ctx.copy_stream;
    disk.test_set_state_decode_stall_ms(150);
    disk.restore_device(match->entry_id, target);
    if (!wait_pred([&] { return disk.test_restore_state_inflight() >= 1; },
                   std::chrono::seconds(2))) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-cancel-state never entered state load");
    }
    disk.cancel_restore();
    const auto inflight = disk.test_restore_state_inflight();
    disk.test_set_state_decode_stall_ms(0);
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    if (inflight != 0) {
        std::cerr << "readers-cancel-state inflight after cancel=" << inflight << '\n';
        return fail("readers-cancel-state returned with state I/O still running");
    }
    return 0;
}

int test_restore_io_threads_emergency_waits_for_in_hand_reader(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-emerg-claim");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    auto cfg = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_restore_job_barrier(); }
    } barrier{disk};

    std::vector<ninfer::TokenId> tokens_a(128, 4);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("readers-emerg-claim spill A failed");
    }
    fill_logical_pages(pool, alloc, 9);
    std::vector<ninfer::TokenId> tokens_c(128, 8);
    const auto ram_c = capture_tokens(ram, pool, alloc, ctx, tokens_c);
    disk.note_ram_resident(ram_c, 0);
    const auto prompt = text_prompt(tokens_a);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-emerg-claim match A failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-emerg-claim claim A failed");
    }
    disk.test_set_payload_io_stall_ms(0);
    disk.test_arm_restore_job_barrier();
    disk.prefetch_window(match->entry_id, 2, 0);
    if (!wait_pred([&] { return disk.test_restore_job_dequeued(); }, std::chrono::seconds(2))) {
        disk.release(match->entry_id);
        alloc.release();
        return fail("readers-emerg-claim prefetch was not dequeued");
    }
    std::atomic<bool> spilled{false};
    std::thread emergency([&] { spilled.store(disk.emergency_spill_ram(ram_c)); });
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    const bool overlapped = disk.test_payload_io_entered();
    disk.test_release_restore_job_barrier();
    if (emergency.joinable()) { emergency.join(); }
    disk.release(match->entry_id);
    alloc.release();
    if (overlapped) {
        return fail("readers-emerg-claim emergency pwrite overlapped in-hand prefetch");
    }
    if (!spilled.load()) {
        return fail("readers-emerg-claim emergency spill failed after in-hand prefetch");
    }
    return 0;
}

int test_restore_io_threads_readers_sleep_while_emergency(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-emerg-sleep");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    auto cfg = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens_a(128, 4);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("readers-emerg-sleep spill A failed");
    }
    fill_logical_pages(pool, alloc, 9);
    std::vector<ninfer::TokenId> tokens_c(128, 8);
    const auto ram_c = capture_tokens(ram, pool, alloc, ctx, tokens_c);
    disk.note_ram_resident(ram_c, 0);
    const auto prompt = text_prompt(tokens_a);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-emerg-sleep match A failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-emerg-sleep claim A failed");
    }
    // The emergency pwrite stays in hand until the parked prefetch has been observed.
    UnlockedIoHold write(disk, ninfer::runtime::kv_tiers::DiskUnlockedIo::PayloadWrite);
    std::atomic<bool> spilled{false};
    std::thread emergency([&] { spilled.store(disk.emergency_spill_ram(ram_c)); });
    if (!write.entered()) {
        write.release();
        if (emergency.joinable()) { emergency.join(); }
        disk.release(match->entry_id);
        alloc.release();
        return fail("readers-emerg-sleep emergency never entered payload I/O");
    }
    disk.test_reset_restore_loop_idle_spins();
    disk.prefetch_window(match->entry_id, 2, 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto spins = disk.test_restore_loop_idle_spins();
    const int reads  = disk.test_page_read_count();
    write.release();
    if (emergency.joinable()) { emergency.join(); }
    disk.release(match->entry_id);
    alloc.release();
    if (reads != 0) { return fail("readers-emerg-sleep prefetch pread ran during emergency"); }
    if (spins != 0) {
        std::cerr << "readers-emerg-sleep restore_loop idle spins=" << spins << '\n';
        return fail("readers-emerg-sleep restore workers spun on parked prefetch");
    }
    if (!spilled.load()) { return fail("readers-emerg-sleep emergency spill failed"); }
    return 0;
}

int test_restore_io_threads_restore_waits_for_in_hand_emergency(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-restore-emerg");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    auto cfg = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens_a(128, 4);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("readers-restore-emerg spill A failed");
    }
    fill_logical_pages(pool, alloc, 9);
    std::vector<ninfer::TokenId> tokens_c(128, 8);
    const auto ram_c = capture_tokens(ram, pool, alloc, ctx, tokens_c);
    disk.note_ram_resident(ram_c, 0);
    const auto prompt = text_prompt(tokens_a);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-restore-emerg match A failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-restore-emerg claim A failed");
    }
    auto dest = pool.reserve(4);
    dest.materialize_pages(2, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 2;
    target.stream         = ctx.copy_stream;
    // The emergency pwrite stays in hand until the restore has had time to (wrongly) read.
    UnlockedIoHold write(disk, ninfer::runtime::kv_tiers::DiskUnlockedIo::PayloadWrite);
    std::atomic<bool> spilled{false};
    std::thread emergency([&] { spilled.store(disk.emergency_spill_ram(ram_c)); });
    if (!write.entered()) {
        write.release();
        if (emergency.joinable()) { emergency.join(); }
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-restore-emerg emergency never entered payload I/O");
    }
    write.arm();
    disk.restore_device(match->entry_id, target);
    const bool setup_returned = write.disarm();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const bool overlapped = disk.test_page_read_count() != 0;
    write.release();
    if (emergency.joinable()) { emergency.join(); }
    if (!setup_returned) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-restore-emerg restore setup blocked on the in-hand emergency pwrite");
    }
    if (overlapped) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-restore-emerg RestoreRead overlapped in-hand emergency pwrite");
    }
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "readers-restore-emerg restore hung");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "readers-restore-emerg threw: " << e.what() << '\n';
        return 1;
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    if (!spilled.load()) { return fail("readers-restore-emerg emergency spill failed"); }
    return 0;
}

int test_restore_io_threads_prefetch_waits_for_in_hand_idle(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-prefetch-idle");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    auto cfg = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> tokens_a(128, 4);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("readers-prefetch-idle spill A failed");
    }
    fill_logical_pages(pool, alloc, 9);
    std::vector<ninfer::TokenId> tokens_b(128, 8);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, tokens_b);
    disk.note_ram_resident(ram_b, 0);
    const auto prompt = text_prompt(tokens_a);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-prefetch-idle match A failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-prefetch-idle claim A failed");
    }
    // The idle pwrite stays in hand until the prefetch has had time to (wrongly) read.
    UnlockedIoHold write(disk, ninfer::runtime::kv_tiers::DiskUnlockedIo::PayloadWrite);
    disk.request_idle_spill();
    if (!write.entered()) {
        write.release();
        disk.release(match->entry_id);
        alloc.release();
        return fail("readers-prefetch-idle idle never entered payload I/O");
    }
    disk.prefetch_window(match->entry_id, 2, 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const bool overlapped = disk.test_page_read_count() != 0;
    write.release();
    disk.release(match->entry_id);
    alloc.release();
    if (overlapped) {
        return fail("readers-prefetch-idle prefetch pread overlapped in-hand idle pwrite");
    }
    return 0;
}

int test_restore_io_threads_wait_idle_waits_for_in_hand_reader(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-wait-idle-claim");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    auto cfg = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_restore_job_barrier(); }
    } barrier{disk};

    std::vector<ninfer::TokenId> tokens_a(128, 4);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("readers-wait-idle-claim spill A failed");
    }
    const auto prompt = text_prompt(tokens_a);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-wait-idle-claim match A failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-wait-idle-claim claim A failed");
    }
    disk.test_arm_restore_job_barrier();
    disk.prefetch_window(match->entry_id, 2, 0);
    if (!wait_pred([&] { return disk.test_restore_job_dequeued(); }, std::chrono::seconds(2))) {
        disk.release(match->entry_id);
        alloc.release();
        return fail("readers-wait-idle-claim prefetch was not dequeued");
    }
    std::atomic<bool> idle_done{false};
    std::thread idle_waiter([&] {
        disk.wait_idle_and_fsync();
        idle_done.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    const bool returned_early = idle_done.load();
    disk.test_release_restore_job_barrier();
    if (idle_waiter.joinable()) { idle_waiter.join(); }
    disk.release(match->entry_id);
    alloc.release();
    if (returned_early) {
        return fail("readers-wait-idle-claim wait_idle returned during in-hand reader job");
    }
    return 0;
}

int test_restore_io_threads_restore_waits_for_taken_emergency(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-restore-taken");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    auto cfg = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_payload_take_barrier(); }
    } barrier{disk};

    std::vector<ninfer::TokenId> tokens_a(128, 4);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("readers-restore-taken spill A failed");
    }
    fill_logical_pages(pool, alloc, 9);
    std::vector<ninfer::TokenId> tokens_c(128, 8);
    const auto ram_c = capture_tokens(ram, pool, alloc, ctx, tokens_c);
    disk.note_ram_resident(ram_c, 0);
    const auto prompt = text_prompt(tokens_a);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-restore-taken match A failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-restore-taken claim A failed");
    }
    auto dest = pool.reserve(4);
    dest.materialize_pages(2, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 2;
    target.stream         = ctx.copy_stream;
    disk.test_arm_payload_take_barrier();
    std::atomic<bool> spilled{false};
    std::thread emergency([&] { spilled.store(disk.emergency_spill_ram(ram_c)); });
    if (!wait_pred([&] { return disk.test_payload_take_entered(); }, std::chrono::seconds(2))) {
        disk.test_release_payload_take_barrier();
        if (emergency.joinable()) { emergency.join(); }
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-restore-taken emergency was not taken");
    }
    disk.restore_device(match->entry_id, target);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const bool overlapped = disk.test_page_read_count() != 0;
    disk.test_release_payload_take_barrier();
    if (emergency.joinable()) { emergency.join(); }
    if (overlapped) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-restore-taken RestoreRead overlapped taken emergency before payload");
    }
    try {
        if (const int rc = wait_restore_bounded(disk, ctx, "readers-restore-taken restore hung");
            rc != 0) {
            disk.release(match->entry_id);
            dest.release();
            alloc.release();
            return rc;
        }
    } catch (const std::exception& e) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        std::cerr << "readers-restore-taken threw: " << e.what() << '\n';
        return 1;
    }
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    if (!spilled.load()) { return fail("readers-restore-taken emergency spill failed"); }
    return 0;
}

int test_restore_io_threads_prefetch_does_not_cancel_in_hand_idle(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-prefetch-nocancel");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    auto cfg = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() {
            disk.test_release_payload_take_barrier();
            disk.test_release_restore_job_barrier();
        }
    } barrier{disk};

    std::vector<ninfer::TokenId> tokens_a(128, 4);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("readers-prefetch-nocancel spill A failed");
    }
    fill_logical_pages(pool, alloc, 9);
    std::vector<ninfer::TokenId> tokens_b(128, 8);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, tokens_b);
    disk.note_ram_resident(ram_b, 0);
    const auto prompt = text_prompt(tokens_a);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-prefetch-nocancel match A failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-prefetch-nocancel claim A failed");
    }
    disk.test_arm_payload_take_barrier();
    disk.test_arm_restore_job_barrier();
    disk.request_idle_spill();
    if (!wait_pred([&] { return disk.test_payload_take_entered(); }, std::chrono::seconds(2))) {
        disk.test_release_payload_take_barrier();
        disk.test_release_restore_job_barrier();
        disk.release(match->entry_id);
        alloc.release();
        return fail("readers-prefetch-nocancel idle was not taken");
    }
    disk.prefetch_window(match->entry_id, 2, 0);
    (void)wait_pred([&] { return disk.test_restore_job_dequeued(); },
                    std::chrono::milliseconds(200));
    disk.test_release_payload_take_barrier();
    disk.test_release_restore_job_barrier();
    std::atomic<bool> idle_done{false};
    std::thread idle_waiter([&] {
        disk.wait_idle_and_fsync();
        idle_done.store(true);
    });
    if (!wait_pred([&] { return idle_done.load(); }, std::chrono::seconds(8))) {
        idle_waiter.detach();
        disk.release(match->entry_id);
        alloc.release();
        return fail("readers-prefetch-nocancel wait_idle hung");
    }
    if (idle_waiter.joinable()) { idle_waiter.join(); }
    const bool durable = disk.ram_is_durable(ram_b);
    disk.release(match->entry_id);
    alloc.release();
    if (!durable) { return fail("readers-prefetch-nocancel prefetch cancelled in-hand idle"); }
    return 0;
}

int test_restore_io_threads_already_does_not_treat_unfilled_as_page0(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-already-00");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    auto cfg = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_slot_assign_barrier(); }
    } barrier{disk};

    std::vector<ninfer::TokenId> tokens(128, 4);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    if (!disk.emergency_spill_ram(ram_id)) {
        alloc.release();
        return fail("readers-already-00 spill failed");
    }
    const auto prompt = text_prompt(tokens);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-already-00 match failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-already-00 claim failed");
    }
    auto dest = pool.reserve(4);
    dest.materialize_pages(2, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 2;
    target.stream         = ctx.copy_stream;
    disk.test_arm_fail_page_read();
    disk.test_arm_slot_assign_barrier();
    disk.restore_device(match->entry_id, target);
    if (!wait_pred(
            [&] {
                return disk.test_slot_assign_entered() && disk.test_window_assigned(0, 1) &&
                       !disk.test_restore_read_queued(0, 0) && !disk.test_reader_claim(0, 0);
            },
            std::chrono::seconds(2))) {
        disk.cancel_restore();
        disk.release(match->entry_id);
        dest.release();
        alloc.release();
        return fail("readers-already-00 page 1 assigned without page 0 still covering");
    }
    disk.restore_device(match->entry_id, target);
    const bool covering = disk.test_restore_read_queued(0, 0) || disk.test_reader_claim(0, 0) ||
                          disk.test_window_assigned(0, 0);
    disk.test_release_slot_assign_barrier();
    disk.cancel_restore();
    disk.release(match->entry_id);
    dest.release();
    alloc.release();
    if (!covering) { return fail("readers-already-00 skipped RestoreRead for main page 0"); }
    return 0;
}

int test_restore_io_threads_payload_throw_does_not_leak_inflight(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-payload-throw");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    auto cfg = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_payload_take_barrier(); }
    } barrier{disk};

    std::vector<ninfer::TokenId> tokens_a(128, 4);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("readers-payload-throw spill A failed");
    }
    fill_logical_pages(pool, alloc, 9);
    std::vector<ninfer::TokenId> tokens_c(128, 8);
    const auto ram_c = capture_tokens(ram, pool, alloc, ctx, tokens_c);
    disk.note_ram_resident(ram_c, 0);
    disk.test_arm_payload_take_barrier();
    disk.test_arm_fail_after_payload_take();
    std::thread emergency([&] { (void)disk.emergency_spill_ram(ram_c); });
    if (!wait_pred([&] { return disk.test_payload_take_entered(); }, std::chrono::seconds(2))) {
        disk.test_release_payload_take_barrier();
        if (emergency.joinable()) { emergency.join(); }
        alloc.release();
        return fail("readers-payload-throw emergency was not taken");
    }
    disk.test_release_payload_take_barrier();
    std::atomic<bool> idle_done{false};
    std::thread idle_waiter([&] {
        disk.wait_idle_and_fsync();
        idle_done.store(true);
    });
    if (!wait_pred([&] { return idle_done.load(); }, std::chrono::seconds(5))) {
        idle_waiter.detach();
        if (emergency.joinable()) { emergency.detach(); }
        alloc.release();
        return fail("readers-payload-throw wait_idle hung after payload-take throw");
    }
    if (idle_waiter.joinable()) { idle_waiter.join(); }
    if (emergency.joinable()) { emergency.join(); }
    const auto inflight = disk.test_payload_io_inflight();
    alloc.release();
    if (inflight != 0) {
        std::cerr << "readers-payload-throw inflight=" << inflight << '\n';
        return fail("readers-payload-throw leaked payload_io_inflight_");
    }
    return 0;
}

int test_restore_io_threads_idle_beats_queued_prefetch(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-idle-gt-prefetch");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    auto cfg = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_payload_take_barrier(); }
    } barrier{disk};

    std::vector<ninfer::TokenId> tokens_a(128, 4);
    const auto ram_a = capture_tokens(ram, pool, alloc, ctx, tokens_a);
    disk.note_ram_resident(ram_a, 0);
    if (!disk.emergency_spill_ram(ram_a)) {
        alloc.release();
        return fail("readers-idle-gt-prefetch spill A failed");
    }
    fill_logical_pages(pool, alloc, 9);
    std::vector<ninfer::TokenId> tokens_b(128, 8);
    const auto ram_b = capture_tokens(ram, pool, alloc, ctx, tokens_b);
    disk.note_ram_resident(ram_b, 0);
    const auto prompt = text_prompt(tokens_a);
    const auto match =
        disk.plan_match(q36::detail::prefix_query(prompt, q36::detail::prefix_hash_chain(prompt)));
    if (!match) {
        alloc.release();
        return fail("readers-idle-gt-prefetch match A failed");
    }
    if (!disk.claim(match->entry_id, match->hash_f, match->execution_frontier)) {
        alloc.release();
        return fail("readers-idle-gt-prefetch claim A failed");
    }
    disk.test_arm_payload_take_barrier();
    disk.request_idle_spill();
    if (!wait_pred([&] { return disk.test_payload_take_entered(); }, std::chrono::seconds(2))) {
        disk.test_release_payload_take_barrier();
        disk.release(match->entry_id);
        alloc.release();
        return fail("readers-idle-gt-prefetch idle was not taken");
    }
    disk.prefetch_window(match->entry_id, 2, 0);
    disk.test_release_payload_take_barrier();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const auto preempted = disk.test_prefetch_preempted_idle();
    disk.release(match->entry_id);
    alloc.release();
    if (preempted != 0) {
        std::cerr << "readers-idle-gt-prefetch prefetch-over-idle=" << preempted << '\n';
        return fail("readers-idle-gt-prefetch prefetch took while idle remained queued");
    }
    return 0;
}

int test_restore_io_threads_emergency_waits_for_filled_window(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-filled-window");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 11);
    auto cfg = reader_disk_config(dir.path, ram, pool, 64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> parent_tokens(63, 4);
    const auto ram_p = capture_tokens(ram, pool, alloc, ctx, parent_tokens);
    disk.note_ram_resident(ram_p, 0);
    if (!disk.emergency_spill_ram(ram_p)) {
        alloc.release();
        return fail("readers-filled-window parent spill failed");
    }
    const auto match_p = disk.plan_match(q36::detail::prefix_query(
        text_prompt(parent_tokens), q36::detail::prefix_hash_chain(text_prompt(parent_tokens))));
    if (!match_p) {
        alloc.release();
        return fail("readers-filled-window parent match failed");
    }
    const std::uint64_t entry_id = match_p->entry_id;
    auto dest                    = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    disk.restore_device(entry_id, target);
    if (!wait_pred([&] { return disk.test_window_filled_for(entry_id); },
                   std::chrono::seconds(2))) {
        disk.cancel_restore();
        dest.release();
        alloc.release();
        return fail("readers-filled-window restore did not fill a window slot");
    }
    fill_logical_pages(pool, alloc, 99);
    ctx.synchronize_all();
    std::vector<ninfer::TokenId> child_tokens = parent_tokens;
    child_tokens.push_back(0);
    const auto ram_c = capture_tokens(ram, pool, alloc, ctx, child_tokens);
    ram.set_disk_entry_id(ram_c, entry_id);
    disk.note_ram_resident(ram_c, entry_id);
    std::atomic<bool> spilled{false};
    std::thread extend([&] { spilled.store(disk.emergency_spill_ram(ram_c)); });
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    const bool overlapped = spilled.load();
    disk.cancel_restore();
    if (extend.joinable()) { extend.join(); }
    dest.release();
    alloc.release();
    if (overlapped) {
        return fail("readers-filled-window emergency committed over filled restore window");
    }
    return 0;
}

int test_restore_io_threads_destructor_joins_queued_emergency(ninfer::DeviceContext& ctx) {
    TmpDir dir("readers-dtor-join");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 11);
    auto cfg = reader_disk_config(dir.path, ram, pool, 64ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));
    std::vector<ninfer::TokenId> parent_tokens(63, 4);
    const auto ram_p = capture_tokens(ram, pool, alloc, ctx, parent_tokens);
    disk.note_ram_resident(ram_p, 0);
    if (!disk.emergency_spill_ram(ram_p)) {
        alloc.release();
        return fail("readers-dtor-join parent spill failed");
    }
    const auto match_p = disk.plan_match(q36::detail::prefix_query(
        text_prompt(parent_tokens), q36::detail::prefix_hash_chain(text_prompt(parent_tokens))));
    if (!match_p) {
        alloc.release();
        return fail("readers-dtor-join parent match failed");
    }
    const std::uint64_t entry_id = match_p->entry_id;
    auto dest                    = pool.reserve(2);
    dest.materialize_pages(1, ctx.stream);
    ninfer::runtime::kv_tiers::DiskRestoreTarget target;
    target.text           = &dest;
    target.text_pool      = &pool;
    target.text_dst_pages = 1;
    target.stream         = ctx.copy_stream;
    disk.restore_device(entry_id, target);
    if (!wait_pred([&] { return disk.test_window_filled_for(entry_id); },
                   std::chrono::seconds(2))) {
        disk.cancel_restore();
        dest.release();
        alloc.release();
        return fail("readers-dtor-join restore did not fill a window slot");
    }
    fill_logical_pages(pool, alloc, 99);
    ctx.synchronize_all();
    std::vector<ninfer::TokenId> child_tokens = parent_tokens;
    child_tokens.push_back(0);
    const auto ram_c = capture_tokens(ram, pool, alloc, ctx, child_tokens);
    ram.set_disk_entry_id(ram_c, entry_id);
    disk.note_ram_resident(ram_c, entry_id);
    std::thread extend([&] { (void)disk.emergency_spill_ram(ram_c); });
    if (!wait_pred([&] { return disk.test_emergency_queued(); }, std::chrono::seconds(2))) {
        disk.cancel_restore();
        if (extend.joinable()) { extend.join(); }
        dest.release();
        alloc.release();
        return fail("readers-dtor-join emergency was not queued");
    }
    std::atomic<bool> joined{false};
    std::thread stopper([&] {
        disk.test_stop_io_threads();
        joined.store(true);
    });
    if (!wait_pred([&] { return joined.load(); }, std::chrono::seconds(8))) {
        stopper.detach();
        extend.detach();
        dest.release();
        alloc.release();
        return fail("readers-dtor-join destructor hung with queued same-entry emergency");
    }
    if (stopper.joinable()) { stopper.join(); }
    if (extend.joinable()) { extend.join(); }
    dest.release();
    alloc.release();
    return 0;
}

int test_emergency_spill_stopping_waits_for_in_hand_commit(ninfer::DeviceContext& ctx) {
    TmpDir dir("spill-stop-commit");
    auto plan = plan_paged_cache(8, 4, 2,
                                 {{ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::I8, 64, 2},
                                  {ninfer::DType::FP16, 1, 2},
                                  {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena arena(plan.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);
    ninfer::runtime::kv_tiers::KVRamCache ram(32ULL << 20);
    auto alloc = pool.reserve(4);
    alloc.materialize_pages(2, ctx.stream);
    fill_logical_pages(pool, alloc, 5);
    auto cfg = reader_disk_config(dir.path, ram, pool, 32ULL << 20, 4096);
    ninfer::runtime::kv_tiers::KVDiskCache disk(std::move(cfg));

    struct BarrierGuard {
        ninfer::runtime::kv_tiers::KVDiskCache& disk;

        ~BarrierGuard() { disk.test_release_payload_take_barrier(); }
    } barrier{disk};

    std::vector<ninfer::TokenId> tokens(128, 4);
    const auto ram_id = capture_tokens(ram, pool, alloc, ctx, tokens);
    disk.note_ram_resident(ram_id, 0);
    disk.test_arm_payload_take_barrier();
    std::atomic<bool> returned{false};
    std::atomic<bool> ok{false};
    std::thread spill([&] {
        ok.store(disk.emergency_spill_ram(ram_id));
        returned.store(true);
    });
    if (!wait_pred([&] { return disk.test_payload_take_entered(); }, std::chrono::seconds(2))) {
        disk.test_release_payload_take_barrier();
        if (spill.joinable()) { spill.join(); }
        alloc.release();
        return fail("spill-stop-commit emergency was not taken");
    }
    disk.test_set_stopping();
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    const bool returned_early = returned.load();
    const bool spilled        = ok.load();
    disk.test_release_payload_take_barrier();
    disk.test_stop_io_threads();
    if (spill.joinable()) { spill.join(); }
    const bool durable = disk.ram_is_durable(ram_id);
    alloc.release();
    if (returned_early && !spilled) {
        return fail(
            "spill-stop-commit emergency_spill_ram returned false while commit was in-hand");
    }
    if (!ok.load()) { return fail("spill-stop-commit emergency spill failed after drain"); }
    if (!durable) { return fail("spill-stop-commit drain did not mark RAM durable"); }
    return 0;
}

int test_publication_allocation_preserves_generation(ninfer::DeviceContext& ctx,
                                                     ninfer::PagedKVPool& pool) {
    for (const bool emergency : {false, true}) {
        for (const int action : {0, 1, 2, 3}) { // create, refresh, extend, branch
            TmpDir dir("publication-allocation");
            ninfer::runtime::kv_tiers::KVRamCache ram(64ULL << 20);
            auto source = pool.reserve(2);
            source.materialize_pages(2, ctx.stream);
            fill_logical_pages(pool, source, 37);
            ctx.synchronize_all();
            auto cfg = disk_config(dir.path, ram, pool, nullptr, ninfer::SpeculativeBackend::None,
                                   64ULL << 20, 4096);
            std::vector<ninfer::TokenId> tokens(64, 4);
            {
                ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
                std::uint64_t previous = 0;
                if (action != 0) {
                    const auto seed = capture_tokens(ram, pool, source, ctx, tokens);
                    disk.note_ram_resident(seed, 0);
                    if (!disk.emergency_spill_ram(seed)) { return fail("publication seed failed"); }
                    const auto match = disk.plan_match(q36::detail::prefix_query(
                        text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
                    if (!match) { return fail("publication seed missing"); }
                    previous = match->entry_id;
                }
                if (action == 2) {
                    tokens.push_back(0);
                    tokens.resize(128, 5);
                }
                if (action == 3) { tokens[32] = 9; }
                const auto id = capture_tokens(ram, pool, source, ctx, tokens);
                ram.set_disk_entry_id(id, previous);
                disk.note_ram_resident(id, previous);
                disk.test_fail_publication_allocation();
                if (emergency) {
                    if (disk.emergency_spill_ram(id)) {
                        return fail("publication allocation failure reported durability");
                    }
                } else {
                    disk.request_idle_spill();
                    if (!wait_pred([&] { return !disk.test_publication_allocation_pending(); },
                                   std::chrono::seconds(4))) {
                        disk.cancel_idle_spill();
                        return fail("publication allocation fault was not reached");
                    }
                }
                disk.wait_idle_and_fsync();
                if (disk.test_publication_allocation_pending() || ram.test_io_pins(id) != 0 ||
                    disk.ram_is_durable(id) ||
                    (previous != 0 && disk.test_disk_io_pins(previous) != 0)) {
                    return fail("publication allocation stranded ownership");
                }
                const auto failed = disk.plan_match(q36::detail::prefix_query(
                    text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
                if ((previous == 0 && failed) ||
                    (previous != 0 && disk.test_load_meta(previous).execution_frontier != 64)) {
                    return fail("publication allocation replaced the previous generation");
                }
                denied_disk_caller_allocations.store(0, std::memory_order_relaxed);
                publication_guard_entries.store(0, std::memory_order_relaxed);
                disk.test_publication_install_hook([](bool enabled) noexcept {
                    fail_disk_caller_allocations = enabled;
                    if (enabled) {
                        publication_guard_entries.fetch_add(1, std::memory_order_relaxed);
                    }
                });
                if (!disk.emergency_spill_ram(id) || ram.test_io_pins(id) != 0) {
                    return fail("publication worker did not recover after allocation failure");
                }
                disk.test_publication_install_hook(nullptr);
                if (publication_guard_entries.load(std::memory_order_relaxed) != 1 ||
                    denied_disk_caller_allocations.load(std::memory_order_relaxed) != 0) {
                    return fail("committed entry installation attempted an allocation");
                }
                disk.wait_idle_and_fsync();
            }
            // The old/new generation contract also survives closing and reopening
            // the store; compare actual restored KV against its captured source.
            {
                ninfer::runtime::kv_tiers::KVDiskCache disk(cfg);
                const auto match = disk.plan_match(q36::detail::prefix_query(
                    text_prompt(tokens), q36::detail::prefix_hash_chain(text_prompt(tokens))));
                if (!match || match->execution_frontier != tokens.size() ||
                    !disk.claim(match->entry_id)) {
                    return fail("publication retry missing on reopen");
                }
                const auto pages =
                    ninfer::pages_for_tokens(static_cast<std::uint32_t>(tokens.size()));
                auto dest = pool.reserve(pages);
                dest.materialize_pages(pages, ctx.stream);
                ctx.synchronize_all();
                ninfer::runtime::kv_tiers::DiskRestoreTarget target;
                target.text           = &dest;
                target.text_pool      = &pool;
                target.text_dst_pages = pages;
                target.stream         = ctx.copy_stream;
                const auto ticket     = disk.restore_device(match->entry_id, target);
                const int rc = wait_restore_bounded(disk, ctx, "publication retry restore hung");
                if (rc != 0) { return rc; }
                if (expect_mapped_pages_equal(pool, source, dest, pages, ctx,
                                              "publication retry") != 0) {
                    return 1;
                }
                disk.release_restore_ticket(ticket);
                disk.release(match->entry_id);
            }
            std::cout << "publication allocation action=" << action << " emergency=" << emergency
                      << " passed\n";
        }
    }
    return 0;
}

int test_disk_crc32c_matches_naive_oracle() {
    constexpr char kCheck[] = "123456789";
    if (ninfer::runtime::kv_tiers::KVDiskCache::test_crc32c(std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(kCheck), sizeof(kCheck) - 1)) != 0xe3069283U) {
        return fail("disk CRC32C failed the canonical check vector");
    }
    std::vector<std::uint8_t> data((1U << 20) + 32);
    std::uint64_t state = 0x9e3779b97f4a7c15ULL;
    for (std::uint8_t& byte : data) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        byte = static_cast<std::uint8_t>((state * 0x2545f4914f6cdd1dULL) >> 56);
    }
    constexpr std::size_t kSizes[] = {0,          1,
                                      7,          8,
                                      15,         4095,
                                      4096,       4097,
                                      10'000,     (512U << 10) - 1,
                                      512U << 10, (512U << 10) + 1,
                                      1U << 20};
    for (std::size_t offset = 0; offset < 8; ++offset) {
        for (std::size_t size : kSizes) {
            const auto bytes = std::span<const std::uint8_t>(data.data() + offset, size);
            if (ninfer::runtime::kv_tiers::KVDiskCache::test_crc32c(bytes) !=
                test_crc32c(bytes.data(), bytes.size())) {
                return fail("disk CRC32C diverged from the naive oracle");
            }
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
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
    failures += test_disk_crc32c_matches_naive_oracle();
    ninfer::DeviceContext ctx(0);
    auto paged_plan = plan_paged_cache(12, 12, 2,
                                       {{ninfer::DType::I8, 64, 2},
                                        {ninfer::DType::I8, 64, 2},
                                        {ninfer::DType::FP16, 1, 2},
                                        {ninfer::DType::FP16, 1, 2}});
    ninfer::DeviceArena paged_arena(paged_plan.bytes);
    ninfer::PagedKVPool paged_pool({paged_arena.base(), paged_arena.capacity()}, paged_plan.layout);

    if (argc == 3 && std::string_view(argv[1]) == "--case" &&
        std::string_view(argv[2]) == "idle-defrag") {
        return test_idle_defrag(ctx, paged_pool);
    }
    if (argc == 3 && std::string_view(argv[1]) == "--case" &&
        std::string_view(argv[2]) == "storage-recovery") {
        return test_smaller_capacity_open_persists_eviction(ctx, paged_pool) +
               test_backing_file_recovery(ctx, paged_pool) +
               test_retirement_durability_failure(ctx, paged_pool);
    }
    if (argc == 3 && std::string_view(argv[1]) == "--case" &&
        std::string_view(argv[2]) == "bounded-storage") {
        return test_bounded_storage(ctx, paged_pool);
    }
    if (argc == 3 && std::string_view(argv[1]) == "--case" &&
        std::string_view(argv[2]) == "reclaim-allocation") {
        return test_ram_reclaim_allocation_failure(ctx, paged_pool);
    }
    if (argc == 3 && std::string_view(argv[1]) == "--case" &&
        std::string_view(argv[2]) == "spill-allocation") {
        return test_spill_batch_allocation_and_promotion(ctx);
    }

    if (argc == 3 && std::string_view(argv[1]) == "--case" &&
        std::string_view(argv[2]) == "branch-ref") {
        return test_branch_ref_allocation_preserves_parent(ctx, paged_pool);
    }
    if (argc == 3 && std::string_view(argv[1]) == "--case" &&
        std::string_view(argv[2]) == "stalls") {
        return test_idle_cancel_during_capacity_eviction(ctx, paged_pool) +
               test_spill_pin_waits_only_its_entry(ctx, paged_pool) +
               test_ram_reclaim_never_blocks_on_disk(ctx, paged_pool) +
               test_ram_reclaim_waits_for_inflight_spill(ctx, paged_pool) +
               test_ram_reclaim_skips_attempt_captures(ctx, paged_pool) +
               test_restore_setup_ready_tracks_window_reads(ctx, paged_pool);
    }
    if (argc == 3 && std::string_view(argv[1]) == "--case" &&
        std::string_view(argv[2]) == "abandon") {
        return test_abandoned_spills_publish_nothing(ctx, paged_pool);
    }
    if (argc == 3 && std::string_view(argv[1]) == "--case" &&
        std::string_view(argv[2]) == "spill-queue") {
        return test_spill_queue_failure_preserves_other_ram_pin(ctx, paged_pool);
    }
    if (argc == 3 && std::string_view(argv[1]) == "--case" &&
        std::string_view(argv[2]) == "readiness") {
        return test_disk_match_filters_unready_heads(ctx, paged_pool) +
               test_disk_claim_rejects_refreshed_generation(ctx, paged_pool);
    }
    if (argc == 3 && std::string_view(argv[1]) == "--case" &&
        std::string_view(argv[2]) == "unlink-allocation") {
        return test_unlink_retry_under_allocation_pressure(ctx, paged_pool);
    }
    if (argc == 3 && std::string_view(argv[1]) == "--case" &&
        std::string_view(argv[2]) == "publication-allocation") {
        return test_publication_allocation_preserves_generation(ctx, paged_pool);
    }
    if (argc == 3 && std::string_view(argv[1]) == "--case" &&
        std::string_view(argv[2]) == "startup-allocation") {
        return test_startup_allocation_preserves_ownership(ctx, paged_pool);
    }
    if (argc == 3 && std::string_view(argv[1]) == "--case") {
        const std::string_view selected = argv[2];
        const int stage                 = selected == "startup-publication" ? 0
                                          : selected == "startup-skipped"   ? 1
                                          : selected == "startup-worker"    ? 2
                                          : selected == "startup-rebuild"   ? 4
                                          : selected == "startup-cleanup"   ? 5
                                                                            : -1;
        if (stage >= 0) {
            return test_startup_allocation_preserves_ownership(ctx, paged_pool, stage);
        }
    }
    failures += test_startup_allocation_preserves_ownership(ctx, paged_pool);
    failures += test_publication_allocation_preserves_generation(ctx, paged_pool);
    failures += test_gather_both_orders(ctx);
    failures += test_batch_page_unpack(ctx);
    failures += test_device_scatter_page_unpack(ctx);
    failures += test_lock_and_fingerprint(ctx, paged_pool);
    failures += test_vision_disk_reopen_across_pool_capacity(ctx);
    failures += test_ram_io_pin_and_capture_id(ctx, paged_pool);
    failures += test_flush_reports_progress(ctx, paged_pool);
    failures += test_spill_match_extend_branch(ctx, paged_pool);
    failures += test_spill_sharing_respects_identity(ctx, paged_pool);
    failures += test_mtp_f1_backend_pages(ctx);
    failures += test_ladders_and_rollback(ctx, paged_pool);
    failures += test_dflash_cyclic(ctx, paged_pool);
    failures += test_crash_before_meta(ctx, paged_pool);
    failures += test_skip_too_long_gc(ctx, paged_pool);
    failures += test_zstd_fail_writes_raw(ctx, paged_pool);
    failures += test_zstd_reopen_with_compress_off(ctx, paged_pool);
    failures += test_zstd_capacity_uses_physical_bytes(ctx, paged_pool);
    failures += test_packset_bootstrap_recovery(ctx, paged_pool);
    failures += test_packset_bootstrap_phase_matrix(paged_pool);
    failures += test_pack_map_recovery_boundaries(ctx, paged_pool);
    failures += test_pack_page_batch_variants(ctx, paged_pool);
    failures += test_spill_batch_allocation_and_promotion(ctx);
    failures += test_unlink_retry_under_allocation_pressure(ctx, paged_pool);
    failures += test_disk_match_filters_unready_heads(ctx, paged_pool);
    failures += test_disk_claim_rejects_refreshed_generation(ctx, paged_pool);
    failures += test_pack_rollover_and_partial_pwritev(ctx, paged_pool);
    failures += test_spill_durability_phase_matrix(ctx, paged_pool);
    failures += test_tombstone_durability_phase_matrix(ctx, paged_pool);
    failures += test_physical_preflight_rejects_before_pack_write(ctx, paged_pool);
    failures += test_low_free_recycled_extent_rejects_without_write(ctx, paged_pool);
    failures += test_restore_pread_fail(ctx, paged_pool);
    failures += test_failed_restore_invalidation_preserves_shared_entries(ctx);
    failures += test_prefetch_queue_allocation_failure(ctx);
    failures += test_cancel_drains_dequeued_prefetch_before_invalidation(ctx);
    failures += test_cancelled_restore_job_does_not_poison_next(ctx, paged_pool);
    failures += test_stale_state_load_does_not_publish_wrong_head(ctx, paged_pool);
    failures += test_stale_state_failure_does_not_poison_next(ctx, paged_pool);
    failures += test_copy_event_lease_survives_next_restore(ctx, paged_pool);
    failures += test_wait_copies_does_not_follow_replacement_generation(ctx, paged_pool);
    failures += test_disk_load_timing_survives_session_close(ctx, paged_pool);
    failures += test_restore_load_includes_pread(ctx, paged_pool);
    failures += test_restore_load_is_ssd_to_host_wall(ctx, paged_pool);
    failures += test_h2d_not_billed_until_wait_copies(ctx, paged_pool);
    failures += test_abandoned_prefetch_does_not_bill_load(ctx, paged_pool);
    failures += test_cancelled_state_read_does_not_bill_load(ctx, paged_pool);
    failures += test_wait_copies_injected_failure_is_not_pread(paged_pool);
    failures += test_wait_copies_after_close_leases_ticket(ctx, paged_pool);
    failures += test_released_prefetch_does_not_poison_restore(ctx, paged_pool);
    failures += test_stale_prefetch_does_not_survive_inplace_extend(ctx, paged_pool);
    failures += test_abandoned_prefetch_failure_does_not_poison_other_restore(ctx, paged_pool);
    failures += test_restore_ticket_survives_host_wait_until_stream_wait(ctx, paged_pool);
    failures += test_restore_state_setup_failure_does_not_spin(ctx, paged_pool);
    failures += test_cancel_before_h2d_releases_ticket_event(ctx, paged_pool);
    failures += test_stale_state_io_aborts_between_objects(ctx, paged_pool);
    failures += test_page_read_throw_does_not_stick_inflight(ctx, paged_pool);
    failures += test_capture_returns_id(ctx, paged_pool);
    failures += test_wait_copies_idle_does_not_hang(paged_pool);
    failures += test_restore_three_pages_and_prefetch(ctx, paged_pool);
    failures += test_restore_completion_waits_for_final_scatter(ctx, paged_pool);
    failures += test_extend_preserves_disk_claim(ctx, paged_pool);
    failures += test_claimed_generation_not_extended(ctx, paged_pool);
    failures += test_claimed_parent_branch_clones_partial_page(ctx, paged_pool);
    failures += test_claim_returns_during_in_flight_idle_extend(ctx, paged_pool);
    failures += test_abandoned_spills_publish_nothing(ctx, paged_pool);
    failures += test_cancel_after_meta_rename_keeps_parent(ctx, paged_pool);
    failures += test_claim_missing_after_fifo_evict(ctx, paged_pool);
    failures += test_stale_plan_claim_rejects_extended_generation(ctx, paged_pool);
    failures += test_post_rename_failure_keeps_a_valid_generation(ctx, paged_pool);
    failures += test_rollback_meta_failure_keeps_a_valid_generation(ctx, paged_pool);
    failures += test_stale_manifest_discovers_branch(ctx, paged_pool);
    failures += test_gc_skipped_shared_pages(ctx, paged_pool);
    failures += test_truncated_page_payload_is_skipped(ctx, paged_pool);
    failures += test_truncated_state_payload_is_skipped(ctx, paged_pool);
    failures += test_live_state_gap_crc_is_checked(ctx, paged_pool);
    failures += test_empty_codec_state_is_skipped(ctx, paged_pool);
    failures += test_wrapped_compressed_bytes_is_skipped(ctx, paged_pool);
    failures += test_short_page_id_vector_is_skipped(ctx, paged_pool);
    failures += test_corrupt_unselected_checkpoint_is_omitted(ctx, paged_pool);
    failures += test_corrupt_checkpoint_fails_restore(ctx, paged_pool);
    failures += test_missing_ledger_skips_entry(ctx, paged_pool);
    failures += test_manifest_duplicate_ids_rebuild(ctx, paged_pool);
    failures += test_meta_entry_id_mismatch_is_skipped(ctx, paged_pool);
    failures += test_refresh_clears_absent_rollback(ctx, paged_pool);
    failures += test_plan_match_does_not_wait_on_payload_io(ctx, paged_pool);
    failures += test_populate_does_not_hold_mutex_across_pread(ctx, paged_pool);
    failures += test_ram_restore_does_not_wait_for_spill(ctx, paged_pool);
    failures += test_abandoned_capture_cancels_spill_without_waiting(ctx, paged_pool);
    failures += test_claim_during_encode_aborts_idle_extend(ctx, paged_pool);
    failures += test_spill_crc_runs_without_index_mutex(ctx, paged_pool);
    failures += test_capacity_eviction_tombstone_runs_without_index_mutex(ctx, paged_pool);
    failures += test_capacity_eviction_tombstone_failure(ctx, paged_pool, false);
    failures += test_capacity_eviction_tombstone_failure(ctx, paged_pool, true);
    failures += test_invalidate_during_spill_defers_eviction(ctx, paged_pool);
    failures += test_discard_while_spill_pinned_defers_free(ctx, paged_pool);
    failures += test_checkpoint_images_survive_host_load(ctx, paged_pool);
    failures += test_ram_header_ticket_roundtrip(ctx, paged_pool);
    failures += test_inclusive_disk_after_ram_consume(ctx, paged_pool);
    failures += test_wait_idle_after_prefetch_and_claimed_evict(ctx, paged_pool);
    failures += test_wait_idle_with_live_prefetch(ctx, paged_pool);
    failures += test_cancel_idle_spill_unpins_peek_victim(ctx, paged_pool);
    failures += test_ticket_write_fail_unpins(ctx, paged_pool);
    failures += test_zero_kv_gdn_restore_and_cancel(ctx, paged_pool);
    failures += test_rewrite_restore_skips_frontier_gdn(ctx, paged_pool);
    failures += test_pinned_state_h2d_matches_heap(ctx, paged_pool);
    failures += test_c1_order_disk_b_ram_c(ctx, paged_pool);
    failures += test_recapture_keeps_ladders(ctx, paged_pool);
    failures += test_mixed_zstd_and_raw_hidden(ctx, paged_pool);
    failures += test_dflash_open_skips_missing_cyclic(ctx, paged_pool);
    failures += test_mtp_refresh_grows_valid_tail(ctx);
    failures += test_mtp_backend_cow_and_dflash2(ctx);
    failures += test_branch_share_point_l(ctx, paged_pool);
    failures += test_fingerprint_and_location_file(ctx, paged_pool);
    failures += test_restore_second_entry_without_cancel(ctx, paged_pool);
    failures += test_cancel_restore_then_restore_other(ctx, paged_pool);
    failures += test_impossible_spill_preserves_residents(ctx, paged_pool);
    failures += test_refresh_does_not_exceed_capacity(ctx, paged_pool);
    failures += test_claim_rejects_checkpoint_only_refresh(ctx, paged_pool);
    failures += test_claim_rejects_replaced_head_at_same_frontier(ctx, paged_pool);
    failures += test_invalid_checkpoint_kind_is_skipped(ctx, paged_pool);
    failures += test_refresh_shares_pages_with_replacement_headroom(ctx, paged_pool);
    failures += test_raw_state_unequal_codec_bytes_is_skipped(ctx, paged_pool);
    failures += test_gdn_checkpoint_without_hidden_is_not_selected(ctx, paged_pool);
    failures += test_load_host_misses_evicted_entry(ctx, paged_pool);
    failures += test_wrong_gdn_decoded_size_is_skipped(ctx, paged_pool);
    failures += test_plan_match_does_not_wait_on_manifest(ctx, paged_pool);
    failures += test_idle_cancel_during_capacity_eviction(ctx, paged_pool);
    failures += test_spill_pin_waits_only_its_entry(ctx, paged_pool);
    failures += test_ram_reclaim_never_blocks_on_disk(ctx, paged_pool);
    failures += test_ram_reclaim_waits_for_inflight_spill(ctx, paged_pool);
    failures += test_ram_reclaim_allocation_failure(ctx, paged_pool);
    failures += test_ram_reclaim_skips_attempt_captures(ctx, paged_pool);
    failures += test_restore_setup_ready_tracks_window_reads(ctx, paged_pool);
    failures += test_disk_fifo_evict_clears_ram_durable(ctx, paged_pool);
    failures += test_lock_does_not_wipe_tmp_before_flock(ctx, paged_pool);
    failures += test_missing_current_hidden_is_not_advertised(ctx, paged_pool);
    failures += test_claim_does_not_hang_when_idle_spill_has_no_inflight(ctx, paged_pool);
    failures += test_fifo_evict_rewrites_manifest(ctx, paged_pool);
    failures += test_smaller_capacity_open_persists_eviction(ctx, paged_pool);
    failures += test_misplaced_checkpoint_kind_is_skipped(ctx, paged_pool);
    failures += test_cancel_create_after_rename_does_not_leak(ctx, paged_pool);
    failures += test_cancel_branch_after_rename_drops_shared_refs(ctx, paged_pool);
    failures += test_incomplete_rollback_does_not_poison_ladder_restore(ctx, paged_pool);
    failures += test_shutdown_retries_failed_ram_spill(ctx, paged_pool);
    failures += test_failed_entry_unlink_does_not_resurrect(ctx, paged_pool);
    failures += test_oversized_state_object_does_not_abort_restore(ctx, paged_pool);
    failures += test_cancel_create_fsync_does_not_hold_mutex(ctx, paged_pool);
    failures += test_refresh_does_not_evict_self_before_commit(ctx, paged_pool);
    failures += test_oversized_host_files_are_skipped_on_open(ctx, paged_pool);
    failures += test_tombstone_survives_failed_entries_unlink(ctx, paged_pool);
    failures += test_text_kv_valid_cannot_hide_short_pages(ctx, paged_pool);
    failures += test_tombstone_does_not_poison_reused_ids(ctx, paged_pool);
    failures += test_listed_tombstone_is_not_loaded(ctx, paged_pool);
    failures += test_tombstone_write_failure_does_not_unlink(ctx, paged_pool);
    failures += test_rollback_after_rename_keeps_previous(ctx, paged_pool);
    failures += test_wrong_hidden_size_is_skipped(ctx, paged_pool);
    failures += test_huge_identity_token_count_is_skipped(ctx, paged_pool);
    failures += test_huge_compressed_size_is_skipped(ctx, paged_pool);
    failures += test_index_scan_is_capped(ctx, paged_pool);
    failures += test_tombstone_survives_until_manifest_persist(ctx, paged_pool);
    failures += test_capped_extra_object_ids_are_not_reused(ctx, paged_pool);
    failures += test_failed_object_write_does_not_leak(ctx, paged_pool);
    failures += test_kind_conflict_is_skipped(ctx, paged_pool);
    failures += test_short_text_kv_valid_is_skipped(ctx, paged_pool);
    failures += test_skipped_corrupt_ids_do_not_poison_valid_entry(ctx, paged_pool);
    failures += test_bounded_storage(ctx, paged_pool);
    failures += test_idle_defrag(ctx, paged_pool);
    failures += test_eviction_reclaims_pack_extent(ctx, paged_pool);
    failures += test_ledger_frontier_must_be_execution_plus_one(ctx, paged_pool);
    failures += test_mtp_frontier_beyond_valid_backend_is_not_reused(ctx);
    failures += test_fingerprint_state_over_64mib_is_accepted(ctx, paged_pool);
    failures += test_torn_tombstone_does_not_drop_entry(ctx, paged_pool);
    failures += test_too_long_corrupt_identity_is_not_skipped(ctx, paged_pool);
    failures += test_stale_manifest_extras_keep_entry_id_order(ctx, paged_pool);
    failures += test_prepare_spill_exception_releases_pins(ctx, paged_pool);
    failures += test_spill_queue_failure_preserves_other_ram_pin(ctx, paged_pool);
    failures += test_branch_ref_allocation_preserves_parent(ctx, paged_pool);
    failures += test_failed_spill_jobs_do_not_commit_retry(ctx, paged_pool);
    failures += test_uncertainty_holds_reclaim_on_evict_and_reopen(ctx, paged_pool);
    failures += test_emergency_promote_survives_restore(ctx, paged_pool);
    failures += test_corrupt_meta_does_not_delete_objects(ctx, paged_pool);
    failures += test_capped_extras_keep_smallest_and_objects(ctx, paged_pool);
    failures += test_zero_hidden_bytes_preserves_heads(ctx, paged_pool);
    failures += test_prefetch_interleaving_matrix(ctx);
    failures += test_disk_retirement_with_blocked_dma(ctx);
    failures += test_queued_prefetch_promotion_progresses_past_idle(ctx);
    failures += test_restore_io_threads_roundtrip(ctx);
    failures += test_restore_io_threads_idle_extra_readers(ctx);
    failures += test_restore_io_threads_pread_fail(ctx);
    failures += test_restore_io_threads_cancel_does_not_poison_next(ctx);
    failures += test_restore_io_threads_single_state_owner(ctx);
    failures += test_restore_io_threads_idle_waits_for_restore(ctx);
    failures += test_claim_does_not_wait_other_ram_idle(ctx);
    failures += test_prefetch_before_retained_capture_pressure(ctx);
    failures += test_restore_io_threads_emergency_waits_for_prefetch(ctx);
    failures += test_restore_io_threads_prefetch_at_most_two_pages(ctx);
    failures += test_restore_io_threads_restore_does_not_double_fill_prefetch(ctx);
    failures += test_restore_io_threads_cancel_drains_state(ctx);
    failures += test_restore_io_threads_emergency_waits_for_in_hand_reader(ctx);
    failures += test_restore_io_threads_readers_sleep_while_emergency(ctx);
    failures += test_restore_io_threads_restore_waits_for_in_hand_emergency(ctx);
    failures += test_restore_io_threads_prefetch_waits_for_in_hand_idle(ctx);
    failures += test_restore_io_threads_wait_idle_waits_for_in_hand_reader(ctx);
    failures += test_restore_io_threads_restore_waits_for_taken_emergency(ctx);
    failures += test_restore_io_threads_prefetch_does_not_cancel_in_hand_idle(ctx);
    failures += test_restore_io_threads_already_does_not_treat_unfilled_as_page0(ctx);
    failures += test_restore_io_threads_payload_throw_does_not_leak_inflight(ctx);
    failures += test_restore_io_threads_idle_beats_queued_prefetch(ctx);
    failures += test_restore_io_threads_emergency_waits_for_filled_window(ctx);
    failures += test_restore_io_threads_destructor_joins_queued_emergency(ctx);
    failures += test_emergency_spill_stopping_waits_for_in_hand_commit(ctx);

    return failures == 0 ? 0 : fail("kv disk cache unit test failed");
}
