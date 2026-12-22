// Exact complete-state transport at real Flash-Next GDN/PLE/QSA geometry, without trained weights,
// including continuations too large for the RAM tier, which the disk tier persists directly.
#include "runtime/state.h"
#include "runtime/flex_value.h"
#include "runtime/kv_extents.h"
#include "core/cuda_event.h"
#include "cuda_stream_gate.h"
#include "core/device.h"
#include "runtime/kv_tiers/kv_disk_cache.h"
#include "targets/qwen3_6/impl/runtime/prefix_identity.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
namespace fn     = ninfer::targets::qwen3_8_flash_next;
namespace tier   = ninfer::runtime::kv_tiers;
namespace family = ninfer::targets::qwen3_6::detail;

void require(bool value, const char* message) {
    if (!value) { throw std::runtime_error(message); }
}

std::span<std::byte> bytes(ninfer::PinnedHostBuffer& image) {
    return {static_cast<std::byte*>(image.data()), image.size()};
}

void fill(fn::State& state, std::int32_t lane, ninfer::PinnedHostBuffer& image, unsigned seed,
          cudaStream_t stream) {
    const auto pattern = [&](const ninfer::Tensor& tensor) {
        CUDA_CHECK(cudaMemsetAsync(tensor.data, static_cast<int>(seed), tensor.bytes(), stream));
    };
    for (std::int32_t layer = 0; layer < fn::kGdnLayers; ++layer) {
        pattern(state.gdn_convolution_pool(layer));
        pattern(state.gdn_recurrent_pool(layer));
    }
    pattern(state.ple_history());
    pattern(state.tail_logits_pool());
    if (state.has_dflash()) {
        for (std::int32_t layer = 0; layer < fn::kDflashLayers; ++layer) {
            const auto context = state.dflash_cache().layer_view(static_cast<std::uint32_t>(layer));
            pattern(context.k);
            pattern(context.v);
        }
        pattern(state.dflash_pending_features());
        auto& metadata = state.dflash_lane(lane);
        // Each of the seven policy hops carries its own counters and the pending count spans the
        // full eight-column range, so a truncated or shifted metadata field cannot round-trip.
        metadata.pending = static_cast<std::int32_t>(seed % (fn::kDflashWidth + 1));
        metadata.calibration.draft_temperature = 0.6F;
        metadata.calibration.sums.fill(static_cast<double>(seed) / 16.0);
        metadata.calibration.counts.fill(16);
        for (std::size_t hop = 0; hop < metadata.policy.reached.size(); ++hop) {
            const auto value                 = static_cast<std::uint32_t>(seed + hop);
            metadata.policy.reached[hop]     = value % 32;
            metadata.policy.accepted[hop]    = value % 8;
            metadata.policy.low_windows[hop] = value % 2;
        }
        metadata.policy.width   = fn::kDflashMaxK;
        metadata.policy.ceiling = static_cast<std::int32_t>(seed % fn::kDflashMaxK);
        // The probe schedule travels with the windows: a restored request resumes its hold.
        metadata.policy.restore      = fn::kDflashMaxK;
        metadata.policy.held         = static_cast<std::uint32_t>(seed % 200);
        metadata.policy.probe_rounds = 2 * ninfer::runtime::speculation::kSpeculativeProbeRounds;
        metadata.policy.probing      = static_cast<std::uint32_t>(seed % 2);
    }
    state.pack_continuation(lane, image.data(), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

struct Directory {
    Directory() {
        std::array<char, 64> name{};
        const std::string pattern =
            (std::filesystem::temp_directory_path() / "ninfer-fn-tier.XXXXXX").string();
        require(pattern.size() < name.size(), "tier scratch path is too long");
        std::memcpy(name.data(), pattern.c_str(), pattern.size() + 1);
        const auto* result = ::mkdtemp(name.data());
        if (result == nullptr) { throw std::runtime_error("cannot create tier scratch directory"); }
        path = result;
    }

    ~Directory() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }

    std::filesystem::path path;
};

void run(ninfer::DeviceContext& device, ninfer::KvDiskCompress codec,
         fn::DflashExecution execution) {
    fn::State state(2, 256, 256, ninfer::ops::QsaKvFormat::NVFP4G16, execution);
    const auto source_lane = state.open(128, device.stream).value();
    state.advance(source_lane, 65);
    const auto image_bytes = state.continuation_bytes();
    ninfer::PinnedHostBuffer current(image_bytes), rewrite(image_bytes), rollback(image_bytes);
    ninfer::PinnedHostBuffer restored(image_bytes), restored_rewrite(image_bytes),
        restored_rollback(image_bytes);
    fill(state, source_lane, current, 11, device.stream);
    fill(state, source_lane, rewrite, 89, device.stream);
    fill(state, source_lane, rollback, 173, device.stream);
    state.unpack_continuation(source_lane, current.data(), device.stream);
    for (std::size_t p = 0; p < state.pool().plane_count(); ++p) {
        const auto& plane = state.pool().plane(p);
        CUDA_CHECK(
            cudaMemsetAsync(plane.data, static_cast<int>(17U + p), plane.bytes(), device.stream));
    }
    const auto page_bytes = ninfer::paged_kv_host_image_bytes(state.pool(), 2);
    ninfer::PinnedHostBuffer original_pages(page_bytes), restored_pages(page_bytes);
    ninfer::pack_paged_kv_allocation_to_host(state.pages(source_lane), state.pool(),
                                             original_pages.data(), 2, device.stream);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));

    ninfer::targets::qwen3_6::PreparedPromptData prompt;
    prompt.token_ids.resize(70);
    prompt.token_types.resize(70, 0);
    prompt.positions.resize(210);
    prompt.identity.reusable = true;
    for (std::int32_t p = 0; p < 70; ++p) {
        prompt.token_ids[static_cast<std::size_t>(p)] = 1000 + p;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            prompt.positions[axis * 70 + static_cast<std::size_t>(p)] = p;
        }
    }
    family::ResidentPrefixIdentity identity;
    identity.assign(prompt);
    identity.truncate(66);
    tier::RamCaptureSource source;
    source.execution_frontier   = 65;
    source.ledger_frontier      = 66;
    source.text_kv_valid        = 65;
    source.tail_hidden_valid    = true;
    source.ledger               = std::span(prompt.token_ids).first(66);
    source.identity             = &identity;
    source.hash_f               = family::prefix_hash_at(source.ledger, identity, 65);
    source.rewrite_valid        = true;
    source.rewrite_frontier     = 63;
    source.hash_c_valid         = true;
    source.hash_c               = family::prefix_hash_at(source.ledger, identity, 63);
    source.text                 = &state.pages(source_lane);
    source.text_pool            = &state.pool();
    source.continuation         = bytes(current);
    source.rewrite_continuation = bytes(rewrite);
    source.stream               = device.copy_stream;
    tier::RamLadderHead head;
    head.frontier     = 64;
    head.hash         = family::prefix_hash_at(source.ledger, identity, 64);
    head.kind         = tier::ContextCheckpointKind::TurnRollback;
    head.continuation = bytes(rollback);
    source.ladder_heads.push_back(head);
    tier::KVRamCache ram(std::size_t{768} << 20);
    device.order_copy_after_compute();
    const auto captured = ram.capture(source);
    require(captured.status == tier::RamCaptureStatus::Captured,
            "complete-state RAM capture failed");
    ram.wait_entry_copies(captured.entry_id);
    const auto destination = state.open(128, device.stream).value();
    require(state.pages(destination).page_ids()[0] != state.pages(source_lane).page_ids()[0],
            "restore fixture aliases source pages");
    auto check = [&](const ninfer::PinnedHostBuffer& expected, std::uint32_t pages) {
        require(std::memcmp(restored.data(), expected.data(), image_bytes) == 0,
                "transport changed GDN/PLE/logit image bytes");
        state.unpack_continuation(destination, restored.data(), device.stream);
        state.pack_continuation(destination, restored_rewrite.data(), device.stream);
        ninfer::pack_paged_kv_allocation_to_host(state.pages(destination), state.pool(),
                                                 restored_pages.data(), pages, device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        require(std::memcmp(restored_rewrite.data(), expected.data(), image_bytes) == 0,
                "restored device GDN/PLE/logit state differs");
        // Packed images are plane-major, so truncating two pages to one changes every plane's
        // offset rather than selecting one contiguous prefix of the two-page image.
        std::size_t source_offset      = 0;
        std::size_t destination_offset = 0;
        for (std::size_t p = 0; p < state.pool().plane_count(); ++p) {
            const auto per_page = static_cast<std::size_t>(state.pool().plane(p).nb[3]);
            const auto count    = per_page * pages;
            require(std::memcmp(
                        static_cast<const std::byte*>(restored_pages.data()) + destination_offset,
                        static_cast<const std::byte*>(original_pages.data()) + source_offset,
                        count) == 0,
                    "restored QSA pages differ");
            source_offset += per_page * 2U;
            destination_offset += count;
        }
    };
    ram.claim(captured.entry_id);
    for (const auto path :
         {ninfer::PrefixReusePath::AppendAtFrontier, ninfer::PrefixReusePath::RestoreTurnCheckpoint,
          ninfer::PrefixReusePath::RestoreTurnRollback}) {
        tier::RamRestoreTarget target;
        target.text                 = &state.pages(destination);
        target.text_pool            = &state.pool();
        target.text_dst_pages       = path == ninfer::PrefixReusePath::AppendAtFrontier ? 2U : 1U;
        target.continuation         = bytes(restored);
        target.rewrite_continuation = bytes(restored_rewrite);
        target.reuse                = path;
        target.reuse_base = path == ninfer::PrefixReusePath::AppendAtFrontier        ? 65U
                            : path == ninfer::PrefixReusePath::RestoreTurnCheckpoint ? 63U
                                                                                     : 64U;
        target.stream     = device.copy_stream;
        (void)ram.unpack_device(captured.entry_id, target);
        ram.wait_entry_copies(captured.entry_id);
        require(std::memcmp(restored_rewrite.data(), rewrite.data(), image_bytes) == 0,
                "RAM rewrite image differs");
        check(path == ninfer::PrefixReusePath::AppendAtFrontier        ? current
              : path == ninfer::PrefixReusePath::RestoreTurnCheckpoint ? rewrite
                                                                       : rollback,
              target.text_dst_pages);
    }
    ram.release(captured.entry_id);
    Directory directory;
    tier::DiskOpenConfig config;
    config.location           = directory.path;
    config.capacity_bytes     = std::size_t{512} << 20;
    config.compress           = codec;
    config.max_context        = 256;
    config.ram                = &ram;
    config.identity_codec     = &family::prefix_identity_codec();
    config.text_pool          = &state.pool();
    config.logical_page_bytes = ninfer::paged_kv_logical_page_bytes(state.pool());
    config.fingerprint        = tier::make_disk_fingerprint(
        "qwen3.8-flash-next", "fixture", "exact-fixture", ninfer::KvCacheStorage::Nvfp4,
        execution == fn::DflashExecution::Enabled ? ninfer::SpeculativeBackend::DFlash
                                                  : ninfer::SpeculativeBackend::None,
        state.pool(), nullptr, nullptr, nullptr);
    config.fingerprint.continuation_bytes = image_bytes;
    config.fingerprint.target_state =
        tier::TargetStateDescriptor{}.str("fixture-table").u32(512).take();
    {
        tier::KVDiskCache disk(config);
        disk.note_ram_resident(captured.entry_id, 0);
        require(disk.emergency_spill_ram(captured.entry_id), "complete-state disk spill failed");
        disk.wait_idle_and_fsync();
    }
    tier::KVDiskCache reopened(config);
    const auto match =
        reopened.plan_match(family::prefix_query(prompt, family::prefix_hash_chain(prompt)));
    require(match.has_value() && match->reuse_base == 65, "reopened disk lost complete state");
    const auto entry_id = match.value().entry_id;
    require(reopened.claim(entry_id), "disk claim failed");
    for (const auto path :
         {ninfer::PrefixReusePath::AppendAtFrontier, ninfer::PrefixReusePath::RestoreTurnCheckpoint,
          ninfer::PrefixReusePath::RestoreTurnRollback}) {
        tier::DiskRestoreTarget target;
        target.text                 = &state.pages(destination);
        target.text_pool            = &state.pool();
        target.text_dst_pages       = path == ninfer::PrefixReusePath::AppendAtFrontier ? 2U : 1U;
        target.continuation         = bytes(restored);
        target.rewrite_continuation = bytes(restored_rewrite);
        target.reuse                = path;
        target.reuse_base = path == ninfer::PrefixReusePath::AppendAtFrontier        ? 65U
                            : path == ninfer::PrefixReusePath::RestoreTurnCheckpoint ? 63U
                                                                                     : 64U;
        target.stream     = device.copy_stream;
        const auto ticket = reopened.restore_device(entry_id, target);
        reopened.wait_copies(ticket);
        require(!reopened.restore_failed(), "disk restore failed");
        require(std::memcmp(restored_rewrite.data(), rewrite.data(), image_bytes) == 0,
                "disk rewrite image differs");
        check(path == ninfer::PrefixReusePath::AppendAtFrontier        ? current
              : path == ninfer::PrefixReusePath::RestoreTurnCheckpoint ? rewrite
                                                                       : rollback,
              target.text_dst_pages);
        reopened.release_restore_ticket(ticket);
        reopened.cancel_restore();
    }
    reopened.release(entry_id);
    state.pack_continuation(source_lane, restored.data(), device.stream);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    require(std::memcmp(restored.data(), current.data(), image_bytes) == 0,
            "restore overwrote its source lane");
    state.close(destination, device.stream);
    state.close(source_lane, device.stream);
    std::cout << "Flash-Next RAM and reopened "
              << (codec == ninfer::KvDiskCompress::Off ? "raw" : "Zstd")
              << " disk: current/rewrite/rollback, " << image_bytes
              << " continuation bytes and exact QSA pages pass\n";
}

// Fills every mapped page of `lane` with a byte that differs per logical page and plane, so a
// transport that reorders, drops or truncates pages fails the comparison.
void fill_pages(fn::State& state, std::int32_t lane, unsigned seed, cudaStream_t stream) {
    const auto& pool = state.pool();
    const auto pages = state.pages(lane).page_ids();
    for (std::size_t logical = 0; logical < pages.size(); ++logical) {
        for (std::size_t plane = 0; plane < pool.plane_count(); ++plane) {
            const auto& tensor = pool.plane(plane);
            const auto stride  = static_cast<std::size_t>(tensor.nb[3]);
            auto* address      = static_cast<std::byte*>(tensor.data) +
                                 static_cast<std::size_t>(pages[logical]) * stride;
            CUDA_CHECK(cudaMemsetAsync(
                address, static_cast<int>((seed + 7U * logical + 31U * plane) & 0xffU), stride,
                stream));
        }
    }
}

// A complete continuation whose RAM entry exceeds the whole RAM tier (the RTX 5090 serving
// case of 150K-260K-token chats in a 3 GiB arena): the RAM tier reports it Oversize without
// counting a drop, the disk tier persists it straight from the device, the source lane is then
// released and scribbled, and every restore path reproduces the exact pages and images from a
// reopened store. A cancelled direct spill publishes nothing, and a longer retention of the
// same chat extends the committed entry, sharing its unchanged pages.
void oversize_direct_disk(ninfer::DeviceContext& device, ninfer::KvDiskCompress codec,
                          fn::DflashExecution execution) {
    constexpr std::int32_t kContext           = 2048;
    constexpr std::uint32_t frontier          = 1290; // 21 pages, the last one partial
    constexpr std::uint32_t rewrite_frontier  = 1200;
    constexpr std::uint32_t rollback_frontier = 1250;
    constexpr std::uint32_t extended_frontier = 1700;
    fn::State state(3, kContext, std::int64_t{3} * kContext, ninfer::ops::QsaKvFormat::NVFP4G16,
                    execution);
    auto& pool             = state.pool();
    const auto image_bytes = state.continuation_bytes();
    const auto source_lane = state.open(kContext, device.stream).value();
    state.advance(source_lane, static_cast<std::int32_t>(frontier));
    ninfer::PinnedHostBuffer current(image_bytes), rewrite(image_bytes), rollback(image_bytes);
    ninfer::PinnedHostBuffer restored(image_bytes), restored_rewrite(image_bytes);
    fill(state, source_lane, rewrite, 41, device.stream);
    fill(state, source_lane, rollback, 113, device.stream);
    fill(state, source_lane, current, 199, device.stream);
    fill_pages(state, source_lane, 3, device.stream);
    const std::uint32_t pages = ninfer::pages_for_tokens(frontier);
    const auto page_bytes     = ninfer::paged_kv_host_image_bytes(pool, pages);
    ninfer::PinnedHostBuffer original_pages(page_bytes), restored_pages(page_bytes);
    ninfer::pack_paged_kv_allocation_to_host(state.pages(source_lane), pool, original_pages.data(),
                                             pages, device.stream);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));

    ninfer::targets::qwen3_6::PreparedPromptData prompt;
    const std::size_t prompt_tokens = extended_frontier + 8;
    prompt.token_ids.resize(prompt_tokens);
    prompt.token_types.resize(prompt_tokens, 0);
    prompt.positions.resize(3 * prompt_tokens);
    prompt.identity.reusable = true;
    for (std::size_t p = 0; p < prompt_tokens; ++p) {
        prompt.token_ids[p] = static_cast<std::int32_t>(2000 + p % 50000);
        for (std::size_t axis = 0; axis < 3; ++axis) {
            prompt.positions[axis * prompt_tokens + p] = static_cast<std::int32_t>(p);
        }
    }
    const auto source_at = [&](std::uint32_t at, family::ResidentPrefixIdentity& identity,
                               std::int32_t lane, std::uint64_t disk_entry_id) {
        identity.assign(prompt);
        identity.truncate(at + 1U);
        tier::RamCaptureSource source;
        source.execution_frontier = at;
        source.ledger_frontier    = at + 1;
        source.text_kv_valid      = at;
        source.tail_hidden_valid  = true;
        source.ledger             = std::span(prompt.token_ids).first(at + 1U);
        source.identity           = &identity;
        source.hash_f             = family::prefix_hash_at(source.ledger, identity, at);
        source.rewrite_valid      = true;
        source.rewrite_frontier   = rewrite_frontier;
        source.hash_c_valid       = true;
        source.hash_c       = family::prefix_hash_at(source.ledger, identity, rewrite_frontier);
        source.text         = &state.pages(lane);
        source.text_pool    = &pool;
        source.text_pages   = ninfer::pages_for_tokens(at);
        source.continuation = bytes(current);
        source.rewrite_continuation = bytes(rewrite);
        source.disk_entry_id        = disk_entry_id;
        source.stream               = device.copy_stream;
        tier::RamLadderHead head;
        head.frontier     = rollback_frontier;
        head.hash         = family::prefix_hash_at(source.ledger, identity, rollback_frontier);
        head.kind         = tier::ContextCheckpointKind::TurnRollback;
        head.continuation = bytes(rollback);
        source.ladder_heads.push_back(head);
        return source;
    };
    family::ResidentPrefixIdentity identity;
    const auto source = source_at(frontier, identity, source_lane, 0);

    // The entry carries three ~116 MB images; a 256 MiB arena cannot hold it at all.
    tier::KVRamCache ram(std::size_t{256} << 20);
    device.order_copy_after_compute();
    require(ram.capture(source).status == tier::RamCaptureStatus::Oversize,
            "an entry larger than the RAM tier was not reported Oversize");
    require(ram.snapshot().drops == 0 && ram.snapshot().entry_count == 0,
            "an Oversize report stored or counted a RAM entry");

    Directory directory;
    tier::DiskOpenConfig config;
    config.location           = directory.path;
    config.capacity_bytes     = std::size_t{3} << 30;
    config.compress           = codec;
    config.max_context        = kContext;
    config.ram                = &ram;
    config.identity_codec     = &family::prefix_identity_codec();
    config.text_pool          = &pool;
    config.logical_page_bytes = ninfer::paged_kv_logical_page_bytes(pool);
    config.fingerprint        = tier::make_disk_fingerprint(
        "qwen3.8-flash-next", "fixture", "exact-fixture", ninfer::KvCacheStorage::Nvfp4,
        execution == fn::DflashExecution::Enabled ? ninfer::SpeculativeBackend::DFlash
                                                  : ninfer::SpeculativeBackend::None,
        pool, nullptr, nullptr, nullptr);
    config.fingerprint.continuation_bytes = image_bytes;
    config.fingerprint.target_state =
        tier::TargetStateDescriptor{}.str("fixture-table").u32(512).take();
    // abandon_spills ends a direct spill while the worker encodes it or after its commit renamed
    // the metadata; the reopened tier below then has to be empty.
    for (const bool renamed : {false, true}) {
        constexpr auto kRenamed = tier::DiskUnlockedIo::CommitMetaRenamed;
        tier::KVDiskCache disk(config);
        family::ResidentPrefixIdentity abandoned_identity;
        const auto abandoned =
            source_at(rollback_frontier + 8U, abandoned_identity, source_lane, 0);
        if (renamed) {
            disk.test_hold_unlocked_io(kRenamed, true);
        } else {
            disk.test_hold_spill_encode(true);
        }
        const auto ticket   = disk.begin_device_spill(abandoned);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        bool entered        = false;
        while (!entered && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            entered = renamed ? disk.test_unlocked_io_entered(kRenamed)
                              : disk.test_spill_encode_entered();
        }
        {
            const std::jthread abandon([&] { disk.abandon_spills(); });
            // Give the call time to cancel the spill before its commit goes on.
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            disk.test_hold_unlocked_io(kRenamed, false);
        }
        disk.test_hold_spill_encode(false);
        const auto result = disk.wait_device_spill(ticket);
        disk.end_device_spill(ticket);
        disk.wait_idle_and_fsync();
        require(ticket != 0 && entered, "the direct spill to abandon never reached its window");
        require(result.state != tier::DeviceSpillState::Durable && result.disk_entry_id == 0 &&
                    disk.snapshot().entry_count == 0,
                "an abandoned direct spill was published");
    }
    std::uint64_t entry_id = 0;
    {
        tier::KVDiskCache disk(config);
        require(disk.snapshot().entry_count == 0, "a reopened tier holds an abandoned spill");
        // A direct spill cancelled while the worker encodes its images stops reading its
        // source and publishes nothing.
        family::ResidentPrefixIdentity cancelled_identity;
        const auto cancelled =
            source_at(rollback_frontier + 8U, cancelled_identity, source_lane, 0);
        disk.test_hold_spill_encode(true);
        const auto cancelled_ticket = disk.begin_device_spill(cancelled);
        require(cancelled_ticket != 0, "an idle disk tier refused a direct spill");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (!disk.test_spill_encode_entered()) {
            require(std::chrono::steady_clock::now() < deadline,
                    "the disk worker never prepared the direct spill");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        disk.end_device_spill(cancelled_ticket);
        disk.test_hold_spill_encode(false);
        require(disk.snapshot().entry_count == 0 && disk.snapshot().captures == 0,
                "a cancelled direct spill published an entry");
        const auto ticket = disk.begin_device_spill(source);
        require(ticket != 0, "a direct spill slot stayed busy after its cancellation");
        const auto result = disk.wait_device_spill(ticket);
        require(result.state == tier::DeviceSpillState::Durable && result.disk_entry_id != 0,
                "an Oversize continuation was not persisted directly to disk");
        disk.end_device_spill(ticket);
        entry_id = result.disk_entry_id;
        require(disk.test_entry_in_index(entry_id) &&
                    disk.test_load_meta(entry_id).execution_frontier == frontier,
                "the direct spill published the cancelled frontier");
        disk.wait_idle_and_fsync();
    }
    // Release and scribble the source: only the disk copy remains.
    ninfer::PinnedHostBuffer expected_current(image_bytes), expected_rewrite(image_bytes),
        expected_rollback(image_bytes);
    std::memcpy(expected_current.data(), current.data(), image_bytes);
    std::memcpy(expected_rewrite.data(), rewrite.data(), image_bytes);
    std::memcpy(expected_rollback.data(), rollback.data(), image_bytes);
    std::memset(current.data(), 0, image_bytes);
    std::memset(rewrite.data(), 0, image_bytes);
    std::memset(rollback.data(), 0, image_bytes);
    fill_pages(state, source_lane, 101, device.stream);
    state.close(source_lane, device.stream);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    require(ram.snapshot().entry_count == 0, "the direct spill went through the RAM tier");

    tier::KVDiskCache reopened(config);
    const auto match =
        reopened.plan_match(family::prefix_query(prompt, family::prefix_hash_chain(prompt)));
    require(match && match->entry_id == entry_id && match->reuse_base == frontier,
            "the reopened disk tier lost the directly spilled continuation");
    const auto destination = state.open(kContext, device.stream).value();
    state.advance(destination, static_cast<std::int32_t>(frontier));
    require(reopened.claim(entry_id), "direct spill disk claim failed");
    for (const auto path :
         {ninfer::PrefixReusePath::AppendAtFrontier, ninfer::PrefixReusePath::RestoreTurnCheckpoint,
          ninfer::PrefixReusePath::RestoreTurnRollback}) {
        const std::uint32_t base = path == ninfer::PrefixReusePath::AppendAtFrontier ? frontier
                                   : path == ninfer::PrefixReusePath::RestoreTurnCheckpoint
                                       ? rewrite_frontier
                                       : rollback_frontier;
        tier::DiskRestoreTarget target;
        target.text                 = &state.pages(destination);
        target.text_pool            = &pool;
        target.text_dst_pages       = ninfer::pages_for_tokens(base);
        target.continuation         = bytes(restored);
        target.rewrite_continuation = bytes(restored_rewrite);
        target.reuse                = path;
        target.reuse_base           = base;
        target.stream               = device.copy_stream;
        const auto restore          = reopened.restore_device(entry_id, target);
        reopened.wait_copies(restore);
        require(!reopened.restore_failed(), "direct spill disk restore failed");
        const auto& expected = path == ninfer::PrefixReusePath::AppendAtFrontier ? expected_current
                               : path == ninfer::PrefixReusePath::RestoreTurnCheckpoint
                                   ? expected_rewrite
                                   : expected_rollback;
        require(std::memcmp(restored.data(), expected.data(), image_bytes) == 0 &&
                    std::memcmp(restored_rewrite.data(), expected_rewrite.data(), image_bytes) == 0,
                "direct spill restored different continuation images");
        ninfer::pack_paged_kv_allocation_to_host(state.pages(destination), pool,
                                                 restored_pages.data(), target.text_dst_pages,
                                                 device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        // Packed images are plane-major: compare each plane's leading pages.
        std::size_t source_offset      = 0;
        std::size_t destination_offset = 0;
        for (std::size_t p = 0; p < pool.plane_count(); ++p) {
            const auto per_page = static_cast<std::size_t>(pool.plane(p).nb[3]);
            const auto count    = per_page * target.text_dst_pages;
            require(std::memcmp(
                        static_cast<const std::byte*>(restored_pages.data()) + destination_offset,
                        static_cast<const std::byte*>(original_pages.data()) + source_offset,
                        count) == 0,
                    "direct spill restored different QSA pages");
            source_offset += per_page * pages;
            destination_offset += count;
        }
        reopened.release_restore_ticket(restore);
        reopened.cancel_restore();
    }
    reopened.release(entry_id);

    // The chat grows on its restored lane; the next direct spill extends the same entry.
    state.advance(destination, static_cast<std::int32_t>(extended_frontier - frontier));
    std::memcpy(current.data(), expected_current.data(), image_bytes);
    std::memcpy(rewrite.data(), expected_rewrite.data(), image_bytes);
    std::memcpy(rollback.data(), expected_rollback.data(), image_bytes);
    const auto shared_pages = reopened.test_main_page_ids(entry_id);
    family::ResidentPrefixIdentity extended_identity;
    const auto extended = source_at(extended_frontier, extended_identity, destination, entry_id);
    device.order_copy_after_compute();
    const auto ticket = reopened.begin_device_spill(extended);
    require(ticket != 0, "an idle reopened disk tier refused a direct spill");
    const auto result = reopened.wait_device_spill(ticket);
    reopened.end_device_spill(ticket);
    require(result.state == tier::DeviceSpillState::Durable && result.disk_entry_id == entry_id,
            "a longer retention did not extend its committed entry");
    const auto extended_pages = reopened.test_main_page_ids(entry_id);
    require(extended_pages.size() == ninfer::pages_for_tokens(extended_frontier) &&
                std::equal(shared_pages.begin(), shared_pages.end() - 1, extended_pages.begin()),
            "the extension rewrote the unchanged complete pages");
    const auto grown =
        reopened.plan_match(family::prefix_query(prompt, family::prefix_hash_chain(prompt)));
    require(grown && grown->entry_id == entry_id && grown->reuse_base == extended_frontier,
            "the extended entry does not plan at its new frontier");
    state.close(destination, device.stream);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    std::cout << "Flash-Next oversize continuation ("
              << (codec == ninfer::KvDiskCompress::Off ? "raw" : "Zstd")
              << "): direct disk spill, cancellation, exact restore after reopen and extension "
                 "pass\n";
}

// Both gates must be released before either callback is joined: CUDA may serialize callbacks
// across streams, including the RAM tier's pinned-image copy stream.
struct TierCopyGates {
    ninfer::test::StreamCopyGate closing;
    ninfer::test::StreamCopyGate restoring;

    ~TierCopyGates() {
        closing.release();
        restoring.release();
    }
};

void require_copy_held(cudaEvent_t done, const char* message) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    do {
        const auto status = cudaEventQuery(done);
        if (status != cudaErrorNotReady) { CUDA_CHECK(status); }
        require(status == cudaErrorNotReady, message);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (std::chrono::steady_clock::now() < deadline);
}

void return_extent_during_other_restore(ninfer::DeviceContext& device) {
    constexpr std::uint32_t extent_pages  = 244;
    constexpr std::uint32_t pool_pages    = 40 + 3 * extent_pages;
    constexpr std::uint32_t closing_pages = 600;
    fn::State state(3, closing_pages * 64, std::int64_t{pool_pages} * 64,
                    ninfer::ops::QsaKvFormat::NVFP4G16);
    auto& pool = state.pool();
    fn::KvExpertExtents extents(pool, ninfer::ops::QsaKvFormat::NVFP4G16, device.stream,
                                device.copy_stream);
    const std::vector<ninfer::ops::MoeExpertCodec> codecs(fn::kRoutedExperts,
                                                          ninfer::ops::MoeExpertCodec::F3G32);
    const fn::ExpertHostStore store(codecs, std::size_t{256} << 20);
    const fn::ExpertSlotPlan plan;
    fn::ExpertResidency residency(store, plan, extents.flex_addresses(), {}, device.stream,
                                  {.warm_primary_weight = fn::flex_tail_weight(1)});
    extents.make_room(pool_pages, residency);
    for (std::size_t plane = 0; plane < pool.plane_count(); ++plane) {
        const auto& tensor = pool.plane(plane);
        CUDA_CHECK(cudaMemsetAsync(tensor.data, static_cast<int>(17U + plane), tensor.bytes(),
                                   device.stream));
    }
    const auto source      = state.open(128, device.stream).value();
    const auto destination = state.open(128, device.stream).value();
    const auto closing     = state.open(std::int64_t{closing_pages} * 64, device.stream).value();
    state.advance(source, 65);
    state.advance(closing, closing_pages * 64);
    ninfer::PinnedHostBuffer source_image(state.continuation_bytes()),
        closing_image(state.continuation_bytes()), restored_image(state.continuation_bytes()),
        restored_rollback(state.continuation_bytes());
    state.pack_continuation(source, source_image.data(), device.stream);
    state.pack_continuation(closing, closing_image.data(), device.stream);
    const auto page_bytes = ninfer::paged_kv_host_image_bytes(pool, 2);
    ninfer::PinnedHostBuffer original_pages(page_bytes), restored_pages(page_bytes);
    ninfer::pack_paged_kv_allocation_to_host(state.pages(source), pool, original_pages.data(), 2,
                                             device.stream);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    tier::KVRamCache ram(std::size_t{2048} << 20);
    ninfer::CudaEvent closing_done(cudaEventDisableTiming), restore_done(cudaEventDisableTiming),
        returned(cudaEventDisableTiming);
    TierCopyGates gates;
    const auto capture = [&](std::int32_t lane, std::uint32_t frontier,
                             ninfer::PinnedHostBuffer& image, cudaEvent_t done) {
        ninfer::targets::qwen3_6::PreparedPromptData proof;
        const auto count = static_cast<std::size_t>(frontier) + 1;
        proof.token_ids.assign(count, 1000 + lane);
        proof.token_types.resize(count, 0);
        proof.positions.resize(3 * count);
        proof.identity.reusable = true;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            for (std::size_t position = 0; position < count; ++position) {
                proof.positions[axis * count + position] = static_cast<std::int32_t>(position);
            }
        }
        family::ResidentPrefixIdentity identity;
        identity.assign(proof);
        tier::RamCaptureSource from;
        from.execution_frontier        = frontier;
        from.ledger_frontier           = frontier + 1;
        from.text_kv_valid             = frontier;
        from.tail_hidden_valid         = true;
        from.ledger                    = proof.token_ids;
        from.identity                  = &identity;
        from.hash_f                    = family::prefix_hash_at(from.ledger, identity, frontier);
        from.text                      = &state.pages(lane);
        from.text_pool                 = &pool;
        from.continuation              = bytes(image);
        from.current_state.copies_done = done;
        from.stream                    = device.copy_stream;
        if (lane == source) {
            tier::RamLadderHead head;
            head.frontier     = frontier;
            head.hash         = from.hash_f;
            head.kind         = tier::ContextCheckpointKind::TurnRollback;
            head.continuation = bytes(image);
            head.copies_done  = done;
            from.ladder_heads.push_back(head);
        }
        device.order_copy_after_compute();
        const auto result = ram.capture(from);
        require(result.status == tier::RamCaptureStatus::Captured, "fence fixture RAM capture");
        extents.record_tier_copy(done);
        return result.entry_id;
    };
    const auto source_id = capture(source, 65, source_image, restore_done.get());
    ram.wait_entry_copies(source_id);
    ram.claim(source_id);
    {
        tier::RamRestoreTarget initial;
        initial.text                  = &state.pages(destination);
        initial.text_pool             = &pool;
        initial.text_dst_pages        = 2;
        initial.continuation          = bytes(restored_image);
        initial.continuation_writable = restore_done.get();
        initial.reuse                 = ninfer::PrefixReusePath::AppendAtFrontier;
        initial.reuse_base            = 65;
        initial.stream                = device.copy_stream;
        device.order_copy_after_compute();
        const auto host = ram.unpack_device(source_id, initial);
        ram.wait_entry_copies(source_id);
        extents.record_tier_copy(restore_done.get());
        CUDA_CHECK(cudaEventSynchronize(restore_done.get()));
        require(host.ladder_images.size() == 1 &&
                    host.ladder_images.front().continuation.size() == restored_rollback.size(),
                "detached rollback fixture geometry");
        std::memset(restored_rollback.data(), 203, restored_rollback.size());
        const ninfer::CudaEvent detached_done(cudaEventDisableTiming);
        ninfer::test::StreamCopyGate detached;
        detached.launch(device.stream);
        CUDA_CHECK(cudaEventRecord(detached_done.get(), device.stream));
        const ninfer::HostCopy copy{restored_rollback.data(),
                                    host.ladder_images.front().continuation.data(),
                                    restored_rollback.size()};
        const auto fence = detached_done.get();
        ram.copy_from_entry(source_id, std::span(&copy, 1), std::span(&fence, 1));
        extents.record_tier_copy(detached_done.get());
        require_copy_held(detached_done.get(), "copy-stream fence lost a detached rollback writer");
        detached.release();
        CUDA_CHECK(cudaEventSynchronize(detached_done.get()));
        require(std::memcmp(restored_rollback.data(), source_image.data(), source_image.size()) ==
                    0,
                "lane fence completed before its detached rollback image landed");
    }
    for (const auto page : state.pages(destination).page_ids()) {
        for (std::size_t plane = 0; plane < pool.plane_count(); ++plane) {
            const auto& tensor = pool.plane(plane);
            const auto stride  = static_cast<std::size_t>(tensor.nb[3]);
            auto* address =
                static_cast<std::byte*>(tensor.data) + static_cast<std::size_t>(page) * stride;
            CUDA_CHECK(cudaMemsetAsync(address, 91, stride, device.stream));
        }
    }
    gates.closing.arm(ram);
    (void)capture(closing, closing_pages * 64, closing_image, closing_done.get());
    gates.restoring.arm(ram);
    tier::RamRestoreTarget target;
    target.text                  = &state.pages(destination);
    target.text_pool             = &pool;
    target.text_dst_pages        = 2;
    target.continuation          = bytes(restored_image);
    target.continuation_writable = restore_done.get();
    target.reuse                 = ninfer::PrefixReusePath::AppendAtFrontier;
    target.reuse_base            = 65;
    target.stream                = device.copy_stream;
    device.order_copy_after_compute();
    (void)ram.unpack_device(source_id, target);
    extents.record_tier_copy(restore_done.get());

    extents.wait_tier_copy(closing_done.get());
    state.close(closing, device.stream);
    extents.give_back(residency);
    CUDA_CHECK(cudaEventRecord(returned.get(), device.stream));
    require_copy_held(returned.get(), "extent returned before its own tier capture completed");
    gates.closing.release();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (;;) {
        const auto status = cudaEventQuery(returned.get());
        if (status == cudaSuccess) { break; }
        if (status != cudaErrorNotReady) { CUDA_CHECK(status); }
        require(std::chrono::steady_clock::now() < deadline,
                "extent return waited for another lane's tier restore");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require(!extents.lent(2) && !extents.lent(1) && extents.lent(0),
            "closing lane did not return its extents and preserve the spare");
    const auto pending = cudaEventQuery(restore_done.get());
    if (pending != cudaErrorNotReady) { CUDA_CHECK(pending); }
    require(pending == cudaErrorNotReady, "other-lane restore was not held in flight");
    gates.restoring.release();
    ram.wait_entry_copies(source_id);
    extents.wait_tier_copy(restore_done.get());
    ninfer::pack_paged_kv_allocation_to_host(state.pages(destination), pool, restored_pages.data(),
                                             2, device.stream);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    require(std::memcmp(restored_image.data(), source_image.data(), source_image.size()) == 0 &&
                std::memcmp(restored_pages.data(), original_pages.data(), page_bytes) == 0,
            "extent return damaged the other lane's restored continuation or QSA pages");
    ram.release(source_id);
    state.close(destination, device.stream);
    state.close(source, device.stream);
    std::cout << "KV-flex return joins its own tier capture, not another lane's RAM restore\n";
}
} // namespace

int main() {
    try {
        ninfer::DeviceContext device(0);
        for (const auto execution : {fn::DflashExecution::Disabled, fn::DflashExecution::Enabled}) {
            run(device, ninfer::KvDiskCompress::Off, execution);
            run(device, ninfer::KvDiskCompress::Zstd, execution);
            oversize_direct_disk(device, ninfer::KvDiskCompress::Off, execution);
            oversize_direct_disk(device, ninfer::KvDiskCompress::Zstd, execution);
        }
        return_extent_during_other_restore(device);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
