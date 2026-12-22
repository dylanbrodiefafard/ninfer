#pragma once

#include "core/cyclic_kv_cache.h"
#include "core/linear_attention_state.h"
#include "core/paged_kv_cache.h"
#include "runtime/kv_tiers/kv_disk_format.h"
#include "runtime/kv_tiers/kv_disk_snapshot.h"
#include "runtime/kv_tiers/kv_ram_cache.h"

#include "ninfer/types.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <exception>
#include <functional>
#include <memory>
#include <map>
#include <list>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

namespace ninfer::runtime::kv_tiers {

struct UninitializedBytes {
    UninitializedBytes() = default;

    ~UninitializedBytes() { std::free(data_); }

    UninitializedBytes(const UninitializedBytes& other) { assign(other); }

    UninitializedBytes& operator=(const UninitializedBytes& other) {
        if (this != &other) { assign(other); }
        return *this;
    }

    UninitializedBytes(UninitializedBytes&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}

    UninitializedBytes& operator=(UninitializedBytes&& other) noexcept {
        if (this != &other) {
            std::free(data_);
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    void resize(std::size_t size) {
        if (size == size_) { return; }
        void* next = nullptr;
        if (size != 0 && ::posix_memalign(&next, kDiskPageIoAlignment, size) != 0) {
            throw std::bad_alloc();
        }
        std::free(data_);
        data_ = static_cast<std::uint8_t*>(next);
        size_ = size;
    }

    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    [[nodiscard]] std::uint8_t* data() noexcept { return data_; }

    [[nodiscard]] const std::uint8_t* data() const noexcept { return data_; }

private:
    void assign(const UninitializedBytes& other) {
        resize(other.size_);
        if (size_ != 0) { std::memcpy(data_, other.data_, size_); }
    }

    std::uint8_t* data_ = nullptr;
    std::size_t size_   = 0;
};

struct DiskMatch {
    std::uint64_t committed_generation = 0;
    std::uint64_t entry_id             = 0;
    PrefixReusePath reuse              = PrefixReusePath::FullReset;
    std::uint32_t reuse_base           = 0;
    PrefixHash128 hash_f{};
    std::uint32_t execution_frontier = 0;
};

// A caller-owned pinned image set that the restore decodes one saved checkpoint slot (matched
// by frontier, kind, and hash) into. Sizes are the caller's layout; a stored object of another
// size fails the decode, and a zero size skips that part. The decoding worker waits for
// `writable` (the images' last DMA or host-copy owner) before it writes. The caller keeps the
// images until the restore has loaded or cancel_restore() has returned.
struct DiskCheckpointImageTarget {
    std::uint32_t frontier = 0;
    PrefixHash128 hash{};
    ContextCheckpointKind kind  = ContextCheckpointKind::Ladder;
    void* conv                  = nullptr;
    std::size_t conv_bytes      = 0;
    void* recurrent             = nullptr;
    std::size_t recurrent_bytes = 0;
    void* hidden                = nullptr;
    std::size_t hidden_bytes    = 0;
    void* dflash                = nullptr;
    std::size_t dflash_bytes    = 0;
    std::span<std::byte> continuation;
    cudaEvent_t writable = nullptr;
};

struct DiskRestoredHost {
    std::uint32_t execution_frontier      = 0;
    std::uint32_t ledger_frontier         = 0;
    std::int32_t rope_delta               = 0;
    std::uint32_t text_kv_valid           = 0;
    std::uint32_t mtp_kv_valid            = 0;
    std::uint32_t dflash_context_frontier = 0;
    bool tail_hidden_valid                = false;
    bool rewrite_valid                    = false;
    RewriteCheckpointKind rewrite_kind    = RewriteCheckpointKind::TurnClosure;
    std::uint32_t rewrite_frontier        = 0;
    bool backend_image_present            = false;
    std::vector<TokenId> ledger;
    // The packed target identity image (empty for a token-only identity).
    std::vector<std::byte> identity;
    std::vector<RamLadderIndex> ladders;
    std::uint64_t disk_entry_id = 0;
};

struct DiskRestoreTarget {
    std::uint32_t text_dst_pages    = 0;
    std::uint32_t backend_dst_pages = 0;
    PagedKVAllocation* text         = nullptr;
    PagedKVPool* text_pool          = nullptr;
    PagedKVAllocation* backend      = nullptr;
    PagedKVPool* backend_pool       = nullptr;

    LinearAttentionStatePool* gdn = nullptr;
    std::int32_t gdn_current_slot = -1;
    RewriteStateHostTarget rewrite_state;

    Tensor* tail_hidden               = nullptr;
    Tensor* rewrite_checkpoint_hidden = nullptr;

    // Pinned target-owned images; the caller keeps them through restore completion/cancel.
    std::span<std::byte> continuation;
    std::span<std::byte> rewrite_continuation;
    // Joins every previous reader/writer of both destination images before CPU decode writes.
    cudaEvent_t continuation_writable = nullptr;
    PrefixReusePath reuse             = PrefixReusePath::FullReset;
    std::uint32_t reuse_base          = 0;
    // False when the request drops the entry's rewrite checkpoint on an append or staged
    // restore: nothing reads that set, so it is not restored. A rewrite-checkpoint restore
    // likewise skips the frontier set it overwrites.
    bool keep_rewrite_checkpoint = true;

    CyclicKVCache* dflash_local = nullptr;
    std::int32_t dflash_lane    = 0;

    // Saved checkpoint slots to decode alongside the restore; each must exist in the entry.
    std::vector<DiskCheckpointImageTarget> checkpoint_images;

    // The committed generation the restore was planned and claimed against (0: unchecked). A
    // different generation at setup is a CacheRestoreFailure (cache miss).
    std::uint64_t committed_generation = 0;

    cudaStream_t stream = nullptr;
};

// Outcome of freeing one host-RAM entry for a new capture.
enum class RamReclaim : std::uint8_t {
    Evicted,  // one entry left RAM; retry the capture
    Retry,    // the chosen entry changed state; choose again
    NoVictim, // every entry is claimed or in I/O
    Failed,   // the blocking spill of the chosen entry failed
    Pending,  // no entry is durable yet; the disk worker is spilling one
};

// Most contiguous pages one spill page job writes, and the bounce-buffer depth of a direct
// device spill.
inline constexpr std::uint32_t kSpillPageBatchPages = 8;

// Progress of a direct device spill (KVDiskCache::begin_device_spill).
enum class DeviceSpillState : std::uint8_t {
    Pending, // queued, preparing or writing
    Durable, // committed and indexed as `disk_entry_id`
    // Stopped by other cache work without a failure (a claim of the entry it extends, a
    // quarantined source, or a yield to a RAM emergency); nothing was published, and a new spill
    // of the same source is expected to succeed.
    Yielded,
    Failed, // refused (no room, frozen writes) or failed (I/O, device); nothing was published
};

struct DeviceSpillResult {
    DeviceSpillState state      = DeviceSpillState::Failed;
    std::uint64_t disk_entry_id = 0;
};

enum class DiskFaultPoint : std::uint8_t {
    None,
    AfterRecordWrite,
    AfterPackSync,
    AfterMapAppend,
    AfterMapSync,
    AfterMetaTmpWrite,
    AfterMetaTmpSync,
    AfterMetaRename,
    AfterEntryDirSync,
    AfterEntryParentSync,
    AfterTombstoneTmpWrite,
    AfterTombstoneTmpSync,
    AfterTombstoneRename,
    AfterTombstoneDirSync,
    AfterPacksetTmpWrite,
    AfterPacksetTmpSync,
    AfterPacksetRename,
    AfterPacksetRootSync,
    AfterDeleteAppend,
    AfterDeleteSync,
    AfterMoveCopy,
    AfterMovePackSync,
    AfterMoveAppend,
    AfterMoveSync,
    BeforeMapRollback,
    AfterIndexBaseSync,
    AfterIndexLogSync,
};

// Unlocked disk-I/O windows a test can hold open to show the index mutex stays free there.
enum class DiskUnlockedIo : std::uint8_t {
    PageBatchCrc,       // spill page-batch header/CRC build
    EvictionTombstones, // capacity/quarantine eviction tombstone write and directory fsync
    DefragCopy,         // one bounded relocation read/write chunk
    DefragMapped,       // durable Move before runtime location publication
    DefragPublish,      // copied payload durable, before its location journal update
    MapCheckpoint,      // metadata-only index checkpoint publication
    PayloadWrite,       // spill object/page-batch pwrite
    PayloadRead,        // object, page and state pread
    StoreDirFsync,      // object-namespace and store directory fsyncs
    CommitSync,         // spill commit object fsync, before its abandon re-check
    CommitMetaRenamed,  // spill commit after its meta.bin rename, before directory fsyncs
    Count,
};

struct DiskOpenConfig {
    std::filesystem::path location;
    std::size_t capacity_bytes = 0;
    KvDiskCompress compress    = KvDiskCompress::Off;
    std::uint32_t max_context  = 0;
    KVRamCache* ram            = nullptr;
    // The target's identity codec, or null for a token-only identity; it outlives the cache.
    const PrefixIdentityCodec* identity_codec = nullptr;
    DiskFingerprint fingerprint;
    const PagedKVPool* text_pool       = nullptr;
    const PagedKVPool* backend_pool    = nullptr;
    std::size_t logical_page_bytes     = 0;
    std::uint64_t hidden_bytes         = 0;
    std::uint32_t max_index_entries    = 1u << 18;
    std::uint32_t restore_window_slots = 2;
    std::uint32_t restore_io_threads   = 1;
    std::uint32_t pack_page_batch      = 4;
    DiskFaultPoint test_fault_point    = DiskFaultPoint::None;
};

class KVDiskCache {
public:
    explicit KVDiskCache(DiskOpenConfig config);
    ~KVDiskCache() noexcept;

    KVDiskCache(const KVDiskCache&)            = delete;
    KVDiskCache& operator=(const KVDiskCache&) = delete;
    KVDiskCache(KVDiskCache&&)                 = delete;
    KVDiskCache& operator=(KVDiskCache&&)      = delete;

    // The longest ready exact match of the query's prefix among unclaimed available entries.
    [[nodiscard]] std::optional<DiskMatch> plan_match(const PrefixQuery& query);
    // A nonzero `expected_committed_generation` that no longer matches the entry (a claim that
    // landed during an idle rewrite whose rollback failed) throws CacheRestoreFailure.
    [[nodiscard]] std::optional<DiskRestoredHost>
    load_host(std::uint64_t entry_id, std::uint64_t expected_committed_generation = 0) const;
    // Decodes the entry's saved checkpoint slots into `images` outside a restore.
    [[nodiscard]] bool
    populate_checkpoint_images(std::uint64_t entry_id,
                               std::span<const DiskCheckpointImageTarget> images);
    // Whether the last restore loaded and so decoded every image of its target's
    // checkpoint_images; its workers no longer write them. Clears the flag.
    [[nodiscard]] bool take_restore_checkpoints();

    bool claim(std::uint64_t entry_id);
    bool claim(std::uint64_t entry_id, PrefixHash128 expected_hash_f,
               std::uint32_t expected_frontier, std::uint32_t expected_reuse_base = 0,
               PrefixReusePath expected_reuse              = PrefixReusePath::FullReset,
               std::uint64_t expected_committed_generation = 0);
    void release(std::uint64_t entry_id);
    void consume(std::uint64_t entry_id);
    // Quarantines a failed source without waiting: it is no longer plannable or claimable and
    // RAM tickets naming it are invalidated. The disk worker evicts it (tombstone, MANIFEST)
    // once its claim, restore and I/O pins drop; a spill that extends, refreshes or branches
    // from it abandons its commit.
    void invalidate_entry(std::uint64_t entry_id);

    // Notes a captured RAM entry for spilling. std::logic_error when the entry carries a target
    // identity and the cache has no identity codec, or the reverse.
    void note_ram_resident(std::uint64_t ram_id, std::uint64_t disk_ticket);
    void forget_ram_resident(std::uint64_t ram_id) noexcept;
    [[nodiscard]] bool ram_is_durable(std::uint64_t ram_id) const;

    void request_idle_spill();
    // Engine idleness, independent of opportunistic write-behind during decoding.
    void set_cache_idle(bool idle);
    void cancel_idle_spill();
    // Shutdown when no unsaved state may reach the disk: drops every queued, preparing or
    // installed spill, direct device spills included, and starts none afterwards. Waits for I/O
    // and a commit already in progress; a commit that renamed its metadata is rolled back, unless
    // the disk itself fails during the commit's sync or the rollback, when the entry stays
    // published. No blocking spill may be active on another thread. Call once.
    void abandon_spills();
    // The caller rolls this RAM entry back: its idle or reclaim spill is cancelled without
    // waiting (a worker still encoding or writing it stops at its next cancellation point)
    // and its note is forgotten. A RAM claim never cancels or waits for a spill: the spill
    // only reads the entry, whose I/O pin keeps the block alive past consume.
    void abandon_ram_spill(std::uint64_t ram_id);
    bool emergency_spill_ram(std::uint64_t ram_id);
    // Frees one RAM entry, preferring the oldest disk-durable one. Without a
    // durable entry the in-flight spill, or else the oldest entry, is spilled
    // first: synchronously when `may_block`, otherwise at emergency priority on
    // the disk worker, returning Pending so decoding lanes never wait on a disk
    // write. Only an entry the disk cannot save is dropped unsaved. Without
    // `may_block` nothing is waited on: a victim whose capture copy is still in
    // flight, a spill still preparing, or a retired block still pinned by a spill
    // yields Pending; entries in `keep` (captures the caller would roll back on
    // Pending) are never waited on or dropped unsaved, and if only they remain the
    // result is NoVictim. Host allocation failure returns Failed and preserves resident images.
    RamReclaim reclaim_ram_entry(bool may_block, std::span<const std::uint64_t> keep = {});
    // True while a Pending reclaim's spill has neither committed nor failed, or while the
    // retired RAM blocks it waits for are still pinned.
    [[nodiscard]] bool ram_reclaim_pending() const;

    // Persists a complete target continuation that the RAM tier reported Oversize straight
    // from device memory. The entry has the format, integrity checks, planning and Create,
    // Extend, Refresh or Branch sharing of a spilled RAM entry (`source.disk_entry_id` names the
    // entry it continues), so restore is unchanged and never needs RAM. The disk worker writes
    // it at emergency priority: it copies the pool pages a batch at a time through a pinned
    // bounce buffer of kSpillPageBatchPages pages and encodes the pinned continuation images in
    // place. `source` is an ordinary (non-system, non-live) continuation capture source without
    // family GDN, hidden, backend or DFlash-cyclic state, whose `identity` is set exactly when the
    // cache has an identity codec; `source.stream` follows every producer
    // of the pages, and the images' own fences are joined here. The caller keeps the page
    // mapping and contents, the images, the allocation and the pool unchanged and alive until
    // the ticket leaves Pending or end_device_spill(ticket) returns, and ends every ticket it
    // receives. Returns 0, starting nothing, while another direct spill is pending.
    [[nodiscard]] std::uint64_t begin_device_spill(const RamCaptureSource& source);
    [[nodiscard]] DeviceSpillResult device_spill_state(std::uint64_t ticket) const;
    // Blocks until `ticket` leaves Pending.
    DeviceSpillResult wait_device_spill(std::uint64_t ticket);
    // True while some direct spill is not settled.
    [[nodiscard]] bool device_spill_pending() const;
    // Whether `entry_id` is indexed and not quarantined, so a plan can still select it.
    [[nodiscard]] bool entry_available(std::uint64_t entry_id) const;
    // Blocks until no direct spill is pending, so the next begin_device_spill starts one.
    void wait_device_spill_idle();
    // Forgets `ticket`. A pending spill is cancelled first; this returns only once the disk
    // worker no longer reads its source. A cancellation that lands after the commit renamed its
    // metadata is rolled back, unless that rollback itself fails, when the entry stays published.
    void end_device_spill(std::uint64_t ticket);

    void prefetch_window(std::uint64_t entry_id, std::uint32_t text_dst_pages,
                         std::uint32_t backend_dst_pages);
    std::uint64_t restore_device(std::uint64_t entry_id, const DiskRestoreTarget& target);
    // True when restore_device(entry_id) would not wait on another entry's window
    // reads or on the immediate-state H2D stream.
    [[nodiscard]] bool restore_setup_ready(std::uint64_t entry_id) const;
    void pump_restore(cudaStream_t stream);
    void cancel_restore();
    // The non-blocking half of cancel_restore: stops issuing restore work. Reads, state decode
    // and H2D already in flight keep running until restore_cancel_settled().
    void begin_cancel_restore();
    [[nodiscard]] bool restore_cancel_settled() const;

    [[nodiscard]] bool copies_ready() const;
    [[nodiscard]] bool restore_failed() const;
    void wait_copies();
    void wait_copies(std::uint64_t epoch);
    void wait_copies_on_stream(cudaStream_t stream);
    void wait_copies_on_stream(cudaStream_t stream, std::uint64_t epoch);
    void release_restore_ticket(std::uint64_t epoch);
    KvDiskCopySeconds harvest_copy_seconds();
    [[nodiscard]] KvDiskSnapshot snapshot() const noexcept;
    // Non-blocking read for stats observers: empty while another thread holds the index lock,
    // so a scrape never waits behind it.
    [[nodiscard]] std::optional<KvDiskSnapshot> try_snapshot() const noexcept;

    [[nodiscard]] std::uint64_t index_version() const noexcept {
        return index_version_.load(std::memory_order_relaxed);
    }

    void wait_idle_and_fsync();
    void flush_not_durable_ram(
        const std::function<void(std::uint64_t done, std::uint64_t total)>& on_progress = {});

    [[nodiscard]] std::uint64_t exact_comparisons() const noexcept { return exact_comparisons_; }

    [[nodiscard]] static std::uint32_t test_crc32c(std::span<const std::uint8_t> bytes) noexcept;
    void test_break_object(std::uint64_t object_id, DiskObjectKind kind);
    [[nodiscard]] std::uint64_t test_object_refcount(std::uint64_t object_id) const;
    [[nodiscard]] std::uint64_t test_object_skip_refcount(std::uint64_t object_id) const;
    [[nodiscard]] bool test_entry_in_index(std::uint64_t entry_id) const;
    [[nodiscard]] std::vector<std::uint64_t> test_main_page_ids(std::uint64_t entry_id) const;
    [[nodiscard]] std::vector<std::uint64_t> test_backend_page_ids(std::uint64_t entry_id) const;
    [[nodiscard]] DiskMeta test_load_meta(std::uint64_t entry_id) const;
    [[nodiscard]] std::size_t test_skipped_count() const;
    void test_arm_crash_before_meta();
    void test_arm_stall_after_meta_rename();
    void test_arm_fail_after_meta_rename();
    void test_arm_fail_rollback_meta();
    void test_arm_fail_after_rollback_rename();
    void test_arm_fail_tombstone();
    void test_arm_fail_object_write();
    void test_arm_fail_object_unlink();
    void test_arm_fail_entry_unlink();
    void test_arm_fail_prepare_spill();

    void test_before_branch_refs(void (*hook)()) {
        std::lock_guard lock(mutex_);
        before_branch_refs_ = hook;
    }

    void test_fail_spill_enqueue_after(int successful_jobs) {
        std::lock_guard lock(mutex_);
        fail_spill_enqueue_after_ = successful_jobs;
    }

    bool test_spill_enqueue_fault_pending() const {
        std::lock_guard lock(mutex_);
        return fail_spill_enqueue_after_ >= 0;
    }

    void test_arm_fail_ram_note_allocation();
    void test_arm_fail_idle_snapshot_allocation();
    bool test_fifo_evict_one_unpersisted();
    bool test_flush_pending_unlinks(bool unlock);
    [[nodiscard]] bool test_meta_renamed() const;

    // Quarantined entries not yet evicted, plus eviction rounds still writing tombstones.
    [[nodiscard]] std::size_t test_pending_invalidations() const {
        std::lock_guard lock(mutex_);
        return pending_invalidations_.size() + eviction_rounds_in_flight_;
    }

    [[nodiscard]] bool test_objects_fsynced_before_meta() const;
    [[nodiscard]] std::uint32_t test_disk_io_pins(std::uint64_t entry_id) const;
    void test_force_zstd_fail();
    // Sleeps every payload read and write for `ms`, to inject I/O duration into load/save
    // accounting. Setting it resets the payload-entered observation. Windows a test must land
    // inside use the held DiskUnlockedIo::PayloadWrite/PayloadRead gates instead.
    void test_set_payload_io_stall_ms(int ms);
    [[nodiscard]] bool test_payload_io_entered() const;
    // While held, MANIFEST writes wait before writing until the test releases them.
    void test_hold_manifest_io(bool held);

    // While held, the worker's unlocked spill encode waits at its first cancellation point
    // until the test releases it or the prepare is cancelled. Holding resets the entered and
    // cancelled observations, so they describe prepares that started after the hold.
    void test_hold_spill_encode(bool held) {
        if (held) {
            spill_encode_entered_.store(false, std::memory_order_release);
            spill_encode_cancelled_.store(false, std::memory_order_release);
        }
        spill_encode_held_.store(held, std::memory_order_release);
    }

    [[nodiscard]] bool test_spill_encode_entered() const {
        return spill_encode_entered_.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool test_spill_encode_cancelled() const {
        return spill_encode_cancelled_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::uint64_t test_idle_cancel_epoch();

    // While held, the named unlocked I/O window waits at its start until released. Holding
    // resets its entered observation.
    void test_hold_unlocked_io(DiskUnlockedIo window, bool held) {
        const auto i = static_cast<std::size_t>(window);
        if (held) { unlocked_io_entered_[i].store(false, std::memory_order_release); }
        unlocked_io_held_[i].store(held, std::memory_order_release);
    }

    [[nodiscard]] bool test_unlocked_io_entered(DiskUnlockedIo window) const {
        return unlocked_io_entered_[static_cast<std::size_t>(window)].load(
            std::memory_order_acquire);
    }

    [[nodiscard]] bool test_manifest_io_entered() const;
    void test_set_free_bytes_override(std::optional<std::uint64_t> bytes);
    void test_set_pack_position(DiskObjectKind kind, std::uint32_t segment, std::uint64_t tail);
    void test_arm_partial_pwritev(std::size_t max_bytes);
    void test_arm_fault(DiskFaultPoint point);
    void test_arm_fault_sequence(DiskFaultPoint first, DiskFaultPoint second);

    bool test_read_object(DiskObjectKind kind, std::uint64_t id, void* data, std::size_t bytes) {
        return read_object(kind, id, data, bytes);
    }

    bool test_gc_skipped_one();
    bool test_fifo_evict_one();
    void test_arm_restore_job_barrier();
    [[nodiscard]] bool test_restore_job_dequeued() const;
    [[nodiscard]] std::uint64_t test_restore_epoch() const;
    [[nodiscard]] bool test_waiting_h2d_drain() const;

    [[nodiscard]] bool test_waiting_reader_drain() const {
        return waiting_reader_drain_.load(std::memory_order_acquire);
    }

    // Delays a page or immediate-state completion fence after every restore DMA is submitted.
    void test_before_restore_completion(bool state, void (*callback)(void*, cudaStream_t),
                                        void* context) noexcept {
        before_restore_completion_         = callback;
        before_restore_completion_context_ = context;
        hold_state_completion_             = state;
    }

    void test_release_restore_job_barrier();
    void test_arm_restore_state_barrier();
    [[nodiscard]] bool test_restore_state_entered() const;
    void test_release_restore_state_barrier();
    [[nodiscard]] bool test_has_ram_note(std::uint64_t ram_id) const;
    void test_arm_copy_lease_barrier();
    [[nodiscard]] bool test_copy_event_leased() const;
    void test_release_copy_lease_barrier();
    [[nodiscard]] cudaEvent_t test_copies_done() const;
    void test_arm_fail_page_read();
    void test_arm_fail_restore_job();
    void test_fail_prefetch_enqueue_after(int successful_jobs);

    static void test_fail_next_restore_setup_allocation() noexcept {
        fail_next_restore_setup_allocation_.store(true, std::memory_order_release);
    }

    static bool test_restore_setup_allocation_failure_pending() noexcept {
        return fail_next_restore_setup_allocation_.load(std::memory_order_acquire);
    }

    static void test_fail_next_restore_event_allocation() noexcept {
        fail_next_restore_event_allocation_.store(true, std::memory_order_release);
    }

    static bool test_restore_event_allocation_pending() noexcept {
        return fail_next_restore_event_allocation_.load(std::memory_order_acquire);
    }

    static void test_fail_next_plan_metadata_allocation() noexcept {
        fail_next_plan_metadata_allocation_.store(true, std::memory_order_release);
    }

    static bool test_plan_metadata_allocation_pending() noexcept {
        return fail_next_plan_metadata_allocation_.load(std::memory_order_acquire);
    }

    static void test_fail_next_load_host_allocation() noexcept {
        fail_next_load_host_allocation_.store(true, std::memory_order_release);
    }

    static bool test_load_host_allocation_failure_pending() noexcept {
        return fail_next_load_host_allocation_.load(std::memory_order_acquire);
    }

    static void test_startup_allocation_hook(void (*hook)(int)) noexcept {
        startup_allocation_hook_.store(hook, std::memory_order_release);
    }

    void test_fail_publication_allocation() noexcept {
        fail_publication_allocation_.store(true, std::memory_order_release);
    }

    void test_publication_install_hook(void (*hook)(bool) noexcept) {
        std::lock_guard lock(mutex_);
        publication_install_hook_ = hook;
    }

    [[nodiscard]] bool test_publication_allocation_pending() const noexcept {
        return fail_publication_allocation_.load(std::memory_order_acquire);
    }

    void test_arm_fail_restore_state_setup();
    void test_arm_fail_restore_state_invariant();
    void test_arm_fail_after_checkpoint_prepare_start();
    void test_arm_fail_after_state_h2d_enqueue();
    void test_arm_direct_state_read_barrier();
    [[nodiscard]] bool test_direct_state_read_entered() const;
    void test_release_direct_state_read_barrier();
    void test_arm_fail_wait_copies();
    void test_set_state_decode_stall_ms(int ms);
    [[nodiscard]] int test_state_decode_count() const;
    [[nodiscard]] std::size_t test_retired_copy_events() const;
    void test_arm_wait_epoch_barrier();
    [[nodiscard]] bool test_wait_epoch_latched() const;
    void test_release_wait_epoch_barrier();
    [[nodiscard]] cudaEvent_t test_last_wait_copy_event() const;
    [[nodiscard]] std::uint32_t test_timing_harvests() const;
    [[nodiscard]] std::uint64_t test_committed_generation(std::uint64_t entry_id) const;
    [[nodiscard]] bool test_window_filled_for(std::uint64_t entry_id) const;
    void test_arm_page_read_barrier();
    [[nodiscard]] bool test_page_read_entered() const;
    void test_release_page_read_barrier();
    [[nodiscard]] std::uint32_t test_restore_state_inflight() const;
    [[nodiscard]] std::uint32_t test_window_inflight() const;
    [[nodiscard]] int test_page_read_count() const;
    void test_reset_restore_loop_idle_spins();
    [[nodiscard]] std::uint64_t test_restore_loop_idle_spins() const;
    void test_arm_payload_take_barrier();
    [[nodiscard]] bool test_payload_take_entered() const;
    void test_release_payload_take_barrier();
    void test_arm_slot_assign_barrier();
    [[nodiscard]] bool test_slot_assign_entered() const;
    void test_release_slot_assign_barrier();
    void test_arm_scatter_record_barrier(std::uint32_t logical_index);
    [[nodiscard]] bool test_scatter_record_entered() const;
    void test_release_scatter_record_barrier();
    [[nodiscard]] bool test_restore_read_queued(std::uint32_t pool, std::uint32_t logical) const;
    [[nodiscard]] bool test_reader_claim(std::uint32_t pool, std::uint32_t logical) const;
    [[nodiscard]] bool test_window_assigned(std::uint32_t pool, std::uint32_t logical) const;
    void test_arm_fail_after_payload_take();

    std::size_t test_failed_page_batch_size() const {
        return failed_page_batch_size_.load(std::memory_order_acquire);
    }

    void test_arm_fail_page_batch_allocation() {
        fail_page_batch_allocation_.store(true, std::memory_order_release);
    }

    [[nodiscard]] std::uint32_t test_payload_io_inflight() const;
    [[nodiscard]] std::uint64_t test_prefetch_preempted_idle() const;
    [[nodiscard]] bool test_emergency_queued() const;
    void test_stop_io_threads();
    void test_set_stopping();

private:
    enum class JobKind : std::uint8_t {
        RestoreRead,
        EmergencySpillPage,
        EmergencyCommit,
        IdleSpillPage,
        IdleCommit,
        PrefetchWindow,
        Stop,
    };

    struct Job {
        JobKind kind                       = JobKind::Stop;
        std::uint64_t disk_entry_id        = 0;
        std::uint64_t ram_entry_id         = 0;
        std::uint64_t spill_epoch          = 0;
        std::uint64_t restore_epoch        = 0;
        std::uint64_t claim_generation     = 0;
        std::uint64_t committed_generation = 0;
        std::uint32_t pool                 = 0;
        std::uint32_t logical_index        = 0;
        std::uint32_t window_slot          = 0;
        std::uint32_t text_extent          = 0;
        std::uint32_t backend_extent       = 0;
    };

    struct IndexEntry {
        DiskMeta meta;
        std::vector<TokenId> ledger;
        std::vector<std::byte> identity;
        std::vector<std::uint64_t> uncertainty_ids;
        bool pinned      = false;
        bool unavailable = false;
        // Selected by an eviction whose tombstone is being written with the mutex released.
        bool evicting                      = false;
        std::uint32_t io_pins              = 0;
        std::uint64_t claim_generation     = 0;
        std::uint64_t committed_generation = 0;
    };

    using EntryIndex = std::unordered_map<std::uint64_t, IndexEntry>;

    struct PreparedPublication {
        EntryIndex::node_type node;
        DiskMeta replaced;
        std::vector<std::uint64_t> previous_uncertainty;
        std::vector<std::uint64_t> removed_ids;
        bool had_entry = false;
    };

    struct RamNote {
        std::uint64_t ticket           = 0;
        bool durable                   = false;
        bool failed_this_generation    = false;
        std::uint64_t generation_stamp = 0;
    };

    struct WindowSlot {
        void* io                           = nullptr;
        void* host                         = nullptr;
        cudaEvent_t h2d_arrived            = nullptr;
        cudaEvent_t h2d_event              = nullptr;
        std::uint32_t pool                 = 0;
        std::uint32_t logical_index        = 0;
        std::uint64_t object_id            = 0;
        std::uint64_t disk_entry_id        = 0;
        std::uint64_t epoch                = 0;
        std::uint64_t claim_generation     = 0;
        std::uint64_t committed_generation = 0;
        bool filled                        = false;
        bool h2d_done                      = false;
        bool assigned                      = false;
    };

    struct EncodedStateBlob {
        DiskStateKind kind       = DiskStateKind::CurrentGdn;
        DiskCodec codec          = DiskCodec::Raw;
        const void* first        = nullptr;
        std::size_t first_bytes  = 0;
        const void* second       = nullptr;
        std::size_t second_bytes = 0;
        std::vector<std::uint8_t> compressed;
        // Codec header and whole-record CRC32C, sealed by the unlocked encode so the commit
        // only reserves an extent and writes under the index mutex.
        std::array<std::uint8_t, kDiskCodecHeaderBytes> header{};
        std::uint32_t record_crc = 0;

        [[nodiscard]] std::size_t uncompressed_bytes() const noexcept {
            return first_bytes + second_bytes;
        }

        [[nodiscard]] std::size_t payload_bytes() const noexcept {
            return codec == DiskCodec::Zstd ? compressed.size() : uncompressed_bytes();
        }
    };

    struct SpillSession {
        bool ram_pin_owned      = false;
        std::uint64_t ram_id    = 0;
        std::uint64_t ticket    = 0;
        std::uint64_t parent_id = 0;
        std::uint64_t child_id  = 0;
        bool emergency          = false;
        // Emergency priority on behalf of a non-blocking reclaim; nobody waits on
        // it, so idle cancellation and entry exclusions still cancel it.
        bool reclaim        = false;
        bool cancelled      = false;
        bool failed         = false;
        bool committed      = false;
        bool meta_installed = false;
        std::uint64_t epoch = 0;
        enum class Action : std::uint8_t {
            Create,
            Extend,
            Branch,
            Refresh
        } action                   = Action::Create;
        std::uint32_t share_tokens = 0;
        DiskMeta draft;
        std::vector<std::uint64_t> new_object_ids;
        std::vector<DiskObjectKind> new_object_kinds;
        std::uint32_t next_main     = 0;
        std::uint32_t next_backend  = 0;
        std::uint32_t main_pages    = 0;
        std::uint32_t backend_pages = 0;
        KVRamCache::HostKvView image;
        RamRestoredHost host;
        std::vector<EncodedStateBlob> encoded_state;
        std::size_t next_encoded_state = 0;
        std::chrono::steady_clock::time_point started{};
        // A direct device spill (ram_id 0): its ticket and the device pages that replace
        // `image.text`, read through the bounce buffer.
        std::uint64_t device_ticket           = 0;
        const PagedKVAllocation* device_pages = nullptr;
        // The entry install_committed_entry published for this session (0: none).
        std::uint64_t published_entry = 0;
    };

    // One direct device spill from begin_device_spill until end_device_spill. At most one is
    // not Settled; a Settled record keeps its result for its owner.
    struct DeviceSpill {
        enum class Phase : std::uint8_t { Requested, Preparing, Installed, Settled };
        Phase phase         = Phase::Requested;
        std::uint64_t epoch = 0; // the installed session's spill epoch
        // Disk entry the continuation extends, refreshes or branches from (0: none).
        std::uint64_t disk_entry_id    = 0;
        const PagedKVAllocation* pages = nullptr;
        KVRamCache::HostKvView image;
        RamRestoredHost host;
        DeviceSpillResult result;
    };

    // Pinned page bounce buffer, copy stream and source-ready fence of direct device spills;
    // present only for continuation-image stores. Destroyed after the worker joins.
    struct DeviceSpillTransport {
        explicit DeviceSpillTransport(std::size_t bounce_bytes);
        ~DeviceSpillTransport();
        DeviceSpillTransport(const DeviceSpillTransport&)            = delete;
        DeviceSpillTransport& operator=(const DeviceSpillTransport&) = delete;

        PinnedHostBuffer bounce;
        cudaStream_t stream = nullptr;
        cudaEvent_t ready   = nullptr;
    };

    struct PackDescriptor {
        int buffered = -1;
        int direct   = -1;
        ~PackDescriptor();
    };

    struct PackStore {
        std::filesystem::path root;
        mutable std::mutex descriptor_mu;
        mutable std::unordered_map<std::string, std::shared_ptr<PackDescriptor>> descriptors;
    };

    struct ObjectRef {
        // Every unlocked payload reader copies this lease with its location. An extent
        // cannot be reused while one of those copies still exists.
        struct ReadLease {};

        struct Location {
            std::shared_ptr<PackStore> store;
            std::shared_ptr<ReadLease> lease;
            std::uint32_t segment       = 0;
            std::uint64_t offset        = 0;
            std::uint64_t extent_bytes  = 0;
            std::uint64_t stored_bytes  = 0;
            std::uint64_t logical_bytes = 0;
            std::uint32_t record_crc32c = 0;
        } location;

        DiskObjectKind kind        = DiskObjectKind::Main;
        std::uint64_t bytes        = 0;
        std::uint32_t live_refs    = 0;
        std::uint32_t skip_refs    = 0;
        std::uint32_t hold_refs    = 0;
        std::uint64_t next_reclaim = 0;
        bool reclaim_pending       = false;
        bool reclaiming            = false;
    };

    using ExtentKey       = std::pair<std::uint32_t, std::uint64_t>;
    using FreeExtentSizes = std::multimap<std::uint64_t, ExtentKey>;

    struct FreeExtentIndex {
        FreeExtentSizes sizes;
        std::map<ExtentKey, FreeExtentSizes::iterator> offsets;
    };

    struct PackSegment {
        std::uint64_t bytes          = 0;
        std::uint64_t occupied_bytes = 0;
        bool trimming                = false;
    };

    [[nodiscard]] ObjectRef::Location reserve_pack_extent(DiskObjectKind kind, std::uint64_t bytes);
    void release_pack_extent(DiskObjectKind kind, const ObjectRef::Location& location);
    void insert_free_extent(DiskObjectKind kind, std::uint32_t segment, std::uint64_t offset,
                            std::uint64_t bytes);
    void rebuild_free_extents();
    enum class PackTrim { EmptyOnly, FreeTails };
    void trim_pack_tails(std::unique_lock<std::mutex>* lock, PackTrim policy);

    struct RetiredExtent {
        DiskObjectKind kind;
        ObjectRef::Location location;
    };

    void reap_relocated_extents();
    void defrag_idle_step(std::unique_lock<std::mutex>& lock);
    [[nodiscard]] bool maintenance_ready() const;
    [[nodiscard]] bool maintenance_interrupted(std::uint64_t epoch) const;

    void reclaim_objects(std::unique_lock<std::mutex>* lock = nullptr);
    void checkpoint_object_map(std::unique_lock<std::mutex>& lock);
    void recover_index_epoch(std::unique_lock<std::mutex>* lock);
    [[nodiscard]] bool object_map_checkpoint_needed() const;

    // New objects of a spill commit, copied under the mutex for its unlocked fsync and
    // object-map append; the scheduler may drop other objects_ entries meanwhile.
    struct CommitObjects {
        std::uint64_t generation = 0;
        std::vector<std::pair<std::uint64_t, ObjectRef>> objects;
    };

    // One serialized FIFO; sequences order snapshots taken under mutex_ so a stale image
    // never overwrites a newer MANIFEST.
    struct ManifestImage {
        std::vector<std::uint8_t> bytes;
        std::uint64_t sequence = 0;
    };

    struct StartupObjectValidation {
        DiskObjectKind kind = DiskObjectKind::Main;
        bool page           = false;
        std::optional<DiskStateKind> state_kind;
    };

    struct SkippedTree {
        std::uint64_t entry_id = 0;
        std::filesystem::file_time_type mtime{};
        std::vector<std::pair<DiskObjectKind, std::uint64_t>> objects;
        bool evicting = false;
    };

    // Two-phase eviction: victims are made unavailable under mutex_, their tombstones are
    // written and the tombstone directory fsynced once with the mutex released, and only a
    // durably tombstoned victim drops its references after relocking.
    struct EvictionVictim {
        std::uint64_t entry_id = 0;
        bool skipped           = false;
        bool was_unavailable   = false;
        bool fail_injected     = false;
        bool attempted         = false;
        bool staged            = false;
        bool persisted         = false;
        std::vector<std::pair<DiskObjectKind, std::uint64_t>> objects;
    };

    struct EvictionBatch {
        std::vector<EvictionVictim> victims;
    };

    // A tombstone whose entry directory was already gone when the tombstones were scanned.
    struct DeadTombstone {
        std::uint64_t entry_id = 0;
        std::vector<std::pair<DiskObjectKind, std::uint64_t>> objects;
    };

    void io_loop();
    void restore_loop();
    void join_io_threads() noexcept;
    void stop_io_threads() noexcept;
    void enqueue(Job job, std::unique_lock<std::mutex>* lock = nullptr);
    [[nodiscard]] std::optional<Job> take_job(std::unique_lock<std::mutex>& lock);
    [[nodiscard]] std::optional<Job> take_restore_job(std::unique_lock<std::mutex>& lock);
    [[nodiscard]] KvDiskSnapshot snapshot_locked() const noexcept;
    [[nodiscard]] bool prefetch_readable_locked() const noexcept;
    [[nodiscard]] bool restore_readers_busy_locked() const noexcept;
    [[nodiscard]] bool restore_or_prefetch_busy_locked() const noexcept;
    [[nodiscard]] bool restore_cancels_idle_locked() const noexcept;
    void begin_cancel_restore_locked();
    [[nodiscard]] bool emergency_payload_busy_locked() const noexcept;
    void note_reader_claim_locked(const Job& job);
    void drop_reader_claim(const Job& job) noexcept;
    [[nodiscard]] bool restore_job_is_live(const Job& job) const noexcept;
    [[nodiscard]] bool job_matches_index(const Job& job) const noexcept;
    [[nodiscard]] bool slot_matches_index(const WindowSlot& slot) const noexcept;
    [[nodiscard]] bool page_job_is_live_restore(const Job& job) const noexcept;
    [[nodiscard]] bool slot_is_live_restore_page(const WindowSlot& slot) const noexcept;
    [[nodiscard]] bool restore_state_is_live(std::uint64_t epoch, std::uint64_t entry,
                                             PrefixReusePath reuse,
                                             std::uint32_t reuse_base) const noexcept;
    [[nodiscard]] bool restore_state_is_live(std::uint64_t epoch, std::uint64_t entry,
                                             std::uint64_t committed_generation,
                                             std::uint64_t claim_generation, PrefixReusePath reuse,
                                             std::uint32_t reuse_base) const noexcept;
    void maybe_restore_job_barrier();
    void maybe_restore_state_barrier();
    void maybe_direct_state_read_barrier();
    void process_job(const Job& job);
    void cancel_idle_locked(std::unique_lock<std::mutex>& lock);
    void register_location(std::filesystem::path location);
    void unregister_location() noexcept;
    void enqueue_spill_jobs(SpillSession& session);
    void finish_restore_state_locked(std::unique_lock<std::mutex>& lock, cudaStream_t stream);
    void start_restore_state_h2d_locked(cudaStream_t stream);
    void pump_restore_locked(std::unique_lock<std::mutex>& lock, cudaStream_t stream);
    void wait_state_arena_idle(std::unique_lock<std::mutex>& lock);
    cudaEvent_t wait_restore_copy_event(std::uint64_t epoch = 0);
    void record_copies_done_locked(cudaStream_t stream);
    void record_restore_join_locked(cudaStream_t stream);
    void bill_post_disk_h2d();
    [[nodiscard]] CommitObjects snapshot_new_objects_locked(const SpillSession& session) const;
    void fsync_new_objects(const CommitObjects& objects) const;

    [[nodiscard]] std::uint32_t window_slots() const noexcept {
        return static_cast<std::uint32_t>(window_.size());
    }

    void ensure_live_copies_event_locked();
    void retire_copies_event_locked();
    void release_copy_event(cudaEvent_t event);
    cudaEvent_t lease_copy_event_locked(std::uint64_t epoch);
    void finish_window_inflight(std::uint32_t slot, bool keep_slot) noexcept;
    void maybe_copy_lease_barrier();

    // Caller holds the mutex, except in the destructor.
    void note_drop(KvDiskDropReason reason, std::uint64_t count = 1) noexcept {
        drops_ += count;
        drop_reasons_[static_cast<std::size_t>(reason)] += count;
    }

    void maybe_wait_epoch_barrier();
    void maybe_page_read_barrier();
    void maybe_payload_take_barrier();
    void maybe_slot_assign_barrier(std::uint32_t logical_index);
    void maybe_scatter_record_barrier(std::uint32_t logical_index);
    void maybe_state_decode_stall();
    void harvest_retired_timing_locked();
    void try_harvest_copy_pair_locked(cudaEvent_t start, cudaEvent_t done, bool& timed);
    void note_live_host_load_locked(std::chrono::steady_clock::time_point started,
                                    std::chrono::steady_clock::time_point ended);
    void ensure_copies_start_locked();
    void load_restore_state_locked(std::unique_lock<std::mutex>& lock);
    void reset_window_slot_keep_host(WindowSlot& slot) noexcept;
    void open_directory();
    void acquire_lock();
    void release_lock() noexcept;
    void load_or_write_fingerprint();
    void open_pack_store();
    void persist_packset(std::uint64_t generation, std::uint64_t reserved_next_id) const;
    void load_pack_map();
    void validate_live_direct_segments() const;
    void append_pack_map(const CommitObjects& objects,
                         DiskMapRecordKind kind = DiskMapRecordKind::Put) const;
    void load_index();
    void rebuild_manifest();
    bool load_entry(std::uint64_t entry_id);
    void write_fingerprint_file() const;
    [[nodiscard]] ManifestImage manifest_image_locked() const;
    void write_manifest_image(const ManifestImage& image) const;
    void write_manifest() const;
    void write_manifest(std::unique_lock<std::mutex>& lock) const;
    void fsync_path(const std::filesystem::path& path) const;
    void fsync_dir(const std::filesystem::path& dir) const;
    void fsync_object_namespaces(std::uint64_t pack_generation) const;
    void fsync_store_dirs(std::uint64_t generation) const;
    void persist_eviction(std::unique_lock<std::mutex>& lock);
    // Startup only: drops every tombstone whose entry and objects are gone.
    void reclaim_durable_tombstones();
    [[nodiscard]] std::vector<DeadTombstone> scan_dead_tombstones() const;
    [[nodiscard]] std::vector<std::uint64_t>
    reclaimable_tombstones_locked(const std::vector<DeadTombstone>& dead) const;
    void remove_tombstones(const std::vector<std::uint64_t>& ids) const;
    void adopt_object_ids();
    void bump_next_id(std::uint64_t& next, std::uint64_t seen) const noexcept;
    [[nodiscard]] bool object_kind_conflict(DiskObjectKind kind, std::uint64_t id) const noexcept;
    [[nodiscard]] bool meta_cannot_restore(const DiskMeta& meta) const noexcept;

    // Whether every restorable entry carries an identity object (a target identity codec is
    // configured); a token-only identity stores none.
    [[nodiscard]] bool identity_required() const noexcept {
        return config_.identity_codec != nullptr;
    }

    [[nodiscard]] std::uint32_t backend_tokens_required(const DiskMeta& meta) const noexcept;
    void queue_unlink(const std::filesystem::path& path);
    [[nodiscard]] bool unlink_path(const std::filesystem::path& path);
    void
    write_entry_tombstone(std::uint64_t id,
                          const std::vector<std::pair<DiskObjectKind, std::uint64_t>>& objects);
    // Tmp write, fsync and rename of one tombstone; the caller fsyncs the directory.
    void stage_entry_tombstone(
        std::uint64_t id,
        const std::vector<std::pair<DiskObjectKind, std::uint64_t>>& objects) const;
    void clear_entry_tombstone(std::uint64_t id) const;
    void queue_tombstone_object_unlinks();
    [[nodiscard]] bool tombstone_objects_remain(
        const std::vector<std::pair<DiskObjectKind, std::uint64_t>>& objects) const;
    void adopt_tombstone_ids();
    [[nodiscard]] bool entry_is_tombstoned(std::uint64_t id) const;
    [[nodiscard]] std::filesystem::path tombstone_path(std::uint64_t id) const;
    [[nodiscard]] std::uint32_t index_entry_limit() const noexcept;
    bool flush_queued_unlinks();
    bool flush_queued_unlinks(std::unique_lock<std::mutex>& lock);

    [[nodiscard]] std::filesystem::path pack_path(const PackStore& generation, DiskObjectKind kind,
                                                  std::uint32_t segment) const;
    [[nodiscard]] std::filesystem::path pack_path(DiskObjectKind kind, std::uint32_t segment) const;
    [[nodiscard]] std::shared_ptr<PackDescriptor>
    acquire_pack_descriptor(const std::shared_ptr<PackStore>& generation, DiskObjectKind kind,
                            std::uint32_t segment, bool require_direct) const;
    [[nodiscard]] std::filesystem::path entry_dir(std::uint64_t id) const;
    // Extends the durable object-id reservation so `count` further ids can be allocated; a
    // PACKSET rewrite runs with the mutex released.
    void reserve_object_ids_locked(std::uint64_t count, std::unique_lock<std::mutex>& lock);
    // Takes the next reserved id; never performs I/O.
    [[nodiscard]] std::uint64_t allocate_object(DiskObjectKind kind, std::uint64_t bytes);
    void add_ref(std::uint64_t id);
    void add_skip_ref(std::uint64_t id);
    void add_hold(std::uint64_t id);
    void release_live_ref(std::uint64_t id);
    void release_hold(std::uint64_t id);
    void drop_ref(std::uint64_t id);
    void drop_skip_ref(std::uint64_t id);
    void unlink_unreferenced(std::uint64_t id);
    bool make_capacity(std::uint64_t needed, std::unique_lock<std::mutex>& lock);
    [[nodiscard]] bool begin_entry_eviction_locked(std::uint64_t entry_id, EvictionBatch& batch);
    [[nodiscard]] bool begin_skipped_eviction_locked(std::size_t index, EvictionBatch& batch);
    // FIFO victims until the projected unique bytes fit `available`; without one, every
    // skipped tree.
    [[nodiscard]] bool
    select_capacity_victims_locked(std::uint64_t available,
                                   const std::unordered_set<std::uint64_t>& failed,
                                   EvictionBatch& batch);
    void write_eviction_tombstones(EvictionBatch& batch) const noexcept;
    bool finish_eviction_locked(EvictionBatch& batch) noexcept;
    // Writes the batch's tombstones (releasing `lock` when given) and finishes it.
    bool run_eviction(EvictionBatch& batch, std::unique_lock<std::mutex>* lock);
    // Single-threaded startup and teardown eviction.
    bool fifo_evict_one();
    bool evict_entry(std::uint64_t entry_id);

    void pin_disk(std::uint64_t entry_id);
    void unpin_disk(std::uint64_t entry_id);
    void invalidate_ram_notes_for_disk_entry(std::uint64_t disk_id);
    [[nodiscard]] bool invalidation_evictable_locked(std::uint64_t entry_id) const noexcept;
    [[nodiscard]] bool invalidation_ready_locked() const noexcept;
    // Worker: evicts quarantined entries whose claims, restores and I/O pins have dropped.
    void evict_invalidated_locked(std::unique_lock<std::mutex>& lock);
    [[nodiscard]] IndexEntry& require(std::uint64_t entry_id);
    [[nodiscard]] const IndexEntry& require(std::uint64_t entry_id) const;

    void bump_version() noexcept { index_version_.fetch_add(1, std::memory_order_relaxed); }

    void promote_idle_spill_to_emergency();
    void promote_spill_for_reclaim_locked();
    void demote_reclaim_spill_locked();
    // RAM entry id of the installed spill session while it is neither cancelled, failed, nor
    // committed; empty when no live session is installed.
    [[nodiscard]] std::optional<std::uint64_t> live_spill_ram_locked() const noexcept;
    [[nodiscard]] bool reclaim_target_live_locked() const;
    // Worker-side pin and prepare of one RAM entry's spill; `urgent` spills a
    // reclaim target at emergency priority.
    void start_worker_spill(std::unique_lock<std::mutex>& lock, std::uint64_t ram_id, bool urgent);
    // Stops the worker's preparing spill at its next encode cancellation point when it
    // prepares `ram_id` (0: any entry); an urgent (reclaim) prepare only when `include_urgent`.
    void cancel_worker_prepare_locked(std::uint64_t ram_id, bool include_urgent) noexcept;
    void maybe_spill_encode_hold(const std::atomic<bool>* cancel) const;
    void maybe_hold_unlocked_io(DiskUnlockedIo window) const;
    bool prepare_spill(std::uint64_t ram_id, bool emergency, std::unique_lock<std::mutex>& lock);
    // Plans, encodes and installs a session whose source (RAM entry or device pages) is set;
    // false when nothing was installed. May release the mutex.
    bool install_spill_session(SpillSession session, std::unique_lock<std::mutex>& lock);
    void mark_ram_note_failed_locked(std::uint64_t ram_id);
    // Worker-side prepare of the Requested direct device spill.
    void start_device_spill(std::unique_lock<std::mutex>& lock);
    bool prepare_device_spill(DeviceSpill& pending, std::uint64_t ticket,
                              std::unique_lock<std::mutex>& lock);
    [[nodiscard]] bool device_spill_startable_locked() const noexcept;
    // Settles Durable when `entry_id` is set, otherwise with `unpublished` (Yielded or Failed).
    void settle_device_spill_locked(DeviceSpill& pending, std::uint64_t entry_id,
                                    DeviceSpillState unpublished) noexcept;
    // Resets spill_, settling the direct device spill it carried.
    void reset_spill_locked() noexcept;
    void spill_one_page(SpillSession& session, std::uint32_t pool, std::uint32_t logical,
                        std::unique_lock<std::mutex>& lock);
    void spill_page_batch(SpillSession& session, std::span<const Job> jobs,
                          std::unique_lock<std::mutex>& lock);
    void commit_spill(SpillSession& session, std::unique_lock<std::mutex>& lock);
    PreparedPublication prepare_publication(const SpillSession& session);
    void install_committed_entry(SpillSession& session, PreparedPublication& publication,
                                 std::unique_lock<std::mutex>& lock, bool mark_durable = true,
                                 bool retain_replaced = false);
    void release_spill_pins(SpillSession& session, bool mark_failed);
    // Releases the session's pins and draft objects under the held mutex; it never unlocks,
    // so the caller resets spill_ before flushing the unlinks it queued.
    void drop_spill(SpillSession& session) noexcept;
    [[nodiscard]] bool restore_window_busy_locked(std::uint64_t entry_id) const;
    // drop_spill + spill_.reset() in one critical section, then the unlink flush.
    void discard_spill(std::unique_lock<std::mutex>& lock);
    // Worker failure path for the session of spill epoch `epoch`, if it is still installed.
    void reset_failed_spill(std::uint64_t epoch, std::unique_lock<std::mutex>& lock);
    void purge_spill_jobs(std::uint64_t epoch);
    [[nodiscard]] bool draft_ready(const SpillSession& session) const;
    void record_uncertainty(std::uint64_t entry_id, const std::vector<std::uint64_t>& ids);
    void reclaim_orphan_objects();
    void write_new_object(DiskObjectKind kind, std::uint64_t id, const void* data,
                          std::uint64_t bytes, std::unique_lock<std::mutex>* lock);
    void write_new_object_parts(DiskObjectKind kind, std::uint64_t id,
                                std::span<const std::pair<const void*, std::uint64_t>> parts,
                                std::uint64_t bytes, std::unique_lock<std::mutex>* lock);
    [[nodiscard]] std::size_t take_test_partial_pwritev_bytes() noexcept;
    void maybe_test_fault(DiskFaultPoint point) const;
    // Empty when `cancel` is raised between compression chunks.
    [[nodiscard]] std::optional<EncodedStateBlob>
    encode_state_blob(DiskStateKind kind, const void* a, std::size_t na, const void* b,
                      std::size_t nb, const std::atomic<bool>* cancel) const;
    std::uint64_t write_state_blob(const EncodedStateBlob& blob,
                                   std::unique_lock<std::mutex>& lock);
    void persist_checkpoints(SpillSession& session, std::unique_lock<std::mutex>& lock);
    void write_meta_bin(std::uint64_t entry_id, const DiskMeta& meta, bool* renamed = nullptr);
    [[nodiscard]] bool idle_rewrite_of(std::uint64_t entry_id) const noexcept;
    [[nodiscard]] bool spill_source_quarantined(const SpillSession& session) const noexcept;
    [[nodiscard]] bool should_abandon_commit(const SpillSession& session) const noexcept;
    void maybe_payload_io_stall(DiskUnlockedIo window) const;
    void finish_payload_io(std::unique_lock<std::mutex>& lock);
    void close_restore_session_locked();
    void try_close_restore_session_locked();
    void discard_prefetch_queue();
    void purge_prefetch_of(std::uint64_t entry_id);
    void publish_page_job_failure(const Job& job);

    void bump_durable_generation() noexcept { ++durable_generation_; }

    // Moves an entry to the most recently used end of the capacity-eviction order (fifo_):
    // a republished extension or refresh, or a consumed restore, is the chat still in use.
    void touch_eviction_order_locked(std::uint64_t entry_id) noexcept;

    std::uint32_t share_pages(SpeculativeBackend backend, bool main,
                              std::uint32_t share_tokens) const;

    bool read_object(DiskObjectKind kind, std::uint64_t id, void* dst, std::uint64_t bytes);
    bool read_page_payload(DiskObjectKind kind, std::uint64_t id, void* io, void* dst,
                           std::size_t payload);
    bool decode_state(std::uint64_t id, DiskStateKind expected, void* dst, std::size_t bytes);

    struct StateDecodeJob {
        std::uint64_t id   = 0;
        DiskStateKind kind = DiskStateKind::TailHidden;
        void* dst          = nullptr;
        std::size_t bytes  = 0;
        bool ok            = true;
        void* dst2         = nullptr;
        std::size_t bytes2 = 0;
    };

    struct CheckpointDecodePlan {
        std::vector<StateDecodeJob> jobs;
        // A stored object shared by several images decodes once and is copied to the others.
        std::vector<HostCopy> duplicates;
        std::vector<cudaEvent_t> writable;
    };

    bool decode_state_parts(std::uint64_t id, DiskStateKind expected, void* dst, std::size_t bytes,
                            void* dst2, std::size_t bytes2, std::uint32_t read_workers = 1);
    bool decode_state_parallel(std::vector<StateDecodeJob>& jobs);
    [[nodiscard]] static bool enqueue_unique_decode(CheckpointDecodePlan& plan, std::uint64_t id,
                                                    DiskStateKind kind, void* first,
                                                    std::size_t first_bytes, void* second = nullptr,
                                                    std::size_t second_bytes = 0);
    [[nodiscard]] bool
    collect_checkpoint_decode_jobs(const DiskMeta& meta,
                                   std::span<const DiskCheckpointImageTarget> images,
                                   CheckpointDecodePlan& plan) const;
    [[nodiscard]] bool
    prepare_checkpoint_decode(std::span<const DiskCheckpointImageTarget> images,
                              CheckpointDecodePlan& plan, std::uint64_t epoch, std::uint64_t entry,
                              std::uint64_t committed_generation, std::uint64_t claim_generation,
                              PrefixReusePath reuse, std::uint32_t reuse_base, bool check_live);
    [[nodiscard]] bool
    finish_checkpoint_decode(CheckpointDecodePlan& plan, std::uint64_t epoch, std::uint64_t entry,
                             std::uint64_t committed_generation, std::uint64_t claim_generation,
                             PrefixReusePath reuse, std::uint32_t reuse_base, bool check_live);

    void fill_window_slot(std::uint32_t slot, DiskObjectKind kind, std::uint64_t object_id,
                          std::uint32_t pool, std::uint32_t logical);
    void reclaim_completed_h2d_slots();
    void wait_h2d_slots_locked();
    void h2d_ready_slots(cudaStream_t stream);
    void finish_restore_state();

    DiskOpenConfig config_;
    static constexpr std::uint64_t kPackSegmentBytes = 1ULL << 30;
    std::uint64_t index_epoch_                       = 1;
    std::shared_ptr<PackStore> pack_store_;
    bool packset_publication_pending_sync_          = false;
    bool map_checkpoint_publishing_                 = false;
    std::uint64_t map_checkpoint_failed_generation_ = 0;
    mutable std::mutex map_io_mutex_;
    // A failed journal rollback freezes writes until reopen; both possible locations stay owned.
    mutable std::atomic<bool> map_writes_failed_{false};
    std::optional<RetiredExtent> uncertain_relocation_;
    std::list<RetiredExtent> retired_extents_;
    bool cache_idle_                            = false;
    bool defrag_active_                         = false;
    std::uint64_t defrag_cancel_epoch_          = 0;
    std::uint64_t maintenance_done_generation_  = 0;
    std::uint64_t defrag_candidates_generation_ = 0;

    struct DefragCandidate {
        DiskObjectKind kind;
        std::uint32_t segment;
        std::uint64_t offset;
        std::uint64_t id;
    };

    std::vector<DefragCandidate> defrag_candidates_;
    UninitializedBytes defrag_buffer_;
    std::chrono::steady_clock::time_point maintenance_due_{};
    mutable std::atomic<std::uint64_t> map_log_bytes_{0};
    std::uint32_t eviction_rounds_in_flight_   = 0;
    std::uint64_t object_id_reservation_limit_ = 1;
    std::array<std::uint32_t, 5> pack_active_segment_{};
    std::array<std::uint64_t, 5> pack_active_tail_{};
    std::array<FreeExtentIndex, 5> free_extents_;
    std::array<std::map<std::uint32_t, PackSegment>, 5> pack_segments_;
    std::array<std::uint32_t, 5> pack_last_segment_{};
    std::uint64_t pack_storage_bytes_                       = 0;
    std::uint64_t pending_reclaim_head_                     = 0;
    std::size_t pending_reclaim_count_                      = 0;
    bool reclaiming_objects_                                = false;
    int lock_fd_                                            = -1;
    void* restore_window_allocation_                        = nullptr;
    void* restore_window_mem_                               = nullptr;
    std::size_t restore_window_bytes_                       = 0;
    std::size_t restore_window_stride_                      = 0;
    void* page_staging_                                     = nullptr;
    std::size_t page_staging_bytes_                         = 0;
    std::size_t page_staging_stride_                        = 0;
    cudaStream_t page_scatter_stream_                       = nullptr;
    void (*before_restore_completion_)(void*, cudaStream_t) = nullptr;
    void* before_restore_completion_context_                = nullptr;
    bool hold_state_completion_                             = false;
    cudaStream_t scatter_test_gate_stream_                  = nullptr;
    cudaEvent_t scatter_test_gate_                          = nullptr;
    PagedKVScatterPlane* text_scatter_planes_               = nullptr;
    std::size_t text_scatter_plane_count_                   = 0;
    std::size_t text_scatter_max_plane_bytes_               = 0;
    std::size_t text_scatter_page_bytes_                    = 0;
    PagedKVScatterPlane* backend_scatter_planes_            = nullptr;
    std::size_t backend_scatter_plane_count_                = 0;
    std::size_t backend_scatter_max_plane_bytes_            = 0;
    std::size_t backend_scatter_page_bytes_                 = 0;

    struct ImmediateStateSlices {
        std::span<std::uint8_t> gdn_conv;
        std::span<std::uint8_t> gdn_rec;
        std::span<std::uint8_t> hidden;
        std::span<std::uint8_t> cyclic;
        std::span<std::uint8_t> rewrite_gdn_conv;
        std::span<std::uint8_t> rewrite_gdn_rec;
        std::span<std::uint8_t> rewrite_hidden;
        std::span<std::uint8_t> rewrite_cyclic;
    };

    void* restore_state_allocation_        = nullptr;
    void* restore_state_mem_               = nullptr;
    std::size_t restore_state_arena_bytes_ = 0;
    ImmediateStateSlices restore_state_capacity_{};
    ImmediateStateSlices restore_state_slices_{};
    cudaEvent_t state_arena_idle_  = nullptr;
    bool state_arena_h2d_pending_  = false;
    cudaStream_t state_h2d_stream_ = nullptr;

    std::atomic<bool> fail_publication_allocation_{false};
    void (*publication_install_hook_)(bool) noexcept = nullptr;
    EntryIndex entries_;
    std::vector<std::uint64_t> fifo_;
    std::unordered_map<std::uint64_t, ObjectRef> objects_;
    std::unordered_map<std::uint64_t, StartupObjectValidation> startup_validated_objects_;
    bool startup_loading_index_ = false;
    inline static std::atomic<void (*)(int)> startup_allocation_hook_{nullptr};
    std::vector<SkippedTree> skipped_;
    std::unordered_map<std::uint64_t, RamNote> ram_notes_;
    std::uint64_t unique_bytes_     = 0;
    std::uint64_t next_object_id_   = 1;
    std::uint64_t next_entry_id_    = 1;
    std::uint64_t next_spill_epoch_ = 1;
    std::atomic<std::uint64_t> index_version_{1};
    std::uint64_t captures_  = 0;
    std::uint64_t restores_  = 0;
    std::uint64_t evictions_ = 0;
    std::uint64_t drops_     = 0;
    std::array<std::uint64_t, kKvDiskDropReasonCount> drop_reasons_{};
    std::uint64_t exact_comparisons_  = 0;
    std::uint64_t durable_generation_ = 1;
    double save_seconds_              = 0;
    double load_seconds_              = 0;
    double pending_save_seconds_      = 0;
    double pending_h2d_seconds_       = 0;
    std::optional<std::chrono::steady_clock::time_point> load_host_start_;
    std::optional<std::chrono::steady_clock::time_point> load_host_end_;
    std::optional<std::uint64_t> test_free_bytes_override_;
    std::atomic<std::size_t> test_partial_pwritev_bytes_{0};
    mutable std::atomic<DiskFaultPoint> test_fault_point_{DiskFaultPoint::None};
    mutable std::atomic<DiskFaultPoint> test_next_fault_point_{DiskFaultPoint::None};

    mutable std::mutex mutex_;
    mutable std::uint64_t snapshot_sequence_ = 0; // guarded by mutex_
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    // CUDA device of the constructing thread; I/O and restore threads bind it before issuing
    // copies or event operations.
    int cuda_device_ = 0;
    std::thread io_thread_;
    std::vector<std::thread> restore_threads_{};
    std::uint32_t restore_io_threads_ = 1;
    bool stopping_                    = false;
    std::deque<Job> restore_q_;
    std::deque<Job> emergency_q_;
    std::deque<Job> idle_q_;
    std::deque<Job> prefetch_q_;

    struct ReaderClaim {
        std::uint64_t disk_entry_id        = 0;
        std::uint64_t restore_epoch        = 0;
        std::uint64_t claim_generation     = 0;
        std::uint64_t committed_generation = 0;
        std::uint32_t pool                 = 0;
        std::uint32_t logical_index        = 0;
    };

    std::vector<ReaderClaim> reader_claims_{};

    // One executor performs a single RAM claim/eviction/emergency scope at a time.
    std::uint64_t idle_cancel_ram_  = 0;
    bool idle_pinning_              = false;
    std::uint64_t idle_pinning_ram_ = 0;
    bool idle_pinning_urgent_       = false;
    // Disk entry the worker's preparing spill extends, refreshes or branches from (0: none).
    std::uint64_t idle_pinning_ticket_ = 0;
    // A blocking emergency spill waits for the worker's prepare; no new idle prepare starts.
    bool emergency_waiting_ = false;
    // Raised under mutex_ for the worker's preparing spill; its unlocked encode polls it.
    std::atomic<bool> worker_prepare_cancelled_{false};
    // The last Pending reclaim waits for retired RAM blocks still pinned by a spill.
    bool reclaim_waits_retired_ = false;
    // The last Pending reclaim waits for retired RAM blocks whose copy fences are in flight.
    bool reclaim_waits_fence_ = false;
    // The last Pending reclaim waits for this RAM victim's capture copy to land.
    std::uint64_t reclaim_waits_copy_ram_ = 0;
    // Quarantined entries whose physical eviction waits for their pins to drop.
    std::vector<std::uint64_t> pending_invalidations_;
    bool emergency_preparing_ = false;
    // RAM entry a non-blocking reclaim waits on; the worker spills it at
    // emergency priority. Cleared by any commit, or when its spill cannot start.
    std::uint64_t reclaim_ram_       = 0;
    bool idle_cancel_all_            = false;
    std::uint64_t idle_cancel_epoch_ = 0;
    std::optional<SpillSession> spill_;
    std::unordered_map<std::uint64_t, DeviceSpill> device_spills_;
    // Ticket of the direct device spill that is not Settled (0: none).
    std::uint64_t device_pending_     = 0;
    std::uint64_t next_device_ticket_ = 1;
    // The worker's prepare (idle_pinning_) is a direct device spill: only its own ticket's end,
    // invalidation of its source entry, or shutdown cancels it.
    bool worker_prepare_device_ = false;
    std::unique_ptr<DeviceSpillTransport> device_transport_;
    std::optional<DiskRestoreTarget> restore_target_;
    std::uint64_t restore_entry_id_ = 0;
    bool restore_failed_            = false;
    std::exception_ptr restore_worker_error_;
    bool restore_kv_done_               = false;
    bool restore_state_done_            = false;
    std::uint32_t restore_next_main_    = 0;
    std::uint32_t restore_next_backend_ = 0;
    std::uint32_t restore_h2d_main_     = 0;
    std::uint32_t restore_h2d_backend_  = 0;
    std::vector<WindowSlot> window_{};
    cudaEvent_t copies_start_          = nullptr;
    cudaEvent_t copies_done_           = nullptr;
    std::uint64_t copies_record_epoch_ = 0;
    std::uint32_t copies_done_waiters_ = 0;
    std::uint32_t copies_ticket_refs_  = 0;

    struct RetiredCopyEvent {
        cudaEvent_t event         = nullptr;
        cudaEvent_t start         = nullptr;
        std::uint64_t epoch       = 0;
        std::uint32_t waiters     = 0;
        std::uint32_t ticket_refs = 0;
        bool timed                = false;
    };

    std::vector<RetiredCopyEvent> retired_copy_events_;
    bool copies_timed_                    = false;
    bool copies_join_recorded_            = false;
    bool h2d_billed_                      = false;
    bool restore_active_                  = false;
    bool restore_state_loaded_            = false;
    bool restore_use_context_head_        = false;
    bool restore_unpack_rewrite_          = true;
    std::uint64_t restore_epoch_          = 1;
    std::uint64_t wait_ticket_epoch_      = 0;
    std::uint32_t window_inflight_        = 0;
    std::uint32_t payload_io_inflight_    = 0;
    std::uint32_t restore_state_inflight_ = 0;
    std::atomic<int> payload_io_stall_ms_{0};
    mutable std::atomic<bool> payload_io_entered_{false};
    std::atomic<bool> manifest_io_held_{false};
    mutable std::atomic<bool> manifest_io_entered_{false};
    // Serializes MANIFEST writers (worker commits, scheduler invalidations).
    mutable std::mutex manifest_mutex_;
    mutable std::uint64_t manifest_sequence_         = 0; // guarded by mutex_
    mutable std::uint64_t manifest_written_sequence_ = 0; // guarded by manifest_mutex_
    std::array<std::atomic<bool>, static_cast<std::size_t>(DiskUnlockedIo::Count)>
        unlocked_io_held_{};
    mutable std::array<std::atomic<bool>, static_cast<std::size_t>(DiskUnlockedIo::Count)>
        unlocked_io_entered_{};
    std::atomic<bool> spill_encode_held_{false};
    mutable std::atomic<bool> spill_encode_entered_{false};
    mutable std::atomic<bool> spill_encode_cancelled_{false};
    std::atomic<bool> restore_job_barrier_armed_{false};
    std::atomic<bool> fail_restore_job_{false};
    std::atomic<bool> fail_restore_state_invariant_{false};
    bool fail_ram_note_allocation_      = false;
    bool fail_idle_snapshot_allocation_ = false;
    int fail_prefetch_enqueue_after_    = -1;
    inline static std::atomic<bool> fail_next_restore_setup_allocation_{false};
    inline static std::atomic<bool> fail_next_plan_metadata_allocation_{false};
    inline static std::atomic<bool> fail_next_restore_event_allocation_{false};
    inline static std::atomic<bool> fail_next_load_host_allocation_{false};

    std::atomic<bool> restore_job_dequeued_{false};
    std::atomic<bool> restore_job_continue_{true};
    std::atomic<bool> restore_state_barrier_armed_{false};
    std::atomic<bool> restore_state_entered_{false};
    std::atomic<bool> restore_state_continue_{true};
    std::atomic<bool> copy_lease_barrier_armed_{false};
    std::atomic<bool> copy_event_leased_{false};
    std::atomic<bool> copy_lease_continue_{true};
    std::atomic<bool> wait_epoch_barrier_armed_{false};
    std::atomic<bool> wait_epoch_latched_{false};
    std::atomic<bool> wait_epoch_continue_{true};
    std::atomic<bool> page_read_barrier_armed_{false};
    std::atomic<bool> page_read_entered_{false};
    std::atomic<bool> page_read_continue_{true};
    mutable std::atomic<int> page_read_count_{0};
    mutable std::atomic<std::uint64_t> restore_loop_idle_spins_{0};
    std::atomic<bool> payload_take_barrier_armed_{false};
    std::atomic<bool> payload_take_entered_{false};
    std::atomic<bool> payload_take_continue_{true};
    std::atomic<bool> slot_assign_barrier_armed_{false};
    std::atomic<bool> slot_assign_entered_{false};
    std::atomic<bool> slot_assign_continue_{true};
    std::atomic<bool> scatter_record_barrier_armed_{false};
    std::atomic<bool> scatter_record_entered_{false};
    std::atomic<bool> waiting_reader_drain_{false};
    std::atomic<bool> waiting_h2d_drain_{false};
    std::atomic<bool> scatter_record_continue_{true};
    std::atomic<std::uint32_t> scatter_record_logical_{0};
    std::atomic<bool> fail_after_payload_take_{false};
    std::atomic<bool> fail_page_batch_allocation_{false};
    std::atomic<std::size_t> failed_page_batch_size_{0};
    std::atomic<std::uint64_t> prefetch_preempted_idle_{0};
    cudaEvent_t last_wait_copy_event_ = nullptr;
    std::uint32_t timing_harvests_    = 0;
    std::atomic<int> state_decode_stall_ms_{0};
    mutable std::atomic<int> state_decode_count_{0};
    std::atomic<bool> fail_next_page_read_{false};
    std::atomic<bool> fail_next_restore_state_setup_{false};
    std::atomic<bool> fail_after_checkpoint_prepare_start_{false};
    std::atomic<bool> checkpoint_prepare_barrier_armed_{false};
    std::atomic<bool> checkpoint_prepare_barrier_entered_{false};
    std::atomic<bool> checkpoint_prepare_barrier_continue_{true};
    std::atomic<bool> fail_after_state_h2d_enqueue_{false};
    std::atomic<bool> direct_state_read_barrier_armed_{false};
    std::atomic<bool> direct_state_read_entered_{false};
    std::atomic<bool> direct_state_read_continue_{true};
    std::atomic<bool> fail_next_wait_copies_{false};
    std::vector<std::filesystem::path> pending_unlinks_;
    std::atomic<bool> meta_renamed_{false};
    std::atomic<bool> objects_dir_fsynced_{false};
    bool restore_checkpoints_loaded_ = false;
    bool idle_requested_             = false;
    bool crash_before_meta_          = false;
    bool stall_after_meta_rename_    = false;
    bool fail_after_meta_rename_     = false;
    bool fail_rollback_meta_         = false;
    bool fail_after_rollback_rename_ = false;
    bool fail_tombstone_             = false;
    mutable bool fail_object_write_  = false;
    bool fail_object_unlink_         = false;
    bool fail_entry_unlink_          = false;
    bool fail_prepare_spill_         = false;
    int fail_spill_enqueue_after_    = -1;
    void (*before_branch_refs_)()    = nullptr;
    std::atomic<bool> force_zstd_fail_{false};
    std::filesystem::path canonical_location_;
    std::vector<std::uint64_t> branch_shared_ids_;
};

DiskFingerprint make_disk_fingerprint(std::string model_id, std::string weights_id,
                                      std::string artifact_tensor_identity, KvCacheStorage kv_cache,
                                      SpeculativeBackend speculative, const PagedKVPool& text,
                                      const PagedKVPool* backend,
                                      const LinearAttentionStatePool* gdn,
                                      const CyclicKVCache* cyclic,
                                      DiskAttentionProfile attention = {});

} // namespace ninfer::runtime::kv_tiers
