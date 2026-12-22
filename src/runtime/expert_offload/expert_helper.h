#pragma once

#include "core/expert_mailbox.h"
#include "runtime/expert_offload/expert_bank_check.h"
#include "runtime/expert_offload/expert_helper_placement.h"
#include "runtime/expert_offload/expert_directory.h"
#include "runtime/expert_offload/expert_side_table.h"
#include "runtime/expert_offload/helper_round_split.h"
#include "runtime/expert_offload/round_timing.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::runtime::expert_offload {
struct ExpertOffloadModel;
struct ExpertSlotPlan;
struct IqHelperBank;

// Qualification receipt for the HIP stream edges and executed records of one live DMA packet.
struct PrefillDmaTrace {
    std::uint64_t round;
    ExpertPrefillShape shape;
    std::uint32_t slot;
    std::optional<std::uint64_t> waits_for_export;
    const void* compute_stream;
    const void* response_stream;
    const HipEvent* computed_event;
    const HipEvent* exported_event;
    bool mixed;
    bool prior_export_pending;
    // Settled Work tickets carry sorted, distinct layer-local IDs, possibly empty.
    std::vector<std::int32_t> executed_records;
};

// Borrowed operands and BF16 result of a settled A8 mailbox packet, in compact-column order.
struct JoinedA8Packet {
    std::uint32_t extent = 0; // Uncompacted round width selecting the helper item profile.
    std::span<const std::int8_t> codes;
    std::span<const float> scales;
    std::span<const std::int32_t> ids;
    std::span<const float> weights;
    std::span<const ExpertDecodeResult> partial;
};

struct ExpertHelperMemory {
    std::size_t free_at_start_bytes = 0, reserve_bytes = 0;
    std::size_t record_bytes = 0, nonrecord_device_bytes = 0;
    // Of the non-record bytes, the prefill workspace and planes on the helper.
    std::size_t prefill_device_bytes = 0;
    std::size_t cuda_device_bytes = 0, mailbox_host_bytes = 0;
    // The bank's records; for the MoE family also by codec (NVFP4, F3), zero for another family.
    std::size_t records = 0;
    std::array<std::int32_t, 2> record_counts{};
};

// The 5090 panels of one decode ring's packets, all for the ring's packet capacity C and the
// model family's mailbox geometry g (expert_mailbox_geometry): an unsplit round uses the primary
// ring's, the halves of a pipelined round one ring each (first half on the primary ring). Compact
// VRAM sources: the target's partition Op writes compact_*, then core owns the guarded mapped
// copy; the BF16 remote partial feeds the join. The IQ pair uses the mapped slots directly:
// only mailbox, compact_map and compact_count are present.
struct ExpertRoundPanels {
    ExpertMailboxView mailbox;
    // U32[experts / 32] (16 MoE, 6 IQ): the layer's routed local set of this ring's packet that the
    // partition Op writes and the local experts Op reads (stream ordered per layer and half); for
    // MoE P union T union the resident mirrors.
    std::uint32_t* routed_local;
    // MoE only (null otherwise): whole-round FP32 [2560, C] sums in token order. The split ring
    // reads its slice from the primary ring's panel instead, so its own local_partial is null.
    float* local_partial;
    // BF16 [g.result_bytes / 2, C].
    ExpertDecodeResult* remote_partial;
    // The packet's activation plane [kExpertActivationBytes, C]: BF16 [2560, C] (MoE) or int8 codes
    // [5120, C] (IQ); compact_scales the FP32 scale plane [g.scale_bytes / 4, C], null without one.
    void* compact_x;
    float* compact_scales;
    // I32 and FP32 [g.routes, C].
    std::int32_t* compact_ids;
    float* compact_weights;
    std::int32_t* compact_map;
    std::uint32_t* compact_count;
    // Pipelined halves only (null without a split ring). The MoE hyper-connection write scales
    // FP32 [4,C], which the half's deferred join reads after the other half's mixer has rewritten
    // the shared ones, and the half's round inputs copied out of the round's ingress into
    // 16-byte-aligned storage (the QSA and route Ops require aligned bases; rope requires
    // axis-major [C_h,3] positions): lanes, valid columns and PLE snapshot slots I32 [12], slots
    // I32 [C], QSA positions I32 [3C] and rope positions I32 [3C].
    float* write_scale;
    std::int32_t* lanes;
    std::int32_t* valid_columns;
    std::int32_t* ple_snapshot_slots;
    std::int32_t* slots;
    std::int32_t* qsa_positions;
    std::int32_t* rope_positions;
};

struct ExpertHelperCudaView {
    // Indexed by ExpertDecodeRing; the split ring's panels exist only with HelperPipeline::Enabled
    // and at least one pipelined round shape.
    std::array<ExpertRoundPanels, 2> rounds;
    // Pipelined round routes: I32 ids [10,C], FP32 weights [10,C], and FP32 shared scale [C]
    // (null without a split ring). Each half writes its aligned slices in place; misaligned
    // slices use aligned scratch and copy back. B admits the whole round's routed set once per
    // layer and runs the combined local experts over both halves (the target Forward's MoE).
    std::int32_t* round_ids;
    float* round_weights;
    float* round_shared_scale;
    // I32 [kExpertSideClasses]: the startup side table's words (ExpertSideTable::words), written
    // once before any graph is captured; each round's partitions read the word of its class.
    const std::int32_t* mirror_sides;
    // Prefill link panels, all for `prefill_tokens` columns and the geometry's A8 prefill form:
    // the sub-chunk's activation codes [g.prefill_a8.activation_bytes, T] and scales
    // [g.prefill_a8.scale_bytes / 4, T] (A8 only), its helper route planes [g.routes, T], the
    // landing buffer of the helper's BF16 partial [g.result_bytes / 2, T] and, for the MoE family
    // only (null otherwise), two rings (indexed by request parity) of the FP32 local partial and
    // the hyper-connection write scales a deferred join still needs.
    std::uint32_t prefill_tokens;
    std::uint8_t* prefill_codes;
    float* prefill_scales;
    std::int32_t* prefill_ids;
    float* prefill_weights;
    std::uint16_t* prefill_remote;
    std::array<float*, kExpertPrefillRing> prefill_partial;
    std::array<float*, kExpertPrefillRing> prefill_write_scale;
};

inline constexpr std::uint32_t kHelperPrefillMaxTokens = 4096;

// A helper's share of the placement: Hot holds H, the bank of the hot or only helper; Cold holds
// the second helper's bank (ExpertHelperPlacement::cold).
enum class ExpertHelperRole : std::uint8_t { Hot, Cold };

// The IQ pair writes and reads the mapped slots directly, retaining only map/count in VRAM.
enum class ExpertDecodeStorage : std::uint8_t { Staged, Direct };

// Poll checks the HIP event without waiting. Wait sleeps between checks and is used by
// diagnostics and helper teardown. If an abandoned readback is still in flight at teardown,
// Wait uses the readback's original deadline rather than starting a new timeout.
// Both throw on a HIP error or if the copy is still unfinished when checked at or after its
// deadline.
enum class MirrorReadback : std::uint8_t { Poll, Wait };

// One helper bank of the Program's immutable placement and one serialized round owner, for the
// expert family of the model it is constructed with (expert_model.h): its mailbox geometry, its
// helper Op (ops::moe_helper_experts for MoE, ops::iq_clamped_experts_helper for IQ) and its
// record layout. Mirrors and pipelined rounds serve the MoE family only; adaptive residency serves
// both families.
// Construct the link before Forward captures its graphs; the addresses are final, but the graphs
// cannot run yet. Construction allocates the HIP scratch, captures and uploads its per-shape graphs
// and executes every helper kernel once without work, so the helper can measure non-record use,
// runtime first-execution allocations included, before planning; construction and place throw
// HipError when free VRAM shows that another process released device memory during that
// measurement. The first completed prefill round and each wider decode round log the helper's
// free VRAM. ExpertHelperSet plans the placement from every helper's bank_budget and hands it to
// place, which allocates this helper's bank (the tier of its role) and publishes eligibility. The
// Program streams records, then finish_upload and begin_service license execution. round_width is
// the startup-fixed packed columns per request of the widest round, in [1, kExpertRoundMaxWidth]:
// the target's verification chain width of its configured draft ceiling, or 1 without
// speculation. CUDA/HIP stream owners outlive it; `model` is read only during the calls that take
// it. Destruction cancels/joins before destroying graphs
// or any GPU storage. Internal activation is startup-only; flag-off construction never calls this
// class. The helper owns the round-split policy (round_split), fixed at construction, so the CUDA
// graphs Forward captures before placement and the HIP graph a round launches always agree on it.
// Construction also uploads `sides`, the side of mirrored routes per round shape class
// (ExpertHelperCudaView::mirror_sides), which never changes afterwards.
class ExpertHelper {
public:
    // prefill_tokens is the widest prefill sub-chunk, in [49, kHelperPrefillMaxTokens] (MoE) or
    // [1, kHelperPrefillMaxTokens] (IQ). An IQ model requires HelperPipeline::Disabled and a
    // default side table (std::invalid_argument otherwise). Construction measures
    // the helper's non-record device memory; with adaptive residency it also measures what
    // registering host memory with HIP costs in helper VRAM (the RAM pool's registration,
    // ExpertHelperSet::register_ram_pool).
    ExpertHelper(const ExpertOffloadModel& model, std::string_view pci, ExpertHelperRole role,
                 std::int32_t lanes, std::int32_t round_width, std::uint32_t prefill_tokens,
                 HelperPipeline pipeline, const ExpertSideTable& sides,
                 ExpertResidencyMode residency, ExpertDecodeStorage decode, void* cuda_stream);
    [[nodiscard]] ExpertHelperRole role() const noexcept;
    [[nodiscard]] std::string_view pci() const noexcept;
    // This helper's bank budget for planning, with registration_bytes of helper VRAM held for
    // the RAM pool's registration: the free VRAM at construction less foreign use and that
    // registration, at most the device's total VRAM less a fixed 768 MiB (one allocation larger
    // fails on the R9700) above the non-record reserve. nullopt when the free VRAM does not cover
    // the reserve, the foreign use and the registration.
    [[nodiscard]] std::optional<ExpertBankBudget> bank_budget(std::size_t registration_bytes) const;
    // Static pair on distinct devices, before bank allocation: account for the registered
    // upload pool and other observed VRAM use. Independent budgets must not be combined for
    // SharedDeviceTest: both measurements would include the same free memory.
    [[nodiscard]] std::optional<ExpertBankBudget> bank_budget_after_upload_registration() const;
    // Helper VRAM the registration of a RAM pool of `pool_bytes` (its records plus the slack) in
    // `chunks` registrations takes, from the probe construction ran with adaptive residency; 0
    // with static residency.
    [[nodiscard]] std::size_t registration_bytes(std::size_t pool_bytes, std::size_t chunks) const;
    // The helper device's free VRAM now; binds the device. ExpertHelperSet samples it around
    // another helper's startup steps.
    [[nodiscard]] std::size_t free_device_bytes() const;
    // Records `bytes` of this device's VRAM that another helper instance's startup step took on
    // the same device since this helper's construction began; its measured use and bank budget
    // exclude it.
    void add_foreign_use(std::size_t bytes) noexcept;
    // Records `bytes` of this device's VRAM that host registrations made in another helper's
    // startup step (that helper's mailbox and mirror staging, or the set's shared ranges) took on
    // this distinct device: page tables of a mapping every device holds. It stays this helper's
    // own use, so its placement check charges it to the reserve; the figure is only reported.
    void add_registration_use(std::size_t bytes) noexcept;
    // Makes the helper's device current for a caller's own HIP call.
    void bind_device() const;
    // The helper's device, for registrations that map host memory on every helper device.
    [[nodiscard]] const HipDevice& device() const noexcept;
    // The startup alias nonce (qualify_expert_host_alias) of `alias`, this device's alias of the
    // registered `host` range, on the helper's execution stream.
    void qualify_host_alias(std::span<std::byte> host, const void* alias);
    // Called once, after capture and before uploading any records, with this helper's bank:
    // owned[i] names each physical slot (durable or mirror, layer-major mask with
    // expert_record_count entries). Allocates the bank, uploads and verifies its record table
    // (and MoE matrix scales), and reserves registration_reserve_bytes for
    // charge_host_registration. The x4 copy stream and its record of pinned staging exist when the
    // bank's F3 records can be mirrored (MoE: primary_flex_slots != 0) or with adaptive residency;
    // primary_flex_slots is 0 for another family. upload_source is the host region every
    // upload_record span lies in (the record pass's read slots, upload_fences of them); the caller
    // has registered it with HIP before this call and keeps it registered until finish_upload or
    // release_upload, so the helper's memory measurement includes the registration. Static IQ
    // placement can enable bulk readback with at least 4096 bytes of shared HIP-registered
    // `iq_readback_staging`; the borrowed staging is used to warm the stream before measurement.
    void place(const ExpertOffloadModel& model, const std::vector<bool>& owned,
               std::size_t primary_flex_slots, std::size_t registration_reserve_bytes,
               std::span<std::byte> upload_source, std::size_t upload_fences,
               std::span<std::byte> iq_readback_staging = {}, std::size_t iq_spare_bytes = 0,
               const std::vector<bool>* iq_durable = nullptr);
    // Destruction calls settle_for_teardown and retains every resource of the helper until
    // process exit when it fails.
    ~ExpertHelper();
    // Teardown join: cancels and drains the mailbox and waits for the mirror readback and every
    // queued x4 copy until their deadlines. False when a runtime join failed or a copy failed or
    // expired: the helper's storage and every host range its copies use must then be retained.
    // Never throws; repeated calls are harmless.
    [[nodiscard]] bool settle_for_teardown() noexcept;
    ExpertHelper(const ExpertHelper&)            = delete;
    ExpertHelper& operator=(const ExpertHelper&) = delete;
    // Columns of the widest second half among the round shapes (batch in [1, lanes], width in
    // [1, round_width]) the policy pipelines: the split ring's capacity, 0 when none qualifies.
    [[nodiscard]] static std::uint32_t split_capacity(HelperPipeline pipeline, std::int32_t lanes,
                                                      std::int32_t round_width);
    // Packed columns of the widest round: lanes * round_width. Throws std::invalid_argument for
    // lanes outside [1, kMaximumConcurrency] or width outside [1, kExpertRoundMaxWidth]. MoE's
    // side table and split rounds are limited separately to kExpertRoundMaxRows.
    [[nodiscard]] static std::uint32_t round_capacity(std::int32_t lanes, std::int32_t round_width);
    // The R9700 device address of every record's bank slot, layer-major [expert_record_count], 0
    // for a record the startup placement does not give this helper: for the hot MoE helper, the H
    // slots of the residency directory. Requires place.
    [[nodiscard]] std::vector<std::uint64_t> bank_addresses() const;
    // Qualification only: the bank table the rounds read (MoE: address | codec; IQ: address; 0 for
    // a record outside the bank), layer-major [expert_record_count], copied after the execution
    // stream's queued work.
    [[nodiscard]] std::vector<std::uint64_t> bank_table() const;
    // Qualification only: the checksum of `code`'s bank record of `bytes` bytes as a helper kernel
    // reads it on the execution stream after its queued work (launch_bank_record_checksum).
    [[nodiscard]] std::uint64_t bank_record_checksum(std::int32_t code, std::size_t bytes) const;
    // The recheck of this bank's records against their upload checksums; null for a bank whose
    // contents move (adaptive residency), for the MoE family, before finish_upload, and for an
    // empty bank. The caller binds the device first (bind_device).
    [[nodiscard]] ExpertBankCheck* bank_check() noexcept;
    // Charges `bytes` of helper VRAM, the measured cost on this device of one RAM-pool chunk's
    // registration (ExpertHelperSet::register_ram_pool), to the registration reserve place()
    // took. HipError when the charges so far exceed that reserve plus the allocator headroom.
    void charge_host_registration(std::size_t bytes);
    [[nodiscard]] ExpertHelperCudaView cuda_view() const noexcept;
    [[nodiscard]] ExpertHelperMemory memory() const noexcept;
    // The split this Program's policy selects for a round of `rows` rows of `width` columns.
    [[nodiscard]] HelperRoundSplit round_split(std::int32_t rows,
                                               std::int32_t width) const noexcept;
    // Startup record upload (ExpertHelperUploader). upload_record queues the DMA of part `part` of
    // the record with layer-major index `layer * experts + expert` into the helper's bank
    // (std::logic_error unless the placement gives it to the helper; std::invalid_argument for a
    // part outside expert_record_parts or of another size) straight from `bytes`, which must lie
    // in place()'s upload_source, and returns the part's CPU checksum (for MoE's single part, the
    // record's expert_record_checksum); calls are thread-safe. The span stays borrowed
    // until a fence recorded after the call has completed: upload_fence(key) records fence `key`
    // (< upload_fences) after every queued copy and returns the wait for it. settle_upload, for a
    // failure path, poisons the upload and waits until no borrowed span is read. finish_upload
    // joins the transfers and verifies every record against its CPU checksum once every
    // helper-owned record was queued. release_upload ends an unfinished upload: it waits for the
    // transfers. After either, the caller may end the source's registration. begin_service, after
    // finish_upload and once the caller has ended that registration, licenses execution and takes
    // the free-VRAM sample the service-memory diagnostic compares against. A failed wait in
    // settle_upload or release_upload terminates, since the borrowed memory could otherwise be
    // freed under the DMA.
    std::uint64_t upload_record(std::int32_t index, std::size_t part,
                                std::span<const std::byte> bytes);
    [[nodiscard]] std::function<void()> upload_fence(std::size_t key);
    void settle_upload() noexcept;
    void finish_upload();
    void begin_service();
    void release_upload() noexcept;
    // Mirror readback: begin queues the D2H of the F3 record in the bank slot at bank_address (an
    // address bank_addresses or the residency directory names; std::logic_error for an address
    // outside the bank) on the helper's x4 copy stream into one 1,996,800-byte host buffer pinned
    // by both runtimes. It never waits for the mailbox stream
    // and the mailbox never waits for it. With no active readback or CUDA consumer of the
    // staging, begin polls any abandoned readback first. It returns false if that readback is
    // still draining, otherwise it queues a D2H with a fresh 30 s deadline and returns true.
    // mirror_readback retires the active copy and returns its staging on completion, or null
    // if a poll finds it unfinished. HIP errors and unfinished copies at expiry raise HipError
    // and poison the helper (check_failure throws from then on).
    [[nodiscard]] bool begin_mirror_readback(std::uint64_t bank_address);
    [[nodiscard]] const void* mirror_readback(MirrorReadback mode);
    // Drop the active readback's consumer (after begin, before any CUDA H2D). The copy retains
    // the staging and its deadline until settle_mirror_drain observes completion. Returns from
    // abandon without a HIP call; settle returns false only if the abandoned copy is still busy.
    void abandon_mirror_readback() noexcept;
    [[nodiscard]] bool settle_mirror_drain(MirrorReadback mode);
    // Adaptive residency's bank copies (docs/maintainer/qwen3.8-flash-next-adaptive-residency.md
    // §17.3), FIFO on the x4 copy stream with the mirror readbacks, so a copy into a bank slot
    // follows every earlier read of it. begin_bank_copy queues `bytes` of a bank record (or a
    // 256-byte-aligned slice of it) at bank_address and `host` (memory registered with HIP and kept
    // alive until the copy completes) and returns its id; it never waits. bank_copy_done polls
    // the copy: a ToHost copy is retired when it reports done, a ToBank copy when
    // write_bank_entry consumes it. HIP errors and copies unfinished at their 30 s deadline raise
    // HipError and poison the helper. Requires place and a copy stream (placement with movement
    // or mirrors); invalid ids or addresses throw std::logic_error.
    enum class BankCopy : std::uint8_t { ToHost, ToBank };
    // A queued bank copy, distinct from table entries and addresses.
    enum class BankCopyId : std::uint64_t {};
    [[nodiscard]] BankCopyId begin_bank_copy(BankCopy direction, std::uint64_t bank_address,
                                             void* host, std::size_t bytes);
    [[nodiscard]] bool bank_copy_done(BankCopyId id);
    // Retire an unpublished ToBank slice after completion. Publication fences the copy stream.
    void retire_bank_write(BankCopyId id);
    [[nodiscard]] std::uint64_t iq_spare_address() const;
    // At a settled boundary check the existing IQ table and fence owner copies. The caller
    // checks every bank before publishing any and keeps their tables unchanged in between.
    void verify_iq_bank_update(std::span<const std::uint64_t> before,
                               std::span<const std::uint64_t> after);
    // Apply preflighted changes to the stable IQ table and fence the execution stream so old
    // slots can be reused. A device write failure invalidates the placement.
    void publish_iq_bank(std::span<const std::uint64_t> before,
                         std::span<const std::uint64_t> after);
    // Queues on the execution stream, before the next round, the bank-table entry of `code`:
    // bank_address is the bank slot of a record moved into the bank (a 256-byte aligned record
    // inside the bank; std::logic_error otherwise), 0 for one moved out. The entry is the family's
    // (bank_table): address | codec for MoE, the address for IQ, 0 for a record moved out. With
    // `after` (a completed ToBank copy) the stream first waits on that copy's event, so the round
    // that reads the entry observes the copied bytes; the copy is then retired.
    void write_bank_entry(std::int32_t code, std::uint64_t bank_address,
                          std::optional<BankCopyId> after);
    // x4 copies not yet retired, a pending or draining mirror readback included.
    [[nodiscard]] std::int32_t bulk_copies_in_flight() const noexcept;
    // Teardown: waits for every queued x4 copy until its deadline. False when any failed or
    // expired: the caller must then keep the host memory those copies use. Never throws.
    [[nodiscard]] bool drain_bulk_copies() noexcept;
    // Qualification only: faults of the x4 copies. Hold queues a kernel that keeps the copy stream
    // busy for `hold` ahead of the copies queued later, so they stay in flight; Expiry moves the
    // deadline of every queued copy to now; Failure makes the next completion query of any copy
    // fail as a HIP error would. Expiry and Failure poison the helper at that query.
    enum class BulkCopyFault : std::uint8_t { Hold, Expiry, Failure };
    void inject_bulk_copy_fault(BulkCopyFault fault,
                                std::chrono::microseconds hold = std::chrono::microseconds{0});
    // Qualification only: holds of this helper's side of the next round, each a kernel that keeps
    // one helper stream busy for `hold` (positive; std::invalid_argument otherwise) ahead of the
    // work queued on it later. Import holds the execution stream, so the next decode round's
    // graph or the next prefill request's import starts late, and with it every response of that
    // round; Response holds the prefill response stream, so the next prefill export, and so its
    // response, is late while imports and compute proceed. A decode response has no separate
    // hold: the helper Op publishes it inside the round's graph. Launch failures throw HipError.
    enum class RoundHold : std::uint8_t { Import, Response };
    void inject_round_hold(RoundHold stream, std::chrono::microseconds hold);
    // A decode or verification round, coordinated by ExpertHelperSet; no CPU per-layer work.
    // start_round begins the mailbox round (sequence, shape and watchdog) and returns its
    // sequence; a Halves split must be one round_split selects. launch_round then launches the
    // round shape's pre-instantiated HIP graph (one layer program per geometry layer, or two for
    // a pipelined round: each layer's first half, then its second); std::logic_error without a
    // started decode round or for a second launch of one. A failed launch leaves the round active
    // for the caller to drain. join_helper_streams queries CUDA status and joins the round's HIP
    // streams without synchronizing CUDA. It returns false on a runtime fault. finish_round
    // joins whatever is left of the HIP streams and the CUDA stream and reports any first error
    // before callers may license output; on failure it drains the round (cancel_and_drain) before
    // rethrowing.
    [[nodiscard]] std::uint64_t start_round(std::int32_t rows, std::int32_t width,
                                            HelperRoundSplit split);
    void launch_round();
    [[nodiscard]] bool join_helper_streams() noexcept;
    void finish_round();
    // Qualification: the request and response of `layer` from the last joined, unsplit A8
    // decode round. Borrowed until the next round begins. Throws on a wrong boundary, malformed
    // packet, or out-of-range layer.
    [[nodiscard]] JoinedA8Packet joined_a8_packet(std::uint32_t layer) const;
    // Qualification only: the immutable bank view and exact resident bytes at a settled
    // boundary. The caller owns the pinned output and retains the helper until replay joins.
    [[nodiscard]] const IqHelperBank& iq_decode_bank(std::uint32_t layer) const;
    void read_iq_record(std::size_t record, std::span<std::byte> pinned_output) const;
    // Qualification only: whether damage_iq_record accepts `record`, a resident one whose down
    // plane has an FP16 scale per row (IQ1_M, IQ2_XXS, IQ2_XS). The other codecs' scales are powers
    // of two or integer levels, which hold no NaN.
    [[nodiscard]] bool damageable_iq_record(std::size_t record) const;
    // Qualification only: overwrites the down plane of a damageable record with `pattern` and
    // returns its previous bytes. Every down weight is then the FP16 value `pattern`: 0xFFFF a NaN
    // of ones, 0x7E00 the default NaN (0x7FC00000 in FP32), 0x7C00 infinity. (Damage in a gate|up
    // plane shows no non-finite partial: its products are quantized to int8.) Joins the execution
    // stream. std::invalid_argument for any other record.
    std::vector<std::byte> damage_iq_record(std::size_t record, std::uint16_t pattern);
    // Undoes damage_iq_record.
    void restore_iq_record(std::size_t record, std::span<const std::byte> down);
    // Both cards' timing of the last decode round finish_round joined, of `shape` (its rows,
    // packed columns per row and split, as begun): the 5090's stamps `cuda` (which its CUDA
    // mailbox views wrote), demand `tail` and event span replay_ms, with the mailbox's HIP stamps,
    // request headers and route planes (helper_round_sides; previous is the last settled
    // round's ends), interpreted in the helper's mailbox geometry. Any inconsistency (not at a
    // joined decode boundary, another shape, a request header outside its packet) gives an
    // invalid round.
    [[nodiscard]] RoundSides round_sides(RoundShape shape, const ExpertCudaRoundTimes& cuda,
                                         const TailDemand& tail, float replay_ms,
                                         RoundEnds previous) const noexcept;
    // Prefill round of `requests` requests, one per layer and sub-chunk in publication order.
    // submit_prefill enqueues, on the CUDA stream, the DMA of the sub-chunk's planes and the
    // request header, then queues the helper's end of the request; collect_prefill enqueues the
    // wait for its response and the DMA of its BF16 partial into `result`. Ring entry
    // request % 2 is reused by request + 2, so the caller collects request k before submitting
    // request k + 2. finish_round joins both runtimes; a failed round poisons the helper.
    [[nodiscard]] std::uint64_t begin_prefill_round(std::uint32_t requests);
    void submit_prefill(const ExpertPrefillShape& shape, const void* activations,
                        const void* scales, const void* ids, const void* weights);
    void collect_prefill(const ExpertPrefillShape& shape, void* result,
                         std::uint64_t* wait_ns = nullptr);
    void seal_prefill_round();

    // Qualification only. Install before starting the worker; the sink must outlive its rounds.
    // Each round fits one ticket per layer in preallocated capture storage. Receipts are appended
    // only after the normal round join; read the sink only after the worker settles the request.
    void trace_prefill(std::vector<PrefillDmaTrace>& sink);
    [[nodiscard]] bool mixed_prefill(std::uint32_t layer) const;
    // Host submission metadata only, for the partial-submit probe on the worker thread.
    [[nodiscard]] const PrefillDmaTrace& latest_prefill_submission() const;
    // Wait for the enqueued export and validate its Work ticket, including before collection at
    // the partial-submit seam.
    // The returned IDs borrow the request slot until more work is enqueued; the caller must
    // guarantee that no subsequent publication can have reused the slot.
    [[nodiscard]] std::span<const std::int32_t> witness_prefill_work(const PrefillDmaTrace& packet);
    // Idle-boundary check used by every Forward entry point; poisoned state cannot be reused.
    void check_failure() const;
    // The mailbox's latched failure record (ExpertMailbox::failure): code None when clean. Only at
    // an idle boundary (std::logic_error during a round).
    [[nodiscard]] ExpertWireFailure wire_failure() const;
    // None until the mailbox has a settled error; safe on every exit from finish_round.
    [[nodiscard]] ExpertWireError settled_error() const noexcept;
    // Qualification only: how long the last joined decode round's import of `layer` (below the
    // geometry's layers) on the primary ring waited, from its entry to the end of its acquire, seal
    // included, from the helper's wall-clock stamps (ExpertMailbox::hip_round_times;
    // std::logic_error unless at a joined boundary, std::invalid_argument for a layer outside the
    // ring).
    [[nodiscard]] std::chrono::microseconds import_wait(std::uint32_t layer) const;
    // Benign cancellation of the active round (ExpertMailbox::cancel); a no-op at idle.
    void cancel_round() noexcept;
    // Host abort of the active round (ExpertMailbox::abort): poisons the helper and ends every
    // wait of the round at once; a no-op at idle.
    void abort_round(ExpertHostAbort cause) noexcept;
    // At an idle boundary: true when the mailbox can begin no further round (a fatal round
    // failure or a failed runtime join). False while a round is active; mirror and bank-copy
    // failures, which check_failure also reports, do not count.
    [[nodiscard]] bool round_poisoned() const noexcept;
    // Whether the last round's streams, the primary's included, were joined.
    [[nodiscard]] bool drained() const noexcept;
    // Host abort: joins both runtimes and retires execution tracking. Benign cancellation
    // leaves reusable idle storage; real failures remain visible through check_failure().
    void cancel_and_drain() noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ninfer::runtime::expert_offload
