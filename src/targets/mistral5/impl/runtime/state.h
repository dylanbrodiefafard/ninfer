#pragma once

// Persistent device state of the Mistral 5 family's lanes (concurrent requests): per lane the GDP
// blocks' convolution windows and recurrent states, the retained tail logits, the sampling token
// counts and an eligibility bitset, and the sparse-attention blocks' DSA state in one paged pool
// shared by every lane.

#include "targets/mistral5/impl/config.h"

#include "core/arena.h"
#include "core/linear_attention_state.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ninfer/ops/dsa.h"
#include "ninfer/ops/gated_delta_product.h"
#include "runtime/engine/paged_program/program_types.h"

#include <cuda_runtime.h> // cudaStream_t

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

/**
 * The recurrent and attention state of `lanes` lanes, in one device allocation. Lane l owns slot l
 * of every per-lane component:
 *
 *   gdp          LinearAttentionStatePool of `lanes` slots: per GDP block (in block order) the
 *                BF16 [gdp_conv_channels,3,lanes] q|k|v convolution windows (oldest first) and the
 *                FP32 [128,64,24,lanes] recurrent states (gated_delta_product's state layout).
 *   dsa          one PageMajor PagedKVPool whose planes are the attention blocks' DSA planes
 *                (ops::dsa_paged_plane_specs, block after block), so one physical page id addresses
 *                the same 64 slots of every block, and whose block-table matrix I32
 *                [lane_capacity / 64, lanes] maps lane l's logical pages in row l. Unmapped entries
 *                hold -1, which the DSA Ops treat as unmapped.
 *   lane_ids     I32 [4,lanes] holding lane l at element 4 l: the I32 [1] selector tensors of
 *                one-lane calls, each 16-byte aligned as the DSA Ops require.
 *   token_counts I32 [kVocabRows,lanes]: column l counts the tokens lane l sampled at positive
 *                temperature (ops::sample's penalty counts).
 *   allowed      U32 [kAllowedTokenWordStride,lanes]: column l is lane l's token-eligibility
 *                bitset (ops::SamplingConfig::allowed_token_words).
 *   tail_logits  BF16 [kVocabRows,lanes]: column l is the head's output for lane l's last
 *                committed token, the distribution its next token is sampled from.
 *
 * Lanes are opened with a page reservation for their whole token bound: open() reserves and maps
 * ceil(reserve / 64) pages from the shared pool, publishes them in the lane's block-table row and
 * zeroes the lane's GDP and count state on the stream; close() returns them. A lane's `committed`
 * counts the tokens whose effects every state component holds, so it is the next token's position
 * and its DSA slot; the caller advances it after enqueueing the work that wrote those tokens. DSA
 * slots of reused pages need no clearing: a query reads no slot beyond its own position, and every
 * slot is written before it becomes visible.
 *
 * The continuation image of a lane (pack/unpack_continuation, continuation_bytes) is its GDP slot
 * (every block's convolution image, then every block's recurrent image) followed by its tail
 * logits: with its DSA pages and committed tokens, the complete state of its token history. GDP
 * state is always settled in the slot (no Mistral 5 round defers a recurrence), so
 * settle_recurrent has nothing to fold, and an image carries no drafting evidence, so both
 * HazardEvidence values write the same bytes.
 *
 * All device work is enqueued on the caller's stream in call order; host bookkeeping is immediate
 * and safe because every later use of a returned page is enqueued after its release on the same
 * stream. Not thread-safe.
 */
class State {
public:
    // Words of one lane's eligibility bitset column: kAllowedTokenWords rounded up to 256 bytes.
    static constexpr std::int32_t kAllowedTokenWordStride = (kAllowedTokenWords + 63) / 64 * 64;

    using HazardEvidence = runtime::paged_program::HazardEvidence;

    // lanes in [1, kMaxLanes]; context_tokens (one lane's longest context) in [1,
    // ops::kDsaMaximumCapacity], rounded up to whole 64-token pages; pool_tokens (the shared DSA
    // pool) at least 1, rounded up to whole pages, and at most ops::kDsaMaximumPages pages. Throws
    // std::invalid_argument for invalid arguments and propagates allocation failures; synchronizes
    // the device while initializing.
    State(std::int32_t lanes, std::int32_t context_tokens, std::int64_t pool_tokens);

    // The device bytes of the one allocation a State of these arguments makes, before it exists;
    // validates and throws as the constructor does. Monotone in pool_tokens.
    [[nodiscard]] static std::size_t device_bytes(std::int32_t lanes, std::int32_t context_tokens,
                                                  std::int64_t pool_tokens);

    State(const State&)            = delete;
    State& operator=(const State&) = delete;

    [[nodiscard]] std::int32_t lanes() const noexcept { return lanes_; }

    // One lane's longest context (its logical DSA capacity), a page multiple.
    [[nodiscard]] std::int32_t lane_capacity() const noexcept { return lane_capacity_; }

    // Tokens of the shared pool and those not reserved by open lanes (whole pages).
    [[nodiscard]] std::int64_t pool_tokens() const noexcept;
    [[nodiscard]] std::int64_t free_tokens() const noexcept;

    // Whether open(reserve_tokens) succeeds now.
    [[nodiscard]] bool can_open(std::int64_t reserve_tokens) const noexcept;
    // Opens the lowest closed lane at position 0 with ceil(reserve_tokens / 64) pages, or returns
    // nullopt when can_open is false.
    [[nodiscard]] std::optional<std::int32_t> open(std::int64_t reserve_tokens,
                                                   cudaStream_t stream);
    // Unmaps and releases an open lane's pages; throws std::out_of_range for a closed lane.
    void close(std::int32_t lane, cudaStream_t stream);

    [[nodiscard]] bool is_open(std::int32_t lane) const noexcept;
    // Accessors of an open lane; throw std::out_of_range for a closed or invalid lane.
    [[nodiscard]] std::int32_t committed(std::int32_t lane) const;
    [[nodiscard]] std::int64_t reserved_tokens(std::int32_t lane) const;
    // Records that `tokens` more tokens are held; throws std::out_of_range beyond the lane's
    // reservation.
    void advance(std::int32_t lane, std::int32_t tokens);

    // Adjusts a lane's exact frontier and page reservation at an execution boundary. Growing
    // preserves existing pages; shrinking releases only complete pages beyond the new bound. The
    // caller restores the recurrent state separately before executing from an older frontier.
    // Throws std::out_of_range for an invalid extent and propagates the pool's refusal to grow.
    void resize(std::int32_t lane, std::int32_t frontier, std::int64_t reserve_tokens,
                cudaStream_t stream);
    void reset_sampling(std::int32_t lane, cudaStream_t stream);

    // Exact continuation image (see the class comment). Host buffers must be pinned, hold
    // continuation_bytes(), and live through stream completion.
    [[nodiscard]] static std::size_t continuation_bytes() noexcept;
    void pack_continuation(std::int32_t lane, void* destination, cudaStream_t stream,
                           HazardEvidence hazards = HazardEvidence::Preserve) const;
    void unpack_continuation(std::int32_t lane, const void* source, cudaStream_t stream);
    // Copies the source's page payloads for `frontier` tokens and its current continuation; both
    // lanes must be open and the destination's mapped extent must cover frontier. When frontier
    // precedes the source's current position, the caller must replace that continuation with its
    // exact checkpoint before executing. The source remains unchanged.
    void copy_prefix(std::int32_t destination, std::int32_t source, std::int32_t frontier,
                     cudaStream_t stream);
    // A no-op that validates its lanes: GDP state is always settled in the slots.
    void settle_recurrent(std::span<const std::int32_t> lanes, cudaStream_t stream) const;

    [[nodiscard]] Tensor tail_logits(std::int32_t lane) const;
    // Raw transfer access for the shared host tiers; the allocation remains lane-owned.
    [[nodiscard]] PagedKVAllocation& pages(std::int32_t lane);

    [[nodiscard]] PagedKVPool& pool() noexcept { return *pool_; }

    // GDP block g's whole-pool tensors (the lane-batched Ops' state operands) and lane slots.
    [[nodiscard]] Tensor gdp_convolution_pool(std::int32_t gdp_block) const;
    [[nodiscard]] Tensor gdp_recurrent_pool(std::int32_t gdp_block) const;
    [[nodiscard]] Tensor gdp_convolution(std::int32_t gdp_block, std::int32_t lane) const;
    [[nodiscard]] Tensor gdp_recurrent(std::int32_t gdp_block, std::int32_t lane) const;
    [[nodiscard]] ops::DsaPagedState& dsa(std::int32_t attention_block);

    // I32 [1] holding `lane`, 16-byte aligned.
    [[nodiscard]] Tensor lane_id(std::int32_t lane) const;
    // Device I32 [kVocabRows] counts and U32 [kAllowedTokenWords] bitset storage of lane slot
    // `lane` in [0, lanes), open or not; throw std::out_of_range outside that range.
    [[nodiscard]] std::int32_t* token_counts(std::int32_t lane) const;
    [[nodiscard]] std::uint32_t* allowed_tokens(std::int32_t lane) const;

    [[nodiscard]] std::size_t device_bytes() const noexcept { return backing_.bytes; }

private:
    struct LaneState {
        bool open                    = false;
        std::int32_t committed       = 0;
        std::int64_t reserved_tokens = 0;
        PagedKVAllocation pages;
    };

    [[nodiscard]] const LaneState& open_lane(std::int32_t lane) const;
    // Zeroes lane slot `lane` of the sampling token counts on the stream.
    void reset_sampling_counts(std::int32_t lane, cudaStream_t stream) const;

    std::int32_t lanes_         = 0;
    std::int32_t lane_capacity_ = 0;
    DeviceBuffer backing_;
    LinearAttentionStatePool gdp_;
    std::unique_ptr<PagedKVPool> pool_;
    std::array<ops::DsaPagedState, Geometry::attention_blocks.size()> dsa_{};
    Tensor lane_ids_;
    Tensor token_counts_;
    Tensor allowed_;
    Tensor tail_logits_;
    // Declared after pool_ so that every allocation is released before the pool is destroyed.
    std::vector<LaneState> lane_states_;
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
