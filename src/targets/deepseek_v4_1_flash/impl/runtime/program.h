#pragma once

// The DeepSeek-V4.1-Flash lane Program at bring-up (plans/deepseek-v4.1-flash.md Sections 4.1 to
// 4.4 and 7.4): the eager forward over one lane at a time, the request state, the Engram feeder
// and the static RTX 5090 plus pinned host tail expert placement. Prefill is the full 40-layer
// forward in sub-chunks; decode appends one token per forward.

#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/engram_feeder.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/forward.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/state.h"

#include "core/arena.h"
#include "core/device.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

struct ProgramOptions {
    std::filesystem::path engram_tier;
    // The Engram RAM tier: the tier file's highest-ranked rows, 0 for none.
    std::uint64_t engram_ram_bytes = std::uint64_t{4} << 30;
    std::int32_t lanes             = 1;
    // Positions the paged pool holds over all lanes, and the most one lane may hold.
    std::int64_t kv_capacity_tokens = 131072;
    std::int32_t max_context        = 131072;
    // Columns of one prefill forward (1..4096).
    std::int32_t prefill_chunk = 4096;
    // Columns one head call produces: 1 serves the last position of every append; more let an
    // append return the logits of all its positions in fewer calls.
    std::int32_t head_columns = 1;
    // Device memory left free after the expert slots are allocated.
    std::uint64_t device_reserve_bytes = std::uint64_t{1} << 30;
};

// How an append writes its positions: prefill forwards of up to prefill_chunk columns through
// the window staging transaction, or one decode forward per token appending to the rings.
enum class AppendRoute : std::uint8_t { Prefill, Decode };

/**
 * Owns the request state of `lanes` lanes, the forward workspace, the Engram feeder and the
 * expert placement, all on `device` (its stream runs every forward). Construction validates the
 * options (std::invalid_argument), opens the Engram tier (std::runtime_error on a mismatch),
 * allocates the state and workspace, and then places the experts: the device slots take the
 * device memory still free less device_reserve_bytes, every other record goes to the pinned host
 * tail. The model must outlive the Program. Calls come from one thread.
 */
class Program {
public:
    // Logits of one position: FP32 [129280] in host memory, valid during the call.
    using LogitsSink = std::function<void(std::int64_t position, std::span<const float> logits)>;
    // Route ids of the forward's columns: I32 [40][tokens][6] (layer, column, route slot) in host
    // memory for positions first .. first + tokens - 1, valid during the call.
    using RouteSink = std::function<void(std::int64_t first, std::int32_t tokens,
                                         std::span<const std::int32_t> ids)>;

    struct Append {
        AppendRoute route = AppendRoute::Prefill;
        // Logits of every appended position when true, of the last one otherwise.
        bool all_logits          = false;
        const LogitsSink* logits = nullptr;
        const RouteSink* routes  = nullptr;
    };

    struct Memory {
        std::size_t workspace_bytes       = 0;
        std::size_t state_slot_bytes      = 0;
        std::size_t state_pool_bytes      = 0;
        std::uint64_t expert_device_bytes = 0;
        std::uint64_t expert_host_bytes   = 0;
        std::int64_t engram_resident_rows = 0;
    };

    Program(const LoadedModel& model, const ProgramOptions& options, DeviceContext& device);

    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;

    // A free lane at position 0; throws std::runtime_error when every lane is open.
    [[nodiscard]] std::int32_t open_lane();
    // Releases the lane's pages; the lane may be opened again.
    void close_lane(std::int32_t lane);

    // Positions the lane holds.
    [[nodiscard]] std::int64_t position(std::int32_t lane) const;

    /**
     * Appends `tokens` to an open lane. Each forward's logits (all positions or the last of the
     * append) and route ids go to the sinks before the next forward starts; the call returns when
     * the device work has completed. Throws std::invalid_argument for a closed lane, an empty
     * append, a token outside the vocabulary, or a lane longer than max_context;
     * std::runtime_error when the pool cannot map the positions (the lane is then unchanged).
     */
    void append(std::int32_t lane, std::span<const std::int32_t> tokens, const Append& append);

    [[nodiscard]] Memory memory() const noexcept;

    [[nodiscard]] const ExpertPlacement& experts() const noexcept { return *experts_; }

private:
    struct Lane {
        bool open             = false;
        std::int64_t position = 0;
        // The last three tokens (the Engram n-gram history), oldest first.
        std::vector<std::int32_t> history;
    };

    void forward(std::int32_t lane, std::span<const std::int32_t> tokens, WindowWrite window,
                 const Append& append);

    const LoadedModel& model_;
    ProgramOptions options_;
    DeviceContext& device_;
    std::unique_ptr<EngramFeeder> feeder_;
    std::unique_ptr<State> state_;
    std::unique_ptr<ExpertPlacement> experts_;
    std::unique_ptr<Forward> forward_;
    // Pinned inputs (token ids, positions, lanes, commit column) and outputs (logits, route ids).
    PinnedHostBuffer inputs_;
    PinnedHostBuffer logits_;
    PinnedHostBuffer routes_;
    std::vector<Lane> lanes_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
