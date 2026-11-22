#pragma once

// Narrow HIP graph owner used only by the optional Flash-Next helper. Runtime headers remain
// private to expert_helper.hip, never Program/Forward or ordinary CUDA Ops.
#include "core/expert_mailbox.h"
#include "runtime/helper_round_split.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

namespace ninfer::targets::qwen3_8_flash_next {
[[nodiscard]] std::string_view expert_helper_toolchain() noexcept;

struct ExpertHelperBank {
    const std::uint64_t* records = nullptr;
    const float* matrix_scales   = nullptr;
    std::array<std::uint32_t, 3> f3_books{};
};

class ExpertHelperExecution {
public:
    // Instantiates one 48-layer decode graph per round width T = batch * width, batch in
    // [1, lanes] and width in [1, round_width], and one 96-program graph per pipelined round
    // shape (helper_round_pipelined under `pipeline`), keyed by (T, F) with F the first half's
    // columns: per layer, the first half on the primary ring, then the second half on the split
    // ring. mailbox.capacity must equal lanes * round_width; `split` is the split ring's view,
    // required exactly when some shape is pipelined. prefill_tokens is the token capacity of one
    // prefill request, in [49, 4096]; the prefill workspace and planes are allocated for it.
    ExpertHelperExecution(ExpertMailboxView mailbox, std::optional<ExpertMailboxView> split,
                          ExpertPrefillView prefill, const std::array<ExpertHelperBank, 48>& banks,
                          std::int32_t lanes, std::int32_t round_width, HelperPipeline pipeline,
                          const HipStream& stream);
    ~ExpertHelperExecution();
    ExpertHelperExecution(const ExpertHelperExecution&)            = delete;
    ExpertHelperExecution& operator=(const ExpertHelperExecution&) = delete;
    // Launches the graph of a round of `tokens` columns whose first half has first_tokens columns
    // (0: unsplit).
    void launch(std::uint32_t tokens, std::uint32_t first_tokens);
    // Queues the helper's end of one prefill request on the fixed stream: wait and import,
    // moe_helper_experts (BF16 return; the E4M3 profile when shape.row_scales), export. Requests
    // of a round are launched in publication order, each after its CUDA publication was enqueued;
    // seal_prefill_round after the last one records the completion event join waits for.
    void launch_prefill(const ExpertPrefillShape& shape);
    void seal_prefill_round();
    // Device bytes of the prefill workspace and planes.
    [[nodiscard]] std::size_t prefill_device_bytes() const noexcept;
    // Joins the completion event on the constructor's fixed stream; no CPU polling tax.
    void join();
    // The fixed stream must already have synchronized successfully. Retires pending-event
    // bookkeeping after an external drain without another fallible runtime call.
    void retire_joined_round() noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ninfer::targets::qwen3_8_flash_next
