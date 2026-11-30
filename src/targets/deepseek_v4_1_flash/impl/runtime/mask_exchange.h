#pragma once

#include "core/arena.h"
#include "core/cuda_event.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <span>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

/**
 * The token-mask exchange of decode rounds (plans/deepseek-v4.1-flash.md Section 4.7): the host
 * fills the eligibility bitsets of a round's constrained rows while the round's target forward
 * runs, and only the sampling waits for them.
 *
 * enqueue() forks a host branch off the compute stream at the start of the round: a CUDA host
 * node runs the bound fill on CUDA's callback thread, then one fixed-size 1D copy moves the
 * round's `rows` bitsets from pinned host memory to the device rows, and an event marks them
 * ready. The caller makes its compute stream wait for that event before sampling. Every address
 * the branch uses is fixed at construction, so the branch may be captured into a CUDA Graph and
 * replayed; a graph's row count is fixed by its batch. The host node makes no CUDA call.
 *
 * Masks depend on committed state only (the round's input token was committed before the round
 * started), so a root mask per row is the whole exchange of a non-speculative round.
 *
 * Threading: bind() and errors() run at synchronized round boundaries on the owning thread; the
 * host node reads the binding while the round runs. The owner synchronizes the round (or calls
 * drain) before binding again, before destroying a fill's referents and on every error path.
 */
class MaskExchange {
public:
    // Fills the `words`-word bitset of round row `row`. Runs on the CUDA callback thread and must
    // not call CUDA. An exception fails that row only: its error is kept and its bitset is left
    // unrestricted so the round's sampling completes.
    using Fill = std::function<void(std::size_t row, std::span<std::uint32_t> words)>;

    // Device and pinned staging for `capacity` rows of `words` words. `host` is the stream the
    // host branch runs on; it must differ from every compute stream enqueue() forks from.
    MaskExchange(std::size_t capacity, std::size_t words, cudaStream_t host);

    MaskExchange(const MaskExchange&)            = delete;
    MaskExchange& operator=(const MaskExchange&) = delete;

    [[nodiscard]] std::size_t words() const noexcept { return words_; }

    // The next round's rows: masked[r] marks a row whose bitset the fill writes. Clears the
    // previous round's errors.
    void bind(std::span<const std::uint8_t> masked, Fill fill);

    // Forks the host branch off `compute` for a round of `rows` rows (at most capacity) and
    // returns the event the sampling must wait for. Eagerly or under stream capture.
    [[nodiscard]] cudaEvent_t enqueue(cudaStream_t compute, std::size_t rows);

    // The device bitset of round row `row`, valid for sampling after the ready event.
    [[nodiscard]] const std::uint32_t* device_row(std::size_t row) const noexcept;

    // After the round synchronized: each bound row's error, or nullptr.
    [[nodiscard]] std::span<const std::exception_ptr> errors() const noexcept { return errors_; }

    // Waits for every round forked from `compute` (eager or a graph replay on it) and for the host
    // branch; error paths call it before the fill's referents go away. A device fault makes the
    // waits return early with the fault, when no host node runs any more.
    void drain(cudaStream_t compute) noexcept;

private:
    static void CUDART_CB run(void* self) noexcept;
    void fill() noexcept;

    const std::size_t capacity_;
    const std::size_t words_;
    cudaStream_t host_;
    DeviceBuffer device_;
    PinnedHostBuffer staging_;
    CudaEvent forked_{cudaEventDisableTiming};
    CudaEvent ready_{cudaEventDisableTiming};
    std::vector<std::uint8_t> masked_;
    Fill fill_;
    std::vector<std::exception_ptr> errors_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
