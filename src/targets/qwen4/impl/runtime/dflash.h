#pragma once

#include "targets/qwen4/impl/config.h"

#include "targets/qwen4/impl/model_view.h"
#include "targets/qwen4/impl/runtime/state.h"
#include "targets/qwen4/impl/runtime/cuda_event.h"

#include "core/arena.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <span>
#include <cstdint>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// The target-owned five-layer drafter schedule. State owns its cyclic context and pending target
// features; this object owns startup-fixed transient capacity only, for proposal chains of up to
// chain_width columns in [1, kDflashWidth] (the draft ceiling K + 1; 1 drafts nothing). Pending
// appends always cover kDflashWidth columns. Model and State outlive it.
// Calls enqueue on the owning stream, including during graph capture. Inputs remain valid until
// stream completion; arguments obey the corresponding fixed-shape Op contracts. Errors throw.
class Dflash {
public:
    Dflash(const ModelView& model, State& state, std::int32_t chain_width, cudaStream_t stream);

    // The device bytes a Dflash at `chain_width` over a State of `lanes` lanes of
    // `lane_capacity` tokens allocates (workspace_bytes()), before either exists; throws as the
    // constructor does for an invalid chain width or a model without companion weights.
    [[nodiscard]] static std::size_t device_bytes(const ModelView& model, std::int32_t lanes,
                                                  std::int32_t lane_capacity,
                                                  std::int32_t chain_width);
    ~Dflash();
    Dflash(const Dflash&)            = delete;
    Dflash& operator=(const Dflash&) = delete;

    // features [12800,W,B], positions [W,B], counts/lanes [B]. Appends exactly each row's prefix;
    // W<=2048. Context is projected independently for each layer, not propagated through it.
    void append(const Tensor& features, const Tensor& positions, const Tensor& counts,
                const Tensor& lanes);

    // Gathers each selected lane's fixed-width pending feature block and appends its counted
    // prefix. Metadata is supplied by the enclosing round's fixed ingress frame.
    void append_pending(const Tensor& positions, const Tensor& counts, const Tensor& lanes);

    void flush(std::span<const std::int32_t> lanes);
    void append_prefill(std::int32_t lane, const Tensor& features);
    void save_decode_features(std::span<const std::int32_t> lanes, const Tensor& features);
    void backup_context(const Tensor& slots, Tensor& keys, Tensor& values, std::int32_t rows);
    void restore_context(const Tensor& slots, const Tensor& keys, const Tensor& values,
                         std::int32_t row, std::int32_t rows);

    // width=K+1 in [2,chain_width()], anchors/frontiers/valid_columns/lanes [B], configs device
    // [B].
    // Outputs drafts [K,B], selector_ids/selector_q [16,K,B]. Head padding is excluded. Records
    // `head_done` after the vocabulary projection, as an external node when captured, so that a
    // host waiting for the drafts can wake ahead of the path selection that follows it.
    void propose(std::int32_t width, const Tensor& anchors, const Tensor& frontiers,
                 const Tensor& valid_columns, const Tensor& lanes,
                 const ops::SamplingConfig* configs, Tensor& drafts, Tensor& selector_ids,
                 Tensor& selector_q, cudaEvent_t head_done);

    [[nodiscard]] std::int32_t chain_width() const noexcept { return chain_width_; }

    [[nodiscard]] std::size_t workspace_bytes() const noexcept {
        return work_.capacity() + transfers_.capacity() + inputs_.capacity();
    }

private:
    const ModelView& model_;
    const DflashWeights& weights_;
    State& state_;
    std::int32_t chain_width_;
    cudaStream_t stream_;
    WorkspaceArena work_;
    DeviceArena transfers_;
    Tensor proposal_residual_, head_logits_;

    struct HostInputs {
        alignas(16) std::array<std::int32_t, kMaxLanes> lanes, counts;
        alignas(16) std::array<std::int32_t, kDflashWindow> positions;
    };

    DeviceArena inputs_;
    Tensor input_frame_;
    PinnedHostBuffer input_staging_;
    CudaEvent inputs_uploaded_;
    [[nodiscard]] HostInputs& host_inputs();
    void upload_inputs();
};

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
