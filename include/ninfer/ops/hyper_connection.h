#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// Every hyper-connection carries four residual streams of the hidden state.
inline constexpr std::int32_t kHyperConnectionStreams = 4;

// One registered hyper-connection geometry: kHyperConnectionStreams residual streams of a
// `hidden`-wide state (flat() values per token, stream-major), read through a rank-`rank` gate.
// The Ops accept exactly the two registered values below and select their compile-time kernel
// instantiation from the operand shapes.
struct HyperConnectionGeometry {
    std::int32_t hidden;
    std::int32_t rank;

    [[nodiscard]] constexpr std::int32_t flat() const noexcept {
        return hidden * kHyperConnectionStreams;
    }

    [[nodiscard]] constexpr bool
    operator==(const HyperConnectionGeometry&) const noexcept = default;
};

// Qwen3.8-Flash-Next: hidden 2560 (flat 10240), rank 320.
inline constexpr HyperConnectionGeometry kFlashNextHyperConnection{2560, 320};
// Qwen4-35B-A3B: hidden 2048 (flat 8192), rank 256.
inline constexpr HyperConnectionGeometry kQwen4HyperConnection{2048, 256};

/**
 * Weights of one hyper-connection read at a registered geometry (H = hidden, F = 4H = flat()).
 * `norm` is the zero-centered BF16 RMSNorm weight [F] (gamma = 1 + norm). `down` [rank,F]
 * and `up` [F,rank] are FP8_E4M3FN_ROW_BF16S RowScale weights (Weight n = rows, k = inputs):
 * row-major E4M3FN codes and one BF16 multiplier per row in the row-scale-v1 payload, so down[r,k]
 * = code[r,k] * multiplier[r] exactly. `write` is the BF16 [4,F] block-inject projection of a
 * decoder block's read (Tensor ne {F, 4}); the model's final read has none and leaves write.data
 * null. All are contiguous, 16-byte aligned device tensors that stay valid and unmodified while a
 * read runs.
 */
struct HyperConnectionWeights {
    Tensor norm;
    Weight down;
    Weight up;
    Tensor write;
};

/**
 * Op: hyper_connection_broadcast
 *
 * residual[d,i,t] = embedding[d,t] for every stream i. embedding is BF16 [H,T], residual BF16
 * [H,4,T] (stream-major within a token) for a registered hidden width H, T >= 1, both contiguous,
 * 16-byte aligned and disjoint. Exact copy; no workspace; asynchronous on stream and
 * graph-capturable. An unregistered H throws std::invalid_argument before enqueueing work.
 */
void hyper_connection_broadcast(const Tensor& embedding, Tensor& residual, cudaStream_t stream);

/**
 * Workspace bytes of hyper_connection_read at a registered geometry for any T <= max_tokens. An
 * unregistered geometry or max_tokens < 1 throws std::invalid_argument.
 */
[[nodiscard]] std::size_t hyper_connection_read_workspace_bytes(HyperConnectionGeometry geometry,
                                                                std::int32_t max_tokens);

/**
 * Op: hyper_connection_read
 *
 * The geometry is the registered one whose hidden width H is residual.ne[0]; every other operand
 * must match it. For each token t of residual R [H,4,T], with Rhat_i the RMSNorm (epsilon 1e-6) of
 * stream i scaled by its H-value slice of (1 + norm), and Rhat the stream-major concatenation [F]:
 *
 *   u           = SiLU(down Rhat / 4)                       [rank]
 *   G           = reshape(sigmoid(up u), [4,H])
 *   x[:,t]      = (1/4) sum_i G_i * Rhat_i                  BF16 [H,T]
 *   write[i,t]  = 2 sigmoid((write Rhat)_i / 4)             FP32 [4,T], only when weights.write
 *                                                           is present
 *
 * down and up are the exact represented FP8 values (code times row multiplier). The oracle
 * evaluates these formulas in FP64 from the represented inputs and weights; x is the only rounded
 * output (BF16). Implementation profiles (private, covered by the same criteria): a projection
 * runs either in FP32 SIMT arithmetic or on BF16 Tensor Cores with FP32 accumulation, where the
 * exact codes, the BF16 write rows and the BF16 residual are exact operands and every FP32
 * operand is entered as a two-term BF16 split hi + lo (about 2^-17 relative). The Tensor Core
 * operands are, for down, code * (1 + norm) against R (from 160 tokens) or the code against
 * R * (1 + norm) (3 to 32 tokens), and for up the code against u. The up projection uses Tensor
 * Cores for 2 to 32 tokens and from 160, the down projection for 3 to 32 and from 160 tokens;
 * Rhat, the normalization, the gates and the mix are always FP32. Both geometries use the same
 * route thresholds.
 * write_scale must be a valid FP32 [4,T] tensor exactly when weights.write is present and is
 * otherwise ignored. Tokens are independent. Inputs (the whole down and up payloads included),
 * outputs and workspace are pairwise disjoint.
 * workspace must hold hyper_connection_read_workspace_bytes(geometry, T); its allocations are
 * released on return. Invalid arguments, an unregistered geometry included, throw
 * std::invalid_argument before enqueueing work. Asynchronous on stream and graph-capturable for a
 * fixed T and fixed addresses.
 */
void hyper_connection_read(const Tensor& residual, const HyperConnectionWeights& weights, Tensor& x,
                           Tensor& write_scale, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Op: hyper_connection_inject
 *
 * residual_out[d,i,t] = residual[d,i,t] + write_scale[i,t] * block_output[d,t], evaluated in FP32
 * and rounded once to BF16. residual and residual_out are BF16 [H,4,T] for a registered hidden
 * width H and may alias exactly; block_output is BF16 [H,T] and write_scale FP32 [4,T], both
 * disjoint from residual_out. All are contiguous and 16-byte aligned. No workspace; asynchronous
 * on stream and graph-capturable. Invalid arguments throw std::invalid_argument before enqueueing
 * work.
 */
void hyper_connection_inject(const Tensor& residual, const Tensor& block_output,
                             const Tensor& write_scale, Tensor& residual_out, cudaStream_t stream);

/**
 * Op: hyper_connection_inject_joined
 *
 * The expert helper's join of a local and a remote MoE partial, registered for the
 * Qwen3.8-Flash-Next geometry only (H = 2560): the helper serves that target alone.
 *
 * For each hidden value d and token t, select column clamp(compact_map[t], -1, C-1).
 * Add local[d,t] and the exactly widened BF16 remote[d,column] in FP32 (no addition or
 * remote read for column -1), then round to BF16 nearest even. Inject that rounded value
 * using the FP32 multiply-add and BF16 round of hyper_connection_inject.
 *
 * local is FP32 [2560,T], compact_map is I32 [T], and remote is BF16 [2560,C],
 * with 1 <= T <= 96 and C >= T. Residual, output and write_scale follow inject's
 * contract at H = 2560. Output must be disjoint from local, compact_map and remote. Every input
 * is contiguous, 16-byte aligned and in device memory. Every selected remote column must
 * be populated before this Op runs; it does not acquire or access mapped mailbox buffers.
 * No workspace; asynchronous on stream and graph-capturable. Invalid descriptors throw
 * std::invalid_argument before enqueueing work.
 */
void hyper_connection_inject_joined(const Tensor& residual, const Tensor& local,
                                    const Tensor& compact_map, const Tensor& remote,
                                    const Tensor& write_scale, Tensor& residual_out,
                                    cudaStream_t stream);

} // namespace ninfer::ops
