#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstdint>
#include <span>

namespace ninfer::ops {

// Mistral 5 Nano's wide residual: three BF16 streams of H = 3072 values per token, stored
// stream-major within a token as one contiguous BF16 tensor [H,3,T] (Tensor ne {H, 3, T}).
inline constexpr std::int32_t kWideResidualStreams = 3;
inline constexpr std::int32_t kWideResidualHidden  = 3072;
// The checkpoint's retention bound (params residual.wide_residual.retention.max_forget) and its
// RMSNorm epsilon (params norm_eps).
inline constexpr float kWideResidualMaxForget = 0.1F;
inline constexpr float kWideResidualNormEps   = 1.0e-5F;

/**
 * Op: wide_residual_broadcast
 *
 * streams[d,i,t] = embedding[d,t] for every stream i. embedding is BF16 [3072,T] and streams BF16
 * [3072,3,T], T >= 1, both contiguous, 16-byte aligned and disjoint. Exact copy; no workspace.
 * Invalid arguments throw std::invalid_argument before any work is queued. Asynchronous on stream
 * and graph-capturable for a fixed T.
 */
void wide_residual_broadcast(const Tensor& embedding, Tensor& streams, cudaStream_t stream);

/**
 * Op: wide_residual_read
 *
 * One reader of the wide residual: a sigmoid-gated mix of the streams, cast to BF16, then RMSNorm.
 * For each token t of streams S [3072,3,T]:
 *
 *   m[d]      = BF16_rn(sum_i sigmoid(logits[i]) * S[d,i,t])            (a semantic cast)
 *   inv       = 1 / sqrt((1/3072) sum_d m[d]^2 + 1e-5)
 *   x[d,t]    = m[d] * inv * norm[d]                                    BF16 [3072,T]
 *
 * logits is FP32 [3] and norm the plain (not zero-centered) BF16 [3072] weight. The oracle
 * evaluates the mix in FP64 before its BF16 cast and the norm in FP64 from that cast. The
 * implementation forms the mix in FP32, so a mix within FP32 error of a BF16 rounding midpoint
 * may round to the other neighbour; the criterion allows that one-ulp flip and the output's own
 * rounding. Tokens are independent.
 *
 * streams, norm and x are contiguous and 16-byte aligned; logits is a contiguous device tensor.
 * x is disjoint from every input, and no input is written while the call runs. T >= 1. No
 * workspace. Invalid arguments throw std::invalid_argument before any work is queued.
 * Asynchronous on stream and graph-capturable for a fixed T and fixed addresses.
 */
void wide_residual_read(const Tensor& streams, const Tensor& logits, const Tensor& norm, Tensor& x,
                        cudaStream_t stream);

/**
 * Op: wide_residual_write
 *
 * One writer of the wide residual: each stream decays by its retention and adds the gated update.
 * With omega_i = 2 sigmoid(write_logits[i]) and rho_i = 1 - 0.1 sigmoid(-retention_logits[i]):
 *
 *   u[d,t]             = update[d,t] + second_update[d,t]   (FP32; second_update optional)
 *   streams_out[d,i,t] = BF16_rn(rho_i * streams[d,i,t] + omega_i * u[d,t])
 *
 * The second update carries the MoE's shared-expert output beside its routed output, which the
 * model sums before the write. update and second_update are BF16 [3072,T]; second_update is empty
 * (null data) when absent. write_logits and retention_logits are FP32 [3]. The oracle evaluates
 * the formula in FP64 from the represented inputs; the BF16 output's criterion covers its one
 * rounding and the FP32 arithmetic of the implementation.
 *
 * streams and streams_out are BF16 [3072,3,T] and may alias exactly; otherwise streams_out is
 * disjoint from every input. update and second_update are disjoint from streams_out. Every
 * activation tensor is contiguous and 16-byte aligned; the logits are contiguous device tensors.
 * T >= 1. No workspace. Invalid arguments throw std::invalid_argument before any work is queued.
 * Asynchronous on stream and graph-capturable for a fixed T and fixed addresses.
 */
void wide_residual_write(const Tensor& streams, const Tensor& update, const Tensor& second_update,
                         const Tensor& write_logits, const Tensor& retention_logits,
                         Tensor& streams_out, cudaStream_t stream);

// The most readers one wide_residual_write_read serves.
inline constexpr std::int32_t kWideResidualMaxReaders = 2;

// One reader's operands, as those of wide_residual_read.
struct WideResidualReader {
    Tensor logits; // FP32 [3]
    Tensor norm;   // BF16 [3072]
    Tensor x;      // BF16 [3072,T], the reader's output
};

/**
 * Op: wide_residual_write_read
 *
 * wide_residual_write, then wide_residual_read of streams_out for each of one to
 * kWideResidualMaxReaders readers, in one kernel. The readers see the BF16 values that
 * streams_out holds, so every output has the bits that the separate calls give, and the
 * criteria of those Ops apply.
 *
 * Shapes, alignment and aliasing are those of the two Ops; in addition every reader's x is disjoint
 * from every other operand of the call. No workspace. Invalid arguments throw std::invalid_argument
 * before any work is queued. Asynchronous on stream and graph-capturable for a fixed T and fixed
 * addresses.
 */
void wide_residual_write_read(const Tensor& streams, const Tensor& update,
                              const Tensor& second_update, const Tensor& write_logits,
                              const Tensor& retention_logits, Tensor& streams_out,
                              std::span<const WideResidualReader> readers, cudaStream_t stream);

} // namespace ninfer::ops
