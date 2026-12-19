#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// The registered FP8 vocabulary heads ([248320,5120], [248320,2560] and [248320,2048]). The small-T
// MMA serves T in [kFp8VocabularyFirstA16SmallTMmaT, kFp8VocabularyLastA16SmallTMmaT] and the GEMM
// every T >= kFp8VocabularyFirstA16GemmT; other problems or widths throw std::invalid_argument.
void launch_fp8_vocabulary_a16_small_t(const Tensor& x, const Weight& weight, Tensor& out,
                                       cudaStream_t stream);
void launch_fp8_vocabulary_a16_gemm(const Tensor& x, const Weight& weight, Tensor& out,
                                    cudaStream_t stream);

// The GDN/attention outputs of Qwen3.8-Flash-Next [2560,6144] and Qwen4-35B-A3B [2048,4096] at
// every positive T with BF16 activations; another problem or a non-positive T throws
// std::invalid_argument.
void launch_fp8_mixer_out(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream);

// The registered MXFP8 problems (mxfp8_config.h) at every positive T with BF16 activations;
// another problem or a non-positive T throws std::invalid_argument.
void launch_mxfp8_linear(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail
