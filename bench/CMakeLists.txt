function(ninfer_add_op_bench name)
  cmake_parse_arguments(arg "" "" "SOURCES" ${ARGN})
  add_executable(${name} ${arg_SOURCES})
  target_include_directories(${name} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/ops
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(${name} PRIVATE ninfer_ops)
  # Benches keep -lineinfo even under Release for nsys/ncu correlation.
  target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endfunction()

ninfer_add_op_bench(ninfer_silu_mul_bench SOURCES ops/silu_mul_bench.cu)
ninfer_add_op_bench(ninfer_residual_add_bench SOURCES ops/residual_add_bench.cu)
ninfer_add_op_bench(ninfer_sigmoid_mul_bench SOURCES ops/sigmoid_mul_bench.cu)
ninfer_add_op_bench(ninfer_rmsnorm_bench SOURCES ops/rmsnorm_bench.cu)
ninfer_add_op_bench(ninfer_dual_rmsnorm_bench SOURCES ops/dual_rmsnorm_bench.cu)
ninfer_add_op_bench(ninfer_linear_kv_projection_bench SOURCES ops/linear_kv_projection_bench.cu)
ninfer_add_op_bench(ninfer_normalized_rope_kv_append_bench
  SOURCES ops/normalized_rope_kv_append_bench.cpp)
target_include_directories(ninfer_normalized_rope_kv_append_bench PRIVATE ${PROJECT_SOURCE_DIR}/tests)
ninfer_add_op_bench(ninfer_residual_rmsnorm_bench SOURCES ops/residual_rmsnorm_bench.cu)
ninfer_add_op_bench(ninfer_grouped_dynamic_conv_bench
  SOURCES ops/grouped_dynamic_conv_bench.cu)
ninfer_add_op_bench(ninfer_l2norm_bench SOURCES ops/l2norm_bench.cu)
ninfer_add_op_bench(ninfer_gdn_gating_bench SOURCES ops/gdn_gating_bench.cu)
ninfer_add_op_bench(ninfer_gdn_gating_proj_bench SOURCES ops/gdn_gating_proj_bench.cu)
ninfer_add_op_bench(ninfer_gated_delta_net_bench SOURCES ops/gated_delta_net_bench.cu)
ninfer_add_op_bench(ninfer_gdn_replay_bench SOURCES ops/gdn_replay_bench.cu)
ninfer_add_op_bench(ninfer_rope_bench SOURCES ops/rope_bench.cu)
ninfer_add_op_bench(ninfer_add_bias_bench SOURCES ops/add_bias_bench.cu)
ninfer_add_op_bench(ninfer_gelu_bench SOURCES ops/gelu_bench.cu)
ninfer_add_op_bench(ninfer_layer_norm_bench SOURCES ops/layer_norm_bench.cu)
ninfer_add_op_bench(ninfer_vision_pos_embed_bench SOURCES ops/vision_pos_embed_bench.cu)
ninfer_add_op_bench(ninfer_scatter_bench SOURCES ops/scatter_bench.cu)
ninfer_add_op_bench(ninfer_packed_softmax_attention_bench
  SOURCES ops/packed_softmax_attention_bench.cu)
ninfer_add_op_bench(ninfer_embedding_bench SOURCES ops/embedding_bench.cu)
ninfer_add_op_bench(ninfer_position_bench SOURCES ops/position_bench.cu)
ninfer_add_op_bench(ninfer_cast_bench SOURCES ops/cast_bench.cu)
ninfer_add_op_bench(ninfer_argmax_bench SOURCES ops/argmax_bench.cu)
ninfer_add_op_bench(ninfer_token_logprobs_bench SOURCES ops/token_logprobs_bench.cu)
ninfer_add_op_bench(ninfer_causal_conv1d_silu_bench SOURCES ops/causal_conv1d_silu_bench.cu)
ninfer_add_op_bench(ninfer_linear_bench SOURCES ops/linear_bench.cu)
ninfer_add_op_bench(ninfer_s8_a8_bench SOURCES ops/s8_a8_bench.cu)
ninfer_add_op_bench(ninfer_iq_clamped_experts_bench SOURCES ops/iq_clamped_experts_bench.cu)
ninfer_add_op_bench(ninfer_gdn_input_proj_bench SOURCES ops/gdn_input_proj_bench.cu)
ninfer_add_op_bench(ninfer_gdn_input_proj_conv_snapshot_bench
  SOURCES ops/gdn_input_proj_conv_snapshot_bench.cu)
ninfer_add_op_bench(ninfer_attn_input_proj_bench SOURCES ops/attn_input_proj_bench.cu)
ninfer_add_op_bench(ninfer_nvfp4_linear_swiglu_bench SOURCES ops/nvfp4_linear_swiglu_bench.cu)
# Curated NVFP4 decode T=4 harnesses (ninfer/bench/PERF_LANDS.md). Superseded
# sweeps live in ops/_archive/ and are not built.
ninfer_add_op_bench(ninfer_nvfp4_swiglu_t4_explore_v5
  SOURCES ops/nvfp4_swiglu_t4_explore_v5.cu)
ninfer_add_op_bench(ninfer_nvfp4_mlp_pair_ncu_v5
  SOURCES ops/nvfp4_mlp_pair_ncu_v5.cu)
ninfer_add_op_bench(ninfer_nvfp4_swiglu_w4a4_tile_v5
  SOURCES ops/nvfp4_swiglu_w4a4_tile_v5.cu)
ninfer_add_op_bench(ninfer_bf16_linear_add_bench SOURCES ops/bf16_linear_add_bench.cu)
ninfer_add_op_bench(ninfer_nvfp4_linear_add_bench SOURCES ops/nvfp4_linear_add_bench.cu)
ninfer_add_op_bench(ninfer_causal_softmax_attention_bench
  SOURCES ops/causal_softmax_attention_bench.cu)
ninfer_add_op_bench(ninfer_gqa_attention_nvfp4s3_bench
  SOURCES ops/gqa_attention_nvfp4s3_bench.cu)
ninfer_add_op_bench(ninfer_gqa_attention_nvfp4_sparse_bench
  SOURCES ops/gqa_attention_nvfp4_sparse_bench.cu)
ninfer_add_op_bench(ninfer_gqa_attention_nvfp4s3_tma_bench
  SOURCES ops/gqa_attention_nvfp4s3_tma_bench.cu)
ninfer_add_op_bench(ninfer_gqa_attention_decode_nvfp4s3_bench
  SOURCES ops/gqa_attention_decode_nvfp4s3_bench.cu)
ninfer_add_op_bench(ninfer_gqa_attention_decode_nvfp4_bench
  SOURCES ops/gqa_attention_decode_nvfp4_bench.cu)
ninfer_add_op_bench(ninfer_sliding_window_attention_bench
  SOURCES ops/sliding_window_attention_bench.cu)
ninfer_add_op_bench(ninfer_kv_cache_append_bench SOURCES ops/kv_cache_append_bench.cu)
ninfer_add_op_bench(ninfer_prepare_masked_block_bench
  SOURCES ops/prepare_masked_block_bench.cu)
ninfer_add_op_bench(ninfer_sampling_select_bench SOURCES ops/sampling_select_bench.cu)
ninfer_add_op_bench(ninfer_linear_pair_bench SOURCES ops/linear_pair_bench.cu)
ninfer_add_op_bench(ninfer_mtp_pack_bench SOURCES ops/mtp_pack_bench.cu)
ninfer_add_op_bench(ninfer_proposal_remap_bench SOURCES ops/proposal_remap_bench.cu)
ninfer_add_op_bench(ninfer_dflash2_path_select_bench SOURCES ops/dflash2_path_select_bench.cu)
ninfer_add_op_bench(ninfer_moe_experts_bench SOURCES ops/moe_experts_bench.cu)
ninfer_add_op_bench(ninfer_qsa_bench SOURCES ops/qsa_bench.cpp)
ninfer_add_op_bench(ninfer_sparse_mqa_bench SOURCES ops/sparse_mqa_bench.cu)
ninfer_add_op_bench(ninfer_lane_batched_state_bench SOURCES ops/lane_batched_state_bench.cu)
ninfer_add_op_bench(ninfer_hyper_connection_bench SOURCES ops/hyper_connection_bench.cu)
ninfer_add_op_bench(ninfer_bf16_projection_bench SOURCES ops/bf16_projection_bench.cpp)
ninfer_add_op_bench(ninfer_stream_mean_bench SOURCES ops/stream_mean_bench.cu)

# Hardware calibration probe, not an Op bench. Times register-only production MMA
# atoms so tools/kdev bound can set t_issue. See docs/maintainer/kernel-iteration.md.
add_executable(ninfer_mma_issue_probe ${PROJECT_SOURCE_DIR}/tools/mma_issue_probe.cu)
target_include_directories(ninfer_mma_issue_probe PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(ninfer_mma_issue_probe PRIVATE CUDA::cudart)
target_compile_options(ninfer_mma_issue_probe PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

# End-to-end product benchmark: public Engine API and native .ninfer artifacts only.
add_executable(ninfer_bench targets/qwen3_6_27b/ninfer_bench.cpp targets/qwen3_6_27b/ninfer_bench_support.cpp)
target_include_directories(ninfer_bench PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party)
target_compile_definitions(ninfer_bench PRIVATE NINFER_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_link_libraries(ninfer_bench PRIVATE ninfer_engine CUDA::cudart)

add_subdirectory(deepseek_m0)

if(NINFER_ENABLE_HIP_EXPERT_HELPER)
  add_executable(ninfer_iq_clamped_experts_helper_bench ops/r9700/iq_clamped_experts_helper_bench.hip)
  ninfer_hip_target(ninfer_iq_clamped_experts_helper_bench)
  target_link_libraries(ninfer_iq_clamped_experts_helper_bench PRIVATE ninfer_hip_ops)

  add_executable(ninfer_moe_helper_experts_bench ops/r9700/moe_helper_experts_bench.hip)
  ninfer_hip_target(ninfer_moe_helper_experts_bench)
  target_link_libraries(ninfer_moe_helper_experts_bench PRIVATE ninfer_hip_ops)

  # Hardware calibration probe of the expert mailbox's host <-> R9700 copies, not an Op bench.
  add_executable(ninfer_expert_helper_link_probe ${PROJECT_SOURCE_DIR}/tools/expert_helper_link_probe.hip)
  ninfer_hip_target(ninfer_expert_helper_link_probe)
  target_link_libraries(ninfer_expert_helper_link_probe PRIVATE ninfer_hip_core)

  # Decode rounds beside a prefill chunk on one card (out/tmp-overlap-probe/RUN.md).
  add_executable(ninfer_deepseek_overlap_r9700 deepseek_overlap/overlap_r9700.hip)
  ninfer_hip_target(ninfer_deepseek_overlap_r9700)
  target_include_directories(ninfer_deepseek_overlap_r9700 PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(ninfer_deepseek_overlap_r9700 PRIVATE ninfer_hip_ops)
  ninfer_add_op_bench(ninfer_deepseek_overlap_5090 SOURCES deepseek_overlap/overlap_5090.cu)
  target_include_directories(ninfer_deepseek_overlap_5090 PRIVATE ${PROJECT_SOURCE_DIR})
endif()
