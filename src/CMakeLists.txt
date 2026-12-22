function(ninfer_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
    ${PROJECT_SOURCE_DIR}/third_party/utf8proc)
endfunction()

function(ninfer_cuda_archive target)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  # -lineinfo is for RelWithDebInfo / Debug (and benches). Release production
  # builds (Dockerfile, hot-patch) omit it to avoid extra device debug metadata.
  target_compile_options(${target} PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Release>>>:-lineinfo>)
endfunction()

# Device/tensor/layout/graph primitives and the model-independent request runtime.
add_library(ninfer_core STATIC
  core/arena.cu
  core/device.cu
  core/device_copy.cu
  core/stream_delay.cu
  core/dtype.cpp
  core/gdn_replay_records.cpp
  core/gdn_history.cpp
  core/cyclic_kv_cache.cpp
  core/paged_kv_cache.cpp
  core/paged_kv_scatter.cu
  core/linear_attention_state.cpp
  core/layout.cpp
  core/tensor.cpp
  core/host_memory.cpp
  core/paged_row_store.cpp
  core/decode_graph.cpp
  runtime/engine/admission_policy.cpp
  runtime/engine/kv_capacity.cpp
  runtime/engine/public_types.cpp
  runtime/engine/request_memory.cpp)
ninfer_internal_includes(ninfer_core)
ninfer_cuda_archive(ninfer_core)
target_link_libraries(ninfer_core
  PUBLIC CUDA::cudart CUDA::nvtx3
  PRIVATE Threads::Threads)

# Generic .ninfer framing, binding, and direct final materialization.
add_library(ninfer_artifact STATIC
  artifact/reader.cpp
  artifact/storage_layouts.cpp
  artifact/binder.cpp
  artifact/materializer.cpp
  artifact/typed_binding.cpp)
ninfer_internal_includes(ninfer_artifact)
target_link_libraries(ninfer_artifact
  PUBLIC ninfer_core
  PRIVATE Threads::Threads OpenSSL::Crypto)

# The warp-specialized SM120 kernel uses setmaxnreg to transfer registers from its
# producer warpgroup to its consumer warpgroups. Relocatable device code makes ptxas
# discard that contract, so this self-contained kernel is intentionally compiled in a
# non-RDC archive and called through a host launcher from ninfer_ops.
add_library(ninfer_nvfp4_tma STATIC
  ops/linear/nvfp4/nvfp4_w4a4_tma.cu
  ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_w4a4_tma.cu)
ninfer_internal_includes(ninfer_nvfp4_tma)
set_target_properties(ninfer_nvfp4_tma PROPERTIES
  CUDA_SEPARABLE_COMPILATION OFF
  CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
target_compile_options(ninfer_nvfp4_tma PRIVATE
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Release>>>:-lineinfo>)
target_link_libraries(ninfer_nvfp4_tma PRIVATE ninfer_core CUDA::cudart CUDA::cuda_driver)

# Shared mathematical Ops. The list is intentionally explicit: adding a
# source is a build-boundary decision, not an accidental recursive-glob side effect.
add_library(ninfer_ops STATIC
  ops/launcher/add_bias.cu
  ops/launcher/argmax.cu
  ops/launcher/nll_from_logits.cu
  ops/launcher/token_logprobs.cu
  ops/launcher/cast.cu
  ops/launcher/causal_conv1d.cu
  ops/launcher/embed_gather.cu
  ops/launcher/gdn_gating.cu
  ops/launcher/gelu.cu
  ops/launcher/swa.cu
  ops/launcher/gqa_attention_decode.cu
  ops/launcher/gqa_attention_decode_s3.cu
  ops/launcher/gqa_attention_prefill.cu
  ops/launcher/gqa_attention_prefill_s3.cu
  ops/launcher/gqa_attention_prefill_s3_tma.cu
  ops/launcher/gqa_attention_prefill_sparse.cu
  ops/launcher/l2norm.cu
  ops/launcher/layer_norm.cu
  ops/launcher/mtp_pack.cu
  ops/launcher/mtp_round.cu
  ops/launcher/speculative_round.cu
  ops/launcher/position.cu
  ops/launcher/prepare_ragged_prefix.cu
  ops/launcher/prepare_masked_block.cu
  ops/launcher/residual_add.cu
  ops/launcher/rmsnorm.cu
  ops/launcher/rmsnorm_i8g32.cu
  ops/launcher/residual_rmsnorm.cu
  ops/launcher/rope.cu
  ops/launcher/sampling.cu
  ops/launcher/grouped_dynamic_conv.cu
  ops/launcher/hyper_connection.cu
  ops/launcher/stream_mean.cu
  ops/launcher/dspark_draft_sample.cu
  ops/launcher/qsa.cu
  ops/launcher/bf16_projection.cu
  ops/launcher/moe_route.cu
  ops/launcher/moe_expert_cache.cu
  ops/launcher/moe_experts.cu
  ops/launcher/iq_clamped_experts.cu
  ops/launcher/iq_expert_partition.cu
  ops/launcher/moe_expert_partition.cu
  ops/launcher/ple.cu
  ops/launcher/dflash2_path_select.cu
  ops/launcher/scalar.cu
  ops/launcher/scatter.cu
  ops/launcher/sigmoid_gate_mul.cu
  ops/launcher/silu_and_mul.cu
  ops/launcher/vision_attention.cu
  ops/launcher/vision_pos_embed.cu
  # Gated DeltaNet Linear Attention core.
  ops/linear_attention/gated_delta_net/gated_delta_net.cpp
  ops/linear_attention/gated_delta_net/replay.cpp
  ops/linear_attention/gated_delta_net/recurrent.cu
  ops/linear_attention/gated_delta_net/history.cu
  ops/linear_attention/gated_delta_net/chunked/launch.cu
  ops/linear_attention/gated_delta_net/chunked/prepare_wy_wu.cu
  ops/linear_attention/gated_delta_net/chunked/state_passing.cu
  ops/linear_attention/gated_delta_net/chunked/output.cu
  ops/attn_input_proj/bf16/bf16_attn_input_decode.cu
  ops/attn_input_proj/bf16/bf16_attn_input_gemm_mma.cu
  ops/attn_input_proj/bf16/bf16_attn_input_plan.cpp
  ops/attn_input_proj/fp8/fp8_attn_input_decode.cu
  ops/attn_input_proj/fp8/fp8_attn_input_small_t.cu
  ops/attn_input_proj/fp8/fp8_attn_input_a16_small_t.cu
  ops/attn_input_proj/fp8/fp8_attn_input_a16_gemm.cu
  ops/attn_input_proj/fp8/fp8_attn_input_a8.cu
  ops/attn_input_proj/fp8/fp8_attn_input_plan.cpp
  ops/attn_input_proj/nvfp4/nvfp4_attn_input_decode.cu
  ops/attn_input_proj/nvfp4/nvfp4_attn_input_a16_mma.cu
  ops/attn_input_proj/nvfp4/nvfp4_attn_input_small_t.cu
  ops/attn_input_proj/nvfp4/nvfp4_attn_input_quantized.cu
  ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.cpp
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_decode.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_a16_mma.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_small_t.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_quantized.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.cpp
  ops/gdn_input_proj/fp8/fp8_gdn_input_decode.cu
  ops/gdn_input_proj/fp8/fp8_gdn_input_matrix.cu
  ops/gdn_input_proj/fp8/fp8_gdn_input_a8.cu
  ops/gdn_input_proj/fp8/fp8_gdn_input_plan.cpp
  ops/gdn_input_proj/fp8/fp8_gdn_conv_fused.cu
  ops/gdn_input_proj/fp8/fp8_gdn_conv_plan.cpp
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_record_a8.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_decode.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_plan.cpp
  ops/gdn_input_proj/gdn_projected_conv.cu
  ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_kernels.cu
  ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_plan.cpp
  ops/common/memory_evict.cu
  ops/linear/nvfp4/nvfp4_format.cpp
  ops/linear/nvfp4/nvfp4_gemv.cu
  ops/linear/nvfp4/nvfp4_small_t.cu
  ops/linear/nvfp4/nvfp4_w4a4.cu
  ops/linear/nvfp4/nvfp4_w4a8.cu
  ops/linear/nvfp4/nvfp4_dispatch.cpp
  ops/linear/q4/q4_small_t_mma.cu
  ops/linear/q4/q4_rowsplit_gemm_mma.cu
  ops/linear/q4/q4_rowsplit_gemm_simt.cu
  ops/linear/q4/q4_rowsplit_gemv.cu
  ops/linear/q4/q4_dispatch.cpp
  ops/linear/q5/q5_dispatch.cpp
  ops/linear/q5/q5_rowsplit_gemm_mma.cu
  ops/linear/q5/q5_rowsplit_gemm_simt.cu
  ops/linear_add/bf16/bf16_linear_add_decode.cu
  ops/linear_add/bf16/bf16_linear_add_gemm_mma.cu
  ops/linear_add/bf16/bf16_linear_add_plan.cpp
  ops/linear_add/fp8/fp8_linear_add_plan.cpp
  ops/linear_add/fp8/fp8_linear_add_decode.cu
  ops/linear_add/fp8/fp8_linear_add_small_t.cu
  ops/linear_add/fp8/fp8_linear_add_a8.cu
  ops/linear_add/nvfp4/nvfp4_linear_add_decode.cu
  ops/linear_add/nvfp4/nvfp4_linear_add_small_t.cu
  ops/linear_add/nvfp4/nvfp4_linear_add_quantized.cu
  ops/linear_add/nvfp4/nvfp4_linear_add_plan.cpp
  ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_decode.cu
  ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_small_t.cu
  ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_quantized.cu
  ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_plan.cpp
  ops/linear_swiglu/fp8/fp8_linear_swiglu_plan.cpp
  ops/linear_swiglu/fp8/fp8_linear_swiglu_decode.cu
  ops/linear_swiglu/fp8/fp8_linear_swiglu_small_t.cu
  ops/linear_swiglu/fp8/fp8_linear_swiglu_a8.cu
  ops/linear/q6/q6_dispatch.cpp
  ops/linear/q6/q6_rowsplit_gemm_mma.cu
  ops/linear/q6/q6_rowsplit_gemm_simt.cu
  ops/linear/w8/w8_rowsplit_gemm_mma.cu
  ops/linear/w8/w8_rowsplit_gemm_simt.cu
  ops/linear/w8/w8_small_t.cu
  ops/linear/w8/w8_dispatch.cpp
  ops/linear/s8/s8_a8_plan.cpp
  ops/linear/s8/s8_a8_linear.cu
  ops/linear_pair/w8/w8_pair_gemm_mma.cu
  ops/linear_pair/w8/w8_pair_plan.cpp
  ops/linear/linear.cpp
  ops/linear/linear_kv_projection.cpp
  ops/linear/nvfp4/nvfp4_kv_projection.cu
  ops/linear/fp8/fp8_format.cpp
  ops/linear/fp8/fp8_a16_small_t_mma.cu
  ops/linear/fp8/fp8_a16_gemm_mma.cu
  ops/linear/fp8/fp8_a16_mixer_out.cu
  ops/linear/fp8/fp8_a8.cu
  ops/linear/fp8/fp8_dispatch.cpp
  ops/wrapper/add_bias.cpp
  ops/wrapper/argmax.cpp
  ops/wrapper/nll_from_logits.cpp
  ops/wrapper/token_logprobs.cpp
  ops/wrapper/cast.cpp
  ops/wrapper/causal_conv1d_silu.cpp
  ops/wrapper/embedding.cpp
  ops/wrapper/grouped_linear.cpp
  ops/wrapper/i8g32_quantize.cpp
  ops/wrapper/clamped_swiglu.cpp
  ops/launcher/i8g32_quantize.cu
  ops/wrapper/sparse_mqa.cpp
  ops/launcher/sparse_mqa.cu
  ops/wrapper/mhc.cpp
  ops/launcher/mhc.cu
  ops/wrapper/sqrt_softplus_route.cpp
  ops/launcher/sqrt_softplus_route.cu
  ops/wrapper/gdn_gating.cpp
  ops/wrapper/gdn_gating_proj.cpp
  ops/wrapper/gdn_input_proj.cpp
  ops/wrapper/gelu.cpp
  ops/wrapper/swa.cpp
  ops/wrapper/gqa_attention.cpp
  ops/wrapper/normalized_rope_kv_append.cpp
  ops/launcher/normalized_rope_kv_append.cu
  ops/wrapper/attn_input_proj.cpp
  ops/wrapper/l2norm.cpp
  ops/wrapper/layer_norm.cpp
  ops/wrapper/linear_add.cpp
  ops/wrapper/linear_pair.cpp
  ops/wrapper/linear_swiglu.cpp
  ops/wrapper/mtp_fc.cpp
  ops/wrapper/mtp_pack.cpp
  ops/wrapper/mtp_round.cpp
  ops/wrapper/speculative_round.cpp
  ops/wrapper/position.cpp
  ops/wrapper/prepare_ragged_prefix.cpp
  ops/wrapper/prepare_masked_block.cpp
  ops/wrapper/residual_add.cpp
  ops/wrapper/rmsnorm.cpp
  ops/wrapper/rmsnorm_i8g32.cpp
  ops/wrapper/residual_rmsnorm.cpp
  ops/wrapper/rope.cpp
  ops/wrapper/sampling.cpp
  ops/wrapper/grouped_dynamic_conv.cpp
  ops/wrapper/hyper_connection.cpp
  ops/wrapper/stream_mean.cpp
  ops/wrapper/dspark_draft_sample.cpp
  ops/wrapper/qsa.cpp
  ops/wrapper/bf16_projection.cpp
  ops/wrapper/moe_route.cpp
  ops/wrapper/moe_expert_cache.cpp
  ops/wrapper/moe_experts.cpp
  ops/wrapper/iq_clamped_experts.cpp
  ops/wrapper/iq_expert_partition.cpp
  ops/wrapper/moe_expert_partition.cpp
  ops/wrapper/ple.cpp
  ops/wrapper/dflash2_path_select.cpp
  ops/wrapper/scalar.cpp
  ops/wrapper/scatter.cpp
  ops/wrapper/sigmoid_mul.cpp
  ops/wrapper/silu_mul.cpp
  ops/wrapper/vision_attention.cpp
  ops/wrapper/vision_pos_embed.cpp)
ninfer_internal_includes(ninfer_ops)
ninfer_cuda_archive(ninfer_ops)
target_link_libraries(ninfer_ops PUBLIC ninfer_core PRIVATE ninfer_nvfp4_tma)

# Product-independent text and media mechanisms.
add_library(ninfer_text STATIC
  text/byte_level_bpe.cpp
  text/json_input.cpp
  text/unicode.cpp
  ${PROJECT_SOURCE_DIR}/third_party/utf8proc/utf8proc.c)
ninfer_internal_includes(ninfer_text)

# Target-neutral token grammars over a tokenizer vocabulary: schema admission, compilation and
# packed-mask matching. CPU only.
add_library(ninfer_runtime_grammar STATIC runtime/grammar/token_grammar.cpp)
ninfer_internal_includes(ninfer_runtime_grammar)
target_link_libraries(ninfer_runtime_grammar PUBLIC ninfer_token_grammar PRIVATE ninfer_text)

add_library(ninfer_media_decode STATIC
  media/decode/decode.cpp)
ninfer_internal_includes(ninfer_media_decode)
target_link_libraries(ninfer_media_decode PRIVATE PkgConfig::FFMPEG)

if(NINFER_BUILD_MEDIA_ACQUIRE)
  # Product-only path/data/HTTP acquisition. No target package links this library.
  add_library(ninfer_media_acquire STATIC
    product/media_acquire/acquire.cpp)
  ninfer_internal_includes(ninfer_media_acquire)
  target_link_libraries(ninfer_media_acquire PRIVATE PkgConfig::LIBCURL)
endif()

if(NINFER_BUILD_PROMPT_INPUT)
  # Owning command-line message input shared by product entry points and target diagnostics.
  add_library(ninfer_product_prompt_input STATIC
    product/prompt_input/prompt_input.cpp)
  ninfer_internal_includes(ninfer_product_prompt_input)
  target_link_libraries(ninfer_product_prompt_input PRIVATE ninfer_media_acquire ninfer_text
    ninfer_artifact ninfer_deepseek_v4_1_flash_checkpoint)
endif()

# Host-only target admission is shared by Engine and product preflight; it links neither runtime.
add_library(ninfer_target_startup STATIC targets/startup_options.cpp)
ninfer_internal_includes(ninfer_target_startup)
if(NINFER_ENABLE_HIP_EXPERT_HELPER)
  # The two-helper role rule reads sysfs only, so admission resolves it before any device work.
  target_sources(ninfer_target_startup PRIVATE targets/expert_helper_roles.cpp)
  target_compile_definitions(ninfer_target_startup PUBLIC NINFER_ENABLE_HIP_EXPERT_HELPER)
endif()

if(NINFER_BUILD_APPS OR BUILD_TESTING)
  add_library(ninfer_product_startup STATIC product/startup_options.cpp)
  ninfer_internal_includes(ninfer_product_startup)
  target_link_libraries(ninfer_product_startup PUBLIC ninfer_target_startup PRIVATE ninfer_artifact)
  add_library(ninfer_product_load_progress STATIC
    product/load_progress/load_progress.cpp)
  ninfer_internal_includes(ninfer_product_load_progress)
endif()

# One cold closed registry plus the opaque public product Engine. Family and exact-target
# directories contribute their sources directly to this single compile owner below.
add_library(ninfer_engine STATIC
  targets/registry.cpp
  runtime/contract/generation_recovery.cpp
  runtime/contract/sampling.cpp
  runtime/engine/engine.cpp
  runtime/engine/recovery_prefill.cpp)
target_link_libraries(ninfer_engine PRIVATE ninfer_target_startup)
ninfer_internal_includes(ninfer_engine)
target_include_directories(ninfer_engine PUBLIC ${PROJECT_SOURCE_DIR}/include)

if(NINFER_ENABLE_HIP_EXPERT_HELPER)
  # CUDA and HIP sources stay in separate archives; only the opaque host interface crosses them.
  add_library(ninfer_hip_core STATIC
    core/hip_device.cpp
    core/expert_mailbox.hip)
  ninfer_hip_target(ninfer_hip_core)
  target_link_libraries(ninfer_hip_core PRIVATE hip::host)
  target_sources(ninfer_core PRIVATE
    core/expert_mailbox.cpp
    core/expert_mailbox.cu)
  target_link_libraries(ninfer_core PRIVATE ninfer_hip_core)

  # gfx1201 HIP Ops of the second-GPU expert helpers (cmake/hip_expert_helper.cmake): Flash-Next's
  # moe_helper_experts and DeepSeek-V4.1-Flash's iq_clamped_experts_helper.
  add_library(ninfer_hip_ops STATIC
    ops/r9700/iq_clamped_experts_helper.hip
    ops/r9700/iq_clamped_experts_helper_combined.hip
    ops/r9700/iq_clamped_experts_helper_mixed.hip
    ops/r9700/iq_clamped_experts_helper_vq4b6.hip
    ops/r9700/iq_clamped_experts_helper_vq4b7.hip
    ops/r9700/moe_helper_experts.hip
    ops/r9700/moe_helper_experts_grouped.hip)
  ninfer_hip_target(ninfer_hip_ops)
  target_link_libraries(ninfer_hip_ops PRIVATE ninfer_hip_core)
  target_include_directories(ninfer_hip_ops PUBLIC ${PROJECT_SOURCE_DIR}/include)
endif()

# Target-neutral expert offload (runtime/expert_offload): residency, slot directories, movement
# policy, round timing and side tables always; the R9700 helper set, its rounds and the movement
# executor with the HIP expert helper.
add_library(ninfer_expert_offload STATIC
  runtime/expert_offload/expert_directory.cpp
  runtime/expert_offload/expert_movement_policy.cpp
  runtime/expert_offload/expert_residency.cpp
  runtime/expert_offload/expert_route_profile.cpp
  runtime/expert_offload/expert_side_table.cpp
  runtime/expert_offload/moe_residency_entries.cpp
  runtime/expert_offload/partial_fault.cpp
  runtime/expert_offload/round_timing.cpp)
ninfer_internal_includes(ninfer_expert_offload)
target_link_libraries(ninfer_expert_offload PUBLIC ninfer_core ninfer_ops)
if(NINFER_ENABLE_HIP_EXPERT_HELPER)
  add_library(ninfer_expert_offload_hip STATIC runtime/expert_offload/expert_helper.hip)
  ninfer_hip_target(ninfer_expert_offload_hip)
  target_link_libraries(ninfer_expert_offload_hip PRIVATE ninfer_hip_core ninfer_hip_ops)
  target_sources(ninfer_expert_offload PRIVATE
    runtime/expert_offload/expert_bank_check.cpp
    runtime/expert_offload/expert_helper.cpp
    runtime/expert_offload/expert_helper_placement.cpp
    runtime/expert_offload/expert_helper_set.cpp
    runtime/expert_offload/expert_helper_custom_banks.cpp
    runtime/expert_offload/expert_helper_upload.cpp
    runtime/expert_offload/expert_device_movement.cpp
    runtime/expert_offload/expert_movement.cpp
    runtime/expert_offload/expert_movement_cuda_hip.cpp)
  # Residency's helper-mode paths; no offload header changes layout with it.
  target_compile_definitions(ninfer_expert_offload PRIVATE NINFER_ENABLE_HIP_EXPERT_HELPER)
  target_link_libraries(ninfer_expert_offload PRIVATE ninfer_expert_offload_hip ninfer_target_startup)
endif()

# The speculation log (runtime/speculation/speculation_log.h): the JSONL writer thread that
# speculative targets submit their round, timing and request records to.
find_package(Threads REQUIRED)
add_library(ninfer_speculation_log STATIC runtime/speculation/speculation_log.cpp)
ninfer_internal_includes(ninfer_speculation_log)
target_link_libraries(ninfer_speculation_log PUBLIC Threads::Threads)

# Target-neutral host KV tiers (runtime/kv_tiers): the pinned RAM tier and the SSD tier (entry
# index, LRU, pinned arena, spill worker and file format), their prefix identities and reuse
# readiness. They depend on core containers only; targets supply their identity codecs and
# continuation images.
add_library(ninfer_kv_tiers STATIC
  runtime/kv_tiers/host_tiers.cpp
  runtime/kv_tiers/kv_disk_cache.cpp
  runtime/kv_tiers/kv_ram_cache.cpp
  runtime/kv_tiers/prefix_identity.cpp
  runtime/kv_tiers/ram_store.cpp)
ninfer_internal_includes(ninfer_kv_tiers)
target_include_directories(ninfer_kv_tiers PRIVATE ${ZSTD_INCLUDE_DIRS})
if(ZSTD_CFLAGS_OTHER)
  target_compile_options(ninfer_kv_tiers PRIVATE ${ZSTD_CFLAGS_OTHER})
endif()
target_link_libraries(ninfer_kv_tiers PUBLIC ninfer_core PRIVATE ${ZSTD_LIBRARIES})

add_subdirectory(targets/qwen3_6)
add_subdirectory(targets/qwen3_6_27b)
add_subdirectory(targets/qwen3_8_flash_next)
add_subdirectory(targets/deepseek_v4_1_flash)

target_link_libraries(ninfer_engine
  PRIVATE
    ninfer_artifact
    ninfer_core
    ninfer_kv_tiers
    ninfer_ops
    ninfer_text
    ninfer_runtime_grammar
    ninfer_media_decode)
add_library(ninfer::engine ALIAS ninfer_engine)

if(NINFER_BUILD_SERVE)
  # HTTP protocol/product adapter. No serving header is part of the public API.
  add_library(ninfer_serve STATIC
    serve/json_input.cpp
    serve/openai_schema.cpp
    serve/responses_schema.cpp
    serve/anthropic_schema.cpp
    serve/response_store.cpp
    serve/translate.cpp
    serve/console_log.cpp
    serve/generation_service.cpp
    serve/request_log.cpp
    serve/metrics.cpp
    serve/http_server.cpp
    serve/responses_http.cpp
    serve/serve_options.cpp)
  ninfer_internal_includes(ninfer_serve)
  target_include_directories(ninfer_serve PRIVATE
    ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
  target_link_libraries(ninfer_serve
    PUBLIC ninfer_engine Threads::Threads
    PRIVATE ninfer_media_acquire ninfer_text CUDA::cudart)
endif()
