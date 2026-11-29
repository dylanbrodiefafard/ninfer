# DeepSeek-V4.1-Flash M0.6 kernel prototypes (plans/deepseek-v4.1-flash.md §8.1): measurement
# tools on synthetic codes, not product code. deepseek_m0_cpu_check needs no GPU. The gfx1201 IQ
# expert kernels are the product Op iq_clamped_experts_helper (src/ops/r9700, with its bench in
# bench/ops/r9700).

add_library(deepseek_m0_host STATIC m0_host.cpp)
target_include_directories(deepseek_m0_host PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(deepseek_m0_host PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(deepseek_m0_host PUBLIC cxx_std_20)

add_executable(deepseek_m0_cpu_check m0_cpu_check.cpp)
target_link_libraries(deepseek_m0_cpu_check PRIVATE deepseek_m0_host)

add_executable(deepseek_m0_iq_experts_sm120 iq_experts_sm120.cu)
target_link_libraries(deepseek_m0_iq_experts_sm120 PRIVATE deepseek_m0_host CUDA::cudart)
target_compile_options(deepseek_m0_iq_experts_sm120 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(deepseek_m0_q5k_dense_sm120 q5k_dense_sm120.cu)
target_link_libraries(deepseek_m0_q5k_dense_sm120 PRIVATE deepseek_m0_host CUDA::cudart)
target_compile_options(deepseek_m0_q5k_dense_sm120 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
