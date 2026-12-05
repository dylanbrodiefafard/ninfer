#include "ops/gdn_input_proj/gdn_projected_conv.h"

#include "core/device.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ops/gdn_input_proj/gdn_conv.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// Grid (ceil(Channels / blockDim.x), B), one thread per channel row of batch row blockIdx.y; the
// thread walks the row's W columns in order with its three-tap history in registers. No shared
// memory or barrier. state_read is not __restrict__: a snapshot Publish writes the same pool,
// although only to the channel element its own thread has already loaded.
template <int Channels, int QueryRows, int KeyRows, int ValueRows, int StaticWidth, class Publish>
__global__ void gdn_projected_conv_kernel(
    const __nv_bfloat16* __restrict__ projected, const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* state_read, const std::int32_t* __restrict__ valid_columns,
    const std::int32_t* __restrict__ initial_state_slots, __nv_bfloat16* __restrict__ query,
    __nv_bfloat16* __restrict__ key, __nv_bfloat16* __restrict__ value, std::int32_t width,
    Publish publish) {
    static_assert(Channels == QueryRows + KeyRows + ValueRows);
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= Channels) { return; }
    const std::int32_t batch = static_cast<std::int32_t>(blockIdx.y);
    if constexpr (StaticWidth != 0) { width = StaticWidth; }

    std::int32_t valid                 = valid_columns == nullptr ? width : valid_columns[batch];
    valid                              = valid < 0 ? 0 : (valid > width ? width : valid);
    constexpr std::int64_t slot_stride = static_cast<std::int64_t>(Channels) * 3;
    const std::int64_t initial_base =
        static_cast<std::int64_t>(initial_state_slots[batch]) * slot_stride;
    float s0       = __bfloat162float(state_read[initial_base + row]);
    float s1       = __bfloat162float(state_read[initial_base + Channels + row]);
    float s2       = __bfloat162float(state_read[initial_base + 2LL * Channels + row]);
    const float w0 = __bfloat162float(conv_weight[row]);
    const float w1 = __bfloat162float(conv_weight[Channels + row]);
    const float w2 = __bfloat162float(conv_weight[2LL * Channels + row]);
    const float w3 = __bfloat162float(conv_weight[3LL * Channels + row]);

    for (std::int32_t token = 0; token < width; ++token) {
        const std::int64_t column = static_cast<std::int64_t>(batch) * width + token;
        if (token >= valid) {
            if (row < QueryRows) {
                query[column * QueryRows + row] = __float2bfloat16_rn(0.0F);
            } else if (row < QueryRows + KeyRows) {
                key[column * KeyRows + row - QueryRows] = __float2bfloat16_rn(0.0F);
            } else {
                value[column * ValueRows + row - QueryRows - KeyRows] = __float2bfloat16_rn(0.0F);
            }
            continue;
        }

        const float p              = __bfloat162float(projected[column * Channels + row]);
        float conv                 = fmaf(w0, s0, 0.0F);
        conv                       = fmaf(w1, s1, conv);
        conv                       = fmaf(w2, s2, conv);
        conv                       = fmaf(w3, p, conv);
        const __nv_bfloat16 output = __float2bfloat16_rn(silu(conv));
        if (row < QueryRows) {
            query[column * QueryRows + row] = output;
        } else if (row < QueryRows + KeyRows) {
            key[column * KeyRows + row - QueryRows] = output;
        } else {
            value[column * ValueRows + row - QueryRows - KeyRows] = output;
        }
        publish.publish(token, batch, row, s1, s2, p);
        s0 = s1;
        s1 = s2;
        s2 = p;
    }
}

template <int Channels, int QueryRows, int KeyRows, int ValueRows, class Publish>
__global__ void gdn_projected_conv_parent_kernel(
    const __nv_bfloat16* __restrict__ projected, const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* __restrict__ state_read, const std::int32_t* __restrict__ valid_columns,
    const std::int32_t* __restrict__ initial_state_slots,
    const std::int32_t* __restrict__ parent_index, __nv_bfloat16* __restrict__ query,
    __nv_bfloat16* __restrict__ key, __nv_bfloat16* __restrict__ value, std::int32_t width,
    Publish publish) {
    static_assert(Channels == QueryRows + KeyRows + ValueRows);
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= Channels) { return; }
    const std::int32_t batch = static_cast<std::int32_t>(blockIdx.y);

    std::int32_t valid                 = valid_columns == nullptr ? width : valid_columns[batch];
    valid                              = valid < 0 ? 0 : (valid > width ? width : valid);
    constexpr std::int64_t slot_stride = static_cast<std::int64_t>(Channels) * 3;
    const std::int64_t initial_base =
        static_cast<std::int64_t>(initial_state_slots[batch]) * slot_stride;
    const float checkpoint0 = __bfloat162float(state_read[initial_base + row]);
    const float checkpoint1 = __bfloat162float(state_read[initial_base + Channels + row]);
    const float checkpoint2 = __bfloat162float(state_read[initial_base + 2LL * Channels + row]);
    const float w0          = __bfloat162float(conv_weight[row]);
    const float w1          = __bfloat162float(conv_weight[Channels + row]);
    const float w2          = __bfloat162float(conv_weight[2LL * Channels + row]);
    const float w3          = __bfloat162float(conv_weight[3LL * Channels + row]);

    float saved0[16];
    float saved1[16];
    float saved2[16];
    for (std::int32_t token = 0; token < width; ++token) {
        const std::int64_t column = static_cast<std::int64_t>(batch) * width + token;
        if (token >= valid) {
            if (row < QueryRows) {
                query[column * QueryRows + row] = __float2bfloat16_rn(0.0F);
            } else if (row < QueryRows + KeyRows) {
                key[column * KeyRows + row - QueryRows] = __float2bfloat16_rn(0.0F);
            } else {
                value[column * ValueRows + row - QueryRows - KeyRows] = __float2bfloat16_rn(0.0F);
            }
            continue;
        }

        const std::int32_t parent = parent_index[column];
        float s0;
        float s1;
        float s2;
        if (parent < 0) {
            s0 = checkpoint0;
            s1 = checkpoint1;
            s2 = checkpoint2;
        } else {
            s0 = saved0[parent];
            s1 = saved1[parent];
            s2 = saved2[parent];
        }

        const float p              = __bfloat162float(projected[column * Channels + row]);
        float conv                 = fmaf(w0, s0, 0.0F);
        conv                       = fmaf(w1, s1, conv);
        conv                       = fmaf(w2, s2, conv);
        conv                       = fmaf(w3, p, conv);
        const __nv_bfloat16 output = __float2bfloat16_rn(silu(conv));
        if (row < QueryRows) {
            query[column * QueryRows + row] = output;
        } else if (row < QueryRows + KeyRows) {
            key[column * KeyRows + row - QueryRows] = output;
        } else {
            value[column * ValueRows + row - QueryRows - KeyRows] = output;
        }
        publish.publish(token, batch, row, s1, s2, p);
        saved0[token] = s1;
        saved1[token] = s2;
        saved2[token] = p;
    }
}

template <int Channels, int QueryRows, int KeyRows, int ValueRows, class Publish>
void launch(const Tensor& projected, const Tensor& conv_weight, const Tensor& state_read,
            const Tensor& valid_columns, const Tensor& initial_state_slots,
            const std::int32_t* parent_index, Tensor& query, Tensor& key, Tensor& value,
            Publish publish, cudaStream_t stream) {
    constexpr int kDefaultThreads = 256;
    const std::int32_t width      = projected.ne[1];
    const std::int32_t batch      = projected.ne[2];
    const std::int32_t* valid_ptr = valid_columns.data == nullptr
                                        ? nullptr
                                        : static_cast<const std::int32_t*>(valid_columns.data);
    const auto* projected_ptr     = static_cast<const __nv_bfloat16*>(projected.data);
    const auto* weight_ptr        = static_cast<const __nv_bfloat16*>(conv_weight.data);
    const auto* state_ptr         = static_cast<const __nv_bfloat16*>(state_read.data);
    const auto* initial_ptr       = static_cast<const std::int32_t*>(initial_state_slots.data);
    auto* query_ptr               = static_cast<__nv_bfloat16*>(query.data);
    auto* key_ptr                 = static_cast<__nv_bfloat16*>(key.data);
    auto* value_ptr               = static_cast<__nv_bfloat16*>(value.data);

    if (parent_index != nullptr) {
        const dim3 grid((Channels + kDefaultThreads - 1) / kDefaultThreads,
                        static_cast<unsigned>(batch));
        gdn_projected_conv_parent_kernel<Channels, QueryRows, KeyRows, ValueRows>
            <<<grid, kDefaultThreads, 0, stream>>>(projected_ptr, weight_ptr, state_ptr, valid_ptr,
                                                   initial_ptr, parent_index, query_ptr, key_ptr,
                                                   value_ptr, width, publish);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (width == 4 && batch == 1) {
        constexpr int kT4Threads = 64;
        gdn_projected_conv_kernel<Channels, QueryRows, KeyRows, ValueRows, 4>
            <<<(Channels + kT4Threads - 1) / kT4Threads, kT4Threads, 0, stream>>>(
                projected_ptr, weight_ptr, state_ptr, valid_ptr, initial_ptr, query_ptr, key_ptr,
                value_ptr, width, publish);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 grid((Channels + kDefaultThreads - 1) / kDefaultThreads,
                    static_cast<unsigned>(batch));
    gdn_projected_conv_kernel<Channels, QueryRows, KeyRows, ValueRows, 0>
        <<<grid, kDefaultThreads, 0, stream>>>(projected_ptr, weight_ptr, state_ptr, valid_ptr,
                                               initial_ptr, query_ptr, key_ptr, value_ptr, width,
                                               publish);
    CUDA_CHECK(cudaGetLastError());
}

template <class Publish>
void dispatch(const Tensor& projected, const Tensor& conv_weight, const Tensor& state_read,
              const Tensor& valid_columns, const Tensor& initial_state_slots,
              const std::int32_t* parent_index, Tensor& query, Tensor& key, Tensor& value,
              Publish publish, cudaStream_t stream) {
    const auto matches = [&](const GdnInputGeometry& layout) {
        return projected.ne[0] == layout.channels() && query.ne[0] == layout.query_rows &&
               key.ne[0] == layout.key_rows && value.ne[0] == layout.value_rows;
    };
    // The 27B and Flash-Next layouts share one channel split.
    static_assert(k27bGdnInput.channels() == kFlashNextGdnInput.channels() &&
                  k27bGdnInput.value_rows == kFlashNextGdnInput.value_rows);
    if (matches(kFlashNextGdnInput)) {
        constexpr GdnInputGeometry kLayout = kFlashNextGdnInput;
        launch<kLayout.channels(), kLayout.query_rows, kLayout.key_rows, kLayout.value_rows>(
            projected, conv_weight, state_read, valid_columns, initial_state_slots, parent_index,
            query, key, value, publish, stream);
        return;
    }
    if (matches(kQwen4GdnInput)) {
        constexpr GdnInputGeometry kLayout = kQwen4GdnInput;
        launch<kLayout.channels(), kLayout.query_rows, kLayout.key_rows, kLayout.value_rows>(
            projected, conv_weight, state_read, valid_columns, initial_state_slots, parent_index,
            query, key, value, publish, stream);
        return;
    }
    throw std::invalid_argument("GDN projected-conv received an unregistered geometry");
}

} // namespace

void gdn_projected_conv_record_launch(const Tensor& conv_record, const Tensor& conv_weight,
                                      const Tensor& conv_states, const Tensor& valid_columns,
                                      const Tensor& initial_state_slots, Tensor& query, Tensor& key,
                                      Tensor& value, cudaStream_t stream,
                                      const Tensor* parent_index) {
    const std::int32_t* parent_ptr = (parent_index != nullptr && parent_index->data != nullptr)
                                         ? static_cast<const std::int32_t*>(parent_index->data)
                                         : nullptr;
    dispatch(conv_record, conv_weight, conv_states, valid_columns, initial_state_slots, parent_ptr,
             query, key, value, NoHistoryPublish{}, stream);
}

void gdn_projected_conv_snapshot_launch(const Tensor& projected, const Tensor& conv_weight,
                                        Tensor& conv_states, const Tensor& valid_columns,
                                        const Tensor& initial_state_slots,
                                        const Tensor& snapshot_base_slots, Tensor& query,
                                        Tensor& key, Tensor& value, cudaStream_t stream) {
    const SnapshotHistoryPublish publish{static_cast<__nv_bfloat16*>(conv_states.data),
                                         static_cast<const std::int32_t*>(snapshot_base_slots.data),
                                         projected.ne[0]};
    dispatch(projected, conv_weight, conv_states, valid_columns, initial_state_slots, nullptr,
             query, key, value, publish, stream);
}

} // namespace ninfer::ops::detail
