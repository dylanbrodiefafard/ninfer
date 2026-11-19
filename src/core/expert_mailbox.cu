#include "core/expert_mailbox.cuh"
#include "core/expert_mailbox.h"

#include <stdexcept>
#include <string>

namespace ninfer {
namespace {
// One CTA, 256 lanes. uint4 covers aligned prefixes; the final two I32 metadata elements of an
// odd compact count use scalar copies. No payload access for SKIP. Shape products <= 48*10240.
__device__ void copy_bytes(void* destination, const void* source, std::uint32_t bytes) {
    auto* dst       = static_cast<uint4*>(destination);
    const auto* src = static_cast<const uint4*>(source);
    for (std::uint32_t i = threadIdx.x; i < bytes / 16; i += blockDim.x) { dst[i] = src[i]; }
    auto* tail_dst       = static_cast<std::uint32_t*>(destination);
    const auto* tail_src = static_cast<const std::uint32_t*>(source);
    for (std::uint32_t i = (bytes / 16) * 4 + threadIdx.x; i < bytes / 4; i += blockDim.x) {
        tail_dst[i] = tail_src[i];
    }
}

__global__ void publish(ExpertMailboxView view, std::uint32_t layer, const void* x, const void* ids,
                        const void* weights, const std::uint32_t* count) {
    if (!expert_wire_cuda::begin_request(view, layer)) { return; }
    const auto n = *count;
    if (n <= view.control->tokens) {
        copy_bytes(view.slots[layer].activations, x, n * kExpertActivationBytes);
        copy_bytes(view.slots[layer].ids, ids, n * 40);
        copy_bytes(view.slots[layer].weights, weights, n * 40);
    }
    expert_wire_cuda::publish_request(view, layer, n);
}

// One CTA, leader acquires exactly once. Shared valid plus the barrier transfers acquisition to
// all lanes. No remote read/wait when N=0; consumers may not license any result on latched error.
__global__ void acquire(ExpertMailboxView view, std::uint32_t layer, const std::uint32_t* count,
                        void* partial) {
    __shared__ bool valid;
    if (*count == 0) { return; }
    if (threadIdx.x == 0) { valid = expert_wire_cuda::acquire_response(view, layer, *count); }
    __syncthreads();
    if (valid) { copy_bytes(partial, view.slots[layer].partial, *count * kExpertPartialBytes); }
}

// One thread each. The ticket is formed on the device: the round's control sequence lives in
// mapped memory that only the device alias of the view can dereference.
__global__ void prefill_publish(ExpertPrefillView view, std::uint32_t request, std::uint32_t layer,
                                std::uint32_t tokens) {
    expert_wire_cuda::publish_prefill_request(
        view, request % kExpertPrefillRing, layer, tokens,
        expert_prefill_ticket(view.control->sequence, request));
}

__global__ void prefill_acquire(ExpertPrefillView view, std::uint32_t request, std::uint32_t layer,
                                std::uint32_t tokens) {
    expert_wire_cuda::acquire_prefill_response(
        view, request % kExpertPrefillRing, layer, tokens,
        expert_prefill_ticket(view.control->sequence, request));
}

void checked_launch() {
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw HipError(std::string("expert mailbox CUDA launch: ") + cudaGetErrorString(status));
    }
}

void check_layer(std::uint32_t layer) {
    if (layer >= kExpertMailboxLayers) {
        throw std::invalid_argument("expert mailbox layer exceeds 47");
    }
}

void check_prefill(const ExpertPrefillView& view, const ExpertPrefillShape& shape) {
    check_layer(shape.layer);
    if (shape.tokens == 0 || shape.tokens > view.capacity ||
        shape.request >= kExpertPrefillMaxRequests) {
        throw std::invalid_argument("expert mailbox prefill request shape out of range");
    }
}

void checked_copy(cudaError_t status) {
    if (status != cudaSuccess) {
        throw HipError(std::string("expert mailbox CUDA copy: ") + cudaGetErrorString(status));
    }
}
} // namespace

void expert_mailbox_cuda_publish(ExpertMailboxView view, std::uint32_t layer, const void* x,
                                 const void* ids, const void* weights, const std::uint32_t* count,
                                 void* stream) {
    check_layer(layer);
    publish<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(view, layer, x, ids, weights, count);
    checked_launch();
}

void expert_mailbox_cuda_acquire(ExpertMailboxView view, std::uint32_t layer,
                                 const std::uint32_t* count, void* partial, void* stream) {
    check_layer(layer);
    acquire<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(view, layer, count, partial);
    checked_launch();
}

void expert_mailbox_cuda_prefill_publish(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                         const void* activations, const void* scales,
                                         const void* routes, void* stream) {
    check_prefill(view, shape);
    const auto queue  = static_cast<cudaStream_t>(stream);
    const auto& entry = view.slots[shape.request % kExpertPrefillRing];
    checked_copy(cudaMemcpyAsync(entry.host_activations, activations,
                                 shape.tokens * shape.activation_row_bytes, cudaMemcpyDeviceToHost,
                                 queue));
    if (shape.row_scales) {
        checked_copy(cudaMemcpyAsync(entry.host_scales, scales,
                                     shape.tokens * kExpertPrefillScaleBytes,
                                     cudaMemcpyDeviceToHost, queue));
    }
    checked_copy(cudaMemcpyAsync(entry.host_routes, routes, shape.tokens * kExpertPrefillRouteBytes,
                                 cudaMemcpyDeviceToHost, queue));
    prefill_publish<<<1, 1, 0, queue>>>(view, shape.request, shape.layer, shape.tokens);
    checked_launch();
}

void expert_mailbox_cuda_prefill_acquire(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                         void* result, void* stream) {
    check_prefill(view, shape);
    const auto queue = static_cast<cudaStream_t>(stream);
    prefill_acquire<<<1, 1, 0, queue>>>(view, shape.request, shape.layer, shape.tokens);
    checked_launch();
    checked_copy(cudaMemcpyAsync(result, view.slots[shape.request % kExpertPrefillRing].host_result,
                                 shape.tokens * kExpertPrefillResultBytes, cudaMemcpyHostToDevice,
                                 queue));
}
} // namespace ninfer
