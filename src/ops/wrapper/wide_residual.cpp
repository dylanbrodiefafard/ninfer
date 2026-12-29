// ninfer::ops - wide_residual wrapper: implements the public api, validates parameters, and
// dispatches to the launcher. Host-compiled; never includes the kernel header.
#include "ninfer/ops/wide_residual.h"

#include "ops/launcher/wide_residual.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

[[noreturn]] void reject(const char* op, const std::string& message) {
    throw std::invalid_argument(std::string(op) + ": " + message);
}

bool aligned16(const Tensor& t) { return (reinterpret_cast<std::uintptr_t>(t.data) % 16) == 0; }

// Requires a contiguous, non-null tensor of exactly this dtype and shape, 16-byte aligned when
// `aligned` is set.
void require(const char* op, const Tensor& t, DType dtype, std::initializer_list<std::int64_t> ne,
             bool aligned, const char* name) {
    std::int64_t extents[4] = {1, 1, 1, 1};
    int d                   = 0;
    for (const std::int64_t extent : ne) { extents[d++] = extent; }
    if (t.dtype != dtype || t.ne[0] != extents[0] || t.ne[1] != extents[1] ||
        t.ne[2] != extents[2] || t.ne[3] != extents[3]) {
        reject(op, std::string(name) + " has the wrong dtype or shape");
    }
    if (!t.is_contiguous() || t.data == nullptr || (aligned && !aligned16(t))) {
        reject(op, std::string(name) + " must be contiguous and non-null" +
                       (aligned ? " with 16-byte alignment" : ""));
    }
}

bool overlaps(const Tensor& a, const Tensor& b) {
    const auto a_begin = reinterpret_cast<std::uintptr_t>(a.data);
    const auto b_begin = reinterpret_cast<std::uintptr_t>(b.data);
    return a_begin < b_begin + b.bytes() && b_begin < a_begin + a.bytes();
}

std::int32_t stream_tokens(const char* op, const Tensor& streams) {
    const std::int64_t tokens = streams.ne[2];
    if (tokens < 1 || tokens > INT32_MAX) { reject(op, "T must be in [1, 2^31)"); }
    return static_cast<std::int32_t>(tokens);
}

// The operands of a write; returns T.
std::int32_t validate_write(const char* op, const Tensor& streams, const Tensor& update,
                            const Tensor& second_update, const Tensor& write_logits,
                            const Tensor& retention_logits, const Tensor& streams_out) {
    const std::int32_t tokens = stream_tokens(op, streams);
    require(op, streams, DType::BF16, {kWideResidualHidden, kWideResidualStreams, tokens}, true,
            "streams");
    require(op, streams_out, DType::BF16, {kWideResidualHidden, kWideResidualStreams, tokens}, true,
            "streams_out");
    require(op, update, DType::BF16, {kWideResidualHidden, tokens}, true, "update");
    const bool has_second = second_update.data != nullptr;
    if (has_second) {
        require(op, second_update, DType::BF16, {kWideResidualHidden, tokens}, true,
                "second_update");
    }
    require(op, write_logits, DType::FP32, {kWideResidualStreams}, false, "write_logits");
    require(op, retention_logits, DType::FP32, {kWideResidualStreams}, false, "retention_logits");
    if (streams_out.data != streams.data && overlaps(streams_out, streams)) {
        reject(op, "streams and streams_out must alias exactly or be disjoint");
    }
    for (const Tensor* input : {&update, &write_logits, &retention_logits}) {
        if (overlaps(streams_out, *input)) { reject(op, "streams_out overlaps an input"); }
    }
    if (has_second && overlaps(streams_out, second_update)) {
        reject(op, "streams_out overlaps second_update");
    }
    return tokens;
}

// The shapes of a reader's own operands.
void validate_reader(const char* op, const Tensor& logits, const Tensor& norm, const Tensor& x,
                     std::int32_t tokens) {
    require(op, logits, DType::FP32, {kWideResidualStreams}, false, "logits");
    require(op, norm, DType::BF16, {kWideResidualHidden}, true, "norm");
    require(op, x, DType::BF16, {kWideResidualHidden, tokens}, true, "x");
}

} // namespace

void wide_residual_broadcast(const Tensor& embedding, Tensor& streams, cudaStream_t stream) {
    constexpr const char* kOp = "wide_residual_broadcast";
    const std::int32_t tokens = stream_tokens(kOp, streams);
    require(kOp, embedding, DType::BF16, {kWideResidualHidden, tokens}, true, "embedding");
    require(kOp, streams, DType::BF16, {kWideResidualHidden, kWideResidualStreams, tokens}, true,
            "streams");
    if (overlaps(embedding, streams)) { reject(kOp, "embedding and streams overlap"); }
    detail::wide_residual_broadcast_launch(static_cast<const std::uint16_t*>(embedding.data),
                                           static_cast<std::uint16_t*>(streams.data), tokens,
                                           stream);
}

void wide_residual_read(const Tensor& streams, const Tensor& logits, const Tensor& norm, Tensor& x,
                        cudaStream_t stream) {
    constexpr const char* kOp = "wide_residual_read";
    const std::int32_t tokens = stream_tokens(kOp, streams);
    require(kOp, streams, DType::BF16, {kWideResidualHidden, kWideResidualStreams, tokens}, true,
            "streams");
    validate_reader(kOp, logits, norm, x, tokens);
    for (const Tensor* input : {&streams, &logits, &norm}) {
        if (overlaps(x, *input)) { reject(kOp, "x overlaps an input"); }
    }
    detail::wide_residual_read_launch(static_cast<const std::uint16_t*>(streams.data),
                                      static_cast<const float*>(logits.data),
                                      static_cast<const std::uint16_t*>(norm.data),
                                      static_cast<std::uint16_t*>(x.data), tokens, stream);
}

void wide_residual_write(const Tensor& streams, const Tensor& update, const Tensor& second_update,
                         const Tensor& write_logits, const Tensor& retention_logits,
                         Tensor& streams_out, cudaStream_t stream) {
    const std::int32_t tokens =
        validate_write("wide_residual_write", streams, update, second_update, write_logits,
                       retention_logits, streams_out);
    detail::wide_residual_write_launch(static_cast<const std::uint16_t*>(streams.data),
                                       static_cast<const std::uint16_t*>(update.data),
                                       static_cast<const std::uint16_t*>(second_update.data),
                                       static_cast<const float*>(write_logits.data),
                                       static_cast<const float*>(retention_logits.data),
                                       static_cast<std::uint16_t*>(streams_out.data), tokens,
                                       stream);
}

void wide_residual_write_read(const Tensor& streams, const Tensor& update,
                              const Tensor& second_update, const Tensor& write_logits,
                              const Tensor& retention_logits, Tensor& streams_out,
                              std::span<const WideResidualReader> readers, cudaStream_t stream) {
    constexpr const char* kOp = "wide_residual_write_read";
    const std::int32_t tokens = validate_write(kOp, streams, update, second_update, write_logits,
                                               retention_logits, streams_out);
    if (readers.empty() || readers.size() > std::size_t{kWideResidualMaxReaders}) {
        reject(kOp, "the call takes one or two readers");
    }
    detail::WideResidualWriteReadOperands operands{
        .streams          = static_cast<const std::uint16_t*>(streams.data),
        .update           = static_cast<const std::uint16_t*>(update.data),
        .second_update    = static_cast<const std::uint16_t*>(second_update.data),
        .write_logits     = static_cast<const float*>(write_logits.data),
        .retention_logits = static_cast<const float*>(retention_logits.data),
        .streams_out      = static_cast<std::uint16_t*>(streams_out.data),
        .readers          = {},
        .reader_count     = static_cast<std::int32_t>(readers.size())};
    for (std::size_t r = 0; r < readers.size(); ++r) {
        const Tensor& x = readers[r].x;
        validate_reader(kOp, readers[r].logits, readers[r].norm, x, tokens);
        for (const Tensor* other : {&streams, &update, &write_logits, &retention_logits,
                                    static_cast<const Tensor*>(&streams_out)}) {
            if (overlaps(x, *other)) { reject(kOp, "a reader's x overlaps another operand"); }
        }
        if (second_update.data != nullptr && overlaps(x, second_update)) {
            reject(kOp, "a reader's x overlaps another operand");
        }
        for (std::size_t other = 0; other < readers.size(); ++other) {
            if (overlaps(x, readers[other].logits) || overlaps(x, readers[other].norm) ||
                (other != r && overlaps(x, readers[other].x))) {
                reject(kOp, "a reader's x overlaps another operand");
            }
        }
        if (overlaps(streams_out, readers[r].logits) || overlaps(streams_out, readers[r].norm)) {
            reject(kOp, "streams_out overlaps an input");
        }
        operands.readers[r] = {.logits = static_cast<const float*>(readers[r].logits.data),
                               .norm   = static_cast<const std::uint16_t*>(readers[r].norm.data),
                               .x      = static_cast<std::uint16_t*>(x.data)};
    }
    detail::wide_residual_write_read_launch(operands, tokens, stream);
}

} // namespace ninfer::ops
