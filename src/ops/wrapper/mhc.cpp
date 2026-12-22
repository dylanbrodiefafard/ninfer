// ninfer::ops - mHC and Engram wrappers: public contract validation.
#include "ninfer/ops/engram.h"
#include "ninfer/ops/mhc.h"

#include "ops/common/i8g32_activation_check.h"
#include "ops/common/partial_check.h"
#include "ops/launcher/mhc.h"

#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kMaxColumns = 1 << 20;

[[noreturn]] void fail(const char* op, const std::string& what) {
    throw std::invalid_argument(std::string(op) + ": " + what);
}

void require_dense(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   const char* op, const char* name) {
    if (t.dtype != dtype || t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 || t.ne[3] != 1 ||
        t.data == nullptr || !t.is_contiguous() ||
        (reinterpret_cast<std::uintptr_t>(t.data) % 16) != 0) {
        fail(op, std::string(name) + " must be contiguous, 16-byte aligned " +
                     (dtype == DType::BF16  ? "BF16"
                      : dtype == DType::I32 ? "I32"
                                            : "FP32") +
                     " of the documented shape");
    }
}

bool overlap(const Tensor& a, const Tensor& b) {
    if (a.data == nullptr || b.data == nullptr) { return false; }
    const auto a_bytes = a.bytes();
    const auto b_bytes = b.bytes();
    if (a_bytes == 0 || b_bytes == 0) { return false; }
    const auto a0 = reinterpret_cast<std::uintptr_t>(a.data);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b.data);
    return a0 <= b0 ? b0 - a0 < a_bytes : a0 - b0 < b_bytes;
}

// The read's output tensors (BF16 and the two I8G32 planes, absent ones empty).
struct ReadOutputs {
    Tensor tensors[3];
};

ReadOutputs read_outputs(const MhcRead& read) {
    ReadOutputs out{};
    if (read.bf16 != nullptr) { out.tensors[0] = *read.bf16; }
    if (read.i8g32 != nullptr) {
        out.tensors[1] = read.i8g32->codes;
        out.tensors[2] = read.i8g32->group_params;
    }
    return out;
}

// Throws unless the read outputs are pairwise disjoint and disjoint from every input.
void require_read_disjoint(const MhcRead& read, std::initializer_list<const Tensor*> inputs,
                           const char* op) {
    const ReadOutputs out = read_outputs(read);
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            if (overlap(out.tensors[i], out.tensors[j])) { fail(op, "read outputs overlap"); }
        }
        if (overlap(out.tensors[i], read.weights) || overlap(out.tensors[i], read.norm_weight)) {
            fail(op, "read outputs overlap the read weights");
        }
        for (const Tensor* input : inputs) {
            if (overlap(out.tensors[i], *input)) { fail(op, "read outputs overlap an input"); }
        }
    }
}

// The residual X FP32 [5120, 4, T]; returns T.
std::int32_t require_residual(const Tensor& x, const char* op) {
    const std::int32_t t = x.ne[2];
    if (t <= 0 || t > kMaxColumns) { fail(op, "column count out of range"); }
    require_dense(x, DType::FP32, kMhcWidth, kMhcCopies, t, op, "x");
    return t;
}

void require_read(const MhcRead& read, std::int32_t t, const char* op) {
    require_dense(read.weights, DType::FP32, kMhcCopies, t, 1, op, "read weights");
    require_dense(read.norm_weight, DType::FP32, kMhcWidth, 1, 1, op, "read norm_weight");
    if (read.bf16 == nullptr && read.i8g32 == nullptr) { fail(op, "the read needs an output"); }
    if (read.bf16 != nullptr) {
        require_dense(*read.bf16, DType::BF16, kMhcWidth, t, 1, op, "read bf16 output");
    }
    if (read.i8g32 != nullptr &&
        detail::validate_i8g32_activation(*read.i8g32, kMhcWidth, op) != t) {
        fail(op, "the read I8G32 output must have T columns");
    }
}

} // namespace

std::size_t mhc_coefficients_workspace_capacity_bytes(std::int32_t min_columns,
                                                      std::int32_t max_columns) {
    if (min_columns <= 0 || min_columns > max_columns || max_columns > kMaxColumns) {
        fail("mhc_coefficients_workspace_capacity_bytes", "column interval out of range");
    }
    return sizeof(float) * static_cast<std::size_t>(
                               detail::mhc_coefficients_scratch_elems(min_columns, max_columns));
}

void mhc_coefficients(const Tensor& x, const Tensor& fn, const Tensor& scale, const Tensor& base,
                      Tensor& pre, Tensor& post, Tensor& comb, DeviceSpan workspace,
                      cudaStream_t stream) {
    constexpr const char* kOp = "mhc_coefficients";
    const std::int32_t t      = require_residual(x, kOp);
    require_dense(fn, DType::FP32, kMhcCopies * kMhcWidth, kMhcMixes, 1, kOp, "fn");
    require_dense(scale, DType::FP32, 3, 1, 1, kOp, "scale");
    require_dense(base, DType::FP32, kMhcMixes, 1, 1, kOp, "base");
    require_dense(pre, DType::FP32, kMhcCopies, t, 1, kOp, "pre");
    require_dense(post, DType::FP32, kMhcCopies, t, 1, kOp, "post");
    require_dense(comb, DType::FP32, 16, t, 1, kOp, "comb");
    for (const Tensor* out : {&pre, &post, &comb}) {
        for (const Tensor* input : {&x, &fn, &scale, &base}) {
            if (overlap(*out, *input)) { fail(kOp, "outputs must not overlap the inputs"); }
        }
    }
    if (overlap(pre, post) || overlap(pre, comb) || overlap(post, comb)) {
        fail(kOp, "outputs must be disjoint");
    }
    float* partials = nullptr;
    if (const auto elems = detail::mhc_coefficients_scratch_elems(t, t); elems != 0) {
        if (workspace.data == nullptr ||
            reinterpret_cast<std::uintptr_t>(workspace.data) % 256 != 0 ||
            workspace.bytes < sizeof(float) * static_cast<std::size_t>(elems)) {
            fail(kOp, "workspace must provide sufficient 256-byte-aligned device storage");
        }
        const Tensor scratch(workspace.data, DType::FP32, {elems});
        const Tensor* tensors[] = {&x, &fn, &scale, &base, &pre, &post, &comb};
        for (const Tensor* tensor : tensors) {
            if (overlap(scratch, *tensor)) { fail(kOp, "workspace overlaps a tensor"); }
        }
        partials = static_cast<float*>(workspace.data);
    }
    detail::mhc_coefficients_launch(x, fn, scale, base, pre, post, comb, partials, stream);
}

void mhc_read(const Tensor& x, const MhcRead& read, cudaStream_t stream) {
    constexpr const char* kOp = "mhc_read";
    const std::int32_t t      = require_residual(x, kOp);
    require_read(read, t, kOp);
    require_read_disjoint(read, {&x}, kOp);
    detail::mhc_read_launch(x, read, stream);
}

void mhc_write(const Tensor& f, const Tensor& x_in, const Tensor& post, const Tensor& comb,
               Tensor& x_out, const MhcRead* then, cudaStream_t stream,
               const MhcWritePartials* partials) {
    constexpr const char* kOp = "mhc_write";
    const std::int32_t t      = require_residual(x_in, kOp);
    if (require_residual(x_out, kOp) != t) { fail(kOp, "x_out must match x_in"); }
    if (x_out.data != x_in.data && overlap(x_out, x_in)) {
        fail(kOp, "x_out must be x_in or disjoint from it");
    }
    require_dense(f, DType::FP32, kMhcWidth, t, 1, kOp, "f");
    require_dense(post, DType::FP32, kMhcCopies, t, 1, kOp, "post");
    require_dense(comb, DType::FP32, 16, t, 1, kOp, "comb");
    for (const Tensor* input : {&f, &post, &comb}) {
        if (overlap(*input, x_out)) { fail(kOp, "x_out overlaps f, post or comb"); }
    }
    if (then != nullptr) {
        require_read(*then, t, kOp);
        if (overlap(x_out, then->weights) || overlap(x_out, then->norm_weight)) {
            fail(kOp, "x_out overlaps a read weight");
        }
        require_read_disjoint(*then, {&x_in, &x_out, &f, &post, &comb}, kOp);
    }
    if (partials != nullptr) {
        const auto& [shared, remote, map, check] = *partials;
        require_dense(shared, DType::FP32, kMhcWidth, t, 1, kOp, "shared partial");
        if (remote.data != nullptr) {
            const std::int32_t c = remote.ne[1];
            if (c < (map.data == nullptr ? t : 1)) {
                fail(kOp, "remote partial has too few columns");
            }
            require_dense(remote, DType::BF16, kMhcWidth, c, 1, kOp, "remote partial");
        }
        if (map.data != nullptr) {
            if (remote.data == nullptr) { fail(kOp, "a map needs a remote partial"); }
            require_dense(map, DType::I32, t, 1, 1, kOp, "remote map");
        }
        if (check.counts != nullptr && remote.data == nullptr) {
            fail(kOp, "a check needs a remote partial");
        }
        if (!detail::partial_check_valid(check)) { fail(kOp, "invalid remote check"); }
        for (const Tensor* input : {&shared, &remote, &map}) {
            if (overlap(*input, x_out)) { fail(kOp, "x_out overlaps a partial input"); }
        }
        if (then != nullptr) { require_read_disjoint(*then, {&shared, &remote, &map}, kOp); }
    }
    detail::mhc_write_launch(f, x_in, post, comb, x_out, then, partials, stream);
}

void engram_gate_inject(const Tensor& kv, const Tensor& gate_weight, Tensor& x, const MhcRead* then,
                        cudaStream_t stream) {
    constexpr const char* kOp = "engram_gate_inject";
    const std::int32_t t      = require_residual(x, kOp);
    require_dense(kv, DType::FP32, (kMhcCopies + 1) * kMhcWidth, t, 1, kOp, "kv");
    require_dense(gate_weight, DType::FP32, kMhcWidth, kMhcCopies, 1, kOp, "gate_weight");
    if (overlap(kv, x)) { fail(kOp, "kv overlaps the residual"); }
    if (overlap(gate_weight, x)) { fail(kOp, "gate_weight overlaps the residual"); }
    if (then != nullptr) {
        require_read(*then, t, kOp);
        require_read_disjoint(*then, {&x, &kv, &gate_weight}, kOp);
    }
    detail::engram_gate_inject_launch(kv, gate_weight, x, then, stream);
}

void engram_activation(const Tensor& rows, I8G32Activation& out, cudaStream_t stream) {
    constexpr const char* kOp = "engram_activation";
    const std::int32_t t      = rows.ne[1];
    if (rows.dtype != DType::U8 || rows.ne[0] != kEngramRowsPerColumn * kEngramRowBytes || t <= 0 ||
        t > kMaxColumns || rows.ne[2] != 1 || rows.ne[3] != 1 || rows.nb[0] != 1 ||
        rows.nb[1] % 2 != 0 || rows.data == nullptr ||
        (reinterpret_cast<std::uintptr_t>(rows.data) % 2) != 0) {
        fail(kOp, "rows must be U8 [3456, T] with 2-byte aligned columns");
    }
    if (detail::validate_i8g32_activation(out, kEngramInput, kOp) != t) {
        fail(kOp, "out must have T columns");
    }
    detail::engram_activation_launch(&rows, nullptr, nullptr, t, out, stream);
}

void engram_activation_gather(const Tensor& table, const Tensor& row_ids, I8G32Activation& out,
                              cudaStream_t stream) {
    constexpr const char* kOp = "engram_activation_gather";
    const std::int32_t t      = row_ids.ne[1];
    if (table.dtype != DType::U8 || table.ne[0] != kEngramRowBytes || table.ne[1] <= 0 ||
        table.ne[2] != 1 || table.ne[3] != 1 || table.nb[1] != kEngramRowBytes ||
        table.data == nullptr || (reinterpret_cast<std::uintptr_t>(table.data) % 2) != 0) {
        fail(kOp, "table must be row-major U8 [144, R] and 2-byte aligned");
    }
    if (t <= 0 || t > kMaxColumns) { fail(kOp, "column count out of range"); }
    if (row_ids.dtype != DType::I64 || row_ids.ne[0] != kEngramRowsPerColumn ||
        row_ids.ne[2] != 1 || row_ids.ne[3] != 1 || row_ids.data == nullptr ||
        !row_ids.is_contiguous()) {
        fail(kOp, "row_ids must be contiguous I64 [24, T]");
    }
    if (detail::validate_i8g32_activation(out, kEngramInput, kOp) != t) {
        fail(kOp, "out must have T columns");
    }
    detail::engram_activation_launch(nullptr, &table, &row_ids, t, out, stream);
}

} // namespace ninfer::ops
