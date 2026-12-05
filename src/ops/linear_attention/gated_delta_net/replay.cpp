#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/ops/gdn_history.h"
#include "core/device.h"

#include "ops/linear_attention/gated_delta_net/common.h"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kStateDim    = detail::gated_delta_net::kStateDim;
constexpr std::int32_t kMaximumRows = 12;

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_tensor(const Tensor& tensor, DType dtype, std::initializer_list<std::int32_t> shape,
                    std::uintptr_t alignment, const char* op, const char* label) {
    const Tensor expected(nullptr, dtype, shape);
    if (tensor.data == nullptr || tensor.dtype != dtype || !tensor.is_contiguous() ||
        tensor.bytes() != expected.bytes() || !aligned_to(tensor.data, alignment)) {
        throw std::invalid_argument(std::string(op) + ": invalid " + label);
    }
    for (int dim = 0; dim < 4; ++dim) {
        if (tensor.ne[dim] != expected.ne[dim]) {
            throw std::invalid_argument(std::string(op) + ": invalid " + label);
        }
    }
}

struct MemoryRange {
    std::uintptr_t begin;
    std::uintptr_t end;
};

MemoryRange make_range(std::uintptr_t begin, std::size_t bytes, const char* label) {
    if (begin == 0 || bytes == 0) {
        throw std::invalid_argument(std::string(label) + " has an empty memory range");
    }
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        throw std::overflow_error(std::string(label) + " address range overflows");
    }
    return {begin, begin + bytes};
}

MemoryRange tensor_range(const Tensor& tensor, const char* label) {
    return make_range(reinterpret_cast<std::uintptr_t>(tensor.data), tensor.bytes(), label);
}

MemoryRange layer_range(const Tensor& layer0, std::int64_t stride_bytes, std::int32_t layer,
                        const char* label) {
    const auto base    = reinterpret_cast<std::uintptr_t>(layer0.data);
    const auto stride  = static_cast<std::uint64_t>(stride_bytes);
    const auto layer_u = static_cast<std::uint64_t>(layer);
    if (layer_u != 0 && stride > std::numeric_limits<std::uintptr_t>::max() / layer_u) {
        throw std::overflow_error(std::string(label) + " layer offset overflows");
    }
    const auto offset = static_cast<std::uintptr_t>(stride * layer_u);
    if (offset > std::numeric_limits<std::uintptr_t>::max() - base) {
        throw std::overflow_error(std::string(label) + " layer address overflows");
    }
    return make_range(base + offset, layer0.bytes(), label);
}

bool overlaps(MemoryRange lhs, MemoryRange rhs) {
    return lhs.begin < rhs.end && rhs.begin < lhs.end;
}

template <class Ranges>
void require_pairwise_disjoint(const Ranges& ranges, const char* message) {
    for (std::size_t lhs = 0; lhs < ranges.size(); ++lhs) {
        for (std::size_t rhs = lhs + 1; rhs < ranges.size(); ++rhs) {
            if (overlaps(ranges[lhs], ranges[rhs])) { throw std::invalid_argument(message); }
        }
    }
}

void require_scale(float scale, const char* op) {
    const float expected = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    if (!std::isfinite(scale) || scale <= 0.0f || std::abs(scale - expected) > 1.0e-6f) {
        throw std::invalid_argument(std::string(op) + ": scale must be 1/sqrt(128)");
    }
}

void validate_replay_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, const Tensor& states,
                            const Tensor& valid_columns, const Tensor& initial_slots,
                            const Tensor& key_record, const Tensor& value_record,
                            const Tensor& gate_record, const Tensor& out,
                            const Tensor* tree_schedule) {
    constexpr const char* kOp      = "gated_delta_net_replay_record";
    const std::int32_t qk_heads    = q.ne[1];
    const std::int32_t value_heads = v.ne[1];
    const std::int32_t width       = q.ne[2];
    const std::int32_t rows        = q.ne[3];
    // Hv 48 (Qwen3.6-family 27B and Qwen3.8-Flash-Next) or 32 (Qwen4-35B-A3B).
    const bool registered_heads = qk_heads == 16 && (value_heads == 48 || value_heads == 32);
    const bool tree             = tree_schedule != nullptr && tree_schedule->data != nullptr;
    // A chain record admits one column; a tree needs a root and at least one child.
    const std::int32_t min_width = tree ? 2 : 1;
    if (!registered_heads || width < min_width || width > 16 || rows <= 0 || rows > kMaximumRows) {
        throw std::invalid_argument(std::string(kOp) + ": unsupported geometry");
    }
    if (states.ne[3] <= 0) {
        throw std::invalid_argument(std::string(kOp) + ": state slot count must be positive");
    }

    require_tensor(q, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp, "q");
    require_tensor(k, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp, "k");
    require_tensor(v, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp, "v");
    require_tensor(g, DType::FP32, {value_heads, width, rows}, 4, kOp, "g");
    require_tensor(beta, DType::FP32, {value_heads, width, rows}, 4, kOp, "beta");
    require_tensor(states, DType::FP32, {kStateDim, kStateDim, value_heads, states.ne[3]}, 16, kOp,
                   "states");
    require_tensor(initial_slots, DType::I32, {rows}, 4, kOp, "initial state slots");
    if (valid_columns.data != nullptr) {
        require_tensor(valid_columns, DType::I32, {rows}, 4, kOp, "valid columns");
    }
    require_tensor(key_record, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp,
                   "key record");
    require_tensor(value_record, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp,
                   "value record");
    require_tensor(gate_record, DType::FP32, {2, value_heads, width, rows}, 8, kOp, "gate record");
    require_tensor(out, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp, "out");
    require_scale(scale, kOp);

    if (tree) {
        require_tensor(*tree_schedule, DType::I32, {kGdnTreeScheduleWords, rows}, 4, kOp,
                       "tree schedule");
    }

    const std::array<const Tensor*, 13> tensors{&q,
                                                &k,
                                                &v,
                                                &g,
                                                &beta,
                                                &states,
                                                &valid_columns,
                                                &initial_slots,
                                                &key_record,
                                                &value_record,
                                                &gate_record,
                                                &out,
                                                tree ? tree_schedule : nullptr};
    std::vector<MemoryRange> ranges;
    ranges.reserve(tensors.size());
    for (const Tensor* tensor : tensors) {
        if (tensor != nullptr && tensor->data != nullptr) {
            ranges.push_back(tensor_range(*tensor, kOp));
        }
    }
    require_pairwise_disjoint(ranges, "gated_delta_net_replay_record: tensors must not overlap");
}

bool is_registered_fold_geometry(const GdnReplayRecordSpec& spec) {
    if (spec.qk_heads != 16) { return false; }
    return ((spec.layers == 48 || spec.layers == 36) && spec.value_heads == 48 &&
            spec.conv_channels == 10240) ||
           (spec.layers == 30 && spec.value_heads == 32 && spec.conv_channels == 8192);
}

// Whether the conv record plane is an operand. Only a Recurrence fold leaves it unread.
enum class ConvRecords : std::uint8_t { Required, Unused };

// gdn_replay_fold admits width-one chain records; the accepted-history profile keeps T=2..16.
void validate_fold_records(const GdnReplayRecords& records, std::int32_t min_width,
                           ConvRecords conv = ConvRecords::Required) {
    constexpr const char* kOp       = "gdn_replay_fold";
    const GdnReplayRecordSpec& spec = records.spec;
    if (!is_registered_fold_geometry(spec) || spec.record_capacity <= 0 ||
        spec.record_capacity > kMaximumRows || spec.width < min_width || spec.width > 16 ||
        spec.key_dim != kStateDim || spec.value_dim != kStateDim) {
        throw std::invalid_argument(std::string(kOp) + ": unsupported record geometry");
    }
    if (spec.layers > std::numeric_limits<std::int32_t>::max() / spec.record_capacity) {
        throw std::overflow_error(std::string(kOp) + ": record outer extent overflows");
    }
    const std::int32_t outer = spec.layers * spec.record_capacity;
    require_tensor(records.key, DType::BF16, {kStateDim, spec.qk_heads, spec.width, outer}, 256,
                   kOp, "key records");
    require_tensor(records.value, DType::BF16, {kStateDim, spec.value_heads, spec.width, outer},
                   256, kOp, "value records");
    require_tensor(records.gate, DType::FP32, {2, spec.value_heads, spec.width, outer}, 256, kOp,
                   "gate records");
    std::vector<MemoryRange> record_ranges{tensor_range(records.key, kOp),
                                           tensor_range(records.value, kOp),
                                           tensor_range(records.gate, kOp)};
    if (conv == ConvRecords::Required) {
        require_tensor(records.conv, DType::BF16, {spec.conv_channels, spec.width, outer}, 256, kOp,
                       "conv records");
        record_ranges.push_back(tensor_range(records.conv, kOp));
    }
    require_pairwise_disjoint(record_ranges, "gdn_replay_fold: record planes overlap");
}

void validate_fold_states(const GdnReplayRecords& records,
                          LinearAttentionStateAllLayersView states) {
    constexpr const char* kOp = "gdn_replay_fold";
    const auto& record        = records.spec;
    const auto& state         = states.spec;
    if (state.layers != static_cast<std::uint32_t>(record.layers) ||
        state.conv_channels != record.conv_channels || state.conv_width != 3 ||
        state.value_heads != record.value_heads || state.value_head_dim != kStateDim ||
        state.key_head_dim != kStateDim || state.slot_count <= 0 ||
        state.conv_dtype != DType::BF16) {
        throw std::invalid_argument(std::string(kOp) + ": state geometry does not match records");
    }
    require_tensor(states.conv_layer0, DType::BF16, {record.conv_channels, 3, state.slot_count},
                   256, kOp, "conv state layer 0");
    require_tensor(states.recurrent_layer0, DType::FP32,
                   {kStateDim, kStateDim, record.value_heads, state.slot_count}, 256, kOp,
                   "recurrent state layer 0");
    if (states.conv_layer_stride_bytes <= 0 || states.recurrent_layer_stride_bytes <= 0 ||
        states.conv_layer_stride_bytes % static_cast<std::int64_t>(sizeof(std::uint16_t)) != 0 ||
        states.recurrent_layer_stride_bytes % static_cast<std::int64_t>(sizeof(float)) != 0 ||
        static_cast<std::uint64_t>(states.conv_layer_stride_bytes) < states.conv_layer0.bytes() ||
        static_cast<std::uint64_t>(states.recurrent_layer_stride_bytes) <
            states.recurrent_layer0.bytes()) {
        throw std::invalid_argument(std::string(kOp) + ": invalid state layer stride");
    }

    for (std::int32_t layer = 0; layer < record.layers; ++layer) {
        (void)layer_range(states.conv_layer0, states.conv_layer_stride_bytes, layer,
                          "gdn_replay_fold conv state");
        (void)layer_range(states.recurrent_layer0, states.recurrent_layer_stride_bytes, layer,
                          "gdn_replay_fold recurrent state");
    }
    std::int32_t conv_layer      = 0;
    std::int32_t recurrent_layer = 0;
    while (conv_layer < record.layers && recurrent_layer < record.layers) {
        const MemoryRange conv = layer_range(states.conv_layer0, states.conv_layer_stride_bytes,
                                             conv_layer, "gdn_replay_fold conv state");
        const MemoryRange recurrent =
            layer_range(states.recurrent_layer0, states.recurrent_layer_stride_bytes,
                        recurrent_layer, "gdn_replay_fold recurrent state");
        if (overlaps(conv, recurrent)) {
            throw std::invalid_argument("gdn_replay_fold: state layer regions overlap");
        }
        if (conv.end <= recurrent.begin) {
            ++conv_layer;
        } else {
            ++recurrent_layer;
        }
    }
}

void require_records_disjoint_from_states(const GdnReplayRecords& records,
                                          LinearAttentionStateAllLayersView states,
                                          ConvRecords conv_records = ConvRecords::Required) {
    std::vector<MemoryRange> record_ranges{
        tensor_range(records.key, "gdn_replay_fold key records"),
        tensor_range(records.value, "gdn_replay_fold value records"),
        tensor_range(records.gate, "gdn_replay_fold gate records")};
    if (conv_records == ConvRecords::Required) {
        record_ranges.push_back(tensor_range(records.conv, "gdn_replay_fold conv records"));
    }
    for (const MemoryRange record : record_ranges) {
        for (std::int32_t layer = 0; layer < records.spec.layers; ++layer) {
            const MemoryRange conv = layer_range(states.conv_layer0, states.conv_layer_stride_bytes,
                                                 layer, "gdn_replay_fold conv state");
            const MemoryRange recurrent =
                layer_range(states.recurrent_layer0, states.recurrent_layer_stride_bytes, layer,
                            "gdn_replay_fold recurrent state");
            if (overlaps(record, conv) || overlaps(record, recurrent)) {
                throw std::invalid_argument("gdn_replay_fold: records overlap state storage");
            }
        }
    }
}

detail::gated_delta_net::GdnReplayFoldKernelRows
validate_fold_rows(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                   std::span<const GdnReplayFoldRow> rows) {
    if (rows.empty() || rows.size() > static_cast<std::size_t>(records.spec.record_capacity)) {
        throw std::invalid_argument("gdn_replay_fold: active row count is out of range");
    }
    detail::gated_delta_net::GdnReplayFoldKernelRows packed{};
    for (std::size_t row = 0; row < rows.size(); ++row) {
        if (rows[row].linear_state_slot < 0 ||
            rows[row].linear_state_slot >= states.spec.slot_count) {
            throw std::invalid_argument("gdn_replay_fold: linear state slot is out of range");
        }
        if (rows[row].commit_columns < 0 || rows[row].commit_columns > records.spec.width) {
            throw std::invalid_argument("gdn_replay_fold: commit extent is out of range");
        }
        if (rows[row].path_length > records.spec.width || rows[row].path_length > 16) {
            throw std::invalid_argument("gdn_replay_fold: path length is out of range");
        }
        if (rows[row].path_length > 0) {
            for (std::int32_t step = 0; step < rows[row].path_length; ++step) {
                if (rows[row].path[static_cast<std::size_t>(step)] < 0 ||
                    rows[row].path[static_cast<std::size_t>(step)] >= records.spec.width) {
                    throw std::invalid_argument("gdn_replay_fold: path index is out of range");
                }
            }
        }
        for (std::size_t previous = 0; previous < row; ++previous) {
            if (rows[previous].linear_state_slot == rows[row].linear_state_slot) {
                throw std::invalid_argument("gdn_replay_fold: active state slots must be distinct");
            }
        }
        packed.row[row].linear_state_slot = rows[row].linear_state_slot;
        packed.row[row].commit_columns    = rows[row].commit_columns;
        packed.row[row].path_length       = rows[row].path_length;
        for (std::int32_t step = 0; step < 16; ++step) {
            packed.row[row].path[step] = rows[row].path[static_cast<std::size_t>(step)];
        }
    }
    return packed;
}

void validate_history_layer(const GdnHistoryLayer& history, std::int32_t rows, std::int32_t width) {
    constexpr const char* op = "gated_delta_net_history_record";
    const auto slots         = history.counts.ne[0];
    const auto ceiling       = history.provisional_key.ne[2];
    if (slots < 1 || slots > kMaximumRows || width > ceiling || ceiling > 16) {
        throw std::invalid_argument("GDN history layer extent is invalid");
    }
    const auto capacity = history.key.ne[2];
    if (capacity <= 0) { throw std::invalid_argument("GDN history capacity is invalid"); }
    require_tensor(history.key, DType::FP32, {128, 16, capacity, slots}, 16, op, "retained keys");
    require_tensor(history.innovation, DType::FP32, {128, 48, capacity, slots}, 16, op,
                   "retained innovations");
    require_tensor(history.alpha, DType::FP32, {48, capacity, slots}, 16, op, "retained decay");
    require_tensor(history.counts, DType::I32, {slots}, 4, op, "retained lengths");
    require_tensor(history.provisional_key, DType::FP32, {128, 16, ceiling, rows}, 16, op,
                   "provisional keys");
    require_tensor(history.provisional_innovation, DType::FP32, {128, 48, ceiling, rows}, 16, op,
                   "provisional innovations");
    require_tensor(history.provisional_alpha, DType::FP32, {48, ceiling, rows}, 16, op,
                   "provisional decay");
}

void validate_history(const GdnHistory& history, const GdnReplayRecords& records,
                      LinearAttentionStateAllLayersView states) {
    constexpr const char* op = "gdn_history_commit";
    const auto& spec         = history.spec;
    if (spec.layers != 48 || spec.slots < 1 || spec.slots > kMaximumRows || spec.capacity <= 0 ||
        spec.qk_heads != 16 || spec.value_heads != 48 || spec.key_dim != 128 ||
        spec.value_dim != 128 || spec.width != records.spec.width ||
        spec.slots != records.spec.record_capacity || states.spec.layers != 48 ||
        states.spec.value_heads != 48 || states.spec.slot_count < spec.slots) {
        throw std::invalid_argument("GDN accepted-history profile is unsupported");
    }
    const int outer = 48 * spec.slots;
    require_tensor(history.key, DType::FP32, {128, 16, spec.capacity, outer}, 256, op,
                   "retained keys");
    require_tensor(history.innovation, DType::FP32, {128, 48, spec.capacity, outer}, 256, op,
                   "retained innovations");
    require_tensor(history.alpha, DType::FP32, {48, spec.capacity, outer}, 256, op,
                   "retained decay");
    require_tensor(history.counts, DType::I32, {spec.slots}, 256, op, "retained lengths");
    require_tensor(history.provisional_key, DType::FP32, {128, 16, spec.width, outer}, 256, op,
                   "provisional keys");
    require_tensor(history.provisional_innovation, DType::FP32, {128, 48, spec.width, outer}, 256,
                   op, "provisional innovations");
    require_tensor(history.provisional_alpha, DType::FP32, {48, spec.width, outer}, 256, op,
                   "provisional decay");
    const std::array<const Tensor*, 7> planes{&history.key,
                                              &history.innovation,
                                              &history.alpha,
                                              &history.counts,
                                              &history.provisional_key,
                                              &history.provisional_innovation,
                                              &history.provisional_alpha};
    const std::array<const Tensor*, 4> raw{&records.conv, &records.key, &records.value,
                                           &records.gate};
    for (std::size_t index = 0; index < planes.size(); ++index) {
        const auto range = tensor_range(*planes[index], op);
        for (std::size_t previous = 0; previous < index; ++previous) {
            if (overlaps(range, tensor_range(*planes[previous], op))) {
                throw std::invalid_argument("GDN history planes overlap");
            }
        }
        for (const Tensor* record : raw) {
            if (overlaps(range, tensor_range(*record, op))) {
                throw std::invalid_argument("GDN history overlaps raw records");
            }
        }
        for (int layer = 0; layer < 48; ++layer) {
            if (overlaps(range, layer_range(states.recurrent_layer0,
                                            states.recurrent_layer_stride_bytes, layer, op)) ||
                overlaps(range, layer_range(states.conv_layer0, states.conv_layer_stride_bytes,
                                            layer, op))) {
                throw std::invalid_argument("GDN history overlaps dense state");
            }
        }
    }
}

} // namespace

void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& ssm_states, const Tensor& valid_columns,
                                   const Tensor& initial_state_slots, Tensor& key_record,
                                   Tensor& value_record, Tensor& gate_record, Tensor& out,
                                   cudaStream_t stream, const Tensor* tree_schedule) {
    validate_replay_record(q, k, v, g, beta, scale, ssm_states, valid_columns, initial_state_slots,
                           key_record, value_record, gate_record, out, tree_schedule);
    const std::int32_t* schedule = (tree_schedule != nullptr && tree_schedule->data != nullptr)
                                       ? static_cast<const std::int32_t*>(tree_schedule->data)
                                       : nullptr;
    detail::gated_delta_net::launch_recurrent_record(
        q, k, v, g, beta, scale, ssm_states, valid_columns, initial_state_slots, key_record,
        value_record, gate_record, out, stream, schedule);
}

void gated_delta_net_tree_schedule(const Tensor& parent_index, const Tensor& valid_columns,
                                   Tensor& schedule, cudaStream_t stream) {
    constexpr const char* kOp = "gated_delta_net_tree_schedule";
    const std::int32_t width  = parent_index.ne[0];
    const std::int32_t rows   = parent_index.ne[1];
    if (width < 2 || width > kGdnTreeMaxColumns || rows <= 0 || rows > kMaximumRows) {
        throw std::invalid_argument(std::string(kOp) + ": unsupported geometry");
    }
    require_tensor(parent_index, DType::I32, {width, rows}, 4, kOp, "parent_index");
    if (valid_columns.data != nullptr) {
        require_tensor(valid_columns, DType::I32, {rows}, 4, kOp, "valid columns");
    }
    require_tensor(schedule, DType::I32, {kGdnTreeScheduleWords, rows}, 4, kOp, "schedule");
    detail::gated_delta_net::launch_tree_schedule(
        static_cast<const std::int32_t*>(parent_index.data),
        static_cast<const std::int32_t*>(valid_columns.data), width, rows,
        static_cast<std::int32_t*>(schedule.data), stream);
}

void gdn_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                     std::span<const GdnReplayFoldRow> rows, cudaStream_t stream,
                     GdnReplayFoldPart part) {
    if (part != GdnReplayFoldPart::Complete && part != GdnReplayFoldPart::Convolution &&
        part != GdnReplayFoldPart::Recurrence) {
        throw std::invalid_argument("gdn_replay_fold: unknown state part");
    }
    const ConvRecords conv =
        part == GdnReplayFoldPart::Recurrence ? ConvRecords::Unused : ConvRecords::Required;
    validate_fold_records(records, 1, conv);
    validate_fold_states(records, states);
    require_records_disjoint_from_states(records, states, conv);
    const detail::gated_delta_net::GdnReplayFoldKernelRows packed =
        validate_fold_rows(records, states, rows);
    detail::gated_delta_net::launch_replay_fold(
        records, states, packed, static_cast<std::int32_t>(rows.size()),
        part != GdnReplayFoldPart::Recurrence, part != GdnReplayFoldPart::Convolution, stream);
}

void gated_delta_net_replay_record_pending(const Tensor& q, const Tensor& k, const Tensor& v,
                                           const Tensor& g, const Tensor& beta, float scale,
                                           Tensor& ssm_states, const Tensor& valid_columns,
                                           const Tensor& initial_state_slots, Tensor& key_record,
                                           Tensor& value_record, Tensor& gate_record, Tensor& out,
                                           const GdnPendingFold& pending, cudaStream_t stream) {
    constexpr const char* kOp = "gated_delta_net_replay_record_pending";
    validate_replay_record(q, k, v, g, beta, scale, ssm_states, valid_columns, initial_state_slots,
                           key_record, value_record, gate_record, out, nullptr);
    const GdnReplayRecordSpec& spec = pending.records.spec;
    if (!is_registered_fold_geometry(spec) || spec.key_dim != kStateDim ||
        spec.value_dim != kStateDim || spec.value_heads != v.ne[1] || spec.qk_heads != q.ne[1] ||
        pending.layer < 0 || pending.layer >= spec.layers) {
        throw std::invalid_argument(std::string(kOp) + ": unsupported pending bank geometry");
    }
    validate_fold_records(pending.records, 1, ConvRecords::Unused);
    const std::int32_t rows = q.ne[3];
    require_tensor(pending.rows, DType::I32, {4, rows}, 16, kOp, "pending rows");
    const std::array<const Tensor*, 12> operands{&q,
                                                 &k,
                                                 &v,
                                                 &g,
                                                 &beta,
                                                 &ssm_states,
                                                 &valid_columns,
                                                 &initial_state_slots,
                                                 &key_record,
                                                 &value_record,
                                                 &gate_record,
                                                 &out};
    const std::array<MemoryRange, 4> bank{
        tensor_range(pending.records.key, kOp), tensor_range(pending.records.value, kOp),
        tensor_range(pending.records.gate, kOp), tensor_range(pending.rows, kOp)};
    for (const MemoryRange& range : bank) {
        for (const Tensor* operand : operands) {
            if (operand->data != nullptr && overlaps(range, tensor_range(*operand, kOp))) {
                throw std::invalid_argument(std::string(kOp) +
                                            ": the pending bank overlaps another operand");
            }
        }
    }
    detail::gated_delta_net::launch_recurrent_record_pending(
        q, k, v, g, beta, scale, ssm_states, valid_columns, initial_state_slots, key_record,
        value_record, gate_record, out, pending.records, pending.layer, pending.rows, stream);
}

void gated_delta_net_history_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                    const Tensor& g, const Tensor& beta, float scale,
                                    const Tensor& states, const Tensor& valid_columns,
                                    const Tensor& initial_slots, Tensor& key_record,
                                    Tensor& value_record, Tensor& gate_record, Tensor& out,
                                    const GdnHistoryLayer& history, cudaStream_t stream,
                                    const Tensor* tree_schedule) {
    validate_replay_record(q, k, v, g, beta, scale, states, valid_columns, initial_slots,
                           key_record, value_record, gate_record, out, tree_schedule);
    if (q.ne[1] != 16 || v.ne[1] != 48 || q.ne[2] < 2 || states.ne[3] < history.counts.ne[0]) {
        throw std::invalid_argument("GDN history record requires the D128/Hq16/Hv48 profile");
    }
    validate_history_layer(history, q.ne[3], q.ne[2]);
    const std::array<const Tensor*, 7> planes{&history.key,
                                              &history.innovation,
                                              &history.alpha,
                                              &history.counts,
                                              &history.provisional_key,
                                              &history.provisional_innovation,
                                              &history.provisional_alpha};
    const std::array<const Tensor*, 12> inputs{&q,
                                               &k,
                                               &v,
                                               &g,
                                               &beta,
                                               &states,
                                               &valid_columns,
                                               &initial_slots,
                                               &key_record,
                                               &value_record,
                                               &gate_record,
                                               &out};
    for (std::size_t index = 0; index < planes.size(); ++index) {
        const auto range = tensor_range(*planes[index], "GDN history record");
        for (std::size_t previous = 0; previous < index; ++previous) {
            if (overlaps(range, tensor_range(*planes[previous], "GDN history record"))) {
                throw std::invalid_argument("GDN history record planes overlap");
            }
        }
        for (const Tensor* input : inputs) {
            if (input->data != nullptr &&
                overlaps(range, tensor_range(*input, "GDN history record"))) {
                throw std::invalid_argument("GDN history record aliases a public input/output");
            }
        }
    }
    const auto* schedule =
        tree_schedule != nullptr ? static_cast<const std::int32_t*>(tree_schedule->data) : nullptr;
    detail::gated_delta_net::launch_history_record(q, k, v, g, beta, scale, states, valid_columns,
                                                   initial_slots, key_record, value_record,
                                                   gate_record, out, history, stream, schedule);
}

void gdn_history_commit(const GdnReplayRecords& records, const GdnHistory& history,
                        LinearAttentionStateAllLayersView states,
                        std::span<const GdnReplayFoldRow> rows, cudaStream_t stream) {
    validate_fold_records(records, 2);
    validate_fold_states(records, states);
    require_records_disjoint_from_states(records, states);
    validate_history(history, records, states);
    const auto packed = validate_fold_rows(records, states, rows);
    for (const auto& row : rows) {
        if (row.linear_state_slot >= history.spec.slots) {
            throw std::invalid_argument("GDN history commit targets a non-current slot");
        }
    }
    detail::gated_delta_net::launch_history_commit(
        records, history, states, packed, static_cast<std::int32_t>(rows.size()), false, stream);
}

void gdn_history_materialize(const GdnReplayRecords& records, const GdnHistory& history,
                             LinearAttentionStateAllLayersView states,
                             std::span<const std::int32_t> slots, cudaStream_t stream) {
    if (slots.empty() || slots.size() > static_cast<std::size_t>(history.spec.slots)) {
        throw std::invalid_argument("GDN history materialization slot count is invalid");
    }
    validate_fold_records(records, 2);
    validate_fold_states(records, states);
    require_records_disjoint_from_states(records, states);
    validate_history(history, records, states);
    std::array<GdnReplayFoldRow, kMaximumRows> rows{};
    for (std::size_t index = 0; index < slots.size(); ++index) {
        if (slots[index] < 0 || slots[index] >= history.spec.slots) {
            throw std::invalid_argument("GDN history materialization slot is invalid");
        }
        rows[index].linear_state_slot = slots[index];
        rows[index].commit_columns    = 0;
        rows[index].path_length       = -1;
    }
    const auto packed = validate_fold_rows(
        records, states, std::span<const GdnReplayFoldRow>(rows.data(), slots.size()));
    detail::gated_delta_net::launch_history_commit(
        records, history, states, packed, static_cast<std::int32_t>(slots.size()), true, stream);
}

void gdn_history_reset_slot(const GdnHistory& history, std::int32_t slot, cudaStream_t stream) {
    if (slot < 0 || slot >= history.spec.slots || history.counts.dtype != DType::I32 ||
        history.counts.ne[0] != history.spec.slots || history.counts.data == nullptr) {
        throw std::invalid_argument("GDN history reset slot is invalid");
    }
    CUDA_CHECK(cudaMemsetAsync(static_cast<std::int32_t*>(history.counts.data) + slot, 0,
                               sizeof(std::int32_t), stream));
}

void gdn_history_reset_all(const GdnHistory& history, cudaStream_t stream) {
    if (history.spec.slots < 1 || history.spec.slots > kMaximumRows ||
        history.counts.dtype != DType::I32 || history.counts.ne[0] != history.spec.slots ||
        history.counts.data == nullptr) {
        throw std::invalid_argument("GDN history reset extent is invalid");
    }
    CUDA_CHECK(cudaMemsetAsync(history.counts.data, 0, history.counts.bytes(), stream));
}

} // namespace ninfer::ops
