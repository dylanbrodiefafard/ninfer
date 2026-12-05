#pragma once

// ninfer::ops - fused GDN Q/K/V/Z input projections.

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/a4_activation.h"
#include "ninfer/ops/a8_activation.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Registered layout of a single-parent GDN projection: the parent is [parent_rows(), input_rows]
 * with stored row ranges [query, key, value, z]; query, key and value are the channels()
 * convolution channels and z bypasses the convolution. Each registered geometry is a distinct
 * parent; any other shape throws std::invalid_argument before enqueueing work.
 */
struct GdnInputGeometry {
    std::int32_t input_rows;
    std::int32_t query_rows;
    std::int32_t key_rows;
    std::int32_t value_rows;
    std::int32_t z_rows;

    [[nodiscard]] constexpr std::int32_t channels() const noexcept {
        return query_rows + key_rows + value_rows;
    }

    [[nodiscard]] constexpr std::int32_t parent_rows() const noexcept {
        return channels() + z_rows;
    }
};

// Qwen3.6-family 27B: [16384,5120] with 16 key heads and 48 value heads of 128.
inline constexpr GdnInputGeometry k27bGdnInput{5120, 2048, 2048, 6144, 6144};
// Qwen3.8-Flash-Next: [16384,2560] with 16 key heads and 48 value heads of 128.
inline constexpr GdnInputGeometry kFlashNextGdnInput{2560, 2048, 2048, 6144, 6144};
// Qwen4-35B-A3B: [12288,2048] with 16 key heads and 32 value heads of 128.
inline constexpr GdnInputGeometry kQwen4GdnInput{2048, 2048, 2048, 4096, 4096};

// Registered parent formats: k27bGdnInput and kFlashNextGdnInput as NVFP4 BlockScaleK16M128x4
// and FP8_E4M3FN_ROW_BF16S RowScale, kQwen4GdnInput as FP8_E4M3FN_ROW_BF16S RowScale only. The
// 27B projection admits A16Only/AllowA8 (FP8) and A16Only/AllowA4 (NVFP4); its snapshot is
// registered for W=1 and its record for W=2..16 (a tree record for W>=3), B=1..12, both with A16
// arithmetic under FP8's either policy. The Flash-Next and Qwen4 parents are the composed
// parents: A16Only at every positive projection T, the snapshot over B=1 at every positive W and
// B=2..12 at W=1..16, and the record over B=1..12 with W=1..16 chains and W=2..16 trees. Record
// preserves the optional tree-parent operand in fused and materialized routes. Complete FP64
// projection/convolution/SiLU and represented persistent state form the oracle; private
// activation quantization and reduction choices do not enter that oracle.

/**
 * Op: gdn_input_proj
 *
 * Single-parent GDN projection over a registered GdnInputGeometry G and parent format (above).
 * x is contiguous BF16 [G.input_rows,T], qkv is contiguous BF16 [G.channels(),T], and z is
 * contiguous BF16 [G.z_rows,T] for any positive T.
 *
 * The first three ranges are written contiguously to qkv and the final range is written to z.
 * NVFP4 27B admits A16Only and AllowA4. Its A16 route is registered at T=1 and below the W4A4
 * cutover (T < kA4GdnInputMinTokens); AllowA4 permits private activation quantization from that
 * cutover, so it admits every positive T, while A16Only at a wider T throws
 * std::invalid_argument. FP8 27B admits A16Only and AllowA8 at every positive T; AllowA8 permits
 * private row-scaled E4M3 activation quantization from T=8. The composed parents admit only
 * A16Only, at every positive T. Every route writes the two independent final allocations
 * directly. The complete projection
 * is evaluated against the same exact-decode/naive-FP64 oracle; activation quantization and the
 * production reduction profile are private effects covered by the selected criterion. x, qkv, and
 * z must be pairwise non-overlapping.
 *
 * The policy-bearing form uses caller-owned call-scoped transient storage sized by
 * gdn_input_proj_workspace_capacity_bytes(). A16 requires zero bytes. The convenience overload
 * selects A16Only and requires no transient workspace.
 */
[[nodiscard]] std::size_t
gdn_input_proj_workspace_capacity_bytes(QType parent_qtype, std::int32_t parent_rows,
                                        std::int32_t input_rows, LinearPolicy policy,
                                        std::int32_t min_tokens, std::int32_t max_tokens);

void gdn_input_proj(const Tensor& x, const Weight& query_key_value_z_weight, Tensor& qkv, Tensor& z,
                    LinearPolicy policy, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Applies the A16-only single-parent GDN projection without transient workspace.
 */
void gdn_input_proj(const Tensor& x, const Weight& query_key_value_z_weight, Tensor& qkv, Tensor& z,
                    cudaStream_t stream);

/**
 * The NVFP4 AllowA4 single-parent projection of an already quantized activation
 * (ninfer/ops/a4_activation.h) of [5120,T], T >= kA4GdnInputMinTokens (the widths at which
 * AllowA4 selects W4A4), whose input scale divisor equals the weight's. For the same BF16
 * activation qkv and z are bit-identical to the policy form's with AllowA4. The weight is the
 * NVFP4 k27bGdnInput parent; qkv/z are as above. The activation, qkv, and z must not overlap. The
 * oracle is the policy form's, evaluated on the represented activation. Invalid arguments throw
 * std::invalid_argument. No workspace.
 */
void gdn_input_proj(const A4Activation& x, const Weight& query_key_value_z_weight, Tensor& qkv,
                    Tensor& z, cudaStream_t stream);

/**
 * Returns the transient capacity for a snapshot profile. `batch_size` is exact and the query
 * covers every W in the inclusive width interval. The registered 27B W=1 snapshot runs one fused
 * T=1 GEMV per sequence and needs no transient plane; any other width throws. A composed parent
 * (A16Only) reports zero when the whole interval uses the fused FP8 projection/convolution;
 * otherwise it reports 2 * G.channels() * batch_size bytes per column of the largest staged width
 * within the interval.
 */
[[nodiscard]] std::size_t gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
    QType parent_qtype, std::int32_t parent_rows, std::int32_t input_rows, LinearPolicy policy,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width);

/**
 * Op: gdn_input_proj_conv_snapshot
 *
 * Math / indexing:
 *   For each row b, let p[:,j,b] be the concatenated q/k/value projection of x[:,j,b], while
 *   z[:,j,b] is the independent z projection. Starting from the BF16 width-three history selected
 *   by initial_state_slots[b], evaluate the width-four depthwise convolution over p, apply SiLU,
 *   and publish its channel ranges to query, key, and value. After valid column j, write the new
 *   width-three history to snapshot_base_slots[b]+j. Z bypasses convolution.
 *
 * Logical shapes:
 *   For the parent's geometry G: x [G.input_rows,W,B], conv_weight [G.channels(),4], conv_states
 *   [G.channels(),3,Slots] with Slots >= W*B, query [G.query_rows,W,B], key [G.key_rows,W,B],
 *   value [G.value_rows,W,B], z [G.z_rows,W,B], and I32 selectors [B]. The registered 27B domain
 *   is ordinary decode: W=1 and B=1..12. The composed-parent domain is B=1 at every positive W
 *   and B=2..12 at W=1..16. `valid_columns`
 *   is empty for a dense invocation or I32 [B] for a mixed-width batch. A mixed-width invocation
 *   has B>=1 and every valid extent lies in [1,W].
 *
 * Numeric:
 *   The oracle exact-decodes packed weights and evaluates projection, convolution, SiLU, z, and
 *   every snapshot value naively in FP64 from represented inputs. After each valid column,
 *   the new history entry is rounded to BF16 before it participates in the next column's
 *   convolution: this is a persistent-state boundary, not private projection staging.
 *   BF16 query/key/value/z are promoted and compared with ideal FP64 outputs under the
 *   named A16 criterion; snapshots are compared with the represented BF16 history.
 *   Unfused projection tensors are not observable cast boundaries; production routes use their
 *   natural private accumulator and staging precision within the permitted compute profiles.
 *
 * Effects:
 *   Each row writes query/key/value through its valid prefix and exact zero to its invalid tail;
 *   z is projected for all B*W safe input columns. A row writes only its valid destination state
 *   prefix. The caller reserves disjoint complete [base,base+W) intervals, prevents one row from
 *   overwriting another row's initial slot, and may overlap a row's own initial slot with its
 *   destination after that initial history has been loaded. Other slots are unchanged. Newly
 *   projected convolution channels remain private until entering the BF16 history transition.
 *
 * For the 27B parent, NVFP4 admits every policy and FP8 A16Only and AllowA8; every admitted
 * policy runs the A16 fused T=1 GEMV once per request, so each row keeps its single-request
 * arithmetic profile. The composed parents admit only A16Only: one A16 projection covers all W*B
 * columns (the parent is read once per call),
 * and a slot-indexed convolution consumes its BF16-rounded q/k/value projection. The FP8
 * single-request decode fuses convolution into the projection epilogue; other profiles stage it
 * in the workspace. The projection's reduction route depends on the packed column count W*B,
 * so a row matches a B=1 call on the same inputs within the A16 criterion rather than bit for
 * bit; the snapshot history is the same BF16 projection in either case. Other widths,
 * policies, and parents throw std::invalid_argument.
 */
void gdn_input_proj_conv_snapshot(const Tensor& x, const Weight& query_key_value_z_weight,
                                  const Tensor& conv_weight, Tensor& conv_states,
                                  const Tensor& valid_columns, const Tensor& initial_state_slots,
                                  const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& z, LinearPolicy policy, WorkspaceArena& ws,
                                  cudaStream_t stream);

/**
 * Applies the A16-only single-parent form over the same per-parent B/W domain.
 */
void gdn_input_proj_conv_snapshot(const Tensor& x, const Weight& query_key_value_z_weight,
                                  const Tensor& conv_weight, Tensor& conv_states,
                                  const Tensor& valid_columns, const Tensor& initial_state_slots,
                                  const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& z, WorkspaceArena& ws,
                                  cudaStream_t stream);

/**
 * Returns the transient capacity for a record-producing profile. NVFP4 [16384,5120] is
 * registered for AllowA8 at W=2..16: it fuses projection/convolution when W*B<=48 and needs only
 * activation codes/scales; larger packed extents also stage the FP32 projection before
 * convolution. FP8 27B and the composed parents (A16Only) write their A16 projection into
 * conv_record and need no storage. Interval capacity includes the largest
 * transient requirement across its admitted widths. conv_record is caller-owned.
 */
[[nodiscard]] std::size_t gdn_input_proj_conv_record_workspace_capacity_bytes(
    QType parent_qtype, std::int32_t parent_rows, std::int32_t input_rows, LinearPolicy policy,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width);

/**
 * Op: gdn_input_proj_conv_record
 *
 * For each batch row, evaluates the registered projection, width-four causal convolution, SiLU,
 * and q/k/value/z split from the BF16 history selected by initial_state_slots. The current
 * convolution consumes the projection route's private accumulator or its BF16 record (see the
 * per-parent routes below); the Op writes the BF16 projection to conv_record [C,T,B] for
 * subsequent history/replay. Query, key, and value are
 * zero in each row's invalid tail; z is projected for every physical column.
 *
 * The execution domain is B=1..12 and the DFlash2 verify widths: T=2..kDflash2MaxChainWidth
 * without `parent_index` (a chain) and T=kDflash2MinTreeWidth..kDflash2TreeMaxWidth with it (a
 * tree); FP8 also admits chains through T=16, and the composed parents also admit T=1
 * chains. valid_columns is empty for dense input or device
 * I32 [B], with each caller-supplied extent in [1,T]. conv_states is a read-only BF16 [C,3,S]
 * state-pool view, and initial_state_slots contains absolute slots in [0,S). Source state is not
 * modified. Only the valid prefix of conv_record is semantically defined.
 *
 * `parent_index` is null or empty for sequential packed time. When non-null it is the same I32
 * [T,B] (or [T] when B=1) parent tensor used by gated_delta_net_replay_record: token 0 loads the
 * checkpoint history, every other valid token j loads the width-three history saved after its
 * parent, and the kernel saves the post-convolution history for j so siblings can share a parent.
 * NVFP4 aggregates B requests in the A8 MMA family and supplies FP32 current projections to
 * convolution, without a BF16 intermediate. Launches with W*B<=48 keep those projections in a
 * CTA-local tile and fuse convolution/record publication; wider launches use private FP32
 * storage. A8 uses row-scaled E4M3 activations and separately scaled K16 partials without
 * requantizing weights. Both routes round saved three-tap history through BF16 at each valid
 * column and never materialize a BF16 projection before convolution.
 *
 * All tensor operands, outputs, conv_record, source state, and live workspace must be disjoint.
 * Operand shapes follow the parent's geometry as in gdn_input_proj_conv_snapshot, with
 * conv_record [G.channels(),T,B]. NVFP4 27B admits only AllowA8. FP8 27B admits A16Only/AllowA8
 * but uses qualified A16 arithmetic throughout W=2..16; its batches preserve the C=1 panel
 * reduction and fused/materialized convolution profile. The composed parents admit only A16Only
 * over B=1..12 with T=1..16 chains and T=2..16 trees: one A16 projection over all
 * T*B columns writes conv_record, and convolution consumes that BF16-represented projection
 * (directly in fused FP8 decode, from the record otherwise), so a row matches a B=1 call
 * within the A16 criterion rather than bit for bit. That projection and convolution are
 * the ones gdn_input_proj_conv_snapshot runs at the same T and B, so a chain's query/key/value/z
 * and its conv_record are bit-identical to that snapshot's outputs and newest history tap; at T=1
 * this is the read-only counterpart of a width-one decode step. Unregistered policies or widths
 * throw std::invalid_argument.
 */
void gdn_input_proj_conv_record(const Tensor& x, const Weight& query_key_value_z_weight,
                                const Tensor& conv_weight, const Tensor& conv_states,
                                const Tensor& valid_columns, const Tensor& initial_state_slots,
                                Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
                                Tensor& z, LinearPolicy policy, WorkspaceArena& workspace,
                                cudaStream_t stream, const Tensor* parent_index = nullptr);

/**
 * NVFP4 AllowA8 single-parent record-producing form over an already quantized activation
 * (ninfer/ops/a8_activation.h): x.codes is [5120,W,B] and x.scales [W,B], with W and B in the
 * policy form's NVFP4 domain. For the same BF16 activation every output is bit-identical to the
 * policy form with LinearPolicy::AllowA8; all other operands, the workspace capacity, and the
 * oracle (evaluated on the represented activation codes * scales) are that form's.
 */
void gdn_input_proj_conv_record(const A8Activation& x, const Weight& query_key_value_z_weight,
                                const Tensor& conv_weight, const Tensor& conv_states,
                                const Tensor& valid_columns, const Tensor& initial_state_slots,
                                Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
                                Tensor& z, WorkspaceArena& workspace, cudaStream_t stream,
                                const Tensor* parent_index = nullptr);

/**
 * Applies the A16-only single-parent record-producing form, which FP8 parents and the NVFP4
 * Flash-Next parent admit.
 */
void gdn_input_proj_conv_record(const Tensor& x, const Weight& query_key_value_z_weight,
                                const Tensor& conv_weight, const Tensor& conv_states,
                                const Tensor& valid_columns, const Tensor& initial_state_slots,
                                Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
                                Tensor& z, WorkspaceArena& workspace, cudaStream_t stream,
                                const Tensor* parent_index = nullptr);

} // namespace ninfer::ops
