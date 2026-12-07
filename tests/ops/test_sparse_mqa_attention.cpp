// sparse_mqa_attention: FP64 oracle of the sink attention over the decoded window and selected
// compressed rows (forward.py _attention), at the 64 x 512 geometry, through the split decode
// band (T <= 64; on the RTX 5090 the selected T = 6..8 and 14 calls take the merge launch, the
// others the cluster merge) and the one-CTA band, with ring or staged window rows, BF16 and
// I8G32 outputs; and sparse_mqa_block_attention, the DSpark drafter's 133-row block window
// (inference/model.py DSparkAttention: the 128 committed rows and the five block rows, each block
// column rotated at its own position), at one to twelve lanes of five-column blocks.

#include "ninfer/ops/sparse_mqa.h"

#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"
#include "ops/sparse_mqa_reference.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
namespace ref = ninfer::test::sparse_mqa;

constexpr int kHeads = 64;
constexpr int kDim   = 512;
constexpr int kTopK  = 512;

// BF16 output: FP32 logits and value sums of exact BF16 products, a BF16-rounded rotated query
// tail and one BF16 output rounding; normwise against the FP64 oracle.
constexpr ReductionCriterion kBf16Criterion{4.0e-3, 0.0, 1.0 / 64.0};
// I8G32 output: the codec's half step on top of the attention profile, pointwise per group.
constexpr double kI8g32Profile = 4.0e-3;

std::vector<float> random_floats(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    return v;
}

struct Column {
    int lane;
    int position;
};

struct Scenario {
    int ratio    = 2; // 0: no selection
    bool yarn    = true;
    bool staged  = false;
    int stage_at = 0; // staging start position (staged only)
    // Staged only: the window ends at stage_at (decoder bounded replay) instead of reading the
    // ring before it.
    bool truncated = false;
    int lanes      = 0;     // ring lanes; 0: one more than the largest column lane
    int selected   = kTopK; // selection entries per column
    std::vector<Column> columns;
    std::vector<int> window_ends; // non-empty: sparse_mqa_block_attention with these ends
};

struct State {
    int lanes = 0;
    std::vector<std::uint8_t> ring; // [lanes][256][528]
    std::vector<std::uint8_t> staging;
    int staging_rows  = 0;
    int rows_per_page = 0;
    int pages         = 0;
    int logical_pages = 0;
    std::vector<int> tables;
    std::vector<std::uint8_t> main;
    std::vector<int> topk; // [T][selected]
};

const std::uint8_t* window_row(const Scenario& sc, const State& st, int lane, int key) {
    if (sc.staged && key >= sc.stage_at) {
        return st.staging.data() + static_cast<std::size_t>(key - sc.stage_at) * 528;
    }
    return st.ring.data() + (static_cast<std::size_t>(lane) * 256 + (key & 255)) * 528;
}

int run_scenario(const Scenario& sc, bool quantized, std::uint32_t seed, const std::string& label) {
    const int t = static_cast<int>(sc.columns.size());
    State st;
    for (const Column& c : sc.columns) { st.lanes = std::max(st.lanes, c.lane + 1); }
    st.lanes = sc.lanes > 0 ? sc.lanes : std::max(st.lanes, 1);
    // Ring rows: random encoded rows in every slot.
    {
        const std::vector<float> rows =
            random_floats(static_cast<std::size_t>(st.lanes) * 256 * kDim, seed, -2.0F, 2.0F);
        st.ring.resize(static_cast<std::size_t>(st.lanes) * 256 * 528);
        for (std::size_t r = 0; r < static_cast<std::size_t>(st.lanes) * 256; ++r) {
            ref::encode_swa_row(rows.data() + r * kDim, st.ring.data() + r * 528);
        }
    }
    if (sc.staged) {
        int last = sc.stage_at;
        for (const Column& c : sc.columns) { last = std::max(last, c.position); }
        st.staging_rows = last - sc.stage_at + 1 + 3;
        const std::vector<float> rows =
            random_floats(static_cast<std::size_t>(st.staging_rows) * kDim, seed + 1, -2.0F, 2.0F);
        st.staging.resize(static_cast<std::size_t>(st.staging_rows) * 528);
        for (int r = 0; r < st.staging_rows; ++r) {
            ref::encode_swa_row(rows.data() + static_cast<std::size_t>(r) * kDim,
                                st.staging.data() + static_cast<std::size_t>(r) * 528);
        }
    }
    std::mt19937 rng(seed + 2);
    if (sc.ratio > 0) {
        st.rows_per_page = 64 / sc.ratio;
        int max_rows     = 1;
        for (const Column& c : sc.columns) {
            max_rows = std::max(max_rows, std::max(c.position, 0) / sc.ratio + 1);
        }
        st.logical_pages = (max_rows + st.rows_per_page - 1) / st.rows_per_page;
        st.pages         = st.logical_pages * st.lanes;
        std::vector<int> order(static_cast<std::size_t>(st.pages));
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        st.tables = order;
        // Unmap one page of lane 0 when it has several, so selected rows in it are skipped.
        if (st.logical_pages > 2) { st.tables[1] = -1; }
        const std::vector<float> rows = random_floats(
            static_cast<std::size_t>(st.pages) * st.rows_per_page * kDim, seed + 3, -2.0F, 2.0F);
        st.main.resize(static_cast<std::size_t>(st.pages) * st.rows_per_page * 288);
        for (std::size_t r = 0; r < static_cast<std::size_t>(st.pages) * st.rows_per_page; ++r) {
            ref::encode_main_row(rows.data() + r * kDim, st.main.data() + r * 288);
        }
        st.topk.assign(static_cast<std::size_t>(t) * sc.selected, -1);
        for (int c = 0; c < t; ++c) {
            const int visible = std::max(sc.columns[c].position + 1, 0) / sc.ratio;
            std::vector<int> rows_of(static_cast<std::size_t>(visible));
            std::iota(rows_of.begin(), rows_of.end(), 0);
            std::shuffle(rows_of.begin(), rows_of.end(), rng);
            const int take = std::min(visible, sc.selected - 8);
            for (int j = 0; j < take; ++j) {
                st.topk[static_cast<std::size_t>(c) * sc.selected + j] =
                    rows_of[static_cast<std::size_t>(j)];
            }
            // Entries the Op must skip: rows not yet visible.
            st.topk[static_cast<std::size_t>(c) * sc.selected + sc.selected - 3] = visible;
            st.topk[static_cast<std::size_t>(c) * sc.selected + sc.selected - 2] = visible + 1000;
        }
    }

    std::vector<float> q =
        random_floats(static_cast<std::size_t>(t) * kHeads * kDim, seed + 4, -1.5F, 1.5F);
    round_to_bf16(q);
    const std::vector<float> sinks = random_floats(kHeads, seed + 5, -1.0F, 3.0F);

    // Oracle.
    const auto freqs = ref::rope_freqs(sc.yarn);
    std::vector<double> expected(static_cast<std::size_t>(t) * kHeads * kDim, 0.0);
    std::vector<double> key(kDim);
    for (int c = 0; c < t; ++c) {
        const Column col = sc.columns[c];
        if (col.position < 0 || col.lane < 0 || col.lane >= st.lanes) { continue; }
        std::vector<std::vector<double>> keys;
        const bool block = !sc.window_ends.empty();
        const int end    = block ? sc.window_ends[static_cast<std::size_t>(c)] : col.position;
        const int window = block ? ops::kSparseMqaBlockWindow : ops::kSparseMqaWindow;
        const int floor  = sc.staged && sc.truncated ? sc.stage_at : 0;
        for (int k = std::max(floor, end - (window - 1)); k <= end; ++k) {
            ref::decode_swa_row(window_row(sc, st, col.lane, k), key.data());
            keys.push_back(key);
        }
        if (sc.ratio > 0) {
            const int visible = (col.position + 1) / sc.ratio;
            for (int j = 0; j < sc.selected; ++j) {
                const int row = st.topk[static_cast<std::size_t>(c) * sc.selected + j];
                if (row < 0 || row >= visible) { continue; }
                const int page = st.tables[static_cast<std::size_t>(col.lane) * st.logical_pages +
                                           row / st.rows_per_page];
                if (page < 0) { continue; }
                ref::decode_main_row(st.main.data() +
                                         (static_cast<std::size_t>(page) * st.rows_per_page +
                                          row % st.rows_per_page) *
                                             288,
                                     key.data());
                keys.push_back(key);
            }
        }
        for (int h = 0; h < kHeads; ++h) {
            std::vector<double> qh(kDim);
            for (int d = 0; d < kDim; ++d) {
                qh[d] = q[(static_cast<std::size_t>(c) * kHeads + h) * kDim + d];
            }
            ref::rope(qh.data(), kDim, col.position, freqs);
            std::vector<double> logits(keys.size());
            double m = sinks[h];
            for (std::size_t j = 0; j < keys.size(); ++j) {
                double dot = 0.0;
                for (int d = 0; d < kDim; ++d) { dot += qh[d] * keys[j][d]; }
                logits[j] = dot / std::sqrt(512.0);
                m         = std::max(m, logits[j]);
            }
            double denominator = std::exp(sinks[h] - m);
            std::vector<double> o(kDim, 0.0);
            for (std::size_t j = 0; j < keys.size(); ++j) {
                const double p = std::exp(logits[j] - m);
                denominator += p;
                for (int d = 0; d < kDim; ++d) { o[d] += p * keys[j][d]; }
            }
            for (int d = 0; d < kDim; ++d) { o[d] /= denominator; }
            ref::rope(o.data(), kDim, col.position, freqs, true);
            std::copy(o.begin(), o.end(),
                      expected.begin() + (static_cast<std::ptrdiff_t>(c) * kHeads + h) * kDim);
        }
    }

    // Device call.
    std::vector<int> positions(static_cast<std::size_t>(t)), lanes(static_cast<std::size_t>(t));
    for (int c = 0; c < t; ++c) {
        positions[static_cast<std::size_t>(c)] = sc.columns[c].position;
        lanes[static_cast<std::size_t>(c)]     = sc.columns[c].lane;
    }
    DeviceBuffer d_q = to_device_bf16(q), d_sinks = to_device(sinks),
                 d_pos = to_device_i32(positions), d_lanes = to_device_i32(lanes),
                 d_ring    = to_device(st.ring);
    DeviceBuffer d_staging = sc.staged ? to_device(st.staging) : DeviceBuffer();
    DeviceBuffer d_main    = sc.ratio > 0 ? to_device(st.main) : DeviceBuffer();
    DeviceBuffer d_tables  = sc.ratio > 0 ? to_device_i32(st.tables) : DeviceBuffer();
    DeviceBuffer d_topk    = sc.ratio > 0 ? to_device_i32(st.topk) : DeviceBuffer();
    // Index planes are not read by attention; small valid planes satisfy the state contract.
    DeviceBuffer d_index(static_cast<std::size_t>(std::max(st.pages, 1)) *
                         std::max(st.rows_per_page, 1) * 64);
    DeviceBuffer d_index_scales(static_cast<std::size_t>(std::max(st.pages, 1)) *
                                std::max(st.rows_per_page, 1) * 4);
    ops::SwaRing ring{Tensor(d_ring.p, DType::U8, {528, 256, st.lanes})};
    ops::SwaStaging staging{};
    if (sc.staged) {
        staging = {Tensor(d_staging.p, DType::U8, {528, st.staging_rows}), sc.stage_at,
                   sc.truncated ? ops::SwaHistory::Truncated : ops::SwaHistory::Ring};
    }
    ops::CompressedKvState state{};
    ops::SparseMqaSelection selection{};
    if (sc.ratio > 0) {
        state     = {sc.ratio, Tensor(d_main.p, DType::U8, {288, st.rows_per_page, st.pages}),
                     Tensor(d_index.p, DType::U8, {64, st.rows_per_page, st.pages}),
                     Tensor(d_index_scales.p, DType::U8, {4, st.rows_per_page, st.pages}),
                     Tensor(d_tables.p, DType::I32, {st.logical_pages, st.lanes})};
        selection = {&state, Tensor(d_topk.p, DType::I32, {sc.selected, t})};
    }
    Tensor q_t(d_q.p, DType::BF16, {kDim, kHeads, t});
    Tensor pos_t(d_pos.p, DType::I32, {t});
    Tensor lanes_t(d_lanes.p, DType::I32, {t});
    Tensor sinks_t(d_sinks.p, DType::FP32, {kHeads});
    const ops::TailRope rope =
        sc.yarn ? ops::TailRope::Theta160000Yarn16 : ops::TailRope::Theta10000;
    const ops::SwaStaging* staging_ptr           = sc.staged ? &staging : nullptr;
    const ops::SparseMqaSelection* selection_ptr = sc.ratio > 0 ? &selection : nullptr;

    const bool block    = !sc.window_ends.empty();
    DeviceBuffer d_ends = block ? to_device_i32(sc.window_ends) : DeviceBuffer();
    Tensor ends_t(d_ends.p, DType::I32, {t});
    WorkspaceArena workspace(std::max<std::size_t>(
        block ? ops::sparse_mqa_block_attention_workspace_bytes(t)
              : ops::sparse_mqa_attention_workspace_bytes(t, sc.ratio > 0 ? sc.selected : 0),
        256));
    const std::size_t outputs = static_cast<std::size_t>(t) * kHeads * kDim;
    int failures              = 0;
    if (!quantized) {
        GuardedDeviceBuffer out(outputs * 2);
        Tensor out_t(out.data(), DType::BF16, {kDim, kHeads, t});
        ops::sparse_mqa_attention(q_t, pos_t, lanes_t, ring, staging_ptr, selection_ptr, sinks_t,
                                  rope, out_t, workspace, nullptr);
        cuda_synchronize();
        const std::vector<double> got = from_device_bf16(out.data(), outputs);
        failures += verify_reduction(label + " BF16", got, expected, kBf16Criterion);
        failures += out.verify_guards(label);
    } else {
        constexpr int kGroups = kHeads * kDim / 32;
        GuardedDeviceBuffer codes(static_cast<std::size_t>(t) * kGroups * 32);
        GuardedDeviceBuffer params(static_cast<std::size_t>(t) * kGroups * 8);
        ops::I8G32Activation out{Tensor(codes.data(), DType::I8, {32, t, kGroups}),
                                 Tensor(params.data(), DType::FP32, {2, t, kGroups})};
        if (block) {
            ops::sparse_mqa_block_attention(q_t, pos_t, ends_t, lanes_t, ring, sinks_t, rope, out,
                                            workspace, nullptr);
        } else {
            ops::sparse_mqa_attention(q_t, pos_t, lanes_t, ring, staging_ptr, selection_ptr,
                                      sinks_t, rope, out, workspace, nullptr);
        }
        cuda_synchronize();
        std::vector<std::int8_t> got_codes(static_cast<std::size_t>(t) * kGroups * 32);
        codes.copy_to_host(got_codes.data(), got_codes.size());
        std::vector<float> got_params(static_cast<std::size_t>(t) * kGroups * 2);
        params.copy_to_host(got_params.data(), got_params.size() * 4);
        for (int c = 0; c < t && failures == 0; ++c) {
            for (int g = 0; g < kGroups && failures == 0; ++g) {
                const std::size_t slot = static_cast<std::size_t>(g) * t + c;
                const float scale      = got_params[2 * slot];
                double amax            = 0.0;
                int code_sum           = 0;
                for (int i = 0; i < 32; ++i) {
                    amax = std::max(
                        amax,
                        std::fabs(expected[(static_cast<std::size_t>(c) * kGroups + g) * 32 + i]));
                    code_sum += got_codes[slot * 32 + i];
                }
                if (got_params[2 * slot + 1] != scale * static_cast<float>(code_sum)) {
                    std::cerr << label << ": scaled sum mismatch at column " << c << " group " << g
                              << '\n';
                    ++failures;
                }
                for (int i = 0; i < 32 && failures == 0; ++i) {
                    const double want =
                        expected[(static_cast<std::size_t>(c) * kGroups + g) * 32 + i];
                    const double got = static_cast<double>(got_codes[slot * 32 + i]) * scale;
                    if (std::fabs(got - want) >
                        0.5 * scale * (1.0 + 0x1p-10) + kI8g32Profile * amax) {
                        std::cerr << label << ": I8G32 column " << c << " row " << g * 32 + i
                                  << " got " << got << " want " << want << " scale " << scale
                                  << '\n';
                        ++failures;
                    }
                }
            }
        }
        failures += codes.verify_guards(label) + params.verify_guards(label);
    }
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (const int status = require_cuda(); status != 0) { return status; }
    int failures = 0;
    try {
        const bool sanitizer = sanitizer_scope(argc, argv);
        // Decode band (split keys): mixed lanes, a window clipped at the sequence start, a
        // padding column and an invalid lane.
        Scenario decode;
        decode.lanes   = 3;
        decode.columns = {{0, 2000}, {1, 50}, {2, 9000}, {0, -1}, {1, 3}, {7, 100}};
        failures += run_scenario(decode, false, 11U, "sparse_mqa_attention decode r2");
        failures += run_scenario(decode, true, 12U, "sparse_mqa_attention decode r2 I8G32");
        // T = 1 and 4 (the widest splits) and a selection whose slots end in a partial chunk.
        Scenario single;
        single.columns  = {{0, 30000}};
        single.selected = 300;
        failures += run_scenario(single, true, 21U, "sparse_mqa_attention T=1 n=300 I8G32");
        Scenario four;
        four.columns = {{0, 6000}, {0, 6001}, {1, 200}, {1, 201}};
        failures += run_scenario(four, false, 22U, "sparse_mqa_attention T=4");
        if (!sanitizer) {
            Scenario ratio1 = decode;
            ratio1.ratio    = 1;
            failures += run_scenario(ratio1, true, 13U, "sparse_mqa_attention decode r1 I8G32");
            Scenario window_only;
            window_only.ratio   = 0;
            window_only.yarn    = false;
            window_only.columns = {{0, 0}, {1, 126}, {1, 127}, {0, 40000}};
            failures += run_scenario(window_only, false, 14U, "sparse_mqa_attention window only");
            // The plan edges on the RTX 5090, both over full selections: T = 5, a cut call that
            // keeps the cluster merge, and T = 14, the widest call with the merge launch.
            for (const int width : {5, 14}) {
                Scenario edge;
                edge.lanes = width;
                for (int j = 0; j < width; ++j) { edge.columns.push_back({j, 1500 + 61 * j}); }
                failures += run_scenario(edge, width == 14, 60U + static_cast<std::uint32_t>(width),
                                         "sparse_mqa_attention T=" + std::to_string(width));
            }
        }
        // Verify-like block of one lane wide enough for one CTA per head group (T = 70).
        Scenario verify;
        for (int j = 0; j < 70; ++j) { verify.columns.push_back({1, 3000 + j}); }
        failures += run_scenario(verify, true, 15U, "sparse_mqa_attention T=70 I8G32");
        // Prefill chunks with staged window rows, with and without splits.
        for (const int width : {10, 96}) {
            Scenario prefill;
            prefill.staged   = true;
            prefill.stage_at = 5000;
            for (int j = 0; j < width; ++j) { prefill.columns.push_back({0, 5000 + j}); }
            failures += run_scenario(prefill, width > 64, 16U + static_cast<std::uint32_t>(width),
                                     "sparse_mqa_attention staged T=" + std::to_string(width));
            if (sanitizer) { break; }
        }
        // Decoder bounded replay: the 128-column tail of a prompt, its window truncated at the
        // tail start (ratio 1, the decoder's source), so early columns see only staged rows while
        // the ring holds unrelated rows of earlier positions.
        {
            Scenario replay;
            replay.ratio     = 1;
            replay.staged    = true;
            replay.truncated = true;
            replay.stage_at  = 7000;
            for (int j = 0; j < 128; ++j) { replay.columns.push_back({0, 7000 + j}); }
            failures += run_scenario(replay, true, 30U, "sparse_mqa_attention replay tail T=128");
        }
        // DSpark draft blocks: B lanes of five columns after committed positions a (one inside
        // the first window, one at 127, the others deep), the window ending at a + 5.
        for (const int lanes : {1, 4, 12}) {
            Scenario block;
            block.ratio = 0;
            block.yarn  = false;
            block.lanes = lanes;
            for (int lane = 0; lane < lanes; ++lane) {
                const int a = lane == 0 ? 3 : lane == 1 ? 127 : 1000 + 77 * lane;
                for (int i = 1; i <= 5; ++i) {
                    block.columns.push_back({lane, a + i});
                    block.window_ends.push_back(a + 5);
                }
            }
            if (lanes == 4) {
                // A padding block.
                for (int i = 0; i < 5; ++i) {
                    block.columns.push_back({0, -1});
                    block.window_ends.push_back(-1);
                }
            }
            failures += run_scenario(block, true, 40U + static_cast<std::uint32_t>(lanes),
                                     "sparse_mqa_block_attention B=" + std::to_string(lanes));
            if (sanitizer && lanes == 4) { break; }
        }
    } catch (const std::exception& error) {
        std::cerr << "sparse_mqa_attention: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " sparse_mqa_attention\n";
    return failures == 0 ? 0 : 1;
}
