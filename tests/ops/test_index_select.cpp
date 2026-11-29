// index_select: FP64 oracle of the indexer scores (forward.py _index_select) over the decoded
// MXFP4 index keys and the FP64-rotated query codec; selections compare as sets, a swap across the
// cut allowed only where the oracle scores lie within the route's score bound. Exact-tie inputs
// check the lower-row rule, and a 140,000-row column the recompute path.

#include "ninfer/ops/sparse_mqa.h"

#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"
#include "ops/sparse_mqa_reference.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
namespace ref = ninfer::test::sparse_mqa;

constexpr int kHeads  = 32;
constexpr int kDim    = 128;
constexpr int kTopK   = 512;
constexpr int kBlocks = 2048;
// Relative bound of the FP32 combination of the block dot products and the 32-head sum.
constexpr double kScoreRelative = 0x1p-17;
// A rotated query element closer than this (relative) to a codec boundary may encode either way.
constexpr double kRiskRelative = 0x1p-16;

struct Column {
    int lane;
    int position;
};

struct Keys {
    int ratio;
    int lanes;
    int rows_per_page;
    int logical_pages;
    int pages;
    std::vector<int> tables;
    std::vector<std::uint8_t> codes;  // [pages * rows][64]
    std::vector<std::uint8_t> scales; // [pages * rows][4]
    std::vector<float> decoded;       // [pages * rows][128]

    [[nodiscard]] const float* row(int lane, int i) const {
        const int page = tables[static_cast<std::size_t>(lane) * logical_pages + i / rows_per_page];
        return decoded.data() +
               (static_cast<std::size_t>(page) * rows_per_page + i % rows_per_page) * kDim;
    }
};

Keys make_keys(int ratio, int lanes, int max_rows, bool identical, std::uint32_t seed) {
    Keys k{};
    k.ratio         = ratio;
    k.lanes         = lanes;
    k.rows_per_page = 64 / ratio;
    k.logical_pages = (max_rows + k.rows_per_page - 1) / k.rows_per_page;
    k.pages         = k.logical_pages * lanes;
    std::vector<int> order(static_cast<std::size_t>(k.pages));
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    k.tables               = order;
    const std::size_t rows = static_cast<std::size_t>(k.pages) * k.rows_per_page;
    std::vector<float> x(rows * kDim);
    fill_uniform(x, seed + 1, -1.0F, 1.0F);
    for (std::size_t i = 0; i < x.size(); i += 37) { x[i] *= 6.0F; }
    if (identical) {
        for (std::size_t r = 1; r < rows; ++r) {
            std::copy_n(x.begin(), kDim, x.begin() + static_cast<std::ptrdiff_t>(r * kDim));
        }
    }
    k.codes.resize(rows * 64);
    k.scales.resize(rows * 4);
    k.decoded.resize(rows * kDim);
    std::vector<double> value(kDim);
    for (std::size_t r = 0; r < rows; ++r) {
        ref::encode_mxfp4_row(x.data() + r * kDim, k.codes.data() + r * 64,
                              k.scales.data() + r * 4);
        ref::decode_mxfp4_row(k.codes.data() + r * 64, k.scales.data() + r * 4, value.data());
        for (int d = 0; d < kDim; ++d) { k.decoded[r * kDim + d] = static_cast<float>(value[d]); }
    }
    return k;
}

// The oracle query of one column: decoded codes per head and the per-element flip bound.
struct Query {
    std::vector<double> q;    // [32][128]
    std::vector<double> flip; // [32][128]: bound on |q - q'| for an alternative encoding
    std::vector<double> w;    // [32]: head weight / sqrt(128 * 32)
};

Query make_query(const float* iq, const float* weights, int position) {
    Query out{std::vector<double>(kHeads * kDim), std::vector<double>(kHeads * kDim, 0.0),
              std::vector<double>(kHeads)};
    const auto freqs = ref::rope_freqs(true);
    for (int h = 0; h < kHeads; ++h) {
        std::vector<double> x(kDim);
        for (int d = 0; d < kDim; ++d) { x[d] = iq[h * kDim + d]; }
        ref::rope(x.data(), kDim, position, freqs);
        std::vector<float> x32(kDim);
        for (int d = 0; d < kDim; ++d) { x32[d] = static_cast<float>(x[d]); }
        std::uint8_t codes[64];
        std::uint8_t scales[4];
        ref::encode_mxfp4_row(x32.data(), codes, scales);
        ref::decode_mxfp4_row(codes, scales, out.q.data() + static_cast<std::ptrdiff_t>(h) * kDim);
        for (int b = 0; b < 4; ++b) {
            double amax = 0.0;
            for (int i = 0; i < 32; ++i) { amax = std::max(amax, std::fabs(x[32 * b + i])); }
            const double v        = std::max(amax, 6.0 * 0x1p-126) / 6.0;
            const double boundary = std::exp2(std::round(std::log2(v)));
            const bool scale_risk = std::fabs(v - boundary) <= kRiskRelative * boundary;
            const double s        = ref::ue8m0_value(scales[b]);
            for (int i = 0; i < 32; ++i) {
                const int d    = 32 * b + i;
                const double r = std::clamp(x[d] / s, -6.0, 6.0);
                const double a = std::fabs(r);
                // Distance to the nearest E2M1 midpoint.
                double nearest = std::numeric_limits<double>::infinity();
                for (const double m : {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}) {
                    nearest = std::min(nearest, std::fabs(a - m));
                }
                const bool risk = scale_risk || nearest <= kRiskRelative * std::max(a, 0.25);
                if (risk) {
                    out.flip[static_cast<std::size_t>(h) * kDim + d] =
                        scale_risk ? 2.0 * std::fabs(x[d]) + 2.0 * s : 2.0 * s;
                }
            }
        }
        out.w[h] = static_cast<double>(weights[h]) / 64.0;
    }
    return out;
}

struct Scored {
    double score;
    double bound;
};

Scored score_row(const Query& q, const float* key) {
    double total = 0.0;
    double mag   = 0.0;
    double flip  = 0.0;
    for (int h = 0; h < kHeads; ++h) {
        double dot     = 0.0;
        double abs_dot = 0.0;
        double h_flip  = 0.0;
        for (int d = 0; d < kDim; ++d) {
            const double p = q.q[static_cast<std::size_t>(h) * kDim + d] * key[d];
            dot += p;
            abs_dot += std::fabs(p);
            h_flip += q.flip[static_cast<std::size_t>(h) * kDim + d] * std::fabs(key[d]);
        }
        total += std::max(dot, 0.0) * q.w[h];
        mag += abs_dot * std::fabs(q.w[h]);
        flip += h_flip * std::fabs(q.w[h]);
    }
    return {total, kScoreRelative * mag + flip + 1e-30};
}

// Checks that `got` (ascending, -1 padded to its size) is a valid top-`k` subset of the candidates
// (ascending ids with oracle scores and bounds). exact: ties broken by the lower id with zero
// bound.
int check_selection(const std::vector<int>& got, const std::vector<int>& ids,
                    const std::vector<Scored>& scored, int width, const std::string& label) {
    const int k = std::min(width, static_cast<int>(ids.size()));
    for (int i = 0; i < width; ++i) {
        if ((i < k) != (got[static_cast<std::size_t>(i)] >= 0) ||
            (i > 0 && i < k &&
             got[static_cast<std::size_t>(i)] <= got[static_cast<std::size_t>(i) - 1])) {
            std::cerr << label << ": entry " << i << " (" << got[static_cast<std::size_t>(i)]
                      << ") breaks the ascending -1-padded layout of " << k << " entries\n";
            return 1;
        }
    }
    std::vector<bool> chosen(ids.size(), false);
    for (int i = 0; i < k; ++i) {
        const auto it = std::lower_bound(ids.begin(), ids.end(), got[static_cast<std::size_t>(i)]);
        if (it == ids.end() || *it != got[static_cast<std::size_t>(i)]) {
            std::cerr << label << ": entry " << got[static_cast<std::size_t>(i)]
                      << " is not a candidate\n";
            return 1;
        }
        chosen[static_cast<std::size_t>(it - ids.begin())] = true;
    }
    double weakest_in    = std::numeric_limits<double>::infinity();
    double strongest_out = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (chosen[i]) {
            weakest_in = std::min(weakest_in, scored[i].score + scored[i].bound);
        } else {
            strongest_out = std::max(strongest_out, scored[i].score - scored[i].bound);
        }
    }
    if (weakest_in < strongest_out) {
        std::cerr << label << ": a selected candidate (" << weakest_in
                  << " with its bound) ranks below an unselected one (" << strongest_out << ")\n";
        return 1;
    }
    return 0;
}

// Exact-tie expectation: the first `width` candidates.
int check_first(const std::vector<int>& got, const std::vector<int>& ids, int width,
                const std::string& label) {
    std::vector<int> want(static_cast<std::size_t>(width), -1);
    std::copy_n(ids.begin(), std::min<std::size_t>(ids.size(), static_cast<std::size_t>(width)),
                want.begin());
    return verify_exact((label + " ties").c_str(), got, want);
}

struct Case {
    ops::IndexSelectMode mode;
    int ratio;
    bool identical;
    std::vector<Column> columns;
    std::string name;
};

// Runs a case; `pools` holds the pool_in columns for PoolMasked, and receives pool_out for
// FullWithPool.
int run_case(const Case& c, std::vector<int>& pools, std::uint32_t seed) {
    const int t  = static_cast<int>(c.columns.size());
    int lanes    = 1;
    int max_rows = 1;
    for (const Column& col : c.columns) {
        lanes    = std::max(lanes, col.lane + 1);
        max_rows = std::max(max_rows, (std::max(col.position, 0) + 1) / c.ratio + 1);
    }
    const Keys keys = make_keys(c.ratio, lanes, max_rows, c.identical, seed);
    std::vector<float> iq(static_cast<std::size_t>(t) * kHeads * kDim);
    fill_uniform(iq, seed + 2, -2.0F, 2.0F);
    std::vector<float> weights(static_cast<std::size_t>(t) * kHeads);
    fill_uniform(weights, seed + 3, -1.0F, 1.0F);
    std::vector<int> positions(static_cast<std::size_t>(t)), lane_ids(static_cast<std::size_t>(t));
    for (int i = 0; i < t; ++i) {
        positions[static_cast<std::size_t>(i)] = c.columns[static_cast<std::size_t>(i)].position;
        lane_ids[static_cast<std::size_t>(i)]  = c.columns[static_cast<std::size_t>(i)].lane;
    }
    if (c.mode == ops::IndexSelectMode::PoolMasked &&
        pools.size() != static_cast<std::size_t>(t) * kBlocks) {
        throw std::logic_error("PoolMasked case needs pool columns");
    }

    DeviceBuffer d_iq = to_device(iq), d_w = to_device(weights), d_pos = to_device_i32(positions),
                 d_lanes = to_device_i32(lane_ids), d_codes = to_device(keys.codes),
                 d_scales = to_device(keys.scales), d_tables = to_device_i32(keys.tables);
    DeviceBuffer d_pool_in =
        c.mode == ops::IndexSelectMode::PoolMasked ? to_device_i32(pools) : DeviceBuffer();
    GuardedDeviceBuffer topk(static_cast<std::size_t>(t) * kTopK * 4);
    GuardedDeviceBuffer pool_out(static_cast<std::size_t>(t) * kBlocks * 4);
    topk.fill(0x5a);
    pool_out.fill(0x5a);
    // The main plane is not read by index_select; it only completes the state view.
    DeviceBuffer d_main(static_cast<std::size_t>(keys.pages) * keys.rows_per_page * 288);
    const ops::CompressedKvState state{
        c.ratio, Tensor(d_main.p, DType::U8, {288, keys.rows_per_page, keys.pages}),
        Tensor(d_codes.p, DType::U8, {64, keys.rows_per_page, keys.pages}),
        Tensor(d_scales.p, DType::U8, {4, keys.rows_per_page, keys.pages}),
        Tensor(d_tables.p, DType::I32, {keys.logical_pages, keys.lanes})};
    Tensor pool_in_t = c.mode == ops::IndexSelectMode::PoolMasked
                           ? Tensor(d_pool_in.p, DType::I32, {kBlocks, t})
                           : Tensor();
    Tensor topk_t(topk.data(), DType::I32, {kTopK, t});
    Tensor pool_out_t = c.mode == ops::IndexSelectMode::FullWithPool
                            ? Tensor(pool_out.data(), DType::I32, {kBlocks, t})
                            : Tensor();
    WorkspaceArena workspace(
        std::max<std::size_t>(ops::index_select_workspace_bytes(t, state, c.mode), 256));
    ops::index_select(Tensor(d_iq.p, DType::FP32, {kDim, kHeads, t}),
                      Tensor(d_w.p, DType::FP32, {kHeads, t}), Tensor(d_pos.p, DType::I32, {t}),
                      Tensor(d_lanes.p, DType::I32, {t}), state, ops::TailRope::Theta160000Yarn16,
                      c.mode, pool_in_t, topk_t, pool_out_t, workspace, nullptr);
    cuda_synchronize();
    std::vector<int> got_topk(static_cast<std::size_t>(t) * kTopK);
    topk.copy_to_host(got_topk.data(), got_topk.size() * 4);
    std::vector<int> got_pool(static_cast<std::size_t>(t) * kBlocks);
    pool_out.copy_to_host(got_pool.data(), got_pool.size() * 4);

    int failures = topk.verify_guards(c.name) + pool_out.verify_guards(c.name);
    for (int i = 0; i < t && failures == 0; ++i) {
        const Column col        = c.columns[static_cast<std::size_t>(i)];
        const std::string label = c.name + " column " + std::to_string(i);
        const std::vector<int> got(got_topk.begin() + static_cast<std::ptrdiff_t>(i) * kTopK,
                                   got_topk.begin() + static_cast<std::ptrdiff_t>(i + 1) * kTopK);
        std::vector<int> ids;
        const int visible = col.position >= 0 && col.lane >= 0 && col.lane < lanes
                                ? (col.position + 1) / c.ratio
                                : 0;
        if (c.mode == ops::IndexSelectMode::PoolMasked) {
            for (int j = 0; j < kBlocks; ++j) {
                const int block = pools[static_cast<std::size_t>(i) * kBlocks + j];
                if (block < 0) { break; }
                for (int r = 8 * block; r < std::min(8 * block + 8, visible); ++r) {
                    ids.push_back(r);
                }
            }
        } else {
            ids.resize(static_cast<std::size_t>(visible));
            std::iota(ids.begin(), ids.end(), 0);
        }
        const bool ranked = ids.size() > static_cast<std::size_t>(kTopK);
        std::vector<Scored> scored;
        Query query;
        if (ranked || c.mode == ops::IndexSelectMode::FullWithPool) {
            query = make_query(iq.data() + static_cast<std::size_t>(i) * kHeads * kDim,
                               weights.data() + static_cast<std::size_t>(i) * kHeads, col.position);
            scored.reserve(ids.size());
            for (const int r : ids) { scored.push_back(score_row(query, keys.row(col.lane, r))); }
        }
        if (!ranked) {
            std::vector<int> want(kTopK, -1);
            std::copy(ids.begin(), ids.end(), want.begin());
            failures += verify_exact((label + " listing").c_str(), got, want);
        } else if (c.identical) {
            failures += check_first(got, ids, kTopK, label);
        } else {
            failures += check_selection(got, ids, scored, kTopK, label);
        }
        if (c.mode != ops::IndexSelectMode::FullWithPool || failures != 0) { continue; }
        const std::vector<int> got_blocks(
            got_pool.begin() + static_cast<std::ptrdiff_t>(i) * kBlocks,
            got_pool.begin() + static_cast<std::ptrdiff_t>(i + 1) * kBlocks);
        const int nb = (visible + 7) / 8;
        std::vector<int> block_ids(static_cast<std::size_t>(nb));
        std::iota(block_ids.begin(), block_ids.end(), 0);
        std::vector<Scored> block_scores(static_cast<std::size_t>(nb),
                                         {-std::numeric_limits<double>::infinity(), 0.0});
        for (std::size_t r = 0; r < ids.size(); ++r) {
            Scored& b = block_scores[static_cast<std::size_t>(ids[r] / 8)];
            if (scored[r].score > b.score) { b.score = scored[r].score; }
            b.bound = std::max(b.bound, scored[r].bound);
        }
        if (nb > 0) { block_scores.back() = {std::numeric_limits<double>::infinity(), 0.0}; }
        if (c.identical && nb > kBlocks) {
            // Equal block values: the 2047 lowest blocks and the pinned newest one.
            std::vector<int> want(kBlocks);
            std::iota(want.begin(), want.end() - 1, 0);
            want.back() = nb - 1;
            failures += verify_exact((label + " pool ties").c_str(), got_blocks, want);
        } else {
            failures +=
                check_selection(got_blocks, block_ids, block_scores, kBlocks, label + " pool");
        }
    }
    if (c.mode == ops::IndexSelectMode::FullWithPool) { pools = got_pool; }
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (const int status = require_cuda(); status != 0) { return status; }
    int failures = 0;
    try {
        const bool sanitizer = sanitizer_scope(argc, argv);
        std::vector<int> pools;
        // Ratio 2: short columns listed whole, the 512 / 513 boundary, long columns, padding.
        failures +=
            run_case({ops::IndexSelectMode::Full,
                      2,
                      false,
                      {{0, 30}, {1, 1023}, {1, 1025}, {2, 19999}, {0, -1}, {0, 0}, {2, 8191}},
                      "index_select Full r2"},
                     pools, 101U);
        // A state of at most 128 units: one slice lists each column directly.
        failures += run_case({ops::IndexSelectMode::Full,
                              2,
                              false,
                              {{0, 1500}, {0, 700}, {1, 1999}, {1, -1}},
                              "index_select single slice r2"},
                             pools, 105U);
        // Ratio 1 with the candidate pool: fewer and more than 2048 visible blocks.
        failures += run_case({ops::IndexSelectMode::FullWithPool,
                              1,
                              false,
                              {{0, 300}, {1, 16383}, {1, 16384}, {0, 25000}, {2, 3000}},
                              "index_select FullWithPool r1"},
                             pools, 102U);
        // The pools just produced restrict the consumer layers' selection.
        failures += run_case({ops::IndexSelectMode::PoolMasked,
                              1,
                              false,
                              {{0, 300}, {1, 16383}, {1, 16384}, {0, 25000}, {2, 3000}},
                              "index_select PoolMasked r1"},
                             pools, 102U);
        if (!sanitizer) {
            failures += run_case({ops::IndexSelectMode::FullWithPool,
                                  1,
                                  true,
                                  {{0, 20000}, {0, 700}},
                                  "index_select exact ties r1"},
                                 pools, 103U);
            // More candidates than the merge's 16384-key cache: the merge streams them from the
            // workspace.
            failures += run_case({ops::IndexSelectMode::FullWithPool,
                                  1,
                                  false,
                                  {{0, 139999}},
                                  "index_select long r1"},
                                 pools, 104U);
            // Prefill widths: one slice per column (at most 16384 rows), and a call wider than
            // one launch's slice budget (live columns in both launches, padding elsewhere).
            Case wide{ops::IndexSelectMode::Full, 2, false, {}, "index_select wide r2"};
            for (int j = 0; j < 170; ++j) { wide.columns.push_back({j % 2, 3000 + 7 * j}); }
            failures += run_case(wide, pools, 106U);
            Case wide_pool{
                ops::IndexSelectMode::FullWithPool, 1, false, {}, "index_select wide pool r1"};
            for (int j = 0; j < 170; ++j) { wide_pool.columns.push_back({0, 2000 + 5 * j}); }
            failures += run_case(wide_pool, pools, 107U);
            Case groups{ops::IndexSelectMode::Full, 1, false, {}, "index_select launch groups r1"};
            for (int j = 0; j < 400; ++j) { groups.columns.push_back({0, -1}); }
            groups.columns[5]   = {0, 199999};
            groups.columns[350] = {0, 150000};
            failures += run_case(groups, pools, 108U);
        }
    } catch (const std::exception& error) {
        std::cerr << "index_select: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " index_select\n";
    return failures == 0 ? 0 : 1;
}
