// swa_kv_append, swa_kv_stage, swa_ring_commit, kv_compress and kv_compress_commit: FP64 oracles
// of the row norms, pooling and rotations (forward.py), compared through the codec boundary rule
// of sparse_mqa_codec_check.h; placement, untouched state and the raw copies compare exactly.

#include "core/cuda_event.h"
#include "core/decode_graph.h"
#include "ninfer/ops/sparse_mqa.h"

#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"
#include "ops/sparse_mqa_codec_check.h"
#include "ops/sparse_mqa_reference.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
namespace ref = ninfer::test::sparse_mqa;

constexpr std::uint8_t kSentinel = 0x5a;

std::vector<float> random_rows(std::size_t n, std::uint32_t seed, float spread) {
    std::vector<float> v(n);
    fill_uniform(v, seed, -spread, spread);
    // A few outliers per row so block scales vary.
    for (std::size_t i = 0; i < n; i += 97) { v[i] *= 9.0F; }
    return v;
}

// ---- sliding window --------------------------------------------------------------------------

int check_swa_column(const std::vector<float>& kv, const std::vector<float>& weight, int column,
                     int position, bool yarn, const std::uint8_t* row, const std::string& label) {
    std::vector<double> y(512);
    for (int i = 0; i < 512; ++i) { y[i] = kv[static_cast<std::size_t>(column) * 512 + i]; }
    ref::rmsnorm(y.data(), 512, weight.data());
    ref::rope(y.data(), 512, position, ref::rope_freqs(yarn));
    return ref::check_swa_row(y.data(), row, label);
}

enum class AppendProfile { KvOnly, QueryCodes, QueryCodesAndBf16 };

int run_swa_append(bool yarn, std::uint32_t seed, AppendProfile profile = AppendProfile::KvOnly) {
    constexpr int kLanes = 3;
    // Lane, position: decode columns, a verify block of one lane, padding and an invalid lane.
    const std::vector<int> lanes     = {0, 1, 2, 2, 2, 2, 1, 0, 5, -1};
    const std::vector<int> positions = {0, 255, 300000, 300001, 300002, 300003, 1 << 23, 77, 9, 4};
    const int t = profile == AppendProfile::QueryCodes ? 1 : static_cast<int>(lanes.size());
    std::vector<int> pos        = positions;
    pos[7]                      = -1; // padding column
    const std::vector<float> kv = random_rows(static_cast<std::size_t>(t) * 512, seed, 3.0F);
    std::vector<float> weight(512);
    fill_uniform(weight, seed + 1, 0.5F, 1.5F);

    const std::size_t ring_bytes = static_cast<std::size_t>(kLanes) * 256 * 528;
    GuardedDeviceBuffer ring(ring_bytes);
    ring.fill(kSentinel);
    DeviceBuffer d_kv = to_device(kv), d_w = to_device(weight), d_pos = to_device_i32(pos),
                 d_lanes = to_device_i32(lanes);
    ops::SwaRing view{Tensor(ring.data(), DType::U8, {528, 256, kLanes})};
    Tensor kv_t(d_kv.p, DType::FP32, {512, t});
    Tensor w_t(d_w.p, DType::FP32, {512});
    Tensor pos_t(d_pos.p, DType::I32, {t});
    Tensor lanes_t(d_lanes.p, DType::I32, {t});
    const auto rope = yarn ? ops::TailRope::Theta160000Yarn16 : ops::TailRope::Theta10000;
    int failures    = 0;
    if (profile == AppendProfile::KvOnly) {
        ops::swa_kv_append(kv_t, w_t, pos_t, lanes_t, rope, view, nullptr);
        cuda_synchronize();
    } else {
        constexpr int dim = ops::kSwaNormalizedQueryDim;
        constexpr ReductionCriterion kBf16Criterion{0x1p-8, 0.0, 0x1p-7};
        constexpr double kNormProfile = 0x1p-14;
        const bool bf16               = profile == AppendProfile::QueryCodesAndBf16;
        auto query = random_rows(static_cast<std::size_t>(t) * dim, seed + 2, 0.3F);
        if (bf16) { std::fill_n(query.begin() + dim, dim, 0.0F); }
        std::vector<float> gain(dim);
        fill_uniform(gain, seed + 3, 0.5F, 1.5F);
        const DeviceBuffer d_q = to_device(query), d_gain = to_device(gain);
        const Tensor q(d_q.p, DType::FP32, {dim, t}), g(d_gain.p, DType::FP32, {dim});
        const int capacity      = t + 3;
        const std::size_t elems = static_cast<std::size_t>(capacity) * dim;
        GuardedDeviceBuffer codes(elems);
        GuardedDeviceBuffer params(elems / 32 * 2 * sizeof(float));
        GuardedDeviceBuffer bf(query.size() * sizeof(std::uint16_t));
        Tensor query_bf16(bf.data(), DType::BF16, {dim, t});
        const ops::I8G32Activation storage{
            Tensor(codes.data(), DType::I8, {32, capacity, dim / 32}),
            Tensor(params.data(), DType::FP32, {2, capacity, dim / 32})};
        auto query_i8 = ops::i8g32_activation_columns(storage, 0, t);
        const CudaStream stream;
        const auto enqueue = [&] {
            ops::swa_kv_append_normalized_query(kv_t, w_t, pos_t, lanes_t, rope, view, q, g,
                                                query_i8, bf16 ? &query_bf16 : nullptr,
                                                stream.get());
        };
        if (bf16) {
            DecodeGraphDefinition definition;
            definition.capture(stream.get(), enqueue);
            DecodeGraphExecutable executable;
            executable.instantiate(definition);
            executable.launch(stream.get());
            cuda_check(cudaStreamSynchronize(stream.get()), "normalized query graph");
        } else {
            enqueue();
            cuda_check(cudaStreamSynchronize(stream.get()), "normalized query");
        }
        std::vector<double> want(query.begin(), query.end());
        for (int c = 0; c < t; ++c) {
            ref::rmsnorm(want.data() + static_cast<std::size_t>(c) * dim, dim, gain.data());
        }
        if (bf16) {
            failures += verify_reduction("SWA BF16 query", from_device_bf16(bf.data(), want.size()),
                                         want, kBf16Criterion);
        }
        const auto c8 = from_device<std::int8_t>(codes.data(), elems);
        const auto p  = from_device<float>(params.data(), elems / 16);
        for (int c = 0; c < t; ++c) {
            for (int group = 0; group < dim / 32; ++group) {
                const std::size_t slot = static_cast<std::size_t>(group) * capacity + c;
                const std::size_t first =
                    static_cast<std::size_t>(c) * dim + std::size_t{32} * group;
                const float scale = p[2 * slot];
                double amax       = 0.0;
                double error      = 0.0;
                int sum           = 0;
                bool valid        = std::isfinite(scale) && scale >= 0.0F;
                for (int d = 0; d < 32; ++d) {
                    // NOLINTNEXTLINE(bugprone-signed-char-misuse): I8G32 codes are signed values.
                    const int code = static_cast<int>(c8[slot * 32 + d]);
                    sum += code;
                    amax  = std::max(amax, std::fabs(want[first + d]));
                    error = std::max(
                        error, std::fabs(code * static_cast<double>(scale) - want[first + d]));
                    valid &= code >= -127 && (scale != 0.0F || code == 0);
                }
                if (!valid || p[2 * slot + 1] != scale * static_cast<float>(sum) ||
                    std::fabs(127.0 * scale - amax) > kNormProfile * amax ||
                    error > 0.501 * scale + kNormProfile * amax) {
                    std::cerr << "SWA I8G32 query mismatch at column " << c << " group " << group
                              << '\n';
                    ++failures;
                }
            }
        }
        failures += codes.verify_guards("SWA query codes") +
                    params.verify_guards("SWA query params") + bf.verify_guards("SWA BF16 query");
    }
    std::vector<std::uint8_t> got(ring_bytes);
    ring.copy_to_host(got.data(), got.size());

    const std::string label = std::string("swa_kv_append ") + (yarn ? "yarn" : "theta10000");
    std::vector<bool> written(ring_bytes, false);
    for (int c = 0; c < t; ++c) {
        if (pos[c] < 0 || lanes[c] < 0 || lanes[c] >= kLanes) { continue; }
        const std::size_t offset =
            (static_cast<std::size_t>(lanes[c]) * 256 + (pos[c] & 255)) * 528;
        std::fill(written.begin() + static_cast<std::ptrdiff_t>(offset),
                  written.begin() + static_cast<std::ptrdiff_t>(offset + 528), true);
        failures += check_swa_column(kv, weight, c, pos[c], yarn, got.data() + offset,
                                     label + " column " + std::to_string(c));
    }
    for (std::size_t i = 0; i < ring_bytes; ++i) {
        if (!written[i] && got[i] != kSentinel) {
            std::cerr << label << ": ring byte " << i << " outside the written rows changed\n";
            ++failures;
            break;
        }
    }
    return failures + ring.verify_guards(label);
}

int run_swa_stage_commit(std::uint32_t seed) {
    constexpr int kLanes = 2;
    constexpr int kLane  = 1;
    // A 300-row chunk starting at 1000: the commit copies the last 128 rows.
    for (const int count : {300, 37}) {
        const int start = 1000;
        const int t     = count;
        std::vector<int> pos(t);
        std::iota(pos.begin(), pos.end(), start);
        const std::vector<float> kv = random_rows(static_cast<std::size_t>(t) * 512, seed, 2.0F);
        std::vector<float> weight(512);
        fill_uniform(weight, seed + 3, 0.5F, 1.5F);
        GuardedDeviceBuffer staging(static_cast<std::size_t>(t + 5) * 528);
        GuardedDeviceBuffer ring(static_cast<std::size_t>(kLanes) * 256 * 528);
        staging.fill(kSentinel);
        ring.fill(kSentinel);
        DeviceBuffer d_kv = to_device(kv), d_w = to_device(weight), d_pos = to_device_i32(pos);
        ops::SwaStaging stage{Tensor(staging.data(), DType::U8, {528, t + 5}), start};
        ops::SwaRing view{Tensor(ring.data(), DType::U8, {528, 256, kLanes})};
        Tensor kv_t(d_kv.p, DType::FP32, {512, t});
        Tensor w_t(d_w.p, DType::FP32, {512});
        Tensor pos_t(d_pos.p, DType::I32, {t});
        ops::swa_kv_stage(kv_t, w_t, pos_t, ops::TailRope::Theta160000Yarn16, stage, nullptr);
        ops::swa_ring_commit(stage, count, kLane, view, nullptr);
        cuda_synchronize();

        const std::string label = "swa_kv_stage/commit count=" + std::to_string(count);
        std::vector<std::uint8_t> staged(static_cast<std::size_t>(t + 5) * 528);
        staging.copy_to_host(staged.data(), staged.size());
        std::vector<std::uint8_t> rings(static_cast<std::size_t>(kLanes) * 256 * 528);
        ring.copy_to_host(rings.data(), rings.size());
        int failures = 0;
        for (int c = 0; c < t && failures == 0; ++c) {
            failures += check_swa_column(kv, weight, c, pos[c], true,
                                         staged.data() + static_cast<std::size_t>(c) * 528,
                                         label + " row " + std::to_string(c));
        }
        if (std::any_of(staged.begin() + static_cast<std::ptrdiff_t>(t) * 528, staged.end(),
                        [](std::uint8_t b) { return b != kSentinel; })) {
            std::cerr << label << ": staging rows past the chunk changed\n";
            ++failures;
        }
        const int first = std::max(0, count - 128);
        for (int slot = 0; slot < 256 * kLanes; ++slot) {
            const int lane          = slot / 256;
            const int ring_slot     = slot % 256;
            const std::uint8_t* row = rings.data() + static_cast<std::size_t>(slot) * 528;
            int source              = -1;
            for (int r = first; r < count; ++r) {
                if (lane == kLane && ((start + r) & 255) == ring_slot) { source = r; }
            }
            const bool same =
                source >= 0
                    ? std::equal(row, row + 528,
                                 staged.data() + static_cast<std::size_t>(source) * 528)
                    : std::all_of(row, row + 528, [](std::uint8_t b) { return b == kSentinel; });
            if (!same) {
                std::cerr << label << ": ring slot " << slot << " mismatch (source " << source
                          << ")\n";
                ++failures;
                break;
            }
        }
        failures += staging.verify_guards(label) + ring.verify_guards(label);
        if (failures != 0) { return failures; }
    }
    return 0;
}

// ---- compressor --------------------------------------------------------------------------------

struct PagedPlanes {
    int ratio;
    int pages;
    int logical_pages;
    int lanes;
    std::vector<int> tables; // [lanes][logical_pages]
    GuardedDeviceBuffer main;
    GuardedDeviceBuffer codes;
    GuardedDeviceBuffer scales;
    DeviceBuffer d_tables;

    PagedPlanes(int ratio_in, int pages_in, int logical_in, int lanes_in, std::uint32_t seed)
        : ratio(ratio_in), pages(pages_in), logical_pages(logical_in), lanes(lanes_in),
          tables(static_cast<std::size_t>(lanes_in) * logical_in, -1),
          main(static_cast<std::size_t>(pages_in) * rows() * 288),
          codes(static_cast<std::size_t>(pages_in) * rows() * 64),
          scales(static_cast<std::size_t>(pages_in) * rows() * 4) {
        std::vector<int> order(static_cast<std::size_t>(pages));
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(seed);
        std::shuffle(order.begin(), order.end(), rng);
        // Each lane maps its first pages / lanes logical pages; the rest stay unmapped.
        std::size_t next = 0;
        for (int lane = 0; lane < lanes; ++lane) {
            for (int logical = 0; logical < std::min(pages / lanes, logical_pages); ++logical) {
                tables[static_cast<std::size_t>(lane) * logical_pages + logical] = order[next++];
            }
        }
        main.fill(kSentinel);
        codes.fill(kSentinel);
        scales.fill(kSentinel);
        d_tables = to_device_i32(tables);
    }

    [[nodiscard]] int rows() const { return 64 / ratio; }

    ops::CompressedKvState view() {
        return {ratio, Tensor(main.data(), DType::U8, {288, rows(), pages}),
                Tensor(codes.data(), DType::U8, {64, rows(), pages}),
                Tensor(scales.data(), DType::U8, {4, rows(), pages}),
                Tensor(d_tables.p, DType::I32, {logical_pages, lanes})};
    }

    // Physical page and slot of compressed row `row` of `lane`, or -1.
    [[nodiscard]] int page_of(int lane, int row) const {
        const int logical = row / rows();
        return logical < logical_pages
                   ? tables[static_cast<std::size_t>(lane) * logical_pages + logical]
                   : -1;
    }
};

int run_compress(int ratio, std::uint32_t seed) {
    constexpr int kLanes = 3;
    // Columns of lane 0: a run 5..8 (5 pairs with pending, 7 with the in-call column 6); lane 1
    // a single odd column (pending) and an even one; lane 2 a row in an unmapped page; padding.
    const std::vector<int> lanes   = {0, 0, 0, 0, 1, 1, 2, 0, 4};
    const std::vector<int> pos     = {5, 6, 7, 8, 11, 70, 1999, -1, 3};
    const int t                    = static_cast<int>(lanes.size());
    const std::vector<float> kv    = random_rows(static_cast<std::size_t>(t) * 512, seed, 2.0F);
    const std::vector<float> score = random_rows(static_cast<std::size_t>(t) * 512, seed + 1, 3.0F);
    const std::vector<float> pending =
        random_rows(static_cast<std::size_t>(kLanes) * 1024, seed + 2, 2.0F);
    std::vector<float> norm(512), key_norm(128), key_weight(128 * 512);
    fill_uniform(norm, seed + 3, 0.5F, 1.5F);
    fill_uniform(key_norm, seed + 4, 0.5F, 1.5F);
    fill_uniform(key_weight, seed + 5, -0.08F, 0.08F);
    round_to_bf16(key_weight);

    PagedPlanes planes(ratio, 12, 40 / ratio, kLanes, seed);
    // Every lane maps logical pages 0..3; lane 2's row of position 1999 (logical page 31) is
    // dropped: past the table at ratio 2 (20 logical pages), an unmapped entry at ratio 1.
    DeviceBuffer d_kv = to_device(kv), d_score = to_device(score), d_pending = to_device(pending),
                 d_norm = to_device(norm), d_key_norm = to_device(key_norm),
                 d_key_weight = to_device_bf16(key_weight), d_pos = to_device_i32(pos),
                 d_lanes         = to_device_i32(lanes);
    ops::CompressedKvState state = planes.view();
    Tensor kv_t(d_kv.p, DType::FP32, {512, t});
    Tensor score_t   = ratio == 2 ? Tensor(d_score.p, DType::FP32, {512, t}) : Tensor();
    Tensor pending_t = ratio == 2 ? Tensor(d_pending.p, DType::FP32, {512, 2, kLanes}) : Tensor();
    ops::kv_compress(kv_t, score_t, pending_t, Tensor(d_norm.p, DType::FP32, {512}),
                     Tensor(d_key_weight.p, DType::BF16, {512, 128}),
                     Tensor(d_key_norm.p, DType::FP32, {128}), Tensor(d_pos.p, DType::I32, {t}),
                     Tensor(d_lanes.p, DType::I32, {t}), ops::TailRope::Theta160000Yarn16, state,
                     nullptr);
    cuda_synchronize();

    const std::string label = "kv_compress ratio " + std::to_string(ratio);
    const int rows          = planes.rows();
    std::vector<std::uint8_t> main(planes.main.bytes()), codes(planes.codes.bytes()),
        scales(planes.scales.bytes());
    planes.main.copy_to_host(main.data(), main.size());
    planes.codes.copy_to_host(codes.data(), codes.size());
    planes.scales.copy_to_host(scales.data(), scales.size());
    std::vector<bool> written(static_cast<std::size_t>(planes.pages) * rows, false);
    const auto freqs = ref::rope_freqs(true);
    int failures     = 0;
    for (int c = 0; c < t; ++c) {
        const int p = pos[c];
        if (p < 0 || lanes[c] < 0 || lanes[c] >= kLanes || (p + 1) % ratio != 0) { continue; }
        const int group = p / ratio;
        const int page  = planes.page_of(lanes[c], group);
        if (page < 0) { continue; }
        const int slot                                        = group % rows;
        written[static_cast<std::size_t>(page) * rows + slot] = true;
        std::vector<double> latent(512);
        for (int d = 0; d < 512; ++d) {
            const double own = kv[static_cast<std::size_t>(c) * 512 + d];
            if (ratio == 1) {
                latent[d] = own;
                continue;
            }
            const bool in_call = c > 0 && lanes[c - 1] == lanes[c] && pos[c - 1] == p - 1;
            const double ka    = in_call ? kv[static_cast<std::size_t>(c - 1) * 512 + d]
                                         : pending[static_cast<std::size_t>(lanes[c]) * 1024 + d];
            const double sa    = in_call
                                     ? score[static_cast<std::size_t>(c - 1) * 512 + d]
                                     : pending[static_cast<std::size_t>(lanes[c]) * 1024 + 512 + d];
            const double sb    = score[static_cast<std::size_t>(c) * 512 + d];
            const double m     = std::max(sa, sb);
            const double ea    = std::exp(sa - m);
            const double eb    = std::exp(sb - m);
            latent[d]          = (ea * ka + eb * own) / (ea + eb);
        }
        ref::rmsnorm(latent.data(), 512, norm.data());
        std::vector<double> key(128, 0.0);
        for (int o = 0; o < 128; ++o) {
            for (int d = 0; d < 512; ++d) {
                key[o] += static_cast<double>(key_weight[static_cast<std::size_t>(o) * 512 + d]) *
                          latent[d];
            }
        }
        ref::rmsnorm(key.data(), 128, key_norm.data());
        ref::rope(latent.data(), 512, group * ratio, freqs);
        ref::rope(key.data(), 128, group * ratio, freqs);
        const std::size_t row   = static_cast<std::size_t>(page) * rows + slot;
        const std::string where = label + " column " + std::to_string(c);
        failures += ref::check_main_row(latent.data(), main.data() + row * 288, where + " main");
        failures += ref::check_mxfp4_row(key.data(), codes.data() + row * 64,
                                         scales.data() + row * 4, where + " index key");
    }
    for (std::size_t r = 0; r < written.size(); ++r) {
        if (written[r]) { continue; }
        const bool clean = std::all_of(main.begin() + static_cast<std::ptrdiff_t>(r * 288),
                                       main.begin() + static_cast<std::ptrdiff_t>(r * 288 + 288),
                                       [](std::uint8_t b) { return b == kSentinel; }) &&
                           std::all_of(codes.begin() + static_cast<std::ptrdiff_t>(r * 64),
                                       codes.begin() + static_cast<std::ptrdiff_t>(r * 64 + 64),
                                       [](std::uint8_t b) { return b == kSentinel; }) &&
                           std::all_of(scales.begin() + static_cast<std::ptrdiff_t>(r * 4),
                                       scales.begin() + static_cast<std::ptrdiff_t>(r * 4 + 4),
                                       [](std::uint8_t b) { return b == kSentinel; });
        if (!clean) {
            std::cerr << label << ": row " << r << " was written but completes no group\n";
            ++failures;
            break;
        }
    }
    failures += planes.main.verify_guards(label) + planes.codes.verify_guards(label) +
                planes.scales.verify_guards(label);
    return failures;
}

int run_compress_commit(std::uint32_t seed) {
    constexpr int kLanes         = 3;
    const std::vector<int> lanes = {0, 1, 2, 2, 9, 1};
    const std::vector<int> pos   = {4, 7, 10, 11, 2, 12};
    // The Op reads the list from entry 1, a 4-byte offset that is not 16-byte aligned. Entry 0,
    // column 5 (lane 1, even), would commit if it were read.
    const std::vector<int> columns = {5, 0, 1, 2, -1, 4};
    const int t                    = static_cast<int>(lanes.size());
    const std::vector<float> kv    = random_rows(static_cast<std::size_t>(t) * 512, seed, 2.0F);
    const std::vector<float> score = random_rows(static_cast<std::size_t>(t) * 512, seed + 1, 2.0F);
    std::vector<float> pending(static_cast<std::size_t>(kLanes) * 1024, -123.0F);
    DeviceBuffer d_kv = to_device(kv), d_score = to_device(score), d_pending = to_device(pending),
                 d_pos = to_device_i32(pos), d_lanes = to_device_i32(lanes),
                 d_columns = to_device_i32(columns);
    Tensor pending_t(d_pending.p, DType::FP32, {512, 2, kLanes});
    ops::kv_compress_commit(Tensor(d_kv.p, DType::FP32, {512, t}),
                            Tensor(d_score.p, DType::FP32, {512, t}),
                            Tensor(d_pos.p, DType::I32, {t}), Tensor(d_lanes.p, DType::I32, {t}),
                            Tensor(static_cast<std::int32_t*>(d_columns.p) + 1, DType::I32,
                                   {static_cast<int>(columns.size()) - 1}),
                            pending_t, nullptr);
    cuda_synchronize();
    std::vector<float> want = pending;
    // Column 0 (lane 0, even) and column 2 (lane 2, even) commit; column 1 is odd, columns 3 and 5
    // are not listed, column 4 has an invalid lane.
    for (const int c : {0, 2}) {
        std::copy_n(kv.begin() + static_cast<std::ptrdiff_t>(c) * 512, 512,
                    want.begin() + static_cast<std::ptrdiff_t>(lanes[c]) * 1024);
        std::copy_n(score.begin() + static_cast<std::ptrdiff_t>(c) * 512, 512,
                    want.begin() + static_cast<std::ptrdiff_t>(lanes[c]) * 1024 + 512);
    }
    const std::vector<float> got = from_device<float>(d_pending, want.size());
    return verify_exact("kv_compress_commit", got, want);
}

} // namespace

int main(int argc, char** argv) {
    if (const int status = require_cuda(); status != 0) { return status; }
    int failures = 0;
    try {
        const bool sanitizer = sanitizer_scope(argc, argv);
        failures += run_swa_append(true, 21U);
        failures += run_swa_append(true, 23U, AppendProfile::QueryCodesAndBf16);
        failures += run_swa_append(false, 24U, AppendProfile::QueryCodes);
        if (!sanitizer) { failures += run_swa_append(false, 22U); }
        failures += run_swa_stage_commit(31U);
        failures += run_compress(2, 41U);
        failures += run_compress(1, 42U);
        failures += run_compress_commit(51U);
    } catch (const std::exception& error) {
        std::cerr << "sparse_mqa_state: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " sparse_mqa_state\n";
    return failures == 0 ? 0 : 1;
}
