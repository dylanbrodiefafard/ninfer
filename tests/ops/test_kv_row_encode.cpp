// kv_row_encode: exact codec oracle (tests/ops/sparse_mqa_reference.h, written from
// tools/reference/deepseek_v4_1_flash/state_codecs.py). Every output byte compares exactly.

#include "ninfer/ops/kv_state_codec.h"

#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"
#include "ops/sparse_mqa_reference.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
namespace ref = ninfer::test::sparse_mqa;

struct CodecCase {
    ops::KvRowCodec codec;
    int dim;
    int code_bytes;
    int block;
    float tie_max; // block maximum whose scale is exactly 1
    const char* name;
};

constexpr CodecCase kCases[] = {
    {ops::KvRowCodec::E4M3_UE8M0_G32, 512, 528, 32, 448.0F, "E4M3_UE8M0_G32"},
    {ops::KvRowCodec::E2M1_E4M3_G16, 512, 288, 16, 6.0F, "E2M1_E4M3_G16"},
    {ops::KvRowCodec::E2M1_UE8M0_G32, 128, 64, 32, 6.0F, "E2M1_UE8M0_G32"},
};

// Rows 0..5 of the input exercise the codec boundaries: zeros (the amax floor), values far below
// the floor, rounding ties at scale 1, a single outlier per block, the largest finite FP32
// magnitudes, and negative values that round to zero.
void plant_edges(std::vector<float>& x, const CodecCase& c, int rows) {
    if (rows < 6) { return; }
    const auto row = [&](int r) { return x.data() + static_cast<std::ptrdiff_t>(r) * c.dim; };
    std::fill(row(0), row(1), 0.0F);
    for (int i = 0; i < c.dim; ++i) { row(1)[i] = (i % 2 == 0 ? 1.0F : -1.0F) * 1e-30F * (i + 1); }
    const std::vector<float> ties =
        c.codec == ops::KvRowCodec::E4M3_UE8M0_G32
            ? std::vector<float>{1.0625F, -1.1875F, 0.0048828125F, 2.25F, 17.0F, -255.0F, 0.5F}
            : std::vector<float>{0.25F, 0.75F, -1.25F, 1.75F, 2.5F, -3.5F, 5.0F};
    for (int i = 0; i < c.dim; ++i) {
        row(2)[i] = i % c.block == 0 ? c.tie_max : ties[static_cast<std::size_t>(i) % ties.size()];
    }
    for (int i = 0; i < c.dim; ++i) { row(3)[i] = i % c.block == 3 ? -7.5e3F : 0.01F * (i % 7); }
    for (int i = 0; i < c.dim; ++i) { row(4)[i] = (i % 3 == 0 ? -1.0F : 1.0F) * 3.0e38F; }
    for (int i = 0; i < c.dim; ++i) { row(5)[i] = i % c.block == 0 ? 100.0F : -1e-6F; }
}

int run_case(const CodecCase& c, int rows, std::uint32_t seed) {
    std::vector<float> x(static_cast<std::size_t>(rows) * c.dim);
    fill_uniform(x, seed, -9.0F, 9.0F);
    // Spread the block magnitudes over many binades so every scale exponent path is exercised.
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] *= std::exp2(static_cast<float>(
            static_cast<int>((i / static_cast<std::size_t>(c.block)) % 41) - 20));
    }
    plant_edges(x, c, rows);

    const bool mxfp4 = c.codec == ops::KvRowCodec::E2M1_UE8M0_G32;
    std::vector<std::uint8_t> want_codes(static_cast<std::size_t>(rows) * c.code_bytes);
    std::vector<std::uint8_t> want_scales(mxfp4 ? static_cast<std::size_t>(rows) * 4 : 0);
    for (int r = 0; r < rows; ++r) {
        const float* in    = x.data() + static_cast<std::ptrdiff_t>(r) * c.dim;
        std::uint8_t* code = want_codes.data() + static_cast<std::ptrdiff_t>(r) * c.code_bytes;
        if (c.codec == ops::KvRowCodec::E4M3_UE8M0_G32) {
            ref::encode_swa_row(in, code);
        } else if (c.codec == ops::KvRowCodec::E2M1_E4M3_G16) {
            ref::encode_main_row(in, code);
        } else {
            ref::encode_mxfp4_row(in, code,
                                  want_scales.data() + static_cast<std::ptrdiff_t>(4) * r);
        }
    }

    DeviceBuffer dx = to_device(x);
    GuardedDeviceBuffer codes(want_codes.size());
    GuardedDeviceBuffer scales(mxfp4 ? want_scales.size() : 16);
    codes.fill(0x5a);
    scales.fill(0x5a);
    Tensor input(dx.p, DType::FP32, {c.dim, rows});
    Tensor out_codes(codes.data(), DType::U8, {c.code_bytes, rows});
    Tensor out_scales = mxfp4 ? Tensor(scales.data(), DType::U8, {4, rows}) : Tensor();
    ops::kv_row_encode(input, c.codec, out_codes, out_scales, nullptr);
    cuda_synchronize();

    const std::string label = std::string("kv_row_encode ") + c.name + " N=" + std::to_string(rows);
    std::vector<std::uint8_t> got_codes(want_codes.size());
    codes.copy_to_host(got_codes.data(), got_codes.size());
    int failures = verify_exact((label + " codes").c_str(), got_codes, want_codes);
    if (mxfp4) {
        std::vector<std::uint8_t> got_scales(want_scales.size());
        scales.copy_to_host(got_scales.data(), got_scales.size());
        failures += verify_exact((label + " scales").c_str(), got_scales, want_scales);
    }
    failures += codes.verify_guards(label + " codes");
    failures += scales.verify_guards(label + " scales");
    return failures;
}

int run_rejections() {
    int failures = 0;
    DeviceBuffer buffer(1 << 16);
    Tensor x(buffer.p, DType::FP32, {512, 4});
    Tensor codes(buffer.p, DType::U8, {528, 4});
    Tensor none;
    failures += expect_invalid_argument(
        [&] { ops::kv_row_encode(x, ops::KvRowCodec::E2M1_UE8M0_G32, codes, none, nullptr); },
        "kv_row_encode accepted a 512-wide MXFP4 row");
    Tensor short_codes(buffer.p, DType::U8, {288, 4});
    failures += expect_invalid_argument(
        [&] { ops::kv_row_encode(x, ops::KvRowCodec::E4M3_UE8M0_G32, short_codes, none, nullptr); },
        "kv_row_encode accepted a 288-byte E4M3 row");
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (const int status = require_cuda(); status != 0) { return status; }
    int failures = 0;
    try {
        if (sanitizer_scope(argc, argv)) {
            for (const CodecCase& c : kCases) { failures += run_case(c, 37, 7U); }
        } else {
            for (const CodecCase& c : kCases) {
                for (const int rows : {6, 1, 257, 40000}) {
                    failures += run_case(c, rows, static_cast<std::uint32_t>(rows + c.dim));
                }
            }
            failures += run_rejections();
        }
    } catch (const std::exception& error) {
        std::cerr << "kv_row_encode: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " kv_row_encode\n";
    return failures == 0 ? 0 : 1;
}
