// Every record of an expert helper's bank computes what the artifact's record of that number does.
//
// The bank's checksums prove that a record arrived as it was read, not that it is the right one:
// the expected checksum and the bank address come from the same numbering. Here each bank record
// serves one column through the real mailbox and the helper's own kernels, and the same record,
// read from the artifact by its documented offset without ExpertHelper::load, serves the same
// column on the RTX 5090. Every column has its own random input and routes to one helper expert, at
// weight 1; its other nine routes go to experts the helper does not compute. A wrong file offset, a
// swapped address, layer or expert gives an unrelated output, about 1.4 times the size of the right
// one.
//
// Needs both cards and about 5 GiB on the RTX 5090. Exit 77 unless NINFER_MISTRAL5_NANO_WEIGHTS and
// NINFER_MISTRAL5_NANO_HELPER_PCI are set. HSA_USE_SVM=0 and HSA_USERPTR_FOR_PAGED_MEM=0 are
// required, as for every start of the helper.

#include "targets/mistral5/impl/runtime/expert_helper.h"

#include NINFER_MISTRAL5_LEAF_MODEL

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/cuda_handles.h"
#include "core/device.h"
#include "core/expert_helper_pci.h"
#include "ninfer/ops/moe_experts.h"
#include "targets/mistral5_nano/record_reader.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ops = ninfer::ops;
using namespace ninfer::targets::mistral5_nano;
using ninfer::DeviceBuffer;
using ninfer::DType;
using ninfer::Tensor;

constexpr std::size_t kExperts     = static_cast<std::size_t>(Geometry::moe.experts);
constexpr std::size_t kLayers      = static_cast<std::size_t>(Geometry::moe_blocks);
constexpr std::size_t kLatent      = static_cast<std::size_t>(Geometry::moe.hidden);
constexpr std::size_t kTopK        = static_cast<std::size_t>(Geometry::moe.top_k);
constexpr std::size_t kColumns     = kHelperRoundTokens;
constexpr std::size_t kRecordBytes = Geometry::moe.record_bytes(Geometry::moe.base_codec());
// A chosen bound on a column's relative error: far above two kernels' rounding of one expert and
// far below the 1.4 of an unrelated output.
constexpr double kBound = 0.02;

using ninfer::test::mistral5_nano::RecordReader;

// As many records as the bank holds, spread over all layers and leaving at least kTopK experts of
// every layer elsewhere, in no particular order within a layer.
ExpertPlacement spread_placement(std::int64_t bank_records) {
    ExpertPlacement placement;
    placement.home.assign(static_cast<std::size_t>(kRoutedRecords), ExpertHome::Host);
    placement.host_copy.assign(placement.home.size(), false);
    std::mt19937 rng(1);
    std::array<std::vector<std::size_t>, kLayers> order;
    for (auto& experts : order) {
        experts.resize(kExperts);
        for (std::size_t e = 0; e < kExperts; ++e) { experts[e] = e; }
        std::ranges::shuffle(experts, rng);
    }
    std::int64_t placed = 0;
    for (std::size_t rank = 0; rank + kTopK <= kExperts; ++rank) {
        for (std::size_t layer = 0; layer < kLayers && placed < bank_records; ++layer, ++placed) {
            placement.home[layer * kExperts + order.at(layer)[rank]] = ExpertHome::Helper0;
        }
    }
    return placement;
}

struct LayerInputs {
    std::vector<std::size_t> experts; // the helper expert of each column
    std::vector<std::uint16_t> x;
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
};

template <class T>
DeviceBuffer to_device(const std::vector<T>& values) {
    DeviceBuffer buffer(values.size() * sizeof(T));
    buffer.copy_from_host(values.data(), buffer.bytes);
    return buffer;
}

// Records spread over the bank, read back through every buffer at once, are the artifact's bytes.
int check_bank_reads(ExpertHelper& helper, const RecordReader& reader,
                     const ExpertPlacement& placement) {
    constexpr std::size_t kStride = 37;
    ExpertBankReader& bank        = *helper.bank_reader();
    std::vector<std::size_t> records;
    for (std::size_t r = 0; r < placement.home.size(); ++r) {
        if (placement.home[r] == ExpertHome::Helper0) { records.push_back(r); }
    }
    std::vector<std::byte> want(kRecordBytes);
    int failures        = 0;
    std::size_t checked = 0;
    double seconds      = 0.0;
    for (std::size_t first = 0; first + kExpertBankCopies * kStride <= records.size();
         first += kExpertBankCopies * kStride) {
        const auto started = std::chrono::steady_clock::now();
        for (std::size_t b = 0; b < kExpertBankCopies; ++b) {
            bank.read(b, static_cast<std::int32_t>(records[first + b * kStride]));
        }
        for (std::size_t b = 0; b < kExpertBankCopies; ++b) {
            while (!bank.arrived(b)) {}
        }
        seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        for (std::size_t b = 0; b < kExpertBankCopies; ++b, ++checked) {
            const std::size_t record = records[first + b * kStride];
            reader.read(record / kExperts, record % kExperts, want.data());
            if (!std::equal(want.begin(), want.end(), bank.buffer(b))) {
                ++failures;
                std::cerr << "FAIL: record " << record << " read back from the bank differs\n";
            }
        }
    }
    std::cout << checked << " records read back, "
              << static_cast<double>(checked * kRecordBytes) / seconds / 1e9 << " GB/s\n";
    return failures;
}

int run(const ExpertRecordFile& file, const std::vector<float>& scales, const std::string& pci,
        cudaStream_t stream) {
    ExpertHelper helper({.pci            = pci,
                         .round_tokens   = {static_cast<std::uint32_t>(kColumns)},
                         .prefill_tokens = kHelperPrefillMinTokens,
                         .matrix_scales  = scales,
                         .bank_reads     = true,
                         .round_waits    = true},
                        stream);
    const ExpertPlacement placement = spread_placement(helper.bank_records());
    helper.load(file, placement, ExpertHome::Helper0);
    const RecordReader reader(file);

    std::array<std::vector<std::size_t>, kLayers> banked;
    std::array<std::vector<std::int32_t>, kLayers> others;
    std::size_t rounds = 0;
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        for (std::size_t e = 0; e < kExperts; ++e) {
            if (placement.home[layer * kExperts + e] == ExpertHome::Helper0) {
                banked.at(layer).push_back(e);
            } else {
                others.at(layer).push_back(static_cast<std::int32_t>(e));
            }
        }
        rounds = std::max(rounds, (banked.at(layer).size() + kColumns - 1) / kColumns);
    }
    std::vector<std::uint32_t> elsewhere(kLayers * ops::kMoeExpertMaskWords, ~0U);
    std::vector<std::uint32_t> on_helper(elsewhere.size(), 0U);
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        for (const std::size_t e : banked.at(layer)) {
            const std::size_t word  = layer * ops::kMoeExpertMaskWords + e / 32;
            const std::uint32_t bit = 1U << (e % 32);
            elsewhere[word] &= ~bit;
            on_helper[word] |= bit;
        }
    }
    const DeviceBuffer elsewhere_device = to_device(elsewhere);
    const DeviceBuffer on_helper_device = to_device(on_helper);
    const auto mask_row                 = [](const DeviceBuffer& table, std::size_t layer) {
        return Tensor(static_cast<std::uint32_t*>(table.p) + layer * ops::kMoeExpertMaskWords,
                      DType::I32, {ops::kMoeExpertMaskWords});
    };

    const ninfer::CudaStream side;
    const ninfer::CudaEvent sent(cudaEventDisableTiming);
    ninfer::PinnedHostBuffer staging(kColumns * kRecordBytes);
    DeviceBuffer records(kColumns * kRecordBytes);
    ninfer::WorkspaceArena workspace(ops::moe_experts_workspace_capacity_bytes(
        Geometry::moe, static_cast<std::int32_t>(kColumns), ops::MoeActivationProfile::A16));
    const auto columns = static_cast<std::int32_t>(kColumns);
    const auto latent  = static_cast<std::int32_t>(kLatent);
    const auto top_k   = static_cast<std::int32_t>(kTopK);
    std::mt19937 rng(2);
    std::normal_distribution<float> normal(0.0F, 1.0F);

    std::vector<std::int32_t> in_bank;
    for (std::size_t r = 0; r < placement.home.size(); ++r) {
        if (placement.home[r] == ExpertHome::Helper0) {
            in_bank.push_back(static_cast<std::int32_t>(r));
        }
    }
    ExpertBankReader& bank_reader = *helper.bank_reader();
    std::vector<std::byte> want_record(kRecordBytes);

    std::size_t checked = 0;
    double worst        = 0.0;
    int failures        = 0;
    for (std::size_t round = 0; round < rounds; ++round) {
        std::vector<LayerInputs> inputs(kLayers);
        std::vector<DeviceBuffer> x, ids, weights, answers;
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            LayerInputs& in = inputs[layer];
            const auto& own = banked.at(layer);
            for (std::size_t c = 0; c < kColumns; ++c) {
                // The last round of a layer repeats records to fill its columns.
                in.experts.push_back(own.at((round * kColumns + c) % own.size()));
                // The helper expert takes another route slot in every column.
                for (std::size_t j = 0; j < kTopK; ++j) {
                    const bool here = j == c % kTopK;
                    in.ids.push_back(here ? static_cast<std::int32_t>(in.experts.back())
                                          : others.at(layer).at(j));
                    in.weights.push_back(here ? 1.0F : 0.5F);
                }
                for (std::size_t k = 0; k < kLatent; ++k) {
                    in.x.push_back(static_cast<std::uint16_t>(
                        std::bit_cast<std::uint32_t>(normal(rng)) >> 16));
                }
            }
            x.push_back(to_device(in.x));
            ids.push_back(to_device(in.ids));
            weights.push_back(to_device(in.weights));
            answers.emplace_back(kColumns * kLatent * sizeof(float));
        }
        const auto x_view = [&](std::size_t layer) {
            return Tensor(x[layer].p, DType::BF16, {latent, columns});
        };
        const auto ids_view = [&](std::size_t layer) {
            return Tensor(ids[layer].p, DType::I32, {top_k, columns});
        };
        const auto weights_view = [&](std::size_t layer) {
            return Tensor(weights[layer].p, DType::FP32, {top_k, columns});
        };

        // Bank reads run beside the round and disturb neither its results nor their own bytes.
        std::array<std::int32_t, kExpertBankCopies> beside{};
        for (std::size_t b = 0; b < beside.size(); ++b) {
            beside.at(b) = in_bank[(round * beside.size() + b) * 37 % in_bank.size()];
        }
        helper.begin_round(static_cast<std::uint32_t>(kColumns), stream, side.get());
        for (std::size_t b = 0; b < beside.size(); ++b) { bank_reader.read(b, beside.at(b)); }
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            const auto l = static_cast<std::uint32_t>(layer);
            // The send reuses the panels of the previous layer's answer.
            CUDA_CHECK(cudaEventRecord(sent.get(), stream));
            CUDA_CHECK(cudaStreamWaitEvent(side.get(), sent.get(), 0));
            helper.send(l, x_view(layer), ids_view(layer), weights_view(layer),
                        mask_row(elsewhere_device, layer), side.get());
            CUDA_CHECK(cudaEventRecord(sent.get(), side.get()));
            CUDA_CHECK(cudaStreamWaitEvent(stream, sent.get(), 0));
            // Every column has a helper route, so the compact columns are the columns.
            const ops::MoeHelperPartial partial =
                helper.receive(l, static_cast<std::uint32_t>(kColumns), stream);
            CUDA_CHECK(cudaMemcpyAsync(answers[layer].p, partial.sums.data, answers[layer].bytes,
                                       cudaMemcpyDeviceToDevice, stream));
        }
        helper.fetch_round_waits(stream);
        helper.finish(ExpertTraffic::Decode);
        // Every layer sends its request right before it waits for the answer.
        const std::span<const float> waits = helper.round_waits_us();
        if (waits.size() != kLayers ||
            !std::ranges::all_of(waits, [](float us) { return us > 0.0F && us < 1e6F; })) {
            ++failures;
            std::cerr << "FAIL: the waits of round " << round << '\n';
        }
        for (std::size_t b = 0; b < beside.size(); ++b) {
            while (!bank_reader.arrived(b)) {}
            const auto record = static_cast<std::size_t>(beside.at(b));
            reader.read(record / kExperts, record % kExperts, want_record.data());
            if (!std::equal(want_record.begin(), want_record.end(), bank_reader.buffer(b))) {
                ++failures;
                std::cerr << "FAIL: record " << record << " read beside a round differs\n";
            }
        }

        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            const LayerInputs& in = inputs[layer];
            std::vector<std::uint64_t> table(kExperts, 0);
            for (std::size_t c = 0; c < kColumns; ++c) {
                reader.read(layer, in.experts[c],
                            static_cast<std::byte*>(staging.data()) + c * kRecordBytes);
                table[in.experts[c]] = reinterpret_cast<std::uintptr_t>(
                    static_cast<std::byte*>(records.p) + c * kRecordBytes);
            }
            records.copy_from_host(staging.data(), records.bytes);
            const DeviceBuffer table_device = to_device(table);
            const DeviceBuffer scale_device(kExperts * 3 * sizeof(float));
            CUDA_CHECK(cudaMemcpy(scale_device.p, scales.data() + layer * kExperts * 3,
                                  scale_device.bytes, cudaMemcpyHostToDevice));
            const DeviceBuffer expected(kColumns * kLatent * sizeof(float));
            Tensor expected_view(expected.p, DType::FP32, {latent, columns});
            const ops::MoeExpertBank bank{
                .expert_table  = Tensor(table_device.p, DType::I64, {Geometry::moe.experts}),
                .matrix_scales = Tensor(scale_device.p, DType::FP32, {3, Geometry::moe.experts}),
                .f3_books      = {},
                .shared_record = Tensor(),
                .shared_gate   = {},
                .shared_up     = {},
                .shared_down   = {},
                .shared_matrix_scales = Tensor()};
            {
                const ninfer::WorkspaceArena::Scope scope = workspace.scope();
                ops::moe_experts_local_partial(x_view(layer), ids_view(layer), weights_view(layer),
                                               Tensor(), bank, ops::MoeActivationProfile::A16,
                                               mask_row(on_helper_device, layer), expected_view,
                                               workspace, stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> want(kColumns * kLatent);
            std::vector<float> got(want.size());
            CUDA_CHECK(cudaMemcpy(want.data(), expected.p, expected.bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got.data(), answers[layer].p, answers[layer].bytes,
                                  cudaMemcpyDeviceToHost));
            for (std::size_t c = 0; c < kColumns; ++c) {
                double error = 0.0;
                double norm  = 0.0;
                for (std::size_t k = 0; k < kLatent; ++k) {
                    const double w = want[c * kLatent + k];
                    const double d = got[c * kLatent + k] - w;
                    error += d * d;
                    norm += w * w;
                }
                const double relative = std::sqrt(error / norm);
                // A NaN, or a zero output on both cards, is a failure too.
                if (!(relative <= kBound)) {
                    ++failures;
                    std::cerr << "FAIL: expert " << in.experts[c] << " of MoE layer " << layer
                              << " differs from the artifact's record by " << relative
                              << " of its size\n";
                } else {
                    worst = std::max(worst, relative);
                }
            }
            if (round * kColumns < banked.at(layer).size()) {
                checked += std::min(kColumns, banked.at(layer).size() - round * kColumns);
            }
        }
    }
    const auto homes =
        static_cast<std::size_t>(std::ranges::count(placement.home, ExpertHome::Helper0));
    if (checked != homes) {
        ++failures;
        std::cerr << "FAIL: " << checked << " of " << homes << " bank records were checked\n";
    }
    failures += check_bank_reads(helper, reader, placement);
    // The idle bank check over the whole bank. A round that begins meanwhile waits for one step.
    const auto started = std::chrono::steady_clock::now();
    while (helper.check_bank()) {}
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    const std::size_t steps =
        (homes + ExpertHelper::kCheckRecords - 1) / ExpertHelper::kCheckRecords;
    std::cout << "idle bank check: " << seconds * 1e3 / static_cast<double>(steps)
              << " ms per step of " << ExpertHelper::kCheckRecords << " records, " << seconds
              << " s for the bank\n";
    std::cout << checked << " bank records, largest relative difference " << worst << " (bound "
              << kBound << ")\n";
    return failures;
}

} // namespace

int main() {
    const char* weights = std::getenv("NINFER_MISTRAL5_NANO_WEIGHTS");
    const char* pci     = std::getenv("NINFER_MISTRAL5_NANO_HELPER_PCI");
    if (weights == nullptr || *weights == '\0' || pci == nullptr || *pci == '\0') {
        std::cout << "skip: set NINFER_MISTRAL5_NANO_WEIGHTS and NINFER_MISTRAL5_NANO_HELPER_PCI\n";
        return 77;
    }
    try {
        const std::string helper = ninfer::normalize_helper_pci(pci);
        std::cout << "expert helper " << helper << '\n';
        ninfer::DeviceContext device(0);
        const ninfer::artifact::Reader reader(weights);
        const LoadedModel model(reader, device);
        std::vector<float> scales;
        for (std::int32_t block = 0; block < Geometry::blocks; ++block) {
            if (Geometry::ffn(block) != FfnKind::Moe) { continue; }
            const Tensor& layer =
                model.view().blocks.at(static_cast<std::size_t>(block)).moe.matrix_scales;
            const std::size_t first = scales.size();
            scales.resize(first + kExperts * 3);
            CUDA_CHECK(cudaMemcpy(scales.data() + first, layer.data, layer.bytes(),
                                  cudaMemcpyDeviceToHost));
        }
        const int failures = run(model.expert_records(), scales, helper, device.stream);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " mistral5_nano expert bank\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
