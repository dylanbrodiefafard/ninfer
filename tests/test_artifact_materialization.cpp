#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "artifact_fixture.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::array<std::byte, 3> kResource = {
    std::byte{1},
    std::byte{1},
    std::byte{1},
};
constexpr std::array<std::byte, 4> kTensor = {
    std::byte{2},
    std::byte{2},
    std::byte{2},
    std::byte{2},
};
constexpr std::array<std::byte, 8> kSecondTensor = {
    std::byte{3}, std::byte{3}, std::byte{3}, std::byte{3},
    std::byte{3}, std::byte{3}, std::byte{3}, std::byte{3},
};

ninfer::test::artifact_fixture::TemporaryArtifact write_fixture() {
    using Json = ninfer::test::artifact_fixture::Json;
    return ninfer::test::artifact_fixture::write_fixture(
        {
            {"identity", {{"model_id", "fixture-model"}, {"weights_id", "fixture-weights"}}},
            {"objects", Json::array({
                            {{"name", "frontend/test.json"},
                             {"kind", "resource"},
                             {"encoding", "raw-bytes-v1"},
                             {"offset", 0},
                             {"bytes", 3}},
                            {{"name", "weights/test"},
                             {"kind", "tensor"},
                             {"shape", {2}},
                             {"format", "BF16"},
                             {"layout", "contiguous-le-v1"},
                             {"offset", 256},
                             {"bytes", 4}},
                            {{"name", "weights/second"},
                             {"kind", "tensor"},
                             {"shape", {4}},
                             {"format", "BF16"},
                             {"layout", "contiguous-le-v1"},
                             {"offset", 8192},
                             {"bytes", 8}},
                        })},
        },
        "materialization");
}

ninfer::test::artifact_fixture::TemporaryArtifact write_parallel_fixture() {
    using Json   = ninfer::test::artifact_fixture::Json;
    Json objects = Json::array();
    for (std::uint64_t i = 0; i < 9; ++i) {
        objects.push_back({
            {"name", "weights/parallel-" + std::to_string(i)},
            {"kind", "tensor"},
            {"shape", {1}},
            {"format", "BF16"},
            {"layout", "contiguous-le-v1"},
            {"offset", i * 8192},
            {"bytes", 2},
        });
    }
    return ninfer::test::artifact_fixture::write_fixture(
        {
            {"identity", {{"model_id", "fixture-model"}, {"weights_id", "fixture-weights"}}},
            {"objects", std::move(objects)},
        },
        "parallel-materialization");
}

// Tensors larger than one read slot, at 256-aligned but not 4096-aligned offsets, packed with
// gaps below one block so they share streamed spans, plus one far tensor in its own span. Their
// bytes are position-dependent, so a chunk delivered to the wrong place cannot match.
constexpr std::array<std::uint64_t, 6> kLargeOffsets = {256,      11534592, 23069696,
                                                        34604800, 46139904, 80000000};
constexpr std::uint64_t kLargeElements               = 5767168; // 11 MiB of BF16

std::byte large_pattern(std::uint64_t payload_offset) {
    return static_cast<std::byte>((payload_offset * 2654435761U) >> 13);
}

ninfer::test::artifact_fixture::TemporaryArtifact write_large_fixture(std::string_view suffix) {
    using Json   = ninfer::test::artifact_fixture::Json;
    Json objects = Json::array();
    for (std::size_t i = 0; i < kLargeOffsets.size(); ++i) {
        objects.push_back({
            {"name", "weights/large-" + std::to_string(i)},
            {"kind", "tensor"},
            {"shape", {kLargeElements}},
            {"format", "BF16"},
            {"layout", "contiguous-le-v1"},
            {"offset", kLargeOffsets[i]},
            {"bytes", kLargeElements * 2},
        });
    }
    auto fixture = ninfer::test::artifact_fixture::write_fixture(
        {
            {"identity", {{"model_id", "fixture-model"}, {"weights_id", "fixture-weights"}}},
            {"objects", std::move(objects)},
        },
        suffix);
    const ninfer::artifact::Reader reader(fixture.path);
    const std::uint64_t base = reader.payload("weights/large-0").absolute_offset - kLargeOffsets[0];
    std::fstream file(fixture.path, std::ios::in | std::ios::out | std::ios::binary);
    std::vector<char> bytes(kLargeElements * 2);
    for (const std::uint64_t offset : kLargeOffsets) {
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<char>(large_pattern(offset + i));
        }
        file.seekp(static_cast<std::streamoff>(base + offset));
        file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
    if (!file) { throw std::runtime_error("failed to fill the large materialization fixture"); }
    return fixture;
}

struct LargePlan {
    std::vector<ninfer::artifact::ObjectHandle> handles;
    ninfer::artifact::MaterializationPlan plan;
};

// Binds the large fixture's tensors: device-resident except the third, which is mapped host
// memory.
LargePlan bind_large(const ninfer::artifact::Reader& reader) {
    ninfer::artifact::Binder binder(reader);
    LargePlan out;
    constexpr std::array<std::uint64_t, 1> shape = {kLargeElements};
    for (std::size_t i = 0; i < kLargeOffsets.size(); ++i) {
        const auto handle = binder.require_tensor(
            "weights/large-" + std::to_string(i), ninfer::artifact::NumericFormat::BF16,
            ninfer::artifact::StorageLayout::ContiguousLeV1, shape);
        if (i == 2) {
            binder.materialize_on_mapped_host(handle);
        } else {
            binder.materialize_on_device(handle);
        }
        out.handles.push_back(handle);
    }
    out.plan = binder.finish();
    return out;
}

bool cuda_unavailable(cudaError_t error) {
    return error == cudaErrorNoDevice || error == cudaErrorInsufficientDriver;
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

} // namespace

int main() {
    try {
        auto fixture = write_fixture();
        ninfer::artifact::Reader reader(fixture.path);
        ninfer::artifact::Binder validation_binder(reader);
        const auto validated_resource = validation_binder.require_resource(
            "frontend/test.json", ninfer::artifact::ResourceEncoding::RawBytesV1);
        validation_binder.retain_on_host(validated_resource);
        constexpr std::array<std::uint64_t, 1> validated_shape = {2};
        const auto validated_only                              = validation_binder.require_tensor(
            "weights/test", ninfer::artifact::NumericFormat::BF16,
            ninfer::artifact::StorageLayout::ContiguousLeV1, validated_shape);
        validation_binder.validate_only(validated_only);
        constexpr std::array<std::uint64_t, 1> retained_shape = {4};
        const auto retained_tensor                            = validation_binder.require_tensor(
            "weights/second", ninfer::artifact::NumericFormat::BF16,
            ninfer::artifact::StorageLayout::ContiguousLeV1, retained_shape);
        validation_binder.materialize_on_device(retained_tensor);
        const auto validation_plan = validation_binder.finish();
        require(validation_plan.object_count == 3 && validation_plan.host_objects.size() == 1 &&
                    validation_plan.device_objects.size() == 1 &&
                    validation_plan.device_capacity_bytes == kSecondTensor.size(),
                "validate-only tensor was included in the materialization plan");

        int device_count              = 0;
        const cudaError_t count_error = cudaGetDeviceCount(&device_count);
        if (cuda_unavailable(count_error)) {
            std::cerr << "FAIL: no usable CUDA device\n";
            return 1;
        }
        CUDA_CHECK(count_error);
        if (device_count == 0) {
            std::cerr << "FAIL: no usable CUDA device\n";
            return 1;
        }

        ninfer::artifact::Binder binder(reader);

        const auto resource = binder.require_resource(
            "frontend/test.json", ninfer::artifact::ResourceEncoding::RawBytesV1);
        binder.retain_on_host(resource);
        constexpr std::array<std::uint64_t, 1> second_shape = {4};
        const auto second =
            binder.require_tensor("weights/second", ninfer::artifact::NumericFormat::BF16,
                                  ninfer::artifact::StorageLayout::ContiguousLeV1, second_shape);
        binder.materialize_on_device(second);

        // Bind in the opposite order from the artifact. Device placement order and file read order
        // are intentionally independent, exercising the direct-I/O scatter path.
        constexpr std::array<std::uint64_t, 1> tensor_shape = {2};
        const auto tensor =
            binder.require_tensor("weights/test", ninfer::artifact::NumericFormat::BF16,
                                  ninfer::artifact::StorageLayout::ContiguousLeV1, tensor_shape);
        binder.materialize_on_device(tensor);

        const ninfer::artifact::MaterializationPlan plan = binder.finish();
        require(plan.object_count == 3 && plan.host_objects.size() == 1 &&
                    plan.device_objects.size() == 2 && plan.device_capacity_bytes == 260,
                "binder produced the wrong materialization plan");

        ninfer::DeviceContext device(0);
        auto materialized = ninfer::artifact::materialize(reader, plan, device);

        std::array<std::byte, kTensor.size()> copied{};
        CUDA_CHECK(cudaMemcpy(copied.data(), materialized.device_data(tensor), copied.size(),
                              cudaMemcpyDeviceToHost));
        require(copied == kTensor, "device tensor payload differs from the artifact");
        std::array<std::byte, kSecondTensor.size()> second_copied{};
        CUDA_CHECK(cudaMemcpy(second_copied.data(), materialized.device_data(second),
                              second_copied.size(), cudaMemcpyDeviceToHost));
        require(second_copied == kSecondTensor,
                "second device tensor payload differs from the artifact");

        const auto retained = materialized.resource_bytes(resource);
        require(std::equal(retained.begin(), retained.end(), kResource.begin(), kResource.end()),
                "retained resource payload differs from the artifact");

        // file_bytes counts physical O_DIRECT bytes. The payload starts on a 4096-byte boundary,
        // so the resource read and the span holding the tensor at payload offset 256 each cost one
        // aligned block; the two spans are further apart than one block and stay separate. The
        // second tensor starts on a block boundary at the end of the file, so its block read
        // returns only the tensor's own bytes.
        const auto& stats = materialized.stats();
        require(stats.tensor_count == 2 && stats.resource_count == 1 &&
                    stats.h2d_bytes == kTensor.size() + kSecondTensor.size() &&
                    stats.retained_resource_bytes == kResource.size() &&
                    stats.file_bytes ==
                        2 * ninfer::artifact::Reader::direct_io_alignment + kSecondTensor.size(),
                "materialization statistics are incomplete");
        require(materialized.device_arena().capacity() == plan.device_capacity_bytes &&
                    materialized.device_arena().used() == plan.device_capacity_bytes,
                "materialized tensor does not own the planned device backing");

        // Mapped host placement: excluded from the device backing, pinned, device-addressable.
        ninfer::artifact::Binder mapped_binder(reader);
        mapped_binder.retain_on_host(mapped_binder.require_resource(
            "frontend/test.json", ninfer::artifact::ResourceEncoding::RawBytesV1));
        const auto mapped = mapped_binder.require_tensor(
            "weights/test", ninfer::artifact::NumericFormat::BF16,
            ninfer::artifact::StorageLayout::ContiguousLeV1, tensor_shape);
        mapped_binder.materialize_on_mapped_host(mapped);
        const auto mapped_device = mapped_binder.require_tensor(
            "weights/second", ninfer::artifact::NumericFormat::BF16,
            ninfer::artifact::StorageLayout::ContiguousLeV1, second_shape);
        mapped_binder.materialize_on_device(mapped_device);
        const auto mapped_plan = mapped_binder.finish();
        require(mapped_plan.device_capacity_bytes == kSecondTensor.size() &&
                    mapped_plan.mapped_host_capacity_bytes == kTensor.size() &&
                    mapped_plan.mapped_host_objects.size() == 1,
                "mapped host tensor was charged to the device backing");
        auto mapped_materialized = ninfer::artifact::materialize(reader, mapped_plan, device);
        cudaPointerAttributes attributes{};
        CUDA_CHECK(cudaPointerGetAttributes(&attributes, mapped_materialized.device_data(mapped)));
        require(attributes.type == cudaMemoryTypeHost &&
                    attributes.devicePointer == mapped_materialized.device_data(mapped),
                "mapped host tensor is not pinned at its unified device address");
        std::array<std::byte, kTensor.size()> mapped_copied{};
        CUDA_CHECK(cudaMemcpy(mapped_copied.data(), mapped_materialized.device_data(mapped),
                              mapped_copied.size(), cudaMemcpyDefault));
        require(mapped_copied == kTensor, "mapped host tensor payload differs from the artifact");
        const auto& mapped_stats = mapped_materialized.stats();
        require(mapped_stats.tensor_count == 2 &&
                    mapped_stats.mapped_host_bytes == kTensor.size() &&
                    mapped_stats.h2d_bytes == kSecondTensor.size(),
                "mapped host materialization statistics are incomplete");

        auto parallel_fixture = write_parallel_fixture();
        ninfer::artifact::Reader parallel_reader(parallel_fixture.path);
        ninfer::artifact::Binder parallel_binder(parallel_reader);
        std::vector<ninfer::artifact::ObjectHandle> parallel_handles;
        constexpr std::array<std::uint64_t, 1> parallel_shape = {1};
        for (std::size_t i = 0; i < 9; ++i) {
            const auto handle = parallel_binder.require_tensor(
                "weights/parallel-" + std::to_string(i), ninfer::artifact::NumericFormat::BF16,
                ninfer::artifact::StorageLayout::ContiguousLeV1, parallel_shape);
            parallel_binder.materialize_on_device(handle);
            parallel_handles.push_back(handle);
        }
        const auto parallel_plan = parallel_binder.finish();
        auto parallel = ninfer::artifact::materialize(parallel_reader, parallel_plan, device);
        for (std::size_t i = 0; i < parallel_handles.size(); ++i) {
            std::array<std::byte, 2> value{};
            CUDA_CHECK(cudaMemcpy(value.data(), parallel.device_data(parallel_handles[i]),
                                  value.size(), cudaMemcpyDeviceToHost));
            const std::byte expected{static_cast<unsigned char>(i + 1)};
            require(value[0] == expected && value[1] == expected,
                    "parallel materialization tensor payload differs from the artifact");
        }
        require(parallel.stats().tensor_count == parallel_handles.size() &&
                    parallel.stats().h2d_bytes == parallel_handles.size() * 2 &&
                    parallel.stats().peak_staging_bytes ==
                        ninfer::artifact::Reader::stream_slot_count *
                            ninfer::artifact::Reader::stream_slot_bytes,
                "multi-span materialization did not stream through the production read slots");

        // Large tensors across many read slots and workers, one of them mapped host memory: every
        // byte lands at its tensor's own position.
        auto large_fixture = write_large_fixture("large-materialization");
        ninfer::artifact::Reader large_reader(large_fixture.path);
        auto [large_handles, large_plan] = bind_large(large_reader);
        auto large = ninfer::artifact::start_materialization(large_reader, large_plan, device);
        std::vector<const void*> addresses;
        addresses.reserve(large_handles.size());
        for (const auto handle : large_handles) { addresses.push_back(large.device_data(handle)); }
        large.finish_streaming();
        std::vector<std::byte> readback(kLargeElements * 2);
        for (std::size_t i = 0; i < large_handles.size(); ++i) {
            CUDA_CHECK(
                cudaMemcpy(readback.data(), addresses[i], readback.size(), cudaMemcpyDefault));
            for (std::size_t j = 0; j < readback.size(); ++j) {
                require(readback[j] == large_pattern(kLargeOffsets[i] + j),
                        "large materialized tensor differs from the artifact");
            }
        }
        require(large.stats().h2d_bytes == 5 * kLargeElements * 2 &&
                    large.stats().mapped_host_bytes == kLargeElements * 2,
                "large materialization statistics are incomplete");

        const ninfer::artifact::LoadProgress failure{
            .callback = [](std::string_view, std::uint64_t, std::uint64_t) {
                throw std::runtime_error("injected dense progress failure");
            }};
        auto failed     = ninfer::artifact::start_materialization(parallel_reader, parallel_plan,
                                                                  device, &failure);
        bool propagated = false;
        try {
            failed.finish_streaming();
        } catch (const std::runtime_error& error) {
            propagated = std::string_view(error.what()) == "injected dense progress failure";
        }
        require(propagated, "dense load did not propagate the worker's failure at join");
        bool sticky = false;
        try {
            failed.finish_streaming();
        } catch (const std::runtime_error&) { sticky = true; }
        require(sticky && failed.streaming_pending(),
                "a failed dense load reported success on a later join");

        // Bind before truncating so the short read happens in a streaming worker. Use a separate
        // artifact so the intact fixture can still exercise abandonment and reload.
        auto truncated_fixture = write_large_fixture("truncated-large-materialization");
        ninfer::artifact::Reader truncated_reader(truncated_fixture.path);
        const auto truncated_plan = bind_large(truncated_reader).plan;
        std::filesystem::resize_file(truncated_fixture.path,
                                     std::filesystem::file_size(truncated_fixture.path) / 2);
        auto truncated =
            ninfer::artifact::start_materialization(truncated_reader, truncated_plan, device);
        for (int attempt = 0; attempt < 2; ++attempt) {
            bool read_failed = false;
            try {
                truncated.finish_streaming();
            } catch (const ninfer::artifact::ArtifactError& error) {
                read_failed =
                    std::string_view(error.what()).starts_with("short direct stream read");
            }
            require(read_failed && truncated.streaming_pending(),
                    "a short artifact read did not fail the join every time");
        }

        // A started task that is never joined waits for its workers on destruction, leaving the
        // device usable for the next load.
        {
            auto abandoned =
                ninfer::artifact::start_materialization(large_reader, large_plan, device);
            require(abandoned.streaming_pending(), "a started materialization has no stream");
        }
        auto after = ninfer::artifact::start_materialization(large_reader, large_plan, device);
        after.finish_streaming();
        require(!after.streaming_pending(), "a successful join left streaming pending");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
