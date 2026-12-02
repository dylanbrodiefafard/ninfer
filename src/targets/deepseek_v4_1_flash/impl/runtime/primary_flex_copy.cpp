#include "targets/deepseek_v4_1_flash/impl/runtime/primary_flex_copy.h"

#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"

#include "runtime/expert_offload/expert_helper_placement.h"
#include "runtime/expert_offload/expert_helper_set.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

namespace eo            = runtime::expert_offload;
constexpr auto kRecords = static_cast<std::size_t>(kLayers) * kExperts;

std::optional<eo::ExpertHelperRole> durable_bank(ExpertTier tier) {
    if (tier == ExpertTier::Helper) { return eo::ExpertHelperRole::Hot; }
    if (tier == ExpertTier::ColdHelper) { return eo::ExpertHelperRole::Cold; }
    return std::nullopt;
}

std::array<std::size_t, 3> parts(std::size_t record) {
    const auto codecs = expert_codecs(static_cast<std::int32_t>(record / kExperts));
    return {0, static_cast<std::size_t>(ops::iq_gate_up_plane_bytes(codecs.gate_up)),
            static_cast<std::size_t>(ops::iq_expert_record_bytes(codecs))};
}

} // namespace

PrimaryFlexCopy::PrimaryFlexCopy(ExpertPlacement& placement, eo::ExpertHelperSet& helpers,
                                 const DeviceContext& device)
    : placement_(placement), helpers_(helpers), device_(device),
      staging_(helpers.iq_readback_staging()), counts_(kRecords * sizeof(std::int64_t)) {
    if (staging_.empty() || placement_.primary_mirrors() == nullptr ||
        placement_.part_checksums().size() != 2 * kRecords) {
        throw std::logic_error("IQ flex: missing startup staging or directory");
    }
    const auto& plan = placement_.plan();
    for (std::size_t i = 0; i < helpers_.size(); ++i) {
        const auto role = static_cast<eo::ExpertHelperRole>(i);
        bank_shadow_[i] = helpers_.helper(role).bank_addresses();
        for (std::size_t r = 0; r < kRecords; ++r) {
            const bool physical = durable_bank(plan.tiers[r]) == role ||
                                  (!plan.mirrors[i].empty() && plan.mirrors[i][r]);
            if ((bank_shadow_[i].at(r) != 0) != physical ||
                (physical && parts(r).back() > staging_.size())) {
                throw eo::ExpertMoveError("IQ flex: immutable bank address mismatch at record " +
                                          std::to_string(r));
            }
        }
    }
}

bool PrimaryFlexCopy::settle_for_teardown() noexcept {
    if (!std::holds_alternative<PrimaryWrite>(ticket_)) { return true; }
    const auto status = cudaStreamSynchronize(device_.copy_stream);
    if (status == cudaSuccess) { return true; }
    helpers_.retain_on_teardown();
    std::fprintf(stderr, "IQ flex: CUDA copy drain failed (%s); retaining staging and KV pool\n",
                 cudaGetErrorString(status));
    return false;
}

void PrimaryFlexCopy::require_idle() const {
    if (!std::holds_alternative<std::monostate>(ticket_)) {
        throw std::logic_error("IQ flex: copy ticket is still outstanding");
    }
}

void PrimaryFlexCopy::read(std::size_t record, std::size_t offset, std::size_t bytes) {
    require_idle();
    const auto bank = durable_bank(placement_.plan().tiers.at(record));
    if (!bank || offset + bytes > parts(record).back()) {
        throw std::logic_error("IQ flex: invalid helper read slice");
    }
    const auto index = static_cast<std::size_t>(*bank);
    const auto pair  = placement_.pair_records();
    const auto address =
        pair.empty() ? bank_shadow_.at(index).at(record) : pair[record].addresses[index + 1];
    if (offset == 0) { staged_sums_ = {}; }
    const auto ticket = helpers_.helper(*bank).begin_bank_copy(
        eo::ExpertHelper::BankCopy::ToHost, address + offset, staging_.data() + offset, bytes);
    ticket_ = HelperRead{*bank, ticket, record, offset, bytes};
    ++submitted_slices_;
}

void PrimaryFlexCopy::write(std::byte* address, std::size_t offset, std::size_t bytes) {
    require_idle();
    ticket_ = PrimaryWrite{};
    CUDA_CHECK(cudaMemcpyAsync(address + offset, staging_.data() + offset, bytes,
                               cudaMemcpyHostToDevice, device_.copy_stream));
    CUDA_CHECK(cudaEventRecord(written_.get(), device_.copy_stream));
    ++submitted_slices_;
}

bool PrimaryFlexCopy::poll() {
    if (const auto* read = std::get_if<HelperRead>(&ticket_)) {
        if (!helpers_.helper(read->bank).bank_copy_done(read->ticket)) { return false; }
        // The uploader hashes the two encoded parts independently. Preserve each part's word
        // origin when a bounded DMA slice lands on either side of that boundary.
        const auto limits = parts(read->record);
        for (std::size_t p = 0; p < staged_sums_.size(); ++p) {
            const auto begin = std::max(limits[p], read->offset);
            const auto end   = std::min(limits[p + 1], read->offset + read->bytes);
            if (begin < end) {
                staged_sums_[p] += eo::expert_record_checksum(staging_.subspan(begin, end - begin),
                                                              (begin - limits[p]) / 8);
            }
        }
    } else if (std::holds_alternative<PrimaryWrite>(ticket_)) {
        const auto status = cudaEventQuery(written_.get());
        if (status == cudaErrorNotReady) { return false; }
        CUDA_CHECK(status);
    } else {
        throw std::logic_error("IQ flex: no slice to settle");
    }
    ticket_ = std::monostate{};
    return true;
}

void PrimaryFlexCopy::wait() {
    if (std::holds_alternative<PrimaryWrite>(ticket_)) {
        CUDA_CHECK(cudaEventSynchronize(written_.get()));
    }
    while (!poll()) { std::this_thread::sleep_for(std::chrono::microseconds{25}); }
}

void PrimaryFlexCopy::verify_staging(std::size_t record) {
    require_idle();
    if (!std::ranges::equal(staged_sums_, placement_.part_checksums().subspan(2 * record, 2))) {
        throw eo::ExpertMoveError("IQ flex: helper copy checksum at record " +
                                  std::to_string(record));
    }
}

void PrimaryFlexCopy::publish(std::span<const PrimaryMirrorEdit> edits) {
    // Reclaim can retire unrelated extents while one unpublished slice is in flight. The
    // directory has already joined it if its destination is in the retiring set.
    placement_.set_primary_mirrors(edits, device_.stream);
}

void PrimaryFlexCopy::observe(const DeviceBuffer& route_counts) {
    CUDA_CHECK(cudaMemcpyAsync(counts_.data(), route_counts.p, counts_.size(),
                               cudaMemcpyDeviceToHost, device_.stream));
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    placement_.primary_mirrors()->observe(
        std::span(static_cast<const std::int64_t*>(counts_.data()), kRecords));
}

std::size_t PrimaryFlexCopy::verify() const {
    placement_.verify_tables(device_.stream);
    const auto pair = placement_.pair_records();
    for (std::size_t bank = 0; bank < helpers_.size(); ++bank) {
        const auto actual = helpers_.helper(static_cast<eo::ExpertHelperRole>(bank)).bank_table();
        bool equal        = actual == bank_shadow_[bank];
        if (!pair.empty()) {
            equal = std::ranges::equal(
                actual, pair, {}, std::identity{},
                [bank](const PairRecord& record) { return record.addresses[bank + 1]; });
        }
        if (!equal) {
            throw eo::ExpertMoveError(
                "IQ flex: helper address table differs from its published shadow");
        }
    }
    std::vector<std::byte> bytes(staging_.size());
    std::size_t checked = 0;
    for (std::size_t r = 0; r < kRecords; ++r) {
        const auto address = placement_.primary_mirrors()->address(r);
        if (address == nullptr) { continue; }
        const auto limits = parts(r);
        CUDA_CHECK(cudaMemcpyAsync(bytes.data(), address, limits.back(), cudaMemcpyDeviceToHost,
                                   device_.stream));
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        for (std::size_t p = 0; p < 2; ++p) {
            const auto data = std::span(bytes).subspan(limits[p], limits[p + 1] - limits[p]);
            if (eo::expert_record_checksum(data) != placement_.part_checksums()[2 * r + p]) {
                throw eo::ExpertMoveError("IQ flex: primary copy checksum at record " +
                                          std::to_string(r));
            }
        }
        ++checked;
    }
    return checked;
}

} // namespace ninfer::targets::deepseek_v4_1_flash
