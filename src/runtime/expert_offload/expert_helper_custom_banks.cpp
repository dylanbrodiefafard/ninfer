#include "runtime/expert_offload/expert_helper_set.h"

#include "runtime/expert_offload/expert_model.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace ninfer::runtime::expert_offload {

void ExpertHelperSet::place(const ExpertOffloadModel& model,
                            std::span<const std::vector<bool>> durable,
                            std::span<const std::vector<bool>> mirrors,
                            std::span<const std::size_t> registration_bytes,
                            std::span<std::byte> upload_source, std::size_t upload_fences,
                            std::size_t iq_spare_bytes) {
    if (moe_family(model)) {
        throw std::logic_error("the MoE family's banks are planned by the set (place with a "
                               "fixed primary plan)");
    }
    if (placed_ || durable.size() != count_ || mirrors.size() != count_ ||
        registration_bytes.size() != count_) {
        throw std::logic_error("expert helper banks are placed once, with one bank and one "
                               "registration reserve per helper");
    }
    if (residency_ != ExpertResidencyMode::Adaptive &&
        std::ranges::any_of(registration_bytes, [](std::size_t bytes) { return bytes != 0; })) {
        throw std::logic_error("only adaptive residency registers a RAM pool");
    }
    const auto records = expert_record_count(model);
    const auto& iq     = std::get<IqExpertRecords>(model.records);
    for (std::size_t layer = 0; layer < iq.layers.size(); ++layer) {
        layer_begins_.push_back(iq.begin(layer));
    }
    const bool pair  = count_ == kMaxExpertHelpers;
    const bool mixed = !iq.row_pairs.empty();
    if (mixed && (!pair || instances_ != ExpertHelperInstances::PerDevice ||
                  residency_ != ExpertResidencyMode::Static)) {
        throw std::invalid_argument("mixed IQ banks require two physical static helpers");
    }
    if (iq_spare_bytes != 0 && (!pair || residency_ != ExpertResidencyMode::Adaptive)) {
        throw std::invalid_argument("IQ bank spares require adaptive pair placement");
    }
    for (std::size_t bank = 0; bank < count_; ++bank) {
        if (durable[bank].size() != records ||
            (!mirrors[bank].empty() && mirrors[bank].size() != records)) {
            throw std::invalid_argument("expert helper bank mask must name every record");
        }
    }

    std::array<std::vector<bool>, kMaxExpertHelpers> stocked;
    std::size_t durable_count = 0, mirror_count = 0;
    for (std::size_t bank = 0; bank < count_; ++bank) { stocked[bank] = durable[bank]; }
    for (std::size_t record = 0; record < records; ++record) {
        if (pair && durable[0][record] && durable[1][record]) {
            throw std::invalid_argument("expert helper durable banks overlap at record " +
                                        std::to_string(record));
        }
        for (std::size_t bank = 0; bank < count_; ++bank) {
            if (durable[bank][record]) { ++durable_count; }
            if (mirrors[bank].empty() || !mirrors[bank][record]) { continue; }
            if (!pair || instances_ != ExpertHelperInstances::PerDevice || durable[bank][record] ||
                (residency_ == ExpertResidencyMode::Adaptive && !durable[1 - bank][record])) {
                throw std::invalid_argument(
                    "expert helper mirror has no supported remote owner at record " +
                    std::to_string(record));
            }
            stocked[bank][record] = true;
            ++mirror_count;
        }
    }

    // From here, both roles' copies are ordinary bank slots. The allocator verifies the entire
    // address table, and the uploader requires and checksums every encoded part of every slot.
    std::array<std::size_t, kMaxExpertHelpers> reserves{};
    std::ranges::copy(registration_bytes, reserves.begin());
    place_banks(model, stocked, 0, reserves, upload_source, upload_fences, iq_spare_bytes,
                mixed ? durable : std::span<const std::vector<bool>>{});
    std::fprintf(stderr, "expert-helper banks records=%zu of %zu mirrors=%zu\n", durable_count,
                 records, mirror_count);
}

} // namespace ninfer::runtime::expert_offload
