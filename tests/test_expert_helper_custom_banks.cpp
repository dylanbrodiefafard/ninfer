// Exercise the actual custom ExpertHelperSet::place. Substitute only the device-owning
// constructor, destructor and allocation sink; no HIP device is required to reach the sink.
#include "runtime/expert_offload/expert_helper_set.h"

#include "core/hip_device.h"
#include "runtime/expert_offload/expert_model.h"

#include <array>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace eo = ninfer::runtime::expert_offload;

namespace {
using Banks    = std::array<std::vector<bool>, ninfer::kMaxExpertHelpers>;
using Reserves = std::array<std::size_t, ninfer::kMaxExpertHelpers>;

struct Allocation {
    Banks banks, durable;
    Reserves reserves{};
    std::span<std::byte> source;
    std::size_t fences      = 0;
    std::size_t spare_bytes = 0;
};

Allocation allocation;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}
} // namespace

namespace ninfer::runtime::expert_offload {
ExpertHelperSet::ExpertHelperSet(const ExpertOffloadModel& model,
                                 const ExpertHelperSetOptions& options, void* cuda_stream)
    : instances_(options.instances), residency_(options.residency), count_(options.pcis.size()) {
    static_cast<void>(model);
    static_cast<void>(cuda_stream);
}

ExpertHelperSet::~ExpertHelperSet() = default;

void ExpertHelperSet::place_banks(const ExpertOffloadModel& model, const Banks& banks,
                                  std::size_t primary_flex_slots,
                                  const Reserves& registration_bytes,
                                  std::span<std::byte> upload_source, std::size_t upload_fences,
                                  std::size_t iq_spare_bytes,
                                  std::span<const std::vector<bool>> iq_durable) {
    require(!placed_ && primary_flex_slots == 0 && banks[0].size() == expert_record_count(model),
            "wrong IQ allocation request");
    allocation = {.banks       = banks,
                  .reserves    = registration_bytes,
                  .source      = upload_source,
                  .fences      = upload_fences,
                  .spare_bytes = iq_spare_bytes};
    std::ranges::copy(iq_durable, allocation.durable.begin());
    placed_ = true;
}
} // namespace ninfer::runtime::expert_offload

int main() {
    try {
        using Codec = ninfer::ops::IqExpertCodec;
        const eo::ExpertOffloadModel model{
            .records = eo::IqExpertRecords{.layers = {{Codec::Iq1M, Codec::Iq2Xxs}}}};
        const auto records = eo::expert_record_count(model);
        const std::array pcis{std::string("0000:13:00.0"), std::string("0000:14:00.0")};
        const std::optional<ninfer::targets::ExpertHelperRoleAssignment> roles;
        const eo::ExpertSideTable sides;
        const eo::ExpertHelperSetOptions options{.pcis = pcis, .roles = roles, .sides = sides};
        const Reserves reserves{};
        std::array<std::byte, 32> source{};
        constexpr std::size_t fences = 2;
        Banks durable{std::vector<bool>(records), std::vector<bool>(records)};
        durable[0][1] = true;
        durable[1][5] = true;
        Banks mirrors{std::vector<bool>(records), std::vector<bool>(records)};
        mirrors[0][5]      = true;
        mirrors[1][1]      = true;
        auto adaptive      = options;
        adaptive.residency = eo::ExpertResidencyMode::Adaptive;
        const auto reject  = [&](const eo::ExpertHelperSetOptions& setup, const Banks& owners,
                                 const Banks& copies) {
            eo::ExpertHelperSet set(model, setup, nullptr);
            bool threw = false;
            try {
                set.place(model, owners, copies, reserves, source, fences);
            } catch (const std::invalid_argument&) { threw = true; }
            require(threw && allocation.fences == 0,
                    "invalid ownership or mirror reached the bank allocator");
        };
        auto overlap  = durable;
        overlap[1][1] = true;
        reject(options, overlap, mirrors);
        auto local_copy  = mirrors;
        local_copy[0][1] = true;
        reject(options, durable, local_copy);
        auto primary_copy  = mirrors;
        primary_copy[0][7] = true;
        reject(adaptive, durable, primary_copy);

        // Static banks can stock a primary record as well as the peer's.
        eo::ExpertHelperSet set(model, options, nullptr);
        set.place(model, durable, primary_copy, reserves, source, fences);
        auto both = durable[0];
        both[5]   = true;
        auto hot  = both;
        hot[7]    = true;
        require(allocation.banks == Banks{hot, both} && allocation.reserves == reserves &&
                    allocation.source.data() == source.data() &&
                    allocation.source.size() == source.size() && allocation.fences == fences,
                "symmetric mirrors did not yield both physical banks and shared upload fences");
        const Banks no_mirrors;
        eo::ExpertHelperSet control(model, options, nullptr);
        control.place(model, durable, no_mirrors, reserves, source, fences);
        require(allocation.banks == durable && allocation.spare_bytes == 0,
                "the static control acquired extra records or movement spares");
        const auto spare = eo::expert_record_bytes(model, 1);
        eo::ExpertHelperSet pair(model, adaptive, nullptr);
        pair.place(model, durable, mirrors, reserves, source, fences, spare);
        require(allocation.banks == Banks{both, both} && allocation.spare_bytes == spare,
                "adaptive startup lost a mirror or the reserved bank tail");
        auto mixed = model;
        auto& rows = std::get<eo::IqExpertRecords>(mixed.records).row_pairs;
        rows.resize(records, {Codec::Iq1M, Codec::Iq2Xxs});
        rows[1]               = {Codec::Iq2Xs, Codec::Iq1M};
        rows[5]               = {Codec::Iq1M, Codec::Iq1M};
        const auto hot_parts  = eo::expert_record_parts(mixed, 1);
        const auto cold_parts = eo::expert_record_parts(mixed, 5);
        require(hot_parts.offsets == std::array<std::size_t, 3>{0, 6'819'840, 9'400'320} &&
                    cold_parts.offsets == std::array<std::size_t, 3>{0, 5'160'960, 7'741'440},
                "different gate sizes must select the correct down byte offsets");
        eo::ExpertHelperSet mixed_pair(mixed, options, nullptr);
        mixed_pair.place(mixed, durable, mirrors, reserves, source, fences);
        require(allocation.banks == Banks{both, both} && allocation.durable == durable,
                "mixed helper capture lost the phase-specific eligibility masks");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "expert helper custom banks: %s\n", error.what());
        return 1;
    }
}
