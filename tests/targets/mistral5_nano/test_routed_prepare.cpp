#include "targets/mistral5/impl/runtime/routed_prepare.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using ninfer::RoutedPrepare;
using namespace ninfer::targets::mistral5_nano;

constexpr auto kLayers  = static_cast<std::size_t>(Geometry::moe_blocks);
constexpr auto kTrunk   = static_cast<std::size_t>(kTrunkRecords);
constexpr auto kExperts = RoundExpertCounts::kExperts;
constexpr auto kTopK    = RoundExpertCounts::kTopK;

void check(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

template <class Call>
void reject(Call&& call, std::string_view reason) {
    try {
        call();
    } catch (const std::invalid_argument& error) {
        check(std::string_view(error.what()).find(reason) != std::string_view::npos,
              "wrong rejection reason");
        return;
    }
    throw std::runtime_error("invalid route preparation was accepted");
}

void eligibility() {
    ExpertPlacement layout{.home = std::vector<ExpertHome>(kRoutedRecords, ExpertHome::Primary),
                           .host_copy = std::vector<bool>(kRoutedRecords, false)};
    layout.home[0]      = ExpertHome::Helper0;
    layout.host_copy[0] = true;
    layout.home[1]      = ExpertHome::Helper1;
    const auto choose   = [&](std::optional<RoutedPrepare> mode, std::size_t helpers,
                              MtpExecution mtp = MtpExecution::Enabled) {
        return choose_routed_prepare(mode, helpers, layout.home, mtp);
    };
    const auto omitted       = choose(std::nullopt, 2);
    const auto explicit_host = choose(RoutedPrepare::Host, 2);
    check(omitted.mode == RoutedPrepare::Host && explicit_host.mode == RoutedPrepare::Host &&
              omitted.reason != explicit_host.reason,
          "host is the distinct qualification default");
    check(choose(RoutedPrepare::Published, 2).mode == RoutedPrepare::Published,
          "host-backed mirror sources and uncopied bank records are both eligible");
    reject([&] { static_cast<void>(choose(RoutedPrepare::Published, 0)); }, "no expert-helper");
    layout.home[2] = ExpertHome::Host;
    reject([&] { static_cast<void>(choose(RoutedPrepare::Published, 2)); }, "host-home");
    check(choose(RoutedPrepare::Host, 2).mode == RoutedPrepare::Host, "host accepts a tail");
    layout.home[2]     = ExpertHome::Primary;
    layout.home.back() = ExpertHome::Helper1;
    reject([&] { static_cast<void>(choose(RoutedPrepare::Published, 2)); }, "MTP");
    check(choose(RoutedPrepare::Published, 2, MtpExecution::Disabled).mode ==
              RoutedPrepare::Published,
          "unexecuted MTP homes must not gate eligibility");
}

struct Routes {
    static constexpr std::int32_t kColumns = 8; // Two packed K3 verifier rows, including padding.
    static constexpr std::int32_t kDraftColumns = 2;
    static constexpr std::size_t kStride        = kTopK * kColumns;
    static constexpr std::size_t kDraftStride   = kTopK * kDraftColumns;
    std::vector<std::int32_t> trunk             = std::vector<std::int32_t>(kLayers * kStride);
    std::array<std::int32_t, kDraftStride * 3> drafts{};
    std::array<std::uint32_t, kTrunk / 32> first{};
    std::array<std::uint32_t, kTrunk / 32> second{};

    Routes() {
        for (std::size_t l = 0; l < kLayers; ++l) {
            auto row = std::span(trunk).subspan(l * kStride, kStride);
            row[0] = row[kStride - 1] = 1;  // A resting mirror and a padding occurrence.
            row[1]                    = 33; // Active primary mirror of a helper 0 record.
            row[2]                    = static_cast<std::int32_t>(kExperts - 1); // Helper 1 bank.
            first[l * kExperts / 32]  = 1U << 1;
            second[(l + 1) * kExperts / 32 - 1] = 1U << 31;
        }
        drafts[0] = drafts[kDraftStride - 1] = drafts[kDraftStride + 1] = 33;
    }

    void classify(std::size_t record, ExpertCacheUses& uses) const {
        const auto expert = record % kExperts;
        if (record >= kTrunk || expert == 0) {
            count_fixed_home(uses, record, ExpertHome::Primary, {});
        } else if (expert == kExperts - 1) {
            count_fixed_home(uses, record, ExpertHome::Helper1, second);
        } else {
            count_fixed_home(uses, record, ExpertHome::Helper0, first);
        }
    }

    void prepare_host(RoundExpertCounts& result, bool mtp) const {
        // Independent per-call histogram, like the host's layer-by-layer preparation.
        const auto count = [&](std::size_t base, std::span<const std::int32_t> ids) {
            std::map<std::size_t, std::uint32_t> occurrences;
            for (const auto id : ids) { ++occurrences[base + static_cast<std::size_t>(id)]; }
            for (const auto& [record, n] : occurrences) {
                classify(record, result.pending_uses());
                result.add(record, n);
            }
        };
        if (mtp) {
            for (std::size_t i = 0; i < drafts.size(); i += kDraftStride) {
                count(kTrunk, std::span(drafts).subspan(i, kDraftStride));
            }
        }
        for (std::size_t l = 0; l < kLayers; ++l) {
            count(l * kExperts, std::span(trunk).subspan(l * kStride, kStride));
        }
    }

    void prepare_published(RoundExpertCounts& result, bool mtp) const {
        result.collect_published(
            kColumns, trunk, mtp ? kDraftColumns : 0,
            mtp ? std::span<const std::int32_t>(drafts) : std::span<const std::int32_t>{},
            [this](std::size_t record, ExpertCacheUses& uses) { classify(record, uses); });
    }
};

void equal(const RoundExpertCounts& a, const RoundExpertCounts& b) {
    check(a.uses() == b.uses() && std::ranges::equal(a.trunk(), b.trunk()) &&
              std::ranges::equal(a.draft_routes(), b.draft_routes()) &&
              std::ranges::equal(a.draft_uses(), b.draft_uses()),
          "host and deferred committed counts differ");
}

void accounting() {
    Routes routes;
    RoundExpertCounts host, published;
    for (const bool mtp : {true, false}) {
        routes.prepare_host(host, mtp);
        routes.prepare_published(published, mtp);
        check(host.pending_uses() == published.pending_uses(), "executed use totals differ");
        // K3 completes but publishes zero tokens; the K0 round also finishes and counts.
        // Changing the next mask cannot retroactively change which device computed a route.
        const auto next = routes.first;
        routes.first.fill(~0U);
        host.apply();
        published.apply();
        host.commit();
        published.commit();
        routes.first = next;
        equal(host, published);
    }
    const auto uses = published.uses();
    check(uses.homes == kLayers * 2 + 5 && uses.helpers[0] == kLayers * 2 &&
              uses.helpers[1] == kLayers * 2 && uses.mirrors == kLayers * 2,
          "distinct primary, bank or active mirror counts used the wrong mask or step");
    check(published.trunk()[1] == 4 && published.draft_routes()[33] == 3 &&
              published.draft_uses()[33] == 2 && published.draft_uses()[0] == 3,
          "padding, occurrence counts or distinct MTP step use were lost");

    // A failed execution never commits either arm, including once host prepare has run.
    RoundExpertCounts failed_host, failed_published;
    routes.prepare_host(failed_host, true);
    const RoundExpertCounts empty;
    equal(failed_host, empty);
    equal(failed_published, empty);

    // A failure during settlement undoes the provisional totals in either arm.
    routes.prepare_published(failed_published, true);
    failed_host.apply();
    failed_published.apply();
    equal(failed_host, failed_published);
    failed_host.discard();
    failed_published.discard();
    equal(failed_host, empty);
    equal(failed_published, empty);
}

void validation() {
    for (const bool trunk : {true, false}) {
        Routes routes;
        // Catch an invalid ID at the end of the trunk or last MTP step before staging anything.
        (trunk ? routes.trunk.back() : routes.drafts.back()) =
            trunk ? -1 : static_cast<std::int32_t>(kExperts);
        RoundExpertCounts published;
        reject([&] { routes.prepare_published(published, true); }, "expert ID out of range");
        check(published.pending_uses() == ExpertCacheUses{}, "partially staged invalid routes");
        published.apply();
        published.commit();
        equal(published, RoundExpertCounts{});
    }
}

} // namespace

int main() try {
    eligibility();
    accounting();
    validation();
    std::cout << "OK: published placement, accounting and deferred ID validation\n";
    return 0;
} catch (const std::exception& error) {

    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
