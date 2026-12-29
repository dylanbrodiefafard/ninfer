#include "runtime/generation/chain_log.h"

#include <nlohmann/json.hpp>

#include <stdexcept>
#include <type_traits>

namespace ninfer::runtime {
namespace {

using nlohmann::json;

[[nodiscard]] const char* law_name(AdaptiveDraftLaw law) noexcept {
    switch (law) {
    case AdaptiveDraftLaw::PLess:
        return "p-less";
    case AdaptiveDraftLaw::Sampled:
        return "sampled";
    case AdaptiveDraftLaw::Greedy:
        break;
    }
    return "greedy";
}

[[nodiscard]] const char* selection_name(ChainLogSelection selection) noexcept {
    switch (selection) {
    case ChainLogSelection::Fixed:
        return "fixed";
    case ChainLogSelection::Forced:
        return "forced";
    case ChainLogSelection::Adaptive:
        break;
    }
    return "adaptive";
}

[[nodiscard]] const char* role_name(ChainRole role) noexcept {
    switch (role) {
    case ChainRole::Use:
        return "use";
    case ChainRole::Anchor:
        return "anchor";
    case ChainRole::Learn:
        return "learn";
    case ChainRole::Challenge:
        return "challenge";
    case ChainRole::Audit:
        return "audit";
    case ChainRole::Confirm:
        return "confirm";
    case ChainRole::Reference:
        return "reference";
    case ChainRole::AcceptanceProbe:
        return "acceptance";
    case ChainRole::Excluded:
        return "excluded";
    case ChainRole::Compulsory:
        break;
    }
    return "compulsory";
}

[[nodiscard]] const char* source_name(ChainPriceSource source) noexcept {
    switch (source) {
    case ChainPriceSource::Interpolated:
        return "interpolated";
    case ChainPriceSource::Transferred:
        return "transferred";
    case ChainPriceSource::Singleton:
        return "singleton";
    case ChainPriceSource::Measured:
        return "measured";
    case ChainPriceSource::Missing:
        break;
    }
    return "missing";
}

[[nodiscard]] const char* outcome_name(ChainLogOutcome outcome) noexcept {
    switch (outcome) {
    case ChainLogOutcome::Cancelled:
        return "cancelled";
    case ChainLogOutcome::Failed:
        return "failed";
    case ChainLogOutcome::Completed:
        break;
    }
    return "completed";
}

json encode(const ChainLogStart& start) {
    return {{"type", "start"},
            {"backend", start.backend == ChainLogBackend::Mtp ? "mtp" : "dflash"},
            {"selection", selection_name(start.selection)},
            {"ceiling", start.ceiling},
            {"lanes", start.lanes},
            {"context_tokens", start.context_tokens}};
}

const char* timing_name(AdaptiveTimingSample timing) {
    switch (timing) {
    case AdaptiveTimingSample::Clean:
        return "clean";
    case AdaptiveTimingSample::KvCopyOverlap:
        return "kv_overlap";
    case AdaptiveTimingSample::PrefillOverlap:
        return "prefill_overlap";
    }
    throw std::logic_error("chain log: unknown timing sample");
}

json encode(const ChainLogBatch& batch) {
    json value = {{"type", "batch"},
                  {"batch", batch.batch},
                  {"start_us", batch.start_us},
                  {"c", batch.c},
                  {"membership", batch.membership},
                  {"frontier", batch.frontier},
                  {"arm", batch.arm},
                  {"selection", selection_name(batch.selection)},
                  {"timing", timing_name(batch.timing)},
                  {"exchange", batch.exchange},
                  {"discarded", batch.discarded},
                  {"seconds", batch.seconds},
                  {"device_ms", batch.device_ms},
                  {"host_reads", batch.host_reads}};
    if (batch.selection != ChainLogSelection::Adaptive) { return value; }
    auto tokens  = json::array();
    auto seconds = json::array();
    auto sources = json::array();
    for (std::uint32_t arm = 0; arm <= batch.legal_max; ++arm) {
        tokens.push_back(batch.tokens[arm]);
        seconds.push_back(batch.arm_seconds[arm]);
        sources.push_back(source_name(batch.sources[arm]));
    }
    value.update(
        {{"cell", batch.cell},
         {"legal_max", batch.legal_max},
         {"role", role_name(batch.role)},
         {"incumbent", batch.incumbent == kChainNoArm ? json(nullptr) : json(batch.incumbent)},
         {"block", batch.block},
         {"position", batch.position},
         {"length", batch.length},
         {"events", batch.events},
         {"prior_events", batch.prior_events},
         {"ranked", batch.ranked == kChainNoArm ? json(nullptr) : json(batch.ranked)},
         {"age", batch.age},
         {"update_arm", batch.update_arm == kChainNoArm ? json(nullptr) : json(batch.update_arm)},
         {"update_before", batch.update_before},
         {"update_after", batch.update_after},
         {"update_band", batch.update_band},
         {"head_tail", batch.head_tail},
         {"head_seconds", batch.head_seconds},
         {"tail_seconds", batch.tail_seconds},
         {"audit_credit", batch.audit_credit},
         {"challenge_credit", batch.challenge_credit},
         {"tokens", std::move(tokens)},
         {"arm_seconds", std::move(seconds)},
         {"sources", std::move(sources)}});
    return value;
}

json encode(const ChainLogRow& row) {
    return {{"type", "row"},
            {"batch", row.batch},
            {"id", row.request},
            {"row", row.row},
            {"law", law_name(row.law)},
            {"temperature", row.temperature},
            {"draft_temperature", row.draft_temperature},
            {"cap", row.cap},
            {"extent", row.extent},
            {"depth", row.depth},
            {"raw_count", row.raw_count},
            {"licensed", row.licensed},
            {"published", row.published},
            {"mask_valid", row.mask_valid},
            {"complete", row.complete},
            {"predicted", row.predicted},
            {"first_hop", row.first_hop}};
}

json encode(const ChainLogRequest& request) {
    return {{"type", "request"},
            {"id", request.request},
            {"prompt_tokens", request.prompt_tokens},
            {"output_tokens", request.output_tokens},
            {"law", law_name(request.law)},
            {"temperature", request.temperature},
            {"outcome", outcome_name(request.outcome)}};
}

} // namespace

std::string encode_chain_log_record(const ChainLogRecord& record) {
    return std::visit([](const auto& value) { return encode(value).dump(); }, record);
}

} // namespace ninfer::runtime
