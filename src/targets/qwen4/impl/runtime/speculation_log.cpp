#include "targets/qwen4/impl/runtime/speculation_log.h"

#include <nlohmann/json.hpp>

#include <span>
#include <type_traits>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {
namespace {

using nlohmann::json;

[[nodiscard]] const char* time_source_name(runtime::AdaptiveTimeSource source) noexcept {
    switch (source) {
    case runtime::AdaptiveTimeSource::Modelled:
        return "modelled";
    case runtime::AdaptiveTimeSource::Provisional:
        return "provisional";
    case runtime::AdaptiveTimeSource::Measured:
        return "measured";
    case runtime::AdaptiveTimeSource::Unknown:
        break;
    }
    return "unknown";
}

json encode(const SpeculationLogRecord& record) {
    return std::visit(
        [](const auto& row) -> json {
            if constexpr (std::is_same_v<std::decay_t<decltype(row)>, LoggedSpeculationRound>) {
                auto top1 = json::array();
                for (const float q : std::span(row.top1).first(row.k)) { top1.push_back(q); }
                return {{"type", "round"},
                        {"id", row.request},
                        {"batch", row.batch},
                        {"c", row.concurrency},
                        {"helper", row.helper},
                        {"k", row.k},
                        {"extent", row.extent},
                        {"accepted", row.accepted},
                        {"published", row.published},
                        {"full_walk", row.full_walk},
                        {"prior_hazard_exposure", row.prior_hazard_exposure},
                        {"sampler", row.sampler},
                        {"top1", std::move(top1)}};
            } else if constexpr (std::is_same_v<std::decay_t<decltype(row)>, LoggedRoundTiming>) {
                json timing = {{"type", "timing"},
                               {"batch", row.batch},
                               {"c", row.concurrency},
                               {"k", row.k},
                               {"helper", row.helper},
                               {"split", row.split},
                               {"valid", row.valid},
                               {"explored", row.explored},
                               {"time_source", time_source_name(row.time_source)},
                               {"replay_ms", row.replay_ms},
                               {"tail_misses", row.tail_misses},
                               {"link_5090_mb", row.link_5090_mb}};
                if (row.helper) {
                    timing["helper_routes"] = row.helper_routes;
                    timing["link_r9700_mb"] = row.link_r9700_mb;
                    timing["wait_5090_ms"]  = row.wait_5090_ms;
                    timing["busy_r9700_ms"] = row.busy_r9700_ms;
                    timing["wait_r9700_ms"] = row.wait_r9700_ms;
                    timing["lead_r9700_ms"] = row.lead_r9700_ms;
                }
                return timing;
            } else {
                return {{"type", "request"},
                        {"id", row.request},
                        {"prompt_tokens", row.prompt_tokens},
                        {"output_tokens", row.output_tokens},
                        {"sampler", row.sampler},
                        {"temperature", row.temperature},
                        {"outcome", row.outcome}};
            }
        },
        record);
}

} // namespace

std::string encode_speculation_record(const SpeculationLogRecord& record) {
    return encode(record).dump();
}

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
