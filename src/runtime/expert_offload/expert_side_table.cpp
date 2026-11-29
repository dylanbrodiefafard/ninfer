#include "runtime/expert_offload/expert_side_table.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>

namespace ninfer::runtime::expert_offload {
namespace {

constexpr std::string_view kFormat = "flash-next-expert-sides";
constexpr std::int64_t kVersion    = 1;

[[noreturn]] void reject(const std::string& what) {
    throw std::invalid_argument("expert side table: " + what);
}

// An optional integer member of entry `index` in [low, high]; nullopt when absent.
std::optional<std::int32_t> bounded(const nlohmann::json& entry, const char* name,
                                    std::size_t index, std::int32_t low, std::int32_t high) {
    const auto found = entry.find(name);
    if (found == entry.end()) { return std::nullopt; }
    if (!found->is_number_integer() || found->get<std::int64_t>() < low ||
        found->get<std::int64_t>() > high) {
        reject("classes[" + std::to_string(index) + "]." + name + " must be an integer in [" +
               std::to_string(low) + ", " + std::to_string(high) + "]");
    }
    return static_cast<std::int32_t>(found->get<std::int64_t>());
}

ops::MoeMirrorSide parse_side(const nlohmann::json& entry, std::size_t index) {
    const auto found = entry.find("side");
    if (found != entry.end() && found->is_string()) {
        const auto& name = found->get_ref<const std::string&>();
        if (name == "primary") { return ops::MoeMirrorSide::Primary; }
        if (name == "owner") { return ops::MoeMirrorSide::Owner; }
    }
    reject("classes[" + std::to_string(index) + "].side must be \"primary\" or \"owner\"");
}

} // namespace

std::int32_t expert_side_class(std::int32_t rows, std::int32_t width, HelperRoundSplit split) {
    if (rows < 1 || rows > kExpertRoundMaxRows || width < 1 || width > kExpertRoundMaxWidth) {
        throw std::invalid_argument("expert side class: rows must be in [1, " +
                                    std::to_string(kExpertRoundMaxRows) + "] and width in [1, " +
                                    std::to_string(kExpertRoundMaxWidth) + "]");
    }
    const std::int32_t halves = split == HelperRoundSplit::Halves ? 1 : 0;
    return (halves * kExpertRoundMaxRows + rows - 1) * kExpertRoundMaxWidth + width - 1;
}

std::int32_t ExpertSideTable::helper_classes() const noexcept {
    return static_cast<std::int32_t>(std::ranges::count_if(
        sides_, [](ops::MoeMirrorSide side) { return side != ops::MoeMirrorSide::Primary; }));
}

ExpertSideTable parse_expert_side_table(std::string_view json) {
    nlohmann::json root;
    try {
        root = nlohmann::json::parse(json);
    } catch (const nlohmann::json::parse_error& error) {
        reject(std::string("not valid JSON: ") + error.what());
    }
    if (!root.is_object() || root.size() != 3 || !root.contains("format") ||
        !root.contains("version") || !root.contains("classes")) {
        reject("the file must be an object of exactly format, version and classes");
    }
    if (!root["format"].is_string() || root["format"].get<std::string>() != kFormat ||
        !root["version"].is_number_integer() || root["version"].get<std::int64_t>() != kVersion) {
        reject("format must be \"flash-next-expert-sides\" and version 1");
    }
    const nlohmann::json& classes = root["classes"];
    if (!classes.is_array()) { reject("classes must be an array"); }
    ExpertSideTable table;
    for (std::size_t index = 0; index < classes.size(); ++index) {
        const nlohmann::json& entry = classes[index];
        const std::string at        = "classes[" + std::to_string(index) + "]";
        if (!entry.is_object()) { reject(at + " must be an object"); }
        for (const auto& member : entry.items()) {
            const std::string& key = member.key();
            if (key != "rows" && key != "width" && key != "split" && key != "side") {
                std::string message = at;
                message.append(" has an unknown member \"").append(key).append("\"");
                reject(message);
            }
        }
        const std::optional<std::int32_t> rows =
            bounded(entry, "rows", index, 1, kExpertRoundMaxRows);
        const std::optional<std::int32_t> width =
            bounded(entry, "width", index, 1, kExpertRoundMaxWidth);
        std::optional<HelperRoundSplit> split;
        if (const auto found = entry.find("split"); found != entry.end()) {
            if (!found->is_boolean()) { reject(at + ".split must be a boolean"); }
            split = found->get<bool>() ? HelperRoundSplit::Halves : HelperRoundSplit::Whole;
        }
        const ops::MoeMirrorSide side = parse_side(entry, index);
        for (const HelperRoundSplit s : {HelperRoundSplit::Whole, HelperRoundSplit::Halves}) {
            if (split && *split != s) { continue; }
            for (std::int32_t r = 1; r <= kExpertRoundMaxRows; ++r) {
                if (rows && *rows != r) { continue; }
                for (std::int32_t w = 1; w <= kExpertRoundMaxWidth; ++w) {
                    if (width && *width != w) { continue; }
                    table.set(r, w, s, side);
                }
            }
        }
    }
    return table;
}

ExpertSideTable read_expert_side_table(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open expert side table " + path.string()); }
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    if (file.bad()) { throw std::runtime_error("cannot read expert side table " + path.string()); }
    try {
        return parse_expert_side_table(text);
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(path.string() + ": " + error.what());
    }
}

} // namespace ninfer::runtime::expert_offload
