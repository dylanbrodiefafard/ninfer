#include "runtime/expert_offload_names.h"
#include "runtime/expert_offload/expert_route_profile.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include <unistd.h>

int main() {
    using namespace ninfer::targets::qwen3_8_flash_next;
    try {
        const auto stem      = std::filesystem::temp_directory_path() /
                               ("ninfer-route-profile-" + std::to_string(getpid()) + ".json");
        const auto directory = reserve_expert_route_profile(stem);
        if (!std::filesystem::is_directory(directory) || !std::filesystem::is_empty(directory)) {
            throw std::runtime_error("route profile exposed an incomplete startup snapshot");
        }
        ExpertRouteProfile profile;
        profile.shape = {.model_id   = "qwen3.8-flash-next",
                         .weights_id = "f3-fp8-nvfp4",
                         .layers     = 48,
                         .experts    = 512};
        profile.decode_lookups.resize(48 * 512);
        profile.decode_lookups[511] = 9007199254740993ULL;
        profile.codecs           = {{.name = "nvfp4", .lookups = 9007199254740993ULL, .misses = 1},
                                    {.name = "f3g32", .lookups = 10, .misses = 2}};
        profile.miss_bytes       = 6758400;
        profile.rounds           = 3;
        const auto only_snapshot = [&directory] {
            std::filesystem::path found;
            for (const auto& entry : std::filesystem::directory_iterator(directory)) {
                if (entry.path().filename().string().rfind("routes-", 0) == 0) {
                    found = entry.path();
                }
            }
            return found;
        };
        write_expert_route_profile(directory, 0, profile, 12.5);
        const auto first = only_snapshot();
        std::ifstream input(first);
        const auto json = nlohmann::json::parse(input);
        if (json.at("version") != 1 || json.at("rounds") != 3 ||
            json.at("identity").at("model_id") != "qwen3.8-flash-next" ||
            json.at("decode_lookups").size() != 48 ||
            json.at("decode_lookups").at(0).size() != 512 ||
            json.at("decode_lookups").at(0).at(511).get<std::uint64_t>() != 9007199254740993ULL ||
            json.at("miss_bytes") != 6758400 || json.at("uptime_s") != 12.5 ||
            json.at("codecs").at("f3g32").at("decode_misses") != 2) {
            throw std::runtime_error("route profile JSON lost shape, identity or exact counts");
        }
        input.close();
        profile.decode_lookups[511] = 0;
        profile.rounds              = 4;
        write_expert_route_profile(directory, 1, profile, 13);
        std::filesystem::path second;
        for (const auto& entry : std::filesystem::directory_iterator(directory)) {
            if (entry.path().filename().string().rfind("routes-000001-", 0) == 0) {
                second = entry.path();
            }
        }
        input.open(first);
        const auto kept = nlohmann::json::parse(input);
        input.close();
        input.open(second);
        const auto added = nlohmann::json::parse(input);
        input.close();
        std::size_t files = 0;
        for (const auto& entry : std::filesystem::directory_iterator(directory)) {
            files += entry.path().extension() == ".json" ? 1 : 0;
        }
        const auto name = [](const std::filesystem::path& path) {
            return path.filename().string();
        };
        if (first == second || files != 2 || name(first).rfind("routes-000000-", 0) != 0 ||
            name(second).rfind("routes-000001-", 0) != 0 || name(first) >= name(second) ||
            kept.at("rounds") != 3 || added.at("rounds") != 4 ||
            added.at("decode_lookups").at(0).at(511) != 0 ||
            std::filesystem::exists(first.string() + ".tmp") ||
            std::filesystem::exists(second.string() + ".tmp")) {
            throw std::runtime_error("route profile history was not kept complete and ordered");
        }
        const auto restarted = reserve_expert_route_profile(stem);
        write_expert_route_profile(restarted, 0, profile, 0.5);
        std::filesystem::path third;
        for (const auto& entry : std::filesystem::directory_iterator(restarted)) {
            third = entry.path();
        }
        if (restarted == directory || !std::filesystem::exists(first) ||
            std::filesystem::exists(stem) || !std::filesystem::remove(third) ||
            !std::filesystem::remove(restarted)) {
            throw std::runtime_error("route profile restart disturbed the prior start");
        }
        // DeepSeek's identity, shape and single codec.
        ExpertRouteProfile deepseek;
        deepseek.shape = {.model_id   = "deepseek-v4.1-flash",
                          .weights_id = "gsq-rco-coder",
                          .layers     = 40,
                          .experts    = 192};
        deepseek.decode_lookups.resize(40 * 192);
        deepseek.decode_lookups.back() = 7;
        deepseek.codecs                = {{.name = "iq", .lookups = 7, .misses = 3}};
        deepseek.rounds                = 2;
        const auto other               = reserve_expert_route_profile(stem);
        write_expert_route_profile(other, 0, deepseek, 1.5);
        std::filesystem::path written;
        for (const auto& entry : std::filesystem::directory_iterator(other)) {
            written = entry.path();
        }
        input.open(written);
        const auto shaped = nlohmann::json::parse(input);
        input.close();
        if (shaped.at("identity").at("model_id") != "deepseek-v4.1-flash" ||
            shaped.at("identity").at("weights_id") != "gsq-rco-coder" ||
            shaped.at("decode_lookups").size() != 40 ||
            shaped.at("decode_lookups").at(39).size() != 192 ||
            shaped.at("decode_lookups").at(39).at(191) != 7 || shaped.at("codecs").size() != 1 ||
            shaped.at("codecs").at("iq").at("decode_misses") != 3 ||
            shaped.at("hit_rate").get<double>() != 1.0 - 3.0 / 7.0 ||
            !std::filesystem::remove(written) || !std::filesystem::remove(other)) {
            throw std::runtime_error("route profile lost a DeepSeek shape, identity or codec");
        }
        bool rejected = false;
        profile.decode_lookups.clear();
        try {
            write_expert_route_profile(directory, 2, profile, 0);
        } catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) { throw std::runtime_error("route profile accepted an invalid shape"); }
        if (!std::filesystem::remove(first) || !std::filesystem::remove(second) ||
            !std::filesystem::remove(directory)) {
            throw std::runtime_error("profile cleanup failed");
        }
        std::cout << "OK expert route profile JSON\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
