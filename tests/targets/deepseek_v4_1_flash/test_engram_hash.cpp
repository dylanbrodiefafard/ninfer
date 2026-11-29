// The Engram n-gram hash exact against the S0 oracle (engram.py hash_rows under the GGUF's hash
// constants, tests/fixtures/deepseek_v4_1_flash/engram_hash.json, make_engram_fixture.py): every
// row id of every case, with and without history, compares exactly.

#include "targets/deepseek_v4_1_flash/impl/engram/hash.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ds = ninfer::targets::deepseek_v4_1_flash;

nlohmann::json fixture() {
    const std::string path =
        std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/deepseek_v4_1_flash/engram_hash.json";
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot read " + path); }
    return nlohmann::json::parse(stream);
}

// The fixture keeps only the token_map entries its cases use; every other id maps to 0, which no
// case reads.
ds::EngramHash make_hash(const nlohmann::json& f) {
    std::vector<std::int32_t> token_map(129'280, 0);
    for (const auto& [token, id] : f.at("token_map").items()) {
        token_map.at(static_cast<std::size_t>(std::stoll(token))) = id.get<std::int32_t>();
    }
    std::array<std::array<std::int64_t, ds::kEngramMaxNgram>, ds::kEngramLayers> multipliers{};
    ds::EngramHash::Table sizes{};
    ds::EngramHash::Table offsets{};
    for (int e = 0; e < ds::kEngramLayers; ++e) {
        for (int n = 0; n < ds::kEngramMaxNgram; ++n) {
            multipliers.at(e).at(n) = f.at("multipliers").at(e).at(n).get<std::int64_t>();
        }
        for (int c = 0; c < ds::kEngramColumns; ++c) {
            sizes.at(e).at(c)   = f.at("head_sizes").at(e).at(c).get<std::int64_t>();
            offsets.at(e).at(c) = f.at("head_offsets").at(e).at(c).get<std::int64_t>();
        }
    }
    return {std::move(token_map), multipliers, sizes, offsets};
}

} // namespace

int main() {
    try {
        const nlohmann::json f    = fixture();
        const ds::EngramHash hash = make_hash(f);
        int failures              = 0;
        int index                 = 0;
        for (const auto& c : f.at("cases")) {
            const auto history = c.at("history").get<std::vector<std::int32_t>>();
            const auto tokens  = c.at("tokens").get<std::vector<std::int32_t>>();
            const auto want    = c.at("rows").get<std::vector<std::int64_t>>(); // [T, 2, 24]
            std::vector<std::int64_t> layer0(tokens.size() * ds::kEngramColumns);
            std::vector<std::int64_t> layer1(layer0.size());
            hash.rows(history, tokens, {layer0, layer1});
            for (std::size_t t = 0; t < tokens.size(); ++t) {
                for (int e = 0; e < ds::kEngramLayers; ++e) {
                    const std::vector<std::int64_t>& got = e == 0 ? layer0 : layer1;
                    for (int col = 0; col < ds::kEngramColumns; ++col) {
                        const std::size_t w =
                            (t * ds::kEngramLayers + e) * ds::kEngramColumns + col;
                        const std::int64_t g = got[t * ds::kEngramColumns + col];
                        if (g != want[w] && failures++ < 8) {
                            std::cerr << "case " << index << " position " << t << " layer " << e
                                      << " column " << col << ": " << g << " != " << want[w]
                                      << '\n';
                        }
                    }
                }
            }
            ++index;
        }
        bool rejected = false;
        try {
            std::vector<std::int64_t> a(ds::kEngramColumns);
            std::vector<std::int64_t> b(ds::kEngramColumns);
            const std::vector<std::int32_t> bad{129'280};
            hash.rows({}, bad, {a, b});
        } catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) {
            std::cerr << "an out-of-range token id was not rejected\n";
            ++failures;
        }
        if (failures != 0) {
            std::cerr << "FAIL engram_hash: " << failures << " mismatches\n";
            return 1;
        }
        std::cout << "OK engram_hash (" << index << " cases)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL engram_hash: " << error.what() << '\n';
        return 1;
    }
}
