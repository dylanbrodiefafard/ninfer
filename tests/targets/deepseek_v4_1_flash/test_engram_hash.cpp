// The Engram n-gram hash exact against the S0 oracle (engram.py hash_rows under the GGUF's hash
// constants, tests/fixtures/deepseek_v4_1_flash/engram_hash.json, make_engram_fixture.py): every
// row id of every case, with and without history, compares exactly.

#include "../../artifact_fixture.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/engram_feeder.h"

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

// Both releases have the same addressing binding. A bad pairing must fail after reading the
// tier's first page, before requiring a body or allocating any CUDA resources.
void check_engram_pairing(const ds::EngramHash& hash) {
    constexpr std::string_view binding =
        "tensor-sha256-v1:83cf600a6b99aad01c3b3f48cfc189b4d16f9f38138fed7ca8c26f955e6e1cad";
    const ninfer::test::artifact_fixture::TemporaryArtifact tier{
        std::filesystem::temp_directory_path() / "ninfer_deepseek_engram_pairing.bin"};
    const auto reject = [&](ds::Checkpoint model, std::string_view source_digest,
                            std::string_view expected) {
        const nlohmann::json header{
            {"format", "deepseek-v4.1-engram-iq4nl"},
            {"version", 1},
            {"row_codec", "IQ4_NL"},
            {"rows", 768'022'850},
            {"row_bytes", 144},
            {"page_bytes", 4096},
            {"rows_per_page", 28},
            {"pages_offset", 4096},
            {"artifact_binding", binding},
            {"pages", 27'429'388},
            {"source", {{"sha256", source_digest}}},
            {"hot",
             {{"offset", 112'350'777'344},
              {"pages", 0},
              {"rows", 0},
              {"rows_per_page", 27},
              {"row_offset", 112}}},
        };
        std::string page = header.dump();
        page.resize(4096, '\0');
        std::ofstream stream(tier.path, std::ios::binary);
        stream.write(page.data(), static_cast<std::streamsize>(page.size()));
        stream.close();
        if (!stream) { throw std::runtime_error("cannot write fixture " + tier.path.string()); }
        try {
            const ds::EngramFeeder feeder(tier.path, std::string(binding), model, hash, 0, 1);
        } catch (const std::runtime_error& error) {
            if (std::string_view(error.what()).find(expected) != std::string_view::npos) { return; }
            throw;
        }
        throw std::runtime_error("Engram accepted the wrong checkpoint's table");
    };
    reject(ds::Checkpoint::V1214,
           "3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3",
           "does not match checkpoint 1214");
    reject(ds::Checkpoint::V1017,
           "3cdd2f60798e829eb1c826ed78ce6b93b8406de0c12e3ac6b3649706b673bbe8",
           "does not match checkpoint 1017");
}

} // namespace

int main() {
    try {
        const nlohmann::json f    = fixture();
        const ds::EngramHash hash = make_hash(f);
        check_engram_pairing(hash);
        int failures = 0;
        int index    = 0;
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
