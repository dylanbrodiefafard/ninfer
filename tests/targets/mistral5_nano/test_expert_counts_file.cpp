// The server's own expert counts (runtime/expert_counts_file.h): totals over several starts, files
// that must be left alone, and the blend with the compiled counts. CPU only.
#include "targets/mistral5/impl/runtime/expert_counts_file.h"
#include "targets/mistral5/impl/runtime/expert_placement_planner.h"

#include <unistd.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer::targets::mistral5_nano;

constexpr auto kTrunk = static_cast<std::size_t>(kTrunkRecords);

int check(bool right, const char* what) {
    if (!right) { std::cerr << "FAIL " << what << '\n'; }
    return right ? 0 : 1;
}

std::string content(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

int file_cases(const std::filesystem::path& directory) {
    int failures    = 0;
    const auto path = directory / "counts";
    std::vector<std::uint64_t> session(kTrunk, 0);
    session.front() = 3;
    session.back()  = 5;
    {
        const ExpertCountsFile first(path);
        failures += check(first.usable() && first.stored().back() == 0, "a missing file is empty");
        first.save(session);
        session.back() = 7;
        first.save(session);
    }
    {
        const ExpertCountsFile second(path);
        failures += check(second.stored().front() == 3 && second.stored().back() == 7,
                          "repeated saves count each lookup once");
        second.save(session);
    }
    failures += check(ExpertCountsFile(path).stored().back() == 14, "starts add up");
    failures += check(std::distance(std::filesystem::directory_iterator(directory), {}) == 1,
                      "no temporary file is left");

    // A link stands for its target, and a layer beyond the cap keeps its proportions.
    const auto link = directory / "link";
    std::filesystem::create_symlink(path, link);
    {
        std::vector<std::uint64_t> heavy(kTrunk, 0);
        const auto lookups =
            ExpertCountsFile::kMaxCountedColumns * static_cast<std::uint64_t>(Geometry::moe.top_k);
        heavy[0] = 3 * lookups;
        heavy[1] = lookups;
        ExpertCountsFile(link).save(heavy);
        const ExpertCountsFile capped(path);
        const std::uint64_t kept = capped.stored()[0] + capped.stored()[1];
        const double ratio =
            static_cast<double>(capped.stored()[0]) / static_cast<double>(capped.stored()[1]);
        failures += check(std::filesystem::is_symlink(link), "a link is kept");
        failures += check(kept <= lookups && kept + 2 >= lookups && std::abs(ratio - 3.0) < 1e-3,
                          "a layer is scaled to the cap");
        failures += check(capped.stored().back() == 14, "other layers keep their counts");
    }
    std::filesystem::remove(link);

    std::string foreign = content(path);
    foreign[0] ^= 1;
    for (const std::string& bytes : {std::string("notes"), foreign}) {
        std::ofstream(path, std::ios::binary | std::ios::trunc) << bytes;
        const ExpertCountsFile other(path);
        other.save(session);
        failures += check(!other.usable() && other.stored().back() == 0 && content(path) == bytes,
                          "a foreign file is ignored and kept");
    }
    return failures;
}

int blend_cases() {
    int failures              = 0;
    constexpr std::size_t kE  = static_cast<std::size_t>(Geometry::moe.experts);
    constexpr std::uint64_t k = static_cast<std::uint64_t>(Geometry::moe.top_k);
    const std::vector<std::uint64_t> compiled(kTrunk, 1);
    std::vector<std::uint64_t> own(kTrunk, 0);
    failures += check(blended_expert_use(compiled, own) == expert_use(compiled),
                      "without own counts the compiled shares stay");
    // As many own columns as the compiled counts weigh, all of them on layer 1's first experts.
    for (std::size_t e = 0; e < k; ++e) {
        own[kE + e] = static_cast<std::uint64_t>(kCompiledColumns);
    }
    const auto use     = blended_expert_use(compiled, own);
    const double share = static_cast<double>(k) / static_cast<double>(kE);
    failures +=
        check(std::abs(use[kE] - (share + 1.0) / 2.0) < 1e-12 &&
                  std::abs(use[kE + k] - share / 2.0) < 1e-12 && std::abs(use[0] - share) < 1e-12,
              "own and compiled counts blend per layer");
    return failures;
}

} // namespace

int main() {
    try {
        std::string name =
            (std::filesystem::temp_directory_path() / "expert_counts_XXXXXX").string();
        if (::mkdtemp(name.data()) == nullptr) { throw std::runtime_error("mkdtemp failed"); }
        const int failures = file_cases(name) + blend_cases();
        std::filesystem::remove_all(name);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " mistral5 expert counts file\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "mistral5 expert counts file: " << error.what() << '\n';
        return 1;
    }
}
