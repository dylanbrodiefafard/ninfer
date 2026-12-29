#include "targets/mistral5/impl/runtime/expert_counts_file.h"

#include "targets/mistral5/impl/runtime/expert_placement_planner.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

constexpr auto kLayers     = static_cast<std::size_t>(Geometry::moe_blocks);
constexpr auto kPerLayer   = static_cast<std::size_t>(Geometry::moe.experts);
constexpr std::size_t kAll = kLayers * kPerLayer;

// Little-endian u64 words: the magic "NIXCOUNT", the geometry, then the counts.
constexpr std::array<std::uint64_t, 4> kHeader{0x544E554F4358494EULL, kLayers, kPerLayer,
                                               static_cast<std::uint64_t>(Geometry::moe.top_k)};
constexpr std::size_t kWords = kHeader.size() + kAll;

std::runtime_error failure(const std::filesystem::path& path, const char* what, int error) {
    return std::runtime_error("--expert-counts: " + std::string(what) + " " + path.string() + ": " +
                              std::generic_category().message(error));
}

class File {
public:
    explicit File(int fd) noexcept : fd_(fd) {}

    ~File() {
        if (fd_ >= 0) { static_cast<void>(::close(fd_)); }
    }

    File(const File&)            = delete;
    File& operator=(const File&) = delete;

    [[nodiscard]] int get() const noexcept { return fd_; }

    [[nodiscard]] int close() noexcept { return ::close(std::exchange(fd_, -1)); }

private:
    int fd_;
};

void write_synced(File& file, const std::filesystem::path& path,
                  std::span<const std::uint64_t> words) {
    auto bytes = std::as_bytes(words);
    while (!bytes.empty()) {
        const ssize_t written = ::write(file.get(), bytes.data(), bytes.size());
        if (written < 0) {
            if (errno == EINTR) { continue; }
            throw failure(path, "cannot write", errno);
        }
        bytes = bytes.subspan(static_cast<std::size_t>(written));
    }
    if (::fsync(file.get()) != 0) { throw failure(path, "cannot sync", errno); }
    if (file.close() != 0) { throw failure(path, "cannot close", errno); }
}

} // namespace

ExpertCountsFile::ExpertCountsFile(std::filesystem::path path)
    : path_(std::move(path)), stored_(kAll, 0) {
    std::error_code error;
    // is_symlink reports a missing file as an error, which exists does not.
    if (std::filesystem::is_symlink(path_, error)) {
        path_ = std::filesystem::weakly_canonical(path_, error);
        if (error) { throw failure(path_, "cannot resolve", error.value()); }
    }
    const bool exists = std::filesystem::exists(path_, error);
    if (error) { throw failure(path_, "cannot open", error.value()); }
    if (!exists) { return; }
    usable_ = std::filesystem::is_regular_file(path_, error) &&
              std::filesystem::file_size(path_, error) == kWords * sizeof(std::uint64_t);
    if (error) { throw failure(path_, "cannot open", error.value()); }
    if (!usable_) { return; }
    std::vector<std::uint64_t> words(kWords);
    std::ifstream in(path_, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(words.data()),
                 static_cast<std::streamsize>(words.size() * sizeof(std::uint64_t)))) {
        throw std::runtime_error("--expert-counts: cannot read " + path_.string());
    }
    usable_ = std::equal(kHeader.begin(), kHeader.end(), words.begin());
    if (usable_) { std::copy(words.begin() + kHeader.size(), words.end(), stored_.begin()); }
}

void ExpertCountsFile::save(std::span<const std::uint64_t> session) const {
    if (session.size() != kAll) {
        throw std::invalid_argument("--expert-counts: one count per trunk expert");
    }
    if (!usable_) { return; }
    std::vector<std::uint64_t> words(kHeader.begin(), kHeader.end());
    words.reserve(kWords);
    constexpr double kMaxLookups = static_cast<double>(kMaxCountedColumns) * Geometry::moe.top_k;
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        std::array<double, kPerLayer> counts{};
        for (std::size_t e = 0; e < kPerLayer; ++e) {
            const std::size_t r = layer * kPerLayer + e;
            counts[e]           = static_cast<double>(stored_[r]) + static_cast<double>(session[r]);
        }
        const double sum   = std::accumulate(counts.begin(), counts.end(), 0.0);
        const double scale = sum > kMaxLookups ? kMaxLookups / sum : 1.0;
        for (const double count : counts) {
            words.push_back(static_cast<std::uint64_t>(count * scale));
        }
    }
    // Beside the target, since a rename is atomic only within one file system.
    std::string temporary = path_.string() + ".XXXXXX";
    File file(::mkostemp(temporary.data(), O_CLOEXEC));
    if (file.get() < 0) { throw failure(path_, "cannot create a file beside", errno); }
    try {
        write_synced(file, path_, words);
        std::filesystem::rename(temporary, path_);
    } catch (...) {
        static_cast<void>(::unlink(temporary.c_str()));
        throw;
    }
    const std::filesystem::path parent = path_.has_parent_path() ? path_.parent_path() : ".";
    const File directory(::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (directory.get() < 0 || ::fsync(directory.get()) != 0) {
        throw failure(parent, "cannot sync", errno);
    }
}

std::vector<double> blended_expert_use(std::span<const std::uint64_t> compiled,
                                       std::span<const std::uint64_t> own) {
    if (own.size() != kAll) {
        throw std::invalid_argument("mistral5 expert use: one own count per trunk expert");
    }
    std::vector<double> use = expert_use(compiled);
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        const auto counts    = own.subspan(layer * kPerLayer, kPerLayer);
        const double columns = std::accumulate(counts.begin(), counts.end(), 0.0,
                                               [](double sum, std::uint64_t n) {
                                                   return sum + static_cast<double>(n);
                                               }) /
                               static_cast<double>(Geometry::moe.top_k);
        for (std::size_t e = 0; e < kPerLayer; ++e) {
            double& share = use[layer * kPerLayer + e];
            share         = (share * kCompiledColumns + static_cast<double>(counts[e])) /
                            (kCompiledColumns + columns);
        }
    }
    return use;
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
