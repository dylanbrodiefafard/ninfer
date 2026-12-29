#include "targets/mistral5/impl/runtime/expert_counts_history.h"

#include "targets/mistral5/impl/config.h"

#include <unistd.h>

#include <algorithm>
#include <bitset>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

constexpr int kVersion           = 1;
constexpr const char* kName      = "expert counts history";
constexpr auto kExperts          = static_cast<std::size_t>(Geometry::moe.experts);
constexpr std::size_t kTrunkSize = static_cast<std::size_t>(Geometry::moe_blocks) * kExperts;

std::int64_t unix_seconds(ExpertCountsHistory::Clock::time_point time) {
    return std::chrono::duration_cast<std::chrono::seconds>(time.time_since_epoch()).count();
}

// Appends the base64 text of the counts as LEB128 numbers: seven bits per byte from the lowest, the
// high bit set in every byte but a number's last.
void append_table(std::string& line, std::span<const std::uint64_t> counts) {
    constexpr std::string_view kDigits =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::vector<std::uint8_t> bytes;
    bytes.reserve(counts.size() * 2);
    for (std::uint64_t count : counts) {
        for (; count >= 128; count >>= 7) {
            bytes.push_back(static_cast<std::uint8_t>(count | 128U));
        }
        bytes.push_back(static_cast<std::uint8_t>(count));
    }
    line += '"';
    for (std::size_t i = 0; i < bytes.size(); i += 3) {
        const std::size_t given = std::min<std::size_t>(3, bytes.size() - i);
        std::uint32_t group     = 0;
        for (std::size_t b = 0; b < 3; ++b) {
            group = (group << 8) | (b < given ? bytes[i + b] : 0U);
        }
        for (std::size_t digit = 0; digit < 4; ++digit) {
            line += digit <= given ? kDigits[(group >> (18 - 6 * digit)) & 63U] : '=';
        }
    }
    line += '"';
}

std::uint64_t columns_of(std::span<const std::uint64_t> routes) {
    return std::accumulate(routes.begin(), routes.end(), std::uint64_t{0}) /
           static_cast<std::uint64_t>(Geometry::moe.top_k);
}

// Replaces the totals at the start of the interval by the counts since then.
void subtract_from(std::span<const std::uint64_t> totals, std::vector<std::uint64_t>& start) {
    std::ranges::transform(totals, start, start.begin(), std::minus{});
}

} // namespace

ExpertCountsHistory::ExpertCountsHistory(std::filesystem::path path, Clock::time_point start)
    : path_(std::move(path)) {
    current_.start = start;
    current_.draft_routes.resize(kExperts);
    current_.draft_uses.resize(kExperts);
    current_.prefill_routes.resize(kTrunkSize);
    // A path that cannot work is reported at the start, not after the first interval.
    try {
        open();
    } catch (const std::exception& error) { warn(error.what()); }
}

bool ExpertCountsHistory::Interval::has_rounds() const noexcept {
    return std::ranges::any_of(bands, [](const Band& band) { return band.rounds != 0; });
}

void ExpertCountsHistory::add_round(const mistral5::RoundUse& round, std::int32_t lanes) {
    const auto columns    = static_cast<std::size_t>(round.columns);
    constexpr auto kTopK  = static_cast<std::size_t>(Geometry::moe.top_k);
    constexpr auto kLayer = static_cast<std::size_t>(Geometry::moe_blocks);
    if (lanes < 1 || lanes > kBandLanes.back() || columns == 0 ||
        round.expert_ids.size() != kLayer * kTopK * columns) {
        throw std::invalid_argument("expert counts history: not a round of every trunk layer");
    }
    Band& band = band_for(lanes);
    if (band.rounds == 0) {
        band.routes.resize(kTrunkSize);
        band.uses.resize(kTrunkSize);
    }
    adjust_round<true>(band, round, lanes);
}

void ExpertCountsHistory::remove_round(const mistral5::RoundUse& round,
                                       std::int32_t lanes) noexcept {
    adjust_round<false>(band_for(lanes), round, lanes);
}

ExpertCountsHistory::Band& ExpertCountsHistory::band_for(std::int32_t lanes) noexcept {
    const auto index = std::ranges::lower_bound(kBandLanes, lanes) - kBandLanes.begin();
    return current_.bands[static_cast<std::size_t>(index)];
}

template <bool Add>
void ExpertCountsHistory::adjust_round(Band& band, const mistral5::RoundUse& round,
                                       std::int32_t lanes) noexcept {
    const auto columns    = static_cast<std::size_t>(round.columns);
    constexpr auto kTopK  = static_cast<std::size_t>(Geometry::moe.top_k);
    constexpr auto kLayer = static_cast<std::size_t>(Geometry::moe_blocks);
    const auto update     = [](std::uint64_t& total, std::uint64_t delta) {
        if constexpr (Add) {
            total += delta;
        } else {
            total -= delta;
        }
    };
    update(band.rounds, 1);
    update(band.columns, columns);
    update(band.lane_rounds, static_cast<std::uint64_t>(lanes));
    for (std::size_t layer = 0; layer < kLayer; ++layer) {
        const auto routes = std::span(band.routes).subspan(layer * kExperts, kExperts);
        const auto uses   = std::span(band.uses).subspan(layer * kExperts, kExperts);
        std::bitset<kExperts> used;
        for (const std::int32_t id :
             round.expert_ids.subspan(layer * kTopK * columns, kTopK * columns)) {
            const auto expert = static_cast<std::size_t>(id);
            update(routes[expert], 1);
            if (!used[expert]) { update(uses[expert], 1); }
            used[expert] = true;
        }
    }
}

bool ExpertCountsHistory::take(const ExpertUseTotals& totals, Clock::time_point now,
                               Interval& out) {
    if (totals.draft_routes.size() != kExperts || totals.draft_uses.size() != kExperts ||
        totals.prefill_routes.size() != kTrunkSize) {
        throw std::invalid_argument("expert counts history: one count per expert");
    }
    if (!current_.has_rounds()) {
        if (std::ranges::equal(totals.prefill_routes, current_.prefill_routes)) {
            current_.start = now;
        }
        return false;
    }
    Interval next;
    next.start = now;
    next.draft_routes.assign(totals.draft_routes.begin(), totals.draft_routes.end());
    next.draft_uses.assign(totals.draft_uses.begin(), totals.draft_uses.end());
    next.prefill_routes.assign(totals.prefill_routes.begin(), totals.prefill_routes.end());
    out     = std::exchange(current_, std::move(next));
    out.end = now;
    subtract_from(totals.draft_routes, out.draft_routes);
    subtract_from(totals.draft_uses, out.draft_uses);
    subtract_from(totals.prefill_routes, out.prefill_routes);
    return true;
}

void ExpertCountsHistory::cut(const ExpertUseTotals& totals, Clock::time_point now) {
    if (writing_.load(std::memory_order_acquire)) { return; }
    Interval interval;
    if (!take(totals, now, interval)) { return; }
    writing_.store(true, std::memory_order_relaxed);
    try {
        // The assignment joins the previous writer, which has finished.
        writer_ = std::jthread([this, record = std::move(interval)] {
            write(record);
            writing_.store(false, std::memory_order_release);
        });
    } catch (const std::system_error& error) {
        writing_.store(false, std::memory_order_relaxed);
        warn(error.what());
    }
}

void ExpertCountsHistory::finish(const ExpertUseTotals& totals, Clock::time_point now) {
    if (writer_.joinable()) { writer_.join(); }
    if (Interval interval; take(totals, now, interval)) { write(interval); }
}

std::string ExpertCountsHistory::encode(const Interval& interval) {
    std::string line = R"({"type":"expert_counts","start":)";
    line += std::to_string(unix_seconds(interval.start));
    line += R"(,"end":)" + std::to_string(unix_seconds(interval.end));
    line += R"(,"layers":)" + std::to_string(Geometry::moe_blocks);
    line += R"(,"experts":)" + std::to_string(Geometry::moe.experts);
    line += R"(,"top_k":)" + std::to_string(Geometry::moe.top_k);
    line += R"(,"bands":)";
    char separator     = '[';
    std::int32_t first = 1;
    for (std::size_t b = 0; b < interval.bands.size(); ++b) {
        const Band& band        = interval.bands[b];
        const std::int32_t last = kBandLanes[b];
        if (band.rounds != 0) {
            line += separator;
            line += R"({"lanes":[)" + std::to_string(first) + ',' + std::to_string(last);
            line += R"(],"rounds":)" + std::to_string(band.rounds);
            line += R"(,"columns":)" + std::to_string(band.columns);
            line += R"(,"mean_lanes":)" + std::to_string(static_cast<double>(band.lane_rounds) /
                                                         static_cast<double>(band.rounds));
            line += R"(,"routes":)";
            append_table(line, band.routes);
            line += R"(,"uses":)";
            append_table(line, band.uses);
            line += '}';
            separator = ',';
        }
        first = last + 1;
    }
    line += R"(],"draft_columns":)" + std::to_string(columns_of(interval.draft_routes));
    line += R"(,"draft_routes":)";
    append_table(line, interval.draft_routes);
    line += R"(,"draft_uses":)";
    append_table(line, interval.draft_uses);
    line += R"(,"prefill_tokens":)" +
            std::to_string(columns_of(std::span(interval.prefill_routes).first(kExperts)));
    line += R"(,"prefill_routes":)";
    append_table(line, interval.prefill_routes);
    line += "}\n";
    return line;
}

void ExpertCountsHistory::open() {
    // record_log::open appends to any regular file, so another kind of file is refused here.
    const std::string header = R"({"type":"session","version":)" + std::to_string(kVersion) + "}";
    std::error_code error;
    if (std::filesystem::is_regular_file(path_, error) &&
        std::filesystem::file_size(path_, error) != 0) {
        std::string first(header.size(), '\0');
        std::ifstream in(path_, std::ios::binary);
        if (!in.read(first.data(), static_cast<std::streamsize>(first.size())) || first != header) {
            throw std::runtime_error(std::string(kName) + " '" + path_.string() +
                                     "': not a history, or unreadable; it is not written");
        }
    }
    file_ = runtime::record_log::open(path_, kVersion, kName,
                                      std::numeric_limits<std::uint64_t>::max());
}

void ExpertCountsHistory::write(const Interval& interval) noexcept {
    try {
        if (!file_) { open(); }
        const std::string line = encode(interval);
        // Not through the stream, whose buffer is empty after open: what it would keep of a failed
        // write is unspecified.
        const int fd          = ::fileno(file_.get());
        std::string_view rest = line;
        while (!rest.empty()) {
            const ssize_t written = ::write(fd, rest.data(), rest.size());
            if (written < 0) {
                if (errno == EINTR) { continue; }
                throw std::system_error(errno, std::generic_category(),
                                        std::string(kName) + ": cannot write");
            }
            rest.remove_prefix(static_cast<std::size_t>(written));
        }
        if (::fdatasync(fd) != 0) {
            throw std::system_error(errno, std::generic_category(),
                                    std::string(kName) + ": cannot sync");
        }
        warned_ = false;
    } catch (const std::exception& error) {
        // Opening again ends a torn line before the next record.
        file_.reset();
        warn(error.what());
    }
}

void ExpertCountsHistory::warn(const char* what) noexcept {
    if (std::exchange(warned_, true)) { return; }
    std::clog << "warning: " << what
              << "; no counts are recorded until the file can be written, which every interval "
                 "tries again\n";
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
