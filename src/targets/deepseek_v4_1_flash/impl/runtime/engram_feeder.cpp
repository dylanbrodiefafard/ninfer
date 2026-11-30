#include "targets/deepseek_v4_1_flash/impl/runtime/engram_feeder.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

constexpr std::string_view kFormat      = "deepseek-v4.1-engram-iq4nl";
constexpr std::int64_t kRows            = 768'022'850;
constexpr std::int32_t kRowsPerPage     = 28;
constexpr std::int32_t kHotRowsPerPage  = 27;
constexpr std::int32_t kHotRecordOffset = 112;
constexpr std::int32_t kIoThreads       = 32;

std::int64_t header_integer(const nlohmann::json& value, const char* name) {
    if (!value.is_number_integer() ||
        (value.is_number_unsigned() &&
         value.get<std::uint64_t>() >
             static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))) {
        throw std::runtime_error(std::string("Engram tier: header ") + name +
                                 " must be an int64 integer");
    }
    return value.get<std::int64_t>();
}

struct TierHeader {
    PagedRowLayout layout;
    RankedRows hot;
};

TierHeader parse_header(const PagedRowFile& file, const std::string& binding) {
    const std::array<std::uint8_t, kRowStorePageBytes> page = file.read_first_page();
    try {
        const auto* text = reinterpret_cast<const char*>(page.data());
        const auto json  = nlohmann::json::parse(text, text + ::strnlen(text, page.size()));
        const auto& hot  = json.at("hot");
        if (json.at("format") != kFormat || header_integer(json.at("version"), "version") != 1 ||
            json.at("row_codec") != "IQ4_NL" ||
            header_integer(json.at("row_bytes"), "row_bytes") != ops::kEngramRowBytes ||
            header_integer(json.at("rows"), "rows") != kRows ||
            header_integer(json.at("page_bytes"), "page_bytes") != kRowStorePageBytes ||
            header_integer(json.at("rows_per_page"), "rows_per_page") != kRowsPerPage ||
            header_integer(json.at("pages_offset"), "pages_offset") != kRowStorePageBytes ||
            header_integer(hot.at("rows_per_page"), "hot.rows_per_page") != kHotRowsPerPage ||
            header_integer(hot.at("row_offset"), "hot.row_offset") != kHotRecordOffset) {
            throw std::runtime_error("unsupported header layout");
        }
        if (json.at("artifact_binding") != binding) {
            throw std::runtime_error("artifact_binding " +
                                     json.at("artifact_binding").get<std::string>() +
                                     " does not match the artifact's " + binding);
        }
        TierHeader header{
            .layout = PagedRowLayout{.rows              = kRows,
                                     .record_bytes      = ops::kEngramRowBytes,
                                     .rows_per_page     = kRowsPerPage,
                                     .body_offset_bytes = kRowStorePageBytes},
            .hot    = RankedRows{.offset_bytes        = header_integer(hot.at("offset"), "hot.offset"),
                                 .entries             = header_integer(hot.at("rows"), "hot.rows"),
                                 .entries_per_page    = kHotRowsPerPage,
                                 .record_offset_bytes = kHotRecordOffset},
        };
        if (header_integer(json.at("pages"), "pages") != header.layout.body_pages()) {
            throw std::runtime_error("page count differs from the row count");
        }
        const std::int64_t hot_pages = header_integer(hot.at("pages"), "hot.pages");
        if (header.hot.entries < 0 || hot_pages < 0 ||
            header.hot.entries > hot_pages * kHotRowsPerPage) {
            throw std::runtime_error("hot-row section entries exceed its pages");
        }
        return header;
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error(std::string("malformed header: ") + error.what());
    }
}

} // namespace

EngramFeeder::EngramFeeder(const std::filesystem::path& tier, const std::string& binding,
                           const EngramHash& hash, std::uint64_t ram_capacity_bytes,
                           std::int32_t max_tokens)
    : hash_(hash), max_tokens_(max_tokens),
      staging_(static_cast<std::size_t>(kEngramLayers) * static_cast<std::size_t>(max_tokens) *
               kEngramColumnBytes) {
    if (max_tokens <= 0) {
        throw std::invalid_argument("Engram feeder: max_tokens must be positive");
    }
    PagedRowFile file(tier);
    TierHeader header{};
    try {
        header = parse_header(file, binding);
    } catch (const std::runtime_error& error) {
        throw std::runtime_error("Engram tier " + file.name() + ": " + error.what());
    }
    store_ = std::make_unique<PagedRowStore>(
        std::move(file), PagedRowStore::Options{.layout = header.layout, .io_threads = kIoThreads});
    if (ram_capacity_bytes > 0 && header.hot.entries > 0) {
        resident_rows_ = std::min(store_->resident_slots(ram_capacity_bytes), header.hot.entries);
        if (!store_->load_resident_ranked(header.hot, resident_rows_)) {
            throw std::logic_error("Engram feeder: the resident load stopped without a request");
        }
    }
    rows_.resize(static_cast<std::size_t>(kEngramLayers) * kEngramColumns *
                 static_cast<std::size_t>(max_tokens));
}

void EngramFeeder::gather(std::span<const Segment> segments) {
    std::int64_t t = 0;
    for (const Segment& segment : segments) {
        t += static_cast<std::int64_t>(segment.tokens.size());
    }
    if (t < 1 || t > max_tokens_) {
        throw std::invalid_argument("Engram feeder: 1 to max_tokens columns per gather");
    }
    const auto per_layer = static_cast<std::size_t>(t) * kEngramColumns;
    const std::span<std::int64_t> rows(rows_.data(), kEngramLayers * per_layer);
    std::size_t first = 0;
    for (const Segment& segment : segments) {
        const std::size_t count = segment.tokens.size() * kEngramColumns;
        hash_.rows(segment.history, segment.tokens,
                   {rows.subspan(first, count), rows.subspan(per_layer + first, count)});
        first += count;
    }
    staged_bytes_ = rows.size() * ops::kEngramRowBytes;
    store_->gather(rows, {static_cast<std::uint8_t*>(staging_.data()), staged_bytes_},
                   RowReplay::Immediate);
}

} // namespace ninfer::targets::deepseek_v4_1_flash
