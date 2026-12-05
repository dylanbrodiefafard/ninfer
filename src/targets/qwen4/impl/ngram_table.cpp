#include "targets/qwen4/impl/ngram_table.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {
namespace {

// Resident tier selection. The bigram share of the slots comes from replaying the hash over a
// 110K-token document against the Flash-Next table's scales (Qwen4 inherits it unmeasured): at
// 24 GiB any share in [0.2, 0.4] left
// 2.74-2.86 device row reads per token (8.22 without a tier), and 0 reproduced a trigram-only tier
// at 3.51 (plans/flash-next-ngram-gather.md).
constexpr std::uint64_t kBigramShareNumerator   = 3;
constexpr std::uint64_t kBigramShareDenominator = 10;
// Threshold sample: one body page in 512 (about 25K pages of the Flash-Next table, 10K of Qwen4's).
constexpr std::int64_t kSampleStridePages = 512;
// FP16 scale magnitudes (sign bit cleared) order as unsigned integers; 0x8000 admits nothing.
constexpr std::uint32_t kScaleBins = 0x8000;
constexpr std::uint32_t kAdmitNone = kScaleBins;
// The resident scan's admission classes.
constexpr std::uint8_t kBigramClass  = 0;
constexpr std::uint8_t kTrigramClass = 1;

using ScaleHistogram = std::array<std::uint64_t, kScaleBins>;

std::uint32_t scale_magnitude(const std::uint8_t* record) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, record, sizeof(bits));
    return bits & 0x7fffU;
}

// The largest magnitude t whose sampled share of the class at or above t reaches quota /
// class_rows: kAdmitNone for an empty quota, 0 for a full one or an empty sample.
std::uint32_t class_threshold(const ScaleHistogram& histogram, std::uint64_t sampled,
                              std::int64_t quota, std::int64_t class_rows) {
    if (quota == 0) { return kAdmitNone; }
    if (quota >= class_rows || sampled == 0) { return 0; }
    // cumulative / sampled >= quota / class_rows, cross-multiplied without overflow.
    const auto target            = static_cast<unsigned __int128>(quota) * sampled;
    unsigned __int128 cumulative = 0;
    for (std::uint32_t value = kScaleBins; value-- > 0;) {
        cumulative += histogram[value];
        if (cumulative * static_cast<std::uint64_t>(class_rows) >= target) { return value; }
    }
    return 0;
}

// A JSON integer representable as int64 (the checkpoint's integer type); anything else, including
// a floating-point value that would truncate, is rejected.
std::int64_t header_integer(const nlohmann::json& value, const std::string& name) {
    if (!value.is_number_integer() ||
        (value.is_number_unsigned() &&
         value.get<std::uint64_t>() >
             static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))) {
        throw std::runtime_error("ngram table: header " + name + " must be an int64 integer");
    }
    return value.get<std::int64_t>();
}

template <std::size_t N>
std::array<std::int64_t, N> header_integers(const nlohmann::json& value, const char* name) {
    if (!value.is_array() || value.size() != N) {
        throw std::runtime_error(std::string("ngram table: header ") + name + " must have " +
                                 std::to_string(N) + " entries");
    }
    std::array<std::int64_t, N> out{};
    for (std::size_t i = 0; i < N; ++i) {
        out[i] = header_integer(value[i], std::string(name) + "[" + std::to_string(i) + "]");
    }
    return out;
}

// Parses and validates the header page against a body of `body_pages` pages. Every bound is checked
// by subtraction or division against values derived from the file size, so no check can overflow.
void parse_header(const std::array<std::uint8_t, kRowStorePageBytes>& page, std::int64_t body_pages,
                  PagedRowLayout& layout, NgramHashConstants& constants) {
    try {
        const auto* text = reinterpret_cast<const char*>(page.data());
        const auto json  = nlohmann::json::parse(text, text + ::strnlen(text, page.size()));
        if (json.at("format") != "int8_row" ||
            header_integer(json.at("dim"), "dim") != kNgramRowWidth ||
            header_integer(json.at("row_bytes"), "row_bytes") != kNgramRecordBytes ||
            header_integer(json.at("rows_per_page"), "rows_per_page") != kNgramRowsPerPage ||
            header_integer(json.at("page_bytes"), "page_bytes") != kRowStorePageBytes ||
            header_integer(json.at("body_offset"), "body_offset") != kRowStorePageBytes) {
            throw std::runtime_error("ngram table: unsupported header layout");
        }
        layout = PagedRowLayout{.rows              = header_integer(json.at("rows"), "rows"),
                                .record_bytes      = kNgramRecordBytes,
                                .rows_per_page     = kNgramRowsPerPage,
                                .body_offset_bytes = kRowStorePageBytes};
        // The body holds exactly ceil(rows / kNgramRowsPerPage) pages.
        if (layout.rows < 1 || layout.body_pages() != body_pages) {
            throw std::runtime_error("ngram table: file size does not match its header");
        }
        const auto multipliers =
            header_integers<3>(json.at("layer_multipliers"), "layer_multipliers");
        for (std::size_t i = 0; i < multipliers.size(); ++i) {
            // Two's-complement reinterpretation: the hash multiplies in wrapping 64-bit arithmetic.
            constants.multipliers[i] = static_cast<std::uint64_t>(multipliers[i]);
        }
        constants.head_sizes = header_integers<kNgramHeads>(json.at("ngram_heads_vocab_sizes"),
                                                            "ngram_heads_vocab_sizes");
        constants.head_offsets =
            header_integers<kNgramHeads>(json.at("ngram_heads_offsets"), "ngram_heads_offsets");
        for (std::size_t head = 0; head < kNgramHeads; ++head) {
            const std::int64_t size   = constants.head_sizes[head];
            const std::int64_t offset = constants.head_offsets[head];
            if (size < 1 || size > layout.rows || offset < 0 || offset > layout.rows - size) {
                throw std::runtime_error("ngram table: head " + std::to_string(head) +
                                         " lies outside the table");
            }
        }
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error(std::string("ngram table: malformed header: ") + error.what());
    }
}

} // namespace

std::array<std::int64_t, kNgramHeads> ngram_row_ids(std::int32_t token, NgramHistory& history,
                                                    const NgramHashConstants& constants) {
    const std::int32_t previous = history.tokens[1];
    const std::int32_t before   = history.tokens[0];
    const std::int32_t t1       = previous == kNgramEosToken ? kNgramEosToken : previous;
    const std::int32_t t2 =
        previous == kNgramEosToken || before == kNgramEosToken ? kNgramEosToken : before;
    const auto product = [&](std::int32_t value, std::size_t which) {
        return static_cast<std::uint64_t>(value) * constants.multipliers[which];
    };
    const std::uint64_t bigram  = product(token, 0) ^ product(t1, 1);
    const std::uint64_t trigram = bigram ^ product(t2, 2);
    std::array<std::int64_t, kNgramHeads> rows{};
    for (std::int32_t head = 0; head < kNgramHeads; ++head) {
        const auto hash  = static_cast<std::int64_t>(head < kNgramHeads / 2 ? bigram : trigram);
        const auto size  = constants.head_sizes[static_cast<std::size_t>(head)];
        std::int64_t rem = hash % size;
        if (rem < 0) { rem += size; }
        rows[static_cast<std::size_t>(head)] =
            rem + constants.head_offsets[static_cast<std::size_t>(head)];
    }
    history.tokens = {previous, token};
    return rows;
}

NgramTable::OpenedFile NgramTable::open(const std::filesystem::path& path) {
    OpenedFile opened{.file = PagedRowFile(path), .layout = {}, .constants = {}};
    const std::int64_t bytes = opened.file.bytes();
    if (bytes < 2 * kRowStorePageBytes || bytes % kRowStorePageBytes != 0) {
        throw std::runtime_error(
            "ngram table: file is not a whole number of pages past the header");
    }
    parse_header(opened.file.read_first_page(), bytes / kRowStorePageBytes - 1, opened.layout,
                 opened.constants);
    return opened;
}

NgramTable::NgramTable(const Options& options) : NgramTable(open(options.path), options) {}

NgramTable::NgramTable(OpenedFile opened, const Options& options)
    : constants_(opened.constants),
      store_(std::move(opened.file), PagedRowStore::Options{.layout     = opened.layout,
                                                            .cache_rows = options.cache_rows,
                                                            .io_threads = options.io_threads}) {}

std::optional<NgramResidency> NgramTable::load_resident(std::uint64_t capacity_bytes,
                                                        const std::stop_token& stop) {
    if (store_.resident_tier_loaded()) {
        throw std::logic_error("ngram table: the resident tier is already loaded");
    }
    // Slots, then class quotas: the bigram share first, the trigrams up to their count, and any
    // remainder back to the bigrams. Every quantity is below rows < 2^32 (resident_slots()).
    const std::int64_t slots        = store_.resident_slots(capacity_bytes);
    const std::int64_t bigram_rows  = constants_.head_offsets[kNgramHeads / 2];
    const std::int64_t trigram_rows = rows() - bigram_rows;
    const auto bigram_share         = static_cast<std::int64_t>(
        static_cast<std::uint64_t>(slots) * kBigramShareNumerator / kBigramShareDenominator);
    const std::int64_t trigram_quota =
        std::min(trigram_rows, slots - std::min(bigram_rows, bigram_share));
    const std::int64_t bigram_quota = std::min(bigram_rows, slots - trigram_quota);
    const auto class_of             = [&](std::int64_t row) {
        return row < bigram_rows ? kBigramClass : kTrigramClass;
    };

    // Thresholds from the page sample, one histogram pair per sample worker.
    std::array<std::vector<ScaleHistogram>, 2> histograms{
        std::vector<ScaleHistogram>(kRowStoreScanWorkers),
        std::vector<ScaleHistogram>(kRowStoreScanWorkers)};
    std::array<std::array<std::uint64_t, kRowStoreScanWorkers>, 2> sampled{};
    store_.sample_pages(kSampleStridePages, stop, [&](std::size_t worker, const RowPages& page) {
        for (std::int64_t i = 0; i < page.rows(); ++i) {
            const std::uint8_t kind = class_of(page.first_row() + i);
            ++histograms[kind][worker][scale_magnitude(page.record(i))];
            ++sampled[kind][worker];
        }
    });
    if (stop.stop_requested()) { return std::nullopt; }
    std::array<std::uint32_t, 2> thresholds{};
    const std::array<std::int64_t, 2> quotas{bigram_quota, trigram_quota};
    const std::array<std::int64_t, 2> class_rows{bigram_rows, trigram_rows};
    for (std::size_t kind = 0; kind < 2; ++kind) {
        // Merged into the first worker's histogram, kept off the stack.
        ScaleHistogram& merged = histograms[kind][0];
        std::uint64_t count    = sampled[kind][0];
        for (std::size_t worker = 1; worker < kRowStoreScanWorkers; ++worker) {
            for (std::uint32_t value = 0; value < kScaleBins; ++value) {
                merged[value] += histograms[kind][worker][value];
            }
            count += sampled[kind][worker];
        }
        thresholds[kind] = class_threshold(merged, count, quotas[kind], class_rows[kind]);
    }

    const ResidentScan scan{
        .quotas = quotas, .classify = [&](const RowPages& pages, std::span<std::uint8_t> classes) {
            for (std::int64_t i = 0; i < pages.rows(); ++i) {
                const std::uint8_t kind = class_of(pages.first_row() + i);
                classes[static_cast<std::size_t>(i)] =
                    scale_magnitude(pages.record(i)) >= thresholds[kind] ? kind : kRowNotAdmitted;
            }
        }};
    const std::optional<std::vector<std::int64_t>> admitted = store_.load_resident(scan, stop);
    if (!admitted) { return std::nullopt; }
    return NgramResidency{.bigram_rows       = (*admitted)[kBigramClass],
                          .trigram_rows      = (*admitted)[kTrigramClass],
                          .bigram_threshold  = thresholds[kBigramClass],
                          .trigram_threshold = thresholds[kTrigramClass]};
}

void NgramTable::add_rows(const std::array<std::int64_t, kNgramHeads>& rows) {
    row_ids_.insert(row_ids_.end(), rows.begin(), rows.end());
}

void NgramTable::check_gather_size(std::size_t tokens, std::size_t out_bytes) {
    // The store gathers at most 2^32 - 1 rows at once.
    if (tokens > std::numeric_limits<std::uint32_t>::max() / kNgramHeads) {
        throw std::invalid_argument("ngram table: a gather holds at most 2^28 - 1 tokens");
    }
    if (out_bytes != tokens * static_cast<std::size_t>(kNgramTokenBytes)) {
        throw std::invalid_argument("ngram table: out must hold " +
                                    std::to_string(kNgramTokenBytes) + " bytes per token");
    }
}

void NgramTable::gather(std::span<const std::int32_t> tokens, NgramHistory& history,
                        std::span<std::uint8_t> out, RowReplay replay) {
    check_gather_size(tokens.size(), out.size());
    row_ids_.clear();
    for (const std::int32_t token : tokens) { add_rows(ngram_row_ids(token, history, constants_)); }
    store_.gather(row_ids_, out, replay);
}

void NgramTable::gather(std::span<const std::int32_t> tokens,
                        std::span<NgramHistory* const> histories, std::span<std::uint8_t> out,
                        RowReplay replay) {
    check_gather_size(tokens.size(), out.size());
    if (histories.size() != tokens.size() ||
        std::ranges::find(histories, nullptr) != histories.end()) {
        throw std::invalid_argument("ngram table: histories need one non-null history per token");
    }
    row_ids_.clear();
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        add_rows(ngram_row_ids(tokens[t], *histories[t], constants_));
    }
    store_.gather(row_ids_, out, replay);
}

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
