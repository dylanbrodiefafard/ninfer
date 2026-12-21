// Core paged row store on a geometry other than the Flash-Next n-gram table's (whose own test
// covers the store through its 162-byte records): 144-byte records, 28 per page with a padded page
// tail, a two-page header and a ranked section past the body (27 entries per page: row ids first,
// records from byte 112), as the DeepSeek Engram tier file lays them out. Gathers of row lists with
// repeats are checked byte for byte and against an independent LRU model of page reads, with both
// recency replays; a three-class resident scan spanning several scan chunks against its admission
// rule; a tier loaded from the ranked section; page sampling; and the store's argument and
// file-size checks. Set TMPDIR to an ext4 directory to run the reads truly asynchronously (O_DIRECT
// on ZFS completes inside the call).

#include "core/paged_row_store.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <unistd.h>

namespace {

using ninfer::kRowStorePageBytes;

constexpr std::int32_t kRecordBytes = 144;
constexpr std::int32_t kRowsPerPage = 28;
constexpr std::int64_t kHeaderBytes = 2 * kRowStorePageBytes;
// The ranked section past the body: more than one 16 MiB read of pages, ending mid-page.
constexpr std::int64_t kRankedEntries      = 120000;
constexpr std::int32_t kRankedPerPage      = 27;
constexpr std::int32_t kRankedRecordOffset = 112;
constexpr std::int64_t kRankedBytes =
    (kRankedEntries + kRankedPerPage - 1) / kRankedPerPage * kRowStorePageBytes;
// Two and a half resident-scan chunks of 4096 pages, so the scan takes several ordered turns.
constexpr std::int64_t kRows = 10240 * kRowsPerPage - 13;

// Record of row r: its id as 8 little-endian bytes, then byte j = (r * 13 + j) mod 251.
std::array<std::uint8_t, kRecordBytes> record_of(std::int64_t row) {
    std::array<std::uint8_t, kRecordBytes> record{};
    std::memcpy(record.data(), &row, sizeof(row));
    for (std::size_t j = sizeof(row); j < record.size(); ++j) {
        record[j] = static_cast<std::uint8_t>((row * 13 + static_cast<std::int64_t>(j)) % 251);
    }
    return record;
}

ninfer::PagedRowLayout layout() {
    return {.rows              = kRows,
            .record_bytes      = kRecordBytes,
            .rows_per_page     = kRowsPerPage,
            .body_offset_bytes = kHeaderBytes};
}

// Writes the file (page padding filled with 0xee, so a misaddressed read shows), then a ranked
// section of distinct shuffled rows on the page after the body, and removes the file when it goes
// out of scope.
struct StoreFile {
    explicit StoreFile(const std::filesystem::path& directory)
        : path(directory / ("paged_row_store_test_" + std::to_string(::getpid()) + ".bin")),
          ranked_offset(kHeaderBytes + layout().body_pages() * kRowStorePageBytes) {
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(ranked_offset + kRankedBytes),
                                        0xee);
        for (std::int64_t row = 0; row < kRows; ++row) {
            const auto record = record_of(row);
            std::memcpy(bytes.data() + kHeaderBytes + row / kRowsPerPage * kRowStorePageBytes +
                            row % kRowsPerPage * kRecordBytes,
                        record.data(), record.size());
        }
        std::vector<std::int64_t> rows(static_cast<std::size_t>(kRows));
        for (std::int64_t row = 0; row < kRows; ++row) {
            rows[static_cast<std::size_t>(row)] = row;
        }
        std::mt19937 generator(5);
        std::shuffle(rows.begin(), rows.end(), generator);
        ranked.assign(rows.begin(), rows.begin() + kRankedEntries);
        for (std::size_t i = 0; i < ranked.size(); ++i) {
            const auto record  = record_of(ranked[i]);
            const auto row     = static_cast<std::uint32_t>(ranked[i]);
            const auto j       = static_cast<std::int64_t>(i) % kRankedPerPage;
            std::uint8_t* page = bytes.data() + ranked_offset +
                                 static_cast<std::int64_t>(i) / kRankedPerPage * kRowStorePageBytes;
            std::memcpy(page + j * 4, &row, sizeof(row));
            std::memcpy(page + kRankedRecordOffset + j * kRecordBytes, record.data(),
                        record.size());
        }
        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        stream.write(reinterpret_cast<const char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
        if (!stream) { throw std::runtime_error("cannot write " + path.string()); }
    }

    ~StoreFile() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }

    StoreFile(const StoreFile&)            = delete;
    StoreFile& operator=(const StoreFile&) = delete;
    StoreFile(StoreFile&&)                 = delete;
    StoreFile& operator=(StoreFile&&)      = delete;

    std::filesystem::path path;
    std::int64_t ranked_offset;
    std::vector<std::int64_t> ranked;
};

// The documented cache contract: a gather reads each distinct page holding a non-resident row
// absent from the cache when the gather starts; afterwards each set holds its eight most recently
// used non-resident rows in list order.
class LruModel {
public:
    LruModel(std::size_t cache_rows, const ninfer::PagedRowStore& store)
        : sets_(cache_rows / ninfer::kRowStoreCacheWays), store_(store) {}

    std::uint64_t gather(std::span<const std::int64_t> rows) {
        std::set<std::int64_t> pages;
        for (const std::int64_t row : rows) {
            if (store_.resident(row)) { continue; }
            const auto& set = sets_[static_cast<std::size_t>(row) % sets_.size()];
            if (std::find(set.begin(), set.end(), row) == set.end()) {
                pages.insert(row / kRowsPerPage);
            }
        }
        for (const std::int64_t row : rows) {
            if (store_.resident(row)) { continue; }
            auto& set = sets_[static_cast<std::size_t>(row) % sets_.size()];
            set.erase(std::remove(set.begin(), set.end(), row), set.end());
            set.insert(set.begin(), row);
            if (set.size() > ninfer::kRowStoreCacheWays) { set.pop_back(); }
        }
        return pages.size();
    }

private:
    std::vector<std::vector<std::int64_t>> sets_;
    const ninfer::PagedRowStore& store_;
};

// Rows drawn from a small hot range and the whole file, so gathers repeat rows within and across
// rounds and share pages.
std::vector<std::int64_t> random_rows(std::size_t count, std::uint32_t seed) {
    std::mt19937 generator(seed);
    std::uniform_int_distribution<std::int64_t> hot(0, 4000);
    std::uniform_int_distribution<std::int64_t> any(0, kRows - 1);
    std::vector<std::int64_t> rows(count);
    for (std::size_t i = 0; i < count; ++i) {
        rows[i] = i % 2 == 0 ? hot(generator) : any(generator);
    }
    return rows;
}

int gather_round(ninfer::PagedRowStore& store, LruModel& model, std::span<const std::int64_t> rows,
                 ninfer::RowReplay replay, const std::string& label) {
    int failures = 0;
    std::vector<std::uint8_t> out(rows.size() * kRecordBytes);
    const std::uint64_t pages_before = store.pages_read();
    store.gather(rows, out, replay);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto expected = record_of(rows[i]);
        if (std::memcmp(out.data() + i * kRecordBytes, expected.data(), expected.size()) != 0) {
            std::cerr << label << ": record " << i << " (row " << rows[i] << ") differs\n";
            ++failures;
            break;
        }
    }
    const std::uint64_t expected_pages = model.gather(rows);
    if (store.pages_read() - pages_before != expected_pages) {
        std::cerr << label << ": read " << store.pages_read() - pages_before << " pages, expected "
                  << expected_pages << '\n';
        ++failures;
    }
    return failures;
}

int check_gathers(const StoreFile& file) {
    int failures = 0;
    for (const std::size_t cache_rows : {std::size_t{64}, std::size_t{8192}}) {
        ninfer::PagedRowStore store(
            ninfer::PagedRowFile(file.path),
            {.layout = layout(), .cache_rows = cache_rows, .io_threads = 4});
        LruModel model(cache_rows, store);
        const std::vector<std::int64_t> repeated = random_rows(700, 3);
        for (std::uint32_t round = 0; round < 6; ++round) {
            const auto replay =
                round % 2 == 0 ? ninfer::RowReplay::Deferred : ninfer::RowReplay::Immediate;
            const std::vector<std::int64_t> rows =
                round % 3 == 2 ? repeated : random_rows(700, round);
            failures += gather_round(store, model, rows, replay,
                                     "cache " + std::to_string(cache_rows) + " round " +
                                         std::to_string(round));
        }
        // The last row and an empty gather.
        const std::array<std::int64_t, 2> last{kRows - 1, kRows - 1};
        failures += gather_round(store, model, last, ninfer::RowReplay::Immediate, "last row");
        failures += gather_round(store, model, {}, ninfer::RowReplay::Immediate, "empty");
        bool rejected = false;
        try {
            const std::array<std::int64_t, 1> outside{kRows};
            std::vector<std::uint8_t> out(kRecordBytes);
            store.gather(outside, out, ninfer::RowReplay::Immediate);
        } catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) {
            std::cerr << "a row past the file was accepted\n";
            ++failures;
        }
    }
    return failures;
}

int check_resident_scan(const StoreFile& file) {
    int failures = 0;
    ninfer::PagedRowStore store(ninfer::PagedRowFile(file.path),
                                {.layout = layout(), .cache_rows = 256, .io_threads = 4});
    // Class row % 3 for rows not divisible by 5, read from the record so the classifier sees the
    // scanned bytes; class 1's quota runs out in the first chunk, class 0's in the third, and
    // class 2 admits nothing.
    const auto class_of = [](std::int64_t row) -> std::uint8_t {
        return row % 5 == 0 ? ninfer::kRowNotAdmitted : static_cast<std::uint8_t>(row % 3);
    };
    const std::array<std::int64_t, 3> quotas{70000, 5000, 0};
    std::mutex chunks_mutex;
    std::set<std::int64_t> chunk_starts;
    const ninfer::ResidentScan scan{
        .quotas   = quotas,
        .classify = [&](const ninfer::RowPages& pages, std::span<std::uint8_t> classes) {
            {
                const std::lock_guard lock(chunks_mutex);
                chunk_starts.insert(pages.first_row());
            }
            for (std::int64_t i = 0; i < pages.rows(); ++i) {
                std::int64_t row = 0;
                std::memcpy(&row, pages.record(i), sizeof(row));
                classes[static_cast<std::size_t>(i)] = class_of(row);
            }
        }};
    const auto admitted = store.load_resident(scan).value();
    if (chunk_starts.size() < 3) {
        std::cerr << "the resident scan covered " << chunk_starts.size() << " chunks\n";
        ++failures;
    }
    std::array<std::int64_t, 3> expected{};
    for (std::int64_t row = 0; row < kRows; ++row) {
        const std::uint8_t row_class = class_of(row);
        const bool in =
            row_class != ninfer::kRowNotAdmitted && expected[row_class] < quotas[row_class];
        if (in) { ++expected[row_class]; }
        if (store.resident(row) != in) {
            std::cerr << "row " << row << " residency differs from the admission rule\n";
            ++failures;
            break;
        }
    }
    if (!std::equal(admitted.begin(), admitted.end(), expected.begin(), expected.end())) {
        std::cerr << "the reported admissions differ from the rule\n";
        ++failures;
    }
    // Gathers mixing resident rows (served without page reads) and file rows.
    LruModel model(256, store);
    for (std::uint32_t round = 0; round < 3; ++round) {
        failures +=
            gather_round(store, model, random_rows(700, 40 + round),
                         round == 1 ? ninfer::RowReplay::Immediate : ninfer::RowReplay::Deferred,
                         "resident round " + std::to_string(round));
    }
    bool rejected = false;
    try {
        static_cast<void>(store.load_resident(scan));
    } catch (const std::logic_error&) { rejected = true; }
    if (!rejected) {
        std::cerr << "a second resident load was accepted\n";
        ++failures;
    }
    return failures;
}

int check_ranked(const StoreFile& file) {
    int failures = 0;
    ninfer::PagedRowStore store(
        ninfer::PagedRowFile(file.path),
        {.layout = layout(), .cache_rows = 256, .io_threads = 4, .measure_disk_batches = true});
    const ninfer::RankedRows ranked{.offset_bytes        = file.ranked_offset,
                                    .entries             = kRankedEntries,
                                    .entries_per_page    = kRankedPerPage,
                                    .record_offset_bytes = kRankedRecordOffset};
    bool rejected = false;
    try {
        static_cast<void>(store.load_resident_ranked(ranked, kRankedEntries + 1));
    } catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected || store.resident_tier_loaded()) {
        std::cerr << "a ranked tier longer than its section was accepted\n";
        ++failures;
    }
    // Every entry but the last 5000: the tier crosses a chunk boundary and stops mid-section.
    constexpr std::int64_t kLoaded = kRankedEntries - 5000;
    if (!store.load_resident_ranked(ranked, kLoaded)) {
        std::cerr << "the ranked tier load stopped\n";
        return failures + 1;
    }
    std::vector<bool> expected(static_cast<std::size_t>(kRows), false);
    for (std::int64_t i = 0; i < kLoaded; ++i) {
        expected[static_cast<std::size_t>(file.ranked[static_cast<std::size_t>(i)])] = true;
    }
    for (std::int64_t row = 0; row < kRows; ++row) {
        if (store.resident(row) != expected[static_cast<std::size_t>(row)]) {
            std::cerr << "row " << row << " ranked residency differs from the section\n";
            ++failures;
            break;
        }
    }
    // Resident records come from the tier, so wrong placement shows as wrong bytes.
    const std::vector<std::int64_t> hot(file.ranked.begin(), file.ranked.begin() + 700);
    LruModel model(256, store);
    failures += gather_round(store, model, hot, ninfer::RowReplay::Immediate, "ranked hot rows");
    const auto cold = file.ranked[static_cast<std::size_t>(kLoaded)];
    const std::array repeated{cold, cold};
    failures +=
        gather_round(store, model, repeated, ninfer::RowReplay::Immediate, "duplicate disk rows");
    failures +=
        gather_round(store, model, repeated, ninfer::RowReplay::Immediate, "duplicate cache hits");
    const auto disk = store.disk_read_batches();
    if (store.resident_row_accesses() != hot.size() || store.cached_row_accesses() != 2 ||
        store.disk_row_accesses() != 2 || store.pages_read() != 1 ||
        std::accumulate(disk.bins.begin(), disk.bins.end(), std::uint64_t{0}) != 1) {
        std::cerr << "lookup counters did not distinguish logical rows from coalesced disk I/O\n";
        ++failures;
    }
    failures += gather_round(store, model, random_rows(700, 77), ninfer::RowReplay::Deferred,
                             "ranked mixed rows");
    rejected = false;
    try {
        static_cast<void>(store.load_resident_ranked(ranked, 1));
    } catch (const std::logic_error&) { rejected = true; }
    if (!rejected) {
        std::cerr << "a second ranked load was accepted\n";
        ++failures;
    }
    return failures;
}

int check_sample(const StoreFile& file) {
    int failures = 0;
    ninfer::PagedRowStore store(ninfer::PagedRowFile(file.path), {.layout = layout()});
    constexpr std::int64_t kStride = 333;
    std::mutex mutex;
    std::set<std::int64_t> first_rows;
    bool records_ok = true;
    store.sample_pages(kStride, {}, [&](std::size_t worker, const ninfer::RowPages& page) {
        bool ok = worker < ninfer::kRowStoreScanWorkers;
        for (std::int64_t i = 0; i < page.rows(); ++i) {
            ok = ok && std::memcmp(page.record(i), record_of(page.first_row() + i).data(),
                                   kRecordBytes) == 0;
        }
        const std::lock_guard lock(mutex);
        first_rows.insert(page.first_row());
        records_ok = records_ok && ok;
    });
    std::set<std::int64_t> expected;
    for (std::int64_t page = 0; page < layout().body_pages(); page += kStride) {
        expected.insert(page * kRowsPerPage);
    }
    if (first_rows != expected || !records_ok) {
        std::cerr << "page sampling visited the wrong pages or records\n";
        ++failures;
    }
    return failures;
}

int check_file_size(const StoreFile& file) {
    ninfer::PagedRowLayout longer = layout();
    longer.rows += (kRankedBytes / kRowStorePageBytes + 2) * kRowsPerPage;
    bool rejected = false;
    try {
        const ninfer::PagedRowStore store(ninfer::PagedRowFile(file.path), {.layout = longer});
    } catch (const std::runtime_error&) { rejected = true; }
    if (!rejected) {
        std::cerr << "a layout longer than the file was accepted\n";
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    try {
        const StoreFile file(std::filesystem::temp_directory_path());
        int failures = check_gathers(file);
        failures += check_resident_scan(file);
        failures += check_ranked(file);
        failures += check_sample(file);
        failures += check_file_size(file);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " paged_row_store\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "paged_row_store: " << error.what() << '\n';
        return 1;
    }
}
