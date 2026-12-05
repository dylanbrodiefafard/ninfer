// Qwen4-family n-gram table over the core paged row store, compiled once per leaf (the Flash-Next
// and the Qwen4-35B-A3B record width and page geometry): exact row addressing against vectors
// produced by the study's validated reference (study/fnstudy/ngram.py), on the Flash-Next
// checkpoint's constants and on multipliers whose products wrap and set the sign bit; direct-I/O
// gathering against synthetic tables whose records encode their row, with page reads checked
// against an independent LRU model, immediate and deferred replay (including a freed caller
// buffer), and batches large enough to split across the pool; the scale-ranked resident tier
// against its admission rule; and failed reads and loads followed by reuse of the table. Set TMPDIR
// to an ext4 directory to run the reads truly asynchronously (O_DIRECT on ZFS completes inside the
// call).

#include "targets/qwen4/impl/ngram_table.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <system_error>
#include <vector>

#include <unistd.h>

// The leaf under test (NINFER_QWEN4_LEAF_NS); the hash cases pass their constants explicitly, so
// both leaves check the same vectors, and the synthetic tables follow the leaf's record geometry.
namespace fn = ninfer::targets::NINFER_QWEN4_LEAF_NS;

namespace {

constexpr fn::NgramHashConstants kCheckpointConstants{
    {23703573157769ULL, 20109073645365ULL, 8052911324071ULL},
    {0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297, 160000374,
     180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275},
    {20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081,
     20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171}};

// EOS first, an EOS mid-sequence, two consecutive EOS, the largest token id, and token 0.
constexpr std::array<std::int32_t, 14> kTokens{248044, 9707,   11, 1879,   0, 248044, 248044,
                                               151,    248319, 12, 248044, 7, 8,      9};
constexpr std::array<std::array<std::int64_t, 16>, 14> kExpectedRows{{
    {9663979, 26558231, 56120240, 74755659, 80459717, 109265651, 132697467, 151022725, 170054832,
     192967038, 200687722, 225763581, 259275737, 272983544, 297596484, 300986548},
    {16410909, 39682429, 55103279, 60931720, 87006904, 116506179, 131512017, 152932897, 169641436,
     182022480, 209277433, 237891023, 256841529, 277007269, 290665954, 300984276},
    {18158303, 36390029, 45652312, 70783524, 98191154, 114024957, 127804916, 159566246, 175132467,
     192583600, 217919476, 237199054, 259336807, 261799367, 289359313, 307699687},
    {6380558, 26411572, 56460672, 78566983, 94693008, 106742196, 124822692, 148942556, 164226950,
     190352573, 210933682, 238908951, 242182004, 265475238, 299910982, 312121804},
    {11899280, 26999030, 54577278, 65218531, 94369136, 117425429, 122015444, 148146117, 177818549,
     195090789, 208609478, 233152873, 241860531, 270575158, 286814936, 308024703},
    {16421076, 34964127, 58645314, 64737717, 85974391, 107327379, 120238726, 145766809, 164291590,
     188207263, 211464619, 238266694, 251347998, 265488680, 283771098, 316948345},
    {9663979, 26558231, 56120240, 74755659, 80459717, 109265651, 132697467, 151022725, 170054832,
     192967038, 200687722, 225763581, 259275737, 272983544, 297596484, 300986548},
    {12101806, 23705379, 43247137, 66794343, 93724372, 116832281, 122242040, 150851369, 170681863,
     196252359, 218950955, 232021704, 257683336, 264571131, 280473016, 302025818},
    {7476016, 23569574, 56028866, 74413808, 86189849, 111056583, 129239119, 141796441, 162247667,
     199002351, 200075892, 231982352, 240453329, 269885767, 293243645, 311634410},
    {12316222, 33730646, 48183168, 60611415, 89445062, 106521964, 132886381, 149437116, 170563307,
     197444899, 200016436, 222894412, 245771036, 269546310, 284337821, 319792804},
    {16375281, 32077204, 54337887, 62441661, 93973888, 118758743, 126817871, 159209732, 168428119,
     185612388, 207202419, 220673792, 249391129, 279072768, 282514216, 301328606},
    {2927653, 34980843, 54748278, 66612378, 97814964, 109013870, 126560393, 151352333, 167888935,
     182235580, 215170017, 237467519, 247510681, 278779700, 296141806, 304994522},
    {17329723, 28464492, 44031928, 69826401, 80507399, 110734489, 136075079, 156529177, 176740572,
     199715560, 201670584, 220899605, 256162416, 271784618, 290405356, 304107632},
    {49828, 31718286, 47552595, 65720705, 92722053, 115055895, 128556613, 153224292, 175994762,
     190636546, 214385437, 236525521, 243846641, 271167938, 280275043, 305810447},
}};

// Multipliers above 2^63, so t0 * m0 wraps for every token below and the signed hash takes both
// signs (sign bit of t0 * m0: 1,0,1,0,1,1); head sizes 1000003 + 2h, offsets cumulative.
constexpr fn::NgramHashConstants wrapping_constants() {
    fn::NgramHashConstants constants{
        {0x9E3779B97F4A7C15ULL, 0xC2B2AE3D27D4EB4FULL, 0x165667B19E3779F9ULL}, {}, {}};
    std::int64_t offset = 0;
    for (std::size_t head = 0; head < fn::kNgramHeads; ++head) {
        constants.head_offsets[head] = offset;
        constants.head_sizes[head]   = 1000003 + 2 * static_cast<std::int64_t>(head);
        offset += constants.head_sizes[head];
    }
    return constants;
}

constexpr std::array<std::int32_t, 6> kWrappingTokens{248319, 5, 248044, 123456, 77, 200000};
constexpr std::array<std::array<std::int64_t, 16>, 6> kWrappingRows{{
    {117289, 1676765, 2536300, 3696305, 4157177, 5919344, 6983190, 7349117, 8923638, 9942009,
     10062861, 11286442, 12612935, 13042515, 14575442, 15211860},
    {571785, 1247286, 2526060, 3407816, 4892277, 5979148, 6668141, 7958985, 8714537, 9869896,
     10839226, 11622425, 12219391, 13630051, 14854278, 15891970},
    {799806, 1553075, 2622209, 3006917, 4706933, 5721955, 6051695, 7695899, 8767908, 9275425,
     10220888, 11604201, 12425241, 13683935, 14380156, 15513835},
    {515703, 1533548, 2138661, 3330943, 4110281, 5476580, 6429723, 7969619, 8446001, 9382332,
     10147192, 11740324, 12161398, 13410184, 14486375, 15389689},
    {664045, 1727635, 2123326, 3851526, 4912615, 5306983, 6035035, 7097167, 8095002, 9284404,
     10542112, 11868342, 12263283, 13727203, 14260262, 15862736},
    {149307, 1808349, 2394229, 3906725, 4345587, 5710601, 6001509, 7218105, 8396669, 9453143,
     10727891, 11220864, 12932086, 13861481, 14009019, 15374736},
}};

template <std::size_t N>
int check_row_ids(const char* label, const std::array<std::int32_t, N>& tokens,
                  const std::array<std::array<std::int64_t, 16>, N>& expected,
                  const fn::NgramHashConstants& constants) {
    int failures = 0;
    fn::NgramHistory history;
    for (std::size_t t = 0; t < N; ++t) {
        if (fn::ngram_row_ids(tokens[t], history, constants) != expected[t]) {
            std::cerr << "ngram_row_ids " << label << " mismatch at token " << t << '\n';
            ++failures;
        }
    }
    return failures;
}

// Independent model of the documented cache contract: a gather reads each distinct page holding a
// non-resident row absent from the cache when the gather starts; afterwards each set holds its
// eight most recently used non-resident rows in logical access order (exact LRU).
class LruModel {
public:
    LruModel(std::size_t cache_rows, const fn::NgramTable& table)
        : sets_(cache_rows / ninfer::kRowStoreCacheWays), table_(table) {}

    // Pages a gather of `rows` must read: those holding a row absent from the cache.
    [[nodiscard]] std::set<std::int64_t> absent_pages(const std::vector<std::int64_t>& rows) {
        std::set<std::int64_t> pages;
        for (const std::int64_t row : rows) {
            if (table_.store().resident(row)) { continue; }
            const auto& set = set_of(row);
            if (std::find(set.begin(), set.end(), row) == set.end()) {
                pages.insert(row / fn::kNgramRowsPerPage);
            }
        }
        return pages;
    }

    std::uint64_t gather(const std::vector<std::int64_t>& rows) {
        const std::size_t pages = absent_pages(rows).size();
        for (const std::int64_t row : rows) {
            if (table_.store().resident(row)) { continue; }
            auto& set = set_of(row);
            set.erase(std::remove(set.begin(), set.end(), row), set.end());
            set.insert(set.begin(), row);
            if (set.size() > ninfer::kRowStoreCacheWays) { set.pop_back(); }
        }
        return pages;
    }

private:
    std::vector<std::int64_t>& set_of(std::int64_t row) {
        return sets_[static_cast<std::size_t>(row) % sets_.size()];
    }

    std::vector<std::vector<std::int64_t>> sets_;
    const fn::NgramTable& table_;
};

// The "scale" magnitude of row r: (r * 40503) mod 2^15. Multiplying by an odd constant permutes
// each 2^15-row block, so magnitudes stay uniform over the table, and the rows of one page spread
// over the whole range. The threshold sample reads only about twenty pages of the large table;
// with r mod 2^15 each sampled page would contribute one narrow band of consecutive magnitudes,
// too coarse an estimate for the fill tolerance at the 31-row pages of the Qwen4 leaf.
std::uint32_t synthetic_magnitude(std::int64_t row) {
    return static_cast<std::uint32_t>((row * 40503) & 0x7fff);
}

// Record of row r: FP16 bits synthetic_magnitude(r) | (r & 0x8000) as "scale" (a bijection of
// r mod 2^16), then code j = (r * 7 + j) mod 256.
std::vector<std::uint8_t> synthetic_record(std::int64_t row) {
    std::vector<std::uint8_t> record(fn::kNgramRecordBytes);
    const auto bits = static_cast<std::uint16_t>(synthetic_magnitude(row) | (row & 0x8000));
    std::memcpy(record.data(), &bits, sizeof(bits));
    for (std::int32_t j = 0; j < fn::kNgramRowWidth; ++j) {
        record[2 + static_cast<std::size_t>(j)] = static_cast<std::uint8_t>((row * 7 + j) & 0xff);
    }
    return record;
}

struct SyntheticTable {
    std::filesystem::path path;
    fn::NgramHashConstants constants;
    std::vector<std::uint8_t> bytes;
    std::int64_t rows = 0;
};

// 16 heads of head_rows + h rows (offsets cumulative), so the last page is partial.
SyntheticTable make_table(const std::filesystem::path& directory, const std::string& name,
                          std::int64_t head_rows) {
    SyntheticTable table{
        directory / ("ngram_table_test_" + name + "_" + std::to_string(::getpid()) + ".bin"),
        kCheckpointConstants,
        {},
        0};
    for (std::size_t head = 0; head < fn::kNgramHeads; ++head) {
        table.constants.head_offsets[head] = table.rows;
        table.constants.head_sizes[head]   = head_rows + static_cast<std::int64_t>(head);
        table.rows += table.constants.head_sizes[head];
    }
    const std::int64_t pages = (table.rows + fn::kNgramRowsPerPage - 1) / fn::kNgramRowsPerPage;
    const nlohmann::json header{{"format", "int8_row"},
                                {"rows", table.rows},
                                {"dim", fn::kNgramRowWidth},
                                {"row_bytes", fn::kNgramRecordBytes},
                                {"rows_per_page", fn::kNgramRowsPerPage},
                                {"page_bytes", ninfer::kRowStorePageBytes},
                                {"body_offset", ninfer::kRowStorePageBytes},
                                {"layer_multipliers", table.constants.multipliers},
                                {"ngram_heads_offsets", table.constants.head_offsets},
                                {"ngram_heads_vocab_sizes", table.constants.head_sizes}};
    table.bytes.assign(static_cast<std::size_t>(ninfer::kRowStorePageBytes * (pages + 1)), 0);
    const std::string text = header.dump();
    std::memcpy(table.bytes.data(), text.data(), text.size());
    for (std::int64_t row = 0; row < table.rows; ++row) {
        const auto record = synthetic_record(row);
        std::memcpy(table.bytes.data() + ninfer::kRowStorePageBytes +
                        (row / fn::kNgramRowsPerPage) * ninfer::kRowStorePageBytes +
                        (row % fn::kNgramRowsPerPage) * fn::kNgramRecordBytes,
                    record.data(), record.size());
    }
    return table;
}

void write_file(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    if (!stream) { throw std::runtime_error("cannot write " + path.string()); }
}

// Removes the table file when it goes out of scope.
struct TableFile {
    explicit TableFile(const SyntheticTable& table) : path(table.path) {
        write_file(path, table.bytes);
    }

    ~TableFile() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }

    TableFile(const TableFile&)            = delete;
    TableFile& operator=(const TableFile&) = delete;
    TableFile(TableFile&&)                 = delete;
    TableFile& operator=(TableFile&&)      = delete;

    std::filesystem::path path;
};

// Compares `out` with the records of `tokens` after a fresh history and returns the failures;
// appends the accessed rows to `accessed`.
int check_bytes(std::span<const std::uint8_t> out, std::span<const std::int32_t> tokens,
                const fn::NgramHashConstants& constants, std::vector<std::int64_t>& accessed,
                const std::string& label) {
    int failures = 0;
    fn::NgramHistory reference;
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        const auto ids = fn::ngram_row_ids(tokens[t], reference, constants);
        for (std::size_t head = 0; head < ids.size(); ++head) {
            accessed.push_back(ids[head]);
            const auto expected = synthetic_record(ids[head]);
            if (std::memcmp(out.data() + (t * fn::kNgramHeads + head) * fn::kNgramRecordBytes,
                            expected.data(), expected.size()) != 0) {
                std::cerr << label << ": gather mismatch at token " << t << " head " << head
                          << '\n';
                ++failures;
            }
        }
    }
    return failures;
}

// Gathers `tokens` from a fresh history and compares the bytes and the page-read count with the
// model; returns the failures.
int gather_round(fn::NgramTable& table, std::span<const std::int32_t> tokens,
                 const fn::NgramHashConstants& constants, LruModel& model, ninfer::RowReplay replay,
                 const std::string& label) {
    fn::NgramHistory history;
    std::vector<std::uint8_t> out(tokens.size() * fn::kNgramTokenBytes);
    const std::uint64_t pages_before = table.store().pages_read();
    table.gather(tokens, history, out, replay);
    std::vector<std::int64_t> accessed;
    int failures = check_bytes(out, tokens, constants, accessed, label);
    fn::NgramHistory reference;
    for (const std::int32_t token : tokens) {
        static_cast<void>(fn::ngram_row_ids(token, reference, constants));
    }
    if (history.tokens != reference.tokens) {
        std::cerr << label << ": history not advanced past the tokens\n";
        ++failures;
    }
    // pages_read() counts when the reads finish, before any deferred replay.
    const std::uint64_t expected_pages = model.gather(accessed);
    if (table.store().pages_read() - pages_before != expected_pages) {
        std::cerr << label << ": read " << table.store().pages_read() - pages_before
                  << " pages, expected " << expected_pages << '\n';
        ++failures;
    }
    return failures;
}

std::vector<std::int32_t> random_tokens(std::size_t count, std::uint32_t seed) {
    std::mt19937 generator(seed);
    std::uniform_int_distribution<std::int32_t> token(0, 248319);
    std::vector<std::int32_t> tokens(count);
    for (auto& value : tokens) { value = token(generator); }
    return tokens;
}

std::string replay_name(ninfer::RowReplay replay) {
    return replay == ninfer::RowReplay::Immediate ? "immediate" : "deferred";
}

int check_small_table(const std::filesystem::path& directory) {
    const SyntheticTable synthetic = make_table(directory, "small", 61);
    const TableFile file(synthetic);
    int failures = 0;
    // Two sets force evictions within a round; 32 sets keep some rows across rounds; 4096 rows
    // hold the whole access set, so the second round is all hits and reads nothing.
    for (const ninfer::RowReplay replay :
         {ninfer::RowReplay::Immediate, ninfer::RowReplay::Deferred}) {
        for (const std::size_t cache_rows :
             {std::size_t{16}, std::size_t{256}, std::size_t{4096}}) {
            fn::NgramTable table({.path = synthetic.path, .cache_rows = cache_rows});
            LruModel model(cache_rows, table);
            for (int round = 0; round < 3; ++round) {
                failures +=
                    gather_round(table, kTokens, synthetic.constants, model, replay,
                                 replay_name(replay) + " cache " + std::to_string(cache_rows) +
                                     " round " + std::to_string(round));
            }
        }
    }
    // A gather that fails part-way queues no replay and leaves the pool usable: warm the cache,
    // truncate the body so the next gather's misses hit both readable and missing pages, then
    // restore the file; the following rounds must match the model that never saw the failure.
    for (const ninfer::RowReplay replay :
         {ninfer::RowReplay::Immediate, ninfer::RowReplay::Deferred}) {
        const std::string label = replay_name(replay);
        fn::NgramTable table({.path = synthetic.path, .cache_rows = 256, .io_threads = 3});
        LruModel model(256, table);
        failures += gather_round(table, kTokens, synthetic.constants, model, replay,
                                 label + " before failure");
        // Different tokens make the failing gather access a different, partly cached row set.
        std::array<std::int32_t, kTokens.size()> other_tokens{};
        std::vector<std::int64_t> shifted;
        fn::NgramHistory shifted_history;
        for (std::size_t t = 0; t < kTokens.size(); ++t) {
            other_tokens[t] = (kTokens[t] * 31 + 17) % 248320;
            const auto ids =
                fn::ngram_row_ids(other_tokens[t], shifted_history, synthetic.constants);
            shifted.insert(shifted.end(), ids.begin(), ids.end());
        }
        const std::int64_t body_pages =
            static_cast<std::int64_t>(synthetic.bytes.size()) / ninfer::kRowStorePageBytes - 1;
        const std::int64_t kept_pages = body_pages / 2;
        const auto absent             = model.absent_pages(shifted);
        if (absent.empty() || *absent.begin() >= kept_pages || *absent.rbegin() < kept_pages) {
            std::cerr << "failure case does not miss pages on both sides of the truncation\n";
            ++failures;
        }
        std::filesystem::resize_file(
            synthetic.path,
            static_cast<std::uintmax_t>(ninfer::kRowStorePageBytes * (1 + kept_pages)));
        bool threw = false;
        try {
            fn::NgramHistory history;
            std::vector<std::uint8_t> out(other_tokens.size() * fn::kNgramTokenBytes);
            table.gather(other_tokens, history, out, replay);
        } catch (const std::runtime_error&) { threw = true; }
        if (!threw) {
            std::cerr << label << ": gather from a truncated file did not throw\n";
            ++failures;
        }
        write_file(synthetic.path, synthetic.bytes);
        // Page counts against the unchanged model expose any membership or recency change.
        failures += gather_round(table, kTokens, synthetic.constants, model, replay,
                                 label + " after failure");
        failures += gather_round(table, kTokens, synthetic.constants, model, replay,
                                 label + " after failure, repeated");
    }
    return failures;
}

// A large table (about 13,000 pages, four 16 MiB resident-scan chunks) whose gathers of 96 tokens
// (1536 accesses, hundreds of page requests) split across a four-thread pool, with both replay
// timings interleaved.
int check_large_table(const SyntheticTable& synthetic) {
    int failures                     = 0;
    constexpr std::size_t kCacheRows = 2048;
    fn::NgramTable table({.path = synthetic.path, .cache_rows = kCacheRows, .io_threads = 4});
    LruModel model(kCacheRows, table);
    const std::vector<std::int32_t> repeated = random_tokens(96, 7);
    for (std::uint32_t round = 0; round < 8; ++round) {
        const ninfer::RowReplay replay =
            round % 2 == 0 ? ninfer::RowReplay::Deferred : ninfer::RowReplay::Immediate;
        const std::vector<std::int32_t> tokens =
            round % 3 == 2 ? repeated : random_tokens(96, round);
        failures +=
            gather_round(table, tokens, synthetic.constants, model, replay,
                         "large " + replay_name(replay) + " round " + std::to_string(round));
        if (round == 4) { table.settle(); }
    }

    // A deferred replay must not read the caller's buffer after gather() returns: gather into a
    // heap buffer, poison and free it, then check the rows the replay inserted through hits.
    {
        auto buffer =
            std::make_unique<std::vector<std::uint8_t>>(repeated.size() * fn::kNgramTokenBytes);
        fn::NgramHistory history;
        const std::uint64_t pages_before = table.store().pages_read();
        table.gather(repeated, history, *buffer, ninfer::RowReplay::Deferred);
        std::vector<std::int64_t> accessed;
        failures += check_bytes(*buffer, repeated, synthetic.constants, accessed, "freed buffer");
        if (table.store().pages_read() - pages_before != model.gather(accessed)) {
            std::cerr << "freed buffer: page count differs from the model\n";
            ++failures;
        }
        std::fill(buffer->begin(), buffer->end(), std::uint8_t{0xab});
        buffer.reset();
        // The next gather applies the pending replay first; the one after hits its rows.
        for (int round = 0; round < 2; ++round) {
            failures += gather_round(table, repeated, synthetic.constants, model,
                                     ninfer::RowReplay::Deferred,
                                     "after freed buffer " + std::to_string(round));
        }
    }
    return failures;
}

// The documented threshold of a class, computed from the synthetic magnitudes of the rows in every
// 512th body page: the largest magnitude t whose sampled share at or above t reaches quota /
// class_rows (0x8000 for an empty quota, 0 for a full one).
std::uint32_t expected_threshold(const SyntheticTable& synthetic, bool bigram, std::int64_t quota,
                                 std::int64_t class_rows) {
    if (quota == 0) { return 0x8000; }
    if (quota >= class_rows) { return 0; }
    const std::int64_t bigrams = synthetic.constants.head_offsets[fn::kNgramHeads / 2];
    std::vector<std::uint64_t> histogram(0x8000, 0);
    std::uint64_t sampled         = 0;
    const std::int64_t body_pages = (synthetic.rows - 1) / fn::kNgramRowsPerPage + 1;
    for (std::int64_t page = 0; page < body_pages; page += 512) {
        for (std::int64_t row = page * fn::kNgramRowsPerPage;
             row < std::min(synthetic.rows, (page + 1) * fn::kNgramRowsPerPage); ++row) {
            if ((row < bigrams) == bigram) {
                ++histogram[synthetic_magnitude(row)];
                ++sampled;
            }
        }
    }
    std::uint64_t at_or_above = 0;
    for (std::uint32_t value = 0x7fff;; --value) {
        at_or_above += histogram[value];
        if (static_cast<double>(at_or_above) * static_cast<double>(class_rows) >=
            static_cast<double>(quota) * static_cast<double>(sampled)) {
            return value;
        }
        if (value == 0) { return 0; }
    }
}

// Checks the returned thresholds against expected_threshold() and the residency against the
// documented admission rule: per class, the first min(quota, candidates) rows at or above the
// threshold, in row order. With `fill_tolerance` >= 0, each class must also admit at least its
// quota minus that fraction of its rows (the synthetic magnitudes are nearly uniform).
int check_admission(const fn::NgramTable& table, const SyntheticTable& synthetic,
                    std::uint64_t capacity, const fn::NgramResidency& residency,
                    const std::string& label, double fill_tolerance = -1.0) {
    int failures     = 0;
    const auto slots = static_cast<std::int64_t>((capacity - table.store().resident_index_bytes()) /
                                                 fn::kNgramRecordBytes);
    const std::int64_t bigrams  = synthetic.constants.head_offsets[fn::kNgramHeads / 2];
    const std::int64_t trigrams = synthetic.rows - bigrams;
    const std::int64_t trigram_quota =
        std::min(trigrams, slots - std::min(bigrams, slots * 3 / 10));
    const std::int64_t bigram_quota = std::min(bigrams, slots - trigram_quota);
    const std::array<std::int64_t, 2> quotas{bigram_quota, trigram_quota};
    const std::array<std::int64_t, 2> class_rows{bigrams, trigrams};
    const std::array<std::uint32_t, 2> thresholds{residency.bigram_threshold,
                                                  residency.trigram_threshold};
    for (std::size_t kind = 0; kind < 2; ++kind) {
        const std::uint32_t expected =
            expected_threshold(synthetic, kind == 0, quotas[kind], class_rows[kind]);
        if (thresholds[kind] != expected) {
            std::cerr << label << ": class " << kind << " threshold " << thresholds[kind]
                      << ", expected " << expected << '\n';
            ++failures;
        }
    }
    std::array<std::int64_t, 2> admitted{};
    for (std::int64_t row = 0; row < synthetic.rows; ++row) {
        const std::size_t kind = row < bigrams ? 0 : 1;
        const bool expected =
            synthetic_magnitude(row) >= thresholds[kind] && admitted[kind] < quotas[kind];
        if (expected) { ++admitted[kind]; }
        if (table.store().resident(row) != expected) {
            std::cerr << label << ": row " << row << " residency differs from the rule\n";
            ++failures;
            break;
        }
    }
    if (admitted[0] != residency.bigram_rows || admitted[1] != residency.trigram_rows) {
        std::cerr << label << ": reported resident counts differ from the rule\n";
        ++failures;
    }
    for (std::size_t kind = 0; fill_tolerance >= 0.0 && kind < 2; ++kind) {
        if (static_cast<double>(admitted[kind]) <
            static_cast<double>(quotas[kind]) -
                fill_tolerance * static_cast<double>(class_rows[kind])) {
            std::cerr << label << ": class " << kind << " admitted " << admitted[kind]
                      << " of its quota " << quotas[kind] << '\n';
            ++failures;
        }
    }
    return failures;
}

int check_resident(const SyntheticTable& synthetic) {
    int failures                           = 0;
    const std::vector<std::int32_t> tokens = random_tokens(96, 11);
    {
        // The full capacity makes every row resident: correct bytes and no page read.
        fn::NgramTable table({.path = synthetic.path, .cache_rows = 64, .io_threads = 4});
        const std::uint64_t limit          = table.store().resident_capacity_limit();
        const fn::NgramResidency residency = table.load_resident(limit).value();
        failures += check_admission(table, synthetic, limit, residency, "full tier");
        if (residency.bigram_threshold != 0 || residency.trigram_threshold != 0) {
            std::cerr << "full tier: thresholds are not 0\n";
            ++failures;
        }
        if (residency.bigram_rows + residency.trigram_rows != synthetic.rows) {
            std::cerr << "full tier: not every row is resident\n";
            ++failures;
        }
        LruModel model(64, table);
        failures += gather_round(table, tokens, synthetic.constants, model,
                                 ninfer::RowReplay::Deferred, "full tier");
        bool rejected = false;
        try {
            static_cast<void>(table.load_resident(limit));
        } catch (const std::logic_error&) { rejected = true; }
        if (!rejected) {
            std::cerr << "a second resident load was accepted\n";
            ++failures;
        }
    }
    for (const std::uint64_t percent : {std::uint64_t{15}, std::uint64_t{45}, std::uint64_t{80}}) {
        // Partial tiers: resident and SSD rows mixed within pages and words.
        fn::NgramTable table({.path = synthetic.path, .cache_rows = 512, .io_threads = 4});
        const std::uint64_t index          = table.store().resident_index_bytes();
        const std::uint64_t capacity       = index + static_cast<std::uint64_t>(synthetic.rows) *
                                                         percent / 100 * fn::kNgramRecordBytes;
        const std::string label            = "tier " + std::to_string(percent) + "%";
        const fn::NgramResidency residency = table.load_resident(capacity).value();
        failures += check_admission(table, synthetic, capacity, residency, label, 0.1);
        // Selection is a function of the file and the capacity alone.
        fn::NgramTable again({.path = synthetic.path, .cache_rows = 64, .io_threads = 2});
        static_cast<void>(again.load_resident(capacity));
        for (std::int64_t row = 0; row < synthetic.rows; ++row) {
            if (again.store().resident(row) != table.store().resident(row)) {
                std::cerr << label << ": a second load selects row " << row << " differently\n";
                ++failures;
                break;
            }
        }
        LruModel model(512, table);
        for (int round = 0; round < 3; ++round) {
            failures += gather_round(
                table,
                round == 2 ? tokens : random_tokens(96, static_cast<std::uint32_t>(20 + round)),
                synthetic.constants, model,
                round == 1 ? ninfer::RowReplay::Immediate : ninfer::RowReplay::Deferred,
                label + " round " + std::to_string(round));
        }
    }
    {
        // One slot: the bigram share rounds to nothing (threshold 0x8000), one trigram row.
        fn::NgramTable table({.path = synthetic.path, .cache_rows = 64, .io_threads = 4});
        const std::uint64_t capacity = table.store().resident_index_bytes() + fn::kNgramRecordBytes;
        const fn::NgramResidency residency = table.load_resident(capacity).value();
        failures += check_admission(table, synthetic, capacity, residency, "one slot");
        if (residency.bigram_threshold != 0x8000 || residency.bigram_rows != 0 ||
            residency.trigram_rows != 1) {
            std::cerr << "one slot: expected no bigram and one trigram row\n";
            ++failures;
        }
    }
    {
        // A stop request ends the load with no tier and leaves the table usable; a later load
        // selects the same rows as an uninterrupted one.
        fn::NgramTable table({.path = synthetic.path, .cache_rows = 64, .io_threads = 4});
        std::stop_source stop;
        stop.request_stop();
        if (table.load_resident(table.store().resident_capacity_limit(), stop.get_token()) ||
            table.store().resident(0)) {
            std::cerr << "a stopped resident load loaded a tier\n";
            ++failures;
        }
        LruModel model(64, table);
        failures += gather_round(table, tokens, synthetic.constants, model,
                                 ninfer::RowReplay::Immediate, "after stopped resident load");
        const fn::NgramResidency residency =
            table.load_resident(table.store().resident_capacity_limit()).value();
        failures += check_admission(table, synthetic, table.store().resident_capacity_limit(),
                                    residency, "after stop");
    }
    {
        // Sizes outside [index + one record, limit] are rejected without loading a tier.
        fn::NgramTable table({.path = synthetic.path, .cache_rows = 64});
        const std::uint64_t index = table.store().resident_index_bytes();
        for (const std::uint64_t capacity :
             {index + fn::kNgramRecordBytes - 1, table.store().resident_capacity_limit() + 1}) {
            bool rejected = false;
            try {
                static_cast<void>(table.load_resident(capacity));
            } catch (const std::invalid_argument&) { rejected = true; }
            if (!rejected || table.store().resident(0)) {
                std::cerr << "resident capacity " << capacity << " was accepted\n";
                ++failures;
            }
        }
    }
    {
        // A load over a truncated body throws, loads no tier and leaves the table usable.
        fn::NgramTable table({.path = synthetic.path, .cache_rows = 64, .io_threads = 4});
        std::filesystem::resize_file(
            synthetic.path,
            static_cast<std::uintmax_t>(synthetic.bytes.size() / 2 / ninfer::kRowStorePageBytes *
                                        ninfer::kRowStorePageBytes));
        bool threw = false;
        try {
            static_cast<void>(table.load_resident(table.store().resident_capacity_limit()));
        } catch (const std::runtime_error&) { threw = true; }
        write_file(synthetic.path, synthetic.bytes);
        if (!threw || table.store().resident(0)) {
            std::cerr << "a resident load from a truncated file did not fail cleanly\n";
            ++failures;
        }
        LruModel model(64, table);
        failures += gather_round(table, tokens, synthetic.constants, model,
                                 ninfer::RowReplay::Immediate, "after failed resident load");
    }
    return failures;
}

int check_gather(const std::filesystem::path& directory) {
    int failures               = check_small_table(directory);
    const SyntheticTable large = make_table(directory, "large", 20400);
    const TableFile file(large);
    failures += check_large_table(large);
    failures += check_resident(large);
    return failures;
}

} // namespace

int main() {
    try {
        int failures = check_row_ids("checkpoint", kTokens, kExpectedRows, kCheckpointConstants);
        failures += check_row_ids("wrapping", kWrappingTokens, kWrappingRows, wrapping_constants());
        failures += check_gather(std::filesystem::temp_directory_path());
        std::cout << (failures == 0 ? "OK" : "FAIL") << " ngram_table, " << fn::kNgramRowWidth
                  << "-wide rows\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "ngram_table: " << error.what() << '\n';
        return 1;
    }
}
