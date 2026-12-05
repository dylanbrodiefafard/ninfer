#include "targets/qwen4/impl/ngram_table.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {
namespace {

std::runtime_error io_error(const std::string& what) {
    return std::runtime_error("ngram table: " + what + ": " + std::strerror(errno));
}

// Reads exactly `bytes` (a multiple of 4 KiB) at byte offset `offset` into `buffer` (4
// KiB-aligned).
void read_exact(int fd, std::uint8_t* buffer, std::size_t bytes, std::int64_t offset) {
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, buffer + done, bytes - done,
                                  static_cast<off_t>(offset + static_cast<std::int64_t>(done)));
        if (n < 0 && errno == EINTR) { continue; }
        if (n < 0) {
            throw io_error("pread at " + std::to_string(offset + static_cast<std::int64_t>(done)));
        }
        if (n == 0) {
            throw std::runtime_error("ngram table: unexpected end of file reading at " +
                                     std::to_string(offset + static_cast<std::int64_t>(done)));
        }
        done += static_cast<std::size_t>(n);
    }
}

void read_page(int fd, std::uint8_t* buffer, std::int64_t offset) {
    read_exact(fd, buffer, kNgramPageBytes, offset);
}

// Resident tier selection. The bigram share of the slots comes from replaying the hash over a
// 110K-token document against the table's scales: at 24 GiB any share in [0.2, 0.4] left
// 2.74-2.86 device row reads per token (8.22 without a tier), and 0 reproduced a trigram-only tier
// at 3.51 (plans/flash-next-ngram-gather.md).
constexpr std::uint64_t kBigramShareNumerator   = 3;
constexpr std::uint64_t kBigramShareDenominator = 10;
// Threshold sample: one body page in 512 (about 25K pages, 625K rows of the real table).
constexpr std::int64_t kSampleStridePages = 512;
// Scan chunk: 4096 pages (16 MiB, 102,400 rows), so every chunk but the last covers whole 64-row
// words and its thread alone writes their residency bits and ranks.
constexpr std::int64_t kScanChunkPages = 4096;
static_assert(kScanChunkPages * kNgramRowsPerPage % 64 == 0);
constexpr std::size_t kScanThreads = 8;
// FP16 scale magnitudes (sign bit cleared) order as unsigned integers; 0x8000 admits nothing.
constexpr std::uint32_t kScaleBins   = 0x8000;
constexpr std::uint32_t kAdmitNone   = kScaleBins;
constexpr std::size_t kHugePageBytes = std::size_t{2} << 20;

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

struct Header {
    std::int64_t rows = 0;
    NgramHashConstants constants;
};

// Parses and validates the header page against a body of `body_pages` pages. Every bound is checked
// by subtraction or division against values derived from the file size, so no check can overflow.
Header parse_header(const std::uint8_t* page, std::int64_t body_pages) {
    try {
        const auto* text = reinterpret_cast<const char*>(page);
        const auto json  = nlohmann::json::parse(text, text + ::strnlen(text, kNgramPageBytes));
        if (json.at("format") != "int8_row" ||
            header_integer(json.at("dim"), "dim") != kNgramRowWidth ||
            header_integer(json.at("row_bytes"), "row_bytes") != kNgramRecordBytes ||
            header_integer(json.at("rows_per_page"), "rows_per_page") != kNgramRowsPerPage ||
            header_integer(json.at("page_bytes"), "page_bytes") != kNgramPageBytes ||
            header_integer(json.at("body_offset"), "body_offset") != kNgramPageBytes) {
            throw std::runtime_error("ngram table: unsupported header layout");
        }
        Header header;
        header.rows = header_integer(json.at("rows"), "rows");
        // The body holds exactly ceil(rows / 25) pages.
        if (header.rows < 1 || (header.rows - 1) / kNgramRowsPerPage + 1 != body_pages) {
            throw std::runtime_error("ngram table: file size does not match its header");
        }
        const auto multipliers =
            header_integers<3>(json.at("layer_multipliers"), "layer_multipliers");
        for (std::size_t i = 0; i < multipliers.size(); ++i) {
            // Two's-complement reinterpretation: the hash multiplies in wrapping 64-bit arithmetic.
            header.constants.multipliers[i] = static_cast<std::uint64_t>(multipliers[i]);
        }
        header.constants.head_sizes = header_integers<kNgramHeads>(
            json.at("ngram_heads_vocab_sizes"), "ngram_heads_vocab_sizes");
        header.constants.head_offsets =
            header_integers<kNgramHeads>(json.at("ngram_heads_offsets"), "ngram_heads_offsets");
        for (std::size_t head = 0; head < kNgramHeads; ++head) {
            const std::int64_t size   = header.constants.head_sizes[head];
            const std::int64_t offset = header.constants.head_offsets[head];
            if (size < 1 || size > header.rows || offset < 0 || offset > header.rows - size) {
                throw std::runtime_error("ngram table: head " + std::to_string(head) +
                                         " lies outside the table");
            }
        }
        return header;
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

NgramTable::FileDescriptor::FileDescriptor(const std::filesystem::path& path)
    : fd_(::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC)) {
    if (fd_ < 0) { throw io_error("open " + path.string()); }
}

NgramTable::FileDescriptor::~FileDescriptor() { ::close(fd_); }

void NgramTable::AlignedFree::operator()(std::uint8_t* pointer) const noexcept {
    std::free(pointer);
}

NgramTable::AnonymousRegion::AnonymousRegion(std::size_t bytes) {
    if (bytes == 0 || bytes > std::numeric_limits<std::size_t>::max() - kHugePageBytes) {
        throw std::invalid_argument("ngram table: invalid resident region size");
    }
    mapped_  = bytes + kHugePageBytes;
    mapping_ = ::mmap(nullptr, mapped_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping_ == MAP_FAILED) {
        mapping_ = nullptr;
        throw io_error("map " + std::to_string(bytes) + " resident bytes");
    }
    const auto address = reinterpret_cast<std::uintptr_t>(mapping_);
    // NOLINTNEXTLINE(performance-no-int-to-ptr): aligning inside the mapping just created.
    data_ = reinterpret_cast<std::uint8_t*>((address + kHugePageBytes - 1) & ~(kHugePageBytes - 1));
    // Huge pages only spare TLB misses, so a kernel without transparent huge pages (EINVAL) keeps
    // the region on base pages.
    if (::madvise(data_, bytes, MADV_HUGEPAGE) != 0 && errno != EINVAL) {
        const int error = errno;
        ::munmap(mapping_, mapped_);
        mapping_ = nullptr;
        errno    = error;
        throw io_error("madvise MADV_HUGEPAGE");
    }
}

NgramTable::AnonymousRegion::~AnonymousRegion() {
    if (mapping_ != nullptr) { ::munmap(mapping_, mapped_); }
}

NgramTable::AnonymousRegion::AnonymousRegion(AnonymousRegion&& other) noexcept
    : mapping_(std::exchange(other.mapping_, nullptr)), mapped_(std::exchange(other.mapped_, 0)),
      data_(std::exchange(other.data_, nullptr)) {}

NgramTable::AnonymousRegion&
NgramTable::AnonymousRegion::operator=(AnonymousRegion&& other) noexcept {
    if (this != &other) {
        if (mapping_ != nullptr) { ::munmap(mapping_, mapped_); }
        mapping_ = std::exchange(other.mapping_, nullptr);
        mapped_  = std::exchange(other.mapped_, 0);
        data_    = std::exchange(other.data_, nullptr);
    }
    return *this;
}

NgramTable::NgramTable(const Options& options) : file_(options.path) {
    if (options.io_threads < 1 || options.cache_rows < kNgramCacheWays) {
        throw std::invalid_argument("ngram table: io_threads >= 1 and cache_rows >= 8 required");
    }
    const auto threads = static_cast<std::size_t>(options.io_threads);
    // One page per I/O thread and one, last, for the calling thread.
    void* buffers = std::aligned_alloc(kNgramPageBytes, (threads + 1) * kNgramPageBytes);
    if (buffers == nullptr) { throw std::bad_alloc(); }
    worker_pages_.reset(static_cast<std::uint8_t*>(buffers));

    struct stat status{};
    if (::fstat(file_.get(), &status) != 0) { throw io_error("fstat"); }
    if (status.st_size < 2 * kNgramPageBytes || status.st_size % kNgramPageBytes != 0) {
        throw std::runtime_error(
            "ngram table: file is not a whole number of pages past the header");
    }
    read_page(file_.get(), worker_pages_.get(), 0);
    Header header = parse_header(worker_pages_.get(), status.st_size / kNgramPageBytes - 1);
    rows_         = header.rows;
    constants_    = header.constants;

    cache_sets_ = options.cache_rows / kNgramCacheWays;
    cache_ways_.resize(cache_sets_ * kNgramCacheWays);
    cache_records_.resize(cache_sets_ * kNgramCacheWays * kNgramRecordBytes);

    io_threads_.reserve(threads);
    try {
        for (std::size_t i = 0; i < threads; ++i) {
            std::uint8_t* page = worker_pages_.get() + i * kNgramPageBytes;
            io_threads_.emplace_back([this, page] { io_loop(page); });
        }
    } catch (...) {
        stop_workers();
        throw;
    }
}

NgramTable::~NgramTable() { stop_workers(); }

void NgramTable::stop_workers() noexcept {
    stopping_.store(true, std::memory_order_release);
    wake_.fetch_add(1, std::memory_order_release);
    wake_.notify_all();
    for (auto& thread : io_threads_) { thread.join(); }
}

std::uint64_t NgramTable::resident_index_bytes() const noexcept {
    const auto words = static_cast<std::uint64_t>((rows_ + 63) / 64);
    return words * (sizeof(std::uint64_t) + sizeof(std::uint32_t));
}

std::uint64_t NgramTable::resident_capacity_limit() const noexcept {
    return static_cast<std::uint64_t>(rows_) * kNgramRecordBytes + resident_index_bytes();
}

bool NgramTable::resident(std::int64_t row) const noexcept {
    if (resident_bits_.empty()) { return false; }
    const auto word = static_cast<std::size_t>(row) / 64;
    return (resident_bits_[word] >> (static_cast<std::uint64_t>(row) % 64) & 1U) != 0;
}

const std::uint8_t* NgramTable::resident_record(std::int64_t row) const noexcept {
    const auto word           = static_cast<std::size_t>(row) / 64;
    const std::uint64_t below = (std::uint64_t{1} << (static_cast<std::uint64_t>(row) % 64)) - 1;
    const auto slot = static_cast<std::size_t>(resident_ranks_[word]) +
                      static_cast<std::size_t>(std::popcount(resident_bits_[word] & below));
    return resident_records_.data() + slot * kNgramRecordBytes;
}

std::optional<NgramResidency> NgramTable::load_resident(std::uint64_t capacity_bytes,
                                                        const std::stop_token& stop) {
    if (!resident_bits_.empty()) {
        throw std::logic_error("ngram table: the resident tier is already loaded");
    }
    const std::uint64_t index_bytes = resident_index_bytes();
    if (capacity_bytes < index_bytes + kNgramRecordBytes ||
        capacity_bytes > resident_capacity_limit()) {
        throw std::invalid_argument(
            "ngram table: resident capacity of " + std::to_string(capacity_bytes) +
            " bytes is outside [" + std::to_string(index_bytes + kNgramRecordBytes) + ", " +
            std::to_string(resident_capacity_limit()) + "] (one record to every row resident)");
    }
    if (rows_ > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("ngram table: a resident tier needs at most 2^32 - 1 rows");
    }
    settle();
    // Slots, then class quotas: the bigram share first, the trigrams up to their count, and any
    // remainder back to the bigrams. Every quantity is below rows_ < 2^32.
    const auto slots =
        static_cast<std::int64_t>((capacity_bytes - index_bytes) / kNgramRecordBytes);
    const std::int64_t bigram_rows  = constants_.head_offsets[kNgramHeads / 2];
    const std::int64_t trigram_rows = rows_ - bigram_rows;
    const auto bigram_share         = static_cast<std::int64_t>(
        static_cast<std::uint64_t>(slots) * kBigramShareNumerator / kBigramShareDenominator);
    const std::int64_t trigram_quota =
        std::min(trigram_rows, slots - std::min(bigram_rows, bigram_share));
    const std::int64_t bigram_quota = std::min(bigram_rows, slots - trigram_quota);

    const std::int64_t body_pages = (rows_ - 1) / kNgramRowsPerPage + 1;
    const auto rows_in_page       = [&](std::int64_t page) {
        return std::min<std::int64_t>(kNgramRowsPerPage, rows_ - page * kNgramRowsPerPage);
    };

    // Thresholds from the page sample, read by the scan threads in parallel.
    const std::int64_t sample_pages = (body_pages - 1) / kSampleStridePages + 1;
    std::array<std::vector<ScaleHistogram>, 2> histograms{
        std::vector<ScaleHistogram>(kScanThreads), std::vector<ScaleHistogram>(kScanThreads)};
    std::array<std::array<std::uint64_t, kScanThreads>, 2> sampled{};
    std::array<std::exception_ptr, kScanThreads> failures{};
    const std::size_t chunk_bytes = static_cast<std::size_t>(kScanChunkPages) * kNgramPageBytes;
    std::vector<std::unique_ptr<std::uint8_t, AlignedFree>> buffers;
    for (std::size_t t = 0; t < kScanThreads; ++t) {
        void* buffer = std::aligned_alloc(kNgramPageBytes, chunk_bytes);
        if (buffer == nullptr) { throw std::bad_alloc(); }
        buffers.emplace_back(static_cast<std::uint8_t*>(buffer));
    }
    const auto run_threads = [&](const auto& body) {
        {
            std::vector<std::jthread> threads;
            threads.reserve(kScanThreads);
            for (std::size_t t = 0; t < kScanThreads; ++t) {
                threads.emplace_back([&, t] {
                    try {
                        body(t);
                    } catch (...) { failures[t] = std::current_exception(); }
                });
            }
        }
        for (const auto& failure : failures) {
            if (failure) { std::rethrow_exception(failure); }
        }
    };
    run_threads([&](std::size_t t) {
        std::uint8_t* page = buffers[t].get();
        for (auto k = static_cast<std::int64_t>(t); k < sample_pages && !stop.stop_requested();
             k += static_cast<std::int64_t>(kScanThreads)) {
            const std::int64_t body_page = k * kSampleStridePages;
            read_page(file_.get(), page, kNgramPageBytes + body_page * kNgramPageBytes);
            for (std::int64_t slot = 0; slot < rows_in_page(body_page); ++slot) {
                const std::size_t kind = body_page * kNgramRowsPerPage + slot < bigram_rows ? 0 : 1;
                ++histograms[kind][t][scale_magnitude(page + slot * kNgramRecordBytes)];
                ++sampled[kind][t];
            }
        }
    });
    if (stop.stop_requested()) { return std::nullopt; }
    std::array<std::uint32_t, 2> thresholds{};
    const std::array<std::int64_t, 2> quotas{bigram_quota, trigram_quota};
    const std::array<std::int64_t, 2> class_rows{bigram_rows, trigram_rows};
    for (std::size_t kind = 0; kind < 2; ++kind) {
        // Merged into the first thread's histogram, kept off the stack.
        ScaleHistogram& merged = histograms[kind][0];
        std::uint64_t count    = sampled[kind][0];
        for (std::size_t t = 1; t < kScanThreads; ++t) {
            for (std::uint32_t value = 0; value < kScaleBins; ++value) {
                merged[value] += histograms[kind][t][value];
            }
            count += sampled[kind][t];
        }
        thresholds[kind] = class_threshold(merged, count, quotas[kind], class_rows[kind]);
    }

    // The scan: each thread reads a chunk and counts its candidates; chunks then take their
    // admissions and slot base strictly in chunk order (the turn), and copy in parallel.
    const auto words = static_cast<std::size_t>((rows_ + 63) / 64);
    std::vector<std::uint64_t> bits(words, 0);
    std::vector<std::uint32_t> ranks(words, 0);
    AnonymousRegion records(static_cast<std::size_t>(bigram_quota + trigram_quota) *
                            kNgramRecordBytes);
    const std::int64_t chunks = (body_pages - 1) / kScanChunkPages + 1;
    std::atomic<std::int64_t> next_chunk{0};
    std::atomic<std::int64_t> turn{0};
    std::atomic<bool> failed{false};
    // Owned by the thread holding the turn.
    std::array<std::int64_t, 2> remaining = quotas;
    std::int64_t next_slot                = 0;
    const auto kind_of = [&](std::int64_t row) -> std::size_t { return row < bigram_rows ? 0 : 1; };
    run_threads([&](std::size_t t) {
        std::uint8_t* buffer = buffers[t].get();
        std::exception_ptr error;
        for (;;) {
            const std::int64_t chunk = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (chunk >= chunks) { break; }
            const std::int64_t first_page = chunk * kScanChunkPages;
            const std::int64_t pages      = std::min(kScanChunkPages, body_pages - first_page);
            const std::int64_t first_row  = first_page * kNgramRowsPerPage;
            const std::int64_t end_row    = std::min(rows_, first_row + pages * kNgramRowsPerPage);
            const auto record             = [&](std::int64_t row) {
                return buffer + (row - first_row) / kNgramRowsPerPage * kNgramPageBytes +
                       (row - first_row) % kNgramRowsPerPage * kNgramRecordBytes;
            };
            std::array<std::int64_t, 2> candidates{};
            // A stop request reads nothing more; each chunk still takes its turn.
            bool readable = !failed.load(std::memory_order_relaxed) && !stop.stop_requested();
            if (readable) {
                try {
                    read_exact(file_.get(), buffer,
                               static_cast<std::size_t>(pages) * kNgramPageBytes,
                               kNgramPageBytes + first_page * kNgramPageBytes);
                    for (std::int64_t row = first_row; row < end_row; ++row) {
                        const std::size_t kind = kind_of(row);
                        candidates[kind] +=
                            scale_magnitude(record(row)) >= thresholds[kind] ? 1 : 0;
                    }
                } catch (...) {
                    if (!error) { error = std::current_exception(); }
                    failed.store(true, std::memory_order_relaxed);
                    readable = false;
                }
            }
            // Every chunk takes its turn, admitting nothing after a failure, so no thread waits
            // forever on a chunk whose read failed.
            for (std::int64_t current = turn.load(std::memory_order_acquire); current != chunk;
                 current              = turn.load(std::memory_order_acquire)) {
                turn.wait(current, std::memory_order_acquire);
            }
            std::array<std::int64_t, 2> admitted{};
            for (std::size_t kind = 0; kind < 2 && readable; ++kind) {
                admitted[kind] = std::min(candidates[kind], remaining[kind]);
                remaining[kind] -= admitted[kind];
            }
            std::int64_t slot = next_slot;
            next_slot += admitted[0] + admitted[1];
            turn.store(chunk + 1, std::memory_order_release);
            turn.notify_all();
            if (!readable) { continue; }
            std::array<std::int64_t, 2> taken{};
            for (std::int64_t row = first_row; row < end_row; ++row) {
                const auto word = static_cast<std::size_t>(row) / 64;
                if (row % 64 == 0) { ranks[word] = static_cast<std::uint32_t>(slot); }
                const std::size_t kind = kind_of(row);
                if (taken[kind] == admitted[kind] ||
                    scale_magnitude(record(row)) < thresholds[kind]) {
                    continue;
                }
                bits[word] |= std::uint64_t{1} << (static_cast<std::uint64_t>(row) % 64);
                std::memcpy(records.data() + static_cast<std::size_t>(slot) * kNgramRecordBytes,
                            record(row), kNgramRecordBytes);
                ++taken[kind];
                ++slot;
            }
        }
        if (error) { std::rethrow_exception(error); }
    });
    if (stop.stop_requested()) { return std::nullopt; }
    resident_bits_    = std::move(bits);
    resident_ranks_   = std::move(ranks);
    resident_records_ = std::move(records);
    return NgramResidency{.bigram_rows       = bigram_quota - remaining[0],
                          .trigram_rows      = trigram_quota - remaining[1],
                          .bigram_threshold  = thresholds[0],
                          .trigram_threshold = thresholds[1]};
}

const std::uint8_t* NgramTable::cache_lookup(std::int64_t row) const {
    const std::size_t first = static_cast<std::size_t>(row) % cache_sets_ * kNgramCacheWays;
    for (std::size_t way = first; way < first + kNgramCacheWays; ++way) {
        if (cache_ways_[way].row == row) { return cache_records_.data() + way * kNgramRecordBytes; }
    }
    return nullptr;
}

void NgramTable::cache_touch(std::int64_t row, const std::uint8_t* record) {
    const std::size_t first = static_cast<std::size_t>(row) % cache_sets_ * kNgramCacheWays;
    std::size_t victim      = first;
    for (std::size_t way = first; way < first + kNgramCacheWays; ++way) {
        if (cache_ways_[way].row == row) {
            cache_ways_[way].last_use = ++use_clock_;
            return;
        }
        // Empty ways have last_use 0 and are filled first.
        if (cache_ways_[way].last_use < cache_ways_[victim].last_use) { victim = way; }
    }
    cache_ways_[victim] = {row, ++use_clock_};
    std::memcpy(cache_records_.data() + victim * kNgramRecordBytes, record, kNgramRecordBytes);
}

void NgramTable::io_loop(std::uint8_t* page) {
    std::uint32_t seen = 0;
    for (;;) {
        wake_.wait(seen, std::memory_order_acquire);
        seen = wake_.load(std::memory_order_acquire);
        if (stopping_.load(std::memory_order_acquire)) { return; }
        drain_requests(page);
    }
}

void NgramTable::drain_requests(std::uint8_t* page) {
    std::uint64_t word = claim_.load(std::memory_order_acquire);
    for (;;) {
        const std::uint64_t requests = word >> 32;
        const std::uint64_t request  = word & 0xffffffffU;
        if (request >= requests) { return; }
        // Success acquires the batch that published this word (see claim_).
        if (!claim_.compare_exchange_weak(word, word + 1, std::memory_order_acq_rel,
                                          std::memory_order_acquire)) {
            continue;
        }
        try {
            const std::size_t begin = page_starts_[request];
            read_page(file_.get(), page, kNgramPageBytes + misses_[begin].page * kNgramPageBytes);
            for (std::size_t i = begin; i < page_starts_[request + 1]; ++i) {
                std::memcpy(pending_out_ + misses_[i].offset,
                            page + static_cast<std::size_t>(misses_[i].slot) * kNgramRecordBytes,
                            kNgramRecordBytes);
            }
        } catch (...) {
            const std::lock_guard lock(failure_mutex_);
            if (!failure_) { failure_ = std::current_exception(); }
        }
        // Release publishes the copied records to the calling thread's acquiring wait.
        if (finished_requests_.fetch_add(1, std::memory_order_acq_rel) + 1 == requests) {
            finished_requests_.notify_one();
        }
        word = claim_.load(std::memory_order_acquire);
    }
}

void NgramTable::read_pages(std::uint8_t* out) {
    const std::size_t requests = page_starts_.size() - 1;
    pending_out_               = out;
    finished_requests_.store(0, std::memory_order_relaxed);
    {
        const std::lock_guard lock(failure_mutex_);
        failure_ = nullptr;
    }
    claim_.store(static_cast<std::uint64_t>(requests) << 32, std::memory_order_release);
    wake_.fetch_add(1, std::memory_order_release);
    // The calling thread reads too, so requests - 1 sleepers suffice.
    if (requests - 1 >= io_threads_.size()) {
        wake_.notify_all();
    } else {
        for (std::size_t i = 0; i + 1 < requests; ++i) { wake_.notify_one(); }
    }
    drain_requests(worker_pages_.get() + io_threads_.size() * kNgramPageBytes);
    for (std::uint32_t finished         = finished_requests_.load(std::memory_order_acquire);
         finished != requests; finished = finished_requests_.load(std::memory_order_acquire)) {
        finished_requests_.wait(finished, std::memory_order_acquire);
    }
    pages_read_.fetch_add(requests, std::memory_order_relaxed);
    std::exception_ptr failure;
    {
        const std::lock_guard lock(failure_mutex_);
        failure = std::exchange(failure_, nullptr);
    }
    if (failure) { std::rethrow_exception(failure); }
}

void NgramTable::add_accesses(std::size_t t, const std::array<std::int64_t, kNgramHeads>& rows) {
    for (std::size_t head = 0; head < rows.size(); ++head) {
        const std::size_t offset =
            (t * kNgramHeads + head) * static_cast<std::size_t>(kNgramRecordBytes);
        accesses_.push_back({rows[head], offset, resident(rows[head])});
    }
}

void NgramTable::check_gather_size(std::size_t tokens, std::size_t out_bytes) {
    // A batch claim word holds the request count in 32 bits; every access is at most one request.
    if (tokens > std::numeric_limits<std::uint32_t>::max() / kNgramHeads) {
        throw std::invalid_argument("ngram table: a gather holds at most 2^28 - 1 tokens");
    }
    if (out_bytes != tokens * static_cast<std::size_t>(kNgramTokenBytes)) {
        throw std::invalid_argument("ngram table: out must hold 2592 bytes per token");
    }
}

void NgramTable::gather(std::span<const std::int32_t> tokens, NgramHistory& history,
                        std::span<std::uint8_t> out, NgramReplay replay) {
    check_gather_size(tokens.size(), out.size());
    settle();
    accesses_.clear();
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        add_accesses(t, ngram_row_ids(tokens[t], history, constants_));
    }
    fetch(out, replay);
}

void NgramTable::gather(std::span<const std::int32_t> tokens,
                        std::span<NgramHistory* const> histories, std::span<std::uint8_t> out,
                        NgramReplay replay) {
    check_gather_size(tokens.size(), out.size());
    if (histories.size() != tokens.size() ||
        std::ranges::find(histories, nullptr) != histories.end()) {
        throw std::invalid_argument("ngram table: histories need one non-null history per token");
    }
    settle();
    accesses_.clear();
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        add_accesses(t, ngram_row_ids(tokens[t], *histories[t], constants_));
    }
    fetch(out, replay);
}

void NgramTable::fetch(std::span<std::uint8_t> out, NgramReplay replay) {
    // Every lookup address follows from the row alone, so the first pass prefetches the
    // residency words, ranks and cache sets of all accesses before any of them is resolved.
    for (const Access& access : accesses_) {
        const auto row = static_cast<std::size_t>(access.row);
        if (access.resident) {
            __builtin_prefetch(&resident_ranks_[row / 64]);
        } else {
            const std::size_t first = row % cache_sets_ * kNgramCacheWays;
            __builtin_prefetch(&cache_ways_[first]);
            __builtin_prefetch(&cache_ways_[first + kNgramCacheWays - 1]);
        }
    }
    // The second resolves each source and prefetches its record; the third copies. Hits are
    // copied without touching recency, so the replay below sees accesses in order.
    sources_.resize(accesses_.size());
    for (std::size_t i = 0; i < accesses_.size(); ++i) {
        const Access& access = accesses_[i];
        sources_[i] = access.resident ? resident_record(access.row) : cache_lookup(access.row);
        if (sources_[i] != nullptr) {
            __builtin_prefetch(sources_[i]);
            __builtin_prefetch(sources_[i] + kNgramRecordBytes - 1);
        }
    }
    misses_.clear();
    std::uint64_t resident_hits = 0;
    std::uint64_t cache_hits    = 0;
    for (std::size_t i = 0; i < accesses_.size(); ++i) {
        const Access& access = accesses_[i];
        if (sources_[i] != nullptr) {
            ++(access.resident ? resident_hits : cache_hits);
            std::memcpy(out.data() + access.offset, sources_[i], kNgramRecordBytes);
        } else {
            misses_.push_back({access.row / kNgramRowsPerPage,
                               static_cast<std::int32_t>(access.row % kNgramRowsPerPage),
                               access.offset});
        }
    }
    if (!misses_.empty()) {
        std::sort(misses_.begin(), misses_.end(),
                  [](const Miss& a, const Miss& b) { return a.page < b.page; });
        page_starts_.clear();
        for (std::size_t i = 0; i < misses_.size(); ++i) {
            if (i == 0 || misses_[i].page != misses_[i - 1].page) { page_starts_.push_back(i); }
        }
        page_starts_.push_back(misses_.size());
        read_pages(out.data());
    }
    row_accesses_.fetch_add(accesses_.size(), std::memory_order_relaxed);
    resident_row_accesses_.fetch_add(resident_hits, std::memory_order_relaxed);
    cached_row_accesses_.fetch_add(cache_hits, std::memory_order_relaxed);
    if (replay == NgramReplay::Immediate) {
        for (const Access& access : accesses_) {
            if (!access.resident) { cache_touch(access.row, out.data() + access.offset); }
        }
        return;
    }
    // The caller's buffer may be gone by the time the replay runs, so it replays from copies.
    replay_rows_.clear();
    replay_records_.clear();
    for (const Access& access : accesses_) {
        if (access.resident) { continue; }
        replay_rows_.push_back(access.row);
        replay_records_.insert(
            replay_records_.end(), out.begin() + static_cast<std::ptrdiff_t>(access.offset),
            out.begin() + static_cast<std::ptrdiff_t>(access.offset + kNgramRecordBytes));
    }
    replay_pending_ = true;
}

void NgramTable::settle() {
    if (!replay_pending_) { return; }
    replay_pending_ = false;
    for (std::size_t i = 0; i < replay_rows_.size(); ++i) {
        cache_touch(replay_rows_[i], replay_records_.data() + i * kNgramRecordBytes);
    }
}

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
