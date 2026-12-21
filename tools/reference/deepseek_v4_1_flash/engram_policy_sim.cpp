// CPU-only replay of the 1214 Engram gather. No row payloads are needed.
// Build: g++ -std=c++20 -O3 -Wall -Wextra -Werror engram_policy_sim.cpp -o engram-policy-sim
// Run: chrt --idle 0 ionice -c 3 ./engram-policy-sim PRIVATE_ROOT SCRATCH COUNTS_DIR
//      TRAIN_START_MS HOLDOUT_START_MS HOLDOUT_END_MS [PREFILL_CHUNK_TOKENS]
// Prepare SCRATCH under PRIVATE_ROOT with engram_policy_trace.py. Only aggregates go to stdout.

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <fcntl.h>
#include <linux/ioprio.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {
using U32    = std::uint32_t;
using U64    = std::uint64_t;
using Clock  = std::chrono::steady_clock;
namespace fs = std::filesystem;
using namespace std::string_view_literals;
constexpr U32 kRows                    = 768'022'850;
constexpr U32 kCols                    = 24;
constexpr U32 kLookups                 = 2 * kCols;
constexpr U32 kRowsPerPage             = 28;
constexpr U64 kGiB                     = 1ULL << 30;
constexpr U64 kIndexBytes              = ((kRows + 63ULL) / 64) * 12;
constexpr U64 kIoBytes                 = 33 * 4096;
constexpr U32 kTailSlots               = 1 << 20;
constexpr U32 kWays                    = 8;
constexpr U32 kRankLimit               = 72'000'000;
constexpr U64 kCorpusPositions         = 565'119'419;
constexpr U32 kCounterWidth            = 1 << 21;
constexpr U64 kSketchBytes             = 4ULL * kCounterWidth * sizeof(U32);
constexpr U32 kEpochAccesses           = 1 << 23;
constexpr U32 kBinMs                   = 30;
constexpr U32 kWindowPositions         = 20'000;
constexpr U32 kAfterPollutionPositions = 10'000;
constexpr U32 kPollutionMinTokens      = 8192;
constexpr U32 kPrefillPositionsPerMs   = 2;
constexpr U32 kMaxConcurrency          = 8;
using Rows                             = std::array<U32, kLookups>;
static_assert(sizeof(Rows) == kLookups * sizeof(U32) && std::endian::native == std::endian::little);

void require(bool ok, std::string_view what) {
    if (!ok) { throw std::runtime_error(std::string(what)); }
}

U64 min_available_kib = std::numeric_limits<U64>::max();

U64 parse_integer(std::string_view text) {
    U64 value             = 0;
    const auto [end, err] = std::from_chars(text.data(), text.data() + text.size(), value);
    require(err == std::errc{} && end == text.data() + text.size(), "Invalid integer argument");
    return value;
}

// Check during input scans, ranking and replay, without another thread. RLIMIT_AS
// independently caps RSS, including file-backed input and simulated row indices.
void guard(bool force = false) {
    static auto last = Clock::time_point{};
    const auto now   = Clock::now();
    if (!force && now - last < std::chrono::milliseconds(250)) { return; }
    last = now;
    std::ifstream mem("/proc/meminfo");
    std::string key;
    U64 kib = 0;
    while (mem >> key >> kib) {
        if (key == "MemAvailable:") {
            min_available_kib = std::min(min_available_kib, kib);
            require(kib >= 30 * (kGiB / 1024), "MemAvailable below 30 GiB; replay stopped");
            return;
        }
        mem.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    throw std::runtime_error("Cannot read MemAvailable");
}

void setup(const fs::path& private_root, const fs::path& scratch) {
    ::umask(0077);
    require(::sched_getscheduler(0) == SCHED_IDLE &&
                (::syscall(SYS_ioprio_get, IOPRIO_WHO_PROCESS, 0) >> IOPRIO_CLASS_SHIFT) ==
                    IOPRIO_CLASS_IDLE,
            "Use chrt --idle 0 ionice -c 3");
    struct rlimit limit{};
    require(::getrlimit(RLIMIT_AS, &limit) == 0, "getrlimit failed");
    limit.rlim_cur = std::min({limit.rlim_cur, limit.rlim_max, rlim_t{12} << 30});
    require(::setrlimit(RLIMIT_AS, &limit) == 0, "setrlimit failed");
    const auto child = scratch.lexically_relative(private_root);
    struct stat info{};
    require(!child.empty() && *child.begin() != ".." && child != "." &&
                ::stat(scratch.c_str(), &info) == 0 && S_ISDIR(info.st_mode) &&
                (info.st_mode & 077) == 0 && info.st_uid == ::getuid(),
            "Scratch must be an owner-only directory inside the private root");
    guard(true);
}

class Mapping {
public:
    Mapping(const fs::path& path, U64 max_bytes) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        require(fd >= 0, "Cannot open replay input");
        struct stat info{};
        if (::fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size <= 0 ||
            static_cast<U64>(info.st_size) > max_bytes) {
            const int status = ::close(fd);
            require(status == 0, "Cannot close invalid replay input");
            throw std::runtime_error("Invalid or oversized replay input");
        }
        bytes_           = static_cast<U64>(info.st_size);
        const void* data = ::mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE, fd, 0);
        const int status = ::close(fd);
        require(data != MAP_FAILED, "Cannot map replay input");
        data_ = static_cast<const char*>(data);
        if (status != 0) {
            release();
            throw std::runtime_error("Cannot close replay input");
        }
    }

    ~Mapping() { release(); }

    Mapping(const Mapping&)            = delete;
    Mapping& operator=(const Mapping&) = delete;

    [[nodiscard]] std::string_view bytes() const { return {data_, bytes_}; }

private:
    void release() noexcept {
        if (::munmap(const_cast<char*>(data_), bytes_) != 0) { std::terminate(); }
    }

    const char* data_ = nullptr;
    U64 bytes_        = 0;
};

class Bits {
public:
    explicit Bits(bool enabled = true) : words_(enabled ? (kRows + 63) / 64 : 0) {}

    [[nodiscard]] bool has(U32 row) const {
        return !words_.empty() && (words_[row >> 6] >> (row & 63) & 1);
    }

    void add(U32 row) { words_[row >> 6] |= 1ULL << (row & 63); }

private:
    std::vector<U64> words_;
};

template <class T>
T read_scalar(std::string_view& bytes) {
    require(bytes.size() >= sizeof(T), "Truncated replay input");
    T value{};
    std::memcpy(&value, bytes.data(), sizeof(T));
    bytes.remove_prefix(sizeof(T));
    return value;
}

struct Hash {
    struct Module {
        std::array<U64, 4> mult;
        std::array<U64, kCols> prime;
        std::array<U64, kCols> offset;
    };

    std::array<Module, 2> modules{};

    explicit Hash(const fs::path& path) {
        Mapping map(path, (1 + 2 * (4 + 2 * kCols)) * sizeof(U64));
        auto bytes     = map.bytes();
        const auto pad = read_scalar<U64>(bytes);
        require(pad < 99'092, "Invalid Engram pad ID");
        for (auto& mod : modules) {
            mod = read_scalar<Module>(bytes);
            for (U32 col = 0; col < kCols; ++col) {
                require(mod.prime[col] > 0 && mod.offset[col] + mod.prime[col] <= kRows,
                        "Invalid Engram head extent");
            }
        }
        require(bytes.empty(), "Unexpected Engram hash data");
    }

    // Token pointers include the three causal predecessors written by the extractor.
    [[nodiscard]] Rows operator()(const U32* token) const {
        Rows rows;
        for (U32 module = 0; module < 2; ++module) {
            const auto& m = modules[module];
            U64 rolling   = token[3] * m.mult[0];
            for (U32 order = 0; order < 3; ++order) {
                rolling ^= token[2 - order] * m.mult[order + 1];
                for (U32 h = 0; h < 8; ++h) {
                    const U32 c              = order * 8 + h;
                    rows[module * kCols + c] = static_cast<U32>(rolling % m.prime[c] + m.offset[c]);
                }
            }
        }
        return rows;
    }
};

struct Turn {
    U64 offset;
    U64 start_ms;
    U32 duration_ms;
    U32 session;
    U32 prefill;
    U32 decode;
    U32 source;
    U64 first_rowset = 0;

    [[nodiscard]] U64 end_ms() const { return start_ms + duration_ms; }

    [[nodiscard]] U32 positions() const { return prefill + decode; }

    [[nodiscard]] U32 prefill_ms() const {
        return std::min(prefill / kPrefillPositionsPerMs,
                        static_cast<U32>(U64{duration_ms} * 4 / 5));
    }

    [[nodiscard]] U64 at(U32 pos) const {
        if (pos < prefill) { return start_ms + U64{prefill_ms()} * pos / prefill; }
        return start_ms + prefill_ms() + U64{duration_ms - prefill_ms()} * (pos - prefill) / decode;
    }
};

std::vector<Turn> read_turns(const fs::path& path, std::size_t token_bytes) {
    Mapping map(path, 128 << 20);
    auto index = map.bytes();
    std::vector<Turn> turns;
    while (!index.empty()) {
        const Turn t{read_scalar<U64>(index), read_scalar<U64>(index), read_scalar<U32>(index),
                     read_scalar<U32>(index), read_scalar<U32>(index), read_scalar<U32>(index),
                     read_scalar<U32>(index)};
        require(t.offset <= token_bytes && t.offset % sizeof(U32) == 0 && t.decode > 0 &&
                    t.source <= 1 &&
                    (U64{t.prefill} + t.decode + 3) <= (token_bytes - t.offset) / sizeof(U32),
                "Invalid turn extent");
        turns.push_back(t);
    }
    std::ranges::stable_sort(turns, {}, &Turn::start_ms);
    return turns;
}

const U32* tokens_at(std::string_view tokens, const Turn& t) {
    return reinterpret_cast<const U32*>(tokens.data() + t.offset);
}

const U32* counts_data(std::string_view data) {
    require(data.starts_with("\x93NUMPY\x01\x00"sv), "Expected an NPY v1.0 count vector");
    data.remove_prefix(8);
    const auto len    = read_scalar<std::uint16_t>(data);
    const auto header = data.substr(0, len);
    require(header.find("'descr': '<u4'") != header.npos &&
                header.find("(768022850,)") != header.npos && len <= data.size(),
            "Unexpected NPY count header");
    data.remove_prefix(len);
    require(data.size() == U64{kRows} * sizeof(U32) && (len + 10) % sizeof(U32) == 0,
            "Unexpected NPY count extent");
    return reinterpret_cast<const U32*>(data.data());
}

// Rank by (count descending, row ascending), as the converter does. A histogram
// finds the cut, so only selected rows above it need sorting. Zero is not a rank.
template <class Count>
std::vector<U32> rank_rows(const Count& count, U64 expected = 0) {
    constexpr U32 cap = 1 << 16;
    std::vector<U64> hist(cap + 1);
    U64 sum = 0;
    for (U32 i = 0; i < kRows; ++i) {
        if ((i & 0x3ffff) == 0) { guard(); }
        const U32 n = count(i);
        ++hist[std::min(n, cap)];
        sum += n;
    }
    require(expected == 0 || sum == expected, "Counts do not match the conversion corpus total");
    const U64 wanted = std::min<U64>(kRankLimit, kRows - hist[0]);
    require(wanted != 0, "Ranking input is empty");
    U32 threshold = cap;
    U64 above     = 0;
    while (above + hist[threshold] < wanted) { above += hist[threshold--]; }
    require(threshold < cap && threshold > 0, "Unsupported ranking threshold");
    std::vector<U64> keys;
    keys.reserve(above);
    std::vector<U32> ties;
    ties.reserve(wanted - above);
    for (U32 i = 0; i < kRows; ++i) {
        if ((i & 0x3ffff) == 0) { guard(); }
        const U32 n = count(i);
        if (n > threshold) {
            keys.push_back((U64{~n} << 32) | i);
        } else if (n == threshold && ties.size() < wanted - above) {
            ties.push_back(i);
        }
    }
    // Sort bounded runs so pressure checks continue during a large rank sort.
    constexpr std::size_t run = 1 << 20;
    for (std::size_t first = 0; first < keys.size(); first += run) {
        guard();
        std::sort(keys.begin() + first, keys.begin() + std::min(first + run, keys.size()));
    }
    using Head = std::pair<U64, std::size_t>;
    std::priority_queue<Head, std::vector<Head>, std::greater<>> heads;
    for (std::size_t i = 0; i < keys.size(); i += run) { heads.emplace(keys[i], i); }
    std::vector<U32> result;
    result.reserve(wanted);
    while (!heads.empty()) {
        if ((result.size() & 0xffff) == 0) { guard(); }
        const auto [key, i] = heads.top();
        heads.pop();
        result.push_back(static_cast<U32>(key));
        if (i + 1 < keys.size() && (i + 1) % run != 0) { heads.emplace(keys[i + 1], i + 1); }
    }
    result.insert(result.end(), ties.begin(), ties.end());
    require(result.size() == wanted, "Incomplete ranking");
    return result;
}

std::vector<U32> corpus_rank(const fs::path& dir) {
    constexpr auto max = U64{kRows} * sizeof(U32) + 4096;
    const Mapping rank(dir / "counts_rank.u32.npy", max);
    const Mapping heldout(dir / "counts_heldout.u32.npy", max);
    const auto* a = counts_data(rank.bytes());
    const auto* b = counts_data(heldout.bytes());
    return rank_rows(
        [&](U32 i) {
            const U64 n = U64{a[i]} + b[i];
            require(n <= kCorpusPositions, "Invalid per-row corpus count");
            return static_cast<U32>(n);
        },
        kCorpusPositions * kLookups);
}

std::vector<U32> trace_rank(const Hash& hash, std::string_view ids, std::span<const Turn> train) {
    U64 positions = 0;
    for (const Turn& t : train) { positions += t.prefill + 4ULL * t.decode; }
    require(positions <= std::numeric_limits<U32>::max(), "Training weights exceed uint32 counts");
    std::vector<U32> count(kRows);
    for (const Turn& t : train) {
        const auto* seq = tokens_at(ids, t);
        for (U32 i = 0; i < t.positions(); ++i) {
            if ((i & 0xfff) == 0) { guard(); }
            const U32 weight = i < t.prefill ? 1 : 4;
            for (U32 row : hash(seq + i)) { count[row] += weight; }
        }
    }
    return rank_rows([&](U32 i) { return count[i]; });
}

void add_corpus_fallback(std::vector<U32>& owner, std::span<const U32> corpus) {
    Bits used;
    owner.reserve(kRankLimit);
    for (U32 row : owner) { used.add(row); }
    for (U32 row : corpus) {
        if ((row & 0xfff) == 0) { guard(); }
        if (owner.size() == kRankLimit) { break; }
        if (!used.has(row)) { owner.push_back(row); }
    }
}

void write_rows(const fs::path& path, const Hash& hash, std::string_view ids,
                std::span<Turn> test) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    U64 rowsets = 0;
    std::vector<Rows> buffer;
    buffer.reserve(4096);
    const auto flush = [&] {
        out.write(reinterpret_cast<const char*>(buffer.data()),
                  static_cast<std::streamsize>(buffer.size() * sizeof(Rows)));
        buffer.clear();
        guard();
    };
    for (Turn& turn : test) {
        turn.first_rowset = rowsets;
        rowsets += turn.positions();
        require(rowsets * sizeof(Rows) <= 5 * kGiB, "Holdout exceeds the 5 GiB row staging limit");
        const auto* seq = tokens_at(ids, turn);
        for (U32 i = 0; i < turn.positions(); ++i) {
            buffer.push_back(hash(seq + i));
            if (buffer.size() == buffer.capacity()) { flush(); }
        }
    }
    flush();
    out.close();
}

struct Event {
    U64 ms;
    U32 turn;
    U32 pos;

    bool operator>(const Event& other) const {
        return std::tie(ms, turn, pos) > std::tie(other.ms, other.turn, other.pos);
    }
};

struct Gather {
    U64 ms;
    // Prefill: contiguous positions from `first`. Decode: each lane's rowset index.
    U32 first;
    U32 positions;
    U32 prefill_turn = 0;
    bool prefill     = false;
    bool end_prefill = false;
};

struct Schedule {
    std::vector<Gather> gathers;
    std::vector<U32> lanes;
};

Schedule schedule(std::span<const Turn> turns, U32 width, U32 chunk) {
    std::priority_queue<Event, std::vector<Event>, std::greater<>> pending;
    for (U32 i = 0; i < turns.size(); ++i) { pending.push({turns[i].at(0), i, 0}); }
    Schedule plan;
    U32 lanes = 0;
    U64 ms    = 0;
    std::array<U32, kMaxConcurrency> sessions{};
    const auto flush = [&] {
        if (lanes != 0) {
            plan.gathers.push_back({ms, static_cast<U32>(plan.lanes.size()) - lanes, lanes});
            lanes = 0;
        }
    };
    while (!pending.empty()) {
        const auto [when, i, pos] = pending.top();
        pending.pop();
        if ((plan.gathers.size() & 0x3ff) == 0) { guard(); }
        const auto& t      = turns[i];
        const bool prefill = pos < t.prefill;
        const U32 n        = prefill ? std::min(chunk, t.prefill - pos) : 1;
        if (prefill) {
            flush();
            plan.gathers.push_back(
                {when, static_cast<U32>(t.first_rowset) + pos, n, i, true, pos + n == t.prefill});
        } else {
            if (when / kBinMs != ms / kBinMs || lanes == width ||
                std::find(sessions.begin(), sessions.begin() + lanes, t.session) !=
                    sessions.begin() + lanes) {
                flush();
            }
            if (lanes == 0) { ms = when; }
            sessions[lanes++] = t.session;
            plan.lanes.push_back(static_cast<U32>(t.first_rowset) + pos);
        }
        if (pos + n < t.positions()) { pending.push({t.at(pos + n), i, pos + n}); }
    }
    flush();
    return plan;
}

enum class Policy { StaticLru, Lru, Frequency, Oracle };

struct Config {
    std::string_view name;
    Policy policy;
    U64 bytes;
    U32 static_percent;
    std::span<const U32> rank;
    bool warm = false;
};

class Cache {
public:
    explicit Cache(const Config& cfg)
        : fixed_(cfg.policy == Policy::Oracle || cfg.policy == Policy::StaticLru ||
                 cfg.static_percent != 0),
          policy_(cfg.policy) {
        if (policy_ == Policy::Oracle) {
            const U64 seed =
                cfg.bytes == 0
                    ? 0
                    : (cfg.bytes - kIoBytes - kIndexBytes - kTailSlots * kWayBytes) / kRecordBytes;
            seed_static(cfg.rank, seed);
            return;
        }
        U64 bytes = cfg.bytes - kIoBytes;
        if (policy_ == Policy::StaticLru) {
            sets_ = kTailSlots / kWays;
            bytes -= kTailSlots * kWayBytes;
            seed_static(cfg.rank, (bytes - kIndexBytes) / kRecordBytes);
        } else {
            if (policy_ == Policy::Frequency) {
                bytes -= kSketchBytes;
                cells_.resize(4 * kCounterWidth);
            }
            if (cfg.static_percent != 0) {
                const U64 fixed = bytes * cfg.static_percent / 100;
                seed_static(cfg.rank, (fixed - kIndexBytes) / kRecordBytes);
                bytes -= kIndexBytes + static_rows_ * kRecordBytes;
            }
            sets_ = static_cast<U32>(bytes / (kWays * kWayBytes));
        }
        ways_.resize(U64{sets_} * kWays);
        if (cfg.warm) {
            for (std::size_t i = 0; i < cfg.rank.size() && warm_rows_ < ways_.size(); ++i) {
                if ((i & 0xffff) == 0) { guard(); }
                const U32 row = cfg.rank[i];
                for (auto& way : set(row)) {
                    if (way.used == 0) {
                        way = {1, row, true};
                        ++warm_rows_;
                        break;
                    }
                }
            }
            tick_ = 1;
        }
    }

    [[nodiscard]] bool hit(U32 row) {
        if (fixed_.has(row)) { return true; }
        if (policy_ == Policy::Oracle) { return false; }
        for (const auto& way : set(row)) {
            if (way.row == row && way.used != 0) { return true; }
        }
        return false;
    }

    void begin_gather(std::size_t n) {
        epoch_ = static_cast<U32>(accesses_ / kEpochAccesses);
        require(epoch_ < (1 << 24), "Frequency epoch exceeds its packed width");
        accesses_ += n;
    }

    // Apply policy changes only after all hits for this gather have been resolved.
    void touch(U32 row, bool decode, bool stress) {
        if (fixed_.has(row)) { return; }
        if (policy_ == Policy::Oracle) {
            fixed_.add(row);
            return;
        }
        U32 score = 0;
        if (policy_ == Policy::Frequency) { score = estimate(row, decode ? 2 : 1); }
        auto ways   = set(row);
        Way* victim = &ways[0];
        for (auto& way : ways) {
            if (way.used != 0 && way.row == row) {
                way.used = ++tick_;
                return;
            }
            if (way.used < victim->used) { victim = &way; }
        }
        if (policy_ == Policy::Frequency) {
            if (score < 2) { return; }
            if (victim->used != 0) {
                const U32 prior = victim->seeded && epoch_ < 3 ? 4U >> epoch_ : 0U;
                if (score <= std::max(prior, estimate(victim->row, 0))) { return; }
            }
        }
        if (stress) {
            ++stress_inserts;
            if (victim->used != 0) { ++stress_evictions; }
        }
        *victim = {++tick_, row, false};
    }

    [[nodiscard]] U32 static_rows() const { return static_rows_; }

    [[nodiscard]] U32 warm_rows() const { return warm_rows_; }

    [[nodiscard]] U64 slots() const { return ways_.size(); }

    U64 stress_inserts   = 0;
    U64 stress_evictions = 0;

private:
    static constexpr U64 kRecordBytes = 144;

    struct Way {
        U64 used    = 0;
        U32 row     = 0;
        bool seeded = false;
    };

    static_assert(sizeof(Way) == 16);
    static constexpr U64 kWayBytes = kRecordBytes + sizeof(Way);

    [[nodiscard]] std::span<Way, kWays> set(U32 row) {
        return std::span<Way, kWays>(ways_.data() + U64{row % sets_} * kWays, kWays);
    }

    void seed_static(std::span<const U32> rank, U64 n) {
        static_rows_ = static_cast<U32>(std::min<U64>(n, rank.size()));
        for (U32 i = 0; i < static_rows_; ++i) {
            if ((i & 0xffff) == 0) { guard(); }
            fixed_.add(rank[i]);
        }
    }

    [[nodiscard]] U32 estimate(U32 row, U32 increment) {
        U64 h = (U64{row} + 1) * 0x9e3779b97f4a7c15ULL;
        h     = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h     = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
        h ^= h >> 31;
        U32 part       = static_cast<U32>(h);
        const U32 step = static_cast<U32>(h >> 32) | 1U;
        U32 result     = 255;
        for (U32 bank = 0; bank < 4; ++bank) {
            auto& cell        = cells_[bank * kCounterWidth + (part & (kCounterWidth - 1))];
            const U32 value   = (cell & 255U) >> std::min(8U, epoch_ - (cell >> 8));
            const U32 updated = std::min(value + increment, 255U);
            if (increment != 0) { cell = (epoch_ << 8) | updated; }
            result = std::min(result, updated);
            part += step;
        }
        return result;
    }

    Bits fixed_;
    std::vector<Way> ways_;
    std::vector<U32> cells_;
    Policy policy_;
    U32 sets_        = 0;
    U32 static_rows_ = 0;
    U32 warm_rows_   = 0;
    U32 epoch_       = 0;
    U64 accesses_    = 0;
    U64 tick_        = 0;
};

struct Sample {
    U64 hits = 0;
    U64 rows = 0;

    void add(U64 hit, U64 n) {
        hits += hit;
        rows += n;
    }
};

struct Pages {
    std::array<U64, kMaxConcurrency * kLookups + 1> bins{};

    void add(std::size_t pages) { ++bins.at(pages); }

    void print() const {
        const U64 n = std::accumulate(bins.begin(), bins.end(), U64{0});
        U64 total   = 0;
        for (std::size_t i = 0; i < bins.size(); ++i) { total += bins[i] * i; }
        const auto pct = [&](U32 p) {
            U64 cum = 0;
            for (std::size_t i = 0; i < bins.size(); ++i) {
                cum += bins[i];
                if (cum >= (n * p + 99) / 100) { return i; }
            }
            return bins.size() - 1;
        };
        std::cout << '[' << n << ',' << total << ',' << bins[0] << ',' << pct(50) << ',' << pct(95)
                  << ',' << pct(99) << ',' << pct(100) << ']';
    }
};

struct Result {
    Sample decode, prefill, after, early, late;
    Pages pages, full_pages, full_layer_max;
    std::vector<std::pair<U64, Sample>> windows;
    U64 stress_inserts   = 0;
    U64 stress_evictions = 0;
    U32 static_rows      = 0;
    U32 warm_rows        = 0;
    U64 slots            = 0;
};

std::size_t unique_page_end(std::vector<U32>& pages, std::size_t first = 0) {
    auto b = pages.begin() + static_cast<std::ptrdiff_t>(first);
    std::sort(b, pages.end());
    return static_cast<std::size_t>(std::unique(b, pages.end()) - pages.begin());
}

Result replay(const Config& cfg, U32 width, const Schedule& plan, const Rows* rows, U64 origin,
              U32 stress_turn, bool bypass, U64 midpoint_ms) {
    Cache cache(cfg);
    Result result;
    result.static_rows = cache.static_rows();
    result.warm_rows   = cache.warm_rows();
    result.slots       = cache.slots();
    std::vector<U32> gather;
    std::vector<U32> page;
    std::size_t sequence = 0;
    U32 after_positions  = 0;
    bool stress_done     = false;
    Sample window;
    for (const auto& batch : plan.gathers) {
        if ((sequence++ & 0x3ff) == 0) { guard(); }
        const bool stress = batch.prefill && batch.prefill_turn == stress_turn;
        page.clear();
        std::array<U32, kMaxConcurrency> lane_hits{};
        U32 hits              = 0;
        std::size_t max_layer = 0;
        for (U32 m = 0; m < 2; ++m) {
            if (m == 0 || !batch.prefill) { gather.clear(); }
            const auto page_first = page.size();
            for (U32 i = 0; i < batch.positions; ++i) {
                const U32 pos = batch.prefill ? batch.first + i : plan.lanes[batch.first + i];
                const auto b  = rows[pos].begin() + m * kCols;
                for (auto p = b; p != b + kCols; ++p) {
                    const U32 row = *p;
                    gather.push_back(row);
                    if (cache.hit(row)) {
                        ++hits;
                        if (!batch.prefill) { ++lane_hits[i]; }
                    } else if (!batch.prefill) {
                        page.push_back(row / kRowsPerPage);
                    }
                }
            }
            if (!batch.prefill) {
                const auto end = unique_page_end(page, page_first);
                max_layer      = std::max(max_layer, end - page_first);
                page.resize(end);
            }
            // Prefill performs one gather across both modules; decode uses two.
            if (!batch.prefill || m == 1) {
                cache.begin_gather(gather.size());
                if (!stress || !bypass) {
                    for (U32 row : gather) { cache.touch(row, !batch.prefill, stress); }
                }
            }
        }
        const U32 n = batch.positions * kLookups;
        if (batch.prefill) {
            result.prefill.add(hits, n);
            if (stress && batch.end_prefill) { stress_done = true; }
        } else {
            result.decode.add(hits, n);
            (batch.ms < midpoint_ms ? result.early : result.late).add(hits, n);
            const auto unique = unique_page_end(page);
            result.pages.add(unique);
            if (batch.positions == width) {
                result.full_pages.add(unique);
                result.full_layer_max.add(max_layer);
            }
            for (U32 i = 0; i < batch.positions; ++i) {
                window.add(lane_hits[i], kLookups);
                if (window.rows == kWindowPositions * kLookups) {
                    result.windows.emplace_back(batch.ms - origin, window);
                    window = {};
                }
                if (stress_done && after_positions < kAfterPollutionPositions) {
                    result.after.add(lane_hits[i], kLookups);
                    ++after_positions;
                }
            }
            if (bypass && after_positions == kAfterPollutionPositions) { break; }
        }
    }
    result.stress_inserts   = cache.stress_inserts;
    result.stress_evictions = cache.stress_evictions;
    return result;
}

void print_sample(const Sample& sample) {
    std::cout << '[' << sample.hits << ',' << sample.rows << ']';
}

void print_result(const Config& cfg, U32 width, const Result& r, bool bypass) {
    std::cout << "{\"policy\":\"" << cfg.name << "\",\"bytes\":" << cfg.bytes
              << ",\"width\":" << width << ",\"bypass\":" << bypass
              << ",\"static_rows\":" << r.static_rows << ",\"dynamic_slots\":" << r.slots
              << ",\"warm_rows\":" << r.warm_rows << ",\"decode\":";
    print_sample(r.decode);
    std::cout << ",\"prefill\":";
    print_sample(r.prefill);
    std::cout << ",\"early\":";
    print_sample(r.early);
    std::cout << ",\"late\":";
    print_sample(r.late);
    std::cout << ",\"post_prefill\":";
    print_sample(r.after);
    std::cout << ",\"stress_inserts\":" << r.stress_inserts
              << ",\"stress_evictions\":" << r.stress_evictions << ",\"pages\":";
    r.pages.print();
    std::cout << ",\"full_pages\":";
    r.full_pages.print();
    std::cout << ",\"full_layer_max\":";
    r.full_layer_max.print();
    std::cout << ",\"windows\":[";
    bool first = true;
    for (const auto& [ms, sample] : r.windows) {
        if (!first) { std::cout << ','; }
        first = false;
        std::cout << '[' << ms << ',' << sample.hits << ',' << sample.rows << ']';
    }
    std::cout << "]}\n" << std::flush;
}

void print_trace(std::string_view split, std::span<const Turn> turns) {
    std::array<U64, 2> n{}, prefill{}, decode{};
    U64 end = 0;
    for (const auto& t : turns) {
        ++n[t.source];
        prefill[t.source] += t.prefill;
        decode[t.source] += t.decode;
        end = std::max(end, t.end_ms());
    }
    std::cout << "{\"split\":\"" << split << "\",\"start_ms\":" << turns.front().start_ms
              << ",\"end_ms\":" << end << ",\"turns\":[" << n[0] << ',' << n[1] << "],\"prefill\":["
              << prefill[0] << ',' << prefill[1] << "],\"decode\":[" << decode[0] << ','
              << decode[1] << "]}\n"
              << std::flush;
}

void run(const fs::path& scratch, const fs::path& counts, U64 train_ms, U64 cutoff_ms, U64 end_ms,
         U32 chunk) {
    require(train_ms < cutoff_ms && cutoff_ms < end_ms && chunk > 0 && chunk <= 16384,
            "Invalid trace interval or prefill chunk");
    const auto rows_path = scratch / "heldout-rows.bin";
    require(!fs::exists(fs::symlink_status(rows_path)), "Held-out row output already exists");
    const Hash hash(scratch / "hash.bin");
    const Mapping tokens(scratch / "tokens.bin", 2 * kGiB);
    const auto turns = read_turns(scratch / "turns.bin", tokens.bytes().size());
    std::vector<Turn> train, test;
    for (const auto& t : turns) {
        if (t.start_ms >= train_ms && t.end_ms() <= cutoff_ms) { train.push_back(t); }
        if (t.start_ms >= cutoff_ms && t.end_ms() <= end_ms) { test.push_back(t); }
    }
    require(!train.empty() && !test.empty(), "Both trace partitions must be nonempty");
    print_trace("train", train);
    print_trace("holdout", test);
    const U64 midpoint = cutoff_ms + (end_ms - cutoff_ms) / 2;
    U32 stress_turn    = std::numeric_limits<U32>::max();
    U32 stress_tokens  = kPollutionMinTokens - 1;
    std::vector<U64> suffix_decode(test.size() + 1);
    for (std::size_t i = test.size(); i != 0; --i) {
        suffix_decode[i - 1] = suffix_decode[i] + test[i - 1].decode;
    }
    for (U32 i = 0; i < test.size(); ++i) {
        const auto& t    = test[i];
        const auto later = std::ranges::upper_bound(test, t.end_ms(), {}, &Turn::start_ms);
        if (suffix_decode[later - test.begin()] >= kAfterPollutionPositions &&
            t.prefill > stress_tokens) {
            stress_turn   = i;
            stress_tokens = t.prefill;
        }
    }
    std::cout << "{\"stress_prefill_tokens\":" << (stress_turn < test.size() ? stress_tokens : 0)
              << "}\n"
              << std::flush;
    const auto corpus = corpus_rank(counts);
    auto owner        = trace_rank(hash, tokens.bytes(), train);
    std::cout << "{\"positive_traffic_rank_rows_capped\":" << owner.size() << "}\n" << std::flush;
    add_corpus_fallback(owner, corpus);
    write_rows(rows_path, hash, tokens.bytes(), test);
    const Mapping row_file(rows_path, 5 * kGiB);
    const auto* rows = reinterpret_cast<const Rows*>(row_file.bytes().data());
    for (U32 width : {1, 4, 8}) {
        const auto plan = schedule(test, width, chunk);
        for (const U64 budget : {4 * kGiB, 8 * kGiB}) {
            const std::array configs{
                Config{"static-corpus", Policy::StaticLru, budget, 0, corpus},
                Config{"static-owner", Policy::StaticLru, budget, 0, owner},
                Config{"lru", Policy::Lru, budget, 0, {}},
                Config{"decay-cold", Policy::Frequency, budget, 0, {}},
                Config{"decay-corpus", Policy::Frequency, budget, 0, corpus, true},
                Config{"decay-owner", Policy::Frequency, budget, 0, owner, true},
                Config{"hybrid-25", Policy::Frequency, budget, 25, corpus},
                Config{"hybrid-50", Policy::Frequency, budget, 50, corpus},
                Config{"hybrid-75", Policy::Frequency, budget, 75, corpus},
            };
            for (const auto& cfg : configs) {
                print_result(
                    cfg, width,
                    replay(cfg, width, plan, rows, cutoff_ms, stress_turn, false, midpoint), false);
                if (width == 4 && stress_turn < test.size()) {
                    print_result(
                        cfg, width,
                        replay(cfg, width, plan, rows, cutoff_ms, stress_turn, true, midpoint),
                        true);
                }
            }
            const Config bound{"upper-corpus", Policy::Oracle, budget, 0, corpus};
            print_result(bound, width,
                         replay(bound, width, plan, rows, cutoff_ms, stress_turn, false, midpoint),
                         false);
        }
        const Config cold{"upper-cold", Policy::Oracle, 0, 0, {}};
        print_result(cold, width,
                     replay(cold, width, plan, rows, cutoff_ms, stress_turn, false, midpoint),
                     false);
        const Config incumbent{"incumbent-4-plus-tail", Policy::StaticLru,
                               4 * kGiB + kTailSlots * 160ULL + kIoBytes, 0, corpus};
        print_result(incumbent, width,
                     replay(incumbent, width, plan, rows, cutoff_ms, stress_turn, false, midpoint),
                     false);
    }
    struct rusage usage{};
    require(::getrusage(RUSAGE_SELF, &usage) == 0, "Cannot read peak RSS");
    guard(true);
    std::cout << "{\"peak_rss_kib\":" << usage.ru_maxrss
              << ",\"min_mem_available_kib\":" << min_available_kib << "}\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 7 && argc != 8) {
            throw std::runtime_error("Expected private-root scratch counts-dir train-start-ms "
                                     "cutoff-ms end-ms [prefill-chunk]");
        }
        const auto private_root = fs::canonical(argv[1]);
        const auto scratch      = fs::canonical(argv[2]);
        setup(private_root, scratch);
        const U64 chunk = argc == 8 ? parse_integer(argv[7]) : 4096;
        require(chunk > 0 && chunk <= 16384, "Invalid prefill chunk");
        run(scratch, argv[3], parse_integer(argv[4]), parse_integer(argv[5]),
            parse_integer(argv[6]), static_cast<U32>(chunk));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
