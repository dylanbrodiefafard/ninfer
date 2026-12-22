#pragma once

// Shared host side of the DeepSeek-V4.1-Flash overlap probes (overlap_r9700.hip, overlap_5090.cu):
// do decode rounds on streams of their own beside a running prefill chunk get more done than the
// two in turns?
//
// Each probe runs one card alone with the served kernels and wire protocol. The other cards are a
// host thread that answers after the time those cards need (Timing), measured by the other probe
// with nothing else running. The other cards are therefore never slowed by the overlap, so a
// probe's score is an upper bound of the complete system's.
//
// Score: prefill chunks per second kept + decode rounds per second kept, both beside each other,
// over the same work alone. Taking turns scores 1.

#include "core/expert_mailbox_protocol.h"
#include "ninfer/ops/iq_expert_record.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer::bench::overlap {

inline constexpr std::int32_t kLayers         = 40;
inline constexpr std::int32_t kEncoderLayers  = 20; // the layers of a bounded-replay prefill chunk
inline constexpr std::int32_t kPrefillColumns = 4096;
inline constexpr std::int32_t kRoutes         = ops::kIqExpertRoutesPerToken;
inline constexpr std::int32_t kExperts        = ops::kIqExpertsPerLayer;
// Decode columns of one and of four requests with typical drafting.
inline constexpr std::array<std::int32_t, 2> kDecodeColumns{5, 13};
inline constexpr std::array<std::int32_t, 2> kDecodeRequests{1, 4};
inline constexpr std::size_t kScaleBytes = std::size_t{ops::kIqExpertHidden} / 32 * sizeof(float);
// The host stops waiting for a device after this time and ends the run.
inline constexpr double kStallUs = 10e6;

inline constexpr ExpertMailboxGeometry kGeometry{
    .layers       = kLayers,
    .routes       = kRoutes,
    .scale_bytes  = kScaleBytes,
    .result_bytes = ops::kIqExpertHidden * sizeof(std::uint16_t),
    .prefill_a8   = {.activation_bytes = kExpertActivationBytes, .scale_bytes = kScaleBytes},
    .prefill_a16  = false};

enum class Card : std::int32_t { Primary, Hot, Cold };

// ---- Ending a run. A device kernel that waits for a word ends when its round is aborted, so every
// wire registers its abort. The process then exits without joining any stream, whose waits could
// never end if two streams block each other; the drivers release the queues.

class Aborts {
public:
    static void add(std::function<void()> abort) {
        const std::scoped_lock lock(mutex());
        list().push_back(std::move(abort));
    }

    [[noreturn]] static void fail(const std::string& reason) {
        std::fprintf(stderr, "FAILED: %s\n", reason.c_str());
        std::fflush(stdout);
        {
            const std::scoped_lock lock(mutex());
            for (const auto& abort : list()) { abort(); }
        }
        std::this_thread::sleep_for(std::chrono::seconds(1));
        std::_Exit(3);
    }

private:
    static std::mutex& mutex() {
        static std::mutex value;
        return value;
    }

    static std::vector<std::function<void()>>& list() {
        static std::vector<std::function<void()>> value;
        return value;
    }
};

// Ends the process after `seconds`, or on SIGTERM or SIGINT, whatever its other threads wait for.
class Watchdog {
public:
    explicit Watchdog(double seconds) {
        std::signal(SIGTERM, [](int) { signalled() = 1; });
        std::signal(SIGINT, [](int) { signalled() = 1; });
        std::thread([seconds] {
            const auto end =
                std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
            while (std::chrono::steady_clock::now() < end) {
                if (signalled() != 0) { Aborts::fail("stopped by a signal"); }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            Aborts::fail("time limit");
        }).detach();
    }

private:
    static volatile std::sig_atomic_t& signalled() {
        static volatile std::sig_atomic_t value = 0;
        return value;
    }
};

// ---- Time and waiting

inline double now_us() {
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline void wait_until(double time_us) {
    while (now_us() < time_us) { _mm_pause(); }
}

inline std::uint64_t load_word(const std::uint64_t* word) {
    return __atomic_load_n(word, __ATOMIC_ACQUIRE);
}

inline void store_word(std::uint64_t* word, std::uint64_t value) {
    __atomic_store_n(word, value, __ATOMIC_RELEASE);
}

// Spins until ready() and returns the time; a stall ends the run.
template <class Ready>
double wait_for(const Ready& ready, const ExpertWireLines& lines, const char* what) {
    const double start = now_us();
    for (;;) {
        for (int i = 0; i < 64; ++i) {
            if (ready()) { return now_us(); }
            _mm_pause();
        }
        for (auto* failure : {lines.failure, lines.peer_failure}) {
            const auto code = std::atomic_ref(failure->code).load(std::memory_order_acquire);
            if (code != ExpertWireError::None) {
                Aborts::fail(std::string(what) + ": wire failure " +
                             std::to_string(static_cast<std::uint32_t>(code)));
            }
        }
        if (now_us() - start > kStallUs) { Aborts::fail(std::string(what) + ": no progress"); }
    }
}

// ---- Workload (out/tmp-overlap-probe/workload.py): each expert's codecs and card, and routes

struct Workload {
    using PerExpert = std::vector<std::int32_t>; // [kLayers][kExperts]
    PerExpert gate_up, down, card;               // codecs are -1 where a layer has no such expert
    std::array<std::vector<std::int32_t>, kDecodeColumns.size()> decode; // [kLayers][T][kRoutes]
    std::vector<std::int32_t> prefill; // [kEncoderLayers][kPrefillColumns][kRoutes]

    explicit Workload(const std::string& path) {
        std::ifstream file(path, std::ios::binary);
        const auto read = [&](std::vector<std::int32_t>& out, std::size_t count) {
            out.resize(count);
            file.read(reinterpret_cast<char*>(out.data()),
                      static_cast<std::streamsize>(count * sizeof(std::int32_t)));
            if (!file) { throw std::runtime_error("workload file is missing or short: " + path); }
        };
        constexpr auto kPlane = static_cast<std::size_t>(kLayers) * kExperts;
        read(gate_up, kPlane);
        read(down, kPlane);
        read(card, kPlane);
        for (std::size_t w = 0; w < decode.size(); ++w) {
            read(decode[w], static_cast<std::size_t>(kLayers) * kDecodeColumns[w] * kRoutes);
        }
        read(prefill, static_cast<std::size_t>(kEncoderLayers) * kPrefillColumns * kRoutes);
        if (file.peek() != std::ifstream::traits_type::eof()) {
            throw std::runtime_error("workload file has trailing bytes: " + path);
        }
        for (const auto* routes : {&decode[0], &decode[1], &prefill}) {
            const std::size_t per_layer =
                routes->size() /
                static_cast<std::size_t>(routes == &prefill ? kEncoderLayers : kLayers);
            for (std::size_t i = 0; i < routes->size(); ++i) {
                const auto e = (*routes)[i];
                if (e < 0 || e >= kExperts ||
                    gate_up[i / per_layer * kExperts + static_cast<std::size_t>(e)] < 0) {
                    throw std::runtime_error("workload route names no expert");
                }
            }
        }
    }

    [[nodiscard]] bool on(Card where, std::int32_t layer, std::int32_t expert) const {
        const auto i = index(layer, expert);
        return gate_up[i] >= 0 && card[i] == static_cast<std::int32_t>(where);
    }

    [[nodiscard]] ops::IqExpertCodecPair codecs(std::int32_t layer, std::int32_t expert) const {
        const auto i = index(layer, expert);
        return {static_cast<ops::IqExpertCodec>(gate_up[i]),
                static_cast<ops::IqExpertCodec>(down[i])};
    }

    // The codec slots of every record of the workload.
    [[nodiscard]] ops::IqCodecSlots slots() const {
        ops::IqCodecSet used{};
        for (std::size_t i = 0; i < gate_up.size(); ++i) {
            if (gate_up[i] < 0) { continue; }
            used.at(static_cast<std::size_t>(gate_up[i])) = true;
            used.at(static_cast<std::size_t>(down[i]))    = true;
        }
        return ops::iq_codec_slots(used);
    }

private:
    [[nodiscard]] static std::size_t index(std::int32_t layer, std::int32_t expert) {
        return static_cast<std::size_t>(layer) * kExperts + static_cast<std::size_t>(expert);
    }
};

// Where one card's records lie in one pool of random bytes. Records of a layer never overlap, and
// consecutive layers start 128 MiB apart, so that the caches of either card (at most 96 MiB) hold
// next to nothing of what the next layer reads. The pool is far smaller than the served bank.
struct RecordPool {
    std::size_t bytes = 0;
    // [kLayers][kExperts] byte offsets; kNone for the experts of other cards.
    std::vector<std::size_t> offsets;
    static constexpr std::size_t kNone = ~std::size_t{0};

    RecordPool(const Workload& workload, Card card)
        : offsets(static_cast<std::size_t>(kLayers) * kExperts, kNone) {
        constexpr std::size_t kLayerStep = std::size_t{128} << 20;
        for (std::int32_t l = 0; l < kLayers; ++l) {
            std::size_t next = static_cast<std::size_t>(l % 8) * kLayerStep;
            for (std::int32_t e = 0; e < kExperts; ++e) {
                if (!workload.on(card, l, e)) { continue; }
                offsets[static_cast<std::size_t>(l) * kExperts + static_cast<std::size_t>(e)] =
                    next;
                const auto record =
                    static_cast<std::size_t>(ops::iq_expert_record_bytes(workload.codecs(l, e)));
                constexpr auto kAlign = static_cast<std::size_t>(ops::kIqRecordAlignment);
                next += (record + kAlign - 1) / kAlign * kAlign;
            }
            bytes = std::max(bytes, next);
        }
    }
};

// ---- Times of the other cards

// Named lists of microseconds, one per layer: "service5", "local13", "dense_prefill", ...
class Timing {
public:
    Timing() = default;

    void load(const std::string& path) {
        std::ifstream file(path);
        if (!file) { throw std::runtime_error("no timing file " + path); }
        for (std::string line; std::getline(file, line);) {
            std::istringstream words(line);
            std::string name;
            words >> name;
            auto& values = lists_[name];
            values.clear();
            for (double v = 0.0; words >> v;) { values.push_back(v); }
        }
    }

    void save(const std::string& path) const {
        std::ofstream file(path);
        for (const auto& [name, values] : lists_) {
            file << name;
            for (const double v : values) { file << ' ' << v; }
            file << '\n';
        }
        if (!file.flush()) { throw std::runtime_error("cannot write " + path); }
    }

    void set(const std::string& name, std::vector<double> values) {
        lists_[name] = std::move(values);
    }

    [[nodiscard]] const std::vector<double>& get(const std::string& name,
                                                 std::int32_t layers) const {
        const auto found = lists_.find(name);
        if (found == lists_.end() || found->second.size() != static_cast<std::size_t>(layers)) {
            throw std::runtime_error("timing " + name + " is missing or has another layer count");
        }
        return found->second;
    }

private:
    std::map<std::string, std::vector<double>> lists_;
};

inline double sum(const std::vector<double>& values) {
    return std::accumulate(values.begin(), values.end(), 0.0);
}

inline double quantile(std::vector<double> values, double q) {
    if (values.empty()) { return 0.0; }
    const auto at = static_cast<std::ptrdiff_t>(q * static_cast<double>(values.size() - 1));
    std::nth_element(values.begin(), values.begin() + at, values.end());
    return values[static_cast<std::size_t>(at)];
}

// Per-layer medians of a list that holds complete passes over `layers` layers.
inline std::vector<double> layer_medians(const std::vector<double>& values, std::int32_t layers) {
    const auto n = static_cast<std::size_t>(layers);
    std::vector<double> medians(n);
    for (std::size_t l = 0; l < n; ++l) {
        std::vector<double> column;
        for (std::size_t i = l; i < values.size(); i += n) { column.push_back(values[i]); }
        medians[l] = quantile(std::move(column), 0.5);
    }
    return medians;
}

// ---- Wires: the served decode and prefill rings in host memory, one lane each, so that a decode
// round and a prefill chunk can be active together. `side` is the side of the reader of a view: its
// own failure line comes first.

inline constexpr std::size_t kLineBytes = 128;

inline std::size_t align_line(std::size_t bytes) {
    return (bytes + kLineBytes - 1) / kLineBytes * kLineBytes;
}

inline void set_lines(ExpertWireLines& lines, std::byte* base, ExpertWireSide side) {
    lines.control      = reinterpret_cast<ExpertWireControl*>(base);
    lines.cancellation = reinterpret_cast<ExpertWireCancellation*>(base + kLineBytes);
    auto* const cuda   = reinterpret_cast<ExpertWireFailure*>(base + 2 * kLineBytes);
    auto* const hip    = reinterpret_cast<ExpertWireFailure*>(base + 3 * kLineBytes);
    lines.failure      = side == ExpertWireSide::Hip ? hip : cuda;
    lines.peer_failure = side == ExpertWireSide::Hip ? cuda : hip;
}

inline void abort_round(const ExpertWireLines& host) {
    const auto sequence = load_word(&host.control->sequence);
    store_word(&host.cancellation->abort, sequence);
    store_word(&host.cancellation->sequence, sequence);
}

struct DecodeWire {
    static constexpr std::size_t kHeaderBytes = 4 * kLineBytes;

    [[nodiscard]] static std::size_t slot_bytes(std::int32_t columns) {
        const auto t = static_cast<std::size_t>(columns);
        return 2 * kLineBytes + align_line(t * (kExpertActivationBytes + kScaleBytes)) +
               2 * align_line(t * kRoutes * sizeof(std::int32_t)) +
               align_line(t * kGeometry.result_bytes);
    }

    [[nodiscard]] static std::size_t bytes(std::int32_t columns) {
        return kHeaderBytes + align_line(sizeof(ExpertHipRoundTimes)) +
               kLayers * slot_bytes(columns);
    }

    [[nodiscard]] static ExpertMailboxView view(void* base, std::int32_t columns,
                                                ExpertWireSide side) {
        auto* const p = static_cast<std::byte*>(base);
        const auto t  = static_cast<std::size_t>(columns);
        ExpertMailboxView view{};
        set_lines(view, p, side);
        view.hip_times = reinterpret_cast<ExpertHipRoundTimes*>(p + kHeaderBytes);
        view.geometry  = kGeometry;
        view.capacity  = static_cast<std::uint32_t>(columns);
        view.ring      = ExpertDecodeRing::Primary;
        auto* slot     = p + kHeaderBytes + align_line(sizeof(ExpertHipRoundTimes));
        for (std::int32_t l = 0; l < kLayers; ++l, slot += slot_bytes(columns)) {
            auto* const x   = slot + 2 * kLineBytes;
            auto* const ids = x + align_line(t * (kExpertActivationBytes + kScaleBytes));
            auto* const w   = ids + align_line(t * kRoutes * sizeof(std::int32_t));
            view.slots[l]   = {.request  = reinterpret_cast<ExpertDecodeHeader*>(slot),
                               .response = reinterpret_cast<ExpertDecodeHeader*>(slot + kLineBytes),
                               .activations = x,
                               .ids         = ids,
                               .weights     = w,
                               .partial     = w + align_line(t * kRoutes * sizeof(std::int32_t))};
        }
        return view;
    }
};

struct PrefillWire {
    [[nodiscard]] static std::array<std::size_t, 6> offsets() {
        constexpr std::array kPlanes{kExpertActivationBytes, kScaleBytes,
                                     kRoutes * sizeof(std::int32_t), kRoutes * sizeof(float),
                                     std::size_t{kGeometry.result_bytes}};
        std::array<std::size_t, 6> offsets{2 * kLineBytes};
        for (std::size_t i = 0; i < kPlanes.size(); ++i) {
            offsets[i + 1] = offsets[i] + align_line(kPrefillColumns * kPlanes[i]);
        }
        return offsets;
    }

    [[nodiscard]] static std::size_t bytes() {
        return 4 * kLineBytes + kExpertPrefillRing * offsets().back();
    }

    // `host` is the base of the host mapping, which the devices' DMA names.
    [[nodiscard]] static ExpertPrefillView view(void* base, void* host, ExpertWireSide side) {
        auto* const p = static_cast<std::byte*>(base);
        const auto at = offsets();
        ExpertPrefillView view{};
        set_lines(view, p, side);
        view.geometry = kGeometry;
        view.capacity = kPrefillColumns;
        for (std::uint32_t i = 0; i < kExpertPrefillRing; ++i) {
            const std::size_t first = 4 * kLineBytes + i * at.back();
            auto* const entry       = p + first;
            auto* const mapped      = static_cast<std::byte*>(host) + first;
            view.slots[i] = {.request     = reinterpret_cast<ExpertWireHeader*>(entry),
                             .response    = reinterpret_cast<ExpertWireHeader*>(entry + kLineBytes),
                             .activations = entry + at[0],
                             .scales      = entry + at[1],
                             .ids         = entry + at[2],
                             .weights     = entry + at[3],
                             .result      = entry + at[4],
                             .host_activations = mapped + at[0],
                             .host_scales      = mapped + at[1],
                             .host_ids         = mapped + at[2],
                             .host_weights     = mapped + at[3],
                             .host_result      = mapped + at[4]};
        }
        return view;
    }
};

// Publishes `header` of prefill request or response `request` as the peer card's kernel does.
inline void publish_prefill_header(ExpertWireHeader* header, std::uint64_t round,
                                   std::uint32_t request) {
    header->version        = kExpertWireVersion;
    header->layer          = request % kEncoderLayers;
    header->tokens         = kPrefillColumns;
    header->compact_tokens = kPrefillColumns;
    header->status         = ExpertWireStatus::Work;
    store_word(&header->sequence, expert_prefill_ticket(round, request));
}

// ---- Runs

// What one side of a run did: `done_us` has the completion time of every layer in order, `call_us`
// the duration of every call of the probed card (see the probes).
struct Log {
    std::vector<double> done_us, call_us;
};

// Starts closed: the side that waits at the gate has its kernels queued and waiting on the device.
class Gate {
public:
    explicit Gate(bool open) : open_(open) {}

    void open() { open_.store(true, std::memory_order_release); }

    void wait() const {
        while (!open_.load(std::memory_order_acquire)) { _mm_pause(); }
    }

private:
    std::atomic<bool> open_;
};

// One card's probe. `high` selects the decode lane whose stream has high priority.
class CardProbe {
public:
    CardProbe()                            = default;
    CardProbe(const CardProbe&)            = delete;
    CardProbe& operator=(const CardProbe&) = delete;
    virtual ~CardProbe()                   = default;

    // Runs decode rounds of kDecodeColumns[width] until stop() says so between two rounds. The
    // first round passes `gate` between its launch and its first answer.
    virtual Log decode(std::size_t width, bool high, const std::function<bool(std::size_t)>& stop,
                       const Gate& gate) = 0;
    // Runs `chunks` prefill chunks one after another. The gate is as above.
    virtual Log prefill(std::uint32_t chunks, const Gate& gate) = 0;
};

inline const char* mode_name(bool high) { return high ? "high" : "normal"; }

// Can one side make progress while the kernels of the other wait? If not, two streams share a
// hardware queue, and with real cards on both ends the two sides can block each other for good.
// The gate opens after `kPatienceUs`, below every wait limit of the kernels, so this always ends.
inline bool check_independent(CardProbe& probe, bool high, bool prefill_waits) {
    constexpr double kPatienceUs = 3e6;
    const Gate open(true);
    Gate closed(false);
    std::atomic<bool> done{false};
    double finished = 0.0;
    std::thread waiting([&] {
        if (prefill_waits) {
            probe.prefill(1, closed);
        } else {
            probe.decode(0, high, [](std::size_t rounds) { return rounds == 1; }, closed);
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const double start = now_us();
    std::thread running([&] {
        if (prefill_waits) {
            probe.decode(0, high, [](std::size_t rounds) { return rounds == 3; }, open);
        } else {
            probe.prefill(1, open);
        }
        finished = now_us();
        done.store(true, std::memory_order_release);
    });
    while (!done.load(std::memory_order_acquire) && now_us() - start < kPatienceUs) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const bool independent = done.load(std::memory_order_acquire);
    closed.open();
    waiting.join();
    running.join();
    std::printf("independent mode=%s waiting=%s ok=%d other_side_ms=%.1f\n", mode_name(high),
                prefill_waits ? "prefill" : "decode", independent ? 1 : 0,
                (finished - start) / 1e3);
    std::fflush(stdout);
    return independent;
}

struct Rates {
    double prefill = 0.0, decode = 0.0; // chunks and rounds per second
    double call_mean = 0.0, call_p50 = 0.0, call_p95 = 0.0;
};

inline void print_rates(const char* what, std::size_t width, const Rates& r) {
    std::printf("run %s columns=%d prefill_per_s=%.4f decode_per_s=%.3f call_mean_us=%.1f "
                "call_p50_us=%.1f call_p95_us=%.1f\n",
                what, kDecodeColumns.at(width), r.prefill, r.decode, r.call_mean, r.call_p50,
                r.call_p95);
    std::fflush(stdout);
}

// The rates of the logs between two times, by completed layers.
inline Rates rates_between(const Log* prefill, const Log* decode, double from, double to) {
    const auto within = [&](const Log& log) {
        return static_cast<double>(std::count_if(log.done_us.begin(), log.done_us.end(),
                                                 [&](double t) { return t > from && t <= to; }));
    };
    Rates r;
    const double seconds = (to - from) / 1e6;
    if (prefill != nullptr) { r.prefill = within(*prefill) / kEncoderLayers / seconds; }
    if (decode != nullptr) {
        r.decode = within(*decode) / kLayers / seconds;
        std::vector<double> calls;
        for (std::size_t i = 0; i < decode->call_us.size(); ++i) {
            // The 5090's first call of a round contains the host's gap between rounds.
            if (i % kLayers == 0) { continue; }
            if (decode->done_us[i] > from && decode->done_us[i] <= to) {
                calls.push_back(decode->call_us[i]);
            }
        }
        r.call_mean = calls.empty() ? 0.0 : sum(calls) / static_cast<double>(calls.size());
        r.call_p50  = quantile(calls, 0.5);
        r.call_p95  = quantile(calls, 0.95);
    }
    return r;
}

inline Log decode_for(CardProbe& probe, std::size_t width, bool high, double seconds) {
    const Gate open(true);
    const double end = now_us() + seconds * 1e6;
    return probe.decode(width, high, [&](std::size_t) { return now_us() >= end; }, open);
}

// Rates from the end of the first pass, which starts the lane, to the end of the last.
inline Rates alone_rates(const Log& log, std::int32_t layers, bool is_prefill) {
    const double from = log.done_us.at(static_cast<std::size_t>(layers) - 1);
    return rates_between(is_prefill ? &log : nullptr, is_prefill ? nullptr : &log, from,
                         log.done_us.back());
}

// Prefill chunks with decode rounds running from before the first to after the last; the first
// chunk is not counted.
inline Rates together_rates(CardProbe& probe, std::size_t width, bool high, std::uint32_t chunks) {
    const Gate open(true);
    std::atomic<bool> prefill_done{false};
    Log decode;
    std::thread rounds([&] {
        decode = probe.decode(
            width, high, [&](std::size_t) { return prefill_done.load(std::memory_order_acquire); },
            open);
    });
    const Log prefill = probe.prefill(chunks + 1, open);
    prefill_done.store(true, std::memory_order_release);
    rounds.join();
    return rates_between(&prefill, &decode,
                         prefill.done_us.at(static_cast<std::size_t>(kEncoderLayers) - 1),
                         prefill.done_us.back());
}

// The measured runs: per repeat and decode width a sequence that reads the same in both directions,
// so a drift of clocks or temperature cancels between the runs alone and together. A mode whose
// streams block each other is not run together.
inline void measure(CardProbe& probe, std::uint32_t chunks, int repeats) {
    std::array<bool, 2> usable{true, true}; // indexed by `high`
    for (const bool high : {false, true}) {
        for (const bool prefill_waits : {true, false}) {
            if (!check_independent(probe, high, prefill_waits)) { usable.at(high ? 1 : 0) = false; }
        }
    }
    const Gate open(true);
    for (int repeat = 0; repeat < repeats; ++repeat) {
        for (std::size_t w = 0; w < kDecodeColumns.size(); ++w) {
            const auto decode_alone = [&](bool high) {
                print_rates(high ? "decode-alone-high" : "decode-alone-normal", w,
                            alone_rates(decode_for(probe, w, high, 2.0), kLayers, false));
            };
            const auto prefill_alone = [&] {
                print_rates("prefill-alone", w,
                            alone_rates(probe.prefill(chunks + 1, open), kEncoderLayers, true));
            };
            const auto together = [&](bool high) {
                if (!usable.at(high ? 1 : 0)) { return; }
                print_rates(high ? "together-high" : "together-normal", w,
                            together_rates(probe, w, high, chunks));
            };
            decode_alone(false);
            decode_alone(true);
            prefill_alone();
            together(false);
            together(true);
            together(true);
            together(false);
            prefill_alone();
            decode_alone(true);
            decode_alone(false);
        }
    }
}

// ---- Command line shared by both probes:
//   PROBE --card CARD --workload FILE --save FILE [--load FILE ...]
//         [--calibrate | --chunks N --repeats N] --limit-s SECONDS

struct Options {
    std::string card, workload, save;
    std::vector<std::string> load;
    bool calibrate       = false;
    std::uint32_t chunks = 3;
    int repeats          = 1;
    double limit_s       = 0.0;

    Options(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            const auto next       = [&]() -> std::string {
                if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
                return argv[++i];
            };
            if (arg == "--card") {
                card = next();
            } else if (arg == "--workload") {
                workload = next();
            } else if (arg == "--save") {
                save = next();
            } else if (arg == "--load") {
                load.push_back(next());
            } else if (arg == "--calibrate") {
                calibrate = true;
            } else if (arg == "--chunks") {
                chunks = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--repeats") {
                repeats = std::stoi(next());
            } else if (arg == "--limit-s") {
                limit_s = std::stod(next());
            } else {
                throw std::invalid_argument("unknown option " + arg);
            }
        }
        if (workload.empty() || limit_s <= 0.0 || (calibrate && save.empty()) || chunks < 1 ||
            chunks > 64 || repeats < 1 || (!calibrate && load.empty())) {
            throw std::invalid_argument("missing or invalid option");
        }
    }
};

} // namespace ninfer::bench::overlap
