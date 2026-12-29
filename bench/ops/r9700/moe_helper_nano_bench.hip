// moe_helper_experts at the Mistral 5 Nano geometry on the R9700: the Op's time per decode round by
// distinct experts and columns, on routes drawn from the compiled route counts, and prefill
// sub-chunks. One line per case, for the round-time replay of plans/mistral5-nano-helper.md
// (Section 5, "Stage 2 gate").
//
// Cold records. The bank holds 512 distinct records (1.7 GB). Each call has its own expert table,
// which assigns the call's experts to the next records of the bank. In decode lines a case's calls
// together name no record twice, so at least 1.4 GB of other records are read before one repeats:
// neither the L2 nor the 64 MB last-level cache carries it over. A counts line's 224 calls pass
// over the bank several times and do not end at its last record, so the first call or two of each
// repetition can find a few records of the last ones in the cache. A prefill call reads the whole
// bank, in another order each time, so a few percent of its records may still be cached. Both leave
// the medians in place.
//
// decode and counts lines time single calls as the mailbox uses them: y in mapped host memory and
// the completion signal, from just before the launch until the host reads the signal (median_us,
// p90_us; the host's launch cost is included, which a prequeued round does not pay). queued_us is
// the mean time per call of the same calls queued back to back, the quantity the Flash-Next bench
// reports. prefill lines time a call with y in device memory from launch to stream completion.
//
//   decode   the pairs of the plan's table, each with about 2.1 helper routes per column (and at
//            least one per expert), or those given by --case.
//   counts   each call takes the next of the 28 trunk layers; every column draws ten distinct
//            experts with probability proportional to the layer's compiled counts, and the helper
//            owns the experts that are not among the --local most used of the trunk. The
//            layer-balanced placement of the plan spreads the load more evenly than this global
//            ranking.
//   prefill  --prefill-tokens columns with 20, 40 and 80 routes per expert over 512 experts. Below
//            about 82 routes per expert the record stream (records_GB/s) is the limit, not TFLOP/s.
//
//   beside   counts calls of 12 and 36 columns, one every kRoundPause after the last, while another
//            stream runs prefill calls of 40 routes per expert without a gap. One line per way to
//            share the card: "together" (equal priority, nobody leaves), "priority" (the decode
//            stream's is high), "yield" (that, and the prefill calls leave while a decode call
//            runs), "yield-equal" (they leave, at equal priority) and "mask-U" (the prefill
//            stream has U of the WGPs). alone_us is the median
//            decode call without prefill, prefill_alone_us the prefill call without decode.
//            In a server prefill calls run about a quarter of the time, so there a round's calls
//            lose that share of the difference on average.
//
//   ninfer_moe_helper_nano_bench --pci DOMAIN:BUS:DEVICE.FUNCTION [--case EXPERTS:COLUMNS ...]
//   [--counts COLUMNS ...]
//       [--local EXPERTS] [--prefill-tokens T] [--samples N] [--only decode|counts|prefill|beside]
#include "core/hip_device.h"
#include "ninfer/ops/moe_helper_experts.h"
#include "targets/mistral5_nano/impl/expert_placement_prior.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::ops;

constexpr const MoeGeometry& kGeometry = kNanoMoe;
constexpr std::size_t kHidden          = kGeometry.hidden;
constexpr std::size_t kRoutes          = kGeometry.top_k;
constexpr std::size_t kExperts         = kGeometry.experts;
constexpr std::size_t kRecordBytes     = kGeometry.record_bytes(MoeExpertCodec::Mxfp4G32);
constexpr std::size_t kLayers          = 28;
constexpr int kWarmupRounds            = 2;
constexpr double kRoundPauseUs          = 500.0; // about the RTX 5090's part of a layer's round
constexpr double kFlopPerEntry         = 2.0 * 2.0 * kGeometry.hidden * kGeometry.intermediate;

void hip_check(hipError_t status, const char* what) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(status));
    }
}

template <class T>
void upload(const HipBuffer& destination, std::size_t offset, const std::vector<T>& source) {
    hip_check(hipMemcpy(static_cast<T*>(destination.data()) + offset, source.data(),
                        source.size() * sizeof(T), hipMemcpyHostToDevice),
              "upload");
}

// Page-aligned host memory registered with HIP, like the mailbox's response payload.
class MappedBuffer {
public:
    explicit MappedBuffer(std::size_t bytes)
        : bytes_((bytes + 4095) / 4096 * 4096), host_(std::aligned_alloc(4096, bytes_)) {
        if (host_ == nullptr) { throw std::bad_alloc(); }
        std::memset(host_.get(), 0, bytes_);
        registration_ = std::make_unique<HipHostRegistration>(host_.get(), bytes_);
    }

    [[nodiscard]] void* host() const noexcept { return host_.get(); }

    [[nodiscard]] void* device() const noexcept { return registration_->alias(); }

private:
    struct Free {
        void operator()(void* pointer) const noexcept { std::free(pointer); }
    };

    std::size_t bytes_;
    std::unique_ptr<void, Free> host_;
    std::unique_ptr<HipHostRegistration> registration_; // released before the memory
};

// One call's routes: ids in [0,512) or kMoeHelperInactiveExpert.
struct RouteSet {
    std::vector<std::int32_t> experts;
    std::size_t distinct = 0;
    std::size_t entries  = 0;
};

RouteSet finish_set(std::vector<std::int32_t> experts) {
    RouteSet set{std::move(experts), 0, 0};
    std::set<std::int32_t> distinct;
    for (const std::int32_t e : set.experts) {
        if (e == kMoeHelperInactiveExpert) { continue; }
        ++set.entries;
        distinct.insert(e);
    }
    set.distinct = distinct.size();
    return set;
}

// `experts` distinct experts over `columns` columns: entry i goes to column i % columns; the first
// `experts` entries name each expert once, the others a random one that is new to their column.
RouteSet fixed_set(std::size_t experts, std::size_t columns, std::mt19937& rng) {
    const auto wanted = static_cast<std::size_t>(std::lround(2.1 * static_cast<double>(columns)));
    const std::size_t entries = std::max(experts, wanted);
    if (entries > kRoutes * columns || experts > kExperts || experts == 0 ||
        (entries + columns - 1) / columns > experts) {
        throw std::invalid_argument("a case needs 1 to 512 experts, at most ten routes per column "
                                    "and at least as many experts as routes in a column");
    }
    std::vector<std::int32_t> routes(kRoutes * columns, kMoeHelperInactiveExpert);
    std::uniform_int_distribution<std::int32_t> pick(0, static_cast<std::int32_t>(experts) - 1);
    for (std::size_t i = 0; i < entries; ++i) {
        const auto row    = routes.begin() + static_cast<std::ptrdiff_t>(i % columns * kRoutes);
        const auto used   = row + static_cast<std::ptrdiff_t>(i / columns);
        std::int32_t next = static_cast<std::int32_t>(i);
        while (i >= experts &&
               (next >= static_cast<std::int32_t>(experts) || std::find(row, used, next) != used)) {
            next = pick(rng);
        }
        *used = next;
    }
    return finish_set(std::move(routes));
}

// Whether the RTX 5090 holds expert e of trunk layer l (index 512 l + e): the `local` most used.
std::vector<bool> primary_experts(std::size_t local) {
    const auto& counts = targets::mistral5_nano::kExpertRouteCounts;
    std::vector<std::size_t> order(counts.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::stable_sort(order,
                             [&](std::size_t a, std::size_t b) { return counts[a] > counts[b]; });
    std::vector<bool> primary(counts.size(), false);
    for (std::size_t i = 0; i < std::min(local, order.size()); ++i) { primary[order[i]] = true; }
    return primary;
}

// Ten experts per column of trunk layer `layer`, without repetition, with probability proportional
// to the counts: the ten largest of log(u) / count.
RouteSet counts_set(std::size_t layer, std::size_t columns, const std::vector<bool>& primary,
                    std::mt19937& rng) {
    const auto& counts = targets::mistral5_nano::kExpertRouteCounts;
    std::uniform_real_distribution<double> uniform(1.0e-12, 1.0);
    std::vector<std::int32_t> routes;
    for (std::size_t c = 0; c < columns; ++c) {
        std::vector<double> key(kExperts);
        for (std::size_t e = 0; e < kExperts; ++e) {
            // An unseen expert keeps a small chance.
            key[e] = std::log(uniform(rng)) / (counts[layer * kExperts + e] + 0.5);
        }
        std::vector<std::int32_t> order(kExperts);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + kRoutes, order.end(),
                          [&](std::int32_t a, std::int32_t b) {
                              return key[static_cast<std::size_t>(a)] >
                                     key[static_cast<std::size_t>(b)];
                          });
        for (std::size_t j = 0; j < kRoutes; ++j) {
            const std::int32_t e = order[j];
            routes.push_back(primary[layer * kExperts + static_cast<std::size_t>(e)]
                                 ? kMoeHelperInactiveExpert
                                 : e);
        }
    }
    return finish_set(std::move(routes));
}

// `columns` columns with `per_expert` routes per expert on average over all 512 experts, spread as
// evenly over the columns as whole routes allow; a column's experts are distinct.
RouteSet prefill_set(std::size_t columns, std::size_t per_expert, std::mt19937& rng) {
    const std::size_t entries = kExperts * per_expert;
    if (entries > kRoutes * columns) {
        throw std::invalid_argument("too many routes per expert for the prefill extent");
    }
    std::vector<std::int32_t> routes(kRoutes * columns, kMoeHelperInactiveExpert);
    std::uniform_int_distribution<std::int32_t> pick(0, static_cast<std::int32_t>(kExperts) - 1);
    for (std::size_t i = 0; i < entries; ++i) {
        const auto row    = routes.begin() + static_cast<std::ptrdiff_t>(i % columns * kRoutes);
        const auto used   = row + static_cast<std::ptrdiff_t>(i / columns);
        std::int32_t next = pick(rng);
        while (std::find(row, used, next) != used) { next = pick(rng); }
        *used = next;
    }
    return finish_set(std::move(routes));
}

// Device operands of one case: every set's routes and its own expert table.
class Case {
public:
    Case(const std::vector<RouteSet>& sets, std::size_t columns, const HipBuffer& bank,
         std::size_t& next_record)
        : columns_(columns), sets_(sets.size()), tokens_(sizeof(std::int32_t)),
          x_(columns * kHidden * sizeof(std::uint16_t)),
          experts_(sets_ * columns * kRoutes * sizeof(std::int32_t)),
          weights_(columns * kRoutes * sizeof(float)),
          tables_(sets_ * kExperts * sizeof(std::uint64_t)), scales_(kExperts * 3 * sizeof(float)) {
        upload(tokens_, 0, std::vector<std::int32_t>{static_cast<std::int32_t>(columns)});
        upload(x_, 0, std::vector<std::uint16_t>(columns * kHidden, 0x3F00)); // 0.5
        upload(weights_, 0, std::vector<float>(columns * kRoutes, 0.316F));
        upload(scales_, 0, std::vector<float>(kExperts * 3, 1.0e-3F));
        for (std::size_t s = 0; s < sets_; ++s) {
            std::vector<std::uint64_t> table(kExperts, 0);
            for (const std::int32_t e : sets[s].experts) {
                if (e == kMoeHelperInactiveExpert || table[static_cast<std::size_t>(e)] != 0) {
                    continue;
                }
                table[static_cast<std::size_t>(e)] = reinterpret_cast<std::uintptr_t>(
                    static_cast<const std::byte*>(bank.data()) + next_record * kRecordBytes);
                next_record = (next_record + 1) % kExperts;
            }
            upload(tables_, s * kExperts, table);
            upload(experts_, s * columns * kRoutes, sets[s].experts);
        }
    }

    [[nodiscard]] MoeHelperExpertsArgs args(std::size_t set, void* y) const {
        MoeHelperExpertsArgs args;
        args.tokens            = static_cast<const std::int32_t*>(tokens_.data());
        args.max_tokens        = static_cast<std::int32_t>(columns_);
        args.x                 = static_cast<const std::uint16_t*>(x_.data());
        args.routes            = {.experts = static_cast<const std::int32_t*>(experts_.data()) +
                                             set * columns_ * kRoutes,
                                  .weights = static_cast<const float*>(weights_.data())};
        args.bank.expert_table = static_cast<const std::uint64_t*>(tables_.data()) + set * kExperts;
        args.bank.matrix_scales = static_cast<const float*>(scales_.data());
        args.y                  = y;
        args.output_dtype       = MoeHelperOutputDtype::Fp32;
        return args;
    }

private:
    std::size_t columns_;
    std::size_t sets_;
    HipBuffer tokens_, x_, experts_, weights_, tables_, scales_;
};

double percentile(std::vector<double> samples, double fraction) {
    std::ranges::sort(samples);
    const auto index =
        static_cast<std::size_t>(fraction * static_cast<double>(samples.size() - 1) + 0.5);
    return samples[index];
}

double elapsed_us(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
        .count();
}

struct Means {
    double distinct = 0.0;
    double entries  = 0.0;
};

Means means_of(const std::vector<RouteSet>& sets) {
    Means means;
    for (const RouteSet& set : sets) {
        means.distinct += static_cast<double>(set.distinct);
        means.entries += static_cast<double>(set.entries);
    }
    means.distinct /= static_cast<double>(sets.size());
    means.entries /= static_cast<double>(sets.size());
    return means;
}

// Sets per decode case: as many as the bank holds without repeating a record.
std::size_t set_count(std::size_t experts_per_set) { return kExperts / experts_per_set; }

void time_decode(const char* kind, const std::vector<RouteSet>& sets, std::size_t columns,
                 const HipBuffer& bank, std::size_t& next_record, std::size_t samples,
                 const HipStream& stream) {
    const Case operands(sets, columns, bank, next_record);
    MoeHelperExpertsWorkspace workspace(kGeometry, static_cast<std::int32_t>(columns));
    const MappedBuffer y(columns * kHidden * sizeof(float));
    const MappedBuffer flag(sizeof(std::uint64_t));
    const HipBuffer signal(sizeof(std::uint64_t));
    std::atomic_ref<std::uint64_t> observed(*static_cast<std::uint64_t*>(flag.host()));
    const auto queue = static_cast<hipStream_t>(stream.get());

    std::uint64_t round = 0;
    const auto single   = [&](std::size_t set) {
        ++round;
        upload(signal, 0, std::vector<std::uint64_t>{round});
        MoeHelperExpertsArgs args = operands.args(set, y.device());
        args.completion           = {.flag  = static_cast<std::uint64_t*>(flag.device()),
                                     .value = static_cast<const std::uint64_t*>(signal.data())};
        const auto start          = std::chrono::steady_clock::now();
        moe_helper_experts(args, workspace, queue);
        while (observed.load(std::memory_order_acquire) != round) {
            if (elapsed_us(start) > 5.0e6) {
                throw std::runtime_error("no completion signal within 5 s");
            }
        }
        const double us = elapsed_us(start);
        stream.synchronize();
        return us;
    };
    for (std::size_t i = 0; i < kWarmupRounds * sets.size(); ++i) { (void)single(i % sets.size()); }
    std::vector<double> times;
    times.reserve(samples);
    for (std::size_t i = 0; i < samples; ++i) { times.push_back(single(i % sets.size())); }

    // Queued calls, timed by the host around a stream that is drained on both sides.
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < samples; ++i) {
        moe_helper_experts(operands.args(i % sets.size(), y.device()), workspace, queue);
    }
    stream.synchronize();
    const double queued_us = elapsed_us(start) / static_cast<double>(samples);

    const Means means   = means_of(sets);
    const double bytes  = means.distinct * static_cast<double>(kRecordBytes);
    const double median = percentile(times, 0.5);
    std::printf("%s experts=%.1f columns=%zu entries=%.1f bytes=%.0f samples=%zu median_us=%.1f "
                "p90_us=%.1f queued_us=%.1f queued_GB/s=%.0f\n",
                kind, means.distinct, columns, means.entries, bytes, samples, median,
                percentile(times, 0.9), queued_us, bytes / queued_us / 1.0e3);
}

void time_prefill(std::size_t columns, std::size_t per_expert, const HipBuffer& bank,
                  std::size_t& next_record, std::size_t samples, const HipStream& stream,
                  std::mt19937& rng) {
    std::vector<RouteSet> sets;
    for (int s = 0; s < 4; ++s) { sets.push_back(prefill_set(columns, per_expert, rng)); }
    const Case operands(sets, columns, bank, next_record);
    MoeHelperExpertsWorkspace workspace(kGeometry, static_cast<std::int32_t>(columns));
    const HipBuffer y(columns * kHidden * sizeof(float));
    std::vector<double> times;
    for (std::size_t i = 0; i < kWarmupRounds * sets.size() + samples; ++i) {
        const auto start = std::chrono::steady_clock::now();
        moe_helper_experts(operands.args(i % sets.size(), y.data()), workspace,
                           static_cast<hipStream_t>(stream.get()));
        stream.synchronize();
        if (i >= kWarmupRounds * sets.size()) { times.push_back(elapsed_us(start)); }
    }
    const Means means   = means_of(sets);
    const double bytes  = means.distinct * static_cast<double>(kRecordBytes);
    const double median = percentile(times, 0.5);
    std::printf(
        "prefill experts=%.1f columns=%zu entries=%.0f routes_per_expert=%zu bytes=%.0f "
        "samples=%zu median_us=%.1f p90_us=%.1f TFLOP/s=%.1f records_GB/s=%.0f "
        "workspace_bytes=%zu\n",
        means.distinct, columns, means.entries, per_expert, bytes, samples, median,
        percentile(times, 0.9), means.entries * kFlopPerEntry / median / 1.0e6,
        bytes / median / 1.0e3,
        MoeHelperExpertsWorkspace::device_bytes(kGeometry, static_cast<std::int32_t>(columns)));
}

// A stream of the prefill calls, on `wgps` of the card's WGPs; 0 for all. HIP counts one mask bit
// per WGP and deals them out over the shader arrays in turn.
class PrefillStream {
public:
    explicit PrefillStream(unsigned wgps) {
        if (wgps == 0) {
            hip_check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "prefill stream");
        } else {
            const std::uint32_t mask = wgps >= 32 ? ~0U : (1U << wgps) - 1U;
            hip_check(hipExtStreamCreateWithCUMask(&stream_, 1, &mask), "masked prefill stream");
        }
    }

    ~PrefillStream() { (void)hipStreamDestroy(stream_); }

    PrefillStream(const PrefillStream&)            = delete;
    PrefillStream& operator=(const PrefillStream&) = delete;

    [[nodiscard]] hipStream_t get() const noexcept { return stream_; }

private:
    hipStream_t stream_ = nullptr;
};

// Runs prefill calls back to back, two of them queued at any time, until it is stopped.
class PrefillLoad {
public:
    PrefillLoad(const HipDevice& device, const Case& operands, std::size_t sets, void* y,
                const std::uint32_t* yield_while, MoeHelperExpertsWorkspace& workspace,
                hipStream_t stream)
        : thread_([&, sets, y, yield_while, stream](const std::stop_token& stop) {
              try {
                  device.bind();
                  run(operands, sets, y, yield_while, workspace, stream, stop);
              } catch (...) { error_ = std::current_exception(); }
          }) {}

    // Ends the calls and returns their mean time.
    double stop() {
        thread_.request_stop();
        thread_.join();
        if (error_) { std::rethrow_exception(error_); }
        return call_us_;
    }

private:
    void run(const Case& operands, std::size_t sets, void* y, const std::uint32_t* yield_while,
             MoeHelperExpertsWorkspace& workspace, hipStream_t stream,
             const std::stop_token& stop) {
        hipEvent_t ends[2] = {};
        for (hipEvent_t& end : ends) { hip_check(hipEventCreate(&end), "prefill event"); }
        std::size_t calls = 0;
        const auto start  = std::chrono::steady_clock::now();
        for (; !stop.stop_requested(); ++calls) {
            hipEvent_t& end = ends[calls % 2];
            // Returns at once for an event without a record.
            hip_check(hipEventSynchronize(end), "prefill join");
            MoeHelperExpertsArgs args = operands.args(calls % sets, y);
            args.yield_while          = yield_while;
            moe_helper_experts(args, workspace, stream);
            hip_check(hipEventRecord(end, stream), "prefill record");
        }
        hip_check(hipStreamSynchronize(stream), "prefill drain");
        call_us_ = elapsed_us(start) / static_cast<double>(calls);
        for (hipEvent_t& end : ends) { hip_check(hipEventDestroy(end), "prefill event"); }
    }

    double call_us_ = 0.0;
    std::exception_ptr error_;
    std::jthread thread_; // uses the members above
};

struct Sharing {
    const char* name;
    HipStreamPriority decode;
    bool yields;
    unsigned prefill_wgps; // 0 for all
};

constexpr Sharing kSharings[] = {
    {"together", HipStreamPriority::Normal, false, 0},
    {"priority", HipStreamPriority::High, false, 0},
    {"yield", HipStreamPriority::High, true, 0},
    {"yield-equal", HipStreamPriority::Normal, true, 0},
    {"mask-28", HipStreamPriority::Normal, false, 28},
    {"mask-24", HipStreamPriority::Normal, false, 24},
    {"mask-16", HipStreamPriority::Normal, false, 16},
};

void time_beside(const HipDevice& device, const std::vector<RouteSet>& sets, std::size_t columns,
                 std::size_t prefill_columns, const HipBuffer& bank, std::size_t& next_record,
                 std::size_t samples, std::mt19937& rng) {
    std::vector<RouteSet> prefill_sets;
    for (int s = 0; s < 4; ++s) { prefill_sets.push_back(prefill_set(prefill_columns, 40, rng)); }
    const Case prefill(prefill_sets, prefill_columns, bank, next_record);
    const Case decode(sets, columns, bank, next_record);
    MoeHelperExpertsWorkspace prefill_workspace(kGeometry,
                                                static_cast<std::int32_t>(prefill_columns));
    const HipBuffer prefill_y(prefill_columns * kHidden * sizeof(float));
    for (const Sharing& sharing : kSharings) {
        MoeHelperExpertsWorkspace workspace(kGeometry, static_cast<std::int32_t>(columns));
        const HipStream stream(sharing.decode);
        const PrefillStream prefill_stream(sharing.prefill_wgps);
        const std::uint32_t* const yield_while = sharing.yields ? workspace.busy() : nullptr;
        const MappedBuffer y(columns * kHidden * sizeof(float));
        const MappedBuffer flag(sizeof(std::uint64_t));
        const HipBuffer signal(sizeof(std::uint64_t));
        std::atomic_ref<std::uint64_t> observed(*static_cast<std::uint64_t*>(flag.host()));
        std::uint64_t round = 0;
        const auto calls    = [&](std::size_t count) {
            std::vector<double> times;
            for (std::size_t i = 0; i < count; ++i) {
                ++round;
                hip_copy_to_device(signal.data(), &round, sizeof(round), stream);
                stream.synchronize();
                const auto pause = std::chrono::steady_clock::now();
                while (elapsed_us(pause) < kRoundPauseUs) {}
                MoeHelperExpertsArgs args = decode.args(i % sets.size(), y.device());
                args.completion           = {.flag  = static_cast<std::uint64_t*>(flag.device()),
                                             .value = static_cast<const std::uint64_t*>(signal.data())};
                const auto start          = std::chrono::steady_clock::now();
                moe_helper_experts(args, workspace, static_cast<hipStream_t>(stream.get()));
                while (observed.load(std::memory_order_acquire) != round) {
                    if (elapsed_us(start) > 5.0e6) {
                        throw std::runtime_error("no completion signal within 5 s");
                    }
                }
                times.push_back(elapsed_us(start));
            }
            return times;
        };
        const auto prefill_calls = [&] {
            return std::make_unique<PrefillLoad>(device, prefill, prefill_sets.size(),
                                                 prefill_y.data(), yield_while, prefill_workspace,
                                                 prefill_stream.get());
        };
        (void)calls(sets.size());
        const std::vector<double> alone = calls(samples);
        const auto lone_prefill         = prefill_calls();
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        const double prefill_alone_us = lone_prefill->stop();
        const auto load               = prefill_calls();
        const std::vector<double> beside = calls(samples);
        const double prefill_us          = load->stop();
        std::printf("beside %-11s columns=%zu experts=%.1f samples=%zu alone_us=%.1f "
                    "median_us=%.1f mean_us=%.1f p90_us=%.1f prefill_alone_us=%.0f "
                    "prefill_us=%.0f\n",
                    sharing.name, columns, means_of(sets).distinct, samples,
                    percentile(alone, 0.5), percentile(beside, 0.5),
                    std::accumulate(beside.begin(), beside.end(), 0.0) /
                        static_cast<double>(samples),
                    percentile(beside, 0.9), prefill_alone_us, prefill_us);
    }
}

struct Options {
    std::string pci;                                        // of the R9700 to measure
    std::vector<std::pair<std::size_t, std::size_t>> cases; // distinct experts, columns
    std::vector<std::size_t> counts;
    // The trunk experts at home on the RTX 5090 (plans/mistral5-nano-helper.md, Section 2.2),
    // without the copies its cache adds.
    std::size_t local          = 1982;
    std::size_t prefill_tokens = 4096;
    std::size_t samples        = 256;
    std::string only;
};

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; i += 2) {
        const std::string arg = argv[i];
        if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
        const std::string value = argv[i + 1];
        if (arg == "--pci") {
            options.pci = value;
        } else if (arg == "--case") {
            const std::size_t colon = value.find(':');
            if (colon == std::string::npos) {
                throw std::invalid_argument("--case takes EXPERTS:COLUMNS");
            }
            options.cases.emplace_back(std::stoul(value.substr(0, colon)),
                                       std::stoul(value.substr(colon + 1)));
        } else if (arg == "--counts") {
            options.counts.push_back(std::stoul(value));
        } else if (arg == "--local") {
            options.local = std::stoul(value);
        } else if (arg == "--prefill-tokens") {
            options.prefill_tokens = std::stoul(value);
        } else if (arg == "--samples") {
            options.samples = std::stoul(value);
        } else if (arg == "--only" &&
                   (value == "decode" || value == "counts" || value == "prefill" ||
                    value == "beside")) {
            options.only = value;
        } else {
            throw std::invalid_argument("unknown option or value: " + arg + " " + value);
        }
    }
    if (options.pci.empty()) { throw std::invalid_argument("--pci must name the R9700"); }
    if (options.cases.empty()) {
        options.cases = {{2, 1}, {5, 3}, {12, 12}, {23, 12}, {45, 24}, {77, 48}};
    }
    if (options.counts.empty()) { options.counts = {1, 3, 12, 36, 48}; }
    const auto narrow = [](std::size_t columns) {
        return columns >= 1 && columns <= static_cast<std::size_t>(kMoeHelperPersistentMaxTokens);
    };
    if (!std::ranges::all_of(options.cases, [&](const auto& c) { return narrow(c.second); }) ||
        !std::ranges::all_of(options.counts, narrow)) {
        throw std::invalid_argument("decode columns must be in [1, 48]");
    }
    if (options.prefill_tokens <= static_cast<std::size_t>(kMoeHelperPersistentMaxTokens) ||
        options.prefill_tokens > static_cast<std::size_t>(kMoeHelperExpertsMaxTokens)) {
        throw std::invalid_argument("--prefill-tokens must be in [49, 16384]");
    }
    if (options.samples == 0) { throw std::invalid_argument("--samples must be positive"); }
    return options;
}

// 512 records of random codes; the scale bytes, the first 128 of every chunk, stay in 2^-15 ..
// 2^15.
void fill_bank(const HipBuffer& bank) {
    std::mt19937_64 rng(7U);
    std::vector<std::uint64_t> record(kRecordBytes / sizeof(std::uint64_t));
    for (std::size_t r = 0; r < kExperts; ++r) {
        for (auto& word : record) { word = rng(); }
        auto* bytes = reinterpret_cast<std::uint8_t*>(record.data());
        for (std::size_t chunk = 0; chunk < kRecordBytes; chunk += kMoeMxfp4ChunkBytes) {
            for (std::size_t i = 0; i < 128; ++i) {
                bytes[chunk + i] = static_cast<std::uint8_t>(112 + bytes[chunk + i] % 31);
            }
        }
        upload(bank, r * record.size(), record);
    }
}

int main_impl(const Options& options) {
    const HipDevice device(options.pci);
    std::printf("R9700 %s\n", device.info().pci.c_str());
    const HipStream stream;
    const HipBuffer bank(kExperts * kRecordBytes);
    fill_bank(bank);
    std::size_t next_record = 0;
    std::mt19937 rng(20261223U);
    const auto enabled = [&](const char* kind) {
        return options.only.empty() || options.only == kind;
    };
    if (enabled("decode")) {
        for (const auto& [experts, columns] : options.cases) {
            std::vector<RouteSet> sets(set_count(experts));
            for (RouteSet& set : sets) { set = fixed_set(experts, columns, rng); }
            time_decode("decode", sets, columns, bank, next_record, options.samples, stream);
        }
    }
    if (enabled("counts")) {
        const std::vector<bool> primary = primary_experts(options.local);
        for (const std::size_t columns : options.counts) {
            // Whole passes over the layers; a one-column call may name no helper expert.
            std::vector<RouteSet> sets(kLayers * 8);
            for (std::size_t s = 0; s < sets.size(); ++s) {
                sets[s] = counts_set(s % kLayers, columns, primary, rng);
            }
            time_decode("counts", sets, columns, bank, next_record,
                        std::max(options.samples, sets.size()), stream);
        }
    }
    if (enabled("prefill")) {
        for (const std::size_t per_expert : {20U, 40U, 80U}) {
            time_prefill(options.prefill_tokens, per_expert, bank, next_record,
                         std::min<std::size_t>(options.samples, 24), stream, rng);
        }
    }
    if (enabled("beside")) {
        const std::vector<bool> primary = primary_experts(options.local);
        for (const std::size_t columns : {12U, 36U}) {
            std::vector<RouteSet> sets(kLayers * 8);
            for (std::size_t s = 0; s < sets.size(); ++s) {
                sets[s] = counts_set(s % kLayers, columns, primary, rng);
            }
            time_beside(device, sets, columns, options.prefill_tokens, bank, next_record,
                        std::max(options.samples, sets.size()), rng);
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return main_impl(parse(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "moe_helper_nano_bench: " << error.what() << '\n';
        return 1;
    }
}
