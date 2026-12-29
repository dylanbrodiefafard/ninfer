// How much a prefill and decode rounds gain by running at the same time on the RTX 5090.
//
// Two Forward objects over one model and one State run on two host threads: one appends 4,096-token
// sub-chunks to a lane, the other runs speculative rounds of one draft over 4, 12 or 15 other
// lanes. Weights, Ops, shapes and order are the served ones. Two things are not:
//
//   - The R9700 is a stand-in. An answer arrives a set time after its request, from a queue of its
//     own per Forward, and is zero. Delays are synthetic inputs, not performance claims. The setups
//     named "r9700" let only one of the two use the card at a time, a prefill's answer in two
//     halves, as if its up and its down projection each kept every workgroup slot to the end. The
//     others assume no contention there. The real card lies between, or is slower than both if its
//     kernels also slow each other down.
//   - Every routed expert reads one of the records that fit in device memory, not its own. The
//     work per expert is the same, the text is meaningless, and no record is read from host RAM.
//     About three experts share a record, so a few of a layer's reads hit the L2 cache.
//
// Score of a cell = mixed prefill rate / prefill rate alone + mixed round rate / round rate alone.
// Taking turns gives 1. The gain is that of a server that runs kRoundsPerStep rounds for every
// prefill step: its time for both in turn over its time with the overlap, where rounds left after
// the step run alone. Each cell starts from the same lane states and must give the results of the
// runs alone bit for bit: the prefill lane's continuation image and last hidden states, and every
// round's tokens and counts and its first row's log probabilities. A difference fails the program.
//
// Before the cells, "prefill beside itself", a gain that needs no second Forward: the GDP
// recurrence of one sub-chunk while the next one's q|k|v and gate projections run on another
// stream; and one sub-chunk cut into pieces, the recurrence of a piece beside the projections and
// the convolution of the next. Both against the same work in turn.
//
// Usage: ninfer_mistral5_nano_overlap_bench [--cell NAME]
// Exit 77 when NINFER_MISTRAL5_NANO_WEIGHTS is unset.

#include "targets/mistral5/impl/runtime/expert_record_reader.h"
#include "targets/mistral5/impl/runtime/expert_residency.h"
#include "targets/mistral5/impl/runtime/forward.h"
#include "targets/mistral5/impl/runtime/state.h"

#include NINFER_MISTRAL5_LEAF_MODEL

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/cuda_handles.h"
#include "core/device.h"
#include "core/sm_partition.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/gated_delta_product.h"
#include "ninfer/ops/gdp_control.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

// bench_overlap_hold.cu: one thread that takes `lock`, if any, stays for `microseconds` and frees
// it.
void overlap_bench_hold(std::uint32_t* lock, std::uint32_t microseconds, cudaStream_t stream);

namespace {

namespace ops = ninfer::ops;
using namespace ninfer::targets::mistral5_nano;
using ninfer::DType;
using ninfer::Tensor;
using Clock = std::chrono::steady_clock;

constexpr std::int32_t kChunk           = Forward::kSubChunkTokens;
constexpr std::int32_t kChunks          = 8;          // sub-chunks per timed prefill
constexpr std::int32_t kPrefillStart    = 2 * kChunk; // tokens in the prefill's lane before it
constexpr std::int32_t kDecodeStart     = kChunk;     // tokens in every decoding lane
constexpr std::int32_t kDecodeRoom      = 6 * kChunk;
constexpr std::int32_t kLanes           = 16;
constexpr std::int32_t kDecodeLanes     = kLanes - 1;
constexpr std::int32_t kDrafts          = 1;
constexpr std::int32_t kWidth           = kDrafts + 1;
constexpr std::int32_t kReferenceRounds = 400;
constexpr std::int32_t kMaxRounds       = kDecodeRoom / kWidth - 1; // the lanes' room
constexpr double kRoundsPerStep         = 12.0; // the server's --mixed-forward-rounds
constexpr std::int32_t kLayers          = Geometry::moe_blocks;
constexpr std::int32_t kLatent          = Geometry::moe.hidden;
// Assign each trunk expert to the synthetic helper with this probability.
constexpr double kHelperShare     = 0.5;
constexpr std::size_t kSpareBytes = std::size_t{4} << 30; // for the Forwards and the runtime
// Synthetic service times per helper call: one layer of a prefill sub-chunk or a decode round.
constexpr std::uint32_t kPrefillAnswerUs = 3200;

std::uint32_t round_answer_us(std::int32_t rows) {
    return rows <= 4 ? 200 : rows <= 12 ? 400 : 500;
}

// Answers with zeros a set time after each request.
class TimedHelper final : public ExpertHelpers {
public:
    // `card` is the lock of a card shared with another helper, or null.
    TimedHelper(std::int32_t columns, std::uint32_t* card)
        : card_(card),
          sums_(std::size_t{kLatent} * static_cast<std::size_t>(columns) * sizeof(float)),
          request_(sums_.bytes), answer_(sums_.bytes) {
        CUDA_CHECK(cudaMemset(sums_.p, 0, sums_.bytes));
        std::memset(answer_.data(), 0, answer_.size());
        for (int i = 0; i < kLayers; ++i) {
            sent_.push_back(std::make_unique<ninfer::CudaEvent>(cudaEventDisableTiming));
            answered_.push_back(std::make_unique<ninfer::CudaEvent>(cudaEventDisableTiming));
        }
    }

    // Of the following rounds.
    void set_round_time(std::uint32_t microseconds) { round_us_ = microseconds; }

    [[nodiscard]] std::size_t count() const noexcept override { return 1; }

    [[nodiscard]] std::int64_t bank_records(std::size_t) const override { return kTrunkRecords; }

    void load(const ExpertRecordFile&, const ninfer::targets::mistral5::ExpertPlacement&) override {
    }

    [[nodiscard]] bool check_banks() override { return false; }

    void begin_round(std::uint32_t, cudaStream_t stream, cudaStream_t) override {
        stream_ = stream;
    }

    void send(std::uint32_t layer, const Tensor&, const Tensor&, const Tensor&,
              std::span<const Tensor>, cudaStream_t side) override {
        answer(layer, round_us_, 1, side);
    }

    std::span<const ops::MoeHelperPartial> receive(std::uint32_t layer, std::uint32_t tokens,
                                                   cudaStream_t stream) override {
        CUDA_CHECK(cudaStreamWaitEvent(stream, answered_.at(layer)->get(), 0));
        return partial(tokens);
    }

    void begin_prefill(std::uint32_t sub_chunks, cudaStream_t stream, cudaStream_t,
                       cudaStream_t) override {
        if (sub_chunks != 1) { throw std::logic_error("the bench runs one sub-chunk a chunk"); }
        stream_ = stream;
    }

    void select_prefill(std::uint32_t, const Tensor&, const Tensor&, std::span<const Tensor>,
                        cudaStream_t) override {}

    // The link's copies are real, since they compete with everything else on the RTX 5090.
    void send_prefill(std::uint32_t layer, std::uint32_t, const Tensor& x,
                      cudaStream_t link) override {
        CUDA_CHECK(
            cudaMemcpyAsync(request_.data(), x.data, x.bytes(), cudaMemcpyDeviceToHost, link));
        answer(layer, kPrefillAnswerUs / 2, 2, link);
    }

    std::span<const ops::MoeHelperPartial> receive_prefill(std::uint32_t layer, std::uint32_t,
                                                           std::uint32_t tokens,
                                                           cudaStream_t answers) override {
        CUDA_CHECK(cudaStreamWaitEvent(answers, answered_.at(layer)->get(), 0));
        CUDA_CHECK(cudaMemcpyAsync(sums_.p, answer_.data(),
                                   std::size_t{tokens} * kLatent * sizeof(float),
                                   cudaMemcpyHostToDevice, answers));
        return partial(tokens);
    }

    void finish(ExpertTraffic) override { CUDA_CHECK(cudaStreamSynchronize(stream_)); }

    void cancel_and_drain(ExpertTraffic) noexcept override {}

private:
    void answer(std::uint32_t layer, std::uint32_t microseconds, int holds, cudaStream_t after) {
        CUDA_CHECK(cudaEventRecord(sent_.at(layer)->get(), after));
        CUDA_CHECK(cudaStreamWaitEvent(queue_.get(), sent_.at(layer)->get(), 0));
        for (int i = 0; i < holds; ++i) { overlap_bench_hold(card_, microseconds, queue_.get()); }
        CUDA_CHECK(cudaEventRecord(answered_.at(layer)->get(), queue_.get()));
    }

    std::span<const ops::MoeHelperPartial> partial(std::uint32_t tokens) {
        partial_ = {.sums =
                        Tensor(sums_.p, DType::FP32, {kLatent, static_cast<std::int32_t>(tokens)}),
                    .column_of_token = {}};
        return {&partial_, 1};
    }

    std::uint32_t* card_;
    ninfer::DeviceBuffer sums_;
    ninfer::PinnedHostBuffer request_;
    ninfer::PinnedHostBuffer answer_;
    std::vector<std::unique_ptr<ninfer::CudaEvent>> sent_;
    std::vector<std::unique_ptr<ninfer::CudaEvent>> answered_;
    ninfer::CudaStream queue_{ninfer::StreamPriority::Highest};
    ops::MoeHelperPartial partial_;
    cudaStream_t stream_    = nullptr;
    std::uint32_t round_us_ = 0;
};

// Expert e of a layer reads record e modulo the number of the layer's records in device memory.
// Constant after construction, so both threads may use it.
class SharedRecords final : public RoutedExpertStore {
public:
    SharedRecords(const ExpertRecordFile& file, std::int32_t per_layer)
        : records_(std::size_t{Geometry::routed_layers} * static_cast<std::size_t>(per_layer) *
                   ExpertResidency::kRecordBytes),
          table_(static_cast<std::size_t>(ExpertResidency::kRecords) * sizeof(std::int64_t)) {
        std::vector<std::int64_t> reads;
        std::vector<std::byte*> slots;
        std::vector<std::int64_t> table;
        for (std::int32_t layer = 0; layer < Geometry::routed_layers; ++layer) {
            auto* const first =
                static_cast<std::byte*>(records_.p) + static_cast<std::size_t>(layer) *
                                                          static_cast<std::size_t>(per_layer) *
                                                          ExpertResidency::kRecordBytes;
            for (std::int32_t expert = 0; expert < ExpertResidency::kExperts; ++expert) {
                std::byte* const slot = first + static_cast<std::size_t>(expert % per_layer) *
                                                    ExpertResidency::kRecordBytes;
                table.push_back(static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(slot)));
                if (expert < per_layer) {
                    reads.push_back(std::int64_t{layer} * ExpertResidency::kExperts + expert);
                    slots.push_back(slot);
                }
            }
        }
        ninfer::artifact::Reader reader(file.path);
        read_expert_records(reader, file.range, ExpertResidency::kRecordBytes, reads, slots);
        CUDA_CHECK(cudaMemcpy(table_.p, table.data(), table_.bytes, cudaMemcpyHostToDevice));
    }

    PreparedExperts prepare(std::int32_t layer, std::span<const std::int32_t>, ExpertTraffic,
                            cudaStream_t) override {
        PreparedExperts out;
        out.table = Tensor(static_cast<std::int64_t*>(table_.p) +
                               static_cast<std::ptrdiff_t>(layer) * ExpertResidency::kExperts,
                           DType::I64, {ExpertResidency::kExperts});
        return out;
    }

    void reclaim(std::span<const std::int32_t>, cudaStream_t) override {}

    void return_extents(std::span<const std::int32_t>, cudaStream_t) override {}

private:
    ninfer::DeviceBuffer records_;
    ninfer::DeviceBuffer table_;
};

// Lane states that every measurement starts from.
struct Start {
    std::vector<std::int32_t> lanes; // the decoding ones, then the prefill's
    std::vector<std::unique_ptr<ninfer::PinnedHostBuffer>> images;
    std::vector<std::int32_t> prompt; // of the measured prefill
};

struct RoundLog {
    std::vector<std::int32_t> tokens; // every round's packet
    std::vector<std::int32_t> counts;
    std::vector<float> logprobs; // of its first row
};

struct PrefillResult {
    std::vector<std::byte> image;
    std::vector<std::byte> hidden; // of the last chunk
};

struct Rate {
    std::int64_t units = 0;
    double seconds     = 0.0;

    [[nodiscard]] double per_second() const { return static_cast<double>(units) / seconds; }
};

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Where the two Forwards' streams run and which go first.
struct Setup {
    std::string_view name;
    ninfer::StreamPriority decode_main;
    ninfer::StreamPriority decode_side;
    ninfer::StreamPriority prefill_main;
    ninfer::StreamPriority prefill_side;
    std::uint32_t prefill_sms = 0; // 0: all
    bool decode_on_rest       = false;
    bool one_r9700            = false; // decode and prefill take turns on it
};

// The two Forwards of one Setup. Members are destroyed in reverse order: the Forwards join their
// streams first.
struct Pair {
    Pair(const LoadedModel& model, State& state,
         const ninfer::targets::mistral5::ExpertPlacement& placement, const Setup& setup)
        : partition(setup.prefill_sms == 0
                        ? nullptr
                        : std::make_unique<ninfer::SmPartition>(setup.prefill_sms)),
          prefill_sms{.partition = partition.get(), .side = ninfer::SmPartition::Side::Limited},
          decode_sms{.partition = setup.decode_on_rest ? partition.get() : nullptr,
                     .side      = ninfer::SmPartition::Side::Rest},
          decode_stream(setup.decode_main, decode_sms),
          prefill_stream(setup.prefill_main, prefill_sms), card(sizeof(std::uint32_t)),
          decode_helper(kMaxRoundColumns, setup.one_r9700 ? card_lock() : nullptr),
          prefill_helper(kChunk, setup.one_r9700 ? card_lock() : nullptr),
          decode(model.view(), state, 1, decode_stream.get(), &decode_helper,
                 {.side = setup.decode_side, .sms = decode_sms}),
          prefill(model.view(), state, kChunk, prefill_stream.get(), &prefill_helper,
                  {.side = setup.prefill_side, .sms = prefill_sms}) {
        card.fill(0);
        decode.place_experts(placement);
        prefill.place_experts(placement);
    }

    [[nodiscard]] std::uint32_t* card_lock() const { return static_cast<std::uint32_t*>(card.p); }

    std::unique_ptr<ninfer::SmPartition> partition;
    ninfer::StreamSms prefill_sms;
    ninfer::StreamSms decode_sms;
    ninfer::CudaStream decode_stream;
    ninfer::CudaStream prefill_stream;
    ninfer::DeviceBuffer card;
    TimedHelper decode_helper;
    TimedHelper prefill_helper;
    Forward decode;
    Forward prefill;
};

std::vector<std::int32_t> random_tokens(std::int32_t count, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<std::int32_t> tokens(static_cast<std::size_t>(count));
    for (std::int32_t& token : tokens) {
        token = static_cast<std::int32_t>(1000 + rng() % 200000U);
    }
    return tokens;
}

void prefill_all(Forward& forward, std::int32_t lane, std::span<const std::int32_t> tokens,
                 SharedRecords& records) {
    for (std::size_t begin = 0; begin < tokens.size(); begin += std::size_t{kChunk}) {
        static_cast<void>(forward.prefill(
            lane, tokens.subspan(begin, std::min(tokens.size() - begin, std::size_t{kChunk})),
            records, ChunkTail::Skip));
    }
}

Start make_start(State& state, Forward& prefill, SharedRecords& records, cudaStream_t stream) {
    Start start;
    for (std::int32_t row = 0; row <= kDecodeLanes; ++row) {
        const bool decodes        = row < kDecodeLanes;
        const std::int32_t tokens = decodes ? kDecodeStart : kPrefillStart;
        const auto lane = state.open(tokens + (decodes ? kDecodeRoom : kChunks * kChunk), stream);
        if (!lane) { throw std::runtime_error("no lane for the bench"); }
        prefill_all(prefill, *lane, random_tokens(tokens, static_cast<std::uint32_t>(row) + 1),
                    records);
        start.lanes.push_back(*lane);
        start.images.push_back(
            std::make_unique<ninfer::PinnedHostBuffer>(state.continuation_bytes()));
        state.pack_continuation(*lane, start.images.back()->data(), stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    start.prompt = random_tokens(kChunks * kChunk, 1000);
    return start;
}

void restore(State& state, const Start& start, cudaStream_t stream) {
    for (std::size_t row = 0; row < start.lanes.size(); ++row) {
        const std::int32_t lane = start.lanes[row];
        const bool decodes      = row + 1 < start.lanes.size();
        state.resize(lane, decodes ? kDecodeStart : kPrefillStart, state.reserved_tokens(lane),
                     stream);
        state.unpack_continuation(lane, start.images[row]->data(), stream);
        state.reset_sampling(lane, stream);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Rounds over the first `rows` lanes until `done` or `limit` rounds.
Rate run_rounds(Pair& pair, State& state, const Start& start, SharedRecords& records,
                std::int32_t rows, const std::atomic<bool>* done, std::int32_t limit,
                RoundLog& log) {
    const auto n     = static_cast<std::size_t>(rows);
    const auto lanes = std::span(start.lanes).first(n);
    std::vector<std::int32_t> anchors(n, 1000);
    std::vector<ops::SamplingConfig> configs(n);
    for (std::size_t row = 0; row < n; ++row) {
        configs[row].temperature  = 1.5F;
        configs[row].p_less       = 1;
        configs[row].seed         = row;
        configs[row].token_counts = state.token_counts(lanes[row]);
    }
    const std::vector<std::int32_t> extents(n, kDrafts);
    std::vector<std::int32_t> report(n, 0);
    report.front() = 1;
    const std::vector<const ninfer::targets::qwen3_6::OutputSession*> outputs(n, nullptr);
    pair.decode_helper.set_round_time(round_answer_us(rows));
    Rate rate;
    const auto begun = Clock::now();
    while (rate.units < limit && (done == nullptr || !done->load(std::memory_order_acquire))) {
        const SpeculativeRows packet = pair.decode.speculate(lanes, anchors, configs, kDrafts,
                                                             extents, report, outputs, records);
        const std::vector<std::int32_t> counts(packet.counts.begin(), packet.counts.end());
        for (std::size_t row = 0; row < n; ++row) {
            for (std::int32_t column = 0; column < kWidth; ++column) {
                // Tokens past a row's count are unspecified.
                log.tokens.push_back(
                    column < counts[row]
                        ? packet.tokens[row * kWidth + static_cast<std::size_t>(column)]
                        : -1);
            }
            anchors[row] = packet.tokens[row * kWidth + static_cast<std::size_t>(counts[row]) - 1];
        }
        log.counts.insert(log.counts.end(), counts.begin(), counts.end());
        log.logprobs.push_back(packet.logprobs.front());
        pair.decode.settle_round(counts);
        // A round during which the prefill ended ran partly alone.
        if (done != nullptr && done->load(std::memory_order_acquire)) { break; }
        ++rate.units;
        rate.seconds = seconds_since(begun);
    }
    CUDA_CHECK(cudaStreamSynchronize(pair.decode_stream.get()));
    return rate;
}

// Sets `done` as soon as the last chunk is complete.
Rate run_prefill(Pair& pair, State& state, const Start& start, SharedRecords& records,
                 std::atomic<bool>& done, PrefillResult& result) {
    const std::int32_t lane = start.lanes.back();
    const std::span<const std::int32_t> prompt(start.prompt);
    Tensor hidden;
    Rate rate;
    const auto begun = Clock::now();
    for (std::int32_t chunk = 0; chunk < kChunks; ++chunk) {
        hidden = pair.prefill.prefill(
            lane, prompt.subspan(static_cast<std::size_t>(chunk) * kChunk, kChunk), records,
            chunk + 1 == kChunks ? ChunkTail::Capture : ChunkTail::Skip);
        rate.units += kChunk;
        rate.seconds = seconds_since(begun);
    }
    done.store(true, std::memory_order_release);
    result.hidden.resize(hidden.bytes());
    const ninfer::PinnedHostBuffer image(state.continuation_bytes());
    CUDA_CHECK(cudaMemcpyAsync(result.hidden.data(), hidden.data, hidden.bytes(),
                               cudaMemcpyDeviceToHost, pair.prefill_stream.get()));
    state.pack_continuation(lane, image.data(), pair.prefill_stream.get());
    CUDA_CHECK(cudaStreamSynchronize(pair.prefill_stream.get()));
    const auto* const bytes = static_cast<const std::byte*>(image.data());
    result.image.assign(bytes, bytes + image.size());
    return rate;
}

// Whether the shorter log is the beginning of the longer one.
template <class T>
bool same_beginning(const std::vector<T>& a, const std::vector<T>& b) {
    const std::size_t n = std::min(a.size(), b.size());
    return n > 0 && std::memcmp(a.data(), b.data(), n * sizeof(T)) == 0;
}

struct Alone {
    Rate prefill;
    PrefillResult prefilled;
    std::array<Rate, 3> rounds;
    std::array<RoundLog, 3> logs;
};

constexpr std::array<std::int32_t, 3> kRows{4, 12, kDecodeLanes};

Alone measure_alone(Pair& pair, State& state, const Start& start, SharedRecords& records) {
    Alone alone;
    restore(state, start, pair.decode_stream.get());
    std::atomic<bool> done{false};
    alone.prefill = run_prefill(pair, state, start, records, done, alone.prefilled);
    for (std::size_t c = 0; c < kRows.size(); ++c) {
        restore(state, start, pair.decode_stream.get());
        alone.rounds[c] = run_rounds(pair, state, start, records, kRows[c], nullptr,
                                     kReferenceRounds, alone.logs[c]);
    }
    return alone;
}

void print_alone(std::string_view name, const Alone& alone) {
    std::printf("%-28s alone: prefill %7.0f tok/s, rounds/s", std::string(name).c_str(),
                alone.prefill.per_second());
    for (std::size_t c = 0; c < kRows.size(); ++c) {
        std::printf("  C%d %6.1f", kRows[c], alone.rounds[c].per_second());
    }
    std::printf("\n");
    std::fflush(stdout);
}

// Whether the results equal those of the runs alone.
bool same_results(const RoundLog& log, const PrefillResult& prefilled, const Alone& alone,
                  std::size_t c) {
    const bool rounds = same_beginning(log.tokens, alone.logs[c].tokens) &&
                        same_beginning(log.counts, alone.logs[c].counts) &&
                        same_beginning(log.logprobs, alone.logs[c].logprobs);
    return rounds && prefilled.image == alone.prefilled.image &&
           prefilled.hidden == alone.prefilled.hidden;
}

bool run_cell(const Setup& setup, Pair& pair, State& state, const Start& start,
              SharedRecords& records, const Alone& alone, std::size_t c) {
    restore(state, start, pair.decode_stream.get());
    std::atomic<bool> done{false};
    std::barrier together(2);
    Rate prefill;
    PrefillResult prefilled;
    std::exception_ptr failure;
    std::thread worker([&] {
        together.arrive_and_wait();
        try {
            CUDA_CHECK(cudaSetDevice(0));
            prefill = run_prefill(pair, state, start, records, done, prefilled);
        } catch (...) { failure = std::current_exception(); }
        // Also after a failure, which would leave the rounds without an end.
        done.store(true, std::memory_order_release);
    });
    RoundLog log;
    Rate rounds;
    std::exception_ptr round_failure;
    together.arrive_and_wait();
    try {
        rounds = run_rounds(pair, state, start, records, kRows[c], &done, kMaxRounds, log);
    } catch (...) { round_failure = std::current_exception(); }
    worker.join();
    if (failure) { std::rethrow_exception(failure); }
    if (round_failure) { std::rethrow_exception(round_failure); }

    const double p   = prefill.per_second() / alone.prefill.per_second();
    const double d   = rounds.per_second() / alone.rounds[c].per_second();
    const bool equal = same_results(log, prefilled, alone, c);
    // The rounds ran for the whole prefill unless the lanes' room ended them first.
    const bool covered = rounds.units < kMaxRounds;
    // Seconds per prefill step and per round, alone and together.
    const double step_alone  = kChunk / alone.prefill.per_second();
    const double step        = kChunk / prefill.per_second();
    const double round_alone = 1.0 / alone.rounds[c].per_second();
    const double left        = std::max(0.0, kRoundsPerStep - step * rounds.per_second());
    const double gain = (step_alone + kRoundsPerStep * round_alone) / (step + left * round_alone);
    std::printf("%-28s C%-2d  prefill %7.0f tok/s (%.2f)  rounds %6.1f /s (%.2f)  score %.3f  gain "
                "%.3f%s%s\n",
                std::string(setup.name).c_str(), kRows[c], prefill.per_second(), p,
                rounds.per_second(), d, p + d, gain, equal ? "" : "  RESULTS DIFFER",
                covered ? "" : "  ROUNDS ENDED EARLY");
    std::fflush(stdout);
    return equal && covered;
}

// Times one GDP recurrence and one sub-chunk's GDP inputs, in turn on one stream and beside each
// other on two, per repetition of kPairs. The inputs are zeros: no Op's work depends on them.
void measure_self_overlap(const LoadedModel& model) {
    constexpr int kPairs     = 200;
    constexpr auto kHeads    = ops::kGdpControlHeads;
    constexpr auto kUpdates  = ops::kGdpControlUpdates;
    constexpr auto kValueDim = ops::kGdpControlValueDim;
    const GdpWeights* gdp    = nullptr;
    for (std::int32_t block = 0; block < Geometry::blocks && gdp == nullptr; ++block) {
        if (!Geometry::is_attention(block)) {
            gdp = &model.view().blocks.at(static_cast<std::size_t>(block)).gdp;
        }
    }
    std::vector<std::unique_ptr<ninfer::DeviceBuffer>> buffers;
    const auto zeros = [&](DType dtype, std::initializer_list<std::int32_t> shape) {
        Tensor view(nullptr, dtype, shape);
        buffers.push_back(std::make_unique<ninfer::DeviceBuffer>(view.bytes()));
        buffers.back()->fill(0);
        return Tensor(buffers.back()->p, dtype, shape);
    };
    const Tensor query = zeros(DType::BF16, {ops::kGdpKeyDim, kHeads, kChunk});
    const Tensor key   = zeros(DType::BF16, {ops::kGdpKeyDim, kUpdates, kHeads, kChunk});
    const Tensor value = zeros(DType::BF16, {kValueDim, kUpdates, kHeads, kChunk});
    const Tensor decay = zeros(DType::FP32, {kHeads, kChunk});
    const Tensor beta  = zeros(DType::FP32, {kUpdates, kHeads, kChunk});
    Tensor state       = zeros(DType::FP32, {ops::kGdpKeyDim, kValueDim, kHeads});
    Tensor out         = zeros(DType::BF16, {kValueDim, kHeads, kChunk});
    const Tensor x     = zeros(DType::BF16, {Geometry::hidden, kChunk});
    Tensor qkv         = zeros(DType::BF16, {Geometry::gdp_conv_channels, kChunk});
    Tensor gates       = zeros(DType::BF16, {ops::kGdpControlProjectionRows, kChunk});
    Tensor window =
        zeros(DType::BF16, {Geometry::gdp_conv_channels, Geometry::gdp_conv_kernel - 1});
    ninfer::WorkspaceArena workspace(ops::linear_workspace_capacity_bytes(
        ninfer::QType::FP8_E4M3FN_G32_UE8M0, Geometry::gdp_conv_channels, Geometry::hidden,
        ops::LinearPolicy::AllowA8, kChunk / 8, kChunk));
    const ninfer::CudaStream first;
    const ninfer::CudaStream second;
    const ninfer::CudaStream raised(ninfer::StreamPriority::Highest);
    const auto recur = [&](cudaStream_t stream) {
        ops::gated_delta_product(query, key, value, decay, beta, state, out, stream);
    };
    const auto project = [&](cudaStream_t stream) {
        ops::linear(x, gdp->query_key_value, qkv, ops::LinearPolicy::AllowA8, workspace, stream);
        ops::linear(x, gdp->gate_decay_beta, gates, ops::LinearPolicy::AllowA8, workspace, stream);
    };
    const auto milliseconds = [&](const auto& enqueue) {
        enqueue();
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto begun = Clock::now();
        for (int i = 0; i < kPairs; ++i) { enqueue(); }
        CUDA_CHECK(cudaDeviceSynchronize());
        return seconds_since(begun) * 1000.0 / kPairs;
    };
    const double recurrence = milliseconds([&] { recur(first.get()); });
    const double projection = milliseconds([&] { project(first.get()); });
    // Each pair ends before the next begins, as the next sub-chunk's recurrence needs both.
    const ninfer::CudaEvent begun(cudaEventDisableTiming);
    const ninfer::CudaEvent projected(cudaEventDisableTiming);
    const auto pair = [&](cudaStream_t recurrent, cudaStream_t projecting) {
        CUDA_CHECK(cudaEventRecord(begun.get(), recurrent));
        CUDA_CHECK(cudaStreamWaitEvent(projecting, begun.get(), 0));
        project(projecting);
        CUDA_CHECK(cudaEventRecord(projected.get(), projecting));
        recur(recurrent);
        CUDA_CHECK(cudaStreamWaitEvent(recurrent, projected.get(), 0));
    };
    const double beside       = milliseconds([&] { pair(first.get(), second.get()); });
    const double beside_first = milliseconds([&] { pair(raised.get(), second.get()); });
    std::printf("prefill beside itself: recurrence %.3f ms, projections %.3f ms, beside each other "
                "%.3f ms, recurrence first %.3f ms\n",
                recurrence, projection, beside, beside_first);

    // One sub-chunk in `pieces`: its inputs on the first stream, its recurrence on `recurrent`.
    const auto cut = [&](int pieces, cudaStream_t recurrent) {
        const std::int32_t columns = kChunk / pieces;
        const bool apart           = recurrent != first.get();
        for (std::int32_t begin = 0; begin < kChunk; begin += columns) {
            const auto part = [&](const Tensor& whole, int dimension) {
                return whole.slice(dimension, begin, columns);
            };
            const Tensor inputs = part(x, 1);
            Tensor qkv_part     = part(qkv, 1);
            Tensor gate_part    = part(gates, 1);
            const Tensor q      = part(query, 2);
            const Tensor k      = part(key, 3);
            const Tensor v      = part(value, 3);
            Tensor q_rows(q.data, DType::BF16, {Geometry::gdp_query_rows, columns});
            Tensor k_rows(k.data, DType::BF16, {Geometry::gdp_key_rows, columns});
            Tensor v_rows(v.data, DType::BF16, {Geometry::gdp_value_rows, columns});
            ops::linear(inputs, gdp->gate_decay_beta, gate_part, ops::LinearPolicy::AllowA8,
                        workspace, first.get());
            ops::linear(inputs, gdp->query_key_value, qkv_part, ops::LinearPolicy::AllowA8,
                        workspace, first.get());
            ops::causal_conv1d_silu_split(qkv_part, gdp->convolution, window, q_rows, k_rows,
                                          v_rows, first.get());
            if (apart) {
                // A wait takes the event's latest record, so one event serves every piece.
                CUDA_CHECK(cudaEventRecord(projected.get(), first.get()));
                CUDA_CHECK(cudaStreamWaitEvent(recurrent, projected.get(), 0));
            }
            Tensor out_part = part(out, 2);
            ops::gated_delta_product(q, k, v, part(decay, 1), part(beta, 2), state, out_part,
                                     recurrent);
        }
        if (apart) {
            CUDA_CHECK(cudaEventRecord(begun.get(), recurrent));
            CUDA_CHECK(cudaStreamWaitEvent(first.get(), begun.get(), 0));
        }
    };
    std::printf("prefill in pieces: whole %.3f ms", milliseconds([&] { cut(1, first.get()); }));
    for (const int pieces : {2, 4, 8}) {
        std::printf(", %d %.3f ms", pieces, milliseconds([&] { cut(pieces, raised.get()); }));
    }
    std::printf("\n");
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    // Before the first CUDA call. The two Forwards and their stand-ins use 14 streams, and streams
    // that share one of the default 8 hardware queues wait for each other without need.
    if (setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0) != 0) {
        std::perror("setenv");
        return 1;
    }
    std::printf("CUDA_DEVICE_MAX_CONNECTIONS=%s\n", std::getenv("CUDA_DEVICE_MAX_CONNECTIONS"));
    const char* weights = std::getenv("NINFER_MISTRAL5_NANO_WEIGHTS");
    if (weights == nullptr || *weights == '\0') {
        std::cout << "skip: set NINFER_MISTRAL5_NANO_WEIGHTS\n";
        return 77;
    }
    std::string_view only;
    if (argc == 3 && std::string_view(argv[1]) == "--cell") {
        only = argv[2];
    } else if (argc != 1) {
        std::cerr << "usage: " << argv[0] << " [--cell NAME]\n";
        return 2;
    }
    try {
        using ninfer::StreamPriority;
        constexpr auto kLow  = StreamPriority::Lowest;
        constexpr auto kMid  = StreamPriority::Raised;
        constexpr auto kHigh = StreamPriority::Highest;
        // The first is how a Forward runs today; its runs alone are the reference of every cell.
        constexpr std::array kSetups{
            Setup{"equal", kLow, kHigh, kLow, kHigh},
            Setup{"decode-first", kMid, kHigh, kLow, kLow},
            Setup{"prefill-first", kLow, kLow, kMid, kHigh},
            Setup{"r9700,equal", kLow, kHigh, kLow, kHigh, 0, false, true},
            Setup{"r9700,decode-first", kMid, kHigh, kLow, kLow, 0, false, true},
            Setup{"r9700,prefill-first", kLow, kLow, kMid, kHigh, 0, false, true},
            // Last, since a CUDA failure on limited SMs ends the program.
            Setup{"decode-first,prefill-136", kMid, kHigh, kLow, kLow, 136},
            Setup{"decode-first,prefill-104", kMid, kHigh, kLow, kLow, 104},
            Setup{"decode-first,prefill-72", kMid, kHigh, kLow, kLow, 72},
            Setup{"apart,prefill-104", kMid, kHigh, kLow, kLow, 104, true},
            Setup{"r9700,prefill-104", kMid, kHigh, kLow, kLow, 104, false, true},
        };
        ninfer::DeviceContext device(0);
        const ninfer::artifact::Reader reader(weights);
        const LoadedModel model(reader, device);
        constexpr std::int32_t kContext = kPrefillStart + kChunks * kChunk;
        State state(kLanes, kContext,
                    std::int64_t{kDecodeLanes} * (kDecodeStart + kDecodeRoom) + kContext,
                    MtpExecution::Enabled);
        std::size_t free_bytes  = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const std::size_t usable = free_bytes > kSpareBytes ? free_bytes - kSpareBytes : 0;
        const auto per_layer     = static_cast<std::int32_t>(
            std::min<std::size_t>(usable / ExpertResidency::kRecordBytes / Geometry::routed_layers,
                                  ExpertResidency::kExperts));
        if (per_layer < 1) { throw std::runtime_error("too little device memory for records"); }
        SharedRecords records(model.expert_records(), per_layer);
        std::printf("%d records a layer in device memory\n", per_layer);

        ninfer::targets::mistral5::ExpertPlacement placement{
            .home = std::vector(static_cast<std::size_t>(ExpertResidency::kRecords),
                                ninfer::targets::mistral5::ExpertHome::Primary),
            .host_copy =
                std::vector<bool>(static_cast<std::size_t>(ExpertResidency::kRecords), false)};
        std::mt19937 rng(3);
        for (std::size_t record = 0; record < static_cast<std::size_t>(kTrunkRecords); ++record) {
            if (rng() < kHelperShare * static_cast<double>(std::mt19937::max())) {
                placement.home[record] = helper_home(0);
            }
        }

        measure_self_overlap(model);

        bool passed = true;
        std::optional<Start> start;
        std::optional<Alone> alone;
        for (const Setup& setup : kSetups) {
            if (alone && !only.empty() && setup.name != only) { continue; }
            try {
                Pair pair(model, state, placement, setup);
                if (!start) {
                    start.emplace(
                        make_start(state, pair.prefill, records, pair.prefill_stream.get()));
                    // Once unmeasured: first launches and page faults.
                    static_cast<void>(measure_alone(pair, state, *start, records));
                }
                if (pair.partition) {
                    std::printf("%s: %u SMs, %u apart\n", std::string(setup.name).c_str(),
                                pair.partition->sms(ninfer::SmPartition::Side::Limited),
                                pair.partition->sms(ninfer::SmPartition::Side::Rest));
                }
                // Each setup's own runs alone show what its placement costs without company.
                Alone own = measure_alone(pair, state, *start, records);
                print_alone(setup.name, own);
                if (!alone) { alone.emplace(std::move(own)); }
                if (!only.empty() && setup.name != only) { continue; }
                for (std::size_t c = 0; c < kRows.size(); ++c) {
                    passed = run_cell(setup, pair, state, *start, records, *alone, c) && passed;
                }
            } catch (const std::runtime_error& error) {
                // The device or driver may refuse a partition.
                if (setup.prefill_sms == 0) { throw; }
                std::printf("%s: failed: %s\n", std::string(setup.name).c_str(), error.what());
                passed = false;
            }
        }
        // The first setup alone once more: a difference from its first line is drift of the clocks.
        {
            Pair pair(model, state, placement, kSetups.front());
            print_alone("again", measure_alone(pair, state, start.value(), records));
        }
        std::cout << (passed ? "OK" : "FAIL") << " mistral5_nano overlap\n";
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
