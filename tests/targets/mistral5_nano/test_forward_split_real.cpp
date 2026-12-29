// The forward pass with expert helpers, on the RTX 5090 alone and the real artifact: a stand-in for
// the helpers (runtime/expert_helpers.h) computes their experts with the same Ops, so that only the
// split itself is under test: which experts leave the card per layer, the order of the calls, the
// join and the failure paths.
//
// Every variant repeats the reference's calls, made without a helper: prompts of one to four
// sub-chunks (the last one of 17 columns once), one of natural text, and speculative rounds of 1 to
// 48 packed columns.
//
//   none-1          A helper at which no expert is at home.
//   exact-1, -2     Two of three trunk experts are at home on one or two helpers, another set in
//                   every layer, and the rounds' published masks leave out a fifth of them, as
//                   mirrors do. The stand-in answers so that the join gives what the Op without a
//                   split gives for the same inputs. It proves which experts the primary computed,
//                   from which inputs, and every join of every sub-chunk. In the same pass the
//                   sums a helper would return are joined on the host, layer by layer, and may
//                   differ from the Op without a split by the rounding of one sum.
//   reference again The reference's calls once more.
//
// Each must give the reference's results bit for bit. No pass with a helper's own sums is judged:
// they round about one of a million elements differently, and no limit on the outcome is honest. On
// the repeated prompts one element moved by one BF16 step in the first layer changed the columns
// behind it by 0.2 to 0.5 on average and tail logits by up to 0.31 of the largest; without any
// helper, the last 33 columns of 4,113 as a chunk of their own changed a column by 0.88, and by
// 0.35 in natural text. A wrong expert can change less than that. The two halves of the exact
// passes together leave nothing but rounding.
//
// The stand-in accepts only what a real helper can serve: it computes its experts of the layer it
// is told, whatever Forward's masks say; it compares the masks it was handed with that set; its
// expert table must be the one prepared for that layer; and in prefill every send of a layer must
// precede the layer's first receive. A mask row, layer number or home taken from the wrong layer
// fails one of these or the numbers.
//
//   dropped-mirror  The primary reads its experts from the adaptive cache (ExpertCacheResidency),
//                   and a round's demand reads take the slots of mirrors of an earlier layer. The
//                   homes are chosen from observed routes, so that this happens: the case fails if
//                   no mirror was dropped, or if the next round routes none of those. Every
//                   round is close to the model without a helper, and bit for bit the round with
//                   the same split whose primary reads every record from a static store. That
//                   comparison is sharp enough for one expert: with one left out by both cards, or
//                   computed by both, it must differ, and the mask comparison must refuse both.
//   throw           A helper that throws in mid-round: the exception reaches the caller, and drain
//                   cancels the round before it returns.
//   nonfinite       A NaN in one partial sum makes the call throw instead of returning a result.
//   refused         A home on a helper that does not exist, and a mask beyond a helper's homes.
//
// Exit 77 when NINFER_MISTRAL5_NANO_WEIGHTS is unset.

#include "targets/mistral5/impl/runtime/expert_cache_residency.h"
#include "targets/mistral5/impl/runtime/expert_residency.h"
#include "targets/mistral5/impl/runtime/forward.h"
#include "targets/mistral5/impl/runtime/state.h"

#include NINFER_MISTRAL5_LEAF_MODEL

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/cuda_handles.h"
#include "core/device.h"
#include "ninfer/ops/moe_experts.h"
#include "targets/qwen3_6/impl/frontend/tokenizer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace ops = ninfer::ops;
using namespace ninfer::targets::mistral5_nano;
using ninfer::DType;
using ninfer::Tensor;

constexpr std::int32_t kLatent   = Geometry::moe.hidden;
constexpr std::int32_t kTopK     = Geometry::moe.top_k;
constexpr std::int32_t kSubs     = Forward::kMaxChunkTokens / Forward::kSubChunkTokens;
constexpr std::int32_t kLayers   = Geometry::moe_blocks;
constexpr std::int32_t kContext  = Forward::kMaxChunkTokens + 64;
constexpr std::int32_t kMaskWord = ops::kMoeExpertMaskWords;
// The stand-in delays the join of this layer's first answer by more than its next two answers take.
// It does so with a host function, and CUDA may run those of different streams one after another,
// so the layer's answers in such a prompt are not compared on the host: they would wait as well.
constexpr std::uint32_t kLateJoinLayer = 1;
constexpr std::chrono::milliseconds kLateJoin{100};
// As in test_program_real.cpp, for the dropped-mirror case's rounds of one column: a step's largest
// logit difference against its largest logit.
constexpr double kRelativeBound = 0.02;
// Device memory left beside the residency for the stand-in's buffers and the next Forward's masks.
constexpr std::size_t kSpareBytes = std::size_t{2} << 30;
constexpr std::int32_t kHostSlots = 2600; // about 8 GiB
// For the dropped-mirror case's ExpertCacheResidency: the drafter's 512 records and about 35 more.
constexpr std::size_t kCacheBytes = std::size_t{2} << 30;

// A chat prompt from the S1 reference set; the other prompts are its prefixes and repetitions.
constexpr std::array<std::int32_t, 45> kPrompt{
    1,     36,    3745,   69242, 1322,   7435, 1719,   1449,  1557,  1418,  34037, 23665,
    37,    3,     212988, 1376,  1263,   2092, 79057,  11564, 1263,  57031, 32016, 1721,
    51720, 14469, 1320,   1263,  214051, 2936, 11733,  27177, 36177, 3974,  2906,  1721,
    4609,  1913,  1046,   11624, 1263,   9210, 180486, 1046,  4};
constexpr std::array<std::int32_t, 4> kPrompts{
    300, Forward::kSubChunkTokens + 17, 3 * Forward::kSubChunkTokens - 5, Forward::kMaxChunkTokens};

// The repeated prompt that the natural one is as long as: its last sub-chunk of 17 columns is the
// only prefill of the long prompts with FP32 contributions (kMoeFp32ContributionMaxTokens).
constexpr std::size_t kNaturalLike = 1;

struct RoundShape {
    std::int32_t rows;
    std::int32_t drafts;
};

constexpr std::array kRounds{RoundShape{1, 0}, RoundShape{1, 3},  RoundShape{3, 1},
                             RoundShape{5, 2}, RoundShape{12, 3}, RoundShape{16, 2},
                             RoundShape{24, 1}};

using Bits = std::vector<std::uint16_t>;

// Everything one pass over the calls returns, in call order.
struct Results {
    std::vector<Bits> logits;  // tail logits after every prompt and every row's round
    std::vector<Bits> hidden;  // of every long prompt
    std::vector<float> packet; // tokens, counts and log probabilities of the rounds
};

std::uint16_t bf16_bits(float v) {
    std::uint32_t word = 0;
    std::memcpy(&word, &v, sizeof(word));
    // To nearest, ties to even; a carry moves into the exponent.
    return static_cast<std::uint16_t>((word + 0x7fffU + ((word >> 16) & 1U)) >> 16);
}

float value(std::uint16_t bits) {
    const std::uint32_t word = std::uint32_t{bits} << 16;
    float out                = 0.0F;
    std::memcpy(&out, &word, sizeof(out));
    return out;
}

Bits read_back(const Tensor& tensor, cudaStream_t stream) {
    Bits host(static_cast<std::size_t>(tensor.numel()));
    CUDA_CHECK(
        cudaMemcpyAsync(host.data(), tensor.data, tensor.bytes(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return host;
}

// The residency behind the Forward, remembering what it prepared last for the stand-in and what the
// latest round routed. With `cache` set the Forward reads its experts from there, and only the
// stand-in from the residency.
class WatchedStore final : public RoutedExpertStore {
public:
    explicit WatchedStore(ExpertResidency& residency) : residency_(residency) {}

    PreparedExperts prepare(std::int32_t layer, std::span<const std::int32_t> ids,
                            ExpertTraffic traffic, cudaStream_t compute) override {
        if (traffic == ExpertTraffic::Decode && layer < kLayers) {
            round_routes.at(static_cast<std::size_t>(layer)) = {ids.begin(), ids.end()};
        }
        prepared       = residency_.prepare(layer, ids, traffic, compute);
        prepared_layer = layer;
        CUDA_CHECK(cudaEventRecord(table_ready.get(), compute));
        return cache != nullptr ? cache->prepare(layer, ids, traffic, compute) : prepared;
    }

    void reclaim(std::span<const std::int32_t> extents, cudaStream_t compute) override {
        residency_.reclaim(extents, compute);
    }

    void return_extents(std::span<const std::int32_t> extents, cudaStream_t compute) override {
        residency_.return_extents(extents, compute);
    }

    PreparedExperts prepared;
    std::int32_t prepared_layer = -1;
    // The table of the latest prepare is written, on that call's stream, always into the same
    // memory. A real helper has its own records; the stand-in reads these, on another stream.
    ninfer::CudaEvent table_ready{cudaEventDisableTiming};
    std::array<std::set<std::int32_t>, kLayers> round_routes;
    ExpertCacheResidency* cache = nullptr;

private:
    ExpertResidency& residency_;
};

using MaskTable = std::vector<std::uint32_t>; // kExpertMaskTableWords words, bit set = computed

// The host's part of an exact answer: planes [T][768] of one request, read back in stream
// order, and what the comparisons found. A host function of the stream works on it.
struct SumCheck {
    static constexpr std::size_t kElements =
        std::size_t{Forward::kSubChunkTokens} * std::size_t{kLatent};

    struct Request {
        SumCheck* check      = nullptr;
        std::size_t columns  = 0;
        std::size_t helpers  = 0;
        std::uint32_t layer  = 0;
        std::uint32_t sub    = 0;
        std::uint32_t passes = 0; // rounds and prompts begun before this one
    };

    ninfer::PinnedHostBuffer minus_local{kElements * sizeof(float)};
    ninfer::PinnedHostBuffer whole{kElements * sizeof(float)};
    std::array<ninfer::PinnedHostBuffer, 2> sums{
        ninfer::PinnedHostBuffer{kElements * sizeof(float)},
        ninfer::PinnedHostBuffer{kElements * sizeof(float)}};
    std::array<Request, std::size_t{kLayers} * kSubs> requests;
    std::int64_t elements = 0;
    std::int64_t rounded  = 0; // elements the split rounds to another value
    std::int64_t wrong    = 0; // elements further off than rounding explains

    // Joins the helpers' sums as moe_expert_join does and compares with the unsplit sum. Two orders
    // of adding ten FP32 terms differ by a few FP32 roundings of the column's largest terms, and
    // their BF16 roundings by at most one step more.
    static void compare(void* argument) noexcept {
        const Request& request = *static_cast<const Request*>(argument);
        SumCheck& check        = *request.check;
        const auto plane       = [](const ninfer::PinnedHostBuffer& buffer) {
            return static_cast<const float*>(buffer.data());
        };
        const float* const minus = plane(check.minus_local);
        const float* const whole = plane(check.whole);
        for (std::size_t c = 0; c < request.columns; ++c) {
            float scale = 0.0F;
            for (std::size_t i = c * kLatent; i < (c + 1) * kLatent; ++i) {
                scale = std::max({scale, std::abs(minus[i]), std::abs(whole[i])});
                for (std::size_t h = 0; h < request.helpers; ++h) {
                    scale = std::max(scale, std::abs(plane(check.sums[h])[i]));
                }
            }
            for (std::size_t i = c * kLatent; i < (c + 1) * kLatent; ++i) {
                float sum = -minus[i];
                for (std::size_t h = 0; h < request.helpers; ++h) {
                    sum += plane(check.sums[h])[i];
                }
                const float got  = value(bf16_bits(sum));
                const float want = value(bf16_bits(whole[i]));
                if (got == want) { continue; }
                ++check.rounded;
                const float step = std::ldexp(std::max(std::abs(got), std::abs(want)), -7);
                if (std::abs(got - want) <= step + std::ldexp(scale, -20)) { continue; }
                if (check.wrong++ == 0) {
                    std::snprintf(check.text.data(), check.text.size(),
                                  "pass %u, layer %u, sub-chunk %u, column %zu, row %zu: %g for %g",
                                  request.passes, request.layer, request.sub, c, i % kLatent,
                                  static_cast<double>(got), static_cast<double>(want));
                }
            }
        }
        check.elements += static_cast<std::int64_t>(request.columns) * kLatent;
    }

    std::array<char, 160> text{}; // of the first wrong element
};

// One or two helpers computed on the RTX 5090.
class StandInHelpers final : public ExpertHelpers {
public:
    enum class Fault : std::uint8_t { None, Throw, NonFinite };

    // What a request is answered with. Own: each helper's sums. Exact: two partial sums, minus the
    // primary's own and then that of all experts, so that the join gives the unsplit Op's output
    // bit for bit if the primary computed what it should (but for the sign of a zero).
    enum class Answer : std::uint8_t { Own, Exact };

    StandInHelpers(const ModelView& model, const WatchedStore& store, std::vector<MaskTable> homes)
        : store_(store), prefill_sets_(homes), round_sets_(std::move(homes)),
          matrix_scales_(first_moe(model).matrix_scales),
          workspace_(ops::moe_experts_workspace_capacity_bytes(
              Geometry::moe, Forward::kSubChunkTokens, ops::MoeActivationProfile::A16)),
          memory_(memory_bytes(prefill_sets_.size())),
          seen_(sizeof(std::uint32_t) * seen_words(prefill_sets_.size())) {
        for (Request& request : requests_) {
            request.x       = memory_.alloc(DType::BF16, {kLatent, Forward::kSubChunkTokens});
            request.ids     = memory_.alloc(DType::I32, {kTopK, Forward::kSubChunkTokens});
            request.weights = memory_.alloc(DType::FP32, {kTopK, Forward::kSubChunkTokens});
        }
        for (std::size_t h = 0; h < count(); ++h) {
            for (Answers& answers : answers_) {
                answers.sums.push_back(
                    memory_.alloc(DType::FP32, {kLatent, Forward::kSubChunkTokens}));
            }
            prefill_device_.push_back(memory_.alloc(DType::I32, {kMaskWord, kLayers}));
            round_device_.push_back(memory_.alloc(DType::I32, {kMaskWord, kLayers}));
        }
        upload(prefill_sets_, prefill_device_);
        upload(round_sets_, round_device_);
    }

    // Before the first round, and with the round masks already set.
    void answer_with(Answer answer) {
        answer_ = answer;
        if (answer == Answer::Own) { return; }
        exact_.emplace(exact_bytes());
        check_ = std::make_unique<SumCheck>();
        for (Answers& answers : answers_) {
            answers.minus_local = exact_->alloc(DType::FP32, {kLatent, Forward::kSubChunkTokens});
            answers.whole       = exact_->alloc(DType::FP32, {kLatent, Forward::kSubChunkTokens});
        }
        // The third scale multiplies every contribution last, so its sign is the sum's.
        std::vector<float> scales(static_cast<std::size_t>(matrix_scales_.numel()));
        CUDA_CHECK(cudaMemcpy(scales.data(), matrix_scales_.data, matrix_scales_.bytes(),
                              cudaMemcpyDeviceToHost));
        for (std::size_t e = 2; e < scales.size(); e += 3) { scales[e] = -scales[e]; }
        minus_scales_ = exact_->alloc(DType::FP32, {matrix_scales_.ne[0], matrix_scales_.ne[1]});
        CUDA_CHECK(cudaMemcpy(minus_scales_.data, scales.data(), minus_scales_.bytes(),
                              cudaMemcpyHostToDevice));
        all_experts_ = exact_->alloc(DType::I32, {kMaskWord});
        CUDA_CHECK(cudaMemset(all_experts_.data, 0xff, all_experts_.bytes()));
        std::vector<Tensor> local{exact_->alloc(DType::I32, {kMaskWord, kLayers}),
                                  exact_->alloc(DType::I32, {kMaskWord, kLayers})};
        upload({complement(prefill_sets_), complement(round_sets_)}, local);
        local_prefill_ = local[0];
        local_round_   = local[1];
    }

    // The comparisons of an Exact answer; complete once the last round has ended.
    [[nodiscard]] const SumCheck& check() const { return *check_; }

    enum class MaskCheck : std::uint8_t { Compare, Ignore };

    // Ignore lets a set differ from Forward's masks, for results that must come out wrong.
    void set_round_masks(std::vector<MaskTable> sets, MaskCheck check = MaskCheck::Compare) {
        round_sets_  = std::move(sets);
        round_check_ = check;
        upload(round_sets_, round_device_);
    }

    [[nodiscard]] const std::vector<MaskTable>& homes() const noexcept { return prefill_sets_; }

    void inject(Fault fault) noexcept { fault_ = fault; }

    [[nodiscard]] bool cancelled() const noexcept { return cancelled_; }

    [[nodiscard]] std::size_t count() const noexcept override { return prefill_sets_.size(); }

    [[nodiscard]] std::int64_t bank_records(std::size_t) const override { return 0; }

    void load(const ExpertRecordFile&, const ninfer::targets::mistral5::ExpertPlacement&) override {
    }

    [[nodiscard]] bool check_banks() override { return false; }

    void begin_round(std::uint32_t tokens, cudaStream_t stream, cudaStream_t) override {
        expect(tokens >= 1 && tokens <= static_cast<std::uint32_t>(kMaxRoundColumns),
               "the round's width");
        begin(1, stream);
        prefill_ = false;
    }

    void send(std::uint32_t layer, const Tensor& x, const Tensor& ids, const Tensor& weights,
              std::span<const Tensor> elsewhere, cudaStream_t side) override {
        expect(open_ && !prefill_, "a decode send outside a decode round");
        select(0, ids, weights, elsewhere, side);
        send_inputs(layer, 0, x, side);
    }

    std::span<const ops::MoeHelperPartial> receive(std::uint32_t layer, std::uint32_t tokens,
                                                   cudaStream_t stream) override {
        expect(open_ && !prefill_, "a decode receive outside a decode round");
        return compute(layer, 0, tokens, stream);
    }

    void begin_prefill(std::uint32_t sub_chunks, cudaStream_t stream, cudaStream_t link,
                       cudaStream_t answers) override {
        expect(sub_chunks >= 1 && sub_chunks <= kSubs, "the prefill round's sub-chunks");
        expect(answers != stream && answers != link, "the stream of the answers");
        begin(sub_chunks, stream);
        prefill_ = true;
    }

    void select_prefill(std::uint32_t sub_chunk, const Tensor& ids, const Tensor& weights,
                        std::span<const Tensor> elsewhere, cudaStream_t side) override {
        expect(open_ && prefill_ && sub_chunk < sub_chunks_, "a prefill selection");
        select(sub_chunk, ids, weights, elsewhere, side);
    }

    void send_prefill(std::uint32_t layer, std::uint32_t sub_chunk, const Tensor& x,
                      cudaStream_t link) override {
        expect(open_ && prefill_ && sub_chunk < sub_chunks_, "a prefill send");
        send_inputs(layer, sub_chunk, x, link);
    }

    std::span<const ops::MoeHelperPartial> receive_prefill(std::uint32_t layer,
                                                           std::uint32_t sub_chunk,
                                                           std::uint32_t tokens,
                                                           cudaStream_t answers) override {
        expect(open_ && prefill_, "a prefill receive outside a prefill round");
        CUDA_CHECK(cudaStreamWaitEvent(answers, store_.table_ready.get(), 0));
        if (late_join(layer) && sub_chunk == 0) {
            // Holds up the join of this answer until the one after next could have replaced it. If
            // that one does not wait for the join, the join reads its sums.
            CUDA_CHECK(cudaLaunchHostFunc(
                stream_, [](void*) { std::this_thread::sleep_for(kLateJoin); }, nullptr));
        }
        return compute(layer, sub_chunk, tokens, answers);
    }

    void finish(ExpertTraffic traffic) override {
        expect(prefill_ == (traffic == ExpertTraffic::Prefill), "the kind of the finished round");
        expect(open_, "a finish without a round");
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        open_ = false;
        expect(received_ == kLayers * sub_chunks_ && sent_ == received_,
               "a round that did not cover every layer once");
        if (!prefill_ && round_check_ == MaskCheck::Ignore) { return; }
        const std::vector<MaskTable>& sets = prefill_ ? prefill_sets_ : round_sets_;
        for (std::uint32_t request = 0; request < received_; ++request) {
            const std::size_t layer = request / sub_chunks_;
            for (std::size_t h = 0; h < count(); ++h) {
                const std::uint32_t* const seen = seen_mask(request, h);
                for (std::size_t w = 0; w < kMaskWord; ++w) {
                    expect(seen[w] == ~sets[h][layer * kMaskWord + w],
                           "the mask of layer " + std::to_string(layer));
                }
            }
        }
    }

    void cancel_and_drain(ExpertTraffic) noexcept override {
        cancelled_ = cancelled_ || open_;
        open_      = false;
    }

private:
    struct Request {
        Tensor x, ids, weights;
        std::int32_t tokens = 0;
    };

    // One answer buffer. As in a real helper, the answer after next overwrites it, so a join that
    // reads too late gives other numbers.
    struct Answers {
        std::vector<Tensor> sums;  // per helper
        Tensor minus_local, whole; // of an Exact answer
        std::vector<ops::MoeHelperPartial> partials;
    };

    // Whether the present round delays a join of `layer`: only with an answer that would reuse the
    // buffer of the first.
    [[nodiscard]] bool late_join(std::uint32_t layer) const noexcept {
        return prefill_ && layer == kLateJoinLayer && sub_chunks_ > kPrefillAnswers;
    }

    static const MoeWeights& first_moe(const ModelView& model) {
        for (std::int32_t block = 0; block < Geometry::blocks; ++block) {
            if (Geometry::ffn(block) == FfnKind::Moe) {
                return model.blocks.at(static_cast<std::size_t>(block)).moe;
            }
        }
        throw std::logic_error("the model has no MoE block");
    }

    static std::size_t memory_bytes(std::size_t helpers) {
        constexpr std::size_t kColumns = Forward::kSubChunkTokens;
        constexpr std::size_t kSlack   = 4096;
        const std::size_t request      = kColumns * (kLatent * 2 + kTopK * 8) + kSlack;
        const std::size_t helper       = kPrefillAnswers * (kColumns * kLatent * 4 + kSlack) +
                                         2 * kExpertMaskTableWords * sizeof(std::uint32_t) + kSlack;
        return kSubs * request + helpers * helper;
    }

    static std::size_t seen_words(std::size_t helpers) {
        return std::size_t{kLayers} * kSubs * helpers * kMaskWord;
    }

    static void expect(bool right, const std::string& what) {
        if (!right) { throw std::logic_error("stand-in helper: " + what + " is wrong"); }
    }

    static void upload(const std::vector<MaskTable>& sets, std::vector<Tensor>& device) {
        for (std::size_t h = 0; h < sets.size(); ++h) {
            CUDA_CHECK(cudaMemcpy(device[h].data, sets[h].data(), device[h].bytes(),
                                  cudaMemcpyHostToDevice));
        }
    }

    [[nodiscard]] std::uint32_t* seen_mask(std::size_t request, std::size_t helper) const {
        return static_cast<std::uint32_t*>(seen_.data()) + (request * count() + helper) * kMaskWord;
    }

    void begin(std::uint32_t sub_chunks, cudaStream_t stream) {
        expect(!open_, "a round inside a round");
        open_       = true;
        sub_chunks_ = sub_chunks;
        stream_     = stream;
        sent_ = selected_ = received_ = 0;
        ++passes_;
    }

    void select(std::uint32_t sub_chunk, const Tensor& ids, const Tensor& weights,
                std::span<const Tensor> elsewhere, cudaStream_t side) {
        expect(elsewhere.size() == count(), "the number of masks");
        expect(selected_ % sub_chunks_ == sub_chunk, "the order of the selections");
        Request& request = requests_.at(sub_chunk);
        request.tokens   = ids.ne[1];
        copy(ids, request.ids, side);
        copy(weights, request.weights, side);
        for (std::size_t h = 0; h < count(); ++h) {
            CUDA_CHECK(cudaMemcpyAsync(seen_mask(selected_, h), elsewhere[h].data,
                                       kMaskWord * sizeof(std::uint32_t), cudaMemcpyDeviceToHost,
                                       side));
        }
        ++selected_;
    }

    void send_inputs(std::uint32_t layer, std::uint32_t sub_chunk, const Tensor& x,
                     cudaStream_t link) {
        expect(sent_ == layer * sub_chunks_ + sub_chunk && selected_ > sent_ &&
                   received_ == layer * sub_chunks_,
               "the order of the sends");
        expect(x.ne[1] == requests_.at(sub_chunk).tokens, "a request's width");
        copy(x, requests_.at(sub_chunk).x, link);
        ++sent_;
    }

    static void copy(const Tensor& from, const Tensor& to, cudaStream_t stream) {
        CUDA_CHECK(
            cudaMemcpyAsync(to.data, from.data, from.bytes(), cudaMemcpyDeviceToDevice, stream));
    }

    std::span<const ops::MoeHelperPartial> compute(std::uint32_t layer, std::uint32_t sub_chunk,
                                                   std::uint32_t tokens, cudaStream_t stream) {
        // Every request of the layer has been sent.
        expect(received_ == layer * sub_chunks_ + sub_chunk && sent_ == (layer + 1) * sub_chunks_,
               "the order of the receives");
        expect(store_.prepared_layer == static_cast<std::int32_t>(layer),
               "the layer of the expert table");
        const Request& request = requests_.at(sub_chunk);
        expect(request.tokens == static_cast<std::int32_t>(tokens), "a receive's width");
        if (fault_ == Fault::Throw && layer == kLayers / 2) {
            throw std::runtime_error("injected helper failure");
        }
        Answers& answers = answers_.at(sub_chunk % kPrefillAnswers);
        answers.partials.clear();
        for (std::size_t h = 0; h < count(); ++h) {
            const Tensor& sets = (prefill_ ? prefill_device_ : round_device_)[h];
            const Tensor own(static_cast<std::uint32_t*>(sets.data) +
                                 static_cast<std::size_t>(layer) * kMaskWord,
                             DType::I32, {kMaskWord});
            Tensor sums = answers.sums[h].slice(1, 0, request.tokens);
            partial(request, matrix_scales_, own, sums, stream);
            if (fault_ == Fault::NonFinite && layer == kLayers / 2 && h + 1 == count()) {
                // All bits set is a NaN.
                CUDA_CHECK(cudaMemsetAsync(sums.data, 0xff, sizeof(float), stream));
            }
            answers.partials.push_back({.sums = sums, .column_of_token = Tensor()});
        }
        if (answer_ != Answer::Own) { answer_exactly(layer, sub_chunk, request, answers, stream); }
        ++received_;
        return answers.partials;
    }

    void answer_exactly(std::uint32_t layer, std::uint32_t sub_chunk, const Request& request,
                        Answers& answers, cudaStream_t stream) {
        const Tensor& sets = prefill_ ? local_prefill_ : local_round_;
        const Tensor local(static_cast<std::uint32_t*>(sets.data) +
                               static_cast<std::size_t>(layer) * kMaskWord,
                           DType::I32, {kMaskWord});
        Tensor minus = answers.minus_local.slice(1, 0, request.tokens);
        Tensor whole = answers.whole.slice(1, 0, request.tokens);
        partial(request, minus_scales_, local, minus, stream);
        partial(request, matrix_scales_, all_experts_, whole, stream);

        const auto deliver = [&] {
            answers.partials = {{.sums = minus, .column_of_token = Tensor()},
                                {.sums = whole, .column_of_token = Tensor()}};
        };
        if (late_join(layer)) {
            deliver();
            return;
        }
        SumCheck::Request& job = check_->requests.at(received_);
        job                    = {.check   = check_.get(),
                                  .columns = static_cast<std::size_t>(request.tokens),
                                  .helpers = count(),
                                  .layer   = layer,
                                  .sub     = sub_chunk,
                                  .passes  = passes_ - 1};
        const auto read        = [&](const ninfer::PinnedHostBuffer& to, const Tensor& from) {
            CUDA_CHECK(cudaMemcpyAsync(to.data(), from.data, from.bytes(), cudaMemcpyDeviceToHost,
                                       stream));
        };
        read(check_->minus_local, minus);
        read(check_->whole, whole);
        for (std::size_t h = 0; h < count(); ++h) {
            read(check_->sums[h], answers.partials[h].sums);
        }
        CUDA_CHECK(cudaLaunchHostFunc(stream, &SumCheck::compare, &job));
        deliver();
    }

    // The FP32 sums of the request's routes to `experts`, from the records prepared for the layer.
    void partial(const Request& request, const Tensor& scales, const Tensor& experts, Tensor& sums,
                 cudaStream_t stream) {
        const ops::MoeExpertBank bank{.expert_table         = store_.prepared.table,
                                      .matrix_scales        = scales,
                                      .f3_books             = {},
                                      .shared_record        = Tensor(),
                                      .shared_gate          = {},
                                      .shared_up            = {},
                                      .shared_down          = {},
                                      .shared_matrix_scales = Tensor()};
        const ninfer::WorkspaceArena::Scope scope = workspace_.scope();
        ops::moe_experts_local_partial(request.x.slice(1, 0, request.tokens),
                                       request.ids.slice(1, 0, request.tokens),
                                       request.weights.slice(1, 0, request.tokens), Tensor(), bank,
                                       ops::MoeActivationProfile::A16, experts, sums, workspace_,
                                       stream, store_.prepared.deferral_or_null());
    }

    // The experts in none of the sets.
    static MaskTable complement(const std::vector<MaskTable>& sets) {
        MaskTable rest(kExpertMaskTableWords, ~std::uint32_t{0});
        for (const MaskTable& set : sets) {
            for (std::size_t w = 0; w < rest.size(); ++w) { rest[w] &= ~set[w]; }
        }
        return rest;
    }

    static std::size_t exact_bytes() {
        constexpr std::size_t kSlack = 4096;
        return 2 * kPrefillAnswers * SumCheck::kElements * sizeof(float) +
               3 * std::size_t{Geometry::moe.experts} * sizeof(float) +
               (2 * kExpertMaskTableWords + kMaskWord) * sizeof(std::uint32_t) + kSlack;
    }

    const WatchedStore& store_;
    std::vector<MaskTable> prefill_sets_, round_sets_;
    Tensor matrix_scales_;
    ninfer::WorkspaceArena workspace_;
    ninfer::DeviceArena memory_;
    ninfer::PinnedHostBuffer seen_; // the masks Forward handed over, per request and helper
    std::array<Request, kSubs> requests_;
    std::array<Answers, kPrefillAnswers> answers_;
    std::vector<Tensor> prefill_device_, round_device_;
    cudaStream_t stream_   = nullptr;
    Fault fault_           = Fault::None;
    MaskCheck round_check_ = MaskCheck::Compare;
    bool open_             = false;
    bool prefill_          = false;
    bool cancelled_        = false;
    Answer answer_         = Answer::Own;
    std::optional<ninfer::DeviceArena> exact_; // the tensors of Exact answers
    std::unique_ptr<SumCheck> check_;
    Tensor minus_scales_, all_experts_, local_prefill_, local_round_;
    std::uint32_t passes_     = 0; // begun rounds and prompts
    std::uint32_t sub_chunks_ = 1;
    std::uint32_t selected_ = 0, sent_ = 0, received_ = 0; // requests of the open round
};

std::vector<std::int32_t> long_prompt(std::int32_t tokens) {
    std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens));
    for (std::size_t i = 0; i < ids.size(); ++i) {
        // Shifted by a few ids per repetition, so that the repetitions differ.
        const std::size_t repetition = i / kPrompt.size();
        ids[i] =
            kPrompt[i % kPrompt.size()] + static_cast<std::int32_t>(i == 0 ? 0 : repetition % 7);
    }
    return ids;
}

std::int32_t open_lane(State& state, std::int64_t reserve, cudaStream_t stream) {
    const std::optional<std::int32_t> lane = state.open(reserve, stream);
    if (!lane) { throw std::runtime_error("no lane"); }
    return *lane;
}

// The repeated prompts of kPrompts, then the documentation text at the length of kNaturalLike.
std::vector<std::vector<std::int32_t>> test_prompts(const LoadedModel& model) {
    std::vector<std::vector<std::int32_t>> prompts;
    for (const std::int32_t tokens : kPrompts) { prompts.push_back(long_prompt(tokens)); }
    const std::string path = NINFER_SOURCE_DIR "/docs/cli.md";
    std::ifstream file(path);
    const std::string text{std::istreambuf_iterator<char>(file), {}};
    const ninfer::targets::qwen3_6::frontend_internal::Tokenizer tokenizer(
        ninfer::targets::qwen3_6::frontend_internal::TekkenResources{
            .tekken_json = model.frontend_resources().tekken_json});
    const std::vector<int> ids = tokenizer.encode(text);
    const std::size_t tokens   = prompts.at(kNaturalLike).size();
    if (ids.size() < tokens) { throw std::runtime_error(path + " is missing or too short"); }
    std::vector<std::int32_t>& natural = prompts.emplace_back(ids.begin(), ids.begin() + tokens);
    natural.front()                    = kPrompt.front(); // the start token
    return prompts;
}

Results run_calls(Forward& forward, State& state, RoutedExpertStore& store,
                  std::span<const std::vector<std::int32_t>> prompts, cudaStream_t stream) {
    Results out;
    for (const std::vector<std::int32_t>& prompt : prompts) {
        const std::int32_t lane =
            open_lane(state, static_cast<std::int64_t>(prompt.size()) + 1, stream);
        const Tensor hidden = forward.prefill(lane, prompt, store, ChunkTail::Capture);
        out.hidden.push_back(read_back(hidden, stream));
        out.logits.push_back(read_back(state.tail_logits(lane), stream));
        state.close(lane, stream);
    }
    for (const RoundShape shape : kRounds) {
        const auto rows = static_cast<std::size_t>(shape.rows);
        std::vector<std::int32_t> lanes;
        std::vector<std::int32_t> anchors;
        for (std::size_t row = 0; row < rows; ++row) {
            // Rows of different lengths; the prompt's own next token is the anchor.
            const std::size_t length = kPrompt.size() - 1 - row;
            const std::int32_t lane =
                open_lane(state, static_cast<std::int64_t>(kPrompt.size()) + kVerifyWidth, stream);
            static_cast<void>(
                forward.prefill(lane, std::span(kPrompt).first(length), store, ChunkTail::Capture));
            lanes.push_back(lane);
            anchors.push_back(kPrompt[length]);
        }
        const std::vector<ops::SamplingConfig> configs(rows);
        const std::vector<std::int32_t> extents(rows, shape.drafts);
        const std::vector<std::int32_t> report(rows, 1);
        const std::vector<const ninfer::targets::qwen3_6::OutputSession*> outputs(rows, nullptr);
        const SpeculativeRows packet = forward.speculate(lanes, anchors, configs, shape.drafts,
                                                         extents, report, outputs, store);
        for (std::size_t row = 0; row < rows; ++row) {
            const std::int32_t count = packet.counts[row];
            out.packet.push_back(static_cast<float>(count));
            for (std::int32_t column = 0; column < count; ++column) {
                const std::size_t at =
                    row * static_cast<std::size_t>(packet.width) + static_cast<std::size_t>(column);
                out.packet.push_back(static_cast<float>(packet.tokens[at]));
                out.packet.push_back(packet.logprobs[at]);
            }
        }
        // One column per row, so that every variant's rows hold the same tokens.
        forward.settle_round(std::vector<std::int32_t>(rows, 1));
        for (const std::int32_t lane : lanes) {
            out.logits.push_back(read_back(state.tail_logits(lane), stream));
            state.close(lane, stream);
        }
    }
    return out;
}

int report(const std::string& name, bool right, const std::string& detail) {
    (right ? std::cout : std::cerr) << (right ? "ok " : "FAIL ") << name << ": " << detail << '\n';
    return right ? 0 : 1;
}

int compare_exact(const std::string& name, const Results& got, const Results& want) {
    return report(name + " prompts", got.hidden == want.hidden, "hidden states bit for bit") +
           report(name + " logits", got.logits == want.logits, "tail logits bit for bit") +
           report(name + " rounds", got.packet == want.packet, "tokens and log probabilities");
}

// The largest difference of two rows of logits as a share of the largest wanted one.
double logit_difference(const Bits& got, const Bits& want) {
    double scale = 0.0;
    double diff  = 0.0;
    for (std::size_t v = 0; v < want.size(); ++v) {
        const double w     = value(want[v]);
        const double error = std::abs(value(got[v]) - w);
        scale              = std::max(scale, std::abs(w));
        // Not std::max, which would drop a NaN.
        if (!(error <= diff)) { diff = error; }
    }
    return diff / scale;
}

double column_difference(const Bits& got, const Bits& want, std::size_t column) {
    double error = 0.0;
    double norm  = 0.0;
    for (std::size_t r = column * Geometry::hidden; r < (column + 1) * Geometry::hidden; ++r) {
        const double w = value(want[r]);
        const double d = value(got[r]) - w;
        error += d * d;
        norm += w * w;
    }
    return std::sqrt(error / norm);
}

// Where two passes part: per prompt its first differing column and the size of the differences, and
// every row of tail logits.
void describe(const std::string& name, const Results& got, const Results& want) {
    for (std::size_t i = 0; i < want.hidden.size(); ++i) {
        const std::size_t columns = want.hidden[i].size() / Geometry::hidden;
        std::size_t first = columns, differing = 0, worst_at = 0;
        double sum = 0.0, worst = 0.0, last = 0.0;
        for (std::size_t c = 0; c < columns; ++c) {
            last = column_difference(got.hidden[i], want.hidden[i], c);
            sum += last;
            if (last != 0.0) {
                first = std::min(first, c);
                ++differing;
            }
            if (!(last <= worst)) {
                worst    = last;
                worst_at = c;
            }
        }
        std::cout << "   " << name << " prompt of " << columns << ": " << differing
                  << " columns differ, the first " << first << "; mean "
                  << sum / static_cast<double>(columns) << ", largest " << worst << " at "
                  << worst_at << ", last column " << last << '\n';
    }
    std::cout << "   " << name << " logits:";
    for (std::size_t i = 0; i < want.logits.size(); ++i) {
        std::cout << (i == want.hidden.size() ? " | " : " ")
                  << logit_difference(got.logits[i], want.logits[i]);
    }
    std::cout << '\n';
}

ninfer::targets::mistral5::ExpertPlacement random_placement(std::size_t helpers, bool homes) {
    ninfer::targets::mistral5::ExpertPlacement placement;
    placement.home.assign(static_cast<std::size_t>(kRoutedRecords), ExpertHome::Primary);
    placement.host_copy.assign(placement.home.size(), false);
    std::mt19937 rng(20251223);
    for (std::size_t r = 0; homes && r < static_cast<std::size_t>(kTrunkRecords); ++r) {
        const std::uint32_t roll = rng();
        if (roll % 3 != 0) { placement.home[r] = helper_home(roll / 3 % helpers); }
    }
    return placement;
}

// What one row's round without drafts returns: the tail logits behind it, and its token, log
// probability and most probable tokens.
struct RoundOutput {
    Bits logits;
    std::vector<float> packet;

    friend bool operator==(const RoundOutput&, const RoundOutput&) = default;
};

// A fresh lane reads the prompt's first `length` tokens and one round appends the next.
// `after_round` runs when the round's results are there, before the lane advances.
template <class AfterRound>
RoundOutput run_round(Forward& forward, State& state, RoutedExpertStore& store, std::size_t length,
                      cudaStream_t stream, AfterRound&& after_round) {
    const std::int32_t lane =
        open_lane(state, static_cast<std::int64_t>(length) + kVerifyWidth, stream);
    try {
        static_cast<void>(
            forward.prefill(lane, std::span(kPrompt).first(length), store, ChunkTail::Capture));
        const std::array<std::int32_t, 1> lanes{lane};
        const std::array<std::int32_t, 1> anchors{kPrompt.at(length)};
        const std::array<ops::SamplingConfig, 1> configs{};
        const std::array<std::int32_t, 1> extents{0};
        const std::array<std::int32_t, 1> reported{1};
        const std::array<const ninfer::targets::qwen3_6::OutputSession*, 1> outputs{nullptr};
        const SpeculativeRows packet =
            forward.speculate(lanes, anchors, configs, 0, extents, reported, outputs, store);
        RoundOutput out;
        out.packet = {static_cast<float>(packet.tokens[0]), packet.logprobs[0]};
        out.packet.insert(out.packet.end(), packet.top_logprobs.begin(), packet.top_logprobs.end());
        after_round();
        forward.settle_round(std::array<std::int32_t, 1>{1});
        out.logits = read_back(state.tail_logits(lane), stream);
        state.close(lane, stream);
        return out;
    } catch (...) {
        forward.drain(Forward::DrainMode::Inference);
        state.close(lane, stream);
        throw;
    }
}

bool has(const MaskTable& mask, std::int32_t record) {
    const auto bit = static_cast<std::size_t>(record);
    return ((mask[bit / 32] >> (bit % 32)) & 1U) != 0;
}

MaskTable flipped(MaskTable mask, std::int32_t record) {
    const auto bit = static_cast<std::size_t>(record);
    mask[bit / 32] ^= std::uint32_t{1} << (bit % 32);
    return mask;
}

using RoundRoutes = std::array<std::set<std::int32_t>, kLayers>;

// Up to `count` records of `layer` that `routed` holds and `other` does not.
std::vector<std::int32_t> only_in(const RoundRoutes& routed, const RoundRoutes& other,
                                  std::int32_t layer, std::size_t count) {
    std::vector<std::int32_t> records;
    const auto l = static_cast<std::size_t>(layer);
    for (const std::int32_t expert : routed.at(l)) {
        if (records.size() < count && !other.at(l).contains(expert)) {
            records.push_back(layer * Geometry::moe.experts + expert);
        }
    }
    return records;
}

// The homes, all but a few on the helper, for two kinds of rounds A and B.
struct CacheHomes {
    ninfer::targets::mistral5::ExpertPlacement placement;
    std::vector<std::int32_t> mirrored; // helper records of one layer that A routes and B does not
    std::vector<std::int32_t> tail; // host records of a later layer that B routes and A does not
    std::int32_t primaries = 0;
};

constexpr std::size_t kMirrors = 4, kTailReads = 3;

CacheHomes choose_homes(const RoundRoutes& a, const RoundRoutes& b) {
    CacheHomes homes;
    std::int32_t layer = 0;
    for (; layer < kLayers && homes.mirrored.size() < kMirrors; ++layer) {
        homes.mirrored = only_in(a, b, layer, kMirrors);
    }
    for (; layer < kLayers && homes.tail.size() < kTailReads; ++layer) {
        homes.tail = only_in(b, a, layer, kTailReads);
    }
    if (homes.mirrored.size() < kMirrors || homes.tail.size() < kTailReads) {
        throw std::runtime_error("the two rounds route too similarly for the case");
    }
    auto& home = homes.placement.home;
    home.assign(static_cast<std::size_t>(kRoutedRecords), ExpertHome::Helper0);
    homes.placement.host_copy.assign(home.size(), false);
    // The drafter is always at home on the primary.
    std::fill(home.begin() + static_cast<std::ptrdiff_t>(kTrunkRecords), home.end(),
              ExpertHome::Primary);
    for (const std::int32_t record : homes.tail) {
        home[static_cast<std::size_t>(record)] = ExpertHome::Host;
    }
    for (const std::int32_t record : homes.mirrored) {
        homes.placement.host_copy[static_cast<std::size_t>(record)] = true;
    }
    // One expert of A in every layer, so that the primary computes something in each.
    for (std::int32_t l = 0; l < kLayers; ++l) {
        for (const std::int32_t expert : a.at(static_cast<std::size_t>(l))) {
            const std::int32_t record = l * Geometry::moe.experts + expert;
            if (std::ranges::find(homes.mirrored, record) != homes.mirrored.end()) { continue; }
            home[static_cast<std::size_t>(record)] = ExpertHome::Primary;
            break;
        }
    }
    homes.primaries = static_cast<std::int32_t>(std::ranges::count(home, ExpertHome::Primary));
    return homes;
}

// The mirrors fill the cache but for one ready slot. A value counts recent use as much as lasting
// use, so that a tail record just read is worth more than a mirror that the round did not route,
// though that was used in every round before: B's three reads take the ready slot and two mirrors'.
ExpertCacheOptions cache_options(const CacheHomes& homes) {
    ExpertCacheOptions options;
    options.primary_slots       = homes.primaries + static_cast<std::int32_t>(kMirrors) + 1;
    options.cache.ready_slots   = 1;
    options.cache.staging_slots = 0;
    options.cache.fill_cost_us  = 0.0;
    options.cache.repeat_ratio  = 1.0;
    options.savings.us[static_cast<std::size_t>(ExpertHome::Helper0)].fill(150.0);
    return options;
}

int dropped_mirror_case(const LoadedModel& model, State& state, WatchedStore& store,
                        cudaStream_t stream) {
    constexpr std::array<std::size_t, 2> kLengths{kPrompt.size() - 1, 20}; // of A and B
    const auto nothing = [] {};
    std::array<RoundOutput, 2> alone;
    std::array<RoundRoutes, 2> routes;
    {
        Forward forward(model.view(), state, kMaxRoundColumns, stream, nullptr);
        for (std::size_t kind = 0; kind < 2; ++kind) {
            alone[kind]  = run_round(forward, state, store, kLengths[kind], stream, nothing);
            routes[kind] = store.round_routes;
        }
    }
    const CacheHomes homes = choose_homes(routes[0], routes[1]);
    std::vector<double> rates(static_cast<std::size_t>(kTrunkRecords), 0.0);
    for (const std::int32_t record : homes.mirrored) {
        rates[static_cast<std::size_t>(record)] = 0.02;
    }
    ExpertCacheResidency cache(model.expert_records(), homes.placement, rates, cache_options(homes),
                               state.mtp(), {}, 0, stream);
    const MaskTable helper_homes = home_mask(homes.placement, ExpertHome::Helper0);
    std::optional<StandInHelpers> helper; // outlives the Forward that uses it
    std::optional<Forward> split;
    const auto renew = [&] {
        split.reset();
        helper.emplace(model.view(), store, std::vector<MaskTable>{helper_homes});
        split.emplace(model.view(), state, kMaxRoundColumns, stream, &*helper);
        split->place_experts(homes.placement);
    };
    const auto publish = [&](const MaskTable& mask) {
        const std::span<const std::uint32_t> words = mask;
        split->publish_split_masks(std::span(&words, 1));
    };
    // The helper's part by the homes and the cache's slots, not by the mask under test.
    const auto expected_mask = [&] {
        MaskTable mask = helper_homes;
        for (const std::int32_t record : homes.mirrored) {
            if (cache.policy().slot_of(record) >= 0) { mask = flipped(std::move(mask), record); }
        }
        return mask;
    };
    const auto mask_is = [&](const MaskTable& mask) {
        return std::ranges::equal(cache.helper_mask(ExpertHome::Helper0), mask);
    };

    struct Round {
        std::size_t kind;
        MaskTable mask;
        RoundOutput out;
        RoundRoutes routes;
    };

    renew();
    std::vector<Round> rounds;
    std::vector<std::int32_t> dropped; // by the round of kind B, while it ran
    bool masks_right = true;
    for (const std::size_t kind : {0, 0, 0, 1, 0}) {
        cache.publish(stream);
        Round round{.kind = kind, .mask = expected_mask(), .out = {}, .routes = {}};
        masks_right = masks_right && mask_is(round.mask);
        helper->set_round_masks({round.mask});
        publish(round.mask);
        store.cache  = &cache;
        round.out    = run_round(*split, state, store, kLengths[kind], stream, [&] {
            // The round has ended and is not settled: its claims are made, its mask still holds.
            masks_right = masks_right && mask_is(round.mask);
            for (const std::int32_t record : homes.mirrored) {
                if (!has(round.mask, record) && cache.policy().slot_of(record) < 0) {
                    dropped.push_back(record);
                }
            }
            const auto use = split->round_use();
            cache.account_round(use);
            cache.settle(use.waits_us, 0, stream);
        });
        store.cache  = nullptr;
        round.routes = store.round_routes;
        rounds.push_back(std::move(round));
    }
    const Round& last = rounds.back();
    const auto routed = [&](std::int32_t record) {
        return last.routes.at(static_cast<std::size_t>(record / Geometry::moe.experts))
            .contains(record % Geometry::moe.experts);
    };
    std::vector<std::int32_t> handed_over; // dropped, and the helper's in the last round
    std::ranges::copy_if(dropped, std::back_inserter(handed_over), [&](std::int32_t record) {
        return routed(record) && has(last.mask, record);
    });
    int failures = report("dropped-mirror drops", dropped.size() >= 2 && !handed_over.empty(),
                          std::to_string(dropped.size()) + " mirrors dropped within a round, " +
                              std::to_string(handed_over.size()) +
                              " of them routed to the helper in the next");
    failures += report("dropped-mirror masks", masks_right,
                       "the helper's mask follows the cache between rounds and holds within one");
    double worst = 0.0;
    bool exact   = true;
    for (const Round& round : rounds) {
        const double difference = logit_difference(round.out.logits, alone[round.kind].logits);
        if (!(difference <= worst)) { worst = difference; }
        // The same split with every record of the primary in a static store.
        helper->set_round_masks({round.mask});
        publish(round.mask);
        exact = exact &&
                run_round(*split, state, store, kLengths[round.kind], stream, nothing) == round.out;
    }
    failures += report("dropped-mirror logits", worst <= kRelativeBound,
                       "largest difference from the model without a helper " +
                           std::to_string(worst) + " of the largest logit");
    failures += report("dropped-mirror static", exact, "bit for bit the static store's rounds");
    if (failures != 0) { return failures; }

    // Broken on purpose: the last round with one expert left out by both cards, and with one that
    // both compute.
    std::optional<std::int32_t> primary_expert;
    for (std::int32_t record = 0; record < static_cast<std::int32_t>(kTrunkRecords); ++record) {
        if (!primary_expert && routed(record) && !has(last.mask, record)) {
            primary_expert = record;
        }
    }
    if (!primary_expert) {
        throw std::runtime_error("the last round has no expert of the primary");
    }
    const std::array<std::pair<std::string, std::int32_t>, 2> broken{
        {{"left out", handed_over.front()}, {"twice", *primary_expert}}};
    for (const auto& [name, record] : broken) {
        const MaskTable wrong = flipped(last.mask, record);
        renew();
        helper->set_round_masks({wrong}, StandInHelpers::MaskCheck::Ignore);
        publish(last.mask);
        const RoundOutput out =
            run_round(*split, state, store, kLengths[last.kind], stream, nothing);
        failures += report("dropped-mirror one expert " + name, !(out == last.out),
                           "the exact comparison sees it; logits differ by " +
                               std::to_string(logit_difference(out.logits, last.out.logits)));
        renew();
        helper->set_round_masks({wrong});
        publish(last.mask);
        std::string message;
        try {
            static_cast<void>(
                run_round(*split, state, store, kLengths[last.kind], stream, nothing));
        } catch (const std::logic_error& error) { message = error.what(); }
        failures += report("dropped-mirror one expert " + name + " refused",
                           message.find("the mask of layer") != std::string::npos,
                           message.empty() ? "no exception" : message);
    }
    return failures;
}

int refusal_cases(const ModelView& model, State& state, WatchedStore& store, cudaStream_t stream) {
    const auto placement = random_placement(2, true);
    StandInHelpers one(model, store, {home_mask(placement, ExpertHome::Helper0)});
    Forward forward(model, state, kMaxRoundColumns, stream, &one);
    int failures = 0;
    bool refused = false;
    try {
        forward.place_experts(placement);
    } catch (const std::invalid_argument&) { refused = true; }
    failures += report("refused home", refused, "a home on helper 1 of 1");
    forward.place_experts(random_placement(1, false));
    refused = false;
    try {
        const std::span<const std::uint32_t> beyond = one.homes().front();
        forward.publish_split_masks(std::span(&beyond, 1));
    } catch (const std::logic_error&) { refused = true; }
    return failures + report("refused mask", refused, "a mask beyond the helper's homes");
}

int fault_cases(const ModelView& model, State& state, WatchedStore& store, cudaStream_t stream) {
    const auto placement = random_placement(1, true);
    int failures         = 0;
    for (const auto fault : {StandInHelpers::Fault::Throw, StandInHelpers::Fault::NonFinite}) {
        const bool thrown = fault == StandInHelpers::Fault::Throw;
        StandInHelpers helper(model, store, {home_mask(placement, ExpertHome::Helper0)});
        Forward forward(model, state, kMaxRoundColumns, stream, &helper);
        forward.place_experts(placement);
        const std::int32_t lane = open_lane(state, kPrompt.size() + 1, stream);
        helper.inject(fault);
        std::string message;
        try {
            static_cast<void>(forward.prefill(lane, kPrompt, store, ChunkTail::Capture));
        } catch (const std::runtime_error& error) { message = error.what(); }
        forward.drain(Forward::DrainMode::Inference);
        state.close(lane, stream);
        failures +=
            report(thrown ? "throw" : "nonfinite",
                   message.find(thrown ? "injected helper failure" : "NaN") != std::string::npos &&
                       helper.cancelled() == thrown,
                   message.empty() ? "no exception" : message);
    }
    return failures;
}

} // namespace

int main() {
    const char* weights = std::getenv("NINFER_MISTRAL5_NANO_WEIGHTS");
    if (weights == nullptr || *weights == '\0') {
        std::cout << "skip: set NINFER_MISTRAL5_NANO_WEIGHTS\n";
        return 77;
    }
    try {
        ninfer::DeviceContext device(0);
        const ninfer::artifact::Reader reader(weights);
        const LoadedModel model(reader, device);
        State state(kMaxLanes, kContext, 2 * kContext, MtpExecution::Enabled);
        const auto make_forward = [&](ExpertHelpers* helpers) {
            return std::make_unique<Forward>(model.view(), state, Forward::kMaxChunkTokens,
                                             device.stream, helpers);
        };
        std::unique_ptr<StandInHelpers> stand_in; // outlives the Forward that uses it
        std::unique_ptr<Forward> forward = make_forward(nullptr);
        std::size_t free_bytes           = 0;
        std::size_t total_bytes          = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (free_bytes < 2 * (kSpareBytes + kCacheBytes)) {
            throw std::runtime_error("too little device memory");
        }
        const auto slots = std::min<std::int64_t>(
            static_cast<std::int64_t>((free_bytes - kSpareBytes - kCacheBytes) /
                                      ExpertResidency::kRecordBytes),
            ExpertResidency::kRecords + ExpertResidency::kSpareSlots);
        ExpertResidency residency(model.expert_records(), static_cast<std::int32_t>(slots),
                                  kHostSlots, state.mtp(), {}, 0);
        WatchedStore store(residency);
        const std::vector<std::vector<std::int32_t>> prompts = test_prompts(model);
        const Results reference = run_calls(*forward, state, store, prompts, device.stream);

        int failures = 0;

        struct Variant {
            const char* name;
            bool homes;
            StandInHelpers::Answer answer;
        };

        using Answer = StandInHelpers::Answer;
        for (const Variant variant :
             {Variant{"none-", false, Answer::Own}, Variant{"exact-", true, Answer::Exact}}) {
            for (const std::size_t helpers : {std::size_t{1}, std::size_t{2}}) {
                if (!variant.homes && helpers == 2) { continue; }
                forward.reset();
                const auto placement = random_placement(helpers, variant.homes);
                std::vector<MaskTable> tables;
                for (std::size_t h = 0; h < helpers; ++h) {
                    tables.push_back(home_mask(placement, helper_home(h)));
                }
                stand_in = std::make_unique<StandInHelpers>(model.view(), store, tables);
                forward  = make_forward(stand_in.get());
                forward->place_experts(placement);
                // Rounds: a fifth of the helpers' experts have a mirror on the primary.
                std::mt19937 rng(7);
                for (MaskTable& table : tables) {
                    for (std::uint32_t& word : table) {
                        for (std::uint32_t bit = 0; bit < 32; ++bit) {
                            if (rng() % 5 == 0) { word &= ~(1U << bit); }
                        }
                    }
                }
                stand_in->set_round_masks(tables);
                stand_in->answer_with(variant.answer);
                const std::vector<std::span<const std::uint32_t>> masks(tables.begin(),
                                                                        tables.end());
                forward->publish_split_masks(masks);
                const Results got      = run_calls(*forward, state, store, prompts, device.stream);
                const std::string name = variant.name + std::to_string(helpers);
                const int differing    = compare_exact(name, got, reference);
                if (differing != 0) { describe(name, got, reference); }
                failures += differing;
                if (variant.answer == Answer::Exact) {
                    const SumCheck& check = stand_in->check();
                    failures += report(
                        name + " sums", check.elements > 0 && check.wrong == 0,
                        std::to_string(check.rounded) + " of " + std::to_string(check.elements) +
                            " elements rounded differently, " + std::to_string(check.wrong) +
                            " beyond rounding " + check.text.data());
                }
                std::cout.flush();
            }
        }
        // The first pass again: a difference means damaged expert memory or state.
        forward = make_forward(nullptr);
        failures +=
            compare_exact("reference again",
                          run_calls(*forward, state, store, prompts, device.stream), reference);
        forward.reset();
        failures += dropped_mirror_case(model, state, store, device.stream);
        failures += refusal_cases(model.view(), state, store, device.stream);
        failures += fault_cases(model.view(), state, store, device.stream);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " mistral5_nano forward split\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
