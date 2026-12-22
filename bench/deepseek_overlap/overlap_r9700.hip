// The R9700 half of the overlap probe (overlap_common.h): decode rounds of 40 mapped mailbox calls
// beside a prefill chunk of 20 calls of 4,096 columns with their DMA, on the served kernels,
// record formats, packet layouts, import routes and streams. The decode stream has normal or high
// priority; the process must set DEBUG_HIP_IGNORE_STREAM_PRIORITY=0.
//
// A host thread per lane is the RTX 5090 and the other R9700: it publishes request l+1 the time
// after response l that they take. A "call" is the time from a request's publication to its
// response, which for prefill includes both DMA transfers.
//
// --calibrate runs each lane alone with short gaps and saves the calls' times per layer
// ("service5", "service13", "service_prefill"). Otherwise --load names the other R9700's and the
// 5090's files, and the runs of measure() are printed.
#include "bench/deepseek_overlap/overlap_common.h"

#include "core/expert_mailbox.h"
#include "core/hip_device.h"
#include "ninfer/ops/iq_clamped_experts_helper.h"
#include "ops/r9700/iq_clamped_experts_mailbox.h"

#include <hip/hip_runtime.h>

#include <cstring>
#include <memory>
#include <optional>

namespace {

using namespace ninfer;
using namespace ninfer::bench::overlap;

constexpr auto kHidden = static_cast<std::size_t>(ops::kIqExpertHidden);
// Requests queued ahead of the one being served: a chunk, as the server queues it.
constexpr std::uint32_t kPrefillLead = kEncoderLayers;
constexpr std::uint64_t kPrefillRound = 1;
// The time between the last response of a round and the first request of the next, per entry of
// kDecodeColumns: medians of a served trace at one and four requests (RUN.md). It contains the end
// of the round, drafting, sampling, the Engram upload and layer 0's attention. The 5090's probe
// runs only a part of that, so its own time for this gap is not used.
constexpr std::array<double, kDecodeColumns.size()> kRoundPauseUs{3720.0, 4550.0};

void hip_check(hipError_t status, const char* what) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(status));
    }
}

// Pseudorandom bytes (splitmix64 of the index), one U64 per step of a thread. The expert kernels'
// work does not depend on code or scale values, and every index they decode is masked to its table.
__global__ void fill_random(std::uint64_t* out, std::size_t words) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < words;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        std::uint64_t z = 0x9E3779B97F4A7C15ULL * (i + 1);
        z               = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z               = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        out[i]          = z ^ (z >> 31);
    }
}

// Page-aligned host memory, zeroed and registered with HIP as the server registers its mailbox.
class HostMemory {
public:
    explicit HostMemory(std::size_t bytes)
        : host_(std::aligned_alloc(4096, (bytes + 4095) / 4096 * 4096)) {
        if (host_ == nullptr) { throw std::bad_alloc(); }
        std::memset(host_.get(), 0, bytes);
        registration_.emplace(host_.get(), bytes);
    }

    [[nodiscard]] void* host() const { return host_.get(); }
    [[nodiscard]] void* device() const { return registration_->alias(); }

private:
    struct Free {
        void operator()(void* p) const { std::free(p); }
    };
    std::unique_ptr<void, Free> host_;
    std::optional<HipHostRegistration> registration_;
};

// The record tables of every layer: addresses and row tags of this card's records.
class Banks {
public:
    Banks(const Workload& workload, Card card, const HipStream& stream)
        : pool_(workload, card), records_((pool_.bytes + 7) / 8 * 8),
          addresses_(kTable * sizeof(std::uint64_t)), tags_(kTable * sizeof(std::int32_t)) {
        fill_random<<<4096, 256, 0, static_cast<hipStream_t>(stream.get())>>>(
            static_cast<std::uint64_t*>(records_.data()), records_.size() / 8);
        hip_check(hipGetLastError(), "fill records");
        std::vector<std::uint64_t> addresses(kTable, 0);
        std::vector<std::int32_t> tags(kTable, 0);
        const auto slots = workload.slots();
        for (std::int32_t l = 0; l < kLayers; ++l) {
            auto& bank = banks_[static_cast<std::size_t>(l)];
            const auto first = static_cast<std::size_t>(l) * kExperts;
            bank.records     = static_cast<std::uint64_t*>(addresses_.data()) + first;
            bank.row_codecs  = static_cast<std::int32_t*>(tags_.data()) + first;
            bank.slots       = slots;
            for (std::int32_t e = 0; e < kExperts; ++e) {
                const auto row = first + static_cast<std::size_t>(e);
                if (pool_.offsets[row] == RecordPool::kNone) { continue; }
                const auto pair = workload.codecs(l, e);
                addresses[row] =
                    reinterpret_cast<std::uint64_t>(records_.data()) + pool_.offsets[row];
                tags[row]   = ops::iq_expert_codec_tag(pair, slots);
                bank.codecs = pair;
                ++bank.gate_up_eligible.at(static_cast<std::size_t>(pair.gate_up));
                ++bank.down_eligible.at(static_cast<std::size_t>(pair.down));
            }
        }
        hip_copy_to_device(addresses_.data(), addresses.data(), addresses_.size(), stream);
        hip_copy_to_device(tags_.data(), tags.data(), tags_.size(), stream);
        stream.synchronize();
    }

    [[nodiscard]] const ops::IqHelperExpertBank& at(std::int32_t layer) const {
        return banks_.at(static_cast<std::size_t>(layer));
    }

private:
    static constexpr std::size_t kTable = static_cast<std::size_t>(kLayers) * kExperts;
    RecordPool pool_;
    HipBuffer records_, addresses_, tags_;
    std::array<ops::IqHelperExpertBank, kLayers> banks_{};
};

// This card's part of `columns` tokens' routes, compacted as the 5090's publication does when
// `compact`: only columns with a route of this card, in order. Returns the compact column count.
std::uint32_t card_routes(const Workload& workload, Card card, std::int32_t layer,
                          const std::int32_t* routes, std::int32_t columns, bool compact,
                          std::int32_t* ids, float* weights) {
    std::uint32_t used = 0;
    for (std::int32_t t = 0; t < columns; ++t) {
        auto* const id = ids + static_cast<std::size_t>(used) * kRoutes;
        auto* const w  = weights + static_cast<std::size_t>(used) * kRoutes;
        bool any       = false;
        for (std::int32_t j = 0; j < kRoutes; ++j) {
            const auto e   = routes[static_cast<std::size_t>(t) * kRoutes + j];
            const bool own = workload.on(card, layer, e);
            id[j]          = own ? e : ops::kIqHelperInactiveExpert;
            w[j]           = own ? 0.25F : 0.0F;
            any |= own;
        }
        if (any || !compact) { ++used; }
    }
    return used;
}

void fill_activations(std::byte* codes, float* scales, std::size_t columns) {
    for (std::size_t i = 0; i < columns * kHidden; ++i) {
        codes[i] = static_cast<std::byte>(static_cast<std::int8_t>((i * 37 + i / 251) % 255) - 127);
    }
    for (std::size_t i = 0; i < columns * kHidden / 32; ++i) {
        scales[i] = static_cast<float>((i * 37) % 251 + 1) / 32768.0F;
    }
}

// The 5090's and the other R9700's times of a lane, per layer: the time from a request to the
// 5090's own experts done, from a request to the other R9700's response, and from the last of
// these and this card's response to the next request.
struct Partner {
    std::vector<double> local, other, dense;

    [[nodiscard]] double next_request(std::size_t layer, double requested, double response) const {
        return std::max({requested + local[layer], requested + other[layer], response}) +
               dense[layer];
    }
};

// One width's decode lane: its mailbox with every layer's packet written once, and one graph per
// stream priority. Only the publication words and the round's sequence change between rounds.
class DecodeLane {
public:
    DecodeLane(const Workload& workload, Card card, const Banks& banks, std::size_t width,
               const std::array<const HipStream*, 2>& streams)
        : columns_(kDecodeColumns.at(width)), wire_(DecodeWire::bytes(columns_)),
          host_(DecodeWire::view(wire_.host(), columns_, ExpertWireSide::Host)),
          x_(static_cast<std::size_t>(columns_) * kHidden),
          ids_(static_cast<std::size_t>(columns_) * kRoutes * sizeof(std::int32_t)),
          weights_(static_cast<std::size_t>(columns_) * kRoutes * sizeof(float)),
          count_(sizeof(std::uint32_t)), publication_(sizeof(std::uint64_t)),
          flags_(kLayers * sizeof(std::uint64_t)),
          workspace_(columns_, ops::IqExpertSchedule::Mixed), streams_(streams) {
        const auto& routes = workload.decode.at(width);
        const auto t       = static_cast<std::size_t>(columns_);
        for (std::int32_t l = 0; l < kLayers; ++l) {
            const auto& slot = host_.slots[l];
            auto* const x    = static_cast<std::byte*>(slot.activations);
            fill_activations(
                x, static_cast<float*>(expert_slot_scales(x, static_cast<std::uint32_t>(columns_))),
                t);
            compact_[static_cast<std::size_t>(l)] = card_routes(
                workload, card, l, routes.data() + static_cast<std::size_t>(l) * t * kRoutes,
                columns_, true, static_cast<std::int32_t*>(slot.ids),
                static_cast<float*>(slot.weights));
        }
        Aborts::add([lines = host_] { abort_round(lines); });
        hip_zero(flags_.data(), flags_.size(), *streams_[0]);
        streams_[0]->synchronize();
        auto view = DecodeWire::view(wire_.device(), columns_, ExpertWireSide::Hip);
        // The served routes of the pair: only the Cold card takes the mapped import.
        view.import_route =
            card == Card::Cold ? ExpertImportRoute::Mapped : ExpertImportRoute::Split48;
        view.import_flags = static_cast<std::uint64_t*>(flags_.data());
        const ops::IqHelperDecodeStaging staging{
            .codes       = static_cast<std::int8_t*>(x_.data()),
            .ids         = static_cast<std::int32_t*>(ids_.data()),
            .weights     = static_cast<float*>(weights_.data()),
            .count       = static_cast<std::uint32_t*>(count_.data()),
            .publication = static_cast<std::uint64_t*>(publication_.data())};
        for (std::size_t p = 0; p < graphs_.size(); ++p) {
            const auto& stream = *streams_.at(p);
            graphs_[p]         = std::make_unique<HipGraph>(stream);
            for (std::int32_t l = 0; l < kLayers; ++l) {
                ops::iq_clamped_experts_mailbox(view, static_cast<std::uint32_t>(l),
                                                static_cast<std::uint32_t>(columns_), staging,
                                                banks.at(l), workspace_, stream);
            }
            expert_mailbox_hip_round_end(view, stream);
            graphs_[p]->instantiate();
            stream.synchronize();
        }
    }

    Log run(bool high, const Partner& partner, const std::function<bool(std::size_t)>& stop,
            const Gate& gate) {
        const auto& stream = *streams_.at(high ? 1 : 0);
        const auto& graph  = *graphs_.at(high ? 1 : 0);
        Log log;
        double request_at = now_us();
        for (std::size_t rounds = 0; !stop(rounds); ++rounds) {
            const auto sequence   = load_word(&host_.control->sequence) + 1;
            host_.control->tokens = static_cast<std::uint32_t>(columns_);
            store_word(&host_.control->sequence, sequence);
            graph.launch(stream);
            if (rounds == 0) {
                gate.wait();
                request_at = now_us();
            }
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                const auto n = compact_[l];
                wait_until(request_at);
                const double requested = now_us();
                store_word(&host_.slots[l].request->word,
                           expert_decode_word(sequence, l,
                                              n == 0 ? ExpertDecodeStatus::Skip
                                                     : ExpertDecodeStatus::Work,
                                              static_cast<std::uint32_t>(columns_), n));
                const auto* const word = &host_.slots[l].response->word;
                const double response  = wait_for(
                    [&] { return expert_decode_sequence(load_word(word)) == sequence; }, host_,
                    "R9700 decode response");
                if (expert_decode_failed(load_word(word))) {
                    Aborts::fail("R9700 decode response failed");
                }
                log.done_us.push_back(response);
                log.call_us.push_back(response - requested);
                request_at = partner.next_request(l, requested, response);
            }
            stream.synchronize();
        }
        return log;
    }

private:
    std::int32_t columns_;
    HostMemory wire_;
    ExpertMailboxView host_;
    HipBuffer x_, ids_, weights_, count_, publication_, flags_;
    ops::IqClampedExpertsHelperWorkspace workspace_;
    std::array<const HipStream*, 2> streams_;
    std::array<std::uint32_t, kLayers> compact_{};
    std::array<std::unique_ptr<HipGraph>, 2> graphs_;
};

// The prefill lane, queued as ExpertHelperExecution::launch_prefill queues it: import, DMA in and
// experts on one stream, DMA out and publication on another, ordered by events over a ring of two.
class PrefillLane {
public:
    PrefillLane(const Workload& workload, Card card, const Banks& banks)
        : banks_(banks), wire_(PrefillWire::bytes()),
          host_(PrefillWire::view(wire_.host(), wire_.host(), ExpertWireSide::Host)),
          device_(PrefillWire::view(wire_.device(), wire_.host(), ExpertWireSide::Hip)),
          x_(kColumns * kHidden), scales_(kColumns * kScaleBytes),
          ids_(kColumns * kRoutes * sizeof(std::int32_t)),
          weights_(kColumns * kRoutes * sizeof(float)), y_(kExpertPrefillRing * kResultBytes),
          counts_(kExpertPrefillRing * sizeof(std::uint32_t)),
          workspace_(kPrefillColumns, ops::IqExpertSchedule::Mixed) {
        host_.control->sequence = kPrefillRound;
        for (const auto& slot : host_.slots) {
            fill_activations(static_cast<std::byte*>(slot.activations),
                             static_cast<float*>(slot.scales), kColumns);
        }
        ids_by_layer_.resize(kEncoderLayers * kColumns * kRoutes);
        weights_by_layer_.resize(ids_by_layer_.size());
        for (std::int32_t l = 0; l < kEncoderLayers; ++l) {
            const auto first = static_cast<std::size_t>(l) * kColumns * kRoutes;
            card_routes(workload, card, l, workload.prefill.data() + first, kPrefillColumns, false,
                        ids_by_layer_.data() + first, weights_by_layer_.data() + first);
        }
        Aborts::add([lines = host_] { abort_round(lines); });
    }

    Log run(std::uint32_t chunks, const Partner& partner, const Gate& gate) {
        const std::uint32_t first = next_;
        const std::uint32_t end   = first + chunks * kEncoderLayers;
        std::atomic<std::uint32_t> served{first};
        std::thread submitter([&] {
            try {
                for (std::uint32_t r = first; r < end; ++r) {
                    while (r >= served.load(std::memory_order_acquire) + kPrefillLead) {
                        _mm_pause();
                    }
                    submit(r);
                }
            } catch (const std::exception& error) { Aborts::fail(error.what()); }
        });
        gate.wait();
        Log log;
        double request_at = now_us();
        for (std::uint32_t r = first; r < end; ++r) {
            const auto layer     = static_cast<std::size_t>(r % kEncoderLayers);
            const auto& slot     = host_.slots[r % kExpertPrefillRing];
            const auto entries   = kColumns * kRoutes;
            // The previous request of this slot has its response, so its payload was read.
            std::memcpy(slot.ids, ids_by_layer_.data() + layer * entries,
                        entries * sizeof(std::int32_t));
            std::memcpy(slot.weights, weights_by_layer_.data() + layer * entries,
                        entries * sizeof(float));
            wait_until(request_at);
            const double requested = now_us();
            publish_prefill_header(slot.request, kPrefillRound, r);
            const auto ticket     = expert_prefill_ticket(kPrefillRound, r);
            const double response = wait_for(
                [&] { return load_word(&slot.response->sequence) == ticket; }, host_,
                "R9700 prefill response");
            if (slot.response->status != ExpertWireStatus::Work) {
                Aborts::fail("R9700 prefill response failed");
            }
            log.done_us.push_back(response);
            log.call_us.push_back(response - requested);
            request_at = partner.next_request(layer, requested, response);
            served.store(r + 1, std::memory_order_release);
        }
        submitter.join();
        compute_.synchronize();
        response_.synchronize();
        next_ = end;
        return log;
    }

private:
    static constexpr auto kColumns            = static_cast<std::size_t>(kPrefillColumns);
    static constexpr std::size_t kResultBytes = kColumns * kGeometry.result_bytes;

    void submit(std::uint32_t request) {
        const auto slot  = request % kExpertPrefillRing;
        const auto layer = request % kEncoderLayers;
        auto* const count  = static_cast<std::uint32_t*>(counts_.data()) + slot;
        auto* const result = static_cast<std::byte*>(y_.data()) + slot * kResultBytes;
        const ExpertPrefillShape shape{.request = request,
                                       .layer   = layer,
                                       .tokens  = kPrefillColumns,
                                       .form    = kGeometry.prefill_a8};
        if (request >= kExpertPrefillRing) { exported_[slot].wait(compute_); }
        expert_mailbox_hip_prefill_import(device_, shape, x_.data(), scales_.data(), ids_.data(),
                                          weights_.data(), count, compute_);
        ops::iq_clamped_experts_helper(
            {.tokens     = reinterpret_cast<const std::int32_t*>(count),
             .max_tokens = kPrefillColumns,
             .x          = {.codes  = static_cast<const std::int8_t*>(x_.data()),
                            .scales = static_cast<const float*>(scales_.data())},
             .routes     = {.experts = static_cast<const std::int32_t*>(ids_.data()),
                            .weights = static_cast<const float*>(weights_.data())},
             .bank       = banks_.at(static_cast<std::int32_t>(layer)),
             .y          = reinterpret_cast<std::uint16_t*>(result)},
            workspace_, static_cast<hipStream_t>(compute_.get()));
        computed_[slot].record(compute_);
        computed_[slot].wait(response_);
        expert_mailbox_hip_prefill_export(device_, shape, result, count, response_);
        exported_[slot].record(response_);
    }

    const Banks& banks_;
    HostMemory wire_;
    ExpertPrefillView host_, device_;
    HipBuffer x_, scales_, ids_, weights_, y_, counts_;
    ops::IqClampedExpertsHelperWorkspace workspace_;
    std::vector<std::int32_t> ids_by_layer_;
    std::vector<float> weights_by_layer_;
    HipStream compute_, response_;
    std::array<HipEvent, kExpertPrefillRing> computed_, exported_;
    std::uint32_t next_ = 0;
};

class R9700Probe final : public CardProbe {
public:
    R9700Probe(const Workload& workload, Card card)
        : banks_(workload, card, normal_), prefill_(workload, card, banks_) {
        for (std::size_t w = 0; w < decode_.size(); ++w) {
            decode_[w] = std::make_unique<DecodeLane>(
                workload, card, banks_, w, std::array<const HipStream*, 2>{&normal_, &high_});
        }
    }

    void set_partners(std::array<Partner, kDecodeColumns.size()> decode, Partner prefill) {
        decode_partners_ = std::move(decode);
        prefill_partner_ = std::move(prefill);
    }

    Log decode(std::size_t width, bool high, const std::function<bool(std::size_t)>& stop,
               const Gate& gate) override {
        return guarded([&] {
            return decode_.at(width)->run(high, decode_partners_.at(width), stop, gate);
        });
    }

    Log prefill(std::uint32_t chunks, const Gate& gate) override {
        return guarded([&] { return prefill_.run(chunks, prefill_partner_, gate); });
    }

private:
    // The lanes run on threads of their own, from which no exception may escape.
    template <class Run>
    static Log guarded(const Run& run) {
        try {
            return run();
        } catch (const std::exception& error) { Aborts::fail(error.what()); }
    }

    HipStream normal_;
    HipStream high_{HipStreamPriority::High};
    Banks banks_;
    PrefillLane prefill_;
    std::array<std::unique_ptr<DecodeLane>, kDecodeColumns.size()> decode_;
    std::array<Partner, kDecodeColumns.size()> decode_partners_;
    Partner prefill_partner_;
};

Partner fixed_gap(std::int32_t layers, double gap_us) {
    const auto n = static_cast<std::size_t>(layers);
    return {std::vector<double>(n, 0.0), std::vector<double>(n, 0.0),
            std::vector<double>(n, gap_us)};
}

void calibrate(R9700Probe& probe, const std::string& prefix, const std::string& path) {
    // Gaps long enough for the next call's kernels to be waiting when its request arrives.
    probe.set_partners({fixed_gap(kLayers, 150.0), fixed_gap(kLayers, 150.0)},
                       fixed_gap(kEncoderLayers, 5000.0));
    const Gate open(true);
    Timing timing;
    for (std::size_t w = 0; w < kDecodeColumns.size(); ++w) {
        const Log log       = decode_for(probe, w, false, 2.0);
        const auto medians = layer_medians(log.call_us, kLayers);
        timing.set(prefix + "service" + std::to_string(kDecodeColumns.at(w)), medians);
        std::printf("calls columns=%d ms_per_round=%.2f\n", kDecodeColumns.at(w),
                    sum(medians) / 1e3);
    }
    const Log log      = probe.prefill(3, open);
    const auto medians = layer_medians(log.call_us, kEncoderLayers);
    timing.set(prefix + "service_prefill", medians);
    std::printf("calls prefill ms_per_chunk=%.1f\n", sum(medians) / 1e3);
    timing.save(path);
}

int run(int argc, char** argv) {
    const Options options(argc, argv);
    if (options.card != "hot" && options.card != "cold") {
        throw std::invalid_argument("--card must be hot or cold");
    }
    const char* const ignored = std::getenv("DEBUG_HIP_IGNORE_STREAM_PRIORITY");
    if (ignored == nullptr || std::string(ignored) != "0") {
        throw std::invalid_argument("set DEBUG_HIP_IGNORE_STREAM_PRIORITY=0");
    }
    const Watchdog watchdog(options.limit_s);
    const bool hot = options.card == "hot";
    // The cards by their slots, whatever order the runtime lists them in.
    const HipDevice device(hot ? "0000:03:00.0" : "0000:16:00.0");
    std::printf("card %s %s\n", options.card.c_str(), device.info().pci.c_str());
    const Workload workload(options.workload);
    R9700Probe probe(workload, hot ? Card::Hot : Card::Cold);
    if (options.calibrate) {
        calibrate(probe, options.card + "_", options.save);
        std::puts("DONE");
        return 0;
    }
    Timing timing;
    for (const auto& path : options.load) { timing.load(path); }
    const std::string other = hot ? "cold_" : "hot_";
    const auto partner      = [&](const std::string& name, std::int32_t layers) {
        return Partner{timing.get("primary_local" + name, layers),
                       timing.get(other + "service" + name, layers),
                       timing.get("primary_dense" + name, layers)};
    };
    std::array<Partner, kDecodeColumns.size()> rounds;
    for (std::size_t w = 0; w < rounds.size(); ++w) {
        rounds[w] = partner(std::to_string(kDecodeColumns.at(w)), kLayers);
        rounds[w].dense.back() = kRoundPauseUs.at(w);
    }
    probe.set_partners(std::move(rounds),
                       partner("_prefill", kEncoderLayers));
    measure(probe, options.chunks, options.repeats);
    std::puts("DONE");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
