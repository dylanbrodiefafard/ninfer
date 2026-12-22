// deepseek-v4.1-flash/gsq-rco-coder with its R9700 expert helper on the real artifact and Engram
// tier: injected helper faults, which must poison execution without fallback, and adaptive
// residency under a stress schedule. A HIP-enabled build only. Each mode is one process: the
// residency fault retains the helper's memory until exit, and no mode inherits another's state:
//
//   --engine-fault        Engine level (the executor over the registered target instance): a
//                         runtime join fault in the first prefill round. Both submitted requests
//                         fail with the helper's HipError, the Engine reports itself unavailable
//                         (the server's /health answers 503 from that), a later submit is
//                         rejected as Unavailable, and teardown completes.
//   --pair-replay-fault   A partial prefill submit poisons both helpers and drains before deadline.
//                         With `decomp`, trace settled encoder/tail DMA and require mixed Hot
//                         Work publication at the fault layer before failing Cold submission.
//   --marked-prefill-trace  Trace a settled marked decomp full-prefill DMA round on both roles,
//                          including the codec pairs that actually executed.
//   --marked-replay-prefill-trace  The same trace for replay's encoder and tail, without a fault.
//   --program-fault       Program level, static residency: after a good decode round, a runtime
//                         join fault in the next one throws HipError and commits nothing; the
//                         poisoned helper then refuses the next decode round and a prefill on
//                         another lane, and teardown completes.
//   --program-partial-fault  Program level, the pair with DSpark: for each card, on each path (one
//                         lane's decode, two lanes' verification at six columns, prefill, and
//                         decode and verification of the copies a card holds of other owners'
//                         records), the records of one layer that the path really uses get NaN
//                         scales of ones, default NaN scales and infinite ones in turn. The packets
//                         of every round count the routes to damaged records: a round without one
//                         must pass, and the first round with one must throw
//                         ExpertHelperDataFault naming the phase, card and layer, commit nothing
//                         and refuse further rounds. The bytes are then restored; at the end the
//                         first requests' tokens and logits repeat exactly.
//   --engine-partial-fault  Engine level, the pair with the RAM and SSD tiers: after one request
//                         has finished and its lane is retained, the hot bank's records of layer
//                         0 get infinite scales at the start of the next prefill. The request
//                         fails with RequestErrorKind::ExpertHelperFault, the Engine becomes
//                         unavailable, the counter names the card, and no state reaches a tier,
//                         not even the retained lane an ordinary failure would save.
//   --failed-round-fault  Program level, the pair: a decode round whose cold partials are damaged
//                         also loses the hot helper's join. The round reports the helper failure,
//                         and the damage found in it still marks the Program's data as faulted,
//                         which keeps shutdown from saving any state.
//   --record-recheck      Program level, the pair: one full pass of the resident recheck, with
//                         decode rounds in between, finds every record of both banks intact and
//                         reports the time per step; the cards' idle power is measured with and
//                         without rechecks every 250 ms; two injected wrong reads are counted and
//                         decode continues; after one cold record is damaged, the next pass throws
//                         ExpertHelperDataFault naming the card, layer and record, and decode is
//                         refused.
//   --recheck-load        Program level, the pair with DSpark: the time that one recheck step adds
//                         to the round after it, for one lane without drafts and at five columns
//                         and for four lanes at three. Rounds with and without a step alternate
//                         in ABBA blocks, and each measurement spreads over a whole pass of the
//                         banks. The step comes directly before the round, so no work of the
//                         server between them hides a part of the wait.
//   --residency-fault     Program level, adaptive residency: with the H->RAM copy of a scripted
//                         helper <-> RAM exchange held in flight on the x4 stream, an injected
//                         deadline expiry fails the next boundary with HipError and commits
//                         nothing; the next decode round is refused, and teardown keeps the RAM
//                         pool, the helper set and the placement's pinned memory (a held DMA may
//                         still write them), which the test reads from the lines teardown prints
//                         to stderr.
//   --residency-schedule  Program level: adaptive residency under aggressive policy parameters
//                         with freed slots poisoned (0xFF bytes, a non-finite scale in every
//                         codec), across DSpark K3 rounds of up to eight lanes and a 40,000-token
//                         prefill whose super-chunk boundaries service movement between rounds.
//                         Every verified column's logits must stay finite; both exchange kinds
//                         must complete and a super-chunk must run with exchanges in flight, so
//                         its boundary services them; at the end the device
//                         tables and every record's bytes at its location are verified.
//
// The partial-fault modes, the failed round and the recheck start the pair as a server would:
// NINFER_DEEPSEEK_V4_1_FLASH_PROFILE, _PAIR_SPLIT and _PRIMARY_PINS give the values of
// --expert-profile, --expert-pair-split and
// --expert-primary-pins, each optional.
//
// Skips (77) without NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS, NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM and
// NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI.

#include "captured_stderr.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/expert_helper_pci.h"
#include "core/hip_device.h"
#include "runtime/contract/types.h"
#include "runtime/engine/concurrent_executor.h"
#include "runtime/expert_offload/expert_directory.h"
#include "runtime/expert_offload/expert_helper.h"
#include "runtime/expert_offload/expert_helper_set.h"
#include "runtime/expert_offload/expert_movement.h"
#include "runtime/expert_offload/prefill_profiler.h"
#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/program.h"
#include "targets/registry.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace {

namespace ds = ninfer::targets::deepseek_v4_1_flash;
namespace eo = ninfer::runtime::expert_offload;

using Tokens = std::vector<std::int32_t>;

struct Inputs {
    const char* artifact = nullptr;
    const char* engram   = nullptr;
    std::string pci; // normalized
    std::string cold_pci{};
};

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

// Deterministic in-vocabulary tokens after BOS; the content only needs to differ between prompts.
Tokens prompt_tokens(std::uint32_t count, std::uint32_t seed) {
    Tokens tokens(count);
    std::uint32_t state = seed;
    tokens[0]           = 0;
    for (std::size_t i = 1; i < tokens.size(); ++i) {
        state     = state * 1664525U + 1013904223U;
        tokens[i] = static_cast<std::int32_t>(1000U + (state >> 8) % 100000U);
    }
    return tokens;
}

using ninfer::test::captured_stderr;

// Whether `call` throws ninfer::HipError; the message goes to stdout.
template <class Call>
bool throws_hip_error(const char* what, Call&& call) {
    try {
        std::forward<Call>(call)();
    } catch (const ninfer::HipError& error) {
        std::cout << what << ": HipError: " << error.what() << '\n';
        return true;
    }
    return false;
}

ds::ProgramOptions program_options(const Inputs& inputs, std::int32_t lanes,
                                   std::int32_t max_context) {
    ds::ProgramOptions options;
    options.engram_tier = inputs.engram;
    options.lanes       = lanes;
    options.kv_capacity_pages =
        lanes * static_cast<std::int32_t>(ds::pages_for(static_cast<std::uint64_t>(max_context)));
    options.max_context        = max_context;
    options.expert_helper_pcis = {inputs.pci};
    return options;
}

// One greedy decode round of `lane` from `token`; returns the sampled token.
std::int32_t decode_one(ds::Program& program, ds::Lane lane, std::int32_t token) {
    const std::array<ds::Lane, 1> lanes{lane};
    const std::array<std::int32_t, 1> tokens{token};
    std::array<ds::SampledToken, 1> next{};
    program.decode(lanes, tokens, next);
    return next[0].token;
}

// ---- --engine-fault
// ------------------------------------------------------------------------------

using Instance = ninfer::targets::DeepSeekV4_1FlashInstance;
using Executor = ninfer::runtime::ConcurrentExecutor<Instance>;

Executor::Submission submit(Executor& executor, const Instance& instance, std::uint32_t prompt,
                            std::uint32_t seed, bool prefix_reuse = false) {
    auto prepared = instance.loaded->frontend.prepare_tokens(prompt_tokens(prompt, seed));
    const ninfer::PromptSummary summary = prepared.summary();
    ninfer::runtime::ResolvedRequestOptions options;
    options.execution.requested_output_tokens = 16;
    options.execution.allow_prefix_reuse      = prefix_reuse;
    options.stop.include_model_defaults       = false;
    return executor.submit(std::move(prepared), summary, 0.0, std::move(options),
                           ninfer::OutputDelivery::TerminalOnly);
}

// The registered instance and executor the Engine builds, so the fault can be armed on the
// Program before the executor's worker runs its first round; a fault armed from this thread
// while the worker runs would race the helper set's round calls.
enum class EngineFault { Join, PairReplaySubmit, MixedPairReplaySubmit, TraceFull, TraceReplay };

using DmaTrace                                = std::array<std::vector<eo::PrefillDmaTrace>, 2>;
constexpr std::uint32_t kReplayTailFirstLayer = 20;

void print_dma_packet(const eo::PrefillDmaTrace& packet, std::string_view span,
                      std::string_view role, std::string_view pci, std::string_view outcome) {
    const auto& shape = packet.shape;
    std::cout << "dma profile=decomp span=" << span << " role=" << role << " pci=" << pci
              << " round=" << packet.round << " layer=" << shape.layer
              << " request=" << shape.request << " columns=" << shape.tokens
              << " ticket=" << ninfer::expert_prefill_ticket(packet.round, shape.request)
              << " slot=" << packet.slot << " wait_export=" << packet.waits_for_export.value_or(0)
              << " prior_export_pending=" << packet.prior_export_pending
              << " compute_stream=" << packet.compute_stream
              << " response_stream=" << packet.response_stream
              << " computed_event=" << packet.computed_event
              << " exported_event=" << packet.exported_event << " mixed=" << packet.mixed << ' '
              << outcome << '\n';
}

void require_dma_trace(const DmaTrace& trace, const ds::ExpertRecordFiles& records,
                       const Inputs& inputs, bool replay) {
    const auto& layers = records.mixed_layers.value();
    for (std::size_t role = 0; role < trace.size(); ++role) {
        const auto& packets    = trace[role];
        std::size_t offset     = 0;
        const auto check_round = [&](std::string_view span, std::uint32_t first,
                                     std::uint32_t end) {
            require(offset < packets.size(), "missing DMA round: " + std::string(span));
            const auto start    = offset;
            const auto round    = packets[start].round;
            bool mixed_work     = false;
            bool saw_reuse_wait = false;
            for (; offset < packets.size() && packets[offset].round == round; ++offset) {
                const auto& packet = packets[offset];
                const auto& shape  = packet.shape;
                require(shape.layer >= first && shape.layer < end &&
                            shape.request == offset - start &&
                            packet.slot == shape.request % ninfer::kExpertPrefillRing &&
                            packet.compute_stream != packet.response_stream,
                        "DMA packet has the wrong round, ticket index, slot or stream");
                if (shape.request >= ninfer::kExpertPrefillRing) {
                    const auto& predecessor = packets[offset - ninfer::kExpertPrefillRing];
                    require(packet.slot == predecessor.slot &&
                                packet.computed_event == predecessor.computed_event &&
                                packet.exported_event == predecessor.exported_event &&
                                packet.waits_for_export ==
                                    ninfer::expert_prefill_ticket(round, predecessor.shape.request),
                            "DMA slot reuse did not wait for the previous export");
                    saw_reuse_wait = true;
                } else {
                    require(!packet.waits_for_export && !packet.prior_export_pending,
                            "first ring lap waited on a stale ticket");
                    for (std::size_t i = start; i < offset; ++i) {
                        require(packet.computed_event != packets[i].computed_event &&
                                    packet.exported_event != packets[i].exported_event,
                                "the first ring lap shared events across slots");
                    }
                }
                const auto& rows = layers.at(shape.layer);
                std::optional<ninfer::ops::IqExpertCodecPair> first_pair;
                std::ostringstream receipt;
                receipt << "joined=1 records=";
                const char* separator = "";
                for (const auto id : packet.executed_records) {
                    const auto codecs = rows.at(static_cast<std::size_t>(id)).codecs;
                    if (!first_pair) { first_pair = codecs; }
                    mixed_work |= packet.mixed && codecs != *first_pair;
                    receipt << separator << id << ':' << static_cast<unsigned>(codecs.gate_up)
                            << '/' << static_cast<unsigned>(codecs.down);
                    separator = ",";
                }
                print_dma_packet(packet, span, role == 0 ? "hot" : "cold",
                                 role == 0 ? inputs.pci : inputs.cold_pci, receipt.str());
            }
            require(saw_reuse_wait, std::string(role == 0 ? "Hot" : "Cold") + " " +
                                        std::string(span) + " did not exercise a slot reuse wait");
            require(mixed_work, std::string(role == 0 ? "Hot" : "Cold") + " " + std::string(span) +
                                    " did not execute a mixed packet with multiple codec pairs");
        };
        if (replay) {
            check_round("encoder", 0, kReplayTailFirstLayer);
            check_round("tail", kReplayTailFirstLayer, ds::kLayers);
        } else {
            check_round("full", 0, ds::kLayers);
        }
        require(offset == packets.size(), "unexpected prefill round in the tagged trace");
    }
}

void engine_fault(const Inputs& inputs, EngineFault fault) {
    const bool pair       = fault != EngineFault::Join;
    const bool trace_only = fault == EngineFault::TraceFull || fault == EngineFault::TraceReplay;
    const bool replay     = pair && fault != EngineFault::TraceFull;
    const bool marked     = fault == EngineFault::MixedPairReplaySubmit || trace_only;
    DmaTrace dma;
    ninfer::EngineOptions options;
    options.artifact_path      = inputs.artifact;
    options.ngram_table_path   = inputs.engram;
    options.max_concurrency    = 2;
    options.max_context        = 4096;
    options.kv_capacity        = ninfer::KvCapacityPolicy::explicit_capacity(2 * 4096);
    options.mixed_forward      = 0;
    options.expert_helper_pcis = {inputs.pci};
    if (replay) { options.prefill_mode = ninfer::PrefillMode::DecoderReplay; }
    if (pair) {
        options.expert_helper_pcis.push_back(inputs.cold_pci);
        options.expert_helper_roles = ninfer::ExpertHelperRoles::Ordered;
    }
    if (marked) { options.expert_profile = "decomp"; }
    ninfer::DeviceContext device(options.device);
    ninfer::targets::ConstructedTarget constructed =
        ninfer::targets::construct_target(options, device);
    auto* const owned = std::get_if<std::unique_ptr<Instance>>(&constructed.active);
    require(owned != nullptr && *owned != nullptr, "the artifact did not construct DeepSeek");
    Instance& instance           = **owned;
    const auto& records          = instance.loaded->model->expert_records();
    const auto& mixed_layers     = records.mixed_layers;
    eo::ExpertHelperSet* helpers = instance.program->program().expert_helpers();
    require(helpers != nullptr && helpers->size() == (pair ? 2U : 1U),
            "the Engine started without the requested helpers");
    if (marked) {
        require(mixed_layers.has_value(), "the decomp trace requires a marked mixed artifact");
        auto& hot = helpers->hot();
        hot.trace_prefill(dma[0]);
        helpers->helper(eo::ExpertHelperRole::Cold).trace_prefill(dma[1]);
        if (fault == EngineFault::MixedPairReplaySubmit) {
            const auto& placement = instance.program->program().experts();
            std::optional<std::uint32_t> fault_layer;
            for (std::int32_t layer = 0; layer < static_cast<std::int32_t>(kReplayTailFirstLayer);
                 ++layer) {
                const auto h = placement.prefill_ticket(ds::LayerSpan::Encoder,
                                                        eo::ExpertHelperRole::Hot, layer);
                const auto c = placement.prefill_ticket(ds::LayerSpan::Encoder,
                                                        eo::ExpertHelperRole::Cold, layer);
                if (h && c && h->request >= ninfer::kExpertPrefillRing &&
                    c->request >= ninfer::kExpertPrefillRing && hot.mixed_prefill(h->layer)) {
                    fault_layer = h->layer;
                    break;
                }
            }
            require(fault_layer.has_value(), "no jointly owned mixed Hot layer after ring wrap");
            helpers->set_prefill_submit_probe([&, layer = fault_layer.value(),
                                               first_visit = true](eo::ExpertHelperRole role,
                                                                   std::uint32_t current) mutable {
                if (role != eo::ExpertHelperRole::Cold || current != layer ||
                    std::exchange(first_visit, false)) {
                    return;
                }
                const auto& hot_packet = helpers->hot().latest_prefill_submission();
                require(hot_packet.shape.layer == layer && hot_packet.mixed &&
                            hot_packet.waits_for_export.has_value(),
                        "Hot did not reach the selected mixed Work layer");
                const auto ids   = helpers->hot().witness_prefill_work(hot_packet);
                const auto& rows = mixed_layers->at(layer);
                std::optional<ninfer::ops::IqExpertCodecPair> first;
                bool heterogeneous = false;
                for (const auto id : ids) {
                    if (id < 0) { continue; }
                    const auto codecs = rows.at(static_cast<std::size_t>(id)).codecs;
                    if (!first) { first = codecs; }
                    heterogeneous |= first->gate_up != codecs.gate_up || first->down != codecs.down;
                }
                require(heterogeneous, "Hot Work did not route to multiple codec pairs");
                print_dma_packet(hot_packet, "encoder", "hot", inputs.pci,
                                 "mixed_work_published=1 before=cold-submit-fault");
                std::cout.flush();
                helpers->inject_round_fault(role, eo::ExpertHelperSet::RoundFault::PrefillSubmit);
            });
        }
    } else if (replay) {
        const auto& placement = instance.program->program().experts();
        const auto hot =
            placement.prefill_ticket(ds::LayerSpan::Encoder, eo::ExpertHelperRole::Hot, 0);
        const auto cold =
            placement.prefill_ticket(ds::LayerSpan::Encoder, eo::ExpertHelperRole::Cold, 0);
        require(hot && cold, "fixture needs both owners at layer 0 to fault after Hot publishes");
        helpers->inject_round_fault(eo::ExpertHelperRole::Cold,
                                    eo::ExpertHelperSet::RoundFault::PrefillSubmit);
    } else {
        helpers->inject_round_fault(eo::ExpertHelperRole::Hot,
                                    eo::ExpertHelperSet::RoundFault::Join);
    }
    {
        Executor executor(instance, options);
        require(executor.available(), "a fresh Engine reports itself unavailable");
        if (marked) {
            const auto tagged = [&] {
                static_cast<void>(
                    submit(executor, instance, 600, 31).wait(nullptr, ninfer::CancellationView{}));
            };
            if (eo::PrefillProfiler::enabled()) {
                eo::PrefillProfiler::get().selected(tagged);
            } else {
                tagged();
            }
            require_dma_trace(dma, records, inputs, replay);
            std::cout << "marked prefill: both role rings drained; DMA overlap requires "
                         "correlated copy timestamps\n";
        }
        if (!trace_only) {
            const auto started = std::chrono::steady_clock::now();
            std::vector<Executor::Submission> submissions;
            submissions.push_back(submit(executor, instance, 600, 31));
            if (!pair) { submissions.push_back(submit(executor, instance, 700, 32)); }
            for (std::size_t i = 0; i < submissions.size(); ++i) {
                const std::string label = "request " + std::to_string(i);
                bool causal             = false;
                try {
                    static_cast<void>(submissions[i].wait(nullptr, ninfer::CancellationView{}));
                } catch (const ninfer::HipError& error) {
                    causal = !replay ||
                             std::string_view(error.what())
                                     .find("injected prefill submit failure of the cold helper") !=
                                 std::string_view::npos;
                }
                require(causal, label + " did not fail with the causal helper fault");
            }
            if (replay) {
                require(std::chrono::steady_clock::now() - started < std::chrono::seconds(15),
                        "partial enqueue drained by deadline rather than aborting at submission");
            }
            require(!executor.available(), "the Engine stayed available after a helper fault");
            bool rejected = false;
            try {
                static_cast<void>(submit(executor, instance, 600, 33));
            } catch (const ninfer::RequestError& error) {
                rejected = error.kind() == ninfer::RequestErrorKind::Unavailable;
            }
            require(rejected, "a poisoned Engine accepted a request");
        }
    }
    if (replay && !trace_only) {
        require(helpers->hot().round_poisoned() &&
                    helpers->helper(eo::ExpertHelperRole::Cold).round_poisoned(),
                "partial enqueue did not poison both started mailboxes");
    }
    // As Engine teardown: the executor first, then a drain, then the instance.
    device.synchronize_all();
    owned->reset();
    if (trace_only) {
        std::cout << "marked prefill: teardown completed\n";
    } else {
        std::cout
            << "engine fault: in-flight requests failed with HipError, the Engine is unavailable, "
               "a later submit was rejected, teardown completed\n";
    }
}

// ---- --program-fault
// -----------------------------------------------------------------------------

void program_fault(const Inputs& inputs) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const ds::LoadedModel model(reader, device);
    std::optional<ds::Program> owner;
    ds::Program& program         = owner.emplace(model, program_options(inputs, 2, 4096), device);
    eo::ExpertHelperSet* helpers = program.expert_helpers();
    require(helpers != nullptr, "the Program started without its expert helper");
    const ds::Lane lane = program.open_lane(1024, ds::LaneSampling{}).value();
    const auto prefilled =
        program.prefill_step(lane, prompt_tokens(300, 11), ds::TurnCheckpoint::Skip);
    require(prefilled.complete, "the prompt did not complete in one step");
    const std::int32_t token    = decode_one(program, lane, prefilled.next.token);
    const std::int64_t position = program.position(lane);
    helpers->inject_round_fault(eo::ExpertHelperRole::Hot, eo::ExpertHelperSet::RoundFault::Join);
    require(throws_hip_error("faulted decode", [&] { decode_one(program, lane, token); }),
            "a decode round with a join fault did not throw HipError");
    require(program.position(lane) == position, "a failed decode round committed its token");
    require(throws_hip_error("next decode", [&] { decode_one(program, lane, token); }),
            "a decode round ran on a poisoned helper");
    const ds::Lane other = program.open_lane(1024, ds::LaneSampling{}).value();
    require(throws_hip_error("prefill",
                             [&] {
                                 static_cast<void>(program.prefill_step(
                                     other, prompt_tokens(300, 12), ds::TurnCheckpoint::Skip));
                             }),
            "a prefill round ran on a poisoned helper");
    require(program.position(other) == 0, "a refused prefill appended its prompt");
    owner.reset();
    std::cout << "program fault: the faulted round committed nothing, the poisoned helper "
                 "refused decode and prefill, teardown completed\n";
}

// ---- --program-partial-fault, --engine-partial-fault
// ---------------------------------------------------------------------------

// Damages every record of `layer` that the helper holds and returns their number.
std::size_t damage_layer(const ds::ExpertPlacement& placement, eo::ExpertHelper& helper,
                         std::int32_t layer, std::uint16_t pattern) {
    std::size_t first = 0;
    for (std::int32_t l = 0; l < layer; ++l) {
        first += static_cast<std::size_t>(placement.table(l).records.ne[0]);
    }
    const auto end       = first + static_cast<std::size_t>(placement.table(layer).records.ne[0]);
    const auto addresses = helper.bank_addresses();
    std::size_t damaged  = 0;
    for (std::size_t record = first; record < end; ++record) {
        if (addresses.at(record) == 0 || !helper.damageable_iq_record(record)) { continue; }
        static_cast<void>(helper.damage_iq_record(record, pattern));
        ++damaged;
    }
    return damaged;
}

std::string environment(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr ? value : "";
}

// Two lanes of 4,096 tokens on the pair with bounded-replay prefill, placed as the environment
// asks.
ninfer::EngineOptions pair_options(const Inputs& inputs) {
    ninfer::EngineOptions options;
    options.artifact_path       = inputs.artifact;
    options.ngram_table_path    = inputs.engram;
    options.max_concurrency     = 2;
    options.max_context         = 4096;
    options.kv_capacity         = ninfer::KvCapacityPolicy::explicit_capacity(2 * 4096);
    options.mixed_forward       = 0;
    options.prefill_mode        = ninfer::PrefillMode::DecoderReplay;
    options.expert_helper_pcis  = {inputs.pci, inputs.cold_pci};
    options.expert_helper_roles = ninfer::ExpertHelperRoles::Ordered;
    options.expert_profile      = environment("NINFER_DEEPSEEK_V4_1_FLASH_PROFILE");
    options.expert_primary_pins = environment("NINFER_DEEPSEEK_V4_1_FLASH_PRIMARY_PINS");
    const std::string split     = environment("NINFER_DEEPSEEK_V4_1_FLASH_PAIR_SPLIT");
    if (!split.empty()) { options.expert_pair_split = ninfer::parse_expert_pair_split_flag(split); }
    return options;
}

std::unique_ptr<Instance> construct_pair(const ninfer::EngineOptions& options,
                                         ninfer::DeviceContext& device) {
    ninfer::targets::ConstructedTarget constructed =
        ninfer::targets::construct_target(options, device);
    auto* const owned = std::get_if<std::unique_ptr<Instance>>(&constructed.active);
    require(owned != nullptr && *owned != nullptr, "the artifact did not construct DeepSeek");
    auto* const helpers = (*owned)->program->program().expert_helpers();
    require(helpers != nullptr && helpers->size() == 2, "the target started without the pair");
    return std::move(*owned);
}

enum class FaultPhase : std::uint8_t { Decode, Verify, Prefill };

const char* phase_name(FaultPhase phase) {
    return phase == FaultPhase::Decode   ? "decode"
           : phase == FaultPhase::Verify ? "verify"
                                         : "prefill";
}

// Which of a card's records a case damages: those it owns, or its copies of other owners' records.
enum class FaultRecords : std::uint8_t { Owned, Copies };

// Injects damage into one card's records of one layer, runs rounds of one phase over it and undoes
// it, on one Program with two lanes and DSpark.
class PartialFaultCases {
public:
    PartialFaultCases(const Inputs& inputs, ds::Program& program)
        : inputs_(inputs), program_(program), helpers_(*program.expert_helpers()) {
        for (std::int32_t layer = 0; layer < ds::kLayers; ++layer) {
            begins_.push_back(begins_.back() + static_cast<std::size_t>(
                                                   program.experts().table(layer).records.ne[0]));
        }
        for (std::size_t role = 0; role < kRoles; ++role) {
            for (const FaultPhase phase : {FaultPhase::Decode, FaultPhase::Verify}) {
                count_uses(role, phase);
            }
        }
    }

    // Runs the three patterns; false when no undamaged round of the phase used such a record.
    bool run(std::size_t role, FaultPhase phase, FaultRecords records) {
        if (phase != FaultPhase::Prefill && std::ranges::max(uses(role, phase, records)) == 0) {
            return false;
        }
        const std::int32_t layer = pick_layer(role, phase, records);
        for (const std::uint16_t pattern : {0xFFFF, 0x7E00, 0x7C00}) {
            run(role, phase, records, layer, pattern);
        }
        return true;
    }

    // The tokens of a decode, a verification and their prefills on undamaged records, and the
    // logits of the last round.
    struct Reference {
        std::vector<std::int32_t> tokens;
        std::vector<float> logits;

        bool operator==(const Reference&) const = default;
    };

    Reference reference() {
        Reference result;
        for (const FaultPhase phase : {FaultPhase::Decode, FaultPhase::Verify}) {
            Requests requests = start(phase);
            for (int round = 0; round < 8; ++round) {
                step(requests, phase);
                result.tokens.insert(result.tokens.end(), requests.next.begin(),
                                     requests.next.end());
            }
            result.logits.resize(static_cast<std::size_t>(ds::kVocab));
            program_.copy_logits(1, result.logits);
            finish();
        }
        return result;
    }

    [[nodiscard]] bool holds_copies(std::size_t role) const {
        return std::ranges::count(copies(role), true) != 0;
    }

private:
    static constexpr std::size_t kRoles   = 2;
    static constexpr int kRounds          = 32;
    static constexpr std::int32_t kDrafts = 5;

    struct Requests {
        std::vector<ds::Lane> lanes;
        std::vector<std::int32_t> next;
    };

    [[nodiscard]] eo::ExpertHelper& helper(std::size_t role) {
        return helpers_.helper(static_cast<eo::ExpertHelperRole>(role));
    }

    [[nodiscard]] const std::string& pci(std::size_t role) const {
        return role == 0 ? inputs_.pci : inputs_.cold_pci;
    }

    [[nodiscard]] const std::vector<bool>& copies(std::size_t role) const {
        return program_.experts().plan().mirrors.at(role);
    }

    // Whether a case may damage the record on this card.
    [[nodiscard]] bool eligible(std::size_t role, FaultRecords records, std::size_t record) {
        const auto& mirrors = copies(role);
        const bool copy     = !mirrors.empty() && mirrors[record];
        return copy == (records == FaultRecords::Copies) &&
               helper(role).damageable_iq_record(record);
    }

    Requests start(FaultPhase phase) {
        Requests requests;
        for (std::uint32_t row = 0; row < (phase == FaultPhase::Verify ? 2U : 1U); ++row) {
            const ds::Lane lane = program_.open_lane(1024, ds::LaneSampling{}).value();
            open_.push_back(lane);
            const auto prefilled =
                program_.prefill_step(lane, prompt_tokens(300, 11 + row), ds::TurnCheckpoint::Skip);
            require(prefilled.complete, "the prompt did not complete in one step");
            requests.lanes.push_back(lane);
            requests.next.push_back(prefilled.next.token);
        }
        return requests;
    }

    // Closes the lanes of every request, faulted ones included.
    void finish() {
        for (const ds::Lane lane : open_) { program_.close_lane(lane); }
        open_.clear();
    }

    [[nodiscard]] std::vector<std::int64_t> lane_positions() const {
        std::vector<std::int64_t> positions;
        positions.reserve(open_.size());
        for (const ds::Lane lane : open_) { positions.push_back(program_.position(lane)); }
        return positions;
    }

    void step(Requests& requests, FaultPhase phase) {
        if (phase == FaultPhase::Decode) {
            requests.next[0] = decode_one(program_, requests.lanes[0], requests.next[0]);
            return;
        }
        const std::vector<std::int32_t> extents(requests.lanes.size(), kDrafts);
        const std::vector<float> temperatures(requests.lanes.size(), 0.0F);
        const ds::SpeculativeRound round =
            program_.speculate(requests.lanes, requests.next, extents, temperatures);
        const std::vector<std::int32_t> counts(round.counts.begin(), round.counts.end());
        const std::vector<std::int32_t> tokens(round.tokens.begin(), round.tokens.end());
        const auto width = static_cast<std::size_t>(round.width);
        program_.resolve_speculation(counts);
        for (std::size_t row = 0; row < counts.size(); ++row) {
            requests.next[row] = tokens[row * width + static_cast<std::size_t>(counts[row]) - 1];
        }
    }

    // The last round's routes that ran on this card, by layer and expert row.
    template <class Visit>
    void visit_routes(std::size_t role, std::int32_t layer, Visit&& visit) {
        for (const std::int32_t row :
             helper(role).joined_a8_packet(static_cast<std::uint32_t>(layer)).ids) {
            if (row >= 0) { visit(begins_[static_cast<std::size_t>(layer)] + row); }
        }
    }

    void count_uses(std::size_t role, FaultPhase phase) {
        Requests requests = start(phase);
        for (int round = 0; round < kRounds; ++round) {
            step(requests, phase);
            for (std::int32_t layer = 0; layer < ds::kLayers; ++layer) {
                visit_routes(role, layer, [&](std::size_t record) {
                    for (const FaultRecords records : {FaultRecords::Owned, FaultRecords::Copies}) {
                        uses(role, phase, records)[static_cast<std::size_t>(layer)] +=
                            eligible(role, records, record) ? 1 : 0;
                    }
                });
            }
        }
        finish();
    }

    std::array<std::int64_t, ds::kLayers>& uses(std::size_t role, FaultPhase phase,
                                                FaultRecords records) {
        return uses_[role][static_cast<std::size_t>(phase)][static_cast<std::size_t>(records)];
    }

    // The layer whose eligible records the undamaged rounds used most; for prefill, whose packets
    // stay on the card, the first layer with at least eight.
    std::int32_t pick_layer(std::size_t role, FaultPhase phase, FaultRecords records) {
        if (phase == FaultPhase::Prefill) {
            for (std::int32_t layer = 0; layer < ds::kLayers; ++layer) {
                if (layer_records(role, records, layer).size() >= 8) { return layer; }
            }
            throw std::runtime_error("no layer has eight records that prefill damage can use");
        }
        const auto& counts = uses(role, phase, records);
        const auto most    = std::ranges::max_element(counts);
        return static_cast<std::int32_t>(most - counts.begin());
    }

    std::vector<std::size_t> layer_records(std::size_t role, FaultRecords records,
                                           std::int32_t layer) {
        std::vector<std::size_t> result;
        const auto l = static_cast<std::size_t>(layer);
        for (std::size_t record = begins_[l]; record < begins_[l + 1]; ++record) {
            if (eligible(role, records, record)) { result.push_back(record); }
        }
        return result;
    }

    void run(std::size_t role, FaultPhase phase, FaultRecords records, std::int32_t layer,
             std::uint16_t pattern) {
        const std::vector<std::size_t> damaged = layer_records(role, records, layer);
        const auto before                      = program_.expert_helper_faults();
        Requests requests;
        if (phase != FaultPhase::Prefill) { requests = start(phase); }
        std::vector<std::vector<std::byte>> saved;
        saved.reserve(damaged.size());
        for (const std::size_t record : damaged) {
            saved.push_back(helper(role).damage_iq_record(record, pattern));
        }

        int clean           = 0;
        std::int64_t routes = 0;
        std::vector<std::int64_t> positions;
        std::string message;
        const auto damaged_routes = [&] {
            std::int64_t count = 0;
            visit_routes(role, layer, [&](std::size_t record) {
                count += std::ranges::binary_search(damaged, record) ? 1 : 0;
            });
            return count;
        };
        try {
            if (phase == FaultPhase::Prefill) {
                static_cast<void>(start(FaultPhase::Decode));
            } else {
                for (; clean < kRounds; ++clean) {
                    positions = lane_positions();
                    step(requests, phase);
                    routes = damaged_routes();
                    require(routes == 0, "a " + std::string(phase_name(phase)) + " round used " +
                                             std::to_string(routes) +
                                             " damaged routes and passed the check: card " +
                                             pci(role) + " layer " + std::to_string(layer));
                }
            }
        } catch (const ninfer::runtime::ExpertHelperDataFault& error) { message = error.what(); }
        require(!message.empty(), "no " + std::string(phase_name(phase)) +
                                      " round used the damaged records of card " + pci(role) +
                                      " layer " + std::to_string(layer));
        if (phase != FaultPhase::Prefill) {
            routes = damaged_routes();
            require(routes > 0, "a round without a damaged route reported a fault: " + message);
        }
        if (phase == FaultPhase::Prefill) { positions = {0}; }
        require(lane_positions() == positions, "the faulted round advanced a lane");
        const std::string round = phase == FaultPhase::Prefill ? "prefill" : "decode";
        require(message.find(round + " round, first at layer " + std::to_string(layer) + ";") !=
                        std::string::npos &&
                    message.find("card " + pci(role)) != std::string::npos,
                "the fault does not name the phase, layer and card: " + message);
        const auto after = program_.expert_helper_faults();
        require(after[role].nonfinite_rounds == before[role].nonfinite_rounds + 1 &&
                    after[1 - role].nonfinite_rounds == before[1 - role].nonfinite_rounds,
                "the counters do not show one non-finite round of this card alone");
        finish();
        bool refused = false;
        try {
            static_cast<void>(start(FaultPhase::Decode));
        } catch (const ninfer::runtime::ExpertHelperDataFault&) { refused = true; }
        require(refused && lane_positions() == std::vector<std::int64_t>{0},
                "a prefill ran after damaged partials");
        finish();

        for (std::size_t i = 0; i < damaged.size(); ++i) {
            helper(role).restore_iq_record(damaged[i], saved[i]);
        }
        helpers_.forget_data_fault();
        std::cout << "case " << (role == 0 ? "hot " : "cold ") << phase_name(phase)
                  << (records == FaultRecords::Copies ? " copies" : "") << " scale=0x" << std::hex
                  << pattern << std::dec << ": layer " << layer << ", " << damaged.size()
                  << " records damaged, " << clean << " rounds without them passed, "
                  << (phase == FaultPhase::Prefill
                          ? std::string("the first prefill")
                          : "the round with " + std::to_string(routes) + " damaged routes")
                  << " failed\n";
    }

    const Inputs& inputs_;
    ds::Program& program_;
    eo::ExpertHelperSet& helpers_;
    std::vector<ds::Lane> open_;
    std::vector<std::size_t> begins_{0};
    // [role][Decode, Verify][records][layer]: eligible routes of the undamaged rounds.
    std::array<std::array<std::array<std::array<std::int64_t, ds::kLayers>, 2>, 2>, kRoles> uses_{};
};

void program_partial_fault(const Inputs& inputs) {
    ninfer::EngineOptions options    = pair_options(inputs);
    options.speculative.backend      = ninfer::SpeculativeBackend::DSpark;
    options.speculative.draft_tokens = 5;
    ninfer::DeviceContext device(0);
    auto instance        = construct_pair(options, device);
    ds::Program& program = instance->program->program();
    {
        PartialFaultCases cases(inputs, program);
        const auto before = cases.reference();
        for (std::size_t role = 0; role < 2; ++role) {
            for (const FaultPhase phase :
                 {FaultPhase::Decode, FaultPhase::Verify, FaultPhase::Prefill}) {
                require(cases.run(role, phase, FaultRecords::Owned),
                        "no undamaged round of a phase used a record that a card owns");
            }
            bool covered = false;
            for (const FaultPhase phase : {FaultPhase::Decode, FaultPhase::Verify}) {
                const bool ran = cases.run(role, phase, FaultRecords::Copies);
                covered        = covered || ran;
                if (!ran) {
                    std::cout << "case " << (role == 0 ? "hot " : "cold ") << phase_name(phase)
                              << " copies: not covered, "
                              << (cases.holds_copies(role) ? "no round used one\n"
                                                           : "the card holds none\n");
                }
            }
            require(covered || !cases.holds_copies(role), "no round used a card's copies");
        }
        require(cases.reference() == before,
                "the requests before and after the restored damage differ");
    }
    device.synchronize_all();
    instance.reset();
    std::cout << "program partial fault: every damaged round was found, undamaged ones repeat "
                 "exactly, teardown completed\n";
}

void failed_round_fault(const Inputs& inputs) {
    // One token takes six routes in every layer, so a round certainly reads a damaged record.
    constexpr std::int32_t kDamagedLayers = 10;
    ninfer::DeviceContext device(0);
    auto instance        = construct_pair(pair_options(inputs), device);
    ds::Program& program = instance->program->program();
    auto& helpers        = *program.expert_helpers();
    const ds::Lane lane  = program.open_lane(1024, ds::LaneSampling{}).value();
    const auto prefilled =
        program.prefill_step(lane, prompt_tokens(300, 11), ds::TurnCheckpoint::Skip);
    require(prefilled.complete, "the prompt did not complete in one step");
    const std::int32_t token = decode_one(program, lane, prefilled.next.token);
    std::size_t damaged      = 0;
    for (std::int32_t layer = 0; layer < kDamagedLayers; ++layer) {
        damaged += damage_layer(program.experts(), helpers.helper(eo::ExpertHelperRole::Cold),
                                layer, 0xFFFF);
    }
    require(damaged != 0, "the cold bank holds no record of the damaged layers");
    helpers.inject_round_fault(eo::ExpertHelperRole::Hot, eo::ExpertHelperSet::RoundFault::Join);
    std::string failure;
    try {
        decode_one(program, lane, token);
    } catch (const ninfer::HipError& error) { failure = error.what(); }
    std::cout << "failed round: " << failure << '\n';
    require(!failure.empty(), "the injected join failure did not surface as a helper failure");
    require(program.helper_data_faulted(), "damage in a failed round was not recorded");
    const auto faults = program.expert_helper_faults();
    require(faults[0].nonfinite_rounds == 0 && faults[1].nonfinite_rounds == 1,
            "the counters do not show one non-finite round of the cold card alone");
    device.synchronize_all();
    instance.reset();
    std::cout << "failed round: damage recorded beside the helper failure, teardown completed\n";
}

// The card's average board power in watts, from its hwmon sensor.
double board_watts(const std::string& pci) {
    for (const auto& entry :
         std::filesystem::directory_iterator("/sys/bus/pci/devices/" + pci + "/hwmon")) {
        std::ifstream sensor(entry.path() / "power1_average");
        double microwatts = 0.0;
        if (sensor >> microwatts) { return microwatts * 1e-6; }
    }
    throw std::runtime_error("no power sensor for " + pci);
}

// Mean board power of both cards while the Program is idle, without and with rechecks at the
// production interval. The order off, on, on, off cancels a linear drift such as cooling.
void measure_idle_power(const Inputs& inputs, ds::Program& program) {
    constexpr auto kSettle                    = std::chrono::seconds(15);
    constexpr auto kMeasure                   = std::chrono::seconds(30);
    constexpr std::array<bool, 4> kRechecking = {false, true, true, false};
    using Clock                               = std::chrono::steady_clock;
    for (const bool recheck : kRechecking) {
        const auto started = Clock::now();
        auto next_sample   = started + kSettle;
        std::array<double, 2> sum{};
        int samples = 0;
        while (Clock::now() < started + kSettle + kMeasure) {
            if (recheck) { static_cast<void>(program.recheck_experts()); }
            if (Clock::now() >= next_sample) {
                sum[0] += board_watts(inputs.pci);
                sum[1] += board_watts(inputs.cold_pci);
                ++samples;
                next_sample += std::chrono::seconds(1);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        std::cout << "idle power, rechecks " << (recheck ? "on" : "off") << ": hot "
                  << sum[0] / samples << " W, cold " << sum[1] / samples << " W (" << samples
                  << " samples)\n";
    }
}

void record_recheck(const Inputs& inputs) {
    ninfer::DeviceContext device(0);
    auto instance        = construct_pair(pair_options(inputs), device);
    ds::Program& program = instance->program->program();
    auto& helpers        = *program.expert_helpers();
    const ds::Lane lane  = program.open_lane(2048, ds::LaneSampling{}).value();
    const auto prefilled =
        program.prefill_step(lane, prompt_tokens(300, 11), ds::TurnCheckpoint::Skip);
    require(prefilled.complete, "the prompt did not complete in one step");
    std::int32_t token = decode_one(program, lane, prefilled.next.token);

    std::array<std::uint64_t, 2> parts{};
    std::array<std::vector<std::uint64_t>, 2> addresses;
    for (std::size_t i = 0; i < 2; ++i) {
        addresses[i] = helpers.helper(static_cast<eo::ExpertHelperRole>(i)).bank_addresses();
        parts[i]     = 2 * static_cast<std::uint64_t>(std::ranges::count_if(
                               addresses[i], [](std::uint64_t address) { return address != 0; }));
        require(parts[i] != 0, "a bank holds no record");
    }
    const auto pass_complete = [&](const std::array<std::uint64_t, 2>& start) {
        const auto faults = program.expert_helper_faults();
        return faults[0].rechecked_parts >= start[0] + parts[0] &&
               faults[1].rechecked_parts >= start[1] + parts[1];
    };
    using Clock = std::chrono::steady_clock;
    // The longest host time of one step, and of one part from its queueing to its result.
    Clock::duration longest_step{}, longest_part{};
    std::uint64_t steps = 0;
    const auto started  = Clock::now();
    while (!pass_complete({})) {
        const auto begin  = Clock::now();
        const auto before = program.expert_helper_faults();
        static_cast<void>(helpers.recheck_records());
        longest_step = std::max(longest_step, Clock::now() - begin);
        while (true) {
            const auto now = program.expert_helper_faults();
            if (now[0].rechecked_parts > before[0].rechecked_parts &&
                now[1].rechecked_parts > before[1].rechecked_parts) {
                break;
            }
            static_cast<void>(helpers.recheck_records());
        }
        longest_part = std::max(longest_part, Clock::now() - begin);
        // A round may start while a part is still queued.
        if (++steps % 512 == 0) { token = decode_one(program, lane, token); }
    }
    const auto milliseconds = [](Clock::duration elapsed) {
        return std::chrono::duration<double, std::milli>(elapsed).count();
    };
    std::cout << "record recheck: " << parts[0] << " hot and " << parts[1]
              << " cold parts intact in " << milliseconds(Clock::now() - started) / 1000.0
              << " s; longest step " << milliseconds(longest_step) << " ms, longest part "
              << milliseconds(longest_part) << " ms\n";

    measure_idle_power(inputs, program);

    // Two wrong reads of a card are tolerated, and the server goes on.
    for (std::uint64_t reads = 1; reads <= 2; ++reads) {
        helpers.helper(eo::ExpertHelperRole::Cold).bank_check()->inject_wrong_read();
        const auto begin = Clock::now();
        while (program.expert_helper_faults()[1].transient_reads < reads) {
            require(Clock::now() - begin < std::chrono::seconds(30),
                    "an injected wrong read was not counted");
            static_cast<void>(helpers.recheck_records());
        }
        std::cout << "wrong read " << reads << ": found and read again in "
                  << milliseconds(Clock::now() - begin) << " ms\n";
        token = decode_one(program, lane, token);
    }
    require(program.expert_helper_faults()[1].damaged_records == 0 &&
                !program.helper_data_faulted(),
            "a transient read was treated as damage");

    // The last cold record that can be damaged, so that the pass covers nearly the whole bank.
    auto& cold         = helpers.helper(eo::ExpertHelperRole::Cold);
    std::size_t record = addresses[1].size();
    while (record != 0 && !cold.damageable_iq_record(record - 1)) { --record; }
    require(record-- != 0, "the cold bank holds no record that can be damaged");
    static_cast<void>(cold.damage_iq_record(record, 0xFFFF));
    std::size_t first  = 0;
    std::int32_t layer = 0;
    while (record >=
           first + static_cast<std::size_t>(program.experts().table(layer).records.ne[0])) {
        first += static_cast<std::size_t>(program.experts().table(layer).records.ne[0]);
        ++layer;
    }
    const auto faults = program.expert_helper_faults();
    const std::array start{faults[0].rechecked_parts, faults[1].rechecked_parts};
    std::string message;
    try {
        while (!pass_complete({start[0] + 2, start[1] + 2})) {
            static_cast<void>(helpers.recheck_records());
        }
    } catch (const ninfer::runtime::ExpertHelperDataFault& error) { message = error.what(); }
    std::cout << "damaged record: " << message << '\n';
    require(message.find("card " + inputs.cold_pci + " (cold) layer=" + std::to_string(layer) +
                         " record=" + std::to_string(record - first) + " part=1 ") !=
                    std::string::npos &&
                message.find("stored bytes are damaged") != std::string::npos,
            "the recheck did not name the damaged card, layer, record and part");
    require(program.expert_helper_faults()[1].damaged_records == 1,
            "the counter does not show the damaged record");
    bool refused = false;
    try {
        decode_one(program, lane, token);
    } catch (const ninfer::runtime::ExpertHelperDataFault&) { refused = true; }
    require(refused, "a decode round ran on a damaged bank");
    device.synchronize_all();
    instance.reset();
    std::cout << "record recheck: damage found, decode refused, teardown completed\n";
}

// Times rounds of `lanes` requests with `drafts` drafts each, plain decode rounds without any;
// every round commits one token.
void measure_recheck_load(ds::Program& program, std::uint32_t lanes, std::int32_t drafts) {
    constexpr int kWarmup = 64;
    constexpr int kBlocks = 500;
    // Untimed steps of each block, so that the timed ones sample the parts of every layer: a card
    // has about 7,700.
    constexpr std::uint64_t kSkippedParts = 13;
    std::vector<ds::Lane> open;
    std::vector<std::int32_t> next;
    for (std::uint32_t row = 0; row < lanes; ++row) {
        open.push_back(program.open_lane(4096, ds::LaneSampling{}).value());
        const auto prefilled = program.prefill_step(open.back(), prompt_tokens(300, 11 + row),
                                                    ds::TurnCheckpoint::Skip);
        require(prefilled.complete, "the prompt did not complete in one step");
        next.push_back(prefilled.next.token);
    }
    const std::vector<std::int32_t> extents(lanes, drafts);
    const std::vector<float> temperatures(lanes, 0.0F);
    const std::vector<std::int32_t> one(lanes, 1);
    const auto run_round = [&] {
        if (drafts == 0) {
            std::vector<ds::SampledToken> sampled(lanes);
            program.decode(open, next, sampled);
            for (std::size_t row = 0; row < next.size(); ++row) { next[row] = sampled[row].token; }
            return;
        }
        const ds::SpeculativeRound round = program.speculate(open, next, extents, temperatures);
        for (std::size_t row = 0; row < next.size(); ++row) {
            next[row] = round.tokens[row * static_cast<std::size_t>(round.width)];
        }
        program.resolve_speculation(one);
    };
    const auto timed_round = [&](bool recheck) {
        const auto begin = std::chrono::steady_clock::now();
        if (recheck) { static_cast<void>(program.expert_helpers()->recheck_records()); }
        run_round();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
            .count();
    };
    const auto skip_parts = [&] {
        const auto start = program.expert_helper_faults();
        const auto ready = [&] {
            const auto now = program.expert_helper_faults();
            return now[0].rechecked_parts >= start[0].rechecked_parts + kSkippedParts &&
                   now[1].rechecked_parts >= start[1].rechecked_parts + kSkippedParts;
        };
        while (!ready()) { static_cast<void>(program.expert_helpers()->recheck_records()); }
        run_round(); // Waits for the part that the last step left queued.
    };
    for (int round = 0; round < kWarmup; ++round) { static_cast<void>(timed_round(false)); }
    double plain = 0.0, sum = 0.0, squares = 0.0;
    for (int block = 0; block < kBlocks; ++block) {
        skip_parts();
        const double first  = timed_round(false);
        const auto untimed  = program.expert_helper_faults();
        const double second = timed_round(true);
        const double third  = timed_round(true);
        const auto timed    = program.expert_helper_faults();
        for (std::size_t card = 0; card < timed.size(); ++card) {
            require(timed[card].rechecked_parts == untimed[card].rechecked_parts + 2,
                    "a timed step found the part before it unfinished");
        }
        const double fourth = timed_round(false);
        const double added  = (second + third - first - fourth) / 2.0;
        plain += (first + fourth) / 2.0;
        sum += added;
        squares += added * added;
    }
    const auto after = program.expert_helper_faults();
    for (std::size_t card = 0; card < after.size(); ++card) {
        // The outcome of the last part is still to be taken.
        require(after[card].rechecked_parts >=
                    before[card].rechecked_parts + kBlocks * (kSkippedParts + 2) - 1,
                "a round started before the part of an earlier step had finished");
    }
    const double mean     = sum / kBlocks;
    const double variance = (squares - sum * mean) / (kBlocks - 1);
    const double half     = 1.96 * std::sqrt(variance / kBlocks);
    std::cout << "recheck load: " << lanes << " lanes, " << drafts + 1 << " columns each: round "
              << plain / kBlocks << " ms; a recheck adds " << mean << " ms [" << mean - half << ", "
              << mean + half << "], every " << ds::Program::kRecheckInterval.count()
              << " ms that is "
              << 100.0 * mean / static_cast<double>(ds::Program::kRecheckInterval.count())
              << "% of the time\n";
    for (const ds::Lane lane : open) { program.close_lane(lane); }
}

void recheck_load(const Inputs& inputs) {
    ninfer::EngineOptions options    = pair_options(inputs);
    options.max_concurrency          = 4;
    options.kv_capacity              = ninfer::KvCapacityPolicy::explicit_capacity(4 * 4096);
    options.speculative.backend      = ninfer::SpeculativeBackend::DSpark;
    options.speculative.draft_tokens = 4;
    ninfer::DeviceContext device(0);
    auto instance        = construct_pair(options, device);
    ds::Program& program = instance->program->program();
    measure_recheck_load(program, 1, 0);
    measure_recheck_load(program, 1, 4);
    measure_recheck_load(program, 4, 2);
    require(!program.helper_data_faulted(), "a recheck found damage");
    device.synchronize_all();
    instance.reset();
}

void engine_partial_fault(const Inputs& inputs) {
    const auto disk = std::filesystem::temp_directory_path() / "ninfer_partial_fault_kv";
    require(!std::filesystem::exists(disk), disk.string() + " exists; move it away first");
    ninfer::EngineOptions options  = pair_options(inputs);
    options.kv_ram_capacity_bytes  = std::size_t{1} << 30;
    options.kv_disk_capacity_bytes = std::size_t{1} << 30;
    options.kv_disk_location       = disk;
    ninfer::DeviceContext device(options.device);
    auto owned                   = construct_pair(options, device);
    Instance& instance           = *owned;
    const auto& placement        = instance.program->program().experts();
    eo::ExpertHelperSet* helpers = instance.program->program().expert_helpers();
    // The probe runs on the worker thread, which owns the helpers' streams.
    std::atomic<bool> armed{false};
    std::atomic<bool> retained{false};
    std::atomic<std::size_t> damaged{0};
    helpers->set_prefill_submit_probe([&](eo::ExpertHelperRole role, std::uint32_t) {
        if (role == eo::ExpertHelperRole::Hot && armed.exchange(false)) {
            retained =
                instance.program->has_retained_lane(0) || instance.program->has_retained_lane(1);
            damaged = damage_layer(placement, helpers->hot(), 0, 0x7C00);
        }
    });
    {
        Executor executor(instance, options);
        static_cast<void>(
            submit(executor, instance, 600, 31, true).wait(nullptr, ninfer::CancellationView{}));
        const auto before = executor.runtime_stats();
        require(before.kv_ram_captures == 0 && before.kv_disk_captures == 0,
                "the finished request already reached a tier");
        armed          = true;
        auto damaged_a = submit(executor, instance, 700, 32);
        auto damaged_b = submit(executor, instance, 700, 33);
        for (auto* const request : {&damaged_a, &damaged_b}) {
            bool typed = false;
            try {
                static_cast<void>(request->wait(nullptr, ninfer::CancellationView{}));
            } catch (const ninfer::RequestError& error) {
                std::cout << "request: " << error.what() << '\n';
                typed = error.kind() == ninfer::RequestErrorKind::ExpertHelperFault &&
                        std::string_view(error.what()).find("card " + inputs.pci) !=
                            std::string_view::npos;
            }
            require(typed, "a request did not fail with the typed helper fault");
        }
        require(damaged != 0, "the hot bank holds no record of layer 0");
        require(retained, "no lane was retained when the fault happened");
        require(!executor.available(), "the Engine stayed available after damaged partials");
        const auto after = executor.runtime_stats();
        require(after.expert_helper_faults.size() == 2 &&
                    after.expert_helper_faults[0].nonfinite_rounds +
                            after.expert_helper_faults[0].out_of_range_rounds !=
                        0 &&
                    after.expert_helper_faults[1].nonfinite_rounds == 0 &&
                    after.expert_helper_faults[1].out_of_range_rounds == 0,
                "the counters do not name the hot card alone");
        require(after.kv_ram_captures == 0 && after.kv_disk_captures == 0 &&
                    after.kv_disk_entry_count == 0,
                "the failed Engine stored state in a tier");
    }
    device.synchronize_all();
    owned.reset();
    std::cout << "engine partial fault: " << damaged
              << " records damaged, both requests failed with the typed error, no state was "
                 "stored, teardown completed; the test directory is "
              << disk << '\n';
}

// ---- --residency-fault
// ---------------------------------------------------------------------------

void residency_fault(const Inputs& inputs) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const ds::LoadedModel model(reader, device);
    ds::ProgramOptions options = program_options(inputs, 2, 4096);
    options.expert_residency   = eo::ExpertResidencyMode::Adaptive;
    // No epoch ever ends, so only the requested exchange runs.
    options.expert_movement.epoch_rounds    = 1 << 30;
    options.expert_movement.epoch_exchanges = 0;
    {
        std::optional<ds::Program> owner;
        ds::Program& program          = owner.emplace(model, options, device);
        eo::ExpertMovement& movement  = *program.expert_movement();
        eo::ExpertHelper& hot         = program.expert_helpers()->hot();
        const eo::ExpertDirectory& at = *program.experts().directory();
        const ds::Lane lane           = program.open_lane(1024, ds::LaneSampling{}).value();
        const auto prefilled =
            program.prefill_step(lane, prompt_tokens(200, 77), ds::TurnCheckpoint::Skip);
        require(prefilled.complete, "the prompt did not complete in one step");
        // A RAM record and a bank record of one class.
        std::optional<eo::ExpertExchange> exchange;
        for (std::size_t c = 0; c < at.classes() && !exchange; ++c) {
            std::int32_t up = -1, down = -1;
            for (std::int32_t code = 0; code < at.records() && (up < 0 || down < 0); ++code) {
                if (eo::index_of(at.record_class(code)) != c) { continue; }
                if (up < 0 && at.location(code) == eo::ExpertLocation::Ram) { up = code; }
                if (down < 0 && at.location(code) == eo::ExpertLocation::Helper) { down = code; }
            }
            if (up >= 0 && down >= 0) {
                exchange = eo::ExpertExchange{
                    .kind = eo::ExpertExchangeKind::HelperRam, .up = up, .down = down};
            }
        }
        if (!exchange) { throw std::runtime_error("no class has both a RAM and a bank record"); }
        // The hold keeps the copy unfinished, which an expiry needs to fire at all, and must
        // outlast the teardown below, whose retention depends on the copy still being queued.
        hot.inject_bulk_copy_fault(eo::ExpertHelper::BulkCopyFault::Hold, std::chrono::seconds(30));
        movement.request(*exchange);
        // Boundaries start the exchange, then queue its first copy: the bank record into RAM.
        constexpr auto kHelperToRam = static_cast<std::size_t>(eo::ExpertMoveEdge::HelperToRam);
        for (int poll = 0; poll < 8 && movement.stats().copies[kHelperToRam] == 0; ++poll) {
            static_cast<void>(program.poll_idle_expert_movement());
        }
        require(movement.stats().copies[kHelperToRam] == 1 && hot.bulk_copies_in_flight() == 1,
                "the fault case has no x4 copy in flight");
        hot.inject_bulk_copy_fault(eo::ExpertHelper::BulkCopyFault::Expiry);
        require(throws_hip_error("expired boundary",
                                 [&] { static_cast<void>(program.poll_idle_expert_movement()); }),
                "the expiry did not fail the boundary with HipError");
        require(movement.stats().commits == 0, "a faulted exchange committed");
        require(throws_hip_error("next decode",
                                 [&] { decode_one(program, lane, prefilled.next.token); }),
                "a decode round ran on a helper poisoned by the expiry");
        const std::string teardown = captured_stderr([&] { owner.reset(); });
        std::cerr << teardown;
        for (const char* retained : {"expert movement retaining the RAM pool",
                                     "expert helper set retaining", "expert placement retaining"}) {
            require(teardown.find(retained) != std::string::npos,
                    std::string("the expiry teardown did not report: ") + retained);
        }
    }
    std::cout << "residency fault: the boundary failed, nothing committed, the helper refused "
                 "decode, teardown kept the RAM pool, the helper set and the placement\n";
}

// ---- --residency-schedule
// ------------------------------------------------------------------------

void residency_schedule(const Inputs& inputs) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const ds::LoadedModel model(reader, device);
    require(model.view().dspark.has_value(), "the schedule needs the DSpark companion");
    constexpr std::int32_t kLanes   = 8;
    constexpr std::int32_t kShort   = 4096;
    constexpr std::int32_t kContext = 49152;
    constexpr std::int32_t kDrafts  = 3;
    ds::ProgramOptions options      = program_options(inputs, kLanes, kContext);
    // Seven short lanes and the long one.
    options.kv_capacity_pages =
        static_cast<std::int32_t>((kLanes - 1) * ds::pages_for(kShort) + ds::pages_for(kContext));
    options.dspark                   = true;
    options.expert_residency         = eo::ExpertResidencyMode::Adaptive;
    eo::ExpertMovementParams& params = options.expert_movement;
    params.poison_freed              = true;
    params.epoch_rounds              = 2;
    params.half_life_lookups         = 1 << 16;
    params.guard_lookups             = 1 << 10;
    params.hysteresis                = 1.0;
    params.margin_lookups            = 1.0;
    params.gen5_starts               = 4;
    params.gen5_in_flight            = 4;
    params.x4_starts                 = 2;
    params.x4_in_flight              = 2;
    ds::Program program(model, options, device);
    eo::ExpertMovement& movement = *program.expert_movement();

    std::vector<float> logits;
    const auto require_finite = [&](std::int32_t columns, std::span<const std::int32_t> checked,
                                    const char* where) {
        logits.resize(static_cast<std::size_t>(ds::kVocab) * static_cast<std::size_t>(columns));
        program.copy_logits(columns, logits);
        for (const std::int32_t column : checked) {
            const auto row = std::span<const float>(logits).subspan(
                static_cast<std::size_t>(column) * ds::kVocab, ds::kVocab);
            require(std::ranges::all_of(row, [](float v) { return std::isfinite(v); }),
                    std::string("non-finite logits after ") + where);
        }
    };

    std::vector<ds::Lane> lanes;
    std::vector<std::int32_t> anchors;
    for (std::int32_t row = 0; row < kLanes - 1; ++row) {
        lanes.push_back(program.open_lane(kShort, ds::LaneSampling{}).value());
        const auto step = program.prefill_step(lanes.back(),
                                               prompt_tokens(200 + static_cast<std::uint32_t>(row),
                                                             900 + static_cast<std::uint32_t>(row)),
                                               ds::TurnCheckpoint::Skip);
        require(step.complete, "a short schedule prefill did not complete");
        anchors.push_back(step.next.token);
    }
    std::int64_t rounds = 0;
    std::vector<std::int32_t> checked, counts, tokens;
    const auto speculative_round = [&] {
        const std::vector<std::int32_t> extents(lanes.size(), kDrafts);
        const std::vector<float> temperatures(lanes.size(), 0.0F);
        const ds::SpeculativeRound round = program.speculate(lanes, anchors, extents, temperatures);
        // The round's spans are valid until the next Program call.
        const std::int32_t width = round.width;
        counts.assign(round.counts.begin(), round.counts.end());
        tokens.assign(round.tokens.begin(), round.tokens.end());
        checked.clear();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            for (std::int32_t j = 0; j <= round.extents[row]; ++j) {
                checked.push_back(static_cast<std::int32_t>(row) * width + j);
            }
        }
        require_finite(static_cast<std::int32_t>(lanes.size()) * width, checked,
                       "a verification round");
        program.resolve_speculation(counts);
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            anchors[row] = tokens[row * static_cast<std::size_t>(width) +
                                  static_cast<std::size_t>(counts[row]) - 1];
        }
        ++rounds;
    };
    for (int round = 0; round < 96; ++round) { speculative_round(); }

    // A 40,000-token prompt: three super-chunks, each ending at a movement boundary, with
    // verification rounds of the other lanes between them, as the Engine interleaves them.
    const Tokens long_prompt       = prompt_tokens(40000, 4242);
    const ds::Lane long_lane       = program.open_lane(kContext, ds::LaneSampling{}).value();
    std::size_t consumed           = 0;
    std::int64_t prefill_in_flight = 0, prefill_commits = 0;
    for (;;) {
        // A super-chunk that starts with exchanges in flight ends at a boundary that services
        // them; whether a copy has completed by then follows the DMA timing, so commits there
        // are reported, not required.
        if (!movement.idle()) { ++prefill_in_flight; }
        const std::int64_t commits = movement.stats().commits;
        const auto step = program.prefill_step(long_lane, std::span(long_prompt).subspan(consumed),
                                               ds::TurnCheckpoint::Skip);
        consumed += static_cast<std::size_t>(step.consumed);
        if (movement.stats().commits > commits) { ++prefill_commits; }
        if (step.complete) {
            const std::array<std::int32_t, 1> last{0};
            require_finite(1, last, "the long prefill");
            lanes.push_back(long_lane);
            anchors.push_back(step.next.token);
            break;
        }
        for (int round = 0; round < 4; ++round) { speculative_round(); }
    }
    for (int round = 0; round < 96; ++round) { speculative_round(); }
    program.settle_expert_movement();
    const eo::ExpertMovementStats& stats = movement.stats();
    require(stats.epochs > 0 && stats.completed[0] > 0 && stats.completed[1] > 0,
            "the schedule did not complete both exchange kinds (P-RAM " +
                std::to_string(stats.completed[0]) + ", H-RAM " +
                std::to_string(stats.completed[1]) + ")");
    require(prefill_in_flight > 0,
            "no super-chunk of the long prefill ran with exchanges in flight");
    const std::int32_t swept = program.verify_expert_residency();
    for (const ds::Lane lane : lanes) { program.close_lane(lane); }
    std::cout << "residency schedule: " << rounds << " K" << kDrafts << " rounds of up to "
              << kLanes << " lanes, " << stats.epochs << " epochs, exchanges P-RAM "
              << stats.completed[0] << " H-RAM " << stats.completed[1] << ", " << stats.commits
              << " commits; " << prefill_in_flight
              << " super-chunks began with exchanges in flight, " << prefill_commits
              << " ended with commits; " << swept << " records verified\n";
}

} // namespace

int main(int argc, char** argv) {
    const std::string_view mode = argc >= 2 ? std::string_view(argv[1]) : std::string_view{};
    const bool trace = mode == "--marked-prefill-trace" || mode == "--marked-replay-prefill-trace";
    const bool marked =
        argc == 3 && mode == "--pair-replay-fault" && std::string_view(argv[2]) == "decomp";
    if (!marked &&
        (argc != 2 || (mode != "--pair-replay-fault" && mode != "--engine-fault" &&
                       mode != "--program-fault" && mode != "--program-partial-fault" &&
                       mode != "--failed-round-fault" && mode != "--engine-partial-fault" &&
                       mode != "--record-recheck" && mode != "--recheck-load" &&
                       mode != "--residency-fault" && mode != "--residency-schedule" && !trace))) {
        std::cerr << "usage: " << argv[0]
                  << " --engine-fault | --pair-replay-fault [decomp] | --program-fault |"
                     " --program-partial-fault | --failed-round-fault | --engine-partial-fault | "
                     "--record-recheck | --recheck-load |"
                     " --residency-fault | --residency-schedule | --marked-prefill-trace |"
                     " --marked-replay-prefill-trace\n";
        return 2;
    }
    const char* artifact = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS");
    const char* engram   = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM");
    const char* pci      = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI");
    if (artifact == nullptr || *artifact == '\0' || engram == nullptr || *engram == '\0' ||
        pci == nullptr || *pci == '\0') {
        std::cout << "skip: NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS, NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM "
                     "and NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI are required\n";
        return 77;
    }
    try {
        const char* cold = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI");
        const bool pair  = mode == "--pair-replay-fault" || mode == "--program-partial-fault" ||
                           mode == "--failed-round-fault" || mode == "--engine-partial-fault" ||
                           mode == "--record-recheck" || mode == "--recheck-load" || trace;
        if (pair && (cold == nullptr || *cold == '\0')) {
            std::cout << "skip: the pair needs NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI\n";
            return 77;
        }
        const Inputs inputs{.artifact = artifact,
                            .engram   = engram,
                            .pci      = ninfer::normalize_helper_pci(pci),
                            .cold_pci = cold != nullptr ? ninfer::normalize_helper_pci(cold) : ""};
        if (mode == "--engine-fault") {
            engine_fault(inputs, EngineFault::Join);
        } else if (mode == "--pair-replay-fault") {
            engine_fault(inputs, marked ? EngineFault::MixedPairReplaySubmit
                                        : EngineFault::PairReplaySubmit);
        } else if (trace) {
            engine_fault(inputs, mode == "--marked-prefill-trace" ? EngineFault::TraceFull
                                                                  : EngineFault::TraceReplay);
        } else if (mode == "--program-fault") {
            program_fault(inputs);
        } else if (mode == "--program-partial-fault") {
            program_partial_fault(inputs);
        } else if (mode == "--failed-round-fault") {
            failed_round_fault(inputs);
        } else if (mode == "--engine-partial-fault") {
            engine_partial_fault(inputs);
        } else if (mode == "--record-recheck") {
            record_recheck(inputs);
        } else if (mode == "--recheck-load") {
            recheck_load(inputs);
        } else if (mode == "--residency-fault") {
            residency_fault(inputs);
        } else {
            residency_schedule(inputs);
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
