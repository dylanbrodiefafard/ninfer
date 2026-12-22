// Decoder bounded-replay prefill of deepseek-v4.1-flash/gsq-rco-coder at the Program level, on the
// real artifact and Engram tier (plans/deepseek-v4.1-flash.md Section 4.3). One LoadedModel serves
// a full-forward Program and then a replay Program (built one after the other; each pins the
// routed experts the device cannot hold). The cases:
//
//   - window-sized prompts: a prompt of at most 128 tokens runs the full forward in replay mode, so
//     its first-token logits equal the full Program's bit for bit;
//   - long prompts: a replayed 600-token prompt is deterministic (two lanes, equal logits), and its
//     KL and top-1 against the full forward are reported (the quality gate is the parity tool's);
//   - refusal: a prompt that spans two super-chunks leaves its lane mid-replay after the first
//     step; decode, verify, both append routes, a step whose rest cannot hold the 128-token tail,
//     retain_lane, checkpoint_position and a Live reopen, fork or image throw std::logic_error, and
//     the completing step then makes the lane decodable;
//   - boundary: a prompt whose first step ends at a prefill boundary completes its replay there,
//     so the rest equals the same tokens appended to a lane that completed the prefix as a prompt
//     and to a lane restored from both the live image and the compressed-KV pages at the boundary;
//   - turn checkpoint: a replayed prompt's checkpoint at P - 1 resumes a replayed continuation
//     that equals the cold replay of the whole sequence bit for bit, and a one-token regeneration
//     whose logits stay within route tolerance of the prompt's (a one-column forward against the
//     128-column decoder tail); retain_at_checkpoint and a Checkpoint reopen of a lane mid-replay
//     end its replay, so the lane then takes continuations of any length;
//   - split tail: a prompt of 4,096 + 50 tokens keeps its decoder tail from two sub-chunks; it
//     equals the same prompt in a Program of 2,000-column sub-chunks, which keeps it from one;
//   - super-chunk sizing: a prompt of 16,384 + 50 tokens ends its first step 128 tokens early so
//     that the completing step holds the whole tail;
//   - retained continuation: a lane prefilled by replay and a lane prefilled by the full forward
//     hold the same encoder state and global KV but different decoder rings; a replayed suffix of
//     at least 128 tokens reads only the former, so both lanes then give bit-identical logits,
//     decode tokens and (with the DSpark companion) speculative rounds. A third lane replays the
//     history and suffix cold, in one prompt. On the pair the history ends at an encoder
//     sub-chunk boundary, so the cold and held arms have the same encoder geometry and the same
//     split decoder tail. Compare their live decoder and DSpark bytes before any decode;
//   - replay tier transport: RAM and a reopened SSD restore both the frontier and the turn
//     checkpoint into independent pages and a new live image, compared byte for byte;
//   - short continuation: a suffix shorter than the tail appended to a replayed history runs the
//     full forward over the held decoder rings, so its logits, sampled token and following decode
//     rounds equal a full-forward append of the same suffix to the same history bit for bit.
//
// Skips (77) without NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS and NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM.
// Run with no helper or the static pair. Pair comparisons across different forward shapes
// are numerical; exact comparisons exercise matched continuations and image transport.

#include "artifact/reader.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "runtime/kv_tiers/host_tiers.h"
#include "targets/deepseek_v4_1_flash/impl/engine/continuation_image.h"
#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/program.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

namespace ds   = ninfer::targets::deepseek_v4_1_flash;
namespace tier = ninfer::runtime::kv_tiers;

using Tokens = std::vector<std::int32_t>;
using Logits = std::vector<float>;

constexpr std::int32_t kContext   = 20480;
constexpr std::int32_t kLanes     = 3;
constexpr std::int32_t kLongSplit = ds::Program::kSuperChunkTokens + 300;
constexpr std::int32_t kShifted   = ds::Program::kSuperChunkTokens + 50;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

// Deterministic in-vocabulary tokens after BOS; the content only needs to differ between prompts.
Tokens prompt_tokens(std::int32_t count, std::uint32_t seed) {
    Tokens tokens(static_cast<std::size_t>(count));
    std::uint32_t state = seed;
    tokens[0]           = 0;
    for (std::size_t i = 1; i < tokens.size(); ++i) {
        state     = state * 1664525U + 1013904223U;
        tokens[i] = static_cast<std::int32_t>(1000U + (state >> 8) % 100000U);
    }
    return tokens;
}

ds::ProgramOptions program_options(const char* engram, const ds::LoadedModel& model,
                                   ninfer::PrefillMode mode, std::int32_t prefill_chunk = 4096) {
    ds::ProgramOptions options;
    options.prefill_chunk     = prefill_chunk;
    options.engram_tier       = engram;
    options.lanes             = kLanes;
    options.max_context       = kContext;
    options.kv_capacity_pages = static_cast<std::int32_t>(kLanes * ds::pages_for(kContext));
    options.max_verify_width  = 1;
    options.prefill_mode      = mode;
    options.dspark            = model.view().dspark.has_value();
    const char* hot           = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI");
    const char* cold          = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI");
    if (hot != nullptr || cold != nullptr) {
        require(hot != nullptr && cold != nullptr, "replay coverage needs both helper addresses");
        options.expert_helper_pcis  = {hot, cold};
        options.expert_helper_roles = ninfer::ExpertHelperRoles::Ordered;
    }
    return options;
}

ds::Lane open(ds::Program& program) {
    const std::optional<ds::Lane> lane = program.open_lane(kContext, ds::LaneSampling{});
    if (!lane) { throw std::runtime_error("no lane or pages free"); }
    return *lane;
}

// Runs prefill steps until the prompt completes; returns the sampled token and the last
// position's logits. A capture takes the turn checkpoint `turn_tail` tokens before the end.
std::pair<ds::SampledToken, Logits>
prefill(ds::Program& program, ds::Lane lane, std::span<const std::int32_t> prompt,
        ds::TurnCheckpoint turn_checkpoint = ds::TurnCheckpoint::Skip, std::size_t turn_tail = 1) {
    std::size_t done = 0;
    ds::PrefillStep step;
    do {
        const std::span rest = prompt.subspan(done);
        const auto frontier =
            turn_checkpoint == ds::TurnCheckpoint::Skip
                ? std::nullopt
                : std::optional(static_cast<std::int32_t>(rest.size() - turn_tail));
        step = program.prefill_step(lane, rest, turn_checkpoint, nullptr, std::nullopt,
                                    ds::Program::PrefillCompletion::Accept, frontier);
        done += static_cast<std::size_t>(step.consumed);
    } while (!step.complete);
    Logits logits(static_cast<std::size_t>(ds::kVocab));
    program.copy_logits(1, logits);
    return {step.next, logits};
}

// The bytes of one image of the lane.
std::vector<std::byte> lane_image(ds::Program& program, ds::Lane lane, ds::SlotImage image,
                                  ninfer::DeviceContext& device) {
    std::vector<std::byte> bytes(program.lane_image_bytes());
    static_cast<void>(program.save_lane_image(lane, image, bytes.data(), device.stream));
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    return bytes;
}

// Whether `layers` consecutive rings from byte `offset` of two lane images at `position` hold the
// same window, the rows of the last 128 positions.
bool windows_equal(std::span<const std::byte> a, std::span<const std::byte> b, std::size_t position,
                   std::size_t offset, std::size_t layers) {
    constexpr std::size_t kRowBytes = ds::kKvDim + ds::kKvDim / 32;
    constexpr std::size_t kSlots    = ninfer::ops::kSwaRingSlots;
    for (std::size_t layer = 0; layer < layers; ++layer) {
        for (auto p = position - ds::kReplayTokens; p < position; ++p) {
            const auto row = offset + (layer * kSlots + p % kSlots) * kRowBytes;
            if (!std::ranges::equal(a.subspan(row, kRowBytes), b.subspan(row, kRowBytes))) {
                return false;
            }
        }
    }
    return true;
}

// Whether two lane images at `position` hold the same continuation: every ring's window and the
// compressors' pending pairs.
bool continuations_equal(const ds::Program& program, std::span<const std::byte> a,
                         std::span<const std::byte> b, std::size_t position) {
    constexpr auto kRingsBytes =
        std::size_t{ds::kLayers} * ninfer::ops::kSwaRingSlots * (ds::kKvDim + ds::kKvDim / 32);
    const auto pending_bytes = ds::State::lane_slot_bytes() - kRingsBytes;
    return windows_equal(a, b, position, 0, ds::kLayers) &&
           std::ranges::equal(a.subspan(kRingsBytes, pending_bytes),
                              b.subspan(kRingsBytes, pending_bytes)) &&
           (!program.dspark() ||
            windows_equal(a, b, position, ds::State::lane_slot_bytes(), ds::kDsparkStages));
}

Logits decode_logits(ds::Program& program, ds::Lane lane, std::int32_t token,
                     ds::SampledToken& next) {
    const ds::Lane rows[]       = {lane};
    const std::int32_t inputs[] = {token};
    program.decode(rows, inputs, std::span(&next, 1));
    Logits logits(static_cast<std::size_t>(ds::kVocab));
    program.copy_logits(1, logits);
    return logits;
}

bool bit_equal(const Logits& a, const Logits& b) {
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// KL(P || Q) in nats of two logits rows.
double kl(const Logits& p, const Logits& q) {
    const auto log_softmax = [](const Logits& z) {
        const double peak = *std::max_element(z.begin(), z.end());
        double sum        = 0.0;
        for (const float v : z) { sum += std::exp(static_cast<double>(v) - peak); }
        std::vector<double> out(z.size());
        for (std::size_t i = 0; i < z.size(); ++i) {
            out[i] = static_cast<double>(z[i]) - peak - std::log(sum);
        }
        return out;
    };
    const std::vector<double> lp = log_softmax(p);
    const std::vector<double> lq = log_softmax(q);
    double out                   = 0.0;
    for (std::size_t i = 0; i < lp.size(); ++i) { out += std::exp(lp[i]) * (lp[i] - lq[i]); }
    return out;
}

std::int64_t argmax(const Logits& z) { return std::max_element(z.begin(), z.end()) - z.begin(); }

// The call must throw std::logic_error whose message contains `reason` (std::invalid_argument, also
// a logic_error, would hide a refusal for an unrelated precondition).
void require_refusal(const std::function<void()>& call, const std::string& reason,
                     const std::string& what) {
    bool refused = false;
    try {
        call();
    } catch (const std::logic_error& error) {
        refused = std::string(error.what()).find(reason) != std::string::npos;
    }
    require(refused, what + " was not refused for: " + reason);
}

constexpr const char* kMidReplay = "mid bounded-replay append";
constexpr const char* kTail      = "128-token decoder tail";

// Results of the full-forward Program that the replay Program is compared against.
struct FullResults {
    Logits window_prompt;
    Logits long_prompt;
};

constexpr std::int32_t kSplitTailPrompt = 4096 + 50;

FullResults full_program(const ds::LoadedModel& model, const char* engram,
                         ninfer::DeviceContext& device) {
    ds::Program program(model, program_options(engram, model, ninfer::PrefillMode::Full), device);
    FullResults out;
    for (const auto& [count, logits] :
         {std::pair{128, &out.window_prompt}, std::pair{600, &out.long_prompt}}) {
        const ds::Lane lane = open(program);
        *logits             = prefill(program, lane, prompt_tokens(count, 10U + count)).second;
        program.close_lane(lane);
    }
    return out;
}

// A replay Program of 2,000-column sub-chunks: the split-tail prompt's tail lies inside its last
// sub-chunk (2,000 + 2,000 + 146 columns).
Logits whole_tail_program(const ds::LoadedModel& model, const char* engram,
                          ninfer::DeviceContext& device) {
    ds::Program program(
        model, program_options(engram, model, ninfer::PrefillMode::DecoderReplay, 2000), device);
    const ds::Lane lane = open(program);
    Logits logits       = prefill(program, lane, prompt_tokens(kSplitTailPrompt, 4146U)).second;
    program.close_lane(lane);
    return logits;
}

// Read back the same opaque bytes and logical pages used by EngineProgram's tier adapters. The
// one-row final page is live at the frontier but must not be restored at the checkpoint.
void replay_tier_bytes(ds::Program& program, ninfer::DeviceContext& device) {
    struct Directory {
        Directory() {
            std::string pattern =
                (std::filesystem::temp_directory_path() / "ninfer-ds-replay.XXXXXX").string();
            if (::mkdtemp(pattern.data()) == nullptr) {
                throw std::runtime_error("cannot create replay tier scratch directory");
            }
            path = std::move(pattern);
        }

        ~Directory() {
            std::error_code error;
            std::filesystem::remove_all(path, error);
        }

        std::filesystem::path path;
    } directory;

    constexpr std::uint32_t kFrontier   = 641;
    constexpr std::uint32_t kCheckpoint = kFrontier - 1;
    constexpr auto kPages               = static_cast<std::uint32_t>(ds::pages_for(kFrontier));
    constexpr auto kCheckpointPages     = static_cast<std::uint32_t>(ds::pages_for(kCheckpoint));
    static_assert(kPages == kCheckpointPages + 1);
    const auto source_lane = open(program);
    auto& pool             = program.kv_pool();
    auto& source_pages     = program.kv_pages(source_lane);
    const auto page_bytes  = ninfer::paged_kv_host_image_bytes(pool, kPages);
    const auto image_bytes = ds::continuation_image_bytes(program);
    static constexpr std::byte kPoison{0x5a};
    require(pool.plane_order() == ninfer::PagedKVPlaneOrder::PageMajor,
            "replay KV comparison requires contiguous pages within each plane");
    const auto bytes = [](ninfer::PinnedHostBuffer& buffer) {
        return std::span(static_cast<std::byte*>(buffer.data()), buffer.size());
    };
    ninfer::PinnedHostBuffer original_pages(page_bytes), frontier(image_bytes),
        checkpoint(image_bytes), restored_pages(page_bytes), restored_image(image_bytes),
        readback_image(image_bytes);
    // Give the unused rows of the partially filled page a defined value as well.
    std::ranges::fill(bytes(original_pages), std::byte{0xa5});
    ninfer::unpack_paged_kv_allocation_from_host(source_pages, pool, original_pages.data(), kPages,
                                                 kPages, device.stream);
    auto ledger = prompt_tokens(kFrontier, 1150U);
    ledger.push_back(
        prefill(program, source_lane, ledger, ds::TurnCheckpoint::Capture).first.token);
    require(program.checkpoint(source_lane) == kCheckpoint, "expected a replay turn checkpoint");
    const ninfer::runtime::AdaptiveDraftState draft{
        .law             = ninfer::runtime::AdaptiveDraftLaw::PLess,
        .hazard_failures = {3.0F, 1.0F},
        .hazard_exposure = {5.0F, 2.0F},
    };
    ds::save_continuation_image(program, source_lane, ds::SlotImage::Live, draft, bytes(frontier),
                                device.stream);
    ds::save_continuation_image(program, source_lane, ds::SlotImage::Checkpoint, {},
                                bytes(checkpoint), device.stream);
    ninfer::pack_paged_kv_allocation_to_host(source_pages, pool, original_pages.data(), kPages,
                                             device.stream);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));

    tier::DiskOpenConfig config;
    config.location           = directory.path;
    config.capacity_bytes     = std::size_t{256} << 20;
    config.max_context        = kContext;
    config.text_pool          = &pool;
    config.logical_page_bytes = ninfer::paged_kv_logical_page_bytes(pool);
    config.fingerprint        = tier::make_disk_fingerprint(
        "deepseek-v4.1-flash", "replay-test", "replay-test", ninfer::KvCacheStorage::Nvfp4,
        ninfer::SpeculativeBackend::None, pool, nullptr, nullptr, nullptr);
    config.fingerprint.continuation_bytes = image_bytes;
    config.fingerprint.target_state       = ds::continuation_state_descriptor(program);
    auto check_restores                   = [&](tier::HostTiers& tiers, bool disk) {
        for (const auto& [path, reuse_base, pages, expected_image] :
             {std::tuple{ninfer::PrefixReusePath::AppendAtFrontier, kFrontier, kPages,
                         bytes(frontier)},
              std::tuple{ninfer::PrefixReusePath::RestoreTurnCheckpoint, kCheckpoint,
                         kCheckpointPages, bytes(checkpoint)}}) {
            auto tokens = ledger;
            if (reuse_base == kCheckpoint) { tokens[kCheckpoint] ^= 1; }
            const auto hashes = tier::token_prefix_hash_chain(tokens);
            const tier::PrefixQuery query{.tokens = tokens, .hash_chain = hashes};
            const auto lane  = open(program);
            auto& allocation = program.kv_pages(lane);
            std::ranges::fill(bytes(restored_image), kPoison);
            std::ranges::fill(bytes(restored_pages), kPoison);
            ninfer::unpack_paged_kv_allocation_from_host(allocation, pool, restored_pages.data(),
                                                         kPages, kPages, device.stream);
            device.order_copy_after_compute();
            const auto target = [&]<typename Target>(Target& out) {
                out.text_dst_pages          = pages;
                out.text                    = &allocation;
                out.text_pool               = &pool;
                out.continuation            = bytes(restored_image);
                out.keep_rewrite_checkpoint = false;
                out.reuse                   = path;
                out.reuse_base              = reuse_base;
                out.stream                  = device.copy_stream;
            };
            if (disk) {
                const auto match = tiers.disk()->plan_match(query);
                require(match && match->reuse == path && match->reuse_base == reuse_base,
                        "SSD did not match the expected replay image");
                require(tiers.claim_disk(match->entry_id, match->hash_f, match->execution_frontier,
                                         reuse_base, path, match->committed_generation),
                        "could not claim replay SSD entry");
                tier::DiskRestoreTarget restore;
                target(restore);
                restore.committed_generation = match->committed_generation;
                tiers.restore_disk(match->entry_id, restore);
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
                while (!tiers.disk_copies_ready() && !tiers.disk_restore_failed()) {
                    require(std::chrono::steady_clock::now() < deadline, "SSD restore timed out");
                    tiers.pump_disk_restore(device.copy_stream);
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                require(!tiers.disk_restore_failed(), "SSD failed to restore the replay image");
                tiers.wait_copies_on_compute(device.stream);
                tiers.release_disk(match->entry_id);
            } else {
                const auto match = tiers.ram().plan_match(query);
                require(match && match->reuse == path && match->reuse_base == reuse_base,
                        "RAM did not match the expected replay image");
                tiers.claim_ram(match->entry_id);
                tier::RamRestoreTarget restore;
                target(restore);
                const auto host = tiers.ram().unpack_device(match->entry_id, restore);
                require(host.ledger == ledger, "RAM changed the replay ledger");
                tiers.ram().wait_entry_copies(match->entry_id);
                tiers.release_ram(match->entry_id);
            }
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            const std::string label =
                std::string(disk ? "SSD" : "RAM") +
                (path == ninfer::PrefixReusePath::AppendAtFrontier ? " frontier" : " checkpoint");
            require(std::ranges::equal(bytes(restored_image), expected_image),
                    label + " changed the opaque continuation image");
            const auto restored_draft =
                ds::load_continuation_image(program, lane, bytes(restored_image), reuse_base);
            const auto expected_draft = path == ninfer::PrefixReusePath::AppendAtFrontier
                                            ? draft
                                            : ninfer::runtime::AdaptiveDraftState{};
            require(restored_draft.law == expected_draft.law &&
                        std::ranges::equal(restored_draft.hazard_failures,
                                           expected_draft.hazard_failures) &&
                        std::ranges::equal(restored_draft.hazard_exposure,
                                           expected_draft.hazard_exposure),
                    label + " restored different draft evidence");
            ds::save_continuation_image(program, lane, ds::SlotImage::Live, restored_draft,
                                        bytes(readback_image), device.stream);
            // Clear the upload poison on the host so the assertion observes the device readback.
            std::ranges::fill(bytes(restored_pages), std::byte{0});
            ninfer::pack_paged_kv_allocation_to_host(allocation, pool, restored_pages.data(),
                                                     kPages, device.stream);
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            require(std::ranges::equal(bytes(readback_image), expected_image),
                    label + " restored different lane state");
            // The packed image stores all pages of one plane before the next plane.
            std::size_t plane_offset_bytes = 0;
            for (std::size_t plane = 0; plane < pool.plane_count(); ++plane) {
                const auto bytes_per_page = static_cast<std::size_t>(pool.plane(plane).nb[3]);
                const auto plane_bytes    = kPages * bytes_per_page;
                const auto live_bytes     = pages * bytes_per_page;
                const auto restored_plane =
                    bytes(restored_pages).subspan(plane_offset_bytes, plane_bytes);
                require(std::ranges::equal(
                            restored_plane.first(live_bytes),
                            bytes(original_pages).subspan(plane_offset_bytes, live_bytes)),
                        label + " restored different KV bytes in plane " + std::to_string(plane));
                if (pages == kCheckpointPages) {
                    require(std::ranges::all_of(restored_plane.subspan(live_bytes),
                                                [](std::byte value) { return value == kPoison; }),
                            label + " overwrote the extra KV page in plane " +
                                std::to_string(plane));
                }
                plane_offset_bytes += plane_bytes;
            }
            program.close_lane(lane);
        }
    };
    constexpr std::size_t kRamBytes = std::size_t{64} << 20;
    {
        tier::HostTiers tiers(kRamBytes, 0, config);
        tier::RamCaptureSource source;
        source.execution_frontier   = kFrontier;
        source.ledger_frontier      = kFrontier + 1;
        source.text_kv_valid        = kFrontier;
        source.ledger               = ledger;
        source.hash_f               = tier::token_prefix_hash_at(ledger, kFrontier);
        source.text                 = &source_pages;
        source.text_pool            = &pool;
        source.text_pages           = kPages;
        source.continuation         = bytes(frontier);
        source.rewrite_valid        = true;
        source.rewrite_frontier     = kCheckpoint;
        source.hash_c_valid         = true;
        source.hash_c               = tier::token_prefix_hash_at(ledger, kCheckpoint);
        source.rewrite_continuation = bytes(checkpoint);
        source.stream               = device.copy_stream;
        device.order_copy_after_compute();
        const auto stored = tiers.store(source, true, {});
        require(stored.outcome == tier::RamStoreOutcome::Captured, "replay RAM capture failed");
        tiers.ram().wait_entry_copies(stored.entry_id);
        check_restores(tiers, false);
        require(tiers.begin_shutdown(), "replay SSD tier was not opened");
        tiers.finish_shutdown();
    }
    // Reopening removes the RAM copy as a possible source of the SSD restore.
    tier::HostTiers reopened(kRamBytes, 0, config);
    check_restores(reopened, true);
    program.close_lane(source_lane);
    std::cout << "RAM and SSD: bitwise replay frontier and checkpoint pages and images\n";
}

void replay_program(const ds::LoadedModel& model, const char* engram, ninfer::DeviceContext& device,
                    const FullResults& full, const Logits& whole_tail) {
    ds::Program program(model, program_options(engram, model, ninfer::PrefillMode::DecoderReplay),
                        device);

    const bool pair = program.options().expert_helper_pcis.size() == 2;
    if (pair) {
        const auto& plan = program.experts().plan();
        require(plan.helper_bytes != 0 && plan.cold_helper_bytes != 0, "not a pair placement");
    }

    replay_tier_bytes(program, device);

    // The tail kept from two sub-chunks (4,096 + 50 columns: 78 + 50 tail rows) equals the tail
    // kept from one, since prefill arithmetic does not depend on where sub-chunks split.
    {
        const ds::Lane lane = open(program);
        const Logits split  = prefill(program, lane, prompt_tokens(kSplitTailPrompt, 4146U)).second;
        program.close_lane(lane);
        require(pair ? kl(whole_tail, split) <= 0.025 : bit_equal(split, whole_tail),
                "a decoder tail kept from two sub-chunks differs from one kept "
                "from one");
    }

    // A prompt of one window runs the full forward.
    {
        const ds::Lane lane = open(program);
        const Logits logits = prefill(program, lane, prompt_tokens(128, 138U)).second;
        program.close_lane(lane);
        require(bit_equal(logits, full.window_prompt),
                "a 128-token prompt differs from the full forward in replay mode");
    }

    // A long replayed prompt: deterministic across lanes, near the full forward.
    {
        const Tokens prompt = prompt_tokens(600, 610U);
        const ds::Lane a    = open(program);
        const ds::Lane b    = open(program);
        const Logits first  = prefill(program, a, prompt).second;
        const Logits second = prefill(program, b, prompt).second;
        program.close_lane(a);
        program.close_lane(b);
        require(bit_equal(first, second), "a replayed prompt differs between lanes");
        std::cout << "600-token prompt: KL(full || replay) " << kl(full.long_prompt, first)
                  << " nats, top-1 "
                  << (argmax(full.long_prompt) == argmax(first) ? "equal" : "differs") << '\n';
    }

    // Refusal of every reader of a lane mid-replay.
    {
        const Tokens prompt         = prompt_tokens(kLongSplit, 700U);
        const ds::Lane lane         = open(program);
        const ds::PrefillStep first = program.prefill_step(lane, prompt, ds::TurnCheckpoint::Skip);
        require(!first.complete && first.consumed == ds::Program::kSuperChunkTokens,
                "the first step of a two-step replay prompt did not stop at the super-chunk");
        const std::int32_t token    = prompt[static_cast<std::size_t>(first.consumed)];
        const ds::Lane rows[]       = {lane};
        const std::int32_t inputs[] = {token};
        ds::SampledToken next;
        require_refusal([&] { program.decode(rows, inputs, std::span(&next, 1)); }, kMidReplay,
                        "decode");
        require_refusal([&] { program.verify(rows, inputs, 1); }, kMidReplay, "verify");
        require_refusal(
            [&] { program.append(lane, inputs, {.route = ds::Program::AppendRoute::Decode}); },
            kMidReplay, "a decode append");
        require_refusal(
            [&] { program.append(lane, inputs, {.route = ds::Program::AppendRoute::Prefill}); },
            kMidReplay, "a prefill append");
        require_refusal(
            [&] {
                static_cast<void>(program.prefill_step(
                    lane, std::span(prompt).subspan(static_cast<std::size_t>(first.consumed), 100),
                    ds::TurnCheckpoint::Skip));
            },
            kTail, "a step shorter than the tail");
        require_refusal([&] { program.retain_lane(lane); }, kMidReplay, "retain_lane");
        require_refusal([&] { program.checkpoint_position(lane); }, kMidReplay,
                        "checkpoint_position");
        require_refusal(
            [&] {
                static_cast<void>(
                    program.reopen_lane(lane, ds::SlotImage::Live, kContext, ds::LaneSampling{}));
            },
            kMidReplay, "a Live reopen");
        require_refusal(
            [&] {
                static_cast<void>(
                    program.fork_lane(lane, ds::SlotImage::Live, kContext, ds::LaneSampling{}));
            },
            kMidReplay, "a Live fork");
        std::vector<std::byte> image(program.lane_image_bytes());
        require_refusal(
            [&] {
                static_cast<void>(program.save_lane_image(lane, ds::SlotImage::Live, image.data(),
                                                          device.stream));
            },
            kMidReplay, "a Live lane image");
        const ds::PrefillStep last = program.prefill_step(
            lane, std::span(prompt).subspan(static_cast<std::size_t>(first.consumed)),
            ds::TurnCheckpoint::Skip);
        require(last.complete && last.consumed == kLongSplit - first.consumed,
                "the completing step did not finish the prompt");
        program.decode(rows, std::span(&last.next.token, 1), std::span(&next, 1));
        program.close_lane(lane);
    }

    // The completing step holds the whole tail.
    {
        const Tokens prompt         = prompt_tokens(kShifted, 800U);
        const ds::Lane lane         = open(program);
        const ds::PrefillStep first = program.prefill_step(lane, prompt, ds::TurnCheckpoint::Skip);
        require(!first.complete && first.consumed == kShifted - ds::kReplayTokens,
                "a step left fewer than 128 tokens to the completing step");
        const ds::PrefillStep last = program.prefill_step(
            lane, std::span(prompt).subspan(static_cast<std::size_t>(first.consumed)),
            ds::TurnCheckpoint::Skip);
        require(last.complete && last.consumed == ds::kReplayTokens,
                "the completing step did not hold exactly the tail");
        program.close_lane(lane);
    }

    // A prefill boundary: the first step ends at it and completes the prefix's replay there (the
    // lane is not left mid-replay), so the rest equals the same tokens appended to a lane whose
    // prompt was the prefix, and to a lane restored at the boundary as for a system-prompt entry.
    {
        constexpr std::int32_t kPrefix = 600;
        const Tokens prompt            = prompt_tokens(kPrefix + 31, 850U);
        const std::array<ds::Lane, 3> lanes{open(program), open(program), open(program)};
        const ds::PrefillStep at =
            program.prefill_step(lanes[0], prompt, ds::TurnCheckpoint::Skip, nullptr, kPrefix);
        require(!at.complete && at.consumed == kPrefix,
                "a prefill step did not end at its boundary");
        std::vector<std::byte> image(program.lane_image_bytes());
        const ds::Program::ImageControl control =
            program.save_lane_image(lanes[0], ds::SlotImage::Live, image.data(), device.stream);
        // The live image excludes the compressed-KV pages. Copy the prefix pages separately,
        // before lane 0 appends into the page that straddles the boundary.
        ninfer::copy_paged_kv_allocation(
            program.kv_pages(lanes[0]), program.kv_pages(lanes[2]), program.kv_pool(),
            static_cast<std::uint32_t>(ds::pages_for(kPrefix)), device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        const std::span rest = std::span(prompt).subspan(kPrefix);
        static_cast<void>(prefill(program, lanes[1], std::span(prompt).first(kPrefix)));
        if (program.dspark()) {
            std::vector<std::byte> held_image(image.size());
            static_cast<void>(program.save_lane_image(lanes[1], ds::SlotImage::Live,
                                                      held_image.data(), device.stream));
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            constexpr std::size_t row_bytes = ds::kKvDim + ds::kKvDim / 32;
            constexpr std::size_t slots     = ninfer::ops::kSwaRingSlots;
            for (std::size_t stage = 0; stage < ds::kDsparkStages; ++stage) {
                for (std::size_t pos = kPrefix - ds::kReplayTokens; pos < kPrefix; ++pos) {
                    const auto offset =
                        ds::State::lane_slot_bytes() + (stage * slots + pos % slots) * row_bytes;
                    require(std::ranges::equal(std::span(image).subspan(offset, row_bytes),
                                               std::span(held_image).subspan(offset, row_bytes)),
                            "system-frontier DSpark ring differs from the sampled prefix");
                }
            }
        }
        const auto [split_next, split] = prefill(program, lanes[0], rest);
        const auto [held_next, held]   = prefill(program, lanes[1], rest);
        program.load_lane_image(lanes[2], image.data(), control);
        const auto [restored_next, restored] = prefill(program, lanes[2], rest);
        if (program.dspark()) {
            const std::int32_t inputs[]  = {split_next.token, held_next.token, restored_next.token};
            const std::int32_t extents[] = {3, 3, 3};
            const float temperatures[]   = {0, 0, 0};
            const auto out               = program.speculate(lanes, inputs, extents, temperatures);
            const auto width             = static_cast<std::size_t>(out.width);
            require(width > 1, "system-prefix continuation did not draft");
            const auto count = static_cast<std::size_t>(out.counts[0]);
            for (std::size_t i = 1; i < lanes.size(); ++i) {
                require(out.counts[i] == out.counts[0] &&
                            std::ranges::equal(out.tokens.first(count),
                                               out.tokens.subspan(i * width, count)),
                        "system-prefix DSpark differs from the matched live continuation");
            }
            program.resolve_speculation(out.counts);
        }
        for (const ds::Lane lane : lanes) { program.close_lane(lane); }
        require(bit_equal(split, held),
                "the rest after a prefill boundary differs from an append to the completed prefix");
        require(bit_equal(split, restored),
                "the rest after a prefill boundary differs after restoring the boundary state");
    }

    // Turn checkpoint under replay, and rewinds of a lane mid-replay.
    {
        constexpr std::int64_t kPrompt     = 600;
        constexpr std::int32_t kTurn       = 597;
        constexpr std::ptrdiff_t kTurnTail = kPrompt - kTurn;
        const Tokens prompt                = prompt_tokens(kPrompt, 1000U);
        const Tokens long_append           = prompt_tokens(kLongSplit, 1001U);
        const Tokens suffix                = prompt_tokens(200, 1002U);
        Tokens continuation(prompt.end() - kTurnTail, prompt.end());
        continuation.insert(continuation.end(), suffix.begin(), suffix.end());
        Tokens whole = prompt;
        whole.insert(whole.end(), suffix.begin(), suffix.end());

        const ds::Lane lane = open(program);
        const auto completed =
            program.prefill_step(lane, prompt, ds::TurnCheckpoint::Capture, nullptr, std::nullopt,
                                 ds::Program::PrefillCompletion::Revocable, kTurn);
        require(completed.complete && completed.consumed == kPrompt && !program.checkpoint(lane),
                "a cold prefill published its checkpoint before acceptance");
        program.accept_prefill(lane);
        require(program.checkpoint(lane) == std::optional<std::int64_t>(kTurn),
                "a replayed prompt did not take its turn checkpoint at its turn frontier");
        Logits prompt_logits(static_cast<std::size_t>(ds::kVocab));
        program.copy_logits(1, prompt_logits);
        ds::SampledToken next;
        static_cast<void>(decode_logits(program, lane, completed.next.token, next));
        const auto leave_mid_replay = [&] {
            const ds::PrefillStep step =
                program.prefill_step(lane, long_append, ds::TurnCheckpoint::Skip);
            require(!step.complete, "a two-step append completed in one step");
        };

        leave_mid_replay();
        program.retain_at_checkpoint(lane);
        require(program.position(lane) == kTurn &&
                    program.reopen_lane(lane, ds::SlotImage::Live, kContext, ds::LaneSampling{}),
                "a lane rewound from mid-replay did not resume at its checkpoint");
        const Logits resumed = prefill(program, lane, continuation).second;
        {
            const ds::Lane cold      = open(program);
            const Logits cold_logits = prefill(program, cold, whole).second;
            program.close_lane(cold);
            require(pair ? kl(cold_logits, resumed) <= 0.025 : bit_equal(resumed, cold_logits),
                    "a replayed continuation at the turn checkpoint differs from the cold replay "
                    "of the whole sequence");
        }

        leave_mid_replay();
        require(program.reopen_lane(lane, ds::SlotImage::Checkpoint, kContext, ds::LaneSampling{}),
                "a lane mid-replay did not reopen at its checkpoint");
        const Logits regenerated = prefill(program, lane, std::span(prompt).last(kTurnTail)).second;
        program.close_lane(lane);
        require(bit_equal(regenerated, prompt_logits),
                "a regeneration at the turn checkpoint differs from the prompt it repeats");
    }

    // Align the pair's encoder geometry at 4096 | 4096 + 50 in all three arms. The old full
    // and replay histories have different decoder state, but both suffix appends and the cold
    // prompt must use the same 128-position truncation (78 + 50 rows).
    {
        const Tokens history = prompt_tokens(pair ? program.options().prefill_chunk : 600, 900U);
        const Tokens suffix  = prompt_tokens(pair ? kSplitTailPrompt : ds::kReplayTokens, 901U);
        Tokens whole         = history;
        whole.insert(whole.end(), suffix.begin(), suffix.end());
        const std::array<ds::Lane, 3> lanes{open(program), open(program), open(program)};
        static_cast<void>(prefill(program, lanes[0], history));
        program.append(lanes[1], history, {.route = ds::Program::AppendRoute::Prefill});
        const auto image = [&](ds::Lane lane) {
            return lane_image(program, lane, ds::SlotImage::Live, device);
        };
        constexpr std::size_t kDecoderOffset =
            ds::kDecoderFirstLayer * ninfer::ops::kSwaRingSlots * (ds::kKvDim + ds::kKvDim / 32);
        constexpr std::size_t kDecoderLayers = ds::kLayers - ds::kDecoderFirstLayer;
        {
            const auto replay_history = image(lanes[0]);
            const auto full_history   = image(lanes[1]);
            require(!windows_equal(replay_history, full_history, history.size(), kDecoderOffset,
                                   kDecoderLayers),
                    "same-truncation control did not start with different decoder histories");
            if (program.dspark()) {
                require(!windows_equal(replay_history, full_history, history.size(),
                                       ds::State::lane_slot_bytes(), ds::kDsparkStages),
                        "same-truncation control did not start with different DSpark histories");
            }
        }
        std::array<std::int32_t, 3> tokens{};
        std::array<Logits, 3> logits;
        for (std::size_t i = 0; i < 2; ++i) {
            auto [next, values] = prefill(program, lanes[i], suffix);
            tokens.at(i)        = next.token;
            logits.at(i)        = std::move(values);
        }
        {
            auto [next, values] = prefill(program, lanes[2], whole);
            tokens[2]           = next.token;
            logits[2]           = std::move(values);
        }
        const auto cold = image(lanes[2]);
        for (std::size_t i = 0; i < 2; ++i) {
            const auto held = image(lanes[i]);
            require(windows_equal(held, cold, whole.size(), kDecoderOffset, kDecoderLayers),
                    "live decoder rows differ at the same replay truncation");
            if (program.dspark()) {
                require(windows_equal(held, cold, whole.size(), ds::State::lane_slot_bytes(),
                                      ds::kDsparkStages),
                        "live DSpark rows differ at the same replay truncation");
            }
        }
        const auto all_equal = [&](const std::string& what) {
            require(tokens[0] == tokens[1] && tokens[0] == tokens[2] &&
                        bit_equal(logits[0], logits[1]) && bit_equal(logits[0], logits[2]),
                    what);
        };
        all_equal("a replayed suffix differs between replayed, full and cold histories");
        for (std::int32_t step = 0; step < 4; ++step) {
            for (std::size_t i = 0; i < 3; ++i) {
                ds::SampledToken next;
                logits.at(i) = decode_logits(program, lanes.at(i), tokens.at(i), next);
                tokens.at(i) = next.token;
            }
            all_equal(
                "decode after a replayed suffix depends on decoder state older than its tail");
        }
        if (program.dspark()) {
            const std::int32_t extents[] = {3, 3, 3};
            const float temperatures[]   = {0.0F, 0.0F, 0.0F};
            const ds::SpeculativeRound out =
                program.speculate(lanes, tokens, extents, temperatures);
            const auto width = static_cast<std::size_t>(out.width);
            for (std::size_t i = 1; i < 3; ++i) {
                require(out.counts[i] == out.counts[0] &&
                            std::equal(out.tokens.begin(),
                                       out.tokens.begin() + static_cast<std::ptrdiff_t>(width),
                                       out.tokens.begin() + static_cast<std::ptrdiff_t>(i * width)),
                        "DSpark rounds after a replayed suffix differ between the histories");
            }
            const std::int32_t published[] = {out.counts[0], out.counts[1], out.counts[2]};
            program.resolve_speculation(published);
        }
        for (const ds::Lane lane : lanes) { program.close_lane(lane); }
    }

    // A revocable completion on a lane that holds a checkpoint: cancellation restores the complete
    // resume image, and acceptance replaces it with the state a prefill that ends at the turn
    // frontier leaves, for every distance of the frontier from the prompt's end and on both sides
    // of a sub-chunk boundary.
    for (const std::int32_t turn_tail : {1, 3, 127}) {
        for (const std::int32_t turn : {100, 600, 4096, 4097}) {
            const std::string label = "turn frontier at " + std::to_string(turn) + ", " +
                                      std::to_string(turn_tail) + " before the end: ";
            const auto lane         = open(program);
            static_cast<void>(prefill(program, lane, prompt_tokens(601, 1003U)));
            program.checkpoint_position(lane);
            const auto resumed = program.position(lane);
            const auto before  = lane_image(program, lane, ds::SlotImage::Checkpoint, device);
            const auto append  = prompt_tokens(turn + turn_tail, 1004U);
            const auto done =
                program.prefill_step(lane, append, ds::TurnCheckpoint::Capture, nullptr,
                                     std::nullopt, ds::Program::PrefillCompletion::Revocable, turn);
            require(done.complete && program.checkpoint(lane) == resumed,
                    label + "a revocable completion overwrote the resume checkpoint");
            program.retain_at_checkpoint(lane);
            require(program.position(lane) == resumed &&
                        before == lane_image(program, lane, ds::SlotImage::Live, device),
                    label + "cancellation failed to restore the complete resume image");
            const auto reopen = [&] {
                require(program.reopen_lane(lane, ds::SlotImage::Checkpoint, kContext, {}),
                        label + "could not reuse the resume checkpoint");
            };
            reopen();
            static_cast<void>(prefill(program, lane, std::span(append).first(turn)));
            const auto expected = lane_image(program, lane, ds::SlotImage::Live, device);
            reopen();
            static_cast<void>(prefill(program, lane, append, ds::TurnCheckpoint::Capture,
                                      static_cast<std::size_t>(turn_tail)));
            require(program.checkpoint(lane) == resumed + turn &&
                        continuations_equal(
                            program, expected,
                            lane_image(program, lane, ds::SlotImage::Checkpoint, device),
                            static_cast<std::size_t>(resumed + turn)),
                    label + "the checkpoint differs from a prefill that ends there");
            program.close_lane(lane);
        }
    }

    // A turn frontier must leave 1 .. kMaxTurnTail tokens behind it.
    {
        const auto lane   = open(program);
        const auto prompt = prompt_tokens(400, 1005U);
        for (const std::int32_t turn : {0, 272, 400}) {
            bool refused = false;
            try {
                static_cast<void>(program.prefill_step(
                    lane, prompt, ds::TurnCheckpoint::Capture, nullptr, std::nullopt,
                    ds::Program::PrefillCompletion::Accept, turn));
            } catch (const std::invalid_argument&) { refused = true; }
            require(refused && program.position(lane) == 0,
                    "a turn frontier outside its range was not refused before any append");
        }
        program.close_lane(lane);
    }

    // Short continuation: a suffix shorter than the tail, appended to a replayed history after a
    // decode round, is a full-forward continuation. Lane 0 takes it through prefill_step, lane 1
    // through a full-forward (prefill-route) append; both must agree bit for bit from the suffix
    // on, which also shows that the step did not take the replay path (whose 50-row decoder tail
    // would truncate every decoder window at the suffix).
    {
        const Tokens history = prompt_tokens(600, 950U);
        const Tokens suffix  = prompt_tokens(50, 951U);
        const std::array<ds::Lane, 2> lanes{open(program), open(program)};
        for (const ds::Lane lane : lanes) {
            const ds::SampledToken at = prefill(program, lane, history).first;
            ds::SampledToken next;
            static_cast<void>(decode_logits(program, lane, at.token, next));
        }
        const auto [stepped, stepped_logits] = prefill(program, lanes[0], suffix);
        // The append runs its head only for a logits sink, which receives its last position.
        Logits appended_logits;
        const ds::Program::LogitsSink sink = [&](std::int64_t, std::span<const float> row) {
            appended_logits.assign(row.begin(), row.end());
        };
        program.append(lanes[1], suffix,
                       {.route = ds::Program::AppendRoute::Prefill, .logits = &sink});
        require(program.position(lanes[0]) == program.position(lanes[1]),
                "a short continuation and its append hold different positions");
        require(bit_equal(stepped_logits, appended_logits),
                "a short continuation differs from the full-forward append of its suffix");
        // Greedy lanes (LaneSampling{}): the step samples the argmax of the shared logits.
        require(argmax(appended_logits) == stepped.token,
                "a short continuation sampled a token other than its logits' argmax");
        std::int32_t token = stepped.token;
        for (std::int32_t step = 0; step < 4; ++step) {
            std::array<ds::SampledToken, 2> next;
            const Logits a = decode_logits(program, lanes[0], token, next[0]);
            const Logits b = decode_logits(program, lanes[1], token, next[1]);
            require(bit_equal(a, b) && next[0].token == next[1].token,
                    "decode after a short continuation differs from decode after its append");
            token = next[0].token;
        }
        for (const ds::Lane lane : lanes) { program.close_lane(lane); }
    }
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS");
    const char* engram   = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM");
    if (artifact == nullptr || engram == nullptr) {
        std::cout << "skip: NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS and "
                     "NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM are required\n";
        return 77;
    }
    try {
        ninfer::DeviceContext device(0);
        const ninfer::artifact::Reader reader(artifact);
        const ds::LoadedModel model(reader, device);
        const FullResults full  = full_program(model, engram, device);
        const Logits whole_tail = whole_tail_program(model, engram, device);
        replay_program(model, engram, device, full, whole_tail);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
