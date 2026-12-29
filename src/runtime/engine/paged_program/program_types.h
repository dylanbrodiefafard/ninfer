#pragma once

// The vocabulary of the paged-Program contract (engine_program_impl.h documents the contract): the
// lane sampling, prefill result, phase and image-evidence types every family Program behind the
// shared EngineProgram takes and returns. A family's program adapter header brings them into its
// leaf namespace, where the shared definitions name them unqualified.

#include "ninfer/ops/sampling.h"
#include "ninfer/ops/token_logprobs.h"

#include <array>
#include <cstdint>
#include <vector>

namespace ninfer::runtime::paged_program {

// How a lane resumes: prefix reuse resumes prompt execution (Prompt, or AppendTurn when the prefix
// is the previous turn's exact committed frontier); a live continuation resumes decode without
// sampling (Decoding).
enum class RestorePhase : std::uint8_t { Prompt, AppendTurn, Decoding };

// Whether an internal prefill boundary needs a tail distribution for exact continuation.
enum class PrefillTail : std::uint8_t { Skip, Capture };

// Whether a decode round evaluates its rows' log probabilities and ranked alternatives.
enum class RoundLogprobs : std::uint8_t { Report, Skip };

// Whether a continuation image keeps the request's adaptive drafting evidence (Preserve) or is a
// checkpoint that must not carry it into a later turn (Checkpoint). A family without adaptive
// drafting writes the same image for both.
enum class HazardEvidence : std::uint8_t { Preserve, Checkpoint };

// Ranked alternatives a sampled token reports when LaneSampling::top_logprobs is set.
inline constexpr std::int32_t kTopLogprobs = ops::kMaximumTopLogprobs;

/**
 * A lane's sampling of the tokens prefill_step and decode produce, applied by ops::sample over the
 * token domain with the Program's per-lane token counts (penalties, counting the tokens the lane
 * sampled at positive temperature since it opened). temperature <= 0 is greedy (lowest id on
 * ties).
 */
struct LaneSampling {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
    bool p_less             = false;
    std::uint64_t seed      = 0;
    // Tokens never sampled (at most ops::SamplingConfig::kMaximumSuppressedTokens).
    std::vector<std::int32_t> suppressed_tokens;
    // Cycle-exit continuation excluded from the typical set, or -1.
    std::int32_t typical_exclude = -1;
    // Whether prefill_step and decode report the kTopLogprobs ranked alternatives.
    bool top_logprobs = false;
};

/** Result of one prefill_step: the prompt tokens it appended, and the first sampled token once
 *  the whole prompt is in. */
struct PrefillStep {
    double route_id_wait_seconds     = 0.0;
    double helper_join_seconds       = 0.0;
    double first_token_setup_seconds = 0.0;
    std::int32_t consumed            = 0;
    bool complete                    = false;
    std::int32_t next_token          = -1;   // valid when complete
    float next_logprob               = 0.0F; // log p(next_token) under the unmodified distribution
    // When complete and the lane's sampling sets top_logprobs: the kTopLogprobs most probable ids
    // of the unmodified distribution, descending (lower id on ties), and their log probabilities.
    std::array<std::int32_t, kTopLogprobs> top_ids{};
    std::array<float, kTopLogprobs> top_logprobs{};
};

} // namespace ninfer::runtime::paged_program
