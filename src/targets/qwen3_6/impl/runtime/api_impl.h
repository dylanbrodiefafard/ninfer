#include "targets/qwen3_6/impl/runtime/instance.h"

#include <ninfer/targets/qwen3_6/prepared_prompt.h>

#include "targets/qwen3_6/impl/runtime/layouts.h"
#include "targets/qwen3_6/impl/runtime/program.h"

#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen3_6 {

using detail::NINFER_QWEN36_RUNTIME_NS::Variant;

template <>
SequencePlan<Variant>::SequencePlan(
    std::unique_ptr<detail::SequencePlanImpl<Variant>> impl) noexcept
    : impl_(std::move(impl)) {}

template <>
SequencePlan<Variant>::SequencePlan(SequencePlan&&) noexcept = default;
template <>
SequencePlan<Variant>& SequencePlan<Variant>::operator=(SequencePlan&&) noexcept = default;
template <>
SequencePlan<Variant>::~SequencePlan() = default;

template <>
std::uint32_t SequencePlan<Variant>::capacity() const noexcept {
    return impl_ != nullptr ? impl_->capacity : 0;
}

template <>
std::uint32_t SequencePlan<Variant>::kv_capacity() const noexcept {
    return impl_ != nullptr ? impl_->kv_capacity : 0;
}

template <>
std::uint32_t SequencePlan<Variant>::max_concurrency() const noexcept {
    return impl_ != nullptr ? impl_->max_concurrency : 0;
}

template <>
std::size_t SequencePlan<Variant>::device_reservation_bytes() const noexcept {
    return impl_ != nullptr ? impl_->device_reservation_bytes : 0;
}

template <>
std::size_t SequencePlan<Variant>::workspace_capacity_bytes() const noexcept {
    return impl_ != nullptr ? impl_->workspace.capacity : 0;
}

template <>
std::size_t SequencePlan<Variant>::request_transient_capacity_bytes() const noexcept {
    return impl_ != nullptr ? impl_->request_transient_capacity_bytes : 0;
}

template <>
SequencePlanner<Variant>::SequencePlanner(
    std::unique_ptr<detail::SequencePlannerImpl<Variant>> impl) noexcept
    : impl_(std::move(impl)) {}

template <>
SequencePlanner<Variant>::SequencePlanner(SequencePlanner&&) noexcept = default;
template <>
SequencePlanner<Variant>& SequencePlanner<Variant>::operator=(SequencePlanner&&) noexcept = default;
template <>
SequencePlanner<Variant>::~SequencePlanner() = default;

template <>
const runtime::SequenceCapacityCurve& SequencePlanner<Variant>::capacity_curve() const noexcept {
    static const runtime::SequenceCapacityCurve empty;
    return impl_ != nullptr ? impl_->curve : empty;
}

template <>
SequencePlan<Variant> SequencePlanner<Variant>::finalize(std::uint32_t main_page_groups) && {
    if (impl_ == nullptr) { throw std::logic_error("sequence planner is empty"); }
    return SequencePlan<Variant>(detail::NINFER_QWEN36_RUNTIME_NS::finalize_sequence_plan_impl(
        std::move(impl_), main_page_groups));
}

template <>
RequestBasePlan<Variant>::RequestBasePlan(
    std::unique_ptr<detail::RequestBasePlanImpl<Variant>> impl) noexcept
    : impl_(std::move(impl)) {}

template <>
RequestBasePlan<Variant>::RequestBasePlan(RequestBasePlan&&) noexcept = default;
template <>
RequestBasePlan<Variant>& RequestBasePlan<Variant>::operator=(RequestBasePlan&&) noexcept = default;
template <>
RequestBasePlan<Variant>::~RequestBasePlan() = default;

template <>
const runtime::RequestPlanSummary& RequestBasePlan<Variant>::summary() const noexcept {
    static const runtime::RequestPlanSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

template <>
RequestPlan<Variant>::RequestPlan(std::unique_ptr<detail::RequestPlanImpl<Variant>> impl) noexcept
    : impl_(std::move(impl)) {}

template <>
RequestPlan<Variant>::RequestPlan(RequestPlan&&) noexcept = default;
template <>
RequestPlan<Variant>& RequestPlan<Variant>::operator=(RequestPlan&&) noexcept = default;
template <>
RequestPlan<Variant>::~RequestPlan() = default;

template <>
const runtime::RequestPlanSummary& RequestPlan<Variant>::summary() const noexcept {
    static const runtime::RequestPlanSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

template <>
Program<Variant>::Program(std::unique_ptr<detail::ProgramImpl<Variant>> impl) noexcept
    : impl_(std::move(impl)) {}

template <>
Program<Variant>::~Program() noexcept = default;

template <>
RequestBasePlan<Variant>
Program<Variant>::plan_request_base(const PreparedPrompt& prompt,
                                    const runtime::ResolvedExecutionOptions& options) {
    return impl_->plan_request_base(PreparedPromptAccess::view(prompt), options);
}

template <>
RequestPlan<Variant> Program<Variant>::plan_request_for_lane(std::uint32_t lane,
                                                             const PreparedPrompt& prompt,
                                                             const RequestBasePlan<Variant>& base) {
    return impl_->plan_request_for_lane(lane, PreparedPromptAccess::view(prompt), base);
}

template <>
RequestPlan<Variant> Program<Variant>::plan_ram_reuse(const PreparedPrompt& prompt,
                                                      const RequestBasePlan<Variant>& base) {
    return impl_->plan_ram_reuse(PreparedPromptAccess::view(prompt), base);
}

template <>
RequestPlan<Variant> Program<Variant>::plan_disk_reuse(const PreparedPrompt& prompt,
                                                       const RequestBasePlan<Variant>& base) {
    return impl_->plan_disk_reuse(PreparedPromptAccess::view(prompt), base);
}

template <>
bool Program<Variant>::can_admit_lane(std::uint32_t lane,
                                      const RequestPlan<Variant>& plan) const noexcept {
    return impl_->can_admit_lane(lane, plan);
}

template <>
bool Program<Variant>::can_admit_lane_after_retained_eviction(
    std::uint32_t lane, const RequestPlan<Variant>& plan) const noexcept {
    return impl_->can_admit_lane_after_retained_eviction(lane, plan);
}

template <>
bool Program<Variant>::can_admit_lane_after_releasing(
    std::uint32_t lane, const RequestPlan<Variant>& plan,
    std::span<const std::uint32_t> release_lanes) const noexcept {
    return impl_->can_admit_lane_after_releasing(lane, plan, release_lanes);
}

template <>
bool Program<Variant>::kv_fits_after_releasing(
    std::uint32_t lane, const runtime::AdmissionResources& resources,
    std::span<const std::uint32_t> release_lanes) const noexcept {
    return impl_->kv_fits_after_releasing(lane, resources, release_lanes);
}

template <>
bool Program<Variant>::retained_lane_extended_by(std::uint32_t lane,
                                                 const RequestPlan<Variant>& plan) const noexcept {
    return impl_->retained_lane_extended_by(lane, plan);
}

template <>
bool Program<Variant>::chunked_execution_enabled() const noexcept {
    return impl_->chunked_execution_enabled();
}

template <>
runtime::AdmissionResources
Program<Variant>::completion_resources(const RequestBasePlan<Variant>& base,
                                       std::uint32_t prompt_token_bound) const {
    return impl_->completion_resources(base, prompt_token_bound);
}

template <>
bool Program<Variant>::shrink_window(std::uint32_t lane, const runtime::ExecutionWindow& window) {
    return impl_->shrink_window(lane, window);
}

template <>
runtime::ExecutionWindow Program<Variant>::plan_window(std::uint32_t lane,
                                                       std::uint32_t output_tokens) const {
    return impl_->plan_window(lane, output_tokens);
}

template <>
runtime::ExecutionWindow
Program<Variant>::plan_suspended_window(std::uint64_t owner, std::uint32_t output_tokens) const {
    return impl_->plan_suspended_window(owner, output_tokens);
}

template <>
bool Program<Variant>::grant_window(std::uint32_t lane, const runtime::ExecutionWindow& window) {
    return impl_->grant_window(lane, window);
}

template <>
bool Program<Variant>::reserve_suspension_credit(std::uint64_t owner, std::size_t bytes) {
    return impl_->reserve_suspension_credit(owner, bytes);
}

template <>
void Program<Variant>::release_suspension_credit(std::uint64_t owner) {
    impl_->release_suspension_credit(owner);
}

template <>
bool Program<Variant>::start_suspend(std::uint32_t lane, std::uint64_t owner) {
    return impl_->start_suspend(lane, owner);
}

template <>
bool Program<Variant>::suspension_ready(std::uint64_t owner) const {
    return impl_->suspension_ready(owner);
}

template <>
void Program<Variant>::finish_suspend(std::uint32_t lane, std::uint64_t owner) {
    impl_->finish_suspend(lane, owner);
}

template <>
bool Program<Variant>::start_resume(std::uint32_t lane, std::uint64_t owner,
                                    const runtime::ExecutionWindow& window) {
    return impl_->start_resume(lane, owner, window);
}

template <>
bool Program<Variant>::resume_ready(std::uint64_t owner) const {
    return impl_->resume_ready(owner);
}

template <>
void Program<Variant>::finish_resume(std::uint32_t lane, std::uint64_t owner) {
    impl_->finish_resume(lane, owner);
}

template <>
void Program<Variant>::discard_suspended(std::uint64_t owner) {
    impl_->discard_suspended(owner);
}

template <>
runtime::AdmissionResources Program<Variant>::admission_capacity() const noexcept {
    return impl_->admission_capacity();
}

template <>
runtime::PrefillStepResult Program<Variant>::start_prefill_lane(
    std::uint32_t lane, PreparedPrompt&& prompt, RequestPlan<Variant>&& plan,
    runtime::TransientRegion transient, runtime::PrefillPace pace, const OutputSession* output) {
    return impl_->start_prefill_lane(lane, PreparedPromptAccess::take(std::move(prompt)),
                                     std::move(plan), transient, pace, output);
}

template <>
runtime::PrefillStepResult Program<Variant>::advance_prefill_lane(std::uint32_t lane,
                                                                  runtime::PrefillPace pace) {
    return impl_->advance_prefill_lane(lane, pace);
}

template <>
std::uint32_t Program<Variant>::prefill_remaining_tokens(std::uint32_t lane) const {
    return impl_->prefill_remaining_tokens(lane);
}

template <>
bool Program<Variant>::prefill_suspendable(std::uint32_t lane) const {
    return impl_->prefill_suspendable(lane);
}

template <>
void Program<Variant>::resume_prefill_lane(std::uint32_t lane) {
    impl_->resume_prefill_lane(lane);
}

template <>
bool Program<Variant>::prefill_mixable(std::uint32_t lane) const {
    return impl_->prefill_mixable(lane);
}

template <>
runtime::MixedGeneratedRound
Program<Variant>::decode_batch_with_prefill(std::span<const std::uint32_t> lanes,
                                            std::span<const runtime::RoundBudget> budgets,
                                            std::uint32_t owner_lane) {
    return impl_->decode_batch_with_prefill(lanes, budgets, owner_lane);
}

template <>
runtime::BatchedGeneratedRound
Program<Variant>::decode_batch(std::span<const std::uint32_t> lanes,
                               std::span<const runtime::RoundBudget> budgets) {
    return impl_->decode_batch(lanes, budgets);
}

template <>
void Program<Variant>::set_suppressed_tokens_lane(std::uint32_t lane,
                                                  std::span<const TokenId> tokens) {
    impl_->set_suppressed_tokens_lane(lane, tokens);
}

template <>
void Program<Variant>::clear_suppressed_tokens_lane(std::uint32_t lane) {
    impl_->clear_suppressed_tokens_lane(lane);
}

template <>
void Program<Variant>::set_typical_cycle_reasoning_lane(std::uint32_t lane, bool enabled) {
    impl_->set_typical_cycle_reasoning_lane(lane, enabled);
}

template <>
void Program<Variant>::resolve_pending_batch(std::span<const std::uint32_t> lanes,
                                             std::span<const std::uint32_t> accepted_tokens,
                                             std::span<const std::uint8_t> terminal,
                                             std::span<const std::uint8_t> cancelled,
                                             std::span<const std::uint8_t> rejected) {
    impl_->resolve_pending_batch(lanes, accepted_tokens, terminal, cancelled, rejected);
}

template <>
void Program<Variant>::resolve_prefill_lane(std::uint32_t lane, bool terminal) {
    impl_->resolve_prefill_lane(lane, terminal);
}

template <>
void Program<Variant>::abort_lane(std::uint32_t lane) noexcept {
    impl_->abort_lane(lane);
}

template <>
bool Program<Variant>::retain_reusable_lane(std::uint32_t lane) {
    return impl_->retain_reusable_lane(lane);
}

template <>
bool Program<Variant>::copy_reusable_prompt(std::uint32_t lane, std::uint32_t prompt_tokens,
                                            std::vector<TokenId>& tokens,
                                            std::uint32_t& rewrite_frontier) const {
    return impl_->copy_reusable_prompt(lane, prompt_tokens, tokens, rewrite_frontier);
}

template <>
bool Program<Variant>::revert_cancelled_prefill_lane(std::uint32_t lane) {
    return impl_->revert_cancelled_prefill_lane(lane);
}

template <>
bool Program<Variant>::has_retained_lane(std::uint32_t lane) const noexcept {
    return impl_->has_retained_lane(lane);
}

template <>
std::uint64_t Program<Variant>::retained_use_tick(std::uint32_t lane) const noexcept {
    return impl_->retained_use_tick(lane);
}

template <>
bool Program<Variant>::retained_lane_cache_writable(std::uint32_t lane) const noexcept {
    return impl_->retained_lane_cache_writable(lane);
}

template <>
bool Program<Variant>::retained_lane_precedes(std::uint32_t left,
                                              std::uint32_t right) const noexcept {
    return impl_->retained_lane_precedes(left, right);
}

template <>
void Program<Variant>::fork_retained_lane(std::uint32_t destination, std::uint32_t source,
                                          const RequestPlan<Variant>& plan) {
    impl_->fork_retained_lane(destination, source, plan);
}

template <>
void Program<Variant>::retarget_plan_to_ram(RequestPlan<Variant>& plan, std::uint64_t entry_id) {
    impl_->retarget_plan_to_ram(plan, entry_id);
}

template <>
bool Program<Variant>::preserve_retained_lane(std::uint32_t lane, std::uint64_t& entry_id,
                                              bool may_block, bool& deferred,
                                              std::span<const std::uint64_t> keep) {
    return impl_->preserve_retained_lane(lane, entry_id, may_block, deferred, keep);
}

template <>
void Program<Variant>::evict_retained_lane(std::uint32_t lane) noexcept {
    impl_->evict_retained_lane(lane);
}

template <>
void Program<Variant>::mark_turn_closed(std::uint32_t lane) noexcept {
    impl_->mark_turn_closed(lane);
}

template <>
bool Program<Variant>::capture_retained_lane(std::uint32_t lane, std::uint64_t* ram_entry_id,
                                             bool may_block, bool* deferred,
                                             std::span<const std::uint64_t> attempt_ram_ids) {
    return impl_->capture_retained_lane(lane, ram_entry_id, may_block, deferred, attempt_ram_ids);
}

template <>
void Program<Variant>::restore_ram_entry(std::uint32_t lane, std::uint64_t entry_id,
                                         const RequestPlan<Variant>& plan) {
    impl_->restore_ram_entry(lane, entry_id, plan);
}

template <>
void Program<Variant>::restore_disk_entry(std::uint32_t lane, std::uint64_t entry_id,
                                          const RequestPlan<Variant>& plan) {
    impl_->restore_disk_entry(lane, entry_id, plan);
}

template <>
bool Program<Variant>::has_ram_entry(std::uint64_t entry_id) const {
    return impl_->has_ram_entry(entry_id);
}

template <>
bool Program<Variant>::ram_restore_ready(std::uint64_t entry_id) const {
    return impl_->ram_restore_ready(entry_id);
}

template <>
bool Program<Variant>::disk_restore_ready(std::uint64_t entry_id) const {
    return impl_->disk_restore_ready(entry_id);
}

template <>
bool Program<Variant>::kv_ram_reclaim_pending() const {
    return impl_->kv_ram_reclaim_pending();
}

template <>
void Program<Variant>::claim_ram_entry(std::uint64_t entry_id) {
    impl_->claim_ram_entry(entry_id);
}

template <>
void Program<Variant>::release_ram_entry(std::uint64_t entry_id) {
    impl_->release_ram_entry(entry_id);
}

template <>
void Program<Variant>::finish_ram_restore(std::uint64_t entry_id, runtime::CacheReadIntent intent) {
    impl_->finish_ram_restore(entry_id, intent);
}

template <>
bool Program<Variant>::claim_disk_entry(std::uint64_t entry_id, std::uint32_t expected_frontier,
                                        std::uint64_t hash_lo, std::uint64_t hash_hi,
                                        std::uint32_t expected_reuse_base,
                                        PrefixReusePath expected_reuse,
                                        std::uint64_t expected_committed_generation) {
    return impl_->claim_disk_entry(entry_id, expected_frontier, hash_lo, hash_hi,
                                   expected_reuse_base, expected_reuse,
                                   expected_committed_generation);
}

template <>
void Program<Variant>::release_disk_entry(std::uint64_t entry_id) {
    impl_->release_disk_entry(entry_id);
}

template <>
void Program<Variant>::invalidate_disk_entry(std::uint64_t entry_id) {
    impl_->invalidate_disk_entry(entry_id);
}

template <>
void Program<Variant>::consume_disk_entry(std::uint64_t entry_id) {
    impl_->consume_disk_entry(entry_id);
}

template <>
void Program<Variant>::prefetch_disk_window(std::uint64_t entry_id, std::uint32_t text_pages,
                                            std::uint32_t backend_pages) {
    impl_->prefetch_disk_window(entry_id, text_pages, backend_pages);
}

template <>
void Program<Variant>::prefetch_disk_plan(std::uint64_t entry_id,
                                          const RequestPlan<Variant>& plan) {
    impl_->prefetch_disk_plan(entry_id, plan);
}

template <>
void Program<Variant>::pump_disk_restore() {
    impl_->pump_disk_restore();
}

template <>
void Program<Variant>::cancel_disk_restore() {
    impl_->cancel_disk_restore();
}

template <>
void Program<Variant>::begin_copy_hold_cancel() {
    impl_->begin_copy_hold_cancel();
}

template <>
bool Program<Variant>::copy_hold_cancel_settled() const {
    return impl_->copy_hold_cancel_settled();
}

template <>
void Program<Variant>::discard_ram_capture(std::uint64_t ram_id) {
    impl_->discard_ram_capture(ram_id);
}

template <>
void Program<Variant>::shutdown_kv_tiers(LoadProgress progress) {
    impl_->shutdown_kv_tiers(std::move(progress));
}

template <>
void Program<Variant>::set_cache_idle(bool idle) {
    impl_->set_cache_idle(idle);
}

template <>
runtime::kv_tiers::KvRamSnapshot Program<Variant>::kv_ram_snapshot() const noexcept {
    return impl_->kv_ram_snapshot();
}

template <>
runtime::kv_tiers::KvRamCopySeconds Program<Variant>::harvest_kv_ram_copy_seconds() {
    return impl_->harvest_kv_ram_copy_seconds();
}

template <>
std::optional<runtime::kv_tiers::KvDiskSnapshot>
Program<Variant>::try_kv_disk_snapshot() const noexcept {
    return impl_->try_kv_disk_snapshot();
}

template <>
runtime::kv_tiers::KvDiskCopySeconds Program<Variant>::harvest_kv_disk_copy_seconds() {
    return impl_->harvest_kv_disk_copy_seconds();
}

template <>
qwen3_6::detail::KvGpuSnapshot Program<Variant>::kv_gpu_snapshot() const noexcept {
    return impl_->kv_gpu_snapshot();
}

template <>
bool Program<Variant>::kv_ram_copies_ready() const {
    return impl_->kv_ram_copies_ready();
}

template <>
bool Program<Variant>::kv_disk_copies_ready() const {
    return impl_->kv_disk_copies_ready();
}

template <>
bool Program<Variant>::kv_disk_restore_failed() const {
    return impl_->kv_disk_restore_failed();
}

template <>
bool Program<Variant>::kv_copies_ready() const {
    return impl_->kv_copies_ready();
}

template <>
void Program<Variant>::wait_kv_ram_copies_on_compute() {
    impl_->wait_kv_ram_copies_on_compute();
}

template <>
void Program<Variant>::wait_kv_ram_copies() {
    impl_->wait_kv_ram_copies();
}

template <>
void Program<Variant>::wait_kv_disk_copies() {
    impl_->wait_kv_disk_copies();
}

template <>
std::uint64_t Program<Variant>::pending_disk_restore_ticket() const noexcept {
    return impl_->pending_disk_restore_ticket();
}

template <>
void Program<Variant>::synchronize_all() {
    impl_->synchronize_all();
}

template <>
std::uint64_t Program<Variant>::kv_ram_index_version() const noexcept {
    return impl_->kv_ram_index_version();
}

template <>
std::uint64_t Program<Variant>::kv_disk_index_version() const noexcept {
    return impl_->kv_disk_index_version();
}

template <>
GenerationTimings Program<Variant>::generation_timings_lane(std::uint32_t lane) const noexcept {
    return impl_->generation_timings_lane(lane);
}

template <>
SpeculativeStats Program<Variant>::speculative_stats_lane(std::uint32_t lane) const noexcept {
    return impl_->speculative_stats_lane(lane);
}

template <>
std::uint32_t
Program<Variant>::captured_context_checkpoint_tokens_lane(std::uint32_t lane) const noexcept {
    return impl_->captured_context_checkpoint_tokens_lane(lane);
}

template <>
std::uint32_t
Program<Variant>::restored_context_checkpoint_tokens_lane(std::uint32_t lane) const noexcept {
    return impl_->restored_context_checkpoint_tokens_lane(lane);
}

template <>
MemorySummary Program<Variant>::memory_summary() const noexcept {
    return impl_->memory_summary();
}

template <>
void Program<Variant>::reset_memory_peaks() noexcept {
    impl_->reset_memory_peaks();
}

template <>
ScoreResult Program<Variant>::score(PreparedPrompt&& prompt, RequestPlan<Variant>&& plan,
                                    runtime::TransientRegion transient, ScoreOptions options) {
    return impl_->score(PreparedPromptAccess::take(std::move(prompt)), std::move(plan), transient,
                        options);
}

template <>
SequencePlanner<Variant> make_sequence_planner<Variant>(DeviceContext& device,
                                                        const EngineOptions& options,
                                                        Variant::WeightsProfile weights_profile) {
    return SequencePlanner<Variant>(detail::NINFER_QWEN36_RUNTIME_NS::make_sequence_planner_impl(
        device, options, weights_profile));
}

template <>
std::unique_ptr<Program<Variant>>
create_program<Variant>(const Variant::ModelView& model, Variant::WeightsProfile weights_profile,
                        SequencePlan<Variant>&& plan, DeviceContext& device,
                        std::unique_ptr<HostPinnedArena> kv_ram_arena) {
    const SequencePlan<Variant> consumed = std::move(plan);
    if (consumed.impl_ == nullptr) { throw std::invalid_argument("sequence plan is empty"); }
    if (consumed.impl_->weights_profile != weights_profile) {
        throw std::invalid_argument(
            "loaded model weights profile does not match the sequence plan");
    }
    auto impl = std::make_unique<detail::ProgramImpl<Variant>>(model, *consumed.impl_, device,
                                                               std::move(kv_ram_arena));
    return std::unique_ptr<Program<Variant>>(new Program<Variant>(std::move(impl)));
}

} // namespace ninfer::targets::qwen3_6
