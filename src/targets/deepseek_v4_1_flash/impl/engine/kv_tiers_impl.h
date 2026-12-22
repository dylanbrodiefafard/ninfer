// The host KV tier half of EngineProgram, included by engine_program.cpp inside the target
// namespace once EngineProgram::Impl is complete. The shared tiers (src/runtime/kv_tiers) own
// byte transport, indexing and eviction; this adapter owns what a DeepSeek entry is: a retained
// lane's pages, its token ledger (token-only identity) and the continuation images of its
// frontier and turn checkpoint (continuation_image.h).
//
// A restore opens an empty lane with the plan's reservation and copies the entry's pages and the
// selected image (the frontier's, or the checkpoint's for RestoreTurnCheckpoint) into it; the
// lane is Restored until the request's first prefill step loads the image. The checkpoint image
// is never restored beside the frontier's: the request's completed prompt takes a new one.

RequestPlan EngineProgram::plan_ram_reuse(const PreparedPrompt& prompt,
                                          const RequestBasePlan& base) const {
    RequestPlan plan;
    plan.base_ = base;
    if (!impl_->tiers || !base.reuse_) { return plan; }
    const std::span<const TokenId> tokens         = prompt.token_ids();
    const std::vector<tier::PrefixHash128> hashes = tier::token_prefix_hash_chain(tokens);
    const std::optional<tier::RamMatch> match =
        impl_->tiers->ram().plan_match(tier::PrefixQuery{.tokens = tokens, .hash_chain = hashes});
    if (!match || !plan_host_reuse(plan.base_.summary_, base.system_frontier_, base.prefill_step_,
                                   PrefixReuseSource::HostRam, match->reuse_base, match->reuse)) {
        return plan;
    }
    plan.base_.summary_.ram_entry_id = match->entry_id;
    return plan;
}

RequestPlan EngineProgram::plan_disk_reuse(const PreparedPrompt& prompt,
                                           const RequestBasePlan& base) const {
    RequestPlan plan;
    plan.base_ = base;
    if (!impl_->tiers || impl_->tiers->disk() == nullptr || !base.reuse_) { return plan; }
    const std::span<const TokenId> tokens         = prompt.token_ids();
    const std::vector<tier::PrefixHash128> hashes = tier::token_prefix_hash_chain(tokens);
    const std::optional<tier::DiskMatch> match =
        impl_->tiers->disk()->plan_match(tier::PrefixQuery{.tokens = tokens, .hash_chain = hashes});
    runtime::RequestPlanSummary& summary = plan.base_.summary_;
    if (!match || !plan_host_reuse(summary, base.system_frontier_, base.prefill_step_,
                                   PrefixReuseSource::HostDisk, match->reuse_base, match->reuse)) {
        return plan;
    }
    summary.disk_entry_id             = match->entry_id;
    summary.disk_execution_frontier   = match->execution_frontier;
    summary.disk_hash_f_lo            = match->hash_f.lo;
    summary.disk_hash_f_hi            = match->hash_f.hi;
    summary.disk_committed_generation = match->committed_generation;
    return plan;
}

bool EngineProgram::capture_retained_lane(std::uint32_t lane, std::uint64_t* ram_id, bool may_block,
                                          bool* deferred, std::span<const std::uint64_t> keep) {
    if (deferred != nullptr) { *deferred = false; }
    const Impl::CaptureOutcome outcome =
        impl_->capture(impl_->record(lane), ram_id, may_block, keep);
    if (deferred != nullptr) { *deferred = outcome == Impl::CaptureOutcome::Deferred; }
    return outcome == Impl::CaptureOutcome::Stored;
}

void EngineProgram::restore_ram_entry(std::uint32_t lane, std::uint64_t entry_id,
                                      const RequestPlan& plan) {
    const runtime::RequestPlanSummary& summary = plan.summary();
    if (!impl_->tiers || summary.reuse_source != PrefixReuseSource::HostRam ||
        summary.ram_entry_id != entry_id || summary.reusable_prompt_tokens == 0) {
        throw std::logic_error("deepseek-v4.1-flash RAM restore requires a winning RAM plan");
    }
    Impl::LaneRecord& entry = impl_->record(lane);
    if (entry.phase != Impl::Phase::Idle || entry.lane) {
        throw std::logic_error("deepseek-v4.1-flash RAM restore needs an empty lane");
    }
    const std::uint32_t frontier = summary.reusable_prompt_tokens;
    try {
        const RequestBasePlan& base = plan.base_;
        const Lane opened           = impl_->open_restore_lane(
            entry, base.reserve_tokens_,
            lane_sampling(base.sampling_, base.suppressed_tokens_, base.token_logprobs_));
        tier::RamRestoreTarget target;
        target.text_dst_pages          = static_cast<std::uint32_t>(pages_for(frontier));
        target.text                    = &impl_->program.kv_pages(opened);
        target.text_pool               = &impl_->program.kv_pool();
        target.continuation            = impl_->tier_lanes.at(lane).live;
        target.continuation_writable   = impl_->tier_lanes.at(lane).fence.get();
        target.keep_rewrite_checkpoint = false;
        target.reuse                   = summary.disk_reuse_path;
        target.reuse_base              = frontier;
        target.stream                  = impl_->device.copy_stream;
        impl_->device.order_copy_after_compute();
        const tier::RamRestoredHost host = impl_->tiers->ram().unpack_device(entry_id, target);
        if (host.ledger.size() < frontier) {
            throw std::logic_error("deepseek-v4.1-flash RAM entry is shorter than its plan");
        }
        entry.tokens.assign(host.ledger.begin(), host.ledger.begin() + frontier);
        entry.next_input      = restored_next_input(host.ledger, frontier, summary.disk_reuse_path);
        entry.disk_entry_id   = host.disk_entry_id;
        entry.system_restored = impl_->tiers->ram().is_system_prompt(entry_id);
    } catch (const std::bad_alloc&) {
        impl_->device.synchronize_all();
        impl_->close(entry);
        throw runtime::CacheRestoreFailure(
            "deepseek-v4.1-flash RAM restore metadata allocation failed",
            runtime::CacheRestoreFailureKind::DestinationUnavailable);
    } catch (...) {
        impl_->device.synchronize_all();
        impl_->close(entry);
        throw;
    }
}

void EngineProgram::restore_disk_entry(std::uint32_t lane, std::uint64_t entry_id,
                                       const RequestPlan& plan) {
    const runtime::RequestPlanSummary& summary = plan.summary();
    if (!impl_->tiers || impl_->tiers->disk() == nullptr ||
        summary.reuse_source != PrefixReuseSource::HostDisk || summary.disk_entry_id != entry_id ||
        summary.reusable_prompt_tokens == 0) {
        throw std::logic_error("deepseek-v4.1-flash disk restore requires a winning disk plan");
    }
    Impl::LaneRecord& entry = impl_->record(lane);
    if (entry.phase != Impl::Phase::Idle || entry.lane ||
        impl_->tiers->pending_disk_ticket() != 0) {
        throw std::logic_error(
            "deepseek-v4.1-flash disk restore needs an empty lane and no pending restore");
    }
    const std::uint32_t frontier = summary.reusable_prompt_tokens;
    try {
        const std::optional<tier::DiskRestoredHost> host =
            impl_->tiers->disk()->load_host(entry_id, summary.disk_committed_generation);
        if (!host) {
            throw runtime::CacheRestoreFailure("deepseek-v4.1-flash disk source is unavailable");
        }
        if (host->ledger.size() < frontier) {
            throw std::logic_error("deepseek-v4.1-flash disk entry is shorter than its plan");
        }
        const RequestBasePlan& base = plan.base_;
        const Lane opened           = impl_->open_restore_lane(
            entry, base.reserve_tokens_,
            lane_sampling(base.sampling_, base.suppressed_tokens_, base.token_logprobs_));
        tier::DiskRestoreTarget target;
        target.text_dst_pages          = static_cast<std::uint32_t>(pages_for(frontier));
        target.text                    = &impl_->program.kv_pages(opened);
        target.text_pool               = &impl_->program.kv_pool();
        target.continuation            = impl_->tier_lanes.at(lane).live;
        target.continuation_writable   = impl_->tier_lanes.at(lane).fence.get();
        target.keep_rewrite_checkpoint = false;
        target.reuse                   = summary.disk_reuse_path;
        target.reuse_base              = frontier;
        target.committed_generation    = summary.disk_committed_generation;
        target.stream                  = impl_->device.copy_stream;
        entry.tokens.assign(host->ledger.begin(), host->ledger.begin() + frontier);
        entry.next_input    = restored_next_input(host->ledger, frontier, summary.disk_reuse_path);
        entry.disk_entry_id = entry_id;
        impl_->device.order_copy_after_compute();
        impl_->tiers->restore_disk(entry_id, target);
    } catch (const std::bad_alloc&) {
        cancel_disk_restore();
        impl_->device.synchronize_all();
        impl_->close(entry);
        throw runtime::CacheRestoreFailure(
            "deepseek-v4.1-flash disk restore metadata allocation failed",
            runtime::CacheRestoreFailureKind::DestinationUnavailable);
    } catch (...) {
        cancel_disk_restore();
        impl_->device.synchronize_all();
        impl_->close(entry);
        throw;
    }
}

bool EngineProgram::has_ram_entry(std::uint64_t entry_id) const {
    return impl_->tiers && impl_->tiers->ram().contains(entry_id);
}

bool EngineProgram::ram_restore_ready(std::uint64_t entry_id) const {
    return !impl_->tiers || impl_->tiers->ram_restore_ready(entry_id);
}

bool EngineProgram::disk_restore_ready(std::uint64_t entry_id) const {
    return !impl_->tiers || impl_->tiers->disk_restore_ready(entry_id);
}

bool EngineProgram::kv_ram_reclaim_pending() const {
    return impl_->tiers && impl_->tiers->reclaim_pending();
}

void EngineProgram::claim_ram_entry(std::uint64_t entry_id) { impl_->tiers->claim_ram(entry_id); }

void EngineProgram::release_ram_entry(std::uint64_t entry_id) {
    impl_->tiers->release_ram(entry_id);
}

void EngineProgram::finish_ram_restore(std::uint64_t entry_id, runtime::CacheReadIntent intent) {
    impl_->tiers->finish_ram_restore(entry_id, intent == runtime::CacheReadIntent::Consume);
}

bool EngineProgram::claim_disk_entry(std::uint64_t entry_id, std::uint32_t expected_frontier,
                                     std::uint64_t hash_lo, std::uint64_t hash_hi,
                                     std::uint32_t expected_reuse_base,
                                     PrefixReusePath expected_reuse,
                                     std::uint64_t expected_committed_generation) {
    return impl_->tiers && impl_->tiers->claim_disk(entry_id, {hash_lo, hash_hi}, expected_frontier,
                                                    expected_reuse_base, expected_reuse,
                                                    expected_committed_generation);
}

void EngineProgram::release_disk_entry(std::uint64_t entry_id) {
    impl_->tiers->release_disk(entry_id);
}

void EngineProgram::invalidate_disk_entry(std::uint64_t entry_id) {
    impl_->tiers->invalidate_disk(entry_id);
}

void EngineProgram::consume_disk_entry(std::uint64_t entry_id) {
    impl_->tiers->consume_disk(entry_id);
}

void EngineProgram::prefetch_disk_plan(std::uint64_t entry_id, const RequestPlan& plan) {
    if (impl_->tiers) {
        impl_->tiers->prefetch_disk(entry_id,
                                    static_cast<std::uint32_t>(std::min<std::uint64_t>(
                                        2, pages_for(plan.summary().reusable_prompt_tokens))));
    }
}

void EngineProgram::pump_disk_restore() {
    if (!impl_->tiers) { return; }
    try {
        impl_->tiers->pump_disk_restore(impl_->device.copy_stream);
    } catch (const std::bad_alloc&) {
        cancel_disk_restore();
        impl_->device.synchronize_all();
        throw runtime::CacheRestoreFailure(
            "deepseek-v4.1-flash disk copy metadata allocation failed",
            runtime::CacheRestoreFailureKind::DestinationUnavailable);
    }
}

void EngineProgram::cancel_disk_restore() {
    if (impl_->tiers) { impl_->tiers->cancel_disk_restore(); }
}

void EngineProgram::begin_copy_hold_cancel() {
    if (impl_->tiers) { impl_->tiers->begin_copy_hold_cancel(impl_->device.copy_stream); }
}

bool EngineProgram::copy_hold_cancel_settled() const {
    return !impl_->tiers || impl_->tiers->copy_hold_cancel_settled();
}

void EngineProgram::discard_ram_capture(std::uint64_t ram_id) {
    if (impl_->tiers) { impl_->tiers->discard_ram_capture(ram_id); }
}

void EngineProgram::shutdown_kv_tiers(const LoadProgress& progress) {
    if (!impl_->tiers || !impl_->tiers->begin_shutdown()) { return; }
    // State that exists only in VRAM or RAM may come from the card's earlier undetected errors, so
    // none of it may outlive the process. The tier still syncs what it already holds.
    if (impl_->program.helper_data_faulted()) {
        impl_->tiers->abandon_shutdown();
        return;
    }
    for (std::uint32_t lane = 0; lane < static_cast<std::uint32_t>(impl_->program.lanes());
         ++lane) {
        if (has_retained_lane(lane)) { static_cast<void>(capture_retained_lane(lane)); }
    }
    if (progress.callback) { progress.callback("kv-disk save cache entries", 0, 0); }
    impl_->tiers->finish_shutdown();
}

void EngineProgram::set_cache_idle(bool idle) {
    if (impl_->tiers) { impl_->tiers->set_cache_idle(idle); }
}

tier::KvRamSnapshot EngineProgram::kv_ram_snapshot() const noexcept {
    return impl_->tiers ? impl_->tiers->ram_snapshot() : tier::KvRamSnapshot{};
}

tier::KvRamCopySeconds EngineProgram::harvest_kv_ram_copy_seconds() {
    return impl_->tiers ? impl_->tiers->harvest_ram_copy_seconds() : tier::KvRamCopySeconds{};
}

std::optional<tier::KvDiskSnapshot> EngineProgram::try_kv_disk_snapshot() const {
    return impl_->tiers ? impl_->tiers->try_disk_snapshot() : std::optional{tier::KvDiskSnapshot{}};
}

tier::KvDiskCopySeconds EngineProgram::harvest_kv_disk_copy_seconds() {
    return impl_->tiers ? impl_->tiers->harvest_disk_copy_seconds() : tier::KvDiskCopySeconds{};
}

bool EngineProgram::kv_ram_copies_ready() const {
    return !impl_->tiers || impl_->tiers->ram_copies_ready();
}

bool EngineProgram::kv_disk_copies_ready() const {
    return !impl_->tiers || impl_->tiers->disk_copies_ready();
}

bool EngineProgram::kv_disk_restore_failed() const {
    return impl_->tiers && impl_->tiers->disk_restore_failed();
}

bool EngineProgram::kv_copies_ready() const {
    return kv_ram_copies_ready() && kv_disk_copies_ready();
}

void EngineProgram::wait_kv_ram_copies_on_compute() {
    if (impl_->tiers) { impl_->tiers->wait_copies_on_compute(impl_->device.stream); }
}

void EngineProgram::wait_kv_ram_copies() {
    if (impl_->tiers) { impl_->tiers->wait_ram_copies(); }
}

void EngineProgram::wait_kv_disk_copies() {
    if (impl_->tiers) { impl_->tiers->wait_disk_copies(); }
}

std::uint64_t EngineProgram::pending_disk_restore_ticket() const noexcept {
    return impl_->tiers ? impl_->tiers->pending_disk_ticket() : 0;
}

std::uint64_t EngineProgram::kv_ram_index_version() const noexcept {
    return impl_->tiers ? impl_->tiers->ram_index_version() : 0;
}

std::uint64_t EngineProgram::kv_disk_index_version() const {
    return impl_->tiers ? impl_->tiers->disk_index_version() : 0;
}
