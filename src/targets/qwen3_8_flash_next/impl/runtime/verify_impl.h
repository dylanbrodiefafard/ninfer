// Included inside the target namespace by forward.cpp. Chain recording leaves the logical
// frontiers and every committed state untouched; it writes a recurrent slot only to fold that
// lane's deferred, already committed GDN prefix (State's class comment). QSA's causal consumers
// ignore provisional slots beyond the frontier, which subsequent execution overwrites.

template <class Allocator>
Forward::VerifyStorage Forward::allocate_verify(Allocator& allocator, const ForwardOptions& options,
                                                std::int32_t lanes) {
    if (options.max_verify_width == 0) { return {}; }
    const std::int32_t tokens = options.max_verify_width * lanes;
    VerifyStorage storage{
        .ingress = allocator.alloc(DType::U8, {static_cast<std::int32_t>(sizeof(VerifyIngress))}),
        .ple_states = allocator.alloc(DType::BF16, {9, kPleKeyRows, lanes + tokens}),
    };
    const std::int32_t outer = lanes * kGdnLayers;
    storage.convolution_records =
        allocator.alloc(DType::BF16, {kGdnConvChannels, options.max_verify_width, outer});
    storage.key_records =
        allocator.alloc(DType::BF16, {kGdnHeadDim, kGdnKeyHeads, options.max_verify_width, outer});
    storage.value_records = allocator.alloc(
        DType::BF16, {kGdnHeadDim, kGdnValueHeads, options.max_verify_width, outer});
    storage.gate_records =
        allocator.alloc(DType::FP32, {2, kGdnValueHeads, options.max_verify_width, outer});
    storage.pending_key_records =
        allocator.alloc(DType::BF16, {kGdnHeadDim, kGdnKeyHeads, options.max_verify_width, outer});
    storage.pending_value_records = allocator.alloc(
        DType::BF16, {kGdnHeadDim, kGdnValueHeads, options.max_verify_width, outer});
    storage.pending_gate_records =
        allocator.alloc(DType::FP32, {2, kGdnValueHeads, options.max_verify_width, outer});
    storage.commit_ingress =
        allocator.alloc(DType::U8, {static_cast<std::int32_t>(sizeof(VerifyCommitIngress))});
    storage.selected_ple    = allocator.alloc(DType::BF16, {9 * kPleKeyRows, lanes});
    storage.selected_logits = allocator.alloc(DType::BF16, {kVocabRows, lanes});
    if (options.trace_verify_routes) {
        storage.expert_routes = allocator.alloc(DType::I32, {ops::kMoeTopK, tokens, kLayers});
    }
    if (options.dflash_features == DflashExecution::Enabled) {
        storage.context_key_backup =
            allocator.alloc(DType::BF16, {1024, kDflashWidth * lanes, kDflashLayers});
        storage.context_value_backup =
            allocator.alloc(DType::BF16, {1024, kDflashWidth * lanes, kDflashLayers});
        storage.spec_ingress =
            allocator.alloc(DType::U8, {static_cast<std::int32_t>(sizeof(SpecIngress))});
        storage.spec_egress =
            allocator.alloc(DType::U8, {static_cast<std::int32_t>(sizeof(SpecEgress))});
        // Chain tensors cover the configured chain capacity; a K0-only Program drafts nothing.
        const std::int32_t width = options.max_verify_width;
        storage.targets          = allocator.alloc(DType::I32, {width, lanes});
        if (width > 1) {
            storage.selector_ids = allocator.alloc(DType::I32, {16, width - 1, lanes});
            storage.selector_q   = allocator.alloc(DType::FP32, {16, width - 1, lanes});
        }
        storage.lengths     = allocator.alloc(DType::I32, {lanes});
        storage.anchors     = allocator.alloc(DType::I32, {lanes});
        storage.token_masks = allocator.alloc(DType::I32, {(kTokenDomain + 31) / 32, width, lanes});
        storage.mask_sampling = allocator.alloc(
            DType::U8, {static_cast<std::int32_t>(sizeof(ops::SamplingConfig)), lanes});
        storage.mask_nodes = allocator.alloc(DType::I32, {width, lanes, 2});
    }
    return storage;
}

std::size_t Forward::plan_verify_bytes(const ForwardOptions& options, std::int32_t lanes) {
    WorkspaceLayoutBuilder builder;
    static_cast<void>(allocate_verify(builder, options, lanes));
    return builder.peak_bytes(kAlignment);
}

Tensor Forward::verify_routes(std::int32_t layer) const {
    if (!options_.trace_verify_routes || pending_verify_width_ == 0 || layer < 0 ||
        layer >= kLayers) {
        throw std::logic_error("Flash-Next verification routes are unavailable");
    }
    auto* base = static_cast<std::byte*>(verify_.expert_routes.data) +
                 static_cast<std::size_t>(layer) * verify_.expert_routes.nb[2];
    return Tensor(base, DType::I32, {ops::kMoeTopK, pending_verify_width_ * pending_verify_rows_});
}

std::span<const std::int32_t> Forward::verify_tokens() const {
    if (pending_verify_width_ == 0) {
        throw std::logic_error("Flash-Next verification tokens are unavailable");
    }
    const auto& ingress =
        *static_cast<const VerifyIngress*>(verify_ingress_staging_.value().data());
    return std::span<const std::int32_t>(ingress.tokens)
        .first(static_cast<std::size_t>(pending_verify_width_) *
               static_cast<std::size_t>(pending_verify_rows_));
}

GdnReplayRecords Forward::verify_records(std::int32_t width) const {
    const std::int32_t outer = state_.lanes() * kGdnLayers;
    GdnReplayRecords records;
    records.spec = {.layers          = kGdnLayers,
                    .record_capacity = state_.lanes(),
                    .width           = width,
                    .conv_channels   = kGdnConvChannels,
                    .qk_heads        = kGdnKeyHeads,
                    .value_heads     = kGdnValueHeads,
                    .key_dim         = kGdnHeadDim,
                    .value_dim       = kGdnHeadDim};
    records.conv =
        Tensor(verify_.convolution_records.data, DType::BF16, {kGdnConvChannels, width, outer});
    records.key =
        Tensor(verify_.key_records.data, DType::BF16, {kGdnHeadDim, kGdnKeyHeads, width, outer});
    records.value = Tensor(verify_.value_records.data, DType::BF16,
                           {kGdnHeadDim, kGdnValueHeads, width, outer});
    records.gate =
        Tensor(verify_.gate_records.data, DType::FP32, {2, kGdnValueHeads, width, outer});
    return records;
}

GdnReplayRecords Forward::pending_records() const {
    GdnReplayRecords records = verify_records(options_.max_verify_width);
    records.conv             = Tensor();
    records.key              = verify_.pending_key_records;
    records.value            = verify_.pending_value_records;
    records.gate             = verify_.pending_gate_records;
    return records;
}

void Forward::copy_pending_records(std::int32_t width, std::int32_t rows, cudaStream_t stream) {
    // Layer l's rows [0, rows) are one contiguous run of rows * width columns starting at column
    // l * lanes * width, in both banks.
    const GdnReplayRecords source = verify_records(width);
    const auto copy               = [&](const Tensor& from, void* to, std::size_t column_bytes) {
        const std::size_t pitch = column_bytes * static_cast<std::size_t>(width) *
                                  static_cast<std::size_t>(state_.lanes());
        const std::size_t run =
            column_bytes * static_cast<std::size_t>(width) * static_cast<std::size_t>(rows);
        CUDA_CHECK(cudaMemcpy2DAsync(to, pitch, from.data, pitch, run, kGdnLayers,
                                     cudaMemcpyDeviceToDevice, stream));
    };
    copy(source.key, verify_.pending_key_records.data,
         static_cast<std::size_t>(kGdnHeadDim) * kGdnKeyHeads * sizeof(std::uint16_t));
    copy(source.value, verify_.pending_value_records.data,
         static_cast<std::size_t>(kGdnHeadDim) * kGdnValueHeads * sizeof(std::uint16_t));
    copy(source.gate, verify_.pending_gate_records.data,
         static_cast<std::size_t>(2) * kGdnValueHeads * sizeof(float));
}

Forward::SubChunk Forward::verify_batch(std::int32_t width, std::int32_t rows) const {
    const std::int32_t tokens = width * rows;
    return SubChunk{
        .width       = width,
        .rows        = rows,
        .max_visible = state_.lane_capacity(),
        .token_ids   = at(verify_.ingress, offsetof(VerifyIngress, tokens), DType::I32, {tokens}),
        .rope_positions = at(verify_.ingress, offsetof(VerifyIngress, rope_positions), DType::I32,
                             {tokens, kMropeAxes}),
        .slots = at(verify_.ingress, offsetof(VerifyIngress, slots), DType::I32, {width, rows}),
        .qsa_positions = at(verify_.ingress, offsetof(VerifyIngress, qsa_positions), DType::I32,
                            {width, kMropeAxes, rows}),
        .lanes         = at(verify_.ingress, offsetof(VerifyIngress, lanes), DType::I32, {rows}),
        .state_mode    = StateMode::Record,
        .valid_columns =
            at(verify_.ingress, offsetof(VerifyIngress, valid_columns), DType::I32, {rows}),
        .ple_snapshot_slots =
            at(verify_.ingress, offsetof(VerifyIngress, ple_snapshot_slots), DType::I32, {rows}),
    };
}

void Forward::prepare_verify(std::span<const std::int32_t> lanes,
                             std::span<const std::int32_t> tokens, std::int32_t width,
                             std::span<const std::int32_t> valid_columns) {
    require_resolved();
    if (width < 1 || width > options_.max_verify_width || lanes.empty() ||
        lanes.size() > static_cast<std::size_t>(state_.lanes()) ||
        valid_columns.size() != lanes.size() ||
        tokens.size() != lanes.size() * static_cast<std::size_t>(width)) {
        throw std::invalid_argument("Flash-Next verify: invalid chain dimensions or capacity");
    }
    pending_verify_width_ = 0;
    check_tokens(tokens);
    auto& ingress = *static_cast<VerifyIngress*>(verify_ingress_staging_.value().data());
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const auto earlier = lanes.first(row);
        if (std::find(earlier.begin(), earlier.end(), lanes[row]) != earlier.end()) {
            throw std::invalid_argument("Flash-Next verify: duplicate lane");
        }
        if (lanes[row] == feeder_.pending_lane()) {
            throw std::logic_error("Flash-Next verify: lane has a pending n-gram gather");
        }
        const std::int32_t frontier = state_.committed(lanes[row]);
        const std::int32_t valid    = valid_columns[row];
        if (valid < 1 || valid > width || valid > state_.reserved_tokens(lanes[row]) - frontier) {
            throw std::out_of_range(
                "Flash-Next verify: valid chain exceeds reserved lane capacity");
        }
        ingress.lanes[row]              = lanes[row];
        ingress.valid_columns[row]      = valid;
        ingress.ple_snapshot_slots[row] = state_.lanes() + static_cast<std::int32_t>(row) * width;
        for (std::int32_t column = 0; column < width; ++column) {
            const auto index =
                row * static_cast<std::size_t>(width) + static_cast<std::size_t>(column);
            const std::int32_t position = frontier + std::min(column, valid - 1);
            ingress.tokens[index]       = tokens[index];
            ingress.slots[index]        = column < valid ? position : -1;
            for (std::int32_t axis = 0; axis < kMropeAxes; ++axis) {
                ingress.rope_positions[static_cast<std::size_t>(axis) * tokens.size() + index] =
                    position;
                ingress.qsa_positions[row * static_cast<std::size_t>(kMropeAxes * width) +
                                      static_cast<std::size_t>(axis * width + column)] = position;
            }
        }
    }
    // Batch rows fold their lanes' deferred GDN prefixes inside the record Op. Every other lane's
    // prefix is settled now, on the fold stream so the drafter's fork does not wait for it: the
    // next deferring commit rewrites the bank it lives in. The round's layers wait for the settle
    // through the GDN write event.
    std::array<std::int32_t, kMaxLanes> absent{};
    std::size_t absent_count = 0;
    for (std::int32_t lane = 0; lane < state_.lanes(); ++lane) {
        if (state_.gdn_deferred(lane) &&
            std::find(lanes.begin(), lanes.end(), lane) == lanes.end()) {
            absent[absent_count++] = lane;
        }
    }
    state_.settle_gdn(std::span<const std::int32_t>(absent).first(absent_count),
                      fold_stream_.value().get());
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        ingress.pending[row] = state_.gdn_pending(lanes[row]);
    }
}

void Forward::settle_round_prefixes(std::span<const std::int32_t> lanes, RoundOutcome outcome) {
    for (const std::int32_t lane : lanes) {
        if (outcome == RoundOutcome::Completed) {
            state_.consume_gdn_pending(lane);
        } else {
            state_.mark_gdn_ambiguous(lane);
        }
    }
}

Tensor Forward::verify(std::span<const std::int32_t> lanes, std::span<const std::int32_t> tokens,
                       std::int32_t width, std::span<const std::int32_t> valid_columns,
                       RoundSchedule schedule) {
    prepare_verify(lanes, tokens, width, valid_columns);
    const auto rows = static_cast<std::int32_t>(lanes.size());
    const HelperRoundSplit split =
        schedule == RoundSchedule::Whole ? HelperRoundSplit::Whole : round_split(rows, width);
    auto& ingress = *static_cast<VerifyIngress*>(verify_ingress_staging_.value().data());
    state_.order_after_gdn_writes(stream_);
    bool layers_submitted = false;
    try {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        if (helpers_) { helpers_->begin_round(rows, width, split); }
#endif
        CUDA_CHECK(cudaMemcpyAsync(verify_.ingress.data, &ingress, sizeof(ingress),
                                   cudaMemcpyHostToDevice, stream_));
        const Tensor canonical_ple = state_.ple_history();
        CUDA_CHECK(cudaMemcpyAsync(verify_.ple_states.data, canonical_ple.data,
                                   canonical_ple.bytes(), cudaMemcpyDeviceToDevice, stream_));
        feature_offset_      = 0;
        feature_columns_     = width * static_cast<std::int32_t>(lanes.size());
        const SubChunk chunk = verify_batch(width, rows);
        Tensor embedded      = columns(chunk_.block_input, kHidden, chunk.tokens());
        ops::embedding(chunk.token_ids, model_.embedding, embedded, stream_);
        Tensor residual = residual_columns(chunk);
        ops::hyper_connection_broadcast(embedded, residual, stream_);
        layers_submitted = true;
        enqueue_layer_loop(enqueue_round_chunks(chunk, split), false, RowSource::Resident, {},
                           nullptr, 0, kPleLayer);
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        if (helpers_) { helpers_->launch_cold_round(); }
#endif

        // Layer zero needs no n-gram rows. Its device work overlaps the host's gather; histories
        // are copied before drafting so rejected columns never advance the committed raw-token
        // history.
        const auto gather_start = std::chrono::steady_clock::now();
        auto ngram_rows =
            std::span<std::uint8_t>(static_cast<std::uint8_t*>(decode_rows_.data()),
                                    tokens.size() * static_cast<std::size_t>(kNgramTokenBytes));
        feeder_.gather_proposals(lanes, tokens, width, ngram_rows);
        last_gather_seconds_ =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - gather_start).count();
        CUDA_CHECK(cudaMemcpyAsync(chunk_.ple_rows.data, ngram_rows.data(), ngram_rows.size(),
                                   cudaMemcpyHostToDevice, stream_));
        enqueue_layer_loop(enqueue_round_chunks(chunk, split), false, RowSource::Resident, {},
                           nullptr, kPleLayer, kLayers);
        head(0, chunk.tokens());
        // The row cache's recency replay runs while the enqueued layers execute.
        feeder_.settle();
        enqueue_round_cache_counts();
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        settle_round_prefixes(lanes, RoundOutcome::Completed);
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        if (helpers_) { helpers_->finish_round(); }
#endif
        settle_round_cache_counts(chunk.rows);
        ++decode_profile_rounds_;
        pending_verify_width_ = width;
        pending_verify_rows_  = chunk.rows;
        return logits(chunk.tokens());
    } catch (...) {
        // Some layers may already have folded the rows' deferred prefixes.
        if (layers_submitted) { settle_round_prefixes(lanes, RoundOutcome::Failed); }
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        if (helpers_) {
            drain_helper_round();
            throw;
        }
#endif
        // An I/O or Op-validation failure may occur after layer zero started reading the pinned
        // ingress. Drain both streams before allowing this Forward's staging to be reused.
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        CUDA_CHECK(cudaStreamSynchronize(fill_stream_.get()));
        throw;
    }
}

void Forward::set_deferred_gdn_fold_rows(std::int32_t rows) {
    if (rows < 1) {
        throw std::invalid_argument("Flash-Next deferred GDN fold rows must be positive");
    }
    deferred_gdn_fold_rows_ = rows;
}

void Forward::commit_verify(std::span<const std::int32_t> commit_counts) {
    commit_prefix(commit_counts, {});
}

void Forward::commit_prefix(std::span<const std::int32_t> commit_counts,
                            std::span<const std::int32_t> rollback) {
    require_resolved();
    const std::int32_t width = pending_verify_width_;
    const std::int32_t rows  = pending_verify_rows_;
    if (width == 0 || commit_counts.size() != static_cast<std::size_t>(rows) ||
        (!rollback.empty() && rollback.size() != commit_counts.size())) {
        throw std::logic_error("Flash-Next commit requires the latest unresolved verify frame");
    }
    const auto& ingress =
        *static_cast<const VerifyIngress*>(verify_ingress_staging_.value().data());
    auto& commit = *static_cast<VerifyCommitIngress*>(verify_commit_staging_.value().data());
    // The round's rows applied every deferred prefix they had, and prepare_verify settled the
    // others, so the bank holds nothing live and a deferring commit may overwrite it.
    const bool defer = rows >= deferred_gdn_fold_rows_;
    if (defer && state_.gdn_pending_any()) {
        throw std::logic_error("Flash-Next commit would overwrite live deferred GDN prefixes");
    }
    std::array<ops::GdnReplayFoldRow, kMaxLanes> fold{};
    for (std::int32_t row = 0; row < rows; ++row) {
        const auto index = static_cast<std::size_t>(row);
        const auto count = commit_counts[index];
        const auto lane  = ingress.lanes[index];
        if (count < 0 || count > ingress.valid_columns[index] ||
            state_.committed(lane) != ingress.slots[index * static_cast<std::size_t>(width)]) {
            throw std::logic_error("Flash-Next commit prefix does not match its recorded source");
        }
        if (count > 0 && options_.dflash_features == DflashExecution::Enabled &&
            state_.dflash_pending_count(lane) != 0) {
            throw std::logic_error("Flash-Next commit would replace unappended DFlash context");
        }
        fold[index] = {.linear_state_slot = lane, .commit_columns = count, .path_length = -1};
        commit.selectors[index] = std::max(0, count - 1);
        commit.enabled[index]   = count == 0 ? 0 : 1;
        commit.counts[index]    = count;
        commit.rollback[index]  = rollback.empty() ? 0 : rollback[index];
    }
    const bool undo_counts =
        std::any_of(rollback.begin(), rollback.end(), [](std::int32_t word) { return word != 0; });
    pending_verify_width_ = 0;
    CUDA_CHECK(cudaMemcpyAsync(verify_.commit_ingress.data, &commit, sizeof(commit),
                               cudaMemcpyHostToDevice, stream_));
    const Tensor selectors =
        at(verify_.commit_ingress, offsetof(VerifyCommitIngress, selectors), DType::I32, {rows});
    const Tensor enabled =
        at(verify_.commit_ingress, offsetof(VerifyCommitIngress, enabled), DType::I32, {rows});
    const SubChunk batch = verify_batch(width, rows);
    if (undo_counts) {
        // Graph B's egress holds the round's produced tokens and counts; the published counts and
        // undo words were just uploaded with the commit ingress.
        const Tensor produced_tokens =
            at(verify_.spec_egress, offsetof(SpecEgress, tokens), DType::I32, {width, rows});
        const Tensor produced =
            at(verify_.spec_egress, offsetof(SpecEgress, counts), DType::I32, {rows});
        const Tensor published =
            at(verify_.commit_ingress, offsetof(VerifyCommitIngress, counts), DType::I32, {rows});
        const Tensor undo =
            at(verify_.commit_ingress, offsetof(VerifyCommitIngress, rollback), DType::I32, {rows});
        Tensor counts = state_.sampling_counts_pool();
        ops::speculative_rollback_token_counts(produced_tokens, produced, published, undo,
                                               batch.lanes, counts, stream_);
    }
    constexpr std::int32_t ple_rows = 9 * kPleKeyRows;
    const std::size_t canonical_bytes =
        static_cast<std::size_t>(state_.lanes()) * ple_rows * sizeof(std::uint16_t);
    const Tensor snapshots(static_cast<std::byte*>(verify_.ple_states.data) + canonical_bytes,
                           DType::BF16, {ple_rows, width, rows});
    Tensor selected_ple = columns(verify_.selected_ple, ple_rows, rows);
    ops::speculative_select_accepted_hidden(snapshots, selectors, selected_ple, stream_);
    Tensor ple = state_.ple_history().view({ple_rows, 1, state_.lanes()});
    ops::scatter_bf16_batch(selected_ple.view({ple_rows, 1, rows}), batch.lanes, enabled, ple,
                            stream_);
    const Tensor packed_logits = logits(width * rows).view({kVocabRows, width, rows});
    Tensor selected_logits     = columns(verify_.selected_logits, kVocabRows, rows);
    ops::speculative_select_accepted_hidden(packed_logits, selectors, selected_logits, stream_);
    Tensor tails = state_.tail_logits_pool().view({kVocabRows, 1, state_.lanes()});
    ops::scatter_bf16_batch(selected_logits.view({kVocabRows, 1, rows}), batch.lanes, enabled,
                            tails, stream_);
    if (options_.dflash_features == DflashExecution::Enabled) {
        const Tensor counts =
            at(verify_.commit_ingress, offsetof(VerifyCommitIngress, counts), DType::I32, {rows});
        Tensor destination = state_.dflash_pending_features().slice(1, 0, width);
        ops::scatter_bf16_batch(dflash_features().view({kDflashFeatures, width, rows}), batch.lanes,
                                counts, destination, stream_);
    }
    // The fold reads only the records and GDN slots, which nothing above touches. Starting it
    // after the selects keeps their kernels from queueing behind the fold grid at equal priority;
    // the next speculative drafter, which needs the pending features, runs beside it. A deferring
    // commit (gdn_fold_route.h) publishes only the convolution history and keeps the accepted
    // recurrent records in the pending bank, which the round's record Ops have finished reading;
    // the next verification or settle folds them. The convolution history must be current
    // before the next round's projection reads it.
    cudaStream_t fold_stream = fold_stream_.value().get();
    CUDA_CHECK(cudaEventRecord(fold_fork_.get(), stream_));
    CUDA_CHECK(cudaStreamWaitEvent(fold_stream, fold_fork_.get(), 0));
    const auto fold_rows =
        std::span<const ops::GdnReplayFoldRow>(fold.data(), static_cast<std::size_t>(rows));
    if (defer) {
        copy_pending_records(width, rows, fold_stream);
        ops::gdn_replay_fold(verify_records(width), state_.gdn_all_layers(), fold_rows, fold_stream,
                             ops::GdnReplayFoldPart::Convolution);
    } else {
        ops::gdn_replay_fold(verify_records(width), state_.gdn_all_layers(), fold_rows, fold_stream,
                             ops::GdnReplayFoldPart::Complete);
    }
    state_.record_gdn_writes(fold_stream);
    const auto lanes =
        std::span<const std::int32_t>(ingress.lanes).first(static_cast<std::size_t>(rows));
    // Record the deferral as soon as the convolution part is enqueued: a later failure then leaves
    // the recurrent prefix pending, as the Complete route leaves it folded, never lost.
    if (defer) { state_.defer_gdn_prefixes(lanes, commit_counts, width); }
    // No wait: the host work below reads only the pinned verify ingress, which the round's
    // upload finished reading before its completion fence, and every later device reader of the
    // committed state is ordered after this stream (commit_verify's contract).
    const auto tokens =
        std::span<const std::int32_t>(ingress.tokens)
            .first(static_cast<std::size_t>(rows) * static_cast<std::size_t>(width));
    feeder_.commit_proposals(lanes, tokens, width, commit_counts);
    for (std::int32_t row = 0; row < rows; ++row) {
        const auto index = static_cast<std::size_t>(row);
        state_.advance(lanes[index], commit_counts[index]);
        if (options_.dflash_features == DflashExecution::Enabled && commit_counts[index] != 0) {
            state_.set_dflash_pending_count(lanes[index], commit_counts[index]);
        }
    }
}
