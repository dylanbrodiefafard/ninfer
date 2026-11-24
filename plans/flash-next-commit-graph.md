# Flash-Next commit graphs and a shorter graph-B tail (plan, 2026-11-24)

This is a temporary plan for branch `flash-next-commit-graph`, based on `qwen3.8-flash-next`
(d8f9ac23e). It covers what remains of the serial head-phase gap after `round-gaps` (17bf0631b)
and the device tail of graph B. Remove this plan once Stage 3 is measured and the result is folded
into `docs/maintainer/qwen3.8-flash-next-plan.md`.

The evidence is in `out/sol/gpu-train/head-gaps/`: `report.md`, the node-mode kernel listings
`c1.txt`, `c4k5.txt` and `c12k2.txt`, and the graph-mode traces in `runs/g-*.sqlite`. Setup:
lanes-time, greedy, teacher-forced, helper on, pipeline on, 1M NVFP4 KV, 4K prompts. Round
lengths implied by the report are 10.7 / 20.7 / 22.1 / 28.2 ms at C1 K5 / C4 K5 / C8 K3 / C12 K2.

## Decision

Build two exact changes, as separate stages:

1. **Commit graphs (rank 2).** `commit_verify` launches two pre-captured graphs: a commit graph
   on `stream_` and a fold graph on the fold stream. This replaces 9-13 host API calls and four
   to five Op validations per round.
2. **Graph-B tail (rank 5, rescoped).**
   - Retune the large-vocabulary `argmax` route. It runs at 3-5x its memory bound and is the
     largest kernel in the tail.
   - Remove graph B's whole-pool token-count snapshot. Truncated publications instead get an
     exact inverse patch.

Two candidates are rejected:

- Head-epilogue fusion, rank 5 as written (see "Rejected").
- Rank 6, deferred.

Expected gain: about 40-90 µs per round, 0.3-0.4% of a round (table in "Expected gain"). That is
below the 1-3% band. It is still worth building because every part is exact, local and cheap to
qualify. The larger adjacent lever is the n-gram gather (2.5-3.8% of a round,
`plans/flash-next-ngram-gather.md`), which this plan does not touch.

## What remains of the gap at head

This section is from reading the code at d8f9ac23e; it has not been measured at head.

- `round-gaps` removed three pieces:
  - the BlockingSync wake: an early-warning event followed by a bounded spin;
  - the `cudaStreamSynchronize` at the end of `commit_verify`;
  - the commit's wait on telemetry: `settle_round_sides` and the cache counts now run after the
    commit and anchor prefetch are enqueued.
- What is left between graph B's end and graph A's start is host time only:
  1. Tail of `speculate()`. This is `settle_round_prefixes`, the mask results, the replay elapsed
     time, `helper_->finish_round()` (the mailbox join, about 10 µs) and the verify-id check.
  2. `resolve_speculative`. In the common case it does no device work: the count patch and
     `restore_context` run only for truncated or cancelled rows.
  3. **`commit_verify` enqueue.** This is the only block of GPU-enqueue API calls left. It
     consists of:
     - one H2D of `VerifyCommitIngress`;
     - two selects and two scatters (PLE and tail logits);
     - one DFlash feature scatter;
     - one event record and one stream wait (fold fork);
     - three `cudaMemcpy2DAsync` (`copy_pending_records`, at rows ≥ 3);
     - one `gdn_replay_fold`;
     - one `record_gdn_writes`.

     That is 9-13 API calls, plus host validation in each Op. `gdn_replay_fold` checks overlap
     against 48 layer ranges. The listings show a 40 µs span at C1 and 52 µs at C12 before the old
     sync. The report gives 70-81 µs including a sync of about 36 µs, so the enqueue is about
     35-45 µs at C4/C8.
  4. `commit_proposals`, `state_.advance`, `prefetch_anchors`, `settle_round_sides` and the cache
     counts.
  5. Program bookkeeping: `resolve_round` statistics, calibration, the speculation log and the
     route profile.
  6. Engine publication.
  7. The next `decode_round`, `upload_masks`, the `speculate()` ingress fill and `prepare_verify`
     (with `settle_gdn` only when a lane left the batch with a pending prefix), and
     `begin_round`. Then graph A is launched.
- The commit's GPU work does not delay graph A:
  - The `stream_` part is about 10 µs at C1 and 35 µs at C12.
  - Graph A forks from `stream_` but is launched 60-90 µs of host time later.
  - The fold branch (23 µs copies + 28 µs convolution fold at C12; a 110 µs Complete fold at C1)
    gates only graph A's first target layer, after the drafter.
- Conclusion: the commit enqueue is serial host time on the critical path, and capturing it
  saves almost all of it.

## Stage 1: commit graphs

### What is captured

`Forward::enqueue_commit(width, rows)` and `Forward::enqueue_commit_fold(width, rows, defer)`
hold the device work of today's `commit_verify`, unchanged in order and operands. They are
captured at startup by `capture_graph` (the same RAII, the helper's memory accounting and upload)
whenever `max_verify_width > 0`:

- **Commit graph, per (width, rows).** It contains:
  - the H2D memcpy node from the pinned `verify_commit_staging_` to `verify_.commit_ingress`;
  - `speculative_select_accepted_hidden` and `scatter_bf16_batch` for the PLE snapshots;
  - the same pair for the tail logits;
  - when DFlash is enabled, the feature scatter into `dflash_pending_features`.

  DFlash execution is fixed at startup, so it is a capture-time constant, not a key. The feature
  view is built from `chunk_.dflash_features` with `width * rows` columns directly. It does not
  go through `dflash_features()`, which reads the mutable `feature_columns_`.
- **Fold graph, per (width, rows, defer).**
  - `defer` = Convolution: the three pending-record 2D copies plus the Convolution part.
  - otherwise: the Complete fold.
  - Both use the device-descriptor fold below.
  - The defer decision stays `rows >= deferred_gdn_fold_rows_`. Qualification moves that
    threshold at run time, to 1 or 13 (`set_deferred_gdn_fold_rows`), so both variants are
    captured for every (width, rows).

`commit_verify` keeps its host checks:

- count range and frontier match;
- the DFlash pending-context guard;
- the live-prefix guard, `defer && gdn_pending_any()`.

It fills the pinned commit staging (selectors, enabled, counts and the fold descriptors), then
issues 5 API calls:

1. launch the commit graph on `stream_`;
2. `cudaEventRecord(fold_fork_, stream_)`;
3. `cudaStreamWaitEvent(fold_stream, fold_fork_)`;
4. launch the fold graph on the fold stream;
5. `state_.record_gdn_writes(fold_stream)`.

After that, `defer_gdn_prefixes`, `commit_proposals` and `advance` run as today.

There are two graphs rather than one, so the fold keeps its stream and priority:

- A single graph launched on `stream_` would make graph A's fork wait for the fold. That loses
  the drafter/fold overlap, which matters most at C1, where the Complete fold takes 110 µs.
- A single graph launched on the fold stream would need the following, for no fewer API calls:
  - an external event node for `stream_` to wait on;
  - `cudaGraphInstantiateFlagUseNodePriority`, because without it every node runs at the
    launch stream's lowest priority.

Both launches stay on the existing streams. The fork after the commit graph keeps today's rule:
the fold starts after the selects, so their kernels do not queue behind the fold grid.

### Op change: `gdn_replay_fold` with device descriptors

Today the rows go to the kernel by value: `GdnReplayFoldKernelRows`, 960 bytes inside
`FoldAccess`. A captured launch would freeze them. The new chain-form overload is:

```cpp
// Device row descriptor, four I32 words: linear_state_slot, commit_columns, reserved, reserved.
struct GdnReplayFoldDescriptor { std::int32_t linear_state_slot, commit_columns, reserved[2]; };
void gdn_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                     const Tensor& rows /* device I32 [4,B], 16-byte aligned */,
                     cudaStream_t stream, GdnReplayFoldPart part);
```

- **Contract.** It is the existing packed-prefix contract (`path_length < 0`), read at kernel
  run time:
  - B = `rows.ne[1]` in [1, record_capacity];
  - slots distinct and in [0, slot_count);
  - commit_columns in [0, T], where 0 is a strict no-op.

  It follows the precedent of `GdnPendingFoldRow` and `gated_delta_net_replay_record_pending`. A
  descriptor out of range traps the kernel. Distinct slots are the caller's precondition:
  `prepare_verify` already rejects duplicate lanes. Host validation covers only geometry, record
  disjointness and the descriptor tensor. It runs once, at capture.
- **Kernel.** `FoldAccess` gains a `const int4* device_rows` (null for the by-value form). The
  per-block row read goes through one accessor that picks the source. The FP32 recurrence, the
  convolution history update and the grid are unchanged, so both forms produce identical bits.
  The path form stays host-only: 27B tree folds use it, and nothing needs it captured. The
  history kernels (`history.cu`) are not touched.
- **Callers.** Only Flash-Next's commit uses the device form. Two callers keep the by-value
  form: `State::settle_gdn`, an eager and rare settle of absent lanes, and the 27B Program.
  These are two entry points for different execution modes (eager host rows versus
  graph-replayable device rows) over one kernel. Neither superseded the other.

### Keys, count, memory, startup

| Graph | Key | Count at max_verify_width 8, 12 lanes | Nodes |
|---|---|---|---|
| commit | width 1..8 × rows 1..12 | 96 | 5-6 (H2D + 4 kernels [+ DFlash scatter]) |
| fold | width × rows × defer | 192 | 1 (Complete) or 4 (3 memcpy2D + Convolution) |

- 288 small executables join the 288 large spec graphs.
- Device memory is expected to be well under 20 MiB. With a helper, `capture_graph`'s
  `graph_memory_` accounting measures it, and the Stage 1 run records the free-byte delta.
- Capture takes about 0.1-0.3 s of startup, timed under the existing `speculative-graph-capture`
  phase.
- The width domain is that of the spec graphs: K0-K7 up to the configured ceiling. With the
  helper, the adaptive table runs at most K5, but fixed arms up to K7 must work, so every width
  is captured.

### Address stability

Every captured operand lives for the whole life of the Forward and its State, and the spec
graphs already freeze the same class of allocations:

- **Forward storage:** `verify_` storage (commit ingress, PLE snapshots, selected PLE and
  logits, record and pending banks), `chunk_.logits`, `chunk_.dflash_features`, and the pinned
  `verify_commit_staging_`;
- **State storage:** `ple_history`, `tail_logits_pool`, `dflash_pending_features` and the GDN
  all-layer pool.

Graph A already reads `ple_history`, the GDN pool and the DFlash pending context, and graph B
already writes the logits and features. RAM, SSD and live-suspension restores copy into these
pools and never reallocate them.

The only per-round values are the commit ingress words, which now include the fold descriptors.
They are uploaded by the graph's own memcpy node. The kernel's scalar arguments (rows, width,
part) are the key.

### Ordering, contracts and failure

- **`commit_verify`'s contract is unchanged.** Every later reader of the committed PLE, tail
  logits or pending features is ordered after `stream_`. GDN readers order after the GDN write
  event:
  - graph A, through the priority fork and `order_after_gdn_writes`;
  - the copy-stream captures and restores, through `order_copy_after_compute`;
  - the Forward's eager calls.
- **Pinned staging.** The commit staging is still rewritten only by the next commit, after the
  next round's completion fence. The memcpy node reads it at execution time, like the async copy
  it replaces.
- **Commit ingress lifetime.** The fold reads its descriptors from the device commit ingress.
  The next commit graph rewrites it only after the next round has completed. That round's target
  layers waited on the GDN write event, so the previous fold is finished by then.
- **Failure.** A failed launch throws through `CUDA_CHECK`, as today. `defer_gdn_prefixes` still
  runs right after the fold launch is enqueued, so a later failure leaves the prefix pending,
  never lost.

### Helper mailbox and round protocol

The commit sits between `finish_round()` of round n and `begin_round()` of round n+1. It
touches no mailbox word, helper bank, mirror or expert slot. The commit and fold graphs run only
on the primary's `stream_` and fold stream.

Expert refill, mirror refill and adaptive movement at settled boundaries keep their current
order after `stream_`. They do not read GDN, PLE or tail state. The helper's prefill and verify
DMA rings are not involved.

### Eager verify and the 27B target

- **Eager verify.** `verify()` (qualification and the real-artifact tests) also commits through
  `commit_verify`, so there is one commit path. The base Flash-Next artifact without DFlash never
  verifies and captures no commit graphs.
- **27B.** The 27B commit chain is not shared code. Flash-Next has its own Forward and State,
  and the Qwen3.6 family runtime does not apply to its layers. The 27B commit lives in
  `src/targets/qwen3_6/impl/runtime/program_impl.h`: replay fold or history commit with host
  rows, then the hidden correction. It is unchanged.
- **What 27B does share** is the fold kernel (row-source accessor) in Stage 1 and the `argmax` Op
  in Stage 2. Testing below.

## Stage 2: graph-B tail

These are graph B's post-head kernels in the node listings, in µs. C8 K3 has no listing; its
argmax is interpolated at about 1.5 µs per column.

| Cell (cols) | count snapshot copy | argmax | partial | group | p-less mass | calib + logprobs |
|---|---|---|---|---|---|---|
| C1 K5 (6) | 1.8 (1 lane) | 10.3 | 2.7 | 2.2 | 1.6 | 1.8 |
| C4 K5 (24) | 4.1 (4 lanes) | 36.7 | 7.4 | 2.1 | 4.5 | 1.9 |
| C8 K3 (32) | ~6 (8 lanes) | ~48 | – | – | – | – |
| C12 K2 (36) | 8.7 (12 lanes) | 53.8 | 11.6 | 2.3 | 11.8 | 1.9 |

### 2a. `argmax` large-vocabulary route

- **Why it is slow.** With more than 8 columns, the masked route launches 128-thread CTAs with
  one item each. That is 1,939 tiles per column, about 70K CTAs at C12. Each CTA does a CAS loop
  on its column's I32 winner, which reads `logits[current]`.
- **Bandwidth.** The logits are 0.5 MB per column, and the head has just written them. At 53.8 µs
  for 17.9 MB, the kernel runs at a fraction of its bound. The p-less partial pass reads the same
  bytes in 11.6 µs.
- **Retune.**
  - CTAs of 256 threads, each covering a tile of 4K-8K rows with 16-byte BF16x8 loads.
  - The allowed-token mask is read as one word per 32 tokens.
  - One CAS per CTA (31-61 contenders per column instead of 1,939).
  - Keep the 0xff memset, the "no workspace" contract and the small-column route's semantics.
  - Retune that route the same way.
  - Follow `docs/maintainer/kernel-iteration.md`: `tools.kdev` bound, then an Op sweep over
    columns {1, 6, 8, 9, 24, 32, 36, 96} at 248320/248077, with and without configs and masks.
- **Target.** Within 1.5x of the kdev bound: about 3 / 5 / 6 / 7 µs at the four cells.
- **Exactness.** Min-argmax under the total order (value descending, index ascending) is
  associative and commutative. NaN never wins, and all −inf selects the lowest index. Any tiling
  therefore returns the same index.
- **Both targets.** The 27B verify (`text_context_impl.h:771`) and its decode graphs call the
  same Op, so both targets get the change.

### 2b. Drop the token-count snapshot from graph B

- **Today.** Graph B copies the whole `[248320, lanes]` I32 count pool, 11.9 MB at 12 lanes, on
  every round. The copy is used only when a publication is truncated, cancelled or
  stop-terminated.
- **Change.** In that case, `resolve_speculative` instead decrements the counts of the produced
  but unpublished tokens `output.tokens[row, counts[row] .. output.counts[row])`.
  - It applies under the same conditions as today: temperature > 0 and non-null `token_counts`.
  - It uses the existing pinned D2H, sync and H2D patch path, with multiplicities merged.
- **Exactness.** Accept increments the counts by exactly +1 per produced token
  (`sampling_count_token`), so the inverse is exact integer arithmetic.
- **Gains.**
  - The copy leaves graph B: 1.8-8.7 µs in lanes-time, and 8.7 µs on every round in production
    with 12 lanes, whatever C is.
  - `verify_.count_snapshot` is freed: 11.9 MB of VRAM goes back to the expert cache.
- **Scope.** Flash-Next only.

## Rejected

- **Head-epilogue fusion (rank 5 as written).** There are five reasons:
  1. The mask exchange makes graph B wait for `masks->ready` after the head. A fused epilogue
     would make the head wait on the CPU grammar matcher, or would need two head variants.
  2. The p-less threshold Σp² needs global moments before the admitted mass can be summed. The
     second pass over the logits (`p_less_mass_finalize`, up to 11.8 µs) therefore cannot be
     removed. Fusion could save only the first pass: 2.7-11.6 µs.
  3. Penalties depend on the chain overlay and the counts. Every column's epilogue would need
     its configs and its draft prefix.
  4. The FP32 moment sums would reorder (next section), which turns an exact path into a
     distributional one.
  5. The FP8 head GEMM (380-524 µs) is shared and tuned. With 2a, the argmax gain is taken
     without touching it.
- **Deriving the fallback argmax from the p-less tile moments.** These already carry the best
  key per tile. Using them would skip the pass for p-less columns, but it changes the accept
  contract in both targets: targets would become an accept output, and the eligibility domain
  differs at hop 0 (typical exclusion). It would save only the retuned pass's 3-7 µs.
- **Patching the fold's kernel node per round** (`cudaGraphExecKernelNodeSetParams`) instead of
  device descriptors. It adds an API call and frozen node handles to save an Op overload that
  already has a precedent.
- **Folding the commit into graph A.** The keys would multiply (previous width × rows × defer ×
  next K × rows). Engine boundaries (suspension, capture, prefill interleave) also need a settled
  commit without a next round.
- **Rank 6 (DFlash2 column top-16 into the draft head), deferred.** It is on the critical
  drafter path, but it saves 4-10 µs at the cost of a draft-head Op contract change. Revisit it
  after this plan is measured.
- **`copy_pending_records` (23 µs at C12).** It runs on the fold stream, hidden behind the
  drafter. It stays, captured as nodes.

## Numerical contract

- **Stage 1 is exact.** Selects and scatters copy BF16 bits. The device-descriptor fold runs
  identical FP32 arithmetic on the same records, slot and prefix as the by-value form. The
  committed State is bit-identical to today's: PLE history, tail logits, DFlash pending
  features, GDN convolution and recurrent state, and the pending bank.
- **Stage 2a is exact** (argument above). **Stage 2b is exact** integer arithmetic.
- **No floating-point sum reorders anywhere.** Under p-less (temperature 1.5, the user's
  sampler) the following kernels are untouched in grid, tile and reduction order:
  - the per-tile max, Σexp and Σexp² of `sampling_p_less_tile_moments` (512-item tiles);
  - their combination in `group_finalize`;
  - the admitted mass and inverse-CDF prefix sums in `p_less_mass_finalize`;
  - the calibration sums;
  - the `token_logprobs` log-sum-exp.

  For equal logits and seed, licensed tokens, counts, calibration and logprobs are therefore
  bit-identical.
- **For comparison, what rejected rank 5 would have reordered.** The tile moments would have
  been formed per GEMM output tile and combined in a different tree. That shifts Σp² and the
  admitted mass by FP32 rounding, so threshold-boundary tokens could flip. Its criterion would
  then have been an FP64 p-less-law oracle with a total-variation bound and an acceptance-rate
  tolerance, not equality.
- **Oracles.**
  - Fold: the independent naive FP32 replay in `tests/ops/gdn_ref.h`, with the existing
    criterion, plus bit-equality of the device form against the by-value form.
  - Argmax: an independent host min-argmax over float(BF16) with the Op's eligibility (masks and
    suppression). The criterion is exact equality.

## Expected gain (µs per round, lanes-time; production in parentheses)

| Cell | Commit enqueue now → after | Argmax now → after | Snapshot | Total | % of round |
|---|---|---|---|---|---|
| C1 K5 | ~40 → ~10 | 10.3 → ~3 | 1.8 (8.7) | ~39 (~46) | ~0.37 |
| C4 K5 | ~36 → ~10 | 36.7 → ~5 | 4.1 (8.7) | ~62 (~67) | ~0.30 |
| C8 K3 | ~35 → ~10 | ~48 → ~6 | ~6 (8.7) | ~73 (~76) | ~0.33 |
| C12 K2 | ~45 → ~11 | 53.8 → ~7 | 8.7 | ~90 | ~0.32 |

How the gain is split:

- **Host gap (Stage 1).** The commit saving is host time: it shortens the gap from graph B's end
  to graph A's start.
- **Graph B (Stage 2).** The argmax and snapshot savings shorten graph B itself.
- **Wake-up overlap.** Graph B's tail runs after `target_head_done_`. Some of the Stage 2 time
  could overlap the host's early-warning poll, but the host still waits on `replay_stop_`, so
  Stage 2 time is on the critical path.

## Tests and qualification

Before any GPU work: a read-only correctness review of each stage's diff, plus an alternatives
review of this design (two reviews). Every GPU step takes the RTX 5090 lock (`flock
/tmp/ninfer-gpu-queue.lock`), and Stage 3 also takes the R9700 lock. Check `free -g` against the
host RAM floor first, and use builder `ninfer-builder-dylan` with `-j 8`.

1. **Op: device-descriptor fold** (`tests/ops/test_gdn_replay_fold.cpp`).
   - **Shapes:** the 48-layer geometry, rows 1-12, widths 1-8, commit 0..width per row, the
     Complete and Convolution parts.
   - **Checks:** the naive oracle, and bit-equality with the by-value form.
   - **Graph replay:** capture the device form once and replay it three times with different
     descriptors and states. Each replay must equal its own by-value run, which proves the
     descriptors are read at run time.
   - **Sanitizer:** memcheck and racecheck on the suite, and a `--sanitizer` case. The changed
     kernel is in the sanitizer set because the 27B DFlash2 flow dispatches it.
2. **Op: argmax** (`tests/ops/test_argmax.cpp`).
   - **Shapes:** 248320/248077 with the column set above, and 131072 to keep the short-list
     route.
   - **Inputs:** per-column allowed masks, suppressed tokens, ties straddling tile boundaries,
     −inf and NaN entries, all-masked-but-one columns.
   - **Checks:** exact oracle; graph replay; memcheck and racecheck; and its sanitizer case,
     because 27B dispatches it.
3. **Flash-Next real artifact** (`tests/targets/qwen3_8_flash_next/test_engine_real.cpp`).
   - The existing cases now run every commit through the graphs:
     - verify and commit against sequential decode;
     - zero-commit rows;
     - `--gdn-deferral`, which flips the threshold to 1 and 13, so both fold graphs run in one
       Program.
   - A new truncated-publication case for 2b: a speculative round under sampling with presence
     and frequency penalties, resolved with `counts < raw_counts` (including 0). The lane's
     count column (D2H) must equal the histogram of published tokens exactly.
4. **Engine suites.**
   - Flash-Next `--real`, helper on with static and adaptive residency.
   - Flash-Next helper off as well, because `commit_verify` and graph B are primary-only paths.
   - 27B `./scripts/run-unit-tests.sh --real` with the DFlash2 artifact, for the shared fold
     kernel and argmax.
   - `--fast` and `run-clang-tidy.py --changed` while working.
   - Before merging to master: the merge gates (`docs/maintainer/merging-to-master.md`).
5. **Cross-build identity (graph versus eager).** This compares the baseline build (d8f9ac23e,
   eager commit) with the branch build.
   - **Tool change.** Lanes-time gets two new options:
     - `--sampler/--temperature/--seed`, today limited to lanes-bench;
     - `--digest`, which writes, per round, a digest of the licensed tokens, raw counts,
       accepted, calibration and logprobs, and at the end each lane's continuation image digest.
   - **Comparison.** C1 K5, C4 K5, C8 K3 and C12 K2, helper off, greedy and p-less (seeded,
     temperature 1.5, no penalties). Both must be byte-identical between the builds.
   - **Helper on.** Run with static residency only if two baseline runs are identical to each
     other; otherwise record that the helper's routes are only approximately equal.
6. **Speed A/B.** Lanes-time with p-less at temperature 1.5, with penalties off, so teacher
   forcing does not take the truncation patch path.
   - **Cells:** C1 K5, C4 K5, C8 K3 and C12 K2, helper on, pipeline on, 1M NVFP4 KV, 4K prompts,
     2,048 rounds, warmup 20.
   - **Runs:** baseline and branch builds interleaved, three repetitions.
   - **Metric:** the paired median of `round_ms`. The claim is the per-cell difference with its
     spread. About 60-90 µs is expected, so check that the repetitions separate it from noise.
   - **Attribution:** one graph-mode nsys run per cell (cuda + osrt) on the branch. It records
     the gap from B's end to A's start and the graph-B tail.
   - **Production note:** lanes-time sizes lanes = C, so the snapshot saving at C1-C8 is
     understated against a 12-lane server.
7. **Budget.** About 1.5 h of GPU in total:
   - identity runs: about 16 × 1 min;
   - A/B: about 24 runs × 1.5 min;
   - nsys: 4 × 1 min;
   - Engine suites: Flash-Next helper on and off, and 27B.

   Estimate again before launching, and cut repetitions first.

## Stages

1. Stage 1:
   - the device-descriptor fold Op with its tests;
   - `enqueue_commit` and `enqueue_commit_fold`, their capture, and `commit_verify` on graphs;
   - the `forward.h` contract comments for `commit_verify`, the fold stream and the graph list;
   - the `VerifyCommitIngress` fold descriptors.
2. Stage 2:
   - the argmax retune (kdev evidence) with its tests;
   - the snapshot removal with the truncated-publication case.
3. Stage 3:
   - the lanes-time sampler and digest options;
   - the identity runs;
   - the speed A/B;
   - folding the result into `qwen3.8-flash-next-plan.md` and the `round-gaps` measurements, then
     removing this plan.
