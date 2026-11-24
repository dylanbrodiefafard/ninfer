# Flash-Next graph-B tail and a deferred commit graph (plan, 2026-11-24)

This is a temporary plan for branch `flash-next-commit-graph`, based on `qwen3.8-flash-next`
(d8f9ac23e). It covers the device tail of graph B and what remains of the serial host gap after
`round-gaps` (17bf0631b). Remove the plan once Stage 2 is qualified and its results are folded into
`docs/maintainer/qwen3.8-flash-next-plan.md`.

Evidence lives in `out/sol/gpu-train/head-gaps/`:

- `report.md` and the node-mode kernel listings `c1.txt`, `c4k5.txt` and `c12k2.txt`;
- the first version of this design, `design-commit-graph.md`;
- its two reviews, `review-commit-graph-correctness.md` and `review-commit-graph-alternatives.md`.

Trace setup: lanes-time, greedy, teacher-forced, helper on, 1M NVFP4 KV, 4K prompts. The implied
round lengths are 10.7 / 20.7 / 22.1 / 28.2 ms at C1 K5 / C4 K5 / C8 K3 / C12 K2.

## Decision

- **Stage 2 is implemented on this branch.** Both changes are exact.
  - 2a: a vector route for the large-vocabulary `argmax`.
  - 2b: a device-side undo of truncated publications' token counts, which replaces graph B's
    whole-pool count snapshot.
- **Stage 1 (commit graphs) is deferred.** Build it only if one graph-mode nsys run at head
  (cuda + osrt, C1 and C12) shows the `commit_verify` enqueue at 25 µs or more. If it is built:
  - Pad the rows to 12 and key the graphs by width alone: 8 commit graphs and 16 fold graphs.
  - Fix the review's H1 first (see below).
- **Head-epilogue fusion (rank 5 as first written) and rank 6 stay rejected.** The reasons are in
  `design-commit-graph.md`, "Rejected".
- **A larger lever lies outside this plan.** It is the n-gram RAM tier: production runs
  `--ngram-ram-capacity 4096`, and raising it to 16-24 GiB is worth about 45-500 µs per round. That
  is the user's call on host RAM. See the alternatives review.

## Stage 2a: `argmax` vector route

- **Problem.** Graph B's target argmax took 10.3 / 36.7 / ~48 / 53.8 µs at the four cells (6, 24,
  32 and 36 columns). That is a fraction of the memory bound for 0.5 MB per column. The p-less
  partial pass reads the same bytes in 11.6 µs at C12.
- **Old route.** It used 128- or 512-thread CTAs with one row per thread: 1,939 or 485 tiles per
  column, each publishing through a CAS on the column's winner.
- **New route.** It applies when `physical_rows % 8 == 0`, the base is 16-byte aligned, and
  `valid_rows` leaves one tile quantum of I32 headroom.
  - CTAs have 256 threads. Each thread loads eight rows (16 bytes) per step.
  - Tile size depends on the column count: `vector_tile_rows` aims for about 1,024 CTAs across all
    columns, in multiples of 2,048 rows.
  - The 248,077-row vocabulary gets 122 tiles per column at C1 and 25 at C12 K2.
  - Eight rows starting at a multiple of eight share one eligibility word.
  - The vocabulary tail and padding rows are excluded per element.
  - The CTA winner goes through the same `argmax_publish` CAS. A column with no eligible non-NaN
    row reports -1 on every route; the single-tile kernel now does too.
- **Other routes.** Unaligned views take the scalar 512-thread route, and `valid_rows <= 512`
  keeps the single-tile kernel.
- **Exactness.** The order (value descending, index ascending) is a strict total order over
  non-NaN values: NaN never wins, ±0 compare equal, and all −inf selects the lowest index. Any
  tiling therefore returns the same index.
- **Both targets.** The 27B verify head (`text_context_impl.h`), its decode paths and the 131,072-row
  proposal short list run this Op. Its tests run in the sanitizer set.
- **Expected gain.** About 7 / 28 / 38 / 43 µs per round. This is to be confirmed with `tools.kdev`
  (bound and Op sweep) and attributed with nsys. The 1,024-CTA target is a starting value for that
  sweep.

## Stage 2b: device count undo

- **Old path.** Graph B copied the whole `[248320, lanes]` I32 count pool on every round: 11.9 MB,
  8.7 µs at 12 lanes. The copy served only truncated publications, through a host patch with a
  D2H, a stream synchronization and H2Ds.
- **New path.** `resolve_speculative` sets a per-row undo word. It is set for a positive-temperature
  row with token counts (always set by `Program::sampling_config`) whose published count is below
  its produced count. The commit uploads the word with the commit ingress, then launches
  `speculative_rollback_token_counts` on `stream_` from graph B's device egress (tokens and produced
  counts).
- **The new Op.** For each enabled row it decrements `counts[tokens[j,b], lanes[b]]` for
  `published[b] <= j < produced[b]`, with atomic, exact integer arithmetic. It traps on an index
  outside its documented range or on underflow (correctness review M4). The undo runs only when a
  row truncates. Eager `verify()` commits pass no undo words.
- **Invariant** (documented on `resolve_speculative`). Between graph B's count and the undo, only
  the round's own accept or sample kernel writes the lane's count column. Each produced token was
  clamped and counted exactly once, so the undo leaves exactly the published tokens counted. This
  holds for:
  - stop and max-token truncation;
  - grammar and reasoning-cap clamps;
  - cancellation (`count = 0`);
  - K0 rounds (`ops::sample`).
- **Gain.** 8.7 µs on every production round at 12 lanes, and 11.9 MB of VRAM back to the expert
  cache. The truncation path no longer synchronizes the host.

## Stage 2 tests

### CPU-side (done on this branch)

- The Release build of the changed targets.
- `run-clang-tidy.py --changed`.

### GPU

These run only when the production server is stopped. Take `flock /tmp/ninfer-gpu-queue.lock`, and
the R9700 lock when the helper is involved. Check free host RAM against the floor first. Total GPU
time is at most 1 h.

1. **`ninfer_argmax_test`** (exact oracle).
   - **Product vocabulary** 248320/248077: every column count 1..96, unmasked and with per-column
     rules (the winner cleared inside its eligibility word, the runner-up suppressed).
   - **Planted structures:** ties across tile quanta, a −0/+0 tie, NaN above the maximum, all −inf
     columns, the maximum on the last valid row, padding rows that must not win.
   - **Other shapes:**
     - a column slice;
     - an 8-byte-aligned base and odd `physical_rows`, which take the scalar route;
     - 65,607 columns, so configs come from a column offset;
     - the 131,072-row short list;
     - the single-tile route.
   - **Sanitizer:** memcheck, racecheck and initcheck on `--sanitizer`. The test moves from the
     whole-run racecheck list to its sanitizer cases.
2. **`ninfer_speculative_rollback_token_counts_test`** (exact oracle, 248320 × 12 pool).
   - **Rows covered:** a disabled row, cancellation, a partial prefix, full publication, repeated
     tokens and two rows of one lane, plus K0 rows.
   - **Graph replay:** one captured launch replayed with three different device inputs.
   - **Sanitizer:** memcheck.
3. **Flash-Next `--dflash-program`** (real artifact). It already checks every lane's count column
   against its published tokens, including the prefill's first token, after full, partial and zero
   publication and K0 fallback rounds, under standard and p-less sampling. It now exercises the
   device undo.
4. **Engine suites.**
   - Flash-Next `--real` helper on (static and adaptive).
   - Flash-Next helper off, because graph B and the commit are primary-only paths.
   - 27B `--real` with the DFlash2 artifact, for `argmax`.
5. **Cross-build identity.** The baseline is d8f9ac23e plus this branch's `parity.cpp`: the
   lanes-time options are new, and the baseline tool does not compile without the HIP helper.
   - lanes-time `--count-digest` at C1 K5, C4 K5, C8 K3 and C12 K2, helper off.
   - Greedy, plus p-less at temperature 1.5 with `--publish one`, which truncates every row that
     produced more than one token and so exercises the undo.
   - `packet_digest`, `count_digests` and each round's `round_sides` rows and width must match
     exactly. `round_ms` is wall time and is not compared.
6. **Speed A/B.**
   - lanes-time `--sampler p-less --publish licensed`. That is the production path: every licensed
     token is published, and no truncation occurs.
   - The same four cells, helper on, 2,048 rounds, baseline and branch interleaved, three
     repetitions.
   - One graph-mode nsys run per cell on the branch measures the graph-B tail directly. That is the
     primary evidence (correctness review L2).
   - Do not claim a cell difference that the repetitions do not separate from noise.

### lanes-time options added for this

- **`--sampler`, `--temperature` and `--seed`** now also apply to lanes-time.
- **`--publish one|licensed`.** `one` keeps the teacher-forced single token. `licensed` publishes
  each round's licensed counts and continues from the last licensed token (correctness review H2).
- **`--count-digest`.** It writes each lane's token-count column digest (correctness review M1).

## Stage 1 (deferred): commit graphs

### Gate

The design is in `design-commit-graph.md`. Build it only after the nsys gate above. The realistic
net gain is 25-30 µs per round, against a 35-45 µs inference from the pre-`round-gaps` traces.

### Before building

- **Capture stream (H1).** `capture_graph` captures on `stream_`. The commit and fold enqueue
  functions must therefore take the stream explicitly. Capture passes `stream_` and replay launches
  the fold graph on the fold stream, as `enqueue_spec_a` is captured on `stream_` and replayed on
  the priority stream. Each capture asserts its node count. `record_gdn_writes` stays outside the
  graph, after the launch.
- **Graph shape.** Pad rows to 12 and key by width (alternatives review):
  - padded rows have enabled = 0, count = 0, selector = 0 and in-range lane words;
  - padded fold descriptors commit 0 columns;
  - 8 commit graphs and 16 fold graphs.

  Check that padded fold CTAs exit before touching state. The C1 Complete fold must not lengthen,
  because it gates graph A's first target layer.
- **Fold row source.**
  - Make the device-descriptor `gdn_replay_fold` row source a template parameter, loaded once per
    thread (M5).
  - Qualify it at the Flash-Next 36x48 geometry, and check by-value bit-equality at both 48x48 and
    36x48 (M2).
  - Compare register counts before and after for the by-value instantiations.
- **Ordering.** Copy-stream GDN reads are ordered by `State::pack_continuation` →
  `settle_gdn`/`order_after_gdn_writes`. `order_copy_after_compute` orders only after `stream_`
  (L3).
- **A cheaper first step.** Capture only the commit graph and keep the fold eager. That recovers
  about half the gain (~12 µs) with no Op change.
