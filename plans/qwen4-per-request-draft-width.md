# Per-request DFlash2 draft width at C > 1 (Qwen4-35B-A3B): design

**Status: deferred (2026-12-06), to be implemented later.** On the faster verification baseline
the offline replay gains +4.8% to +6.6% on mixed batches and +0.8% to +3.9% on uniform content,
below this design's own +6% bar at C8 before the packed route's cost (Section 7), so the
batch-wide picker stays until then. The regenerated numbers are in `plans/qwen4-35b-a3b.md@7093d671d` §9.13
and §9.14. Before implementing, rerun the replay on the then-current build and on serving logs
(`qwen4-per-request-draft-width/collect.sh`, then `replay.py`, the `headroom.py` this design
refers to): faster verification rounds and batches whose rows differ more than half prose, half
code both raise the gain.

Date 2026-12-06. Branch `qwen4-35b-a3b` at `6f6f91271`. Target `qwen4-35b-a3b/nvfp4-fp8`, RTX 5090,
`sm_120a`, CUDA 13.1. Design only: nothing under `src/`, `include/`, `tests/` or `tools/` was
changed. Evidence sources are named where they are used; Section 9 lists what was not verified.

## 0. Verdict

**Feasible, and it needs no new CUDA Graphs.** The strongest design is:

1. **Packed row-major verification.** Row b's columns are contiguous at packed index
   `t = start[b] + j`; the per-row starts and lengths are device data in the round's ingress. The
   token-parallel Ops, which are most of a round, already take a flat `[.., T]` and do not change.
   About 18 Ops with row structure change (12 on the target side, 6 in the drafter and QSA
   selection), almost all by index substitution.
2. **Graphs keyed by (rows B, token total T) with T restricted to today's totals `B·(k+1)`.** The
   existing graph index `(k, rows)` is reused unchanged: arm k stops meaning "every row drafts k"
   and means "the batch drafts `B·k` hops in total". The offline replay loses nothing to this
   restriction (Section 2.4), so graph count, graph memory and capture time stay as they are.
3. **A budget picker inside the shared picker.** For each arm, the batch's `B·k` hops go to the
   rows' hops in order of marginal survival (optimal for this objective, Section 6.1); the arm is
   still chosen by `E[tokens] / T(arm, B, L)` with the existing round-time table, measurement
   rounds and exploration. Qwen3.8-27B and Flash-Next keep batch-wide widths through the same code
   with a uniform allocation.
4. **A packed drafter.** Running the drafter rectangular at the widest row would give back about
   half of the gain (Section 2.4), so the drafter block uses the same packed rows.

**Expected value** (offline replay, Section 2.4): on mixed batches +7% to +16% total tok/s at C8
and +1% to +10% at C4; on uniform content +0.5% to +5%. The spread across row sets is wide and each
cell is one set of four or eight rows. Per-request speed is redistributed, not uniformly raised:
in the half-prose/half-code replay the low-acceptance rows lose 12–27% of their own tok/s while the
high-acceptance rows gain up to 81% (Section 9, risk 2). That is a product decision to confirm.

**Two findings outside the feature that should be acted on first** (Section 2.3): the C8 round-time
steps at T > 32 and T > 48 are Op route crossovers (`hyper_connection` small route ends at 32
tokens; `bf16_projection` small-T route ends at 48), costing about 1.4 ms and 2.6 ms or more per
round. Removing them is cheaper than this feature and, by the same replay, is worth about +8% on
code content at C8 by itself. They also distort every number this feature would be judged against.

## 1. What a round does today (verified by reading the code)

`Program::decode_round` (`src/targets/qwen4/impl/runtime/speculative_program_impl.h`) calls
`choose_arm`, which runs `adaptive_batch_next` and `adaptive_explore_k`
(`src/runtime/generation/adaptive_draft.h`) and returns one k for the batch. Each row's extent is
`min(k, draft_room)`. `Forward::speculate` (`speculative_impl.h`) then:

- launches graph A `(k, rows)`: drafter context append, `Dflash::propose(width = k+1)`,
  `speculative_prepare_verify_ids`, embedding, layer 0;
- gathers the n-gram rows of all `rows·(k+1)` columns on the host, between the two graphs;
- launches graph B `(k, rows, mask exchange)`: layers 1–39, head, `argmax`,
  `speculative_accept_greedy_drafts`, `token_logprobs`, egress copy.

`resolve_speculative` → `commit_prefix` (`verify_impl.h`) commits each row's published prefix.

Facts the design rests on:

- **The layout is a rectangle with per-row valid counts.** `SubChunk` packs column j of row b at
  `t = b·W + j` (`forward.h`, "Column j of row b is packed column t = b W + j"). Rows with
  `extent < k` are padded: slot −1, the anchor token, `valid_columns[b] = extent + 1`
  (`prepare_verify`). Per-row widths are therefore already *semantically* supported; what is
  missing is that padding costs the same as real columns. The comment in `decode_round` says so:
  "the round's dense and attention work covers K + 1 columns per row regardless".
- **Row lengths are known before graph A starts.** The picker runs on the host before the round, so
  per-row lengths can be uploaded with the ingress; no mid-graph decision is needed.
- **Graphs.** `capture_spec_graphs` captures one A and two B graphs per `(k, rows)`,
  `k < max_verify_width`, `rows ≤ lanes`. The Qwen4 ceiling is K7 (`kQwen4DraftCeiling`), so
  8 × lanes × 3 graphs. Measured: `graphs=376 MiB` at C8 (plan §9.8); capture takes 0.19 s at
  4 lanes and 0.33 s at 8 (`startup-phase speculative-graph-capture` in the g5 logs), about 1.7 ms
  and 1.8 MiB per graph.
- **Geometry.** 40 layers: 30 GDN, 10 QSA (`layer % 4 == 3`), PLE at layer 1, `kMaxLanes = 12`,
  `kDflashWidth = 8`, `kDflashMaxK = 7` (`config.h`, leaf `geometry.h`).
- **The drafter is causal on this leaf only.** `kQwen4DflashSwa` uses `SwaMask::Causal`; the
  grouped dynamic convolution reads only column t−1 of its row; path selection is a per-row Markov
  walk. Flash-Next's drafter (`kQwen38DflashSwa`) is `Symmetric`: every draft depends on the row's
  block length. (Mask and convolution facts are from a delegated read of `swa.cuh` and
  `grouped_dynamic_conv.cuh`; plan §9.7d measured the k-invariance at 64 of 67 anchors.)
- **Exactness contract today** (plan §9.7 gate): outputs are equal only between runs of the same
  verification width; verification is checked against decode numerically. Per-row widths do not
  weaken an existing guarantee, since the adaptive picker already changes the width between rounds.

## 2. Evidence

### 2.1 Round time follows the token total, not the shape (existing g5 logs)

Each g5 `log.txt` prints `round-timing rows=R width=W … replay-ms=`, including the drain of each
run, where rows < C. Mean `replay_ms`, cells with at least 30 rounds, prose and code pooled:

| T | (rows, width): ms |
|---:|---|
| 8 | (1,8) 6.14; (4,2) 6.58 |
| 12 | (2,6) 7.15; (3,4) 7.17; (4,3) 7.38 |
| 16 | (2,8) 7.75; (4,4) 8.00; (8,2) 8.32 |
| 24 | (3,8) 9.37; (4,6) 9.88; (8,3) 10.04 |
| 32 | (4,8) 11.23; (8,4) 11.33 |
| 36 / 40 / 48 / 56 / 64 | (6,6) 13.12; (8,5) 14.06; (8,6) 15.42; (8,7) 19.74; (8,8) 20.97 |

At equal T the spread across shapes is 1–7%, and the *wider* shape is the cheaper one. Depth 8
costs nothing visible against depth 4 at T = 32; each extra row costs about 0.1 ms. A ragged batch
keeps B fixed, so `f(B, T)` is the right first-order model. This does not prove it for ragged rows:
the uniform shapes cannot separate costs that follow the widest row (Section 2.2 bounds those).

### 2.2 Which costs can depend on the row shape at fixed (B, T)

From nsys node traces (`profiles/nsys/qwen4/k3_c1`, `s7b_k7_c1`, `k2_c8`, and four new C8 traces
`g5_k{3,4,5,6}_c8` taken for this design; lanes-bench, p-less, 4,096-token prose prompts; node
tracing inflates each kernel by about 3 µs, so differences are the usable quantity):

| Component | Measurement | Consequence for a ragged batch |
|---|---|---|
| GDN recurrence record (`recurrent_record_pending_kernel`, 29 calls in graph B) | B=1: 6.4 µs at W=4, 10.0 µs at W=8 (0.9 µs per column of depth). B=8: 12.5 µs at W=1, 22.4 at W=3, 25–34 at W=4–7 (3–5 µs per column, that is per 8 tokens) | Throughput-bound in T at B=8. Pure depth latency is at most 0.9 µs per column per layer: a row 3 columns longer than the mean adds at most about 80 µs per round (0.7% at C8, T=32) |
| GDN convolution record | 2.3–3.6 µs per call, grid `(C/256, B)` | Negligible |
| QSA index select (`stream_score_kernel`, 10 calls) | 6.0 µs per call at 8 groups, 7.8 at 16 groups (8K context) | Cost follows the number of 4-column groups, `Σ ceil(len_b / 4)`, not T (Section 4.2). Small at 8K context, material at long context |
| QSA attention, append, seal | Per packed token | Follows T |
| Drafter (graph A up to `speculative_prepare_verify_inputs`) | C8: 1.11 ms at K2, 1.24 at K3, 1.45 at K4, 1.69 at K5; C1: 0.81 ms at K3, 0.88 at K7. Proposal head 311 / 371 / 419 / 506 µs at 16 / 24 / 32 / 40 draft columns. SWA flat in K (76–83 µs for 5 layers) | 16–30 µs per draft column at C8. A rectangular drafter at K7 for 8 rows costs about 0.65 ms more than a packed one with 24 hops: it must be packed |
| Host n-gram gather | Per column, padding included (`PleRowFeeder::gather_proposals`) | Follows T once padding is gone; page reads are on the critical path (plan §9.8) |

Prediction for the decisive experiment (Section 7): a ragged C8 round at T = 32 costs the uniform
K3 round plus 0.05–0.15 ms (0.5–1.3%).

### 2.3 The round-time steps at C8 are route crossovers

§9.13 notes that C8 round time is not linear in tokens (15.2 ms at K5, 19.3 at K6). Per-kernel
serial-path time of graph B at C8 (µs per round; calls in parentheses):

| Kernel | K2 (T=24) | K3 (32) | K4 (40) | K5 (48) | K6 (56) |
|---|---:|---:|---:|---:|---:|
| Graph B span | 9,064 | 10,187 | 12,497 | 13,636 | 18,107 |
| `hyper_connection` small route (`small_up`, `small_down`, `mma_finish`) | 1,137 | 1,226 | 0 | 0 | 0 |
| `hyper_connection` SIMT route (`up_mix`, `down_write`) | 0 | 0 | 2,663 | 2,935 | 3,128 |
| `bf16_projection_small_t_kernel` (89 calls) | 244 | 245 | 263 | 270 | 0 |
| `bf16_gemm_mma_kernel` | 40 (1) | 41 (1) | 41 (1) | 41 (1) | 2,858 (90) |
| `fp8_a16_small_t_mma` + `fp8_a16_gemm_mma` | 1,604 | 1,790 | 2,137 | 2,346 | 3,316 |
| `moe_expert_matmul_kernel` | 3,910 | 4,526 | 4,822 | 5,204 | 5,794 |

- T > 32: the hyper-connection read leaves its small-T route (`kSmallMaxTokens`, 32 tokens,
  `src/ops/launcher/hyper_connection.cu`, whose comment keeps T = 33..159 on the SIMT kernels) and
  costs 1.44 ms more per round than at T = 32.
- T > 48: the BF16 control projections leave `kSmallTMaxTokens = 48`
  (`src/ops/launcher/bf16_projection.cu`) for the GEMM kernel: 32 µs per call against 3 µs,
  +2.6 ms per round. The FP8 projections move to their GEMM route between T = 40 and 56, about
  +1 ms.

These routes were tuned for decode (T ≤ 12) and prefill (T ≥ 512); verification at C ≥ 5 sits in
T = 33–96. This is S7b work, independent of this feature (plan §0 step 3 already lists one such
threshold). It matters here because the replay's cost table embeds the steps (at C8 the per-row
picker sits at T = 32 in 97% of rounds), and because it moves the baseline: with the steps replaced
by the 24→32 slope, the best fixed arm on code at C8 goes from K3 to K6 and 2,297 to 2,475 tok/s
(+7.7%, replay).

### 2.4 Replay variants (this design; `headroom.py` logic and data, with the stated change)

Gain of the per-row picker over the best fixed batch-wide arm, total tok/s:

Mixes are prose:code rows (C4: 2:2, 3:1, 1:3; C8: 4:4, 6:2, 2:6).

| Variant | C4 prose / code / 2:2 / 3:1 / 1:3 | C8 prose / code / 4:4 / 6:2 / 2:6 |
|---|---|---|
| Any T (§9.13) | +0.5 / +1.8 / +9.8 / +0.9 / +4.1% | +2.4 / +4.9 / +12.5 / +16.0 / +6.9% |
| T restricted to multiples of C (today's graph totals) | +0.5 / +1.8 / +9.5 / +1.2 / +3.6% | +1.6 / +4.9 / +12.5 / +16.2 / +6.9% |
| Same per-row choice costed as today's padded rectangle (`f(C, C·(max k + 1))`) | −4.4 / 0.0 / −0.5 / −9.0 / 0.0% | −5.1 / −14.9 / −22.1 / −26.0 / −17.5% |
| Shape penalty 0.1 ms per column of (widest row − mean row) | −0.6 / +1.0 / +5.4 / −1.0 / +2.8% | +0.8 / +1.4 / +8.7 / +12.1 / +3.3% |
| Shape penalty 0.3 ms per column | −2.2 / +0.2 / +1.6 / −4.3 / +1.3% | −0.6 / −3.7 / +1.9 / +5.0 / −2.5% |
| Multiples of C, drafter rectangular at the widest row, 20 µs per surplus draft column | — | −1.1 / −0.8 / +6.6 / +10.0 / +1.1% |
| Multiples of C, de-stepped C8 cost table (Section 2.3) | — | +1.6 / +3.8 / +11.3 / +16.1 / +6.5% |

Readings:

- Packing is necessary: with today's padded layout per-row widths lose.
- Restricting T to `B·(k+1)` is free. No intermediate totals are needed.
- The gain survives removing the route steps.
- The drafter must be packed. Allocations are spread, not bimodal: the most frequent C8 half-mix
  allocation is hops (7,5,4,3,2,1,1,1); the widest row is almost always 7.
- The feature tolerates a shape cost of about 0.1 ms per column of excess; at 0.3 ms it is not
  worth having. This sets the go/no-go threshold of Section 7.

Limits of the replay: two content sets and one row set per cell (the C4 3:1 mix gains 1% where
the 2:2 mix gains 10%), 4,096-token prompts, p-less; acceptance at width K taken as
`min(a, K)` from K7 logs (the causal assumption); a simple discounted survival estimator, not the
production hazard model; costs from uniform arms.

## 3. Layout

**Packed rows.** For B rows with live lengths `len[b]` in `[1, Wmax]`, `Wmax = max_verify_width`:

    start[0] = 0,  start[b+1] = start[b] + len[b],  live = start[B] ≤ T
    column j of row b is packed column t = start[b] + j

T is the captured total of the round's class, `B·(k+1)`. Columns `[live, T)` are **tail padding**:
they belong to no row. Padding occurs only when rows are capped (output limit, funded KV, a raw
one-shot grammar bitset) below what the class would give them; an exploitation round never needs
it, because an arm is offered only when its budget fits the caps (Section 6.1).

One device structure describes the rows to every Op that needs them. It lives in the verify
ingress, which graph A already uploads:

    starts   I32 [B]   first packed column of row b
    columns  I32 [B]   live columns of row b (today's valid_columns)
    rows     I32 [T]   row of packed column t, or -1 for tail padding

`prepare_verify` builds and validates it on the host (monotone starts, `1 ≤ len ≤ Wmax`,
`live ≤ T`, lengths within each lane's reservation). Kernels with one CTA group per row read
`starts`/`columns`; kernels with one CTA per packed column read `rows`.

With `len[b] = W` for every row, `start[b] = b·W`: the packed layout *is* today's rectangle, index
for index. That gives the main regression gate (Section 8, stage 1) and keeps Flash-Next, whose
rows stay uniform, on the same code.

**What stays rectangular.** Per-row *results* keep a fixed stride of `Wmax` (or `Wmax − 1` for
drafts), independent of the class: `SpecEgress::drafts`, `tokens`, `verify_ids`, `logprobs`,
`top_*`, `calibration`, the selector tensors and the token masks (already at that pitch). The host
and the Engine then index `row·Wmax + column`; `SpeculativeRows::width` becomes that constant
stride and the Engine adapter (`engine_program_impl.h`, `from = sampled·width + column`) needs no
change. The rule: anything that is a column of the forward pass is packed; anything that is a
per-row result is fixed-stride.

**GDN records.** The A16 input projection writes the convolution record in place, so that record
has the layout of its input: packed. Key, value and gate records follow the same rule. A record
layer is `[.., Tmax]` columns (`Tmax = lanes·Wmax`); a fold row and a pending descriptor carry the
row's `first_column`. `copy_pending_records` copies the first T columns of each layer, the same
bytes as today. `State::defer_gdn_prefixes` stores `first_column` per lane instead of one bank
width.

## 4. Stage-by-stage audit

"Reported" marks facts from a delegated read of the launcher and kernel sources that I did not
re-read line by line; the conv and record kernels, the call sites and every host path were read
directly.

### 4.1 Unchanged: token-parallel Ops

`embedding`, `hyper_connection_broadcast/read/inject`, `bf16_projection`, `attn_input_proj`,
`rmsnorm`, `rope` (per-token positions), `sigmoid_mul`, `linear`, `gdn_gating_packed`,
`gated_rmsnorm`, `ple_decode_rows`, `moe_experts`, `moe_route_count`, the head, and the DFlash
feature tap all take `[.., T]`. Their launch depends on T only, so a ragged round runs the same
kernels at the same dimensions as the uniform round of its class. At C8 these are about 85% of
graph B (MoE 43%, FP8 projections 18%, hyper-connection 14%, BF16 projections, norms, head).

### 4.2 Target-side Ops with row structure

| Op | Today | Change |
|---|---|---|
| `gdn_input_proj_conv_record` | Projection flat over T. Conv kernel grid `(C/256, B)`, one thread per channel walks the row: `column = batch·width + token`, loop to W, zero-fills padding | `starts[b] + token`, loop to `columns[b]`; the zero tail goes. Grid unchanged |
| `gated_delta_net_replay_record_pending` | Grid `(Hv, B, 8)`; chain loop already bounded by `valid_columns[b]`; `RecordAccess::column = batch·width + token`; pending prefix from a device descriptor | Index substitution for inputs, outputs and records; descriptor gains `first_column` |
| `gdn_replay_fold`, `GdnReplayRecords` | Host fold rows; record column `record_outer·width + j` | Row gains `first_column`; absent means `row·width` (27B) |
| `ple_inject_snapshot` | Gate/inject kernels: one CTA per column, row by division; state kernel per row to `valid` | Row from `rows[t]`, local column `t − starts[row]`; snapshot slot `lanes + t`. Grid y becomes T |
| `moe_route` | `valid_columns` + `packed_width`: padding routes from its row's last valid column | A device scalar `live`: columns ≥ live route from column `live − 1`. With no padding it is the decode form |
| `qsa_state_append`, `qsa_selected_attention` | Row = `t / W`, lane = `lanes[row]`; grids depend on T only (reported) | No Op change: call with W = 1, B = T and a per-column lane array (lane −1 for padding); positions as `[1,3,T]`. Add an Op test with repeated lanes; Forward keeps the distinct-lane check on rows |
| `qsa_index_select` | Stream route: one CTA row per group of up to 4 consecutive columns of a row shares that lane's block-key stream (reported) | W = 1 is correct but reads the keys once per token, 2.5–4× the traffic. Needs a group table (below) |
| `speculative_prepare_verify_ids` | `[K+1, B]` | Writes packed ids from fixed-stride drafts and the fixed-stride `verify_ids` echo |
| `argmax(…, columns_per_config)` | Config by `t / width` | Config by `rows[t]`, mask column `t − starts[row]`; padding skipped |
| `speculative_accept_greedy_drafts` | Per-column grids `(·, cols, B)`, per-row walk to `extent`; logits at `(row·cols + col)` (reported) | Per-column grids over packed columns with `rows[t]`; walk reads `starts[row] + col`; fixed-stride outputs |
| `token_logprobs` | Grid `(W, B)`, active iff `slot < counts[b]` | Logits column `starts[b] + slot`; grid `(Wmax, B)` |
| `speculative_select_accepted_hidden` | `hidden[(b·cols + sel[b])]` | `starts[b] + sel[b]` |
| `scatter_bf16_batch` (DFlash features) | Grid `(W, B)`, source `b·W + column` | Source `starts[b] + column`, grid `(Wmax, B)` with the existing early exit |
| `speculative_rollback_token_counts` | Reads the licensed egress | None (fixed-stride egress) |
| Token-mask exchange (`token_masks.cpp`) | Captured per-row id copies at pitch W (reported) | Read ids from the fixed-stride `verify_ids` echo; storage and consumers are already per-row |
| `PleRowFeeder::gather_proposals`, `commit_proposals` | `width`, `row·width + column`, padding gathered too | Per-row lengths; only live columns are read from the table |

**QSA selection groups.** The stream-score cost is the block-key stream of a lane, shared by a
group. At 8K context a group costs under 1 µs per layer; at long context it is the dominant QSA
cost (plan §10 risk 3: 749 µs per QSA layer at 8 lanes and 1M). The Op takes an optional device
group table (first column, count; at most 4 columns of one row), built by the host with the rows.
The grid is sized by a host bound: at most `B + min(B, (T − B) / 4)` groups, since a row needs a
second group only from its fifth column. Empty groups exit. Groups never cross a score chunk: the
chunk boundaries depend on T and the block count only, so the host knows them. The group count,
`Σ ceil(len_b / 4)`, is a real shape cost outside the token model: (8,6,5,4,3,2,2,2) has 11 groups
where uniform W = 4 has 8. The picker's time table absorbs it; the acceptance run must include a
long-context cell.

### 4.3 The drafter

`Dflash::propose` runs, per layer, the grouped dynamic convolution, three projections through
`linear_packed_sequences`, SWA over the context ring, and the MLP; then a residual copy that skips
each row's anchor column, the proposal head over the draft columns, and path selection. Today a
row with a smaller extent saves nothing: every row runs W columns and K hops.

The drafter block takes **the same packed rows as verification**: row b's block is
`[anchor, mask × (len_b − 1)]` at `start[b]`. Drafts are the non-anchor live columns, `T − B` of
them for every class, so the head and the top-k keep static shapes.

| Op | Change |
|---|---|
| `prepare_masked_block` | `starts[b] + i`, `i < columns[b]` |
| `grouped_dynamic_conv` (3 kernels) | Row start from `rows`/`starts` instead of `col % tokens` |
| `swa` | Compile-time per-row token count becomes `Wmax` on a packed call, with per-row base `starts[b]` and `valid = columns[b]`; the tail-zero writes are guarded so they cannot reach the next row. SWA time is flat in K, so the fixed width costs nothing measurable |
| Projections | `linear_packed_sequences` requires T to be a multiple of the sequence width and derives its pass size from it. A packed call needs the aggregate routes with a pass size in columns. Same kernels, column-independent results |
| Residual copy | A gather of the non-anchor live columns replaces the fixed-pitch 2D copy |
| `dflash2_path_select` | Per-row hop count from `columns[b] − 1`; draft column index from `starts[b] − b`; fixed-stride outputs |
| Context ring (`append_pending`, backup/restore) | None: already at `kDflashWidth` pitch with per-row counts |

Drafts are proposals; verification is authoritative. The packed drafter is therefore not required
to be bit-identical to today's (the SWA split plan and the head's pass grouping already vary with
T and B). Its gate is the Op oracles plus acceptance statistics.

### 4.4 Commit and rollback

`commit_prefix` selects each row's accepted PLE snapshot and tail logits at
`starts[b] + count − 1`, scatters `count` DFlash features, undoes token counts from the
fixed-stride egress, and folds GDN records from `first_column`. A rejected row restores its
drafter context from the backup, as today. QSA needs no undo: provisional slots beyond the frontier
are ignored and overwritten, at most `Wmax` per row as at K7 today. KV reservation is already per
row (`draft_room`), and it feeds the picker's caps.

## 5. CUDA Graph strategy

| Option | Graphs at 8 / 12 lanes | Graph memory (1.8 MiB each) | Verdict |
|---|---|---|---|
| **Key (B, T), T = B·(k+1), lengths as device data** | 192 / 288 (today's) | 0.35 / 0.5 GiB (today's) | **Chosen** |
| Key (B, T) for every T in [B, 8B] | 780 / 1,674 | 1.4 / 3.0 GiB | Rejected: free memory after startup is 3.75 GiB at C8 and 3.19 GiB at C12 (§9.8); the replay shows no gain from the extra totals |
| Half-step totals | about 2× | about 2× | Rejected: no replay gain |
| Width classes with padding per row | today's | today's | Rejected: this is today's layout; padding costs full price |
| Two rectangles per round (wide rows, narrow rows) | combinatorial keys | — | Rejected: doubles the row-structured launches; a C1 graph B has 805 kernels and small-kernel latency is a third of the round (§9.9) |

The graph index, `capture_spec_graphs`, the A/B split and the mask-exchange variant are unchanged.
What changes inside a graph is that no launch parameter may depend on a row length. From Section
4: every changed kernel's grid is a function of B, T and `Wmax`. Capture time and memory should be
within noise of today's; the startup report already measures both.

A graph of class k on a per-row leaf serves any allocation, so its drafter and accept kernels are
instantiated for `Wmax`. On a uniform leaf (Flash-Next) they are instantiated for W as today.

## 6. The picker

### 6.1 Allocation

The shared model gives row r an expected token count `1 + Σ_{i<e} q_{r,i}`, with
`q_{r,i} = Π_{j≤i} clamp(1 − c_{r,j}·h_j, 0, 0.995)` (`hop_expected_tokens`). Each factor is below
1, so `q_{r,i}` is strictly decreasing in i. Maximizing `Σ_r E_r` under `Σ_r e_r = N`, `e_r ≤ cap_r`
is then a separable concave problem: taking the N largest marginals over all (row, hop) is optimal
and automatically takes each row's hops in order. That is the greedy rule of `headroom.py`.

Changes to `src/runtime/generation/adaptive_draft.h`:

- `enum class AdaptiveAllocation { Uniform, Budget }` in `AdaptiveDraftConfig`.
- `adaptive_allocate_rows(states, caps, arm, rates, allocation, extents) → Σ E` replaces
  `detail::row_sum_e`. `Uniform` gives `min(k, cap_r)`, today's rule, exactly. `Budget` gives the
  top `B·k` marginals under the caps.
- Arm feasibility: `Uniform` keeps `k ≤ max cap`; `Budget` requires `B·k ≤ Σ cap_r`. A feasible
  budget arm fills exactly, so exploitation rounds have no padding.
- `adaptive_select_k` scores every arm with it; the Program calls it once more for the chosen arm
  to get the extents. One code path for 27B, Flash-Next and Qwen4; no duplicated selection.

The arm table, `AdaptiveBatchKState`, `adaptive_batch_next`, the switch margin (zero on Qwen4) and
the K0-lock ageing are unchanged. At B = 1 the two allocations coincide.

### 6.2 Hazards

The global table `H[law][k][i]` models block drafters, where hop i depends on the block length k.
A budget allocation needs a hop hazard that does not depend on the extent the row ends up with,
which is true exactly for a causal drafter. Add `enum class AdaptiveHopModel { BlockLength, Causal }`:
`Causal` uses the pooled hazard `P_i` (`adaptive_pooled_hazard`) for prediction and for the
request's expected-failure sum, so the content factor `c` stays a ratio of like quantities.
`Budget` requires `Causal`. This is the case the header already describes ("the case rho_k = 1").

Rows that receive few hops observe few: the existing rule covers it. Every round ages every hop of
every participating row, an unreached hop relaxes to a prior that inherits half of the previous
hop's departure, so a row starved after a run of rejections regains hops.

### 6.3 Round time

The round-time table stays per arm and batch size: `T(arm, B, L)`, arm = token class. Uniform and
budget rounds of a class share a bin, which is correct if the decisive experiment holds; if budget
rounds cost slightly more, the bin converges to what is actually run. No token-total regression is
needed: the class set equals the measured set, which also keeps the route steps of Section 2.3
represented exactly instead of interpolated. Measurement rounds use the budget allocation (they
teach only time).

### 6.4 Exploration

Exploration rounds stay uniform: every row drafts the drawn k. Their purpose is hazards free of
selection bias, which requires extents that do not depend on content. Trigger, draw and the
dominated-arm thinning are unchanged. A uniform round with a capped row is the one case that pads.

### 6.5 Reporting

`SpeculativeStats::live_draft_tokens` and `rounds_per_draft` report the row's own extent. The
speculation log already carries `k` (now the class) and `extent` per row, so `headroom.py`-style
replays run on production logs unchanged; `top1` covers the row's extent.

### 6.6 Qwen3.8-27B and Flash-Next

Both keep `Uniform` and `BlockLength`, by leaf trait. Reasons: Flash-Next's drafter is symmetric,
so a row's drafts depend on its block length and the hop marginals are not separable; its helper
round split slices rows at a capture-time column offset (`enqueue_round_chunks`,
`offset = row_offset·width`), which needs uniform rows; 27B runs a different Program with tree
arms; neither artifact is on this machine. A leaf enables `Budget` only with a causal drafter and
no expert helper.

## 7. The decisive experiment

**Question.** Does a real packed ragged round cost what its token total costs?

**There is no measurement of a ragged graph without packed kernels**, and Section 4 shows the
packed kernels are the bulk of the device work. What is cheap is already done: the shape table
(2.1) and the kernel traces (2.2) bound the answer at about +1%. The experiment is therefore the
first implementation stage, cut so that nothing beyond it is written before the result:

- Stage 1 of Section 8: target-side packing, the drafter left rectangular at `Wmax`.
- `Program::force_row_extents` (a qualification hook beside `force_adaptive_arm`) and
  `lanes-time --row-extents e0,…`. `lanes-time` is teacher-forced (one committed token per row per
  round), so every arm does the same work on the same text.
- One added timing: `draft_ms`, from `replay_start_` to `drafts_ready_` (both events exist). The
  compared quantity is `verify_ms = replay_ms − draft_ms`, which removes the stage-1 drafter's
  over-work.

**Protocol.** NVFP4 KV, p-less, 1,024 rounds after 20 warm-up, two interleaved repeats per arm
(the §9.10b method), prose prompts; contexts 4,096 and 32,768 tokens per lane.

| Cell | Uniform arm | Ragged arms (hops per row) |
|---|---|---|
| C8, T = 32 | K3 | (7,5,4,3,2,1,1,1), the replay's most frequent allocation; (7,7,7,3,0,0,0,0), the adverse case |
| C8, T = 48 | K5 | (7,7,7,6,5,4,3,1) |
| C4, T = 16 | K3 | (7,3,1,1) |

**Threshold**, from the shape-penalty rows of Section 2.4 (for (7,5,4,3,2,1,1,1) the widest row
exceeds the mean by 4 columns, so 0.1 ms per column is 0.4 ms, 3.5% of the round):

- **Go:** median `verify_ms` of every ragged arm within 3% of its uniform arm, at both contexts.
- **Stop:** the first C8 arm more than 7% above uniform. The mixed-batch gain is then under about
  5% and uniform content loses.
- **Between:** rerun the replay with the measured excess as the shape penalty; continue only if it
  still shows at least +6% on the half mix and no loss on prose or code.

Also record `draft_ms` at uniform K1–K7: that curve is the packed drafter's predicted cost at
equal draft columns, and it confirms or corrects the 20 µs per column used in Section 2.4.

## 8. Implementation plan

Stage 0 is independent and recommended first. Stages 1–2 are the experiment; 3–5 follow a go.

**Stage 0. Route crossovers (S7b, not this feature).** Extend or re-tune the `hyper_connection`
small route beyond 32 tokens and the `bf16_projection` small-T route beyond 48, and check the FP8
SmallT/GEMM crossover at T = 40–56, by `docs/maintainer/kernel-iteration.md`. Evidence: Engine
round time at C8 K4–K7 and C12 K2–K4. Then regenerate the g5 logs and Section 2.4.

**Stage 1. Target-side packing.**

- Ops (Section 4.2): `gdn_input_proj_conv_record`, `gated_delta_net_replay_record(_pending)`,
  `gdn_replay_fold` and `src/core/gdn_replay_records.*`, `ple_inject_snapshot`, `moe_route`,
  `speculative_prepare_verify_ids`, `speculative_accept_greedy_drafts`, `argmax`,
  `token_logprobs`, `speculative_select_accepted_hidden`, `scatter_bf16_batch`. QSA through the
  W = 1 form in this stage. For Ops the Qwen3.6 family also calls (accept, select, scatter, argmax,
  `token_logprobs`, replay record, fold), the row description is optional and its absence means
  uniform rows of W columns, the convention `valid_columns` and `parent_index` already follow; 27B
  call sites and results do not change.
- Runtime: `forward.h` (`VerifyIngress`, `SubChunk`, egress strides), `verify_impl.h`,
  `speculative_impl.h`, `forward.cpp` (`gdn_mixer`, `ple`, `qsa_mixer`, `moe`), `state.cpp`
  (deferral by `first_column`), `ple_feeder.*`, `frontend/token_masks.*` (id source),
  `program.h` / `speculative_program_impl.h` (`force_row_extents`), `round_timing.*` (`draft_ms`),
  `tools/parity/qwen4/parity.cpp` (`--row-extents`).
- Tests. Each Op test already has an independent oracle and ragged `valid_columns` cases
  (`test_gdn_input_proj_conv_record` FP64 projection/conv/SiLU; `test_gdn_replay_record_pending`
  and `test_gated_delta_net_replay_record` FP64 recurrence; `test_ple` FP64 `oracle_row`;
  `test_moe_route` FP64 softmax/top-k; `test_speculative_round`, `test_argmax`, `test_scatter`
  exact). Add to each: packed cases at Qwen4 shapes (B = 8, T = 32, lengths (8,6,5,4,3,2,2,2) and
  (8,8,8,4,1,1,1,1); B = 12, T = 96) checked against the same oracle per row; tail padding; graph
  replay with lengths changed between replays at fixed (B, T); for the per-row Ops, bit equality of
  a row with its B = 1 call. Gaps to close while there: `speculative_select_accepted_hidden` has no
  B > 1 case; `test_gdn_replay_fold` checks FP64 only for layer 0 row 0 and otherwise compares with
  the snapshot kernel it shares code with; `test_qsa` has no repeated-lane or W = 1, B > 1 case.
- Gate before measuring: with uniform extents, greedy fixed-K CLI text byte-identical to the
  pre-change build at C1, C4 and C8 (the §9.8 method), `dflash-program` and `verify-parity` pass,
  fast unit tests, clang-tidy on the change. Flash-Next compiles; its real suite runs where its
  artifact is.
- compute-sanitizer memcheck on every changed kernel's test (each is an indexing change);
  racecheck and synccheck on the accept walk (arrival counters across CTAs) and on the PLE gate
  kernel (shared-memory reductions).

**Stage 2. Run Section 7. Go / stop.**

**Stage 3. Packed drafter and grouped selection.**

- Ops (Section 4.3): `prepare_masked_block`, `grouped_dynamic_conv`, `swa`, the packed-column
  projection entry in `src/ops/linear`, `dflash2_path_select`; `dflash.cpp` (`propose`, the
  residual gather); `qsa_index_select` group table.
- Tests: FP64 oracles of `test_grouped_dynamic_conv`, the SWA test and `test_dflash2_path_select`
  at packed shapes; Linear oracle at every T the packed drafter can pass (B..8B for B ≤ 12) for the
  drafter's problems; `test_qsa` group-table cases, bit-equal to the rectangular call for uniform
  rows and to per-token calls for ragged ones. memcheck and racecheck on `swa` (shared-memory
  tiles; the guarded tail writes are the new hazard) and on the grouped stream-score kernel.
- Measurements: `lanes-time` ragged arms, now on `replay_ms`, against the Stage-2 prediction;
  the same at 32K and 128K tokens per lane for selection; `dflash-acceptance` (pooled acceptance
  length at least 5.5) and the lanes-bench hop rates unchanged within noise.

**Stage 4. Picker and Program.** `adaptive_draft.h` (Section 6) with `tests/test_adaptive_draft.cpp`
cases: `Uniform` reproduces today's selections on the existing cases; `Budget` against a brute-force
maximum on small batches, caps, ties, infeasible arms; `Causal` hazards; starvation recovery (a row
at zero hops regains them after ageing). `choose_arm` returns class and extents; statistics and log
fields; exploration uniform. `dflash-program` adds forced ragged extents: rejected, partial and
root-only ragged rounds leave complete state byte-identical; the K0 ageing check still holds.
`dflash-engine` and the retained, RAM, SSD and live-tier modes run with the picker free (pending
features and calibration now hold up to 8 columns per row in any class).

**Stage 5. Acceptance** (Engine level, the measurement that accepts or rejects the feature).
lanes-bench through the public Engine, p-less 1.5, 4,096-token prompts, 1,024 outputs per row,
600K pool, C ∈ {2, 4, 6, 8, 12}; content prose, code, half/half, 3:1 and 1:3 (an interleaved token
file from `prompts.i32` and `prompts_code.i32`); arms budget picker, uniform picker (same build,
harness switch), best fixed K; at least five seeds, because p-less text differs between arms by
several percent. One long-context cell (C8, 32K prompts) and one `ninfer-serve` run with eight
concurrent chat prompts of mixed domains. Report total tok/s, per-request tok/s, ms per round by
class and accepted tokens per verified token.

- Accept: mixed sets at least +6% mean total tok/s at C4 and C8 with the paired difference clear of
  zero; no uniform set or concurrency worse than −1%; C1 unchanged.
- Reject: mixed below +3%, or any cell worse than −2% repeatably.

Then the real suite, the `master` gates, and the authorities: AGENTS.md's contract sentence for
this identity, plan §9.13, `docs/cli.md`, `concurrent-inference-architecture.md`, and the changed
Op contracts.

**Size.** About 18 Op contract edits, nearly all index substitutions; four
are structural (the `qsa_index_select` group table, SWA at a fixed maximum width, the packed-column
projection entry, the drafter residual gather). Roughly 3.5–4.5K changed lines including tests:
stage 1 about 1.6–2.0K, stage 3 about 1.0–1.3K, stage 4 about 0.7K, stage 5 and documents about
0.3K. The experiment (stages 1–2) is a little under half of the total.

## 9. Risks, and what would make it not worth it

1. **Homogeneous traffic.** On uniform content the replay gives +0.5% to +5%, and less after the
   route steps are fixed (code at C8: +3.8%). If live batches are not mixed, about 4K lines buy a
   few percent. The speculation log of the live server can answer this before stage 1: replay
   `headroom.py` on it.
2. **Per-request speed is redistributed.** Half-mix replay, per-row tok/s against the best
   batch-wide arm: C8 prose rows −12% to −27%, code rows −2% to +81%; C4 −20%, −12%, +5%, +35%.
   Total throughput is the stated goal, but a user-visible slowdown of some requests under load
   needs an explicit decision. A floor on a row's hops is possible; it is not designed here.
3. **Shape costs outside the token model**: selection groups, GDN depth, the accept walk.
   Predicted at most 1.5% at 8K context; unmeasured at long context until stage 3.
4. **The estimator.** The replay used a discounted survival count with full K7 observations. Live,
   a row observes only the hops it drafts, and the production model is hazard × content factor.
   The gain can be smaller than replayed; stage 5 measures it.
5. **Flash-Next and 27B cannot be run here.** The family Forward and shared Ops change under them.
   Mitigation: uniform rows are index-identical, shared Ops keep their rectangular form, 27B call
   sites do not change, Op tests cover their geometries. Their real suites must run on a machine
   with the artifacts before merge.
6. **Baseline drift.** Stage 0 raises the batch-wide baseline at C ≥ 5. Judge the feature against
   the tuned baseline.
7. **More arm movement per request.** A row's width now changes with its neighbours. Outputs
   already depend on batch composition and verification width; this adds no new class of
   nondeterminism but makes it more frequent.

**Not verified.**

- Launcher and kernel internals of QSA, SWA, path selection, PLE, the accept walk, argmax and the
  token-mask copies come from a delegated read with citations, not from my own line-by-line read.
- That each row's verification result at fixed (B, T) is bitwise independent of the other rows'
  lengths. The contracts say so for QSA attention and the per-row GDN and PLE Ops; I did not check
  every flat kernel for column-position effects. Stage 1's tests should establish it; if it holds,
  "same class, same row prefix, same bits" becomes a strong Engine test.
- The cause attribution of Section 2.3 is from node traces, which the plan warns against for
  ranking routes (§9.10b). The kernel substitutions at T = 40 and T = 56 are unambiguous; the
  magnitudes need Engine round-time confirmation.
- The drafter's 20 µs per column is from node traces at uniform K.
- The aggregate Linear routes at arbitrary T: whether `tools.kdev` must classify the packed-column
  entry as a new route.
- Capture time and graph memory after the change are expected, not measured.
- No long-context measurement of any kind was made for this design.

## 10. Prior art and what it changes here

From memory, not re-read for this design. vLLM's speculative decoding scores proposals by batch
expansion and pads ragged proposal lengths; it never had to make a ragged batch cheap, so it offers
no layout to borrow. BASS (batched speculative sampling) treats ragged accepted lengths with
padding or splitting, the two options rejected in Section 5. SpecInfer and EAGLE-2/3 verify a token
tree in one pass with a topology mask; the 27B tree arm in this repository is that technique, and
its record Ops (`parent_index`) already handle a harder structure than a forest of chains with
different lengths. Sequoia and DySpec choose a tree by expected accepted tokens against measured
cost, expanding nodes greedily by acceptance estimate: Section 6.1 is that rule applied across
requests instead of across tree nodes. SmartSpec (goodput-driven speculation length under serving
load) is the closest to the existing batch-wide picker. SGLang's day-0 build for this drafter is
unpublished (plan §0).

## 11. Extension the layout enables (not in scope)

Row lengths are device data, so a kernel after path selection could split the round's fixed budget
by the drafter's own per-hop confidence instead of by history, and the host would read the lengths
with the drafts. A replay on the K7 logs (`top1` calibrated in-sample to acceptance, the drafter
costed rectangular at K7 at 20 µs per unused column) gives, at C8: prose +3.1%, code +10.4%, half
+14.0%, 6p2c +15.3%, against +1.6 / +4.9 / +12.5 / +16.2% for the history picker with a packed
drafter. It helps most where history cannot separate rows, which is risk 1. The in-sample
calibration is optimistic. Nothing in this design blocks it; it is a second step once per-row
lengths exist.
