# Flash-Next R9700 decode import: register-staged copy and overlap with the other half's Op

Step A lands on branch `flash-next-import-copy` (from `119b7db95`, the merged
`flash-next-mailbox-word`). Step B, the forked import branch, was implemented on
`flash-next-import-overlap` (`8239463a3`, `0d0ae7165`) and is parked (§0). Inputs, all under
`out/sol/gpu-train/import-overlap/`:

- `design.md`: the first design, with the feasibility probe in `probe/` and ISA dumps in `isa/`;
- `review-correctness.md` (H1-H2, M1-M6, L1-L8) and `review-alternatives.md`, both resolved
  below.

This plan is temporary. Once the change merges, its stable content moves into
`docs/maintainer/qwen3.8-flash-next-expert-helper.md` (§12, pipelined rounds; § round timing),
and this file is removed.

## 0. Outcome

- **Step A lands.** It is exact and faster in every measured cell (§3): C1 K5 −0.9%, C4 K5 and
  C12 K2 −0.2%.
- **Step B is parked, not merged.** It passed every correctness gate:
  - the mailbox suite and a forked-capture unwind test;
  - the helper-graph test, including a stalled split ring;
  - `pipeline-check` at lanes 5, 8 and 12, and the helper Engine suites;
  - bit-identity against `119b7db95`.

  It hid the imports as designed (68-78 of 95 per round), but every split cell got slower. The
  fixed-work `lanes-time` A/B (base/cand/cand/base, means of two runs,
  `out/sol/gpu-train/import-overlap/ab-b`) measured:

  | cell | replay | 5090 wait | R9700 busy |
  |---|---|---|---|
  | C12 K2 | 28.604 → 29.168 ms (+2.0%) | 2.24 → 2.95 ms | 20.99 → 22.38 ms |
  | C12 K3 | 33.730 → 34.289 ms (+1.7%) | 3.73 → 4.43 ms | — |
  | C8 K3 | 20.631 → 21.312 ms (+3.3%) | 0.46 → 1.23 ms | 13.32 → 16.39 ms |

  A co-resident import slows the persistent Op by more than the ~30 µs it takes off the R9700's
  chain. Per program:

  | Op | its overlapping import | slowdown, C12 K2 | slowdown, C8 K3 |
  |---|---|---|---|
  | split ring | primary ring's next import, polling for a request that lands about 135 µs later | 20 µs | 47 µs |
  | primary ring | an already-landed split-ring import | 10 µs | 19 µs |

  The probe had measured only copying imports beside a compute-bound stand-in, never a long
  poll beside the real Op.
- **What would reopen Step B.** Evidence that an import variant can run beside the real Op at
  under about 5 µs of Op slowdown per program, for example:
  - a single-wave poller with the copy CTAs launched only once the request has landed;
  - mapped polling confined to CTA 0;
  - forking only the already-landed split-ring import.

  The test is the per-program Op time measured with the end stamp of `8239463a3`. The
  correctness work on that branch (capture unwind, topology check, round-timing chain
  segments, the split cancel and stall tests) carries over.

## 1. Decision

Two commits, measured separately.

**Step A: register-staged import copy (every decode round, exact).**

- **The bug.** `import_packet` copies through `uint4 staged[16]`. HIP's `uint4` is a union-based
  struct that SROA does not promote, so the batch lives in scratch: a 272-byte private segment.
  Every mapped `global_load_b128` then waits for itself before its scratch store, which makes a
  thread's units dependent mapped round trips.
- **The fix.** The copy uses a native `ext_vector_type(4)` batch, templated on the block size, so
  the stride always equals the launch width (M3). The import's ISA must show
  `.private_segment_fixed_size: 0`. That is a hard requirement (M2): a private segment grows a
  hardware queue's scratch on first dispatch, which the forked graphs' new queues would do in
  service.
- **Block size.** Step A measures today's 256-thread shape (five units per thread, one batch)
  against a 128-thread shape (ten units, one batch) and keeps whichever is faster at C1 K5, C4 K5
  and C12 K2. The probe's 4-deep 128-thread variant was faster alone but slower in the serial
  order (M4).
- **Payoff.** This is the only part that helps C1 and C4. The expected saving is about 0.1 ms
  per round at C4.

**Step B: fork the import in split rounds (C10-C12 only).**

- **Topology.** Pipelined round graphs capture each layer's imports on a forked branch with
  per-ring staging. Op X(L) then depends on import X(L) through a graph edge, and the import of
  one half runs while the other half's persistent Op runs.
- **Scope.** The gain is at C10-C12. C5-C8 (the user's 8-agent target included) are 5090-bound in
  the split rounds and gain about 0. C1/C4 decode and every T > 48 round are unsplit and keep
  their single-stream graphs. Their HIP launch stays inside `begin_round` (M5).
- **Expected saving.** About 0.6-0.9 ms per round at C12 K2 (29.6 ms).

Numerics are unchanged (the same Op inputs and outputs), so outputs are bit-identical. The wire
is unchanged; no version bump.

## 2. Evidence

**C12 K2 stamps** (`r9700-import/ab/base-K2-C12`):

- **R9700-bound stretch.** In layers 2-36 the R9700 runs import A, Op A, import B and Op B back
  to back, and the 5090 waits on B in 24 layers. Those waits total 1.77 of the 1.96 ms/round B
  wait.
- **Both imports are ready.** B's import wait is the 6 µs ingress floor; A's is mostly 6-16 µs.
- **Serialized import cost.** About 30 µs per program: ~6 µs ingress and poll, ~19 µs header and
  payload, and the 6.3 µs import → Op gap (`r9700-c4/report.md`).
- **Conversion.** About 55% of R9700 busy time removed at C12 turns into less 5090 wait (the
  route-plane A/B `dd63a98f3`).

**Probe** (`out/sol/gpu-train/import-overlap/probe`, ROCm core-10.0):

- **Real concurrency.** Captured branches of one HIP graph ran concurrently: 128-thread imports
  finished inside the preceding full-grid persistent kernel in 83-91 of 95 programs, and
  256-thread ones in 58 of 95.
- **Spans.** The forked 96-program graph's span was 15-21% below the linear one. The stand-in's
  boundary costs inflate that figure, so the saving above comes from the real stamps instead.
- **Host time.** A forked `hipGraphLaunch` took 109-149 µs of host time, against 5-7 µs for a
  linear one.

## 3. Step A: the copy

- **Kernel.** `copy_units<kThreads, kBatch>` loads `kBatch` units per thread into a native
  vector array before storing any of them.
  - Loads past `units` are clamped to `units - 1`. `units > 0` holds inside the loop, so the
    clamp cannot underflow.
  - Stores are predicated off past `units`.
- **Import.** `import_packet` launches `kImportThreads` threads, and `__launch_bounds__` uses the
  same constant. Each CTA copies `kImportTokens = 4` rows in one batch of
  `4 · 5120 / 16 / kImportThreads` units per thread.
- **Route planes.** The route-plane CTA's bound becomes
  `static_assert((kExpertMailboxDmaTokens - 1) · 40 / 16 <= kImportThreads)` (117 ≤ 128 holds).
- **`store_partial`.** Startup qualification only: it keeps its own 256-thread block and a 16-deep
  batch through the same template, with no scratch.
- **Gates** (the ISA notes of the built code object):
  - `import_packet` and `store_partial` have `.private_segment_fixed_size: 0`;
  - the import's batch issues every `global_load_b128` before its first `s_wait_loadcnt`.

**Result** (`out/sol/gpu-train/import-overlap/ab-a`, fixed-work `lanes-time`, greedy, 4K
prompts, helper on, base `119b7db95`, order base/256/128/128/256/base, means of two runs):

| cell | base replay | 256 threads | 128 threads |
|---|---|---|---|
| C1 K5 | 10.367 ms | 10.273 ms (−0.9%; 5090 wait −0.10 ms) | 10.289 ms |
| C4 K5 | 19.411 ms | 19.378 ms (−0.17%) | 19.384 ms |
| C12 K2 | 28.594 ms | 28.545 ms (−0.17%) | 28.582 ms |

The 256-thread shape is no slower anywhere and fastest everywhere, so Step A keeps it
(22 VGPRs, no private segment). The C4 gain is smaller than estimated: the link, not the
dependent loads, bounds the payload there. Whether the fork needs 128-thread CTAs for
co-residency is decided in Step B by `import_hidden`; a 128-thread instantiation would then serve
the split graphs only.

## 4. Step B: the forked import branch

### 4.1 Topology

These rules apply to split shapes only. Unsplit graphs are unchanged.

| node (layer L, ring X ∈ {A = primary, B = split}) | branch | depends on |
|---|---|---|
| `import_packet(X, L)` | import branch | the previous import (branch FIFO) and Op X(L−1) (edge `consumed[X]`, from L ≥ 1) |
| `moe_helper_experts(X, L)` | `stream` | the previous Op (stream FIFO) and import X(L) (edge `imported[X]`) |
| `round_end` | `stream` | everything: the branch joins through the last `imported[B]` |

- **Overlaps.** Import B(L) runs during Op A(L), and import A(L+1) runs during Op B(L).
- **Writers.** Imports stay serialized, so one import leader at a time writes the failure line.
  Ops stay serialized, so the workspace is shared and responses are published in order.
- **Liveness.** It holds under every linearization: each import's request depends only on
  responses its graph ancestors publish (review-correctness, "liveness").
- **Capture.**

```
HipGraph graph(stream);
CaptureBranchJoin join(import_branch, stream);  // H1: joins the branch on unwind
fork.record(stream); fork.wait(import_branch);
for L, X: [L > 0: consumed[X].wait(import_branch)]
          import(X, L) on import_branch; imported[X].record(import_branch); imported[X].wait(stream)
          Op(X, L) on stream; consumed[X].record(stream)
join.release(); round_end on stream; graph.instantiate()
```

- **Topology check (M1).** Capture's "wait adds to the dependency set" semantics carries the
  single-writer rule. After capture, the constructor therefore walks the captured graph
  (`hipGraphGetNodes`, `hipGraphNodeGetDependencies`) and throws unless:
  - each import kernel node depends on exactly the previous import and its ring's previous Op;
  - each Op depends on exactly its import and the previous Op.

  This runs once per shape at startup. `round_sides` additionally requires each import to start
  after the previous import's `import_acquired`, which is runtime evidence of branch FIFO.

### 4.2 Capture unwind (H1)

A host throw between the fork and the join leaves branch work unjoined. `hipStreamEndCapture`
then returns `hipErrorStreamCaptureUnjoined`, and `~HipGraph` terminates today. Two changes fix
it:

- **The guard.** A `CaptureBranchJoin` guard records an event on the branch and waits on it from
  the origin when it is destroyed without `release()`, so the abandoned capture ends joined.
- **The abandon path.** `HipGraph`'s abandon path also accepts `hipErrorStreamCaptureUnjoined`
  and destroys any graph it returns. With the guard the branch is already joined, so ending the
  origin's capture also ends the branch's.

`import_branch` and the events are declared before `graphs`, so they are destroyed after them.

### 4.3 Staging and fences

- **Per-ring staging.** `RingStaging {x, ids, weights, count, publication}`, one per ring.
  `staging[B]` is sized for the split capacity, zeroed with the rest (L4), and counted in
  `device_bytes()`.
- **Write fence.** Import X(L) writes `staging[X]` only after Op X(L−1) completes. That Op is the
  last reader: it reads `*tokens` and `*signal_value` at entry and `x/ids/weights` throughout.
- **Read fence.** Op X(L) reads only after import X(L) completes, through the graph edge.
- **Workspace.** It stays shared: Ops are FIFO on `stream`.

### 4.4 Launch placement (M5)

The forked `hipGraphLaunch` costs 0.11-0.15 ms of host time, so it moves behind the first CUDA
launch.

- **Split rounds.** `begin_round` begins the mailbox and launches only unsplit graphs. For a split
  shape, `launch_round()` launches the graph after the first CUDA work is queued. For an unsplit
  round `launch_round()` is a no-op, which keeps the call sites uniform.
  - `speculative_impl.h`: after graph A's launch, before the draft wait. The drafter keeps layer
    0's request more than 1 ms away.
  - `verify_impl.h` (eager): after the layer-0 `enqueue_layer_loop` segment, before the gather.
- **Plain decode.** Width 1 is never split, so plain decode keeps the cheap launch in
  `begin_round`.
- **State machine.** An `enum class RoundLaunch { Idle, Begun, Launched }` tracks the round.
  `finish_round` checks it before `mailbox.finish()` and throws inside its try, so
  `cancel_and_drain` cancels promptly (L3). `cancel_and_drain` and `~ExpertHelper` reset it.

### 4.5 Op end stamp and round timing (H2, L1, L2)

- **Why.** With hidden imports, `import_acquired` → next `import_start` no longer measures the
  serial chain: the old formula would silently count the hidden copy and drop the Op.
- **Stamp.** `MoeHelperCompletionSignal::end_stamp` is a transport stamp. The last workgroup
  stores `wall_clock64()` there with a relaxed system-scope store just before the signal's
  release, which orders it. Without a signal, nothing is stamped. `publish_packet` stamps the
  same way at T > 48 (L8). `ExpertHipPacketTimes` gains `op_end`.
- **Definitions.** For program p, with P the previous program and n the next one in publication
  order, the round end standing in for n after the last program:
  - `end(p) = max(op_end(p), import_start(n))`;
  - `hip_wait(p) = import_acquired(p) − max(import_start(p), end(P))`, clamped at 0;
  - `hip_busy(p) = end(p) − max(import_acquired(p), end(P))`;
  - `hip_lead` = the first program's wait, as today;
  - `import_hidden(p) = import_acquired(p) ≤ end(P)`.
- **Properties.**
  - The sums telescope, so span = lead + Σ wait + Σ busy holds exactly. The `round_timing.h`
    comment stays true.
  - In unsplit rounds, and in split rounds without overlap, `end(P) = import_start(p)`. Every
    value then equals today's exactly.
- **Consumers.**
  - The adaptive-residency criticality gate (`expert_movement.cpp:150`, `:273`) and the
    `busy_r9700_ms` / `wait_r9700_ms` telemetry (speculation log, `docs/serving.md`, parity) read
    these values.
  - **Stated behaviour change:** in split rounds whose imports are hidden, R9700 busy drops by
    the hidden copy, which is no longer on the R9700's serial chain. The gate, which asks "is the
    R9700 the bottleneck", then sees the R9700 as it actually runs. It may close in some
    C10-C12 epochs where it opened before.
  - Static residency (the default) is unaffected. `docs/serving.md` and the helper doc describe
    the new meaning.

### 4.6 Ordering, deadlines, abort and poison

- **Movement.** Bank-entry writes are queued on `stream` between rounds. Graph launch orders every
  root, the branch's included, after earlier launch-stream work.
- **Copies.** x4 readbacks and bank copies stay unordered against both branches, as today.
- **Prefill** keeps its eager path.
- **Deadlines and the watchdog.** The 5 s import deadline still runs from each import's start. The
  host watchdog is unchanged.
- **Joins.** Joins on `stream` cover every graph node, so no branch work outlives the round.
- **Stalls and cancellation.** A stalled ring costs one deadline. Later imports drain on
  `failed()`, and their Ops run with N = 0.
- **Queue sharing (M2).** If the runtime puts the branch on a hardware queue that `stream`
  shares, it may linearize import B(L) before Op A(L). Liveness holds, but the gain is lost. The
  A/B's 5090 B wait detects it.

## 5. Composition with `flash-next-mailbox-word`

- **Order.** This branch is based on it.
- **Publication word.** The staged `publication` word moves into `staging[X]`, and the Op stores
  it unchanged.
- **Kernels.** The word plan's classification, ingress hoist and `fail()` single-writer rule are
  untouched. Imports remain serialized in every graph.
- **ISA checks.** The word plan's §9.2 check and this plan's §3 gates run on the same kernel.

## 6. Change set

- **Step A:** `src/core/expert_mailbox.hip` (`copy_units`, `import_packet`, `store_partial`, the
  comments).
- **Step B:**
  - `src/core/hip_device.{h,cpp}`: the capture unwind, and graph inspection for the topology check.
  - `src/core/expert_mailbox.{h,hip}` and `expert_mailbox_protocol.h`: `op_end` and the
    `publish_packet` stamp.
  - `include/ninfer/ops/moe_helper_experts.h` and `src/ops/r9700/moe_helper_experts.hip`:
    `end_stamp`.
  - `expert_helper.{h,cpp,hip}`: staging, branch, events, capture, topology check, `launch_round`
    and `RoundLaunch`.
  - The `speculative_impl.h` and `verify_impl.h` call sites.
  - `round_timing.{h,cpp}`.
  - Docs (`docs/serving.md`, the helper doc).
  - Tests: `test_round_timing.cpp`, `test_flash_next_helper_graph.cpp`,
    `test_moe_helper_experts.hip`, and the mailbox test (L6).

## 7. Verification

**Step A.**

1. The dual `-Werror` build and `run-clang-tidy.py --changed`.
2. The ISA gates of §3.
3. The mailbox suite under `guard.sh` `guarded`, with one added mapped case whose N ≡ 2 (mod 4)
   exercises the batch tail exactly (L6).
4. The helper graph test and the helper smoke.
5. Speed: `lanes-time` fixed work at C1 K5, C4 K5 and C12 K2, with base / 256 / 128 alternating
   and n = 2 per arm. Keep the shape that is no slower anywhere and faster where the import is
   critical.

**Step B.** First an independent code review, then:

1. The build, tidy and CPU tests (`test_round_timing`).
2. The Op test with `end_stamp`.
3. The mailbox suite.
4. The helper graph test, with:
   - split shapes added to the cancel and host-exception-reuse loops;
   - a split case where only ring A publishes from layer L on, expecting Deadline at ring B,
     layer L, then poison and refused reuse;
   - a throw injected before `launch_round` (M6);
   - `import_hidden` and the startup `nonrecord` bytes at the widest configuration
     (`--lanes 12`, width 8), reported, not asserted (L5, M2).
5. `pipeline-check` halves exact at lanes 5, 8 and 12.
6. The helper Engine smoke and suite.
7. Identity: decode-forced, static residency, fresh process per cell, at C1 K5, C4 K5, C8 K3 and
   C12 K2/K3. Tokens and logits must be bit-identical.
8. Speed: `lanes-time` at C12 K2 and K3, C8 K3 and C4 K5, in the order base / cand / cand / base.
   - At C12, the primary criterion is the 5090 wait (±0.06 ms repeatable) plus `import_hidden`.
     Replay must not regress on the arm means.
   - C4 and C8 must not regress.
   - Movement-gate epochs are compared separately, with adaptive residency (H2).
