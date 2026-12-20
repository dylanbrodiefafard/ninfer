# Shared adaptive draft picker: settled relative round cost (plan, 2026-12-20)

Status: designed, not started. It replaces the round-time half of the shared online picker
(`src/runtime/generation/adaptive_draft.h`). Four identities share that picker: Qwen3.8-27B,
Qwen4-35B-A3B, Flash-Next with the expert helper, and Mistral 5 Nano. The user chose this over a
per-identity batch-size table (user decision, 2026-12-20): adaptive drafting must choose well for
any model without per-model constants.

When the change lands, this plan is removed. Its stable content moves into `adaptive_draft.h`,
`docs/maintainer/concurrent-inference-architecture.md`, `docs/cli.md` and the AGENTS.md contract
sentences listed in Section 2.9.

## 1. Problem and payoff

From eight lanes on, Nano's online picker drafts in 16-25% of rounds when it should almost never
draft (`plans/mistral5-nano.md@7093d671d`, Section 9.8):

- C12 adaptive measured 695-828 tok/s over five runs, and 724-777 with adjacent timing probes.
- The S10 ladder's four-hour twelve-lane stage ran at 590-640 tok/s.
- The picker's own no-drafting arm runs at about 880 tok/s in the same mode.
- At C1-C4, adaptive is 2-6% below the best fixed arm (C2: 369 against 394).

Expected payoff:

- C12: about 870-880 tok/s (+6% to +27%).
- C8: from 717 to about 760.
- C1-C4: +1-6%.

The other three identities must not regress (Section 2.8). The risk is medium: four identities
share the code, and the per-request state stored in continuation images changes layout. The size
is about one week.

Rejected alternatives:

| Not doing | Why |
|---|---|
| Normalizing absolute round times for expert misses (helper-mode `AdaptiveTailTiming`) | Drafting at C12 loses because it raises the miss rate of its own regime. Normalizing to the incumbent's miss baseline compares arms at the wrong regime's miss rate. It also needs a per-model seconds-per-miss constant (`kSecondsPerTailMiss`). |
| A Nano batch-size table (FX1-style) | Rejected by the user. This design makes it unnecessary. |
| Tuning the current picker's constants (exploration rate, thinning, slope) | That treats symptoms: single-round probes are biased by spill (Section 2.1), whatever the rate. |

Correctness note: the picker's per-request state (`AdaptiveDraftState`, and Nano's
`MtpLaneState`) is memcpy'd into continuation images. This change shrinks it. The SSD tier format
identity must therefore change, and the retained, RAM, SSD and live-suspension suites must rerun.

## 2. Design

### 2.1 What the logs actually show

Sources:
- `profiles/bench/s8-picker-20261220/chain-c12-{1,2,3}.log`: picker traces with one `PICK` line per
  decision (K0 stretches subsampled). These are the adjacent-timing-probe runs; the plan calls the
  diagnostic trace "not kept", but these logs hold equivalent traces.
- The `diag`, `adaptive` and `chain-*` server JSONL files: per-request `rounds_per_draft` and
  `accepted_per_position`.
- Setup: Nano C12, 20 spares, p-less T1.5, a wave of identical 288-token prompts.

| Claim in plan 9.8 | Verdict from the logs |
|---|---|
| Round times drift about 2.5x with cache state as requests diverge | **Partly.** Drafting arms drifted: K1's Measured cell went from 19.2 ms (L=385) to 48 ms (L=650); K2's from 17.9 ms to 50-53 ms (2.8-3x). K0 was not measured in that span. Its later regime value is 12.5-14.5 ms, only **1.4-1.6x** its L=385 value of 8.9 ms. So the *ratio* between arms changed (K2/K0 went from about 2.0 to about 3.5). A common multiplicative normalization would not have fixed this. |
| The shared L-slope extrapolated the stale K0 cell to 24-36 ms | **Confirmed.** K0's estimate rose from 8.9 ms to 35-37 ms over L 650-940 with no K0 observation. |
| K0 measured about 13 ms when it ran late | **Confirmed in the K0 regime** (12.5-14.5 ms from L of about 1,780; 1-second intervals 784-996 tok/s, mean about 880). |
| Drafting rounds raise the next rounds' cost | **Confirmed, and larger than stated.** The two K0 probe rounds taken *inside the K1 regime* (L of about 1,430 and 1,552) measured **about 23.6 ms and about 21 ms**: 1.7-1.8x the K0 regime value at the same content. These are inferred from the estimate updates: the Provisional min rule at n of about 0.69, then a Welford step at n of about 1.7. Even with fresh measurements, K0 looked worse than K1 (12/23.6 = 0.51 against 20/30.5 = 0.66 tokens/ms), which is why the picker stayed on K1 until L of about 1,760. |
| The acceptance side is fine | **Confirmed.** The picker's E at 12 rows was 20.0 for K1, 25 for K2 and 28.5 for K3. Measured depth-1 acceptance was 514/737 = 0.70 (diag run). |

The likely mechanism, which is plausible but not proven:
- A drafting round at C12 promotes up to 20 records per MoE call x 28 calls (up to 1.8 GB). Each
  promotion evicts a record on the D2H stream.
- Nano's round timer stops at the packet's host sync (`program.cpp:528-534`), so a round's trailing
  evictions are charged to the *next* round. That round's promotions take spare slots those
  evictions free (`spare_slots_`, oldest freed first).
- In a steady regime the received and left-behind costs cancel. Across an arm change they do not.

**Conclusion.** Three distinct defects, each sufficient to cause over-drafting:
- **(a)** Stale cells are extrapolated along a slope fitted to other arms' drift.
- **(b)** Single-round measurements across an arm change are biased by the previous regime's
  spill. Pool probes and adjacent timing probes are both single rounds, which is why the probes did
  not help.
- **(c)** Re-probing a stale arm is thinned when its stale estimate says "dominated". A wrongly
  high estimate is therefore never corrected, because it is never re-measured.

### 2.2 Principle

The quantity to maximize is the *regime* rate of an arm: published tokens per second while the
batch runs that arm. Its time part should be estimated:

1. **From settled rounds only.** Skip the first m rounds after any change of arm or batch size, and
   after any prefill or mixed step. Under the one-round spill model, a round's measured time is
   base(k_t) + spill(k_{t-1}), so rounds 2..n of an n-round block measure base_k + spill_k, which
   is exactly the regime cost.
2. **Relative to the incumbent, close in time.** Store each arm's log cost relative to the others.
   Track the common, fast-moving level through the incumbent's own rounds. Drift common to all arms
   (context length, batch composition, cache divergence, clocks) then cancels in the decision.
3. **With uncertainty that grows while an arm is not measured.** Probe when the optimistic estimate
   could beat the incumbent. A stale arm's estimate never moves along someone else's slope. Its
   *uncertainty* grows, and that alone triggers re-measurement, sooner for near-ties and later for
   clearly dominated arms.

The acceptance model (per-request hop hazards, the engine-global pooled table, content-neutral pool
probes) is kept unchanged. Only the time side and the incumbency/probing logic are replaced.

### 2.3 Estimator

Notation, per **cell** c = (batch size C, length bucket b):
- buckets b: [0,4K), [4K,16K), [16K,64K), [64K,256K), [256K,inf), keyed by the batch's longest
  committed length;
- arms: the captured arm ids within the ceiling;
- reference arm r: the smallest captured arm. It is 0 on Nano and Qwen4, and 3 on the 27B.

State per cell:
- `incumbent` j;
- level `s`: log seconds of j's settled round, with variance `P_s`;
- noise `w` = sigma_eps^2: the variance of a settled round's log time around the level;
- for every arm k: offset `delta_k` (log cost relative to r, with delta_r = 0) and `V_k` =
  Var(delta_k - delta_j), the uncertainty *relative to the incumbent* (V_j = 0);
- an innovation ratio `g` (starts at 1);
- `rounds`, `last_probe`, and an EWMA of the fraction of time spent in probes, `probe_share`.

Program-wide state:
- the previous round's (cell, arm);
- `age`: settled-round eligibility counter;
- `m`: settle rounds, adaptive in [1,8], starting at 1;
- the post-return excess table `excess[0..8]`;
- the active excursion, if any.

**Per observed round** (rows C, arm a (the verify width the round actually executed), seconds t,
length L, timing sample):

```
if C, bucket or a differ from the previous round, or an interruption was noted:  age = 0
else age += 1
if sample == KvCopyOverlap or t <= 0:  return            # neither timed nor aged further
y = ln t
if age < m:  record y - s into excess[age] when this is a return to the incumbent; return
# settled round in cell c
for each arm k != j:  V_k += q0 * clamp(g, 1, 64)        # time update: staleness grows
P_s += q_s
if a == j:                                               # incumbent: track the common level
    e = y - s;  s += alpha_s * e;  w = (1 - beta) w + beta e^2
    P_s = (1 - alpha_s) P_s  (floored at w * alpha_s / (2 - alpha_s))
else:                                                    # inside a probe block
    excursion.sum += y;  excursion.n += 1                # folded in at block end (below)
```

**At the end of a probe block** of arm k (n settled rounds, mean ybar):

```
pred = s + delta_k - delta_j
R    = w / n + P_s
S    = V_k + R
K    = V_k / S
e    = ybar - pred
delta_k += K e;  V_k = (1 - K) V_k
g = (1 - beta_g) g + beta_g * (e^2 / S)                  # innovation ratio: drift faster than q0 raises q
```

**On an incumbent change** j -> k (offsets are relative to r, so they do not change):

```
for i not in {j, k}:  V_i += V_k
V_j = V_k;  V_k = 0;  s += delta_k - delta_j;  P_s += V_k(before)
```

Then age = 0 from the arm change.

**Adapting m** (the settle length, model-agnostic):
- After every return to the incumbent, `excess[a]` is an EWMA of (y - s_before_excursion) at age
  a = 0..8.
- m = 1 + the largest a < 8 whose excess exceeds max(0.02, 2 sqrt(w / n_a)).
- m only grows, re-evaluated every 32 returns.
- A dense model keeps m = 1 (its excess is noise). Nano will show the length of its eviction
  backlog directly.

**Cold start and transfer.** A cell's first use takes each delta_k from the nearest cell (same C
first, then adjacent C, then adjacent bucket) that has measured it, with variance
V + 0.05^2 (|dC| + 2 |db|). With no source:
- delta_k = 0.5 ln((k_eff + 1) / (k_r + 1)), where k_eff is the arm's verify columns minus one;
- V_k = 0.6^2.

Helper-mode Flash-Next seeds delta_k from its FX1 priors (`picker_prior::seed_helper`, converted
from seconds ratios to log ratios) with V = 0.1^2.

**Constants**: generic, no per-model input.

| Constant | Value | Rationale |
|---|---|---|
| z (optimism) | 2.0 | about 2.5% one-sided miss probability for a probe-worthy arm |
| alpha_s | 1/8 | the level follows drift within about 8 rounds |
| beta, beta_g | 1/32 | noise and innovation memory |
| q0 | 0.05^2 / 256 per settled round | a 5% relative-cost drift per 256 rounds at g = 1 |
| q_s | w / 64 | lets the level forget |
| sigma_target | 0.03 | block precision: n = clamp(ceil(w / sigma_target^2), 2, 16) |
| N_gap | 32 rounds between probes in a cell (0 while any arm has V_k >= 0.25) | bounds probe density |
| budget | probe_share <= 4% of a cell's time (unknown arms exempt) | hard cap on exploration cost |
| eps_sw | 0.01 + switch_seconds / e^s | the Program's switch margin, converted to relative |

### 2.4 Decision rule (each round, `adaptive_decide`)

1. **Excursion in progress?** Continue it unless any of these holds:
   - its cell changed, so abort and discard;
   - n settled rounds are done, so fold the block in (Section 2.3) and go to step 3;
   - early stop: after at least 2 settled rounds, using the running posterior,
     E_k exp(-(delta_k' - delta_j) + 2 sqrt(V_k')) < E_j. Even the optimistic estimate loses, so
     fold the partial block in and end it.
2. **Content-neutral pool probe** (unchanged semantics, hazard learning only). A hash of the
   Program-wide decision counter fires 1 round in 32. It draws a uniform captured arm within the
   cap, thinned to 1 in 8 when its posterior-mean rate is below 0.75 x the incumbent's. It runs one
   round, role `PoolProbe`. Its timing is never settled (age 0), so it does not feed the cost model.
3. **Select.** E_k = `row_sum_e` (the existing per-row hazard model and caps).
   score_k = E_k exp(-(delta_k - delta_j)), and score_j = E_j.
   - **Switch** to argmax_k score_k if it beats score_j (1 + eps_sw) and V_k <= 0.15^2 (a measured
     arm). Role `Selected`.
   - **Probe**: optimistic opt_k = E_k exp(-(delta_k - delta_j) + z sqrt(V_k + w/n)). If
     max_k opt_k > score_j (1 + eps_sw), and rounds - last_probe >= N_gap, and the budget allows,
     start an excursion of arm argmax opt_k. Its length is m + n rounds, role `TimingProbe`: its
     rows feed request evidence, not the global hazard table, as the existing `TimingProbe` role
     already defines.
   - Otherwise run the incumbent.
4. **At an excursion's end**, if the probed arm now meets the switch test, it becomes the incumbent
   immediately. There is no return round, which saves two transitions.

The batch arm stays one arm per round, clamped to the rows' caps by the existing
`adaptive_clamp_arm`.

### 2.5 Behavior in the three hard cases

- **Stale arms and non-stationarity.** A stale arm's offset is held. Its uncertainty grows at
  q0 g per settled round, and g rises when probes keep surprising the model (fast drift phases).
  On the 9.8 trace:
  - K2 became incumbent at L of about 400, correctly: its 18 ms bought 25 tokens against K0's
    9.5 ms for 12.
  - As K2's level rose, K0's prediction rose with it, but only through the common level: about
    25 ms when K2 reached 50 ms (the truth was 13).
  - The score gap was then about 0.04 in log rate. With V growing by about 1e-5 per round, z sqrt(V)
    covers that gap within about 10-30 rounds, so N_gap binds: a K0 block runs within 32 rounds.
  - Its settled rounds measure about 13-15 ms, which updates the offset by about -0.6, and K0 wins
    by about 70%.
  - So the switch to K0 comes at L of about 450-500 instead of about 1,760.
- **Cross-arm effects.** Settled-only timing removes the one-round spill exactly, and the adaptive
  m removes longer backlogs. The case that remains is cache *content* adapted to the incumbent,
  where a probe arm runs in a cache shaped for someone else. It biases toward the incumbent
  (stickiness), not toward a wrong sign, and the next reverse probe in the new regime corrects it.
  The qualification measures whether it matters (Section 2.8, step 1).
- **Models without expert caches** (27B dense, 35B-A3B with every expert resident).
  - m stays 1, because the post-return excess is noise.
  - w is small (graph replays vary 1-2%), so n = 2.
  - g stays near 1, so dominated arms are re-probed every few thousand rounds and near-ties at most
    every 32.
  - The decision is the same argmax E[Y]/T as today.
  - The visible differences: (1) no cross-batch-size line transfer at cold start (neighbour-offset
    transfer replaces it); (2) the L-slope is replaced by length buckets plus the level. The 27B at
    C1 also moves from per-request incumbency (`adaptive_seed_live_k` / `adaptive_draft_next`) to
    the per-cell incumbent. Engine-level timing knowledge then persists across requests, while
    acceptance evidence stays per request.

### 2.6 Exploration cost (worst realistic case, Nano C12)

| Item | Value |
|---|---|
| Log-rate gaps to K0 (at K0's ~880 tok/s) | K1 0.30, K2 0.44, K3 0.55 |
| Re-probe interval at g = 1: about gap^2 / (4 q0) | K1 about 2,300 rounds, K2 about 4,900, K3 about 7,700 (30-100 s) |
| One K1 probe | m + n of about 2 + 11 rounds x about 30 ms, at a 26% rate deficit: about 0.1 s lost per 30 s |
| Total exploration loss | about 0.5% before early stopping, which usually ends dominated blocks after 2-3 settled rounds |
| Pool probes (hazards) | about 1 drafting round in 340 at about 3x cost: about 0.6% |
| Near-ties | at most every N_gap = 32 rounds, but they cost almost nothing |

The 4% budget caps pathological cases.

### 2.7 Data structures, API and integration points

New header **`src/runtime/generation/adaptive_round_cost.h`**: the cost estimator and decision
rule (Sections 2.3 and 2.4).
- `adaptive_draft.h` keeps the request-evidence and hazard model: `AdaptiveHopRates`,
  `adaptive_*_hazard`, `hop_expected_tokens`, `row_sum_e`, `adaptive_record_round`,
  `adaptive_turn_prior`, the pool-probe hash.
- Its header text "Round time" (lines 56-83) moves to the new header and is rewritten.

```cpp
inline constexpr std::uint32_t kAdaptiveLengthBuckets = 5;   // [0,4K) [4K,16K) [16K,64K) [64K,256K) [256K,inf)

struct AdaptiveCostCell {
    std::uint32_t incumbent = kAdaptiveNoArm;
    double level = 0.0, level_var = 0.0;                      // s, P_s (log seconds)
    double noise_var = 0.01;                                  // w; prior sigma 10%
    double innovation = 1.0;                                  // g
    std::array<double, kAdaptiveTBins> offset{};              // delta_k (log, relative to the reference arm)
    std::array<double, kAdaptiveTBins> offset_var{};          // V_k = Var(delta_k - delta_incumbent)
    std::array<bool, kAdaptiveTBins> seeded{};                // offset holds a prior or evidence
    std::uint64_t rounds = 0, last_probe = 0;
    double probe_share = 0.0;
};

struct AdaptiveExcursion {
    std::uint32_t cell, arm, planned, settled;
    double sum_log;
    AdaptiveRoundRole role;                                   // TimingProbe
};

struct AdaptiveRoundCost {                                    // one per Program; engine state, never request or image state
    std::array<AdaptiveCostCell, kMaximumConcurrency * kAdaptiveLengthBuckets> cells{};
    std::uint32_t last_cell = ~0U, last_arm = kAdaptiveNoArm, age = 0, settle_rounds = 1;
    std::array<double, 9> excess{};
    std::array<double, 9> excess_weight{};
    std::optional<AdaptiveExcursion> excursion;
};

struct AdaptiveDecision { std::uint32_t arm; AdaptiveRoundRole role; };

[[nodiscard]] AdaptiveDecision adaptive_decide(AdaptiveRoundCost&, AdaptiveHopRates&,
    std::span<const AdaptiveDraftState* const> rows, std::span<const std::uint32_t> row_caps,
    std::span<const std::uint32_t> captured_arms, std::uint32_t length_tokens, float switch_seconds);
void adaptive_observe_round(AdaptiveRoundCost&, std::uint32_t rows, std::uint32_t executed_arm,
    float seconds, std::uint32_t length_tokens, AdaptiveTimingSample);
void adaptive_note_interruption(AdaptiveRoundCost&);         // a prefill step or mixed round ran
void adaptive_seed_offsets(AdaptiveRoundCost&, std::uint32_t rows, std::span<const double> log_ratios,
                           double variance);                  // Flash-Next helper FX1 priors
```

**What each Program reports.** Nothing new beyond what it already has, plus one call: rows, the
executed arm, round seconds (wall or graph replay, as today), length, the timing sample, the
captured arms and its switch seconds, and `adaptive_note_interruption` after each prefill step or
mixed round.

**Removed** (superseded, no compatibility kept):
- `AdaptiveRoundTimeState`, `AdaptiveRoundTimeModel`, `AdaptiveTimeSource`/`Estimate`,
  `AdaptiveBatchKState`;
- `pooled_slope`, `cell_*`, `own_line`, `modelled_seconds`, `observe_cell`, `adaptive_round_time`;
- `AdaptiveTailTiming`, `adaptive_seed_time`, `adaptive_observe_round_time`,
  `adaptive_probe_chain`, the time-based parts of `adaptive_explore_k`;
- `choose_arm`, `adaptive_select_k`, `adaptive_select_batch_k`, `adaptive_batch_next`,
  `adaptive_seed_live_k`, `adaptive_draft_next`, `adaptive_assign_live_k`;
- the `live_k` / `measuring` / `rounds_at_k` fields of `AdaptiveDraftState`. The live arm is
  reported through `SpeculativeStats::live_draft_tokens` only;
- `picker_prior::kSecondsPerTailMiss`.
- Recommended in the same change: the MTP pooled Beta model (`alpha`/`beta`/`r_seen`,
  `expected_tokens`, `adaptive_observe_hops`). Only the disabled 27B MTP path reaches it
  (`qwen3_6 Program::hop_rates()` returns null for MTP), and the hop model already covers causal
  drafters (rho = 1).

**Integration**:

| Program | Change |
|---|---|
| Nano, `src/targets/mistral5/impl/runtime/program.cpp` | `choose_drafts` (451-482) calls `adaptive_decide`; `resolve_speculative` (566-574) calls `adaptive_observe_round`; `prefill_step` (343) calls `adaptive_note_interruption`. In `program.h`, `adaptive_batch_` and `adaptive_time_` become `runtime::AdaptiveRoundCost adaptive_cost_`, and `kAdaptiveSwitchSeconds` stays 0. |
| Qwen4, `src/targets/qwen4/impl/runtime/speculative_program_impl.h` | `choose_arm` (70-115): one `adaptive_decide` for both leaves, deleting the `NINFER_QWEN4_LEAF_EXPERT_HELPER` split. `resolve_round` (258-271): drop the tail normalization and observe the replay seconds. `program.h:520-522`: replace `adaptive_time_`, `adaptive_tail_`, `adaptive_batch_`. `src/targets/qwen3_8_flash_next/impl/picker_prior.h::seed_helper` seeds offsets. Prefill steps call `adaptive_note_interruption`. |
| Qwen3.6, `src/targets/qwen3_6/impl/runtime/program_impl.h` | MTP batch path (5190-5240, 5310-5315, 5370-5420) and DFlash path (5500-5545, 5640-5650, 5740-5800): one `adaptive_decide` per round at every C, C1 included. Observe with the executed arm. A mixed round (`owner != nullptr`) calls `adaptive_note_interruption` instead of only skipping the observation; `!transfers_idle` passes `KvCopyOverlap`. `program.h:537`: the member. |
| Continuation images | Nano `MtpLaneState`, the Qwen4 DFlash lane and the 27B request state shrink. Bump the SSD tier format identity; rerun retained/RAM/SSD/suspension suites. |
| Tests | Rewrite the round-time and selection parts of `tests/test_adaptive_draft.cpp` (Section 2.8), update `tests/test_kv_disk_cache.cpp:6022`, keep the hazard tests. |

### 2.8 Qualification plan

**Step 0: unit tests** (CPU, deterministic, simulated round-time models):
1. *Drift (the 9.8 trace)*: C12. K2 is the best arm at first (18 against 9.5 ms). Then K2's cost
   rises 2.8x and K0's 1.45x over 300 rounds. Pass: the incumbent is K0 within 150 rounds of the
   crossover.
2. *Spill*: each arm k leaves spill c_k on the next round. The costs are chosen so that single-round
   estimates pick the wrong arm and regime costs pick the right one. Pass: the right arm is
   incumbent after warm-up, and m converges to 1 for a one-round spill and to 3 for a three-round
   decaying spill.
3. *Stationary dense*: 27B-like flat costs and an acceptance-driven optimum. Pass: the best arm is
   incumbent after 300 rounds, and time spent in excursions is at most 1.5% over rounds 1,000-5,000.
4. *Cold start*: every captured arm is measured before the first non-bootstrap switch.
5. *Cell transfer*: a new batch size starts from neighbour offsets and does not run the full
   bootstrap.
6. *Abort*: an excursion is discarded when the batch size changes mid-block.

Also: the existing hazard tests, and the continuation-image round trips.

**Step 1: transition response** (decides whether settled-only timing is sufficient; GPU):
- Log per-round (cell, arm, seconds, age, settled, s, delta, V, decision) under the existing
  speculation-log switch.
- From the probe returns, tabulate the mean excess (y - s) by age 0-8 on: Nano C12 and C4,
  27B C1, 35B-A3B C4.
- Expected: Nano's excess is large at age 0 (about +0.6 in log after drafting) and under 2% by age
  1-3; the dense models are flat.
- **If Nano's excess is still above 5% at age 8**, the cache-content effect dominates. Then raise
  the minimum block length for that cell to 32 settled rounds (still generic: driven by measured
  excess) and rerun.

**Step 2: A/B** (the 9.8 harness: `run_serve_concurrency` decode-saturation, p-less at the
registered temperature, 4,096-token waves, 16K lanes, automatic KV, a fresh server per point;
three runs per point at C8 and C12 because run-to-run variance there was 695-828):

| Model | Points | Accept | Reject |
|---|---|---|---|
| Nano | C1, C2, C4, C8, C12; adaptive against fixed K1/K2/K3, forced K0 in MTP mode (extend the Qwen4 `force_adaptive_arm` qualification hook to Nano) and `--spec none` | median at least 0.97 x the best MTP-mode arm at every C | any C below 0.95 |
| Nano, heterogeneous | 30 min of the S10 ladder configuration at 12 lanes (mixed prompts, varying C) | at least 0.97 x forced K0 and above the old picker | below the old picker |
| Qwen3.8-27B DFlash2 K7 | C1, C2, C4, C8, plus C1 with a 64K-token prompt | at least 0.99 x the old picker at every point, and at least 0.97 x the best fixed arm | any point below 0.98 x the old picker |
| Qwen4-35B-A3B | C1, C4, C12 | at least 0.99 x the old picker | below 0.98 |
| Flash-Next with helper | C1, C4 smoke (if the R9700 is fitted) | runs; throughput informational (helper qualification is pending under the contract) | crash or poison |

After the GDP replay-record change (`plans/mistral5-nano.md@7093d671d`, Section 9.8) lands, rerun the Nano
row. The target becomes adaptive at least 0.97 x `--spec none` at
C12, which is what makes MTP-on "always right".

**Follow-up decision (not in this change).** If the new picker matches Flash-Next primary-only's
FX1 table within 1% at C1-C12, replace FX1 with the online picker as well. That would remove the
last per-identity batch-size table, which is the user's stated goal.

### 2.9 Contract and documentation text that changes

**AGENTS.md, Flash-Next helper sentence.**
- Current: "uses uniform drafting-arm probes for pooled hazards and adjacent probes for timing only,
  and fits clean replay times normalized for excess expert-tail misses."
- Replacement: "uses uniform drafting-arm probes for pooled hazards and uncertainty-driven probe
  blocks for timing, and compares arms by settled round cost relative to the incumbent; rounds just
  after a change of arm, batch size or a prefill step are not timed."

**AGENTS.md, Nano sentence.**
- Current: "adaptive by the shared online picker (Program-wide hop hazards with probe rounds)".
- Replacement: "adaptive by the shared online picker (Program-wide hop hazards with probe rounds,
  settled relative round costs with probe blocks)".

**Elsewhere**: the `adaptive_draft.h` header comment, the new header's contract,
`docs/maintainer/concurrent-inference-architecture.md` (the speculative-concurrency section),
`docs/cli.md` (the adaptive drafting description), and plan 9.8 (the deferred item becomes done,
with the A/B table).
