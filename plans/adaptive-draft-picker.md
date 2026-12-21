# Adaptive draft width for Qwen4-35B-A3B and Mistral 5 Nano

Design for `experimental`, 2026-12-20. **Implement and qualify these two targets only.** The original four-model study is background. The current rollout scope supersedes its all-target cutover and FX1 removal. No Flash-Next artifact, R9700, HIP build or 27B benchmark is required for this feature. Nothing here changes the shipping defaults before qualification.

## Handoff

Choose one width for the compact decode batch. Predict accepted prefixes per request. Divide the sum of expected published tokens by measured wall time for each executable batch shape. Learn from repeated rounds, revisit alternatives with separate time credit, and never reprice an observed width from another width's drift. No hand-tuned winner, GPU-specific coefficient or workload label. C counts active rows. A chain with K draft tokens verifies K+1 columns.

| Target | Candidate policy and available shapes | First missing measurement |
|---|---|---|
| `qwen4-35b-a3b/nvfp4-fp8` with causal DFlash2 | K0–7, full shared head, existing graphs, NVFP4 KV by default. Fixed expert placement can include a mapped tail. | C4 code and C12 prose, same-allocation forced widths against current adaptive. |
| `mistral5-nano/mxfp4-mxfp8` with MTP | K0–3, one-hot greedy proposals, FP8 KV, no CUDA Graphs. Mutable expert cache. | True MTP K0 against K1–3 at C8 and C12, both immediately after prefill and under sustained load. |

Honor smaller configured ceilings. Ordinary decode, fixed-width requests, user-facing startup defaults and sampling laws stay intact. K0 keeps the speculative allocation. On Nano `--spec mtp --draft-tokens 0` means the default ceiling of three. It cannot force K0. Use the qualification override in section 7.

**First implementation.** Build the [chain controller](#4-one-host-policy) with actual accepted counts, cold startup and one chosen width. Implement the [integration boundaries](#7-implementation-boundaries), [CPU fixtures](#82-correctness-and-observation-gates) and [live comparisons](#83-live-comparisons). Ship each target only on its own evidence. Section 8.4 defines rollback. Keep the other target on its current revision if it has not passed. Never select between old and new pickers by a server option.

**Separate experiments.** After the baseline works, evaluate [fractional evidence](#421-fractional-verification-evidence) and the [optional 35B timing profile](#61-ninfer-generated-timing-profiles) in isolation. Neither is needed by the initial controller. Exclude automatic persistence, packed rows, tree arms, proposal changes and cache corrections. Do not wait on these experiments to qualify the baseline. If a required performance point fails, address the failure and requalify before changing that target's default.

**Unchanged targets.** Flash-Next primary keeps its [FX1 dispatch](../src/targets/qwen3_8_flash_next/impl/picker_prior.h) at C1–2 K3, C3–5 K2, C6–12 K1 within its ceiling. FX1 denotes the historical [greedy baseline](../docs/maintainer/qwen3.8-flash-next-plan.md#per-batch-speculation-table-2026-11-16) at `fdfe442b2`. Its helper keeps its own seeds, online picker, K7/K5 caps, timing normalization and append carry. Qwen3.8-27B keeps its existing chain/tree picker. Preserve their layouts and startup behavior. A later rollout to either needs separate real qualification. Sections 2, 3 and 5 retain cross-target counterexamples to prevent repeating mistakes.

For implementation read sections 4, 7 and 8 first. Sections 2, 3 and 5 explain why the rule was chosen. Section 6 is follow-up work. Section 9 contains the text to apply at qualified cutover.

The [main regret table](#52-stationary-and-changing-panels) is for the count-based screen. It predicts .59–1.50% loss on stable 35B prose/code and −.50 to 2.38% on historical Nano intervals. It also exposes losses above 5% on short, rapidly changing or incorrectly modeled work. No GPU performance result for the proposed controller exists. Do not add the gains of separate experiments.

## 1. Decision and references

For a fixed offered stream, initial Engine state and admission contract, maximize

```text
R = sum over requests of newly published decode tokens / elapsed wall seconds
regret(reference) = 100 (1 − R / R_reference)
```

Count the prefix surviving resolve exactly once, including accepted drafts, bonuses, corrections and roots. Exclude prompt tokens, the prefill-produced first output, discarded retries and uncommitted verification work. Use the same counters for every competitor. Also report total delivered completion tokens/s (including the first), TTFT, per-request output rate, p50/p95 inter-token gaps, completion latency, stops and errors. Start finite service at first admission and end at final publication with outstanding attributable work drained. Include prefill, suspension, idle gaps inside the workload, packing, transition and recovery costs. For continuous service use the same timed window after a declared warm-up, carrying opening and closing work consistently. Report clean decode and full-wave decode separately. Never sum request rates across overlapping clocks. Initialization and optional profile generation are separate costs. A cold run starts with no policy observations after normal startup.

**Why C changes the choice.** For equally eligible rows K1 pays for itself over K0 exactly when mean first-hop acceptance exceeds `t1/t0 − 1`. In the historical Nano scenario below, C8 costs 17.34 vs 11.49 ms. The threshold is 51% and about 64% succeeded. C12 costs 29.81 vs 13.60 ms. It would require 119% acceptance. That observation rules out K1 at those prices, even if the next prompt is perfect. It says nothing conclusive about K2 or K3 when service is nonlinear. Evaluate each legal arm and keep rechecking the price premise.

No extra weighting for slow rows. Every runnable row keeps its root, FIFO and the existing scheduler. No admission changes, delay to fill a block, starvation, or preference for easy requests. A throughput improvement with a real tail-latency regression needs review. The online surrogate is expected published tokens divided by expected service time for the **current** batch, with hysteresis. It cannot price unknown future arrivals, model-dependent output lengths or the option value of warming a cache exactly.

* **F, best fixed.** Measure each legal fixed arm for the same stream in the same speculative allocation, ceiling, captures, prefill and sampler configuration. Force before clamping. Include K0 where legal. For changing C a constant must be supported throughout, except compulsory no-room fallback. Report a separate best fixed-by-C comparator and the best fixed product configuration if it can choose a different graph inventory. Ordinary `--spec none` changes memory and eligibility and gets its own column. Select winners on separate blocks and cross-evaluate, also show the optimistic maximum of observed means with its uncertainty. Carry the existing picker and the optional profile as separate competitors.
* **H, hindsight.** On a fixed sequence of phases with n rounds each, legal arms a, conditional yields Y, work t, change cost d, solve for the zero of `max Σ[n(Y_a − r t_a) − r d(previous,a)]` by bisection between F and max single-phase rate. Use one DP value per ending arm, all legal predecessors, zero initial transition and drained final debt. It is the exact best one-arm-per-phase path in the model below. A single stationary phase has H = F. On finite token traces also compute a more generous, clairvoyant per-position relaxation (section 2). For a stateful simulator with action-dependent residency, remaining output, or calibration, carry those in the state or explicitly relax them. A maximum over the observed chosen arms in the log has no such interpretation.
* Compare like with like. Report simulated policy against simulated F and H with identical denominators, caps, initial states and randomness. Put measured F alongside. Subtracting simulated tokens/s from a noisy observed maximum would mix errors. Negative regret means faster. For live qualification, F and current are measured, H remains an offline diagnostic. An unmeasured alternative is unknown.

**Limit even with two arms.** Consider one decision with K0 giving (tokens,time) = (1,1). K1 yields 1.5 on average and costs either 1 or 3 in indistinguishable worlds. With probability p of drafting, the two ratios of expected reward per expected time to the respective optima are `(1+.5p)/1.5` and `(1+.5p)/(1+2p)`. Their best minimum is 0.75 at p = 1/4. The same problem recurs if an unplayed arm gets cheaper while K0 is unchanged. No online policy can promise 97% everywhere. Distinguish eventual **re-observation** under sustained opportunities from guaranteed identification under arbitrary drift. A finite test cannot certify arbitrary new hardware either.

## 2. Instrument built before choosing the rule

Local reproduction on this checkout from the repository root is `bash out/adaptive-picker/reproduce.sh`. The CPU scratch instrument and numerical summaries are under ignored `out/adaptive-picker/`. The design and parameters here are sufficient to rebuild them. Use `measure.py`, `inputs.py`, `screen.cpp`, `wave.cpp`, `traffic.cpp`, `extra.cpp`, `fx.py`, `fx.cpp`, `packed.py` and `sensitivity.py` as experiment sources only. The eventual replay must call the **production** host chooser. No new inference path. CPU was a 9950X3D with g++ C++20 and Python 3.11. Archived measurements are on the 5090 unless noted. No server or GPU experiment was started.

For the additional CPU checks run `bash out/adaptive-picker/qualify.sh` after reproduction. It uses `verify_signal.py`, `qualification.cpp`, `alarm.py`, `profile.py`, `alloc_guard.py` and `trim.py` (with the loaders in `confidence_test.py`). The scripts and archived logs are checkout-local, outside version control. On another machine use the experimental definitions here and collect the missing traces. Port the cases into repository tests against the actual chooser as part of implementation. The screening code is not a second implementation to ship.

### 2.1 Observation, censoring and validation

**35B-A3B.** Join timing and row records by round in `out/qwen4/picker/{prose,code}_k*/c*/speculation.jsonl`. Check drops, row counts and total published against `lanes_bench.json`. Seed 7, p-less T1.5, 4096 prompt, 1023 decode tokens per row, NVFP4 KV. Extract full C, full walks and full extent per arm. Approximate service ms by mean replay ms plus (whole decode wall ms minus total replay ms) / all rounds of that run. For each row position and hop i starting at 1, divide successes by trials among widths reaching i with the first i−1 accepted. A rejection is one failure. Deeper positions and a fully accepted prefix's next hop are censored. Pool across widths for the causal scenario, and separately use each width's empirical path, including its divergent text, as a sensitivity case. Neither identifies identical counterfactual text.

Held out `seeds` and `c4ab` seeds 8–19. On prose C4/K3, C8/K2, C12/K1, code C8/K3 and C4/K4–7, seed-7 mean replay time was −0.51% to +2.25% from the held-out means. Single-run full-batch device rates were −10.04% to +16.44% off. Pooled projected row yields in that order were 2.37, 2.02, 1.62, 3.23, 3.69, 4.15, 4.54, 4.89 vs observed 2.38, 2.04, 1.64, 3.23, 3.66, 3.98, 4.51, 4.68. Given the **logged** old picker's arm path in the first four cells, mean absolute total time errors were 0.42, 1.28, 1.84, 0.71% (wall-adjusted model against replay clock) and full-C yield errors 4.45, 2.58, 1.05, 1.98% using raw arm yields. This validates rough screening of stable prices. It does not validate one-percent policy differences.

**Finite waves.** For each request in seed-7 K5–7 and held-out C4 code K4–7 logs, build a tape indexed by generated position. Append one per acceptance, zero for a rejection or `?` for a bonus after accepting the full extent. Require full walks and 1,023 positions. Impute each `?` with the donor log's first-hop rate immediately following such rounds, 12 draws, then repeat with all unknowns set to zero or one. At the current position take up to K consecutive ones plus the root, cap at remaining output, advance each lane independently, compact, and price the next C. Fall back to measured prose cost at missing code C. Approximate short tails by retaining the batch price until all remaining extents are zero. Opposite-content prices supply the warm experiment. Sum times across tapes before comparing fixed arms. The relaxation gives each request its own width and the cheapest charge `min_{c≤C} t(c,k)/c`. Backward DP minimizes that charge plus remaining time after this move. Add fixed prefill if present. The bound is tight for one lane under these tape assumptions when the compulsory last move is cheapest. It is very loose with many lanes.

Check on real held-out C4 whole-wave means K4–7 of 1,555, 1,553, 1,557, 1,533 tok/s. Using K7 tapes to predict the **other** widths gave 1,470, 1,527, 1,551. The worst of these is 5.5% low. A proposal after a different anchor, p-less calibration and greedy width-dependent numerics all break tape equivalence. Do not certify a small gain by tape replay.

**Nano.** Use `profiles/bench/s8-picker-20261220/{fixed,fixed-low}` full-C, prefill-free throughput intervals at least 0.98 s. Fit t = total elapsed / rounds and y = published / (rounds × C). For a fixed width, derive survival from summed `accepted_per_position` over row-rounds in `rounds_per_draft`, scale survival to match y−1 and take conditional ratios. Aggregate histograms of mixed widths cannot reconstruct exposure or transitions. Model MTP K0 at 1.125 times ordinary cost as a **scenario** from the historical 880 vs 995 tok/s estimates and repeat at parity. In a second replay divide each width's ordered intervals into eight equal portions by interval count, independently by width. Invert each portion's y with `y = 1 + p + … + p^k`. Run 320 rounds per portion at the resulting t,p. This aligns fractional progress only. It cannot recover an identical cache or text.

A holdout check on mean service weighted by request arm counts (including drains) vs measured full-C intervals in ms gave 19.21/18.77, 19.21/18.79, 17.82/19.11 on `chain-c12-1..3`, 18.38/17.19 on `diag`, 20.77/22.03 on `adaptive` and 8.52/8.46, 9.62/9.59, 11.41/11.25, 15.56/16.25 at C1/2/4/8. Drain mismatch, assumed K0 and absent switch observations preclude a 3% claim. The logs cannot identify a lag distribution. Current Nano defaults to T1.0. These grids are T1.5 before the GDP change. In `profiles/bench/s8-replay-20261220/new-fixed-*` fixed K3 at T1.0 gives 234.2/574.8/579.2 at C1/4/12, with C12 up from 480.2 in the paired base. Reusing the old winning widths would be unsafe.

### 2.2 Controlled departures from the traces

For each synthetic phase sample only the selected arm. Draw independent row prefix walks with the specified conditional probabilities. For stationary curves use 512 rounds, 2,500 for Nano and 256 for FX1 unless stated. Add mean-one lognormal observation noise (log SD 0.02 dense/resident, 0.10 Nano, 0.08 primary and 0.06 helper in the sparse Flash panels). Score conditional expected yield and work along the chosen path, including changes. Noise affects decisions. The finite experiments score realized paths. Repeated draws here measure the simulator's variability.

```text
D += damage × abs(previous_price − price) on arm change
paid = (1−s) price + Q/ℓ + D/ℓ
Q += s price − Q/ℓ
D -= D/ℓ
```

Q and D start at zero. Charge their final balances. This conserves work exactly. For ℓ=1 each round pays the deferred fraction of the preceding round. Larger ℓ spreads it geometrically. Switching can also cause real extra work. Use zero carry for stable panels, s=.35, damage=.15, ℓ=1 for the Nano grid, vary ℓ over 1,3,8,32 and raise s/damage to .45/.25 for severe changes. This is a stress test of attribution. Persistent cache poisoning, true overlap that hides work, routing feedback and confounded growth require intervention data. None of these parameters enters the picker.

* Nano crossover at C12 uses K0–3 prices in ms of [9.5,16.5,18,24] for 100 rounds then [13.5,30,50,56] for 1,500 then that vector times (1.35+.14k) for 1,500. The last stage stresses worsening capacity as copy slots fall from about 1,800 to 540. There is no measured slots-to-ms equation. Conditional hops .67/.58/.50. Also ramp between the first two in 32 ten-round steps after 64 rounds, hold for 2,200. Reverse to cheap costs and independently test a silent 45% draft-only reduction after 1,500 expensive rounds.
* 27B uses the W12 greedy depth means 5.05 vs K7 4.38 in [performance](../docs/performance.md), with synthetic `t = 15.8(1+.018(k−7)+.026(C−1)(k+1))` ms and tree price `t7(1.04+.075(C−1))`. Invert geometric depth for the greedy stress. Thinking uses .70 chain/.72 tree. A width-dependent case uses `.56−.025|k−4|` (tree index 8). Also invert real November C9–12 K2/K3 rates at an assumed .73. A separate calibration experiment enumerates all allocations of 256 rounds to K5/K7 costing 14.4/14.7 ms, with mean yields 3.47→3.64 and 3.76 (or 3.00)→3.90 after 4, 16 or 64 visits **to that width**. The experiment varies proposal quality directly. The production temperature optimizer requires live validation.
* Long-context stress adds 2 or 5 ms per verified token across the dense batch, including 12 columns for the tree, and `1.5 C^.6 (k+1)` ms on 35B. They represent increasing attention cost towards 400K and 1M. No trace maps those lengths to those coefficients. Other tests multiply all times by .3 or 3, insert a 40% price step beyond 32 verify tokens, or discount one isolated arm by 35% on `4+1.5k` ms at C4 with p=.85.
* [Flash-Next FX1](../docs/maintainer/qwen3.8-flash-next-plan.md) supplies the fixed rates for primary K0–3 at C1/2/3/4/5/6/8 only. Invert with conditional p=.6/.8/.9. Use the helper's documented root-relative times and rates for each **measured** arm at C1/2/4/6/8/10/12 and invert y geometrically. The separate width-dependent replay below includes the second C5 offset. Missing widths, changing residency and helper DMA remain unvalidated. No Flash-Next artifact or R9700 here.

* 35B simulated low acceptance is .24 at each hop, tools use [.74,.70,.69,.70,.73,.70,.70], mixed rows alternate halves from prose and code. Change C along 1,2,4,6,8,10,12,8,4,2 for 32 sweeps, alternating content every sweep and holding C for 1–32 rounds. Change content at fixed C in five cycles of low, code, tools, prose. Test both hidden boundaries and perfect reset signals. Cut a block every 11 rounds and add 2.6 ms to the next observation in a contamination test. Full prefill time is absent there. Plain sampling stress uses .61/.71 alternating by row and `t=7+.5C+.75k C^.55` ms.
* `out/qwen4/review/requests.jsonl` gives 381 completed turns with positive-width observations, originally at most two clients. Median prompt 93,677, max 231,034, median completion 316. Replay by request id as a continuously backlogged FIFO at C2 or C12, paying each recorded prefill before inserting the request. Keep completion−1, prompt length and per-row first-hop ratio `(success+2)/(positive-width rounds+3)`, subtract 0 or .05 and generate four independent position tapes. Multiply the 35B prose price by `1 + f × mean_length / 100000 × (1+k/4)` for f = 0,.15,.5. Relax the bound to zero-length decode costs. Reusing selected-arm summaries, imposed backlog and fixed prefill makes this a workload-shaped stress test. It cannot establish opencode performance.

## 3. What failed

| Attempt | Hidden assumption and counterexample | Consequence here |
|---|---|---|
| [Length](adaptive-draft-length.md), [bench](adaptive-draft-bench.md), `30d3a5d66` | EWMA, measured T, last-hot and removal windows would transfer from AIME/story. At K4 the fifth-hop bit stayed stale and blocked recovery on Python. Adjusting the window moved the loss to other prompts. | Explicit missing observations, no prompt rules, independent refresh. |
| `6e4704d82` | Truncating at an unseen hop trapped fresh requests at K1 on a warm server. Treating unseen as certain then favored longer drafts. | A proper finite prediction for unobserved hops and measured local prices. |
| `525a9c92f` | A global width factor fixed one AIME K5 lock. Mixed C1/2/4/6 all lost against pooled. | Shrink toward the request's own common estimate and test dependence on width. |
| `4fe84dc15` | Per-law randomized hazards addressed block dependence, but limited samples, divergent text and changes to projection costs moved winners. Greedy C4 664 vs 714 tok/s. Switching widths had also exposed dropped draft context. | Keep width residuals, verify state after every switch, charge transitions. |
| `055b333cd` / `877f3fbbb` | Learned chain/tree rewards with retuned proposal law. The W12 tree helped greedy C1 and lost 3–16% at higher C. A single gain cannot transfer across laws and shapes. | Leave 27B’s tree and sampler outside this change. |
| Step-down windows, `c41db35b4`, FX1 | A static function of C assumed one workload, placement, artifact and kernel set. The 35B tap correction alone moved greedy acceptance length 3.36→4.39. Flash primary and helper have different winners. | Only the actually available arm set comes from the Program. |
| `27031ab6d` | Shared decision model, a sample per arm and pooled exploration. Fresh one-shots paid up to 14%, and 35B C12 lost 2.4% to K1 with wide exploration. | Two initial chain anchors in the ordinary case, evidence-driven additions, time accounting. |
| `fc735d840` | A row at K0 never aged. C1 spent 272/368 rounds there, 313 vs 487 tok/s. Aging alone still cannot reveal a newly good draft. | Age on zero, reserve observations even when the predicted arm loses. |
| `a05e704fe` | Absolute hazard units fixed global rescaling. A verify-token line, common length slope, 2σ optimism, provisional minima and transfer assumed smoothness and clean isolated samples. A +2.6 ms post-prefill outlier can matter. Weight expiry at about 150 rounds reopens measured cells (reported 0.6–0.9% code loss). Nano's slopes diverge. | Keep absolute counts, use geometry only before local evidence, no periodic loss of measured status. |
| `4edae571d` and `6cbf9379d` | Isolation of replay and removal of cancelled restore DMA fix real confounding. Clean replay still need not include settlement and later stream dependencies. | Retain exclusions, log host settlement and recovery. |
| `f59e8ee65` | Helper FX1 seeds plus a cost per excess miss assume misses are exogenous and have transferable marginal cost. The chosen width changes demand and overlap. Primary online lost 5/8 points by up to 4.1% in December. | Keep actual work in the outcome. No miss correction. Preserve both Flash policies in this rollout. |
| `dc64e2ea1` | Separating uniform hazard from adjacent time probes helps selection bias. Single-round transitions still compare different starting caches. Nano adjacent runs reached 724–777. | No selected samples in an unconditional population model. Use repeated-arm timing and explicit switch tests. |
| Earlier 20 December settled-relative proposal (unimplemented) | Updating the common level still moves stale K0 with K2. Updating a fixed reference offset breaks its zero constraint. A discarded overlap must break settlement. Return-only detection misses slow changes within a probe. Unknown-arm exemptions defeat the 4% cap. Thinning on the predicted outcome does not produce unbiased uniform evidence. | Keep block observations, remove shared drift, separate mandatory coverage from estimated value, account for every exemption. |
| [Packed rows](qwen4-per-request-draft-width.md) | Free repacking and full-information marginal bids overstate deployable gains. | See section 6. |

### Re-reading the Nano evidence

`profiles/bench/s8-picker-20261220/chain-c12-{1,2,3}.log` contains subsampled K0 decisions. `PICK` reports **estimates**. In trace 1 at lengths 385, 732, 933, 1781 the K0/K1/K2/K3 vectors in ms were (8.94,19.21,17.91,26.03), (35.54,51.12,50.00,63.47), (37.64,49.15,54.35,66.38), (13.03,28.23,43.97,54.25). The stale K0 prediction follows other arms. The late relative price differs radically. K0-like full one-second intervals with exactly one token/row/round averaged 13.38/13.25/15.29 ms across 4/4/12 intervals. They can include fully rejected drafts. Traces 1 and 2 share exact row-round totals [30259,5143,4785,215] and successes [6714,1961,63]. Do not treat them as independent content evidence.

The old 23.6 and 21 ms probe values were inferred from estimator changes. There is no paired same-content K0 intervention or complete transition timeline. 514/737 first-hop acceptance in `diag` is one request. Neither causal spill nor correctness of all acceptance estimates follows. The mechanism is credible. Nano's timer ends after `forward_.speculate` before settlement, and `expert_residency.cpp` can wait for prior evictions on host records or reused spares. A miss, a hidden eviction, and a wait have different costs. Measure the sequence in section 8. K0 near 880 remains a hypothesis. C8 can favor K1 even under the historical estimates.

## 4. One host policy

### 4.1 Unit of control and state

The Program supplies compact C, configured ceiling N, ordered lane identities, request evidence, frontiers, mask-exchange variant, room and timing eligibility. Both targets have contiguous chain widths. Adaptive choices are exactly integers from 0 through `Z=min(N,max_rows room)`. Use the Program's existing room calculation after output, mask, context and KV limits. For 35B take the smaller of the requested ceiling and `verify_width_for(C)−1`. For Nano use the resolved positive `ProgramOptions::draft_tokens` when MTP is enabled. Execute K+1 columns per row and use extent `min(K,room_r)`. An ineligible row remains in C and retains its root. Distinguish empty state from K0. If Z=0, close any block and execute compulsory K0 without a price update, audit progress, hold progress or credit. Age evidence for published rows. With C=0 do nothing. Preserve fixed and forced width semantics in section 7.

Changes in membership, cell, legal ceiling Z or eligibility interrupt continuity before selection. Settle any completed prior block before that check. Never persist an out-of-range K in a pending decision. A smaller cap on one row that leaves Z unchanged still affects its predicted yield. Do not split the price cell by the entire vector of row caps. Record the vector and qualify short tails explicitly.

Per logical request store law and FP32 (success, trial) pairs per hop for the common chain and for each executable width's prefix. Use triangular storage sized by the model maximum K, independent of the configured ceiling. Keep the actual last executed id for statistics. No GPU allocations. Per Program keep a fixed array of price cells and **one** pending block, independent of slot identity. Per cell store incumbent j, previous arm, consecutive zero count, minimum block length, confirmation id, reference-check flag, eligible round count, accumulated eligible time, last observed duration, two credit balances. Per arm store arithmetic mean t, effective block weight n, contributing row count, reference price, last sample timestamp, completed audit count and source (missing, transferred, singleton, inherited, measured). Use double for seconds and balances, bounded counters and saturating age. Pending data includes cell, arm, role, intended length, debit fraction, count and at most 64 durations. All updates are O(C × sum of depths) or cheaper.

Key by compact C, exchange path and length regime. Use `floor(log2(max(1, max_committed_frontier)))` for the length band. Key any graph topology boundary from the Program’s existing shape plan. Do not share timing across incompatible graph classes. Retain mean length and spread in diagnostics. The logarithmic partition bounds one length scale to a factor of two and limits storage by configured context. It cannot represent every imbalance. The main screen used one cell per C per workload. The review traffic experiment also exercised multiple length bands. Multiple length buckets, grammar paths, membership resets and the following guards need the exact-policy replay gate. Do not make a separate table per request type, sampler or cache counter.

### 4.2 Conditional yield

A trial requires a committed, completely observed walk. Represent the observation by a nonincreasing vector S with S₀=1. For an observed depth d at extent e use Sᵢ=1 if i≤d, else 0, for i=1…e. After decay add **(Sᵢ, Sᵢ₋₁)** to (success, trial) for hop i. Thus the first rejection gives one failure, no deeper trial, and d=e gives no rejection. The same operation accepts the fractional S below. Never feed both for the same row. Use the executed block length for the width-specific estimate even when the row cap shortens the walk. If the actual proposal law of a short row changes with truncation, exclude that row from width-specific learning. No trial on a clipped, discarded or unknown walk. Age a committed row even with no trial. A discarded transaction leaves its request state unchanged.

Use H=16, B=3, β=ε=.01 and δ=.25. Section 4.5 explains the choices. Before adding a sample decay every common pair by `1−1/H` on positive chain rounds, `1−1/(4H)` on K0, and all specific pairs by `1−1/(4H)`. Only a chain updates common. For each row and arm compute

```text
p0 = (B−1)/B
p_i = (common_success_i + B p_{i−1}) / (common_trials_i + B)
w = H
r_i = (specific_success_ai + w p_i) / (specific_trials_ai + w)
q_i = product of r_1 … r_i
y = 1 + Σ q_i                       over useful row depth
v = 1 + Σ (2i+1) q_i − y²
Y_a = Σ_rows y                       V_a = Σ_rows max(0,v)
```

The survival sum is exact for the uncensored walk given its conditional probabilities. The realized service objective also includes stops and publication. The shrinkage estimator deliberately reuses chain evidence, so its effective counts overstate the number of independent trials. V is a scale for ordering exploration. Correlated rows invalidate a statistical confidence interpretation. Before a positive chain update, over m rows with observed first-hop trials, sum `D = Σ(S₁ − pre_round_p1)`. If `2 D² > m log(2/β)` clear participating rows' draft counts then learn this observation. This is the independent bounded-sum tail test used as a *change detector*. Cloned prompts can trip it spuriously. Never clear calibration or the sampler from this signal. Reset on a law change or new request, including a same-prefix append. Preserve evidence on live resume. A perfect phase cue in the replay is only a ceiling on what a visible phase boundary could buy.

No Program-wide acceptance table. Rows can have different conditional hazards at the same k. Selected feedback informs the same row, with the common estimate assuming approximate cross-width transfer. Shape-dependent numerics or rapid changes in learned temperature can violate this. Test that assumption explicitly. Keep 35B native proposal-temperature calibration per lane, shared across widths. Nano's greedy proposals have no such calibration. Keep verification, masks, the sampler’s target law and publication rules intact. Width-dependent arithmetic and proposal paths can still change the resulting text.

#### 4.2.1 Fractional verification evidence

[CurveK](https://arxiv.org/abs/2612.05252) motivates using an acceptance curve for the current batch. NInfer can also average out the acceptance draws **after** running a chain. This is a variance reduction technique (Rao–Blackwellization). It changes only the observation of the executed shape. Keep published counts, statistics, reward, temperature calibration, RNG and all target decisions unchanged.

For a positive-temperature p-less target, [Sun et al., Algorithm 2 and Lemma 3](https://arxiv.org/pdf/2403.10444) and the [Op contract](../include/ninfer/ops/speculative_round.h) define pᵢ and hᵢ. In [the kernel](../src/ops/kernel/speculative_round.cuh) pᵢ conditions on the first i proposals. Given the **entire realized draft path** and corresponding target columns, the raw accepted depth is the largest i whose independent uniform passes hᵢ, or zero. With fixed extent e use the actual h thresholds already computed, including hₑ=pₑ. Exactly in the ideal independent uniform model,

```text
S₀ = 1
Sₑ = hₑ
Sᵢ = hᵢ + (1 − hᵢ) Sᵢ₊₁           i = e−1 … 1
E[raw licensed count | path, columns] = 1 + Σ Sᵢ
```

The complement at i requires every draw from i through e to fail. Consequently Sᵢ is nonincreasing in i and the fractional updates are the conditional expectations of the corresponding count updates. The law of total variance bounds the variance of the conditional count by that of the raw count. This result covers one observation under the same law. Ratios, smoothing, future text, selected full walks and realized throughput have no such guarantee. In particular, selection on a caller stop or matcher success can bias the retained sample. Keep counting true published work. Measure omitted trials and prediction error on clipped traffic separately.

* Compute S in FP64 on the host from returned FP32 thresholds, after checking finite [0,1] values, then accumulate into the existing FP32 pairs. The production sampler keeps its represented comparisons including endpoint behavior. Never multiply marginal overlaps from the temperature grid. The later block tests can rescue a failed early test.
* Use this path for fully resolved p-less chains including one-hot MTP. Other laws use realized depth. A zero extent contributes no tests. A changed license, invalid suffix, truncated publication, cancelled or discarded walk supplies no fractional or hard trial. Train unaffected rows. No probability is required past e. No temperature or proposal changes for this experiment.
* A long chain supplies no measured price or exact outcome for a narrower arm. A new terminal test would use p at that depth, and shapes can change proposals, temperature, masks and target arithmetic. Keep the width-specific residual and continue to measure each shape directly.

### 4.3 Prices and a decision at a block boundary

A block is a **revocable** intention to repeat the width over normal scheduled rounds. No batching delay. End it immediately on loss of eligibility, membership or cell change, prefill, mixed execution, suspension, overlap, failed or cancelled work. Do not join two fragments across a gap. On return start with no consecutive previous arm. Keep a clean prefix of a cut block. Keep a separate provisional mean for clean, unflagged singletons in one-round churn. Use it only where there is no repeated-arm measurement. An interrupted measurement never advances an audit’s completed count. Log it as such, discard it on the first repeated-arm observation and keep it out of settled validation and profile generation. A single observation cannot identify settled price. If only singletons ever occur the estimand is the local transition mixture.

Reset the zero run on replacement of the active requests. At decision time prefer direct evidence. For missing entries use a donor with both chain anchors, same exchange variant and eligible shape. Prefer nearest length at this C, then nearest C at this length, ties to smaller index. Scale donor prices by `local_min_chain / donor_min_chain` once observed. Until then use unit scale. Never import a sample count, age, incumbent or audit credit. Discard the suggestion as soon as this arm has a local observation. This is ranking only. A wrong suggestion cannot block mandatory observation.

Round times share a level: under a host-backed expert cache, misses move every width together, and a drafting arm's round time moves more than K0's because more of it is expert reads. Each drafting price therefore remembers K0's price when it last changed. The panel scales the price by `exp(m·max(0, 1 − v/m²))`, where `m = log(t0_now / t0_then)` and `v = 2 s / n0` is the variance of a difference of two K0 price means (`s` is the cell's relative spread and `n0` is K0's contributing rounds). Without both K0 prices the factor is 1. Stored prices never change. Without this scaling, a K0 hold measures K1 only when a slow phase raises K0's price into the challenge gate. K1's price then stays pessimistic, and a stale fast-phase price can win a slow-phase comparison. Nano C12 sessions settled into either state by chance.

When Z≥1 set A=1. Choose M nearest to `sqrt(2(Z+1))−1` among 1…Z, lower on ties, using Z if this picks A. If the incumbent is missing or illegal use M as the comparison incumbent until normal use installs a winner. Use the following priority order. Equal scores retain j, then favor smaller K. New cells start empty, base block b=2.

1. **Audit.** For the eligible arm with the oldest timestamp (never observed first, ties by id), schedule `L = min(4H, b × 2^ν₂(1+completed_audits_of_arm))` if audit credit covers `L × last_observed_round_seconds`. Here ν₂ counts trailing zero bits. Use saturating shifts. Durations start b, 2b, b, 4b, … . Require at least one prior positive duration in the cell. This test uses no predicted price of the challenger. Give it precedence even over alarms.
2. **Confirm.** Drop a confirmation that is no longer eligible. If one remains, run that arm for 4H at K0 or H/2 otherwise, at least b. Clear the pending id when taken. Both confirmation and the reference check below are alarm blocks.
3. **Anchor.** In order, take M if it has no estimate, A if it has no local or inherited price, then K0 if missing and `Y_M/t_M < (1+3ε)Y_A/t_A`. Otherwise rank missing K0 temporarily at `t_A/√2`. Each anchor uses b. Skip duplicates. A complete warm price panel bypasses this sequence. Estimate a missing positive chain using the closest bracketing priced positive chains, linear in k+1 and floored at the lower anchor price. Beyond the last priced chain extend the secant from A to that chain (or M if supplied by transfer). With one point use a flat suggestion. No extrapolation overwrites a measurement.
4. **Reference check.** If a sustained drafting slowdown set this flag, clear it and run the smallest legal arm for `min(4H, bit_floor(max(H/2, floor(n_seen/2))))` rounds, where n_seen is the number of eligible rounds observed in the cell and bit_floor rounds down to a power of two. This starts at one price window and caps the initial check at half the history once enough observations exist. Direct confirmation of a K0 price change still gets 4H because an apparently slow K0 can be carrying the previous arm’s debt. The reference is simply a cheap alternative to test. Its price is learned independently. Drop the flag without a block when K0 has a block measurement from the last 4H eligible rounds: its price is already current. In the 128-seed screen (`out/adaptive-picker/screen`) this removed half the crossover reference rounds without slowing detection.
5. **Rank.** Compute `R_a=Y_a/t_a`. Let h be the best, retaining j unless `R_h > (1+ε) R_j`. During a K0 run hold for H zero observations barring higher priorities. After H, if `t_A < t_0(1+p0)` and the challenge balance covers `max(√ε,1−R_A/R_0) t_A`, buy **one** A round for acceptance only, charging that fraction. It breaks the zero run and does not supply settled timing. Otherwise, if h=0, A is measured and `t_0(1+p0) ≤ t_A < t_0(1+p0)(1+δ)` on weak evidence (at most two price blocks since replacement, or no block measurement in the last 4H eligible rounds), buy **one** ordinary b-round A challenge when the challenge balance covers `f b t_A` with the same f, charging actual work. Otherwise keep K0 if h=0. This one-hop affordability screen is never a veto on audits. Without the challenge an unlucky high A price above the probe gate cannot be measured again until an audit: in the live Nano C8 trace K0 held for 1,061 batches after K1 rose 15.2→19.6 ms. Screen over 128 held-out seeds: the spiky Nano C8 world went from 58 to 8 final windows below .95 F (median .956→.987); worlds where K0 truly wins lost about 0.6% over the full run (no window below .95); the reference-round median in the spiky world rose from 1.1% to 2.1% because the better K1 is used.
6. **Learn.** If h has only a suggestion, run it for b before relying on it. Otherwise consider every other arm. For a price without local or inherited observations use optimistic score `R_a (1+δ)`. For an observed price set `u = sqrt(V_a C / (min(contributing_rows_a, C H) + w)) / Y_a`. Score `R_a (1 + u/2)`. If the highest score exceeds `(1+ε) R_h`, let `f=max(√ε,1−R_a/R_h)`. Buy b rounds if challenge credit covers `f b t_a`. This is an ordering heuristic. A large estimated gap never cancels step 1.
7. **Use.** Set j=h and execute for b. Only ordinary use installs an incumbent. On committing a decision, stage its role with the executed id. A winning probe can be followed immediately by use of the same arm.

The bootstrap compromise follows geometry. If work grows anywhere between constant and linear with verified columns, half a log-width interval minimizes the larger log distance to the ends. A K1-to-root price factor of √2 centers the same envelope. The skipped drafter can put K0 outside it. The initial trigger tests the full 3% performance allowance. A real discontinuity can still hide behind an apparently dominated arm.

### 4.4 Block reduction, change detection and accounting

At resolve debit **all** executed exploratory work and record coverage separately from valid timing. For a clean block with m durations let T be the arithmetic mean after discarding the first floor(m/2) durations. For m≥2 compare the discarded mean U and T. The second half removes one-round carry at b=2 and tolerates a longer transient as the block grows. For the geometric stress model an initial queue error Δ contributes at most `|Δ| (1−1/ℓ)^floor(m/2) / ceil(m/2)` to the tail mean. A lasting change of residency has no such bound.

Use δ=.25. **Noise guard (a heuristic).** Each cell also keeps a pooled relative spread s², the discounted mean squared deviation of individual clean tail durations from their arm's price at the time over at most 4H rounds. Once it covers H/2 rounds, a mean of n durations agrees with a price within `max(δ, z sqrt(s²/n))`, z=2.576. This replaces δ in the departure tests below, in the settle test (`max(δ/2, z sqrt(s²(1/n_U+1/n_T)))`) and in the smoothed drift test (n = the price's block weight). The residual pools stale-price error, real regime changes and adjacent-round dependence, so z sets no false-alarm rate. Deterministic timing keeps δ exactly. It exists because host-backed expert loads give Nano single slow rounds that departed δ in 2–4-round tails and replaced prices. A slow drafting tail directly after the same arm defers to a same-arm confirmation instead of replacing the price at once; the alarm rules below then schedule the reference if it holds. Correlated slow runs (8-round spikes in the screen) still defeat it: no tested variant kept their final windows above .95 F.

When `|U−T| > (δ/2) max(U,T)`, raise the cell's base b to 4 for future blocks, once. If a completed alarm block is still moving by this criterion double its total length, retaining its prefix, up to 4H. Count an audit only if completed. A one-round acceptance check only records previous arm. At all other clean block ends use these rules, with “same” meaning the immediately preceding uninterrupted block used this arm.

```text
On first real sample of an inherited price
    if |T/t−1| > δ drop the cell's remaining inherited prices
    replace the inherited sample

For a direct price with |T/t−1| > δ outside an alarm
    if j=0 and a>0 and T<t, invalidate other drafting prices and release the zero hold
    if a=0 and T>t during Use, request confirmation and defer this sample
    else if same and a>0 and T>t, request confirmation and defer this sample
    else if switched during Use, request confirmation and defer this sample
    else if same and a=0 and T<t, request confirmation and defer this sample
    else replace the price

For an alarm
    if same and a>0 and T>(1+δ)t, schedule a reference check
    if same and a=0 and T<(1−δ)t, invalidate drafting prices and release the zero hold
    replace the price
```

The alarm comparisons require an existing price. Record the previous arm even on deferral. Replacing means set n=0 before adding T. Also replace at a completed long audit with m≥H. Then `n=min(n+1,H/2)`, `t←t+(T−t)/n`, advance the evidence timestamp and add mC to contributing rows capped at CH. Keep a reference equal to the first price after replacement. If smoothed t rises by δ relative to it, request K0 confirmation for K0 or a reference check for drafting. A smoothed K0 drop by δ invalidates drafting prices and ends the hold. Rebase the reference on each trigger. Invalidation clears prediction, weight, rows and reference. Preserve audit order, counts and credit. This also catches gradual drift. A shock in one arm can trigger measurement of others, never an arithmetic change in their prices. On an interrupted alarm keep any clean evidence provisional until confirmed. The production guards on contaminated and singleton observations are additional to the idealized complete blocks in the screen.

**Exposure bounds.** Let β=.01. Each cell earns βt in each of two balances for eligible service time t. Debit t on audit rounds, ft on funded challenges and acceptance probes. Keep debt, including overshoot. Only rounds whose every row published a complete walk earn credit or price; a partial publication is charged and breaks the block. No reset on idle, request change, invalidation or C churn. With total eligible seconds W per cell and maximum actual nonpreemptible block cost D in that cell, audit seconds ≤ βW+D. Funded challenge debits ≤ βW+D and funded time ≤ βW/√ε + D by considering the last started block separately. The funded time bound is 10% plus one block. These are accounting bounds on charged time. Predicted loss is not realized regret. Pending excluded work consumes its debit without minting clean credit. For full wall time also count the returns and any later debt.

Anchors and unmeasured winners cost at most one base block per newly priced arm per uninterrupted learning epoch. With V available arms that is ≤4V rounds, each additional alarm ≤64, plus any resets or aborted/repeated measurements. Log them separately. Thus with E such epochs, J alarm blocks and I interrupted attempts, an upper bound on extra forced seconds is `(4VE + 64J + 64I) t_max` given a finite round ceiling. Sum across cells, cap shares at 100%. **The unconditional worst case is 100% forced service** on short or constantly disturbed work, and nearly 100% loss if one unknown arm is arbitrarily slow. Transition damage need not be bounded by probe time.

Under recurring eligibility, bounded positive durations, finitely many arms and sufficiently long clean opportunities, missed credit eventually recovers. The oldest unobserved eligible arm cannot be skipped indefinitely by an incumbent or a value estimate. Each other successful refresh moves behind it. Advance the coverage timestamp on a usable block only. In a singleton-only run rotate provisional coverage separately, preserving the order of owed longer audits: order audits by the block-measurement stamp and use the provisional stamp only among equal stamps, so a cut audit stays first. Even a capped audit costs at most `64 t_max` plus prior debt, so a conservative per-pass eligible time bound from zero credit is `2 V × 64 t_max / β` plus in-flight work. Repeated audits reach the cap dyadically and overwrite stale prices. This guarantees repeated opportunities to correct wrong estimates under these assumptions. It gives neither consistency under persistent bias nor a short finite recovery deadline. Arm-dependent clipping, interrupted long blocks and permanent overload break the assumptions. Publish age, maximum consecutive time without eligible coverage and the resulting regret.

### 4.5 Parameter choice and sensitivity

These are global operating choices. No claim of mathematical optimality for them. Split the 3% target equally among mandatory coverage (β), estimated exploration loss (β) and switch indifference (ε). The √ε minimum fraction makes the maximum financed time fraction √ε at β=ε, so a predicted tie cannot spend the whole run. H=16 is the square of the reciprocal of a quarter-scale change. A Bernoulli mean over H trials has worst-case standard error 1/8, half that change. Use a fast memory H for common evidence and H/2 blocks for prices. Slow evidence gets 4H to halve that standard error if fully exposed. Cap a long intervention there too. A base pair is the shortest run that can omit one transition sample. A head-tail change above half a shock earns one doubling. Doubling the audit length at powers of two samples progressively longer transients without paying the maximum on every audit.

B=3 expresses a weak starting bet (two successes, one failure), the smallest integral smoothing with both outcomes and a preference for a drafter designed to help. Its geometric yield at unlimited depth is three tokens. Give each chain residual one common window of shrinkage because it reuses that evidence. For observed arms take half a predictive standard-error scale for a challenger, using the same one-shock allowance for unknown time. These are priorities, without a calibrated probability interpretation.

One-at-a-time CPU reruns, 48 draws per cell. Values are mean F regret percentages across selected 35B / Nano / 27B / FX / crossover / churn cells. The last group includes C1,4,12 phase changes every 128 rounds and C churn every 3,8. Each pair shows the lower and higher setting. Include the negative gains when comparing.

| Setting | Lower result | Higher result |
|---|---|---|
| Default | 1.35 / 1.15 / 1.34 / 1.69 / 1.11 / −4.30 | same |
| H 8,32 with δ=1/√H, time memory H/2, shrink H | 1.83 / 1.13 / 1.52 / 1.70 / 1.14 / −5.49 | 1.05 / 2.32 / 1.22 / 1.95 / 2.29 / −1.26 |
| Base rounds 3,4 | 1.47 / 1.02 / 1.40 / 1.67 / 1.30 / −4.07 | 1.64 / 1.04 / 1.59 / 1.86 / 1.42 / −3.94 |
| B 2,4 | 1.15 / 1.40 / 1.28 / 1.87 / 0.79 / −3.98 | 1.63 / 1.20 / 1.47 / 1.54 / 1.62 / −4.27 |
| β .005,.02 | 1.20 / 1.06 / 1.30 / 1.96 / 1.04 / −4.16 | 1.65 / 1.40 / 1.47 / 1.72 / 1.61 / −4.41 |
| ε .005,.02 | 1.40 / 1.13 / 1.35 / 1.63 / 1.13 / −4.42 | 1.27 / 1.22 / 1.37 / 1.87 / 1.12 / −3.97 |
| δ .20,.30 | 1.34 / 1.61 / 1.32 / 1.75 / 1.42 / −4.31 | 1.35 / 1.01 / 1.33 / 1.65 / 0.97 / −4.30 |
| Chain shrink 8,32 | 1.41 / 1.13 / 1.46 / 1.73 / 1.10 / −3.57 | 1.30 / 1.23 / 1.25 / 1.61 / 1.14 / −5.00 |
| Price memory 4,16 | 1.35 / 1.20 / 1.31 / 1.61 / 0.92 / −4.21 | 1.36 / 1.17 / 1.28 / 1.69 / 1.66 / −4.33 |
| Optimism .25,1 | 1.28 / 1.18 / 1.35 / 1.72 / 1.22 / −4.25 | 1.39 / 1.17 / 1.41 / 1.71 / 1.09 / −4.24 |
| Slow multiplier 2,8 | 1.54 / 1.23 / 1.34 / 1.72 / 1.24 / −5.46 | 1.26 / 1.25 / 1.42 / 1.65 / 1.02 / −2.11 |
| Head-tail threshold .25δ,δ | 1.51 / 1.16 / 1.44 / 1.62 / 1.87 / −4.06 | 1.35 / 1.16 / 1.34 / 1.90 / 1.06 / −4.30 |

Tree optimism multiplier 1–3, root trigger 1–5 ε and root time exponent .25–.75 moved every group ≤.07 points. Anchor log position .3–.7 moved FX by up to .48 and crossover by .33. In the review replay the maximum F regret using one length band, powers of two, powers of four was 1.26%, .90%, 1.40%. Those runs keep price panels separate by band, with no cross-band transfer. The stable groups are fairly flat. **Memory vs abrupt change is not flat.** H=32 gives away too much on drift. The proposed values balance the panels. Halving the early reference-check allowance again (N/4) moved mean short helper regret at lag eight from 8.0 to 7.4%, while a steady 32-round-delay stress rose from 3.24 to 6.12% (48-draw comparison). An immediate 64-round check made short helper regret average 17.5%. This is a real horizon tradeoff. These screens informed selection and cannot serve as independent acceptance evidence.

## 5. Predicted regret and missing evidence

Only 35B and Nano are deployment candidates. Historical 27B and Flash-Next experiments here are sensitivity checks only. They have no release gates in this handoff.

`selected.txt` contains 618 cases, including repeat controls, 128 streams per case (MT19937-64 seeds 10007–10134). Means over streams, then ranges across cells. Results are conditional on the models in section 2. `Forced` is mean percent of time in anchors, learning, audits and alarms including those that turn out best. `Loss` is their signed contribution in points `100 Σ_forced(t_a − Y_a/R_F) / total_time`. Switch damage stays in overall regret. A block can be mostly useful work. These are **predictions**, with no measured adaptive result for this proposal yet.

### 5.1 Observed baselines

| Archived workload | Best measured fixed, tok/s |
|---|---|
| 35B prose C1 through C12, seed 7 whole wave | 536, 742, 978, 1135, 1220, 1343, 1476, 1513, 1637, 1728, 1759, 1853 |
| 35B code C1,2,4,6,8,10,12, same | 791, 1145, 1660, 1997, 2252, 2430, 2537 |
| 35B code C4 held-out K4–7 only | 1557 at K6, effectively tied with K4/K5 |
| Nano historical C1,2,4,8,12, best positive K | 240, 394, 606, 758, 665. Ordinary separately 161, 283, 484, 783, 995. No forced MTP K0. |
| Flash primary C1,2,3,4,5,6,8 measured panel | 181, 245, 279, 280, 253, 241, 232 |
| Helper C1,2,4,6,8,10,12 measured subsets | 270, 369, 554, 601, 613, 623, 686 |
| 27B greedy C9–12 K2 vs K3 only | 1010/962, 1064/1031, 1025/1036, 1097/1105 |

Single-seed maxima include selection and content noise. Historical fixed binaries can have different allocation and graph inventories. In the historical 35B `seeds.sh` panels the old picker’s median paired regret against the nominated fixed reference was +1.90% vs K3 at prose C4, +1.98% vs K2 at C8, +4.04% vs K1 at C12 and −2.85% vs K3 at code C8. Those reference arms were selected in advance. A head-to-head comparison with this design remains outstanding. For the remaining workloads a measured F under the requested serving contract is **missing**. Never promote the following surrogate F to that status.

### 5.2 Stationary and changing panels

| Simulated workload | Regret F % | Regret H % | Forced % | Loss points |
|---|---:|---:|---:|---:|
| 35B prose C1–12, pooled | 0.59–1.41 | same | 10.26 | 0.58 |
| 35B code C1,2,4,6,8,10,12, pooled | 0.66–1.50 | same | 8.80 | 0.46 |
| Split prose/code rows | 0.49–1.50 | same | 10.09 | 0.50 |
| Arm-specific raw prose / code | 0.76–8.38 / 1.05–11.98 | same | 10.31 / 9.39 | 0.96 / 1.02 |
| Tools / low / plain sampling | 0.48–1.63 / 2.01–2.88 / 0.74–1.75 | same | 9.38 / 11.84 / 11.00 | 0.53 / 1.53 / 0.57 |
| 35B simulated interruption +2.6 ms | 1.12–1.53 | same | 12.01 | 0.80 |
| 27B tile pair / synthetic greedy / thinking | 0.12–0.21 / 0.30–1.93 / 0.54–1.30 | same | 4.87 / 9.52 / 10.84 | 0.06 / 0.23 / 0.43 |
| 27B width-sensitive | 0.68–5.53 | same | 8.56 | 0.88 |
| Long-context slope stress 27B / 35B | 0.50–2.07 / 0.25–2.81 | same | 5.05 / 8.56 | 0.87 / 0.91 |
| Nano stationary / ordinary-price K0 | 0.59–2.14 / 0.76–2.21 | same | 8.77 / 8.81 | 0.47 / 0.47 |
| Nano synthetic high/greedy / low acceptance | 0.39–1.57 / 0.59–2.85 | same | 3.28 / 8.30 | 0.47 / 1.04 |
| Nano T1.0 K3 anchored scenarios, ℓ=1 / 8 | 0.52–1.71 / 1.16–2.56 | same | 7.81 / 11.91 | 0.47 / 0.99 |
| Flash primary p=.8 / helper measured subsets | 0.87–2.41 / 0.18–3.27 | same | 6.42 / 6.92 | 0.36 / 0.34 |
| Flash primary / helper with ℓ=8, 1024 rounds | 1.04–2.50 / 0.44–4.21 | same | 8.35 / 8.70 | 0.66 / 1.06 |
| Isolated fast width | 0.98–7.01 | same | 3.60 | 1.16 |
| 35B changing C every 1–8 rounds | −0.69 to 1.27 | 9.61–11.37 | 15.36 | 0.02 |
| Nano changing C every 2/4/8 rounds | 0.93–2.22 | 4.08–5.19 | 10.25 | 1.22 |
| Hidden C4 content, 32 / 128 rounds per phase | 2.93 / −7.86 | 16.04 / 6.72 | 11.58 / 11.04 | 0.23 / −0.27 |
| Perfect reset cue at 128 rounds | −13.21 | 2.09 | 11.08 | −0.37 |
| Nano crossover ℓ=1 / 3 / 8 / 32 | 0.45 / 1.00 / 2.66 / 5.37 | 2.05 / 2.60 / 4.23 / 6.89 | 13.14 / 19.89 / 24.53 / 25.72 | 0.71 / 0.42 / 1.39 / 2.89 |
| Nano ramp ℓ=1–8 / 32 | 0.40–1.59 / 3.12 | 1.89–3.07 / 4.57 | 17.93 / 22.45 | −0.02 / 0.25 |
| Silent draft improvement ℓ=3 / 32 | −7.36 / 2.15 | 6.20 / 14.51 | 9.56 / 14.07 | 1.20 / 1.62 |

Nano T1.0 uses measured K3 conditional survivals truncated for other widths and prices for K0–2 at the older estimates times either the K3 new/old ratio, 1, or .8. Only K3 was observed. At p=.6/.9 the alternative primary FX cases span 0.82–2.69%. Uniform .3× and 3× clock scaling gave identical regret, 0.85–1.29%. The tile price step gave 0.72–1.50%. The two-width calibration test (512 streams, F=H) lost 0.75/0.89/1.15% for 4/16/64 visits or 0.96/1.70/2.90% with a poor initial K7. It does not cover shared calibration dynamics.

| Historical Nano interval model | F tok/s | H tok/s | Policy tok/s | F regret % | H regret % | Forced / loss % |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 240 | 245 | 237 | 1.47 | 3.59 | 12.36 / 0.81 |
| C2 | 393 | 400 | 388 | 1.18 | 2.92 | 11.07 / 0.47 |
| C4 | 605 | 624 | 608 | −0.50 | 2.66 | 12.23 / 0.31 |
| C8 | 750 | 768 | 732 | 2.38 | 4.72 | 8.46 / 1.01 |
| C12 | 882 | 882 | 874 | 0.89 | 0.89 | 4.41 / 0.73 |

C12 drafted on about 1.5% of these modeled rounds, C8 about 59%. In the C12 interval experiment increasing ℓ to 3/8/32 costs 0.98/1.53/3.07% against both references. Do not prescribe zero drafts at C8. A forced-root measurement could reverse this result.

Failures are informative. Treating the best seed-7 C1 arm's text as a permanent property of its width produces up to 11.98% loss and 19.26% p90. With real width dependence the 27B stress C1 loses 5.53%, median 5.31%. In the geometric helper C8 panel with ℓ=8 the loss is 4.21%, median 3.93%. Long delays can exhaust the confirmation cap. An isolated fast K7 defeats interpolation. The initial screen without explicit optimism on unmeasured prices lost about 22% there. A full matching timing panel brought the revised K7 case to 0.28%. Fast changes leave too little time to adapt and feedback from a silent change waits for coverage. The positive regret entries against F on mixed traffic **fail the strict serving objective** even if small. No evidence here certifies changing the shipping default.

### 5.3 Flash-Next with actual per-width acceptance

The historical `fdfe442b2:src/targets/qwen3_8_flash_next/impl/runtime/speculative_policy.h` retains conditional greedy hop rates by width and placement. In 96 further cases (`fx.py`, `fx.cpp`, `fx.txt`) use those rates **only as the environment**. Force the model's stationary rates to match the documented FX1 grid by deriving t = 1000 Y / tok/s. Relative to the archived K0 cost ratios, mean absolute discrepancy is .92%, maximum 11.28%. The tables use rounded ratios and different averaging and drain conventions. Hold C fixed, 256 rounds primary and 40 rounds helper C1–2 or 100 at larger C for short tests. These approximate the historical output budgets. The 2500-round cases show sustained behavior on the same restricted arm sets. Deferred variants use s=.35 and damage=.15. All figures below are percentages.

| Placement and length | Lag | Regret F = regret H | Forced | Loss points |
|---|---:|---:|---:|---:|
| Primary short | none | 1.10–1.82 | 6.46 | .39 |
| Primary short | 1 | 1.14–1.94 | 7.31 | .45 |
| Primary short | 8 | 1.98–4.73 | 20.75 | 1.83 |
| Primary sustained | 8 | .59–2.72 | 5.44 | .44 |
| Helper short | none | .39–5.07 | 12.75 | .97 |
| Helper short | 1 | .61–5.63 | 16.14 | 1.42 |
| Helper short | 8 | 3.63–13.03 | 38.07 | 6.20 |
| Helper sustained | 1 | .23–3.22 | 5.28 | .30 |
| Helper sustained | 8 | .26–3.72 | 6.65 | .63 |

The C5 offset-5 rate grid with the original conditional probabilities costs 1.60% with no carry and 4.98% with lag eight. On helper C1 the measured K3/K5/K7 winners for offsets 0,5,11 are respectively K7/K3/K5. Holding the same root-relative costs, invert those offset rates to geometric acceptance. Rotating the three every 32 rounds with a reset at each turn and lag eight gains 6.23% over F while trailing H by 5.07%. At 128 rounds the gain is 8.36% and the gap 3.21%. The short C2 helper loss of 13.03% at lag eight is the strongest warning against transferring the primary result. The earlier unlimited initial reference check lost up to 24.24% on this short helper panel. Even without carry C2 still loses 5.07%. This explains why these results cannot justify retiring FX1.

### 5.4 Cold work, finite output and serving

In fresh **32-round** controls without deferred work, expected anchor rounds and elapsed seconds include useful published tokens. The forced share includes follow-on decisions. F=H. A matching complete price panel removes anchor rounds while leaving the policy free to learn.

| Case | Anchor rounds | Seconds | Forced / loss % | F regret % | With opposite-content price % |
|---|---:|---:|---:|---:|---:|
| 35B C1 prose | 4.19 | .0206 | 32.66 / 1.79 | 3.06 | 2.21 |
| 35B C1 code | 4.00 | .0198 | 29.09 / 3.86 | 6.08 | 3.10 |
| 35B C12 prose | 5.98 | .0653 | 27.62 / 1.52 | 2.24 | 1.34 |
| 35B C12 code | 4.02 | .0494 | 20.56 / .93 | 1.64 | .94 |
| Nano C1 | 4.83 | .0349 | 36.48 / 3.89 | 6.66 | excluded |
| Nano C12 | 4.83 | .1101 | 30.57 / 4.25 | 4.41 | excluded |
| Dense C1 synthetic | 6.00 | .0937 | 22.45 / 2.92 | 6.49 | untested |

At eight rounds 35B code C1 loses 15.60% (6.30% with a price panel), Nano C1/C12 14.14/13.13%. Across the same eight 35B cells at 512 rounds mean regret changes only from 1.04 to .92%.

The harder test is a fixed **token** budget with independently finishing lanes. C1/2/4/8/12 ranges below use seed-7 donors unless indicated. H here sees future matches and independent per-lane prices, so the gap includes unachievable gains.

| Tape experiment | F regret % | With prices vs F % | Cold vs H % |
|---|---:|---:|---:|
| 35B prose 64 | 2.65–6.58 | .75–5.22 | 26.56–36.03 |
| 35B code 64 | 4.94–9.00 | .20–3.59 | 25.61–44.03 |
| 35B prose 1023 | −1.25 to 1.75 | −1.08 to 1.47 | 25.87–34.52 |
| 35B code 1023 | 1.44–3.88 | .39–2.48 | 18.64–37.49 |
| Held-out C4 code 64 | 4.06 | .92 | 38.56 |
| Held-out C4 code 1023 | 1.16 | .64 | 29.61 |
| Review stream C2, length bands | −.08 to .90 | untested | 22.68–64.05 |
| Same backlog C12, length bands | −.59 to .40 | untested | 23.78–57.04 |

At C4 with held-out donors the 64-token F/policy/primed/H rates are 1286/1234/1274/2008 and at 1023 tokens 1553/1535/1543/2181. All 12 donor seeds improved with the prior. Resampling seeds together with their four donor widths (10,000 paired bootstrap draws) gives 3.27% throughput improvement [2.26,4.41] and .53% [.38,.68] respectively. These are conditional resampling intervals only. Setting every missing bonus to rejection vs success moves cold C4 64-token regret from 5.00 to 3.31%, and C1 code from 19.29 to 5.99%. C4 prose 64 actually worsens with a prior, 2.65→2.95%. The inferred gains do not remove the need for real one-shot A/Bs.

### 5.5 Does less noise change the selected width?

Exact rational enumeration of all 16 draft paths × 16 accept patterns at K4 with binary, independent columns gave the same mean count using S and the realized count. For target and proposal first-symbol probabilities (.5,.75), (.75,.5), (.75,.9), variance fell from 2.943 to 1.264, 2.943 to 1.518 and 2.445 to .385 respectively. At equal distributions (.5,.5) both yielded five with zero variance. This checks the host recurrence under ideal uniforms.

Next, rerun the same choice, timing and reset logic with fractional vs hard evidence. Use seeds 26001–26256 and C1/4/8/12. For each K enumerate binary proposal paths to compute exact expected Y and determine F=H. For each simulated observation sample the path, then sample a depth by inverting S with one fresh uniform for the hard control. Both policies see only the played width. Use the three unequal binary distributions above plus (.3,.9), with 35B prose prices and noise. For the one-hot model use the historical Nano arm prices, lag one and hop rates p from section 2. A synthetic target assigns the proposed token probability `a p + (1−a) Bernoulli(p)` independently at each hop. S is their cumulative product. Vary a to change the share of variation removable by conditioning while preserving the same mean survival. a=0 is the hard limit, a=1 the constant-probability limit. These are synthetic laws with historical prices, never estimates of deployed token distributions.

| Mean F regret %, equal cell weight | 32 rounds hard → fractional | 512 rounds hard → fractional |
|---|---:|---:|
| Binary, 16 cells | 3.76 → 3.40 | 1.20 → .95 |
| One-hot a=0 | 4.64 → 4.64 | 1.68 → 1.68 |
| One-hot a=.5 | 4.63 → 4.40 | 1.65 → 1.57 |
| One-hot a=1 | 4.69 → 4.33 | 1.70 → 1.52 |

Binary improved 10/16 short and 14/16 long cells. At 32 rounds C1 (.3,.9) improved 4.98→2.93%, but C4 (.5,.75) worsened 4.69→5.41%. No extra service cost is in the comparison. A .25 percentage point gain at a 10 ms round leaves roughly 25 μs for all added work. Require the direct A/B in section 8. Lower variance alone is insufficient.

### 5.6 Sensitivity to work outstanding at admission

On the short helper cases of section 5.3 repeat the eight-round lag test with 256 streams (seeds above). Change just the initial Q, with no initial switch damage. For an opening price t set `Q_open=ℓ s t`. Charge `Σpaid + Q_end + D_end − Q_open` and assert equality to the sum of prices and damage on every path. These opening balances represent different queue states, without changing expert placement or serving as inputs to the picker.

| Opening queue | C1 F regret % | C2 F regret % | C2 alarm time % of total charged work |
|---|---:|---:|---:|
| Empty | 12.36 | 12.57 | 31.11 |
| Steady K0 balance | 3.37 | 5.61 | 2.63 |
| Steady largest tested width balance | 2.76 | 4.80 | .17 |
| Steady first selected width balance | 2.86 | 4.78 | .34 |

An empty queue makes early rounds appear cheaper as work accumulates. The later rise can trigger an expensive alarm with no change of steady price. The original 13.03% is a cold-queue stress result. Even a steady opening balance leaves C2 outside the 3% objective. Suppressing the shock response on a quote with only one previous block cut mean cold helper loss from 8.10% to 5.49% over seven C values (96 paired streams). It raised the steady expensive Nano stress at lag three from 1.72% to 10.21%. Restricting suppression to the first 16 or 32 observations still lost 9.95% or 10.19%. **Reject suppression.** Record entry backlog and recovery before revising the controller.

## 6. Timing profiles and verification budgets

### 6.1 NInfer-generated timing profiles

Optional follow-up for **35B with all experts in VRAM only**, after the count baseline. No profile support on Nano, 35B with a host tail, Flash-Next or 27B. If implemented, reject an explicit profile request outside the qualifying placement. Do not change ordinary startup.

[TableTune](https://arxiv.org/abs/2610.38968) measures the serving path and adapts with live acceptance. Its evaluation compares speculative configurations. Include K0 in NInfer wherever legal. Retain profile support only if real savings justify the build. The useful transferable observation is the price of a shape under the same configuration. Across common 35B C1,2,4,6,8,10,12 cells the maximum/minimum of the code-to-prose price ratios minus one is 5.72, 2.76, 2.80, 2.48, 5.15, 5.98, 3.86%. Acceptance and the winner change much more. **Never persist winning widths, acceptance, proposal calibration, prompts or hand-entered coefficients.** The cold policy needs no file. Do not ship a precomputed profile or prompt the operator for tuning values.

Proposed entry points, once qualified, using the same server startup arguments including capacity and concurrency

```sh
ninfer-serve "$@" --build-draft-prior "$profile"
ninfer-serve "$@" --draft-prior "$profile"
```

* Mutually exclusive. Build creates a normal Engine, binds no socket, samples actual in-scope shapes through the Engine qualification override, writes a versioned binary by atomic rename and exits. The server supplies built-in deterministic, diverse text and code fixtures with distinct prefixes per lane. Request the normal sampler. No application calls a target directly. Disable reuse for the fixtures. Use the startup-selected plan and placement. Within a single build session never feed the results back into the forcing order.
* Start with the feasible short-prompt band containing 4096 tokens (the available replay evidence), or the largest lower band with room for the panel. Keep the first measured frontier in that band. Sweep every feasible C, exchanging arms in ascending then descending order on each fixture, re-prefilling to comparable length when necessary. Collect H clean repeated rounds per arm per direction, discard the first half, extend to 4H on inconsistent halves. A clipped, migrating or interrupted block is incomplete. Emit only complete stable panels for exactly the observed band and exchange path. Skip unsupported cells. Report coverage, build wall time and reason for omissions. If none pass, exit explicitly without publishing a profile. No production startup or live traffic pays this sweep.
* Check each pair's time ratio over independent panels. Require max/min ≤ `(1+.03)²` so that the geometric midpoint is within a factor 1.03 of both extremes. Also require the pooled arithmetic price vector's ratios to lie within that factor of each panel. This second check matters with asymmetric spread. The two tests constrain relative shape costs. Neither certifies future performance. Store counts, sums and sums of squares in seconds, panel ranges, arm geometry and provenance. Reject malformed, nonfinite, partial and incompatible input explicitly when a profile was requested. Missing cells just start cold.
* Scope by producer and timing schema, exact build, artifact and drafter identities, hardware/driver and clock/power configuration, realized resident placement, graph topology, ceiling, head, KV format and capacity, concurrency, context and relevant execution options. Compare the realized allocation after initialization. The operator supplies only the path to an NInfer output file. Use no import format for arbitrary tables. This is a trusted-local provenance check.
* Start each entry as one inherited block with zero local rows and oldest timestamp. Replace on first direct block. Any >δ disagreement drops all still-inherited prices in that cell. Do not propagate a rejected panel through transfer. Keep live updates in the Program. A wrong early-cache panel on the expensive Nano-like regime costs **32.61% in 32 rounds and 7.62% in 512**. Initially permit generation/loading only on fixed placements without a mutable expert cache and after a real cross-workload pass. Verify zero host-tail records after capture. Exclude dynamic residency, copy slots and host tails. This restriction applies only to saved priors.
* Measure build cost G and report the break-even number of restarts `G / mean(cold_wall−primed_wall)` for the same stream if savings are positive. At 64 held-out C4 tokens per row the modeled saving is only about 6.6 ms per empty Engine. For a continuous server the default remains in-memory learning. With the archived 35B prose times, even a C1–4 profile costs about 14.5 seconds of decode alone (4 panels × 16 rounds per shape), roughly 2,200 such cold C4 waves to break even before counting prefill. C1–12 would cost about 68 seconds of decode. This supports offering a reusable file for latency-sensitive deployments and leaving warm-up off on ordinary server starts.

**Coverage check.** For each common 35B C, take the first two disjoint groups of H full-C observations per arm in each of the two seed-7 fixed corpora. Average the latter half of each group for four price vectors. At H=16 and 32 only C2 and C4 pass both ratio tests, at H=64 only C2 passes. This is a proxy for warm-up using existing runs, with correlated observations and no reversed order. At H=16 the accepted C4 profile's worst pairwise discrepancy over K4–7 on the 12 held-out code seeds had median 2.48%, maximum 5.31%, above 3% on three seeds. Section 5.4 used complete opposite-content prices and thus overstates deployable coverage. A failed band simply starts cold.

**Passive export decision.** Keep in-memory learning on every server. Defer writing saved profiles from ordinary traffic. Even pooling entire full-C walks of the archived `prose_adaptive` and `code_adaptive` runs at each C, only 2–6 of eight arms reached the 32 observations needed for four retained half-windows. Zero of twelve C values covered all arms. This is an optimistic count from the old policy, before requiring clean blocks. Persisting the observed winners would preserve selection bias across restarts. Reconsider opt-in export only if longer live sessions give complete panels without extra probes. Then collect four disjoint sets of H/2 direct, clean tail observations per arm across different request cohorts, reject any set spanning a change alarm, require the same stability, identity and fresh-start tests, and use the same NInfer writer at clean shutdown. Never recycle inherited observations. No shutdown I/O or passive-export flag in the first implementation.

### 6.2 Verify different prefixes within a batch

**Research only.** No changes to graph topology, proposal packing, routing, or selection using current-round confidence in this rollout.

[Packed row verification](qwen4-per-request-draft-width.md) and the 35B work at `7093d671d` estimated +6.6% C4 and +4.8% C8 before extra shape costs. Rechecked with a matched **online** pair in `packed.py`. Both get the same measured price for each total Ck, update only reached hops, 24 seeds × 512 rounds. One fills depths uniformly. The other ranks marginal survival probabilities and takes the best fitting prefix of bids at each total. The model assumes a causal chain and free packing. Gains isolate allocation in that model. They are not gains over the whole new controller.

| C | Prose % | Code % | Half-and-half % | Mean worst individual row change on mix % |
|---|---:|---:|---:|---:|
| 4 | −.02 | 2.29 | 5.54 | −10.68 |
| 8 | −.67 | 1.94 | 6.62 | −23.32 |
| 12 | −1.61 | 1.28 | 8.05 | −25.21 |

#### Current proposal information

[LightSpec](https://arxiv.org/abs/2612.17465) separates the draft and verification budgets. [D-Cut](https://arxiv.org/abs/2607.14647) and [CoRe-Draft](https://arxiv.org/abs/2612.06332) allocate verification across requests. In NInfer the distinction matters. Selecting D draft tokens pays the proposal cost even if only k≤D are verified. The incremental cost of verifying one more token can also depend on everyone else's allocation.

**Sampler boundary.** Restrict the prototype to 35B chains. For a fixed D, the first proposal distribution depends on the anchor and draft state. Use its maximum probability, available before the first draw. The [Markov selector](../include/ninfer/ops/dflash2_path_select.h) makes later distributions depend on earlier sampled tokens. Using the whole sampled path to decide how much of it to verify can change the conditional law of those draws. Prohibit this, sampled-token confidence, reuse of verification outcomes for the same decision, and assignment using other rows' sampled tokens. Greedy one-hot confidence is uninformative. Use only information independent of the proposal draws given the pre-round state. Keep the proposal probabilities from the actual D, run the terminal test at the selected extent and verify with matching masks. Never substitute the probabilities of a separately drafted shorter chain.

**What the logs can test.** On the full-C, full-extent, fully published K7 anchors of 35B p-less code C4 seeds 8–19 (2,008 batches), reveal only first-hop max q to the decision. Approximate selected yield by `1 + min(logged_depth, k)`. For each session begin with empty counters. Group rows by first-hop max q, using exploratory boundaries .25, .5, .75, .9, .99, .999, .9999, .99999 to resolve the mass near one. Pool reached hops within a group, update only after the choice, use the common recursion in section 4.2 without decay or residuals. These bins are diagnostic only. Positive allocations give each row at least one draft. Compare to the best common fixed K0–7 on the same anchors, K6 here. For a total Ct drafts, use the seed-7 rectangular price at t and optionally add 20 μs per unused draft column across all rows, the [earlier planning assumption](qwen4-per-request-draft-width.md#11-extension-the-layout-enables-not-in-scope). No graph or packing tax is included.

| C4 code policy | Gain vs fixed % | Mean worst row change % | Worst row across seeds % |
|---|---:|---:|---:|
| Shared width from first-hop confidence, no surcharge | +.43 | −.77 | −2.64 |
| K7 proposals, packed verification, no surcharge | +5.46 | −1.51 | −14.16 |
| Same with 20 μs surcharge | +3.81 | −2.29 | −13.70 |
| Surcharge and per-round predicted rate floor | +.68 | −.36 | −1.46 |

A row change compares its total tokens per shared elapsed time to its own fixed-control rate. These are **same-position estimates**. A K7 block can accept an early position via a later draw. Clipping its depth does not reconstruct a specific shorter verification or future text. Changing D can change proposals. The signals for trees and symmetric blocks are different. The logs omit h, and these tests use realized depth. Timing, confidence calibration, numerics and service effects require live checks. These seeds have now informed design. Reserve fresh sessions for confirmation.

#### The next allocation experiment

**Trim only.** Choose a normal shared draft width D before proposing. Leave K0 and nonpositive room alone. Compare the unmodified verify against cheaper packed totals up to CD. No extra drafting. For a trial with caps keep one root per row and a minimum of one proposal where room permits. For a given executable total with predicted complete time T (including proposal, allocation and packing), let U be the complete time of the unmodified shape, dᵣ the original extent and yᵣ(k) the estimated row progress. Use this procedure only when price depends on total at fixed D and marginal gains decrease.

1. Give each row the shortest legal prefix satisfying `yᵣ(k) ≥ (T/U) yᵣ(dᵣ)`. If any is impossible or the sum exceeds the total, discard this total.
2. Sort remaining marginal survival probabilities from largest to smallest, ties by shallower depth then stable request order. Fill the remaining capacity respecting prefixes and caps. An exchange of any selected marginal for a smaller one cannot help, so this is optimal for this total under those assumptions.
3. Pick the highest predicted sum divided by T, retaining the original shape on ties. If caps require padding, price the padding. If identical totals have materially different times, exclude those shapes until individually priced. For nonmonotone marginal gains solve the multiple-choice DP over row and total instead. The rate floor protects predictions only.

A second online replay chose D by row history (H=16, B=3, reached hops only), optimizing among K1–7 with the same prices, and used the first-hop predictor only for trimming. Compare directly with the same history chooser without trimming, re-learning from each policy's exposed hops. Charge 20 μs for each drafted but unverified token. Construct mixed cases by zipping seed-7 full K7 prose and code batches to the shorter run, all four pairings of contiguous halves, averaging prices across content. They reuse anchors and are not independent samples. The right column relaxes the floor by banking previous predicted surplus in tokens per request, initially zero, capped at one root token. Debit any predicted deficit, disallow negative balances.

| Workload | Strict trim gain % | Worst row % | Gain with one token credit % | Worst row % |
|---|---:|---:|---:|---:|
| Code C4, seeds 8–19 | 1.02 | −1.58 | 2.27 | −5.11 |
| Mixed C4 | 5.12 | +2.82 | 7.48 | +2.70 |
| Mixed C8 | .23 | −.51 | 1.87 | −3.76 |
| Mixed C12 | .02 | −.24 | 1.42 | −4.69 |

Strict trim across homogeneous seed-7 C4/8/12 changed prose by −.01 to +.18% and code by +.06 to +1.56%. Always drafting K7 with unrestricted allocation and the surcharge lost 6.44% vs fixed on C12 prose. Reject forced K7 and the credit relaxation. A strict C8 mixed gain of .23% leaves **27 μs per round** for additional work. That is too little evidence to justify changing the product layout.

**Decision.** Keep the shared shape. Reopen packing only if real frequent mixed traffic shows ≥6% net gain at both C4 and C8 over the qualified host policy, no homogeneous regression beyond noise and no material per-row latency loss. Six percent is twice the 3% qualification band. The present `qwen4/impl/runtime/speculative_impl.h::enqueue_spec_a` begins target work before the host can choose a new shape and copies q for diagnostics during graph B. A real prototype must compute first-hop confidence on device, bind valid lengths and packed indices before the first shape-dependent target work, and account for any graph split, gather, synchronization, repacking, extra captures, memory and drain. A clipped rectangular replay still pays the rectangular price. Instrument predicted and real per-request losses, test exact proposal-law preservation on enumerated small examples and check every state transition against the existing per-request width plan. Do not implement packing in the first handoff.

## 7. Implementation boundaries

### One observation per settled batch

Put the chain-only rule in `src/runtime/generation/adaptive_chain.h` with one implementation used by both selected Programs. Leave `adaptive_draft.h`'s algorithms and tests in service for 27B and Flash-Next. Reuse the existing law and timing-exclusion enums. Keep the new request evidence type distinct from `AdaptiveDraftState`. No extra storage for both policies in either migrated Program. Do not clone a Program or add a strategy registry. The host-only interface needs only these operations (all spans non-owning for the call).

```text
choose(cell_key, legal_shapes, rows_with_state_and_caps) → pending decision
interrupt(reason) → close clean prefix and clear continuity
resolve(decision, elapsed, timing_validity, row_walks_and_publication) → updates
```

A single Program owns cells and pending state. The chooser runs entirely on the host with no locks, per-token heap allocations or extra waits. Fractional observation adds bounded stores to existing verification and egress only. No new graph launch, forward pass or synchronization. Avoid speculative mutations of request state. A decision captures proposed arm, executed shape, role, intended length and provisional selection changes. At successful resolve apply publication and evidence exactly once, then account elapsed and fit or interrupt. Cancellation, retry, failed launches, missing publication and budget-clipped walks never add fictitious failures. Charge work even on an aborted probe. On a partial commit age only rows actually advancing, skip ambiguous trials, keep reliable full walks from other rows, break the timing block. No proposal influences the target law. A logical request keeps its own evidence when rows compact, move lanes or suspend.

Measure host steady-clock service immediately before choosing the arm through existing verification, host preview, resolve and settlement, including any waits actually incurred there. Get duration before optional trace formatting. Leave later publication and scheduler cost in the end-to-end score and log their residual. Retain device replay timing as a diagnostic. Detect overlap over the entire interval including pending or cancelled restore DMA. Close the clean prefix before prefill, mixed steps, restore or admission discontinuities. An excluded sample neither contributes to the price nor ages a settle counter. On the first post-interruption normal block the discarded head absorbs the first slow round. A known contaminated singleton cannot seed a price. Use the incumbent, or the geometric initial choice if unavailable, on a known mixed/overlapped step. Respect caps and learn committed acceptance. Do not start a probe on a step known to be ineligible.

### Resolved observations for 35B and Nano

Pass a row's actual extent, raw accepted depth, device count before licensing, licensed count, resolved count, mask validity and optional block thresholds with its logical request. At resolution check the complete chain packet (device count = depth + 1, licensed and resolved counts equal device count, all required columns valid). Never infer completeness from two equal post-clamp counts. Keep the pending packet valid until resolve or copy its bounded values into pending storage. Consume once. A discarded observation never travels with a continuation.

**Optional probability experiment only.** Leave the shared Op, CUDA kernels and egress unchanged in the count baseline. In a separate experiment add an optional contiguous FP32 `block_thresholds[K,B]` output, hop contiguous, to `ops::speculative_accept_greedy_drafts`. For a p-less chain with positive target temperature, write hᵢ at `row*K+i−1` for 1≤i≤extent, before comparing to eta. Only those elements have a defined value. Gate reads by law, positive temperature, valid walk and extent, never by stale buffer contents. K0 omits the output. Preserve the existing no-output specialization for callers outside this rollout, including graph bindings and generated device work. Return K×B floats at most (336 bytes at 7×12, 144 at 3×12) within the existing output transfer. Keep the fixed choice and reference observation builds available for qualification. Remove the rejected variant and any experimental switch at cutover.

| Owner | Implementation boundary |
|---|---|
| [Op contract](../include/ninfer/ops/speculative_round.h), `src/ops/wrapper/speculative_round.cpp`, `launcher/speculative_round.{h,cu}`, `kernel/speculative_round.cuh` under `src/ops` | Validate shape, dtype and contiguous storage independently of the proposal calibration tensor. Thread the nullable output through the single-block and multi-block p-less chain paths to `speculative_p_less_block_verify`. The one thread computing h writes it. Preserve the existing arithmetic, uniforms, correction, bonus, counters and tree path. |
| 35B leaf only | Carry the field through `Forward::SpecEgress`, `SpeculativeRows`, `enqueue_spec_b` and `Forward::speculate`. Keep `raw_counts` and an explicit flag for invalid columns from mask exchange even when the final count happened to fit. Preserve it through `Program::resolve_round`. |
| Nano | Extend `Forward::Egress` and `SpeculativeRows` in `forward.h`. In `forward.cpp::Forward::speculate` preserve raw counts **before** mask handling rewrites `out.counts` and `out.accepted`. Propagate validity on any mask error. Carry through `Program::speculative_round` to `resolve_speculative`. One-hot q needs no selector or calibration buffer. |

Update egress sizes, layout assertions, memory accounting, capture bindings and poisoning tests with the chosen packet. Thresholds are ephemeral. No new continuation field for them.

### Call sites and removals

**Critical boundary.** [The Qwen4 family](../src/targets/qwen4/impl/leaf.h) compiles once per leaf. Use `#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS` at the existing policy, state and metadata boundaries. It is 1 for [35B](../src/targets/qwen4_35b_a3b/impl/geometry.h) and 0 for [Flash-Next](../src/targets/qwen3_8_flash_next/impl/geometry.h), even on a non-HIP build. Neither absence of a live helper nor absence of `NINFER_QWEN4_EXPERT_HELPER` identifies 35B. Testing either would silently migrate primary-only Flash. Placement controls ownership here. The controller itself never sees a model id. A 35B host tail still uses the new picker.

| Location | Required change |
|---|---|
| `src/targets/qwen4/impl/runtime/program.{h,cpp}`, `state.h`, `speculative_program_impl.h` | Select the 35B controller and lane evidence at compile time. Replace only its `choose_arm`, pending picker fields, `decode_round` staging and `resolve_round` learning. Preserve `force_adaptive_arm`, `uses_online_draft_picker`, `draft_law`, statistics and `forward_.resolve_speculative`. Update `set_sampling` and `initialize_speculative` without disturbing pending features. Replace resident-only log reads of `hazard_exposure`, including `log_settled_round`. |
| Same family, `forward.h` and `speculative_impl.h` | Preserve graphs, all existing startup widths, mask exchange and `raw_counts`. Surface invalid columns to observation even if the licensed count was unchanged. Keep `verify_width_by_batch`, `verify_width_for`, helper overrides, FX1 seeding and both Flash paths intact. |
| `src/targets/mistral5/impl/runtime/program.{h,cpp}`, `state.h` | Replace `choose_drafts`, the Program hop/time/batch fields, old probe role, switch margin and old request seeding. Wire `initialize_speculative`, `set_sampling`, `speculative_round`, `resolve_round` and `resolve_speculative`. Preserve greedy NVFP4 draft head, BF16 verification, reasoning-cap masks, exposure of K0 in MTP mode, deferred mutation and discards. Measure through `forward_.settle_round`. Nano’s current `set_sampling` only assigns the sampling struct. Clear evidence when the law changes at a settled boundary. Repeated assignment of the same law must preserve it. |
| Nano `forward.{h,cpp}` | In `Forward::speculate` retain raw counts and mask validity **before** the CPU clamps `out.counts` and `out.accepted`. Return them in `SpeculativeRows`. Carry these through pending state even with logging disabled. |
| Both Programs | Interrupt on prefill, lane replacement, close/restore, suspension, or an excluded round. Compare the ordered compact lane list before overwriting it. Break continuity when a lane is reused even at unchanged C. A Program-local membership generation advanced on these lifecycle transitions suffices. Do not require logging ids or change the global scheduler. |
| `src/runtime/engine/paged_program/engine_program_impl.h` | Keep `EngineProgram::decode_batch`'s compact `sampled_rows`, copy fences and row map. Time begins in the Program before choosing and ends after existing settlement in `resolve_round`. Include host preview. Preserve both immediate all-row-failed resolution and `resolve_pending_batch`'s zero-filled discarded rows. Do not feed failed mask setup into C. Exclude cancelled restore and spill overlap. Use existing boundaries wherever sufficient. |
| `src/targets/{qwen4,mistral5}/impl/engine/program_adapter.h` | Wire `program_speculation_logging`, `log_program_request`, startup trace, memory and fingerprint hooks per migrated identity. Nano's logging hooks currently do nothing. Keep Flash's trace schema and analyzer usable. Use a common numeric trace record for the two migrated leaves without importing Qwen target types into Nano. |
| Qualification tools | Add Nano `force_adaptive_arm` with the existing 35B semantics. Route a qualification-only override through the in-tree Engine startup path for benchmark drivers. No HTTP request control. Keep CLI/server/benchmark inference through Engine. Validate configured width, speculation mode and enabled adaptive picker before starting. |
| Optional profile work only | Pass profile paths through `include/ninfer/{engine,types}.h`, `src/serve/serve_options.{h,cpp}`, `generation_service.cpp` and `apps/serve/main.cpp`. Engine owns the warm-up using the same forced-width route. No target calls from the app. Reject unsupported placements. |

**Forced-arm rule.** With any positive room, fixed and forced runs execute the requested width, then clip each row's extent. All-zero room takes K0. The adaptive chooser restricts K to Z before submission. Log the requested arm, executed arm and extents separately. Never use ordinary decode as a substitute for forced K0. Forced controls collect measurements without installing an incumbent, charging exploration or carrying learned observations into a later comparison. Use fresh policy state and matched cache histories. Keep the current proposal calibration and its startup/reset law identical across controls.

Remove superseded selector and estimator calls **only from the migrated leaves**. Do not edit `picker_prior.h`, delete old shared types still in use, change `src/product/startup_options.cpp` ceilings, or alter 27B execution, helper residency, graph capture or public HTTP behavior. No runtime fallback to the former picker for a migrated identity.

### Continuation identity

Only request evidence travels. Program prices, clocks, blocks and credits stay out. Preserve evidence, calibration where present and request statistics on live suspension and resume. Reset evidence on every new request including exact-frontier appends. Clear evidence for `HazardEvidence::Checkpoint`, keeping the law. Do not copy Flash helper carry into either target.

| Image | Action |
|---|---|
| 35B DFlash | In `qwen4/impl/runtime/continuation_metadata.h` and `state.cpp::State::{pack_continuation,unpack_continuation}` use 512 bytes and version `0x51440004` for this leaf only. Preserve the pending/temperature/calibration prefix. At offset 136 pack 7 common and 28 width-major triangular FP32 (success, trial) pairs in increasing hop order. Law at 416, last arm at 417 (255 unknown), zero padding, version at 508. Assert offsets against the grid. Validate tag, law, id and finite 0≤success≤trial. The current Qwen4 `complete_disk_fingerprint` already copies `dflash_metadata::kVersion` when DFlash is enabled. Retain its n-gram and select-budget binding. |
| Nano MTP | In `mistral5/impl/runtime/state.{h,cpp}` keep `MtpLaneState` trivially copyable, with 3 common and 6 triangular pairs. Update byte accounting, checkpoint reset and round-trip tests. In the existing no-op Nano `complete_disk_fingerprint` set `fingerprint.snapshot_version` to a named MTP evidence schema tag (reserve `0x4D540001U`) only when `options.speculative.backend == SpeculativeBackend::Mtp`. Verify the previous fingerprint is rejected before payload use even if padding masks a size change. |
| Other images | Keep Flash DFlash at 256 bytes, `0x51440003`, same offsets and payload. Ordinary 35B and Nano write no speculative metadata. Preserve their original identities and the 27B format. Do **not** bump shared `kv_disk_format.h::kDiskFormatVersion` (9). The existing disk reader compares `snapshot_version` and the paged adapter binds `flash_next_state_bytes` to each actual continuation size. |

Use separate test cache directories. Reject mismatched snapshots without interpreting the old payload. Check slab reservation via each adapter's `continuation_bytes` before State construction and exact agreement with runtime sizes. Update any shared footer fixtures only in the correct leaf instantiation. Preserve hidden state, pending context, disposable forks and rewrite/occupy behavior.

## 8. Qualification and rollback

### 8.1 Collect the missing causal observations

Extend the existing numeric `--speculation-log` path to Nano MTP. In `src/targets/startup_options.cpp::validate_identity_options` separate only this check from the Qwen4 family restriction. Allow Nano with MTP, retain current Qwen4-family DFlash validation, and keep the other family-only options restricted. Check Nano's `Package::validate_options`, adapter, server help and `EngineOptions::speculation_log_path` comments together. On both selected targets log fixed, forced and adaptive execution. Reuse the bounded writer and drop counter. Keep opt-in logging outside the fitted timer. Log one start/config record, one batch timing record with joined row records per settled or aborted decision, one request summary, and final drop count. Version and replace the analyzer and schema tests. No text or token ids.

* Batch sequence, start/end monotonic timestamps, C, membership generation, cell, per-row frontiers, caps, legal mask, planned/executed arm, width and exchange, incumbent, force/role, block id, position, length, reason for ending, timing eligibility and exclusion bitset, head and tail durations, per-arm Y,t, source, sample age and count, before/after budget and change events.
* Request id, law and temperature, draft-temperature choice and observation count before/after, path depth, actual extent, trial and success increments, accepted prefix, raw and licensed counts, mask validity, full-walk flag, observation kind, valid h vector if collected, pre-draw first-hop max q if available, generated and published counts, stop/grammar/reasoning limit, discard, retry, join, finish, suspend and resume. Join `rounds_per_draft` and `accepted_per_position` to settled rows as a consistency check. Check prefill and total delivered counters separately.
* Time for proposal, verify/replay, preview, resolution, host return, scheduler and actual publication where already observable. Flag prefill, mixed owner, graph installation and every restore/copy overlap. For qualification on caches also record free/lent extents, available copy slots, misses, promotions, host/spare waits, outstanding eviction bytes at entry/exit as available. Use sampled profiler traces or asynchronous events for new device diagnostics. Never synchronize the shipping path to manufacture a clean measurement. Compare timing with logging off.
* At equivalent lengths, cache occupancy and request dispersion run balanced sequences `Aⁿ Bᵐ Aⁿ`, `Bⁿ Aᵐ Bⁿ`, `Aⁿ Aᵐ Aⁿ` and `Bⁿ Bᵐ Bⁿ`. Start with n=64 and m=1,2,4,8,16,32,64, double flanks if still drifting. Include K0 against every draft on Nano, K1 vs K2 and winning neighbors. Use 35B as the fixed-placement control. Include a prefill-only intervention. Compare head, tail, entire pulse **plus recovery** against the matching control, and integrated wall work. Alternate direction and randomize order within same-session blocks. Rebuild the preceding history between runs. Equal seeds alone cannot reconstruct cache state. A return that never approaches the control means the stationary block assumption failed.
* Use the carryover principle of [randomized switchback experiments](https://arxiv.org/abs/2009.00148). Within a pair compare `ABA` to `AAA` over equal numbers of pulse and recovery rounds, omitting the matched leading history. Use a reference A rate r from a separate matched control. Report `ΔY − r ΔT` in tokens, with differences taken intervention minus control. Include outstanding work through matched drain or terminal accounting exactly once. A positive score means the switch actually paid back at that horizon. Plot the score over increasing m and report the first sustained profitable length. Reverse direction separately. Use randomized repetitions and paired intervals, never subtract a nominal miss penalty. A pulse includes a return transition and cannot price a permanent switch by itself.
* [SpecFit](https://arxiv.org/abs/2610.15417) motivates recording distinct experts added per layer by each draft column and those absent at route time. Use these to explain residuals offline. They depend on the chosen width, so they cannot be features at choose time. Compare before-decision occupancy and outstanding bytes against a shape-only model. If matched, common short runs lose despite a positive settled prediction, **block rollout**. Require a measured transient model before pricing a switch. Do not double-charge recovery or promote a simulated lag to a production parameter.
* Fit empirical block-position costs by preceding/current shape, C, length and occupancy on training sessions only. Split by entire session, prompt and transition direction before fitting. Compare to no carry, single carry and geometric carry on held-out switches, long runs, prefill and slot-loss episodes. Compare conditional yields only on exposed hops, predicted counts and actual settled totals per width and phase. Never use inverse propensity weighting for an arm with zero logging probability. Use forced randomized blocks for missing support. Carry the range of plausible fits into F and H. With path-dependent actions use state-transition replay, preserving full cost of drain and physical evictions. If the needed state is unobserved, label H conditional and keep the intervention A/B authoritative.
* Require complete joins, zero drops, agreement of published totals, and held-out mean errors below 1% for block work and mean yield plus correct ordering for material gaps above 3% before using replay to resolve a 3% decision. At 1% require the combined paired error interval to be materially narrower than that gap. Otherwise report the failed cells and measure directly. Today's simulator fails this precision check. Use it to reject mechanisms and design comparisons.

### 8.2 Correctness and observation gates

Add `tests/test_adaptive_chain.cpp` as a CPU test in `tests/CMakeLists.txt`. Keep `tests/test_adaptive_draft.cpp` and `tests/targets/qwen3_6/test_adaptive_arms.cpp` for their current consumers. Wire the real chooser into the section 2 driver with fixed seeds and deterministic cost/acceptance tapes. Verify formula results with direct prefix enumeration and small exhaustive action sequences including terminal carry. Compare numerical outcomes with tolerances and decisions at well-separated optima. Keep exact assertions for eligibility, conservation, publication, coverage and identity.

| Test | Required observation |
|---|---|
| Stationary chain C1–12, scale prices ×.3 and ×3, price step at 32 columns | Same rate ranking under scaling. Every selected graph exists. No periodic loss of measured status. At a sustained separated optimum the final 1024 rounds meet the per-point throughput gate. |
| C1, C4, C12 same p but different prices, then reverse | A measured neighbor suggests the new shape, never marks it measured. First actual local price displaces transfer. A deliberately wrong transfer and even a dominated oldest arm both receive coverage. |
| Historical Nano crossing, reverse, slow ramp, change hidden from K0, ℓ=1/3/8/32 | Charge work exactly including terminal debt. One-round carry is eliminated by a clean pair. No drift in an untouched measured quote. Assert reference check, late K0 recovery, capped extension, eventual positive probes, and report time-to-recovery and both regrets. Keep failing stress cases visible. |
| K0 after consecutive failures, hidden low→code→tools→prose, calibration jump | No failures from censored hops, decay at zero, recovery under clean opportunities, separate laws, no carry into a new turn. Check first rejection, all accepted, short cap, partial publish, reasoning stop and full cancellation. |
| C changes every 1/2/4/8 rounds, same-C membership replacement, prefill +2.6 ms, mixed, aborted audit, cancelled restore | No cross-gap run. Preserve prior clean work and charge the attempt. No invalid price or false settled sample. Partial rows and discarded rows handled independently. No idle credit. Validate debt inequalities and eventual coverage after normal service resumes. |
| All legal ceilings, one arm and no room, plus profile variants if implemented | No unpriced division, no required profile, no uncaptured arm. Assert initial order, invalidation and bounds. If profiles are included, verify rejected schema, stale panel, matched panel and missing cells. |
| Optional fractional observations | Exhaustively enumerate acceptance subsets on fixed columns for e=1…7. Check each Sᵢ against the summed probability of all patterns surviving i. Include all-zero, all-one, internal rescue, capped extents, one-hot, mixed laws, incomplete masks and discarded rows. Step vectors must reproduce the hard update exactly. No conditional update can exceed its exposure. |
| Queue accounting and interventions | Start empty, at steady K0 and at steady high width. Assert total charge equals generated work and switch damage, including terminal minus opening balance. Verify matched identical pulses give zero net gain and a delayed synthetic loss reverses a favorable first-round estimate. |
| Continuation and switches | Verify exact count bytes through live suspension, RAM, SSD and lane exchange. Check resets on append, stripped checkpoints and rejection of stale identities. Force K0→max→K1→K0 and check pending DFlash features or MTP hidden state, recurrence, KV and published counts. |
| Leaf isolation | Compile the Qwen4 family for both leaves in a normal non-HIP build. Confirm the Flash footer stays at 256 bytes and tag 0x51440003, and the 35B DFlash tag and size change together. Exercise existing CPU tests for Flash timing and logs and 27B arm selection. No Flash inference or helper hardware. |

**Small deterministic fixtures.** First test the following by hand against the actual chooser, independent of the replay. The local CPU screen also reproduces them (`out/adaptive-picker/chain_fixture.cpp`).

* Fresh C4, static full room, no profile, four eligible rows. Every positive round rejects the first draft, every row publishes one root, and duration is `10 × (1+K)` ms. No interruption or timing noise. For maximum K from 1 through 7, first M is respectively 1,2,2,2,2,3,3. With N=3 the first six widths are 2,2,1,1,0,0. With N=7 they are 3,3,1,1,0,0. All six are anchors, followed by ordinary K0. At N=1 skip the duplicate K1 pair. K0 must remain reachable even without acceptance trials.
* Fresh single row, K3, extent 3, depth 1 and both licensed tokens published. Common and K3-specific (success,trial) pairs become (1,1), (0,1), (0,0). The next K3 estimate before any other decay is y≈2.397275 and v≈1.165486. Repeat with one published token out of two and verify no positive or negative trial. On discard preserve evidence exactly.
* C4 with room [0,1,3,0] and N=7 offers adaptive K0–3. K3 uses extents [0,1,3,0] and a width-four packet. Forced K7 uses the same extents in a width-eight packet. All-zero room is compulsory K0, with no new price observation. Replace one logical request on the same lane between two otherwise identical rounds and check that the timing block closes.

Update the two targets' real Program/Engine tests, trace readers, startup validation and the cancelled-copy timing regression where affected. The **35B** Engine test is compiled from `tests/targets/qwen3_8_flash_next/test_engine_real.cpp` with the 35B leaf definitions. Use the registered 35B modes in `tests/CMakeLists.txt`. Keep Flash-specific fixtures intact. Run the exact host implementation through the offline tests before candidate GPU A/B, including clipped walks, singleton guards, length changes and suspensions. Report deviations from section 5. Do not turn a known performance regression into a passing assertion.

#### Optional verifier qualification

Only for the separate fractional-evidence experiment. The initial count-based implementation does not need CUDA changes. Skip the two paragraphs below for the first release.

Extend `tests/ops/test_speculative_round.cpp` using its independent p-less support oracle. Decode represented BF16 logits, masks, actual FP32 selector probabilities (sum duplicates), temperature, exclusions and fallback into FP64 target laws. Compute p, Z and h by the full logical vocabulary formula, including the terminal h, and enumerate the acceptance patterns. Check per-hop h and the resulting host S against this oracle. Include exact boundary cases, small and product vocabulary paths, width 1/3/7, batch 1/4/12 where supported, one-hot Nano, truncated rows and mixed laws. Use an absolute probability tolerance derived from propagated FP32 normalization error on well-conditioned inputs. For a near-zero denominator check the defined degenerate case and induced distribution separately. Do not set the tolerance from a comparison of two kernels. Verify the new output never changes existing licensed tokens, counters, RNG keys, residual, calibration or state on the same forced shape and draws. Run the applicable sanitizer cases for both kernel paths.

Use three matched builds on identical traces. Compare the count baseline with emission off, emission on while still consuming counts, and fractional updates. First isolate packet cost and fixed-arm correctness. In the third build change **only** the S input including the first-hop detector. Feed it into the same policy and force identical shapes for the initial paired correctness checks. Then let the two estimators make independent decisions when measuring throughput. Report predicted versus observed survival by law, extent and shape, omissions, log loss or Brier score on held-out next observations, switches, time and published rate. Calibration of conditional counts on a single visited path cannot substitute for next-round accuracy. Require the P and S gates below and a positive lower paired 95% bound on the mean log throughput ratio over counts on the predeclared p-less workload mix, with no material point regression. Freeze the mix before collection, equal weight per feasible identity × C × workload cell unless actual offered traffic weights are supplied. If inconclusive, omit the threshold transport and use counts. Never turn this into a second user-selectable picker.

### 8.3 Live comparisons

Use `tools/bench/run_serve_concurrency.py` for saturation and whole-corpus service. It currently knows Nano and 27B. Add 35B's target profile, n-gram option, actual KV support and startup verification. Use the existing Nano profile. Update `run_adaptive_draft_sweep.py` and `run_adaptive_draft_mixed.py` only as needed to drive these identities, preserving existing 27B use. Record exact ceiling, backend, forced width including explicit zero, allocation, seed and sampler. A profile name alone cannot distinguish fixed K3 from adaptive through K3. Reject a run if the first eligible full-room records do not match the intended control. Keep normal service free of per-request overrides. Split campaigns into resumable points with separate results for baseline and candidate builds.

Let **P** be the per-point decision. Compare paired throughput across seed/session blocks against separately selected F and the current product. Require median ≥.97 F, with no confirmed point below .95 F, and no regression against current beyond measured noise. Use controls A/A in the same session. A noise allowance above 1% means inconclusive for a 1% claim. Report minimum, p10, median, p90, geometric paired mean and paired 95% intervals resampling whole blocks including winner selection. Require the lower bound for the median ratio ≥.97 and for current ≥1 minus the measured noise allowance. Flag every single ratio below .95, rerun its matched controls and reject reproducible losses. For divergent generation a single unlucky seed cannot establish a population floor. A literal per-request guarantee is impossible by section 1. **S** adds throughput ≥1.00 F with lower bound ≥1.00 on heterogeneous whole-stream work. Any incorrect publication, state, output-law violation, OOM at a supported configuration, unexplained error or material per-row tail regression blocks acceptance. Indeterminate points remain open. Do not average over a failed point.

| Panel | Mandatory cells and controls | Gate |
|---|---|---|
| Each migrated identity | Every feasible compact C=1…12. Saturated and draining 4096+1024. Prose, code, long reasoning with answer transition, tool/JSON, low-acceptance multilingual. Greedy and p-less at registered temperatures (Qwen T1.5, Nano T1.0). Plain sampling, plus pinned vs online proposal temperature on 35B. Fresh, warm and forced fixed including root where legal. | P per cell and law |
| One-shot | Cold Engine vs warm in-memory. Add matched and stale 35B profiles only when evaluating that option. C1/2/4/8/12, 8/32/64/256 output tokens, independent prompts. Report startup and amortization separately. | P for default and optional mode separately. Disclose short failures. |
| 35B | K0–7 forced under a K7 ceiling, smaller explicit ceilings, masks and resolution, compact transitions, all-VRAM and actual host-tail configuration if reachable. Include ordinary decode and stock fixed controls. | P, including capacity and capture overhead vs stock |
| Long context | 4K, 64K, 256K, 400K and 1M where supported, homogeneous and one-long-many-short, prefill breaks and KV window boundaries. Test feasible lane counts and record the actual allocation. Do not multiply maximum per-lane context by 12 without funding. | P for static, S for changing streams |
| Nano | Forced MTP K0–3 under one ceiling, ordinary, stock fixed K1–3, long divergent decode, restart after prefill, matched and dispersed prompts, decreasing/increasing copy slots and forced switches. Include masked MTP and reasoning caps. Add historical T1.5 at C8/C12 for diagnosis. | P at production T1.0. Report the diagnostic comparison separately. |
| Service | Backlogged and replayed arrivals, staggered stops, C changing every 1/2/4/8 rounds, mixed laws, interrupted prefills, live suspension and restore, 12-lane S10 ladder mix. Concurrent opencode code reviews using `out/qwen4/review/oc.sh`, isolated repositories and fresh sessions with request logging. Compare useful task completion as well as rate. | S per stream and concurrency, report tail effects |

Use randomized, counterbalanced same-session blocks (ABBA and reversed, rotate widths). Keep workloads, clocks, precision, preconditioning, graph plan and noise controls matched. Treat fresh engines and warmed continuations separately. C1 p-less can vary ±30%. Start with at least 12 independent seeds and increase based on observed paired scatter, for example `ceil((1.96 s_log / log(1.03))²)` blocks for a roughly 3% mean precision target. Reserve independent confirmation blocks after selection. Use at least three independent sessions per Nano point, five or more at C8/C12 given the 695–828 history. Greedy verify widths can change floating-point paths. Compare matched forced/fixed state transitions on identical shapes, target distributions and behavioral criteria across widths. Never condition the winner on matching generated text. A historical run or a 1–2% cross-session difference cannot establish an improvement.

**Focused test route.** Check free VRAM before GPU work and respect existing services. In a configured `ninfer-builder` build with `BUILD_TESTING=ON`, use CTest directly. The repository's broad `--real` wrapper requires 27B weights. This feature can test the two requested targets without that dependency. Host inputs on this machine are `/srv/bulk/ai-models/qwen4/qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer`, `/srv/bulk/ai-models/qwen4/qwen4-35b-a3b-ngram/ngram_table.int8.bin` and `/srv/bulk/ai-models/mistral5/mistral5-nano-mxfp4-mxfp8.ninfer`. Set the three variables below to the corresponding **container-visible** paths. Choose the build directory for the checkout and run serially.

```sh
set -eu
: "${BUILD_DIR:?}" "${NINFER_QWEN4_35B_A3B_WEIGHTS:?}" "${NINFER_QWEN4_35B_A3B_NGRAM_TABLE:?}" "${NINFER_MISTRAL5_NANO_WEIGHTS:?}"
export NINFER_QWEN4_35B_A3B_WEIGHTS NINFER_QWEN4_35B_A3B_NGRAM_TABLE NINFER_MISTRAL5_NANO_WEIGHTS
test -r "$NINFER_QWEN4_35B_A3B_WEIGHTS"
test -r "$NINFER_QWEN4_35B_A3B_NGRAM_TABLE"
test -r "$NINFER_MISTRAL5_NANO_WEIGHTS"
cmake --build "$BUILD_DIR" --target ninfer_qwen4_35b_a3b_engine_real_test \
  ninfer_mistral5_nano_program_real_test ninfer_mistral5_nano_engine_real_test \
  ninfer_adaptive_draft_test ninfer_qwen3_6_adaptive_arms_test \
  ninfer_flash_next_round_timing_test ninfer_flash_next_speculation_log_test
ctest --test-dir "$BUILD_DIR" --no-tests=error --output-on-failure -j1 \
  -R '^ninfer_(adaptive_draft|qwen3_6_adaptive_arms|flash_next_(round_timing|speculation_log))_test$'
ctest --test-dir "$BUILD_DIR" --no-tests=error --output-on-failure -j1 \
  -R '^ninfer_qwen4_35b_a3b_(verify_parity|resident_tail|automatic_pool|dflash_.*)_real_test$'
ctest --test-dir "$BUILD_DIR" --no-tests=error --output-on-failure -j1 \
  -R '^ninfer_mistral5_nano_(program|.*_mtp)_real_test$'
```

Run the new `ninfer_adaptive_chain_test` when added, and each target's new forced-arm cases. The current filters select 4 controls without model weights, 10 real 35B cases and 7 real Nano cases. Inspect the names and outcomes, including exit 77. A skipped or missing case counts as untested. If working on one target, run its build targets and filter independently. Never point the 35B binary at Flash-Next weights.

For example, the existing harness can collect this single adaptive control after selecting the Nano artifact and an unused loopback port inside the builder. Record the actual C, KV loan and MTP mode from the server log. This is one control for the expanded harness, with no forced K0 support in the current server.

```sh
python3.11 tools/bench/run_serve_concurrency.py \
  --serve /build/apps/ninfer-serve \
  --artifact "mistral5_nano=$NINFER_MISTRAL5_NANO_WEIGHTS" \
  --mode mtp3 --adaptive-draft --sampling p-less --p-less-temperature 1.0 \
  --suite decode-saturation --concurrency 12 --decode-tokens 8192 \
  --max-context 16384 --kv-capacity auto --kv-dtype fp8 \
  --port "$PORT" --output "$RUN_DIR"
```

### 8.4 Order and rollback

1. Save the stock build and baseline configuration. Establish telemetry and the qualification override without changing production selection. First measure Nano K0–3 at C8/C12 and 35B K0–7 on C4 code and C12 prose. Check sampled rows, pricing clock, all-row failure and exclusion flags before using results.
2. Land the common count controller and deterministic CPU fixtures on the working branch. Integrate **35B first** as the fixed-placement control. Prove leaf isolation, startup invariance, same-width semantics, continuation identity and mask safety. Then integrate Nano with its own MTP image version, raw walk capture and settlement timing. Keep each change independently revertible.
3. Validate transitions, then replay with the actual chooser and perform the frozen P and S comparisons per identity. Report stock, best fixed, candidate, uncertainty, source of K0, worst point and why any gate remains open. No Flash-Next throughput gate. If 35B or Nano fails, revert the failing integration and its cache identity as a unit. Qualify the remaining change against its own controls. Any later shared-rule change reopens both migrated targets.
4. Only then try the optional verifier or 35B profile work, each against the qualified count baseline. Require its own correctness and net benefit. Discard unsuccessful experiments. Restore the prior binary with its matching cache directory on rollback. Do not introduce a per-model width table or gate the two-model release on future research.

## 9. Contract text at qualified cutover

Apply these passages only when the relevant target qualifies. Split the wording by identity for a staged release. Preserve Flash-Next and 27B behavior, documentation, option validation, tests and header comments. Omit the profile and probability passages unless their separate experiments ship.

**AGENTS.md** — in the 35B paragraph replace “with the shared online picker” with “with the adaptive chain controller”. In the Nano paragraph replace “adaptive by the shared online picker (Program-wide hop hazards with probe rounds) or fixed” with “adaptive by the chain controller or fixed”. Insert before the workload paragraph

> Qwen4-35B-A3B DFlash2 and Mistral 5 Nano MTP share a host controller for adaptive chain width. Each compact batch selects a width from K0 through the applicable ceiling using per-request prefix acceptance and measured service times for each shape. The controller occasionally rechecks alternatives and requires no warm-up. Timing belongs to the Program. Acceptance evidence follows the logical request through live suspension and resets on a new turn.

**`docs/cli.md`** — in the speculative startup list separate 35B from the K3 statement. Preserve the 27B and Flash-Next defaults. The startup resolver already uses `kQwen4DraftCeiling=7`. Replace the 35B selection sentence with

> With its companion, Qwen4-35B-A3B defaults to adaptive DFlash2 through K7 and uses the full shared proposal head. K0 verifies only the root. The chain controller learns the cost of each batch shape and the accepted prefix of each request.

Replace the Nano paragraph through “settles at K0” with

> Mistral 5 Nano uses its MTP head when present. `--draft-tokens N` sets the ceiling in 0..3, where 0 selects 3. Adaptive MTP chooses K0 through that ceiling. Draft steps use greedy proposals from the NVFP4 output-head copy. Verification uses the BF16 head and one-hot proposals under every sampler. Nano rejects `--lm-head-draft` and the DFlash options.

In the `--adaptive-draft` option table retain the 27B and Flash behavior and use the following description for these two models

> On Qwen4-35B-A3B and Mistral 5 Nano, choose one available chain width for the live batch from estimated published tokens per second. The Engine learns during generation and periodically tests other widths. Enabled with automatic DFlash2 or MTP on these models.

**`docs/maintainer/concurrent-inference-architecture.md`** — add a subsection on the shared chain controller after section 1.4, keeping section 1.1's 27B description

> The Qwen4-35B-A3B and Mistral 5 Nano Programs select one width for each compact speculative batch. The shared host controller sums expected prefix progress within row limits and divides by observed service time. Repeated measurements are interruptible at every scheduling boundary. Membership changes, prefill and copy overlap break continuity. Only resolved, observable walks supply trials. Aborted work still consumes time. Acceptance evidence survives live suspension. Timing and exploration state remain in the Program.

For qualified fractional feedback only, append

> On positive-temperature p-less chains, conditional prefix probabilities supply fractional successes and exposures. Publication and statistics always use the actual resolved counts.

**`include/ninfer/ops/speculative_round.h`** — append to the chain Op's output contract when fractional feedback qualifies

```cpp
// Optional block_thresholds is contiguous FP32 [K,B], hop contiguous.
// For positive-temperature p-less rows it receives the block acceptance
// thresholds h_1 through h_extent, including h_extent = p_extent.
// All other entries are unspecified. The output does not affect sampling.
// A one-hot proposal is supported without selector or calibration tensors.
```

**Header comments** — introduce `src/runtime/generation/adaptive_chain.h` with

```cpp
// Host controller for 35B DFlash2 and Nano MTP. The Program supplies executable
// shapes and row limits. Rank each shape by the sum of request prefix survival
// yields divided by its own measured seconds per round. Untested shapes can
// borrow a price for ranking. Only their own observations establish a price.
// Repeated-arm blocks end on scheduling interruptions. Independent time credit
// revisits the oldest eligible shape even if its estimate is unfavorable.
// Resolve once after publication counts are known. Age committed zero-draft
// rows without inventing trials. Keep timing and credit out of continuations.
```

Replace `SpeculativeOptions::adaptive_draft`'s comment in `include/ninfer/types.h` with

```cpp
// Enable the target's adaptive width policy at startup. The configured
// ceiling bounds its choices. Each row retains its own publication limits.
```

Replace Nano's `DraftSelection::Adaptive` comment and the two migrated Programs' controller member comments with

```cpp
// The shared host picker chooses one legal arm for the compact batch.
// Per-request prefix counts survive live suspension. The Program retains
// price observations, intervention credit and the pending block.
```

Remove obsolete margin and probe comments only on the changed paths. For the Nano and 35B qualification controls use

```cpp
// Qualification only. Override the next and subsequent decisions until
// cleared. Require an executable arm within the startup ceiling. Preserve
// row limits and record the executed shape through normal resolution.
```

Update the matching 35B and Nano passages in README, `docs/serving.md`, the startup option and logging comments, CLI/server help and affected benchmark documentation. Keep historical measurements dated. The server option text for numeric logging is

> `--speculation-log PATH` appends numeric lane, batch and request statistics for Qwen4-family DFlash2 or Mistral 5 Nano MTP.

Only when 35B timing profiles qualify, add

* `--build-draft-prior PATH` runs NInfer's timing warm-up for Qwen4-35B-A3B with all experts resident in VRAM, writes a profile and exits before listening.
* `--draft-prior PATH` loads a matching NInfer timing profile on that placement. Missing cells learn online. These two profile options are mutually exclusive and disabled by default.

## 10. Release decision

Proceed with the two-target count baseline. **Keep the current shipping behavior for any target that has not passed.** The largest unknowns are Nano's actual in-mode K0, delayed expert-cache costs, counterfactual acceptance on divergent text and the cost of exploration on short requests. A failed point needs measurement or a revised rule followed by held-out validation. Retain FX1 and the 27B picker. No result here qualifies a change on either excluded model.
