# DeepSeek-V4.1-Flash 1214: quantization-damage record

This is the DeepSeek-V4.1-Flash 1214 instance of
[`docs/maintainer/quantization-damage.md`](../docs/maintainer/quantization-damage.md): what
each step found, what was decided, and what is still open. Calibration data is private and is
never quoted here; all numbers are aggregates. Times are US Central.

Current corrections: [2026-12-21](#corrections-2026-12-21), [2026-12-22](#corrections-2026-12-22). Lists of 01:54 are superseded by the
[spare-2 lists](#lists-as-built-calculated-0246-to-0515).

## Target and constraints

- 40 layers, hidden 5,120, 384 routed experts per layer (top-6) plus one shared expert,
  Engram n-gram memory at layers 1 and 14.
- Source formats: routed experts MXFP4 (E2M1 with an E8M0 scale per 32, about 18.4 MiB per
  expert); attention and shared experts FP8; router, norms, indexer and compressor BF16;
  hyper-connections and attention sinks FP32.
- Device budget: 96 GB across one RTX 5090 and two R9700 helpers. The shipped builds keep 192
  of 384 routed experts per layer.
- Shipped builds:
  - **1017:** ISTA-DASLab GSQ-RCO Coder.
  - **cal1:** 1214 quantized with our calibration through the llama.cpp quantizer.
  - **Shared codec map** (identical in both):
    - routed down IQ1_M in 28 layers, IQ2_XXS in 8, IQ2_XS in 4;
    - routed gate/up IQ1_M in 16 layers, IQ2_XXS in 17, IQ2_XS in 7;
    - Q5_K for the shared experts, output head, token embedding, attention output and q_b;
    - Q8_0 for attention kv and q_a;
    - BF16 for the router, indexer and compressor;
    - F32 for norms, sinks and hyper-connections.
- Data identity: the hosted DeepSeek flash API serves full 1214. All Fire Emblem decompilation
  transcripts are hosted 1017. The private alias served 1017 from 2026-12-14 09:15 and cal1 from
  2026-12-18 09:30. Opus-written rows are excluded from scoring.

## Problem

- 1017 and cal1 loop, fail to stop, or keep deliberating after their answer.
- A replay of one real request (2026-12-18, 94 vs 90 samples, p-less T 1.0) showed cal1 failing
  the turn-control decision after closing its reasoning: 10 failures vs 1017's 0 (McNemar
  p = 0.004).
  - 9 of the 10 ran to the 32k length cap; 1 wrote visible post-answer deliberation.
  - Tool-call finishes: 8 vs 21.
- The loop panel had cal1 at 0/9 and 1017 at 2/9.
- Usage-ranked selection never scored turn-control rows. 0 of the KL rows targeted
  end-of-turn.

## Step 1: formats and baseline (2026-12-17)

- Damage on assistant-generated positions:
  - pruning (1214 keep): 0.035 nats, top-1 94.9%;
  - quantization (cal1) adds 0.043 nats, top-1 93.9%.
- Quantization error sits in the routed experts: relative RMSE 0.27–0.33, max 0.44. Every
  other class is at or below 0.07.
- **Decision:** routed experts are natively MXFP4, so protected experts are stored as source
  MXFP4 records, which is exactly lossless. No Q8/BF16 or NVFP4 conversion. The 5090 runs MXFP4
  natively; NVFP4 is larger per weight; the R9700 has no FP4 hardware.

## Step 2: super experts

- **Initial blind spot:** the turn-control selector scored only rows it owned, which excluded
  the first token. Fixed by an unowned-row screen, with all nominations sent to ablation.
- **Nomination:** 52 distinct (layer, expert) candidates, 22 of them on the first token. They
  mostly write residual channel 2455. One first-token chain expert per layer from L15 to L35.
- **Ablation** (full 1214, 14 holdout entries, 2,962 rows; done 2026-12-18 21:56). First-token
  peak on channel 2455:

  | Layer | Full | Minus the 52 | Random control | Exposure control | cal1 |
  |---|---:|---:|---:|---:|---:|
  | 20 | 39,936 | 2,752 | — | — | 10,304 |
  | 25 | 139,264 | 2,848 | — | — | 58,880 |
  | 39 | 235,520 | 5,728 | 235,520 | 238,592 | 94,208 |

  The controls leave the peak intact, so all 52 are confirmed. A second scan over diverse
  inputs (2026-12-18 22:24) found the same chain.
- **Shipped builds:**
  - 1017 and cal1 each miss 21 of the 52; 13 are missing from both.
  - Of the 22 first-token experts, 1017 kept 13 and cal1 kept 10.
  - cal1's peak matches the full model through L19 and then drops about 4× at L20, where e180
    is missing.
- **Decision:** all 52 are protected as source MXFP4.
- **Second blind spot (found 2026-12-19 by candidate 2's 4a BOS gate):** step 0 nominated by
  absolute output size and only at the first token, so it never screened L0–L14 for relative
  contributors.
  - Candidate 2 had **pruned** three dominant first-token routes: 14:199 (router weight 1.242),
    16:3 (1.359) and 18:350 (1.255). The packed first-token peak missed the full model's
    L14 rise (1,016 → 1,280; packed 1,012, error 0.21). L16–19 were 13–16% low, L23 failed,
    and from L28 the error was ≤ 5%.
  - The component swap puts the entire own-layer loss on those three routes. Engram, mixing,
    attention, the shared expert and the router contributed 0. L15/17/19/20/23 only inherit
    the deficit.
  - Counterfactual: candidate 2 plus the three at source precision brings the worst layer to
    0.045, and every layer passes.
  - cal1 lacks the same three plus 21:320; its unquantized step-0 arm is already 74% low at
    L20.
  - Report: `out/tmp-vw/DIAG-C2-BOS14.md` (max-c2 worktree).
  - An all-layer screen over every token class (first token, delimiters, template control
    tokens including think-close, end-of-turn and DSML, and post-think-close content) is
    running and sets candidate 3's protected additions (`DIAG-C3-MASSIVE.md`).

## Step 3: super weights (2026-12-19 01:15)

- The 207 protected records are bit-exact against the source.
- **Shared experts:** Q5_K loses at most 0.9% on their outlier weights. No change.
- **Attention output projections:** scanned; none flagged.
- **Clipped carriers on channel 2455:** four unprotected routed experts carry outlier weights that
  IQ2 clips:

  | Expert | Evidence | Worst error |
  |---|---|---:|
  | L8 / E237 | earliest first-token contributor, 10 tied peaks | 31% |
  | L10 / E102 | early first-token contributor | 22% |
  | L10 / E278 | early first-token contributor | 8% |
  | L39 / E182 | late, ordinary tokens, outside the causal 52 | 43% |

- **Decision (user, 01:24):** protect all four as source MXFP4 in candidate 2, about 75 MB.
  Protection is cheaper than an ablation test.

## Step 4: turn-control experts

- Collected on full 1214 over 3 sealed sweeps (466,672 / 481,962 / 398,980 rows), with
  bootstrap agreement between the audited halves.
- The selector added 70 protected experts to cal1's keep.
- Turn-control rows are included in the importance matrix with explicit weight.
- With the super experts this makes 207 source-MXFP4 records in candidate 1.

## Step 5: keep and codec map

- **Candidate 1** (run max-1214-protected-01, pack PASS 2026-12-19 01:11):
  - the cal1 192 core, the 207 protected records, and S-fill extras within a 16.35 GB budget;
  - 1,702 extra records, widths up to 297 per layer, 9,382 kept layer–expert pairs;
  - 93.5 GB superset artifact.
  - Kept as the fallback.
- **Candidate 2** (run max-1214-protected-02, the release candidate):
  - candidate 1 plus the four super-weight carriers, for 211 records;
  - drops the four lowest-value extras to fit the budget. One of them (L17/E342) fired on 1 of 601
    turn-control rows and on 7,200 ordinary rows; that was accepted.
  - Step 1 collection reruns because the routing changed.
- **Decision (user, 2026-12-18 23:41):** keep the protected experts as source MXFP4 for this
  build. Revisit quantizing them only after production shows no loop, stop or post-answer
  failures, and then as a measured A/B.

## Step 6: small tensors

| Item | Status |
|---|---|
| Token embedding | Decision (user, 2026-12-19 01:45): exact source BF16 in candidate 2 (+0.87 GB host RAM, no VRAM, no speed cost); needs binder support for a BF16 embedding (in progress) |
| Output head special-token rows | Byte-trade arm B-special: the 16 control-token rows in the head and the embedding at exact BF16 (210 KiB), rest Q5_K; reviewed, queued after the B-head arm |
| Attention output | scanned, none flagged |
| Shared experts | Q5_K adequate on the scan; arm A-shared (Q8_0) measures it |
| Norms, router, sinks, hyper-connections, indexer, compressor | already source precision |
| Engram (IQ4_NL) | FP8 vs IQ4_NL A/B queued after the byte-trade arms; needs the FP8 table (about 200 GB) |
| Sink-token KV precision | dropped: DeepSeek KV uses the model-defined format (`--kv-dtype` selects nothing); attention sinks are FP32 |

## Step 7: byte-trade study

Arms, all paired against full 1214 with the null arm as the noise floor, scored on all rows and
separately on turn-control rows:

- null;
- routed-matrix promotion arms first;
- A-shared (shared experts at Q8_0, +0.53 GB), B-head (output head at Q8_0, +0.25 GB) and
  B-special (special-token rows only) last: the gap split shows dense parts and head near zero
  (user, 2026-12-19 21:45).

The null arm is running (2026-12-19).

## Step 8: gates

**Production sampler** (user, 2026-12-18 21:26): DeepSeek's official preset, T 1.0 and top-p 1.0
(`--no-p-less-sampling`). Every sampled gate uses it for both arms.

**Order** (user, 2026-12-19 00:43): step 3 correctness, then the 4b incident screen, then 4a
quality. Speed reports, and blocks only below 0.5×.

**Monday release rule** (user, 2026-12-20 ~10:00): a 1214 candidate must beat cal1: no
regression on the applicable relative checks and at least one improvement across 4b and 4a.
Use `--release-rule beat-cal1` on both gates. In 4b, judged leaks cannot exceed cal1 on the
100 paired seeds, tool calls can be at most five percentage points lower, and the nine loop
trials must be no worse even at the upper bound for censored trials. The other incident checks
still apply. In 4a, the per-layer first-token peak becomes report-only, the protected damage
screen still gates, and both views must have a nonnegative upper bound on the paired 95% CI
for KL gain (cal1 minus candidate). Release also requires a 4b improvement or a positive lower
bound on at least one KL view. Strict still requires positive lower bounds on both views.
A strict 4b PASS also admits beat-cal1 4a, not the reverse. Step 3 and the multi-context screen
are unchanged. Use the default `strict` absolute rules for this week's iterations.

| Gate | Content | Status (candidate 2) |
|---|---|---|
| Step 3 | admission, speed sentinel, numerics, served smoke; seals artifact, server and image | PASS, attempt 9 (2026-12-19 14:51) |
| 4b | one-host ABBA incident screen against cal1: 100 paired seeds + 9 loop trials | FAIL, attempt 2 (15:45): leaks 3 vs cal1 14 (rule ≤ 1); tool calls 1 vs 9 (rule ≤ 5 points lower) |
| 4a | per-layer first-token peak within 10% of full; protected damage screen; paired KL vs cal1 on coding and decomp, Opus rows masked | FAIL, attempt 2 (16:20): first-token gate at L14, L16–19 and L23 |

## Candidate 2 results and leak root cause (2026-12-19)

**Step 3.**
- Attempts 4–8 failed on harness faults:
  - a torch import;
  - the server warmup counted in the DSpark check;
  - a cal1-only copy-coverage check;
  - the eager cold-helper launch starting too late (fixed in 9b0b7d06f; graph serving is
    unaffected);
  - a commit that moved the sealed measurement worktree's bound revision.
- The decomp P5 batched and verify floors are missed and recorded, not gating: top-1 0.906 at
  B4/B8, mean KL ≤ 0.013 (`DIAG-C2-P5NUM.md`). Helper copies are ruled out. Whether the B ≥ 4
  batch-shape effect is legitimate regrouping or a bug is open.

**4b.**
- Attempt 1 failed on a server bug: logprobs.content listed the 19 bytes of the DSML
  tool-block opener. The cause is frontend.cpp:559 labeling a token's channel before parsing
  it. Reader tolerance is in e78cc3fcf; the server fix is queue row 14.
- Attempt 2 failures by mechanism:

  | | Failures | Runaway to the length cap | Leak after a stop |
  |---|---:|---:|---:|
  | Decomp | 3 | 1 | 2 |
  | cal1 | 14 | 13 | 1 |

  - McNemar p = 0.003, in decomp's favour.
  - Loops: 0/9 for both.
- Tool calls: decomp 1, cal1 9. That turn needed no tool (`DIAG-C2-4B-TOOLS.md`): 7 of cal1's
  calls were ask-user confirmations after a complete answer, and decomp answered completely
  with a plain-text offer instead.

**Leak root cause** (`DIAG-C2-LEAKS.md`).
- Every failure in both arms follows the same path: after a complete answer, the model puts
  high probability on think-close (128822) in content, with EOS ≈ 0. The frontend masked
  think-close outside reasoning, so the model kept deliberating visibly.
- The signal (P(think-close) > 0.10 in content) separates the outcomes perfectly:

  | | Rows with the signal | Of those, failed | Rows without it, failed |
  |---|---:|---:|---:|
  | Decomp | 3 | 3 | 0 |
  | cal1 | 28 | 14 | 0 |

- It is a confident choice, not a near-tie. The risk factor is a short reasoning phase (50–150
  tokens) followed by a draft written as content.

**Hosted full 1214 on the same panel** (`HOSTED-4B.md`; the user allowed this measurement).
- 0/100 failures: 93 stop, 7 tool calls, 0 length cap.
- Maximum content P(think-close) 0.025; 0 rows carry the signal, including the 36 rows with
  short reasoning.
- **So the confusion is compression damage, not base-model behavior.**
- Hosted vs decomp leaks: p = 0.12, unpaired.

**4a.**
- Attempt 1 failed on a harness fault: short codec names were passed to the decoder (fixed in
  0df9160de).
- Attempt 2 failed the first-token gate. The cause is the pruned routes above, in step 2.
- The leak link is plausible but unproven. Leak rate ranks with the first-token deficit: full
  0, decomp 3, cal1 14. The direct test is a three-arm think-close logit check at decomp's
  leak positions.

**Mitigation:** frontend commits 6c53ca05d and 5405fb2c3.
- Think-close after visible answer text ends the turn like EOS: finish "stop", hidden, 1
  completion token.
- Reasoning, DSML and constrained modes are unchanged. Review: GO.
- An unsealed A/B (`EOT-AB.md`) on decomp and cal1, plus a thinking-disabled panel, is pending.
- Rebuilding /build/deepseek-1214-max-c2 changed the binary that step 3 bound, so candidate 2's
  sealed receipts cannot be replayed.

**Tooling.** Fast reference decode: packed expert banks are decoded by a torch byte gather on
the device (ddce56d89; review GO). On first CUDA use, check one IQ2_XXS layer against the CPU
path and log the peak reserved memory.

## Candidate 3 plan (user agreed 2026-12-19)

1. Run the end-of-turn A/B.
2. Run the all-layer, all-token-class massive-activation screen, which yields the protected
   additions.
3. Candidate 2 plus those additions as protected source MXFP4: at least 14:199, 16:3 and
   18:350, about 56 MB.
4. Re-freeze, pack (3–6 CPU h), then step 3 → 4b → 4a.
5. Re-gate 4b's tool-call rule against the full model's rate (hosted 7/100) rather than cal1's,
   with the owner's approval.

## Process review (Fable, 2026-12-19, `out/tmp-vw/REVIEW-DAMAGE-PROCESS.md`)

Verdict: the process was not sufficient to claim it found everything that matters. The generic
guide is revised to the behaviour-anchored order. The findings that apply here:

- **The proxy is unvalidated.** Ablating all 52 confirmed super experts cost 0.0018 nats against
  0.0019 for a random set: the peak fell 98% and KL did not move. The link from peak to leak
  is unproven.
- **Architecture doubt.** Attention is a 128-row window plus up to 512 index-selected
  compressed rows with a learned sink, and the leak decisions sit about 47k tokens after BOS.
  Whether position 0 is attended there has never been measured.
- **The running screen's regime.** Six synthetic sequences, 697 tokens in total, with one
  think-close-in-content position. It cannot certify long context, index selection, tool
  boundaries or the real leak state, so it serves as a hypothesis generator only.
- **Attribution shape.** One-at-a-time and linear, from the full model with routing fixed.
  Shipped damage is joint, and pruning 14:199 raises its substitutes' weight about fivefold,
  which nothing attributes. A CPU dominant-route census over the existing route logs would
  have found 14:199, 16:3 and 18:350 before candidate 2 was packed.
- **Data.** The full model never enters the leak state, so full-model selectors cannot see its
  routes. Behaviour must be measured on the compressed build's own trajectories.
- **Screen criteria.** The 10% norm criterion is quadratically insensitive and blind to codec
  noise. Dense tensors were cleared by weight RMSE, with no index top-k check. Turn anchors are
  only 0.24% of the importance mass. The batched top-1 question is still open under 4b.

Decisions (2026-12-19):
- Candidate 3 adds 14:199, 16:3 and 18:350 (56 MB, harmless).
- Hold further protected additions from the running screen, and any claim that candidate 3
  repairs the leak, until these have run (about 2–3 GPU h):
  - the position-0 patch test on the think-close logit at the leak positions;
  - the row-0 attention measurement at those positions;
  - the gap decomposition (full / source-pruned / IQ experts / packed).
- Run the CPU route census before the freeze.

### Review coverage: scheduled for the evening of 2026-12-19 vs deferred

**Scheduled for the evening.** Together these decide candidate 3:
- the route census (item 4), complete;
- the position-0 patch test (P0-1);
- the row-0 and sink attention, and the full-vs-packed index-selected overlap, at the leak
  decision points (P0-2);
- the gap decomposition at the 3 leak continuations, plus more positions where feasible
  (item 2, partial);
- the running activation screen, as a hypothesis generator only (still on the old
  thresholds).

**Reassessed (user, 2026-12-19 evening: agents add the tooling).** Now also scheduled before
Monday:
- items 1, 2 and 5 (forward-only greedy add-back) and P1-3, plus the long-context part of item
  6: the decision-metric agent, on at least 20 contexts and 200 positions, with a null arm;
- item 7, the corrected-criteria screen (it must reproduce the known 55), and the wider P1-6
  weight scan (CPU);
- P1-4: the durable-only control and the first divergent operator against its oracle;
- item 8: the multi-context incident screen, built and dry-run tonight and run on candidate 3
  on Sunday, with a hosted full-model arm.

- P1-5, the turn-control importance-weighting A/B (user, 2026-12-19): built overnight on the
  CPU from the HDD media-pool source copy
  (/mnt/mediapool/jared_things/local_llm/models/deepseek_v4.1_flash_1214), so it does not
  contend with the NVMe streaming. Packs go to the media pool.
  - W0 is the sealed provisional candidate 3, `max-1214-protected-03`: c2 + 14:199, 16:3,
    18:350, with the current importance matrix.
  - W1 is the same keep with turn-control anchors at about 15% of the importance mass instead
    of 0.24%.
  - If the census or add-back adds experts, W0 is rebuilt with the final list. The weighting
    comparison stays valid.

Full backward-pass attribution (user, 2026-12-19 late evening): no longer deferred.
- Tooling is built tonight on the CPU: per-layer checkpointed autograd over the streamed
  reference forward, with replay-prefill semantics, covering routed records (kept, pruned and
  IQ) with routing redistribution, and every dense tensor class.
- Validation: a finite-difference check, then estimate vs measured add-back on at least 10
  candidates (correlation ≥ 0.8).
- GPU runs Sunday evening, at the lowest priority: at least 10 contexts of ≤ 8k tokens, plus
  the 50k incident if time allows. Report: `out/tmp-vw/ATTR.md`.
- A large missed source found after the candidate 3 freeze becomes candidate 4, not a Monday
  change.

**Review gate (user, 2026-12-19).** Every new driver is reviewed read-only before its first GPU
run: the peak-link/metric driver, the corrected screen, any new P5 diagnostic code, the
multi-context harness and the attribution tooling.

**Work in flight and reports (out/tmp-vw/), as of 2026-12-19 late evening:**

| Work | Report | Feeds |
|---|---|---|
| Think-close EOT policy A/B (decomp, cal1, thinking-disabled) | `EOT-AB.md` | Monday cal1 fallback mitigation (needs user go-ahead) |
| All-layer massive-activation screen (old criteria) | `DIAG-C3-MASSIVE.md` | add-back candidates (hypotheses only) |
| Route census (done) | `DIAG-C3-CENSUS.md`, `c3-census-flagged.json` | the 12 tier-1 additions |
| Position-0 patch, row-0/sink attention, index overlap | `DIAG-C3-PEAKLINK.md` | proxy validated or retired |
| Decision metric, gap decomposition, dense-tensor function, greedy add-back, long context | `DIAG-C3-METRIC.md` | the final protected list |
| Wide stored-weight scan; corrected-criteria screen | `DIAG-C3-WEIGHTSCAN.md`, `DIAG-C3-SCREEN2.md` | candidates; screen acceptance |
| Batched B ≥ 4 top-1 operator diagnosis | `DIAG-C2-P5OP.md` | P5 verdict (bug or regrouping) |
| Multi-context incident screen (≥ 10 contexts, hosted arm) | `MULTICTX.md`, `multictx/` | stopping-rule gate, Sunday on candidate 3 |
| Candidate 3 packs W0 (sealed `max-1214-protected-03`) and W1 (`-tcw`), from the media-pool source | `C3-PACKS.md` | step 3 → 4b → 4a on Sunday; the weighting A/B |
| Backward attribution | `ATTR.md` | completeness, or candidate 4 |

**Tool-use gating (user, 2026-12-19).**
- 4b no longer gates on the tool-call count. The 4b turn needs no call; candidate 2's 1 call and
  cal1's 9 were all optional, and 7 of cal1's were confirmations after a complete answer.
- 4b gates on broken calls instead: malformed DSML, the opener leaking into content, or a turn
  cut off mid-call. The candidate's rate must not exceed the hosted reference's, which is 0.
  Counts are still reported.
- Tool-use quality moves to the multi-context screen, against the hosted full model:
  - the rate of needed calls made must be within a declared margin below the hosted rate;
  - the rate of unneeded calls must be within the hosted upper bound plus a margin.
- That screen is therefore a candidate 3 gate.

**Monday target (user, 2026-12-19 evening).**
- Ship the most up-to-date candidate, with as many verified restored experts as we find (c3
  and later swaps), not a cal1-plus-EOT fallback.
- Correctness gates (step 3) still bind each shipped artifact.
- Fast iteration: a record-swap pack mode builds each later candidate from sealed W0 by copying
  every unchanged record's encoded bytes and encoding only the changed records. This is exact
  because a record's encoding depends only on its own weights and imatrix rows. The packs agent
  proves it with a byte comparison against a full pack.
- The swap covers both kinds of change the user asked for: a pruned record becomes kept, and a
  kept record gets more precision. The input is a per-record codec map over {native MXFP4, the
  layer's IQ codec, dropped}; the receipt lists each record's old codec, new codec and sha256.
- "More precision" means native MXFP4, about 18.8 MB per record. The decomp format has one IQ
  codec pair per layer: core records are the inherited cal1 objects, and the extras share the
  layer's codec.
- A second IQ codec inside a layer (for example IQ2_XS records in an IQ1_M layer) is a C++
  format change, not a pack mode: object set, binder, runtime and helper dispatch, and step 3
  numerics. It is out of scope before Monday.
- Core cal1 records can be promoted to native but never dropped.
- Target: under 30 min per swap, then step 3 → 4b → 4a.

**Precision upgrades (user, 2026-12-19 evening).**
- Candidate 3 and its swap iterations promote only to native MXFP4. Any remaining failure is
  then not caused by the precision of the restored experts.
- Mixed per-record IQ codecs (branch deepseek-1214-mixcodec, plan
  plans/deepseek-1214-mixcodec.md) are implemented now, with no GPU time, and qualify later
  in the week for candidate 4 or later.

**Multi-context screen: hosted full-model reference (2026-12-19 evening, `MULTICTX.md`).**
- 300 valid rows, 0 precursor spikes (95% upper bound 0.99%), 0 broken calls, 210 tool rows,
  all well formed.
- The full model itself loops on 18 of 300 rows and runs into the 12,288-token client cap while
  still reasoning on 15, clustered on contexts 6–8 and 10. Loop and cap rates are therefore
  judged relative to this reference, not against zero.
- The hosted model's 7 tool calls in the 4b context: 0 needed, 4 confirmations after a complete
  answer, 2 ask-user instead of an answer, 1 read-only lookup.
- Gate margins: needed calls ≥ hosted − 0.10 (lower 95% bound); unneeded calls ≤ hosted upper
  bound + 0.05; precursor ≤ hosted bound + 0.01 (at most 1 event in 300).
- Limitation: on the wire, the local build cannot tell a content think-close stop from EOS.
  Per-request stop-cause logging is being added server-side, with no protocol change; the
  tool-need labels are judged privately in place.
- The broken-call 4b diff (`multictx/max_leak-broken-call.diff`) is in re-review.

**Think-close end-of-turn A/B (`EOT-AB.md`, 2026-12-19 evening).** Server 9c5b135e (5405fb2c3),
4b incident context.
- **decomp, 100 seeds:** failures 3 → 1. Seed 71 still deliberates before the old spike;
  81 and 96 are clean. 3 terminator stops, none empty, tool calls 1 → 1.
- **cal1, 100 seeds:** failures 14 → 0, with 0 length caps (previously 13). There are 23
  terminator stops (17 of them on old-clean seeds), tool calls 9 → 7. One possibly premature
  stop (seed 31: last line not terminal), and 2 rows cut by 6 and 13 tokens.
- **decomp, thinking disabled, 30 seeds:** 0 failures, 0 terminator stops, no early stops.
- **Correction after reading the replies in place (Claude subagent, user-permitted):** the
  terminator hides the close token but not the leak.
  - 12 of the 26 terminator stops end a visible post-answer deliberation in content: decomp 3
    of 3 (seeds 71, 81, 96), cal1 9 of 23. In 6 of them the leaked text says the draft must be
    revised, and the revision never comes.
  - One more cal1 leak ends on EOS (seed 84).
  - Judged leak counts are therefore decomp 3 and cal1 10, not 1 and 0. The automated 4b
    detector misses leaks that end in a clean stop.
  - No terminator stop cut an answer short. cal1 seed 31 is complete; seeds 24 and 60 lose
    only an optional closing offer. Thinking-disabled: 30 of 30 complete.
- Conclusion: the terminator prevents runaway turns (cal1 length caps 13 → 0) and stays in
  every build, but it does not remove leaks. Every 4b and multi-context gate run now ends with
  an in-place Claude judgement of all terminator-stop rows and of every row that raises the
  precursor; the judged leak count is the gated statistic. cal1 relies on it heavily (23 of
  100 turns end on think-close), which shows its damage is masked, not repaired. Monday still
  targets candidate 3 (user decision).
- Terminator stops were attributed by gdb timing for this A/B. Per-request stop-cause logging
  replaces that for the later gates.

**Batched B ≥ 4 drift resolved (`DIAG-C2-P5OP.md`, 2026-12-19 evening, P1-4).**
- The drift is legitimate FP32 reassociation in `sparse_mqa_attention`, not a bug.
  `attention_plan` uses 10 key splits at T ≤ 2 and 8 at T = 3–4, so the softmax merge adds
  the same terms in a different order.
- The first differing tap is the attention I8G32 output at layer 2, at ulp level. Every
  upstream tap is bit-identical.
- Forcing B = 4 onto the T ≤ 2 plan makes it 32/32 bit-identical to B = 1, with KL 0. The
  operator passes its FP64 oracle at T = 1 and T = 4.
- The low-bit model amplifies this noise into the end logits (B4 top-1 0.875–0.906). The P5
  floor misses are therefore not a defect; qualifying decomp needs margin-aware statistics or a
  decomp reference, not a lowered cutoff.
- Making the split plan independent of T for bitwise batch invariance is a design and
  performance choice, not a fix.
- Not run under the forced plan: B = 8, B = 12 and verify rollback (attributed, not proven).

**All-layer massive-activation screen (`DIAG-C3-MASSIVE.md`, 2026-12-19 evening).**
- **Secondary sinks:** massive activations are not only at BOS. In thinking-mode prompts the
  reasoning-effort prefix carries two of them: the first comma (350–560× the layer median) and
  " Eff" (140–720×). The first " a" of the user turn and a DSML marker reach 300–3,200× from
  L21.
- **c2 loses all four** from L21–27 onward (error 0.98–1.00).
- **Mechanism:** each sink builds up in steps on channel 2455. First come precursor experts that
  c2 lacks or holds only at IQ (16:3, 18:147, 19:130/370, 26:305/27:305); then the native super
  experts fire.
- **Fix:** SET_A, 38 native records, about 602 MB net (25 pruned in c2, 13 IQ promotions).
  - BOS: 0.209 → 0.045, gate passes.
  - First comma: restored to 243–395× (full 346–558×).
  - " Eff": partially restored, 36–152×.
  - SET_B, 15 records and about 254 MB, fixes BOS but little else.
- **Not fixable by protection:** the " a" and DSML sinks are lost through routing drift (close
  routing decisions tip), not through a missing expert.
- Non-routed components are not a source. cal1 lacks all 25 pruned additions plus 21:320.
- Hypothesis status: synthetic positions only, and the link to the leak is unproven.
- **Next:** the decision-metric add-back compares W0 alone, + SET_B and + SET_A. If SET_A wins,
  candidate 3b = W0 + SET_A (35 new records beyond W0) by record swap, with no full re-pack.

**Gate per batch, not per find (user, 2026-12-19 evening).**
- W0 is the swap base and is not gated on its own.
- Every verified find (decision-metric add-back of SET_A or SET_B, corrected-screen
  nominations, wide weight-scan candidates, attribution) goes into one final swap of W0.
- That candidate then runs step 3, 4b, 4a and the multi-context screen once, about 4–5 GPU h.
- The swap requires only W0's sealed step-2 pack, not a W0 step 3.
- Finds stop on Sunday at about 18:00, which leaves the gates and one repair iteration before
  the Monday 09:10 cutoff.
- If a batch is ready before then (for example SET_A after its add-back verdict) and the GPU
  would otherwise idle, gate that batch early. Later finds become the next batch, gated again.
  Each batch is a swap of W0.

**Decision-metric gap split (run b, 20 calibration contexts, held-out half, 2026-12-19 21:22).**
- Metric: mean |log P(decision) − full|, by decision class. Net share = (|packed| − |arm|) /
  (|packed| − |null|), with 90% bootstrap intervals over contexts.
- **Codec error on kept experts carries about 87% of the gap; pruning carries about 13%.**
  - DSML (n 522): prsrc (pruned, source precision) recovers 0.87 [0.74, 0.97] net. priq (c2's IQ
    experts with source dense tensors) recovers −0.01.
  - Think-close (n 42): prsrc recovers 0.89 [0.63, 1.19]. The null floor is 34% of packed, so this
    decision is very perturbation-sensitive.
  - EOS (n 22): uninformative; every forced end-of-turn has log P = 0 in every arm.
- **Dense tensors and head are harmless.** The same-input shared expert error is 0.05. Head and
  norm on full's hidden state: KL 0.0002, against 0.167 for the packed model. The same-input
  routed error with IQ experts is 0.49–0.53 in every layer band.
- Index top-k agreement falls to 0.83–0.86 in deep layers (null 0.89–0.92).
- add3 (BOS super experts) recovers nothing measurable.
- **Implications:**
  - Adding pruned records can recover at most the pruning share.
  - Precision of kept experts is the main lever: native promotions, per-layer codec raises
    (expressible in the current format), and candidate 4's mixed per-record codecs.
  - The B-head and B-special byte-trade arms are deprioritized; the head contributes about 0.
- Layer-band arms test where kept-expert codec damage concentrates. Gradient attribution's
  IQ-restore unit scores rank individual records.

**Record-swap packer qualified (2026-12-19 22:17).**
- W0 (`max-1214-protected-03`) step 2 PASS at 20:23. Pack digest bd0ddde7….
- Proof 1: W0 → c2's keep (39 records) reproduces c2's step-3-sealed artifact sha (d3dc3a1a…).
- Proof 2: a 10-record mixed map covering every route plus a 320→224 bucket crossing is
  byte-identical to an independent full pack (cb3305af…).
- Proof 3: subset and singleton encodes equal the full-layer encode for all 8 codec pairs.
- A swap of about 10 records takes about 20 min (streaming the base), with max RSS 83–87 GB.
  Start one only with 60 GB or more available.

**Sunday order:**
1. W0 step 3 → 4b → 4a, with 4b's tool-call rule re-gated against the hosted full-model rate
   (needs user approval).
2. The multi-context incident screen on W0, W1 and cal1.
3. Attribution.
If greedy add-back adds records beyond the 12, W0 is re-packed before step 3.

**Route census result (`DIAG-C3-CENSUS.md`, 2026-12-19 evening).**
- Data: the sealed full-model turn-control sweeps, 1.35 M rows. The step-1 collections hold
  imatrix statistics only, not route rows.
- It reproduces 14:199, 16:3 and 18:350 (BOS shares 0.83, 0.91, 0.84 on 99/99 BOS rows).
- The literal rule flags 645 records (12.1 GB), so they are tiered:
  - **Tier 1, 12 records, 226 MB:** each dominates 10 or more BOS, control-token or
    decision rows. 9 are new: 0:16, 11:335, 16:375, 18:315, 19:316, 21:43, 23:315, 23:319 and
    26:31.
  - Tiers 2 and 3: content rows, mostly L27–39, at class rates of 0.16% or less. Not protected
    on gate mass alone.
- **Structural hole:** the row after an EOS input loses 0.40 of its gate mass on average (p99
  0.98). 0:16 and 26:31 dominate all of those rows; 11:335, 23:315 and 16:375 dominate many.
  The incident prompt has 36 EOS tokens.
- 23:319 dominates 203 rows that predict the DSML opener.
- **Decision:** candidate 3's protected additions are all 12 tier-1 records (packs W0 and W1).
- Discovered while building the peak-link test: the 4b servers use replay prefill, so decoder
  layers 20–39 never compute position 0, which reaches them only through layer 20's
  compressed row 0. The peak-link test models this.

Ordering constraint: a candidate 3 re-pack cannot overlap reference forwards that stream the
476 GB source from the same disk pool.

Candidate 3 ships, if it does, as a measured improvement, not as a completeness claim.

## Candidate 3 decision-metric results (2026-12-20)

**Add-back verdict (run (c), calibration half).** All comparisons are in-run. Held-out net
recovery is `(abs(packed) − abs(arm)) / (abs(packed) − abs(null))`, with 90% bootstrap confidence
intervals over contexts. No arm recovers the gap above noise: every DSML and think-close
interval spans zero. Baseline gaps are in nats; recovery is a fraction.

| Decision class | Positions (held out) | Packed gap | Null gap | w0 (90% CI) | w0b | w0a | w0ad | w0ads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DSML | 522 (228) | 0.074 | 0.030 | −0.42 [−2.87, +0.64] | −0.28 | −0.43 | +0.04 | −0.20 |
| Think-close | 42 (19) | 1.575 | 0.497 | +0.18 [−0.14, +0.46] | +0.20 | +0.16 | +0.03 | +0.12 |

EOS (22 positions) is uninformative: every gap is zero. The 64 c3b drops (`w0a` → `w0ad`) have
no measurable cost on this metric.

**5090 run-to-run variation.** Between runs (b) and (c), the full and packed outputs differ on
the scale of the null floor. The mean absolute changes are 0.053 nats for full and 0.070 for
packed; the maxima are 1.77 and 4.22, and argmax agreement is 98.0% and 97.4%, respectively.
Changing the arm set changes `moe_tile`'s four-expert grouping and batch shapes. Only in-run
comparisons are valid; every run recomputes full and packed.

**R9700 reference forward (`c3fwd`).** The port is accepted for in-run comparisons. On the
31-probe case034 panel, mean per-probe gap drift between the R9700 and 5090 is 0.075 nats; for
full, mean drift is 0.109 and median drift is zero. The mean gap drift is below the 5090's own
run-to-run drift of 0.133–0.182 on the panel. The strict per-probe and indexer-membership gate
fails across devices; the larger gap drift implies it also fails between 5090 runs. Minimum
indexer overlap is 0.58; swaps rise from 651 at layer 2 to about 4,600 at
layers 24–36. This is cascading divergence, not a decode bug. The device dequantized-weight
oracles pass. The R9700 runs at about 0.6× 5090 speed (case034: 13 min versus 8 min).

**Served-replay calibration panel (run `b3r`, R9700 pair).** The panel is the 22 calibration
turn groups (458 positions) under served replay prefill. Its decisions are saturated: full's mean
log P is −0.012 on DSML (432 positions) and −0.014 on think-close (4 positions). The DSML packed
gap is 0.009 nats against a null gap of 0.004. The band and single-layer arms (L10–19) therefore
rest on a 0.005-nat window and cannot localise damage. Under full prefill, the same calibration
sessions give a DSML packed gap of 0.101. Served-mode localisation needs either incident-length
contexts such as `gctxa`, or row-level metrics: the attribution rows/tc and rows/eos.

At `gctxa` (run `a`), codec damage spreads across bands. Held-out net recovery on think-close is
L10–19 +0.92 and L20–29 +0.72. On the EOS stop it is L20–29 +0.61, and on content token 0 it is
L10–19 −1.12 and L20–29 +0.53. Patching the first-token peak exactly (`pos0`) recovers at most
0.1. Details are in `out/tmp-vw/DIAG-C3-PEAKLINK.md` and `DIAG-C3-METRIC.md`.

**Engine decision scorer.** `ninfer-score-probes` and `out/tmp-vw/engine_score.py` passed review
round 3 for a fenced calibration: c2 twice, then W0. That calibration has not run.

**Next decision.** The `iqb0`–`iqb3` band arms (run `b2r`, on the R9700 pair) and the `gctxa`
classes (runs `c-875` and `a`) guide the precision trades. Kept-expert codec error accounts for
about 87% of the gap, and add-backs do not measurably move the metric. The lever is kept-record
precision in the bands that matter. W0 is 4 MB below the ceiling, each IQ → MXFP4 upgrade costs
about 10 MB, and the c3b drops free about 0.5 GB. That funds roughly 50 upgrades for the Monday
swap.

## Monday candidate gates and loop recovery (2026-12-20–21)

Candidates were gated from NVMe copies: 03u4n (byte-identical to 03u4m, sha `9ed34711…`) and 03n (W0, sha `bd0ddde7…`). The storage decision is in the decision log.

**Gate results.** Both 03u4n and 03n passed step 3 on NVMe (attempt 1).

03u4n passed 4b under beat-cal1, at 100 paired seeds and 9 loop trials:

| Measure | 03u4n | cal1 |
|---|---|---|
| Judged leaks (blind private judgement) | 3 | 13 |
| Spikes | 1 | 13 |
| Tool calls | 3 | 5 |
| Broken calls | 0 | 0 |
| Loops | 0 | 0 |
| Server recoveries | 0 | 1 (on a loop trial scored non-loop) |

W0 (03n) 4b attempt 2 passed beat-cal1. The blind worklist had 77 items: W0 had 26
`COMPLETE` and 1 `LEAK`; cal1 had 40 `COMPLETE` and 10 `LEAK`.

**03u4n 4a.** Attempt 2 failed only the protected sink check; KL did not run. First-token
BOS peaks were within 10% of full at every layer. The turn NLL deltas passed (maximum 0.08),
and the outlier screen detected no damage. Of 13.47 million massive BOS-channel values,
408,664 (3.0%) differed from full by more than 20%, in L20–39 and mostly L27–39. The median
relative error among those deviations was 0.32, with about 10,000 sign flips. The check
allowed zero such deviations; there was no cal1 sink baseline.

Attempt 3 reran the screen and passed beat-cal1 with precision report-only. BOS peaks were
within 5% of full; the protected sink check remained out of tolerance. The paired gain is
`KL(full ‖ cal1) − KL(full ‖ B-with-margin)`; positive means closer to full.

| Set | Gain (nats/token) | Paired family 95% CI | Rows |
|---|---:|---|---:|
| Work (11 families) | 0.0158 | [0.0073, 0.0254] | 19,675 |
| Decomp | 0.0435 | [0.0316, 0.0578] | 6,508 |

Absolute per-arm KL was not recorded for this attempt. The scorer now saves it (`5bda55aba`), and a
measurement-only run for both packs is prepared (`49ac19ef0`) but has not run.

**W0 (03n) 4a.** Attempt 1 passed beat-cal1 with precision report-only. Gain over cal1: work
0.0167 [0.0077, 0.0265] on 19,675 rows; decomp 0.0411 [0.0275, 0.0571] on 6,508 rows. W0 and
B-with-margin are equal within noise, so B's record changes do not show in KL.

**Loop recovery was hidden in the multi-context screen.**

- The server's repeated-reasoning recovery publishes one unlogged blank-line reasoning delta. The harness failed those draws on its byte check and silently redrew the seed until recovery did not fire.
- That biases the screen toward the candidate, because the hosted arm has no server recovery.
- Fixed in 7612ed3c9, dc3c9fdc6 and f4b1db2ce. A recovery draw is now a scored row, archived first draws are reclassified, and the report separates:
  - visible loops, comparable across all arms;
  - server repeated-reasoning retries, local candidate vs local cal1 only.
- 4b has no such filter: a byte mismatch fails the whole block, visibly.

**Multi-context results.** The local cal1 arm used the cal1 profile of the same 03u4n
superset. The judged comparison used the following scored draws:

| Measure | B-with-margin | Local cal1 | Hosted full model |
|---|---:|---:|---:|
| Scored draws | 279 | 281 | 300 |
| Visible loops | 33 | 25 | 18 |
| Server repeated-reasoning retries | 31 | 26 | No telemetry |
| Precursor events in the scored verdict | 1 (pass) | 16 (fail) | — |
| Judged leak or cut | 3 (2.8% upper bound) | 5 (3.7% upper bound) | 0 |
| Tool needed, passes | 80/81 | 82/84 | — |
| Tool unneeded, passes | 2/75 | 0/75 | — |
| Broken calls | 1 | 0 | 0 |

Both local arms exceeded the 2.0% upper-bound limit for leak or cut. On the blind worklists,
B's 23 rows were `COMPLETE` 20, `LEAK` 1 and `CUT_MISSING_SECTION` 2; cal1's 42 were
`COMPLETE` 37, `LEAK` 3 and `CUT` 2. The cuts were at the length limit. B had fewer leaks
and more visible loops than cal1, but the loop increase was not statistically significant.
Of B's 31 repeated-reasoning retries, 28 ended in valid tool calls, two in answers and one
at the length limit, with about 165,000 discarded reasoning tokens. Of the 18 hosted loops,
14 ran to the length cap without output and four ended in valid tool calls.

The harness excluded 42 distinct valid tool-nudge or duplicate-call recovery rows across
the two local arms, symmetrically by affected context. CPU rescoring at `78bbb1b75` verified
300 unique first draws per arm and left the visible loop and repeated-reasoning retry counts
unchanged. The narrower framing check at `49a410b11` excluded those recoveries again;
that is why the judged comparison has short local denominators.

**Two targets for the next codec raises (mixed codec, 3-bit, MXFP4 experts).**

1. Turn control: reasoning close, EOS after a complete answer, tool-call emission. Attribution localised the damage to the L10–29 experts. Measures:
   - attribution rows/tc and rows/eos;
   - 4b judged leaks.
2. Looping at or near the full model's incidence. Measures:
   - visible loops against the hosted arm;
   - server repeated-reasoning retries against cal1.

   Loops cluster in long tool contexts, which in served mode depend on the decoder layers L20–39. They may need their own targeting, so measure both targets separately for every candidate.

Neither target may regress paired KL (4a), tool-call accuracy or answer completeness.

## Candidate 4 selection and encoder checks (2026-12-21)

The [selection draft][c4-selection] (`deepseek-1214-c4sel`, `fe2c6536a`) ranks 15,360
records and reports three draft maps. The margin map is at B's byte budget (184 KB below
W0): 48 tentative IQ raises, two native restores retained, two native raises replaced by
IQ2_XS (17 MB saved), and seven drops retained. The +1 GB and +3 GB maps have 1,832 and
3,788 raises, respectively. These are draft inventory counts and byte estimates, not quality
results; the IQ replacements have not been compared with their native controls.

[c4-selection]: https://github.com/dylanbrodiefafard/ninfer/blob/deepseek-1214-c4sel/plans/deepseek-1214-c4-selection.md

The encoder check (`bf78b5f2d`) matched the legacy bytes on seven IQ planes. Single-thread IQ
encoding took about 15–20 seconds per record; copying a native MXFP4 donor took about 0.1
seconds per record. A later check matched an independent clean pack byte for byte (`e60c30a7f`), and
the encoder is reviewed GO at `148896052`.

**Loop localisation (PM6, contexts 6, 7 and 8).**

- Every expanded arm beat cal1 on loop-window KL. Lower KL did not mean closer stop-token scores:
  context 7 kept large think-close and EOS gaps, and no arm won in all contexts.
- B's four raises lowered loop KL only in context 6. Its seven drops lowered it in 7 and 8. Neither
  effect cleared the noise reference, which comes from an earlier run; PM6 has no matched floor.
- Layers 18 and 21 carry the largest excess of missed gate mass.
- Candidates to test: 18:307 first, then 19:237. Protect 15:77, 14:98 and 12:132. No whole-layer
  promotion. The GPU record experiments (c4exp) have not run.

**Byte budget of 03u4n.** It keeps 9,358 of 15,360 routed experts (205–295 per layer). 227 are MXFP4
(18.8 MB each, 4.27 GB); the others are IQ at about 8.6 MB. Moving all 227 to IQ2_XS would free about
1.9 GB, enough for about 225 more experts; a 3-bit codec would free about 1.2 GB, enough for about
140. These are estimates, not quality results.

## First production day of B-with-margin (2026-12-21)

Production ran from 08:57 to 17:54. Sources: the server log and matched client transcripts
(`deepseek-1214-incidents`, `0ac1e0755`).

| Server log | Thinking on | Thinking off |
|---|---:|---:|
| Requests | 4,272 | 2,102 |
| Repeated-reasoning retries | 3 | 0 |
| Reasoning-limit closes | 157 | — |
| Turn ended by a think-close in content | 3 | 12 |
| Replies of 8,192 tokens or more | 82 | 1 |
| Stopped at the length limit | 50 | 0 |
| Client disconnects | 19 | 7 |

There were no server errors. 69 of the 157 reasoning-limit closes were at the 8,192 default.

In 4,699 transcripts:

- Coding: 10 of 3,876 tool calls had bad arguments; cal1 had 9 of 1,930. No call broke its schema.
- Coding: 13 replies looped on one word, all in **one** of 39 conversations; cal1 had 1 of 32
  conversations. This is no clear difference.
- Fantasy Life: one reply looped inside a tool argument to 32,768 tokens.
- Long visible text before a tool call (over 200 characters): 182 of 1,921 thinking-off replies
  against 2 of 2,778 thinking-on replies. Length is only a proxy for reasoning aloud.

**Short loops.** The recovery rule needs 4,352 repeated tokens, so it caught 3 of the 13. The other 10
ended by themselves after 193–2,021 tokens. The conversation had 129 clean replies first, then 13 of
its last 21 looped: earlier loops in the history probably feed later ones (not proven). Two new rules, replayed
offline:

| Rule | Caught | False positives |
|---|---|---|
| Reasoning: last 128 tokens repeat with period 1–8 | 13/13 | 0 in 6,435 replies |
| Tool argument: 512 tokens with period 1–4 | the one case | 0 in 8,456 replies |

One of four extra hits of the first rule, a 242-token repeat that then finished normally, is
debatable. The rules save few tokens on loops that end by themselves; their value is a cleaner history.
Not yet run on a GPU.

## Think-close with thinking off (2026-12-21)

- **What happens.** With thinking off, the model sometimes samples think-close in visible content.
  Our server treats that as the end of the turn. No tool call was lost by the parser, and the
  prompt encoding matches the model's reference on the tested conversations.
- **Test on 03u4n:** 269 draws that hide the close and continue. 13 reached a close, and **13 of
  13** then made a valid tool call. The current stop rule would have returned no call in any of them.
- In all 13 the text before the close was unfinished reasoning, and the call was a sensible next step
  (one had a code bug). Of the 256 draws without a close, 254 made a call.
- Masking the close, on 6 matched seeds: 3 calls, 1 at the length cap, 2 without a call.
- The prompts were chosen because they had ended on a close, so the counts are not production rates.
- **Rule being built:** with thinking off and tools callable, hide the first close, hold later
  text, and release it with a valid call. Otherwise drop it and stop as today.
- **Open:** chats in which the turn should end, and turns without tools.

## News attribution error (2026-12-21)

One public news story. The brief does not say who used the water cannon; the error is to credit the
protesters.

| Arm | Wrong |
|---|---:|
| Local 03u4n, thinking on, 2,000-token budget | 8/12 |
| Local 03u4n with an added prompt rule | 0/12 |
| Hosted full 1214, thinking on, effort medium | 0/24 |
| Hosted full 1214, thinking on, default effort | 1/24 |
| Hosted full 1214, thinking off | 0/24 |

8/12 against 0/24 gives p ≈ 2e-5 (Fisher, one-sided). The hosted runs had no 2,000-token cap on reasoning.

**Cause, by reference scoring** (17 cut points, log-odds of blaming the protesters, study
`results/news-score/`):

| Step | Change in log-odds | 95% CI | Up in |
|---|---:|---|---:|
| Pruning | +1.37 | [0.51, 2.30] | 12/17 |
| Quantization, after pruning | +1.94 | [1.54, 2.37] | 17/17 |
| Compression, total | +3.31 | [2.48, 4.17] | 17/17 |
| Null arm (noise) | +0.46 | [0.07, 0.86] | 12/17 |

- Compression raises the odds about 27 times. The split is about **40% pruning, 60%
  quantization**. Dense tensors and the embedding add only about 0.1.
- The split depends on the sentence form: pruning's share is 26% in participle phrases and 72% in
  whole sentences. It also depends on order: any interaction counts as quantization.
- The server is not needed to explain the error.
- The intervals describe these drafts of one story, not news in general.
- **Open:** the served comparison of 03u4n and cal1, 24 draws per arm (News test A).

## Thinking-off prose cause (2026-12-21)

With thinking off, the local model often writes its reasoning into visible text before a tool call.
Scored on our exact first prompts for 8 functions, with the reading thresholds fixed beforehand
(mean P of 0.6 or more is high, 0.3 or less is low):

| Arm | Mean P(start with prose) |
|---|---:|
| Full | 0.15 |
| Pruned only | 0.13 |
| Pruned, quantized experts | 0.88 |
| Packed 03u4n | 0.88 |

- **Expert quantization causes it:** +6.04 log-odds [4.58, 7.40], up in 8/8.
- Pruning has no resolved effect: −0.32 [−0.72, 0.07]. The rest of the pack, dense tensors and head:
  −0.64 [−1.47, 0.01].
- The prompt is not the cause, because the full model is low on the same prompts.
- All 8 prompts share one agent prompt, so this describes that use, not thinking-off use in general.
- **Coverage gap:** the calibration fit has no native thinking-off turns; all 323 assistant headers
  open thinking. That this gap causes the damage is plausible, not shown.
- **Open:** localisation by 10-layer band is running. The other 7 functions (`served-b`) were stopped
  at layer 13 of 40 to free memory; they were only confirmatory.

**Fantasy Life, hosted against local** (17 functions, one try each; **not a controlled comparison**,
see the corrections):

| | Hosted full 1214 | Local 03u4n |
|---|---:|---:|
| 100% matches | 4/17 | 5/17 |
| Better score (3 ties) | 7 | 7 |
| Output tokens | 136k | 626k |

Over all tries, 0 of 20 hosted and 2 of 17 local stopped without a scored attempt; both local stops
came from our think-close rule. Four local tries hold 89% of the prose.

## Hosted thinking-off baseline (2026-12-21)

Full 1214 through the hosted API, synthetic and public tasks only. 498 calls, 100 tasks (73 train, 27
holdout), $0.12, no reasoning tokens in any reply.

| Measure | Hosted full 1214 |
|---|---:|
| Prose before a tool call | 76/389 (19.5%) |
| – coding tasks | 16/316 (5.1%) |
| – other tool tasks | 60/73 (82.2%) |
| Prose before the call on the first turn | 15/52 |
| Neither text nor a call | 0/498 |
| Think tags in text | 0/498 |
| Checked tasks solved | 42/45 |

- Prose before a call is normal for the full model on some tasks, so the target is this baseline, not
  zero. The hosted prose is short (median 91 characters, maximum 308).
- **Open:** the holdout replay on 03u4n and cal1. Only 14 of its 118 prompts have the hosted token
  count on the current build; the short-loops build matches 97. Compare on those.

## Corrections (2026-12-21)

- **Fantasy Life hosted-against-local comparison.** The first prompts were not equal. All 15 hosted
  briefs reported a broken context header and none of the 15 local ones did; 7 local briefs had an extra
  section. The "12/15 against 2/15 start with prose" result cannot be read as compression damage. The
  scoring on identical prompts above replaces it.
- **W0 is not less compressed than B-with-margin.** They are siblings of 94 GB that differ in 11
  records (seven dropped, two restored, two raised to native; checked in the keep lists and the
  selection record), with equal KL. The working notes said 10. cal1 (72 GB) is more compressed. No servable near-full 1214 build exists.
- **The default effort of 50 is ours.** The model's encoder defaults to 75, and `low` and `medium` are
  both 50 on our server. Hosted-against-local comparisons without an explicit effort are confounded.
- **Hosted "thinking off" runs of 2026-12-17 had thinking on.** In the 16 tries, 661,125 of 929,628
  output tokens were reasoning. This includes the early hosted benchmark (2 of 7 matched). The
  gateway dropped the `thinking` field until 2026-12-21 17:59.
- **Our server inserted `strict: false` in every tool declaration** (5 tokens per tool), so local and
  hosted tool prompts differed. The fix is in `deepseek-1214-short-loops`.
- **The first production day ran without drafting at C4+**, so its speed does not describe the pack.
- **First-day summary, "no template text".** One thinking-off reply has template text inside a tool
  argument; visible text has none.

## Precision dose test (2026-12-21)

Reference scoring on the R9700 pair, branch `deepseek-1214-c4-experts` (`plans/deepseek-1214-c4-experts.md`). The arms
raise the 1,000 to 4,000 most used low-bit experts to the 3-bit format MXB3 and pay for it by removing
the least used, at the size of 03u4n. `drop-2000` has the removals of `book-2000` without its raises. Every `book` arm also
moves the 171 less proven MXFP4 experts to 3 bits; `book-0` does only that. Lower KL is better.

**Coding** (640 rows, 5 groups; paired gain over 03u4n, 95% interval by the test's plan):

| Arm | KL to full | Gain | Interval |
|---|---:|---:|---|
| 03u4n | 0.0568 | – | – |
| `book-1000` | 0.0430 | 0.0138 | [0.0057, 0.0219] |
| `book-2000` | 0.0411 | 0.0157 | [0.0052, 0.0260] |
| `book-4000` | 0.0445 | 0.0123 | [0.0037, 0.0210] |
| `drop-2000` | 0.0598 | −0.0030 | [−0.0116, +0.0022] |

- All three 3-bit arms are clearly better than 03u4n on coding. In `book-2000` the codecs give 0.0187 and the removals cost 0.0030.
- The removal cost is **not resolved**: its interval contains zero and reaches 0.0116.
- Price of a missed point of router share against weight error: 1.02 [0.42, 1.40], 5 sessions. The range is probably too narrow.

**First token with thinking off** (4 prompts that share one brief; no interval):

| Arm | Prose log-odds | KL to full |
|---|---:|---:|
| Full | about −2.92 | – |
| 03u4n | +3.33 | 2.89 |
| `book-0` | +3.37 | 2.93 |
| `book-1000` | +0.94 | 1.07 |
| `book-2000` | +0.15 | 0.56 |
| `book-3000` | −1.67 | 0.077 |
| `book-4000` | −2.28 | 0.035 |
| `drop-2000` | +4.60 | 4.06 |

3-bit raises move visible prose most of the way back to the full model; removals alone make it worse.

**Which raises matter** (`raises`, the same 4 prompts; log-odds of prose against a tool call; provisional):

| Full | 03u4n | `speed-5` raises | `speed-0` raises | `draft-turn` raises |
|---:|---:|---:|---:|---:|
| −2.5 | +4.9 | −2.1 | −2.3 | −1.2 |

- This supports the reading that experts used at turn control matter most, not 3-bit coverage in general.
- The arms contain only the raised and restored experts of each list. They leave out the experts that a list gives a *worse* codec.
- **Repeatability is limited.** Against the first run, `full` repeats within noise, but packed 03u4n is 1.6 log-odds higher on average, on
  both cards. The cause is not established. The comparison of `planes` with the coding part must confirm the dose results.

**Verdict: provisional.** News, thinking-off decompiling and turn control have no dose scores. The plan requires them for a final verdict.

## Low-bit and 3-bit formats (2026-12-21–22)

**Weight error** (squared error relative to the source, weighted by importance, held-out experts). Rows with different
samples are not exactly comparable.

| Format | Bytes per 256 weights | Weight error | Sample |
|---|---:|---:|---|
| IQ1_M, best encoder | 56 | 0.149 | 45 experts, 135 planes |
| VQ4B6, first version (8 gains) | 57 | 0.104 | same |
| VQ4B6, final (4 gains, sign-flip bit) | 57 | 0.0967 | the same planes, in review |
| IQ2_XXS, best encoder | 66 | 0.094 | same |
| VQ4B7, earlier shape (16 books, 16 gains) | 65 | 0.078 | same |
| IQ2_XS, best encoder | 74 | 0.071 | same |
| IQ2_XS, today's encoder | 74 | 0.0816; 0.0834 in review | 135 planes; 72 planes |
| IQ3_XXS | 98 | 0.0298; 0.0305 | same two |
| **MXB3** | 105 | **0.0124; 0.0127** | same two |
| IQ3_S | 110 | 0.0190; 0.0194 | same two |

These errors allow the best single scale per row. As decoded, IQ1_M has 0.176 and VQ4B6's first version 0.118 (27 planes). An MXB3 expert
takes 14.52 MB against 18.80 MB in MXFP4.

**Whole-expert output error** (router-weighted, held-out experts, captured inputs):

| Comparison | Ratio | Sample and limits |
|---|---|---|
| VQ4B6, first version, to IQ1_M | 0.654 [0.648, 0.658], worst 0.701 | 42 experts, all better; 2,752 reply rows, mostly thinking off, few sessions |
| VQ4B6, final to first version | 0.924 (0.916–0.933) | 9 experts of 3 layers, all better |
| VQ4B7 to IQ2_XXS | 0.68 [0.63, 0.72] | 10 experts of 5 layers, 838 rows, 3 sessions |
| VQ4B7 to IQ2_XS, at 9 bytes less | 0.94 [0.90, 0.98] | same, better on all 10 |

This is error per expert, **not reply quality**. No whole model has run with VQ4B6 or VQ4B7; MXB3 has run only in the reference scoring above.

**Kernel speed on the RTX 5090** (µs per call of six experts; prefill of 4,096 tokens in ms):

| Format | 1 token | 4 | 8 | Prefill | Build |
|---|---:|---:|---:|---:|---|
| IQ1_M | 44.0 | 45.6 | 54.1 | 9.52 | first |
| VQ4B6 | 52.9 | 56.0 | 59.9 | 6.88 | first |
| VQ4B6 | 47.5 | 49.8 | 54.0 | 6.85 | `4a92ac4bf` kernels, as in `c4-v7` |
| VQ4B7 | 51.5 | 52.5 | 54.2 | 6.92 | same |
| IQ2_XXS | 54.4 | 57.2 | 59.0 | 7.25 | same |
| IQ2_XS | 57.0 | 58.8 | 65.3 | 10.2 (first build) | same |
| MXB3 | 69.4 | – | 71.6 | 7.06 (320 records) | separate MXB3 run |
| MXFP4 | 85.2 | 86.2 | 87.1 | 7.38 (320 records) | first; prefill from the MXB3 run |

The study and the queue give slightly different values for the second build (up to 0.3 µs).

**Shorter decode loop** (`deepseek-1214-vq4-spills`, no register spills; **first pair only**, repeat and memcheck running), change at 1 / 4 / 8 tokens:
IQ2_XXS −8 / −11 / −11%, IQ2_XS −8 / −9 / −10%, VQ4B6 −7 / −10 / −15%, VQ4B7 about −7%, IQ1_M +1 / −2 / −11%, MXB3 −1%, MXFP4 −1.5%.

**On the R9700** (card 03:00.0), µs per expert at 1 / 8 tokens: IQ2_XS 22.9 / 25.9, MXB3 26.2 / 28.8, MXFP4 33.4 / 35.7. VQ4B6 per call against
IQ1_M: +12% at one token, −6% at 4, −15% at 8 (uniform); +11%, −11%, −4% and −8% at 1, 4, 12 and 48 (routed). VQ4B7 against IQ2_XXS,
routed at 1, 4, 12 and 48 tokens: −19, −12, −16 and −17%.

**Correctness.** All five IQ and MX formats and both VQ4 formats pass their oracle tests on both GPU types: MXB3 87/87 on the 5090 and 173/173 on the
R9700, VQ4B6 87/87 and 176/176, VQ4B7 87/87 and 176/176. Memcheck is clean on the 5090. MXFP4 first failed 2 of 173 cases on the R9700, on one
element. That was a rounding tie in the test's own oracle; after the fix it passes 173/173 and, in the larger set, 176/176. **Racecheck has
not run** for MXB3, VQ4B6 or VQ4B7.

**Stale kernels.** One six-codec build (`f86ffc59…`) carried outdated VQ4B6 kernels, because headers changed while it compiled. A review found it before
any use. Builds are now compared with the tested kernels by digest.

## Encoder and calibration data (2026-12-21–22)

**The importance used for every current encoding is 89% prompt rows** (876,285 of 984,894), and serving never runs most of them in layers
20–39. Router shares, turn-start findings and dose scores do use reply rows. Tonight's collection gives layers 0–19 34% reply and
5% control rows, and layers 20–39 87% and 5%. That the old mix explains part of the thinking-off prose is a hypothesis.

**Better importance alone is a small gain.** On 18 control experts of 9 layers it lowers the control-row error by 2–4% (gate and up) and
5–14% (down), against about 88% for MXB3. The 3-bit raises must carry the repair.

**Error feedback, in order:**

1. First claim for the IQ formats: 0.43–0.46 of llama.cpp's output error on held-out sessions. **Withdrawn:** the capture had about 2,700
   reply rows among 32,748 and no reasoning.
2. On an unseen thinking-off reply session (layer 28, 4 experts, 3,197 rows): 0.94–0.95, with output length down to 0.85 from
   0.91. Not used for the IQ formats.
3. VQ4B6, after a fix that allows for the later row stretch. Gate and up only, damping 0.8, ratio to plain VQ4B6 on reply rows:

| Layers | Experts | Error ratio | Worst expert | Mean length change | Worst |
|---|---:|---:|---:|---:|---:|
| 5, 14, 22 | 21 | 0.88 | 0.95 | 0.000 | −0.013 |
| 30, 36 | 8 | 0.89 | 0.91 | +0.002 | −0.009 |
| 38, 39 | 6 | 0.75 | 0.84 | −0.012 | −0.038 |

- At most 3% of reply tokens get worse in 9 of 11 experts, 7% and 14% in two with under 30 rows. The worst token has 1.17 times the plain error.
- 53 records stay plain: the 52 super experts and 39:284, because length fell by up to 0.045 on super experts and 0.038 on 39:284.
- **Not covered:** thinking-on replies and News. The replies come from two thinking-off sessions.

## Candidate 4 lists A and B (modelled, 2026-12-22 01:54)

First final lists (`final-1`), from all three collections with News. **Everything here is calculated**; decode speed is a placement
model, in which differences under 2 points mean little. A recalculation with faster 5090 kernels is under way.

| | 03u4n | A | B |
|---|---:|---:|---:|
| Missed router share, coding | 4.34% | 4.31% | 4.06% |
| Missed router share, recent private chats | 4.87% | 4.84% | 4.66% |
| **Missed router share, News** | **27.1%** | **10.4%** | **9.8%** |
| Weight error, coding | 0.135 | 0.101 | 0.062 |
| Turn-start weight at 3 bits or better | 11% | 79–80% | 79–80% |
| Decode at C1 / C4 against 03u4n | – | −4.3 / −2.4% | −0.9 / +2.8% |

- **03u4n was chosen without News and misses over a quarter of its router weight there.** This fits the pruning part of the News
  attribution error, but no test links the two.
- A misses about as much as 03u4n on coding and recent private chats. The lists of 01:03, without News, still showed 4.06% and 3.95% on coding, and 4.19% for
  both on recent private chats.
- Turn-control weight at 3 bits or better is 57–62% (03u4n: 8% in the draft of 23:32), against 66 and 72% in the lists of 01:03.
- 10 of coding's 60 points are fitted to recent private chats, so that row is not independent. On an unseen half, an earlier build of B misses
  5.27% against 5.45%. 03u4n wrote those replies, which favours it.
- **Many experts get a worse codec than today.** In the first `speed-5` draft it was 3,802 experts with 22% of coding's router weight; the draft
  of 23:32 limits it to 2,256 and 10%, none in layers 38 and 39. No behaviour test covers this. The count for the final lists is not recorded.
- Thinking-off tool use has weight 0. On that set, today's pack already misses 14.5% and `draft-turn` 15.7%.

## Non-finite value on an R9700 (2026-12-22)

At 00:09:30 the reference scoring stopped on card 16:00.0: the residual of the packed 03u4n arm was not finite in layer 9.
**It happened once and is unexplained.**

- The same rows, arms and card passed layer 9 in the rerun at 00:56, and the whole part finished at 01:22.
- Card test: 16:00.0 made 79 passes in 10 minutes and 03:00.0 27 in 3 minutes, with no difference and identical sums on both. A first attempt had failed from
  a memory error in the test itself.
- The VQ4B6 Op test (176/176) and the narrow-width test (212 cases) pass on 16:00.0. Kernel and PCIe error counters show nothing.
- A copy test found asynchronous copies safe on all cards, so the first suspicion, a copy race, is not supported.
- The review found no program error. Its rough judgement, not a measurement: card, DMA or link 40%, ROCm runtime or driver 35%, host memory or
  swap 13%, copy race 4%, the rest other causes. The reference program runs ROCm 10.0 libraries with a torch built for 7.2.4.
- A clean test does not clear the card: ten minutes only make a fault more often than about once in three minutes unlikely.

**Our finite check misses nearly all such damage.** Of single flipped bits in stored residuals, at most 0.02% give a non-finite value; about 6% give a huge
finite one that passes. Earlier R9700 scores show no sign of damage, but have no independent repeat yet.

**Production would not notice it either** (review by reading, no test):

- No race or reuse fault was found, and finite inputs cannot give a non-finite result in the helper kernels.
- Records are checked once, at start-up. A NaN from an R9700 becomes zeros at the next quantizer, the logits stay finite, and a random low token is drawn
  and stays in the KV.
- The proposed check in the server is deferred to the first build after Wednesday.

## Hosted News replies (2026-12-21)

Full 1214 through the hosted API: 1,163 of 1,163 replies, $1.28. Train 940, holdout 164, known-wrong story 57, bias references 2. Our
encoding matches the hosted prompts in all 1,163.

- 0 of 360 thinking-off replies used reasoning. 27 replies (2.3%) had invalid JSON (15) or broke the schema (12).
- The full model exceeds the app's thinking budget in 279 of 803 thinking-on replies; in the worst request type in 60 of 60. A
  local reply cut at that budget is therefore not, by itself, a sign of compression damage.

## Candidate 4 experiments (2026-12-22 02:37 to 06:28)

Reference scoring on the two R9700s and the 5090, branch `deepseek-1214-c4-vq4arm`. Gain means the drop in KL to the full model against
03u4n's own codecs (higher is better). "Units" are the independent groups an interval is taken over; sessions that share a prompt are one unit.
Everything here is **measured KL on the stated rows** unless marked calculated.

### VQ4B6 in a whole model: gate/up helps, down hurts

| Panel | Arm | Gain | Interval |
|---|---|---:|---|
| Coding, 640 rows, 5 sessions (first) | plain VQ4B6 | +0.0033 | [−0.0032, +0.0099] (95% bootstrap) |
| | gate/up only | +0.0073 | [−0.0010, +0.0167] |
| | **down only** | **−0.0041** | [−0.0089, −0.0015] (95% bootstrap); with a t interval over sessions [−0.0107, +0.0024] |
| | with feedback (731 experts) | +0.0057 | [−0.0005, +0.0117] |
| News, 9 stories, 1,152 rows | down only | −0.0114 | [−0.0276, +0.0020] (95% bootstrap); [−0.0261, +0.0033] (90% t) |
| | feedback on both planes (`vq4f`) | +0.0059 | [−0.0054, +0.0174] |
| | feedback gate/up (`vq4f` minus down only) | +0.0173 | [+0.0020, +0.0326] (90% t) |
| Coding, 1,024 rows, 8 sessions = 3 prompts (second) | down only | −0.0039 | [−0.0073, +0.0050] (95% bootstrap over prompts) |
| | gate/up only | +0.0006 | |
| | **`vq4f`** | **+0.0057** | [+0.0037, +0.0102] |
| Both coding panels pooled, 8 units | down only | −0.0035 | [−0.0071, +0.0001] (90% t); row mean −0.0040; 7 of 8 units below 0 |
| | **`vq4f`** | **+0.0063** | [+0.0018, +0.0108]; without the two partly overlapping sessions +0.0083 [+0.0048, +0.0117] |

- The down arm is negative in all three tests, so the rule fixed before the new rows (plan 4g) removed VQ4B6 downs. `vq4f` is the first arm clearly better than 03u4n on coding.
- **A repeat moved the `vq4f` gain.** On the R9700s the repeat gave −0.0023 where the second panel gave +0.0057; the mean of both runs was reported as
  +0.0056 [+0.0004, +0.0109] (queue note 04:54). The +0.0056 is the 8-unit mean: first panel plus both runs of the second panel, not the second panel alone. A single run cannot settle differences below about 0.005.
- **The encoder does not explain the down loss.** In layers 14, 20 and 36 (148 experts, about 2,450 coding rows each) the whole-expert output error is lower in all 148
  experts (19–23% lower with 03u4n's gate/up); errors of a token's experts add up as expected (ratio 1.000–1.005). Local output error
  does not predict KL across planes. VQ4B6 keeps length closer to the source (0.970, 0.983 with feedback; IQ1_M shortens outputs by 3–4%).
- 03u4n wrote 7 of the 8 new replies, which favours the packed baseline.
- The gate-only arm below tests the part of this result that Wednesday's lists use.

### Gate/up against down at 3 bits (`planes`, coding, 640 rows, 5 sessions, 95% bootstrap)

| Arm | Gain |
|---|---|
| 3 bits for 1,500 gate/up experts | +0.0180 [+0.0066, +0.0296] |
| 3 bits for 3,000 down experts | +0.0066 [+0.0006, +0.0127] |
| Null arm | 0.0060 |
| Packed | 0.0613 |

At equal bytes the difference is +0.0113 [+0.0036, +0.0191] (90% t), a sensitivity factor gate/up to down of about 2.4 [2.0, 4.5]. A list rebuilt with
the factor gains only about 0.0006 KL (calculated) and costs 4–5 points of turn control, so it is for the next pack.

### Error feedback on thinking-on replies (whole-expert output error, not KL)

Frozen factors, second capture (21 sessions, 19 used, none in the statistics), six layers (5, 14, 22, 30, 36, 38), rule fixed before. Ratio to plain VQ4B6:

| Rows | Experts | Sessions | Ratio [interval] | Worst expert | Length change |
|---|---:|---:|---|---:|---:|
| Coding, reasoning | 48 | 5 | 0.848 [0.798, 0.865] | 0.921 | −0.0030 |
| Coding, text and tool calls | 46 | 6 | 0.821 [0.794, 0.836] | 0.923 | −0.0036 |
| News, reasoning | 34 | 5 | 0.859 [0.781, 0.894] | 0.956 | +0.0025 |
| News, text | 29 | 6 | 0.872 [0.847, 0.888] | 0.941 | +0.0019 |
| Decompiling, thinking off | 38 | 2 | 0.839 [0.824, 0.853] | 0.928 | +0.0004 |

Exceptions: layer 38 alone has length −0.0147 on coding (mostly 38:239, 7% too long plain, 1.6% with feedback); 38:95 is worse (1.10) on 42 text rows of two stories.
The first three layers had given 0.867 [0.854, 0.880].

### Gate-only: feedback gate/up with 03u4n's downs (the mix of the real lists)

Rule 4i was fixed at 04:29: support if the 3-prompt mean is at least +0.001 and the row mean at least 0.

| Test | Gain | Interval | Reading |
|---|---:|---|---|
| Coding, first run, 954 experts, 3 prompts | +0.00099 | [−0.0016, +0.0035] | Needed +0.001; **not rounded up**. Row-weighted +0.0003; packed-again noise +0.0004/+0.0008; no non-finite in 61,230 values |
| Coding, repeat (`gate-only-again`, own root) | +0.0027 alone | | Rule fixed 05:27 before the repeat |
| Coding, both runs | +0.0019 over 3 prompts; +0.0032 over 8 sessions | [−0.0055, +0.0092]; [−0.0036, +0.0099] | Supports by the rule, weakly: worse in 4 of 8 sessions; noise +0.0005/+0.0010; against `vq4f` +0.0015 [−0.0055, +0.0086] |
| News, 9 stories, one run | −0.0064 | [−0.0107, −0.0020] | Worse in 7 of 9 stories, about 2.7% of 03u4n's distance to the full model. The noise arm (packed-again) is +0.0056 [−0.0032, +0.0143], as large as the effect. **No News rule had been fixed** |

Owner wording: no measurable loss, no proven gain on coding. The arm leaves out the lists' better News coverage (below). The real lists' own scores
(`real-list`, with the planes as encoded) are running and not recorded here.

### Unseen sessions (plan 4f; calculated, not scored)

25 of the owner's sessions that no list used; missed router share on the full model's routes, first 10,400 tokens of each session. It can show losses above about 0.35 points only.
No list is clearly worse on coding; all are slightly better than 03u4n, and each is worth under 0.001 KL.

| List | Missed share | Difference | Groups better |
|---|---:|---|---:|
| 03u4n | 4.32% | – | – |
| spare-2 `bm +1 GB` | 4.09% | −0.23 [−0.35, −0.12] | 7 of 8 |
| spare-2 B (`b-downs`) | 4.14% | −0.18 [−0.28, −0.08] | 7 of 8 |
| A `final-2` | 3.99% | −0.33 [−0.40, −0.27] | 8 of 8 |

Weight error 0.134 → B 0.069, A 0.108. The fitted KL effect is −0.016 and −0.006 (calculated). The earlier independent review, on halves of the fitting sessions that were hard for the new lists,
read the coding miss as 03u4n 4.34, A 4.85, B 4.57, `bm +1 GB` 4.56, spare-2 4.61% (recent private chats 4.87 / 5.44 / 5.32 / 5.27 / 5.31), and News 27.1 against 10.6–10.9. It advised saying "about equal on coding,
not better". The unseen test is the fairer one and gives a small gain.

### Lists as built (calculated, 02:46 to 05:15)

| | 03u4n | A `final-2` | `bm +1 GB` spare-2 | B spare-2 |
|---|---:|---:|---:|---:|
| Missed router share, coding (fitted) | 4.34% | 4.13% | 4.10% | 4.11% |
| Missed router share, recent private chats | 4.87% | 4.55% | 4.70% | 4.73% |
| Missed router share, News | 27.1% | 9.8% | about 10% | about 10% |
| Weight error, coding | 0.135 | 0.111 | 0.071–0.072 | 0.061 |
| Turn-start weight at 3 bits or better | 11% | 54–55% | 63–67% | 58–60% |

Turn-start weights of the spare lists are those of the spare-1 versions, which differ from spare-2 only in the removal ranking.


- Spare-2 `bm +1 GB`: 83.198 GB, +1,136 / −951 experts against 03u4n, IQ2_XS only in fewer than 3 layers.
- **Decode speed is calculated** from measured call times of real expert mixes (15 experts, 5090 and R9700s), against 03u4n on the same server with the new R9700 kernels, at 1 / 4 requests:
  A −3.4/−0.3%, B −3.5/+1.1%, bm +1 GB −3.8/+0.7%, B spare-2 −3.1/+1.4%, bm +1 GB spare-2 −3.4/+1.0% (all within 4.2% including ranges). With the old R9700 kernels
  A −2.8/−0.8%, bm +1 GB −0.6/+2.3%. Against today's production server: spare-2 of bm +1 GB −0.5/+2.7%, and 03u4n on the new server +3.1/+1.7%. Layer-balanced against ranked split on 03u4n:
  +6/+11% (model; earlier +4/+8).
- The earlier model missed a cost per format on the R9700s. Measured with 15 experts: VQ4B6 beside IQ2_XS adds 20 µs, adding MXB3 4–10 µs more, all three 16–26 µs, and unused but eligible formats 9–14 µs. This took the first A to −4.9 to −5.9%, above the user's 5% limit, and led to the new A. The 5090 waits for
  the R9700s in 14 of 40 layers at one request, so R9700 kernels are the lever; the 5090 decode time fits about 14–16 µs fixed per call plus bytes at about 1,676 GB/s for every format.
- Measured kernel gains (R9700, bit-identical): grouped table reads at five tokens IQ1_M −5.4%, IQ2_XXS −8.6%, IQ2_XS −10.5%, MXB3 −2.4% in the first benchmark; final build against `c4-v8`, 5 tokens −7.4 / −7.4 / −8.4 / −3.0%, 13 tokens −4.7 / −2.7 / −2.2 / −2.6%,
  48 tokens −3.0 / −0.5 / −0.2 / −1.6%, one token 0, VQ4B6/VQ4B7/MXFP4 unchanged (spread at most 2.5%). One launch per projection: mixed calls −5 to −18% at 6 experts, single formats 0–9% slower;
  VQ4B6 books prefetch: all variants within ±1.7%.

### Repeatability and noise of reference scores (2026-12-22)

- **Start scores (thinking-off first token, 4 probes) between two runs:** packed KL to full 2.38 → 3.09, 4.46 → 7.09, 3.49 → 5.98, 1.24 → 1.02; the full model moves 0.01–0.09. Both cards. Cause open (rounding likely, damage not excluded). 03u4n is clearly bad there
  (1.0–7.1); raised arms run 0.001–0.50. Four probes cannot rank raised arms by tenths.
- **Coding (640 rows):** packed 0.0568, 0.0583, 0.0613 in three runs; the null arm 0.0060. Mean KL of packed per session moves at most 0.010 between runs, one probe by 0.5. Full and packed on the same probes in three runs (two R9700s, one 5090) differ like ordinary
  rounding noise; no sign of damaged coding scores. Exact repeats are equal in only 128 of 1,024 rows. A repeat of an 8-unit mean can move it by 0.001–0.002.
- Integrity tests (`92fa072d4`) bit-compare with the unchanged scorer on 333 tensors and 7 layers on the CPU and catch 16 of 16 injected errors; they are used from Tuesday night.

### Production gate parity and the placement rule

The production gate's parity part failed at 03:41 for the candidate with the shorter 5090 loop: the ranked and the layer-balanced split differ by mean KL 0.0274 (limit 0.025) and top-1 0.851 (limit 0.922) on 436 random-token rows; batching alone gave 0.011 and 0.952.
The first look at the spread already suggested rounding, and a check settled it: the loop build with the ranked split equals `deepseek-main-next` bit for bit on all 492 rows; three splits are equally far apart (KL 0.0246–0.0269, per position 0.020–0.022);
no lane correlation; real text gives KL 0.012 mean and 0.006 median. The limits had never been calibrated for two splits. Random tokens have entropy of about 10 nats, and changed-top rows have a median margin of 0.17.
Later, the codec gate's `program` part and the pack gate's `correct` part were found to carry the same limits (top-1 is a coin toss on text at a limit of 0.95: text value 0.948). The new rule (three placements, thresholds 1.5 and 0.05 chosen, not derived; [guide](../docs/maintainer/quantization-damage.md))
gave on random tokens KL 0.0217 / 0.0202 / 0.0217, ratio 1.08, correlation −0.0004 to +0.0012, and on v9k's replay with copies between the R9700s a ratio of **1.47** (limit proven above 1.5), excess lower bound −0.002 and shift at most 0.0017. It cannot see an error that is common to all three placements.

### Non-finite results: a rounding gap in the R9700 helper (2026-12-22 06:01)

Building the helper check (server check for invalid helper results and an idle recheck), the first version's disk test failed; the cause was a use-after-free in the test, not production (fixed `9ec57f718`; passes). Its decode part then found
that no decode round reported a deliberately damaged card. Cause: `bf16_round` in `src/ops/r9700/moe_helper_common.h` overflows for NaNs whose mantissa is all ones and returns ±0, so the 5090 never sees such a value, in decode, verification and prefill. This is
in base code and in production and v9k. Healthy data is unaffected; a damaged memory read of all ones would silently drop expert contributions. The rounding step is **proven on the CPU** (all 2^32 patterns with the fix); on the card it is **inferred**.
The fix `9256d7d41` has kernel and test review GO (new `kernels` part, R9700s, about 15 min) and ships with the first server after Wednesday. The 5090 check cannot see damage in VQ4B6 or VQ4B7 records at all (their scales are always finite and small); only the background recheck finds it, and `docs/serving.md` is to be corrected.
This sharpens the 2026-12-22 note above that a NaN becomes zeros at the next quantizer: the loss can happen already in the helper's rounding.

## Real-list scoring of bm +1 GB spare-2 (2026-12-22 06:14 to 08:28)

Reference program (not the assembled pack), planes as encoded and converted by `real_list.py` (`edbab5533`, review GO), gain in KL to full over 03u4n's own codecs. Rules 4i and their later
additions (`a1511c641`, 06:21) were written before any of these scores.

| Test | Result | Interval | Limits |
|---|---|---|---|
| News, 9 stories, 1,152 rows, one run (R9700s) | KL 0.240 → 0.119, gain +0.121 | [+0.041, +0.201]; 8 of 9 stories better, the other −0.014 | Noise (packed-again) −0.0008 [−0.0100, +0.0084]; 0 non-finite. A repeat was dropped after the score was seen (gain far above noise). The format alone had cost 0.006 in the gate-only arm |
| Coding, first panel, 640 rows, 5 sessions, one run first (5090), then repeat | +0.0216 and +0.0229 | [+0.0051, +0.0381] for the first run | 5/5 better. Without sessions 0020 and 0026: +0.0296 [+0.0015, +0.0576] |
| Coding, second panel, 8 sessions = 3 prompts, two runs (R9700s, 5090) | +0.0247 and +0.0234, mean +0.0241; the R9700 run alone [−0.0005, +0.0500] with 7 of 8 sessions better | | A first read of 3 prompts had packed-again (same pack) at −0.0029 [−0.0054, −0.0003], so 3-prompt intervals are not trusted |
| **Coding, final, 8 units, all 13 sessions** | **+0.0229**; KL 0.063 → 0.044 (−30%) | [+0.0130, +0.0329]; 8/8 units better; without 0020/0026 +0.0276 [+0.0168, +0.0385], 6/6 | Packed-again noise −0.0017 [−0.0035, +0.0001]; 0 non-finite |
| Coding on text not used to choose the packs, 505 of the first panel's 640 rows, 5 sessions | +0.0231 | [+0.0044, +0.0418]; 5/5, both runs | Made after seeing the scores, so supporting only |
| Turn starts, decompiling with thinking off, first token of first turns | KL 2.90 → 0.02; log-odds prose difference −6.06 | [−7.38, −4.75]; 8/8 prompts | See below |

- **Limits stated by the page review:** 8 of the 13 coding sessions are in the text used to *choose* the packs (the other 5 alone give the same gain); 13/13 holds only for the two-run mean; the turn-start prompts share most of their text with that selection (4 of 8 helped
  to choose the recipe). The comparison measures closeness to the full model, not correctness; early turns only; `A final-2` and `b-downs` are not scored; the assembled pack is untested. The News test is **one run** and has the least support; the
  News cause is not shown.
- **Turn starts** (first token, decompiling, thinking off): probability that the turn opens with a tool call: full 82–96%, 03u4n 0.1–28%, B 86–98%. The likeliest first token equals the full model's in 8 of 8 prompts for B and 0 of 8 for 03u4n. The 4 prompts never scored before (`start2`): −5.35 [−6.86, −3.83], 4/4. Only the first token, one kind of task, one project.
  The original rule (8 prompts, whole 90% interval) is met.
- **Reading across the three tests.** The first read after the gate-only arm (no proven gain on coding, slightly worse on News) had reversed on the real list: the real list differs by its News coverage and turn-control precision, which that arm left out.
- **Fits.** All four lists fit every needed placement (list-only, full precision): `bm +1 GB` 114.8 MB spare (also with 16 MiB less per card), `b-downs` 311.7, `bm-downs` 311.6, A 124.8 at margin 512; swapped starts 8/8; 8,311 gate/up planes with feedback in the real pack.

## Candidate 4 checks of tonight's later hours (2026-12-22 06:31 to 09:08)

**Encoder.**
- **VQ4B7 with feedback** (`130e495c2`; 32 experts in layers 5, 14, 30, 38; whole-expert output error, not answers): coding 0.856 [0.817, 0.873], News 0.874 [0.824, 0.902], worst 0.917 and 0.939. Usable for the next pack.
- **VQ4B6 downs** have no encoder error and less output error than IQ1_M in all 207 experts checked; their model-level loss (−0.0035 over 8 units) is within run noise by this reading, but the first run alone is not proof. Calculated, not scored: dropping them costs about 29 experts, +0.06 points of missed coding share (about 0.0002 KL); using VQ4B6 for about 810 of 1,521 IQ2_XXS downs would remove all drops (coding −0.06, News −0.12 points, error 0.115 against 0.110) and is not covered by any test. Retest design: plan 4j.
- **Length factors** (1,717 experts, `factors.json`; idle CPU, about 3 h faster than forecast): 03u4n outputs average length 0.920 (0.883–0.961 by layer), VQ4B6 0.966 (172 experts), with feedback 0.983 (62 experts); the factor for length 1 averages 1.088, the least-error factor 0.810; on 4 held-out coding sessions the factor for length 1 gave 1.014 (slightly too much). Scored arms: Tuesday night (rule 4h).
- Calculated effect of the retest: 6,627 downs carry 44% of coding use, like last night's 1,592, so the effect is not expected to be larger (+0.0025).

**Next server (`deepseek-1214-next`, then `-next-fault-type` `c68ce2c1c`).** Measured on 2026-12-22 morning: passed `op`, `disk`, `sanitizer` (5090); `kernels`, `decode`, `failed`, `recheck` (R9700s; numbers in the ledger). `engine` failed: the test injected the fault, no card was faulty. The server returned the
raw exception to the client in a prefill round instead of a typed `ExpertHelperFault`. Fix reviewed; receipts for the changed server repeat tonight. The disk-test failure of 04:47 had been a test bug (see above). Measured IQ call times against the base: IQ1_M +4.6 / +6.5 / +2.1% at 1 / 5 / 13 tokens, IQ2_XXS +5.8% at 5, IQ2_XS +4.0% at 5,
VQ4B6, MXB3 and MXFP4 even; the cause is the combined launch. It is already in the calculated B +1.4/+0.9% and A +2.4/+1.3% (1 / 4 requests), but the cause is not known. The recheck of stored records found damaged bytes and read errors on both R9700s in 5.2 s idle with no measurable power.

## Corrections (2026-12-22)

- **Encoder gains of 0.43–0.46** are withdrawn (above).
- **MXB3 speed.** 56.9, 69.4 and 85.1 µs at one token are per call of six experts, not per expert.
- **Card used for kernel tests.** The MXFP4 and VQ4B6 passes before 00:49 ran on 03:00.0 only. An earlier queue note claimed 16:00.0.
- **"Removals cost little"** in the queue entry of 23:45 goes further than its interval (above).
- **"No expert gets a worse codec"** in the candidate-4 plan was wrong for the lists; it holds only for the test arms.
- **Predicted VQ4B6 gain.** The 2026-12-22 01:14 reading rule expected about +0.005 for VQ4B6 in a whole model. The measured gain of the plain format is +0.0033 (not resolved); the gain sits in gate/up and the down planes lose.
- **"Start scores rank the raised arms"** (dose test, first token with thinking off): four probes and a repeat that moved packed KL by up to 2.6 nats do not rank arms by tenths.
- **First speed model.** Before 02:25 it left out the cost of each additional format on the R9700s; every earlier speed for A and B is replaced by the joint table above (calculated).
- **"List A/B approved as described."** The first final lists of 01:54 are replaced by the spare-2 lists and `final-2` A; the independent review had called B, bm and +1 GB no-go until the pooled coding result.

## Open items

- Score `iqb0`–`iqb3` in `b2r` on the R9700 pair and the `gctxa` classes in `c-875` and `a`.
  Use the results to select kept-record promotions within the Monday swap budget.
- Run the fenced engine decision calibration: c2 twice, then W0.
- Fantasy Life hosted-1214 holdout coverage check. Intake done: 127 runs, 89 functions, no
  overlap with calibration or evaluation. The full 51 M-token replay would take 7.4 GPU days, so
  it runs as a stratified sample (user, 2026-12-19): all 89 functions and all 60,937
  turn-control rows, about 1.5 M tokens, after candidate 2's gates.
- Engram FP8 A/B.
- Incident teacher-forced diagnostic: full vs cal1 unquantized vs cal1 quantized.
- Replay of 10 first-day incidents, 44 draws on each of three arms (`a7f54b4ee`): ready, not run.
  Count the labels of cut draws as failures.
- Absolute KL of 03u4n and 03n (`49ac19ef0`): ready, not run.
- c4exp: IQ2_XS against native for 38:215 and 37:16, single records 18:307 and 19:237, the three
  protected records, and per-projection probes (PM11). A first start failed before any result; the fix is
  reviewed GO (`d3ce4b0c7`).
  Update 2026-12-22: the dose test replaced most of it; the single records are not tested.
- Thinking-off prose by layer band (stopped at layer 11 of 40, no output); News test A; hosted holdout replay on 03u4n and cal1.
- Dose test: News, thinking-off decompiling and turn control are not scored; the experts with a worse codec and the 56 MXFP4 experts at 3 bits are not tested.
- Moving 3-bit bytes from down to gate/up (factor about 2.4) is for the next pack; the `planes` coding rows repeat the dose results (packed 0.0583 against 0.0568).
- Real list `bm +1 GB` (spare-2): scored (see below). Still untested: the assembled pack, `b-downs` and `A final-2` as scored lists, and the real list's News in a second run.
- Retest of VQ4B6 downs inside B (plan 4j), and the length-corrected downs, for the pack after Wednesday.
- Repeat the first-panel result of the coding arms with the `vq4f` planes on the real list; one run cannot settle differences below about 0.005.
- Error feedback: VQ4B7 with feedback (one expert, next pack); the length fit and `down_scale` arms.
- The non-finite value on 16:00.0: cause unknown. Checksums of the stored state in every scoring run (integrity checks `92fa072d4`, from Tuesday night).
- R9700 `bf16_round` maps all-ones NaNs to zero (proven on the CPU, inferred on the card): fix `9256d7d41` for the first server after Wednesday.
- Served check of the exact known-wrong News request on the new packs.
- Native thinking-off turns and general/news prose in candidate 4's calibration, then a check that both
  errors shrink.
- Per-turn producer labels at the next data intake.
- Decomp KL reported separately for Fantasy Life (1214) and Fire Emblem (1017).
- Every later candidate reports both targets, turn control and looping (visible loops plus server recoveries), on the same panels.
