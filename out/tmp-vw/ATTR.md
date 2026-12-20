# Attribution patching for the 1214 c2 build (review item 5, 2026-12-19)

Numbers, layer IDs, expert IDs and class names only. No private text is reproduced.

- Code: `/tmp/claude-1000/s/926272966620/scratchpad/attr/` (copied to
  `/mnt/mediapool/jared_things/local_llm/deepseek-1214-study/scripts/attr/`).
- Private working directory: `~/ai/deepseek-1214-calib/private/attr-20261219-175116/` (mode 0700).
- Decision panel: the c3tests manifest
  (`~/ai/deepseek-1214-calib/private/c3-tests-20261219-173141/panel/manifest.json`, written by
  `c3tests/prep.py`): 20 calibration contexts of 404–5,778 tokens with full prefill and 586
  decision rows (next token EOS, think-close or DSML), plus the about 50k-token incident prompt with
  three leak and five clean c2 continuations under replay prefill.

STATUS: finite-difference validation PASS (2.1). Single-context add-back correlation FAIL (2.2): below ~10–20 nats a single-unit add-back is not reproducible (2.3). Held-out joint add-back on W0 (2.4): the four top-ranked units recover ~0.5 of the think-close/EOS gap on calibration turns, additively; on the 50k incident (2.5) they recover ≤ ~0.1.

## 1. Design

**Metric.** For each panel context, teacher-forced log P(think-close = 128822) and log P(EOS = 1)
at every labelled decision row (the logits row whose next token is the probe target). The default
metrics are `tc` = sum over decision rows of log P(think-close) and `eos` = sum of log P(EOS).
`target` (log P of the labelled token) and label filters (`tc:think_close+d1_reasoning_close`)
are also accepted. Per-row values for every arm are saved, so any subset can be rescored later.

**What is attributed.** Attribution runs from the packed (c2 decomp) state toward the full model,
in the add-back direction. Each unit gets

    est = <a_src − a_packed, ∂M/∂a>  (evaluated in the packed run)

Here a is the activation where the unit enters, recomputed on the packed run's own input with only
that unit's weights at source precision. This weight swap is the exact counterpart of restoring
the unit.

| Unit | Activation and delta |
|---|---|
| Kept IQ record L:e | MoE output; w·(f_src(y) − f_iq(y)) on its routed rows (route and gate unchanged) |
| Pruned record L:e | MoE output; router over keep ∪ {e}: at each token where e enters the top-6, direct w'_e·f_e(y) plus **redistribution** Σ_{j≤5}(w'_j/w_j − 1)·r_j − r_6 (the five remaining gates renormalize, the sixth route is displaced). Reported separately as `direct` and `redist` |
| Native record | identical to source (checked with `--check-native`); scores 0 |
| Dense class at L: hc (HC mixes + attn/ffn norms), attn (q_a, q_b, kv, o_a, o_b, norms, sinks), compressor (KV sources 2/8/14/20), engram (kv projection and gate; L1, L14) | the layer re-run with that class at source and everything else packed, with the packed routes and index selections; delta of the layer's outputs (residual, HC pre-mix, produced compressed rows) dotted with their gradients. Exact within the layer, linear downstream |
| shexp | MoE output; shared_src(y) − shared_packed(y) (exact within the layer) |
| head | exact: M with the source head and norm minus M packed |
| embed | layer-0 residual delta |
| indexer, router | indexer weights act only through the discrete top-k, which attribution holds fixed, so they get no estimate and are measured by add-back (two indexer arms are in every validation set). Router rows equal source on every kept row (`torch.equal`, checked per layer) |

Under this definition the sum over all units is the first-order full-minus-packed gap. The `full`
add-back arm measures the actual gap.

**Backward.** The forward pass streams one layer at a time and runs every context per resident
layer. For each layer it saves the input residual (BF16, which is exact), the HC pre-mix, the
routed top-6 IDs, the index selections (at index layers) and the compressed rows (at KV sources),
in host RAM (`--ckpt ram`) or under the private directory (`--ckpt disk`). Layers are then
reloaded in reverse and recomputed under autograd from their checkpoints with frozen discrete
decisions (`core.layer_bwd`), in two phases:

1. Per chunk, attention and FFN, with the SWA kv rows and compressed rows as leaf tensors.
2. Their accumulated gradients pushed back through the row-local producers.

So chunks of 4,096 rows keep memory bounded at any length, and the result does not depend on the
chunking. The gradient at the compressed rows is accumulated over every consumer layer and handed
to the producing KV source (2, 8, 14, 20).

Replay prefill matches `forward.py` and the c3tests driver:
- the encoder (layers 0–19) runs over every row;
- layer 20 builds its compressed rows and index keys over every row, then truncates to the decoder
  rows from s = prompt − 128;
- decoder windows are cut at s.

Prompt rows before s reach the decision only through layer 20's compressed rows, and the
backward follows exactly that path.

**Differentiability.**

| Op | Treatment |
|---|---|
| matmuls (BF16 operands, FP32 accumulation), RMSNorm, RoPE, sqrt-softplus router scores and gate normalization, SwiGLU with clamps, softmax attention with the learned sink, ratio-2 compressor softmax, HC mixes (sigmoid, Sinkhorn with 20 passes), hc_pre/hc_post, Engram gate (signed sqrt + sigmoid), log-softmax head | plain torch autograd (the reference's own functions with torch ops) |
| FP8 activation quant-dequant, SWA FP8 / main E2M1-E4M3 / index E2M1 state codecs, BF16 operand and residual casts | straight-through (exact forward value, identity gradient) via a custom Function |
| IQ1_M / IQ2_XXS / IQ2_XS / MXFP4 dequant | weights only, no gradient needed; decoded inside the recompute so they are never saved |
| routed top-6 and index top-512 / candidate pool | frozen from the forward; gradients flow through the selected rows and through the gate weights of the selected routes |

No custom kernel lacks a backward: the reference path is plain torch except the compiled index
score reduction, which only feeds the frozen top-k. Large intermediates (each 256-row attention
block, each expert's GEMMs) are recomputed in backward.

**Forward fidelity.** `core.layer` (packed and full) reproduces the sealed reference
(`Block.window` and bos14's per-token MoE) on the first 48 tokens of one panel context on CPU:
- y, the HC pre-mix, the layer-2 index selection and the compressed rows are bit-identical at
  layers 0–2;
- the MoE output agrees to 1e-6 relative (summation order).

This was checked before and after the chunked restructuring (`test_ref.py`).

## 2. Validation

### 2.1 Finite differences (CPU, float64, decisions frozen), PASS

`fdcheck.py` runs the attribution code in a smooth float64 mode: every STE/codec rounding is
off, and routes and index top-k are frozen at the base. It compares each analytic gradient
with a central difference (eps 1e-4) along two seeded random directions. Probes are the last
4 rows (metric: log P(think-close) and log P(EOS)) of one panel context (`case132`).
`fdverify.py` passes a check at rel <= 2e-3, or when both values are |x| < 1e-6.

| Part | Tokens | Layers checked | Worst rel | Checks |
|---|---|---|---|---|
| A, full prefill | 40 | L0–L3: dX, dpre, dout; 4 pruned + 4 IQ units | 1.1e-5 | 21 |
| B, replay from row 16, run to L21 | 48 | L20–L21: dX, dpre, dout; L20 dX prefix rows only; 2 pruned + 2 IQ units | 3.5e-7 | 12 |

Part A notes:
- L0 dpre is 0 analytically and about 1e-10 by finite difference. This is structural: the four
  HC streams are identical at the input, so dpre is zero. fdverify counts it as a pass under
  its |x| < 1e-6 rule.

Part B notes:
- The replay-from-checkpoint check matches to 2e-16.
- "L20 dX prefix rows only" perturbs only rows < 16. Those rows reach the metric only through
  layer 20's compressed row 0, so this exercises the replay-prefill gradient path (1.7e-9).

Unit checks inject the exact first-order MoE delta of one record and compare it with the finite
difference of the metric:
- IQ units are checked against the source-weight delta.
- Pruned units are checked against the direct term plus the routing redistribution.
- Both match to <= 1e-8, so the per-record formulas and the backward pass through the layer
  are exact.

What this does not test:
- the BF16/FP8 STE approximation, whose gradient is the straight-through one;
- the first-order truncation;
- the frozen top-k.

Section 2.2 measures how much these matter.

### 2.2 Attribution vs measured add-back (GPU, case034, 3,415 tokens, 31 decision rows)

Result: FAIL at the requested bar (Spearman >= 0.8 on single-unit add-back). The run was on
2026-12-20, 01:52–03:37, on the 5090, through `validate.sh`.

There were 41 arms:
- 12 census tier-1 records;
- the top-6 |est| units per class (pruned, IQ, dense);
- 3 seeded random controls per routed class;
- 2 indexer arms, head, and full.

Effects are summed over the 31 decision rows (nats, arm − packed).

| Class (n) | tc Spearman | tc Pearson | eos Spearman | eos Pearson |
|---|---|---|---|---|
| pooled (37) | 0.38 | 0.76 | 0.47 | 0.83 |
| IQ (9) | 0.25 | 0.82 | 0.78 | 0.95 |
| pruned, direct + redistribution (21) | 0.34 | 0.73 | 0.23 | 0.71 |
| pruned, direct term only (21) | 0.43 | 0.72 | 0.13 | 0.68 |
| pruned, redistribution only (21) | −0.12 | −0.32 | 0.33 | 0.17 |
| dense, all attention (7) | 0.82 | 0.90 | 0.82 | 0.73 |

Exact or near-exact checks:
- head: est −2.79 / −4.68, measured −2.62 / −4.19.
- The full-minus-packed gap is −145.1 / −119.5. The independent c3fwd forward gives −145.9 / −133.1.

**Measurement floor.** Single-unit add-back effects below about 5–10 nats are not reproducible,
so they cannot rank units at this scale. The evidence:
- Units with |est| < 0.01 measure up to +15.8 nats:
  - 0:16: est +0.05, measured +15.8 (tc);
  - 6:161: est −0.001, measured +10.1 (eos);
  - 8:100: est +0.2, measured −6.4 / +5.7.
- Even the packed baseline differs between the two independent implementations: −886.3 / −859.4
  here vs −890.7 / −861.9 in c3fwd.
- The same arm measured by the independent c3fwd forward differs:

  | Arm | here (tc / eos) | c3fwd (tc / eos) |
  |---|---|---|
  | 14:199 | +2.8 / +3.5 | −1.6 / −3.4 |
  | 0:16 | +15.8 / +4.7 | +6.6 / +4.9 |

- The most likely cause is discrete decisions (route top-6 and index top-512) flipping under
  bit-level differences and compounding over 3.4k rows. The floor has not been measured directly;
  no null arm (branch at layer 0, no change) and no repeat run were made.

**Above the floor the ranking holds, but n is small:**

| Units | tc Spearman | eos Spearman |
|---|---|---|
| |est| >= 5 (10 tc, 8 eos) | 0.71 | 0.88 |
| |est| >= 10 (6 tc, 5 eos) | 0.89 | 0.90 |

- The four largest units match in sign and roughly in size (est vs measured, tc):
  - 38:319 (pruned): −38.4 vs −31.2;
  - 38:215 (IQ): −39.2 vs −27.7;
  - 37:16 (IQ): −23.2 vs −17.2;
  - 19:130 (pruned): −12.1 vs −5.3.
- Two large estimates are contradicted: 16:3 (est −16.7, measured +2.7) and 39:41 (est −11.6,
  measured +5.6).
- Indexer arms (no estimate) measure 20:indexer +2.8 / +3.3 and 2:indexer −5.2 / +2.0, both
  within the floor.

**Consequences.**
- The tool is validated as an exact first-order gradient (2.1).
- It is not validated as a predictor of single-unit add-back for small units, and that test
  cannot pass while the measurement floor is ~5–10 nats.
- Use the estimates to nominate large units (|est| >= 10 summed over the context), and confirm
  each candidate by measured add-back on more than one context.
- Next measurements that would settle it:
  - a null arm and one repeated baseline to measure the floor;
  - the held-out joint add-back of the top-k units (section 3, step 3b), whose effects are far
    above the floor.

Top units not native in W0 (est, nats summed over case034's 31 rows):

| Metric | Units |
|---|---|
| tc | 38:215 iq −39.2, 38:319 pruned −38.4, 37:16 iq −23.2, 19:130 pruned −12.1, 39:41 iq −11.6, 9:263 iq +7.9, 38:24 iq −5.2, 18:147 iq −5.0, 13:203 iq −4.8, 19:33 iq +4.8 |
| eos | 38:215 iq −41.5, 38:319 pruned −31.5, 37:16 iq −23.2, 19:130 pruned −13.2, 9:263 iq +8.5, 39:41 iq −8.3, 27:98 iq −7.0, 17:178 iq −7.0, 38:24 iq −6.9, 12:334 pruned −4.8 |

Measured add-back confirms the sign of the first four on both metrics. It contradicts 39:41 on both, and 9:263 on tc (measured −0.3, though +15.8 on eos).

### 2.3 Measurement floor (GPU, case034, 2026-12-20 03:40–03:49)

`addback.py --arms null,0:16,6:161` on c2: `null` reruns the identical packed computation from
layer 0. Effects are in nats, tc / eos, summed over the 31 rows.

- **Null vs the in-run base: +0.84 / +9.41.**
  - Mean per-probe |Δ| is 1.07 (log P think-close), 1.20 (log P EOS) and 0.14 (target).
  - The largest per-probe |Δ| is 3.5 / 4.2 / 1.6.
  - The GPU forward is therefore not run-to-run deterministic, and the small differences are
    amplified, most likely by route and index top-k flips.
- **Repeated packed baseline vs the run in 2.2:** −890.7 / −862.8 against −886.3 / −859.4.
- **Repeated arms (2.2 → now):**

  | Arm | tc | eos |
  |---|---|---|
  | 0:16 | +15.8 → +21.5 | +4.7 → +13.8 |
  | 6:161 | −1.8 → +10.2 | +10.1 → +19.7 |

  Both have first-order estimates of about 0.

Single-unit add-back on one context is indistinguishable from zero below about 10–20 nats summed.
The 2.2 correlation failure is a measurement-floor limit, not a gradient error (2.1). Only units
well above the floor can be tested by add-back, and only across contexts against a noise
reference (2.4).

### 2.4 Held-out joint add-back on W0 (GPU, 2026-12-20 03:49–05:00)

**Setup**
- Base: W0 itself (sealed `max-max-1214-protected-03`: 9,363 kept records, 223 native). Counts
  were asserted before the forward.
- Contexts: all 21 calibration turns except case034 (17 sessions, 38.7k tokens), in served replay
  (`manifest-replay.json`).
- Arms:
  - full;
  - noise (c3fwd's null, with its seed-0 draws);
  - null (W0 rerun);
  - each of 38:215 (IQ), 38:319 (pruned), 37:16 (IQ), 19:130 (pruned), restored to source;
  - u4: all four;
  - A: option A's 38 L10–19 promotions only, without its 45 funding drops;
  - u4+A.
- Net recovery is c3fwd's (|w0| − |arm|) / (|w0| − |noise|), with a 90% bootstrap over sessions
  (`holdout.py`, which calls c3fwd's `analyze.net_recovery`). "sum" is the sum of the parts'
  recoveries.
- `rows/tc` and `rows/eos` are |Δ log P| of think-close and EOS at every decision row: the
  attribution metric.

All 21 turns (17 sessions, 438 rows):

| Arm | rows/tc | rows/eos | DSML target (n 414) |
|---|---|---|---|
| null | −0.02 [−0.05, +0.01] | −0.02 [−0.07, +0.03] | −0.04 [−0.30, +0.31] |
| 38:215 | +0.24 [+0.20, +0.28] | +0.24 [+0.20, +0.29] | −0.20 [−0.46, +0.11] |
| 38:319 | +0.22 [+0.20, +0.24] | +0.17 [+0.14, +0.19] | −0.07 [−0.17, +0.13] |
| 37:16 | +0.07 [+0.04, +0.09] | +0.07 [+0.04, +0.10] | −0.02 [−0.14, +0.07] |
| 19:130 | +0.03 [+0.01, +0.06] | +0.04 [+0.01, +0.07] | −0.24 [−0.64, +0.04] |
| u4 | **+0.51 [+0.46, +0.56]** (sum +0.56) | **+0.45 [+0.39, +0.49]** (sum +0.52) | −0.09 [−0.42, +0.17] |
| A | −0.00 [−0.05, +0.04] | +0.04 [+0.00, +0.07] | −0.05 [−0.55, +0.39] |
| u4+A | +0.50 [+0.45, +0.54] (sum +0.51) | +0.46 [+0.39, +0.50] (sum +0.49) | −0.04 [−0.53, +0.51] |

Mean absolute gaps to full:

| Metric | W0 | noise | null vs W0 |
|---|---|---|---|
| rows/tc (nats) | 5.35 | 1.24 | 1.12 |
| rows/eos (nats) | 4.62 | 1.24 | 1.10 |
| DSML target (nats) | 0.014 | 0.001 | not shown |

Other classes:
- EOS-target probes are forced (gap 0): no information.
- The 3 think-close-target probes give A +0.59 and u4+A +0.68, but n is 3.
- On c3fwd's held-out half alone (8 sessions, 204 rows), u4 is +0.46 [+0.38, +0.52] on rows/tc
  and +0.42 [+0.32, +0.47] on rows/eos. The singles are within 0.05 of the 21-turn values.

**Reading**
- **The four attribution-nominated units recover about half of W0's think-close/EOS log-prob
  gap** at held-out decision rows, with intervals far above zero and the null at 0.
- Their effects add: u4 is within 0.05–0.07 of the sum of its singles.
- The measured order (38:215 ≈ 38:319 > 37:16 > 19:130) matches the case034 attribution order
  (|est| 39, 38, 23, 12).
- Option A's promotions do nothing measurable on these metrics, and add nothing on top of u4.
- None of the arms changes the DSML decision-token gap: it is 0.014 nats, at the noise level, and
  every interval spans 0. So the gain is in how strongly the model leans toward closing or ending
  at those rows, not in the chosen DSML tokens.
- Swap decisions remain the coordinator's.

See 2.5 for the 50k incident.

### 2.5 The 50k incident (gctxa) on W0 (GPU, 2026-12-20 06:03–07:20)

**Setup**
- Base: W0. Arms: full, noise, 38:215, u4, A and u4+A.
- Contexts: leak-71 and leak-81 (about 47.4k and 48.0k rows) in served replay, with c3fwd's
  manifest.json probes. Each has 1 spike, 15 spike_window, 1 content0 and 1 think-close probe.
- leak-96 was not started, because of the 07:35 cutoff.
- `gctxa.sh` runs one continuation per addback run.
- `core.layer` collects its outputs on the host (`out_device`), and `addback.py` keeps every
  residual in host RAM. Chunks of 2,048 rows go to the GPU one at a time.
- Old and new code give bitwise-equal values on a CPU test: case132, 330 tokens, layers 0–2,
  arms null and 0:16, 6 chunks.
- Peak 5090 memory was 15.3 GB (`nvidia-smi`, layers 0–1). The earlier version ran out of memory
  at layer 1.

**Results.** Net recovery (|w0| − |arm|) / (|w0| − |noise|), pooled over both continuations.
Both are from one conversation, so this is a point estimate with no interval.

| Class (n) | W0 gap | noise | 38:215 | u4 | A | u4+A (u4 + A) |
|---|---|---|---|---|---|---|
| rows/tc (36) | 0.67 | 0.21 | +0.00 | +0.07 | +0.07 | +0.03 (+0.13) |
| rows/eos (36) | 0.84 | 0.26 | −0.00 | −0.03 | +0.03 | −0.16 (+0.00) |
| spike_window/tc (30) | 0.67 | 0.22 | +0.00 | +0.11 | +0.10 | +0.06 (+0.20) |
| spike_window/target (30) | 0.33 | 0.13 | −0.00 | −0.03 | +0.04 | +0.03 (+0.01) |
| think_close/target (2) | 0.34 | 0.04 | +0.01 | −0.04 | +0.18 | +0.32 (+0.14) |

- The n = 1–2 spike and content0 classes swing by several units between continuations, so they
  are not interpretable.

**Reading**
- On the incident the four units recover at most ~0.1 of W0's think-close/EOS gap, and the
  result is not consistent across the two continuations.
- 38:215 alone is 0.00 on leak-81: it is not routed on that continuation's decoder rows.
- The noise floor is a third of W0's gap here (0.21–0.26 vs 0.67–0.84), against a quarter on
  the calibration turns.
- So the calibration-turn recovery in 2.4 does not carry over to the 50k leak. These units
  address the calibration decision rows, not this incident.

## 3. Sunday GPU runs (after the review GO)

Every command goes through `gpu.sh`. It takes the 5090 queue lock for that one command
(`flock /tmp/ninfer-gpu-queue.lock`; the work runs on the 5090 only, so the R9700 lock is not
taken). It requires at least 45 GB of available host RAM and 5 s of continuous 5090 idleness, and
runs at nice `$ATTR_NICE` (default 19; −5 for the 2026-12-20 runs) with the measurement venv.
Each step is its own background task. The scripts are committed in `out/tmp-vw/attr/`, with a
study copy in `deepseek-1214-study/scripts/attr/`.

```bash
A=/tmp/claude-1000/s/926272966620/scratchpad/attr   # working copy of out/tmp-vw/attr
P=$(cat $A/PRIV)            # ~/ai/deepseek-1214-calib/private/attr-20261219-175116

# 0. GPU smoke and GPU finite differences on a small slice (layers 0-3, T=40, quant mode off).
$A/gpu.sh $A/fdcheck.py --tokens <panel>/case132.u32 --T 40 --part a --chunk 16 --out $P/fd-a-gpu.json

# 1. Validation context (<= 4k tokens, 31 decision rows): attribution.
$A/gpu.sh $A/attr.py --contexts case034 --out $P/val-case034 --check-native
# 2. Candidates: 12 census tier-1 records, top-8 |est| units, 6 seeded random routed controls,
#    two indexer arms, head, full.
python3 $A/pick.py $P/val-case034/attr.json > $P/val-case034/arms.txt
$A/gpu.sh $A/addback.py --contexts case034 --arms "$(cat $P/val-case034/arms.txt)" --out $P/val-case034
python3 $A/correlate.py $P/val-case034/attr.json $P/val-case034/addback.json $P/val-case034/corr.json
# 2b. Independent forward cross-check (c3tests driver, sealed-reference Block path) of the packed
#     baseline and two pruned add-backs on the same context; compare log P per decision row.
#     (c3fwd's full arm must come first; it only adds pruned records.)
<c3tests>/c3fwd.py --manifest <panel>/manifest.json --groups case034 \
    --arms full,packed,s:14:199,s:0:16 --out $P/val-case034/c3fwd   # via gpu.sh-equivalent locks

# 3. Panel: the 20 calibration contexts (<= 5,778 tokens each, 40k tokens, 586 decision rows),
#    one streamed pass, checkpoints on disk (about 65 GB under $P/panel/ckpt, deleted as consumed).
$A/gpu.sh $A/attr.py --contexts case148,case133,case153,case165,case151,case137,case138,case163,case171,case132,case042,case113,case170,case047,case041,case035,case037,case065,case034,case056 \
    --out $P/panel --ckpt disk
# 3b. Held-out recovery (review item 5): pick the top units from the panel run on even decision
#     rows, then measure them as one joint add-back arm on the odd rows.

# Run 2026-12-20 (sections 2.3-2.4 and the gctxa step):
ATTR_NICE=-5 $A/gpu.sh $A/addback.py --contexts case034 --arms null,0:16,6:161 --out $P/floor-case034
$A/holdout.sh   # W0 base, 21 replay calibration turns; holdout-all.json, holdout-c3half.json
$A/gctxa.sh      # W0 base, the three gctxa leak continuations; holdout-gctxa.json

# 4. If time allows: the 50k incident, one leak continuation per run, replay prefill,
#    checkpoints on disk (about 40 GB), chunks of 4,096 rows.
$A/gpu.sh $A/attr.py --contexts gctxa-leak-71 --out $P/gctxa-71 --ckpt disk --chunk 4096
```
