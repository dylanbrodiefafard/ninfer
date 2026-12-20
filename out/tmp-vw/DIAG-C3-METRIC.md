# DIAG-C3-METRIC: decision-position metric, gap decomposition and add-back verdict (c2 decomp)

Scope: review items 1, 2, 5 and P1-3 for candidate 3 (DeepSeek-V4.1-Flash 1214, c2 =
`runs/max-max-1214-protected-02`, decomp profile). Numbers, layer/expert IDs and class names only;
the panel and all per-probe outputs stay in the private directory `c3-tests-20261219-173141/`.

## Method

- **Forward.** `c3fwd.py`, a teacher-forced, layer-streamed multi-arm forward built on the sealed
  measurement reference (`measure_forward.Block`, `moe_tile`, `stage1_kl_weights.PackedWeights`).
  Arms run in one pass per layer; groups are either full prefill (calibration) or DeepSeek's
  served replay prefill (the about 50k-token incident: encoder layers 0-19 over every prompt row,
  layer 20's compressed rows/index keys over every row, decoder layers 20-39 over the last 128
  prompt rows; continuations decode all 40 layers from the prompt's end state).
- **Checks before GPU use.**
  - Server-exact prompt: a scratch C++ renderer over `libninfer_serve` + the DeepSeek frontend
    renders request-a as about 50k tokens (= the server count; Python `encoding.py` gave about 50k).
  - BOS-14 reproduction on CPU, layers 0-21: full and packed per-layer BOS peaks equal the
    earlier bos14 decomp numbers exactly at every layer; add3 equal except L21 (one BF16 ulp).
  - Split equivalence (CPU, 9 layers): prompt 600 + continuation 300 equals the 900-row whole
    run bitwise (relative L2 0.0) for full and packed.
  - Served alignment (gctxa): packed log P(chosen) vs the served build's captured logprobs,
    159 probes: median |d| 0.052, p90 0.23.
- **Panel** (private): 20 calibration sessions capped at 8,192 tokens (37.5k tokens; 586 decision
  probes: DSML 522, think-close 42, EOS 22) and gctxa (incident prompt + 15 decomp continuations:
  3 leak spikes +-8 tokens, 12 clean EOS stops; reasoning closes, content token 0, answer ends).
- **Metric.** Mean |log P_arm(decision token) - log P_full| per class. Held-out half = alternate
  sequences. Net recovery = (|packed| - |arm|) / (|packed| - |null|) with a 90% bootstrap over
  contexts; the null arm is full with the input embedding perturbed by ~1 BF16 ulp.
- **In-run rule.** Full and packed differ between runs that use different arm sets (moe_tile's
  4-record grouping and batch shapes change): run b vs run c, same probes, mean |d| 0.053 (full)
  and 0.070 (packed), max 1.8 / 4.2 nats, argmax agreement 98.0 / 97.4% -- the size of the null
  floor (0.062). Every comparison below is within one run; the null floor is applied as each
  probe's own null gap.

## Item 2: gap decomposition (run b, calibration, 5090)

Arms: full; prsrc (c2 keep, source experts and dense); priq (c2 keep, packed IQ + native experts,
source dense/embedding/head); packed (c2 as served).

| class | n (held-out) | full mean lp | null | prsrc | priq | packed |
|---|---|---|---|---|---|---|
| DSML | 522 (228) | -0.32 | 0.030 | 0.037 | 0.111 | 0.103 |
| think-close | 42 (19) | -4.51 | 0.497 | 0.636 | 1.244 | 1.460 |
| EOS | 22 (11) | 0.000 | 0 | 0 | 0 | 0 |

- prsrc net recovery: DSML 0.87 [0.74, 0.97], think-close 0.89 [0.63, 1.19] -> pruning carries
  ~11-13% of the above-floor gap; the kept experts' IQ codec carries ~87-90%; packed dense
  tensors, embedding and head add ~0.
- EOS probes are forced end-of-turn tokens (full log P = 0.000): uninformative.

## Item P1-3: dense tensors by function (run b, median relative L2 vs full at the probes)

| quantity | L0-9 | L10-19 | L20-29 | L30-39 |
|---|---|---|---|---|
| packed, same-input routed (full's FFN input) | 0.49 | 0.51 | 0.53 | 0.51 |
| packed, same-input shared expert | 0.05 | 0.05 | 0.06 | 0.05 |
| packed, propagated residual | 0.26 | 0.49 | 0.58 | 0.62 |
| prsrc, propagated residual | 0.10 | 0.27 | 0.36 | 0.39 |
| null, propagated residual | 0.08 | 0.21 | 0.27 | 0.28 |

- Head + output norm on full's final hidden state: KL 0.0002 (whole packed model: 0.167).
- Index top-k agreement with full at index layers 2/8/14/20/24/28/32/36: packed
  0.97/0.96/0.93/0.86/0.83/0.84/0.84/0.85; null 0.98/0.98/0.97/0.92/0.89/0.90/0.90/0.91.

## Item 5: verified add-back (run c, 5090, in-run)

Arms: w0 = c2 + the 12 census tier-1 records; w0b = w0 + SET_B (24 records); w0a = w0 + SET_A
(47); w0ad = w0a - the 64 c3b drops (c3b exactly); w0ads = w0ad + 38 screen-2 records (84 added).

Calibration, held-out net recovery [90% CI]:

| arm | DSML | think-close |
|---|---|---|
| w0 | -0.42 [-2.87, +0.64] | +0.18 [-0.14, +0.46] |
| w0b | -0.28 [-2.12, +0.37] | +0.20 [-0.12, +0.44] |
| w0a | -0.43 [-2.63, +0.45] | +0.16 [-0.12, +0.34] |
| w0ad | +0.04 [-1.31, +0.62] | +0.03 [-0.36, +0.31] |
| w0ads | -0.20 [-1.62, +0.45] | +0.12 [-0.09, +0.52] |

gctxa (plain recovery vs packed; no in-run null for gctxa in run c): signs scatter across arms and
classes (answer-end EOS -0.10..-0.24; reasoning close -0.34..+0.45; content token 0 -0.23..-0.70;
spike think-close +0.12..+0.40). No arm recovers consistently.

Verdict: the record add-back sets (tier-1, SET_A, SET_B, screen 2) do not move the decision gap;
c3b's 64 drops cost nothing measurable. The greedy single-record search was not run: with ~87%
of the gap in the kept-expert codec, no pruned-record candidate can recover more than ~13%.

## Codec depth: band arms (run b2r, R9700 pair, calibration, in-run)

Arms = W0 + every kept record of one 10-layer band at source MXFP4. Run |packed|: DSML 0.101,
think-close 1.378.

| band | DSML | think-close |
|---|---|---|
| iqb0 L0-9 | +0.24 [-0.06, +0.48] | -0.09 [-2.43, +0.38] |
| iqb1 L10-19 | +0.49 [+0.11, +0.71] | +0.64 [+0.45, +1.16] |
| iqb2 L20-29 | -0.36 [-1.01, +0.50] | +0.06 [-0.80, +0.49] |
| iqb3 L30-39 | -0.03 [-1.01, +0.41] | +0.15 [-0.57, +0.42] |

Only L10-19 recovers with both intervals above zero (2,531 kept records, ~25 GB at source).
**Localisation (run b3r, R9700 pair, 4.6 h).** Panel: 22 calibration turn groups in served
replay mode, 458 probes. Arms: full, null, packed, iqb1-3, iqh1a (L10-14), iqh1b (L15-19), and
iql10..iql19.

This panel does not resolve the localisation:
- In served replay mode the calibration decisions are saturated. Full's mean log P is -0.012
  (DSML, n 432) and -0.014 (think-close, n 4). Mean |gap to full| is packed 0.009, null 0.004
  (DSML) and packed 0.050, null 0.005 (think-close).
- Held-out net recovery, clustered by conversation (9 held-out conversations, bootstrap over
  conversations), DSML:
  - iqb1 +0.89 [+0.31, +1.49], iqb2 +0.89 [+0.36, +1.67];
  - iqh1a +0.39 [-0.19, +0.75], iqh1b +0.89 [-0.48, +1.72];
  - single layers: iql15 +0.71 [+0.53, +1.83], iql17 +0.72 [+0.55, +1.53]; the rest span 0.
  These rest on a 0.005-nat window above the null floor.
- Think-close has 1 held-out probe (4 in total), so no interval is possible. EOS is forced (gap 0).

The strong L10-19 result above comes from the full-prefill panel (8k-capped sessions, where
decisions are not saturated). The served-mode turn groups are too confident to localise within
the band. The 50k incident (`DIAG-C3-PEAKLINK.md` section 5) is the informative served-mode
case.

At the 50k incident length (run a, gctxa; `DIAG-C3-PEAKLINK.md` section 5) the bands do not
reproduce this. L20-29 recovers think-close +0.72 and EOS stop +0.61, as much as L10-19 does
on think-close (+0.92), and L10-19 hurts content token 0.

Run a's 5090 leg repeats item 2 on gctxa. Held-out net recovery, prsrc / priq: think-close
+0.86 / +0.50, EOS stop +0.90 / +0.20, answer-end target +0.88 / +0.14. Pruning carries a larger
share of the reasoning-close gap there (0.44 of the signed gap) than on calibration.

## Pending

- Run b4r (prompt-phase arms): gated by the coordinator.
