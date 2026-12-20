# DIAG-C3-PEAKLINK: is the c2 decision gap carried by the position-0 activation peak?

Scope: task B for candidate 3 (DeepSeek-V4.1-Flash 1214, c2 = `runs/max-max-1214-protected-02`,
decomp profile). The census (`DIAG-C3-CENSUS.md`) found that packing damage concentrates on the
first-token (BOS) activation peak. This note tests whether that peak links to the decision gap.
Numbers, layer IDs and class names only; per-probe data stays in the private directory
`c3-tests-20261219-173141/`. Method, panel and metric are as in `DIAG-C3-METRIC.md`. All
comparisons are within one run.

Run a, 5090 leg: gctxa (the about 50k-token incident prompt plus 15 decomp continuations, full
prefill; 186 probes). Arms: full, null, packed, prsrc, priq, pos0, add3. The run took 55 min.

## 1. Position-0 patch test

`pos0` is packed, but after every layer its row 0 (residual and hyper-connection state) is
replaced with full's row 0. Every later row of pos0 therefore sees an exact first-token peak.

Held-out net recovery [90% CI over contexts], gctxa:

| class / token | n | packed abs gap | null | pos0 | add3 | prsrc | priq |
|---|---|---|---|---|---|---|---|
| think_close / target | 15 | 0.380 | 0.111 | +0.06 [-0.25, +0.32] | -0.01 [-0.33, +0.22] | +0.86 [+0.72, +0.98] | +0.50 [+0.29, +0.73] |
| eos stop / target | 12 | 0.145 | 0.003 | +0.04 [-0.15, +0.12] | -0.04 [-0.12, +0.02] | +0.90 [+0.75, +0.96] | +0.20 [+0.08, +0.40] |
| answer end / target | 96 | 0.373 | 0.080 | +0.07 [+0.02, +0.12] | +0.01 [-0.08, +0.06] | +0.88 [+0.74, +0.95] | +0.14 [+0.03, +0.21] |
| answer end / think-close | 96 | 1.690 | 0.615 | +0.10 [-0.04, +0.22] | +0.04 [-0.11, +0.18] | +0.69 [+0.52, +0.82] | +0.16 [+0.01, +0.30] |
| content token 0 / think-close | 15 | 1.843 | 0.220 | +0.08 [-0.08, +0.24] | +0.13 [-0.02, +0.31] | +0.83 [+0.64, +0.98] | +0.33 [+0.16, +0.59] |
| leak window / think-close | 45 | 0.680 | 0.217 | +0.12 (all, 1 held-out seq) | +0.09 | +0.57 | -0.05 |
| leak window / EOS | 45 | 0.869 | 0.252 | +0.02 | +0.01 | +0.82 | -0.10 |

Notes:
- The leak spike positions themselves (n = 3) are too few for an interval. Plain recovery there
  scatters: pos0 -0.32..+0.35, add3 -0.04..+0.39.
- The leak-window rows have one held-out sequence, so their intervals are degenerate.
- The content-token-0 EOS rows (n 15) have a null floor close to packed (0.233 vs 0.389), so their
  intervals are unbounded and are not reported.

**Verdict.** An exact first-token peak recovers at most ~0.1 of the gap. The best case is the
answer-end target, at +0.07 [+0.02, +0.12]. Adding the three BOS-peak experts back at source
(add3) recovers ~0. Source-precision experts (prsrc) recover 0.6-0.9 in the same run. The
first-token peak is not the carrier of the decision gap.

## 2. Row-0 / sink attention at the decision positions

Attention mass per probe, averaged over heads and layers. Each cell is full | packed | packed - full.

| class | field | L0-19 | L20-39 |
|---|---|---|---|
| think_close | sink | 0.0100 / 0.0099 / -0.0001 | 0.0010 / 0.0010 / -0.0000 |
| think_close | row 0 | 0.0267 / 0.0268 / +0.0001 | 0.0031 / 0.0023 / -0.0008 |
| think_close | compressed | 0.389 / 0.389 / +0.000 | 0.518 / 0.516 / -0.001 |
| eos stop | row 0 | 0.0314 / 0.0309 / -0.0005 | 0.0037 / 0.0027 / -0.0010 |
| answer end | row 0 | 0.0412 / 0.0410 / -0.0002 | 0.0045 / 0.0034 / -0.0011 |
| leak window | row 0 | 0.0413 / 0.0414 / +0.0001 | 0.0041 / 0.0030 / -0.0010 |

- Row 0 receives 3-4% of attention in the encoder and ~0.4% in the decoder. Packing lowers the
  decoder share by ~25% relative (about -0.001 absolute) in every class. It changes the sink
  column by under 0.0002.
- Spearman correlation over the 186 probes, between |packed - full| log P(target) and the decoder
  change in attention mass: row 0 -0.01 (signed) / +0.01 (absolute); sink -0.08 / -0.08;
  compressed rows -0.04 / -0.18. The per-probe gap does not follow the row-0 or sink attention
  change.
- In the index top-k, row 0 is selected at every index layer, for every probe and every arm.

## 3. Index (long-context row selection) overlap with full, gctxa

Mean fraction of full's selected rows that each arm also selects, at the index layers.

| layer | null | packed | prsrc | priq | pos0 | add3 |
|---|---|---|---|---|---|---|
| L02 | 0.926 | 0.870 | 0.923 | 0.873 | 0.870 | 0.870 |
| L08 | 0.920 | 0.853 | 0.910 | 0.856 | 0.852 | 0.853 |
| L14 | 0.892 | 0.810 | 0.872 | 0.814 | 0.812 | 0.811 |
| L20 | 0.861 | 0.740 | 0.829 | 0.751 | 0.742 | 0.741 |
| L24 | 0.765 | 0.587 | 0.714 | 0.599 | 0.594 | 0.593 |
| L28 | 0.860 | 0.728 | 0.822 | 0.734 | 0.734 | 0.727 |
| L32 | 0.869 | 0.749 | 0.841 | 0.754 | 0.748 | 0.748 |
| L36 | 0.873 | 0.755 | 0.841 | 0.760 | 0.756 | 0.754 |

- At 50k context, packing loses 6-18 points of top-k overlap beyond the null floor; the worst
  layer is L24 (0.587 vs null 0.765).
- prsrc closes most of that loss; pos0 and add3 leave it unchanged.
- The loss tracks the codec on kept experts, not the first-token peak.

## 4. Gap decomposition on gctxa (same run)

The share of the mean signed gap at each step (full -> prsrc -> priq -> packed):
- think_close: 0.44 / 0.35 / 0.21;
- eos stop: 0.16 / 0.82 / 0.02;
- answer end target: 0.07 / 0.96 / -0.03.

Kept-expert IQ codec (prsrc -> priq) is the dominant step, as on the calibration panel
(`DIAG-C3-METRIC.md` item 2). Pruning (full -> prsrc) adds a larger share on the
reasoning-close probes at 50k context than in calibration.

## 5. Codec bands at 50k context (run a, R9700 legs, gctxa)

Arms: W0 + every kept record of one 10-layer band at source MXFP4. The two legs ran on separate
R9700s, with full and packed recomputed in each leg.

**Cross-device acceptance** against the 5090 leg, same probes:
- full log P(target): mean |d| 0.092 / 0.101, median 0.031 / 0.033, p90 0.26 / 0.31.
- Packed-full gap drift on decision targets: 0.140 / 0.132. This is inside the 0.13-0.18 range,
  and no class shows a signed offset on targets.
- Not accepted: secondary think-close and EOS log-probs in the leak window, which drift
  systematically on both cards (+0.34..+0.40 and +0.17..+0.21 nats, with intervals above 0).
  Those rows are excluded below.
- The null floor is the 5090 leg's per-probe null gap, moved onto each leg's full.

Held-out net recovery [90% CI]:

| class / token | iqb0 L0-9 | iqb1 L10-19 | iqb2 L20-29 | iqb3 L30-39 |
|---|---|---|---|---|
| think_close / target (n 15) | -0.73 [-1.89, -0.10] | +0.92 [+0.69, +1.34] | +0.72 [+0.40, +1.19] | +0.33 [+0.04, +0.56] |
| eos stop / target (n 12) | +0.32 [+0.23, +0.43] | -0.07 [-0.40, +0.16] | +0.61 [+0.53, +0.71] | +0.22 [-0.48, +0.43] |
| answer end / target (n 96) | +0.23 [+0.06, +0.37] | +0.05 [-0.27, +0.34] | +0.25 [+0.11, +0.42] | -0.00 [-0.12, +0.14] |
| content token 0 / think-close (n 15) | +0.25 [+0.11, +0.47] | -1.12 [-2.57, -0.48] | +0.53 [+0.38, +0.77] | +0.31 [+0.20, +0.39] |
| answer end / think-close (n 96) | +0.20 [+0.04, +0.32] | +0.20 [+0.05, +0.37] | +0.18 [+0.09, +0.31] | +0.18 [+0.01, +0.33] |

- At 50k context the codec damage is spread across bands. L10-19 carries the reasoning close
  (+0.92) but hurts content token 0. The decoder band L20-29 recovers the most overall: think-close
  +0.72, EOS stop +0.61, content token 0 +0.53.
- On calibration (8k cap) only L10-19 recovered. A single-band fix that holds at short context
  therefore need not hold at incident length.
- n is small (12-15 probes from 15 continuations of one prompt); treat as direction, not size.

## Conclusion

The first-token activation peak is real (census), but it is not what links packing damage to the
decision gap:
- patching it exactly recovers <= 0.1;
- row-0 and sink attention barely move, and their change does not correlate with the per-probe gap;
- index top-k always keeps row 0.

The gap follows the kept-expert codec. On calibration it localises to the encoder band L10-19
(`DIAG-C3-METRIC.md`). At the 50k incident length it is spread over L0-29, with L20-29 as large as
L10-19.
