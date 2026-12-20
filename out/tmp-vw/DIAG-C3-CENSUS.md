# C3 dominant-route census of the c2 keep (review item 4, 2026-12-19)

This report has numbers, layer and expert IDs, and class names only. It was computed on the CPU
(GPU visibility variables empty, `nice -n 19`) with no tracked edits.

- Script: `/tmp/claude-1000/s/926272966620/scratchpad/c3tests/census.py`.
- Private outputs: `~/ai/deepseek-1214-calib/private/c3-tests-20261219-173141/` (mode 0700):
  `census-full.json` (per-layer, per-class tables) and `census*.log`.
- Machine-readable flagged list: `out/tmp-vw/c3-census-flagged.json`. It holds the flagged
  records with tier, per-class maximum share, dominated rows (all and distinct), class rate and
  byte cost, plus the pooled tails and the reproduction check.

## Which route rows exist

- **The step-1 collection and the sealed `max-profile-max-1214-protected-02` collection hold no
  route rows.** `calibrate_1214_max.py` publishes only `imatrix-llama-collector.gguf`,
  `support.json` (per-kept-expert route counts) and a receipt. It also routes through the
  restricted c2 router, so it never sees a pruned expert.
- **The only full-model routing rows are the three sealed turn-control sweeps**
  (`private/turnctl-fit/sweep-0{1,2,3}`). They hold 466,672 + 481,962 + 398,980 = 1,347,614
  calibration replay rows (975,801 distinct), with these arrays for all 40 layers:
  - `dense_ids`: full-model top-6 source IDs;
  - `row_abs`: the gated row maximum of each route's output;
  - `intrinsic_row_abs`: the ungated row maximum.

  These are the "about 1.35 M rows" in the review.
- **Gate weights.** Exact gates exist only for 1,719 sampled rows (`routes.npz`). For every row,
  the gate is estimated as gated maximum / ungated maximum, because the gate scales the SwiGLU
  output before the FP8 activation rounding. Shares are then normalized per row.
  - The estimate was checked against the exact gates on the sampled rows. Route IDs match on
    100% of rows at every layer.
  - The share error is at most 0.013 at p99 on every layer (worst single error 0.032, at L39).
  - A verdict of "more than 0.5" is therefore reliable except within about ±0.03 of the
    threshold.
- **Keep.** `step1/keep.json`: an expert is pruned if absent there, native if listed in
  `step1/native.json`, otherwise IQ.

## Token classes

Classes are assigned by the input token at the row. Rows can carry several labels (a delimiter
can also be post-think-close content); `ordinary` means none of the others.

| Class | Rows | Distinct rows | Definition |
|---|---:|---:|---|
| bos | 99 | 1 | token 0 |
| control | 5,309 | 4,615 | any added tokenizer token except BOS. Template tokens (User, Assistant, think, DSML) are added tokens but are not flagged `special`, so `special` alone would miss them |
| post_think_close | 121,885 | 75,501 | non-control rows after a think-close, up to the next added token |
| delimiter | 402,522 | 289,177 | non-control tokens whose text contains a newline or is only whitespace and punctuation |
| ordinary | 868,701 | 637,864 | none of the above |
| decision_row (supplementary) | 4,203 | 3,730 | the next token is EOS (266), think-close (479) or the DSML opener (3,458) |

Control subclasses with at least 10 rows:

| Input token | Rows |
|---|---:|
| EOS (1) | 207 |
| System (128799) | 99 |
| User (128803) | 306 |
| Assistant (128804) | 281 |
| think-open (128821) | 479 |
| think-close (128822) | 479 |
| DSML (128825) | 3,458 |

The class-size rule counts all rows. Every session starts with the same BOS computation, so BOS
has 99 rows but only 1 distinct row. Deduplicating rows would have hidden all three missed
first-token experts.

## Reproduction of the three missed first-token experts

| Record | BOS share (exact gate from `DIAG-C2-BOS14.md`) | BOS rows above one half | Other classes |
|---|---:|---:|---|
| 14:199 | 0.828 (1.242 / 1.5 = 0.828) | 99 / 99 | maximum 0.24 elsewhere |
| 16:3 | 0.906 | 99 / 99 | also System 99/99 (0.53), delimiter 308 rows, ordinary 538 rows (62 distinct) |
| 18:350 | 0.838 | 99 / 99 | maximum 0.34 elsewhere |

**All three are reproduced.** Run on the c2 keep before packing, this census would have flagged
them.

## Criterion result

Criterion: a pruned expert holds more than half of a row's gate mass in any class with at least
10 rows.

**Literal result: 645 records fail, 12.1 GB at 18.8 MB each.**

The literal rule is met by a single dominated row. In the large classes (up to 35 M row-layers)
that happens by chance at deep layers, so the list is tiered by recurrence:

| Tier | Rule | Records | Native MXFP4 cost |
|---|---|---:|---:|
| 1 | dominates at least 10 rows of BOS, a control token or a decision class | **12** | 226 MB (169 MB beyond the three already in c3) |
| 2 | dominates at least 10 distinct rows of another class | 223 | 4.19 GB |
| 3 | literal rule only (fewer than 10 dominated distinct rows) | 410 | 7.71 GB |

### Tier 1 (rows where the record holds more than half the gate mass)

| Record | Maximum share | Class and dominated rows | Note |
|---|---:|---|---|
| 0:16 | 0.58 | EOS input 207 / 207 | |
| 11:335 | 0.56 | EOS input 197 / 207 | |
| 14:199 | 0.83 | BOS 99 / 99 | in c3 |
| 16:3 | 0.91 | BOS 99, System 99, delimiter 308, ordinary 538 | in c3 |
| 16:375 | 0.53 | EOS input 51 / 207 | |
| 18:315 | 0.54 | think-open input 11 / 479 | |
| 18:350 | 0.84 | BOS 99 / 99 | in c3 |
| 19:316 | 0.62 | think-open input 49 / 479; ordinary 202 | |
| 21:43 | 0.57 | EOS input 10 / 207 | |
| 23:315 | 0.74 | EOS input 132 / 207 | |
| 23:319 | 0.86 | rows predicting DSML 203 / 3,458 (115 distinct); delimiter 571 | a decision-row route |
| 26:31 | 0.90 | EOS input 207 / 207 | |

Two structural findings that the screens did not report:

- **The row after an end-of-turn (input EOS) is the worst-covered class in the model.**
  - Its mean displaced gate mass is 0.40, against 0.03–0.05 for content.
  - Its median is 0.40, and it reaches 0.98 at p99.
  - Five pruned records each dominate it at one layer: 0:16 and 26:31 on every such row,
    11:335 on 197 of 207, 23:315 on 132, and 16:375 on 51.
  - These rows are written once per earlier assistant turn into the KV history of every later
    turn. The rendered 50k incident prompt has 36 EOS tokens.
- **23:319** is the only pruned record that dominates a decision class: 203 rows whose next
  token is the DSML opener.

No pruned expert dominates 10 or more rows whose next token is EOS or think-close. At those rows,
the largest total displaced mass is 0.51 (EOS) and 0.73 (think-close).

### Tier 2 shape

- Most of tier 2 sits at L27–39 (177 of 223 records), where routing is most peaked.
- Its maximum class rate is small: median 5e-5 of class rows, highest 0.16%.
- Its heaviest records by dominated distinct rows in one class are:
  - ordinary: 39:301 (494), 39:28 (222), 39:115 (216), 32:112 (177), 39:100 (173);
  - delimiter: 23:0 (157);
  - post-think-close: 19:313 (108), 39:94 (104), 39:377 (103).
- Whether any of these matters is a question for the behavioural metric (review items 1–2 and
  5), not for this census.

## Displaced gate mass (pooled over layers, per row-layer)

Displaced mass is the share of a row's gate mass that c2 prunes. "IQ mean" is the mean share
that lands on IQ records.

| Class | Row-layers | Mean | p50 | p90 | p99 | **p99.9** | Maximum | IQ mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bos | 3,960 | 0.207 | 0.089 | 0.556 | 1.000 | **1.000** | 1.000 | 0.357 |
| control | 212,360 | 0.054 | 0 | 0.153 | 0.706 | **0.969** | 1.000 | 0.909 |
| post_think_close | 4,875,400 | 0.046 | 0 | 0.152 | 0.376 | **0.592** | 1.000 | 0.943 |
| delimiter | 16,100,880 | 0.034 | 0 | 0.137 | 0.328 | **0.569** | 1.000 | 0.952 |
| ordinary | 34,748,040 | 0.043 | 0 | 0.149 | 0.379 | **0.617** | 1.000 | 0.945 |
| decision_row | 168,120 | 0.036 | 0 | 0.138 | 0.353 | **0.663** | 1.000 | 0.946 |
| → next token EOS | 10,640 | 0.011 | 0 | 0 | 0.178 | **0.369** | 0.511 | 0.912 |
| → next token think-close | 19,160 | 0.053 | 0 | 0.169 | 0.491 | **0.661** | 0.726 | 0.908 |
| → next token DSML | 138,320 | 0.036 | 0 | 0.139 | 0.342 | **0.671** | 1.000 | 0.953 |
| control: EOS input | 8,280 | **0.404** | 0.402 | 0.877 | 0.980 | 1.000 | 1.000 | 0.565 |
| control: System | 3,960 | 0.266 | 0.220 | 0.519 | 0.938 | 0.939 | 0.942 | 0.664 |
| control: User | 12,240 | 0.076 | 0 | 0.271 | 0.511 | 0.671 | 0.692 | 0.847 |
| control: think-open | 19,160 | 0.053 | 0 | 0.165 | 0.628 | 0.744 | 0.785 | 0.859 |
| control: think-close | 19,160 | 0.027 | 0 | 0.108 | 0.355 | 0.532 | 0.594 | 0.839 |
| control: Assistant | 11,240 | 0.030 | 0 | 0.126 | 0.296 | 0.393 | 0.504 | 0.917 |

Per-layer tables per class are in `census-full.json`.

## Recommendation for candidate 3

- **Protect the 9 new tier-1 records** (169 MB): 0:16, 11:335, 16:375, 18:315, 19:316, 21:43,
  23:315, 23:319 and 26:31. Together with 14:199, 16:3 and 18:350 (already planned) the total is
  226 MB.
  - Each is a clean structural hole of the same kind as the BOS three.
  - Five of them cover the post-EOS row, which carries 40% displaced gate mass on average.
  - Whether these holes move the leak is not shown here. That is test B.
- **Do not protect tiers 2–3 on this census alone.** They are rare dominance at deep layers
  (rates of 1e-5 to 1e-3) and cost 4–12 GB. Rank them with the behavioural attribution
  (review item 5), not with gate mass.
- Re-run this census on the candidate-3 keep before the freeze: about 5 CPU minutes over the
  existing sweeps.

## Limitations

- **Coverage.** The sweeps replay calibration sessions only up to each session's last
  turn-control neighbourhood (99 sessions). They contain few long-context positions.
- **No coverage of the incident trajectories.** They are the compressed build's continuations,
  which the full model never generates.
- **Gate estimate.** Shares are estimated, with the error stated above.
  - The BOS three (0.83–0.91), 26:31 (0.90), 23:319 (0.86) and 23:315 (0.74) are clear of the
    threshold.
  - 0:16 (0.58), 19:316 (0.62), 21:43 (0.57), 11:335 (0.56), 18:315 (0.54) and 16:375 (0.53)
    are not: their maximum share lies within 0.03–0.08 of 0.5. They are dominant routes, but not
    certainly above one half.
- **Dominance is not damage.** A 0.55 share with five substitutes that agree can be harmless,
  and a 0.3 share on a unique direction can matter. The census is a cheap detector, not a
  verdict.
