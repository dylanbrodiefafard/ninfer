# 1214 DSpark picker priors

**Decision: keep the shared startup priors.** The 1214 picker did not find a provably optimal arm, but the code regression is already present at the same width. At C1, K3, K4 and K5 were nearly tied on 1214; its pooled K5 rate was only 1.5% above its observed mix and did not win both legs. The data support weaker code acceptance on the wider arms and higher settled round costs, not a checkpoint-specific startup prior as a fix. No production code or 1017 behavior changed.

## Evidence

Source: `out/tmp-1214s/gpu.ec8nh_qh/comparison.json` and the corresponding A1/A2/B1/B2 `cells.json` and `speculation.jsonl`, RTX 5090 + two R9700 helpers. A is 1017 prod-1217; B is 1214 cal1 with its native DSpark companion. Both ran static pair residency, replay prefill and request budgets of 2,048/768/512 output tokens at C1/C4/C12. These were served adaptive K0–5 runs with the plain sampled law (`p_less=false`, temperature 1), not randomized fixed-K runs.

For each panel, concurrency and K, sum `by_k.published` and `by_k.lane_rounds` across the two legs. The empirical yield per lane is their ratio (normally one root plus the accepted draft prefix, with publication limits included). The table reports `1000 × C × yield / mean settled ms`. The JSON comparison does not contain settled times for the speed legs: join each raw timing record by batch ID to the same wave's round members, require exactly C logged members, and exclude invalid timings, graph preparations, partial publications and extents shorter than K. `replay_ms` in this trace already includes drafting and settlement; do not add `draft_ms` or `settlement_ms`. Sum time once per round, not once per lane. The reconstructed unfiltered tallies agree exactly with `by_k`. A dash means there is no filtered full-C timing; do not substitute a ragged batch of another size. At C4/C12 the `by_k` numerator includes ragged rounds; the matched-population check below removes them.

### Estimated aggregate decode tokens/s by K (`mean ms / tokens/s`)

| Panel | Checkpoint | K0 | K1 | K2 | K3 | K4 | K5 |
|---|---|---:|---:|---:|---:|---:|---:|
| Code C1 | 1017 | 7.70 / 130 | 10.30 / 155 | 11.11 / 210 | 11.93 / 200 | 12.57 / 227 | 13.27 / 237 |
| Code C1 | 1214 | 7.86 / 127 | 10.50 / 136 | 11.46 / 227 | 12.20 / 203 | 13.16 / 202 | 14.01 / 206 |
| Code C4 | 1017 | — | — | 19.97 / 478 | 21.19 / 499 | 25.88 / 504 | 28.52 / 473 |
| Code C4 | 1214 | 10.61 / 377 | 15.81 / 453 | 20.39 / 429 | 23.09 / 439 | 26.56 / 399 | 31.42 / 382 |
| Code C12 | 1017 | — | 30.72 / 705 | 36.21 / 769 | 41.30 / 803 | 50.26 / 668 | — |
| Code C12 | 1214 | — | 31.62 / 654 | 38.90 / 689 | 49.64 / 622 | — | — |
| Prose C1 | 1017 | 9.31 / 107 | 10.39 / 165 | 12.33 / 193 | 12.43 / 185 | 13.24 / 186 | 13.93 / 190 |
| Prose C1 | 1214 | 7.74 / 129 | 10.39 / 151 | 11.65 / 217 | 12.54 / 187 | 13.45 / 192 | 14.33 / 198 |
| Prose C4 | 1017 | — | 16.07 / 388 | 20.91 / 441 | 22.32 / 469 | 26.07 / 415 | 29.18 / 303 |
| Prose C4 | 1214 | — | — | 22.10 / 371 | 25.18 / 432 | 29.44 / 383 | 32.61 / 317 |
| Prose C12 | 1017 | — | 31.85 / 644 | 37.16 / 742 | 45.83 / 714 | — | — |
| Prose C12 | 1214 | — | 34.12 / 581 | 42.43 / 659 | 52.65 / 604 | 62.25 / 545 | — |

### 1214 choices vs. matched-population rates

Selected counts use only the `selected` role at full C, excluding deliberate probes. Rates below use published tokens and times from **the same** filtered full-C rounds. Each rate is followed by its round count; large estimates on thin cells are not evidence to force that arm.

| Panel | Selected counts K0–K5 | K0 | K1 | K2 | K3 | K4 | K5 |
|---|---|---:|---:|---:|---:|---:|---:|
| Code C1 | 2, 2, 1, 518, 336, 629 | 127 (2) | 95 (2) | 262 (2) | 202 (479) | 197 (275) | 206 (594) |
| Code C4 | 1, 37, 207, 371, 0, 0 | 377 (2) | 456 (39) | 429 (208) | 439 (372) | 464 (3) | 255 (1) |
| Code C12 | 0, 0, 433, 0, 0, 0 | — | 648 (2) | 689 (431) | 725 (1) | — | — |
| Prose C1 | 1, 2, 13, 913, 457, 217 | 129 (1) | 144 (6) | 217 (21) | 187 (920) | 192 (475) | 198 (226) |
| Prose C4 | 0, 0, 7, 467, 4, 0 | — | — | 362 (8) | 439 (466) | 367 (5) | 276 (3) |
| Prose C12 | 0, 0, 375, 0, 0, 0 | — | 586 (3) | 661 (373) | 620 (3) | 594 (1) | — |

- **Code C1:** A favored K5/K4; B selected K3 much more often, but that choice is competitive on B. On B1, K5 was slower than K3 (195 vs 197 tok/s) and K4 led (206); on B2, K5 led (226 vs 209 for K3 and 189 for K4). Pooling gives 206 tok/s at K5 vs 203 for B's observed mix, not enough to explain the served 13–14% gap. At the *same* K5, matched yield fell from 3.141 to 2.884 published tokens/round and time rose from 13.27 to 14.01 ms, yielding 237 → 206 tok/s (0.87×). K4 fell by about the same proportion. The `by_k` accepted/drafted fraction fell from 42.9% to 37.8% at K5 and from 46.2% to 41.4% at K4. K3 on B did not have weaker yield than K3 on A; the acceptance deficit is not uniform across widths. As a sensitivity check, keeping graph-preparation rounds lowers B's mix to 195 tok/s versus A's 229 (171 vs 4 rounds logged a preparation, mostly on B2). B's best commonly sampled arm remains K5 at 201 tok/s with those costs included.
- **Code C4:** K3 dominated B1. B2 tried shorter arms heavily: K2 was its most-used but measured 429 tok/s versus 463 for K3 and 456 for K1 on that leg. That leaves possible local selection headroom, not a reproducible better startup arm: B1 had no clean full-C K1/K2 observation. Holding K3 fixed descriptively, B was already 439 vs A's 498 tok/s (0.88×), with both reduced yield and higher time.
- **Code C12:** Both legs on B chose K2 at full C, as did most rounds on A. B's K2 lost at the same width (689 vs 769 tok/s, 0.90×), combining lower yield and higher time. K3's apparently higher matched value on B is one round. The full-C decode ratios at C4/C12 are not wall-time ratios, which also include prefill, compacted tails and host overhead.
- **Prose:** K3 at C4 and K2 at C12 are consistent with the measured alternatives. At C1, K5 beat K3 on both B legs by about 5–6%, and K2 is worth measuring against both; the latter has only 21 clean rounds on adaptively selected contexts. Even with heavier K3 use, B's observed filtered C1 mix was 191 vs A's 187 tok/s. This is a candidate for fixed-K follow-up, not evidence that the code slowdown is caused by the priors.

## Why not change the seeds?

Both checkpoints start code C1 at K5. On B, each of K3/K4/K5 already had a filtered timing sample by round 6 on B1 and round 14 on B2; 245 of B's 518 selected K3 rounds came in the last half of generation. The timing seed is a fallback, not blended into fresh measurements. The large difference in K3 counts is mostly exploitation, not probe allocation (only 37 non-selected rounds of 1,525 on B). The hop seed can still influence predictions, but the selected-arm acceptance means are conditioned on the picker, current context and generated trajectory. They cannot stand in for the existing seed's pooled conditional hazards. The filtered uniform probes on B supply only 128/67/40/22/5 reached hops across the five positions and all six cells, at one sampling law. Timings are likewise missing for many `(C,K)` cells. A checkpoint-specific retune from this evidence would conflate selection effects and sparse, workload-specific observations with startup behavior. The best observed arm rate is not an upper bound or a prediction for forcing that arm on other rounds. A fixed-arm or randomized served sweep by checkpoint is needed to estimate those counterfactual rates and, if justified, qualify replacement priors.

## Verification

The full Release CUDA/HIP build passed in `ninfer-builder-dual-gpu`, using `/build/deepseek-1214-prod-k` with the production build's configuration (`-j 4`, nice 19). The shared `/build/deepseek-1214-prod` was not rebuilt. The adaptive-draft, DeepSeek DSpark policy, p-less calibration and speculation-log CPU tests passed. GPU visibility was disabled and no new GPU workloads were run.
