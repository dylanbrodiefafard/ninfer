# S30 pair gate: prose-C1 regression

## Findings

The December 16 ABBA on the RTX 5090 and two R9700s used the served-ranked static map,
plain T=1/top-p=1, replay prefill and 2,970,000 KV tokens. Both prose-C1 comparisons failed:
settled B/A **0.717 / 0.713**, wall B/A **0.729 / 0.724**. All four requests published their
2,048-token budget, including the prefill root. The five candidate Engine cases passed.

| Prose-C1 | Rounds at K0/1/2/3/4/5 | Published per round | K5 mean settled ms | K5 published per round |
| --- | --- | ---: | ---: | ---: |
| A1 | 1 / 0 / 0 / 0 / 1 / 777 | 2.628 | 13.64 | 2.628 |
| B1 | 0 / 5 / 141 / 119 / 457 / 63 | 2.608 | 19.85 | 4.000 |
| B2 | 1 / 4 / 66 / 33 / 12 / 645 | 2.690 | 19.69 | 2.794 |
| A2 | 1 / 0 / 0 / 0 / 1 / 777 | 2.628 | 13.62 | 2.628 |

B1 mostly chose K4; B2 mostly chose K5 and had a higher overall yield than A. At K5 the
first-hop acceptance was 69% in both controls and 86%/72% in B1/B2; the K5 yield in B1 is
conditional on the small, selected set of rounds, not a counterfactual estimate for fixed K5.
Neither low draft acceptance nor short widths account for the repeatable loss. In B2 the
first 77 rounds were near the control's K5 latency (13.5 ms warm median). Round 78 was a K4
**timing probe** at 73.4 ms. The next K5 took 24.9 ms, and K5 stayed near 20 ms even in
runs of 79–99 consecutive K5 rounds. B1 was already slow when the prose cell started.
Code-C1 shows the same two regimes: K5 averaged 13.59 ms in B1 and 20.37 ms in B2, with
3.09 and 3.08 published tokens per K5 round, respectively. Both controls averaged 13.25 ms.

The old telemetry records settled time, not draft, verify and settlement separately. It also
omits the policy role and graph preparation count. The roles can be reconstructed here from
the decision counter and hash, counting rounds with a funded draft cap (the logged budgets
and published counts reconstruct the cap; every uniform probe draw matched the observed K).
B1 prose-C1 ran 12 uniform and 8 adjacent timing probes (368 ms combined, 2.5% of its
settled time); B2 ran 12 of each (521 ms, 3.5%). Excluding all of those rounds leaves
138.8 tok/s in **both** legs, still about 28% below A. A probe can therefore matter by
changing the execution state it leaves behind, not by its direct time alone.

## Fix and confidence

The leading code-level explanation for the persistent same-K slowdown is speculative graph
cache thrashing under the device free-memory floor. Each DSpark shape runs a draft graph and
then a distinct verification graph. Preparing either graph could evict the other via the
speculative LRU. Below the best-effort floor, the resulting miss on the other half could
repeat on every round, even with no K switches. A probe introducing a cold shape can trigger
this path; K0 does not need the pair. The picker correctly rejects graph preparation samples
for steady-time learning, but cannot learn away a preparation cost it incurs at the same arm.
**The historical log establishes a persistent same-K cost, not which phase incurred it or how
many graphs were recaptured.** The cache defect is present in the code; attributing the entire
6 ms/round penalty to it requires the rerun's phase and preparation telemetry.

Keep the current shape's two graph executables protected from one another during floor-driven
eviction. Other speculative graphs remain eligible; actual allocation failure can still evict
the companion as a last resort. Preserve the settlement objective and the unbiased uniform
hazard probes. From K0, skip adjacent timing-only probes of a measured width whose perfect
acceptance cannot beat measured K0, and allow them again after its timing expires. This
addresses avoidable exploration of the 43 ms K1 vs. 19.5 ms K0 regime seen at code-C16; it
does not assume that every K1 round there was a probe. Code-C16's B1/B2 settled ratios were
0.9901/0.9518; the latter narrowly missed the scorer's 1/1.05 floor. Prose-C16 passed.

The candidate timing record now exposes the draft phase through readback, settlement, graph
preparation count, and selected/pool/timing role. On the rerun, check both the prose-C1
settled and wall ratios and whether K5 stays in its warm regime after a K change. If same-K
latency is still elevated without preparations, use the phase split to locate it rather than
retuning the hazard model against this trace.

## Rerun decision

Seven of ten cells failed comparability solely because **B's within-arm settled rate** drifted
more than 10% between forward and reverse order; five of those also failed the wall drift check.
B settled drift was 13–49% on those cells, while A's was at most 2.4% across the gate. All
legs were representative (at least 170 full-C rounds, at least 78% full-C decode coverage,
no recovery or short completions), and paired output counts matched exactly. Treating this as
random measurement error or relaxing the 10% rule would hide order-sensitive behavior.
Longer cells would not provide an independent observation or repair a persistent slow regime.

Keep the same lengths and thresholds. The offline scorer reports the exact reasons, and
separates comparable regressions from inconclusive cells. Replaying the original four legs
from disk reproduced all prior ratios and decisions. The operator-only runner now has a
60-minute outer deadline (30 minutes Engine, four 7-minute legs, one minute comparison,
with the existing cleanup deadlines). The previous Engine suite took 19.5 minutes and
measured cell work took 137–146 seconds per leg, plus roughly 25 seconds of model startup;
the tighter caps leave margin without skipping cases. A timeout or an inconclusive cell
still blocks deployment.

## CPU verification

Rebuilt `/build/deepseek-s30` in `ninfer-builder-dual-gpu` (HIP-enabled Release,
`sm_120a`/`gfx1201`, all GPU visibility empty, `nice -n 19`, `-j 4`). All 29 non-listening
CPU-labelled tests passed, including the four DeepSeek frontend/executor tests with the gate's
local artifact. The focused serve-option parser test, changed-line clang-tidy, and offline
scorer replay also passed. No GPU, HTTP listener, inference server, or live gate was run for
this diagnosis.
