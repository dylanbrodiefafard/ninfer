# Trace-driven chain controller simulator

Runs the real shared chain controller (`src/runtime/generation/adaptive_chain.h`, or a candidate
copy found earlier on the include path) closed-loop against worlds built from traced campaign
logs, so a controller change can be judged against every fixed width, a hindsight oracle and the
live measurements without the GPU. A panel of 44 campaign points with every forced width and 8
replicates runs in about one second.

| File | Role |
|---|---|
| `extract.py` | traced campaign directory → one world file per (target, workload, law, block, C) |
| `sim.cpp` | single-point simulator: controller vs every forced width, hindsight oracle, role/arm shares and loss by role, against the live point |
| `summarize.py` | aggregates `sim.cpp` output over blocks, with forced-rate prediction error per width |
| `pool.py` | content tape pool (per-request Kmax tapes by content kind) for `stream.cpp` |
| `stream.cpp` | heterogeneous request streams with replacement and drain: controller vs fixed widths vs a per-C table that knows the mix |
| `streams.sh` | the qwen4-35b-a3b stream panel |
| `log_checks.py` | checks of each modelling assumption on chain logs |
| `chain_sim.h` | world loading, coupled acceptance and the timing model shared by both simulators |

A world needs a traced campaign point with the controller run (`new`) and every forced width
`k0..kmax`, laid out as
`<target>/<workload>/<law>/b<block>/<variant>_c<C>/{points/*.json,server/*.chain.jsonl}`
(a `serve_concurrency` report and the server's `--speculation-log` chain log).

## Build and run (ninfer-builder, repository at /src)

    python3 -I extract.py CAMPAIGN DATA
    g++ -O3 -std=c++20 [-ICANDIDATE] -I/src/src -I/src/include sim.cpp -o /tmp/chain_sim
    /tmp/chain_sim --reps 8 DATA/*.txt > out.txt && python3 -I summarize.py out.txt
    python3 -I pool.py DATA/pool_35b.txt --kind 'code=…/code_k7/c*/speculation.jsonl' \
        --kind 'prose=…/prose_k7/c*/speculation.jsonl' \
        --kind 'reason=DATA/qwen4_35b_a3b_reason_p-less_c*_b[012].txt'
    sh streams.sh CANDIDATE DATA            # CANDIDATE=/src/src for production

`CANDIDATE` is a directory holding `runtime/generation/adaptive_chain.h`. `sim.cpp` options:
`--content coupled|fresh|position` (default coupled); `--rho`, `--elasticity` and `--own
white|tape` shape the timing model (defaults: the calibrated fit below); `--switch` adds a
first-round cost to a width change; `--trace DIR` writes the controller's rounds as one chain log
per world and replicate, which `log_checks.py` and the live-log analyses read (each round also
carries `level_seconds`, every width's expected round time at that round's shared level, so prices
can be compared with the truth); `--predict` prints the controller's
predicted yield and panel price per width against the forced runs. Loss against F is charged per
round at F's cost for the same round index, so rounds taken in slow phases are not blamed for
the level.

## Model

Each component was checked on the 2026-12 campaign logs with `log_checks.py`.

| Component | Model | Evidence |
|---|---|---|
| Acceptance history | none: a round's acceptance does not depend on the preceding widths | `history`: first rounds of timer-driven blocks match steady rounds (35B C1 .768/.770, C12 .780/.777) |
| Acceptance by width | per-hop conditionals depend on the executed width; latent uniforms per (request, round, hop) couple every width and policy | forced runs: 35B hop 1 .807 at K1 vs .755 at K7 (C4); Nano .664 vs .646 |
| Content | Kmax tapes by round index; width ratios from the point's other blocks (out of sample) | forced rates predicted within about 1% per width on both targets; a common +0.5 to 2.5% timing offset, K0 included, cancels in ratios |
| Round time | log t_k = log p_k + a_k z(i) + o_k w_k(i): forced mean price, one shared level z (K0's forced residual tape) with amplitude a_k = s_0 (s_k / s_0)^0.65, and white own noise o_k = sqrt(s_k² − a_k²) (s_k: width k's forced log spread) | below |
| Switch cost | optional first-round cost (`--switch`) | `switchback`: +5 to 7.5% on Nano C8/C12, 0 on 35B; no lasting warm-up (`recovery`) |

Round-time evidence (Nano; 35B's 2% round-time CV makes its structure immaterial):

* `reads`: within a session and width, round time is base + about 80 µs per host expert read
  (r .96–.99, residual CV 3–5%). The slow level is the expert miss rate, shared by every width.
* `common` on K1 challenges inside K0 holds: K1 tracks its surrounding K0 with slope 1.2 (r
  .83–.85, log-ratio sd .08–.10, 161 windows). Correcting for K0's own noise in the surround
  gives an elasticity of about 1.43 at C8, that is η ≈ 0.65 in (s_1 / s_0)^η. The pooled
  read-share ratios (1.9 at C8, 1.5 at C12) bound η at about 1. Simulated rates move less than
  1% for η between 0.5 and 1.
* The residual is fast: a 4-round block mean has residual sd .07–.09 against per-round sd
  .11–.14. Each width's forced tape carries its session's own slow drift, and using it as the own
  residual (`--own tape --rho 0.8 --elasticity 1`, the first model) halves that tracking (r
  .20–.42). That invents relative K0/K1 phases worth 6% of hindsight headroom at Nano C8.

Validation on held-out live runs of the d21222842 controller (three blocks each). Nano C8: sim
744–767 tok/s against live 746–748, within the sim's forced-rate offset at C8 (0.6–2.4%). Nano
C12: sim 842–860 against live 842–864. 35B C1 and C4 agree within 0.4% on the mean rate. Role and
arm shares at Nano C12 are close (confirm 24–28% sim vs 30% live, K0 77–85% vs 89%). Wide-arm
time varies widely between replicates of one world: 9–35% at K1–K3 over eight replicates at Nano
C12, with a K1/K0 panel price ratio of 1.8–2.7. The live runs (8–13%, 2.3–2.5) fall inside that
range.

## Findings (controller at d21222842, calibrated timing)

These findings precede level-scaled prices; the last item covers that change.

* Homogeneous points have little headroom. The hindsight per-64-round oracle beats the best
  fixed width by 0–3.7% on 35B, 2–3% at Nano C8 and 0.1–0.4% at Nano C12.
* The controller reaches .978–.995 of the best fixed width on 35B and .968–.990 on Nano. The
  minimum is Nano C12 (.961–.973 per block; live .963–.983 against the forced K0 sessions).
* Nano K0 confirmation storms cost almost nothing. At C8, K0 and K1 tie in steady state
  (forced 748–752 against 747–776 tok/s), so holding K0 is free. At C12, K0 is the best fixed
  width by 14%. The Nano C12 shortfall is wide-arm exploration: funded challenges, audits and
  acceptance probes, which the credits budget at about β, plus Use episodes and anchors after
  price replacements and invalidations.
* That spread across replicates comes from a level-triggered sampling bias. A K0 hold's K1
  challenge gate compares a stored K1 price with K0's current price. The gate therefore opens
  when a slow phase raises K0's price toward a high stale K1 price. K1 is then measured in slow
  phases, and its price stays pessimistic. A stale fast-phase price likewise looks cheap against
  K0 in a slow phase. Each session settles into one state by chance (Nano C12 sessions: 9–35%
  wide-arm time). Level-scaled panel prices remove this bias: each drafting price is scaled by
  K0's price move since that price was measured, shrunk by the share K0's own noise explains.
  With them, Nano C12 rises from .968 to .975 (.973–.974 per block at 24 replicates, +.002 to
  +.011 under every timing shape tried). C8 moves by −.001 to +.008, and 35B points and streams by
  at most ±.001.
* With level-scaled prices, the Nano C12 shortfall (about 2.5%) splits into exploration that the
  credits budget (challenges .6%, audits .35%, learn blocks .35%, confirmations .3%) and use of a
  wrong arm (1.0%). When the wrong arm is in use, K0's price stands a median 20% above K0's true
  level: about half is error when it was measured (short tails), half level drift since. Four
  general remedies each moved C12 by at most +.002 at 24 replicates: timing variance in the
  challenge optimism, optimism for weak or stale prices, challenge debits at realized lost seconds,
  and optimism by the best arm's price move since the challenger was measured. Scaling every price
  to the incumbent's level lost .02, because drafting widths move about 1.4 times as much as K0.
  The sim's C12 hindsight headroom is .1%, so any exploration there is pure cost. Correcting the
  review's controller findings (no K0 hold across requests, drafting prices rebased to K0's level
  before a new block is averaged in, audit rotation under singleton churn) then raised C12 to .978
  (.976 minimum over four timing shapes at 24 replicates), with every other point unchanged.
* 35B greedy C1/C2 with identical content per width: .980/.994. A hypothesis the sim cannot
  test: a live gap there comes mostly from each fixed width producing different text.
* Per-row heterogeneous widths: the ideal-packing bound on a 50/50 code/prose batch is
  +5.0/+9.5/+4.9/+5.1% at C2/4/8/12 (cost at the mean width, no padding or graph overhead): only
  C4 clears a 6% bar.
* 35B heterogeneous streams: controller / best fixed width .996–1.055, / a per-C table that
  knows the mix and the prices .997–1.070, with the gains where content shifts over time at C2–C8.
* Rejected candidates:
  * A controller-level width-gain table: +0.2 to 0.9% on homogeneous 35B, −0.9 to −2.3% on
    shifting streams. Long memory confounds content with width.
  * Pooled request difficulty: worse at 35B C1.
  * Rescaling every price by one shared level: Nano C12 falls to .897–.948, under both timing
    models.
  * A Use switch guarded by z standard errors of the price difference (z = 1, 2): no material
    change (Nano C12 .970–.971, 35B ±.003).
