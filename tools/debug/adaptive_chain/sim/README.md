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
`--content coupled|fresh|position` (default coupled), `--rho` (shared share of the timing
residual, default 0.8; results barely move between 0 and 0.95), `--switch` (first-round cost of a
width change), `--predict` (the controller's predicted yield and panel price per width against
the forced runs).

## Model

Each component was checked on the 2026-12 campaign logs with `log_checks.py`.

| Component | Model | Evidence |
|---|---|---|
| Acceptance history | none: a round's acceptance does not depend on the preceding widths | `history`: first rounds of timer-driven blocks match steady rounds (35B C1 .768/.770, C12 .780/.777) |
| Acceptance by width | per-hop conditionals depend on the executed width; latent uniforms per (request, round, hop) couple every width and policy | forced runs: 35B hop 1 .807 at K1 vs .755 at K7 (C4); Nano .664 vs .646 |
| Content | Kmax tapes by round index; width ratios from the point's other blocks (out of sample) | forced rates predicted within about 1% per width on both targets; a common +0.5 to 1.5% timing offset, K0 included, cancels in ratios |
| Timing | forced mean price × exp(spread (ρ z_common + √(1−ρ²) z_own)) from real residual tapes | `timing`: Nano round-time CV .23–.27, log-time autocorrelation .45 at lag 16 (C8/C12); 35B CV about 2% |
| Shared level | one factor across widths | `common`: slope about 1 (r .5–.65) between a probe and its surrounding incumbent |
| Switch cost | optional first-round cost (`--switch`) | `switchback`: +5 to 7.5% on Nano C8/C12, 0 on 35B |

Not modelled: the shared level's amplitude grows with width (Nano C8 slope 1.23), because wider
rounds read more routed experts from host memory (Nano `host_reads` per round: K0 about 52, K1
about 120, K2 160–216, K3 226–319). The simulator therefore understates the severity of K0
confirmation storms at Nano C8: the production controller ran 3.6% below its prediction there,
versus within 0.4% on 35B C1, C4 and Nano C12.

## Findings (controller at d21222842)

* Homogeneous points have little headroom: the hindsight per-64-round oracle beats the best fixed
  width by 0–3.7% on 35B and 1–6% on Nano (mostly unexploitable timing noise).
* The controller reaches .976–.995 of the best fixed width on 35B and .968–1.010 on Nano.
* 35B greedy C1/C2 with identical content per width: .980/.994. A live gap there comes mostly
  from each fixed width producing different text.
* Per-row heterogeneous widths: the ideal-packing bound on a 50/50 code/prose batch is
  +5.0/+9.5/+4.9/+5.1% at C2/4/8/12 (cost at the mean width, no padding or graph overhead), below
  a 6% bar at both C4 and C8.
* 35B heterogeneous streams: controller / best fixed width .996–1.055, / a per-C table that
  knows the mix and the prices .997–1.071, with the gains where content shifts over time at C2–C8.
* Rejected candidates: a controller-level width-gain table (+0.2 to 0.9% on homogeneous 35B, −0.9
  to −2.3% on shifting streams: long memory confounds content with width); pooled request
  difficulty (worse at 35B C1); rescaling every price by one shared level (alarms vanish but Nano
  C12 falls to .913–.960, since one factor makes wide arms look cheapest in slow phases; a level
  model needs per-width elasticity).
