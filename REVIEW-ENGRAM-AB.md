# Independent review: DeepSeek 1214 Engram decode A/B

Reviewed `69ac4f900` on `deepseek-1214-engram-metrics`, the metric rename `7e96d36fe`,
and the Nsight launcher at `deepseek-1214-nsight:c6bd165da`. Scope: the trusted single-owner
5090 + two R9700 host, after production is stopped.

## A. Launcher — NO-GO for tonight's overhead decision

The container has the right GPU-lock custody, but the report can produce a tight 95% interval
for a spurious treatment effect. An interrupted campaign can also report success without
finishing. Do not use this version to decide the cost of the metrics. The collected data would
be useful as an isolated telemetry smoke test, not as a sub-percent qualification.

### Findings

1. **High: order curvature is exactly aliased with treatment.** Both blocks use `ABBA`
   (`out/tmp-prod/engram_ab_worker.py:20–23,56–59,546–565`). Block intercepts and linear drift
   cancel; a repeatable warm-up or load transient that affects the first and last starts
   differently from the middle starts does not. Reversing the concurrency order in block two
   does not reverse treatment order. In a CPU reproduction, supplying `20 * exp(0.001 * t²)` ms
   at positions `t = -1.5, -0.5, 0.5, 1.5` in each block, with *no treatment effect*, gives
   **−0.1998%**, a zero-width CI at that value, and an MDE of zero. That is only about 40 µs of
   elapsed-time variation at 20 ms. Counterbalance `ABBA` with `BAAB` or randomize matched
   restart order across enough independent blocks, and record actual session/order boundaries.
   Retain per-block effects so an inconsistent result cannot hide behind one pooled interval.
2. **High: resume restores completion accounting, not the restart experiment.** The launcher
   accepts any atomically published receipt at the same campaign root. A partial pass starts a
   new process and replays predecessors without replacing their prior receipts; across passes
   the report merges old and new sessions as adjacent positions in the original ABBA sequence
   (`out/tmp-prod/engram_ab_worker.py:62–72,388–393,420–455,581–588`;
   `out/tmp-prod/engram-ab-1214.py:539–557,579–595`). A pause for production, a reboot, or even
   another failed attempt can change clocks, OS page-cache history and storage load at an
   arbitrary treatment boundary, with no term in the CI for that discontinuity. Even a
   same-session replay does not restore identical model history: the built-in four-token
   warm-up has no request seed, and the pinned production invocation has no default seed
   (`src/serve/generation_service.cpp:641–655`, `src/serve/translate.cpp:35–53`,
   `out/tmp-prod/start-deepseek-1214.sh:423–435`). Keep partial receipts for diagnostics, but
   restart an interrupted comparison block or use session-aware blocks for inference.
3. **Medium: external container stop can produce a successful launcher exit.** The watchdog's
   SIGTERM handler sets `stopping`; an ordinary exit from the loop falls through with status 0
   after teardown. The host treats `false 0` as success without confirming that all expected
   cells exist. The report then prints pending rows and exits normally
   (`out/tmp-prod/engram-ab-1214.py:89–119,463–473,591–601`;
   `out/tmp-prod/engram_ab_worker.py:581–587`). A manual Docker stop is enough to take this
   path, independently of client death handling. Require full receipts for a successful exit
   and distinguish cancellation from normal worker completion. Also, `CELL_SECONDS` is a
   cooperative budget, not a hard I/O timeout: a request can still block in `readline` after
   the cutoff and the thread pool waits for other lanes on failure
   (`out/tmp-prod/engram_ab_worker.py:223–276`). The campaign watchdog still enforces its own
   outer cutoff.
4. **Medium: equal output counts are not equal decode work.** Both arms submit the same
   seeded prompts and require an uncached, length-limited 96-token warm-up and 1,280-token
   completion per lane. This fixes the client quota, not token IDs, admission order, K mix,
   number of verification rounds, expert routes, or Engram misses. The barrier is before the
   HTTP send, not at Engine admission. The report checks a sorted prompt-length multiset and
   total output tokens, not lane identity or actual work. The progress filter uses the most
   advanced lane, so a full-width round need not be interior for every lane
   (`out/tmp-prod/engram_ab_worker.py:204–276,309–361,432–455,588–605`). Use the result only as a
   conditional round-latency comparison of the observed shared strata, not an equal-work
   measurement of instrumentation cost. For an isolated overhead claim, match token/route work
   by replay or validate matching work directly; for a served workload claim, also report the
   unadjusted request-level outcome. An early EOS is rejected, not imputed; a repeatable short
   completion could prevent the same cell from ever finishing on resume.

### What checks out, and limits

- **Custody and refusal.** `out/tmp-prod/engram-ab-1214.py:65–119,396–435,438–460,522–538,579–591`
  takes the same queue/device flock in the same order as `out/tmp-prod/nsight-1214.sh:1–3`
  delegates to `nsight_1214.py:67–131,691–733` on the Nsight branch. The FDs belong to the open
  file descriptions inherited by the watchdog, worker and server; neither the host CLI nor its
  detached guard must remain alive to keep the locks held. On host death the guard sees EOF;
  if cleanup is unavailable the private PID 1 watchdog has deadline and 60 s stale-heartbeat
  paths and retains the FDs through normal namespace reaping. The isolated container publishes
  no port. Named production is rejected at preflight, before create and again before start;
  an authorized stop checks immutable ID/image/argv and uses the ID. If production races the
  final Docker check, the production wrapper takes these same locks before touching the GPUs
  (`out/tmp-prod/start-deepseek-1214.sh:437–443,473–486`). The legacy check is a process-name
  check, not a general GPU-idleness test; as with Nsight, exclusion assumes other GPU jobs
  honor the lock convention.
- **Teardown.** Stop, remove and force-remove are scoped to the full recorded container ID;
  the post-removal probes verify the primary and two helpers, or report verification failure
  (`out/tmp-prod/engram-ab-1214.py:328–380,413–435,465–489`). As in Nsight
  (`nsight_1214.py:635–679`), global idleness after removal can race a legitimate next lock
  holder and cause a false cleanup alarm. Do not automatically restart production from that
  signal. A timed-out create with no recorded ID can leave an inert container, but cannot
  start it by this path. The absolute capture cutoff precedes the optional wall-clock deadline
  by the separate cleanup allowance; neither that budget nor a successful GPU probe is proof
  of successful benchmark completion.
- **Pins and treatment.** `git diff 5bda55aba..b339b0149` shows only metrics instrumentation,
  export, docs and tests, not a second model or execution policy. Both arms share one manifest
  invocation, image, artifact/table pins and hardware selectors. Execution verifies the
  mounted pack/table after locking, checks metadata before each pass, hashes each mounted
  executable and execs that open inode (`out/tmp-prod/engram-ab-1214.py:23–56,164–219,257–325`;
  `out/tmp-prod/engram_ab_worker.py:395–416,468–518`). Those are good input protections.
  Executable digests establish binary identity, not that A and B used identical compiler and
  CMake settings. That remains a provenance assumption; I did not inspect the builds or
  re-hash the large inputs. Both scrape on a 15 s clock, but scrape phase within decode and
  changed-arm exposition cost are not matched; the latter is part of the enabled telemetry.
- **Estimator arithmetic.** The minimum per-start frequency for each shared stratum, normalized
  by total overlap, correctly standardizes the eight means to the same *coarsened* mix. The
  60% support cutoff is a useful rejection rule, not proof of balance within bins. This is a
  geometric A/B contrast of standardized restart means, not throughput or latency per accepted
  token. The DeepSeek `replay_ms` field is host elapsed time for `Program::speculate` or
  `Program::decode`, not GPU-only replay
  (`src/targets/deepseek_v4_1_flash/impl/engine/engine_program.cpp:761–768,999–1029,1524–1534`).
  With independent homoscedastic Gaussian log-errors, fixed weights and a correct linear
  drift model, there are 8 observations, 5 parameters, 3 residual df and treatment sum of
  squares 2. `sqrt(RSS/6)` and the exponentiated `t(3)` interval are correct; direct numerical
  integration confirms the 80%-power multiplier `4.2559`
  (`out/tmp-prod/engram_ab_worker.py:521–565`). This is a model-based interval conditional on
  the observed adjustment, not an unconditional causal or simultaneous interval. K, draft
  extent and acceptance can themselves change with scheduling; adjusting for them cannot
  recover the total effect of the treatment.
- **Restart noise.** `0.10%` means only 15–40 µs of residual variation at 15–40 ms per round;
  no matched same-build restart series establishes that on this host. Treat it as an
  optimistic planning assumption. Thermal/clock changes across three cards, storage/cache
  state and HTTP admission/route variation are plausible on this scale. Even under the model,
  0.10% residual SD gives about ±0.225% CI half-width and 0.30% MDE, hundreds of times above
  the 108–178 ns host microbenchmark scale. With three df the noise estimate is itself noisy,
  and order curvature can make it artificially small. The report already warns against
  equivalence, but calling 108–178 ns “expected” overstates a simulated host result, not a
  production round effect or bound (`out/tmp-prod/ENGRAM-AB-1214.md:48–57`;
  `out/tmp-prod/engram_ab_worker.py:570–576,625–632`; `REVIEW-ENGRAM-METRICS.md:75–81`). A matched
  A/A pilot and direction-balanced blocks would support a coarse detectable-regression claim;
  this campaign cannot resolve the nanosecond estimate.

## B. Helper metric rename — NO-GO on exact wording; timer and name are correct

The renamed Prometheus family and JSON key correctly identify a **host join phase**, not helper
kernel time or isolated HIP wait (`src/serve/metrics.cpp:1040–1045,1279–1281`). The steady clock
starts on entry to `ExpertHelperSet::finish_round` and stops immediately after the last role's
`join_checked` returns. The interval includes role-ordered coordination, `cudaStreamQuery`,
and HIP main and distinct response-stream waits. It excludes the ensuing mailbox finishes
(including `cudaStreamSynchronize` and outcome checks) and final Hot device bind. HIP can wait
on primary work; this is not additive with Engram gather time
(`src/runtime/expert_offload/expert_helper_set.cpp:458–476`,
`src/runtime/expert_offload/helper_round_coordination.h:104–127`,
`src/core/expert_mailbox.cpp:647–685`). The header comment is consistent with that boundary
(`src/runtime/expert_offload/expert_helper_set.h:214–228`).

Two exposition changes remain under the exact-description requirement:

- `src/serve/metrics.cpp:1041–1044`: HELP lists some contents and excludes CUDA synchronization,
  but does not identify the stop at the last helper's join check, the exclusion of the final
  device bind, or the observation condition. Describe wall time from entry into helper-set
  finish through the last join check, observed after helper-set finish succeeds. The existing
  test checks the new name and value, not the HELP (`tests/test_serve_metrics.cpp:183–204`).
- `docs/serving.md:1426–1431`: “per successful decode or verification round” is stronger than
  the code. The sample is observed after **helper-set finish** succeeds, before subsequent
  decode/verify work or settlement can fail. For example, the ordinary verification path checks
  the feeder after `run_round`, and DSpark has further readback and feeder checks after that
  call (`src/targets/deepseek_v4_1_flash/impl/runtime/program.cpp:1153–1159,1647–1651,1932–1937,1961–1967`).
  Say “one sample per decode or verification round whose helper-set finish succeeds.” No timer
  change is needed.

## Verification

All five existing Python 3.11 CPU tests passed. A CPU-only test of the exact shell entrypoint
using disposable lock files confirmed both locks remained held by an inheriting stand-in
server after its parent was killed. The drift example and power check were computed on CPU.
Observed host `MemAvailable` was above 80 million kB. No build, GPU probes or workload,
production requests, or changes to launcher or metric code were made.

## Independent re-review at `3b3d87c16`

### A. Launcher — GO for a conditional round-latency comparison

1. **Order bias fixed.** ABBA/BAAB puts opposite treatment signs on the same positions.
   Each four-start contrast cancels its own intercept and linear drift. Replaying finding 1's
   quadratic example gives −0.1998% and +0.2002%, pooling to 0.0000% with a 95% interval of
   [−2.5092%, +2.5738%]. Adding linear drift and a block offset does not change the result.
   The spread is visible, not mistaken for a precise null. The one-df interval and upward
   sensitivity margin use the observed log contrasts, not round counts or assumed restart
   noise (`out/tmp-prod/engram_ab_worker.py:23–24,60–62,616–637,708–727`).
2. **Resume fixed.** Only an atomic block marker after four completed starts, clean server
   exits and all 16 receipts makes a block eligible. A retry retains previously committed
   blocks but restarts any uncommitted block at its first start in a new attempt. The report
   reads only the marked directories; timestamps retain the session, block, start and cell
   boundaries (`out/tmp-prod/engram_ab_worker.py:65–86,447–455,484–525,554–588,649–679`;
   `out/tmp-prod/engram-ab-1214.py:87–100,127–146,509–513`). The CPU resume test kept
   a stale partial receipt with a deliberately different latency and did not use it.
3. **Cancellation and request deadlines fixed.** A container stop or stale heartbeat returns
   nonzero; zero status still requires both blocks. Host stop signals are deferred during
   cleanup but still cause a nonzero exit. Connect uses the remaining deadline, and a timer
   shuts down a duplicate socket at the absolute cutoff, interrupting even a trickling SSE
   line. Both generation waves share the cell deadline; health and scrape I/O are capped at
   three seconds (`out/tmp-prod/engram-ab-1214.py:102–146,469–486,541–572,678–700`;
   `out/tmp-prod/engram_ab_worker.py:103–145,228–231,288–335,433–444,474–481`).
4. **Decision wording fixed.** The report and runbook limit the claim to host Program
   round latency under the same submitted load, with common-support adjustment. They do not
   claim equal decode work, isolated instrumentation cost or throughput. Evaluate each
   concurrency separately: if the upper endpoint reaches about +1%, or support is insufficient,
   that result is inconclusive. The example above is inconclusive. The interval is conditional
   on the two-block model, not a guarantee of ~1% sensitivity
   (`out/tmp-prod/engram_ab_worker.py:591–613,640–663,702–728`;
   `out/tmp-prod/ENGRAM-AB-1214.md:41–56`).

The 55-minute capture deadline starts before preflight and leaves four minutes for cleanup
(59 minutes budgeted, not a guarantee of completion). `--until` only tightens that deadline;
there is no clock-time start gate (`out/tmp-prod/engram-ab-1214.py:64–65,377–385,439–465,530–545,575–616`).
Queue then device lock paths and inherited FDs 8/9 are unchanged; the private PID 1 holds them
through reaping, and the worker passes them to the server
(`out/tmp-prod/engram-ab-1214.py:60–77,127–146,343–345`;
`out/tmp-prod/engram_ab_worker.py:466–472,554–560`). Both executables in the mounted build
volume hashed to their launcher pins, and B contains the revised HELP literal. The pinned
source blob also matches `HEAD:src/serve/metrics.cpp`
(`out/tmp-prod/engram-ab-1214.py:30–43,236–247`).

### B. Helper join metric — GO

HELP and serving docs now name the exact host wall-time window, from helper-set finish entry
through return of the last join check. The interval includes CUDA status queries, HIP waits and
host coordination; it excludes the later mailbox finishes (including CUDA synchronization)
and the final Hot device bind. The sample is observed after helper-set finish succeeds, not
conditioned on the whole decode/verification round succeeding
(`src/serve/metrics.cpp:1040–1047`; `docs/serving.md:1426–1433`;
`src/runtime/expert_offload/expert_helper_set.cpp:458–476`;
`src/runtime/expert_offload/helper_round_coordination.h:104–127`;
`src/core/expert_mailbox.cpp:647–685`;
`src/targets/deepseek_v4_1_flash/impl/runtime/program.cpp:1153–1159`).

Seven Python 3.11 CPU tests passed, including partial-block resume and the local SSE trickle
check. Host `MemAvailable` was above 83 million kB at both checks. No build, GPU probes or
workload, or production requests were run.
