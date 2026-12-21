# DeepSeek 1214 Engram decode A/B

From the Engram metrics worktree, on the production host:

```sh
python3.11 -B out/tmp-prod/engram-ab-1214.py --dry-run --stop-prod
# After production stops:
python3.11 -B out/tmp-prod/engram-ab-1214.py --execute
```

Without `--stop-prod` the launcher refuses while production is running. With it, only the
unchanged pinned production container may be stopped (preview only on dry-run). Restart is manual.
Optional `--until HH:MM` is a local deadline today, including a four-minute cleanup reserve.
The fresh-run estimate is **30–40 minutes**, with a 55-minute capture deadline and at most
four further minutes for cleanup. The estimate uses the pinned production startup (~36 s,
not including ~102 s of one-time pack/table verification), eight server starts, 32 pairs of
warm-up/measured waves, and waits of up to one scrape period for idle accounting.

## Inputs and custody

A is the pinned production executable from `deepseek-1214-max-c2` (`5bda55aba`); B is the
HIP-enabled CUDA `sm_120a` build of `b339b0149` plus the helper-join HELP correction on
`ninfer-builder-dylan`, under the pinned build
volume subpath `engram-metrics-recheck.mRl5nq`. Both use the production image and invocation
except for loopback and local telemetry destinations. Both use `max-1214-protected-03u4n`, the
same Engram table, the pinned RTX 5090 and the same two PCI-pinned R9700 helpers. Dry-run
reads manifest metadata and binary pins but never hashes model files or probes the GPUs.
Execution rehashes the read-only pack/table once per attempt after locking, checks they have
not changed before each startup, and executes the verified open server inode.

As in the reviewed 1214 Nsight launcher, the private container's watchdog and server inherit
both lock descriptors (queue then device). There is no container network or published port.
Only loopback inside the private container is used for requests. Deadline, host heartbeat,
and detached cleanup guard cover client death; the guard removes by full container ID and
verifies the primary and both helpers are idle. The host refuses to start and terminates the
campaign if `MemAvailable` is observed below 30 GiB. Production logs are not mounted.

## Measurement and interpretation

The two blocks use ABBA and then BAAB, each with four fresh server starts. All starts in the
first block run C1, C4, C8 and C12 in that order; the second block reverses the concurrency
order. Cells submit the same fixed-seed synthetic prompts in each arm, with production
sampling and adaptive DSpark. Each lane must finish a 96-token warm-up and a 1,280-token
measured completion at the length limit, with no prefix reuse. The cell has a 90-second budget;
each generation request has a hard I/O deadline at the cell cutoff, and health and metrics
requests have at most three seconds. A periodic
15-second Prometheus scrape runs in both arms; changed-arm receipts require complete,
monotone histograms and counters, consistent idle disk accounting and advancing gather and
helper-join histograms. The final scrape for a cell is taken at the next scheduled idle tick,
not as an extra in-round scrape.

This is a **round-latency comparison under the same submitted load**, not an equal-work
measurement of instrumentation cost. Timing uses host `replay_ms` from complete full-batch
interior DSpark Program rounds, not throughput or request latency. The report includes raw
round changes and compares restart means on common support for context progress, K, draft
extent and acceptance. Startup, prefill, partial-batch tails, truncated rounds and scheduler
work outside the Program timer are excluded. Fixed prompts, seeds and quotas do not enforce
the same tokens, routes, or verification rounds.

For each concurrency, the report shows the two adjusted block contrasts next to their pooled
95% interval. The ABBA/BAAB contrast cancels linear drift within each block and counterbalances
repeatable first/last-versus-middle effects across blocks, but not arbitrary drift. Sensitivity
is the upward interval margin from the observed spread of the log block contrasts (Student's
t with one degree of freedom); it is noisy with only two blocks and assumes independent block
estimates of one effect. For this workload the slowdown of interest is about **1%**. An upper
endpoint reaching that threshold or insufficient common support leaves the comparison
inconclusive. The separate CPU microbenchmark addresses instrumentation cost.

The launcher prints the output root under `profiles/bench/engram-ab-1214/`. Each `attempt-*`
directory records its session boundaries and contains block directories with the start order,
server start/finish boundaries, and timestamped cell receipts (all timestamps are Unix seconds).
A block commits only after all 16 expected receipts and four clean server shutdowns. Rerunning
skips only committed blocks and restarts any incomplete block at its first server start, in a
new session. Uncommitted receipts and logs remain available for diagnostics and are never used
in the statistics. `report.md` records the run status; success requires both complete blocks,
and cancellations exit nonzero. Changing pins, argv or launcher code selects a new root.
