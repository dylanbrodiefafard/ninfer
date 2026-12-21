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
HIP-enabled CUDA `sm_120a` build of `b339b0149` on `ninfer-builder-dylan`, under the pinned build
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

Each of two ABBA blocks has four fresh server starts. Each start runs C1, C4, C8 and C12;
the second block reverses cell order. Cells run fixed seed, public synthetic prompts with
production sampling and adaptive DSpark. Each lane must finish a 96-token warm-up and a
1,280-token measured completion at the length limit, with no prefix reuse. A periodic
15-second Prometheus scrape runs in both arms; changed-arm receipts require complete,
monotone histograms and counters, consistent idle disk accounting and advancing gather and
helper-join histograms. The final scrape for a cell is taken at the next scheduled idle tick,
not as an extra in-round scrape.

Timing uses `replay_ms` from complete full-batch interior DSpark rounds, not throughput or
SSE event counts. The report includes raw round changes and compares restart means on common
support for context progress, K, draft extent and acceptance. Startup, prefill, partial-batch
tails and truncated rounds are not part of that latency estimand, nor is scheduler work
outside the Program timer. Routing and hardware variation can still dominate. Reported 95% confidence intervals and estimated 80%-power
minimum detectable slowdowns use restart-level variation, not the number of individual
rounds. At assumed 0.10% residual restart noise the planning sensitivity is **~0.30%**
(~45–120 µs at 15–40 ms/round); the report recomputes it from observed noise. The host
microbenchmark's 108–178 ns (~0.00027–0.00119%) is far below that planning sensitivity.
A confidence interval containing zero does not show that the cost is zero.

The launcher prints the output root under `profiles/bench/engram-ab-1214/`. Receipts are
atomically published per pass/concurrency once work, timing and metrics checks pass. Rerun
the same command to skip finished passes and preserve finished cells; when resuming part
of a pass it replays only the necessary predecessors to reconstruct matched cache history.
`report.md` is refreshed even on an interrupted run, with incomplete comparisons marked
pending. Changing pins, argv or launcher code selects a new campaign root.
