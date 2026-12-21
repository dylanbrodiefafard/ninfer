# PM6: teacher-forced localization of reasoning loops

**Window:** Monday 2026-12-21, 05:15–09:15 CST. At 09:15 the watchdog requests TERM; at
09:17 it requests KILL for any remaining GPU worker group. A signal request is not proof of
exit. Do not start before 05:15. A separate systemd user service acquires and owns
`/tmp/ninfer-gpu-queue.lock` then `/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock`.
Neither the driver nor its workers inherit the locks. Workers run natively in individually
identified systemd user units (cgroup v2). The unit watchdog and driver use absolute wall
clock deadlines; the manager also enforces a runtime limit. PM6 uses the 5090 at nice −5,
without R9700 helpers.

**Keeper and production interlock (all times CST):** At the 05:15 launch, the keeper
atomically publishes `/tmp/claude-1000/s/926272966620/scratchpad/pm6-identities.json` before
opening either lock. If publication fails, PM6 cannot take custody. The file contains the
keeper, driver and live submitters' PIDs, process-group IDs and start ticks, exact worker
unit/cgroup IDs registered before submission, worker PGIDs as observed, the reserved Docker
label and full owned container IDs. PM6 is native and launches no container, so it leaves the
ID list empty; seeing a label never adds an ID. Updates are atomic; the file remains after exit. A new launch may replace only a verified record
whose keeper and driver have gone. After an unverified exit, archive the record only once
the named scopes, both locks and all GPU clients have been independently checked clear.

The keeper releases early only after the PM6 driver confirms every worker, preflight and
report has joined (launcher exit, manager job state and kernel cgroup emptiness, including
detached descendants) and verifies five seconds without Docker, NVIDIA or KFD clients.
The driver's cutoff is 09:18. The keeper has its own 09:19 cutoff, backed by a separate
timeout that can kill even a stopped keeper. A keeper exiting normally at the cutoff logs
that GPU idleness was not verified (`journalctl --user -t ninfer-pm6-keeper`). Lock
availability alone is not clearance.

At 09:16 the production job runs the following **as the PM6 launch account** (the scratchpad
is private). Replace `PRODUCTION_COMMAND [ARG ...]` with the actual job; it must keep the
inherited lock descriptors open for its workload and must not reacquire the same locks.

```bash
/tmp/claude-1000/s/926272966620/scratchpad/pm6-handoff.sh -- PRODUCTION_COMMAND [ARG ...]
```

1. Read and validate `pm6-identities.json`. Missing or invalid identity data denies startup.
2. Give PM6 until 09:18 for its own teardown. Wait for the recorded driver to exit and
   reread its final inventory. A surviving driver or submitter denies startup. Confirm the
   manager and kernel agree the registered worker units are empty, stopping only those
   units if necessary. Remove a container only if its full recorded ID **and** label match,
   including stopped containers. A label without an owned ID denies clearance.
3. Use `fuser` on **each** lock file and confirm actual flock ownership in `/proc/locks`.
   Only a holder whose PID and start ticks match the identity file can receive SIGCONT,
   then SIGTERM, then SIGKILL if it still holds a lock. Never unlink the lock files.
4. Acquire both locks in queue-then-GPU order. With both held, require five consecutive
   seconds of empty units, no recorded or PM6-labelled Docker containers, no `nvidia-smi`
   compute PIDs on the 5090 and no host KFD clients (covering both R9700s). Errors and busy
   samples restart the interval. After clearance, exec production with both locks still
   held. If clearance cannot complete by 09:20 or the four-minute hard timeout expires,
   exit nonzero without starting production. Diagnostics never wait for a log reader.

`pm6-handoff.sh --dry-run` reads the identity file, runs both `fuser` checks and prints the
scoped plan. It does not signal processes, remove containers, query GPUs or start a job.

## Panel, fit and run order

The private manifests are in `analysis/pm6/c{6,7,8}/panel.json` and
`analysis/pm6/c6-extra/panel.json` under the multictx root. Each pairs two first eligible
B-arm draws (not later same-seed redraws): one observed reasoning loop and one
no-loop/no-recovery control at the same reasoning-token depth. The anchor is the token
containing the start of the second occurrence in the first witnessed S37 line run or
paragraph recurrence in the **initial** reasoning segment. The manifest records which
criterion fired. The 32 next-token targets end at that token; subsequent recurrent text is
not fed to the model. The extra panel holds a distinct context-6 loop draw. Local sampled IDs
are recovered from unique token byte matches. Only input/probe IDs and selection metadata
are retained, not reply prose or tool output.

| Priority | Pair | Prompt rows | Forward estimate, before restart/checkpoint I/O |
|---|---|---:|---:|
| 1 | 6 | 87,004 | 75 min |
| 2 | 8 | 132,714 | 110 min |
| 3 | 7 (filler) | 114,319 | 90 min |
| 4 | 6, supplemental window (filler) | 87,004 | 75 min |

The first GPU step starts in the 05:15 window and gets no more than five minutes (hard
stop before 05:20). After five idle checks it loads the Full, cal1, B, W0 and Raises-only arm
bindings at layer 38: both packed banks, the all-384 source bank and native raises. It runs
one late query tile per arm against compressed-state storage sized for the longest admitted
pair, with 4 GiB of additional device reservation for long-layer scratch and allocator slack,
then loads both actual heads and checks their logits. Any load, execution, binding or timeout
failure aborts before the long work (`fit.log`). This is a representative fit gate, not a
measurement of every layer's peak or a qualification of all-resident Engine placement.
A restart after 05:20 rechecks GPU idleness and can resume only pairs covered by that
morning's successful fit receipt for the same weight inputs. Without it, a late invocation
only rebuilds the summary.

Each GPU chunk advances a contiguous layer span of one pair. It uses the largest span
that fits its cap (25 minutes for 6/8; 12 minutes for the fillers) and the time remaining
before 09:15. The estimates distribute the earlier 50k-run budgets (ATTR §2.5) toward the
full-length encoder and its expensive index layers and include time for startup, restore
and checkpoint publication. They are not measured upper bounds. The worker rechecks
admission at activation. If the next phase of one pair cannot fit, the launcher tries the
next pair, down to one layer; there is no earlier fixed cutoff. At the estimated rates the
filler spans extend work to about 09:13, including when the RAM gate drops context 8.
Actual completion may leave a short gap if no remaining layer fits by 09:15.

A finished span atomically publishes an exact CPU checkpoint (residual, routing/index state
and diagnostic trace), bound to the panel, token sidecars, source weights, keeps and packs.
An interrupted span restarts at the last published layer frontier, not from layer 0 unless
no checkpoint was published. The old checkpoint survives a partial replacement. Private
checkpoint files need room for one new image before the old one can be retired. `result.json`
is published only after all layers and heads complete. The bounded final report rebuilds
`summary.json` from complete, valid results for the current inputs, even if no chunk ran;
partial checkpoints do not enter the report.

### Host RAM admission

PM6 stores the already-rounded residual directly in BF16 host buffers and tiles both the
embedding and source Engram reads at 2,048 rows. On c8 (132,805 rows), the layer-19 fork has
at most nine live BF16 residuals at `rows × 4 × 5,120 × 2` bytes each (45.6 GiB) and eight
encoder states (2.8 GiB total: ratio-2 BF16 main rows, FP32 keys and int32 top-512 rows).
The early Engram phase has seven residuals, six encoder states and two full FP32 Engram row
arrays, and is smaller. The gate adds 5 GiB for the source row cache, reader and checkpoint
staging, routes/control and runtime, then 6 GiB of margin. It is at least the helper-off
45 GB floor (not the helper-on 20 GB floor). The resulting c8 gate is 59.4 GiB, versus
52.9 GiB for c7 and 43.2 GiB for c6. The launcher checks `MemAvailable` before loading and
again before each span; it drops unfunded pairs for the night rather than overcommitting.
These are working-set estimates, not measured peak RSS.

## Readout for candidate 4

Every arm sees identical IDs and unmasked logits: Full native 1214 source, cal1 from B's
core, B (`max-1214-protected-03u4n`, decomp), W0 (`max-1214-protected-03n`, decomp) and W0
with only the four raises. W0 → Raises measures the four raises jointly; Raises → B measures
the seven drops conditional on those raises. The sealed packed-object and swap receipts bind
the changed scope; the source MXFP4 used by Raises is checked against B's stored native
records. No linearized backward or sum of single-unit effects is used to infer the net result.

The report includes full-vocabulary forward KL, `D_KL(p_full || p_arm) = Σ_v p_full(v)
[log p_full(v) − log p_arm(v)]`: natural logs, reported as a mean in **nats per probed token**
for each arm and each cohort. It also reports mean signed gaps (`log p_arm − log p_full`),
mean absolute gaps and the paired intervention contrasts for the observed next token,
think-close and EOS. Compare the loop window and its same-depth control within each pair.
Layer errors and missed full-router gate mass provide descriptive localization, not causal
decomposition. Small differences are not qualified effects without a numerical floor for
this panel; the earlier attribution result (ATTR §2.3) established nonzero same-arm variation.

The prompt is source-template reconstructed with hosted framing and prompt-count checks;
it is **not** an exact dump of local serving IDs. The reference uses cold replay and a common
source Engram, with no DSpark, recovery edits, batching or live prefix reuse. This is a
retrospective paired diagnostic, not a loop-rate estimate or a serving-kernel comparison.

## Commands

Run `/tmp/claude-1000/s/926272966620/scratchpad/pm6-run.sh --dry-run` for a five-token CPU
slice, receipt checks, math and resume tests, fake-clock admission tests and CPU cgroup
teardown. It does not load model weights or query the GPU. At 05:15 run the same launcher
without arguments. Logs, private panel data, checkpoints, caches and results stay under
`analysis/pm6/` (umask 077). The scratchpad command resolves to this worktree's tracked launcher.
EOF
