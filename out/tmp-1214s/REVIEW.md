# CPU-only correctness review — `60eb1e8ef`

**P1: none found.** The lock handoff, owned-process cleanup, and outer deadline look sound. Fix the routing qualification check before relying on the first run for attribution.

## P2

- **The gate can qualify routing attribution with no matched physical shape.** `out/tmp-1214s/gpu_gate.py:786–816`, `out/tmp-1214s/RUN.md:70–76`: `routing_comparable` checks token lengths/counts, wave quality and the existence of a helper share, but never uses the `(C,K,split)` data. A CPU fixture with disjoint diagnostic shapes passed the full comparison. Different adaptive-K or occupancy mixes can change aggregate helper share and miss MB/round without a placement change. Report aggregate values as workload observations; require adequately sampled common shapes for the placement/service comparison and flag cases where the diagnostics don't represent the speed legs' mix. This does not affect the uninstrumented wall-speed ratios.
- **The helper parser doesn't verify coverage against the route profile.** `out/tmp-1214s/gpu_gate.py:610–641,701–709`: Hot and Cold can agree on the same incomplete report and still produce a non-null share. Removing C4/K0 from both banks of an archived diagnostic log passed parsing with 884 of 1,630 forwards. Reject `round-timing report failed:` and reconcile each bank's valid + invalid totals with the final profile's counted decode/verify forwards (including startup warmup). The current checks only reconcile banks with each other.
- **Offline preflight doesn't distinguish the calibrated artifact from the same-size dry artifact.** `out/tmp-1214s/gpu_gate.py:225–257,288–296,323–332`: B is checked for byte length and a structurally valid keep tensor, not the expected calibrated keep or publication identity. The published 1214 dry DSpark has the same 76,478,166,016-byte length (`out/tmp-1214w/ASSEMBLE.md:16`; cal1 size at `out/tmp-1214c/RUN.md:136`). If placed at the cal1 path, it could pass preflight and load with the same 1214 Engram. Verify the expected keep identity using the tensor already read; use the cal1 publication receipt if distinguishing same-keep quantizations is required.

## P3

- **A diagnostic-stage error also prevents writing the completed speed verdict.** `out/tmp-1214s/gpu_gate.py:701–713,819–836,913–918`: after all four legs finish, an exception parsing or collecting a diagnostic stops the supervisor before `compare`. If speed and attribution are to remain separate, persist the ABBA verdict before diagnostics, or finalize it on clean diagnostic failure while still reporting attribution failure and a failed overall gate.
- **Actual argv isn't literally identical outside build and artifacts.** `out/tmp-1214s/gpu_gate.py:110–159,651–658`: with fixed `work` and `model`, the exact differences are argv indices 0, 1 and 3 (executable, weights, Engram). Real invocations also differ in three private log paths and the random `--model-id`, which prevents readiness from accepting a stale server. No differing execution-setting arg found. State these intentional exceptions if requiring an exact argv audit.

## Verified

- `python3.11 -I out/tmp-1214s/gpu_gate.py --dry-run` passed in `ninfer-builder-dual-gpu`. It reproduced 4,810 shared IDs, 490 unchanged slots, 92.18% displaced prior mass and 19.96% dropped mass. The current parser also read all four archived production integration legs with no cell-quality issues; that tests parsing, not 1214 speed.
- Live path takes queue then GPU flock, checks five seconds of sampled idle under both, transfers the locked file descriptions to the container, and checks 20 GiB against host MemAvailable and visible cgroup limits before each server. Read-only builder inspection confirmed that its cgroup v2 mount exposes the finite builder limit and has zero monotonic-clock offset.
- Schedule is A1, B1, B2, A2, with cell order reversed for both pair-2 legs. Comparison pairs B1/A1 and B2/A2, enforces the paired output/prompt checks, and rejects max/min wall-rate drift above 1.10 within either arm. Timing instrumentation is off for those samples.
- Normal shutdown signals the owned server via pidfd and waits for a clean status before parsing. Timeout/interruption cleanup uses the owned stage process group with an unreaped leader and a subreaper to drain descendants; the launcher disconnect is watched and locks remain held if cleanup is ambiguous. Stage caps total 55 minutes inside the 59-minute absolute launcher deadline; each stage reserves 16 seconds for cleanup, and the launcher deadline is not permission to release locks with surviving work.

No GPU probes, live serving, or tracked-file edits were performed. Live readiness, timing completeness, and shutdown latency remain unverified for this gate.

## Fixes

- Attribution requires the same physical `(C,K,split)` with at least 32 valid forwards in both banks of each arm. Matched shapes must cover at least 60% of each diagnostic's counted forwards. The comparison reports matched shapes and coverage, and flags any diagnostic whose `(C,K)` forward distribution differs from either corresponding speed leg by more than 0.20 total variation. Aggregate helper shares and miss MB/round describe the observed workloads, not matched-shape effects.
- Each bank's valid plus invalid rounds must equal the final route profile's decode/verify forward count, including startup warmup. A timing-report failure is rejected even if the counts agree.
- Arm B hashes the embedded keep tensor against the packed I32 SHA-256 derived from the published cal1 `kept-experts.json`. The same-size dry DSpark fails this check. This verifies the calibrated keep identity, not the rest of the weight payload.
- On a full run, `speed-comparison.json` is written as soon as ABBA completes. A failed diagnostic still fails the gate but leaves the speed verdict intact. The argv audit notes the private log paths and readiness identity as intentional differences alongside the executable and artifacts.

CPU-only verification: `python3.11 -I out/tmp-1214s/gpu_gate.py --dry-run` passed. Both archived helper ledgers reconciled; dropping a shape from both banks or adding a report failure was rejected. Fixtures tested matched, disjoint and undersampled shapes, speed-mix drift, and ABBA verdict preservation when attribution fails. No live GPU run was performed.
