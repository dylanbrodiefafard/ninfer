# DeepSeek 1214 cal1 served speed gate

Prepared and dry-run only. No GPU work ran during preparation; the speed gap and its cause are
not yet measured. Run from the `deepseek-1214-prod` worktree with the `ninfer-builder-dual-gpu`
container and the sibling `deepseek-prod-1217` worktree mounted as in the production gate.

```sh
python3.11 -I out/tmp-1214s/gpu_gate.py --dry-run
```

Preflight clears CUDA, HIP and ROCr visibility in the container. It checks loopback port 18088,
release HIP builds, exact artifact sizes, server flags, the compiled ranked-map and timing
markers, and each arm's compiled route prior (1017 served in A, 1214 calibration in B). It reads
the packed keep tensor from each DSpark artifact without loading weights or acquiring GPU locks.

| Arm | Server under `/build` | DSpark and Engram inputs |
| --- | --- | --- |
| A | `deepseek-prod-1217/apps/ninfer-serve` | `deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer` and `deepseek-v4.1-engram-iq4nl.bin` under `/ai/deepseek-v4.1-flash-ninfer` |
| B | `deepseek-1214-prod/apps/ninfer-serve` | `/models/deepseek-v4.1-flash-1214-cal1/deepseek-v4.1-flash-1214-cal1-dspark.ninfer` and `/ai/deepseek-v4.1-flash-1214-ninfer/engram/deepseek-v4.1-flash-1214-engram-iq4nl.bin` |

## Operator only: exclusive window

Stop production through its normal operator procedure first. The gate does not stop or query
production or use its telemetry paths.

```sh
python3.11 -I out/tmp-1214s/gpu_gate.py --run
```

The launcher uses the production lock order: `/tmp/ninfer-gpu-queue.lock` followed by
`/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock`. It checks for five continuous idle seconds
on the 5090 and both R9700s before handoff, then checks the 20 GiB helper-on RAM floor (host and
builder cgroup) before each server. The supervisor owns and drains its server processes before
releasing the locks. If cleanup is ambiguous it quarantines the locks rather than handing off
busy hardware. The GPU window deadline is 59 minutes, including handoff and cleanup. There are
no Engine, CUDA, HIP or smoke stages. Logs go to the private `gpu.*/` directory printed at startup.

| Stage | Cap | Work |
| --- | --- | --- |
| `A1,B1,B2,A2` | 6 min each | One fresh server per leg; six speed cells per server with round timing off. |
| `route-A,route-B` | 15 min each | One fresh server per cell, with the existing per-forward timing ledger on; six matched diagnostic cells per arm. |
| `compare` | 1 min | CPU only; write the ABBA verdict and join the diagnostic evidence. |

`--skip-stages` takes a comma-separated subset of those stage names and is forwarded to the
container supervisor. Skips are recorded in `schedule.json`. If skipping a speed leg, skip
`compare` as well. A partial run is for troubleshooting and cannot qualify; there is no stitching
of legs across windows.

## Decision and attribution

Both arms use the production settings: replay prefill, static two-helper residency and ranked
mirrors, adaptive DSpark, the plain sampler (T=1, top-p=1, no p-less sampling), 2,970,000 shared
KV tokens, 16 lanes, 6 GiB KV RAM with 16 system entries, 4 GiB Engram RAM, context 1,048,576,
default output 65,536 and default thinking budget 8,192. There is no SSD tier. The S30 code and
prose waves use matched seeds, disposable requests and original per-request budgets at C1/C4/C12
(2048/768/512). Pair 2 reverses cell order.

`comparison.json` scores **wall completion tokens/s**, including prefill and graph preparation.
It reports B1/A1 and B2/A2 separately. Require matching per-seed prompt lengths, paired completion
counts within 5%, no recovery, each request at ≥80% of budget, at least 32 full-C rounds covering
≥60% of decode tokens, and within-arm wall drift ≤10%. Both ratios must be ≥0.97 per cell for the
no-regression verdict; this is not the production integration gate's C4 speedup test. Noncomparable
cells and gaps stay separate in the report.

- **Drafting:** inspect `arms` and `legs` in the comparison. Acceptance is the sum of accepted
  draft tokens divided by the sum of actual drafted extents, not selected K. Mean accepted length
  is per lane-round that actually drafted. K counts are per settled batch (including K0); the
  per-leg `(C,K)` mix and published tokens per lane-round expose batch drift and realized work
  avoided. No drafting is reported as a null acceptance rather than 0%.
- **Experts:** inspect `routing_diagnostic` for per-cell hit rate and decimal miss MB per counted
  decode/verify round (a miss is a pinned-tail record lookup, not a helper lookup). Hot/Cold shares
  count actual assigned route jobs over all physical decode/verify route jobs, including padding,
  from the helper ledgers. The shape breakdown includes valid/invalid counts and device replay and
  wait means. Invalid timing is not silently used for a combined share. Both expert reports include
  the tiny startup warmup; speculation excludes it. The speed verdict never uses the separately
  instrumented wall rates. Compare matched physical shapes before interpreting replay or wait costs.
- **Prior:** `placement-prior.json` reports the historical 1017-to-1214 displacement, separating
  replaced IDs from shared IDs that moved slots. Across 40 layers, **4,810 / 7,680** IDs are shared
  and **490 / 7,680** slots unchanged. **92.18%** of the 1017 prior's mass would point at a different
  expert if reused unchanged in B, including **19.96%** on IDs absent in B. Each diagnostic cell
  reports observed distinct-record demand in the top 32 slots per layer under its active prior,
  the old 1017 slot-order prior and the old counts joined by source ID. It also reports demand on
  IDs with no 1017 history. Those legacy comparisons are diagnostics, not placement inputs for B.

Lower acceptance or smaller K with fewer published tokens per round supports a drafting gap.
Similar drafting but more misses, different helper shares, or longer matched-shape GPU rounds
supports a routing/service gap. Zero tail misses on both arms would rule out host-tail demand,
not placement effects from shifting helper work. These are attribution signals; the gate does not
isolate the benefit of the new prior from other differences between checkpoints.
