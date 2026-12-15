# DeepSeek static placement A/B — CPU implementation

**Ready for an isolated A/B, not a performance or hardware qualification.** The two executables
are saved in `/build/deepseek-placement/A` and `/build/deepseek-placement/B` inside
`ninfer-builder-dual-gpu`. [RUN.md](RUN.md) gives the ABBA launch order, short instrumented
starts, and the pair quality gates. Estimated GPU time: **60–75 minutes**, including startup,
synthetic prefix warms, and checks. No server, model, GPU test or production job was run.

## Placement and telemetry

A (`NINFER_DEEPSEEK_STATIC_OWNER_MAP=OFF`, the default) keeps the M0 ranked planner. B (`ON`)
uses `same_layer-be5b9edda07bdaee`, the training-window static map generated from the analysis's
`owners.csv`. Both have the original M0 count header; neither the training-only prior nor the
full-day refresh was substituted. The compiled map is policy, not an artifact change.

| Role | B durable records | B packed bytes |
|---|---:|---:|
| 5090 primary | 2,054 | 17,626,152,960 |
| Hot R9700 | 1,855 | 15,949,117,440 |
| Cold R9700 | 3,771 | 32,461,424,640 |

After upload registration, B checks the actual byte budgets and validates all 40 layers, the
packed per-layer IQ stride and exactly one durable owner for each of 7,680 records. It then
takes the same checked pack and upload path as A. An invalid map or insufficient budget raises
`std::invalid_argument`; there is no fallback. Startup logs the selected policy and the actual
counts and bytes by role. An adaptive pair cannot use the fixed B policy.

The opt-in DeepSeek round diagnostic reuses existing stamp readback and aggregates each
pair forward's primary local expert span and each helper's exposed completion wait. It reports
p50/p90 by `(rows, width)`, with invalid and overflow counts. The ordered hot/cold waits are
observed on the CUDA clock, not independent GPU service times; the primary span includes the
shared and local routed experts and their launch edges. A missing HIP split48 stamp does not
invalidate the CUDA-only histogram. Speed ABBA starts run without device timing diagnostics;
separate short starts collect attribution. The existing speculation JSONL supplies whole-round
timing, actual C/K, and token publication in both modes.

## CPU verification

- Configured against the `/build/deepseek-merge` Release settings (CUDA 13.1 `sm_120a`, HIP
  `gfx1201`, warnings as errors). `-j 8` builds of `ninfer-serve`, the map/placement test, P5,
  and the DSpark parity executable succeeded for OFF and ON. The two server binaries contain
  their respective startup map identifiers.
- The CPU `ninfer_deepseek_v4_1_flash_expert_placement_test` passed in both builds, with no
  artifact passed. The static case checks the exact fit through the ownership packer and
  rejects overlap, missing ownership, a wrong codec stride, and an undersized cold budget.
- The generator reproduced the checked-in header exactly from the supplied `owners.csv`.
  Both Python generator tests passed (bit/stride layout and malformed inventory); `py_compile`,
  Ruff, and a synthetic JSONL summary check passed for the harness and affected Python tools.
- `clang-tidy 22.1.8 --changed 04576f5fa`: **0 diagnostics, 0 failed runs** for each build.

Remaining evidence is hardware-only: real startup headroom and pack/upload, stamp validity
and instrumentation cost, live prefix reuse and actual C/K occupancy, throughput, acceptance,
and quality. The harness flags early finishes, shape drift, reuse misses and recovery rather
than silently calling them matched performance cells. No projected gain from the archived
analysis is reported here as measured.
