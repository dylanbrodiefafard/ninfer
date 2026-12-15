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
pair forward's primary local expert span and CTA 0's ordered CUDA acquire spans. It reports
p50/p90 by `(rows, width)`, with invalid and overflow counts. These acquire spans are not
whole-grid stalls, helper service times, or per-card critical-path measurements. The primary
span includes the shared and local routed experts and their launch edges. A missing HIP split48 stamp does not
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

## Fixes

- Pair startup logs the actual durable record counts and packed bytes for each role at each
  layer. The driver and summary reject missing or mismatched layers against the ranked M0
  training inventory preserved by B, even when the map label and role totals match.
- The quality runner supplies P5 with twelve flat positional files per panel, runs code and
  prose separately, and propagates failures. The container workload inherits the two locked
  host file descriptions, so loss of the Docker client does not release its reservation.
- The runbook labels the hot and cold metrics as CTA 0's ordered acquire spans. Request
  decode tok/s uses API decode-token counts and is null without decode. The owner-map
  generator rejects duplicate headers, ragged rows, and malformed quoting.

Both `-j 8` configurations were rebuilt, the CPU placement CTest passed in each, and pinned
`clang-tidy --changed 04576f5fa` reported 0 diagnostics and 0 failed runs in both. CPU checks
also covered the generator's three tests and exact header regeneration, harness inventory and
decode accounting, stub quality gates (positional inputs and failure propagation), and a Docker
lock handoff with temporary locks (both survived client termination and released on workload exit).
No actual GPU gates or serving runs were performed.

## GPU result (2026-12-15 02:25–03:35 CST, pair 5090 + 03:00.0 + 16:00.0, production serving configuration)

ABBA (a1, b1, b2, a2) on `/build/deepseek-placement/{A,B}` at 0602f8329; B = `same_layer-be5b9edda07bdaee`, A =
ranked M0. Both arms started with identical per-layer inventories (2054 / 1855 / 3771 records). Matched decode round
p50 (both runs of each arm agree within ~1%):

| Cell | A round p50 | B round p50 | Change |
|---|---|---|---|
| code C1 K5 | 14.0 ms | 13.0 ms | −7% |
| code C2 K3 | 15.7 ms | 15.3 ms | −2% |
| code C3 K3 | 19.8 ms | 19.5 ms | −1.5% |
| code C4 K0 | 11.2 ms | 11.3 ms | 0% |
| prose C1 K5 | 15.3 ms | 13.9 ms | −9% |
| prose C2 K3 | 17.3 ms | 15.8 ms | −9% |
| prose C3 K3 | 21.8 ms | 19.6 ms | −10% |
| prose C4 K0 | 11.9 ms | 11.3 ms | −5% |

Prefill (75k warm, 4k/16k appends, 140k): A 2,220–2,416 tok/s, B 2,160–2,210 tok/s (−2% to −9%, largest on code).
Burst throughput moves with the adaptive K and sampled text (tokens/round differ by run), so round time is the
placement signal. Quality gates (P5 code and prose, 12 panels; DSpark greedy 128 steps) pass on both arms with the
same KL range (max 1.6e-3 B vs 1.3e-3 A on prose, top-1 1.0). Instrumented diag starts had 2–4 samples per shape:
not usable for per-card attribution. Verdict: B is a real but smaller decode win (0–10%, larger on prose) than the
model's +15–22% projection, at a small prefill cost; adoptable under the decode-first policy.
