# S33 — DeepSeek bounded replay on the helper pair

Implemented on `deepseek-s33-replay-pair`. Full prefill is still the default; `--prefill-mode replay`
is opt-in with zero or two expert helpers. One helper remains unsupported for replay.

- `981e8c9f9` — runtime, cancellation, telemetry, contracts and tests.
- `1934ffc9d` — aligned quality comparison, state taps and matched decode control.

Both commits passed the normal hooks. The worktree is clean; nothing was pushed.

- The encoder and 128-column decoder tail use separate durable-only DMA rounds. Each phase
  numbers tickets per bank, with absolute layer tags and no traffic for absent banks. Per-column
  Hot/Shared/Cold addition order and CUDA/HIP ring-reuse fences are preserved. A partial enqueue
  fatally aborts every started mailbox before draining; exceptional exits also fence CUDA staging.
- Every completed tail commits DSpark, including system-prefix boundaries. A completing Engine
  step is revocable: it stages P−1 pending pairs and Engram history, promotes the completed rings
  only on acceptance, and rewinds or closes on cancellation without resolving the sample.
- Request JSONL and parity summaries expose host Engram, full-forward/encoder/tail, exposed CUDA
  helper-acquire and settlement timings. Parity records the real owner map digest and full input
  token history; state taps cover all layer-20 compressed rows and keys and the live decoder and
  DSpark tail rings.

## CPU verification

The main build is `/build/deepseek-s33`, Release, CUDA `sm_120a`, HIP `gfx1201`, compiled static
owner map enabled. Builds used the `ninfer-builder-dual-gpu` container, `nice -n 19`, `-j 4`, and
waited for other builds. The three GPU visibility variables were empty for builds and CPU tests.

- `ctest --test-dir /build/deepseek-s33 -L '^cpu$' --output-on-failure`, including
  real-vocabulary scripted completing-step cancellation,
  sparse helper lifecycle/schedules and synthetic PCI topology: 27 passed.
- CLI/serve options, request telemetry, metrics, and OpenAI, Anthropic and Responses schema
  fixtures: 7 passed. CLI and serve help advertise zero or two helpers and default full.
- Clang-tidy 22.1.8 with `--changed e77e2521e -p /build/deepseek-s33 -j 4`: 188 translation
  units, 0 diagnostics and 0 failed runs. The final Forward and fault-fixture sources also passed
  a whole-file check. `git diff --check` passed.
- Separate no-HIP startup preflight under `/build/deepseek-s33/nohip-preflight`: 1 passed.
- Python reference tests: 11 passed, 4 skipped (local optional `ml_dtypes`/`regex` absent).
  `py_compile` passed. Synthetic fixtures confirmed a valid 160-position quality run, rejection of
  shifted positions, wrong history, different ownership and a per-length threshold violation;
  the state checker rejected a zeroed layer-20 row before the tail. The independent DSpark
  projection read the real companion weights and produced finite nonempty rows on CPU.

## GPU qualification pending

No GPU test, profiler, sanitizer, real inference, or speed measurement ran. [RUN.md](RUN.md)
contains the 55–60 minute isolated GPU run, with CPU preparation ahead of the reservation:
transport/fault and Program/Engine gates, pair full/replay KL/top-1 and state taps, served 2K/16K/64K
TTFT/prefill and C1/C8 decode on one fixed owner map. Pair quality, state math on hardware and
performance remain unqualified; the default is unchanged.

## Follow-up 1

`dc90b4170` addresses the P2/P3 findings in [CODE-REVIEW.md](CODE-REVIEW.md). The GPU runner
holds the 5090 queue lock and R9700 coordination lock through host device/process checks,
container port checks, execution and descendant cleanup. It enforces a deadline within the
60-minute slot and fails on skipped or missing test names. The runbook includes an uninstrumented
full-path control against `e77e2521e`, with cache-writing capture and actual P−1 rewind. Tier
qualification is explicitly behavioral, and the designated DSML cases require a system-prefix
hit.

Sparse DMA initialization is on the test stream. A separate fault fixture checks that a seal
failure with a CUDA acquire queued and no Cold response aborts and settles both mailboxes
before the watchdog. The arithmetic fixture checks full-width sparse maps for Hot-only and
Cold-only layers with order-distinguishing inputs. Detailed prefill timings are opt-in; default
full does not timestamp acquires or copy/reduce timing data. A cold checkpoint uses the existing
prefill settlement and stays unpublished until acceptance. Only replacement of an existing
checkpoint needs a second settlement to preserve the cancellation rewind target.

Verification was CPU-only in `ninfer-builder-dual-gpu`, with all three GPU visibility variables
empty: HIP-enabled `-Werror` build of `/build/deepseek-s33` (one build at a time, `nice -n 19`,
`-j 4`), 27 CPU-labeled tests with the real vocabulary and seven serving/schema tests passed.
Clang-tidy 22.1.8 `--changed` analyzed 185 translation units: 0 diagnostics, 0 failed runs.
The commit hooks passed. CPU smoke checks covered occupied-port rejection, descendant cleanup
including TERM-to-KILL escalation, and served comparison pass/inconclusive/missing-cell results.
No GPU tests, sanitizer runs, or full-path timing comparisons ran; hardware qualification is
pending.

## Follow-up 2

`35781db40` addresses [RECHECK.md](RECHECK.md). The S33 launcher uses one host-entry deadline
for handoff and Docker wait. Its independent container holder tears down the `setsid` gate group
with TERM then KILL and reports a surviving child immediately while retaining both locks. The
served stages verify a run-unique model ID over direct loopback and shut down the launched server
via pidfd. C4 follow-ups keep the tool definitions, require a text answer without a new call, and
check VRAM reuse of the held turn beyond the measured system prefix. Decode comparisons check
paired output counts and the entire K mix before treating a cell as comparable. Helper wait scratch
and acceptance timing are opt-in; the uninstrumented cold-capture and P−1 rewind control uses TTFT.

CPU-only verification with all GPUs hidden in `ninfer-builder-dual-gpu`: HIP-enabled
`/build/deepseek-s33` build (`nice -n 19`, `-j 4`), 27 CPU and seven serving/schema tests passed;
separate no-HIP startup test passed. Clang-tidy 22.1.8 `--changed dc90b4170`: 11 translation units,
0 diagnostics, 0 failed runs. Bash syntax, isolated Python compilation, diff checks, and normal
commit hooks passed. CPU smoke tests exercised the actual Docker lock handoff, group TERM/KILL,
post-KILL lock quarantine with early failure, bounded Docker wait, and proxy-free pidfd-managed
readiness with an incorrect model ID rejected. Synthetic decode cells rejected mismatched outputs
and a shifted K mix despite an unchanged dominant K fraction.

No GPU qualification ran. The S33 worktree does not yet contain `out/tmp-s33/gpu/`; prepare the
panel and reference inputs in [RUN.md](RUN.md) before reserving the GPUs.

## Follow-up 3

Ready for the GPU window as of 06:55 CST. `2f8873fd5` replaces the privileged idle check with
host-side NVIDIA and R9700 telemetry sampled for five idle seconds under both locks. No GPU
query or gate ran during this CPU-only preparation. Start from this worktree after the production
reservation is released and S32 is qualified:

```bash
python3 -I out/tmp-s33/gpu_run.py
```

- All 18 token panels are staged in `out/tmp-s33/gpu/panels/`. The archived S20 panels and oracle
  IDs did not match S33. No local CPython 3.12 checkout was found in the allowed search paths;
  panels were generated from the official CPython 3.12.12 sources unpacked under `out/tmp-s33/gpu/`,
  using `.venv-ninfer-r9700-py311` (NumPy and `regex`). No model data was downloaded.
- `out/tmp-s33/gpu/ref/split4146.{exact,ref_fp8}.npz` are ready. After the timing trial, the two
  4,146-token forwards took 940 and 1,087 seconds in `$HOME/ai/venv`, at `nice -n 19` with eight
  workers and single-threaded BLAS. Both files match the staged token IDs and the 128 tail
  positions, and contain finite, nonempty state rows at the required shapes. The reference-envelope
  gate remains required.
- Rebuilt only the S33 gate targets from `35781db40` with all GPUs hidden (`nice -n 19`, `-j 4`);
  the launch commit changes no compiled sources. `/build/deepseek-next/apps/ninfer-serve` is the
  `e77e2521e` integration build, with only plan edits on `deepseek-next` since then. Both builds
  are Release, `sm_120a`, HIP `gfx1201`, with static owner map `same_layer-be5b9edda07bdaee`
  present in their binaries. Ninja reported no remaining work on the required targets.
- `--dry-run` passed in the builder with all GPUs hidden: loopback port 18082, all inputs and
  executables, comparator imports, and the exact 10-test CTest inventory. Mocked idle counters
  verified thresholds, reset and timeout; a bound loopback socket was rejected. Three focused CPU
  CTests, Bash syntax, isolated Python compilation, diff checks and normal commit hooks passed.

Actual GPU idleness, transport, state/quality and served performance remain to be checked in
this run; none are qualified by the CPU preparation.

## Follow-up 4

`147087d65` fixes all three P2s in [RECHECK2.md](RECHECK2.md). Ordinary prefill time includes
acceptance's deferred checkpoint copy, pending-state promotion and device settlement even with
phase logging off. Acceptance takes clock readings only when replacing an existing checkpoint.

The GPU launcher requires fresh, complete idle samples about once per second spanning at least
five seconds. Busy, incomplete or late telemetry breaks the streak. NVIDIA and sysfs reads run
in a separate host worker holding both locks. The launcher fails without Docker handoff if the
30-second preflight or absolute deadline expires; the worker and any outstanding NVIDIA query
retain the locks until they exit.

CPU-only verification with all GPUs hidden: rebuilt the HIP-enabled static-map S33 gate targets
in `/build/deepseek-s33` in one `nice -n 19`, `-j 4` build. All 27 CPU CTests and the three
OpenAI/schema, request-log and serving-metrics tests passed. No CPU test drives the actual
checkpoint device settlement. Clang-tidy 22.1.8 `--changed` checked nine translation units with
zero diagnostics and zero failed runs. Bash syntax, isolated Python compilation, the 10-test
inventory dry run, diff checks and normal commit hooks passed. CPU simulations verified idle
streak resets and deadline failure without handoff or early lock release for blocked sysfs and
NVIDIA probes. No GPU query or qualification gate ran. The start command and prerequisites in
[RUN.md](RUN.md) are unchanged.

## Follow-up 5

`70458afc7` fixes the decode mailbox timestamp failure. In the test's sealed Split48 Hot-bank
case, the fused publisher cannot release a request word but wrote a nonzero `publish_end` anyway.
That violates the unchanged test's zero sentinel for a blocked publication. Both the fused branch
and the assertion are present at the pre-S33 base `e77e2521e`; S33's opt-in acquire detail is
prefill-only and does not account for this mismatch. The reported pre-S33 pass was not reproduced.

Both decode publishers now write zero when the seal blocks publication, clearing any prior stamp
rather than presenting a false timing origin. Successful publications and acquire timestamps are
unchanged, including a fresh publication and zero acquire wait for SKIP. The test is unchanged.

With all GPUs hidden, the HIP-enabled static-map gate targets in `/build/deepseek-s33` rebuilt
in one `nice -n 19`, `-j 4` build. All six affected CPU CTests passed. Clang-tidy 22.1.8
`--changed` checked 61 translation units with zero diagnostics and zero failed runs. Diff checks
and normal commit hooks passed. No GPU test ran; the failing gate still needs a GPU rerun.

## Follow-up 6

The rerun after `70458afc7` passed the pair-partition GPU tests but stopped in the mailbox test
at “selected expert IDs and rank order,” after its bank packet checks. The ranked fixture has a
stream-ordering bug, not a stale rank expectation. Blame and `git log -S` trace its ID/weight
poison fills to `9d4a113a0`, present on both `deepseek-next` (`f034b6a1b`) and the deployed
`04576f5fa`. The fills are asynchronous on the legacy stream; the graph launches on the
nonblocking compute stream. A late fill can clobber the global ranks after the fused publisher
writes them, while both helper packets remain correct because each CTA packs from shared ranks.

S32 (`85f093d62`) keeps real IDs on helper-mode padding columns; the separate router in this
fixture passes no positions, so that change does not affect its expected ranks. Neither
production revision has the fixture race: production does not poison the rank buffers and
routes and consumes them on the same compute stream. No wrong-expert routing or rank-order
change in production was identified for this failure.

`21dff7ef7` waits for the fixture's legacy-stream uploads and resets before each graph replay;
the exact assertions and production code are unchanged. With GPUs hidden, only
`ninfer_iq_pair_mailbox_test` was rebuilt in `/build/deepseek-s33` (`nice -n 19`, `-j 4`). The
pair partition and pair mailbox CPU CTests passed, as did clang-tidy 22.1.8, `git diff --check`
and the normal commit hooks. The CUDA rank assertion was not rerun; the GPU gate must confirm
that the ordering fix resolves the observed failure.

## GPU qualification, 2026-12-15 07:35–07:47 CST (run 4, HEAD 23fd0ae28)

Pair 5090 + hot 03:00.0 + cold 16:00.0, static owner map `same_layer-be5b9edda07bdaee`.
Runs 1–3 stopped on test defects fixed in 70458afc7 (sealed-slot publish stamp), 21dff7ef7 (fixture stream
ordering) and 23fd0ae28 (full-mode SSD control expects the fingerprint rejection).

- Gate 1, transport and arithmetic: all 10 CTests passed, including sanitizers.
- Gate 2, Program and Engine (`--prefill`, `--kv-tiers` with replay): PASS.
- Gate 3, quality: **FAIL on code2k** — mean KL(full‖replay) 0.103 (limit 0.025), p99 0.95, max 1.21, top-1 90.6%
  (limit 95%); first position KL 2.2e-6. Passing panels: code4k 0.00013 / 100%, code8k 0.0015 / 100%,
  code32k 0.018 / 96.9%, code100k 0.0025 / 96.9%. Replay prefill 3,181 (4K), 3,404 (8K), 3,355 (32K),
  3,550 (100K) tok/s.
- Gates 4–5 (uninstrumented full-path control, served ABBA) did not run.

Replay remains opt-in and unqualified.
