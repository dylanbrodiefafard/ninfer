# S31: served placement and pair load balance

The candidate packs both R9700 banks to their usable byte limits and dispatches mirrored
experts per decode/verify layer. Durable residency stays static by default. The candidate is
not deployed; the pair Engine and served ABBA in [RUN.md](RUN.md) are the GPU gate.

## Why static residency with dynamic dispatch

The production baseline is the same-layer placement in `/build/deepseek-morning`, not ranked
M0. The archived [placement ABBA](../tmp-placement-ab/REPORT.md) measured 0–10% lower matched
round latency versus ranked M0 at C1–C4, with 2–9% slower prefill. That benefit belongs to the
baseline; it cannot be counted again. S12n's one-helper flex mirrors lost 0.4–4.5% in serving;
its P5 dispatch results changed sign with the panel and batch shape. S12o's adaptive pair
movement was CPU-qualified but lacks a clean served qualification; its earlier timing path
also discarded almost all samples. There is no established pair-adaptive production win.
Static helper copies let dispatch respond immediately without relocating durable records,
refilling over PCIe or depending on online timing stamps.

## Placement, packing and dispatch

- Compiled 866,638,775 age-weighted distinct hits from five serving starts on December 14–15
  local time. The newest start contributes about 67% of the weighted volume. Each start is
  counted once, with a 24-hour half-life relative to the newest selected snapshot. The header
  identifies the source files and the exact command. Same counts seed adaptive residency; its
  existing normalization uses a live lookup half-life, not the lifetime volume of the file.
- Keep the link-aware ranked solver for durable placement; don't move records just to balance
  bytes. In particular, pushing more mandatory traffic over Cold's x4 link would also affect
  DMA prefill, where mirrors cannot help. Spend independent post-reserve bank slack on the
  records that can relieve the most source service per encoded byte. Static banks may mirror
  Primary or peer records; adaptive helper copies remain peer-only for the movement contract.
  The one-pass startup upload stocks and verifies the extra slots from the same read buffers.
- An active expert is assigned once for all its columns. The existing GPU partition scans
  ranked prefixes in all six directions, charging distinct reads, first-packet overhead and
  actual compact columns. It minimizes the estimated slowest side among those candidates,
  keeping the durable layout on ties. It does not run a general assignment optimizer or use
  noisy online timing. Decode/verify still add BF16 Hot and Cold partials in that order in
  FP32, before Shared; prefill still uses durable records and its separate Hot/Shared/Cold
  order. Different assignments can change greedy trajectories.

The CPU packing case used the real GSQ-RCO Coder codecs and compiled prior, with a 17.63 GB
Primary budget and 32.80 GB **usable** per helper (decimal bytes; a production-like fixture,
not an observation of currently free VRAM):

| Bank | Durable bytes | Mirror bytes | Usable slack left |
| --- | ---: | ---: | ---: |
| Hot | 15,607,388,160 | 17,186,365,440 | 6,246,400 |
| Cold | 32,799,651,840 | 0 | 348,160 |

Hot copies 903 Cold records and 1,102 Primary records. Neither bank leaves enough usable space
for another 7,741,440-byte minimum record. Cold does not need mirror slots in this fixture:
durable records already fill its budget. VRAM reserved for helper service, registration and
allocation margin is excluded from these totals.

## Expected gain and limits

Expect the best opportunity in helper-limited prose and at sustained concurrency, where Hot
can take some of Cold's routed set without replacing the durable map on every traffic change.
A **low-single-digit served decode gain is a working expectation, not a measurement**. S12j's
archived replay projected about 5% code and 18% prose improvement to the *MoE branch* for a
water-fill model, not to the forward or end-to-end request. S31 uses a cheaper bounded search,
production already has a better starting map than the ranked M0 control, and partition work
and changed sampling/acceptance can eat the modeled savings. At C1 or in code, flat or negative
results are plausible. No prefill speedup is claimed; durable routing changed, so the gate
also measures prefill regressions.

## Verification

Build and tests use `ninfer-builder-dual-gpu`, `/build/deepseek-s31`, CUDA 13.1 `sm_120a`, HIP
`gfx1201`, Release `-Werror`, `nice -n 19`, and `-j 4`; all device visibility variables were
empty. CPU verification covers snapshot selection/discounting, packed ownership and mirror
eligibility, and exact dispatch/consumer masks against an independent prefix oracle.
`ctest --test-dir /build/deepseek-s31 -L cpu`: **28 passed, none skipped**, with the local
GSQ-RCO Coder DSpark artifact supplied for host-only inventory and tokenizer checks.
`clang-tidy --changed 3becf4495` (22.1.8) reported 0 diagnostics and 0 failed runs over 48 TUs.
The GPU runbook's offline preflight passed; synthetic telemetry exercised all ten ABBA cells
and correctly rejected an early-finish cell. No GPU workloads, production requests, or GPU
sanitizer jobs were run for S31.

## Brief 2

- The startup uploader can address and checksum only the packed stocked prefix. Adaptive spares
  remain allocated and budgeted, but are not startup upload parts. The CPU coverage test checks
  the exact prefix; the HIP fixture also checks that DMA leaves a spare tail unchanged.
- The real Engine tests surface early request failures while waiting for prefill or decode
  progress and fail locally on timeout. The paired suite runs serially, with static residency
  and replay+DSpark enabled regardless of the inherited environment.
- Both fused mailbox publishers now force Primary-to-Hot and Primary-to-Cold and check exact
  packet IDs, Primary inclusion and the FP32 joined result. Brief 2 also added a durable-only
  logit floor for real stocked copies; [Brief 3](#brief-3) replaces that criterion.
- The served comparison uses replay prefill and 2,970,000 KV tokens on both arms. The CPU packing
  fixture credits only one further 8 MiB reduction from the measured 2.99M replay allocation,
  giving 17,632,606,208 usable Primary bytes. Both the 17,626,152,960-byte control map and the S31
  static plan fit this budget. Actual startup headroom still needs the pair gate.
- Offline preflight confirmed the exact compiled IDs in the nominated server binaries: A is
  `same_layer-be5b9edda07bdaee`; B is `served-ranked-mirrors`. The gate also checks each live arm's
  startup ID before sending traffic, and uses its own non-production loopback port, 18083.

Rebuilt `/build/deepseek-s31` in `ninfer-builder-dual-gpu` with `nice -n 19` and `-j 4`.
With all GPU visibility variables empty and the local artifact available for host-only checks,
`ctest -L cpu` passed all 29 tests. Clang-tidy 22.1.8 `--changed 3becf4495` reported zero
diagnostics and zero failed runs across 54 translation units. Ruff, Python compilation,
`git diff --check`, and the gate's `--dry-run` passed. No GPU test, sanitizer, live server, or ABBA run was started; both static
qualification and adaptive hardware coverage remain pending.

## Brief 3

**Diagnosis: (b), the stocked-copy logit floor was not a valid oracle.** On the RTX 5090 and two
R9700s, S31 P5 used the failed gate's 16 teacher-forced random-token lanes (512 + 8 × lane prompt
tokens, 16 decode steps), GSQ-RCO Coder DSpark weights, replay prefill and 2,970,000 KV tokens. The
control disabled copies and used S31's supported interleaved Hot/Cold placement: exactly the
same 2,486 Primary records and 2,598 durable moves between the helpers. Scoring the same 176 rows
(the 11 decode steps in which the copy arm sent a Primary record), both versus ranked durable-only:

| Comparison | Top-1 | Mean KL | Max KL | Max absolute logit delta |
| --- | ---: | ---: | ---: | ---: |
| Ranked stocked dispatch vs. ranked durable | 159/176 (90.34%) | 0.01554 | 0.6361 | 6.75 |
| Interleaved durable vs. ranked durable | 154/176 (87.50%) | 0.02524 | 1.3518 | 9.3125 |

The stock-free control diverged more even though no Primary record changed sides. Both assignments
legitimately change which terms are grouped before BF16 rounding and FP32 join; the control
also changes the durable prefill split. It does not isolate BF16 rounding from re-association.
Ranked durable's mean top-token probability was 3.10%; its mean top-two margin was 0.548 logits
across the 176 rows, and 0.118 on the 17 stock-dispatch argmax changes. The old check failed even
at P5's rounded 95% top-1 floor (the source P3 floor was 96.4%).

**Replacement oracle.** P5 checks each bank's compact ID plane against the full router columns,
including stocked eligibility and cross-bank uniqueness. For every column carrying a copy, it
replays the exact A8 operands and route weights on the same helper using a scratch bank populated
by the expert ID's two artifact planes, not the service bank's slot offsets or address table.
The standalone Op has the same defined per-column BF16 result regardless of packet width; the
oracle is exact at that boundary and does not reuse the mailbox importer or response path. The
focused stage passed in 55 seconds: Hot/Cold sent **41 / 2** Primary-owned routes and matched
**3,572 / 2** copy-bearing BF16 columns bit-for-bit (including peer copies). Startup checked the
packed uploads and device table, while the original dispatch stage passed the exact mask,
compaction and Hot-then-Cold FP32 join tests under CUDA memcheck and racecheck. No inference math
or placement policy was changed.

`/build/deepseek-s31` rebuilt with `nice -n 19 -j 4` in `ninfer-builder-dual-gpu`; all 29 CPU
CTests passed with the local artifact and GPUs hidden. Clang-tidy 22.1.8 reported zero diagnostics
and zero failed runs on 47 translation units. Python compilation, the offline gate preflight and
the commit checks passed.

**Rerun `gpu_gate.py --run` when the hardware is available.** The earlier run ended before the
Engine and served ABBA stages. Brief 3 ran only the focused control and stocked-copy stage; it did
not run the full gate or touch production.
