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
