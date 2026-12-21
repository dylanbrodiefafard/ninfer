# Engram metrics correctness review

**NO-GO for the advertised HIP-join measurement.** Document it as the host helper-join phase,
including CUDA status queries, or narrow the timing to the HIP synchronizations. The review found
no blocker in the successful lookup partition, graph integration, scrape safety, or exposition.

Reviewed `8592bf2c4` against `5bda55aba`, the result of
`git merge-base deepseek-1214-engram-metrics deepseek-1214-max-c2`. Scope: the DeepSeek 1214 pair
(5090 and two R9700s), adaptive DSpark, CUDA graphs, and concurrent Prometheus scrapes.

## Findings

1. **Release blocker: the helper histogram is not HIP-only.**
   `src/runtime/expert_offload/expert_helper_set.cpp:458–467,471–476` times both complete
   `join_checked` calls. Each active mailbox calls `cudaStreamQuery` before synchronizing HIP
   (`src/core/expert_mailbox.cpp:647–666`). The sample therefore includes two CUDA runtime
   queries and host coordination, not just the HIP joins as described in `docs/serving.md:1426–1428`
   and `src/runtime/expert_offload/expert_helper_set.h:226`. It correctly excludes the later
   CUDA synchronization (`src/core/expert_mailbox.cpp:671–683`) and the final Hot device bind.
   The broad metric name is suitable for the actual interval; align HELP, docs, and the API
   comment with that interval. Even then it is not isolated helper latency: a HIP stream can
   still be waiting for primary work. Do not add the gather and join measurements to estimate
   exposed stall.
2. **Low: the row-count contract omits the failure boundary.**
   `src/core/paged_row_store.cpp:608–616,683–687` records the issued pages and batch time even
   on I/O failure, then throws before publishing *any* lookup outcomes from that gather,
   including its hits. This is coherent for completed gathers, and the feeder makes such a
   failure Engine-fatal. Qualify `docs/serving.md:1416–1421` and the row counter HELP at
   `src/serve/metrics.cpp:1029` as completed gathers, not all attempted lookups. Do not classify
   unread records as if they had been returned just to match the attempted-byte counter.
3. **Low: the Engram identity comment is attached to the stats getter.**
   `src/targets/deepseek_v4_1_flash/impl/runtime/program.h:550–554`: move it back to
   `engram_identity()` and describe `engram_stats()` as a scrape-safe snapshot. Otherwise the
   added getters are `[[nodiscard]]`, counters use explicit 64-bit units, and I found no dead
   shipping path. The untimed helper call is still used by Flash-Next.

## Verified by inspection

- **Accounting.** For every successful gather, each input position selects RAM first, then row
  cache, else contributes exactly one entry to `misses_` (`src/core/paged_row_store.cpp:632–687`).
  Duplicated cold row accesses count separately; only the page requests coalesce. Each unique
  missed page in that batch accounts for 4096 bytes (`src/core/paged_row_store.h:28`,
  `src/targets/deepseek_v4_1_flash/impl/runtime/engram_feeder.cpp:237–245`). Startup reads do not
  use this path. The disk timer includes dispatch, page reads, and copying their records to host
  output through the last request completion, not miss sorting or cache replay.
- **Round scope and graph safety.** `engram_feeder.cpp:182–229` still queues the same two host
  functions on the same transfer stream. Capture registers the nodes; replay executes them.
  The clock brackets enclose only each host store gather (including its cache replay), excluding
  hashing, callback queueing, the gap between modules, and H2D. The owner observes the sum once
  after the existing compute join and feeder failure check in decode, verify, and DSpark
  (`program.cpp:941–949,1581–1585,1648–1651,1964–1967` in the same runtime directory).
  No new device work, capture node, stream wait, or synchronization call.
- **Scrape safety and format.** Feeder, store, and helper ownership are fixed after construction.
  The scraper reads only relaxed 64-bit atomics, not callback scratch, cache metadata, or helper
  state (`src/runtime/engine/concurrent_executor.h:413–415`, `engram_feeder.cpp:237–245`,
  `src/core/stall_histogram.h:12–36`). Serialized writers prevent lost updates in the histogram's
  load/store pairs. No torn scalar reads; count, sum, and lookup outcomes can reflect different
  instants. Bounds are inclusive from 1 µs through 1 s; exposition converts ns to seconds,
  accumulates bins, and emits `+Inf` equal to `_count` from the same snapshot. `to_chars` is
  locale-independent; scientific notation is valid for Prometheus numeric bounds. Families and
  labelsets are distinct and HELP/TYPE precede samples (`src/serve/metrics.cpp:550–564,594–603,
  637–676,1027–1044`).

## Cost and validation

- **Six new clock reads** per successful pair decode/verify round: four in the Engram callbacks
  and two on the serving thread for helper joins. Add two reads per nonempty disk batch (at
  most two batches, hence eight or ten reads on misses). There are two histogram observations,
  plus one per disk batch, each updating a bin and sum with relaxed atomic loads/stores. There
  are still three row counter RMWs **per gather**, not per row: the disk-row counter replaces the
  old total. No new hot-path mutex or allocation. Extending `RuntimeStats` does enlarge the value
  copied on the existing publication path (`include/ninfer/types.h:1181–1189,1265`,
  `src/runtime/engine/concurrent_executor.h:508–509,540–543`); it does not publish fresh histogram
  data there. Concurrent scrapes can induce cache-line traffic.
- **150–400 ns/round is a plausible rough budget, not a measured production range or a bound.**
  A pinned single-core Ryzen 9 7950X3D host microbenchmark (GCC 13.3, `-O3`, seven batches of
  200,000 iterations per case) substituted empty joins and simulated disk batches, kept the
  row-counter RMWs in both variants, and used the branch histogram code. Incremental median:
  **108 ns** without disk batches; **178 ns** with two simulated batches. The host-only test does
  not include callback-to-owner handoff, scrape contention, publication copies, runtime calls,
  or wall-time overlap with either GPU path. No production latency claim follows from it.
- Standalone CPU paged-row-store and metrics tests passed; `git diff --check` passed. The metrics
  test was run before I caught that it opens a short-lived loopback HTTP fixture, contrary to
  the no-server constraint. No inference server or GPU ran, and no production files were read.
  Checked host `MemAvailable` stayed above 81 million kB. CUDA/HIP execution was not tested.

## Re-check of `7e96d36fe`

**GO for the host helper-join phase metric.** Re-checked only the changes since `c8ffb6926`.
The renamed `ninfer_expert_helper_decode_host_join_phase_seconds` family, its JSON summary, HELP,
and the API and serving docs agree with the existing interval: through the final helper join
check, including CUDA status queries, HIP stream waits, and host coordination, but not the later
CUDA synchronization or Hot device bind. HIP can still wait on primary work; the sample is not
isolated helper latency or additive with Engram gather time.

The timer boundaries and error-handling order are unchanged. The timed helper phase still uses
exactly two clock reads and one histogram observation per successful round, with no new waits,
allocations, or atomics. The scrape snapshot, histogram units and buckets, graph integration,
and Engram accounting are unchanged. The two low findings were not re-reviewed.

The affected build and metrics test passed, as did changed-line clang-tidy and `git diff --check`.
The CPU-labelled run passed 23 tests; four skipped without an artifact, and the unchanged route
counts test failed on its stale `100 rounds` expectation (the tool emits `100 served rounds`).
The metrics test exercised the response handlers directly; the separate loopback test was
excluded. No GPU workload or server was started. Build `MemAvailable` stayed above 78 GB.
