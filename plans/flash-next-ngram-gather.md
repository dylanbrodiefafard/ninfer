# Flash-Next draft-column n-gram gather off the critical path (plan, 2026-11-24)

This is a temporary plan for branch `flash-next-ngram-gather`, which is based on
`flash-next-round-gaps` (c27c7ebe6). It covers the host gather between graph A's `drafts_ready_`
and graph B's launch (`speculative_impl.h` → `PleRowFeeder::gather_proposals` →
`NgramTable::gather`). Remove this plan once Stage 2 has been measured and the result is folded
into `docs/maintainer/qwen3.8-flash-next-plan.md` ("N-gram read budget").

The evidence lives under `out/sol/gpu-train/ngram-gather/`. It comprises the first design
(`design.md`), a correctness review (`review-correctness.md`), an alternatives review
(`review-alternatives.md`) and the probe scripts in `tools/`.

## Diagnosis

### The gap is the gather minus layer 0

These are medians from the head-gaps traces (graph mode with cuda and osrt, helper on, NVFP4 KV,
4K prompts). All times are in µs.

| Cell | Window (A's GPU tail after the drafts_ready wake = layer 0) | Gather | Distinct page reads | Gap from A end to B start |
|---|---|---|---|---|
| C1 K5 | 159 | 399 | 32 | 255 |
| C4 K5 | 336 | 763 | 200 | 446 |
| C8 K3 | 453 | 826 | 207 | 380 |
| C12 K2 | 494 | 1245 | 375 | 749 |

- **Relation.** gap = gather + 13 − window.
- **What the gather is made of.** It is 44-86 µs of preparation and pool wake, then the I/O, then
  27-59 µs of replay and owner wake.
- **The figures are upper bounds.** osrt intercepts every `pread` and pthread call, so the gaps
  above are inflated.

### Keys: what can be read before the drafts exist

- **Anchor column.** Its keys depend only on committed tokens and are already prefetched at round
  end.
- **Draft columns.** Their keys hash draft tokens, which DFlash2 emits in one block at
  `drafts_ready_`.
- **PLE timing.** The PLE is injected before layer 1 (model mathematics), so layer 0 is the only
  overlap.
- **Rejected ways to get more overlap:**
  - Speculative key prefetch: history predicts only rows that are already cached, and drafter
    candidates arrive together with the drafts.
  - Moving the PLE, or other work, into the window.

### Drive

The SN850X, read with O_DIRECT and native AIO, has these burst floors:

| N (pages) | 1 | 32 | 100 | 200 | 375 |
|---|---|---|---|---|---|
| Burst floor µs | 87 | 242 | 416 | 605 | 863 |

- **Why.** NAND die collisions set the floor, and `io_submit` costs about 2.5 µs per read.
- **Today's pool is already close.** It sits within 5-25% of the floor.
- **io_uring is not available.** It returns EPERM under Docker's default seccomp.

### Reuse

On `long_tokens.i32`, 51.4% of row accesses are compulsory misses.

- **A larger LRU does nothing.** The miss rate is the same at 1M and 4M rows.
- **What reduces reads:** keeping a subset of rows resident in RAM, chosen by the row's stored
  FP16 scale. The scale tracks how often a row is used. Device row reads per token on the second
  half of the stream:

| Budget | 8 GiB | 16 GiB | 24 GiB | 32 GiB |
|---|---|---|---|---|
| Trigram-first suffix | 6.65 | 5.09 | 3.52 | 2.37 |
| Scale-ranked, best bigram share | 5.91 (0.60) | 4.25 (0.40) | **2.74 (0.30)** | 1.52 (0.25) |

The baseline is 8.22. At 24 GiB, every bigram share in [0.20, 0.40] gives 2.74-2.86. The sampling
error is ±0.07. The evidence is a single 110K-token document.

## Build order

1. **Stage 1a.** A leaner gather; contract-neutral.
2. **Stage 2.** A scale-ranked resident tier, opt-in with `--ngram-ram-capacity`; this is a
   contract change.
3. **Measure.** Then decide on Stage 1b.
4. **Stage 1b is deferred.** It is the native-AIO reader. Once Stage 2 exists it is worth at most
   11 / 49 / 0 / 101 µs per round at C1 / C4 / C8 / C12.

The drafts_ready early wake is out of this branch: `flash-next-round-gaps` owns it and its 45-60 µs.

## Stage 1a: a leaner gather (no contract change)

### 1. Prefetched lookups

`fetch` computes every access's set and resident slot in a first pass, issuing software prefetches
for the way metadata (and, in Stage 2, the bitmap and rank words). It compares and copies in a
second pass. The 320-576 dependent DRAM misses of today's loop become overlapped loads.

### 2. Recency replay deferred only for decode gathers (`gather_proposals`, and `gather_now` through it)

**Before.** The exact LRU replay copies each record out of the caller's `out` (`cache_touch`).
Deferring it as it stands would read freed or out-of-scope caller memory (review B1):

- the anchor worker's stack array;
- `proposal_rows_` after a reallocation.

**Change.** The table owns the replay payload.

- A deferred gather also copies every non-resident accessed record into a table-owned replay
  buffer, at most 1536 × 162 B for a decode round.
- The replay applies at `NgramTable::settle()`. `PleRowFeeder::settle()` calls it after graph B
  (or the layer loop) has been launched, while the GPU runs. It also applies at the entry of the
  next table call, whichever comes first.
- Prefill-part and anchor gathers run on workers off the critical path and replay immediately.
- `out` is not referenced after `gather` returns.
- `pages_read()` stays eager, updated when the reads finish (review M4).

### 3. Pool wake without a mutex convoy

- **Publication.** The owner publishes a batch, then stores a 64-bit claim word of
  generation << 32 | next index with release ordering. It wakes min(requests, threads) workers
  with `std::atomic::notify_one`, or all of them with `notify_all`.
- **Claiming.** Workers claim requests by CAS on the claim word, accepting only their own
  generation. A worker that wakes after its generation has finished can therefore never consume
  or misattribute a request of a later batch.
- **Completion.** Each worker does an acq_rel increment of a finished count. The owner waits on it
  with `std::atomic::wait`.
- **Errors.** Failures go to a mutex-guarded `exception_ptr`, which is touched only on the error
  path.

### Failure contract (review M5)

- **Invariant.** After any sequence of gathers, the cache seen by the next lookup equals a
  sequential LRU over the non-resident accesses of all *successful* gathers, in order.
- **On failure.** A failed gather queues no replay. It may first apply an earlier gather's pending
  replay. It throws `std::runtime_error`, leaves outputs and history unspecified, and leaves the
  table usable.

## Stage 2: a scale-ranked resident tier (opt-in; contract change)

### Option

- **Name and default.** `--ngram-ram-capacity N` in MiB on the CLI, the server, the bench and the
  parity tool; `EngineOptions` / `ProgramOptions::ngram_ram_capacity_bytes`. The default is 0,
  meaning no tier. It applies to Flash-Next only; other targets reject it.
- **Parsing.** N is parsed as `std::uint64_t`, with a checked multiplication by 2^20.
- **Rejections (typed errors, review M7):**
  - a capacity below the tier's index;
  - a capacity above what the whole table needs.

### What it holds

- **The index.** A residency bitmap of 1 bit per row (40 MB) and a 32-bit rank per 64-row word
  (20 MB) map a resident row to a packed slot: slot = rank[w] + popcount of the lower bits.
- **The records.** Slots hold verbatim 162-byte records, so a single exactness oracle covers
  resident and SSD rows alike.
- **The memory region.**
  - Records live in an anonymous mapping aligned to 2 MiB with `MADV_HUGEPAGE` (review L5).
  - The region is not pinned or locked: the container's memlock limit is 8 MiB, and pinning would
    cost about 2 MiB of VRAM per GiB. Under host memory pressure, a swapped page costs a major
    fault on the critical path. This is documented.
- **Slot count.** S = (capacity − index bytes) / 162.

### Selection, a deterministic function of (file, capacity)

1. **Classes and quotas.**
   - Bigram rows are [0, head_offsets[8]); trigram rows are the rest.
   - The bigram quota is Qb = min(bigram rows, ⌊0.30 S⌋). The trigram quota is
     Qt = min(trigram rows, S − Qb). Any remainder returns to the bigram class.
   - The 0.30 share comes from the measurement above.
2. **Thresholds.**
   - Read one page every 512 pages of the body (about 25 K pages for the real table).
   - Build per-class histograms of |scale| (FP16 bits with the sign cleared, compared as unsigned
     integers).
   - Each class threshold t_c is the highest value such that the sampled share at or above t_c
     reaches Q_c / class rows. A quota of 0 admits nothing, and a full quota gives t_c = 0.
3. **Admission.** A sequential scan of the whole body admits, in row order, each row whose
   |scale| ≥ t_c while its class quota remains.
   - The scan uses 16 MiB O_DIRECT chunks, so a chunk covers whole 64-row words.
   - Eight scan threads read and count candidates in parallel. A ticket handed out in chunk order
     assigns each chunk its slot base and class admissions; the threads then copy and fill the
     bitmap and rank words in parallel.
   - Read errors stop the scan and throw.

### Lookup

- **Resident rows.** They are copied from the tier. They never enter the LRU or the replay, and
  never cause a page read.
- **Concurrency.** The tier is immutable after loading, so it is safe from any table-using thread.

### Where and when it loads (reviews M1 and M8)

- **Placement.** The tier loads at the end of the Program constructor, after the helper tail and
  expert residency have been allocated.
- **Memory check.** `capacity + planned caller host bytes` (the checkpoint images and the KV RAM
  tier from `ProgramOptions`) plus a 4 GiB margin must fit
  `min(MemAvailable, cgroup v2 memory.max − memory.current)`, both read through a new shared
  `available_host_bytes()`. The error names every size.
- **The Engine adapter's existing check** (slab + RAM tier against MemAvailable) uses the same
  function and so becomes cgroup-aware.
- **The load is synchronous.** About 8-10 s for the 52 GB scan. With the current construction
  order nothing would overlap it (all expert loading precedes it), so an async barrier would only
  move a startup failure into the first request.

### Recommended capacities

These are the user's call at the launcher.

| Mode | Capacity |
|---|---|
| Helper mode | 24 GiB |
| Helper mode on a quiet host | 28-32 GiB |
| Without the helper | 0-16 GiB |

Second-stream validation of the 0.30 share (for example `parity_4x512`) comes before fixing a
default.

## Expected gap (µs/round)

These figures come from the review gap model. Because round-gaps already removes about 50 µs of
the window wake, the relevant baseline is "after round-gaps" (osrt-inflated, an upper bound).

| Variant | C1 | C4 | C8 | C12 |
|---|---|---|---|---|
| After round-gaps (baseline) | about 205 | about 396 | about 330 | about 699 |
| + 1a | 108 | 353 | 274 | 607 |
| + 1a + 24 GiB scale-ranked | 11 | 49 | 0 | 101 |
| + 1a + 32 GiB scale-ranked | 0 | 0 | 0 | 0 |

## Tests

1. **Byte-exact oracle (CPU, `test_ngram_table.cpp`).** Every gathered byte equals the synthetic
   record of its row.
   - **Tables:** the small table, plus a large synthetic table of a few thousand pages with a
     4-thread pool, so batches of up to 1536 accesses split across workers.
   - **Gather forms:** single-history and lane-batched; immediate and deferred replay.
   - **Page-read counts** are checked against an independent LRU model that skips resident rows.
2. **B1 under AddressSanitizer.** Gather with deferred replay into a heap buffer, poison and free
   it, then gather again and check the oracle, the model, and a later hit on the replayed rows.
3. **Resident tier.**
   - Full capacity: everything resident, zero reads.
   - A partial capacity: bytes against the oracle; resident count ≤ slots; per class, every
     resident row's scale ≥ the class threshold; rows on both sides of the resident boundary.
   - Rejected sizes: too small, more than the whole table, and more than the available memory.
4. **Fault cases.**
   - Truncation mid-gather (existing). Model unchanged afterwards; then a resident load from a
     truncated file throws.
   - Run once on the host with `TMPDIR` on ext4 (the containers mount `/ai` read-only),
     because O_DIRECT on ZFS completes inside the call.
5. **Feeder (`test_ple_feeder.cpp`, existing cases).** Plus `gather_now` with 1 lane and then
   12 lanes (`proposal_rows_` growth), then `settle()`.
6. **GPU (coordinator, after review).**
   - Engine and DFlash suites with the helper.
   - Greedy lanes-time identity, base against candidate at capacity 0 and 24 GiB.
   - Gap traces without osrt, and lanes-bench at C1/C4/C5/C8/C12.
