# Flash-Next startup: parallel direct reads and overlapped load phases

This plan is temporary. It belongs to branch `flash-next-startup-load` (from `e9e3baef5`). It
builds on the unmerged branch `flash-next-startup-time`: `3fc86ac81` adds the startup-phase log
and `ca08e4152` takes the helper checksum out of the upload lock. Inputs:

- `out/sol/gpu-train/startup/run-20261123-203129/`: three base and three candidate starts of
  the production command, with their `summary.txt`;
- `out/sol/gpu-train/startup/analysis.md`: the first read-only analysis;
- `out/sol/gpu-train/ngram-gather/`: the resident n-gram tier and its scan times.

Once the work merges, its stable content moves into
`docs/maintainer/qwen3.8-flash-next-expert-helper.md` §11.3 ("Streaming load") and into the
n-gram section of `qwen3.8-flash-next-plan.md`, and this file is removed.

## 0. Outcome

- **The bottleneck is the disk queue depth, not the R9700 link.** The expert record pass and the
  dense weights read with `O_DIRECT` at queue depth 1: one 64 MiB `pread` at a time. On this
  ZFS mirror that runs at 1.5–4.7 GB/s, depending on the file region. Six concurrent 16 MiB
  reads reach 5.9–6.7 GB/s (§2). The R9700 needs only 5.1 s for its 33.25 GB at its measured
  6.47 GB/s.
- **The candidate confirms this.** Its uploader change left `record-pass-seconds` unchanged:
  13.35–14.48 s, against 13.75–14.11 s for the base. The upload chain was not the bound.
- **The unlabelled time has three parts.** All three are host work that nothing overlaps:
  1. Model finish and the tokenizer frontend take 0.53 s.
  2. The record-pass setup takes 0.8 s: it registers the 4.74 GB tail store and allocates
     staging before the first chunk.
  3. After the pass, 2.7 s go to prefaulting and registering the 5.31 GiB checkpoint slab and
     the 12 GiB KV RAM tier (§1).
- **Projected ready time.** It falls from 26.2 s to about 15 s after S0–S5, and to about 13 s
  after S6–S8. With `--ngram-ram-capacity`, the tier adds about 3 s instead of 8.7 s (§4).
- **The real cap is ZFS's sync-read queue** (alternatives review): `zfs_vdev_sync_read_max_active`
  is 10 per drive, and at 8×16 MiB each 128K zio waits 8 ms in the sync queue but 0.36 ms on the
  drive. Six concurrent requests fill that queue; raising the cap (a host setting, §3 host
  options) would move the record pass's bound to the R9700 link (5.1 s), which makes S3
  required rather than optional.
- **Exactness is preserved.** Every record lands in the same place with the same bytes, and the
  helper's CPU-against-GPU per-record checksums are still verified. There is no new artifact
  format, no repacking and no host copy of a record bound for elsewhere.

## 1. Measured startup (production command, `--kv-ram-capacity 12288`, helper on, tier off)

Times are from `cand-1.log`, measured from "loading model". `flash-next-program` (18.840 s)
ends at "model loaded" (26.241 s), so the Program starts 0.53 s after "weights 100%".
`startup-phase` lines carry no timestamps. The 0.53 s and 0.8 s rows are therefore inferred from
that anchor and the labelled durations; S0 measures them directly.

| Phase | s | What it is |
|---|---:|---|
| device init | 1.24 | CUDA context |
| pre-weights | 0.64 | reader open, plan, device arena, 1.18 GiB mapped-host embedding pin, 4×64 MiB staging |
| dense weights | 4.46–4.98 | 5.97 GB at QD1 (1.5 GB/s in this region, §2) |
| model finish + frontend | 0.53 | views, `ExpertRecordSource`, tokenizer (12.8 MB JSON) and template |
| Program before the pass | 2.29 | n-gram open 0.07, helper ctor 0.19, Forward 1.98 (decode capture 0.29, spec capture 1.68), plan + place 0.04 |
| record-pass setup | ≈0.8 | tail store 4.74 GB prefault + `cudaHostRegister`, 11.9 GB fixed pools, staging, first 64 MiB read |
| record streaming | 12.4–13.5 | 50.3 GB at 3.7–4.1 GB/s; the helper's 33.25 GB rides along |
| after the pass | 2.73 | checkpoint slab 5.31 GiB + KV RAM tier 12 GiB (`register_planned_host`), route profile write |
| listening | 0.09 | |
| **model loaded** | **24.5–26.2** | |

The "3.6 s gap" between "weights 100%" and "experts 0%" is 0.53 + 2.29 + 0.8 s. The n-gram
resident tier (24 GiB) adds 8.66–8.90 s at the end of the Program constructor. The single 35 s
scan (`ident-cand-24576`) is unexplained. The table is read with `O_DIRECT` on ext4, so page
cache state cannot matter. Concurrent I/O on the root SSD is the likely cause. S0 logs the scan's
GB/s so a repeat is visible.

## 2. Device ceilings (host-only, read-only, 2026-11-24 07:07–07:15)

Conditions: the host was idle (load average below 1.5, 76 GiB free, GPUs idle). Every read used
`O_DIRECT`; the ARC miss counter did not move, so page cache and ARC played no part. The probe is
`out/sol/gpu-train/startup/tools/dioread.py`: N threads, each running `preadv` into its own region.

**Topology.**

- The 5090 sits on CPU lanes, Gen5 x16.
- NM790 #1 (`02:00.0`) sits on CPU lanes, Gen4 x4.
- Everything else shares the chipset uplink `00:02.1` (Gen4 x4): the SN850X (`05:00.0`), and,
  behind the second chipset, NM790 #2 (`0c:00.0`) and the R9700 (`13:00.0`).

**ZFS.** OpenZFS 2.4.1 kmod, with Direct I/O bypassing the ARC. The pool is a mirror;
recordsize 128K, lz4, `zfs_arc_max` 2 GiB.

| Read | Rate (GB/s) |
|---|---:|
| artifact dense range 0–5 GiB, 1×64 MiB (today's pattern) | 1.50 |
| artifact dense range 0–5 GiB, 6×16 MiB | 6.72 |
| artifact expert range, 1×64 MiB, by region (2 / 8 / 40 GiB) | 2.11 / 4.66 / 3.18 |
| artifact, 1×256 MiB | 3.28 |
| artifact, 2×64 MiB / 4×16 MiB / 8×16 MiB / 16×16 MiB / 8×64 MiB | 5.63 / 5.5–6.7 / 6.2–6.6 / 5.93 / 5.46 |
| **whole expert range (50.2 GB), 6×16 MiB** | **5.93 (8.47 s)** |
| per-drive split at 8×16 MiB (`zpool iostat`) | 3.36 + 3.37, ~25k IOPS of 128K each |
| n-gram table (SN850X, ext4), 1×16 MiB / 8×16 MiB / 16×16 MiB | 4.42 / 6.30 / 6.30 |
| artifact 8×16 MiB + n-gram 8×16 MiB together (12.9 GB each) | 5.37 + 4.43 = 8.86 combined |
| pinned host → R9700 (`out/sol/dual-gpu/phase0-report.md`) | 6.47 |
| host prefault `memset`, 6 GiB, 8 / 16 workers | 15.8 / 21.1 GiB/s |

**Consequences.**

- The record pass's floor is about 8.5 s. The disk sets it: 50.3 GB at 5.9–6.7 GB/s.
- The R9700 must sustain 33.25 GB in that time, about 3.9 GB/s of its 6.47.
- The 5090's copies of 12 GB (P plus warm mirrors) are negligible at Gen5.
- **Overlapping the n-gram scan with the record pass contends for the chipset uplink**, which
  carries NM790 #2's half of the mirror reads and all of the SN850X. Both scans together are
  bounded near 102.7 GB / 8.86 GB/s ≈ 11.6 s, against 16.8 s serialized at full parallelism.
- Disk reads travel upstream; R9700 H2D data travels downstream. The upload therefore does not
  share a direction with disk reads. This has not been measured jointly; §5 checks it.
- The dense weights fall from about 4.7 s to about 0.9 s at 6×16 MiB.

## 3. Design, ranked by seconds saved per unit of complexity

### S0. Timestamped phase log (land `3fc86ac81`) — 0 s, trivial

Each `startup-phase` line gains a monotonic offset from process start, and the scan logs its
GB/s. The unlabelled phases get labels:

- `model-finish`, `frontend`;
- `record-pass-setup` (up to the first chunk);
- `host-arenas`;
- `route-profile-write`;
- `ngram-resident-scan`.

### S1. Parallel direct reader in `src/artifact` — −3.5 s (dense) and the base for S2, medium

`Reader::stream` keeps its contract except ordering. It takes a list of `FileRange`s, a set of
`W × 2` pinned slots and `unit_bytes`.

**Chunking.**

- Ranges are cut into chunks of at most 16 MiB of whole units, with 4096-aligned sources. A chunk
  never spans two ranges.
- `W` workers (6) claim chunk indices from one atomic counter.
- Each worker alternates between its two slots. Before reusing a slot it joins that slot's
  previous `Completion`. It then runs `pread` and calls `consume(chunk, slot)` on its own thread.
- This replaces today's `std::async` per chunk.

**Contracts.**

- Delivery order is unspecified. Each chunk is whole units, and each byte is delivered exactly
  once.
- Short reads and range checks stay as they are.
- On failure:
  1. The first exception stops further claims.
  2. Every worker joins.
  3. Every pending completion is settled.
  4. The first exception is rethrown.
- Physical bytes are summed atomically.
- Progress stays on the calling thread. It waits on a condition variable with a 100 ms timeout
  and publishes the atomic delivered-byte count.

**Staging and constants.**

- `PinnedReadBuffers` holds 12 slots of 16 MiB, 192 MiB in total, against 256 MiB today. Each
  slot keeps its event.
- 6×16 MiB is the measured optimum: 6×16 MiB gives 5.93–6.72 GB/s, while 16 threads and 64 MiB
  chunks are slower. It is a constant, not an option.
- The reader uses threads with `pread`, not AIO. ZFS Direct I/O already splits each request into
  parallel 128K zios. What is lost is the idle gap between one stream's requests, and concurrent
  requests hide it. `io_uring` returns EPERM under Docker's seccomp.

**Materializer.** The `next` cursor assumes ascending chunks, so it becomes a binary search over
the sorted `CopyRange`s. Mapped-host `memcpy` of the embedding runs on the workers. Device copies
stay on `load_stream`, which is thread-safe; each slot's event covers its own copies
conservatively.

### S2. Record pass on S1 — −4.5 to −5 s, small once S1 exists

`ExpertRecordSource::stream` submits both record tensors as one range list, NVFP4 first. It
calls the sink on the worker threads; the sink contract is already concurrent-safe and
order-free.

The sink returns a `Completion` instead of calling `cudaStreamSynchronize(device.stream)` per
chunk, which serializes the workers on one stream. The completion records the slot's CUDA event
after its P and mirror copies, plus the HIP event from S3.

Destinations stay keyed by record index:

- `primary_slot` for P;
- bank offsets for H;
- `write_record` for T;
- mirror addresses for warm mirrors.

Delivery order therefore cannot change any placement or byte. The streaming time drops from 13 s
toward the measured 8.47 s.

### S3. Helper upload from the read slots — 0 to −2 s (makes S2 reach the disk bound), small–medium

`ExpertHelperUploader::add` copies each record into one of two private 16 MiB staging buffers
under one mutex. Its throughput has been estimated at 0.4–0.6 ms per 2 MB record, roughly
3.3–5 GB/s. S2 needs 3.9 GB/s, so this is marginal.

**Change.** The CUDA-pinned read slots are also registered with HIP once (`hipHostRegister`).
Phase 0 registered an 8 GiB CUDA-pinned allocation with HIP in 0.44 s; 192 MiB is negligible.
`add()` then works directly from the slot:

1. It computes the CPU checksum on the calling worker, outside the lock.
2. Under the lock, it enqueues `hipMemcpyAsync` from the slot and the GPU checksum kernel, and
   records a per-slot HIP event.
3. It returns that event, which the chunk's completion joins before the slot is refilled.

**Effect.** This removes 33 GB of host `memcpy`, the staging lanes and their waits.

**What stays.** `finish()` is unchanged: every CPU checksum must equal its GPU checksum, and
destinations must be disjoint.

**Contract change.** The source span must stay valid until the returned completion, instead of
until `add()` returns. Section 11.3 of the helper doc changes with it.

**Fallback.** If dual registration were refused at runtime, startup fails with that error rather
than taking a second path. `ca08e4152` is the measured alternative to fall back to in the design,
not at runtime.

### S4. Caller host arenas allocated at load start — −2.6 s, medium

**Problem.** The checkpoint slab (`3 × lanes × continuation_bytes`, 5.31 GiB) and the KV RAM tier
(12 GiB) are allocated after the Program by `register_planned_host`. That is a parallel prefault
followed by a 4 KiB-page `cudaHostRegister`, about 2.6 s of serial tail.

**Change.**

- `construct_flash_next` starts an async task first, as the 27B path already does with
  `kv_ram_future`.
- The task checks the host budget for both arenas, prefaults them and registers them. The CUDA
  context already exists at this point.
- The task is joined before the Program's first device-memory measurement: before the State
  allocation, or at the latest before `plan_helper_fixed_slots` and
  `primary_only_slot_plan`.
- The arenas move into the Instance and then into `EngineProgram`.
- The slab size needs `continuation_bytes` before the State exists. State exposes it as a static
  function of the options.

**Consequences.**

- Their mapping cost is measured instead of predicted. `caller_host_mapping_bytes` and the two
  `check_host_registration` calls for these regions are deleted.
- The n-gram budget's `caller_bytes` term is dropped, because the arenas are already counted in
  MemAvailable.
- The fixed-expert budget grows by the unused registration margins, which may add a few slots.
  §5 pins the plan with `--expert-cache-bytes` for identity.

**Timing.** The task takes about 2.5 s: prefault at about 16 GiB/s, then registration. It runs
concurrently with the dense load, the model finish and the early Program, about 2.4 s after S1,
so at most a short join remains.

### S5. N-gram resident scan concurrent with the record pass — −5.7 s with the tier on, small–medium

**Start.** `Program` starts `load_resident` on a `std::jthread` right after `helper->place` in
the helper path, or after the Forward in the primary-only path.

**Budget check.** At that point the check covers the capacity, the exact tail-store and slack
bytes (known from placement), the transient read slots and the headroom. The caller arenas are
already resident (S4).

**Thread safety.** The table is safe without locking. The Forward is built, capture reads no
staging, the feeder is idle until the first request, and nothing between placement and the end
of the constructor touches the table.

**Join and failure.**

- The thread is joined at the end of the constructor, and its exception is rethrown there.
- If the record pass throws, the jthread's stop token ends the scan at its next chunk.

**Result.** Thresholds and admissions are computed exactly as today, so the tier line is
unchanged.

**Projection.** Today the two run serially: 13.8 + 8.7 s. Overlapped, they are bounded by the
shared uplink at about 11.6 s for both. That is about 3 s more than the record pass alone.

**S5b, a product decision for the user.** Fill the tier after "listening" and publish it at a
gather boundary. Gathers return identical bytes from the file in the meantime; the LRU only
affects speed. Ready would then be the same with or without the tier. However, for about 9–12 s
the 52 GB scan would compete with decode-critical 4 KiB gathers on the same SSD. That is not
recommended by default.

### S6. Tail-store registration overlapped with streaming — −0.5 to −0.7 s, small–medium

The tail store's chunks are allocated by a task launched once the fixed pools and slots exist.
The sink's first tail write waits on a latch.

The registration's free-memory check stays exact. Streaming allocates no device memory, and the
caller arenas are already registered (S4), so nothing else allocates while the task runs.

### S7. Dense streaming overlapped with Program setup — about −1 s, medium (audit risk)

`materialize` splits into two steps: allocate and start streaming, then join.

The Program constructor up to the Forward runs meanwhile: n-gram open, State, Dflash, helper
constructor and graph capture. Capture uses `cudaStreamCaptureModeThreadLocal`, so the other
thread's copies are legal, and it reads no weight contents.

It requires an audit that the Dflash and `ExpertHelper` constructors launch nothing that reads
dense weights. Otherwise the join must move before them. Land it only if S0 shows the dense phase
still exposed after S1.

### S8. Frontend built concurrently with the dense load — about −0.3 s, small

The tokenizer and template parse runs on a thread from the already-read resources. The size of
the gain is to be confirmed by S0.

### Flagged, outside the production command

`--kv-disk-capacity` runs `Reader::tensor_content_identity` over every tensor at startup: about
56 GB at QD1 through a 16 MiB scratch, into one SHA-256. The estimate is 25–40 s; it has not been
measured. If the disk tier is used, the fingerprint can become a hash of per-tensor SHA-256s
computed with S1's reader.

That changes the disk fingerprint and invalidates existing disk caches, which the
no-compatibility policy allows. It is a separate task.

### Host-side options (no code; the user's choice)

- **Sync-read queue depth (best seconds per risk; put to the user).** Raise
  `zfs_vdev_sync_read_max_active` from 10 to 32 (`/sys/module/zfs/parameters`, then
  `/etc/modprobe.d/zfs.conf`), test first with one 4 GB `dioread.py` probe. It is global to every
  pool, including the HDD pools. Estimated −2.5 to −3.5 s on top of S1–S3: the pass becomes
  R9700-bound (about 5.3–5.8 s) and the dense weights about 0.5 s. Note the userland/kmod
  mismatch (tools 2.2.2, module 2.4.1): `zfs get direct` fails here for that reason, not because
  Direct I/O is unsupported.
- **Larger recordsize (recommended to test).** A dataset with recordsize 1M and compression off
  for the artifact may raise the per-drive rate above 3.3 GB/s at 25k IOPS. The bytes stay
  identical. It is unmeasured, because measuring needs a 56 GB write.
- **Larger ARC (rejected).** Raising `zfs_arc_max` to cache the artifact would double 56 GB of
  RAM on a shared host, and eviction would make it unreliable.
- **Moving the n-gram table (no gain).** The only other fast device is the ZFS pool that already
  carries the artifact.

### Rejected

- **Starting the record pass before graph capture with a predicted graph budget.** Placement
  would depend on a constant instead of the measured free memory, and a wrong constant fails
  startup. It saves at most 1.9 s.
- **Buffered or page-cache reads.** They give no persistent warm state (ARC 2 GiB) and double the
  memory.
- **Reading fewer n-gram bytes.** Ranking needs every row's scale, and the admitted 50% are spread
  over every page.
- **Multithreaded graph instantiation.** Capture is per stream, and driver serialization is
  unknown. Revisit with S0 data.

## 4. Projection (production command)

| Phase | Today | S0–S5 | + S6–S8 |
|---|---:|---:|---:|
| device init + pre-weights | 1.9 | 1.85 | 1.85 |
| dense weights | 4.7 | ≈0.95 | ≈0 (hidden) |
| model finish + frontend | 0.53 | 0.53 | ≈0.2 |
| Program before the pass | 2.29 | 2.3 | 2.3 |
| record-pass setup | 0.8 | 0.8 | ≈0.15 |
| record streaming | 13.0 | ≈8.5 | ≈8.5 |
| after the pass | 2.73 | ≈0.1 | ≈0.1 |
| **model loaded** | **≈26** | **≈15** | **≈13** |
| tier on (24 GiB): extra | +8.7 | ≈+3 | ≈+3 |

Implementation order:

1. S0.
2. S1 + S2 + S3, as one package (reader, record pass, uploader).
3. S4.
4. S5.
5. Measure.
6. S6–S8 only where S0 still shows exposed time.

## 5. Review resolutions (2026-11-24)

Reviews: `out/sol/gpu-train/startup/review-load-correctness.md` (no blocking finding) and
`review-load-alternatives.md`. Every finding is resolved in the design and the implementation:

- **H1, one unit per range.** `artifact::StreamRange{FileRange, unit_bytes}`; each chunk carries
  its range ordinal (`StreamChunk::range`), and the record source maps the ordinal to its codec.
  A unit-1 range chunks on absolute multiples of the slot size (1 MiB-aligned file offsets for
  the dense weights, so no ZFS record is read twice); a record range holds
  floor((slot − 4095) / unit) units per chunk (M5), so the request always fits its slot. The
  4096-byte alignment check stays on every request: with `zfs_dio_strict=0` a misaligned direct
  read would silently go through the ARC.
- **H2, HIP-borrowed slots on failure.** A throwing sink synchronizes the load stream and calls
  `ExpertHelper::settle_upload()` (poisons the uploader and waits for its stream). The slot
  completion waits for the CUDA event, then the HIP fence. The HIP registration of the slot block
  lives in the uploader, which `place()` builds; a guard in the Program (`UploadRelease`) ends it
  (joining the stream first) before the slots are freed, on success and on unwinds. A failed HIP
  wait there terminates, as `~ExpertHelperUploader` already did. `src/artifact` stays CUDA-only.
- **H3, S6 latch.** S6 is deferred (below), so no latch exists; the `kept()` validation stays
  before the pass on the constructed store.
- **M1, host coverage.** The Program ends construction with a host check that the headroom
  remains once every Program region exists, and the n-gram scan's check counts the tail store
  and slack it has yet to allocate.
- **M2, join point.** `EngineProgram` joins the arenas before the Program (before `State`), so the
  graph-memory measurement, the plans and `available_after_weights` see a settled device. The task
  binds the device. `State::continuation_bytes(DflashExecution)` is static, and `State` checks
  that it equals the image the bound objects pack.
- **M3, placement policy.** Automatic fixed-slot counts may grow by a few records (the unused
  registration margins of the two regions, about 8 MiB). This is placement policy, documented in
  `qwen3.8-flash-next-plan.md`; the identity run and the timing A/B use explicit
  `--expert-cache-bytes`.
- **M4, 27B path.** `artifact::materialize` is shared: the 27B build compiles, the materialization
  unit test now checks large multi-slot tensors (device and mapped host) byte for byte, and the
  GPU plan adds a 27B real smoke.
- **M5, worker binding.** Every consumer binds its device on the worker before CUDA calls.
- **M6, oracle through the record source.** `test_artifact_direct_stream_real` streams through
  `ExpertRecordSource::stream` and checks each record's SHA-256 against a sequential direct read
  of its tensor, with indices from the codec map by rank.
- **M7, S5.** S5 is helper-only (the primary-only path still scans at the end); the budget check
  runs on the constructor thread before the scan starts; `load_resident` takes a stop token in both
  phases and returns `std::nullopt` with no tier and its memory freed; the scan object is a
  constructor local whose destruction stops and joins the thread before `table_` dies.
- **L1, L2.** One contiguous 192 MiB pinned block (`PinnedReadBuffers::block()`), registered with
  HIP once inside `place()` before its measurement. `upload_record` returns the CPU checksum, which
  adaptive residency reuses.
- **L3.** Consumes run on the reading worker; raise the worker count if the measured pass stays
  above the disk bound.
- **L5, L6.** S0 is ported by hand with an end offset per phase; the base is re-measured at
  `e9e3baef5`.
- **L8.** No TSan build exists in this tree; the race claims rest on the unit tests and review.

**Implementation review** (`out/sol/gpu-train/startup/load-impl/review-impl.md`, no blocking
finding): the helper upload test scoped its uploaders so one HIP registration of the source
region exists at a time (H1); the end-of-construction host headroom check is kept on every
Program by design (M1, the coverage the arena check at load start no longer gives); an arena
failure surfaces at the join and an earlier error waits for the arena thread (M2, accepted); the
helper's fence count follows the slot count (L3); the heartbeat test requires the stream to stop
early (L4). An n-gram scan failure surfaces after the record pass (L1) and the static image size
is checked for the constructed DFlash mode (L2); both accepted.

**S6–S8 follow-up:** S0 on S0–S5 still showed exposed dense streaming and tail setup. S6
uses a shared future to publish the tail store after registration, its measured-memory check
and `kept()` validation. S7 overlaps the dense pass with Program setup; capture does not read
tensor contents, and the join precedes `ExpertHelper::place` and its `matrix_scales` read. The
primary-only path joins before the routed-record pass. S8 joins the frontend parser before
publishing the target; a parse error therefore surfaces only after the Program is built, which
wastes startup time on that rare failure but cannot hang. See the active
[Flash-Next expert-helper reference][helper-overlap] for this startup order. End-to-end
qualification of the follow-up is pending.

[helper-overlap]: ../docs/maintainer/qwen3.8-flash-next-expert-helper.md#113-streaming-load

## 6. Test plan

**Review before GPU.** Run a read-only subagent correctness review of each package's diff, then
fix its findings.

**Unit (CPU and ASan).**

- `test_ninfer_artifact_reader` and `test_artifact_materialization`:
  - unordered parallel delivery covers every byte exactly once, over several ranges with
    unaligned edges;
  - a short read, a read error and a throwing consumer each settle every completion and rethrow
    the first error.
- `test_expert_record_source`: every record exactly once, with its index-to-codec mapping, under
  a concurrent sink.
- `test_flash_next_helper_upload`: a borrowed source must stay valid until its completion; a
  checksum mismatch and a repeated ordinal must still fail.
- `test_ngram_table`: the resident load gives the same admissions when started on a thread, and
  a stop request ends it.

**Exact content (host-only, real artifact).** `test_artifact_direct_stream_real`: each record's
SHA-256 from `ExpertRecordSource::stream` must equal the SHA-256 of the same record read
sequentially with `read_bytes`, its index derived from the codec map by rank (M6).

**Startup identity (real artifact, dual container, both GPU locks).** Base `e9e3baef5` against the
candidate, with the production command plus explicit `--expert-cache-bytes`. That pins the
fixed-slot plan against S4's measured mapping. Both use the same route-profile input. Required:

- byte-identical `expert-helper tiers` / `layer=` / `mirrors` lines;
- `checksum=ok` with the same `records=` and `bytes=`;
- `verify_helper_mirrors()` passes (with-helper Engine test);
- the same `n-gram resident tier` line with `--ngram-ram-capacity 24576`;
- the forced-512 greedy output byte-identical to the base (as in `ngram-gather/gate2.sh`).

**Engine suites.**

- `./scripts/run-unit-tests.sh --fast`.
- `--real` helper-on: feeder, with-helper, dflash-program, dflash-engine and dflash-masks.
- The helper-off suite as well, because the materializer and the primary-only record pass change.
- A 27B real smoke (load plus a short greedy request), because the materializer is shared (M4).

**Startup timing A/B.** Use `measure-startup.sh`, with the base `/build/serve-e9e3` against the
candidate:

- run 3+3 interleaved on port 8012, then 3+3 with `--ngram-ram-capacity 24576`, both with the
  same explicit `--expert-cache-bytes`, so placement is comparable (M3);
- take both locks and check `free -g` and an idle GPU first;
- budget about 30 min.

Report the S0 phase table, `record-pass-seconds` and "model loaded". Targets:

- model loaded: mean at most 16 s with the tier off, and at most 19 s with it on;
- `record-pass-seconds` at most 9.5 s;
- no change in the placement lines.
