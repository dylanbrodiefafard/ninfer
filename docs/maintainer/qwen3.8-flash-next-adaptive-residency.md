# Flash-Next adaptive expert residency

Design for adaptive placement of the 24,576 routed-expert records of `qwen3.8-flash-next/f3-fp8-nvfp4`
across the RTX 5090, the optional R9700 expert helper, host RAM and the `.ninfer` artifact on disk.
In helper mode it replaces the static three-tier placement of the
[expert-helper design](qwen3.8-flash-next-expert-helper.md) (§3, §11.1, §11.4). Phase 2 also applies
to the helper-off configuration, where the 5090 is the only card (§3.5). This document is the design
authority until the phases land. Each phase moves its settled contract into the expert-helper
document and `AGENTS.md` (§16); this file is removed when the last scheduled phase is qualified or
abandoned.

## 1. Objective, priorities and recorded decisions

The objective is **minimal decode and verification round time**. In rounds that are not split, a
layer costs

`layer = dense_5090 + max(local_5090, exchange + remote_R9700) + join`

and lane-split pipelined rounds (expert-helper §12) cost about
`max(busy_5090, busy_R9700 + exposed_exchange)` over the round. Residency decides which records
can run where. Balancing decides where a record that is resident on both cards runs.

Priorities, in order:

1. **Decode first.** Value, admission, eviction, movement and balancing optimize decode and
   verification round time. Only decode/verification lookups feed value counters.
2. **Prefill is opportunistic.** Prefill routes to whatever copies are resident and may balance
   among them. It never evicts an occupied slot, never starts, delays or consumes the link budget of
   a movement, and never changes durable placement. A long prefill can cost decode only what the KV
   contract already makes it cost: the lendable copies over the extents its reservation reclaims (§8).
3. **Reclaim never waits on movement I/O** (§4.4, §8).
4. **Outputs are deterministic per residency snapshot**, not across histories (§11).

User decisions (2026-11-22), recorded here:

- **D1.** Experts live in host RAM only when they do not fit on the cards because of the configured
  maximum KV. The expert RAM pool is pinned **once at startup**, sized from the configured maximum KV
  (§5), and holds the coldest records. At full KV every record still has a durable runnable copy and
  nothing stalls. Pinning all non-helper records (about 19–20 GB) is rejected.
- **D2.** No disk-only records: no route ever reads the disk, and no graph has a fault path.
- **D3.** Prefill numerics may depend on residency history.
- **D4.** An R9700 movement rate of about one record per decode round (40–50 records/s) is
  acceptable.
- **D5.** The expert RAM pool is registered with HIP as well as CUDA, for direct RAM ↔ R9700 DMA.
  This supersedes expert-helper §5's rule against HIP-registering store chunks.
- **D6.** Phase 2 also applies with the helper off.

The current offline placement (the compiled profile through `plan_expert_helper`) becomes the
**initial placement** only.

## 2. Evidence

Measured on this host: RTX 5090 (Gen5 x16), R9700 on PCIe Gen4 x4 behind the chipset, no P2P
between vendors, 124 GB host RAM, artifact on NVMe (`O_DIRECT` single stream 5.3 GB/s). Record sizes
are F3 **1,996,800 B** (22,993 records) and NVFP4 **2,764,800 B** (1,583 records)
(`kMoeF3RecordBytes`/`kMoeNvfp4RecordBytes`, `ninfer/ops/moe_expert_record.h`). All records total
50.29 GB.

**Offline counts mispredict live traffic.** A CPU analysis of the held-out Half-B census
(`out/sol/gpu-train/fable-l5-l3/runs/b-c*.counts.json`: p-less, adaptive DFlash, 800K NVFP4 KV)
against the compiled profile (`expert_helper_profile.h`) gives:

| Cell | Live lookups in compiled top-6,438 (P at 1M KV) | In the run's own top-6,438 (hindsight) | Set overlap | Live lookups in compiled coldest 1,950 (T at 1M) |
|---|---:|---:|---:|---:|
| C1 | 62.6% | 88.5% | 60% | 0.86% |
| C4 | 58.3% | 85.7% | 58% | 0.87% |
| C8 | 57.1% | 83.5% | 57% | 0.89% |
| C12 | 57.5% | 79.0% | 60% | 0.69% |

The profile itself predicts 71.1% for its top-6,438 and 0.10% for its coldest 1,950. The hindsight
column overfits short runs (270K–380K lookups each) and is an upper bound. A placement trained on
the other half gains only +4.7 to +6.7 points (fable L3). Most of the gap is therefore
**conversation-scale locality** (seconds to minutes), not a durable shift, so the fast cache layer
must be able to act across every 5090 slot (§7.1). With lendable slots available, mirrors and the
resident tail raise live local coverage to 74–88%. At high KV fill few lendable slots remain: about
1,000 at 8 × 100K reserved on a 1M pool (12 extents of 84).

**Marginal cost per unique expert lookup** (greedy fixed-K trace proxies, fable L3):

| Executed as | Cost per lookup |
|---|---:|
| 5090 from a VRAM slot | 1.6–1.8 µs |
| R9700 from its bank | 4.2–4.9 µs (+ wire: 5,200 B in, 5,120 B out per compact token) |
| 5090 from mapped RAM | ~42 µs (2.0 MB at 47–49 GB/s inside the expert kernel) |

**Critical side** (baseline `d611f6fe`, steady body layers): in rounds that are not split, the remote
branch is longer at C1 (92.5 against 56.8 µs per layer) and at C4 (257.5 against 107.8 µs); the 5090
waits in acquire for 14.0% and 30.5% of the round. In split rounds (C8 K3, C12 K2) the 5090 waits
only 7.2% and 7.1% and is about 93% busy. No fixed weight is right across cells.

**Prefill** (`out/sol/gpu-train/prefill-mirror/phase-a.md`): the R9700 is the bottleneck, and the
5090 waits for about 17.5% of a 16K prefill. Running resident copies locally projects +2.70% at 16K
and +2.45–3.53% at 64K with the current fixed-size DMA.

## 3. State and ownership

### 3.1 Locations and the coverage invariant

| Location | Memory | Durable | Read by |
|---|---|---|---|
| `G5d` | 5090 dedicated slot (VRAM outside the KV pool) | yes | 5090 expert Ops via `expert_table` |
| `G5l` | 5090 lendable slot (whole idle KV extents, `KvExpertExtents`) | no: KV reclaim drops it | same |
| `G5w` | 5090 window slot (helper off only, §3.5) | no: a prefill window borrow drops it | same |
| `GR` | R9700 bank slot | yes | HIP Op via the per-layer bank table |
| `RAM` | expert RAM pool slot (pinned once, mapped in CUDA and HIP) | yes | §4.2 inventory |
| `DISK` | the artifact's record span | backing store | movement engine only |

A record has at most one copy per location. **There is no master copy**: the artifact is the backing
store of every record.

**Coverage invariant (C).** At every round boundary, and at every instant for any record a queued
reader can name, every record has at least one durable copy (`G5d ∨ GR ∨ RAM`). Copies in `G5l` and
`G5w` are always duplicates of a durable copy ("clean"). No route ever reads the disk (D2).

**Durable-dual cap.** A *durable dual* is a record with two durable VRAM copies (`G5d ∧ GR`). It
takes durable slots without covering another record. Their number D is capped at `D_max`, and every
dual for balancing lives as a clean copy in a lendable slot. `D_max = 0` in phases 2–3. Phase 4 may
raise it only if its gate shows value; every unit costs one RAM slot (§5).

### 3.2 Single source of truth: the device directory

The authority is a residency directory in 5090 VRAM at fixed addresses:

| Array | Shape | Meaning |
|---|---|---|
| `slot_index` (exists) | I32 [512,48] | 5090 slot of r, or −1 |
| `expert_table` (exists) | I64 [512,48] | address the 5090 Op reads: its slot, its RAM address, or the codec tag only |
| `ram_table` (replaces `host_table`) | I64 [512,48] | tagged mapped RAM address, or the codec tag only (no RAM copy) |
| `remote_slot` (new) | I32 [512,48] | R9700 slot of r, or −1 (published copies only) |
| `remote_mask` (new) | U32 [48,16] | bit set iff `remote_slot >= 0` (what the partition reads) |
| owners, referenced (exist) | per 5090 slot | occupant code; −1 empty; −2 lent, reserved or out of range |
| `slot_kind` (new) | U8 per 5090 slot | Dedicated, Lendable or Window, fixed at startup |

Every directory transition is a **stream-ordered, device-checked transaction on the 5090 compute
stream**. The host decides, the device commits, and the host acts only on the transaction's feedback
(read through an event), never on its own prediction:

| Transaction | Device check | Effect |
|---|---|---|
| demand admit (in round) | candidate has a RAM copy (§4.3); victim slot empty or its occupant clean | GCLOCK and filter semantics otherwise unchanged |
| refill select / publish (boundary) | as above, plus the value check (§7) | places a clean copy in any slot kind |
| durable select / publish (boundary, §4.4) | dedicated slot; occupant clean; candidate's source is RAM | the candidate becomes durable in `G5d` |
| `borrow` (KV reclaim, window) | lendable or window slots only, whose occupants (C) makes clean | drops copies |
| `add_ram(r, a)` / `drop_ram(r)` | drop: r keeps `G5d` or `GR`, and no outstanding refill or durable reservation names r | edits `ram_table` (and `expert_table` when r has no 5090 slot); the feedback starts the reuse fence (§4.2) |
| `add_remote(r, s)` / `drop_remote(r)` | drop: r keeps `G5d` or RAM | edits `remote_slot` and `remote_mask`; the feedback licenses slot reuse |

The host shadow (`ResidencyDirectory`, target-owned) holds what the device does not see: the RAM pool
and R9700 slot free lists, reuse fences, the movement queue and the slow value counters. It is
updated only from feedback. The R9700 bank tables (U64 [512] per layer, read by the HIP graph at
execution) are a projection that the host writes on the helper's mailbox stream before the next
round's HIP graph launch, ordered as §4.4 specifies. Matrix scales on the R9700 stay
`FP32 [512][3]` per layer, indexed by expert id and resident for all 512 experts, so slot changes
move no scales.

Ownership follows AGENTS.md. Directory arrays, transactions and the partition are `moe_expert_cache`
and `moe_expert_partition` Op contracts. The shadow, value policy, movement engine and RAM pool are
Flash-Next Program code. Raw HIP copy, staging and event RAII stay in `src/core`.

### 3.3 Slot pools and graph stability

- **5090.** One F3 and one NVFP4 pool. Each addresses its slots through a device `slot_address`
  array of capacity `S_max = F_max + X`. `F_max` bounds the dedicated (and window) slots before
  capture (free VRAM after the KV pool and arenas, divided by the record size); X counts the
  lendable slots (F3 only). After graph upload, startup measures the real dedicated count F (the
  order of expert-helper §3 step 1, with the reserve corrected in 4d097fa3d). Entries `[F, F_max)`
  are permanently lent (owner −2). Graphs bake `S_max`, the pointers and the halving period by value.
  This removes the "helper graphs capture only flex slots" special case and pinned-P table entries.
- **Codec split.** Each card's dedicated bytes are split between NVFP4 and F3 slots once, at
  startup: the card's initial NVFP4 records plus 5%, capped at 1,583.
- **R9700.** The bank becomes two slot pools (F3, NVFP4) at fixed addresses, sized from the
  measured budget (the 4d097fa3d reserve after kernel warm-up, plus the HIP mapping of the RAM pool,
  §5). Tables are rewritten only between rounds, and the HIP graphs need no recapture.
- **Device-read policy inputs.** Balancer coefficients, the class rule (§6) and value weights live in
  a small device struct, written only at settled boundaries in stream order.

### 3.4 Program state machine

| State | Entered by | Allowed | Leaves by |
|---|---|---|---|
| Planning | Program construction | slot capacity measurement, initial placement, RAM pool pin plus CUDA and HIP registration | allocation done |
| Loading | streaming pass | each record copied once to its initial durable location, plus warm lendable copies; a CPU checksum of every record into a 196 KB table | coverage check |
| Validating | end of pass | directory read back; (C), table and slot consistency, residue counts per codec | Serving, or `StartupMemoryError`/logic error |
| Serving / Adaptive | first readiness | rounds; boundary transactions; movement within budgets | Draining or Poisoned |
| Serving / Frozen | `ProgramOptions::expert_residency = Frozen` | rounds and demand admission only (deterministic device state); no boundary moves, refits or λ updates | Draining or Poisoned |
| Draining | shutdown | no new moves; queued copies complete or are abandoned (copy-then-commit leaves the source valid); streams joined; abandoned HIP copies drain under their deadlines | destruction |
| Poisoned | any CUDA error, HIP error or deadline, helper failure | none: requests fail with the typed error | process exit or Program reconstruction |

**Helper loss.** `GR`-only records have no other runnable copy, so any helper failure poisons the
Engine, as today. There is no in-process CUDA fallback; recovery is a new Program.

**Disk errors** (EIO, short read, checksum mismatch) affect only the move being attempted. Its source
remains, (C) holds, and the failure is counted and logged as a typed `ExpertMoveError` in
diagnostics. After three consecutive disk failures, disk-sourced moves stop for the Program's life.
The record then uses the write-back paths, or stays where it is.

### 3.5 Helper off (D6)

The same directory and pool, with no `GR`. Durable locations are `G5d` and RAM. The RAM pool holds
the records without a dedicated slot at maximum KV (§5), instead of today's full 50.3 GB store.
CUDA-only prefill keeps its streaming windows. Their slot run is a separate `Window` slot kind of
the dedicated region and holds only clean copies, so a window borrow drops copies like a KV reclaim.
Window slots are not durable and do not reduce the residue. Window copies read `ram_table` (§4.2).

## 4. Data paths, readers and ordering

### 4.1 Paths and budgets

| Path | Mechanism | Time per F3 record | Shares |
|---|---|---:|---|
| DISK → RAM slot | `O_DIRECT` read of the 4 KiB-aligned cover into a staging entry, CPU checksum, CPU copy of the exact span | ~0.38 ms | NVMe with the SSD KV tier |
| DISK → R9700 | `O_DIRECT` into a staging entry, checksum, HIP H2D from its sub-span | ~0.38 + 0.31 ms | NVMe, x4 |
| DISK → 5090 | `O_DIRECT` into a staging entry, checksum, CUDA H2D | ~0.38 + 0.04 ms | NVMe, Gen5 |
| RAM → 5090 | CUDA H2D on the refill or durable stream | ~40 µs | Gen5 |
| 5090 → RAM (write-back) | CUDA D2H from a `G5d` or `G5l` copy, on the durable stream | ~40 µs | Gen5 |
| RAM → R9700 | HIP H2D directly from the HIP-registered RAM slot (D5) | ~0.31 ms | x4 |
| R9700 → RAM | HIP D2H directly into the RAM slot | ~0.31 ms | x4 |
| R9700 → 5090 | HIP D2H to staging, CUDA H2D | ~0.31 + 0.04 ms | x4, Gen5 |
| 5090 → R9700 | CUDA D2H to staging, HIP H2D | ~0.04 + 0.31 ms | Gen5, x4 |

There are no cross-vendor peer copies. **Every x4 transfer is chunked** into 256 KiB pieces. At
most one piece is outstanding, and the next is queued at the following settled boundary or after a
2 ms gap, so a per-layer mailbox exchange never queues behind more than about 40 µs of bulk DMA.
Phase 3 measures that gap at C1 (§13). HIP movement runs on its own **HIP move stream**, never the
mailbox stream or the mirror readback stream.

**Staging.** Four entries of 2,772,992 B each (the 4 KiB-block cover of an unaligned NVFP4 record span), 4 KiB-aligned, registered with both runtimes. They serve as the `O_DIRECT` landing buffers
and as cross-device staging. They replace the 1,996,800 B mirror readback buffer and any separate
bounce buffer. Each entry carries a CUDA event, a HIP event and a 30 s deadline, and is reused only
after every copy out of it completes. Host total is 11.1 MB.

**Rates.**
- **Gen5.** One lendable refill in flight (unchanged gate: zero demand misses in the latest round
  and no active prefill). Separately, at most 8 durable swaps per settled decode round (§7.1): about
  32 MB of copy-engine traffic, roughly 0.7 ms overlapped. Phase 2 measures its contention with
  in-kernel mapped reads.
- **x4.** One record in flight, at most one started per settled decode round, chunked as above
  (D4).
- **NVMe.** One read in flight. It yields to SSD KV tier restores and spills.
- **During prefill rounds:** nothing moves on any link.

### 4.2 Reader inventory for RAM addresses and the reuse fence

Every place that can read a RAM slot's bytes through `ram_table`, or through an `expert_table` entry
that names a RAM address:

| Reader | Stream | When | Covered by |
|---|---|---|---|
| `moe_experts` / `moe_experts_local_partial` mapped reads | compute | in round | compute event |
| demand fill `moe_expert_cache_fill(ram_table, fill_table)` | fill stream | in round | fill-stream event |
| next-layer staging: `moe_expert_cache_stage` candidates and its fill | fill stream | in round | fill-stream event |
| lendable refill mapped fill (`refill_select` source = `ram_table[code]`) | refill copy stream | boundary → next boundary | `join_refill` plus refill-stream event |
| durable swap H2D (RAM → `G5d`) | durable stream | boundary → later boundary | durable-stream event |
| CUDA-only prefill window copy (`moe_expert_cache_window`) | fill stream | prefill | fill-stream event |
| prefill local partial mapped reads | compute | prefill | compute event |
| RAM → R9700 H2D and write-back D2H into a RAM slot (writer) | HIP move stream / durable stream | movement | HIP event / durable event |
| `borrow` restoring `expert_ptr = ram_table` | compute | reclaim | address copy only; later readers above |
| warm start | startup stream | Loading | synchronized before Serving |

**Reuse-fence rule.** After `drop_ram(r)` commits on the compute stream, the host records an event E
on compute. The fill, refill-copy, durable and HIP move streams each wait on E and then record their
own event; any of them that never touched r may skip it. The RAM slot returns to the free list only
when all those events have completed (host poll at boundaries, no host wait). Every reader issued
before the transaction is ordered before one of them. Slot reuse also needs the slot's own writer
event, for its last write-back.

**Codec-only entries** (no RAM copy; the record lives only in `G5d`/`GR`):
- the fill, stage, window and refill Ops skip a candidate whose `ram_table` entry carries no address;
- demand admission takes such a record only on a hit;
- the partition never routes such a record to a mapped read, because coverage guarantees a slot or a
  remote copy.

The static `admit_eligible` and `local_eligibility` bitsets go away: demand-admit eligibility is
"`ram_table` has an address", read on the device.

### 4.3 Demand admission

GCLOCK and the TinyLFU filter stay. Candidates must have a RAM copy (§4.2). The victim must be an
empty slot or a clean occupant: lendable or window slots, or a dedicated occupant that still has a
RAM or remote copy. Sole-copy dedicated occupants are protected from demand and change only through
the boundary swap of §7.1.

### 4.4 Ordering of movement

- **Copy, then commit.** The destination copy completes before the transaction that makes it
  routable. The source stays valid until the commit's feedback arrives. An abandoned or failed move
  never breaks (C).
- **Separate reservations.** Lendable refills keep today's single reservation, its
  `refill_done_` event and `join_refill`, which KV reclaim joins. Durable moves (into `G5d`, `GR` or
  RAM) run on their own **durable stream** with their own events and reservations, never in
  lendable slots, and KV reclaim never joins them (H4). A durable reservation protects its dedicated
  slot (owner −2) until publish.
- **Adding a remote copy:** HIP H2D into a free R9700 slot, its event, then at a settled boundary
  the bank-table write on the mailbox stream before the next HIP graph and `add_remote` on the 5090
  compute stream before the next partition.
- **Removing a remote copy:** `drop_remote` at a boundary. Rounds are serialized and joined on both
  runtimes before their boundary, so no HIP reader of the slot remains once the drop is ordered
  before the next round. The slot is rewritten after the feedback.

## 5. Slot accounting and sizing

### 5.1 Formula

Each codec c is accounted separately. N_c is the codec's records, `S5_c` its 5090 dedicated slots
(window slots excluded), `SR_c` its R9700 bank slots, and `D_max,c` the durable-dual cap. Distinct
records with a durable VRAM copy number at most `S5_c + SR_c − D_c`, so (C) needs

`RAM_c = N_c − S5_c − SR_c + D_max,c + K_slack,c`   (helper on; `SR_c = 0` helper off)

`K_slack` is at least the RAM slots that moves in flight can hold at once: a swap writes its victim
back before freeing its incoming record's slot, and an R9700 demotion needs a landing slot. That is
8 Gen5 swaps + 1 x4 move + 1 disk move, so `K_slack,F3 = 10` and `K_slack,NVFP4 = 4`. Every pool
slot outside the residue is free or transient. Promotions cannot deadlock: each swap consumes one
slack slot and returns one. A swap waits whenever no slack slot is free.

`S5` and `SR` are measured at startup **at the configured maximum KV**: the KV pool reserves
`--kv-capacity` (auto: `max_concurrency × max_context`), and lendable slots never count. The pool
is therefore sufficient at full KV fill, and it is pinned once (D1). Startup fails with
`StartupMemoryError` when host RAM cannot hold `RAM_c` beside the RAM KV tier, checkpoint slabs,
mailbox, staging and the 4 GiB floor.

### 5.2 Sizing table (planning estimates; the startup log gives exact values)

Model: 5090 dedicated bytes ≈ 24.95 GB − 11,664 B × KV tokens (NVFP4 QSA page of 746,496 B per 64
tokens) − 0.13 GB per lane beyond 8. The model is calibrated on the two measured placements (P 24.2
GB at 64K, 13.3 GB at 1M, 8 lanes); the per-lane term is an estimate. The R9700 bank holds about
33.1 GB (16,188 records). Record counts use 1,996,800 B.

| KV setting | KV tokens | 5090 dedicated | R9700 bank | RAM pool, helper on (residue, records) | RAM pool, helper off |
|---|---:|---:|---:|---:|---:|
| auto C1 × 64K | 65,536 | 25.1 GB | 33.1 GB | 0 (0) + slack | 25.2 GB |
| auto C1 × 256K | 262,144 | 22.8 GB | 33.1 GB | 0 (0) + slack | 27.5 GB |
| auto C4 × 128K | 524,288 | 19.4 GB | 33.1 GB | 0 (0) + slack | 30.9 GB |
| auto C4 × 256K | 1,048,576 | 13.2 GB | 33.1 GB | 3.9 GB (≈1,980) | 37.0 GB |
| auto C8 × 64K | 524,288 | 18.8 GB | 33.1 GB | 0 (0) + slack | 31.5 GB |
| auto C8 × 128K | 1,048,576 | 12.7 GB | 33.1 GB | 4.5 GB (≈2,240) | 37.6 GB |
| auto C8 × 256K | 2,097,152 | 0.5 GB | 33.1 GB | 16.7 GB (≈8,360) | 49.8 GB |
| auto C12 × 64K | 786,432 | 15.3 GB | 33.1 GB | 1.9 GB (≈970) | 35.0 GB |
| auto C12 × 128K | 1,572,864 | 6.1 GB | 33.1 GB | 11.1 GB (≈5,560) | 44.2 GB |
| auto C12 × 256K | 3,145,728 | infeasible (KV exceeds VRAM) | — | — | — |
| explicit 800K, C8 | 800,000 | 15.6 GB | 33.1 GB | 1.6 GB (≈790) | 34.7 GB |
| explicit 1M, C8 (target) | 1,000,000 | 13.3 GB | 33.1 GB | 3.9 GB (≈1,955; measured T = 1,950) | 37.0 GB |
| explicit 1.5M, C8 | 1,500,000 | 7.5 GB | 33.1 GB | 9.7 GB (≈4,880) | 42.8 GB |

Slack adds about 28 MB. `D_max` adds one record per unit. Host pinned RAM beside the pool:
`--kv-ram-capacity` (for example 8, 32 or 64 GiB), the checkpoint slabs (about 5.69 GB at C12 with
DFlash), the mailbox (about 81 MiB plus decode rings) and 11.1 MB of staging. The RAM KV tier never
fluctuates with expert movement. The pool's mappings cost 5090 VRAM (2 MiB per GiB + 4 MiB), already
inside the dedicated estimate, and an R9700 HIP mapping that the helper reserve measures. Review M1 is
confirmed: auto C12 × 128K needs about 5,560 records (11.1 GB).

## 6. Routing decision per round

`moe_expert_partition` reads the directory. A routed expert e goes:

- local if `slot_index >= 0` and the remote bit is clear;
- remote if only the remote bit is set;
- local through a mapped read if neither (a RAM copy exists by (C));
- by the **shape-class rule** if both bits are set.

**Phase 4a: shape-class rule** (alternative B). A device struct holds, per round-shape class
(`rows`, `width`, split), one decision for dual-resident records: `Local` or `Remote`. Phase 1
timing fills it: in unsplit classes, if the 5090 waits in acquire for more than the dual records'
local cost, they run `Local` (C1–C4 today); in split classes with R9700 slack (R9700 import wait
above the duals' remote cost), they run `Remote`. Cost: one word read per layer. It is
deterministic per class.

**Phase 4b: per-layer balancer**, built only if 4a leaves measured slack (§13). It is a
deterministic LPT greedy in one CTA. Per-card linear costs `a + b·n_e` per expert job, a wire cost
per newly participating compact token, and per-class offsets `o5` and `oR` from phase 1. Dual
experts are taken in descending `n_e`, ties by lower id, and each goes to the side minimizing
`max(L + c5, R + cR + w·Δtokens)`. It uses integer nanoseconds and no atomics. **Budget: at most 2
µs per layer** (about 0.1 ms per round), checked against a partition-only microbenchmark at T = 96.

**Split rounds.** Each half partitions its own tokens, so half masks may differ. The combined local
expert call over both halves takes **two masks and the half boundary**, so no route is computed
twice or never. The second half's admission protects the **union** of both halves' local routed sets
plus every routed remote-or-RAM expert (today it protects the whole round's routed set). The CPU
partition oracle covers per-half masks.

**Coefficients and criticality from device-local waits (H1).** Clocks on the two devices are never
compared. κR is the 5090's acquire-wait share and κ5 the R9700's import-wait share, each measured on
its own device (phase 1, branch `flash-next-residency-p1`). Waiting on the 5090 means the R9700 path
is critical, and the reverse. Fits are EWMA per class over settled rounds with a half-life of 30 s,
refit at most once per second and clamped to measured ranges. Until a class has 64 samples, it uses
the startup defaults of §2.

**Frozen (H5).** `ProgramOptions::expert_residency = Frozen` uses coefficients and class decisions
from startup defaults, or from a file given to the parity tool (`--residency-coefficients PATH`, the
JSON the timing export writes). It also freezes the placement inputs: no λ updates, no boundary moves,
and the initial placement from the compiled profile. A fixed request sequence is then reproducible
from startup. The CLI and server do not expose it.

## 7. Value, admission, eviction, churn

### 7.1 Fast layer (seconds; acts on every 5090 slot)

Device TinyLFU counts come from decode/verification lookups only; prefill counts nothing. The
halving period is 8 × (5090 slots) lookups, about 0.7 s at C8 (about 134K lookups/s). At each
settled decode boundary with zero demand misses and no active prefill, refill selects by fast value
over **all 5090 slots**:

- into an empty or clean slot (lendable, window or clean dedicated) directly (lendable refill path);
- **swap with a sole-copy dedicated occupant v** (at most 8 per round, durable stream):
  1. D2H v into a slack RAM slot, then `add_ram(v)`, which makes v clean;
  2. durable select evicts v and reserves the slot for the candidate r;
  3. H2D r from RAM;
  4. publish;
  5. `drop_ram(r)` under the reuse fence, which returns a slot to the slack.

This is the conversation-scale layer (alternatives review). Its value is the fast count times the
per-lookup saving at the side's criticality (§7.3), in the existing `primary_weight` form.

### 7.2 Slow layer (minutes; R9700 bank and RAM boundary, phase 3)

Host EWMA λ_r of decode lookups per second, from `decode_route_counts` read back asynchronously every
64 settled rounds or 2 s, whichever is later (196 KB D2H). It uses a **half-life of 10 minutes of
wall time**, recomputed at each refresh with `2^(−Δt / 600 s)`. It drives:

- RAM ↔ `GR` membership and `G5d`-only → `GR` demotions when the 5090 dedicated pool needs room for
  fast-layer demand;
- the restart-time bank refresh (§12, phase 3a).

### 7.3 Benefit

The benefit of location ℓ is `λ × (cost at next-best location − cost at ℓ)`, with each per-lookup
cost weighted by its side's criticality κ (§6). For example, `G5d` for a RAM-only record is worth
`λ·κ5·(42 − 1.7) µs`. This replaces `flex_tail_weight`.

### 7.4 Write-back or drop

When the last durable VRAM copy of r leaves:

- **drop** if another durable copy exists;
- from `G5d`: **D2H write-back** from the `G5d` copy, or a `G5l` copy if present (about 40 µs);
- from `GR`: a **D2H write-back from a `G5l` copy** if one exists; otherwise a **disk read** while
  decode is active; x4 D2H only when no round has run for 100 ms;
- RAM copies of records that gained a durable VRAM copy are dropped under the reuse fence.

**Durable duals and new R9700 copies are sourced from RAM or disk, never by reading the R9700 or by
x4 transfers while decode runs (H3).** RAM → R9700 is the only x4 direction used during decode,
chunked and at one record per round. Mirror-style lendable copies of `GR` records on the 5090 come
from disk (or from RAM if present), not from the R9700 readback.

### 7.5 Churn control

| Control | Fast layer | Slow layer |
|---|---|---|
| Deadband | candidate > incumbent + 1 count unit (as today); swaps need ×1.25 | benefit > 1.25 × victim + the move's own cost amortized over 30 s |
| Minimum residency | none | 60 s |
| Ping-pong guard | 5 s per (record, slot kind) | 120 s per (record, location) |
| Rate | 1 lendable refill in flight; at most 8 swaps per round | 1 x4 move in flight, at most 1 started per round |
| Prefill | none; prefill fills only empty slots, and those fills carry no count | none |

A `churn` counter (moves reversed within the guard window) is exported, and §13 bounds it.

## 8. KV extent lending and reclaim

- KV reclaim (`make_room`) takes whole lendable extents lowest first. Their copies are clean by (C),
  so reclaim drops them with no D2H, disk or helper interaction. It joins only the lendable refill
  reservation (an H2D of about 40 µs, or the release of an unqueued one). It never joins the durable
  stream or HIP movement (H4).
- Lendable slots hold the clean tier by fast value, highest values in the highest extents (reclaimed
  last). `plan_warm_flex` ordering is the initial state.
- **Idle-KV eviction target** (`FlexDemand`): RAM-only records with a fast-layer value at or above
  the deadband threshold, in whole extents, recomputed every 2 s with one extent of hysteresis.
  Lendable copies of `G5d`/`GR` records do not count.
- After a long prefill, decode recovers through ordinary refill once extents return. Durable
  placement does not change during prefill.

## 9. Prefill

- **Frozen residency per prefill round.** The directory does not change during a prefill round: no
  movement, `join_refill` before it, no KV reclaim inside it, and only empty-slot fills, which add
  local routes and remove none. Each sub-chunk's partition snapshot is valid through its local
  partial, so no per-slot hold is needed.
- `moe_expert_prefill_routes` uses the directory and the class rule (or the balancer) with prefill
  coefficients (R9700 about 92–96 ns and CUDA about 43–50 ns per moved assignment, per-layer DMA
  fixed). Moving stops once the 5090 side would become longer.
- The gain bound is +2.45–3.53% prompt throughput at 16K–64K with the current DMA (phase A). It
  counts only when decode is unchanged (§13).
- Interruption stays at 16,384-token super-chunk boundaries. Helper mode has no windows; helper-off
  keeps its windows (§3.5).

## 10. Memory accounting

**5090.** The base is the post-upload measurement corrected in 4d097fa3d: dedicated bytes = free
VRAM after graph upload − 32 MiB headroom − planned host mappings, now including the RAM pool and
staging. New device bytes are allocated before capture and so are already out of the dedicated
budget:

- `remote_slot` 98 KB and `remote_mask` 3 KB;
- `slot_kind` and `slot_address` for `S_max` slots (under 200 KB);
- the class struct and the coefficient struct;
- phase-1 timestamp rings (about 6 KB).

**R9700.** Bank slots = measured free VRAM − the measured reserve (after warm-up, 4d097fa3d) − the
HIP mapping of the RAM pool, split by codec (§3.3).

**Host.** The pool from §5 is fixed per Program and entered into `EngineProgram::Impl`'s
available-RAM check. Continuations, the SSD tier and live suspension carry no expert state
(unchanged).

## 11. Numerics and determinism

- A copy is an exact record copy (disk reads are checksummed), so a route on a given card computes
  the same product whichever slot it reads.
- Moving a route between cards changes the partial it joins and the qualified profile that computes
  it.
- **Contract:** a round's outputs are a pure function of its inputs, the directory snapshot at its
  start and the device policy structs. Graph and eager execution from one snapshot are bit-identical.
  Two runs agree only while their histories agree. Helper output, prefill included (D3), can depend
  on prior requests. With the helper off, this design adds no history dependence beyond the current cache's: placement
  changes only which memory the identical record bytes are read from, and the reading path is the
  one the cache uses today.
- Helper-on decode and prefill are judged against CUDA-only with the expert-helper §8
  valid-route-envelope criterion.
- The Engine test that holds a repeated request to its solo run's first token runs under `Frozen`.

## 12. Observability

- **Phase-1 export (device-local, H1).** Timestamps are stored by existing kernels into per-layer
  rings (`%globaltimer` on CUDA: publish end, acquire start, acquire end, local expert end;
  `s_memrealtime` on gfx1201: import acquired, expert start, expert end). Durations are formed only
  within one device. One round in eight is copied asynchronously (about 9 KB). Budget: at most 0.3%
  fixed-work round time. Phase 1 also measures whether in-kernel mapped tail reads hold SMs waiting
  on PCIe (alternatives review): 5090 local-expert time against mapped bytes per round at high fill.
  It reports the result without changing anything.
- **`lanes-trace` JSON:** `side_ms`, `wait_ms` and κ per shape class.
- **Destruction line `expert-residency`:** records and bytes per location; lookups executed as 5090
  slot, 5090 mapped and R9700; class-rule or balancer moves per direction; swaps, promotions,
  demotions and drops per path; write-backs, disk reloads and move failures; deadband rejections;
  churn; live local coverage; RAM pool high-water mark against slack.
- **`--expert-route-profile` JSON** gains the executed-location split (schema v2, project-owned, no
  alias).

## 13. Phases, qualification and gates

The rules apply to every phase:

- review before GPU work (CLAUDE.md), NVFP4 KV, both GPU locks, at most 2 h of GPU per phase;
- **decode fixed-work round time** (`lanes-trace --teacher`, on `flash-next-residency-p1`) at
  **C1/C4/C8/C12** under **low fill** (4K prompts on 1M KV) and **high fill** (8 × 100K prompts on 1M
  KV, about 1,000 lendable slots), two alternating pairs;
- for any change that reaches prefill, decode fixed-work before and after a 128K prefill on another
  lane, against a control with the same KV reservation and no prefill compute.

| Phase | Deliverable | LOC (incl. tests) | Correctness gates | Speed gate (merge) | Kill |
|---|---|---:|---|---|---|
| 1 | Device-local timing export, κ, class-rule table filler, SM-stall measurement, fixed-work tool merged | 500–700 | timestamps ordered; durations within 5% of event timing; CUDA memcheck | overhead ≤ 0.3% in all 8 cells | overhead > 0.3% |
| 2 | Unified 5090 pool (dedicated, lendable, window), directory transactions, RAM pool from max KV (HIP-registered), reuse fence, fast swaps, write-back, `Frozen`; helper on and off | 2,000–2,600 | exact CPU model of admit/refill/swap against the Ops on recorded routes; invariant checker after every boundary ((C), tables, residue and slack per codec); reuse-fence test that fills a freed RAM slot with a poison pattern; graph replay across changes; memcheck and racecheck (CUDA-only tests); reversed-placement start converges to within 3 points of the correct start; churn < 2% of moves per minute | high-fill C4/C8/C12 ≥ +2% each; no cell worse than −0.5%; decode after 128K prefill within 1% of control; helper-off cells no worse than −0.5% | high-fill gain < +1% |
| 3a | Restart-time bank refresh: initial R9700 placement from accumulated `--expert-route-profile` | 100–200 | placement oracle (exact masks and bytes) | no cell worse than −0.5% | — |
| 3b | Adaptive R9700 bank (slots, HIP move stream, chunked x4 DMA, slow λ). **Gated:** built only if phase 1/2 telemetry shows minute-scale shifts (live coverage of the restart-time placement falling ≥ 5 points within a session) | 1,300–1,800 | per-path destination checksum; fault injection (disk EIO keeps (C); HIP deadline poisons; teardown with moves in flight); epoch poison-pattern test; C1 mailbox gap ≤ 40 µs added per exchange | movement on vs off at the rate limit: ≤ 1% loss in every cell; adaptive vs 3a: ≥ +1% at high fill C8/C12 | gain < +1% |
| 4a | Shape-class rule | 200–400 | exact partition oracle (both halves, union protection); two-mask local partial against FP64; `pipeline-check` under `Frozen`; KL/top-1/p99 decode-forced panel within the envelope | ≥ +1% in at least two cells, none worse than −0.5%; prefill tok/s at 16K/64K kept only with unchanged decode | no cell ≥ +1% |
| 4b | Per-layer balancer, only if 4a leaves ≥ 3% exposed wait in some class | 600–900 | as 4a plus the balancer oracle and a 2 µs/layer microbenchmark | ≥ +1% over 4a in that class | gain < +1% |

Lifecycle checks run once on the last merged phase: retained, RAM and SSD continuations, disposable
turns, interrupted prefill and cancellation under `Adaptive`, plus the needle battery (8K–260K).

**Expected decode gains** (bounds from §2, not measurements):

- **Phase 2:** at high fill, the RAM residue receives 0.7–0.9% of live lookups (about 30 mapped reads,
  about 1.2 ms of 5090 work per C8 round), and seconds-scale swaps raise dedicated coverage beyond the
  static 57%. Bound: **3–8%** at high fill C4–C12, 0–2% at low fill, 0–3% at C1.
- **Phase 3b:** 0–1% at low fill, 1–3% at high fill; it mainly protects against shifts.
- **Phase 4a/4b:** 1–3%. Prefill +2.5–3.5% only with unchanged decode.

## 14. Rejected alternatives

- **Disk-only records** (D2): would need a fault path in graphs; every long prefill touches nearly
  every expert.
- **Pinning all non-helper records (alternative A)** (D1): about 19–20 GB of pinned RAM competing with
  the KV RAM tier.
- **Duals in dedicated slots by default:** each costs a RAM slot and a durable slot.
  `D_max = 0` until phase 4 measures value.
- **Sourcing R9700 copies over x4 during decode** (H3): latency-critical mailbox traffic shares the
  link.
- **Layer-parallel splits, request partitioning, R9700 drafter/GDN/attention, R9700 replicas,
  drafter-predicted prefetch, lower-precision cold experts** (alternatives review): no supported gain
  at acceptable cost.

## 15. Removed paths

In helper mode:
- `plan_expert_helper` as the runtime placement (it remains the initial placement);
- the fixed P/H/T meaning of `ExpertPlacementTier`, `primary_slot` pinning and the pinned pools
  outside the cache view;
- `admission_mask`, `mirror_mask` and `local_eligibility` (replaced by `ram_table`/`remote_mask`
  reads), `MoeMirrorState`, `kMirrorAdmitCount` and mirror pacing, and `flex_tail_weight`;
- the immutable packed bank, "the helper keeps every master copy", and the mirror readback from the
  R9700 during decode;
- "Prefill keeps the static split";
- the T-only `FlexDemand`.

In both modes: `ExpertHostStore`'s kept-set and full-store modes, replaced by the RAM slot pool
sized by §5, and the shared `LoadedModel::full_expert_store` (sized per Program now).

## 16. Contract changes (exact AGENTS.md sentences)

- "for static expert ownership in decode, verification and prefill." → "for adaptive expert
  residency shared with the primary in decode, verification and prefill."
- "its routed experts live in pinned host memory behind a VRAM expert cache" → "its routed experts
  live in a VRAM expert cache, with a startup-pinned host RAM pool holding only the records that do
  not fit on the cards at the configured maximum KV"
- "In helper mode the primary's fixed expert slots hold a pinned hot set. F3 tail records and mirrors
  of helper-owned F3 records share its flex slots by value: a tail record's live count is weighted 10
  at one active request, falling linearly to 1 at eight or more, a mirror's is not, mirrors enter
  refill on their second counted lookup, and either class can replace a less valuable incumbent past
  a one-unit deadband. Demand keeps GCLOCK and never evicts a mirror the current layer routes. KV
  reclaims whole low extents first, regardless of class; mirrors use cache-held slots but do not
  count toward idle-KV eviction demand." → "Every record keeps at least one durable runnable copy in a
  primary dedicated slot, a helper bank slot or the RAM pool; the artifact is the backing store.
  Copies in KV-lent or window slots are always duplicates, so KV reclaim only drops copies.
  Placement adapts by decode value and device-local per-card timing, from the compiled profile as
  initial placement, under deadbands, guards and link rate limits; demand keeps GCLOCK and evicts
  only duplicate copies."
- "A decode/verification route whose record is resident on the primary, mirrors included, runs
  there; the helper keeps every master copy." → "A route runs where its record is resident; a record
  resident on both cards runs where the device-read per-shape-class rule assigns it."
- "Mirrors follow earlier traffic, so helper greedy output can depend on prior requests." →
  "Residency follows earlier traffic, so helper output, prefill included, can depend on prior
  requests."
- "Prefill keeps the static split and streams no windows:" → "Prefill uses the residency frozen for
  its round, never evicts, moves or counts, and streams no windows:"
- "Startup streams each record once into the fixed slots, helper bank or mapped tail, copying
  selected helper records to warm mirrors in the same pass. The store pins only the tail; mirror
  refills from the helper bank use one pinned record of staging." → "Startup streams each record
  once into its initial location; later movement uses a four-entry staging ring registered with both
  runtimes, and single-record artifact reads."
- "(admittable F3 records beyond the fixed F3 slots, in whole extents)" → "(RAM-only records worth a
  lendable slot, in whole extents)".
- "Compiled routing counts are placement policy, not artifact metadata or continuation state." →
  append "; they set only the initial placement."

The expert-helper document (§3, §5 registration rule, §6, §11.1, §11.3, §11.4, §12 mirrors),
`paged-kv-cache.md` §5 (lending paragraph), `docs/cli.md` (RAM and memory lines) and the plan's helper
section change with their phases.

## 17. Risks and open questions

**Risks**
- Gen5 swap traffic can contend with in-kernel mapped reads, which also cross PCIe. Phase 2 measures
  it and lowers the swap rate if needed.
- Coefficients can be noisy. Mitigations: per-class fits, clamps, `Frozen` for A/Bs, and the 4a class
  rule before any per-layer balancer.
- A large residue at extreme KV (auto C8 × 256K: about 16.7 GB) is pinned whether or not KV ever
  fills. This follows D1.
- The two-mask local partial and partition changes need numerical requalification.

**Open questions**
1. `D_max` after phase 4: keep 0, or allow up to about 256 durable duals (about 0.5 GB of RAM) if the
   class rule wants more dual coverage than lendable slots provide at high fill?
2. Should the per-lane VRAM term in §5.2 be measured at C1/C12 before phase 2? The startup log is
   exact, but the table guides capacity choices.
3. Should the helper-off window region be sized as it is today (`expert_window_layers`), or shrunk
   now that durable records never use it?
