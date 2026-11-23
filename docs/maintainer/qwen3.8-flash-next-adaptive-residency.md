# Flash-Next adaptive expert residency

Design for adaptive placement of the 24,576 routed-expert records of `qwen3.8-flash-next/f3-fp8-nvfp4`
across the RTX 5090, the R9700 expert helper, host RAM and the `.ninfer` artifact on disk. It
replaces the static three-tier placement of the [expert-helper design](qwen3.8-flash-next-expert-helper.md)
(§3, §11.1, §11.4) in helper mode. The CUDA-only configuration (no `--expert-helper-pci`) keeps
its full pinned store and its GCLOCK cache unchanged. This document is the design authority until
the phases land; each phase moves its settled contract into the expert-helper document and
`AGENTS.md` (§14), and this file is removed when phase 4 is qualified or abandoned.

## 1. Objective and priorities

The objective is **minimal decode and verification round time**. Per layer, a round costs

`layer = dense_5090 + max(local_5090, exchange + remote_R9700) + join`  (unsplit rounds)

and, for lane-split pipelined rounds (expert-helper §12), approximately
`max(busy_5090, busy_R9700 + exposed_exchange)` over the round. Residency decides which records
can run where; balancing decides, per round, where a record resident on both cards runs.

Priorities, in order:

1. **Decode first.** Value, admission, eviction, migration and balancing optimize
   decode/verification round time. Only decode/verification lookups feed the value counters.
2. **Prefill is opportunistic.** Prefill routes to whatever copies are resident and may balance
   among them, but it never evicts an occupied slot, never triggers or delays a migration, never
   consumes refill or link budget that decode uses, and never changes durable placement. A long
   prefill can cost decode only what the KV contract already makes it cost: the lendable copies
   over the extents its KV reservation reclaims (§7).
3. **Reclaim never waits on slow I/O.** KV reclaim only drops clean copies (§3.2).
4. **Determinism is per residency snapshot**, not across histories (§10).

The current static placement becomes the **initial placement** only.

## 2. Evidence the design rests on

All on this host: RTX 5090 (Gen5 x16), R9700 on PCIe Gen4 x4 behind the chipset, no P2P between
the vendors, 124 GB host RAM, artifact on NVMe (`O_DIRECT` single stream 5.3 GB/s). Record sizes:
F3 1,996,800 B (22,993 records), NVFP4 2,764,800 B (1,583 records), 50.29 GB in all.

**Offline counts mispredict live traffic.** A CPU analysis of the held-out Half-B census
(`out/sol/gpu-train/fable-l5-l3/runs/b-c*.counts.json`, p-less, adaptive DFlash, 800K NVFP4 KV)
against the compiled profile (`expert_helper_profile.h`) gives:

| Cell | Live lookups in compiled top-6,438 (P at 1M KV) | In that run's own top-6,438 (hindsight bound) | Set overlap | Live lookups in compiled coldest 1,950 (T at 1M) |
|---|---:|---:|---:|---:|
| C1 | 62.6% | 88.5% | 60% | 0.86% |
| C4 | 58.3% | 85.7% | 58% | 0.87% |
| C8 | 57.1% | 83.5% | 57% | 0.89% |
| C12 | 57.5% | 79.0% | 60% | 0.69% |

The profile itself predicts 71.1% for its top-6,438 and 0.10% for its coldest 1,950. The hot set
covers 57–63% of live lookups and the RAM tail receives 7–9× its predicted share. The hindsight
column overfits short runs (about 270K–380K lookups each) and is an upper bound, not a target. With
flex slots available, mirrors and the resident tail raise live local coverage to 74–88%
(fable L3 table); at high KV fill there are no flex slots, so only the static P remains.

**Marginal cost per unique expert lookup** (greedy fixed-K traces, fable L3 proxies; decode
helper on, BF16 return):

| Executed as | Cost per lookup | Source |
|---|---:|---|
| 5090 from a VRAM slot | 1.6–1.8 µs | local matmul / local lookups |
| R9700 from its bank | 4.2–4.9 µs (+ wire, 5,200 B in / 5,120 B out per compact token) | HIP persistent experts / helper lookups |
| 5090 from mapped RAM | ~42 µs (2.0 MB at 47–49 GB/s, inside the expert kernel) | §11.4 benefit weight |

**Which side is critical** (baseline `d611f6fe`, steady body layers, µs per layer):

| Cell | Schedule | 5090 pub → next acquire start (local branch) | 5090 pub → own acquire end (remote branch) | 5090 acquire share of round |
|---|---|---:|---:|---:|
| C1 K5 | whole | 56.8 | 92.5 | 14.0% |
| C4 K5 | whole | 107.8 | 257.5 | 30.5% |
| C8 K3 | split | — | — | 7.2% |
| C12 K2 | split | — | — | 7.1% |

In unsplit rounds the remote branch is longer at both C1 and C4: moving R9700 work to the 5090 pays.
In split rounds the 5090 is about 93% busy, so moving 5090 work to the R9700 would pay, as long as
the R9700 has slack. No fixed weight is right across cells. This is why phase 1 exports per-card
timing and why `flex_tail_weight`'s interpolation is replaced.

**Prefill** (`out/sol/gpu-train/prefill-mirror/phase-a.md`): the R9700 is the prefill bottleneck,
and the 5090 waits for about 17.5% of a 16K prefill (350.6 ms of 2.0 s). Running resident mirror
routes locally projects +2.70% at 16K and +2.45–3.53% at 64K with the unchanged fixed-size DMA,
and +3.8–5.1% only with a compact wire that has not been demonstrated.

## 3. State and ownership model

### 3.1 Locations

A record r can have at most one copy in each of these places at the same time:

| Location | Memory | Durable? | Who reads it |
|---|---|---|---|
| `G5d` | 5090 dedicated slot (VRAM outside the KV pool) | yes | 5090 expert Ops through `expert_table` |
| `G5l` | 5090 lendable slot (whole idle KV extents, `KvExpertExtents`) | **no**: KV reclaim drops it | same |
| `GR` | R9700 bank slot | yes | HIP Op through the per-layer bank table |
| `RAM` | expert RAM pool slot (pinned, CUDA-mapped) | yes | 5090 expert Ops through mapped address |
| `DISK` | the artifact's record span | backing store | the movement engine only |

"Durable" means no KV event can remove the copy; only a policy transaction can.
**There is no master copy.** The artifact on disk is the backing store of every record. The
helper no longer keeps every master, and no tier holds everything.

**Coverage invariant (C).** At every round boundary, every record has at least one *durable
executable* copy: `G5d ∨ GR ∨ RAM`. A `G5l` copy is always clean (another durable copy exists).
No route ever reads the disk.

Consequences:

- KV reclaim drops `G5l` copies with no I/O and no wait, exactly as today.
- The expert RAM pool holds exactly the records without a durable VRAM copy (the **residue**),
  plus the transient copies that demotions create. Its size is fixed per Program:
  `24,576 − |G5d slots| − |GR slots|` records plus staging. At the 1M-KV / 8-lane target that is
  about 1,950 records (4.0 GB). Only *which* records are in it adapts, and adaptation keeps it the
  coldest by live decode value.
- A record that gains a durable VRAM copy drops its RAM copy (it is not written anywhere: disk is
  the backing store). A record that loses its last durable VRAM copy first gets a RAM copy, by D2H
  write-back or by a disk read, whichever §6.3 selects.

**Rejected: disk-only records.** Allowing a record with no executable copy would need a fault
path inside captured graphs: a device request, a host disk read of about 0.4 ms, and a stall of the
round. Prefill sub-chunks of 4,096 tokens touch nearly every expert of every layer, so every
disk-only record would fault on every long prefill. The saving would be at most the residue
(about 4–6 GB of 124 GB). The expert RAM budget is therefore never smaller than the residue, and
startup fails with `StartupMemoryError` if RAM cannot hold it beside the KV RAM tier and checkpoint
slabs (§9). Open question Q1 asks the user to confirm.

### 3.2 Single source of truth: the device directory

The authority is a **residency directory** in 5090 VRAM, extending today's cache metadata, at fixed
addresses for the Program's lifetime:

| Array | Shape | Meaning |
|---|---|---|
| `slot_index` (exists) | I32 [512,48] | 5090 slot of r, or −1 |
| `expert_table` (exists) | I64 [512,48] | address the 5090 Op reads: its slot, or its RAM address |
| `ram_table` (replaces `host_table`) | I64 [512,48] | tagged mapped RAM address, or the codec tag only (no RAM copy) |
| `remote_slot` (new) | I32 [512,48] | R9700 slot of r, or −1 (published copies only) |
| `remote_mask` (new) | U32 [48,16] | bit set iff `remote_slot >= 0` (what the partition reads) |
| owners / referenced (exist) | per 5090 slot | occupant code, or −1 empty / −2 lent or reserved |
| `slot_kind` (new) | U8 per 5090 slot | Dedicated or Lendable (fixed at startup) |

**Every directory transition is a stream-ordered, device-checked transaction on the 5090 compute
stream.** The host decides and the device commits. The host acts on a transaction's result only
after reading its feedback through an event, never from its own prediction:

| Transaction | Device check | Effect |
|---|---|---|
| demand admit (`moe_expert_cache_admit`, in round) | the victim occupant is clean (`remote_slot >= 0` or a RAM copy), or the slot is empty | unchanged GCLOCK semantics otherwise |
| refill select/publish (boundary) | as above, and the occupant's value check (§6) | places a copy into any slot kind |
| `borrow` (KV reclaim) | lendable slots only, so every occupant is clean by (C) | drops copies |
| `add_ram(r, addr)` / `drop_ram(r)` | drop: r keeps `G5d` or `GR` | edits `ram_table`; feedback licenses the host to free the RAM slot |
| `add_remote(r, s)` / `drop_remote(r)` | drop: r keeps `G5d` or RAM | edits `remote_slot`/`remote_mask`; feedback licenses slot reuse |

The host keeps a shadow (`ResidencyDirectory`, target-owned) updated only from feedback. It also
owns what the device does not see: the RAM pool free list, the R9700 slot free list, the movement
queue, and the slow value counters. The R9700 bank table (U64 [512] per layer, read by the HIP graph
at execution, as today) is a projection that the host writes on the helper stream before the next
round's HIP graph launch, ordered with `add_remote`, as §4.3 specifies.

Ownership, per AGENTS.md: the directory arrays, the new transactions and the balancing partition are
`moe_expert_cache` / `moe_expert_partition` Op contracts (`src/ops`, `include/ninfer/ops`). The
directory shadow, value policy, movement engine and RAM pool are Flash-Next Program code
(`src/targets/qwen3_8_flash_next/impl/runtime/`). Raw HIP copy, staging and event RAII stay in
`src/core` (`hip_device`, `expert_mailbox`). No expert IDs or policy enter core.

### 3.3 Slot pools and graph stability

- **5090.** One F3 and one NVFP4 slot pool. Each pool's slots are addressed through a device
  `slot_address` array of capacity `S_max = F_max + X`. `F_max` is an upper bound on dedicated slots
  that is known before capture (free VRAM after the KV pool and arenas, divided by the record size);
  X is the lendable slots (F3 only, as today). Startup sizes the real dedicated count F after graph
  upload (the measured order of expert-helper §3 step 1, with the reserve corrected by
  `flash-next-reserve-robust` 4d097fa3d). Entries `[F, F_max)` are permanently lent (owner −2), so
  CLOCK skips them and nothing reads them. Graphs bake `S_max`, the array pointers and the period by
  value; content changes need no recapture. This removes today's "helper graphs capture only flex
  slots" special case and the pinned-P table entries.
- **Codec split.** Each card's dedicated bytes are split between NVFP4 and F3 slots once, at
  startup, from the initial placement: that card's NVFP4 records in the initial set, plus 5% of
  them, capped at 1,583. Codecs never change slots.
- **R9700.** The bank becomes two slot pools (F3, NVFP4) with fixed slot addresses, sized from the
  measured budget (4d097fa3d reserve, after kernel warm-up). Per-layer bank tables are rewritten
  between rounds on the HIP stream. The HIP graphs already read the table on the device, so they
  need no recapture.
- **Device-read policy inputs.** The balancing coefficients (§5) and the value weights live in a
  small device struct. The host writes it only at settled boundaries, in stream order.

## 4. Data paths, bandwidth and staging

### 4.1 Paths

| Path | Mechanism | Time per F3 record | Shares |
|---|---|---:|---|
| DISK → RAM | `O_DIRECT` read of the 4 KiB-aligned cover, trimmed (`artifact::Reader` logic), CPU checksum against the startup table | ~0.38 ms | NVMe with the SSD KV tier |
| DISK → staging → R9700 | as above into the dual-registered staging, then HIP H2D | ~0.38 + 0.31 ms | NVMe, x4 link |
| RAM → 5090 slot | CUDA H2D on the residency refill stream (the existing tail refill path) | ~40 µs | Gen5 link |
| 5090 slot → RAM | CUDA D2H on the refill stream | ~40 µs | Gen5 link |
| RAM → R9700 | CPU memcpy RAM → staging (~0.2 ms, worker thread), HIP H2D | ~0.31 ms link | x4 link |
| R9700 → RAM | HIP D2H to staging, CPU memcpy to the RAM slot | ~0.31 ms link | x4 link |
| R9700 → 5090 | existing mirror refill path: HIP D2H to staging, CUDA H2D | ~0.31 + 0.04 ms | x4, Gen5 |
| 5090 → R9700 | CUDA D2H to staging, HIP H2D | ~0.04 + 0.31 ms | Gen5, x4 |

There are no direct cross-vendor copies (there is no P2P). The expert RAM pool stays registered
with CUDA only, which keeps expert-helper §5's rule against HIP-registering store chunks. RAM ↔
R9700 traffic therefore pays a CPU copy through the staging. Q4 asks whether to HIP-register the
pool instead.

### 4.2 Staging

One **record staging ring**: four entries of 2,768,896 B each (the NVFP4 record rounded up to 4 KiB
plus one 4 KiB edge block for unaligned disk covers), registered with both runtimes. It replaces the
single 1,996,800-byte mirror readback buffer. Each entry has a CUDA event, a HIP event and a deadline
(30 s, as today's readback). An entry is reused only after both runtimes' copies out of it have
completed. Disk reads use a separate pair of 4 MiB `O_DIRECT` bounce buffers. Host total is about
19 MiB, counted in the Program's RAM check.

### 4.3 Ordering rules for movement

- **Copy, then commit.** The destination copy completes (event) before the transaction that makes
  it routable. The source copy stays valid until the commit's feedback arrives. A failed or cancelled
  move therefore never violates (C).
- **Adding a remote copy:** HIP H2D into a free R9700 slot, then its event, then, at a settled
  boundary, the bank table write on the helper stream ahead of the next round's HIP graph and the
  `add_remote` transaction on the 5090 stream ahead of the next round's partitions.
- **Removing a remote copy:** `drop_remote` at a boundary. Rounds are serialized and every round is
  joined on both runtimes before its boundary, so no HIP reader of the slot remains once the
  transaction is ordered before the next round. The slot may be rewritten as soon as the feedback
  confirms the drop.
- **5090 slots** keep today's refill protocol: select reserves (owner −2), the copy fills, publish
  commits, and `join_refill` settles the reservation before reclaim, prefill or scoring. A demotion
  out of a dedicated slot is `add_ram` (after the RAM copy exists) followed by an ordinary clean
  eviction.

### 4.4 Bandwidth budget

- **Decode link use.** The mailbox moves about 16 MB per C8 K3 round (about 0.65 GB/s, roughly 10%
  of the x4 link). Background R9700 movement is limited to **one record in flight and at most one
  record started per settled decode round** (≈ 2 MB per 20–30 ms, 1–1.5% of the link). The limit is
  configurable in `ProgramOptions` for qualification, and phase 3 must show at most 1% decode loss at
  that rate (§12). That still moves about 40–50 records/s, or a 1,000-record hot-set correction in
  about 25 s.
- **Gen5 refill:** one copy in flight, issued only at boundaries with zero demand misses in the
  latest round and no active prefill (unchanged rule), plus at most 8 durable promotions per settled
  round.
- **During prefill rounds:** no movement on any link and no new reservations. The prefill ring
  saturates the x4 link (1.53 GB per 4K sub-chunk).
- **NVMe:** one read in flight; it yields to SSD KV tier restores and spills (the KV tier is
  checked first at each boundary).

## 5. Routing decision per round (on device)

`moe_expert_partition` generalizes from "P ∪ T ∪ resident mirrors" to a balanced partition. For
each layer and packet, with `n_e` the routed token count of expert e:

- `slot_index[e] >= 0` and `remote_mask` clear → local.
- remote only → R9700.
- neither → local mapped read from RAM.
- **both (dual-resident)** → balanced.

**Balancer (deterministic, one CTA).** Per-card linear costs from phase 1:
`c5(e) = a5 + b5·n_e`, `cM(e) = aM + bM·n_e` (mapped), `cR(e) = aR + bR·n_e`, plus a wire cost per
newly participating compact token `w`. Fixed offsets `o5` (the 5090 work between publish and
acquire) and `oR` (exchange latency) come per round-shape class. Mandatory loads are
`L = o5 + Σ local-only + Σ mapped`, `R = oR + Σ remote-only + w·N`. Dual-resident experts are taken
in descending `n_e`, ties by lower id, and each goes to the side minimizing
`max(L + c5, R + cR + w·Δtokens)` (LPT greedy). The result is the packet's `routed_local` bitset.
Everything is integer fixed-point (ns), with no atomics in the decision, so the result is a pure
function of the routes, the directory and the coefficient struct.

**Split rounds.** Each half partitions with its own tokens, so the two masks may differ. The
combined local expert call (`moe_experts_local_partial` over both halves, expert-helper §12) takes
**two masks and the half boundary** instead of B's mask for both halves, so no route is computed on
both cards or on neither. Phase 4 changes that Op contract and its oracle.

**Coefficient source.** The host fits `(a, b)` per side and `(o5, oR)` per shape class from
phase-1 timing (EWMA over settled rounds, refit at most once per second, clamped to physically
measured ranges). Until a class has 64 samples, it uses startup defaults from §2's table.

**Freeze switch.** `ProgramOptions::expert_residency` with values `Adaptive` (product) and `Frozen`
(parity/qualification: no movement, coefficients fixed at their current values). The parity tool
and tests are the callers; the CLI and server do not expose it.

## 6. Value, admission, eviction and churn control

### 6.1 Value

Two time scales:

- **Fast**: the existing device TinyLFU counts (decode/verification lookups only; prefill admits
  count nothing). They drive demand admission and lendable-slot refill as today.
- **Slow**: the host EWMA λ_r of per-record decode lookups per second, from the existing
  `decode_route_counts` read back asynchronously every 64 settled rounds (196 KB D2H on the copy
  stream). The half-life is 2^20 lookups (about 5 minutes at C8). It drives durable placement.

The **benefit of location ℓ** for r is `λ_r × (cost at its next-best executable location − cost at
ℓ)`, with each per-lookup cost weighted by its side's criticality `κ5, κR ∈ [0,1]` from phase 1
(κ = the fraction of layers in which that side ends the layer, per shape class, averaged over
recent rounds weighted by shape frequency). Examples: `G5d` for a RAM-only record is worth
`λ·κ5·(42 − 1.7) µs`. A dual copy's value is the simulated balancer gain of its λ at the current
coefficients, bounded above by `λ·max(κR·cR − κ5·c5, κ5·c5 − κR·cR, 0)`. This replaces
`flex_tail_weight` and the fixed 1/10 weights. The device refill uses the same weights, quantized
into the existing `primary_weight` form (per class, written in the coefficient struct).

### 6.2 Placement moves (host policy, settled boundaries only)

1. **Promote** the highest-benefit-per-byte record whose best location it does not occupy:
   RAM → `G5d`, RAM → `GR`, `GR`-only → also `G5d` (dual), or `G5d`-only → also `GR` (dual).
2. **Make room** with the lowest-value occupant of the destination pool. Evicting its last durable
   VRAM copy first needs a RAM copy (§6.3), so the residue stays exactly complementary.
3. **Commit** through the transactions of §3.2.

### 6.3 Write-back or drop

When the last durable VRAM copy of r leaves:

- If r has another durable copy, **drop** (no I/O).
- From `G5d`: **D2H write-back** (~40 µs on the idle Gen5 refill stream). A disk read is used only
  when the refill stream is busy with an outstanding copy and the move can wait for a later
  boundary.
- From `GR`: **disk read** whenever a decode workload is active (0.38 ms of NVMe, no x4 use; the
  x4 link carries latency-critical mailbox traffic). D2H over x4 is used only when no round has run
  for 100 ms (idle server).
- RAM copies of records that gained a durable VRAM copy are always dropped: disk is their backing
  store.

The rule in one line: *write back over the faster idle link, otherwise reload from disk; never put
a byte on the R9700 link that decode might need.*

### 6.4 Churn control

- **Deadband:** a durable move happens only if
  `benefit(new) > 1.25 × benefit(victim) + m`, with m equal to the move's own cost amortized over a
  30 s horizon: (copy time on its bottleneck link × the link's criticality) / 30 s. Refill into
  lendable slots keeps today's one-unit margin on fast counts.
- **Minimum residency:** a record placed durably is not demoted for 60 s, or 2^18 lookups,
  whichever comes later.
- **Rate limits:** §4.4.
- **Ping-pong guard:** a record demoted from a location is not promoted back to it for 120 s. A
  `churn` counter (moves reversed within 120 s) is exported, and qualification bounds it (§12).
- **Demand-free refill:** unchanged. Refill issues only after a decode/verification round with zero
  demand misses, and never with active prefill.
- **Prefill:** prefill admits only into **empty** 5090 slots (owner −1), never evicting. A
  prefill-placed record carries no fast count, so the first decode refill that needs the slot
  replaces it.

## 7. KV extent lending and reclaim

- Only `G5l` slots are lent. KV reclaim (`make_room`) takes whole extents lowest first, as today.
  It drops copies that (C) guarantees are clean: no D2H, no disk, no helper interaction, no wait
  beyond today's `join_refill`.
- **In-flight copies at reclaim.** A queued CUDA copy into a lendable slot publishes after a stream
  wait (about 40 µs). An unqueued reservation sourced from the R9700 is released, and its HIP
  readback drains into its staging entry under its own deadline (today's rule). Durable moves never
  target lendable slots, so reclaim never meets them.
- **Placement across slot kinds.** Durable promotions go to `G5d` and `GR`, so the most valuable
  decode records survive any KV load. Lendable slots hold the next tier of clean copies by fast
  value, the highest-value ones in the highest extents (reclaimed last). Today's `plan_warm_flex`
  ordering is the initial state.
- **Flex demand (idle-KV eviction target).** This becomes the number of RAM-only records whose slow
  benefit at `G5l` exceeds the deadband threshold, converted to whole extents and recomputed when
  the λ refresh runs, with one extent of hysteresis. Dual copies of `GR` records still do not count,
  as with mirrors today: a lendable copy of a record that has a durable VRAM copy does not justify
  evicting retained KV.
- After a long prefill, decode state recovers through ordinary refill once extents return. Durable
  placement is untouched by prefill (§1).

## 8. Prefill

- **Same residency, frozen per prefill round.** Nothing mutates the directory during a prefill
  round: no movement, no refill (`join_refill` runs before it), no KV reclaim inside it, and
  prefill admits only fill empty slots, which adds local routes and removes none. The partition
  snapshot taken at each sub-chunk is valid for that sub-chunk's local partial. The per-slot hold
  machinery that phase A sketched is therefore unnecessary.
- `moe_expert_prefill_routes` takes the same directory and balancer, with prefill coefficients from
  phase-A measurements (R9700 about 92–96 ns and CUDA about 43–50 ns per moved assignment, per-layer
  fixed DMA). The balancer stops moving routes once the 5090 side would become the longer one.
- **Gain bound:** +2.45–3.53% prompt throughput at 16K–64K with the current fixed-size DMA. A compact
  wire is out of scope. This is the generalization of mirror-aware prefill, and prefill gains count
  only when decode is unchanged (§12).
- Interruption stays at 16,384-token super-chunk boundaries; there are no windows.

## 9. Memory accounting

**5090.** The base is the post-upload measurement corrected by 4d097fa3d. Dedicated bytes =
free VRAM after graph upload − 32 MiB headroom − planned host mappings. Those mappings now include
the expert RAM pool (2 MiB per GiB + 4 MiB) and the staging ring, beside the checkpoint slab and the
RAM KV tier. The arithmetic is iterated until the residue's pool covers its plan, as today. New
device bytes: `remote_slot` 98 KB, `remote_mask` 3 KB, `slot_kind` and `slot_address` for `S_max`
slots (under 200 KB), the coefficient struct, and the phase-1 timestamp rings (§11, 48 × 8 events ×
8 B × 2 rings, about 6 KB). All are allocated before capture, so they are excluded from the
dedicated budget.

**R9700.** Bank slot capacity = measured free VRAM − the measured reserve (after kernel warm-up,
4d097fa3d), split by codec (§3.3). The bank becomes slots instead of a packed layout at the same
byte budget (slot rounding loses under 256 B per record). The per-layer tables already exist. The
HIP side of the phase-1 timestamps adds about 3 KB.

**Host RAM.** Expert RAM pool = residue × record size + 19 MiB staging. It is fixed per Program and
added to `EngineProgram::Impl`'s available-RAM check, next to the KV RAM tier, checkpoint slabs,
the mailbox and the 4 GiB floor. Experts and KV tiers do not share a dynamic budget: the residue is
static, so the KV RAM tier's capacity never fluctuates with expert movement. Continuation images,
the SSD tier and live suspension carry no expert state (unchanged, expert-helper §6).

## 10. Numerics and determinism

- A copy is an exact record copy (checksummed on disk reads), so a route computes the same
  product on a given card whichever slot it reads.
- Moving a route between cards changes which partial it joins (local FP32 including shared, or
  helper FP32 rounded to BF16) and which qualified profile computes it. Both are already-qualified
  implementation profiles against the FP64 oracle. **The contract:** a round's outputs are a pure
  function of its inputs, the directory snapshot at its start and the coefficient struct. Graph and
  eager execution from the same snapshot are bit-identical. Two runs agree only while their
  residency histories agree. Helper greedy output, **including prefill**, can depend on prior
  requests.
- Helper-on decode and prefill are judged against the CUDA-only reference with the §8
  valid-route-envelope criterion of the expert-helper document, not bitwise.
- The Engine test that holds a repeated request to its solo run's first token (which relies on
  "prefill keeps the static split") changes to run under `Frozen` residency with identical
  snapshots.

## 11. Observability

**Phase-1 timing export (the balancing signal).** Device timestamps, `%globaltimer` on CUDA and
`s_memrealtime` on gfx1201, are written by existing kernels (a one-thread store each, no new
launch) into per-layer rings at fixed addresses:

- 5090: publish end, acquire start, acquire end, local expert end.
- R9700: import acquired, expert start, expert end/publish.

At settled boundaries the rings are copied asynchronously to pinned host memory (about 9 KB per
sampled round). Durations are formed within one device only, because the clocks are not aligned.
The host derives per layer `local_branch`, `remote_branch`, `wait_5090` and `wait_R9700`, and per
shape class EWMA/p50/p90 together with the job and token counts. One round in eight is sampled; the
others skip the copy and keep only the device stores.

Exports:

- `Program` counters and `lanes-trace` JSON fields (`side_ms`, `wait_ms` and κ per shape class).
- A destruction line `expert-residency`: records and bytes per location; lookups executed as 5090
  slot, 5090 mapped and R9700; balancer moves per direction; promotions, demotions and drops by
  path; write-backs and disk reloads; move failures; deadband rejections; churn; live local
  coverage.
- `--expert-route-profile` JSON gains the executed-location split, which makes it schema v2 (a
  project-owned report, no compatibility alias).

## 12. Test and qualification plan

Rules for every phase: the review-before-GPU rule of CLAUDE.md, NVFP4 KV, and both GPU locks. Every
phase measures **decode fixed-work round time** with the teacher-forced tool (`lanes-trace
--teacher`, branch `diag-split5-round-time`, which phase 1 merges) at **C1, C4, C8 and C12**, under
**two KV loads**: low fill (4K prompts on 1M KV, lendable slots available) and high fill (8 ×
100K-token prompts on 1M KV, no lendable slots). Each cell gets two alternating pairs. Every change
that touches prefill also measures decode fixed-work before and after a 128K prefill on another lane,
against a control with the same KV reservation and no prefill compute. Budget: at most 2 h of GPU
per phase.

**Phase 1 (timing export).**
- Unit: timestamp ordering and the derived durations against CUDA/HIP event timing within 5%.
- CUDA memcheck on the changed kernels.
- Overhead: fixed-work round time within 0.3% (kill if more).
- Exit criterion: κ per cell agrees with the baseline traces' critical side.

**Phase 2 (unified 5090 pool).**
- An exact CPU model of admit/refill with clean-victim protection, slot kinds and value weights
  (extend `tools/parity/qwen3_8_flash_next/replay_cache.py`), compared against the Ops bit for bit
  on recorded routes.
- An invariant checker that reads the directory back after every boundary in Program tests and
  asserts (C), table/slot consistency and the residue size.
- Graph replay across directory changes. memcheck and racecheck (CUDA-only tests) on the changed
  cache Ops.
- Adaptation tests:
  - Start from a deliberately wrong initial placement (reversed counts) and require convergence:
    live local coverage within 3 points of the correct-start run after a fixed decode budget.
  - Churn under 2% of moves per minute in steady traffic.
- Speed gate: high-fill C4/C8 improve and no cell regresses beyond noise.

**Phase 3 (adaptive R9700 bank).**
- Per-path move tests: a HIP checksum of the destination slot against the startup CPU checksum,
  for every path of §4.1.
- Fault injection: disk EIO or short read leaves the source and (C) intact and counts the failure;
  a HIP copy deadline poisons the helper; teardown with moves in flight drains within the deadline.
- An epoch test fills a slot being retired with a poison pattern; no round may read it.
- Link interference: decode fixed-work with movement at the rate limit against movement off, at
  most 1% loss.

**Phase 4 (balancing).**
- Exact partition oracle (a CPU implementation of the deterministic greedy over a given directory
  and coefficients) at T = 1, 4, 20, 32, 48, 96, both halves.
- Two-mask local partial against the FP64 oracle.
- `pipeline-check` under `Frozen`.
- Helper-on against CUDA-only KL, top-1 and p99 on the decode-forced 4×512 panel within the §8
  envelope.
- Needle battery 8K–260K.
- Speed gate in all eight cells. Prefill tok/s at 16K and 64K, kept only with unchanged decode.

Lifecycle checks run once on the final phase: retained, RAM and SSD continuations, disposable
turns, interrupted prefill and cancellation, all under `Adaptive`, compared with state exactness
where the contract is exact.

## 13. Phases: size and expected gain

The bounds below come from §2's per-lookup costs and criticality. They are not measurements.

| Phase | Deliverable | Size (approx. LOC incl. tests) | Expected decode gain |
|---|---|---:|---|
| 1 | Per-card timing export, κ and coefficient fitting, merge of the fixed-work tool | 500–700 | 0 (enabler); overhead ≤ 0.3% |
| 2 | One value-ranked 5090 pool (dedicated + lendable), clean-victim rule, RAM slot pool replacing the kept-set store, write-back and drop paths, slow λ, transactions, `Frozen` switch | 2,000–2,800 | High fill: the residue gets 0.7–0.9% of live lookups, about 30 mapped reads (~1.2 ms of 5090 work) per C8 round. Raising dedicated coverage from 57% toward 70% moves ~430 lookups/round off the R9700 (−1.8 ms R9700, +0.7 ms 5090). Bound: **3–8%** at high-fill C4–C12, **0–2%** at low fill (mirrors already adapt), 0–3% at C1. |
| 3 | R9700 bank as slots, movement engine and staging ring, disk single-record reader with checksums, epoch retire, dual copies on the R9700 | 1,500–2,000 | Residue-hot records → R9700 (42 → 4.3 µs per lookup) when the 5090 is full; dual copies for phase 4. Incremental **0–1%** at low fill, **1–3%** at high fill; it mainly protects against traffic shifts. |
| 4 | Balancing partition (decode and prefill), two-mask local partial, coefficient struct | 900–1,300 | Unsplit C1–C4: R9700 → 5090; split C8–C12: 5090 → R9700 within the R9700's slack (≤ the 5090's 1.8–2.0 ms acquire). Bound **1–3%** (fable estimate (a) 1–3% at C1, (b) 1–2% at C4–C6). Prefill +2.5–3.5% if decode is unchanged. |

Order: 1 → 2 → 3 → 4. Each phase merges only after its gate. A phase that fails its speed gate stops
the train, and its result goes to the user.

## 14. Removed paths and contract changes

**Removed (helper mode):**
- `plan_expert_helper`'s role as the runtime placement (it remains the initial placement).
- `ExpertPlacementTier`'s fixed P/H/T meaning, `primary_slot` pinning and pinned pools adopted
  outside the cache view.
- `admission_mask`/`mirror_mask` as separate domains, the static `local_eligibility` partition
  input, `MoeMirrorState` (subsumed by `remote_mask`/clean-victim rules), `kMirrorAdmitCount` and
  mirror pacing, and `flex_tail_weight` and its interpolation.
- The immutable packed helper bank and "the helper keeps every master copy".
- `ExpertHostStore`'s kept-set mode (replaced by the RAM slot pool; CUDA-only keeps the full store).
- "Prefill keeps the static split".
- The T-only `FlexDemand` definition.

**AGENTS.md sentences that change** (exact current text → replacement):
- "for static expert ownership in decode, verification and prefill." → "for adaptive expert
  residency shared with the primary in decode, verification and prefill."
- "In helper mode the primary's fixed expert slots hold a pinned hot set. F3 tail records and
  mirrors of helper-owned F3 records share its flex slots by value: a tail record's live count is
  weighted 10 at one active request, falling linearly to 1 at eight or more, a mirror's is not,
  mirrors enter refill on their second counted lookup, and either class can replace a less valuable
  incumbent past a one-unit deadband. Demand keeps GCLOCK and never evicts a mirror the current layer
  routes. KV reclaims whole low extents first, regardless of class; mirrors use cache-held slots but
  do not count toward idle-KV eviction demand." → "In helper mode every record keeps at least one
  durable executable copy in a primary dedicated slot, a helper bank slot or the expert RAM pool,
  which holds exactly the records without a durable VRAM copy; the artifact is the backing store.
  Copies in KV-lent slots are always clean, so KV reclaim only drops copies. Placement on both cards
  and in RAM adapts by decode value measured with per-card round timing, from the compiled profile
  as initial placement, under deadband, minimum-residency and link rate limits; demand keeps GCLOCK
  and evicts only clean occupants."
- "A decode/verification route whose record is resident on the primary, mirrors included, runs
  there; the helper keeps every master copy." → "A route runs where its record is resident; a route
  whose record is resident on both cards is assigned by a deterministic on-device balancer that
  minimizes the layer's longer side."
- "Mirrors follow earlier traffic, so helper greedy output can depend on prior requests." →
  "Residency and balancing follow earlier traffic, so helper output, prefill included, can depend on
  prior requests."
- "Prefill keeps the static split and streams no windows:" → "Prefill uses the residency frozen for
  its round, never evicts, migrates or counts, and streams no windows:"
- "Startup streams each record once into the fixed slots, helper bank or mapped tail, copying
  selected helper records to warm mirrors in the same pass. The store pins only the tail; mirror
  refills from the helper bank use one pinned record of staging." → "Startup streams each record
  once into its initial location; later movement uses a four-entry dual-registered record staging
  ring and single-record artifact reads."
- "(admittable F3 records beyond the fixed F3 slots, in whole extents)" → "(RAM-only records worth a
  lendable slot, in whole extents)".
- "Compiled routing counts are placement policy, not artifact metadata or continuation state." →
  append "; they set only the initial placement."

The same changes land in the expert-helper document (§3, §6, §11.1, §11.4, §12 mirrors paragraph),
`paged-kv-cache.md` §5 (the lending paragraph: classes become clean copies), `docs/cli.md` (helper
memory and RAM lines) and the plan's helper section, each when its phase merges.

## 15. Risks and open questions

**Risks**
- Live coefficients can be noisy or biased by shape mix. Mitigations: per-class fitting, clamping
  and `Frozen` for A/Bs. Worst case, the balancer degenerates to a mirror-like rule.
- Clean-victim protection can starve demand admission when dedicated slots fill with dirty
  records. Lendable slots and the refill path keep working, and the host demotes via write-back.
- R9700 movement can still disturb mailbox latency below the 1% budget at C1 (the most
  latency-sensitive cell). The rate limit is a knob; C1 movement can be restricted to idle
  periods.
- The two-mask local partial and the balancer touch qualified Ops, so a numerical requalification
  is required.
- Prefill becomes history-dependent. Users comparing repeated prompts see different (within the
  envelope) outputs.

**Open questions for the user**
1. Confirm rejecting disk-only records (the RAM residue is always held, about 4–6 GB at 1M KV). The
   alternative is a disk-fault path in graphs and windows for prefill.
2. Confirm that durable placement may change prefill numerics (expert-helper §11.2's static prefill
   split is dropped).
3. The R9700 movement rate (one record per decode round, about 40–50 records/s): is a slower
   convergence acceptable if C1 shows interference?
4. HIP-register the expert RAM pool (saves a CPU copy per RAM ↔ R9700 move) despite the existing
   rule against it?
5. Should the CUDA-only configuration also get the slow-λ durable layer later, or stay unchanged?
