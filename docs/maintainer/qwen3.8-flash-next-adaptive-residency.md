# Flash-Next adaptive expert residency

Design for adaptive placement of the 24,576 routed-expert records of `qwen3.8-flash-next/f3-fp8-nvfp4`
across the RTX 5090, the R9700 expert helper, host RAM and the `.ninfer` artifact on disk, in helper
mode. It evolves the placement of the [expert-helper design](qwen3.8-flash-next-expert-helper.md)
(§3, §11.1, §11.4) in gated stages. The helper-off configuration is unchanged: its full pinned
store and GCLOCK cache stay as they are. This document is the design authority until the stages
land. Each stage moves its settled contract into the expert-helper document and `AGENTS.md` (§15).
The file is removed when every scheduled stage is merged, parked or abandoned.

## 1. Objective, priorities and recorded decisions

The objective is **minimal decode and verification round time**. In unsplit rounds, a layer costs

`layer = dense_5090 + max(local_5090, exchange + remote_R9700) + join`

and lane-split pipelined rounds (expert-helper §12) cost about
`max(busy_5090, busy_R9700 + exposed_exchange)` over the round.

Priorities, in order:

1. **Decode first.** Value, admission, eviction, movement and balancing optimize decode and
   verification round time. Only decode/verification lookups feed value counters.
2. **Prefill is opportunistic.** Prefill may route to resident copies and use the class rule. It
   never evicts an occupied slot, never starts, delays or consumes the budget of a movement, and
   never changes durable placement. A long prefill can cost decode only what the KV contract
   already makes it cost: the lendable copies over the extents its reservation reclaims.
3. **Reclaim never waits on movement I/O.**
4. **Outputs are deterministic per residency snapshot**, not across histories (§11).
5. **No stage is rejected for a benefit that only appears with a later stage** (§3).

User decisions, recorded:

- **D1.** Experts live in host RAM only when they do not fit on the cards because of the configured
  maximum KV. In stage 2b the RAM pool is pinned once at startup, sized from that maximum KV
  (§7.5), and holds the coldest records. Pinning all non-helper records (about 19–20 GB) is
  rejected. Until 2b, today's RAM tail (the records not on either card at maximum KV) already meets
  this rule.
- **D2.** No disk-only records. No route ever reads the disk, and no graph has a fault path.
- **D3.** Prefill numerics may depend on residency history.
- **D4.** An R9700 movement rate of about one record per decode round (40–50 records/s) is
  acceptable.
- **D5.** When a stage needs direct RAM ↔ R9700 DMA (2b, 3b), the expert RAM pool is registered with
  HIP as well as CUDA. This supersedes expert-helper §5's rule for those stages.
- **D6.** Helper-off is unchanged. Its full pinned store stays. A helper-off RAM-saving variant is
  outside this plan (§14).
- **D7.** The stages are phased as §3 lays out. Stages 2a and 4a ship together, and today's mirror
  readback stays until a disk- or RAM-sourced path for R9700-held records exists.
- **D8.** A second R9700 is anticipated **in data shapes only**: a per-helper location bit, a
  remote slot per helper, per-helper link and cost coefficients, and a `Side` enum in the class rule.
  There is no multi-helper scheduler.

## 2. Evidence

The host has an RTX 5090 (Gen5 x16), an R9700 on PCIe Gen4 x4 behind the chipset, no P2P between the
vendors, 124 GB of RAM, and the artifact on NVMe (`O_DIRECT` single stream 5.3 GB/s). Records are F3
1,996,800 B (22,993) and NVFP4 2,764,800 B (1,583), 50.29 GB in all
(`ninfer/ops/moe_expert_record.h`).

**Offline counts mispredict live traffic.** A CPU analysis compares the held-out Half-B census
(`out/sol/gpu-train/fable-l5-l3/runs/b-c*.counts.json`, p-less, adaptive DFlash, 800K NVFP4 KV)
against the compiled profile:

| Cell | Live lookups in compiled top-6,438 (P at 1M) | Run's own top-6,438 (hindsight) | Set overlap | Live lookups in compiled coldest 1,950 (T at 1M) |
|---|---:|---:|---:|---:|
| C1 | 62.6% | 88.5% | 60% | 0.86% |
| C4 | 58.3% | 85.7% | 58% | 0.87% |
| C8 | 57.1% | 83.5% | 57% | 0.89% |
| C12 | 57.5% | 79.0% | 60% | 0.69% |

The profile predicts 71.1% and 0.10% for these two sets. The hindsight column overfits short runs
and is an upper bound. A placement trained on the other half of the census gains only +4.7 to +6.7
points (fable L3). Most of the gap is therefore conversation-scale locality, and most of it sits on
the R9700/5090 boundary, which only mirrors in lendable slots reach today. The RAM tail carries 0.7–0.9%
of live lookups. So swaps between the RAM tail and dedicated slots alone (stage 2b) move about one
point of coverage, not the 57 → 79–88% gap.

**Per-lookup costs** (fable L3 proxies): 5090 from a slot 1.6–1.8 µs; R9700 4.2–4.9 µs plus the
wire; 5090 from mapped RAM about 42 µs (2.0 MB at 47–49 GB/s inside the expert kernel).

**Critical side** (baseline `d611f6fe`). In unsplit rounds the remote branch is longer: at C1 92.5
against 56.8 µs per layer, and the 5090 waits for 14.0% of the round; at C4 257.5 against 107.8 µs,
and the 5090 waits for 30.5%. In split rounds (C8 K3, C12 K2) the 5090 waits only 7.2% and 7.1% and
is about 93% busy. There, a mapped tail read costs about 40 µs on the critical card, and a mirror
saves almost nothing, because it moves work from the R9700, which has slack, onto the critical 5090.
The 5090's value function (`flex_tail_weight`, which falls to 1 at C8) therefore underprices tail
records by about 20× in split classes. Stage 2a fixes that.

**Prefill** (`out/sol/gpu-train/prefill-mirror/phase-a.md`): the R9700 is the bottleneck, and the
5090 waits for about 17.5% of a 16K prefill. Running resident copies locally projects +2.45–3.53%
at 16K–64K with the current DMA.

**Second R9700.** Two banks hold about 66 GB, more than the 50.3 GB of all records. The helper-on
RAM residue would become 0, durable copies on both cards free, and balancing across three sides the
lever. If the second card takes 5090 lanes (Gen5 x8), mapped reads and refills cost twice as much,
which raises the value of stage 2a.

## 3. Stages, dependencies and gate classes

### 3.1 Gate classes

- **Enabling (E).** Infrastructure that a later stage needs. It is gated on correctness and on **no
  decode regression beyond noise** (|Δ| ≤ 0.5% in every fixed-work cell, §13), never on a speed
  gain.
- **Benefit (B).** Gated on measured speed at the stage's claimed scope.
- **Stacked (S).** When a stage's gain needs a later stage, the two are built as stacked branches,
  and the pair is measured and gated **together**. The earlier stage merges only with or after the
  later one, or alone as enabling under the no-regression gate.

**End-state check for every benefit gate.** Before a benefit stage is rejected, the phase-1 timing
model (§12.2) predicts its marginal gain in the end state, with every later scheduled stage
enabled. If the predicted marginal gain there is at least 1%, the stage is **parked** on its
branch, stacked with the stage that unlocks it, and not abandoned.

### 3.2 Dependency graph

```text
1  timing export + contention probes  (E)
├── 2a criticality-weighted flex value ─┐
├── 4a per-shape-class rule ────────────┴─ one deliverable (B)
│      └── 4b per-layer balancer (B; needs 4a's measured residual slack)
├── 3a restart-time bank refresh  (B, small; no runtime state)
├── M  leftover high-fill tail-read measurement after 2a+4a+3a  (decision, not a stage)
│      └── 2b unified 5090 pool + swaps + adaptive RAM pool  (B, triggered by M)
├── DC disk/RAM-sourced copy path for R9700-held records  (E)
│      └── 3b adaptive R9700 bank  (B)            [stacked with DC]
│      └── mirror readback removal                [only after DC]
└── X  second-helper data shapes  (E; folded into 1, 2a/4a, 2b, DC as they land)
```

### 3.3 Stage table

| Stage | Class | Needs | Stacked pair and why | Gate (§13) |
|---|---|---|---|---|
| 1 | E | — | — | correctness; ≤ 0.3% overhead |
| X | E | 1 | — | no regression; tests over H = 1 and H = 2 shapes (H = 2 CPU-only) |
| 2a + 4a | B | 1 | 2a raises tail value in split classes, which pays only where 4a stops running mirrors locally | speed, C8/C12 high fill |
| 3a | B | 1 | — | live-coverage gain and no speed regression |
| 2b | B or S | 1, M | **2b + 3b**: 2b gains on the R9700/5090 boundary only when R9700 membership adapts. **2b + second helper**: a second bank removes the residue, and 2b's unified pool then serves durable copies on both cards. | alone: C8/C12 high fill; stacked: the pair's gain |
| DC | E | 1 | **DC + 3b**: 3b moves R9700 records without the x4 link only through DC. **DC + mirror removal**: removing the readback without DC would regress coverage. | no regression; per-path checksums |
| 3b | B / S | DC, 2b's directory | **3b + DC** (above) | pair: C1/C4 and high fill C8/C12 |
| 4b | B | 4a | **4b + 2b/3b**: more records on both cards, more to balance | ≥ +1% over 4a in a class |

**Parking rule.** A benefit stage that misses its gate is parked when §12.2's end-state model
predicts it pays at least 1% with its stacked partner. Each parked stage names that partner.

## 4. Stage 1: timing export and probes (enabling)

The implementation is being built on branch `flash-next-residency-p1`.

- **Device-local timestamps**, stored by existing kernels into per-layer rings:
  - `%globaltimer` on CUDA: publish end, acquire start, acquire end, local expert end.
  - `s_memrealtime` on gfx1201: import acquired, expert start, expert end.

  Durations are formed only within one device. One round in eight is copied asynchronously
  (about 9 KB). The host derives per shape class (`rows`, `width`, split, and later the helper
  count) EWMA, p50 and p90 of the 5090 acquire wait (κR, the R9700 critical), the R9700 import wait
  (κ5, the 5090 critical), local and remote busy time, and job and token counts.
- **Fixed-work tool:** the teacher-forced `lanes-trace` round timing is merged into this branch.
- **Probe 1, Gen5 contention:** mailbox import gap and acquire latency at C1 and C8, with and without
  a concurrent 2 MB H2D refill and a burst of 4 × 2 MB.
- **Probe 2, mapped-read SM stall:** 5090 local-expert time against mapped bytes per round at high
  fill, to see whether in-kernel tail reads hold SMs waiting on PCIe.
- **Coefficients file:** JSON per shape class, read by the parity tool for Frozen runs (§11).
- **Gate:** timestamps ordered; durations within 5% of event timing; CUDA memcheck; overhead ≤ 0.3%
  in all eight cells.

## 5. Stage 2a + 4a: criticality-weighted value and the shape-class rule (benefit)

There is no new residency state. Today's P/H/T placement, mirrors and mirror readback stay.

**2a.** `flex_tail_weight(rows)` is replaced by a per-shape-class weight from phase-1 timing:

`W_class = clamp(κ5·c_map / max(ε, net mirror saving), 1, kMoeCacheMaxPrimaryWeight)`

The net mirror saving is `κR·cR − κ5·c5` when the class runs mirrors locally, and 0 when 4a routes
them to the R9700. Refill uses the weight of the latest settled round's class. Demand admission
reads the weight of its graph's class from a device word, so it updates without recapture; this is
a small Op contract change (`primary_weight` passed by device pointer). The mirror value folds in the
share of recent rounds in classes that run mirrors locally. Mirrors that never run locally lose to
tail records.

**4a.** A device struct holds one `Side` decision per shape class for a dual-resident route (the
helper holds it and a mirror is resident): `Primary` or `Helper(h)`. The defaults equal today's
behavior (`Primary`). Phase-1 timing sets `Helper(0)` for classes where the R9700 import wait
exceeds the mirrored routes' remote cost, typically split C8–C12, and keeps `Primary` where the
5090 waits (C1–C4). The partition reads one word per layer. The decision is per class and
deterministic. Split rounds use one class decision for both halves, so the combined local call keeps
its single mask. A prefill class may also choose `Primary` for mirrored routes (phase A's
+2.45–3.53%), merged only if decode is unchanged.

**Size:** about 400–600 LOC including tests. **Expected:** C1 0–0.5%, C4 0–1%, high-fill C8/C12
+1–4%.

## 6. Stage 3a: restart-time bank refresh (benefit, small)

`--expert-route-profile` output accumulated across sessions feeds `generate_expert_helper_profile.py`
(offline, explicit input, rebuild). Startup placement then reflects the durable shift. There is no
runtime state. **Expected:** about +5 points of live local coverage (fable L3: +4.7 to +6.7 points),
0–1% round time. **Gate:** coverage gain in a held-out census, and no speed regression.

## 7. Stage 2b: unified 5090 pool, swaps and adaptive RAM pool (benefit, triggered)

**Trigger (measurement M):** after 2a, 4a and 3a, high-fill C8/C12 still show more than 5 mapped tail
reads per round, or the end-state model gives 2b at least 1% with its stacked partner. **Expected
over 2a:** helper-on 0–2%.

### 7.1 Locations and coverage

| Location | Memory | Durable | Read by |
|---|---|---|---|
| `G5d` | 5090 dedicated slot | yes | 5090 Ops via `expert_table` |
| `G5l` | 5090 lendable slot (whole idle KV extents) | no (KV reclaim drops it) | same |
| `GR[h]` | bank slot of helper h (H = 1 now) | yes | HIP Op via helper h's tables |
| `RAM` | expert RAM pool slot (pinned once, CUDA and HIP mapped) | yes | §7.3 |
| `DISK` | artifact span | backing store | the movement engine |

**Coverage invariant (C):** at every boundary, and at every instant for any record a queued reader
can name, every record has a durable copy (`G5d ∨ GR[·] ∨ RAM`). `G5l` copies are always clean
duplicates. There is no master: the artifact backs every record. Durable copies on both cards
(`G5d ∧ GR`) are capped at `D_max = 0` until 4b's gate shows value. Duplicates for balancing are
mirrors in lendable slots, sourced by today's mirror readback until DC lands (B-1).

### 7.2 Device directory and transactions

The directory lives at fixed addresses in 5090 VRAM:

| Array | Shape |
|---|---|
| `slot_index` (exists) | I32 [512,48] |
| `expert_table` (exists) | I64 [512,48] |
| `ram_table` (replaces `host_table`) | I64 [512,48]: RAM address, or the codec tag only |
| `location` (new) | U8 [512,48]: bit 0 `G5`, bit 1 `RAM`, bit 2 + h `GR[h]` |
| `remote_slot[h]` (new, X) | I32 [H_max = 2][512,48] |
| `remote_mask[h]` (new, X) | U32 [H_max][48,16] |
| `slot_kind` (new) | U8 per 5090 slot: Dedicated or Lendable |

Transitions are stream-ordered, device-checked transactions on the 5090 compute stream. The host acts
only on their feedback:

| Transaction | Device check | Effect |
|---|---|---|
| demand admit | the candidate has a RAM copy; the victim slot is empty or its occupant clean | GCLOCK and filter unchanged |
| lendable refill select/publish | as above; value; source RAM, or a mirror readback | today's protocol |
| durable select/publish | dedicated slot; occupant clean; **source RAM only** | candidate becomes `G5d` |
| `borrow` | lendable only | drops clean copies |
| `add_ram` / `drop_ram` | drop: r keeps `G5d` or `GR`; no reservation names r | edits `ram_table`/`expert_table`; starts the reuse fence |
| `add_remote(h)` / `drop_remote(h)` | drop: r keeps `G5d` or `RAM` | edits `remote_slot[h]`/`remote_mask[h]` |

The host shadow (`ResidencyDirectory`) holds the RAM and bank free lists, the fences, the movement
queue and λ. R9700 matrix scales stay indexed by expert id (`FP32 [512][3]` per layer), so slot
moves carry no scales. Static `admit_eligible` and `local_eligibility` go away; eligibility is read
from `ram_table`, `location` and `remote_mask` on the device.

### 7.3 Reader inventory and reuse fence

| Reader of a RAM address | Stream | When |
|---|---|---|
| `moe_experts` / `moe_experts_local_partial` mapped reads | compute | in round and prefill |
| demand fill `moe_expert_cache_fill(ram_table, …)` | fill | in round |
| next-layer staging (`_stage` candidates and its fill) | fill | in round |
| lendable refill mapped fill | refill copy | boundary → boundary |
| durable swap H2D | durable | boundary → boundary |
| RAM → R9700 H2D (2b/3b) | HIP move | movement |
| write-back D2H into RAM (writer) | durable | movement |
| `borrow` restoring `expert_ptr = ram_table` | compute | address copy only |
| warm start | startup | Loading |

**Fence.** After `drop_ram(r)` commits on the compute stream, the host records event E. The fill,
refill-copy and durable streams wait on E and record their own events. HIP cannot wait on a CUDA
event (M-1), so each RAM slot carries a **last-HIP-use event** recorded after every HIP copy that
touches it. The host returns the slot to the free list only when all CUDA fence events and that HIP
event have completed (polled at boundaries, never waited). Entries holding only a codec tag are
skipped by fill, stage and refill, and demand takes such a record only on a hit.

### 7.4 Movement, write-back and rates

- **Copy, then commit.** Sources stay valid until the commit's feedback.
- **Durable swap** (sole-copy `G5d` occupant v replaced by RAM record r):
  1. Write v back by D2H from its `G5d` slot into a slack RAM slot; `add_ram(v)`.
  2. Durable select evicts v and reserves the slot.
  3. The host records a **compute event after durable select**; the durable stream waits on it
     before the incoming H2D of r (M-1), so v's last readers precede the overwrite.
  4. Publish.
  5. `drop_ram(r)` under the fence.
- **Durable writes are never sourced from a lendable slot (B-3).** A record whose only VRAM copy is
  `G5l` gets its RAM copy from disk.
- **Separate streams and gates (H4, M-2).** Lendable refill keeps its single reservation,
  `refill_done_` and `join_refill`, which KV reclaim joins. Durable moves use the durable stream and
  their own events; reclaim never joins them. Swaps have **their own rate gate**, not the
  zero-demand-miss gate, which never opens at high fill: at most 1 swap per settled round in unsplit
  classes, at most 8 in split classes, none with active prefill. Gen5 durable copies are chunked into
  512 KiB pieces, so a C1 mailbox import never queues behind more than about 10 µs.
- **x4 (2b/3b):** RAM → R9700 only, one record in flight, at most one started per decode round,
  in 256 KiB chunks.
- **NVMe:** one read in flight, yielding to SSD KV restores and spills.
- **Staging:** four entries of 2,768,896 B (676 blocks of 4 KiB, the cover of an unaligned NVFP4
  span), 4 KiB-aligned, registered with both runtimes. They serve as the `O_DIRECT` landing buffers
  and as cross-device staging, replacing the 1,996,800 B mirror readback buffer once DC lands.
  Host total is 11.1 MB.
- **Write-back or drop:**
  - Drop when another durable copy exists.
  - From `G5d`, D2H (about 40 µs).
  - From `GR` while decode runs, read from disk. Use x4 D2H only after 100 ms with no round.
  - RAM copies of records that gained a durable VRAM copy are dropped under the fence.

### 7.5 Slot accounting, sizing and startup fixed point

Per codec c (helper count H):

`RAM_c = N_c − S5_c − Σ_h SR_h,c + D_max,c + K_slack,c`, with `K_slack,F3 = 10` and
`K_slack,NVFP4 = 4` (31.0 MB).

S5 and SR are measured at the configured maximum KV. **Startup computes them as a joint fixed point
(M-3):**
1. Dedicated VRAM depends on the host-mapping reserve.
2. That reserve depends on `RAM_c`.
3. `RAM_c` depends on the dedicated slots.

Iterate from the zero-RAM plan, as the current reserve loop for the tail store does. The iteration
is monotone, at most 8 steps. Otherwise raise `StartupMemoryError`. The same error fires when host
RAM cannot hold the pool beside `--kv-ram-capacity`, the checkpoint slabs, the mailbox, staging and
the 4 GiB floor.

**Sizing (helper on, H = 1; planning estimates; the startup log is exact).** Model: 5090 dedicated
≈ 24.95 GB − 11,664 B × KV tokens − 0.13 GB per lane beyond 8 (calibrated on the measured 64K and
1M placements; the lane term is an estimate). The R9700 bank holds about 33.1 GB (the measured
bank; its per-codec counts come from the startup log).

| KV setting | KV tokens | 5090 dedicated | RAM pool (records) |
|---|---:|---:|---:|
| auto C1 × 64K / × 256K | 65,536 / 262,144 | 25.1 / 22.8 GB | 0 + slack |
| auto C4 × 128K | 524,288 | 19.4 GB | 0 + slack |
| auto C4 × 256K | 1,048,576 | 13.2 GB | 3.9 GB (≈1,980) |
| auto C8 × 64K | 524,288 | 18.8 GB | 0 + slack |
| auto C8 × 128K | 1,048,576 | 12.7 GB | 4.5 GB (≈2,240) |
| auto C8 × 256K | 2,097,152 | 0.5 GB | 16.7 GB (≈8,360) |
| auto C12 × 64K | 786,432 | 15.3 GB | 1.9 GB (≈970) |
| auto C12 × 128K | 1,572,864 | 6.1 GB | 11.1 GB (≈5,560) |
| auto C12 × 256K | 3,145,728 | infeasible | — |
| explicit 1M, C8 (target) | 1,000,000 | 13.3 GB | 3.9 GB (≈1,955; measured T = 1,950) |
| explicit 1.5M, C8 | 1,500,000 | 7.5 GB | 9.7 GB (≈4,880) |

The helper-on RAM pool equals today's tail store at the same KV (D1), and stage 2b changes only its
membership. With two helpers (about 66 GB of banks), every row's RAM pool is 0 + slack.

### 7.6 Churn and value

- **Fast layer** (all 5090 slots): TinyLFU counts from decode lookups (halving about every 0.7 s at
  C8), valued with stage 2a's class weights.
- **Swap deadband:** ×1.25 plus one count unit.
- **Ping-pong guard:** 5 s per (record, slot kind).
- **λ** (host EWMA of decode lookups per second, half-life 10 minutes of wall time, refreshed every
  2 s or 64 rounds) serves only 3b and the `FlexDemand` target: RAM-only records worth a lendable
  slot, in whole extents, recomputed every 2 s with one extent of hysteresis.

## 8. Stage DC: disk- and RAM-sourced copies of R9700-held records (enabling)

DC adds `DISK → staging → 5090` and `DISK → staging → R9700` with CPU checksums against a 196 KB
per-record checksum table computed during the startup stream. Lendable copies of `GR` records (the
mirrors) can then come from disk instead of the x4 readback. The mirror readback is removed **only
when DC is merged**, gated on no regression in mirror hit rate and round time. Disk errors keep the
source, are counted as a typed `ExpertMoveError` in diagnostics, and after three consecutive failures
disable disk sourcing for the Program; the readback stays as the source while it exists. DC is an
enabling stage.

## 9. Stage 3b: adaptive R9700 bank (benefit, stacked with DC)

- The bank becomes slot pools with per-layer tables rewritten between rounds. The HIP graph reads
  them on the device, so it needs no recapture.
- Membership follows λ. Records move RAM → R9700 by direct DMA (D5) or disk → R9700 (DC). The
  R9700 is never read for movement while decode runs.
- Removing a remote copy: `drop_remote(h)` at a boundary; rounds are serialized and joined, so the
  slot is reusable after the feedback.
- Durable duals stay at `D_max = 0` unless 4b wants them.
- **Gate:** the end-state model must project ≥ 1% at C1/C4, or at high fill, for the 3b + DC pair.
  Speed gate on the pair.
- **Expected:** 0–1% at low fill, 1–3% at high fill.

## 10. Stage 4b: per-layer balancer (benefit)

Built only if 4a leaves at least 3% exposed wait in some class. It is a deterministic LPT greedy in
one CTA over dual-resident experts, using per-side linear costs `a + b·n_e`, a wire cost per new
compact token and per-class offsets, all integer nanoseconds. Budget: at most 2 µs per layer. Split
rounds get per-half masks: the combined local call takes two masks and the half boundary, and the
second half's admission protects the union of both halves' local routed sets. A CPU oracle covers
per-half masks. With H = 2, the `Side` enum is ternary, but no three-way scheduler is built.
**Expected:** 0–2% over 4a.

## 11. Numerics, determinism and Frozen

- Copies are exact record copies.
- Moving a route between cards changes the partial it joins and the qualified profile that computes
  it.
- **Contract:** a round's outputs are a pure function of its inputs, the residency snapshot at its
  start and the device policy structs (class weights and decisions). Graph and eager from one
  snapshot are bit-identical. Helper output, prefill included (D3), can depend on prior requests.
  Helper-on results are judged against CUDA-only with expert-helper §8's valid-route envelope.
- **Frozen** (`ProgramOptions::expert_residency`; parity tool and tests only): coefficients and class
  decisions from startup defaults or the phase-1 coefficients file, no λ updates and no boundary
  moves.
  - Frozen reproduces a run only with `--kv-idle-timeout 0`, a fixed request sequence and arrival
    order, and the same startup placement and KV configuration (M-4). Demand admission and KV
    reclaim then evolve identically.
  - Frozen is **not used for speed A/Bs**, because it is unrepresentative. Speed uses the product
    mode under fixed-work teacher forcing.
- The Engine test that holds a repeated request to its solo first token runs under Frozen.
- **Prefill rounds use a fixed residency.** The directory does not change during a prefill round:
  no movement, `join_refill` before the round, no reclaim inside it, and only empty-slot fills.

## 12. Observability and the end-state model

### 12.1 Counters

- Phase-1 per-class timing in `lanes-trace` JSON.
- A destruction line `expert-residency`: records and bytes per location; lookups executed as 5090
  slot, 5090 mapped and R9700; class decisions; swaps, refills, write-backs, disk reads and
  failures; deadband rejections; churn; live local coverage; RAM pool high-water mark.
- `--expert-route-profile` schema v2 with the executed-location split.

### 12.2 End-state model (the sanity check of every benefit gate)

A CPU replay over a recorded route trace (a route dump of the qualification workload) runs the cache,
refill and residency policy of a given stage set. For each layer it uses phase-1 per-class costs: for
unsplit classes `dense + max(local, exchange + remote) + join`, and for split classes the busy-time
form. Both cards use device-local durations only. Validation: it must reproduce the measured
fixed-work round time of the current build within 5% in each cell. For each benefit gate it reports:

1. the stage's predicted marginal gain on the current base;
2. its predicted marginal gain in the end state (every later scheduled stage enabled, plus H = 2
   for 2b);
3. the stacked partner whose presence changes (2) most.

A stage whose measured gain misses its gate but whose (2) is at least 1% is parked with that
partner (§3.1).

## 13. Qualification

Every stage runs:
- the review-before-GPU rule, with NVFP4 KV and both GPU locks;
- at most 2 h of GPU per stage;
- **decode fixed-work round time** at C1/C4/C8/C12 under low fill (4K prompts on 1M KV) and high fill
  (8 × 100K prompts on 1M KV, about 1,008 lendable slots), two alternating pairs.

Stages that reach prefill also measure decode before and after a 128K prefill on another lane,
against a control with the same reservation and no prefill compute. Noise means |Δ| ≤ 0.5%.

| Stage | Class | Correctness | Speed gate | End-state check |
|---|---|---|---|---|
| 1 | E | timestamps ordered; ±5% against events; memcheck | overhead ≤ 0.3% | — |
| X | E | shape tests at H = 1 (GPU) and H = 2 (CPU oracle only) | no regression | — |
| 2a + 4a | B | refill/admit CPU model with class weights, exact on recorded routes; partition oracle for class decisions; graph replay; decode-forced KL panel within the envelope; `pipeline-check` | high-fill C8 or C12 ≥ +1%, no cell worse than −0.5%; decode after 128K prefill unchanged; prefill class change kept only if decode unchanged and prefill ≥ +2% | model with 2b and 3b |
| 3a | B | placement oracle; held-out census coverage | coverage ≥ +3 points; no regression | model with 3b |
| 2b | B/S | exact CPU model of admit/refill/swap; directory invariant checker after every boundary; reuse-fence poison-pattern test (CUDA and HIP slots); swap-ordering test; startup fixed-point oracle; memcheck and racecheck (CUDA-only tests) | alone: high-fill C8/C12 ≥ +1% over 2a+4a; stacked: the pair ≥ +1%; no cell worse than −0.5% | model with 3b and H = 2 |
| DC | E | per-path destination checksums; disk fault injection keeps (C) | no regression; mirror hit rate within 1 point of the readback | — |
| 3b + DC | B/S | epoch poison test; HIP deadline poisons; teardown with moves in flight; C1 mailbox gap ≤ 40 µs added | movement on vs off ≤ 1% loss; pair ≥ +1% in a C1/C4 or high-fill cell | model with 4b |
| 4b | B | balancer oracle (per-half masks, union protection); two-mask partial against FP64; ≤ 2 µs/layer microbenchmark | ≥ +1% over 4a in that class | — |

Lifecycle checks run once on the last merged stage: continuations, disposable turns, interrupted
prefill, cancellation and the needle battery.

## 14. Rejected or out-of-plan alternatives

- **Disk-only records** (D2).
- **Pinning all non-helper records** (D1).
- **Helper-off phase 2** (D6). Helper-off would trade GCLOCK reach for about 13–25 GB of RAM, which
  is a RAM saving, not a speed gain, and would freeze dedicated sole copies. Revisit only as its own
  RAM stage.
- **Durable copies on both cards by default:** `D_max = 0` until 4b.
- **x4-sourced bulk moves while decode runs.**
- **Layer-parallel splits, request partitioning, R9700 drafter/GDN/attention, replicas,
  drafter-predicted prefetch, lower-precision cold experts** (alternatives review).

## 15. Contract changes per stage (AGENTS.md)

- **2a + 4a:**
  - "a tail record's live count is weighted 10 at one active request, falling linearly to 1 at
    eight or more, a mirror's is not" → "a tail record's live count is weighted by the measured
    per-shape-class cost of a mapped read on the critical card relative to a mirror's net saving"
  - "A decode/verification route whose record is resident on the primary, mirrors included, runs
    there; the helper keeps every master copy." → "A decode/verification route runs on the primary
    when its record is resident only there; a mirrored route runs on the side that the device-read
    per-shape-class rule selects; the helper keeps every master copy."
  - If the prefill class change merges: "Prefill keeps the static split and streams no windows:" →
    "Prefill keeps the residency fixed for its round, uses the class rule for mirrored routes, and
    streams no windows:"
- **3a:** "Compiled routing counts are placement policy, not artifact metadata or continuation
  state." → append "; they are regenerated from accumulated route profiles and set only the initial
  placement."
- **2b:**
  - "In helper mode the primary's fixed expert slots hold a pinned hot set." → "In helper mode every
    record keeps at least one durable runnable copy in a primary dedicated slot, a helper bank slot
    or a startup-pinned RAM pool sized from the configured maximum KV; KV-lent copies are always
    duplicates."
  - The flex-class and demand sentences are replaced accordingly. "(admittable F3 records beyond the
    fixed F3 slots, in whole extents)" → "(RAM-only records worth a lendable slot, in whole
    extents)".
- **DC:** "mirror refills from the helper bank use one pinned record of staging" → "mirror refills
  read the artifact through a four-entry staging ring".
- **3b:** "for static expert ownership in decode, verification and prefill" → "for adaptive expert
  residency shared with the primary in decode, verification and prefill"; "the helper keeps every
  master copy" is removed.

The expert-helper document, `paged-kv-cache.md` §5 and `docs/cli.md` change with their stages.

## 16. Risks and open questions

**Risks**
- Class-weight noise. Mitigations: per-class EWMA, clamps, defaults equal to today's behavior.
- Gen5 swap or refill traffic against mapped reads and C1 mailbox latency. Phase-1 probe 1 decides
  the chunk size and the rates.
- A large pinned residue at extreme KV (auto C8 × 256K: about 16.7 GB) is pinned whether or not KV
  fills (D1).
- The end-state model can be wrong. It must reproduce the measured rounds within 5% before any
  gate uses it.

**Open questions**
1. `D_max` after 4b: keep 0, or allow about 256 durable copies on both cards (about 0.5 GB of RAM)?
2. Should the per-lane VRAM term in §7.5 be measured at C1/C12 before 2b?
3. Second helper: should X include the H = 2 GPU test harness now (needs the hardware), or only the
   CPU shape tests?
