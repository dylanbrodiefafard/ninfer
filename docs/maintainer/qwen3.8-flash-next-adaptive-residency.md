# Flash-Next adaptive expert residency

Design for adaptive placement of the 24,576 routed-expert records of `qwen3.8-flash-next/f3-fp8-nvfp4`
across the RTX 5090, the R9700 expert helper (or two), host RAM and the `.ninfer` artifact on disk,
in helper mode. It evolves the placement of the [expert-helper design](qwen3.8-flash-next-expert-helper.md)
(§3, §11.1, §11.4) in gated stages. The helper-off configuration is unchanged: its full pinned store
and GCLOCK cache stay. This document is the design authority until the stages land. Each stage moves
its settled contract into the expert-helper document and `AGENTS.md` (§15). The file is removed
when every scheduled stage is merged, parked or abandoned.

## 1. Objective, priorities and recorded decisions

The objective is **minimal decode and verification round time**. For unsplit rounds, a layer costs

`layer = dense_5090 + max(local_5090, exchange + remote_R9700) + join`

For lane-split pipelined rounds (expert-helper §12), a round costs about
`max(busy_5090, busy_R9700 + exposed_exchange)`.

Priorities, in order:

1. **Decode first.** Value, admission, eviction, movement and balancing optimize decode and
   verification round time. Only decode/verification lookups feed value counters.
2. **Prefill is opportunistic.** From stage 2a, prefill never evicts an occupied slot (§5.2). No
   stage lets prefill start or delay a movement, or change durable placement. A super-chunk's KV
   reservation still reclaims lendable extents before its prefill round, because that is the KV
   contract, not prefill admission.
3. **Reclaim never waits on movement I/O.**
4. **Outputs are deterministic per residency snapshot and policy table**, not across histories
   (§11).
5. **No stage is rejected for a benefit that only appears with a later stage** (§3).

User decisions, recorded:

- **D1.** Experts live in host RAM only when they do not fit on the cards because of the configured
  maximum KV. In stage 2b the RAM pool is pinned once at startup, sized from that maximum KV (§7.5),
  and holds the coldest records. Pinning all non-helper records (about 19–20 GB) is rejected.
  Until 2b, today's tail store (the records on neither card at maximum KV) already meets this.
- **D2.** No disk-only records. No route reads the disk, and no graph has a fault path.
- **D3.** Prefill numerics may depend on residency history.
- **D4.** An R9700 movement rate of about one record per decode round (40–50 records/s) is
  acceptable.
- **D5.** When a stage needs direct RAM ↔ R9700 DMA (2b, 3b), the expert RAM pool is registered with
  HIP as well as CUDA, superseding expert-helper §5's rule for those stages.
- **D6.** Helper-off is unchanged (§14).
- **D7.** The stage order is that of §3.2 (alternatives check 3). Stage 2a is a fixed weight table,
  and stage 4a takes its decisions fixed at startup. Neither has a live feedback loop. Today's
  mirror readback stays until DC.
- **D8.** A second R9700 appears in data shapes only: a per-helper location bit, `remote_slot[H]`,
  per-helper link and cost coefficients, and a `Side` enum. There is no multi-helper scheduler. The
  decision to add a second card is taken at M, before any 2b work.

The current offline placement (the compiled profile through `plan_expert_helper`) is the **initial
placement**.

## 2. Evidence

The host has an RTX 5090 (Gen5 x16), an R9700 on PCIe Gen4 x4 behind the chipset, no P2P between the
vendors, 124 GB of RAM, and the artifact on NVMe (`O_DIRECT` single stream 5.3 GB/s). Records are F3
1,996,800 B (22,993) and NVFP4 2,764,800 B (1,583): 50.29 GB in all.

**Offline counts mispredict live traffic.** A CPU analysis compares the held-out Half-B census
(`out/sol/gpu-train/fable-l5-l3/runs/b-c*.counts.json`, p-less, adaptive DFlash, 800K NVFP4 KV)
against the compiled profile:

| Cell | Live lookups in compiled top-6,438 (P at 1M) | Run's own top-6,438 (hindsight) | Set overlap | Live lookups in compiled coldest 1,950 (T at 1M) |
|---|---:|---:|---:|---:|
| C1 | 62.6% | 88.5% | 60% | 0.86% |
| C4 | 58.3% | 85.7% | 58% | 0.87% |
| C8 | 57.1% | 83.5% | 57% | 0.89% |
| C12 | 57.5% | 79.0% | 60% | 0.69% |

The profile predicts 71.1% and 0.10%. A placement trained on the other half gains only +4.7 to
+6.7 points (fable L3), so most of the gap is conversation-scale locality on the R9700/5090
boundary. Only mirrors in lendable slots reach that boundary today. The RAM tail carries 0.7–0.9%
of live lookups, so tail-only swaps (2b) move about one point of coverage.

**Per-lookup costs** (fable L3 proxies): 5090 from a slot 1.6–1.8 µs; R9700 4.2–4.9 µs plus the
wire; 5090 from mapped RAM about 42 µs (2.0 MB at 47–49 GB/s inside the expert kernel).

**Critical side** (baseline `d611f6fe`):

- Unsplit C1: remote branch 92.5 µs per layer against 56.8 µs local; the 5090 waits for 14.0% of the
  round.
- Unsplit C4: 257.5 against 107.8 µs; the 5090 waits for 30.5% of the round.
- Split C8 K3 and C12 K2: the 5090 waits only 7.2% and 7.1% and is about 93% busy.

In split classes a mapped tail read costs about 40 µs on the critical card, and a mirror saves
almost nothing, because it moves work from the R9700, which has slack, onto the critical 5090.
`flex_tail_weight` falls to 1 at C8, so it underprices tail records there. In unsplit classes
(C1–C4) today's weights already favor mirrors correctly: one 42 µs mapped read exceeds the about
35 µs per-layer local slack at C1, which a linear criticality weight would misprice.

**Prefill** (`out/sol/gpu-train/prefill-mirror/phase-a.md`): the R9700 is the bottleneck and the 5090
waits for about 17.5% of a 16K prefill. Running resident copies locally projects +2.45–3.53% at
16K–64K with the current DMA.

**Second R9700.** Two banks hold about 66 GB, more than the 50.3 GB of all records. With two
helpers the helper-on tail is therefore 0. Stage 2a, stage 2b and probe 2 then lose their purpose.
Durable copies on both cards become free, and balancing across three sides (4a + 4b) becomes the
lever. A Gen5 x8 5090 link would double the cost of any remaining mapped read or refill, but with no
tail there are none. So the second-card decision comes at M, before 2b, and DC is not moved earlier.

## 3. Stages, dependencies and gate classes

### 3.1 Gate classes

- **Enabling (E).** Gated on correctness and on **no decode regression beyond noise**: per cell
  |Δ| ≤ 0.5%, the same threshold for overhead (§13). Never gated on a speed gain.
- **Benefit (B).** Gated on measured speed at the stage's claimed scope.
- **Stacked (S).** When a stage's gain needs a later stage, they are built as stacked branches and
  measured and gated **together**. The earlier stage merges only with or after the later one, or
  alone under the E gate.
- **Parked pending hardware (P).** The gain needs hardware that is absent (a second R9700). The
  stage may merge under the E gate; its benefit gate runs when the hardware exists.

**Parking rule.** A benefit stage that misses its gate is parked with its stacked partner, not
abandoned, when stage 1b's model gives its end-state marginal gain an uncertainty interval that
includes 1% or more (§4.2).

### 3.2 Order and dependency graph

Stage RM (§17, user decisions D9–D12) supersedes this order and the gates of 2b, 3b and DC for
movement between P, H and RAM; the graph below still orders the stages RM excludes.

```text
2a  fixed per-class flex weight table           (B; buildable before or alongside 1; uses the
    + prefill empty-slot-only admission                existing fixed-work lanes-trace timing)
1   device-local timing, counters, probes 1-2   (E)
└── 1b  route dump + CPU replay model           (E; own validation gate)
    ├── 4a  startup-fixed per-class Side table  (E now; B together with 4b at H = 2: P)
    ├── 3a  restart-time bank refresh           (B, small)
    ├── TS  copy-engine tail staging            (B; only if probe 2 shows SM stalls)
    └── M   leftover high-fill tail reads + second-card decision   (decision point)
        ├── one helper:  2b unified pool/swaps  (B, triggered)  ──┐
        │                 DC disk/RAM-sourced copies (E)         ├─ stack 2b → 3b → DC
        │                 3b adaptive R9700 bank (B)           ──┘
        └── two helpers: 4b balancer over three sides (B, with 4a)
X   second-helper data shapes: folded into 1, 4a, 2b and DC as they land   (E)
```

### 3.3 Stage table

| Stage | Class | Needs | Stacked partner | Gate (§13) |
|---|---|---|---|---|
| 2a | B | fixed-work timing (exists) | — | high-fill C8/C12 |
| 1 | E | — | — | correctness, overhead ≤ 0.5% |
| 1b | E | 1 | — | reproduces measured deltas (§4.2) |
| 4a | E / P | 1, 1b | **4b at H = 2** (the `Side` lever pays with three sides) | E now; B with 4b on two helpers |
| 3a | B | 1 | — | coverage + no regression |
| TS | B | probe 2 evidence | — | C8/C12 |
| 2b | B / S | M (one helper) | **2b → 3b → DC**: 2b's gain on the R9700/5090 boundary needs adaptive R9700 membership (3b), which needs x4-free sourcing (DC). **2b with two helpers** is parked pending hardware (its purpose largely disappears with zero tail). | alone: C8/C12 high fill; stacked: the triple's gain |
| DC | E | 1 | **DC + mirror-readback removal** (removing the readback without DC regresses coverage) | E; mirror hit rate within 1 point |
| 3b | B / S | DC, 2b's directory | 2b → 3b → DC triple | the triple |
| 4b | B / P | 4a | 4a at H = 2 | ≥ +1% over 4a in a class; H = 2 parked pending hardware |
| X | E | — | — | shapes at H = 1 (GPU) and H = 2 (CPU oracle) |

## 4. Stages 1 and 1b (enabling)

### 4.1 Stage 1: timing, counters and probes

Being built on `flash-next-residency-p1`.

- **Device-local timestamps** stored by existing kernels into per-layer rings. On CUDA
  (`%globaltimer`): publish end, acquire start, acquire end, local expert end. On gfx1201
  (`s_memrealtime`): import acquired, expert start, expert end. Durations come only from one
  device. One round in eight is copied asynchronously, about 9 KB.
- **Validation as per-round sums over named spans:** Σ layers of acquire wait, local experts, import
  wait and HIP experts per round, against CUDA/HIP event-timed round spans. Agreement within 5% per
  round sum; per-layer values are not gated, because globaltimer granularity is too coarse.
- **Counters per layer and round:** mapped tail reads (count and bytes); resident-local, mirrored-local
  and remote routes; extra packet tokens (compact tokens present only because of remote routes);
  bytes per link per round (x4 mailbox, x4 movement, Gen5 mapped reads, Gen5 copies, NVMe). Per-link
  bytes let costs rescale to a different link, such as a Gen5 x8 5090.
- **Probe 1:** Gen5 refill against the mailbox import gap and acquire latency at C1 and C8, with no
  concurrent copy, one 2 MB H2D, and 4 × 2 MB.
- **Probe 2:** mapped-read SM stalls. The 5090 local-expert time against mapped bytes per round is
  swept with a **controlled knob**: a diagnostic `ProgramOptions::flex_slot_cap` that bounds held flex
  slots, which sets the tail-read count.
- **Coefficients file:** per-class JSON (costs, waits, per-link bytes), written by `lanes-trace`. It
  is the only input of 4a's table and of 1b.
- **Gate (E):** span sums within 5%; CUDA memcheck; overhead ≤ 0.5% per cell.

### 4.2 Stage 1b: end-state model

- **Route dump:** per round, its shape class, the weight W and class decisions in force, routed
  experts per layer and packet, and the residency events at its boundary. It comes from the parity
  tool under fixed-work teacher forcing.
- **CPU replay** (extends `tools/parity/qwen3_8_flash_next/replay_cache.py`): it runs the
  admit/refill/residency policy of a given stage set. Per layer it uses the coefficients file's
  per-class costs: for unsplit classes `dense + max(local, exchange + remote) + join`, for split
  classes the busy-time form.
- **Validation on measured deltas, not absolute time:** the model must reproduce known A/B deltas
  with stated intervals:
  - split at rows ≥ 5: −0.81 ms at C5 and −0.93 ms at C6 (fixed-work);
  - mirrors against the base: −12.3% C8 4K;
  - high fill +2.1%.

  The gate is that every measured delta lies inside the model's interval and the intervals are no
  wider than ±0.3 ms or ±30%. It also reports a 2a delta once 2a is measured.
- **Use:** for each benefit gate, the stage's predicted marginal gain on the current base and in the
  end state (every later scheduled stage; H = 2 where marked P), each with its interval. A stage is
  parked, not abandoned, when the end-state interval includes 1%.

## 5. Stage 2a: fixed per-class weight table, prefill empty-slot admission (benefit)

### 5.1 Weight table

No live κ and no new residency state; mirrors and the readback stay. A round's class is (`rows`,
`width`, `HelperRoundSplit`), with `HelperRoundSplit` from `ExpertHelper::round_split`. The table:

| Class | `W_class` |
|---|---|
| `Halves` (pipelined split rounds) | `kMoeCacheMaxPrimaryWeight` (1024) |
| `Whole`, including eager verification with `RoundSchedule::Whole` | `flex_tail_weight(rows)`, today's value (10 at C1, 6 at C4) |

C1 and C4 pricing is therefore unchanged, which resolves the mispricing risk of a linear
criticality weight. Any refinement of the split entry is derived **offline** from the coefficients
file and compiled in, never fed back live.

- **Demand admission:** the weight is fixed by the graph shape, as today, since class = shape. No
  device word is needed, and the host range check stays where it is.
- **Refill:** W = the round-share-weighted mean of `W_class` over the last 64 settled decode rounds,
  integer, clamped to [1, 1024]. Adaptive K and split/unsplit alternation therefore do not flip it
  per round.
- **Warm start** (`plan_warm_flex`): the class of the configured lanes at the startup draft ceiling.

### 5.2 Prefill admission

Today prefill admits with `EveryMiss` (its rows are below 2) and may evict lendable occupants, mirrors
included, under the weighted comparison. Stage 2a adds `MoeCacheAdmission::EmptyOnly`: prefill
fills only empty slots and counts nothing. KV reservations at super-chunk boundaries still reclaim
extents before the prefill round. That is the KV contract and is unchanged; refill restores the
lost copies once extents return.

**Size:** about 80–150 LOC plus the Op's `EmptyOnly` mode and its oracle case. **Expected:** +1–3% at
high-fill C8/C12, 0% at C1/C4. Prefill tok/s may fall slightly where tail records were admitted
mid-prefill; it is reported, and decode-after-prefill is the gate.

## 6. Stage 4a: startup-fixed per-class Side table (enabling; parked pending hardware)

A device struct holds one `Side` per class: `Primary` or `Helper(h)`. It decides where a route goes
whose record is resident on the 5090 and on helper h. The struct is written once at startup from the
coefficients file and never changed while serving, so it has no decision loop. The default is
`Primary` everywhere, today's behavior. The partition reads one word per layer for the round's class
(indexed by the class id fixed at capture). Split rounds use one decision for both halves, so the
combined local call keeps a single mask.

At H = 1, a file may set `Helper(0)` for split classes, worth 0–1% at C8/C12. The value is
enabling: the `Side` lever for a second card. **Gate:** E with the default table and with the file's
table. The benefit gate runs on 4a + 4b at H = 2 (P). **Size:** about 250–400 LOC.

## 6a. Stage 3a: restart-time bank refresh (benefit, small)

Accumulated `--expert-route-profile` output feeds `generate_expert_helper_profile.py` (offline,
explicit input, rebuild), so startup placement reflects the durable shift. There is no runtime
state. **Expected:** about +5 points of live local coverage, 0–1% round time. **Gate:** coverage
gain ≥ 3 points on a held-out census, and E on speed.

## 6b. Stage TS: copy-engine tail staging (benefit, conditional)

Only if probe 2 shows the 5090's SMs stalling on mapped reads. During the split overlap, the copy
engine stages the next layer's routed tail records into a small slot ring, so the expert kernel
reads them from VRAM. The numerics are unchanged, since the bytes are the same.
**Expected:** 0.5–2% at C8/C12. **Gate:** B at C8/C12, E elsewhere.

## 7. Stage 2b: unified 5090 pool, swaps and adaptive RAM pool (benefit, triggered)

**Trigger (decision point M, one helper only):** after 2a, 4a and 3a, high-fill C8/C12 still show
more than 5 mapped tail reads per round, or stage 1b's model gives the 2b → 3b → DC triple an
interval that includes 1%. With a second helper the tail is 0 and 2b is parked pending hardware.
**Expected over 2a:** 0–2%.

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
  C8), valued with stage 2a's class table.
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

## 9. Stage 3b: adaptive R9700 bank (benefit, stacked 2b → 3b → DC)

- The bank becomes slot pools with per-layer tables rewritten between rounds. The HIP graph reads
  them on the device, so it needs no recapture.
- Membership follows λ. Records move RAM → R9700 by direct DMA (D5) or disk → R9700 (DC). The
  R9700 is never read for movement while decode runs.
- Removing a remote copy: `drop_remote(h)` at a boundary; rounds are serialized and joined, so the
  slot is reusable after the feedback.
- Durable duals stay at `D_max = 0` unless 4b wants them.
- **Gate:** measured on the 2b → 3b → DC triple. Stage 1b's model must give the triple an interval
  that includes ≥ 1% at C1/C4 or at high fill before the build starts.
- **Expected:** 0–1% at low fill, 1–3% at high fill.

## 10. Stage 4b: per-layer balancer (benefit)

With one helper, 4b is built only if 4a leaves at least 3% exposed wait in some class. With two
helpers it is the main lever, gated with 4a at H = 2. It is a deterministic LPT greedy in
one CTA over dual-resident experts, using per-side linear costs `a + b·n_e`, a wire cost per new
compact token and per-class offsets, all integer nanoseconds. Budget: at most 2 µs per layer. Split
rounds get per-half masks: the combined local call takes two masks and the half boundary, and the
second half's admission protects the union of both halves' local routed sets. A CPU oracle covers
per-half masks. At H = 2, `Side` has three values, and the greedy assigns each dual-resident expert among the sides that hold it; this is not a general multi-helper scheduler.
**Expected:** 0–2% over 4a.

## 11. Numerics, determinism and Frozen

- Copies are exact record copies.
- Moving a route between cards changes the partial it joins and the qualified profile that computes
  it.
- **Contract:** a round's outputs are a pure function of its inputs, the residency snapshot at its
  start, the compiled 2a table and the startup 4a table. Graph and eager execution from one snapshot
  are bit-identical. Helper output, prefill included (D3), can depend on prior requests. Helper-on
  results are judged against CUDA-only with expert-helper §8's valid-route envelope.
- **Frozen** (`ProgramOptions::expert_residency`; parity tool and tests only, from 2b): no λ updates
  and no boundary moves. The 2a and 4a tables are fixed anyway.
  - Frozen reproduces a run only with `--kv-idle-timeout 0`, a fixed request sequence and arrival
    order, and the same startup placement, KV configuration and coefficients file.
  - It is **not used for speed A/Bs**. Speed uses the product mode under fixed-work teacher forcing.
- **Prefill rounds use a fixed residency.** From 2a, prefill admits only into empty slots. From 2b,
  nothing moves during a prefill round, and `join_refill` precedes it.

## 12. Observability

- Stage-1 per-class timing, per-layer counters and per-link bytes in `lanes-trace` JSON and in the
  coefficients file.
- The route dump of stage 1b.
- A destruction line `expert-residency`:
  - records and bytes per location;
  - lookups executed as 5090 slot, 5090 mapped and R9700;
  - class weight and `Side` in force;
  - refills, swaps, write-backs, disk reads and failures;
  - deadband rejections, churn, live local coverage and the RAM pool high-water mark.
- `--expert-route-profile` schema v2 with the executed-location split.

## 13. Qualification

**Common rules:**
- Review before GPU work, NVFP4 KV, both GPU locks, at most 2 h of GPU per stage.
- **Decode fixed-work round time** at C1/C4/C8/C12 under low fill (4K prompts on 1M KV) and high fill
  (8 × 100K prompts on 1M KV, about 1,008 lendable slots), two alternating pairs. Noise and the
  E-gate threshold are |Δ| ≤ 0.5% per cell.
- Stages that reach prefill (2a, 4a if its file sets a prefill class, 2b) also measure decode before
  and after a 128K prefill on another lane, against a control with the same reservation and no
  prefill compute.

| Stage | Class | Correctness | Speed gate | End-state check (1b) |
|---|---|---|---|---|
| 2a | B | refill/admit CPU model with the class table, exact on recorded routes; `EmptyOnly` oracle case; graph replay; `pipeline-check` | high-fill C8 or C12 ≥ +1%; no cell worse than −0.5%; decode after 128K prefill within 0.5% of control | with 4a and 2b; uses the fixed-work A/B until 1b exists |
| 1 | E | span sums within 5%; memcheck | overhead ≤ 0.5% | — |
| 1b | E | measured deltas inside the model's intervals; intervals ≤ ±0.3 ms or ±30% | — | — |
| 4a | E / P | partition oracle for class decisions; graph replay; decode-forced KL panel with a file table | E with the default and the file table | 4a + 4b at H = 2 |
| 3a | B | placement oracle; held-out coverage | coverage ≥ +3 points; E on speed | with 3b |
| TS | B | staged bytes equal mapped bytes (exact); memcheck/racecheck | C8/C12 ≥ +0.5%; E elsewhere | — |
| 2b | B / S | exact CPU model of admit/refill/swap; directory invariant checker after every boundary; reuse-fence poison tests (CUDA and HIP); swap ordering; startup fixed point | alone: high-fill C8/C12 ≥ +1% over the base; stacked: the 2b → 3b → DC triple ≥ +1%; no cell worse than −0.5% | triple; H = 2 (P) |
| DC | E | per-path destination checksums; disk fault injection keeps (C) | E; mirror hit rate within 1 point of the readback | — |
| 3b | B / S | epoch poison test; HIP deadline poisons; teardown with moves in flight; C1 mailbox gap ≤ 40 µs added | movement on vs off ≤ 1% loss; triple ≥ +1% in a C1/C4 or high-fill cell | with 4b |
| 4b | B / P | balancer oracle (per-half masks, union protection); two-mask partial against FP64; ≤ 2 µs/layer microbenchmark | ≥ +1% over 4a in that class; at H = 2 the 4a + 4b benefit gate | — |
| X | E | shape tests at H = 1 (GPU) and H = 2 (CPU oracle) | E | — |

Lifecycle checks run once on the last merged stage: continuations, disposable turns, interrupted
prefill, cancellation and the needle battery.

**Expected gains** (bounds, not measurements):

| Stage | Expected decode gain |
|---|---|
| 2a | +1–3% at high-fill C8/C12, 0% at C1/C4 |
| 4a alone | 0–1% at C8/C12 |
| 3a | 0–1% |
| TS (conditional) | 0.5–2% at C8/C12 |
| 2b over 2a | 0–2% |
| 3b | 1–3% at high fill |
| 4b | 0–2% over 4a; the main lever at H = 2 |

## 14. Rejected or out-of-plan alternatives

- **Disk-only records** (D2).
- **Pinning all non-helper records** (D1).
- **Helper-off changes** (D6). Helper-off would trade GCLOCK reach for 13–25 GB of RAM, and would
  freeze dedicated sole copies.
- **Live κ in 2a, or online 4a flipping:** both feed back on their own measurement, which makes
  them unstable.
- **Moving DC earlier.**
- **Durable copies on both cards by default:** `D_max = 0` until 4b.
- **x4-sourced bulk moves while decode runs.**
- **Layer-parallel splits, request partitioning, R9700 drafter/GDN/attention, replicas,
  drafter-predicted prefetch, lower-precision cold experts.**

## 15. Contract changes per stage (AGENTS.md)

- **2a:**
  - "a tail record's live count is weighted 10 at one active request, falling linearly to 1 at
    eight or more, a mirror's is not" → "a tail record's live count is weighted by a compiled
    per-shape-class table (today's 10-to-1 interpolation for unsplit rounds, the maximum weight for
    pipelined rounds); a mirror's is not"
  - Add "Prefill admits only into empty expert slots."
- **4a:** "A decode/verification route whose record is resident on the primary, mirrors included,
  runs there; the helper keeps every master copy." → "A decode/verification route whose record is
  resident only on the primary runs there; a mirrored route runs on the side that a startup-fixed
  per-shape-class table selects (primary by default); the helper keeps every master copy."
- **3a:** "Compiled routing counts are placement policy, not artifact metadata or continuation
  state." → append "; they are regenerated from accumulated route profiles and set only the initial
  placement."
- **2b:**
  - "In helper mode the primary's fixed expert slots hold a pinned hot set." → "In helper mode every
    record keeps at least one durable runnable copy in a primary dedicated slot, a helper bank slot
    or a startup-pinned RAM pool sized from the configured maximum KV; KV-lent copies are always
    duplicates."
  - "(admittable F3 records beyond the fixed F3 slots, in whole extents)" → "(RAM-only records worth
    a lendable slot, in whole extents)"
- **DC:** "mirror refills from the helper bank use one pinned record of staging" → "mirror refills
  read the artifact through a four-entry staging ring".
- **3b:** "for static expert ownership in decode, verification and prefill" → "for adaptive expert
  residency shared with the primary in decode, verification and prefill"; "the helper keeps every
  master copy" is removed.

The expert-helper document, `paged-kv-cache.md` §5 and `docs/cli.md` change with their stages.

## 16. Risks and open questions

**Risks**
- Gen5 traffic (refill, swaps, TS staging) against mapped reads and C1 mailbox latency. Probe 1
  sets the chunk sizes and rates.
- The 1b model may fail validation. Benefit gates then use measured A/Bs only, and no stage is
  parked on model evidence.
- A large pinned residue at extreme KV in 2b (auto C8 × 256K: about 16.7 GB), pinned whether or not
  KV fills (D1).

**Open questions**
1. `D_max` after 4b: keep 0, or allow about 256 durable copies on both cards (about 0.5 GB of RAM)?
2. Should the per-lane VRAM term in §7.5 be measured at C1/C12 before 2b?
3. Should X include an H = 2 GPU harness now, or only CPU shape tests?

## 17. Stage RM: runtime movement between the 5090, the R9700 and host RAM

Reviews: `out/sol/gpu-train/adaptive-residency/review-rm-correctness.md` (B1, H1–H4, M1–M6, L1–L7,
and the re-check's N1–N8)
and `review-rm-alternatives.md` (changes 2–4 adopted; change 1, the snapshot history, is built
separately on `flash-next-route-history`).

### 17.1 Direction and scope

User decisions of 2026-11-23, which take precedence over §3, §7.6, §9 and §13 where they conflict:

- **D9.** Movement is built now. The prerequisites on stage 1b's model and decision point M are
  lifted for RM. Stage 1b's replay model failed validation (3 of 8 gating cases;
  `out/sol/gpu-train/residency-1b/summary.txt`), so nothing in RM is sized or predicted from it.
- **D10.** Intermediate steps are gated on correctness and the absence of bugs only. There are no
  speed A/Bs and no fixed-work timing gates. The finished feature is measured on real serving, on
  against off, with the paired telemetry of §17.4.
- **D11.** `--expert-residency static|adaptive` (CLI and serve, helper mode only; default `static`)
  selects movement. `static` keeps the startup placement for the process lifetime. Its storage
  layout and slot sizing equal the base. Its startup placement equals the base whenever the base's
  bank is at most 33,403,437,056 bytes, the fixed bank bound of §17.2 (for example the production
  C12, 1M-token KV shape, whose bank is 33.25 GB); for the same inputs and the same mirror set its
  outputs are then bit-identical to the base. Shapes whose base bank exceeded the bound, such as
  decode-max 12 at small KV with a 620–633 MB reserve (33.48–33.51 GB banks), move about 36 of the
  coldest F3 records from the bank to the host tail, so their H, tail, mirror domain and warm set
  differ from the base and greedy helper output changes against base `9cb766cb0`; the placement
  is still reproducible across restarts. These identities refer to a base with §19's
  NVFP4-first bank order. Against an earlier base, a placement is identical exactly when that
  base's tail held no NVFP4 record (every full-coverage placement). The production 1M-token KV
  shape, whose earlier tail held 125 NVFP4 records, is not.
- **D12.** Policy rates, thresholds, gates and costs are startup parameters
  (`ProgramOptions::expert_movement`; the main ones have CLI and serve flags), so serving evidence
  can retune them without a rebuild.

**Why the lever is movement, not a better static profile.** A day of production traffic has at
least two **regimes**. A placement compiled on one regime serves the other 13–15 points worse at
high fill (no flex) and 5–6 points worse with full flex. The 10:28–14:30 placement served 55.4% of
the 14:30–20:10 routes locally without flex, while the afternoon's own placement served 70.8%.
Blending the regimes' counts is worse than either one. A restart-time refresh (3a) cannot follow
a change within the day, so placement has to move at runtime. About 85% of routes go through P or H,
which are fixed today. The census replay (alternatives review §2.2) puts the converged gain at
about 30% less R9700 expert work under a regime mismatch.

**RM** is the smallest end-to-end slice of the 2b → 3b → DC stack that moves records between P, H
and RAM while serving. It contains §7's directory, durable moves, reuse fences and RAM pool, but
gives every location a fixed per-codec capacity. It contains §9's adaptive bank membership, with
direct RAM ↔ R9700 DMA (D5) as the only x4 path. It adds one slow policy (§17.4).

RM excludes:

- the unified fast layer over dedicated slots (§7.6, first item);
- every lendable-slot change, including stage 2a's table;
- DC;
- 4a/4b, `D_max > 0` and H = 2 (§17.9).

### 17.2 Locations, slots and capacities

A **slot** is a record-sized, 256-byte-aligned address of one codec in one location. A location's
slot set is fixed at startup.

| Location | Slots of codec c | Count |
|---|---|---|
| `P` | the 5090 fixed pools, unchanged (`P_c` slots) | `P_c` |
| `H` | the R9700 bank at today's packed layer-major offsets: each H record's startup offset is a slot of its codec | `H_c` |
| `RAM` | the pinned host store at today's packed layer-major offsets (chunk sizes unchanged), plus, in `adaptive` mode only, `K_c` slack slots in one further pinned chunk | `T_c` (+ `K_c`) |

- `K_F3 = K_NVFP4 = 8` (38 MB). `static` has no slack chunk, so its layout and the startup mapping
  reserve (`tail_store_mapping_bytes`) are those of the base, and so is its startup placement
  wherever the bank bound below does not bind. Test 4 checks this line by line at full-coverage
  placements, where it never binds; the capped shapes are not covered by an identity check.
- Every move stays within a codec, so each location's occupied count per codec stays constant.
  Only slack slots are in use transiently. The admittable F3 count that `FlexDemand` uses stays
  `T_F3`.
- **R9700 mapping of the RAM pool (adaptive only).** Each RAM chunk is registered with HIP once,
  after the record pass, by `ExpertHelperSet::register_ram_pool`, which owns the registrations. Its
  R9700 page-table cost comes out of the helper's VRAM. Helper construction measures it by
  registering a 256 MiB CUDA-pinned probe and sampling free VRAM. `ExpertHelper::plan` charges
  each started 256 MiB of the pool plus one unit per chunk at that cost and finds the fixed point:
  a smaller bank leaves a larger tail to register, so it replans until the reserve covers its own
  plan (M2). `ExpertHelper::charge_host_registration` checks the measured registrations against
  that reserve plus the helper's 32 MiB allocator headroom. On the R9700 with ROCm 7.1 the probe
  measures 0 bytes (the mapping does not lower reported free VRAM).
- **Bank allocation limit (both modes).** One `hipMalloc` of the whole bank budget can fail with
  free VRAM to spare. On the R9700, 33.55 GB failed with about 340 MB more free, and the largest
  allocation that succeeded varied between runs from 33.48 GB to 33.54 GB (about total VRAM
  less 670 to 730 MB). The bank budget is therefore at most the device's total VRAM less a fixed
  768 MiB, a bound that depends only on the device, so a restart reproduces the placement; a bank
  allocation that still fails stops startup with an error naming that bound. Before this, a
  startup whose bank filled the budget (a host tail beside the bank) failed intermittently with
  "allocate device buffer: out of memory", for example `--with-helper --flex-refill` at two lanes
  on base 5d02b5ce6 (3 of 3 runs), and 8 lanes with a 5 GiB primary cache (1 of 3). Placements whose
  bank is within the bound (33.40 GB on the R9700), every full-coverage placement among them, are
  those of the base; a capped placement holds less than the base attempted (D11 names the shapes).
  The bound is empirical, for this card and ROCm 7.1, not a driver guarantee.

**Invariant (C′).** After every commit, each record has exactly one durable location, and its slot
is named only by that location's tables. Flex slots hold clean duplicates of RAM records (tail
copies) or H records (mirrors) only. `D_max = 0`.

**Directory.** One host object, `ExpertDirectory`, owned by `ExpertResidency`, holds:

- every record's location and slot;
- each location's per-codec slot list, free list and fence state;
- a **busy** mark per record and per slot (B1).

`ExpertResidency` owns the primary device bitsets that follow from the directory: local (P ∪ RAM),
admission (F3 ∧ RAM) and the mirror domain (F3 ∧ H). `moe_residency_entries` encodes these masks
and table updates from the shared record-class directory and its commits. `ExpertHelper` keeps
the bank, the HIP tables and the x4 stream. `ExpertHelperPlacement` describes only the startup
placement; host consumers use the directory for live ownership.

### 17.3 Moves, exchanges and fences

A **move** carries record r from slot s to a free slot d. It runs in the order Reserve → Copy →
Complete → Commit → Fence → Free:

1. **Reserve** d. The exchange marks r, s and d busy (§17.3, exclusivity).
2. **Copy** the exact bytes on the edge's stream and record a copy event in that runtime.
3. **Complete.** At a boundary, the host polls the copy event; it never blocks. A copy into RAM
   is then checksummed on the CPU against the record's startup checksum while the source is still
   durable (M3). In adaptive mode the startup record pass computes the checksum table (U64 per
   record, 196 KB) for all 24,576 records as it streams them (N8). A mismatch fails the Program
   with `ExpertMoveError`: the copy engines do not corrupt data silently, so a mismatch is a bug
   or a hardware fault, and a retry would hide it.
4. **Commit** at a later settled boundary (§17.3, commit).
5. **Fence**, then **Free** s, which clears its busy mark.

**Edges.** Each copy makes the reading stream depend on it explicitly, within its own runtime
(H3).

| Edge | Copy stream | Ordering into the readers |
|---|---|---|
| P → RAM | CUDA movement stream (new), D2H | completion polled; then CPU checksum |
| RAM → P | CUDA movement stream, H2D, after a device wait on d's fence event | the service stream `cudaStreamWaitEvent`s the copy event before the commit kernel |
| H → RAM | HIP x4 stream, D2H | completion polled; then CPU checksum |
| RAM → H | HIP x4 stream, H2D | the HIP execution stream `hipStreamWaitEvent`s the copy event before the kernel that writes the bank-table entry |

- No edge copies directly between the cards. A host-observed completion orders each
  cross-runtime handoff, and every reader that shares a runtime with the copy also waits on the
  copy's event.
- **The x4 stream** is today's mirror-readback stream. In adaptive mode it is created
  unconditionally (L1). All bulk x4 copies are FIFO on it.
- **Bank-table entries** are written by a one-thread HIP kernel on the execution stream, from
  kernel arguments, never by a pageable copy.

**Exclusivity (B1).** A record or slot belongs to at most one unfinished exchange:

- Candidate generation and queue starts skip busy records.
- Every move's destination is a free, non-busy slot. The busy marks clear when the exchange's last
  slot is freed.
- Before each commit, the host checks that the record's directory location and slot equal the
  move's recorded pre-state, and throws `std::logic_error` otherwise.
- The commit Op also checks the pre-state on the device. `host_table[r]` must equal the value the
  host passes. `expert_table[r]` must equal either the durable value the host passes, or the
  address of r's own flex slot (`slot_index[r] = s ≥ 0` with `owner[s] = r`). That second case
  covers the tail copies and mirrors that device Ops create and evict without the host knowing (N1).
  A mismatch skips that entry and sets a device error word.
- The host reads the error word synchronously after the commit kernel (a few µs; commits are rare),
  before it advances any fence or frees any slot of that boundary. A nonzero word fails the Program
  with `ExpertMoveError` before the next round runs (N5).

**Exchanges** are the policy's units. Each exchange commits its moves one at a time, so (C′) holds
between steps. It starts only when its slack slots are free and its records and destination slots
are not busy. It runs to completion and is never preempted.

| Exchange | Steps | Slack | Commits | Queue |
|---|---|---|---|---|
| P ↔ RAM (r ∈ RAM up, v ∈ P down) | v P→RAM (slack), commit; r RAM→P into v's slot, commit; free r's RAM slot | 1 | 2 | Gen5 |
| H ↔ RAM (r ∈ RAM up, v ∈ H down) | v H→RAM (slack), commit; r RAM→H into v's bank slot, commit | 1 | 2 | x4 |
| P ↔ H (r ∈ H up, v ∈ P down) | r H→staging (a slack slot; r stays durable in H) and v P→RAM (slack), commit v; r staging→P into v's slot, commit r (frees r's bank slot and the staging); v RAM→H into r's bank slot, commit v | 2 | 3 | x4 |

- In the P ↔ H exchange the staging slot is not a location: no table names it and only the
  exchange's own copies touch it (alternatives change 4). The hot record never serves from mapped
  RAM.
- An x4-queue exchange's Gen5 copies count against the x4 exchange, not against `gen5_in_flight`
  (L7).

**Commit.** All ready moves of a boundary commit together, at most one per record:

1. Move commits run on the service stream (the forked priority stream that
   `service_expert_refill` uses), before refill service.
2. Commits never join, defer or release an outstanding refill reservation (M1, N2, N3). Instead,
   the reservation validates itself on the device when it publishes:
   - `moe_expert_cache_refill_publish` receives the select's source column and the mirror state.
   - A tail reservation (a nonzero source address) publishes only while `host_table[code]` still
     equals the source it was selected from. A mirror reservation (a tag-only source) publishes
     only while `code` is still in the mirror domain.
   - Otherwise publish returns the slot empty. A mirror reservation also subtracts its count.
   - So a reservation whose record moved, in whatever phase the host saw it, never names the
     record's old copy.
3. On the host, a mirror reservation whose record has left H before its readback began (the
   directory's mirror shadow, updated at commit) queues no readback. It goes straight to publish,
   which releases it. A readback already queued reads the old bank slot ahead of any later write,
   because both are FIFO on the x4 stream.
4. Refill reservations never name a slot the commit frees, because those are fixed slots, bank
   slots or RAM slots. A mapped tail fill queued on `copy_stream_` before the commit is covered by
   the RAM fence below.

`ops::moe_expert_residency_commit` is one CTA over the boundary's entries. For each entry it checks
the pre-state (above), then sets the destination's tables. `expert_table[r]` and `host_table[r]`
stay consistent, because `moe_expert_partition` treats `expert ≠ host` as resident (L3).

| Destination | `expert_table[r]` | `host_table[r]` |
|---|---|---|
| P | P slot and tag | tag only |
| RAM | RAM address and tag | RAM address and tag |
| H | tag only | tag only |

The commit then:

- sets the local, admission and mirror-domain bits from the destination;
- releases any flex copy of r (`slot_index[r] ≥ 0`): the slot becomes empty and its reference bit
  is cleared. The mirror count drops by one only when r's **pre-commit** mirror-domain bit was set,
  so a tail copy of a record moving RAM → H does not decrement it (L3). The host then requests a
  refill.

For bank-table entries, a commit into H writes the entry after the copy-event wait (H3), and a
commit out of H clears it. Both kernels run on the HIP execution stream before the next
round's launch (`ExpertHelper::launch_round`). Prefill splits by the local bit, so each prefill round, super-chunk included, sees the
directory as it stands at its start (L2).

**Side table (stage 4a, merged).** The startup-fixed per-class `MoeMirrorSide` word only chooses
where a round runs routes of records that are resident in a flex slot while their durable copy is
in H. The commit keeps that meaning exact: the mirror-domain bit is F3 ∧ H from the directory, a
record leaving H loses its flex copy at the same commit, and with `Owner` the partition reads
only the local bits (P ∪ RAM), which the same commit sets. Neither the table nor its device word
changes under movement.

With no admit-eligible record (`T_F3 = 0`), `kMoeMirrorPaces` stays set while a P ↔ H exchange
briefly holds a record in RAM. That affects only the halving pace, and the oracle accepts it (L6).

**Fences.** A freed slot returns to its free list, and loses its busy mark, only after every
reader that can still name it has passed.

- **P slot.** Event `F_P` is recorded on the service stream after the commit, which is joined into
  the compute stream. That covers graph A on the priority stream and every round. The copy into the
  slot waits on `F_P` on the movement stream.
- **RAM slot.** After the commit, an event is recorded on every CUDA stream that copies from
  `host_table` addresses: the service stream (joined to compute), the fill stream and the refill
  copy stream (`copy_stream_`, which also carries KV tier copies). The slot is freed when all of
  them have completed (polled). `copy_stream_` can delay the return of slack behind tier traffic
  but cannot violate (C′) (L4).
- **Bank slot.** Every HIP round that could read it was joined before the commit. Later x4 reads
  and writes are FIFO on the x4 stream, and the entry clear is on the execution stream before the
  next round. The slot is freed when the commit is queued.
- **Staging slot.** Its only reader is the exchange's own completed copy, so it is freed at r's
  commit.

### 17.4 Policy

- **Signal.** Each record's decode/verification routed-set lookups, read from the existing
  `decode_route_counts` (I64 [512,48]). Every decode/verification admit already increments it for
  every routed record, whatever its tier. Prefill is not counted.
- **Epoch.** At the first settled decode boundary after `epoch_rounds` decode rounds, the host
  queues an asynchronous D2H of the counts and of `slot_index` into pinned memory. At a later
  boundary, once the copy is complete, the epoch's count per record is `c_r` (the snapshot
  difference).
- **Decay by volume, not by wall time,** so an idle server keeps its placement:
  `λ_r ← λ_r · 2^(−Δ/half_life) + c_r`, where `Δ = Σ c_r`.
  - The default `half_life` is 2^25 ≈ 33.5M lookups, about 15–30 minutes of production traffic.
  - Two half-lives recover 95% of a regime switch (alternatives review §2.3).
- **Prior.** `λ_r = profile_r · half_life / Σ profile`, from the compiled counts that made the
  startup placement. Within a codec, `plan_expert_helper`'s P is the count top and its H is a count
  prefix of the rest. The startup placement is therefore the policy's fixed point, and startup plans
  no exchange.
- **Target.** Per codec, records are ranked by λ, ties to the lower layer-major index. The top `P_c`
  belong in P, the next `H_c` in H, and the rest in RAM. Flex copies are not credited (§17.9).
- **Candidates,** once per epoch, per codec and per boundary pair (hi, lo) ∈ {(P, RAM), (H, RAM),
  (P, H)}:
  - Zip the hottest non-busy records of lo with the coldest non-busy records of hi.
  - Accept a pair while `λ_r > λ_v` and `λ_r ≥ hysteresis · λ_v + margin` and neither record committed a move
    within the last `guard` lookups of volume.
  - The gain is the modelled drop in lookup cost of the swap, `λ_r · (cost_lo − cost_hi) −
    λ_v · (enter_lo − cost_hi)`: r leaves lo at lo's current cost, v arrives in lo at `enter_lo`.
    Costs are per lookup, location and codec (below): P and H cost 1.7 and 4.5 µs, a RAM lookup
    that the mapped read serves costs 42 µs (§2's measured proxies), and `enter_lo` of RAM is that
    mapped cost, since a record that just arrived is not flex-held. The zip stops at the first
    pair whose gain is not positive (gains fall along the zip), and a pair of locations with
    `cost_lo ≤ cost_hi` plans nothing; both count as cost stops. For a fixed cost per location
    this is `(λ_r − λ_v) · (cost_lo − cost_hi)`.
  - P ↔ RAM goes to the Gen5 queue, H ↔ RAM and P ↔ H to the x4 queue. Each queue is sorted by
    gain, with ties to the lower record code, holds at most `epoch_exchanges` entries, and is rebuilt
    every epoch, so pairs not yet started are dropped.
  - Termination: with the costs fixed, each exchange strictly lowers `Σ λ · cost(location,
    codec)`, which bounds the sequence; the next section states what holds when they drift.
- **RAM cost per codec.** A RAM record is read from mapped host memory only on a flex miss: an
  F3 tail record that a flex slot holds is a local hit, at the P cost (the replay's model; about
  1.4 µs measured), so pricing every RAM lookup at 42 µs overstates a flex-served F3 record about
  30-fold and promotes cold F3 records into P and H, wasting x4 exchanges and displacing
  better-placed records. NVFP4 RAM records are never flex-held and always pay the mapped read.
  - Telemetry already at the settled boundary: the epoch snapshot's per-record counts and
    `slot_index` (flex-held or not) and the directory's location and codec. With
    `f_c` the epoch's lookups of codec-`c` RAM records that sat in a flex slot and `m_c` those that
    did not, the policy keeps `F_c ← F_c · 2^(−Δ/half_life) + f_c` and `M_c` likewise (the rates'
    decay), and the hit ratio `h_c = F_c / (F_c + M_c)` (0 while both are 0, so the cost starts at
    the mapped read).
  - `cost_RAM,c = h_c · cost_P + (1 − h_c) · cost_RAM`, the price of the record that leaves RAM.
    It is a class ratio, not a per-record one: the snapshot shows only whether a record is held
    now, and the flex set already ranks records by its own rule (§7). The arriving record is
    priced at the mapped cost, which keeps a swap of a hot flex-held record for a cold one from
    being planned at the class average. NVFP4 has `h = 0` by construction, so its cost stays the
    mapped read and its gain is the former `(λ_r − λ_v) · (cost_lo − cost_hi)`.
  - H costs are not hit-weighted: an F3 H record held as a mirror also serves at about the P cost,
    which the model leaves at 4.5 µs. This biases H ↔ RAM for F3 toward promotion into H.
    `h_c ≥ 0.93` turns it off (`1.7·h + 42·(1 − h) ≤ 4.5`).
  - A record that moved P → RAM during an epoch has its P-era lookups counted as RAM lookups (the
    location is the epoch's end); the bias of `h_c` is bounded by the exchange rate.
  - Static mode plans nothing and is unaffected.
  - Termination and hysteresis. Within an epoch the costs are one fixed vector, so each accepted
    exchange strictly lowers `Σ λ · cost(location, codec)` (gain positive by the test above) and
    the placement is a fixed point of the same rule. Across epochs the vector drifts with `h_c`,
    which depends on the placement: promoting flex-held F3 records out of RAM lowers `h_c`, and
    `h_c` crossing 0.93 switches F3 H ↔ RAM on or off. No descent claim holds across such a
    change. What holds is the bound the rates already had: a pair needs `λ_up ≥ hysteresis ·
    λ_down + margin`, and a record that moved cannot move again within `guard`, so a record
    returns to a location only after its rate order reverses by the hysteresis factor and the
    guard expires. Oscillation under drifting costs is bounded by hysteresis and the guard, as it
    is under drifting rates, and `h_c` drifts at the rates' pace.
  - Telemetry: each epoch record carries the policy's decayed RAM flex and mapped lookups per
    codec (`ram_flex`, `ram_mapped`, so `h_c = flex / (flex + mapped)`) and the zips its plan
    ended at the cost test (`cost_stops`; cumulative `cost_stops` in `movement`).
- **Criticality gate on P ↔ H** (alternatives change 2).
  - A P ↔ H exchange moves expert work from the R9700 to the 5090. It helps only while the R9700
    is the card the round waits for.
  - From stage 1's per-card round timing (`RoundSides`, the settled rounds of the epoch), the policy
    sums the 5090's and the R9700's busy time.
  - P ↔ H exchanges start only while the R9700's sum exceeds the 5090's by more than
    `criticality_margin` (5%). P ↔ RAM and H ↔ RAM exchanges are not gated: they remove 42 µs
    mapped reads.
  - The gate only pauses progress toward the rank target. It never changes the target, so it cannot
    induce reverse moves.
  - `--expert-residency-gate off` disables it. An epoch without valid timing keeps the previous
    epoch's gate state, which starts open.
- **Starts** (M6) happen at any settled boundary where the Program is quiescent: no pending batch
  and no speculative round. Starts do not depend on Engine ingress, an active prefill lane, or KV
  `copy_hold_` / `live_transfer_`. Commits obey the same rule.
  - Each queue starts at most its per-boundary limit.
  - `x4_in_flight` bounds both the x4 exchanges in flight (H↔RAM and P↔H, through all their
    phases, CUDA-only ones included) and the x4 copies in flight, mirror readbacks included.
  - A planned exchange whose RAM slack is still held by unfinished exchanges or fences waits at
    the head of its queue; one whose records moved or are busy, or whose slack nothing pending
    will free, is dropped.
  - The service returns a poll delay while any move, fence, epoch copy or x4 copy is outstanding,
    so an idle server finishes its exchanges and returns its slack.
  - Copies may overlap prefill rounds; the small prefill cost is accepted (decode first).

| Parameter (`ProgramOptions::expert_movement`) | Default | CLI/serve flag |
|---|---|---|
| `mode` | `static` | `--expert-residency` |
| `half_life_lookups` | 2^25 | `--expert-residency-half-life` |
| `hysteresis` | 1.25 | `--expert-residency-hysteresis` |
| `margin_lookups` | 16 | — |
| `guard_lookups` | `half_life / 4` | — |
| `epoch_rounds` | 64 | — |
| `epoch_exchanges` (per queue) | 64 | — |
| `gen5_starts` / `gen5_in_flight` (exchanges) | 1 / 2 | `--expert-residency-gen5-rate` (starts) |
| `x4_starts` / `x4_in_flight` (exchanges and copies) | 1 / 1 | `--expert-residency-x4-rate` (starts) |
| `criticality_gate` / `criticality_margin` | on / 0.05 | `--expert-residency-gate on\|off` |
| `cost_primary_us`, `cost_helper_us`, `cost_ram_us` (mapped read; a flex hit costs the P cost) | 1.7, 4.5, 42 | — |
| `verify_moves` (CPU checksum of copies into RAM) | on | — |

Per-card round timing and link MB per round from stage 1 are the measured inputs for retuning. The
1b model is not used (D9).

**Paired evaluation** (alternatives change 3). The route-profile JSON gains a `movement` object:

- exchanges started and committed per kind;
- copies and bytes per edge;
- deferrals, abandoned readbacks and rejections by hysteresis, guard and gate;
- the gate state;
- per epoch, the epoch's lookups split by where the record sat at the epoch's end (P, mirror,
  tail-flex, H, mapped RAM, from the epoch's `slot_index` and the directory);
- the final location of every record.

`tools/parity/qwen3_8_flash_next/movement_replay.py` replays the policy over a sequence of
cumulative route-profile snapshots. On the same counts it computes both the adaptive placement and
the static counterfactual (startup placement plus live flex), so every adaptive serving run gets a
paired coverage and per-card load delta. Timed comparisons alternate on and off blocks at the same
time of day.

### 17.5 Failures, teardown and numerics

- **Failures.** CUDA failures throw as Program failures. A HIP copy error or deadline expiry (30 s,
  as for mirror readback) poisons the helper, with no fallback. A checksum mismatch, a failed
  pre-state check or a set commit error word fails the Program with `ExpertMoveError`.
- **Teardown ownership (H1, N4).**
  - The slack chunk belongs to the RAM pool in `records_`, next to the store, so its CUDA lifetime
    keeps today's order: it is freed after `~Forward` and `~ExpertResidency` have synchronized
    every CUDA reader.
  - `ExpertMovement` owns the in-flight move set and its device, `ExpertMovementCudaHip`, which
    owns the CUDA movement stream and the HIP registrations of every RAM chunk. The executor is
    host logic over the directory and reaches the devices only through the
    `ExpertMovementDevice` interface, so test 2 drives it against a simulated device. It is
    declared between `records_` and `residency_`, so it is destroyed after `residency_` and
    before `records_` and `helper_`.
  - The device's destructor synchronizes the movement stream, drains the x4 stream through
    `ExpertHelper::drain_bulk_copies` (each copy keeps its deadline), and then drops the HIP
    registrations.
  - If the drain fails (HIP error or expired deadline), it leaks the registrations and calls the
    pool's `release_on_teardown()`, which leaks every RAM chunk, store and slack, instead of
    freeing it. It logs this, as `~ExpertHelper` does. The R9700 can then never DMA into freed
    memory.
- **Numerics.** §11 applies, with the residency snapshot being the directory at the round's start.
  Moving a record between cards changes the side that computes it, so helper-on output depends on
  the movement history, as it already does on the mirror history. `static` is the reproducible
  configuration (D11).

### 17.6 Correctness plan (no speed gate)

**CPU, no GPU:**

1. **Policy oracle** (exact). An independent naive implementation in the test checks:
   - decay and prior;
   - ranking and the zip;
   - hysteresis, margin and guard;
   - gain order, ties and the queue split;
   - the criticality gate (open, closed, invalid timing);
   - the rate and in-flight rules, including the L7 rule;
   - the busy skip;
   - the startup fixed point (zero exchanges on the compiled profile).
2. **Directory and executor model** (exact; AddressSanitizer). Randomized runs with both queues
   active, exchanges carried across epochs, overlapping candidates, and simulated copy completions
   and fence events in random order. After every step it checks:
   - (C′);
   - each location's slot ↔ record bijection;
   - busy marks, free lists and slack (never negative);
   - that no slot is reused or freed before its fence;
   - the pre-state check;
   - that the derived bitsets equal the directory.

**GPU, CUDA only:**

3. **Commit Op** against a CPU oracle (exact) on random cache states. It covers:
   - flex tail copies and mirrors;
   - the mirror-count rule from the pre-commit bit, including a tail copy of a record moving
     RAM → H;
   - multi-entry lists;
   - every destination;
   - commits of records holding a flex tail copy or a mirror, which must succeed (N1);
   - a pre-state mismatch, which must set the error word and skip the entry;
   - refill publish self-release: a tail reservation whose `host_table` entry changed and a mirror
     reservation whose record left the domain both return their slot empty, the second with its
     count (N2).

   It runs under compute-sanitizer memcheck, and under racecheck together with a concurrent admit
   and refill select on forked streams (H4).

**GPU, both cards (HIP build; both GPU locks; `run-step.sh`):**

4. **Static identity** (H2), in three parts:
   - The startup placement lines (`expert-helper tiers …`, fixed and flex slots) are identical to
     base `5d02b5ce6` (the step-1 merge base, stage 4a with the default all-Primary side table) at
     the test's KV configurations (N6). These are decode-max 1, full-coverage placements with
     22.0 GB banks, below the bank bound; capped placements (D11) are outside this check.
   - `parity decode-forced` with the helper, which never refills after startup, gives bit-exact
     teacher-forced logits against base `5d02b5ce6` built with the same flags.
   - The helper-on Engine suite with its existing `HistoryReplay` criteria passes.
5. **Scripted exchanges.** The executor accepts exchanges from the policy or from a test. The test
   schedule covers:
   - every exchange kind for both codecs;
   - a moving record that is a resident mirror or a flex tail copy;
   - a destination freed at the same boundary;
   - both queues active, with the same record requested by both, where the second request must be
     refused (B1);
   - commits at boundaries with a refill reservation outstanding in every phase, each landing at
     the boundary it was ready (no deferral, N3);
   - KV reclaim of flex slots at a commit boundary;
   - boundaries under `copy_hold_` / `live_transfer_` (M5).

   It decodes real prompts at C1 and C8 with DFlash K ≥ 1 (graph A, pipelined halves), plus one
   multi-super-chunk prefill with commits between super-chunks (M5). After every boundary,
   `verify_expert_residency` checks the moved records' bytes at their locations, the freed slots and
   all tables and bitsets, including the HIP bank table, against the directory. It runs one full
   sweep of every record against the startup checksum table at the end of each leg (M4). Output
   stays within the decode-forced KL panel of expert-helper §8's valid-route envelope against
   CUDA-only.
6. **R9700 coherence** (H3). A bank slot whose previous occupant the R9700 has just computed is
   written by x4 DMA. The helper's BF16 partial for the new occupant is then compared exactly with
   that of a Program whose startup placement holds it in H.
7. **Poison-on-free stress** (H4, test-only option `ProgramOptions::expert_movement_poison`).
   - When a slot passes its fence, it is filled with 0xFF bytes: P by a device memset on the
     movement stream, RAM by a host memset, bank by a HIP memset on the x4 stream. The test checks
     once that each codec's scales decode that pattern to a non-finite value on both cards.
   - A delay kernel runs in front of each refill copy on the refill copy stream, the one reader of
     host records whose work spans boundaries, so a host-side poll that raced it would read a
     poisoned or reused slot (N7). Graph A, refill select and the demand fill stream read freed
     slots only within the round that frees them and get no delay.
   - Test 5's schedule runs under this with speculation and pipelined halves. Every logit must be
     finite.
8. **Graph against eager** (L5). For one round from one Program state after moves, the graph and
   eager logits are bit-identical. Instead of turning refill issuance off, the test compares only
   round pairs whose expert tables are equal at the start (at least 6 of 8 pairs): with the same
   table and the same routes, both rounds' demand admissions match.
9. **Lifecycle:**
   - teardown with a Gen5 and an x4 copy in flight;
   - teardown after an injected x4 deadline expiry, which must release (leak) and not free (H1);
     a fresh Program in the same process is not possible, since the leaked bank stays allocated on
     the R9700, so restart after a fault is a process restart;
   - an injected HIP copy failure during a move, which poisons, gives no fallback and destroys
     cleanly;
   - cancellation, idle-timeout RAM eviction and continuation restore with movement on.
10. **Engine suite** `--real --with-helper`, with `adaptive` and aggressive parameters (half-life
    2^20, hysteresis 1.0), once at the end.

**Tuning aid, not a gate:** `movement_replay.py` over the route-snapshot history
(`flash-next-route-history`) with its static counterfactual.

Each GPU session states its estimate first and stays within 2 h.

### 17.7 Build order

Each step is a set of commits on `flash-next-residency-move`. The merge comes once, after step 3.
The CPU policy, its oracle and the replay tool are built alongside steps 1–2.

1. **Directory, `static` only.**
   - `ExpertDirectory` with slots over today's layouts.
   - The residency table owner derives the bitsets from the directory's ownership.
   - The commit Op and its test.

   Gates: tests 3 and 4.
2. **Executor:**
   - moves, exchanges, fences and the busy marks;
   - the edges with their event waits;
   - the bank-entry kernel;
   - the slack chunk and HIP registration with its reserve;
   - checksums, the teardown ownership and the poison option.

   Gates: tests 2 and 5–9.
3. **Policy:** the criticality gate, the flag and parameters, the service hook and the telemetry.
   Gates: tests 1 and 10, and the replay tool.

**Status.** Steps 1–3 are implemented. Test 5 runs as the engine-test modes
`--helper-residency` (scripted exchanges of every kind), `--helper-residency-policy` and
`--helper-residency-schedule` (DFlash K3 at eight lanes, a 40,000-token prefill interleaved with
rounds, KV reclaims with exchanges in flight), all with poisoned slots, and the scripted and
schedule modes with a 20 ms delay (`reader_delay_us`) in front of each refill copy on the refill
copy stream, the one reader of host records whose work spans boundaries; the fill stream, refill
select and graph A get no delay, since their reads of freed slots settle within the round. Test 6 is
`verify_expert_residency`: it reads every bank record both by DMA and with a helper kernel
(`bank_record_checksum`), after the scripted mode has read the slots' previous occupants through
the R9700's caches. Test 8 compares graph and eager decode bit for bit after the scripted moves,
over round pairs that start from the same expert table. Test 9 covers teardown with exchanges in
flight, and `--helper-residency-fault-expiry` and `--helper-residency-fault-failure` inject a
passed deadline or a failed completion into an H->RAM copy held in flight: the boundary fails
with HipError, nothing commits, the next decode refuses to run, and the test captures teardown's
stderr and requires the retention lines of the RAM pool, the host store and the helper. Test 2 is
`ninfer_flash_next_expert_movement_test` (CPU, HIP builds), which also runs under
AddressSanitizer and UBSan. It drives the real `ExpertMovement::service` against a simulated
`ExpertMovementDevice`, whose streams complete in random order and whose rounds read records across
boundaries. Its focused cases check each exchange kind's edges, commits and bank entries, the slack
waits behind fences, the refusal of a busy or stale request, and the failure paths. The simulated
device states the device-side ordering itself, so `ExpertMovementCudaHip` is covered by the
real-artifact modes above, not by test 2. Test 3's concurrent case runs the commit on one forked
stream against a demand admission, fill commit and refill select on another, and compares the
interleaving the device ran exactly with the sequential order. The two touch disjoint entries
and update shared bitset words atomically, which is what excludes a race; compute-sanitizer
racecheck, which the case also runs under, checks each kernel's shared memory only. Open:

- bank slots are not poisoned: no bank slot enters a free list, and the exchange that empties one
  rewrites it, so test 6 is the check that covers it;
- mirror readbacks share the x4 stream with bank copies, and `bulk_copies_in_flight` counts a
  readback in progress, so a readback holds one of the `x4_in_flight` places; a refill readback
  itself does not wait for a place and queues behind at most `x4_in_flight` bulk copies;
- the commit's synchronous error read (N5) waits for the service stream, which is forked from the
  compute stream at the boundary, so it also waits for work already queued there, such as the
  verification commit's PLE, tail-logit and pending-feature writes (`commit_verify` returns
  without waiting for them) and a deferred GDN fold. The same fork orders the movement commit and
  its fences after the verification commit on the device. That costs host time only at boundaries that commit, and keeping the read
  synchronous is what lets the next round rely on the committed residency.

### 17.8 Contract changes (AGENTS.md, expert-helper document, `docs/cli.md`, `docs/serving.md`)

- "In helper mode the primary's fixed expert slots hold a pinned hot set." → "In helper mode each
  routed record has exactly one durable copy, in a primary fixed slot, a helper bank slot or a
  startup-pinned host pool sized from the configured maximum KV. With `--expert-residency adaptive`,
  same-codec exchanges between these locations at settled boundaries follow volume-decayed
  decode/verification lookup counts; `static` keeps the startup placement."
- "the helper keeps every master copy" → "a mirror copies the helper's durable copy".
- "for static expert ownership in decode, verification and prefill" → "for expert ownership in
  decode, verification and prefill, static or adaptive".
- "Prefill keeps the static split" → "Prefill splits by the residency at its round's start".
- "The store pins only the tail" → "The host pool pins the tail, plus a fixed slack registered
  with HIP when residency is adaptive".
- "Compiled routing counts are placement policy, …" → append "; they set the initial placement and
  the adaptive policy's prior".
- "Mirrors follow earlier traffic, so helper greedy output can depend on prior requests" → "Mirrors
  and adaptive residency follow earlier traffic, …".

### 17.9 Decisions against the larger design

- **Stage 2a is not folded in.** Its table values lendable copies (tail against mirror), which is
  orthogonal to P/H/RAM membership. Folding it in would change two policies under one flag and
  confound the on/off comparison. It stays parked as its own stage.
- **No unified fast layer over dedicated slots, and P is not a cache.** With sole copies in P,
  every demand eviction from a dedicated slot would be a durable write-back. A clean P cache would
  need every non-H record pinned, which D1 rejects.
- **Bank reads over x4, not DC.** A regime switch moves about 12 GB, about 2 s of x4 link time
  spread over the 30–60 minutes of decay. DC returns only if serving shows that x4 movement costs
  decode.
- **No cross-codec moves.** Codec counts per location are fixed at startup. NVFP4 is 6% of the
  records, and its tiers barely move in the replay.
- **Flex copies are not credited.** At full flex the hot H records are mostly mirrored already, but
  that changes when fill rises and the lent extents disappear. Blind durable moves are the robust
  choice when the x4 volume is not binding.

## 18. Stage LW: per-layer criticality for P ↔ H exchanges

**Status: parked (2026-11-24).** Nothing in §18 is built. It is rebuilt only if at least
0.5 ms per round of per-layer imbalance remains at C12 K2 after §19 and import-overlap Step B,
re-measured with per-layer lookups split by location and codec. The reviews
(`out/sol/gpu-train/layer-balance/review-correctness.md`, `review-alternatives.md`) found:

- **Cause.** The late-layer 5090 excess is most likely mapped reads of NVFP4 tail records:
  - every NVFP4 T lookup is a mapped read with a helper, and round timing counts only the F3
    tail;
  - the C12 K2 bench has about 70 NVFP4 T lookups per round, 2.9–4.1 ms;
  - §18 never moves those records (§18.7 leaves the RAM boundary to rate).
- **Costs.** The measured resident marginal costs are about 1.4 µs per lookup on the 5090 and
  3.9 µs on the R9700 (the stage-4a A/B), the reverse of §18.8's provisional 7.0 and 2.6. The
  C8 lever is contradicted by the same A/B: moving about 1,000 lookups per round to the R9700
  cost 1.8% at C8 K3.
- **B1.** In split rounds `WR[0]` is the host gap between the two round graphs, not slack.
- **H1.** The no-cycle argument fails: the up term uses the record's own flex share and the down
  term the layer's mirror share. The `Φ2` potential exists only if `g_down = −g_up`.
- **H2.** Lookups saturate at one per round, so routes, not lookups, are the unit of moved work.
- **H3.** The budgets admit moves through the 11–16 µs wait floor.

Evidence: `out/sol/gpu-train/layer-balance/report.md` (nsys per-layer windows and `lanes-time`
per-layer sides at C12 K2 and C8 K3, base 4a build, helper and pipeline on). LW changes only the
P ↔ H part of §17.4's policy in `adaptive` mode. `static` keeps its placement, kernels and outputs.

### 18.1 Evidence and scope

- At C12 K2 the round is R9700-bound in layers 2–36 (the 5090 waits 2.26 ms per round on the
  R9700; R9700 idle 1.22 ms) and 5090-bound in layers 37–46 (local expert phase 377 µs against
  137 µs; R9700 idle 2.64 ms; helper share of routes 0.68 against 0.84). The realistic gain of a
  VRAM-neutral rebalance is 0.5–1.0 ms per round (2–3.5%).
- At C8 K3 the 5090 is critical in almost every layer and the R9700 has 87–120 µs of idle per
  layer. There is no early/late structure, but a VRAM-neutral shift of work to the R9700 is
  available.
- The global criticality gate (§17.4) is closed at C12 K2: the R9700's busy sum (21.4 ms) is below
  the 5090's (27.2 ms), so no P ↔ H exchange runs where the per-layer imbalance is largest. The
  per-layer structure cancels in the sums.
- LW replaces that gate with a per-layer one and gives each P ↔ H pair a gain from per-layer
  critical-path values. P ↔ RAM and H ↔ RAM keep §17.4 unchanged (§18.7).
- Out of scope: mirrors and tail-flex copies. The device refill keeps its one scalar
  `primary_weight`. LW credits flex copies only where it estimates where load lands (§18.4).
  A per-layer mirror weight is a follow-up that G1 decides (§18.10).
- LW is not stage 4b (§10). 4b balances routes of dual-resident records in every round; LW moves
  sole durable copies at epoch boundaries and keeps `D_max = 0`.

### 18.2 Exchange geometry and the capacity constraint

- **Within a codec, across layers.** A record's code is `layer · 512 + expert`. §17.4 ranks each
  codec over all 48 layers, and the zip pairs the hottest H record with the coldest P record of
  the same codec, wherever their layers are. A P ↔ H exchange therefore moves `r` (H, layer `a`)
  into `v`'s P slot and `v` (P, layer `b`) into `r`'s bank slot, with `a = b` or `a ≠ b`.
- **What capacity allows.** P and H slots are record-sized addresses of one codec with no layer
  (§17.2). The commit Op writes the record's own table entry, and the bank table is per record.
  The invariants are therefore per codec: `|P_c|` and `|H_c|` stay constant through every exchange.
  The count of P records in any one layer is not constrained and drifts; no per-layer floor
  exists or is needed. A swap of a late P record with an early H record is exactly the report's
  VRAM-neutral rebalance: layer `b` gains `v`'s work on the R9700, layer `a` gains `r`'s on the
  5090, and the bank and the fixed pools keep their sizes.
- **NVFP4 and F3.** The 1,583 NVFP4 records are the most-routed ones and are spread over the
  layers, so both codecs can rebalance across layers. NVFP4 is mostly in P and pairs only with
  NVFP4.
- **The binding constraints** are per-codec pairing (one up for one down), the per-layer slack
  budgets of §18.5 and the x4 queue's rate (§17.4). VRAM is never one of them.

### 18.3 Signal: per-layer slack from `RoundSides`

Each settled, valid helper round (`RoundSides`, both decode and verification) gives two
per-layer quantities in microseconds. Each is a duration on one card's clock; no instants are
compared across cards.

- **5090 slack at layer l (the R9700 is critical):**
  `W5[l] = cuda_wait[0][l] + cuda_wait[1][l]`, the 5090's acquire wait for layer l's helper
  partials (ring 1 is zero in unsplit rounds). Moving helper work of layer l to the 5090 consumes
  it.
- **R9700 slack at layer l (the 5090 is critical):** `WR[l]`, the R9700's idle that the 5090's
  work after layer l's helper programs causes. The program waiting for it is the next layer's
  first program, `hip_wait[0][l+1]`. The report's tables show the lag-1 attribution: R9700 idle
  at programs 38, 43, 44, 45 and 47 (479, 640, 473, 449, 561 µs) follows the expert phases of
  layers 37, 42, 43, 44 and 46 (529, 631, 521, 503, 572 µs), and not those of the same layer.
  - **Split rounds** (rows ≥ 5, width ≥ 3; C12 K2 and C8 K3): `WR[l] = hip_wait[0][l+1]`. The
    R9700 runs B(l) while the 5090 finishes its local experts, joins A(l) and runs A's mixer,
    router and publication of l+1. B(l) may run on until A(l+1)'s request arrives without
    delaying anything, so the whole wait is usable slack for layer l's helper work.
  - **Unsplit rounds** (C4 K5 and every round below the pipeline bounds):
    `WR[l] = max(0, hip_wait[0][l+1] − post5[l])`. Here the 5090 joins program l before its mixer
    chain, so the R9700 also idles through that chain (`post5[l]`), which no helper work of layer l
    can overlap. `post5[l]` is a new per-layer `RoundSides` field, the 5090's duration from
    `acquire_end[0][l]` to `publish_end[0][l+1]`, both of which are already stamped.
  - **Layer 47:** `WR[47] = 0`. The R9700's idle after layer 47 runs into the round tail and the
    next round's lead (drafter, LM head, host gap), and no layer can claim it. Layer 47 can show
    only R9700 criticality.
- **Classification per round:** layer l is R9700-critical if `W5[l] > ε` and `W5[l] ≥ WR[l]`,
  5090-critical if `WR[l] > ε` and `WR[l] > W5[l]`, and balanced otherwise. The default
  `ε = 25 µs` sits above the measured A+B poll floor of 11–15 µs ("both (no wait)" layers).
- **Both `hip_busy` definitions.** The signal uses only waits. Base `hip_wait` is the import's wait
  for its request (the chain is serial). On `flash-next-import-overlap` it is the part of that wait
  after the previous program's chain segment ended, and zero for a hidden import. Both measure the
  same thing: the time the R9700's chain idles for the 5090 at that program. Overlap's extra
  R9700 headroom appears directly as more `hip_wait`. `hip_busy` changes meaning on that branch
  (the serial chain, not import-to-import), and LW does not read it. Unsplit rounds are the same
  on both branches, so `post5` is too. The global gate's busy sums are the only consumer whose
  meaning shifts, and LW retires them (§18.5).

### 18.4 Per-layer values and the pair gain

**Model.** At each layer the window is set by the longer of the two chains. Moving one lookup of a
record between the cards changes a chain by a marginal cost: `β_P` per lookup on the 5090 and
`β_H` per lookup on the R9700 (µs per lookup on that card's chain, rate-dependent part only). The
R9700's ~210 µs per-layer floor does not move with routes and is not in `β_H`. Within the slack
of the receiving card:

| Layer state | Move H → P (record goes to the 5090) | Move P → H (record goes to the R9700) |
|---|---|---|
| R9700-critical | saves `β_H` | costs `β_H` |
| 5090-critical | costs `β_P` | saves `β_P` |
| balanced | costs `β_P` | costs `β_H` |

**Per-layer values.** Let `pR[l]` and `p5[l]` be the lookup-weighted fractions of recent rounds
in which layer l is R9700-critical or 5090-critical (§18.6). The expected value per lookup is

- `g_up[l]   = β_H · pR[l] − β_P · (1 − pR[l])` for a move into P at layer l;
- `g_down[l] = β_P · p5[l] − β_H · (1 − p5[l])` for a move into H at layer l.

These two values are LW's per-layer "weight". They are signed: in a 5090-critical layer, P is
worth less than H for every record. A positive factor on the rate (`λ · w[l]` inside `rate_of`,
the report's first sketch) cannot express that. With a positive factor, the hottest late P records
stay in P however idle the R9700 is, and at C8 K3 no swap would shift work to the idle R9700.
The values average over the round-shape mix, so one placement serves C12 and C8 rounds at their
traffic shares.

**Rates in lookups per round.** A lookup is one record's routed-set admission in one layer call.
The second half of a split round admits the whole round, so a record has at most one lookup per
layer per round. The policy converts its decayed count to a per-round rate:
`ρ_r = λ_r · ln 2 · v̄ / half_life`, where `v̄` is the volume per decode round over recent epochs
(the steady state of §17.4's decay is `λ ≈ c · half_life / (D · ln 2)` for an epoch count `c` and
volume `D`).

**Flex credit (the one departure from §17.9's "flex copies are not credited").** LW needs to
know where load lands. §17.9's choice stays for the rank target.

- An H record served from a mirror already runs on the 5090. A new device counter
  `decode_flex_hits` (I64 [512,48], adaptive only) is incremented in the same admit kernel and the
  same thread as `decode_route_counts`, when the routed record holds a flex slot. Its epoch
  snapshot rides the existing D2H. Two fast-decayed arrays (half-life `h_c`, §18.6) give each
  record's flex share `f_r = φ_r / λ'_r`.
- With the default all-Primary side table, an H record's helper-served rate is
  `ρ_r^H = ρ_r · (1 − f_r)`. A side table that runs mirrored routes on the R9700 counts flex hits
  as helper-served.
- A demoted P record may be mirrored back. Its expected R9700 load is `ρ_v^H = ρ_v · (1 − m[b])`,
  where `m[b]` is layer b's mirror share of H lookups, `Σφ / Σλ'` over the layer's H records.

**Pair gain.** For `r` (H, layer a) up and `v` (P, layer b) down:

    U_r = ρ_r^H · g_up[a],   D_v = ρ_v^H · g_down[b],   G(r, v) = U_r + D_v   (µs per round).

The zip sorts H by `U` descending and P by `D` descending, both per codec, without busy or
guarded records. A flex-held H record (`ρ_r^H` = 0) is not an up candidate: promoting it moves no
time and costs an x4 exchange. Pairs i are taken while

    G ≥ (hysteresis − 1) · (ρ_r^H · β_P + ρ_v^H · β_H) + g_min

The left side falls with i and the zip stops at the first failure, as in §17.4. The band
requires a swap to save at least a quarter (default hysteresis 1.25) of the work it adds to the
receiving cards, plus `g_min = 1 µs` per round, so that it pays for its x4 copies. In this mode
`g_min` takes the place of `margin_lookups` for P ↔ H. Same-layer pairs
in an R9700-critical layer reduce to §17.4's rate order (`G = β_H(ρ_r^H − ρ_v^H)`). In a
5090-critical layer they reverse it (`G = β_P(ρ_v^H − ρ_r^H)`): a hot P record yields to a cold
H record. This is the C8 lever.

Candidates enter the x4 queue with gain `G`, beside H ↔ RAM's `(λ_r − λ_v)(cost_RAM − cost_H)`.
Both are microseconds of modelled time, the former per round and the latter per lookup volume.
LW therefore orders the x4 queue by kind first (H ↔ RAM, then P ↔ H), each by its own gain. Mapped
reads remain the larger cost, and the two gains are not commensurable.

### 18.5 Per-layer gate and slack budgets

The global gate opened all P ↔ H pairs or none. LW's gate is per pair and per layer, and it
replaces the global gate in this mode:

- **Value gate.** A pair is a candidate only if `G` passes the band above. A move into a layer
  where the receiving card is critical has a negative value term. It passes only when the other
  layer's term outweighs it by the band.
- **Slack budget.** A move that adds `x` lookups per round to a card at layer l shrinks that
  layer's slack by `x · (β_P + β_H)`: one chain grows and the other shrinks. Per layer, the
  budgets are

      B5[l] = α · S5[l] − pend5[l] − infl5[l],   BR[l] = α · SR[l] − pendR[l] − inflR[l]

  - `S5` and `SR` are fast EMAs of `W5` and `WR` (§18.6), and `α = 0.5`.
  - `infl` holds the charges of P ↔ H exchanges that have started and not committed.
  - `pend` holds the charges of committed exchanges that the slack EMA has not yet seen.

  At commit a charge moves from `infl` to `pend`, and `pend` decays with the slack EMA's factor
  every settled helper round. A committed step `L` shows up in the EMA as `S_old − L` blended in
  at rate `1 − d^n`, so `S_ema − pend` equals the current slack under the linear model.
- **Charging.** In gain order, a candidate charges `ρ_r^H (β_P + β_H)` to `B5[a]` and
  `ρ_v^H (β_P + β_H)` to `BR[b]`. When `a = b`, only the net load per card is charged. The
  candidate is accepted only if no budget it lowers goes negative. Otherwise it is skipped
  (`budget_limited`) and the next candidate is tried. Claims and `epoch_exchanges` apply as in
  §17.4.
- **Start re-check.** A P ↔ H exchange whose budgets no longer admit its charge at its start
  boundary (the slack EMA moved) is dropped, like a busy one. At its start its charge enters
  `infl`.
- **Global gate.** In LW mode it is not consulted. `note_round` stops summing busy time, so the
  `hip_busy` redefinition on the overlap branch has no consumer left.

### 18.6 Half-lives, hysteresis and oscillation

Moving routes changes the signal that moved them. Four mechanisms keep the loop stable:

1. **Values are slow and decay by volume.** `pR`, `p5`, `m` and the flex-share arrays decay by
   lookup volume with half-life `h_c = guard_lookups` (default `half_life / 4` = 2^23 lookups,
   about 1,500 rounds at C12 K2's ~5,500 lookups per round). Each round's indicator weighs its
   lookup volume. The reasons:
   - A moved record stays at least `guard` volume, so its value accrues over that horizon, and
     the expectation should average the shape mix over the same horizon.
   - `h_c` is 4× shorter than the count half-life, so the values follow a load-mix change before
     the rates drift.
   - Volume decay keeps an idle server's values, as for the counts.
2. **Budgets are fast and corrected for lag.** `S5` and `SR` are per-round EMAs with half-life
   32 rounds (half an epoch), with `pend` and `infl` (§18.5) removing what has not yet been seen.
   The budget stops moves into a layer before its receiving card becomes critical, whatever the
   slow values still say.
3. **Built-in deadband.** Balanced rounds count against both directions. A move into P needs
   `pR > β_P/(β_P + β_H)`, about 0.73 with the provisional βs, and a move into H needs
   `p5 > β_H/(β_P + β_H)`, about 0.27. A layer brought to balance therefore stops attracting moves
   in either direction. A layer near `ε` that flickers between classes averages into the band.
4. **No cycles under fixed values.** `g_up[l] + g_down[l] = (β_P + β_H)(pR[l] + p5[l] − 1) ≤ 0`,
   so a record's round trip never gains. In any sequence of exchanges that restores a placement,
   each record makes whole round trips, and the gains sum to at most zero. Not every exchange in
   it can pass the strictly positive band, so with fixed values and rates the plans cannot cycle.
   When the values move, the guard stops a record from returning within `guard` volume, and the
   band demands a real gain.

The guard, the band and the budgets bound the residual loop: an overshoot flips a layer to the
other class and drives reverse moves. G2's closed-loop replay (§18.9) measures it before any GPU
time is spent.

### 18.7 P ↔ RAM and H ↔ RAM

They take no per-layer weight. Their gain is set by the RAM cost of §17.4 (42 µs for a mapped read), an order of
magnitude above the per-layer differentials (`β` a few µs). A mapped read is 5090 work in every layer.
LW keeps the RAM boundary as a pure rate rank: `P ∪ H` holds the hottest `P_c + H_c` records per
codec, and LW moves only the P/H split.

Termination uses the lexicographic potential `(Φ1, Φ2)`, where `Φ1 = Σ_{P∪H} λ` and `Φ2` is
minus the modelled P/H time. Every RAM exchange strictly raises `Φ1`, and P ↔ H leaves `Φ1`
unchanged and strictly raises `Φ2`. A record that a RAM exchange places in the "wrong" card for
its layer is corrected by a later P ↔ H pair.

### 18.8 Parameters, code and telemetry

| Parameter (`ProgramOptions::expert_movement`) | Default | Flag |
|---|---|---|
| `gate` (replaces `criticality_gate`): `off`, `global`, `layer` | `global` until G3 decides | `--expert-residency-gate off\|on\|layer` (`on` = `global`) |
| `beta_primary_us`, `beta_helper_us` (per lookup) | 7.0, 2.6 (provisional, set by G2) | — |
| `critical_wait_us` (ε) | 25 | — |
| `slack_fraction` (α) | 0.5 | — |
| `slack_half_life_rounds` | 32 | — |
| `criticality_half_life_lookups` (`h_c`) | `guard_lookups` | — |
| `gain_floor_us` (`g_min`) | 1.0 | — |

The provisional βs are the report's per-route slopes (2.84 and 1.04 µs per route) times its ~2.5
routes per lookup at C12 K2 (288 routes and ~114 lookups per layer-round). The unit mismatch
between routes and lookups is one reason for G1.

Code (all host code except one counter):

- `round_timing.{h,cpp}`: `LayerTimes post5`, unsplit rounds only. Port it onto the overlap branch
  at merge; its rules are unchanged there.
- `expert_movement_policy.{h,cpp}`:
  - a pure `LayerCriticality` (accumulates `RoundSides`; holds `pR`, `p5`, `S5`, `SR`, `pend`
    and `infl`; `note_start`/`note_commit`);
  - flex-share arrays in `observe`;
  - `plan(directory, const LayerCriticality&)` with the signed zip, the band and the budgets.

  `plan` stays pure; `off` and `global` produce exactly today's plans.
- `expert_movement.cpp`: feed `LayerCriticality` from `note_round`; start re-check and charges in
  `check_start`; charge transfer at the final commit (`v` into H) of a P ↔ H exchange.
- `moe_expert_cache.cu` admit: optional `flex_hits` pointer (null outside adaptive mode, so
  `static` runs the same kernel arguments as today).
- Telemetry, per epoch in the `movement` object:
  - per-layer `pR`, `p5`, `S5`, `SR`, `B5`, `BR` and `m`;
  - P ↔ H exchanges in and out per layer;
  - the epoch's lookups by served class per layer (from `decode_flex_hits`, exact);
  - `budget_limited` and start drops.

  The route profile gains `decode_flex_hits` per record.

### 18.9 CPU checks and the replay

1. **Policy oracle** (`test_expert_movement_policy.cpp`, exact). The independent naive planner
   gains the `layer` gate: `U`, `D`, the zip and band, budgets with net same-layer charges, the
   flex-held skip, claims and the queue order. Cases:
   - all layers balanced, which plans no P ↔ H;
   - C12-like (late 5090-critical, early R9700-critical), which plans only early-up/late-down
     pairs with charges within budget;
   - C8-like (5090-critical everywhere), with hot-P-down/cold-H-up pairs bounded by `BR`;
   - `off` and `global`, which must equal the existing oracle;
   - a property test: random fixed values, plan and apply repeatedly with the guard off; the
     loop must terminate without revisiting a placement (§18.6, item 4).
2. **`LayerCriticality` oracle** (exact). A naive recomputation over random `RoundSides`
   sequences covers:
   - the split and unsplit `WR` rules and layer 47;
   - classification ties at `ε`;
   - volume-weighted decay;
   - the round EMA and the `pend`/`infl` transfer and decay;
   - invalid and non-helper rounds, which are ignored.

   `test_round_timing.cpp` gains `post5` for unsplit and split rounds, on both branches.
3. **`movement_replay.py`:**
   - `--gate layer` replays the planner exactly from the per-epoch layer telemetry of an adaptive
     run (P ↔ H location agreement).
   - `--layer-model FILE` runs a closed loop. The model is fitted from a `lanes-time`
     `timing.json` and G1's per-layer served-class lookups, per layer
     `5090 = c5[l] + β_P · local`, `R9700 = cR[l] + β_H · helper`, and the waits follow from the
     model's windows. Each epoch applies the planned swaps to the per-layer loads and recomputes
     the signal. Outputs per epoch:
     - modelled Σ max;
     - exchanges per layer;
     - layer class flips;
     - records moved back.

     It chooses α, ε and the half-lives and checks for oscillation. It is a tuning aid, not a
     prediction (D9): the speed claim comes from G3.

### 18.10 GPU plan

Before each GPU session: a read-only correctness review of the diff, its fixes, and the fast unit
tests. Each session holds both GPU locks (`run-step.sh`) per step, checks host RAM and the
host-side `nvidia-smi` first, states its estimate and stays within its budget.

- **G1. Diagnostic, C12 K2, ~25 min including the HIP build.** Settles the report's open item.
  - **Setup.** The report's `lanes-time` shape (4K prompts, 1M NVFP4 KV, helper and pipeline on,
    teacher-forced). `--expert-residency adaptive` with `--expert-residency-gen5-rate 0
    --expert-residency-x4-rate 0`, so the startup placement stays (the static placement within
    the bank bound) while the counter and epochs run.
  - **`lanes-time` changes.** The parity tool's `lanes-time` gains the residency flags and writes
    the movement epochs.
  - **Outputs.** Per layer, the decode lookups split into P, mirror, tail-flex, H and mapped; per
    layer `W5`, `WR` and `post5`; β fitted per lookup (expert phase against local lookups,
    R9700 busy against helper lookups).
  - **Decision, if the late-layer local lookups are mostly P.** LW's lever applies.
  - **Decision, if mostly mirror or tail-flex.** A demoted P record is likely mirrored back:
    - LW still relieves the early R9700-bound layers (the P slots move there), but not the late
      layers;
    - the late-layer lever is a per-layer mirror value in the refill kernel (48 entries beside
      `primary_weight`), which is then planned separately;
    - G3 still runs, with that expectation stated.
- **G2. Offline (CPU).** Fit β, then run the closed-loop replay at the C12 K2 and C8 K3 models to
  set α, ε and the half-lives. Done when there is no layer class oscillation over 50 epochs and
  the exchanges settle.
- **G3. A/B, `lanes-time`, ~75 min.** Cut to one pair per cell if the first cell runs over.
  - **Arms.** Movement on in both: `adaptive`, default movement parameters, `--expert-residency-gate
    on` (global) against `layer`.
  - **Cells.** C12 K2, C8 K3 and C4 K5 (C4 K5 is unsplit, which exercises the `post5` rule), two
    alternating pairs per cell.
  - **Rounds.** `--rounds 4000 --warmup 2500`. The warmup covers convergence: about 150–300 x4
    exchanges at ≥ 3 boundaries each, inside the guard of ~1,500 rounds. A run is valid if its
    measured window commits at most 5% of its warmup's P ↔ H exchanges.
  - **Judged by** steady round time and the per-layer steady means from `timing.json`: `W5[l]`,
    R9700 idle and the imbalance `Σ_{l=2..46} (W5[l] + WR[l])`, with layers 37–46 and 2–36
    reported apart.
  - **Decision:**
    - **Pass:** `layer` becomes the default, and the global gate and its busy sums are removed.
      Requires C12 K2 round time better by ≥ 0.3 ms (~1%) in both pairs, with the imbalance
      lower, and C8 K3 and C4 K5 no worse than 0.3%.
    - **Imbalance falls without a round-time gain:** the linear critical-path model is wrong.
      Park with the data.
    - **One cell regresses beyond 0.3%:** one retune of α and ε through G2, then one rerun of that
      cell.
- **G4. Helper Engine suite, ~30 min.** `./scripts/run-unit-tests.sh --real --with-helper` in
  `adaptive` mode with `--expert-residency-gate layer` and §17.6 test 10's aggressive parameters,
  plus `α = 1` and `ε = 0`, so cross-layer P ↔ H exchanges run throughout. The suite's
  `HistoryReplay` criteria must hold. The executor's exchange kinds and fences are unchanged, so
  §17.6 tests 3–9 are not rerun. The admit counter's new pointer runs under compute-sanitizer
  memcheck in the commit-Op test's admit case.

### 18.11 Build order and contract changes

Each step is a set of commits on `flash-next-layer-weight`, from `qwen3.8-flash-next`.

1. **Counter and telemetry.** `post5`, `decode_flex_hits`, the per-layer epoch telemetry and the
   `lanes-time` residency flags. Then G1.
2. **Policy.** `LayerCriticality`, the signed planner, the budgets, the start re-check and the
   oracles; the replay extensions. Then G2.
3. **G3, then G4.** After a pass, the follow-up commits remove `global`, the busy sums and
   `criticality_margin`, and make `layer` the default. Merge once, with the decision recorded
   here.

Contract changes:

- **The §17.8 sentence on adaptive exchanges** gains: "; 5090 ↔ helper exchanges also follow
  per-layer critical-path waits of recent helper rounds and pair records across layers within a
  codec".
- **`docs/cli.md` and `docs/serving.md`** document the gate values.
- **Prefill.** Prefill keeps splitting by the residency at its round's start. LW's moves change
  prefill's per-layer split without a prefill signal, and decode comes first. The prefill effect
  is reported from G3's runs, not gated.

## 19. Codec-aware tail: NVFP4 records stay out of T

With a helper, flex slots are F3-only, so every lookup of an NVFP4 record in T is a mapped read of
2,764,800 bytes inside the expert kernel (42–58 µs). An F3 record in T is a flex hit almost
always: the bench measures 0.53 misses in 481 lookups per round, and production's hit rate is
0.99908. §19 changes the startup planner so that the bank takes the NVFP4 records that the ratio
order leaves in T, and reports their mapped reads. Both modes use the planner. Helper-off
execution is unchanged. Reviews: `out/sol/gpu-train/layer-balance/review-tail-correctness.md` and
`review-tail-alternatives.md`.

### 19.1 Measurements (host only)

The planner is restated in Python (`plan_expert_helper`: per-codec P by count, H by
`count / bytes` under the bank budget) and reproduces the logged tiers exactly at both shapes:

- bench C12 K2: P 513/5749, H 975/15378, T 95/1866 (NVFP4/F3), bank budget at the 33.40 GB bound;
- production 1M KV: P 475/5324, H 983/15293, T 125/2376, budget 33,254,860,800 bytes.

Inputs are the compiled CALIB counts, the artifact codec map and the production route profile
`residency-3a/inputs/route-profile-prod-20261123-full.json` (441,282 rounds). Lookups per round:

| | NVFP4 T records | NVFP4 T lookups / round | F3 T lookups / round |
|---|---|---|---|
| bench placement, bench traffic (`base-K2-C12.log`: T − T-F3 = 8,411 over 120 rounds) | 95 | **≈ 70** | ≈ 481 |
| production placement, production traffic (serve log: T − T-F3 = 1,320,502) | 125 | **2.99** | 15.6 |
| production placement, production profile (emulated) | 125 | 2.99 | 15.6 |
| bench placement, production profile (emulated) | 95 | 1.85 | 10.3 |

- **Where they are.** At the bench placement there are 3.8 NVFP4 T records per layer in layers
  37–46, against 1.6 in layers 2–36. At the production placement the figures are 4.4 against
  2.2.
- **What production traffic does with them.** Production traffic routes only 0.74 of its 2.99
  NVFP4 T lookups per round to layers 37–46, so the late concentration of mapped reads is a
  bench-traffic effect. A per-record bench profile, from the confirmation run (§19.4), settles
  the per-layer split of the bench.
- **Cause: drift from CALIB.** The NVFP4 T records are cold under CALIB. At the bench placement
  the hottest has 1,802 counts and the median 812, against 63,824 for the coldest F3 P record and
  1,314 for the coldest F3 H record. The bench routes to them heavily. The NVFP4 records are the
  study's 1,583 most-routed experts, so they are hot in general, and the production CALIB
  undercounts some of them.
- **Consequence for the rule.** A count-based rule, "no NVFP4 record in T while a colder F3
  record holds a P slot", is already satisfied by every current placement and would change
  nothing. The same holds for a `count / bytes` comparison with H. The rule therefore has to be
  by codec.

### 19.2 The placement rule (implemented)

**Rule.** `plan_expert_helper` admits the complement of P into the bank in the NVFP4-first order:

- every NVFP4 record ahead of every F3 record;
- within a codec, the existing `count / record_bytes` order, ties to the lower index;
- each whole record that still fits, continuing past one that does not.

That order stands while the F3 records it leaves in T number at most the 5090's F3 flex slots at
startup (`primary_flex_slots`, the same count `place` reports). Otherwise the bank keeps the
ratio order over both codecs. The `expert-helper tiers` line names the order (`bank-order=`).

P is unchanged: the same fixed slots, the same 11% NVFP4 split, the per-codec count top.

**Why the flex bound (review L2).** A bank smaller than the NVFP4 complement (at most 4.38 GB at
the production P) would fill with NVFP4 records of CALIB count 800–1,800. It would leave F3
records with up to about 60k counts in a T far larger than the flex pool, where most of them
would be mapped reads. The rule's premise is that an F3 record of T is a flex hit, and that
holds only while the F3 tail fits the flex slots, so the planner applies the rule only then.

- **The bound is the startup flex count.** KV can later borrow flex extents, but the same is true
  of today's tail. Both production and bench shapes have 5,376 F3 flex slots, against an F3 tail
  of 1,998 (bench) or 2,550 (production) under the rule.
- **The test case at the boundary.** The placement test covers an F3 tail exactly at the bound
  (NVFP4-first) and one slot below it (ratio). It also covers a 2 GiB bank, which takes the
  ratio order.

**Exact identity condition (review L1).** The NVFP4-first order admits exactly the ratio order's
set whenever the ratio order leaves no NVFP4 record in T. In that case every NVFP4 record of the
complement fits under either order. Every later F3 record also fits or fails in the same
sequence, because an F3 failure ends all later F3 fits.

- **Placements that are unchanged:** every placement whose pre-§19 tail held no NVFP4 record,
  full coverage included. §17.6 test 4 is therefore unaffected.
- **Placements that change:**
  - **Bench C12 K2:** 95 NVFP4 records go T → H, and the 132 coldest F3 H records go to T (CALIB
    1,314–1,426). The tiers become P 513/5749, H 1070/15246, T 0/1998.
  - **Production 1M KV:** 125 NVFP4 records go T → H and 174 F3 records go H → T (CALIB
    1,773–1,920). The tiers become P 475/5324, H 1108/15119, T 0/2550.

**Why the bank, not P.**

- P's split is the tuned 11% rule. Converting F3 P slots would remove hot F3 local hits.
- The bank keeps its byte budget and gives up its coldest F3 records, which the flex slots cache
  in T.
- Per lookup:

  | Record | Card | Cost |
  |---|---|---|
  | NVFP4 in T | 5090, mapped read | 42–58 µs |
  | NVFP4 in H | R9700 | about 5 µs |
  | F3 in T, flex hit | 5090 | about 1.4 µs |

  The NVFP4 R9700 cost is 1.385 × the bytes of an F3 record at the stage-4a F3 marginal of 3.9
  µs, and is unmeasured (review M3). The ratio is at least 8 in every case, while the CALIB counts
  that decide the ratio order differ by less than 1.4×.
- An NVFP4 record left in T whose traffic drifts up has no cache path at all. The bench shows the
  price: 2.9–4.1 ms per round.

**What else changes (review M2).**

- **Flex demand and idle-KV eviction.** The admission domain (F3 ∧ T) grows by the displaced
  records: 132 (bench), 174 (production).
  - Flex demand, the admittable F3 records beyond the fixed F3 slots, drives idle-KV eviction. It
    grows by about 264 MB (bench) and 347 MB (production).
  - Idle retention at the production 1M-KV shape is therefore evicted to RAM somewhat sooner.
- **Mirror displacement.** The mirror domain (F3 ∧ H) shrinks by the same records.
  - The displaced records compete for flex slots as tail records. A tail record's weight is 10 at
    one active request, falling to 1 at eight or more; a mirror always weighs 1.
  - At C1–C4 they can displace mirrors up to 10× hotter by count. At C12 the bench flex pool holds
    the whole F3 tail and about 3,200 mirrors, so they displace about 132 mirrors.
- **Host tail.** It grows by 0.9 MB (bench) and 1.8 MB (production); the tail-mapping fixed point
  covers it.
- **VRAM.** No change on either card: the 5090's P and the R9700 bank byte budget are the same.

**Expected effect.**

- **Bench C12 K2:** 70 mapped reads per round leave the 5090, 2.9–4.1 ms of 5090 busy time. The
  R9700 gains about 0.35 ms (70 lookups at about 5 µs).
  - The added NVFP4 H records concentrate in layers 37–46: 3.8 per layer against 1.6 elsewhere.
  - The per-layer join is synchronous, so in a layer where the R9700 becomes the critical side the
    increment adds to round time directly.
  - The A/B therefore reports the per-layer 5090 wait for layers 37–46.
- **Production:** 2.99 mapped reads per round, about 0.13–0.17 ms of 5090 busy time.
  - The R9700 takes about +4 µs per round net: +2.99 NVFP4 lookups and −1.77 F3 lookups.
  - Mirror effects come on top.
  - Round time gains less at C1–C4, where the R9700 is critical.
- **The main value is robustness.** A traffic regime that moves onto these records costs 3–4 ms
  per round today, and about 0.1–0.35 ms on the R9700 with the rule.

**Outputs.** Record bytes, kernels and arithmetic are unchanged. The rule changes which card
computes the moved records' routes:

- NVFP4 records that the 5090 read from mapped memory now run on the R9700, which returns its
  FP32 partial rounded to BF16;
- the displaced F3 records now run on the 5090 (flex hits or mapped reads).

Helper-on greedy output can therefore change against base `119b7db95` wherever the placement
changes, within the existing helper rounding contract. Helper-on reference outputs at those
placements need re-baselining. Helper-off output is unchanged. D11 states the identity condition.

**Adaptive mode keeps the rule.**

- Every exchange stays within a codec and conserves each location's per-codec count (§17.2).
  Under the rule NVFP4's durable RAM count is zero and stays zero, and no NVFP4 P ↔ RAM or H ↔ RAM
  pair can form.
- The only NVFP4 records in RAM are P ↔ H exchanges' transients in the slack chunk between commits
  (§17.3). There are 8 NVFP4 slack slots, an exchange needs 2, and `x4_in_flight = 1`.
- **The startup fixed point (§17.4) holds.**
  - For NVFP4, the per-codec rank target puts the count top in P and the rest in H, which is the
    planned placement.
  - For F3, H remains a count prefix of the complement.
  - The policy oracle's fixed-point case and the replay's fixed-point case cover the shape.
- `movement_replay.py` restates the rule (its `plan` takes `--startup-flex-slots`).
  `placement_census.py` on `flash-next-residency-3a` must take the same change before its next use.

### 19.3 Telemetry of mapped NVFP4 reads (host only)

There is no device change. `decode_route_counts` already counts every routed record whatever its
location, so the host derives the mapped NVFP4 reads.

- **The report.** `report_helper_routes` prints `T-NVFP4-mapped`, the lifetime decode lookups of
  NVFP4 records in RAM (T). Each of them is a mapped read. They are the `T − T-F3` that the line
  already implied.
- **Epochs.** Each movement epoch's `Mapped` class (§17.4) includes these reads, and the route
  profile's per-record `decode_lookups` gives their per-layer split.
- **Per-round round timing.** It still counts only the F3 admission domain (`TailDemand`), so its
  `5090-link-MB` excludes mapped NVFP4 reads.
  - Under the rule that count is zero at startup and transient in adaptive mode.
  - A per-round device counter (taken from the full routed set before eligibility filtering,
    with a single writer) is not worth an admit-kernel change.

### 19.4 Checks and GPU plan

**CPU** (done with the implementation):

- `ninfer_flash_next_helper_placement_test`. Its independent model gains both bank orders and
  the flex bound, and covers:
  - the L1 property on every case;
  - the boundary at and one below the NVFP4-first F3 tail;
  - a 2 GiB bank.
- `ninfer_flash_next_expert_movement_policy_test`, whose fixed-point case now has no NVFP4 RAM
  record.
- `test_movement_replay.py`: planner cases for both orders and a fixed-point case of the
  NVFP4-first placement.

**GPU** (≤ 1 h, after the code review; both GPU locks; host checks first). The confirmation run
needs no new build: the base log already gives 8,411 NVFP4 T lookups, and a per-record route
profile from the run gives the per-layer split.

1. **Static-mode `lanes-time` A/B.**
   - **Arms.** Base `119b7db95` against this branch.
   - **Cells.** C12 K2, C8 K3, C4 K5 and C1 K5, two alternating pairs per cell.
   - **Reported per cell:**
     - round time;
     - 5090 and R9700 busy time;
     - the per-layer 5090 wait for layers 37–46 and the R9700 idle;
     - `T-NVFP4-mapped`, `mirror-hits` and `resident-mirrors`;
     - with the route profile, the per-layer lookups by location and codec.
   - **Pass.** C12 K2 and C8 K3 faster by more than the spread of their pairs, and C4 K5 and C1 K5
     no worse than 0.3%.
2. **One prefill cell** (review L3): a 16K-token prefill, base against the rule, reporting prefill
   time. Prefill also moves NVFP4 work to the R9700 and F3 work to the 5090.
3. **The helper Engine suite**, in static and in adaptive mode, before the merge.

**Results (2026-11-24, both GPUs).**

- **Setup.** Static-mode `lanes-time`, 4K prompts, 1M-token NVFP4 KV, helper and pipeline on,
  120 rounds with 20 warmup. Base `119b7db95` against `239a70872`, two alternating pairs per
  cell.
- **Reading the table.** Round times are steady means. Mapped NVFP4 reads are per round, from
  `T − T-F3`.

| Cell | Round ms, base → rule | Mapped NVFP4 reads / round | 5090 busy ms | R9700 busy ms | Mirror hits / round (resident) |
|---|---|---|---|---|---|
| C12 K2 | 28.75 → 25.70 (**−10.6%**) | 70.1 → 0 | 26.37 → 20.86 | 21.01 → 21.77 | 827 → 787 (3211 → 3078) |
| C8 K3 | 20.55 → 20.12 (**−2.1%**) | 9.1 → 0 | 20.01 → 19.51 | 13.09 → 13.25 | 999 → 965 (3675 → 3568) |
| C4 K5 | 19.44 → 19.35 (−0.5%) | 18.4 → 0 | 15.42 → 14.20 | 9.21 → 9.29 | 850 → 840 (4252 → 4171) |
| C1 K5 | 10.41 → 10.40 (0.0%) | 0.7 → 0 | 9.66 → 9.63 | 2.92 → 2.93 | 357 → 361 (4851 → 4813) |

- **Each pair agrees within 0.04 ms.**
- **Layers 37–46 at C12 K2.**
  - R9700 idle following those layers falls from 2.88 to 0.05 ms per round.
  - The 5090's wait in them rises from 0.11 to 0.76 ms; the R9700 becomes critical there, as
    review M3 expected.
  - The 5090's wait in layers 2–36 rises from 2.05 to 3.67 ms.
  - The net is still −3.06 ms per round.
- **A 16,384-token prefill** (bench mode, one lane, two pairs): 8,305/8,325 against 8,310/8,338
  tokens per second, neutral.
- **The helper Engine suite** (`--with-helper`, and `--with-helper --adaptive`) passes.

With the 5090's mapped NVFP4 reads gone, the C12 K2 per-layer balance that §18 started from no
longer exists in that form: the late layers are now R9700-bound as well. §18 stays parked.
