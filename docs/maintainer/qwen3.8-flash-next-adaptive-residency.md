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

### 17.1 Direction and scope

User decisions of 2026-11-23, which take precedence over §3, §7.6, §9 and §13 where they conflict:

- **D9.** Movement is built now. The prerequisites on stage 1b's model and decision point M are
  lifted for RM. Stage 1b's replay model failed validation (3 of 8 gating cases;
  `out/sol/gpu-train/residency-1b/summary.txt`), so nothing in RM is sized or predicted from it.
- **D10.** Intermediate steps are gated on correctness and the absence of bugs only. There are no
  speed A/Bs and no fixed-work timing gates. The finished feature is measured on real serving
  (per-card round timing and route-profile telemetry), on against off.
- **D11.** `--expert-residency static|adaptive` (CLI and serve, helper mode only; default `static`)
  selects movement. `static` is today's behaviour: the startup placement stays fixed for the
  process lifetime and outputs are bit-identical to the base for the same inputs and history.
- **D12.** Policy rates, thresholds and costs are startup parameters (`ProgramOptions::
  expert_movement`, with CLI and serve flags), so serving evidence can retune them without a
  rebuild.

**Evidence for the lever.** A placement compiled from 10:28–14:30 production traffic served 76.4% of
the 14:30–20:10 routes (751M) of the same server locally, against 82.4% for an older placement, and
the pinned share fell from 67.9% to 54.7%
(`tools/parity/qwen3_8_flash_next/placement_census.py`, branch `flash-next-residency-3a`). About
85% of routes go through P or H, which are fixed today. Only flex slots adapt.

**RM** is the smallest end-to-end slice of the 2b → 3b → DC stack that moves records between P, H
and RAM while serving. It contains §7's directory, durable moves, reuse fences and RAM pool, but
gives every location a fixed per-codec capacity. It contains §9's adaptive bank membership, with
direct RAM ↔ R9700 DMA (D5) as the only x4 path. It adds one slow policy (§17.4).

RM excludes:

- the unified fast layer over dedicated slots (§7.6, first item; see §17.9);
- every lendable-slot change, including stage 2a's weight table and `EmptyOnly` admission (§17.9);
- DC: H → RAM moves read the bank over x4, like today's mirror readback, and no record is read from
  disk after startup;
- 4a/4b, `D_max > 0` and H = 2.

### 17.2 Locations and capacities

Each of the three durable locations is a pair of slot pools, one per codec. Their capacities are
fixed at startup from the initial placement:

| Location | Storage | Capacity of codec c |
|---|---|---|
| `P` | 5090 fixed slots (today's pinned pools) | `P_c` from the startup plan |
| `H` | R9700 bank, laid out as two codec slot pools (the same bytes as today's packed bank) | `H_c`, the initial H count |
| `RAM` | pinned host pool: per-codec slot arrays in chunks of at most 4 GiB, CUDA-mapped, and HIP-registered in `adaptive` mode only | `T_c + K_c`, with `K_F3 = K_NVFP4 = 8` (38 MB) |

- Every move stays within one codec, so each location's occupied count per codec stays constant.
  Only slack RAM slots are in use transiently. The F3 count that `FlexDemand` uses stays `T_F3`.
- `ExpertHostStore`'s packed kept-record layout is replaced by this pool type in both modes. Helper-off
  uses one pool holding every record with no slack; nothing else changes in helper-off (D6).
- Startup sizing is today's tail-store reserve loop plus the 38 MB of slack. RM adds no other host
  or VRAM term, so the §7.5 fixed point reduces to the existing loop.

**Invariant (C′).** After every commit, each record has exactly one durable location, and its slot
is named only by that location's tables. Flex slots hold clean duplicates of RAM records (tail
copies) or H records (mirrors) only. `D_max = 0`.

### 17.3 Primitive moves, exchanges and fences

A **primitive move** carries record r from its current slot to a free slot d of another location,
in five steps:

1. **Reserve** d from the destination's free list.
2. **Copy** the exact bytes on the edge's stream (table below).
3. **Complete.** At a boundary, the host polls the copy's event. It never waits on it.
4. **Commit** at the next settled boundary. All ready commits are batched, after one
   `join_refill`: one CUDA kernel runs on the compute stream, and the bank-table edits are queued on
   the HIP execution stream before the next `begin_round`.
5. **Fence**, then return the source slot to its free list.

| Edge | Stream | Source | Destination |
|---|---|---|---|
| P → RAM | CUDA movement stream (new), D2H | P slot (concurrent readers only read) | free RAM slot |
| RAM → P | CUDA movement stream, H2D, after a device-side wait on the P slot's fence event | RAM slot | free P slot |
| H → RAM | HIP x4 copy stream (today's mirror-readback stream), D2H | bank slot | free RAM slot |
| RAM → H | HIP x4 copy stream, H2D | RAM slot | free bank slot |

No edge copies directly between the cards. A host-observed event completion orders every
cross-runtime handoff, so neither runtime waits on the other's event (M-1). All x4 bulk copies,
mirror readbacks included, are FIFO on one HIP stream.

**Exchanges** are the policy's units. Each is a fixed sequence of primitive moves, and each move
commits on its own, so (C′) holds between steps. An exchange starts only when its slack RAM slots
are free, runs to completion and is never preempted.

| Exchange | Moves | Slack RAM |
|---|---|---|
| P ↔ RAM (r up, v down) | v P→RAM; then r RAM→P into v's slot | 1 |
| H ↔ RAM | v H→RAM; then r RAM→H into v's bank slot | 1 |
| P ↔ H (r ∈ H up, v ∈ P down) | v P→RAM and r H→RAM; then r RAM→P into v's slot and v RAM→H into r's bank slot | 2 |

**Commit effects.** A new Op, `ops::moe_expert_residency_commit`, is one CTA over the list of ready
entries (at most the moves in flight). For each record r it:

- sets `expert_table[r]` and `host_table[r]` for the destination:

  | Destination | `expert_table[r]` | `host_table[r]` |
  |---|---|---|
  | P | P slot and tag | tag only |
  | RAM | RAM address and tag | RAM address and tag |
  | H | tag only | tag only |

- sets the local bit (P ∪ RAM), the admission bit (F3 ∧ RAM) and the mirror-domain bit (F3 ∧ H);
- releases any flex copy of r (`slot_index[r] ≥ 0`): the slot becomes empty, its reference bit is
  cleared, and the mirror count drops by one when the copy was a mirror. The host then requests a
  refill.

The HIP bank-table entry of r is written when r commits into H and cleared when it commits out
of H.

**Ownership.** The device bitsets (local, admission, mirror domain) and their host shadows (including
`mirror_bits_`) move from `ExpertHelper` and `ExpertResidency`'s copies into one owner: the
residency directory, inside `ExpertResidency`. `ExpertHelper` keeps the bank, the HIP tables and
the x4 stream. It also gains bank slot read, write and table-entry calls, and mirror readback
resolves bank slots through the directory. `ExpertHelperPlacement` becomes the initial placement
only. Every host consumer of its masks (`Program` tail and mirror reports, `plan_warm_flex` at
startup) reads the directory instead.

**Fences**

- **Freed P slot.** Event `F_P` is recorded on the compute stream after the commit. The RAM → P copy
  into that slot waits on `F_P` on the movement stream (device side).
- **Freed RAM slot.** Events are recorded after the commit on every CUDA stream that copies from
  `host_table` addresses: compute, fill, refill copy and movement. The slot returns to its free list
  when all of them have completed (polled at boundaries). The RAM → H copy that read it completed
  before its commit.
- **Freed bank slot.** Every HIP round that could read the slot was joined before the commit. Later
  readbacks and writes are FIFO on the x4 stream, and the cleared table entry is queued on the
  execution stream before the next round. The slot is free as soon as the commit is queued.
- **Refill.** `join_refill` before every commit means that no refill reservation or abandoned-readback
  consumer can name a moving record. An abandoned readback's HIP copy still precedes any later bank
  write on the FIFO x4 stream.

### 17.4 Policy

- **Signal.** Each record's decode/verification routed-set lookups, read from the existing
  `decode_route_counts` (I64 [512,48]). Every decode/verification admit already increments it for
  every routed record, whatever its tier. Prefill is not counted.
- **Epoch.** At the first settled decode boundary after `epoch_rounds` decode rounds, the host
  queues an asynchronous D2H of the counts (196 KB) into pinned memory. At a later boundary,
  once that copy is complete, the epoch's count per record is `c_r` (the snapshot difference).
- **Decay by volume, not by wall time,** so an idle server keeps its placement:
  `λ_r ← λ_r · 2^(−Δ/half_life) + c_r`, where `Δ = Σ c_r`.
  - The default `half_life` is 2^25 ≈ 33.5M lookups, about 15 minutes of the 14:30–20:10
    production average (751M lookups in 5.7 h ≈ 37K/s).
- **Prior.** `λ_r = profile_r · half_life / Σ profile`, from the compiled counts that made the
  startup placement. Within a codec, `plan_expert_helper`'s H is a prefix of the count order: a
  record that does not fit means no later record of that codec fits. The startup placement is
  therefore the policy's fixed point, and startup plans no exchange.
- **Target.** Per codec, records are ranked by λ, ties to the lower layer-major index. The top `P_c`
  belong in P, the next `H_c` in H, and the rest in RAM. This is the offline planner's rule, applied
  to live counts at the startup capacities. The policy does not credit flex copies (§17.9).
- **Candidates,** once per epoch, per codec and per boundary pair (hi, lo) ∈ {(P, RAM), (H, RAM),
  (P, H)}:
  - Zip the hottest records of lo with the coldest of hi.
  - Accept a pair while `λ_r ≥ hysteresis · λ_v + margin` and neither record has committed a move
    within the last `guard` lookups of volume.
  - The gain is `(λ_r − λ_v) · (cost_lo − cost_hi)`, with per-lookup costs from §2's measured proxies:
    P 1.7 µs, H 4.5 µs, RAM 42 µs.
  - P ↔ RAM goes to the Gen5 queue, H ↔ RAM and P ↔ H to the x4 queue. Each queue is sorted by gain,
    holds at most `epoch_exchanges` entries, and is rebuilt every epoch, so candidates not yet
    started are dropped.
  - Each exchange strictly raises Σ λ · value, with value monotone in the tier, and hysteresis bounds
    the sequence, so the placement converges to the target without cycles.
  - Selection uses `nth_element`, O(N + k log k), so a boundary never sorts all 24,576 records.
- **Rates.**
  - Starts happen at settled decode boundaries and at idle service polls.
  - Each queue starts at most its per-round limit at a boundary.
  - At most `x4_in_flight` x4 copies are in flight, mirror readbacks included.
  - Commits happen at any settled boundary, never inside a round, so every round, prefill included,
    sees one fixed residency.
  - Copies may overlap prefill rounds. The small prefill cost is accepted (decode first).

| Parameter (`ProgramOptions::expert_movement`) | Default | CLI/serve flag |
|---|---|---|
| `mode` | `static` | `--expert-residency` |
| `half_life_lookups` | 2^25 | `--expert-residency-half-life` |
| `hysteresis` | 1.25 | `--expert-residency-hysteresis` |
| `margin_lookups` | 16 | — |
| `guard_lookups` | `half_life / 4` | — |
| `epoch_rounds` | 64 | — |
| `epoch_exchanges` (per queue) | 64 | — |
| `gen5_starts_per_round` / `gen5_in_flight` (exchanges) | 1 / 2 | `--expert-residency-gen5-rate` (starts) |
| `x4_starts_per_round` / `x4_in_flight` (copies) | 1 / 1 | `--expert-residency-x4-rate` (starts) |
| `cost_primary_us`, `cost_helper_us`, `cost_ram_us` | 1.7, 4.5, 42 | — |

Per-card round timing and the link MB per round from stage 1 are the measured inputs for retuning.
The 1b model is not used (D9).

### 17.5 Failures, teardown and numerics

- **Failures.** CUDA failures throw as Program failures. A HIP copy error or deadline expiry (30 s,
  as for mirror readback) poisons the helper, with no fallback.
- **Teardown** drains the movement stream, and the x4 stream with its deadline, before any pool,
  bank or fence event is freed.
- **Numerics.** §11 applies, with the residency snapshot being the directory at the round's start.
  Moving a record between cards changes the side that computes it, so helper-on output depends on
  the movement history, as it already does on the mirror history. `static` is the reproducible
  configuration; there is no Frozen mode. Copies are exact. Destination checksums are verified by
  qualification (§17.6), not per move in production.

### 17.6 Correctness plan (no speed gate)

**CPU, no GPU:**

1. **Policy oracle** (exact). Covers:
   - decay and prior;
   - target ranking;
   - zip, hysteresis, margin and guard;
   - gain order, queue split and rate limits;
   - the startup fixed point, which plans zero exchanges on the compiled profile.
2. **Directory model** (exact; AddressSanitizer). Randomized exchange sequences with simulated copy
   completions and fence events. After every step it checks:
   - (C′);
   - each pool's slot ↔ record bijection;
   - free lists and slack (never negative);
   - that no slot is reused before its fence;
   - that the derived local, admission and mirror bitsets equal the directory.

**GPU, CUDA only:**

3. **Commit Op** against a CPU oracle (exact) on random cache states, covering:
   - flex tail copies and mirrors;
   - the mirror count;
   - multi-entry lists;
   - every destination.

   Run under compute-sanitizer memcheck and racecheck.

**GPU, both cards (HIP build; both GPU locks):**

4. **Static bit-identity.** With `--expert-residency static`, the helper-on Engine tests are
   token-exact against base `805dc7df5` (greedy). This covers the pool, bank-layout and ownership
   refactor.
5. **Scripted exchanges.** The executor accepts exchanges from the policy or from a test. A test
   schedule covers every exchange kind for both codecs, including:
   - a source that is a resident mirror or a flex tail copy;
   - a destination freed at the same boundary;
   - KV reclaim of flex slots at a commit boundary.

   It decodes real prompts at C1 and at C8 with pipelined split rounds. After every boundary,
   `verify_expert_residency` (extending `verify_helper_mirrors`) checks, exactly:
   - device tables, bitsets and the HIP bank table against the directory;
   - every record's bytes at its location against its startup checksum.

   Output stays within the decode-forced KL panel of expert-helper §8's valid-route envelope against
   CUDA-only.
6. **Graph against eager.** Bit-identical at a fixed snapshot after moves.
7. **Lifecycle:**
   - teardown with a Gen5 and an x4 copy in flight;
   - an injected HIP copy failure during a move, which poisons, gives no fallback and destroys
     cleanly;
   - cancellation, idle-timeout RAM eviction and continuation restore with movement on.
8. **Engine suite** `--real --with-helper`, with `adaptive` and aggressive parameters (half-life
   2^20, hysteresis 1.0), once at the end.

**Tuning aid, not a gate:** a CPU replay of the policy over the server's cumulative route-profile
snapshots (extending `placement_census.py`) reports held-out local coverage against `static` for the
chosen defaults.

The total GPU budget is at most 2 h.

### 17.7 Build order

Each step is a set of commits on `flash-next-residency-move`. The merge comes once, after step 3,
with no interim merge.

1. **Pools and directory, `static` only.**
   - The RAM pool type replaces `ExpertHostStore`.
   - The bank is laid out as codec slot pools.
   - The directory owns the bitsets.
   - The commit Op and its test.

   Gate: tests 3 and 4.
2. **Executor:** moves, fences, exchanges, the x4 stream shared with readback, and HIP registration
   of the RAM pool. Gate: tests 2, 5, 6 and 7.
3. **Policy:** the flag, parameters and telemetry. Telemetry is a `movement` object in the
   route-profile JSON (exchanges and copies per edge, bytes per link, candidates rejected by
   hysteresis or guard, final tier per record) and the destruction line of §12. Gate: tests 1 and
   8, and the replay aid.

### 17.8 Contract changes (AGENTS.md, expert-helper document, `docs/cli.md`, `docs/serving.md`)

- "In helper mode the primary's fixed expert slots hold a pinned hot set." → "In helper mode each
  routed record has exactly one durable copy, in a primary fixed slot, a helper bank slot or a
  startup-pinned host pool sized from the configured maximum KV. With `--expert-residency adaptive`,
  same-codec exchanges between these locations at settled boundaries follow volume-decayed
  decode/verification lookup counts; `static` keeps the startup placement."
- "the helper keeps every master copy" → "a mirror copies the helper's durable copy".
- "for static expert ownership in decode, verification and prefill" → "for expert ownership in
  decode, verification and prefill, static or adaptive".
- "The store pins only the tail" → "The host pool pins the tail plus a fixed slack, registered with
  HIP when residency is adaptive".
- "Compiled routing counts are placement policy, …" → append "; they set the initial placement and
  the adaptive policy's prior".
- "Mirrors follow earlier traffic, so helper greedy output can depend on prior requests" → "Mirrors
  and adaptive residency follow earlier traffic, …".

### 17.9 Decisions against the larger design

- **Stage 2a is not folded in.** Its table values lendable copies (tail against mirror), which is
  orthogonal to P/H/RAM membership. Folding it in would change two policies under one flag and
  confound the on/off serving comparison. It stays parked as its own stage.
- **No unified fast layer over dedicated slots.** With sole copies in P, every demand eviction from a
  dedicated slot would be a durable write-back. The slow policy owns P, H and RAM, and flex slots
  keep absorbing conversation-scale locality.
- **Bank reads over x4, not DC.** Today's readback already reads the bank over x4 during decode at
  one record in flight. RM uses the same stream and budget. DC returns only if serving shows x4
  movement costs decode.
- **No cross-codec moves.** Codec counts per location are fixed at startup. NVFP4 is 6% of the
  records, and fixed counts keep every slot pool fixed-size.
