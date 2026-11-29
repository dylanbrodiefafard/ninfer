# Flash-Next: a second R9700 expert helper

Design for branch `flash-next-dual-helper`, from `qwen3.8-flash-next` `da9536d67`. It is a
temporary plan. When the implementation merges, its stable content moves into
`docs/maintainer/qwen3.8-flash-next-expert-helper.md`,
`docs/maintainer/qwen3.8-flash-next-adaptive-residency.md`, `docs/maintainer/qwen3.8-flash-next-plan.md`
and `AGENTS.md`, and this file is removed. Nothing here is built. No GPU was used to write it.

Inputs: the helper and adaptive-residency documents; production `round-timing` and tier lines in
`out/sol/serve/serve-2026-11-2{7,8}*.log`; `out/sol/inv-r9700/README.md` (helper wait per class),
`out/sol/inv-layer/README.md` (per-layer imbalance after §19), `out/sol/inv-seam/README.md` (host
seams); `out/sol/gpu-train/prefill-mirror/phase-a.md` (prefill wire and grouped-Op costs). Real
traffic decode time share: C1 62%, C2–C4 22% (inside: C2 56%, C3 17%, C4 27%), C5–C10 12%,
C11–C12 4%.

## 1. Summary of decisions

1. **Contract.** `--expert-helper-pci` may be given once or twice with distinct addresses; at most
   two gfx1201 helpers. One address keeps today's behaviour bit for bit (placement, wire, graphs,
   outputs for the same mirror set).
2. **The host tail vanishes at every KV size.** Two banks hold about 66.5 GB against 50.29 GB of
   routed records, so T = ∅ even with an empty P. At the user's 1M-token, 8-lane shape, 28 GB of
   helper VRAM is left after every record has one durable copy.
3. **Asymmetric roles from link speed.** The CPU-attached R9700 #2 (Gen5 x8, the **fast helper F**)
   holds the hottest complement of P as durable copies. The chipset R9700 #1 (Gen4 x4 shared, the
   **slow helper S**) holds the cold remainder durably and fills its spare VRAM with **replicas**:
   clean copies of F's hottest records.
4. **Two startup-fixed execution maps.** A decode map balances each layer's helper work across F
   and S, using the replicas. A prefill map sends every replicated route to F, so prefill traffic
   stays off the x4 link. S's prefill packets are compacted.
5. **Wire.** Each helper has its own mailbox, sequence space, HIP graphs, failure lines and
   prefill ring. Decode request activations are written once into a shared region that both
   helpers read. Responses are per helper. The 5090 adds no graph node per layer: partition,
   publish, acquire and join each serve both helpers inside the existing kernels.
6. **Join.** `BF16((local_fp32 + float(h_F)) + float(h_S))` in that fixed order. Each helper
   rounds its own FP32 partial to BF16 once. This is the same envelope class as today, with one
   more export rounding.
7. **Failures.** Either helper's failure poisons the Engine. There is no degraded one-helper or
   CUDA-only fallback.
8. **Before the card arrives**, a Program-level test mode runs two helper instances on the one
   R9700. The Engine, CLI and server reject duplicate addresses. The test mode is removed once the
   second card is qualified.

**Expected decode gain, traffic-weighted: about +0.9% (range −0.4% to +2.3%)** against today's
one helper at 5090 Gen5 x16 (§4.5). The gain is concentrated at C3 (+7.5%). C1, 62% of traffic, is
5090-bound and gains about 0.4%. Halving the 5090 link costs about 0.2–0.6 ms per round at C3–C12,
and that cost eats most of the split-class gain. Prefill gains +5–10% at 16K–64K on a server with
free flex slots, and more at high KV fill, where the mapped tail reads disappear. Pinned host RAM
drops by about 5 GB. The second card is worth installing mainly for C2–C4 and prefill, and for the
upside stage S8 (§9). It is not a C1 lever.

## 2. Hardware and link facts

| Device | Slot | Link | Shares the link with |
|---|---|---|---|
| RTX 5090 (primary) | CPU x16, bifurcated x8/x8 | Gen5 x8 ≈ Gen4 x16: about 26.8 GB/s pinned copies (the measured Gen4 x16 figure), about 24 GB/s mapped reads (estimate, 0.9 × copy as on Gen5 x16) | nothing |
| R9700 #2, fast helper F | CPU x8 (other half) | Gen5 x8 if it trains at Gen5: about 26 GB/s (unmeasured) | nothing |
| R9700 #1, slow helper S | chipset | Gen4 x4 uplink, about 6.5–7 GB/s | SN850X (52 GB n-gram table), NIC, USB, SATA |

- No NVIDIA↔AMD P2P.
- **R9700↔R9700 P2P (unverified).** F is under a CPU root port; S is behind the chipset, and its
  IOMMU group is the whole chipset (no ACS). Any P2P path between them crosses the CPU root complex
  and the x4 uplink, so it cannot beat the x4 rate. The design does not use it, for three reasons:
  - Decode partials cannot be chained S → F → 5090 without adding a serial hop to the critical path.
  - Record moves between the banks are x4-bound either way.
  - Host staging already exists.

  Stage S0 only records `hipDeviceCanAccessPeer` and a copy probe if it reports true.
- The 5090's drop to x8 doubles the cost of every remaining host→5090 byte:
  - mapped tail reads (gone with two helpers);
  - mirror refill H2D (2 MB, background, about 80 µs instead of 40);
  - KV RAM/SSD tier transfers (suspension and restore of a long continuation take about twice as long);
  - the helper decode and prefill payloads (§4.5).

  **CUDA-only and one-helper modes regress on a bifurcated host.** CUDA-only decode at C ≥ 2 is
  miss-bound (`replay ≈ other + miss_bytes / 53 GB/s`), for example C8 at 1,473 MB per round. At x8
  that term doubles, so C8 CUDA-only roughly halves in speed. One-helper mode loses about 1–2%: tail
  misses cost about 84 µs instead of 42, and responses load at half the bandwidth.
- **Signal integrity.** A bifurcation adapter on the existing Gen5 riser may train at Gen4. S0
  checks the negotiated speed and width and the NVML replay counter under copy stress before any
  other stage runs on the new topology.

## 3. Product and CLI contract

### 3.1 Option

- **CLI and server.** `--expert-helper-pci ADDR` may be repeated. It is accepted at most twice,
  each value a full normalized `domain:bus:device.function`, and duplicates are rejected.
- **Engine value.** `EngineOptions::expert_helper_pcis` is a `std::vector<std::string>` (0–2
  entries). It replaces `std::optional<std::string> expert_helper_pci`, with no alias.
- **Order and roles.** Helper indices follow the command-line order and appear in every log line.
  Roles (F, S) do not depend on order. Each role comes from the device's negotiated link, read from
  `/sys/bus/pci/devices/<addr>/current_link_{speed,width}`, as width × GT/s:
  - The larger product is F. A tie makes the first address F.
  - With a tie, both helpers are equal. The placement is then the same, but S gets no
    compaction preference.
  - An unreadable link file fails startup with context. The rule is deterministic, so a restart
    reproduces the placement.
- **Unchanged.** `--expert-residency`, `--expert-prefill-activation` and the side-table file keep
  their meaning. The side-table token `helper0` becomes `owner` (the helper that executes the route
  under the decode map), and the parity tool's file format changes with it (no alias).
  `MoeMirrorSide::Helper0` becomes `MoeMirrorSide::Owner`.
- **No new options for policy.** The decode-map cost ratio of S (§5.2) is a
  `ProgramOptions::expert_helpers` startup parameter with a parity-tool flag, per decision D12, so
  serving evidence can retune it without a rebuild. It has no CLI or server flag until measured.
- **Validation.** `Package::validate_options` and `targets/registry.cpp` validate the list as
  today. Core resolves each address to a HIP ordinal by `hipDeviceGetPCIBusId` over the visible
  devices, and checks gfx1201, mapped host memory, system atomics and free memory per device.
  - A missing device fails startup. The error lists the visible PCI addresses and names the
    `ROCR_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` cause.
  - No request-level toggle, automatic discovery or HTTP field is added.

### 3.2 AGENTS.md wording (applied with the implementation, not now)

| Current text | Replacement |
|---|---|
| "Flash-Next alone may use one optional startup-selected gfx1201 expert-compute helper" | "Flash-Next alone may use one or two optional startup-selected gfx1201 expert-compute helpers" |
| "Its experimental `--expert-helper-pci` option selects one gfx1201 R9700 in an opt-in HIP-enabled build" | "Its experimental `--expert-helper-pci` option, given once or twice with distinct addresses, selects one or two gfx1201 R9700 helpers in an opt-in HIP-enabled build" |
| "In helper mode each routed record has exactly one durable copy, in a primary fixed slot, a helper bank slot or a startup-pinned host pool" | "In helper mode each routed record has exactly one durable copy, in a primary fixed slot, a slot of one helper's bank or a startup-pinned host pool, which two helpers leave empty; with two helpers the slower-linked helper also holds replicas, clean copies of the faster one's records" |
| "with `--expert-residency adaptive`, same-codec exchanges between these locations" | "... between these locations, and with two helpers moves between the banks and replica changes," |
| "a mirrored route runs on the side that a startup-fixed per-shape-class table selects (the primary by default and always in the Engine); a mirror copies the helper's durable copy" | "a mirrored route runs on the primary or on the helper that the decode execution map names, as a startup-fixed per-shape-class table selects (the primary by default and always in the Engine); a mirror copies a helper-held copy" |
| "The helper returns its FP32 partial rounded to BF16; the primary adds it to the unrounded local partial in FP32 and rounds the result to BF16." | "Each helper returns its FP32 partial rounded to BF16; the primary adds them in a fixed helper order to the unrounded local partial in FP32 and rounds the result to BF16." |
| "sends its helper-owned routes to the R9700 through a two-entry DMA ring (BF16 return)" | "sends its helper routes, as the prefill execution map assigns them, to each helper through that helper's two-entry DMA ring (BF16 return; compacted rows on the slower link)" |
| "Startup streams each record once into the fixed slots, helper bank or mapped tail, copying selected helper records to warm mirrors" | "Startup streams each record once into the fixed slots, a helper bank (and its replica, if any) or the mapped tail, copying selected helper records to warm mirrors" |
| "mirror refills from the helper bank use one pinned record of staging" | "mirror refills from a helper bank use one pinned record of staging per helper" |
| "Helper completion joins settled rounds; failures poison execution without fallback." | "Completion of every helper joins settled rounds; a failure of either poisons execution without fallback." |
| "The workload is one NVIDIA primary, at most that one startup-selected helper" | "The workload is one NVIDIA primary, at most two startup-selected helpers" |

"Not a general ROCm port or multi-GPU Engine" stays. Adaptive residency D8 ("no multi-helper
scheduler") and §17.1's exclusion of H = 2 are superseded; this plan is the multi-helper scheduler,
and it stays inside the Flash-Next Program. Other updates:

- `docs/cli.md`, `docs/serving.md`, `README.md` and `--help`: the repeated flag and its
  environment, the empty host tail, the bifurcated-host caveat for CUDA-only and one-helper modes.
- Expert-helper doc §1, §2, §3, §5, §11.1–11.4 and §12.
- Adaptive-residency §1 D8, §17.1–17.4.
- The plan doc's helper section.

## 4. Placement

### 4.1 Tiers at the user's shape

Production startup line (1M-token KV, 8 lanes, one helper): P = 475 NVFP4 + 5,332 F3 records
(11.96 GB); H = 1,108 + 15,129 (33.27 GB, the bank at its bound); T = 0 + 2,532 (5.06 GB); 5,376
F3 flex slots. All routed records total 50.29 GB.

| Tier | Two helpers, 1M / 8 lanes | 64K-context small KV (P about 24.2 GB) |
|---|---|---|
| P (5090 fixed) | unchanged, about 11.9 GB (the second helper's CUDA panels take about 50 MiB, about 25 fewer F3 records) | unchanged |
| F durable | the hottest 33.25 GB of the complement: every NVFP4 complement record (§19 order) and the hottest F3 | the whole complement, 26.1 GB |
| S durable | the cold remainder, about 5.1 GB (today's T and a few more) | none |
| S replicas | about 28.2 GB: the hottest F records by `count / bytes` (about 14,100 of F's 16,240 records) | the whole complement (26.1 GB) |
| Host tail T | ∅ | ∅ |
| Flex (5090) | mirrors of F3 records of F ∪ S only; no tail | same |

- **Bank budget.** Each bank is measured per device as today: initial free VRAM minus the warm-up
  reserve, capped by the empirical bound (total − 768 MiB). That is about 33.25–33.40 GB on an
  R9700. Two banks hold about 66.5 GB.
- **T is empty at every KV size.** Even P = ∅ (50.29 GB) fits. The `ExpertHostStore` has no chunk,
  the admission mask is empty, `FlexDemand` is zero, and idle-KV eviction is driven only by
  headroom. Mirror lookups pace the frequency halving (`kMoeMirrorPaces`), as full coverage does
  today.
- **Host RAM.** It drops by the 5.06 GB pinned tail. It grows by the second mailbox (decode rings up
  to about 60 MB plus about 81 MiB of prefill ring) and one 2 MB mirror-staging record.

### 4.2 Algorithm (`plan_expert_helper`, generalized; deterministic)

1. P as today: per codec, the top fixed-capacity records by compiled count.
2. **F durable:** the complement in today's bank order (NVFP4-first rule of §19, then descending
   `count / record_bytes`, layer-major ties) until F's budget is full.
3. **S durable:** the rest of the complement. It fails startup only if it exceeds S's budget, which
   two R9700s cannot reach.
4. **S replicas:** F records in the same bank order, while S has budget. Every replica has a
   durable copy on F.
5. **Decode execution map** (§5.2): for every record with copies on both helpers, choose F or S per
   layer by weighted LPT.
6. **Prefill execution map:** replicated routes go to F, and S-only routes go to S.
7. **Bank layout.** Each bank gets per-codec free slots for adaptive moves: NVFP4 free slots equal
   to the other bank's NVFP4 count, plus 8 F3 slots. Only `adaptive` reserves them. The layout is
   fixed before the record pass.

With one helper, steps 3–6 do not exist and the plan is today's, byte for byte. That is the S1
identity gate.

### 4.3 Why asymmetric roles, not an even split

- **Prefill decides it.** A prefill packet carries every token's row, 2,644 B in and 5,120 B out
  (A8). For a 4K sub-chunk that is 1.526 GB per 48 layers on the helper link
  (`prefill-mirror/phase-a.md`). On the x4 link the 1.0 GB D2H alone is about 155 ms per 4K,
  longer than the R9700 grouped Op's 124 ms.
  - An even ownership split leaves S's link time unchanged, because nearly every token keeps an S
    route. Each layer's S round trip then stays at about 6.3 ms against today's 7.6 ms.
  - With S-only routes limited to cold records, few tokens touch S. Compaction then cuts its rows
    to about 10–30%.
- **Decode wants an even split of compute.** That is what the replicas allow: the decode map can
  balance freely because about 97–99% of F's decode lookups have a replica on S.
- **Rejected alternatives.**
  - Even static split by count (snake or LPT over owners), no replicas: worse prefill, as above.
  - Layer-interleaved ownership (each layer on one helper): no intra-layer parallelism, so no
    latency gain at C2–C4.
  - Replicating P on the helpers: adds nothing at C2–C4. At the 5090-bound classes it is S8's
    question.

### 4.4 Mirrors

- **Domain.** The mirror domain is the F3 records of F ∪ S. With T = ∅ every flex slot can hold a
  mirror, and weights and rules are unchanged (§11.4).
- **Readback.** A refill reads back from F whenever F holds a copy, over Gen5 x8 (about 0.08 ms per
  record). It reads from S only for S-only records (x4, about 0.3 ms).
- **Staging.** Each helper has its own staging record and D2H stream. Globally there is still one
  unpublished refill at a time.
- **Side table.** `Primary` (default) or `Owner`. `Owner` sends a mirrored route to the helper the
  decode map names. The Engine runs the default table.

### 4.5 Expected wait reduction and gains per C (decode)

**Method.** Each production class has its round time and its 5090 wait. Terms per class:

- **Helper-path gain.** The R9700 Op part of the serial round trip (busy less about 30 µs per layer
  of import and handoff) halves. The resulting saving is capped at the 5090 wait above the poll
  floor, because the wait cannot fall below the floor.
- **Tail removal.** Tail misses per round × 42 µs. It counts fully where the 5090 is critical
  (every class).
- **Response cost.** Helper response bytes are `helper tokens × 5,120` per round. About 1.9× more
  of them arrive (about 90% of compact tokens touch both helpers at about 4.5 helper routes per
  token), at about 24 GB/s instead of 48. Today's load time is assumed bandwidth-bound. That
  overstates the cost where loads are latency-bound, so the ranges cover it.
- **Request cost.** The shared activation region (§5.1) is written once, at half the bandwidth.
- **Excluded from the mid case:** K-table retuning, side-table changes, and S8.

| Class (production) | Round ms | 5090 wait now → two helpers (ms) | Helper path | Tail | Responses | Requests | Net mid (range) |
|---|---:|---|---:|---:|---:|---:|---|
| C1 K5 | 10.5–10.7 | 0.31–0.60 → unchanged (floor) | 0 | +0.11 | −0.05 | −0.02 | **+0.4%** (−0.5 to +1.5) |
| C2 K5 | 12.9–13.5 | 0.34–1.12 → 0.3–0.7 | +0.20 | +0.18 | −0.09 | −0.04 | **+1.9%** (−0.3 to +4) |
| C3 K5 | 16.2–17.5 | 2.13–2.59 → 0.7–1.1 | +1.30 | +0.26 | −0.22 | −0.08 | **+7.5%** (+5 to +9.5) |
| C4 K3 (head row) | 14.4 | 0.83 → about 0.7 | +0.15 | +0.20 | −0.18 | −0.07 | **+0.7%** (−0.5 to +3) |
| C8 K3 split | 23.3 | 1.18 → about 0.7 | +0.50 | +0.21 | −0.39 | −0.14 | **+0.8%** (−1.2 to +2.5) |
| C12 K2 split | 25.0 | 0.99 → about 0.6 | +0.40 | +0.20 | −0.44 | −0.15 | **0%** (−1.5 to +2) |

Notes on the table:

- The C3 cap binds. The Op-halving saving (about 2.6 ms per round at 0.6–0.9 conversion) exceeds
  the 1.45–1.9 ms of wait above the floor, which inv-layer found uniform over layers.
- C4's upper end assumes the adaptive table returns to K5 once K5 rounds get cheaper. C4 K5 has
  about 1.3 ms of wait above the floor, and K3 beat K5 by only 2.4–8.0% with one helper.

Traffic-weighted (C1 62% → C1 K5; C2–C4 22% at 56/17/27 → C2/C3/C4; C5–C10 12% → C8 K3;
C11–C12 4% → C12 K2):

| | C1 | C2–C4 | C5–C10 | C11–C12 | Weighted |
|---|---:|---:|---:|---:|---:|
| mid | +0.4% | +2.5% | +0.8% | 0% | **+0.9%** |
| low | −0.5% | +0.6% | −1.2% | −1.5% | **−0.4%** |
| high | +1.5% | +4.7% | +2.5% | +2.0% | **+2.3%** |

Against one helper on the same bifurcated host, two helpers gain about 0.5–1.5 points more, because
that counterfactual pays doubled tail misses and the same halved response bandwidth.

- **Falsifier.** C3 serving does not improve by at least 4%, or C1 regresses by more than 0.5%.
- **Upside not in the table: S8.** It shifts 5090 work to the helpers in split classes, where both
  helpers then idle about 14 ms per round. The bound is about 0–4% at C5–C12, but the one-helper
  stage-4a A/B lost 1.8% at C8 with the same kind of shift, so it is measured, not assumed.

## 5. Decode and verification

### 5.1 Wire

- **Per helper.** Each helper has its own `ExpertMailbox` allocation: 48 primary slots, the split
  ring when pipelining applies, header lines, cancellation and failure lines, and the prefill ring.
  Each has its own sequence space, the same wire version 4 publication word, its own HIP graphs on
  its own device stream, and its own 5 s layer and 30 s round deadlines. The single-writer rule of
  every word is unchanged.
- **Shared request activations (two helpers only; wire version 5).**
  - The partition compacts the union of tokens with any helper route, U rows, into one activation
    region in F's request slot. That region is registered with both HIP devices.
  - Each helper's slot carries its own publication word, its route planes over its own compact
    list, and a U16 index list into the union rows.
  - S's import reads its rows through the index list, so it moves no rows it does not use.
  - Slot reuse needs both helpers joined, which round completion already requires.
  - This halves 5090 request egress at x8. About 3 µs per layer at C3 and 0.28 ms per round at C8
    is the measured-rate estimate.
  - With one helper the layout is today's v4: no index list, and the import takes the direct path.
- **Request DMA (packets of 48 columns or more).** Per helper, unchanged: each DMA reads all of the
  union rows from the shared region.
- **Responses.** Per helper, unchanged, BF16 rows in that helper's compact order.

### 5.2 Partition, execution maps and join

- **Device inputs.** The partition reads three device inputs, uploaded at placement and rewritten
  by adaptive commits:
  - the local bitset (P ∪ T ∪ resident-mirror logic, as today);
  - a **decode-executor bitset** (1 = S) for non-local routes;
  - in prefill, a **prefill-executor bitset**.

  Per helper it writes a compact token map, a route plane (sentinel id −1, weight 0 for other
  routes) and N_h. It also writes the union rows, U and the union map.
- **5090 kernels.**
  - `publish` writes both helpers' packets in one kernel: CTA groups per helper, each group with its
    own fences and release.
  - `acquire` polls both response words in one kernel: CTA groups per helper, each group's leader
    bounded and recording its own helper's failures.
  - `hyper_connection_inject_joined` adds both partials.

  No CUDA graph node is added per layer, because at C1 a node per layer costs about
  0.1–0.15 ms per round.
- **SKIP.** It is per helper. A helper with N_h = 0 gets a SKIP word, and the join skips its add.
  With both at SKIP, the join casts the local partial as today.
- **Join arithmetic.** `BF16((local_fp32 + float(h_F)) + float(h_S))`, fixed association by role,
  rounded once. A helper absent from a token contributes no add (not +0, so a −0 local stays −0).
- **Decode map.** For each layer, replicated records go to the card with the lower accumulated
  `count × cost_h`, in descending count (LPT). The cost is 1 for F and `cost_ratio_S` for S. Its
  default is 1.15, derived from about 23 µs against 6 µs of per-layer link time at C3 against about
  110 µs of Op time, and S7 retunes it from per-helper round timing. Records with one helper copy
  are not choices. The map is a pure function of the compiled profile and the placement.

### 5.3 Round scheduler and lane-split pipelining

- **Begin and finish.** `begin_round` launches each helper's pre-instantiated HIP graph of the
  round's shape on its own device before CUDA graph A. One host watchdog arms for both helpers. The
  round completes when every packet of both helpers is published. `finish` joins each HIP stream and
  then the CUDA stream.
- **Cancellation and teardown** drain both helpers. There is no cross-helper HIP dependency: a
  failed S does not stall F's graph, because F waits only on 5090 requests.
- **Split rounds** (§12, rule `rows ≥ 5`, `W ≥ 3`, `T ≤ 48`):
  - Each half publishes to both helpers. Each helper has a split ring and a 96-program graph per
    shape (T, F).
  - Admission, commit and counters stay once per layer.
  - The rule is kept as is for S4. The reason for splitting (helper idle during the 5090's mixer
    chain) holds per card, but the thresholds move once each card's busy time halves. S7 retunes
    them with fixed-work `lanes-time` (two alternating pairs at C4–C7 K3).
- **Graph and HIP memory.** Every supported shape is instantiated per helper at startup. The reserve
  warm-up runs per device. Startup time grows by the second set of HIP graph instantiations, run in
  parallel with the first set.
- **DFlash tables.** S4–S6 keep the one-helper rows (`SpeculativePlacement::ExpertHelper`). A
  two-helper row set is derived in S7 from serving telemetry (`analyze_speculation_log.py`), not
  from a fixed-arm sweep. The sweep costs several GPU hours, and the analyzer already ranks arms on
  measured batch costs.

## 6. Prefill

- **Rings and maps.** Each helper has its own two-entry ring. A sub-chunk publishes one request per
  helper whose prefill map has routes in that layer. The deferred join adds the partials of
  sub-chunk s after the mixer and routing of s + 1, as today. It needs two 5090 landing entries per
  helper (about +45 MiB).
- **Compaction (new, per helper, startup-fixed).** A helper whose expected prefill row share is
  below 50% gets compacted packets:
  - The expected share is computed at placement from counts, as `1 − Π(1 − p_r)` per token; it is
    about 10–30% for S's cold set.
  - The packet sends only rows with at least one route on that helper, with a row count and a U16
    row map. The join treats an absent row as no add.
  - Fixed-size DMA then moves `rows × bytes` per packet, and the ring's buffers stay at T capacity.
  - One-helper mode at today's placement has a 93% row share, so it is uncompacted, today's wire.
  - Phase A's rejection concerned compaction for one helper (7.5% of rows saved). Two helpers make
    it a different regime.
- **Expected effect** (A8, 4K sub-chunks):
  - F's per-layer sub-chunk round trip is about 0.4 ms in, 2.5 ms Op and 0.8 ms out, about 3.7 ms
    against today's 7.6 ms on x4.
  - S's is about 1 ms (compacted, about 2% of routes).
  - The exposed last-sub-chunk wait (17.5% of a 16K prefill on the current ring) roughly halves:
    **+5–10% at 16K–64K with free flex** (8.2–8.6K → about 9.0–9.4K tok/s).
  - At high KV fill, the 5090 today reads non-resident F3 tail records through mapped memory in
    every sub-chunk: up to about 53 records per layer, about 2.2 ms per layer per 4K at 48 GB/s.
    Two helpers remove that. The bound is about 20%, unmeasured.
- **5090 x8 in prefill.**
  - About 23 MB in and 13 MB out per layer and sub-chunk, against at least 3.7 ms of compute: at
    most about 6 GB/s of about 26. It is not binding.
  - The KV tier copy stream shares that link.
  - Helper-mode prefill has no windows and no tail, so it pays nothing else.
  - The CUDA-only prefill windows halve in bandwidth (§2).

## 7. Adaptive residency with three devices (`--expert-residency adaptive`)

- **Locations.** Per codec: P, F, S, RAM (slack only: `K_c` = 8 slots, no records) and S-replica
  slots. Invariant (C′) holds: one durable location per record. Replicas, like mirrors and tail
  copies, are clean and disposable, because record bytes are immutable.
- **Edges.**
  - Each helper has today's `H → RAM` and `RAM → H` edges on its own link queue: **x4** for S,
    **x8** for F.
  - An `F ↔ S` move is `H_a → RAM` slack (commit, durable in RAM) and then `RAM → H_b` (commit). It
    reuses the qualified edges and fences of §17.3. `x4_in_flight` counts it while it touches S.
  - Adding a replica is `F → RAM` staging (a non-durable slot, as the P ↔ H staging slot is) and
    then `staging → S` replica slot. Its commit writes S's bank-table entry and, if the decode map
    changes, the executor bit.
  - Dropping a replica clears S's entry and the executor bit (to F) at a settled boundary. The slot
    is freed after the next HIP join.
- **Targets** (λ as in §17.4, the same decay, prior and epoch):
  - per codec, the top `P_c` records go to P, the next `|F_c|` to F durable, and the rest to S
    durable;
  - replicas: the hottest F records, up to S's replica capacity;
  - the decode map is recomputed per epoch from λ by the LPT of §5.2.
- **Exchanges.**
  - P ↔ F and P ↔ S: §17.3 with the owning helper's queue.
  - F ↔ S durable swaps, for a promotion into F's hot set: two moves through RAM slack.
  - Replica add and drop.
  - Map changes: no copy, only a commit.
- **Gates.**
  - **P ↔ H.** The busy-sum criticality gate never opens in production (2,935 of 2,936 epochs
    closed; inv-layer). C3/C4 waits are serial latency, not throughput. With two helpers it is
    replaced by a **wait gate**: open while the epoch's `Σ_l max(0, cuda_wait[l] − 25 µs)` exceeds
    `criticality_margin` (5%) of its replay, from `RoundSides`. One-helper mode keeps today's gate
    unchanged.
  - **F ↔ S, replicas and the map.** Ungated. They are rate-limited by the x4 queue (one in
    flight). A map change is applied only when it moves a layer's predicted max-card load by more
    than 10% (hysteresis), so the map cannot oscillate on noise.
  - **No reverse policy** (demoting P records to the helpers when the 5090 is critical) is planned.
    That is S8's question.
- **Numerics.** Outputs remain a pure function of inputs, residency snapshot, maps and the side
  table. Graph and eager execution stay bit-identical from the same state.

## 8. Failures, startup, visibility and container

- **Failures.**
  - Each helper latches its own first fatal record: helper index, sequence, layer and side.
  - The 5090's acquire classifies each helper's word independently. A Failed or mismatched word of
    either helper poisons the round.
  - The host watchdog writes the abort lines of both mailboxes when either helper's deadline
    expires or a runtime fault is observed.
  - The Engine is poisoned and outstanding requests fail with a typed error naming the helper.
  - Recovery from host-requested cancellation follows §5 per helper, and requires both helpers
    clean.
  - There is no fallback to one helper or to CUDA.
- **Startup order.** Unchanged, per helper:
  - Construct each helper's CUDA link before capture. After capture, place, measure each device's
    reserve, and allocate both banks.
  - The record pass dispatches each record to P, F, S, an S replica and warm mirrors from the same
    read slot.
  - The read-slot block (192 MiB) is registered with both HIP devices. This is portable
    registration, and it is a hardware-only check (S6).
  - A slot is reused only after the CUDA event and the HIP fences of every helper the chunk used.
  - Upload checksums run per helper, as does the nonce exchange, which covers a split round per
    helper.
  - **Timing.** F receives about 33 GB over x8 (about 1.3 s). S receives about 33 GB over x4
    (about 5.1 s, concurrent with F). The 50.2 GB disk read (about 8.5 s) still bounds the pass.
    S's upload shares the chipset uplink with the n-gram resident scan, as today.
- **Visibility.**
  - `ROCR_VISIBLE_DEVICES=GPU-<uuid #1>,GPU-<uuid #2>` and `HIP_VISIBLE_DEVICES=0,1`. ROCR's list
    keeps the iGPU hidden.
  - HIP ordinals do not determine roles: core maps PCI addresses to ordinals and rejects an address
    that is not visible.
  - HIP resource owners already bind their creation device, so two devices need no new RAII.
- **Container.** `scripts/dev-setup-dual-gpu.sh`:
  - `NINFER_DUAL_HELPER_ROCM_UUID` becomes `NINFER_DUAL_HELPER_ROCM_UUIDS`, comma-separated, one or
    two entries, validated as `GPU-[0-9a-f]+`. There is no alias.
  - The script sets `ROCR_VISIBLE_DEVICES` to the list and `HIP_VISIBLE_DEVICES` to `0..n-1`.
  - `--device /dev/dri` already passes both render nodes, and `/dev/kfd` is shared.
  - The existing container must be recreated, and the CUDA-only setup is untouched.
  - The user's serve launcher and compose file are outside the repository and need the same change.
- **Memory reporting.** `ProgramMemory` has one optional helper summary per helper (index, role,
  PCI, link, bank durable/replica/free bytes, reserve). The `expert-helper tiers` line gains
  `F=`, `S=` and `replica=` fields.

## 9. Stages and gates

The rule for every stage (D10 and the stage-gate memory): correctness only. A cheap overhead check
runs where one-helper or helper-off paths change. Speed is judged on the finished feature in real
serving. Each GPU step stays under 1–2 h, and the R9700 lock covers both cards (§10, question 2).

| Stage | Deliverable | Gate | Needs card 2 |
|---|---|---|---|
| **S0** Hardware bring-up (user and agent) | Install, then record negotiated links (`lspci -vv`, sysfs) for the 5090, F and S. Run 120 s of alternating 1 GiB copies per card, concurrently, with NVML replay counter 0. Measure pinned H2D/D2H and mapped-read RTT per card, `rocminfo` UUIDs, and `hipDeviceCanAccessPeer` (and a copy probe if true). | Links as expected (5090 Gen5 x8, F Gen5 x8); 0 replays; numbers recorded in the plan. If F trains at Gen4, stop and decide with the user. | yes |
| **S1** Options and placement (CPU) | Repeated flag, Engine vector, validation, roles from sysfs; `plan_expert_helper` for one or two helpers (F, S, replicas, both maps, bank free slots); side token `owner`. | CPU placement oracle: exact masks and bytes per tier and codec at 64K, 1M/8 lanes and maximum KV; T = ∅; one helper byte-identical to the base plan; parser and options tests (valid, duplicate, three addresses, malformed, OFF build); fast units, clang-tidy. | no |
| **S2** Multi-instance helper core | `ExpertHelper` per device in a fixed two-entry set owned by `Program`. Per-helper mailbox, bank, streams, graphs and staging; one watchdog; registration of shared regions with every device. Program-level duplicate-device test mode (parity tool and tests only; the device's bank bound is divided between instances). | Mailbox suite and word-atomicity fuzz per instance on one R9700; nonce exchange both; failure injection on either instance poisons the round and drains both; teardown; one-helper `lanes-check` bit identity against a base binary. Never racecheck cross-device tests. | no (two instances on one card) |
| **S3** Ops | Partition with executor bitsets, union rows and per-helper lists; combined publish and acquire; two-partial decode join; prefill routes per helper, compacted prefill packets, two-partial prefill join; HIP import through index lists (wire v5). | FP64 oracle restrictions per helper and for the join at real shapes (T = 1, 4, 20, 48, 96; prefill 49–4,096), all-local, all-F, all-S and mixed; compaction exactness (absent row = no add); one-helper dispatch bit identity; memcheck and racecheck of the CUDA Ops in CUDA-only tests; HIP import oracle. | no |
| **S4** Forward and scheduler | Decode, verify, split and prefill rounds with two helpers; begin, finish and cancel; graph seams; memory report. | On two instances: graph/eager exactness; `pipeline-check`; teacher-forced decode panel (two helpers, one helper and CUDA-only against the study reference, within the route floor, criterion frozen before the run); prefill-mode panel; state and tier exactness; Engine real suite `--with-helper` with two instances; short needle suite; one-helper fixed-work overhead check (C1 K5, C8 K3; within ±0.3%). | no |
| **S5** Mirrors and adaptive residency | Mirror domain over F ∪ S with per-helper readback; side `Owner`; directory locations F, S, replicas; new exchanges; wait gate; per-link queues; map updates. | Simulated-device executor tests (test 2 pattern); CPU replay of `movement_replay.py` with two helpers; on two instances, the RM correctness plan (§17.6) extended to F ↔ S and replicas; `adaptive` with one helper unchanged. | no |
| **S6** Real two-card qualification | Rerun the S2–S5 GPU gates that depend on hardware: portable registration across two devices, visibility and the startup error, link roles, the nonce exchange, the mailbox fuzz beside x4 and x8 copy loops, Engine suite, needle battery 8K–260K. Then serve the finished feature with real traffic, two helpers against one helper on the same bifurcated host, alternating blocks, `round-timing` and route-profile telemetry. | Correctness gates pass. The speed verdict uses the serving telemetry against the falsifier of §4.5. | yes |
| **S7** Retune and close | Fixed `cost_ratio_S` from per-helper round timing; split-rule thresholds (one `lanes-time` pass at C4–C7); two-helper DFlash rows from the speculation log; remove the duplicate-device test mode; move stable content into the active documents and AGENTS.md; delete this plan. | Each retune is a paired serving or fixed-work A/B within the time budget. Doc review and `git diff --check`. | yes |
| **S8** (triggered) Use the 5090-bound slack | Only if S6 shows both helpers idle by more than 5 ms per round in split classes and C5–C12 traffic grows: per-class `Owner` side for mirrors in split classes, then P replicas in remaining helper VRAM, if any, with a per-class executor choice. | Fixed-work A/B at C8 K3 and C12 K2 before serving; stop if either loses. | yes |

- **Testing before card 2.** S1–S5 complete on the current host. Two instances on the one R9700,
  each with half the bank bound (about 16.7 GB), give real Ops, real wire, real failure isolation
  and real exchanges.
  - At 64K, complement 26.1 GB, F (instance 0) holds 16.7 GB durable, and S (instance 1) holds
    9.4 GB durable and 7.3 GB of replicas.
  - At 1M the complement (38.3 GB) exceeds 33.4 GB, so T is not empty. That exercises the
    two-helper tail path, which real hardware never reaches, but the T code stays for one helper.
  - Role assignment uses a parity override in this mode, since both instances report the same link.
- **Not testable before card 2:** registration of one host range for two devices; true link
  asymmetry and chipset contention; concurrent upload rates; P2P; power and thermals; the bifurcated
  5090.

## 10. Risks and open questions for the user

Risks:

- **The decode gain is small where traffic is.** C1 is 5090-bound (busy 10.1 of 10.7 ms). Its
  weighted share means +0.9% overall, mid case. The investment pays mainly at C2–C4, in prefill, in
  the −5 GB of pinned host RAM, and in removing the KV-size/tail trade-off.
- **The halved 5090 link** costs about 0.2–0.6 ms per round at C3–C12 through helper payloads, and
  regresses CUDA-only decode at C ≥ 2 by up to about 2× (miss-bound), plus long-context tier
  transfers. It applies even if card 2 is later removed, unless the slot is restored to x16.
- **Bifurcation on the Gen5 riser** may train at Gen4 or log replays (S0 stop rule).
- **Two HIP devices in one CUDA process.** Portable registration of CUDA-pinned memory on two
  devices, two MES queues, and an amdgpu reset on one card (seen on 11-19 after a cross-device
  racecheck) may wedge both cards. Recovery needs root or a reboot.
- **Response load model.** The ×1.9 bytes at 24 GB/s may be latency-bound rather than
  bandwidth-bound: better than modelled at C1–C4, possibly worse at C12.
- **Placement-dependent numerics grow.** A route's partial now depends on the decode map as well as
  on mirrors. This is the same class, with one more BF16 export rounding.

Questions:

1. Accept the bifurcated-host regressions of CUDA-only and one-helper modes (§2)? Or keep x16 and
   put R9700 #2 elsewhere (no CPU lanes are left, so it would sit behind the chipset as well, which
   removes most of the prefill gain)?
2. Lock protocol: does one R9700 lock cover both cards, or does card #2 get its own lock? The AMD
   port sessions share #1 today; serving needs both cards exclusively.
3. Raise the KV capacity beyond 1M? T stays empty at every size. A larger KV shrinks P, which moves
   work onto the helpers, so their criticality rises again.
4. Keep the duplicate-device test mode after S6, for regression runs while one card is busy, or
   remove it as planned?
5. Accept two BF16 export roundings (one per helper) as the decode numerical profile, judged by the
   route-floor panel as today?
6. Derive the two-helper DFlash table from serving telemetry (planned) or fund a fixed-arm sweep?
7. Is R9700 #2 also meant for AMD-port work between serving sessions? If so, a serving start must
   take both cards, and the helper cannot start while #2 is busy.
