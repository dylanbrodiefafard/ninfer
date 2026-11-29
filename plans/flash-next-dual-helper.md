# Flash-Next: a second R9700 expert helper

Design for branch `flash-next-dual-helper`, from `qwen3.8-flash-next` `da9536d67`. It is a
temporary plan. When step 1 merges, its stable content moves into
`docs/maintainer/qwen3.8-flash-next-expert-helper.md`,
`docs/maintainer/qwen3.8-flash-next-adaptive-residency.md`, `docs/maintainer/qwen3.8-flash-next-plan.md`
and `AGENTS.md`, and this file shrinks to step 2; it is removed when step 2 closes or is declined.
Nothing here is built. No GPU was used to write it.

Inputs:

- the helper and adaptive-residency documents;
- production `round-timing` lines, one log per class (§9.1): `out/sol/serve/serve-2026-11-27b.log`
  for C1–C3, C8 and C12; `out/sol/k2k3-c234/c4-3-r{1,2}/server.log` for the C4 K3 head row;
- `out/sol/inv-r9700/README.md` (helper wait per class), `out/sol/inv-layer/README.md` (poll floor
  of 15 µs per layer, per-layer imbalance), `out/sol/gpu-train/prefill-mirror/phase-a.md` (prefill
  wire and grouped-Op costs);
- the read-only PCIe topology of this host (`lspci`, sysfs);
- the correctness and alternatives reviews in `out/sol/dual-helper/` (resolved in §13).

Real-traffic decode time share: C1 62%, C2–C4 22% (inside: C2 56%, C3 17%, C4 27%), C5–C10 12%,
C11–C12 4%.

## 1. Summary of decisions

1. **Contract.** `--expert-helper-pci` may be given once or twice with distinct addresses; at most
   two gfx1201 helpers. One address keeps today's behaviour bit for bit (§3.4 lists the gates).
2. **The 5090 stays at Gen5 x16.** No slot is bifurcated. The second R9700 sits either behind the
   chipset beside R9700 #1 (layout C) or on the CPU M.2 root port `00:01.2` through a riser
   (layout M). The user chooses; the design works for both and for two helpers sharing the chipset
   uplink.
3. **Roles from an explicit, validated rule.** The **hot** helper holds the hottest records; the
   **cold** helper holds the rest. The rule ranks the minimum link capacity along each helper's
   path to its root port (maximum speed × trained width) and takes the first address on a tie.
   `--expert-helper-roles ordered` pins the first address as hot and is validated against the
   topology. Roles are resolved from sysfs alone, before any helper is constructed. One helper
   skips all of it.
4. **Step 1: durable copies only.** The hot helper holds today's bank; the cold helper holds today's
   host tail and every other record the hot bank cannot hold. No replicas, no decode execution
   map, no shared request region: each helper has its own mailbox and request copies (wire v4 per
   helper). The host tail is empty.
5. **The cold helper moves only device-counted bytes.** Its decode import uses the mapped route at
   every packet width, and its prefill packets carry only the rows that have a cold route, moved by
   kernels that read the count from the published header. No host-sized copy touches its link.
6. **Join.** `BF16((local_fp32 + float(h_hot)) + float(h_cold))` in that fixed order. Each helper
   rounds its own FP32 partial to BF16 once; an absent partial is not added.
7. **Failures.** Either helper's failure poisons the Engine. There is no degraded one-helper or
   CUDA-only fallback. Shared host ranges belong to a helper set that outlives both helpers.
8. **Step 2 is conditional.** Replicas of hot records on the cold helper and a per-shape-class
   decode map start only if step-1 serving shows C2–C4 5090 wait above the poll floor large enough
   to pay for it (gate G2, §11).
9. **Before the card arrives**, a Program-level test mode runs two helper instances on the one
   R9700. The Engine, CLI and server reject duplicate addresses.

**Expected decode gain, traffic-weighted, against today's one helper (§9):**

| Layout | Step 1 | Steps 1 + 2 |
|---|---:|---:|
| C: both helpers behind the chipset | +1.0% (+0.1 to +1.2) | +1.3% (−0.1 to +2.0) |
| M at Gen4 x4 (riser trains at Gen4) | +1.1% (+0.2 to +1.2) | +1.7% (+0.4 to +2.1) |
| M at Gen5 x4 | +1.5% (+0.4 to +1.8) | +1.7% (+0.5 to +2.3) |

Step 1 is positive at C1 in the mid case (+0.7–0.8%, all of it from removing tail misses). Its
largest class gain is C8 (+2.4–2.5%) in layouts C and M at Gen4, and C3 (+3.6%) with C8 (+3.1%) in
layout M at Gen5. Step 2 is worth +0.2 to +0.6 points, almost all at C3.
Prefill gains about +5–6% at 16K–64K in layout M at Gen5 (from the faster hot link), nothing in
layout M at Gen4, and −0.3 to −1.2% in layout C. In every layout, prefill at high KV fill gains by
up to about 20% (unmeasured), because the 5090 no longer reads tail records through mapped memory.
Pinned host RAM drops by about 5 GB. No other mode regresses: CUDA-only, one-helper and KV-tier
paths keep the 5090's x16 link.

## 2. Hardware, layouts and link facts

Board MSI PRO X870E-P WIFI, CPU 7950X3D. Read from this host's sysfs:

| Root port | Max | Trained | Today |
|---|---|---|---|
| `00:01.1` | 32 GT/s x16 | 32 GT/s x16 under load (2.5 GT/s idle) | RTX 5090 |
| `00:01.2` | 32 GT/s x4 | 16 GT/s x4 | CPU M.2: Lexar NM790 (a Gen4 drive) |
| `00:02.1` | 32 GT/s x4 | 16 GT/s x4 (the chipset's upstream port `03:00.0` is 16 GT/s max) | chipset uplink: two daisy-chained switches, SN850X (52 GB n-gram table), second NM790, SATA, NIC, Wi-Fi, R9700 #1 |

R9700 #1's path is `00:02.1 → 03:00.0 → 04:08.0 → 0a:00.0 → 0b:08.0 → 11:00.0 → 12:00.0 →
13:00.0`. `11:00.0` and `12:00.0` are the card's own switch; the GPU function `13:00.0` reports
32 GT/s x16, which is its internal link. The chipset bridges report 16 GT/s x4, and `0b:08.0` read
2.5 GT/s at idle while its partner read 16.

| Layout | Hot helper | Cold helper | Helper links | Prefill effect |
|---|---|---|---|---|
| **C** | either R9700 (first address) | the other | both on the one Gen4 x4 uplink, about 6.5–7 GB/s shared with each other and the SN850X | cold rows add 2–10% to the uplink |
| **M** | R9700 on the M.2 riser | R9700 on the chipset | unshared Gen5 x4 (about 13 GB/s, unmeasured) or Gen4 x4 (about 6.5–7 GB/s) if the riser trains at Gen4; cold on the chipset uplink | hot round trip shortens at Gen5 |

- **Layout M moves the Lexar NM790** to a chipset M.2 slot, where its traffic joins the uplink.
  S0a records which filesystems live on it (models, KV SSD tier) and measures a KV-tier restore and
  a model-load read before and after the move.
- No NVIDIA↔AMD P2P. R9700↔R9700 P2P is not used: in layout C it would cross the same uplink, in
  layout M the root complex and the uplink, so it cannot beat host staging. S0b records
  `hipDeviceCanAccessPeer` only.
- **If neither layout is workable** (no riser fit and no free chipset slot), the second card stays
  out of NInfer. Bifurcating the 5090's slot is rejected (§13, alternatives).

## 3. Product and CLI contract

### 3.1 Options

- **CLI and server.** `--expert-helper-pci ADDR` may be repeated. It is accepted at most twice,
  each value a full normalized `domain:bus:device.function`, and duplicates are rejected.
  `--expert-helper-roles auto|ordered` (default `auto`) is accepted only with two addresses.
- **Engine values.** `EngineOptions::expert_helper_pcis` is a `std::vector<std::string>` (0–2
  entries). It replaces `std::optional<std::string> expert_helper_pci`, with no alias.
  `EngineOptions::expert_helper_roles` is `enum class ExpertHelperRoles { Auto, Ordered }`.
- **Unchanged.** `--expert-residency`, `--expert-prefill-activation` and the side-table file keep
  their meaning. The side-table token `helper0` becomes `owner` (the helper that holds the route's
  durable record), and the parity tool's file format changes with it (no alias).
  `MoeMirrorSide::Helper0` becomes `MoeMirrorSide::Owner`.
- **Validation.** `Package::validate_options` and `targets/registry.cpp` validate the list as
  today. Core resolves each address to a HIP ordinal by `hipDeviceGetPCIBusId` over the visible
  devices, and checks gfx1201, mapped host memory, system atomics and free memory per device.
  - A missing device fails startup. The error lists the visible PCI addresses and names the
    `ROCR_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` cause.
  - Two helpers whose placement leaves the cold helper no durable record (a KV size whose
    complement of P fits the hot bank, for example 64K contexts) fail startup: the second card
    would only add SKIP traffic. The message gives the complement and hot-bank sizes and the P
    bound (P must hold less than total − hot budget for the cold helper to receive a record),
    says that a larger `--kv-capacity` shrinks P, notes that the bound moves with the hot card's
    free VRAM, and suggests dropping the second address. `plan_expert_helper_pair` raises it as
    `ExpertColdBankEmpty` (S1). The smallest `--kv-capacity` figure needs the Program's KV-to-P
    mapping and joins the message in S2, where startup first reaches the planner.
  - Until S4, Program construction with two addresses resolves the roles from sysfs (§3.2) and
    then fails with the role line, so the option, the role rule and their errors are live while
    two-helper execution is not.
  - No request-level toggle, automatic discovery or HTTP field is added.

### 3.2 Role rule (two helpers only)

- **Path capacity.** For each helper, walk sysfs from the GPU function up to and including its root
  port (the device whose parent is `pci0000:xx`). For every device on the path read
  `max_link_speed` (GT/s) and `current_link_width`. The path capacity is the minimum over those
  devices of speed × width. Each physical link is reported by both of its ends, both of which are
  on the path, so the minimum is the slowest link's `min(max speed of the two ends) × trained
  width`.
  - Maximum speed is used because `current_link_speed` downtrains at idle (the 5090 and `0b:08.0`
    above). Width does not downtrain at idle.
  - A riser that trains below its maximum speed is not visible to this rule. For layout M that
    does not change the ranking (an unshared Gen4 x4 link still beats the shared uplink), and S0
    records the trained speed under load.
  - On this host: chipset path 16 × 4 = 64; M.2 path 32 × 4 = 128.
  - A missing or unparsable file fails startup with the path and file named.
- **Shared segment.** Two paths that share a device below the host bridge share an upstream link.
  The startup line reports `shared-uplink=yes|no`; adaptive copy budgets use it (§7).
- **`auto`.** The larger path capacity is hot; on a tie the first address is hot (layout C). No
  copy probe runs: a tie means equal links, outputs do not depend on which physical card is hot
  (record sets and join order follow the role), and a probe would allocate before the helpers'
  VRAM samples and read a rate disturbed by the startup disk read on the same uplink.
- **`ordered`.** The first address is hot. Startup fails if its path capacity is below the
  second's, naming both capacities.
- **When.** Roles are resolved from sysfs before any `ExpertHelper` is constructed and before CUDA
  capture (§8.3), because the role selects each helper's captured import route and prefill
  protocol, and the 5090 graphs bind the join order and each helper's panels and publish CTA. The
  role is a constructor argument of `ExpertHelper`.
- The capacities, the shared flag and the roles appear in the startup line and in
  `ProgramMemory`. Helper indices follow the command-line order in every log line.

### 3.3 AGENTS.md wording (applied with step 1, not now)

| Current text | Replacement |
|---|---|
| "Flash-Next alone may use one optional startup-selected gfx1201 expert-compute helper" | "Flash-Next alone may use one or two optional startup-selected gfx1201 expert-compute helpers" |
| "Its experimental `--expert-helper-pci` option selects one gfx1201 R9700 in an opt-in HIP-enabled build" | "Its experimental `--expert-helper-pci` option, given once or twice with distinct addresses, selects one or two gfx1201 R9700 helpers in an opt-in HIP-enabled build; with two, the helper with the larger path link capacity (or the first address under `--expert-helper-roles ordered`) is hot and holds the hottest records" |
| "In helper mode each routed record has exactly one durable copy, in a primary fixed slot, a helper bank slot or a startup-pinned host pool" | "In helper mode each routed record has exactly one durable copy, in a primary fixed slot, a slot of one helper's bank or a startup-pinned host pool, which two helpers leave empty" |
| "with `--expert-residency adaptive`, same-codec exchanges between these locations" | unchanged; the locations include both banks |
| "a mirror copies the helper's durable copy" | "a mirror copies its owning helper's durable copy" |
| "The helper returns its FP32 partial rounded to BF16; the primary adds it to the unrounded local partial in FP32 and rounds the result to BF16." | "Each helper returns its FP32 partial rounded to BF16; the primary adds the hot helper's and then the cold helper's partial, where present, to the unrounded local partial in FP32 and rounds the result to BF16." |
| "sends its helper-owned routes to the R9700 through a two-entry DMA ring (BF16 return)" | "sends its helper-owned routes to their owning helper through that helper's two-entry ring (BF16 return): the hot or only helper by DMA of every row, the cold helper by device-counted transfers of only the rows it serves" |
| "Startup streams each record once into the fixed slots, helper bank or mapped tail" | "Startup streams each record once into the fixed slots, a helper bank or the mapped tail" |
| "The host pool pins the tail, plus a fixed slack registered with HIP when residency is adaptive" | "The host pool pins the tail (empty with two helpers), plus a fixed slack registered with HIP, portable across both helpers, when residency is adaptive" |
| "mirror refills from the helper bank use one pinned record of staging" | "mirror refills from a helper bank use one pinned record of staging per helper" |
| "Helper completion joins settled rounds; failures poison execution without fallback." | "Completion of every helper joins settled rounds; a failure of either poisons execution without fallback." |
| "The workload is one NVIDIA primary, at most that one startup-selected helper" | "The workload is one NVIDIA primary, at most two startup-selected helpers" |

Step 2 adds, if it lands: replicas ("with two helpers the cold helper may also hold replicas, clean
copies of hot records"), and "a mirrored or replicated route runs on the side that startup-fixed
per-shape-class tables select".

"Not a general ROCm port or multi-GPU Engine" stays. Adaptive residency D8 ("no multi-helper
scheduler") and §17.1's exclusion of H = 2 are superseded inside the Flash-Next Program. Other
updates with step 1: `docs/cli.md`, `docs/serving.md`, `README.md` and `--help` (the repeated flag,
`--expert-helper-roles`, the environment, the empty host tail, the startup failure at small KV);
expert-helper doc §1, §2, §3, §5, §11.1–11.4 and §12; adaptive-residency §1 D8 and §17.1–17.4; the
plan doc's helper section.

### 3.4 One-helper identity gates

Every two-helper mechanism is gated on `expert_helper_pcis.size() == 2`, and where it is
role-specific, on the cold role:

- no sysfs read or role logic with one helper, so no new startup failure;
- no device-counted prefill packets and no absent-row no-add outside the cold helper (today's
  prefill adds +0 for rows without a route, which turns −0 into +0, and stays so);
- no change to bank layout, RAM slack or `K_c`;
- today's `HipHostRegistration` per range and today's mirror staging (staging stays per helper with
  two helpers as well);
- no per-link copy budget: one-helper `adaptive` keeps today's x4 queue rule (a budget for one
  helper would be a separate measured change);
- today's import route, carried as the per-mailbox route value `Split48` (§5.1);
- today's kernels with one CTA group, one word and one partial (the join's two-partial form is a
  separate instantiation).

S1 checks placement byte for byte in `static` and `adaptive`; S2 and S4 check outputs bit for bit
(`lanes-check`, graph/eager) against a base binary.

## 4. Step 1 placement

### 4.1 Tiers at the user's shape

Production startup line (1M-token KV, 8 lanes, one helper): P = 475 NVFP4 + 5,332 F3 records
(11.96 GB); H = 1,108 + 15,129 (33.27 GB, the bank at its bound); T = 0 + 2,532 (5.06 GB); 5,376
F3 flex slots. All routed records total 50.29 GB. Record sizes: NVFP4 2,764,800 B, F3 1,996,800 B.

| Tier | Two helpers, 1M / 8 lanes |
|---|---|
| P (5090 fixed) | about 11.9 GB: the second helper's 5090 buffers (partition outputs and panels, about 50 MiB) and the cold helper's one-entry prefill landing (4,096 × 5,120 B ≈ 21 MB, §6) cost about 35 F3 records. S1's oracle reports the exact count. |
| Hot durable | today's H: 1,108 NVFP4 + about 15,118 F3 ≈ 33.25 GB |
| Cold durable | the rest of the complement: about 2,560 F3 ≈ 5.1 GB (today's T and the records P loses) |
| Cold spare | about 28.2 GB, unused in step 1 (step 2 replicas, or a larger KV: question 3) |
| Host tail T | ∅ |
| Flex (5090) | mirrors of F3 records of either bank; no tail copies |

- **Bank budget.** Each bank is measured per device as today: initial free VRAM minus the warm-up
  reserve, capped by the empirical bound (total − 768 MiB), about 33.25–33.40 GB per R9700. Each
  reserve also carries the VRAM cost of every host registration mapped on that device, including
  the other helper's mailbox and the set's ranges (§8.1). The two-instance test mode uses a fixed
  bank budget per instance instead (§8.3).
- **T is empty** whenever the complement fits both banks (about 66.5 GB), which every KV size
  reaches (P = ∅ is 50.29 GB). The `ExpertHostStore` has no tail chunk, the admission mask is empty,
  `FlexDemand` is zero, and idle-KV eviction is driven only by headroom. Mirror lookups pace the
  frequency halving (`kMoeMirrorPaces`), as full coverage does today.
- **Host RAM.** It drops by the 5.06 GB pinned tail. It grows by the second mailbox (decode rings
  up to about 60 MB) and the cold helper's two-entry prefill request and response slots (about
  64 MB at 4,096 rows).

### 4.2 Algorithm (`plan_expert_helper`, generalized; deterministic)

1. P as today: per codec, the top fixed-capacity records by compiled count.
2. **Hot durable:** the complement in today's bank order until the hot budget is full. The order is
   chosen exactly as for one helper: NVFP4-first (§19) while the F3 records it leaves outside the
   hot bank number at most `flex_f3_slots`, otherwise descending `count / record_bytes` over both
   codecs, layer-major ties. With two helpers those records sit on the cold bank, not in mapped
   memory, so the condition no longer protects anything; it is kept so that the hot bank is the
   bank one helper would hold at the same P, which keeps the hot helper's work, its DFlash rows
   and the step-1 A/B baseline unchanged. At 1M/8 lanes the condition holds (about 2,560 F3
   records outside against 5,376 flex slots), so the order is NVFP4-first.
3. **Cold durable:** the rest of the complement, in the same order. Startup fails if it exceeds the
   cold budget (unreachable with two R9700s and no test-mode budget) or if it is empty (§3.1).
4. **Bank layout.** Both banks use today's packed layer-major layout. Adaptive mode adds no bank
   free slots; moves use the RAM slack as today (§7).

With one helper, step 3 does not exist and the plan is today's, byte for byte.

### 4.3 Mirrors

- **Domain.** The F3 records of both banks. With T = ∅ every flex slot can hold a mirror; weights
  and rules are unchanged (§11.4). The tail weight (10 at one request) has no records to apply to.
- **Readback** from the owning helper over its link, into that helper's own `MirrorStaging` (bytes,
  registration, event, copy stream and `Idle/Pending/Draining` state), as today. Globally one
  refill is unpublished at a time. Per-helper staging keeps each helper's drain rule
  (`begin_mirror_readback` refuses while its own abandoned copy drains) and its teardown retention
  (`mirror_staging_settled()`) exactly as they are; a shared buffer would let one helper's
  abandoned D2H land over the other's readback. The cost is one more 2 MB pinned record.
- **Side table.** `Primary` (default, and always in the Engine) or `Owner`.

## 5. Step 1 decode and verification

### 5.1 Wire

- **Per helper.** Each helper has its own `ExpertMailbox`: 48 primary slots, the split ring when
  pipelining applies, header lines, cancellation and failure lines, and the prefill ring. Each has
  its own sequence space, wire version 4 publication word, HIP graphs on its own device stream, and
  5 s layer and 30 s round deadlines. ROCm host registration is process-wide, so each mailbox is
  mapped on both devices and its page-table cost is charged to both reserves (§8.1); only its own
  helper reads it. The single-writer rule of every word, the request `copy_guard` and the import
  seal are today's, per helper: no region is read by two helpers.
- **Requests.** The partition writes each helper's compact rows into VRAM panels, and that helper's
  publish CTA copies them into its request slot. The 5090 request egress grows by the cold
  helper's tokens only (about 6–90 rows per round).
- **Import route.** Each mailbox carries its route as an enum in both views,
  `ExpertImportRoute { Split48, Mapped }`, fixed at construction from the role, instead of deriving
  it from `tokens >= 48`. `Split48` is today's route (mapped below 48 columns, prequeued DMA at 48
  or more) and serves the only or hot helper. `Mapped` serves the cold helper at every packet
  width, so a SKIP or sparse packet moves no unused rows and no DMA node exists on the cold link.
  The route-plane static assert at `expert_mailbox.hip:143`, bounded today by
  `kExpertMailboxDmaTokens`, is relaxed to the 96-column bound for `Mapped`. The Op route
  (persistent at T ≤ 48, grouped above) is unchanged on both.
- **Cold polling.** One leader CTA of the cold import polls the request word and the drain lines
  over mapped memory; after its system-scope acquire it sets a VRAM flag that the copy CTAs spin
  on. The cold helper waits through nearly the whole round for about 1–2 rows per layer, and
  `ceil(T/4) + 1` mapped pollers would keep a read-completion stream on the shared uplink in
  layout C. The hot helper keeps today's import. S6 reports uplink busy time with the cold helper
  idle. The flag follows four rules:
  - **Every exit writes it.** The leader writes the flag on every exit path: with the packet's
    count on Work, and with count 0 on SKIP, a failed or mismatched word, cancellation and the
    layer deadline. Copy CTAs then never spin past a leader that stopped.
  - **Value.** The flag carries the round sequence and layer with the count, so a copy CTA waits for
    its own packet's value and a captured graph needs no reset between replays.
  - **Ordering.** A copy CTA acquires the flag at agent scope, then issues a system-scope acquire
    fence before its mapped payload loads, as each CTA's own fence does today
    (`expert_mailbox.hip:292`).
  - **Residency.** The cold import grid is at most 25 CTAs, one resident wave, so the cross-CTA spin
    cannot starve the leader, also in the two-instance mode where the hot instance's Ops share the
    device. Each copy CTA strides over its share of the `count` rows.
- **Wire version.** `kExpertWireVersion` becomes 5 for both helpers: the counted prefill header
  (§6) allows `compact_tokens < tokens`, which a v4 import rejects (`expert_mailbox.hip:408-413`).
  One-helper words are otherwise unchanged; the identity gates concern outputs, which the version
  value does not affect.
- **Responses.** Per helper, today's BF16 rows in that helper's compact order.

### 5.2 Partition, publish, acquire and join

- **Partition.** The local bitset (P ∪ resident mirrors) as today; non-local routes go to their
  owner, read from a per-record owner bitset (1 = cold) uploaded at placement and rewritten by
  adaptive commits. Per helper it writes a compact token map, a route plane (sentinel id −1,
  weight 0 for other routes) and N_h.
- **Publish.** One kernel with one CTA per helper. Each CTA writes only its own helper's rows and
  planes, runs `__threadfence_system` and `__syncthreads`, then release-stores its own word,
  exactly today's single-CTA sequence. No CTA reads or orders another CTA's stores.
- **Acquire.** One kernel with one CTA group per helper; each group's leader polls its own word,
  bounded, and records its own helper's failures.
- **SKIP** is per helper. With N_h = 0 the 5090 publishes a SKIP word for that helper and does not
  wait for it. Both at SKIP: the join casts the local partial as today.
- **Join arithmetic.** `hyper_connection_inject_joined` gains a two-partial form:
  `BF16((local_fp32 + float(h_hot)) + float(h_cold))`, each add present only when that helper's
  compact map contains the token (an absent partial is not added, so a −0 local stays −0). It is a
  fully defined FP32 sequence; its oracle is exact, evaluated from the represented inputs.
- **Numerical envelope, per partial.** Each export rounding contributes at most
  2^-9 · |h| per element, so the helper error is bounded by 2^-9 · (|h_hot| + |h_cold|) plus the
  final BF16 rounding of the sum. When the partials cancel, that is not 2^-9 of their sum. The
  helper document states this form, and the route-floor panel criterion is frozen with it before S4.
- No CUDA graph node is added per layer (a node per layer costs about 0.1–0.15 ms per C1 round).

### 5.3 Round coordination

- **Begin** splits into `start_round` and `launch`. Both helpers' `start_round` (sequence, shape and
  watchdog arming) runs before CUDA graph A. The hot helper's HIP graph launches before graph A,
  as today. The cold helper's graph launches after graph A: its first request is published after
  the pre-layer work (about 1.1 ms at C1), so its launch leaves the host critical path.
  - If any `start_round` throws (poisoned, sequence limit) after another succeeded, the started
    helpers are cancelled and drained before graph A launches, and the round fails.
  - If the cold launch fails after graph A, the host writes the cold mailbox's abort lines at once,
    so graph A's cold acquires drain instead of waiting out a 5 s layer deadline, and the round is
    poisoned.
- **Watchdogs.** Each `ExpertMailbox::Impl` keeps its own watchdog (`expert_mailbox.cpp:194-290`),
  bounded per mailbox as today. Only the set's `finish` aborts across mailboxes.
- **Finish** (the set's). Each helper's HIP stream is joined, then the CUDA stream. A runtime fault
  while joining one helper writes the other mailbox's abort lines before its join, so the other
  drains at once instead of waiting out its deadline.
- **Cancellation and teardown** drain both helpers. There is no cross-helper HIP dependency: a failed
  cold helper does not stall the hot graph, which waits only on 5090 requests.
- **Split rounds** (§12, rule `rows ≥ 5`, `W ≥ 3`, `T ≤ 48`): each half publishes to both helpers;
  each helper has a split ring and a 96-program graph per shape. The rule is unchanged: the cold
  helper's few routes do not move the hot helper's busy time.
- **Graphs and HIP memory.** Every supported shape is instantiated per helper at construction,
  which is sequential (§8.3). The reserve warm-up runs per device.
- **DFlash tables.** Step 1 keeps the one-helper rows (`SpeculativePlacement::ExpertHelper`): the
  hot helper's work is unchanged, and the 5090 gains only the tail-miss time.

## 6. Step 1 prefill

- **Hot helper.** Today's ring: two entries, DMA of every row (A8 request, BF16 response), deferred
  join of sub-chunk s after the mixer and routing of s + 1.
- **Cold helper: device-counted packets.** The host cannot size a copy whose row count the 5090
  partition produces (`expert_mailbox.cu:197-222`, `expert_mailbox.hip:547-565`), so the cold
  helper's prefill uses no host-sized copy:
  1. The partition compacts the rows with at least one cold route into the cold helper's mapped
     request slot (A8 codes and row scale), writes the compact token map on the 5090, and publishes
     a header with the row count.
  2. The cold import kernel acquires the header and copies `count` rows through the mapped alias,
     as the decode mapped route does.
  3. The cold grouped Op reads `count` from VRAM; its route plane lists only compact rows. Its
     combine kernel writes `count` BF16 rows into the mapped response slot and release-stores the
     response word.
  4. **Landing (core).** `collect_prefill` of request k runs a core transfer,
     `expert_mailbox_cuda_prefill_acquire_counted`, that acquires the cold word and copies `count`
     rows from the mapped response into a one-entry VRAM landing (at most 4,096 × 5,120 B ≈ 21 MB)
     on the CUDA stream, before `submit_prefill` of k + 2 on that stream, so ring reuse stays
     ordered as today (`expert_helper.h:280-282`). Cold collection is sequential, so one entry
     suffices. The join Op never touches mailbox memory (`hyper_connection.h:103-104`).
  5. **Join (Op).** A three-input `moe_expert_prefill_join(partial, hot_remote, cold_landing,
     cold_map, y)` computes `BF16((local_fp32 + float(hot)) + float(cold[map]))`: the hot add is
     today's full-row add (+0 for rows without a hot route), and the cold add is skipped for rows
     absent from the cold map. This is the documented order of §1 item 6 and §3.3, and its oracle
     is exact.
- **Static request set (L2).** In a prefill round, a helper receives a request in layer l exactly
  when it holds a durable record in layer l in the round's starting residency snapshot (fixed for
  the whole run under `static`). The HIP side enqueues one import per such layer and sub-chunk; a
  count of zero is a valid empty packet. A helper with no record in any layer gets
  `begin_prefill(0)`.
- **Empty layers in the join.** The partition writes the cold map for every layer, all −1 when the
  layer has no cold request, and then no `acquire_counted` runs for it. A layer with no hot request
  uses the join's hot-absent form, `BF16(local_fp32 + float(cold[map]))` (or a plain cast when the
  cold map is also all −1), so no stale landing bytes are added. At the bank bound the hot helper
  holds records in every layer; adaptive movement can empty one.
- **Expected row share.** Cold records carry about 0.2% of decode routes (C1: 6.1 tail lookups of
  2,880 routes per round), so about 2% of token-layers have a cold route. Prefill's share is
  unmeasured; the plan uses 2–10%. S3 measures it from the route census.
- **Fallback.** If S3's check fails (the cold round trip is not shorter than the hot round trip at
  2% and 10% rows; §11), step 1 stops before S4 and the prefill design returns to the user. The alternative there is to keep pinned clean host copies of
  the cold records for prefill only, which forfeits the RAM saving and the high-fill gain.

## 7. Step 1 adaptive residency (`--expert-residency adaptive`)

- **Locations.** Per codec: P, the hot bank, the cold bank, and the RAM slack (`K_c` = 8 slots, no
  records). Invariant (C′) holds: one durable location per record.
- **Exchanges.**
  - **P ↔ hot and P ↔ cold:** today's §17.3 P ↔ H exchange on that helper's link stream.
  - **Hot ↔ cold** (r ∈ cold promoted, v ∈ hot demoted): r cold → staging (a slack slot; r stays
    durable on the cold bank) and v hot → RAM (slack), commit v; r staging → hot into v's slot,
    commit r (frees r's cold slot and the staging); v RAM → cold into r's slot, commit v. Two slack
    slots and three commits, as P ↔ H. The promoted record never serves from mapped RAM; only the
    demoted one does, for one boundary, as v in P ↔ H.
  - **Cross-device sequencing.** The cold D2H into staging and the hot H2D from it run on
    different devices' streams. The host orders them: it polls `bank_copy_done` on the cold helper
    before `begin_bank_copy` on the hot helper, and each `write_bank_entry(after)` waits only on
    its own device's copy event. The read of r's old cold slot and the later copy of v into it are
    FIFO on the cold copy stream.
- **Owner check (device).** Every commit that changes a record's owner rewrites the owner bitset
  and both bank tables. The commit Op extends the §17.3 N1/N5 checks: owner = h ⇒ h's bank entry
  is nonzero and equals the directory's slot, and the other helper's entry is 0. A mismatch sets
  the device error word and fails the Program with `ExpertMoveError`.
- **Targets** (λ as in §17.4, same decay, prior and epoch): per codec, the top `P_c` records go to P,
  the next `|hot_c|` to the hot bank, and the rest to the cold bank. The one-unit deadband applies.
- **P ↔ helper gate.** Today's busy-sum criticality gate, unchanged, for both helpers. No new wait
  gate is part of this plan.
- **Copy budget per link (two helpers only; §3.4).** Every in-flight bulk copy on a helper link
  slows that helper's packets
  (1.9 µs idle against 14.5 µs beside a bulk copy per round trip). Copies are budgeted per link:
  at most one in flight, started only at a boundary whose previous round left that helper idle
  for at least the copy's expected duration (from `RoundSides` R9700 wait), and at most
  `link_copy_budget` bytes per epoch (a `ProgramOptions` parameter, default 64 MB, about 10 ms of
  Gen4 x4 per epoch). With `shared-uplink=yes` both helpers draw on one budget. Each epoch's copy
  time per link is reported for S6.
- **Numerics.** Outputs remain a pure function of inputs, residency snapshot and the side table.
  Graph and eager execution stay bit-identical from the same state.

## 8. Shared ranges, failures, startup, visibility and container

### 8.1 Helper set and shared host ranges

- `ExpertHelperSet`, owned by `Program`, holds the fixed two-entry helper array and the
  registrations of the host ranges that both helpers map: the 192 MiB startup read-slot block and
  the adaptive RAM slack. Mirror staging stays per helper (§4.3).
- **Registration.** With two helpers the set registers each shared range once with
  `hipHostRegisterMapped` (ROCm registration is process-wide and Portable "is always assumed
  true", `hip_runtime_api.h:4853`; a second registration of the same range fails), resolves the
  alias per device with `hipHostGetDevicePointer` under that device, and verifies each alias in
  the nonce exchange. A new RAII owner, `HipSharedHostRegistration`, unregisters once. The RAM
  slack registration moves from `ExpertMovementCudaHip`'s per-helper registration
  (`expert_movement_cuda_hip.cpp:44-62`) to the set.
- **VRAM charge.** A registration costs page tables on every device that maps it. The set makes
  its registrations before either helper's placement measurement, as `place()` does today for the
  upload source, samples each device's free VRAM around each one, and charges each registration's
  measured cost to every helper's reserve (`registration_reserve_bytes`). Each helper's mailbox
  registration is likewise charged to both devices. On ROCm 7.1 the R9700 probe measured 0 bytes
  per registration; the accounting does not rely on that, and S6 measures the per-device cost.
- **Backing memory.** The CUDA-pinned read-slot memory and the `ExpertHostStore` slack chunk are
  owned outside the set and declared in `Program` before it, so they outlive the set; the set is
  declared before `ExpertMovementCudaHip`, which takes the set and drains every helper's bulk
  copies.
- **Destruction order.** Movement owner, then helpers (graphs, streams, mailboxes, banks) after both
  have joined, then the set's registrations, then the backing memory.
- **Failed join or drain.** If any helper's runtime join or any bulk-copy drain fails, every helper's
  storage, every set registration and the backing memory under them (read slots, host-store
  chunks) are retained until process exit, extending the mailbox contract
  (`expert_mailbox.h:60-64,178`) and today's movement retention (`expert_residency.cpp:239-245`)
  from one helper to the set.
- The two-instance test mode on one card uses the same single registration.

### 8.2 Failures

- Each helper latches its own first fatal record: helper index, role, sequence, layer and side.
- The 5090's acquire classifies each helper's word independently. A Failed or mismatched word of
  either helper poisons the round. The Engine is poisoned and outstanding requests fail with a
  typed error naming the helper.
- Recovery from host-requested cancellation follows §5 per helper, and requires both helpers clean.
- There is no fallback to one helper or to CUDA.

### 8.3 Startup

- **Order.**
  1. Validate options and resolve roles from sysfs (§3.2). Nothing is allocated.
  2. Construct the hot helper, then the cold helper, one after the other, each with its role and
     CUDA link. Each takes its `initial` free-VRAM sample, runs its registration probe and
     instantiates its graphs inside its own window; the set samples every device around each
     helper's steps and records them as foreign use on the other helper's device, so neither
     helper's `measured_use_bytes` sees the other's allocations or its probe's
     register/unregister as its own (`expert_helper.cpp:489-500`, `:617-623`).
  3. The set registers the shared ranges (charged to both reserves, §8.1).
  4. CUDA capture.
  5. Place, measure each device's reserve net of foreign use, and allocate the banks.
  Sequential construction costs a few seconds of startup.
- **Two-instance test mode.** Both instances share one device, so free VRAM cannot split the bank:
  each instance gets an explicit fixed bank budget of 14 GB, and the set hands each instance the
  other's measured deltas as foreign use. The 64K complement of 26.1 GB splits into a 14 GB hot
  bank and a 12.1 GB cold bank. S2 starts this mode as one of its gate cases.
- The record pass dispatches each record to P, a bank or warm mirrors from the same read slot. A
  slot is reused only after the CUDA event and the HIP fences of every helper the chunk used.
- Upload checksums and the nonce exchange run per helper (the nonce covers a split round per
  helper and the set's aliases).
- **Timing.** Hot receives about 33 GB, cold about 5 GB. Layout C: about 5.7 s over the shared
  uplink. Layout M at Gen5: about 2.6 s and 0.8 s in parallel. The 50.2 GB disk read (about
  8.5 s) bounds the pass in both. The disk read is upstream traffic and the uploads are
  downstream, so on the chipset uplink they share only switch capacity.

### 8.4 Visibility and container

- `ROCR_VISIBLE_DEVICES=GPU-<uuid #1>,GPU-<uuid #2>` and `HIP_VISIBLE_DEVICES=0,1`. ROCR's list keeps
  the iGPU hidden. HIP ordinals do not determine roles.
- `scripts/dev-setup-dual-gpu.sh`: `NINFER_DUAL_HELPER_ROCM_UUID` becomes
  `NINFER_DUAL_HELPER_ROCM_UUIDS`, comma-separated, one or two entries, validated as
  `GPU-[0-9a-f]+`, with no alias. The script sets both variables. `--device /dev/dri` passes both
  render nodes; `/dev/kfd` is shared; sysfs is readable in the container (S1 checks the role code
  against the container's view). The container must be recreated. The user's serve launcher and
  compose file are outside the repository and need the same change.
- **Memory reporting.** `ProgramMemory` has one helper summary per helper (index, role, PCI, path
  capacity, shared flag, bank durable/free bytes, reserve, foreign and registration charges). The `expert-helper tiers`
  line gains `hot=` and `cold=` fields.

## 9. Expected gains

### 9.1 Decode method and inputs

One source per class: `serve-2026-11-27b.log` for C1, C2, C3, C8 and C12; `k2k3-c234/c4-3-r{1,2}`
for C4 K3 (no production class exists). Poll floor F = 15 µs × 48 = 0.72 ms per round.

| Class | Rounds | Round ms | 5090 wait ms | Tail misses | R9700 link MB | R9700 busy ms | Helper tokens |
|---|--:|--:|--:|--:|--:|--:|--:|
| C1 K5 | 773,903 | 10.771 | 0.636 | 2.40 | 1.87 | 2.30 | 181 |
| C2 K5 | 280,929 | 13.631 | 1.281 | 4.67 | 4.29 | 4.34 | 416 |
| C3 K5 | 222,125 | 17.559 | 2.618 | 6.31 | 7.18 | 6.99 | 696 |
| C4 K3 | 2,197 | 14.44 | 0.83 | 5.18 (0.80) | 6.20 | 5.35 | 601 |
| C8 K3 split | 91,636 | 23.273 | 1.182 | 14.73 | 13.46 | 14.40 | 1,304 |
| C12 K2 split | 80,670 | 25.019 | 0.985 | 2.18 | 14.92 | 15.58 | 1,445 |

C4 K3's tail misses scale production C4 K5 (7.77 at width 6) by 4/6; the synthetic run's 0.80 is the
low case. Terms, each in ms per round, with low/mid/high:

- **Tail removal:** misses × 42 µs (one 2 MB F3 record at 48 GB/s), fully on the 5090's path (half in
  the low case).
- **Cold-helper overhead:** a SKIP word or a small packet per layer (per half in split rounds):
  −0.02 ms per round (−0.05 low, 0 high), doubled for split rounds. The cold import's polling uses
  one mapped leader (§5.1); its read-completion stream is unmeasured and not in the model, and S6
  measures it.
- **Shared uplink (layout C):** the cold helper's packets (at most one row per cold lookup, 10.3 KB
  each) on the shared link at 6.75 GB/s, times the busy-to-round conversion (0.6/0.75/0.9 unsplit,
  0/0.15/0.3 split, from the import A/B in inv-r9700).
- **Hot link (layout M at Gen5):** `link MB × (1/6.75 − 1/13)` ms × the same conversion, capped at
  the wait above the floor.

Step 2 adds, for the classes it enables (C2, C3; §10):

- **Split gain:** half of the halvable Op time (`R9700 busy − 31 µs × 48`; the 31 µs fixed part
  per layer does not halve) × 0.4/0.65/0.8 for imperfect balance, capped at the remaining wait above
  the floor less a residual of 0.4/0.2/0 ms.
- **Bytes on the 5090:** extra rows for tokens that touch both helpers, 0.8/0.7/0.6 × helper
  tokens × (5,120 B at 48 GB/s + 5,200 B at 50 GB/s). Measured routes per helper token are 2.6–3.5,
  so the factor is about 1.6–1.8, not 1.9.
- **Link penalty:** layout C, the extra 0.7 × link MB on the shared uplink × 0.75/0.5/0.25; layout M
  at Gen5, half of the cold helper's slower transfer × 0.9/0.75/0.4; layout M at Gen4, none (two
  separate links of equal rate).

### 9.2 Decode results

Percent of round time against today (one helper on the chipset, 5090 Gen5 x16). Mid (low to high).

| Class | C step 1 | C steps 1+2 | M Gen4 step 1 | M Gen4 1+2 | M Gen5 step 1 | M Gen5 1+2 |
|---|---|---|---|---|---|---|
| C1 K5 | +0.7 (−0.1 to +0.9) | = step 1 | +0.8 (0.0 to +0.9) | = step 1 | +0.8 (0.0 to +0.9) | = step 1 |
| C2 K5 | +1.2 (+0.2 to +1.4) | +1.8 (−1.9 to +4.5) | +1.3 (+0.4 to +1.4) | +3.5 (+1.0 to +5.2) | +3.0 (+1.7 to +3.5) | +2.9 (+0.5 to +4.9) |
| C3 K5 | +1.3 (+0.3 to +1.5) | +8.3 (+2.3 to +10.9) | +1.4 (+0.5 to +1.5) | +10.5 (+6.1 to +11.8) | +3.6 (+2.2 to +4.1) | +9.7 (+6.9 to +11.4) |
| C4 K3 | +1.3 (−0.4 to +1.5) | = step 1 | +1.4 (−0.2 to +1.5) | = step 1 | +2.1 (+0.5 to +2.3) | = step 1 |
| C8 K3 split | +2.4 (+0.8 to +2.7) | = step 1 | +2.5 (+0.9 to +2.7) | = step 1 | +3.1 (+0.9 to +3.9) | = step 1 |
| C12 K2 split | +0.1 (−0.4 to +0.4) | = step 1 | +0.2 (−0.2 to +0.4) | = step 1 | +0.8 (−0.2 to +1.4) | = step 1 |
| **Traffic-weighted** | **+1.0** (+0.1 to +1.2) | **+1.3** (−0.1 to +2.0) | **+1.1** (+0.2 to +1.2) | **+1.7** (+0.4 to +2.1) | **+1.5** (+0.4 to +1.8) | **+1.7** (+0.5 to +2.3) |

Weights: C1 62% → C1 K5; C2–C4 22% at 56/17/27 → C2/C3/C4; C5–C10 12% → C8 K3; C11–C12 4% →
C12 K2.

- Step 2's map is per shape class and enables a class only after a measured win (R4), so a class
  whose step-2 value is negative (C2 low in layout C; C2 mid in layout M at Gen5) keeps step 1.
  The weighted step-2 rows above do not take that selection, so their low ends are conservative.
- C4 K3 sits 0.11 ms above the floor, so step 2 does nothing there. If the adaptive table returns
  C4 to K5 once rounds get cheaper (C4 K5 waits 2.96 ms), C4 joins C3's regime; that is excluded.
- The C12 tail term varies between sessions (4.83 misses per round on 11-27, 2.18 on 11-27b); the
  table uses 27b throughout.
- **Moving R9700 #1 alone to the M.2 riser** (S0a, no code) is the hot-link term by itself:
  about +0.4% weighted at Gen5 (C2 +1.7%, C3 +2.2%, C4 +0.8%, C8 +0.6%, C12 +0.6%), and 0 at Gen4.
- **Excluded:** K-table retuning and side-table changes.
- **Falsifiers (S6).** Step 1: C8 K3 does not improve by at least 1%, or C1 regresses by more than
  0.3%. Step 2 (R4): C3 does not improve by at least 3% over step 1.

### 9.3 Prefill

The hot round trip per layer and 4K sub-chunk includes the 5090's own legs (about 10.8 MB D2H and
21 MB H2D, about 0.6 ms at x16), the helper link legs and the R9700 grouped Op (124 ms per 4K, about
2.6 ms per layer). The last sub-chunk of each 16K super-chunk exposes its full round trip in every
layer (17.5% of a 16K prefill today).

| Layout | Hot round trip (ms per layer and 4K) | Cold effect | Prefill 16K–64K, free flex |
|---|---|---|---|
| Today | 0.6 + 1.6 in + 2.6 + 3.1 out ≈ 7.6–7.9 | — | 8.2–8.6K tok/s |
| C | unchanged | 2–10% of rows on the shared uplink: +0.1–0.5 ms | −0.3 to −1.2% |
| M at Gen4 | unchanged | separate link, cold round trip under 1 ms | 0% |
| M at Gen5 | 0.6 + 0.8 + 2.6 + 1.6 ≈ 5.6 | separate link | +5–6% |

- **High KV fill.** Today the 5090 reads non-resident tail records through mapped memory in every
  sub-chunk, up to about 53 records per layer (about 2.2 ms per layer per 4K at 48 GB/s). Step 1
  removes them in every layout; the cold helper serves those routes on device-counted packets. The
  bound is about 20%, unmeasured.
- **Cold round trip.** At 10% rows (about 410 rows): 1.1 MB in at about 6 GB/s (0.18 ms), the grouped
  Op on about 500 assignments (under 0.2 ms including launch), 2.1 MB out (0.31 ms), and a 0.04 ms
  5090 read: well under 1 ms, never the later partial.

## 10. Step 2: replicas and a per-class decode map (conditional on G2)

- **Placement.** The cold helper's spare VRAM holds **replicas**: clean copies of hot records in
  bank order while budget remains, about 1,108 NVFP4 + 12,575 F3 ≈ 13,700 records (28.2 GB). No
  free-slot reservation beyond `K_c`: a durable move into the cold bank takes a replica's slot after
  dropping it at a settled boundary.
- **Decode map, per shape class.** For each layer, replicated records go to the helper with the lower
  accumulated `count × cost_h`, in descending count (weighted LPT); cost 1 for hot and
  `cost_ratio_cold` for cold (a `ProgramOptions` parameter with a parity-tool flag, default from
  the S0b link rates: 1.15 for M at Gen5, 1.0 for C and M at Gen4). A startup-fixed per-class table
  chooses `hot-only` (step 1 execution) or `balanced` (the map) per class; R4 enables `balanced`
  only where its A/B wins. The partition reads the class's executor bitset, chosen at graph capture.
- **Prefill map.** Replicated routes go to the hot helper; the cold helper's prefill stays its
  durable records.
- **Wire.** Per-helper request copies, unchanged from step 1. The cold helper's packets grow, and its
  import stays on the mapped route (step-2 classes are C2–C4, T ≤ 24). A shared request region is
  not planned. Reconsidering it needs a measured A/B and its preconditions: one CTA that writes the
  union rows and both planes before both releases; one guard word with one seal per reader, the
  publisher writing nothing and recording Cancelled on both failure lines if either reader sealed;
  the region owned by the helper set; an index list loaded in the import's first poll.
- **Invariants (device-checked).**
  - executor bit = cold ⇒ the cold bank entry of that record is a valid replica or durable copy;
  - a replica ⇒ its durable copy is on the hot bank.
- **Adaptive edges.**
  - Replica add: hot → staging (non-durable slack slot) → cold replica slot; its commit writes the
    cold bank-table entry and then, if the map changes, the executor bit.
  - Replica drop: clear the executor bit (to hot) and the cold entry in one commit; free the slot
    after the next cold join.
  - **Every commit that moves a replicated record's durable copy** does, in the same commit, one of
    two things: hot → cold converts the replica into the cold durable copy (no copy; frees the hot
    slot); any other move (hot → P, hot → RAM staging) drops the replica and clears the executor bit,
    freeing the cold slot after the next cold join.
  - The commit Op's device checks (§17.3, N1/N5) extend to the executor bitsets and the cold bank
    entry. Replica churn draws on the cold link's copy budget (§7). The map is recomputed per epoch
    and applied only when it moves a layer's predicted maximum helper load by more than 10%.
- **AGENTS.md** additions as in §3.3.

## 11. Stages and gates

The rule for every stage: correctness only; a cheap overhead check where one-helper or helper-off
paths change; speed judged on the finished feature in real serving. Each GPU step stays under 1–2 h.
Until card 2 is installed only the existing R9700 lock applies; the lock for card 2 is question 2.

| Stage | Deliverable | Gate | Needs |
|---|---|---|---|
| **S0a** Riser probe (layout M only; user and agent; no code) | Move R9700 #1 to `00:01.2` through the riser; relocate the NM790 and record its filesystems. Record the trained link under a copy loop (`lspci -vv` LnkSta), 120 s of 1 GiB copy stress with PCIe advanced error reporting and replay counters, pinned H2D/D2H and mapped-read RTT; KV-tier restore and model-load read before and after the move. One-helper Engine real suite on the new slot; one serving block against the chipset baseline. | Gen5 x4 → layout M at Gen5; Gen4 x4 → layout M at Gen4; errors or no fit → card back on the chipset, layout C. | riser |
| **S0b** Card 2 bring-up | Install. Record each card's path (§3.2), trained links under load, error counters under 120 s of concurrent copies, per-card and concurrent copy rates (layout C shows the sharing), `rocminfo` UUIDs, `hipDeviceCanAccessPeer`. The 5090 still trains at Gen5 x16. | Links as expected; zero errors; numbers recorded here. | card 2 |
| **S1** Options, roles, placement (CPU). **Ready to implement.** | Repeated flag, Engine vector, `--expert-helper-roles`, validation; role rule over sysfs, resolved before helper construction; generalized `plan_expert_helper` (hot bank order of §4.2, fixed test-mode budget); side token `owner`. | Role tests over fake sysfs trees copied from this host (chipset chain above, M.2 chain, both on the chipset, idle-downtrained current speeds, missing file, `ordered` contradiction, tie → first address). Placement oracle: exact masks and bytes per tier and codec at 1M/8 lanes, maximum KV and the 14 GB test-mode budget at 64K; hot bank equal to the one-helper H at the same P; T = ∅; empty-cold failure at 64K with the largest-P and smallest-KV figures; one helper byte-identical in `static` and `adaptive`. Parser tests (valid, duplicate, three addresses, malformed, `ordered` with one address, OFF build). Fast units, clang-tidy. | — |
| **S2** Helper set core. **Ready to implement.** | `ExpertHelperSet` with two helpers: role-carrying construction, sequential construction with foreign-use attribution, shared registrations made before placement and charged to both reserves, alias checks, per-helper mirror staging, `ExpertMovementCudaHip` over the set, declaration order and failed-join retention of storage and backing memory (§8.1, §8.3); coordination rules (§5.3). Two-instance test mode (parity tool and tests only): 14 GB fixed bank budget per instance; qualification-only holds on one instance (held import, delayed publish, held response, in the style of `BulkCopyFault::Hold`). | Two-instance startup passes placement accounting at 64K (both banks allocated, no reserve or free-VRAM-growth throw); mailbox suite and word-atomicity fuzz per instance; nonce exchange both; held cold instance: response after the hot helper's next layer, cold-only deadline expiry, cold import that sees cancellation mid-wait, cold launch failure after graph A; hot seal mid-copy at 48 or more columns; cold import leader failure mid-wait (the copy CTAs exit on the leader's count-0 flag); each poisons the round and drains both; abandoned mirror readback on one helper beside a readback on the other; teardown and retention; one-helper `lanes-check` bit identity against a base binary. Never racecheck cross-device tests. | — |
| **S3** Ops. **Ready to implement.** | Partition with owner bitset and per-helper VRAM panels; per-helper-CTA publish and acquire; two-partial decode join; `ExpertImportRoute` in both views; cold `Mapped` import at every width with one polling leader; wire v5 counted prefill header; cold device-counted prefill (compaction, import, grouped Op with device count, mapped response, core counted landing, three-input prefill join). | Exact oracles for the two-partial decode join and the three-input prefill join in the documented order (including absent partials and −0, an empty hot layer and an empty cold layer); cold import flag on every exit path and grid ≤ 25 CTAs; FP64 oracles for per-helper restrictions at T = 1, 4, 20, 48, 72, 96 and prefill 49–4,096 rows, all-local, all-hot, all-cold and mixed; byte-exact cold import against the published rows, beside x4 copy loops; compaction exactness; one-helper dispatch bit identity; memcheck and racecheck of the CUDA Ops. **Round-trip check:** the cold prefill round trip at 4K with 2% and 10% rows is shorter than the hot round trip measured beside it, else stop (§6 fallback); two-instance numbers include compute sharing, so hot inflation on a shared uplink is measured in S6. Prefill cold row share measured from the route census. | — |
| **S4** Forward and scheduler. **Ready to implement.** | Decode, verify, split and prefill rounds with two helpers; begin, finish and cancel; graph seams; memory report. | On two instances: graph/eager exactness; `pipeline-check`; teacher-forced decode panel (two helpers, one helper and CUDA-only against the study reference, within the route floor, criterion of §5.2 frozen before the run); prefill-mode panel; state and tier exactness; Engine real suite `--with-helper` with two instances; short needle suite; one-helper fixed-work overhead check (C1 K5, C8 K3; within ±0.3%). | — |
| **S5** Mirrors and adaptive residency | Mirror domain over both banks, staging per helper; `Owner` side; directory locations hot and cold; hot ↔ cold exchange with host-mediated cross-device sequencing; owner-bitset device check; per-link copy budget (two helpers only) with the shared flag. | Simulated-device executor tests; CPU replay of `movement_replay.py` with two helpers; on two instances, the RM correctness plan (§17.6) extended to hot ↔ cold, with an injected owner/bank-table mismatch; `adaptive` with one helper unchanged. | — |
| **S6** Real two-card qualification | Hardware-only gates: portable registration across devices, visibility and the startup error, roles on the real topology, nonce exchange, mailbox fuzz beside copy loops on both links, Engine suite, needle battery 8K–260K. Per-device registration cost. Then serve step 1 against one helper (the hot card alone) on the same layout, alternating blocks, with `round-timing`, per-link copy time, uplink busy time with the cold helper idle, hot prefill round-trip inflation, and route-profile telemetry. | Correctness gates pass. Speed against the §9.2 step-1 falsifier. | card 2 |
| **S7** Close step 1 | Two-helper DFlash rows from the speculation log if they differ; remove the two-instance test mode (question 4); move stable content into the active documents and AGENTS.md; cut this plan to step 2. | Paired serving A/B for any retune; doc review and `git diff --check`. | card 2 |
| **G2** Step-2 decision | From S6 telemetry, the §9.1 step-2 model with measured C2–C4 wait above the floor and measured link rates. | Proceed only if it predicts at least +0.3 points weighted (at today's shares, roughly C3 wait above the floor of at least 1.0 ms after step 1). Otherwise stop and delete this plan. | — |
| **R1** Replicas and maps (CPU) | Replica placement, per-class maps and table, invariants. | Placement oracle with replicas; map determinism; one-helper and step-1 identity with all classes `hot-only`. | — |
| **R2** Ops and forward | Executor-bitset partition, map selection at capture, prefill map. | Restriction oracles with replicated routes on either side; graph/eager exactness; step-1 identity under `hot-only`. | — |
| **R3** Adaptive replicas | Replica add and drop, conversion on hot → cold, drop on other moves, device checks, budget and hysteresis. | CPU replay and two-instance RM plan with every replica transition, including P ↔ hot promotion and demotion with a stale bit injected. | — |
| **R4** Qualify and enable | Per-class serving A/B (`balanced` against `hot-only`) for C2 and C3; `cost_ratio_cold` from per-helper round timing; split-rule thresholds only if a class changes. | Enable a class only on a win; §9.2 step-2 falsifier. | card 2 |

- **Testing before card 2.** S1–S5 complete on the current host. S1–S4 are specified to implement
  as written. The two-instance mode uses a fixed 14 GB bank budget per instance (§8.3) and shapes
  whose complement fits both: the 64K shape (complement 26.1 GB: hot 14 GB, cold 12.1 GB) or an
  explicit fixed P budget. It never exercises a host tail with two helpers,
  which the product cannot reach; step 3 of §4.2 still fails startup on overflow. Roles use
  `ordered` in this mode, since both instances report the same path.
- **Not testable before card 2:** portable registration for two devices; true link asymmetry and
  uplink sharing; concurrent upload rates; power and thermals.

## 12. Risks and open questions

Risks:

- **The decode gain is about +1–1.7% weighted.** C1 is 5090-bound (busy 10.1 of 10.8 ms); a second
  card adds only tail removal there. The investment also pays in prefill at high KV fill, in about
  5 GB of pinned host RAM, and in removing the KV-size/tail trade-off.
- **Riser signal integrity** (layout M): Gen5 through an M.2 riser may train at Gen4 or log errors
  (S0a stop rule). Gen4 still works, with no prefill link gain.
- **Uplink sharing** (layout C): bulk adaptive copies and the cold packets share the uplink with the
  hot helper and the SN850X; the copy budget and S6 telemetry bound it.
- **NM790 relocation** (layout M): its traffic joins the chipset uplink.
- **Two HIP devices in one CUDA process.** Portable registration of CUDA-pinned memory on two devices,
  two MES queues, and an amdgpu reset on one card (seen on 11-19 after a cross-device racecheck) may
  wedge both cards. Recovery needs root or a reboot.
- **Cold prefill rate.** The device-counted route's mapped rates at prefill sizes are unmeasured
  (S3 rate check).
- **Placement-dependent numerics grow.** A token's output depends on which of two helpers serves its
  routes; the class is today's, with one more BF16 export rounding.

Questions:

1. Layout M or layout C? If M, run S0a first with the card already owned.
2. Lock protocol: does one R9700 lock cover both cards, or does card #2 get its own lock? Serving
   needs both cards exclusively.
3. Use the cold helper's 28 GB of spare VRAM for a larger KV instead of step 2? A larger KV shrinks P,
   which moves work onto the helpers.
4. Keep the two-instance test mode after S6, for regression runs while one card is busy, or remove
   it as planned?
5. Accept two BF16 export roundings (per-partial envelope of §5.2), judged by the route-floor panel?
6. Derive two-helper DFlash rows from serving telemetry (planned) or fund a fixed-arm sweep?
7. Is R9700 #2 also meant for AMD-port work between serving sessions? If so, a serving start must
   take both cards.

## 13. Review resolution

Correctness review (`out/sol/dual-helper/review-correctness.md`):

| ID | Finding | Resolution |
|---|---|---|
| B1 | Role rule reads the card's internal link; current speed downtrains | Path minimum of max speed × trained width up to the root port, shared-segment detection, first address on a tie; validated `ordered`; resolved before construction; fake-sysfs tests in S1 (§3.2). |
| B2 | Prefill compaction impossible on host-sized DMA | Cold helper uses device-counted mapped transfers (header count, mapped import, mapped response, 5090 kernel read); hot keeps today's ring. Prefill gain restated per layout from the hot link only; S3 rate check with a stop rule (§6, §9.3). |
| H1 | Union rows published by another CTA | Shared region dropped. Each CTA writes and releases only its own helper's slot (§5.2). Preconditions for any future shared region recorded (§10). |
| H2 | Writer guard and seal miss the second reader | Per-helper request copies; each slot's guard and seal are today's. The cold helper never uses prequeued DMA (§5.1). |
| H3 | Shared range registration, ownership, failed-join retention | `ExpertHelperSet` owns the read-slot and RAM-slack registrations (one process-wide registration each, taken over from `ExpertMovementCudaHip`), verifies aliases per device, charges each registration to both reserves, and is destroyed after both helpers; mirror staging stays per helper; any failed join or drain retains all storage and backing memory (§4.3, §8.1). |
| H4 | Replica bit and slot go stale under movement | Step 2 only. Two device-checked invariants; every durable move of a replicated record converts (hot → cold) or drops the replica in the same commit; R3 tests every transition (§10). |
| M1 | F ↔ S move serves a hot record from mapped RAM | Hot ↔ cold exchange stages the promoted record while it stays durable; only the demoted record passes through RAM (§7). |
| M2 | Ungated copies on x4 slow the slow helper | Per-link budget: one in flight, only after an idle boundary, bytes per epoch, one budget for a shared uplink; per-epoch copy time reported (§7). Replica churn draws on it (§10). |
| M3 | Free-slot reservation oversized; replica count | No bank free slots; `K_c` slack only; replicas about 13,700 (28.2 GB); one-helper layout untouched (§4.2, §10). |
| M4 | Test mode at 1M contradicts the algorithm | Test shapes whose complement fits two fixed 14 GB test banks; overflow still fails; no two-helper tail path (§8.3, §11). |
| M5 | Symmetric two-instance timing misses ordering bugs | Fixed 14 GB bank budget per instance with foreign-use attribution (sequential construction alone does not separate the windows); qualification-only holds on one instance covering the step-1 paths (cold cancellation mid-wait, cold launch failure, hot seal at 48+ columns); byte-exact import fuzz beside copy loops (§8.3, S2, S3). |
| M6 | Shared-region wire underspecified, extra round trip | Per-helper request copies in both steps; v5 only after a measured A/B (§10). |
| M7 | Mixed logs; routes per token; missing 5090 prefill legs | One log per class; 2.6–3.5 routes per token (factor 1.6–1.8); 5090 legs in every prefill round trip (§9). |
| M8 | Envelope per partial; exact join oracle | Bound 2^-9 · (\|h_hot\| + \|h_cold\|) plus final rounding, frozen before S4; join checked exactly (§5.2, S3). |
| M9 | Cross-helper begin, finish, watchdog | Partial begin cancels and drains; a join fault aborts the other mailbox first; watchdog disarms after all words of both; tested in S2 (§5.3). |
| M10 | Bifurcation regresses the default path | Does not apply: the 5090 keeps Gen5 x16. The remaining analogue, the NM790 relocation in layout M, is measured in S0a (§2). |
| L1 | One-helper identity needs explicit gates | Listed in §3.4; S1 identity covers `static` and `adaptive`. |
| L2 | Prefill request set must be static | A helper gets a layer's request exactly when it holds a record there in the round's snapshot; `begin_prefill(0)` otherwise (§6). |
| L3 | P loss count; lock statement contradiction | Cold prefill uses one 21 MB counted landing, so P loses about 35 F3 records (S1 reports the count); §11 no longer asserts the lock answer (§4.1, §11). |
| L4 | Wait gate floor and scope | The wait gate is removed from this plan; today's P ↔ H gate stays. If revived, it uses the 15 µs floor and per-class weighting (§7). |
| L5 | Second graph launch on the host path; redundant staging | Cold graph launches after graph A (§5.3). Staging stays per helper: sharing it loses the per-helper drain state (delta N3). |
| L6 | Missing AGENTS.md host-pool sentence | Added to §3.3. |

Alternatives review (`out/sol/dual-helper/review-alternatives.md`):

| Item | Resolution |
|---|---|
| Do not bifurcate the 5090 slot | Adopted (§1, §2). |
| Second card on the CPU M.2 port or the chipset | Both supported as layouts M and C, including the shared uplink (§2, §3.2). |
| Test the riser first with R9700 #1 | Adopted as S0a (about +0.4% decode and +5–6% prefill at Gen5 by itself, §9.2). |
| Two steps: durable copies first, replicas only if C2–C4 wait remains | Adopted: step 1, gate G2, step 2 (§10, §11). |
| No arrangement makes C1 materially faster | Agreed: C1's only gain is tail removal (§9.2, §12). |
| Leave the card out rather than bifurcate if neither layout works | Adopted (§2). |
| x8/x4/x4 with both helpers on CPU lanes | Rejected with bifurcation: same 5090 penalties. |
| Give the freed 5 GB of pinned RAM to the n-gram tier | Not adopted: the serving configuration keeps the n-gram tier at 4 GiB; the freed RAM stays free. |
| n-gram tier in helper VRAM; P off the 5090; DFlash drafting on a helper; three-side balance at C1 | Rejected for the reasons given there (gfx1201 gather and contract change on the same uplink; about −15% at C1; no overlap window; C1 already at the balance point). |
| Layout C prefill about −1 to −3% at low fill | Revised to −0.3 to −1.2%: the cold helper sends only its 2–10% of rows (§9.3). |
| Correction 1 (role detection) | B1. |
| Correction 2 (mixed logs) | M7. |
| Corrections 3 and 4 (CUDA-only and one-helper on a split slot) | Do not apply without bifurcation. |
| Correction 5 (31 µs fixed part does not halve) | Built into the step-2 split term (§9.1). |
| Correction 6 (C1 packets latency-bound) | No x8 response cost remains; C1 overhead is the small per-layer SKIP term. |
| The 5090-bound slack stage (old S8) | Dropped: the one-helper stage-4a A/B lost 1.8% at C8 with the same kind of shift, and C1 has no convertible work. |

Delta review (`out/sol/dual-helper/review-delta.md`, of 11ed07625):

| ID | Finding | Resolution |
|---|---|---|
| N1 (HIGH) | Roles resolved after the graphs that bind them are captured; the probe allocates inside the helpers' sampling windows | Roles come from sysfs before any `ExpertHelper` is constructed and before capture; the role is a constructor argument choosing the import route and prefill protocol; the tie probe is dropped (§3.2, §8.3). |
| N2 (HIGH) | Two instances on one card fail the helper's own VRAM accounting | Fixed 14 GB bank budget per instance; the set samples the device around each instance's steps and hands each the other's deltas as foreign use; S2 gates on a passing two-instance startup at 64K (§8.3, §11). |
| N3 (HIGH) | One shared mirror staging loses per-helper drain state | Staging stays per helper, with today's state machine, drain rule and teardown retention; cost 2 MB pinned (§4.3, §3.4). |
| N4 | Cold prefill join order and mapped-read ownership | Core `expert_mailbox_cuda_prefill_acquire_counted` copies `count` rows into a one-entry 21 MB VRAM landing in `collect_prefill`; a three-input prefill join computes `BF16((local + hot) + cold[map])` with an exact oracle; landing charged to P (§6, §4.1). |
| N5 | Copy budget changes one-helper adaptive | Gated on two helpers in §3.4 and §7. |
| N6 | Process-wide registration VRAM cost; parallel construction | Sequential construction in production; set registrations before placement measurement, charged to every helper's reserve, mailboxes charged to both devices; "registered only with its own device" removed; S6 measures per-device cost (§5.1, §8.1, §8.3). |
| N7 | No step-1 check of owner bitset against bank tables | Commit Op checks owner = h ⇒ h's entry nonzero and equal to the directory, and the other entry is 0; mismatch injected in S5 (§7). |
| N8 | Retention must keep backing memory and the movement owner | `ExpertMovementCudaHip` takes the set and drains every helper; retention covers read-slot memory and host-store chunks; `Program` declaration order fixed (§8.1). |
| N9 | Cold import multiplies mapped pollers on the uplink | One polling leader per cold import, copy CTAs spin on a VRAM flag; static assert relaxed to 96 columns for `Mapped`; S6 reports idle-cold uplink busy time (§5.1, §9.1). |
| L1 | Watchdog location; begin split; cold launch failure | Per-mailbox watchdogs stay, only the set's finish cross-aborts; `start_round` before graph A, cold `launch` after; a failed cold launch aborts the cold mailbox and poisons the round (§5.3). |
| L2 | Drop the tie probe | Dropped; ties take the first address (§3.2). |
| L3 | Hot ↔ cold exchange crosses devices | Host polls `bank_copy_done` on cold before `begin_bank_copy` on hot; bank-entry writes wait on same-device events (§7). |
| L4 | "Cold seal mid-copy" tests an absent path | Replaced by a hot seal at 48+ columns and a cold import that sees cancellation mid-wait (S2). |
| L5 | Wire unspecified | `ExpertImportRoute` enum per mailbox in both views; wire v5 for the counted prefill header; partition writes VRAM panels and the publish CTA copies them (§5.1). |
| L6 | Bank order with two helpers | The one-helper rule is evaluated unchanged, so the hot bank is the one-helper H at the same P; NVFP4-first at 1M/8 lanes (§4.2). |
| L7 | Startup failure at small KV | Message names the largest P and smallest `--kv-capacity` giving the cold helper records, notes the free-VRAM dependence, suggests dropping the second address (§3.1). |
| L8 | S3 rate check measures the wrong thing | S3 gates on cold round trip < hot round trip; hot inflation on a shared uplink measured in S6 (§6, §11). |
| H3 (partial) | Registration ownership, per-helper VRAM charge, mirror staging | See H3 above, N3, N6 and N8. |
| M5 (unresolved) | Sequential construction does not separate measurement windows | See M5 above and N2. |

Verify pass of the delta review (04c85c5dc):

| ID | Finding | Resolution |
|---|---|---|
| V1 | Prefill join has no rule for a layer without a hot request | Cold map written for every layer (all −1 without a cold request, no counted acquire); hot-absent join form; empty-hot and empty-cold cases in the S3 oracle (§6, §11). |
| V2 | Cold import VRAM flag needs a handoff on every exit | Leader writes the flag on every exit (count 0 on SKIP, failure, cancellation, deadline); value carries sequence and layer; agent-scope acquire then system acquire fence before payload loads; grid at most 25 CTAs; leader failure mid-wait in S2 (§5.1, §11). |
