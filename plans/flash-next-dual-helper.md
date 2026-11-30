# Flash-Next: a second R9700 expert helper

Design for branch `flash-next-dual-helper`, from `qwen3.8-flash-next` `da9536d67`. It is a
temporary plan. When step 1 merges, its stable content moves into
`docs/maintainer/qwen3.8-flash-next-expert-helper.md`,
`docs/maintainer/qwen3.8-flash-next-adaptive-residency.md`, `docs/maintainer/qwen3.8-flash-next-plan.md`
and `AGENTS.md`, and this file is removed.
Nothing here is built. No GPU was used to write it.

Inputs:

- the helper and adaptive-residency documents;
- production `round-timing` lines, one log per class (§9.1): `out/sol/serve/serve-2026-11-27b.log`
  for C1–C3, C8 and C12; `out/sol/k2k3-c234/c4-3-r{1,2}/server.log` for the C4 K3 head row;
- `out/sol/inv-r9700/README.md` (helper wait per class), `out/sol/inv-layer/README.md` (poll floor
  of 15 µs per layer, per-layer imbalance), `out/sol/gpu-train/prefill-mirror/phase-a.md` (prefill
  wire and grouped-Op costs);
- the read-only PCIe topology of this host (`lspci`, sysfs);
- the correctness, alternatives, delta and bifurcated-layout (Fable) reviews in
  `out/sol/dual-helper/` (resolved in §13).

Real-traffic decode time share: C1 62%, C2–C4 22% (inside: C2 56%, C3 17%, C4 27%), C5–C10 12%,
C11–C12 4%.

## 1. Summary of decisions

1. **Contract.** `--expert-helper-pci` may be given once or twice with distinct addresses; at most
   two gfx1201 helpers. One address keeps today's outputs bit for bit (§3.4 lists the gates).
2. **One fixed layout** (the user's decision). The 5090's CPU x16 slot is bifurcated into two
   Gen5 x8 halves: the RTX 5090 on one, R9700 #2 on the other. R9700 #1 stays behind the chipset
   on the Gen4 x4 uplink it shares with the SN850X. The 5090's link halves for every mode, so
   one-helper, CUDA-only and KV-tier paths keep their outputs but lose speed (§2, M10).
3. **Roles from an explicit, validated rule.** The **hot** helper holds the hottest records; the
   **cold** helper holds the rest. The rule ranks the minimum link capacity along each helper's
   path to its root port (maximum speed × trained width) and takes the first address on a tie.
   `--expert-helper-roles ordered` pins the first address as hot and is validated against the
   topology. Roles are resolved from sysfs alone, in host admission before the model load. In this layout
   the rule makes R9700 #2 hot (32 GT/s × 8) and R9700 #1 cold (16 GT/s × 4). One helper skips all
   of it.
4. **Step 1, durable copies only, is the whole plan.** The hot helper holds today's bank; the cold
   helper holds today's host tail and every other record the hot bank cannot hold. No replicas, no
   decode execution map, no shared request region: each helper has its own mailbox and request
   copies. The host tail is empty. Step 2 (replicas) is dropped (§10).
5. **The cold helper moves only device-counted bytes.** Its decode import uses the mapped route at
   every packet width, and its prefill packets carry only the rows that have a cold route, moved by
   kernels that read the count from the published header. No host-sized copy touches its link.
6. **Join.** `BF16((local_fp32 + float(h_hot)) + float(h_cold))` in that fixed order. Each helper
   rounds its own FP32 partial to BF16 once; an absent partial is not added.
7. **Failures.** Either helper's failure poisons the Engine. There is no degraded one-helper or
   CUDA-only fallback. Shared host ranges belong to a helper set that outlives both helpers.
8. **No KV cache on a helper.** Live KV stays in 5090 VRAM, and a helper-VRAM tier would never
   beat the RAM tier (§12, question 3 closed). The second card helps KV only indirectly: with the
   tail gone, flex demand is zero, so idle-lane eviction starts much later.
9. **Bring-up order.** As soon as card 2 passes the S0 link gate, serving runs one helper on card 2
   (mode B, no code), then two helpers once S1–S6 pass. Before the card arrives, a Program-level
   test mode runs two helper instances on the one R9700.

**Expected decode gain, traffic-weighted, against today (one helper on the chipset, 5090 at
x16; §9):**

| Mode on the bifurcated host | Decode | Prefill 16K–64K, low KV fill |
|---|---:|---:|
| A: one helper, R9700 #1 on the chipset | −1.4% (−1.8 to −0.8) | about −5% |
| B: one helper, R9700 #2 on x8 (no code) | −0.8% (−1.5 to +1.4) | about +2 to +3% |
| C: two helpers, step 1 | **+1.2%** (−0.1 to +3.1) | about +2% (0 to +5) |

Against mode B on the same host, the only A/B that can run after the split, two helpers gain about
**+2.0 points** weighted (C1 +1.5%, C8 +4.6%), because every tail miss they remove costs 75 µs at
x8 instead of 42. C1 gains only from tail removal. Prefill at high KV fill gains by up to about
20% (unmeasured) once the tail reads are gone. Pinned host RAM drops by about 5 GB.

## 2. Hardware, layout and link facts

Board MSI PRO X870E-P WIFI, CPU 7950X3D. Today's sysfs (before the split): the 5090 on `00:01.1`
at Gen5 x16; R9700 #1 at `13:00.0` on the path `00:02.1 → 03:00.0 → 04:08.0 → 0a:00.0 → 0b:08.0 →
11:00.0 → 12:00.0 → 13:00.0`. `11:00.0` and `12:00.0` are the card's own switch; the GPU function
reports 32 GT/s x16, its internal link. The chipset bridges report 16 GT/s x4, and `0b:08.0` read
2.5 GT/s at idle while its partner read 16.

| Device | Slot | Link | Shares it with |
|---|---|---|---|
| RTX 5090 | CPU x16 slot, first half | Gen5 x8: about 26.7 GB/s copies and mapped reads (this host's Gen4 x16 figures; 24 in the low case) | nothing |
| R9700 #2, hot | CPU x16 slot, second half | Gen5 x8: about 26 GB/s (unmeasured) | nothing |
| R9700 #1, cold | chipset | Gen4 x4 uplink: about 6.5–7 GB/s | SN850X (n-gram table), NIC, USB, SATA |

**5090 costs at x8** (Fable review §1.1). Latency per mapped load does not change with width.

| 5090 traffic | x16 | x8 | Effect |
|---|---|---|---|
| Tail miss (2.0 MB F3 record, mapped read) | 42 µs | about 75 µs | The largest term: 72% of the 5090's link bytes at C1, 69% at C8. One helper pays it; two remove it. |
| Helper requests and responses (10,320 B per helper token) | 21 µs per MB | 37 µs per MB | +0.02–0.03 ms per round at C1, +0.12 at C3, +0.22 at C8, +0.25 at C12, in every helper mode |
| Mirror refill H2D (2 MB, background) | 38 µs | 75 µs | off the critical path |
| Prefill request D2H (10.8 MB) and response H2D (21 MB) per layer and 4K sub-chunk | 0.6 ms | 1.2 ms | serial on the compute stream in every sub-chunk (F1): +115 ms per 16K |
| KV RAM tier save and restore | 53 GB/s | 26.8 GB/s | 12–32 ms per restore instead of 6–16; not material |
| CUDA-only decode (helper off, M10) | miss-bound | 1.03× (C1), 1.22× (C2), 1.47× (C4), 1.66× (C8), 1.72× (C12) slower per round | the measured Gen4 x16 against Gen5 x16 table |

- **M10 applies.** AGENTS.md's "default execution is unchanged" stays true for outputs; CUDA-only,
  one-helper and KV-tier speed fall with the 5090's link. S0 records CUDA-only C8 and a tier
  restore on the split host, and `docs/performance.md` gets a host note when its Flash-Next
  numbers are re-measured.
- **Addresses change.** Splitting the slot adds a root port, and card 2 brings three buses (bridge,
  bridge, GPU), so R9700 #1 will very likely no longer be `0000:13:00.0`. S0 re-reads every PCI
  address and both ROCm UUIDs, and the serve launcher and compose file are updated from them.
- **The 5090's trained link is logged at startup** (max speed, trained width, and the current speed
  sampled while the record pass streams P), because the role rule uses maximum speed and would not
  see a Gen4 fallback of the bifurcation riser.
- No NVIDIA↔AMD P2P. R9700↔R9700 P2P is not used: the cold card's path crosses the root complex and
  the chipset uplink, so it cannot beat host staging. S0 records `hipDeviceCanAccessPeer` only.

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
    mapping and joins the message in S4, the first stage at which the refusal can be reached by a
    two-helper start that would otherwise run.
  - `--expert-helper-roles` is `std::optional` in every options struct: any value, `auto`
    included, is rejected with fewer than two addresses.
  - Host admission (`targets::validate_expert_helper_option`, run by product preflight and by
    `Package::validate_options` before the model load) resolves the roles from sysfs (§3.2) and
    returns the assignment; the Engine hands it to Program in `ProgramOptions`. Until S4, Program
    construction with two addresses fails with the role line (from S2a, after placement and
    upload), so the option, the role rule and their errors are live while two-helper execution is
    not.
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
  - A link that trains below its maximum speed (a bifurcation half at Gen4) is not visible to
    this rule. It does not change the ranking here (Gen4 x8 still beats the chipset's Gen4 x4); S0
    gates the trained speed under load, and the startup line logs the 5090's trained link (§2).
  - In the production layout: R9700 #2 on a Gen5 x8 root port, 32 × 8 = 256; R9700 #1 behind the
    chipset, 16 × 4 = 64.
  - A missing or unparsable file fails startup with the path and file named.
- **Shared segment.** Two paths that share a device below the host bridge share an upstream link.
  The startup line reports `shared-uplink=yes|no`; adaptive copy budgets use it (§7).
- **`auto`.** The larger path capacity is hot; on a tie the first address is hot. No
  copy probe runs: a tie means equal links, outputs do not depend on which physical card is hot
  (record sets and join order follow the role), and a probe would allocate before the helpers'
  VRAM samples and read a rate disturbed by the startup disk read on the same uplink.
- **`ordered`.** The first address is hot. Startup fails if its path capacity is below the
  second's, naming both capacities.
- **When.** Roles are resolved from sysfs in host admission, before the model load, any
  `ExpertHelper` construction and CUDA capture (§8.3), because the role selects each helper's captured import route and prefill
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

S1 checks placement byte for byte in `static` and `adaptive`; S2a–S2c and S4 check outputs bit for bit
(`lanes-check`, graph/eager) against a base binary.

## 4. Step 1 placement

### 4.1 Tiers at the user's shape

Production startup line (1M-token KV, 8 lanes, one helper): P = 475 NVFP4 + 5,332 F3 records
(11.96 GB); H = 1,108 + 15,129 (33.27 GB, the bank at its bound); T = 0 + 2,532 (5.06 GB); 5,376
F3 flex slots. All routed records total 50.29 GB. Record sizes: NVFP4 2,764,800 B, F3 1,996,800 B.

| Tier | Two helpers, 1M / 8 lanes |
|---|---|
| P (5090 fixed) | about 11.9 GB: the second helper's 5090 buffers (partition outputs and panels, about 50 MiB) and the cold helper's one-entry prefill landing (4,096 × 5,120 B ≈ 21 MB, §6) cost about 35 F3 records. S2a's two-instance startup reports the exact count. |
| Hot durable | today's H: 1,108 NVFP4 + about 15,118 F3 ≈ 33.25 GB |
| Cold durable | the rest of the complement: about 2,560 F3 ≈ 5.1 GB (today's T and the records P loses) |
| Cold spare | about 28.2 GB, unused: no replicas (§10) and no KV on a helper (§9.4) |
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
  `ceil(T/4) + 1` mapped pollers would keep a read-completion stream on the chipset uplink it
  shares with the SN850X. The hot helper keeps today's import. S6 reports uplink busy time with the cold helper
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
- **DFlash tables.** S2–S6 keep the one-helper rows (`SpeculativePlacement::ExpertHelper`). They were
  tuned at x16 with the helper on the chipset, so S7 retunes the C3 and C4 rows by a short fixed-arm
  sweep and the rest from the speculation log (F8).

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
- **5090 copies (F1).** `expert_mailbox_cuda_prefill_publish` and `_acquire` issue their
  `cudaMemcpyAsync` on the compute stream (`expert_mailbox.cu:191-222`), so every sub-chunk pays
  them serially: 1.2 ms per layer and 4K at x8. Moving them to a transfer stream is the optional,
  measured-first stage P1 (§11).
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
  `link_copy_budget_ms` of copy time per epoch and link (a `ProgramOptions` parameter, default
  10 ms), converted to bytes at the link's rate measured at startup (about 260 MB on the hot Gen5 x8
  link, about 65 MB on the chipset). With `shared-uplink=yes` both helpers draw on one budget.
  Hot ↔ cold exchanges, which replace production's H ↔ RAM moves (24,058 in the 11-27b session),
  are bound by the chipset link. Each epoch's copy time per link is reported for S6 (F9).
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
  bank and a 12.1 GB cold bank. S2a starts this mode as one of its gate cases.
- The record pass dispatches each record to P, a bank or warm mirrors from the same read slot. A
  slot is reused only after the CUDA event and the HIP fences of every helper the chunk used.
- Upload checksums and the nonce exchange run per helper (the nonce covers a split round per
  helper and the set's aliases).
- **Timing.** Hot receives about 33 GB over Gen5 x8 (about 1.3 s), cold about 5 GB over the chipset
  (about 0.8 s), the 5090 about 22.7 GB of P and warm mirrors at x8 (about 0.85 s), in parallel.
  The 50.2 GB disk read (about 8.5 s) bounds the pass. The disk read is upstream traffic and the
  cold upload downstream, so on the chipset uplink they share only switch capacity.
- **5090 link line.** The startup line logs the 5090's PCIe path (max speed and trained width per
  device, as §3.2 reads them) and its current speed sampled while the record pass streams P.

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

From the Fable review of this layout (`out/sol/dual-helper/review-fable-bifurcated.md` §2). Every
figure is an estimate from existing logs; S0 replaces the x8 terms with measurements.

### 9.1 Method and inputs

One source per class: `serve-2026-11-27b.log` for C1, C2, C3, C8 and C12; `k2k3-c234/c4-3-r{1,2}`
for C4 K3 (no production class exists).

| Class | Rounds | Round ms | 5090 wait ms | Tail misses | R9700 link MB | R9700 busy ms | Helper tokens |
|---|--:|--:|--:|--:|--:|--:|--:|
| C1 K5 | 773,903 | 10.771 | 0.636 | 2.40 | 1.87 | 2.30 | 181 |
| C2 K5 | 280,929 | 13.631 | 1.281 | 4.67 | 4.29 | 4.34 | 416 |
| C3 K5 | 222,125 | 17.559 | 2.618 | 6.31 | 7.18 | 6.99 | 696 |
| C4 K3 | 2,197 | 14.44 | 0.83 | 5.18 (0.80) | 6.20 | 5.35 | 601 |
| C8 K3 split | 91,636 | 23.273 | 1.182 | 14.73 | 13.46 | 14.40 | 1,304 |
| C12 K2 split | 80,670 | 25.019 | 0.985 | 2.18 | 14.92 | 15.58 | 1,445 |

C4 K3's tail misses scale production C4 K5 (7.77 at width 6) by 4/6; the synthetic run's 0.80 is the
low case. Terms per round:

- **Tail at x8** (one helper): misses × (75 − 42) µs.
- **Tail removal** (two helpers): misses × 42 µs against today; half in the low case.
- **Requests and responses at x8:** helper tokens × 10,320 B × (1/26.7 − 1/47.5) per GB/s.
- **Hot link:** `R9700 link MB × (1/6.75 − 1/26)` × the busy-to-round conversion (0.75 unsplit,
  0.15 split), capped at the 5090 wait above the 0.72 ms floor. Low case 13 GB/s, which also
  covers a card that trains at Gen4.
- **Cold overhead:** 0.02 ms per round, doubled for split rounds.
- **High case:** responses 60% bandwidth-bound, conversion 0.9, and a 0.31 ms floor (F2: production
  C1 and C2 waits sit below the bench floor of 15 µs × 48). S6 measures the floor per class.

### 9.2 Decode, percent of round time against today

Mid (low to high); positive is faster.

| Class | A: one helper, chipset card | B: one helper, card 2 on x8 | C: two helpers, step 1 |
|---|---|---|---|
| C1 K5 | −1.0 (−1.3 to −0.5) | −1.0 (−1.3 to +1.2) | **+0.5** (−0.4 to +2.5) |
| C2 K5 | −1.6 (−2.1 to −0.9) | +1.0 (−0.7 to +2.2) | **+3.4** (+1.1 to +4.2) |
| C3 K5 | −1.9 (−2.3 to −1.0) | +1.5 (−0.6 to +3.1) | **+4.1** (+1.4 to +5.2) |
| C4 K3 | −1.9 (−2.4 to −1.0) | −1.1 (−1.6 to +2.6) | **+1.4** (+0.3 to +4.7) |
| C8 K3 split | −3.0 (−3.8 to −1.6) | −2.1 (−3.8 to +0.3) | **+2.5** (−0.3 to +4.0) |
| C12 K2 split | −1.3 (−1.6 to −0.7) | −0.3 (−1.6 to +1.2) | **+0.2** (−1.5 to +1.7) |
| **Traffic-weighted** | **−1.4** (−1.8 to −0.8) | **−0.8** (−1.5 to +1.4) | **+1.2** (−0.1 to +3.1) |

Weights: C1 62% → C1 K5; C2–C4 22% at 56/17/27 → C2/C3/C4; C5–C10 12% → C8 K3; C11–C12 4% →
C12 K2.

- **Same-host comparison.** C against B: +1.5 (C1), +2.4 (C2), +2.6 (C3), +2.5 (C4), +4.6 (C8),
  +0.5 (C12), **+2.0 weighted**; C against A: +2.7 weighted.
- C8 stands in for C5–C10. Weighted by time over C5–C9 the band's figures are about −2.4% (A) and
  +1.5% (C), which moves the totals to about −1.35% (A) and +1.1% (C).
- **If the 5090 trains at Gen4 x8** (13.4 GB/s), mode A becomes −4.7% weighted (C8 −9.9%): the S0
  stop rule.
- Not modelled, all small and positive: the hot helper leaves the chipset uplink, so its packets no
  longer meet n-gram SSD reads, and its round trip should fall on a CPU port.

### 9.3 Prefill, 16K–64K, against today (8.2–8.6K tok/s)

A 16K super-chunk takes about 2,000 ms. Its last sub-chunk exposes the helper round trip in every
layer (48 × 7.3 ms = 350 ms). The 5090's own prefill copies are 1.526 GB per 4K sub-chunk on the
compute stream, in every sub-chunk: 115 ms per 16K today, 230 ms at x8 (F1).

| Mode | Change | Prefill |
|---|---|---|
| A | +115 ms of 5090 copies | about −5%; up to about −15% more at high KV fill (tail reads at half the rate; unmeasured bound) |
| B | exposed round trip 7.3 → 3.8 ms per layer (−168 ms), copies +115 ms | about +2 to +3% (0 to +5) |
| C | as B; cold rows on the chipset link beside it | about +2% (0 to +5) at low fill; up to about +20% at high fill (unmeasured bound) |
| C with the 5090 copies off the compute stream (P1, optional) | up to 170 ms per 16K recovered | up to about +10% (bound, unmeasured) |

- **Cold round trip.** At 10% rows (about 410 rows): 1.1 MB in at about 6 GB/s (0.18 ms), the grouped
  Op on about 500 assignments (under 0.2 ms including launch), 2.1 MB out (0.31 ms), and a 0.08 ms
  5090 read at x8: well under the hot round trip.

### 9.4 KV effects (no KV on a helper)

- **Idle lanes stay in VRAM longer.** Today idle-lane eviction to RAM starts once KV in use passes
  about 312K tokens (flex demand 31 extents for the 2,532 tail records plus 13 of headroom, of 64).
  With the tail on the cold card, flex demand is zero and eviction starts at about 796K tokens. In
  the 11-27b session the pool was above 312K tokens 56% of the time and above 796K 19% of the time
  (6,186 evictions, 1,224 restores).
- **KV growth gets cheaper.** Each extra 100K tokens takes about 680 F3 records out of P; with two
  helpers they move to a bank rather than the host tail. The two banks hold 66.5 GB against
  50.3 GB of records, so KV can grow to about 1.9M tokens before P is empty. This is a capacity
  setting, not a feature: nothing is built for it.

## 10. Step 2: dropped

Replicas of hot records on the cold helper and a per-class decode map are not planned. On this
layout the x8 hot link leaves C2 about 0.2 ms above the floor and C3 about 1.3 ms; replicas would
recover about 0.9 ms at C3, +0.2 points weighted (high case +0.7). Each step-2 byte costs the 5090
37 µs per MB, the cold replica sits on a link four times slower, and the former gate G2 (+0.3 points)
could not pass on C3 alone (F3). The cheaper lever for the same classes is the K table (S7).

Reopen only if step-1 serving telemetry shows C3, or a returned C4 K5 class, carrying more than
about 8% of decode time with more than 1.5 ms of wait above the measured floor. The constraints a
shared request region would have to meet stay recorded: one CTA that writes the union rows and both
planes before both releases; one guard word with one seal per reader; the region owned by the
helper set; an index list loaded in the import's first poll. The replica invariants (H4) would be:
executor bit = cold ⇒ the cold bank entry is a valid copy; a replica ⇒ its durable copy is on the hot
bank; every commit that moves a replicated record converts or drops the replica.

## 11. Stages and gates

The rule for every stage: correctness only; a cheap overhead check where one-helper or helper-off
paths change; speed judged on the finished feature in real serving. Each GPU step stays under 1–2 h.
Until card 2 is installed only the existing R9700 lock applies; the lock for card 2 is question 2.

| Stage | Deliverable | Gate | Needs |
|---|---|---|---|
| **S0 prerequisite** x16 baseline (orchestrator, before the split) | Fixed-work `lanes-time` cells at x16 (C1 K5, C3 K5, C4 K3, C8 K3, C12 K2; 1M KV; adaptive residency) and one 16K and one 64K prefill, in `out/sol/dual-helper/x16-baseline/`. | Recorded before the slot is split; it is the only chance (F4). | today's host |
| **S0** Split and link gate (user and agent) | Bifurcate the slot; install card 2. Re-read every PCI address (`lspci`, sysfs) and both ROCm UUIDs (`rocminfo`); update the serve launcher and compose file. Record each card's trained link under a copy loop (`lspci -vv` LnkSta), 120 s of concurrent 1 GiB copies on both x8 halves and on the chipset card with NVML replay and PCIe advanced error reporting counters, per-card pinned H2D/D2H and mapped-read rates, `hipDeviceCanAccessPeer`. Repeat the x16 baseline cells in mode A; record CUDA-only C8 and a KV-tier restore (M10). | The 5090 and card 2 both train at Gen5 x8 under load, card 1 at Gen4 x4; zero replay and error counts. **Stop rule:** if either x8 half trains at Gen4, stop and decide with the user (Gen4 x8 on the 5090 costs about 4.7% weighted in mode A). | card 2 |
| **S0b** One helper on card 2 (mode B, no code) | Serve with `--expert-helper-pci` set to card 2's address and its ROCm UUID. One-helper Engine real suite on card 2. Repeat the x16 baseline cells in mode B. | Engine suite passes; mode B becomes the serving configuration and the S6 baseline. | card 2 |
| **S1** Options, roles, placement (CPU). **Done** (ef644f163; review fixes follow it). | Repeated flag, Engine vector, optional `--expert-helper-roles`, validation; role rule over sysfs, resolved in host admission before the model load; `plan_expert_helper_pair`; side token `owner`; Program refuses two helpers after resolving roles. | Role tests over fake sysfs trees: this host's chipset chain, the bifurcated layout (the 5090 and R9700 #2 on two Gen5 x8 root ports, R9700 #1 on the chipset: 2,560 against 640), both cards on the chipset, idle-downtrained current speeds, missing and unparsable files, `ordered` contradiction, tie → first address. Placement oracle at 1M/8 lanes, maximum KV and the 14 GB test-mode budget at 64K; hot bank equal to the one-helper H; T = ∅; empty-cold refusal with the P bound; overflow error. Parser and preflight tests. CPU tests, clang-tidy. | — |
| **S2a** Placement owned by the set. | `ExpertHelperSet` (`runtime/expert_helper_set.h`) owned by Program, with one or two helpers: sequential construction in role order (hot first), each helper with its role; free-VRAM samples of every helper device around each construction and placement step, every drop on another helper's device recorded as that helper's foreign use, which its measured use excludes; planning moves from `ExpertHelper` to the set: one helper keeps today's plan with the registration fixed point, two use `plan_expert_helper_pair` from each helper's measured budget or, in the two-instance test mode, a fixed 14 GB bank budget each; each helper's `place()` takes the set's placement and allocates and uploads its own bank; the upload source is registered once by the set for both uploaders; the record pass sends each record to P, the hot bank, the cold bank or warm mirrors. Two-instance test mode: a Program-level qualification option (`ExpertHelperInstances::SharedDeviceTest`, reached by the Flash-Next real test's `--helper-two-instance-startup`; the parity tool gains it with S4, when two-instance runs execute rounds), both instances on the one `--expert-helper-pci` device, instance 0 hot. Two helpers still fail construction after the upload, with the role and tier lines. | CPU: placement, role, parser and preflight tests; OFF and HIP builds; clang-tidy. GPU: one-helper `lanes-check` bit identity against a `da9536d67` base build (static and adaptive, graph and eager); two-instance startup at 64K reaches the refusal after both uploads verify (both banks allocated, no reserve or free-VRAM-growth throw) and reports both fixed-slot inventories, which give the P loss count of §4.1 against a one-helper start at the same shape. Opus review of the diff before the GPU gate. | — |
| **S2b** Shared host ranges. **Implemented** (CPU gate passed; GPU gate pending). Deviations: a registration's cost on a distinct helper device counts as that helper's own use (its placement check charges it to the reserve, which planning has already fixed), so the one-helper plan is unchanged; the 5090 link line is two-helper only (§3.4: no sysfs read with one helper) and never fails startup; the cross-instance readback runs inside the two-instance startup before the refusal; the teardown-retention gate needs an injected drain failure, which no harness reaches before S4. | `HipSharedHostRegistration` (one registration, unregistered once, alias resolved per device) for the read slots and the adaptive RAM slack, which moves from `ExpertMovementCudaHip` to the set and is charged to both reserves; mailbox registrations charged to both devices; alias checks in each nonce exchange; per-helper mirror staging; `ExpertMovementCudaHip` over the set; declaration and destruction order and failed-join retention of every helper's storage, the set's registrations and their backing memory (§8.1); the 5090's trained link in the startup line (§8.3). | CPU gate as S2a. GPU: two-instance startup with `adaptive`; mailbox suite and word-atomicity fuzz per instance; nonce exchange on both; abandoned mirror readback on one helper beside a readback on the other; teardown and retention; one-helper `adaptive` bit identity. Opus review before GPU. | — |
| **S2c** Round coordination. **Implemented** (CPU gate passed; GPU gate pending). Deviations: the set's `cancel_and_drain` applies `finish`'s cross rule too (a drain that leaves a helper poisoned aborts the later helpers' rounds, so prefill ticket waits, which ignore cancellation, end at once); the cross-abort follows any fatal join failure, not only a runtime fault, and a benign one cancels instead; the abort code of a cross-abort is a new host-only `ExpertWireError::OtherHelper` (`ExpertHostAbort::OtherHelper`), a failed cold launch latches Host `Runtime`; verification rounds launch the cold graph after the eager pre-PLE layer loop; `begin_prefill_round` takes one request count per helper and still rejects zero (S3/S4 add the zero-request round of §6); the two-instance round cases run inside the two-instance startup before the refusal, in both residencies, with SKIP requests from the host; a join fault cannot be injected before S2d, so the finish cross-abort is exercised at mailbox level (`host-abort`); each mailbox's watchdog disarms independently, on all of its own words or at its own join (the M9 wording "after all words of both" is met by the set: no helper's completion disarms the other's watchdog); `finish` joins every helper's HIP streams before the shared CUDA stream through a new `ExpertMailbox::join_helper_streams`, and an `OtherHelper` record never hides the helper's own fatal device record. | §5.3 without the cold import: `start_round`/`launch` split; a partial begin cancels and drains the started helpers before graph A; cross-abort through a new public `ExpertMailbox` host abort that writes the abort lines with a stated failure code, used by the set's `finish` when joining one helper faults and after a cold launch failure; per-mailbox watchdogs, disarmed only after all words of both. | CPU gate as S2a. GPU: two-instance begin/finish/cancel cycles with injected start and launch failures; each poisons the round and drains both; one-helper bit identity. Opus review before GPU. | — |
| **S2d** Qualification holds. **Implemented** (CPU gate passed; GPU gate pending). Deviations: the holds are `ExpertHelper::inject_round_hold` (`Import`, the execution stream ahead of the next round; `Response`, the prefill response stream) and `expert_mailbox_cuda_publish_held` (the 5090 writer stalled after its guard claim, a template instantiation production does not use); a decode response has no hold of its own, since the helper Op publishes it inside the round's graph and a hold there would be a node in every production layer program, so the held import delays it; "response after the hot helper's next layer" runs in decode (held cold import: every cold response follows the hot round) and in prefill (held cold response after the hot helper's next request); the cold-only deadline withholds the cold requests instead of delaying them past 5 s (5090 holds stay at most 1 s); each poisoning case (S2c's cold launch failure, the cold-only deadline, the cross-abort) leaves a helper poisoned for good, so one startup runs one, chosen by `ExpertHelperTwoInstanceEnd` (`--helper-two-instance-startup cold-launch|cold-deadline|cross-abort`); the hot seal needs a round of 48 or more columns, which only the test's `wide` shape (six 4K lanes, DFlash K7) instantiates; the round-level cross-abort follows an injected hot join fault (`ExpertHelperSet::RoundFault::Join`, which leaves the streams joined), with the cold requests withheld so only the abort can end the cold waits before their deadline; cancellation mid-wait is the cold decode imports' wait on withheld requests; the abandoned-readback case is S2b's, extended with a copy-stream hold. The S2c review leftover: `cancel_and_drain`'s comment now states that cancel and abort make no HIP call and that each drain binds its own stream's device, so the last drained helper's device is current afterwards; every helper call that issues HIP work binds its device, and the one Program site that constructs a HIP object on the current device (`verify_expert_residency`'s registration) now binds the hot device first. The Opus review of the S2d diff led to: the hot seal checked through the hot import's own wall-clock stamps (`ExpertHelper::import_wait`) instead of host time, which the held writer alone would satisfy; the readback case no longer asserts that the cold copy overlaps the held hot one, which depends on the HIP runtime's mapping of the instances' streams onto hardware queues; the hot helper's cleanliness re-checked after the final refusal. | Qualification-only holds on one instance in the style of `BulkCopyFault::Hold`: held import, delayed publish, held response. | CPU gate as S2a. GPU, on two instances: response after the hot helper's next layer, cold-only deadline expiry, cold launch failure after graph A, hot seal mid-copy at 48 or more columns; each poisons the round and drains both. The cold import cases (cancellation mid-wait and leader failure mid-wait, V2) need S3's `Mapped` import and move to S3 (Op level) and S4 (round level). Never racecheck cross-device tests. Opus review before GPU. | — |
| **S3** Ops. **Ready to implement.** | Partition with owner bitset and per-helper VRAM panels; per-helper-CTA publish and acquire; two-partial decode join; `ExpertImportRoute` in both views; cold `Mapped` import at every width with one polling leader; wire v5 counted prefill header; cold device-counted prefill (compaction, import, grouped Op with device count, mapped response, core counted landing, three-input prefill join). | Exact oracles for the two-partial decode join and the three-input prefill join in the documented order (including absent partials and −0, an empty hot layer and an empty cold layer); cold import flag on every exit path and grid ≤ 25 CTAs; FP64 oracles for per-helper restrictions at T = 1, 4, 20, 48, 72, 96 and prefill 49–4,096 rows, all-local, all-hot, all-cold and mixed; byte-exact cold import against the published rows, beside x4 copy loops; compaction exactness; one-helper dispatch bit identity; memcheck and racecheck of the CUDA Ops. **Round-trip check:** the cold prefill round trip at 4K with 2% and 10% rows is shorter than the hot round trip measured beside it, else stop (§6 fallback). Prefill cold row share measured from the route census. | — |
| **S4** Forward and scheduler. **Ready to implement.** | Decode, verify, split and prefill rounds with two helpers; begin, finish and cancel; graph seams; memory report. | On two instances: graph/eager exactness; `pipeline-check`; teacher-forced decode panel (two helpers, one helper and CUDA-only against the study reference, within the route floor, criterion of §5.2 frozen before the run); prefill-mode panel; state and tier exactness; Engine real suite `--with-helper` with two instances; short needle suite; one-helper fixed-work overhead check (C1 K5, C8 K3; within ±0.3%). | — |
| **S5** Mirrors and adaptive residency | Mirror domain over both banks, staging per helper; `Owner` side; directory locations hot and cold; hot ↔ cold exchange with host-mediated cross-device sequencing; owner-bitset device check; per-link copy budget as time (two helpers only). | Simulated-device executor tests; CPU replay of `movement_replay.py` with two helpers; on two instances, the RM correctness plan (§17.6) extended to hot ↔ cold, with an injected owner/bank-table mismatch; `adaptive` with one helper unchanged. | — |
| **S6** Real two-card qualification | Hardware-only gates: portable registration across devices, visibility and the startup error, roles on the real topology, nonce exchange, mailbox fuzz beside copy loops on both links, Engine suite, needle battery 8K–260K, per-device registration cost. Then serve step 1 against mode B (one helper on card 2) on the same host, alternating blocks, with `round-timing`, per-link copy time, uplink busy time with the cold helper idle, hot prefill round-trip inflation, cold overhead at C9–C12 (F11) and route-profile telemetry; repeat the x16 baseline cells in mode C. | Correctness gates pass. **Same-host falsifier (F10):** against mode B, C1 improves by at least 0.7% (predicted +1.5%) and C8 by at least 2% (predicted +4.6%). **Measured poll floor (F2):** report the per-class minimum 5090 wait and restate §9 with it. | card 2 |
| **S7** Retune and close | Retunes measured on the x16 or chipset links (F8): DFlash K rows with a helper by a short fixed-arm sweep at C3 and C4 (then the rest from the speculation log), the `Split48` DMA threshold of the hot import, the split-round rule; copy budgets per link at the measured rates (F9). Remove the two-instance test mode (question 4); move stable content into the active documents and AGENTS.md; delete this plan. | Each retune is a paired fixed-work or serving A/B within the time budget. Doc review and `git diff --check`. | card 2 |
| **P1** (optional, prefill only) 5090 prefill copies off the compute stream | Issue `expert_mailbox_cuda_prefill_publish`/`_acquire` copies and kernels on a transfer stream joined by event, so they overlap the next sub-chunk (F1). | Measured first: 16K and 64K prefill A/B; decode unchanged. | card 2 |

- **The S2 split.** Placement is planned per helper today (`ExpertHelper::Impl::plan_with_registration`,
  called by `place()` through `plan_expert_helper`), and helpers exist only inside Program, so the
  set must first own placement before shared ranges and coordination can be built on it: S2a
  (placement), S2b (shared ranges), S2c (coordination), S2d (holds), each with its own CPU gate,
  Opus review and GPU gate. S1 could not report the P loss count of §4.1: it depends on the second
  helper's 5090 buffers, which first exist in S2a's two-instance startup.
- **S2 status.** S2a–S2d are implemented and pass their CPU gates; **S2 is complete** pending its
  GPU gate, which runs as one queue in the HIP tree (`/build/dual-helper`, container
  `ninfer-builder-dual-gpu`) with `NINFER_QWEN3_8_FLASH_NEXT_WEIGHTS`,
  `NINFER_QWEN3_8_FLASH_NEXT_NGRAM_TABLE` and `NINFER_QWEN3_8_FLASH_NEXT_HELPER_PCI` set, under both
  GPU locks; `T` is `tests/ninfer_qwen3_8_flash_next_engine_real_test`. No case is racechecked
  (cross-device):
  1. One-helper bit identity against a `da9536d67` base build:
     `src/targets/qwen3_8_flash_next/ninfer_qwen3_8_flash_next_parity --mode lanes-check --artifact $W --ngram-table $N
     --expert-helper-pci $PCI`, then with `--expert-residency adaptive`, on both builds (lanes-check
     compares graph and eager itself); outputs equal (S2a, S2b, S2c).
  2. Two-instance startups (S2a–S2d), each ending in the refusal line:
     `T --helper-two-instance-startup` (static; cold-launch end; narrow 64K: placement, P loss
     count against a one-helper start at the same shape, round cases);
     `T --with-helper --adaptive --helper-two-instance-startup` (adaptive: readbacks with the held
     abandoned readback, round cases); `T --helper-two-instance-startup cold-deadline`;
     `T --helper-two-instance-startup cross-abort`; `T --helper-two-instance-startup cold-launch
     wide` (48-column rounds: the hot seal mid-copy; its complement must fit both 14 GB budgets).
  3. Mailbox suite and word-atomicity fuzz (S2b): `tests/ninfer_expert_mailbox_test` (all modes)
     and `ctest -R ninfer_expert_mailbox` in the HIP tree.
  4. The one-helper Engine real suite in `adaptive` (S2b) and `--helper-smoke`
     (`ctest -R ninfer_qwen3_8_flash_next_helper_real_test`).
  The teardown-retention gate of S2b needs an injected drain failure, which arrives with S4.
- **Testing before card 2.** S2–S5 complete on the current host. The two-instance mode uses a fixed
  14 GB bank budget per instance (§8.3) and shapes whose complement fits both: the 64K shape
  (complement 26.1 GB: hot 14 GB, cold 12.1 GB) or an explicit fixed P budget. It never exercises a
  host tail with two helpers, which the product cannot reach; §4.2 step 3 still fails startup on
  overflow. Roles use `ordered` in this mode, since both instances report the same path.
- **Not testable before card 2:** portable registration for two devices; the x8 links and the
  shared chipset uplink; concurrent upload rates; power and thermals.

## 12. Risks and open questions

Risks:

- **The decode gain is about +1.2% weighted against today**, and about +2.0 points against mode B
  on the same host. C1 is 5090-bound (busy 10.1 of 10.8 ms); a second card adds only tail removal
  there. The investment also pays in prefill at high KV fill, in about 5 GB of pinned host RAM,
  and in later idle-lane eviction.
- **The halved 5090 link** costs every mode: CUDA-only decode 1.2–1.7× slower per round at C2–C12,
  one-helper mode about −0.8 to −1.4% weighted, prefill copies twice as long (M10, F1, F7).
- **Bifurcation signal integrity.** Either x8 half may train at Gen4 or log errors (S0 stop rule).
- **Uplink sharing.** The cold helper's packets and copies share the chipset uplink with the
  SN850X; the copy budget and S6 telemetry bound it.
- **Two HIP devices in one CUDA process.** Portable registration of CUDA-pinned memory on two devices,
  two MES queues, and an amdgpu reset on one card (seen on 11-19 after a cross-device racecheck) may
  wedge both cards. Recovery needs root or a reboot.
- **Cold prefill rate.** The device-counted route's mapped rates at prefill sizes are unmeasured
  (S3 round-trip check).
- **Placement-dependent numerics grow.** A token's output depends on which of two helpers serves its
  routes; the class is today's, with one more BF16 export rounding.
- **Stale tables.** The DFlash K rows, split rule, `Split48` threshold and one-helper tail weight were
  tuned at x16 (F8); S7 retunes them.

Questions:

1. Closed: the layout is fixed by the user (§2).
2. Lock protocol: does one R9700 lock cover both cards, or does card #2 get its own lock? Serving
   needs both cards exclusively.
3. Closed: no KV on a helper (§9.4, F-review §3).
4. Keep the two-instance test mode after S6, for regression runs while one card is busy, or remove
   it as planned?
5. Accept two BF16 export roundings (per-partial envelope of §5.2), judged by the route-floor panel?
6. Closed by S7: K rows at C3 and C4 by a short fixed-arm sweep, the rest from serving telemetry.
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
| H4 | Replica bit and slot go stale under movement | Step 2 is dropped (§10); its invariants stay recorded there for a reopening. Step 1's analogue is the owner-bitset check (N7). |
| M1 | F ↔ S move serves a hot record from mapped RAM | Hot ↔ cold exchange stages the promoted record while it stays durable; only the demoted record passes through RAM (§7). |
| M2 | Ungated copies on x4 slow the slow helper | Per-link budget: one in flight, only after an idle boundary, bytes per epoch, one budget for a shared uplink; per-epoch copy time reported (§7). Replica churn draws on it (§10). |
| M3 | Free-slot reservation oversized; replica count | No bank free slots; `K_c` slack only; replicas about 13,700 (28.2 GB); one-helper layout untouched (§4.2, §10). |
| M4 | Test mode at 1M contradicts the algorithm | Test shapes whose complement fits two fixed 14 GB test banks; overflow still fails; no two-helper tail path (§8.3, §11). |
| M5 | Symmetric two-instance timing misses ordering bugs | Fixed 14 GB bank budget per instance with foreign-use attribution (sequential construction alone does not separate the windows); qualification-only holds on one instance covering the step-1 paths (cold cancellation mid-wait, cold launch failure, hot seal at 48+ columns); byte-exact import fuzz beside copy loops (§8.3, S2a, S2d, S3). |
| M6 | Shared-region wire underspecified, extra round trip | Per-helper request copies in both steps; v5 only after a measured A/B (§10). |
| M7 | Mixed logs; routes per token; missing 5090 prefill legs | One log per class; 2.6–3.5 routes per token (factor 1.6–1.8); 5090 legs in every prefill round trip (§9). |
| M8 | Envelope per partial; exact join oracle | Bound 2^-9 · (\|h_hot\| + \|h_cold\|) plus final rounding, frozen before S4; join checked exactly (§5.2, S3). |
| M9 | Cross-helper begin, finish, watchdog | Partial begin cancels and drains; a join fault aborts the other mailbox first; watchdog disarms after all words of both; tested in S2c (§5.3). |
| M10 | Bifurcation regresses the default path | Applies: the user fixed the bifurcated layout. Outputs stay unchanged; CUDA-only decode is 1.03–1.72× slower per round (measured Gen4 x16 against Gen5 x16 table), one-helper mode about −0.8 to −1.4% weighted; S0 records CUDA-only C8 and a tier restore on the split host (§2, §12). |
| L1 | One-helper identity needs explicit gates | Listed in §3.4; S1 identity covers `static` and `adaptive`. |
| L2 | Prefill request set must be static | A helper gets a layer's request exactly when it holds a record there in the round's snapshot; `begin_prefill(0)` otherwise (§6). |
| L3 | P loss count; lock statement contradiction | Cold prefill uses one 21 MB counted landing, so P loses about 35 F3 records (S2a reports the count); §11 no longer asserts the lock answer (§4.1, §11). |
| L4 | Wait gate floor and scope | The wait gate is removed from this plan; today's P ↔ H gate stays. If revived, it uses the 15 µs floor and per-class weighting (§7). |
| L5 | Second graph launch on the host path; redundant staging | Cold graph launches after graph A (§5.3). Staging stays per helper: sharing it loses the per-helper drain state (delta N3). |
| L6 | Missing AGENTS.md host-pool sentence | Added to §3.3. |

Alternatives review (`out/sol/dual-helper/review-alternatives.md`):

| Item | Resolution |
|---|---|
| Do not bifurcate the 5090 slot | Superseded: the user fixed the bifurcated layout (§2); its costs are in §2 and §9 (M10). |
| Second card on the CPU M.2 port or the chipset | Superseded by the fixed layout. The role rule and its tests still cover a chipset-shared pair (§3.2, S1). |
| Test the riser first with R9700 #1 | Replaced by stage S0b: one helper on card 2 (mode B) as soon as it passes the link gate. |
| Two steps: durable copies first, replicas only if C2–C4 wait remains | Step 1 only; step 2 dropped on this layout (§10). |
| No arrangement makes C1 materially faster | Agreed: C1's only gain is tail removal (§9.2, §12). |
| Leave the card out rather than bifurcate if neither layout works | Superseded by the fixed layout. |
| x8/x4/x4 with both helpers on CPU lanes | Rejected with bifurcation: same 5090 penalties. |
| Give the freed 5 GB of pinned RAM to the n-gram tier | Not adopted: the serving configuration keeps the n-gram tier at 4 GiB; the freed RAM stays free. |
| n-gram tier in helper VRAM; P off the 5090; DFlash drafting on a helper; three-side balance at C1 | Rejected for the reasons given there (gfx1201 gather and contract change on the same uplink; about −15% at C1; no overlap window; C1 already at the balance point). |
| Layout C prefill about −1 to −3% at low fill | Superseded: one layout; prefill per mode in §9.3. |
| Correction 1 (role detection) | B1. |
| Correction 2 (mixed logs) | M7. |
| Corrections 3 and 4 (CUDA-only and one-helper on a split slot) | Apply: 1.03–1.72× CUDA-only, mode A −1.4% weighted (§2, §9.2). |
| Correction 5 (31 µs fixed part does not halve) | Part of the step-2 estimate behind dropping step 2 (§10). |
| Correction 6 (C1 packets latency-bound) | Applies: C1's x8 request and response cost is taken as about 0.02 ms, not 0.03 (§2). |
| The 5090-bound slack stage (old S8) | Dropped: the one-helper stage-4a A/B lost 1.8% at C8 with the same kind of shift, and C1 has no convertible work. |

Delta review (`out/sol/dual-helper/review-delta.md`, of 11ed07625):

| ID | Finding | Resolution |
|---|---|---|
| N1 (HIGH) | Roles resolved after the graphs that bind them are captured; the probe allocates inside the helpers' sampling windows | Roles come from sysfs before any `ExpertHelper` is constructed and before capture; the role is a constructor argument choosing the import route and prefill protocol; the tie probe is dropped (§3.2, §8.3). |
| N2 (HIGH) | Two instances on one card fail the helper's own VRAM accounting | Fixed 14 GB bank budget per instance; the set samples the device around each instance's steps and hands each the other's deltas as foreign use; S2a gates on a passing two-instance startup at 64K (§8.3, §11). |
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
| L4 | "Cold seal mid-copy" tests an absent path | Replaced by a hot seal at 48+ columns (S2d) and a cold import that sees cancellation mid-wait (S3, S4). |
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
| V2 | Cold import VRAM flag needs a handoff on every exit | Leader writes the flag on every exit (count 0 on SKIP, failure, cancellation, deadline); value carries sequence and layer; agent-scope acquire then system acquire fence before payload loads; grid at most 25 CTAs; leader failure mid-wait in S3 and S4, which bring the cold import (§5.1, §11). |

Bifurcated-layout review (`out/sol/dual-helper/review-fable-bifurcated.md`), ranked changes and
findings:

| ID | Finding or change | Resolution |
|---|---|---|
| Change 1 | Measure the x16 baseline before the split | S0 prerequisite, run by the orchestrator into `out/sol/dual-helper/x16-baseline/` (§11). |
| Change 2 / F12 | Rewrite the premise and numbers for the one layout; reinstate M10 | §1, §2, §3.2, §8.3, §9 and §12 rewritten; M10 row reinstated. |
| Change 3 / F5 / F6 | Link gate on both x8 halves with a Gen4 stop rule; re-read addresses and UUIDs; log the 5090's link | S0 gate and stop rule; addresses and UUIDs re-read in S0; 5090 link line at startup (§2, §8.3, S2b). The S1 role tests include the bifurcated tree (two Gen5 x8 root ports, 2,560 against 640). |
| Change 4 | Bring up one helper on card 2 first | S0b, mode B, which is also the S6 baseline (§1 item 9, §11). |
| Change 5 / F3 | Step 1 only; drop step 2, R1–R4, G2; close question 3 | §10 dropped with a reopen condition; question 3 closed (§9.4, §12). |
| Change 6 / F2 / F10 | Same-host falsifier and measured poll floor | S6 gates: C1 ≥ +0.7% and C8 ≥ +2% against mode B; per-class minimum 5090 wait reported and §9 restated with it. |
| Change 7 / F8 / F9 | Retunes; copy budget as time | S7 retunes K rows (fixed-arm sweep at C3, C4), `Split48`, split rule; §7 budget is `link_copy_budget_ms` per link at its measured rate. |
| Change 8 / F1 | 5090 prefill copies serial on the compute stream | Counted per sub-chunk in §9.3; optional measured-first stage P1 (§6, §11). |
| F4 | Baseline disappears with the split | As change 1, and the baseline cells are repeated in modes A, B and C (S0, S0b, S6). |
| F7 | One-helper identity is bit-exact but not speed-neutral | §1 item 2 and §12 state the speed cost; §3.4 identity gates stand. |
| F11 | Cold lookups exceed the tail misses | Cold traffic is between misses and lookups (2.4–6.1 routes per C1 round, up to about 130 at C9); S6 checks the 0.02 ms overhead at C9–C12. |
| KV question | KV on an R9700 | No: live KV stays on the 5090 and a helper-VRAM tier never beats the RAM tier; indirect KV effects recorded in §9.4. |

S1 code review (`out/sol/dual-helper/review-s1.md`):

| ID | Finding | Resolution |
|---|---|---|
| M1 | `auto` with fewer than two addresses accepted silently | `std::optional<ExpertHelperRoles>` in `EngineOptions`, the CLI and server options and every validator; any value with fewer than two addresses is rejected (§3.1). |
| M2 | Roles resolved after the shell load | The role rule moves to `targets/expert_helper_roles.h` in host admission (`validate_expert_helper_option`), which returns the assignment before the model load; Program receives it in `ProgramOptions` (§3.1, §3.2). |
| M3 | AGENTS.md describes an option that only fails startup | AGENTS.md keeps the one-helper text until two-helper execution exists (§3.3); the CLI, serving and helper documents describe the startup-validated option. |
| L1–L5 | Unsigned underflow of the P bound, `tier()` guard, unused role enum and `cold` field, deliberate bank-order rule, include order, repeated parity flag | Bound saturates at 0 with its own message; `tier()` checks the cold mask; the enum is dropped and `cold()` derived; header sentence on the order rule; includes sorted; the parity tool rejects a repeated `--expert-helper-pci`. No test of the dropped `helper0` token is added (deleted compatibility); the untracked `residency-4a` tables keep it for that stage's base binary. |
