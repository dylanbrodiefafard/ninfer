# DeepSeek 1214 decomp: per-record IQ codecs

**Phase 1 design for candidate 4 and later.** Candidate 3 keeps native MXFP4 upgrades only.
Mixed-codec GPU qualification is scheduled later in the week, not Sunday. The
[correctness](REVIEW-mixcodec-correctness.md) and [alternatives](REVIEW-mixcodec-alternatives.md)
reviews govern the implementation through the dispositions below. This plan does not choose which experts to
promote, demote or restore, or claim a task-quality improvement.

## Decision and constraints

Keep the existing `.ninfer` container, `iq-lane-tiles-v1`, target identity and
`--expert-profile decomp`. Add an explicitly marked decomp object set with homogeneous plane
pairs and a per-record codec pair **derived at bind time**. Preserve the canonical cal1 core and
code objects verbatim; a decomp overlay can replace a core record but cannot remove its router
row. An extra may be restored or dropped. Only selected marked decomp changes execution;
1017, unprofiled 1214, cal1, code, legacy decomp (including its MXFP4 overlay), and the DSpark
expert path retain their current placement, allocation, graph, numerical and cache-identity
behavior. A marked artifact still defaults to code if present, otherwise cal1. No new CLI
knob, runtime recoding, mixed-codec adaptive residency, flex mirrors or host tail. Keep the
existing two static helpers, topology checks, requested KV capacity and Hot mirror floor.

At H=5120 and I=2304, an entire record with matching gate|up and down codecs is 7,741,440
bytes (IQ1_M), 9,123,840 (IQ2_XXS), 10,229,760 (IQ2_XS), or 18,800,640 (native MXFP4).
Gate and up share a codec; down can differ. Budget the *difference from the replaced pair*
(or the full record for a restore), not half a native promotion: IQ1_M/IQ1_M → IQ2_XS/IQ2_XS
adds 2,488,320 bytes versus 11,059,200 for a native promotion. That is a payload comparison,
not a promise about admission in 96 GB: per-card reserves, KV, mirrors and load balance decide
what fits. A record goes on any card whose Op reads both its codecs; MXFP4 needs gfx1201 kernels to
leave the 5090.

## Object set and binding

Use `text/routed_experts/decomp_codec_inventory_version`, a `[1]` contiguous-le I32 tensor with
value 1. Its presence selects the new decomp schema across all 40 layers. Keep the existing
`router/decomp/{rows,gate,bias}`, `decomp_extra/source_ids` (all logical extras if nonempty), and
Hot mirror floor (contiguous-le I32 `[2]`). They retain their descriptors and meaning. The
marker alone discriminates the schema, independently of profile selection. `rows` remains sorted by source ID
and identifies `(source_id, logical physical_slot, router_row)` as today: core slots first, then
extras, independent of the physical plane that holds the selected bytes. True width is 192–320;
router stride remains 224 or 320. Do not introduce per-codec routers or renormalize top six
within a bucket.

Under each `text/layers/<layer>/routed_experts/decomp_extra/codec/<gate_up>-<down>/`, use
`source_ids` (`[n]` contiguous-le I32, sorted and unique), `gate_up` (`[n,4608,5120]`) and `down`
(`[n,5120,2304]`). Use fixed lowercase slugs `iq1_m`, `iq2_xxs`, `iq2_xs`, `mxfp4`; the lane-tile
tensors have the exact corresponding numeric formats. Allow every pair of codecs. Omit empty
buckets. Every extra occurs in exactly one bucket (even with the
layer-default pair); a core row with no bucket uses the inherited cal1 planes, and a core row
in a bucket replaces both inherited planes. A core entry with its inherited pair is redundant
and invalid; restoring that pair means selecting the inherited bytes. A pair with only one
changed codec still owns both planes; the packer may copy the unchanged plane exactly. No
legacy IQ extra planes or `native/` overlay in a marked decomp. The on-disk bucket is the codec
tag; no second tag array, variable-length blob, padding to the largest record, or per-expert
tensor descriptors.

In `tools/convert/deepseek_v4_1_flash/profiles.py`, keep `profile_specs` for the incumbent
object set. Add explicit mixed specs and a validator used by pack and DSpark closed-inventory
assembly. In `impl/load/model.cpp` and `expert_inventory.h`, validate the marker, canonical 1214
core, full 40-layer directory, router descriptors and padding under existing rules, pair names
and both descriptors, sorted active members, exact extra coverage, and no duplicate membership,
unknown objects or schema hybrids. This validation runs even when decomp is not selected. Resolve
selected mixed rows to a typed source (inherited layer or bucket, tensor slot, pair); derive a
dense active-row pair table from those references, not from router data. Make the typed file
reference the common source for streaming, sizing and dispatch. Keep legacy selection and
materialization unchanged. Update the affected artifact/layout authorities with implementation.

For the marked decomp SSD identity, include the marker, decomp router and directories, codec
plane descriptors and bytes plus the inherited core tensors. Hashing whole core tensors is
conservative (an overridden core slot can cause a harmless cache miss) and avoids a new generic
rank-three slicing contract. Keep existing dense/DSpark selection and Engram/prefill/layout
identity rules; omit the placement-only floor. Exclude the marker and all mixed objects when
selecting cal1 or code, so their existing identities do not change. No change to RAM/SSD images.

## Startup placement and byte transport

`ExpertPlacement::plan_decomp_placement`, `RankedExperts`, ownership offsets and
`runtime/expert_offload/expert_model.h` currently derive IQ bytes or part boundaries from the
layer. For marked decomp, pass row-indexed descriptors through the solver, primary address
table and `ExpertHelper::place`/custom-bank upload. With full-model prior counts joined by
(layer, source ID), keep ranked search but use exact record-byte prefixes and hit-weighted
read-byte prefixes; preserve the full distribution when filtering out primary-pinned native
records, include their reads in primary service and debit their bytes before IQ packing.
Stock peer mirrors by service relieved per actual encoded byte and charge exact bytes against
the destination. Check budgets and Hot mirror floor at real KV capacity, with no automatic KV
shrink, padding all slots to the largest size, or silent expert drop. Use exact-byte deltas for rank bands, Cold suffix capacity and slope, and the final emitted
layout. Prefill service uses all durable bytes amortized over a sub-chunk, not prior-weighted
bytes. The Hot floor reserves capacity; it is not a target for stocked bytes. A ranked-search
failure is a policy rejection, not proof no feasible assignment exists.

Fund primary workspace before `Forward` allocates it. On each physical helper, establish a
reserve envelope with the maximum mixed schedules and scratch for every served geometry,
including fused import and completion. Measure peak with all resident geometry graphs and
warm-up resources; destroy provisional graphs before exact capture. Solve with the measured
reserve, including immutable device tables. Capture and warm the exact final side/layer/phase
schedules with empty banks, then re-sample bank capacity before allocating/uploading banks.
The driver may release freed provisional graphs late, so a mixed helper's reserve includes
16 MiB (`kGraphRebuildReserveBytes`) that only this difference may use. Reject cleanly, with
both free-memory values, if the shortfall is larger or the exact ledger no longer fits. Do not recapture a larger graph after allocating banks or charge legacy profiles for
mixed resources.

Charge each newly open projection class and the helper epilogue transition in both the owner
and mirror-placement objectives. Compare the exact-byte ranked plan against a codec-local
move/exchange pass using the per-layer maximum busy time, exact fit and fixed-launch deltas.
For mirrors, prefer already-open classes when their net benefit wins; a new class must pay
for itself in expected relief. Launch cost is separate from read service and wire/queue cost;
never force homogeneous placement or discard durable records to avoid opening a class.

Keep two upload parts (`gate|up` at zero, `down` after that record's gate|up plane); every base
stays 256-byte aligned. Extend the existing plane-run streamer: build a slot-to-active-index map
per bucket and omit overlaid core slots. Copy once to the durable address and to any startup
mirrors, with the same bytes and pair everywhere. Helpers hold the router-indexed address table
and immutable codec metadata in VRAM. Construct side/layer launch lists from all records *eligible*
on that side (durable or selectable copy for decode/verify, durable for prefill), not just what
startup traffic happened to route. Publish before capture and keep addresses stable for graph
lifetime. `Program` route read-byte reports and P5 stocked-copy replay/readback must resolve the
selected record and original byte ranges, not multiply row counts by a layer stride.

For decode/verify mirror selection, keep one durable assignment and the directed-prefix
search in `iq_pair_round_partition.h`. The marked route must sum service for *distinct active
records*, using the per-record read cost on source and destination; moving one adjusts both
sums. Keep compact-column union/degree accounting and first-packet service. Price the actual
startup-fixed launches as unconditional side/layer overhead (even on Skip), separate from the
first-packet cost, which vanishes at zero reach. Use nonnegative integer nanoseconds, round
fixed costs to nearest ns, ceil byte/column service, and use 64-bit sums/products for mixed
scores rather than the incumbent 32-bit bound. Bound each host-supplied fixed term and each
per-record/per-column rounded service term by UINT32_MAX; at most 320 distinct records and
4,096 columns per side bounds the sum well below UINT64_MAX. Changing the assignment changes
job work but not the launch list. Keep the existing
wire-delta candidate ordering for the first implementation, and compare the predicted winner
with a CPU oracle for the same prefix search. Preserve tie order and exact one-side coverage.
Do not approximate mixed weights with the layer-default codec in the fused narrow router or
standalone wide partition. Prefill still uses durable ownership only. Do not change the legacy
cost path.

## Dispatch: reuse the projection kernels, not the whole Op per bucket

| Device and phase | What already exists | What mixed dispatch must add |
| --- | --- | --- |
| RTX 5090 decode and verification | `iq_clamped_experts.cu` independently specializes gate/up and down for IQ1_M, IQ2_XXS and IQ2_XS; 4- and 8-column jobs through T=48 and wide from T=49. Its native overlay already writes disjoint original route slots and merges once. | The current grouped call takes one IQ pair/one down offset plus optional native, not arbitrary codecs. Partition grouped jobs by projection codec and look up the record's down offset. Use the same local ownership mask for grouping and merge. |
| RTX 5090 prefill (full and replay) | `Forward` calls the same Op with the wide kernels at prefill sizes up to 4,096; short tails can use narrow kernels. | Use the same codec grouping at these extents; do not run the router or recompute the shared expert per group. |
| gfx1201 decode and verification | `iq_clamped_experts_helper_mixed.hip` independently selects each IQ projection for its Simt/W8/wide item shapes. `expert_helper.hip` uses fused import/group below the 48-column launch boundary and staged import/group from 48 (Split48 request DMA at or above 48). | Both routes pass a single `bank.codecs` and the down kernel currently reduces, writes BF16 and signals at the end of that call. Make mixed projection launches write contributions only and publish exactly once after the combined reduction. No helper MXFP4. |
| gfx1201 prefill (full and replay) | The DMA ring calls the same staged helper Op, up to 4,096 columns. | Use the same mixed staged grouping and one final BF16 result, then retain the existing compute-event/export ordering. No new prefill windows or mirrors. |

**Grouping plan.** Count/scatter the accepted routes once, preserving the CUDA job tile and
HIP item-cap policies. At routed extent T, top-k K, eligible record count E, and job/item cap C,
each list needs at most `min(T*K, floor(T*K/C) + E)` entries. Compute checked prefix sums within
that bound; both lists together need twice that metadata, not one full allocation per codec.
Each fixed bucket grid uses its own eligible E bound and exits before loading any item or
staging codec tables if outside the actual device count. At the mapped-width limit, validate
fused importer static plus dynamic LDS against the device and account for the exact grouping
scratch before bank admission. Store the sorted activation positions once, per expert. Build two compact
job lists from the same per-expert counts: one bucketed by gate|up codec, one by down codec.
The lists reference the same job/item range in sorted positions, so `h` produced by gate|up is
read at the same positions by down regardless of job order. Keep `h` and contribution storage
single-copy, and bounded metadata proportional to the existing job bound, not `codecs × T × H`.
Use the expert's row tag or a down-plane base in each down item: for a single down codec, gate|up
byte sizes can still differ. Gates precede downs and all downs precede the final merge, with
stream/graph edges (no PDL for the mixed fan-in); do not race scratch reuse or
mapped response writes. Instantiate the mixed scheduling/epilogue separately from legacy
kernel paths, reusing the codec-specific projection bodies. Preserve existing CUDA FP32 narrow
and BF16 wide contribution profiles and helper FP32 contributions. Keep native as another
primary projection bucket, not as a second local sum.

Capturable dispatch uses the startup side/layer/phase codec sets, not a device-to-host route
count. Schedule one gate|up launch per eligible gate/up codec and one down launch per eligible
down codec; a captured launch whose device job count is zero does no projection work, but is
not free. Use per-bucket device counts/bases and conservative fixed grid bounds derived from
column extent and eligible expert count. Import/group once per helper packet. On gfx1201,
separate contribution-only down from the incumbent in-kernel counter/merge; one final kernel
reads active entries in original slot order, writes +0 for empty in-range rows, leaves rows
beyond the compact count alone and rounds the whole local sum once to BF16. Signal the original
sequence/status once, after the merged payload is globally visible (initially use the existing
stream-ordered mailbox publish). Reset every bucket count on Skip/failure; acknowledge the
original status without reading stale payload or leaking an earlier packet. Update warm-up to cover the actual mixed launches and all served
shape classes, including the fused import and completion; do not prime just a representative
layer pair. Choose per side, layer and phase at startup: one pair with a common down offset uses the
incumbent schedule and epilogue even in a marked artifact. The homogeneous/native primary
schedule is also eligible if the eligible IQ portion uses one pair and the native overlay
matches its requirements. Warm and reserve only the schedules actually installed after the
envelope check. Keep packet IDs, masks, geometry, DMA threshold, compact column maps, timeouts and
poison/drain contract unchanged. Do not compute separate BF16 helper answers and add them.

Keep the primary router-slot merge and existing cross-device rounding/addition boundaries:
mailbox decode/verify adds Hot then Cold before Shared; pair DMA prefill adds Hot before Shared
and Cold after Shared. Full and replay still use the current round boundaries and independent
replay-tail DMA round. No scheduler, Layer/Program recurrence or DSpark logic changes.

## Record-swap pack handoff

The max-c2 worktree's `out/tmp-vw/C3-PACKS.md` specifies the W0 seal, not a swap CLI or an
existing pair-map schema. The contract below extends the checked-in
[quantization-damage plan](deepseek-1214-quantization-damage.md); the max-c2 pack owner owns
CLI orchestration. No private calibration inputs are required to implement the interface.

The pack-owner entry points are `read_pair_map(path)` and `assemble_mixed_decomp` in
`tools.convert.deepseek_v4_1_flash.mixed_decomp`. Pass the opened, audited legacy W0 artifact,
parsed sparse map, protected IDs, frozen durable-byte ceiling and source/calibration/encoder
identities. Provide `restore_router(layer, source, part)` for the exact canonical BF16 gate or
FP32 bias row when a source was absent from W0. Provide
`supply_plane(layer, source, part, codec)` returning one encoded lane-tile plane and its
provenance (including donor/recipe identity); `part` is `gate_up` or `down`. The packer copies
same-codec W0 planes itself under frozen inputs and does not call the supplier for them.
The CLI must reject an input audit or provenance mismatch before exposing a supplier and must
not use this splice interface when changing the recipe of a reused plane. Assembly validates
before publishing a new path and returns the selected plane digests and campaign byte ledger.
It does not perform the canonical-source audit or certify GPU admission.

* Use a sparse JSON object keyed by canonical decimal `layer:source_id` (no leading zeros).
  Omitted keys retain sealed W0 selections. Values are `inherited` (core only, frozen cal1
  bytes), `dropped` (extras only), `native` (both source MXFP4 planes), or exactly
  `{"gate_up":"<iq slug>","down":"<iq slug>"}`. An explicit inherited pair for a core resolves
  to `inherited`; it is not a same-codec refit. Reject duplicates, out-of-range IDs, inactive
  drops, protected drops and any request violating the sealed fit policy or router width.
  Resolve against W0 before diffing and share resolution and canonical object order across both
  pack modes. A format-only W0 conversion copies only active extras and core replacements
  into buckets, with inherited rows referencing existing core planes; dense/DSpark/core/code
  objects remain byte-identical. This is a same-content control, not a quantization run.
* Diff by source ID and resolved pair, not packed index or bucket offset. Copy both encoded
  slices for unchanged records, even when neighboring records move buckets. A changed pair
  uses bytes from a provenance-matched donor or deterministically encodes only changed planes
  directly from the source weights and the frozen record-local imatrix rows. Never transcode
  an old IQ payload into another IQ codec. An unchanged plane may be reused only with the same
  input and encoding recipe; core fallback always means the original cal1 bytes. A restore
  supplies both planes; dropping an extra removes its rows and payload. Regenerate logical rows,
  router gather/padding, bucket IDs and manifests as required by the new selection.
* Re-audit c2's sealed collection against its own freeze/keep/overlay and the canonical
  checkpoint. Verify and rebind any HDD payload-copy receipt before reading source bytes.
  Resolve frozen imatrix rows by source ID in the c2 order. An IQ request without sufficient
  rows needs a provenance-matched donor or explicitly approved calibration; otherwise reject
  (an independently requested native restore may use source native). The layer-prior-only
  IQ2_XS diagnostic is not production calibration. Bind reuse and all intermediate cache keys
  to checkpoint/source, projection/source ID, codec/layout, encoder version/options and
  calibration recipe including the rows or their identity, not just directory/layer/shape.
  The receipt binds sealed W0, donor seal(s), freeze, overlay and imatrix digests, and any
  canonical-source/copy receipt. The campaign ceiling is distinct from three-card admission. A new keep may change calibration; default swap experiments intentionally
  freeze those inputs. Do not claim byte identity to a fresh re-calibration. If inputs change,
  explicitly invalidate every affected reused plane, or refuse the swap. Receipt: old/new pair
  or dropped, both encoded-plane digests, source/donor or encoder provenance, payload byte deltas
  and budget admission. Only selected payloads belong in the product artifact.
* For one representative candidate containing a core promotion and demotion, an extra restore
  and drop, an IQ pair with one changed plane and a native replacement, verify against a clean
  pack that independently encodes from the same frozen inputs in canonical object order, with
  no shared splice slices or intermediate cache except inherited cal1 bytes. Compare exact object descriptors and
  payload bytes (full files too when canonical framing/provenance is the same). Verify unchanged
  records and companion/profile objects against W0 and test reverting a swap. Time repack I/O
  and encoding separately; retain the pack campaign's under-30-minute iteration target as a
  measurement, not a guarantee. An approximately 85 GB base is still read twice and the artifact written to
  the media pool; changed-plane-only encoding does not make total I/O delta-sized.

## Qualification sequence

1. **CPU exact tests.** Converter ↔ binder fixtures at both router buckets, positive mixed/core
   fallback cases and real corruption cases (wrong pair/shape, overlapping or missing covered
   ID, orphan object, out-of-width route directory, unknown marker). Validate DSpark append and
   cache identity isolation. Check exact per-plane/record sizes, mirror bytes and no-tail budget
   fences against an independent ledger; a CPU oracle covers distinct-record mirror pricing,
   compact columns, ties and one-side coverage. Compare exact masks for both the fused publisher
   and standalone partition, including loss of the last compact column and a larger record
   changing the best prefix. Exercise unequal Cold suffix sizes, native-only Primary service,
   near-budget mirrors and Hot reserved headroom. Cross-check Python/C++ closed inventories
   under all profile selections, including equality of selected identities and selected bytes
   for cal1/code between the legacy superset and its marked rewrite. Prove swap/full-pack equivalence above before
   running candidate model numerics.
2. **P2 mixed Op oracles.** Extend `tests/ops/test_iq_clamped_experts.cpp`,
   `tests/ops/r9700/test_iq_clamped_experts_helper.hip` and the independent
   `iq_expert_record_reference.h` decoder. Decode each record's signed code and exact stored
   scale independently; x is represented int8 × FP32 scale per 32, and route weights are FP32.
   The FP64 oracle computes `sum_j w_j D_j(clamped_SwiGLU(G_j x, U_j x))` for the accepted
   slots at H=5120/I=2304/top-6, including a single final BF16 helper export when checking that
   boundary. It does not copy the device reduction tree, staging casts or job structure.
   Apply the existing semantic relative L2 2e-2 criterion against unquantized FP64 and the
   existing A8 conformance checks separately (including the documented CUDA wide contribution
   or helper export rounding term). Compare each backend directly, not only CUDA vs HIP.
   Include interleaved rank slots, a same-down/different-gate|up case (and the converse), three IQ
   codecs, local MXFP4, subsets per side, high rows in 224/320 buckets, empty buckets, padded
   or zero-count packets, and a populated call after Skip. Use decode T=1/4/16, verify T=47/48/49,
   the 4/5 and 8/9 edges, 96 and 97 (synthetic Op/transport cases where not live widths), and a 4,096-token sub-chunk with a hot expert spanning
   items. Check mapped and Split48 below/at the threshold, sparse/full compaction and DMA prefill
   on both R9700s, including completion flags, payload sentinels, original-slot coverage, ring reuse and
   failure/drain. Check maximum skew, empty groups and Skip followed by populated replay. Run CUDA memcheck/racecheck
   and initcheck on representative mixed cases and existing legacy controls; exercise graph
   replay with changing codec occupancy to expose stale slots.
3. **P5 and step 3.** Test the format-only W0 control first, then the actual candidate. Require
   same-route graph/eager bit identity; run batched/solo and verify/sequential decode, chunked
   prefill vs decode, full/replay state and resumed-vs-fresh/fork checks with the applicable P5
   route envelopes, rather than bit identity across different placements. Match durable/mirror
   maps for cross-build numerical controls; record real copy use, test mirror-disabled as an
   attribution control and run P5 stocked-copy readback/replay against the exact selected bytes
   and BF16 helper results. Read back actual resident bytes on both banks (including legacy
   extras after native omission); do not infer file offsets from the logical index. Replay the
   full packet geometry and item profile with its actual mask and original slot order, not a
   single-row SIMT proxy. Require a winning mixed copy on each helper in both decode and verify;
   use a separately funded diagnostic placement if production has insufficient mirror slack.
   Assert matched owner/copy maps or pin and verify actual assignments for the W0 parity arms,
   including verify and full/replay prefill. Use the same P5 dump layout on both sides. Candidate-vs-W0 quality
   with different weights is not an implementation oracle. C2 already recorded decomp batched
   top-1 misses: report mean KL ≤ 0.025 and top-1 ≥ 0.95 as different-route envelopes, use the same-content control and first
   diverging layer/route to separate baseline drift from a mixed-dispatch error, and do not
   waive an unexplained mixed-induced regression. Run the step-3 gates in
   `out/tmp-vw/MAXPROFILE.md`: production-capacity admission and sentinel, full/replay retention
   and cross-profile SSD isolation/restore, DSpark verify/logprob checks (explicitly select marked decomp and assert observed mixed
   dispatch), and served smoke. Bind mixed P5 and logprob evidence into the step-3 receipt;
   the cal1 GDB identity gate remains a cal1 control, not decomp placement evidence.
   On the unmodified incumbent artifacts (including legacy decomp, code, cal1 with DSpark and
   an unprofiled control), compare placement/reserves and relevant P5 eager/graph logits, plus
   the served cal1 identity gate (matched stocked maps, exact IDs/logprobs). Bind step-3 evidence
   to the artifact/build actually run. Do not reuse a W0 or c2 receipt for the candidate.

## Decode cost and measurement

The baseline IQ path already launches grouping, two projections and a reduction (the HIP down
fuses reduction/completion). This is not literally one extra kernel per record codec: on each
side of each mixed layer the projection delta is `(distinct gate|up codecs - 1) + (distinct down
codecs - 1)` against an IQ-only incumbent; subtract its native projection work when present.
There is also extra HIP grouping work and a separate merge dispatch. Decode and verify also
launch a completion publisher; prefill exports on the existing response stream instead. Zero-job
grids still have scheduling costs. Separate projection buckets cap IQ dispatches at six per side even
if all nine pairs occur, plus up to two primary native dispatches. Latency follows the critical
side and launch dependencies, not the sum over three cards. IQ byte savings, smaller jobs and
mirror changes can shift GPU and link waits in either direction.

First measure matched-content, matched-placement W0 legacy vs marked W0 with P5 decode graph
ABBA at B1/4/8/16 (fixed teacher tokens, equal warmed rounds, no timing instrumentation in the
throughput arms), plus fixed verify extents straddling 48 and full/replay prefill time. Use
durable-only dispatch for the isolation run unless executed assignments match as well as the
stocked maps; the mixed cost model can choose different copies. This isolates format/schedule
overhead for W0's codec sets, not the cost of actual heterogeneity.
Use a fixed-route graph Op replay on both architectures to measure the extra grouping, launches
and final merge at the same logical shapes: one-codec controls versus second/third groups with
an empty bound bucket, a rare routed expert, and realistic group occupancy. Report bytes read
alongside timings so a change in codec payload is not misattributed to launch overhead. Then
compare W0 and the real candidate at identical deployed KV, 5090/Hot/Cold roles and DSpark policy
using timed P5 rounds and the paired served C1 short/C8 long sentinel; report ms/round, tokens/s,
verify cost, prefill/TTFT and p95 SSE gaps. Record per-side planned/active codec groups, owner
and mirror map, estimated distinct-record bytes, job/read demand or measured traffic (label them separately),
   and compact packet widths without changing the shared route-profile contract. Use separate timing-enabled runs
or a short timeline only if attribution is unresolved, to distinguish host enqueue, empty-grid
cost, projection service and helper waits. Apply the existing step-3 sentinel; report any
measured speed loss even when it clears that coarse guard. Do not tune from a placement that
fails the capacity gate or from a comparison with mismatched weights presented as launch cost.

## Alternatives considered

1. **A tagged ragged record blob on disk** (one opaque object per layer, with offsets and codec
   tags per record). It gives easy append/index operations but duplicates shape/format/offset
   authority, loses current typed tensor validation and exact plane streaming, and needs a new
   storage schema and codec tooling. Homogeneous pair planes with source-ID membership buy
   the same runtime flexibility without a second numerical storage format. One tensor per
   record also retains types but explodes descriptor/stream fragmentation for no execution gain.
2. **Repeat the existing complete Op and mailbox per codec pair.** It could bring up routing
   quickly, but repeats grouping/import and can double packet traffic and waits. Adding
   independently rounded helper partials changes BF16 semantics. Sharing jobs and doing one
   original-slot reduction preserves those boundaries. Even with a shared merge, pair-specific
   projection passes can need nine sets instead of three per projection; a per-record down
   offset allows shared down launches without reordering the math within a record.
3. **One dynamically typed kernel for each projection (codec switch per CTA/workgroup).** It
   could cut launch count, particularly for rare groups, but combines different LDS/shared
   staging, occupancy and specialization requirements into one binary/kernel resource bound.
   Keep the proven typed projection schedules first. Reconsider only if matched-route profiling
   shows additional launches dominate, then qualify that alternative with the same oracle and
   hardware evidence. Repacking everything to a common runtime format instead would spend the
   byte savings this feature is for and violate the no-repack contract.

## Review dispositions and estimate

The correctness P1 and P2 findings and the alternatives verdict are accepted with the changes
above. Keep the swap experiment causal: test gate-only, down-only and both on the same flagged
records before changing router membership; screen any funding downgrades independently.
Prior frequency prices service, not quality. Same-codec refits are offline controls, not core
overrides. Reject a mandatory single-down fused HIP specialization in phase 1: a new mixed
counter/publication path is not justified without evidence that gate-only layers and the cost
of separate completion materially affect deployment. Likewise defer tagged workgroups,
whole-layer rewrites and residual sidecars; none presently improves the qualified contract.
Do not promise cross-placement bit identity, a globally feasible ranked solver, or a 30-minute
repack; those are respectively not a semantic requirement, outside the heuristic, and unmeasured.

Budget **85–120 engineering hours**, excluding calibration and quality campaigns. The
[qualification schedule](deepseek-1214-mixcodec-qual.md) splits the GPU evidence into resumable
sessions of at most two hours on the RTX 5090 and physical Hot/Cold R9700 pair. The schedule
sets the per-session estimates and correctness gates; build and input preparation run offline.
