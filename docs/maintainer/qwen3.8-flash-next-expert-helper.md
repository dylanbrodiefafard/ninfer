# Flash-Next R9700 expert helper

Design and qualification notes for the optional Flash-Next expert helper. See the
[target plan](qwen3.8-flash-next-plan.md) for the implementation status and §11 for the current
placement, load and mirror contracts. The helper set, its rounds, residency, slot directories,
movement and round timing live in the target-neutral `src/runtime/expert_offload`; Flash-Next
supplies its model view and compiled routing counts, its warm flex ranking and the per-round
refill weight (`flex_value.h`), and its KV-extent lending (`kv_extents.h`).

## 1. Selected design and evidence

One optional gfx1201 R9700 owns an immutable, exclusive **decode-resident** subset of routed
experts. It consumes the artifact's original F3G32/E2M1G16 records and returns one weighted
partial per participating decode/verification token, accumulated in FP32 and written as BF16.
The 5090 retains the router, shared expert,
all non-MoE work, remaining expert cache/misses, proposal network and sampler. No CPU expert
execution, peer access, requantization, runtime repacking, ownership swaps or new Engine
scheduler. Prefill also runs the helper-owned records on the R9700, through its own DMA ring and
with a BF16 return (§11.2); exclusive placement means persistent routed-expert residency, and the
host holds only the tail T (§11.1, §11.3).

Use CUDA-owned mapped pinned mailboxes registered with HIP, separate request/response cache
lines, and system-scope release/acquire. **Prequeue a HIP graph containing all 48 layer programs
before launching CUDA graph A**, rather than implementing another persistent expert engine.
There is no CPU per-layer dispatch. Decode/verification packets below 48 columns use vectorized
mapped transfers and packets of 48 columns or more use prequeued DMA. The helper Op writes every
decode response in place in mapped memory. Prefill uses a separate host-enqueued DMA ring
(§11.2). The helper is idle between rounds, not a permanently spinning controller.

Evidence, all on this host, is the Strata study and phase reports under
`out/sol/dual-gpu/{report,phase0-report,phase0b-report}.md`. Phase 0b supersedes phase 0's ~250 µs
tax: an over-wide checker caused most of it. Best zero-expert exchange costs are:

| Packed target columns T | Path | Exchange median / p99 | 48-exchange cost |
|---:|---|---:|---:|
| 1 | Persistent vector mailbox probe | 16.832 / 18.560 µs | 0.791 / 0.817 ms |
| 4 | Same | 29.344 / 35.008 µs | 1.419 / 1.448 ms |
| 20 | Same | 124.576 / 128.544 µs | 5.983 / 6.016 ms |
| 48 | Prequeued DMA, captured CUDA probe | 220.512 / 226.144 µs | 11.009 / 11.212 ms |

The first three totals are quantiles of synthetic sums, **not model forwards**. Their persistent
transport costs are an optimistic basis for the selected prequeued small-T implementation;
extra HIP kernel boundaries must be measured. Corrected prequeued DMA at T1 actually measured
36.544 µs/exchange and 2.108 ms/forward. A persistent controller would require a different,
resident-worker expert implementation and global work protocol; duplicating the independently
qualified multi-launch HIP Op is not justified by that possible ~20 µs/layer saving. Revisit
this choice only if measured launch overhead prevents the required end-to-end win.

The 20 MiB R9700 read floor is 72.959 µs, 287.4 GB/s, not an expert-kernel timing or the card's
bandwidth ceiling. The measured roof (2026-11-18, standalone HIP read probe, R9700, ROCm
core-10.0) is 638 GB/s for a 2 GiB grid-stride stream and 620 GB/s for 40 random 2.0 MB records
of a 33 GB bank read in 16–32 KiB pieces, about one decode call's record set. Phase 0's synthetic
expert-read kernel is not a useful compute cost model.

## 2. Ownership, build and activation

| Owner | Files and responsibilities |
|---|---|
| Core | New `src/core/hip_device.{h,cpp}`, `expert_mailbox.{h,cpp,cu,hip}`: checked PCI selection, HIP device/stream/event/graph/device-buffer RAII; CUDA allocation/HIP registration and both aliases; bounded raw publish/acquire/copy/ack operations. No expert IDs, placement policy or model scheduling in core. |
| Ops | The concurrent Op owner's HIP expert contract/implementation under `include/ninfer/ops/` and `src/ops/`; CUDA expert partition/pack, local partial and final join contracts in that same ownership boundary. Cache eligibility belongs to `moe_expert_cache`. No mathematical kernels in the target or core. |
| Flash-Next Program | New `impl/runtime/expert_helper.{h,cpp}` and `expert_helper_profile.h`: placement, immutable helper banks, metadata upload, per-round HIP graph construction/submission (one per round shape) and lifecycle. `Program` owns it; `Forward` receives a non-owning view. `ExpertResidency` owns only the remaining CUDA cache. |
| EngineProgram | `impl/engine/engine_program.cpp::make_program_options`, startup diagnostics and request-error propagation. No HIP scheduling in `ConcurrentExecutor`, no helper lane state. |
| Product | `include/ninfer/types.h::EngineOptions`, `apps/cli/{options.h,options.cpp,main.cpp}`, `src/serve/{serve_options.h,serve_options.cpp,generation_service.cpp}`: one startup option, forwarded to Engine. |

The Op/CMake owner already working in this checkout owns the opt-in build option and HIP build
recipe. Agree one name, **`NINFER_ENABLE_HIP_EXPERT_HELPER`**, with that owner before integration;
if their delivered spelling differs, use that one consistently rather than adding an alias.
Default OFF means no HIP compiler/runtime discovery, HIP objects, ROCm link dependencies or
helper tests. Keep the top-level C/C++/CUDA compiler configuration intact; compile gfx1201 HIP
translation units in the option-owned separate target/toolchain invocation and link its narrow
host interface. Do not compile CUDA sources through HIP or introduce CUDA-name compatibility
headers. Preserve the existing default CUDA-only image and setup; the existing separate dual-GPU
builder is the opt-in environment, not a replacement container.

Conditional compilation is limited to build source lists, the Program/Forward helper members
and call seams, and enabled/disabled option validation. HIP headers/types never enter ordinary
CUDA Ops, public Engine headers or shared scheduling code. A plain internal descriptor contains
sized arrays, integer counts, opaque device aliases and ownership masks; CUDA and HIP translation
units use their own runtime headers. Enabled-build CUDA partial Ops need no HIP runtime types.
OFF compiles the current ordinary `moe_experts` call, not a fake helper, virtual backend or
no-op implementation. In an enabled binary **without the flag**, do not initialize HIP, allocate
mailboxes/profile tensors/scratch, change slot planning, or insert partition/publish/wait nodes.
The existing CUDA arithmetic and launch sequence remain intact.

Public startup flag: **`--expert-helper-pci 0000:13:00.0`**; owning Engine value
`std::vector<std::string> expert_helper_pcis`. Parse a full PCI domain:bus:device.function,
normalize once, and reject malformed/empty values. The flag may be repeated once with a distinct
address (a duplicate or a third address is rejected); the Engine requires normalized, distinct
addresses. With two addresses, `--expert-helper-roles auto|ordered`
(`std::optional<ExpertHelperRoles> EngineOptions::expert_helper_roles`, `auto` when unset; any value
is rejected with fewer than two addresses) selects the hot helper, the one that would hold the
hottest records: for each address, sysfs is walked from the GPU function up to its root port, and
the path capacity is the minimum over those devices of `max_link_speed` × `current_link_width`
(`current_link_speed` downtrains at idle and is not read; each physical link is reported by both of
its ends, both on the path). `auto` makes the larger capacity hot and the first address hot on a
tie; `ordered` makes the first address hot and fails startup when its capacity is below the
second's. Paths that share a device below the host bridge report `shared-uplink=yes`. A missing or
unparsable link file fails startup with the file named (`targets/expert_helper_roles.h`). The rule
reads sysfs only and runs in host admission (`targets::validate_expert_helper_option`: product
preflight and `Package::validate_options`), before the model load or any device state; with one
address it never runs. The Engine hands the resolved assignment to Program through
`ProgramOptions::expert_helper_roles`. Program owns its helpers through `ExpertHelperSet`
(`src/runtime/expert_offload/expert_helper_set.h`): it constructs them one after the other, hot first, each with its
role, and around every construction and placement step of one helper samples the other helper's free
VRAM. On a shared device (the test mode below) each drop is the stepping instance's allocation and
is charged to the other as foreign use, which its measured use and bank budget exclude; on distinct
devices a drop can only be page tables of host memory the step registered (a mailbox, mirror staging
or a shared range), which every device maps, so it stays the other helper's own use and its
placement check charges it to its reserve. The set plans the placement: one helper exactly as before
(its measured budget and the RAM pool's registration fixed point), two with
`plan_expert_helper_pair`, which keeps P and the hot bank exactly as `plan_expert_helper` plans them
for the hot budget, moves every record that would remain in T to the cold helper's bank (T empty),
and refuses with `ExpertColdBankEmpty`, naming the P bound, when the complement of P fits the hot
bank. Each helper's `place()` allocates the bank of its role, and the record pass sends each record
to P, the hot bank, the cold bank or a warm mirror. Host ranges that more than one helper maps
belong to the set: ROCm registrations are process-wide and a second registration of a range fails,
so `HipSharedHostRegistration` (`core/hip_device.h`) registers each range once, resolves its alias
under every helper device and unregisters it once, and each helper checks its alias with a startup
nonce (`qualify_expert_host_alias`: DMA in, a kernel checksum through the alias, DMA back, the
range's bytes restored). The shared ranges are the record pass's read slots, registered in `place()`
before the helpers' placement measurement and ended after every upload joined, and with adaptive
residency every RAM-pool chunk, registered after the record pass by
`ExpertHelperSet::register_ram_pool`, which charges each device's measured cost to its helper's
registration reserve (once on a shared device). Mailboxes and mirror staging stay registered per
helper. The read slots are a local of the Program constructor whose guard ends their registration
after the uploads joined; the RAM pool (`ExpertRecords`) is declared in Program before the set, and
the set before `ExpertMovementCudaHip`, which drains every helper's x4 copies; the set joins every
helper before destroying any, then ends its registrations. A failed drain or join retains every
helper, every set registration and the RAM pool's memory until process exit. With two helpers the
startup also logs the 5090's PCIe path and its current link speed sampled while P streams
(`expert-helper primary-link`). Two-helper execution is not implemented: after both banks are
uploaded and verified, Program construction fails with the set's line. A qualification-only Program
option (`ExpertHelperInstances::SharedDeviceTest`, the Flash-Next real test's
`--helper-two-instance-startup [cold-launch|cold-deadline|cross-abort] [wide]`) runs two instances
on the one device of a single address, each planned with a fixed 14 GB bank budget. With adaptive
residency it also reads a mirror record back on the cold instance beside an abandoned hot readback
that a copy-stream hold keeps in flight, before the refusal. In either residency it runs the round
coordination below over both instances, the 5090's side played by SKIP decode requests and
one-token prefill requests whose routes are all inactive, with qualification holds on one instance
(`ExpertHelper::inject_round_hold`: a held import or a held prefill response;
`expert_mailbox_cuda_publish_held`: a 5090 writer stalled after claiming its guard): a clean round,
a cancelled one, injected cold start and hot launch failures (`ExpertHelperSet::inject_round_fault`),
a held cold import, a held cold prefill response that follows the hot helper's next request, a
cancellation while the cold imports wait, and, in the `wide` shape (six lanes with DFlash K7, so
48-column rounds take the request-DMA route), a hot seal mid-copy that must wait for the held
writer. Each startup then ends with one poisoning case (`ExpertHelperTwoInstanceEnd`): an injected
cold launch failure, a cold-only layer deadline, or an injected hot join fault whose cross-abort ends
the cold waits before their deadline.

Rounds belong to the set, which Forward calls for every round. Each helper's mailbox keeps its own
sequence space and watchdog, which disarms once that helper's response words are all published or
at its own join, so neither helper's completion ends the other's deadline; only the set acts
across helpers. `begin_round` starts every helper's mailbox round in role order
(`ExpertHelper::start_round`: sequence, shape, watchdog) and launches the hot helper's HIP graph,
all before CUDA graph A; `launch_cold_round` launches the cold helper's graph after graph A, whose
pre-layer work precedes the first request, so that launch leaves the host's critical path (a no-op
with one helper). A start that throws after another succeeded, or a failed hot launch, cancels and
drains every started round before graph A, and the round fails. A failed cold launch aborts the
cold round at once through the mailbox's host abort (`ExpertMailbox::abort`, Host `Runtime`),
which writes the abort and cancellation lines, so graph A's cold acquires drain instead of waiting
out their 5 s response wait, and the cold helper is poisoned. `finish_round` joins the helpers in
role order, each its HIP streams and then the CUDA stream; when one join fails, every helper not
yet joined has its round aborted (Host `OtherHelper`) before its join if that failure was fatal,
or cancelled if it was benign. `cancel_and_drain`, the exception and teardown path, cancels every
round, then drains them in the same order with the same rule. A poisoned helper fails every later
Forward entry with an error naming its role and address; there is no fallback. The flag
remains recognized in OFF builds only to report "expert helper requires a build with
NINFER_ENABLE_HIP_EXPERT_HELPER=ON"; that is validation, not an execution stub.
`src/targets/registry.cpp::reject_flash_next_options` rejects it on the 27B identity. Flash-Next
`Package::validate_options` validates configuration; core resolves the address and checks gfx1201,
mapped-host/system-atomic support and available memory. Missing device, unsupported device, failed
registration or failed startup exchange causes a contextual startup error, never silent CUDA-only
fallback. No request-level toggle, helper ordinal selection, automatic device discovery policy or
HTTP JSON field.

## 3. Static placement: protect the primary hot core, cover its complement

### Input gap and profile ownership

The [artifact](qwen3.8-flash-next-artifact.md#6-routed-experts) has codec, codebook and matrix-scale
tables, **not route counts**. `ProgramOptions::calib_counts` exists for private diagnostics;
`EngineProgram::make_program_options` does not populate it and production `lanes-bench` rejects
`--calib-counts`. Do not pretend the codec map is a routing profile or require an undocumented
runtime sidecar.

Package the existing CALIB `[48,512]` nonnegative integer counts as a target-private constexpr
profile in `expert_helper_profile.h`, generated offline from the explicit study input
`/home/battlefront/ai/study/calib/routing_counts.npy`. A small target-private generation tool
checks shape, nonnegativity and integer range. Record the source/recipe in the generated header;
no installed Python dependency or absolute path is used at startup. The generator also accepts
served decode-route JSON v1 as an explicit offline input for this same compiled header (the
current header is generated from the served route profile of the final VM run); selecting
that profile requires generation and rebuild, never a runtime flag, sidecar or hot reload.
The artifact remains the
only product weight artifact, its directory and record bytes unchanged. Counts influence
performance only: the binder's actual codec map, record bytes, books and scales always determine
execution. Keep the profile out of OFF builds and do not change the flag-off cache warm start.

### Deterministic algorithm

1. Allocate `State`, DFlash, `KvExpertExtents`, the helper's CUDA link and the primary cache
   tables and flex metadata. Construct `Forward`, then capture and upload its actual decode and
   speculative graphs before allocating the fixed expert pools. Pinned records are not part of
   the captured cache descriptor: kernels read their addresses through the expert table, which
   is populated before any replay. From the 5090's free VRAM after upload, subtract 32 MiB of
   runtime and allocation slack and the planned device mapping of the pinned host memory
   registered later (2 MiB per GiB, in 2 MiB units, plus 4 MiB): the tail store of the resulting
   plan, iterated until the reserve covers that plan's tail. The Engine's checkpoint slab and RAM
   tier are registered before the Program allocates `State`, so their mappings are already
   outside the measured free VRAM. Round to whole records as before. Let F be the resulting
   two **fixed** pool capacities. An explicit fixed budget must also fit beside that reserve. A
   graph allocation failure, an impossible fixed-cache budget or a registration that takes more
   VRAM than its planned mapping raises `StartupMemoryError`.
   The flex F3 addresses are still `extents_.flex_addresses()`; they are not guaranteed capacity
   when KV is fully reserved. The helper measures its reserve independently of the 5090 budget.
2. Use the existing 11% NVFP4 split to define a primary hot core P: for each codec take its F
   highest-count `(layer,expert)` pairs, ties by lower layer-major index, including zero-count
   pairs if necessary. Counts are global across layers, not equal per-layer quotas. Defining P
   from fixed capacity is intentionally conservative: `auto = C × max_context`, explicit KV,
   concurrency, DFlash workspace and helper overhead all influence it through real planning.
3. Before planning the R9700 record bank, allocate its mailbox, decode and prefill scratch and
   bank metadata, and instantiate and upload its graphs for the configured shapes. The graphs
   capture stable metadata addresses; their contents and the records are filled before any
   replay. Then execute every helper Op kernel service can dispatch once, on the stream that
   serves it and with a zero compact count: the persistent or grouped route of each decode packet
   width the graphs use, and the widest prefill request under A16 and A8. ROCm allocates a
   queue's scratch on the first dispatch whose private segment and grid need it, and loads code
   objects lazily, so without this warm-up the first C12 or 4,096-token round would allocate
   after the bank filled the card and poison the Engine. The reserve is the measured drop in HIP
   free VRAM through that warm-up, plus the device checksums of the largest possible upload
   (192 KiB; the upload source, the record pass's read slots that placement registers with HIP
   before the post-placement measurement, and the mirror staging are pinned host memory; the
   mirror readback stream copies once before that measurement) and
   **32 MiB** of headroom for allocator granularity and runtime growth no startup step
   exercises. Its record budget H is initial free VRAM minus that reserve, rounded down to 256
   bytes. After the bank and remaining startup resources are allocated, remeasure non-record use
   (the drop in HIP free VRAM minus record bytes). Fail startup if this exceeds the reserve;
   never borrow primary KV capacity to cover it. Each measurement fails with `HipError` when free
   VRAM grew since the previous sample or dropped by less than the requested bytes of the
   helper's own device buffers: either proves another process released R9700 memory, which
   would understate the helper's use. Another process's allocations can only overstate it. The
   first completed prefill round and each decode round wider than all earlier ones log
   `expert-helper service-vram` with free VRAM and the growth since the upload, which the warm-up
   makes zero; the line marks growth beyond the headroom.
4. If the complement of P fits H, put **all of that complement** on the helper; leave spare
   helper memory unused. Do not move extra primary-hot experts merely to fill the card.
   Otherwise take pairs outside P in bank order, stable layer-major ties, admitting each whole
   record that fits and continuing past a record that does not. The bank order puts every
   NVFP4 record ahead of every F3 record, each codec in descending `count / record_bytes`, as
   long as the F3 records it leaves in the tail number at most the 5090's F3 flex slots at
   startup; otherwise it is descending `count / record_bytes` over both codecs. An NVFP4 record
   of the tail is read from mapped host memory on every lookup, because flex slots are F3-only,
   while an F3 record of the tail is cached in a flex slot
   ([adaptive residency §19](qwen3.8-flash-next-adaptive-residency.md#19-codec-aware-tail-nvfp4-records-stay-out-of-t)).
   Compare integer ratios without overflow. The remaining tail stays host-backed for the
   primary cache. This favors useful removed bytes without putting the hottest core on the
   slower card. No split record and no balanced-layer fiction.
5. Freeze that ownership mask for the Program's lifetime. Upload helper-local pointers/scales
   and books; upload the same ownership bitset to CUDA. Plan/warm the CUDA cache against only
   the complement of helper ownership. When all of that complement fits fixed pools, provision
   every record of each codec, including zero-count ones; unused bytes need not be allocated.
   Otherwise use the existing two-pool split capped by remaining codec counts, GCLOCK and
   frequency filter. Flex slots retain fixed addresses/counts and ordinary borrow/return rules.

Helper experts are excluded from warm start, admit lookups/frequency/counters and decode
lookahead staging; §11.1 narrows the same eligibility further to the tail's F3 records. Extend `moe_expert_cache_admit` with an optional per-layer eligibility bitset;
its routed set U is intersected with that bitset **before all hit, protection, frequency and
miss processing**. Extend `_stage` candidate eligibility likewise. Existing callers omit the
bitset and retain their exact semantics. `_fill`, `_commit` and `_defer` consume already-filtered
placements and need no new policy. `_window` remains unfiltered; helper mode streams no windows
(§11.1). Helper-mode prefill also excludes helper experts from *persistent admission*; it sends
their routes to the R9700 (§11.2). No foreign pointer
or helper tag enters `expert_table`; nonresident helper entries remain valid CUDA host addresses.

No Strata swaps. A static ownership mask avoids transfers, double ownership, graph-bank
replacement and state races at runtime. KV pressure changes only local residency, never
ownership; flex reclaims cannot remove the helper's records. A helper-owned route executes
remotely unless the primary holds a mirror of its record (§11.4): a copy in a flex slot, while the
helper keeps the master, so dropping a mirror never needs the helper. A mirrored route runs on the side that a
startup-fixed per-shape-class table selects (the primary by default and always in the Engine).

### Capacity and hit-rate estimate

There are **50.2891 GB** of routed record bytes. In the example H = 31 GiB, only **17.0031 GB**
must remain on the primary, before slot-granularity loss. Actual H is measured at startup. Thus this is potentially full two-card residency,
not simply a fractional improvement to the old hit rate. These are capacity examples, **not
claims that the historical reported budgets are all fixed rather than fixed+flex**:

| Guaranteed primary record budget | Helper complement | Primary CALIB assignment share |
|---:|---:|---:|
| 24.6 GB | 25.690 GB | 73.6% |
| 19.95 GB | 30.341 GB | 64.3% |
| 18.5 GB | 31.791 GB | 61.1% |
| 17.1 GB | 33.189 GB | 57.9% |

The last two columns come from a read-only CPU calculation using the above CALIB file, the
artifact's top-1583 NVFP4 assignment, the two exact record sizes and `plan_expert_slots`' 11%
rule. They estimate *assignment load*, not unique expert jobs, inference hit rates or helper
compute time. Actual F must be logged after enabled-only allocations; at 17.1 GB the margin is
only ~97 MB, so driver usage or workspace can invalidate full coverage.

If every non-helper record fits the fixed pools, the settled **5090-domain hit rate is 100%**
regardless of text; residual expert PCIe misses are zero. Warm all such records at startup.
Transient prefill-window borrowing can evict some; after window return, admits refill them, so
post-prefill startup/drain misses are not zero. No permanent pinning/refill sweep is added just
to hide this warmup cost. Define domain hit rate as hits / unique eligible `(layer,expert)`
lookups, and report helper assignments/unique jobs separately; counting helper routes as local
misses recreates Strata's PCIe-share bug. `ExpertCacheCounts` uses that eligible local domain.
The JSON-v1 route profile intentionally uses a different, global denominator: all unique routed
experts, with immutable helper residents counted as hits and only demanded local misses in
`miss_bytes`. It is placement/work telemetry, not a conditional primary-cache hit rate or a
measurement of all PCIe traffic. Keep the global profile/schema intact; distinguish these two
metrics in reports rather than treating its `hit_rate` as the 5090-domain rate.

For context, the old Gen4 C1 measurements ranged 87.2–96.0% hits and 40–126 MB/token;
C4 at 24.0/18.5 GB gave 82.4/73.1% and 662/1024 MB/round. Those are workload/policy-specific
baselines, not multipliers to apply after exclusion. When F+H cannot cover the store, e.g.
F ≈15 GB leaves at least ~2.0 GB outside both resident sets, historical aggregate hit rates
cannot determine the new conditional hit rate. Replay actual C1/C5 verify routes with the mask,
remaining pool split, frequency aging, prefill pollution and flex-reclaim timeline in
`tools/parity/qwen3_8_flash_next/replay_cache.py`. Report residual unique misses and bytes;
never assume independent helper/local hits or add percentages. A smaller working set may help
beyond directly removed misses, but no numeric claim is made without that replay.

## 4. Layer dataflow and arithmetic boundary

Integration point is `forward.cpp::Forward::moe`, immediately after its authoritative
`bf16_projection` → `moe_route`, before admit/fill. Leave `moe_route`'s logits, ranking,
renormalization and valid-column handling unchanged. The following Ops are enabled-only callers
of explicit semantic contracts, with reusable CUDA implementation machinery, not copied
mathematics in the target:

1. **Partition/pack Op** (`moe_expert_partition`, new contract/wrapper/launcher in `src/ops`).
   One 256-thread CTA scans at most 480 assignments and stably compacts participating tokens in
   original packed-token order. Outputs are the original-token → compact-token map (−1 for a
   token without helper routes), compact count N, BF16 activations and ten
   `(I32 expert_id, FP32 weight)` entries per compact token, written into stable compact CUDA
   VRAM panels owned by `ExpertHelper` and counted in `cuda_device_bytes`. Non-helper slots carry id −1 and weight 0, the inactive sentinel of this
   *new* helper contract, never of ordinary `moe_experts` or cache IDs. Preserve original
   route-slot order; do not renormalize either partition. The compact map is also the join's
   participation mask; no unused U16 helper-mask panel is allocated. Core's CUDA publish kernel
   copies these panels (claiming the mailbox writer guard **before** the copy on the request-DMA
   route), then supplies the system fences and the release of the request's publication word.
   The Op never writes mapped storage. This keeps wire
   synchronization in core rather than introducing a second guarded partition implementation.
   For N compact tokens this adds a 5200 N-byte local VRAM read/write staging pair, not another
   PCIe transfer: the same 5200 N bytes are sent to mapped host memory. Maximum compact storage
   is 499,712 aligned bytes at T96; it is reused only after the layer's response/join.
   No host route readback or CUDA callback.
2. **Local branch.** Admit/stage see only eligible local experts. Existing admitted/fill-stream
   fork, resident work, mapped misses, deferred slot work and commit remain ordered as in
   `moe_expert_cache.h`. Add `moe_experts_local_partial`: reuse grouping/gate-up/down kernels,
   exclude helper assignments when building jobs, and emit an **FP32** `[2560,T]` sum of
   local routed contributions in original slot order followed by the shared contribution.
   The shared expert is always local. A zero local routed set still computes the shared expert.
   Ordinary `moe_experts` remains the complete BF16-output Op, including for prefill without a
   helper; helper-mode prefill uses `moe_experts_local_partial` and the BF16-return join of §11.2.
3. **Helper branch.** HIP acquires the header, imports BF16 compact activations and metadata,
   groups its active assignments by expert, runs the separately qualified expert Op, and forms
   FP32 `[2560,N]` weighted partials in original route-slot order. The helper rounds each
   final partial once to BF16 at the store into the mapped response payload. There are no
   float atomics, shared expert, routing, n-gram data or intermediate gate/up traffic.
4. **Join.** After local expert work and cache commit, core's captured CUDA wait acquires the
   matching response and vector-loads the partial into CUDA scratch with one CTA per four
   compact columns: each CTA's leader acquires the sequence, only the first CTA's leader records
   failures, and every lane of a CTA issues all of its (up to five) 16-byte mapped loads before
   storing them, so the loads overlap their PCIe latency instead of serializing in 4 KiB steps.
   `hyper_connection_inject_joined` selects compact rows and computes
   `BF16(local_fp32[t,c] + float(helper_bf16[compact(t),c]))`, widening the landed helper operand
   exactly before the FP32 add and rounding once at the MoE boundary. It keeps the rounded sum
   in registers while injecting into the four residual streams. DFlash feature capture follows.
   Waiting after local work overlaps all of its resident, deferred and mapped-miss execution
   with the helper; no per-expert join and no global device synchronization.

These contracts evaluate the original complete MoE formula. They change reduction association
(local slots + shared, then helper slots) and the implementation's remote export precision,
not route weights or the mathematical operator.
Keep the default full MoE implementation's merge profile unchanged. The partial implementation
shares private grouping/matmul machinery with it, rather than maintaining a second CUDA expert
engine. New Op workspace planning must include both partial buffers and preserve work-arena
lifetimes through the final join.

Ordinary decode has T=C. Verify uses `t = row * W + column`, W=K+1, K=0..K_c (the startup
draft ceiling, at most 7) and C=1..12: T≤96. Only this target verify computation uses the helper; DFlash's five-layer proposal network
and full FP8 head remain wholly CUDA. Preserve existing copied routes for padded columns and
compute their partition consistently; do not omit a helper contribution while local padded
columns still execute. Identical source rows may be deduplicated only as a separately verified
Op optimization, not an assumed capacity reduction. Rejected columns may perform helper work,
but cannot commit state. Mixed request-local extents, batch compaction, lane IDs and adaptive
step-down do not alter ownership or wire geometry.

`SubChunk::lane < 0` identifies the packed round route in the current `Forward`; do not select
helper execution merely because `streamed == false`, which also covers small prefill chunks.
Prefill sub-chunks (`SubChunk::lane >= 0`, including `score`) use the prefill route of §11.2 and its
ring; they never use the decode slots or the decode request DMA. Interruption stays at 16,384-token
super-chunk boundaries. The windows are off in helper mode (§11.1), and every non-resident local
record is read through its mapped host address.

## 5. Mailbox, helper scheduling and failures

Allocate one fixed-capacity slot per layer, sized for `Tmax = lanes × (DFlash ? K_c + 1 : 1)`
(at most 96), not per physical request lane; pipelined rounds add a second ring of 48 slots
(§12). Each slot has disjoint input/output payloads and 128-byte-separated
producer/consumer header lines. CUDA is the only request writer; HIP is the only response writer.
A separate host-written cancellation line is not a second writer to either sequence flag.
Obtain CPU, CUDA and HIP aliases explicitly; a CUDA device pointer is not a HIP pointer.
This section specifies the decode/verification slots. The prefill ring (§11.2) follows behind them
in the same allocation and shares the control, cancellation and failure lines, the host watchdog,
poisoning and drain, but has its own two entries, tickets, 30 s waits, 300 s round bound and DMA
export; a mailbox round is either a decode round or a prefill round, never both.

Per compact token the logical input is **5120 BF16 activation bytes + 80 metadata bytes = 5200**;
the output is **5120 BF16 bytes**. The original-token map stays in CUDA, so it is not transmitted.
In wire version 6, each decode header is one 64-bit **publication word** (`ExpertDecodeHeader`):
the round sequence
(bits 63..24, below 2^40), the layer (23..18), the status (17..16: Work, Skip or Failed), the
packet width (15..8: T for an unsplit round, the half's columns for a pipelined one, §12) and N
(7..0). The width and count fields also carry the 128-column DeepSeek transport bound; Flash-Next
packets still have at most 96 columns. One aligned 64-bit system-scope release store publishes a
packet, so a consumer's matching poll load returns every field it checks and its payload reads follow the
acquire fence without another mapped round trip (one R9700 round trip, R ≈ 1.9 µs idle, and one
5090 round trip, r ≈ 0.63 µs idle, per packet; under a concurrent bulk copy on the same link they
grow to about 14.5 and 3.2 µs). The word's fields share one load with the sequence's low bits, so
the protocol depends on **8-byte single-copy atomicity of racing reads** across both links: an
aligned QW access is a single TLP, but PCIe leaves racing-read granularity unspecified, so the
mailbox test's `word-atomicity` fuzz (both directions, beside 64 MiB copy loops on both links,
every write changing both 32-bit halves) is its qualification. The startup nonce exchange
qualifies aliases and payload directions; it does not race. The prefill ring keeps
`ExpertWireHeader` with its 64-bit tickets. Aligned payloads use
`uint4` transactions. At T96 the primary ring's 48 payload slots total 47.6 MB plus headers, at
T48 23.8 MB, at C1 K3 about 2.0 MB; the split ring adds 48 slots for the widest second half
(`ExpertHelper::split_capacity`, at most 25 columns, about 12.4 MB; §12). These are small exchange
allocations next to the pinned host store of the tail, not a second expert arena. The primary
ring's compact CUDA source panels add at most 499,712 device bytes (T96). With a split ring the
CUDA side adds the split ring's panel set, each ring's copy of the halves' round inputs and write
scales, and the round's routed-id panel (`ExpertHelper::cuda_device_bytes`). None of them is a
host exchange allocation. Initialize backing storage once so
fixed-capacity DMA never reads uninitialized padding. Do not register any `ExpertHostStore` chunk with HIP.

For every round, `ExpertHelper::start_round(rows, width, split)` begins the helper's mailbox round
and `ExpertHelper::launch_round` (both called by `ExpertHelperSet::begin_round`) launches the
pre-instantiated HIP graph of the round's shape (T, and for a pipelined round the first half's
columns), serialized on one helper stream with reusable VRAM scratch: per layer L and packet (one
packet per layer, or two for a pipelined round, §12), one import kernel
(the bounded wait/import of request L, which also stages response L's publication word) and the helper Op, which takes the imported ID and weight planes as they arrive and writes
its BF16 rows directly into response L's mapped payload through the HIP alias. On the persistent
route (T ≤ 48, `kMoeHelperPersistentMaxTokens`) the Op publishes response L itself as its
completion signal: its last workgroup to finish release-stores the staged publication word into
the response word at system scope, so no kernel follows the Op on the response's critical path.
Rounds above 48 columns (K ≥ 4 ceilings) run the Op's grouped route with the BF16 return, which
takes no completion signal; a one-thread publish kernel queued after it writes back the device L2
and release-stores the same sequence. For a packet of fewer than 48 columns, the import kernel
copies populated request prefixes through the mapped aliases with one CTA per four columns,
each copying up to four compact tokens' activation rows in one batch of loads held in vector
registers (a native 16-byte vector type: HIP's union-based `uint4` array was placed in scratch,
which made every mapped load wait for itself; fixed-work `lanes-time`, two alternating runs:
C1 K5 −0.9%, C4 K5 −0.2%, C12 K2 −0.2%), plus one CTA that copies the ID and
weight planes with both planes' loads issued together, so the planes cost one mapped round trip
in parallel with the activation rows instead of two serialized round trips after one CTA's rows
(fixed-work `lanes-time`, two alternating pairs: R9700 busy −0.17 to −0.42 ms/round; rounds
C1 K5 −1.5%, C4 K5 −0.9%, C8 K3 −0.3%, C12 K2 neutral). At a packet width of 48 or greater
(`kExpertMailboxDmaTokens`), one import CTA acquires the request, followed by H2D DMA of all the
packet's rows into VRAM staging. Initialize VRAM DMA staging as well as host backing once.
The response needs no copy: on the persistent route the Op's epilogue stores spread over its
workgroups and overlap its own compute (a one-CTA export kernel cost 48 µs per layer at C8 K1,
T16); on the grouped route its combine kernel writes the mapped rows after the GEMMs.
The grouped route also rounds each per-route contribution to BF16 before the FP32 sum (its
implementation profile in `moe_helper_experts.h`), so a request's verify partial in a round above
48 columns is not necessarily bit-identical to the same columns in a narrower round. Both
routes round the final FP32 sum to BF16 on export.
Packets of 21–47 columns use mapped transfers because no measured crossover is established there.
The Op consumes device N/job counts, so graph shape does not depend on host routing results.
No device-side kernel launches, cross-runtime events, native uncancellable wait-value calls,
per-layer CPU thread dispatch or GPU-wide resident-worker barriers.

If N=0, CUDA publishes a SKIP publication word only and casts its local FP32 partial
directly to the BF16 MoE output: **no CUDA wait, remote output read or helper-vector add**. HIP consumes/acknowledges SKIP, zeroes job
counts, and its Op kernels do no jobs. The mapped path transfers no token payload. For packets
of 48 columns or more, prequeued DMA nodes still move all rows even for SKIP; the request DMA
is not device-conditional. Measure that queue overhead and the round-end drain explicitly.
Per-layer slots prevent consecutive skipped layers from overwriting unconsumed words.
Join the HIP completion event before reusing any slot for the next round, including an all-SKIP
round; CUDA's skip alone does not grant host reuse. For sparse DMA packets this fixed transfer
cost is a qualification risk.

Sequence equality, layer and shape checks of the publication word reject stale/late packets;
words are not reset per layer or graph replay. Requests: write payload → writer system fences →
group barrier → release store of the word; consumer leader acquire → group barrier → payload
read. For request DMA, the Op reads only after the stream-ordered copies complete. The publisher
issues the ingress loads at entry, overlapped with its copy, and validates the packet only at
publication: an ingress width other than the captured graph's, a ring narrower than it or N above
it records CUDA Protocol and then publishes a Failed word, so HIP drains at once. The publisher
reads no drain flags; a cancelled round's request may be published, which nothing licenses.
Responses: the import leader stages the response word (VRAM) before the Op in stream order; every
Op thread's payload stores precede a workgroup barrier, after which one thread counts the
workgroup out with an agent-scope acq_rel RMW; the last workgroup to count out then release-stores
the staged word into the response word at system scope. Happens-before is transitive
across the barrier, the agent-scope counter and the system-scope release, so every payload store
of every workgroup precedes the word; on gfx12 the
release store is `global_wb scope:SCOPE_SYS`, `s_wait_storecnt 0`, then the store at
`scope:SCOPE_SYS`, so the device L2 writeback of mapped stores precedes the word. Consumer
leader acquire → group barrier → payload read. A response is staged Failed (zero width and count)
when its import failed or was cancelled, after its failure record. Each consumer classifies a
matched word without another load: a drain flag loaded in the matching poll drains it; a Failed
word drains it as Cancelled (its writer recorded the cause before publishing, and a fatal record
keeps `fail(Cancelled)` a no-op); any other mismatch is Protocol. A cancellation or failure that
arrives after the matching poll is reported by the host's cancellation and failure checks at
finish; no such payload is licensed whatever the Op wrote. Abort/error status uses the same
ordering. Use atomics with the measured supported system scope, never
`volatile` as synchronization. Round sequences stop below 2^42 at an idle boundary rather than
wrap into a stale packet. Each round has at most one outstanding request per layer slot.
Each mapped load is a PCIe round trip on the layer's critical path, so a polling leader reads
the round's ingress line once, together with its first poll, polls the word with relaxed loads
issued together with the cancellation and both failure codes, and on a match issues one
system-scope acquire fence before the payload reads (the fence-based form of the leader acquire).
Drain flags guard no data and are always relaxed loads issued together. The request-DMA route
(packets of at least `kExpertMailboxDmaTokens` columns) adds the writer guard: the publisher's
sequentially consistent guard store, system fence and seal load before any payload store, and the
guard clear after publication; a failed import on that route seals the slot and waits for a
claimed writer before its DMA nodes run. The mapped route has no guard: HIP reads its payload
only after a matching publication, and the slot is reused only after both runtimes join.
Multi-CTA consumers (the CUDA response acquire and
the HIP request import below T48) acquire in every CTA's leader: the first CTA's leader alone is
bounded by the layer deadline, records failures and, on HIP, writes the count and stages the
response; the others only observe, and each of the first leader's early stops leaves a
cancellation or failure code that ends their unbounded waits. A request import whose first leader
sees a drain flag in the poll that matches licenses nothing: the count stays zero and the response
is staged Failed (observer CTAs, the route-plane CTA included, may still have copied their rows
or planes into staging, which nothing reads because the Op consumes only the zero count).

All device polling is bounded. The primary waits at most **5 seconds** for a layer's response,
counted from its own published request, so a helper that stops answering is found within them. A
helper waits at most **90 seconds** for a layer's request, because the primary publishes none while
its forward waits for n-gram or Engram rows from disk, and Linux aborts a stuck NVMe command after
30 seconds and resets the drive after 60; a helper that seals a request slot waits at most 5 seconds
for the writer that claimed it. Every wait also checks cancellation and a latched first-fatal-error
record containing sequence/layer/side. One persistent host watchdog observes response completion and
progress at coarse intervals while armed for a round, with a **105-second round deadline**, 15
seconds past the request wait. In a decode round older than a second it also queries the CUDA stream
once a second, so that a fault of the primary ends the helpers' waits. These are failure bounds, not
performance targets.
All 48 response words of the round's sequence disarm
it even if the host has not called finish; a host stall after completion is not a deadline error.
Finish blocks on the HIP stream and then the CUDA stream without a polling sleep. Runtime errors
are latched as typed Host failures only after the watchdog is disarmed and the round marked
inactive; a failed runtime join also stops/joins the watchdog and retains enclosing storage until
process exit, rather than terminating or freeing possibly reachable aliases. HIP resource owners
bind their creation device for operations and destruction. HIP failure details precede the
system-scope release store of their code. A failed source-seal wait poisons the
round and leaves N=0 instead of trapping the process; fixed DMA bytes never license failed jobs.
Driver wedges remain subject to the external whole-process deadline below.
On I/O exception between graph A and B,
request cancellation of unsubmitted work before draining; do not leave HIP waiting for layers
that CUDA will never publish. If both runtime joins succeed, no writer guard remains claimed,
and the only recorded state is host-requested cancellation, reset cancellation codes and
response seals at that idle boundary, retire the helper's pending execution and reuse its
storage. Sequence flags are never reset. Rethrow the original host exception under the existing
Program/request policy; no result from the discarded round is licensed. A fatal protocol,
deadline, helper or runtime error prevents this recovery. Fatal device causes may supersede
benign cancellation, including a bounded seal-wait deadline. If cleanup itself fails, retain
helper context with the original exception nested rather than hiding the root cause. Already-submitted normal request cancellation drains the round
and uses existing zero-publication semantics. On protocol timeout, the failed wait returns an
error and suppresses its copy; later helper jobs see cancellation/zero counts and terminate.
CUDA results must not be licensed/published or cached after any helper error, even if later
nodes execute to allow a bounded drain. Poison the Engine and fail outstanding requests with a
typed contextual error; do not reuse potentially advanced canonical state or retry on CUDA.

A KFD queue eviction can interrupt this wait without a helper protocol fault. In the
2026-12-01 RTX 5090 + R9700 replay with production Flash-Next settings and
`vm.compaction_proactiveness=20`, KFD recorded 523 ms of service eviction alongside
background compaction, with no reclaim scans in the observed service window. The longest
observed isolated eviction/restore pair was about 62 ms; all 36 requests completed. Unlike
the DeepSeek failures, no interruption exceeded the 5 s deadline of both waits in this replay.
Flash-Next is not immune to the same queue pauses. See the
[DeepSeek helper diagnosis](../../plans/deepseek-v4.1-flash.md#82-stages-after-m0)
for the limits of the comparison and the host mitigation.

Normal teardown: stop submissions, complete/cancel the active round, join both graphs and fill
stream, destroy graph executables, unregister HIP, then free CUDA-owned pinned memory and
helper VRAM. Check asynchronous runtime errors as well as launch results. If a driver/runtime
is wedged and no longer honors bounded kernels or API calls, in-process recovery is not
promised: use an external whole-process deadline, as in phase 0. No destructor may free mailbox
memory still reachable by either GPU. Do not add a permanent busy wave, power-policy changes
or sysfs writes; first-round clock-ramp cost is measured separately from steady state.

## 6. Graphs, state and continuation tiers

`Forward::capture_decode_graphs` still builds graph pairs for each B; `capture_spec_graphs`
(in `speculative_impl.h`) still builds them for each K/B. Partition/publish and bounded wait/import
are ordinary captured CUDA kernels. Keep the existing graph A layer-zero / host PLE gather /
graph B layers-1..47 split. HIP is submitted before A; layer-one wait may span that CPU gather.
Round sequence is uploaded through stable ingress storage, not captured as a by-value constant.

Add round begin/finish/cancel to `Forward::decode`, `speculate`, and eager `verify` (for parity),
including their exception drains. After CUDA replay completion, check helper status and join
HIP before returning sampled rows or licensing speculative output. `Forward::~Forward` drains
before its non-owning helper reference becomes invalid. `Program` member order constructs the
helper after capacity/extents planning but before filtered `ExpertResidency` and `Forward`;
destruction reverses that order. Construction is split in two: the helper constructor allocates
the CUDA link (mailbox, panels and eligibility words) before Forward captures, and `place` plans
the placement and allocates the HIP bank after capture. There is one owning helper and no hidden
allocation in Ops.

Mailbox aliases, ownership masks, helper banks, Op scratch, CUDA local/remote partial panels
and ingress storage live at fixed addresses for the Program lifetime. The CUDA panels are
allocated before capture, so the post-upload free VRAM that sizes the fixed pools already
excludes them; `Forward::device_bytes` carries no helper term. Report their sizes in
`Program::memory`, and do not stash asynchronous buffers in temporary `WorkspaceArena` scopes. Capture one HIP executable per actually supported
T/shape/transport, shared where T and bank views coincide, outside CUDA capture. Contents and
counts change; pointers and maximum extents do not. Ordinary cache mutation, flex borrow/return,
KV frontiers, request-lane membership and K/B selection need **no recapture**. Device, ownership,
capacity or buffer-address changes require an idle full Program reconstruction, not hot mutation.

The helper has **no per-request or continuation state**. Its immutable records are weight
placement; its activations, job lists and partials die at round completion. Do not add helper
fields to `State`, GDN/PLE snapshots, retained lanes, RAM/SSD images, live-suspension statistics,
raw n-gram history or DFlash pending features/calibration. The 116,139,008-byte base and
158,287,104-byte DFlash continuation payloads carry no helper fields. Tier operations already occur
at settled boundaries; helper completion joins that boundary. DFlash acceptance and
`resolve_speculative`/`commit_verify` remain authoritative and unchanged.

Transporting an image produced with helper arithmetic is still an exact byte copy of that
image, not a promise of bitwise identity to an independently executed CUDA-only history. The
represented model/codec is unchanged, so helper PCI address, placement and cache residency do
not enter the disk model fingerprint. Cached tails, like current cross-batch/chunk tails, retain
the arithmetic of their producer. Cross-mode restored execution is checked numerically; same-mode
save/restore and branch source preservation remain exact transport/state contracts.

## 7. Startup, RAM and diagnostics

Startup is ordered by placement, so no persistent host copy of a device-resident record exists
(§11.3). The
Program plans the fixed primary slots, initializes the requested HIP device and its exchange
resources, computes the placement and allocates the helper bank, the pinned P pools and the host
store of T. It then reads the artifact's records once: P records are copied into the 5090's
fixed-slot pools, H records go to the bank through **two reusable 16 MiB HIP-owned pinned staging
buffers** (CPU memcpy into staging, HIP H2D copy, event before buffer reuse; the staging buffers
need no CUDA registration), and T records are written into the store. Selected H records also
warm the 5090's flex slots directly from the read buffers. Exact record spans land at
256-byte-aligned destinations whose bank layout is fixed before the first record is read; matrix
scales and per-layer books transfer unchanged into separate helper metadata. Release the staging
after the fill; never create a second host copy or HIP-register the 4 GiB CUDA host chunks.

At the measured 6.472 GB/s host→R9700 rate, 25.7–33.2 GB costs **4.0–5.1 seconds bandwidth-only**,
plus CPU staging and allocation. This is an incremental startup estimate, not load-time evidence.
Validate actual bytes/counts, pointer ranges, supported codecs and geometry; verify the upload
with bounded per-record checksum readback compared to CPU checksums of the immutable spans.
This transport check supplements, not replaces, exact codec/oracle tests. Run one small
nonce-bearing request/response before graph capture/service readiness to catch unusable
registration/system visibility. That exchange qualifies the wire (aliases, payload directions,
64-bit publication words with both halves nonzero; it does not race, so 8-byte racing-read
atomicity is qualified by the mailbox test's word-atomicity fuzz instead); its one-CTA stand-in publishes as the Op's completion signal does, but the
Op's multi-workgroup publication path is covered by the Op's mapped-output test and the
production-graph exchange tests, not at startup. An enabled runtime device/API failure must surface before serving.

The host has 124 GB. The routed records occupy 50.289 GB (~46.8 GiB) in the artifact, but the host
holds only T: 50.289 GB minus the P pool and the helper bank, which is 6.1 GB at the measured
`--kv-capacity 800000` placement (P 13.7 GB, H 30.5 GB) and larger as KV capacity grows
(P shrinks), plus the embedding, checkpoint slabs, RAM tier, OS and table page cache. Mirror
refills add one reusable 2 MB pinned buffer, not a copy of the domain. Startup temporarily adds
the record pass's 192 MiB of read slots (twelve of 16 MiB, registered with both runtimes). The pinned exchange contains the decode
rings (sized to their packet capacities) and the two-entry prefill ring (§11.2). Preserve `EngineProgram::Impl`'s available-RAM check and
4 GiB floor, accounting for enabled-only allocations and configured RAM capacity. At C12 with
DFlash, three continuation slots alone are ~5.69 GB. Do not infer safety from physical RAM
minus experts or from phase 0's unloaded ~98 GiB availability. No whole-arena registration test
is needed for this design.

Log the helper PCI ID/name/gfx target, HIP/toolchain version, free/reserved/used VRAM, record
counts and bytes by codec and layer, CALIB route share, fixed/flex primary slots, remaining
codec counts, full-coverage feasibility at zero-flex, mailbox bytes/transport table, upload
seconds and validation result. Keep primary `expert-cache=<fixed>+kv-lendable=<flex>` separate
from helper VRAM; never add AMD bytes to CUDA free memory or KV capacity. `ProgramMemory` and
public memory reporting need an optional helper-device summary, absent/zero when disabled.

### Round timing

Every decode and speculative round records how long each card works and waits, the signal
for balancing work between the cards. The two clocks (the 5090's `%globaltimer`, the R9700's
constant wall clock behind `wall_clock64`) are not aligned, so every duration is formed within one
device; no field compares an instant on one card with an instant on the other. The existing
transfer kernels write the stamps with single-thread stores, inside the captured CUDA and HIP
graphs, indexed `[ring][layer]`: the R9700 into `ExpertHipRoundTimes`, a fixed region of the
pinned mailbox, and the 5090 into `ExpertCudaRoundTimes` in the Forward's device `RoundResults`
block beside the decode admit counters, which the round already copies to the host in one
transfer at its end (a mapped store from the acquire kernel, which otherwise only loads, made each
of its 96 split-round launches wait for a posted PCIe write and cost 0.6% of a C8/C12 round): the
5090's publish kernel stamps the end of its request
publication and the acquire kernel's first CTA its entry and the end of its response wait; the
R9700's import stamps its entry and the end of its request wait; and one single-thread kernel
after the HIP graph's last program fences and stamps the round end. After both runtimes join and
the round's state is committed, the host reads both stamp blocks (4.6 KB) and the request words
and route planes of the round's packets, and derives, per round
(`round_timing.h`, `RoundSides`):

| Field | Card | Meaning |
|---|---|---|
| `replay` | 5090 | stream span of the round's graphs (CUDA events), host gaps between them included |
| `5090-wait` | 5090 | sum over layers and halves of the acquire wait: the 5090 idles for an R9700 partial |
| `5090-busy` | 5090 | `replay - 5090-wait` |
| `5090-layers` | 5090 | first request publication to the last acquire's end |
| `R9700-lead` | R9700 | first import's wait: the 5090's work before its first publication (drafter included) |
| `R9700-wait` | R9700 | sum of the other imports' waits: the R9700 idles for a 5090 request |
| `R9700-busy` | R9700 | imports, request DMA, expert Op and publication: span less the waits |
| `R9700-span` | R9700 | first import's start to the round end |
| `helper-tokens`, `helper-routes` | both | per layer and ring: the packet's compact tokens N and active helper routes, from its request word and route plane |
| `tail-lookups`, `tail-misses` | 5090 | the round's admission-domain lookups and demand misses (decode admit counters, per round, not per layer); each miss moves one record by an admitted fill or a mapped read |
| `5090-link-MB` | 5090 | logical payload: `N x (5200 request + 5120 response)` bytes per packet plus each miss's record (2,764,800 B NVFP4, 1,996,800 B F3) |
| `R9700-link-MB` | R9700 | logical payload: the request rows it reads (all T rows on the DMA route, `T >= 48`, else N) x 5200 plus `N x 5120` |

Link bytes exclude publication words, polls and the speculative staging of the next layer's
records; with the per-card times they let a cost model rescale the exchange to another link
width. A round whose stamps are not in stream order or not all later than the previous settled round's
final stamps (a stamp it did not write keeps an older value), or whose request words (this round's Work or Skip packets) or shape
are inconsistent, keeps its counts but no durations and is reported as `invalid`; timing never
throws and never fails a round. Per layer and ring the 5090's publication-to-acquire span and
wait, and the R9700's import wait and busy time, are kept too. A 5090 wait above the
ready-response polling floor is exposed helper latency. The R9700's import wait also includes
work between layer exchanges on the 5090; the two waits are not complementary measures of one
layer's critical path. Without a helper only `replay`, `tail-*` and `5090-link` exist. Every round is recorded: the
stamps cost a few nanoseconds of device time each; on the host the round's route planes are
counted (up to 46,080 ids at 96 columns, a few tens of microseconds on the CPU between rounds) and
the rest is derived in a few microseconds. Fixed-work timing (`lanes-time`, two alternating pairs)
measured +0.16% at C1 K5, +0.19% C4 K5, +0.16% C8 K3 and +0.06% C12 K2 (and +0.06% C4 K5,
+0.28% C12 K2 over the fold-on-read trial head b031570f2), so there is no sampling. The Program sums rounds per shape class (rows, columns per row,
split) and writes one `round-timing` line per class to stderr at destruction, as per-round means
in milliseconds; `--speculation-log` adds one `timing` record per settled batch
([serving](../serving.md#speculation-and-route-telemetry)); and the parity tool's fixed-work
`--mode lanes-time` writes every round's sides and the steady per-layer means into `timing.json`.

## 8. Numerical and lifecycle qualification

The oracle is the complete formula in `include/ninfer/ops/moe_experts.h`: represented BF16 x,
exact signed F3-book/E2M1 decoding, E4M3 block scales, stored FP32 matrix multipliers, FP32 route
weights and shared scale; gate/up shapes `[640,2560]`, down `[2560,640]`. Use one independent
naive FP64 implementation, not CUDA output as the HIP oracle. That oracle must **not** round
its SiLU/product to match a kernel's BF16 staging. Exact BF16 code×block-scale decode and
byte-preserving transfers have independent exact criteria. BF16 WMMA/SIMT reduction, down-input
rounding and intermediate precision are qualified implementation profiles, not new semantic
requirements. No FP8 staging assumption for arbitrary F3 code×scale products.

The Op owner qualifies both codecs and mixed books/scales at real geometry, T=1,4,20,48,96 (and
N70 of 96 and T20 on the 96-token verify workspace),
repeated/distinct experts and partial ownership including empty/all-helper routed sets. Check
helper weighted partials, CUDA local partials and the final BF16 join **directly** against their
respective restrictions of the same oracle. Start from existing `moe_experts` output-error
criteria; specify and justify any HIP-profile criterion from cancellation-aware absolute and
relative error, never choose a tolerance just to pass the observed maximum. Stable summation,
finite results, route-slot association and both BF16 rounding boundaries (helper export and
join output) are separately checked; the local partial enters the join unrounded.

Program qualification extends `tools/parity/qwen3_8_flash_next/{parity.cpp,compare.py}` with the
helper option and matched teacher forcing. Run the existing 4×512 study-reference panel,
split-prefill/decode checks and long decode continuations, with NVFP4 KV as default; add BF16 KV
only to isolate the arithmetic change. Compare helper-on against CUDA-only at **identical C,
W, valid columns, context and forced input IDs**, reporting KL, top-1 and logit error. Use the
existing same-column numerical-floor approach: compare both modes to the independent study
reference and the measured valid-route envelope, and require no extra KL-tail/mismatch
regression beyond that declared envelope. Freeze the criterion before the candidate run. Do
not import the old mean KL 0.00452/0.01683 as a universal per-column tolerance or demand greedy
sequence identity across arithmetic profiles. Include the C1 W2/3/4 verification panel and
C5/C12 packed rounds; graph/eager in each identical enabled profile must agree exactly.

Exact state checks remain exact: zero/partial publication, rejected chains, K0 read-only records,
source-preserving disposable turns, retained/RAM/SSD/current/rewrite/occupy images and cross-lane
live suspension. Run affected Program/Engine real tests with helper enabled, including a decode
interleaved with another lane's >16K prefill and flex reclaim/return; compare full continuations
to an independently executed helper-enabled control, not to a different CUDA arithmetic history.

Repeat the existing server needle battery (standard/multi-key, greedy and p-less, 8K–260K)
and variable-tracking calibration fixtures at 32K/128K/260K. Needle baseline is 100/100;
tracking is not universally perfect: compare the matched scored cases and existing calibration
intervals, including its weak 128K cases. These test changed routed numerics at long context;
plausible text is not an Op or state oracle.

Cross-device nonce tests must cover repeated graph replay, SKIP→work→SKIP, changing T/K/B,
last-slot reuse, delayed/failed helper, missing CUDA graph B and cancellation teardown. Use
external process deadlines for injected driver/wait failures. CUDA compute-sanitizer memcheck
covers new packing, shared staging, import/join and captured overlap kernels, and racecheck
covers them only in CUDA-only tests (racecheck of a cross-device mailbox test wedged the R9700
into an amdgpu MES reset); add
production-dispatched cases to the sanitizer set. HIP is not instrumented by CUDA sanitizer:
report that limitation and use its independent oracle and exact stress/visibility checks.

## 9. Performance decision and falsifiers

Keep the target plan's historical model in its proper scope:
`replay ≈ 6.0 ms + miss_bytes / 26.8 GB/s` describes C1 Gen4 ordinary decode. At larger C/W,
use that workload's measured non-PCIe cost. This host's newer Gen5 native measurements use
~48 GB/s mapped expert reads or ~53 GB/s transfer modeling; do not charge Gen4 miss cost to a
Gen5 A/B. Phase 0b mailbox timings use the chipset-connected R9700 and remain the exchange basis.

For a changed layer use

`new_layer = dense_layer + split + max(local_experts_with_residual_misses, exchange + hip_experts) + join`.

Sum actual per-layer overlaps and host/graph-boundary costs. Do not subtract all helper bytes
and then assume its work is free, or add exchange to every local kernel despite overlap.
With full residency, residual miss bytes can approach zero after warmup, but helper compute
and synchronization remain a serial dependency at every joined layer.

| Recorded miss workload | Elimination opportunity at 26.8 / 53 GB/s |
|---|---:|
| C1 ordinary, 99–126 MB/token under pressure | 3.69–4.70 / 1.87–2.38 ms |
| C1 W4 trace, 165.7 MB/round | 6.18 / 3.13 ms |
| C4 under 500K KV, 1024 MB/round | 38.21 / 19.32 ms |
| C5 fixed K3, 2259 MB/round | 84.29 / 42.62 ms |

C1 K3's T4 exchange basis is ~1.42 ms per 48 layers, or ~0.79 MB of avoided expert miss bytes
per active layer at Gen4 / ~1.56 MB at Gen5 just to pay 29.344 µs. Helper expert time and overlap decide the
rest. Thus a **modest C1 win is plausible, not guaranteed**; at the observed low-miss C1
12 MB/token case (0.45/0.23 ms PCIe), communication alone may lose. For C5 K3, the ~6 ms T20
exchange basis is small against 43–84 ms of historical misses, making a substantial gain
plausible if helper kernels sustain useful small-expert bandwidth. C5 product default starts
K2, T15, not T20; its miss bytes and helper unique-record reads must be measured separately.
Do not turn the K3 example into a default throughput prediction. An illustrative 20 MB of helper
record reads/layer already takes ~70 µs at the measured 287 GB/s read floor, before unpack/math;
CALIB assignment shares alone cannot establish that volume or a speedup.

Required priority A/Bs, with the same source baseline plus only the helper integration and
separate binaries/build directories (no checkout/reset while another agent works):

- Public Engine `ninfer_qwen3_8_flash_next_parity --mode lanes-bench`: C1 **fixed K3**, then
  C5 **product default** (adaptive K≤3, initially K2). Use the explicitly named DFlash artifact,
  external int8 n-gram table and `out/flashnext/long_tokens.i32`; 4096-token prompts, 512 outputs,
  chunk 4096, super-chunk 16384, **fixed context 8192**, automatic KV and NVFP4 KV. Extend the
  existing Engine-only benchmark's options; do not route inference through private Forward.
  Include a matched C5 500K explicit-KV case to exercise fixed/flex pressure, not a broad sweep.
- HTTP: same `serve_bench.py` technical/story tasks, nonces, sampling and 1024 outputs as
  `docs/performance.md`'s native Flash-Next comparison. Compare client C1 K3 and C5 default,
  recording startup concurrency 8/context 65536/automatic capacity for comparability. A matched
  startup-C5 run may answer a separate budget question, not replace that control. Keep RAM/reuse
  settings identical and record actual K histograms, accepted length and committed tokens.
- At least three alternating paired runs after one warmup for the two priority cases; report
  median/range, decode/drain throughput and HTTP TTFT/ITL/wave throughput. Keep cold upload time
  separate. Fix workload/context/sampler, not probabilistic output hashes. Stop extending the
  panel when it answers whether the opt-in path improves the intended workload.

Instrument per-layer helper rows/unique experts, local hits/residual miss bytes, split/join,
helper import/compute/publish and exposed CUDA wait; report mailbox prequeue/drain host time.
Use whole-inference attribution only if these fail to explain end-to-end results; kernel
profiling follows a demonstrated bottleneck. Any expert-kernel tuning follows `tools.kdev`
and the [kernel-iteration rules](kernel-iteration.md), owned by the Op agent.

Falsifiers: registration/visibility or bounded shutdown fails; same-column numeric/state gates
fail; full-coverage steady rounds still read helper records through the CUDA miss path; helper
compute plus exchange consistently exceeds the eliminated/overlapped work; C5's gain vanishes
in HTTP; or C1 K3 is materially slower outside paired-run variation. Do not claim a C1 win on
synthetic signaling or hide startup/drain/prefill regressions. A C5-only win can justify the
explicit opt-in deployment with that limitation documented; a failed priority screen is a
reason to stop and resolve the measured bottleneck, not enable the helper by default.

## 10. Contract updates and implementation packages

This plan does not itself amend the active product contract. Implementation must update these
existing authorities together:

- `AGENTS.md`: retain one NVIDIA primary, one resident model and C1–12 scheduling; explicitly
  permit one startup-selected gfx1201 expert-compute helper for this identity only. Amend the
  single-GPU/all-compute wording narrowly, core raw HIP/mailbox ownership, Op ownership and
  Flash-Next placement/scheduling ownership. This is not a general ROCm port or multi-GPU Engine.
- `README.md`, `docs/cli.md`, `docs/serving.md` and executable help: opt-in build/environment,
  `--expert-helper-pci`, supported identity/device, startup failure behavior, unchanged defaults,
  local-only prefill, RAM/startup costs, numerical profile and qualified performance scope.
  No OpenAI/Anthropic request/response schema extension or protocol compatibility alias.
- Target plan/artifact binding notes: compiled CALIB profile and exclusive decode placement;
  record layout and artifact inventory unchanged. `paged-kv-cache.md` and
  `concurrent-inference-architecture.md`: helper weights are not KV/state, and settled rounds
  include helper completion without changing interruption, reservation or suspension policy.
  `docs/performance.md` records only qualified Engine/HTTP results; code-quality/build notes
  document the optional toolchain and honest HIP sanitizer limitations.
- Tests: CLI/server valid/malformed/empty and OFF-build rejection, wrong-target rejection,
  missing PCI device/startup failure, enabled upload/exchange, exact partition/cache exclusion,
  all-local/all-helper/SKIP, numerical partial/join oracles, graph replay, lifecycle/continuation,
  prefill isolation and serving smoke. Retain OpenAI/Anthropic schema tests unchanged in meaning;
  add an enabled real smoke configuration, not helper JSON fields or source-string tests.

Ordered ownership packages, allowing parallel implementation without shared-file edits:

| Package / owner | Files owned and deliverable | Verification before handoff |
|---|---|---|
| 1. HIP expert + build owner (already active) | HIP Op contract, `src/ops` HIP implementation, its tests, and **all CMake files**. Own gfx1201 compilation/link recipe and opt-in test registration. Agree bank/active-assignment/N interfaces with integrator; no core/target scheduling in the Op. | Independent exact codec and FP64 Op oracle at real shapes; measured expert costs T1/4/20/48; Werror and applicable quality gates. |
| 2. Integrator, parallel with 1 | New `src/core/hip_device.*`, `expert_mailbox.*`; no CMake or `src/ops` edits. Provide a source-list request to owner 1. | CPU compile checks where applicable; dual-runtime nonce/sequence/SKIP/cancel/deadline/idle teardown and CUDA memcheck/racecheck after build wiring. |
| 3. Integrator, after interface agreement | New target `expert_helper.*`, compiled profile/tool, `expert_residency.*`, `program.*`: actual capacity plan, immutable upload, filtered warm start, helper lifetime and memory report. No edits to Op tests owned by 1. | Exact placement/byte budget from independent CPU model, upload transport check, full/no-flex and undersized-capacity cases, unchanged flag-off allocations. |
| 4. Op owner, while 3 proceeds | CUDA partition/local-partial/join and cache eligibility in contracts, wrappers and launchers; corresponding existing/new Op tests. All `src/ops`, `include/ninfer/ops` and Op-test changes stay with this owner. | Full/partial FP64 oracle and exact masks; filtered admit/frequency/stage model, unaffected default/window/fill/commit behavior; captured overlap memcheck/racecheck. |
| 5. Integrator, after 2–4 | `forward.{h,cpp}`, `verify_impl.h`, `speculative_impl.h`: stable storage, graph seams, prefill exception, begin/finish/cancel and publication error fence. Integrator owns target runtime files exclusively. | Same-column Program parity, C1/C5/C12 and K0–3, graph/eager, prefill interleave, flex transitions and exact state/tiers. |
| 6. Integrator, after 5 | Engine/CLI/serve option plumbing and diagnostics; parity benchmark option; active docs. Own product/target tests only **after** their file list is agreed with Op owner; CMake registration still goes through owner 1. | OFF and ON builds, ON-without-flag no HIP initialization and unchanged inference, parser/startup errors, Engine real lifecycle and OpenAI/Anthropic smoke. |
| 7. Integrator with Op-owner fixes only at measured bottlenecks | Priority Engine/HTTP A/Bs and active numerical/performance evidence; no speculative scheduler retuning. | Numerical panel, needle/tracking, paired speed results and limitations; affected fast units/clang-tidy/format/lint gates. Full merge gates only for an actual merge. |

Until handoff, the concurrent Op/CMake/test owner keeps those files exclusively. Resolve API
changes through that owner, not overlapping edits or a second helper Op. This design task writes
only this document; it does not execute any of the implementation or GPU-verification packages.

## 11. Second stage: both-card prefill, streaming load and a cold host residue

Starts after the decode qualification of §8 passes. It changes the product contract above:
with a helper, prefill also runs on both cards, and host RAM holds only the experts neither card
keeps. The CUDA-only configuration keeps its pinned 50.3 GB store and streaming windows; its
records are read by the same loader (11.3).

### 11.1 Three-tier placement

Placement stays static for the Program's lifetime and is still computed after the KV, lane,
workspace and helper reservations. Counts come from the compiled profile, generated from the
served route-profile JSON.

- **P, pinned on the 5090:** the highest-count records filling every fixed slot of both codec
  pools (the 11% NVFP4 split is unchanged). P is written once at startup and never evicted.
- **H, on the R9700:** as in §3, taken outside P in bank order (NVFP4 first while the F3 tail
  this leaves fits the flex slots, then descending `count / record_bytes`) until its measured
  record budget is full.
- **T, the tail:** everything else. It lives in a pinned, device-mapped **host residue** that
  holds only T. On the 5090, T uses flex slots, filled at startup, on demand and by the background
  refill, sharing the pool with mirrors of H by weighted value (§11.4). When a T
  record is not resident, `moe_experts` reads it
  through its mapped host address, as it does today. NVFP4 records of T are always read through
  mapped memory, because flex slots are F3-only; the bank order keeps T free of them whenever
  the bank holds the NVFP4 complement and the F3 tail fits the flex slots, and `expert-helper decode lookups` reports any that remain as
  `T-NVFP4-mapped`.

When P and H together cover all 24,576 records, T is empty: no host residue and no flex demand.
Small KV configurations reach this (§3, capacity table). At `--kv-capacity 1000000` with 8
lanes, the planning estimate is P about 12 GB, H 33.3 GB and T about 5 GB, about 2,400 records
and 0.14% of route assignments in the VM profile. The startup log reports the actual values.
`plan_expert_helper` computes the three tiers with exact byte totals per tier and codec
(`primary_*`, `helper_*`, `tail_*` of `ExpertHelperPlacement`); `local_eligibility` keeps its
meaning, P union T.

`ExpertResidency` owns the fixed slots holding P and manages the flex pool for F3 records of T
and mirrors of H. Mechanism:

- **Admission domain.** `ExpertHelperPlacement::admission_mask` marks the F3 records of T. It is the
  `eligible` bitset of `moe_expert_cache_admit` and `_stage` and of the refill select, uploaded
  once next to `local_eligibility` (P union T, which still selects the 5090's routes and the
  partition). P is outside the domain like H, and NVFP4 records of T are too: the NVFP4 pool has no
  flex slots, so they stay mapped reads. Frequency counts, lookups and the hit counters therefore
  cover the F3 tail only; the global route profile is unchanged.
- **Pinning.** Each P record takes the next fixed slot of its codec in ascending layer-major order
  (`ExpertHelperPlacement::primary_slot`). Only its `expert_table` entry names that address. It has
  no CLOCK owner or reference state, its `slot_index` is -1, and it is outside every eligibility
  domain. Thus the cache invariant (table names an admittable slot iff `slot_index >= 0`) holds
  for every record an Op examines.
- **CLOCK range.** The F3 pool view contains just the zero-based flex slots; the NVFP4 pool view
  is empty. Admit gives up its remaining misses after one lap in which every slot is protected,
  so tail misses with all flex slots lent cost one pass over the flex slots and stay mapped reads.
  Before replay, placement writes the final eligibility and mirror bitsets and the mirror pacing
  flag into their stable device buffers. The flag preserves the rule that mirror lookups advance
  the frequency halving period only when the admission domain is empty.
- **Flex only.** T and mirrors share one F3 flex pool ranked by value at startup (compiled
  profile counts) and refill (live counts). The frequency halving period counts flex slots only
  (the longest period the Op accepts when there are none). Refill is off when neither T nor H has
  F3 records.
- **Windows.** In helper mode `expert_window_bytes` is 0: the windows are borrowed *fixed* F3
  slots (a window must be one contiguous run, which flex slots are not), and fixed slots are P.
  Prefill therefore borrows nothing and evicts nothing; records outside P and the resident tail
  (the NVFP4 tail and the non-resident F3 tail) are read through mapped host memory, which is
  what a window copy read anyway but without the overlapped bulk copy; H runs on the helper (§11.2).
- **Full coverage** (T empty): the admission mask is empty, P fills the fixed slots, and every
  flex slot is available to mirrors, whose lookups then pace the frequency halving (§11.4).

The startup log's `expert-helper tiers` line reports per-codec P/H/T counts, bytes and CALIB routes,
the fixed slots, the F3 flex slots and the admission-eligible count. The host store holds exactly
T (`ExpertHostStore` with a kept set; no chunk when T is empty). Read-path audit behind this: with
a helper, the 5090 reads a record from host memory only when `moe_experts` or
`moe_experts_local_partial` takes a T record through its mapped address (every NVFP4 record of T,
and the F3 records of T while non-resident), when an admission, stage fill or refill copies an
admission-eligible record (F3 of T) from `host_table`, when a KV extent borrow restores a flex
occupant's table entry, and when warm start copies admission-eligible records. Borrow restores
an address for a tail record and only a codec tag for a mirror; it does not read record bytes.
P is read from a fixed slot and H is read on the 5090 only from a published mirror slot (the
local Op leaves non-local table entries unread). No streaming window exists in helper mode.
`host_table` therefore holds address 0 with the codec tag for P and H, and that tag still drives
the route profile. A host-store read of any other record is a placement
bug: `ExpertHostStore::record` throws for it, and an Op that dereferenced address 0 would fault
rather than read stale bytes.

### 11.2 Prefill on both cards

As built. Every prefill sub-chunk of a layer (1 to 4,096 tokens, the helper's startup-fixed prefill
capacity `max(--prefill-chunk, 49)`; a larger chunk is rejected) goes through the grouped route of
`moe_helper_experts` (`kMoeHelperExpertsMaxTokens` = 16,384), whose `max_tokens` is
`max(tokens, 49)`.

- **Routes and join.** `moe_expert_prefill_routes` writes the I32 expert-id and FP32 weight planes
  `[10,T]` of all T tokens (helper-owned ids and weights, else the inactive sentinel and +0) from
  `moe_route`'s output and the layer's local bitset; they are the two planes of `MoeHelperRoutes`
  that the helper Op takes. There is no compaction, because nearly every token has a helper
  route. The helper returns **BF16** `[2560,T]` (a token without helper routes is exactly zero).
  `moe_expert_prefill_join` computes `BF16(local_fp32 + float(helper_bf16))`, with
  `moe_experts_local_partial` supplying the local FP32 partial for the P and T routes.
- **Link form.** A16 sends the BF16 activations (5,120 B per token). A8 runs `moe_activation_quantize`
  once per sub-chunk on the 5090 and sends the E4M3 codes with FP32 row scales (2,564 B per token),
  which the R9700's A8 profile consumes (`MoeHelperE4m3Rows`) and the 5090's local A8 route
  reproduces bit for bit. Routes add 80 B per token (two 40-byte planes) in both forms; the
  result is 5,120 B.
  The profile is `ForwardOptions::prefill_activation` (a typed `ops::MoeActivationProfile`); it
  selects the local prefill experts with or without a helper and, with one, the link form. Decode
  and verification stay A16 and use the BF16 return with FP32 addition in the join. Routed-expert prefill defaults to A8; select A16
  with `--expert-prefill-activation a16` in the CLI or server, or `--prefill-activation A16` in
  the parity tool. Dense prefill stays A16. See the plan's [A8 routed-expert prefill](qwen3.8-flash-next-plan.md#a8-routed-expert-prefill)
  for the speed and accuracy evidence.
- **Transport.** A prefill round is one mailbox round of `48 x sub-chunks` requests, indexed
  `k = layer * sub-chunks + sub-chunk`. Requests use a two-entry ring of pinned host memory
  (request and response headers, activation, scale, route-id, route-weight and result planes,
  each 128-byte aligned; entry `k % 2`), separate from the 48 decode slots and their protocol.
  The 5090 DMAs the planes to the entry and a one-thread kernel release-publishes the header; the
  R9700's wait kernel acquires it, DMAs import the planes into VRAM, the Op runs, one DMA exports
  the BF16 result and a one-thread kernel release-publishes the response, which the 5090 waits for
  in a kernel before a DMA lands it in VRAM. Unlike decode (§5), the Op does not write the
  response in place and does not publish it with its completion signal: a sub-chunk's result is
  up to 20 MiB, which one stream-ordered DMA moves at link bandwidth, and the export kernel's
  release follows that completed copy, so the ring keeps its own export step while the decode
  slots keep the direct response published by the Op (by the publish kernel that follows the
  grouped route above 48 columns). Ring waits are one thread each and poll the ticket together
  with the abort line and both failure codes in relaxed loads, with a system acquire fence on the
  match, like the decode slots.
  Headers carry the ticket
  `(round << 20) | (k + 1)`, unique across requests and rounds, so stale entries never match and
  flags are never reset. Helper work for a request is queued eagerly right after its CUDA
  publication, so no helper wait can precede an enqueued publish. Waits are bounded at 30 s and a
  prefill round at 300 s (the watchdog completes on the last request's response); failures,
  cancellation and poisoning are those of §5. The R9700 imports and computes on its main
  stream and uses an ordered second stream for result DMA and publication. Per-entry events
  protect the two VRAM result and count slots until publication; input staging and expert
  scratch stay single-buffered. A cancelled prefill response carries `Cancelled` in the header,
  so the primary can classify it from the acquired ticket without observing the host flag.
  Cancellation does not skip the ticket waits for queued copies; a flag alone cannot release
  a ring slot. A fatal code on either failure line, or the host's abort line, ends every ring wait
  at once: the host writes the abort line when the round watchdog expires (with a Host
  `Deadline`) or finish observes a runtime fault (a CUDA stream error or a failed HIP join, with a
  Host `Runtime`), and a poisoned round is never
  recovered and its backing is freed only after both runtimes join, so the queued copies it lets
  run move only unlicensed bytes. A stalled peer therefore costs one 30 s wait deadline per round,
  not one per queued request, and the 300 s round bound holds. Only the import stream writes the
  HIP failure line. Finish and cancellation drain
  both streams, even for partial submission. The measured reserve includes both result slots and streams;
  startup exercises the mapped response DMA, the export kernel and the prefill expert kernels
  before measuring that reserve.
- **Overlap.** In the layer-major schedule each sub-chunk publishes its request before its local
  experts. The join of sub-chunk s (collect, `moe_expert_prefill_join`, injection, feature capture)
  is enqueued after the mixer and routing of s + 1, so the helper's work and both transfers overlap
  the 5090's work on the next sub-chunk; request k + 2 reuses entry k % 2 only after request k was
  collected. Only each layer's last sub-chunk waits for its round trip. The deferred join keeps
  two prefill staging entries for FP32 local partials and hyper-connection write scales on the
  5090, separate from the single whole-round decode local partial panel.
- **Memory.** The helper allocates its prefill workspace and the activation, scale, route and
  BF16 result planes before measuring the reserve (together about 321 MiB at 4,096 tokens). These
  are reused at every context length. The 5090 adds about 111 MiB of prefill panels before its
  graph capture and cache planning, and the pinned mailbox grows by about 81 MiB. The startup
  line `expert-helper ... nonrecord=` reports the measured HIP non-record total and the prefill
  share; `prebank=` is the HIP measurement before the record bank. `cuda=` and `mailbox=` are
  separate panel and host-allocation sizes, not amounts to add to the HIP measurement.
- **Windows.** In helper mode there are no streaming windows and no per-super-chunk window copies.
  P is resident; H runs remotely; T is read through mapped memory.
- **Numerical profile.** Both cards store per-route contributions by one shared profile
  (`kMoeFp32ContributionMaxTokens` in `ninfer/ops/moe_expert_record.h`): every call above 48
  tokens, the R9700 grouped route and the 5090's `moe_experts` and `moe_experts_local_partial`
  alike, computes each contribution in FP32 and stores it rounded once to BF16 before the
  slot-ordered FP32 sum (about 1.5e-3 relative RMS each, within the Ops' FP64-oracle criteria);
  decode and verification rounds of at most 48 columns keep FP32 contributions on both cards, and
  verification rounds of 49 to 96 columns, which also take the grouped route, store BF16 ones on
  both. Prefill, decode and verification all round the helper's FP32 partial to BF16 on export.
  The join widens it exactly, adds the unrounded local FP32 partial, and rounds the result to
  BF16. These are separate rounding boundaries, in addition to any per-route rounding above.
  The shared A8 activation profile (about 4e-2 relative L2 per expert product) is prefill-only.
  The prefill profiles use the OFF-versus-ON method of §8's tonight gate: a teacher-forced 4x512
  panel with mean/p99 KL and top-1 against the same reference. Decode return precision is checked
  separately with helper-on teacher forcing against the FP32 return and an A16 rounding control.
- **Measured (teacher-forced 4x512 panel, prefill mode, chunk 512, NVFP4 KV, KL against the
  study reference over 2,044 positions; rows predate the BF16 per-route contributions of both cards).** The route floor is OFF prefill versus OFF decode: mean
  0.0113, p99 0.166.

  | Run | KL mean | p99 | top-1 | Pairwise KL mean / p99 |
  |---|---|---|---|---|
  | OFF A16 | 0.01683 | 0.230 | 0.9604 | |
  | OFF A8 | 0.01557 | 0.237 | 0.9638 | 0.0151 / 0.192 versus OFF A16 |
  | ON A16 | 0.01493 | 0.258 | 0.9599 | 0.0115 / 0.161 versus OFF A16 |
  | ON A8 | 0.01732 | 0.280 | 0.9633 | 0.0142 / 0.173 versus ON A16 |

  ON A16 is at the floor against OFF A16. A8 is as close to the reference as A16 in mean and
  top-1, but its differences from A16 (mean 0.014 to 0.015) exceed the floor. The panel re-run
  with BF16 contributions on both cards is in the plan's [A8 routed-expert prefill](qwen3.8-flash-next-plan.md#a8-routed-expert-prefill)
  section. Decode-forced (position 0 prefilled through the helper): OFF mean 0.01405, p99 0.192,
  top-1 0.9653; ON 0.01556, 0.219, 0.9614.
- **Interruption** stays at 16,384-token super-chunk boundaries. A helper prefill round
  completes or poisons like a decode round. There is no CUDA-only fallback. A super-chunk's sink,
  observer and state advance run before its round is joined, so on a failed round they see
  provisional data and the helper is poisoned.

### 11.3 Streaming load

No artifact page cache and no 50 GB temporary. `artifact::Reader::stream` reads a list of file
ranges with `O_DIRECT` on six worker threads, each alternating between two 16 MiB slots of one
pinned 192 MiB block (`PinnedReadBuffers`). ZFS splits every direct read into 128K record reads
under a per-drive cap of 10 active sync reads; one request at a time leaves the drives idle
between requests (1.5–4.7 GB/s by file region), while six concurrent 16 MiB requests keep both
mirror children busy (5.9–6.7 GB/s on this host, 8.47 s for the 50.2 GB of records;
`plans/flash-next-startup-load.md`). A chunk is a pure function of its range and the slot size:
whole units (records) of one range, with the 4096-byte alignment prefix inside the slot, and
chunk boundaries of unit-1 ranges on multiples of the slot size. Chunks arrive in no particular
order and run concurrently; each record's destination is keyed by its index, so the order cannot
change a byte or a placement. A slot is read again only after the completion its consumer
returned has run. The consumer queues CUDA copies into P slots and warm mirror slots on the load
stream and passes each H record to the HIP uploader, which DMAs it straight from the slot (place()
registered the slot block with HIP before the helper's memory measurement); the completion waits
for the slot's CUDA event and then its HIP fence. A failing chunk synchronizes the load stream and
settles the upload stream before it throws, and the Program's guard ends the HIP registration
before the slots are freed. T records are copied into the host store on the worker. The slots are
the only transient host memory besides the residue.

- Non-expert tensors (`artifact::materialize`) use the same reader for device tensors, the mapped
  host embedding and retained resources; only the small directory is read through the mapping.
- Both configurations use one loader, `ExpertRecordSource::stream`, which the Program calls after
  its placement is final (`load_expert_records`): each chunk's records go to the sink on the
  reader worker that read them. The CUDA-only configuration copies every record into
  its 50.3 GB store, which removes the page-cache copy of 55 GB. The helper configuration plans
  warm mirrors from placement, the routing profile and startup flex capacity before reading any
  expert records; selected H records are copied directly from the read buffers to both devices.
  Residency publishes those mirrors after the record pass. The record source reopens the
  artifact by path, so it outlives the `artifact::Reader` that bound the model.
- Programs built one after another on one `LoadedModel` without a helper share the model's one
  full store (`LoadedModel::full_expert_store`, filled by the first), so the 50 GB is read and
  pinned once. A helper Program streams per Program, because its placement (fixed slots, helper
  bank, tail) is its own.
- Verification: H records are checked by the uploader (GPU per-record U64 checksum against the CPU
  checksum of the slot bytes it transferred, before readiness). P, T and the CUDA mirror payloads are not
  read back at startup. The Program checks that every placement tier and the warm mirror set
  received exactly their record counts. Placement partitions the 24,576 records before the pass;
  before the first tail write the store is checked to keep exactly T. Every record's SHA-256 from
  `ExpertRecordSource::stream` is checked
  against a sequential direct read of its tensor, with the index derived from the codec map
  (`ninfer_artifact_direct_stream_real_test`), and the chunk-to-record mapping by
  `ninfer_flash_next_expert_record_source_test`. The startup line reports the whole record pass
  as `record-pass-seconds`.
- Overlap: the n-gram resident tier's scan runs on its own thread during the pass (it reads its
  own SSD; both share the chipset uplink), and the Engine's checkpoint slab and KV RAM tier are
  allocated and registered on another thread while the dense weights load, before the Program
  measures device memory. The dense load allocates backing and slots before streaming, so
  State, DFlash, helper setup and graph capture can run against stable addresses. Graph capture
  does not replay the graphs or read dense values. The Program joins the load before measuring
  fixed-slot capacity or calling helper placement, which reads the dense matrix scales. Without
  a helper the Program joins before opening the full routed-record pass. A failed join is
  sticky: every later join rethrows the load error. The Engine parses the tokenizer and template
  on another thread from the retained resources and joins it before publishing the target, so a
  parse error surfaces only after the Program is built.
  Tail and adaptive-slack registration also overlaps streaming, after
  fixed pools and read slots exist. Only registration can change free device memory between its
  budget samples. Each chunk waits on the registration result before writing its first tail record;
  a registration failure propagates to the reader and aborts startup.

### 11.4 Mirrors of helper records in flex slots

The flex slots are idle KV extents (`KvExpertExtents`); the fixed slots hold P. At
`--kv-capacity 1000000` with 8 lanes the startup log reads `fixed-slots=522/5860
flex-slots-F3=5376 admit-F3=1913`: all 5376 flex slots (64 extents of 84) are KV, and T needs 1913
of them, so up to about 3,460 flex slots hold nothing T can use. They now hold mirrors: copies of
F3 records of H (`ExpertHelperPlacement::mirror_mask`, `mirror-domain-F3=` in the tiers line).
NVFP4 records of H cannot be mirrored (flex slots are F3-only).

- **Execution.** `moe_expert_partition` takes the layer's `expert_table` and `host_table` columns and
  makes every resident expert local: the round's local set is P union T union the resident mirrors.
  It writes that set (`ExpertRoundPanels::routed_local`), which `moe_experts_local_partial` reads,
  so a mirrored route runs on the 5090 from the slot copy and is absent from the mailbox request.
  The tables are read on the device, so captured graphs need no recapture.
- **Mirrored-route side.** A startup-fixed table (`src/runtime/expert_offload/expert_side_table.h`) names, per round
  shape class (rows, packed columns per row, split; the classes the round-timing ledger reports),
  the card that runs a route whose record is resident on both cards: `ops::MoeMirrorSide::Primary`
  (the execution above, the default for every class) or `Owner` (side-table token `owner`),
  which runs the route on the helper that holds the record's master copy and leaves the partition's
  local set at P union T, so mirrored routes join the mailbox request and run on the R9700 from
  the master copy. The table is the parity tool's `--expert-side-table` file (format in the
  header), derived offline from the per-class coefficients `lanes-time` writes; the Engine always
  runs the default table. `ExpertHelper` uploads it once, before any graph is captured, as I32
  [192] beside the eligibility masks; each partition reads the word of its round's class, whose
  address the captured graph fixes, so the table adds one word read per layer and no feedback
  loop. Admission is unchanged: it still protects and counts the mirrors an Owner round routes, so
  in such classes `mirror-hits` counts lookups the helper served and refill ranks mirrors by
  lookups that did not use them. A round's outputs are a pure function of its inputs, the
  residency at its start and the table; with the default table they are the base round's, bit for
  bit.
- **Activity.** The cache's `ops::MoeMirrorState` carries, beside the domain, a device word pair
  `activity`: whether placement is open (the gate below, which `ExpertResidency::set_flex_held`
  writes in stream order when it changes) and the number of flex slots that hold a mirror or a
  pending refill reservation of one. The Ops keep that count exact: refill select adds the mirror it
  reserves and subtracts the mirror it replaces, admit subtracts every mirror victim, and the KV
  reclaim's borrow subtracts every mirror it evicts; warm start sets it. While the count is 0 the
  partition reads neither table column and uses the static split; while both words are 0 (a filled
  KV pool after its reclaims took the last mirror) admits run without any mirror step and settled
  rounds request no refill. Both decisions are device reads inside the captured kernels, so graph
  topology and addresses do not change; with no mirror resident the round is the base round, bit for
  bit, and pays one extra read of the activity per partition and admit.
- **When the split changes.** Only warm start and refill (settled boundaries) place a mirror;
  refill replacement, KV reclaims (`moe_expert_cache_borrow`) and demand admission remove one.
  Every admit receives the mirror state (`ops::MoeCacheMirrors`): it protects the slots of the
  mirrors its call routes, like routed tail records, so the partition's local set stays valid
  until the layer's local partial; any other mirror is an ordinary CLOCK candidate. Graph and eager
  execution from the same cache state remain bit-identical; two runs agree only while their mirror
  histories do (lanes-check reports its graph/eager comparison with the helper), so greedy output
  can depend on prior traffic. The default Engine suite with `--with-helper` therefore holds a
  request repeated after a capacity wait, prefill interruption or cancellation to its solo run's
  first token (prefill keeps the static split) and to a B1 Program replay of its published history.
- **Admission.** Decode/verification admits count routed mirror-domain records in the live
  frequency state (prefill admits do not), without advancing its halving period: helper-F3 lookups
  outnumber tail lookups many times over (30 to 1 at high-fill C8), and pacing the halving by them
  would age the tail's TinyLFU counts that much faster and degrade its admission filter. With full
  coverage (T empty) nothing else advances the period, so there the mirror lookups pace it
  (the activity's `kMoeMirrorPaces` entry, which placement sets, so a graph captured before
  placement follows it).
  Placement is open whenever a helper bank can supply mirrors and the cache holds any flex
  slots. `moe_expert_cache_refill_select` ranks candidates by value: `W × count` for T and `count`
  for a mirror. A nonresident mirror still needs at least two counted lookups since the last
  halving: its refill transfers 2 MB to save a few microseconds per use. The highest-value
  candidate takes the highest empty slot, or replaces the least valuable occupant of either class
  only if its value exceeds that occupant's by more than one unit. Candidate ties favor T and
  then lower record code; victim ties favor the lower slot. Demand still uses GCLOCK 8 and its
  existing frequency filter; a T miss can take a mirror victim only if its weighted value clears
  the same deadband, using the counts after that layer's lookup. Demand cannot place mirrors.
- **Benefit weight.** One use of a resident tail record avoids a 2.0 MB mapped read inside the
  5090's expert kernel (about 42 µs at 47–49 GB/s); one use of a mirror saves the R9700 about
  4.3 µs (C8 attribution). At C1 the 5090 is critical, so the cost ratio rounds to 10. At C8 the
  R9700 is critical and the tail read hides under the join wait, so the ratio falls to the
  conservative integer floor of 1. There is no steady per-layer join sample on the host:
  `wait_response` measures its deadline on device and exports no elapsed time; the Program's
  replay timing and helper completion cover whole rounds. Rather than instrument the mailbox
  or add synchronization, `flex_tail_weight` uses a rounded linear interpolation in active
  request rows, clamped to C1–C8 (C4: 6). Verification columns do not increase C. Warm start uses
  the Program's configured lane count, demand uses the shape of its round (C1 weight at prefill),
  and refill uses the latest settled round's width, seeded from startup. The demand weight is
  fixed by the graph shape, not updated in a captured node.
  One unpublished refill at a time may be reserved at a settled boundary with zero local demand
  misses in the latest round and no active prefill. While placement is open, each settled round
  requests a refill; otherwise only extent transitions request it.
- **Refill transfers.** Tail refills keep the mapped-host CUDA copy path. A mirror selection
  reserves its slot but emits no mapped copy. When CUDA selection feedback is ready, the runtime
  launches HIP D2H from the immutable bank on a separate HIP copy stream, into one
  1,996,800-byte host buffer registered with both runtimes. At a settled boundary it polls the
  HIP event and then queues the CUDA H2D to the reserved slot on a refill stream of the
  residency's own, so KV-tier transfers on the shared copy stream never delay it. Publication
  follows the CUDA event. Before KV reclaim, prefill or scoring, a queued CUDA copy (tail fill
  or mirror H2D) publishes after a stream wait. If a mirror's H2D was never queued, the
  reservation is released without a host wait (`moe_expert_cache_refill_release_mirror`: slot
  empty, mirror count less one). Any queued HIP D2H drains independently into the same staging
  under its original 30 s deadline. Refill service polls that D2H even when it cannot start a
  refill. An idle Engine services refill work again after 1 ms; while that D2H stays busy the
  delay doubles per poll up to 64 ms, so a healthy drain settles at the first poll and a hung
  R9700 costs about 470 polls before its deadline, not one per millisecond for 30 s. A HIP error or a D2H still unfinished when polled at expiry poisons execution; a copy
  found complete after a long prefill does not. A new D2H starts with a fresh deadline only
  after the previous D2H and any H2D from the staging have completed.
  Mirror lookups are counted only while the mirrors are active (placement open or a mirror slot
  held), so with every flex extent lent nothing is spent on ranking candidates no slot can take;
  after placement reopens, a mirror again needs two counted lookups. Because placement stays open
  while any flex extent is held, the admit and partition mirror steps also run at high KV fill,
  where the earlier occupancy gate turned them off; the high-fill A/B below measured that fixed
  work as the cause of a 2.1% round-time loss, so the value-ranked pool must be requalified there.
- **Warm start.** The same weighted order over compiled counts puts the most valuable records
  in the highest flex slots. A zero-count tail can use a slot only after all positive-value
  candidates fit. Zero-count mirrors are not copied. Selected mirrors are copied from the
  startup record stream (`warm=` in the startup line), without HIP readback or a retained host
  copy.
- **KV reclaim.** Neither class has priority. KV takes whole extents lowest first, keeping the
  next extent adjacent to the low-page allocation frontier. This reclaims the coldest records of
  either class at warm start; live swaps can change that order, but reclaim needs neither a device
  readback nor record migration and never delays a reservation to preserve an expert. Refill uses
  the highest available hole to keep lower extents free of copies for as long as possible.
  `FlexDemand` still counts only T. A miss on a mirror still has a device-resident master; the
  second-hit gate is enough to compete for idle VRAM, not a reason to evict retained KV.
- **Capacity at realistic fill.** Flex slots exist only over unreserved KV extents: (pool − reserved
  tokens) / 15,616 tokens per extent × 84 slots. With 1M tokens and 8 chats of 100K tokens (800K
  reserved) about 12 extents (about 1,000 slots) remain, fewer than T's 1,913 records. Eligible
  mirrors can still occupy those slots if their value wins; with no flex extents neither class
  can occupy them. Fixed device memory goes to P, not to mirrors. The primary's graph allocations,
  32 MiB runtime headroom and planned host-memory mappings are not part of that capacity.
  A smaller `--kv-capacity` is the user's lever: it moves memory into fixed slots, so into P.
- **Prefill** splits by the residency at its round's start: `moe_expert_prefill_routes` and the
  prefill local partial use the local bitset, so mirrored records still run on the helper during
  prefill (it holds the durable copy); prefill admits protect the mirrors they route and weigh other mirror victims like
  decode admits. Mirroring prefill routes would move
  compute-bound prefill work onto the 5090, whose prefill is not idle, and would touch the prefill
  kernels; it was not done.
- **Numerics.** A mirror is an exact record copy, so a mirrored route equals the
  same record computed as a P or T record bit for bit (`moe_experts` test, mirror split). Moving a
  route changes which partial it joins (local FP32, including shared, or helper BF16) and which
  device's qualified profile computes it, so helper-mode decode now depends on the mirror set, which evolves
  with refill timing. There is no exact cross-placement contract to keep: helper-on decode is
  judged against the CUDA-only reference with the tolerance criterion of §8, and repeated
  helper-mode requests are equal only when the mirror set is.
- **Historical measurements** (e39de321 base against the earlier tail-first mirror policy,
  helper on, 1M KV, helper default
  `--draft-tokens 5 --adaptive-draft`, one interleaved pass; round time is decode seconds per batch
  round, yield is tokens per lane-round):

  | Case | Round ms base → mirrors | Yield base / mirrors | tok/s base → mirrors | Mirror hits (of H) |
  |---|---:|---:|---:|---:|
  | C8, 4K prompts | 37.54 → 32.92 (−12.3%) | 2.757 / 2.698 | 587.5 → 655.7 | 24.6% |
  | C4, 4K, offsets 0 / 5 / 11 | 27.92 / 29.86 / 32.01 → 25.21 / 26.33 / 26.66 | 3.68 / 4.02 / 2.99 → 3.60 / 3.38 / 3.18 | mean 479.8 → 520.6 | 27-30% |
  | C1, 4K, offsets 0 / 5 / 11 | 13.02 / 12.86 / 12.50 → 11.97 / 12.20 / 11.30 | 5.08 / 2.76 / 2.31 → 5.29 / 2.44 / 2.65 | mean 263.2 → 292.1 | 31-40% |
  | C8 high fill, 8 × 100K prompts | 25.48 → 26.01 (+2.1%) | 2.035 / 2.030 | 639.1 → 624.3 (−2.3%) | 1.9% |

  Rounds are faster in every 4K case (5-17%). Greedy texts diverge with the routing numerics, and
  their yield moves both ways (3 pairs higher, 4 lower), so per-offset tok/s varies more than the
  round time; a text-matched acceptance control (`dflash-acceptance --kv-capacity`) is pending.
  The decode-forced 4x512 panel, mirrors against base, has KL mean 0.0094 (top-1 agreement 97.2%),
  below the helper's own on/off difference (0.0107); local demand misses are zero in every 4K case.
  **High fill regressed by 2.1% in round time at equal yield** in this table. Warm-start mirrors are
  evicted while the 800K-token prefill takes extents back; the only mirror hits are in the first
  decode rounds, no refill runs during decode (every round has tail misses), and the occupancy gate
  and the tail-paced halving clock left the result unchanged (identical mirror hits, 23,551 local
  misses against 22,896). So refill churn is not the cause. What remained on the 5090 per layer
  call, with no mirror resident, was fixed mirror work: the partition's dependent reads of both
  table columns (8 KiB) and an extra barrier ahead of the mailbox publish, and in the admit the
  mirror-domain read, the routed mirrors' table reads, a second `__syncthreads_count`, thread 0's
  mirror-counter read-modify-write and the frequency increments of every routed helper-F3 record.
  The activity above removes all of it when no mirror can exist (and the partition loads its
  route ids before its first barrier). Qualification of that change (high-fill A/B against the
  base, the 4K A/Bs, bit identity without mirrors) is pending.
- **Diagnostics.** At destruction the Program prints `expert-helper decode lookups P= H= T= H-F3=
  mirror-hits= resident-mirrors= local-misses=`: unique-per-layer-call decode/verification lookups
  by placement tier (routing, resident or not; `H-F3` counts only rounds with active mirrors), the
  mirror hits as a share of H and of all lookups
  (the share moved from H to P), the resident mirror count, and the local demand misses (T records
  read from mapped host memory; P is pinned).

### 11.5 Packages

| Package | Deliverable | Verification |
|---|---|---|
| 8. Placement v2 and residue | P/H/T placement, pinned P region, T-only admission/flex (cache side done; windows off in helper mode), residue store (done with 9); AGENTS.md and plan contract wording | CPU placement oracle (exact masks/bytes at small KV and 1M/8 lanes); admission never evicts P; full-coverage case has no residue; decode exact versus §8's qualified helper build when T is empty |
| 9. Streaming loader (built for routed records; GPU qualification pending) | `O_DIRECT` bounce-buffer reader; dispatch to fixed P, H bank and warm mirrors, or host T after placement | H-record checksums, per-tier and warm mirror counts, placement partition check; warm mirror byte comparison, peak RSS and load time |
| 10. Both-card prefill (built) | Forward prefill rounds, mailbox prefill transport, BF16-return variant of the grouped Op (owner: Op/kernel owner), window removal in helper mode | FP64 Op oracle for the BF16-return route; frozen OFF-versus-ON panel gate; prefill/decode state exactness, interruption and tiers; prefill tok/s at 1.7K, 16K and 64K tokens, ON versus OFF |

Package 8 precedes 9 (the loader needs the masks). Package 10 can proceed in parallel with 9.
Idle-timeout eviction and background refill apply to both configurations.

## 12. Lane-split pipelining of decode and verification rounds

In the unsplit schedule, the R9700 waits while the 5090 runs each layer's mixer, router and
publish. The 5090 then waits for the R9700's experts. The R9700 idles about a quarter of every
layer (C8 K1 trace: 145 of 438 us), even though it is the critical side at every concurrency.

**Schedule.** A pipelined round runs its lanes as two halves. The first half is the first `rows / 2`
rows; the second half is the rest. The two halves are skewed across layers. Half A's layer l needs
only half A's join of layer l - 1. The 5090 therefore runs in this order:

1. A's join of layer l - 1.
2. A's layer l through its helper publish.
3. B's join of layer l - 1.
4. B's layer l through its helper publish, then layer l's local experts for both halves.

The R9700 runs A(l), B(l), A(l+1) and so on back to back, while the 5090 runs the other half's
layer.
Per-layer split-and-join, with both halves joined before the next layer, gains nothing. The 5090's
per-call layer chain is almost all fixed cost (103/121/127 us at T 4/12/16), so it does not shrink
with the half's width, and the R9700 gains only that difference minus its own per-call floor.

**Policy.** `helper_round_split.h` admits a split only at `rows >= 5`, verify width per row
`W >= 3` (`K >= 2`), and `T = rows × W <= 48`. In greedy 4K-prompt A/B with the helper and
1M NVFP4 KV, splitting at the helper table's default K reduces round time by 9–14% at C7–C12.
Below C7 the earlier results were mixed (+2.3% at C3, −0.4% at C4, −3.9% at C5 and +0.4% at C6).
Sampled and greedy Engine A/Bs cannot compare these cells on the same tokens, because the split
changes the T-dependent numerics below and the streams diverge. A fixed-work timing (teacher-forced
anchors, exactly one committed token per row each round, so both arms run identical round shapes;
K3, verify width 4, 4K prompts, 100 measured rounds, two alternating pairs) measured split at
`rows >= 5` against `rows >= 7`: 19.15 → 18.34 ms at C5 (−0.81 ms) and 20.84 → 19.91 ms at C6
(−0.93 ms), with C7, split in both arms, as a noise control at +0.33 ms. `pipeline-check` passes
for the newly split shapes (B 5–6, W 3–4): each half equals running it alone, the captured round
equals eager verification, and pipelined against unsplit logits agree on top-1 at every step
(mean KL 3.9e-4 to 1.2e-3, max 0.015). C4 stays unsplit.
Width-2 (K1) results range from −6.0% to +1.3% at C9–C12, so width-2 rounds stay unsplit.
Above 48 columns the whole round takes the grouped route. `ExpertHelper` owns the rule
(`round_split`), and Forward asks it, so the CUDA graphs and the HIP graph agree.
`ProgramOptions::helper_pipeline` disables it.

**Wire.**
- The split ring is a second ring of 48 decode slots, sized for the widest second half
  (`ExpertHelper::split_capacity`).
- The control line's `first_tokens` names the primary ring's packet width (0 for an unsplit round).
- Both runtimes derive each ring's packet width (`expert_packet_tokens`), and publication words
  carry it. Both split packets use mapped request transfers, even when the full round is 48
  columns.
- A split round completes when both rings' 48 responses are published.
- The startup nonce exchange covers a split round.
- The HIP graph of a pipelined shape (T, F) has 96 layer programs: import and Op of F columns on
  the primary ring, then of T - F on the split ring. Both use the persistent route, and each
  publishes its own response.

**5090.**
- `Forward::enqueue_round_chunks` copies each half's lanes, slots, QSA positions, valid columns,
  PLE snapshot slots and axis-major rope positions into aligned per-half panels
  (`ExpertRoundPanels`). The QSA and route Ops require 16-byte-aligned bases.
- Each half has its own compact and remote panels and its own MoE write scale. The two halves
  occupy disjoint slices of the layer's MoE activation, route and FP32 local partial panels.
- A returns after publishing. B publishes, admits the whole round's IDs under the whole round's
  row count, and runs a single local expert Op for both halves before the next acquire. Shared
  records can be grouped together, but token sums stay separate. `moe_join_round` acquires,
  joins and injects using its own slice of the local partial panel.
- GDN records use the half's row offset.
- The expert cache sees one admission and commit per layer, as in the unsplit round. Route
  counts (and so the route profiles behind `generate_expert_helper_profile.py`), lookup and
  miss counters, TinyLFU frequencies and CLOCK transitions therefore equal the unsplit round's.
  Both halves use the fill deferral for newly admitted records.
- Expert staging is off for halves; it is a residency overlay and changes no result.

**Mirrors.** Each half's partition reads the layer's expert and host tables and the side word of
the whole round's class (§11.4) and writes its own routed local set
(`ExpertRoundPanels::routed_local`). The first half admits nothing, no refill or reclaim runs
inside a round and both halves read one side word, so both masks agree; the combined local expert
Op uses B's mask.
Both halves see the tables
the unsplit round's partition sees: a route a mirror makes local is computed on the 5090 and is
absent from its half's packet, exactly as in the unsplit round, and a half whose routes are all
local publishes a zero-job packet. The second half's admission receives the round's whole routed
set, so it protects every mirror either half routes, and counts mirror lookups and hits once per
layer. Mirror readbacks and refill copies are issued only at settled boundaries and may overlap
later rounds. The readback's HIP copy stream shares the x4 link with both decode rings (bandwidth
only: it never waits on the mailbox stream, nor the mailbox on it), and the H2D on the
residency's refill stream writes a reserved slot that no round reads before a later boundary
publishes it.

**Numerics.** The grouped local expert call retains separate FP32 sums in lane order. The split
round can differ from the unsplit round wherever the other Ops' routes depend on T:
- QSA selected attention's split-KV partition (every width);
- the FP8 GDN-input and mixer-output tiers and the hyper-connection read's tiers;
- the R9700 Op's per-expert WMMA/SIMT choice, which depends on route entry counts.

This is the same class of difference that batch composition already causes. The final
hyper-connection read and the head run once over all T columns after both joins, so the logits
and tail logits may differ from the half alone's where their tiers depend on T.

`parity --mode pipeline-check` is the exactness gate. At every pipelined shape it compares the
eager pipelined verification, committed, with each half verified and committed alone: the
DFlash2 target features of every column, every layer's routed experts, and each lane's committed
continuation image except its tail logits. The QSA K/V the round appends is not compared
directly; later columns' features depend on earlier columns' K/V, so only the last valid
column's K/V is uncovered. At every shape it compares a speculative round through
the captured graph pair with the eager verification of the chain that round verified. It exits
nonzero on any difference, or when no pipelined shape kept its mirror set. Logits and tail
logits are reported for information only, with KL and top-1 against the unsplit round. Because
mirrors decide which device computes a route, runs are compared only under one mirror set:
nothing in the check refills, so the set can only shrink (demand admission, KV reclaim), and a
shape whose resident mirror count changed across its runs is reported as inconclusive and
excluded from the verdict.
