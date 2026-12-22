# DeepSeek 1214 mixed decomp qualification

Marked dispatch is GPU-unqualified. Use one exclusive RTX 5090 + physical Hot/Cold R9700 node.
Candidate 3 stays on native MXFP4 upgrades. Do not book until the CPU preflight is sealed.

## Bookings and evidence

**Owner decision, 2026-12-21 00:50 CST:** production runs replay prefill only. Run A and B
unchanged, including both B modes. Run C–F in replay, plus **one** compact full-prefill Program
check in C. This is a replay-scoped decision, not a full-prefill GO.

| Section | Target min | Independently resumable evidence |
|---|---:|---|
| A. Backend correctness | 18 | CUDA and HIP numerical oracles; three CUDA sanitizer tools; Hot and Cold wire. |
| B. Legacy and W0 | 32 | Four durable identities, eight live profile/mode pairs, full/replay W0, two inactive marks. |
| C. Program | 11 | Replay P5/frontier, both-bank packets and live DSpark; one compact full-prefill frontier/append check. |
| D. Engine | 10 | Replay writer/restart, one foreign namespace, tagged encoder and tail DMA. |
| E. Served | 11 | Replay admission, explicit-cal1 identity, warmed sentinel and W0 waves, sampled smoke. |
| F. Speed | 8 | Replay W0 ABBA, two backend Op blocks, matched deployed replay P5. |

**90 node-minutes target** (unmeasured, with warm weights and sealed inputs), plus missing
incumbent controls (allow 8–14 minutes) and booking/drain margins. The previous 127-minute
estimate covered both modes and all observations; it is not the budget for this booking.
Individual cell caps are deliberately above their target times; `mixcodec_qual.py --list`
prints them. The order is A → production admission → replay Program and Engine → compact
full Program prefill → B → remaining replay serving → F. This puts arithmetic, production
fit and continuation/transport ahead of broader parity and performance. The archived W0 P5
control (~54 s at B12, 256-token prompts, 8 steps) is only a sizing lead, not a transferable
candidate receipt.

Deferred by owner decision, **not passed**: the full P5 decode/verify/copy and DSpark sweep in
C; full Engine writer/restart, namespace and DMA checks in D; full served identity in E;
full ABBA and deployed timing in F; the replay partial-submit transfer fault and the second
foreign namespace (code) in D. B’s full-mode controls still run. Keep the candidate
code-bearing so a later Engine booking can exercise the deferred code namespace without
repacking or changing its decomp selection.

Each exclusive three-card booking has a **120-minute hard limit including drain**. The
locked launcher drains the attached container before releasing either lock. The driver
pre-lists every active cell (default pending) and the deferred cells in the ledger, records
immutable inputs, process arguments, roles and outputs, and seals successful attempts
atomically. It stops launching by minute 110 and bounds each cell by its cap and the booking
end less drain. It leaves unrun/interrupted cells **pending**; timeout, skip (including 77),
failed assertion, missing witness and unclean teardown are not passes. Resume at the first
incomplete cell with the same seal and results directory. Never splice an ABBA or other
matched block across bookings. Stop at a failed gate; resume it with `--retry CELL` only
after offline diagnosis. At 09:00 report only sealed results and explicit pending/deferred
cells. Do not convert replay-scoped completion into full qualification.

## CPU preflight (outside the bookings)

- Freeze reviewed `BUILD` and incumbent `BASE_BUILD` with HIP and tests, image/tool versions,
  `PROD` (native Q5_K), `LEGACY_W0` (unmarked decomp), `MARKED_W0` (same-content rewrite),
  `CODE_SUPERSET` and its same-content `MARKED_CODE_SUPERSET`, the marked mixed `CANDIDATE`,
  the checkpoint-matched IQ4_NL `ENGRAM`, and the exact `CANDIDATE_FREEZE` byte and bucket ledger.
  Bind the served `CAL1_IDENTITY_WEIGHTS` to a profiled Q5_K superset whose selected cal1 content
  is identical to `PROD` (embedding, dense and routed tensors, router and active DSpark).
  Never use `PROD` as the reviewed cal1 arm or use a BF16 embedding replacement for this control.
  If the candidate lacks code, prepare a code-bearing test pack with the same selected decomp
  content so the Engine run can seed both foreign namespaces in the very same SSD root.
- Do exact membership, codec, offset, selected-content and continuation-identity comparisons
  offline, including the inactive-marked cal1/code rewrites and DSpark where active. Do placement,
  reservation, partition scoring and wire-layout checks offline too. These do not prove GPU
  arithmetic, publication, stale-workspace safety, DMA reuse or continuation.
- Bind matching incumbent receipts to the actual selected payload, build, roles and workload.
  Schedule only missing numerical, synchronization, wire or Engine controls (including the
  one-codec synthetic and real incumbent, and source-BF16 embedding when applicable); no wholesale
  incumbent campaign rerun. Only symmetric arithmetic can reuse one gfx1201 receipt across roles.
- Set `HOT_PCI`/`COLD_PCI` in physical order and verify the matching ROCr UUIDs. Use the 5090 CUDA
  UUID, no adaptive residency, and production `KV=2970000` unless a diagnostic arm expressly uses
  another capacity. Freeze one matched panel per distinct mechanism, preselect verify-copy prompts
  and any matched `AUDIT_KV`, and bind the P5 and Engine fixtures to their selected placements.
  The incumbent DSpark diagnostic may be rebuilt with only its profile parser guard widened for
  `decomp` and omitted profile (`native` on `PROD`); keep both dump/report layouts identical.
- Prepare and dry-run the compact per-cell harnesses before booking. In particular, prepare the
  direct prefill-frontier readback/comparison, a P5 run that shares prepared state and capacity
  with the copy audit (with a separate DSpark Program), and a speed-only driver. The current P5
  `--logit-output` dumps **decode/verify only**, not prefill, and repeating its default numerical
  sweep per timing visit does not realize this budget. Verify the served GDB planner ABI and
  symbol on both ELFs, pre-stage the served panels, and seal paths, selected bytes and executable
  identities offline. Prepare the ROCprofiler-SDK timeline capture and ticket correlation for D
  before booking. Missing fixture/plumbing is pending, not permission to omit its observation.
- Budget a full sequential SHA-256 read of every artifact and the Engram table during CPU
  sealing. The seal records hashes and stamps from the descriptors read, including the copied
  code objects' digest from the same descriptor as the full code artifact hash. JSON checks use
  the hashed bytes. Booking checks the recorded stamps without rehashing the large files.

### Candidate 4 plane intake

From the mixed-codec worktree, with the selected sparse `PAIR_MAP`, the published `CODE_SUPERSET`
(`code.ninfer` in the pack output directory), and an approved I/O window:

```bash
ROOT=/ssdpool2nvme/local_llm/ninfer-dylan
LLAMA=$ROOT/out/tmp-1214/llama.cpp
PACKS=$ROOT/models/deepseek-1214-packs
C4_DONOR_STEP1=$ROOT/out/worktrees/deepseek-1214-max-c2/out/tmp-vw/runs/max-max-1214-protected-02/step1
C4_W0=$PACKS/max-1214-protected-03n
C4_COLLECTION=$HOME/ai/deepseek-1214-calib/private/max-profile-max-1214-protected-02
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= TMPDIR=/dev/shm \
  PYTHONPATH="$PWD:$LLAMA:$LLAMA/gguf-py" chrt --idle 0 \
  "$ROOT/out/tmp-1214/pipeline/.venv/bin/python3.11" out/tmp-vw/mixcodec_encode.py \
  --w0 "$C4_W0" --collection "$C4_COLLECTION" --collection-step1 "$C4_DONOR_STEP1" \
  --workers 2 --pair-map "$PAIR_MAP" --code "$CODE_SUPERSET" \
  --out "$PACKS/mixcodec-c4-20261221/approved"
```

The bundle contains only the packer's W0-relative inputs: changed IQ planes, any required
exact cal1 planes not currently selected by W0, losslessly retiled source MXFP4 planes and
restored router rows. The packer reads unchanged planes and fully inherited rows from W0.
Both tools verify the opened W0 descriptor against the incarnation in the pinned 03n
pack receipt. Its freeze binds the durable ceiling and screen; the screen binds the exact
`protected.json` bytes. The approval manifest and `selection-audit.json` bind those policy
digests, the exact sparse pair map and the code donor's copied descriptors and payloads.
The candidate packer checks the bindings again before using supplied planes or copying code.
The encoder re-audits the pinned W0 donor collection seal with its exact freeze, native overlay
and ordered keep, and reads a private verified imatrix snapshot. It reads the **canonical audited 1214
checkpoint only**, not an alternate pathname or HDD copy: metadata is snapshotted by digest and
shard descriptors are opened against the audited device, inode, size, mtime and ctime. A mismatch
requires re-audit, not a pathname override. The source, collection and actual encoder (including
pinned quantizer and linked llama.cpp CPU build) are recorded in the bundle's audit files.

The encoder pools each projection's squared activation sums over the layer and adds 128
pseudo-observations per encoded source ID. Zero-count and absent records get only the pooled
prior. A plane's donor distinguishes inherited cal1 bytes, source MXFP4 and fresh IQ. The encoder
does not assemble a model or approve a selection. After reviewing the map and machine audit
files, the owner writes a JSON selection review with `approval_payload_sha256` (printed by the
encoder) and `approved_low_support_iq` (the exact `low_support_iq` map in `approval.json`, keyed
by plane, with the observed count, including zero). Set `selection_review` in `approval.json`
to that file's bundle-relative `path` and `sha256`. An edit to any other field invalidates the
review; do not publish if the map or calibration is unapproved.

`--workers N` defaults to one; each process uses one Torch, BLAS and quantizer thread with
private scratch. One parent stages and syncs the complete bundle in a private sibling
of `--out`, then publishes it with a create-only atomic rename. An interrupted or failed
build leaves no partial bundle at `--out`. Records are grouped by layer, plane and codec in
batches of at most eight. Keep scratch on tmpfs and pin workers to physical cores outside the
inference CPU set (including its SMT siblings) when sharing the host.
**Pause the whole encoder process group during timed or exclusive GPU runs** (for a foreground
job, `Ctrl-Z` then `fg` after timing). `SCHED_IDLE` does not isolate DRAM, storage or package power.

The bounded real-record proof runs the production splice against a clean pack independently
staged from safetensors and the collector's exact row order. It uses the pinned quantizer as the
IQ fitting definition, but builds its own input GGUF, imatrix and lane-tile byte streams. It
compares ordered object descriptors (including offsets) and exact payload bytes (both router
words and padding, fresh and inherited planes, and retained dense, code and DSpark sample
objects), including a core promotion and revert, an extra restore and drop, a one-plane swap
and a native replacement. The proof uses a single layer with real matrix shapes; it does not
read or assemble a full model.

To reproduce with Python 3.11 and pytest available in the CPU environment:

```bash
export C4_W0 C4_COLLECTION C4_DONOR_STEP1
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= TMPDIR=/dev/shm \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 \
  C4_WORKERS=1,2,4 PYTHONPATH="$PWD:$LLAMA:$LLAMA/gguf-py" chrt --idle 0 \
  "$ROOT/out/tmp-1214/pipeline/.venv/bin/python3.11" -m pytest -qs out/tmp-vw/test_mixcodec_encode.py
```

On a Ryzen 9 7950X3D with the pinned cal1 CPU build, warmed source reads and tmpfs staging,
encoding and staging four IQ and two native planes took **74.58 s (1 worker), 34.29 s (2.17×),
and 22.52 s (3.31×)** at one, two and four workers respectively. The timer includes worker
startup and bundle writes, not the one-time collection audit, code-donor hashing, clean reference
or splice assembly. All three splices matched the clean pack's payloads in that timing run. Omit `C4_WORKERS` to
check only the default worker count. Price the real map by its missing planes per codec; this
small run does not establish campaign throughput.

## A. Backend correctness

Run `ninfer_iq_clamped_experts_test --mixed` on CUDA and `ninfer_iq_clamped_experts_helper_test
--mixed` once on gfx1201 against the independent FP64/A8 oracle (including local MXFP4 on CUDA).
Run each of memcheck, racecheck and initcheck (`--error-exitcode 1`) on the CUDA projection
`--mixed-sanitizer`, `ninfer_iq_pair_round_partition_test --sanitizer` and
`ninfer_iq_pair_mailbox_test --sanitizer` fixtures. The latter cases also assert mixed partition
and publication; do not repeat the full ordinary sweep for that same claim. Preserve CUDA
narrow/wide, 224/320, changed occupancy and applicable 4/5, 8/9 and 96/97 transitions, meaningful
async/graph cases, HIP staged/mapped/Split48 below/at/above 48, 4,096-column prefill, skew,
empty groups and Skip→Work. Keep original slots and sentinel payloads in the comparisons.

Run the physical mapped/publication and DMA wire cases `iq-geometry`, `iq-mapped`, `prefill`,
`prefill-sparse` of `ninfer_expert_mailbox_test` on **each** bound PCI role. Run the transport
`prefill-cancel` cancel/drain case once; retain both real DMA paths and the partial-submit fault
in D. CUDA instrumentation cannot qualify HIP stream dependencies, LDS or system-scope wire.

## B. Legacy identities and W0

- **Durable control:** same artifact across builds for explicit cal1 (`LEGACY_W0`), code
  (`CODE_SUPERSET`), decomp (`LEGACY_W0`) and omitted/native (`PROD`). Run P5 with
  `--pair-placement ranked-mirrors --mirror-dispatch durable --speed-rounds 0 --logit-output`,
  with the same minimal approved panel and steps that still satisfy the gate. Demand exact FP32
  dumps and owner/stocked maps, and matching capacity/reserve accounting. Reuse the reviewed
  full unmarked-decomp arm from W0 below. Durable dispatch is not proof of live mirror parity.
- **Inactive marked (retained LOSSY observation):** on the reviewed build, repeat the compact
  cal1 and code numerical control on their respective marked rewrites. Reuse the matching
  reviewed unmarked arms. Require inactive mixed inventory, exact decode/verify bytes and maps;
  use the sealed CPU content/continuation receipts rather than hashing again on GPU.
- **W0 isolation:** match `LEGACY_W0` and `MARKED_W0` at fixed identical maps, full and replay
  separately. Save the legacy map (`--expert-map-out`), pin it (`--expert-map-in`) for the rewrite
  and compare the output maps. Compare prefill frontier and decode/verify exactly on each same-
  content pair. Reuse both pinned maps for F; candidate versus W0 is not a numerical identity.
- **Live mirror control:** run one cell per profile × mode, same artifact and inputs on both
  builds. Use the runner below. It records the passing KV and checks exact owner/stocked maps,
  compact assignments, input/published IDs and FP32 dumps with nonzero live verify copies on
  **both** builds. If either arm has no copy at production capacity, rerun both at the same
  predeclared `AUDIT_KV=2000000` (or start there with `LIVE_KV` if preflight established the need). No
  copy at the diagnostic capacity is still a failed fixture, not a pass. Unrelated errors do not
  trigger the fallback.

```bash
export HOT_PCI COLD_PCI AUDIT_KV
bash out/tmp-vw/live_legacy_parity.sh "$BASE_BUILD" "$BUILD" "$weights" "$profile" "$mode" \
    "$ENGRAM" "$fresh_cell_out" "${DSPARK_PROMPTS[@]}"
```

## C. Marked Program

Replay runs P5 and `--check-stocked-copies` in one `CANDIDATE` Program at the sealed capacity.
Require eager/graph equality, and solo/batched and verify/sequential top-1 ≥0.95 and mean KL
≤0.025 where routes differ. Observe the actual prefill head row before any decode. For the
split-append comparison use an equivalent short append inside the replay window; do not
compare full and replay or equate two different replay boundaries. Diagnose unexplained drift
against W0 and the first divergent layer/route.

Read resident bytes and replay the joined BF16 packet with the same mask, compact extent/count
and original slots. Require mixed copy packets on **each** bank in decode and T=64 verify.
Use production placement if it realizes the witnesses; do not silently switch to a diagnostic
capacity mid-cell. The separate live DSpark Program requires a verify copy, mixed packet use
and nonzero published logprobs checked against live-column log-softmax (absolute error ≤0.0001).

The sole full candidate cell is `--prefill-only`: read the actual head frontier on the matched
panel and compare fresh prefill against a split append at equivalent state, using the same
route floor. Require real heterogeneous routed records on a helper in full prefill. It does
not qualify full decode, verify, copy selection, DSpark, Engine or speed.

## D. Marked Engine, replay only

Set `NINFER_DEEPSEEK_V4_1_FLASH_{WEIGHTS,ENGRAM,HELPER_PCI,HELPER_COLD_PCI}` to the frozen
pack, Engram and ordered pair. Run `ninfer_deepseek_v4_1_flash_engine_real_test
--decomp-cal1-tier --prefill-mode replay`. The static pinned-budget decomp arm must prove a
resident disposable fork and same-profile SSD writer/restart at frontier and checkpoint with
matching DSpark state and logprobs. Preserve the production-size pool. Require a readable cal1
seed in the same SSD root and `SSD namespace rejection: active=decomp foreign=cal1
frontier=pass checkpoint=pass`; an unseeded root or implicit default profile does not count.
The code seed and partial-submit transfer fault are deferred, not witnessed by this run.

Profile only the tagged short `ninfer_deepseek_v4_1_flash_helper_real_test
--marked-replay-prefill-trace` transaction with ROCprofiler-SDK selected regions, not startup
or the SSD soak. Capture stdout and stderr and require explicit teardown/PASS. The fixture
records PCI role, span, round, real ticket/entry, streams and export-wait edges. The CUDA acquire
snapshots Work headers and routed IDs into a preallocated ring. The normal round join precedes
reading it. Each role in each of the encoder and tail spans must have a predecessor reuse wait
and a mixed-schedule Work packet with at least two distinct routed codec pairs. Tag the HIP
reuse-wait, compute enqueue and response export API ranges with the stream and ticket. A
schedule bit, empty Work packet or recorded pending event is not physical overlap evidence.

HIP's trailing export event covers the response DMA, header publication and event marker.
Neither its pending bit nor a stream marker provides the copy engine's start and completion
cheaply in the fixture. Require a ROCprofiler-SDK timeline (HIP API, memory-copy activity and
kernel dispatch) for the tagged successful spans of these same runs. For each physical role
and span, correlate a predecessor ticket's response-stream device-to-host payload copy with
its actual copy activity record by API correlation ID. Bind the activity and the next wait and
writer to the logged PCI role, round, ticket, ring entry and stream order; cross-check copy
bytes against the ticket's column count and result geometry. Use a common profiler timebase
for the copy, the compute-stream reuse `hipStreamWaitEvent` call and the first result-slot
writer of the reusing ticket. Retain the IDs and raw timestamps. Require at least one pair per
role and span for which `copy_start < reuse_wait_return < copy_end <= writer_start`. This proves
that reuse was submitted during the copy and that the first write starts only after the copy:
starting the write before completion would race the DMA reader on the same slot. A publication
kernel, pending event, ambiguous match, or missing copy timestamp cannot pass this gate. If the
profiler cannot establish the ordering, leave D unqualified.

## E. Served, replay only

- First confirm production admission. In the approved Python-enabled GDB runner then call `max_gpu.identity(ENGRAM, prod_kv, cal1_kv,
  cal1_weights=CAL1_IDENTITY_WEIGHTS, modes=("replay",))`. Set `max_gpu.PROD` and
  `stage1_gpu.INCUMBENT` to the sealed incumbent inputs and `stage1_gpu.BUILD` to the reviewed
  build. Use a fresh `stage1_gpu.WORK` per attempt. Require exact stocked/owner maps, served IDs
  and logprobs, and live verify on both binaries. Keep the actual artifact/profile/ELF/KV and
  the live-verify receipt, not a native-vs-native surrogate.
- With `stage1_gpu.SUPER=CANDIDATE`, admit decomp with the production pair and static
  residency, 16 lanes, 262,144 context, 2,970,000 requested KV tokens (46,407 pages), replay,
  adaptive DSpark, 6 GiB KV RAM with 16 system prompts and 4 GiB Engram RAM. Require no tail or
  shrink, and reconcile actual usable/native/IQ/mirror/spare bytes and 224/320 buckets with
  `CANDIDATE_FREEZE`. Report admission separately from diagnostic runs and speed.
- Run the warmed C1 short/C8 long decomp/cal1 sentinel (`max_gpu.sentinel`) and matched candidate/
  W0 waves. The sentinel alone is **not** candidate/W0 speed evidence; share a wave only if
  inputs, settings, order, warmup and pairing actually match. Run one fixed sampled fixture per
  code, tool/schema/framing and repeated-result/poll assertion on the final warmed profile
  visits, outside timed waves. This is smoke, not a change to any statistical quality or speed
  gate or evidence of a multi-seed failure rate.

## F. Speed isolation and attribution, replay only

After correctness, run same-content pinned-map replay W0 ABBA with identical warms and
teacher-forced B1/4/8/12/16 (64 rounds, including warmup). Pass `--mirror-dispatch durable` to
P5 on both legacy and marked arms, keeping mirrors stocked but routing only to the durable owners,
and require every resulting owner/stocked map to match B's map. This isolates format and schedule
overhead from mirror selection and link traffic. Keep fixed verify extents below/at/above 48 and
matched prefill timing. Measure fixed-route
graph replay of one-codec and second/third-group costs on CUDA and one gfx1201 at matched
logical shapes, including empty buckets, rare experts and realistic occupancy. Use the already
qualified routes; record encoded bytes separately from time.

Run deployed candidate/W0 teacher-forced P5 with live mirror dispatch and the same production
capacity, roles, panels and warms. Both physical helpers stay in the integrated P5 and E's
served timing. Report ms/round, throughput, verify cost, prefill/TTFT and p95 SSE gaps; separate
planned/active groups, maps, packet widths and distinct-record byte estimates from measured
traffic. Report measured losses even if the sentinel clears; only collect a short timeline if
needed for attribution. Seal receipts with the preflight input identities, physical roles and
actual witnessed outcomes. An incumbent result remains a labeled control.
