# DeepSeek 1214 mixed decomp qualification

This is a later-week campaign for the RTX 5090 and the physical Hot/Cold R9700 pair. Candidate 3
stays on native MXFP4 upgrades. Do not execute this campaign during CPU implementation or before
read-only correctness review. An incumbent PASS does not qualify marked dispatch.

## Booking and restart rule

Book the sessions in order, exclusively on the three-card node. Times include startup, teardown
and report checks; they are estimates, not measurements. The hard ceiling is **120 minutes per
booking**, including drain. Save logs and per-cell exit status in a fresh attempt directory under
the campaign root; publish the cell's named outputs to `OUT` only after its assertions and
teardown pass. When resuming, keep prior passing outputs available to the comparison commands. Finish or stop launching by minute
110. Bound each process group by the remaining time less the drain margin, with TERM followed by
KILL if needed. A skip (including exit 77), timeout, unclean shutdown or missing witness is not a
pass. Resume at the first incomplete cell in another booking of at most 120 minutes; never
restart a passing cell just because a later one missed its window. An ABBA block is one cell: do
not splice timings across bookings. Stop on the first failed correctness gate before proceeding
to later sessions. Diagnose or fund a new fixture offline; do not weaken a threshold to fit.

| Session | Estimated minutes | Resumable cells and gate |
|---|---:|---|
| 1. Incumbent controls | 55–110 | Legacy CUDA and both HIP controls, then each CUDA sanitizer tool. Reuse equivalent sealed incumbent cells where available. |
| 2. Mixed CUDA | 35–95 | Oracle and ordinary partition/publish, then each memcheck case. |
| 3. Mixed HIP and wire | 50–110 | Mixed oracle and DMA transport on Hot, then Cold; each role is independently resumable. |
| 4. Mixed CUDA synchronization | 35–100 | Racecheck and initcheck cases, independently resumable. |
| 5. Legacy durable and namespace | 55–105 | Cross-build cal1, code and unprofiled; same-build cal1/code namespace pairs. |
| 6. W0 format isolation | 35–95 | Full and replay pinned-map W0 pairs; include the full legacy decomp cross-build byte control. |
| 7. Legacy live mirrors | 35–100 | Exact live cal1, code, decomp and unprofiled dispatch; resume by profile and mode. |
| 8. Marked Program, full | 30–85 | Production P5, copy audit, and live DSpark logits/logprobs. |
| 9. Marked Program, replay | 30–85 | Same cells in replay. |
| 10. Marked Engine, full | 35–100 | Resident fork/SSD/isolation and the correlated two-role DMA trace. |
| 11. Marked Engine, replay | 40–110 | Same checks in replay, then the bounded failed-round drain. |
| 12. Served checks | 45–105 | Reviewed-build cal1 DSpark identity (full, replay), candidate production admission/sentinel and sampled smoke. |
| 13. W0 speed isolation | 55–105 | Full ABBA and replay ABBA. |
| 14. Heterogeneity and deployment performance | 45–110 | Fixed-route CUDA and HIP measurements, then live candidate/W0 P5 and served C1/C8 comparison. Resume by measurement block. |

## CPU preflight (outside the bookings)

Freeze the reviewed build `BUILD` and incumbent `BASE_BUILD` (HIP and `BUILD_TESTING=ON`), the
unprofiled 1214 production artifact `PROD`, the sealed legacy decomp artifact `LEGACY_W0`, its
same-content rewrite `MARKED_W0`, the marked mixed pack `CANDIDATE`, the code-bearing incumbent
`CODE_SUPERSET` and its same-content marked rewrite `MARKED_CODE_SUPERSET`. Use the bound 1214
IQ4_NL `ENGRAM` tier. Seal inputs, selected-payload evidence, executable identities, and runner
image before the booking; do not hash giant packs on the GPU clock. Check immutable input stamps
at each resume. Prepare the approved GDB/sentinel runner from `out/tmp-vw/MAXPROFILE.md` and
verify its planner ABI and symbol against both served ELFs. For the incumbent **diagnostic only**,
if its DSpark parser only admits `cal1|code`, allow `decomp` and an omitted profile in that guard
before building it. Do not port any runtime, placement or packet code. The omitted profile must
resolve to `native` on `PROD`; incumbent and reviewed diagnostics must have the same exact dump
layout and packet report fields.

Bind any prior step-3 evidence to its actual artifact, executable, runner and device topology.
Reuse the sealed incumbent Op/transport/Engine/generation evidence for unchanged incumbent
cells only; do not run the monolithic `3-max-numerics.sh` on the booking. Where a required
incumbent receipt is absent, schedule just its missing standalone cells from `max_gpu.numeric`
(e.g. incumbent `--expert-profiles` in full and replay, `--dspark-logprobs`, cal1 P5,
source-BF16 embedding when applicable), by test/mode in additional 45–105 min incumbent bookings
before its corresponding marked control. A prior incumbent receipt cannot satisfy the explicit
cross-build comparisons or any marked Engine cell below.

Set `HOT_PCI` and `COLD_PCI` in qualified physical-role order, `HOT_ROCR` and `COLD_ROCR` to their
ROCr GPU UUIDs, and `PRIMARY_CUDA` to the RTX 5090 UUID. Set `OUT` to the current attempt output
root. Prepare Bash arrays `PANELS` (16 approved token-ID panels of at least
`1100 + 8*lane + 32 + 64` tokens) and `DSPARK_PROMPTS` (1–16 approved prompt-ID files with at most
8186 tokens). Use the same inputs across matched arms. Choose prompts that trigger live verify
copies; no-copy output does not qualify. `AUDIT_KV` is a separately reviewed diagnostic capacity
if production has insufficient mirror slack, not an admission setting. Set
`CANDIDATE_FREEZE` to the reviewed candidate ledger with `native_bytes`, `wide_layers`,
`durable_bytes` and `hot_mirror_min_bytes`, derived independently from the selected inventory.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="$PRIMARY_CUDA"
unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES
export NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM="$ENGRAM"
export NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI="$HOT_PCI"
export NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI="$COLD_PCI"
unset NINFER_DEEPSEEK_V4_1_FLASH_ADAPTIVE
T="$BUILD/tests/ninfer_"
D=src/targets/deepseek_v4_1_flash/ninfer_deepseek_v4_1_flash
KV=2970000
run_p5() {
  local build=$1 weights=$2 profile=$3 mode=$4 dispatch=$5 name=$6
  shift 6
  local profile_args=()
  if [[ $profile != native ]]; then profile_args=(--expert-profile "$profile"); fi
  "$build/${D}_p5" --weights "$weights" --engram-tier "$ENGRAM" --out "$OUT/$name.json" \
    "${profile_args[@]}" --prefill-mode "$mode" --lanes 16 --prompt 1100 --steps 32 \
    --expert-helper-pci "$HOT_PCI" --expert-helper-pci "$COLD_PCI" \
    --expert-residency static --pair-placement ranked-mirrors --mirror-dispatch "$dispatch" \
    --kv-capacity "$KV" "$@" "${PANELS[@]}" 2>"$OUT/$name.stderr"
  jq -e '.ok' "$OUT/$name.json"
}
run_dspark() {
  local build=$1 weights=$2 profile=$3 mode=$4 name=$5
  local profile_args=()
  if [[ $profile != native ]]; then profile_args=(--expert-profile "$profile"); fi
  "$build/${D}_dspark" --weights "$weights" --engram-tier "$ENGRAM" "${profile_args[@]}" \
    --prefill-mode "$mode" --expert-helper-pci "$HOT_PCI" --expert-helper-pci "$COLD_PCI" \
    --kv-capacity "$KV" --ranked-mirror-parity "$OUT/$name.f32" --out "$OUT/$name.json" \
    "${DSPARK_PROMPTS[@]}" 2>"$OUT/$name.stderr"
  jq -e '.ok and (.ranked_mirror_parity.verify.copy_routes > 0)' "$OUT/$name.json"
}
check_startup_maps() {
  for name in "$1" "$2"; do
    grep '^deepseek expert placement owner=' "$OUT/$name.stderr" >"$OUT/$name.maps"
    test "$(wc -l <"$OUT/$name.maps")" -eq 1
  done
  cmp "$OUT/$1.maps" "$OUT/$2.maps"
}
```

## Sessions 1–4: numerical, sanitizer and wire controls

Session 1 (or matched sealed incumbent results):

```bash
export NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS="$LEGACY_W0"
"${T}iq_clamped_experts_test" --real
for gpu in "$HOT_ROCR" "$COLD_ROCR"; do
  ROCR_VISIBLE_DEVICES="$gpu" HIP_VISIBLE_DEVICES=0 "${T}iq_clamped_experts_helper_test"
  ROCR_VISIBLE_DEVICES="$gpu" HIP_VISIBLE_DEVICES=0 "${T}iq_clamped_experts_helper_test" --real
done
for tool in memcheck racecheck initcheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 1 "${T}iq_clamped_experts_test" --sanitizer
done
```

Session 2 (first run without instrumentation, then memcheck); session 4 (same function with
racecheck and initcheck). The bounded partition and mailbox modes are also registered in the
repo's `sanitizer` and `racecheck` CTest sets.

```bash
cuda_mixed_sanitizer() {
  local tool=$1
  compute-sanitizer --tool "$tool" --error-exitcode 1 "${T}iq_clamped_experts_test" --mixed-sanitizer
  for test in iq_pair_round_partition iq_pair_mailbox; do
    compute-sanitizer --tool "$tool" --error-exitcode 1 "${T}${test}_test" --sanitizer
  done
}
# Session 2:
"${T}iq_clamped_experts_test" --mixed
"${T}iq_pair_round_partition_test"
"${T}iq_pair_mailbox_test"
cuda_mixed_sanitizer memcheck
# Session 4:
cuda_mixed_sanitizer racecheck
cuda_mixed_sanitizer initcheck
```

Session 3, on each physical role:

```bash
for role in HOT COLD; do
  pci_var=${role}_PCI gpu_var=${role}_ROCR
  ROCR_VISIBLE_DEVICES="${!gpu_var}" HIP_VISIBLE_DEVICES=0 "${T}iq_clamped_experts_helper_test" --mixed
  for cell in iq-geometry iq-mapped prefill prefill-sparse prefill-cancel; do
    NINFER_EXPERT_MAILBOX_HELPER_PCI="${!pci_var}" "${T}expert_mailbox_test" "$cell"
  done
done
```

Retain each backend's independent FP64/A8/BF16 oracle, narrow/wide projection results, 224/320
rows, and boundary shapes, including 4,096-column staged prefill. Require changed-occupancy CUDA
graph replay, mapped/Split48 HIP sparse/full compaction, payload sentinels, original-slot coverage,
and Skip followed by Work. The transport tests cover reusable slots, cancel, a failed prefill
round, and drain; CUDA sanitizer does not qualify HIP LDS, system-scope visibility or stream
lifetime. The marked Engine ring check is separate.

## Sessions 5–7: legacy identity and W0

Session 5: match owner and stocked maps and exact P5 decode/verify dumps across builds with
**durable** dispatch (attribution only). Retain reported placement/reserves and P5 graph/eager
and different-route thresholds. Run cal1, code and the unprofiled control once each; full decomp
cross-build runs in session 6. For cal1/code, reuse the reviewed-build legacy dump for the
same-build inactive-marked-schema comparison. The commands include selected-content hashing;
resume by profile if the hashing and startups cannot finish within the session.

```bash
legacy_weights() {
  case "$1" in cal1|decomp) printf '%s\n' "$LEGACY_W0";; code) printf '%s\n' "$CODE_SUPERSET";;
    native) printf '%s\n' "$PROD";; *) return 2;; esac
}
durable_arm() {
  local build=$1 weights=$2 profile=$3 mode=$4 name=$5
  shift 5
  run_p5 "$build" "$weights" "$profile" "$mode" durable "$name" --speed-rounds 0 \
    --logit-output "$OUT/$name.f32" "$@"
}
for profile in cal1 code native; do
  weights=$(legacy_weights "$profile")
  durable_arm "$BASE_BUILD" "$weights" "$profile" full "base-$profile"
  identity_args=()
  if [[ $profile != native ]]; then identity_args=(--content-identity); fi
  durable_arm "$BUILD" "$weights" "$profile" full "legacy-$profile" "${identity_args[@]}"
  check_startup_maps "base-$profile" "legacy-$profile"
  cmp "$OUT/base-$profile.f32" "$OUT/legacy-$profile.f32"
  if [[ $profile == native ]]; then continue; fi
  marked=$MARKED_W0
  if [[ $profile == code ]]; then marked=$MARKED_CODE_SUPERSET; fi
  durable_arm "$BUILD" "$marked" "$profile" full "marked-$profile" --content-identity
  check_startup_maps "legacy-$profile" "marked-$profile"
  cmp "$OUT/legacy-$profile.f32" "$OUT/marked-$profile.f32"
  jq -es 'all(.[]; .ok and (.mixed_inventory | not)) and (map(.content_identity) | unique | length == 1)' \
    "$OUT/legacy-$profile.json" "$OUT/marked-$profile.json"
done
```

Session 6: run full and replay pinned-map W0 pairs, not candidate-vs-W0 quality comparisons.
Keep the maps for ABBA. The full legacy arm is also the decomp cross-build control.

```bash
durable_arm "$BASE_BUILD" "$LEGACY_W0" decomp full base-decomp
for mode in full replay; do
  a=w0-legacy-$mode b=w0-marked-$mode
  durable_arm "$BUILD" "$LEGACY_W0" decomp "$mode" "$a" --expert-map-out "$OUT/$a.map"
  if [[ $mode == full ]]; then
    check_startup_maps base-decomp "$a"
    cmp "$OUT/base-decomp.f32" "$OUT/$a.f32"
  fi
  durable_arm "$BUILD" "$MARKED_W0" decomp "$mode" "$b" \
    --expert-map-in "$OUT/$a.map" --expert-map-out "$OUT/$b.map"
  cmp "$OUT/$a.map" "$OUT/$b.map"
  cmp "$OUT/$a.f32" "$OUT/$b.f32"
done
```

Session 7: comparison on **live mirror selection**, not a durable or partition-only run. The
DSpark diagnostic records exact owner/stocked maps and compact Hot/Cold assignments, decode and
verify inputs, and published IDs. Require actual verify copy use on **both** builds in each cell
and compare these records and the FP32 dumps exactly. An empty assignment witness does not count.
Use a matched diagnostic KV capacity for both arms if the production placement lacks a winning
copy; record it separately. The P5 durable control above is not a substitute for this check.

```bash
for mode in full replay; do
  for profile in cal1 code decomp native; do
    weights=$(legacy_weights "$profile")
    a=live-base-$profile-$mode b=live-reviewed-$profile-$mode
    run_dspark "$BASE_BUILD" "$weights" "$profile" "$mode" "$a"
    run_dspark "$BUILD" "$weights" "$profile" "$mode" "$b"
    jq -es 'map(.ranked_mirror_parity) | .[0] == .[1]' "$OUT/$a.json" "$OUT/$b.json"
    cmp "$OUT/$a.f32" "$OUT/$b.f32"
  done
done
```

## Sessions 8–9: marked Program

Use `mode=full` in session 8 and `mode=replay` in session 9. P5 compares graph/eager exactly
and solo/batched and verify/sequential within the different-route envelope (report top-1 and
mean KL; threshold 0.95 and 0.025). Resolve a failure against the same-content W0 control and
first diverging layer/route. Do not waive unexplained mixed drift.

```bash
run_p5 "$BUILD" "$CANDIDATE" decomp "$mode" use "candidate-$mode" --speed-rounds 0
KV=${AUDIT_KV:-2970000} run_p5 "$BUILD" "$CANDIDATE" decomp "$mode" use "copy-audit-$mode" \
  --speed-rounds 0 --check-stocked-copies
jq -e '.ok and .mixed_inventory and
  ([.copy_decode.mixed_copy_packets_by_bank[], .copy_verify.mixed_copy_packets_by_bank[]] | all(. > 0))' \
  "$OUT/copy-audit-$mode.json"
run_dspark "$BUILD" "$CANDIDATE" decomp "$mode" "dspark-$mode"
jq -e '.ok and (.ranked_mirror_parity.verify |
  .checked_logprobs > 0 and .logprob_max_abs_error <= 0.0001 and
  (.mixed_packets_by_bank | add > 0))' "$OUT/dspark-$mode.json"
```

The copy audit reads actual stocked records (including legacy extras after native omission) and
replays whole joined BF16 packets with their original slots, mask, extent and compact count.
It requires mixed copy use on **each** bank in decode and T=64 verify. Attempt at production KV
first if its map has the needed copies; otherwise use the diagnostic placement from preflight.
Do not repeat the same copy audit at two capacities when the first qualifies.

## Sessions 10–11: marked Engine and DMA ring

Bind these commands directly to `CANDIDATE`. `--expert-profiles` explicitly loads decomp, checks
resident frontier and checkpoint forks, same-profile SSD restore with DSpark state/logprobs, and
cross-profile rejection on the same SSD root. Its static ordered pair, pinned budgets and
production-size pool prevent placement changes from masquerading as state differences. Retain
startup maps and results. Inspect actual mixed prefill and reuse on both physical helpers in
this run; an Op projection result or Program decode/verify packet is not an Engine witness.

```bash
export NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS="$CANDIDATE"
engine_args=(--expert-profiles)
if [[ $mode == replay ]]; then engine_args+=(--prefill-mode replay); fi
rocprofv3 --kernel-trace --hip-trace --output-format csv --output-directory "$OUT/dma-$mode" -- \
  "${T}deepseek_v4_1_flash_engine_real_test" "${engine_args[@]}" | tee "$OUT/engine-$mode.log"
# Session 11 only; bound startup and teardown as well as the test's 15 s live-drain check.
timeout --kill-after=30s 12m "${T}deepseek_v4_1_flash_helper_real_test" --pair-replay-fault decomp \
  | tee "$OUT/marked-pair-fault.log"
```

Correlate GPU agent IDs to PCI roles. In the decomp arm on **each** role require live
`prefill_import_packet` → mixed projection/`mixed_merge_kernel` on the compute stream and
`prefill_export_packet` on the response stream; correlate ticket order and HIP event dependencies.
Exclude startup warm-up (no real import), and do not count decode merges followed by
`mixed_publish_kernel`. Require at least three ordered live DMA tickets in a round per role
(two-entry ring wraps), slot export before same-slot reuse, and completed drain. For replay
retain both encoder and decoder-tail rounds. This can be checked with a short captured trace of
that same workload if the tracing buffer overflows; do not treat truncated traces as passes.
The fault cell must reach Cold's injected submit failure after Hot publishes, report the causal
HipError, poison both mailboxes, refuse later work and complete teardown. The test's 15 s assertion
starts after construction and distinguishes drain from expiry at the watchdog deadline.

## Session 12: served step-3 gates

Use the approved max-c2 runner's `max_gpu.identity` and `max_gpu.sentinel` entry points separately,
not `3-max-numerics.sh` (that wrapper selects the incumbent campaign snapshot). Bind
`max_gpu.PROD` and `stage1_gpu.INCUMBENT` to the production control; set `stage1_gpu.BUILD` to the
**reviewed** build and `stage1_gpu.SUPER` to the marked artifact being served. Give each call a
fresh `stage1_gpu.WORK`. Set the ports and ordered pair to the reviewed runner configuration.

* Run `identity(ENGRAM, prod_kv, cal1_kv, source_bf16=...)` in the approved Python-enabled GDB
  runner. Hold the deployed Q5_K content fixed if the candidate changes embeddings. Require the
  exact served cal1 DSpark IDs/logprobs, matching owners/stocked maps and real verify rounds in
  full and replay. If split across bookings, key receipts by mode and use the respective single
  mode of the unchanged identity procedure.
* Run `sentinel(ENGRAM, candidate_freeze)` with `stage1_gpu.SUPER=CANDIDATE`, not the incumbent
  artifact. The runner must first admit decomp with production roles, 16 lanes, 262,144 context,
  2,970,000 tokens (46,407 pages), static helpers, replay, adaptive DSpark, 6 GiB KV RAM with 16
  system prompts and 4 GiB Engram RAM. Require no tail or shrink; reconcile actual per-card
  usable/native/IQ/mirror/spare bytes and 224/320 buckets against the frozen candidate inventory.
  Keep the paired C1 short/C8 long warmed sentinel and sampled code, tool schema/framing and
  repeated-result/polling smoke on both profiles. Do not use the step-4 quality gates as a
  substitute for step-3 smoke or admission.

Seal the step-3 receipt only after sessions 1–12 pass. Bind per-cell artifact/selected payload,
reviewed executable and image, physical roles, logs/traces and witnessed dispatch to the report.
An incumbent result remains a labeled control. Production admission or failure at full geometry
must be stated separately from any diagnostic placement and any performance outcome.

## Sessions 13–14: speed after correctness

Session 13: P5 teacher-forced throughput covers B1/4/8/12/16. Use fixed durable maps and equal
warming with no diagnostic timing on the throughput arms. Check output maps after each arm.

```bash
for mode in full replay; do
  for arm in a1 b1 b2 a2; do
    weights=$LEGACY_W0
    if [[ $arm == b* ]]; then weights=$MARKED_W0; fi
    name=speed-$mode-$arm
    run_p5 "$BUILD" "$weights" decomp "$mode" durable "$name" \
      --expert-map-in "$OUT/w0-legacy-$mode.map" --expert-map-out "$OUT/$name.map" \
      --speed-rounds 64 --teacher-forced-speed
    cmp "$OUT/w0-legacy-$mode.map" "$OUT/$name.map"
  done
done
```

Session 14, independently resumable blocks: prepare fixed-route graph replay of the Op fixtures
before booking. Run one-codec and second/third-group work on CUDA and both HIP roles with the
same logical shapes (empty bound bucket, rare expert and realistic occupancy); include fixed
verify extents below/at/above 48 and record full/replay prefill time. Report encoded bytes beside
times and do not attribute a byte change to launch overhead. Use existing oracle fixture routes
rather than another full correctness sweep. Compare W0 and the candidate with production copy
selection at identical deployed capacity/roles in timed P5 (`run_p5` with `use`, equal
`--speed-rounds 64 --teacher-forced-speed`) and with the same DSpark policy in the paired served
C1 short/C8 long workload from the sentinel. Report ms/round, throughput, verify cost,
prefill/TTFT and p95 SSE gaps; keep per-side planned/active codec groups, maps, compact packet
widths and distinct-record byte estimates separate from measured traffic. Reuse session 12's
served candidate waves if their harness, placement and warmed pairing match; otherwise run a
new matched block. Label tuned/instrumented runs separately and collect a short timeline only
if attribution is unresolved. Report measured losses even when they clear the coarse sentinel.
