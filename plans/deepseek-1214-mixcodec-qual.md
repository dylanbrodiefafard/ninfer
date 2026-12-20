# DeepSeek 1214 mixed decomp qualification

**Later-week booking only.** Candidate 3 stays on native MXFP4 upgrades. Do not run these
commands during CPU implementation or before read-only correctness review. A passing incumbent
control is not evidence for mixed dispatch. Retain the per-device reports and treat a skipped
executable as an unqualified cell.

## Setup

Run inside the qualified GPU build/diagnostic environment. Set `BUILD` to
`/build/deepseek-1214-mixcodec`, `BASE_BUILD` to the exact incumbent build, `LEGACY_W0` to the
sealed legacy decomp artifact, `MARKED_W0` to its same-content rewrite, `CANDIDATE` to the
reviewed mixed candidate, `CODE_SUPERSET` to the exact code-bearing incumbent control, and
`ENGRAM` to the bound 1214 IQ4_NL tier. Set `HOT_PCI` and `COLD_PCI` to the physical R9700s in
qualified role order. Set `HOT_ROCR` and `COLD_ROCR` to the corresponding ROCr GPU UUIDs and
`PRIMARY_CUDA` to the RTX 5090 UUID. `OUT` must be a fresh output directory. Supply `PANELS`
as an ordered Bash array of 16 public or approved token-ID panel paths; each needs at least
`1100 + 8*lane + 32 + 64` tokens. Set `MARKED_CODE_SUPERSET` to the same-content marked rewrite
of `CODE_SUPERSET` if testing the code identity, and `AUDIT_KV` to the reviewed diagnostic KV
capacity if production capacity leaves too little eligible mirror slack (default below is 2,970,000).
Supply `DSPARK_PROMPTS` as 1–16 public or approved JSON arrays of prompt token IDs, each shorter
than 8,187 tokens and selected to exercise mixed verify on the diagnostic pair. Use the same inputs,
roles and driver/toolchain across arms. Create `OUT` before launching the diagnostics.

## Op numerical controls and sanitizer

On a booked node, with no live server, the commands for the incumbent cases are:

```bash
export CUDA_VISIBLE_DEVICES="$PRIMARY_CUDA"
export NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS="$LEGACY_W0"
"$BUILD/tests/ninfer_iq_clamped_experts_test" --real
for gpu in "$HOT_ROCR" "$COLD_ROCR"; do
  ROCR_VISIBLE_DEVICES="$gpu" "$BUILD/tests/ninfer_iq_clamped_experts_helper_test"
  ROCR_VISIBLE_DEVICES="$gpu" "$BUILD/tests/ninfer_iq_clamped_experts_helper_test" --real
done
for tool in memcheck racecheck initcheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 1 \
    "$BUILD/tests/ninfer_iq_clamped_experts_test" --sanitizer
done
```

The mixed modes use independent FP64 weight/activation oracles at 5120×2304, check separate
A8/BF16 conformance, exercise 224/320 rows and keep the narrow/wide item and transport boundaries.
The CUDA graph runs empty then populated occupancy; the HIP packet cases publish Skip then Work.
The staged helper test also covers the prefill projection path at 4,096 columns. The Engine
prefill DMA ring and its failure/drain checks are separate from the staged Op test.

```bash
"$BUILD/tests/ninfer_iq_clamped_experts_test" --mixed
"$BUILD/tests/ninfer_iq_pair_round_partition_test"
"$BUILD/tests/ninfer_iq_pair_mailbox_test"
for gpu in "$HOT_ROCR" "$COLD_ROCR"; do
  ROCR_VISIBLE_DEVICES="$gpu" "$BUILD/tests/ninfer_iq_clamped_experts_helper_test" --mixed
done
for tool in memcheck racecheck initcheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 1 \
    "$BUILD/tests/ninfer_iq_clamped_experts_test" --mixed-sanitizer
done
```

Allow **20–45 min** for incumbent oracles, **30–60 min** for incumbent sanitizer, **45–90 min**
for mixed Ops and **30–90 min** for mixed sanitizer. These are booking estimates.

## Legacy execution identity control

The diagnostics must be built with `BUILD_TESTING=ON` and HIP helper support enabled. Compare matched
placement, exact FP32 dumps, and the served cal1 token/logprob identity gate; matched KV alone
does not establish matched assignment. The existing `--logit-output` path is a decode and
verify dump over solo/batched and graph/eager runs. Use durable dispatch for this byte control;
record actual owner and stocked maps separately.

```bash
set -euo pipefail
run_p5() {
  local build=$1 weights=$2 profile=$3 mode=$4 name=$5
  shift 5
  "$build/src/targets/deepseek_v4_1_flash/ninfer_deepseek_v4_1_flash_p5" \
    --weights "$weights" --engram-tier "$ENGRAM" --out "$OUT/$name.json" \
    --expert-profile "$profile" --prefill-mode "$mode" --lanes 16 --prompt 1100 --steps 32 \
    --expert-helper-pci "$HOT_PCI" --expert-helper-pci "$COLD_PCI" \
    --expert-residency static --pair-placement ranked-mirrors \
    --mirror-dispatch durable --kv-capacity 2970000 "$@" "${PANELS[@]}" \
    2>"$OUT/$name.stderr"
}
check_startup_maps() {
  grep '^deepseek expert placement owner=' "$OUT/$1.stderr" >"$OUT/$1.maps"
  grep '^deepseek expert placement owner=' "$OUT/$2.stderr" >"$OUT/$2.maps"
  cmp "$OUT/$1.maps" "$OUT/$2.maps"
}
for profile in cal1 code decomp; do
  weights=$LEGACY_W0
  if [[ $profile == code ]]; then weights=$CODE_SUPERSET; fi
  run_p5 "$BASE_BUILD" "$weights" "$profile" full "base-$profile" \
    --speed-rounds 0 --logit-output "$OUT/base-$profile.f32"
  run_p5 "$BUILD" "$weights" "$profile" full "candidate-$profile" \
    --speed-rounds 0 --logit-output "$OUT/candidate-$profile.f32"
  check_startup_maps "base-$profile" "candidate-$profile"
  cmp "$OUT/base-$profile.f32" "$OUT/candidate-$profile.f32"
done
for profile in cal1 code; do
  legacy=$LEGACY_W0 marked=$MARKED_W0
  if [[ $profile == code ]]; then legacy=$CODE_SUPERSET marked=$MARKED_CODE_SUPERSET; fi
  for schema in legacy marked; do
    run_p5 "$BUILD" "${!schema}" "$profile" full "$profile-$schema" \
      --content-identity --speed-rounds 0 --logit-output "$OUT/$profile-$schema.f32"
  done
  check_startup_maps "$profile-legacy" "$profile-marked"
  cmp "$OUT/$profile-legacy.f32" "$OUT/$profile-marked.f32"
  jq -es 'all(.[]; .ok and (.mixed_inventory | not)) and (map(.content_identity) | unique | length == 1)' \
    "$OUT/$profile-legacy.json" "$OUT/$profile-marked.json"
done
```

Allow **25–50 min** for the six cross-build P5 startups and extra time for selected-content
hashing. Report any nonzero exit and retain the reports; a matching logit dump is not a
substitute for matched placement or passing the different-route thresholds.

## Mixed P5 and step 3

Run matched W0 legacy/marked first, then the mixed candidate. Pin the exact stocked and durable
maps from legacy W0, and dispatch durable-only for the exact cross-schema logits control. The
stocked-copy check separately audits actual readback and whole joined packets in decode and
T=64 verification, with original order, extent and compact count. On marked mixed weights it
requires a packet with both a used copy and multiple contributing codec pairs on **each** bank
in **each** phase. If there is insufficient coverage at production KV capacity, rerun the copy
audit at a separately reviewed `AUDIT_KV`; do not use it as production-admission evidence.

```bash
for mode in full replay; do
  run_p5 "$BUILD" "$LEGACY_W0" decomp "$mode" "w0-legacy-$mode" --speed-rounds 0 \
    --expert-map-out "$OUT/w0-legacy-$mode.map" --logit-output "$OUT/w0-legacy-$mode.f32"
  run_p5 "$BUILD" "$MARKED_W0" decomp "$mode" "w0-marked-$mode" --speed-rounds 0 \
    --expert-map-in "$OUT/w0-legacy-$mode.map" --expert-map-out "$OUT/w0-marked-$mode.map" \
    --logit-output "$OUT/w0-marked-$mode.f32"
  cmp "$OUT/w0-legacy-$mode.map" "$OUT/w0-marked-$mode.map"
  cmp "$OUT/w0-legacy-$mode.f32" "$OUT/w0-marked-$mode.f32"
  run_p5 "$BUILD" "$CANDIDATE" decomp "$mode" "candidate-$mode" \
    --mirror-dispatch use --speed-rounds 0
  run_p5 "$BUILD" "$CANDIDATE" decomp "$mode" "copy-audit-$mode" --mirror-dispatch use \
    --kv-capacity "${AUDIT_KV:-2970000}" --speed-rounds 0 --check-stocked-copies
  jq -e '.ok and .mixed_inventory and
    ([.copy_decode.mixed_copy_packets_by_bank[], .copy_verify.mixed_copy_packets_by_bank[]] | all(. > 0))' \
    "$OUT/copy-audit-$mode.json"
done
```

The P5 results cover graph/eager, solo/batched and verify/sequential controls. Run the marked
DSpark log-probability diagnostic on the live verify columns, in addition to the Engine campaign
for retained/forked state and serving:

```bash
for mode in full replay; do
  "$BUILD/src/targets/deepseek_v4_1_flash/ninfer_deepseek_v4_1_flash_dspark" \
    --weights "$CANDIDATE" --engram-tier "$ENGRAM" --expert-profile decomp --prefill-mode "$mode" \
    --expert-helper-pci "$HOT_PCI" --expert-helper-pci "$COLD_PCI" --kv-capacity 2970000 \
    --ranked-mirror-parity "$OUT/dspark-$mode.f32" --out "$OUT/dspark-$mode.json" \
    "${DSPARK_PROMPTS[@]}"
  jq -e '.ok and (.ranked_mirror_parity.verify |
    .checked_logprobs > 0 and .logprob_max_abs_error <= 0.0001 and
    (.mixed_packets_by_bank | add > 0))' "$OUT/dspark-$mode.json"
done
```

Allow **40–80 min** for the mixed parity arms after a stable artifact.

The incumbent step-3 launch, from the max-c2 campaign worktree, is:

```bash
nice -n 19 out/tmp-vw/3-max-numerics.sh --execute-reviewed --keep "$KEEP" --image "$IMAGE" \
  --build-dir "$BUILD" "$CAMPAIGN_ID"
```

Run the mixed P5 and DSpark commands above as explicit qualification arms and bind their reports
and the selected payload identity into the step-3 receipt. The incumbent campaign driver
alone does not validate the marked pack or establish mixed execution. Preserve the 2,970,000-token production
admission and served sentinel geometry, retention and SSD isolation, and the independent cal1
identity control. Estimate **15–30 min** for the sentinel plus **1.5–2.5 h** for incumbent
numerics, in addition to the mixed-specific diagnostics.

## Decode-speed A/B

The P5 teacher-forced throughput command makes B1/4/8/12/16 cells in one invocation. Use the
same `run_p5` function and durable-only maps to remove runtime mirror reassignment from the
launch-overhead measurement. Verify map equality before interpreting throughput. After the
marked runtime has passed the controls:

```bash
for mode in full replay; do
  for arm in a1 b1 b2 a2; do
    weights=$LEGACY_W0
    if [[ $arm == b* ]]; then weights=$MARKED_W0; fi
    run_p5 "$BUILD" "$weights" decomp "$mode" "speed-$mode-$arm" \
      --expert-map-in "$OUT/w0-legacy-$mode.map" --speed-rounds 64 --teacher-forced-speed
  done
done
```

Estimate **45–90 min** for both ABBA blocks. Add the fixed-route one-codec versus mixed
dispatch replay on both devices and fixed verification extents on either side of the transport
boundary before claiming an isolated launch cost. Then run the real candidate versus W0 with
production copy selection and the paired served C1/C8 sentinel. Record verify cost, per-side
codec groups and distinct-record byte estimates, along with decode, prefill and p95 SSE gaps.
Allow **30–60 min** for the additional replay and served comparison, excluding investigation.
