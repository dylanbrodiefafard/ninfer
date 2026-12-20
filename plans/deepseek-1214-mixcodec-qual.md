# DeepSeek 1214 mixed decomp qualification

**Later-week booking only.** Candidate 3 stays on native MXFP4 upgrades. Do not run these
commands during CPU implementation or before read-only correctness review. This draft records
the runnable incumbent controls and the remaining mixed command requirements. The mixed
runtime, mixed Op cases and mixed stocked-copy replay are not available in this revision;
running an incumbent control on marked weights is not mixed qualification.

## Setup

Run inside the qualified GPU build/diagnostic environment. Set `BUILD` to
`/build/deepseek-1214-mixcodec`, `BASE_BUILD` to the exact incumbent build, `LEGACY_W0` to the
sealed legacy decomp artifact, `MARKED_W0` to its same-content rewrite, `CANDIDATE` to the
reviewed mixed candidate, `CODE_SUPERSET` to the exact code-bearing incumbent control, and
`ENGRAM` to the bound 1214 IQ4_NL tier. Set `HOT_PCI` and `COLD_PCI` to the physical R9700s in
qualified role order. Set `HOT_ROCR` and `COLD_ROCR` to the corresponding ROCr GPU UUIDs and
`PRIMARY_CUDA` to the RTX 5090 UUID. `OUT` must be a fresh output directory. Supply `PANELS`
as an ordered Bash array of 16 public or approved token-ID panel paths; each needs at least
`1100 + 8*lane + 32 + 64` tokens. Use the same inputs, roles and driver/toolchain across arms.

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

Allow **20–45 min** for incumbent oracles and **30–60 min** for sanitizer controls. The mixed
suite must add an explicit mode to each executable and a mixed sanitizer subset before the
booking. It must cover real 5120×2304 projections, mixed gate/down offsets; 224/320 rows;
empty and skewed buckets; mature CUDA narrow/wide and HIP SIMT/W8/wide profiles; mapped,
Split48 and DMA; and Skip followed by a populated replay. Compare each backend against the
FP64 reference and separate A8/BF16 conformance rules in the design. Allow **45–90 min** for
the mixed Op runs and **30–90 min** for mixed sanitizer, provisional until implemented.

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
    --mirror-dispatch durable --kv-capacity 2970000 "$@" "${PANELS[@]}"
}
for profile in cal1 code decomp; do
  weights=$LEGACY_W0
  if [[ $profile == code ]]; then weights=$CODE_SUPERSET; fi
  run_p5 "$BASE_BUILD" "$weights" "$profile" full "base-$profile" \
    --speed-rounds 0 --logit-output "$OUT/base-$profile.f32"
  run_p5 "$BUILD" "$weights" "$profile" full "candidate-$profile" \
    --speed-rounds 0 --logit-output "$OUT/candidate-$profile.f32"
  cmp "$OUT/base-$profile.f32" "$OUT/candidate-$profile.f32"
done
```

Allow **25–50 min** for six startups and P5 panels. Report any nonzero exit and retain the
reports; different-route floor results are not replaced by an exact-logit comparison. Repeat
cal1 and code on their same-content marked rewrites to check selected identity and payloads.
The marked decomp arm additionally needs a way to assert or fix the owner/eligible-copy map
and executed assignments across modes; `run_p5` alone does not assert those conditions.

## Mixed P5 and step 3

After mixed P5 ships, run matched W0 legacy/marked first, then the mixed candidate. Compare
same-route graph/eager, solo/batched, verify/sequential, full/replay prefill and retained/forked
state. The exact stocked-copy diagnostic must read actual resident bytes on both banks, replay
whole joined packets with the same shape/slot profile, and require actual mixed-copy use in both
decode and verify on each bank. The incumbent `--check-stocked-copies` only covers decode and
is not a substitute. Allow **40–80 min** for these mixed parity arms after a stable artifact.

The incumbent step-3 launch, from the max-c2 campaign worktree, is:

```bash
nice -n 19 out/tmp-vw/3-max-numerics.sh --execute-reviewed --keep "$KEEP" --image "$IMAGE" \
  --build-dir "$BUILD" "$CAMPAIGN_ID"
```

The campaign driver must first learn to audit a marked pack and include mixed P5, marked
`--expert-profile decomp` live DSpark verify/logprobs with mixed coverage, and the selected
payload identity in the receipt. Do not point the unchanged campaign driver at a marked
candidate and treat its legacy checks as a PASS. Preserve the 2,970,000-token production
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
  run_p5 "$BASE_BUILD" "$LEGACY_W0" decomp "$mode" "speed-$mode-a1" \
    --speed-rounds 64 --teacher-forced-speed
  run_p5 "$BUILD" "$MARKED_W0" decomp "$mode" "speed-$mode-b1" \
    --speed-rounds 64 --teacher-forced-speed
  run_p5 "$BUILD" "$MARKED_W0" decomp "$mode" "speed-$mode-b2" \
    --speed-rounds 64 --teacher-forced-speed
  run_p5 "$BASE_BUILD" "$LEGACY_W0" decomp "$mode" "speed-$mode-a2" \
    --speed-rounds 64 --teacher-forced-speed
done
```

Estimate **45–90 min** for both ABBA blocks. Add the fixed-route one-codec versus mixed
dispatch replay on both devices and fixed verification extents on either side of the transport
boundary before claiming an isolated launch cost. Then run the real candidate versus W0 with
production copy selection and the paired served C1/C8 sentinel. Record verify cost, per-side
codec groups and distinct-record byte estimates, along with decode, prefill and p95 SSE gaps.
Allow **30–60 min** for the additional replay and served comparison, excluding investigation.
