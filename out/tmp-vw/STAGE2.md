# DeepSeek 1214 variable width — stage 2 handoff

## Delivered

- `cal1` keeps its 192 packed rows and `code` keeps the audited 193–201 live rows in its 224-row bucket. `decomp` selects an artifact-provided ordered keep of 192–320 rows per layer, using the 224-row bucket where it fits and the 320-row bucket otherwise. It has no compiled keep. It shares the cal1 core, not another profile's calibrated extra encodings. The default stays `code` when present; a decomp-only superset defaults to `cal1`.
- The 320-row BF16 projection feeds both the standalone and fused top-six routes. Padding is not ranked; ties use nine ID bits, and both paths retain the ordered FP32 normalization. Pair dispatch sorts exact 33-bit directional keys in 64-bit storage, with sentinel last and 12-word aligned planes (10 live words). CUDA route counts publish the high IDs. CUDA grouping, Hot Split48, Cold compact import, and durable-only prefill carry I32 route IDs and compact record-table offsets. DSpark still uses its original 64-of-128 draft routes and six target routes per verification column.
- Binding checks the whole profile inventory before upload. Only selected experts and routers are materialized. Expanded profiles require the static helper pair, no flex mirrors, and no host tail. Exact bank admission uses the requested KV geometry, accounts for startup allocations and registration margins, and funds the selected decomp Hot mirror space floor before committing to upload. The cal1 prior places the shared core; it is not measured decomp traffic. SSD state selects a namespace from the active numerical content (not the inactive profiles or mirror-space floor).

## CPU evidence

Builds used `NINFER_DEV_CONTAINER=ninfer-builder-dylan`, CUDA 13.1 / gfx1201 HIP, `nice -n 19`, `-j 4`, one at a time, in `/build/deepseek-1214-varwidth320` with a private source copy. Built the CLI/server, parity/P5, wide CUDA/HIP operator tests and the real Engine profile test. The five focused CPU CTests passed: artifact reader, serve options, DeepSeek inventory and placement, IQ pair partition, and IQ pair mailbox. The CUDA-linked CPU tests used the driver ABI stub, not a device. Pinned clang-tidy 22.1.8 `--changed 9472b6d54` checked 51 translation units with no diagnostics or failed runs. Python 3.11 compile checks and converter/profile tests passed (40 passed, two real unappended-artifact fixtures skipped); CPU admission of the named cal1+DSpark base found 1,046 objects and 7,680 packed IDs. No GPU, coordination lock, transcript, selected decomp pack, or production build directory was used.

The review fixes rebuilt the HIP mailbox fixture and the DSpark probe in the same builder. The five focused CPU CTests and the probe's CPU argument checks passed. Changed-line clang-tidy 22.1.8 reported no diagnostics, and the probe passed a syntax check against the incumbent headers. Neither the HIP fixture nor the cross-build numerical gate was run on hardware.

The host pair oracle recomputes all directed prefixes from route sets, including >32-bit keys and the 255/319 tie. GPU tests compare the FP64 router/linear and decoded-IQ oracles, the exact fused shortlist ranks and FP32 weight bits, and actual high-ID packets and ragged counts. Cal1/code arithmetic and traversal order are unchanged; the cross-build bit check at matching placement below is still required. A different ownership/mirror layout does not license a bit comparison.

## Off-hours GPU gate — not run

Run in the approved exclusive three-GPU window, separately from the stage-one booking. Follow the operator/coordination rules in step 3 of [STAGE1.md](STAGE1.md). `BUILD` is the stage-two build as mounted in the GPU-enabled shell; `SUPER` is an explicitly named cal1/code artifact for controls, or the approved artifact containing the chosen decomp keep for the candidate. `ENGRAM`, `HOT`, and `COLD` are explicit tier path and PCI assignments. Do not use the CPU ABI stub here. Keep logs numeric and never capture request/response text.

```bash
set -euo pipefail
: "${BUILD:?}" "${SUPER:?}" "${ENGRAM:?}" "${HOT:?}" "${COLD:?}"
for test in bf16_projection sqrt_softplus_route iq_pair_round_partition \
            iq_pair_mailbox iq_expert_partition iq_clamped_experts; do
  "$BUILD/tests/ninfer_${test}_test"
done
for tool in memcheck racecheck; do
  for test in bf16_projection sqrt_softplus_route iq_pair_round_partition \
              iq_pair_mailbox iq_expert_partition iq_clamped_experts; do
    scope=()
    case "$test" in bf16_projection|sqrt_softplus_route|iq_clamped_experts) scope=(--sanitizer);; esac
    compute-sanitizer --tool "$tool" --error-exitcode 1 \
      "$BUILD/tests/ninfer_${test}_test" "${scope[@]}"
  done
done
# Run on each R9700, with the operator-verified ROCr device selectors.
for dev in "${HOT_ROCR:?}" "${COLD_ROCR:?}"; do
  ROCR_VISIBLE_DEVICES="$dev" "$BUILD/tests/ninfer_iq_clamped_experts_helper_test"
done
export NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS="$SUPER"
export NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM="$ENGRAM"
export NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI="$HOT"
export NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI="$COLD"
engine="$BUILD/tests/ninfer_deepseek_v4_1_flash_engine_real_test"
"$engine" --expert-profiles
"$engine" --expert-profiles --prefill-mode replay
"$engine" --dspark-logprobs
```

- The HIP fixture covers bank widths 193, 201, 257, 309 and 320 at packet widths 47/48 using both import routes. The Engine profile gate uses 2,970,048 KV tokens, tests seeded SSD frontier and turn-checkpoint restarts in full/replay, rejects earlier profiles' entries, checks the exact active keep and compares resident/restored DSpark acceptance and published log probabilities. Repeat for the candidate artifact as soon as it exists.
- For cal1 and code isolation, keep the ranked-band parity commands and exact file comparison from [STAGE1.md](STAGE1.md) step 3 with `--expert-profile "$profile"` and the **same** control superset on both binaries. This checks teacher-forced decode and replay state taps, not production mirror dispatch. The ranked-mirror comparison below is required in addition.
- Repeat the production fixed-K speed/readiness cells separately at matched placement with ranked mirrors, including long full/replay prefill. Use the paired 3% directions (throughput down, p95 emission gap up), not an instrumented run for speed.
- With the same numeric panels, `"$P5" --weights "$SUPER" --engram-tier "$ENGRAM" --expert-profile "$profile" --expert-helper-pci "$HOT" --expert-helper-pci "$COLD" --kv-capacity 2970048 --pair-placement ranked-mirrors --check-stocked-copies --speed-rounds 0 --out "$NUMERIC_REPORT" "${panels[@]}"` audits actual copied helper partials bitwise when the panel exercises the stocked copies. Use the documented P5 path in stage one; a capacity-ceiling layout may not stock the copies needed for this gate.

### Cross-build static-pair numerics

Use the DSpark probe from this checkout on both builds. For the stage-one incumbent (`9472b6d54`), overlay **only** `tools/parity/deepseek_v4_1_flash/dspark.cpp` on its source tree and build `ninfer_deepseek_v4_1_flash_dspark` with HIP enabled against the incumbent libraries. Do not port the stage-two router, selector, admission accounting, or runtime. Set `INCUMBENT_DSPARK` to that executable, not the incumbent server from the speed A/B, which predates the two-profile control superset.

Both arms load the same DSpark-appended `SUPER`, with the same Engram tier, two PCI arguments, and ordered synthetic `panels` (JSON arrays of token IDs, as in stage one). Each profile runs after full and replay prefill, with one greedy batched decode followed by a K4 DSpark draft and target verify. The probe records both actual helper roles, the full durable owner and per-bank mirror maps, joined packet IDs, verify chains and published IDs. It fails if the verification packets did not use a stocked mirror. The binary file contains all decode columns followed by all verify columns, in row/column order, as FP32 logit bytes.

```bash
set -euo pipefail
: "${INCUMBENT_DSPARK:?}" "${NUMERIC_DIR:?}"
: "${CONTROL_KV:=2970048}"
DSPARK="$BUILD/src/targets/deepseek_v4_1_flash/ninfer_deepseek_v4_1_flash_dspark"
mkdir -p "$NUMERIC_DIR"
for profile in cal1 code; do
  for mode in full replay; do
    cell="$NUMERIC_DIR/$profile-$mode"
    for arm in incumbent stage2; do
      bin=$DSPARK; capacity=$CONTROL_KV
      if [[ $arm == incumbent ]]; then
        bin=$INCUMBENT_DSPARK; capacity=${INCUMBENT_CONTROL_KV:-$CONTROL_KV}
      fi
      "$bin" --weights "$SUPER" --engram-tier "$ENGRAM" \
        --expert-helper-pci "$HOT" --expert-helper-pci "$COLD" \
        --expert-profile "$profile" --kv-capacity "$capacity" --prefill-mode "$mode" \
        --out "$cell-$arm.json" --ranked-mirror-parity "$cell-$arm.f32" "${panels[@]}" \
        > "$cell-$arm.stdout"
    done
    python3.11 - "$cell-incumbent.json" "$cell-stage2.json" <<'PY'
import json
import sys
from pathlib import Path

old, new = (json.loads(Path(path).read_text())["ranked_mirror_parity"] for path in sys.argv[1:])
if old["placement"] != new["placement"]:
    sys.exit("inconclusive: helper roles or durable/mirror placement differ")
if old != new:
    sys.exit("mismatch: decode or DSpark verify IDs, copy dispatch, or output shape differ")
PY
    cmp "$cell-incumbent.f32" "$cell-stage2.f32"
  done
done
```

The capacity ceiling is not guaranteed to leave useful stocked mirrors. If no verify packet uses one, select a common capacity with more mirror space or change the synthetic panels and rerun both arms. If startup reserve accounting shifts placement at the same capacity, find a matching layout before comparing logits; record any per-arm capacity adjustment. Do not treat mismatched layouts or a no-copy run as a pass. The P5 stocked-copy audit above independently checks copied BF16 partials against the source record within a build; it does not replace this cross-build gate.

## Estimates and decision

The measured native candidates reach 276 (`+10.5 GB`), 287 (`+12.5 GB`), and 309 (S-fill, `+16.35 GB`). At the old 32.466 GB Hot allocation and 15.924 GB Hot cal1 base, they leave about **6.04 / 4.04 / 0.19 GB** for mirrors before changes in the actual usable budget. These are not admission results. For example, a 4.0 GB floor is a meaningful A/B for the smaller two, very tight for +12.5 GB, and rules out S-fill at that capacity. S-fill needs an explicitly lower floor (or a separately qualified placement); no silent spill or KV shrink is permitted. The 18/21/27 layers above 224 in those respective candidates bring the primary router increase to about 30.8/33.8/39.7 MB relative to cal1. The largest bucket adds 1.5 MiB of 4,096-column logits scratch relative to the 224 bucket.

Budget roughly **1–2 GPU hours** for the operator/sanitizer and Engine numerics (including restart and control isolation), then **0.75–1.5 GPU hours** for the paired speed cells. The selected candidate's CPU packing is a several-hour job, dependent on its extra codec mix and storage throughput; its separately counted calibration and served quality gate are not included. The candidate decision and calibration data remain prerequisites. See the measurement worktree's `out/tmp-measure/DECOMP-SCREEN.md` for the frozen native screen and selection rule; that screen is not the quantized or served promotion gate.
