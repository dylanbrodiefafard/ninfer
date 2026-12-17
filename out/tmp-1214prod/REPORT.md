# DeepSeek 1214 production candidate

Branch `deepseek-1214-prod` integrates `deepseek-prod-1217` (`1ac61b9e3`) into the calibrated
1214 branch (`62c004e86`) with a two-parent, no-fast-forward merge. The merge applied without
textual conflicts. This is a CPU and build handoff, not GPU qualification or approval to deploy.

## Integration review

- **S36 × checkpoint frontend.** Chat Completions selects the first nonempty reasoning source
  (`reasoning_content`, `reasoning`, `reasoning_text`, then ordered text from `reasoning_details`)
  before target rendering. Only the winner reaches the frontend and recovery analysis. The 1214
  renderer recognizes its allowlisted assistant grounding markers; it still treats turn and DSML
  control spellings as literal text. The retry rewrite removes the selected history before encoding
  with the same checkpoint; cache reuse still requires exact matching tokens. S36 conflict warnings
  retain source names and byte lengths, not the losing or winning text. A CPU regression test
  combines source selection with 1214 rendering and omission, including an ignored source that
  would fail 1214's image-placeholder check if selected.
- **S30 × native DSpark.** The round-time table and pooled hop seed come from the 1017 static-pair
  sweep, not a 1214 measurement. They are soft startup priors: clean settled rounds update timing
  and uniform probes train the law-specific hazards. Request evidence follows exact-frontier,
  same-law reuse; shared picker state is not restored from the old checkpoint. Do not invent 1214
  constants or retune the picker before measuring the candidate. Check cold and settled arm mix,
  actual acceptance and wall throughput with native 1214 MTP weights before deciding whether a
  checkpoint-specific seed is warranted. Base/drafter provenance must match at append time.
- **R5a × cal1 codec map.** Offline descriptor comparison of both DSpark bundles found all 90
  routed objects identical in format, layout, shape and byte count: 80 main IQ planes, six DSpark
  MXFP4 planes and four keep tensors. R5a dispatches on codec, columns and geometry, not checkpoint
  or source expert ID. The adjacent-halves MMA takes the same codec routes on cal1; descriptor
  identity is not a numerical kernel result.
- **R5b × placement.** The artifact checkpoint and ordered keep tensor select the prior before
  placement, which uses it for startup mapping and adaptive policy. All 7,680 cal1 keep IDs
  matched the compiled prior in packed order. The helper down kernel touches only the next
  scheduled item's down pointer, with the same codec-specific wave offset as its
  actual load. It does not consult source IDs or the prior. Cal1 can change item order, ownership
  and hit rates without changing the address or arithmetic contract; confirm that on the pair.

## CPU and build verification

- Checkpoint pairing, converter and route-count Python tests: **15 passed**, including both
  cross-checkpoint refusal cases against the local unappended 1017 and cal1 artifacts. The converter
  tests now check the actual ranking output and CLI rejection of an otherwise well-framed profile
  for a different target, instead of matching obsolete provenance prose.
- Full build passed in `ninfer-builder-dual-gpu` at `nice -n 19`, `-j 4`: Ninja Release,
  CUDA 13.1 `sm_120a`, ROCm 10.0 `clang++` `gfx1201`, HIP expert helper, benchmarks and tests
  enabled, matching `/build/deepseek-prod-1217`. The build waited for the timed GPU runners and
  held the coordination locks while compiling. No GPU inference, timing or device tests ran here.
- All **69** fast CPU CTests passed with the 1214 cal1 DSpark artifact and all three GPU visibility
  variables empty. The additional 1214 grammar oracle passed, and **5** focused frontend,
  recovery and placement/route-count cases passed with the 1017 artifact.
- `clang-tidy --changed 62c004e86` with clang-tidy 22.1.8: **190** translation units,
  zero diagnostics and zero failed runs. HIP sources were compiled by the warnings-as-errors
  build; this clang-tidy runner does not analyze `.hip` sources.

## Production gate plan (operator only)

Use the exact candidate server and tests from `/build/deepseek-1214-prod`, and the 1214 **cal1
DSpark** bundle with the 1214 **IQ4_NL Engram** table. Keep Arm A on the qualified
`/build/deepseek-prod-1217` server and its 1017 DSpark/Engram pair. The 1214 gate scripts currently
pin Arm B to `/build/deepseek-1214`; retarget B in both to this build and its matching source
checkout, including the container runner path and the speed gate's source-prior and CMake-cache
checks. Leave the control, assets, helper order, locks and production-equivalent launch options
unchanged. Run both `--dry-run` preflights after retargeting; neither is GPU evidence. The original
`tmp-1214w/RUN.md` still describes the dry checkpoint in places; the runner's pinned B assets are
cal1. Do not move or overwrite the baseline binaries to satisfy preflight.

| Gate | Required on this build |
| --- | --- |
| `out/tmp-1214w` | **`engine`, `smoke`, `loops`**. Require a real, non-skipped pair Engine pass, chat/thinking/forced-tool/SSE smoke with the production default verified, and the nine matched S37 trials per arm. Inspect matched repetition incidence and censored results separately; missing trials or non-deadline errors are incomplete. The small stress sample has no statistical pass threshold; review material new loops before promotion. |
| `out/tmp-1214s` | **`A1`, `B1`, `B2`, `A2`, `route-A`, `route-B`, `compare`** in one window. Require every C1/C4/C12 code and prose cell to be comparable and both paired wall-rate ratios to be at least 0.97; require comparable routing evidence as the gate's `compare` stage does. Inspect actual drafted/accepted extents, published tokens per round, K0–5 mix, tier misses and matched-shape helper work. Do not use instrumented diagnostic rates for the speed verdict or splice in older legs. |

The `tmp-1214w` Engine and smoke are narrower than the production integration gate. Carry over the
non-duplicated `out/tmp-merge` checks on this build: S30 real pair replay/continuation and
retry-refund/EOS recovery, S36 served replay (exact-frontier, omission and conflict controls), and
R5 CUDA/HIP oracles and helper BF16 dump parity. Use the cal1 pair for artifact-dependent checks
and preserve fixed inputs for exact A/B kernel comparisons. The `tmp-1214s` ABBA replaces the old
1017 integration speed comparison for this checkpoint promotion; the old C4 speedup threshold is
not the 1214 no-regression criterion. Run GPU stages only in operator-approved exclusive windows.
