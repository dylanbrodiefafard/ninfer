# DeepSeek 1214 protected max profile

**Status:** CPU-prepared, not GPU-qualified. This campaign uses `--expert-profile decomp` as the
existing 320-row execution identity. The +1.5 GB code campaign is not on this path. All launches
below are for operator-approved bookings, not a production cutover. No step starts, stops, or
reconfigures production. Keep other worktrees read-only: their code and numeric receipts are
inputs, not scratch space.

## Start here

Book the local 5090/Hot/Cold set exclusively for GPU steps. The two locks are acquired in queue,
then device order, and all three cards must be idle. Workers have deadlines, progress and RAM
checks; disposable containers are removed before releasing the locks. Packing takes no GPU lock
and uses four CPU threads at idle I/O priority; schedule it away from active weight streaming.

Use the selector output **after** the sink-row fix (including its `PROTECTED.json` and
`outlier-report.json`); the campaign does not rerun or modify the selector. Use one new ID and the
same proposal path throughout. The campaign writes private numeric receipts and atomic verdicts;
only `PASS` opens the next step. A missing verdict, failed gate, or inconclusive result cannot
qualify the candidate. The IQ2 contrast files are diagnostic packed weights, not a second served
profile.

```bash
cd /ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-maxprofile
umask 077
p=$HOME/ai/deepseek-1214-calib/private
s=$p/turnctl-keeps                        # Use the reviewed selector's actual output directory.
id=max-1214-protected-01
keep=$s/s-fill-protected.json
out/tmp-vw/0-confirm.sh --execute-reviewed --keep "$keep" --protected "$s/PROTECTED.json" \
  --outliers "$s/outlier-report.json" "$id"
# After step0 PASS, review screen.json, in particular coverage and paired control readouts.
out/tmp-vw/1-max-collect.sh --execute-reviewed --keep "$keep" --protected "$s/PROTECTED.json" "$id"
out/tmp-vw/2-max-pack.sh --execute-reviewed --keep "$keep" "$id"
out/tmp-vw/3-max-numerics.sh --execute-reviewed --keep "$keep" --image local/ninfer-maxprofile:gdb "$id"
out/tmp-vw/4-max-qualify.sh --execute-reviewed --keep "$keep" "$id"
# The last gate requires a separate, concurrent cal1 installation. See below.
out/tmp-vw/4-max-leak.sh --execute-reviewed --keep "$keep" --control-port 18078 \
  --control-receipt "$p/turnctl-replay/cal1-control.json" --request-sha256 "$approved_875_sha" "$id"
```

Work is under `out/tmp-vw/runs/max-<id>/`; the calibration seal is under
`$p/max-profile-<id>/`; the context-875 receipts are under `$p/max-leak-<id>/`. The launchers
require explicit execution review. Run commands **serially after checking the previous verdict**;
do not queue the block blindly. No automatic promotion, KV reduction or fallback. If a step ≥3 fails, rerun just that step with
`--attempt 2` (or increment the failed attempt number), then pass `--previous-attempt 2` to
its successor. The sealed collection and packed artifact are unchanged. The launchers
use a HIP-enabled build of this branch in the `deepseek-1214-maxprofile` subdirectory of the
`ninfer-dylan-varwidth-build` builder volume. Step 3 additionally needs **Python-enabled GDB** and
ptrace of its own child in the runner image (the default image does not contain GDB). Use an
approved local derivative of `local/ninfer-builder:dual-gpu` with GDB installed; pass it with
`--image`. For example, provision it separately with `docker build --pull=false -t
local/ninfer-maxprofile:gdb - < out/tmp-vw/Dockerfile.maxprofile` (no build context). The incumbent
executable comes from the existing read-only build mount.

For a CPU-only preflight, replace `--execute-reviewed` with `--dry-run` and use the audited but
**unprotected** `$p/corrected-calib-1214-v4/v4-candidates/keeps/s-fill.json`; omit `--protected`,
`--outliers` and leak control arguments. No candidate, watchdog, request replay, or GPU locks are
used by a dry run. The placeholder has 1,946 extras, maximum width 309, 27 wide layers and
16,352,501,760 routed bytes. It must not be deployed in place of the protected keep.

## Gates and time

| Step | What passes | Booking estimate |
|---|---|---|
| 0. Confirm | One full-model outlier scan over small audited work/decomp causal prefixes, then one 384-vs-383 ablation per nominee, each with a same-layer, same-size random ablation. Capture intrinsic outputs even for rare routes, BOS residual channels, first-key and learned-sink mass, NLL/KL and top-1 agreement, and repeated spans in the **teacher-forced argmax** trace. The latter is a propensity, not generated repetition onset. Protect full-removal effects separated from random and extreme experts discovered on the diverse slice even if the ablation is inconclusive. | Budget 15–25 min for scan/setup plus roughly 8–15 min per nominee (three streams on ~33k rows; shared layer staging). About 1.5–3 h for ten nominees; use the actual count/timing, not the small pooled-ablation estimate. |
| 1. Freeze + collect | Freeze the selector's proposal plus cal1, selector protection, confirmed super experts, and diverse-only extreme experts. Fund the source overlays before discretionary usage extras; reprioritize only the unprotected proposal pool by sealed 4× native 80/20 work/decomp mass per encoded byte. Never drop cal1 or protected IDs; fail on excess protected width or bytes. Replay each fit prefix once per sweep under this **final** router. | 1.7–2.7 GPU h. The archived code step 1 took ~84 min on 5090; wider banks and more routes per tile selection add staging/grouping cost, not a second forward for every expert. |
| 2. Pack | Same pinned CPU quantizer and IQ map for non-native extras; lossless MXFP4 plane layout for protected records. Pack the same-imatrix IQ2_XS diagnostics only for the native set. Validate complete dictionaries/plane counts and exact retained cal1 + DSpark descriptors and bytes. | 0 GPU h; plan 3–6 CPU h at `nice 19`, four threads, including retained reread. Exact time depends on mix, I/O competition and number of controls. Reserve ~110 GB free. |
| 3. Numerics/admission | CUDA oracles and memcheck/racecheck; dense and sparse HIP compact 47/48 packets on both R9700s; full/replay profile retention and DSpark logprobs; actual stocked-copy control plus decomp P5 graph/verify. Require live admission at production geometry. | 1.5–2.5 GPU h including production identity. |
| 4a. Precision, KL, speed + smoke | Compare full, native kept, and packed kept states. Full's BOS massive values (`abs > 100`) must retain sign and magnitude within 20% on the candidate, at the same layer/channel/session. Check each source-protected expert's peak-channel damage, same-input IQ2_XS vs native on routed turn rows, bit-exact output norm, and Q5_K head logit deltas at stop/think/tool boundary IDs. Quantized-vs-native-kept family mean NLL increase must not exceed 0.25 nats on observed turn-control families. Both work/decomp paired family KL lower 95% bounds must beat cal1 on unreserved holdout families. Served C1/8/12/16 short waves and long C8 compare completion tok/s (≥0.97) and p95 SSE gap (≤1.03) in every matched pair, plus code/tool/loop smoke. Compare each arm's stable maps across visits, not the cal1 and decomp maps to each other. Both are static; expanded does **not** use flex mirrors. | ~3–6 GPU h: 1.2–2.5 h precision/turn replay, 1–2 h KL, 0.75–1.5 h speed/smoke. These are planning ranges, not results. |
| 4b. Concurrent leak | In-memory context-875 replay with the turn-control checkout's unchanged numeric-only client. First require byte-exact live streaming preflight. Then 100 paired seeds; candidate ≤1 failure, cal1 ≥3 failures, candidate tool finishes no more than 5 percentage points lower. A length finish or detector flag counts once. | ~20–45 min on **each** pair of endpoints including startup. A passing screen is not a <1% population claim. |

The step-0 panel selects audited families by token IDs and numeric geometry: BOS at the beginning
of each prefix, delimiter-rich selections, a long context, and non-Latin script tokens if present
within a fitting prefix. Script is a vocabulary-based proxy, not a language label. The CPU
preflight selected 32,768 causal rows (work/decomp delimiter slices and a long work slice); no
non-Latin slice met the bounded selection. Families used by selection are excluded from release
KL and turn-control scoring; the placeholder excludes 15,167 work and 329 decomp scored rows.
The collector replay remains the full audited v4 fit. Neither the confirmation panel nor the
context-875 incident enters imatrix calibration.

**Calibration:** 983,091 real counted rows include all 601 owned turn-control anchors. Each
anchor contributes weight 4 to both the squared sums and support. The imatrix's logical weighted
row count is 984,894. Collection emits raw ordinary/turn counts as well as the combined sums. The
packer consumes **plain unweighted SwiGLU down input**, not the gate-weighted down product; gates
still affect the candidate's causal activations normally. At pack time each expert's normalized
importance is `(weighted_sum + 128 × pooled_layer_mean) / (weighted_count + 128)`, separately for
gate/up and down. Zero observations are visible, and use the layer prior. This stabilizes rare
records without claiming that the pseudo-counts are observations. The sealed PASS from the
varwidth step-1 run does **not** supply reusable rows: changing the keep changes winners and gate
normalization, hidden states and down inputs even for common experts; the new 4× mask also changes
sums and counts. Neither the old corpus receipt nor per-ID overlap proves exact reuse.

**Production identity:** unchanged incumbent `2502f9a8b` + production cal1 DSpark artifact versus
this branch + the superset explicitly selecting cal1. Both now use the incumbent compiled
assistant-generated counts for the exact cal1 keep; decomp uses the full-model teacher-forced
prior (joined by source ID), not those counts. Before scoring, capture the two mirror bitmaps
and durable owner vector from the live planner return (960/960/7,680 bytes), verify actual Hot
and Cold roles/RankedMirrors, and require all three maps byte-identical. Compare published token IDs
and serialized logprobs exactly, full and replay, greedy fixed K4, with live verification on both
requests. Mismatched maps or ambiguous token bytes are inconclusive. `--prod-kv`/`--cal1-kv` can
be adjusted for the **identity control only**; record the reason and never shrink the production
candidate's capacity to pass a gate.

**Sampler:** every sampled speed wave, code/tool smoke, repeated-result loop and leak request
uses the registered DeepSeek regular sampler on both arms: `--no-p-less-sampling`, temperature
1.0, top-p 1.0, top-k 0 and min-p 0. The smoke and wave clients set the request knobs they expose;
min-p stays at the startup preset. The production-identity and numerical oracle checks remain
greedy; the teacher-forced KL/precision checks sample nothing.

**Concurrent control:** the max profile fills the local machine, so use a second independently
reserved matching 5090/two-R9700 host for cal1 (same branch build, exact cal1 core and companion,
Engram, static residency, replay, capacity, and plain sampling). A trusted loopback forward may
bring that control's loopback port to 18078. The candidate is 18077, on loopback only; the client
uses no production endpoint. The operator supplies a private JSON control attestation with
`profile: "cal1"`, `port: 18078`, the independently approved `request_sha256`, and
`verified_matching_settings: true`. Include build/artifact identity, helper placement and launch
settings in the private attestation, with no transcripts. Use the existing approved private
`turnctl-replay/request-a.json` (rendered IDs verified live); the
launcher does not reconstruct or approve that request. If the second rig or reconstruction is
unavailable, run 4a off-hours but **do not claim release readiness**. A sequential A/B is no
substitute.

## Per-device plan and source precision — runtime review focus

The calibrated IQ core is **66,036,695,040 B**. The routed envelope over cal1 is
**16,352,501,760 B**, including native replacements, for at most **82,389,196,800 B** of durable
routed records (not artifact size or total allocated VRAM). Stage 2's nominal Hot usable
32.466 GB minus its old 15.924 GB core ownership minus the S-fill delta leaves only 0.190 GB,
before new reservations. Hot-only extras are no longer the decomp policy.

| Device | Fund before admitting mirrors |
|---|---|
| 5090 | Dense/Engram controls, DSpark, lane/KV state at 16 × 262,144 max context with 2,970,000 pooled tokens (46,407 pages / 2,970,048 rounded tokens), mailboxes, workspace, padded 224/320 router and aligned address/mask tables, device reserve. From the remaining routed budget, fund exact source MXFP4 bytes first, then the ranked IQ primary band. |
| Hot R9700 | Use the post-registration aligned bank budget less its helper reserve and 512 MiB contiguous-bank margin. Hold out the explicit mirror floor (default **0 B** for max), then fund Hot durables. Fill spare bank bytes with useful static IQ mirrors only after durable assignment. |
| Cold R9700 | Use its independently measured aligned budget after the same margin. Fund the colder IQ band before static IQ mirrors; no host tail. Account for the slower Cold link in ranked placement. |

For example, **if** both helpers reported 32.466 GB usable, primary routed headroom must be at
least **17.457 GB** at the ceiling, *before* any nonzero mirror floor or record-fit slack. This is
a budget threshold, not a startup measurement. The planner ranks the whole compact IQ inventory
by fitted route access, prices read/packet bandwidth and per-layer first-packet service, and prints
actual usable, durable and mirror bytes for each device. The native overlay's bytes are reserved
exactly; the IQ performance model ranks the remaining IQ routes and does not predict the native
kernel's full cost. Take the real per-device readbacks at production KV in step 3; a width or
aggregate capacity calculation alone is not an admission pass.

Native 1214 MXFP4 is E2M1 + one E8M0 scale per 32, exactly **18,800,640 B (17.93 MiB)** per
gate/up/down record. There is no requantization or Q8_0 routed-expert work. Replacing a protected
record in the low-bit layers costs **11,059,200 B** over the 7,741,440 B IQ1_M pair; at an 8,663,040 B
IQ record it costs 10,137,600 B. Ten early replacements cost ~111 MB more than their IQ forms;
charge the actual layer-specific difference for the real protected set. A protected core record
keeps its original IQ bytes on disk for cal1 but has one native durable copy when decomp is active.
Protected extra records have no IQ duplicate in the artifact. The primary groups native and IQ
assignments separately and merges once in original route order. Native records are always primary
and ineligible for helper mirrors, so neither R9700 needs a mixed-codec bank or kernel; HIP remains
homogeneous IQ per layer. No IQ2_XS interim is needed in this design, pending GPU validation.
The temporary IQ2_XS diagnostic bank quantifies same-input turn damage; it is not a license to
remove protection for a rare expert absent on that panel.

## Byte trade study — decision only, not on the critical path

Hold mandatory protection fixed. Use matched families/positions and paired reference distributions;
report `ΔKL(full || arm)`, turn target NLL/top-1, BOS peak preservation, matrix error on ablated
rows, `Δencoded B`, primary/helper peak B at production KV, distinct-read `ΔB/output token` at
C1/8/12/16, and served rate/p95. Compare slopes on both holdouts, not only work. A 0/100 leak
result alone cannot price a quality trade. Budget ~2–4 GPU h for initial paired KL/promotion study
then repeat speed/leak only for an operator-selected release candidate.

| Move | VRAM charge | Measurement and decision |
|---|---:|---|
| Retain tail usage extras | Last nested 2–5 GB of IQ records | Remove nested lowest-value discretionary extras (no protection changes). Measure KL slope at actual selected routing; route count stays six but owner/read traffic can change. |
| Promote IQ1_M early routed layers | Exact codec delta × promoted records | Measure per-layer and per-matrix paired sensitivity, first layers 0–6. Compare the best 3–5 GB of promotions against the same amount of omitted tail extras; charge hit-weighted read bytes at each concurrency before ranking. |
| Promote optional sensitive experts to source MXFP4 | 18,800,640 B minus that slot's IQ record | Rank held-out down/output sensitivity per incremental byte, use routed read frequency as an independent cost; validate a new frozen proposal on disjoint data. Pass approved extra source IDs via the step-1 `--native-keep` option; never silently trade away protected slots. |
| Shared expert Q5_K → Q8_0 | ~+0.53 GB | Reference-only A/B, same routed arms and head; score all and turn rows, BOS residual and shared-down damage. Charge unconditional shared reads each decode column. |
| Output head Q5_K → Q8_0 | ~+0.25 GB | Compare same normalized hidden vectors and full distributions, explicit stop/think/tool logits plus paired KL. Charge actual head GEMM/verification read time. Norm stays FP32. |

An equal-byte comparison alone cannot authorize a change: retain only Pareto-feasible moves at
both the device budgets and decode traffic/speed ceilings. The user chooses from that table.
No shared expert, head or per-layer codec upgrade is part of this first profile.

## Critical path and evidence

Collector already running (~3–4 h) → reviewed protected keep and full-minus confirmation → one
candidate-native imatrix → CPU pack → real per-card admission, CUDA/HIP/Engine numerics and exact
production-cal1 identity → precision/KL/speed/smoke → simultaneous leak screen → operator decision.
After the current collector, plan roughly **8–15 GPU h** plus **3–6 CPU h** in sequence for the
stated nominee range. Overlap booking/provisioning the second rig and GDB image with collection and
packing, not two GPU jobs on the same machine. If any numeric/capacity gate fails, retain cal1 and
review the receipt before a fresh booking.

CPU-only verification used the audited S-fill placeholder, the 5090-target CUDA 13.1/gfx1201 HIP
build in `ninfer-builder-dylan`, and the CUDA driver ABI stub for host tests. The placement test
covers wide ragged records distributed on all three devices, native replacements priced by their
true size, rejection without a host tail, and the cal1 prior. All six CPU launcher dry runs,
32 focused Python tests, three host CTests, and changed-line clang-tidy (27 translation units,
zero diagnostics) passed. The mixed CUDA and dense HIP oracle binaries were built but require
hardware. No GPU runs, production replay, or artifact publication
were performed. Neither real protected keep, device admission, nor a concurrent cal1 endpoint
was available for qualification.
