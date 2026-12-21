# DeepSeek 1214 protected max profile

**Status:** The pooled ablation confirmed the source of the massive first-token activation.
The protected candidate is not yet packed or GPU-qualified. Use the existing `decomp` execution
profile and keep serving cal1 unless every release gate passes. No command below changes production.
CPU replay of the freeze calculation without the pending diverse scan verified all 52 native
keeps, including all 31 replacements. Six launcher dry runs, 39 focused Python tests, two host-only
CTests and changed-line clang-tidy passed. Step 3 still needs the approved GDB runner.

## Approved input and first GPU step

Use the completed three-sweep selector and its independent pooled ablation. The launcher requires
that ablation's zero-exit `watchdog.json`, checks the completed summary and residual capture, and
binds the selection and all three deletion keeps to the audited Work panel. An absent or failed
watchdog receipt blocks step 0 without consuming a campaign attempt. It never reads an in-flight
capture or prints private text.

The decision is **mechanistic, not a next-token KL win**. At each of layers 20, 25 and 39, pooled
removal must cut the maximum absolute first-token residual across the captured sessions, lanes and
channels by at least half. Uniform-random removal and the sink-exposure control must each retain
that peak within 10% of full. This confirms the **cohort**, not each member's individual causal
contribution. The 2,962 scored holdout rows give full-to-minus/random/sink KL of approximately
0.0018/0.0019/0.0016 nats; those are diagnostics, not the confirmation criterion.

| Layer | Full | Cal1 | Minus 52 | Uniform random | Sink exposure |
|---:|---:|---:|---:|---:|---:|
| 20 | 39,936 | 10,304 | 2,752 | 39,936 | 39,936 |
| 25 | 139,264 | 58,880 | 2,848 | 139,264 | 139,264 |
| 39 | 235,520 | 94,208 | 5,728 | 235,520 | 238,592 |

Protect **all 52 distinct source IDs by layer in native MXFP4**: the 31 already in cal1 are
replacements, and the 21 absent from cal1 are additions whether or not the S-fill proposal has
room for them. Do not rerun individual ablations. On the first GPU booking, do only the small
native full-model diversity scan. It retains credible outliers beyond the measured deletion set,
including in-core extremes, without using the release families for scoring. The audited scan has
work/decomp delimiter and long context slices; no fitting non-Latin slice was found. After also
excluding the ablation families, release KL has 11 Work families (19,675 rows) and nine Decomp
families (6,508 rows) for this panel selection. KL also excludes Opus-authored next-token targets
using the audited v4 model sidecars. The chat_regenerated prefix rooted at
`private-session` has 1,469 such targets; Decomp has none. The audited coding
score mask already omits all 1,469. They can remain in the causal context: this is a score
exclusion, not an Opus-free corpus or calibration claim.

```bash
cd /ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-max-order
umask 077
p=$HOME/ai/deepseek-1214-calib/private
keep=$p/turnctl-keeps/s-fill-protected.json
id=max-1214-protected-01
out/tmp-vw/0-confirm.sh --execute-reviewed --keep "$keep" \
  --ablation-watchdog "$p/turnctl-confirmation.watchdog.I4T7nj8T/watchdog.json" "$id"
# Only after step0 PASS:
out/tmp-vw/1-max-collect.sh --execute-reviewed --keep "$keep" "$id"
out/tmp-vw/2-max-pack.sh --execute-reviewed --keep "$keep" "$id"
out/tmp-vw/3-max-numerics.sh --execute-reviewed --keep "$keep" --image local/ninfer-maxprofile:gdb "$id"
# Immediately after step3 PASS, with both independently approved private inputs:
out/tmp-vw/4-max-leak.sh --execute-reviewed --keep "$keep" --image local/ninfer-maxprofile:gdb \
  --request-sha256 "${approved_875_sha:?}" --loop-panel-sha256 "${approved_loop_sha:?}" "$id"
# Required before release; the selected incident screen must have completed:
out/tmp-vw/4-max-qualify.sh --execute-reviewed --keep "$keep" --image local/ninfer-maxprofile:gdb "$id"
# Optional served speed bands, with their own output directory:
# out/tmp-vw/4-max-qualify.sh --speed-only --execute-reviewed --keep "$keep" "$id"
```

Run serially and check the required verdicts. Both 4b and 4a require the published step 3 PASS;
4b does not wait for 4a. Required 4a also needs a published 4b completion against the same
selected step 3 receipt. The launchers flush `verdict.record` and its directory entry before
linking it to `verdict`. Admission requires both names to identify the same file and refuses
while publication is in progress. An interrupted or failed publication cannot authorize the
next stage. 4b publishes a verdict only once its private judgement covers the current work list
(no, partial, stale or unbound judgement leaves no verdict file), and required 4a admits only a
4b PASS whose verdict attests that judgement (work-list and judged-file SHA-256); a 4b FAIL
blocks 4a and release. Use `--leak-attempt N` to select a later 4b attempt (default 1). A live
required 4a cannot override this order; `--allow-before-leak` is accepted only with `--dry-run`.
4a verifies the step 3 superset SHA-256, server SHA-256 and image ID. It hashes the superset
once, checks the snapshot in both reference workers, and seals PASS against the step 3 receipt
and the selected 4b binding. Release requires both 4a and 4b to pass against the same
step 3 receipt. Book the local
5090/Hot/Cold set exclusively for GPU stages;
GPU workers acquire `/tmp/ninfer-gpu-queue.lock` first, then
`/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock`, and fence container removal before
unlocking. Provision the runner with Python-enabled GDB for step 3, which needs ptrace of its own
child and reads the incumbent build from a read-only mount.
The branch build lives in `/build/deepseek-1214-maxprofile` in the `ninfer-dylan-varwidth-build`
volume. Provision the approved GDB image separately, for example `docker build --pull=false -t
local/ninfer-maxprofile:gdb - < out/tmp-vw/Dockerfile.maxprofile`.

The run directory is `out/tmp-vw/runs/max-<id>/`. The sealed collection is under
`$p/max-profile-<id>/`; the leak/loop seals are under `$p/max-leak-<id>-abba/`. Stages 3 and later
support immutable attempt logs (`--attempt 2`; use `--previous-attempt 2` to select an upstream
PASS on its second attempt). Packing is CPU-only, at `nice 19`, idle I/O priority and four
quantizer threads. For a CPU-only preflight, use `--dry-run`, pass the unprotected audited
`$p/corrected-calib-1214-v4/v4-candidates/keeps/s-fill.json` as `--keep`, and omit private replay
inputs and ablation options. For a standalone required 4a dry run without campaign receipts,
pass `--allow-before-leak`. This tests prerequisites, not protection or hardware admission.

## Candidate 2: protect the four precursor records and the token embedding

`max-1214-protected-02` keeps all 207 candidate-1 native records and promotes L8/E237,
L10/E102, L10/E278 and L39/E182 from the IQ core. The channel-2455 evidence in
`out/tmp-prod/SUPER-WEIGHTS.md` distinguishes clipping (up to 31.35% at L8 and 42.70% at L39)
from grid error (including L10/E278); these are weight measurements, not activation parity.
The four promotions add 75,202,560 B of native payload and cost 38,522,880 B net of the
replaced active IQ records. The same fit drops four low-ranked discretionary IQ extras:
L10/E200, L13/E239, L17/E342 and L37/E107. The result has 211 native records, 1,698 extras
relative to cal1, 21 wide layers and 82,386,708,480 B of durable routed weights, leaving
2,488,320 B below the ceiling. The Hot mirror floor remains zero. Step 2 selects
`--source-bf16-embedding` automatically for this campaign. The entire 129,280 × 5,120 table
is copied from the source checkpoint without conversion. It replaces only `text/token_embedding`, adding 868,761,600 B of mapped pinned host
storage and no VRAM. The worker records the BF16 evidence, but only the launcher publishes
step 2 PASS. It flushes the receipt and its directory entry, checks cancellation, then links
`verdict` to the receipt. Step 3 requires both names to identify the same file and cannot admit
it while the launcher settles publication. A failed publication leaves FAIL. The receipt binds
the BF16 bytes to the frozen inputs; steps 3, 4b and 4a verify that binding. Candidate 1 keeps its
Q5_K table and plain PASS.

Reuse the completed step 0 screen only. Candidate 1 had 6,082,560 B of routed slack, so keeping
its ordered router is not affordable. The four drops had 8,198 / 5,611 / 7,201 / 6,130 counted
route hits, respectively, in candidate 1's sealed collection. They affect the native forward
that generated the imatrix; remapping archived rows would not reconstruct it. Candidate 2
requires its own GPU collection. The embedding choice is made after collection and does not
invalidate a completed candidate-2 step 1. The exact-keep and overlay seals are unchanged.

The CPU freeze is staged in this worktree, with no step 1 verdict. The following sets the launch
variables and shows how to recreate the inputs from the approved step 0 screen and verdict:

```bash
cd /ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-max-c2
umask 077
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
p=$HOME/ai/deepseek-1214-calib/private
id=max-1214-protected-02
keep=$p/turnctl-keeps/s-fill-protected.json
image=local/ninfer-maxprofile-c2:gdb
parent=../deepseek-1214-maxprofile/out/tmp-vw/runs/max-max-1214-protected-01
run=out/tmp-vw/runs/max-$id
inputs=$p/max-profile-inputs-$id
native=$inputs/native-precursors.json

# Run this block only to recreate the staged CPU inputs.
nice -n 19 mkdir -p "$run/step0" "$inputs"
nice -n 19 install -m 600 "$parent/step0/screen.json" "$parent/step0/verdict" "$run/step0/"
nice -n 19 python3.11 - "$native" <<'PY'
import json
import sys

rows = [[] for _ in range(40)]
for layer, expert in ((8, 237), (10, 102), (10, 278), (39, 182)):
    rows[layer].append(expert)
with open(sys.argv[1], "x") as stream:
    json.dump(rows, stream)
PY
nice -n 19 out/tmp-vw/1-max-collect.sh --freeze-only --keep "$keep" --native-keep "$native" "$id"
```

`--freeze-only` does not acquire a GPU lock or authorize packing. Live step 1 reproduces and
compares the staged freeze before collecting. A step 1 dry run with the step 0 PASS checks
that fit and the collector's final inputs; steps 2–4 dry runs use the frozen inventory when
present but defer unavailable predecessor evidence. For an offline 4a dry run only, pass
`--allow-before-leak`.

Run the following in order when the corresponding slot is approved. Start pack only after
candidate 2's own step 1 PASS; do not rerun a completed collection for this storage choice.
The c2 GDB image uses `Dockerfile.maxprofile` and mounts the c2 binaries from
`ninfer-dylan-varwidth-build` at `/build/deepseek-1214-max-c2`. Step 3 compares the two binaries
on the same production Q5_K artifact for bit identity, and tests the BF16 gather separately.
The other packed-artifact checks, including both live expert-profile arms, use the shared BF16
table in the c2 superset.

```bash
nice -n 19 out/tmp-vw/1-max-collect.sh --execute-reviewed --keep "$keep" --native-keep "$native" "$id"
nice -n 19 out/tmp-vw/2-max-pack.sh --execute-reviewed --keep "$keep" "$id"
build=/build/deepseek-1214-max-c2
nice -n 19 out/tmp-vw/3-max-numerics.sh --execute-reviewed --keep "$keep" --image "$image" \
  --build-dir "$build" "$id"
nice -n 19 out/tmp-vw/4-max-leak.sh --execute-reviewed --keep "$keep" --image "$image" \
  --build-dir "$build" --previous-attempt 7 \
  --request-sha256 ce87807980afc8549f042b3cc5790947b345bf916549b1664852e9712515c093 \
  --loop-panel-sha256 2ac17ea7061675da3fa0ce18ea0b6e66bf9e5503cb9174a9274f8a652e82f36e "$id"
nice -n 19 out/tmp-vw/4-max-qualify.sh --execute-reviewed --keep "$keep" --image "$image" \
  --build-dir "$build" --previous-attempt 7 "$id"
```

If 4b completes on attempt N rather than its first attempt, add `--leak-attempt N` to 4a.
This selects the 4b receipt independently of 4a's own `--attempt`.
With `--release-rule beat-cal1`, `--precision-report-only` records the protected precision
result in `precision.json` and the verdict without blocking paired KL. The requirement for an
improvement in 4b or paired KL is unchanged. Without the flag, a precision failure blocks KL.

`--reuse-screen N` skips the BOS and precision forwards on a later 4a attempt. The donor must
have a completed `screen-receipt.json` from the same campaign and selected step 3 receipt; its
verdict need not have passed. 4a verifies both source readout hashes, records their provenance
in its verdict, and applies the new attempt's release rule to the adopted measurements. The
current 4b admission and paired KL still apply. The normal retry rule still requires the
immediately preceding attempt to have failed; an earlier screen may be valid without a later
attempt being admissible.

## Freeze and qualification order

| Step | Required evidence | Booking estimate |
|---|---|---|
| 0. Confirm + scan | Consume the completed pooled ablation and scan whole causal prefixes for additional intrinsic extremes. Seal the numeric verdict, source capture hash, 14 BOS entry identities and full per-layer peak references into the campaign input. | 15–30 min GPU. |
| 1. Freeze + collect | Require cal1 as a keep, not a blanket precision promotion. Union selector-protected additions and any unfunded stable nominations, all 52 confirmed IDs, fit/diverse extremes, and any explicitly approved `--native-keep` upgrades into the native overlay. Record each source set and the exact subset already in cal1. Fund these first; only discretionary proposal IQ extras may be trimmed by the audited 80/20 mass-per-byte rank. Reject overflow instead of dropping protection. Collect once under the final keep; seal the ordered router, `native.json` bytes, protection sets, confirmation screen and imatrix. | 1.7–2.7 GPU h. |
| 2. Pack | Verify that same seal against the actual snapshot supplied to the converter. Pack native planes losslessly and non-native extras with the pinned CPU quantizer. Validate packed row and overlay IDs and exact inherited cal1/DSpark descriptors and payloads. The IQ2_XS overlays are same-input diagnostics, not a served profile. Recheck the packed keep, overlay and mirror floor against the collection seal before each GPU qualification stage. | 3–6 CPU h; reserve ~110 GB free. |
| 3. Production admission and speed sentinel, then numerics | Start **decomp first** at 16 lanes, max context 262,144, 2,970,000 requested KV tokens (46,407 pages), 6 GiB KV RAM with 16 system prompts, 4 GiB Engram RAM, replay, adaptive DSpark, and both static helpers. Require Engine health, resolved roles, actual per-card usable/native/IQ/mirror/spare bytes and 224/320 buckets, with no tail or KV shrink. Run paired C1 short/C8 long waves in decomp/cal1/cal1/decomp order with warmups. `sentinel.jsonl` reports decomp/cal1 decode-window and whole-request throughput and p95 SSE gap. Reject a crash, failed admission or invalid comparison; the only speed threshold is both pairs below 0.5× on the same throughput metric in either cell. The emission-window rate is a streaming estimate, not GPU kernel timing. Both profiles must pass sampled code, tool schema/framing and repeated-result polling smoke outside the timed waves. CUDA oracles/sanitizers, both HIP dense/sparse 47/48 mailbox checks, profile retention and DSpark logprobs, cal1 production identity, and separate P5 stocked-copy/graph checks are blocking. The PASS receipt seals the tested superset SHA-256, server ELF SHA-256 and Docker image ID. | 15–30 min sentinel plus 1.5–2.5 h numerics. |
| 4b. Single-host incident screen | Four fresh visits in decomp/cal1/cal1/decomp order; 100 paired incident seeds and nine paired S37 loop trials. Require decomp ≤1 incident failure, cal1 ≥3, and decomp tool finishes no more than 5 percentage points lower. S37 is diagnostic and not part of the automated verdict. Neither panel supports an inferential release claim. | About 26–33 min for each of the first two visits and 21–28 min for each of the last two; allow extra time for tails. |
| 4a. Reference quality | Require the packed BOS gate below, the protected same-input damage screen and paired Work/Decomp KL with lower family CI95 bounds beating cal1. | Book separately from the optional served comparison. |
| 4a. Optional served speed (`--speed-only`) | Report per-visit placements and budgets and whether **every pair** meets ≥0.97 throughput and ≤1.03 p95 SSE gap for C1/8/12/16 short and C8 long. The speed band is not release-blocking. Require live server nice −10 before serving any timed wave. | Defer until after 4b; do not delay the incident screen to reach the speed band. |

Use the step 3 `--attribute-speed` flag only when a quick attribution is worth two additional
server starts. After sealing step 3 PASS, it runs one separate C1 short wave per arm with the
existing round stamps enabled. Probe and report failures are diagnostic only and never change
the verdict. `speed-attribution.log` shows primary-local, Hot-wait and Cold-wait p50/p90 by decode/verify
shape; the associated server logs have per-layer and per-helper busy times where valid. The
primary-local span combines MXFP4, IQ and other primary work; it does not isolate codec times.

**Packed BOS release gate:** Reproduce the 14 captured BOS inputs with the packed artifact using the
native reference forward for the packed codecs, replaying only position zero of each matching
sequence. Future tokens cannot affect that position. For each of the 40 layers, take the maximum
absolute packed post-MoE residual over the same sessions, hidden lanes and channels. It must be
within **10%** of the full-model column of `residual_rows.npz` independently at every layer; no
averaging can hide a failure. `bos.json` records the two peaks, relative error and failing layer IDs.
This gate is distinct from the disjoint diverse panel's per-channel 20% massive-value and local
IQ2_XS damage checks. On that disjoint panel retain the 0.25-nat packed-vs-native-same-keep mean NLL
limit per observed turn-control family; this comparison alone does not prove improvement over cal1.

**4a KL readouts.** `kl-{work,decomp}.json` retains the paired gate measurements, with positive
`gain_nats` (`cal1 − candidate`) favoring the candidate. A PASS verdict's `readouts` binds these
files. Separate `kl-absolute-{work,decomp}.json` diagnostics report `D_KL(full || arm)` in
nats/token (`mean_kl_nats`) for `cal1` and `candidate`. Each set mean gives equal weight to its
scored families, just like the gain; the arm and gain confidence intervals use the same
whole-family bootstrap draws. `family_mean_kl_nats` lists each arm's mean by audited family ID
after all score exclusions. `mean_top1_agreement` is the fraction of scored tokens whose argmax
matches the full model. Paired and absolute panels are published atomically. Run
`python3.11 out/tmp-vw/max_kl_readout.py <4a-attempt-dir>` from the repository root to inspect both
absolute panels, including completed panels on failure. Missing or incomplete diagnostics report
`unavailable`; neither verdict publication nor retry admission reads them.

**Measurement-only 4a (B-with-margin and W0).** The existing 03u4n and 03n temperature grids
already contain token-mean KL at temperature 1, but do not contain family-mean KL or individual
candidate top-1 agreement: their flip split is the union of cal1 and candidate disagreements.
Their paired-gain files and on-disk caches contain no reusable full-vocabulary logits.

```bash
# CPU-only plan: run for each ID; does not acquire GPU locks or write files.
for id in max-1214-protected-03u4n max-1214-protected-03n; do
  out/tmp-vw/4-max-qualify.sh --measure-only --dry-run "$id"
done
# Only in an approved idle-GPU slot. Repeat the same command to resume.
for id in max-1214-protected-03u4n max-1214-protected-03n; do
  out/tmp-vw/4-max-qualify.sh --measure-only --execute-reviewed "$id" || break
done
```

This path reads the existing sealed packs and uses the same audited score masks, full causal
prefixes and native reference arithmetic as 4a. On a cold panel the selected candidate runs with
full in the same sweep, sharing the Engram reads. Every embedding and Engram read uses a sealed
snapshot of the audited token bytes. It skips cal1, BOS, protected precision, temperature and
residual diagnostics,
and neither requires nor writes a 3/4a/4b gate verdict. Kernel tiling within a routed group can
differ from the three-stream gate; the report is not a bitwise reproduction of that run.

Private results are under `~/ai/deepseek-1214-calib/private/max-4a-measure/<id>/` as
`kl-absolute-{work,decomp}.json`, with family-weighted forward KL and its bootstrap interval,
token-weighted forward KL, and token top-1 agreement. Retry reuses completed reports and verified
FP32 logit cache files only for the same pack seal and SHA-256, source file SHA-256s, replay panel
and row set, harness revisions and working changes, and dtype. The cache key hashes the opened
checkpoint metadata, including the tokenizer, tokenizer configuration, chat template, and chat
encoding source. Replay consumes sealed metadata bytes and pinned shard descriptors; shard hashes
are reused only for unchanged file instances. Each pack needs about 13.5 GB for its two full
logit arrays; the measurement mode has not been timed on GPU.

Admission requires both GPU locks, 61 GiB host and 40 GiB cgroup RAM headroom, and five continuous
seconds of observed GPU idle. The lock-owning keeper records the launcher, keeper and worker
identities before replay starts. Launcher death triggers bounded worker-group teardown; the keeper
holds custody through teardown, with a hard cleanup cutoff and an error if group exit cannot be
verified. This trusted single-owner setup assumes the keeper is not stopped; if a stalled keeper
holds the locks, manually send `SIGKILL` to the keeper PID in the `keeper.json` identities file.

**4a diagnostics.** `temperature-grid-{work,decomp}.json` uses the existing paired head's
full-vocabulary FP32 distributions, with full held at temperature 1. For candidate and cal1
separately, it reports row count, mean forward KL in nats and the ratio of mean arm entropy to
mean full entropy at 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, and 1.10. Both arms use the
same rows at every temperature in each split. All-assistant uses the original release score rows;
top-1 flip is the subset where either arm's top token differs from full. The other splits use the
collector's audited, owned next-target anchors within the prefixes the release KL already replays:
EOT (including after visible text or tools), think-close, after-close transitions (answer, tool or
EOT), DSML start and final period. Literal delimiters and replay-only overlap are not anchors.
The `turn_control` split counts each anchor once; the named splits can overlap. Empty splits have
null metrics.

The release head runs with its exact score mask, projection shapes and metrics. For anchors absent
from that mask, the diagnostic projects only the missing rows through the same three heads, from
the same live final-layer spools and with the same loaded weights. `supplemental_head_rows` counts
these rows before multiplying by the three arms. This costs extra selected output-head work and
spool reads, not another model forward, sweep, or weight load. `residual-peaks-{work,decomp}.json`
uses those sweeps' already computed BF16 post-MoE residuals for full, candidate and cal1. It reports
absolute per-layer maxima across lanes and sessions at BOS and at the first occurrence of each
audited template delimiter kind per session; it shows the all-channel peak and channels 2455 and
529 at each delimiter. For those two channels, `non_bos` reports the linearly interpolated p99.9
and the maximum per layer over absolute values pooled across all non-BOS inputs and hidden lanes
in those causal prefixes. The diagnostic BOS panel is not the 14-entry release-gate panel. Neither
diagnostic changes a verdict or threshold.

**Calibration:** 983,091 real counted rows, including 601 owned turn anchors, produce 984,894
weighted rows. The fourfold turn weight applies to sums and support. Report actual and weighted
support separately, including EOS after visible output vs EOS after tools, think close, DSML start
and final-answer start. The per-layer 128 padded observations used for shrinkage are not evidence.
The imatrix changes extras, not retained cal1 IQ bytes. A changed keep changes winning routes,
normalization and downstream states, so the archived code imatrix or a different freeze cannot be
reused. Independent sessions with no release score are skipped, but scored sessions replay their
whole causal prefixes.

**Production identity scope:** Compare incumbent `2502f9a8b` plus cal1 DSpark against this build
in full and replay, greedy fixed K4. For the Q5_K superset, explicitly select cal1. For c2,
use the unprofiled production Q5_K artifact on both binaries to hold the embedding fixed.
Capture the exact live 7,680-byte
owner map and both 960-byte mirror maps; require both stocked placement and live DSpark verify
rounds on both requests, and byte-identical published IDs and serialized log probabilities. This
proves served identity under matching stocked maps, **not** that a particular verification packet
used a mirror on either build. The candidate-build P5 check separately exercises actual stocked
copy dispatch in joined decode; it is not cross-build verification-packet evidence. Identity-only
KV arguments may align the maps; they never change the decomp admission or speed geometry.

### 4b: single-host ABBA leak and loop gate

Both profiles use the same server binary, superset, DSpark companion, Engram, 16-lane capacity,
replay and ordered static helper pair. Use the regular DeepSeek sampler (`--no-p-less-sampling`,
temperature 1, top-p 1, top-k 0, registered min-p 0). Each visit runs one server in a fresh,
network-isolated container on the same 5090 and two R9700s. The client only connects to that
container's loopback. No tools are executed. The keeper confirms container removal before the
next visit or lock release, including on cancellation. A stop may take longer than the cap
if Docker cannot yet confirm removal.

| Block | Profile | Incident seed offsets from `875 << 24` | S37 trial indices (zero-based) | GPU budget |
|---:|---|---|---|---:|
| 1 | decomp | 1–50 | 0, 2, 4, 6, 8 | 26:25–33:25 |
| 2 | cal1 | 1–50 | 0, 2, 4, 6, 8 | 26:25–33:25 |
| 3 | cal1 | 51–100 | 1, 3, 5, 7 | 21:05–28:05 |
| 4 | decomp | 51–100 | 1, 3, 5, 7 | 21:05–28:05 |

This is a component estimate, not a demonstrated slot length: 3–5 min startup/teardown,
7–12 min incident prefill, warmup and decode (about 2,000 output tokens/request at ~400 aggregate
tok/s plus low-width tails), and the full serial loop deadlines (16:25 or 11:05), before loop
cancellation settle time. Round the high ends up to 34/29 min for budgeting. Caps are 102 min
for visits 1–2, 87 min for visits 3–4, and 378 min per supervisor attempt (three times the rounded
estimates). The attempt timer starts after launcher preflight and includes queue wait and packed
verification. Startup has a separate nominal 10 min health limit and incident SSE a 180 s socket
idle timeout. The 20 min stall watchdog tracks completed requests/trials or a changed heartbeat,
including server spawn, readiness and exit, not incoming SSE.

The input binding records the selected step 3 receipt's campaign-relative path and SHA-256;
`--previous-attempt` selects that step 3 attempt. Resuming with a different attempt is not allowed.
At launch, including a fully sealed resume, 4b hashes the superset and the mounted `apps/ninfer-serve`
and checks both against the receipt alongside the immutable Docker image ID. Each visit uses that
same image ID and checks the mounted file snapshots and ELF SHA-256 before serving and again before
sealing. Each block records the SHA-256 of the exact input binding. The completion receipt is
published only after all visits and binds the selected step 3 receipt and the input binding,
whether the incident gate passes or not. The 4b `inputs.json` binding hashes `max_profile.py`,
`max_leak.py`, `max_gpu.py`, `max_inputs.py`, `stage1.py`, `stage1_gpu.py`, `stage1_container.py`,
the source `tokenizer.json`, and the turn-control worktree's `leak_gate_1214.py` and
`post_answer_deliberation.py`. It also carries the approved request and loop-panel digests and
binds the superset/server SHA-256, image ID and Engram file stamp. 4a hashes the selected step 3
verdict and the superset/server, checks the image ID and both workers' superset snapshots, and
carries the selected 4b binding digest; it does not hash its Python workers or require diagnostic
sidecars. The diagnostic rollout precedes c2 step 3 and does not change the step 1 freeze or
collection bindings. Already published candidate-1 verdicts remain admissible; an in-progress
4b sealed prefix still requires the exact input binding it started with. The c2 step 1 launcher
runs `calibrate_1214_max.py`, not the paired-KL worker; the diagnostics attach only in `max_kl.py`.

After acquiring both GPU locks, the supervisor allows up to 120 seconds to observe five
uninterrupted seconds of idle telemetry at the existing thresholds. Busy or slow samples restart
the window; cancellation and RAM floors still apply.

Before warmup, an attempt/block settings receipt records the live
sampler/DSpark and geometry readbacks, inferred profile from the startup inventory, and actual
placement digest and usable bytes on each card. The tested server does not expose placement-budget
pins. Within an arm, 4b and optional 4a speed require matching digests when all three budgets
match; different budgets and their digests stay visible as diagnostics. A block seals only
after the owned server is still running at the shutdown check, responds to TERM with exit
status zero, and all trials are accounted for. Handled failures leave an attempt/block receipt:
phase 1 input/executable, 2 startup/settings, 3 capture, 4 pre-TERM exit, 5 shutdown, or 6 sealing;
`status` is the process return code when available. Phase 3 reports a fixed reason code and,
where available, numeric counters, never exception payloads.

On interruption, rerun with the same inputs, executable environment, ID and the next `--attempt`.
Earlier seals are reused; the report retains visit timestamps and attempt numbers so gaps and
resumed visits are visible. Changed inputs or executable environment cannot resume the sealed
prefix. A completed FAIL or inconclusive screen is not resampled by retrying.

**Incident panel.** Supply the independently approved private context-875 JSON (`--request`,
default `$p/turnctl-replay/request-a.json`) and digest. It must have 82 messages, nine tools and
about 50k prompt tokens. Each visit has a matched streaming capture warmup excluded from scoring.
It must pass the stream, usage and byte checks but need not emit visible tokens. The matched
fixed waves of up to eight scored requests use a 6,144-token cap. The existing visible-only
post-answer deliberation detector and `length` finish are ORed once per completed request.
Report the matched 2×2 table and paired risk difference (decomp minus cal1) pooled and by visit
pair. Exact McNemar p-values are conditional on independent, exchangeable discordance signs.
Fixed waves match offered load, not realized batch shapes or runtime state. ABBA balances a linear time trend,
not visit shocks or interruptions. These are not 100 independent visit replicates. The count/tool
criteria are an incident screen, not a significance or noninferiority test; cal1 below three
failures is inconclusive. The archived replay had cal1 10/94 vs 1017 0/90 for the detector alone
(9 vs 0 discordances among 88 jointly observed); that is a sizing scenario, not an assumed effect
for decomp or for the current detector-or-`length` endpoint. Zero in 100 does not establish a
population leak rate below 1%.

**Loop panel.** Supply the three independently approved private S37 request bodies as a JSON
array (`--loop-panel`, default `$p/turnctl-replay/loop-panel.json`) and its digest. Each record
contains `fixture` (0 = loopa, 1 = loopb, 2 = loopc), `prompt_tokens`
(the verified 1214 count) and `request` (the original xhigh chat body). The launcher does not
reconstruct them. In that fixture order, trial indices 0–2 use original seeds 2026121605,
2026121602 and 2026121603; indices 3–5 use 2026121901 and 6–8 use 2026121902. Keep the original
65,536-token cap and 320 s original/115 s added-seed deadlines. The S37 detector flags 20
consecutive normalized lines or 10 matching normalized paragraphs in either channel, or a
confirmed cap hit. A terminal `length` plus matching cap-sized usage counts even if `[DONE]` has
not arrived at deadline. Other partial streams count only if they contain positive repetition
evidence; otherwise they are censored, not clean. Report the common-observed denominator, paired
missingness (decomp only, cal1 only, both), and the range of scheduled paired risk differences
under all unresolved outcomes. Slower execution can hide evidence before cutoff. Transport
errors or missing trials block the seal. Compare live decomp against live cal1; show historical cal1 **0/9** and
1017 **2/9** descriptively (not paired with the live runs, and the historical max context was
larger). Review any new loop; nine cases do not justify a statistical pass threshold.

**Provisioned inputs.** Both files are mode `0600` under `$p/turnctl-replay/`. Use these pinned
SHA-256 digests, not hashes taken from an arbitrary new launch input:

| File | SHA-256 |
|---|---|
| `request-a.json` | `ce87807980afc8549f042b3cc5790947b345bf916549b1664852e9712515c093` |
| `loop-panel.json` | `2ac17ea7061675da3fa0ce18ea0b6e66bf9e5503cb9174a9274f8a652e82f36e` |

- The context-875 request is the exact `deepseek-loops/out/tmp-loops/replay-a/request-a.json`
  from the approved 1017/cal1 replay, byte-verified against its `preflight.json` (about 50k cal1
  prompt tokens). The private archive is untracked in `deepseek-loops` at `1c9cf6dd8`. The
  replay launcher is the untracked `out/tmp-prod/replay-a.py` of the main checkout at
  `53dc7895f`, SHA-256 `927caa5a0fe5ee32ef7d7744afca255db4a5cd6115bd6133751c0a37dc9a28ea`.
- The panel exports the three original `trials()` bodies from
  `deepseek-engram-fp8/out/tmp-engram/replay.py` at `395e2bb4e`, using the
  `deepseek-loop-prod/out/tmp-loopprod/progress_replay.py` adapter last changed in `3e8d0a7a3`.
  Source fixtures are `deepseek-loops/out/tmp-loops/replay/requests/loopa.json` at
  `1c9cf6dd8` and `deepseek-loop-progress/out/tmp-progress/requests/{loopb,loopc}.json`
  at `0664087f7` (untracked input files). The nine-trial schedule follows
  `out/tmp-1214w/gpu_gate.py` at `2e8fb3b6e`.
- CPU counts for the S37 bodies are **about 100k / about 120k / about 130k** in fixture order. They were
  counted independently of stream completion with the existing replay-a `count-cal1` on the
  deployed 1214 cal1 artifact and frontend (`deepseek-1214-prod` at `2502f9a8b`). Its untracked
  source is `out/tmp-prod/replay-a-count.cpp`, SHA-256
  `5fce8d527c09236e365398b965c0e24fa797be2c8f8506ff5decad518f005920`.

**4b completion diagnostic.** Each sealed visit can save `block-NN-completion-ids.json` under its
private ABBA directory, mode `0600`, with ordered published sampled IDs and the exact SSE
`finish_reason` encoded as 0 (`stop`), 1 (`length`), 2 (`tool_calls`), or null if no finish arrived.
This covers warmup, incident responses and S37 trials, including partial S37 captures at deadline.
A null ID marks ambiguous or unmapped sampled bytes. `channel_spans` entries are zero-based ID
offsets and channel codes (0 reasoning, 1 visible).

`ninfer-serve` has no return-token-IDs request option. Chat logprobs serialize token bytes and
probabilities, not IDs; `GenerationResult::generated_token_ids` reaches the server handoff but
only its count is exported. The exact Engine stop cause is not on the chat wire (`stop` also
covers stop strings; `tool_calls` reports the parsed result). Neither the chat response nor the
request log reports the final stop ID, so `stop_token_id` is null, not an inferred EOT.

For replay, unambiguous published IDs recover the captured visible text and reasoning bytes in
their original visible tokenization. Given the original prompt and 1214 template, a replay can
rebuild template framing and append EOT (ID 1) when modeling a normally closed turn. Those are
reconstructed boundaries, not evidence that those IDs were sampled; a length cutoff or partial
stream must not be treated as a completed turn. The capture cannot recover withheld think-close
or other control tokens, exact native DSML tool-call tokens (parsed tool calls are not captured),
a suppressed stop-string suffix, or discarded tokens and prompt edits from retries. Matching the
usage count does not make this an exact on-policy trace; that needs raw Engine capture. Each block
receipt is sealed before its optional sidecar is written. The 4b completion receipt records sidecar
SHA-256 values in ABBA order; null means unavailable and is not a gate failure. Neither transcript
text nor generated IDs are printed or logged. The worker reads startup output into memory before
warmup and discards server output thereafter.

## Capacity and deferred work

The routed ceiling is 82,389,196,800 B: 66,036,695,040 B calibrated IQ core plus at most
16,352,501,760 B of extras and net replacements. The 5090 first funds lane/KV/DSpark, workspace,
mailboxes and router tables, then reserves exactly 18,800,640 B per source MXFP4 record before
placing IQ. The two R9700s use independently measured bank budgets after registration and margin;
Hot also reserves the sealed mirror floor (zero by default). Native records are primary-only with
no mirrors; core IQ replacements remain on disk for cal1 only. At an illustrative 32.466 GB usable
on each helper, full ceiling needs at least 17.457 GB routed primary headroom before Hot mirror
floor and record-fit slack. That is a rejection threshold, not an admission claim. IQ placement
probabilities normalize on the whole active layer before native rows leave the IQ ranking; the
planner does not estimate native kernel service. If the live per-card plan is unfunded, retain cal1; a smaller envelope is a separately approved
freeze. Report a speed miss and proceed to the incident screen unless the step 3 sentinel rejects it.

Defer shared and head Q8_0, routed bits-vs-extras comparisons, helper-native dispatch, mirror
buyback, and new workload collection. Keep the current dense codecs and spend no additional
calibration pass on those alternatives. Only consider a second candidate after observing the
binding capacity, quality or decode constraint. The max-profile gates support an operator decision,
not an automatic promotion.
