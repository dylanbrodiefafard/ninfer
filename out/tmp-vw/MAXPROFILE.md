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
families (6,508 rows) for this panel selection.

```bash
cd /ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-maxprofile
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
out/tmp-vw/4-max-qualify.sh --execute-reviewed --keep "$keep" "$id"
# After 4a PASS, with both independently approved private inputs:
out/tmp-vw/4-max-leak.sh --execute-reviewed --keep "$keep" \
  --request-sha256 "$approved_875_sha" --loop-panel-sha256 "$approved_loop_sha" "$id"
```

Run serially and check each verdict. Book the local 5090/Hot/Cold set exclusively for GPU stages;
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
inputs and ablation options. This tests prerequisites, not protection or hardware admission.

## Freeze and qualification order

| Step | Required evidence | Booking estimate |
|---|---|---|
| 0. Confirm + scan | Consume the completed pooled ablation and scan whole causal prefixes for additional intrinsic extremes. Seal the numeric verdict, source capture hash, 14 BOS entry identities and full per-layer peak references into the campaign input. | 15–30 min GPU. |
| 1. Freeze + collect | Require cal1 as a keep, not a blanket precision promotion. Union selector-protected additions and any unfunded stable nominations, all 52 confirmed IDs, fit/diverse extremes, and any explicitly approved `--native-keep` upgrades into the native overlay. Record each source set and the exact subset already in cal1. Fund these first; only discretionary proposal IQ extras may be trimmed by the audited 80/20 mass-per-byte rank. Reject overflow instead of dropping protection. Collect once under the final keep; seal the ordered router, `native.json` bytes, protection sets, confirmation screen and imatrix. | 1.7–2.7 GPU h. |
| 2. Pack | Verify that same seal against the actual snapshot supplied to the converter. Pack native planes losslessly and non-native extras with the pinned CPU quantizer. Validate packed row and overlay IDs and exact inherited cal1/DSpark descriptors and payloads. The IQ2_XS overlays are same-input diagnostics, not a served profile. Recheck the packed keep, overlay and mirror floor against the collection seal before each GPU qualification stage. | 3–6 CPU h; reserve ~110 GB free. |
| 3. Production admission and speed sentinel, then numerics | Start **decomp first** at 16 lanes, max context 262,144, 2,970,000 requested KV tokens (46,407 pages), 6 GiB KV RAM with 16 system prompts, 4 GiB Engram RAM, replay, adaptive DSpark, and both static helpers. Require Engine health, resolved roles, actual per-card usable/native/IQ/mirror/spare bytes and 224/320 buckets, with no tail or KV shrink. On the same settings run paired C1 short/C8 long sampler waves in decomp/cal1/cal1/decomp order, with warmups. Reject if both pairs in a cell have decode-window or whole-request throughput below 0.90×, or both have p95 SSE gap above 1.10×. The emission-window rate is a streaming estimate, not GPU kernel timing; the sentinel cannot pass the release speed gate. Then run CUDA oracles/sanitizers, both HIP dense/sparse 47/48 mailbox checks, profile retention and DSpark logprobs, cal1 production identity, and separate P5 stocked-copy/graph checks. | 15–30 min sentinel plus 1.5–2.5 h numerics. |
| 4a. Full served speed/smoke, then reference quality | Stable placement on each arm and **every pair** at ≥0.97 throughput and ≤1.03 p95 SSE gap for C1/8/12/16 short and C8 long, plus code/tool/loop smoke. Require live server nice −10 before serving any timed wave. Then require the packed BOS gate below, the protected same-input damage screen and paired Work/Decomp KL with lower family CI95 bounds beating cal1. | 3–6 GPU h. |
| 4b. Single-host leak and loop panels | Four fresh visits in decomp/cal1/cal1/decomp order; 100 paired incident seeds and nine paired S37 loop trials. After all seals exist, require decomp ≤1 incident failure, cal1 ≥3, and decomp tool finishes no more than 5 percentage points lower. Report exact paired McNemar tests; the small loop panel is diagnostic. | Budget 25 min per visit, 100 min total on one host. |

**Packed BOS release gate:** Reproduce the 14 captured BOS inputs with the packed artifact using the
native reference forward for the packed codecs, replaying only position zero of each matching
sequence. Future tokens cannot affect that position. For each of the 40 layers, take the maximum
absolute packed post-MoE residual over the same sessions, hidden lanes and channels. It must be
within **10%** of the full-model column of `residual_rows.npz` independently at every layer; no
averaging can hide a failure. `bos.json` records the two peaks, relative error and failing layer IDs.
This gate is distinct from the disjoint diverse panel's per-channel 20% massive-value and local
IQ2_XS damage checks. On that disjoint panel retain the 0.25-nat packed-vs-native-same-keep mean NLL
limit per observed turn-control family; this comparison alone does not prove improvement over cal1.

**Calibration:** 983,091 real counted rows, including 601 owned turn anchors, produce 984,894
weighted rows. The fourfold turn weight applies to sums and support. Report actual and weighted
support separately, including EOS after visible output vs EOS after tools, think close, DSML start
and final-answer start. The per-layer 128 padded observations used for shrinkage are not evidence.
The imatrix changes extras, not retained cal1 IQ bytes. A changed keep changes winning routes,
normalization and downstream states, so the archived code imatrix or a different freeze cannot be
reused. Independent sessions with no release score are skipped, but scored sessions replay their
whole causal prefixes.

**Production identity scope:** Compare incumbent `2502f9a8b` plus cal1 DSpark against this build
explicitly selecting cal1, full and replay, greedy fixed K4. Capture the exact live 7,680-byte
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
| 1 | decomp | 1–50 | 0, 2, 4, 6, 8 | 25 min |
| 2 | cal1 | 1–50 | 0, 2, 4, 6, 8 | 25 min |
| 3 | cal1 | 51–100 | 1, 3, 5, 7 | 25 min |
| 4 | decomp | 51–100 | 1, 3, 5, 7 | 25 min |

The budget allows about 3–5 min for startup/teardown, 7–12 min for incident prefill, warmup and
decode (about 2,000 output tokens/request at ~400 aggregate tok/s plus low-width tails), and
4–9 min for serial loop trials. Actual runtime depends on startup, cache warmth and runaways.
The hard cap is 75 min per block and 300 min for the attempt, including queue wait (three times
budget). Startup has a separate 10 min health limit, incident SSE a 180 s socket idle timeout;
the 20 min stall watchdog requires completed requests/trials or a server lifecycle milestone,
not a live server or incoming SSE. A block seals atomically only after its server exits and all
its trials are accounted for. On interruption, rerun with the same inputs, ID and the next
`--attempt`: earlier seals are reused, only the unfinished block is lost. Input or build changes
require a new campaign; a completed statistical failure is not resampled by retrying.

**Incident panel.** Supply the independently approved private context-875 JSON (`--request`,
default `$p/turnctl-replay/request-a.json`) and digest. It must have 82 messages, nine tools and
about 50k prompt tokens. Each visit has a matched streaming capture warmup excluded from scoring;
then matched fixed waves of up to eight requests use a 6,144-token cap. The existing visible-only
post-answer deliberation detector and `length` finish are ORed once per completed request.
Report the matched 2×2 table and two-sided exact McNemar p-value; the existing count/tool criteria
are an incident screen, not a significance cutoff. Cal1 below three failures is inconclusive.
Neither zero in 100 nor a small p-value establishes a population leak rate below 1%.

**Loop panel.** Supply the three independently approved private S37 request bodies as a JSON
array (`--loop-panel`, default `$p/turnctl-replay/loop-panel.json`) and its digest. Each record
contains `fixture` (0 = loopa, 1 = loopb, 2 = loopc), `prompt_tokens`
(the verified 1214 count) and `request` (the original xhigh chat body). The launcher does not
reconstruct them. In that fixture order, trial indices 0–2 use original seeds 2026121605,
2026121602 and 2026121603; indices 3–5 use 2026121901 and 6–8 use 2026121902. Keep the original
65,536-token cap and 320 s original/115 s added-seed deadlines. The S37 detector flags 20
consecutive normalized lines or 10 matching normalized paragraphs in either channel, or a
confirmed cap hit. Partial streams with evidence count as loops; otherwise deadline streams
are censored and excluded from McNemar pairs, not treated as clean. Transport errors or missing
trials block the seal. Compare live decomp against live cal1; show historical cal1 **0/9** and
1017 **2/9** descriptively (not paired with the live runs, and the historical max context was
larger). Review any new loop; nine cases do not justify a statistical pass threshold.

Only IDs, counts, flags, log probabilities and numeric capture evidence are persisted. Request
bodies are read from the private store; generated transcript text is only used in memory, with
server logs unlinked inside the private store. Do not copy private inputs to the checkout.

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
planner does not estimate native kernel service. If the live per-card plan is unfunded or slow,
retain cal1; a smaller envelope is a separately approved freeze.

Defer shared and head Q8_0, routed bits-vs-extras comparisons, helper-native dispatch, mirror
buyback, and new workload collection. Keep the current dense codecs and spend no additional
calibration pass on those alternatives. Only consider a second candidate after observing the
binding capacity, quality or decode constraint. The max-profile gates support an operator decision,
not an automatic promotion.
