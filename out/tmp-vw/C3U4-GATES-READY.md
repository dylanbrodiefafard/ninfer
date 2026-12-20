# Candidate B (03u4): GPU gate handoff

**Run order:** step 3 → 4b → 4a. The 03u4 swap has a supervised, instance-bound step-2 PASS and is derived from the sealed W0 (`max-1214-protected-03`) pack. The corrected broken-call reader is already in the launcher. No GPU was used for this handoff.

## Launch

Run from `/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-max-c2`.
Use 03u4's own attempt directories and keep both locks in this order. Do not reuse W0 or c2 stage receipts.

```bash
umask 077
id=max-1214-protected-03u4
keep=$HOME/ai/deepseek-1214-calib/private/turnctl-keeps/s-fill-protected.json
image=sha256:deda9bffb853fab9fb70f3d9d7c2cb2054b1c0b1e81dbfbec43cb315a4ab6b62
build=/build/deepseek-1214-max-c2
server=50f515b7624b66af6febc906827fb9f0c7bc7e9801ccd29096261ad7469df097

# 3: 03u4's sealed pack is published.
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= nice -n 19 \
  flock /tmp/ninfer-gpu-queue.lock flock --exclusive /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock \
  out/tmp-vw/3-max-numerics.sh --execute-reviewed --keep "$keep" --image "$image" \
    --build-dir "$build" --expected-server-sha256 "$server" "$id"

# 4b: after 03u4's step 3 PASS.
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= nice -n 19 \
  flock /tmp/ninfer-gpu-queue.lock flock --exclusive /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock \
  out/tmp-vw/4-max-leak.sh --execute-reviewed --keep "$keep" --image "$image" \
    --build-dir "$build" \
    --request-sha256 ce87807980afc8549f042b3cc5790947b345bf916549b1664852e9712515c093 \
    --loop-panel-sha256 2ac17ea7061675da3fa0ce18ea0b6e66bf9e5503cb9174a9274f8a652e82f36e "$id"

# 4a: after 4b publishes a judged PASS bound to the same step 3 receipt.
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= nice -n 19 \
  flock /tmp/ninfer-gpu-queue.lock flock --exclusive /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock \
  out/tmp-vw/4-max-qualify.sh --execute-reviewed --keep "$keep" --image "$image" \
    --build-dir "$build" "$id"
```

If step 3 passes on attempt N, add `--previous-attempt N` to both downstream commands.
4b does not publish a verdict until its private judgement covers the sealed work list. After the
judge writes `judged.json` under `$HOME/ai/deepseek-1214-calib/private/max-leak-max-1214-protected-03u4-abba`,
rerun the 4b command with the next `--attempt` (e.g. `--attempt 2` after an unjudged first attempt).
It uses the sealed captures without replaying their blocks. If 4b passes on attempt M, add
`--leak-attempt M` to 4a. A 4b FAIL or missing judgement attestation does not admit 4a.

| Stage | Booking RAM floor | Actual launcher admission minimum |
|---|---|---|
| 3 (helper-on) | 20 GB | 25 GiB available host RAM, 4 GiB cgroup headroom |
| 4b (helper-on) | 20 GB | 25 GiB available host RAM, 4 GiB cgroup headroom |
| 4a (helper-off reference) | 45 GB | 61 GiB available host RAM, 40 GiB cgroup headroom |
| Multi-context screen (helper-on) | — | 25 GiB available host RAM; watchdog stops below 20 GiB |

Use the launcher minima for go/no-go. Both locks also fence the helper-off reference.

**Artifact switch (all three stages):** `out/tmp-vw/runs/max-max-1214-protected-03u4/step2/superset.ninfer`
resolves through the campaign symlink to
`/mnt/mediapool/jared_things/local_llm/deepseek-1214-packs/max-1214-protected-03u4/step2/superset.ninfer`.
All three launchers accepted the campaign ID. The same handoff applies with its own ID and fresh
attempts for 03ab, whose W0 swap seal also verified.

## 03u4m Monday release gates

Wait for 03u4m step 3 attempt 3 to publish PASS. Use its image and build, and keep
`--release-rule beat-cal1` on every 4b invocation, including the post-judgement retry.

```bash
umask 077
id=max-1214-protected-03u4m
keep=$HOME/ai/deepseek-1214-calib/private/turnctl-keeps/s-fill-protected.json
receipt=out/tmp-vw/runs/max-$id/step3-attempt-3/verdict
# Run only after this command succeeds (published step 3 PASS).
inputs=$(python3.11 - "$receipt" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
receipt = json.loads(path.read_bytes())
if not path.samefile(path.with_name("verdict.record")) or receipt["status"] != "PASS":
    raise SystemExit("step 3 attempt 3 has not published PASS")
print(receipt["executable"]["image_id"], receipt["executable"]["build_dir"])
PY
) && read -r image build <<< "$inputs"

# First launch: omit --attempt. After judging, rerun with --attempt 2 if the first
# launch completed the captures without publishing a verdict.
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= nice -n 19 \
  flock /tmp/ninfer-gpu-queue.lock flock --exclusive /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock \
  out/tmp-vw/4-max-leak.sh --execute-reviewed --release-rule beat-cal1 --previous-attempt 3 \
    --keep "$keep" --image "$image" --build-dir "$build" \
    --request-sha256 ce87807980afc8549f042b3cc5790947b345bf916549b1664852e9712515c093 \
    --loop-panel-sha256 2ac17ea7061675da3fa0ce18ea0b6e66bf9e5503cb9174a9274f8a652e82f36e "$id"

# Use the attempt that published the judged 4b PASS (2 in this example).
M=2
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= nice -n 19 \
  flock /tmp/ninfer-gpu-queue.lock flock --exclusive /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock \
  out/tmp-vw/4-max-qualify.sh --execute-reviewed --release-rule beat-cal1 --previous-attempt 3 \
    --leak-attempt "$M" --keep "$keep" --image "$image" --build-dir "$build" "$id"
```

Judge captures in `$HOME/ai/deepseek-1214-calib/private/max-leak-max-1214-protected-03u4m-abba`.
A 4b FAIL, missing attestation, or different step 3 receipt does not admit 4a.

**Multi-context screen:** separate from steps 3/4b/4a; launcher and judging instructions are in
[`MULTICTX.md`](MULTICTX.md). The 03u4 no-device check passed the server pin, artifact and Engram
mounts, and all 12 context loads; 12 labels are present. The server help probe could not load the
CUDA driver under the no-device check (status 127); the step 3 CPU preflight separately checked
CLI options using the driver stub. `run_arm.sh` acquires both locks itself:

```bash
R=$HOME/ai/deepseek-1214-calib/private/multictx-20261219T2350Z
M=$PWD/out/tmp-vw/multictx
export PYTHONPATH=/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-turnctl:$PWD/out/tmp-vw:/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-measure/out/tmp-measure/.venv/lib/python3.11/site-packages
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  bash "$M/run_arm.sh" "$R" 03u4-decomp decomp --superset \
    /mnt/mediapool/jared_things/local_llm/deepseek-1214-packs/max-1214-protected-03u4/step2/superset.ninfer
```

## CPU rehearsal

CPU launchers inherited `SCHED_IDLE` and empty CUDA/HIP/ROCR visibility. Docker probes used
`runc`, no devices, and no network. No private transcript text or token IDs were emitted.

- **Step 3:** `--dry-run` passed with the real 03u4 step-2 predecessor and frozen inventory,
  including the supplied keep. A separate no-device probe confirmed the exact image, mounted
  build and server SHA-256 above and passed the step 3 worker preflight with `--require-gdb`.
  The live stage still has to hash and test the artifact.
- **4b:** `--dry-run` passed the offline SSE and ABBA/loop schedule checks. The approved replay
  digests and input checks also passed separately (82 messages, 9 tools, 3 loop fixtures).
  The step 3 predecessor and live binding/capture/judgement are necessarily deferred.
- **4a:** `--dry-run --allow-before-leak` passed the frozen inventory and KL input audit
  (1,469 work targets and zero decomp targets excluded). The override is dry-run only; live
  predecessor checks were not exercised.

## Release rule

`strict` remains the launcher default. The verdicts attest the rule used; a strict 4b PASS
can admit beat-cal1 4a, but a beat-cal1 4b PASS cannot admit strict 4a. The corrected broken-call
reader and mandatory judged 4b PASS still apply. Candidate 2's numeric archive still fails
4b under both rules (including tool calls 1 vs 9 under beat-cal1); its six failing first-token
layers are report-only under beat-cal1.
