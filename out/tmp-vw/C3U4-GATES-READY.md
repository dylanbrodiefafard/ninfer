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
attempts for 03ab, whose W0 swap seal also verified. 03u4m still has no published pack verdict.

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

## Launcher changes

None needed. The owner's corrected broken-call path is in `max_leak.py` at `04a49940e`: it
validates actual `delta.tool_calls` argument objects, not the terminal `finish_reason` chunk.
A synthetic batch/finish probe accepted valid arguments and rejected malformed, non-object,
and non-finite arguments. That commit also makes 4b's judged PASS mandatory for live 4a.
