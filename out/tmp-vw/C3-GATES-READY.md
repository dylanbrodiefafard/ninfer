# Candidate 3 (W0): GPU gate handoff

**Run order:** step 3 → 4b → 4a. Wait for W0's supervised step-2 PASS; the `step2/verdict`
publication and packed checks are mandatory. Both versions of 4b were CPU-rehearsed; for W0,
land the owner's corrected broken-call patch before 4b. It was verified in a scratch copy, not
applied to the qualification launcher here. No GPU was used for this handoff.

## Launch

Run from `/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-max-c2`.
Use new W0 attempt directories (the defaults); never select candidate 2's archived receipts.
The approved replay input digests below identify the unchanged panels, not a candidate-2 build or
pack. Set the two lock files in this order on every invocation:

```bash
umask 077
id=max-1214-protected-03
keep=$HOME/ai/deepseek-1214-calib/private/turnctl-keeps/s-fill-protected.json
image=sha256:deda9bffb853fab9fb70f3d9d7c2cb2054b1c0b1e81dbfbec43cb315a4ab6b62
build=/build/deepseek-1214-max-c2
server=50f515b7624b66af6febc906827fb9f0c7bc7e9801ccd29096261ad7469df097  # 218252666 stop-cause fix, linked 2026-12-19 19:09

# 3: after W0's supervised pack publication.
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= nice -n 19 \
  flock /tmp/ninfer-gpu-queue.lock flock --exclusive /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock \
  out/tmp-vw/3-max-numerics.sh --execute-reviewed --keep "$keep" --image "$image" \
    --build-dir "$build" --expected-server-sha256 "$server" "$id"

# 4b: after W0 step 3 PASS and landing the rehearsed broken-call reader.
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= nice -n 19 \
  flock /tmp/ninfer-gpu-queue.lock flock --exclusive /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock \
  out/tmp-vw/4-max-leak.sh --execute-reviewed --keep "$keep" --image "$image" \
    --build-dir "$build" \
    --request-sha256 ce87807980afc8549f042b3cc5790947b345bf916549b1664852e9712515c093 \
    --loop-panel-sha256 2ac17ea7061675da3fa0ce18ea0b6e66bf9e5503cb9174a9274f8a652e82f36e "$id"

# 4a: after 4b publishes completion against the same step 3 receipt.
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= nice -n 19 \
  flock /tmp/ninfer-gpu-queue.lock flock --exclusive /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock \
  out/tmp-vw/4-max-qualify.sh --execute-reviewed --keep "$keep" --image "$image" \
    --build-dir "$build" "$id"
```

If step 3 passes on attempt N, add `--previous-attempt N` to **both** downstream commands. If
4b completes on attempt M, add `--leak-attempt M` to 4a. A fully published incident FAIL allows
4a to run but does not qualify W0 for release.

| Stage | Booking RAM floor | Actual launcher admission minimum |
|---|---|---|
| 3 (helper-on) | 20 GB | 25 GiB available host RAM, 4 GiB cgroup headroom |
| 4b (helper-on) | 20 GB | 25 GiB available host RAM, 4 GiB cgroup headroom |
| 4a (helper-off reference) | 45 GB | 61 GiB available host RAM, 40 GiB cgroup headroom |

Use the stricter launcher minima for go/no-go. Mandatory 4a runs the reference on the primary
without offload; the two locks still fence all coordinated GPU use.

**Artifact switch (all three stages):** `out/tmp-vw/runs/max-max-1214-protected-02/step2/superset.ninfer` → `/mnt/mediapool/jared_things/local_llm/deepseek-1214-packs/max-1214-protected-03/step2/superset.ninfer`.
The launchers derive this path from `id` via the W0 campaign symlink; do not symlink the c2
superset into W0. Keep c2's artifact and receipts together when rerunning the archive rehearsal.

## CPU rehearsal

Used `local/ninfer-maxprofile-c2:gdb` with `runc`, no network or devices, GPU visibility disabled,
`nice -n 19` and no more than eight CPUs. Archived inputs were mounted read-only. No transcript
text or token IDs were emitted or copied. `rehearse_max_gates.py` takes the archive and artifact
paths explicitly; run its 4b subcommand with the turn-control reference ahead of `/repo` on
`PYTHONPATH`, and its 3 and 4a subcommands against the candidate checkout's artifact tools.

- **Step 3:** The mounted current server digest was `9c5b135e…6820`, not c2 attempt 9's
  `838c1401…6019`. Both the ELF and the image are bound on launch. The no-device runner checked
  both planner symbols, executable inventory, CLI flags, Python GDB and Compute Sanitizer.
  With c2 attempt 9, the packed inventory, calibration and BF16 publication checks passed;
  both sentinel admission readbacks reproduced exactly. The archived PASS matched its tested
  receipt and the original artifact file stamp. The rehearsal did not rehash the full 94.4 GB
  superset; live step 3 always does. Cal1 replayed **5,964** stocked-copy columns. Decomp eager
  comparisons were exact with zero sampling mismatches; the batched/verify tolerance miss was
  correctly non-blocking (B4 and B8 top-1 **0.9062**).
- **4b:** The SSE reader self-check passed; all four attempt-2 seals and completion-ID digests
  matched. The old report reproduced **3/100** decomp failures, **14/100** cal1 failures, tool
  finishes **1/9**, S37 flags **0/0** over nine trials, and **FAIL**. The hosted reader returned
  **100** rows, **0** failures, **7** tool finishes and **0** broken calls.
- **Broken-call 4b:** Replayed `multictx/max_leak-broken-call.diff` in a scratch copy. Both
  bounds on unrecorded historical tool arguments gave the same archive verdict (**FAIL**).
  There were zero visible DSML markers, with up to **1** decomp and **9** cal1 malformed calls
  attributable solely to the unrecorded arguments. The first pending reader misclassified a
  valid tool finish as a malformed delta; the owner's corrected reader passed the same valid
  tool-batch plus terminal-finish probe. No gate-policy code was changed here.
- **4a:** Bit-exact IQ decode against the NumPy plane oracle for one complete on-disk record
  from every present routed IQ projection plane in all **40** layers: **88** IQ1_M, **50**
  IQ2_XXS and **22** IQ2_XS. Also ran the real `PackedWeights.experts` full layer-bank path on a
  layer representing each codec. W0 is expected to retain this codec set; its artifact was
  not opened. The actual BOS panel reader and writer reproduced attempt 2's `bos.json` and its
  six failing layers (**14, 16, 17, 18, 19, 23**) from saved peaks; this did not rerun the model
  forward. The Work/Decomp KL input audit reproduced **1,469/0** excluded Opus targets.

### Judged 4b gate (rehearsal against the judged-leak launcher)

The judged gate publishes a 4b verdict only with complete capture and judgement coverage, and
required 4a admits only a 4b PASS that attests its judgement (work-list and judged-file
SHA-256). `rehearse_max_gates.py` rehearses that contract.

- **4b (done, 2026-12-20):** Ran in the same c2 image, with no network or devices, eight CPUs and
  `nice -n 19`. The unjudged archive report is `awaiting_judgement`. With the archive's
  automated flags as codes, both broken-call bounds still give **FAIL**
  (`{}`/`{}` and `malformed_call` **1**/**9**). The run reproduced **3/14** failures, the hosted
  100/0/7/0 counts and the corrected-reader probe. A judged fixture rebuilt from the EOT A/B
  captures used cal1 EOT codes and synthetic decomp `COMPLETE` codes, going through the real
  join, reply sidecars and judgement reader. It covered **83** work-list rows with status
  **pass**. Its attested PASS admitted 4a; the same PASS without the attestation and c2's
  archived FAIL were both refused.
  - Docker does not see the nested ZFS datasets through a `/ssdpool2nvme/local_llm` bind or the
    private directory at its own path. Mount `ninfer-dylan`, `ninfer-sandbox`, `models` and
    `~/.local` read-only at their own paths. Mount the calibration directory at
    `/h/ai/deepseek-1214-calib` with `HOME=/h`, plus a writable output directory, and pass
    `--eot` if the EOT captures move.
- **4a (pending):** Not rerun under the judged gate. It changed only in asserting that c2's 4b
  FAIL is refused, which the 4b fixture also checks; the IQ decode, BOS and KL steps are
  unchanged. Run it when the GPU is idle between metric runs, or before candidate 3's step 3.
  The measurement and attribution runs are queued until about 04:00. No disk-heavy CPU work
  runs beside a weight-streaming GPU run.

## Launcher changes

Committed as `6288c202c` on `deepseek-1214-max-c2`:

- `max_profile.py`: steps 3/4b/4a take an explicit runner image and `--build-dir`; pack storage
  comes from the published pack, not the candidate number. Step 3 pins the current mounted
  server SHA-256 and checks the worker reports exactly that image, directory and ELF. Steps 1
  and 2 retain their existing behavior. The archived c2 adapter constants remain for the
  independently owned multi-context tool; the W0 gate path does not use them.
- `max_gpu.py`: checks the launch ELF SHA before hashing/serving; exposes the existing cal1 and
  decomp P5 report checks separately from the GPU subprocess. Local script imports resolve the
  real checkout; the container worker still imports through `/repo`.
- `stage1.py`: qualification reuses both inherited exclusive lock file descriptions and passes
  them to the keeper, avoiding deadlock under the requested nested `flock`. A partial pair is
  rejected. CPU-tested with two scratch lock files. Step 1 retains its original locking path.
- `test_max_profile.py`, `test_max_leak.py`, `MAXPROFILE.md`: updated runner-selection fixtures,
  SHA mismatch regression, and c2 archived command examples. Focused tests: **98 passed**, one
  pre-existing converter fixture skipped for the missing optional environment dependency.
- `rehearse_max_gates.py` is the read-only archive driver; no `max_leak.py`, `max_screen.py`,
  `stage1_kl_weights.py` or pack-owned code was changed by this handoff.
