# S33 GPU qualification — pending

Start only after the production reservation is released and S32 is qualified. Use the RTX 5090
and Hot/Cold R9700s on independent paths of at least Gen4 x8/x8/x4, with the BDFs and compiled
static owner map from the placement ABBA. There is no one-helper or different-map fallback.
A setup mismatch, skip, timeout, missing cell, or telemetry drop does not pass. DeepSeek was
post-trained for 8B-active prefill using 128-token decoder SWA bounded replay (technical report,
pp. 19–20); full is the reference code's path, not the quality oracle. Full remains the default
until S33 is qualified and the user approves a change. See [REQUAL-REPORT.md](REQUAL-REPORT.md)
for what the archived capture establishes and which blocking state checks still need a pair run.

## CPU preparation (outside the GPU window)

Use the finished HIP-enabled `/build/deepseek-s33` and the pre-S33 `e77e2521e` serve binary at
`/build/deepseek-next/apps/ninfer-serve`, both built with `NINFER_DEEPSEEK_STATIC_OWNER_MAP=ON`
and the same optimized build options. Verify that provenance before the run. If a build is needed,
use the separate CPU build window with all GPUs hidden, wait for no ninja/nvcc/cicc, and build at
`nice -n 19`, `-j 4`. The GPU gate does not build or take the build lock.

From the S33 host worktree, use public CPython 3.12 sources and a local Python with NumPy and
`regex` for panel generation. Do not download model data. Reference generation needs NumPy and
PyTorch (the `.ninfer` reader imports PyTorch); it does not need `regex` when fed token IDs. The
comparator uses the existing container-visible `/ai/venv/bin/python3`. The independent reference
files below are for the diagnostic, not needed by the matched-state gate.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
# The reference already fans out routed experts across eight workers.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${CPYTHON312:?path to a local CPython 3.12 source checkout}"
: "${S33_PY:?absolute path to the Python with NumPy and regex}"
ref_py=$HOME/ai/venv/bin/python3
"$ref_py" -I -c 'import numpy, torch'
assets=$HOME/ai/deepseek-v4.1-flash-ninfer
gguf=$HOME/ai/deepseek-v4.1-flash-gsq-rco-coder-gguf
w=$PWD/out/tmp-s33/gpu
mkdir -p "$w/ref"
nice -n 19 "$S33_PY" -I out/tmp-s33/panels.py "$gguf" "$CPYTHON312" "$w/panels"
for profile in exact ref_fp8; do
  nice -n 19 "$ref_py" -I -c \
    'import os,runpy,sys; sys.path.insert(0,os.getcwd()); runpy.run_module("tools.reference.deepseek_v4_1_flash.forward",run_name="__main__")' \
    --gguf-dir "$gguf" --token-ids "$w/panels/split4146.json" --replay-prompt 4146 \
    --profile "$profile" --matmul-dtype float32 --threads 8 \
    --state-artifact "$assets/deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer" \
    --out "$w/ref/split4146.$profile.npz"
done
```

Retain the same local panel files for both arms. The state tap panels straddle a 4,096-column
encoder boundary: `split4146` has 78 + 50 tail rows, and its derived 4,145-token prefix has a live
compressor half group. Archive any previous `out/tmp-s33/gpu/requal/` before a
fresh run; the historical `gpu/run/` is not touched. From the host,
`python3 -I out/tmp-s33/gpu_run.py --dry-run` checks the builder's loopback port, input files,
executables, comparator imports, the 220-trial C16 ladder plan and CTest discovery with all GPUs
hidden and no locks taken. It does not check hardware idleness or execute any GPU gate.

## One exclusive GPU window

From the **host**, run the following single command. The host idle preflight needs no `sudo`.
Do not issue an independent `docker exec` for another stage.

```bash
python3 -I out/tmp-s33/gpu_run.py
```

The launcher takes the 5090 queue lock, then the R9700 coordination lock, via
[`locked_exec.py`](../tmp-placement-ab/locked_exec.py). A host worker inherits both locks and
samples about once per second: the 5090 must have no `nvidia-smi` compute processes and utilization
at most 5%; each R9700 must have `gpu_busy_percent` at most 5 and `mem_info_vram_used` below 1 GiB.
Idle requires consecutive complete samples spanning at least five seconds. A busy or incomplete
sample, a sample taking 0.5 seconds or longer, or a gap of more than 1.5 seconds (previous sample
start to current finish) breaks the streak. Counters are not a GPU file-descriptor audit; start
only after the production reservation is released, and never stop an existing owner.

An occupied lock or preflight expiry aborts without handing off to Docker. The launcher waits
at most 30 seconds for preflight, capped by the absolute monotonic deadline that starts at host
entry. If a driver read stalls, the worker and any outstanding NVIDIA query keep the locks until
they exit; the launcher does not wait beyond the deadline. On success the container inherits the
**locked file descriptions**, not just lock names, through `docker exec -i`. The same absolute
deadline bounds the lock handoff and Docker client wait. The container supervisor starts each
bounded stage in a private session and process group (`setsid`), retaining both locks
between stages. On interruption, failure, host disconnect, or 16 seconds before a stage's deadline, it
signals the group (up to 8 seconds for TERM, then up to 7 seconds for KILL). It does not reap the
leader before the last group signal, so the PGID cannot be reused. As a child subreaper it keeps
the reservation until the group has settled, even if the Docker client has disconnected. If a
process survives KILL, the supervisor reports failure to the host without waiting for that process,
while keeping both locks quarantined until all children exit. Do not manually unlock or start
another GPU workload.

The supervisor checks the loopback port by binding/listening before the first gate and before
each server start. Readiness connects directly to loopback and verifies the unique model ID
assigned to the launched child, not just a successful response on the port. Each served stage
shuts down its own child using a pidfd.

[`gpu_gates.sh`](gpu_gates.sh) is the exact sequence. It performs these gates in order:

1. **Transport and arithmetic.** Run the explicit CTest list and verify the complete passing-name
   set (`--no-tests=error`, no skips). This includes sparse Hot/Cold column arithmetic, transport
   and the causal Cold-submit and blocked-acquire fault cases. Run sparse-DMA memcheck and racecheck.
2. **Program and Engine.** Exercise exact Program state images, one-column checkpoint staging,
   short held suffixes, spare-lane interruption and cancellation at prefill boundaries. The replay
   tier suite checks matched generated IDs and DSpark acceptance from the VRAM/RAM/SSD frontier
   and checkpoint, confirms reuse sources, exercises DSpark after a replayed system frontier and
   checks full-mode SSD isolation. The Program test also reads back the logical pages and full
   continuation image bytewise at both positions after restoring from RAM and reopened SSD.
3. **Replay state and provenance.** At both split-tail frontiers, require the same prompt, encoder
   geometry and static owner map, with the expected full and replay DMA paths. Compare layer-20
   compressed rows, index keys and scales, layer-20 SWA, encoder SWA and Engram history bytewise;
   at the odd frontier, also compare the live compressor pending pairs. For the deeper decoder
   and DSpark rings, the Program test in gate 2 compares exact live rows after the same 128-token
   truncation with a split tail, from cold, replayed and full histories with matched encoder geometry.
   Do not compare those rows to an untruncated decoder. Report the independent codec/trajectory
   envelopes in `envelope.log` and KL(full‖replay) and top-1 for 160 aligned distributions on the
   full arm's token history (including first-position results) as diagnostics only. Input and
   path provenance remain blocking; none of those numerical thresholds is a replay veto.
4. **Uninstrumented full-path control.** Compare default full against pre-S33 default full, neither
   with request logging. At 16K measure TTFT (including acceptance and checkpoint settlement) for
   cold cache-writing prefill and the matching P−1 checkpoint rewind over five matched inputs after
   warmup. Demand the actual checkpoint reuse path and report both median paired latency ratios;
   block on a median slowdown over 5%. Checkpoint publication stays enabled. The cancellation tests
   check revocable publication; do not remove the cancellation check for the timing comparison.
5. **Served ABBA.** Use the fixed map without flex, peer mirrors or adaptive residency, 3M KV
   capacity, 6 GiB KV RAM, 4 GiB Engram RAM and production adaptive DSpark. Run full/replay/replay/full
   (reverse cell order in the second pair), enabling request-log timings on both arms. After warmup,
   measure cold 2K/16K/64K with one output token, plus C1/C8 decode; run six smoke requests, including
   DSML with an actual system-prefix hit, and 24 two-turn DSML conversations in C4 waves. Follow-ups
   keep the same tool schema, answer in text without calling it again, and must reuse the held turn
   in VRAM beyond the system prefix. Report TTFT and prefill tok/s by length, not pooled; helper
   waits and settlement overlap the forward phases. Decode rates exclude TTFT. Require at least 32
   matched C/K rounds, paired output totals within 5%, and total variation at most 0.15 over the
   full K mix at matched concurrency and the joint C/K mix across the cell. Compare round latency
   and tokens per round. An unmatched cell runs the fixed-input K0 control if time permits, but
   served decode remains inconclusive regardless of the control; report both. A repeatable decode
   slowdown over 5% fails the gate.

## Separate task-quality step (after gates 1–5)

The supervisor starts a fresh server per arm from the **same** S33 binary, running `full` then
`replay`. Only the prefill mode changes. Use the production static pair placement, adaptive DSpark,
p-less T=1.0, generation recovery, KV and Engram tiers, system-prefix entries and production
telemetry. The two jobs reuse the S35 `t10` LAD1 suite (`deepseek-loops/out/tmp-s35/ladder.yaml`
and the capture pattern from `s35.py`) and the unmodified ladder runner and statistics. Each arm
issues the same 220 items (44 per family), with the same order and per-item seeds, at C16 and
without racing. Requests override production limits with `thinking_token_budget: 4096` and
`max_tokens: 5120`. Keep natural generation; do not teacher-force this comparison.

Allow about 20 minutes per arm (the existing S35 `t10` control took 19.4 minutes; S33 rates are
unmeasured). The host-entry absolute deadline is 122 minutes: the idle check, handoff and gates
1–3 get at most 32 minutes. Gates 4–5 get at most 30 minutes, including any optional K0 control.
From the start of gate 4, gates 4–5 **plus both ladder arms and their shutdowns** get at most 90
minutes; the full ladder arm gets half of the remaining time, the replay arm the rest. Dispatch
stops before each arm's hard cutoff; no partial or timed-out run qualifies. Do not extend the
reservation. Archive `gpu/requal/` with the artifact, map and GPU/link identities.

## CPU analysis after collection

From the checkout root, with an existing Python 3.11 environment with PyYAML:

```bash
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python3 -I out/tmp-s33/ladder_ab.py report out/tmp-s33/gpu/requal
```

`ladder-comparison/S33.md` reports both macro accuracies and replay minus full with a paired 95%
CI (1,000 item bootstrap draws within families). The native ladder report contains per-family
scores. Explicit generation-recovery exhaustion counts as wrong; other request errors or fewer
than 220 matched outcomes leave qualification pending. Record the fraction of requests above 128
prompt tokens: short prompts do not distinguish the modes. A roughly ±8 pp CI only rules out large
losses; it does not establish equivalence or cover untested workloads. Report the measured interval,
state and speed results together; an interval containing zero is not an automatic pass. Do not
change the default without the user's approval.
