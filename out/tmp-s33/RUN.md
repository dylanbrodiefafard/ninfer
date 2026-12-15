# S33 GPU qualification — pending

Start only after the production reservation is released and S32 is qualified. Use the RTX 5090
and Hot/Cold R9700s on independent paths of at least Gen4 x8/x8/x4, with the BDFs and compiled
static owner map from the placement ABBA. There is no one-helper or different-map fallback.
A setup mismatch, skip, timeout, missing cell, or telemetry drop does not pass. Full remains the
default.

## CPU preparation (outside the GPU window)

Use the finished HIP-enabled `/build/deepseek-s33` and the pre-S33 `e77e2521e` serve binary at
`/build/deepseek-next/apps/ninfer-serve`, both built with `NINFER_DEEPSEEK_STATIC_OWNER_MAP=ON`
and the same optimized build options. Verify that provenance before the run. If a build is needed,
use the separate CPU build window with all GPUs hidden, wait for no ninja/nvcc/cicc, and build at
`nice -n 19`, `-j 4`. The GPU gate does not build or take the build lock.

From the S33 host worktree, use an existing public CPython 3.12 checkout and local Python with
NumPy and `regex`. Do not download model data. The comparator uses the existing container-visible
`/ai/venv/bin/python3` with NumPy; verify it before reserving the GPUs.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
: "${CPYTHON312:?path to a local CPython 3.12 source checkout}"
: "${S33_PY:?absolute path to the Python with NumPy and regex}"
docker exec -e CUDA_VISIBLE_DEVICES= -e HIP_VISIBLE_DEVICES= -e ROCR_VISIBLE_DEVICES= \
  ninfer-builder-dual-gpu /ai/venv/bin/python3 -I -c 'import numpy'
assets=$HOME/ai/deepseek-v4.1-flash-ninfer
gguf=$HOME/ai/deepseek-v4.1-flash-gsq-rco-coder-gguf
w=$PWD/out/tmp-s33/gpu
mkdir -p "$w/ref"
"$S33_PY" -I out/tmp-s33/panels.py "$gguf" "$CPYTHON312" "$w/panels"
for profile in exact ref_fp8; do
  nice -n 19 "$S33_PY" -I -c \
    'import os,runpy,sys; sys.path.insert(0,os.getcwd()); runpy.run_module("tools.reference.deepseek_v4_1_flash.forward",run_name="__main__")' \
    --gguf-dir "$gguf" --token-ids "$w/panels/split4146.json" --replay-prompt 4146 \
    --profile "$profile" --matmul-dtype float32 --threads 8 \
    --state-artifact "$assets/deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer" \
    --out "$w/ref/split4146.$profile.npz"
done
```

Retain the same local panel files for both arms. The state tap panel straddles a 4,096-column
encoder boundary (78 + 50 tail rows). Move an old `out/tmp-s33/gpu/run/` aside before a fresh run.

## One exclusive GPU window

From the **host**, run the following single command. The host idle preflight needs noninteractive
`sudo` to see other users' and containers' GPU file descriptors; authorize it before entering the
window. GPU work runs as the builder's normal user. Do not issue an independent `docker exec` for
another stage. If adapting a `docker exec` command to read a heredoc, it needs `-i` to forward stdin
(`-t` is not a substitute).

```bash
python3 -I out/tmp-s33/gpu_run.py
```

The launcher takes the 5090 queue lock, then the R9700 coordination lock, via
[`locked_exec.py`](../tmp-placement-ab/locked_exec.py). While both are held it checks the selected
5090's compute processes and utilization, each selected R9700's busy counter, and host GPU device
file descriptors (conservatively including all KFD clients). An occupied lock or device aborts;
never stop the existing owner. The container inherits the **locked file descriptions**, not just
lock names, and checks its loopback port by binding/listening before any GPU work and before each
server start. Losing the Docker client does not release the reservation. The container supervisor
is a Linux child subreaper: at 59:15, or on failure or interruption, it stops the run and signals
remaining descendants (up to 8 seconds for TERM, then up to 7 seconds for KILL). It reaps them
before allowing lock release, including children in separate process groups. If a process is stuck
in the kernel beyond KILL, the experiment has failed at the deadline; the supervisor keeps the
locks quarantined until the process exits. Do not manually unlock or start another GPU workload.

[`gpu_gates.sh`](gpu_gates.sh) is the exact sequence. It performs these gates in order:

1. **Transport and arithmetic.** Run the explicit CTest list and verify the complete passing-name
   set (`--no-tests=error`, no skips). This includes sparse Hot/Cold column arithmetic, transport
   and the causal Cold-submit and blocked-acquire fault cases. Run sparse-DMA memcheck and racecheck.
2. **Program and Engine.** Exercise exact Program state images, one-column checkpoint staging,
   short held suffixes, spare-lane interruption and cancellation at prefill boundaries. The replay
   tier suite checks matched generated IDs and DSpark acceptance from the VRAM/RAM/SSD frontier
   and checkpoint, confirms reuse sources, exercises DSpark after a replayed system frontier and
   checks full-mode SSD isolation. That suite is behavioral evidence, not bytewise tier readback.
3. **Quality and state.** Compare 160 aligned distributions on the full arm's token history, with
   per-length mean KL(full‖replay) ≤ 0.025 nats, top-1 ≥ 95%, and separate first-position results.
   The state gate reads all layer-20 compressed rows and keys, plus position-ordered tail rows from
   all decoder and DSpark rings. It checks exact full/replay global rows at identical geometry and
   ownership, and decoded rows against independent codec-aware exact/FP8 reference envelopes.
4. **Uninstrumented full-path control.** Compare default full against pre-S33 default full, neither
   with request logging. At 16K measure cold cache-writing prefill and the matching P−1 checkpoint
   rewind separately over five matched inputs after warmup. Demand the actual checkpoint reuse path
   and report both median paired latency ratios; block on a median slowdown over 5%. This is a
   performance check with checkpoint publication left enabled. The cancellation tests check
   revocable publication; do not remove the cancellation check for the timing comparison.
5. **Served ABBA.** Use the fixed map without flex, peer mirrors or adaptive residency, 3M KV
   capacity, 6 GiB KV RAM, 4 GiB Engram RAM and production adaptive DSpark. Run full/replay/replay/full
   (reverse cell order in the second pair), enabling request-log timings on both arms. After warmup,
   measure cold 2K/16K/64K with one output token, plus C1/C8 decode; run six smoke requests, including
   DSML with an actual system-prefix hit, and 24 two-turn DSML conversations in C4 waves. Report TTFT
   and prefill tok/s by length, not pooled; helper waits and settlement overlap the forward phases.
   Decode rates exclude TTFT. Require at least 32 matched C/K rounds in each comparison and check
   round latency and tokens per round. If output budgets, K mix or acceptance differ materially,
   the driver runs the fixed-input K0 control if time permits and marks served decode inconclusive
   regardless of the control; report both. A repeatable decode slowdown over 5% fails the gate.

Allow roughly 5 minutes for transport/sanitizers, 17 for Program/Engine with cold starts, 9 for
quality/state, 7 for the uninstrumented full-path control and 21 for the four served starts and
cells. These are estimates, not qualification results. The K0 control uses remaining time only.
The deadline is enforced across all stages, including shutdown. Record any unfinished gate as
pending; do not extend the same reservation past 60 minutes. Archive `gpu/run/` results with the
artifact, map and GPU/link identities.
