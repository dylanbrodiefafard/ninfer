# DeepSeek 1214 GPU gate

The HIP-enabled build and offline preflight passed. No GPU inference was run for this handoff.
The gate compares the **1017 production stack (A)** in `/build/deepseek-prod-1217` with
**1214 cal1 (B)** in `/build/deepseek-1214-prod`. Each uses its own binary, DSpark artifact
and IQ4_NL Engram. B uses the calibrated inputs described in [the cal1 runbook](../tmp-1214c/RUN.md).

## Offline build and preflight

Run from `deepseek-1214-prod`. The sibling `deepseek-prod-1217` worktree supplies the production gate's
lock handoff, idle probe and descendant cleanup; `deepseek-engram-fp8` supplies the S37 replay
adapter and its existing fixture-worktree dependencies. Keep them mounted at their current
paths under `/src/out/worktrees`. No fixture contents are copied into this worktree.

```sh
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
docker exec -e CUDA_VISIBLE_DEVICES= -e HIP_VISIBLE_DEVICES= -e ROCR_VISIBLE_DEVICES= \
  ninfer-builder-dual-gpu bash -euc '
    src=/src/out/worktrees/deepseek-1214-prod
    build=/build/deepseek-1214-prod
    clang=/opt/rocm/core-10.0/lib/llvm/bin/clang++
    nice -n 19 cmake -S "$src" -B "$build" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a \
      -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_HIP_COMPILER="$clang" \
      -DNINFER_ROCM_CLANGXX="$clang" -DNINFER_ENABLE_HIP_EXPERT_HELPER=ON \
      -DBUILD_TESTING=ON -DNINFER_BUILD_BENCHMARKS=ON \
      -DFETCHCONTENT_SOURCE_DIR_NINFER_XGRAMMAR_SOURCE=/src/out/base-test/_deps/ninfer_xgrammar_source-src
    nice -n 19 cmake --build "$build" -j 4 --target \
      ninfer-serve ninfer_deepseek_v4_1_flash_engine_real_test
  '
python3.11 -I out/tmp-1214w/gpu_gate.py --dry-run
PYTHONDONTWRITEBYTECODE=1 python3.11 -m unittest discover -s out/tmp-1214w -p test_gpu_gate.py
```

Use `cmake --fresh` in the configure command if the existing build uses a different compiler
or generator. The dry-run checks the exact input files and sizes, candidate CMake cache, both
server source trees and CLIs, CTest discovery, the replay schedule and availability of the private loopback port.
It loads no model, makes no HTTP requests, acquires no GPU locks and forces empty device visibility
inside the builder.

## Operator only: one exclusive window

Stop production through its normal operator procedure first. Do not run this alongside another
GPU workload. The gate never stops production, changes networking or writes production telemetry.

```sh
python3.11 -I out/tmp-1214w/gpu_gate.py --run
# If an earlier window already passed these stages on this exact build and artifact pair:
python3.11 -I out/tmp-1214w/gpu_gate.py --run --skip-stages engine,smoke
```

Skips are logged; `loops` is skipped or repeated as a whole. The supervisor holds both
`/tmp/ninfer-gpu-queue.lock` and `/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock` across all
stages. It requires five continuous idle seconds on the primary and both helpers before handoff,
and checks for at least 20 GiB of available host/cgroup RAM before each helper-on stage. It uses
owned PIDs and private stage sessions for cleanup; locks stay held until the descendants exit.
If cleanup is ambiguous, inspect the reported container supervisor PID rather than starting
another run. Servers bind only `127.0.0.1:18087`; `/v1/models` must return the owned server's
unique model ID within 600 seconds. Listening alone is not readiness.

| Stage | Deadline | Required evidence |
| --- | ---: | --- |
| `engine` | 9 min | The real DeepSeek Engine CTest passes (not skipped) with the 1214 DSpark and Engram files on the ordered static helper pair. |
| `smoke` | 11 min | 1214 serves chat using the server's default output limit, thinking chat with published reasoning, the named tool with valid arguments, and SSE content, finish, usage and `[DONE]`. Save DSpark accepted/draft tokens and mean request decode tok/s from `/metrics.json`. |
| `loops` | 78 min | Fresh server for each arm, A then B, at most 39 min per arm including startup and cleanup. Nine single-turn requests per arm; no tools are executed. |

**Estimated GPU occupancy: roughly 25–45 minutes**, extrapolating from the prior paired Engine
case (about 3.6 minutes) and S37's original three-request arms (about 2–7 minutes per arm, before
the extra seeds). Startup, longer generations and timeouts can extend the run. Hard wall budget:
**100 minutes**, including preflight, idle check and cleanup. Unreaped processes cannot authorize
another GPU job even if the host deadline expires.

## Served settings and interpretation

Both arms and the smoke use the 1017 production launcher settings with the long-context
override: 1,048,576 context, 65,536 default output, adaptive DSpark, plain sampling, recovery and
prefix reuse on, replay prefill, 2,970,000 shared KV tokens, 16 lanes, ordered static R9700 pair,
4 GiB Engram RAM, and 6 GiB KV RAM with 16 system-prompt entries. No SSD tier. Only the endpoint,
model ID and telemetry paths are isolated. The matched S37 workload uses `xhigh`, a 65,536-token
cap and the launcher sampler, without request sampler overrides. The fixtures are `loopa`,
`loopb`, and `loopc`. Each runs at its original S37 seed and at `2026121901` and
`2026121902`. Original seeds have a 320-second client deadline; added seeds have a 115-second
deadline, identical in both arms. These deadlines can censor a stream before its output cap.

The gate prints its private `out/tmp-1214w/gpu.*/` capture path. Read captures via the builder if
needed (for example `docker exec ninfer-builder-dual-gpu python3 -m json.tool <container-path>/comparison.json`).
Use `smoke/smoke.json` for the smoke result and `comparison.json` for per-arm totals, all nine
matched outcomes, and common-pair loop incidence. Raw replay text is in `A/requests.jsonl` and
`B/requests.jsonl`; keep it private. Loop means S37 repetition evidence (20 repeated normalized
lines or 10 matching paragraphs in reasoning or content) **or** a confirmed 65,536-token `length`
finish. An interrupted final line or paragraph cannot supply the last piece of repetition evidence.
An interrupted stream with positive evidence still counts as a loop; otherwise it is censored,
not a negative. Missing and error outcomes are reported separately. A common pair needs an
observed outcome on both sides; the incidence difference is B minus A on those pairs only.
Completion-token totals and finish counts use completed replies; arm decode tok/s is weighted by
reported decode milliseconds on completed replies, not elapsed request wall time. Missing trials
or non-deadline replay errors make the gate incomplete. There is no statistical pass threshold
for this small, deliberately difficult sample.
