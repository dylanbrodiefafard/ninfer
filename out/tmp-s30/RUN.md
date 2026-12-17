# S30 pair qualification — rerun pending

Control A is `/build/deepseek-s30-control/ninfer-serve` (the S31 static DSpark policy and
served-ranked placement, with a timing-only overlay). It uses `/build/deepseek-s31`'s compile
and link settings, main object and archives. The overlay replaces only the DeepSeek Engine
adapter object to charge speculation settlement on A as on B. It does not rebuild, overwrite or
launch the production binary. Candidate B is `/build/deepseek-s30/apps/ninfer-serve` (online
DSpark picker with the same placement). Both must start with the exact expert owner-map ID
`served-ranked-mirrors` and report stocked hot/cold mirror banks. No placement, prefill or
sampler change is under test.

To recreate A, wait for any container build to finish, then run the CPU-only overlay build:

```sh
docker exec -e CUDA_VISIBLE_DEVICES= -e HIP_VISIBLE_DEVICES= -e ROCR_VISIBLE_DEVICES= \
  ninfer-builder-dual-gpu nice -n 19 python3 \
  /src/out/worktrees/deepseek-s30/out/tmp-s30/prepare_control.py
```

## Offline only while production is live

Wait for any container build to finish, then rebuild the candidate without GPU access:

```sh
docker exec -e CUDA_VISIBLE_DEVICES= -e HIP_VISIBLE_DEVICES= -e ROCR_VISIBLE_DEVICES= \
  -w /src/out/worktrees/deepseek-s30 ninfer-builder-dual-gpu \
  nice -n 19 cmake --build /build/deepseek-s30 -j 4
```

```sh
python3.11 -I out/tmp-s30/gpu_gate.py --dry-run
```

The preflight uses `docker exec -i` in `ninfer-builder-dual-gpu` with `CUDA_VISIBLE_DEVICES`,
`HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES` empty. It checks the exact local model and
Engram files, both ELF map markers and CLI options, the five Engine case registrations and
binary, and the availability of `127.0.0.1:18084` without making any HTTP requests. It does not
load weights, initialize a GPU, start a server, acquire the GPU locks or contact port 8002.

## Operator only: one reservation, hard cap 60 minutes

Do not run until the operator has released the RTX 5090 and both R9700s. This gate never stops
production, binds port 8002, edits the production launcher, changes Docker networking or uses
production telemetry paths. Archive any previous `out/tmp-s30/gpu/` first.

```sh
python3.11 -I out/tmp-s30/gpu_gate.py --run
```

The runner uses the local S31 worktree's lock handoff and S33 supervisor/serve helpers:
`../deepseek-s31/out/tmp-placement-ab/locked_exec.py` and
`../deepseek-s31/out/tmp-s33/gpu_run.py` (via `../deepseek-s31/out/tmp-s31/gpu_gate.py`). It repeats
offline preflight, takes both host GPU locks, then requires five continuous idle seconds with
a bounded 30-second preflight before passing the locks into Docker. It pins the NVIDIA UUID
and AMD IDs, the hot `0000:03:00.0` and cold `0000:16:00.0` PCI addresses, and discards inherited
`NINFER_*` experiment overrides. The served endpoint is always loopback port **18084**;
readiness requires the exact child's unique model ID. The live startup log must show the exact
map and bank packing on **both** arms before any measured work.

The outer deadline includes preflight and all stages. The supervisor stops only its own
unreaped private stage groups (TERM then KILL on timeout, failure or disconnect). Normal
server shutdown uses a pidfd for the exact `docker exec -i` session's child and waits for that
child before starting the next arm. The supervisor holds the locks through descendant cleanup;
a surviving child leaves the locks quarantined. Do not use process-name kills or signal a
production PID to release the cards.

| Stage | Hard cap | Evidence |
| --- | ---: | --- |
| Candidate Engine suite | 30 min | Pair, `ctest --parallel 1`; base, RAM/SSD tiers, prefill scheduling, DSpark logprobs and replay. Replay checks nonempty frontier hazard carry, cleared checkpoint evidence, and cancellation rollback. Every case must pass, not skip. |
| A1 → B1 → B2 → A2 | 7 min each | Fresh isolated server per leg. Code and prose each at C1/C4/C8/C12/C16; identical seeds and budgets. Second pair reverses cell order. |
| Compare | 1 min | Full-batch settled Program throughput and wall goodput, paired; no regressions or inconclusive cells. |

## Served settings and decision

The isolated command mirrors `out/tmp-prod/start-deepseek-pair-serve.sh` with the equivalent
of selecting the instrumented S31 or S30 binary, with
`DEEPSEEK_SERVE_HOST=127.0.0.1`, `DEEPSEEK_SERVE_PORT=18084`,
`DEEPSEEK_SERVE_PREFILL=replay`, `DEEPSEEK_SERVE_KV_CAPACITY=2970000`,
`DEEPSEEK_SERVE_SAMPLER=plain` (`--no-p-less-sampling`, registered DeepSeek preset T=1.0,
top-p=1.0), a unique `DEEPSEEK_SERVE_MODEL_ID` and per-leg `DEEPSEEK_SERVE_TELEMETRY`. The
scorer requires sampler ID 2 in request and round telemetry and checks the resolved plain
preset in each measured request's completion log. The gate invokes the binary directly
under the supervisor rather than running the production script's network and process checks.
Both arms use static residency, DSpark with `--adaptive-draft`, 6 GiB KV RAM, 16 system-prompt
entries, 4 GiB Engram RAM, the production recovery and output settings, and disposable benchmark
requests. The Engine suite uses its own fixtures and enables DSpark in the replay case.

Use `gpu/comparison.json` and each leg's `summary.json`. Score all executed K arms at the
requested full C by published tokens divided by total settled Program time (`settled_decode_tok_s`):
plain decode for K0, speculate plus resolve for K>0, on either binary. This excludes the
executor's publication decision and subsequent lane retention on both arms. A graph preparation
round is a real served cost and belongs in this gate's timing, even though B excludes it when
learning steady round time. Matching K across arms would remove the change under test. Keep wall
throughput and C/K histograms separately. The runner requires B's draft and settlement phase
measurements, graph-preparation counts and policy roles. Its summary reports the settled time
in graph-preparation rounds, total draft time, and probe counts. The timing-only control lacks
those fields.
A comparable
leg needs at least 32 full-C rounds that cover at least 60% of decode tokens, no recovery and no
request below 80% of its budget. Paired output counts must agree within 5%; more than 10%
within-arm throughput drift is inconclusive. For both full-C decode and wall throughput,
neither paired B/A ratio may lose beyond the larger of 5% or the within-arm drift (on the log
scale). Every cell must qualify. A timeout, skip, sampler or map mismatch, missing cell, or
inconclusive result is not authorization to deploy. The comparison lists regressions and
inconclusive cells separately, with per-cell reasons. A metric's `meets_ratio_floor` is only
a ratio check; it does not qualify an incomparable cell. Keep the cell budgets: the first gate's
inconclusive cells all had sufficient full-batch coverage, but the candidate changed timing
regimes. More tokens in the same process would not provide an independent replica.
