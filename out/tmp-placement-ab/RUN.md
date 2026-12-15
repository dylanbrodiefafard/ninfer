# DeepSeek static placement ABBA — operator runbook

This is a **future isolated GPU run**. Do not run on the production reservation, use production
requests or logs, expose a port, or recycle a production process. Use an isolated slot with the
production-equivalent RTX 5090 + hot R9700 `03:00.0` + cold R9700 `16:00.0` topology (at least
Gen4 x8/x8/x4). The test server listens only on its container's `127.0.0.1:18082`. The command is
based on the production static pair launch, without its Docker network changes. Keep the same
artifact, Engram file/tier, 3M KV capacity, KV RAM/system tier, DSpark policy and p-less T=1.0.
No flex/peer mirrors, adaptive residency, replay, SSD tier or alternate sampler. Run no other
GPU jobs. Do not copy production telemetry to this directory.

## CPU build (once per revision)

From the worktree, run the following on the host **after any other builder job finishes**.
Both configurations use `/build/deepseek-placement`; the saved binaries under `A` and `B`
come from the same source revision. The configuration is that of `/build/deepseek-merge`
with only source/build paths and the placement option changed.

```sh
docker exec ninfer-builder-dual-gpu bash -eu -c '
  s=/src/out/worktrees/deepseek-placement
  b=/build/deepseek-placement
  for arm in A B; do
    while ps -eo comm | grep -Exq "ninja|nvcc|cicc"; do sleep 10; done
    opt=OFF; if [ "$arm" = B ]; then opt=ON; fi
    cmake -S "$s" -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_CUDA_ARCHITECTURES=120a \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
      -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.0/lib/llvm/bin/clang++ \
      -DBUILD_TESTING=ON -DNINFER_BUILD_APPS=ON -DNINFER_BUILD_BENCHMARKS=ON \
      -DNINFER_ENABLE_HIP_EXPERT_HELPER=ON -DNINFER_NVCC_THREADS=1 -DNINFER_WARNINGS_AS_ERRORS=ON \
      -DFETCHCONTENT_SOURCE_DIR_NINFER_XGRAMMAR_SOURCE=/src/out/base-test/_deps/ninfer_xgrammar_source-src \
      -DNINFER_DEEPSEEK_STATIC_OWNER_MAP="$opt"
    cmake --build "$b" -j 8 --target ninfer-serve ninfer_deepseek_v4_1_flash_expert_placement_test \
      ninfer_deepseek_v4_1_flash_p5 ninfer_deepseek_v4_1_flash_dspark
    env -u NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS ctest --test-dir "$b" --output-on-failure \
      -R "^ninfer_deepseek_v4_1_flash_expert_placement_test$"
    p="$b/src/targets/deepseek_v4_1_flash"
    mkdir -p "$b/$arm"
    cp "$b/apps/ninfer-serve" "$p/ninfer_deepseek_v4_1_flash_p5" \
      "$p/ninfer_deepseek_v4_1_flash_dspark" "$b/$arm/"
  done'
```

## Four speed starts (A, B, B, A)

Define these functions in **both** host terminals:

```sh
container=ninfer-builder-dual-gpu
script=/src/out/worktrees/deepseek-placement/out/tmp-placement-ab/run_ab.py
ab() { docker exec "$container" python3 -I "$script" "$@"; }
launch() {
  flock -n /tmp/ninfer-gpu-queue.lock \
    flock -n /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock \
    docker exec "$container" python3 -I "$script" serve "$1"
}
```

Launch each command separately in terminal 1. In terminal 2, wait for the model to load
(`server.log` under the run directory or `docker exec "$container" curl -fsS
http://127.0.0.1:18082/v1/models`), then drive, stop cleanly, **wait for launch to exit**, and
summarize. If a launch cannot obtain both locks, stop the experiment, not another process.
The run names are single-use; move the whole scratch `runs/` aside before a fresh ABBA.

| Step | Terminal 1 (one server) | Terminal 2 (in order, with shutdown wait) |
|---|---|---|
| 1 | `launch a1` | `ab drive a1`; `ab stop a1`; `ab summarize a1` |
| 2 | `launch b1` | `ab drive b1`; `ab stop b1`; `ab summarize b1` |
| 3 | `launch b2` | `ab drive b2`; `ab stop b2`; `ab summarize b2` |
| 4 | `launch a2` | `ab drive a2`; `ab stop a2`; `ab summarize a2` |

The driver token-counts synthetic code and prose, warms each ~75k prefix into the system-prompt
RAM tier, then sends C1/K5, C2/K3, C3/K3, C4/K0 bursts per panel. Requests in a burst start together;
fixed per-cell seeds and budgets are identical between arms, without constraining the output
language. The production adaptive policy picks K, so a burst can shrink, downshift, or finish
early. The summary labels the observed C/K mix and reports the exact requested shape separately;
it flags a cell below 32 matching batches, below 80% matching batches, or below 80% of any
request's output budget. Do not score those cells as steady-state speed observations. Report
request-level decode rates and aggregate matched-round decode rates separately from burst HTTP
throughput. 4,096/16,384-token suffixes measure append prefill tok/s and TTFT from the same warm
prefix. The ~140k prefill and restore check that the longer context still works. Treat cache
misses, retries, missing timing or telemetry drops as inconclusive, not as arm effects.

## Two short instrumented starts (not speed evidence)

| Step | Terminal 1 | Terminal 2 |
|---|---|---|
| 5 | `launch diag-a` | `ab drive diag-a`; `ab stop diag-a`; wait; `ab summarize diag-a` |
| 6 | `launch diag-b` | `ab drive diag-b`; `ab stop diag-b`; wait; `ab summarize diag-b` |

Each repeats the same warmed shapes with a 384-token ceiling per request and enables
`NINFER_DEEPSEEK_ROUND_TIMING=0`. `pair_round_timing` pools both panels (and any tail rounds of
the same shape) by actual batch rows and physical width. The primary-local span includes both
local expert branches and their launch edges, from the last request publication to the first
acquire. The hot and cold completion waits are **ordered, exposed CUDA response acquires**, not
helper service time; do not subtract the two or infer helper slack from them. Values are lower
edges of 10 µs bins, with the explicit overflow bucket at 20 ms. Check sample counts, invalid
and overflow counts, and the existing per-bank layer reports, particularly hot HIP split48
stamp validity. The new percentiles use only CUDA stamps and do not depend on hot HIP stamp
validity. Score speed only from the four uninstrumented starts.

## Quality gates and budget

Run the existing pair P5 route-floor and DSpark greedy gates for each binary outside the server
starts, under the same two GPU locks. Set `CODE_PANEL` and `PROSE_PANEL` to **nonproduction**
container-local JSON panels of at least 12 rows with at least 1,220 token IDs per row (code and
prose respectively). P5 takes each whole panel; DSpark takes one flat token list. Keep the
artifact and both BDFs identical for both arms. No bit-identical cross-owner claim.

```sh
for arm in A B; do
  flock -n /tmp/ninfer-gpu-queue.lock \
    flock -n /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock \
    docker exec -e CODE_PANEL -e PROSE_PANEL \
      -e CUDA_VISIBLE_DEVICES=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810 \
      -e ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523 -e HIP_VISIBLE_DEVICES=0,1 \
      "$container" bash -eu -c '
        b=/build/deepseek-placement/$1
        a=/ai/deepseek-v4.1-flash-ninfer
        w=/src/out/worktrees/deepseek-placement/out/tmp-placement-ab/runs
        weights=$a/deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer
        tier=$a/deepseek-v4.1-engram-iq4nl.bin
        helpers=(--expert-helper-pci 0000:03:00.0 --expert-helper-pci 0000:16:00.0)
        for panel in CODE_PANEL PROSE_PANEL; do
          python3 -I -c '\''import json,sys; json.dump(json.load(open(sys.argv[1]))[0],sys.stdout)'\'' \
            "${!panel}" > "$w/$1-$panel-flat.json"
        done
        "$b/ninfer_deepseek_v4_1_flash_p5" --weights "$weights" --engram-tier "$tier" \
          "${helpers[@]}" --kv-capacity 3000000 --speed-rounds 0 --out "$w/$1-p5.json" \
          "$CODE_PANEL" "$PROSE_PANEL"
        "$b/ninfer_deepseek_v4_1_flash_dspark" --weights "$weights" --engram-tier "$tier" \
          "${helpers[@]}" --skip-accept --skip-speed --out "$w/$1-dspark.json" \
          "$w/$1-CODE_PANEL-flat.json" "$w/$1-PROSE_PANEL-flat.json"
      ' bash "$arm" || break
done
```

The existing DSpark parity driver sizes KV for its short fixtures (not 3M); it checks greedy
verify vs. decode *within* each arm, not the serving-speed setup. Do not run either gate on a
serving process. Confirm each gate's startup map and both helper roles in its output.

Budget approximately **60–75 minutes**: ~16–20 min for six server starts/transitions at
~2.5–3 min each, ~13–16 min for prefix warms, appends and long cases (~1.6M computed prompt
tokens at ~1.7–2.1k tok/s), ~19–23 min for 32 speed cells at ~35–43 s each, ~1–2 min for
diagnostic decode, and ~8–14 min for parity and margin. Startup, reuse and generation length
are unmeasured for this fixture; reserve the full 75 min and stop before the slot ends if the
schedule drifts. Compare matched A1/B1 and A2/B2 with reproducible decode uplift, similar tokens
per round, no material prefill or quality regression, and normal startup headroom. A failure
to fit the map is a failed experiment setup, not a fallback to the ranked arm.
