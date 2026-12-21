# 1214 fixed-shape round attribution

This is a diagnostic, not a throughput or quality gate. It compares 1017 prod-1217 (A) with
1214 cal1 and its native DSpark/Engram (B) on the 5090 + Hot/Cold R9700 pair. It uses the speed
gate's code prompts, seeds, sampler, static ranked mirrors, replay prefill and memory settings.
The six shapes are C1 K0/K3/K5, C4 K3 and C12 K2/K3. K2/K3/K5 use the explicit server
`--draft-tokens` option without the adaptive picker. K0 forces the same DSpark engine's plain
decode branch with `NINFER_DEEPSEEK_FIXED_K0=1`, not `--draft-tokens 0` (which means K5) or
`--spec none` (which would change the allocations and potentially the placement).

## CPU preparation and dry-run

Use the existing `ninfer-builder-dual-gpu` container and mounted worktrees. The diagnostic
servers are `/build/deepseek-1214r-A/apps/ninfer-serve` and
`/build/deepseek-1214r-B/apps/ninfer-serve`. Do not rebuild or reuse the production build
paths for these binaries. Reuse the dedicated builds if present. To recreate them from a clean
scratch directory, set `gate` to the commit introducing this file, then run from this worktree:

```sh
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
w=out/tmp-1214r
for arm in A B; do
    case "$arm" in
        A) base=1ac61b9e3 ;; # prod-1217
        B) base=8663c3c8f ;; # merged 1214 candidate and its compiled prior
    esac
    mkdir "$w/source-$arm"
    git archive "$base" | tar -x -C "$w/source-$arm"
    git show --format= "$gate" -- src/targets/deepseek_v4_1_flash |
        patch -s -p1 -d "$w/source-$arm"
    docker exec -e CUDA_VISIBLE_DEVICES= -e HIP_VISIBLE_DEVICES= -e ROCR_VISIBLE_DEVICES= \
        ninfer-builder-dual-gpu sh -ec '
        src=/src/out/worktrees/deepseek-1214-prod/out/tmp-1214r/source-$1
        build=/build/deepseek-1214r-$1
        clang=/opt/rocm/core-10.0/lib/llvm/bin/clang++
        cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
            -DCMAKE_HIP_COMPILER="$clang" -DNINFER_ROCM_CLANGXX="$clang" \
            -DNINFER_ENABLE_HIP_EXPERT_HELPER=ON -DBUILD_TESTING=OFF \
            -DNINFER_BUILD_BENCHMARKS=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
            -DFETCHCONTENT_SOURCE_DIR_NINFER_XGRAMMAR_SOURCE=/src/out/base-test/_deps/ninfer_xgrammar_source-src
        nice -n 19 cmake --build "$build" --target ninfer-serve -j 6
    ' sh "$arm"
done
python3.11 -I "$w/gpu_gate.py" --dry-run
```

Dry-run clears CUDA, HIP and ROCr visibility inside the container. It checks the idle TCP port,
release HIP binary configuration and flags, the compiled prior and attribution markers, the
exact cal1 keep identity, artifact sizes and an offline route/timing fixture. It does not
initialize a model, probe devices or acquire GPU locks. Both dedicated Release builds and
this dry-run passed with GPU visibility disabled. The DSpark policy, expert placement, round
timing and speculation-log CPU tests also passed.

## Operator-only GPU window

Stop production by its normal procedure; the gate never stops it or uses its telemetry paths.

```sh
python3.11 -I out/tmp-1214r/gpu_gate.py --run
```

The gate takes `/tmp/ninfer-gpu-queue.lock` followed by
`/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock`, requires five continuous idle seconds
on all three GPUs at host preflight, and checks at least 20 GiB of host/cgroup RAM headroom
before each server. It has a 30-minute deadline including preflight, with eight stages capped
at 200 seconds each including shutdown. A fresh server for each checkpoint/K runs the listed
C waves with per-request output budgets 1024/512/384 for C1/C4/C12. Pair order alternates by K.
The supervisor drains its own process group before releasing the locks, quarantining them if
cleanup is ambiguous. No analysis uses logs from a different window.

## Read the results

- `comparison.json` in the printed private `gpu.*/` directory compares each shape. At least 32
  rounds per checkpoint and shape must have full wave membership, unclamped extents, a full
  publication walk, no graph preparation, and valid stamps on both helpers. The reports retain
  each cell's sample count and wave issues; early finishes can leave different context mixes.
- In each stage, `rounds.jsonl` contains the selected forwards with per-layer distinct counts
  and `[packed expert, durable owner, execution side]` entries. The codes are `P/H/C/R` (see
  `placement.json` for their numeric order and source expert IDs). A different execution side
  indicates an actual mirror hit, not just an available copy. The diagnostic uses ranks read
  back by the existing timing ledger and IDs from the joined helper packets. Cumulative counts
  including warmup, ragged batches and padding must agree exactly with the route profile before
  a comparison is written. Host-tail misses are distinct mapped records and decimal MB of
  encoded demand, not measured PCIe traffic; a helper or mirror lookup is not a demand miss.
- Hot and Cold wait are the primary's sequential mailbox-acquire spans, part of device forward
  time. The report separates host draft, the device forward less those waits, the waits (GPU
  helper join), host publication settlement, and the remaining wall time. The remainder
  includes staging, host synchronization, readbacks and diagnostic overhead; it is not a direct
  measure of host helper join. K0's forward is decode, not verification. Do not add wait to
  the inclusive forward or add draft/settlement to `settled_program_ms` again.
- The expected split sums `1 - (1 - min(1, 6 * count / layer_total))^(C * (K+1))` by durable
  owner on the **observed** map. Compare it with observed durable demand, and compare the
  latter with actual execution to see mirror displacement. The uniform expectation is a
  reference on the same map, not a replay of the placement algorithm with uniform priors.
  The model assumes independent columns; generated routes need not follow it. Prior selection
  is verified separately: startup reports the exact count vector passed to placement and the
  gate checks it against 1017 served counts or the calibrated 1214 counts, respectively.

GPU timing, shape coverage and the cause of the round-time gap remain unmeasured until the
operator runs the gate.
