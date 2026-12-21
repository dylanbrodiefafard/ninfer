# DeepSeek 1214 cal1 production-readiness gate

Run from `deepseek-1214-prod` with `ninfer-builder-dual-gpu`. This gate uses only the candidate
product binaries in `/build/deepseek-1214-prod`, the native cal1 DSpark artifact in
`/models/deepseek-v4.1-flash-1214-cal1`, and the 1214 IQ4_NL Engram in
`/ai/deepseek-v4.1-flash-1214-ninfer/engram`. The [review](REVIEW.md) records the offline setup.
The served speed stages are separate in [tmp-1214s](../tmp-1214s/RUN.md), and the matched S37
quality trials are in [tmp-1214w](../tmp-1214w/RUN.md).

## Offline preparation

The R5b exact check compares the existing R5a dump executable under
`/build/deepseek-r5-pair/arms/r5a` with `gate-tools/helper_dump` under the candidate build. Both
use the same seeded synthetic driver from `211fef22f`, codec pairs, route generation, and
30% and 57% ownership settings at 1, 4, 8, 12 and 16 tokens. Neither side uses a checkpoint or
its placement for these dumps. The separate real IQ tests use cal1.

The candidate dump links against the candidate HIP archives. Relink after rebuilding the
archives; regenerate the driver build if its included headers change. Build only while the
`out/tmp-1214s/gpu_gate.py` speed gate is not running. With the candidate archives built:

```sh
set -o pipefail
git show 211fef22f:bench/ops/r9700/iq_clamped_experts_helper_bench.hip |
  docker exec -i -e CUDA_VISIBLE_DEVICES= -e HIP_VISIBLE_DEVICES= -e ROCR_VISIBLE_DEVICES= \
    -w /build/deepseek-1214-prod ninfer-builder-dual-gpu bash -euc '
    mkdir -p gate-tools
    tee gate-tools/helper_dump.hip >/dev/null
    printf "%s\n" "src = /src/out/worktrees/deepseek-1214-prod" "rocm = /opt/rocm/core-10.0" \
      "rule compile" '\''  command = $rocm/lib/llvm/bin/clang++ -D__HIP_ROCclr__=1 -I$src/include -I$src/src -O3 -DNDEBUG -std=gnu++20 --offload-arch=gfx1201 -Werror -Wall -Wextra -Wshadow -Wno-missing-field-initializers -x hip -c $in -o $out'\'' \
      "rule link" '\''  command = $rocm/lib/llvm/bin/clang++ -O3 --offload-arch=gfx1201 --hip-link --rtlib=compiler-rt -unwindlib=libgcc $in -o $out $rocm/lib/libamdhip64.so -lgcc'\'' \
      "build gate-tools/helper_dump.o: compile gate-tools/helper_dump.hip" \
      "build gate-tools/helper_dump: link gate-tools/helper_dump.o src/libninfer_hip_ops.a src/libninfer_hip_core.a" > gate-tools/build.ninja
    nice -n 19 ninja -j 4 -f gate-tools/build.ninja gate-tools/helper_dump
  '
python3.11 -I out/tmp-1214prod/gpu_gate.py --dry-run
```

Preflight clears CUDA, HIP and ROCr visibility and checks the candidate CMake tree, assets,
server CLI, dump executables, CTest inventory and availability of private loopback port 18086.
It neither acquires GPU locks nor loads a model.

## Operator only: exclusive window

Stop production through its normal operator procedure before running. This gate does not stop
or contact production. It uses the production lock order and idle check for the primary and both
helpers, retains the locks through child cleanup, and writes private logs to the printed
`out/tmp-1214prod/gpu.*/` directory. The hard deadline is 54 minutes including idle check and
cleanup.

```sh
python3.11 -I out/tmp-1214prod/gpu_gate.py --run
```

| Stage | Cap | Required evidence |
| --- | --- | --- |
| `recovery` | 2 min | Host-only cal1 scripted recovery regression, including EOS after immediate reasoning close on retry. |
| `engine` | 25 min | Five S30/R5 real Engine cases, including replay and continuation, with cal1 DSpark and the static pair. |
| `cuda` | 5 min | Synthetic and cal1 real IQ primary oracles and sparse-MQA oracle, helpers off. |
| `hip` | 8 min | Synthetic and cal1 real IQ helper oracles, then exact nonempty R5a vs candidate BF16 dumps. |
| `smoke` | 12 min | Production replay/DSpark pair settings; chat/default, named tool, and SSE; S36 reasoning replay with exact-frontier reuse, omission and conflict controls. |

Actual CTest skips fail the gate. `--skip-stages` is for stages already passed with these same
binaries and inputs; an omitted stage without that evidence does not qualify. No served speed
legs run in this gate.
