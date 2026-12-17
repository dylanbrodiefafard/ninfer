# Combined DeepSeek production qualification

The integration review is in [REVIEW.md](REVIEW.md). **Dry-run only during the merge task.** The
live gate has not run; neither this review nor the separate feature qualifications substitute for it.

## Offline preparation and preflight

Run from the `deepseek-prod-1217` worktree. The candidate is the HIP-enabled Release build in
`/build/deepseek-prod-1217` (`sm_120a`, `gfx1201`) in `ninfer-builder-dual-gpu`. The control
is the unmodified production binary in `/build/deepseek-client-log`. Both use the pinned
DSpark artifact and IQ4_NL Engram file under `/ai/deepseek-v4.1-flash-ninfer`.

The R5 exact check uses the existing R5a control fixture at
`/build/deepseek-r5-pair/arms/r5a/ninfer_iq_clamped_experts_helper_bench`. The merge does not take
R5's later dump-driver commit. Build that same dump driver against the **candidate** HIP archives,
without replacing a product binary or modifying the checkout. Repeat after rebuilding the
candidate HIP archives:

```sh
set -o pipefail
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
git show 211fef22f:bench/ops/r9700/iq_clamped_experts_helper_bench.hip |
  docker exec -i -e CUDA_VISIBLE_DEVICES= -e HIP_VISIBLE_DEVICES= -e ROCR_VISIBLE_DEVICES= \
    -w /build/deepseek-prod-1217 ninfer-builder-dual-gpu bash -euc '
    mkdir -p gate-tools
    tee gate-tools/helper_dump.hip >/dev/null
    src=/src/out/worktrees/deepseek-prod-1217
    rocm=/opt/rocm/core-10.0
    nice -n 19 "$rocm/lib/llvm/bin/clang++" -D__HIP_ROCclr__=1 -I"$src/include" -I"$src/src" \
      -O3 -DNDEBUG -std=gnu++20 --offload-arch=gfx1201 -Werror -Wall -Wextra -Wshadow \
      -Wno-missing-field-initializers -x hip -c gate-tools/helper_dump.hip -o gate-tools/helper_dump.o
    nice -n 19 "$rocm/lib/llvm/bin/clang++" -O3 --offload-arch=gfx1201 --hip-link \
      --rtlib=compiler-rt -unwindlib=libgcc gate-tools/helper_dump.o -o gate-tools/helper_dump \
      src/libninfer_hip_ops.a src/libninfer_hip_core.a "$rocm/lib/libamdhip64.so" -lgcc
  '
python3.11 -I out/tmp-merge/gpu_gate.py --dry-run
```

Dry-run checks the exact files, ELF map/dump markers, both server CLIs, all ten CTest commands,
and availability of container loopback port `18086`. It uses empty CUDA, HIP and ROCr visibility,
does not load the model or acquire GPU locks, and makes no HTTP requests.

## Operator only: one exclusive window

Stop production through its normal operator procedure before running. The gate does not stop or
contact production, change networking, or use production telemetry paths.

```sh
python3.11 -I out/tmp-merge/gpu_gate.py --run
```

After offline preflight it takes `/tmp/ninfer-gpu-queue.lock` (5090) then
`/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock` (R9700s). It requires five continuous idle
seconds on all three cards, then passes the locks into the builder. The supervisor checks host
and builder-cgroup available RAM before each device stage, with floors of 20 GiB for helper-on
and 45 GiB for helper-off. It pins the production UUIDs and helper order. Fresh servers bind only
`127.0.0.1:18086`; readiness polls `/v1/models` for the owned child's unique model ID for up to
600 seconds, retrying connection and read timeouts while it loads. Listening is not readiness.

The supervisor gives each stage its own deadline and owns cleanup through both locks. It signals
only owned children, waits for them to exit before starting another stage, and does not release
the locks while descendants remain. Ambiguous cleanup quarantines the locks for the operator.
Logs and verdicts are in a private `out/tmp-merge/gpu.*/` directory printed at startup.

| Stage | Cap | Required evidence |
| --- | ---: | --- |
| Candidate Engine | 25 min | Five S30/R5 real Engine cases with DSpark artifact and static pair; none skipped. |
| CUDA correctness | 5 min | R5 primary IQ synthetic and artifact oracles, and sparse-MQA oracle; helpers off. |
| HIP correctness | 8 min | Both R5 helper oracles and exact R5a vs merged BF16 dumps (30/57% ownership, T1/4/8/12/16). No sanitizer runs. |
| Candidate served smoke | 12 min | Verify context/default in metrics and the default on a chat omitting `max_tokens`; named tool call; S36 reasoning replay with exact-frontier reuse, omission and conflict controls; SSE content, stop and `[DONE]`. |
| A1 → B1 → B2 → A2 | 12 min each | Fresh server per leg; one counterbalanced ABBA on the production pair. |
| Compare | 1 min | All six cells complete, comparable and within the required wall-rate thresholds. |

**Estimate: about 40 minutes of GPU occupancy; hard cap 100 minutes including idle check and
cleanup.** The R5 Engine and operator logs were about 18 and 4.5 minutes, respectively, before
helper dumps; the S30 four-leg served run started each leg roughly 2.5 minutes apart with a
larger cell matrix. Allow extra startup headroom for the long-context settings.

## Served contract and decision

The smoke and both ABBA arms use the pair launcher settings from `out/tmp-prod/start-clientlog-2026-12-16.sh`
and `out/tmp-prod/start-deepseek-pair-serve.sh`: static ranked mirrors, DSpark `--adaptive-draft`,
8192 default thinking budget, 6 GiB KV RAM with 16 system entries, 4 GiB Engram RAM, replay prefill,
2,970,000 shared KV tokens, 16 lanes and the plain preset (T=1.0, top-p=1.0). The long-context
production override is `--max-context 1048576 --default-max-tokens 65536`. Only the loopback
endpoint, model ID and telemetry paths are isolated; request JSONL is enabled on both arms for
the sampler and recovery checks. No SSD tier is used.

Use `comparison.json` and each leg's `summary.json`. The six cells are the S30 code and prose
waves at C1, C4 and C12, with original budgets (2048, 768 and 512 per request), matched seeds and
`cache_write: false`. The second pair reverses cell order. Match live map and bank packing,
resolved plain sampling, paired prompt counts by seed, HTTP/Engine counts and complete telemetry.
Require at least 32 full-C decode rounds covering at least 60% of decode tokens, no recovery and
no request below 80% of budget. Paired outputs must be within 5% and within-arm wall drift must
not exceed 10%. Incomparable cells, skips, timeouts and failures do not qualify.

Score **wall completion tokens per second**, including prefill and graph preparation. Do not
compare `replay_ms` across binaries: the production control does not have S30's settled timing
overlay. Require B/A ≥ 0.97 for **both** pairs in every cell, and B/A > 1.10 for both C4 panels
in both pairs. Drift does not relax either threshold.
