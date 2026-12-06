# Merging into master

`master` holds only code that has passed every gate NInfer has. Working branches move faster:
the commit hook keeps them formatted and linted, and their authors run the fast unit tests often
(see [code-quality gates](code-quality.md)). This document is the authority for the step between
the two: what must run, and pass, on a commit before it is merged into `master`.

## Rule

Every gate below runs on the exact commit that will be merged, on the RTX 5090 host in the
`ninfer-builder` container, and every one passes. A gate that could not run is a failed gate:
the merge waits. Nothing is skipped because the change "does not touch" an area, and no gate is
weakened, disabled, or bypassed to get through; a finding is fixed on the branch and the gate is
run again.

The branch first takes the current `master` (merge `master` into the branch), so the gates run
on what `master` will become.

## Gates, in order

Cheap gates come first so a failure stops the run early.

| # | Gate | Command | Passes when |
|---|---|---|---|
| 1 | Formatters, linters, spelling, file hygiene | `pre-commit run --all-files` | every hook passes and no file is rewritten |
| 2 | Compiler warnings | `./scripts/dev-setup.sh`, then `docker exec ninfer-builder cmake --build /build` | the tree builds with tests and benchmarks on; `NINFER_WARNINGS_AS_ERRORS` is `ON` |
| 3 | clang-tidy, whole tree | `./scripts/run-clang-tidy.py` | `0 diagnostics, 0 failed runs` |
| 4 | Unit tests, all of them | `./scripts/run-unit-tests.sh` | every test passes, the tests labelled `slow` included |
| 5 | Engine tests on real artifacts | `./scripts/run-unit-tests.sh --real` | every Engine test passes with the supported artifacts bound |
| 6 | compute-sanitizer memcheck | `./scripts/run-unit-tests.sh --compute-sanitizer memcheck -L sanitizer` | every test in the sanitizer set passes with `0 errors` |
| 7 | compute-sanitizer racecheck | `./scripts/run-unit-tests.sh --compute-sanitizer racecheck -L racecheck` | every test in the racecheck set passes with `0 hazards` |
| 8 | compute-sanitizer initcheck | `./scripts/run-unit-tests.sh --compute-sanitizer initcheck -L sanitizer` | every test in the sanitizer set passes with `0 errors` |
| 9 | AddressSanitizer and UBSan | the three commands below | every test passes with no sanitizer report |

Gate 9 uses its own tree, because an instrumented build is not the warning gate:

```bash
docker exec ninfer-builder cmake -S /src -B /build-asan -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=ON -DNINFER_SANITIZE=address,undefined
docker exec ninfer-builder cmake --build /build-asan
docker exec -e ASAN_OPTIONS=protect_shadow_gap=0 ninfer-builder \
  ctest --test-dir /build-asan --output-on-failure -E '_real_test$'
```

Notes on scope:

- Gate 5 binds every supported identity's files; an Engine test that skips (exit code 77)
  because a file or variable is missing has not run. `--print-weights` shows what is bound.
  - qwen3.8-27b: `qwen3_8_27b_nvfp4.ninfer` and its DFlash2 variant
    (`NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS`), for the 27B Engine tests.
  - qwen3.8-flash-next: `qwen3.8-flash-next-f3-fp8-nvfp4-dflash.ninfer`
    (`NINFER_QWEN3_8_FLASH_NEXT_WEIGHTS`) and `ngram_table.int8.bin`
    (`NINFER_QWEN3_8_FLASH_NEXT_NGRAM_TABLE`), for `ninfer_qwen3_8_flash_next_engine_real_test`
    and every `ninfer_qwen3_8_flash_next_*_real_test` mode; the artifact alone for
    `ninfer_artifact_direct_stream_real_test`.
  - deepseek-v4.1-flash: `deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer`, the artifact with
    its DSpark companion (`NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS`), and
    `deepseek-v4.1-engram-iq4nl.bin` (`NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM`), for
    `ninfer_deepseek_v4_1_flash_engine_real_test`;
    the artifact alone for `ninfer_iq_clamped_experts_real_test`.
- The expert-helper tests are part of gate 5 too. They run in the HIP-enabled tree of the
  [dual-card development container](code-quality.md#opt-in-dual-card-development-container),
  which `run-unit-tests.sh` does not drive, so the variables above (container paths) and the
  R9700's address are passed by hand:

  ```bash
  docker exec -e NINFER_QWEN3_8_FLASH_NEXT_WEIGHTS=... \
    -e NINFER_QWEN3_8_FLASH_NEXT_NGRAM_TABLE=... \
    -e NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS=... -e NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM=... \
    -e NINFER_QWEN3_8_FLASH_NEXT_HELPER_PCI=DOMAIN:BUS:DEVICE.FUNCTION \
    -e NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI=DOMAIN:BUS:DEVICE.FUNCTION ninfer-builder-dual-gpu \
    ctest --test-dir /build/helper --output-on-failure \
      -R '_helper_.*real_test$|^ninfer_deepseek_v4_1_flash_engine_real_test$'
  ```

  That runs `ninfer_qwen3_8_flash_next_helper_real_test`, every
  `ninfer_deepseek_v4_1_flash_helper_*_real_test`, `ninfer_iq_clamped_experts_helper_real_test`
  and `ninfer_deepseek_v4_1_flash_engine_real_test` again, which with the helper variable set
  splits every Engine's routed experts with the R9700 under static residency;
  `ninfer_deepseek_v4_1_flash_helper_residency_schedule_real_test` covers adaptive residency.
- Gates 6 to 8 run the sanitizer set: the Ops the qwen3.8-27b NVFP4 DFlash2 flow dispatches and
  the RTX 5090 Ops of the other identities whose tests are registered in it, with reduced
  `--sanitizer` cases for the suites whose full sweep is too slow or too large
  ([Op development, sanitizer scope](op-development.md#64-sanitizer-scope)). The `racecheck`
  label is the part of that set that is also quick under racecheck; the GEMM-heavy linear and
  projection suites are in `sanitizer` only.
- A change to a kernel outside those sets (another target, storage profile, or non-default
  option, or a linear or projection kernel for racecheck) also runs the relevant tool on that
  kernel's own suite: `--compute-sanitizer TOOL -R '<test>'`.
- Gate 4 stops when the GPU has less than 20 GiB free; stop a resident `ninfer-serve` first.

## Cost and hazards

Measured on the RTX 5090 host:

- the unit suite (gate 4) takes about 14 minutes; the whole-tree clang-tidy run (gate 3) checks
  several hundred translation units and takes longer;
- memcheck and initcheck over the sanitizer set (gates 6 and 8) take about 8 minutes each;
- racecheck over the racecheck set (gate 7) takes about 20 minutes.

The sanitizer set exists because the full suites do not fit: under memcheck
`ninfer_speculative_round_test` did not finish in seven hours, and under racecheck
`ninfer_sampling_test` grew past 54 GB of host memory and single linear suites take 25 to 50
minutes.

Run the sanitizer gates only in the builder created by `./scripts/dev-setup.sh`, which caps the
container's memory so a runaway run is killed instead of exhausting the host, and read the
warning about `ninfer_attn_input_proj_test` in [`tests/README.md`](../../tests/README.md) before
running gate 4 unattended.

## Known initcheck report

One initcheck report is a tool artifact and does not fail gate 8. It appears in roughly one run
in three of `ninfer_speculative_round_test_sanitizer`:

```text
Uninitialized __global__ memory read of size 8 bytes
    at ninfer::ops::speculative_sampling_group_finalize_kernel
    by thread (0,0,0) in block (19,1,0)
```

The kernel's last-finishing block merges the moments every group published before its
release increment of the completion counter; the report says group 0's entry was never written.
The read is not stale: with every workspace pre-filled with a poison pattern the suite's oracle
passes in every run under plain, memcheck, and initcheck timing, it fails when group 0's store
is removed, and the last block reads back exactly the keys each group stored.

When gate 8 reports exactly this signature and nothing else, run the test again; the gate
passes on a clean run. Any other initcheck report, including a different kernel, thread, block,
or size, is a failure. Remove this section when a compute-sanitizer release stops reporting it.

## Recording the result

The merge commit, or the pull request it closes, states for each gate the command, the commit
it ran on, the host driver and toolchain, and the outcome. Summaries only: counts of tests,
diagnostics, and hazards, not logs.

## Merging

1. Merge the current `master` into the branch and resolve conflicts there.
2. Run gates 1 to 9 on that commit. Fix findings on the branch and repeat until every gate
   passes on a single commit.
3. Merge the branch into `master` with a merge commit that records the gate results, and push.
4. If `master` moved while the gates ran, start again from step 1.
