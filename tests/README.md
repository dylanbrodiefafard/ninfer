# Tests

The retained tests protect current `.ninfer`, numerical operator, target, runtime-transaction,
benchmark-report, and external protocol behavior. Repository verification principles are defined in
[`../AGENTS.md`](../AGENTS.md); Op contract and CUDA implementation guidance is in
[`../docs/maintainer/op-development.md`](../docs/maintainer/op-development.md).

## Organization

The selected-row `ninfer_linear_kv_projection_test` evaluates complete FP64 dots
from independently decoded original NVFP4/W8/Q4 weights, including packed rows,
capture and exact storage preservation. `ninfer_dual_rmsnorm_test` applies the
independent RMS oracle separately to both panels and both alignment routes.
`ninfer_normalized_rope_kv_append_test` evaluates the complete FP64 norm/rotation
formula and exact accepted-prefix V/cache state, including wrap, ring replacement
and graph replay. Their contract headers define the admitted domains; their
numerical criteria do not reproduce production staging casts.

`ninfer_grouped_dynamic_conv_composite_test` evaluates convolution finish,
residual addition and plain RMS normalization against complete FP64 mathematics
from represented inputs. Its per-column condition bound propagates convolution
and BF16 residual error; an additional tight oracle checks RMS directly from the
published residual. Random and cancellation fixtures cover B1,2,6,8 and W1,3,8,12,16,
plus B1/W32, signed/zero gains, eager execution, repeated graph replay, input
preservation and guards. Its `--sanitizer` case covers B6/W12.

- `artifact/` — Python container, registered layout, quantization, and resource behavior;
- `ops/` — one identifiable qualification suite per semantic Op or closely related overload group,
  using independent numerical/state-transition oracles at real supported shapes;
- `ops/linear/` — weight/activation-profile-specific public Linear conformance tests plus their
  one shared input generator, FP64 GEMM oracle, tolerance registry, and output/effects mechanics;
- `ops/linear_add/`, `ops/linear_pair/`, `ops/linear_swiglu/` — fused-Op suites split by registered
  weight/activation profile, each evaluating its complete formula rather than composing production
  Ops;
- `targets/qwen3_6/` — shared tokenizer/template, multimodal preprocessing, MRoPE, prepared-prompt,
  stop/output decoding, hybrid topology, decoder/GDN and round-state layouts/views, shifted-MTP
  alignment, Vision control, and family runtime mechanisms;
- `targets/qwen3_6_27b/` — the registered Qwen3.8-27B inventory, shared family conversion recipe
  and verifier, Vision reference diagnostics, family Program/multimodal/MTP behavior, and the
  opt-in real-Engine tests;
- `test_ninfer_artifact_reader.cpp` — C++ framing, directory, encoded-size, payload-span, and
  geometry behavior against a self-contained C++ fixture;
- `test_cache_tensor_identity.cpp` — retained-state fingerprint mutations across NVFP4, W8, and
  Q4 codes/scales/divisors, excluding output heads and inactive/proposal-only speculative weights;
- `test_request_memory.cpp` — startup-frozen request-transient capacity, stable address,
  activation alignment, rejection, and peak semantics;
- `test_openai_schema.cpp`, `test_responses_schema.cpp`, `test_response_store.cpp`,
  `test_anthropic_schema.cpp` — current protocol translation and Responses Item/state/SSE behavior;
- `targets/qwen3_6/test_tool_grammar.cpp` and `test_frontend.cpp` — declared-schema masks,
  speculative grammar transitions, orphan-closing-tag rejection across token boundaries,
  prohibition of tool envelopes inside reasoning and normal reasoning-to-call transitions,
  typed calls, and transactional publication preserving XML-valued arguments. The optional
  real-tokenizer probe compares masks with direct byte acceptance over the represented
  vocabulary at free-text and call-closing boundaries;
- `targets/qwen3_6/test_generation_recovery.cpp` — contextual duplicate detection, a
  checkpoint-prefix retry that closes the open think turn, keeps historical reasoning,
  and prefers a held ledger to the original prompt, preservation of real messages/results,
  and legitimate changed reads/results and polling;
- `targets/qwen3_6/test_recovery_executor.cpp` — executor cache policy: a resident prefix
  is prefilled in place, the longer host checkpoint wins, a failed admission restore is
  discarded and the requeued request is computed cold, and a failed recovery restore
  cold-prefills the same lane without sticking that fallback. Prefill schedule cases cover
  interruption, pacing thresholds, and steps that run beside decode rounds. The live retain, copy,
  abort, and RAM restore sequence is `targets/qwen3_6_27b/test_recovery_kv_real.cpp`. Its
  `--live-allocation all` cases inject suspension, post-DMA resume, and window-growth metadata
  failures, then check exact continuation state and next tokens/logprobs after retry. The
  `test_engine_ram_real.cpp --case capture-allocation` route verifies real DFlash K7/NVFP4
  request and peer survival, cached-source reuse, and later reclaim with RAM-only and disk-assisted
  eviction allocation failures;
- `test_typical_cycle.cpp` — suffix-square boundaries, exact repeated-passage evidence,
  non-overlapping coverage, changing/large periods, and productive-length negative controls;
- `test_serve_metrics.cpp`, `test_request_log.cpp`, and `test_http_error_handler.cpp` — Prometheus
  exposition, generation lifecycle records,
  live recovery stages and cumulative counts, preparation rejections, protocol-shaped
  payload-limit errors, and application-error preservation;
- `test_ninfer_bench_support.cpp` — product benchmark CLI, timing boundary, and schema-v14 reports;
- `test_bench_matrix.py` — schema-v14 report consumption by the Python matrix summarizer;
- `test_serve_corpus.py` — serving request-log schema compatibility at the measurement consumer;
- device/tensor/arena tests — reusable lower-component behavior; KV tests cover the core physical
  container, family runtime tests cover dimension-driven GDN storage/view mechanics, and Op tests
  cover mathematical state transitions at their own boundary.

Tests are grouped by observable risk, not by mirroring every source file or class.
`ops/op_tester.h` and `ops/op_check.h` own only reusable device/guard and comparison mechanics.
Concrete numerical criteria remain named by the semantic Op suite; there are no cross-Op tolerance
presets.

`ops/quantized_weight.h` is the common packed-weight fixture for Q4/Q5/Q6/W8 and NVFP4 Op tests. It
owns deterministic payload generation, device `Weight` views, row views, and independent logical
weight decoding.

The attention-input, LinearAdd and LinearSwiGLU suites check their NVFP4 A8 (E4M3-activation)
routes directly against their complete mathematical oracles.

`ninfer_gdn_input_proj_conv_record_test` qualifies the NVFP4 A8 projection against the
independent projection/convolution/history oracle at the chain and tree verify widths, fused and
staged. It checks exact activation encoding, zero rows, outliers, chain/tree parents, valid-prefix
tails and carried BF16 history, including every retained prefix at W4. The optional existing
`NINFER_GDN_REAL_ACTIVATIONS` input supplies represented real-model activations while the
fixture weights remain patterned test weights.

`rmsnorm_linear_swiglu` is qualified in the NVFP4 SwiGLU executable against an independent
FP64 normalization/projection/nonlinearity oracle, retaining the explicit normalized BF16
boundary. Its canonical A8 criterion is supplemented by independently encoded/decoded FP8
inputs and a per-output arithmetic bound: FP32 accumulation, BF16 gate/up materialization,
SiLU conditioning and final BF16 rounding. The oracle itself does not round private projection
intermediates. Fused/composed output equality is supplementary, including changed-input graph
replay and zero rows. GDN record cases execute the A8 C4 `[2,6]` workspace interval at its fused W6
high-water mark.

## Build and run

One command for the full C++ unit suite (GPU builder container, excluding opt-in
real-artifact Engine tests):

```bash
./scripts/run-unit-tests.sh
```

`./scripts/dev-setup.sh` starts `ninfer-builder` from this repository's Dockerfile
`build` stage when the container is not already running. Extra arguments go to CTest
(`./scripts/run-unit-tests.sh -R ninfer_sampling_test`). `--fast` skips the tests labelled
`slow` (each runs for minutes) and is the run to repeat while working. Op tests carry the
`kernel` label; the `sanitizer` and `racecheck` labels select the sets the compute-sanitizer
gates run, including the `<test>_sanitizer` registrations that run a suite's reduced
`--sanitizer` cases. `--real` includes the
opt-in Engine tests and auto-finds exact `.ninfer` filenames in `models/`, `out/`,
`/models`, the builder's models mount, and sibling folders of that mount. Override
with environment variables or `models/weights.env`. `--print-weights` shows what
`--real` would use without running tests. `--compute-sanitizer TOOL` (`memcheck`,
`racecheck`, `synccheck`, `initcheck`) runs the selected tests under compute-sanitizer; see
[code-quality gates](../docs/maintainer/code-quality.md). `--python` also runs the host pytest suite
when that interpreter can import `pytest` and `torch`. The script exits before CTest
when the GPU has less than 20 GiB free and prints the processes holding VRAM.

> **Warning: `ninfer_attn_input_proj_test` can hard-hang the host.** On the RTX 5090 development
> host it has frozen the whole machine five times (drivers 580.178.04 and 595.91.07), most
> recently inside its FP8 `AllowA8` section at T=127, with no kernel log and no recovery short
> of a reset. The cause is not established. Until it is, exclude it when running the suite
> unattended or remotely, and do not run it under compute-sanitizer:
>
> ```bash
> ./scripts/run-unit-tests.sh -E '_real_test$|^ninfer_attn_input_proj_test$'
> ```
>
> The test stays in the tree because it is the oracle for the attention input projection,
> including the NVFP4 route of the supported model.

Equivalent native commands:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure -E '_real_test$'
```

GPU tests fail if there is no usable CUDA device. CTest skip (`77`) is only for
opt-in real-artifact Engine tests when the corresponding weights env is unset.
Frontend tests that need the official HF tokenizer skip those cases when
`NINFER_OFFICIAL_TOKENIZER_DIR` (or the maintainer checkout paths) is unset;
synthetic tokenizer coverage still runs. The frontend test also compares the prompt tokens of
the Qwen3.8-Flash-Next checkpoint's frontend resources with the 27B ones when
`NINFER_FLASH_NEXT_FRONTEND_DIR` names the directory holding them.
`ninfer_gqa_attention_test --full` restores the complete Cartesian matrix; CTest uses the route-boundary unit set.

Run a focused target for a localized change:

```bash
cmake --build build --parallel --target ninfer_sampling_test
ctest --test-dir build -R ninfer_sampling_test --output-on-failure
```

Enable uniform floating-point error records when establishing or reviewing an Op criterion:

```bash
NINFER_OP_REPORT_STATS=1 \
  ctest --test-dir build -V -R '^ninfer_(rmsnorm|gqa_attention)_test$'
```

Every participating comparison emits one `OP_ERROR_STATS` record containing the stable case label,
actual error, active limit, and error-to-limit ratio. The switch changes reporting only; the same
statistics still drive the normal verdict. Passing tests remain quiet without it.

Linear tests are independently runnable by weight and activation-compute profile:

```bash
cmake --build build --parallel --target \
  ninfer_linear_q4_a16_test ninfer_linear_q5_a16_test \
  ninfer_linear_q6_a16_test ninfer_linear_w8_a16_test
ctest --test-dir build -R '^ninfer_linear_(q4|q5|q6|w8)_a16_test$' --output-on-failure
```

All Linear files use `ops/linear/linear_test_common.{h,cpp}` and the same
`ops/quantized_weight.h` fixture as the fused projection tests. The fixture produces the complete
packed GPU payload and exact-decodes the logical float rows used by the one
`cpu_linear_gemm_fp64()` reference. The reference performs naive double accumulation and never
reproduces a production route's activation quantization, staging, reduction tree, or BF16 output
rounding. Each activation compute path selects one centrally defined comparison tolerance for its
whole suite; private kernel, schedule, launcher, and T selection do not change it. Individual test
files call public `linear()` and contain no private selector, launcher, schedule, or kernel
assertions.

Run the native Python suites with the project Python environment:

```bash
python3 -m pytest \
  tests/artifact tests/targets/qwen3_6_27b \
  tests/test_bench_matrix.py tests/test_serve_corpus.py
```

`ninfer_qwen3_8_flash_next_engine_real_test` and `ninfer_qwen3_8_flash_next_program_parity_real_test`
need `NINFER_QWEN3_8_FLASH_NEXT_WEIGHTS` (`qwen3.8-flash-next-f3-fp8-nvfp4-dflash.ninfer`) and
`NINFER_QWEN3_8_FLASH_NEXT_NGRAM_TABLE` (`ngram_table.int8.bin`), and each load pins about 50 GB of
host memory (start them with at least 70 GB free). The first runs one four-lane Engine: four
concurrent greedy requests are compared with solo runs by the near-tie/logprob criterion, requests whose reservations exceed the shared QSA
pool wait and still equal their solo runs, a short prompt finishes inside a long prompt's prefill,
and decode and mid-prefill cancellation leave a later request unchanged. The second compares greedy
Engine output with the target Program's own prefill and decode on a two-super-chunk prompt.
In a HIP-enabled build, `ninfer_qwen3_8_flash_next_helper_real_test` runs the same executable's
`--helper-smoke` mode with both variables and `NINFER_QWEN3_8_FLASH_NEXT_HELPER_PCI`.
`ninfer_moe_helper_nano_test` runs the helper's expert kernel on the R9700 that
`NINFER_MISTRAL5_NANO_HELPER_PCI` names, and `ninfer_moe_helper_nano_bench` on the one of its `--pci`;
neither looks for a card itself, and both print its address.
For a mistral5-nano expert helper, `ninfer_mistral5_nano_forward_split_real_test` needs only
`NINFER_MISTRAL5_NANO_WEIGHTS` and the RTX 5090: a stand-in computes the helper's share there.
`ninfer_mistral5_nano_expert_bank_real_test` also needs the R9700 and
`NINFER_MISTRAL5_NANO_HELPER_PCI`, and compares every record of the bank with the artifact's; run
both before the first start with a new helper or artifact.
`ninfer_mistral5_nano_helper_replay_real_test` then runs the Engine with the helper, without and with
drafts, through 13 and 16 chats, prefill staging and interruption, cancellation, forks, a full KV pool,
a return from RAM and the expert floor, and holds every reported log probability to a replay without
the helper; it also compares the RTX 5090's expert table and cached records with the artifact.
`ninfer_mistral5_nano_helper_engine_mtp_real_test`, `ninfer_mistral5_nano_helper_live_tiers_mtp_real_test`
and `ninfer_mistral5_nano_helper_loops_mtp_real_test` repeat those Engine modes with it; the last cuts
forced loops in four chats at once in a KV pool without a spare page. These tests withhold device memory so that some experts are at
home in host RAM only. The limits of the comparison, and those that replace them after the first
measured run, are in `tests/targets/mistral5_nano/helper_replay_cases.h`; a run whose control is itself
off by more than 3 in one token fails as proving nothing.
`ninfer_mistral5_nano_helper_replay_one_queue_real_test` is the same run with
`CUDA_DEVICE_MAX_CONNECTIONS=1`: the RTX 5090's streams of one priority then share a hardware queue, so
a wait that was queued before the work that ends it hangs. All of these tests need about 39 GiB of available host memory: a start with the helper pins
about 17 GiB beside the KV RAM tier and is refused unless 20 GiB stay available.
`ninfer_artifact_direct_stream_real_test` needs only `NINFER_QWEN3_8_FLASH_NEXT_WEIGHTS`: it
streams every routed record of that artifact and compares each with a direct read, without a GPU.
The engine executable's `--reuse-parity` mode measures default versus independently shifted cold
routes and requires retained/restored logits to match the shifted route byte-for-byte. Its
`--ram-tiers` and `--disk-tiers` modes check fresh-lane checkpoint restore, exact-prefix and
suffix/decode behavior, source-preserving disposable turns and exact system-prefix logits.
`--live-tiers` checks funded output-window growth and cross-lane sampled continuation after both
in-place and relocated parked-credit growth. `--conversation-ram-bench` measures six transcript
identities competing for four lanes and 8192 MiB of RAM, using
`NINFER_FLASH_NEXT_BENCH_TOKENS` (at least 50,000 I32 token IDs).

The manual `--verify-parity` mode is the native DFlash2 numerical gate, outside the default
registered CTest suite. It teacher-forces packed W=2..8 chains on width-one greedy continuations,
compares top-1 and KL against independent same-column B=W decode and W-wide ordinary-prefill
floors, checks exact canonical continuation/frontier preservation on rejection, and checks
subsequent ordinary decode. Accepted state is compared exactly with ordinary execution of the
same width. Cross-width greedy equality is not required. The floor is qualified;
[native qualification status](../docs/maintainer/qwen3.8-flash-next-plan.md#native-dflash2-qualification-status)
records the measurements. It also compares logical-width-one deferred commits exactly with
ordinary width-one decode, and partial prefixes independently of rejected future columns.
With the explicit DFlash2 companion artifact, `--dflash-program` checks fixed versus picker-forced
K0..3, K5 and K7 at a shared ceiling, standard/p-less sampling, token-count histograms, partial
publication, cyclic wrap and zero publication after pending context and root fallback. Two consecutive B2 K0 roots also match
ordinary same-batch width-one complete images exactly, protecting refreshed record contents. `--dflash-engine` checks fixed
K7/adaptive ragged packets, streamed logprobs, stop/cancel handling and unsupported context capture.
`--dflash-retained`, `--dflash-ram-tiers`, `--dflash-disk-tiers` and `--dflash-live-tiers` run the
corresponding ownership/restore cases with speculation enabled. Live cases include standard and
p-less sampling, preserved calibration and all fifteen request rounds across suspension.
`ninfer_flash_next_ple_feeder_test` additionally checks independent proposal histories, repeatable
proposal reads and preservation through EOS before an ordinary decode. The CPU-only
`tests/targets/qwen3_8_flash_next/test_dflash_conversion.py` checks append transport, fused row
ordering and direct kernel/codebook words without a model artifact.

`ninfer_flash_next_kv_tiers_test` needs no artifact: at real GDN/PLE/QSA geometry it checks the
complete base (116,139,008-byte) and DFlash2 (158,287,104-byte) continuations and canonical QSA
page images across RAM and reopened raw/Zstd disk stores, including current/rewrite/occupy
rollback, pending features, seeded calibration and disjoint physical page mappings.

The C++ prefix, RAM-tier, and three-tier disk integration tests load a full artifact and run
the real Engine. Set `NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS` to the production NVFP4+DFlash2
artifact for both ordinary and speculative cases. Ordinary cases explicitly disable speculation.
MTP execution is disabled; the CPU cache-tensor-identity test checks that Engine admission
rejects it before artifact or device initialization.
`ninfer_qwen3_8_27b_logprobs_real_test` (`NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS`) qualifies
token logprobs through the public Engine on the ordinary, DFlash chain, packed-tree, adaptive,
eager, and two-row concurrent routes: a greedy token must be rank 0 of its own record, records
must agree with teacher-forced `Engine::score` on a non-speculative Engine, a row that did not
ask must report nothing, and a streamed thinking turn's records must spell its published text.
The RAM-tier test covers capture sites 1–3, INT8 KV, oversize drop,
VRAM-wins-equal-reuse, longer-RAM-beats-shorter-VRAM, suffix prefill after RAM restore, RAM disabled, queued matcher,
`allow_prefix_reuse=false`, rewrite-checkpoint restore, dirty-lane checkpoint restore, cancel-after-consume, consume-then-VRAM,
overlapping `submit()` at `max_concurrency=2`, C=2/C=3 sequential FullReset onto an empty lane
keeping earlier chats in VRAM, C=2 continue-A refreshing recency so a later FullReset covers the
older dirty lane, C=2 FullReset covering the oldest dirty lane and RAM restore covering the LRU dirty
lane, exclusive
FIFO occupancy (RAM hit drops the restored chat from `used`/`entries`; later spill recaptures it),
one-entry spill drop of a dirty-lane occupant, Engine teardown after a RAM restore,
and the C=3 shared-pool analog (three 3-page chats, two 4-page continuations plus RAM suffix restore of the third, 2-page fits-now backfill, blocked 4-page tail, exact vs suffix reuse). `ninfer_qwen3_6_27b_disk_real_test` covers the SSD third tier on a real Engine: disk-without-RAM construction, restart `HostDisk`, inclusive disk after RAM consume, equal-length VRAM then RAM then disk, longer disk over shorter VRAM, suffix prefill after disk restore, C=1 dirty-lane and RAM-full disk hits, C=2 empty-lane and dirty-only disk hits, C=3 overlapping empty lanes, empty-lane disk vs two VRAM continues, triple overlapping `HostDisk` covering three dirty lanes, disk restore plus two MRU VRAM continues, duplicate disk submit, queued disk matcher behind a full batch, cancel-during-disk-restore, suffix disk with occupants, two HostDisk plus one MRU VRAM continue, disk admit after two in-flight VRAM continues, greedy vs DFlash directory fingerprint, and DFlash2 disk restore. `ninfer_admission_policy_test` locks the same 10-page leftover-2 / leftover-0 / no-lane arithmetic.

`ninfer_qwen3_6_27b_cache_admission_real_test` checks that a 1 MiB RAM budget cannot block
admission at C=1–4. It forces selected-lane and shared-pool victim capture drops, then verifies
overlapping dirty-lane replacements complete at C>1. It uses NVFP4 KV and disables speculation.
The disk Engine suite also checks tiny-RAM capture drops during `HostDisk` admission at
C=1–4, retained sibling continuations, greedy replay parity, and request-local copy timing.

Cache interleaving coverage follows the supported ownership model: one executor mutates
admission/claim state, while CUDA copies and disk workers complete asynchronously. The bounded
explorations execute the real cache implementations:

| Test | Enumerated scope | Observable checks |
| --- | --- | --- |
| `ninfer_kv_ram_cache_test` | 175 states / 1,101 transitions: capacities of one, two, and three equal-size slots, two keys (including duplicates), one claim, and queued/harvested copy ownership | FIFO matching and eviction, claim release/consume, exact counters, copy retirement, exact restored KV |
| `ninfer_kv_disk_cache_test` | 320 schedules over two four-page entries: reader counts 1–16; prefetch dequeued, slot assigned, reading, or filled; promotion, cancellation, reclaim, or switch; injected in-flight read failures | Exact restored KV, obsolete work cannot affect a replacement restore, failure accounting, drained I/O pins |
| `ninfer_qwen3_6_27b_cache_interleavings_real_test` | Every cancellation subset at C=1–4, RAM-only and RAM+disk, for ordinary and DFlash execution (60 subsets per backend); ordinary cancellation after the first publication, speculative cancellation after the second with a per-request backend-round witness | Actual RAM reuse, concurrent decode, canceled/completed terminal states, next-token continuation against fresh computation of the same represented history |

The Engine matrix uses NVFP4 KV and `--backend ordinary|dflash` on the same artifact.
Speculative cases require actual backend execution.
The opt-in real CTests register ordinary and DFlash backends.
Its cancellation
trigger is after host-claim consumption; it does not prove cancellation during Engine copy-hold.
Set `TMPDIR` to a writable NVMe scratch directory for the real cache tests: their temporary
stores intentionally exercise spill pressure, and container overlay storage can dominate runtime.
Completed peers must survive a RAM round trip. An ordinary in-flight cancellation discards its
overwritten recurrent state; a later request may miss or use an earlier valid checkpoint, but
must not restore that state under its former frontier. Multi-token greedy trajectories across
different batch/prefill arithmetic routes are not the cache oracle.
The lower-level suites control incomplete DMA and disk read/cancellation boundaries directly.
Two additional RAM schedules force a disk-style worker's pending-event snapshot before or after
an unrelated executor capture, then verify concurrent copy waits, drained pins, and exact KV bytes.
Sixteen disk schedules hold page or immediate-state DMA incomplete at reader counts 1, 2, 8,
and 16, then cancel or shut down before restoring another entry into the same destinations.
They check that CopyHold includes the independent state DMA, retirement drains both CUDA owners,
and replacement KV/hidden bytes and event-ticket cleanup are exact.
Four promotion schedules queue prefetch behind idle spill work, then demand or cancel its
restore with one or sixteen readers. They verify restore progress, resumed idle commits,
exact KV, and transfer of the queued-prefetch pin to ordinary restore ownership.
Sixteen pre-admission pressure schedules hold prefetch at dequeue, slot assignment, page read,
or completion with one, two, eight, or sixteen readers. A single executor then spills and evicts
a RAM victim, recaptures a retained image, and restores the claimed disk source with exact KV.
Disk corruption tests classify expected read failures separately from unexpected worker errors,
quarantine the failed source even when tombstone persistence fails, and verify that a shared-page
sibling restores exactly after durable invalidation and reopening the store.
Four prefetch allocation schedules fail the first or second queued page with one or sixteen
readers, then check exact demanded restore and zero leaked pins. Two additional setup failures
check that an unreturned restore ticket is drained and reclaimed before retry.
Six cancellation schedules pause dequeued prefetch before slot assignment with one, two, or
sixteen readers, including an injected worker exception. Cancellation must retire every reader
pin before strict source invalidation, then allow another exact restore.
An idle-candidate snapshot allocation failure must leave no pin or durable image and allow
the same worker to complete a later spill.
Six spill-queue allocation schedules fail after zero, one, or two successful enqueues, for idle and
emergency spills. An independent RAM I/O pin must survive cleanup, continue to prevent eviction,
and retire normally before a successful spill retry.
Two branch-spill schedules fail the actual next C++ allocation on the preparing thread,
preserve the parent's shared-object reference count,
retry successfully, and require all references to retire when both owning entries are evicted.
RAM retirement schedules gate the copy stream: consume (with a spill's I/O pin held), discard
(while a disk-worker-style snapshot borrows the entry's fence) and eviction must return while
the restore H2D or capture D2H is still gated, drop the entry from the index, and keep its
block until the fence completes and the last I/O pin drops; the freed block then serves an
exact recapture and restore. Restored ladder-head copies out of an entry, held behind a gated
head fence, must leave the entry's copy readiness set, and a consumed or evicted entry must
keep its block until they land and deliver its bytes.
Two RAM teardown schedules deny C++ allocations on the destroying executor while D2H or H2D
is incomplete, requiring DMA retirement and exact restored bytes. Three RAM event-exhaustion
cases cover capture timing before DMA, capture completion after gated D2H, and restore timing
before H2D; they require clean ownership and exact retry. A synthetic CUDA launch failure must
retain its execution-error classification. Six spill-batch schedules fail
page-record allocation after acquiring two, four, or eight jobs, for idle and emergency spills;
all payload claims must retire and a later eight-page spill must restore exactly. Idle-to-emergency
promotion also runs with caller allocation denied. Eight publication schedules fail metadata
preparation for create, refresh, extend, and branch, each with idle and emergency spill. They
require drained pins, an unchanged previous generation, successful retry, and exact restore after
reopening the store. Each retry denies real C++ allocations throughout committed-entry
installation and checks that even caught allocation attempts remain zero. Two failed-unlink
schedules deny allocation during locked/unlocked cleanup, require tombstoned entries to remain
unavailable, and verify retry/reopen.
Nine startup allocation schedules cover index/FIFO/node publication, skipped-entry ownership,
a spawned page-validation worker, manifest rebuild after partially loading normal or skipped
entries, and allocation-free validation-cache cleanup. They require exact reference ownership,
healthy sibling reuse, FIFO eviction, and later reopening of an entry skipped by transient
allocation pressure.
Backend-readiness regressions exercise seven RAM cases, nine disk ranking/reopen cases, and
four resident-planner cases: invalid current tails or unsupported longer frontiers must not hide
a usable alternative. Two same-prefix disk refresh schedules replace the selected generation before a
claim, which rejects the stale plan, or after a claim that lands while the refresh commit is
held after its meta rename; that claim returns without waiting, the failed meta rollback
publishes the new generation, the stale claim's host load and restore setup must each be a
`CacheRestoreFailure`, and a fresh plan claims the new generation. A disk-hit claim of an entry
whose idle Extend has its page write, commit object sync, or post-rename commit held must
likewise return at once; the abandoned Extend (before its rename, or by rollback) leaves the
claimed generation in memory and, after reopening, on disk.
These bounds do not exhaust arbitrary OS/CUDA instruction schedules, unbounded request histories,
all prompt geometries, or every speculative backend combination. Passing them is evidence for
the stated transitions, not a proof that all possible interleavings are correct.

`ninfer_qwen3_6_27b_dflash_cache_cancel_real_test` checks exact-prefix continuation after
published DFlash cancellation through VRAM, RAM, and disk reopen. It uses
`NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS`; next-token output is compared with fresh computation
of the identical input. Planner unit cases separately check invalid-hidden rejection,
checkpoint fallback, valid-hidden append, and continued reuse when a suffix regenerates hidden.
Its C=2 RAM+disk case submits repeated exact prefixes, suffixes, changed prompts, and a
cancelled speculative continuation from an idle Engine under retained-lane capture pressure.
It requires actual HostRam and reopened HostDisk restores, DFlash execution, and matching
fresh next-token results. A 180-second watchdog for each admission lifecycle reports the
current phase and waiting/running/prefill/decode counters before exiting directly; shutdown
remains bounded by the CTest timeout. Use the NVMe `TMPDIR` described above for disk work.
A further three C=2 DFlash admissions use a 256 MiB RAM budget checked to fit only one image,
two occupied retained lanes, and a target already evicted to disk. Each HostDisk admission must
both capture a retained victim and evict a RAM image before its continuation is compared with
fresh computation. This exercises disk prefetch followed by synchronous RAM-pressure handling
while the request is still counted as waiting; it does not force the OS worker schedule.
Use `--case c2` to run just these C=2 lifecycle and RAM-pressure cases.
The disk Engine suite's `--case corrupt` selection truncates a cached page pack after startup
and requires transparent cold continuation with the same next token as fresh computation at
C=1–4, with C−1 healthy peers each decoding 128 tokens. The DFlash artifact environment runs
the same four cases with DFlash and checkpoint capture enabled. The failed entry is invalidated;
a later request must also succeed.
Its `--case metadata` selection checks 24 allocation-failure recoveries: C=1–4 at host
descriptor creation, partially published restore setup, and lazy CUDA completion-event creation
after restore DMA, each with ordinary and DFlash execution. The eight event cases also run via
`--case event`. Peers must finish and cold output must match fresh computation after the
injected failure.
Its `--case checkpoint-heads` selection seeds a 64-token DFlash ladder head, saves it through RAM to disk at shutdown, and requires a new Engine's HostDisk
restore to install the decoded head on the lane; a later prompt diverging after the mark must
reuse that head as a VRAM-resident context-checkpoint restore whose next token matches a cold
prefill.
The RAM Engine suite's `--case fallback` selection injects a one-shot restore metadata
allocation failure after H2D submission for a 128-token NVFP4 KV image. Sixteen cases combine
C=1–4, RAM-only or RAM+disk, and ordinary or DFlash execution. Each requires consumption of the
fault, discarded RAM ownership, cold continuation matching fresh computation, completion of
healthy decoding peers, and a successful later request. DFlash cases retain checkpoint capture
through recovery. These test transient cache allocation failure, not sustained process-wide OOM.
The RAM Engine suite's `--case planning` selection checks another 16 C=1–4 cases with
RAM-only/RAM+disk and ordinary/DFlash execution. A one-shot optional cache-lookup allocation
failure must preserve cold admission, healthy peers, and fresh next-token behavior. Candidate
version memoization prevents retrying the same failed lookup in a scheduler spin.
`ninfer_kv_ram_cache_perf_test` checks host pack/unpack bandwidth against pinned memcpy.
`ninfer_kv_disk_cache_perf_test` spills and restores a ~90 MiB 64-plane INT8 page image on the
repository `out/` NVMe (override with `NINFER_KV_DISK_PERF_DIR`), against a 40 MB/s floor and
buffered plus `O_DIRECT` sequential POSIX write/read baselines.
`ninfer_kv_ram_cache_opt_test` checks event
overlapped restore, fragmented vs contiguous PageMajor runs, and GDN/hidden RAM round-trips.
`ninfer_kv_ram_cache_test` includes `test_copy_compute_stream_overlap`: callback-gated D2H/H2D
on `copy_stream` remain incomplete while a compute-only event on `device.stream` completes.
The same gates verify that eviction/consume fence unfinished copies before retiring and reusing
their pinned storage. It also checks that `unpack_device` without an intervening harvest still
bills its load and keeps the unharvested capture D2H in the lifetime save total, and that
`consume` without harvest clears pending copy ids and counts the D2H only in that total. Post-DMA capture and restore metadata allocation faults use the same
gates to verify incomplete-copy ownership, safe cleanup, exact subsequent restores, and reclaimed
capacity. The arena suite checks fragmented retirement and full coalescing while preserving live
bytes. `ninfer_device_test` checks `order_copy_after_compute`.
The runtime-mechanism suite checks the startup checkpoint-image pool bound: one rollback image
per lane plus the reachable marks all lanes can hold at once within the shared KV capacity.
`ninfer_kv_ram_cache_test` runs eight copy-snapshot allocation schedules covering both
snapshot buffers, D2H/H2D, and the CPU or compute-stream wait (harvest never waits and takes no
snapshot). They require safe completion without leaked I/O pins, exact destination bytes, and
successful consumption and capacity reclamation.
`ninfer_kv_ram_cache_large_test` moves a 27B-shaped GDN slot (~147 MiB) and a
64-plane ~100 MiB INT8 KV image both ways, including a two-slot GDN plus KV restore, and repeats
that copy/compute overlap proof:

```bash
NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS=/path/to/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  ctest --test-dir build -R ninfer_qwen3_6_27b_prefix_real_test --output-on-failure
NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS=/path/to/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  ctest --test-dir build -R ninfer_qwen3_6_27b_ram_real_test --output-on-failure
NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS=/path/to/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  ctest --test-dir build -R ninfer_qwen3_6_27b_disk_real_test --output-on-failure
NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS=/path/to/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  ctest --test-dir build -R ninfer_qwen3_6_27b_context_checkpoint_real_test --output-on-failure
NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS=$PWD/out/qwen3_8_27b_nvfp4_dflash_w8.ninfer \
  ctest --test-dir build -R ninfer_qwen3_6_27b_context_checkpoint_real_test --output-on-failure
NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS=$PWD/out/qwen3_8_27b_nvfp4_dflash_w8.ninfer \
  ctest --test-dir build -R ninfer_qwen3_8_27b_dflash_real_test --output-on-failure
```

The prefix real test accepts `--case vision` to run image continuation, DFlash visual bridge,
and many-turn image prefill admission checks without the text-only cache scenarios. Run
`build/tests/ninfer_qwen3_6_27b_prefix_real_test --case vision` with
`NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS` set to the DFlash artifact.

`ninfer_qwen3_6_27b_recovery_kv_real_test` loads the NVFP4+DFlash2 artifact and drives the
production Program with speculation disabled and with DFlash2 enabled. It prefills a
thinking prompt, retains the lane, copies the prompt without its sampled token, and prefills
only the recovery suffix from that resident checkpoint. It then captures the stacked prompt,
aborts the lane three times, restores the RAM image onto the empty lane, and prefills again
without recomputing the restored prefix. Disk restore uses the same empty-lane contract; its
bytes stay in the disk cache tests. Two successive recovery prompts also run after four
committed speculative decode rounds. Their checkpoint-restored GDN and hidden state must
exactly match a control that appends the same suffix without the failed decode, using the
same prefill decomposition. Greedy speculative continuation must match as well.

```bash
NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS=/path/to/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  ./scripts/run-unit-tests.sh --real -R '^ninfer_qwen3_6_27b_recovery_kv_real_test$'
```

`ninfer_qwen3_6_panel_copy_test` checks exact device bytes for integer panels, BF16 width
panels, fused QKV row splits, and every GDN replay-record plane. It exercises batches 1–6,
changed addresses and widths, and graph updates in both directions, checking that graph
capture/upload preserves destination bytes and that copies preserve padding and source bytes.
Its replay gate fixture includes the 1536-byte row with a 4608-byte destination pitch at B=3.

`ninfer_qwen3_8_27b_dflash_graph_update_real_test` uses
`NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS` to construct a graph-enabled Engine with concurrency
six, adaptive draft length seven, and automatic tree width. Startup validates every captured
profile; three requests with 124-, 125-, and 127-token prompts exercise the short-context profile
boundary during generation.

`ninfer_qwen3_8_27b_dflash_capacity_real_test` uses the DFlash artifact named by
`NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS` on an otherwise idle RTX 5090. It resolves automatic
KV capacity at context 260000, concurrency 4, NVFP4 KV, and prefill chunk 4096. It checks that
the graph allowance fits the measured allocation without stranding more than 128 MiB, executes
full prefill chunks and partial tails up to 259744 tokens, then drives the production Program
through `K=3,4,5,4,5,3,5,4,3` at every batch size 1–4. The test sets the host adaptive selection at
round boundaries to make width transitions deterministic; it checks actual executed K, token
counts, workspace bounds, and device-memory stability. Adaptive policy selection itself is
covered by `ninfer_adaptive_draft_test`.

`ninfer_qwen3_8_27b_verify_score_real_test` is the actual-Verify qualification seam described
in [tools/ppl](../tools/ppl/README.md). With `NINFER_VERIFY_DECODE_CHECK=greedy`, `p-less`, or
`stochastic`, it instead runs 16 production draft/Verify/sample/commit rounds and checks
licensed tokens against the candidate's represented logits. Greedy checks the exact argmax
and tie rule; p-less and top-k/top-p check independent support formulas, accepted draft
prefixes, and commit frontiers. Distribution probabilities, rejection/correction and RNG
semantics additionally use the independent sampling/speculative Op tests. This real-data
check is not a statistical distribution test.

Concurrent generation controls use identical output budgets: a shorter request's ordinary
final-token fallback can differ from a longer A4-verification continuation. Equality with a
prefix of a differently budgeted request is not the same-profile isolation contract.
Ordinary-scorer margins and scores of independently generated stochastic histories are
diagnostics, not correctness thresholds for a changed target distribution or paired PPL.

`ninfer_qwen3_6_27b_disk_real_test --case dflash` selects the existing real DFlash three-tier
restart/HostDisk/continuation check using `NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS`.
The case uses NVFP4 KV and compares restored continuation with a cold run using the same
backend and generation budget.

`ninfer_gqa_attention_test --model-inputs <capture.attn>` checks captured 27B represented
Q/K/V with the existing independent attention oracle at the short-context partition
regression shapes. The capture is a sequence of little-endian u32
`{absolute_position, plane, element_count}` headers and BF16 elements, with Q/K/V planes
0/1/2; captured output plane3 is ignored by the oracle. BF16 comparison uses a tensor-wide
gross bound admitting BF16 unit roundoff. NVFP4 checks explicitly separate the existing
private Q-codec distortion from arithmetic residual using the independent activation-codec
reference; the canonical oracle still uses the original BF16 Q and exact stored KV codes/scales.

```bash
NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS=/models/qwen3.8-nvfp4-flash2-nvfp4-bf16codebook-from-bf16/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  ./scripts/run-unit-tests.sh --real -R '^ninfer_qwen3_8_27b_dflash_capacity_real_test$'
```

`--system-prepend` is applied on every request, including follow-ups, so the leading system
tokens stay in the reusable prefix. `ninfer_serve_system_prepend_real_test` checks VRAM reuse on
turn 2 and a host-RAM restore after an unrelated chat spills the first turn:

```bash
NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS=/path/to/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  ctest --test-dir build -R ninfer_serve_system_prepend_real_test --output-on-failure
```

Without the corresponding variable CTest marks each C++ integration test as skipped. These tests
do not use another numerical/execution path's generated tokens as a golden.

The capability-evaluation coordinator has its own environment and unittest entry point:

```bash
PYTHONPATH=eval eval/.venv/bin/python -m unittest discover \
  -s eval/tests -p 'test_*.py'
```

Run the serving contract manually after starting a resident server in another terminal:

```bash
./build/apps/ninfer-serve "$NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS" \
  --spec none --host 127.0.0.1 --port 18080
```

```bash
python3 -m tools.smoke.serve_contract \
  --base-url http://127.0.0.1:18080 --model qwen3.8-27b
```

This smoke check is intentionally not a CTest: it needs the real artifact, a supported GPU, and a
server process that remains alive while the client exercises OpenAI Responses/Chat, Anthropic,
state, streaming, and multimodal requests.

The thinking-preservation fixture starts and stops its own server, submits a fixed two-step tool
history, compares restored and cold greedy output, compares stripped and preserved closed-turn
prompt lengths, and verifies turn/response rewrite-checkpoint reuse paths plus Responses
inheritance:

```bash
python3 tools/smoke/serve_thinking_preservation.py \
  --artifact models/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer --backend dflash
```

The shared messages are in
[`fixtures/serve/qwen3_6_thinking_preservation.json`](fixtures/serve/qwen3_6_thinking_preservation.json).

## What belongs here

A permanent test should protect one current risk, such as:

- exact registered artifact bytes, geometry, object binding, or conversion transform;
- a numerical operator contract with an independent oracle;
- family Frontend or Program frontier, prefix, MTP, or multimodal behavior;
- generated-token commit/stop/cancel consistency;
- public benchmark or OpenAI/Anthropic observable behavior;
- a reproduced supported bug.

Performance-only assertions belong in benchmarks and profiler review. Source scans,
implementation-shape assertions, trivial getters/configuration, retired command surfaces, and
broad additions without a concrete regression risk do not belong in the permanent suite.

## Constrained-output Engine integration

`ninfer_qwen3_8_27b_output_constraint_real_test` exercises JSON Schema and EBNF alongside an
unconstrained request at concurrency three with NVFP4 KV, CUDA Graphs, ordinary decode, and each
available DFlash backend. It checks parsed schema values including a free-form string with a
minimum length, exact EBNF content, EOS completion, streaming/result agreement, and speculative
verification. The plain request switches from
no-thinking to thinking on the second pass and checks closing-token count and streamed logprobs
across the reasoning boundary; the second pass also exercises compiler caching.
Set `NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS` to an explicit local artifact and run:

```bash
./scripts/run-unit-tests.sh --real -R ninfer_qwen3_8_27b_output_constraint_real_test
```

The frontend CPU suite independently checks schema acceptance and JSON string/escape syntax,
including special-token literals, reasoning transitions, ignored EOS, and speculative rollback.

### Disposable-turn cache behavior

`ninfer_qwen3_8_27b_cache_write_real_test` uses
`NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS` to verify consuming continuation and disposable turns.
It covers independent VRAM forks, one-lane and shared-page-pressure RAM preservation,
checkpoint reads without capture, disposable-first eviction, bounded capacity rejection with
multiple matching sources, promotion, disk reads, cancellation, and shutdown persistence.
It exercises ordinary execution and each supplied speculative backend with NVFP4 KV.

`ninfer_qwen3_8_27b_fork_state_real_test` checks exact main/backend KV, GDN convolution and FP32
recurrent state, hidden state, and DFlash cyclic-state copies for current and rewrite frontiers.
It also checks complete-original preservation of a closed preserve-off chat whose normal
capture cuts at its rewrite checkpoint. This real-model route is in the sanitizer set; its
GEMM-heavy inference exceeds racecheck host-memory capacity. The RAM-cache unit test is in
both sanitizer and racecheck sets and checks the changed copies. The recovery executor tests cover non-consuming restores, stale-plan replanning,
destination-failure cleanup, and cancelled readers beside decoding peers. The RAM-cache unit
test verifies physical copies across storage layouts, source isolation, and restore/release
followed by consuming continuation. Serving schema tests cover the strict flag and conflict
in both response modes.

### Retained system prompts

`ninfer_qwen3_8_27b_system_prompt_cache_real_test` and
`ninfer_qwen3_8_27b_dflash_system_prompt_cache_real_test` use
`NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS` with NVFP4 KV and ordinary/DFlash execution.
They check exact cold/warm greedy output across different first-user content, queued
admission replanning, capture beside active decode, cancellation, disposable reuse,
and prefix-reuse opt-out. Run them with
`./scripts/run-unit-tests.sh --real -R 'system_prompt_cache.*real_test'`.
The `ninfer_qwen3_8_27b_dflash_system_prompt_cache_c8_real_test` case repeats these
checks at eight startup lanes and submits an eight-request wave sharing a retained system prefix.

The Mistral 5 Nano `ram_tiers` and `disk_tiers` cases check that a fresh chat with the same system
and tools skips prefix prefill, matches a cold greedy run, and reports the RAM anchor's frontier.
They also check sampling directly at that frontier. Run both with and without MTP using
`ctest --test-dir "$BUILD_DIR" --output-on-failure -R '^ninfer_mistral5_nano_(ram|disk)_tiers(_mtp)?_real_test$'`
with `NINFER_MISTRAL5_NANO_WEIGHTS` set to the MTP-bearing artifact.

The frontend test checks exact token frontiers including tools and encoded-history
cache hits. The RAM-cache test checks exact prefix page copies, repeated non-consuming
restores, absent hidden state, LRU replacement, claimed-source preservation, exclusion
from ordinary eviction/disk enumeration, and live versus retired system capacity.
