# Benchmarks

`ninfer_bench` measures the complete public `ninfer::Engine` route against a `.ninfer` artifact.
The `bench/ops/` `ninfer_<op>_bench` executables measure central public Op contracts while leaving
implementation selection behind those contracts. Target benchmarks measure Program/model
composition. Correctness and model parity live outside this directory; development rules are in
[`../docs/maintainer/op-development.md`](../docs/maintainer/op-development.md).

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNINFER_BUILD_BENCHMARKS=ON
cmake --build build --parallel --target ninfer_bench
```

## Product benchmark

The benchmark slices exact token counts from `bench/fixtures/bench_corpus.ids`, calls
`Engine::prepare_tokens()`, then calls `Engine::generate()` once for each repetition. Concurrent
runs use `Engine::submit()` on `max_concurrency` lanes. It does not have a private prefill/decode
loop and does not call target implementation interfaces.

The matrix contains three independently measured test kinds:

- `pp{P}` prepares `P` tokens and requests one output token. This is the smallest request that runs
  the model. `prefill t/s` is total prompt tokens divided by complete request-wave wall time;
  `active pp t/s` is `P / max(GenerationTimings.prefill_seconds)` and excludes scheduler queueing.
- `tg{G}` prepares a one-token seed outside the reported phase and requests `G+1` output tokens.
  The begin-round token belongs to prefill, leaving exactly `G` tokens in the reported decode
  phase.
- `pp{P}+tg{G}` uses the same `G+1` convention after a `P`-token prefill and reports both phase
  rates from the same generation call.

All C=1 benchmark requests use raw output, disable model-default stops, and disable prefix reuse.
This keeps the requested token count exact without adding another generation path. When CUDA Graph
is enabled and the matrix contains decode work, one ordinary public generation request primes the
decode graph before warmups and measured repetitions. `--concurrency N` also primes the N-lane
decode graph.

`--concurrency N` (1–6) sizes the Engine for N active lanes. Pure-prefill throughput is aggregate
`N * P / wave_seconds`; because the Engine permits one prefill owner, it measures a serialized
request wave rather than N simultaneous prefill kernels. Decode throughput is aggregate:
`N * G / max(decode_seconds)` across lanes. For `pp+tg` at `N>1`, each lane first completes a
sequential one-token seed with prefix reuse enabled, then the measured step overlaps the
continuations. That isolates batched decode from the scheduler's prefill/decode interleave. C>1
`pp+tg` therefore reports decode tok/s only.

## CLI

```text
ninfer_bench --weights <artifact.ninfer>
          [--corpus <ids-path>]
          [-p, --n-prompt <list>]
          [-n, --n-gen <list>]
          [-pg, --prompt-gen <P,G;P,G...>]
          [-r, --repetitions <n>] [--warmup <n>]
          [--max-ctx <tokens>] [--prefill-chunk <tokens>]
          [--kv-dtype <bf16|int8|nvfp4>] [--concurrency <1..12>]
           [--spec <dflash>] [--draft-tokens <1..7>] [--dflash-verify-width <2..16>]
           [--lm-head-draft]
          [--device <id>] [--no-cuda-graph] [--profile-measured]
          [-o, --output <table|json|csv>] [--output-file <path>]
```

With no `-p`, `-n`, or `-pg`, the matrix is `pp512` and `tg128`.

Example:

```bash
./build/bench/ninfer_bench \
  --weights models/qwen3_8_27b_nvfp4.ninfer \
  -p 512,2048 -n 128 -pg '2048,128' -r 5 --warmup 1
```

`bf16` selects BF16 KV storage, `int8` selects INT8 group-64 KV storage, and `nvfp4` selects the
NVFP4-G16 KV layout. Speculative decoding is off by default. `--spec dflash` requires the
artifact to contain `dflash/` objects and takes `--draft-tokens 1..7` (verify width 0 selects
the k-dependent default, or use explicit `--dflash-verify-width`). MTP execution is disabled.
`--lm-head-draft` selects the optimized proposal head. CUDA Graph decode is enabled by default. `--concurrency 2` is the
batched-decode check: two Engine lanes, not HTTP.

`--profile-measured` is a benchmark-only profiler boundary. For ordinary tests it requires
exactly one selected test and `-r 1`, synchronizes after warmup, and brackets the measured
repetition with `cudaProfilerStart/Stop`. With `--contention` it brackets the owner job window,
excluding model loading and the decode-only calibration windows. Background decode remains
live, so a decode round may straddle a capture boundary; use launch-correlated NVTX ranges to
attribute mixed work. Use an Nsight Systems `cudaProfilerApi` capture range. On the installed
profiler, stopping collection while background decode remains live can abort the application;
`--capture-range-end=none` keeps collection active until process exit. In that mode, exclude the
subsequent calibration and shutdown work when analyzing the owner window.

## Linear Op benchmark

`ninfer_linear_bench` measures only the public pure `linear()` contract. It supports Q4, Q5, Q6,
W8, FP8, and the registered NVFP4 problems. Existing formats use
`--policy a16`; NVFP4 additionally supports `--policy a4`, which lets the production resolver
select the qualified route for each exact geometry and T. LinearAdd, LinearSwiGLU,
LinearPair, and Attention/GDN projections remain separate semantic Ops and are not benchmark modes
here.

This is a long-lived public benchmark: every timed and profiled point calls `ninfer::ops::linear`
and lets production dispatch choose the implementation. Candidate crossover work uses a
task-local temporary sweep, puts the winner or boundary in production dispatch, and deletes losing
candidates and temporary controls afterward; private launchers and route forcing do not belong in
this retained benchmark. An Op-scoped Linear qualification uses this benchmark directly and does
not load an artifact or invoke the target, Program, Engine, or round benchmarks documented
elsewhere in this file.

Build the benchmark and measure one exact production point:

```bash
cmake --build build --parallel --target ninfer_linear_bench
./build/bench/ninfer_linear_bench \
  --qtype q4 --policy a16 --n 6144 --k 5120 --t 8
./build/bench/ninfer_linear_bench \
  --qtype nvfp4 --policy a4 --n 14336 --k 5120 --t 1024
```

A continuous small-T sweep reuses one packed weight and one maximum-T activation/output
allocation:

```bash
./build/bench/ninfer_linear_bench \
  --qtype q4 --policy a16 --n 6144 --k 5120 \
  --sweep 1:32:1 --csv-out profiles/bench/q4_6144x5120_t1_32.csv
./build/bench/ninfer_linear_bench \
  --qtype q4 --policy a16 --n 3456 --k 1152 \
  --sweep 4:512:4 --csv-out profiles/bench/q4_vision_qkv.csv
```

The registered suite runs representative public Linear shapes for the exact product. It is a
compact performance survey, not a copy of the production selector or numerical test matrix:

```bash
./build/bench/ninfer_linear_bench --suite qwen3_6_27b
```

When a point group includes `T=1`, `T1_lin_x` reports the calculated ratio
`T * median(T=1) / median(T)`. It is a scaling reference from one public `T=1` benchmark point,
measured with the configured warmup and repetitions; the benchmark never issues T sequential
`T=1` launches as a substitute workload.

For NCU, `--profile` performs setup, warmup, and the L2 flush before enabling the profiler, then
captures exactly one public Linear call. That call may emit one or more production-selected kernel
launches:

```bash
ncu --profile-from-start off --set full \
  ./build/bench/ninfer_linear_bench \
  --qtype q4 --policy a16 --n 6144 --k 5120 --t 8 --profile
```

Every ordinary sample is cold-cache: a 256 MiB L2 eviction write completes before the timed
interval. Reported effective bandwidth uses the encoded weight planes once, one BF16 activation
read, and one BF16 output write. Reported FLOPs are the mathematical `2*N*K*T`; neither metric
copies route-private tile, replay, padding, split, schedule, host-launcher, or kernel-instance
behavior. The fixed RTX 5090 memory reference is `1792 GB/s` DRAM bandwidth. Because `AllowA4` is
a permission rather than an execution-profile label, the long-lived benchmark does not infer or
report private activation compute or Tensor Core utilization. `READ_%` additionally compares the same one-read model
bytes with the measured `1674.5 GB/s` pure-read ceiling from `tools/hbm_bandwidth_probe.cu`; it is
the practical utilization measure for read-dominated points. Physical traffic and instruction
utilization still require NCU.

## Convolution finish, residual and plain RMS benchmark

`ninfer_grouped_dynamic_conv_bench` measures the complete public convolution
finish/residual/plain-RMS edge, comparing its three-Op composition with
`grouped_dynamic_conv_finish_residual_rmsnorm`. Both use D=5120 (`--hidden 2560` selects the
Flash-Next drafter width), represented BF16 inputs, warm-L2 captured graphs and untimed residual resets. Timing includes graph
dispatch/event overhead; it is an operator-edge comparison, not Engine throughput.
The retained benchmark selects production dispatch and has no private route controls.

```bash
cmake --build build --parallel 4 --target ninfer_grouped_dynamic_conv_bench
./build/bench/ninfer_grouped_dynamic_conv_bench --batch 6 --width 8 --repeat 300
./build/bench/ninfer_grouped_dynamic_conv_bench --hidden 2560 --batch 4 --width 4 --repeat 300
```

## Stream-mean Op benchmark

`ninfer_stream_mean_bench` measures `stream_mean` writing one D-row slot of a `[5D,T]` DFlash2
feature matrix from a `[D,4,T]` hyper-connection residual, with D = 2560 (`--geometry
flash-next`, the default) or D = 2048 (`--geometry qwen4`). It reports
warm-L2 and flushed-L2 graph timings and the model-byte roof (four stream reads and one write
per channel and token at 1674.5 GB/s).

```bash
cmake --build build --parallel 4 --target ninfer_stream_mean_bench
./build/bench/ninfer_stream_mean_bench --tokens 8 --repeat 300
./build/bench/ninfer_stream_mean_bench --geometry qwen4 --tokens 8 --repeat 300
```

## QSA sparse-attention Op benchmark

`ninfer_qsa_bench` measures `qsa_index_select` and `qsa_selected_attention` at the
Qwen3.8-Flash-Next QSA geometry. A paged state of B lanes (`--lanes`, default 1) of capacity
equal to the context, its 64-token pages in a shuffled physical order, is filled through
lane-batched `qsa_state_append` calls, and every lane's W queries occupy its last W slots, so
decode (W=1, 12) and prefill chunks (W=512, 4096) see their real prefixes; attention consumes
the selection the select Op produced. Each call is a captured graph replayed cold (an L2 flush precedes
every replay). Bandwidth is the contract's compulsory bytes against the `1674.5 GB/s` read
roof; prefill attention counts every query's selected K/V without dedupe, so read its
TFLOP/s instead.

```bash
cmake --build build --parallel 4 --target ninfer_qsa_bench
./build/bench/ninfer_qsa_bench --context 8192,65536,262144 --width 1,12,512,4096 \
  --budget 512,2048 --kv nvfp4 --op all
```

## Lane-batched stateful Op benchmark

`ninfer_lane_batched_state_bench` times the Qwen3.8-Flash-Next lane-batched stateful forms at
B = 1, 4, 12 lanes of W = 1 and 4 columns, each a captured graph replayed cold:
`gdn_input_proj_conv_snapshot` and `gdn_input_proj_conv_record` with FP8 and NVFP4 [16384,2560]
parents (plus, for comparison, the same snapshot as B one-row calls and the unfused
`gdn_input_proj` + `causal_conv1d_silu_snapshot`), `gated_delta_net_snapshot`, `ple_inject`, and
`ple_inject_snapshot`.

```bash
cmake --build build --parallel 4 --target ninfer_lane_batched_state_bench
./build/bench/ninfer_lane_batched_state_bench
```

## Routed-expert MoE Op benchmark

`ninfer_moe_experts_bench` measures `moe_experts` at the Qwen3.8-Flash-Next geometry (2560 hidden,
512 routed experts top-10, intermediate 640, NVFP4 shared-expert record) with 32 NVFP4 and 480 F3
expert records. Configurations: 0 all records in VRAM with uniform routing, 1 all records in mapped
pinned host memory (PCIe), 2 odd experts on the host with skewed routing. Each placement point runs
the A16 and A8 activation profiles (`--activations a16|a8|both`). Each call is a captured graph replayed cold; it reports microseconds, DRAM or PCIe
GB/s against `1674.5` and `26.8 GB/s`, and TFLOP/s.

```bash
cmake --build build --parallel 4 --target ninfer_moe_experts_bench
./build/bench/ninfer_moe_experts_bench --tokens 1 --config 0
./build/bench/ninfer_moe_experts_bench --tokens 4096 --config 2
./build/bench/ninfer_moe_experts_bench --suite placement --config 0 --tokens 16384 --activations both
```

## Hyper-connection read Op benchmark

`ninfer_hyper_connection_bench` measures `hyper_connection_read` at a registered geometry:
residual BF16 `[H,4,T]`, BF16 norm and write projection, and FP8_E4M3FN_ROW_BF16S down
`[rank,4H]` and up `[4H,rank]`, with H = 2560 and rank 320 for Qwen3.8-Flash-Next (`--geometry
flash-next`, the default) or H = 2048 and rank 256 for Qwen4-35B-A3B (`--geometry qwen4`);
`--final` drops the write projection, as the model's final read does. One captured graph chains
`--layers` reads (default 16), each over its own weight set, and is replayed cold (an L2 flush
precedes every replay); the reported time is the replay median over the chain length. The chain
resolves decode times below the event timer's granularity, but adjacent reads may overlap at their
launch boundary, so `--layers 1` gives the isolated-call figure. Bandwidth counts the compulsory bytes once per read (every weight plane, the residual read,
x and the write scales written) against the `1674.5 GB/s` read roof; the private FP32 workspace is
not counted. `--inject` follows every read with an in-place inject of a fixed independent BF16
block output. Its latency is microseconds per read/inject pair, including the next-read dependency
inside the chain; bandwidth additionally counts the inject's logical residual read/write, block
read and scale read. It requires the write projection and cannot be combined with `--final`.

```bash
cmake --build build --parallel 4 --target ninfer_hyper_connection_bench
./build/bench/ninfer_hyper_connection_bench --tokens 1,12,512,4096
./build/bench/ninfer_hyper_connection_bench --tokens 1,12 --final
./build/bench/ninfer_hyper_connection_bench --tokens 1,12,512,4096 --layers 1
./build/bench/ninfer_hyper_connection_bench --tokens 1,2,4,8,12,16,20,24,32 --inject
./build/bench/ninfer_hyper_connection_bench --geometry qwen4 --tokens 1,8,32,4096
```

The small-T Tensor Core read covers T = 2 to 287 and the prefill Tensor Core route starts at 288,
the measured crossover. Reads of 33 to 159 tokens used to run the SIMT kernels and 160 to 287 the
prefill route; µs per read, before / after:

| Geometry | T=33 | T=64 | T=96 | T=159 | T=160 | T=256 | T=288 | T=320 |
|---|---|---|---|---|---|---|---|---|
| Qwen4 | 31.1 / 18.8 | 37.9 / 27.4 | 54.0 / 36.4 | 71.9 / 53.5 | 84.5 / 48.1 | 88.1 / 71.9 | 90.9 / 87.2 (small) | 90.0 (prefill) / 94.8 (small) |
| Flash-Next | 42.8 / 26.2 | 55.8 / 34.2 | 80.3 / 46.2 | 117.1 / 68.1 | 104.2 / 67.6 | 109.6 / 99.3 | 136.2 / 109.6 (small) | 138.5 (prefill) / 121.0 (small) |

The T=288 and T=320 cells compare the two routes at the threshold. In Qwen4-35B-A3B Engine rounds
(lanes-bench, p-less, 4,096-token prompts, two interleaved repeats, on top of the BF16 projection
extension) it shortens C8 K4 rounds by 6.0% (14.33 to 13.46 ms), C6 K7 by 5.8%, C12 K4 by 4.4%
and C8 K7 by 3.3%; C8 K3 (32 tokens) and C1 K7 are unchanged.

## BF16 projection Op benchmark

`ninfer_bf16_projection_bench` measures `bf16_projection` at its admitted Qwen3.8-Flash-Next
shapes: BF16 weights `[N,2560]` for N in 96, 128, 512, 544, 2560 and 10240, BF16 x `[2560,T]`,
and the projection's fixed output dtype (BF16 for 128 and 512 rows, FP32 otherwise). One captured
graph chains `--layers` calls (default 16), each over its own weight and output and all over one
x, and is replayed cold (an L2 flush precedes every replay), so every weight is read from DRAM
while x is L2-resident after the first call, as in a decode round. The reported time is the
replay median over the chain length and includes the inter-kernel gap of a graph. Bandwidth counts
the weight, x and y once per call against the `1674.5 GB/s` read roof.

```bash
cmake --build build --parallel 4 --target ninfer_bf16_projection_bench
./build/bench/ninfer_bf16_projection_bench --tokens 1,2,3,4,8,12,16,17,20,24,32,33,40,48,49,64
./build/bench/ninfer_bf16_projection_bench --rows 96,544 --tokens 4,20
```

RTX 5090, CUDA 13.1, median µs per call. The small-T MMA serves T <= 48 in this table (including
T = 1 below 2560 rows); the GEMV serves T = 1 at 2560 and 10240 rows; the tensor-core GEMM serves
every T >= 2 at 10240 rows, where it already reads the weight at 74% of the roof. Before is the
GEMV at T = 1 and the GEMM at every T >= 2. Beyond 48 tokens the small-T route now extends to its
measured crossover with the GEMM (512 tokens below 512 rows, 384 at 512 and 544 rows, 192 at 2560
rows); the T=49 column shows the GEMM it replaces there.

| N | route | T=1 | T=2 | T=4 | T=8 | T=16 | T=17 | T=20 | T=32 | T=33 | T=48 | T=49 (GEMM) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 96 | before | 3.58 | 26.6 | 25.9 | 25.9 | 25.7 | 25.9 | 25.9 | 25.9 | 25.9 | 25.9 | 25.9 |
| 96 | after | 2.43 | 2.43 | 2.43 | 2.43 | 2.56 | 2.56 | 2.56 | 2.69 | 2.56 | 2.69 | 25.9 |
| 128 | before | 3.58 | 38.7 | 38.7 | 38.7 | 38.7 | 38.7 | 38.8 | 38.8 | 38.8 | 38.8 | 38.8 |
| 128 | after | 2.43 | 2.43 | 2.53 | 2.54 | 2.56 | 2.69 | 2.69 | 2.69 | 2.69 | 2.81 | 38.8 |
| 512 | before | 4.48 | 38.7 | 38.7 | 38.7 | 38.8 | 38.8 | 38.8 | 38.9 | 38.9 | 38.9 | 38.9 |
| 512 | after | 3.58 | 3.58 | 3.58 | 3.58 | 3.58 | 3.71 | 3.71 | 3.97 | 4.10 | 4.22 | 38.9 |
| 544 | before | 4.48 | 25.9 | 25.9 | 25.9 | 25.9 | 25.9 | 25.9 | 25.9 | 25.9 | 25.9 | 26.0 |
| 544 | after | 3.58 | 3.58 | 3.58 | 3.71 | 3.71 | 3.84 | 3.84 | 4.09 | 4.22 | 4.22 | 26.0 |
| 2560 | before | 10.75 | 39.2 | 39.2 | 39.2 | 39.2 | 39.2 | 39.2 | 39.2 | 39.2 | 39.3 | 39.4 |
| 2560 | after | 10.88 | 10.24 | 10.24 | 10.24 | 10.24 | 10.37 | 10.46 | 10.49 | 11.14 | 11.39 | 39.4 |
| 10240 | unchanged | 35.1 | 42.6 | 42.8 | 42.9 | 43.0 | 43.0 | 43.1 | 43.3 | 43.4 | 43.8 | 43.8 |

The small-T rows are close to flat in T. Their floor is the launch and DRAM latency of a
sub-3 MB weight (the byte roof is 0.3-1.9 µs at N <= 544) and 7.9-8.3 µs of weight stream at
N = 2560.

Above 48 tokens (the verification band at C >= 7 lanes of K >= 6 drafts, and short prefill
chunks), the GEMM launches one 128-token tile per 32 or 64 output rows, 3 to 40 CTAs, and costs
29-47 µs per call whatever T is. Small-T against the GEMM, µs per call:

| N | T=64 | T=96 | T=128 | T=192 | T=256 | T=384 | T=512 |
|---|---|---|---|---|---|---|---|
| 96 | 2.94 / 30.8 | 2.94 / 31.0 | 3.20 / 29.4 | 3.84 / 31.0 | 5.63 / 29.6 | 6.53 / 29.4 | 9.60 / 29.4 |
| 128 | 2.94 / 45.7 | 3.20 / 45.8 | 3.71 / 46.1 | 5.63 / 46.3 | 6.27 / 46.2 | 9.73 / 44.3 | 12.2 / 44.3 |
| 512 | 4.99 / 43.9 | 9.22 / 46.5 | 9.86 / 46.7 | 14.2 / 46.7 | 16.6 / 46.7 | 24.1 / 46.8 | 30.6 / 44.7 |
| 544 | 5.38 / 29.6 | 9.47 / 29.7 | 10.1 / 28.3 | 14.7 / 31.1 | 18.4 / 29.7 | 25.1 / 29.8 | 32.6 / 29.9 |
| 2560 | 17.2 / 46.8 | 21.0 / 47.1 | 28.0 / 47.1 | 38.5 / 47.1 | 50.8 / 47.1 | 70.8 / 47.5 | 91.1 / 48.3 |

In Qwen4-35B-A3B Engine rounds (lanes-bench, p-less, 4,096-token prompts, two interleaved
repeats) the extension shortens C8 K6 and K7 rounds by 11% (20.25 to 18.0 ms, 21.4 to 19.1 ms),
C12 K4 by 9.5% and C12 K7 by 7.5%; C8 K3 (32 tokens) is unchanged.

On RTX 5090 / `sm_120a`, CUDA 13.1, Release (`-O3`), the default cold-L2, 16-distinct-weight
chain (5 warmups, 41 replays) measured the following medians. Each column adds one improvement;
these are Op-chain measurements, not Engine throughput. The separate finish is selected only
from T=9: it lost at T=8 (10.496 versus 10.240 µs/read), but won at T=9 (11.520 versus
12.032 µs/read). The fused two-kernel read remains selected at T≤8.

Read-only latency (µs/read; inject changes do not affect this workload):

| T | Baseline | Token-tiled MMA | Separate finish |
|---:|---:|---:|---:|
| 1 | 8.192 | 8.192 | 8.192 |
| 2 | 8.832 | 8.832 | 8.832 |
| 4 | 9.728 | 9.344 | 9.344 |
| 8 | 10.496 | 10.240 | 10.240 |
| 12 | 13.568 | 13.056 | 11.904 |
| 16 | 15.616 | 14.464 | 12.928 |
| 20 | 24.832 | 19.328 | 17.280 |
| 24 | 29.312 | 19.712 | 17.664 |
| 32 | 35.072 | 22.656 | 19.072 |

With `--inject` (µs/read-inject pair, including internal inject→read edges):

| T | Baseline | Word-tiled inject + PDL | Token-tiled MMA | Separate finish |
|---:|---:|---:|---:|---:|
| 1 | 10.352 | 9.344 | 9.344 | 9.344 |
| 2 | 10.880 | 9.984 | 9.984 | 9.984 |
| 4 | 11.648 | 10.624 | 10.240 | 10.240 |
| 8 | 12.416 | 11.264 | 11.136 | 11.136 |
| 12 | 15.616 | 14.464 | 13.824 | 12.800 |
| 16 | 17.536 | 16.384 | 15.328 | 13.696 |
| 20 | 26.752 | 25.728 | 20.224 | 18.048 |
| 24 | 31.360 | 30.208 | 20.608 | 18.560 |
| 32 | 37.120 | 35.968 | 23.664 | 20.096 |

## Selected K/V projection and normalization Op benchmarks

These executables measure retained public Ops on RTX5090. They have no candidate
forcing or comparison routes; production dispatch owns the implementation.

```bash
cmake --build build --parallel 4 --target ninfer_linear_kv_projection_bench \
  ninfer_dual_rmsnorm_bench ninfer_normalized_rope_kv_append_bench
./build/bench/ninfer_linear_kv_projection_bench \
  --batch 6 --widths 3,8,128,2048 --mode graph --cold --repeat 100
./build/bench/ninfer_dual_rmsnorm_bench --tokens 18 --repeat 200
./build/bench/ninfer_normalized_rope_kv_append_bench \
  --batch 6 --width 8 --count 8 --repeat 100
```

`linear_kv_projection` uses an original NVFP4 `[6144,5120]` weight and writes
separate contiguous K/V `[1024,W*B]` outputs. `--batch` accepts 1..12;
`--widths` accepts widths 1..2048. `--mode` selects eager or captured execution.
`--cold` flushes L2 outside the event interval; otherwise buffers remain resident.
`--layers 5` measures five distinct weights with the same output storage reused.

`dual_offset_rmsnorm` normalizes two independent BF16 `[5120,T]` panels and reports
eager and captured timings. Without `--tokens`, it covers the distinct extents
from B1/2/6 and W1..6.

`normalized_rope_kv_append` measures the complete plain K RMS/RoPE/accepted BF16
cyclic-cache update, including exact V copies. Defaults cover B1/2/6, W3..8,
and counts zero/one/mixed/full. `--count -1` selects mixed device counts; width
2048 with count2048 measures complete ring replacement. All timings exclude
fixture setup and cache initialization. Independent numerical and state
qualification lives in the corresponding Op tests.

## Embedding Op benchmark

`ninfer_embedding_bench` measures the registered quantized public `embedding()` table, W8
`[248320,5120]`. With no token override, it enumerates the exact aggregate Decode domain for
`B=1..12` through `T=72`.

Each interval contains one public Op call and receives one 256 MiB L2 eviction before timing; the
eviction itself is excluded. Effective bandwidth counts the selected encoded rows, their scales,
the I32 ids, and BF16 output once, and `READ_%` uses the measured RTX 5090 sustained-read reference.
There are no repeated-T=1 comparisons, private launchers, forced routes, candidate kernels, or
copied controls in this benchmark.

```bash
cmake --build build --parallel --target ninfer_embedding_bench
./build/bench/ninfer_embedding_bench --warmup 10 --repeat 61
./build/bench/ninfer_embedding_bench --tokens 1,6,7,16,48 --warmup 10 --repeat 61 --csv
```

## GDN control-projection Op benchmark

`ninfer_gdn_gating_proj_bench` measures the registered 27B BF16 control projection. With
`--norm-control`, it measures the complete two-weight RMSNorm/control contract. `--candidate auto`
uses production dispatch; `--candidate composed` is the explicit RMSNorm-plus-control comparison,
and `--candidate mma-split40` screens the narrow small-T schedule. Every row reports the
selected route and transient workspace after a 256 MiB L2 flush.

For the 27B norm/control profile, `--packed-width W` measures the public packed-independent-
sequence entry with each listed `T` interpreted as `W*B` for B=1..12. It is valid only with
`--norm-control --candidate auto`; private candidate bit-exact screening remains a separate mode.

```bash
cmake --build build --parallel --target ninfer_gdn_gating_proj_bench
./build/bench/ninfer_gdn_gating_proj_bench \
  --norm-control --candidate auto \
  -p 1,2,3,4,5,6,8,16,32,48 --warmup 10 --repeat 200
./build/bench/ninfer_gdn_gating_proj_bench \
  --norm-control --candidate auto --packed-width 5 \
  -p 5,10,15,20 --warmup 10 --repeat 200
./build/bench/ninfer_gdn_gating_proj_bench \
  --norm-control --candidate composed \
  -p 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 --warmup 10 --repeat 200
```

## Gated DeltaNet Op benchmark

`ninfer_gated_delta_net_bench` measures the BF16 Gated DeltaNet contract with state/head dimension
128, production Q/K normalization, and any positive, divisible `value_heads >= qk_heads` mapping.
Running/chunked modes use batch 1; snapshot mode accepts exact `B=1..12` and optional mixed valid
prefixes. Every measurement is a CUDA Graph replay preceded by a 256 MiB L2 flush outside the timed
interval.

`--running` measures the public running-state entry across its recurrent route (T < 60) and
its chunked route, whose last 64-token chunk may be partial. `--snapshot` measures the snapshot
entry over the production `W=1..16` batch range; `--qk-norm composed` retains the B=1 two-L2Norm comparison.
`--chunked-only` measures the complete pre-normalized BF16 pipeline through the public Op. Adding
`--breakdown` reports isolated `prepare_wy_wu`, `state_passing`, and `output` stage timings. These
three intrinsic algorithm stages are the benchmark's sole private-launcher exception; the complete
pipeline and every other mode remain public-contract calls.
`stage_share_pct` partitions the sum of isolated-stage medians. Each isolated stage receives its own
cold-L2 flush, so `relative_to_e2e_pct` is informative but is not an additive partition of the
pipeline latency.

`logical_bytes` and `logical_gbps` count each contract-visible tensor and state transfer once.
`traffic_bytes` and `traffic_gbps` instead sum one full tensor extent for every kernel input and
output in the selected implementation. This includes repeated consumption by different kernels,
the composed or public chunked Q/K-normalization intermediates, and every producer/consumer access
to chunked `g_cumsum`, W, U, `v_new`, and `h_chunk`. `intermediate_traffic_bytes` isolates those
normalization and chunked-workspace accesses. These deterministic byte counts describe
implementation-level tensor traffic; physical DRAM/L2 sectors and cache reuse still require NCU.

```bash
cmake --build build --parallel --target ninfer_gated_delta_net_bench
./build/bench/ninfer_gated_delta_net_bench \
  --running --value-heads 48 --sweep --warmup 20 --repeat 100 --csv
./build/bench/ninfer_gated_delta_net_bench \
  --snapshot --value-heads 48 --qk-norm fused --warmup 20 --repeat 100 --csv
./build/bench/ninfer_gated_delta_net_bench \
  --chunked-only --value-heads 48 --tokens 1024 --breakdown \
  --warmup 20 --repeat 100
```

## GDN input-projection Op benchmark

`ninfer_gdn_input_proj_bench` measures the public single-parent `gdn_input_proj` form for the NVFP4
or FP8 parent (`--format nvfp4|fp8`) at hidden 5120 (Qwen3.8-27B) or 2560 (Qwen3.8-Flash-Next,
`--hidden 2560`) under the policy given by `--nvfp4-policy` or `--fp8-policy`; the Op rejects
an unregistered parent or policy. Every timed and profiled point is exactly one public Op call.
Workspace is queried and allocated through the public capacity entry before timing; the benchmark has no private launchers, route controls, or candidate mode.

Cold cache is the primary model-layer condition. Reported logical traffic counts encoded weights
once, BF16 input once, and QKV/Z outputs once. FLOPs describe the complete registered projection.
The benchmark reports caller policy rather than inferring a private activation-compute route.

```bash
cmake --build build --parallel --target ninfer_gdn_input_proj_bench
./build/bench/ninfer_gdn_input_proj_bench \
  --tokens 1,2,4,8,12,16,32,64,128,256,512,1024 \
  --cache cold --warmup 5 --repeat 30 \
  --csv-out profiles/bench/gdn_input_proj.csv
./build/bench/ninfer_gdn_input_proj_bench \
  --nvfp4-policy a4 --tokens 1024 --cache cold --profile
./build/bench/ninfer_gdn_input_proj_bench \
  --format fp8 --hidden 2560 --fp8-policy a16 --tokens 1,12,512,4096 --cache cold
```

## GDN input projection/convolution/snapshot Op benchmark

`ninfer_gdn_input_proj_conv_snapshot_bench` measures public GDN projection/convolution Ops
with `--qtype nvfp4|fp8` and `--hidden 5120|2560`. The K=5120 parents use
`gdn_input_proj_conv_snapshot` at T=1 and chain `gdn_input_proj_conv_record` at T=2..8;
K=2560 also admits width-one records and multi-column snapshots. Both use B=1..12.
The timed body is exactly one complete public Op call; the benchmark does not include private
launchers, candidate selection, duplicated compositions, or route labels. The default sweep is
`T=1..6`. `--policy a16|a4|a8` defaults to a8 for NVFP4/K=5120 (the record's admitted policy)
and a16 otherwise. The reported profile names the caller policy, not a private resolved route.
The header and CSV identify the hidden dimension.

CUDA Graph replay is the default execution mode. The graph contains external timing event nodes
around the complete Op body, while L2 eviction stays outside the timed interval. Cold-cache results
model successive model layers with distinct weights and are the authoritative comparison; warm
results make launch and cache effects visible. The initial state occupies a slot disjoint from all
published snapshot slots, so repeated replay does not introduce a benchmark-only state reset.

```bash
cmake --build build --parallel --target ninfer_gdn_input_proj_conv_snapshot_bench
./build/bench/ninfer_gdn_input_proj_conv_snapshot_bench \
  --sweep 1:8 --execution graph --cache both \
  --warmup 10 --repeat 100 \
  --csv-out profiles/bench/gdn_input_proj_conv_snapshot.csv
./build/bench/ninfer_gdn_input_proj_conv_snapshot_bench \
  --tokens 8 --batch 8 \
  --execution graph --cache cold --warmup 10 --repeat 100
./build/bench/ninfer_gdn_input_proj_conv_snapshot_bench \
  --tokens 6 --batch 3 --valid-columns 6,3,1 --form record \
  --execution graph --cache cold --warmup 10 --repeat 100
./build/bench/ninfer_gdn_input_proj_conv_snapshot_bench \
  --qtype fp8 --hidden 2560 --policy a16 --tokens 4 --batch 5 --form record \
  --execution graph --cache cold --repeat 150
```

`--execution eager|both` is available only to attribute launch behavior; it calls the same public
Op with the same operands and workspace.

## Softmax Attention Op benchmarks

The three Softmax Attention executables share one harness rule: fixture setup, public workspace
capacity queries, L2 conditioning, graph capture, and synchronization stay outside the timed
interval. An eager interval contains one public Op call; a captured graph contains that same one
public call. `--profile` likewise brackets one complete public call and requires one exact semantic
point. There are no private headers, launchers, route labels, candidate controls, tile sizes, split
counts, or kernel-name filters in these benchmarks.

`ninfer_causal_softmax_attention_bench` measures the two public causal-cache entries:
append-and-attend and cached-only. It covers the registered D256 H24/KV4 geometry with BF16, INT8-G64, and NVFP4-G16 KV storage. Production dispatch receives the caller-visible
execution envelope and owns all decode, prompt, Small-T, and split-KV choices.

Append-and-attend accepts any `B` from 1 through 8; each ordinary `--context L` point gives every
row the same context and all `W` columns are valid. One exact mixed profile uses `--row-contexts`,
`--valid-columns`, and `--table-rows`, each with exactly `B` entries. Cached-only remains B=1.
The timed call consumes the whole batch once; metadata copies and graph capture remain outside the
interval. Uniform full-width profiles use the dense public contract; exact partial profiles use
device-resident valid extents. Reported useful bytes/FLOPs sum only valid row work.

```bash
cmake --build build --parallel --target ninfer_causal_softmax_attention_bench
./build/bench/ninfer_causal_softmax_attention_bench \
  --entry both --kv-dtype all --batch 1 \
  --tokens 1,2,4,6,8,12,16 --context 0,128,2048,8192 \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/ninfer_causal_softmax_attention_bench \
  --entry append --kv-dtype nvfp4 --batch 1,2,3,4 \
  --tokens 2,3,4,5 --context 128,4096 \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/ninfer_causal_softmax_attention_bench \
  --entry append --kv-dtype int8 \
  --batch 3 --tokens 6 --row-contexts 127,2047,63 \
  --valid-columns 6,3,0 --table-rows 2,0,1 \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/ninfer_causal_softmax_attention_bench \
  --entry cached --kv-dtype int8 \
  --tokens 16 --context 8192 --execution graph --cache cold --profile
```

`ninfer_sliding_window_attention_bench` measures the public Q32/KV8/D128 symmetric sliding-window
contract over the 4096-slot cyclic BF16 cache and a complete non-causal query block.

```bash
cmake --build build --parallel --target ninfer_sliding_window_attention_bench
./build/bench/ninfer_sliding_window_attention_bench \
  --tokens 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --context 0,32,64,96,128,4095,4096,8192,262144 \
  --execution graph --cache cold --warmup 10 --repeat 61
```

`ninfer_packed_softmax_attention_bench` measures both public dense Attention overloads: a uniform
plain-segment entry and a packed entry driven by cumulative segment lengths. Equal-length inputs
can compare both public entries; nonuniform inputs select only `packed`.

```bash
cmake --build build --parallel --target ninfer_packed_softmax_attention_bench
./build/bench/ninfer_packed_softmax_attention_bench \
  --entry both --segments 16 --length 256 \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/ninfer_packed_softmax_attention_bench \
  --entry packed --segment-lengths 128,256,384,512 \
  --execution graph --cache cold --warmup 10 --repeat 61
```

The bandwidth and FLOP fields are semantic useful-work models. They do not infer private scratch
traffic, launch decomposition, or selected implementation from kernel names; physical traffic and
instruction utilization require a profiler capture of the complete public call.

## KV cache append Op benchmark

`ninfer_kv_cache_append_bench` measures the public paged `gqa_kv_append` contract at the 27B MTP
D256/KV4 geometry for BF16 and INT8-G64 caches. Every measured interval or captured graph contains
exactly one public append call.

```bash
cmake --build build --parallel --target ninfer_kv_cache_append_bench
./build/bench/ninfer_kv_cache_append_bench \
  --kv-dtype all --tokens 1,2,4,8,16 \
  --context 128 --execution graph --cache cold --warmup 10 --repeat 61
```

## Masked-block preparation Op benchmark

`ninfer_prepare_masked_block_bench` measures the public exact I32 anchor/mask transform for every
registered `B=2..16`. Eager and graph modes call the same public contract; cold mode performs the
256 MiB L2 eviction before the timed interval.

```bash
cmake --build build --parallel --target ninfer_prepare_masked_block_bench
./build/bench/ninfer_prepare_masked_block_bench \
  --block-sizes 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --execution graph --cache both --warmup 20 --repeat 101
./build/bench/ninfer_prepare_masked_block_bench \
  --block-sizes 16 --execution graph --cache cold --profile
```

Useful traffic is `(2+2B)*4` bytes: two device scalar reads and two complete I32 output writes.

## NVFP4 normalized LinearSwiGLU Op benchmark

`ninfer_nvfp4_linear_swiglu_bench` accepts `--policy a16|a4|a8`.
`--rmsnorm` times the composed RMSNorm→LinearSwiGLU sequence; `--rmsnorm-fused`
times the `rmsnorm_linear_swiglu` public Op and requires `--policy a8` without panel splitting.
Both include normalization, quantization and projection in the timed region:

```bash
./build/bench/ninfer_nvfp4_linear_swiglu_bench --policy a8 --rmsnorm --t-sweep 4,5,6,16,20,24
./build/bench/ninfer_nvfp4_linear_swiglu_bench --policy a8 --rmsnorm-fused --t-sweep 4,5,6,16,20,24
```

## BF16 LinearAdd Op benchmark

`ninfer_bf16_linear_add_bench` measures the contiguous BF16 `[5120,6144]` projection with its
in-place BF16 residual epilogue. Production uses decode at `T=1`, aggregate MMA at `T=2..48`,
and the large-T MMA afterward; `--route aggregate-mma` forces the aggregate MMA.
Every sample is cold-cache. Effective bandwidth counts the weight once, the activation once, and
the residual read plus write; its `READ_%` and `TC_%` use the benchmark's explicit RTX 5090 BF16
references.

```bash
cmake --build build --parallel --target ninfer_bf16_linear_add_bench
./build/bench/ninfer_bf16_linear_add_bench \
  --sweep 1:48:1 --route production --warmup 10 --repeat 50 \
  --csv-out profiles/bench/bf16_linear_add_t1_48.csv
./build/bench/ninfer_bf16_linear_add_bench \
  --t-sweep 1024,1536,2048 --route production --warmup 10 --repeat 50
./build/bench/ninfer_bf16_linear_add_bench \
  --t-sweep 1024 --route production --profile
```

## Attention input-projection Op benchmark

`ninfer_attn_input_proj_bench` measures the registered public `attn_input_proj()` weight/shape
contracts timed through policy entries: the 27B BF16 and NVFP4 single-parent Q/K/gate/V
projections (`--format all`), and the Flash-Next `[13312,2560]` NVFP4 projection
(`--format nvfp4-flash-next --nvfp4-policy a16`). Fixture packing and public workspace capacity
queries happen before timing. Every sample and profiler range contains
exactly one public Op call, so production owns format-specific dispatch and launch decomposition.

```bash
cmake --build build --parallel --target ninfer_attn_input_proj_bench
./build/bench/ninfer_attn_input_proj_bench \
  --format all --tokens 1,2,4,8,12,16,32,64,128,256,512,1024 \
  --cache cold --warmup 10 --repeat 50 \
  --csv-out profiles/bench/attn_input_proj.csv
./build/bench/ninfer_attn_input_proj_bench \
  --format nvfp4 --nvfp4-policy a4 --tokens 1024 \
  --cache cold --warmup 10 --profile
./build/bench/ninfer_attn_input_proj_bench \
  --format nvfp4-flash-next --nvfp4-policy a16 --tokens 16,24,32,36,40,48,56,64 \
  --cache cold --warmup 10 --repeat 150
```

The stateful GDN projection/convolution/snapshot contract remains in its own public Op benchmark;
it is not a mode of Attention input projection. End-to-end target measurement uses `ninfer_bench`.

## LinearPair benchmark

`ninfer_linear_pair_bench` measures one public `linear_pair()` call over two independent W8
`[1024,5120]` weights. It uses cold-cache CUDA Graph replay, accepts an arbitrary token list
or sweep, and reports route-neutral effective bandwidth, logical FLOP/s, and calculated T=1 linear
extrapolation.

```bash
cmake --build build --parallel --target ninfer_linear_pair_bench
./build/bench/ninfer_linear_pair_bench --sweep 1:128:1 --warmup 5 --repeat 30
```

## MTP exact-transform benchmark

`ninfer_mtp_pack_bench` calls the public bit-exact pack or attention-split Op once per point:

```bash
cmake --build build --parallel --target ninfer_mtp_pack_bench
./build/bench/ninfer_mtp_pack_bench --op pack --tokens 1,2,3,4,5,6,48
./build/bench/ninfer_mtp_pack_bench --op split --tokens 1,2,3,4,5,6,48
```

## Token-decision Op benchmarks

The G1 benchmark calls public `argmax` for the Qwen3.6 full physical vocabulary with 248077
valid rows through `C=128`, and for the 131072-row shortlist through `C=120`. With no arguments it
covers every B=1 full-vocabulary width, both T1 routes, and both aggregate maxima:

```bash
cmake --build build --parallel --target ninfer_argmax_bench ninfer_sampling_select_bench
./build/bench/ninfer_argmax_bench
./build/bench/ninfer_argmax_bench --shape full --cols 128
./build/bench/ninfer_argmax_bench --shape shortlist --cols 120
```

`ninfer_token_logprobs_bench` times public `token_logprobs` at the same head geometry for the
ordinary, chain, and widest verify frames, once with every slot active and once with every row
disabled (the cost of a round in which no request asked for logprobs):

```bash
./build/bench/ninfer_token_logprobs_bench
```

The G2/G3 benchmark uses physical rows 248320, valid token domain 248077, optional occurrence
counts, batched sampling at `B=1,2,4,8`, and every MTP window `K=1..5`. With no arguments it runs
the full greedy/stochastic matrix; individual routes are suitable for Nsight Compute capture:

```bash
./build/bench/ninfer_sampling_select_bench --matrix
./build/bench/ninfer_sampling_select_bench --sample --batch 8 --mode stochastic --top-k 20
./build/bench/ninfer_sampling_select_bench --mtp --mode stochastic --mtp-k 5 --top-k 20
```

## Pointwise Op benchmarks

The Section 5 benchmarks cover the complete Qwen3.8-27B pointwise matrix. Default invocation runs
all registered small, established, maximum-video, and maximum-image shapes. `--control` preserves
the selected kernel topology and payload while replacing the mathematical operation with minimal
bitwise work:

```bash
cmake --build build --parallel --target \
  ninfer_residual_add_bench ninfer_sigmoid_mul_bench \
  ninfer_gelu_bench ninfer_add_bias_bench

./build/bench/ninfer_residual_add_bench [--patches P] [--control]
./build/bench/ninfer_sigmoid_mul_bench \
  [--tokens T[,T...]] [--control | --candidate-block B]
./build/bench/ninfer_position_bench \
  [--tokens T[,T...]] [--candidate-block B] [--cold-graph] [--warmup N] [--repeat N]
./build/bench/ninfer_gelu_bench [--mode tanh|exact --columns C] [--control]
./build/bench/ninfer_add_bias_bench [--d D --columns C] [--control]
```

Aligned registered shapes use 16-byte BF16 packs in the cache-sized regime. GELU and AddBias
select their BF16x2 streaming routes for larger Vision items; odd or unaligned repository-internal
test shapes exercise the scalar fallbacks.

## Reports

Table, JSON, and CSV reports all identify the selected target, artifact, Engine configuration,
load summary, memory capacity, KV payload, workspace peak, phase throughput, and speculative
statistics. JSON schema version 10 records the public value objects directly:

- `load`: target, `weights_id`, load/upload time, file/H2D/staging bytes, tensor count, and resource
  count;
- `memory`: weights/sequence/workspace/request-transient arenas, planned context, KV storage,
  CUDA Graph allowance, and KV payload;
- each repetition's `timings`: prepare, Vision, prefill, decode, and total seconds;
- each repetition's `speculative`: window, rounds, drafted/accepted tokens, fallbacks, and per-position
acceptance.

Each test reports `workspace_peak_bytes` from the planned phase markers, including CUDA Graph
replay, and `workspace_allocator_peak_bytes` from host-side arena allocation activity. These are
intentionally separate: replay reuses captured addresses without advancing the host allocator.

`decode_output_tok_s` counts the requested `G` decode outputs. `decode_engine_tok_s` uses the
Program's speculative round statistics, so it also describes work performed by a final partially
committed speculative round. Reports also contain the command and machine information needed to
interpret a local measurement.

Raw reports and profiler captures remain local under `profiles/bench`, `profiles/ncu`, and
`profiles/nsys`.
