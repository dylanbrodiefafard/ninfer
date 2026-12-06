# tools/bench

Offline helper for the `ninfer_bench` throughput tool. Correctness/parity tooling lives separately
under [`tools/parity`](../parity).

## README workload measurements

`run_readme_workloads.py` measures the same five generation workloads as the AMD fork's
README: English story, Python package, math reasoning, and document summaries near 8K and
32K prompt tokens. `fixtures/readme_workloads.json` freezes the messages and thinking flags
from its 2026-10-17 stock archive (revision `0b78d7b1`). The two document strings are stored
as complete CLI message arrays under `examples/cli/messages/readme_document_*.json`. Freezing
the messages keeps the benchmark inputs stable as either repository's documentation changes. No tokenizer or Python packages beyond the standard
library are needed to replay them.

Run in the `ninfer-builder` GPU environment with Python 3.11, holding the host NVIDIA GPU lock
throughout the runner and server lifetimes:

```bash
flock --exclusive /tmp/ninfer-gpu-queue.lock \
  python3.11 tools/bench/run_readme_workloads.py \
    --artifact /path/to/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
    --concurrency 1 6 --tokens 512 --warmup 1 --repetitions 3 \
    --output profiles/bench/readme-workloads
```

The runner selects NVFP4 KV, CUDA Graphs, adaptive DFlash up to seven drafts, the optimized
proposal head, chunk 2048, automatic KV capacity and p-less temperature 1.5. Vision and RAM/SSD
prefix tiers stay off. Each synchronized wave follows untimed per-lane prompt-cache seeding.
Only complete 100-ms periodic intervals with no prefill and all C lanes decoding count;
the rate is committed decode tokens divided by those intervals' wall time, including host
scheduling. There is no fallback to per-request rates or prefill-inclusive makespan. C6 is
aggregate throughput. Natural stops remain enabled; actual completion lengths are recorded.
The runner also records `wave_seconds` and `wave_output_tokens_per_second` from concurrent
submission through the last response, excluding prompt seeding. Summary `mean_wave_tok_s` and
`stdev_wave_tok_s` describe that separate complete-wave metric; they include queueing, request
initialization and HTTP transport.

Reports preserve inputs, responses, per-request counters, startup settings and timing intervals.
Each cell reports the mean and sample standard deviation of three measured waves after one
warmup. The output directory must not exist. `--workload "Python package"` selects one workload;
`--serve`, `--port` and `--concurrency` select the server and batch settings.

For the C1 prefill ladder, use the CLI/server default 4,096-token chunk while retaining the
same prompt lengths and corpus. Repeat the committed 65,536-token corpus four times without
re-tokenizing it, then run:

```bash
python3.11 - <<'PYCODE'
from pathlib import Path
ids = Path("bench/fixtures/bench_corpus.ids").read_text().split()
assert len(ids) == 65536
output = Path("profiles/bench/readme-prefill.ids")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(" ".join(ids * 4) + "\n")
PYCODE

flock --exclusive /tmp/ninfer-gpu-queue.lock \
  build/bench/ninfer_bench \
    --weights /path/to/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
    --corpus profiles/bench/readme-prefill.ids \
    -p 8192,32768,65536,131072,245760 \
    --max-ctx 262144 --prefill-chunk 4096 --kv-dtype nvfp4 \
    --spec dflash --draft-tokens 7 --adaptive-draft --lm-head-draft \
    --warmup 1 -r 3 -o json --output-file profiles/bench/readme-prefill.json
```

The native benchmark fixes the C1 KV pool to 262,144 tokens through `--max-ctx`; it has no
`--kv-capacity` option. This matches the AMD ladder's resolved C1 pool size.

Report each repetition's prompt tokens divided by its `timings.prefill_seconds`, then compute
the mean and sample standard deviation. This is prefill service throughput, excluding model
load, request preparation and HTTP transport. Whole-request wall time and trailing-window
prefill estimates are different metrics.

## Corpus baker

`ninfer_bench` benchmarks prefill at an exact length by slicing the first `P` token ids of a
committed corpus, so the corpus must be real, in-distribution text (not random tokens) and at
least as long as the largest prefill you want to run. `make_bench_corpus.py` bakes that corpus
offline with a local Hugging Face Qwen3.8-27B tokenizer.

Outputs (committed):

```text
bench/fixtures/bench_corpus.ids            whitespace-separated decimal token ids (exactly --tokens)
bench/fixtures/bench_corpus.manifest.json  tokenizer id, token count, and source description
```

Content sources:

- Built-in curated multi-domain prose (Chinese / English / code / math) — the default. It is
  encoded WITHOUT the chat template or special tokens, then tiled (paragraphs rotated each cycle)
  and truncated to exactly `--tokens`. Repetition only fills length; because prefill/decode
  throughput is token-count / bandwidth bound, it does not bias the numbers.
- `--source-text <file>` (repeatable) — tokenize your own long meaningful text instead, e.g. a
  downloaded public-domain book or a concatenated document set, for genuinely diverse very long
  content. The committed default is `~64k` tokens; raise `--tokens` and/or pass `--source-text`
  for more.

The binary slices `[0:P]`; the manifest is provenance only.

## Requirements

Install the tokenizer dependencies into the active Python environment:

```bash
pip install -r tools/bench/requirements.txt
```

The tokenizer is loaded locally only; the tool never downloads from the network. Pass
`--tokenizer-path` or set `NINFER_TOKENIZER_PATH`.

## Regenerate / check

```bash
# Regenerate the committed corpus from the built-in bank (default 65536 tokens).
python3 tools/bench/make_bench_corpus.py \
  --tokenizer-path /path/to/local/Qwen3.8-27B/tokenizer \
  --tokens 65536

# Bake from your own downloaded/assembled text instead (kept local; not committed).
python3 tools/bench/make_bench_corpus.py \
  --tokenizer-path /path/to/local/Qwen3.8-27B/tokenizer \
  --tokens 131072 --source-text /path/to/book.txt

# Check that the committed .ids and its descriptive manifest agree; no tokenizer or source needed.
python3 tools/bench/make_bench_corpus.py --check
```

`--tokens` is the exact committed corpus size and the ceiling on prefill length; increase it (and
optionally use `--source-text`) to benchmark longer prefills, memory permitting.

## NInfer performance matrix

`run_ninfer_bench_matrix.py` runs the layered public-Engine `ninfer_bench` matrix against the native
`.ninfer` artifact and stores its local reports under `profiles/bench/`. Its defaults are:

```text
artifact: models/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer
binary:   build/bench/ninfer_bench
corpus:   bench/fixtures/bench_corpus.ids
```

The matrix treats DFlash `k=3` with the optimized proposal head as the primary path, keeps `k=0` and
`k=5` as controls, and sweeps `k=0..5` on representative context-decode cases. Decode-bearing cases
cover CUDA Graph and eager execution; prefill-only cases vary prompt length and prefill chunk.

```bash
# Configure the benchmark targets once; they are off in the default public build.
cmake -S . -B build -DNINFER_BUILD_BENCHMARKS=ON

# Inspect commands without running the model.
python3 tools/bench/run_ninfer_bench_matrix.py --preset core --dry-run

# Main run. Builds build/bench/ninfer_bench first, then writes JSON and summary.csv.
python3 tools/bench/run_ninfer_bench_matrix.py --preset core

# Longer run that adds 32k/64k prompt and context-decode points.
python3 tools/bench/run_ninfer_bench_matrix.py --preset full

# Run only the DFlash draft-window sweep.
python3 tools/bench/run_ninfer_bench_matrix.py --preset full --suite draft_sweep
```

Default outputs:

```text
profiles/bench/ninfer-<preset>-<timestamp>/
  commands.sh
  manifest.json
  json/<suite>/<case>.json
  logs/<suite>.<case>.stderr.txt
  summary.csv
  summary.json
```

Use `--resume` to skip completed JSON reports in an existing `--output-dir`, and `--preset smoke`
for a minimal script/runner check. `--no-build` uses the binary supplied by `--bench` without
building it.

Each raw report must be `ninfer_bench_report` schema v14. The flattened summary and schema-v3 matrix
manifest carry native names from the report: selected target, canonical `weights_id`, artifact,
load/read/upload/staging values, Engine memory arenas including request transient and CUDA Graph
allowance, per-test planned logical and allocator-observed workspace peaks, KV capacity and
payload, configured proposal head and graph mode, phase timings and throughput, complete-wave wall
time, and speculative rounds/drafts/acceptance/fallbacks. Pure-prefill throughput is total prompt
tokens over complete-wave wall time; `prefill_active_tok_s` separately reports the slowest lane's
active prefill rate. The matrix manifest is descriptive and records the commands and selected local
inputs; it does not make repository state part of report validity.

`run_serve_corpus.py` runs both ordinary and DFlash suites on the registered `qwen3_8_27b` target.
Pass `--mode ordinary` or `--mode dflash3` to run only that suite. `--mode dflash7` runs the same
decode corpus with DFlash block=8 (`k=7`) and the optimized proposal head on Qwen3.8-27B DFlash2.
Add
`--sampling greedy` to force exact argmax while retaining the same fixtures and repetition count.
Its schema-v5 result and flattened summaries retain the canonical `weights_id` received from the
schema-v9 serving startup record. The stochastic route pins its complete
temperature/top-p/top-k/min-p/presence/frequency profile explicitly, so model-default changes do
not alter the measurement method. `--sampling p-less` intentionally uses the product-default
p-less sampler and registered temperature (`2.0` for Qwen3.8); startup-log validation rejects a
point if the resolved process mode does not match the selected benchmark mode.

## Concurrent serving benchmark

`run_serve_concurrency.py` measures two separate concurrency properties through real loopback
Chat Completions requests:

- `decode-saturation` submits one long-decode wave and uses only complete one-second intervals in
  which every decode round has exactly the configured batch size. Ramp-up, prefill, and drain
  intervals are excluded.
- `corpus-makespan` shuffles the existing mode-specific corpus once with the fixed seed `20260811`,
  then runs that same order with exactly `N` persistent client workers. A worker submits the next
  request only after its current response completes, and makespan ends when the final response has
  been read. Request bodies are sent in shuffled-order sequence while response waits remain fully
  concurrent, removing client-thread arrival races without serializing inference.

Each concurrency point starts a fresh server because its execution graphs and memory plan are
startup-fixed. Prefix reuse is disabled, startup and warmup are outside both measurements, and the
runner writes per-point JSON, raw serving JSONL, and combined JSON/CSV/Markdown summaries.
The point report records the shuffle seed, dispatch method, shuffled position, and canonical corpus
position for every request.

```bash
python3 tools/bench/run_serve_concurrency.py \
  --artifact qwen3_8_27b=models/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  --mode dflash3 --suite decode-saturation \
  --concurrency 1 --concurrency 2 --concurrency 4 \
  --decode-tokens 8192 \
  --output profiles/bench/concurrent-decode

python3 tools/bench/run_serve_concurrency.py \
  --artifact qwen3_8_27b=models/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  --mode dflash3 --suite corpus-makespan \
  --concurrency 1 --concurrency 2 \
  --output profiles/bench/concurrent-corpus
```

Use `--kv-capacity auto` when the fixed corpus needs more shared KV than the default 262,144-token
pool. A point is intentionally not resumable: combining fragments from separate server processes
would not preserve either a steady interval or one continuous makespan.

## NVFP4 KV context sweep

`run_nvfp4_kv_context.py` drives `ninfer_bench` against `qwen3.8-27b/nvfp4` with DFlash3 and the
optimized proposal head. It compares INT8-G64 and NVFP4 KV:

- C=1: combined `pp+tg` at 5k/20k/50k/100k/150k (prefill tok/s and decode tok/s)
- C=2: combined `pp+tg` at 20k/50k, two Engine lanes, aggregate decode tok/s

```bash
python3 tools/bench/run_nvfp4_kv_context.py \
  --weights models/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  --bench build/bench/ninfer_bench
```

## Speed suite (live-serve scenario matrix)

`run_speed_suite.py` is the **fast-iteration** tool: it hits the *already-running* serve
(default `http://127.0.0.1:8081`) — no engine spawn, restart, or reconfiguration — and reports,
per scenario, prefill tok/s, decode tok/s, time-to-first-token, end-to-end wall, DFlash draft
accept, and an output hash. Unlike the offline `ninfer_bench` matrix above, it measures the
production serve path and is the right instrument for watching a branch while you edit kernels.

Scenario matrix lives in [`speed_suite_cases.json`](speed_suite_cases.json); fixtures resolve
relative to the repo root (NIAH / chat-history from `examples/cli/messages/`, the OWUI capture and
room-puzzle prompt from `tools/bench/fixtures/`). Add your own realistic prompts there as inline
`prompt` text or committed JSON/`prompt_file` fixtures. Prefill is reported two ways:
`prefill_tok_s` (overall average: tokens / wall prefill time) and `prefill_tail_tok_s`
(steady-state rate over the trailing ≤1 s of prefill — the number your kernel work moves; for
long-context prefill the tail is slower than the average because attention cost grows with
depth). Both come from the server's `usage.prompt_tokens_details` block; the tail requires the
current engine build. Prefill rates there cover the computed (non-reused) suffix only — a cached
prefix is reported as `cached_tokens`, not counted into the rate.

```bash
# Full base set (small ± thinking, multi-turn, tools, 8k/64k NIAH, decode). ~2 min.
python3 tools/bench/run_speed_suite.py --label LABEL --runs 2 --warmup 1

# Fast subset while iterating:  --suite smoke,small,multiturn
# Long-context 128k point:      --include-slow
# Production prefix-reuse-on:   --no-cache-bust   (on by default so identical prompts refetch)
# Server-side TTFT only:        --no-stream
```

Outputs land under `profiles/bench/speed-suite/` (gitignored): a per-run JSON
(`speed-suite-LABEL.json`, per-case aggregates) and a publishable one-row-per-case CSV
(`speed-suite-LABEL.csv`) for the progress doc / cross-branch diff. Metrics read the server's
`usage.prompt_tokens_details` block, so no extra instrumentation is needed.

**Trials:** `--runs N` repeats each case N times *in one session* (mean/median/min/max reported).
For *independent* trials — cold vs warm start, thermal drift, minutes apart, or a different
branch/build — run the script N times with N `--label`s and aggregate the per-label JSONs; the
two are different claims, so keep them separate.

Baseline (RTX 5090, 2026-08-17, MTP3 + lm-head-draft, INT8 KV): prefill ~10.3–10.7k tok/s at
6–8k context but ~5.9k average / **~3.6k steady-state tail** at 64k (attention cost grows with
depth — the tail is the more actionable number, TTFT ~11s); decode ~162–180 thinking /
~138–262 no-thinking. The 64k NIAH case is in the base set precisely because the long-context
prefill regression it exposes is invisible at 8k.

### NIAH: position matrix (lengths x positions)

The NIAH (needle-in-a-haystack) fixtures form a deterministic **length × position matrix**,
generated by [`make_niah_positions.py`](make_niah_positions.py). Every length is a prefix of
one shared needle-free essay extracted from `long_niah_256k.json`. Standard fixtures insert
one `OFFICIAL RECORD` at the requested depth; `--multikey` adds 32 same-form distractors,
including four near-miss relay names. Questions specify the answer form without its values.

- **Lengths**: 8k / 32k / 64k / 100k / 128k / 150k / 200k / 240k / 260k.
  Multi-key matrices use 8k / 32k / 64k / 128k / 240k / 260k. The 260k standard/multi-key
  fixtures contain 260,094/261,131 prompt tokens on the supported tokenizer/template and fit
  the native 262,144-token limit. `256k` names the master source, not a matrix length.
- **Positions**: start / q25 / mid / q75 / end: document-character fractions 0/25/50/75/100%.
  Actual prompt token counts are reported by the server, not inferred from length labels.

```bash
# Generate a cell / a whole ladder (deterministic, writes into examples/cli/messages/)
python3 tools/bench/make_niah_positions.py --length 200k
python3 tools/bench/make_niah_positions.py --length 8k --position all
# NIAH recall gate over a position matrix (live-serve recall gate)
python3 tools/bench/run_niah_check.py --lengths 8k,64k,200k --positions start,q25,mid,q75,end
```

**Gate semantics.** Standard fixtures default to substring matching for
`ORCHID=493817; COLOR=COBALT`. Use `--exact-answer` to require the complete stripped answer
to equal that string. `--needle 493817` checks value-only recall; `--runs N` repeats each
cell for a per-cell pass rate. The console prints a `[FAIL] <case>: n/N runs failed to retrieve the
needle` line per failing case plus a total failure count on the final verdict; per-cell
retrieved/total and answer snippets are also in the JSON record. The default gate is the
light **mid-spine** (8k + 64k, fast); the matrix runs on demand.

### Hard structured-answer suites

These RULER-style tasks use the same generator and scorer, not the official RULER dataset.

| `--suite` | Task | Exact answer contract |
|---|---|---|
| `multi-value` | Six values for one key among 24 registry entries spread across the essay | JSON array containing all six distinct value strings |
| `multi-query` | Four queried keys among 24 distributed registry entries | JSON object with all four correct string bindings |
| `variable-tracking-1x3` | One three-variable chain: a numeric root and two copies | JSON array of all three variables |
| `variable-tracking-1x6` | One six-variable chain: a numeric root and five copies | JSON array of all six variables |
| `variable-tracking-2x6` | Two interleaved six-variable chains, 12 statements | JSON array of the six variables matching the queried number |
| `variable-tracking` | Four interleaved six-variable assignment chains, 24 statements (hard endpoint) | JSON array of the six variables matching the queried number |
| `aggregation` | Three most frequent words across 16 distributed fragments, 318 words total | JSON array of exactly the three winners; no tie at the cutoff |
| `in-distribution` | One archive-code anecdote inserted into the essay's prose without a record marker | JSON array containing the code string |

For distributed suites, the five position names identify deterministic layouts with different
values/order, not one needle's depth; facts span the whole context. For `in-distribution`,
they retain their ordinary depth meaning. Every fixture stores `messages` plus `niah` answer
metadata. Only `messages` go to the server. Ground truth is never appended to the prompt.

```bash
for suite in multi-value multi-query variable-tracking aggregation in-distribution; do
  for length in 32k 128k 260k; do
    python3 tools/bench/make_niah_positions.py --suite "$suite" --length "$length" \
      --position all --out-dir out/needle/prompts
  done
done
python3 tools/bench/run_niah_check.py --suite multi-value --lengths 32k,128k,260k \
  --positions start,q25,mid,q75,end --fixture-dir out/needle/prompts \
  --output-dir out/needle/results --base http://127.0.0.1:8080 --key local \
  --model qwen3.8-flash-next --max-tokens 192
```

The variable-tracking ladder increases dependency depth, then same-form distractor chains.
`1x3` means three variables including the numeric root (two copy hops), not three copy hops.
Every level uses the same essay, fixed layout seeds, shuffled variable-name pool, and evenly
spaced statement placement across the document. Interleaved chains alternate one assignment
per chain per wave; every dependency precedes its use. Other chains have distinct numeric
roots and are the task distractors; single-chain levels have only the essay as distraction.
Questions and exact-set scoring are identical across levels, include the root variable, and
never reveal answer IDs. `variable-tracking` retains the original hard fixtures unchanged.
The five layouts are five deterministic problems, not repeated greedy samples; use all five
at each length to locate a configuration's falloff rather than requiring the hardest level
as an unconditional gate. These custom tasks do not isolate KV error from model capability.

```bash
for suite in variable-tracking-1x3 variable-tracking-1x6 variable-tracking-2x6 variable-tracking; do
  for length in 32k 128k 260k; do
    python3 tools/bench/make_niah_positions.py --suite "$suite" --length "$length" \
      --position all --out-dir out/needle/ladder/prompts
  done
  python3 tools/bench/run_niah_check.py --suite "$suite" --lengths 32k,128k,260k \
    --fixture-dir out/needle/ladder/prompts --output-dir out/needle/ladder/results \
    --base http://127.0.0.1:8080 --key local --model qwen3.8-flash-next --max-tokens 192
done
```

Structured scoring is automatic from fixture metadata: JSON arrays are order-independent,
but missing values, extras, duplicates, non-string values, Markdown wrappers, and incorrect
key/value bindings fail. Partial match counts are diagnostics only; every expected answer
must be correct to pass. `--exact-answer` and `--needle` apply to standard fixtures only.
Reports persist full answers, raw responses, timings, and scores after every trial.
Exit 0 means all trials passed; exit 1 means wrong answers; exit 2 means request errors.
Run the independent prompt-data/scoring checks with
`python3 -m unittest discover -s tests -p test_niah.py`.

Historical standard-fixture behavior (nvfp4s3 serve, RTX 5090, 2026-08-21 — a serve-dependent sampling
snapshot, not a spec): the exact-format gate passes stably at 8k/64k/150k/200k mid, but
mid cells at 100k–128k are sampling-flaky — 100k mid answered 0/10 exact (values always
present; the model varies the form, e.g. `ORCHID=493817, COBALT`), 128k mid 1/11 (mostly
format drift, occasionally truncated values `ORCHID=4938; COLOR=CO`). Non-monotonic in
length (150k/200k pass), so this is sampling variance over the strict needle, not a
monotonic long-context recall loss — but the occasional 128k value truncation is the one
signal worth tracking as the approximate-attention (sage / nvfp4s3) arc proceeds. For a
stable green gate use the default 8k+64k spine; treat matrix cells with `--runs`.

## Served acceptance clients (DeepSeek-V4.1-Flash)

Clients for an already-running `ninfer-serve`, used together as a served acceptance suite for
coding agents and constrained JSON. Each writes one JSON report and exits 0 (pass), 1 (criteria
failed) or 2 (server unreachable or HTTP 5xx). They use only the standard library and only
synthetic content: the fixture project `fixtures/agent_project` with its tasks in
`fixtures/agent_tasks.json`, the codegen fixture `fixtures/p8_codegen`, and generated text.

- `run_p8_smoke.py`: the P8 smoke prompts on OpenAI and Anthropic, streaming and not: a
  codegen task whose code must pass its unittest module, a 64-token reasoning cap, a `none`-effort
  turn and an `xhigh` turn (DeepSeek's alias of `max`).
- `run_agent_loop.py`: multi-turn coding-agent tasks at concurrency levels. The model's
  read_file, list_dir, write_file, grep and run_tests calls execute for real in per-task
  sandboxes (`agent_sandbox.py`: paths confined to the sandbox, test runs in a child interpreter
  whose audit hook refuses network, subprocesses and writes outside the sandbox, with resource
  limits and a timeout). It scores task success against the pristine tests, tool-call validity,
  finish reasons, leaked markup and stream defects, and reports TTFT and decode rates per turn
  (server-reported on OpenAI turns, client-measured on Anthropic turns).
- `run_constrained_output.py`: news-app schemas and a tool call, constrained against
  unconstrained, with the server's decode rate per wave. Each level runs a warmup round, then
  measured rounds in A B B A order, because adaptive expert residency makes a wave's speed
  depend on the traffic before it.
- `run_long_context.py`: a needle question over a 32K and a 100K synthetic agent context, with
  TTFT and prefill rate.
- `analyze_mask_overlap.py`: per-round grammar-mask fill time and slack to the forward end
  from an Nsight Systems SQLite export of a node-traced server.
- `acceptance_report.py`: the Markdown summary of a results directory against recorded numbers.
- `compare_agent_runs.py`: two `run_agent_loop.py` runs side by side (for example two models,
  each on its own endpoint and `--model`, with identical `--temperature`,
  `--reasoning-effort`, seeds and limits): per-task success, tool-call validity and malformed
  counts, turns per task, TTFT p50/p95, decode tok/s, task wall time and token counts, with the
  request settings that differ between the runs flagged.
- `mock_serve.py`: a mock server that replays canned OpenAI/Anthropic replies, including
  malformed tool calls and broken streams, for CPU dry runs.

```bash
python3 tools/bench/run_agent_loop.py --port 18222 --model deepseek --levels 1 4 12 \
  --sandbox-dir /path/on/nvme/sandboxes --output agent.json
python3 tools/bench/compare_agent_runs.py --run flash-next fn/ --run deepseek ds/ --output compare.md
python3 -m unittest tests.test_agent_loop   # every client against the mock server, CPU only
```
