# Capability Evaluation

`eval/` contains the repository-local capability evaluation coordinator. It can evaluate this
project's server, another local OpenAI-compatible service, or a remote online model. The inference
engine is only one possible target; its single-sequence limitation is represented by
`max_concurrency: 1`, not built into the framework.

EvalScope is the first real evaluation backend. The coordinator, configuration, logging, progress,
resume, and result contracts do not import or depend on EvalScope. The deterministic `mock` backend
can exercise those contracts without a model service or network access.

The `ladder` backend is the repository's own benchmark for sampler settings and model quality at
low GPU cost; see [Ladder benchmark](#ladder-benchmark).

## Environment

Create the isolated environment with the repository's canonical Python:

```bash
python3 -m venv eval/.venv
eval/.venv/bin/python -m pip install -r eval/requirements.txt
```

The pinned initial stack is EvalScope 1.9.0, `bfcl-eval==2025.10.27.1`, and the BFCL runtime
dependency `soundfile==0.14.0`. Dataset and model caches remain owned by their upstream libraries.
Installing dependencies does not download the Qwen model or create a `.ninfer` artifact.

## Configuration

See [`configs/capability-suite.yaml`](configs/capability-suite.yaml) for the initial AIME25,
AIME26, GPQA-Diamond, and BFCL-v4 suites, and [`configs/mock-suite.yaml`](configs/mock-suite.yaml)
for a network-free example.
[`configs/qwen3_8_27b_reasoning.yaml`](configs/qwen3_8_27b_reasoning.yaml) is the published
AIME25, AIME26, and GPQA-Diamond reasoning suite for the `qwen3.8-27b` identity.
[`configs/qwen3_8_27b_p_less_aime_temp.yaml`](configs/qwen3_8_27b_p_less_aime_temp.yaml) is the
AIME25/AIME26 temperature sweep used to compare opt-out production sampling against default
p-less sampling (see [P-less AIME temperature sweep](#p-less-aime-temperature-sweep)).

A target defines the model service:

```yaml
targets:
  model_api:
    protocol: openai_chat
    base_url: http://127.0.0.1:18080/v1
    model: qwen3.8-27b
    api_key_env: MODEL_API_KEY   # optional; omit for an unauthenticated endpoint
    max_concurrency: 1
    request:
      timeout_seconds: 3600
      retries: 2
```

API keys must come from environment variables. Literal `api_key`, `Authorization`, and
`x-api-key` configuration is rejected so secrets cannot enter saved effective configurations.

Concurrency has two levels:

- `runtime.max_parallel_jobs` controls concurrently active dataset jobs;
- target `max_concurrency` caps aggregate requests to that endpoint;
- optional job `max_concurrency` caps how many target slots one job may reserve.

For EvalScope, the granted job slots become `eval_batch_size`. Multiple jobs sharing a target can
never reserve more slots than the target capacity. Set the local `ninfer-serve` target to one; set a
larger explicit value for an online service that supports it.

Portable generation settings live under `generation`. Evaluator-specific controls live under
`backend_args`; unknown fields are rejected rather than silently ignored.

## Commands

Set `PYTHONPATH` because this is a repository-local package:

```bash
export PYTHONPATH="$PWD/eval"
```

Validate configuration and installed runtime dependencies:

```bash
eval/.venv/bin/python -m ninfer_eval validate \
  --config eval/configs/capability-suite.yaml --suite smoke
```

Show expected work without making model requests:

```bash
eval/.venv/bin/python -m ninfer_eval plan \
  --config eval/configs/capability-suite.yaml --suite reasoning
```

Add `--check-runtime` to resolve configured secret environment variables and check pinned backend
packages.

Run the network-free coordinator check:

```bash
eval/.venv/bin/python -m ninfer_eval run \
  --config eval/configs/mock-suite.yaml --suite all
```

Run the small real-endpoint matrix before a formal evaluation:

```bash
eval/.venv/bin/python -m ninfer_eval run \
  --config eval/configs/capability-suite.yaml --suite smoke
```

Then run the full reasoning and BFCL suites independently:

```bash
eval/.venv/bin/python -m ninfer_eval run \
  --config eval/configs/capability-suite.yaml --suite reasoning

SERPAPI_API_KEY=... eval/.venv/bin/python -m ninfer_eval run \
  --config eval/configs/capability-suite.yaml --suite bfcl_full
```

The Needle-in-a-Haystack configuration is a template. Copy it to a local configuration
file and set each `local_path` to the corpus directory and each `tokenizer_path` to
the Hugging Face model directory. Pass the local file with `--config`.

Prepare and inspect Needle-in-a-Haystack without issuing model requests:

```bash
eval/.venv/bin/python -m pip install -r eval/requirements.txt
eval/.venv/bin/python - <<'PY'
from modelscope import dataset_snapshot_download
print(dataset_snapshot_download(
    'AI-ModelScope/Needle-in-a-Haystack-Corpus',
    allow_file_pattern=['PaulGraham_Essays.txt', 'Journey_to_the_West.txt'],
))
PY
eval/.venv/bin/python -m ninfer_eval plan \
  --config /path/to/local-niah.yaml --suite standard --check-runtime
eval/.venv/bin/python -m ninfer_eval plan \
  --config /path/to/local-niah.yaml --suite native_long --check-runtime
```

Run the one-sample NIAH smoke only after the active model evaluation has released the single target
slot, then select `standard` or `native_long` as a separate formal run.

BFCL-v4 full evaluation contains 5,106 samples. Multi-turn samples can make more than one model
request. Its Web Search subsets require `SERPAPI_API_KEY`; `memory_vector` may download an upstream
model, which the example explicitly acknowledges with `allow_network_downloads: true`.

Inspect and resume a run:

```bash
eval/.venv/bin/python -m ninfer_eval status --run eval/runs/<run-id>
eval/.venv/bin/python -m ninfer_eval resume --run eval/runs/<run-id>
eval/.venv/bin/python -m ninfer_eval summarize --run eval/runs/<run-id>
```

Resume rejects a changed effective configuration or backend version. Completed jobs are skipped;
an incomplete EvalScope job reuses its own prediction cache when available, and an incomplete
`ladder` job repeats no completed trial.

## Progress And Logs

TTY runs use a live display with dataset phase, completed/total units, elapsed time, rate, and ETA.
Non-TTY runs print periodic heartbeats without ANSI cursor control. Unknown totals remain `?`; the
framework does not invent a percentage or ETA.

Every run is stored below `eval/runs/<timestamp>-<config-hash>/`:

| Artifact | Purpose |
|---|---|
| `effective-config.yaml` | validated, secret-free effective configuration |
| `manifest.json` | git state, environment, backend versions, target and concurrency provenance |
| `state.json` | atomically updated operational and resume state |
| `events.jsonl` | append-only structured progress and lifecycle events |
| `run.log` | human-readable timestamps, progress, retries, and failures |
| `backends/<job>/` | unchanged backend-native predictions, logs, cache, and reports |
| `summary.json` | versioned normalized result contract |
| `summary.md` | compact human-readable score table |

The sample-retention policy is recorded in the manifest. API keys and known secret values are
redacted from coordinator events and task snapshots.

## Scores

Each benchmark remains independently reportable. The framework does not average AIME, GPQA, and
BFCL into an invented cross-benchmark score.

- AIME25 and AIME26 report rule-scored accuracy over 30 samples each.
- GPQA-Diamond reports accuracy over 198 samples.
- BFCL-v4 reports its official `agentic`, `multi_turn`, `live`, `non_live`, `hallucination`, and
  `overall` values when the full score-bearing suite is complete.

A partial or failed job makes the run `partial` or `failed`; an incomplete BFCL run is never labeled
as the official full BFCL score. A `ladder` job that reached its time budget is `partial` and is
continued by `resume`.

## P-less AIME temperature sweep

[`configs/qwen3_8_27b_p_less_aime_temp.yaml`](configs/qwen3_8_27b_p_less_aime_temp.yaml) is AIME25
and AIME26 at temperatures `0.6`, `1.0`, `1.5`, and `2.0` (30+30 items × 4 temperatures = 240
generations per method). Compare two sequential `ninfer-serve` processes on Qwen 3.8 27B NVFP4
(`--kv-dtype nvfp4`); do not merge the two methods into one Engine:

[`run_qwen3_8_27b_p_less_aime_temp.sh`](run_qwen3_8_27b_p_less_aime_temp.sh) starts the two
processes in order (`--no-p-less-sampling`, then default p-less), using the published Qwen 3.8 NVFP4
reasoning server flags (`--max-context 262144`, `--kv-dtype nvfp4`, MTP=3) at concurrency 1.
This campaign qualifies the MTP chain route only; it is not DFlash2 packed-tree quality or
performance evidence. Run it with:

```bash
eval/run_qwen3_8_27b_p_less_aime_temp.sh
```

Manual equivalent:

```bash
# Production sampler (client top-p/top-k/presence penalty apply).
./build/apps/ninfer-serve models/qwen3_8_27b_nvfp4.ninfer \
  --host 127.0.0.1 --port 18080 \
  --max-context 262144 --kv-capacity auto --kv-dtype nvfp4 \
  --spec mtp --draft-tokens 3 --lm-head-draft \
  --no-p-less-sampling
PYTHONPATH=eval eval/.venv/bin/python -m ninfer_eval run \
  --config eval/configs/qwen3_8_27b_p_less_aime_temp.yaml --suite aime_temp

# Default p-less: same client generation fields; the server ignores truncation and penalties.
./build/apps/ninfer-serve models/qwen3_8_27b_nvfp4.ninfer \
  --host 127.0.0.1 --port 18080 \
  --max-context 262144 --kv-capacity auto --kv-dtype nvfp4 \
  --spec mtp --draft-tokens 3 --lm-head-draft
PYTHONPATH=eval eval/.venv/bin/python -m ninfer_eval run \
  --config eval/configs/qwen3_8_27b_p_less_aime_temp.yaml --suite aime_temp
```

Report rule accuracy, mean completion tokens, and end-to-end tok/s. The claim to test is that
p-less degrades less than the production sampler as temperature rises, not a guaranteed win at
the Qwen 3.8 thinking default `T=0.6`.

While a sweep is running (or after it finishes), compare paired transcripts in a browser. The
viewer reads the eval JSONL in place and picks up newly finished items on refresh:

```bash
python3 eval/compare_viewer.py --open
```

It serves `http://127.0.0.1:8765`, defaults to the tagged production run and the other
`aime_temp` run as p-less, and does not need a regenerate step.

## Ladder benchmark

The ladder benchmark answers which sampling temperature is best for a model, whether p-less beats
the model preset, and how models rank on a scale without a ceiling, and it reports throughput by
concurrency from the same run. Its design, cost model, and limits are in
[`docs/maintainer/ladder-benchmark.md`](../docs/maintainer/ladder-benchmark.md). It needs only
PyYAML and rich from `requirements.txt`: items are generated from a seed and graded by a string
check, with no dataset download, container, compiler, or test run.

[`configs/ladder.yaml`](configs/ladder.yaml) holds the suites. Start the server for the model
under test with every lane, since the job drives all of them, and with the flags that model
requires:

```bash
./build/apps/ninfer-serve models/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  --host 127.0.0.1 --port 18080 \
  --max-context 16384 --kv-capacity auto --kv-dtype nvfp4 --max-concurrency 12
```

Check the setup in a few minutes, then run the temperature sweep:

```bash
export PYTHONPATH="$PWD/eval"
eval/.venv/bin/python -m ninfer_eval run --config eval/configs/ladder.yaml --suite smoke
eval/.venv/bin/python -m ninfer_eval run --config eval/configs/ladder.yaml --suite sweep
eval/.venv/bin/python -m ninfer_eval ladder-report --run eval/runs/<run-id>
```

The sweep places each task family at the levels the model solves about half the time, runs five
p-less temperatures on the same items, drops temperatures that fall clearly behind, and measures
concurrency 1, 2, 4, 8, and 12 on the way. It stops dispatching after `max_wall_seconds` and ends
`partial` (exit status 4); `resume` continues it for another budget from the trial log, and
`ladder-report` works on a partial job, so a sweep can be accumulated over several sessions:

```bash
eval/.venv/bin/python -m ninfer_eval resume --run eval/runs/<run-id>
```

The report prints, per arm, accuracy with a 95% interval, the paired difference against the
reference arm, tokens per trial, draft acceptance, and an estimate of items solved per hour; the
recommended temperature; each family's cost and the level the model solves half the time;
accuracy at each level, with a flag on a family whose levels are not a ladder; and the
performance windows. It is also written to `<job>/report/report.md` and `report.json`.

To compare p-less with the production sampler, and to spend a long unattended session well, use
a per-model campaign configuration: [`configs/ladder-qwen3_8_27b.yaml`](configs/ladder-qwen3_8_27b.yaml)
pins the levels a placement found and defines a `pless` suite (the temperature sweep, with
greedy decoding as one arm), a `preset` suite (the registered preset's truncation at the model
card's temperature), and a `reference` suite (the same items on llama.cpp with the model card's
sampler). The sampler mode is a server flag and llama.cpp is another server, so the suites run
against separate server processes. They share the seed, levels, item count, and round size, so
they issue the same items in the same order and the report pairs them item by item. A family
the configuration leaves without levels is placed by the `pless` suite, and the other suites
then run from copies of the configuration pinned to those levels.
[`run_ladder_campaign.sh`](run_ladder_campaign.sh) runs them and writes the joined report:

```bash
NINFER_ARTIFACT=models/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  eval/run_ladder_campaign.sh --config eval/configs/ladder-qwen3_8_27b.yaml --hours 9
```

It starts the server for each phase and ends the phase when its suite has run all its items or,
by SIGINT, at its share of the time (60% of `--hours` to the p-less sweep unless `--pless-share`
says otherwise). Every job stays resumable: a cancelled job keeps its trial log and its
performance windows, and `resume` continues it against a server in the same mode.
`NINFER_SERVE` replaces the server command, for example with a `docker run` wrapper, and
`NINFER_SERVE_FLAGS` the flags both NInfer phases share.

`--reference-hours H` adds the `reference` phase after the two NInfer phases, for at most that
long. `REFERENCE_SERVE` is the complete command of the other server, which must serve OpenAI
Chat Completions and `/health` on port 18080 and stay in the foreground:

```bash
REFERENCE_SERVE="llama-server -m Qwen3.8-27B-NVFP4-MTP-Q8attn.gguf --port 18080 --jinja \
  --reasoning-format deepseek -ngl 999 --parallel 12 --ctx-size 98304 \
  --spec-type draft-mtp --spec-draft-n-max 3" \
NINFER_ARTIFACT=models/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  eval/run_ladder_campaign.sh --config eval/configs/ladder-qwen3_8_27b.yaml \
    --hours 3.5 --pless-share 0.75 --reference-hours 1.75
```

A llama.cpp job caps reasoning with `reasoning_budget_tokens`, its counterpart of
`thinking_token_budget`. The report takes a request's decode rate and draft acceptance from
llama.cpp's `timings` block; llama.cpp does not count reasoning tokens, so those columns are
empty for it, and its performance windows hold the client-side rate only.

The manual equivalent of the NInfer phases is a `run` of the `pless` suite, then:

```bash
eval/.venv/bin/python -m ninfer_eval ladder-pin --config eval/configs/ladder-qwen3_8_27b.yaml \
  --suite preset --from-run eval/runs/<pless-run> --output preset-config.yaml
eval/.venv/bin/python -m ninfer_eval run --config preset-config.yaml --suite preset
eval/.venv/bin/python -m ninfer_eval ladder-report \
  --run pless=eval/runs/<pless-run> --run preset=eval/runs/<preset-run> --baseline pless:t15
```

`ladder-pin` writes a copy of the configuration in which every family the suite leaves to
placement carries the levels the given job ran.

A campaign that must stop between temperatures runs one job per temperature instead, each from
its own suite: [`configs/ladder-deepseek_v4_1_flash.yaml`](configs/ladder-deepseek_v4_1_flash.yaml)
has one suite per temperature for DeepSeek-V4.1-Flash, whose `t15` suite places the families and
whose other suites run from copies `ladder-pin` pins to its levels.
[`configs/ladder-qwen3_8_flash_next-low.yaml`](configs/ladder-qwen3_8_flash_next-low.yaml) adds
lower temperatures to the Qwen3.8-Flash-Next sweep of 2026-12-05 at its pinned levels. The report
ranks such jobs as one sweep:

```bash
eval/.venv/bin/python -m ninfer_eval ladder-report --joint-sweep --baseline t15:t15 \
  --run t15=eval/runs/<t15-run> --run greedy=eval/runs/<greedy-run> --run t10=eval/runs/<t10-run>
```

Two models are compared the same way: one job per model, joined by `ladder-report`. Jobs with
the same seed and levels share their items and get a paired difference; jobs placed at different
levels are compared through the ladder position, the level each solves half the time.

A `ladder` job is configured under `backend_args`:

| Field | Meaning | Default |
|---|---|---|
| `families` | task families by name; a procedural family takes `levels` (a list, or placement when omitted) and `items`; any other name with a `path` is an external JSON Lines question set | required |
| `arms` | sampler settings to compare: an `id` plus request fields (`temperature`, `top_p`, `top_k`, `max_tokens`, penalties, `extra_body`) over the job's `generation` block | required |
| `reference_arm` | arm used for placement and as the report baseline | first arm |
| `items_per_family` | main-stage items per procedural family | `120` |
| `seed` | suite seed for items and per-trial sampling seeds | `0` |
| `placement` | `items_per_level`, `probe_levels`, `band`, `max_levels`, `max_rounds` | 6, `[1,3,5,7,9,11]`, `[0.25,0.75]`, 4, 3 |
| `racing` | `enabled`, `round_items`, `drop_probability`, `min_rounds`, `protect`; `round_items` also fixes the item order with racing off | off, 20, 0.02, 2, none |
| `performance` | `concurrency` steps below the job's own, `window_seconds`, `settle_seconds` | none, 90, 15 |
| `max_wall_seconds` | time budget of one invocation | unlimited |

The job's `max_concurrency` (or the target's) is the client concurrency and must not exceed the
server's `--max-concurrency`; the job checks this against `/metrics.json` before its first
request. `generation.extra_body` carries server extensions such as `thinking_token_budget`,
which bounds the cost of a trial. A request body the server rejects fails the job at once with
the server's message.

An external set is one JSON object per line with `prompt`, `answer`, and optionally `id` and
`type` (`integer` by default, `number`, `choice`, or `text`); the answer-line instruction is
appended to each prompt:

```yaml
families:
  mult: {}
  competition: {path: data/competition.jsonl}
```

Inspect generated items and their reference answers without a server:

```bash
eval/.venv/bin/python -m ninfer_eval ladder-items --family hampath --level 4 --count 2
```

Each job directory holds `trials.jsonl` (one row per trial: item, arm, seed, correctness, parsed
answer, token counts, per-request server statistics, and the transcript under the configured
sample retention), `spec.json`, `server.json` (the server's reported configuration, including
its sampler mode), `placement.json`, `racing.json`, and `windows.json`.

## Adding Evaluations

An ordinary EvalScope dataset needs only another configured job:

```yaml
- id: new_dataset
  backend: evalscope
  dataset: evalscope_dataset_name
  target: model_api
  generation:
    temperature: 0
  backend_args:
    subset_list: [subset_name]
```

An evaluator that does not use EvalScope implements the four-method backend protocol in
`ninfer_eval/backends/base.py`, registers one stable name in `backends/registry.py`, retains its raw
artifacts, and returns the normalized `DatasetResult`. The coordinator and summary writer do not
need benchmark-specific changes.

## Exit Status

| Code | Meaning |
|---:|---|
| 0 | completed successfully, or status query for an active run |
| 2 | invalid configuration or missing configured secret |
| 3 | missing/incompatible backend dependency |
| 4 | partial evaluation |
| 5 | failed evaluation or missing run artifact |
| 6 | cancelled evaluation |

## Verification

```bash
PYTHONPATH=eval eval/.venv/bin/python -m py_compile $(rg --files eval/ninfer_eval -g '*.py')
PYTHONPATH=eval eval/.venv/bin/python -m unittest discover -s eval/tests -p 'test_*.py'
PYTHONPATH=eval eval/.venv/bin/python -m ninfer_eval run \
  --config eval/configs/mock-suite.yaml --suite all
```
