# Ladder benchmark: sampler and model quality at low GPU cost

The ladder benchmark is the repository's instrument for three questions that the public
benchmarks answer too expensively on one GPU:

1. Which p-less temperature is best for a given model?
2. Does p-less at that temperature beat the model-card sampler preset on the same model?
3. How much stronger is one model than another, on a scale that has no ceiling?

It also reports throughput at each client concurrency from the same run, because the trials that
measure quality are the load. Commands are in [`eval/README.md`](../../eval/README.md#ladder-benchmark);
the implementation is `eval/ninfer_eval/ladder/` behind the `ladder` evaluation backend.

## Why the earlier approach could not answer these questions

The September AIME25/AIME26 sweep (`eval/configs/qwen3_8_27b_p_less_aime_temp.yaml`, Qwen3.8-27B,
concurrency 1) is the reference point:

| Quantity | Measured |
|---|---|
| Generations per sampler | 240 (60 problems × 4 temperatures) |
| Mean completion tokens, p-less | 21,596 per problem |
| Wall time, p-less | 7.35 h, about 33 generations per hour |
| P-less accuracy by temperature | 96.7%, 96.7%, 96.7%, 100% (58 to 60 of 60) |

Three things make that unusable for choosing a temperature:

- **Ceiling.** At 97% accuracy an arm can differ from another by two problems. The outcome
  variance `p(1-p)` is 0.03 where a half-solved item has 0.25, so each generation carries about
  an eighth of the information it could.
- **Sample size.** Sixty problems per arm give a standard error of 2.3 percentage points at 97%
  and 6.5 at 50%. Sampler effects on a competent model are a few points; they are not resolvable.
- **Tokens per outcome.** One binary outcome cost 21.6K generated tokens at about 196 tokens/s.

The only difference that sweep could establish is the gross one: the production sampler
collapses at T=2 and p-less does not.

Agentic suites have the same arithmetic with larger constants. Aider Polyglot has 225 exercises:
at 60% accuracy the standard error of one full run is 3.3 points, so two samplers must differ by
more than 9 points to be separated by one run each, and four of its six languages compile before
they test. A Terminal-Bench task spends tens of thousands of generated tokens and minutes of
container time per binary outcome. Both remain useful as occasional end-to-end checks between
models, whose differences are large; neither can tune a sampler on one GPU.

## Cost model

The quantity to maximize is statistical information per GPU-second. For a paired comparison of
two arms on `n` shared items solved with probability near `p`, the standard error of the
accuracy difference is about `sqrt(2 p (1-p) / n)`, and a shift of `d` on the logit scale moves
accuracy by `d p (1-p)`. The signal-to-noise ratio of a run is therefore proportional to

```text
sqrt( n · p(1-p) ),   with   n = GPU-seconds × aggregate tokens/s ÷ tokens per trial.
```

Each factor is a design lever:

| Lever | Mechanism | Effect |
|---|---|---|
| Tokens per trial | exact-answer tasks under one reasoning cap, which bounds a trial | a few thousand tokens instead of 21.6K |
| `p(1-p)` | placement puts every family where the model solves about half the items | up to 0.25 instead of 0.03 |
| Aggregate tokens/s | the job drives every server lane | C12 aggregate instead of the C1 rate |
| Wasted trials | racing stops arms that are clearly behind | budget goes to the arms still in contention |
| Idle time | no compile, test, container, or download step; grading is a string check | the GPU never waits on the harness |

Measured on Qwen3.8-27B NVFP4 with DFlash2 ([Measured results](#measured-results)): a trial at
the placed levels costs about 3,750 output tokens under a 4,096-token reasoning cap, and twelve
lanes decode 1,405 tokens/s, which is about 1,350 trials per hour, each from an item solved
about half the time. The AIME sweep produced 33 outcomes per hour, each from an item solved 97%
of the time.

Required items per arm for a paired comparison at `p` near 0.5, 5% two-sided, 80% power, are
`3.92 / Δ²`:

| Difference to detect | Items per arm |
|---:|---:|
| 10 points | 392 |
| 5 points | 1,568 |
| 3 points | 4,356 |
| 2 points | 9,800 |

No design removes this law. At about 1,350 trials per hour, a two-hour session gives five arms
about five hundred shared items each, which separates arms that differ by roughly eight points
or more; a three-point question between two arms is about six and a half hours. The job is resumable so
that precision can be bought in sessions, and racing concentrates the later sessions on the arms
still in contention.

Token cost is resolved far sooner than accuracy, because it is a continuous quantity measured
on every trial: sixteen shared items already put the paired token ratio of two arms within
±16%, and a few hundred put it within a few percent. A sampler setting that reaches the same
answers with less reasoning shows up there first. Halving the reasoning cap roughly doubles the
trial rate and places every family lower; it is the main cost setting.

## Tasks

Every item is generated from a seed, has an answer that a few lines of Python verify, and
belongs to a family whose difficulty is one integer level with no upper bound.

| Family | Kind | Task | Level `L` sets | Answer check |
|---|---|---|---|---|
| `trace` | precision | return value of a generated Python loop of modular arithmetic | `2L` iterations | equals the interpreter's result for the displayed source |
| `mult` | precision | exact product of a long integer and a six-digit integer | `3(L+1)` digits in the long operand | integer equality |
| `hampath` | search | visit every station once along listed links, with as many decoy links as path links | `5+L` stations | any valid route |
| `subset` | search | choose listed numbers that sum to a target; the number range doubles with each added number, so about one subset works | `4+L` numbers | any subset with that sum |
| `sat` | search | switch setting satisfying planted three-condition rules, four rules per switch | `3+L` switches | any satisfying setting |

The two kinds are expected to pull a sampler in opposite directions, and that is why both are
present. A precision family is a long chain of exact steps in which one wrong token is fatal or
costs a correction: it should punish a sampler that admits unlikely tokens. A search family has
many dead ends and rewards abandoning one and trying something different: it should punish a
sampler that repeats itself. A suite of only precision tasks could always prefer the lowest
temperature, and a suite of only search tasks an arbitrarily high one. Whether the two kinds do
separate temperatures is what the first sweeps measure; the per-family columns of the report
show it. Accuracy is the mean over families of the per-family accuracy, so no family dominates
through its item count.

The search families accept any correct answer rather than a single reference, so the checker
verifies the proposed route, subset, or setting directly. The planted construction guarantees a
solution exists without the generator having to search for one, which keeps generation at
microseconds per item.

`mult` counts its work in three-digit groups, because that is how the model multiplies: it
splits each operand into groups of three digits and sums the partial products. A level adds
one whole group to the long operand and the other operand stays at two groups, so every level
adds two partial products. The first definition, two operands of `L+1` digits, was not a ladder
(campaign of 2026-11-23): 17-digit and 18-digit operands are both six groups, and with that
method the model was right 81% and 82% of the time; a split into six-digit chunks was right 7%
of the time at 17 digits and 37% at 18, which divide evenly, so the higher level was the easier
one; and seven groups per operand, 49 partial products against 36, were solved twice in twelve
placement trials and longer operands never. Work that grows with the square of the level
leaves a fixed budget between two levels.

### What a failure is

A first probe of Qwen3.8-27B (p-less, T=1.5, up to 10,240 output tokens, 2026-11-22) showed
that on this model a failure is rarely a slip. Of 108 probed precision and path items it
answered one wrongly and ran out of tokens on two; what rose with the level was the reasoning
it spent (`mult` then multiplied two `L+1`-digit operands):

| Family | Level | Size | Solved | Mean output tokens |
|---|---:|---|---:|---:|
| `mult` | 7 | 8-digit operands | 6/6 | 1,540 |
| `mult` | 9 | 10-digit operands | 6/6 | 3,235 |
| `mult` | 11 | 12-digit operands | 4/6 | 7,881 (both failures ran out of tokens) |
| `trace` | 7 | 14 iterations | 6/6 | 2,320 |
| `trace` | 11 | 22 iterations | 6/6 | 5,620 |
| `hampath` | 9 | 14 stations | 6/6 | 1,990 |
| `hampath` | 11 | 16 stations | 6/6 | 3,034 |

The quantity the benchmark measures is therefore **problems solved within a fixed reasoning
budget**. A sampler setting moves it in three ways: a slip that corrupts a chain, the length of
the reasoning a correct chain takes, and how quickly a search stops repeating dead ends. All
three are costs a user pays, and the report separates them: accuracy, the share of trials whose
reasoning reached the cap, and the paired token ratio between arms.

It also fixes the admission rule for a family: its reasoning cost must rise with its level.
An expression-building family (reach a target from listed numbers) was probed and rejected for
failing it: with more numbers there are more ways to reach the target, and eleven-number items
were solved more often and more cheaply than seven-number ones.

Replies end with one `ANSWER:` line; grading reads only that line of the content channel. A
reply without it is a format failure, counted as incorrect and reported separately, since
failing to produce the requested format is itself a sampler outcome.

An external exact-answer question set (JSON Lines of `prompt`, `answer`, and an answer `type`)
runs as an additional family under the same arms and statistics. This is the route for public
anchors such as competition mathematics or multiple choice; their data stays out of the
repository. An external set has no ladder, so it can saturate like any fixed benchmark.

### What the suite does not measure

Tool use, multi-turn agent behavior, long-context retrieval, vision, and free-form writing
quality are outside it. The claim it supports is about reasoning accuracy per token under a
sampler setting. End-to-end confirmation of a chosen setting on an agentic or public benchmark
remains a separate, occasional run; the existing EvalScope suites serve that purpose and should
be driven at full server concurrency.

## Placement

Before the main stage, the reference arm probes each family at levels 1, 3, 5, 7, 9, and 11 with
six items per level, extends upward while it still solves at least half the items at the highest
probed level, then doubles the items on the four levels around the estimated 50% level. A
two-parameter logistic fit of success against level gives the level solved half the time, and
the main stage uses up to four integer levels whose fitted success probability lies in
`[0.25, 0.75]`.

Placement is what removes the ceiling. A stronger or more economical model is placed higher on
the same ladder instead of scoring 100%, and the level solved half the time is the model's score
on that family. It also makes the reasoning cap the cost setting of the benchmark: a trial at
the placed level costs somewhat less than the cap, a smaller cap places the model lower, and its
items still sit where an outcome is informative. Scores are comparable only between jobs that
share the cap, so the cap is part of a published result.

Placement costs about 70 trials per family. A job with explicit `levels` skips it, which is how
a second server process is run on exactly the items of the first.

## Arms, seeds, and racing

An arm is a named set of request-body fields; temperature is the usual one. All arms of a job
run against one server process and are interleaved: every item is issued to every arm, and the
item order and the per-item arm order are shuffled, so no arm is confounded with position in the
run or with a concurrency step. The sampling seed of a trial is a hash of the suite seed, the
item, and the arm, so a trial is reproducible and a resumed job repeats nothing.

The sampler mode is not an arm, because p-less is a server flag. A p-less job and a
`--no-p-less-sampling` job are separate jobs on the same pinned items, joined by the report on
item identity; the join is refused if an item's text differs between the jobs. Items are issued
in rounds whose order depends only on the seed, the levels, and the round size, so two such
jobs work through the same items in the same order and whatever each completes overlaps.
`eval/run_ladder_campaign.sh` runs the pair unattended, one server process per phase.

With racing enabled, items are issued in rounds. When a round completes, each unprotected arm is
compared with the current leader on the items both ran, and an arm whose bootstrap probability
of beating the leader is below 2% receives no further trials. Dispatch never waits for the
decision. The rule is a budget heuristic, not a test with a controlled error rate; the report
recomputes every interval from all trials, and the reference arm and the leader are never
dropped.

## Performance by concurrency

The job is a closed loop of worker threads, each holding at most one request, so the number of
admitted workers is the client concurrency. During the main stage it steps upward through the
configured levels and reads the server's `/metrics.json` counters at each window boundary.

| Reported | Source |
|---|---|
| decode tokens/s | `scheduler.committed_decode_tokens` difference over the window |
| batch rows | `decode_row_rounds / decode_rounds`; equals the concurrency when every lane is busy |
| tokens per request-round | committed decode tokens per row-round, the speculative yield |
| draft acceptance | `speculative.accepted_tokens / draft_tokens` |
| request decode tokens/s, TTFT | per-request `usage` statistics of the requests finished in the window |

Each lower step is held for a fixed window; the final step, the job's full concurrency, stays
open until the trial supply ends, so nearly all trials run at full aggregate throughput and the
lower steps cost a few minutes in total. The trials that keep the server busy during a window
are ordinary benchmark trials, so the measurement generates nothing of its own.

These rates describe a mixed reasoning workload with prompt prefill and natural stops. They are
not the synchronized decode-only waves of [`docs/performance.md`](../performance.md) and are not
comparable with them number for number. The steps are client concurrency against one server
started with its maximum lane count; a server started with fewer lanes holds fewer graphs and a
different KV split, which the README measurement covers. `ninfer-serve` admits at most 12
requests, so there is no C16 step.

A batch mixes arms, so a window's aggregate rate is not attributable to one temperature. The
per-arm speed figures are the draft acceptance and the per-request decode rate of that arm's own
requests; the report multiplies the latter by the lane count to estimate what the server would
solve per hour running that arm alone.

## Report and recommendation

`ninfer-eval ladder-report` computes, from the trial logs of one or more jobs:

- per-arm accuracy with a bootstrap interval over items, stratified by family;
- the paired difference of every arm against a baseline arm, on shared items only;
- per-arm cost: output and reasoning tokens, format failures, truncation, draft acceptance;
- per-family cost for the baseline arm, including the share of trials that hit the reasoning cap;
- the ladder position of every arm on every family;
- per-arm accuracy at each level, with a flag on any family in which a level is solved more
  often than the level below it by more than 2.58 standard errors of the item means, which
  means those levels are not a ladder;
- the performance windows.

For a temperature sweep it recommends an arm by a fixed rule. The best arm is the one with the
highest accuracy. Racing leaves an eliminated arm with the early items only, so every other
comparison between arms uses the paired difference to the best arm on the items both ran. An arm
leaves the plateau only when its paired 95% interval against the best lies wholly below zero and
its estimated deficit exceeds `delta` (default two points); arms the trials cannot separate from
the best, and arms behind by less than `delta`, stay. The recommendation is the plateau arm that
solves the most items per hour. When accuracy cannot separate temperatures, the choice therefore
falls to the one that is cheaper to run, and the table shows exactly which arms were inseparable
and by how much. P(best) is the share of bootstrap draws in which an arm's paired difference to
the best arm is the largest.

When the best arm lies strictly inside the sweep, a quadratic fit of those paired differences
against log temperature is reported as a guide to where another arm should be placed; it is an
interpolation, not a measurement. When the best arm has the lowest or highest temperature of the
sweep, accuracy was not seen to fall on that side, so the report names the open end and fits no
curve.

A ladder position is located only between the lowest and highest level the arm ran. An estimate
or interval end beyond them is clamped to that level and printed as `≤L` or `≥L`: the trials
bound it without locating it, and the levels need to move before the position is a score.

## Choosing the temperature without the user

The model-card temperature does not transfer, because it was chosen for top-p/top-k truncation.
Under p-less the admitted set is `p_v ≥ max(L·exp(-2ε/T), 1/M)`, which is a single token wherever
the model is confident, so temperature acts only at genuine choice points and the useful range is
both wider and model-specific.

**Stage 1: a registered default per model.** The sweep above produces one temperature per
registered identity and prompt mode. `resolve_sampling` currently takes the p-less default from a
literal `1.5`; the value belongs in the model's registered `SamplingPreset`, next to the
production preset, so a user of any registered model gets its measured temperature without
setting anything. This needs the sweep results for Qwen3.8-27B and Qwen3.8-Flash-Next and is the
recommended path for every model added later: one sweep, one registered number.

**Stage 2: decide whether a label-free rule exists.** A rule that sets the temperature from the
model's own distributions would remove the per-model sweep. Whether one exists is an empirical
question, and the benchmark is what can answer it. The candidates are invariants that might take
the same value at the best temperature of every model:

| Candidate | Statistic at the best temperature |
|---|---|
| Non-greedy rate | share of sampled tokens that are not the argmax |
| Choice-point width | mean admitted-set size over steps that admit more than one token |
| Retained entropy | mean entropy of the truncated, tempered distribution |
| Calibration scale | best temperature divided by the NLL-optimal temperature on a reference corpus (`tools/ppl`) |

Testing them needs per-request sampler statistics over reasoning tokens, which the server does
not expose: `logprobs` covers the content channel only. The prerequisite is a small engine
addition, a per-request count of sampled steps, multi-token steps, non-argmax picks, and summed
admitted-set size and entropy, reported in the vendor usage block. The ladder trial log then
carries the statistic for every arm, and the test is direct: find the best temperature of two
models by sweep, and check whether a candidate's value at one model's optimum predicts the other
model's optimum to within its plateau. Qwen 4 27B and Qwen 4 Flash are the held-out models.

**Stage 3, only if a candidate survives.** The controller is one line: the engine adjusts the
temperature toward the invariant's target, `T ← T · exp(η (target − observed))`, per request or
per process, bounded to the valid range. It is not built until Stage 2 shows a target that
transfers, because a controller locked to a statistic that does not track quality would be worse
than a measured constant.

## Measured results

In the results dated 2026-11-22 and 2026-11-23, `mult` multiplied two integers of `L+1` digits
each. Their `mult` levels are levels of that definition, not of the current family.

### Qwen3.8-27B NVFP4 with DFlash2, placement and throughput (2026-11-22)

Target `qwen3.8-27b/nvfp4`, artifact `qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer`, RTX 5090, build
`b798f447`, `ninfer-serve --max-context 16384 --kv-capacity auto --kv-dtype nvfp4
--max-concurrency 12 --spec dflash --draft-tokens 7 --adaptive-draft --lm-head-draft`, p-less
T=1.5, `thinking_token_budget: 4096`, `max_tokens: 5120`.

Placement (about 470 trials and 19 minutes for the five families):

| Family | Level at 50% | Levels | Size at the 50% level |
|---|---:|---|---|
| `trace` | 20.5 | 15, 18, 21, 24 | about 41 loop iterations |
| `mult` | 16.3 | 16, 17 | 17-digit operands |
| `hampath` | 16.4 | 12, 15, 18, 21 | about 21 stations |
| `subset` | 7.1 | 7, 8 | 11 numbers |
| `sat` | 5.8 | 4, 5, 6, 7 | about 9 switches |

The 100 main-stage items that followed were solved 54% of the time (40% to 65% by family), so
the placed levels sit where intended. A trial there costs 3,754 output tokens on average.

The enforced cap is softer than a token limit. The model usually finishes a computation well
inside 4,096 reasoning tokens and spends the rest checking it, so a capped trial often still
answers correctly: 16-digit by 16-digit products were right 11 times in 12 with every one of
them capped. An earlier probe on an October build that accepted the cap without enforcing it,
with a 4,608-token limit instead, placed the same model near 11-digit operands and 20 loop
iterations: there a trial that reached the limit was cut off without an answer, and 179 of its
189 failures were such cut-offs. Placement therefore belongs to a build and a cap, and levels
are re-placed when either changes.

Performance windows of the same job (30 s each below twelve lanes, 146 s at twelve):

| Concurrency | Decode tokens/s | Batch rows | Tokens per request-round | Draft acceptance | TTFT ms p50 / p90 |
|---:|---:|---:|---:|---:|---:|
| 1 | 407.2 | 1.00 | 6.02 | 72.6% | 35 / 36 |
| 2 | 547.9 | 2.00 | 4.49 | 62.3% | 52 / 84 |
| 4 | 1,009.4 | 3.99 | 5.13 | 54.8% | 53 / 63 |
| 8 | 1,278.6 | 7.99 | 3.40 | 77.5% | 67 / 120 |
| 12 | 1,404.7 | 11.99 | 3.41 | 79.9% | 63 / 103 |

At twelve lanes that is about 1,350 trials per hour. The lower windows are short and hold few
requests; the campaign measures each step for 90 s.

### Campaign design for one night

[`eval/configs/ladder-qwen3_8_27b.yaml`](../../eval/configs/ladder-qwen3_8_27b.yaml) pins those
levels for `eval/run_ladder_campaign.sh`, except for `mult`, which has no measured placement
under its current definition: the p-less phase places it with its reference arm, and the script
runs the production phase from a copy of the configuration that `ninfer-eval ladder-pin` pins
to the levels the p-less phase ran, so both phases issue the same items. The p-less phase takes
60% of the time with five arms: greedy decoding and T = 1.0, 1.5, 1.75, 2.0. The
production-sampler phase takes 40% with three: the registered preset's truncation (top-p 0.95,
top-k 20) at T = 0.3, 0.6, 1.0. Nine hours give about 7,000 p-less and 4,800 production trials,
which resolves accuracy differences of about four points between arms that run the whole night
and token ratios within a few percent. The campaign of 2026-11-23 ran this design with
T = 0.7 in place of 1.75 and with the registered preset's T = 2.0 and T = 1.5 in place of 0.3.

### Qwen3.8-27B NVFP4 with DFlash2, p-less against the conventional sampler (2026-11-23)

The same target, artifact, build, server flags, levels, and cap as the placement above, run for
nine hours by `eval/run_ladder_campaign.sh --hours 9`; the production-sampler server adds
`--no-p-less-sampling`. The p-less phase completed 7,181 trials and the production phase 4,439,
with no failed trial. Report: `ninfer-eval ladder-report` over the two runs, 1,000 bootstrap
replicates.

| Sampler | T | Items | Accuracy (95% interval) | No answer | Output tokens | Draft acceptance | Request tokens/s | Solved per hour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| p-less | greedy | 2,058 | 56.8% [54.8%, 58.9%] | 1.6% | 3,767 | 79.9% | 123.0 | 801 |
| p-less | 0.7 | 703 | 53.6% [50.1%, 57.4%] | 0.6% | 3,774 | 79.0% | 122.5 | 752 |
| p-less | 1.0 | 2,058 | 56.1% [53.8%, 58.2%] | 2.3% | 3,757 | 79.4% | 122.7 | 791 |
| p-less | 1.5 | 2,059 | 56.0% [53.9%, 58.2%] | 4.7% | 3,795 | 78.8% | 122.1 | 778 |
| p-less | 2.0 | 303 | 44.2% [39.0%, 49.7%] | 18.2% | 4,004 | 74.3% | 118.2 | 564 |
| top-p 0.95, top-k 20 | 0.6 | 2,725 | 52.6% [50.8%, 54.4%] | 2.5% | 3,779 | 78.9% | 121.9 | 733 |
| top-p 0.95, top-k 20 | 1.0 | 1,105 | 47.7% [44.9%, 50.8%] | 6.2% | 3,845 | 76.2% | 119.5 | 640 |
| top-p 0.95, top-k 20 | 1.5 | 304 | 24.1% [19.0%, 28.7%] | 21.1% | 4,170 | 67.7% | 111.8 | 278 |
| top-p 0.95, top-k 20 (registered preset) | 2.0 | 305 | 1.7% [0.4%, 3.1%] | 59.7% | 4,479 | 46.3% | 87.9 | 14 |

Accuracy is the mean over the five families. Request tokens/s is one request's decode rate with
all twelve lanes busy; solved per hour is the report's estimate for twelve lanes running that
arm alone. The arms with about 300, 700, and 1,100 items were eliminated by racing and ran the
early items only, so their accuracies are not comparable with the full arms' except through the
paired differences below.

Paired differences on shared items (percentage points, 95% interval):

| Arm | Against | Shared items | Accuracy difference | Output-token ratio |
|---|---|---:|---:|---:|
| p-less greedy | top-p/top-k T=0.6 | 2,058 | +4.5 [+2.0, +7.0] | 0.993 [0.984, 1.001] |
| p-less T=1.0 | top-p/top-k T=0.6 | 2,058 | +3.8 [+1.2, +6.4] | 0.990 [0.981, 0.999] |
| p-less T=1.5 | top-p/top-k T=0.6 | 2,059 | +3.7 [+1.2, +6.1] | 1.000 [0.991, 1.010] |
| p-less greedy | p-less T=1.5 | 2,058 | +0.8 [-1.7, +3.3] | 0.993 [0.983, 1.002] |
| p-less T=1.0 | p-less T=1.5 | 2,058 | +0.1 [-2.3, +2.5] | 0.990 [0.981, 0.999] |
| p-less T=0.7 | p-less T=1.5 | 703 | -2.3 [-6.5, +1.9] | 0.993 [0.976, 1.009] |
| p-less T=2.0 | p-less T=1.5 | 303 | -11.2 [-18.3, -4.1] | 1.053 [1.026, 1.082] |

Accuracy by family for the arms that ran every item:

| Sampler | `hampath` | `mult` | `sat` | `subset` | `trace` |
|---|---:|---:|---:|---:|---:|
| p-less greedy | 60.8% | 66.9% | 58.5% | 53.4% | 44.2% |
| p-less T=1.0 | 56.4% | 61.6% | 58.3% | 56.1% | 47.8% |
| p-less T=1.5 | 58.2% | 59.0% | 57.7% | 56.4% | 48.8% |
| top-p/top-k T=0.6 | 52.0% | 54.2% | 58.1% | 56.3% | 42.3% |

What the campaign establishes:

- P-less at its default T=1.5 is 3.7 points more accurate than the best production-sampler arm
  at the same output-token cost and the same speed. The gain is in `hampath`, `mult`, and
  `trace`; `sat` and `subset` are level.
- P-less accuracy is flat from greedy decoding to T=1.5: the three full arms lie within one
  point of each other, and their paired intervals are about ±2.5 points wide. It falls by T=2.0.
  No arm lies between 1.5 and 2.0, so the default is the highest temperature known to be on the
  plateau, and the rate of trials without an answer already rises there.
- The production sampler loses accuracy and draft acceptance with every step up in temperature
  and is unusable at its registered T=2.0 on these tasks. P-less holds 79% draft acceptance to
  T=1.5, so its speed does not depend on the temperature in that range.
- Within p-less, greedy decoding leads T=1.5 on `mult` by 7.9 points [+1.4, +14.1] and trails
  it on `trace` by 4.6 [-9.5, +0.2], paired within each family. Neither interval is corrected
  for the five families, so the precision and search kinds are not shown to prefer different
  temperatures.

What it does not establish:

- The best production-sampler arm is its lowest temperature, so that sweep is open at the low
  end and the gap to a lower temperature is not measured. Greedy decoding, which is the limit of
  both samplers, is already 4.5 points above T=0.6.
- About three trials in four reach the reasoning cap in every arm. In `hampath`, `sat`, and
  `subset` the trials that do not are solved 99% to 100% of the time by every full arm; `trace`
  has about a dozen such trials per arm and `mult` none. The accuracy differences are therefore
  differences in the answer given after the forced reasoning close. `mult` is solved more often
  at level 17 than at 16, so it has no ladder position at these levels; [Tasks](#tasks) gives
  the cause and the definition that replaced it.
- The T=0.7 elimination is not evidence against T=0.7. It was dropped at round 7 against T=1.0,
  which scored 59.2% on those 703 items and 56.1% over the run; greedy decoding scored 54.0% on
  the same items, against 53.6% for T=0.7.

The capped share is not a setting to reduce. A search trial that ends before the cap is solved,
so at a level solved half the time about half the trials are capped by construction, and on
`mult` and `trace` the model keeps checking a finished computation until the cap closes it. Of
the 3.7 points between p-less T=1.5 and the best production arm, 3.0 are trials solved at the
cap and 0.7 trials solved before it. The next campaign on this model adds a p-less arm near
T=1.75 and production-sampler arms below T=0.6; a second cap with re-placed levels would show
whether the ranking depends on the budget.

## Verification

`eval/tests/test_ladder_*.py` cover the graders against independently solved items, the
statistics against known values, and the backend end to end against a local stand-in server
with a planted difficulty curve and best temperature: placement recovers the planted level,
racing drops the planted losers, the report recommends the planted optimum, concurrency windows
match the stand-in's rate, a resumed job requests only missing trials, a pinned suite runs the
levels another job placed, and a rejected request body or an undersized server fails the job at
once.
