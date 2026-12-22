# Finding and repairing quantization damage in pruned low-bit MoE models

This guide is the reusable process for building a pruned, low-bit artifact of a large
mixture-of-experts model without breaking the behaviors that average metrics miss: stopping,
closing the reasoning block, starting tool calls, and not looping. It applies to any target
whose routed experts must be pruned or quantized to fit the device budget. The worked
instance for DeepSeek-V4.1-Flash 1214 is
[`plans/deepseek-1214-quantization-damage.md`](../../plans/deepseek-1214-quantization-damage.md).

## Why average metrics are not enough

Mean KL and top-1 agreement over calibration text are dominated by ordinary tokens. The damage
that users notice concentrates in a few rare decisions and a few rare tensors:

- **Turn control.** End-of-turn, think-close, tool-call start and final-answer start are a tiny
  fraction of positions. A build can match the full model on average and still fail to stop
  after its answer, keep deliberating in visible text, or run to the length cap.
- **Massive activations.** A few experts and a few weights create the outlier channel that
  attention uses as a sink on the first token. Pruning or clipping them collapses that
  activation, which changes attention everywhere without moving average KL much.
- **Usage-ranked selection is blind to both.** Counting router mass on calibration traffic ranks
  experts by how often they fire, not by what breaks without them.

Every protection below is therefore found by its own mechanism and verified against the
behaviour it is meant to preserve. A mechanistic signal is evidence only once restoring it is
shown to move that behaviour. For example, removing 52 confirmed super experts from
DeepSeek-V4.1-Flash collapsed the first-token peak by 98% but moved next-token KL no more than
a random expert set did.

## Process

The process starts from the failing behaviour and works back to the weights. Activation
screens (massive activations, super weights) generate hypotheses; a hypothesis enters the
protected set only when restoring it measurably moves the behavioural metric, or as a recorded
precautionary budget. Run in this order:

1. Formats and baseline (step 1 below), plus an engine check: the served batched log
   probabilities against single-sequence decoding on identical text.
2. **Decision-token metric.** Measure teacher-forced log P of each labelled decision token
   (stop, reasoning close, tool-call open) against the full-precision reference. For each
   decision class, take the mean absolute log-probability gap for each arm. Include a null arm
   that applies a one-ulp perturbation to the full reference to measure the chaos floor. Report
   held-out net recovery as `(|packed| − |arm|) / (|packed| − |null|)`, with a confidence interval
   from bootstrapping whole contexts. A class with zero gaps in every arm, such as a certain
   EOS, is uninformative. Do not interpret recovery if the packed gap does not exceed the null
   floor. Score continuations sampled from the **compressed** build, because the full model may
   never enter the failure state. Also record a continuous precursor, such as the per-row
   maximum probability of a masked control token in content. *Accept:* at least 20 contexts
   and 200 decision positions, with reasoning-channel log probabilities captured.
3. **Gap decomposition.** Before searching for individual experts, use separate arms to isolate
   the effect of restoring each component to source precision: dense tensors other than the
   head, the head itself, pruned experts, and the codecs of kept experts. Compare with the full
   and packed baselines in the same run. Always include a **pruned-at-source arm**: the pruned keep
   list with every remaining tensor at source precision. It separates pruning from quantization, which
   need different repairs, and the split differs by behaviour. In DeepSeek-V4.1-Flash one factual error
   was about 40% pruning, while reasoning aloud with thinking off came from quantization alone. The
   split depends on order: without a quantized-but-unpruned arm, any interaction counts as quantization.
   If component effects do not account for the gap within
   the null floor, report the residual rather than assuming they add independently. A component
   below the floor needs no further search. Add-backs of pruned records can address only the
   pruning share; a dominant kept-codec share calls for precision trades instead.
4. **Dominant-route census** over every recorded routing row, by token class and layer, before
   every freeze. *Accept:* no pruned expert holds more than half of a row's gate mass in any
   class with at least 10 rows; report the 99.9th percentile of displaced gate mass per class,
   and protect or justify each exception. This is cheap (CPU only, over existing route logs)
   and would have caught every missed first-token expert in the DeepSeek record.
5. **Behaviour-anchored attribution** from the packed state (attribution patching on the
   metric of item 2, then verified add-back) over routed records and every dense tensor class.
   *Accept:* restoring the verified set recovers at least 90% of the gap on the held-out half
   of the contexts; if the linear estimate and the measured add-back correlate below
   0.8, do not trust the estimate for the remainder.
6. **Activation screens as hypothesis generators** (steps 2 and 3 below). Use ‖Δ‖ / ‖update‖
   for both removal and quantization, on all positions, flagging above the 99.9th percentile of
   a random-route null instead of fixed 5%/10% thresholds, and report the top outlier channels,
   not only the maximum. Long-context and state-path coverage is part of this step: contexts
   beyond any attention window, tool-output boundaries, repeated delimiters, and, for
   index-selected attention, the overlap of the full and packed selected sets at decision
   positions.
7. **Validate or retire each mechanistic proxy** (for example the first-token peak). A proxy
   gates release only if patching it moves the item-2 metric beyond the noise floor, and its
   tolerance is the dose at which the metric leaves the floor. Otherwise it is reported, not
   gating.
8. Turn-control experts and calibration weighting (step 4 below), with the turn-control share
   of the importance mass decided by an A/B on the item-2 metric.
9. Keep and codec map, small tensors and byte trades (steps 5–7 below), scored on the decision
   metric first and mean KL second.
10. Gates (step 8 below), starting with correctness and the teacher-forced decision metric
    before the sampled incident screen.
11. **Completeness statement and stopping rule.** After protection, the residual gap of item 3
    is inside the noise floor on held-out contexts. The sampled incident screen covers at least
    10 contexts, with enough rows that the candidate's precursor rate has a 95% upper bound
    within the full model's bound plus a declared margin (0 events in 300 rows bounds a rate
    at 1%). State that the claim covers the measured decision classes, not all behaviour.

The numbered sections below describe the original steps, which items 1 and 6–10 reuse.

### 1. Establish the formats and the baseline

1. Record the source format of every tensor class (for example native MXFP4 experts, FP8
   attention, BF16 router, FP32 sinks). A source-format copy of a tensor is the lossless
   protection option and usually costs far less than a generic high-precision codec.
2. Record the shipped build's codec per tensor class and layer, read from the artifact itself.
3. Measure pruning damage and quantization damage separately on assistant-generated positions,
   split by role (reasoning, visible text, tool calls). Non-generated text (tool output, user
   and system messages) dominates all-position means and is not where behavior is decided.

### 2. Super experts (activation-based search)

1. Run the full model on varied inputs: the first token, delimiters, long contexts, other
   languages. Record per-layer residual peaks and each routed and shared expert's output on
   the outlier channels, gate-weighted and gate-free.
2. Nominate experts whose output on an outlier channel exceeds both a high percentile and a
   fixed fraction of the model-wide maximum. Include rows no usage-ranked selector owns,
   especially the first token.
3. Confirm causally: ablate the nominated set on a holdout and compare the per-layer peak
   against the full model, a random-expert control of equal size and a control matched for
   first-token exposure. Keep the set only if its removal collapses the peak and the controls
   do not.
4. Compare the confirmed set with every shipped build's keep list; a missing super expert
   explains a per-layer peak drop at the layer where it fires.
5. Screen every layer by **relative** contribution, not absolute size. Early-layer peaks are
   orders of magnitude smaller than late ones, so a model-wide threshold never nominates an
   early expert. Yet an early expert that raises its layer's peak by a quarter seeds
   everything the late chain amplifies. For each layer, record each route's share of that
   layer's own peak increase. Flag any route whose removal or quantization changes the layer
   peak by 5% or its own output norm by 10%.
6. Screen every token class where massive activations or attention sinks form, not only the
   first token: the first delimiters and newlines, and the chat-template control tokens (role
   markers, think-open, think-close, end-of-turn, tool-call markers). Include the content
   positions right after a think-close. Turn-control behavior depends on exactly these
   positions.
7. Attribute a peak deficit by swapping one component at a time between the full and packed
   model (routed experts, shared expert, attention, mixing, router, auxiliary memory), then
   confirm the fix counterfactually: re-run the packed model with only the proposed additions
   at source precision and check that the gate passes before re-freezing.

### 3. Super weights (weight-based search)

The activation search misses small early contributors that seed an outlier which later layers
amplify. Scan the stored weights directly:

1. For every down projection, attention output projection, shared expert and the output head,
   find single weights that are many times their row's RMS on the recorded outlier channels.
2. Decode each candidate's stored value in the shipped codec and report its error and whether
   it falls outside the block's representable range (clipped) or only on a coarse grid point.
3. Protect clipped candidates on outlier channels when the cost is small; a causal ablation is
   optional when protection costs less than the test.

### 4. Turn-control experts

1. Label the turn-control anchors in calibration traffic produced by the target model itself
   (end-of-turn, think-close, tool-call start, final-answer start, the stop/continue punctuation
   row) and their neighborhoods.
2. Rank experts by enrichment at those anchors, gate mass and saliency, on two audited halves.
   Keep an expert only where both halves agree under a predeclared bootstrap rule; report
   layers with too little evidence rather than guessing.
3. Include the turn-control rows with explicit weight in the importance matrix, so the
   quantizer fits the codes those decisions use.
4. Read the model's own probability at each turn decision before the frontend's mask is
   applied. A grammar or frontend mask can turn the model's intent into visible failure. For
   example, if the frontend forbids a second think-close, a model that "wants" to close
   reasoning after a complete answer keeps deliberating in visible text instead. Classify
   failures by mechanism (runaway to the length cap; visible deliberation after a stop;
   missing stop token). Find the decision token where the trajectory leaves a clean ending,
   and record whether it was a sampling near-tie or a confident wrong choice.
5. Measure the full model's own rate on the same incident panel (for example through its
   hosted API, if the owner allows sending that data). The full model is the oracle for
   which behaviors are compression damage. A failure mode the full model never shows is
   damage to repair in the weights. A frontend change that blocks it is a mitigation, not
   the fix.

### 5. Assemble the protected keep and codec map

1. Protected set = super experts + super-weight carriers + turn-control experts. Store them in
   their source format. Do not quantize them until production has shown no loop, stop or
   post-answer failures, and then only as a measured A/B.
2. Usage core: the existing usage-ranked keep. Add extras for secondary domains on top of the
   core within the byte budget; never swap out core or protected experts to make room.
3. Codec upgrades for unprotected tensors compete for the same bytes as extra experts; decide
   them with a byte-trade study (below), not by default.

### 6. Small tensors with outsized effect

Check each, cheapest first:

- **Output head special-token rows.** The rows for end-of-turn, think-open/close and tool-call
  tokens set the logits of exactly the decisions that fail. Keeping those rows exact costs
  kilobytes; compare against upgrading the whole head.
- **Token embedding.** One row is read per token, so precision costs no speed. If it lives in
  host memory it costs no VRAM either; store it in the source format.
- **Attention output projections** write directly into the residual stream; include them in the
  super-weight scan.
- **Shared experts** run on every token; scan them for outliers and upgrade only on evidence.
- **Already-safe classes.** Norms, router weights and biases, attention sinks, and any other
  small FP32/BF16 control tensors stay in their source format.
- **Auxiliary memories** (n-gram/Engram tables) are large and read per token; their precision
  changes I/O and cache hit rate, so measure quality and speed together.
- **KV precision of sink tokens** matters only where the runtime quantizes KV; check what the
  target's KV format actually stores before testing it.

### 7. Byte-trade study

With the protected set fixed, run paired arms against the full model on assistant positions and
separately on turn-control rows, each with a null arm as the noise floor: shared experts at a
higher codec, the output head at a higher codec, special-token head rows only, and routed-matrix
codec promotions. Spend remaining bytes where the measured damage per byte is largest.

### 8. Gates, in order

1. **Correctness:** artifact admission, exact source-format records, numerics against the
   reference, a served smoke. Seal the artifact, server binary and image identities; every
   later gate binds to them.
2. **Decision metric:** the held-out teacher-forced gap is inside the null floor for each
   informative decision class.
3. **Incident screen:** paired, one-host ABBA runs of the recorded failure contexts against the
   shipped build, under the production sampler, plus the loop trials. This is the gate that
   decides whether the build fixes what users saw.
4. **Mechanistic quality:** each layer's first-token peak within 10% of the full model, a
   protected-expert damage screen, and paired KL against the shipped build by domain and role,
   excluding rows produced by other models.
5. **Speed:** report; block only on gross regression unless speed is the deliverable.

Gate design lessons:

- Base incident-screen thresholds on the full model's rate, not only on the incumbent's. A
  rule such as "tool-call rate no lower than the incumbent's" misfires when the incumbent's
  extra calls are themselves unnecessary. Before treating a rate change as a regression,
  check whether the context needed the behavior.
- One replayed context, sampled many times, measures one decision point. Add contexts where
  the behavior is genuinely required before concluding about it in general.
- Check batched and speculative-verify logits against single-sequence decoding. Served
  traffic is batched, and a batch-shape effect can look like model damage.

## Rules that keep the evidence valid

- Compare arms only within a run. Changing the arm set can change batch shapes and regroup
  experts in batched MoE kernels, producing run-to-run variation on the scale of the null floor.
  Recompute both full and packed baselines in every run unless their outputs are verified
  bitwise equal.
- For in-run reference comparisons on a second device, require its per-probe gap drift against
  the primary to be no greater than the primary's own run-to-run drift on the same probes.
  Exact top-k or indexer-membership agreement is not a validity criterion for chaotic
  sparse-attention models. Validate dequantized weights on the device against a CPU oracle.
- Calibrate and score on the target model's own generated positions. Text another model wrote
  is context only; never count it as the target's behavior.
- **Test calibration coverage per behaviour mode**, before selection: thinking on and off, with and
  without tools, and each kind of text users send. Read the mode from the rendered tokens, not from a
  client label. A mode with no rows is unmeasured, and an average cannot show it.
- **Compare models only on byte-identical prompts.** Render both sides and compare tokens; equal token
  counts are strong evidence, not proof. Tool declarations, default effort, gateways that drop
  fields, and client-built briefs all differ silently. If prompts differ, score the exact local
  prompt on the reference model instead.
- **Count rows by kind, not only by workload:** prompt, reasoning, answer, tool call, control. Agent sessions are
  mostly prompt text, so importance and input captures can describe text that the served model never
  processes in its later layers. In DeepSeek-V4.1-Flash an encoder change removed more than half of the output error on
  such a capture and about 5% on unseen replies.
- **Judge an encoder on whole-expert output error and output length,** on held-out replies. Minimizing weight error alone can shrink
  the output of an expert.
- An optimizer that weights workloads must stop when one of them has no data. Dropping it silently
  gives a list that looks complete.
- **Label results as calculated or measured.** A speed from a placement model, a missed router share on unseen sessions and a fitted KL change are calculated;
  they do not replace a scored arm or a served gate. A speed model must include the cost of every additional format in a mixed call, and calls of mixed formats must be
  measured, not summed from single-format calls.
- **Uncalibrated limits for two placements.** A KL or top-1 limit that was calibrated for one placement fails by rounding when it compares two valid placements.
  On random tokens, top-1 is a coin toss. Compare three placements of one pack, with each lane and step counted once, and fail only when the largest pair KL is
  proven above 1.5 times the smallest or lane correlation exceeds 0.05; report top-1. The thresholds are chosen, not derived, and a ratio of 1.47 was already close;
  the rule cannot see an error common to all three placements. Before blaming a kernel, rebuild with the same placement and compare bits.
- Set every mode explicitly and check the reply for it. A request labelled "thinking off" counts only
  if it used no reasoning tokens.
- **Fix the reading thresholds before the run:** what counts as high, low and mixed, and what each
  outcome will mean. Compare the predicted effect with the expected interval first. If the run may not resolve it,
  define "unclear" and its consequence too.
- **Separate the price of removals from the gain in precision.** When bytes move from rare experts to better codecs, score an arm
  with the removals alone. An interval that contains zero does not show that removals are free.
- **Test the downgrades too.** A new allocation at equal size lowers the codec of many experts while the
  average improves. Report how much router weight gets a worse codec; arms that only raise experts do not cover it.
- Repeat a baseline arm in a second run before using small differences. A copy of a result file is not a repeat.
- **Know the noise before reading a difference.** In one 640-row panel the same packed arm scored 0.0568, 0.0583 and 0.0613 in three runs on
  different cards, and a null arm differed by 0.006 from its twin. A repeat of one candidate moved its gain from +0.0057 to −0.0023. Single runs
  cannot settle differences below about 0.005 KL here. Exact repeats of batched runs match on a small share of rows, which is normal. On short
  first-token probes a repeat moved the packed arm by more than 2 nats, so such probes show direction, not rank.
- **Do not trust an interval over three prompts.** A control arm (the same pack scored again) once showed −0.0029 [−0.0054, −0.0003] on three prompts. A single run that lands within the noise (here ±0.005) needs a repeat, and the mean of both decides; one run alone calls a difference better or worse wrongly in roughly half the cases at realistic noise. A check made on rows after seeing the scores (for example, the rows not used to choose the lists) is supporting only.
- **Count units, not rows.** Sessions that share a prompt are one unit; eight sessions built from three prompts have three units. Average by unit,
  report row means beside it, and call a result "not shown" when the two disagree in sign.
- **Set the rule for the unclear case and for a tie before the run,** including the value a mean must reach (a result of +0.00099 against a threshold of
  +0.001 is not rounded up). A rule changed after one score has been seen applies only to scores not yet seen; say which scores were known. A test
  without a rule, such as a News arm that scored slightly worse, is reported as a single observation, and its rule is written before the next score.
- **Lower expert output error is not a better model.** A format change cut whole-expert output error in every tested expert (19–23%), yet the same planes lowered
  the coding and News scores in three separate tests. Local error and output length decide whether an encoder is correct; only the whole-model score decides whether
  a plane is worth its bytes. Gate/up and down planes can differ in sensitivity by a factor of about 2.4 per byte, so test them separately.
- **Approval covers the description.** If a pack differs from what the owner approved (codecs, size, speed, turn control), it is not approved; ask. Assemble nothing on the strength of an earlier general approval.
- **Check a start with a real request.** A fault during warm-up can leave a server up but unavailable, so a health endpoint is not enough.
- **Test the test before the product.** A failing integrity or damage check was a use-after-free in the test itself. A check that cannot see damage (for example, scales that are always finite)
  must say so in its documentation, and a conversion step can hide a fault by itself: one NaN pattern rounded to zero.
- **A finite check is not an integrity check.** Most flipped bits give finite wrong values, and clamps and quantizers can turn a NaN into
  plausible zeros. Checksum stored state and copies, and record which physical device each test used.
- State the scope of an interval. Many cut points in one story, or many functions under one agent prompt,
  describe that story or prompt only.
- Record which model produced each dataset, by date if an alias changed models.
- Record absolute metrics for each arm alongside paired differences and confidence intervals.
  A difference alone cannot recover either arm's distance from the reference.
- Time caps never cut evidence: use stall detection and generous caps, and make long runs
  resumable. A smaller sample is a decision that needs the owner's approval.
- Sampled gates run under the production sampler for both arms.
- Keep a fallback candidate until its replacement passes correctness.
- Rehearse every gate stage's checking logic on CPU, inside the run image and against real
  recorded outputs, before the first live run. After a late-stage failure, rerun only that
  stage, unsealed, until it passes, then run one full sealed run.
- Validate streams against every recovery framing the server can actually emit. Test valid
  recovery examples for each kind and reject framing the server cannot emit. Otherwise the
  harness can silently drop the rows that expose the behavior under test.
- Never redraw a sample because the server intervened, for example a loop-recovery retry. A
  redraw that seals only clean draws filters out exactly the behavior under test, and it
  biases any comparison against a reference without that intervention. Score the
  intervention as an event, and keep the first draw.
- **Keep failed generations as results.** Loops, length stops, stalls and invalid endings are outcomes.
  Retrying or dropping them favours the arm that fails more. Save partial output, and count a draw cut by
  a deadline with the labels seen so far.
- For a rare event, replay the prompts that triggered it and stop at a fixed number of exposures. Such
  counts compare policies; they are not production rates.
- Before cutover, check that the release contains every commit of the build it replaces, and measure
  speed in service with the mix of draft lengths. Quality gates do not notice a missing scheduler
  feature.
- Measure two targets for every precision raise, separately:
  - turn control: reasoning close, end of turn after a complete answer, tool-call emission;
  - looping incidence: visible repetition against the full model, and server loop recoveries
    against the current production model on the same server.

  They can come from different layers. Measure looping against the full model's own rate on
  the same contexts: the full model also loops on hard tool contexts, so zero is not the bar.
- Store candidate packs on the storage the gates and production read, at full speed. Bind gate
  results to content (size plus sha256), not to a file instance, so a pack can move without
  re-gating.

## Scheduling measurement jobs

- Queue GPU jobs from a frozen copy of the code so development can continue without changing
  what queued jobs execute. Do not edit the gate tree until all stages that read or import
  from it have finished; a later stage can import code afresh even after a run has started.
  Keep sealed gate inputs, including the harness files and server binary, fixed for the campaign.
- Treat agent session logs and worker event logs as data sinks. Workers reading private data
  must write their own logs inside the private store, with restricted permissions.
- CPU priority set with `nice` does not act between containers in separate control groups. Use an idle scheduling class
  and separate cores for background work, and check how long the GPU program waits for the CPU.
- Bind a kernel qualification to the compiled kernel, and compare digests after every merge. A build can silently keep an old kernel if
  its sources change while it runs.
- Assign a single owner to each scan or other CPU job running alongside GPU work to avoid
  duplicate jobs competing for shared resources. In one case, duplicate scans slowed a GPU
  job by about 40%.
- Launch a job that needs every GPU only when all GPU queues drain together and the job holds
  every GPU lock.
