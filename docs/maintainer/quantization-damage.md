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

Every protection below is therefore found by its own mechanism and verified by its own gate.

## Process

Run the steps in order; each feeds the keep list or the codec map of the next.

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
2. **Incident screen:** paired, one-host ABBA runs of the recorded failure contexts against the
   shipped build, under the production sampler, plus the loop trials. This is the gate that
   decides whether the build fixes what users saw.
3. **Mechanistic quality:** each layer's first-token peak within 10% of the full model, a
   protected-expert damage screen, and paired KL against the shipped build by domain and role,
   excluding rows produced by other models.
4. **Speed:** report; block only on gross regression unless speed is the deliverable.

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

- Calibrate and score on the target model's own generated positions. Text another model wrote
  is context only; never count it as the target's behavior.
- Record which model produced each dataset, by date if an alias changed models.
- Time caps never cut evidence: use stall detection and generous caps, and make long runs
  resumable. A smaller sample is a decision that needs the owner's approval.
- Sampled gates run under the production sampler for both arms.
- Keep a fallback candidate until its replacement passes correctness.
- Rehearse every gate stage's checking logic on CPU, inside the run image and against real
  recorded outputs, before the first live run. After a late-stage failure, rerun only that
  stage, unsealed, until it passes, then run one full sealed run.
- Inputs a sealed gate binds (worktree revisions, harness files, server binary) are frozen for
  the campaign. Fixes go to other branches until the campaign ends.
- Harness readers that validate the server's stream must follow the server's documented
  contract exactly. Fix any mismatch at the source, and accept a case in the reader only as a
  narrow, documented exception.
