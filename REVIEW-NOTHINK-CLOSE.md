# DeepSeek 1214 thinking-off close review

Reviewed `6d28ae8b6` against `5bda55aba`, and the private `nothink-close-ab/launch.py`.
**Code: NO-GO. Launcher: NO-GO.** The new policy reaches ordinary target sampling, but
not the proposal sampler, and one verifier path can accept a proposal with zero target
probability. The launcher needs crash-safe GPU custody, a pinned comparison, and a
bounded completion experiment before it should be run.

## Code findings

1. **Blocking — DSpark drafts can still select 128822.** The row configs are uploaded before
   drafting (`src/targets/deepseek_v4_1_flash/impl/runtime/program.cpp:1779–1816`), but the
   Markov shortlist ranks unfiltered logits (`src/ops/kernel/dspark_draft_sample.cuh:177–193`)
   and the merge reads the config for temperature/seed, not suppression
   (`src/ops/kernel/dspark_draft_sample.cuh:289–326`). The close can be drawn, get nonzero
   proposal probability, and condition the next proposal hop. Target masks computed after
   drafting are not a draft mask. Apply the chat-mode exclusion before shortlist selection, to
   the proposal law as well as the selected ID. Keep it distinct from current-state grammar
   masks and the generic suppression of EOS while reasoning: blindly applying the whole root
   sampling policy at every hop can change thinking-on drafts.
2. **Blocking — the p-less verifier can license a masked close.** The column probability
   for a suppressed ID is zero (`src/ops/kernel/sampling_device.cuh:1165–1171`), but
   `speculative_p_less_block_verify` accepts on `eta <= h` even when `h == 0`
   (`src/ops/kernel/speculative_round.cuh:112–150`). The uniform actually includes zero
   (`src/ops/kernel/sampling_device.cuh:61–75`, one of its 24-bit values). An unmasked draft
   close can therefore be copied into the licensed prefix before correction/bonus sampling
   (`src/ops/kernel/speculative_round.cuh:1050–1099,1116–1123`). Preview throws rather than
   publishing it (`src/targets/deepseek_v4_1_flash/impl/frontend/frontend.cpp:538–584`);
   the worker treats an escaping invariant failure as an executor failure
   (`src/runtime/engine/concurrent_executor.h:5509–5511`). The zero-probability edge is
   pre-existing, but the change gives it a new prohibited ID to hit even in unconstrained
   chat. Reject zero-mass prefixes independently of the draft fix (e.g. the half-open
   uniform needs a strict comparison). The private A/B disables p-less and cannot cover it.
3. **Documentation and regression gap.** `docs/serving.md:193–204` describes the ordinary
   parsed result but should explicitly scope the mask to parsed attempts and distinguish
   HTTP stop strings from an explicit Engine stop ID, which opts back into the guarded
   content terminator. The frontend header's mask contract also omits the turn-policy
   condition (`src/targets/deepseek_v4_1_flash/export/ninfer/targets/deepseek_v4_1_flash/frontend.h:165–178`).
   The new frontend assertions exercise parser/grammar masks and rejected preview, not actual
   proposal selection or verification (`tests/targets/deepseek_v4_1_flash/test_output_session.cpp:857–920,1450–1517`).
   Add a deterministic two-row sampling regression with a dominant close on both rows,
   exercising prefill/plain and DSpark proposal and verification without relying on model
   text, including a masked proposal and a zero-uniform verifier case. The existing CPU
   tests are useful for frontend semantics, not substitutes for the production sampler check.

### Other paths checked

- **Plain decode, first token and mixed batches:** admission derives suppression from the
  new session, and committed phase changes resynchronize it
  (`src/runtime/engine/concurrent_executor.h:260–269,2375–2422`). Both full and replay
  prefill route through `sample_prefill`; ordinary decode and prefill rebuild configs from
  the mapped lanes (`src/targets/deepseek_v4_1_flash/impl/runtime/program.cpp:860–879,917–931,1246,1346–1355,1419,1549–1592`).
  Grammar callback rows follow the same compact mapping as the sampling rows; DSpark
  compacts surviving lanes and builds per-column mask pointers only for masked rows
  (`src/targets/deepseek_v4_1_flash/impl/engine/engine_program.cpp:664–670,708–767,1506–1531`;
  `src/targets/deepseek_v4_1_flash/impl/runtime/program.cpp:1782–1789,1847–1877`). No
  cross-row or stale graph-mask path found by inspection.
- **Verify, tools and empty eligibility:** the frontend clears the close on chat grammar
  rows and keeps normal DSML/EOS eligibility (`frontend.cpp:858–877`). Greedy verify uses
  masked argmax; stochastic target support, correction and bonus use each column's config
  (`src/ops/kernel/argmax.cuh:34–43,183–199`;
  `src/ops/kernel/speculative_round.cuh:764–810,1050–1114`). The exception is finding 2's
  acceptance of an existing draft, not a target correction/bonus draw of the ID. Ordinary
  chat suppresses just one vocabulary ID. For grammar states the relevant guarantee is
  **no sampling from an empty effective domain**, not that every caller constraint has a
  valid continuation. An empty root raises `InvalidOutputConstraint`; plain/prefill graph
  callbacks substitute an unrestricted grammar row and discard the result on error, while
  DSpark rejects an empty root and clips later unusable columns
  (`engine_program.cpp:114–147,692–704,744–760,941–946,1536–1555`;
  `src/targets/deepseek_v4_1_flash/impl/runtime/mask_exchange.cpp:61–76`). The lane's
  independent token exclusions still apply on the discarded graph sample.
- **Recovery, reuse and interruption:** ordinary chat retries start in chat; recovery
  creates a new session and derives suppression before planning any resident/cold/tier
  retry (`src/runtime/engine/concurrent_executor.h:1604–1611,1641–1646,1884–1938`). A
  retry deliberately reopened without reasoning (e.g. terminal tool escalation) also gets
  the mask, even if the original attempt opened with thinking on. Attempts that actually
  open in reasoning keep the old close, answer-phase EOS alias, reasoning budget and
  caller-default behavior (`frontend.cpp:330–337,450–452,538–590,742–769`). Retained
  VRAM, RAM and SSD reuse take sampling options from the incoming request, not the source
  continuation (`engine_program.cpp:1354–1415`;
  `src/targets/deepseek_v4_1_flash/impl/engine/kv_tiers_impl.h:74–76,134–136`). Prefill
  interruption leaves the lane/session in place (`engine_program.cpp:1617–1625`);
  DeepSeek does not support live KV suspension (`package.h:231,258–279`). Raw Engine
  output is outside this parsed policy and stays unchanged (`frontend.cpp:746–750`).
- **Caller overrides:** Engine `StopPolicy.token_ids` can explicitly opt back into 128822
  in chat, only after non-whitespace content and, if constrained, where EOS is admitted;
  the terminator is hidden as before (`frontend.cpp:450–452,538–560,858–866,1090–1105`). An
  explicit token stop is not a recovery trigger (`src/runtime/contract/reasoning_recovery.h:19–37`).
  HTTP stops are text matches, not reserved token IDs (`src/serve/translate.cpp:270–281`):
  a stop string can match ordinary decoded text but cannot restore the masked marker. OpenAI
  `logit_bias` is parsed but not wired into generation for **any** token
  (`src/serve/openai_schema.cpp:415–425`; `src/serve/request.h:178–188`); neither a positive
  nor a negative bias on 128822 changes this policy.

## Private launcher findings

Line numbers below refer to the private `nothink-close-ab/launch.py`.

1. **Blocking — lock ownership can disappear while the GPU server survives.** The launch
   process owns both locks (`launch.py:294–303`), but the Docker daemon owns the detached
   server's lifetime (`launch.py:137–175`). Normal exceptions and TERM/INT reach teardown
   under the locks and poll for container disappearance. Supervisor death or SIGKILL drops
   both locks without stopping the server. Also, masking TERM/INT does not make the
   30-second Docker client deadline a daemon acknowledgement; a create/start timeout is
   ambiguous, and one empty listing after attempted removal is not a settled create
   (`launch.py:72–73,121–134,153–158`). Make custody survive the Python client and cover
   daemon-side startup through confirmed teardown, as the production launcher does by
   holding the same mounted lock inodes inside the container for the server lifetime
   (`out/tmp-prod/start-deepseek-1214.sh:438–443,473–485`). Preserve the running-production
   check and the lock order. The existing checks before and after locking and between arms
   are appropriate for running production on this host (`launch.py:76–81,279–282,294–315`),
   but are snapshots, not a substitute for custody. Cleanup while Docker is unavailable
   intentionally holds locks without a bound; a wall-time stop should signal/teardown,
   not release locks on an unconfirmed kill.
2. **Blocking for attribution — common inputs are plausible, but the binary comparison is
   not pinned to the two source revisions.** The installed current binary matches the
   incident SHA-256, verified offline. Both arms share the incident image ID, artifact,
   Engram and argv apart from the executable; they both remove the same telemetry flags and
   use the same seeds and cache policy (`launch.py:95–117,215–222,279–293`). The changed hash
   is accepted from whatever file is present on the first run; the two hashes in the resume
   receipt don't establish a source/build relationship. The incident receipt names the
   baseline build directory, not a source commit. Pin both binary digests from matched
   toolchain/configuration builds of the exact revisions, or verify equivalent provenance
   for the installed baseline. Bind the shared pack/table to the incident pins if claiming
   incident identity: the receipt currently snapshots metadata, not incident content
   identity. Revalidate the pinned inputs under custody; fingerprinting before locking
   and opening the mounted inputs later leaves a replacement window for another local job.
3. **Blocking for a one-hour experiment — failures and the GPU time budget aren't represented.**
   The request cap is inherited from the bodies (`launch.py:30,215–222`); the checked bodies
   all request 32,768 tokens, but `LIMIT` just drives the receipt and `>= LIMIT` classifier
   (`launch.py:225–243,286–293`). An EOS on the last allowed token is not a cap hit, and a
   server/client error, stall or incomplete SSE aborts the entire campaign, leaving no
   outcome in the report (`launch.py:178–229,251–271,311–319`). Resuming skips good draws
   but can get stuck on the same deterministic failure and never reach the changed arm.
   Apply and validate the cap, classify length using terminal reason, and retain per-draw
   error/timeout/cancellation separately from lengths and successful completions. Mark
   infrastructure failures retryable and show missing or censored draws explicitly. Add a
   campaign deadline including startup and a teardown reserve, not just a per-client timeout.

The resume design otherwise makes sense for a trusted owner: unique visit directories,
complete SSE plus matching server completion and usage, and atomically renamed successful
receipts guarded by an input manifest (`launch.py:61–64,145–150,178–243,294–319`). This is
process-interruption resume, not a power-loss persistence guarantee. Privacy checks passed
by inspection: the campaign directory is `0700`, launcher umask is `077`, request bodies
travel over stdin to a loopback client in `--network none`, there is no published port,
and SSE and server logs stay in private visit directories with Docker logging off
(`launch.py:39–49,104–117,145–150,215–222,315–334`). No tool calls are executed or sent
elsewhere. No prompt or completion payload belongs in the review, commit, or stdout.

### Recommended run after fixes

**12 draws: two matched seeds per prompt per arm (incident seed plus one fixed extra),
client concurrency 1, explicit 8,192 completion-token cap.** Keep the server configuration
fixed between arms. Serial draws avoid batch-dependent DSpark widths and helper rounding;
a separate fixed-shape mixed-batch test answers the code question, not this behavior A/B.
Run the incident seed for each prompt first within each arm. The cap is well above the
longest observed incident termination (4,274 tokens) while bounding 12 draws at 98,304
generated tokens. At a conservative planning rate of 40 tokens/s, the decode ceiling is
about 41 minutes, leaving about 19 for two startups, prefills and teardown. This is a
planning estimate, not a throughput measurement. Enforce a shared 55-minute cutoff for
serving work, check remaining funding before starting another draw, and allow five minutes
for ordinary teardown. A timeout or unfinished draw is inconclusive, not a clean finish;
retain completed pairs if actual startup or speed misses the estimate.

Report paired outcomes per prompt: native EOS with no call, completed/published tool
calls, length-censored draws, and errors or stalls; report completion length and time,
with old content-close stops as baseline diagnostics, not a success metric for the change.
Keep the tool-control result separate. A call-free native EOS is a clean termination but
not a successful tool attempt. The proposed 18 draws are three per prompt per arm, or
nine changed draws across three selected prompts; even zero failures in nine would give a
one-sided 95% upper bound of about 28% under an IID assumption that these prompts do not
justify. Twelve draws are a screen for conspicuous runaway or lost calls, not a production
rate estimate or proof that longer runs will not run away. Report any cap hit as censored
and follow up selectively instead of raising the cap for the entire panel.

Verification: source review, offline request metadata and current executable digest check,
and `git diff --check`. The private CPU receipt records an output-session and a mock
recovery-executor pass; neither was rerun. No build, GPU command, GPU lock acquisition,
launcher run or production request. Host available memory stayed above 79 GiB at checks.

## Implementation notes for the independent re-check

- **No proposal exclusion:** DeepSeek calls the chain verifier only
  (`Program::speculate` in `impl/runtime/program.cpp`). The draft shortlist may return the close
  with positive proposal mass, but every verifier column retains the row's independent suppression
  list and intersects it with that column's optional eligibility mask. Greedy accepts only equality
  with the masked `ops::argmax` target. Both ordinary stochastic chain routes form target support
  from eligible IDs and use `q(d) > 0 && u < min(1, p(d)/q(d))`; neither a zero proposal mass nor a
  zero target mass can pass. Both p-less chain routes share `speculative_p_less_block_verify`:
  a masked draft gives `p'(d) = 0`, so the prefix recurrence stops there and cannot license that
  prefix or any extension. The `eta < h` comparison also rejects a zero acceptance threshold on
  a prefix with positive mass. The tree verifier is not a DeepSeek path; its greedy and stochastic
  walks select an eligible target token before matching a child.
- Correction and bonus can only return a target-support token: ordinary residuals skip nonpositive
  weights and fall back to the eligible target support; the one-hot inverse CDF also skips zero
  weights when retaining its last candidate. The p-less residuals and tiled draws intersect the
  column domain, require positive mass when crossing the CDF, and fall back to an eligible target
  draw or eligible argmax/runner-up, not a proposal ID. This includes `u = 0`. The grammar walk
  treats rejected hypotheses as unreachable rather than committing them; its DeepSeek callback
  rejects an empty effective root per request and clips later unusable columns before verification.
  A thinking-off close without grammar is just an independently suppressed ID. Neither masked
  hypotheses nor the suffix after rejection reach publication preview; state is resolved from the
  published prefix, not the proposal. No additional draft-kernel work is needed.
- The GPU regression uses production-width logits, two rows, actual DSpark proposal laws and
  masked argmax, prefill/decode sampling, and chain verification in greedy, ordinary and p-less
  modes. Its seeds pin zero for ordinary acceptance and correction and for interior/final p-less
  acceptance thresholds. It intentionally proposes the suppressed close on the thinking-off row;
  that row must license only its correction, while the thinking-on row accepts the drafts.
  The target was built but not run. The CPU output-session test passed separately.

**GPU regression:** allow one minute whenever production is down and both locks are available.
The container acquires them in the production order; `timeout` bounds the test to 55 seconds plus
five seconds to kill. No run is scheduled by this change.

```sh
docker run --rm --pull never --network none --volumes-from ninfer-builder-dylan:ro \
  --device nvidia.com/gpu=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810 \
  --mount type=bind,src=/tmp/ninfer-gpu-queue.lock,dst=/queue.lock,readonly \
  --mount type=bind,src=/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock,dst=/gpu.lock,readonly \
  --entrypoint /bin/sh sha256:148f8718d517290099e2bbb510abf9f36848ddec12192b4f40165ed2dc13f29b \
  -ec 'exec 8</queue.lock 9</gpu.lock; flock -n 8; flock -n 9;
       exec timeout -k 5s 55s /build/deepseek-1214-nothink-close/tests/ninfer_dspark_draft_sample_test --thinking-close'
```

The earlier two-arm A/B was separate from the GPU sampler test. It used 12 serial, paired draws and a
55-minute serving cutoff, and reports cap hits as censored. Its two binaries are tied to the
reviewed source revisions by build receipts; the artifact, table and runtime image use the incident
pins. The installed incident executable is not used as source provenance for the baseline arm.

## Independent re-review of `b6b713efd`

**Code: NO-GO against the requested no-change guarantee for positive mass; the masked-close
safety fix itself checks out. GPU regression: GO to run when the locks are free. Launcher:
NO-GO as a policy-decision experiment; the custody and cutoff fixes check out for a two-arm
incident screen. Do not deploy the mask on these results alone.**

### Code and GPU regression

- **Positive-mass seeded regression.** `src/ops/kernel/speculative_round.cuh:112–153`
  stops at a zero prefix correctly, but `<` also changes positive equalities. The actual
  uniform has a 24-bit lattice (`src/ops/kernel/sampling_device.cuh:62–73`). For example,
  a one-hop one-hot proposal with two equally weighted admitted target IDs has `h = 0.5`.
  At `eta = 0.5` the old path licenses the draft and the new path emits the other ID from
  the residual. This is one RNG value, not a new ban on any positive-support ID, but it
  disproves both literal no-new-rejection and bitwise thinking-on stochastic equivalence.
  Strict comparison is the correct half-open boundary (and removes the old extra acceptance
  at exact thresholds); explicitly accept/document that seeded difference or narrow the fix
  to zero thresholds if preserving old positive ties is mandatory. The current formula in
  `include/ninfer/ops/speculative_round.h:75–100` describes the new rule, not seed parity.
- **Masked draft cannot reach publication on supported rows.** DeepSeek calls the chain
  verifier (`src/targets/deepseek_v4_1_flash/impl/runtime/program.cpp:1847–1877,1908–1920`).
  Greedy matches the masked argmax; both ordinary stochastic paths already require positive
  `q` and a half-open ratio test, and masked `p(d)` is zero
  (`src/ops/kernel/speculative_round.cuh:280–298,405–443,764–801`). Both p-less chain paths
  share the recurrence; even a zero uniform cannot license the zero-mass prefix or its
  suffix (`speculative_round.cuh:112–153,344–393,1050–1124`). Tree verification is not a
  DeepSeek path; its target-first walk only follows children matching eligible target draws
  (`speculative_round.cuh:187–215,734–760,988–1045,1255–1289`). Grammar rejects an empty
  effective root per request and clips later unusable columns
  (`src/targets/deepseek_v4_1_flash/impl/engine/engine_program.cpp:692–704,744–767`). A draft can
  still contain the close, but neither it nor a continuation beyond its rejection can trigger
  the disabled-close preview throw (`src/targets/deepseek_v4_1_flash/impl/frontend/frontend.cpp:581–582`;
  `src/runtime/engine/concurrent_executor.h:4989–5033`). No proposal-side exclusion is needed
  for this safety property.
- **Distribution and cost.** Ordinary correction still draws `max(p-q,0)` (with one-hot
  exclusion as its special case); the accepted mass `min(p,q)` and correction reconstruct
  the target, and bonus draws its own column. P-less still uses the weighted block residual
  and the last-column bonus. The support scan only stops zero weights becoming its rounded-tail
  fallback (`sampling_device.cuh:1092–1155`); p-less residual/tile paths already check eligibility
  and positive mass (`sampling_device.cuh:1165–1229`; `speculative_round.cuh:822–891,1089–1116`).
  These are the target laws up to the existing finite-precision CDF and RNG discretization,
  not an exact distribution over real-valued uniforms. No scans, launches, scratch or copies
  were added: one check per visited p-less hop can skip the remaining serial work, and one
  positive-weight check is inside the existing ordinary support scan of at most 20 entries.
  The thinking-on frontend policy is unchanged for attempts that actually open in reasoning;
  retries reopened without it intentionally differ. The scope and explicit Engine stop versus
  HTTP string distinction in `docs/serving.md:193–206` and the frontend mask contract in
  `src/targets/deepseek_v4_1_flash/export/ninfer/targets/deepseek_v4_1_flash/frontend.h:152–184`
  match the code.
- **GPU regression is meaningful, not a device pass.** The test makes the close dominant on
  both rows, suppresses it on exactly one, checks the actual DSpark draft and the licensed
  correction/bonus and prefix (`tests/ops/test_dspark_draft_sample.cpp:423–551`). Recomputed
  all five uniform fixtures offline: each has zero high 24 bits for the designated key.
  The old p-less code would license the masked row at hop 1 or 2 because `eta == h == 0`;
  ordinary acceptance/correction cases are controls and would already pass. This exercises
  the production-width multi-block route, not the small-vocabulary kernel, a null selector,
  or grammar-mask plumbing. The command mounts the production queue and GPU lock inodes,
  acquires them in order and uses the production GPU UUID
  (`out/tmp-prod/start-deepseek-1214.sh:102–104,438–443,484–485`). The earlier clock-time start
  instruction is superseded: run whenever production is down and both locks can be acquired.
  The command itself has no clock gate; keep its timeout.

### Private launcher

- **Custody, provenance and bounds check out by inspection.** `launch.py:55–107,272–305,323–353`
  has the container acquire both inodes before verification/exec; PID 1 and the server inherit
  custody. Launcher death closes the guard pipe; guard loss expires the lease, and neither
  releases live server locks. Teardown targets the immutable container ID; ambiguous create
  cannot start a server. `launch.py:187–193,280–289,524–555` refuses running production and
  leaves the lock race to the container's nonblocking acquisition. No time-of-day gate; the
  monotonic cutoff begins at launch and covers hashing/startup/serving, with bounded teardown
  and an explicit unconfirmed-cleanup error (`launch.py:85–107,233–251,298–305,346–353,524–558`).
  The incident fields and installed image ID match; both binary hashes, the receipt hash and
  the identical settings hashes match the local files. The receipt names the actual base and
  changed revisions; the baseline is a rebuild, not the incident executable. The mounted
  binary, pack and Engram content checks run under both locks (`launch.py:110–130,478–521`).
- **The paired incident screen is not a leak verdict.** Resume keeps complete receipts, tries
  missing before retryable draws, and uses the same cap and two seeds per prompt on both arms
  (`launch.py:398–443,447–451,509–582`). These are matched random keys, not matched generated
  trajectories. Isolation and private outputs check out (`launch.py:58–59,217–227,323–334,400–409,601`).
  Finish cause, published calls, censorship, and retryable outcomes are separate. But
  `launch.py:420–443,454–475` can report a native EOS after visible rambling exactly as it
  reports one after a clean answer. The private README's description of no-call EOS as clean
  is valid only as a termination label. Judge the saved outputs in place for post-answer
  deliberation, answer completeness and whether a call was actually needed. Report these
  separately from stop causes, early no-attempt stops, repeat-bound hits, timeouts and missing
  pairs. Do not publish payloads. The incident argv disables p-less; this launcher is not the
  sampler regression. The existing two-arm panel does not test hidden continuation or the
  historical post-answer failure cases, so cannot decide the proposed release policy.

### Thinking-off policy decision

`out/sol/deepseek-queue.md:663–666` and `DIAG-C2-LEAKS.md:23–48,131–166` support a
credible recurrence risk, not a measured rate on 03u4n thinking-off. The compressed model
put mass on the close after a complete answer while native EOS had little or none; masking
redirected that mass into continued visible deliberation. Hosted full 1214 had 0/100 leaks
and no comparable close spike on that panel. That supports the compression attribution but is
not a matched thinking-off counterfactual and does not isolate pruning from quantization.
Ending on the close can prevent *more* rambling; it cannot hide deliberation already streamed.
The queue's later judged EOT result at lines 676–677 distinguishes terminal accounting from
visible leaks. Conversely, the 03u4n thinking-off incident had two premature close stops before
any tool attempt (`out/sol/NOTHINK-LEAK.md:28–41`); simply keeping the current stop is not a fix.

Compare **stop-and-hide** (current), **mask** (branch, diagnostic), and **accept/hide/continue**
(candidate) on the same seeds and settings. Include both early no-call incidents and prompts
that expose the historical post-answer close spike, plus a tool control. If only two arms fit,
prioritize current versus hidden continuation for the policy decision; the existing two arms
are a useful diagnostic, not a replacement. Rebudget matched draws for three startups rather
than promising all three under the current 55-minute plan. Continuing can give the model a
real mode-transition token without ending a needed answer or call, but might still ramble or
loop. Allow one hidden close per parsed thinking-off attempt initially, only at a safe parser
boundary; on a repeat, use a distinct, explicitly reported bounded fallback (stop if safe,
otherwise report an inconclusive bounded failure), not an unbounded skip loop. Explicit caller
stop and ordinary output/context limits retain precedence.

Hidden continuation needs a frontend/parser **policy and transactional state change**, not a
new KV format. Today preview either ends the turn or throws (`frontend.cpp:538–584`) and
ordinary grammar handling treats the close as a terminator, not an invisible transition
(`frontend.cpp:797–877`). Give it no text, reasoning, logprob or tool delta; don't flush the
parser or change its visible grammar state. Admit it only where it cannot bisect a DSML or
structured-output construct. Count only committed repeats; use per-hypothesis mask state or
settle at the marker before another verification round so drafts cannot bypass the bound.
Commit the real ID normally so lengths, token usage, anchor and subsequent model/KV state see
it (`src/runtime/engine/concurrent_executor.h:5020–5033,5078–5090`). Across a later API turn,
canonical text re-encoding may omit the hidden token. Only reuse exact matching continuations;
keeping it across re-encoded turns would require an explicit history/encoding contract, not a
silent cache alias. Nothing in this review implements the third policy.

Verification: read-only source and receipt inspection, offline RNG replay, Docker image/build
mount metadata and `git diff --check`; no build, GPU use, lock acquisition, container launch or
production request. Observed host `MemAvailable` stayed above 78 GiB at checks.

## Three-arm experiment

This branch is not for deployment. One experiment server reads
`NINFER_EXPERIMENT_DEEPSEEK_NOTHINK_CLOSE=stop|mask|continue` at startup. Unset means `stop`,
the production policy. Remove the switch when the policy is chosen. All three arms use strict
p-less `eta < h`: the uniform is half-open `[0, 1)`, and exact lattice ties (including positive
thresholds) can change the outcome for a fixed seed compared with `<=`. That sampler change
is common to the arms, not part of their comparison; the incident settings disable p-less.

`continue` admits a sampled marker at a parsed thinking-off content boundary, including before
any text. It cannot interrupt UTF-8, a DSML opener or block, or an unfinished structured
response. It commits the actual ID and settles the round there, so the next forward sees it
but the parser, matcher and stream do not. It costs one completion token, not a reasoning
token or a logprob entry. One hidden transition per attempt tests whether the model can resume
without letting marker-only or interleaved loops run indefinitely. The second marker ends the
turn with `content_close_repeat_bound`, including when no visible progress followed the first;
caller stops and output/context limits take precedence. A clean retry resets the bound and
retains its original policy. Thinking-on turns, their recovery, and raw output are unchanged
by the arm switch.

Retained state uses the real ledger. If the next turn re-encodes visible history without the
marker, it can only reuse an earlier matching checkpoint or tier entry, never the mismatched
frontier. Prefill interruption retains the request and its output session. DeepSeek does not
live-suspend decode to RAM; no output-session serialization or KV format change is needed.

The private launcher schedules 18 draws: one recorded seed for each incident and the tool
control, plus the three decomp spike seeds from the single 4b prompt (request 875), re-run
with thinking off. Two waves of three concurrent requests per arm at 6,144 tokens per draw
are budgeted at about 27 minutes at 30 tokens/s/lane, including 65 seconds per wave for
prefill/transport, plus about 24 minutes for three pinned starts and up to five minutes for
final cleanup. The 55-minute serving cutoff leaves incomplete draws resumable; it is not a
clock-time schedule. Inspect the listed private SSE files in place for answer completeness,
post-answer rambling and whether a valid call satisfied the task; report those separately from
stop cause, repeat-bound and cap hits. These selected prompts, matched keys and concurrent
batches can expose gross regressions, not establish a leak rate or a release policy.
