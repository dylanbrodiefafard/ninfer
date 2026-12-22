# DeepSeek main: 1214 integration and release gate

`deepseek-main` is the production source line. Merge finished DeepSeek work into it and build
from a committed revision on that line. `/build/deepseek-main/source-revision` names the exact
source snapshot used for that build and its server SHA-256, on one line separated by a space;
publish it atomically only after a successful build. The gate binds that revision and server
SHA-256 to its results. The production launcher writes `attempt.json` before starting, and
publishes `manifest.json` only after `/health` returns 200 inside that exact new container.
Failed and unconfirmed attempts do not change lineage. The observed serving max-c2 launch
`5bda55aba` is admitted as the one historical readiness record. For the first migration,
both it and cal1 prod `839e7ab0f` are required; after that, check the last confirmed deployment.
The explicit `--allow-rollback` exception lists omitted commits and does not waive other pins.

## The deepseek-main-next candidate

`deepseek-main-next` extends `deepseek-main` at `2094268cc`, builds into
`/build/deepseek-main-next` and has its own gate directory, container name and pins. The gate
script on that branch qualifies only that build; `deepseek-main`'s own worktree keeps the gate of
the fallback. When the candidate ships, fast-forward `deepseek-main` to it and keep the
`deepseek-main-next` branch: the lineage check looks up both branches and fails every start if either
is missing.

It adds two changes:

- **Early answer-loop recovery (S35), only for requests that open with thinking off.** The three
  commits `a2d6876ac`, `638a265f3` and `08f08b794` of `deepseek-content-loop`, ported as one change.
  Thinking requests, replacement attempts included, keep `deepseek-main`'s path: the detector counts
  lines, and it cut 2 legitimate findings reports among 3,204 recorded thinking turns. The eight loop-progress commits
  below them are not included: those experiment arms gained nothing with plain sampling.
- **Zero-mass draft rejection.** The operator part and GPU regression of `b6b713efd`, without its
  think-close masking.

| Conflict with `deepseek-main` | Resolution |
|---|---|
| Visible content makes `</think>` end the turn; S35 predates that and masked it always | A forced opener position admits only its next token, so neither EOS nor `</think>` can end the turn inside the opener. Positions without a forced opener keep the visible-content rule and its replay of held text. |
| Recovery refunds and the new attempt budget | Forcing starts no attempt and refunds nothing: the call uses what is left of the current attempt. A later duplicate-call nudge refunds unpublished tokens, the opener included. |
| Invalid tool output may retry unless prose was streamed; S35 required no prose at all | Both conditions hold: a forced attempt never retries, and other attempts keep the streamed-prose rule for callers that receive only the final result. |
| Retry resets sampler exclusions from the retry plan (`1ac61b9e3`) | Kept, and the forced-opener state is cleared with it. The request-wide once-only flag stays. |
| Attributed publication | Forced opener tokens have no channel, so they carry no log probability and count as unpublished. A cancelled partial opener drops the parser's attributed text. |
| Online drafting | No change is needed: a draft that leaves the forced path gets an empty mask row, which ends the row's usable extent. |
| `thinking.type` parsing | S35 follows the mode of the rendered prompt, so `disabled` enables it and `enabled` does not. |

## Merge conflicts

| File | Resolution |
|---|---|
| `AGENTS.md` | Retained the profile-specific routing priors and matched-keep rule. |
| `docs/maintainer/quantization-damage.md` | Retained the extended max-profile decision-metric, gap attribution, and gate process; prod's baseline process is included there. |
| `docs/serving.md` | Added prod's vendor reasoning replay precedence and validation; kept max-c2's Qwen-only framing guard and DeepSeek content-close contract. |
| `plans/deepseek-1214-quantization-damage.md` | Retained the candidate results and current routed-first gate order; prod's conflicting pending-gate table and ordering were superseded. |
| `src/serve/generation_service.cpp` | Kept protocol-selected reasoning logprobs and used the existing recovery callback to log once, rather than introducing a second console emission in the handoff. |
| `src/serve/generation_service.h` | Kept protocol selection and the existing recovery callback signature; the callback captures the request ID. |
| `src/serve/http_server.cpp` | Kept chat reasoning logprobs for both stream and non-stream and the owned log context on stream callbacks; imported the warning on longer ignored reasoning. |
| `src/targets/deepseek_v4_1_flash/impl/engine/engine_program.cpp` | Initialize the S30 picker and open tiers with max-c2's bound model identity. |
| `src/targets/deepseek_v4_1_flash/impl/frontend/frontend.cpp` | Carry token origins through channel stop-string holds/refunds; detect visible content and terminate on content think-close with max-c2's policy. |
| `src/targets/deepseek_v4_1_flash/impl/frontend/output_parser.h` | Kept turn-terminator semantics with prod's committed-token attribution parameter. |
| `tests/ops/test_iq_clamped_experts.cpp` | Kept mixed MXFP4/IQ coverage and added prod's 20-column pure-IQ shape. |
| `tests/targets/deepseek_v4_1_flash/test_converter.py` | Kept wrong-family rejection and the mixed-keep rejection case. |
| `tests/targets/deepseek_v4_1_flash/test_engine_real.cpp` | Kept the profile/SSD transitions, but use fixed K5 in existing numerical comparisons instead of allowing S30 to change the arithmetic route. |
| `tests/targets/deepseek_v4_1_flash/test_output_session.cpp` | Kept the EOS/think-close terminator mask case. |
| `tools/convert/deepseek_v4_1_flash/route_counts.py` | Retained both the audited full-model source-ID mode and the assistant-generated packed-keep mode under mutually exclusive flags. |

Thinking-type `f881437c8` and Engram metrics `2ff4a80f0` merged without conflicts. The
nothink-close branch was not merged.

## Placement, picker and flag comparison

- The 03u4n invocation selects **decomp**, whose active source IDs join the audited full-1214
  count table. `2502f9a8b` measures a 192-wide pruned cal1 keep; it cannot supply counts for
  decomp-only records and reflects a different model/route policy. Leave decomp's existing
  planner input untouched (the full count table is byte-identical). The generated count and keep
  arrays in `2502f9a8b` match the incumbent cal1 policy already shipped in max-c2 exactly. Keep that
  policy for cal1 and the teacher-forced policy for code.
- K3 full walks from today's plain-sampling log had survival by hop of 0.821 / 0.632 / 0.477
  (342,209 walks; 0.644 accepted per drafted token). The 1017 pooled startup prior transferred
  to plain sampling predicts 0.727 / 0.556 / 0.438 (0.574). With the seed times it still ranks
  K3 first at C4, K4 narrowly first at C6 and K2 first at C12; substituting today's survival
  through K3 still favors drafting over K0 at each of those widths. This is a startup sanity
  check, not a speed prediction. Clean timings supersede seed timings per arm/context; request
  hazards update on each eligible settled round with roughly 11 rounds' evidence half-life.
  Probe opportunities occur about every 32 rounds, with the pooled and timing roles split;
  cross-arm calibration takes longer than request-local adaptation. No priors were retuned.
- Compared `start-deepseek-1214.sh` with `start-clientlog-2026-12-16.sh` and its pair wrapper.
  Same helpers/ordering, static residency, DSpark adaptive flag, replay prefill, C16/context/KV
  and RAM/Engram capacity, sampler and telemetry; explicit T=1, top-p=1 match cal1 defaults.
  The substantive execution change is **03u4n decomp vs cal1**: broader active inventory and
  different record codecs/placement can change per-round cost and acceptance. The production
  binary's missing S30, not a flag change, explains K0 at C4+. Startup rehashes affect readiness,
  not warmed decode.

## The deepseek-main-cand1222 candidate

`deepseek-main-cand1222` merges four branches into `deepseek-main-next` (`6dd2bfea8`) and builds into
`/build/deepseek-main-cand1222`: `deepseek-1214-short-loops` (short-loop rules, no inserted
`strict`), `deepseek-1214-close-continue` (hidden close), `deepseek-1214-balance`
(`--expert-pair-split`) and the ledger documents of `deepseek-1214-ledger`. `deepseek_candidate_gate.py` qualifies it. That script runs the measuring code of
the gate scripts below with one set of pins, one container name and receipts under
`out/tmp-prod/deepseek-main-cand1222-loop-gate/`; the other scripts keep the pins of their own builds.

On this branch, `deepseek-main-cand1222-loop`, the script qualifies the build in
`/build/deepseek-main-cand1222-loop`: the same sources plus one commit, `3b485b92c`, which shortens the
5090's expert decode loop and changes no result of it. Of the 35 kernels in that object only the 18
decode kernels differ from the frozen candidate's, and each is identical, instruction for instruction, to
one that passed the Op comparison and memcheck on the 5090 on 2026-12-22. The R9700 kernels are
unchanged. The frozen candidate keeps its own worktree, `deepseek-main-cand1222` at `1d020f39f`, with its
own gate, container name and receipts, so the two never share a result. To fall back to it, run its gate
and its start script from that worktree.

```sh
python3.11 -B out/tmp-prod/deepseek_candidate_gate.py --dry-run
python3.11 -B out/tmp-prod/deepseek_candidate_gate.py --execute --until 08:40 --only parity
```

Run the parts in this order, each as its own `--only` step. Repeat a command to resume it.

| Part | Estimate | Cap | Resumes by | What it decides |
|---|---:|---:|---|---|
| `parity` | 7 min | 12 min | whole part | P5 logits of `ranked` against `layer-balanced` |
| `timing` | 8 min | 10 min | split | nothing; shows which GPU is late in each layer |
| `ab` | 46 min | 60 min | restart pair | the split |
| `engine` | 16 min | 22 min | test case | correctness, selected split |
| `recovery` | 8 min | 10 min | whole part | answer-loop recovery, selected split |
| `loops` | 7 min | 10 min | whole part | short-loop rules, selected split |
| `close` | 6 min | 10 min | whole part | hidden-close rule under forced closes, selected split |
| `c16` | 9 min | 13 min | mode | graph residency, selected split |
| `longctx` | 8 min | 12 min | whole part | the 409,600-token context limit, selected split |
| all | 115 min | 159 min | | |
| `private`, optional | 11 min | 15 min | whole part | nothing; recorded prompts drawn again |
| `ab`, extra pairs | +29 min | +36 min | restart pair | only after an inconclusive C4, see below |

- **One switch.** The split comes only from `complete.json`: `layer-balanced` if `parity` passed and the
  `ab` verdict is `pass`, otherwise `ranked`. The start script adds `--expert-pair-split layer-balanced`
  only when the receipt of the build it starts says so, so older builds never see the option.
- **`--keep-ranked`** skips the first three parts, or overrules them: the other six then qualify `ranked`.
  Their receipts live in one directory per split, so nothing qualified with one split counts for the other.
- **`--until HH:MM`** refuses a part whose estimate does not fit before that local time, and stops a
  running part then: servers end, receipts of finished pairs, cases and modes stay, and the command
  resumes the rest later. It is the nearest such time, so a command repeated after it fails.
- **Extra pairs.** If the A/B misses its bound at C4 with a positive estimate, and every other missed
  width has an estimate above its bound, four more pairs run in the same launch and the verdict uses all
  ten. With `--until` they run only if their cap and the caps of the six later parts (36 + 77 min)
  still fit. Otherwise, or if they do not finish, `ranked` stays. A second look raises the chance of a
  false pass slightly.
- **Timed parts.** `timing` and `ab` first take `/tmp/ninfer-build.lock` and hold it to the end. Only then
  do they create `out/tmp-prod/TIMED-RUN` in the main checkout: builders wait for that file while they
  hold the lock, so the other order would deadlock. Small compiles that take no lock are waited for.
  Both waits together last at most 25 minutes. The file moves into the receipts at the end, also after a
  failure or a stop signal; only a killed (`SIGKILL`) gate process leaves it behind.
- **`timing` is optional.** Without its receipt the split and `complete.json` do not change.
- **Close.** The server ends the first sentence of each answer by force. The part fails on faults of the
  rule: leaked text, a missing outcome, a broken call, a lost cache hit or a touched control. Two things
  are the model's choice and are only reported. If a protocol released no call, the part draws once more
  and then lists it under `not_exercised`. For each of twelve finished tasks (four prompts on three
  protocols), `finished_tasks` in the receipt says whether a call followed and which one; read them
  before the start, because a client would run such a call.
- **Private.** `--only private` draws the twelve recorded prompts for about five minutes on the ordinary
  server. Replies and logs stay in the private directory; the receipt holds counts and labels. No close
  at all is a valid result. The forced variant of that part is not used.
- **Context limit.** This build serves `--max-context 409600`. All parts that start a server use that
  limit, and the start script refuses a receipt with another one. The fallback `deepseek-main-next` also
  serves 409,600 by the owner's decision of 2026-12-21, although its gate ran at 262,144: its server code
  already served 1M-token prompts on 2026-12-17. The start script still requires that build's receipt to
  show 262,144. Older builds keep 262,144.
  `longctx` sends about 390,000 tokens of synthetic records with three needles, short requests during its
  prefill, a prompt of about 411,000 tokens that must be refused with `context_length_exceeded`, and a
  next turn that must reuse the whole prompt. It fails on wrong answers, a wrong error or lost cache.
  Waiting times are only reported. The limit reserves almost no memory: a request reserves its prompt
  plus its output allowance, which shrinks above 376,833 prompt tokens for the default 32,768.
  The pool of 2,970,000 tokens holds seven conversations of full length.
- **Parity.** Twelve lanes of random tokens, prefilled in replay mode and decoded with the same inputs
  under both splits. Graph and eager logits must be identical within each run. Between the splits, the
  mean KL must stay within 0.025. The top token must agree on 95% of the rows, or on as many as batching
  alone leaves equal in the `ranked` run, less 3 points: on random tokens decomp reaches only about 93%
  there. The gate prints INSPECT for a top-1 result within 3 points below the limit, or a mean KL above
  0.018. After a failure the logits stay in the attempt's directory.
- **Comparison with `deepseek-main-next`.** The `ranked` arm stands for it, so no A/B of the two binaries
  is planned: apart from the 5090's faster expert decode loop no kernel, Op or GPU schedule differs,
  `ranked` places every record as before, and the loop guard costs about 25 ns per token on the CPU.
  After `ab`, the gate also prints the `ranked` visits against that build's own visits of 2026-12-21 for
  the same prompts and seeds, and flags a placement that differs from that build's. The visits ran hours
  apart, so only a clear loss there (an interval wholly below zero at C4 or C6) calls for a direct A/B.

## The deepseek-1214-short-loops check

`deepseek-1214-short-loops` extends `deepseek-main-next` at `6dd2bfea8` and builds into
`/build/deepseek-1214-short-loops`. `deepseek_short_loops_gate.py` on that branch checks only its two
loop rules (docs/serving.md) and has its own pins, container name and receipts under
`out/tmp-prod/deepseek-1214-short-loops-gate/`; it does not replace the gate below, whose pins it
leaves alone.

```sh
python3.11 -B out/tmp-prod/deepseek_short_loops_gate.py --dry-run
python3.11 -B out/tmp-prod/deepseek_short_loops_gate.py --execute
```

It needs both GPU locks and a stopped production, takes about 7 minutes (cap 10, one hash pass of the
inputs included) and starts the server twice:

- **Forced loops:** a frequency penalty of -2 rewards repetition, so sampling itself falls into loops.
  Chat sends it, and Messages takes it from the server's default. The part fails unless at least one
  reasoning loop was cut on each protocol, or if a cut loop shows the client more than 32 copies.
- **Production sampling:** requests to write 700 zeros into a tool argument, which must be drawn
  again once and then delivered at least once, and ordinary questions, count-ups and a small tool
  call on both protocols, which must never be cut.

Whether a prompt loops is sampled, so a run that exercised too little fails as such and names the
missing case. All prompts are synthetic.

## The deepseek-1214-close-continue check

`deepseek-1214-close-continue` extends `deepseek-1214-short-loops` with the hidden-close rule
(docs/serving.md) and builds into `/build/deepseek-1214-close-continue`.
`deepseek_close_continue_gate.py` has its own pins, container name and receipts under
`out/tmp-prod/deepseek-1214-close-continue-gate/`, and reuses the short-loop gate's code without
changing its pins.

```sh
python3.11 -B out/tmp-prod/deepseek_close_continue_gate.py --dry-run
python3.11 -B out/tmp-prod/deepseek_close_continue_gate.py --execute
python3.11 -B out/tmp-prod/deepseek_close_continue_gate.py --execute --only private
```

It needs both GPU locks and a stopped production. Parts, with estimated and maximum minutes; each
launch verifies its inputs once, which takes about 3 of them:

- **loops** (7, cap 10; default): the short-loop checks above, on this build.
- **close** (5, cap 10; default): one server with `NINFER_DEEPSEEK_FORCE_CONTENT_CLOSE=1`, a
  qualification switch that makes the close the only eligible token after the first sentence of the
  answer. Synthetic requests on Chat, Responses and Messages: tasks that still need a call, tasks the
  tool already answered, chats without tools, and thinking requests. It fails if text from after a
  dropped close reaches the client, if a hidden close lacks one outcome, or if the rule touches the last two groups. A finished task that goes on to another call, and a
  protocol on which no call followed a hidden close, are the model's choice: they are listed, not failed. A next turn after each released call must reuse exactly the previous prompt less its last
  token.
- **private** (11, cap 15): the twelve recorded prompts that production ended on a close, drawn for
  about five minutes with production sampling, the recorded seed first. A close is rare (about one
  draw in twenty), so a run may show none.
- **private-forced** (9, cap 13): each of those prompts once with the forced close.

Replies and server logs of the private parts stay under
`/home/battlefront/ai/deepseek-1214-calib/private/nothink-close-ab/close-continue-runs/`; receipts
hold counts and labels only.

## Run after production is stopped

```sh
python3.11 -B out/tmp-prod/deepseek_main_gate.py --dry-run
python3.11 -B out/tmp-prod/deepseek_main_gate.py --execute --only engine
python3.11 -B out/tmp-prod/deepseek_main_gate.py --execute --only recovery
python3.11 -B out/tmp-prod/deepseek_main_gate.py --execute --only c16
python3.11 -B out/tmp-prod/deepseek_main_gate.py --execute --only ab
out/tmp-prod/start-deepseek-1214.sh --pack max-1214-protected-03u4n --dry-run
```

| Part | Estimate | Cap | Resumes by |
|---|---:|---:|---|
| `engine` | 16 min | 22 min | test case |
| `recovery` | 8 min | 10 min | whole part |
| `c16` | 9 min | 13 min | mode (K0, K5, adaptive) |
| `ab` | 47 min | 55 min | restart pair |
| all | 80 min | 100 min | |

Run each part as its own `--only` step. Without `--only`, or with several, a failed `recovery` stops
the run before `c16` and `ab`. The estimates come from
earlier Engine logs, server starts and decode rates, not from a run of this gate. Times start
after both locks are acquired and include one hash pass of the artifact and n-gram table per
launch (about 3 minutes). Repeat a command to resume it. Receipts are under
`out/tmp-prod/deepseek-main-next-gate/`: `engine.json`, `recovery.json`, `c16.json` and `ab.json`,
then `complete.json` once all four exist and every main server used the same expert placement. `complete.json` records
completion of the campaign; it holds the speed verdict below but is not a deploy approval, and the
launcher accepts it whatever the verdict says.

The gate neither stops nor contacts production. It checks that production and the legacy server
are down, waits for both GPU locks without a scheduled start time, and re-acquires the same lock
inodes inside a network-isolated container. The worker and GPU children inherit the descriptors.

The plan binds both servers, the Engine and sampler tests, the inputs, the private recovery cases
and the gate scripts. The test hashes are pinned in the script for the exact main server they were
built with; a new build needs a new entry. The worker copies the four binaries into a private in-memory directory, hashes the copies,
and runs only those, so a rebuild in the shared volume cannot change the bytes under test. A
served receipt is written only after its server passed the closing liveness and allocation checks.

**Engine.** First the sampler regression (at most one minute, 5090 only): a suppressed token that
the draft proposes with full mass must never be accepted or drawn when the uniform is exactly zero,
for greedy, ordinary and p-less verification. Then replay and profile-specific retained/SSD transitions on 03u4n and the ordered helpers.

**Recovery.** One server start with the production flags and one wave of 16 thinking-off requests
of at most 3,072 tokens. Two synthetic probes, on Chat Completions and Anthropic Messages, ask for
400 repeated lines before a call. The model may shorten them, so a probe without a forced opener is
reported as not exercised; the part fails if neither probe was forced. A forced probe must end in
one valid call after its text, a clean stop or the documented recovery error, and the Chat log
probabilities must cover exactly the published text. Seven requests restart recorded
December 16 answer loops: the original conversation, about 2,000 tokens of the looped answer, and a
request to continue. Their outcomes are reported, and only a server error or misordered output
fails, because the model may leave the loop by itself and a forced call is still sampled. Seven
normal turns of the same sessions, whose answers ran up to 2,708 tokens before the call, must never
be redirected: any control with a forced opener fails the part; their rebuilt prompts match the recorded token counts exactly. The recorded loops
came from the 1017 model, and their request bodies were never captured, so this is a rebuilt replay.
Prompts, replies and the server's logs stay under
`/home/battlefront/ai/deepseek-1214-calib/private/loop-recovery/`; `recovery.json` holds only
counts and labels. `rebuild.py` and `bodies.mjs` there regenerate the cases.

**C16.** Three main starts at 16 lanes and the production KV budget (2,970,000 requested tokens):
fixed K0, fixed K5 and adaptive, each with a warm-up and two measured waves. The server captures
the plain K0 graph of every width before it is ready, so K0 must replay with no later preparation.
A drafting arm must be captured at its first full-width use, warm-up included, and then replay.
The ramps between waves use more shapes than the device keeps, so an arm may be recaptured at the
start of a wave; a recapture while its wave runs at full width fails. `graph_turnover` in each
receipt counts evictions, recaptures and drafting shape switches at every width. The server's
graph cache replaces its least recently used shape at the free-memory floor, so in the adaptive case
recaptures should stay well below shape switches; near-equality means that it still thrashes. The
adaptive server also runs the `thinking.type=disabled`
smoke. The server logs graph allocation failures even if eviction allows a retry; any fails.

**A/B.** Six pairs of adjacent visits, alternating AB and BA; every visit is a fresh server start
with the production flags. Prompts and seeds match within a pair and differ between pairs. Pairs
2 and 3 reverse the cell order.

| Width | Cells per visit | Pairs | Purpose |
|---|---|---:|---|
| C4 | code and prose, 3 waves each, 512 measured tokens per lane | 6 | decision, target half-width 5% |
| C6 | code and prose, 2 waves each, 512 measured tokens per lane | 6 | decision, target half-width 5% |
| C1, C2 | code and prose, 3 and 2 waves, 256 tokens per lane | 4 | screen for a slowdown of about 10% |
| C12, C16 | code, 1 wave, 256 tokens per lane | 4 | screen for a slowdown of about 10% |

Each cell first runs a full-width warm-up that must include at least 12 rounds without a graph
preparation. Production does not log preparations; it runs only K0 from C4 up, whose graphs exist
before readiness, so there the check covers full width alone. A wave in which a stream ends before
the window is replaced whole, at most twice, under the same rule in both arms, and counted.

The primary metric is `full_width_tok_s`: client wall-clock decode of all tokens while every lane is
inside the window, output ranks 32 to 544 (288 for screens). `ab.json` gives the mean
main/production ratio per width and panel with a 95% Student t interval over restart pairs, every
pair's delta, each arm's spread across visits (an upper bound on restart noise, since prompts
differ between pairs), and whether the half-width met its target. The speed verdict is `pass` if the
interval's lower bound is above 0 at C4 and C6 and above -10% at C1, C2, C12 and C16; otherwise it
is `inconclusive` and names the widths. The cohort rate, from the first lane's first rank to the
last lane's last, is secondary: it includes the arrival stagger and the wait for the slowest lane,
which penalizes drafting because plain lanes advance in lockstep, and which a server that refills
finished lanes does not pay. The code prompts offer a tool but set `tool_choice` to `none`, because
a call would end the turn early.

Each arm must keep one expert placement across its restarts. If the arms' placements differ, the
run continues, records both digests and sets `placement_differs` in the verdict: each build would be
deployed with its own placement.

Lanes and waves are never counted as independent replicates. The per-visit records add p95
inter-token gap, forward-only round time (max-c2's `replay_ms` is already forward-only; main
subtracts `settlement_ms`), tokens per round, arm counts, acceptance and graph preparations.
