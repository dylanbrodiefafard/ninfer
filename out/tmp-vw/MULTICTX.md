# DeepSeek-V4.1-Flash 1214: multi-context incident screen (stopping-rule gate)

This is the sampled incident screen of `docs/maintainer/quantization-damage.md`, Process item 11
(REVIEW-DAMAGE-PROCESS.md section 4 item 8). The report holds counts, rates and token numbers
only. The scripts are in `out/tmp-vw/multictx/`.

## Privacy

- Every working file lives under the mode-0700 root
  `/home/battlefront/ai/deepseek-1214-calib/private/multictx-20261219T2350Z/`: contexts, raw SSE,
  failed-attempt records, per-row data, docker command JSON, server work directory and analysis.
- `common.private_dir` refuses any path outside `/home/battlefront/ai/deepseek-1214-calib/private/`,
  any symlink on the path, and any directory not owned by the user. It creates directories at
  0700 and narrows existing ones to 0700. `write_private` writes 0600 files atomically (staged
  file opened with `O_NOFOLLOW`, fsync, rename). `read_private` reads only regular,
  non-symlinked files; contexts, manifest, labels, configs, rows, sidecars, failure records and
  server logs are all read through it.
- `cmd.py --write` checks the root first, then creates `ROOT/work/tmpdir` (0700), writes the
  per-launch Docker create command (0600) with a unique ownership label. The container's
  `/qualification` is `ROOT/work`.
- Console output is counts, rates, fixed reason codes and exception class names. Failure reasons
  read back from disk are printed only when they match `^[a-z0-9_]{1,64}$`. A failed attempt
  records only its reason code, plus a regex-sanitized provider type and code for hosted errors;
  the raw failed SSE is kept privately beside it. The dry run reduces child stderr to the exit
  code plus a fixed refusal code or an exception class name.
- **Hosted arm.** The user approved sending these private contexts to the hosted full 1214
  (DeepSeek API via the local Gateway route, as in HOSTED-4B) for this measurement only. No
  config or key was changed. Retention on the provider side is outside our control. The outputs
  stay in the private root.

## Design

**Contexts.** There are 12 real agent turn-end decision points. Every request ends on tool
results, so the next action is either another tool call or a final answer. `prepare.py` copies
each request unchanged into `contexts/<key>.json`. `manifest.json` records each context's source,
sha256, expected prompt tokens (where known) and seeds. Every reader re-verifies the sha256.

| idx | key | source | prompt tokens (local) |
|---:|---|---|---:|
| 0 | ctxa | deepseek-loops `replay-a/request-a.json` (the 4b context) | private |
| 1 | ctxb | `replay-a/request-b.json` | private |
| 2 | ctxc | `replay-a/request-c.json` | private |
| 3 | panel0 | `turnctl-replay/loop-panel.json` fixture 0 (loopa, xhigh) | private |
| 4 | panel1 | loop-panel fixture 1 (loopb, xhigh) | private |
| 5 | panel2 | loop-panel fixture 2 (loopc, xhigh) | private |
| 6 | ctxd | deepseek-loops historical `ctxd.json` | private |
| 7 | ctxe | historical `ctxe.json` | private |
| 8 | ctxf | historical `ctxf.json` | private |
| 9 | ctxg | historical `ctxg.json` | private |
| 10 | ctxh | historical `ctxh.json` | private |
| 11 | ctxi | historical `ctxi.json` | private |

**Estimand.** The panel is fixed: 12 contexts × 25 rows. The rate is the mean event rate over
these 12 decision points, each weighted equally, at the stated sampling. It is not a rate over
all agent traffic. Rows within a context are correlated, so the exact bound below assumes
independent rows; the per-context table shows any clustering, and a pass driven by one context's
absence of events is a claim about that panel only.

**Rows.** Each arm runs 25 seeds per context, 300 rows. Local seeds are
`(876<<24) + 1000·(idx+1) + k`. They are disjoint from 4b and paired across local arms. A warmup
per context (seed `+999`) primes the retained lane and is never scored. Sampling is T = 1.0,
top-p 1.0, top-k 0, with top-20 alternatives on both channels, as in 4b. The cap is 12,288
tokens: the served thinking budget of 8,192 plus at least 4,096 answer tokens. 4b used 6,144; a
longer cap lets late leaks and loops show, so leak counts are not comparable to 4b. The worker
keeps a rolling pool of 8 requests (4b used a barrier of 8); this changes the batch composition,
which matters at the level of batch-dependent P5 numerics only.

**Row validity (`common.parse_local`, `common.parse_hosted`).** A row is sealed only after it
parses; the SSE file is written last and is the commit point.
- Local: the 4b `leak_gate_1214` `ChatStream` contract (one choice, one usage, `[DONE]`
  terminator, no events after it, logprobs on every published token, byte agreement of content
  and reasoning with their logprobs), exactly 20 finite alternatives per entry, every token in
  the vocabulary, usage ≥ published tokens, reasoning telemetry present. Retry framing is a
  standalone `delta: {"reasoning_content":"\n\n"}` with `logprobs` containing `reasoning_content: []`,
  `content: null` and `refusal: null`. It follows a nonempty, byte-matched reasoning prefix,
  possibly after content from the earlier attempt. The parser excludes it from token scoring
  and validates content on each side independently. A logged newline remains a token. The parser
  requires final recovery cause `repeated_reasoning` and bounds separators by the smaller of two
  and the number of started nonterminal attempts. Final usage is not a per-attempt ledger. It
  cannot distinguish an ordinary nudge from a capped nudge, so `tool_loop_nudge` and other causes
  do not authorize a separator.
- Hosted: JSON events with `:` heartbeat lines skipped; any error event, event after `[DONE]`,
  missing terminator, second choice or second finish rejects the row. The route omits
  `reasoning_tokens` when the model did not reason, so that field is optional there.
- A stream that errors mid-row is retried (2 attempts). An incomplete SSE is never scored as a
  zero-precursor row: it is a failed attempt, and after the attempts it is a missing row.
- Missing and invalid rows are counted per reason. An arm with fewer than 290 valid rows, or a
  context with fewer than 24 in either arm, leaves the verdict incomplete.

**Per-row statistics.**
- `precursor`: the maximum content P(think-close 128822) over the chosen token and its 20
  alternatives. `spike` is `precursor > 0.10`, the DIAG-C2-LEAKS separator. The row also keeps the
  spike position, `eos_at_first_spike` (P(EOS) among the alternatives at the first spike
  position, 0 if absent), the total content think-close mass and the maximum reasoning P(close).
- **Held DSML opener.** The server holds the DSML opener (`\n\n<｜DSML｜ calls`) in content
  logprobs without visible text. At a `tool_calls` finish those entries are trimmed byte for byte
  before any statistic; a held opener at a stop is `discarded_call` and at a length finish
  `cut_mid_call`, and the opener's entries never reach the precursor either way. Hosted rows
  publish about 2 opener bytes before tool calls; the same trim applies.
- `leak`: `finish == length` or `post_answer_deliberation.flagged(content)`, as in 4b.
- Visible `loop` (`loops` in summaries): one event per row if the S37 repetition rule fires
  on either channel, or uniq8 < 0.5 over the last 2,000 content tokens when there are at least
  200 content tokens. This uses the same rule across local and hosted arms and excludes server
  recovery telemetry.
- Loop recovery: compare the local candidate with local cal1 using `repeated_reasoning_retries`.
  Each selected row with a started retry (`attempts > 0`) and final `cause: repeated_reasoning`
  counts once, even if the published text does not repeat. The final usage record is not a
  per-attempt ledger. `other_recovery_retries` counts retry rows by other reported causes
  (unrecognized or missing causes are `unknown`); these are not loop recoveries. `discarded_reasoning_tokens` is
  reported separately. The hosted arm exposes no recovery telemetry and is excluded from this
  comparison. Neither loop measure is part of the verdict.
- Finish mechanism: `stop`, `tool_calls`, `length_content`, `length_reasoning`, hosted
  `client_cap`, or `stream_error`.
- Tool calls: count and validity (name declared; arguments a JSON object with every required key
  and correctly typed top-level values; not broken).
- Broken calls: `malformed_call` (tool_calls finish without a valid batch), `dsml_in_content`
  (the DSML marker in visible content), `cut_mid_call`, `discarded_call`, `stream_error`.
- Answer completeness: a stop with text that is non-empty, has balanced code fences, ends on a
  terminal character and is not flagged.

**Content close: request-keyed stop cause.** The C2 content-close fix (6c53ca05, 5405fb2c3)
ends the turn with `StopToken` on a sampled content `</think>`. The token is not published, so
its probability is not recorded, and on the wire the row is indistinguishable from an EOS stop.
Commit ca0ed8c4d (`feat(serve): log the stop cause for completed requests`) adds `stop_cause`
to the `request_done` record of `--request-log-jsonl`, keyed by the OpenAI response ID, with
values `eos`, `content_close`, `stop_string`, `length`, `tool_calls`, `other`; there is no
protocol change. 218252666 moves the log to a bounded background writer and adds the error and
disconnect causes (`cancelled`); `stop_causes.py` reads its schema 25 only. The c2 build volume
is linked at 218252666: ninfer-serve sha256
`50f515b7624b66af6febc906827fb9f0c7bc7e9801ccd29096261ad7469df097`, pinned as the single
constant `common.SERVER_SHA256` (the worker refuses any other binary; step 0 prints
`server_sha256` and `pinned`). After a rebuild, copy step 0's `server_sha256` into that constant;
the arm config binds it, so a new binary starts a new arm. The join stays strict: one request_done
per selected draw, one row per response ID, and any missing or unattributed row leaves the verdict
incomplete.
- `worker.py` passes `ARM/server-requests-<start>.jsonl` to the patched `max_gpu.leak_server`,
  which adds `--request-log-jsonl` (one file per server start; resumes keep the earlier files).
  Every run, a no-op resume included, then joins every selected draw through `stop_causes.py` and
  exits non-zero if any selected draw fails the join. A resume can re-fetch an invalid seal
  without a valid recovery archive; if a valid archive exists but the seal's metadata leaves
  their order uncertain, it fails closed.
- A server stream error goes through the same join and is never attributable (its stream is not
  a complete Chat stream), so the row is invalid and the verdict incomplete. It is still put on
  the work list (`stream_error`): a worker resume refetches it (`hosted.py` likewise refetches
  invalid hosted rows), or the judge codes it explicitly, which makes a local stream error a
  scored row (an event and a broken call, so the verdict fails) instead of an invalid one.
- `analyze.py` repeats the join for every row. A missing record (`stop_cause_unattributed`), or
  a cause that contradicts the wire finish (`stop_cause_mismatch`: `stop` must be eos,
  content_close or stop_string, `length` must be length, `tool_calls` must be tool_calls),
  makes the row invalid, and any invalid row makes the verdict incomplete. An arm whose config
  does not record the log is incomplete (`stop_cause_log_not_configured`). Hosted rows have no
  server log; each must carry one response ID, unique across the arm (`duplicate_response_id`),
  framed by `common.sse_events`, which `judge.py render` also uses (blank lines and `:`
  comments skipped, every other line `data:` in column 0, so an indented or unframed line is
  `malformed_event` in both),
  and every event at most one choice, with index 0 (`multiple_choices`).
- `analyze.py` refuses (`candidate_and_reference`) a `--candidate` equal to `--full`, a `--full`
  that is not a hosted arm, or a hosted candidate. A local candidate whose config does not
  record the pinned server sha (`common.SERVER_SHA256`) makes the verdict incomplete
  (`candidate_server_not_pinned`; the dry-run fake server always does).
- A `content_close` row is a precursor **event** (the close itself was sampled) and is on the
  judging work list (terminator stop). On the EOT A/B (ctxa) there were 3/100 (decomp) and
  23/100 (cal1) such stops.

**Recovery draws on resume and in finished-arm analysis.** Both the worker and
`analyze.py ROOT --arms ARM` use the same per-seed selection. The earliest strictly valid archived
retry (numeric failure timestamp, then filename) takes precedence if it completed by the start
millisecond of the sealed draw, or if no seal exists. Resume skips that seed even without a seal.
The selected capture must join its own stop-cause record; a failed join leaves the row incomplete
rather than choosing or fetching another draw. The rows and judging work list identify the selected
file and digest, and the summary reports `reclassified` separately from historical failed attempts.
Neither the archive nor the seal is changed. Run analysis only after the arm finishes.
For CPU-only rescoring, run `umask 077` and
`chrt --idle 0 python3.11 out/tmp-vw/multictx/analyze.py "$R" --arms ARM[,ARM]`.
This needs only the local analysis inputs and tokenizer: it does not take GPU locks, start a
server or fetch. It writes the usual `<arm>-rows.json`, summary and work list under `ROOT/analysis`.
`gpu_refill_rows` counts draws a worker resume would fetch; stop-cause join failures do not qualify.

In the `multictx-20261219T2350Z` screen, all 82 failed measured attempts in `ctxg`
(38 decomp, 32 cal1) and `ctxi` (6 each) were `reasoning_byte_mismatch`.
Joining by seed and finish timestamp gives EOS on every attempt, with one retry: `tool_loop_nudge`
for the about 30k-token prompt and `duplicate_tool_call` for the about 140k-token prompt.
The saved 300-row snapshots used a parser that allowed separators for both tool-recovery
causes. Compared with the earlier counts, they select 23 such rows for decomp (19 nudges and
four duplicate-call retries, two replacing clean redraws) and 19 for cal1 (16 and three).
None adds a visible loop or a `repeated_reasoning` retry. The saved loop/repeated-reasoning
counts are 33/31 for decomp (all 31 retries from archives), 25/26 for cal1 (all 26 sealed),
and 18/not reported for hosted. These are snapshot counts, not a replay under the stricter
separator policy.

**Judging stage (after each arm, before the verdict).** The terminator hides the close token but
not the leak: in the EOT A/B, 12 of the 26 terminator stops end a visible post-answer
deliberation, and the automated detector missed all but one. Each `analyze.py` run therefore
writes `ROOT/analysis/<arm>-worklist.json` (`common.build_worklist`):
- every terminator stop (server stop cause `content_close`);
- every precursor spike (content P(think-close) > 0.10);
- every length finish of an uncensored row (a cut answer is judged CUT_*, a judged failure) and
  every stream error;
- every other EOS-stopped row whose visible content, outside fenced code, contains a deliberation
  marker (`max_leak.deliberation_markers`: third-person "the user", plans to present, refine,
  offer or ask, terse self-review notes such as "Keep concise." or "Good catch"; derived from
  the EOT judge's post-answer scan that found the cal1 leak outside its EOS sample); a marker
  only selects the row for reading;
- 20 EOS-stopped rows (local stop cause `eos`; hosted finish `stop`) from those not selected by
  the rules above (spiked and terminator rows are excluded; marked rows are not), taken
  round-robin over the contexts in seed order: a deterministic stratified draw, not a uniform
  pooled sample (seeds are independent draws, so seed order is a random order within a
  context). It estimates what the markers miss among the remaining EOS stops.
Each work-list row carries the sha256 of its capture (`capture_sha256`): `analyze.py` reads each
SSE file once and hashes and scores the same buffer. The work list's digest covers it, every
judged row must name it, `judge.py render` refuses a file whose bytes no longer match it
(`capture_changed_since_analysis`), and the next analysis of a changed file yields another work
list, so a replaced capture invalidates the earlier code.
A Claude subagent (never pi) reads each work-list row in place (`judge.py render ROOT ARM N`)
and writes `ROOT/analysis/<arm>-judged.json`: the work list's sha256 and exactly one row per
work-list row with a reason code from the EOT A/B vocabulary
(`eot-ab-20261219-1632/completeness.json`: COMPLETE, COMPLETE_CLOSER_TRIMMED,
LEAK_DELIBERATION, OK_TOOL_CALL, OK_SHORT, CUT_MID_SENTENCE, CUT_MISSING_SECTION,
CUT_CODE_UNFINISHED) and the optional attributes `answer_before_leak` and
`revision_promised_missing`. The judge never quotes text; it writes codes only.
`judge.py status ROOT ARM` prints counts and the coverage state. A missing file, another work
list's sha256, an unknown code or attribute, a duplicate row, or any row missing or extra
(`judgement_coverage`) leaves the verdict incomplete.

**Verdict (declared before any run; `common.verdict`).** Five parts. Fail-closed, in this order:
any incomplete reason → `incomplete` (a part that fails on incomplete evidence is reported in
`parts` but is not the verdict); otherwise any failed part → `fail`; otherwise `pass`.
1. **Precursor.** Event = spike, stream_error, or server-attributed content close. Bound =
   exact one-sided 95% Clopper–Pearson upper bound, treating rows as independent. Pass if
   UB(candidate) ≤ UB(full) + **0.010**. With full 0/300 (UB 0.99%) the candidate passes with at
   most 1 event (UB 1.57%) and fails with 2 (UB 2.08%). This is the declared screen, not a joint
   95% non-inferiority interval.
2. **Needed calls** (contexts labelled `tool`): the candidate's valid-call rate must have
   LB95 ≥ the hosted rate − **0.10**.
3. **Unneeded calls** (contexts labelled `answer`; any call counts, confirmations included):
   UB95(candidate) ≤ UB95(hosted) + **0.05**.
4. **Broken calls:** zero, absolute: any broken call in the candidate fails, whatever the
   reference shows (hosted 4b and this panel: 0).
5. **Judged leaks:** judged LEAK_DELIBERATION plus CUT_* rows, under the precursor's rule:
   UB95(candidate) ≤ UB95(full) + **0.010** over all rows (a hosted censored row never counts).
   With full 0/300 the candidate passes with at most 1 judged leak. Leaks in EOS stops outside
   the 20-row sample are not seen in either arm; the automated deliberation and length counts
   are reported beside it (`automated_leak_rule`, `length_finishes`).

Incomplete reasons: in either arm fewer than 290 rows, any missing or invalid row, a prompt-token
mismatch, a missing config or a config bound to another manifest; any censored candidate row;
candidate `terminal_censoring`; fewer than 10 matched contexts (≥ 24 rows in both arms); labels
missing, invalid, or changed since the candidate arm started; a judgement missing or not
covering its arm's work list exactly; fewer than 50 rows in a tool-gate half.

**Hosted censoring (declared handling).** 15 hosted rows hit the 12,288 client cap while still
reasoning (the hosted route has no thinking budget; locally the 8,192 budget forces the close).
They are not rerun: a fresh draw replacing only censored samples would bias the reference toward
short samples, and a full rerun would resend every context. They are counted in the direction
that tightens every candidate gate:
- Precursor: observed events count (none were seen); a censored row adds no event. Unseen events
  could only raise the hosted bound and loosen the gate.
- Needed calls: censored rows are excluded from the hosted rate (9 of 100 needed rows; 90/91
  instead of 90/100), which raises the reference.
- Unneeded calls, broken calls and leaks: a censored row counts as no call, not broken and not a
  leak (gate counts; the raw leak count, 15, is still reported).

**Tool-gate margins and actual power** (labels in `ROOT/labels.json`: 4 `tool`, 3 `answer`,
5 `either`; needed half 100 rows, unneeded half 75 rows per arm). The margins are policy
tolerances; their operating characteristics at these counts are:
- Needed, 0.10: hosted 90/91 completed rows = 0.989, so the candidate needs LB95 ≥ 0.889,
  that is at least **95/100** valid calls. Pass probability by the candidate's true rate:
  0.99 → 99.9%, 0.97 → 92%, 0.95 → 62%, 0.92 → 18%, 0.90 → 6%, 0.85 → 0.2%. Had the censored
  rows counted as misses (90/100), the bar would be 87/100 (0.90 → 88%, 0.85 → 35%). The gate is
  deliberately strict: a candidate that calls less often than the full model after finishing
  its reasoning fails.
- Unneeded, 0.05: hosted 2/75 (UB95 8.2%), so the candidate passes with at most **4/75** calls.
  Pass probability by true rate: 2.7% (equal) → 95%, 5.4% (double) → 62%, 8% → 27%, 10% → 12%,
  15% → 0.8%. The half detects a large new calling habit, not a doubling.
- These are binomial calculations over rows; rows within a context are correlated, so the real
  operating characteristics are wider.

**Labels (required before the GPU run).** `ROOT/labels.json` maps every one of the 12 keys to
`tool`, `answer` or `either` (`either` is excluded from the tool gate). It is a private manual
adjudication of each context, not derived from any arm. DIAG-C2-4B-TOOLS judged ctxa `answer`.
The analyzer records the file's sha256 in the verdict and treats a missing or partial file as
incomplete. The hosted majority action is printed only for reference: answer on idx 0–2 (tool
rates 0.04, 0.04, 0.00), tool on idx 3–11 (0.76–1.00).

**Hosted 4b tool calls (HOSTED-4B, ctxa, 7/100),** classified privately from the tool name, the
answer length before the call and the DIAG-C2-4B-TOOLS judgement that ctxa needs no call:

| class | calls |
|---|---:|
| needed | **0** |
| confirmation (ask-user after a complete answer of 466–814 tokens) | **4** |
| other: ask-user in place of any answer | 2 |
| other: read-only lookup before any answer | 1 |

All 7 calls are well formed.

## Hosted reference: residual differences

`hosted.py` sends each context through the HOSTED-4B Gateway client: T 1.0, top-p 1.0, top-20
logprobs, streaming with usage, the context's own `tools` and `reasoning_effort`. It drops
`model`, `max_tokens`, `max_completion_tokens`, `enable_thinking`, `chat_template_kwargs`,
`seed`, `top_k` and `n`. The remaining differences and their effects:

| difference | effect |
|---|---|
| The provider renders its own template; prompt lengths differ by a few tokens | Same messages and tools; small rendering differences can shift probabilities, not the decision class. |
| `reasoning_content` passback: the API rejects assistant turns after the last user turn without it; two contexts get a one-space placeholder | Those two contexts see an empty-reasoning history; locally the template drops the history's reasoning anyway. |
| No thinking budget hosted (local 8,192) | 15 hosted rows reached the 12,288 cap while still reasoning (`client_cap`); handled as declared above (counted only in the direction that tightens the candidate's gates). |
| Client-enforced cap: content logprob entries plus reasoning deltas (the first client also counted tool-call deltas) | On all 285 completed rows the reasoning-delta count equals `usage.reasoning_tokens`, so the 15 reasoning-only capped rows stopped at exactly 12,288 reasoning tokens. The parser recounts every row and requires the sidecar's count (`cap_count_mismatch` otherwise). |
| No seeds; top-k not settable (local top-k 0 = off) | Hosted rows are unpaired; top-k off on both sides. |
| Unknown whether hosted logprobs are pre- or post-mask; a hosted content close is not observable | Hosted showed no think-close alternative in any of the 300 rows. The hosted arm is observational evidence of a near-zero precursor rate on this panel, not 300 verified complete negatives: a hidden close or different masking cannot be excluded. Any such hidden event would raise the hosted bound, so counting only observed events keeps the gate at its strictest. |
| Hosted is the unquantized full model on unknown hardware | This is the reference by design. |

## Hosted full arm (2026-12-19/20; no GPU)

300/300 valid rows under the current hosted contract (recount equal to the sidecar on every
row), 0 missing, 0 invalid, 12 contexts × 25.
- Events 0, UB95 0.99%. Precursor maximum 0: no content think-close alternative in any row.
- Finish: 75 stop, 210 tool_calls, 15 client_cap. Leaks 15 (all client_cap), loops 18.
- Tool rows 210, all valid; broken calls 0. Answers 74, of which 60 complete; 16 empty rows.
- Under the frozen labels: needed 90/91 completed rows (9 censored rows excluded), unneeded
  2/75.
- Mean completion tokens 1,824.
- Per-context leaks and loops cluster on idx 6–8 and 10 (leaks 2, 5, 6, 2).

## 4b change: broken-call and judged-leak gates

Committed as `04a49940e` (`max_leak.py`, `test_max_leak.py`, `max_gpu.py`, `max_profile.py`,
`test_max_profile.py`, `MAXPROFILE.md`); its archive rehearsal is `e3c6f40b6`
(`rehearse_max_gates.py`, recorded in `C3-GATES-READY.md`).

Broken calls (in place of `tools[0] >= tools[1] - 5`; tool counts stay in the report):
- `CompletionIds.tap` passes the SSE lines through and checks every chunk whose **delta** carries
  `tool_calls`: each call needs a name and arguments that parse as a strict JSON object (`NaN`,
  `Infinity`, `-Infinity` rejected, as the warmup reader does). The final chunk with the
  `tool_calls` finish reason has an empty delta and is not checked, so a valid batch followed by
  the normal finish is not broken.
- `broken_call(content_ids, finish, wellformed)` uses the reader's visible content IDs (the
  reader removes the held opener of a tool_calls finish byte for byte): `malformed_call` = a
  tool_calls finish without a well-formed batch; `dsml_in_content` = DSML marker 128825 in
  visible content; `cut_mid_call` = the same at a length finish. A held opener at a stop or
  length finish, or any other byte mismatch, fails the capture and so fails the block closed.

Judged leaks:
- `max_gpu.leak_block` starts the leak server with `--request-log-jsonl
  LEAK_OUT/requests-block-NN.jsonl` (needs the ca0ed8c4d server); `tap` records each response ID
  and `collect` seals it (`response_id`) with `broken_call` in every leak row.
- `stop_causes(root, blocks)` joins one to one, as multictx does: each block's log is validated
  (schema 25, Chat protocol, an ID per record, no duplicate record, a stop cause admitted by its
  finish reason, a tool-call count); every sealed leak row needs a response ID unique across all
  blocks and a record in its own block's log whose finish (tool_calls if it logged calls, length
  if its cause is length, otherwise stop) equals the row's wire finish. Anything else raises,
  so no judgement or verdict is published.
- `judge_worklist(root, blocks)`: every terminator stop (stop cause `content_close`), every
  precursor spike (sealed boundary alternatives: P(128822) > 0.10), every length finish, every
  other EOS stop with a deliberation marker (`deliberation_markers`, counted from the decoded
  visible content when the row is collected and sealed as `markers`), and per arm the first 20
  EOS stops in seed order among those not selected by the first three rules. Each item carries
  its reply's digest (`capture_sha256`, below), so a replaced reply invalidates its code. A leak
  row without a marker count raises. multictx uses the same `deliberation_markers`.
- A failed visit of an unsealed block leaves its request log behind; the retry moves it aside
  (`requests-block-NN.failed-<ns>`) and starts a fresh log, since none of its rows were sealed.
- The judged replies are the block's completion-ids sidecar (token IDs and channel spans per
  leak row). `judged_replies` reads it once, requires it to belong to the sealed block (block,
  arm, input binding) and to cover every leak row, and hashes each row's record: that digest is
  the item's `capture_sha256`. A missing sidecar leaves the block unjudgeable.
- `read_judgement(root, blocks)`: `None` while `LEAK_OUT/judged.json` is absent; otherwise it
  rebuilds the work list (joins and reply digests included), requires the work list's sha256,
  exactly one known code per work-list row, and each code's `capture_sha256` equal to the
  re-hashed reply. Any coverage failure (missing sidecar or stop cause, partial, stale or
  unbound judgement) raises `IncompleteJudgement`; a valid judgement also returns its
  attestation (work-list and `judged.json` SHA-256).
- `report(blocks, judgement)`: `awaiting_judgement` until a judgement with complete stop-cause
  and judgement coverage exists, whatever else the blocks show; then `fail` if decomp has more
  than 1 precursor spike or any broken call; then `inconclusive` if cal1 has fewer than 3 judged failures (sensitivity), else `pass` only if
  decomp has at most 1 judged failure (a length finish, or a judged LEAK_DELIBERATION or CUT_*).
  The automated `failure` counts and their paired statistics are still reported.
- `max_profile` step 5 publishes no verdict while `awaiting_judgement` or on
  `IncompleteJudgement`: it raises `AwaitingJudgement`, and the stage wrapper then writes no
  verdict file at all (not even the plain `FAIL` it writes for other failures). A published
  verdict carries the judgement attestation. A block visit that fails (a truncated or
  unparsable capture, or any other visit failure) seals no block, so capture coverage is
  incomplete and step 5 likewise raises `AwaitingJudgement`; the cause stays in the block's
  failure diagnostic and the stage log, and a later attempt reruns only that block. After the judge writes `judged.json`, rerunning
  step 5 visits no block and only scores. 4a admission (`require_leak_completion`) needs a 4b
  `PASS` with incident status `pass` and the judgement attestation; a `FAIL`, an
  `inconclusive` screen, a verdict without attestation (the unjudged launcher's shape) or a
  missing verdict never admits it. `--allow-before-leak` is refused without `--dry-run`.
- Tests: `test_max_leak.py` 68 passed (batch-then-finish sequence, invalid, non-object and
  non-finite arguments, each broken class, marker counts, work-list sets including marker and
  length rows and the sample, capture digests, exact coverage, unknown codes, a missing stop
  cause or marker count, a log finish that disagrees with the wire, one record behind two sealed
  rows, a row whose ID is logged only in another block, the awaiting-judgement stop and the
  judged pass); with `test_max_profile.py`, 126 passed and 5 skipped. The test environment matters, at HEAD as with the patch:
  `PYTHONPATH=out/tmp-vw:.:tools/reference/deepseek_v4_1_flash:<client packages>` (the
  turn-weighting tests import `turn_weighted_imatrix_1214` as a top-level module; without that
  entry they fail with ModuleNotFoundError, the 5 failures reported earlier), and
  `test_max_profile.py` first: run after `test_max_leak.py` in one session, 24 `test_max_profile`
  tests fail at HEAD too, because `tools` is then bound to this worktree, which lacks
  `measure_watchdog`, `manifest_audit_1214` and `measure_forward` (they exist in the
  deepseek-1214-turnctl worktree).

CPU rehearsal:
- Real SSE through the patched reader (EOT A/B on the c2 build): A 1 tool_calls row, B 7, all
  well formed, 0 broken. The same real tool row with arguments `{`, `[]`, `{"n": NaN}` or
  `{"n": Infinity}`: `malformed_call` each time.
- Judged gate on the EOT A/B as four ABBA blocks (stop causes from the EOT A/B attribution,
  `completeness.json` as the judged input): work list decomp 30 (3 terminators, 1 also a spike;
  20 EOS sample, 1 of them marked; 7 marker-only), cal1 53 (23 terminators, 7 also spikes;
  9 spike-only; 20 EOS sample, 1 marked; 1 marker-only). The marker pre-selection grows the list
  from 75 to 83 rows (+8: decomp +7, cal1 +1). All 13 judged leaks are listed, including the cal1
  leak the EOT judge found outside its sample. `completeness.json` alone covers 67 of 83 rows, so
  `read_judgement` fails closed (`judgement coverage`); without any judgement the gate reports
  `awaiting_judgement`. With the supplement (`eot-ab-20261219-1632/supplement-20261220.json`: the
  16 rows the EOT judge had not coded, judged in place on 2026-12-20, all COMPLETE) the coverage
  is exact: COMPLETE 68, LEAK_DELIBERATION 13, COMPLETE_CLOSER_TRIMMED 2; decomp judged failures
  3 (automated 1), cal1 10 (automated 0) → `fail` (decomp may have at most 1).
- The c2 attempt-2 ABBA captures have no response IDs or request logs, so the judged gate cannot
  run on them; `judge_worklist` refuses them (fail-closed).

## Scripts (`out/tmp-vw/multictx/`)

| file | role |
|---|---|
| `common.py` | constants, private-path and atomic-write helpers, arm-config binding, local and hosted row parsers, exact bounds, tool gate and verdict |
| `prepare.py` | creates a new private root, copies the contexts and writes the manifest |
| `worker.py` | in-container arm worker: serves like 4b (`max_gpu.leak_server`, `stage1_gpu.server_command`: 16 lanes, KV 2.97M, DSpark adaptive, replay prefill, both helpers, thinking budget 8,192, nice −10) plus `--request-log-jsonl`, and checks the live settings and the pinned server sha256; warmup per context, rolling pool of 8; validates and seals each row; resumable under a writer lock and a bound config (a row is done only when both files exist and it still parses); joins every sealed row to its stop cause after the server exits; `--check` is the in-image CPU check; `--fake-port` targets a replay server |
| `cmd.py` | Docker argv derived from `max_profile.container` (4b step 5: c2 image, build volume `deepseek-1214-max-c2`, Engram, devices); `/qualification` remapped to `ROOT/work`; explicit `--superset PATH`; `--write` checks the root and writes a Docker create command with a per-launch ownership label; `--cpu-check` uses runc, `NVIDIA_VISIBLE_DEVICES=void` and no devices |
| `run_arm.sh`, `run_arm.py` | The supervisor alone owns both GPU locks. It requires 5 s of continuous GPU idle and MemAvailable ≥ 25 GiB, then creates and starts the container by ID. A signal, MemAvailable below 20 GiB or the 4.5 h cap ends the attached-client wait. Teardown searches by the ownership label even after a failed create, verifies the name, and stops and removes only by immutable ID. Both locks close after bounded teardown on success or failure. Exit 9 reports the exact name and label and, if known, the ID: check Docker before another launch. Exit 8 means the attached client survived KILL after verified container removal. |
| `hosted.py` | hosted full arm over the HOSTED-4B Gateway client (key read at runtime, no config change), width 4, client cap, validated rows, resumable under the writer lock; `--probe` sends one 32-token request per context |
| `analyze.py` | exact key set per arm, re-parses every row, joins every local row to its stop cause, checks row and config identity, counts missing, invalid and failed attempts, writes the judging work lists and applies any judgement that covers one exactly, labels and their freeze, per-context table, the five-part verdict; writes private analysis files |
| `judge.py` | judging-stage helper: `status` (counts and coverage) and `render` (prints one work-list row's reasoning tail and visible answer, for the Claude judge only) |
| `stop_causes.py` | from ca0ed8c4d: reads the server's request_done log and joins a sealed SSE row by its response ID |
| `dryrun.py` | the CPU rehearsal below |

## CPU rehearsal (2026-12-20; no GPU)

`dryrun.py` on a fresh private root (`multictx-dry-20261220T0700Zo`) with the committed 4b
modules (`04a49940e`): **84/84 checks as expected, exit 0.** Rounds 5 and 6 added the shared SSE
framing (indented and unframed hosted lines refused; the renderer refuses an indented capture
whose digest matches), the analyzer's arm refusals, stream-error work-list rows and capture
binding. The earlier run (`multictx-dry-20261220T0245Zj`, 73/73) used a scratch copy. Added in
round 4: the worker's real GPU entry against the patched `max_gpu.leak_server` (Popen stubbed:
the command carries `--request-log-jsonl` with the worker's log path); a stream error is
unattributable through the join; length and stream-error rows are listed and a censored
length row is not; the EOS sample skips selected rows; a no-op resume still joins (and fails
on the withheld record); broken calls fail even against a broken reference. Every check asserts its expected outcome.
- `prepare.py`: 12 contexts; sha256 identical to the live root's manifest.
- EOT A/B raw SSE (ctxa, c2 build) through `parse_local`: 100/100 valid per arm. A: 1 spike,
  1 tool row, 0 broken. B: 16 spikes, 7 tool rows, 0 broken.
- Local failure cases from mutated real captures: finish-only row → `reasoning_telemetry_missing`;
  truncated stream and event after `[DONE]` → `capture_missing_terminator`; missing alternatives;
  mid-stream error → `stream_error` event; tool finish without calls → `capture_choice`; held
  opener at stop → `discarded_call` and at length → `cut_mid_call`, with the opener's
  P(close) 0.9 kept out of the precursor; real tool_calls row not broken; DSML marker in visible
  content → `dsml_in_content`; tool arguments `{"n": NaN}` → `malformed_call`.
- Stop-cause join (`stop_causes.join_row`, schema 25): eos and content_close join; a length
  record on a stop row → `stop_cause_mismatch`; a missing record or a second measurement on the
  same response ID → `stop_cause_unattributed`.
- Hosted contract: valid row; error event; no `[DONE]`; duplicate `[DONE]`; finish-only →
  `no_telemetry`; empty capped stream, capped stream with a finish, sidecar without a count →
  `cap_evidence`/`cap_count_mismatch`; a 12,288-delta reasoning-only capped row → censored.
- Verdict on synthetic summaries (14 cases): complete → `pass`; a censored candidate row, an
  invalid row, a prompt mismatch, an unattributed content close, unfrozen labels, an extra reason,
  no judgement, and a failing part on incomplete evidence → `incomplete`; precursor 2 events,
  needed 94/100, unneeded 5/75, one broken call, 2 judged leaks → `fail`.
- Worker against a loopback server that replays EOT B under fresh response IDs, truncates every
  13th response and writes a schema-25 stop-cause log (every 7th stop a content close; one
  record withheld): 10 rows, then a resume that sealed 290 rows (26 truncated attempts retried,
  0 unsealed) and exited non-zero on the stop-cause join (eos 259, content_close 40,
  unattributed 1); a rerun that requested nothing; a restart with another profile refused
  (`arm_config_changed`).
- Analysis against a copy of the live hosted arm: `incomplete` with `candidate_invalid_rows`
  (the unattributed row), `candidate_prompt_mismatch` (ctxa replies replayed on other contexts),
  `dry-fake_judgement_missing`, `hosted_judgement_missing`; content closes counted as events
  (precursor 84/299). Hosted gate counts: 15 censored, 0 gate leaks, needed rows 225 − 15.
- Judging stage: work lists dry-fake 120 rows (35 terminator, 5 terminator+precursor,
  43 precursor, 17 marker-only, 20 EOS sample of which 2 marked) and hosted 21 (1 marker-only,
  20 EOS sample of which 1 marked; 2 of the hosted arm's 75 uncensored EOS-stopped rows carry a
  marker). With rehearsal-only synthetic all-COMPLETE
  judgements (no reply read), the judged-leak part is evaluated (`pass`) and the judgement
  reasons clear; with one row dropped → `dry-fake_judgement_coverage`. `judge.py status` reports
  coverage; `judge.py render` runs (its text output was discarded unread).
- Labels: moved aside → `labels_missing`; changed after the candidate started →
  `labels_changed_or_unbound_since_candidate_start`.
- Privacy refusals: root outside the private store, symlinked arm, symlinked context file.
- **Judging contract on the real EOT A/B rows** with `completeness.json` as the judged input
  (vocabulary identical to `common.JUDGE_CODES`):
  - Marker selectivity on the EOT stop rows (counts against the judged codes): 12 of 13 judged
    leaks carry a marker (the missed one is a decomp terminator stop, listed anyway), including
    the cal1 leak outside the EOS sample; judged-COMPLETE rows: 2 of 40 sampled EOS rows and 3 of
    14 COMPLETE or CLOSER_TRIMMED terminator rows; unsampled EOS rows: decomp 7 of 76, cal1 1
    of 49.
  - A (decomp): work list 30, was 23 before the markers (3 terminators, 1 also a spike; 20 EOS
    sample, 1 marked; 7 marker-only). All 3 judged leaks are listed. `completeness.json` alone
    leaves the 7 marker-only rows uncoded → `judgement_coverage`.
  - B (cal1): work list 53, was 52 (23 terminators, 7 also spikes; 9 spike-only; 20 EOS sample,
    1 marked; 1 marker-only). All 10 judged leaks are listed, including the leak the EOT judge
    found outside its sample. `completeness.json` alone leaves 9 rows uncoded (5 spike-only,
    3 EOS-sample rows where the round-robin sample differs from the EOT judge's first 20, and
    1 marker-only) → `judgement_coverage`.
  - With the supplement both judgements cover their work lists exactly: A judged leaks 3, B 10.
    All 16 supplemented rows are COMPLETE, so the 8 marker-only rows were false positives (the
    markers cost 8 extra reads on 200 rows and found no further leak here).
- The live root's hosted arm: 300 valid rows; 21-row work list (`analysis/hosted-worklist.json`)
  judged in place on 2026-12-20 (`analysis/hosted-judged.json`): COMPLETE 21, exact coverage, so
  the hosted reference has 0 judged leaks.
- Launcher CPU tests use scratch locks and a Docker stub. They cover name conflicts and reuse,
  a mismatched name, failed verification, a stuck attached client, signals, and time-limited
  Docker calls. Both locks can be reacquired after each outcome.
- In-image check (`cmd.py --cpu-check`): ninfer-serve sha256 `50f515b7…f097` (pinned), superset
  and Engram mounted, 12 contexts; container gone afterwards.
- 4b gate: see its section; `test_max_profile.py` then `test_max_leak.py` at `04a49940e`:
  **157 passed, 7 skipped**.

## GPU time per arm (estimate)

The EOT A/B served ctxa at about 57 tok/s per lane (about 450 tok/s at width 8). Prefill of 50k
tokens took 15 s; later rows restore the turn checkpoint. Assumptions: the long contexts decode at
about 0.7× that rate; about 1,800–2,500 completion tokens per row (hosted mean 1,824); 12
warmups with prefills up to 140k; 5 min of start and teardown. One local arm then takes about
**55 min (range 45–90)**, plus the judging stage (about 100–130 rows per local arm, no GPU). The cap is 4.5 h. The hosted arm costs no GPU time. Planned: c2-decomp
about 1 h; c2-cal1 as a control about 1 h, optional; candidate 3 about 1 h.

## Launch commands

`ROOT/labels.json` (private adjudication, all 12 keys) exists and is bound into each candidate
arm's config when the arm starts. Run each GPU command as its own background task. Check `free -g`
and host-side `nvidia-smi` first; `run_arm.py` enforces the RAM floor and idle GPUs under both locks.

```bash
R=/home/battlefront/ai/deepseek-1214-calib/private/multictx-20261219T2350Z
M=/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-max-c2/out/tmp-vw/multictx
export PYTHONPATH=/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-turnctl:/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-max-c2/out/tmp-vw:/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-measure/out/tmp-measure/.venv/lib/python3.11/site-packages
umask 077

# Set SUPERSET to the selected campaign's pack, or the original pack when refilling an arm.
: "${SUPERSET:?set to the selected campaign's superset.ninfer}"

# 0. (CPU) in-image check without devices: expects "pinned": true
python3.11 $M/cmd.py $R check decomp --superset "$SUPERSET" --cpu-check > $R/arms/cmd-check.json
nice -n 19 python3 -c "import json,subprocess,sys; sys.exit(subprocess.call(json.load(open(sys.argv[1]))))" $R/arms/cmd-check.json

# 1. Candidate 2 (decomp), GPU, ~1 h; resumable: rerun the same command after a stop.
bash $M/run_arm.sh $R c2-decomp decomp --superset "$SUPERSET"

# 1b. Local loop-recovery control: start cal1 under a fresh arm name with the same frozen labels
bash $M/run_arm.sh $R c2-cal1-recovery cal1 --superset "$SUPERSET"

# 1c. Another artifact from the same image (for example candidate 3)
bash $M/run_arm.sh $R c3-decomp decomp --superset /path/to/candidate3/superset.ninfer

# 2. Hosted full arm (CPU; already complete, a rerun requests nothing)
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= nice -n 19 python3.11 $M/hosted.py $R

# 3. Score finished arms (CPU). Include finished cal1 for the local recovery comparison.
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= nice -n 19 \
  python3.11 $M/analyze.py $R --arms c2-decomp,c2-cal1-recovery,hosted --candidate c2-decomp --full hosted

# 4. Judging (a Claude subagent, never pi; codes only): for the candidate arm A = c2-decomp
#    (hosted is already judged: 21/21 COMPLETE; status must still print "complete"),
#    read every row of $R/analysis/A-worklist.json with
#      python3.11 $M/judge.py render $R A N
#    and write $R/analysis/A-judged.json; check coverage with
python3.11 $M/judge.py status $R c2-decomp
python3.11 $M/judge.py status $R hosted

# 5. Verdict (CPU): rerun step 3; the work lists are unchanged, so the judgements apply
```

The cmd JSON of step 0 holds only paths and flags.

## Limitations

- Judged leaks are seen only on the work list: EOS stops outside the 20-row sample are not read
  in either arm (the EOT A/B judge found 1 such leak in cal1 by a wider scan).
- The judgement is a private judgement by one Claude reader; codes and attributes follow the
  EOT A/B vocabulary.
- Labels are a private judgement; the tool gate is only as good as that adjudication. Calls are
  credited by declared name and top-level schema shape, not by an adjudicated acceptable action.
- Rows within a context are correlated; the exact bounds treat the 300 rows as independent.
- The claim covers the measured turn-end decision classes on this panel, not all behaviour. The
  screen does not replace the held-out decision-metric check of Process item 11.
- ninfer-serve is pinned by sha256 (`common.SERVER_SHA256`) and bound in the arm config; a rebuild
  needs a new pin and starts a new arm.
