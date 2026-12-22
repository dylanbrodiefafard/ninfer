# HTTP serving

`build/apps/ninfer-serve` loads one registered artifact and exposes OpenAI- and
Anthropic-compatible HTTP endpoints over one resident NInfer Engine.

## Start the server

```bash
./build/apps/ninfer-serve models/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  --host 127.0.0.1 \
  --port 8080 \
  --max-context 16384 \
  --kv-capacity 32768 \
  --max-concurrency 2
```

When `--model-id` is omitted, the server advertises and accepts the loaded container's exact
`identity.model_id`. An explicit `--model-id` remains a public HTTP alias override and does not
select or alter the artifact.

Vision is disabled by default: its weights, Vision scratch phase, and frozen request-transient
buffer are not allocated, and media
requests and token-count requests fail with HTTP 400 `vision_disabled`. Add `--vision` when the
server must accept image or video input. Speculative residency is likewise frozen by
`--spec none|dflash|dspark` and `--draft-tokens`. Omitting `--spec` inspects the artifact directory:
a supported Qwen3.8-27B NVFP4 file containing DFlash2 selects seven draft tokens, adaptive drafting
and the optimized proposal head. A Flash-Next companion selects adaptive drafting with a K3
ceiling, or K5 with `--expert-helper-pci` (the widest default arm of the running placement's table),
and the full shared head. A DeepSeek-V4.1-Flash file with its `dspark/` companion selects
adaptive DSpark with a K5 ceiling. A base file stays non-speculative. `--spec none` disables
speculation explicitly. MTP execution is disabled.
`--lm-head-draft` additionally loads the optimized proposal head. Qwen3.8-27B DFlash2 is available
when `dflash/` is present and can be combined with `--vision`; the text-only companion consumes
Vision-composed target hidden features. A fixed draft window verifies the chain `W=k+1` for `k`
in `1..7`. On RTX 5090, `--spec dflash --draft-tokens 7 --adaptive-draft --lm-head-draft` is the
recommendation for one to two concurrent requests under every sampler (at C>=4 under p-less,
`--draft-tokens 5` measured 1.6-4.3% higher before the tree arm, see
[K7 measurements](performance.md#dflash2-k6k7-verify-2026-09-29)): the picker learns per batch size between the
chain arms `{3..7}` and a packed best-first draft tree of the full window (`W=12`, captured for
batches of up to four), which wins in one-request rounds
([tree arm measurements](performance.md#dflash2-best-first-tree-arm-2026-10-03)). It chooses the
arm after each round by `argmax E[Y(arm)] / T(arm,C,L)`; see
[adaptive draft length](maintainer/qwen3.6-27b-model.md#81-adaptive-draft-length). Frozen
`--draft-tokens 4` stays `{4}` plus the tree arm when adaptive.
A later request cannot enable a capability omitted at startup.

## Endpoints

| Method and path | Behavior |
|---|---|
| `GET /health` | inference availability: HTTP 200 when available, HTTP 503 after worker failure or during shutdown |
| `GET /metrics` | Prometheus text exposition 0.0.4 |
| `GET /metrics.json` | the same snapshot as JSON |
| `GET /v1/models` | configured OpenAI model alias |
| `GET /v1/models/{id}` | lookup of the configured alias |
| `POST /v1/chat/completions` | OpenAI-style chat generation |
| `POST /v1/responses` | OpenAI Responses Core generation, state, typed Items, and SSE |
| `POST /v1/responses/input_tokens` | Responses prompt-token count without generation |
| `GET /v1/responses/{id}` | retrieve a locally stored terminal Response |
| `DELETE /v1/responses/{id}` | delete a locally stored Response |
| `GET /v1/responses/{id}/input_items` | list that Response's normalized input Items |
| `POST /v1/messages` | Anthropic-style message generation |
| `POST /v1/messages/count_tokens` | checkpoint-native expanded input-token count |

## OpenAI Chat Completions

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [
      {"role": "system", "content": "Answer concisely."},
      {"role": "user", "content": "What is speculative decoding?"}
    ],
    "max_tokens": 128
  }'
```

The endpoint supports:

- `system`, `developer`, `user`, `assistant`, and `tool` history;
- string content and ordered text, `image_url`, and `video_url` parts; tool messages accept a
  string or text parts only;
- `max_completion_tokens` and the legacy `max_tokens` spelling; these bound the output allowance
  (including reasoning), not cumulative work reported as `usage.completion_tokens`, which can
  exceed the limit after recovery;
- `temperature`, `top_p`, `top_k`, presence/frequency penalties, and a nonnegative `seed`
  (top-p/top-k/penalties are ignored by default p-less; `--no-p-less-sampling` opts out);
- one stop string or an array of stop strings;
- `logprobs` reports answer and reasoning token scores; `top_logprobs` (0 to 20, requires
  `logprobs: true`) adds ranked alternatives per token. See
  [Token log probabilities](#token-log-probabilities);
- non-streaming responses and server-sent event streams;
- `stream_options.include_usage`;
- function tools, tool choices, assistant tool-call history, and tool-result messages.
  Engine-owned constrained generation produces `tool_calls` only when the request includes
  current tool declarations and `tool_choice` is not `none`. Tool history alone does not
  authorize a new function. Markup on a
  tools-off request stays in `content` and ninfer-serve logs a warning.
- the top-level `reasoning_effort` field and DeepSeek-style `thinking.type` toggle;
- the `enable_thinking` extension and optional `thinking_token_budget` cap;
- `chat_template_kwargs.preserve_thinking` and the top-level `preserve_thinking` alias.
- the vendor `ninfer` object (`cache_write`, `capture_context_checkpoint`).

### Constrained output

Chat Completions accepts the standard OpenAI `response_format`:

```json
{
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "result",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": false
      }
    }
  }
}
```

Use `{"type":"json_object"}` for arbitrary JSON objects, or `{"type":"text"}` for
unconstrained content. Responses accepts the same modes through `text.format`; its schema
format is flattened: `{"type":"json_schema","name":"result","strict":true,"schema":{...}}`.
The terminal Response echoes this format. Schema names contain 1–64 letters, digits,
underscores, or hyphens. `strict` accepts boolean or null; every admitted schema assertion is
enforced regardless of this flag.

The shared JSON triggers match the official
[llama.cpp grammar guide](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md),
[vLLM structured-output contract](https://docs.vllm.ai/en/latest/features/structured_outputs/), and
[SGLang structured-output contract](https://docs.sglang.io/docs/advanced_features/structured_outputs).
Their raw grammar fields differ: llama.cpp uses `grammar` with GBNF, vLLM uses
`structured_outputs.grammar`, and SGLang uses `ebnf`. NInfer selects the vLLM EBNF interface.

For an explicit EBNF grammar, Chat Completions accepts the vLLM-style extension
`"structured_outputs":{"grammar":"root ::= \"yes\" | \"no\""}`. The start rule is `root`;
syntax follows XGrammar EBNF. This extension cannot be combined with a constrained
`response_format`. llama.cpp GBNF and SGLang's `ebnf` request field are separate interfaces.

Constraints apply to content after the reasoning close; thinking remains free text. Include
instructions for the desired response in the prompt: the Qwen-family frontends do not inject the
schema into messages (DeepSeek-V4.1-Flash does, below).
Streaming uses the usual content deltas. Caller stop strings/tokens, cancellation, and token or
context limits can leave incomplete constrained output; inspect the finish reason and validate
truncated output before consuming it. Tool declarations and output constraints cannot be combined.

The supported JSON Schema subset includes objects, arrays, primitive types and type unions,
`properties`, `required`, `additionalProperties`, `items`, `prefixItems`, size and length bounds,
numeric bounds, `enum`, `const`, `anyOf`, and local JSON-pointer `$ref`/`$defs`/`definitions`.
Type-specific assertions require an explicit `type`; count bounds are nonnegative 32-bit integers.
Regex `pattern` assertions, anchor references, assertion siblings of `$ref`/`anyOf`/`enum`/`const` (except checked typed literals),
and unsupported assertions such as `uniqueItems`, `oneOf`, `allOf`, or conditionals fail
admission with HTTP 400 `invalid_output_constraint`; they are never silently relaxed.
For both JSON modes, the root value starts immediately and a whitespace-only response cannot
complete. After a Qwen reasoning close, up to two line feeds may appear as framing and are preserved
in the content. Each gap between JSON syntax elements permits up to 65 spaces, tabs, or line
feeds, enough for a line feed plus 16 levels of four-space indentation. A single token can span
whitespace and syntax (such as a space plus an opening quote); the limit counts characters, not
tokens. After the root value, up to four spaces, tabs, carriage returns, or line feeds may precede
the stop token. These bounds do not apply inside strings, where unescaped control characters
remain invalid. Properties follow schema order to avoid an exponential
unordered-property state space. Request JSON keeps the client's member order, so the response's
property order is the order of `properties` in the request; put context-establishing fields before
the lists or details that depend on them. Additional keys alongside named properties use printable ASCII without escapes,
quotes, or backslashes to prevent aliases overwriting named values. A positive `minProperties`
above one with additional keys requires at least that many distinct required properties;
otherwise admission rejects the combination because arbitrary repeated keys cannot establish a
distinct-property count. Bounded-number emission uses up to six fractional digits and inward-rounded
bounds; intervals with no representable value fail admission. Integer bounds must fit the
compiler's signed 64-bit representation. Omitted `additionalProperties` and `items` retain JSON Schema's permissive defaults.

Normal prompt preparation validates and compiles constraints before Engine submission. The
resident frontend shares the tokenizer and bounded compiled-grammar cache, but each output session
owns its matcher. String length assertions count decoded Unicode scalars, including a surrogate
pair escaped in JSON as one scalar. All length bounds use the same precomputed scalar masks.
The matcher tracks the count and filters body tokens by the remaining budget, without compiling a
separate state or mask for each count. Tokens that cross the closing quote still use the enclosing
grammar. This does not change JSON whitespace limits.
DFlash builds masks for reachable speculative prefixes by advancing the committed matcher along
each draft path and rolling it back, so per-round host work does not grow with the output length.
The packed masks are built alongside target computation and consumed by target sampling.
Unconstrained requests retain the mask-free route.

`deepseek-v4.1-flash/gsq-rco-coder` differs in three ways, following its native
`encoding.py` chat format. A `json_schema` constraint's schema, and `{"type": "object"}` for
`json_object`, are rendered into the first system message as its `## Response Format:` section
in the client's member order (an EBNF grammar is not rendered). The constrained answer starts
directly after the reasoning close, with no framing line feeds, as `encoding.py` renders it and the
model answers unconstrained. Reasoning ends only at the
dedicated `</think>` token, in the grammar as in the output parser: text that spells `</think>`
with ordinary tokens stays reasoning. In parsed answer content, including when thinking is
disabled, the dedicated `</think>` token ends the turn like EOS. It is eligible only after at least
one visible non-whitespace answer character and where the output grammar admits EOS: never inside
an unfinished DSML block or before a response document is complete. A text completion reports
`finish_reason: "stop"`; a completed DSML batch still reports `tool_calls` in Chat Completions.
The terminator is not streamed or listed in `logprobs.content`. Like EOS, it uses one completion
token but no reasoning token. It is not matched as a caller stop string; a stop string matched
in preceding text keeps its usual behavior. A reasoning-budget close still only transitions to
the answer phase.

There is one exception, for requests that open with thinking off and can call a tool (tools are
declared and `tool_choice` is not `none`). With thinking off, a compressed model sometimes emits the
close in the middle of a turn, just before the call it was about to make. NInfer therefore hides the
first such close of a request if no call precedes it, and withholds the text that follows:

- When a complete, valid call follows, the withheld text and the call are published, and the turn
  ends as usual.
- When the turn ends in any other way, a second close arrives, the call is invalid or cut off, or 256
  text tokens pass without a tool block, the withheld text is discarded. The reply is exactly the one
  that ending at the first close would have given: `finish_reason: "stop"`, even at an output limit
  or a caller stop string in the withheld text. A cancelled request stays cancelled.

The sampler's law is unchanged up to the close. The model keeps the close in its context, and the
tool grammar, stop strings and parser continue as if it were absent. `logprobs.content` covers
published text only. `usage` counts every generated token, the close and discarded text included, as
it does for other discarded work. While text is withheld, a stream that has been silent for one
second gets a line without output: an SSE comment on Chat Completions and Responses, a `ping` event
on Messages.
The next request does not contain the close, so it cannot match the cached reply past that point; it
resumes at the turn checkpoint at the end of the previous prompt and prefills that reply again. No
cache entry is ever stored under tokens other than the generated ones.
Answer-loop detection ignores withheld text, which its own bound ends. A looping tool argument after
a hidden close is still drawn again once.

Declared tools always constrain the answer to free text followed by at most one DSML block
(`\n\n<｜DSML｜ calls>`, one or more `invoke` elements,
`</｜DSML｜ calls>`) and then the end of the turn; each invoke names a declared tool, its
parameters appear in any order with every required one present and only keys the schema permits.
String parameters are raw text after `string="true"`, including when constrained; other values
are JSON after `string="false"`. Raw values cannot contain `/｜DSML｜ parameter`. The mask
counts both raw Unicode-scalar bounds when `maxLength` is at most 16 (too short to contain the
stop). Otherwise a positive `minLength` requires at least one scalar in the mask. Embedded JSON
uses a `\uff5c` escape for U+FF5C (`｜`) in strings and keys, so no tokenization can put the DSML
marker or a parameter stop inside JSON. Historical embedded JSON is re-rendered with the
canonical lowercase `\uff5c` spelling; its JSON value is unchanged, not its wire text.

The mask excludes repeats of declared parameters, including via `additionalProperties`. Raw
DSML parameter names are literal UTF-8, with no escape decoding; they cannot contain `"`, CR,
LF, or U+FF5C. Nested JSON property names are matched after escape decoding, so an escaped alias
of a declared name cannot take the additional-property transition. Objects admitted as fixed
`const` or `enum` literals still use the grammar's serialized literal spelling. Dynamic parameter
names and nested JSON keys must be unique within their object. The parser rejects mask-admitted
duplicates before publication, including keys written with different JSON escapes.
Completed-argument validation checks the remaining raw Unicode-scalar length bounds. `pattern`
uses XGrammar's regex dialect on the decoded string. Top-level alternatives may have a leading
`^` or trailing `$`; each alternative is searched independently on its unanchored sides. A
pattern consisting of one unquantified group with a leading `^` and trailing `$` in its body
(e.g. `(?:^ready$)`) matches the whole value, with no other anchors allowed in the group.
Escaped `\^` and `\$` and characters inside character classes are not anchors. An unescaped
caret at the start of a class negates it; `\^`, `\x5e`, and `\u005e` are literal members there.
Regex `\x` escapes consume consecutive hex digits: `[\x5ea]` matches U+05EA, whereas
`[\u005ea]` matches `^` or `a`. All other anchor placements (e.g. `(?:^ready$)+`, nested groups,
or lookarounds) are rejected when the tool grammar is compiled. Chat Completions, Responses,
and Anthropic Messages return HTTP 400 with the tool, parameter, and reason, without starting
generation.
Recognized `format` assertions (such as `email`,
`date-time`, and `uuid`) match the whole decoded string, including inside JSON, and cannot be
combined with a string pattern or length bound. DeepSeek relaxes unknown format names before
checking schema combinations. Nested string length bounds also apply in the live mask.

The DSML mask uses JSON number syntax for unbounded numbers and fixed-point spellings for
schema-bounded numbers. At parameter completion, a plain integer outside the native JSON
range (−2⁶³ through 2⁶⁴−1) or a decimal or scientific spelling that overflows binary64 is a
deferred schema rejection, including inside untyped JSON. Structural validation uses the
original spelling, but tool calls publish only decoded JSON values that can be serialized
and echoed in either serving protocol.

A deferred assertion failure can use the bounded clean recovery while no answer has been
published, with a supported recovery context, before a forced reasoning close and subject to
caller stops and limits. The retry refunds the failed prefix, including streamed reasoning,
omits the invalid block, and resumes only an exact prompt continuation.
Exhaustion is `generation_recovery_exhausted`; a grammar/parser framing mismatch instead fails
with `tool_grammar_mismatch` and never retries. Neither becomes answer text. A caller limit or
stop withholds an unfinished block from the complete `\n\n<｜DSML｜` trigger onward, including
when it cuts the opener itself, and preserves its finish reason. Free text outside the block
cannot contain `<｜DSML｜`, `</｜DSML｜` or `</think>` as prose, and reasoning cannot use the DSML
token. Masks of decode and the last prefill step are filled on the host while the forward runs;
rounds without active masks skip the exchange.

Tool grammar failures and truncations emit one `tool_grammar` console and request JSONL record
with the cause, tool and parameter (each at most 256 bytes), a bounded reason and block byte
offset, up to 2 KiB of DSML around that point, and the last 32 generated token IDs and their text.
Where applicable it includes the live-mask verdict and whether the sampled token was plain decode,
a DSpark draft, a correction, or a bonus. The record gives the attempt and its outcome; a rejection
that queues a retry also gives the chain's terminal `retry_disposition`: `cancelled`, `truncated`,
`replaced`, or `exhausted`. These diagnostics may contain generated tool
arguments. The frontend also logs the schema hash, tool count and assertion placement on tool-set
compilation, not on each request that hits the compiled set.

The request `model` is informational: NInfer runs one resident model, so it serves that model
regardless of the identifier and echoes the requested value back (llama.cpp-compatible). The
advertised alias is the artifact `identity.model_id` by default, or the explicit `--model-id`
override. Reasoning is returned separately as `reasoning_content`; answer
text remains in `content`.

To replay reasoning in a Chat Completions assistant message, send `reasoning_content`,
`reasoning`, or `reasoning_text` as a string, or OpenRouter `reasoning_details` as an array.
Only `reasoning.text` entries contribute text: concatenate their string `text` values without a
separator in ascending `index` order. An index must be a nonnegative integer; an omitted or null
index uses the entry's zero-based array position. Ties preserve array order. Summaries, encrypted
reasoning, and other detail types are ignored; every entry must still be an object with a string
`type`.

The first nonempty source wins, in this order: `reasoning_content`, `reasoning`, `reasoning_text`,
`reasoning_details`. Missing, null, or empty sources are skipped. The winning text is replayed once;
other nonempty sources are ignored even if their text differs. Invalid types still return HTTP 400,
including in lower-priority sources.
Responses and Anthropic Messages use their native reasoning Items and thinking blocks, respectively.

Chat output on Qwen3.8-27B and Qwen3.8-Flash-Next allows one structural reasoning close. Requests
with thinking disabled already start in the content phase and cannot generate the dedicated
closing token as prose. Plain requests exclude that token through sampling; a speculative round
commits through the reasoning close before resampling its continuation. Tool grammars reject
closing-think markup in free prose, including byte-split forms, while preserving literal tags
inside schema-constrained arguments. Response JSON constraints and raw completion output retain
their literal contents. This is a framing guard, not text replacement: ordinary-token literal
examples are retained in unconstrained text.

For structured Qwen output, registered model stop tokens are excluded from selection while reasoning
is open and after `</think>` until non-whitespace answer content begins. Tools-enabled output also
excludes them for an ambiguous `<tool_call>` prefix and until its matching `</tool_call>` is
complete; this applies independently to consecutive parallel calls. Model stop tokens become
eligible after ordinary answer content or a complete tool call. If one speculative round crosses
into a protected state before selecting a model stop token, NInfer rejects that uncommitted round
and retries with the registered model stop tokens excluded. If a round sampled with those tokens
excluded later completes a tool call, NInfer commits only through that close and lets the next
round sample with model stops eligible, so extra-accepted tokens cannot immediately open another
call.

Other request-provided stop conditions remain active, and raw-output requests do not apply this
structured-output guard.

Message roles retain their input order through schema translation. The Qwen family frontend maps
both `system` and `developer` to system-class ChatML blocks at their original positions; it does not
move later instructions to the beginning of the conversation. A leading instruction keeps the
artifact template's existing tool/reasoning-instruction composition.

Only chat-template markup encodes as control tokens. Client-supplied text (message content,
reasoning history, tool-call names and arguments, tool results, and tool definitions) is literal:
a file or tool result that spells `<|im_end|>`, `<tool_call>`, `<think>`, or a vision placeholder
encodes as ordinary text and cannot open or close a turn, a tool call, or a media slot.

At startup, NInfer resolves prompt capabilities from the exact `frontend/chat_template.jinja`
resource embedded in the loaded artifact. It does not infer them from the request's `model` field,
the artifact identity, or a target profile. A recognized effort-capable template exposes `low`,
`medium`, and `xhigh`; omitting effort uses that template's declared default. An explicit effort
not exposed by the loaded template returns HTTP 400 with code
`reasoning_effort_not_supported` before prompt preparation. `deepseek-v4.1-flash/gsq-rco-coder`
has no Jinja template: its native chat encoding exposes `low` and `medium` (the model's effort
budget 50, the default), `high` (75) and `max` (100), and maps `xhigh` to `high`.

For Chat Completions, `reasoning_effort: "none"` disables thinking. `low`, `medium`, and `xhigh`
select the corresponding template effort when available. The other OpenAI protocol values
`minimal`, `high`, and `max` are parsed but rejected when the loaded model does not expose them.
`enable_thinking` controls the same new-turn thinking switch; a contradictory combination with
`reasoning_effort` returns `conflicting_template_option`.

Chat Completions and Responses creation accept the DeepSeek-style `thinking` object.
`{"type":"disabled"}` is equivalent to effort `none`; `{"type":"enabled"}` turns thinking on
at the loaded model's default effort. An explicit non-null effort (`reasoning_effort` in Chat
Completions, `reasoning.effort` in Responses) wins even if it contradicts `thinking.type`.
In Chat Completions, without an explicit effort, a `thinking.type` that contradicts
`enable_thinking` returns `conflicting_template_option`. Existing `enable_thinking` and effort
conflict checks still apply.

The object is validated even when effort takes precedence. Non-object `thinking` (including
`null`), a missing or non-string `type`, or any type other than `enabled` or `disabled` returns
HTTP 400 `invalid_thinking`. Extra keys are accepted and ignored. In particular,
`thinking.budget_tokens` does not set a reasoning cap: use `thinking_token_budget` in Chat
Completions or `ninfer.thinking_token_budget` in Responses. This extension does not apply to
Anthropic Messages or Responses token counting.

`preserve_thinking` controls whether reasoning from closed assistant turns remains in later
prompts. It defaults to the server setting, which is off unless `--preserve-thinking` is used. If
both OpenAI spellings are present they must carry the same boolean value. Unknown non-null
`chat_template_kwargs` are rejected.

Chat Completions and Responses accept a strict vendor object:

```json
{ "ninfer": { "capture_context_checkpoint": true } }
```

Unknown keys inside `ninfer` return HTTP 400. `true` snapshots the chat’s current resume
frontier `E` on an exact-hit / decode-only request into the one-slot turn-rollback head
(the same slot automatic occupy-append already writes). A later `true` at a new `E` replaces
that pin; ladder heads stay. If a ladder or rollback head already sits at this `E`, the
request succeeds with `captured_tokens = 0` and does not fill the rollback slot. A brand-new
chat (`E == 0`) is the same quiet no-op. `true` on a server with speculation disabled
(`--spec none`, or a base artifact without DFlash2), on Flash-Next even with DFlash2, or with
`--no-prefix-reuse` returns HTTP 400 `context_checkpoint_unavailable` before the
request is enqueued. Anthropic Messages does not accept this object.
`POST /v1/responses/input_tokens` allows `ninfer` only when omitted or JSON `null`.

`ninfer.cache_write` is a strict boolean defaulting to `true`. Set it to `false` for a disposable
turn that may read cached state without consuming or overwriting the original chat:

```json
{ "ninfer": { "cache_write": false } }
```

A VRAM hit copies the selected prefix and complete continuation state into an independent lane.
A RAM/disk hit restores without consuming the source. If keeping the ordinary VRAM source
prevents admission, the Engine attempts to save its full state and existing checkpoints to RAM
before freeing its lane; this preserves the original, not the disposable result. All active
lanes cause normal queueing. If an otherwise idle Engine cannot preserve the source using a
separate lane, configured RAM capacity, or a preserving cold-prefill path, the request returns
HTTP 429 `server_overloaded` with a capacity explanation. A disposable source itself is never
saved to RAM to make another disposable turn possible.

The disposable result can remain in VRAM for an exact continuation. It is evicted before ordinary
retention when a lane or shared pages are needed and never goes to RAM/disk, including at idle
or shutdown. It captures no context ladder, turn-rollback, or turn/response rewrite checkpoint;
existing checkpoints may be read, and execution snapshots required for speculation/recovery
remain. Edited or rerendered follow-ups may therefore need prefill. A later `cache_write: true`
continuation can make its own resulting state normally cacheable. Originals remain subject to
ordinary cache eviction after initialization; this option does not permanently pin or purge them.

Combining `cache_write: false` with `capture_context_checkpoint: true` returns HTTP 400
`cache_write_conflict`, parameter `ninfer.capture_context_checkpoint`, before enqueue or streaming:
`capture_context_checkpoint=true requires cache_write=true because it creates a retained context checkpoint.`
Saving an original may increase RAM/disk capture counters and copy time, but the disposable
request reports zero captured context-checkpoint tokens. Request-log schema 21 records
`request.cache_write` on generation and preparation-rejection events.

Streaming begins with an assistant-role chunk, sends separate reasoning and content deltas, then a
finish-reason chunk and `[DONE]`. When `stream_options.include_usage` is true, a final empty
`choices` chunk contains completed usage. Non-stream responses and the stream usage/finish chunks
carry the per-request stats exactly once, in two OpenAI-standard details sub-objects (no top-level
duplicates, no Ollama-compat aliases):

- `usage.prompt_tokens_details` — OpenAI-standard `cached_tokens` (prompt tokens served from
  prefix reuse, no recompute) plus engine stats under the `ninfer` namespace: `reuse_source`
  (`none` / `vram_resident` / `host_ram`), `prefix_reuse_path` (`full_reset` / `append_frontier` /
  `restore_turn_checkpoint` / `restore_response_checkpoint` / `restore_context_checkpoint` /
  `restore_turn_rollback`),
  `context_checkpoint` (`restored_tokens` / `captured_tokens`), `ttft_ms`, `prefill` (`tokens`, `ms`, `tok_s`, `ms_per_token`, `tail_tok_s`,
  `tail_window_s`) and `decode` (`tokens`, `ms`, `tok_s`, `ms_per_token`). `ttft_ms` is the same value as `[req] done`
  `ttft`: HTTP prepare plus engine time to the first generated token (admission wait, Vision encode, and prefill,
  including the first-token sample). It is not `prefill.ms`. Prefill `tokens` / rates cover the computed
  (non-reused) suffix only. `tail_tok_s` is that suffix's throughput over the trailing ≤1s of prefill
  GPU time and excludes Vision encode (which has its own `vision` phase in the request log). Decode
  `tokens` are `max(0, completion_tokens - 1)`: when a first generated token exists it is sampled
  during prefill (and is in `prefill.ms` / TTFT), so `tok_s = tokens / (ms / 1000)`. Clients
  that divide `usage.completion_tokens` by `decode.ms` will overstate decode tok/s (2× on a
  two-token completion). `decode.ms` is the GPU round time after host ingress and CUDA Graph
  install; it does not include CPU packing or graph-profile switching. Speculative GDN fold /
  compact after a round is still in `decode.ms`. Rate and millisecond fields are rounded to three decimal places.
  `cached_tokens` is the reused prefix length for any reuse path. `reuse_source` is where that
  prefix lived (`vram_resident` vs `host_ram`). `context_checkpoint.restored_tokens` is the
  absolute staged-checkpoint head frontier this request restored (the same length as
  `cached_tokens` on `restore_context_checkpoint` / `restore_turn_rollback`). It is 0 when
  the path is not one of those two. `context_checkpoint.captured_tokens` is the absolute
  advertised ladder freeze or turn-rollback pin this request wrote, 0 if it did not freeze
  or pin.
- `usage.completion_tokens_details` — OpenAI-standard keys: `reasoning_tokens` (thinking portion,
  0 when thinking is off) and, when speculation is active, `accepted_prediction_tokens` /
  `rejected_prediction_tokens`.

When this request copied KV, the `ninfer` namespace carries `kv_ram` and/or `kv_disk` with that
request's `save_ms` / `load_ms` (and disk `h2d_ms`). Process occupancy and lifetime capture
counters are on `GET /metrics`, not on the OpenAI usage object. The objects are omitted when this
request did not copy.

### Token log probabilities

On Chat Completions, `logprobs: true` adds `choices[0].logprobs` to the response, and
`top_logprobs: N` adds the `N` most likely alternatives at each position:

```json
{"content": [{"token": "42", "logprob": -0.0021, "bytes": [52, 50],
              "top_logprobs": [{"token": "42", "logprob": -0.0021, "bytes": [52, 50]},
                               {"token": "41", "logprob": -6.83, "bytes": [52, 49]}]}],
 "reasoning_content": [{"token": "Think", "logprob": -0.35, "bytes": [84, 104, 105, 110, 107],
                        "top_logprobs": [{"token": "Think", "logprob": -0.35, "bytes": [84, 104, 105, 110, 107]},
                                         {"token": "First", "logprob": -2.4, "bytes": [70, 105, 114, 115, 116]}]}],
 "refusal": null}
```

- **Distribution.** Each value is the log-softmax of the target model's logits at temperature 1
  over the whole vocabulary, at the position that produced the token. Sampling temperature,
  p-less truncation, penalties, and tool-grammar masks do not participate, so the values are
  comparable across requests and a token the sampler was steered to can have a low logprob.
  Speculative decoding does not change them: every emitted token is scored by the target model's
  verification of that position, never by the draft. Ranked alternatives are ordered by logit,
  lower token id first among equal logits.
- **Which tokens.** `content` lists answer tokens, and `reasoning_content` lists reasoning-body
  tokens, in order. Reasoning markers (including forced reasoning-close framing tokens),
  tool-call markup of a tool-enabled request, and stop tokens are not listed.
- **Token alignment.** Entries follow tokens, not released text. In a stream each answer or
  reasoning chunk lists the tokens committed with its delta under `logprobs.content` or
  `logprobs.reasoning_content`, respectively. A reasoning chunk sets `logprobs.content` to `null`.
  A chunk may carry tokens with an empty delta string while their text is held for a stop-string
  or UTF-8 boundary. Releasing that text does not report those tokens again. Scores for tokens
  that could be entirely part of a split reasoning-close marker wait until the parser can tell
  whether they are framing or body text. A token trimmed from `content` by a stop string keeps
  its entry.
- **`token` and `bytes`.** `bytes` is the token's exact byte string. `token` is the same bytes as
  UTF-8 with each ill-formed sequence replaced by U+FFFD, because one token can hold part of a
  multi-byte character.

A request that asks for logprobs adds one scoring pass per decode round (about 0.15 ms on an RTX
5090), shared by the requests batched in that round. Requests that do not ask pay nothing
measurable. The Responses API still reports only output-text logprobs, and Anthropic Messages
still does not report logprobs.

### Multimodal request

Start the server with `--vision` before sending media:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
        {"type": "text", "text": "Describe this image."}
      ]
    }],
    "max_tokens": 128
  }'
```

OpenAI image and video sources may be HTTP(S) URLs or base64 data URLs.

Text and media requests use one context contract. After chat-template rendering and media-token
expansion, the complete prompt is admitted only against Engine `--max-context`; there is no
separate 32K multimodal prompt ceiling. Media preprocessing retains independent resource limits
for source bytes, decoded pixels, media-item count, raw patches, and Vision tokens.
`attention_pairs` remains preparation diagnostics and is not an admission limit.

An expanded prompt beyond `--max-context` returns HTTP 400 `context_length_exceeded`, including
the prepared token count and configured context ceiling. A media preprocessing resource rejection
returns HTTP 400 `media_budget_exceeded`. HTTP 413 `request_too_large` is reserved for a raw request
body that exceeds `--max-request-mib` before JSON parsing; it is not used for model-context or media
resource errors.

## OpenAI Responses Core

NInfer implements the typed-Item and semantic-event core of the OpenAI
[Responses API](https://developers.openai.com/api/reference/resources/responses/overview). All
registered artifact identities use this same adapter and Engine route. It is intentionally not
advertised as full parity with OpenAI-hosted tools, durable cloud storage, background jobs,
Conversations, or compaction.

### Create a Response

```bash
curl http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "instructions": "Answer concisely.",
    "input": "What is speculative decoding?",
    "max_output_tokens": 128,
    "store": true
  }'
```

The same endpoint works with OpenAI SDKs by replacing their base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-secret")
response = client.responses.create(
    model="qwen3.8-27b",
    instructions="Answer concisely.",
    input="What is speculative decoding?",
    max_output_tokens=128,
)
print(response.output_text)  # SDK helper derived from response.output
```

`output_text` is an SDK convenience property. It is not emitted as a top-level wire field; the
wire response contains typed `output` Items.

### Create request fields

| Field | NInfer Responses Core contract |
|---|---|
| `model` | required non-empty string; informational — served by the one resident model and echoed back |
| `input` | required string or non-empty typed Item array |
| `instructions` | optional string, inserted before the reconstructed conversation for this request only |
| `previous_response_id` | optional ID of a retained local Response |
| `max_output_tokens` | integer at least `16`; default is `--default-max-tokens`. It bounds the output allowance, including reasoning; after recovery, cumulative `usage.output_tokens` can exceed it. |
| `stream` | boolean; `true` selects Responses SSE rather than a JSON body |
| `store` | boolean, default `true`; controls local retrieval and continuation state |
| `temperature` | finite number in `[0,2]` |
| `top_p` | finite number in `[0,1]` |
| `metadata` | at most 16 string pairs; keys at most 64 characters and values at most 512 |
| `reasoning.effort` | `none` disables thinking; another value selects an effort the loaded model exposes (Qwen3.6-family templates: `low`, `medium`, `xhigh`; DeepSeek-V4.1-Flash: `low`, `medium`, `high`, `max`, with `xhigh` mapped to `high`); any other value returns `reasoning_effort_not_supported` |
| `thinking` | DeepSeek-style `{"type":"enabled"}` or `{"type":"disabled"}`; explicit `reasoning.effort` takes precedence |
| `chat_template_kwargs.preserve_thinking` | optional boolean controlling whether closed-turn reasoning remains in reconstructed prompts |
| `preserve_thinking` | top-level alias for the same option; conflicting values are rejected |
| `ninfer.thinking_token_budget` | positive uint32 reasoning-body cap; omitted inherits the server default, explicit null disables it |
| `text.format` | `text`, `json_object`, or flattened `json_schema`; see constrained output above |
| `tools` | flat Responses function definitions; see below |
| `tool_choice` | `auto` or `none` |
| `parallel_tool_calls` | omitted or `true` |
| `truncation` | omitted or `disabled`; overlong input fails instead of silently dropping Items |
| `top_logprobs` | integer in `[0,20]`: ranked alternatives per output-text token; a positive value also enables the logprob report |
| `service_tier` | omitted, `auto`, or `default`; the response reports `default` |
| `background` | omitted or `false` |
| `include` | omitted, empty, or `["message.output_text.logprobs"]`, which enables the logprob report |
| `stream_options` | omitted or `{"include_obfuscation":false}` |

Unknown top-level fields fail with `unknown_parameter`. Recognized but unsupported features fail
with a field-specific 400 error instead of being silently ignored.

### Input Item contract

String `input` is normalized to one user `message` with an `input_text` part. Array input accepts:

| Item | Supported form |
|---|---|
| `message` | roles `user`, `assistant`, `system`, and `developer`; string content or typed content array |
| `input_text` | message content part containing string `text` |
| `output_text` | assistant-message replay part containing string `text` |
| `input_image` | user-message part with HTTP(S) or data-URI `image_url`; detail omitted or `auto`; requires server `--vision` |
| `input_video` | NInfer extension with HTTP(S) or data-URI `video_url`; requires server `--vision` |
| `reasoning` | raw replay Item with an empty `summary` and `reasoning_text` content parts |
| `function_call` | completed assistant call with optional `id`, and required `call_id`, `name`, and JSON-object string `arguments` |
| `function_call_output` | completed tool result with required `call_id` and string `output` |

Adjacent function-call Items are grouped into one assistant history turn. A reasoning Item attaches
to the following assistant message or function call. Input Item IDs are preserved when supplied and
generated otherwise; duplicate IDs fail.

System and developer message Items retain their positions in the input array. Top-level
`instructions` is represented as a leading developer turn for the current request; target-specific
role lowering occurs only in the Qwen family frontend.

`input_file`, `input_audio`, image `file_id`, non-`auto` image detail, reasoning summaries or
encrypted reasoning, message `phase`, and other Item/content types are not supported. HTTP media
URLs stored in a response chain are fetched again when that chain is continued; use data URIs when
the historical media bytes must be immutable.

### Function tools

Responses function definitions are flat rather than Chat Completions' nested `function` object:

```json
{
  "type": "function",
  "name": "get_weather",
  "description": "Get current weather",
  "parameters": {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"]
  },
  "strict": false
}
```

On every protocol the prompt shows a tool declaration as the client sent it: `strict` appears
there only when the client sent a boolean. The Responses object always reports the resolved
`strict` value.

NInfer renders these definitions in the Qwen prompt. The Engine constrains Qwen tool envelopes
and supported argument schemas during ordinary and speculative target sampling, validates
completed calls, and returns typed values for separate `function_call` output Items. This runs
only when the request includes current tools and `tool_choice` is not `none`. If the model emits Qwen
`<tool_call>` markup on a tools-off request, NInfer leaves it in the answer text and logs a
warning; it does not invent a structured tool call. Each completed output has a protocol Item `id`
(`fc_...`) and a distinct `call_id` (`call_...`). The client executes the function and sends a
`function_call_output` Item in a later request. NInfer does not execute functions. Its schema
subset supports scalar/container types, properties/required/additionalProperties, array bounds,
numeric bounds, string patterns/length bounds, enums/constants, local references, and supported
`anyOf` forms. Keywords the grammar cannot enforce are relaxed so the grammar accepts a superset
of the schema's instances, and the client remains the validator for them: `format` is an
annotation on Qwen and Flash-Next (DeepSeek asserts recognized formats on completion), the
`content*` keywords are annotations; `oneOf` is constrained as `anyOf`; a single-branch `allOf`
with annotation-only siblings is inlined; and the narrowing-only assertions `not`,
`propertyNames`, `uniqueItems`, `multipleOf`, `contains`/`minContains`/`maxContains`,
`dependentRequired`/`dependentSchemas`, `if`/`then`/`else`, and
`unevaluatedProperties`/`unevaluatedItems` are not enforced. The prompt still shows the model the
original schema. A string `pattern` combined with `minLength` or `maxLength` is not
supported: the compiler would otherwise ignore the length bound. Other unsupported assertions
(for example `patternProperties` or a multi-branch `allOf`) or assertion combinations are
rejected during preparation, with HTTP 400, `code: invalid_tool_schema`, and
`param: tools` on the OpenAI error surface. Malformed schemas, patterns and unresolved
references use the same classification and retain the compiler diagnostic.
DeepSeek uses the native [DSML tool envelope](#constrained-output) and validates supported DSML
formats at completion. This is not full JSON Schema or OpenAI strict-tool parity:
`strict:true`, `tool_choice:required`, named tool choice,
hosted tools, MCP tools, and custom free-form tools are rejected.

Schema assertion numbers whose decimal source value changes during JSON parsing are rejected
with HTTP 400 before schema serialization. For example, `9007199254740993.0` cannot become
`9007199254740992.0` silently. Exact integer literals remain integers; ordinary request numbers
such as sampling parameters retain their existing parsing behavior. Tool schema checks apply
to Chat, Responses, and Anthropic; JSON response schema checks apply to Chat and Responses. On the OpenAI error
surface, `param` identifies the source JSON Pointer, including the assertion key.

Qwen argument framing uses exactly one LF before and after each parameter value.
Declared arguments may appear in any order, independently of the order of
`properties` in the supplied schema. The grammar
tracks which named keys have been emitted: it cannot close before the required
keys are present, repeat a named key, or bypass a named value's constraints through
`additionalProperties`. Property-count bounds still apply. Nested schema-defined
JSON objects use the same order-independent rules, including through local
references and supported alternatives. Completed-call validation rejects duplicate
keys (including in nested JSON values); arbitrary additional key names are checked
for duplication during this final validation, not by the finite named-key grammar.
Nested JSON additional keys alongside named properties use a canonical printable-ASCII
spelling without quotes, backslashes, or escapes, preventing aliases of declared keys.
Final validation also rejects repeated arbitrary additional keys and never publishes a
call that fails decoded-value or uniqueness checks.
Property payloads and separators share compiled rules, so vocabulary preprocessing is not
replicated for every combination of previously emitted parameters. Reference-only paths are built
directly with shared prefixes and terminal states. Subset states use compact keys and direct
rule references; only leaf expressions pass through EBNF parsing. Immutable references to the
same rule share one expression, and nested schema grammars are normalized once after assembly.
Tokenizer prefix metadata
matches byte prefixes, including duplicate and Unicode token spellings. Completed-call validators
consume UTF-8 bytes and do not build model-vocabulary token masks. Both compilers cache immutable
grammars in the resident frontend; matching state remains private to each request. Their cold
builds run concurrently, with one joined worker for byte validators alongside vocabulary-mask
compilation, so independent preparation does not accumulate on first-request latency.
These rules apply on ordinary and every speculative target position, with grammar
state committed only for published tokens. They do not shorten reasoning, force an
end-of-turn after a call, or change sampling/recovery settings.
Only those framing bytes are removed; indentation, trailing newlines and literal
XML-looking text inside a string are preserved. For schemas admitting both a raw
string and a JSON value, the lossless raw-string interpretation is preferred when
the complete argument object satisfies the schema.

With declared tools, the free-text region after reasoning reserves the protocol prefixes
`</invoke`, `</parameter`, `</function`, `</tool_call`, `<invoke`, `<parameter`, and
`<function`. The prefix `<tool_call` must continue into a canonical declared call.
These prefixes cannot be sampled as orphan prose before, between, or after calls;
omitting `>` or appending whitespace/`= null` does not evade the constraint.
Legitimate Qwen call frames and these literal strings inside schema-valid tool arguments
remain allowed. The restriction
is part of the grammar domain on ordinary and speculative target positions, not a
post-response text scrubber or a recovery retry. While reasoning is open, `<tool_call`
is also excluded: a real call must follow `</think>` rather than being rehearsed inside
reasoning. Natural-language reasoning, XML tags outside these reserved prefixes,
inter-call prose, and tools-off/raw output remain
allowed. The engine never promotes reasoning markup into executable calls. Literal discussion of these reserved delimiters in
tool-enabled answer prose must use an escaped representation rather than the exact strings.
Likewise, literal discussion of the tool opener inside reasoning must escape that opener.

With generation recovery enabled, Engine can withhold a proposed batch that repeats the next
phase of a proved tool cycle. A cycle is one to four completed assistant rounds with the same
ordered calls and parsed arguments and byte-identical associated text results in each repeat.
The proof does not cross an intervening user turn or admit media. Three trailing identical cycles
prove the loop even with short, changing, or absent reasoning. The two-cycle proof remains when
substantial reasoning matches in every phase and in the proposal. A single-call round must share
a 64-word passage; multi-round cycles require a whole match of at least 64 words. A single
multi-call round requires a whole match or one contiguous passage of at least 1,024 words covering
at least seven eighths of both rounds. Each maximal run of ASCII digits in reasoning is one
placeholder; arguments and results are not normalized. Overlapping proofs are matched to the
actual proposal; a matching escalation takes precedence over weaker evidence.

At three to five identical cycles, if an ordinary retry remains and no forced reasoning close
has occurred, a one-time nudge tells the model how many times the same calls returned identical
results and asks it to take the next step. A repeated poll can publish as affirmed and disarm that
proof for the rest of the request, including after a forced close. Polls whose results change do
not prove a loop. Without a forced close, a matching six-cycle proof or an unnudged matching proof
after both ordinary retries goes directly to the terminal tool-free attempt. After a forced close,
a selected intervention first nudges with tools available and without new reasoning, even if the
ordinary retries are spent. If the replacement repeats and the decision is not to affirm or publish,
it goes to the terminal attempt. This includes an exact repeat of the reasoning-backed batch that
triggered the capped nudge, even though the replacement did not reason. The terminal attempt asks
for a text answer using the results already available and admits neither reasoning nor a tool-call
block. A completed text answer is an ordinary assistant turn with `finish_reason: "stop"` in Chat
Completions; tools are not executed by recovery.

The first nudge appends native rejected-call feedback and keeps historical reasoning. When the
native render still matches the turn checkpoint, this means only a short suffix prefill rather
than recomputing the affected history. Reasoning-backed retries and tool-free escalation remove
reasoning from the selected proof's trailing cycles. All retries omit the failed attempt from the
prompt, retain actual tool results and earlier recovery feedback, and reuse only exact matching
continuations. Qwen and Flash-Next can capture a rewrite image before the potential edits; without
one, an edit can require a long prefill from an older checkpoint or from scratch. Streamed
reasoning and prose cannot be retracted, and standard completion usage counts generated tokens
from every attempt. A replacement still refunds discarded reasoning against both the output and
thinking allowances, even if it streamed; published answer text and scores stay charged to the
output allowance. Rejected calls are never published. Tool deltas are emitted only after the
terminal attempt is accepted. A novel valid call is not a guarantee of progress.

Text-only thinking requests can also retry persistent generated reasoning before a tool call exists.
Twenty root-token cycle exclusions in one attempt are sufficient to trigger this retry, even when
one-token substitutions mask exact repeats. Alternatively, three non-overlapping occurrences of an identical 256-token reasoning
passage must appear within the current generated attempt. Their separation may differ;
this catches multi-paragraph loops whose periods change after a one-token intervention.
In addition, repeated passages must cover at least 4,096 distinct redundant tokens;
overlapping windows cannot count the same tokens twice. This conservative threshold
allows shorter loops to escape naturally without a recovery retry.
It does not cap reasoning at 4,096 tokens.
Tokens decoding to only ASCII digits compare as one token class; other tokens must match
exactly. Hashes only locate candidates; exact comparison of the class sequence proves the match.
The one-token cycle exclusion still operates on literal token IDs, not classes. Prompt
tokens and previous attempts cannot supply occurrences. Two copies alone do not trigger
a retry. It is not a reasoning-length
timeout. The retry keeps the cached prompt, including historical reasoning. It closes the
open think turn and appends an explicitly labeled engine system notice. Only the failed
generation is omitted. A later retry appends another notice after the same close; the
earlier notice stays. It creates no assistant tool call, tool result, or user message.
A ready checkpoint that is a prefix of the spliced prompt is trimmed and the suffix is
prefilled. When no complete checkpoint matches that prefix, the spliced prompt is
prefilled from an empty KV image. The failed attempt's generated tokens are not part of
the retry prompt. Reasoning streams as soon as the decoder makes it available, regardless of
`preserve_thinking`, which controls historical prompt rendering. Reasoning from replaced
attempts is omitted in non-streaming replies. Streamed analysis cannot be retracted, but its
tokens are refunded. When a retry resumes reasoning after streamed analysis, a blank line
separates the attempts and costs no model tokens. A capped
nudge or terminal tool-free attempt emits no separator. After prose streams a replacement does
not reopen reasoning. At most two ordinary replacements, one
additional capped nudge, and one terminal tool-free attempt can run: at most five attempts
including the original, each bounded by the original effective output allowance and context. Requests with media, raw
output or disabled thinking do not use reasoning retries; parsed thinking with media can still use
one-token cycle escape.

`deepseek-v4.1-flash/gsq-rco-coder` runs the same recovery in its native chat format. A retry
closes the open turn as an assistant turn with empty reasoning and content (`</think>` and the
end-of-sentence token); a duplicate-tool retry closes it with the rejected DSML call batch, each
call answered by a `<tool_result>` feedback block in the following user turn, and a reasoning
retry appends the engine notice as a mid-conversation system turn. The generation header
follows. Rejected tool batches and their feedback re-render in the native DSML format.
A notice-only retry can keep its source prompt: without tools or preserved reasoning, the failed
turn's header becomes the closed `<｜Assistant｜></think>` the encoder gives an assistant turn
before the notice (a conversation ending with tool results keeps the reasoning-kept splice).
A notice-only retry or first polling nudge normally resumes at the turn checkpoint (the end of
the prompt's last message).
If a cycle edit changes tokens before that checkpoint, the retry uses an older matching RAM or SSD
image if available, or prefills cold. It runs on a disposable branch, keeping the original lane and
its turn checkpoint for the client's unedited next turn when a spare lane and enough KV pages are
available. Otherwise it attempts to save the original complete continuation to RAM before replacing
the lane. If neither can hold the original, the retry can proceed but the next turn must recompute
from the newest matching continuation still available. If funding is rejected instead, the
original stays available for the unedited next turn. The cycle exit never excludes `</think>`
or a stop token. DeepSeek has no reasoning replay, so framing repair never triggers.

DeepSeek also cuts short exact loops, with thinking on or off. Token IDs compare literally, so
counting is not a loop, and a cut neither uses one of the replacements above nor adds a notice.

- **Reasoning:** a unit of one to eight tokens that repeats for 128 tokens. NInfer drops the
  repetition, keeps the reasoning up to the start of the second copy, and continues from there with
  the token that would start the next copy excluded for one sample. Reasoning is withheld from the
  stream after eight repeated tokens and released if the repetition ends by itself, so a cut loop
  leaves at most its first few copies in the published reasoning. After three such cuts in a
  request, the next loop closes the reasoning at the same point, and the model answers from it.
- **Tool arguments:** a unit of one to four tokens that repeats for 512 tokens inside an open tool
  block. The unpublished block is discarded and drawn again from its opener, once per request;
  text and reasoning before it stay. NInfer does not judge the data: legitimate repetition, such as
  a table of zeros, padding, separators or encoded data, is written again by the second draw, which
  then runs untouched. A second loop therefore also runs until the model or the output limit ends
  it.

Each cut advances the request's sampling seed by one, so the continuation does not repeat the random
draws of the loop; a request with a fixed seed stays reproducible. At temperature 0 a redrawn tool
block repeats itself.
The cut prompt resumes at the turn checkpoint and prefills only the kept tokens. Dropped tokens are
refunded to the output and thinking allowances; kept tokens stay charged. The
loop runs on, and the earlier rules still apply, if the continuation cannot be funded, if prefix
reuse is disabled, or if a disposable turn (`cache_write: false`) without a checkpoint would have to
prefill a prompt of more than 16,384 tokens again.
A loop in the last round before a stop or limit is left alone.

Explicit caller string/token stops and cancellation terminate without a recovery retry.
A natural model end-of-turn can still expose a confirmed duplicate call and trigger recovery.

DeepSeek applies early answer-loop detection only to requests that open with thinking off, in
free answer text, with an active tool grammar and before the first tool call. Replacement attempts
keep the request's original mode. The heuristic looks for recurring lines or passages; repeated
boilerplate can still trigger it, for example in a checklist with advancing lettered batches. Tool
arguments and structured response bodies are not evidence. Thinking requests, whose final reports
can legitimately repeat short field lines, and requests without enabled tools (including
`tool_choice: "none"`) retain only the pre-existing exact long-span detector and its recovery
behavior.

On a live early hit, NInfer can force one native DSML calls opener per request without
retrying the prompt or retracting published text. The same tool grammar constrains the call,
including the selected function for a named `tool_choice`. The opener counts toward the
attempt's remaining completion budget but, as tool framing, is not published as text or channel logprobs.
If the opener cannot be forced, the forced call is incomplete or invalid, or the loop recurs,
published repetition fails with `generation_recovery_exhausted`. Explicit caller stops and
cancellation still take precedence.

If a repeated-reasoning or framing retry cannot recover, or the final tool-free attempt fails to
complete a text answer, the request fails with `generation_recovery_exhausted` (`server_error`,
HTTP 500 before streaming headers, or the protocol's stream error after headers). A retry must
fit the original context-limited output allowance minus only sampled IDs already published
as answer text, answer logprobs, or tool-call deltas. Tool calls currently publish only after
acceptance. Reasoning from a replaced attempt is refunded against both allowances, even if its
text or scores already streamed. The replacement gets a fresh thinking budget if its mode
permits thinking. Within a running attempt, all sampled tokens still consume output and context room.
At a settled round boundary the Engine re-funds the replacement completion reservation from
its shared KV pool, or funds its new execution window when windowed KV is enabled. It can
use the destination lane's own pages and reclaim idle retained lanes, but cannot take pages
reserved by active peers, including queued retries that have trimmed their physical pages, or
spend the protected head's shadow budget. If the pool cannot fund the replacement, recovery
fails with a distinct KV shortage; neither the prompt nor the output allowance is cut to fit. At
the reasoning cap, a detected reasoning cycle or at least one committed cycle exclusion in that
attempt prefers a repeated-reasoning retry if one remains and can be funded. If not, the lane
continues with the forced close. Once the close commits, ordinary clean retries are disabled and
published analysis is preserved. A capped nudge leaves tools enabled but permits no fresh reasoning
and emits no reasoning separator. The nudge and terminal attempt keep the request-wide forced-close
record and use the same refund rule. If retained publications have consumed the full allowance,
recovery exhausts without starting the replacement. The engine remains available.
Resending the same input blindly after exhaustion may hit the same proof.

Recovery augments terminal metadata without changing standard stop reasons or usage counts:
`usage.prompt_tokens_details.ninfer.recovery` in Chat Completions (including final streamed
usage), `usage.ninfer.recovery` in Responses and Anthropic Messages (in streaming Responses'
terminal `response` and in Anthropic's `message_delta`), and `error.ninfer.recovery` on recovery
errors. `outcome` is `nudged` (a nudge ran), `affirmed_repeat` (a nudged repeat was published),
`tool_free_answer` (terminal escalation completed a text answer), `forced_tool_call` (the forced
opener completed a call), `retried` (another replacement ran), or `exhausted`.
`forced_tool_call: true` records that the opener was selected, even if generation later failed.
`loops` appears when a short loop was cut and counts `reasoning_cuts`, `reasoning_closes` and
`tool_redraws`; without another outcome it appears beside `discarded_output_tokens` alone.
The accompanying `cause` identifies the intervention, `period` and `count`
identify the selected proof (zero without a tool proof; count saturates at six), and `attempts`
counts started replacements. An unrelated exhaustion clears an earlier tool proof. If the
final tool-free attempt fails recovery validation, exhaustion retains the escalation's proof
and the error message describes the validation failure. No outcome is a claim that the task progressed. Chat Completions
also reports discarded calls and reasoning omitted from retry history, extra prefill tokens/samples
and milliseconds, and whether a `tool_free_retry` started. On all three protocols,
`discarded_output_tokens` counts sampled IDs refunded by started replacements. Standard completion
usage (`completion_tokens` in Chat Completions, `output_tokens` in Responses and Messages) still
reports all generated work, including discarded attempts and hidden reasoning, rather than
re-tokenizing visible text or under-reporting inference work. Usage can therefore exceed
`max_completion_tokens` (or `max_tokens`) in Chat Completions, `max_output_tokens` in Responses,
or `max_tokens` in Messages. `ninfer.recovery.discarded_output_tokens` in the usage details is the
refunded portion, not a separate amount to add to standard usage. Original prompt usage is
unchanged. Raw output does not use internal recovery.

For an unintervened diagnostic baseline, launch with `--no-generation-recovery`.
This startup-only option disables both repetition-driven token exclusions and internal
reasoning/duplicate-tool retries and answer-loop intervention for every request. It leaves tool grammar, p-less sampling
at all speculative target positions, and ordinary stopping/cancellation/budgets unchanged.
Omit the flag to restore the default enabled policy. Disabled recovery can allow a loop
to consume the entire output budget; it is not recommended as a general cure for loops.
The startup log explicitly records when recovery is disabled.

A streaming Chat Completions response can retain reasoning and logprobs published before a
retry. A retry can discard held reasoning bytes, such as an incomplete UTF-8 character or a held
stop or marker prefix; scores already streamed are not retracted. The inserted blank-line
separator carries no token scores. Non-streaming responses return only the terminal attempt's
surviving reasoning and scores. Usage still accounts for work across attempts. Use the server's
request-scoped recovery logs to correlate attempts. A missing
`prompt_tokens_details.ninfer.recovery` object does not establish zero cycle exclusions: that
object reports discarded-generation retries, whereas cycle exclusions are logged.

The server emits live `[req N] recovery` console records for streaming and non-streaming
requests on all three HTTP surfaces. `retry_triggered` identifies causes such as
`repeated_reasoning`, `duplicate_tool_call`, `tool_loop_nudge`, and `tool_loop_escalation`;
`retry_started` marks the retry prefill, and `retry_prefill_complete` marks its completion.
`forced_tool_call` with cause `repeated_content` marks the committed frontier where the next
sample was restricted to the DSML opener. `loop_cut` marks a cut short loop with cause
`reasoning_loop`, `reasoning_loop_closed` or `tool_argument_loop`, and `loop_kept` one that runs on.
Both carry the loop's first repeated token as a one-based position in the attempt
(`loop_position`), its period, the repeated tokens when it was proved, and the attempt's kept
tokens. `close_hidden` marks a hidden content close; `close_released` or `close_dropped` follows with
its outcome. All three carry the close's one-based position in the attempt (`close_position`) and the
number of tokens after it. The cause of a drop is `content_close` (a second close), `stop`,
`output_limit`, `context_capacity`, `close_token_bound`, `invalid_tool_call`, `cancelled`,
`request_error` or `engine_error`. `exhausted` is a warning before the request
error. `finished` reports other terminal outcomes (including cancellation, output limits,
`request_error` for a request-local failure, or `engine_error` for an engine failure), not a
claim that the task succeeded. Records include started attempt count,
cumulative discarded reasoning/tool counts and refunded output tokens, generated tokens and
remaining output allowance (the newly funded allowance on `retry_started`).
`cycle_exclusion` means a round with one armed root-token exclusion committed, not that a retry
occurred or that it changed the counterfactual draw. Events sample request-wide powers of two
and the first, tenth and twentieth exclusions in each attempt. Recovery records carry the exact
current `attempt_cycle_exclusions` and `exclusion_1`, `exclusion_10`, `exclusion_20` (one-based
positions in cumulative generated tokens; zero if not yet reached). Retry-trigger and terminal
records close out each attempt's count; `cycle_exclusions` is request-wide.
These recovery records contain no prompt, reasoning, tool arguments, or token text, and never
enter HTTP model-output chunks. Successful grammar enforcement does not generate recovery
records. A deferred DeepSeek argument rejection can trigger a bounded retry under the
[tool-grammar contract](#constrained-output), with a separate diagnostic record for the failure.

With `--kv-ram-system-prompts N`, the RAM cache can retain N distinct rendered system prefixes even
when the first user message differs (DeepSeek-V4.1-Flash: see
[execution behavior](#execution-behavior)). The feature defaults to zero/off and shares
`--kv-ram-capacity`; it does not enable disk caching. `/metrics.json` exposes
`kv_ram.system_prompts` with `limit`, `entries`, `used_bytes`, `restores`, and `evictions`.
Prometheus exposes the corresponding `ninfer_kv_ram_system_prompt_limit`, `_entries`, `_used_bytes`,
`_restores_total`, and `_evictions_total` series. The per-request completion log includes
`system_cached=Ntok` and structured `result.system_prompt_cache_hit_tokens`: the number restored
specifically from a retained system-prefix entry for the initial prefill, not a sum across recovery
attempts. A longer conversation-prefix hit can win instead and is reported in the existing `cache`
count and `reuse_source`. These are cache observations, not a claim that every system prompt fits or
that every restore improves latency.

### Response object and usage

A terminal wire response has `object: "response"`, one of `completed`, `incomplete`, or
`cancelled` in `status`, and a typed `output` array. NInfer may emit:

- a `reasoning` Item containing raw `reasoning_text` and an empty summary;
- an assistant `message` containing an `output_text` part;
- one or more `function_call` Items.

When the request enables the logprob report, the `output_text` part carries `logprobs`: one
`{token, logprob, bytes, top_logprobs}` object per output-text token, with the semantics of the
Chat Completions [token log probabilities](#token-log-probabilities). The response echoes the
request's `top_logprobs`.

Ordinary model/string stops produce `completed`. Output-token or context-capacity exhaustion
produces `incomplete` with `incomplete_details.reason: "max_output_tokens"`. Errors accepted after
an SSE response has started produce `response.failed`; validation and preparation errors remain
normal HTTP error responses.

Usage is checkpoint-native:

```json
{
  "input_tokens": 42,
  "input_tokens_details": {"cached_tokens": 17},
  "output_tokens": 12,
  "output_tokens_details": {"reasoning_tokens": 5},
  "total_tokens": 54
}
```

`input_tokens` includes the chat template and expanded media tokens. `cached_tokens` is the exact
resident prompt prefix reused by Engine. `output_tokens` is the count of accepted generated token
IDs, including a withheld stop token when applicable. `reasoning_tokens` is counted in the Qwen
output decoder while accepted tokens are still in the reasoning channel; it is not estimated by
re-tokenizing decoded text.

### Responses streaming

Set `stream:true` for semantic Server-Sent Events. Every frame uses both the SSE event name and a
matching JSON `type`, and every JSON event has a monotonically increasing `sequence_number`:

```text
event: response.output_text.delta
data: {"type":"response.output_text.delta","sequence_number":7,...}

```

The normal lifecycle is:

1. `response.created`, then `response.in_progress`;
2. `response.output_item.added` and `response.content_part.added`;
3. zero or more `response.reasoning_text.delta` or `response.output_text.delta` events;
4. matching `*.done`, `response.content_part.done`, and `response.output_item.done` events;
5. exactly one `response.completed`, `response.incomplete`, or `response.failed` terminal event.

With the logprob report enabled, each `response.output_text.delta` carries the `logprobs` of the
tokens committed with it (a delta may carry tokens and an empty `delta` while their text is
held), and `response.output_text.done` carries the complete list.

Function arguments use `response.function_call_arguments.delta` and `.done`. IDs, output indices,
and content indices remain stable, and concatenated deltas equal the terminal Item. Responses SSE
does not emit the Chat Completions `[DONE]` sentinel. With tools enabled, ordinary answer text still
streams immediately; only an ambiguous `<tool_call>` suffix or the structured tool region is held.
An interrupted declared-tool envelope (caller stop, cancellation, or output budget) is not
published as a call or flushed into prose. Already completed calls are kept separate from text.
Long reasoning is not by itself a loop or a reason to truncate output.

### Local response state and resources

`store` defaults to `true`. Stored Responses live only in this server process and are bounded by an
LRU store. They are lost on restart and are not OpenAI's durable cloud retention service.

`previous_response_id` reconstructs the complete stored input/output Item history before the new
input. The current `instructions` value is placed first but is not saved into the continuation
context, matching the Responses rule that previous top-level instructions do not carry forward.
Function definitions are request configuration rather than conversation Items and must be sent
again on tool-result turns. The reconstructed prompt follows the ordinary Engine path, so resident
prefix reuse applies naturally.

A stored Response also retains its resolved `preserve_thinking` value. A child which omits the
field inherits the parent value. An explicit different value creates a new semantic branch; prompt
rendering and identity still determine reuse. Changing the boolean alone never invalidates an exact
current frontier or a complete matching rewrite checkpoint.

Resource behavior:

| Endpoint | Contract |
|---|---|
| `GET /v1/responses/{id}` | returns the stored terminal object, or 404 `response_not_found` |
| `DELETE /v1/responses/{id}` | removes public retrieval and returns `response.deleted`; descendant contexts already retained by other Responses remain usable |
| `GET /v1/responses/{id}/input_items` | returns normalized Items supplied to that request; supports `after`, `limit` `1..100` (default `20`), and `order` `asc|desc` (default `desc`) |
| `POST /v1/responses/{id}/cancel` | explicitly fails because background execution is unsupported |
| `POST /v1/responses/compact` | explicitly fails with `compaction_not_supported` |

`store:false` Responses cannot be retrieved or used as `previous_response_id`. LRU eviction and
explicit deletion also make an ID unavailable. A single Response larger than the configured store
capacity fails with `response_store_capacity_exceeded` rather than silently pretending it was
stored.

### Responses input token count

`POST /v1/responses/input_tokens` accepts exactly `model` and `input`, performs the same typed Item,
template, and media expansion, and does not run generation:

```bash
curl http://127.0.0.1:8080/v1/responses/input_tokens \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","input":"Count this prompt."}'
```

```json
{"object":"response.input_tokens","input_tokens":11}
```

Unsupported Create fields include Conversations, prompt templates, context management, hosted
moderation, prompt-cache controls, safety/user identifiers, Structured Outputs/JSON mode,
any `include` other than `message.output_text.logprobs`, background execution, compaction,
files/audio, and OpenAI-hosted/MCP/custom tools. These are compatibility boundaries, not silently
accepted placeholders.

## Anthropic Messages

```bash
curl http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "max_tokens": 128,
    "messages": [
      {"role": "user", "content": "Explain prefix reuse in one sentence."}
    ]
  }'
```

The endpoint supports top-level system text, ordered mid-conversation system messages,
user/assistant history, text and image blocks, thinking blocks, tool-use history, tool results,
client-defined tools, non-streaming responses, and Anthropic SSE events.
Mid-conversation system messages remain at their `messages` array position and are not merged into
the top-level system instruction. A system section must follow a user/tool-result message and be
final or immediately precede an assistant message; it cannot interrupt a tool-use/tool-result pair.
Consecutive system messages remain separate ordered turns.
`max_tokens` bounds the output allowance, including thinking. After recovery, cumulative
`usage.output_tokens` can exceed it because usage counts discarded attempts too.

`thinking.type: "disabled"` disables thinking; other supported values enable it. Returned thinking
blocks carry the message id as a non-empty opaque `signature` (a `signature_delta` just before the
block's `content_block_stop` when streaming); echoed thinking text is lowered directly into history
and the signature is not validated.
The independent top-level `preserve_thinking` boolean controls closed-turn history and otherwise
uses the server default.

Anthropic `output_config.effort` accepts the protocol values `low`, `medium`, `high`, `xhigh`, and
`max`. The value is then checked against the loaded chat template in the same way as the OpenAI
endpoints; the registered effort-capable template exposes `low`, `medium`, and `xhigh`, and
DeepSeek-V4.1-Flash exposes `low`, `medium`, `high`, `xhigh` (mapped to `high`), and `max`. Combining
an effort with `thinking.type: "disabled"` is rejected as contradictory.

Anthropic's `model` field is treated as a response label and does not select the loaded artifact.

`POST /v1/messages/count_tokens` uses the artifact's tokenizer, chat template, and media expansion
without running GPU generation:

```bash
curl http://127.0.0.1:8080/v1/messages/count_tokens \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "Count this prompt."}]
  }'
```

### Per-request reasoning limit

A positive uint32 cap is accepted through Chat Completions `thinking_token_budget`, Responses `ninfer.thinking_token_budget`, or Anthropic Messages `thinking.budget_tokens`. On the OpenAI routes, `thinking.budget_tokens` is ignored. `ninfer-serve --default-thinking-token-budget N|off` sets the cap inherited when that exact request field is omitted; the built-in default is `off` (unlimited). Explicit null disables the server cap, and an explicit positive integer overrides it. Null `ninfer` or `thinking` wrappers do not opt out. Zero, fractional, negative and overflowing values are rejected; `4294967295` is supported.

The cap resolves after final thinking and reasoning effort. An inherited cap is inactive when thinking is disabled, while an explicit positive cap with disabled thinking is a 400 error. A positive supported effort can enable thinking and inherit the cap even when the server defaults thinking off. Anthropic adaptive thinking without a budget inherits the server cap. Reasoning effort itself is unchanged. The resolved effective cap is passed to the Engine and request log; server-start logs record the configured default. The deployment Compose command sets this default to `16384`. No public strategy selector is provided.

The policy charges newly committed reasoning body token IDs in the current attempt, excluding
historical input and framing. KV suspension preserves that count. At the cap, evidence of a
reasoning cycle prefers a funded ordinary clean retry; otherwise the policy forces the native
close. Every replacement refunds discarded reasoning-body tokens against both allowances,
including reasoning that was streamed. Unpublished answer and tool tokens also refund the output
allowance. All generated work still counts toward total completion usage. The fixed retry bounds still apply. Once closed by policy, published analysis is preserved and no further
reasoning is allowed on the capped tool-loop nudge or terminal attempt. Cycle escape and framing
repair remain active. Caller stops and cancellation still terminate the request. If a length
finish coincides with the reasoning cap, the length finish takes precedence. A policy-forced close consumes completion/context room
and carries intervention provenance; it is not a naturally sampled close. The private Retry
comparator remains separate and bounded.

Final usage adds `ninfer.reasoning_limit` when a cap is active on all three protocols, including
final streaming usage. `budget_tokens` is the allowance and `used_tokens` is the charge to that
allowance in the current attempt only.
`total_used_tokens` counts each attempt's policy work once,
including discarded ones; the Prometheus `ninfer_reasoning_limit_tokens_total` counter aggregates
that total. This policy count is distinct from standard reasoning-token usage. `forced_closes`,
`budget_retries`, and `limit_reached` also report request-wide intervention data. Request logs
record the resolved cap (null for unlimited) and source parameter. Proxies may discard vendor
usage fields, so resolved request diagnostics establish whether forwarding worked.

Reasoning-limit diagnostics also include `forced_tokens`, a separate framing provenance list with `generated_token_index`, `token`, `policy_forced=true`, and `target_logprob`. The index refers to the request's cumulative generated-token sequence, including discarded attempts. The logprob is the original unmasked target value when requested and available; otherwise it is null. These framing records do not appear as answer/reasoning channel logprobs and never report masked probability one as model confidence. Errors ending admitted requests retain the current attempt's policy count and request-wide intervention data under `error.ninfer.reasoning_limit`, in request-error logs, and in process counters.

## Authentication and CORS

Pass `--api-key VALUE` to require the same value as an OpenAI bearer token or Anthropic
`x-api-key` header. `GET /health`, `GET /metrics`, `GET /metrics.json`, and CORS preflight
requests remain unauthenticated. Binding `--host 0.0.0.0` therefore exposes occupancy, queue
depth, and token totals to anyone who can reach the port.

```bash
curl http://127.0.0.1:8080/v1/models \
  -H 'Authorization: Bearer local-secret'
```

`--cors` adds permissive browser CORS headers. It is disabled by default.

## Server options

| Option | Meaning | Default |
|---|---|---:|
| `--host H` | listen address | `127.0.0.1` |
| `--port N` | listen port | `8080` |
| `--api-key KEY` | required bearer or `x-api-key` value | unset |
| `--model-id ID` | override the public OpenAI model alias | artifact `identity.model_id` |
| `--max-context N` | logical context ceiling of each sequence | `8192` |
| `--kv-capacity N\|auto` | explicit shared KV capacity, or automatic sizing for the selected target | `auto` |
| `--kv-ram-capacity off\|N` | pinned host capacity in MiB for prefixes; Qwen targets also use it for live suspension and output windows up to 8192 tokens; DeepSeek-V4.1-Flash: retained lanes only, at most 16384 (8192 recommended) | `off` |
| `--kv-idle-timeout SECONDS` | Flash-Next RAM tier: timeout retained idle lanes except the most recently idle lane; ordinary state migrates complete to RAM and disposable state is released; `0` disables | `30` with Flash-Next RAM enabled; otherwise `0` |
| `--kv-idle-headroom TOKENS` | Flash-Next idle expiry continues only while the expert cache's lendable KV extents are fewer than its flex demand plus this headroom (rounded up to extents); `0` evicts only to cover the demand; requires an enabled idle timeout | `200000` |
| `--kv-disk-capacity off\|N` | SSD KV prefix-cache pack-file capacity in MiB; `off` disables the tier | `off` |
| `--kv-disk-location PATH` | directory for the SSD page store; required iff `--kv-disk-capacity` is enabled | unset |
| `--kv-disk-compress off\|zstd` | zstd-1 on new GDN/hidden/cyclic writes; KV pages stay uncompressed | `off` |
| `--max-concurrency N` | maximum admitted requests; `1..16` for DeepSeek-V4.1-Flash, `1..12` for Qwen | `1` |
| `--max-pending-requests N` | additional requests allowed to wait for admission | `16` |
| `--pending-timeout-ms N` | maximum preparation-plus-admission wait | `300000` |
| `--prefill-chunk N` | text-prefill chunk | `4096` |
| `--prefill-step N` | DeepSeek-V4.1-Flash only: prompt tokens per prefill step: `16384` or a smaller multiple of `--prefill-chunk`. Other requests decode only between steps, so a smaller step shortens their pauses. Below `16384` the first step of a prompt also waits for `--mixed-forward-rounds` decode rounds while other requests decode; at the default it runs at once | `16384` |
| `--mixed-forward N` | prefill step width while other requests decode: the prefilling request advances at most `N` tokens per step and yields `--mixed-forward-rounds` decode rounds between steps; a multiple of `256`, at most `--prefill-chunk` and `4096`; `0` prefills the whole prompt first | `4096` |
| `--mixed-forward-rounds N` | decode rounds between shared prefill steps | `12` |
| `--mixed-forward-min-tokens N` | remaining uncached suffix threshold for shared pacing; smaller suffixes finish prefill-first; `0` applies the fixed cadence to every suffix and disables short-prefill interruption | `4096` |
| `--log-stats-interval-ms N` | aggregate throughput report interval; `0` disables it | `5000` |
| `--device N` | CUDA device index | `0` |
| `--max-request-mib N` | body-size limit before JSON parsing | `384` |
| `--request-log-jsonl FILE` | append full-precision server/request records | disabled |
| `--response-store-max-records N` | maximum locally retained Responses objects | `1024` |
| `--response-store-max-mib N` | total local Response envelope/Item/context budget | `256` |
| `--kv-dtype bf16\|int8\|nvfp4` | KV-cache storage | `nvfp4` |
| `--sage` | Sage3 recipe on NVFP4 KV: V is stored with one scale per (dim, 16-key block), and prompt prefill runs PV as FP4 P × FP4 V (with SmoothQ); decode and verify keep BF16 P·V on the same cache. Requires `--kv-dtype nvfp4`; excludes `--keep-frac` / `--xattn-tau` | off |
| `--keep-frac F` | Sparge prompt-prefill tile skipping on NVFP4 KV: per 128-query tile, keep the top fraction `F` `(0,1]` of 64-key tiles by mean-Q·mean-K score, plus forced leading-sink and local-window tiles. `1` is dense; decode, verify and ≤6-token chunks stay dense | `1` |
| `--xattn-tau F` | XAttention prompt-prefill block skipping on NVFP4 KV: keep the 128-key blocks covering attention mass `F` `(0,1]` once more than 8,192 keys are visible. `1` is dense; exclusive with `--keep-frac` below `1`; decode and verify stay dense | `1` |
| `--spec none\|dflash` | explicit backend override; MTP execution is disabled | DFlash2 if present, otherwise off |
| `--draft-tokens N` | 27B DFlash2 `1..7`; Flash-Next `0..3` | automatic: `7` for 27B, ceiling `3` for Flash-Next; otherwise `0` |
| `--adaptive-draft` | DeepSeek: [online DSpark K0–5](cli.md#context-and-memory), bounded by `--draft-tokens`, using current batch size, round times and request acceptance. Flash-Next: measured seconds per published token over K0..N per batch size, bounded exploration. 27B: pick the live draft arm by `E[Y]/T(arm,C,L)` (nested hop acceptance; DFlash learns engine-global hop hazards from one exploration round in 32, and tree depth hazards from every tree round; forgetting least-squares T; each captured arm measured once per batch size; 1 ms switch cost). DFlash with `--draft-tokens N` (N=5..7) captures chains `{3..N}` plus a `k=2` chain for batches of nine or more, `--draft-tokens 4` stays `{4}`; Qwen3.8 DFlash2 adds the `W=12` tree arm for batches of up to four | on with automatically selected companions; otherwise off |
| `--dflash-verify-width N` | 27B only: pin the draft window's DFlash verify width (`W=k+1` chain, wider: packed tree, at most 16) for every batch size and disable the adaptive tree arm; chain-only targets require `W=k+1` | auto |
| `--dflash-p-less-draft-temperature T` | Pins the DFlash2 draft temperature `0..2` for p-less requests: drafts are drawn from the 16-candidate path-select softmax at `T` and verified against that proposal, so output stays exactly the p-less target distribution. `0` drafts greedily. Unset, the engine calibrates it online per p-less `--temperature` and draft length: every chain round scores eight candidate temperatures against the verified target distribution and the next round uses the best ([calibration](performance.md#dflash2-p-less-proposal-calibration-2026-10-03)) | calibrated |
| `--lm-head-draft` | 27B optimized proposal head; unsupported on Flash-Next | on with automatic 27B DFlash2; otherwise off |
| `--default-max-tokens N` | output limit when omitted by a request | `8192` |
| `--vision` | enable media input and load Vision GPU allocations | off |
| `--no-cuda-graph` | disable CUDA Graph decode | graphs on |
| `--no-prefix-reuse` | disable compatible-prefix caching | prefix reuse on |
| `--context-checkpoints off\|on\|a,b,c` | automatic prefill ladder: `off` captures none, `on` uses the standard marks (24576, 36864, 53248, 77824, 102400, 151552), and a comma list sets custom marks. `on` and custom lists require DFlash, selected automatically or with `--spec dflash`. Marks at or above `--max-context` stay unused. Advertised freeze `F` is the committed chunk end at or past the mark. | `off` |
| `--ngram-table PATH` | qwen3.8-flash-next only, and required by it: the 8-bit n-gram (PLE) table file (`ngram_table.int8.bin`); other targets reject it | unset |
| `--ngram-ram-capacity off\|N` | qwen3.8-flash-next: N MiB of unlocked host RAM (records plus a 60 MB index for the real table) holding a scale-ranked subset of the n-gram table's rows, chosen and copied by a scan of the whole table during startup (with `--expert-helper-pci`, concurrently with the routed-record pass); resident rows are never read from the SSD. Startup fails when N plus the host regions startup has yet to allocate and 4096 MiB of headroom exceed `MemAvailable` or the cgroup's remaining `memory.max` (its inactive file cache counted as free), or when N exceeds what the whole table needs (49,495 MiB is the largest value the real table accepts; larger values are rejected, not clamped). The region is not locked, so host memory pressure can swap it. deepseek-v4.1-flash: N MiB of unlocked host RAM holding the Engram table's highest-ranked rows (`off` holds none). qwen3.8-27b rejects it | `off`; deepseek-v4.1-flash 4096 |
| `--expert-helper-pci DOMAIN:BUS:DEVICE.FUNCTION` | Experimental Flash-Next or DeepSeek-V4.1-Flash expert helper for decode, verification and prefill: one startup-selected gfx1201 R9700; requires `NINFER_ENABLE_HIP_EXPERT_HELPER=ON`. Repeatable once with a distinct address; two addresses resolve roles; Flash-Next refuses two-helper execution and DeepSeek runs it, unqualified, on qualifying links ([CLI](cli.md#experimental-flash-next-expert-helper)) | unset |
| `--expert-helper-roles auto\|ordered` | With two `--expert-helper-pci` addresses only (rejected otherwise): the hot-helper rule ([CLI](cli.md#experimental-flash-next-expert-helper)) | `auto` with two addresses |
| `--expert-profile cal1\|code\|decomp` | Startup-only selector for the 1214 DeepSeek superset. `code` and `decomp` require two static helpers without flex mirrors or host spill; `decomp` also requires its recorded Hot mirror floor. SSD reuse is profile-specific. This is not a request field. | `code` when present, otherwise `cal1` on the superset; native keep on unprofiled artifacts |
| `--expert-pair-split ranked\|layer-balanced` | DeepSeek-V4.1-Flash with two static helpers only: startup division of the helper-owned records between the two R9700s ([CLI](cli.md#common-options)) | `ranked` |
| `--expert-helper-margin MIB` | DeepSeek-V4.1-Flash with two static helpers only: MiB of each R9700's record budget left unallocated, 64 to 512 ([CLI](cli.md#common-options)) | `512` |
| `--expert-primary-pins auto\|none\|FILE` | DeepSeek-V4.1-Flash decomp with two static helpers only: the records the RTX 5090 must own ([CLI](cli.md#common-options)) | `auto` |
| `--expert-placement-counts SHA256:FILE` | DeepSeek-V4.1-Flash decomp only: the route counts that place the experts at startup ([CLI](cli.md#common-options)) | compiled counts |
| `--expert-flex-mirrors` | Experimental DeepSeek primary mirrors in wholly unreserved KV extents with static helpers or the adaptive pair. KV admission reclaims the extents before mapping them; prefill uses durable records only ([CLI](cli.md#common-options)) | off |
| `--expert-route-profile PATH` | Flash-Next and DeepSeek-V4.1-Flash: keep a history of cumulative decode/verify routed-set snapshots in a per-start directory beside `PATH` ([telemetry](#speculation-and-route-telemetry)) | unset |
| `--speculation-log PATH` | Flash-Next DFlash2 or DeepSeek-V4.1-Flash DSpark: append numeric lane-round, batch-timing and request statistics as JSONL ([telemetry](#speculation-and-route-telemetry)) | unset |
| `--qsa-select-budget 512\|1024\|2048` | qwen3.8-flash-next only: complete four-token QSA blocks each query attends to beyond its tail | `512` |
| `--expert-prefill-activation a8\|a16` | qwen3.8-flash-next only: activations of the routed experts in prefill. `a8` quantizes each expert input row to E4M3 with an FP32 row scale on both cards (and sends the helper half the activation bytes); `a16` keeps BF16. A8 is faster with higher measured mean KL (see the Flash-Next plan). Dense prefill, decode, and verification stay A16. There is no per-request field. Other targets reject it | `a8` |
| `--prefill-mode full\|replay` | DeepSeek-V4.1-Flash only: `full` runs all 40 layers over every prompt token. `replay` selects DeepSeek's trained-for 8B-active prefill with zero or two expert helpers. The encoder and layer 20's compression and index keys process every token; the decoder runs only over the last 128 tokens of the append with sliding windows truncated there. Cold prompts of at most 128 tokens and appends shorter than 128 tokens to a held sequence run the full forward. Decode, verification and `score` are unchanged. Replay stays opt-in pending state, performance and task-quality qualification on this pruned build; changing the default requires user approval ([semantics](cli.md#deepseek-v41-flash-bounded-replay-prefill)) | `full` |
| `--no-thinking` | disable thinking by default | thinking on |
| `--default-thinking-token-budget N\|off` | cap inherited by thinking requests that omit their reasoning budget | `off` |
| `--preserve-thinking` | preserve closed-turn assistant reasoning by default | off |
| `--system-prepend TEXT` | prepend TEXT to the leading system/developer instruction on every request; inserts a system turn if none exists | off |
| `--cors` | permissive browser CORS headers | off |
| `--temperature F` | process-level temperature override | unset |
| `--top-p F` | process-level top-p override | unset |
| `--top-k N` | process-level top-k override | unset |
| `--min-p F` | process-level min-p override | unset |
| `--presence-penalty F` | process-level presence-penalty override | unset |
| `--frequency-penalty F` | process-level frequency-penalty override | unset |
| `--seed N` | fixed seed when a request omits one | fresh random seed per request |
| `--greedy` | force exact argmax for all requests | off |
| `--no-p-less-sampling` | opt out of p-less and use top-p/top-k/min-p/penalties | p-less on |

### Speculation and route telemetry

`--expert-route-profile PATH` records unique `(layer, expert)` jobs per packed decode or
verification round, not token assignments; prefill is excluded and rejected proposals count.
Its version-1 JSON contains `identity: {model_id, weights_id}`, `uptime_s`, `rounds`,
`codecs` (per record codec class: `{decode_lookups, decode_misses}`), `hit_rate`, `miss_bytes`, and
integer `decode_lookups` in layer-major order. Flash-Next writes `codecs: {nvfp4, f3g32}` and
`decode_lookups[48][512]`. DeepSeek-V4.1-Flash writes `codecs: {iq}` (all IQ records, regardless
of layer codec), `checkpoint`, `expert_profile`, and `source_ids` in the same order as the counts.
It writes 40 layers of 192 counts for `native` and `cal1`, and 40 ragged layers of 193–201 counts
for `code`, excluding router padding. The profiled inventory with a static helper pair and no
flex mirrors also reports a `static_placement_digest` (a decimal string over durable owners and
both banks' mirror membership in local row order). Compare it only with the same ordered keep
and helper roles. DeepSeek misses are lookups of records in the pinned
host tail: exact with static residency; with adaptive residency each movement epoch's lookups are
attributed by the record's location when the epoch is serviced, so only the lookups around a move
are attributed approximately. The rest of this paragraph describes Flash-Next.
`hit_rate` is the **global routed-set residency rate**: `(lookups - misses) / lookups` (zero
before any lookup). With the expert helper enabled, lookups include every distinct helper-owned
expert routed in that layer/round, and records resident on the helper count as hits.
Misses count only non-resident local records demanded on the NVIDIA primary; `miss_bytes` is
that logical demand times each codec's record size. It excludes helper activation/partial
exchange bytes and speculative staging of unused records, so it is not measured PCIe traffic.
This is **not** the 5090-domain cache hit rate, whose denominator excludes helper-owned experts.
The Program creates a private directory `PATH.<unix-seconds>-<unique>/` once per start; the
parent directory must exist. It atomically publishes a new file there at startup, every five
minutes at a settled round boundary, and at clean shutdown. The file is fsynced before its
atomic rename, and the single writer never reuses a name in the start's unique directory. Files
are named `routes-<sequence>-<unix-seconds>.json` (six-digit zero-padded write sequence from
000000, wall-clock seconds of the write); the sequence, not the timestamp, orders them. Each file is cumulative since process start, so subtracting
consecutive files gives per-interval counts and the file series replays routing drift at
five-minute resolution; the newest file is the whole start. Each file is about 140 KB, so a
continuously busy server accumulates roughly 40 MB per day. There is no retention: delete old
start directories yourself. Idle time does not force a write until the next round; SIGKILL cannot
save the final partial interval. Neither `PATH` itself nor files from earlier starts are
replaced. For offline placement, sum one snapshot per start with `merge-routes` below.

With `--expert-residency adaptive` each file also holds a `movement` object: `mode`,
`gate_open`, cumulative `epochs`, `commits`, `dropped`, `hysteresis_stops`, `cost_stops`,
`guarded`, `claimed` and `gate_closed_epochs`, `started` and `completed` exchanges by kind (`P-RAM`,
`H-RAM`, `P-H`), `copies` and `bytes` by edge (`P->RAM`, `RAM->P`, `H->RAM`, `RAM->H`),
`recent_epochs` (the policy epochs completed since the previous file, each with its `rounds`, its
`lookups` by where each record sat at the epoch's end, `P`, `mirror`, `tail-flex`, `H` and
`mapped`, its completed `exchanges`, `gate_open`, `cost_stops` and the policy's decayed `ram_flex` and
`ram_mapped` lookups per codec (NVFP4, F3), whose ratio prices an F3 RAM record), and `locations[48][512]` (0 = 5090, 1 =
helper, 2 = host RAM). `tools/parity/qwen3_8_flash_next/movement_replay.py --snapshots` replays the
policy over such a series and sets the measured serving shares beside the static placement's on
the same counts; its `--startup-flex-slots` is the `flex-slots-F3=` field of the server's
`expert-helper tiers` line, which the startup placement's bank order depends on. DeepSeek's
snapshots carry no `movement` object (its adaptive residency logs each epoch to stderr), and
`tools/convert/deepseek_v4_1_flash/route_counts.py --profile PATH ... --output HEADER` turns them
into the 1017 compiled placement counts. Pass one cumulative snapshot (or the entire snapshot directory)
per serving start, not the history files of one start as separate inputs. The converter takes the
highest write sequence in each directory and discounts each start's lookup volume relative to the
newest snapshot timestamp (`--profile-half-life-hours`, default 24). The 1214 prior is compiled
with `--generated-routing SUMMARY`. It counts six pruned routes per layer at positions predicting
assistant-generated reasoning, visible text, or tool calls in recorded sessions, excluding
non-generated positions. These are per-position counts, not distinct hits per decode or
verification round. Only 1214 artifacts with the same ordered keep IDs use it; other 1214
artifacts use uniform counts. The selected prior seeds durable placement, startup mirrors against
live byte budgets, and the adaptive policy. The server does not read the routing summary or served
snapshots.

`--speculation-log PATH` requires DFlash2 or, for DeepSeek-V4.1-Flash, DSpark (including its
K0 rounds). It records no tokens,
text, client IDs, seeds, or addresses. The Engine's opaque numeric request IDs and batch
counters are scoped by a JSONL `session` record (`version: 1`) at every open. Each settled
lane-round records:

- `type: "round"`, request `id`, `batch`, compact batch size `c` and the Program's `helper`
  placement flag (not the fraction of routes actually executed on the helper).
- Executed `k`, verified `extent`, accepted draft prefix `accepted`, published total `published`,
  and `full_walk` (the entire raw verified output was published). A DSpark row aborted by a
  tool grammar failure has `published: 0` and `full_walk: false`; peers settle normally.
  Aborts, truncation and cancellation must not be interpreted as draft rejection.
- `sampler` (0 greedy, 1 p-less, 2 filtered) and `top1`, one maximum probability from the
  16-way Markov selector's actual proposal law per executed draft column, including columns
  clipped by extent (DeepSeek: the DSpark drafter's 16-candidate law). Greedy proposal laws are
  one-hot; K0 has no confidence values. Adaptive DSpark also records `draft_hop0_exposure`,
  the request-local discounted first-hop exposure entering the round. It can be nonzero in a
  K0 round or at the first decode round after an exact-frontier append.

Each settled batch also records one `type: "timing"` record with its `batch`, `c`, executed `k`,
`helper` placement flag, `split` (the round's helper exchange ran as two pipelined halves),
`valid` (false when its device stamps were out of order: its per-card times are then 0 and the
analyzer counts it as `invalid_batches`) and `replay_ms`, the 5090 stream time of the round, `tail_misses` (5090 cache demand misses, each a
record moved over its link) and `link_5090_mb` (logical 5090 link payload). With the helper it
adds `helper_routes`, `link_r9700_mb` and the per-card fields of
the [round timing](maintainer/qwen3.8-flash-next-expert-helper.md#round-timing), each measured on
one card's own clock: `wait_5090_ms` (the 5090 waiting for R9700 partials), `busy_r9700_ms`,
`wait_r9700_ms` (the R9700 waiting for 5090 requests) and `lead_r9700_ms` (its wait for the
round's first request). DeepSeek measures no transfer counters: its timing record holds `batch`,
`c`, `k`, `helper`, `split: false`, `valid: true` and `replay_ms`, wall time inside the settled
Program transaction. K0 is one decode call; K>0 sums drafting and verification with accepted-state
settlement. Neither includes the executor's intervening publication decision or lane retention.
DeepSeek also reports `draft_ms` (through proposal readback), `settlement_ms`, the graphs
captured in the round (`graph_preparations`), the batch-and-width shapes whose graphs were evicted
to make room (`graph_evictions`) or captured again after an eviction (`graph_recaptures`), and the
batch's `role` (`selected`, `pool_probe` or `timing_probe`). Steady recaptures mean that the
traffic uses more shapes than device memory holds. K0
has zero draft and separate settlement times. The timing log includes graph preparation, but
the online picker fits only rounds without graph
capture or reinstantiation, overlapping KV copies (including SSD restore scatters), or clamped
extents. It fits by batch size, up to 16, and context length.

A `request` record reports `id`, `prompt_tokens`, `output_tokens`, initial `sampler` and
`temperature`, and `outcome` (0 completed, 1 cancelled, 2 failed). Per-round sampler can differ
from the initial sampler on a retry. `drops` records contain a cumulative `count` per session.
The writer publishes batches of settled records from a bounded 4,096-record queue on a host
thread. If it cannot keep up, a whole batch (or a single request summary) is dropped, never
waiting on file I/O in decode. The writer flushes periodically; this is not crash-durable. At
clean shutdown it writes the at most 4,096 records still queued, a final `drops` record, flushes,
and closes the file. Shutdown waits for those writes without a timeout, so a stalled filesystem
delays shutdown until its writes return. An interrupted write can leave a torn final line, which
the analyzer skips. A write error is reported to stderr and disables further output without
stopping decode.

Use a private directory and a separate regular file from other logs; only one live writer
may open the path. A symlink, FIFO, device, or other non-regular `PATH` is rejected at startup
before anything is written. New files are created with mode `0600` (existing permissions are
unchanged).
The file grows across runs. To archive/rotate it, stop serving cleanly before moving it.

```sh
analyzer=tools/debug/qwen3_8_flash_next/analyze_speculation_log.py
python3 -I "$analyzer" analyze /path/to/speculation.jsonl
python3 -I "$analyzer" merge-routes /path/to/expert-route-profile.json.* > /path/to/combined-routes.json
```

`merge-routes` takes one input per start: a start directory (its newest snapshot is used; an
empty one, from a server stopped before its first write, is skipped with a warning) or one
snapshot file.

The analyzer reports per-placement, per-batch hop acceptance and measured-cost fixed-arm,
picker, and confidence-gate simulations for p-less. Cross-arm comparisons use matched-prefix
proxies rather than ranking yields from different adaptive cohorts. Those proxies
hold recorded draft paths fixed; changing K can alter both the proposal and the p-less block
verifier's earlier decisions. They screen tuning candidates, not correctness or speed claims.
Each cell's `round_timing_ms` gives the mean `timing` fields per executed K (`-split` for
pipelined rounds). Its built-in round costs are Flash-Next's measurements; for a DeepSeek log the
acceptance statistics stand alone, and the cost simulations need its own costs (`--costs`).
Both diagnostics are available with the same flags in the CLI.

### Scheduling and cache options

Mixed prefill defaults to `--mixed-forward 4096 --mixed-forward-rounds 12
--mixed-forward-min-tokens 4096`. Remaining uncached suffixes below 4,096 tokens finish
prefill-first. At or above 4,096, the owner advances by up to 4,096 tokens per twelve decode
rounds while other requests are ready. The decision uses the selected lane's actual reuse
frontier and is reevaluated after every chunk, including checkpoint splits. With no ready
decoders, prefill runs uninterrupted.

With DFlash, eligible shared steps run alongside target verification; initial admission
prefill remains separate. Other backends yield separate decode rounds between shared steps.
The cadence is not a fixed fraction of GPU time or accepted tokens. These are startup
options, not per-request API fields. Concurrency and speculation remain independent options.

At a completed chunk boundary, an eligible queued text suffix below the threshold may run
before a large owner continues, provided a spare lane and all required resources already fit.
Both requests retain independent lane/KV/GDN state. This path does not evict retained state,
restore a host prefix, offload an active request, or borrow a vision/transient lease. Resident
reuse on the spare lane is eligible; disposable cached-source forks use ordinary admission.
Only one short prefill may interrupt before the large owner advances another nonzero chunk.
Only an eligible FIFO queue head can take this shortcut, subject to existing decode-debt
limits; later short requests cannot bypass an earlier waiting request. Without a usable spare lane, the current owner continues.

The historical fixed W4096/rounds1 configuration scored **1.0148** on RTX 5090 with three decode lanes plus one
8,192-token prefill owner, NVFP4 KV, adaptive DFlash k=5, and the optimized proposal head.
The full lane/width score, accepted decode throughput, TTFT, and round-spacing tables are in
`docs/performance.md`, “Qualified mixed-execution frontier on the merged runtime (2026-10-15)”.
This is a measured combined-efficiency score for that workload, not a guaranteed speedup or
preservation of standalone decode speed. A matched confirmation after the October 18
experimental integration scores **1.0166** for the same configuration; its evidence is
recorded alongside the historical tables.
These fixed-cadence scores do not describe the remaining-work default, which finishes small
checkpoint tails exclusively. Its functional latency comparison is in `docs/performance.md`,
“Remaining-work policy and spare-lane interruption (2026-10-19)”.

To change the prefill/decode ratio:

- Keep `--mixed-forward 4096 --mixed-forward-rounds 12 --mixed-forward-min-tokens 4096`
  for size-dependent scheduling.
- Use `--mixed-forward-min-tokens 0` to apply an explicit fixed cadence at every suffix size;
  `--mixed-forward 4096 --mixed-forward-rounds 1 --mixed-forward-min-tokens 0` reproduces
  the historical throughput-oriented configuration.
- Use `--mixed-forward 2048 --mixed-forward-rounds 1 --mixed-forward-min-tokens 0`
  for more frequent decode progress than the historical W4096/rounds1 configuration,
  or width `1024` for shorter gaps at a larger prefill cost; consult the measured tables.
- Set `--mixed-forward-rounds` to `2` or `3` for intermediate decode progress with faster
  prefill completion than rounds12. Cached-chat rounds2/rounds3 measurements and their prefill-rate, TTFT and
  decode-gap tradeoffs are in `docs/performance.md`,
  “Rounds2/rounds3 effective-prefill comparison (2026-10-18)”. Higher decode-progress
  settings `6` and `9`, including matched decode-only fractions and prefill costs, are in
  “Rounds6/rounds9 decode-share comparison (2026-10-18)” in the same reference. The
  rounds `12` follow-up at one/three/five decode lanes is in
  “Rounds12 decode-share comparison (2026-10-18)”.
  These measurements qualify fixed cadences at the recorded sizes; they do not establish
  an optimal switching threshold. Set `--mixed-forward-min-tokens 0` when reproducing those
  fixed-cadence tables, including their small checkpoint tails.
- Use `--mixed-forward 0` to finish the owner's prefill before resuming decode.

A positive mixed width must be a multiple of 256 and no larger than either
`--prefill-chunk` or 4096. When lowering `--prefill-chunk` below 4096, also set a compatible
`--mixed-forward` width, or `0` for prefill-first execution. A 128-token prefill chunk requires
`--mixed-forward 0`.

For the measured three-decode-lane setup:

```bash
./build/apps/ninfer-serve /path/to/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  --max-concurrency 4 --max-context 16384 --kv-capacity auto --kv-dtype nvfp4 \
  --spec dflash --draft-tokens 5 --adaptive-draft --lm-head-draft \
  --prefill-chunk 4096 --mixed-forward 4096 --mixed-forward-rounds 12 \
  --mixed-forward-min-tokens 4096
```

With p-less disabled, Engine selects sampling defaults from the loaded model and the request's
resolved thinking mode.
Qwen3.8-27B uses temperature `2.0` and presence penalty `0` in both modes
(`2.0/0.95/20/0/0` for temperature/top-p/top-k/min-p/presence penalty in thinking mode,
`2.0/0.80/20/0/0` in non-thinking mode).
Frequency penalty is `0` for all registered presets. Process flags override
registered values, request fields override process flags, and `--greedy` finally forces
temperature `0`. P-less is enabled by default with temperature `1.5` unless explicitly overridden;
it keeps temperature and seed and ignores top-p,
top-k, min-p, and presence/frequency penalties from both process flags and request bodies. Startup
logs a one-time warning. Ignored request fields must still satisfy their normal input ranges before
sampler resolution.
`--no-p-less-sampling` opts into the registered production sampler. Combined with `--greedy`,
p-less remains exact argmax. P-less membership is `p_v ≥ max(L·exp(-2ε/T), 1/M)` with
`ε = 1/16` and `M = 1024`; L is the unperturbed collision probability, and an empty set
falls back to the eligible mode. Under DFlash2, p-less applies at every hop (block verification
over the chain with the recorded draft `q`; DFlash2 drafts are sampled at
the calibrated or pinned `--dflash-p-less-draft-temperature`) and to the bonus. A thinking-cycle exclusion affects only the next token,
not later hops in the same speculative round. There is
no OpenAI or Anthropic schema field for this mode.

Run `./build/apps/ninfer-serve --help` for the exact option contract.

### Experimental expert-helper startup

For Flash-Next or DeepSeek-V4.1-Flash, add `--expert-helper-pci 0000:13:00.0` to the usual server command in an
[opt-in dual-card build](maintainer/code-quality.md#opt-in-dual-card-development-container).
The address must be a complete hexadecimal domain:bus:device.function (device 00–1f, function
0–7); it is normalized to lowercase. Empty/malformed addresses, a different model identity or
an OFF build are rejected. There is no request JSON field or per-request toggle; OpenAI and
Anthropic schemas are unchanged. Omitting the flag keeps expert computation on the CUDA path.
A second address resolves the hot and cold roles. Flash-Next does not enable two-helper
execution; DeepSeek validates the PCIe link classes before creating a device context or uploading
weights and then runs the unqualified pair; see [CLI](cli.md#experimental-flash-next-expert-helper). The server environment needs
`ROCR_VISIBLE_DEVICES=<R9700 ROCm UUID>` and `HIP_VISIBLE_DEVICES=0`: HIP also honors
`CUDA_VISIBLE_DEVICES` as its device filter, which hides the R9700 when it selects the NVIDIA
primary (see [CLI](cli.md#experimental-flash-next-expert-helper)). `--expert-residency adaptive`
and its [tuning options](cli.md#common-options) follow decayed decode/verification traffic;
`static` (the default) keeps the compiled-profile startup placement. DeepSeek exchanges host
records with either GPU's fixed slots, never directly between GPUs, and also supports adaptive
residency on the 5090 alone in the HIP-enabled build. Flash-Next requires a helper for adaptive
residency.

The R9700 computes its routed subset in decode, verification and prefill. Shared experts,
routing, n-gram or Engram state, and drafting stay on the RTX 5090. Upload checksum and startup
nonce validation precede readiness. Missing or unsupported devices and failed initialization
fail startup; failed helper rounds cannot publish output or cache state. There is no fallback.
Startup logs and Engine memory summaries separate helper VRAM from primary memory. Flash-Next
uses 192 MiB of transient record read slots, a prefill mailbox ring (about 81 MiB at 4,096
columns), and pinned decode exchange storage sized to its round capacity, not another host copy
of the expert arena. See [CLI](cli.md#experimental-flash-next-expert-helper) for the memory breakdown.

The helper returns its FP32 partial rounded to BF16. Earlier traffic can change which experts
contribute to that partial (Flash-Next mirrors or adaptive residency with either model), so a
repeated greedy request need not produce identical tokens. Helper-enabled inference, Engine
lifecycle, protocol smoke and performance qualification remain pending for production; CUDA-only
measurements do not qualify this experimental option. Flash-Next's `--expert-route-profile` is output-only;
no runtime placement JSON input is supported.

## Metrics

`GET /metrics` is Prometheus text exposition 0.0.4. `GET /metrics.json` is the same snapshot:
counter totals and histogram `count` / `sum`, not rates. Both stay unauthenticated. Scrape does
not call `cudaMemGetInfo`.

DeepSeek-V4.1-Flash exposes Engram demand from both prefill and decode:
`ninfer_engram_row_lookups_total` counts logical lookups by `outcome` (`ram_hot`, `row_cache`, or
`disk_read`), while `ninfer_engram_disk_read_bytes_total` counts whole pages issued (including
failed reads, but not the startup hot-section load). `ninfer_engram_disk_read_batch_seconds`
records one wall-time sample per parallel batch of missing pages, including dispatch and the wait
for the last page. The last bounds, from 2.5 to 120 seconds, show disk stalls: with expert helpers a
decode round survives one stall of up to about 90 seconds, and about 100 seconds of stalls in
total; more stops the Engine.

`ninfer_engram_decode_gather_seconds` records the combined host service time of the two Engram
store gathers per decode or verification round. It excludes hashing, callback scheduling and H2D
transfers, and some of the measured time can overlap GPU compute: it is not a measurement of the
GPU's exposed stall. With expert helpers, `ninfer_expert_helper_decode_host_join_phase_seconds`
records one host wall-time sample per decode or verification round whose helper-set finish
succeeds. It measures from helper-set finish entry through the last helper's join check, including
CUDA status queries, HIP stream waits, and host coordination. It excludes the subsequent mailbox
finishes (including CUDA stream synchronization) and the final Hot device bind. A HIP stream can still be
waiting on primary GPU work, so this is not isolated helper latency. Do not add this histogram to
the Engram gather histogram to estimate exposed stall. `/metrics.json` includes the corresponding
counters and histogram count/sum summaries.

Windowed KV activity is exposed in `/metrics.json` under `kv_execution`: `window_tokens`,
`growth_blocked_requests`, `suspended_requests`, `window_extensions`, `suspensions`, and `resumes`.
Prometheus uses `ninfer_kv_execution_window_tokens`, `ninfer_kv_growth_blocked_requests`,
`ninfer_kv_suspended_requests`, `ninfer_kv_window_extensions_total`,
`ninfer_kv_live_suspensions_total`, and `ninfer_kv_live_resumes_total`. RAM-off values are zero.

```bash
curl -s http://127.0.0.1:8080/metrics | head
curl -s http://127.0.0.1:8080/metrics.json | jq .scheduler,.gpu_kv,.kv_ram,.speculative,.recovery,.phases
```

```yaml
scrape_configs:
  - job_name: ninfer
    scrape_interval: 2s
    static_configs: [{ targets: ["127.0.0.1:8080"] }]
```

| Question | Signal |
|---|---|
| In flight? | `ninfer_http_in_flight_requests` vs `ninfer_scheduler_running_requests` vs `ninfer_scheduler_waiting_requests` |
| Concurrent decode? | `rate(ninfer_engine_decode_row_rounds_total)/rate(ninfer_engine_decode_rounds_total)` > 1 |
| GPU KV tight? | `ninfer_gpu_kv_pages{pool="main",state="entitled"} / ninfer_gpu_kv_pages{pool="main",state="capacity"}` |
| RAM cache working? | `ninfer_kv_ram_used_bytes` > 0, restores rising, `ninfer_prefix_reuse_requests_total{source="host_ram"}` |
| Disk cache working? | `ninfer_kv_disk_*` and `source="host_disk"`; `ninfer_kv_cache_fallbacks_total` staying flat |
| Prefix hit rate | `rate(ninfer_prefix_cache_hit_tokens_total)/rate(ninfer_prefix_cache_query_tokens_total)` |
| DFlash healthy? | `rate(ninfer_speculative_accepted_tokens_total)/rate(ninfer_speculative_draft_tokens_total)` |
| Why is TTFT high? | phase p95 of `queue`, `copy_hold`, `prefill`, `media_fetch`; one JSONL `request_done` for the joint |
| Disk restore on the critical path? | `copy_hold` p95 and `ninfer_generation_kv_copy_seconds{tier="disk",op="h2d"}` |
| Recovery burning time? | `ninfer_generation_phase_seconds{phase="recovery"}` vs `{phase="decode"}` |

Phase histogram samples need not sum to end-to-end. Recovery re-prefill, copy CUDA time, and
copy-hold wall overlap.

```promql
rate(ninfer_engine_committed_decode_tokens_total[1m])
histogram_quantile(0.95, rate(ninfer_generation_ttft_seconds_bucket[5m]))
histogram_quantile(0.95, rate(ninfer_generation_inter_token_latency_seconds_bucket[5m]))
histogram_quantile(0.95, rate(ninfer_generation_phase_seconds_bucket{phase="queue"}[5m]))
histogram_quantile(0.95, rate(ninfer_generation_phase_seconds_bucket{phase="copy_hold"}[5m]))
rate(ninfer_prefix_cache_hit_tokens_total[5m])
  / rate(ninfer_prefix_cache_query_tokens_total[5m])
rate(ninfer_speculative_accepted_tokens_total[5m])
  / rate(ninfer_speculative_draft_tokens_total[5m])
```

`ninfer_generation_inter_token_latency_seconds` is decode seconds per output token (TPOT).
`ninfer_generation_output_tokens_per_second` is the inverse and matches NInfer's tok/s reports.
`ninfer_recovery_events_total{kind="retry_triggered",cause="tool_loop_escalation"}` counts
escalation triggers; `cause="tool_loop_nudge"` counts polling nudges.
`kind="loop_cut"` and `kind="loop_kept"` count short loops with causes `reasoning_loop`,
`reasoning_loop_closed` and `tool_argument_loop`; their positions are in the recovery log.
`kind="close_hidden"` counts hidden content closes, and `close_released` and `close_dropped` their
outcomes, the latter by cause.
`ninfer_recovery_events_total{kind="cycle_exclusion"}` counts published events. The true exclusion
count is `ninfer_recovery_cycle_exclusions_total`. Exhaustion labels include `retry_budget`,
`output_budget` (the replacement cannot preserve the refunded allowance within its context, or a
reasoning-limit retry or an incomplete nonthinking replacement reaches the
output or context limit), `kv_shortage` (a completion-reserved target cannot fund the retry
without exceeding the pool or the protected head's shadow budget),
`prologue`, and `lane_rebuild`. A tool-free escalation that exhausts its output or context limit
emits `tool_loop_escalation`. The JSONL `recovery` event records the symbolic cause when supplied,
otherwise the raw exhaustion detail.
`ninfer_expert_helper_data_faults_total{card,kind}` counts the rounds in which an expert helper card
(its PCI address) returned damaged partial results: `kind="nonfinite"` for infinities or NaNs,
`kind="out_of_range"` for finite values no correct computation can reach. DeepSeek-V4.1-Flash
validates every partial where the RTX 5090 adds it. The first damaged round stops the engine: every
request in progress fails with `expert_helper_fault` (`server_error`, HTTP 500, or an error event
on a started stream), one stderr line names each card, its first damaged layer, the round sequence
and the counts, `/health` answers 503, and state held only in VRAM or RAM is discarded instead of
saved to the SSD tier. Restart the server to continue; startup uploads and checks every record again.
State still being written to the SSD tier is dropped too. A round that fails for another reason is
examined in the same way, so damaged results in it also prevent saving; its requests then report
that other failure.
This check finds only damage that makes a result infinite, NaN or implausibly large. Most damage
gives wrong but finite results, above all any damage in a VQ4B6 or VQ4B7 record, whose scales are
finite for every stored byte, and nearly any in gate or up weights, whose products are quantized to
8 bits. Only the recheck below finds it, and that runs only with static residency.
The series is present only with expert helpers, and any value above zero deserves an alert.
`kind="resident_record"` counts expert records in a card's memory that no longer match the checksum
their upload verified. The engine rechecks one of the two parts of one record on each card every
250 ms, while idle and between decode rounds (static residency only), about 32 minutes for a whole
pass. A long prefill without decode rounds beside it pauses the rechecks. A part that fails
is read again from memory. If it fails again, the engine stops in the same way. If it matches,
`kind="transient_read"` counts the wrong read and the engine continues; the third one on a card stops
it. `ninfer_expert_helper_rechecked_parts_total{card}` shows the progress.
`ninfer_generation_media_requests_total` counts every generation attempt whose prompt had media,
whatever its result.

Every label value is from a closed set, so series are bounded: unknown API error codes collapse to
`code="other"`, unnamed ones to `code="unnamed"`, and unknown routes, methods, or statuses to
`"other"`. HTTP series appear once their route has served a request. Histogram buckets are sized
for this workload: wall clocks span 1 ms to 20 minutes, inter-token latency 2 ms to 250 ms, token
counts 32 to 262144, decode rate 5 to 1000 tok/s, and prefill rate 250 to 30000 tok/s.

## Structured request log

`--request-log-jsonl FILE` enables the machine-readable measurement log. The server opens `FILE`
in append mode and flushes every event, so successive model or speculative blocks may share one campaign
file. The parent directory must already exist. Failure to open the file aborts startup; the log path
is also rejected if it resolves to the model artifact.

```bash
./build/apps/ninfer-serve models/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  --request-log-jsonl profiles/bench/run/server.requests.jsonl
```

Every line is one `ninfer_serve_request_log` JSON event. `schema_version` applies to each event;
this server writes v26. Appending to an older file mixes versions without rewriting its existing
events. Use a new file if a consumer requires a uniform version. All events carry
`timestamp_unix_ms` and a process-unique `server_instance_id`; request IDs are monotonic only within
that server instance.

| Event | Contents |
|---|---|
| `server_start` | target/weights identity and artifact, resolved Engine, registered thinking/non-thinking sampler defaults plus process overrides, thinking-history defaults, weights/sequence/workspace/request-transient arenas, KV sizing ledger, pinned-host KV RAM capacity/occupancy, CUDA Graph observed/allowance bytes, CUDA/GPU environment, and redacted argv |
| `request_prepare` | parsed request ID/protocol, body size, message/tool counts, and handler parse/context-assembly time; emitted before synchronous preparation begins |
| `request_start` | completed synchronous `timings_seconds.synchronous_prepare`, protocol, resolved sampler and seed (including `p_less`), thinking modes, the requested `reasoning_effort` (`null` when the target's default applies), Responses semantic-change flag, output budget, stream/message/tool shape and `request.client` |
| `request_rejected` | parsed request shape, media-item count, `phase: "prepare"`, and the exact HTTP status/type/code/parameter/message for a synchronous preparation rejection |
| `request_done` | finish reason, prompt/completion/cache/computed-prefill tokens, `longest_kept_prefix_tokens` (below), prefix reuse path, `reuse_source` (`none` / `vram_resident` / `host_ram` / `host_disk`), `context_checkpoint` (`restored_tokens` / `captured_tokens`), this request's phase clocks, `recovery` (including `cycle_exclusions`), complete speculative-decoding counters, `tool_call_count`, and `ignored_qwen_tool_call_names` (empty unless a tools-off completion contained parseable Qwen `<tool_call>` markup). Process KV occupancy and lifetime counters are not on this event |
| `recovery` | one line per published engine recovery event: `request.id`, `kind`, raw `cause` (including exhausted detail), attempts, cycle exclusions, discarded tool calls and reasoning tokens, generated tokens, remaining tokens |
| `tool_grammar` | one line per rejected or truncated DeepSeek tool block: `request.id`, failure cause, tool and parameter, error, byte and excerpt offsets, bounded block excerpt and token window, mask verdict, token source, attempt, outcome and retry disposition |
| `request_error` | the resolved request configuration, error message, and `error.stop_cause` (`error` or `client_disconnect`) |
| `throughput` | interval token deltas and rates, scheduler occupancy including GPU KV pages and absolute `kv_cache_fallbacks`, interval `timings_seconds` for RAM/disk copy and disk `kv_disk_h2d`, and decode-round batch statistics |

Join `request_done.request.response_id` to the top-level OpenAI Chat Completions `id`, the
OpenAI Responses object `id`, or the Anthropic message `id`. This is separate from the server's
numeric `request.request_id`. `request_done.result.finish_reason` retains the Engine finish reason;
`result.stop_cause` is `eos` for a model EOS stop, `content_close` for a sampled DeepSeek
answer-phase think-close stop, `stop_string` for a matched stop string, `length` for an output or
context limit, `cancelled` for an Engine cancellation, or `other` (for example, a caller-selected
non-EOS stop token). `result.tool_call_count` describes the output independently of what stopped
generation. HTTP finish and stop-reason mappings are unchanged, including their tool-call overrides.
A `request_error` includes the response ID only if an ID-bearing stream event was written. These
fields are local telemetry, not additions to either HTTP API.

`result.longest_kept_prefix_tokens` is the longest prefix the prompt shared, at its admission, with
any chat kept in VRAM or RAM, a stored system prompt included, but not with chats that are still
running or are only on disk; `null` where the target does not
measure it (only DeepSeek does) and when the request was never admitted. A value well above
`prefix_cache_hit_tokens` means that the prompt parts from a kept chat between the positions it can
resume from, for example inside an edited last message.

`request_done.timings_seconds` contains `prepare`, `prepare_cpu`, `media_wait`, `media_fetch`,
`queued`, `copy_hold`, `ttft`, `vision`, `prefill`, `decode`, `total`, `recovery_prepare`,
`recovery_prefill`, `kv_ram_save`, `kv_ram_load`, `kv_disk_save`, `kv_disk_load`, `kv_disk_h2d`,
and `http_tail` as full-precision JSON numbers. Those phases need not sum to `total`: recovery
re-prefill, copy CUDA time, and copy-hold wall overlap, and `http_tail` is handler time minus
engine end-to-end. `prepare_cpu` is prepare minus media permit wait and media fetch. `queued` is
pending-FIFO wall and excludes copy-hold. `copy_hold` is wall blocked on victim spill or restore
until prefill starts. `http_tail` is the HTTP handler clock minus engine end-to-end, so it includes
JSON parse and the SSE or JSON body built after the engine result. `kv_ram_save` / `kv_ram_load` are
CUDA event elapsed for that request's RAM-tier FIFO D2H capture and H2D unpack (KV plus GDN images
in the same copy span). They are not admission wait. Live-lane context-checkpoint freeze D2H and a
VRAM-resident restore that unpacks already-pinned lane GDN are not included. Throughput events repeat
those two keys as interval sums. Its `speculative` object contains `backend`, `draft_window`, `rounds`,
`drafted_tokens`, `accepted_tokens`, `fallback_steps`, `accepted_per_position`, `live_draft_tokens`,
`p_less_draft_temperature` (the DFlash2 draft temperature of the request's last p-less chain round,
calibrated or pinned; `0` when it ran none), and `rounds_per_draft`. Rates can be
derived downstream from raw token counts and seconds instead of rounded stderr strings.

With `--request-log-jsonl`, DeepSeek requests that computed prefill report
`prefill_phases_seconds`: host time of
Engram hashing and row gathers (`host_engram`), wall time of `full_forward`, `encoder` and `tail`,
exposed CUDA response-acquire time (`helper_wait`, excluding result DMA), and host wall time from
the end of enqueue through settlement (`helper_settle`). The row gathers run while the GPUs work, so
`host_engram`, like the helper timings, overlaps the forward phases and must not be added to them;
a forward phase includes any time it waited for its rows.

The JSONL file contains no generated response text. The server API key in `argv` is replaced
with `<redacted>`. Client metadata uses the exact HTTP header allowlist below, not authorization,
cookie, or API-key header fields.
Request diagnostics are queued for a background writer; a stalled sink does not delay HTTP
workers. Shutdown drains the queue. A full queue or a logging failure can drop diagnostics, so
measurement readers must reject missing joins. The stderr summaries remain available for operators
but are rounded and are not the aggregation source. Console lines use local
`[YYYY-MM-DD HH:MM:SS.mmm] [level]` timestamps. A tools-off completion whose answer contains
parseable Qwen `<tool_call>` markup also writes a `warning` line naming the ignored functions and
the request's `tools` / `tool_choice` / `tool_history` shape; the same names are in
`request_done.result.ignored_qwen_tool_call_names`. OpenAI Responses, OpenAI Chat, and
Anthropic generation requests receive a request ID when they enter synchronous preparation.
A `request_prepare` event precedes synchronous preparation. Successful preparation produces
`request_start`; a preparation failure produces `request_rejected`
without a matching start. Later generation failures produce `request_error`. Schema/model
validation rejections before preparation and token-count-only calls are not measurement requests
and do not receive request IDs.

The submission line on stderr includes `history_reasoning=12/40(reasoning_content,reasoning_details;conflicts=3;longer_loser=1)`:
the number of assistant messages with nonempty reasoning out of all assistant messages in the
assembled request. For Chat Completions the optional parenthetical lists the distinct fields that
carried text, including ignored sources. The `;conflicts=N` suffix appears only when nonzero and
counts assistant messages with at least one ignored source whose text differs exactly (including
whitespace) from the winner. The `;longer_loser=N` suffix appears only when nonzero and counts
ignored sources, not messages, whose decoded text is both at least 1.25 times as long as the
winner and at least 256 bytes longer, measured in UTF-8 bytes. For `reasoning_details`, only
concatenated `reasoning.text` entries count toward the length. Each affected Chat Completions
request emits one stderr `warning` before preparation, with the request ID and up to the first
8 affected messages (zero-based `messages` indices). For each listed message the warning gives
the winning field and all qualifying longer fields, with their byte lengths. Neither log line
includes reasoning text as part of this diagnostic. Precedence is unchanged.

The same line includes `client=<compact JSON>`, the same object as `request_start.request.client`
for all three generation protocols:

- `headers`: only `User-Agent`, `X-Title`, `HTTP-Referer`, `X-LiteLLM-Call-ID`,
  `X-LiteLLM-Model-Group`, `Anthropic-Version`, and `Anthropic-Beta` (exact, case-insensitive
  names). `HTTP-Referer` records only the scheme, host, and optional port of an unambiguous
  absolute HTTP(S) URL. The decoded value must contain no `@` anywhere, and the host must
  contain only ASCII letters, digits, dots, and hyphens, or be a bracketed IPv6 literal.
  Path, query, and fragment are never logged. Other values are recorded as `"unparsed"`.
  Names are lowercase, values are sorted arrays, and repeated values each count toward the
  limits. With no matching headers the object is `{}`.
- `tool_names`: the first 12 declared names in lexicographic order, or `[]` for no tools. Names
  longer than 48 bytes are displayed as their first 45 bytes followed by `...`.
- `system_instruction`: `null` when the first message has no system/developer text; otherwise
  `prefix` is its first 80 Unicode code points and `hash64` is the 16-digit lowercase FNV-1a-64
  hash of its complete UTF-8 text. Text parts of that message are concatenated without a
  separator. This uses the parsed conversation before server-side system prepending, including
  Responses `instructions` as a leading developer message when present.
- `truncated: true` appears if a header value is shortened to at most 256 bytes before escaping,
  if the 32-header inspection limit or the 2 KiB escaped client-object limit omits values, or
  if building the metadata runs out of memory. The object limits include repeated values and
  preserve room for the tool and instruction excerpts.

Client metadata is escaped as ASCII JSON. The system/developer excerpt is logged in clear text
on both stderr and JSONL. Logged header values, tool names, and the excerpt are self-reported
and can contain private text or secrets. Keep both logs local and private.

By default the server also reports aggregate activity every five seconds. `prefill` counts prompt
suffix tokens actually computed during the interval, excluding prefix-cache hits; `decode` counts
tokens finally committed by decode rounds, excluding the first token produced by prefill. For DFlash this is the accepted committed output, not draft or rejected tokens.
`avg_decode_batch` is decode row-rounds divided by decode rounds during the same interval. The
`running`, `prefilling`, `decode_ready`, and `waiting` fields are the Engine scheduler snapshot at
the end of the interval. Fully idle zero intervals are omitted. The JSONL `throughput` event keeps
the raw token and round deltas as well as derived rates; downstream measurement should prefer those
raw values. Disk `work` identifies active spill preparation/session, restore targets, and idle defragmentation;
`pending` counts queued disk jobs. An active spill session reports `spill_age` in seconds (zero
while preparation has not installed a session). These are background cache activities, independent
of scheduler request occupancy. Active disk work keeps the periodic report visible, including its
transition to idle. `spill_completed` is the sum of full lifetimes of spills completed during the
interval, so it can exceed the interval and does not measure time blocking requests. The JSONL
`timings_seconds.kv_disk_save` and cumulative metric `ninfer_kv_disk_save_seconds_total` have the
same completed-spill lifetime semantics. JSONL scheduler fields and both metrics encodings expose
`spill_active`, `defrag_active`, `storage_bytes`, `restore_active`, `pending_jobs`, and `spill_elapsed_seconds`
(with a `kv_disk_` prefix in JSONL and `ninfer_kv_disk_` in Prometheus).

The preparation line is emitted after JSON/protocol parsing and, for Responses, context assembly;
`parse` measures that handler work. It does not timestamp network arrival or body reception.
The submitted line reports `prepare_sync`, the full `service.prepare` call including synchronous
submission and tool-grammar compilation. JSONL records this as `timings_seconds.synchronous_prepare`;
it is a separate wall clock from `request_done` phase accounting and must not be added to its phases.
Disk snapshots use a nonblocking observer: if the disk index mutex is busy, the most recent snapshot
is retained, so work flags and age may temporarily be stale. A gap with no preparation line can precede
handler processing; these logs alone cannot attribute such a gap to a client or the network.

## Execution behavior

The server owns one resident Engine with a startup-fixed capacity of `1..16` active generation
requests for DeepSeek-V4.1-Flash or `1..12` for Qwen. At each decode boundary, every decode-ready
request is compacted into one batch and
processed by one model traversal and, when graphs are enabled, one exact-batch CUDA Graph replay. A
request joins that batch only after its single-request prefill finishes; when it completes or is
cancelled, the next boundary rebuilds the batch without an empty row.

DeepSeek reserves prompt and output KV to completion from a shared pool of up to 3,000,000
positions, with up to 1,048,576 tokens per request. `--kv-capacity auto` reserves one max context
rounded up to 64-token pages for each lane and rejects totals above 46,875 pages. With a smaller
explicit pool, requests that cannot be funded together wait in the FIFO. Adaptive DSpark uses ordinary
decode for active batches of 4–16 with two expert helpers and of 13–16 otherwise (see [the CLI
reference](cli.md)); fixed K1–5 still uses block verification.
A DSpark round reports the log
probabilities of the tokens it publishes from their verify columns (the model's unmodified
distribution, as in ordinary decode), so a request that asks for `logprobs` keeps speculation on
for its whole batch.
A completed or cancelled DeepSeek request that allows prefix reuse leaves its lane retained at the
exact state of the tokens it appended: its prompt and every published token but the last, or
every published token when a cancellation lands after a round appended the last one. A request
whose prompt extends those tokens by at least one token continues the lane and prefills only the
extension (`cached_tokens` reports the reused length, `reuse_source` is `vram_resident`,
`prefix_reuse_path` is `append_frontier`). The lane also keeps a turn checkpoint at the end of its
last prompt's last message, before the generation header, so a prompt that shares only the previous
prompt's messages resumes there (`restore_turn_checkpoint`) and prefills the rest: a client that
drops a cancelled reply and sends another message, a thinking turn whose reasoning the template
drops from history, a client that does not replay reasoning, a reply re-rendered with different
tokens, or a regenerated reply. Two user messages in a row, or tool results and a user message,
render as one turn with a blank line between them, which joins the punctuation or whitespace that
ends the first message in one token; the checkpoint therefore lies before that punctuation, and a
regenerated reply prefills about three tokens. For a token prompt the checkpoint lies before the
last token. Every prompt that starts before its checkpoint position runs one more short forward for
the tokens behind it, about 20 ms. Any other prompt runs cold, or from its system-prompt entry: one
that edits the last message shares no checkpoint, nor does one that changes the thinking mode or
effort of a chat, which changes the system prefix. `cache_write: false`
forks the retained lane into another lane and leaves it unchanged, and the branch keeps no turn
checkpoint of its own; where no fork can ever fit (a
one-lane server, or an explicit pool smaller than the source plus the fork), such a turn runs cold
and may release the retained lane. Admission releases retained lanes, disposable branches first,
then least recently used, when it needs their lane or pages.

DeepSeek's RAM tier is opt-in: `--kv-ram-capacity N` (8192 MiB recommended, at most 16384) stores
a cache-writing retained lane in pinned host RAM before admission releases it, as its pages, its
tokens and two continuation images of 5.8 MB (5.4 MB without DSpark: the lane's slot and DSpark
rings with its Engram history, at the frontier and at the turn checkpoint). A later prompt that
extends either by at least one token restores the stored state into an empty lane (`reuse_source`
`host_ram`). The frontier image also carries DSpark hazard evidence. A same-sampling-law append
inherits one quarter of that evidence whether restored from VRAM, RAM or SSD. Checkpoint and
system-prefix reuse inherit none, and draft-temperature calibration resets on every request.
Future arm choices also depend on the live Engine's timing model. A full RAM tier evicts its oldest unclaimed entry, after writing it to
the SSD tier when there is one. `--kv-disk-capacity` with `--kv-disk-location` adds that SSD tier
behind RAM (`host_disk`), keyed by the artifact's tensor content (hashed at every start with the
tier, which reads the whole artifact), the page geometry, the continuation layout, full versus
replay prefill and the Engram tier's content identity. All DeepSeek SSD directories from before
continuation layout 2 are incompatible, even with `--spec none` or fixed K. Use a separate new
`--kv-disk-location` and keep the old directory intact for rollback. Entries are written
behind while the Engine is idle or RAM needs room, and the rest at shutdown. Execution windows stay off.
Disposable lanes are not stored. DeepSeek has no idle eviction (`--kv-idle-timeout` is rejected),
live suspension or context-checkpoint ladder. With helpers, retained and restored state is still
owned by the primary. Changing expert placement, including via flex mirrors, can change the
rounding of future forwards; a cache hit restores the stored state, not the placement that produced it.

With `--kv-ram-system-prompts N` beside the RAM tier, DeepSeek also keeps up to N RAM-only
system-prompt entries. A chat that opens with a system turn and a user turn has a system prefix:
BOS, the system turn with its reasoning effort line, declared tools and response format, up to
the first user token. Its prefill step always ends there (an extra step boundary, so the steps
after it are those of a restored request; a generation-recovery retry's spliced prompt carries no
system prefix and does not split), and when no entry holds that prefix the
request stores the lane's state at the split (its pages and one continuation image of 5.8 MB, no
page copy on the GPU) unless it is disposable, disables prefix reuse or resumed a shorter reused
prefix. A later conversation
that shares only the system turn and tools (a new agent or subagent session) restores the entry
into an empty lane (`reuse_source` `host_ram`, `system_prompt_cache_hit_tokens` the prefix
length) and prefills only its own turns, exactly as its cold prefill would. Entries are
restored without being consumed, are never written to the SSD tier and are evicted
least-recently restored first, only by another system prefix or past N; ordinary entries never
evict them. A longer retained lane or RAM entry of the same conversation wins over the system
entry.

A DeepSeek prompt advances one super-chunk of `--prefill-step` tokens (default 16,384) per prefill
step. With shared pacing
(`--mixed-forward`, on by default), decode-ready requests run `--mixed-forward-rounds` rounds
between the steps of a prompt whose remainder is at least `--mixed-forward-min-tokens`; a remainder
below it follows the step before it at once, so a pause can cover a step and almost that many tokens
more. By default the first step of a prompt runs as soon as
the request has its lane; with a smaller `--prefill-step` it waits for the same rounds, so prompts
that arrive one after another no longer hold up the running replies. A
short text prompt (below that threshold, no media) may start on a spare lane whose pages fit
without releasing a retained lane, between two steps of a long one; the long prompt keeps its
lane and state and must advance a step before the next interruption. A request that continued a
retained lane or a RAM/SSD entry and is cancelled during its prefill returns that lane to
retention at the state it resumed (its frontier, or its turn checkpoint), so the next turn reuses
it. A continuation at the frontier makes that state the lane's turn checkpoint when it starts, so
after a revert, until the lane's next completed prompt, a request that shares only the tokens
before the previous prompt's reply (a regenerated reply, or another message in its place) cannot
resume on that lane.

With opt-in `--prefill-mode replay`, DeepSeek's trained-for 8B-active prefill uses decoder bounded
replay ([CLI](cli.md#deepseek-v41-flash-bounded-replay-prefill)). Prefill steps, interruption points
and admission are unchanged, except that an append whose last super-chunk would hold fewer than 128
tokens ends its previous super-chunk early. The system-prefix frontier ends one append: the prefix
completes its own replay there, so a stored system entry holds the same state as the cold prefill
that later continues past it. The turn checkpoint's position ends an append in the same way, and the
few tokens behind it run the full forward. Retained lanes, turn checkpoints and RAM/SSD entries hold the replayed
state, and a continuation of at least 128 tokens replays its own tail while a shorter one runs the
full forward over the held decoder state; a cancelled continuation returns its lane to the state it
resumed, as in full mode.

qwen3.8-flash-next runs the same scheduler with its own Program: an ordinary decode round replays
one graph; DFlash2 uses two graphs around the host n-gram gather, over all decode-ready lanes
(`1..12`). A prompt advances one 16,384-token super-chunk per
prefill step (other requests decode `--mixed-forward-rounds` rounds between steps when the
remaining prompt is at least `--mixed-forward-min-tokens`, and a short prompt may start on a spare
lane between two steps of a long one), and admission reserves each request's prompt plus output
bound in the shared QSA pool (`--kv-capacity`) with RAM off. RAM on uses funded output windows
of at most 8192 tokens and secured live suspension under actual KV pressure; a request without
feasible resources waits in the FIFO.
Completed lanes retain QSA, exact GDN/PLE continuation, n-gram history and committed tokens.
A matching current prefix or complete saved rewrite/occupy checkpoint reuses that frontier;
`cached_tokens` reports its exact length and `reuse_source` is `vram_resident`, `host_ram` or
`host_disk`. Arbitrary common
prefixes without a complete checkpoint miss. The final sampled output token has not entered the
model state and is not counted as reused. `cache_write: false` forks independent allocations,
preserves its source and suppresses checkpoint captures; disposable idle state is evicted first.
The shared RAM tier and inclusive SSD tier preserve complete QSA/GDN/PLE/tail-logit images,
including saved rewrite/occupy boundaries. System-prefix anchors remain RAM-only. An ordinary
source may migrate to RAM to make a disposable destination feasible; the branch itself does
not persist. A complete DFlash2 companion enables chain-only adaptive drafting with a K3 ceiling (K5
with the expert helper), with the full shared FP8 head. Fixed K in 0..7 is selected with `--spec dflash --draft-tokens K`;
`--adaptive-draft` uses that value as the ceiling. The measured per-batch-size table of the running
placement chooses only its measured arms (K1..K3 on the primary alone, up to K5 with the helper),
with request-local acceptance step-down
([CLI](cli.md#speculative-decoding)). Its cyclic KV, pending features and calibration accompany retained,
RAM and SSD continuations; live resume preserves request counters and sampling history. K0 still
maintains this context and defers publication. `--lm-head-draft`, `--dflash-verify-width` and context
checkpoints are unsupported. Tools, constraints, reasoning budgets, logprobs and cancellation
behave as below.

`--max-pending-requests` bounds the requests waiting behind the active set. The total generation
request lifetime capacity is `max_concurrency + max_pending_requests`, including requests still in
CPU/media preparation and completed model results whose response has not yet been released. A full
capacity returns HTTP 429 with code `server_overloaded`. The absolute
`--pending-timeout-ms` deadline starts before preparation, covers media acquisition and Engine FIFO
waiting, and returns HTTP 503 with code `request_queue_timeout` if admission does not occur in time.
There is no admission ETA or unbounded overflow queue. The HTTP layer keeps 32 workers beyond
this capacity, so up to 32 further connections (`/health`, `/metrics`, 429 rejections and idle
keep-alive connections) stay served while it is full.

Input memory is bounded by the outstanding-request count and the per-request
`--max-request-mib` limit. Media requests additionally share one preparation permit, so a waiting
media request retains the same cancellation and timeout deadline. Model output is bounded by the
same finite request count and each request's effective output-token limit; output callbacks and
network serialization run outside the GPU executor and do not delay formation of the next batch.

`--max-context` and the resolved `--kv-capacity` are independent limits. The former is each
sequence's logical ceiling; the latter sizes the shared Main Text KV pool used by all active
requests and retained prefixes. Both are represented with 64-token pages internally, while a
sequence can never cross the exact `--max-context` frontier. `--kv-capacity N` requests an explicit
capacity. On qwen3.8-27b, `--kv-capacity auto` chooses the largest legal capacity that fits the
memory remaining after weights are loaded, leaving `--kv-capacity-headroom` MiB free (default 32;
raise it when a desktop or another process shares the GPU). Automatic sizing is the default when the option is
omitted. The 32 MiB default margin targets a dedicated headless GPU; desktop-display and
concurrent-load configurations have not been qualified. The shared pool is fixed at startup
and is not divided evenly among request lanes.

With RAM capacity enabled, the Engine funds the complete prompt plus output windows of at most
8192 tokens. Eight chats with 32K output limits initially reserve at most 64K output tokens plus
prompt and speculative headroom. Each chat retains its full output limit. Windows grow as needed;
only actual KV/backing pressure can block growth or suspend a settled continuation to secured RAM.
Resume preserves output and sampling state without replay or prefill. Live images cannot be evicted
or spilled to disk. A joint completion guarantee or image credit funds every admitted identity;
finite RAM can still limit concurrency. RAM off retains full-lifetime GPU reservation.

`--kv-idle-timeout SECONDS` requires Flash-Next and a RAM tier for any explicit nonzero value.
Expiry runs only while the extents the expert cache can hold (lendable: held by the cache or
fully free) are fewer than its flex demand plus `--kv-idle-headroom` rounded up to extents
(default 200000 tokens; an explicit value requires an enabled timeout). Lanes held back stay
retained and are rechecked at every boundary, and one expiry captures at a time.
Its timer starts at request settlement, is cancelled by lane reuse or a disposable fork, and
restarts when the lane becomes idle again. The most recently idle retained lane is exempt.
Deadline wake-ups work without ingress and never interrupt a GPU unit. Complete-original RAM
migration preserves exact prefix restoration. Capture and release are separate boundaries:
continuation/page D2H stays off the compute stream, and the retained original closes only after
its copy completes. Failed/deferred capture keeps the original and retries a full timeout later;
preservation alone never changes idle recency. Lowest-free allocation and background refill of returned
flex extents reclaim expert capacity without moving live KV or changing decode results. Refill
issuance requires zero local demand misses in the latest decode/verification round and no prefill;
completed copies can still publish when issuance is gated.

`--kv-ram-capacity` is a separate pinned-host budget in MiB for completed prefix bundles and
secured live continuations; it does not change GPU pool sizing. One long DFlash chat with five
context-checkpoint heads is about 6 GiB in that FIFO; `off` still keeps same-lane GDN rollback on
the live pinned log, but other-lane restore after eviction needs the FIFO.
`--kv-disk-capacity` is a third-tier SSD pack-file budget in MiB. It requires
`--kv-ram-capacity > 0` and `--kv-disk-location`. Disk is inclusive of VRAM/RAM hits; equal reuse
length prefers VRAM, then RAM, then disk. `--kv-disk-compress` is not part of the directory
fingerprint and affects new GDN/hidden/cyclic writes only.
The existing `--kv-disk-capacity N` bounds pack-file bytes, including reusable free slots and
writes in progress. Eviction retires extents durably and reuses their space without copying live
KV payloads. Fully free segments are truncated. When the Engine has no active or pending
requests, bounded idle defragmentation can move records from sparse packs into existing holes
and trim free tails. Copy chunks are at most 1 MiB, paced at least 16 ms apart; request work
interrupts further copying. Both copies count against the same pack-file limit.
`ninfer_kv_disk_defrag_active` and throughput `work=defrag` expose this maintenance. Small index, entry, and filesystem metadata
adds overhead outside the pack-file bound; metadata-only journal checkpoints keep the index
bounded. The `ninfer_kv_disk_storage_bytes` gauge and throughput `storage=` value report pack
storage, while `kv-disk=` continues to report live unique-object occupancy.
Runtime cache capacity or optional capture-allocation failures skip the capture and do not reject
generation. Optional cache-lookup allocation failure leaves normal cold admission available.
If a disk cache read or optional RAM/disk restore metadata or CUDA-event allocation fails before
prefill, the Engine drains the partial restore,
excludes that entry from reuse, and recomputes the prompt from an empty KV image. The same request
returns through normal capacity admission; its original queue deadline does not expire this
already-admitted recovery. This cache fallback does not produce `service_unavailable`.
Disk format v8 fingerprints canonical logical KV pages rather than GPU pool capacity or request
lane count, so one location can reopen across `--vision` on/off, concurrency, and automatic
resident-capacity changes when the per-lane state geometry remains compatible. The fingerprint
binds model/weights identity and a SHA-256 digest of the target-selected tensors and projection
rows that produce retained Text/Vision and active speculative state. Names, shapes, numeric
formats, storage layouts, selected ranges, and their encoded bytes determine the digest. File
paths, device/inode numbers, timestamps, object order/offsets, padding between objects, and
frontend resource bytes are excluded. Identical tensors remain compatible after copying, repacking,
or rebooting. Hashing reads the selected tensor bytes once at startup only when disk caching is
enabled. Artifacts must remain immutable while an Engine is using them. KV dtype, speculative
backend, page/state schema, and attention settings (`--sage`, `--keep-frac`, `--xattn-tau`, and the
active C++ `xattn_min_len` option) also define compatibility. Token IDs, positions, and media
identity are checked per entry; sampling defaults and chat rendering are not directory
compatibility boundaries. Flash-Next's `--expert-prefill-activation` applies only to newly
computed tokens and is not part of the disk fingerprint. After switching profiles (including an
upgrade to the A8 default), SSD prefix reuse can restore state computed under the previous profile.
Use separate cache directories to keep the profiles' retained states apart. Pre-v8 locations fail
startup: select a new directory and retain the old one until its contents are no longer needed.
On stop, orderly shutdown copies active chats into the host cache, saves cache entries that are not
yet on SSD, and finishes outstanding disk writes. The progress renderer prints `kv-disk`
`copy active chats` / `save cache entries` / `finish disk writes` counts while shutdown runs.

Automatic sizing evaluates the complete target runtime layout for the chosen concurrency, KV
dtype, speculative backend, draft window, Vision setting, workspace, and CUDA Graph allowance. It
uses a direct page-capacity calculation rather than allocation probing. Startup reports the policy,
resolved capacity, runtime reservation, free memory after weights, automatic headroom, planned
slack, actual free memory after complete startup, observed Graph memory, for Qwen3.8-Flash-Next
the expert cache's own slots and the KV-pool bytes it may hold while they are unreserved
(`expert-cache=<own>+kv-lendable=<lendable>`), the pinned
checkpoint-image slab (`ckpt-pin=`) and its context-checkpoint head count (`ckpt-heads=`), and
pinned-host KV RAM (`kv-ram=`) and disk (`kv-disk=`) occupancy, sizes in MiB. When `--kv-ram-capacity` is enabled, a post-warmup line reprints occupancy,
periodic throughput lines print live host-resident `kv-ram=` used bytes plus `n=` / `restores=` /
`evicts=` / `drops=` / `save=` / `load=`, plus GPU page entitlement and cache-fallback totals when
they are non-zero. Each `[req] done` line includes `reuse_source=` and this request's copy
milliseconds when they are non-zero. It does not print process occupancy. When
`--kv-disk-capacity` is enabled, throughput lines also print `kv-disk=` occupancy and counters. `n=` counts indexed reusable prefixes, excluding consumed entries and private live images.
`kv-ram=` includes live-image credits and transfer-held images as allocator occupancy. RAM `save=` / `load=` are CUDA D2H/H2D elapsed for
that request's admission or the throughput interval; the copies of a capture rolled back by a
deferred or failed admission count only toward lifetime and interval totals. Disk `save=` is spill-session wall harvested onto the
request; disk `load=` is the host wall from the first live SSD read of that restore until the last
page or state object has arrived in the pinned host window. Disk `h2d=` is the host wall from that
last host arrival until the restore's page and state H2D complete (extra copy time after SSD is
idle, not the overlapping first-to-last copy span). `restores=` / `evicts=` / `drops=` are lifetime counters
on both human lines; lifetime capture counts stay in JSONL. A non-zero disk `drops=` is followed by its
causes, for example `(spill_no_capacity:1)`, also recorded as `scheduler.kv_disk_drop_reasons` in
`throughput` JSONL.
Exact RAM byte occupancy remains in `server_start` and `throughput` JSONL; set
`NINFER_KV_RAM_LOG_BYTES=1` to print those byte values on the human lines. A new capture may still
reap or evict while logged `kv-ram=` looks low. An explicit capacity is never silently reduced, and
neither policy permits request-time pool growth.

Admission reserves the full prompt-plus-effective-output page entitlement, so an admitted request
can finish within its declared bound. A later request waits in FIFO order when the remaining shared
pages cannot satisfy its complete entitlement; the Engine never admits it and later truncates an
older request to recover capacity. Startup rejects a KV pool smaller than one sequence, too small to
provide one page per configured lane, or larger than all configured lanes could use.

Compatible resident prefixes are reused for both text and multimodal histories unless the server is
started with `--no-prefix-reuse`, which also disables prefill context-checkpoint capture and the
turn-rollback pin. The automatic ladder is off unless `--context-checkpoints on|a,b,c` enables it.
Turn (rewrite) checkpoints do not depend on the ladder; occupy-append rollback and exact-hit
`ninfer.capture_context_checkpoint` still pin when DFlash and prefix reuse are on. A multimodal hit requires matching token types, three-axis MRoPE
positions, encoded-media digest, grid, and consumer spans; changing an earlier image or video
therefore resets the prefix instead of reusing placeholder-token KV. Media wholly inside a matched
prefix skips Vision execution, while new suffix media is encoded normally. The completion log
reports the reused token count as `cache=`. When a prefill context-checkpoint head is restored or
this request freezes one, the same line also carries `context_ckpt=restored:F` and/or
`captured:F`, the absolute head frontiers.

The shared family runtime distinguishes `full_reset`, `append_frontier`,
`restore_turn_checkpoint`, `restore_response_checkpoint`, `restore_context_checkpoint`, and
`restore_turn_rollback`. Both
rewrite checkpoint kinds include the
recurrent, hidden, and selected speculative-backend continuation state required to recompute a
rewritten suffix; matching KV tokens alone never authorize a partial hit. Their recurrent and DFlash
local state live in one lane-owned pinned host image per lane (outside `--kv-ram-capacity`), so they
do not reduce GPU KV capacity. DFlash prefill may also
freeze current GDN at committed chunk ends that have reached a context mark when the ladder is enabled
(`--context-checkpoints on` for 24576, 36864, 53248, 77824, 102400, 151552, or `a,b,c`); a later prompt that matches that prefix restores GDN into current and hidden into
`tail_hidden` as `restore_context_checkpoint`. DFlash2 also restores that lane's cyclic local K/V
and `dflash_context_frontier`. GDN staging slot `C` is the Engine-wide GDN image for that
freeze and for the turn-rollback pin: on `append_frontier` occupy with `E>0` and a
real suffix (`prompt_tokens > E`), current GDN and `tail_hidden` are copied to that slot before suffix
prefill so a later edit of the last user turn can restore that completed `E` as
`restore_turn_rollback`. The same slot is written on an exact-hit / decode-only request
(`prompt_tokens == E`) when `ninfer.capture_context_checkpoint` is true, unless a context-checkpoint
head already sits at that `E` (skip, `captured_tokens = 0`; the rollback slot stays empty until a
later `true` at a new `E`). A later exact-hit `true` replaces the one rollback pin and leaves
ladder heads. Ladder freeze borrows that slot and reloads the rollback image afterward.
Same last user regenerate still hits rewrite (`TurnClosure` is longer than rollback `E`). With stable
`preserve_thinking=true`, the auxiliary checkpoint rolls to the prompt frontier after the current
response's complete deterministic generation prologue. For thinking generation this includes
`<think>\n`; for non-thinking generation it includes the complete empty thinking block. Capturing
that frontier does not split a tiny trailing prologue into a separate prefill unit, and a normalized
response which no longer matches the raw generated tokens replays only that response and its
suffix. A closed turn with empty reasoning re-renders differently right after the assistant opener,
so a thinking request whose latest assistant turn carries no reasoning (the client drops it) places
the checkpoint at the generation opener instead, before `<think>\n`. That costs one short extra
prefill unit, and its next turn replays the prologue, the response and the suffix rather than
recomputing the whole prompt. A first turn keeps the prompt frontier, so a client that drops
reasoning misses once, on its second turn. A client that echoes reasoning still reuses at least the
previous prompt. Two shapes still miss on every turn: thinking off with `preserve_thinking=true` on
the Qwen3.8 template (its history omits the empty generation wrapper), and a client that keeps
reasoning inside a tool loop but strips it at the next user turn (the prompt diverges at the loop's
first assistant turn). Stable `false` keeps the first assistant opener in the open turn so a newly closed turn can
be recomputed without its reasoning. When such a turn stops (stop token or string) without a tool call
and its checkpoint is its own generation opener, the host RAM and disk tiers store it cut at that
checkpoint: one state set and no reply KV per entry, and the next turn reuses it as
`append_frontier` with the same reuse length. Switching that conversation to `preserve_thinking=true`,
or continuing that reply as an assistant prefill, then re-prefills the reply.

`preserve_thinking` selects where the next checkpoint should live; it is not a cache-compatibility
bit. An exact current frontier or matching complete checkpoint remains reusable across a mode
change. If the newly desired boundary is already behind the selected reuse frontier and no snapshot
exists there, the Engine keeps the valid hit and defers installing that new checkpoint rather than
forcing an eager full reset. A later request that diverges before every retained checkpoint then
resets normally. The JSONL completion record exposes the checkpoint actually restored as
`prefix_reuse_path`, the reused length as `prefix_cache_hit_tokens`, and this request's
absolute staged-checkpoint head frontiers as `context_checkpoint.restored_tokens` /
`captured_tokens`. Changing reasoning effort
changes rendered tokens and therefore does not reuse
a prefix whose effort instruction differs.

An appended mid-conversation system message is an ordinary prompt suffix, so an unchanged prior
history remains eligible for `append_frontier`. If the client modifies, removes, or moves a
historical system message, the token prefix genuinely differs and a miss/reset is correct.

Speculative decoding is an engine option and does not change protocol output shapes, stop behavior,
or usage accounting. If a stop truncates a multi-token DFlash round, the Engine commits the
exact accepted target prefix so a following compatible turn can still reuse it. Output-limit and
context-capacity finishes map to `length`/ `max_tokens`; ordinary model or string stops map to
`stop`/ `end_turn`.

Function tools are rendered into the model prompt and generated calls are parsed into protocol
responses. NInfer does not execute tools. Response schemas constrain decoded answer content;
tool schemas use the separately documented tool-call constraint policy.

Prompt-token usage includes chat-template and expanded media tokens. Generated-token usage comes
from accepted output token IDs, including a stop token whose decoded text may be withheld.
