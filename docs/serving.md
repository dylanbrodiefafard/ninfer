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
`--spec none|dflash|mtp` and `--draft-tokens`. Omitting `--spec` inspects the artifact directory:
a supported Qwen3.8-27B NVFP4 file containing DFlash2 selects seven draft tokens, adaptive drafting
and the optimized proposal head. A Flash-Next companion selects adaptive drafting with a K3
ceiling, or with `--expert-helper-pci`, K7 at compact C1–C2 and K5 at C3–C12,
and the full shared head. A Qwen4-35B-A3B companion selects adaptive DFlash2 through K7 with the
full shared head, and a mistral5-nano artifact selects its MTP head, adaptive with a K3 ceiling;
on both the chain controller picks one width per batch ([CLI](cli.md#speculative-decoding)). A base file stays non-speculative. `--spec none`
disables speculation explicitly. `--spec mtp` is accepted only by mistral5-nano; MTP execution is
disabled for the Qwen targets.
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
| `GET /health` | inference availability: HTTP 200 when available, HTTP 503 after worker failure or during shutdown. After a failure it can neither report nor unwind from, the server exits with status 70 instead (see [expert-helper startup](#experimental-expert-helper-startup)) |
| `GET /metrics` | Prometheus text exposition 0.0.4 |
| `GET /metrics.json` | the same snapshot as JSON |
| `POST /internal/prefill-chunk` | opt-in administration of the effective Mistral 5 Nano prefill chunk |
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
- `max_completion_tokens` and the legacy `max_tokens` spelling;
- `temperature`, `top_p`, `top_k`, presence/frequency penalties, and a nonnegative `seed`
  (top-p/top-k/penalties are ignored by default p-less; `--no-p-less-sampling` opts out);
- one stop string or an array of stop strings;
- `logprobs` and `top_logprobs` (0 to 20, which requires `logprobs: true`); see
  [Token log probabilities](#token-log-probabilities);
- non-streaming responses and server-sent event streams;
- `stream_options.include_usage`;
- function tools, tool choices (`auto`, `none`, `required` and named functions; see
  [Forced tool choice](#forced-tool-choice)), assistant tool-call history, and tool-result messages.
  Engine-owned constrained generation produces `tool_calls` only when the request includes
  current tool declarations and `tool_choice` is not `none`. Tool history alone does not
  authorize a new function. Markup on a
  tools-off request stays in `content` and ninfer-serve logs a warning.
  `parallel_tool_calls: false` is rejected (see the same section).
- the top-level `reasoning_effort` field;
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
underscores, or hyphens. `strict` accepts boolean or null (absent and null mean false). Qwen
formats enforce every admitted schema assertion regardless of this flag. The Mistral v15 format
(mistral5-nano) follows mistral-common: it always carries the schema in its `[MODEL_SETTINGS]`
block, enforces it only with `strict: true`, and otherwise, as for `json_object`, enforces a JSON
object or array.

`--default-json-schema-strict` changes what an omitted `strict` means for the Mistral v15 format, for clients that rely on
the exact schema but cannot send the field. It is off by default:

- A `json_schema` format of Chat Completions or Responses whose `strict` is absent or null is enforced as with
  `strict: true`. An explicit `false` stays false. `json_object` and tool schemas are unaffected.
- The prompt stays the same, because the settings block carries the schema either way.
- The schema must then lie in the supported subset below. A schema with another assertion, such as `format`, `pattern`, or
  `oneOf`, returns HTTP 400 `invalid_output_constraint`, although it would be accepted without the option.
- `request_start` records `json_schema_strict_defaulted: true` for such a request, and `server_start` records
  `default_json_schema_strict`. A Response echoes the format as the client sent it.

Startup fails for a model that always enforces the schema, where the option would change nothing. With
[`--thinking-off-budget`](#disabled-thinking-on-a-model-that-always-thinks), the hidden reasoning comes before the
constrained answer and does not count against the request's output limit.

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

Constraints apply to content after the reasoning close; thinking remains free text. With the
Mistral v15 format, thinking is optional under a constraint: the answer may open with one
`[THINK]…[/THINK]` block holding at least one text token, then up to eight whitespace characters
before the JSON value; the published content keeps that whitespace. Include
instructions for the desired response in the prompt: the schema is not injected into messages
(the Mistral v15 settings block aside).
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
complete. After a reasoning close, up to two line feeds may appear as framing and are preserved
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

The request `model` is informational: NInfer runs one resident model, so it serves that model
regardless of the identifier and echoes the requested value back (llama.cpp-compatible). The
advertised alias is the artifact `identity.model_id` by default, or the explicit `--model-id`
override. Reasoning is returned separately as `reasoning_content`; answer
text remains in `content`.

Chat output allows one structural reasoning close. Requests with thinking disabled already start
in the content phase and cannot generate the dedicated closing token as prose. Plain requests
exclude that token through sampling; a speculative round commits through the reasoning close before
resampling its continuation. Tool grammars reject closing-think markup in free prose, including
byte-split forms, while preserving literal tags inside schema-constrained arguments. Response JSON
constraints and raw completion output retain their literal contents. This is a framing guard, not
text replacement: ordinary-token literal examples are retained in unconstrained text.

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

At startup, NInfer resolves prompt capabilities from the exact frontend resource embedded in the
loaded artifact: `frontend/chat_template.jinja`, or `frontend/tekken.json` for the Mistral v15
format of mistral5-nano. It does not infer them from the request's `model` field, the artifact
identity, or a target profile. The Qwen3.8 effort template exposes `low`, `medium`, and `xhigh`
(default `xhigh`), the Qwen4 template `low`, `high`, and `xhigh` (default `high`), and the Mistral
v15 format `low`, `high`, and `max` (default `high`); omitting effort uses the default. An
explicit effort not exposed by the loaded template returns HTTP 400 with code
`reasoning_effort_not_supported` before prompt preparation.

For Chat Completions, `reasoning_effort: "none"` disables thinking; the Mistral v15 format cannot
disable it and rejects `none` with `reasoning_effort_not_supported`. `low`, `medium`, `high`,
`xhigh`, and `max` select the corresponding template effort when available; `minimal` is parsed
but no registered template exposes it.
`enable_thinking` controls the same new-turn thinking switch; a contradictory combination with
`reasoning_effort` returns `conflicting_template_option`.

The Mistral v15 format (mistral5-nano) accepts function tools (see the Mistral notes under
function tools below) and the JSON `response_format` modes (see constrained output above); a
`structured_outputs` grammar returns `invalid_output_constraint`. Its loop recovery cuts a loop and
continues the same attempt instead of retrying it (see loop cuts under function tools below).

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

### Forced tool choice

`tool_choice: "required"` (Chat Completions and Responses), Anthropic `{"type": "any"}`, and a
named choice (`{"type": "function", "function": {"name": ...}}` in Chat Completions,
`{"type": "function", "name": ...}` in Responses, `{"type": "tool", "name": ...}` in Anthropic)
constrain the answer to tool calls. The prompt still declares every tool, as under `auto`, so the
choice changes neither the prompt nor the KV prefix it reuses: only the output grammar narrows,
and a named choice admits calls to that function alone. Reasoning stays unconstrained. In the
Qwen formats the answer after the reasoning close is one or more `<tool_call>` blocks and nothing
else, with up to two whitespace characters before each call and up to four after the last; in
the Mistral v15 format it is mistral-common's `think? content? fcall+`, optional text followed by
one or more calls. End of turn is admitted only after a complete call, and a reasoning close
forced by `thinking_token_budget` leads straight into the answer's calls. A forced call cut off by
the output limit, cancellation or a caller stop publishes no call, as an interrupted call under
`auto` does. As with every tool request, a JSON response format is rejected.

Calls are generated one or more per turn. A request that limits a turn to one call
(`parallel_tool_calls: false` in Chat Completions and Responses, or Anthropic
`tool_choice.disable_parallel_tool_use: true`) returns HTTP 400 with
`code: parallel_tool_calls_not_supported` rather than being ignored; `parallel_tool_calls: true`,
`disable_parallel_tool_use: false`, and an omitted field are accepted.

### Token log probabilities

`logprobs: true` adds `choices[0].logprobs` to the response, and `top_logprobs: N` adds the `N`
most likely alternatives at each position:

```json
{"content": [{"token": "42", "logprob": -0.0021, "bytes": [52, 50],
              "top_logprobs": [{"token": "42", "logprob": -0.0021, "bytes": [52, 50]},
                               {"token": "41", "logprob": -6.83, "bytes": [52, 49]}]}],
 "refusal": null}
```

- **Distribution.** Each value is the log-softmax of the target model's logits at temperature 1
  over the whole vocabulary, at the position that produced the token. Sampling temperature,
  p-less truncation, penalties, and tool-grammar masks do not participate, so the values are
  comparable across requests and a token the sampler was steered to can have a low logprob.
  Speculative decoding does not change them: every emitted token is scored by the target model's
  verification of that position, never by the draft. Ranked alternatives are ordered by logit,
  lower token id first among equal logits.
- **Which tokens.** `content` lists the tokens of the answer text. Reasoning tokens, reasoning
  markers, tool-call markup of a tool-enabled request, and stop tokens are not listed.
- **Token alignment.** Entries follow tokens, not released text. In a stream each content chunk
  carries the tokens committed with it; a chunk may carry tokens with `content: ""` while their
  text is held for a stop-string or UTF-8 boundary, and text released later arrives with an empty
  list. A token trimmed from `content` by a stop string keeps its entry.
- **`token` and `bytes`.** `bytes` is the token's exact byte string. `token` is the same bytes as
  UTF-8 with each ill-formed sequence replaced by U+FFFD, because one token can hold part of a
  multi-byte character.

A request that asks for logprobs adds one scoring pass per decode round (about 0.15 ms on an RTX
5090), shared by the requests batched in that round. Requests that do not ask pay nothing
measurable.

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
| `max_output_tokens` | integer at least `16`; default is `--default-max-tokens` |
| `stream` | boolean; `true` selects Responses SSE rather than a JSON body |
| `store` | boolean, default `true`; controls local retrieval and continuation state |
| `temperature` | finite number in `[0,2]` |
| `top_p` | finite number in `[0,1]` |
| `metadata` | at most 16 string pairs; keys at most 64 characters and values at most 512 |
| `reasoning.effort` | `none` disables thinking; `low`, `medium`, `high`, `xhigh`, or `max` selects an effort exposed by the loaded chat template; an effort the template does not expose, and `minimal`, return `reasoning_effort_not_supported` |
| `chat_template_kwargs.preserve_thinking` | optional boolean controlling whether closed-turn reasoning remains in reconstructed prompts |
| `preserve_thinking` | top-level alias for the same option; conflicting values are rejected |
| `ninfer.thinking_token_budget` | positive uint32 reasoning-body cap; omitted inherits the server default, explicit null disables it |
| `text.format` | `text`, `json_object`, or flattened `json_schema`; see constrained output above |
| `tools` | flat Responses function definitions; see below |
| `tool_choice` | `auto`, `none`, `required`, or `{"type":"function","name":...}` naming a declared function; see [Forced tool choice](#forced-tool-choice) |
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
of the schema's instances, and the client remains the validator for them: `format` and the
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
This is not full JSON Schema or OpenAI strict-tool parity:
`strict:true`, hosted tools, MCP tools, custom free-form tools, and hosted, MCP, custom or
`allowed_tools` tool choices are rejected.

The Mistral v15 format (mistral5-nano) renders the tools in its `[AVAILABLE_TOOLS]` block and
follows mistral-common's grammar: after an optional `[THINK]` block, the answer is text, or
optional text followed by one or more `[TOOL_CALLS]name[ARGS]{arguments}` calls, framed by
those special-token IDs, with up to eight whitespace characters around the name and arguments.
Only a Chat Completions tool declared `strict: true` has its arguments constrained by its schema
(with the relaxations above); every other tool, including all Anthropic and Responses tools,
accepts any JSON object. A call ends at the next call or at EOS, so the last call is published
only when the turn ends with EOS; an output limit, cancellation or caller stop inside a call
publishes no partial call. Arguments are published as generated (after validation, including
duplicate-key rejection), without the Qwen raw-string conversion. Tool results are reordered to
the order of the calls they answer, as mistral-common does.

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

For default p-less sampling, Engine can withhold an unproductive repeated call and
retry internally before publishing it. The detector requires two consecutive previous
single-call rounds with the same parsed arguments, unchanged associated text results,
and an identical 64-word reasoning passage; the new proposal must repeat the call and
reasoning as well. Different results, changed arguments, an intervening user turn,
media, or ordinary short polling do not meet that evidence. This conservative detector
does not recognize every multi-tool cycle or infer arbitrary external state changes.

Recovery keeps the cached prompt, including historical reasoning. It closes the open
think turn and appends feedback stating that the rejected proposal was not executed.
Only the failed generation is omitted. A later retry appends another notice after the
same close; the earlier notice stays in the prompt. A ready checkpoint that is a prefix
of the spliced prompt is trimmed and the suffix is prefilled. When no complete checkpoint
matches that prefix, the spliced prompt is prefilled from an empty KV image. It permits
at most two retries within the original completion token budget and resource reservation.
It neither executes tools nor forces EOS. Already streamed reasoning/prose remains
visible; rejected calls are never published. A novel valid call is not a guarantee that
the model has made useful progress.

Text-only p-less thinking requests can also retry persistent generated reasoning before
a tool call exists. Three non-overlapping occurrences of an identical 256-token reasoning
passage must appear within the current generated attempt. Their separation may differ;
this catches multi-paragraph loops whose periods change after a one-token intervention.
In addition, repeated passages must cover at least 4,096 distinct redundant tokens;
overlapping windows cannot count the same tokens twice. This conservative threshold
allows shorter loops to escape naturally without a recovery retry.
It does not cap reasoning at 4,096 tokens.
Hashes only locate candidates; exact generated-token comparison proves the match. Prompt
tokens and previous attempts cannot supply occurrences. Two copies alone do not trigger
a retry. It is not a reasoning-length
timeout. The retry keeps the cached prompt, including historical reasoning. It closes the
open think turn and appends an explicitly labeled engine system notice. Only the failed
generation is omitted. A later retry appends another notice after the same close; the
earlier notice stays. It creates no assistant tool call, tool result, or user message.
A ready checkpoint that is a prefix of the spliced prompt is trimmed and the suffix is
prefilled. When no complete checkpoint matches that prefix, the spliced prompt is
prefilled from an empty KV image. The failed attempt's generated tokens are not part of
the retry prompt. Already streamed reasoning remains visible, separated from
the retry by a blank line, and charged to
completion usage. Both recovery causes share the same maximum of two retries. Requests
with media, raw output, disabled thinking, or non-p-less sampling do not use reasoning retries.
Temperature-zero generation does not trigger the reasoning detector.

The Mistral v15 format (mistral5-nano) has no clean retry: a generation follows a user message or
a tool result there, so no engine notice can stand before a retry. It keeps the token exclusion
for reasoning cycles, and cuts loops instead, continuing the same attempt from before the loop.
A cut adds no notice and uses no retry. Token IDs compare literally, so counting is not a loop.

- **Short loop in reasoning:** a unit of one to eight tokens that repeats for 128 tokens. NInfer
  keeps the reasoning up to the start of the second copy and continues from there, with the token
  that would start the next copy excluded for one sample. Reasoning is withheld from the stream
  after eight repeated tokens and released if the repetition ends by itself, so a cut loop leaves
  at most its first few copies in the published reasoning. After three such cuts in a request, the
  next loop closes the reasoning at the same point, and the model answers from it.
- **Data in reasoning:** if the unit is data, it is a loop only after 512 repeated tokens, because
  zero tables, dumps, padding and rulers repeat legitimately. A unit is data if it holds a digit, if
  it holds no letter at all, or if every word in it is a group of hex letters of even length and
  the unit is either all uppercase (`FF`, `CDCD`, `DEADBEEF`) or made of two-letter bytes (`ff ff`).
  The prefix `0x` holds a digit, and the `x` of an escape such as `\xFF` is not part of the group.
  Lowercase words of hex letters such as `add`, `dead` or `face` stay words. Such loops are cut up
  to three times, counted apart from the others, and then run on; they do not close the reasoning.
  The rule for long loops still applies to them.
- **Long loop in reasoning:** the 256-token rule above. The model's context keeps the reasoning up
  to the second copy of the passage, the reasoning is closed, and the model answers. The reasoning
  already streamed stays visible.
- **Loop in tool arguments:** a unit of one to four tokens that repeats for 512 tokens inside a
  call. The unpublished calls are discarded and drawn again from the first call's opener, once per
  request; text and reasoning before them stay. NInfer does not judge the data: legitimate
  repetition, such as a table of zeros or padding, is written again by the second draw, which then
  runs untouched. The call is not drawn again when less output budget remains than it has used, or
  at temperature 0, where the second draw would be the same.

After a loop closed the reasoning the turn cannot end before some answer text or a call.

A loop closes the reasoning at most once per request. If the model opens it again and loops, a
short loop runs on and a long one fails the request with `generation_recovery_exhausted`. Repeated
answer text fails the request as for every other model. A request with a reasoning-token budget
leaves a long loop to the budget.

Each cut advances the request's sampling seed by one, so the continuation does not repeat the
random draws of the loop; a request with a fixed seed stays reproducible. The continuation resumes at the turn checkpoint and prefills only the
kept tokens. Dropped tokens stay charged to the output and reasoning budgets and to usage. Without
a checkpoint (a disposable turn, or disabled prefix reuse) the prompt is prefilled again if it and
the kept tokens are at most 16,384 tokens; otherwise a short loop runs on and a long one fails.
Cuts apply with every sampler. A loop in the last round before a stop or limit is left alone.

Explicit caller string/token stops and cancellation terminate without a recovery retry.
A natural model end-of-turn can still expose a confirmed duplicate call and trigger recovery.

If a confirmed repeat cannot be recovered within those bounds, the request fails with
`generation_recovery_exhausted` (`server_error`, HTTP 500 before streaming headers, or
the protocol's stream error after headers). The engine remains available. When recovery
occurs, vendor usage at `prompt_tokens_details.ninfer.recovery` reports attempts,
discarded calls, `discarded_reasoning_tokens` (omitted internally, not retracted), additional
prefill tokens/samples, and preparation/prefill milliseconds. `loops` appears there when a loop was
cut and counts `reasoning_cuts`, `reasoning_closes` and `tool_redraws`.
Completion usage includes tokens spent on discarded attempts; original prompt usage is
unchanged. Raw output does not use internal recovery.

For an unintervened diagnostic baseline, launch with `--no-generation-recovery`.
This startup-only option disables both repetition-driven token exclusions and internal
reasoning/duplicate-tool retries for every request. It leaves tool grammar, p-less sampling
at all speculative target positions, and ordinary stopping/cancellation/budgets unchanged.
Omit the flag to restore the default enabled policy. Disabled recovery can allow a loop
to consume the entire output budget; it is not recommended as a general cure for loops.
The startup log explicitly records when recovery is disabled.

Wire captures remain accurate with recovery enabled, but streamed reasoning can contain
multiple attempts. Correlate them with the server's request-scoped recovery logs. A missing
`prompt_tokens_details.ninfer.recovery` object does not establish zero cycle exclusions:
that object reports discarded-generation retries, whereas cycle exclusions are logged.

The server emits live `[req N] recovery` console records for streaming and non-streaming
requests on all three HTTP surfaces. `retry_triggered` identifies `repeated_reasoning` or
`duplicate_tool_call`; `retry_started` marks the retry prefill, and
`retry_prefill_complete` marks its completion. `loop_cut` marks a cut loop with cause
`reasoning_loop`, `reasoning_data_loop`, `reasoning_loop_closed`, `repeated_reasoning_closed` (a long loop) or
`tool_argument_loop`, and `loop_kept` a short loop that runs on. For a short loop both carry its
first repeated token as a one-based position in the attempt (`loop_position`), its period, the
repeated tokens when it was proved, and the attempt's kept tokens. `exhausted` is a warning before
the request error. `finished` reports the terminal outcome (including cancellation or output limits),
not a claim that the task succeeded. Records include started attempt count,
cumulative discarded reasoning/tool counts, generated tokens and remaining output budget.
`cycle_exclusion` means one root-token exclusion was armed for sampling, not that a retry
occurred or that it changed the counterfactual draw. To bound traffic these records appear
at counts 1, 2, 4, 8, ...; terminal recovery records include the exact cumulative count.
These diagnostics contain no prompt, reasoning, tool arguments, or token text, and never
enter HTTP model-output chunks. Tool grammar is continuously enforced rather than a
recovery trigger; its normal operation does not emit recovery events.

With `--kv-ram-system-prompts N`, the RAM cache can retain N distinct rendered system prefixes even
when the first user message differs. On Mistral 5 Nano, the prefix includes the leading system
messages and their immediately following tool list, if present. It ends before model settings and
the first user message; tools alone do not create a checkpoint. The feature defaults to zero/off
and shares `--kv-ram-capacity`; it does not enable disk caching. `/metrics.json` exposes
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
client-defined tools, non-streaming responses, and Anthropic SSE events. Tool choices `auto`, `any`,
`tool` and `none` follow [Forced tool choice](#forced-tool-choice), which also covers the rejected
`disable_parallel_tool_use: true`.
Mid-conversation system messages remain at their `messages` array position and are not merged into
the top-level system instruction. A system section must follow a user/tool-result message and be
final or immediately precede an assistant message; it cannot interrupt a tool-use/tool-result pair.
Consecutive system messages remain separate ordered turns.

`thinking.type: "disabled"` disables thinking; other supported values enable it. Returned thinking
blocks carry the message id as a non-empty opaque `signature` (a `signature_delta` just before the
block's `content_block_stop` when streaming); echoed thinking text is lowered directly into history
and the signature is not validated.
The independent top-level `preserve_thinking` boolean controls closed-turn history and otherwise
uses the server default.

Anthropic `output_config.effort` accepts the protocol values `low`, `medium`, `high`, `xhigh`, and
`max`. The value is then checked against the loaded chat template in the same way as the OpenAI
endpoints, which expose the efforts listed for Chat Completions. Combining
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

### Disabled thinking on a model that always thinks

The Mistral v15 format (mistral5-nano) cannot disable thinking, so a request that disables it returns HTTP 400. With
`--thinking-off-budget N`, every spelling of disabled thinking (`enable_thinking: false`, `reasoning_effort: "none"`,
Responses `reasoning.effort: "none"`, Anthropic `thinking.type: "disabled"`) instead runs at effort `low`:

- The reasoning is capped at `N` tokens. At the cap the server forces the native close.
- The reply carries no reasoning: no `reasoning_content`, `thinking` block or reasoning Item, also when streaming. Usage
  still counts it in the completion tokens and in `reasoning_tokens`.
- The output limit becomes the request's limit plus `N + 2` tokens (the cap and the two framing tokens), so the reasoning
  cannot shorten the answer. An answer that needs less reasoning may exceed the request's own limit by what is left.
- `request_start` records `thinking_off_replaced: true` and `output_token_allowance`. `requested_output_tokens` remains the
  client's limit, and `enable_thinking` and `thinking_token_budget` give the values in effect.

Contradictory controls and an explicit reasoning cap with disabled thinking still return HTTP 400. Startup fails for a
model that can disable thinking.

### Per-request reasoning limit

A positive uint32 cap is accepted through Chat Completions `thinking_token_budget`, Responses `ninfer.thinking_token_budget`, or Anthropic Messages `thinking.budget_tokens`. `ninfer-serve --default-thinking-token-budget N|off` sets the cap inherited when that exact request field is omitted; the built-in default is `off` (unlimited). Explicit null disables the server cap, and an explicit positive integer overrides it. Null `ninfer` or `thinking` wrappers do not opt out. Zero, fractional, negative and overflowing values are rejected; `4294967295` is supported.

The cap resolves after final thinking and reasoning effort. An inherited cap is inactive when thinking is disabled, while an explicit positive cap with disabled thinking is a 400 error. A positive supported effort can enable thinking and inherit the cap even when the server defaults thinking off. Anthropic adaptive thinking without a budget inherits the server cap. Reasoning effort itself is unchanged. The resolved effective cap is passed to the Engine and request log; server-start logs record the configured default. The deployment Compose command sets this default to `16384`. No public strategy selector is provided.

The policy charges newly committed reasoning body token IDs, excluding historical input and framing, cumulatively across retries. Caller stops, cancellation and total output/context ceilings retain precedence. A policy-forced native close consumes completion/context room and carries intervention provenance; it is not a naturally sampled close. A reasoning cap bounds analysis; it does not guarantee that every continuation completes a useful answer or tool call.

For a request with a reasoning cap in the ordinary Close configuration, automatic clean retries
are disabled. Confirmed reasoning repetition keeps its analysis and continues toward natural or
capped close; cycle escape and framing repair remain active. Invalid replay continuations,
persistent answer repetition and proved duplicate-tool cycles fail explicitly rather than discard
the attempt and retry. The private Retry comparator remains separate and bounded.

Final usage adds `ninfer.reasoning_limit` when a cap is active on all three protocols, including final streaming usage: `budget_tokens`, `used_tokens`, `forced_closes`, `budget_retries`, and `limit_reached`. This policy count is distinct from standard reasoning-token usage. Request logs record the resolved cap (null for unlimited) and source parameter; completion logs and process metrics expose intervention accounting. Proxies may discard vendor usage fields, so resolved request diagnostics establish whether forwarding worked.

Reasoning-limit diagnostics also include `forced_tokens`, a separate framing provenance list with `generated_token_index`, `token`, `policy_forced=true`, and `target_logprob`. The index refers to the request's cumulative generated-token sequence, including discarded attempts. The logprob is the original unmasked target value when requested and available; otherwise it is null. These framing records do not appear as answer/reasoning channel logprobs and never report masked probability one as model confidence. Errors ending admitted requests retain the cumulative reasoning-limit ledger under `error.ninfer.reasoning_limit`, in request-error logs, and in process counters, so a failed replacement does not erase consumed reasoning or interventions.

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

### Mistral 5 Nano prefill control

Set `NINFER_ADMIN_API_KEY` in the server environment to enable `POST /internal/prefill-chunk`
(on the same listener). This internal route requires `Authorization: Bearer <admin-key>`; the
credential must differ from the generation API key, which does not authorize this route. Keep the
admin key private and use a trusted transport. Without the admin key configured or on another
model, the route returns 404; a missing or incorrect credential on an enabled route returns 401.

Send `{"tokens":4096}` as JSON. The value must be a positive integer multiple of 128 no greater
than the startup `--prefill-chunk`; invalid sizes return 400. Success returns
`{"prefill_chunk_tokens":4096}`. The next dispatched step uses the value, including for a prompt
already in progress; an open step is unchanged. Set the original size to restore it. No workspace
or KV reservation is resized. Admission credits remain in startup-width service units with finer
accounting for partial dispatches. `--mixed-forward` still controls pacing; its width bound is
checked against the startup chunk because Mistral 5 Nano does not pack prefill into decode.
Changing the width is equivalent to changing step boundaries under the model's existing numerical
contract; it does not promise bitwise identical output across prefill shapes or helper placement.

## Server options

| Option | Meaning | Default |
|---|---|---:|
| `--host H` | listen address | `127.0.0.1` |
| `--port N` | listen port | `8080` |
| `--api-key KEY` | required bearer or `x-api-key` value | unset |
| `--model-id ID` | override the public OpenAI model alias | artifact `identity.model_id` |
| `--max-context N` | logical context ceiling of each sequence | `8192` |
| `--kv-capacity N\|auto` | explicit shared Main Text KV capacity, or automatic sizing from remaining GPU memory | `auto` |
| `--kv-ram-capacity off\|N` | pinned host capacity in MiB for prefixes and live suspension; enables output windows up to 8192 tokens | `off` |
| `--kv-idle-timeout SECONDS` | paged-Program identities (Flash-Next, Qwen4-35B-A3B, mistral5-nano) with a RAM tier: timeout retained idle lanes except the most recently idle lane; ordinary state migrates complete to RAM and disposable state is released; `0` disables | `30` with such an identity's RAM tier enabled; otherwise `0` |
| `--kv-idle-headroom TOKENS` | paged-Program idle expiry continues only while the expert cache's lendable KV extents are fewer than its flex demand (zero except on Flash-Next) plus this headroom (rounded up to extents); `0` evicts only to cover the demand; requires an enabled idle timeout | `200000`; `0` for mistral5-nano with `--expert-helper-pci`, whose cache measures its demand |
| `--kv-idle-timeout-tool SECONDS` | paged-Program identities: the idle timeout of a lane whose last reply ended with a tool call, while the expert floor is met; requires an enabled idle timeout | `60`, or `--kv-idle-timeout` if longer, for mistral5-nano with `--expert-helper-pci`; otherwise `--kv-idle-timeout` |
| `--kv-expert-floor TOKENS` | paged-Program identities: KV tokens (rounded up to whole extents) kept free for the expert cache; while fewer are free, every idle lane but the most recent leaves after `--kv-idle-floor-timeout`, whatever the cache's demand; `0` disables; requires an enabled idle timeout | `522240` for mistral5-nano with `--expert-helper-pci`; otherwise `0` |
| `--kv-idle-floor-timeout SECONDS` | the idle timeout below the expert floor; at most the other two | `15`, or the shortest of the other two |
| `--kv-idle-log PATH\|off` | paged-Program identities: appends one JSON line per event of the idle chats and of the KV pool's use, without text, client or request ids, for `tools/debug/kv_idle/analyze_idle_log.py`, which reports the pauses and replays other idle times. It is use data and stays on the host. A file of 64 MiB or more is renamed to `PATH.1` at the next start, replacing an older one, and a run that has written 64 MiB ends its log with a `stop` line that says so, so a file stays near 128 MiB at most. A named file that cannot be opened, or that another server writes, stops the start; with the default name the server warns and runs without the log | for mistral5-nano `NAME.kv-idle.jsonl` beside a request log `NAME.jsonl` when one is written; otherwise off |
| `--kv-disk-capacity off\|N` | SSD KV prefix-cache pack-file capacity in MiB; `off` disables the tier | `off` |
| `--kv-disk-location PATH` | directory for the SSD page store; required iff `--kv-disk-capacity` is enabled | unset |
| `--kv-disk-compress off\|zstd` | zstd-1 on new GDN/hidden/cyclic writes; KV pages stay uncompressed | `off` |
| `--max-concurrency N` | maximum admitted requests; `1..24` on mistral5-nano, `1..12` on the Qwen models | `1` |
| `--max-pending-requests N` | additional requests allowed to wait for admission | `16` |
| `--pending-timeout-ms N` | maximum preparation-plus-admission wait | `300000` |
| `--prefill-chunk N` | text-prefill chunk | `16384` for mistral5-nano; otherwise `4096` |
| `--mixed-forward N` | prefill step width while other requests decode: the prefilling request advances at most `N` tokens per step and yields `--mixed-forward-rounds` decode rounds between steps; a multiple of `256`, at most `--prefill-chunk` and `4096`. mistral5-nano, Flash-Next and Qwen4-35B-A3B keep their own step at every width: one `--prefill-chunk`, or Flash-Next's super-chunk; `0` prefills the whole prompt first | `4096` |
| `--mixed-forward-rounds N` | decode rounds between shared prefill steps; with `--prefill-overlap`, the fewest rounds from the start of one step to the start of the next | `12` |
| `--mixed-forward-min-tokens N` | remaining uncached suffix threshold for shared pacing; smaller suffixes finish prefill-first; `0` applies the fixed cadence to every suffix and disables short-prefill interruption; where prefill overlaps decode, `--prefill-overlap-min-tokens` replaces this pacing threshold if set, and this option decides only interruption | `4096` |
| `--prefill-overlap on\|off\|SMS` | mistral5-nano with `--expert-helper-pci`: run shared prefill steps at the same time as decode rounds; `off` takes turns; a number limits prefill to that many SMs of the RTX 5090, also while nothing decodes. Other configurations always take turns | `on` |
| `--prefill-overlap-min-tokens N` | with `--prefill-overlap`: remaining suffixes of at least N tokens run beside decode rounds, shorter ones run alone while decode waits | `--mixed-forward-min-tokens` |
| `--prefill-helper-yield on\|off` | with `--prefill-overlap`: prefill makes room for decode rounds on the expert helper; results do not depend on it | `on` |
| `--log-stats-interval-ms N` | aggregate throughput report interval; `0` disables it | `5000` |
| `--device N` | CUDA device index | `0` |
| `--max-request-mib N` | body-size limit before JSON parsing | `384` |
| `--request-log-jsonl FILE` | append full-precision server/request records | disabled |
| `--response-store-max-records N` | maximum locally retained Responses objects | `1024` |
| `--response-store-max-mib N` | total local Response envelope/Item/context budget | `256` |
| `--kv-dtype bf16\|int8\|nvfp4\|fp8` | KV-cache storage; `fp8` is mistral5-nano's attention state, its only format, and other targets reject it | `fp8` for mistral5-nano; otherwise `nvfp4` |
| `--sage` | Sage3 recipe on NVFP4 KV: V is stored with one scale per (dim, 16-key block), and prompt prefill runs PV as FP4 P × FP4 V (with SmoothQ); decode and verify keep BF16 P·V on the same cache. Requires `--kv-dtype nvfp4`; excludes `--keep-frac` / `--xattn-tau` | off |
| `--keep-frac F` | Sparge prompt-prefill tile skipping on NVFP4 KV: per 128-query tile, keep the top fraction `F` `(0,1]` of 64-key tiles by mean-Q·mean-K score, plus forced leading-sink and local-window tiles. `1` is dense; decode, verify and ≤6-token chunks stay dense | `1` |
| `--xattn-tau F` | XAttention prompt-prefill block skipping on NVFP4 KV: keep the 128-key blocks covering attention mass `F` `(0,1]` once more than 8,192 keys are visible. `1` is dense; exclusive with `--keep-frac` below `1`; decode and verify stay dense | `1` |
| `--spec none\|dflash\|mtp` | explicit backend override; `mtp` is mistral5-nano's MTP head and other targets reject it | DFlash2 if present; MTP for mistral5-nano; otherwise off |
| `--draft-tokens N` | DFlash2: 27B `1..7`, Flash-Next and Qwen4-35B-A3B `0..7` (with `--adaptive-draft`, the ceiling); mistral5-nano MTP `0..3` (0 selects 3) | automatic: `7` for 27B and Qwen4-35B-A3B, ceiling `3` for Flash-Next (`7` with `--expert-helper-pci`, capped at K5 from C3) and mistral5-nano; otherwise `0` |
| `--adaptive-draft` | Qwen3.8-27B and helper Flash-Next: pick the live draft arm by `E[Y]/T(arm,C,L)` (nested hop acceptance; DFlash learns engine-global hop hazards from one exploration round in 32, and tree depth hazards from every tree round; forgetting least-squares T that discounts every arm each round at its batch size; an arm without fresh timing evidence is predicted by a line in verify tokens through the fresh arms, from the nearest batch size when its own has too few, and runs only when the model's error band cannot exclude it; a cold engine runs the smallest and largest chain arm first; a switch margin of 1 ms on Qwen3.8-27B and none on helper Flash-Next, whose arms are K0 up to the startup ceiling). Primary-only Flash-Next takes its FX1 table width within the ceiling, without exploration. DFlash with `--draft-tokens N` (N=5..7) captures chains `{3..N}` plus a `k=2` chain for batches of nine or more, `--draft-tokens 4` stays `{4}`; Qwen3.8 DFlash2 adds the `W=12` tree arm for batches of up to four. On Qwen4-35B-A3B and Mistral 5 Nano, choose one available chain width for the live batch from estimated published tokens per second; the Engine learns during generation and periodically tests other widths | on with automatic DFlash2 or MTP; otherwise off |
| `--qualify-draft-tokens K` | benchmark qualification only, Qwen4-35B-A3B DFlash2 or Mistral 5 Nano MTP with `--adaptive-draft`: every round of every request in the process verifies width K in 0..ceiling instead of the controller's choice, clipped to each row's room (a batch with no room runs K0), so one adaptive build measures each captured width. On mistral5-nano K=3 is rejected above `--max-concurrency 12` and K=2 above 16, because a round holds at most 48 packed columns. Requires an explicit `--spec` and `--adaptive-draft`. Not a serving control | unset |
| `--dflash-verify-width N` | 27B only: pin the draft window's DFlash verify width (`W=k+1` chain, wider: packed tree, at most 16) for every batch size and disable the adaptive tree arm; chain-only targets require `W=k+1` | auto |
| `--dflash-p-less-draft-temperature T` | Pins the DFlash2 draft temperature `0..2` for p-less requests: drafts are drawn from the 16-candidate path-select softmax at `T` and verified against that proposal, so output stays exactly the p-less target distribution. `0` drafts greedily. Unset, the engine calibrates it online per p-less `--temperature` and draft length: every chain round scores eight candidate temperatures against the verified target distribution and the next round uses the best ([calibration](performance.md#dflash2-p-less-proposal-calibration-2026-10-03)) | calibrated |
| `--lm-head-draft` | 27B optimized proposal head; unsupported on Flash-Next | on with automatic 27B DFlash2; otherwise off |
| `--default-max-tokens N` | output limit when omitted by a request | `8192` |
| `--vision` | enable media input and load Vision GPU allocations | off |
| `--no-cuda-graph` | disable CUDA Graph decode | graphs on |
| `--no-prefix-reuse` | disable compatible-prefix caching | prefix reuse on |
| `--context-checkpoints off\|on\|a,b,c` | automatic prefill ladder: `off` captures none, `on` uses the standard marks (24576, 36864, 53248, 77824, 102400, 151552), and a comma list sets custom marks. `on` and custom lists require DFlash, selected automatically or with `--spec dflash`. Marks at or above `--max-context` stay unused. Advertised freeze `F` is the committed chunk end at or past the mark. | `off` |
| `--ngram-table PATH` | Qwen4-family identities (qwen3.8-flash-next and qwen4-35b-a3b) only, and required by them: the target's 8-bit n-gram (PLE) table file (`ngram_table.int8.bin`); other targets reject it | unset |
| `--ngram-ram-capacity off\|N` | Qwen4-family identities only: N MiB of unlocked host RAM (records plus a 60 MB index for the real table) holding a scale-ranked subset of the n-gram table's rows, chosen and copied by a scan of the whole table during startup (with `--expert-helper-pci`, concurrently with the routed-record pass); resident rows are never read from the SSD. Startup fails when N plus the host regions startup has yet to allocate and 4096 MiB of headroom exceed `MemAvailable` or the cgroup's remaining `memory.max` (its inactive file cache counted as free), or when N exceeds what the whole table needs (49,495 MiB is the largest value Flash-Next's real table accepts; larger values are rejected, not clamped). The region is not locked, so host memory pressure can swap it. On qwen4-35b-a3b a 4 GiB tier shortened prose decode rounds by 5–6% at 8–12 concurrent requests and code or single-request rounds by at most 1%. Other targets reject it | `off` |
| `--expert-ram-capacity all\|N` | mistral5-nano only: N MiB of pinned host RAM for the routed-expert records its VRAM slots do not hold, read through mapped memory; the rest are read from the artifact on demand ([CLI](cli.md#context-and-memory)). With `--expert-helper-pci` it sizes the shared pool of copies of helper-owned records instead (unset or `all`: 8192), and the experts at home in host RAM are pinned besides. Other targets reject it | `all` |
| `--expert-helper-pci DOMAIN:BUS:DEVICE.FUNCTION` | Experimental gfx1201 R9700 expert helper for decode, verification and prefill: one address for Flash-Next, up to two for mistral5-nano by repeating the flag; requires `NINFER_ENABLE_HIP_EXPERT_HELPER=ON` | unset |
| `--expert-helper-return serial\|concurrent[:W]` | Startup-only Nano decode/verification FP32 return qualification. Explicit selection requires exactly two helpers. Concurrent receive starts at packed width W (1–48, default 33), independently of dispatch | `serial` (omitted) |
| `--expert-helper-dispatch serial\|paired` | Startup-only Nano decode/verification dispatch qualification. Explicit selection requires exactly two helpers and has no effect on prefill | `serial` (omitted) |
| `--routed-prepare host\|published` | Startup-only Nano decode, verification and MTP preparation. Published requires a helper backend, no host homes and primary-resident enabled MTP experts | `host` (omitted) |
| `--expert-counts PATH` | mistral5-nano with `--expert-helper-pci` only: a local file with one decode count per routed expert, and nothing about any request. The server reads it to place the experts, adds its own counts every five minutes while idle and at shutdown, and the next start uses them. Each layer keeps the weight of at most a million columns, so old use fades. A missing file starts from the compiled counts; a file that is not this model's counts file is ignored with a warning and never written | unset |
| `--expert-mirrors ram\|any` | mistral5-nano with `--expert-helper-pci` only: which helper-owned experts can also have a copy in the RTX 5090's expert cache: those that `--expert-ram-capacity` holds in host RAM, or any, read back from their owning helpers in the background. `any` pins about 27 MB more host RAM per helper and works with a small `--expert-ram-capacity` | `ram` |
| `--output-head bf16\|mxfp8-rescore` | mistral5-nano with `--spec mtp` only: the logits of speculative rounds. `mxfp8-rescore` computes them with an 8-bit copy of the output head, made at startup, and computes the best ones of every position (at most 192, and as many of the allowed tokens under a token mask) again with the BF16 head. Rounds of more than 45 columns, prompts and scoring keep the BF16 head. The copy takes 792 MiB of device memory, which would otherwise hold 249 routed experts | `bf16` |
| `--expert-counts-history PATH` | mistral5-nano with `--expert-helper-pci` only: appends the expert use of every ten minutes with decode rounds as one JSON line, from which a default placement can be made ([Expert counts history](#expert-counts-history)). Not the file of `--expert-counts` | unset |
| `--expert-route-profile PATH` | Qwen4 family only: keep a history of cumulative decode/verify routed-set snapshots in a per-start directory beside `PATH`; Qwen4-35B-A3B records them only while this is set, with one extra launch per layer per round | unset |
| `--speculation-log PATH` | appends numeric lane, batch and request statistics for Qwen4-family DFlash2 or Mistral 5 Nano MTP as JSONL | unset |
| `--qsa-select-budget 512\|1024\|2048` | Qwen4-family identities only: complete four-token QSA blocks each query attends to beyond its tail | `512` |
| `--expert-prefill-activation a8\|a16` | Qwen4-family identities only: activations of the routed experts in prefill. `a8` quantizes each expert input row to E4M3 with an FP32 row scale (with the Flash-Next helper, on both cards, sending the helper half the activation bytes); `a16` keeps BF16. A8 is faster with higher measured mean KL (see the Flash-Next plan). Dense prefill, decode, and verification stay A16. There is no per-request field. Other targets reject it | `a8` |
| `--no-thinking` | disable thinking by default | thinking on |
| `--default-thinking-token-budget N\|off` | cap inherited by thinking requests that omit their reasoning budget | `off` |
| `--thinking-off-budget N` | mistral5-nano only: run requests with thinking disabled at effort `low`, capped at `N` hidden reasoning tokens that are added to the output limit | reject such requests |
| `--default-json-schema-strict` | mistral5-nano only: enforce a `json_schema` response format whose `strict` is absent or null | enforce only a JSON object or array |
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

### Flash-Next traffic telemetry

`--expert-route-profile PATH` records unique `(layer, expert)` jobs per packed decode or
verification round, not token assignments; prefill is excluded and rejected proposals count.
Its version-1 JSON contains `identity: {model_id, weights_id}`, `uptime_s`, `rounds`,
`codecs: {nvfp4: {decode_lookups, decode_misses}, f3g32: {decode_lookups, decode_misses}}`,
`hit_rate`, `miss_bytes`, and integer `decode_lookups[layers][experts]` in layer-major order
(`[48][512]` for Flash-Next, `[40][256]` for Qwen4-35B-A3B, whose misses are the lookups of
records in its host tail).
`hit_rate` is the **global routed-set residency rate**: `(lookups - misses) / lookups` (zero
before any lookup). With the expert helper enabled, lookups include every distinct helper-owned
expert routed in that layer/round, and those immutable helper-resident records count as hits.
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
`expert-helper tiers` line, which the startup placement's bank order depends on.

`--speculation-log PATH` requires DFlash2 (including its K0 rounds) or Nano's MTP head. It
records no tokens, text, client IDs, seeds, or addresses. Qwen4-35B-A3B and Mistral 5 Nano write
the chain controller's schema (`session` record `version: 3`): a start record per Program, one
batch record per settled or discarded speculative round with the controller's decision trace and
its row records, and one record per finished request. `src/runtime/generation/chain_log.h`
defines the fields and `tools/debug/adaptive_chain/analyze_chain_log.py` reads them. Flash-Next
writes the schema below. Its opaque numeric request IDs and batch counters are scoped by a JSONL
`session` record (`version: 1`) at every open. Each settled lane-round records:

- `type: "round"`, request `id`, `batch`, compact batch size `c` and the Program's `helper`
  placement flag (not the fraction of routes actually executed on the helper).
- Executed `k`, verified `extent`, accepted draft prefix `accepted`, published total `published`,
  and `full_walk` (the entire raw verified output was published). Truncation/cancellation must
  not be interpreted as rejection.
- `sampler` (0 greedy, 1 p-less, 2 filtered) and `top1`, one maximum probability from the
  16-way Markov selector's actual proposal law per executed draft column, including columns
  clipped by extent. Greedy proposal laws are one-hot; K0 has no confidence values.
- `prior_hazard_exposure`, first-hop request evidence at arm selection. Flash-Next starts with
  25% of the preceding turn's exposure only on a same-law append at its committed frontier;
  otherwise it starts at zero. Fixed width reports zero.

Each settled batch also records one `type: "timing"` record with its `batch`, `c`, executed `k`,
`helper` placement flag, `split` (the round's helper exchange ran as two pipelined halves),
`valid` (false when its device stamps were out of order: its per-card times are then 0 and the
analyzer counts it as `invalid_batches`) and `replay_ms`, the 5090 stream time of the round, `tail_misses` (5090 cache demand misses, each a
record moved over its link) and `link_5090_mb` (logical 5090 link payload). With the helper it
adds `helper_routes`, `link_r9700_mb` and the per-card fields of
the [round timing](maintainer/qwen3.8-flash-next-expert-helper.md#round-timing), each measured on
one card's own clock: `wait_5090_ms` (the 5090 waiting for R9700 partials), `busy_r9700_ms`,
`wait_r9700_ms` (the R9700 waiting for 5090 requests) and `lead_r9700_ms` (its wait for the
round's first request).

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
pipelined rounds).
Both diagnostics are available with the same flags in the CLI.

### Expert counts history

The `--expert-counts` file caps the weight of each layer at a million columns so recent routes
have more influence on the next startup. `--expert-counts-history PATH` (mistral5-nano with
`--expert-helper-pci`) records each interval separately so users can choose and weight intervals:

```sh
history=tools/debug/mistral5_nano/expert_counts_history.py
python3 -I "$history" list example-experts.jsonl
# Example: give intervals 0 and 2 a combined weight of 2, and interval 1 a weight of 1.
python3 -I "$history" combine example-experts.jsonl --group 2:0,2 --group 1:1 \
  --output example-default.counts
```

`combine` creates a new file for `--expert-counts` and never replaces one. By default it stands for
a million columns, ten times the weight of the compiled counts. The server goes on adding its own
traffic to the file it is given, so keep the original and start from a copy whenever the chosen
default shall apply again. Do not replace the file of a running server: its next save overwrites it.

A record covers about ten minutes, also under load, and the last one ends at shutdown. It holds the
start and end (Unix seconds) and per trunk expert the unscaled decode and verification counts
(rejected drafts included): the columns routed to it, and the rounds that used it at all, which is
closer to what an expert costs. Both are apart for rounds of 1-2, 3-6, 7-11, 12-16 and 17-24
decoding requests, with the number of rounds and columns of each. Draft steps have the same two counts for
the draft head, and prefill has its routed columns. No text, token, client or request id is written.
An interval without decode rounds writes nothing; prefill in it joins the next record. A crash loses
at most the interval in progress. `combine` adds the five kinds of rounds up and weighs the experts
by columns, or with `--by uses` by rounds.

File size depends on how many width bands each interval contains. The file is never shortened;
stop the server before moving it. Count histories describe routing activity and should not be
published if they were recorded from live requests.

The counts are taken between two rounds and written by a thread of their own. If the file cannot be
opened or written, for example on a full disk, the server warns once and goes on; it loses the
interval, tries again with the next one, and `list` skips a record that was cut short. The file must
be a regular one, not a symbolic link, with one server at a time; any other kind of file is left
alone. New files are created with mode `0600` and belong to the server's user, which is root in a
container by default, so another user needs the right to read them before `list` and `combine`.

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

mistral5-nano with an expert helper runs a shared prefill step and decode rounds at the same time
(`--prefill-overlap`). The step has streams of its own below the rounds' priority, and rounds
continue until it ends. Its results are those of the same step alone. `--mixed-forward-rounds` is
then a minimum: a step that ran beside fewer rounds is followed by the missing ones before the next
step starts, and `1` leaves no pause between steps. One prompt is prefilled at a time; others wait
in the queue, and a short one may still go first between two steps of a long one. A finished
prompt's first token is published by the round boundary after its last step ends, before another
step starts. Suffixes below `--prefill-overlap-min-tokens` still finish prefill-first: that gives
their own request the earliest first token and stops decode meanwhile. One decode round follows each
of them, so several that arrive together do not stop decode for all their time. A request that may
interrupt a long prompt (below `--mixed-forward-min-tokens`) follows the same rule. `--mixed-forward
0` or `--max-concurrency 1` turns the overlap off. A cancelled prompt leaves at the end of its step,
and a request that grows its KV window by more pages than are free waits for that end with all
rounds, so a narrower `--prefill-chunk` shortens both. The second workspace takes GPU memory from
the expert cache. The server sets `CUDA_DEVICE_MAX_CONNECTIONS=32` for this configuration unless the
environment has a value.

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
temperature `0`. P-less is enabled by default with the model's registered p-less temperature (`1.0` for
mistral5-nano, `1.5` for every other registered model; `docs/cli.md`) unless explicitly overridden;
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

Add `--expert-helper-pci DOMAIN:BUS:DEVICE.FUNCTION` in a build configured with
`NINFER_ENABLE_HIP_EXPERT_HELPER=ON`. Flash-Next accepts one address; mistral5-nano accepts a
second distinct address via a second flag. Addresses are normalized to lowercase; malformed or
unsupported lists are rejected at startup. There is no request JSON field or per-request toggle;
OpenAI and Anthropic schemas are unchanged. Omit the flag for the CUDA-only path. Set ROCm UUID
visibility and the HIP device filter as described in the [CLI](cli.md#experimental-expert-helper).
`--expert-residency adaptive` and its `--expert-residency-*` parameters are Flash-Next only.

For Flash-Next, one gfx1201 R9700 holds an immutable, compiled-profile-selected subset of routed experts for
packed decode/verification. One RTX 5090 remains primary; prefill, shared experts, routing,
n-gram state and drafting stay local. Upload checksum and startup nonce validation precede
readiness. Missing/unsupported devices or failed initialization/exchange fail startup, never
silently fall back. A failed helper round is drained and cannot publish output or cache state:
the Engine fails every request, `/health` answers 503, and the server keeps running until it is
stopped. A helper round that cannot even be joined is different, because the Engine's thread is
then blocked in the helper's runtime for good: the server logs
`unrecoverable failure, exiting with status 70: <cause>` and exits at once with status 70, without
saving chats that no cache tier holds yet, so that a supervisor restarts it.

The round watchdog, on both targets, is armed before final publication. It can abort at the round
deadline (120 seconds for decode or verification, 300 for prefill) and exits if the joins remain
blocked for 30 seconds after the abort or the start of joining, whichever is later.

On mistral5-nano the helper banks divide the trunk MoE work in decode, verification and prefill.
With exactly two helpers, `--expert-helper-dispatch paired` qualifies an alternate decode and
verification send path. Independently, `--expert-helper-return concurrent[:W]` qualifies one
concurrent receive launch at or above packed width W, including verification padding. Both
settings default to `serial`. FP32 addition order, prefill and failure handling are unchanged. The [expert uses console report](cli.md#experimental-expert-helper) is available in
both modes. With `--routed-prepare published`, the CUDA draft submission phase is also watched
before mailbox begin, without attributing work to a helper before its mailbox opens. Each card
has its own mailbox and round watchdog. A separate host-only stall watch covers the
whole helper set for each traffic kind. While helper-dependent host work is outstanding, 15 seconds
without progress anywhere in that set is fatal. A response from any helper or a completed watched
wait extends the bound. The watch stays armed after the last response through the final joins.
The message names the stalled phase, the time since the last observed progress and the indices
(zero-based in flag order) of helpers whose HIP work was still outstanding. If a host exception abandons a round, the watch disarms without
waiting on the devices. The Engine fails requests and `/health` answers 503 without a stall exit.
After a host-side failure, the process may still exit with status 70 if a card stream also stops
retiring during cleanup.
The 15-second watch does not cover startup waits such as bank upload or mirror warm-up, or shutdown
waits. The service restarts a server that never becomes ready, and stopping has its own timeout.

The KFD detector applies while the round watch is armed (before final publication and outside
abort grace) and while the Engine is idle. For each selected helper, it exits if a kernel `SUSPEND` leaves that card's queues
stopped for 10 seconds without progress. The first fatal detector to fire determines the exit
message. The server writes it to stderr before exiting, so a blocked stderr can delay exit; the CLI
uses the default abort handler rather than the server's status-70 handler. The reset of any AMD GPU
of the host can suspend the queues; the cause then reads
`the kernel suspended the helper's queues and never restored them: an AMD GPU on this host was
reset or suspended`. Any other stop of the queues ends nothing by itself: the log notes one that
lasted a second or more when it ends
(`expert helper <pci>: the kernel stopped the helper's queues for 3.2 s (trigger userptr)`), and
once one that still lasts after 10 seconds (`… has kept the helper's queues stopped for …`).
Nano streams banks in order, reusing the startup upload memory budget (192 MiB of transient
read slots). Persistent mailbox and optional mirror-read staging are per helper; the optional
host pool of expert copies is shared across banks. Startup logs and Engine memory summaries separate
helper VRAM from primary fixed/KV-lendable cache and CUDA panels (included in workspace).

The FP32 partial join changes reduction association, not represented weights; cross-mode output
need not be bitwise identical. Which experts run on the primary in decode and verification also
follows the mirrors that earlier traffic placed, so with helpers a repeated greedy request can
differ from its earlier run. Helper-enabled inference, Engine lifecycle, protocol smoke and performance qualification
remain pending. CUDA-only performance results do not qualify this
experimental option. `--expert-route-profile` remains output-only; no runtime placement JSON
input is supported.

## Metrics

`GET /metrics` is Prometheus text exposition 0.0.4. `GET /metrics.json` is the same snapshot:
counter totals and histogram `count` / `sum`, not rates. Both stay unauthenticated. Scrape does
not call `cudaMemGetInfo`.

Windowed KV activity is exposed in `/metrics.json` under `kv_execution`: `window_tokens`,
`growth_blocked_requests`, `suspended_requests`, `window_extensions`, `suspensions`, and `resumes`.
Prometheus uses `ninfer_kv_execution_window_tokens`, `ninfer_kv_growth_blocked_requests`,
`ninfer_kv_suspended_requests`, `ninfer_kv_window_extensions_total`,
`ninfer_kv_live_suspensions_total`, and `ninfer_kv_live_resumes_total`. RAM-off values are zero.

Engine identity and configuration describe what the loaded target does. `ninfer_engine_info`'s
`cuda_graph` label is whether the target captures CUDA Graphs (always `false` for mistral5-nano,
always `true` for the Qwen4-family targets), and `proposal_head` is `none` unless `spec="dflash"`.
`ninfer_keep_frac`, `ninfer_xattn_tau` and `ninfer_xattn_min_len` carry a sample only for
qwen3.8-27b, the one target with sparse attention, and `ninfer_dflash_verify_width` only with
DFlash; elsewhere the family renders without a sample and `/metrics.json` reports `null`.

A target whose routed experts live in a VRAM record cache over pinned host memory (mistral5-nano)
exposes its residency; for every other target these families render without samples and
`/metrics.json` `routed_experts` is `null`. `ninfer_routed_expert_lookups_total{traffic,outcome}`
counts routed records resolved per MoE layer of a forward call (one per record, however many of
the call's tokens route to it; a prefill step's sub-chunks share its resolution), by `traffic` (`decode`: decode, verification and draft calls; `prefill`: prompt chunks and
scoring) and by where the call read the record: `vram` (its own VRAM slot), `copy_slot` (a copy in a
lent KV extent), `promoted` (copied from the host pool into a VRAM or copy slot for the call) or
`mapped` (read from pinned host memory in place). `ninfer_routed_expert_decode_evictions_total`
counts decode promotions that moved a VRAM record back to the host pool;
`ninfer_routed_expert_file_reads_total` and `ninfer_routed_expert_file_read_seconds_total` count
records read from the artifact because neither tier held them. `ninfer_routed_expert_slots{tier}`
reports `vram` (including the `vram_spare` slots that promotions and prefill staging write),
`host`, and `copy` (slots in KV extents the pool currently lends, which fall as requests take
extents back); `ninfer_routed_expert_records` and `ninfer_routed_expert_record_bytes` size the
model's records.
`ninfer_expert_helper_queue_evictions_total{helper,trigger}` counts queue stops since startup
for each Nano helper whose driver reports them. `helper` is the zero-based startup flag index;
`trigger` is `userptr` or `other`. In `/metrics.json`, `routed_experts.helper_queue_evictions`
is an array of `{helper,userptr,other}` objects, empty if unavailable. Only this process's stops
are counted. A driver can report the same stop on multiple cards, so do not sum these counters to
obtain a process-wide count. See [expert-helper startup](#experimental-expert-helper-startup) for
failure behavior.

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
| Experts served from VRAM? | `sum(rate(ninfer_routed_expert_lookups_total{traffic="decode",outcome=~"vram\|copy_slot"}))/sum(rate(ninfer_routed_expert_lookups_total{traffic="decode"}))` |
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

`ninfer_speculative_live_k` observes every successful speculative request's last live draft width,
including `0` when the adaptive picker ended the request without drafting.
`ninfer_generation_inter_token_latency_seconds` is decode seconds per output token (TPOT).
`ninfer_generation_output_tokens_per_second` is the inverse and matches NInfer's tok/s reports.
`ninfer_recovery_events_total{kind="cycle_exclusion"}` counts published events. The true exclusion
count is `ninfer_recovery_cycle_exclusions_total`. An `exhausted` event's `cause` is its decision:
`retry_budget`, `output_budget` (the repaired request cannot keep its admitted output budget or
pages), `prologue`, or `lane_rebuild`; the JSONL `recovery` event keeps the raw detail.
`ninfer_generation_media_requests_total` counts every generation attempt whose prompt had media,
whatever its result.

Every label value is from a closed set, so series are bounded: unknown API error codes collapse to
`code="other"`, unnamed ones to `code="unnamed"`, and unknown routes, methods, or statuses to
`"other"`. HTTP series appear once their route has served a request. Histogram buckets are sized
for this workload: wall clocks span 1 ms to 20 minutes, inter-token latency 2 ms to 250 ms, token
counts 32 to 262144, decode rate 5 to 1000 tok/s, prefill rate 250 to 30000 tok/s, and draft width
0 to 15.

## Structured request log

`--request-log-jsonl FILE` enables the machine-readable measurement log. The server opens `FILE`
in append mode and flushes request events and batches of prefill steps, so successive model or
speculative blocks may share one campaign file. The parent directory must already exist. Failure to open the file aborts startup; the log path
is also rejected if it resolves to the model artifact.

```bash
./build/apps/ninfer-serve models/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  --request-log-jsonl profiles/bench/run/server.requests.jsonl
```

Every line is one `ninfer_serve_request_log` schema-v28 JSON object. All events carry
`timestamp_unix_ms` and a process-unique `server_instance_id`; request IDs are monotonic only within
that server instance.

| Event | Contents |
|---|---|
| `server_start` | target/weights identity and artifact, resolved Engine, registered thinking/non-thinking sampler defaults plus process overrides, thinking-history defaults, weights/sequence/workspace/request-transient arenas, KV sizing ledger, pinned-host KV RAM capacity/occupancy, CUDA Graph observed/allowance bytes, CUDA/GPU environment, and redacted argv |
| `request_prepare` | parsed request ID/protocol, body size, message/tool counts, and handler parse/context-assembly time; emitted before synchronous preparation begins |
| `request_start` | completed synchronous `timings_seconds.synchronous_prepare`, protocol, resolved sampler and seed (including `p_less`), thinking modes, Responses semantic-change flag, output budget, stream/message/tool shape |
| `request_rejected` | parsed request shape, media-item count, `phase: "prepare"`, and the exact HTTP status/type/code/parameter/message for a synchronous preparation rejection |
| `request_done` | finish reason, prompt/completion/cache/computed-prefill tokens, prefix reuse path, `reuse_source` (`none` / `vram_resident` / `host_ram` / `host_disk`), `context_checkpoint` (`restored_tokens` / `captured_tokens`), this request's phase clocks, `recovery` (including `cycle_exclusions`), complete speculative-decoding counters, `tool_call_count`, and `ignored_qwen_tool_call_names` (empty unless a tools-off completion contained parseable Qwen `<tool_call>` markup). Process KV occupancy and lifetime counters are not on this event |
| `recovery` | one line per published engine recovery event: `request.id`, `kind`, raw `cause` (including exhausted detail), attempts, cycle exclusions, discarded tool calls and reasoning tokens, generated tokens, remaining tokens |
| `request_error` | the resolved request configuration and generation error message |
| `prefill_step` | one settled Mistral 5 Nano dispatch with prompt work: request ID, lane, appended tokens, context at its end, effective chunk, decode overlap, pending queue size and histograms, and host timings |
| `throughput` | interval token deltas and rates, scheduler occupancy including GPU KV pages and absolute `kv_cache_fallbacks`, interval `timings_seconds` for RAM/disk copy and disk `kv_disk_h2d`, decode-round batch statistics, and for a target with a routed-expert residency `routed_experts`: the interval's decode and prefill lookups by outcome, decode evictions and artifact reads, with the current copy slots and `helper_queue_evictions`: the interval's queue stops, an array of `{helper,userptr,other}` objects |

`request_done.timings_seconds` contains `prepare`, `prepare_cpu`, `media_wait`, `media_fetch`,
`queued`, `copy_hold`, `ttft`, `vision`, `prefill`, `decode`, `total`, `recovery_prepare`,
`recovery_prefill`, `kv_ram_save`, `kv_ram_load`, `kv_disk_save`, `kv_disk_load`, `kv_disk_h2d`,
and `http_tail` as full-precision JSON numbers. `result.prefill_steps` counts token-bearing
prefill dispatches (a fully reused prompt can sample without one). Those phases need not sum to
`total`: recovery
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

For Mistral 5 Nano, `queue_prefill_owner`, `queue_no_free_lane`, `queue_kv_admission`, and
`queue_other` partition `queued`. These are scheduler-boundary estimates of the ingress gate,
not independent counterfactuals for each request. Prefill ownership takes precedence over full
lanes; a failed KV admission or pressure gate with a free lane is charged to KV until another
scheduler gate takes over or admission proceeds. Other time includes planning and scheduling not
attributed to a specific gate. Requeues contribute additional waiting; copy holds and live KV
suspension are not ingress wait. Other targets report the queue total under `queue_other`.
`admission_setup` measures host admission setup after dequeue and lane initialization, excluding
prefix setup; `resident_prefix_setup` measures host submission of a resident fork or install of
reused lane state. A fork's submission is also inside `copy_hold`. RAM and SSD copy timings are
unchanged. `first_token_setup` measures finalization and sampling in the Program, including any
existing device wait in the sampling call; it is part of prefill wall, not extra TTFT.

A `prefill_step` has the dispatch-start timestamp, `request_id`, zero-based `lane`, appended
`tokens`, `context_tokens` after the step, and `prefill_chunk_tokens` latched at the step boundary.
A dispatch can contain internal segments when it crosses a cache checkpoint. `decode_overlap`
means the scheduler dispatched a decode round while the prefill step was outstanding; it is not
a GPU overlap measurement. `timings_seconds.wall` is dispatch-to-settlement wall; `route_id_wait`
and `helper_join` sum host time in the existing route-ID waits and helper answer/stream joins,
respectively. The latter does not measure time waiting on device streams before the host joins.
For example, a route-ID wait can include earlier expert work that must finish before IDs are ready.
`pending_requests` counts the ingress FIFO at dispatch, not suspended lanes. Both histograms use
buckets below 512, 2,048, 4,096, 8,192, 16,384, and at least 16,384 tokens. `pending_prompt_tokens`
uses prepared prompt sizes for all pending requests (upper bounds on their suffixes).
`pending_known_suffix_tokens` counts the subset known to require cold prefill. For reuse candidates,
the winning prefix is not known until admission, and telemetry does not probe the cache. The
reporter polls for settled steps once per second independently of throughput reporting, so a step
line can appear after `request_done`. If the 4,096-record handoff fills, inference continues and
new step records are dropped. The process-lifetime count appears as `prefill_step_records_dropped`
in throughput reports, `ninfer_prefill_step_records_dropped_total` in `/metrics`, and
`engine.prefill_step_records_dropped` in `/metrics.json`.

The JSONL file contains no generated response text and never records an API-key value; `argv`
replaces that value with `<redacted>`. The existing stderr summaries remain available for operators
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

By default the server also reports aggregate activity every five seconds. `prefill` counts prompt
suffix tokens actually computed during the interval, excluding prefix-cache hits; `decode` counts
tokens finally committed by decode rounds, excluding the first token produced by prefill. For DFlash this is the accepted committed output, not draft or rejected tokens.
`avg_decode_batch` is decode row-rounds divided by decode rounds during the same interval.
For Mistral 5 Nano, `decode_round_p50_ms` and `decode_round_p99_ms` estimate the wall time from a
decode dispatch through batch resolution. `committed_token_gap_p99_ms` estimates consecutive
commit gaps within a request, including the gap from the token sampled at prefill completion;
tokens committed together by verification have zero gaps. These are host histograms, not stream
or client timing, and empty intervals report zero. JSONL puts these values in `timings_seconds`
under `decode_round_p50`, `decode_round_p99`, and `committed_token_gap_p99`. The console reports
`prefill_chunk` at the end of the interval; JSONL uses `prefill_chunk_tokens`. An interval spanning
a change can contain steps at both widths; refer to the step records to distinguish them.
`/metrics` exposes the current `ninfer_prefill_chunk_tokens` and the latest interval estimates as
`ninfer_decode_round_p50_seconds`, `ninfer_decode_round_p99_seconds`, and
`ninfer_committed_token_gap_p99_seconds`; `/metrics.json` places the corresponding fields under
`engine`. With `--log-stats-interval-ms 0`, throughput lines are disabled, but the reporter still
publishes metric intervals once per second.

A target
with a routed-expert residency adds `experts decode_hit=` (the interval's decode lookups served
from VRAM or copy slots), `promoted=` and `mapped=` (its decode lookups copied in or read from host
memory) and `file_reads=`; experts are shared by every request in a batch, so these are process
interval values, not attributed to requests. For each helper whose driver reports queue stops,
`helper_evictions[N] userptr= other=` counts the interval's stops on that helper by trigger; work on the helpers stands still from a stop until
the driver restores the queues. `userptr` means that the kernel invalidated host pages of a range a
helper maps through a registration, as when it unmaps or moves one: it stays 0 while the host leaves
that memory in place. `other` is every other trigger (a move of device memory, GPU suspend,
checkpointing, shared virtual memory migration). Both are lower bounds, since the driver drops
events nobody reads in time, and an interval with a stop is logged even when the server is idle. The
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

The server owns one resident Engine with a startup-fixed capacity of `1..12` active generation
requests (`1..24` on mistral5-nano). At each decode boundary, every decode-ready request is compacted into one batch and
processed by one model traversal and, when graphs are enabled, one exact-batch CUDA Graph replay. A
request joins that batch only after its single-request prefill finishes; when it completes or is
cancelled, the next boundary rebuilds the batch without an empty row.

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
not persist. A complete DFlash2 companion enables chain-only adaptive drafting with the full
shared FP8 head. On the primary alone, the FX1 table picks K3 at compact C1–C2, K2 at C3–C5
and K1 at C6–C12, without online switching. With the helper, the online picker selects up to K7
at compact C1–C2 and K5 at C3–C12. `--spec dflash --draft-tokens K` selects fixed K in 0..7;
adding `--adaptive-draft` uses K as a ceiling ([CLI](cli.md#speculative-decoding)). Cyclic KV,
pending features and calibration accompany retained,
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
capacity; `--kv-capacity auto` chooses the largest legal capacity that fits the memory remaining
after weights are loaded, leaving `--kv-capacity-headroom` MiB free (default 32; raise it when a
desktop or another process shares the GPU). Automatic sizing is the default when the option is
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

`--kv-idle-timeout SECONDS` requires a paged-Program identity (Flash-Next, Qwen4-35B-A3B or
mistral5-nano) and a RAM tier for any explicit nonzero value.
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
