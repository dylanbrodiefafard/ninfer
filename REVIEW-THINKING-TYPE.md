# Thinking type review: NO-GO

Reviewed `2dc597a82` against its merge-base `5bda55aba` with `deepseek-1214-max-c2`.
The toggle and its precedence are correct for the documented fields, and neither stock pi
Chat client sends extra keys. The new rejection nevertheless breaks valid toggles sent through
real OpenAI-compatible passthroughs. Keep validation of the object and `type`, but accept and
ignore extra keys on both OpenAI routes. Do not interpret `budget_tokens` as a cap on those routes.

## Findings

1. **Blocking — compatibility regression:** `src/serve/openai_schema.cpp:920–924` rejects
   `thinking: {"type":"enabled","budget_tokens":1024}` with HTTP 400 `unknown_parameter`
   even when explicit effort is present. Chat at the production merge-base ignored the
   entire unknown field and accepted the request. Responses rejected the entire field at
   the merge-base, so this is a missed compatibility opportunity there, not a regression.
   This is a realistic request when a caller shares Anthropic-style settings across endpoints:
   the [Anthropic SDK's enabled shape](https://github.com/anthropics/anthropic-sdk-python/blob/2cadad6b88c0abbf225e30b9ae880b1cdb776515/src/anthropic/types/thinking_config_enabled_param.py#L9-L25)
   requires `budget_tokens` and may include `display`. The generic
   [LiteLLM `openai_like` adapter](https://github.com/BerriAI/litellm/blob/c6cd001c25e8abd471299fdaed57d68a7218ce03/litellm/llms/openai_like/chat/handler.py#L264-L283)
   merges `extra_body` into the outgoing request without rewriting the object. OpenAI Python
   [merges `extra_body` into JSON](https://github.com/openai/openai-python/blob/08edeb363e3d929b652c71e6159f4a0b98d49526/src/openai/_base_client.py#L750-L755),
   and I observed the exact example above on both routes with OpenAI JS 7.59.0 and an
   in-process mock `fetch`. This is configurable passthrough, not a claim that these SDKs
   synthesize the object by default. LiteLLM's
   [dedicated DeepSeek adapter](https://github.com/BerriAI/litellm/blob/c6cd001c25e8abd471299fdaed57d68a7218ce03/litellm/llms/deepseek/chat/transformation.py#L48-L64)
   emits only `type` in the object, so it does not hit this failure.
2. **Nonblocking — Chat vendor effort is not a synonym:** `src/serve/openai_schema.cpp:890–903,
   1077–1087` never parses a top-level Chat `reasoning` object. For example,
   `{"reasoning":{"effort":"high"},"thinking":{"type":"disabled"}}` disables thinking;
   changing the effort spelling to top-level `reasoning_effort` enables it at `high` on
   DeepSeek. Chat already ignored the vendor object at the merge-base. This matches the
   explicit protocol split in `docs/serving.md:325–332`; do not assume OpenRouter-format
   effort wins on Chat. State that limitation explicitly if documenting mixed-client use.
3. **Nonblocking — tests and docs:** `docs/serving.md:325–337` describes the implemented
   validation and conflicts; `tests/test_openai_schema.cpp:542–599` and
   `tests/test_responses_schema.cpp:229–262` cover both toggle directions and effort override.
   The Chat extra-key assertion at `tests/test_openai_schema.cpp:597–599` enforces the
   incompatible behavior with a null rather than a real integer budget. Replace it with
   acceptance of a positive nested budget without configuring a cap, and cover that on
   Responses as well. Add focused assertions for an explicit effort still conflicting with
   native Chat `enable_thinking` when `thinking` is also present, and for a stored Response
   child using its own toggle. Clarify in `docs/serving.md:953–963` that only
   `preserve_thinking` inherits, not the generation toggle or effort. If accepting extra keys,
   update `docs/serving.md:334–337,1050–1054` to distinguish ignored OpenAI nested fields
   from the actual cap controls.

## Precedence and scope

- **Chat:** `src/serve/openai_schema.cpp:862–903,906–939,1077–1086` merges flat and
  nested `enable_thinking`, rejecting disagreement independently of effort or the new
  toggle. Absent or null `reasoning_effort` defers to the toggle; an opposite native bool
  then returns `conflicting_template_option`. With explicit effort, a valid toggle does not
  change either field. `src/serve/translate.cpp:127–165,182–195` still rejects a native
  bool opposite to the explicit effort, rejects unsupported efforts, and resolves the cap
  after thinking. `disabled` becomes effort `none`; `enabled` sets the native bool and leaves
  effort unset, giving DeepSeek its native default (`src/targets/deepseek_v4_1_flash/impl/frontend/frontend.cpp:104–117,190–197`).
- **Responses:** Absent or null `reasoning`/`reasoning.effort` defers to the toggle; a valid
  explicit `reasoning.effort` wins in either direction. Invalid reasoning or unsupported
  non-null options are still errors (`src/serve/responses_schema.cpp:529–551,748–753`).
  Top-level `reasoning_effort` and `enable_thinking` remain unknown parameters
  (`src/serve/responses_schema.cpp:571–610`). Nested `chat_template_kwargs.enable_thinking`
  remains inert on Responses; the preserve parser tolerates that key, but the native toggle
  parser is Chat-only (`src/serve/openai_schema.cpp:838–843,862–886,1077–1079`;
  `src/serve/responses_schema.cpp:748–753`).
- **Stored children:** The complete child request is parsed before parent lookup; only
  history and the parent's resolved `preserve_thinking` can influence the child through
  that lookup. Child effort/toggle comes solely from the child or the server/model defaults;
  the stored response's `reasoning.effort` output is not replayed into request options
  (`src/serve/responses_http.cpp:195–228`; `src/serve/responses_schema.cpp:827–830,996–1022`).
- **Validation and routes:** A missing `thinking` is a no-op; non-object (including null),
  missing/non-string `type`, and other types such as `adaptive` are 400 `invalid_thinking`
  even with valid explicit effort. The current extra-key rejection follows type validation.
  Responses input-token counting rejects the field before shared creation parsing
  (`src/serve/responses_schema.cpp:974–988`). The separate Anthropic Messages contract is
  unchanged (`src/serve/anthropic_schema.cpp:452–471`).

## pi wire behavior

Inspected installed `@earendil-works/pi-ai` 1.5.2 in `/tmp/pi-prefix-fixture.SI5LyG/1.5.2`
and 1.10.0 in `~/.pi/agent/install/releases/1.10.0`. With `thinkingFormat: "deepseek"`
and a reasoning model, both versions emit `thinking: {"type":"enabled"}` when a
reasoning effort is selected, plus top-level `reasoning_effort` with the mapped effort
when `supportsReasoningEffort` is true. With no effort they emit
`thinking: {"type":"disabled"}`, except that `thinkingLevelMap.off: null` suppresses
that object. Neither stock Chat builder nests a budget under `thinking`; a configured
budget field is a separate top-level emission (`dist/api/openai-completions.js:657–668,713–719`
in 1.5.2 and `:613–624,663–669` in 1.10.0). Custom payload overrides are not stock output.
Their OpenRouter Chat format instead emits a nested `reasoning.effort`. Their separate
OpenAI Responses builders emit `reasoning`, not DeepSeek `thinking`; the enabled path
also emits `reasoning.summary` and `include: ["reasoning.encrypted_content"]`, which
NInfer already rejects (`dist/api/openai-responses.js:286–303` in 1.5.2 and `:282–299`
in 1.10.0; `src/serve/responses_schema.cpp:529–538,687–697`). This change does not claim
full pi Responses compatibility.

## Quality and verification

The shared validation keeps OpenAI wire handling in `src/serve`; there is no Engine or
model-state change, and both error codes are in the metrics registry. No additional AGENTS.md
quality blocker found. `git diff --check` passed. Re-ran the OpenAI, Responses and Anthropic
schema tests, response-store test and serving-metrics test from the existing branch build in
`ninfer-builder-dylan`: 5/5 passed with GPU devices hidden and the local CPU CUDA driver shim.
No server or GPU was used. Host `MemAvailable` was above 80 GB at the test checks.

## Re-check: GO

Reviewed only the fix in `61ca1ae8c`. The shared Chat Completions and Responses creation
parser no longer rejects extra `thinking` keys. The object and `type` checks are unchanged:
non-object `thinking` and missing, non-string, or unknown `type` still return HTTP 400
`invalid_thinking`. The updated Chat test accepts `budget_tokens: 1024` and `display` without
changing explicit effort or the inherited cap. The Responses test confirms that the same
nested budget sets no cap and does not override `ninfer.thinking_token_budget`. The serving
docs distinguish the ignored keys from each route's actual cap field.

The affected serving targets rebuilt in `ninfer-builder-dylan`; all nine selected CPU tests
passed with GPU devices hidden and the local CPU CUDA driver shim. No server was started;
listener-based tests were excluded. Host `MemAvailable` stayed above 30 GB at the checks.
Changed-line clang-tidy and `git diff --check` passed. The compatibility blocker is resolved.
