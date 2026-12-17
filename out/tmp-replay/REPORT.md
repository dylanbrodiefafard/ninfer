# S36 — Assistant reasoning replay

Chat Completions replays the first nonempty assistant reasoning source in this order: `reasoning_content` > `reasoning` > `reasoning_text` > OpenRouter `reasoning_details`. Only `reasoning.text` details contribute, in index order; summary and encrypted details are ignored. Disagreement no longer rejects the request. Invalid types still return HTTP 400 even in lower-priority fields. Responses and Anthropic Messages continue to accept their native reasoning Items and thinking blocks, respectively.

The stderr submission line reports `history_reasoning=<with reasoning>/<assistant messages>(<field names>)`, listing all fields that carried text, including ignored sources. When any assistant message had an ignored source that differed from the winner, the parenthetical ends with `;conflicts=N`, counting each such message once. No reasoning text is logged. For a Gateway tool loop the expected spelling is `reasoning_details`.

The longer-source diagnostic adds `;longer_loser=N` to the submission line when a request has ignored sources that are both at least 1.25 times the winning source's UTF-8 byte length and at least 256 bytes longer. The count is per source. One warning before preparation lists the first eight affected assistant message indices, the winning and qualifying longer field names, and their byte lengths. It contains no reasoning text and does not change which source is replayed.

## Verification

- Rebuilt `ninfer-serve` and four affected test targets in `/build/deepseek-reasoning-replay` in `ninfer-builder-dual-gpu`, with GPUs hidden, `nice -n 19`, and `-j 4`.
- All four CPU CTests passed: OpenAI, Responses, Anthropic, and request logging. Coverage includes precedence, agreement, per-message conflict counts, type errors in lower-priority sources, log redaction, and details-only reasoning in the rendered DeepSeek prompt. The longer-source tests cover both length thresholds, UTF-8 byte counting, multiple qualifying sources on one message, and one warning capped at eight message indices without capping the count.
- `scripts/run-clang-tidy.py --changed HEAD` (22.1.8): 16 translation units, zero diagnostics. No server or GPU inference was run; Gateway was not exercised.

## Expected production effect

Tool loops carry the reasoning tokens in history instead of dropping them, so prompts grow faster and agents may compact sooner. When the replay preserves the exact committed token prefix and the lane is still retained, the next turn can use `append_frontier` rather than `restore_turn_checkpoint`, avoiding recomputation of the previous turn. Neither cache behavior nor downstream generation quality was measured in production.
