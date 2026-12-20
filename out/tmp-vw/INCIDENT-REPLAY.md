# DeepSeek production incident replay panels

## Collect and select

The pair launcher defaults to private incident capture. `DEEPSEEK_SERVE_INCIDENT_LOG=off`
restores caller-owned console output and disables JSONL. `--print-argv` only prints shell-escaped
server arguments; it does not call Docker, hash weights or create files. A normal capture hashes
the selected artifact and server once at startup, so allow time for a full read of the artifact.
Under `~/ai/deepseek-1214-calib/private/prod-incidents/<UTC-start>-<artifact-sha12>/`,
`manifest.json` records the launch configuration, and `request.jsonl` and `console.log` capture
server diagnostics. The read-only `/ai` mount is unchanged: the JSONL flag opens `/dev/fd/3`
inside the container, and the launcher directs that stream and the console to separate host files.
The caller's stderr reports the campaign directory, not the console stream.

Budget **5–10 KiB per completed request** for the two sinks together (roughly **50–100 MiB per
10,000 requests**), excluding existing speculation and route telemetry. This is a source-based
estimate, not a measured rate or a cap: allow roughly 3–6 KiB for the JSONL prepare/start/done
records (the start's client object alone can reach 2 KiB), and 2–4 KiB for their console counterparts.
Recovery and tool diagnostics can add records; periodic console throughput lines are time-based.
Both sinks can contain headers or excerpts. Keep logs and replay outputs owner-only, out of Git,
and delete them when the incident review ends.

Select a flagged request within one campaign using `(server_instance_id, request_id)` for JSONL
start, done/error and recovery records. Use the published response ID to find the corresponding
request and response in the client's saved conversation; do not match on prompt text or timestamp
alone. Record `result.stop_cause`, recovery reason/count and the resolved `request.sampling` (including
seed and p-less); retain the campaign manifest for provenance. A `content_close`, cycle exclusion
or recovery reason is a triage signal, not proof. If the response ID or relevant records are absent,
use only a separately established client correlation or leave the incident unmatched.

## Reconstruct one approximate group per matched turn

1. Recover the exact submitted turn, not the client's latest edited conversation. Include the
   effective system/developer instructions, tools and schemas, response format, preceding messages
   and tool results, reasoning options and any server-side prepend. Expand server-stored history
   if the client used a previous-response ID. Re-render the **checkpoint-matched production chat
   template** with its generation prompt, then encode with the artifact's tokenizer and literal-span
   rules. The reference is `src/targets/deepseek_v4_1_flash/impl/frontend/frontend.cpp` (`encode_chat`)
   and `chat_encoding.cpp`, not an arbitrary hosted or GGUF template. Compare the resulting initial
   prompt length to the logged initial prompt count when available; equality is necessary, not proof
   of ID equality. Do not pad or truncate to force a match.
2. Use the client's saved completion or stream, in publication order. Re-tokenize the continuation
   with the same tokenizer, without adding BOS or a second generation prompt. Use saved reasoning,
   visible text and native DSML framing only where their order and boundaries are known. Parsed JSON
   tool calls may lose the raw DSML spelling and whitespace; mark a serialization reconstructed
   from them as approximate. Do not feed a gap between reasoning and visible text as an observed
   contiguous token sequence, or append EOS or a think-close merely because a stop cause suggests it.
3. Save `prompt.u32` and `observed.u32` as raw little-endian uint32 IDs (no header). The latter
   holds **prompt plus continuation**. For each observed decision token at zero-based offset `i`
   in that combined stream, write a probe with `pos: i - 1`, `target: ids[i]` and a short label.
   These probes score the observed token; a withheld-token hypothesis is a separate counterfactual,
   not a replacement target. Store counts, incident IDs and reconstruction limitations in a private
   sidecar, without copying message text into labels.

For example, a 256-token prompt and a 64-token continuation can use this `manifest.json` group
(replace the paths and illustrative target with the actual private files and ID):

```json
{
  "groups": [{
    "name": "incident-001",
    "replay": false,
    "prompt": "/private/panel/prompt.u32",
    "prompt_length": 256,
    "probes": [],
    "continuations": [{
      "name": "incident-001-observed",
      "path": "/private/panel/observed.u32",
      "length": 320,
      "probes": [{"pos": 271, "target": 1234, "label": "observed-repeat"}]
    }]
  }]
}
```

Set `replay` to the production prefill mode (`true` for bounded replay, `false` for full).
`out/tmp-vw/engine_score.py` validates the prefix and next-token alignment for both modes.
Its branch scorer requires an even prompt length, at least two continuation IDs and probe rows
at or after `prompt_length`; an odd boundary or a first-continuation-token probe needs scorer
support, not padding or an off-by-one adjustment. The older `out/tmp-vw/attr/seqs.py` reads
continuations only for `replay: true`; for a deliberate full-forward attribution run there,
provide the combined stream as `prompt` with its combined length and probes at group level.

This is **attribution, not exact replay**. The saved text is not the sampled ID ledger: even
losslessly delivered text can re-tokenize differently, and withheld reasoning, stop markup,
rejected tokens and unpublished output cannot be recovered. Internal retries can splice a different
prompt and discard output; never concatenate reconstructed attempts or claim that a retried final
answer continued the original prompt. Use an explicitly known contiguous segment or mark the
attempt unreconstructable. A cold scoring run also does not reproduce warm reuse, append
boundaries, helper placement history or production batching.
