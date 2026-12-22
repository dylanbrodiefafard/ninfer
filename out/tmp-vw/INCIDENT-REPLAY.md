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

`out/tmp-vw/multictx/incidents.py` does this review offline for the 1214 OpenAI Chat/Pi route.
Put exported Pi v3 session JSONL files in an owner-only directory under `private/`. Point
`PI_PACKAGES` to the collecting Pi version's `node_modules/@earendil-works` directory and
`CHECKPOINT` to the exact 1214 source checkpoint used by PM6. Use the PM6 Python 3.11 environment
with `tokenizers` and a Node runtime supported by that Pi release.

```sh
umask 077
export PI_WORKER_ROOT="$HOME/ai/deepseek-1214-calib/private"
export PYTHONDONTWRITEBYTECODE=1
python3.11 out/tmp-vw/multictx/incidents.py \
  --capture "$CAPTURE" --transcripts "$TRANSCRIPTS" --output "$FRESH_REPORT_DIR" \
  --pi-packages "$PI_PACKAGES" --checkpoint "$CHECKPOINT"
```

Capture, transcript and output arguments are relative to the private root or absolute paths
inside it. Omit `--transcripts` for a server-only pass or `--checkpoint` for review without token
export. Use a fresh output directory on each pass. The tool writes only private files and never
prints request data. `report.json` has one row per server request and aggregate pairing/incident
counts. It keys server records by `(server_instance_id, request_id)` and supplements missing recovery
records from the console only in single-instance captures. Unique response IDs win. Otherwise the
client start must be within `--window-ms` of server submission (default 15000), and message count,
leading instruction FNV-1a hash and bounded tool-name telemetry must agree. Ambiguous or conflicting
turns are not assigned. Pi history is rebuilt at each assistant entry's parent, not at the session's
latest leaf. Use `--mid-conversation-system` or `--developer-role` only if the collecting model used
those Pi Chat compatibility modes.

Text scoring shares the multictx S37 repetition and visible-deliberation definitions; length
also counts as a multictx automated leak when it is the wire finish. Pi does not retain the scorer's
published logprob-token bytes, original tool-call JSON or held DSML opener. A negative S37 scan is
not a negative combined loop result: `loop` remains unknown without the exact token ledger.
`loop_retokenized` and `uniq8_retokenized` apply the same 8-gram criterion to literal re-tokenization
and are explicitly approximate. Tool schema invalidity and saved/server call-count discrepancies
are separate signals, not proof of malformed DSML. Server-only rows have no text evidence. A
`content_close`, cycle exclusion or recovery reason is a triage signal, not proof of a leak or loop.

Flagged paired rows get a `prompt.json` with reconstructed input options and the resolved server
sampler. The renderer uses the checkpoint template and literal-span tokenizer. It uses the server's
default reasoning effort (50) unless `--effort-mode pi` is specified for clients known to submit
Pi's recorded effort. Prompt-count agreement cannot distinguish same-length changes, including
some effort settings. Unsupported prompt routes, count mismatches or retries do not get a panel.
When a count-matched prompt has a usable first published channel, `panel.json` is directly readable
by the shared PM6/attribution `attr/seqs.py` loader. The fixed two-cohort PM6 experiment driver is
not an incident runner. Panel probes cover up to the last 128 positions of that first contiguous
channel, not necessarily the incident onset. No boundary marker, unpublished token or retry splice
is invented. Use the instructions below for manual continuation reconstruction when needed.

## Recover the exact request body

Pass `--system-suffixes`, `--no-strict-tools` and `--wire-options` to check a rebuilt turn against
three logged values: the system-prompt hash, the body size and the prompt token count. All three can match for a private client.

- Extensions that return `systemPrompt` from `before_agent_start` change the request without saving
  the text. Private clients can have several. `--system-suffixes` tries each text against the hash.
- A client's model entry can change the body size without changing the prompt token count. Use `--effort-mode pi`.

`--only ID...` exports chosen requests, flagged or not. Gateway re-serializes bodies, so for its
clients only the hash, message count and token count can be checked.

## Rates and replay

`multictx/incident_rates.py` counts failures over all served replies, by thinking mode and period.
Its `cycle` signal finds a word or phrase repeated inside one line, which the S37 line and paragraph
rule cannot see.

`multictx/incident_replay.py` replays a pinned private panel with fixed seeds on isolated servers:
the build that failed, the same build with cal1's experts, and the next build. It takes its locks,
hash checks and teardown from the deepseek-main-next gate. `--dry-run` prints the plan;
`--execute` needs production down and a reviewed launcher; `--report` prints counts only.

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
