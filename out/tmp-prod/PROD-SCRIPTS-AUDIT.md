# DeepSeek production launcher audit — December 21, 2026 restart

**Monday procedure:** Use the foreground launcher in section 4 for the owner-selected NVMe
pack, with explicit `--expert-profile decomp`, private request JSONL, and the exact step 3
binary. Gate verdicts are decision evidence, not an automatic candidate selection. For exact pi
pairing, send and record a unique ID per HTTP attempt through an already logged header; live
proxy header forwarding remains unverified.

## 1. December 18 cal1 launch and comparison

**Launcher chain for the supplied cal1 outcome:** `out/tmp-prod/start-prod-at-0930.sh` → `out/tmp-prod/start-clientlog-2026-12-16.sh` → `out/tmp-prod/start-deepseek-pair-serve.sh`. The 09:30 script is specifically for Friday December 18; if port 8002 already answers it exits, otherwise it chooses cal2 only on a valid cal2 release check, and calls the dated clientlog wrapper on the cal1 branch (`out/tmp-prod/start-prod-at-0930.sh:2–3,9–13,25–45`). The wrapper pins the cal1 build, artifact, table, replay prefill, KV pool and sampler, and detaches using `setsid nohup`, with stdin from `/dev/null` and both console streams in `out/sol/serve/serve-deepseek-pair-2026-12-16-clientlog.log` (`out/tmp-prod/start-clientlog-2026-12-16.sh:6–12`). The Friday stop script also targets exactly `/build/deepseek-1214-prod/apps/ninfer-serve` (`out/tmp-prod/stop-prod-at-1700.sh:2–12`). Cal2 is a separate gated wrapper, not the cal1 executable (`out/tmp-prod/start-1214-cal2.sh:7–11,20–23`).

This identifies the script for the stated outcome, not an independently observed process start. I did not open the scheduler or server logs. The checked-in generic launcher's incident capture was added **December 20** (`bf1dadf6d`, commit date 2026-12-20 10:35 CST; `out/tmp-prod/start-deepseek-pair-serve.sh:69–96,117–155,164–170`). Do not backdate `--request-log-jsonl /dev/fd/3` to Friday. The exact Friday revision of the then-local generic file and any inherited overrides are not independently established. The following is the full reconstructed cal1 server argv from the wrapper and matching launcher settings, with no unrecorded override assumed (line continuations are display only):

```sh
/build/deepseek-1214-prod/apps/ninfer-serve \
  /models/deepseek-v4.1-flash-1214-cal1/deepseek-v4.1-flash-1214-cal1-dspark.ninfer \
  --ngram-table /ai/deepseek-v4.1-flash-1214-ninfer/engram/deepseek-v4.1-flash-1214-engram-iq4nl.bin \
  --ngram-ram-capacity 4096 \
  --expert-helper-pci 0000:03:00.0 --expert-helper-pci 0000:16:00.0 \
  --expert-residency static --spec dspark --adaptive-draft \
  --expert-route-profile /src/out/serve/deepseek-expert-route-profile.json \
  --speculation-log /src/out/serve/deepseek-speculation.jsonl \
  --host 0.0.0.0 --port 8002 --model-id deepseek \
  --max-concurrency 16 --max-context 262144 --kv-capacity 2970000 \
  --kv-ram-capacity 6144 --kv-ram-system-prompts 16 \
  --default-thinking-token-budget 8192 --pending-timeout-ms 900000 \
  --default-max-tokens 32768 --no-p-less-sampling --prefill-mode replay
```

**Environment and execution:** The six wrapper assignments are `DEEPSEEK_SERVE_BUILD=/build/deepseek-1214-prod`, `DEEPSEEK_SERVE_ARTIFACT` and `DEEPSEEK_SERVE_NGRAM_TABLE` equal to the two paths above, `DEEPSEEK_SERVE_PREFILL=replay`, `DEEPSEEK_SERVE_KV_CAPACITY=2970000`, `DEEPSEEK_SERVE_SAMPLER=plain`. Other launcher settings are inherited or defaulted: `MODEL_ID=deepseek`, `HOST=0.0.0.0`, `PORT=8002`, `TELEMETRY=/src/out/serve`, `RECOVERY=on`, `MAX_CONTEXT=262144`, `DEFAULT_MAX_TOKENS=32768` (all with `DEEPSEEK_SERVE_` prefix). The launcher variables are not Docker `-e` options. The server's explicit Docker environment is `CUDA_VISIBLE_DEVICES=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810`, `ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523`, `HIP_VISIBLE_DEVICES=0,1`, plus the container's existing environment, which cannot be reconstructed from these scripts. The launch uses `nice -n -10` inside `ninfer-builder-dual-gpu`, holding `/tmp/ninfer-gpu-queue.lock` and `/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock`; Docker network `proxy` addresses it as `ninfer` / `172.20.0.19`. The container setup config binds this checkout at `/src` and sets the workdir to `/src` (`out/tmp-prod/start-clientlog-2026-12-16.sh:6–12`; `out/tmp-prod/start-deepseek-pair-serve.sh:38–70,82–96,157–170`; `scripts/dev-setup-dual-gpu.sh:86–94`). With today's generic launcher the same wrapper would add the incident flag and FD redirection unless `DEEPSEEK_SERVE_INCIDENT_LOG=off`.

### Option matrix

“1017 generic” means the **current** generic launcher's unoverridden defaults, not an assertion that the December 14–16 starts ran those exact settings. “1017 rollback” means the rollback described in the clientlog wrapper: keep its replay/pool/sampler overrides, switch to `/build/deepseek-prod-1217`, and drop the artifact/table overrides (`out/tmp-prod/start-clientlog-2026-12-16.sh:2–11`). Evidence abbreviations: **Pair** = `out/tmp-prod/start-deepseek-pair-serve.sh`; **Cal1** = `out/tmp-prod/start-clientlog-2026-12-16.sh`; **Prod** = `out/worktrees/deepseek-1214-prod`; **Max** = `out/worktrees/deepseek-1214-gate-tooling`.

| Setting | 1017 generic today | 1017 rollback settings | December 18 cal1 reconstruction | Proposed NVMe 1214 | Evidence |
|---|---|---|---|---|---|
| Artifact | `/ai/deepseek-v4.1-flash-ninfer/deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer` | Same 1017 | `/models/deepseek-v4.1-flash-1214-cal1/deepseek-v4.1-flash-1214-cal1-dspark.ninfer` | `/models/deepseek-1214-packs/max-1214-protected-03u4n/step2/superset.ninfer` | Pair:45–47; Cal1:4–9; Max `out/tmp-vw/max_profile.py:1026–1031` |
| Engram | `/ai/deepseek-v4.1-flash-ninfer/deepseek-v4.1-engram-iq4nl.bin` | Same 1017 | `/ai/deepseek-v4.1-flash-1214-ninfer/engram/deepseek-v4.1-flash-1214-engram-iq4nl.bin` | Same 1214; all columns use RAM tier `4096` MiB | Pair:45–47,84–85; Cal1:9; Max `out/tmp-vw/stage1.py:29–31` |
| Build | `/build/deepseek-merge` | `/build/deepseek-prod-1217` | `/build/deepseek-1214-prod` | `/build/deepseek-1214-maxprofile`, required to match the selected release receipt | Pair:39; Cal1:4–7; Max `out/tmp-vw/max_profile.py:59,229–234,1104–1105` |
| Sampler defaults | `--no-p-less-sampling`; T 1, top-p 1, top-k/min-p/penalties 0; random omitted seed | Same plain preset | Same, explicitly pins `plain` | Same, pin flag; don't force a seed | Pair:56–60,145–149; Cal1:11; Prod `src/targets/deepseek_v4_1_flash/impl/package.cpp:18–33`, `src/serve/translate.cpp:35–53` |
| Spec / DSpark | `--spec dspark --adaptive-draft`; no fixed `--draft-tokens` | Same | Same (1214 companion from its artifact) | Same | Pair:86–89; Cal1:8; Max `out/tmp-vw/stage1_gpu.py:87–95` |
| Context / output / pending timeout | `262144` / `32768` / `900000` ms | Same | Same | Same | Pair:92–95; Max `out/tmp-vw/stage1_gpu.py:73–76,96–101` |
| KV pool / RAM tier / system prompts | `3000000` tokens / `6144` MiB / `16` | `2970000` / same RAM settings | `2970000` / same | `2970000` / same | Pair:92–93; Cal1:10; Max `out/tmp-vw/stage1_gpu.py:77–82` |
| KV format / prefill | Model-defined KV; no dtype override; full prefill (flag omitted) | Same format; `--prefill-mode replay` | Same format; replay | Same format; replay | Pair:63–66; Cal1:10; Prod `src/targets/deepseek_v4_1_flash/impl/package.cpp:58–63`, `impl/engine/engine_program.cpp:95` (under the same target) |
| Lanes / helpers | `16`; two static helpers `03:00.0`, `16:00.0` | Same | Same | Same | Pair:86–92; Max `out/tmp-vw/stage1_gpu.py:28–30,73–74,87–89` |
| Generation recovery | On (omit `--no-generation-recovery`) | On; 1217 build incorporates its recovery changes | On; cal1 wrapper identifies merged recovery fixes | On | Pair:50–55; Cal1:2–4; Prod `src/serve/serve_options.h:24–25` |
| Reasoning | Thinking on, default budget `8192`; no `--preserve-thinking` | Same | Same | Same | Pair:94–96; Prod `src/serve/serve_options.h:77–81` |
| Frontend checkpoint / expert profile | 1017 from the artifact; no expert-profile switch | Same checkpoint | 1214 from artifact, native cal1 artifact; no expert-profile switch | 1214 from artifact; explicitly `--expert-profile decomp` (not a frontend option) | Prod `src/targets/deepseek_v4_1_flash/impl/load/checkpoint.cpp:11–35`, `impl/package.cpp:170–172`; Max `src/targets/deepseek_v4_1_flash/impl/load/model.cpp:463–485`, `out/tmp-vw/max_leak.py:64` |
| Context checkpoint ladder | Not used/supported; separate from artifact checkpoint and turn retention | Same | Same | Same | Prod `src/targets/deepseek_v4_1_flash/impl/package.cpp:58–63` |
| Telemetry / client logging | Route/profile and speculation files in `/src/out/serve`; incident JSONL and split console on by default **today**. Client-header coverage is binary-dependent. | Same paths; 1217 has the client schema in source | Same route/spec paths, dated console `client=` records; no Friday incident JSONL evidenced | Route/spec logs per campaign and explicit `--request-log-jsonl /dev/fd/3`; separate console with `client=` | Pair:69–96,117–155,164–170; Cal1:11–12; `out/worktrees/deepseek-prod-1217/src/serve/request_log.cpp:451–463`; Prod `src/serve/http_server.cpp:222–226` |
| Bind / port / model ID | `0.0.0.0:8002`, `deepseek` (`ninfer:8002` on `proxy`) | Same | Same | Same | Pair:41–44,91,157–162; `out/tmp-prod/start-prod-at-0930.sh:25,41–42` |

Other 1017 scripts are not interchangeable baselines. The December 15 one-shot explicitly picked `/build/deepseek-next`; the December 16 one picked `/build/deepseek-s31` (unless `BUILD` was set), replay and `2970000` tokens (`out/tmp-prod/start-at-0915-2026-12-15.sh:2–10`, `out/tmp-prod/start-at-0915-2026-12-16.sh:2–13`). The separate single-helper 1017 launcher currently shows `/build/deepseek-prod`, ROCr/HIP visibility for one helper, adaptive residency, `8192` MiB KV RAM, and `--preserve-thinking`; do not copy those settings into the pair (`out/sol/serve/start-deepseek-serve.sh:19–27,49–65`). The 1217 gate uses `127.0.0.1:18086`, context `1048576` and output `65536`; the cal1 readiness gate also tests those larger limits. They aren't production overrides. Max's gate uses `127.0.0.1:18914`; the pair dry-run uses `127.0.0.1:18225` (`out/worktrees/deepseek-prod-1217/out/tmp-merge/gpu_gate.py:56–69,84–129`; Prod `out/tmp-1214prod/gpu_gate.py:76–77,95–128`; Max `out/tmp-vw/stage1_gpu.py:39–40,63–104`; `out/tmp-prod/dry-run-pair.sh:2–10`).

## 2. One Monday launcher (original proposal)

This is the historical source-only proposal. Section 4 is the active launch and recovery procedure.

Keep **`out/tmp-prod/start-deepseek-pair-serve.sh` as the sole production entry point** and make it explicitly 1214 NVMe production rather than a generic 1017 launcher. Use the full cal1 argv above with exactly these changes:

- Executable: `/build/deepseek-1214-maxprofile/apps/ninfer-serve`; artifact: `/models/deepseek-1214-packs/max-1214-protected-03u4n/step2/superset.ninfer`; keep the full 1214 Engram path above.
- Add **`--expert-profile decomp`**. The pack is a superset and the no-flag binder can default to `code` when it is present, not the `decomp` arm tested against cal1. The gate's server builder takes an explicit profile, and the 4b candidate is `decomp` (`Max/out/tmp-vw/stage1_gpu.py:63–104`, `Max/out/tmp-vw/max_gpu.py:652–656,743–775`, `Max/out/tmp-vw/max_leak.py:64,755–760`; `Max/src/targets/deepseek_v4_1_flash/impl/load/model.cpp:463–485`, with `Max` expanded as above). Keep the remaining argv, including both helper PCIs, static placement, replay, plain sampler, context, KV/lanes, port, and omitted reasoning/recovery overrides.
- Add **`--request-log-jsonl /dev/fd/3`**, retaining the non-TTY `sh -c 'exec 3>&1 1>&2; exec "$@"'` arrangement in the existing launcher. Keep the per-start private `request.jsonl`, `console.log`, `manifest.json` and `umask 077`. Put route/spec telemetry in a corresponding unique writable `/src/out/serve/` campaign directory created before exec (same filenames), not the accumulating generic files. Preserve the manifest's artifact, executable and argv binding and add the Engram identity and receipt reference. Do not equate the flag with full request/response capture (`Pair:69–96,117–155,164–170`).
- Pin the three container device variables above and keep foreground supervision, both locks, duplicate-server refusal, proxy attachment, and a side-effect-free argv inspection mode. Put **Mon 2026-12-21 09:15 America/Chicago** in the operator's scheduler, not in a new sleep script; readiness is `/health` on `8002`. No automatic fallback to cal2, 1017 or a different pack.
- **Fail closed at release admission.** Require the selected campaign's published final 4a PASS, which binds the step 3 numerics and judged 4b PASS. Verify the deployed NVMe file against the final artifact identity (e.g. the reviewed `verify-deploy` helper where available). Separately require matching receipt build directory, exact server bytes, image ID and the matching Engram; `verify-deploy` itself checks the pack, not the running container's binary/image. `/build/deepseek-1214-maxprofile` is the max-profile tooling default, not proof that this specific pack passed on that binary in `ninfer-builder-dual-gpu`. If the receipt, container, or build disagrees, stop and resolve it; don't substitute `/build/deepseek-1214-prod` or `/build/deepseek-1214-cal2`. Gate code: `bf1dadf6d:out/tmp-vw/max_profile.py:55,1019–1041`; Max `out/tmp-vw/max_profile.py:846–860,897–910,1026–1031,1074–1106,1246–1264`. The older gate publishes compatible evidence fields but does not itself supply the later `verify-deploy` subcommand. No receipt or deployed pack was opened for this audit.

**Retire from active production:** Remove the generic 1017 artifact/table/build defaults and stale 1017 rollback comments. Remove dated one-shot `start-at-0915.sh`, `start-at-0915-2026-12-15.sh`, `start-at-0915-2026-12-16.sh`, `start-prod-at-0930.sh`, and `stop-prod-at-1700.sh`. Remove `start-clientlog-2026-12-16.sh` as an active entry point once the new launcher owns logging; retire `start-1214-cal2.sh` from production rather than silently repointing its cal2-specific gate. The older `out/sol/serve/start-deepseek-serve.sh` should not remain an alternative production entry point. Keep gate code, historical evidence, and any explicitly approved cal1 rollback as operator procedure, not another default launcher. No files were deleted or changed to implement this proposal.

## 3. Joining server requests to pi turns

There are two source variants to distinguish. This checkout's `src/serve/request_log.cpp:92–108,140–161,736–788,1003–1026` implements structured logging but not the production client object. The cal1 and candidate worktree sources do include that object (Prod `src/serve/request_log.cpp:451–516,1085–1097`; Max `src/serve/request_log.cpp:471–484,1068–1080`). The cal1 wrapper redirects ordinary console output and does not itself implement a client access logger or set `--request-log-jsonl`. In the cal1 server, the same sanitized client object is printed to the console and included on JSONL `request_start` when enabled (Prod `src/serve/http_server.cpp:205–226`, `src/serve/request_log.cpp:602–630,1085–1097`). Downstream admission failures before `request_start` may have phase/error metadata but no client object.

| Candidate key | What the server stores | Use for pi pairing |
|---|---|---|
| Server request ID | Numeric `request.request_id`, with JSONL `server_instance_id`; `++request_seq_` on HTTP handling. Chat `chatcmpl-*`, Anthropic `msg_*` and Responses `resp_*` are different, generated response IDs, not the numeric log key. | Exact **inside** the server log across phases; not an existing pi join. Prod `src/serve/http_server.cpp:572–575,607–613,841,875–881`, `src/serve/responses_http.cpp:251–255`, `src/serve/request_log.cpp:99–104,261–281`. |
| Time | JSONL `timestamp_unix_ms` on prepare/start/done etc.; start is after parse and synchronous prepare and done is completion. The console is a separate sink, not the structured timestamp schema. | Fuzzy; account for client clock skew, queue/prepare/service time and streaming. Compare the matching phase rather than equating send, assistant turn timestamp and server completion. Prod `src/serve/request_log.cpp:37–42,99–104,1346–1370`, `src/serve/http_server.cpp:572–613`. |
| Headers / user agent | Exact allowlist: `user-agent`, `x-title`, `http-referer` (origin only), `x-litellm-call-id`, `x-litellm-model-group`, `anthropic-version`, `anthropic-beta`; bounded arrays, not all headers. | UA/title/model group can bucket clients, may be a proxy identity; a *shared* unique `x-litellm-call-id` could join exactly, but no evidence that pi records it. No arbitrary `X-Request-ID`, auth header, or `X-Session-ID` capture. Prod `src/serve/request_log.cpp:107–109,166–175,451–516`. |
| Conversation / session ID | No pi session/turn ID in the logging schema. Responses supports a `previous_response_id` to recover history; it is not a join field in the request log. | No existing join. Prod `src/serve/responses_http.cpp:202–211,251–255`, `src/serve/request_log.cpp:261–281`. |
| Prompt / last-user hash | No full rendered-prompt or last-user-message hash. `system_instruction.hash64` is FNV-1a over the leading system/developer text and comes with a short prefix, plus bounded tool names separately. | Can bucket a system template, not identify a turn. Treat logs as private even without complete bodies. Prod `src/serve/request_log.cpp:178–210,430–463`. |
| Counts, model and sampler | Incoming model, parsed `message_count`/tool count, stream and thinking settings, resolved sampling (including actual seed); prepare also has byte length and done reports total `prompt_tokens`, not just computed prefill. | Good fuzzy filters. Use the actual sent projected message count and input usage including cached tokens where available; raw transcript line count, cache misses and input bytes are not token count. Model may be rewritten by proxy. Prod `src/serve/request_log.cpp:219–227,261–281,1064–1096,1110–1129`. |

**What is visible about pi:** The source directory contains transcript files and a reviewer metadata sidecar; only the sidecar's field names were inspected. `<private metadata file>` exposes `runId`, `parentSessionId`, model/usage, transcript path and timestamp as **local run metadata**, not HTTP headers. The offline reconstruction in `out/tmp-prod/replay-a-request.mjs:5–16,20–43,54–55` shows pi 1.5.2's `openai-completions` builder with a recorded `litellm` provider/model, parent-linked session projection and usage; it explicitly lacks the historical provider registry and uses a dummy URL/custom fetch that captures the request object, not the production headers. That example does not prove the route of any private client. The actual UA, inbound proxy header values, and any session/trace header sent by the private client are therefore **unverified**. No request/transcript payloads were used to infer them.

**Existing join: fuzzy only on this evidence.** Align clocks; compare timestamp windows, route/model where known, prompt-token usage and projected message/tool counts. Keep ambiguous or unmatched rows unresolved. Parallel sessions, identical prompts, retries, model aliasing, compaction and streamed tool loops can all defeat this. A user turn can map to multiple provider calls, and one call can have multiple transport attempts.

**Smallest exact addition (no server build change):** Keep `--request-log-jsonl` on. At the pi provider/transport boundary, allocate a short opaque UUID **per upstream HTTP attempt**, and append a metadata-only sidecar row mapping it to pi session ID, parent/turn entry ID, model-call ordinal, attempt ordinal and send timestamp. Send it as an allowlisted `X-Title: pi/<uuid>` on the dedicated pi route (or map a pi-only correlation header to `X-Title` at the last proxy hop if the UI already uses that header). Preserve it unchanged across the gateway; for proxy fan-out/retries, either disable transparent retries on that path or log a one-to-many mapping to distinct upstream attempt IDs there. Join on `request.client.headers["x-title"]` in JSONL `request_start`, then on `(server_instance_id, request_id)` to done/error/recovery. The selectivity comes from the per-attempt ID, not from title or session name alone. If the gateway can already deliver its `x-litellm-call-id` to both logs **per upstream attempt**, recording that mapping is equivalent and avoids repurposing a header. Neither is established by a launcher flag alone. Before relying on it, validate with two overlapping synthetic calls and a retry through the actual pi/proxy route, checking metadata only; flag missing/duplicated IDs and attempts rejected before `request_start` in the client/proxy sidecar rather than silently guessing. The binary already logs `x-title` and `x-litellm-call-id` (Max `src/serve/request_log.cpp:471–484,1068–1080`). A new native log field or server-computed rendered-prompt/last-user hash would change the gated binary; not needed for this join.

**Exact pairing is not exact replay.** Use the resolved seed/settings and campaign identity from JSONL, plus the exact upstream request if reconstructible. Neither the logs nor a pair of content hashes can restore missing system/tool payloads, proxy rewrites, or compaction inputs. If transcripts cannot reproduce the outbound request, an authorized private capture at the final request hop is needed for exact input replay, separate from this audit. An optional keyed fingerprint over canonical outgoing request bytes and the last user message at that hop can verify reconstruction without storing contents; a hash of the *server-rendered* prompt would instead require the identical offline frontend or server instrumentation. Retain request order/concurrency and cache/runtime context when replaying timing- or state-sensitive incidents; a matching ID and seed alone do not reproduce a live schedule.

Original audit scope: static inspection only; no request/response logs, private tree, GPU, Docker calls, health probes, executable runs or production start.

## 4. Production entry point and post-Monday retirement

`out/tmp-prod/start-deepseek-1214.sh --pack <campaign-id> (--dry-run|--execute) [--accept-gate-status] [--yes]`
is the sole 1214 launcher. The owner starts it by hand. Run `--dry-run` for the selected pack
first; it uses neither GPU locks nor devices, writes no incident files, and creates or changes
no containers. `--execute` starts a detached named container; neither mode stops another
instance or falls back to another pack.

- **Gate decision.** The launcher reports every campaign gate verdict (steps 0–3, 4b, 4a, and
  speed-only attempts if present), including missing or unbound attempts. The latest attempt
  for each gate supplies its current status. The owner can proceed on non-passing statuses
  with `--accept-gate-status`; the dry run previews the same `gate_decision` the launch
  manifest would record, including all attempt statuses and verdict hashes, the non-passing
  gates, and whether the owner accepted them. The separate multi-context campaign has no
  campaign-local release receipt consumed by this launcher; consider its readout separately.
- **Identity is not overridable.** The published step 3 receipt supplies the pack and
  executable SHA-256 pins and image ID. The Engram pin is the SHA-256 of the exact table
  identified by the `03u4n` 4b attempt-2 receipt: the receipt's `binding_sha256` matched
  `max-leak-max-1214-protected-03u4n-abba/inputs.json`, and the table's device, inode, size,
  mtime and ctime matched its sealed Engram stamp before and after hashing. Both campaigns'
  step 3 gate commands use that same table. The launch wrapper hashes all three read-only
  mounts before exec; the two large files hash in parallel, with no host pack/Engram pre-hash.
  This reads about **224 GB** (94.4 GB pack, 129.5 GB Engram, 71 MB server) before model
  loading; budget roughly 2½ minutes for hashing and allow longer if storage or CPU is busy.
  Follow the printed console path for each input's byte size and elapsed hash time.
  Single-file mounts pin the pack and table inodes; the wrapper hashes and execs the binary
  through one open descriptor. Do not write to deployed inputs in place from the host or
  another container: read-only binds are not host write protection. Publish replacements as
  separate file instances and relaunch to use them.
- **Proxy ownership.** Read-only `docker network inspect proxy` found the two gateways on
  that bridge with the old `ninfer-builder-dual-gpu` endpoint. Gateway's mounted `config.json`
  names `http://ninfer:8002`, and the second gateway's configuration uses the same name for health.
  `ninfer-serve-1214-prod` attaches directly to `proxy` as `ninfer`, with no fixed IP or host
  port publication. Execution refuses an unrelated owner of that DNS name, a legacy server in
  the builder, or an existing 1214 container. If the builder owns the alias, dry run previews
  the disconnect and execution shows the same command and prompts unless `--yes` is given.
- **GPU ownership.** The cal1 pair launcher and the 1017 launcher both wrapped `docker exec`
  in the queue and coordination flocks. The host preflight reports a busy lock's PID and
  command without waiting. The 1214 wrapper takes both locks on the same host inodes without
  waiting and execs the server in the acquiring process, preserving the lock descriptors and
  holder PID independently of the Docker client. Do not unlink or replace lock files while
  production or qualification is active.
- **Container and logs.** Execution uses the step 3 image (`sha256:deda9bff…` for both packs)
  and mounts the `deepseek-1214-max-c2` subpath of `ninfer-dylan-varwidth-build` read-only.
  The dry run checks the executable through the existing `ninfer-builder-dylan` reader;
  execution does not depend on that reader. The manifest records all three pins. The only
  writable binds are private console/JSONL files and per-launch telemetry; Docker logging
  is disabled. FD 3 carries request JSONL only.

**Operator sequence (manual restart and reboot):**

1. At the first cutover only, disable any legacy start jobs and stop the legacy server if
   running. Drain active and queued GPU jobs before starting 1214.
2. If present, run `docker stop --time 60 ninfer-serve-1214-prod`. Confirm
   `docker ps -a --filter name=^/ninfer-serve-1214-prod$` has no row. The server uses `--rm`
   and has no automatic restart policy. After reboot, wait for Docker, model/build storage,
   and the proxy; there is no need to start the builder.
3. Run `out/tmp-prod/start-deepseek-1214.sh --pack <campaign-id> --dry-run`, review the gate
   statuses, then rerun with `--execute` instead of `--dry-run`. Add `--accept-gate-status`
   only for an explicit owner decision. A returned container ID is not readiness.
4. Check from the proxy network with
   `docker run --rm --pull never --network proxy --entrypoint python3 "$(docker inspect -f '{{.Image}}' ninfer-builder-dual-gpu)" -c 'import urllib.request as u; print(u.urlopen("http://ninfer:8002/health", timeout=5).status)'`.
   Expect 200 after startup; on failure check the private `console.log` printed by the launcher.

Both candidate dry runs passed with explicit acceptance and checked the pinned executable.
`03u4n` had 4b PASS on attempt 2 and 4a FAIL on both attempts; `03n` had no 4a or 4b verdict.
The dry runs did not rehash the large inputs. A local CPU smoke test of the entry wrapper
checked digest failure for each input, lock contention, lock inheritance through exec and
release on exit, and FD 3 isolation. No GPU, container lifecycle action, live proxy request
or private request/response body was used to verify this change.

Retire the following after the new entry point is in use and no scheduled job or rollback
procedure still needs the script. Remove the deployed and worktree copies where both exist.

| Script | Reason to retire |
|---|---|
| `out/tmp-prod/start-deepseek-pair-serve.sh` | Generic 1017 defaults and override surface; retained while cal1 rollback depends on it. |
| `out/sol/serve/start-deepseek-serve.sh` | Legacy single-helper 1017 defaults; not a 1214 production or rollback entry point. |
| `out/tmp-prod/start-at-0915.sh` | Stale one-shot at 09:15 for the generic deployment. |
| `out/tmp-prod/start-at-0915-2026-12-15.sh` | December 15 one-shot pinned to the old 1017 build. |
| `out/tmp-prod/start-at-0915-2026-12-16.sh` | December 16 one-shot with historical 1017 overrides and fallback. |
| `out/tmp-prod/start-prod-at-0930.sh` | December 18 one-shot selecting cal2 or cal1; release failure must not select another pack. |
| `out/tmp-prod/stop-prod-at-1700.sh` | December 18 stop job targets only the cal1 binary and must not be reused. |
| `out/tmp-prod/start-1214-cal2.sh` | Superseded cal2-only gate and launcher. |
| `out/tmp-prod/start-clientlog-2026-12-16.sh` | Detached cal1 wrapper; retain until cal1 rollback is no longer needed. |
| `out/tmp-prod/dry-run.sh` | Legacy 1017 smoke script actually starts and stops a server; its name is not a safe preflight. |
| `out/tmp-prod/dry-run-pair.sh` | Legacy pair smoke script also starts and stops a server and depends on the retired launcher. |

Keep qualification tooling and historical evidence. Follow `start-deepseek-1214.sh --help`
for manual cal1 rollback. `--rollback-network` only restores the builder's proxy endpoint;
it does not launch cal1.
